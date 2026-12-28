#include "runtime/dflash/tp_dflash_drafter.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/round_parts.h"
#include "kernels/dflash_dims.h"
#include "kernels/dflash_kernels.h"
#include "kernels/kernels.h"
#include "model/qwen35.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/side_thread.h"

namespace runtime::dflash {

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::dflash::TpDFlashDrafter: " + what);
}
// The whole drafter's descriptor from a card's half (model::dflash_tp_card_desc's inverse) - the snapshot key's.
model::DFlashDesc whole_desc(model::DFlashDesc d) {
  d.q_heads *= 2;
  d.kv_heads *= 2;
  d.inter *= 2;
  return d;
}
// card r's target as its draft list reads it: the whole embedding, the card's half of the head
DFlashTarget card_target(const TpEngine& e, uint32_t r) {
  const loader::LoadedModel& m = e.model(r);
  DFlashTarget t;
  t.embed = &m.embed;
  t.head = &m.linears.at({loader::kTopLevel, model::LinearId::LmHead});
  t.vocab_rows = model::Qwen35::kVocab;
  t.vocab_used = m.desc->vocab_used;
  return t;
}
}  // namespace

// Each half's control block and readback in device memory with the host's copies (DFlashBuffers' host_copies, as the
// one-card drafter): the host's writes between lists (a commit's projection rows, the draft's parameters) migrate no
// shared page.
TpDFlashDrafter::Half::Half(l0::Context& c, loader::DFlashWeights wt, uint32_t max_len, uint32_t max_k,
                            const CaptureOptions& opt, uint32_t seqs)
    : ctx(c),
      w(std::move(wt)),
      b(c, w.desc, w.target_hidden, w.candidate_head ? w.candidate_head->shape.N : 0, max_len, w.format, true, true,
        seqs > 1 ? seqs_rows(w.format, bool(w.candidate_head)) : std::max(w.desc.block, kernels::dflash::kM), true),
      k_max(max_k),
      imm(l0::CmdList::immediate(c)) {
  project.push_back(std::make_unique<CapturedStep>(build_dflash_project(c, w, b, opt)));
}

uint32_t TpDFlashDrafter::Half::window() const {
  uint32_t win = 0;
  for (uint32_t l = 0; l < w.desc.layers; ++l)
    win = std::max(win, w.desc.window[l] ? w.desc.window[l] : std::numeric_limits<uint32_t>::max());
  return win;
}

l0::CmdList& TpDFlashDrafter::Half::projection(uint32_t pos, uint32_t n) {
  const uint32_t most = std::max(w.desc.block, kernels::dflash::kM);   // DSpine's block of 16
  require(n >= 1 && n <= most, "a projection takes 1.." + std::to_string(most) + " rows, not " + std::to_string(n));
  require(size_t(pos) + n <= size_t(b.max_len) + w.desc.block,
          "positions " + std::to_string(pos) + " + " + std::to_string(n) + " are past the RoPE table");
  b.session(cur).ctl()->proj_pos = pos;
  b.session(cur).ctl()->proj_n = n;
  return project.at(cur)->list;
}

l0::CmdList& TpDFlashDrafter::Half::projection_none() {
  b.session(cur).ctl()->proj_n = 0;
  return project.at(cur)->list;
}

// the selected session's ring (every session's ring is session 0's size)
void TpDFlashDrafter::Half::save_ring(l0::CmdList& i, void* host) const {
  auto* h = static_cast<uint8_t*>(host);
  const DFlashBuffers::Session x = const_cast<DFlashBuffers&>(b).session(cur);
  i.copy(h, x.ring_k->ptr(), x.ring_k->size());
  i.copy(h + x.ring_k->size(), x.ring_v->ptr(), x.ring_v->size());
}

void TpDFlashDrafter::Half::load_ring(l0::CmdList& i, const void* host) {
  const auto* h = static_cast<const uint8_t*>(host);
  const DFlashBuffers::Session x = b.session(cur);
  i.copy(x.ring_k->ptr(), h, x.ring_k->size());
  i.copy(x.ring_v->ptr(), h + x.ring_k->size(), x.ring_v->size());
}

TpDFlashDrafter::TpDFlashDrafter(std::array<l0::Context*, 2> ctx, std::array<loader::DFlashWeights, 2> halves,
                                 uint32_t max_len, uint32_t max_k, const CaptureOptions& opt, uint32_t seqs)
    : opt_(opt) {
  for (uint32_t r = 0; r < 2; ++r) {
    const loader::DFlashWeights& w = halves[r];
    require(ctx[r] != nullptr && (w.desc.v2() || w.desc.dspine()) && w.candidate_head &&
                w.format != loader::DraftFormat::Bf16,
            "card " + std::to_string(r) + "'s half is not a DFlash 2 drafter with the candidate head in int8 or int4, "
            "or DSpine's int4 export (the TP lists are built for those)");
    require(max_k >= 1 && max_k <= w.desc.max_k() && (w.desc.dspine() || max_k <= kernels::dflash::kR),
            "max_k " + std::to_string(max_k) + " is outside 1.." + std::to_string(w.desc.max_k()));
  }
  require(halves[0].desc.q_heads == halves[1].desc.q_heads && halves[0].format == halves[1].format &&
              halves[0].candidate_bits == halves[1].candidate_bits &&
              halves[0].candidates == halves[1].candidates,
          "the two halves are not one drafter's");
  for (uint32_t r = 0; r < 2; ++r)
    half_[r] = std::make_unique<Half>(*ctx[r], std::move(halves[r]), max_len, max_k, opt, seqs);
  // The store's name: the whole drafter's (DFlashDrafter's key: its shapes, format and norms) - the snapshot's ring is
  // one card's layout, so a snapshot moves between one card and TP.
  const loader::DFlashWeights& w = half_[0]->w;
  std::vector<uint8_t> norms(w.hidden_norm->size() + w.final_norm->size());
  half_[0]->imm.copy(norms.data(), w.hidden_norm->ptr(), w.hidden_norm->size());
  half_[0]->imm.copy(norms.data() + w.hidden_norm->size(), w.final_norm->ptr(), w.final_norm->size());
  key_ = drafter_key(whole_desc(w.desc), w.format, norms.data(), norms.size());
}

void TpDFlashDrafter::add_sessions(uint32_t n) {
  require(half_[0]->draft.empty(), "add_sessions() after attach()");
  const bool sets = n > kernels::dflash::kSeqsWide;
  for (uint32_t r = 0; r < 2; ++r) {
    Half& h = *half_[r];
    h.b.add_sessions(h.ctx, n);
    for (uint32_t s = uint32_t(h.project.size()); s < n; ++s)
      h.project.push_back(std::make_unique<CapturedStep>(build_dflash_project(h.ctx, h.w, h.b, opt_, s)));
    // the rows projection at the row lists' 32 rows (a half's SEQS store is built at kSeqsRows only; DSpine has
    // none: each slot's committed rows go into its session's taps and its own projection)
    if (n > 1 && h.b.draft_rows == kernels::dflash::kSeqsRows && h.w.format == loader::DraftFormat::Int4G64 &&
        !h.w.desc.dspine() && !sets)
      h.rows_project = std::make_unique<CapturedStep>(
          build_dflash_project_rows(h.ctx, h.w, h.b, n, opt_, kernels::dflash::kSeqsRows));
  }
  if (sets && half_[0]->b.draft_rows == kernels::dflash::kSeqsRows &&
      half_[0]->w.format == loader::DraftFormat::Int4G64 && !half_[0]->w.desc.dspine()) {
    side_ = std::make_unique<SideThread>();
    proj_sets_.emplace(n, kSetsKept);
    std::vector<uint32_t> all(n);   // the slots below eight and the others: a step of more than eight requests' two lists
    std::iota(all.begin(), all.end(), 0u);
    project_set(std::span(all).first(kernels::dflash::kSeqsWide), 0);
    project_set(std::span(all).subspan(kernels::dflash::kSeqsWide), 1);
  }
}

size_t TpDFlashDrafter::draft_set(uint32_t rows, std::span<const uint32_t> slots, uint32_t image) {
  namespace kd = kernels::dflash;
  const uint32_t size = kd::seqs_blocks(uint32_t(slots.size()));
  const bool tail = size <= kd::kSeqsWide;   // past eight blocks the host walks the rows (attach): no tail list
  const RequestSets::Place p = seqs_sets_->place(rows | size << 8 | image << 16, slots, size);
  for (auto& h : half_) {   // (a list whose recording threw is recorded at its next use)
    if (h->set_draft.size() <= p.at) h->set_draft.resize(p.at + 1), h->set_tail.resize(p.at + 1);
    if (p.record) h->set_draft[p.at].reset(), h->set_tail[p.at].reset();
  }
  if (std::ranges::all_of(half_, [&](const auto& h) { return h->set_draft[p.at] && (!tail || h->set_tail[p.at]); }))
    return p.at;
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<uint32_t>& of = seqs_sets_->of(p.at);
  common::round_records("no draft list over these requests", of, [&] { side_->both([&](uint32_t r) {
    Half& h = *half_[r];
    std::vector<const void*> ctrls;
    for (const uint32_t s : of) ctrls.push_back(h.controls.at(s));
    h.set_draft[p.at] = std::make_unique<CapturedStep>(build_dflash_draft_tp_seqs(
        h.ctx, h.w, card_target(*engine_, r), h.b, ctrls, engine_->link(r, true), opt_, rows, of, image));
    if (tail)
      h.set_tail[p.at] = std::make_unique<CapturedStep>(build_dflash_tail_seqs(h.ctx, h.w, h.b, ctrls, opt_, rows, of, image));
  }); });
  ++recorded_.draft;
  recorded_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return p.at;
}

size_t TpDFlashDrafter::project_set(std::span<const uint32_t> slots, uint32_t image) {
  const RequestSets::Place p = proj_sets_->place(image, slots, kernels::dflash::kSeqsWide);
  for (auto& h : half_) {
    if (h->set_project.size() <= p.at) h->set_project.resize(p.at + 1);
    if (p.record) h->set_project[p.at].reset();
  }
  if (half_[0]->set_project[p.at] && half_[1]->set_project[p.at]) return p.at;
  const auto t0 = std::chrono::steady_clock::now();
  const std::vector<uint32_t>& of = proj_sets_->of(p.at);
  common::round_records("no rows projection over these requests", of, [&] { side_->both([&](uint32_t r) {
    Half& h = *half_[r];
    h.set_project[p.at] = std::make_unique<CapturedStep>(
        build_dflash_project_rows_of(h.ctx, h.w, h.b, of, image, opt_, kernels::dflash::kSeqsRows));
  }); });
  ++recorded_.projection;
  recorded_.ms += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return p.at;
}

std::array<std::vector<uint32_t>, 2> TpDFlashDrafter::project_slots(
    const std::vector<TapDrafter::RowsCommit>& most) const {
  std::array<std::vector<uint32_t>, 2> v;
  for (const TapDrafter::RowsCommit& c : most)
    v[most.size() > kernels::dflash::kSeqsWide && c.slot >= kernels::dflash::kSeqsWide].push_back(c.slot);
  return v;
}

std::vector<std::array<l0::CmdList*, 2>> TpDFlashDrafter::rows_projection_lists(
    const std::vector<TapDrafter::RowsCommit>& most) {
  if (one_request()) return {{&half_[0]->project[0]->list, &half_[1]->project[0]->list}};
  if (proj_sets_) {
    std::vector<std::array<l0::CmdList*, 2>> lists;
    const std::array<std::vector<uint32_t>, 2> slots = project_slots(most);
    for (uint32_t i = 0; i < 2; ++i) {
      if (slots[i].empty()) continue;
      proj_at_[i] = project_set(slots[i], i);
      lists.push_back({&half_[0]->set_project[proj_at_[i]]->list, &half_[1]->set_project[proj_at_[i]]->list});
    }
    return lists;
  }
  require(half_[0]->rows_project != nullptr, "rows_projection without the rows projection (several slots, int4)");
  return {{&half_[0]->rows_project->list, &half_[1]->rows_project->list}};
}

void TpDFlashDrafter::rows_projection_fill(const std::vector<TapDrafter::RowsCommit>& most,
                                           const std::vector<TapDrafter::RowsCommit>& commits) {
  if (one_request()) {
    require(commits.size() <= 1 && (commits.empty() || (commits[0].slot == 0 && commits[0].row0 == 0)),
            "a rows commit of one request starts at row 0 of its taps");
    for (auto& h : half_) commits.empty() ? h->projection_none() : h->projection(commits[0].pos, commits[0].n);
    return;
  }
  if (proj_sets_) {   // the lists rows_projection_lists(most) gave last
    const std::array<std::vector<uint32_t>, 2> slots = project_slots(most);
    for (uint32_t i = 0; i < 2; ++i) {
      if (slots[i].empty()) continue;
      std::vector<ProjBlock> blocks;
      for (const TapDrafter::RowsCommit& c : commits)
        if (std::ranges::contains(slots[i], c.slot))
          blocks.push_back({proj_sets_->block(proj_at_[i], c.slot), c.row0, c.n, c.pos});
      for (auto& h : half_)
        fill_proj_table(h->b.proj_seqs_host->as<uint32_t>() + i * (h->b.proj_seqs->size() / 8),
                        kernels::dflash::kSeqsRows, kernels::dflash::kSeqsWide, blocks);
    }
    return;
  }
  std::vector<ProjBlock> blocks;
  for (const TapDrafter::RowsCommit& c : commits) blocks.push_back({c.slot, c.row0, c.n, c.pos});
  for (uint32_t r = 0; r < 2; ++r)   // the same table on both halves
    fill_proj_table(half_[r]->b.proj_seqs_host->as<uint32_t>(), kernels::dflash::kSeqsRows,
                    proj_blocks(uint32_t(half_[r]->project.size())), blocks);
}

void TpDFlashDrafter::select(uint32_t slot) {
  require(slot < half_[0]->project.size(), "session " + std::to_string(slot) + " of " +
                                               std::to_string(half_[0]->project.size()));
  for (uint32_t r = 0; r < 2; ++r) half_[r]->cur = slot;
}

const DFlashDraftOut& TpDFlashDrafter::readback() const {
  return *const_cast<DFlashBuffers&>(half_[0]->b).session(half_[0]->cur).readback();
}

void TpDFlashDrafter::attach(TpEngine& e) {
  require(half_[0]->draft.empty(), "attach() twice");
  require(e.tap_drafter() == this, "the engine was not built with this drafter (TpEngine(..., &drafter))");
  require(e.slots() == half_[0]->project.size(), "the engine's slots are not the drafter's sessions (add_sessions)");
  if (Half& h = *half_[0]; h.w.desc.v2() && e.takes_trees(TpEngine::kMaxRows))   // both cards' selectors compute the same
    h.b.keep_pairs(h.ctx, *h.w.pred, *h.w.succ);
  // the batched draft at 16 and 32 rows where the scratch is (the int4 drafter beside several slots) and the engine has
  // the 32-row landing its all-reduces cross on; past four slots a list pair each of two groups (four blocks a list),
  // the slots split as DFlashDrafter's. DSpine: each slot drafts on its own lists (TpEngine::draft_tap_rows)
  const bool seqs = e.slots() > 1 && half_[0]->b.draft_rows == kernels::dflash::kSeqsRows &&
                    e.max_rows() == TpEngine::kMaxWideRows && !half_[0]->w.desc.dspine();
  const bool sets = seqs && e.slots() > kernels::dflash::kSeqsWide;   // past eight slots no groups: seqs_sets_
  if (seqs && !sets) group1_ = e.slots() > kernels::dflash::kSeqs ? (e.slots() + 1) / 2 : 0;
  // past four slots also the list over eight blocks in the 32 rows, where the build holds its DPAS part
  const bool every = seqs && e.slots() > kernels::dflash::kSeqs &&
                     std::filesystem::exists(kernels::path(kernels::dflash::tp_attn_seqs8_variant()));
  every_ = every;
  // past eight slots the list over sixteen requests' blocks in the 32 rows, where the build holds its DPAS part and the
  // host walks the rows (the selector's walk over Controls binds eight)
  most_ = sets && every && half_[0]->b.pairs.on() &&
          std::filesystem::exists(kernels::path(kernels::dflash::tp_attn_seqs16_variant()));
  if (seqs)
    table_ = draft_table(DraftSplit::Halves, 2, e.slots(), half_[0]->b.draft_rows, half_[0]->w.desc.hidden, every, most_);
  SideThread side;
  side.both([&](uint32_t r) {
    Half& h = *half_[r];
    require(e.max_len() <= h.b.max_len, "the engine's positions are past the drafter's buffers'");
    const DFlashTarget t = card_target(e, r);
    // one session: its lists over the card's Control; several: each slot's over its own Control on this card
    if (e.slots() == 1) {
      h.draft.push_back(std::make_unique<CapturedStep>(
          build_dflash_draft_tp(h.ctx, h.w, t, h.b, e.buffers(r).control, e.link(r, h.w.desc.dspine()), opt_)));
      h.tail.push_back(std::make_unique<CapturedStep>(build_dflash_tail(h.ctx, h.w, h.b, e.buffers(r).control, opt_)));
      return;
    }
    std::vector<const void*> ctrls;
    for (uint32_t s = 0; s < e.slots(); ++s) {
      const void* control = e.slot_device_control(s, r);
      ctrls.push_back(control);
      h.draft.push_back(std::make_unique<CapturedStep>(
          build_dflash_draft_tp(h.ctx, h.w, t, h.b, control, s, e.link(r), opt_)));
      h.tail.push_back(std::make_unique<CapturedStep>(build_dflash_tail(h.ctx, h.w, h.b, control, s, opt_)));
    }
    if (sets) h.controls = ctrls;
    if (!seqs || sets) return;
    std::vector<uint32_t> of(e.slots());   // block z is slot z, or a group's z-th
    std::iota(of.begin(), of.end(), 0u);
    if (every) {
      h.seqs_draft[kEveryList] = std::make_unique<CapturedStep>(build_dflash_draft_tp_seqs(
          h.ctx, h.w, t, h.b, ctrls, e.link(r, true), opt_, kernels::dflash::kSeqsRows, of, 0));
      h.seqs_tail[kEveryList] = std::make_unique<CapturedStep>(
          build_dflash_tail_seqs(h.ctx, h.w, h.b, ctrls, opt_, kernels::dflash::kSeqsRows, of, 0));
    }
    for (uint32_t g = 0; g < (group1_ ? 2u : 1u); ++g) {
      const uint32_t z0 = g ? group1_ : 0, end = group1_ && !g ? group1_ : e.slots();
      const std::vector<const void*> gc(ctrls.begin() + z0, ctrls.begin() + end);
      const std::span<const uint32_t> gs = std::span(of).subspan(z0, end - z0);
      for (uint32_t i = 0; i < 2; ++i) {
        const uint32_t rows = i ? kernels::dflash::kSeqsRows : kernels::dflash::kSeqsRowsHalf;
        h.seqs_draft[2 * g + i] = std::make_unique<CapturedStep>(
            build_dflash_draft_tp_seqs(h.ctx, h.w, t, h.b, gc, e.link(r, true), opt_, rows, gs, g));
        h.seqs_tail[2 * g + i] =
            std::make_unique<CapturedStep>(build_dflash_tail_seqs(h.ctx, h.w, h.b, gc, opt_, rows, gs, g));
      }
    }
  });
  if (!sets) return;
  engine_ = &e;
  seqs_sets_.emplace(e.slots(), kSetsKept);
  // the lists of the first requests, which take the lowest slots: one pass of up to four or eight, and two of four
  for (const DraftList& l : table_.lists) {
    const std::vector<uint32_t> low = {0, 1, 2, 3, 4, 5, 6, 7};
    draft_set(l.rows, std::span(low).first(kernels::dflash::kSeqs), 0);
    if (l.rows != kernels::dflash::kSeqsRows) continue;
    draft_set(l.rows, std::span(low).last(kernels::dflash::kSeqs), 1);
    if (l.holds > kernels::dflash::kSeqsWide) {   // the pass over the first sixteen slots
      std::vector<uint32_t> first(std::min(e.slots(), kernels::dflash::kSeqsMost));
      std::iota(first.begin(), first.end(), 0u);
      draft_set(l.rows, first, 0);
    } else if (l.holds > kernels::dflash::kSeqs) {
      draft_set(l.rows, low, 0);
    }
  }
}

void TpDFlashDrafter::recapture_draft(TpEngine& e, std::array<ProfileEvents*, 2> prof,
                                      std::array<ProfileEvents*, 2> project) {
  require(half_[0]->draft.size() == 1, "recapture_draft: one session, attached");
  for (uint32_t r = 0; r < 2; ++r) {
    Half& h = *half_[r];
    CaptureOptions opt = opt_;
    opt.profile = prof[r];
    h.draft[0] = std::make_unique<CapturedStep>(build_dflash_draft_tp(
        h.ctx, h.w, card_target(e, r), h.b, e.buffers(r).control, e.link(r, h.w.desc.dspine()), opt));
    opt.profile = project[r];
    h.project[0] = std::make_unique<CapturedStep>(build_dflash_project(h.ctx, h.w, h.b, opt));
  }
}

void TpDFlashDrafter::take_every_list(bool on, bool most) {
  const Half& h = *half_[0];
  table_ = draft_table(DraftSplit::Halves, 2, uint32_t(h.project.size()), h.b.draft_rows, h.w.desc.hidden,
                       on && has_every_list(), on && most && most_);
}

DraftPass TpDFlashDrafter::seqs_pass(const std::vector<SeqsRun>& runs) const {
  std::vector<DraftAsk> asks;
  for (const SeqsRun& x : runs) asks.push_back({x.slot, x.k + 1});
  std::vector<DraftPass> p = draft_passes(table_, asks);
  require(p.size() == 1, "draft_seqs: " + std::to_string(runs.size()) + " runs that are not one pass (passes_of)");
  return std::move(p[0]);
}

std::vector<std::vector<uint32_t>> TpDFlashDrafter::passes_of(const std::vector<TapDrafter::DraftRun>& runs) const {
  if (one_request()) return runs.empty() ? std::vector<std::vector<uint32_t>>{} : std::vector<std::vector<uint32_t>>{{0}};
  std::vector<DraftAsk> asks;
  for (const TapDrafter::DraftRun& r : runs) asks.push_back({r.slot, r.k + 1});
  std::vector<std::vector<uint32_t>> v;
  for (const DraftPass& p : draft_passes(table_, asks)) {
    std::vector<uint32_t>& pass = v.emplace_back();
    for (const DraftBlock& b : p.blocks) pass.push_back(b.ask);
  }
  return v;
}

std::array<uint32_t, 3> TpDFlashDrafter::lists_of(const std::vector<TapDrafter::DraftRun>& runs) const {
  std::array<uint32_t, 3> l{};
  if (!batched()) return l;
  if (one_request()) return {runs.empty() ? 0u : kernels::dflash::kSeqsRowsHalf, 0u, 0u};   // its own 16-row list
  std::vector<DraftAsk> asks;
  for (const TapDrafter::DraftRun& r : runs) asks.push_back({r.slot, r.k + 1});
  if (seqs_sets_) {   // by pass; one over more than four requests' blocks in the place of the list over both groups
    const std::vector<DraftPass> passes = draft_passes(table_, asks);
    if (passes.size() > 2) return {};
    for (size_t i = 0; i < passes.size(); ++i)
      l[passes.size() == 1 && passes[i].blocks.size() > kernels::dflash::kSeqs ? 2 : i] = table_.lists[passes[i].list].rows;
    return l;
  }
  for (const DraftPass& p : draft_passes(table_, asks)) {
    const DraftList& list = table_.lists[p.list];
    uint32_t& rows = l[list.first != 0 ? 1 : group1_ != 0 && list.span > group1_ ? 2 : 0];
    if (rows != 0) return {};   // a group's runs in two passes: none of its lists holds them
    rows = list.rows;
  }
  return l;
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::seqs_lists(const std::vector<SeqsRun>& runs, uint32_t pass) {
  if (one_request()) {
    require(!half_[0]->draft.empty() && runs.size() == 1 && runs[0].slot == 0 && runs[0].k >= 1 &&
                runs[0].k <= half_[0]->k_max,
            "a pass of one request's drafter is one run of it, up to its K");
    return {&half_[0]->draft[0]->list, &half_[1]->draft[0]->list};
  }
  require(batched() && !runs.empty(), "draft_seqs: no runs, or no batched draft");
  for (const SeqsRun& x : runs)
    require(x.slot < half_[0]->project.size() && x.k >= 1 && x.k <= half_[0]->k_max,
            "draft_seqs: slot " + std::to_string(x.slot) + " at k " + std::to_string(x.k) +
                " (outside the sessions, or past the drafter's K)");
  const DraftPass p = seqs_pass(runs);
  const uint32_t g = seqs_group(runs[0].slot, pass);   // what merge_seqs is asked by
  seqs_rows_[g] = table_.lists[p.list].rows;
  seqs_list_[g] = p.list;   // the table's lists in seqs_draft's order
  if (seqs_sets_) {
    require(pass < 2, "a round of more than two draft passes");
    std::vector<uint32_t> slots;
    for (const SeqsRun& x : runs) slots.push_back(x.slot);
    seqs_at_[g] = draft_set(seqs_rows_[g], slots, g);
    return {&half_[0]->set_draft[seqs_at_[g]]->list, &half_[1]->set_draft[seqs_at_[g]]->list};
  }
  return {&half_[0]->seqs_draft[p.list]->list, &half_[1]->seqs_draft[p.list]->list};
}

void TpDFlashDrafter::seqs_fill(const std::vector<SeqsRun>& runs, uint32_t pass, bool none) {
  namespace kd = kernels::dflash;
  if (one_request()) {   // its lists read the Control for the position and the pending id
    for (auto& h : half_) {
      DFlashCtl& c = *h->b.session(0).ctl();
      if (none) c.k = 0;
      else set_draft_params(c, h->w.desc, runs[0].k, runs[0].temperature, runs[0].seed);
    }
    drafting_[0] = none ? std::vector<Drafting>{} : std::vector<Drafting>{{runs[0], 0}};
    return;
  }
  const DraftPass p = seqs_pass(runs);
  const DraftList& list = table_.lists[p.list];
  const uint32_t g = seqs_group(runs[0].slot, pass);   // merge_seqs' key
  const bool second = second_image(g);
  const uint32_t blocks_of = seqs_sets_ ? uint32_t(seqs_sets_->of(seqs_at_[g]).size()) : kd::seqs_blocks(list.span);
  std::vector<Drafting>& drafting = drafting_[g];
  drafting.clear();
  std::vector<SeqsBlock> blocks;
  for (size_t i = 0; i < p.blocks.size() && !none; ++i) {
    const SeqsRun& x = runs[p.blocks[i].ask];
    drafting.push_back({x, p.blocks[i].row0});
    DFlashCtl c{};
    set_draft_params(c, half_[0]->w.desc, x.k, x.temperature, x.seed);
    blocks.push_back({seqs_sets_ ? seqs_sets_->block(seqs_at_[g], x.slot) : x.slot - list.first, p.blocks[i].row0, x.k + 1, x.pos, c.k, x.anchor, c.temperature, c.seed_lo,
                      c.seed_hi});
    if (PairHost& h = half_[0]->b.pairs; h.on())
      h.drafted(x.slot, second, half_[0]->b.hid_slices(), list.rows, p.blocks[i].row0);
  }
  for (uint32_t r = 0; r < 2; ++r)
    fill_seqs_table((second ? half_[r]->b.seqs_host1 : half_[r]->b.seqs_host)->as<uint32_t>(), list.rows,
                    blocks_of, blocks);
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::merge_seqs(uint32_t g) {
  if (one_request()) {
    const std::array<l0::CmdList*, 2> tails = merge();
    return walk(0, false) ? std::array<l0::CmdList*, 2>{} : tails;
  }
  require(batched() && seqs_rows_.at(g) != 0, "merge_seqs without the group's batched draft");
  // the second group's lists have candidates of their own; the first group's and the list over every request share;
  // past eight slots the second pass's
  const bool second = second_image(g);
  for (uint32_t j = 0; j + 1 < seqs_rows_[g]; ++j) merge_row(j, second);
  if (walk(g, second)) return {};
  if (seqs_sets_) return {&half_[0]->set_tail[seqs_at_[g]]->list, &half_[1]->set_tail[seqs_at_[g]]->list};
  return {&half_[0]->seqs_tail[seqs_list_[g]]->list, &half_[1]->seqs_tail[seqs_list_[g]]->list};
}

bool TpDFlashDrafter::walk(uint32_t g, bool second) {
  Half& h = *half_[0];
  if (!h.b.pairs.on()) return false;
  const uint32_t* cand = (second ? h.b.cand_host1 : h.b.cand_host)->as<uint32_t>();
  const float* unary = (second ? h.b.unary_host1 : h.b.unary_host)->as<float>();
  for (const auto& [x, row0] : drafting_[g]) {
    const size_t at = size_t(row0) * kernels::dflash::kTopK;
    walk_rows(h.b.pairs.view(x.slot), cand + at, unary + at, x.k, x.pos, x.anchor, x.temperature, x.seed,
              *h.b.session(x.slot).out_host->as<DFlashDraftOut>());
  }
  return true;
}

TapSink& TpDFlashDrafter::card(uint32_t r) {
  require(r < 2, "card " + std::to_string(r));
  return *half_[r];
}

bool TpDFlashDrafter::project_wide(uint32_t r, prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s,
                                   const void* taps, uint32_t pos, uint32_t n) {
  require(r < 2, "card " + std::to_string(r));
  return dflash::project_wide(cx, kc, s, half_[r]->w, half_[r]->b, taps, pos, n, half_[r]->cur);
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::draft_lists(uint32_t k, float temperature, uint64_t seed) {
  require(!half_[0]->draft.empty(), "draft before attach");
  for (uint32_t r = 0; r < 2; ++r)
    set_draft_params(*half_[r]->b.session(half_[r]->cur).ctl(), half_[r]->w.desc, k, temperature, seed);
  return {&half_[0]->draft.at(half_[0]->cur)->list, &half_[1]->draft.at(half_[1]->cur)->list};
}

std::array<l0::CmdList*, 2> TpDFlashDrafter::merge() {
  for (uint32_t j = 0; j + 1 < half_[0]->w.desc.block; ++j) merge_row(j);
  if (Half& h = *half_[0]; h.b.pairs.on()) h.b.pairs.drafted(h.cur, 0, h.b.hid_slices(), kernels::dflash::kM, 0);
  return {&half_[0]->tail.at(half_[0]->cur)->list, &half_[1]->tail.at(half_[1]->cur)->list};
}

void TpDFlashDrafter::merge_row(uint32_t j, bool second) {
  constexpr uint32_t T = kernels::dflash::kTopK;
  struct C {
    uint32_t id;
    float v, base;   // the exact head score (the order) and DSpine's base logit, which travels with its pick
  };
  const auto better = [](const C& a, const C& b) {
    const bool ra = a.id < model::Qwen35::kVocab, rb = b.id < model::Qwen35::kVocab;   // a real id beats none
    if (ra != rb) return ra;
    return a.v > b.v || (a.v == b.v && a.id < b.id);
  };
  const auto cand = [&](uint32_t r) { return (second ? half_[r]->b.cand_host1 : half_[r]->b.cand_host)->as<uint32_t>(); };
  const auto unary = [&](uint32_t r) { return (second ? half_[r]->b.unary_host1 : half_[r]->b.unary_host)->as<float>(); };
  uint32_t* ids[2] = {cand(0), cand(1)};
  float* vals[2] = {unary(0), unary(1)};
  float* base[2] = {half_[0]->b.ds_base_host ? half_[0]->b.ds_base_host->as<float>() : nullptr,
                    half_[1]->b.ds_base_host ? half_[1]->b.ds_base_host->as<float>() : nullptr};
  C row[2 * T];
  for (uint32_t r = 0; r < 2; ++r)
    for (uint32_t i = 0; i < T; ++i)
      row[r * T + i] = {ids[r][j * T + i], vals[r][j * T + i], base[r] ? base[r][j * T + i] : 0.0f};
  std::stable_sort(row, row + 2 * T, better);
  for (uint32_t r = 0; r < 2; ++r)
    for (uint32_t i = 0; i < T; ++i) {
      ids[r][j * T + i] = row[i].id;
      vals[r][j * T + i] = row[i].v;
      if (base[r]) base[r][j * T + i] = row[i].base;
    }
}

size_t TpDFlashDrafter::ring_bytes() const { return half_[0]->ring_bytes() + half_[1]->ring_bytes(); }

// One card's ring layout: [layers][slots][kv heads][head_dim] bf16, K then V - card 0's heads first in every slot.
void TpDFlashDrafter::save_ring(std::array<l0::CmdList*, 2> lists, void* host) const {
  const uint32_t run = half_[0]->w.desc.kv_n() * 2;   // a slot's heads on one card
  auto* out = static_cast<uint8_t*>(host);
  for (uint32_t r = 0; r < 2; ++r) {
    const DFlashBuffers::Session x = half_[r]->b.session(half_[r]->cur);
    size_t at = 0;   // in the card's half, K then V
    for (const l0::Mem* m : {x.ring_k, x.ring_v}) {   // card r's runs, every other one of the host's
      const ze_copy_region_t region{0, 0, 0, run, uint32_t(m->size() / run), 0};
      ZE_CHECK(zeCommandListAppendMemoryCopyRegion(lists[r]->handle(), out + 2 * at + r * run, &region, 2 * run, 0,
                                                   m->ptr(), &region, run, 0, nullptr, 0, nullptr));
      at += m->size();
    }
  }
}

void TpDFlashDrafter::load_ring(std::array<l0::CmdList*, 2> lists, const void* host) {
  const uint32_t run = half_[0]->w.desc.kv_n() * 2;
  const auto* in = static_cast<const uint8_t*>(host);
  for (uint32_t r = 0; r < 2; ++r) {
    const DFlashBuffers::Session x = half_[r]->b.session(half_[r]->cur);
    size_t at = 0;
    for (const l0::Mem* m : {x.ring_k, x.ring_v}) {
      const ze_copy_region_t region{0, 0, 0, run, uint32_t(m->size() / run), 0};
      ZE_CHECK(zeCommandListAppendMemoryCopyRegion(lists[r]->handle(), m->ptr(), &region, run, 0, in + 2 * at + r * run,
                                                   &region, 2 * run, 0, nullptr, 0, nullptr));
      at += m->size();
    }
  }
}

}  // namespace runtime::dflash
