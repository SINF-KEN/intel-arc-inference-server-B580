#include "runtime/dflash/dflash_drafter.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

#include "kernels/dflash_dims.h"
#include "kernels/dflash_kernels.h"   // kTpVocabHalf
#include "runtime/dflash/dflash_rows.h"
#include "runtime/dflash/dflash_sizes.h"

namespace runtime::dflash {

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::dflash::DFlashDrafter: " + what);
}
uint32_t checked_max_k(const model::DFlashDesc& d, uint32_t k) {
  const uint32_t most = d.dspine() ? d.max_k() : std::min(d.max_k(), kernels::dflash::kR);   // DSpine's block: 15
  require(k >= 1 && k <= most, "max_k " + std::to_string(k) + " is outside 1.." + std::to_string(most) +
                                   " (the drafter's block of " + std::to_string(d.block) + ")");
  return k;
}
}  // namespace

DFlashDrafter::DFlashDrafter(l0::Context& ctx, loader::DFlashWeights w, uint32_t head_rows, uint32_t max_len,
                             uint32_t max_k, uint32_t seqs, bool eight)
    : w_(std::move(w)),
      b_(ctx, w_.desc, w_.target_hidden, head_rows, max_len, w_.format, bool(w_.candidate_head), false,
         seqs > 1 ? seqs_rows(w_.format, bool(w_.candidate_head), eight && seqs > kernels::dflash::kSeqs)
                  : std::max(w_.desc.block, kernels::dflash::kM),
         true),
      max_k_(checked_max_k(w_.desc, max_k)),
      project_(build_dflash_project(ctx, w_, b_)) {
  // the store's name for this drafter - its shapes, format and the two norms' weights as loaded.
  std::vector<uint8_t> norms(w_.hidden_norm->size() + w_.final_norm->size());
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  imm.copy(norms.data(), w_.hidden_norm->ptr(), w_.hidden_norm->size());
  imm.copy(norms.data() + w_.hidden_norm->size(), w_.final_norm->ptr(), w_.final_norm->size());
  key_ = drafter_key(w_.desc, w_.format, norms.data(), norms.size(), w_.packed);
}

void DFlashDrafter::save_ring(l0::CmdList& imm, void* host) const {
  auto* h = static_cast<uint8_t*>(host);
  const DFlashBuffers::Session x = ses();
  imm.copy(h, x.ring_k->ptr(), x.ring_k->size());
  imm.copy(h + x.ring_k->size(), x.ring_v->ptr(), x.ring_v->size());
}

void DFlashDrafter::load_ring(l0::CmdList& imm, const void* host) {
  const auto* h = static_cast<const uint8_t*>(host);
  const DFlashBuffers::Session x = ses();
  imm.copy(x.ring_k->ptr(), h, x.ring_k->size());
  imm.copy(x.ring_v->ptr(), h + x.ring_k->size(), x.ring_v->size());
}

void DFlashDrafter::reset(l0::CmdList& imm) {
  if (b_.sessions.empty())
    b_.zero(imm);
  else
    b_.zero_session(imm, cur_);   // the selected slot's session; the shared scratch is written before read
}

void DFlashDrafter::add_turn_sessions(l0::Context& ctx, uint32_t n) {
  require(draft_ == nullptr && b_.sessions.empty(), "add_sessions() after attach() or twice");
  b_.add_sessions(ctx, n);
  for (uint32_t q = 1; q < n; ++q) projects_.push_back(build_dflash_project(ctx, w_, b_, {}, q));
}

void DFlashDrafter::add_sessions(l0::Context& ctx, uint32_t n) {
  add_turn_sessions(ctx, n);
  // DSpine's ring is 8192 slots: no row-table store at its ring - a row step's commits take each session's own
  // projection (rows_projection_rows 0)
  if (n > 1 && !w_.desc.dspine()) build_rows_projection(ctx);
}

void DFlashDrafter::build_rows_projection(l0::Context& ctx) {
  namespace kd = kernels::dflash;
  // at kM rows, and at kSeqsRows for the int4 drafter (its scratch's rows); one list over every session, both groups'
  // commits in one replay - past kSeqsWide sessions a list a half (sessions 8 h .., the row taps from row 32 h)
  const bool wide = b_.draft_rows > kd::kM && w_.format == loader::DraftFormat::Int4G64;
  const uint32_t halves = sessions() > kd::kSeqsWide ? 2 : 1;
  for (uint32_t h = 0; h < halves; ++h) {
    const uint32_t n = halves == 1 ? sessions() : h ? sessions() - kd::kSeqsWide : kd::kSeqsWide;
    rows_project_[h] = std::make_unique<CapturedStep>(build_dflash_project_rows(ctx, w_, b_, n, {}, kd::kM, h));
    if (wide)
      rows_project_w_[h] =
          std::make_unique<CapturedStep>(build_dflash_project_rows(ctx, w_, b_, n, {}, kd::kSeqsRows, h));
  }
}

std::array<DFlashDrafter::ProjList, 2> DFlashDrafter::proj_lists(const std::vector<RowsCommit>& most) const {
  namespace kd = kernels::dflash;
  // the 8-row list while the commits fit it, else the kSeqsRows one (the table at that list's M; block z session z);
  // past kSeqsWide sessions each half's (sessions 8 h .. at rows 32 h .., its own table)
  const bool halves = rows_project_[1] != nullptr;
  std::array<uint32_t, 2> end{};
  for (const RowsCommit& c : most) {
    require(c.slot < sessions(), "a rows commit of slot " + std::to_string(c.slot) + " outside the sessions");
    const uint32_t h = halves && c.slot >= kd::kSeqsWide ? 1 : 0, base = h * kd::kSeqsRows;
    require(c.row0 >= base && c.row0 + c.n <= base + kd::kSeqsRows,
            "a rows commit of slot " + std::to_string(c.slot) + " outside its half's rows");
    end[h] = std::max(end[h], c.row0 - base + c.n);
  }
  std::array<ProjList, 2> out;
  for (uint32_t h = 0; h < 2; ++h) {
    if (end[h] == 0) continue;
    const bool narrow = end[h] <= kd::kM && rows_project_[h];
    out[h] = {narrow ? rows_project_[h].get() : rows_project_w_[h].get(), narrow ? kd::kM : kd::kSeqsRows};
    require(out[h].step != nullptr, "rows commits to row " + std::to_string(end[h]) + " without a rows projection that far");
  }
  return out;
}

std::vector<l0::CmdList*> DFlashDrafter::rows_projection_lists(const std::vector<RowsCommit>& most) {
  if (one_request()) return most.empty() ? std::vector<l0::CmdList*>{} : std::vector<l0::CmdList*>{&project_.list};
  std::vector<l0::CmdList*> out;
  for (const ProjList& l : proj_lists(most))
    if (l.step) out.push_back(&l.step->list);
  return out;
}

void DFlashDrafter::rows_projection_fill(const std::vector<RowsCommit>& most, const std::vector<RowsCommit>& commits) {
  if (one_request()) {
    require(commits.size() <= 1 && (commits.empty() || (commits[0].slot == 0 && commits[0].row0 == 0)),
            "a rows commit of one request starts at row 0 of its taps");
    if (commits.empty()) ses().ctl()->proj_n = 0;
    else projection(commits[0].pos, commits[0].n);
    return;
  }
  namespace kd = kernels::dflash;
  const bool halves = rows_project_[1] != nullptr;
  std::array<std::vector<ProjBlock>, 2> blocks;
  for (const RowsCommit& c : commits) {
    const uint32_t h = halves && c.slot >= kd::kSeqsWide ? 1 : 0;
    blocks[h].push_back({c.slot - h * kd::kSeqsWide, c.row0 - h * kd::kSeqsRows, c.n, c.pos});
  }
  const std::array<ProjList, 2> lists = proj_lists(most);
  uint32_t* table = b_.proj_seqs_host->as<uint32_t>();
  for (uint32_t h = 0; h < 2; ++h) {
    require(lists[h].step != nullptr || blocks[h].empty(), "rows commits past the lists' rows");
    if (!lists[h].step) continue;
    const uint32_t n = !halves ? sessions() : h ? sessions() - kd::kSeqsWide : kd::kSeqsWide;
    fill_proj_table(table + h * (b_.proj_seqs->size() / 8), lists[h].rows, proj_blocks(n), blocks[h]);
  }
}

void DFlashDrafter::select(uint32_t slot) {
  require(slot < sessions(), "no session " + std::to_string(slot) + " (the drafter has " + std::to_string(sessions()) +
                                 ")");
  cur_ = slot;
}

void DFlashDrafter::attach(Engine& e) {
  require(draft_ == nullptr, "attach() twice");
  require(e.tap_drafter() == this, "the engine was not built with this drafter (Engine(..., &drafter))");
  require(e.slots() == sessions(), "the engine has " + std::to_string(e.slots()) + " slots, the drafter " +
                                       std::to_string(sessions()) + " sessions");
  if (w_.desc.v2() && e.takes_trees(Engine::kMaxRows)) b_.keep_pairs(e.context(), *w_.pred, *w_.succ);
  attach_target(e.context(), e.model(), e.buffers().control, e.buffers().max_len);
  for (uint32_t q = 1; q < e.slots(); ++q)
    drafts_.push_back(build_dflash_draft(e.context(), w_, dflash_target(e.model()), b_,
                                         e.slot_view(q).control, q));
  if (one_request()) {
    seqs_control_ = std::make_unique<l0::Mem>(e.context(), l0::MemKind::Host, sizeof(Control));
    std::memset(seqs_control_->ptr(), 0, seqs_control_->size());
    behind_ = std::make_unique<CapturedStep>(
        build_dflash_draft(e.context(), w_, dflash_target(e.model()), b_, seqs_control_->ptr(), 0));
  }
  // DSpine has no batched form: a row step drafts each run on its slot's own list (draft_rows)
  if (e.slots() > 1 && !w_.desc.dspine()) {
    seqs_control_ = std::make_unique<l0::Mem>(e.context(), l0::MemKind::Host, e.slots() * sizeof(Control));
    std::memset(seqs_control_->ptr(), 0, seqs_control_->size());
    std::vector<const void*> ctrls;
    for (uint32_t q = 0; q < e.slots(); ++q) ctrls.push_back(seqs_control_->as<Control>() + q);
    build_groups(e.context(), dflash_target(e.model()), ctrls);
  }
  engine_ = &e;
}

void DFlashDrafter::draft_rows(Engine& e, const std::vector<DraftRun>& runs) {
  require(engine_ == &e, "draft_rows() before attach()");
  e.draft_end();   // its lists copy in the tables written below
  if (batched_.empty() && !one_request()) {   // DSpine: each run's block on its slot's list, its drafts into its Control
    const uint32_t keep = e.selected();
    for (const DraftRun& r : runs) {
      e.select(r.slot);
      const DFlashDraftOut& o = draft(e, r.k, r.temperature, r.seed);
      for (uint32_t t = 0; t < r.k; ++t) e.control()->cur_token[1 + t] = o.id(t);
    }
    e.select(keep);
    return;
  }
  draft_rows_with(
      runs,
      [&e](uint32_t slot) {
        const Engine::SlotView v = e.slot_view(slot);
        return SlotAt{v.control->pos, v.len, v.control->cur_token[0]};
      },
      [&e](l0::CmdList& list) { e.replay_aux(list); });
  e.take_drafts(runs);
}

void DFlashDrafter::attach_rows(l0::Context& ctx, const DFlashTarget& target,
                                const std::vector<const l0::Mem*>& controls) {
  require(draft_ != nullptr && head_ == nullptr && batched_.empty() && controls.size() == sessions() &&
              controls.size() >= 2,
          "attach_rows() before attach_sessions, twice, or not a Control a session");
  std::vector<const void*> ctrls;
  for (const l0::Mem* c : controls) ctrls.push_back(c->ptr());
  build_groups(ctx, target, ctrls);
  build_rows_projection(ctx);
}

void DFlashDrafter::build_groups(l0::Context& ctx, const DFlashTarget& target, const std::vector<const void*>& ctrls) {
  // past kSeqs sessions two groups (each of 2..kSeqs), their lists each, and the lists over every session (one pass
  // when both groups draft)
  group1_ = sessions() > kernels::dflash::kSeqs ? (sessions() + 1) / 2 : 0;
  const uint32_t end0 = group1_ ? group1_ : sessions();
  for (const uint32_t g : {0u, 1u, kEvery}) {
    if (g != 0 && !group1_) continue;
    for (const uint32_t rows : list_rows(g))
      batched_.push_back(
          {g, {rows, g == kEvery ? kernels::dflash::kSeqsWide : kernels::dflash::kSeqs},
           std::make_unique<CapturedStep>(build_dflash_draft_seqs(
               ctx, w_, target, b_,
               g == kEvery ? ctrls
               : g         ? std::vector<const void*>(ctrls.begin() + group1_, ctrls.end())
                           : std::vector<const void*>(ctrls.begin(), ctrls.begin() + end0),
               {}, rows, g == 1 ? group1_ : 0)),
           nullptr});
  }
  bind_table(DraftSplit::Whole);
}

void DFlashDrafter::bind_table(DraftSplit split) {
  table_ = draft_table(split, split == DraftSplit::Whole ? 1 : 2, sessions(), b_.draft_rows, w_.desc.hidden);
  table_batched_.clear();
  for (const DraftList& l : table_.lists) {
    const uint32_t g = l.first != 0 ? 1 : group1_ != 0 && l.span == sessions() ? kEvery : 0;
    const auto b = std::ranges::find_if(batched_, [&](const Batched& x) { return x.group == g && x.shape.rows == l.rows; });
    require(b != batched_.end() && l.holds <= b->shape.slots,
            "the draft table's list of " + std::to_string(l.rows) + " rows is not among the batched lists built");
    table_batched_.push_back(&*b);
  }
}

std::vector<uint32_t> DFlashDrafter::list_rows(uint32_t g) const {
  namespace kd = kernels::dflash;
  if (g == kEvery) return every_list_rows(sessions(), b_.draft_rows);
  if (b_.draft_rows == kd::kM) return {kd::kM};
  if (group_slots(g) > kd::kSeqs) return {kd::kSeqsRows};   // a group of five to eight: the eight-block list's 32 rows
  return {kd::kM, kd::kSeqsRowsHalf, kd::kSeqsRows};
}

uint32_t DFlashDrafter::group_slots(uint32_t g) const {
  if (g == kEvery || !group1_) return sessions();
  return g ? sessions() - group1_ : group1_;
}

std::vector<DraftPass> DFlashDrafter::passes(const std::vector<DraftRun>& runs) const {
  std::vector<DraftAsk> asks;
  for (const DraftRun& r : runs) asks.push_back({r.slot, r.k + 1});
  return draft_passes(table_, asks);
}

std::vector<std::vector<DFlashDrafter::DraftRun>> DFlashDrafter::draft_passes_of(const std::vector<DraftRun>& runs) const {
  if (batched_.empty()) return {runs};   // no batched lists: the caller's own passes
  std::vector<std::vector<DraftRun>> v;
  for (const DraftPass& p : passes(runs)) {
    std::vector<DraftRun>& pass = v.emplace_back();
    for (const DraftBlock& b : p.blocks) pass.push_back(runs[b.ask]);
  }
  return v;
}

void DFlashDrafter::draft_rows_with(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at,
                                    std::function_ref<void(l0::CmdList&)> replay) {
  if (one_request() && head_ == nullptr) {
    rows_fill(runs, at, false);
    replay(draft_->list);
    check_rows(runs);
    return;
  }
  require(!batched_.empty() && head_ == nullptr,
          "draft_rows() before attach() to an engine of several slots (a split draft: its layers and head)");
  for (const DraftPass& p : passes(runs)) replay(rows_table(p, runs, at).draft->list);   // a replay a pass
  check_rows(runs);
}

DFlashDrafter::SplitRows DFlashDrafter::split_rows(const std::vector<DraftRun>& runs,
                                                   std::function_ref<SlotAt(uint32_t)> at) {
  if (one_request()) {
    rows_fill(runs, at, false);
    return rows_lists(runs);
  }
  require(head_ != nullptr && !batched_.empty(), "the split batched draft before attach_split_rows");
  const std::optional<DraftPass> p = one_pass(runs);
  require(p.has_value(), "a split pass of one session group, or of both in the lists over every session");
  const Batched& b = rows_table(*p, runs, at);
  rows_ready_[b.group == 1]->host_reset();
  return {&b.draft->list, &b.head->list};
}

std::optional<DraftPass> DFlashDrafter::one_pass(const std::vector<DraftRun>& runs) const {
  if (batched_.empty() || runs.empty()) return std::nullopt;
  std::vector<DraftPass> p = passes(runs);
  return p.size() == 1 ? std::optional<DraftPass>(std::move(p[0])) : std::nullopt;
}

void DFlashDrafter::one_run(const std::vector<DraftRun>& runs) const {
  require(draft_ != nullptr && runs.size() == 1 && runs[0].slot == 0, "a pass of one request's drafter is one run of it");
}

DFlashDrafter::SplitRows DFlashDrafter::rows_lists(const std::vector<DraftRun>& runs) {
  if (one_request()) {
    one_run(runs);
    if (head_) {
      x_ready_->host_reset();
      c_ready_->host_reset();
    }
    return {behind_ ? &behind_->list : &draft_->list, head_ ? &head_->list : nullptr};
  }
  const std::optional<DraftPass> p = one_pass(runs);
  if (!p) return {};
  const Batched& b = *table_batched_[p->list];
  if (head_) rows_ready_[b.group == 1]->host_reset();
  return {&b.draft->list, b.head ? &b.head->list : nullptr};
}

void DFlashDrafter::rows_fill(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at, bool none) {
  if (one_request()) {
    one_run(runs);
    const DraftRun& r = runs[0];
    const SlotAt v = at(0);
    require(none || (r.k >= 1 && r.k <= max_k_ && v.pos + r.k + 1 <= v.len),
            "k " + std::to_string(r.k) + " at pos " + std::to_string(v.pos));
    if (none) ses().ctl()->k = 0;
    else set_draft_params(*ses().ctl(), w_.desc, r.k, r.temperature, r.seed);
    if (behind_) {
      auto& c = *seqs_control_->as<Control>();
      c.pos = v.pos;
      c.cur_token[0] = v.anchor;
    }
    if (b_.pairs.on()) b_.pairs.drafted(0, 0, b_.hid_slices(), kernels::dflash::kM, 0);
    return;
  }
  const std::optional<DraftPass> p = one_pass(runs);
  require(p.has_value(), "rows_fill of runs rows_lists has no pass for");
  rows_table(*p, runs, at, none);
}

std::array<uint32_t, 3> DFlashDrafter::lists_of(const std::vector<DraftRun>& runs) const {
  std::array<uint32_t, 3> l{};
  if (batched_.empty()) return l;
  for (const DraftPass& p : passes(runs)) {
    uint32_t& rows = l[table_batched_[p.list]->group];
    if (rows != 0) return {};   // a group's runs in two passes: none of its lists holds them
    rows = table_.lists[p.list].rows;
  }
  return l;
}

void DFlashDrafter::check_rows(const std::vector<DraftRun>& runs) {
  for (const DraftRun& r : runs)
    require(b_.session(r.slot).readback()->k == r.k, "slot " + std::to_string(r.slot) + "'s batched draft drafted " +
                                                         std::to_string(b_.session(r.slot).readback()->k) + " ids");
}

const DFlashDrafter::Batched& DFlashDrafter::rows_table(const DraftPass& p, const std::vector<DraftRun>& runs,
                                                        std::function_ref<SlotAt(uint32_t)> at, bool none) {
  // block z of the pass's list is session z0 + z
  const Batched& b = *table_batched_[p.list];
  const uint32_t z0 = table_.lists[p.list].first, rows = table_.lists[p.list].rows;
  std::vector<SeqsBlock> blocks;
  for (size_t i = 0; i < p.blocks.size() && !none; ++i) {
    const DraftRun& r = runs[p.blocks[i].ask];
    const SlotAt v = at(r.slot);
    require(r.k >= 1 && r.k <= max_k_ && v.pos + r.k + 1 <= v.len,
            "slot " + std::to_string(r.slot) + ": k " + std::to_string(r.k) + " at pos " + std::to_string(v.pos));
    DFlashCtl c{};   // the same rules and encoding as one slot's draft (set_draft_params)
    set_draft_params(c, w_.desc, r.k, r.temperature, r.seed);
    blocks.push_back({r.slot - z0, p.blocks[i].row0, r.k + 1, v.pos, c.k, v.anchor, c.temperature, c.seed_lo, c.seed_hi});
    if (b_.pairs.on()) b_.pairs.drafted(r.slot, z0 != 0, b_.hid_slices(), rows, p.blocks[i].row0);
  }
  const DFlashHeadSide& side = sides_[b.group == 1];
  uint32_t* const t = (side.layers_seqs_host ? *side.layers_seqs_host : *b_.seqs_host).as<uint32_t>();
  fill_seqs_table(t, rows, b.shape.slots, blocks);
  if (side.seqs_host)   // the split head's copy
    std::memcpy(side.seqs_host->ptr(), t, seqs_table_words(rows, b.shape.slots) * sizeof(uint32_t));
  return b;
}

void DFlashDrafter::attach_target(l0::Context& ctx, const loader::LoadedModel& target, const l0::Mem& control,
                                  uint32_t max_len) {
  attach_target(ctx, dflash_target(target), control, max_len);
}

void DFlashDrafter::attach_target(l0::Context& ctx, const DFlashTarget& target, const l0::Mem& control,
                                  uint32_t max_len) {
  require(draft_ == nullptr, "attach() twice");
  require(max_len == b_.max_len, "the target's max_len " + std::to_string(max_len) +
                                     " is not the drafter's buffers' " + std::to_string(b_.max_len));
  draft_ = std::make_unique<CapturedStep>(build_dflash_draft(ctx, w_, target, b_, control));
}

void DFlashDrafter::attach_sessions(l0::Context& ctx, const DFlashTarget& target,
                                    const std::vector<const l0::Mem*>& controls) {
  require(draft_ != nullptr && head_ == nullptr && drafts_.empty(), "attach_sessions() before attach_target or twice");
  require(controls.size() + 1 == sessions(), std::to_string(controls.size()) + " further Controls for " +
                                                 std::to_string(sessions()) + " sessions");
  for (uint32_t q = 1; q < sessions(); ++q)
    drafts_.push_back(build_dflash_draft(ctx, w_, target, b_, controls[q - 1]->ptr(), q));
}

void DFlashDrafter::attach_split(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                                 const std::vector<const l0::Mem*>& layers_control,
                                 const std::vector<const l0::Mem*>& head_control, uint32_t max_len,
                                 std::array<const loader::DeviceWeight*, 2> halves) {
  require(draft_ == nullptr, "attach() twice");
  require(w_.candidate_head && w_.desc.v2() && w_.sel_proj && w_.pred && w_.succ,
          "the split draft is a DFlash 2 drafter with the candidate head");
  require(layers_control.size() == sessions() && head_control.size() == sessions(),
          "a pair of Controls a session (" + std::to_string(sessions()) + ")");
  require(max_len == b_.max_len, "the target's max_len " + std::to_string(max_len) +
                                     " is not the drafter's buffers' " + std::to_string(b_.max_len));
  l0::CmdList imm = l0::CmdList::immediate(head);
  const auto moved = [&](const l0::Mem& m) {   // a copy on the head's card (the layers' card's freed by the caller)
    auto c = std::make_unique<l0::Mem>(head, l0::MemKind::Device, m.size());
    imm.copy(c->ptr(), m.ptr(), m.size());
    return c;
  };
  auto sel = std::make_unique<loader::DeviceWeight>(loader::DeviceWeight{
      std::move(*moved(w_.sel_proj->mem)), w_.sel_proj->scales ? moved(*w_.sel_proj->scales) : nullptr,
      w_.sel_proj->shape, w_.sel_proj->kind});
  w_.sel_proj = std::move(sel);
  w_.pred = moved(*w_.pred);
  w_.succ = moved(*w_.succ);
  // the head card's rows: x, the candidates, cand / unary / hid; the halves' logits and tpart (card 1's half), card 0's
  // and card 1's top 16
  constexpr size_t N = kernels::dflash::kTpVocabHalf;
  const size_t logits = b_.logits.size() / b_.head_rows * N;
  for (const size_t z : {b_.x.size(), b_.candidate->size(), b_.cand.size(), b_.unary.size(), b_.hid->size(), logits,
                         b_.tpart.size(), b_.cand.size(), b_.unary.size(), b_.cand.size(), b_.unary.size()})
    head_mem_.push_back(std::make_unique<l0::Mem>(head, l0::MemKind::Device, z));
  hs_ = {head_mem_[0].get(), head_mem_[1].get(), head_mem_[2].get(), head_mem_[3].get(), head_mem_[4].get()};
  require(halves[0] && halves[1] && w_.candidate_bits == 2 && w_.candidate_head->shape.N == 2 * N &&
              halves[0]->shape.N == N && halves[1]->shape.N == N,
          "the split draft takes the target head's two int8 vocabulary halves of 124160 rows and the 2-bit copy of "
          "the whole");
  // the 2-bit copy's 16-row tiles are row-block-major: card 1's rows are its second half's bytes
  const size_t rows = N / 16 * (w_.candidate_head->shape.K / 64) * 72 * 4;
  require(w_.candidate_head->mem.size() == 2 * rows, "the 2-bit candidate copy is not [248320 / 16][K / 64][72] u32");
  head_mem_.push_back(std::make_unique<l0::Mem>(head, l0::MemKind::Device, rows));
  imm.copy(head_mem_.back()->ptr(), static_cast<const uint8_t*>(w_.candidate_head->mem.ptr()) + rows, rows);
  x_ready_ = std::make_unique<l0::SyncEvent>(layers, std::vector<const l0::Context*>{&layers, &head});
  c_ready_ = std::make_unique<l0::SyncEvent>(layers, std::vector<const l0::Context*>{&layers, &head});
  hs_.heads[0] = halves[0];
  hs_.heads[1] = halves[1];
  hs_.rows1 = head_mem_[11].get();
  hs_.logits = head_mem_[5].get();
  hs_.tpart = head_mem_[6].get();
  hs_.cand0 = head_mem_[7].get();
  hs_.unary0 = head_mem_[8].get();
  hs_.cand1 = head_mem_[9].get();
  hs_.unary1 = head_mem_[10].get();
  hs_.x_ready = x_ready_->handle();
  hs_.c_ready = c_ready_->handle();
  draft_ = std::make_unique<CapturedStep>(build_dflash_draft_layers(layers, w_, target, b_, *layers_control[0], hs_));
  head_ = std::make_unique<CapturedStep>(build_dflash_draft_head(head, w_, target, b_, *head_control[0], hs_));
  for (uint32_t q = 1; q < sessions(); ++q) {
    drafts_.push_back(build_dflash_draft_layers(layers, w_, target, b_, *layers_control[q], hs_, q));
    heads_.push_back(build_dflash_draft_head(head, w_, target, b_, *head_control[q], hs_, q));
  }
}

void DFlashDrafter::attach_split_rows(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                                      const std::vector<const l0::Mem*>& layers_control,
                                      const std::vector<const l0::Mem*>& head_control) {
  require(head_ != nullptr && batched_.empty() && layers_control.size() == sessions() &&
              head_control.size() == sessions() && sessions() >= 2,
          "attach_split_rows() before attach_split, twice, or not a pair of Controls a session");
  require(sessions() <= kernels::dflash::kSeqsWide || b_.draft_rows == kernels::dflash::kSeqsRowsWide,
          "past 8 requests the batched draft is the int4 drafter's (its eight-block lists): use the packed int4 "
          "drafter, or --max-num-seqs 8");
  std::vector<const void*> lc, hc;
  for (uint32_t q = 0; q < sessions(); ++q) {
    lc.push_back(layers_control[q]->ptr());
    hc.push_back(head_control[q]->ptr());
  }
  // past kSeqs sessions two groups (each of 2..kSeqs, past kSeqsWide sessions of up to kSeqsWide), a pair of lists each,
  // and the pairs over every session: past kSeqsWide sessions one of 64 rows, which holds every request's block at K 3
  group1_ = sessions() > kernels::dflash::kSeqs ? (sessions() + 1) / 2 : 0;
  const auto own = [&](l0::Context& ctx, l0::MemKind kind, size_t bytes) {
    head_mem_.push_back(std::make_unique<l0::Mem>(ctx, kind, bytes));
    if (kind == l0::MemKind::Host) std::memset(head_mem_.back()->ptr(), 0, bytes);
    return head_mem_.back().get();
  };
  for (uint32_t g = 0; g < (group1_ ? 2u : 1u); ++g) {
    DFlashHeadSide& s = sides_[g] = hs_;
    // the head's df_select reads the row table on its own card: rows_table() writes this copy beside the layers' one
    s.seqs = own(head, l0::MemKind::Device, b_.seqs->size());
    s.seqs_host = own(head, l0::MemKind::Host, b_.seqs->size());
    if (g == 1) {
      s.x = own(head, l0::MemKind::Device, hs_.x->size());
      s.candidate = own(head, l0::MemKind::Device, hs_.candidate->size());
      s.layers_seqs = own(layers, l0::MemKind::Device, b_.seqs->size());
      s.layers_seqs_host = own(layers, l0::MemKind::Host, b_.seqs->size());
    }
    rows_ready_[g] = std::make_unique<l0::SyncEvent>(layers, std::vector<const l0::Context*>{&layers, &head});
    s.rows_ready = rows_ready_[g]->handle();
  }
  // group g's sessions (kEvery: every one)
  const auto part = [&](const std::vector<const void*>& c, uint32_t g) {
    return g == 0 && group1_ ? std::vector<const void*>(c.begin(), c.begin() + group1_)
           : g == 1          ? std::vector<const void*>(c.begin() + group1_, c.end())
                             : c;
  };
  // a pair of lists a group at each of its rows; past kSeqs sessions also the pairs over every session
  for (const uint32_t g : {0u, 1u, kEvery}) {
    if (g == 1 && !group1_) continue;
    const uint32_t z0 = g == 1 ? group1_ : 0;
    for (const uint32_t rows : list_rows(g))
      batched_.push_back(
          {g, {rows, kernels::dflash::seqs_blocks(group_slots(g))},
           std::make_unique<CapturedStep>(
               build_dflash_draft_layers_seqs(layers, w_, target, b_, part(lc, g), sides_[g == 1], {}, z0, rows)),
           std::make_unique<CapturedStep>(
               build_dflash_draft_head_seqs(head, w_, target, b_, part(hc, g), sides_[g == 1], {}, z0, rows))});
  }
  bind_table(DraftSplit::LayersHead);
  build_rows_projection(layers);   // on the layers' card: the taps, the rings and the projection lists are there
}

const DFlashDraftOut& DFlashDrafter::draft_with(std::function_ref<void(l0::CmdList&)> layers,
                                                std::function_ref<void(l0::CmdList&)> head, uint32_t k,
                                                float temperature, uint64_t seed) {
  require(head_ != nullptr, "the split draft before attach_split");
  require(k >= 1 && k <= max_k_, "k " + std::to_string(k) + " is outside 1.." + std::to_string(max_k_));
  set_draft_params(*ses().ctl(), w_.desc, k, temperature, seed);
  x_ready_->host_reset();
  c_ready_->host_reset();
  layers(cur_ == 0 ? draft_->list : drafts_.at(cur_ - 1).list);
  head(cur_ == 0 ? head_->list : heads_.at(cur_ - 1).list);
  const DFlashDraftOut& out = *ses().readback();
  require(out.k == k, "the split draft drafted " + std::to_string(out.k) + " ids, not " + std::to_string(k));
  return out;
}

const DFlashDraftOut& DFlashDrafter::draft(Engine& e, uint32_t k, float temperature, uint64_t seed) {
  require(engine_ == &e, "draft() before attach() to this engine");
  require(e.selected() == cur_, "the drafter's session is not the engine's selected slot");
  e.draft_end();   // its lists copy the control block written below back at their end
  require(k <= e.max_verify_k(),
          "k " + std::to_string(k) + " is outside 1.." + std::to_string(std::min(max_k_, e.max_verify_k())) +
              " at pos " + std::to_string(e.pos()));
  if (wide_block()) e.control()->wide_cur[0] = e.control()->cur_token[0];   // DSpine's anchor word
  return draft_with([&e](l0::CmdList& list) { e.replay_aux(list); }, k, temperature, seed);
}

const DFlashDraftOut& DFlashDrafter::draft_with(std::function_ref<void(l0::CmdList&)> replay, uint32_t k,
                                                float temperature, uint64_t seed) {
  require(draft_ != nullptr && head_ == nullptr,
          "draft before attach (a split draft runs on two cards: draft_with(layers, head))");
  require(k >= 1 && k <= max_k_, "k " + std::to_string(k) + " is outside 1.." + std::to_string(max_k_));
  set_draft_params(*ses().ctl(), w_.desc, k, temperature, seed);
  replay(cur_ == 0 ? draft_->list : drafts_.at(cur_ - 1).list);
  const DFlashDraftOut& out = *ses().readback();
  require(out.k == k, "the draft list drafted " + std::to_string(out.k) + " ids, not " + std::to_string(k));
  if (b_.pairs.on()) b_.pairs.drafted(cur_, 0, b_.hid_slices(), kernels::dflash::kM, 0);
  return out;
}

uint32_t DFlashDrafter::window() const {
  uint32_t w = 0;
  for (uint32_t l = 0; l < w_.desc.layers; ++l)
    w = std::max(w, w_.desc.window[l] ? w_.desc.window[l] : std::numeric_limits<uint32_t>::max());
  return w;
}

l0::CmdList& DFlashDrafter::projection(uint32_t pos, uint32_t n) {
  const uint32_t rows = std::max(w_.desc.block, kernels::dflash::kM);   // the list's rows: DSpine's 16
  require(n >= 1 && n <= rows, "a projection takes 1.." + std::to_string(rows) + " rows, not " + std::to_string(n));
  require(size_t(pos) + n <= size_t(b_.max_len) + rows,
          "positions " + std::to_string(pos) + " + " + std::to_string(n) + " are past the RoPE table");
  DFlashCtl& c = *ses().ctl();
  c.proj_pos = pos;
  c.proj_n = n;
  return cur_ == 0 ? project_.list : projects_.at(cur_ - 1).list;
}

l0::CmdList& DFlashDrafter::projection_none() {
  ses().ctl()->proj_n = 0;
  return cur_ == 0 ? project_.list : projects_.at(cur_ - 1).list;
}

bool DFlashDrafter::project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps,
                                 uint32_t pos, uint32_t n) {
  return dflash::project_wide(cx, kc, s, w_, b_, taps, pos, n, cur_);
}

bool DFlashDrafter::project_wide(prefill::Context& cx, prefill::KernelCache& kc, const WideScratch& s, const void* taps,
                                 uint32_t pos, uint32_t n) {
  return dflash::project_wide(cx, kc, s, w_, b_, taps, pos, n, cur_);
}

}  // namespace runtime::dflash
