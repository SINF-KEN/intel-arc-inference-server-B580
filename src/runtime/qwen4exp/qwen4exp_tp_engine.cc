#include "runtime/qwen4exp/qwen4exp_tp_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <print>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <format>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <utility>

#include "common/chrome_trace.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/error.h"
#include "l0/kernel.h"
#include "l0/module.h"
#include "loader/qwen4exp_ple_hash.h"
#include "model/qwen4exp.h"
#include "runtime/prefill/profile.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"
#include "runtime/qwen4exp/qwen4exp_media.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_card.h"

// qwen4exp_tp_engine.cc - the header has the contract.
namespace runtime::qwen4exp {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
}  // namespace

Qwen4ExpTpEngine::Qwen4ExpTpEngine(l0::Context& d0, l0::Context& d1, loader::Q4LoadedModel model, uint32_t max_len,
                                   const Q4TpOptions& opt, CpuExperts::Mode cpu_experts, TapDrafter* drafter,
                                   const CpuExperts* cpu_pool_of)
    : model_(std::move(model)), max_len_(max_len), opt_(opt), drafter_(drafter) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (!model_.placement.tp || model_.parts.size() != 2)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpTpEngine: the model was not loaded at the tp placement");
  layer_slice_ = prefill_layer_slice();
  for (uint32_t c = 0; c < 2; ++c) {
    const model::Qwen4ExpDesc half = model::q4_tp_card(d, c);
    top_variant_[c] = TopLogits::variant(half.vocab, half.vocab_used);
  }
  if (model_.max_len != max_len)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: the model was loaded with max_len " +
                             std::to_string(model_.max_len) + ", the engine asked for " + std::to_string(max_len));
  if (d1.handle() != d0.handle())
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpTpEngine: card 1 is not a view of card 0's context");
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0))
    throw std::runtime_error("--parallel tp: the cards cannot access each other's memory (zeDeviceCanAccessPeer is "
                             "false), and each card's all-reduce writes the other's. Peer access needs the P2P-capable "
                             "kernel and both cards under one root complex (docs/01-hardware.md)");
  if (opt_.timeout_ms == 0 || opt_.spin_limit == 0)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpTpEngine: the waits need non-zero bounds");
  if (!model_.parts[0].embed) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: no embedding table loaded");
  const bool mtp = model_.mtp;
  if (mtp && (model_.parts[0].mtp || !model_.parts[1].mtp || !model_.parts[1].mtp_fc || !model_.parts[1].mtp_mixer))
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: the MTP head under tensor parallel is card 1's, whole "
                             "(the Split placement)");
  if (drafter_ && mtp)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpTpEngine: the DFlash drafter serves in place of the MTP "
                                "head (load without the head)");
  const uint32_t seqs = d.seqs;
  if (seqs == 0 || seqs > kMaxSeqs)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpTpEngine: " + std::to_string(seqs) + " requests, 1 to " +
                                std::to_string(kMaxSeqs));
  const bool spec = mtp || drafter_;
  if (pooled(d))   // several requests: one KV page pool a card (the head's on card 1), one host pool for both
    for (uint32_t r = 0; r < 2; ++r) {
      const model::Qwen4ExpDesc& c = card_descs_.emplace_back(model::q4_tp_card(d, r));
      pools_.push_back(std::make_unique<Qwen4ExpPool>(r ? d1 : d0, c, model::Q4Placement::one(c), 0, max_len,
                                                      mtp && r == 1 ? &d : nullptr));
    }
  if (pooled(d)) pool_.emplace(pool_pages(d, max_len), seqs, kv_pages(max_len));
  // several requests: a drafter session each (on card 0, beside its layers), its verify lists' taps its own
  sub_block_ = runtime::prefix_sub_block(kBlock);
  if (drafter_ && seqs > 1) drafter_->add_turn_sessions(d0, seqs);
  // each request built in turn as the selected one (request 0 selected last)
  for (seq_ = 0; seq_ < seqs; ++seq_) {
    seqs_.push_back(std::make_unique<Seq>());
    q().index = seq_;
    if (drafter_) drafter_->select(seq_);
    q().cards[0] = std::make_unique<Card>(d0, d, 0, max_len, spec, false);
    q().cards[1] = std::make_unique<Card>(d1, d, 1, max_len, spec, mtp);
    if (!top_variant_[0].empty() && !top_variant_[1].empty())
      for (uint32_t c = 0; c < 2; ++c) q().cards[c]->make_top(top_variant_[c], q().cards[0]->desc.vocab);
    for (uint32_t r = 0; r < 2 && !pools_.empty(); ++r) {   // its KV in the card's pool, through its page table
      q().cards[r]->buffers.pool = pools_[r].get();
      q().cards[r]->buffers.pages = pools_[r]->table(seq_);
    }
    // --n-gram-location ssd: one staging, both cards' gathers read it (as both read the one table)
    if (model_.ple_reader) {
      q().ple = std::make_unique<Q4PleStage>(d0, *model_.ple_reader, d, q().cards[0]->buffers.rows);
      q().ple_ready = std::make_unique<l0::SyncEvent>(d0, std::vector<const l0::Context*>{&d0, &d1});
      for (auto& c : q().cards) {
        c->buffers.ple_stage = q().ple->rows();
        c->buffers.ple_ready = q().ple_ready->handle();
      }
    }
    wire(q().cards, false);
    if (mtp) {   // the head's buffers on card 1, the draft steps' event and card 0's draft Control
      q().mtp = std::make_unique<Qwen4ExpMtpBuffers>(d1, d, max_len, kWideRows);
      if (!pools_.empty()) q().mtp->pool = pools_[1].get();
      q().mtp_bind.bufs = q().mtp.get();
      q().mtp_bind.embed = model_.parts[0].embed->ptr();   // the table in host RAM
      q().draft_ev = std::make_unique<l0::SyncEvent>(d0, std::vector<const l0::Context*>{&d0, &d1});
      Card& c0 = *q().cards[0];
      c0.dctl = std::make_unique<l0::Mem>(d0, l0::MemKind::Shared, tp_card_sizes(d, true, true).dctl);
      for (auto& c : q().cards) c->binding.draft_ready = q().draft_ev->handle();
      c0.binding.peer_x = q().cards[1]->buffers.x.ptr();
      c0.binding.draft_ctl = c0.dctl->ptr();
    }
    if (spec) wire(q().cards, true);   // the wide-form lists' crossings
    if (model_.desc.has_ple()) ple_init();   // the request's own scratch
    if (seq_ == 0) expert_check();
    if (cpu_experts != CpuExperts::Mode::Off) {   // Qwen4ExpEngine's rule (each request its route, one CPU pool)
      // the CPU route only at its widths, or asked for by name (which refuses any other model); none for int3 experts
      // (the CPU computes int4 blocks only: the cards read an int3 export's host experts through the table)
      if (!model_.desc.forms.any_int3() && CpuExperts::has_host_experts(model_) &&
          (CpuExperts::built_for(model_.desc) || cpu_experts == CpuExperts::Mode::All))
        q().cpu = std::make_unique<CpuExperts>(std::vector<l0::Context*>{&d0, &d1}, model_, cpu_experts,
                                               seq_ ? seqs_[0]->cpu.get() : cpu_pool_of);
      else if (cpu_experts == CpuExperts::Mode::All && seq_ == 0)   // asked for by name (auto is silent)
        std::fprintf(stderr, "experts: every routed expert is on the cards, so there is nothing for the CPU to compute "
                     "(--host-experts cpu has no effect)\n");
    }
    const auto build_card_traced = [&](uint32_t r, ListSpec ls, const MtpBinding* hb, const Q4TpBinding* tb) {
      Card& c = *q().cards[r];
      std::unique_ptr<ProfileEvents> prof;
      if (c.trace_anchor && !ls.prof) {
        prof = std::make_unique<ProfileEvents>(c.ctx);
        ls.prof = prof.get();
      }
      CapturedStep built = build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, ls, hb, tb);
      if (prof) c.trace_profs.emplace(built.list.handle(), Card::TraceList{std::move(prof), built.labels});
      return built;
    };
    for (uint32_t r = 0; r < 2; ++r) {
      ListSpec ls;
      ls.card = r;
      q().cards[r]->step.emplace(build_card_traced(r, ls, nullptr, &q().cards[r]->binding));
      if (q().cpu) {
        ls.cpu = q().cpu.get();
        q().cards[r]->step_cpu.emplace(build_card_traced(r, ls, nullptr, &q().cards[r]->binding));
      }
    }
    if (spec)
      for (uint32_t r = 0; r < 2; ++r) {
        Card& c = *q().cards[r];
        const MtpBinding* hb = mtp ? &q().mtp_bind : nullptr;
        for (uint32_t M = 1; M <= kVerifyRows; ++M) {
          ListSpec ls;
          ls.kind = ListKind::Verify;
          ls.M = M;
          ls.opt.force_per_row_moe = opt_.per_row_moe;
          if (drafter_ && r == 0) {   // H is replicated: card 0 taps every layer for the drafter's layers beside it
            ls.df_taps = drafter_->taps().ptr();
            ls.df_layers = &drafter_->tap_layers();
          }
          c.verify.push_back(build_card_traced(r, ls, hb, &c.binding));
          if (q().cpu) {
            ls.cpu = q().cpu.get();
            ls.card = r;
            c.verify_cpu.push_back(build_card_traced(r, ls, hb, &c.binding));
          }
        }
        for (uint32_t i = 0; mtp && i < kMaxDraft; ++i) {
          ListSpec ls;
          ls.kind = ListKind::Draft;
          ls.draft = i;
          ls.select = i == 0;   // steps 1.. reuse step 0's selection
          c.drafts.push_back(build_card_traced(r, ls, &q().mtp_bind, &c.binding));
        }
        ListSpec ls;
        ls.kind = ListKind::GdnFlush;
        c.flush.emplace(build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, ls, nullptr,
                              &c.binding));
      }
    if (drafter_ && seq_ == 0)
      df_staging_ = std::make_unique<l0::Mem>(d1, l0::MemKind::Device,
                                              df_staging_bytes(d.hidden, uint32_t(drafter_->tap_layers().size()),
                                                               df_staging_rows(drafter_->window(), d.seqs,
                                                                               kTpPfChunks * model_.pf_rows)));
    if (drafter_ && seq_ == 0)
      df_staging0_ = std::make_unique<l0::Mem>(
          d0, l0::MemKind::Device,
          df_staging_bytes(d.hidden, uint32_t(drafter_->tap_layers().size()), drafter_->window()));
    // The 16-row list a card, where its binaries are built (B70_VERIFY_M8): one marker names the block.
    // (none for a dense model, whose MLP has no 16-row form). Not at Qwen4-35B-A3B's widths: a long prompt after a
    // request whose decode ran the 16-row list faulted card 0 at the start of its prompt pass (writes to unmapped
    // addresses, both cards lost; repeat request then a 31k prompt, 3 of 3), and passed 3 of 3 without the list.
    wide_ = mtp && !model_.desc.dense() &&
            !kernels::qwen4exp::is_set(kernels::qwen4exp::shapes(d), kernels::qwen4exp::kQwen4Moe) &&
            std::ifstream(kernels::path(kernels::qwen4exp::tp_wide_moe_cross_variant(0, kWideRows, kernels::qwen4exp::shapes(d)))).good();
    for (uint32_t r = 0; wide_ && r < 2; ++r) {
      Card& c = *q().cards[r];
      ListSpec ls;
      ls.kind = ListKind::Wide;
      ls.M = kWideRows;
      c.wide.emplace(build_card_traced(r, ls, &q().mtp_bind, &c.binding_w));
      if (q().cpu) {
        ls.cpu = q().cpu.get();
        ls.card = r;
        c.wide_cpu.emplace(build_card_traced(r, ls, &q().mtp_bind, &c.binding_w));
      }
    }
    // The 8-row verify lists at M = 5..8 a card (the drafter's 4..7 drafts; with the head for its tests only:
    // Q4TpOptions::eight_rows), where their binaries are built (B70_VERIFY_M8): one marker names the block.
    eight_ = (drafter_ || (mtp && opt_.eight_rows)) && !model_.desc.dense() &&
             std::ifstream(kernels::path(kernels::qwen4exp::tp_wide_moe_cross_variant(0, kDfRows, kernels::qwen4exp::shapes(d)))).good();
    for (uint32_t r = 0; eight_ && r < 2; ++r) {
      Card& c = *q().cards[r];
      const MtpBinding* hb = mtp ? &q().mtp_bind : nullptr;
      for (uint32_t M = kVerifyRows + 1; M <= kDfRows; ++M) {
        ListSpec ls;
        ls.kind = ListKind::Wide;
        ls.M = M;
        if (drafter_ && r == 0) {   // card 0 taps every layer for the drafter's layers beside it, as in the 4-row lists
          ls.df_taps = drafter_->taps().ptr();
          ls.df_layers = &drafter_->tap_layers();
        }
        c.eight.push_back(build_card_traced(r, ls, hb, &c.binding_w));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          ls.card = r;
          c.eight_cpu.push_back(build_card_traced(r, ls, hb, &c.binding_w));
        }
      }
    }
    // the wide-form lists' commit list a card
    for (uint32_t r = 0; (wide_ || eight_) && r < 2; ++r) {
      Card& c = *q().cards[r];
      c.commit_ctl = std::make_unique<l0::Mem>(c.ctx, l0::MemKind::Host, sizeof(Control));
      std::memset(c.commit_ctl->ptr(), 0, sizeof(Control));
      if (model_.parts[r].mtp) {
        c.commit_hctl = std::make_unique<l0::Mem>(c.ctx, l0::MemKind::Host, sizeof(Control));
        std::memset(c.commit_hctl->ptr(), 0, sizeof(Control));
      }
      ListSpec cs;
      cs.kind = ListKind::WideCommit;
      cs.commit_ctl = c.commit_ctl->ptr();
      cs.commit_hctl = c.commit_hctl ? c.commit_hctl->ptr() : nullptr;
      c.wide_commit.emplace(build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, cs,
                                  mtp ? &q().mtp_bind : nullptr, &c.binding_w));
    }
    reset();
  }
  // One warm-up step a request: a list's first submission makes every host allocation its kernels reach resident (the
  // expert mirrors, the PLE table), which can hold one card past the other's bounded wait - and each request's lists
  // run on its own cards' queues, so request 0's warm-up does not cover the others' first step. Its result is
  // discarded (each request was reset above, and is again after it); a second failure is a real one.
  for (seq_ = 0; seq_ < seqs; ++seq_) {
    set_token(0);
    for (auto& c : q().cards) c->ctl->n_active = 1;
    try {
      submit(&*q().cards[0]->step, &*q().cards[1]->step);
    } catch (const std::runtime_error&) {
    }
    reset();
  }
  seq_ = 0;
  if (drafter_) drafter_->select(0);
}

void Qwen4ExpTpEngine::wire(std::array<std::unique_ptr<Card>, 2>& cards, bool wide) {
  for (uint32_t r = 0; r < 2; ++r) {
    Card& c = *cards[r];
    Card& peer = *cards[1 - r];
    if (wide) {   // the wide-form lists' crossings: the narrow ones' roles over their own landings and counters
      c.link_w = c.link;
      c.moe_w = c.moe;
      c.link_w.peer_land = peer.land_ow->ptr();
      c.link_w.land = c.land_ow->ptr();
      c.link_w.send_ctr = c.ctr_sow->ptr();
      c.link_w.fold_ctr = c.ctr_fow->ptr();
      c.moe_w.peer_land = peer.land_mw->ptr();
      c.moe_w.land = c.land_mw->ptr();
      c.moe_w.send_ctr = c.ctr_smw->ptr();
      c.moe_w.fold_ctr = c.ctr_fmw->ptr();
      c.binding_w = c.binding;   // the rotation's mailboxes as the narrow lists'
      c.binding_w.link = &c.link_w;
      c.binding_w.moe = &c.moe_w;
      continue;
    }
    for (TpLink* t : {&c.link, &c.moe}) {
      const bool m = t == &c.moe;
      t->rank = r;
      t->folded = false;
      t->peer_land = (m ? peer.land_m : peer.land_o).ptr();
      t->land = (m ? c.land_m : c.land_o).ptr();
      t->send_ctr = (m ? c.ctr_sm : c.ctr_so).ptr();
      t->fold_ctr = (m ? c.ctr_fm : c.ctr_fo).ptr();
      t->state = c.state.ptr();   // one record of the first failure
      t->spin_limit = opt_.spin_limit;
      t->vocab_used = c.desc.vocab_used;
    }
    c.binding.link = &c.link;
    c.binding.moe = &c.moe;
    c.binding.slots = c.slots.ptr();
    if (c.rot_box) {
      c.binding.rot_box = c.rot_box->ptr();
      c.binding.peer_rot_box = peer.rot_box->ptr();
    }
    c.binding.card = &c.desc;
    c.binding.embed = model_.parts[0].embed->ptr();   // the table in host RAM: both cards gather its row there
  }
}

// The expert tier's table form on each card: the loader's sampled block words read through the card's table
// (q4_expert_check with the host indirect-access flag, as the MoE launches reach the mirrors), held to the
// checkpoint's halves. B70_Q4_EXPERT_CHECK=off skips it (tests only).
void Qwen4ExpTpEngine::expert_check() {
  if (const char* v = std::getenv("B70_Q4_EXPERT_CHECK"); v && std::string(v) == "off") return;
  if (model_.desc.dense()) return;   // no routed experts: no table, nothing to check
  for (uint32_t r = 0; r < 2; ++r) {
    const loader::Q4DevicePart& P = model_.parts[r];
    Card& c = *q().cards[r];
    const uint32_t n = uint32_t(P.check_words.size());
    if (n == 0 || P.check_idx.size() != n || P.check_off.size() != n || !P.expert_table)
      throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine: card " + std::to_string(r) +
                             " has the table form but no load-check samples");
    l0::Mem idx(c.ctx, l0::MemKind::Device, size_t(n) * 4), off(c.ctx, l0::MemKind::Device, size_t(n) * 4),
        out(c.ctx, l0::MemKind::Device, size_t(n) * 8);
    c.imm.copy(idx.ptr(), P.check_idx.data(), size_t(n) * 4);
    c.imm.copy(off.ptr(), P.check_off.data(), size_t(n) * 4);
    {
      l0::Module mod(c.ctx, kernels::path(kernels::qwen4exp::expert_check_variant()));
      l0::Kernel k = mod.kernel("q4_expert_check");
      k.group_size(kernels::qwen4exp::kExpertCheckWg);
      k.indirect_host();
      k.arg_ptr(0, P.expert_table->ptr());
      k.arg_ptr(1, idx.ptr());
      k.arg_ptr(2, off.ptr());
      k.arg_ptr(3, out.ptr());
      k.arg<uint32_t>(4, n);
      l0::CmdList list = l0::CmdList::regular(c.ctx);
      list.launch(k, (n + kernels::qwen4exp::kExpertCheckWg - 1) / kernels::qwen4exp::kExpertCheckWg);
      list.close();
      c.queue.execute(list, &c.fence);
      c.fence.wait();
    }
    std::vector<uint64_t> got(n);
    c.imm.copy(got.data(), out.ptr(), size_t(n) * 8);
    for (uint32_t g = 0; g < n; ++g)
      if (got[g] != P.check_words[g])
        throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: card " + std::to_string(r) + " reads table entry " +
                                 std::to_string(P.check_idx[g]) + " at byte " + std::to_string(P.check_off[g]) +
                                 " as a different word than the checkpoint's half - the expert upload or its table "
                                 "address is wrong (or a pinned page is aliased or unmapped). Load again; if it "
                                 "repeats, report it with this line");
    words_checked_ += n;
  }
}

Qwen4ExpTpEngine::~Qwen4ExpTpEngine() {
  for (const std::unique_ptr<Seq>& r : seqs_)   // never free buffers under a running list
    for (auto& c : r->cards)
      if (c && c->pending) c->fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull);
}

thread_local uint64_t Qwen4ExpTpEngine::bound_serial_ = 0;
thread_local uint32_t Qwen4ExpTpEngine::bound_seq_ = 0;

void Qwen4ExpTpEngine::select(uint32_t seq) {
  if (seq >= seqs_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpTpEngine::select: request " + std::to_string(seq) + " of " +
                            std::to_string(seqs_.size()));
  seq_ = seq;
}
void Qwen4ExpTpEngine::bind(uint32_t seq) {
  if (seq >= seqs_.size())
    throw std::out_of_range("runtime::qwen4exp::Qwen4ExpTpEngine::bind: request " + std::to_string(seq) + " of " +
                            std::to_string(seqs_.size()));
  bound_serial_ = serial_;
  bound_seq_ = seq;
}

// --- the KV page pool (several requests): Qwen4ExpEngine's, over both cards ----------------------------------------
uint32_t Qwen4ExpTpEngine::pages_free() const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? pool_->pages_free() : 0;
}
uint32_t Qwen4ExpTpEngine::pages_held(uint32_t seq) const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? uint32_t(pool_->pages_of(seq).size()) : 0;
}
std::vector<uint32_t> Qwen4ExpTpEngine::pool_pages_of(uint32_t seq) const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? pool_->pages_of(seq) : std::vector<uint32_t>{};
}
std::vector<uint32_t> Qwen4ExpTpEngine::read_page_table(uint32_t card, uint32_t seq) {
  std::vector<uint32_t> t(pages_held(seq));
  if (!t.empty()) q().cards.at(card)->imm.copy(t.data(), pools_.at(card)->table(seq), t.size() * 4);
  return t;
}
void Qwen4ExpTpEngine::need_pages(uint32_t upto, const char* what) {
  if (take_pages(upto)) return;
  const std::lock_guard lock(pool_mu_);
  throw std::runtime_error(std::format("runtime::qwen4exp::Qwen4ExpTpEngine: {} up to position {:d} needs {:d} more KV pages, "
                                       "the pool has {:d} free of {:d}", what, upto,
                                       kv_pages(upto) - uint32_t(pool_->pages_of(q().index).size()),
                                       pool_->pages_free(), pool_->pages_total()));
}

bool Qwen4ExpTpEngine::take_pages(uint32_t upto) {
  Seq& r = q();
  if (!pool_) {   // one request: what reset zeroes
    r.kv_end = std::max(r.kv_end, upto);
    return true;
  }
  const std::lock_guard lock(pool_mu_);
  const std::vector<uint32_t>& t = pool_->pages_of(r.index);
  const size_t had = t.size();
  if (!pool_->take(r.index, upto)) return false;
  if (t.size() > had)   // the new entries, the same on both cards
    for (uint32_t c = 0; c < 2; ++c)
      r.cards[c]->imm.copy(pools_[c]->table(r.index) + had, t.data() + had, (t.size() - had) * 4);
  r.kv_end = std::max(r.kv_end, upto);
  return true;
}
uint32_t Qwen4ExpTpEngine::pages_borrowed() const {
  const std::lock_guard lock(pool_mu_);
  return pool_ ? pool_->pages_total() - pool_->pages_base() : 0;
}
uint32_t Qwen4ExpTpEngine::pool_ceiling() const {
  return !pools_.empty() && pools_[0]->elastic ? pools_[0]->elastic->ceiling() : kv_pool_pages();
}
uint32_t Qwen4ExpTpEngine::pages_in_last(uint32_t seq) const {
  const std::lock_guard lock(pool_mu_);
  if (!pool_ || pool_->pages_total() == pool_->pages_base()) return 0;
  return pool_->held_from(seq, pool_->pages_total() - pools_[0]->elastic->seg_pages());
}
std::vector<SnapRun> Qwen4ExpTpEngine::kv_runs_of(uint32_t begin, uint32_t end) const {
  const model::Q4Placement one = model::Q4Placement::one(model_.desc);
  if (!pool_) return kv_runs(model_.desc, one, max_len_, begin, end, mtp());
  const std::lock_guard lock(pool_mu_);
  return paged_kv_runs(model_.desc, one, pools_[0]->rows, begin, end, mtp(), pool_->pages_of(q().index));
}

CapturedStep Qwen4ExpTpEngine::build_card(uint32_t r, ProfileEvents* prof, const CpuExperts* cpu) {
  Card& c = *q().cards[r];
  ListSpec spec;
  spec.prof = prof;
  spec.cpu = cpu;
  spec.card = r;
  return build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, spec, nullptr, &c.binding);
}

// The PLE hash constants into both cards' ple_consts (the one-card engine's values; the table's page check is the
// one-card engine's, on card 0's pointer table - card 1's is its copy).
void Qwen4ExpTpEngine::ple_init() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const std::array<uint64_t, 3> mult = loader::q4_ple_multipliers(d.vocab, d.ngram, 0, d.ple_seed);
  const std::vector<uint64_t> sizes = loader::q4_ple_primes(d.ple_base, d.ple_heads, 0);
  const std::vector<uint64_t> offs = loader::q4_ple_offsets(sizes);
  std::vector<uint64_t> consts(kPleConsts, 0);
  for (uint32_t i = 0; i < 3; ++i) consts[i] = mult[i];
  for (uint32_t h = 0; h < d.ple_heads; ++h) {
    consts[3 + h] = sizes[h];
    consts[3 + d.ple_heads + h] = offs[h];
  }
  if (!model_.ple_ptrs1) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: card 1 has no PLE pointer table");
  for (auto& c : q().cards) c->imm.copy(c->buffers.ple_consts.ptr(), consts.data(), consts.size() * 8);
}

void Qwen4ExpTpEngine::reset_to_load() {
  reset();
  while (give_back_pages()) {   // the pool's segments back to the expert cache, as far as no request holds their pages
  }
  settle_experts();   // their experts' copies landed, the rows at them
  if (pf_unlend_) pf_unlend_();
  if (q().cpu) q().cpu->restore_startup();
}

void Qwen4ExpTpEngine::settle_experts() {
  const std::lock_guard running(run_mu_);   // no step runs here: the table rows change
  if (pf_lend_) pf_lend_(true);
}

void Qwen4ExpTpEngine::reset() {
  // here: Card is private to the engine: the card's own allocations are TpCardSizes', one of each name.
  static_assert(gs::buffers_problem<l0::Mem, Card, TpCardSizes>().empty(), gs::buffers_problem<l0::Mem, Card, TpCardSizes>());
  static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpTpEngine>().empty(),
                gs::buffers_problem<l0::Mem, Qwen4ExpTpEngine>());
  // settle() releases a waiting prefill list: never another request's running prompt
  const std::lock_guard running(run_mu_);
  claim();
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::reset: a prefill list is still running after " +
                             std::to_string(opt_.timeout_ms) + " ms");
  for (uint32_t r = 0; r < 2; ++r) {
    Card& c = *q().cards[r];
    if (c.pending && !c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::reset: card " + std::to_string(r) +
                               "'s last step is still running after " + std::to_string(opt_.timeout_ms) + " ms");
    c.pending = false;
  }
  for (auto& c : q().cards) {
    c->buffers.zero(c->imm, q().kv_end);
    c->zero_own();   // the crossings' landings and counters, the state words, the draft Control
    c->ctl->rope_shift = q().media ? q().media->shift : 0;   // the request's images outlive a reset
  }
  if (q().cpu) q().cpu->reset();
  if (pool_) {   // its pages back, each zeroed below the positions it wrote (before another request can take it)
    const std::lock_guard lock(pool_mu_);
    const uint32_t held = uint32_t(pool_->pages_of(q().index).size()) * kKvPage;
    for (const KvPool::Zero& z : pool_->release(q().index, std::min(q().kv_end, held)))
      for (uint32_t c = 0; c < 2; ++c) pools_[c]->zero_rows(q().cards[c]->imm, z.page, z.rows);
  }
  q().df_pending = nullptr;
  q().commit_pending = false;   // its ring writes are the zeroed state's
  if (drafter_) {   // a cold drafter (the request's session, on card 0)
    const auto df = df_use();
    drop_rows_commits();
    drafter_->reset(q().cards[0]->imm);
  }
  if (q().mtp) {
    q().mtp->zero(q().cards[1]->imm, q().kv_end);   // the head's Control, KV, keys, tail, R rows
    q().draft_ev->host_reset();
  }
  q().kv_end = 0;
  q().verify_k = kNoVerify;
  q().last_verify_m = 0;
  q().rows_at = kNoRows;
  q().draft_ids.clear();
  q().broken = false;
  lend_idle();
}

void Qwen4ExpTpEngine::fail(const std::string& what) {
  q().broken = true;
  throw std::runtime_error("tensor parallel: " + what + ". The session's state is not valid; reset() before the next step");
}

std::string Qwen4ExpTpEngine::crossing_error(const Card& c, uint32_t r, const std::string& what) {
  const uint32_t* s = c.state_host.as<uint32_t>();
  if (s[tp::kStatus] == tp::kOk) return {};
  return "card " + std::to_string(r) + "'s all-reduce " + (s[tp::kStatus] == tp::kTimeout ? "timed out" : "read a stale "
         "chunk") + " in the " + what + " (chunk " + std::to_string(s[tp::kChunk]) + ", call " +
         std::to_string(s[tp::kWant]) + ", flag " + std::to_string(s[tp::kFlag]) + ", stamp " +
         std::to_string(s[tp::kStamp]) + ", " + std::to_string(s[tp::kFailed]) + " chunks failed" +
         (s[tp::kLate] == 0u    ? std::string()
          : s[tp::kLate] == ~0u ? std::string("; the trailer never arrived")
                                : "; the trailer arrived " + std::to_string(s[tp::kLate] - 1u) + " loads later") +
         ")";
}

void Qwen4ExpTpEngine::check_crossings(const std::string& what) {
  for (uint32_t r = 0; r < 2; ++r)
    if (const std::string e = crossing_error(*q().cards[r], r, what); !e.empty()) fail(e);
}

void Qwen4ExpTpEngine::submit(CapturedStep* l0p, CapturedStep* l1p, bool wide) {
  q().rows_at = kNoRows;   // its logits are its own cards' again
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  if (q().lent) throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine: a step of a request whose buffers are lent");
  const std::lock_guard running(run_mu_);   // another request's lists are not on the cards
  if (pf_lend_) pf_lend_(false);   // no step runs here: the table rows may change
  const Control& c0 = *q().cards[0]->ctl;
  // what can refuse the step, before its PLE reads start (a refused step leaves none in flight)
  if (size_t(c0.pos) + c0.n_active > max_len_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: pos " + std::to_string(c0.pos) +
                             " exceeds max_len " + std::to_string(max_len_));
  need_pages(c0.pos + c0.n_active, "a step");   // its rows' K / V and keys
  std::array<CapturedStep*, 2> lists{l0p, l1p};
  std::array<Card::TraceList*, 2> profs{};
  std::array<bool, 2> profs_ok{false, false};
  if (q().cards[0]->trace_anchor) {
    for (uint32_t r = 0; r < 2; ++r) {
      profs[r] = q().cards[r]->trace_prof_for(lists[r]->list.handle());
      profs_ok[r] = profs[r] && q().cards[r]->reset_trace_prof(profs[r]);
    }
  }
  if (q().ple) {   // the step's reads start here; the lists wait for them before the gather (Qwen4ExpEngine::submit's rule)
    q().ple_ready->host_reset();
    q().ple->begin(c0.pos, wide ? c0.wide_cur : c0.cur_token, c0.n_active);
  }
  const uint32_t ple_rows = c0.n_active;
  std::exception_ptr ple_err;   // a failed PLE read: thrown once the step has drained
  {
    char sargs[64];
    if (common::chrome_trace::enabled()) {
      std::snprintf(sargs, sizeof(sargs), "\"pos\":%u,\"n\":%u", c0.pos, c0.n_active);
    }
    common::chrome_trace::ScopedSpan ssp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                         "step", "q4_tp_submit_wait", common::chrome_trace::enabled() ? sargs : "");
    execute_pair(l0p->list, l1p->list);
    if (q().ple) {
      try {
        q().ple->finish();
      } catch (...) {
        ple_err = std::current_exception();
      }
      q().ple_ready->host_signal();
    }
    for (uint32_t r = 0; r < 2; ++r) {
      Card& c = *q().cards[r];
      if (!c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
        fail("card " + std::to_string(r) + "'s step did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
      c.pending = false;
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    if (profs_ok[r]) q().cards[r]->emit_trace_prof(profs[r], ple_rows > 1 ? "q4_verify" : "q4_decode");
  }
  check_crossings("step");
  if (ple_err) std::rethrow_exception(ple_err);
  if (q().ple && ple_check_) {   // card 0's ids_out against the host's (card 1 computes the same from the same ids)
    std::vector<uint64_t> got(size_t(ple_rows) * Q4PleStage::kHeads);
    q().cards[0]->imm.copy(got.data(), q().cards[0]->buffers.ple_ids.ptr(), got.size() * 8);
    ++ple_checked_;
    if (std::memcmp(got.data(), q().ple->staged_ids(0), got.size() * 8) != 0) ++ple_mismatched_;
  }
  merge_heads();
  if (pf_decode_route_)
    for (uint32_t r = 0; r < 2; ++r)
      pf_decode_route_(r, q().cards[r]->imm, q().cards[r]->buffers, ple_rows, 0u);
}

void Qwen4ExpTpEngine::execute_pair(l0::CmdList& l0, l0::CmdList& l1) {
  Card& c1 = *q().cards[1];   // taken here: q() on the side thread is not the calling thread's bound request
  Card& c0 = *q().cards[0];
  // the lists, each after its card's deferred commit list in the same submission
  const bool commit = std::exchange(q().commit_pending, false);
  side_.start([&] { commit ? c1.run({c1.wide_commit->list.handle(), l1.handle()}) : c1.run({l1.handle()}); });
  try {
    commit ? c0.run({c0.wide_commit->list.handle(), l0.handle()}) : c0.run({l0.handle()});
  } catch (...) {
    side_.join();   // its task reads this frame's references
    throw;
  }
  q().cards[0]->pending = true;
  side_.join();
  c1.pending = true;
}

void Qwen4ExpTpEngine::merge_heads() {
  // The head's merge, each row: the larger value, ties to card 0 (the lower ids). The 16-row list's ids are in
  // wide_out, their values in deep_out.
  Control& a = *q().cards[0]->ctl;
  Control& b = *q().cards[1]->ctl;
  const uint32_t n = std::max<uint32_t>(1, a.n_active);
  const bool wide = n == kWideRows;
  uint32_t* ta = wide ? a.wide_out : a.out_token;
  uint32_t* tb = wide ? b.wide_out : b.out_token;
  const uint32_t* xa = wide ? a.deep_out : a.out_value;
  const uint32_t* xb = wide ? b.deep_out : b.out_value;
  for (uint32_t m = 0; m < n; ++m) {
    float va = 0.f, vb = 0.f;
    std::memcpy(&va, &xa[m], 4);
    std::memcpy(&vb, &xb[m], 4);
    ta[m] = tb[m] = vb > va ? tb[m] : ta[m];
  }
  a.cur_token[0] = b.cur_token[0] = ta[n - 1];
  if (a.pos != b.pos) fail("the cards' positions differ (" + std::to_string(a.pos) + " / " + std::to_string(b.pos) + ")");
}

void Qwen4ExpTpEngine::set_token(uint32_t id) {
  if (id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: id " + std::to_string(id) +
                             " is outside the vocabulary (" + std::to_string(model_.desc.vocab) + ")");
  for (auto& c : q().cards) c->ctl->cur_token[0] = id;
}

void Qwen4ExpTpEngine::step_plain() {
  if (q().cpu) q().cpu->before_step(1);
  if (q().cpu && q().cpu->on(1))
    submit(&*q().cards[0]->step_cpu, &*q().cards[1]->step_cpu);
  else
    submit(&*q().cards[0]->step, &*q().cards[1]->step);
}

l0::Context& Qwen4ExpTpEngine::context(uint32_t card) const { return q().cards.at(card)->ctx; }

void Qwen4ExpTpEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (!m && !kernels::qwen4exp::shapes(model_.desc).mrope) return;
  if (!kernels::qwen4exp::shapes(model_.desc).mrope)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::set_media: " + model_.desc.name +
                           " was loaded without a vision tower (Qwen4ExpDesc::mrope): its binaries take no images");
  claim();
  if (m) check_media(*m, model_.desc.hidden);
  const std::lock_guard running(run_mu_);   // another request's lists are not on the cards
  for (uint32_t r = 0; r < 2; ++r) {
    Card& c = *q().cards[r];
    if (c.pending && !c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::set_media: card " + std::to_string(r) +
                               "'s last step is still running after " + std::to_string(opt_.timeout_ms) + " ms");
    c.pending = false;
  }
  q().media = std::move(m);
  for (auto& c : q().cards) c->ctl->rope_shift = q().media ? q().media->shift : 0;
}

void Qwen4ExpTpEngine::ingest(const std::vector<uint32_t>& ids) {
  claim();
  // a step ropes its token at pos + shift and takes the table's row: a request's image tokens go through prefill()
  if (!media_decodable(q().media.get(), pos(), pos() + uint32_t(ids.size()), model_.desc.hidden))
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::ingest: this request's image tokens go through prefill()");
  for (uint32_t id : ids) {
    for (auto& c : q().cards) c->ctl->n_active = 1;
    set_token(id);
    if (spec_on())
      mtp_step1();
    else
      step_plain();
  }
}

std::vector<uint32_t> Qwen4ExpTpEngine::generate(uint32_t n,
                                               std::optional<std::function_ref<void(uint32_t)>> on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  for (auto& c : q().cards) c->ctl->n_active = 1;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = q().cards[0]->ctl->cur_token[0];
    if (spec_on())
      mtp_step1();
    else
      step_plain();
    out.push_back(id);
    if (on_token) (*on_token)(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_tok_per_s_ = n != 0 && last_gen_ms_ > 0.0 ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

uint32_t Qwen4ExpTpEngine::pending() const { return q().cards[0]->ctl->cur_token[0]; }
uint32_t Qwen4ExpTpEngine::pos() const { return q().cards[0]->ctl->pos; }
size_t Qwen4ExpTpEngine::launches(uint32_t card) const {
  const Card& c = *q().cards.at(card);
  if (q().cpu && c.step_cpu && q().cpu->on(1)) return c.step_cpu->kernel_count;
  return c.step->kernel_count;
}
const CapturedStep& Qwen4ExpTpEngine::step(uint32_t card) const { return *q().cards.at(card)->step; }

std::vector<uint16_t> Qwen4ExpTpEngine::read_H(uint32_t card) {
  Card& c = *q().cards.at(card);
  std::vector<uint16_t> h(model_.desc.hc_n());
  c.imm.copy(h.data(), c.buffers.H.ptr(), h.size() * 2);
  return h;
}

std::vector<float> Qwen4ExpTpEngine::read_logits() {
  std::vector<float> out(model_.desc.vocab);
  size_t at = 0;
  for (auto& c : q().cards) {
    c->imm.copy(out.data() + at, c->buffers.logits.ptr(), size_t(c->desc.vocab) * 4);
    at += c->desc.vocab;
  }
  return out;
}

std::vector<uint32_t> Qwen4ExpTpEngine::read_routes(uint32_t card) {
  Card& c = *q().cards.at(card);
  std::vector<uint32_t> r(size_t(model_.desc.layers) * kRouteWords);
  c.imm.copy(r.data(), c.buffers.routes.ptr(), r.size() * 4);
  return r;
}

std::vector<uint32_t> Qwen4ExpTpEngine::read_selection(uint32_t card, uint32_t layer) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer))
    throw std::out_of_range("read_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  Card& c = *q().cards.at(card);
  std::vector<uint32_t> row(kListRow);
  c.imm.copy(row.data(), static_cast<const uint8_t*>(c.buffers.list.ptr()) + c.buffers.list_off(d.qsa_before(layer)),
             size_t(kListRow) * 4);
  const uint32_t n = std::min(row[kCountWord], kListMax);
  std::vector<uint32_t> out(row.begin(), row.begin() + n);
  out.push_back(row[kCountWord]);
  return out;
}

uint32_t Qwen4ExpTpEngine::read_step_misses(uint32_t card) {
  return step_misses(q().cards.at(card)->imm, model_.parts[card], model_.desc, read_routes(0));
}

std::array<uint32_t, tp::kStateWords> Qwen4ExpTpEngine::state_words(uint32_t card) const {
  std::array<uint32_t, tp::kStateWords> s{};
  std::memcpy(s.data(), q().cards.at(card)->state_host.ptr(), sizeof(s));
  return s;
}

std::vector<double> Qwen4ExpTpEngine::profile_decode(uint32_t card, uint32_t replays) {
  ProfileEvents prof(q().cards.at(card)->ctx);
  CapturedStep p = build_card(card, &prof);
  std::vector<double> us(p.kernel_count, 0.0);
  for (uint32_t i = 0; i < replays; ++i) {
    for (l0::Event& e : prof.events) e.reset();
    if (card == 0)
      submit(&p, &*q().cards[1]->step);
    else
      submit(&*q().cards[0]->step, &p);
    for (size_t j = 0; j < us.size(); ++j) us[j] += prof.events[j].duration_us() / replays;
  }
  return us;
}

std::vector<double> Qwen4ExpTpEngine::profile_verify(uint32_t card, uint32_t k, uint32_t replays,
                                                    std::vector<std::string>* labels) {
  require_mtp("profile_verify");
  if (q().verify_k != k) throw std::runtime_error("profile_verify: verify(k) first");
  Card& c = *q().cards.at(card);
  ProfileEvents prof(c.ctx);
  ListSpec ls;
  ls.kind = ListKind::Verify;
  ls.M = k + 1;
  ls.prof = &prof;
  ls.opt.force_per_row_moe = opt_.per_row_moe;
  CapturedStep p = build(c.ctx, model_, model_.parts[card], c.buffers, nullptr, nullptr, ls, &q().mtp_bind, &c.binding);
  std::vector<double> us(p.kernel_count, 0.0);
  for (uint32_t i = 0; i < replays; ++i) {
    for (l0::Event& e : prof.events) e.reset();
    if (card == 0)
      submit(&p, &q().cards[1]->verify[k]);
    else
      submit(&q().cards[0]->verify[k], &p);
    for (size_t j = 0; j < us.size(); ++j) us[j] += prof.events[j].duration_us() / replays;
  }
  *labels = p.labels;
  return us;
}

}  // namespace runtime::qwen4exp

// --- the snapshots and the server's calls ------------------------------------------------------
namespace runtime::qwen4exp {
std::vector<Qwen4ExpTpEngine::Piece> Qwen4ExpTpEngine::pieces(const SnapRun& r, bool load) const {
  const model::Qwen4ExpDesc& d = model_.desc;
  const auto base = [&](uint32_t c) -> uint8_t* {
    // several requests: the K / V, scales and keys (the head's too) are the card's pool's
    if (!pools_.empty())
      if (const l0::Mem* m = pools_[c]->snap_mem(r.tensor)) return static_cast<uint8_t*>(m->ptr());
    // the head's tensors (MtpHidden: hh row 0, R_{pos-1}) are the head buffers', on card 1
    if (const l0::Mem* m = snap_mem(q().cards[c]->buffers, q().mtp.get(), r.tensor)) return static_cast<uint8_t*>(m->ptr());
    throw std::logic_error(std::string("runtime::qwen4exp::Qwen4ExpTpEngine: a ") + snap_tensor_name(r.tensor) +
                           " snapshot run without the MTP head");
  };
  std::vector<Piece> out;
  switch (r.tensor) {
    case SnapTensor::MtpKv:
    case SnapTensor::MtpKvScale:
    case SnapTensor::MtpIdxKeys:
    case SnapTensor::MtpIdxTail:
    case SnapTensor::MtpHidden:   // the head's, whole on card 1
      out.push_back({1, base(1) + r.offset, 0, r.bytes});
      return out;
    case SnapTensor::IdxKeys:
    case SnapTensor::IdxTail:
    case SnapTensor::PleIds:
    case SnapTensor::PleRing:   // replicated: card 0's on save, both cards' on load
      for (uint32_t c = 0; c < (load ? 2u : 1u); ++c) out.push_back({c, base(c) + r.offset, 0, r.bytes});
      return out;
    case SnapTensor::GdnState: {   // a layer's v-heads: card 0's then card 1's (save_state flushes first)
      const size_t S = gdn_state_bytes_per_layer(d), H = S / 2;
      contract_assert(r.offset % S == 0 && r.bytes % S == 0);   // a GDN state run of whole layers
      for (size_t i = 0; i < r.bytes / S; ++i)
        for (uint32_t c = 0; c < 2; ++c) out.push_back({c, base(c) + (r.offset / S + i) * H, i * S + c * H, H});
      return out;
    }
    case SnapTensor::ConvRing: {   // a row's channels q | k | v, each card 0's part then card 1's
      const size_t row = size_t(d.conv_rows()) * 2, crow = row / 2;
      const size_t qk = size_t(d.gdn_k_heads) * d.gdn_head * 2, v = size_t(d.gdn_v_heads) * d.gdn_head * 2;
      contract_assert(r.offset % row == 0 && r.bytes % row == 0);   // a conv ring run of whole rows
      const std::array<std::array<size_t, 3>, 3> seg = {{{0, 0, qk / 2}, {qk, qk / 2, qk / 2}, {2 * qk, qk, v / 2}}};
      for (size_t i = 0; i < r.bytes / row; ++i)
        for (const auto& [one, card, bytes] : seg)
          for (uint32_t c = 0; c < 2; ++c)
            out.push_back({c, base(c) + (r.offset / row + i) * crow + card, i * row + one + c * bytes, bytes});
      return out;
    }
    case SnapTensor::Kv:
    case SnapTensor::KvScale: {   // a run's rows of card 0's kv head, then card 1's: one contiguous copy a card
      // (the driver's 2D copies read and write wrong bytes 4 GiB or more into an allocation, tools/probe/
      // probe_copy_region: a 2D copy into every other half-row broke a tp restore at a 1M context)
      const size_t row = r.tensor == SnapTensor::Kv ? kv_row_bytes(d) : kv_scale_row_bytes(d);
      contract_assert(r.offset % row == 0 && r.bytes % row == 0);   // a K / V run of whole rows
      for (uint32_t c = 0; c < 2; ++c) out.push_back({c, base(c) + r.offset / 2, c * (r.bytes / 2), r.bytes / 2});
      return out;
    }
    default: break;
  }
  base(0);   // the head's runs: throws
  return out;
}

size_t Qwen4ExpTpEngine::state_bytes() const {
  return state_snapshot_bytes(model_.desc, mtp()) + (drafter_ ? drafter_->ring_bytes() : 0);   // the ring last
}
size_t Qwen4ExpTpEngine::kv_bytes(uint32_t n_pos) const { return kv_snapshot_bytes(model_.desc, 0, n_pos, mtp()); }

l0::CmdList& Qwen4ExpTpEngine::snap_copy(uint32_t card) {
  if (snap_copy_.empty())
    for (auto& c : q().cards) snap_copy_.push_back(l0::CmdList::immediate_copy(c->ctx));
  return snap_copy_[card];
}

std::vector<Qwen4ExpTpEngine::ShadowCopy> Qwen4ExpTpEngine::shadow_copies(uint32_t pos) const {
  const model::Qwen4ExpDesc& d = model_.desc;
  std::vector<uint32_t> gdn, qsa;   // the g-th GDN / QSA layer
  for (uint32_t l = 0; l < d.layers; ++l) (d.is_qsa(l) ? qsa : gdn).push_back(l);
  const size_t tail = size_t(kIdxTail) * d.idx_dim * 2;   // a QSA layer's open-block slots
  std::vector<ShadowCopy> out;
  size_t off = 0;
  for (const SnapRun& r : state_runs(d, model::Q4Placement::one(d), pos, mtp())) {
    if (!r.pad && !r.zero) {
      uint32_t unit = 2 * d.layers;   // the head's pass: its open block, R_{pos - 1}
      const bool ple = r.tensor == SnapTensor::PleIds || r.tensor == SnapTensor::PleRing;
      switch (r.tensor) {
        case SnapTensor::GdnState: unit = 2 * gdn[r.offset / gdn_state_bytes_per_layer(d)]; break;
        case SnapTensor::ConvRing: unit = 2 * gdn[r.offset / conv_ring_bytes_per_layer(d)]; break;
        case SnapTensor::PleIds:
        case SnapTensor::PleRing: unit = 2 * d.ple_layer; break;
        case SnapTensor::IdxTail: unit = 2 * qsa[r.offset / tail]; break;
        default: break;
      }
      for (const Piece& p : pieces(r, false)) out.push_back({p.card, unit, ple, p.dev, off + p.at, p.bytes});
    }
    off += r.bytes;
  }
  return out;
}

void Qwen4ExpTpEngine::save_state(void* host) {
  const std::lock_guard running(run_mu_);   // not beside another request's prompt (its hooks re-enter here)
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  if (q().verify_k != kNoVerify)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::save_state: a verify is pending its commit");
  auto* h = static_cast<uint8_t*>(host);
  const uint32_t eos = model_.desc.ple_eos;
  // a hook beside the prefill's next chunks, or a pass's point inside a run (snap_view): the image copied there
  const bool sv = q().snap_view_idx != UINT32_MAX;
  if (pf_shadow_ || sv) {
    const uint8_t* sh = pf_shadow_ ? pf_shadow_ : q().snap_sh[q().snap_view_idx]->as<uint8_t>();
    const uint32_t at = pf_shadow_ ? pos() : q().snap_at[q().snap_view_idx];
    for (const SnapRun& r : state_runs(model_.desc, model::Q4Placement::one(model_.desc), at, mtp())) {
      if (r.pad || r.zero) {
        std::memset(h, 0, r.bytes);
        if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);
      } else {
        std::memcpy(h, sh, r.bytes);
      }
      h += r.bytes;
      sh += r.bytes;
    }
    if (drafter_) std::memcpy(h, sh, drafter_->ring_bytes());
    return;
  }
  flush_gdn();
  for (const SnapRun& r : state_runs(model_.desc, model::Q4Placement::one(model_.desc), pos(), mtp())) {
    if (r.pad || r.zero) {
      std::memset(h, 0, r.bytes);
      if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);   // q4_ple_gather reads EOS there
    } else {
      for (const Piece& p : pieces(r, false)) q().cards[p.card]->imm.copy(h + p.at, p.dev, p.bytes);
    }
    h += r.bytes;
  }
  if (drafter_) {
    const auto df = df_use();
    flush_projection();
    drafter_->save_ring(q().cards[0]->imm, h);
  }
}

void Qwen4ExpTpEngine::snap_view(bool on) {
  if (on && q().snap_count == 0)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::snap_view: the last pass took no snapshot inside a run");
  q().snap_view_idx = on ? (q().snap_count - 1) : UINT32_MAX;
}

void Qwen4ExpTpEngine::snap_view_at(uint32_t at) {
  if (at == 0) {
    q().snap_view_idx = UINT32_MAX;
    return;
  }
  for (uint32_t i = 0; i < q().snap_count; ++i)
    if (q().snap_at[i] == at) {
      q().snap_view_idx = i;
      return;
    }
  throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::snap_view_at: no snapshot at " + std::to_string(at));
}

uint32_t Qwen4ExpTpEngine::df_staging_cap() const {
  if (!drafter_ || !df_staging_) return 0;
  const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  if (tap_row == 0) return 0;
  const size_t rows = df_staging_->size() / tap_row;
  return rows > 256 ? uint32_t(rows - 256) : 0u;
}

uint32_t Qwen4ExpTpEngine::df_window() const { return drafter_ ? uint32_t(drafter_->window()) : 0u; }

void Qwen4ExpTpEngine::load_state(const void* host, uint32_t p) {
  const std::lock_guard running(run_mu_);   // not beside another request's prompt (its hooks re-enter here)
  if (q().broken) reset();   // a failed crossing: the restore below rewrites what the session reads
  claim();
  q().rows_at = kNoRows;
  for (auto& c : q().cards) c->ctl->gdn_pend = 0;   // no committed rows over a loaded state
  q().commit_pending = false;   // the loaded state holds the rings
  q().verify_k = kNoVerify;
  q().last_verify_m = 0;
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, model::Q4Placement::one(model_.desc), p, mtp())) {
    if (!r.pad)
      for (const Piece& pc : pieces(r, true)) q().cards[pc.card]->imm.copy(pc.dev, h + pc.at, pc.bytes);
    h += r.bytes;
  }
  q().df_pending = nullptr;   // the ring below replaces what it would have written
  if (drafter_) {
    const auto df = df_use();
    drop_rows_commits();
    drafter_->load_ring(q().cards[0]->imm, h);
  }
  for (auto& c : q().cards) {
    c->ctl->pos = p;
    c->ctl->n_active = 0;
  }
  if (q().ple) {   // the history the restored ring holds
    uint32_t ring[Q4PleStage::kRing];
    q().cards[0]->imm.copy(ring, q().cards[0]->buffers.ple_ids_ring(), sizeof(ring));
    q().ple->set_ring(ring);
  }
}

void Qwen4ExpTpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  const std::lock_guard running(run_mu_);   // not beside another request's prompt (its hooks re-enter here)
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  auto* h = static_cast<uint8_t*>(host);
  const auto list = [&](uint32_t c) { return pf_kv_[c] ? pf_kv_[c] : snap_copy(c).handle(); };
  for (const SnapRun& r : kv_runs_of(begin, end)) {
    for (const Piece& p : pieces(r, false))
      ZE_CHECK(zeCommandListAppendMemoryCopy(list(p.card), h + p.at, p.dev, p.bytes, nullptr, 0, nullptr));
    h += r.bytes;
  }
  if (!pf_kv_[0])
    for (uint32_t c = 0; c < 2; ++c) snap_copy(c).host_synchronize();
}

void Qwen4ExpTpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  const std::lock_guard running(run_mu_);   // not beside another request's prompt (its hooks re-enter here)
  if (q().broken) reset();
  claim();
  need_pages(end, "load_kv");
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : kv_runs_of(begin, end)) {
    for (const Piece& p : pieces(r, true)) snap_copy(p.card).copy(p.dev, h + p.at, p.bytes);
    h += r.bytes;
  }
  for (uint32_t c = 0; c < 2; ++c) snap_copy(c).host_synchronize();
}

void Qwen4ExpTpEngine::read_logits_into(float* host, uint32_t rows) {
  // the request's rows of the last verify_rows' lists (the row cards'), else its own cards'
  const uint32_t r0 = q().rows_at != kNoRows ? q().rows_at : 0;
  if (rows == 0 || r0 + rows > (q().rows_at != kNoRows ? *row_group(q().rows_g).cards[0] : *q().cards[0]).buffers.rows)
    throw std::out_of_range("read_logits_into: " + std::to_string(rows) + " rows");
  // each card's [rows][its half]; the host rows [rows][vocab], card 0's half first
  const size_t cv = q().cards[0]->desc.vocab;
  std::vector<float> half(rows * cv);
  for (uint32_t c = 0; c < 2; ++c) {
    const Card& src = q().rows_at != kNoRows ? *row_group(q().rows_g).cards[c] : *q().cards[c];
    q().cards[c]->imm.copy(half.data(), static_cast<const uint8_t*>(src.buffers.logits.ptr()) + size_t(r0) * cv * 4,
                           half.size() * 4);
    for (uint32_t m = 0; m < rows; ++m)
      std::memcpy(host + size_t(m) * model_.desc.vocab + c * cv, half.data() + m * cv, cv * 4);
  }
}

uint32_t Qwen4ExpTpEngine::top_logits_width(uint32_t vocab_used) const {
  if (vocab_used != model_.desc.vocab_used) return 0;
  for (uint32_t c = 0; c < 2; ++c) {
    const Qwen4ExpBuffers& b = q().cards[c]->buffers;
    if (top_variant_[c].empty() || TopLogits::scratch_bytes(q().cards[c]->desc.vocab, b.rows) > b.attn_part.size())
      return 0;
  }
  return 2 * kTopLogits;
}

void Qwen4ExpTpEngine::read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows) {
  if (top_variant_[0].empty() || top_variant_[1].empty())
    throw std::logic_error("read_top_logits_into: no candidate binary at this vocabulary");
  // read_logits_into's rows: the request's of the last verify_rows' lists (the row cards'), else its own cards'; the
  // kernels on the card that holds them, in its scratch
  const uint32_t r0 = q().rows_at != kNoRows ? q().rows_at : 0;
  const uint32_t cv = q().cards[0]->desc.vocab;
  Card* src[2];
  for (uint32_t c = 0; c < 2; ++c) {
    src[c] = q().rows_at != kNoRows ? row_group(q().rows_g).cards[c].get() : q().cards[c].get();
    if (rows == 0 || r0 + rows > src[c]->buffers.rows ||
        TopLogits::scratch_bytes(cv, rows) > src[c]->buffers.attn_part.size())
      throw std::out_of_range("read_top_logits_into: " + std::to_string(rows) + " rows");
  }
  for (Card* k : src)   // card 1's read starts before card 0's is waited on
    k->top->start(*k->top_list, static_cast<const uint8_t*>(k->buffers.logits.ptr()) + size_t(r0) * cv * 4, rows,
                  k->buffers.attn_part.ptr());
  for (uint32_t c = 0; c < 2; ++c)
    src[c]->top->finish(*src[c]->top_list, c * cv, ids + c * kTopLogits, logits + c * kTopLogits, 2 * kTopLogits);
}

bool Qwen4ExpTpEngine::read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
  if (top_variant_[0].empty() || top_variant_[1].empty()) return false;
  // each step row's group and row in its group's list (rows_runs_ back to back), then one read of each group's rows
  // [lo, hi) a card, all four started before any is waited on
  struct Part {
    uint32_t lo = ~0u, hi = 0;
    std::vector<uint32_t> ids;
    std::vector<float> logits;
  };
  std::map<uint32_t, Part> part;
  std::vector<std::pair<uint32_t, uint32_t>> at(n);   // step row r0 + m: {group, its row in the group's list}
  uint32_t row = 0;
  for (const Run& r : rows_runs_) {
    const Seq& sq = *seqs_.at(r.slot);
    for (uint32_t j = 0; j <= r.k; ++j, ++row) {
      if (row < r0 || row >= r0 + n) continue;
      if (sq.rows_at == kNoRows) return false;   // the request verified on its own lists
      Part& p = part[sq.rows_g];
      at[row - r0] = {sq.rows_g, sq.rows_at + j};
      p.lo = std::min(p.lo, sq.rows_at + j);
      p.hi = std::max(p.hi, sq.rows_at + j + 1);
    }
  }
  if (row < r0 + n) throw std::out_of_range("read_rows_top_logits_into: rows " + std::to_string(r0) + " + " +
                                            std::to_string(n));
  const uint32_t cv = q().cards[0]->desc.vocab;
  for (auto& [g, p] : part)
    for (uint32_t c = 0; c < 2; ++c) {
      const Card& k = *row_group(g).cards[c];
      if (p.hi > k.buffers.rows || TopLogits::scratch_bytes(cv, p.hi - p.lo) > k.buffers.attn_part.size()) return false;
    }
  for (auto& [g, p] : part)
    for (uint32_t c = 0; c < 2; ++c) {
      Card& k = *row_group(g).cards[c];
      k.top->start(*k.top_list, static_cast<const uint8_t*>(k.buffers.logits.ptr()) + size_t(p.lo) * cv * 4,
                   p.hi - p.lo, k.buffers.attn_part.ptr());
    }
  for (auto& [g, p] : part) {
    p.ids.resize(size_t(p.hi - p.lo) * 2 * kTopLogits);
    p.logits.resize(p.ids.size());
    for (uint32_t c = 0; c < 2; ++c) {
      Card& k = *row_group(g).cards[c];
      k.top->finish(*k.top_list, c * cv, p.ids.data() + c * kTopLogits, p.logits.data() + c * kTopLogits,
                    2 * kTopLogits);
    }
  }
  for (uint32_t m = 0; m < n; ++m) {
    const Part& p = part[at[m].first];
    const size_t from = size_t(at[m].second - p.lo) * 2 * kTopLogits;
    std::copy_n(p.ids.data() + from, 2 * kTopLogits, ids + size_t(m) * 2 * kTopLogits);
    std::copy_n(p.logits.data() + from, 2 * kTopLogits, logits + size_t(m) * 2 * kTopLogits);
  }
  return true;
}

void Qwen4ExpTpEngine::read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i) {
  require_mtp("read_draft_top_logits_into");
  if (top_variant_[0].empty() || top_variant_[1].empty())
    throw std::logic_error("read_draft_top_logits_into: no candidate binary at this vocabulary");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_top_logits_into: draft " + std::to_string(i));
  // the halves where read_draft_logits_into reads them: card 0's in its logits rows, card 1's in the head's rows
  const uint32_t cv = q().cards[0]->desc.vocab;
  const void* half[2] = {static_cast<const uint8_t*>(q().cards[0]->buffers.logits.ptr()) + size_t(i) * cv * 4,
                         static_cast<const uint8_t*>(q().mtp->logits.ptr()) + size_t(i) * model_.desc.vocab * 4};
  for (uint32_t c = 0; c < 2; ++c) {
    Card& k = *q().cards[c];
    k.top->read(k.imm, half[c], 1, k.buffers.attn_part.ptr(), c * cv, ids + c * kTopLogits, logits + c * kTopLogits,
                2 * kTopLogits);
  }
}

float* Qwen4ExpTpEngine::host_rows(size_t floats) {
  if (!q().host_rows || q().host_rows->size() < floats * 4)
    q().host_rows = std::make_unique<l0::Mem>(q().cards[0]->ctx, l0::MemKind::Host, floats * 4);
  return q().host_rows->as<float>();
}

// --- the MTP head - draft / verify / commit (Qwen4ExpEngine's, both cards) ----------------
void Qwen4ExpTpEngine::require_mtp(const char* what) const {
  if (!q().mtp)
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpTpEngine::") + what +
                             ": MTP is off - load the model with its head (b70-serve --spec mtp)");
}

void Qwen4ExpTpEngine::require_spec(const char* what) const {
  if (!spec_on())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpTpEngine::") + what +
                             ": no speculative path - load the model with its head (--spec mtp) or the drafter "
                             "(--spec dflash)");
}

uint32_t Qwen4ExpTpEngine::max_verify_k() const {
  const uint32_t p = pos();
  if (!spec_on() || p == 0 || p + 1 >= max_len_) return 0;
  return std::min<uint32_t>(drafter_ ? max_draft() : kMaxDraft, max_len_ - p - 1);
}

const dflash::DFlashDraftOut& Qwen4ExpTpEngine::draft_tap(uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::draft_tap: no drafter (--spec dflash)");
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  if (k == 0 || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::draft_tap: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(pos()));
  // the drafter's layers on card 0 (a deferred projection first, in the same submit) and its head on card 1, submitted
  // together: card 1's list waits on the device for card 0's final norm rows, takes its vocabulary half of the
  // candidates beside card 0's, then card 0's top 16
  Card& c0 = *q().cards[0];
  Card& c = *q().cards[1];
  const auto df = df_use();
  const dflash::DFlashDraftOut& o = drafter_->draft_with(
      [this, &c0](l0::CmdList& list) {
        std::vector<ze_command_list_handle_t> h{c0.ctl_in.handle()};
        if (l0::CmdList* pending = std::exchange(q().df_pending, nullptr)) h.push_back(pending->handle());
        for (ze_command_list_handle_t x : take_rows_projection()) h.push_back(x);   // and the row lists' commits
        h.push_back(list.handle());
        h.push_back(c0.ctl_out.handle());
        c0.queue.execute(uint32_t(h.size()), h.data(), &c0.fence);
      },
      [&c, &c0](l0::CmdList& list) {
        c.run({list.handle()});
        c.fence.wait();
        c0.fence.wait();
      },
      k, temperature, seed);
  // the draft list wrote card 1's cur_token[1..k]; card 0's verify list reads its own
  for (uint32_t i = 1; i <= k; ++i) q().cards[0]->ctl->cur_token[i] = c.ctl->cur_token[i];
  if (q().ple)
    q().ple->ahead(pos(), q().cards[0]->ctl->cur_token, 1, k);   // the verify's rows 1..k, one ticket
  return o;
}

const l0::Mem& Qwen4ExpTpEngine::control_block(uint32_t card) const { return q().cards.at(card)->buffers.control; }

MemoryComponents Qwen4ExpTpEngine::memory_use(uint32_t card) const {
  const loader::Q4DevicePart& P = model_.parts.at(card);
  MemoryComponents c;
  c.model = P.bytes + P.rope_bytes;
  c.prefill_scratch = P.mixer_slab ? P.mixer_slab->size() : 0;
  for (const std::unique_ptr<Seq>& r : seqs_) {   // every request's buffers, crossings and head
    const Card& k = *r->cards[card];
    c.kv += k.buffers.bytes(gs::Group::Kv);
    c.decode_state += k.buffers.bytes(gs::Group::State) + k.buffers.bytes(gs::Group::Scratch) + k.own_bytes();
    if (r->mtp && card == 1) {   // the head's KV and keys in kv, the rest in decode state (tp_plan)
      c.kv += r->mtp->bytes(gs::Group::Kv);
      c.decode_state += r->mtp->bytes(gs::Group::State) + r->mtp->bytes(gs::Group::Scratch);
    }
  }
  for (const RowGroup* g : {&groups_[0], &groups_[1], &all_})   // beside the drafter: the row cards (tp_plan's)
    if (const Card* k = g->cards[card].get()) {
      c.kv += k->buffers.bytes(gs::Group::Kv);
      c.decode_state += k->buffers.bytes(gs::Group::State) + k->buffers.bytes(gs::Group::Scratch) + k->own_bytes();
    }
  if (!pools_.empty()) {   // several requests: the card's KV page pool, once (its page table in decode state)
    c.kv += pools_[card]->bytes(gs::Group::Kv);
    c.decode_state += pools_[card]->bytes(gs::Group::State);
  }
  return c;
}

void Qwen4ExpTpEngine::drafter_project(const void* staging, uint32_t pos, uint32_t n) {
  const auto df = df_use();
  flush_projection();
  const auto t0 = std::chrono::steady_clock::now();
  Card& c = *q().cards[0];   // the staged rows (card 1's prompt taps, copied to card 0) into the drafter's taps
  const size_t row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  for (uint32_t r = 0; r < n; r += 8) {
    const uint32_t g = std::min<uint32_t>(8, n - r);
    c.imm.copy(drafter_->taps().ptr(), static_cast<const uint8_t*>(staging) + size_t(r) * row, size_t(g) * row);
    c.run({drafter_->projection(pos + r, g).handle()});
    c.fence.wait();
  }
  if (prefill::profile_enabled())   // B70_PREFILL_PROFILE: the projection after the chunks' walk, host-timed
    std::print(stderr, "drafter projection: {} rows at pos {} in {} replays of 8, {:.2f} ms\n", n, pos, (n + 7) / 8,
               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Qwen4ExpTpEngine::flush_commit() {
  if (!std::exchange(q().commit_pending, false)) return;
  const std::lock_guard running(run_mu_);   // not beside another request's lists (commit's rule)
  for (auto& c : q().cards) {
    c->run({c->wide_commit->list.handle()});
    c->pending = true;
  }
  for (uint32_t r = 0; r < 2; ++r) {
    Card& c = *q().cards[r];
    if (!c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
      fail("card " + std::to_string(r) + "'s commit list did not finish within " + std::to_string(opt_.timeout_ms) +
           " ms");
    c.pending = false;
  }
}

void Qwen4ExpTpEngine::flush_projection(bool rows) {
  if (!drafter_) return;
  const auto df = df_use();
  Card& c = *q().cards[0];
  std::vector<ze_command_list_handle_t> h{c.ctl_in.handle()};
  if (l0::CmdList* pending = std::exchange(q().df_pending, nullptr)) h.push_back(pending->handle());
  if (rows)
    for (ze_command_list_handle_t x : take_rows_projection()) h.push_back(x);
  if (h.size() == 1) return;
  h.push_back(c.ctl_out.handle());
  c.queue.execute(uint32_t(h.size()), h.data(), &c.fence);
  c.fence.wait();
}

std::vector<ze_command_list_handle_t> Qwen4ExpTpEngine::take_rows_projection() {
  const std::lock_guard running(run_mu_);
  std::vector<ze_command_list_handle_t> h;
  if (rows_commits_.empty()) return h;
  for (l0::CmdList* l : drafter_->rows_projection(rows_commits_)) h.push_back(l->handle());
  rows_commits_.clear();
  return h;
}

void Qwen4ExpTpEngine::drop_rows_commits() {
  std::erase_if(rows_commits_, [&](const TapDrafter::RowsCommit& c) { return c.slot == q().index; });
}

void Qwen4ExpTpEngine::draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t)>> pick,
                             std::optional<std::function_ref<bool(uint32_t, float)>> more) {
  require_mtp("draft");
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  const uint32_t p = pos();
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::draft: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(p));
  const std::lock_guard running(run_mu_);   // another request's lists are not on the cards
  need_pages(p + k, "a draft chain");      // the head's K / V and keys at p - 1 .. p + k - 2
  // The chain (Qwen4ExpEngine::draft): step i at position p - 1 + i, step 0's R the head's hh row 0 and its token the
  // pending x_p. Card 1 runs the head; card 0 its half of the head over card 1's row.
  Control* h = q().mtp->hctl.as<Control>();
  Control* h0 = q().cards[0]->dctl->as<Control>();
  h->pos = p - 1;
  h->n_active = 1;
  h->cur_token[0] = q().cards[0]->ctl->cur_token[0];
  h0->pos = p - 1;
  h0->n_active = 1;
  q().draft_ids.clear();
  for (uint32_t i = 0; i < k; ++i) {
    std::array<Card::TraceList*, 2> dprofs{};
    std::array<bool, 2> dprofs_ok{false, false};
    if (q().cards[0]->trace_anchor) {
      for (uint32_t r = 0; r < 2; ++r) {
        dprofs[r] = q().cards[r]->trace_prof_for(q().cards[r]->drafts[i].list.handle());
        dprofs_ok[r] = dprofs[r] && q().cards[r]->reset_trace_prof(dprofs[r]);
      }
    }
    q().draft_ev->host_reset();
    {
      char dargs[48];
      if (common::chrome_trace::enabled())
        std::snprintf(dargs, sizeof(dargs), "\"pos\":%u,\"draft\":%u", p - 1 + i, i);
      common::chrome_trace::ScopedSpan dsp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                           "step", "q4_tp_draft_wait", common::chrome_trace::enabled() ? dargs : "");
      execute_pair(q().cards[0]->drafts[i].list, q().cards[1]->drafts[i].list);
      for (uint32_t r : {1u, 0u}) {
        Card& c = *q().cards[r];
        if (!c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) {
          q().draft_ev->host_signal();   // release card 0's wait, then fail
          fail("card " + std::to_string(r) + "'s draft step " + std::to_string(i) + " did not finish within " +
               std::to_string(opt_.timeout_ms) + " ms");
        }
        c.pending = false;
      }
    }
    for (uint32_t r = 0; r < 2; ++r) {
      if (dprofs_ok[r]) q().cards[r]->emit_trace_prof(dprofs[r], "q4_draft");
    }
    check_crossings("MTP head's draft step " + std::to_string(i));
    float va = 0.f, vb = 0.f;
    std::memcpy(&va, &h0->out_value[0], 4);
    std::memcpy(&vb, &h->out_value[0], 4);
    uint32_t d = vb > va ? h->out_token[0] : h0->out_token[0];   // ties to card 0 (the lower ids)
    h->out_token[0] = d;   // what the head drafted, for a sampler that reads it
    if (pick) {
      d = (*pick)(i);
      if (d >= model_.desc.vocab)
        throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::draft: picked id " + std::to_string(d) +
                                 " is outside the vocabulary");
    }
    h->cur_token[0] = d;   // the next draft step's input
    q().draft_ids.push_back(d);
    for (auto& c : q().cards) c->ctl->cur_token[1 + i] = d;
    if (more) {
      // the two halves' softmax (max m_c, normaliser s_c) merged - p = exp(m_win - M) / sum s_c exp(m_c - M)
      // at the merged winner, M the larger max (the winner's own value: m_win = M).
      float m0, s0, m1, s1;
      std::memcpy(&m0, &h0->draft_stat[0], 4);
      std::memcpy(&s0, &h0->draft_stat[1], 4);
      std::memcpy(&m1, &h->draft_stat[0], 4);
      std::memcpy(&s1, &h->draft_stat[1], 4);
      const float m = std::max(m0, m1);
      if (!(*more)(i, 1.0f / (s0 * std::exp(m0 - m) + s1 * std::exp(m1 - m)))) break;
    }
  }
}

const uint32_t* Qwen4ExpTpEngine::verify_ids() const {
  require_spec("verify_ids");
  const Control* c = q().cards[0]->ctl;
  return q().last_verify_m == kWideRows ? c->wide_out : c->out_token;
}

void Qwen4ExpTpEngine::set_draft_input(uint32_t i, uint32_t id) {
  require_spec("set_draft_input");
  const uint32_t deepest = wide_ ? kWideK : eight_ ? kDfRows - 1 : kMaxDraft;
  if (i >= deepest || id >= model_.desc.vocab)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::set_draft_input: draft " + std::to_string(i) +
                             " id " + std::to_string(id));
  for (auto& c : q().cards) {
    if (i + 1 < kDfRows) c->ctl->cur_token[1 + i] = id;
    c->ctl->wide_cur[1 + i] = id;
  }
}

uint32_t Qwen4ExpTpEngine::max_wide_k() const {
  const uint32_t p = pos();
  return wide_ && p >= 1 && size_t(p) + kWideRows <= max_len_ ? kWideK : 0;
}

// A wide-form list at M rows. The 16-row list: rows x_n, d_1..d_15 from Control::wide_cur (row 0 the pending id;
// set_draft_input wrote the rest). An 8-row one (M = 5..8; verify() checked pos): rows x_n, d_1..d_{M-1} from cur_token
// (draft_tap or set_draft_input wrote them), copied to wide_cur for its PLE gather and the commit's ring.
void Qwen4ExpTpEngine::verify_wide(uint32_t M, CapturedStep* l0, CapturedStep* l1) {
  const uint32_t p = pos();
  const bool sixteen = M == kWideRows;
  if (sixteen && max_wide_k() == 0)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::verify: the 16-row list at pos " + std::to_string(p) +
                             (wide_ ? " needs pos >= 1 and pos + 16 <= max_len " + std::to_string(max_len_)
                                    : std::string(": its binaries are not built (B70_VERIFY_M8=ON)")));
  Control* c0 = q().cards[0]->ctl;
  if (sixteen)
    c0->wide_cur[0] = c0->cur_token[0];
  else
    std::copy(c0->cur_token, c0->cur_token + M, c0->wide_cur);
  for (uint32_t r = 0; r < M; ++r)
    if (c0->wide_cur[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::verify: id " + std::to_string(c0->wide_cur[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  for (auto& c : q().cards) {
    c->ctl->n_active = M;
    std::memcpy(c->ctl->wide_cur, c0->wide_cur, sizeof(c0->wide_cur));
    if (!sixteen && c->ctl != c0) std::copy(c0->cur_token, c0->cur_token + M, c->ctl->cur_token);
  }
  if (q().mtp) {   // the head's KV pass on card 1 at p - 1 .. p + M - 2
    Control* h = q().mtp->hctl.as<Control>();
    h->pos = p - 1;
    h->n_active = M;
    std::memcpy(h->wide_cur, c0->wide_cur, sizeof(c0->wide_cur));
    if (!sixteen) std::copy(c0->cur_token, c0->cur_token + M, h->cur_token);
  }
  q().wide_x0 = c0->wide_cur[0];
  q().verify_pos = p;
  q().verify_k = M - 1;
  q().last_verify_m = M;
  q().rings = true;
  const bool given = l0 != nullptr;
  if (q().cpu && !given) q().cpu->before_step(M);
  const bool cpu = q().cpu && !given && q().cpu->on(M);
  if (given)
    submit(l0, l1, true);
  else if (sixteen)
    submit(cpu ? &*q().cards[0]->wide_cpu : &*q().cards[0]->wide, cpu ? &*q().cards[1]->wide_cpu : &*q().cards[1]->wide, true);
  else
    submit(&(cpu ? q().cards[0]->eight_cpu : q().cards[0]->eight)[M - kVerifyRows - 1],
           &(cpu ? q().cards[1]->eight_cpu : q().cards[1]->eight)[M - kVerifyRows - 1], true);
  for (auto& c : q().cards) c->ctl->gdn_pend &= ~0xFFu;   // the lists replayed the committed rows
}

std::vector<std::pair<std::string, double>> Qwen4ExpTpEngine::profile_wide(uint32_t replays, uint32_t M) {
  const bool wf = M > kVerifyRows;   // a wide-form list: the 16-row one or an 8-row one
  require_spec("profile_wide");   // the head's or the drafter's lists
  if (M != kWideRows && (M < 1 || M > (eight_ ? kDfRows : kVerifyRows)))
    throw std::out_of_range("profile_wide: M " + std::to_string(M));
  std::vector<std::unique_ptr<ProfileEvents>> prof;
  std::vector<CapturedStep> lists;
  for (uint32_t r = 0; r < 2; ++r) {
    Card& c = *q().cards[r];
    prof.push_back(std::make_unique<ProfileEvents>(c.ctx));
    ListSpec ls;
    ls.kind = wf ? ListKind::Wide : ListKind::Verify;
    ls.M = M;
    ls.prof = prof.back().get();
    if (q().cpu && wf) {   // a wide-form list as it runs: with the CPU route where it is on
      ls.cpu = q().cpu.get();
      ls.card = r;
    }
    if (drafter_ && r == 0) {   // the drafter's lists write its taps on card 0
      ls.df_taps = drafter_->taps().ptr();
      ls.df_layers = &drafter_->tap_layers();
    }
    lists.push_back(build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, ls,
                          q().mtp ? &q().mtp_bind : nullptr, wf ? &c.binding_w : &c.binding));
  }
  std::vector<std::pair<std::string, double>> out;
  for (uint32_t r = 0; r < 2; ++r)
    for (size_t k = 0; k < lists[r].kernel_count; ++k) out.emplace_back("d" + std::to_string(r) + " " + lists[r].labels[k], 0.0);
  double wall = 0, span[2] = {};   // span: a card's first launch's start to its last one's end
  for (uint32_t i = 0; i < replays; ++i) {
    for (auto& p : prof)
      for (l0::Event& e : p->events) e.reset();
    if (wf) {
      for (uint32_t d = 0; d + 1 < M; ++d) set_draft_input(d, pending());
      if (q().cpu) q().cpu->before_step(M);
      const auto t0 = Clock::now();
      verify_wide(M, &lists[0], &lists[1]);
      wall += ms_since(t0) / replays;
    } else {
      const uint32_t p = pos();
      for (auto& c : q().cards) {
        c->ctl->n_active = M;
        for (uint32_t r = 0; r < M; ++r) c->ctl->cur_token[r] = q().cards[0]->ctl->cur_token[0];
      }
      if (q().mtp) {   // the head's KV pass
        Control* h = q().mtp->hctl.as<Control>();
        h->pos = p - 1;
        h->n_active = M;
        for (uint32_t r = 0; r < M; ++r) h->cur_token[r] = q().cards[0]->ctl->cur_token[0];
      }
      q().verify_pos = p;
      q().verify_k = M - 1;
      q().last_verify_m = M;
      q().rings = false;
      submit(&lists[0], &lists[1]);
      for (auto& c : q().cards) c->ctl->gdn_pend &= ~0xFFu;
    }
    commit(0, verify_ids()[0]);
    size_t o = 0;
    for (uint32_t r = 0; r < 2; ++r) {
      for (size_t k = 0; k < lists[r].kernel_count; ++k) out[o++].second += prof[r]->events[k].duration_us() / replays;
      span[r] += prof[r]->events[lists[r].kernel_count - 1].elapsed_us(prof[r]->events[0]) / replays;
    }
  }
  if (wf) out.emplace_back("host wall ms", wall * 1000);
  for (uint32_t r = 0; r < 2; ++r) out.emplace_back("d" + std::to_string(r) + " span", span[r]);
  return out;
}

void Qwen4ExpTpEngine::verify(uint32_t k) {
  require_spec("verify");
  flush_projection();   // the verify rewrites the taps
  if (k == kWideK && wide_) return verify_wide(kWideRows);
  const uint32_t p = pos();
  // the head's KV pass reads R_{p-1}: no verify at pos 0 with the head (the drafter's lists have none)
  if (k > (eight_ ? kDfRows - 1 : kMaxDraft) || (p == 0 && q().mtp) || size_t(p) + k + 1 > max_len_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::verify: k " + std::to_string(k) + " at pos " +
                             std::to_string(p) + " (max_verify_k() = " + std::to_string(max_verify_k()) +
                             "; pos must be >= 1 and pos + k + 1 <= max_len " + std::to_string(max_len_) + ")");
  if (k > kMaxDraft) return verify_wide(k + 1);   // an 8-row list
  const Control* c0 = q().cards[0]->ctl;
  for (uint32_t r = 0; r <= k; ++r)
    if (c0->cur_token[r] >= model_.desc.vocab)
      throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::verify: id " + std::to_string(c0->cur_token[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  for (auto& c : q().cards) {
    c->ctl->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) c->ctl->cur_token[r] = c0->cur_token[r];
  }
  // The head's KV pass over the same rows at p - 1 .. p + k - 1 (card 1): row r is (hh[r], x_{p+r}).
  if (q().mtp) {
    Control* h = q().mtp->hctl.as<Control>();
    h->pos = p - 1;
    h->n_active = k + 1;
    for (uint32_t r = 0; r <= k; ++r) h->cur_token[r] = c0->cur_token[r];
  }
  q().verify_pos = p;
  q().verify_k = k;
  q().last_verify_m = k + 1;
  q().rings = false;
  if (q().cpu) q().cpu->before_step(k + 1);
  if (q().cpu && q().cpu->on(k + 1))
    submit(&q().cards[0]->verify_cpu[k], &q().cards[1]->verify_cpu[k]);
  else
    submit(&q().cards[0]->verify[k], &q().cards[1]->verify[k]);
  // the lists replayed the committed rows; a second replay must not (gdn_step.cl, DEFERRED)
  for (auto& c : q().cards) c->ctl->gdn_pend &= ~0xFFu;
}

void Qwen4ExpTpEngine::commit(uint32_t j, uint32_t next_token, bool defer_projection) {
  require_spec("commit");
  if (q().verify_k == kNoVerify || j > q().verify_k)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::commit: j " + std::to_string(j) +
                             (q().verify_k == kNoVerify ? " with no verify() pending"
                                                     : " exceeds the last verify's k " + std::to_string(q().verify_k)));
  // rows 0..j are what the next launch replays into the GDN state on both cards - they sit in the parity the
  // verify wrote, the other one (gdn_step.cl, DEFERRED). Row j's pre-mixer H (hh row 1 + j) is the next iteration's
  // R_{pos-1}.
  for (auto& c : q().cards) {
    c->ctl->gdn_pend = (j + 1) | ((((c->ctl->gdn_pend >> 8) & 1u) ^ 1u) << 8);
    c->ctl->pos = q().verify_pos + j + 1;
    c->ctl->n_active = 1;
    c->ctl->cur_token[0] = next_token;
  }
  // the next list's row 0 read ahead - not while the MTP head's draft steps cross between the cards: drive reads beside
  // their all-reduce made card 1 read a flag before its trailer (3 stale chunks in one served tp MTP run, none with
  // the reads before the step)
  if (q().ple && !q().mtp) q().ple->ahead(q().verify_pos + j + 1, &next_token, 0);
  if (q().mtp) q().cards[1]->imm.copy(q().mtp->hh_row(0), q().mtp->hh_row(1 + j), size_t(model_.desc.hc_n()) * 2);
  if (q().rings) {
    // A wide-form list wrote no ring slot: each card's commit list writes rows 0..j's (the head's at pos - 1 on card 1).
    // Row 0's id is the verify's (the 16-row list's argmax moved wide_cur[0]). Not beside another request's lists
    // (a step's rule): their crossings spin within a bound, and a list run beside them takes the cards' time.
    const std::lock_guard running(run_mu_);
    for (auto& c : q().cards) {
      c->ctl->wide_cur[0] = q().wide_x0;
      Control* cc = c->commit_ctl->as<Control>();
      cc->pos = q().verify_pos;
      cc->n_active = j + 1;
      std::memcpy(cc->wide_cur, c->ctl->wide_cur, sizeof(cc->wide_cur));
      if (c->commit_hctl) {
        Control* hc = c->commit_hctl->as<Control>();
        hc->pos = q().verify_pos - 1;
        hc->n_active = j + 1;
      }
    }
    // beside the drafter, deferred with the projection: each card's commit list rides the next step's submission
    // (Qwen4ExpEngine::commit's rule; nothing between reads the rings: the draft lists read the drafter's)
    q().commit_pending = true;
    if (!(defer_projection && drafter_)) flush_commit();
  }
  q().verify_k = kNoVerify;
  // the committed rows' taps (rows 0..j: positions verify_pos .. + j) into the drafter's ring on card 0, before
  // anything rewrites the taps - at the front of the next draft's submit when deferred
  if (drafter_) {
    const auto df = df_use();
    // a verify_rows run's first row in the row taps (its group's row cards write theirs from row kWideRows g)
    const uint32_t r0 = (q().rows_g == kAllRows ? 0 : q().rows_g * kWideRows) + q().rows_at;
    if (q().rows_at != kNoRows && r0 + j + 1 <= drafter_->rows_projection_rows()) {
      rows_commits_.push_back({q().index, r0, j + 1, q().verify_pos});   // straight from the row taps, with the others
    } else {
      if (q().rows_at != kNoRows) {   // past the rows projection: its rows of the row taps into its session's taps
        const size_t row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
        q().cards[0]->imm.copy(drafter_->taps().ptr(),
                               static_cast<const uint8_t*>(drafter_->rows_taps().ptr()) + r0 * row, (j + 1) * row);
      }
      q().df_pending = &drafter_->projection(q().verify_pos, j + 1);
    }
    if (!defer_projection) flush_projection();
  }
}

void Qwen4ExpTpEngine::mtp_step1() {
  if (drafter_) {   // verify(0) + commit(0) at every pos: the projection in commit keeps the ring filled
    verify(0);
    commit(0, verify_ids()[0]);
    return;
  }
  if (pos() == 0) {
    // No R_{-1}: the plain lists, which read and write gdn_state (no committed rows at pos 0), then card 1's pre-mixer
    // H into hh row 0.
    step_plain();
    q().cards[1]->imm.copy(q().mtp->hh_row(0), q().cards[1]->buffers.H.ptr(), size_t(model_.desc.hc_n()) * 2);
    return;
  }
  verify(0);
  commit(0, verify_ids()[0]);
}

void Qwen4ExpTpEngine::flush_gdn() {
  flush_commit();
  if (!spec_on() || (q().cards[0]->ctl->gdn_pend & 0xFFu) == 0) return;
  const std::lock_guard running(run_mu_);   // not beside another request's lists (commit's rule)
  for (auto& c : q().cards) {   // no crossing in a flush list: each card on its own
    const uint32_t n = c->ctl->n_active;
    c->ctl->n_active = 0;   // the flush list replays and stores only
    c->run({c->flush->list.handle()});
    c->fence.wait();
    c->ctl->gdn_pend &= ~0xFFu;
    c->ctl->n_active = n;
  }
}

void Qwen4ExpTpEngine::read_draft_logits_into(float* host, uint32_t i) {
  require_mtp("read_draft_logits_into");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_logits_into: draft " + std::to_string(i));
  const size_t cv = q().cards[0]->desc.vocab;
  q().cards[0]->imm.copy(host, static_cast<const uint8_t*>(q().cards[0]->buffers.logits.ptr()) + size_t(i) * cv * 4, cv * 4);
  q().cards[1]->imm.copy(host + cv, static_cast<const uint8_t*>(q().mtp->logits.ptr()) + size_t(i) * model_.desc.vocab * 4,
                      cv * 4);
}

// --- several requests' verifies in one list a card (see the header) --------------------------------------------------
namespace {
// each request's calls act on it for a call that walks several: the thread's bound request put back after it
struct Rebind {
  uint64_t& serial;
  uint32_t& seq;
  const uint64_t was_serial;
  const uint32_t was_seq;
  Rebind(uint64_t& s, uint32_t& q) : serial(s), seq(q), was_serial(s), was_seq(q) {}
  ~Rebind() {
    serial = was_serial;
    seq = was_seq;
  }
};
}  // namespace

// group g's list on card r over the runs of `order` at `rows` rows each, `wide` (when in the set) at kDfRows (card 0's
// taps the drafter's layers of every row, the group's 16 rows of the row taps; kAllRows all 32); `prof` a timestamp
// event a launch
CapturedStep Qwen4ExpTpEngine::group_list(uint32_t g, uint32_t r, const std::vector<uint32_t>& order, uint32_t rows,
                                          uint32_t wide, uint32_t M, ProfileEvents* prof, CpuExperts* cpu) {
  std::vector<RowRun> runs;
  for (uint32_t sq : order) runs.push_back({&seqs_[sq]->cards[r]->buffers, nullptr, sq == wide ? kDfRows : rows});
  ListSpec ls;
  ls.kind = ListKind::Verify;
  ls.M = M;
  ls.runs = runs;
  ls.prof = prof;
  ls.cpu = cpu;
  ls.card = r;
  if (r == 0) {
    const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
    ls.df_taps = static_cast<uint8_t*>(drafter_->rows_taps().ptr()) + (g == kAllRows ? 0 : g * kWideRows) * tap_row;
    ls.df_layers = &drafter_->tap_layers();
  }
  Card& c = *row_group(g).cards[r];
  std::unique_ptr<ProfileEvents> tp_prof;
  if (!prof && c.trace_anchor) {
    tp_prof = std::make_unique<ProfileEvents>(c.ctx);
    ls.prof = tp_prof.get();
  }
  CapturedStep built = build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, ls, nullptr, &c.binding_w);
  if (tp_prof) c.trace_profs.emplace(built.list.handle(), Card::TraceList{std::move(tp_prof), built.labels});
  return built;
}

std::vector<std::pair<std::string, double>> Qwen4ExpTpEngine::profile_rows(const std::vector<Run>& runs,
                                                                           uint32_t replays) {
  if (!rows_built() || runs.size() < 2) throw std::logic_error("profile_rows: no verify over several requests");
  std::vector<uint32_t> order, ks;
  for (const Run& r : runs) {
    order.push_back(r.slot);
    ks.push_back(r.k);
  }
  // runs over both groups: the 32-row list (4 rows each, its one list under every request)
  const uint32_t g = spans(order) ? kAllRows : group_of(runs[0].slot);
  for (const Run& r : runs)
    if (g != kAllRows && group_of(r.slot) != g) throw std::invalid_argument("profile_rows: the runs of one group");
  std::sort(order.begin(), order.end());
  RowGroup& gr = row_group(g);
  const std::vector<uint32_t> per = g == kAllRows ? std::vector<uint32_t>(ks.size(), kVerifyRows)
                                                  : verify_row_widths(ks, !gr.lists8[0].empty(), !gr.lists84[0].empty());
  if (per.empty()) throw std::invalid_argument("profile_rows: drafts no list takes");
  uint32_t wide = ~0u;
  for (size_t i = 0; i < runs.size(); ++i)
    if (per[i] == kDfRows && runs.size() > 2) wide = runs[i].slot;
  if (wide != ~0u) throw std::invalid_argument("profile_rows: a set with one request at 8 rows is not profiled");
  const bool two8 = g != kAllRows && runs.size() == 2 && per[0] == kDfRows, two4 = g != kAllRows && two_short(ks);
  const uint32_t list_m = two4 ? kDfRows : g == kAllRows ? kTpRows : kWideRows;
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  const bool use_cpu = cpu && cpu->on(list_m) &&
                       !(two8 ? gr.cpu_lists8 : two4 ? gr.cpu_lists2 : gr.cpu_lists)[0].empty();
  const auto& list_set = [&](uint32_t r) -> auto& {
    return (use_cpu ? (two8 ? gr.cpu_lists8 : two4 ? gr.cpu_lists2 : gr.cpu_lists)
                    : (two8 ? gr.lists8 : two4 ? gr.lists2 : gr.lists))[r];
  };
  const std::vector<uint32_t> key = g == kAllRows ? every_slot() : order;
  std::array<std::unique_ptr<ProfileEvents>, 2> prof;
  std::array<std::optional<CapturedStep>, 2> kept;
  for (uint32_t r = 0; r < 2; ++r) {
    auto& lists = list_set(r);
    prof[r] = std::make_unique<ProfileEvents>(gr.cards[r]->ctx);
    CapturedStep p =
        group_list(g, r, key, two8 ? kDfRows : kVerifyRows, ~0u, list_m, prof[r].get(), use_cpu ? cpu : nullptr);
    kept[r].emplace(std::move(lists.at(key)));
    lists.erase(key);
    lists.emplace(key, std::move(p));
  }
  std::vector<std::pair<std::string, double>> out;
  for (uint32_t r = 0; r < 2; ++r) {
    const CapturedStep& l = list_set(r).at(key);
    for (size_t k = 0; k < l.kernel_count; ++k) out.emplace_back("d" + std::to_string(r) + " " + l.labels[k], 0.0);
  }
  double wall = 0, span[2] = {};   // span: a card's first launch's start to its last one's end
  const uint32_t was = seq_;
  for (uint32_t i = 0; i < replays; ++i) {
    for (auto& p : prof)
      for (l0::Event& e : p->events) e.reset();
    for (const Run& u : runs) {
      seq_ = u.slot;
      for (uint32_t d = 0; d < u.k; ++d) set_draft_input(d, pending());
    }
    const auto t0 = Clock::now();
    verify_rows(runs);
    wall += ms_since(t0) / replays;
    for (const Run& u : runs) {
      seq_ = u.slot;
      commit(0, verify_ids()[0]);
    }
    size_t at = 0;
    for (uint32_t r = 0; r < 2; ++r) {
      const size_t n = list_set(r).at(key).kernel_count;
      for (size_t k = 0; k < n; ++k, ++at) out[at].second += prof[r]->events[k].duration_us() / replays;
      span[r] += prof[r]->events[n - 1].elapsed_us(prof[r]->events[0]) / replays;
    }
  }
  seq_ = was;
  out.emplace_back("host wall ms", wall * 1000);
  for (uint32_t r = 0; r < 2; ++r) out.emplace_back("d" + std::to_string(r) + " span", span[r]);
  for (uint32_t r = 0; r < 2; ++r) {
    auto& lists = list_set(r);
    lists.erase(key);
    lists.emplace(key, std::move(*kept[r]));
  }
  return out;
}

void Qwen4ExpTpEngine::build_rows() {
  const model::Qwen4ExpDesc& d = model_.desc;
  const kernels::qwen4exp::Q4Shapes& sh = kernels::qwen4exp::shapes(d);
  const uint32_t seqs = uint32_t(seqs_.size());
  if (rows_built() || !drafter_ || !drafter_->split() || seqs < 2 || !rows_drafter(d) ||
      !std::ifstream(kernels::path(kernels::qwen4exp::tp_wide_moe_cross_variant(0, kWideRows, sh))).good() ||
      !std::ifstream(kernels::path(kernels::qwen4exp::tp_gdn_defer_runs_variant(kVerifyRows, 4, sh))).good())
    return;
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  const auto has_cpu_bins = [&](uint32_t M, bool rows32) {
    if (!cpu) return false;
    const std::string mv = rows32 ? kernels::qwen4exp::tp_rows_moe_variant(M, true, sh, true)
                                  : kernels::qwen4exp::tp_wide_moe_variant(M, true, true, sh);
    return std::ifstream(kernels::path(mv)).good() &&
           std::ifstream(kernels::path(kernels::qwen4exp::route_variant(M, sh, true))).good();
  };
  const bool cpu16 = has_cpu_bins(kWideRows, false);
  const bool cpu8 = has_cpu_bins(kDfRows, false);
  const bool cpu32 = has_cpu_bins(kTpRows, true);
  group1_ = rows_group1(seqs);
  const auto cards = [&](RowGroup& gr, uint32_t rows) {
    for (uint32_t r = 0; r < 2; ++r) {
      gr.cards[r] = std::make_unique<Card>(seqs_[0]->cards[r]->ctx, d, r, max_len_, true, false, rows);
      if (!top_variant_[0].empty() && !top_variant_[1].empty())
        gr.cards[r]->make_top(top_variant_[r], seqs_[0]->cards[0]->desc.vocab);
      // its KV is the pool's, as a request card's (the list's attention reads each run's own pages)
      gr.cards[r]->buffers.pool = pools_[r].get();
      gr.cards[r]->buffers.pages = pools_[r]->table(0);
      gr.cards[r]->buffers.zero(gr.cards[r]->imm, 0);
    }
    wire(gr.cards, false);
    wire(gr.cards, true);
    for (auto& c : gr.cards) c->zero_own();
  };
  for (uint32_t g = 0; g < (group1_ ? 2u : 1u); ++g) {
    RowGroup& gr = groups_[g];
    cards(gr, kWideRows);
    const auto rows_list = [&](uint32_t r, const std::vector<uint32_t>& order, uint32_t rows, uint32_t wide = ~0u,
                               uint32_t M = kWideRows, CpuExperts* list_cpu = nullptr) {
      return group_list(g, r, order, rows, wide, M, nullptr, list_cpu);
    };
    for (uint32_t set = 1; set < (1u << seqs); ++set) {
      std::vector<uint32_t> order;
      for (uint32_t q = 0; q < seqs; ++q)
        if (set >> q & 1) order.push_back(q);
      if (order.size() < 2 || order.size() * kVerifyRows > kWideRows ||
          std::any_of(order.begin(), order.end(), [&](uint32_t q) { return group_of(q) != g; }))
        continue;
      for (uint32_t r = 0; r < 2; ++r) {
        gr.lists[r].emplace(order, rows_list(r, order, kVerifyRows));
        if (cpu16) gr.cpu_lists[r].emplace(order, rows_list(r, order, kVerifyRows, ~0u, kWideRows, cpu));
        if (eight_ && order.size() * kDfRows == kWideRows) {
          gr.lists8[r].emplace(order, rows_list(r, order, kDfRows));
          gr.lists2[r].emplace(order, rows_list(r, order, kVerifyRows, ~0u, kDfRows));   // 4 rows each, 8 shared
          if (cpu16) gr.cpu_lists8[r].emplace(order, rows_list(r, order, kDfRows, ~0u, kWideRows, cpu));
          if (cpu8) gr.cpu_lists2[r].emplace(order, rows_list(r, order, kVerifyRows, ~0u, kDfRows, cpu));
        }
        if (eight_ && kDfRows + (order.size() - 1) * kVerifyRows == kWideRows)   // three: one at 8 rows
          for (uint32_t w : order) {
            gr.lists84[r].emplace(std::pair{order, w}, rows_list(r, order, kVerifyRows, w));
            if (cpu16) gr.cpu_lists84[r].emplace(std::pair{order, w}, rows_list(r, order, kVerifyRows, w, kWideRows, cpu));
          }
      }
    }
  }
  // a step over both groups: one 32-row list a card, request q's rows at q x 4 whichever requests step (q4m and
  // Flash-Next, where the RUNS8 GDN step and the row card's MoE are built). q4m: 5 / 6 / 7 / 8 requests at K 3 verify in
  // 19.43 / 20.16 / 20.82 / 21.16 ms against the two groups' lists one after the other's 22.80 / 23.85 / 28.43 / 28.84
  // (4k int8); up to 4 requests a group's 16-row list stays (four at K 3 14.25 ms against 18.02 on the 32-row list).
  // Flash-Next (int3 experts): 5 / 6 / 7 / 8 at K 3 36.11 / 37.33 / 38.59 / 39.45 against the groups' 36.17 / 40.14 at
  // 5 / 6
  if (group1_ && std::ifstream(kernels::path(kernels::qwen4exp::tp_gdn_defer_runs_variant(kVerifyRows, seqs, sh))).good() &&
      std::ifstream(kernels::path(kernels::qwen4exp::tp_rows_moe_variant(kTpRows, false, sh))).good()) {
    cards(all_, kTpRows);
    for (uint32_t r = 0; r < 2; ++r) {
      all_.lists[r].emplace(every_slot(), group_list(kAllRows, r, every_slot(), kVerifyRows, ~0u, kTpRows, nullptr));
      if (cpu32)
        all_.cpu_lists[r].emplace(every_slot(),
                                  group_list(kAllRows, r, every_slot(), kVerifyRows, ~0u, kTpRows, nullptr, cpu));
    }
  }
}

void Qwen4ExpTpEngine::verify_rows(const std::vector<Run>& runs) {
  const std::string who = "runtime::qwen4exp::Qwen4ExpTpEngine::verify_rows: ";
  const uint32_t most = (group1_ ? 2 : 1) * (kWideRows / kVerifyRows);
  if (runs.empty() || runs.size() > most)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." + std::to_string(most));
  std::vector<uint32_t> slots;
  for (const Run& r : runs) slots.push_back(r.slot);
  if (spans(slots)) {   // over both groups: the 32-row list, 4 rows each
    for (const Run& r : runs)
      if (r.k > kMaxDraft) throw std::invalid_argument(who + "k " + std::to_string(r.k));
    verify_group(kAllRows, runs);
    rows_runs_ = runs;
    return;
  }
  std::array<std::vector<Run>, 2> part;
  for (const Run& r : runs) part[group_of(r.slot)].push_back(r);
  for (uint32_t g = 0; g < 2; ++g)   // each group's K by its count of requests (a group's lone run its own verify)
    for (const Run& r : part[g])
      if (r.k > rows_max_k(uint32_t(part[g].size()), g)) throw std::invalid_argument(who + "k " + std::to_string(r.k));
  std::map<uint32_t, std::vector<uint32_t>> ids;   // each request's argmaxes
  for (uint32_t g = 0; g < 2; ++g) {
    if (part[g].empty()) continue;
    verify_group(g, part[g]);
    size_t at = 0;
    for (const Run& r : part[g]) {
      ids[r.slot].assign(rows_ids_.begin() + at, rows_ids_.begin() + at + r.k + 1);
      at += r.k + 1;
    }
  }
  rows_runs_ = runs;   // the argmaxes back to back in the call's order
  rows_ids_.clear();
  for (const Run& r : runs) rows_ids_.insert(rows_ids_.end(), ids[r.slot].begin(), ids[r.slot].end());
}

void Qwen4ExpTpEngine::verify_group(uint32_t g, const std::vector<Run>& runs) {
  RowGroup& gr = row_group(g);
  const bool all32 = g == kAllRows;   // the 32-row list: every request's 4 rows at its slot x 4
  const uint32_t width = all32 ? kTpRows : kWideRows;
  const std::string who = "runtime::qwen4exp::Qwen4ExpTpEngine::verify_rows: ";
  if (runs.empty() || runs.size() * kVerifyRows > width)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." +
                                std::to_string(width / kVerifyRows));
  for (size_t i = 0; i < runs.size(); ++i) {
    if (runs[i].slot >= seqs_.size()) throw std::out_of_range(who + "no request " + std::to_string(runs[i].slot));
    for (size_t k = 0; k < i; ++k)
      if (runs[k].slot == runs[i].slot) throw std::invalid_argument(who + "request " + std::to_string(runs[i].slot) + " twice");
  }
  const Rebind was(bound_serial_, bound_seq_);
  const auto use = [&](uint32_t s) {
    bound_serial_ = serial_;
    bound_seq_ = s;
  };
  rows_ids_.clear();
  // each run's rows (verify_row_widths): two requests with a draft past kMaxDraft 8 rows each, three the one past it 8,
  // else 4 (the 32-row list: 4 each)
  std::vector<uint32_t> ks;
  for (const Run& r : runs) ks.push_back(r.k);
  const std::vector<uint32_t> per = all32 ? std::vector<uint32_t>(ks.size(), kVerifyRows)
                                          : verify_row_widths(ks, !gr.lists8[0].empty(), !gr.lists84[0].empty());
  bool one = !gr.cards[0] || runs.size() == 1;   // a group's lone run at any K: its own verify
  if (per.empty() && !one) throw std::invalid_argument(who + "drafts no list of " + std::to_string(runs.size()) + " takes");
  for (size_t i = 0; i < runs.size() && !one; ++i) {
    use(runs[i].slot);
    if (size_t(pos()) + per[i] > max_len_) one = true;
  }
  if (one) {   // each its own verify
    for (const Run& r : runs) {
      use(r.slot);
      verify(r.k);
      const uint32_t* v = verify_ids();
      rows_ids_.insert(rows_ids_.end(), v, v + r.k + 1);
    }
    return;
  }
  // the list's runs in slot order (one list a set of requests; the 32-row list's every request, request q at rows
  // q x 4): run i of the call is the list's run at[i]
  std::vector<uint32_t> order;
  for (const Run& r : runs) order.push_back(r.slot);
  std::sort(order.begin(), order.end());
  std::vector<uint32_t> at(runs.size());
  for (size_t i = 0; i < runs.size(); ++i)
    at[i] = uint32_t(std::find(order.begin(), order.end(), runs[i].slot) - order.begin());
  std::vector<uint32_t> row0(runs.size(), 0);   // each run's first row in the list
  uint32_t wide = ~0u, all = 0;                 // the run at kDfRows among more than two (its list's key), the rows
  for (size_t i = 0; i < runs.size(); ++i) {
    if (all32) {
      row0[i] = runs[i].slot * kVerifyRows;
      all = std::max(all, row0[i] + kVerifyRows);
      continue;
    }
    for (size_t j = 0; j < runs.size(); ++j)
      if (at[j] < at[i]) row0[i] += per[j];
    all += per[i];
    if (per[i] == kDfRows && runs.size() > 2) wide = runs[i].slot;
  }
  const std::vector<uint32_t> key = all32 ? every_slot() : order;
  std::vector<uint32_t> idle;   // the 32-row list's requests that do not step: no rows (n_active 0), nothing replayed
  if (all32)
    for (uint32_t sq : key)
      if (!std::ranges::binary_search(order, sq)) idle.push_back(sq);
  const std::lock_guard running(run_mu_);   // another request's lists are not on the cards
  const bool two8 = !all32 && runs.size() == 2 && per[0] == kDfRows, two4 = !all32 && two_short(ks);
  const uint32_t list_m = all32 ? kTpRows : two4 ? kDfRows : kWideRows;
  // each run's rows past its drafts, the idle requests' rows below the last run's, and dead tail rows past `all`:
  // the MoE plans none of their pairs (Control::cut_rows)
  uint32_t cut = 0;
  for (size_t i = 0; i < runs.size(); ++i)
    for (uint32_t r = runs[i].k + 1; r < per[i]; ++r) cut |= 1u << (row0[i] + r);
  for (uint32_t sq : idle)
    if (sq * kVerifyRows < all) cut |= ((1u << kVerifyRows) - 1) << (sq * kVerifyRows);
  for (uint32_t r = all; r < list_m; ++r) cut |= 1u << r;
  for (auto& rc : gr.cards) {
    rc->ctl->n_active = all;
    rc->ctl->cut_rows = cut;
    if (all32) std::fill(std::begin(rc->ctl->deep_cur), std::begin(rc->ctl->deep_cur) + kTpRows, 0u);
  }
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    flush_projection();   // the verify rewrites the taps
    flush_commit();       // the shared rows' lists do not take it
    claim();
    if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
    if (q().lent) throw std::logic_error(who + "a request whose buffers are lent");
    const uint32_t p = pos();
    if (p == 0) throw std::runtime_error(who + "request " + std::to_string(runs[i].slot) + " at pos 0");
    Control* c = q().cards[0]->ctl;
    const uint32_t n = per[i];
    for (uint32_t r = runs[i].k + 1; r < n; ++r) c->cur_token[r] = c->cur_token[runs[i].k];
    for (uint32_t r = 0; r < n; ++r) {
      if (c->cur_token[r] >= model_.desc.vocab)
        throw std::runtime_error(who + "id " + std::to_string(c->cur_token[r]) + " in row " + std::to_string(r) +
                                 " of request " + std::to_string(runs[i].slot) + " is outside the vocabulary");
      for (auto& rc : gr.cards) {
        if (all32) {   // the 32-row list embeds from deep_cur
          rc->ctl->deep_cur[row0[i] + r] = c->cur_token[r];
          continue;
        }
        rc->ctl->wide_cur[row0[i] + r] = c->cur_token[r];
        if (all <= kDfRows) rc->ctl->cur_token[row0[i] + r] = c->cur_token[r];   // the 8-row list embeds from cur_token
      }
    }
    for (auto& o : q().cards) {
      o->ctl->n_active = n;
      std::copy(c->cur_token, c->cur_token + n, o->ctl->cur_token);
      if (n == kDfRows) std::copy(c->cur_token, c->cur_token + n, o->ctl->wide_cur);   // its wide parts' ids
    }
    q().wide_x0 = c->cur_token[0];
    need_pages(p + n, "a verify");
    q().verify_pos = p;
  }
  if (pf_lend_) pf_lend_(false);   // no step runs here: the table rows may change
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  const bool cpu_on = cpu && cpu->on(list_m) &&
                      !(wide != ~0u ? gr.cpu_lists84[0].empty()
                                    : (two8 ? gr.cpu_lists8 : two4 ? gr.cpu_lists2 : gr.cpu_lists)[0].empty());
  std::array<CapturedStep*, 2> list;
  for (uint32_t r = 0; r < 2; ++r)
    list[r] = cpu_on
                  ? (wide != ~0u ? &gr.cpu_lists84[r].at({order, wide})
                                 : &(two8 ? gr.cpu_lists8 : two4 ? gr.cpu_lists2 : gr.cpu_lists)[r].at(key))
                  : (wide != ~0u ? &gr.lists84[r].at({order, wide})
                                 : &(two8 ? gr.lists8 : two4 ? gr.lists2 : gr.lists)[r].at(key));
  // the idle requests' Controls in the list: no rows and no committed rows to replay, as they were afterwards (their
  // next step replays them); their gathers' wait passes
  struct Held {
    uint32_t n_active, gdn_pend;
  };
  std::vector<std::array<Held, 2>> held;
  for (uint32_t sq : idle) {
    Seq& o = *seqs_[sq];
    held.push_back({});
    for (uint32_t r = 0; r < 2; ++r) {
      Control* c = o.cards[r]->ctl;
      held.back()[r] = {c->n_active, c->gdn_pend};
      c->n_active = 0;
      c->gdn_pend &= ~0xFFu;
    }
    if (o.ple) o.ple_ready->host_signal();
  }
  const auto restore = [&] {
    for (size_t i = 0; i < idle.size(); ++i)
      for (uint32_t r = 0; r < 2; ++r) {
        Control* c = seqs_[idle[i]]->cards[r]->ctl;
        c->n_active = held[i][r].n_active;
        c->gdn_pend = held[i][r].gdn_pend;
      }
  };
  std::array<Card::TraceList*, 2> rprofs{};
  std::array<bool, 2> rprofs_ok{false, false};
  if (gr.cards[0]->trace_anchor) {
    for (uint32_t r = 0; r < 2; ++r) {
      rprofs[r] = gr.cards[r]->trace_prof_for(list[r]->list.handle());
      rprofs_ok[r] = rprofs[r] && gr.cards[r]->reset_trace_prof(rprofs[r]);
    }
  }
  // --n-gram-location ssd: each request's rows staged; the lists' gathers wait on each request's event
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    if (!q().ple) continue;
    q().ple_ready->host_reset();
    q().ple->begin(pos(), q().cards[0]->ctl->cur_token, per[i]);
  }
  // each card: the row card's Control and every run's in, the list, theirs out
  const auto run = [&](uint32_t r) {
    Card& rc = *gr.cards[r];
    std::vector<ze_command_list_handle_t> h{rc.ctl_in.handle()};
    for (uint32_t sq : key) h.push_back(seqs_[sq]->cards[r]->ctl_in.handle());
    h.push_back(list[r]->list.handle());
    h.push_back(rc.ctl_out.handle());
    for (uint32_t sq : key) h.push_back(seqs_[sq]->cards[r]->ctl_out.handle());
    rc.queue.execute(uint32_t(h.size()), h.data(), &rc.fence);
  };
  std::exception_ptr ple_err;
  std::string bad;
  {
    char rargs[64];
    if (common::chrome_trace::enabled()) {
      std::snprintf(rargs, sizeof(rargs), "\"n\":%u,\"reqs\":%zu", all, runs.size());
    }
    common::chrome_trace::ScopedSpan rsp(common::chrome_trace::kPidCpu, common::chrome_trace::current_main_tid(),
                                         "step", "q4_tp_submit_wait", common::chrome_trace::enabled() ? rargs : "");
    if (cpu_on) cpu->before_step(list_m, cut);
    side_.start([&] { run(1); });
    try {
      run(0);
    } catch (...) {
      side_.join();
      if (cpu_on) cpu->reset();
      restore();
      throw;
    }
    side_.join();
    for (const Run& x : runs) {
      use(x.slot);
      if (!q().ple) continue;
      try {
        q().ple->finish();
      } catch (...) {
        if (!ple_err) ple_err = std::current_exception();
      }
      q().ple_ready->host_signal();
    }
    for (uint32_t r = 0; r < 2; ++r)
      if (!gr.cards[r]->fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
        bad = "card " + std::to_string(r) + "'s verify over several requests did not finish within " +
              std::to_string(opt_.timeout_ms) + " ms";
  }
  if (bad.empty()) {
    for (uint32_t r = 0; r < 2; ++r)
      if (rprofs_ok[r]) gr.cards[r]->emit_trace_prof(rprofs[r], "q4_verify_rows");
  }
  for (uint32_t r = 0; r < 2 && bad.empty(); ++r) bad = crossing_error(*gr.cards[r], r, "verify over several requests");
  if (bad.empty() && pf_decode_route_)
    for (uint32_t r = 0; r < 2; ++r)
      pf_decode_route_(r, gr.cards[r]->imm, gr.cards[r]->buffers, all, cut);
  restore();
  if (!bad.empty()) {
    if (cpu_on) cpu->reset();
    for (const Run& x : runs) {
      use(x.slot);
      q().broken = true;
    }
    for (auto& rc : gr.cards) rc->zero_own();   // the row cards' crossings start again in step
    throw std::runtime_error("tensor parallel: " + bad + ". Their states are not valid; reset() each before its next step");
  }
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    merge_heads();   // its rows' two halves, as its own verify's
    q().verify_k = runs[i].k;
    q().last_verify_m = per[i];
    q().rings = per[i] == kDfRows;   // an 8-row run wrote no ring slot: its commit runs the commit list
    q().rows_at = row0[i];
    q().rows_g = g;
    for (auto& o : q().cards) o->ctl->gdn_pend &= ~0xFFu;   // the list replayed the committed rows
    const uint32_t* v = verify_ids();
    rows_ids_.insert(rows_ids_.end(), v, v + runs[i].k + 1);
  }
  if (ple_err) std::rethrow_exception(ple_err);
}

void Qwen4ExpTpEngine::read_rows_logits_into(float* host, uint32_t r0, uint32_t n) {
  const Rebind was(bound_serial_, bound_seq_);
  uint32_t at = 0;
  for (const Run& r : rows_runs_) {   // the run holding rows r0 .. r0 + n - 1 of the back-to-back argmaxes
    if (r0 >= at && r0 + n <= at + r.k + 1) {
      bound_serial_ = serial_;
      bound_seq_ = r.slot;
      if (r0 == at) return read_logits_into(host, n);
      std::vector<float> all(size_t(r0 - at + n) * model_.desc.vocab);
      read_logits_into(all.data(), r0 - at + n);
      std::memcpy(host, all.data() + size_t(r0 - at) * model_.desc.vocab, size_t(n) * model_.desc.vocab * 4);
      return;
    }
    at += r.k + 1;
  }
  throw std::out_of_range("read_rows_logits_into: rows " + std::to_string(r0) + " + " + std::to_string(n));
}

void Qwen4ExpTpEngine::draft_tap_rows(const std::vector<DraftRun>& runs) {
  const std::string who = "runtime::qwen4exp::Qwen4ExpTpEngine::draft_tap_rows: ";
  if (!drafter_ || !rows_built()) throw std::logic_error(who + "no drafter beside the row lists (build_rows)");
  const Rebind was(bound_serial_, bound_seq_);
  const auto use = [&](uint32_t s) {
    bound_serial_ = serial_;
    bound_seq_ = s;
  };
  const std::lock_guard running(run_mu_);   // another request's lists are not on the cards
  for (const DraftRun& r : runs) {
    if (r.slot >= seqs_.size()) throw std::out_of_range(who + "no request " + std::to_string(r.slot));
    use(r.slot);
    if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
    if (r.k == 0 || r.k > max_verify_k())
      throw std::runtime_error(who + "k " + std::to_string(r.k) + " of request " + std::to_string(r.slot) +
                               " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "]");
    flush_projection(false);   // its committed rows into its ring first (the row lists' commits ride the first pass)
    flush_commit();
  }
  const auto at = [&](uint32_t slot) {
    use(slot);
    return TapDrafter::SlotAt{pos(), max_len_, pending()};
  };
  std::vector<ze_command_list_handle_t> rows_projection;   // card 0's, before the first pass's layers (none without runs)
  if (!runs.empty()) rows_projection = take_rows_projection();
  // a list on card r between the pass's requests' Controls in and out (the layers' list reads card 0's, the head's
  // writes each request's drafts into card 1's)
  std::vector<TapDrafter::DraftRun> pass;
  const auto on = [&](uint32_t r, l0::CmdList& list) {
    Card& rc = *groups_[0].cards[r];
    std::vector<ze_command_list_handle_t> h;
    for (const TapDrafter::DraftRun& x : pass) h.push_back(seqs_[x.slot]->cards[r]->ctl_in.handle());
    if (r == 0)
      for (ze_command_list_handle_t x : std::exchange(rows_projection, {})) h.push_back(x);
    h.push_back(list.handle());
    for (const TapDrafter::DraftRun& x : pass) h.push_back(seqs_[x.slot]->cards[r]->ctl_out.handle());
    rc.queue.execute(uint32_t(h.size()), h.data(), &rc.fence);
    rc.fence.wait();
  };
  // a group's runs packed into a pass while their blocks fit its rows (the drafter's lists a group of sessions)
  const uint32_t cap = drafter_->draft_rows_max();
  std::vector<DraftRun> ord(runs);
  std::stable_sort(ord.begin(), ord.end(), [&](const DraftRun& a, const DraftRun& b) {
    return group_of(a.slot) < group_of(b.slot);
  });
  std::vector<TapDrafter::DraftRun> all;
  for (const DraftRun& r : ord) all.push_back({r.slot, r.k, r.temperature, r.seed});
  const bool one = drafter_->draft_rows_one_pass(all);   // both groups' runs in one pass
  for (size_t i = 0; i < ord.size();) {
    pass.clear();
    uint32_t rows = 0;
    for (; i < ord.size() && (one || (rows + ord[i].k + 1 <= cap &&
                                      (pass.empty() || group_of(ord[i].slot) == group_of(pass[0].slot))));
         ++i) {
      pass.push_back({ord[i].slot, ord[i].k, ord[i].temperature, ord[i].seed});
      rows += ord[i].k + 1;
    }
    drafter_->draft_rows_with(pass, at, [&](l0::CmdList& list) { on(0, list); },
                              [&](l0::CmdList& list) { on(1, list); });
    for (const TapDrafter::DraftRun& x : pass) {   // card 0's verify reads its own Control
      use(x.slot);
      for (uint32_t d = 1; d <= x.k; ++d) q().cards[0]->ctl->cur_token[d] = q().cards[1]->ctl->cur_token[d];
    }
  }
  for (const DraftRun& r : runs) {
    use(r.slot);
    if (q().ple)
      q().ple->ahead(pos(), q().cards[0]->ctl->cur_token, 1, r.k);
  }
}

}  // namespace runtime::qwen4exp
