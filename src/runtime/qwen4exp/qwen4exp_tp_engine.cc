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

#include "common/round_parts.h"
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
  layer_slice_ = prefill_layer_slice();
  if (!model_.placement.tp || model_.parts.size() != 2)
    throw std::invalid_argument("runtime::qwen4exp::Qwen4ExpTpEngine: the model was not loaded at the tp placement");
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
  if (opt_.timeout_ms == 0)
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
      // the CPU route only at its widths, or asked for by name (which refuses any other model); none for int3 or int8
      // experts (the CPU computes int4 blocks only: the cards read an int3 export's host experts through the table,
      // and the planner keeps every int8 expert on the cards)
      if (!model_.desc.forms.any_int3() && !model_.desc.forms.int8() && CpuExperts::has_host_experts(model_) &&
          (CpuExperts::built_for(model_.desc) || cpu_experts == CpuExperts::Mode::All))
        q().cpu = std::make_unique<CpuExperts>(std::vector<l0::Context*>{&d0, &d1}, model_, cpu_experts,
                                               seq_ ? seqs_[0]->cpu.get() : cpu_pool_of);
      else if (cpu_experts == CpuExperts::Mode::All && seq_ == 0)   // asked for by name (auto is silent)
        std::fprintf(stderr, "experts: every routed expert is on the cards, so there is nothing for the CPU to compute "
                     "(--host-experts cpu has no effect)\n");
    }
    for (uint32_t r = 0; r < 2; ++r) {
      q().cards[r]->step.emplace(build_card(r, nullptr));
      if (q().cpu) q().cards[r]->step_cpu.emplace(build_card(r, nullptr, q().cpu.get()));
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
          c.verify.push_back(capture(c, r, ls, hb, &c.binding));
          if (q().cpu) {
            ls.cpu = q().cpu.get();
            ls.card = r;
            c.verify_cpu.push_back(capture(c, r, ls, hb, &c.binding));
          }
        }
        for (uint32_t i = 0; mtp && i < kMaxDraft; ++i) {
          ListSpec ls;
          ls.kind = ListKind::Draft;
          ls.draft = i;
          ls.select = i == 0;   // steps 1.. reuse step 0's selection
          c.drafts.push_back(capture(c, r, ls,
                                   &q().mtp_bind, &c.binding));
        }
        ListSpec ls;
        ls.kind = ListKind::GdnFlush;
        c.flush.emplace(capture(c, r, ls, nullptr, &c.binding));
      }
    if (drafter_ && seq_ == 0)
      df_staging_ = std::make_unique<l0::Mem>(d1, l0::MemKind::Device,
                                              df_staging_bytes(d.hidden, uint32_t(drafter_->tap_layers().size()),
                                                               df_staging_rows(drafter_->window(), d.seqs,
                                                                               kTpPfChunks * model_.pf_rows)));
    if (drafter_ && seq_ == 0)
      df_staging0_ = std::make_unique<l0::Mem>(
          d0, l0::MemKind::Device,
          df_staging_bytes(d.hidden, uint32_t(drafter_->tap_layers().size()),
                           df_staging_rows(drafter_->window(), 1, kTpPfChunks * model_.pf_rows)));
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
      c.wide.emplace(capture(c, r, ls, &q().mtp_bind, &c.binding_w));
      if (q().cpu) {
        ls.cpu = q().cpu.get();
        ls.card = r;
        c.wide_cpu.emplace(capture(c, r, ls,
                                 &q().mtp_bind, &c.binding_w));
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
        c.eight.push_back(capture(c, r, ls, hb, &c.binding_w));
        if (q().cpu) {
          ls.cpu = q().cpu.get();
          ls.card = r;
          c.eight_cpu.push_back(capture(c, r, ls, hb, &c.binding_w));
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
  try {
    draft_end();
  } catch (...) {
  }
  for (const std::unique_ptr<Seq>& r : seqs_)   // never free buffers under a running list
    for (auto& c : r->cards)
      if (c && c->pending) c->fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull);
  for (const RowGroup* g : {&groups_[0], &groups_[1], &all_})
    for (auto& c : g->cards)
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

void Qwen4ExpTpEngine::keep_pages(uint32_t upto) {
  if (!pool_) return;
  const std::lock_guard running(run_mu_);   // not under another request's prefill
  draft_end();
  settle_rows();
  const std::lock_guard lock(pool_mu_);
  const uint32_t held = uint32_t(pool_->pages_of(q().index).size()), keep = kv_pages(upto);
  if (keep >= held) return;
  for (const KvPool::Zero& z : pool_->release(q().index, std::min(q().kv_end, held * kKvPage), keep))
    for (uint32_t c = 0; c < 2; ++c) pools_[c]->zero_rows(q().cards[c]->imm, z.page, z.rows);
  q().kv_end = std::min(q().kv_end, keep * kKvPage);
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

CapturedStep Qwen4ExpTpEngine::capture(Card& c, uint32_t r, ListSpec spec, const MtpBinding* head,
                                          const Q4TpBinding* binding) {
  std::unique_ptr<ProfileEvents> prof;
  if (c.trace_anchor && !spec.prof) {
    prof = std::make_unique<ProfileEvents>(c.ctx);
    spec.prof = prof.get();
  }
  CapturedStep step = build(c.ctx, model_, model_.parts[r], c.buffers, nullptr, nullptr, spec, head, binding);
  if (prof) c.trace_profs.insert_or_assign(step.list.handle(), Card::TraceList{std::move(prof), step.labels});
  return step;
}

CapturedStep Qwen4ExpTpEngine::build_card(uint32_t r, ProfileEvents* prof, const CpuExperts* cpu) {
  Card& c = *q().cards[r];
  ListSpec spec;
  spec.prof = prof;
  spec.cpu = cpu;
  spec.card = r;
  return capture(c, r, spec, nullptr, &c.binding);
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
  draft_end();
  settle_rows();   // a step over several requests reads and writes this one's buffers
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
  forget_head();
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
  draft_end();
  settle_rows();
  if (pf_lend_) pf_lend_(false);   // no step runs here: the table rows may change
  const Control& c0 = *q().cards[0]->ctl;
  // what can refuse the step, before its PLE reads start (a refused step leaves none in flight)
  if (size_t(c0.pos) + c0.n_active > max_len_)
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine: pos " + std::to_string(c0.pos) +
                             " exceeds max_len " + std::to_string(max_len_));
  need_pages(c0.pos + c0.n_active, "a step");   // its rows' K / V and keys
  if (q().ple) {   // the step's reads start here; the lists wait for them before the gather (Qwen4ExpEngine::submit's rule)
    q().ple_ready->host_reset();
    q().ple->begin(c0.pos, wide ? c0.wide_cur : c0.cur_token, c0.n_active);
  }
  const uint32_t ple_rows = c0.n_active;
  Card::TraceList* trace[] = {q().cards[0]->begin_trace(*l0p), q().cards[1]->begin_trace(*l1p)};
  std::exception_ptr ple_err;   // a failed PLE read: thrown once the step has drained
  try {
    execute_pair(l0p->list, l1p->list);
  } catch (...) {   // the other card's list may be on its device, waiting for the rows' event
    release_rows();
    q().broken = true;
    throw;
  }
  if (q().ple) {
    common::round_rows();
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
    c.emit_trace_prof(trace[r], ple_rows > 1 ? "q4_verify" : "q4_decode");
  }
  check_crossings("step");
  if (pf_decode_route_)
    for (uint32_t r = 0; r < 2; ++r)
      pf_decode_route_(r, q().cards[r]->imm, q().cards[r]->buffers, ple_rows, 0);
  if (ple_err) {   // the step ran over what the staging held
    q().broken = true;
    std::rethrow_exception(ple_err);
  }
  if (q().ple && ple_check_) {   // card 0's ids_out against the host's (card 1 computes the same from the same ids)
    std::vector<uint64_t> got(size_t(ple_rows) * Q4PleStage::kHeads);
    q().cards[0]->imm.copy(got.data(), q().cards[0]->buffers.ple_ids.ptr(), got.size() * 8);
    ++ple_checked_;
    if (std::memcmp(got.data(), q().ple->staged_ids(0), got.size() * 8) != 0) ++ple_mismatched_;
  }
  merge_heads();
}

void Qwen4ExpTpEngine::execute_pair(l0::CmdList& l0, l0::CmdList& l1) {
  Card& c1 = *q().cards[1];   // taken here: q() on the side thread is not the calling thread's bound request
  Card& c0 = *q().cards[0];
  // the lists, each after its card's deferred commit list in the same submission
  const bool commit = std::exchange(q().commit_pending, false);
  side_.start([&] { commit ? c1.run({c1.wide_commit->list.handle(), l1.handle()}) : c1.run({l1.handle()}); });
  // both joined before either error is thrown (the side's task reads this frame's references), each card that took its
  // list marked: reset() waits for it
  std::exception_ptr err;
  try {
    commit ? c0.run({c0.wide_commit->list.handle(), l0.handle()}) : c0.run({l0.handle()});
    c0.pending = true;
  } catch (...) {
    err = std::current_exception();
  }
  try {
    side_.join();
    c1.pending = true;
  } catch (...) {
    if (!err) err = std::current_exception();
  }
  if (err) std::rethrow_exception(err);
}

void Qwen4ExpTpEngine::release_rows() {
  if (!q().ple) return;
  try {
    q().ple->finish();   // no read of the refused step left in flight
  } catch (...) {   // the refusal is the error thrown
  }
  q().ple_ready->host_signal();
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
  common::round_verify();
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
size_t Qwen4ExpTpEngine::launches(uint32_t card) const { return q().cards.at(card)->step->kernel_count; }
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

std::vector<uint32_t> Qwen4ExpTpEngine::read_verify_routes() {
  const uint32_t M = q().last_verify_m;
  if (M == 0) throw std::runtime_error("read_verify_routes before the first verify");
  Card& c = *q().cards.at(0);
  const size_t row = size_t(M) * kRouteWords;
  std::vector<uint32_t> v(model_.desc.layers * row);
  for (uint32_t l = 0; l < model_.desc.layers; ++l)
    c.imm.copy(v.data() + l * row, static_cast<const uint8_t*>(c.buffers.routes.ptr()) + c.buffers.route_off(l), row * 4);
  return v;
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

void Qwen4ExpTpEngine::fail_crossing(uint32_t card) {
  const uint32_t timeout = tp::kTimeout;
  Card& c = *q().cards.at(card);
  c.imm.copy(static_cast<uint32_t*>(c.state.ptr()) + tp::kStatus, &timeout, sizeof timeout);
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

l0::CmdList& Qwen4ExpTpEngine::snap_rows(uint32_t card) {
  if (snap_rows_.empty())
    for (auto& c : q().cards) snap_rows_.push_back(l0::CmdList::immediate_copy(c->ctx));
  return snap_rows_[card];
}

void Qwen4ExpTpEngine::snap_beside_wait() {
  for (l0::CmdList& l : snap_copy_) l.host_synchronize();
  for (l0::CmdList& l : snap_rows_) l.host_synchronize();
  image_saving_ = false;
}

void Qwen4ExpTpEngine::snap_state_wait() {
  if (mtp()) return snap_beside_wait();   // the next call rewrites the head's last K/V row
  for (l0::CmdList& l : snap_copy_) l.host_synchronize();
}

bool Qwen4ExpTpEngine::snap_beside_done() {
  const auto done = [](l0::CmdList& l) { return l.host_synchronize(0); };
  return std::ranges::all_of(snap_copy_, done) && std::ranges::all_of(snap_rows_, done);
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
  draft_end();
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  if (q().verify_k != kNoVerify)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::save_state: a verify is pending its commit");
  auto* h = static_cast<uint8_t*>(host);
  const uint32_t eos = model_.desc.ple_eos;
  // a hook beside the prefill's next chunks, or a pass's point inside a run (snap_view): the image copied there
  if (pf_shadow_ || q().snap_view) {
    const uint8_t* sh = pf_shadow_ ? pf_shadow_ : q().snap_sh->as<uint8_t>();
    const uint32_t at = pf_shadow_ ? pos() : q().snap_at;
    const auto copy = [&](size_t bytes) {   // beside the next calls: half on each card's copy engine
      if (!snap_beside_) return void(std::memcpy(h, sh, bytes));
      const size_t half = bytes / 2 & ~size_t(63);
      if (half) snap_rows(0).copy(h, sh, half);
      snap_rows(1).copy(h + half, sh + half, bytes - half);
    };
    for (const SnapRun& r : state_runs(model_.desc, model::Q4Placement::one(model_.desc), at, mtp())) {
      if (r.pad || r.zero) {
        std::memset(h, 0, r.bytes);
        if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);
      } else {
        copy(r.bytes);
      }
      h += r.bytes;
      sh += r.bytes;
    }
    if (drafter_) copy(drafter_->ring_bytes());
    image_saving_ = image_saving_ || snap_beside_;
    return;
  }
  flush_gdn();
  // several hundred pieces, most of them a conv row's: appended on both cards' copy engines, one wait for all
  for (const SnapRun& r : state_runs(model_.desc, model::Q4Placement::one(model_.desc), pos(), mtp())) {
    if (r.pad || r.zero) {
      std::memset(h, 0, r.bytes);
      if (r.zero && r.tensor == SnapTensor::PleIds) std::memcpy(h, &eos, 4);   // q4_ple_gather reads EOS there
    } else {
      for (const Piece& p : pieces(r, false)) snap_copy(p.card).copy(h + p.at, p.dev, p.bytes);
    }
    h += r.bytes;
  }
  if (drafter_) {
    const auto df = df_use();
    flush_projection();
    drafter_->save_ring(snap_copy(0), h);
  }
  if (!snap_beside_) snap_beside_wait();
}

void Qwen4ExpTpEngine::snap_view(bool on) {
  if (on && q().snap_at == 0)
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::snap_view: the last pass took no snapshot inside a run");
  q().snap_view = on;
}

void Qwen4ExpTpEngine::load_state(const void* host, uint32_t p) {
  const std::lock_guard running(run_mu_);   // not beside another request's prompt (its hooks re-enter here)
  draft_end();
  if (q().broken) reset();   // a failed crossing: the restore below rewrites what the session reads
  forget_head();
  claim();
  q().rows_at = kNoRows;
  for (auto& c : q().cards) c->ctl->gdn_pend = 0;   // no committed rows over a loaded state
  q().commit_pending = false;   // the loaded state holds the rings
  q().verify_k = kNoVerify;
  q().last_verify_m = 0;
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, model::Q4Placement::one(model_.desc), p, mtp())) {
    if (!r.pad)
      for (const Piece& pc : pieces(r, true)) snap_copy(pc.card).copy(pc.dev, h + pc.at, pc.bytes);
    h += r.bytes;
  }
  q().df_pending = nullptr;   // the ring below replaces what it would have written
  if (drafter_) {
    const auto df = df_use();
    drop_rows_commits();
    drafter_->load_ring(snap_copy(0), h);
  }
  snap_beside_wait();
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
  const auto list = [&](uint32_t c) { return pf_kv_[c] ? pf_kv_[c] : snap_rows(c).handle(); };
  for (const SnapRun& r : kv_runs_of(begin, end)) {
    for (const Piece& p : pieces(r, false))
      ZE_CHECK(zeCommandListAppendMemoryCopy(list(p.card), h + p.at, p.dev, p.bytes, nullptr, 0, nullptr));
    h += r.bytes;
  }
  if (!pf_kv_[0] && !snap_beside_)
    for (l0::CmdList& l : snap_rows_) l.host_synchronize();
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
    const uint8_t* const from = static_cast<const uint8_t*>(src.buffers.logits.ptr()) + size_t(r0) * cv * 4;
    if (draft_shut()) gate_->read(c, half.data(), from, half.size() * 4);
    else q().cards[c]->imm.copy(half.data(), from, half.size() * 4);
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
  // read with the step (rows_top) by both cards, else here
  const auto here = [&](uint32_t g, uint32_t hi) {
    return row_group(g).cards[0]->step_top.has(hi) && row_group(g).cards[1]->step_top.has(hi);
  };
  for (auto& [g, p] : part)
    for (uint32_t c = 0; c < 2 && !here(g, p.hi); ++c) {
      Card& k = *row_group(g).cards[c];
      k.top->start(*k.top_list, static_cast<const uint8_t*>(k.buffers.logits.ptr()) + size_t(p.lo) * cv * 4,
                   p.hi - p.lo, k.buffers.attn_part.ptr());
    }
  for (auto& [g, p] : part) {
    p.ids.resize(size_t(p.hi - p.lo) * 2 * kTopLogits);
    p.logits.resize(p.ids.size());
    for (uint32_t c = 0; c < 2; ++c) {
      Card& k = *row_group(g).cards[c];
      uint32_t* const to = p.ids.data() + c * kTopLogits;
      float* const vals = p.logits.data() + c * kTopLogits;
      if (here(g, p.hi)) k.step_top.take(*k.top, p.lo, p.hi - p.lo, c * cv, to, vals, 2 * kTopLogits);
      else k.top->finish(*k.top_list, c * cv, to, vals, 2 * kTopLogits);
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

uint32_t Qwen4ExpTpEngine::rows_room() const {
  return pool_ ? uint32_t(std::min<uint64_t>(max_len_, (uint64_t(pages_held(q().index)) + pages_free()) * kKvPage)) : max_len_;
}

uint32_t Qwen4ExpTpEngine::max_verify_k() const {
  const uint32_t p = pos();
  const uint32_t room = rows_room();
  if (!spec_on() || p == 0 || p + 1 >= room) return 0;
  return std::min<uint32_t>(drafter_ ? max_draft() : kMaxDraft, room - p - 1);
}

const dflash::DFlashDraftOut& Qwen4ExpTpEngine::draft_tap(uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::draft_tap: no drafter (--spec dflash)");
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  if (k == 0 || k > max_verify_k())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::draft_tap: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "] at pos " +
                             std::to_string(pos()));
  draft_end();   // its lists read the drafter's host memory
  // the drafter's layers on card 0 (a deferred projection first, in the same submit) and its head on card 1, submitted
  // together: card 1's list waits on the device for card 0's final norm rows, takes its vocabulary half of the
  // candidates beside card 0's, then card 0's top 16
  Card& c0 = *q().cards[0];
  Card& c = *q().cards[1];
  const auto df = df_use();
  settle_rows();
  // a refused submit: the deferred projection is lost and card 0's list may be on its device (pending: reset() waits)
  const auto drafted = [&]() -> const dflash::DFlashDraftOut& {
    try {
      return drafter_->draft_with(
          [this, &c0](l0::CmdList& list) {
            std::vector<ze_command_list_handle_t> h{c0.ctl_in.handle()};
            if (l0::CmdList* pending = std::exchange(q().df_pending, nullptr)) h.push_back(pending->handle());
            for (ze_command_list_handle_t x : take_rows_projection()) h.push_back(x);   // and the row lists' commits
            h.push_back(list.handle());
            h.push_back(c0.ctl_out.handle());
            c0.queue.execute(uint32_t(h.size()), h.data(), &c0.fence);
            c0.pending = true;
          },
          [&c, &c0](l0::CmdList& list) {
            c.run({list.handle()});
            c.fence.wait();
            c0.fence.wait();
            c0.pending = false;
          },
          k, temperature, seed);
    } catch (...) {
      q().broken = true;
      throw;
    }
  };
  const dflash::DFlashDraftOut& o = drafted();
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
  const common::RoundCommit commit_part;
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
  const common::RoundCommit commit_part;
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

void Qwen4ExpTpEngine::empty_ring() {
  const auto df = df_use();
  flush_projection();
  drafter_->reset(q().cards[0]->imm);
}

std::vector<ze_command_list_handle_t> Qwen4ExpTpEngine::take_rows_projection() {
  const std::lock_guard running(run_mu_);
  std::vector<ze_command_list_handle_t> h;
  if (rows_commits_.empty()) return h;
  if (held_.on_cards()) draft_end();   // the projection's table is one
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
  settle_rows();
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
    Card::TraceList* trace[] = {q().cards[0]->begin_trace(q().cards[0]->drafts[i]),
                                q().cards[1]->begin_trace(q().cards[1]->drafts[i])};
    q().draft_ev->host_reset();
    try {
      execute_pair(q().cards[0]->drafts[i].list, q().cards[1]->drafts[i].list);
    } catch (...) {   // card 0's list may be on its device, waiting for card 1's
      q().draft_ev->host_signal();
      q().broken = true;
      throw;
    }
    for (uint32_t r : {1u, 0u}) {
      Card& c = *q().cards[r];
      if (!c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) {
        q().draft_ev->host_signal();   // release card 0's wait, then fail
        fail("card " + std::to_string(r) + "'s draft step " + std::to_string(i) + " did not finish within " +
             std::to_string(opt_.timeout_ms) + " ms");
      }
      c.pending = false;
      c.emit_trace_prof(trace[r], "q4_draft");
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
  return wide_ && p >= 1 && size_t(p) + kWideRows <= rows_room() ? kWideK : 0;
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
      // the drafter's own drafts: rows of one repeated id share their experts, and the MoE reads fewer than a round's
      if (drafter_ && M - 1 <= max_draft())
        draft_tap(M - 1, 0.0f, 0);
      else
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
  common::round_verify();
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
    // a verify_rows run's first row in the row taps, where verify_group leaves them
    const uint32_t r0 = q().rows_tap;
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
  const common::RoundCommit commit_part;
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
// where a request drafts from, for tables no request is in
TapDrafter::SlotAt no_slot(uint32_t) { return {}; }
}  // namespace

// group g's list on card r over the runs of `order` at `rows` rows each, `wide` (when in the set) at kDfRows (card 0's
// taps the drafter's layers of every row, the group's 16 rows of the row taps; kAllRows all 32 or 64); `prof` a timestamp
// event a launch
CapturedStep Qwen4ExpTpEngine::group_list(uint32_t g, uint32_t r, const std::vector<uint32_t>& order, uint32_t rows,
                                          uint32_t wide, uint32_t M, ProfileEvents* prof, CpuExperts* cpu) {
  std::vector<RowRun> runs;
  for (uint32_t sq : order) runs.push_back({&seqs_[sq]->cards[r]->buffers, nullptr, sq == wide ? kDfRows : rows});
  ListSpec ls;
  ls.kind = ListKind::Verify;
  ls.M = M;
  ls.runs = runs;
  ls.reach = rows_reach_;
  ls.prof = prof;
  if (r == 0) {
    const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
    ls.df_taps = static_cast<uint8_t*>(drafter_->rows_taps().ptr()) + (g == kAllRows ? 0 : g * kWideRows) * tap_row;
    ls.df_layers = &drafter_->tap_layers();
  }
  Card& c = *row_group(g).cards[r];
  ls.cpu = cpu;
  ls.card = r;
  return capture(c, r, ls, nullptr, &c.binding_w);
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
  const uint32_t g = spans(order) ? kAllRows : verify_of(runs[0].slot);
  for (const Run& r : runs)
    if (g != kAllRows && verify_of(r.slot) != g) throw std::invalid_argument("profile_rows: the runs of one group");
  std::sort(order.begin(), order.end());
  // the deepest K 0 or 1 over both groups: the narrow list verify_rows takes, on its own row card
  const uint32_t stride = g == kAllRows ? route().stride(ks) : kVerifyRows;
  const bool narrow = stride < kVerifyRows;
  const std::pair<uint32_t, std::vector<uint32_t>> nkey{stride, narrow ? narrow_key(order) : order};
  const uint32_t nwidth = narrow_width(uint32_t(nkey.second.size()), stride);
  RowGroup& gr = row_group(narrow && nwidth != kTpRows ? 0 : g);
  const std::vector<uint32_t> per = g == kAllRows ? std::vector<uint32_t>(ks.size(), kVerifyRows)
                                                  : verify_row_widths(ks, has8(g), has84(g));
  if (per.empty()) throw std::invalid_argument("profile_rows: drafts no list takes");
  uint32_t wide = ~0u;
  for (size_t i = 0; i < runs.size(); ++i)
    if (per[i] == kDfRows && runs.size() > 2) wide = runs[i].slot;
  if (wide != ~0u) throw std::invalid_argument("profile_rows: a set with one request at 8 rows is not profiled");
  const bool two8 = g != kAllRows && runs.size() == 2 && per[0] == kDfRows, two4 = g != kAllRows && two_short(ks);
  const uint32_t width = g == kAllRows ? all_width(order) : kWideRows;
  const std::vector<uint32_t> key = g != kAllRows ? order : all_key(order);
  if (g == kAllRows && !narrow && width < all_rows_ && key.back() >= kTpRows / kVerifyRows) subset_list(key);
  if (g != kAllRows && few_) few_list(two8 ? Few::Two8 : two4 ? Few::Two4 : Few::Four, key, ~0u);
  const uint32_t list_m = two4 ? kDfRows : width;
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  auto& host = two8 ? gr.cpu_lists8 : two4 ? gr.cpu_lists2 : gr.cpu_lists;
  const bool use_cpu = !narrow && cpu && list_m <= kTpRows && cpu->on(list_m) && host[0].contains(key);
  auto& selected = use_cpu ? host : (two8 ? gr.lists8 : two4 ? gr.lists2 : gr.lists);
  const auto list = [&](uint32_t r) -> CapturedStep& {
    return narrow ? gr.narrow[r].at(nkey) : selected[r].at(key);
  };
  const auto put = [&](uint32_t r, CapturedStep step) {
    if (narrow) {
      gr.narrow[r].erase(nkey);
      gr.narrow[r].emplace(nkey, std::move(step));
    } else {
      auto& lists = selected[r];
      lists.erase(key);
      lists.emplace(key, std::move(step));
    }
  };
  std::array<std::unique_ptr<ProfileEvents>, 2> prof;
  std::array<std::optional<CapturedStep>, 2> kept;
  for (const Run& u : runs)   // the replays stay within the profiled list's reach
    rows_reach_ = rows_reach(rows_reach_, seqs_[u.slot]->cards[0]->ctl->pos + kTpRows64 * replays, max_len_);
  for (uint32_t r = 0; r < 2; ++r) {
    prof[r] = std::make_unique<ProfileEvents>(gr.cards[r]->ctx);
    CapturedStep p = narrow ? group_list(nwidth == kTpRows ? kAllRows : 0, r, nkey.second, stride, ~0u, nwidth, prof[r].get())
                            : group_list(g, r, key, two8 ? kDfRows : kVerifyRows, ~0u, list_m, prof[r].get(), use_cpu ? cpu : nullptr);
    kept[r].emplace(std::move(list(r)));
    put(r, std::move(p));
  }
  std::vector<std::pair<std::string, double>> out;
  for (uint32_t r = 0; r < 2; ++r) {
    const CapturedStep& l = list(r);
    for (size_t k = 0; k < l.kernel_count; ++k) out.emplace_back("d" + std::to_string(r) + " " + l.labels[k], 0.0);
  }
  double wall = 0, span[2] = {};   // span: a card's first launch's start to its last one's end
  const uint32_t was = seq_;
  for (uint32_t i = 0; i < replays; ++i) {
    for (auto& p : prof)
      for (l0::Event& e : p->events) e.reset();
    if (drafter_) {   // as profile_wide: the drafter's own drafts
      std::vector<DraftRun> dr;
      for (const Run& u : runs)
        if (u.k > 0) dr.push_back({u.slot, u.k, 0.0f, 0});
      if (!dr.empty()) draft_tap_rows(dr);
    }
    for (const Run& u : runs) {
      seq_ = u.slot;
      for (uint32_t d = 0; !drafter_ && d < u.k; ++d) set_draft_input(d, pending());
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
      const size_t n = list(r).kernel_count;
      for (size_t k = 0; k < n; ++k, ++at) out[at].second += prof[r]->events[k].duration_us() / replays;
      span[r] += prof[r]->events[n - 1].elapsed_us(prof[r]->events[0]) / replays;
    }
  }
  seq_ = was;
  out.emplace_back("host wall ms", wall * 1000);
  for (uint32_t r = 0; r < 2; ++r) out.emplace_back("d" + std::to_string(r) + " span", span[r]);
  for (uint32_t r = 0; r < 2; ++r) put(r, std::move(*kept[r]));
  return out;
}

void Qwen4ExpTpEngine::set_rows_reach(uint32_t positions) {
  rows_least_ = rows_reach_ = positions;
  const auto again = [](auto& cards) {
    for (auto& lists : cards)
      for (auto& [key, step] : lists) step.reach = 0;
  };
  for (RowGroup* gr : {&groups_[0], &groups_[1], &all_})
    again(gr->lists), again(gr->lists8), again(gr->lists2), again(gr->lists84), again(gr->narrow),
        again(gr->cpu_lists), again(gr->cpu_lists8), again(gr->cpu_lists2), again(gr->cpu_lists84);
}

void Qwen4ExpTpEngine::subset_list(const std::vector<uint32_t>& key) {
  const auto at = std::ranges::find(subset_lists_, key);
  if (at != subset_lists_.end()) {
    subset_lists_.erase(at);
  } else {
    common::round_records("a new set, 32 rows", key, [&] {
      side_.both([&](uint32_t r) {
        all_.lists[r].emplace(key, group_list(kAllRows, r, key, kVerifyRows, ~0u, kTpRows, nullptr));
      });
    });
    if (subset_lists_.size() == kSubsetLists) {
      for (auto& lists : all_.lists) lists.erase(subset_lists_.front());
      subset_lists_.pop_front();
    }
  }
  subset_lists_.push_back(key);
}

void Qwen4ExpTpEngine::few_list(Few form, const std::vector<uint32_t>& order, uint32_t wide) {
  RowGroup& gr = groups_[0];
  const auto drop = [&](Few f, const std::vector<uint32_t>& o, uint32_t w) {
    for (uint32_t r = 0; r < 2; ++r) {
      if (f == Few::One8)
        gr.lists84[r].erase(std::pair{o, w});
      else
        (f == Few::Two8 ? gr.lists8 : f == Few::Two4 ? gr.lists2 : gr.lists)[r].erase(o);
    }
  };
  const auto at = std::ranges::find(few_lists_, std::tuple{form, order, wide});
  if (at != few_lists_.end()) {
    few_lists_.erase(at);
  } else {
    common::round_records(form == Few::Two4 ? "a new set, 8 rows" : "a new set, 16 rows", order, [&] {
      side_.both([&](uint32_t r) {   // the eager groups' forms (build_rows)
        switch (form) {
          case Few::Four:
            gr.lists[r].emplace(order, group_list(0, r, order, kVerifyRows, ~0u, kWideRows, nullptr));
            break;
          case Few::Two8:
            gr.lists8[r].emplace(order, group_list(0, r, order, kDfRows, ~0u, kWideRows, nullptr));
            break;
          case Few::Two4:   // 4 rows each, 8 shared
            gr.lists2[r].emplace(order, group_list(0, r, order, kVerifyRows, ~0u, kDfRows, nullptr));
            break;
          case Few::One8:
            gr.lists84[r].emplace(std::pair{order, wide}, group_list(0, r, order, kVerifyRows, wide, kWideRows, nullptr));
            break;
        }
      });
    });
    if (few_lists_.size() == kFewLists) {
      std::apply(drop, few_lists_.front());
      few_lists_.pop_front();
    }
  }
  few_lists_.emplace_back(form, order, wide);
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
  // past 8 requests (two cards' 16) only the 64-row list: every step of several requests is one list over every
  // request, the groups (the drafter's passes) keep no row cards of their own
  const bool deep = seqs * kVerifyRows > kTpRows;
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
  for (uint32_t g = 0; g < (deep ? 0u : group1_ ? 2u : 1u); ++g) {
    RowGroup& gr = groups_[g];
    cards(gr, kWideRows);
    const auto rows_list = [&](uint32_t r, const std::vector<uint32_t>& order, uint32_t rows, uint32_t wide = ~0u,
                               uint32_t M = kWideRows, CpuExperts* route = nullptr) {
      return group_list(g, r, order, rows, wide, M, nullptr, route);
    };
    for (uint32_t set = 1; set < (1u << seqs); ++set) {
      std::vector<uint32_t> order;
      for (uint32_t q = 0; q < seqs; ++q)
        if (set >> q & 1) order.push_back(q);
      if (order.size() < 2 || order.size() * kVerifyRows > kWideRows ||
          std::any_of(order.begin(), order.end(), [&](uint32_t q) { return group_of(q) != g; }))
        continue;
      side_.both([&](uint32_t r) {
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
      });
    }
  }
  // a step over both groups: one 32-row list a card, request q's rows at q x 4 whichever requests step (q4m and
  // Flash-Next, where the RUNS8 GDN step and the row card's MoE are built); up to 4 requests a group's 16-row list
  // stays, faster there. Past 8 requests the same list at 64 rows, and the 32-row list over requests 0..7 on its cards
  // (a step of up to 8 requests not all in 0..7 takes a 32-row list over its requests and the lowest others idle, built
  // at its first step: subset_list): on the 64-row list a step of few requests would run every kernel over its 64 rows.
  const uint32_t all = deep ? kTpRows64 : kTpRows;
  if (group1_ && std::ifstream(kernels::path(kernels::qwen4exp::tp_gdn_defer_runs_variant(kVerifyRows, seqs, sh))).good() &&
      std::ifstream(kernels::path(kernels::qwen4exp::tp_rows_moe_variant(all, false, sh))).good()) {
    cards(all_, all);
    all_rows_ = all;
    side_.both([&](uint32_t r) {
      all_.lists[r].emplace(every_slot(), group_list(kAllRows, r, every_slot(), kVerifyRows, ~0u, all, nullptr));
      if (!deep && cpu32)
        all_.cpu_lists[r].emplace(every_slot(), group_list(kAllRows, r, every_slot(), kVerifyRows, ~0u, all, nullptr, cpu));
    });
    const uint32_t low = kTpRows / kVerifyRows;
    low32_ = deep &&
             std::ifstream(kernels::path(kernels::qwen4exp::tp_gdn_defer_runs_variant(kVerifyRows, low, sh))).good() &&
             std::ifstream(kernels::path(kernels::qwen4exp::tp_rows_moe_variant(kTpRows, false, sh))).good();
    if (low32_)
      side_.both([&](uint32_t r) {
        all_.lists[r].emplace(low_slots(), group_list(kAllRows, r, low_slots(), kVerifyRows, ~0u, kTpRows, nullptr));
      });
    // and a 16-row row card for the steps of 2..4 requests, its lists as a group's on the 8-request server (few_list),
    // faster for them than the 64- and 32-row lists.
    // Each form over requests 0.. is built here, so a binary the lists bind that is not built refuses at load.
    if (deep) {
      cards(groups_[0], kWideRows);
      few_ = true;
      for (uint32_t n = 2; n <= kWideRows / kVerifyRows; ++n) {
        std::vector<uint32_t> o(n);
        std::iota(o.begin(), o.end(), 0u);
        few_list(Few::Four, o, ~0u);
      }
      if (eight_) {
        few_list(Few::Two8, {0, 1}, ~0u);
        few_list(Few::Two4, {0, 1}, ~0u);
        few_list(Few::One8, {0, 1, 2}, 0);
      }
    }
    // the narrow lists (narrow_): a request at K 0 costs its 4 rows in every dense linear, the MoE and the head of the
    // 32- and 64-row lists. Where the
    // per-request launches' RUNS builds at their rows are built; the GDN step's runs of 1 or 2 rows its 4-row build.
    std::vector<std::pair<uint32_t, std::vector<uint32_t>>> narrow;   // (rows a request, key)
    for (uint32_t stride : {1u, 2u}) {
      narrow.emplace_back(stride, every_slot());
      if (deep) narrow.emplace_back(stride, low_slots());
    }
    const auto built = [&](const std::pair<uint32_t, std::vector<uint32_t>>& n) {
      const uint32_t M = narrow_width(uint32_t(n.second.size()), n.first);
      return std::ifstream(kernels::path(kernels::kv_paged(kernels::qwen4exp::runs_variant(
                 kernels::qwen4exp::tp_attn_prep_variant(M, sh), uint32_t(n.second.size())))))
          .good();
    };
    narrow_ = std::ranges::all_of(narrow, built);
    for (const auto& [stride, key] : narrow) {
      if (!narrow_) break;
      const uint32_t M = narrow_width(uint32_t(key.size()), stride), g = M == kTpRows ? kAllRows : 0;
      side_.both([&](uint32_t r) {
        row_group(g).narrow[r].emplace(std::pair{stride, key}, group_list(g, r, key, stride, ~0u, M, nullptr));
      });
    }
  }
  if (deep && !all_rows_) group1_ = 0;   // no list over several requests: each request its own verify
}

void Qwen4ExpTpEngine::verify_rows(const std::vector<Run>& runs) {
  common::round_verify();
  rows_top_read_ = false;
  if (held_.on_cards()) draft_end();
  const std::string who = "runtime::qwen4exp::Qwen4ExpTpEngine::verify_rows: ";
  const uint32_t most = std::max((group1_ ? 2 : 1) * kWideRows, all_rows_) / kVerifyRows;
  if (runs.empty() || runs.size() > most)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." + std::to_string(most));
  std::vector<uint32_t> slots;
  for (const Run& r : runs) slots.push_back(r.slot);
  if (spans(slots)) {   // over both groups (past 8 requests any two or more): the 32- or 64-row list, 4 rows each
    std::vector<uint32_t> ks;
    for (const Run& r : runs) {
      if (r.k > kMaxDraft) throw std::invalid_argument(who + "k " + std::to_string(r.k));
      ks.push_back(r.k);
    }
    // the deepest K 0 or 1: the narrow list at 1 or 2 rows a request (the one rows_price priced)
    if (const uint32_t stride = route().stride(ks); stride < kVerifyRows)
      verify_group(narrow_width(uint32_t(narrow_key(slots).size()), stride) == kTpRows ? kAllRows : 0, runs, stride);
    else
      verify_group(kAllRows, runs);
    rows_runs_ = runs;
    return;
  }
  std::array<std::vector<Run>, 2> part;
  for (const Run& r : runs) part[verify_of(r.slot)].push_back(r);
  for (uint32_t g = 0; g < 2; ++g)   // each group's K by its count of requests (a group's lone run its own verify)
    for (const Run& r : part[g])
      if (r.k > rows_max_k(uint32_t(part[g].size()), g)) throw std::invalid_argument(who + "k " + std::to_string(r.k));
  if (!part[0].empty() && !part[1].empty()) draft_end();   // two lists, one after the other: no draft behind them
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

void Qwen4ExpTpEngine::restart_rows(RowGroup& gr) {
  gr.restart = true;
  if (!gr.cards[0]->pending && !gr.cards[1]->pending) settle_rows();
}

void Qwen4ExpTpEngine::settle_rows() {
  for (RowGroup* gr : {&groups_[0], &groups_[1], &all_}) {
    if (!gr->restart) continue;
    for (uint32_t r = 0; r < 2; ++r) {
      Card& c = *gr->cards[r];
      if (c.pending && !c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
        throw std::runtime_error("tensor parallel: card " + std::to_string(r) + "'s failed step over several requests is still "
                                 "running after " + std::to_string(opt_.timeout_ms) + " ms");
      c.pending = false;
    }
    for (auto& c : gr->cards) c->zero_own();
    gr->restart = false;
  }
}

void Qwen4ExpTpEngine::verify_group(uint32_t g, const std::vector<Run>& runs, uint32_t stride) {
  common::round_verify();
  RowGroup& gr = row_group(g);
  const bool all32 = g == kAllRows;   // the 32- or 64-row list (or the 32-row narrow one): its ids in deep_cur
  const bool narrow = stride != 0;
  // a list over a key of requests, every request at `stride` rows at its place x stride, the others idle: the 32- or
  // 64-row list (4 rows each) or a narrow one
  if (all32 && !narrow) stride = kVerifyRows;
  const bool spread = stride != 0;
  std::vector<uint32_t> stepping;
  for (const Run& r : runs) stepping.push_back(r.slot);
  const uint32_t width = narrow ? narrow_width(uint32_t(narrow_key(stepping).size()), stride)
                         : all32 ? all_width(stepping)
                                 : kWideRows;
  const std::string who = "runtime::qwen4exp::Qwen4ExpTpEngine::verify_rows: ";
  if (runs.empty() || runs.size() * (narrow ? stride : kVerifyRows) > width)
    throw std::invalid_argument(who + std::to_string(runs.size()) + " requests, 1.." +
                                std::to_string(width / (narrow ? stride : kVerifyRows)));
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
  // else 4 (the 32-row list: 4 each; a narrow list its 1 or 2)
  std::vector<uint32_t> ks;
  for (const Run& r : runs) ks.push_back(r.k);
  const std::vector<uint32_t> per = spread ? std::vector<uint32_t>(ks.size(), stride)
                                           : verify_row_widths(ks, has8(g), has84(g));
  bool one = !gr.cards[0] || runs.size() == 1;   // a group's lone run at any K: its own verify
  if (per.empty() && !one) throw std::invalid_argument(who + "drafts no list of " + std::to_string(runs.size()) + " takes");
  for (size_t i = 0; i < runs.size() && !one; ++i) {
    use(runs[i].slot);
    // (the scheduler took the pages of its k + 1 rows: with none free for the rows its run is padded to, every request
    // on its own list, whose rows are not padded)
    if (size_t(pos()) + per[i] > max_len_ || !take_pages(pos() + per[i])) one = true;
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
  const std::vector<uint32_t> key = narrow ? narrow_key(order) : !all32 ? order : all_key(order);
  // not the list over 0..7
  const bool own = all32 && !narrow && width < all_rows_ && key.back() >= kTpRows / kVerifyRows;
  const auto row_of = [&](uint32_t sq) {   // a request's first row in a spread list: its place in the key x stride
    return uint32_t(std::ranges::lower_bound(key, sq) - key.begin()) * stride;
  };
  std::vector<uint32_t> row0(runs.size(), 0);   // each run's first row in the list
  uint32_t wide = ~0u, all = 0;                 // the run at kDfRows among more than two (its list's key), the rows
  for (size_t i = 0; i < runs.size(); ++i) {
    if (spread) {
      row0[i] = row_of(runs[i].slot);
      all = std::max(all, row0[i] + stride);
      continue;
    }
    for (size_t j = 0; j < runs.size(); ++j)
      if (at[j] < at[i]) row0[i] += per[j];
    all += per[i];
    if (per[i] == kDfRows && runs.size() > 2) wide = runs[i].slot;
  }
  std::vector<uint32_t> idle;   // a spread list's requests that do not step: no rows (n_active 0), nothing replayed
  if (spread)
    for (uint32_t sq : key)
      if (!std::ranges::binary_search(order, sq)) idle.push_back(sq);
  const std::lock_guard running(run_mu_);   // another request's lists are not on the cards
  settle_rows();
  if (own) subset_list(key);
  const bool two8 = !spread && runs.size() == 2 && per[0] == kDfRows, two4 = !spread && two_short(ks);
  if (!spread && few_)
    few_list(wide != ~0u ? Few::One8 : two8 ? Few::Two8 : two4 ? Few::Two4 : Few::Four, order, wide);
  // each run's rows past its drafts, the idle requests' rows below the last run's: the MoE plans none of their pairs
  // (Control::cut_rows, cut_rows_hi rows 32..63)
  const uint32_t list_m = two4 ? kDfRows : width;
  uint64_t cut = 0;
  for (uint32_t row = all; row < list_m; ++row) cut |= uint64_t(1) << row;
  for (size_t i = 0; i < runs.size(); ++i)
    for (uint32_t r = runs[i].k + 1; r < per[i]; ++r) cut |= uint64_t(1) << (row0[i] + r);
  for (uint32_t sq : idle)
    if (row_of(sq) < all) cut |= ((uint64_t(1) << stride) - 1) << row_of(sq);
  for (auto& rc : gr.cards) {
    rc->ctl->n_active = all;
    rc->ctl->cut_rows = uint32_t(cut);
    rc->ctl->cut_rows_hi = uint32_t(cut >> 32);
    if (all32) std::fill(std::begin(rc->ctl->deep_cur), std::begin(rc->ctl->deep_cur) + width, 0u);
    if (spread && !all32) {   // a narrow list on the 16-row row card: its idle rows' ids in range
      std::fill(std::begin(rc->ctl->wide_cur), std::begin(rc->ctl->wide_cur) + width, 0u);
      std::fill(std::begin(rc->ctl->cur_token), std::begin(rc->ctl->cur_token) + std::min(width, kDfRows), 0u);
    }
  }
  uint32_t end = 0;   // the deepest row's position + 1
  std::vector<uint32_t> commits;   // the requests whose deferred commit list runs ahead of the row list
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    flush_projection();   // the verify rewrites the taps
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
    end = std::max(end, p + n);
  }
  if (pf_lend_) pf_lend_(false);   // no step runs here: the table rows may change
  CpuExperts* const cpu = seqs_[0]->cpu.get();
  auto& host = two8 ? gr.cpu_lists8 : two4 ? gr.cpu_lists2 : gr.cpu_lists;
  const bool use_cpu = !narrow && cpu && list_m <= kTpRows && cpu->on(list_m) &&
                       (wide != ~0u ? gr.cpu_lists84[0].contains({order, wide}) : host[0].contains(key));
  auto& selected = use_cpu ? host : (two8 ? gr.lists8 : two4 ? gr.lists2 : gr.lists);
  std::array<CapturedStep*, 2> list;
  for (uint32_t r = 0; r < 2; ++r)
    list[r] = narrow ? &gr.narrow[r].at({stride, key})
              : wide != ~0u ? &(use_cpu ? gr.cpu_lists84 : gr.lists84)[r].at({order, wide})
                            : &selected[r].at(key);
  // (both cards' lists are recorded together and run together: one reach)
  const uint32_t reach = list_reach(*list[0], rows_least_, end, max_len_);
  if (reach) {
    rows_reach_ = reach;
    common::round_records("another reach", key, [&] {
      side_.both([&](uint32_t r) {
        list[r]->replace(group_list(g, r, key, narrow ? stride : two8 ? kDfRows : kVerifyRows, wide,
                                    list_m, nullptr, use_cpu ? cpu : nullptr));
      });
    });
  }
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
  // --n-gram-location ssd: each request's rows staged; the lists' gathers wait on each request's event
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    if (std::exchange(q().commit_pending, false)) commits.push_back(runs[i].slot);
    if (!q().ple) continue;
    q().ple_ready->host_reset();
    q().ple->begin(pos(), q().cards[0]->ctl->cur_token, per[i]);
  }
  std::array<l0::CmdList*, 2> top{};   // rows_top: the candidates' lists behind the step's
  uint32_t last = 0;
  for (size_t i = 0; i < runs.size(); ++i) last = std::max(last, row0[i] + runs[i].k + 1);
  for (uint32_t r = 0; r < 2; ++r) {
    Card& rc = *gr.cards[r];
    rc.step_top.drop();
    if (rows_top_ && rc.top)
      top[r] = rc.step_top.list(rc.ctx, *rc.top, rc.buffers.logits.ptr(), rc.buffers.logits.size(), last,
                                rc.buffers.attn_part.ptr(), rc.buffers.attn_part.size());
  }
  rows_top_read_ = top[0] && top[1];
  // each card: the row card's Control and every run's in, the list, theirs out
  const auto run = [&](uint32_t r) {
    Card& rc = *gr.cards[r];
    std::vector<ze_command_list_handle_t> h{rc.ctl_in.handle()};
    for (uint32_t sq : key) h.push_back(seqs_[sq]->cards[r]->ctl_in.handle());
    for (uint32_t sq : commits) h.push_back(seqs_[sq]->cards[r]->wide_commit->list.handle());
    h.push_back(list[r]->list.handle());
    h.push_back(rc.ctl_out.handle());
    for (uint32_t sq : key) h.push_back(seqs_[sq]->cards[r]->ctl_out.handle());
    if (top[r]) h.push_back(top[r]->handle());
    rc.queue.execute(uint32_t(h.size()), h.data(), &rc.fence);
  };
  std::exception_ptr err;
  Card::TraceList* trace[] = {gr.cards[0]->begin_trace(*list[0]), gr.cards[1]->begin_trace(*list[1])};
  struct ResetOnError {
    CpuExperts* cpu;
    ~ResetOnError() { if (cpu) cpu->reset(); }
  } guard{use_cpu ? cpu : nullptr};
  if (use_cpu) cpu->before_step(list_m, uint32_t(cut));
  std::array<bool, 2> on{};   // the cards that took their lists
  side_.start([&] { run(1); });
  try {
    run(0);
    on[0] = gr.cards[0]->pending = true;
  } catch (...) {
    err = std::current_exception();
  }
  try {
    side_.join();
    on[1] = gr.cards[1]->pending = true;
  } catch (...) {
    if (!err) err = std::current_exception();
  }
  if (err) {   // the other card's list may be on its device, waiting for the rows' events, then for the refused card
    for (const Run& x : runs) {
      use(x.slot);
      release_rows();
      q().broken = true;
    }
    for (uint32_t r = 0; r < 2; ++r)
      if (on[r] && gr.cards[r]->fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) gr.cards[r]->pending = false;
    restore();
    restart_rows(gr);
    std::rethrow_exception(err);
  }
  std::exception_ptr ple_err;
  common::round_rows();
  const auto until = Q4PleStage::Clock::now() + Q4PleStage::kLimit;   // of the step, not of each request
  for (const Run& x : runs) {
    use(x.slot);
    if (!q().ple) continue;
    try {
      q().ple->finish(until);
    } catch (...) {
      if (!ple_err) ple_err = std::current_exception();
    }
    q().ple_ready->host_signal();
  }
  // each run's rows in the drafter's row taps: a group's from row kWideRows g; the 32- and 64-row lists' at its slot x 4,
  // past 8 requests a request past slot 7 in the second 32 rows - moved there (`moves`) behind the list
  const uint32_t half = kTpRows / kVerifyRows;
  std::vector<uint32_t> rows_tap(runs.size());
  for (size_t i = 0; i < runs.size(); ++i) {
    const uint32_t s = runs[i].slot;
    rows_tap[i] = all32 && !narrow  ? s * kVerifyRows
                  : few_ || narrow ? s / half * kTpRows + row0[i]
                                   : g * kWideRows + row0[i];
  }
  std::vector<TapMove> moves;
  if (all32 && !narrow) {
    // a list over eight requests puts a request's rows in the taps at its place in the key. A place is never past its
    // slot, so the highest slot goes first and no move lands on rows a later one reads.
    for (auto sq = order.rbegin(); sq != order.rend(); ++sq)
      if (const uint32_t from = row_of(*sq); from != *sq * kVerifyRows) moves.push_back({*sq * kVerifyRows, from, kVerifyRows});
  } else if (few_ && !spread) {
    // the 16-row row card's taps (rows 0..15): a request past slot 7 has its rows moved into the half the drafter's rows
    // projection reads its session's rows from
    for (size_t i = 0; i < runs.size(); ++i)
      if (rows_tap[i] != row0[i]) moves.push_back({rows_tap[i], row0[i], per[i]});
  }
  // a narrow list over sixteen requests: the rows of requests 8.. (its key's tail, rows 8 x stride on) moved up by 32 in
  // one copy, into that half
  if (const uint32_t hi = narrow && key.size() > half ? half * stride : all; hi < all)
    moves.push_back({kTpRows + hi, hi, all - hi});
  if (held_.at == HeldDraft::At::Asked) {
    held_.most.clear();
    for (size_t i = 0; i < runs.size(); ++i)
      held_.most.push_back({runs[i].slot, rows_tap[i], runs[i].k + 1, seqs_[runs[i].slot]->verify_pos});
    try {
      submit_behind(gr, moves);
    } catch (...) {   // thrown once the verify has ended, as a failed n-gram read
      if (!ple_err) ple_err = std::current_exception();
    }
  }
  const bool behind = draft_shut();   // the taps' moves went with it
  std::string bad;
  for (uint32_t r = 0; r < 2; ++r) {
    gr.cards[r]->pending = !gr.cards[r]->fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull);
    if (gr.cards[r]->pending)
      bad = "card " + std::to_string(r) + "'s verify over several requests did not finish within " +
            std::to_string(opt_.timeout_ms) + " ms";
  }
  if (bad.empty()) {
    guard.cpu = nullptr;
    for (uint32_t r = 0; r < 2; ++r) {
      gr.cards[r]->emit_trace_prof(trace[r], "q4_verify_rows");
      if (pf_decode_route_) pf_decode_route_(r, gr.cards[r]->imm, gr.cards[r]->buffers, all, cut);
    }
  }
  for (uint32_t r = 0; r < 2 && bad.empty(); ++r) bad = crossing_error(*gr.cards[r], r, "verify over several requests");
  restore();
  if (!bad.empty()) {
    for (const Run& x : runs) {
      use(x.slot);
      q().broken = true;
    }
    try {
      if (behind) draft_drop();   // the cards are free for the lines below
    } catch (const std::exception&) {   // a card is still busy: the verify's error is the one thrown
    }
    restart_rows(gr);
    throw std::runtime_error("tensor parallel: " + bad + ". Their states are not valid; reset() each before its next step");
  }
  if (!behind && !moves.empty()) move_taps(gr.cards[0]->imm, moves);
  for (size_t i = 0; i < runs.size(); ++i) {
    use(runs[i].slot);
    merge_heads();   // its rows' two halves, as its own verify's
    q().verify_k = runs[i].k;
    q().last_verify_m = per[i];
    q().rings = per[i] == kDfRows;   // an 8-row run wrote no ring slot: its commit runs the commit list
    q().rows_at = row0[i];
    q().rows_g = g;
    q().rows_tap = rows_tap[i];
    for (auto& o : q().cards) o->ctl->gdn_pend &= ~0xFFu;   // the list replayed the committed rows
    const uint32_t* v = verify_ids();
    rows_ids_.insert(rows_ids_.end(), v, v + runs[i].k + 1);
  }
  if (ple_err) {   // the list ran over what the stagings held, and no request's rows are committed
    for (const Run& x : runs) {
      use(x.slot);
      q().broken = true;
    }
    std::rethrow_exception(ple_err);
  }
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
  draft_end();
  settle_rows();
  for (const DraftRun& r : runs) {
    if (r.slot >= seqs_.size()) throw std::out_of_range(who + "no request " + std::to_string(r.slot));
    use(r.slot);
    if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
    if (r.k == 0 || r.k > max_verify_k())
      throw std::runtime_error(who + "k " + std::to_string(r.k) + " of request " + std::to_string(r.slot) +
                               " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) + "]");
    flush_projection(false);   // its committed rows into its ring first (the row lists' commits ride the first pass)
  }
  const auto at = [&](uint32_t slot) {
    use(slot);
    return TapDrafter::SlotAt{pos(), max_len_, pending()};
  };
  std::vector<ze_command_list_handle_t> rows_projection;   // card 0's, before the first pass's layers (none without runs)
  if (!runs.empty()) rows_projection = take_rows_projection();
  // `n` passes' lists in one submission a card: card 1's wait on the device for card 0's, so the second pass's layers run
  // beside the first one's head. The head's list writes each request's drafts into its Control, so card 1's go in before
  // it and out after; the layers' reads the row table alone
  using Pass = std::vector<TapDrafter::DraftRun>;
  const auto submit_passes = [&](const Pass* pass, size_t n) {
    std::array<std::vector<ze_command_list_handle_t>, 2> h;
    for (size_t i = 0; i < n; ++i) {
      const TapDrafter::SplitRows l = drafter_->split_rows(pass[i], at);
      for (ze_command_list_handle_t x : std::exchange(rows_projection, {})) h[0].push_back(x);
      h[0].push_back(l.layers->handle());
      for (const TapDrafter::DraftRun& x : pass[i]) h[1].push_back(seqs_[x.slot]->cards[1]->ctl_in.handle());
      h[1].push_back(l.head->handle());
      for (const TapDrafter::DraftRun& x : pass[i]) h[1].push_back(seqs_[x.slot]->cards[1]->ctl_out.handle());
    }
    RowGroup& gr = groups_[0].cards[0] ? groups_[0] : all_;   // the row cards' queues (past 8: the 64-row ones)
    Card &c0 = *gr.cards[0], &c1 = *gr.cards[1];
    c0.queue.execute(uint32_t(h[0].size()), h[0].data(), &c0.fence);
    try {
      c1.queue.execute(uint32_t(h[1].size()), h[1].data(), &c1.fence);
    } catch (...) {
      c0.fence.wait();   // card 0's lists wait for nothing of card 1's
      throw;
    }
    c1.fence.wait();
    c0.fence.wait();
    for (size_t i = 0; i < n; ++i) drafter_->split_rows_done(pass[i]);
  };
  const std::vector<Pass> passes = draft_passes(runs);
  for (size_t i = 0; i < passes.size();) {   // two groups' passes together, a group's own one after the other
    const size_t n = passes_together(passes, i) ? 2 : 1;
    try {
      submit_passes(&passes[i], n);
    } catch (...) {   // the deferred projections and commits it took are lost
      for (const DraftRun& r : runs) {
        use(r.slot);
        q().broken = true;
      }
      throw;
    }
    i += n;
  }
  for (const DraftRun& r : runs) {   // card 0's verify reads its own Control
    use(r.slot);
    for (uint32_t d = 1; d <= r.k; ++d) q().cards[0]->ctl->cur_token[d] = q().cards[1]->ctl->cur_token[d];
  }
  const auto together = reads_together();
  for (const DraftRun& r : runs) {
    use(r.slot);
    if (q().ple)
      q().ple->ahead(pos(), q().cards[0]->ctl->cur_token, 1, r.k);
  }
}

std::vector<std::vector<TapDrafter::DraftRun>> Qwen4ExpTpEngine::draft_passes(const std::vector<DraftRun>& runs) const {
  // the drafter's passes (runtime/draft_pass.h) of the runs in the order of their session groups
  std::vector<DraftRun> ord(runs);
  std::stable_sort(ord.begin(), ord.end(), [&](const DraftRun& a, const DraftRun& b) {
    return group_of(a.slot) < group_of(b.slot);
  });
  std::vector<TapDrafter::DraftRun> all;
  for (const DraftRun& r : ord) all.push_back({r.slot, r.k, r.temperature, r.seed});
  return drafter_->draft_passes_of(all);
}

void Qwen4ExpTpEngine::move_taps(l0::CmdList& list, const std::vector<TapMove>& moves) {
  const size_t tap_row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  uint8_t* taps = static_cast<uint8_t*>(drafter_->rows_taps().ptr());
  for (const TapMove& m : moves) list.copy(taps + size_t(m.to) * tap_row, taps + size_t(m.from) * tap_row, m.n * tap_row);
}

// --- the next round's draft behind the running verify (runtime/held_draft.h) ----------------------------------------
bool Qwen4ExpTpEngine::draft_behind(const std::vector<DraftRun>& runs) {
  const std::lock_guard running(run_mu_);
  draft_end();
  if (!drafter_ || !rows_built() || runs.empty()) return false;
  std::vector<std::vector<TapDrafter::DraftRun>> passes = draft_passes(runs);
  if (passes.size() > 2 || (passes.size() == 2 && !passes_together(passes, 0))) return false;
  held_ = {.at = HeldDraft::At::Asked, .passes = std::move(passes)};
  return true;
}

void Qwen4ExpTpEngine::submit_behind(RowGroup& gr, const std::vector<TapMove>& moves) {
  held_.at = HeldDraft::At::None;
  for (const TapDrafter::RowsCommit& c : held_.most)
    if (c.row0 + c.n > drafter_->rows_projection_rows()) return;
  std::array<std::vector<ze_command_list_handle_t>, 2> h;
  Card &c0 = *gr.cards[0], &c1 = *gr.cards[1];
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&c0.ctx, &c1.ctx});
  if (!moves.empty()) {   // the taps in place need nothing of the host
    held_moves_.emplace(l0::CmdList::regular(c0.ctx));
    move_taps(*held_moves_, moves);
    held_moves_->close();
    h[0].push_back(held_moves_->handle());
  }
  for (uint32_t r = 0; r < 2; ++r) h[r].push_back(gate_->list(r));
  for (l0::CmdList* l : drafter_->rows_projection_lists(held_.most)) h[0].push_back(l->handle());
  for (const std::vector<TapDrafter::DraftRun>& pass : held_.passes) {
    const TapDrafter::SplitRows l = drafter_->rows_lists(pass);
    if (!l.layers) return;
    h[0].push_back(l.layers->handle());
    for (const TapDrafter::DraftRun& x : pass) h[1].push_back(seqs_[x.slot]->cards[1]->held_in.handle());
    h[1].push_back(l.head->handle());
    for (const TapDrafter::DraftRun& x : pass) h[1].push_back(seqs_[x.slot]->cards[1]->held_out.handle());
  }
  for (auto& c : gr.cards)
    if (!c->held_fence) c->held_fence.emplace(c->queue);
  gate_->shut();
  held_on_ = &gr;
  c0.queue.execute(uint32_t(h[0].size()), h[0].data(), &*c0.held_fence);
  try {
    c1.queue.execute(uint32_t(h[1].size()), h[1].data(), &*c1.held_fence);
  } catch (...) {   // card 0's half alone: released with nothing in it
    for (const std::vector<TapDrafter::DraftRun>& pass : held_.passes) drafter_->rows_fill(pass, no_slot, true);
    drafter_->rows_projection_fill(held_.most, {});
    gate_->open();
    c0.held_fence->wait();
    throw;
  }
  held_.at = HeldDraft::At::Shut;
}

void Qwen4ExpTpEngine::release_draft(bool empty) {
  if (!draft_shut()) throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine: no draft waits behind the verify");
  const std::lock_guard running(run_mu_);
  const Rebind was(bound_serial_, bound_seq_);
  const auto at = [&](uint32_t slot) {
    bound_serial_ = serial_;
    bound_seq_ = slot;
    return TapDrafter::SlotAt{pos(), max_len_, pending()};
  };
  const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
    drafter_->rows_projection_fill(held_.most, none ? std::vector<TapDrafter::RowsCommit>{} : rows_commits_);
    for (const std::vector<TapDrafter::DraftRun>& pass : held_.passes) drafter_->rows_fill(pass, at, none);
  });
  if (err) {
    draft_end();
    std::rethrow_exception(err);
  }
  if (!empty) rows_commits_.clear();
}

void Qwen4ExpTpEngine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  const std::lock_guard running(run_mu_);
  if (draft_shut()) release_draft(true);
  if (held_.at == HeldDraft::At::Asked) {
    held_.at = HeldDraft::At::None;
    return;
  }
  for (uint32_t r : {1u, 0u})
    if (!held_on_->cards[r]->held_fence->wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) {
      for (const std::vector<TapDrafter::DraftRun>& pass : held_.passes)
        for (const TapDrafter::DraftRun& x : pass) seqs_[x.slot]->broken = true;
      throw std::runtime_error("tensor parallel: card " + std::to_string(r) + "'s draft behind a verify did not finish within " +
                               std::to_string(opt_.timeout_ms) + " ms");
    }
  held_.at = HeldDraft::At::None;
  if (held_.empty) return;
  const auto together = reads_together();
  for (const std::vector<TapDrafter::DraftRun>& pass : held_.passes) {
    drafter_->split_rows_done(pass);
    for (const TapDrafter::DraftRun& x : pass) {   // card 0's verify reads its own Control
      Seq& s = *seqs_[x.slot];
      Control &a = *s.cards[0]->ctl, &b = *s.cards[1]->ctl;
      for (uint32_t d = 1; d <= x.k; ++d) a.cur_token[d] = b.cur_token[d];
      if (s.ple) s.ple->ahead(a.pos, a.cur_token, 1, x.k);
    }
  }
}

void Qwen4ExpTpEngine::recommit(uint32_t j, uint32_t next_token) {
  draft_end();
  Seq& s = q();
  const uint32_t kept = s.cards[0]->ctl->pos - s.verify_pos;   // the rows the commit kept
  if (s.verify_k != kNoVerify || s.rows_at == kNoRows || j >= kept || (s.rings && !s.commit_pending))
    throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::recommit: no commit of a row step to shorten to " +
                           std::to_string(j + 1) + " rows");
  for (auto& c : s.cards) {
    c->ctl->gdn_pend = (j + 1) | (c->ctl->gdn_pend & 0x100u);
    c->ctl->pos = s.verify_pos + j + 1;
    c->ctl->n_active = 1;
    c->ctl->cur_token[0] = next_token;
    if (s.rings) c->commit_ctl->as<Control>()->n_active = j + 1;
  }
  if (s.ple) s.ple->ahead(s.verify_pos + j + 1, &next_token, 0);
}

}  // namespace runtime::qwen4exp
