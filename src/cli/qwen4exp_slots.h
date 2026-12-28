#pragma once
// cli::SlotsEngineT over Qwen4-35B-A3B's and Qwen3.8-Flash-Next's engines: what a step of several requests calls on one
// card's engine and on tp's.
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "cli/pipeline_serve_adapter.h"
#include "cli/slots_engine.h"
#include "model/qwen35.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "server/stall_budget.h"

namespace cli {
// One card's Qwen4 / Flash-Next requests on the KV page pool under
// cli::SlotsEngineT: a lone request is its own
// adapter's (its own verify lists), a step of several rows one Qwen4ExpEngine::draft_rows list a draft step (MTP) or
// the drafter's batched draft (Qwen4ExpEngine::draft_tap_rows), and one verify_rows list (each request's 4 rows: K <= 3
// a request; beside the drafter two requests 8 rows each, K <= 7, three one at 8), the prompt pieces of several requests one pass (Qwen4ExpEngine::prefill_runs).
template <> struct SlotsTraits<runtime::qwen4exp::Qwen4ExpEngine> {
  using E = runtime::qwen4exp::Qwen4ExpEngine;
  using Adapter = pp::PipelineEngineAdapterT<E>;
  using Run = E::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = true, kCommitTogether = false, kSpareRows = false;
  static std::unique_ptr<Adapter> adapter(E& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<Adapter>(e, vocab, e.vocab(), k, lookup && !dflash, dflash, lookup && dflash);
  }
  static l0::Context& context(E& e) { return e.context(); }
  static uint32_t prefill_tail(auto&) { return 0; }   // Qwen4ExpEngine::prefill's own cut
  static uint32_t prefill_cap(auto& e) { return e.model().pf_rows; }
  static constexpr bool kPass = true;
  static uint32_t passes(auto&) { return 1; }
  static uint32_t pass_rows(auto& e) { return e.model().pf_rows; }
  static uint32_t pending(E& e) { return e.pending(); }
  static uint32_t pending(E& e, Adapter&, const server::Sampling&) { return e.pending(); }
  static void set_draft(E& e, uint32_t t, uint32_t id) { e.set_draft_input(t, id); }
  static void rows(E& e, Adapter&, float* host, uint32_t r0, uint32_t n) { e.read_rows_logits_into(host, r0, n); }
  // the step's rows [r0, r0 + n) as candidates in one read (false: each request reads its own)
  static bool rows_top(E& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    return e.read_rows_top_logits_into(ids, logits, r0, n);
  }
  static void draft(E& e, Adapter&, float* host, uint32_t t) { e.read_draft_logits_into(host, t); }
  static void draft_row(E& e, Adapter&, float* host, uint32_t m) { e.read_draft_row_logits_into(host, m); }
  static void draft_row_top(E& e, uint32_t* ids, float* logits, uint32_t m) {
    e.read_draft_row_top_logits_into(ids, logits, m);
  }
  static void draft_top(E& e, uint32_t* ids, float* logits, uint32_t t) { e.read_draft_top_logits_into(ids, logits, t); }
  // the drafter beside the row lists (build_rows built them for it)
  // one request: every step is its adapter's round, no row list
  static bool dflash(E& e) { return e.tap_drafter() != nullptr && (e.rows_built() || e.slots() == 1); }
  static bool samples(E& e) { return e.tap_samples(); }
  static void draft_rows(E& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>&) {
    std::vector<E::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    e.draft_tap_rows(r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(E& e, uint32_t slot) { return e.tap_readback(slot); }
  // a row step's run verifies at most this many drafts (its row group's lists: 8 rows each of two, one of three,
  // else 4; a step over both groups the 32-row list's 4); row_price: the step's price over the runs' drafts
  // (infinity when no list takes them)
  static uint32_t row_k(E& e, const std::vector<uint32_t>& slots, uint32_t slot) { return e.run_max_k(slots, slot); }
  static bool row_price_deals_alone(E& e) { return e.rows_price_deals_alone(); }
  static double row_price(E& e, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
                          const std::vector<uint32_t>& made = {}) {
    return e.rows_price(slots, ks, made);
  }
  static bool behind(const E& e, uint32_t requests) { return behind_qwen4exp(e.model().desc).one_card.has(requests); }
  static std::array<uint32_t, 3> draft_lists(E& e, const std::vector<SlotDraft>& runs) {
    return e.tap_drafter()->lists_of(tap_runs(runs));
  }
  static bool draft_behind(E& e, const std::vector<SlotDraft>& runs) {
    std::vector<E::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    return e.draft_behind(r);
  }
  static void recommit(E& e, Adapter&, uint32_t j, uint32_t next) { e.recommit(j, next); }
  static const uint32_t* verify_rows(E& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(E& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
  static void seed_key(Adapter& a, const server::Sampling& s) { a.seed_key(s); }
  static uint64_t key(Adapter& a) { return a.key_; }
  static void count(Adapter& a, uint32_t k, uint32_t accepted, uint32_t ids) {
    if (k > 0) {
      ++a.mtp_iters;
      a.mtp_drafted += k;
      a.mtp_accepted += accepted;
    }
    a.gen_tokens_ += ids;
  }
  static void count_k(Adapter& a, uint32_t k) { ++a.mtp_iters_at_k[k]; }
};
// tp's Qwen4-35B-A3B requests beside the DFlash 2 drafter under cli::SlotsEngineT: a lone request is its own adapter's
// (its own verify lists), a step of several one batched split draft (Qwen4ExpTpEngine::draft_tap_rows) and one 16-row
// verify a card a row group (verify_rows; past 4 requests two groups by slot: in a group two requests 8 rows each,
// K <= 7; three one at 8 rows, the others 4; four 4 rows each, K <= 3; one its own verify; a step over both groups one
// 32-row list a card, 4 rows each, K <= 3), the
// prompt pieces of
// several requests one call of up to kTpPfChunks passes in flight (Qwen4ExpTpEngine::prefill_runs). No MTP head here
// (the drafter serves in its place).
template <> struct SlotsTraits<runtime::qwen4exp::Qwen4ExpTpEngine> {
  using E = runtime::qwen4exp::Qwen4ExpTpEngine;
  using Adapter = pp::PipelineEngineAdapterT<E>;
  using Run = E::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = false, kCommitTogether = false, kSpareRows = false;
  static std::unique_ptr<Adapter> adapter(E& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<Adapter>(e, vocab, e.vocab(), k, lookup && !dflash, dflash, lookup && dflash);
  }
  static l0::Context& context(E& e) { return e.context(); }
  static uint32_t prefill_tail(auto&) { return 0; }
  // a group of chunks a cut (the cards' chunks in flight kept), as a request a thread cuts them
  static uint32_t prefill_cap(auto& e) { return runtime::qwen4exp::kTpPfChunks * e.model().pf_rows; }
  static constexpr bool kPass = true;
  static constexpr uint32_t kPasses = runtime::qwen4exp::kTpPfChunks;
  static uint32_t pass_rows(auto& e) { return e.model().pf_rows; }
  // experts in host memory: a lone pass reads those its rows picked in place, passes in flight read ahead the whole
  // mirror whatever their rows (2,048 rows 30k deep: 473 ms in one pass, 608 in two)
  static bool one_pass(auto& e, uint32_t rows) {
    return rows <= runtime::qwen4exp::kPfC && !(e.model().tier.all() && e.model().tier1.all());
  }
  static bool equal_calls(auto& e) { return !(e.model().tier.all() && e.model().tier1.all()); }
  // with them a call's cost bends: at 3 a running answer beside a 32k prompt writes 11.2 t/s and the prompt reads 2,005,
  // at 4 9.0 and 2,030
  static double stall_factor(auto& e) {
    return e.model().tier.all() && e.model().tier1.all() ? server::kStallFixedFactor : 3;
  }
  static uint32_t pending(E& e) { return e.pending(); }
  static uint32_t pending(E& e, Adapter&, const server::Sampling&) { return e.pending(); }
  static void set_draft(E& e, uint32_t t, uint32_t id) { e.set_draft_input(t, id); }
  static void rows(E& e, Adapter&, float* host, uint32_t r0, uint32_t n) { e.read_rows_logits_into(host, r0, n); }
  // the step's rows [r0, r0 + n) as candidates in one read (false: each request reads its own)
  static bool rows_top(E& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    return e.read_rows_top_logits_into(ids, logits, r0, n);
  }
  // one request: every step is its adapter's round, no row list
  static bool dflash(E& e) { return e.tap_drafter() != nullptr && (e.rows_built() || e.slots() == 1); }
  static bool samples(E& e) { return e.tap_samples(); }
  static void draft_rows(E& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>&) {
    std::vector<E::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    e.draft_tap_rows(r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(E& e, uint32_t slot) { return e.tap_readback(slot); }
  // row_k / row_price by each run's row group (its slot's: past 4 requests two, a list each; a step over both the
  // 32-row list)
  static uint32_t row_k(E& e, const std::vector<uint32_t>& slots, uint32_t slot) { return e.run_max_k(slots, slot); }
  static bool row_price_deals_alone(E& e) { return e.rows_price_deals_alone(); }
  static double row_price(E& e, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
                          const std::vector<uint32_t>& made = {}) {
    return e.rows_price(slots, ks, made);
  }
  static bool behind(const E& e, uint32_t requests) { return behind_qwen4exp(e.model().desc).two_cards.has(requests); }
  static std::array<uint32_t, 3> draft_lists(E& e, const std::vector<SlotDraft>& runs) {
    return e.tap_drafter()->lists_of(tap_runs(runs));
  }
  static bool draft_behind(E& e, const std::vector<SlotDraft>& runs) {
    std::vector<E::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    return e.draft_behind(r);
  }
  static void recommit(E& e, Adapter&, uint32_t j, uint32_t next) { e.recommit(j, next); }
  static const uint32_t* verify_rows(E& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(E& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
  static void seed_key(Adapter& a, const server::Sampling& s) { a.seed_key(s); }
  static uint64_t key(Adapter& a) { return a.key_; }
  static void count(Adapter& a, uint32_t k, uint32_t accepted, uint32_t ids) {
    if (k > 0) {
      ++a.mtp_iters;
      a.mtp_drafted += k;
      a.mtp_accepted += accepted;
    }
    a.gen_tokens_ += ids;
  }
  static void count_k(Adapter& a, uint32_t k) { ++a.mtp_iters_at_k[k]; }
};
}  // namespace cli
