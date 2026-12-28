#pragma once
// several requests at once on ONE card - runtime::Engine's sequence slots behind
// server::BatchEngineIface and the scheduler (interface; cli::ReplicaEngine is its two-card twin).
//
// A step over ONE row (one request decoding; not in planned rounds, nor beside a drafter whose engine takes one row's
// round as several rows' - Traits::kOneRow, below) is that slot's own EngineAdapter (cli/serve_adapters.h) on the selected
// slot: the same lists and the same host code - sampling, MTP drafts and acceptance, prompt lookup, the deferred
// commit,
// truncate_to - so a lone request is bitwise what the one-slot server computes. A step over SEVERAL rows is one
// runtime::Engine::verify_rows replay over all of them (the row lists, the small-batch kernels): with MTP each row's
// drafts come from its slot's own draft lists first (M = 1 per slot), with prompt lookup
// from its request's proposer; the acceptance is EngineAdapter's rule per row (greedy: the target's argmax; sampled:
// accept_sampled, the target's own draws keyed by the request's key and the row's position, so a seeded request
// draws the same ids whatever shares the step), and each row's commit is deferred exactly as EngineAdapter's (truncate_to may keep fewer). A
// batched row's output differs from its lone run by rounding only (the M-row kernels round
// differently from the M = 1 GEMV; the f32 judge holds it); the slots' isolation is bitwise.
//
// The row budget (row_budget): one row decoding - none (the slot's own verify lists, K <= 3); several - 8 rows a step
// (runtime::Engine::kMaxRows; the engine's max_rows(), 32, where it has the wide lists - MTP, or a drafter
// whose batched pass takes four blocks; Inkling's 16 from three requests), and with more than mtp_active_max rows
// decoding, where no one draft pass holds a block of each (Traits::one_draft_pass), no drafts at all (plain batched
// decode). The scheduler clips the rows' K to it; with the wide lists it deals them
// by row_cost (server::RowCost: the measured cost of a step's rows and drafts).
//
// `--spec dflash` beside slots: a lone row is its slot's EngineAdapter::step_dflash (bitwise the one-slot
// server), or a round of one row as the rounds of several; a step of several rows drafts them in ONE batched draft pass (runtime::TapDrafter::draft_rows: each slot's
// block of k + 1 rows, k by the row budget and its slot's 4 GDN states - 3 at most in a further slot), then the row
// verify, the acceptance per row as step_dflash's (greedy: the argmax prefix; sampled: accept_sampled with the
// request's key, the walk keyed by it too), and the deferred commits' projection as ONE rows projection at the next step.
// A row whose request repeats earlier text (its lookup inside the drafter answers) verifies the lookup's drafts and is
// left out of the draft pass; its committed rows are projected as the others', so the drafter goes on from them.
// Where the engine can (Traits::draft_behind, runtime/held_draft.h) a step's verify is followed on the cards by the
// next step's draft pass, which starts once the host has kept or dropped the drafts and made the commits: the text
// rules, the streams and the next step's build run beside it. A request's ids are the same either way.
//
// One device, one thread: every call comes from the scheduler's tick thread (under --parallel replica, from its card's
// worker thread - cli::ReplicaEngine); nothing here is thread-safe.
//
// `--parallel tp`: SlotsEngineT<runtime::TpEngine> - the same class over the tensor-parallel pair's slots
// (runtime::TpEngine's slot API) and its adapter (PipelineEngineAdapterT<TpEngine>), the differences in SlotsTraits:
// the rows' and drafts' logits gathered from both cards' halves, the drafts written into both cards' Controls, the
// DFlash drafts one slot after another (TpEngine::draft_tap_rows), a prompt cut at the pair's rows (two chunks).
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cli/behind_rule.h"
#include "cli/inkling2_serve.h"
#include "cli/pipeline_serve_adapter.h"
#include "cli/serve_adapters.h"
#include "cli/spec_round.h"
#include "common/round_parts.h"
#include "runtime/draft_deeper.h"
#include "runtime/engine.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/tp_engine.h"
#include "runtime/tp_plan.h"
#include "runtime/prefill_chunks.h"
#include "runtime/prefill/step.h"
#include "server/adaptive_k.h"
#include "server/batch_engine.h"
#include "server/draft_round.h"
#include "server/round_planner.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace cli {

// What one card's engine and the tensor-parallel pair do differently under SlotsEngineT.
template <class E> struct SlotsTraits;
// What a batched DFlash draft asks for a row: its slot, its K, its walk's temperature and key.
struct SlotDraft {
  uint32_t slot, k;
  float temperature;
  uint64_t seed;
};
inline std::vector<runtime::TapDrafter::DraftRun> tap_runs(const std::vector<SlotDraft>& runs) {
  std::vector<runtime::TapDrafter::DraftRun> r;
  for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
  return r;
}
// A request's rows in a planned round: its pending id and what follows it, a draft tree's with each row's parent (else none:
// a chain).
struct PlannedRun {
  uint32_t slot;
  std::vector<uint32_t> ids;
  std::vector<uint8_t> parent;
};
template <> struct SlotsTraits<runtime::Engine> {
  using Adapter = EngineAdapter;
  using Run = runtime::Engine::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = true;              // the MTP head's batched path (batched())
  static constexpr bool kCommitTogether = false;  // a slot's batched commit is its own
  // a row the lookup answers also takes the rows the deal left unused (lists that take any split of their rows), and
  // two requests keep the 8-row lists: Inkling's
  static constexpr bool kSpareRows = false;
  static std::unique_ptr<Adapter> adapter(runtime::Engine& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<EngineAdapter>(e, vocab, k, lookup && !dflash, dflash, lookup && dflash);
  }
  static l0::Context& context(runtime::Engine& e) { return e.context(); }
  static uint32_t prefill_tail(auto&) { return 0; }   // Engine::prefill's own cut
  static uint32_t prefill_cap(auto& e) { return e.prefill_chunk_cap(); }
  // several slots' chunks in one prompt pass (Engine::prefill_runs), each ending one's head after it
  static constexpr bool kPass = true;
  static constexpr uint32_t kPasses = 1;
  static uint32_t pass_rows(auto& e) { return e.prefill_chunk_cap(); }
  // the selected slot's pending id, and its draft t written for the next verify
  static uint32_t pending(runtime::Engine& e) { return e.control()->cur_token[0]; }
  static uint32_t pending(runtime::Engine& e, Adapter&, const server::Sampling&) { return pending(e); }
  static void set_draft(runtime::Engine& e, uint32_t t, uint32_t id) { e.control()->cur_token[1 + t] = id; }
  // logits into host rows: the last row step's rows r0.., a row draft's run m, the selected slot's draft t
  static void rows(runtime::Engine& e, Adapter&, float* host, uint32_t r0, uint32_t n) {
    e.read_rows_logits_into(host, r0, n);
  }
  // the step's rows [r0, r0 + n) as candidates in one read (false: each request reads its own)
  static bool rows_top(runtime::Engine& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    return e.read_rows_top_logits_into(ids, logits, r0, n);
  }
  static void draft_row(runtime::Engine& e, Adapter& a, float* host, uint32_t m) {
    a.imm.copy(host, e.rows_logits_device() + size_t(m) * V, V * sizeof(float));
  }
  static void draft(runtime::Engine& e, Adapter& a, float* host, uint32_t t) {
    a.imm.copy(host, e.mtp_logits_device() + size_t(t) * V, V * sizeof(float));
  }
  // ... the same draft rows as candidates (the engine's kTopLogits best ids and logits a row)
  static void draft_row_top(runtime::Engine& e, uint32_t* ids, float* logits, uint32_t m) {
    e.read_top_logits_at(e.rows_logits_device() + size_t(m) * V, 1, ids, logits);
  }
  static void draft_top(runtime::Engine& e, uint32_t* ids, float* logits, uint32_t t) {
    e.read_draft_top_logits_into(ids, logits, t);
  }
  // DFlash: the drafter, its sampled form, the batched pass and a slot's readback
  static bool dflash(runtime::Engine& e) { return e.tap_drafter() != nullptr; }
  static bool samples(runtime::Engine& e) { return e.tap_drafter()->samples(); }
  static void draft_rows(runtime::Engine& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>&) {
    std::vector<runtime::TapDrafter::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    e.tap_drafter()->draft_rows(e, r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(runtime::Engine& e, uint32_t slot) {
    return e.tap_drafter()->readback(slot);
  }
  static bool behind(const runtime::Engine&, uint32_t requests) { return kBehindQwen38.one_card.has(requests); }
  static std::array<uint32_t, 3> draft_lists(runtime::Engine& e, const std::vector<SlotDraft>& runs) {
    return e.tap_drafter()->lists_of(tap_runs(runs));
  }
  static bool draft_behind(runtime::Engine& e, const std::vector<SlotDraft>& runs) {
    return e.draft_behind(tap_runs(runs));
  }
  static void recommit(runtime::Engine& e, Adapter&, uint32_t j, uint32_t next) { e.recommit(j, next); }
  // the row step over the runs (their drafts already in the slots' Controls); the rows' argmax
  static const uint32_t* verify_rows(runtime::Engine& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(runtime::Engine& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
  // A planned round (SlotsEngineT::set_planner): the drafter's scores of a slot's candidates after any sender, the lists
  // that take trees, the step over runs of ids (each row's parent where `trees`), and a tree's kept path.
  static runtime::dflash::PairView pairs(runtime::Engine& e, uint32_t slot) { return e.tap_drafter()->slot_pairs(slot); }
  static bool takes_trees(const runtime::Engine& e, uint32_t rows) { return e.takes_trees(rows); }
  static const uint32_t* verify_planned(runtime::Engine& e, const std::vector<PlannedRun>& runs) {
    if (runs.size() == 1 && runs[0].ids.size() == 1) {   // its pending id alone: its own list's one row
      e.select(runs[0].slot);
      e.verify(0);
      return e.verify_ids();
    }
    std::vector<Run> r;
    for (const PlannedRun& x : runs) r.push_back({x.slot, uint32_t(x.ids.size()) - 1, x.ids, x.parent});
    e.verify_rows(r);
    return e.rows_ids();
  }
  static void commit_path(runtime::Engine& e, Adapter&, std::span<const uint8_t> path, uint32_t next, bool defer) {
    e.commit_path(path, next, defer);
  }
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
template <> struct SlotsTraits<runtime::TpEngine> {
  using Adapter = pp::PipelineEngineAdapterT<runtime::TpEngine>;
  using Run = runtime::TpEngine::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = true, kCommitTogether = false, kSpareRows = false;
  static std::unique_ptr<Adapter> adapter(runtime::TpEngine& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<Adapter>(e, vocab, uint32_t(V), k, lookup && !dflash, dflash, lookup && dflash);
  }
  static l0::Context& context(runtime::TpEngine& e) { return e.context(0); }
  static uint32_t prefill_tail(auto&) { return 1; }   // a pair stops at the prompt's last block end
  // a prompt pass is a pair of chunks (runtime::tp_prefill_chunks)
  static uint32_t prefill_cap(auto& e) { return runtime::kTpPrefillChunks * e.prefill_chunk_cap(); }
  // several slots' chunks in one call of two passes in flight (TpEngine::prefill_runs)
  static constexpr bool kPass = true;
  static constexpr uint32_t kPasses = runtime::kTpPrefillChunks;
  static uint32_t pass_rows(auto& e) { return e.prefill_chunk_cap(); }
  static uint32_t pending(runtime::TpEngine& e) { return e.pending(); }
  static uint32_t pending(runtime::TpEngine& e, Adapter&, const server::Sampling&) { return e.pending(); }
  static void set_draft(runtime::TpEngine& e, uint32_t t, uint32_t id) { e.set_draft_input(t, id); }
  static void rows(runtime::TpEngine& e, Adapter&, float* host, uint32_t r0, uint32_t n) {
    e.read_rows_logits_into(host, r0, n);
  }
  static bool rows_top(runtime::TpEngine& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    return e.read_rows_top_logits_into(ids, logits, r0, n);
  }
  static void draft_row(runtime::TpEngine& e, Adapter&, float* host, uint32_t m) {
    e.read_draft_rows_logits_into(host, m);
  }
  static void draft(runtime::TpEngine& e, Adapter&, float* host, uint32_t t) { e.read_draft_logits_into(host, t); }
  static void draft_row_top(runtime::TpEngine& e, uint32_t* ids, float* logits, uint32_t m) {
    e.read_draft_rows_top_logits_into(ids, logits, m);
  }
  static void draft_top(runtime::TpEngine& e, uint32_t* ids, float* logits, uint32_t t) {
    e.read_draft_top_logits_into(ids, logits, t);
  }
  static bool dflash(runtime::TpEngine& e) { return e.has_drafter(); }
  static bool samples(runtime::TpEngine& e) { return e.tap_samples(); }
  static void draft_rows(runtime::TpEngine& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>&) {
    std::vector<runtime::TpEngine::DraftRun> r;
    for (const SlotDraft& d : runs) r.push_back({d.slot, d.k, d.temperature, d.seed});
    e.draft_tap_rows(r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(runtime::TpEngine& e, uint32_t slot) {
    return e.tap_readback(slot);
  }
  static bool behind(const runtime::TpEngine&, uint32_t requests) { return kBehindQwen38.two_cards.has(requests); }
  // whether one pass of the drafter takes a block of each of `requests`
  static bool one_draft_pass(const runtime::TpEngine& e, uint32_t requests) {
    return e.tap_drafter()->one_pass_requests() >= requests;
  }
  static std::array<uint32_t, 3> draft_lists(runtime::TpEngine& e, const std::vector<SlotDraft>& runs) {
    return e.tap_drafter()->lists_of(tap_runs(runs));
  }
  static bool draft_behind(runtime::TpEngine& e, const std::vector<SlotDraft>& runs) {
    return e.draft_behind(tap_runs(runs));
  }
  static void recommit(runtime::TpEngine& e, Adapter&, uint32_t j, uint32_t next) { e.recommit(j, next); }
  static const uint32_t* verify_rows(runtime::TpEngine& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(runtime::TpEngine& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
  // A planned round (SlotsEngineT::set_planner): the drafter's scores of a slot's candidates after any sender, the lists
  // that take trees, the step over runs of ids (each row's parent where `trees`), and a tree's kept path.
  static runtime::dflash::PairView pairs(runtime::TpEngine& e, uint32_t slot) { return e.tap_drafter()->slot_pairs(slot); }
  static bool takes_trees(const runtime::TpEngine& e, uint32_t rows) { return e.takes_trees(rows); }
  static const uint32_t* verify_planned(runtime::TpEngine& e, const std::vector<PlannedRun>& runs) {
    if (runs.size() == 1 && runs[0].ids.size() == 1) {   // its pending id alone: its own list's one row
      e.select(runs[0].slot);
      e.verify(0);
      return e.verify_ids();
    }
    std::vector<Run> r;
    for (const PlannedRun& x : runs) r.push_back({x.slot, uint32_t(x.ids.size()) - 1, x.ids, x.parent});
    e.verify_rows(r);
    return e.rows_ids();
  }
  static void commit_path(runtime::TpEngine& e, Adapter&, std::span<const uint8_t> path, uint32_t next, bool defer) {
    e.commit_path(path, next, defer);
  }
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

// Inkling 2 Mini's pool engine (runtime::inkling2::Engine with several requests) and its adapter
// (cli::inkling2::Inkling2EngineAdapterT): no MTP head - a step of several rows drafts with the DFlash 2 drafter's
// batched pass (or each request's own pass where the drafter is not the packed int4 one) or not at all, lookup inside
// the drafter per request; a request's pending id is its adapter's; the engine commits a row step's runs together, so
// every slot's commit is made before any call.
// (a template over the engine, so a host test runs the same traits over a mock with the engine's calls)
template <class E>
struct InklingSlotsTraits {
  using Adapter = inkling2::Inkling2EngineAdapterT<E>;
  struct Run {
    uint32_t slot, k;
  };
  static constexpr size_t V = model::Inkling2Desc::vocab_used;
  static constexpr bool kMtp = false, kCommitTogether = true, kSpareRows = true;
  // several requests' chunks in one prompt pass where the engine has it (the one-card pool engine)
  static constexpr bool kPass = requires(E& e) { e.prefill_head(0u); };
  // tp: two chunks in flight, each at most chunk_rows(prefill_rows()) rows
  static constexpr uint32_t kPasses = requires(const E& e) { e.chunk_rows(size_t(0)); } ? 2 : 1;
  static uint32_t pass_rows(auto& e) {
    if constexpr (kPasses == 2) return e.chunk_rows(e.prefill_rows());
    return e.prefill_rows();
  }
  // tp, a call 30k deep: 960 rows take 207 ms in one pass and 252 in two, 1,088 rows 266 and 265, 2,048 rows 372 and 342
  static bool one_pass(auto&, uint32_t rows) { return rows <= 1024; }
  static bool equal_calls(auto&) { return kPasses == 2; }
  static std::unique_ptr<Adapter> adapter(E& e, uint32_t vocab, uint32_t k, bool lookup, bool) {
    return std::make_unique<Adapter>(e, vocab, e.prefill_rows(), k, lookup);
  }
  static l0::Context& context(E& e) { return e.context(); }
  static uint32_t prefill_tail(auto&) { return 0; }   // Engine::prefill's own cut
  static uint32_t prefill_cap(auto& e) { return e.prefill_rows(); }
  static uint32_t pending(E&, Adapter& a, const server::Sampling& s) { return *a.pending_id(s); }
  static void rows(E& e, Adapter&, float* host, uint32_t r0, uint32_t n) {
    for (uint32_t r = 0; r < n; ++r) e.read_row_logits(r0 + r, {host + size_t(r) * V, V});
  }
  // the step's rows [r0, r0 + n) as candidates in one read (the adapter's read_top at the step's rows, capped alike)
  static bool rows_top(E& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    if constexpr (requires { e.read_rows_top_logits(0u, 1u, ids, logits); }) {
      e.read_rows_top_logits(r0, n, ids, logits);
      return true;
    }
    return false;
  }
  static bool dflash(E& e) { return e.dflash() && e.drafter(); }
  static bool one_draft_pass(const E& e, uint32_t requests)
    requires requires { e.one_pass_requests(); }
  {
    return e.one_pass_requests() >= requests;
  }
  static bool samples(E&) { return true; }   // the DFlash 2 walk draws at the request's temperature
  static void draft_rows(E& e, const std::vector<SlotDraft>& runs, const std::vector<uint32_t>& anchors) {
    if (!e.batched_draft()) {   // each request's own draft pass
      for (size_t i = 0; i < runs.size(); ++i) {
        e.select(runs[i].slot);
        (void)e.propose(anchors[i], runs[i].k, runs[i].temperature, runs[i].seed);
      }
      return;
    }
    std::vector<typename E::DraftRun> r;
    for (size_t i = 0; i < runs.size(); ++i) r.push_back({runs[i].slot, anchors[i], runs[i].temperature, runs[i].seed});
    e.draft_rows(r);
  }
  static const runtime::dflash::DFlashDraftOut& readback(E& e, uint32_t slot) {
    e.select(slot);
    return e.draft_out();
  }
  static const uint32_t* verify_rows(E& e, const std::vector<Run>& runs, const std::vector<uint32_t>& xs,
                                     const std::vector<std::vector<uint32_t>>& drafts) {
    std::vector<typename E::RowRun> r;
    for (size_t i = 0; i < runs.size(); ++i) {
      typename E::RowRun x{runs[i].slot, {xs[i]}};
      for (uint32_t j = 0; j < runs[i].k; ++j) x.ids.push_back(drafts[i][j]);
      r.push_back(x);
    }
    return e.verify_rows(r).data();
  }
  // its run's j + 1 rows kept (the engine commits every run at the next call), the next pending id its adapter's
  static void commit(E& e, Adapter& a, uint32_t j, uint32_t next, bool) {
    e.commit(j + 1);
    if constexpr (requires { e.set_anchor(next); }) e.set_anchor(next);
    a.resume(next);
  }
  static bool behind(const E&, uint32_t requests) {
    return (kPasses == 2 ? kBehindInkling2.two_cards : kBehindInkling2.one_card).has(requests);
  }
  // a verify at `pos` takes the same list whatever its rows: none is on the deep lists yet
  static bool ways_free(const E& e, uint32_t pos) {
    if constexpr (requires { e.deep_verify(E::kMaxRows, pos); }) return !e.deep_verify(E::kMaxRows, pos);
    else return true;
  }
  static bool draft_behind(E& e, const std::vector<SlotDraft>& runs)
    requires requires(const std::vector<runtime::TapDrafter::DraftRun>& r) { e.draft_behind(r); }
  {
    return e.draft_behind(tap_runs(runs));
  }
  static void recommit(E& e, Adapter& a, uint32_t j, uint32_t next) {
    e.recommit(j + 1);
    a.resume(next);
  }
  // a draft pass drafts the request's whole block, whatever K the next round verifies
  static constexpr bool kWholeBlock = true;
  static void seed_key(Adapter& a, const server::Sampling& s) { a.seed_key(s); }
  static uint64_t key(Adapter& a) { return a.key(); }
  static void count(Adapter& a, uint32_t k, uint32_t accepted, uint32_t ids) { a.count_round(k, accepted, ids); }
  static void count_k(Adapter&, uint32_t) {}   // count_round counts the K
};
template <> struct SlotsTraits<runtime::inkling2::Engine> : InklingSlotsTraits<runtime::inkling2::Engine> {};
template <> struct SlotsTraits<runtime::inkling2::TpEngine> : InklingSlotsTraits<runtime::inkling2::TpEngine> {};

// What the scheduler asks SlotsEngineT<E> about its prompt calls. `e`: the engine, or a test's values in its place
// (tests/cli/prompt_calls_test.cc holds the scheduler's calls against E::call_rules).
template <class E>
struct PromptCalls {
  using Traits = SlotsTraits<E>;
  static constexpr bool kPass = Traits::kPass;
  // the engine copies a run's state at a point inside it during the pass (PrefillRunIn::snap)
  static constexpr bool kSnaps = requires(typename E::PrefillRunIn r) { r.snap; };
  // Two cards whose chunks run into each other (Inkling 2 Mini's). Qwen3.8's and Qwen4's calls wait for both cards
  // behind every pair of chunks: there a call's end costs no more than a pair's
  static constexpr bool kWalks = [] {
    if constexpr (requires(typename E::PrefillRunIn r) { r.walk; }) return Traits::kPasses == 2;
    else return false;
  }();
  // The whole prompt in the engine's own chunks (ReplicaEngine's cut), so a prompt prefilled
  // alone is bitwise the one-slot server's. A chunk stalls every decoding slot for its duration.
  static uint32_t cut(auto& e, uint32_t pos, uint32_t remaining, bool hooked, bool grid) {
    return runtime::prefill_chunk_rows(pos, remaining, Traits::prefill_cap(e), hooked, E::kBlock,
                                       /*wide_stride=*/true, Traits::prefill_tail(e), grid);
  }
  static uint32_t pass_rows(auto& e) {
    if constexpr (kPass) return Traits::pass_rows(e);
    return 0;
  }
  static uint32_t passes(auto& e) {
    if constexpr (kPass) {
      if constexpr (requires { Traits::passes(e); }) return Traits::passes(e);
      else return Traits::kPasses;
    }
    return 1;
  }
  // Qwen3.8's floor (prefill::dense_pass_floor) holds for each pass: a tp call runs as two passes in flight, so
  // twice it there.
  static uint32_t min_pass_rows(auto& e) {
    if constexpr (kPass && std::is_same_v<E, runtime::Engine>)
      return runtime::prefill::dense_pass_floor(e.prefill_backend());
    if constexpr (kPass && std::is_same_v<E, runtime::TpEngine>)
      return 2 * runtime::prefill::dense_pass_floor(e.prefill_backend());
    return 0;
  }
  static bool one_pass(auto& e, uint32_t rows) {
    if constexpr (requires { Traits::one_pass(e, rows); }) return Traits::one_pass(e, rows);
    return false;
  }
  static bool equal_calls(auto& e) {
    if constexpr (requires { Traits::equal_calls(e); }) return Traits::equal_calls(e);
    return false;
  }
  static double stall_factor(auto& e) {
    if constexpr (requires { Traits::stall_factor(e); }) return Traits::stall_factor(e);
    return server::kStallFixedFactor;
  }
};

template <class E>
class SlotsEngineT : public server::BatchEngineIface {
  using Traits = SlotsTraits<E>;
  using EngineAdapter = typename Traits::Adapter;   // the slot's own adapter (one card's EngineAdapter, or tp's)
  static constexpr bool kPass = Traits::kPass;

 public:
  // `mtp_k` / `lookup`: the server's --spec (EngineAdapter's arguments, every slot alike; with `dflash`, `lookup` is
  // prompt lookup inside the drafter). `hooked`: the prefix cache
  // is on - a prompt is then cut at its snapshot points (prefill_cut).
  // `mtp_active_max`: above this many decoding rows a step drafts only where one draft pass takes them all.
  // `dflash`: the engine's drafter proposes, `mtp_k` is then its deepest K (--spec-max).
  SlotsEngineT(E& engine, uint32_t vocab_used, uint32_t mtp_k, bool lookup, bool hooked,
               uint32_t mtp_active_max = E::kMaxRows, bool dflash = false)
      : e_(engine), vocab_used_(vocab_used), hooked_(hooked), mtp_active_max_(mtp_active_max),
        df_(dflash && Traits::dflash(engine)), df_built_(df_), lookup_(lookup) {
    if (dflash && !df_) throw std::invalid_argument("SlotsEngine: --spec dflash without the engine's drafter");
    for (uint32_t s = 0; s < e_.slots(); ++s) {
      e_.select(s);
      // beside a drafter a further slot verifies K <= 3 (its 4 GDN states): its adapter's deepest K is its own
      const uint32_t k = dflash ? std::min(mtp_k, e_.max_draft()) : mtp_k;
      adapters_.push_back(Traits::adapter(e_, vocab_used, k, lookup, dflash));
      built_k_.push_back(k);
    }
    e_.select(0);
    pending_.resize(e_.slots());
    masked_.resize(e_.slots());
    constexpr size_t V = Traits::V;
    // Pinned readback rows (EngineAdapter's): q [max_rows][V] (each row's drafts), p [kMaxRows][V] (one run's rows).
    // Only batched verify_rows() uses these; sequential per-slot stepping leaves them unallocated.
    if (has_rows(e_))
      host_ = std::make_unique<l0::Mem>(Traits::context(engine), l0::MemKind::Host,
                                        size_t(e_.max_rows() + E::kMaxRows) * V * 4);
    sub_block_ = runtime::prefix_sub_block(E::kBlock, restore_grid());
  }

  // For tests.
  EngineAdapter& adapter(uint32_t slot) { return *adapters_.at(slot); }

  // b70-serve's reconfigure in place, with no request running: every slot's proposer at K (at most the slot's own
  // deepest), or none (0) - a step of several rows then drafts nothing, as on a server started with --spec off (the
  // MTP head or the drafter stays loaded).
  void set_spec(uint32_t k) {
    for (uint32_t s = 0; s < e_.slots(); ++s) {
      const uint32_t ks = std::min(k, built_k_[s]);
      EngineAdapter& a = on(s);   // its batched commit made, the slot selected
      if constexpr (requires { a.set_spec(ks, lookup_, df_built_, false); })
        a.set_spec(ks, lookup_ && !df_built_, ks > 0 && df_built_, ks > 0 && lookup_ && df_built_);
      else
        a.set_spec(ks, lookup_);
    }
    df_ = k > 0 && df_built_;
  }
  void set_hooked(bool on) override { hooked_ = on; }
  uint64_t batched_steps() const { return batched_steps_; }
  uint64_t lone_steps() const { return lone_steps_; }

  uint32_t slots() override { return e_.slots(); }
  uint32_t max_len() override {
    uint32_t m = 0;
    for (uint32_t s = 0; s < e_.slots(); ++s) m = std::max(m, e_.slot_len(s));
    return m;
  }
  uint32_t slot_max_len(uint32_t slot) override { return e_.slot_len(slot); }
  // the engine's KV page pool (kv_pool_pages() 0: one sequence, and the scheduler never asks).
  uint32_t kv_pool_pages() override { return e_.kv_pool_pages(); }
  uint32_t pages_free() override { return e_.pages_free(); }
  uint32_t pages_held(uint32_t slot) override { return e_.pages_held(slot); }
  bool take_pages(uint32_t slot, uint32_t upto) override {
    if (e_.kv_pool_pages() == 0) return true;
    e_.select(slot);
    return e_.take_pages(upto);
  }
  bool keep_pages(uint32_t slot, uint32_t upto) override {
    if (e_.kv_pool_pages() == 0) return false;
    saved(slot);   // the copies of its last snapshot read the rows
    on(slot);
    e_.keep_pages(upto);
    return true;
  }
  bool share_page(uint32_t slot, uint32_t index, uint32_t from) override {
    if (e_.kv_pool_pages() == 0) return false;
    // A page is shared whole. The donor's last run is committed first: its position is then past the run's rows, which
    // the private copy a later write makes of the page copies with those below the position, and a kept tree path's
    // rows are in their places. The slot the restore works on is selected again.
    if (Pending& q = pending_.at(from); q.on && !q.made) {
      draft_end();
      q.on = false;
      e_.select(from);
      commit_run(from, q, q.j, q.next, /*defer=*/false);
    }
    flush_lone(from);
    e_.select(slot);
    return e_.share_page(slot, index, from);
  }
  // the pool's growth into the expert cache (the Qwen4 engines'; every other engine's pool stays as it is)
  static constexpr bool kGrows = requires(E& e) { e.borrow_pages(); };
  bool borrow_pages(uint32_t) override {
    if constexpr (kGrows) return e_.borrow_pages();
    return false;
  }
  bool give_back_pages(uint32_t) override {
    if constexpr (kGrows) return e_.give_back_pages();
    return false;
  }
  uint32_t pages_borrowed(uint32_t) override {
    if constexpr (kGrows) return e_.pages_borrowed();
    return 0;
  }
  uint32_t kv_pool_ceiling(uint32_t) override {
    if constexpr (kGrows) return e_.pool_ceiling();
    return e_.kv_pool_pages();
  }
  uint32_t pages_in_last(uint32_t slot) override {
    if constexpr (kGrows) return e_.pages_in_last(slot);
    return 0;
  }
  uint32_t pos(uint32_t slot) override {
    const Pending& p = pending_.at(slot);   // also with its commit made: the draft on the cards goes on
    if (p.on) return p.pos + p.j + 1;
    return on(slot).pos();
  }
  bool state_lost(uint32_t slot) override {
    if constexpr (requires { e_.state_lost(slot); }) return e_.state_lost(slot);
    else return false;
  }
  void reset(uint32_t slot) override {
    saved(slot);
    pending_.at(slot).on = false;   // discarded, as EngineAdapter::reset discards its own
    masked_.at(slot) = nullptr;
    try {
      draft_end();
    } catch (const std::exception&) {   // the draft's requests have no valid state: the call that next needs one says so
    }
    on(slot).reset();
  }
  // every slot emptied, then the engine's own load state (the Qwen4 engines': the pool's borrowed segments and the lent
  // experts back in the expert cache, the CPU experts' startup costs)
  void reset_to_load() override {
    for (uint32_t s = 0; s < e_.slots(); ++s) reset(s);
    on(0).reset_to_load();
  }
  void set_media(uint32_t slot, std::shared_ptr<const runtime::PromptMedia> m) override {
    on(slot).set_media(std::move(m));   // the slot's own adapter: an engine without a vision tower refuses
  }

  // the prompt calls (PromptCalls): a call's rows shared by the scheduler, at most its chunk cap a pass
  using Calls = PromptCalls<E>;
  static constexpr bool kSnaps = Calls::kSnaps, kWalks = Calls::kWalks;
  uint32_t prefill_cut(uint32_t /*slot*/, uint32_t pos, uint32_t remaining) override {
    if constexpr (requires { e_.layer_sliced(); })
      return runtime::prefill_chunk_rows(pos, remaining, Traits::prefill_cap(e_), hooked_, E::kBlock,
                                       /*wide_stride=*/true, Traits::prefill_tail(e_), restore_grid() > 1,
                                       /*sub_blocks=*/kSnaps, sub_block_);
    return Calls::cut(e_, pos, remaining, hooked_, restore_grid() > 1);
  }
  bool pass_snaps() override { return kSnaps; }
  uint32_t snap_limit() override {
    if constexpr (requires(typename E::PrefillRunIn r) { r.snaps; }) return Chunk::kMaxSnaps;
    return kSnaps ? 1u : 0u;
  }
  void snap_view(uint32_t slot, bool v) override {
    if constexpr (kSnaps) {
      on(slot);
      e_.snap_view(v);
    }
  }
  bool layer_sliced() override {
    if constexpr (requires { e_.layer_sliced(); }) return e_.layer_sliced();
    return false;
  }
  void set_prefill_yield(std::function<bool()> fn) override {
    if constexpr (requires { e_.set_prefill_yield(std::move(fn)); }) e_.set_prefill_yield(std::move(fn));
  }
  void snap_view_at(uint32_t slot, uint32_t at) override {
    if constexpr (requires { e_.snap_view_at(0u); }) {
      on(slot);
      e_.snap_view_at(at);
    } else if constexpr (kSnaps) {
      on(slot);
      e_.snap_view(at != 0);
    }
  }
  uint32_t df_staging_cap() override {
    if constexpr (requires { e_.df_staging_cap(); }) return e_.df_staging_cap();
    return 0;
  }
  uint32_t df_window() override {
    if constexpr (requires { e_.df_window(); }) return e_.df_window();
    return 0;
  }
  uint32_t pass_rows() override { return Calls::pass_rows(e_); }
  bool walks_on() override { return kWalks; }
  uint32_t min_pass_rows() override { return Calls::min_pass_rows(e_); }
  bool equal_calls() override { return Calls::equal_calls(e_); }
  double stall_factor() override { return Calls::stall_factor(e_); }
  void set_pass_cap(uint32_t, uint32_t rows) override { pass_cap_ = rows; }
  uint32_t passes() override { return Calls::passes(e_); }
  bool one_pass(uint32_t rows) override { return Calls::one_pass(e_, rows); }
  void prefill(const std::vector<Chunk>& chunks) override {
    ways().beside();
    for (const Chunk& c : chunks) state_saved(c.slot);
    if constexpr (kPass) {
      // the call's prompt chunks as ONE pass; then each chunk that ends its prompt has its head run and its first id
      // drawn (the slots share the logits row: one head at a time); then the split-last replays, in order.
      std::vector<typename E::PrefillRunIn> runs;
      for (const Chunk& c : chunks) {
        if (c.replay) continue;
        on(c.slot).prefill_begin();
        runs.push_back({c.slot, c.ids, c.n, c.last});
        if constexpr (kSnaps) runs.back().snap = c.snap;
        if constexpr (requires { runs.back().reach; }) runs.back().reach = c.reach;
        if constexpr (requires { runs.back().ahead; }) runs.back().ahead = c.ahead;
        if constexpr (kWalks) runs.back().walk = c.walk;
        if constexpr (requires { runs.back().snaps; }) {
          runs.back().snaps = c.snaps;
          runs.back().n_snaps = c.n_snaps;
        }
      }
      // a walk may end before its chunk does: no head then
      const uint32_t walk_to = chunks[0].walk ? pos(chunks[0].slot) + chunks[0].n : 0;
      if (!runs.empty()) {
        const struct Walking {
          bool& on;
          ~Walking() { on = false; }
        } walking{walking_ = chunks[0].walk != nullptr};
        if constexpr (requires { e_.prefill_runs(runs, 0u); }) e_.prefill_runs(runs, std::exchange(pass_cap_, 0u));
        else e_.prefill_runs(runs);
      }
      const auto ends = [&](const Chunk& c) { return c.last && (!c.walk || on(c.slot).pos() == walk_to); };
      for (const Chunk& c : chunks) {
        if (c.replay) continue;
        EngineAdapter& a = on(c.slot);
        if constexpr (std::is_void_v<decltype(e_.prefill_head(0u))>) {
          if (ends(c)) e_.prefill_head(c.slot);
          a.prefill_end();
        } else {   // the head's id (Inkling's adapter keeps it)
          a.prefill_end(ends(c) ? e_.prefill_head(c.slot) : 0u);
        }
        if (!ends(c) && c.last) continue;
        if (c.last && c.head) a.save_head(c.head);
        a.sample_first(c.last && c.sampling != nullptr ? *c.sampling : server::Sampling{});
        redraw_first(c);
      }
      for (const Chunk& c : chunks) {
        if (!c.replay) continue;
        EngineAdapter& a = on(c.slot);
        a.ingest(std::vector<uint32_t>(c.ids, c.ids + c.n));
        a.sample_first(c.last && c.sampling != nullptr ? *c.sampling : server::Sampling{});
        redraw_first(c);
      }
      return;
    }
    for (const Chunk& c : chunks) {
      EngineAdapter& a = on(c.slot);
      std::vector<uint32_t> ids(c.ids, c.ids + c.n);
      if (c.replay)
        a.ingest(ids);   // --prefix-split-last: the last prompt id through the decode replay
      else
        a.prefill(ids);
      if (c.last && c.head) a.save_head(c.head);
      // The slots share the prefill scratch and the logits rows, so the prompt's last row is gone by the slot's first
      // step: a sampled request draws its first id here, from the row this chunk just wrote, with the adapter's
      // key, at the row's position. A chunk that does not end the prompt keeps
      // the argmax (the row is not the prompt's last).
      a.sample_first(c.last && c.sampling != nullptr ? *c.sampling : server::Sampling{});
      redraw_first(c);
    }
  }
  // a row step's deferred run knows its next id; else the slot's adapter says (its first id already drawn above).
  std::optional<uint32_t> pending_id(uint32_t slot, const server::Sampling& sampling) override {
    if (pending_.at(slot).on) return pending_.at(slot).next;
    return on(slot).pending_id(sampling);
  }

  static bool has_rows(E& e) {
    if constexpr (requires { e.rows_built(); }) return e.rows_built();
    return true;
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    for (const Row& r : rows) state_saved(r.slot);
    if (rows.size() == 1 || !has_rows(e_)) {
      std::vector<uint32_t> ids;
      ids.reserve(rows.size());
      for (const Row& r : rows) {
        ++lone_steps_;
        ways().beside();
        const uint32_t id = on(r.slot).step(*r.sampling);
        redraw_lone(r.slot);
        ids.push_back(id);
      }
      return ids;
    }
    std::vector<SpecRow> spec;
    for (const Row& r : rows) spec.push_back({r.slot, r.sampling, r.rng, 0, nullptr});
    std::vector<uint32_t> ids;
    for (const std::vector<uint32_t>& run : batched(spec)) ids.push_back(run.at(0));
    flush_all();   // a plain step keeps every id: nothing to truncate
    return ids;
  }

  uint32_t spec_k() override { return adapters_[0]->mtp_k(); }
  uint32_t verify_k() override { return adapters_[0]->verify_k(); }
  // planned rounds: every row drafts its deepest block and the planner picks what is verified; one request beside the
  // round's stop (set_draft_calib) drafts it too
  bool drafts_deepest() override { return planned() || (slots() == 1 && adapters_[0]->drafts_deepest()); }
  // lookup inside MTP and the per-step draft choice per request (a lone row is
  // its slot's EngineAdapter::step_drafts_or_confirmed; in a step of several rows a row the proposer answers verifies
  // the lookup drafts, up to its K, and the others draft with the head).
  bool mtp_lookup() override { return !df_ && adapters_[0]->mtp_lookup(); }
  bool chooses_drafts() override { return !df_ && adapters_[0]->chooses_drafts(); }
  // The wide lookup lists are a request's own: with several slots a step of several rows has none of them.
  uint32_t lookup_wide_k(uint32_t slot) override { return slots() == 1 ? adapters_[slot]->lookup_wide_k() : 0; }
  uint32_t lookup_deep_k(uint32_t slot) override { return slots() == 1 ? adapters_[slot]->lookup_deep_k() : 0; }
  void lookup_policy(uint32_t slot, server::LookupInDFlashOptions& o) override {
    if (slots() == 1) adapters_[slot]->lookup_policy(o);
  }
  double round_cost(uint32_t slot, uint32_t pos, uint32_t k) override {
    return slots() == 1 ? adapters_[slot]->round_cost(pos, k) : 0;
  }
  double verify_cost(uint32_t slot, uint32_t pos, uint32_t rows) override {
    return slots() == 1 ? adapters_[slot]->verify_cost(pos, rows) : 0;
  }
  uint32_t row_budget(uint32_t active) override {
    if (active <= 1 || !has_rows(e_)) return 0;   // the slot's own verify lists
    bool drafts = active <= mtp_active_max_;
    if constexpr (requires { Traits::one_draft_pass(e_, active); })
      drafts = drafts || (df_ && Traits::one_draft_pass(e_, active));
    return drafts ? step_rows(active) : active;
  }
  double row_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) override {
    if (planned()) return 0;   // every row drafts an even share of the step's rows; the planner cuts after the pass
    // Qwen4 beside the drafter verifies a step of several requests a row group at a time (tp past 4 requests two
    // groups, by slot, one after the other): the group's batched draft passes, then its 16-row list split by the drafts
    // (two requests 8 each, three one at 8, four 4 each), or two requests at 4 rows each an 8-row list, a group's lone
    // request its own verify - each at its measured ms; a draft past what the lists take costs infinity - the deal
    // gives the 8 rows of three to the request likeliest to keep its drafts, and two requests the 8-row list unless
    // their drafts pay for the 16.
    if constexpr (requires { Traits::row_price(e_, slots, ks); })
      if (df_) return served_price(slots, ks, {});
    if constexpr (Traits::kSpareRows) {   // Inkling's 8-row lists: the model's table (the plain step the unit)
      if (!live_) return 0;
      server::RowCost c = live_->row_cost(live_pos_);
      c.dflash = df_;
      return c.step(ks);
    }
    if (e_.max_rows() <= E::kMaxRows) return 0;   // the 8-row lists: the round-robin deal
    // The deal's cost table is the mode's (LiveCost::row_cost) when set, else Qwen3.8's.
    if (live_) return live_->row_cost(live_pos_).step(ks);
    return server::RowCost{df_}.step(ks);
  }
  bool prices_alone(uint32_t, uint32_t requests) override {
    if constexpr (requires { Traits::row_price_deals_alone(e_); })
      return calib_ && df_ && ways().is(Way::Cut, requests) && ways().is(Way::Alone, requests);
    return false;
  }
  bool drafts_in_full(uint32_t, uint32_t requests) override {
    return calib_ && df_ && ways().is(Way::Whole, requests) && ways().is(Way::Cut, requests);
  }
  // row_cost of a step whose draft pass has made `made` drafts a row and which verifies ks of them
  double cut_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks, const std::vector<uint32_t>& made) {
    if constexpr (requires { Traits::row_price(e_, slots, ks, made); })
      if (df_) return served_price(slots, ks, made);
    if constexpr (!Traits::kSpareRows && !requires { Traits::row_price(e_, slots, ks); })
      if (live_ && e_.max_rows() > E::kMaxRows) return live_->row_cost(live_pos_).step(ks, made);
    return row_cost(slots, ks);
  }
  // The confidence cut of a step of several rows beside the drafter: after the draft pass each row's drafts are kept
  // at the running product of their selector probabilities calibrated by position (server::DraftCalib from `seed`, the
  // model's drafter's measured rates, then the rows this engine verifies), and the step verifies the count of each
  // row's drafts with the most expected ids per cost of the step (cut_cost; server::deal_by_cost) - a row whose drafts
  // are unlikely to be kept verifies fewer, down to its pending id alone, where that makes the step's list cheaper. A
  // lone row's round takes its adapter's stop over the same seed (the one-request server's) with `lone`. A step of up
  // to `full` requests drafts each one's K before the cut (drafts_in_full), one of more than `most` verifies the drafts
  // it was dealt (ways).
  void set_draft_calib(const server::DraftCalib::SeedTable& seed, uint32_t full = 0, uint32_t most = UINT32_MAX,
                       bool lone = true) {
    calib_.emplace(seed, 100.0);
    cut_full_ = full;
    cut_most_ = most;
    ways_.reset();
    for (auto& a : adapters_) a->set_draft_stop(lone, seed);
  }
  // One planner decides what every round beside the drafter verifies (server/round_planner.h), as chains or draft trees, for
  // one row as for several: in place of the deal's prices, the stop and the cut.
  static constexpr bool kPlans = requires(E& e, const std::vector<PlannedRun>& r) { Traits::verify_planned(e, r); };
  // In rounds of up to `whole` rows each row drafts its whole block, past them what the scheduler deals it
  // (ways).
  void set_planner(server::RoundPlanner planner, uint32_t whole) requires kPlans {
    planner_.emplace(std::move(planner));
    whole_ = whole;
    ways_.reset();
  }
  E& engine() { return e_; }
  // The round costs the deal and the lone rows' stops price at (server::LiveCost: the model's table).
  void set_live_costs(server::LiveCost* live) {
    live_ = live;
    for (auto& a : adapters_) a->set_live_costs(live);
  }
  // lookup inside the drafter (the drafter's window), a lone row's and a batched row's alike
  uint32_t dflash_window() override { return adapters_[0]->dflash_window(); }
  uint32_t drafter_ring() override { return adapters_[0]->drafter_ring(); }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    for (const SpecRow& r : rows) state_saved(r.slot);
    if (!has_rows(e_) ||
        (rows.size() == 1 && !(one_row_round() && (rows[0].propose == nullptr || rows[0].dflash_lookup)))) {
      std::vector<std::vector<uint32_t>> out;
      out.reserve(rows.size());
      for (const SpecRow& r : rows) {
        ++lone_steps_;
        ways().beside();
        std::vector<uint32_t> run = lone_spec(r);
        redraw_lone(r.slot);
        out.push_back(std::move(run));
      }
      return out;
    }
    return batched(rows);
  }
  void truncate_to(uint32_t slot, uint32_t p) override {
    Pending& q = pending_.at(slot);
    if (!q.on) {
      on(slot).truncate_to(p);
      redraw_lone(slot);
      return;
    }
    if (p < q.pos + 1 || p > q.pos + q.j + 1)
      throw std::logic_error("SlotsEngine::truncate_to: pos " + std::to_string(p) + " is outside slot " +
                             std::to_string(slot) + "'s last run [" + std::to_string(q.pos + 1) + ", " +
                             std::to_string(q.pos + q.j + 1) + "]");
    const uint32_t m = p - q.pos - 1;
    q.on = false;
    draft_end();
    if constexpr (kBehind)
      if (q.made) {   // committed whole, ahead of the draft that follows it
        if (m == q.j) return;
        e_.select(slot);
        Traits::recommit(e_, *adapters_.at(slot), m, unbanned(slot, q.drafts[m], q.row_of(m), q.pos + m));
        return;
      }
    e_.select(slot);
    commit_run(slot, q, m, m < q.j ? unbanned(slot, q.drafts[m], q.row_of(m), q.pos + m) : q.next, false);
  }

  // EngineIface::redraw_banned per slot, where the slots' adapters redraw (PipelineEngineAdapterT): the slots share the
  // logits rows, so a masked request's pending id is redrawn at once where it is settled - after the prompt's last
  // chunk (Chunk::masked), a lone step or truncate_to (the adapter's own redraw_banned), and in a step of several rows
  // from its run's row of the step (unbanned) - before another slot's call rewrites the row. The scheduler's call
  // before each step only names the request's mask.
  bool redraws_banned() override { return adapters_[0]->redraws_banned(); }
  void redraw_banned(uint32_t slot, const server::Sampling& masked) override { masked_.at(slot) = &masked; }

  // Snapshots per slot: the slot's own adapter (its pending commit first).
  uint32_t block() override { return E::kBlock; }
  uint32_t restore_grid() override { return adapters_[0]->restore_grid(); }
  // The same for every slot, and asking commits nothing.
  size_t state_bytes() override { return adapters_[0]->state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return adapters_[0]->kv_bytes(n); }
  uint64_t kv_form() override { return adapters_[0]->kv_form(); }
  uint64_t drafter_key() override { return adapters_[0]->drafter_key(); }
  size_t head_bytes() override { return adapters_[0]->head_bytes(); }
  void load_head(uint32_t slot, const void* host, const server::Sampling& sampling, const server::Sampling* masked) override {
    EngineAdapter& a = on(slot);
    a.load_head(host);
    a.sample_first(sampling);   // as after the pass: the draw, then its redraw
    masked_.at(slot) = masked;
    if (masked) a.redraw_banned(*masked);
  }
  void save_state(uint32_t slot, void* host) override {
    if (beside_) {
      saving_ |= 1u << slot;
      state_saving_ |= 1u << slot;
    }
    ways().beside();
    on(slot).save_state(host);
  }
  void load_state(uint32_t slot, const void* host, uint32_t p) override {
    saved(slot);
    pending_.at(slot).on = false;
    masked_.at(slot) = nullptr;
    ways().beside();
    on(slot).load_state(host, p);
  }
  void save_kv(uint32_t slot, uint32_t b, uint32_t en, void* host) override {
    if (beside_) saving_ |= 1u << slot;
    ways().beside();
    on(slot).save_kv(b, en, host);
  }
  void load_kv(uint32_t slot, uint32_t b, uint32_t en, const void* host) override {
    saved(slot);
    ways().beside();
    on(slot).load_kv(b, en, host);
  }
  bool snap_beside(bool on) override {
    e_.snap_beside(on);
    beside_ = on;
    return true;
  }
  void snap_beside_wait() override {
    const uint32_t done = saving_;
    e_.snap_beside_wait();
    saving_ &= ~done;
    state_saving_ &= ~done;
  }
  bool snap_beside_done() override { return e_.snap_beside_done(); }

 private:
  bool beside_ = false;        // snap_beside
  std::atomic<uint32_t> saving_{0};   // the slots whose snapshot copies may still run, a bit each
  std::atomic<uint32_t> state_saving_{0};   // of them those whose state's may
  // Before a call that changes `slot`: its snapshot's copies have read it.
  void saved(uint32_t slot) {
    if (saving_ >> slot & 1) snap_beside_wait();
  }
  // Before a prompt call or a step of `slot`: it writes the state and K/V rows after the saved ones.
  void state_saved(uint32_t slot) {
    const uint32_t done = state_saving_;
    if (!(done >> slot & 1)) return;
    e_.snap_state_wait();
    state_saving_ &= ~done;
  }
  uint32_t pass_cap_ = 0;   // set_pass_cap: the next prefill()'s, then 0
  bool walking_ = false;    // a prompt call reads on over its snapshot points (Chunk::walk)
  // redraw_banned's settling points: the prompt's last chunk (its mask named from here on), a lone step's or
  // truncate_to's pending id (the slot's adapter, the slot selected), a batched run's id at row `row` of the step's
  // rows, drawn at position `at`.
  void redraw_first(const Chunk& c) {
    if (c.masked != nullptr) masked_.at(c.slot) = c.masked;
    if (c.last) redraw_lone(c.slot);
  }
  void redraw_lone(uint32_t slot) {
    if (masked_[slot] == nullptr) return;
    e_.select(slot);
    adapters_[slot]->redraw_banned(*masked_[slot]);
  }
  uint32_t unbanned(uint32_t slot, uint32_t id, uint32_t row, uint32_t at) {
    const server::Sampling* m = masked_[slot];
    if (m == nullptr || std::ranges::find(*m->banned, id) == m->banned->end()) return id;
    EngineAdapter& a = *adapters_[slot];
    float* p = host_->as<float>() + size_t(e_.max_rows()) * Traits::V;   // the p rows
    Traits::rows(e_, a, p, row, 1);
    return server::draw(server::filter_probs(p, vocab_used_, *m), server::Noise{Traits::key(a), at});
  }
  // step_spec's one row: its slot's own adapter, as the one-slot server.
  std::vector<uint32_t> lone_spec(const SpecRow& r) {
    EngineAdapter& a = on(r.slot);
    if (r.dflash_lookup) {   // lookup inside the drafter (ReplicaEngine's)
      if (r.lookup_cap != nullptr) {
        *r.lookup_cap = a.lookup_cap(*r.sampling);
        // the drafts the slot's verify takes, so the request's policy observes what was verified
        if constexpr (!Traits::kSpareRows) *r.lookup_cap = std::min({*r.lookup_cap, a.mtp_k(), e_.max_verify_k()});
      }
      auto run = a.step_drafts_or_many(*r.sampling, r.k, *r.propose);
      if (r.drafted != nullptr) *r.drafted = a.drafted(r.k);
      return run;
    }
    if (r.mtp_lookup && r.lookup_cap != nullptr) *r.lookup_cap = a.lookup_cap(*r.sampling);
    if (r.mtp_lookup)
      return a.step_drafts_or_confirmed(*r.sampling, r.k, *r.propose,
                                        r.choose ? *r.choose : server::EngineIface::DraftChoice{},
                                        r.confirm ? *r.confirm : server::EngineIface::LookupConfirm{});
    if (r.propose != nullptr) return a.step_drafts(*r.sampling, *r.propose);
    if (r.choose != nullptr) return a.step_chosen(*r.sampling, r.k, *r.choose);   // the per-step choice
    if (a.mtp_k() > 0) {
      auto run = a.step_many(*r.sampling, r.k);
      if (r.drafted != nullptr) *r.drafted = a.drafted(r.k);   // its stop rule's count
      return run;
    }
    return {a.step(*r.sampling)};
  }
    // A batched run's commit, deferred as EngineAdapter defers its own (truncate_to may keep fewer).
  struct Pending {
    bool on = false;
    bool made = false;   // the engine has the commit already (the draft behind the verify started from it)
    uint32_t pos = 0, j = 0, next = 0;
    uint32_t row = 0;   // the run's first row in the step's rows
    std::vector<uint32_t> drafts;
    std::vector<uint8_t> path;   // a draft tree's kept rows (empty: a chain's, 0 .. j)
    uint32_t row_of(uint32_t m) const { return row + (path.empty() ? m : path[m]); }   // the step's row of its m-th kept id
  };
  // The first j + 1 kept rows of a run committed, `next` its pending id then.
  void commit_run(uint32_t slot, const Pending& q, uint32_t j, uint32_t next, bool defer) {
    if constexpr (kPlans)
      if (!q.path.empty())
        return Traits::commit_path(e_, *adapters_.at(slot), {q.path.data(), size_t(j) + 1}, next, defer);
    Traits::commit(e_, *adapters_.at(slot), j, next, defer);
  }

  // The slot selected, its batched commit made (the adapter flushes its own at its next call).
  EngineAdapter& on(uint32_t slot) {
    if (walking_) return *adapters_.at(slot);   // a snapshot inside the running prompt call: its request is selected
    draft_end();
    std::erase_if(ahead_, [&](const Ahead& a) { return a.slot == slot; });
    EngineAdapter& a = *adapters_.at(slot);
    if constexpr (Traits::kCommitTogether) {   // the engine commits a row step's runs together (Inkling): every slot's
      for (uint32_t s = 0; s < e_.slots(); ++s) flush(s);
      // and commits a lone verify from its step scratch (the convolution rows, the drafter's taps), which this slot's
      // next call rewrites: every other slot's deferred lone commit first (this slot's stays for its truncate_to)
      for (uint32_t s = 0; s < e_.slots(); ++s)
        if (s != slot) flush_lone(s);
    } else   // Qwen's engines commit a lone verify from the request's own buffers and drafter session: another request's
             // calls leave them (dflash_pool_test P11, tp_slots_test D5, qwen4exp_pool_test P8, qwen4exp_dflash_seqs_test)
      flush(slot);
    e_.select(slot);
    return a;
  }
  void flush(uint32_t slot) {
    Pending& q = pending_.at(slot);
    if (!q.on) return;
    const common::RoundCommit commit_part;
    q.on = false;
    if (q.made) return;
    e_.select(slot);
    // beside a drafter: one rows projection for every slot
    commit_run(slot, q, q.j, q.next, /*defer=*/true);
  }
  // Slot `s`'s deferred lone commit, the slot selected only where it may have one: a select swaps all of a request's
  // lists on every card, and a step is to cost what its requests cost, not the slots the server has.
  void flush_lone(uint32_t s) {
    if constexpr (requires { adapters_[s]->has_pending(); })
      if (!adapters_[s]->has_pending()) return;
    e_.select(s);
    adapters_[s]->flush_commit();
  }
  void flush_all() {
    const common::RoundCommit commit_part;
    [[maybe_unused]] const auto together = [&] {   // every commit's reads for the next step (Qwen4's n-gram rows)
      if constexpr (requires { e_.reads_together(); }) return e_.reads_together();
      else return 0;
    }();
    for (uint32_t s = 0; s < e_.slots(); ++s) {
      flush(s);
      flush_lone(s);
    }
    e_.select(e_.slots() - 1);
  }

  // The next round's draft behind a step's verify (runtime/held_draft.h), where the engine has it: the requests it
  // drafts for, each from the position and pending id its step left. The next step takes a request's drafts where those
  // still hold and drafts nothing for one without: it joined the step, or its run was cut.
  static constexpr bool kBehind = requires(E& e, const std::vector<SlotDraft>& d) { Traits::draft_behind(e, d); };
  // A step of one row beside the drafter is the round of a step of several: a planner's, and where the engine's
  // verify_rows of one run - the request's own verify list - takes the draft behind it (Traits::kOneRow).
  bool one_row_round() const {
    if constexpr (requires { Traits::kOneRow; }) return df_;
    return planned();
  }
  struct Ahead {
    uint32_t slot, k, pos, anchor;
  };
  std::vector<Ahead> ahead_;
  const Ahead* ahead_of(uint32_t slot, uint32_t pos, uint32_t anchor) const {
    const auto a = std::ranges::find(ahead_, slot, &Ahead::slot);
    return a != ahead_.end() && a->pos == pos && a->anchor == anchor ? &*a : nullptr;
  }
  void draft_end() {
    if constexpr (kBehind) {
      try {
        e_.draft_end();
      } catch (...) {
        ahead_.clear();
        throw;
      }
    }
  }
  bool shut() const {
    if constexpr (kBehind) return e_.draft_shut();
    return false;
  }
  // Before a kernel runs on a card between a step's verify and its commits (a whole row's read, Traits::rows, runs beside
  // the draft that waits).
  void need_card() {
    if constexpr (kBehind)
      if (shut()) e_.draft_drop();
  }
  struct Held {   // a step that ends here with an error leaves no draft waiting on the cards
    SlotsEngineT& e;
    ~Held() {
      try {
        e.need_card();
      } catch (...) {   // the error that ended the step is the one thrown
      }
    }
  };
  // Asks for the draft behind the step's verify: every request that goes on, at the K its policy asked for this round
  // (one that asked for none drafts one, for the round it tries again; a drafter that always drafts its whole block, that
  // block; in planned rounds planned_k's) and deeper where that costs nothing (runtime::draft_deeper), within the lists' and
  // its context's. `keeps`: the drafts each row may keep now.
  std::vector<SlotDraft> ask_behind(const std::vector<SpecRow>& rows, const std::vector<uint32_t>& keeps,
                                    const std::vector<uint32_t>& ns) {
    std::vector<SlotDraft> next;
    if constexpr (kBehind) {
      std::vector<uint32_t> most;   // the drafts each of `next` can have
      std::vector<uint32_t> slots;
      bool drafting = false;
      for (const SpecRow& r : rows) {
        if (r.last) continue;
        slots.push_back(r.slot);
        drafting = drafting || r.k > 0;
      }
      if (slots.size() < (one_row_round() ? 1 : 2) || !drafting ||
          !ways().is(Way::Behind, uint32_t(slots.size()), ways_free_))
        return {};
      if (planned()) {   // asked once a round: the next step takes the answer
        uint64_t sum = 0;
        for (const uint32_t n : ns) sum += n;
        next_drafts_ = planner_->drafts(uint32_t(slots.size()), uint32_t(sum / ns.size()));
        if (!*next_drafts_) return {};
      }
      for (size_t i = 0; i < rows.size(); ++i) {
        const SpecRow& r = rows[i];
        EngineAdapter& a = *adapters_[r.slot];
        const uint32_t at = ns[i] + keeps[i] + 1, len = e_.slot_len(r.slot);   // the furthest its next round starts
        uint32_t deepest = std::min(a.mtp_k(), len > at + 1 ? len - at - 1 : 0);
        if constexpr (requires { Traits::row_k(e_, slots, 0u); })
          deepest = std::min(deepest, r.last ? 0 : Traits::row_k(e_, slots, r.slot));
        if (r.last || deepest == 0 || (!r.sampling->greedy && !Traits::samples(e_))) continue;
        const uint32_t want = requires { Traits::kWholeBlock; } ? deepest
                              : planned() ? planned_k(a, uint32_t(slots.size()), std::max(r.k, 1u)) : std::max(r.k, 1u);
        SlotDraft d{r.slot, std::min(want, deepest), 0.0f, 0};
        most.push_back(deepest);
        if (!r.sampling->greedy) {
          Traits::seed_key(a, *r.sampling);
          d.seed = Traits::key(a);
          d.temperature = server::dflash_temperature(*r.sampling);
        }
        next.push_back(d);
      }
      if constexpr (requires { Traits::draft_lists(e_, next); })
        runtime::draft_deeper(next, most, [&](const std::vector<SlotDraft>& d) { return Traits::draft_lists(e_, d); });
      if (next.empty() || !Traits::draft_behind(e_, next)) return {};
    }
    return next;
  }
  // Every run of `next` committed as the step kept it, and their draft started from there.
  void go_behind(const std::vector<SlotDraft>& next) {
    if constexpr (kBehind) {
      if (!e_.draft_shut()) return;
      [[maybe_unused]] const auto together = [&] {   // the n-gram reads the commits start: the cards first
        if constexpr (requires { e_.reads_together(); }) return e_.reads_together();
        else return 0;
      }();
      const common::RoundCommit commit_part;
      for (const SlotDraft& d : next) {
        Pending& q = pending_[d.slot];
        e_.select(d.slot);
        commit_run(d.slot, q, q.j, q.next, /*defer=*/true);
        q.made = true;
        ahead_.push_back({d.slot, d.k, q.pos + q.j + 1, q.next});
      }
      e_.draft_go();
    }
  }

  // One batched iteration over several rows (the class comment). Returns per row its pending id and the kept drafts.
  std::vector<std::vector<uint32_t>> batched(const std::vector<SpecRow>& rows) {
    if constexpr (Traits::kMtp)
      if (!df_) return batched_mtp(rows);
    if constexpr (kPlans)
      if (planned()) return batched_planned(rows);
    return batched_dflash(rows);
  }
  bool planned() const { return df_ && planner_; }
  // A row step's candidate rows read once for its sampled rows that take them (server::top_rows_usable): the step's
  // rows [lo, lo + n) from the first such row to the last, `w` wide; w 0: none read (no such row, or the engine reads
  // each request's own - Traits::rows_top false or absent).
  struct StepTop {
    std::vector<uint32_t> ids;
    std::vector<float> logits;
    uint32_t lo = 0, n = 0, w = 0, cover = 0;
  };
  // Before a row step's verify: whether its submission reads the candidates too (E::rows_top), for step_top.
  void expect_top(const std::vector<SpecRow>& rows) {
    if constexpr (requires { e_.rows_top(true); E::kTopLogits; })
      e_.rows_top(std::ranges::any_of(rows, [](const SpecRow& r) {
        return !r.sampling->greedy && server::top_rows_usable(*r.sampling, E::kTopLogits);
      }));
  }
  StepTop step_top(const std::vector<SpecRow>& rows, const std::vector<typename Traits::Run>& runs) {
    std::vector<uint32_t> n;
    for (const auto& r : runs) n.push_back(r.k + 1);
    return step_top(rows, n);
  }
  // `n`: each run's rows
  StepTop step_top(const std::vector<SpecRow>& rows, const std::vector<uint32_t>& n) {
    StepTop t;
    if constexpr (requires(E& e, uint32_t* i, float* l) {
                    Traits::rows_top(e, i, l, 0u, 0u);
                    e.top_logits_width(0u);
                    E::kTopLogits;
                  }) {
      const uint32_t w = e_.top_logits_width(vocab_used_);
      uint32_t r0 = 0, lo = 0, hi = 0;
      for (size_t i = 0; i < rows.size(); ++i) {
        if (!rows[i].sampling->greedy && server::top_rows_usable(*rows[i].sampling, E::kTopLogits)) {
          if (hi == 0) lo = r0;
          hi = r0 + n[i];
        }
        r0 += n[i];
      }
      if (w == 0 || hi == 0) return t;
      t.ids.resize(size_t(hi - lo) * w);
      t.logits.resize(t.ids.size());
      if constexpr (kBehind)
        if (!e_.rows_top_read()) need_card();
      if (!Traits::rows_top(e_, t.ids.data(), t.logits.data(), lo, hi - lo)) return {};
      t.lo = lo, t.n = hi - lo, t.w = w, t.cover = E::kTopLogits;
    }
    return t;
  }
  // A sampled row's p after a row step's verify (its k drafts' k + 1 rows at r0, a plain row's one): its rows of the
  // step's candidate read (step_top), else the request's candidate rows where its adapter reads them
  // (PipelineEngineAdapterT::read_top / EngineAdapter::read_top on the selected slot's rows of the step, Inkling's
  // read_top at the step's row r0), else the whole rows into p_host. On candidates under a penalty a row they cannot
  // decide is read whole alone (step_row).
  std::optional<server::TopRows> row_p(EngineAdapter& a, uint32_t slot, const server::Sampling& s, float* p_host,
                                       uint32_t r0, uint32_t k, const StepTop& st) {
    if (st.w != 0 && r0 >= st.lo && r0 + k + 1 <= st.lo + st.n && server::top_rows_usable(s, st.cover))
      return server::TopRows{st.ids.data() + size_t(r0 - st.lo) * st.w, st.logits.data() + size_t(r0 - st.lo) * st.w,
                             st.w, st.cover};
    if (shut()) {   // the candidates' kernels would stop the draft that waits
      Traits::rows(e_, a, p_host, r0, k + 1);
      return std::nullopt;
    }
    if constexpr (requires { a.read_top(s, k, r0); }) {
      if (std::optional<server::TopRows> top = a.read_top(s, k + 1, r0)) return top;
    } else {
      e_.select(slot);
      if (std::optional<server::TopRows> top = a.read_top(s, k + 1)) return top;
    }
    Traits::rows(e_, a, p_host, r0, k + 1);
    return std::nullopt;
  }
  // Row i of a run at the step's row r0, whole into p_host's row i (server::WholeRow).
  auto step_row(EngineAdapter& a, float* p_host, uint32_t r0) {
    return [this, &a, p_host, r0](uint32_t i) {
      float* row = p_host + size_t(i) * Traits::V;
      Traits::rows(e_, a, row, r0 + i, 1);
      return static_cast<const float*>(row);
    };
  }

  // The MTP head's (and prompt lookup's) batched iteration - Qwen3.8's engines.
  std::vector<std::vector<uint32_t>> batched_mtp(const std::vector<SpecRow>& rows) {
    ++batched_steps_;
    flush_all();   // every slot committed: the row lists' saved rows are rewritten below
    constexpr size_t V = model::Qwen35::kVocab;
    float* q_host = host_->as<float>();
    float* p_host = q_host + e_.max_rows() * V;
    std::vector<typename Traits::Run> runs;
    std::vector<std::vector<uint32_t>> drafts(rows.size());
    std::vector<uint32_t> xs(rows.size()), ks(rows.size(), 0), ns(rows.size());   // ns: each pending id's position
    std::vector<size_t> q_row(rows.size(), 0);   // each sampled MTP row's first q row in q_host
    size_t q_used = 0;
    std::vector<size_t> mtp;                     // the rows the MTP head drafts for
    std::vector<bool> looked(rows.size(), false);   // the rows verifying the request's own drafts
    // Lookup inside MTP: a row the proposer answers verifies the lookup drafts whatever K its MTP policy chose (as the
    // lone row's EngineAdapter::lookup_run), within the rows the step's budget leaves - its K, then the rows the
    // scheduler's deal left unused.
    const auto confirmed_store = [&](size_t i, std::vector<uint32_t> candidate, const std::vector<uint32_t>& head) {
      if (candidate[0] != head[0] || candidate[1] != head[1]) return false;
      rows[i].confirm->confirmed();
      looked[i] = true;
      ks[i] = static_cast<uint32_t>(candidate.size());
      drafts[i] = std::move(candidate);
      for (uint32_t t = 0; t < drafts[i].size(); ++t) Traits::set_draft(e_, t, drafts[i][t]);
      return true;
    };
    uint32_t spare = E::kMaxRows;
    for (const SpecRow& r : rows) spare = spare > r.k + 1 ? spare - (r.k + 1) : 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      e_.select(r.slot);
      xs[i] = Traits::pending(e_);
      ns[i] = a.pos();
      std::vector<uint32_t> d;
      if (r.propose != nullptr) d = (*r.propose)(xs[i]);
      if (r.propose != nullptr && (!r.mtp_lookup || !d.empty())) {   // prompt lookup: the request's own drafts
        looked[i] = true;
        ks[i] = std::min<uint32_t>({static_cast<uint32_t>(d.size()), E::kMaxDraft, e_.max_verify_k()});
        if (r.mtp_lookup && ks[i] > r.k) {
          // (the scheduler took the pages of r.k: a deeper run takes its own, or keeps to r.k where none is free)
          uint32_t extra = std::min(ks[i] - r.k, spare);
          if (extra > 0 && !take_pages(r.slot, ns[i] + r.k + extra + 1)) extra = 0;
          ks[i] = r.k + extra;
          spare -= extra;
        }
        drafts[i].assign(d.begin(), d.begin() + ks[i]);
        for (uint32_t t = 0; t < ks[i]; ++t) Traits::set_draft(e_, t, drafts[i][t]);
      } else if (a.mtp_k() > 0) {
        ks[i] = std::min({r.k, a.mtp_k(), e_.max_verify_k()});
        if (ks[i] > 0) {
          if (!r.sampling->greedy && ks[i] >= 2 && r.confirm && r.confirm->store_candidate) {
            auto candidate = r.confirm->store_candidate(ks[i]);
            if (!candidate.empty()) {
              // Select the proposal before drawing from q, so the sampled head's fallback still uses all q draws.
              e_.draft(2);
              if (confirmed_store(i, std::move(candidate), e_.draft_ids())) continue;
            }
          }
          mtp.push_back(i);
          if (!r.sampling->greedy) {
            a.seed_key(*r.sampling);
            q_row[i] = q_used;
            q_used += ks[i];
          }
        }
      }
    }
    // The MTP drafts: two or more rows drafting - ONE draft_rows step per draft index (the head and lm_head read once
    // for all of them; every row drafts the deepest K and keeps its own); one row - its slot's own draft lists. A
    // sampled row draws its own k drafts with its own key (the extra ones keep the argmax: no draw).
    uint32_t deepest = 0;
    for (size_t i : mtp) deepest = std::max(deepest, ks[i]);
    for (size_t i : mtp) {   // every row needs room and pages for the deepest K
      e_.select(rows[i].slot);
      if (deepest > 0 && (e_.max_verify_k() < deepest || !take_pages(rows[i].slot, ns[i] + deepest))) deepest = 0;
    }
    // The repetition penalty's tail for a sampled draft: the row's pending id and the drafts it has drawn so far.
    std::vector<std::vector<uint32_t>> hist(rows.size());
    for (size_t i : mtp) hist[i] = {xs[i]};
    // A sampled row's draft rows as candidates (512 B a draft instead of ~1 MB) where its p rows are read so too
    // (row_p: the adapter's read_top rule): row q_row[i] + t of q_ids / q_logits, `wq` wide.
    const uint32_t wq = e_.top_logits_width(vocab_used_);
    std::vector<uint32_t> q_ids(q_used * wq);
    std::vector<float> q_logits(q_used * wq);
    const auto q_top = [&](size_t i) { return wq != 0 && server::top_rows_usable(*rows[i].sampling, E::kTopLogits); };
    const auto tq = [&](size_t i) {
      return server::TopRows{q_ids.data() + q_row[i] * wq, q_logits.data() + q_row[i] * wq, wq, E::kTopLogits};
    };
    // `read` fills the draft's logits row into the host row given, `read_top` its candidates into the ids and logits
    auto sample_q = [&](size_t i, uint32_t t, std::function_ref<void(EngineAdapter&, float*)> read,
                        std::function_ref<void(uint32_t*, float*)> read_top) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      float* q = q_host + (q_row[i] + t) * V;
      if (q_top(i)) {
        read_top(q_ids.data() + (q_row[i] + t) * wq, q_logits.data() + (q_row[i] + t) * wq);
        const auto head_row = [&](uint32_t) {   // the head's row whole where its candidates cannot decide it
          read(a, q);
          return static_cast<const float*>(q);
        };
        hist[i].push_back(
            server::sample_draft(tq(i), t, vocab_used_, *r.sampling, a.noise(ns[i]), hist[i], head_row));
        return hist[i].back();
      }
      read(a, q);
      hist[i].push_back(server::sample_draft(q, vocab_used_, *r.sampling, a.noise(ns[i] + t), hist[i]));
      return hist[i].back();
    };
    // the most requests one draft_rows call takes (an engine with row groups: a group's lists each)
    const size_t most = [&] {
      if constexpr (requires { e_.draft_rows_most(); })
        return size_t(e_.draft_rows_most());
      else
        return size_t(E::kMaxDraftRows);
    }();
    if (mtp.size() >= 2 && deepest > 0 && mtp.size() <= most) {
      std::vector<typename Traits::Run> dr;
      for (size_t i : mtp) dr.push_back({rows[i].slot, ks[i]});
      e_.draft_rows(dr, [&](size_t m, uint32_t t, uint32_t argmax) {
        const size_t i = mtp[m];
        if (rows[i].sampling->greedy || t >= ks[i]) return argmax;
        return sample_q(i, t, [&](EngineAdapter& a, float* q) { Traits::draft_row(e_, a, q, uint32_t(m)); },
                        [&](uint32_t* id, float* lg) { Traits::draft_row_top(e_, id, lg, uint32_t(m)); });
      });
    } else {
      for (size_t i : mtp) {
        e_.select(rows[i].slot);
        if (rows[i].sampling->greedy)
          e_.draft(ks[i]);
        else
          e_.draft(ks[i], [&](uint32_t t) {
            return sample_q(i, t, [&](EngineAdapter& a, float* q) { Traits::draft(e_, a, q, t); },
                            [&](uint32_t* id, float* lg) { Traits::draft_top(e_, id, lg, t); });
          });
      }
    }
    for (size_t i : mtp) {
      e_.select(rows[i].slot);
      drafts[i] = e_.draft_ids();
      const SpecRow& r = rows[i];
      if (r.sampling->greedy && ks[i] >= 2 && r.confirm && r.confirm->store_candidate) {
        auto candidate = r.confirm->store_candidate(ks[i]);
        if (!candidate.empty()) confirmed_store(i, std::move(candidate), drafts[i]);
      }
    }
    for (const auto& [row, k] : std::views::zip(rows, ks)) {
      ++adapters_.at(row.slot)->mtp_iters_at_k[k];
      runs.push_back({row.slot, k});
      live_pos_ = std::max(live_pos_, e_.pos());
    }
    expect_top(rows);
    e_.verify_rows(runs);
    const uint32_t* ids = e_.rows_ids();
    const StepTop st = step_top(rows, runs);
    common::round_accept();
    std::vector<std::vector<uint32_t>> out(rows.size());
    uint32_t r0 = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      const uint32_t k = runs[i].k;
      server::AcceptResult acc{};
      if (r.sampling->greedy) {
        acc = server::accept_greedy(ids + r0, drafts[i].data(), k);
      } else {
        a.seed_key(*r.sampling);
        std::vector<uint32_t> history{xs[i]};   // the penalty's tail: the pending id, then the drafts
        history.insert(history.end(), drafts[i].begin(), drafts[i].begin() + k);
        const std::optional<server::TopRows> top = row_p(a, r.slot, *r.sampling, p_host, r0, k, st);
        // every row's drafts (the head's, the lookup's) kept by the target's own draws at the rows (a k of 0: the
        // plain step's draw)
        acc = top ? server::accept_sampled(*top, drafts[i].data(), k, vocab_used_, *r.sampling, a.noise(ns[i]),
                                           history, step_row(a, p_host, r0))
                  : server::accept_sampled(p_host, drafts[i].data(), k, vocab_used_, V, *r.sampling, a.noise(ns[i]),
                                           history);
      }
      Pending& pd = pending_[r.slot];
      pd.on = true;
      pd.made = false;
      e_.select(r.slot);
      pd.pos = ns[i];   // not the engine's own: a request verified by its own list has moved past every row of that list
      pd.j = acc.accepted;
      pd.row = r0;
      pd.next = unbanned(r.slot, acc.next_token, r0 + acc.accepted, pd.pos + acc.accepted);
      pd.drafts = drafts[i];
      pd.path.clear();
      if (k > 0) {
        ++a.mtp_iters;
        a.mtp_drafted += k;
        a.mtp_accepted += acc.accepted;
      }
      out[i].push_back(xs[i]);
      out[i].insert(out[i].end(), drafts[i].begin(), drafts[i].begin() + acc.accepted);
      a.gen_tokens_ += static_cast<uint32_t>(out[i].size());
      r0 += k + 1;
    }
    return out;
  }

  // the class comment's DFlash step of several rows (and Inkling's plain one: no row drafts). A row whose request's
  // lookup inside the drafter answers verifies the lookup's drafts instead of drafting (dflash_window).
  std::vector<std::vector<uint32_t>> batched_dflash(const std::vector<SpecRow>& rows) {
    ++batched_steps_;
    draft_end();   // the drafts made ahead of this step, where its requests took them (ahead_of)
    flush_all();
    constexpr size_t V = Traits::V;
    float* p_host = host_->as<float>() + e_.max_rows() * V;
    std::vector<typename Traits::Run> runs;
    std::vector<SlotDraft> draft;
    std::vector<uint32_t> anchors;   // each drafting row's pending id, in `draft`'s order
    std::vector<uint32_t> xs(rows.size()), ns(rows.size());   // ns: each pending id's position
    std::vector<float> temps(rows.size(), 0.0f);
    std::vector<std::vector<uint32_t>> drafts(rows.size());
    std::vector<bool> looked(rows.size(), false);   // the row verifies its request's lookup drafts
    std::vector<uint32_t> slots;                    // each row's request
    for (const SpecRow& r : rows) slots.push_back(r.slot);
    // A row the lookup answers verifies its drafts within the step's rows: its K (the deal gives a request inside a
    // lookup run the drafts that run keeps), then on Inkling's lists the rows the deal left unused.
    uint32_t spare = Traits::kSpareRows ? step_rows(uint32_t(rows.size())) : 0;
    for (const SpecRow& r : rows) spare = spare > r.k + 1 ? spare - (r.k + 1) : 0;
    bool ahead = false;   // the step's drafts are made
    for (size_t i = 0; i < rows.size(); ++i) {
      e_.select(rows[i].slot);
      xs[i] = Traits::pending(e_, *adapters_.at(rows[i].slot), *rows[i].sampling);
      ns[i] = adapters_[rows[i].slot]->pos();
      ahead = ahead || (rows[i].k > 0 && ahead_of(rows[i].slot, ns[i], xs[i]));
    }
    if constexpr (requires { Traits::ways_free(e_, 0u); }) {   // a round whose rows' bits depend on its list: the tables'
      ways_free_ = Traits::ways_free(e_, std::ranges::max(ns));
      if (!ways_free_) ways().beside();
    }
    for (size_t i = 0; i < rows.size(); ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      e_.select(r.slot);
      uint32_t kmax = e_.max_verify_k();
      if constexpr (requires { Traits::row_k(e_, slots, 0u); })   // the row lists' drafts this run of the step takes
        kmax = std::min(kmax, Traits::row_k(e_, slots, r.slot));
      uint32_t k = std::min({r.k, a.mtp_k(), kmax});
      if (r.dflash_lookup && r.propose != nullptr) {
        if (r.lookup_cap != nullptr) {
          *r.lookup_cap = a.lookup_cap(*r.sampling);
          // what the verify checks, so the request's policy observes that
          if constexpr (!Traits::kSpareRows) *r.lookup_cap = std::min({*r.lookup_cap, r.k, kmax});
        }
        std::vector<uint32_t> d = (*r.propose)(xs[i]);
        const uint32_t extra = d.size() > r.k ? std::min(uint32_t(d.size()) - r.k, spare) : 0;
        if (!d.empty()) {
          looked[i] = true;
          spare -= extra;
          d.resize(std::min<size_t>({d.size(), size_t(r.k) + extra, kmax}));
          k = uint32_t(d.size());
          if constexpr (requires { Traits::set_draft(e_, 0u, 0u); })
            for (uint32_t t = 0; t < k; ++t) Traits::set_draft(e_, t, d[t]);
          drafts[i] = std::move(d);
        }
      }
      if (!looked[i] && !r.sampling->greedy && !Traits::samples(e_)) k = 0;
      if (!looked[i] && ahead) {
        const Ahead* made = ahead_of(r.slot, ns[i], xs[i]);
        k = made ? std::min(k, made->k) : 0;
      }
      if ((Traits::kSpareRows || ahead) && r.drafted != nullptr) *r.drafted = k;
      runs.push_back({r.slot, k});
      if (!looked[i]) Traits::count_k(a, k);
      if (k == 0 || looked[i]) continue;
      SlotDraft d{r.slot, k, 0.0f, 0};
      if (!r.sampling->greedy) {   // step_dflash's keying: the request's own key
        Traits::seed_key(a, *r.sampling);
        d.seed = Traits::key(a);
        d.temperature = temps[i] = server::dflash_temperature(*r.sampling);
      }
      if (ahead) continue;
      draft.push_back(d);
      anchors.push_back(xs[i]);
    }
    ahead_.clear();
    if (!draft.empty()) {
      const Clock::time_point t = Clock::now();
      Traits::draft_rows(e_, draft, anchors);
      if constexpr (requires { Traits::row_price(e_, slots, slots, slots); }) {
        std::vector<uint32_t> made;
        for (const auto& r : runs) made.push_back(r.k);
        price_timed(server::Step::SharedDraft, slots, made, made, ms_since(t));
      }
    }
    for (size_t i = 0; i < rows.size(); ++i)
      if (runs[i].k > 0 && !looked[i]) {
        const runtime::dflash::DFlashDraftOut& o = Traits::readback(e_, rows[i].slot);
        drafts[i].assign(o.ids, o.ids + runs[i].k);
      }
    std::vector<std::array<float, server::DraftCalib::kPositions>> p(rows.size());
    const bool cut = calib_ && ways().is(Way::Cut, uint32_t(rows.size())) && (ahead || !draft.empty()) &&
                     !(Traits::kSpareRows && std::ranges::any_of(looked, [](bool b) { return b; })) &&
                     row_cost(slots, std::vector<uint32_t>(rows.size(), 0)) > 0;
    if (cut) {   // the confidence cut (set_draft_calib)
      std::vector<std::vector<double>> kept(rows.size());
      std::vector<uint32_t> want(rows.size()), least(rows.size());
      std::vector<uint32_t> made(rows.size(), 0);   // the draft pass's
      uint32_t budget = 0;
      for (size_t i = 0; i < rows.size(); ++i) {
        if (!looked[i]) made[i] = runs[i].k;
        want[i] = std::min(runs[i].k, server::DraftCalib::kPositions);
        budget += want[i] + 1;
        least[i] = std::min(rows[i].least, want[i]);
        if (want[i] == 0) continue;
        double s = 1.0;
        if (looked[i]) {   // the lookup's drafts at the rate its request keeps them
          for (uint32_t j = 0; j < want[i]; ++j) kept[i].push_back(s *= rows[i].lookup_alpha);
          continue;
        }
        const runtime::dflash::DFlashDraftOut& o = Traits::readback(e_, rows[i].slot);
        for (uint32_t j = 0; j < want[i]; ++j) {
          p[i][j] = float(server::dflash_q(o.cand_row(j), o.scores_row(j), runtime::dflash::DFlashDraftOut::kTopK,
                                           temps[i] > 0 ? temps[i] : 1.0f)
                              .prob(o.id(j)));
          kept[i].push_back(s *= calib_->rate(j, p[i][j]));
        }
      }
      const std::vector<uint32_t> ks =
          server::deal_by_cost(kept, want, budget, [&](const std::vector<uint32_t>& x) { return cut_cost(slots, x, made); }, least);
      for (size_t i = 0; i < rows.size(); ++i) {
        runs[i].k = ks[i];
        drafts[i].resize(ks[i]);
        if (rows[i].drafted != nullptr) *rows[i].drafted = ks[i];
        if (looked[i] && rows[i].proposed != nullptr) *rows[i].proposed = ks[i];
      }
    }
    expect_top(rows);
    std::vector<uint32_t> keeps;
    for (const auto& r : runs) keeps.push_back(r.k);
    const std::vector<SlotDraft> next = ask_behind(rows, keeps, ns);
    const Held held{*this};
    const Clock::time_point verify = Clock::now();
    const uint32_t* ids = Traits::verify_rows(e_, runs, xs, drafts);
    if constexpr (requires { Traits::row_price(e_, slots, slots, slots); })
      if (df_) price_timed(server::Step::Chain, slots, keeps, {}, ms_since(verify));
    const StepTop st = step_top(rows, runs);
    common::round_accept();
    std::vector<std::vector<uint32_t>> out(rows.size());
    uint32_t r0 = 0, wrote = 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      const uint32_t k = runs[i].k;
      server::AcceptResult acc{};
      if (r.sampling->greedy) {
        acc = server::accept_greedy(ids + r0, drafts[i].data(), k);
      } else {
        Traits::seed_key(a, *r.sampling);
        std::vector<uint32_t> history{xs[i]};   // the penalty's tail: the pending id, then the drafts
        history.insert(history.end(), drafts[i].begin(), drafts[i].begin() + k);
        const std::optional<server::TopRows> top = row_p(a, r.slot, *r.sampling, p_host, r0, k, st);
        // the walk's drafts or the lookup's, kept by the target's own draws at the rows (a k of 0: a plain step's)
        const server::Noise n{Traits::key(a), ns[i]};
        acc = top ? server::accept_sampled(*top, drafts[i].data(), k, vocab_used_, *r.sampling, n, history,
                                           step_row(a, p_host, r0))
                  : server::accept_sampled(p_host, drafts[i].data(), k, vocab_used_, V, *r.sampling, n, history);
      }
      if (cut && !looked[i])   // the drafter's verified drafts up to the first rejection
        for (uint32_t j = 0; j < k && j <= acc.accepted; ++j) calib_->observe(j, p[i][j], j < acc.accepted);
      Pending& pd = pending_[r.slot];
      pd.on = true;
      pd.made = false;
      e_.select(r.slot);
      pd.pos = ns[i];   // not the engine's own: a request verified by its own list has moved past every row of that list
      pd.j = acc.accepted;
      pd.row = r0;
      pd.next = unbanned(r.slot, acc.next_token, r0 + acc.accepted, pd.pos + acc.accepted);
      pd.drafts = drafts[i];
      pd.path.clear();
      out[i].push_back(xs[i]);
      out[i].insert(out[i].end(), drafts[i].begin(), drafts[i].begin() + acc.accepted);
      uint32_t made = k;
      if constexpr (requires { a.lk_iters_; })
        if (looked[i]) {   // counted apart, as the adapter's own lookup round (Inkling's counts every round alike)
          ++a.lk_iters_;
          a.lk_drafted_ += k;
          a.lk_accepted_ += acc.accepted;
          a.lk_ids_ += out[i].size();
          made = 0;
        }
      Traits::count(a, made, acc.accepted, uint32_t(out[i].size()));
      wrote += uint32_t(out[i].size());
      r0 += k + 1;
    }
    go_behind(next);
    ways().wrote(uint32_t(rows.size()), wrote);
    return out;
  }

  // The drafter's round under a planner: every row's deepest drafts, made behind the last step or now, then of all of them
  // the rows the planner picks, chains or trees, in one step; a row whose request repeats earlier text brings that text.
  std::vector<std::vector<uint32_t>> batched_planned(const std::vector<SpecRow>& rows) {
    using server::Step;
    ++batched_steps_;
    const Clock::time_point begun = Clock::now();
    draft_end();   // the drafts made ahead of this step, where its requests took them (ahead_of)
    const std::optional<bool> asked = std::exchange(next_drafts_, std::nullopt);
    flush_all();
    const uint32_t N = uint32_t(rows.size()), max_rows = e_.max_rows();
    std::vector<uint32_t> slots, xs(N), ns(N), ks(N, 0);   // ns: each pending id's position; ks: its drafts to come
    bool wants = false, ahead = false;   // ahead: the step's drafts are made
    uint64_t sum = 0;
    for (uint32_t i = 0; i < N; ++i) {
      const SpecRow& r = rows[i];
      slots.push_back(r.slot);
      e_.select(r.slot);
      xs[i] = Traits::pending(e_, *adapters_.at(r.slot), *r.sampling);
      ns[i] = adapters_[r.slot]->pos();
      sum += ns[i];
      wants = wants || r.k > 0;
      ahead = ahead || (r.k > 0 && ahead_of(r.slot, ns[i], xs[i]));
    }
    const uint32_t depth = uint32_t(sum / N);
    const bool drafts = wants && (asked ? *asked : planner_->drafts(N, depth));
    server::DraftRound round(*planner_, slots);
    std::vector<bool> looked(N, false);   // the row verifies its request's own earlier text
    std::vector<SlotDraft> draft;
    std::vector<uint32_t> anchors;
    std::vector<float> temps(N, 0.0f);
    const uint32_t deepest = Traits::takes_trees(e_, E::kTreeRows) ? E::kTreeRows - 1 : e_.max_draft();
    uint32_t spare = max_rows - std::min(N, max_rows);
    for (const SpecRow& r : rows) spare -= std::min(spare, r.k);
    for (uint32_t i = 0; i < N; ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      e_.select(r.slot);
      const uint32_t len = e_.slot_len(r.slot);
      if (r.dflash_lookup && r.propose != nullptr) {
        const uint32_t most = std::min({deepest, r.k + spare, len > ns[i] + 1 ? len - ns[i] - 1 : 0u});
        if (r.lookup_cap != nullptr) *r.lookup_cap = most;
        std::vector<uint32_t> d = (*r.propose)(xs[i]);
        uint32_t n = std::min(uint32_t(d.size()), most);
        if (n > r.k && !take_pages(r.slot, ns[i] + n + 1)) n = r.k;   // (the scheduler took the pages of r.k)
        if (!d.empty()) {
          looked[i] = true;
          spare -= n > r.k ? n - r.k : 0;
          round.given(i, {d.data(), n}, r.lookup_alpha);
          continue;
        }
      }
      if (!drafts || (!r.sampling->greedy && !Traits::samples(e_))) continue;
      ks[i] = std::min(planned_k(a, N, r.k), e_.max_verify_k());
      if (ks[i] > r.k && !take_pages(r.slot, ns[i] + ks[i] + 1)) ks[i] = r.k;   // (the scheduler took the pages of r.k)
      if (ahead) {   // one without drafts made ahead joined the step or had its run cut: none this once
        const Ahead* made = ahead_of(r.slot, ns[i], xs[i]);
        ks[i] = made ? std::min(ks[i], made->k) : 0;
      }
      if (ks[i] == 0) continue;
      SlotDraft d{r.slot, ks[i], 0.0f, 0};
      if (!r.sampling->greedy) {
        Traits::seed_key(a, *r.sampling);
        d.seed = Traits::key(a);
        d.temperature = temps[i] = server::dflash_temperature(*r.sampling);
      }
      if (ahead) continue;
      draft.push_back(d);
      anchors.push_back(xs[i]);
    }
    ahead_.clear();
    if (!draft.empty()) {
      const Clock::time_point t = Clock::now();
      Traits::draft_rows(e_, draft, anchors);
      uint32_t n = 0;
      for (const SlotDraft& d : draft) n += d.k + 1;
      planner_->costs.timed(draft.size() == 1 ? Step::Draft : Step::SharedDraft,
                            draft.size() == 1 ? 1 : std::max(16u, std::bit_ceil(n)), N, depth, ms_since(t));
    }
    bool drafted = false;
    for (uint32_t i = 0; i < N; ++i) {
      if (ks[i] == 0) continue;
      drafted = true;
      const uint32_t s = rows[i].slot, room = std::min(E::kTreeRows - 1, e_.slot_len(s) - ns[i] - 1);
      round.drafted(i, Traits::readback(e_, s), Traits::pairs(e_, s), ks[i], tree_room(e_, s, ns[i], ks[i], room),
                    temps[i], server::Noise{Traits::key(*adapters_[s]), ns[i]});
    }
    const Clock::time_point made = Clock::now();
    round.plan(max_rows, depth, ms_between(begun, made));
    const bool trees = round.trees();
    std::vector<PlannedRun> runs;
    std::vector<uint32_t> n(N), keeps(N);   // each run's rows, and the drafts it may keep
    for (uint32_t i = 0; i < N; ++i) {
      runs.push_back({slots[i], round.ids(i, xs[i]), trees ? round.parent(i) : std::vector<uint8_t>{}});
      n[i] = round.rows(i);
      keeps[i] = round.depth(i);
      if (looked[i] && rows[i].proposed != nullptr) *rows[i].proposed = keeps[i];
      if (rows[i].drafted != nullptr) *rows[i].drafted = keeps[i];
      if (!looked[i]) Traits::count_k(*adapters_[slots[i]], keeps[i]);
    }
    expect_top(rows);
    if constexpr (requires { e_.greedy_head(true); })   // where no row is read but its best id
      e_.greedy_head(N == 1 && rows[0].sampling->greedy && masked_[slots[0]] == nullptr);
    const std::vector<SlotDraft> next = ask_behind(rows, keeps, ns);
    const Held held{*this};
    const Clock::time_point verify = Clock::now();
    const uint32_t* ids = Traits::verify_planned(e_, runs);
    planner_->costs.timed(round.step(), round.list(), N, depth, ms_since(verify));
    const StepTop st = step_top(rows, n);
    common::round_accept();
    float* const p_host = host_->as<float>();   // [max_rows][V]: a tree's rows are more than the p rows' kMaxRows
    std::vector<std::vector<uint32_t>> out(N);
    uint32_t r0 = 0, wrote = 0;
    for (uint32_t i = 0; i < N; ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      const runtime::DraftTree& t = round.tree(i);
      server::TreeAcceptResult acc;
      if (r.sampling->greedy) {
        acc.path = runtime::tree_accept(t, ids + r0);
        acc.next_token = ids[r0 + acc.path.back()];
      } else {
        Traits::seed_key(a, *r.sampling);
        const server::Noise noise{Traits::key(a), ns[i]};
        const std::optional<server::TopRows> top = row_p(a, r.slot, *r.sampling, p_host, r0, n[i] - 1, st);
        acc = top ? server::accept_sampled_tree(*top, t.rows, t.parent, t.id, vocab_used_, *r.sampling, noise, xs[i],
                                                step_row(a, p_host, r0))
                  : server::accept_sampled_tree(p_host, t.rows, t.parent, t.id, vocab_used_, Traits::V, *r.sampling, noise,
                                                xs[i]);
      }
      Pending& pd = pending_[r.slot];
      pd.on = true;
      pd.made = false;
      pd.pos = ns[i];   // not the engine's own: a request verified by its own list has moved past every row of that list
      pd.row = r0;
      pd.drafts = round.kept(i, acc.path);
      pd.j = uint32_t(pd.drafts.size());
      pd.path = trees ? acc.path : std::vector<uint8_t>{};
      e_.select(r.slot);
      pd.next = unbanned(r.slot, acc.next_token, pd.row_of(pd.j), pd.pos + pd.j);
      out[i].push_back(xs[i]);
      out[i].insert(out[i].end(), pd.drafts.begin(), pd.drafts.end());
      uint32_t checked = n[i] - 1;
      if constexpr (requires { a.lk_iters_; })
        if (looked[i]) {   // counted apart, as the adapter's own lookup round
          ++a.lk_iters_;
          a.lk_drafted_ += checked;
          a.lk_accepted_ += pd.j;
          a.lk_ids_ += out[i].size();
          checked = 0;
        }
      Traits::count(a, checked, pd.j, uint32_t(out[i].size()));
      wrote += pd.j + 1;
      r0 += n[i];
    }
    go_behind(next);
    if (drafted) planner_->wrote(N, depth, wrote, ms_between(begun, Clock::now()));
    ways().wrote(N, wrote);
    return out;
  }

  // The rows a step of `requests` decoding rows may carry: the engine's; Inkling's 16-row lists from three requests on
  // (two keep the 8-row lists).
  uint32_t step_rows(uint32_t requests) const {
    if constexpr (Traits::kSpareRows)
      if (requests <= 2) return std::min<uint32_t>(e_.max_rows(), E::kMaxRows);
    return e_.max_rows();
  }

  E& e_;
  uint32_t vocab_used_;
  bool hooked_;
  uint32_t sub_block_ = 0;
  uint32_t mtp_active_max_;
  bool df_ = false;   // --spec dflash: the engine's drafter proposes
  bool df_built_;     // ... built so (set_spec switches df_)
  bool lookup_;       // the adapters' prompt lookup as built (inside the drafter with df_built_)
  std::vector<uint32_t> built_k_;   // each slot's deepest K as built
  std::vector<std::unique_ptr<EngineAdapter>> adapters_;
  std::vector<Pending> pending_;
  std::vector<const server::Sampling*> masked_;   // each slot's request's mask (redraw_banned), null: none
  std::unique_ptr<l0::Mem> host_;
  uint64_t batched_steps_ = 0, lone_steps_ = 0;
  server::LiveCost* live_ = nullptr;        // set_live_costs
  using Clock = std::chrono::steady_clock;
  static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }
  static double ms_since(Clock::time_point a) { return ms_between(a, Clock::now()); }
  std::optional<server::RoundPlanner> planner_;   // set_planner
  uint32_t whole_ = 0;                            // ... its `whole`
  std::optional<bool> next_drafts_;   // whether the next step drafts, where this one asked the planner
  // The drafts a row of a planned round of `rows` rows makes, where its drafts are dealt `k`.
  uint32_t planned_k(EngineAdapter& a, uint32_t rows, uint32_t k) {
    return k == 0 ? 0 : ways().is(Way::Whole, rows) ? a.mtp_k() : std::min(k, a.mtp_k());
  }
  std::optional<server::DraftCalib> calib_;   // set_draft_calib
  uint32_t cut_full_ = 0, cut_most_ = 0;      // its `full` and `most`
  // What this server's steps take over the engine's price table (Traits::row_price): a verify list's and the draft
  // passes' ratios, by the step's rows and requests, kept as the planner keeps its steps' (server::StepCosts over figures
  // of 1). The deal and the cut price a step at the table's figure times its ratio, so a list or a pass that got faster
  // than the table says is dealt at what it takes now; where nothing was timed the ratio is the nearest timed one's, or 1.
  server::StepCosts price_ratio_{server::StepFigures{{{0, {1, 1, 1, 1, 1, 1, 1}, 1, {1, 1, 1, 1, 1, 1, 1}}}, 0, 0},
                                 ways_learn()};
  static uint32_t price_rows(const std::vector<uint32_t>& ks, bool drafting) {
    uint32_t n = 0;
    for (const uint32_t k : ks) n += drafting && k == 0 ? 0 : k + 1;
    return std::clamp(n, 1u, 64u);
  }
  double served_price(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
                      const std::vector<uint32_t>& made) {
    if constexpr (requires { Traits::row_price(e_, slots, ks, made); }) {
      const double verify = Traits::row_price(e_, slots, ks, std::vector<uint32_t>(ks.size(), 0));
      if (!std::isfinite(verify)) return verify;
      const double passes = Traits::row_price(e_, slots, ks, made) - verify;
      const uint32_t n = uint32_t(ks.size());
      return verify * price_ratio_.ms(server::Step::Chain, price_rows(ks, false), n, live_pos_) +
             passes * price_ratio_.ms(server::Step::SharedDraft, price_rows(made.empty() ? ks : made, true), n, live_pos_);
    } else {   // a table that prices the step whole
      return Traits::row_price(e_, slots, ks);
    }
  }
  // a step's verify list (`s` Chain, over `ks`) or its draft passes (SharedDraft, of `made`) took `ms`
  void price_timed(server::Step s, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
                   const std::vector<uint32_t>& made, double ms) {
    const double verify = Traits::row_price(e_, slots, ks, std::vector<uint32_t>(ks.size(), 0));
    if (!std::isfinite(verify)) return;
    const bool drafting = s == server::Step::SharedDraft;
    const double table = drafting ? Traits::row_price(e_, slots, ks, made) - verify : verify;
    if (table > 0)
      price_ratio_.timed(s, price_rows(drafting ? made : ks, drafting), uint32_t(ks.size()), live_pos_, ms / table);
  }
  // The ways of its rounds (server/round_ways.h), for every number of requests the engine takes: the draft behind the
  // verify from the model's rule, whole blocks, the cut and the deal by prices alone from what the planner or the
  // calibration was set with and the engine's price table says. Made at the first call that
  // asks.
  using Way = server::RoundWays::Way;
  std::optional<ServedWays> ways_;
  bool ways_free_ = true;   // the round under way is free to run either way (Traits::ways_free)
  ServedWays& ways() {
    if (!ways_) {
      using Table = server::RoundWays::Table;
      const uint32_t most = e_.slots();
      Table behind, whole, cut, alone;
      if constexpr (kBehind) behind = Table::of([&](uint32_t n) { return Traits::behind(e_, n); }, 2, most);
      if (planner_) {
        whole = Table::of([&](uint32_t n) { return n <= whole_; }, 2, most);
      } else if (calib_) {
        whole = Table::of([&](uint32_t n) { return n <= std::min(cut_full_, cut_most_); }, 2, most);
        cut = Table::of([&](uint32_t n) { return n <= cut_most_; }, 2, most);
        if constexpr (requires { Traits::row_price_deals_alone(e_); })
          alone = Table::of([&](uint32_t) { return Traits::row_price_deals_alone(e_); }, 2, most);
      }
      ways_.emplace(server::RoundWays({behind, whole, cut, alone}, ways_learn()));
    }
    return *ways_;
  }
  uint32_t live_pos_ = server::LiveCost::kFirstDepth;   // the rows' depth the deal prices at
};

using SlotsEngine = SlotsEngineT<runtime::Engine>;   // one card
using TpSlotsEngine = SlotsEngineT<runtime::TpEngine>;   // --parallel tp
using InklingSlotsEngine = SlotsEngineT<runtime::inkling2::Engine>;   // Inkling 2 Mini, one card (each card under replica)
using InklingTpSlotsEngine = SlotsEngineT<runtime::inkling2::TpEngine>;   // Inkling 2 Mini, --parallel tp

}  // namespace cli
