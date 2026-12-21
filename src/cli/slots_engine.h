#pragma once
// several requests at once on ONE card - runtime::Engine's sequence slots behind
// server::BatchEngineIface and the scheduler (interface; cli::ReplicaEngine is its two-card twin).
//
// A step over ONE row (one request decoding) is that slot's own EngineAdapter (cli/serve_adapters.h) on the selected
// slot: today's lists and today's host code - sampling, MTP drafts and acceptance, prompt lookup, the deferred commit,
// truncate_to - so a lone request is bitwise what the one-slot server computes. A step over SEVERAL rows is one
// runtime::Engine::verify_rows replay over all of them (the row lists, the small-batch kernels): with MTP each row's
// drafts come from its slot's own draft lists first (M = 1 per slot, first form), with prompt lookup
// from its request's proposer; the acceptance is EngineAdapter's rule per row (greedy: the target's argmax; sampled:
// accept_sampled, the target's own draws keyed by the request's key and the row's position, so a seeded request
// draws the same ids whatever shares the step), and each row's commit is deferred exactly as EngineAdapter's (truncate_to may keep fewer). A
// batched row's output is judged by the f32 judge against its lone run (B1 - the M-row kernels round
// differently from the M = 1 GEMV); the slots' isolation is bitwise (B3).
//
// The row budget (row_budget): one row decoding - none (the slot's own verify lists, K <= 3); several - 8 rows a step
// (runtime::Engine::kMaxRows; the engine's max_rows(), 32, where it has the wide lists - MTP, or a drafter
// whose batched pass takes four blocks; Inkling's 16 from three requests), and with more than mtp_active_max rows
// decoding no drafts at all (plain
// batched decode: the measured costs decide). The scheduler clips the rows' K to it; with the wide lists it deals them
// by row_cost (server::RowCost: the measured cost of a step's rows and drafts).
//
// `--spec dflash` beside slots: a lone row is its slot's EngineAdapter::step_dflash (bitwise the one-slot
// server); a step of several rows drafts them in ONE batched draft pass (runtime::TapDrafter::draft_rows: each slot's
// block of k + 1 rows, k by the row budget and its slot's 4 GDN states - 3 at most in a further slot), then the row
// verify, the acceptance per row as step_dflash's (greedy: the argmax prefix; sampled: accept_sampled with the
// request's key, the walk keyed by it too), and the deferred commits' projection as ONE rows projection at the next step.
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
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <ranges>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "cli/inkling2_serve.h"
#include "cli/pipeline_serve_adapter.h"
#include "cli/serve_adapters.h"
#include "runtime/engine.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/tp_engine.h"
#include "runtime/tp_plan.h"
#include "runtime/prefill_chunks.h"
#include "runtime/prefill/step.h"
#include "server/adaptive_k.h"
#include "server/batch_engine.h"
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
template <> struct SlotsTraits<runtime::Engine> {
  using Adapter = EngineAdapter;
  using Run = runtime::Engine::Run;
  static constexpr size_t V = model::Qwen35::kVocab;
  static constexpr bool kMtp = true;              // the MTP head's batched path (batched())
  static constexpr bool kCommitTogether = false;  // a slot's batched commit is its own
  static constexpr bool kLookupInside = false;    // no lookup inside the drafter beside slots
  static std::unique_ptr<Adapter> adapter(runtime::Engine& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<EngineAdapter>(e, vocab, k, lookup, dflash);
  }
  static l0::Context& context(runtime::Engine& e) { return e.context(); }
  static uint32_t prefill_tail(runtime::Engine&) { return 0; }   // Engine::prefill's own cut
  static uint32_t prefill_cap(runtime::Engine& e) { return e.prefill_chunk_cap(); }
  // several slots' chunks in one prompt pass (Engine::prefill_runs), each ending one's head after it
  static constexpr bool kPass = true;
  static constexpr uint32_t kPasses = 1;
  static uint32_t pass_rows(runtime::Engine& e) { return e.prefill_chunk_cap(); }
  // the selected slot's pending id, and its draft t written for the next verify
  static uint32_t pending(runtime::Engine& e) { return e.control()->cur_token[0]; }
  static uint32_t pending(runtime::Engine& e, Adapter&, const server::Sampling&) { return pending(e); }
  static void set_draft(runtime::Engine& e, uint32_t t, uint32_t id) { e.control()->cur_token[1 + t] = id; }
  // logits into host rows: the last row step's rows r0.., a row draft's run m, the selected slot's draft t
  static void rows(runtime::Engine& e, Adapter& a, float* host, uint32_t r0, uint32_t n) {
    a.imm.copy(host, e.rows_logits_device() + size_t(r0) * V, size_t(n) * V * sizeof(float));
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
  // the row step over the runs (their drafts already in the slots' Controls); the rows' argmax
  static const uint32_t* verify_rows(runtime::Engine& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(runtime::Engine& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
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
  static constexpr bool kMtp = true, kCommitTogether = false, kLookupInside = false;
  static std::unique_ptr<Adapter> adapter(runtime::TpEngine& e, uint32_t vocab, uint32_t k, bool lookup, bool dflash) {
    return std::make_unique<Adapter>(e, vocab, uint32_t(V), k, lookup, dflash);
  }
  static l0::Context& context(runtime::TpEngine& e) { return e.context(0); }
  static uint32_t prefill_tail(runtime::TpEngine&) { return 1; }   // a pair stops at the prompt's last block end
  // a prompt pass is a pair of chunks (runtime::tp_prefill_chunks)
  static uint32_t prefill_cap(runtime::TpEngine& e) { return runtime::kTpPrefillChunks * e.prefill_chunk_cap(); }
  // several slots' chunks in one call of two passes in flight (TpEngine::prefill_runs)
  static constexpr bool kPass = true;
  static constexpr uint32_t kPasses = runtime::kTpPrefillChunks;
  static uint32_t pass_rows(runtime::TpEngine& e) { return e.prefill_chunk_cap(); }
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
  static const uint32_t* verify_rows(runtime::TpEngine& e, const std::vector<Run>& runs, const std::vector<uint32_t>&,
                                     const std::vector<std::vector<uint32_t>>&) {
    e.verify_rows(runs);
    return e.rows_ids();
  }
  static void commit(runtime::TpEngine& e, Adapter&, uint32_t j, uint32_t next, bool defer) { e.commit(j, next, defer); }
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
  static constexpr bool kMtp = false, kCommitTogether = true, kLookupInside = true;
  // several requests' chunks in one prompt pass where the engine has it (the one-card pool engine)
  static constexpr bool kPass = requires(E& e) { e.prefill_head(0u); };
  // tp: two chunks in flight, each at most chunk_rows(prefill_rows()) rows
  static constexpr uint32_t kPasses = requires(const E& e) { e.chunk_rows(size_t(0)); } ? 2 : 1;
  static uint32_t pass_rows(E& e) {
    if constexpr (kPasses == 2) return e.chunk_rows(e.prefill_rows());
    return e.prefill_rows();
  }
  static std::unique_ptr<Adapter> adapter(E& e, uint32_t vocab, uint32_t k, bool lookup, bool) {
    return std::make_unique<Adapter>(e, vocab, e.prefill_rows(), k, lookup);
  }
  static l0::Context& context(E& e) { return e.context(); }
  static uint32_t prefill_tail(E&) { return 0; }   // Engine::prefill's own cut
  static uint32_t prefill_cap(E& e) { return e.prefill_rows(); }
  static uint32_t pending(E&, Adapter& a, const server::Sampling& s) { return *a.pending_id(s); }
  static void rows(E& e, Adapter&, float* host, uint32_t r0, uint32_t n) {
    for (uint32_t r = 0; r < n; ++r) e.read_row_logits(r0 + r, {host + size_t(r) * V, V});
  }
  // the step's rows [r0, r0 + n) as candidates in one read (the adapter's read_top at the step's rows, capped alike)
  static bool rows_top(E& e, uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
    if constexpr (requires { e.read_top_logits(0u, 1u, ids, logits); }) {
      e.read_top_logits(r0, n, ids, logits);
      return true;
    }
    return false;
  }
  static bool dflash(E& e) { return e.dflash() && e.drafter(); }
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
    a.resume(next);
  }
  static void seed_key(Adapter& a, const server::Sampling& s) { a.seed_key(s); }
  static uint64_t key(Adapter& a) { return a.key(); }
  static void count(Adapter& a, uint32_t k, uint32_t accepted, uint32_t ids) { a.count_round(k, accepted, ids); }
  static void count_k(Adapter&, uint32_t) {}   // count_round counts the K
};
template <> struct SlotsTraits<runtime::inkling2::Engine> : InklingSlotsTraits<runtime::inkling2::Engine> {};
template <> struct SlotsTraits<runtime::inkling2::TpEngine> : InklingSlotsTraits<runtime::inkling2::TpEngine> {};

template <class E>
class SlotsEngineT : public server::BatchEngineIface {
  using Traits = SlotsTraits<E>;
  using EngineAdapter = typename Traits::Adapter;   // the slot's own adapter (one card's EngineAdapter, or tp's)
  static constexpr bool kPass = Traits::kPass;
  static constexpr bool kDflashLookup = [] {
    if constexpr (requires { Traits::kDflashLookup; }) return Traits::kLookupInside || Traits::kDflashLookup;
    else return Traits::kLookupInside;
  }();

 public:
  // `mtp_k` / `lookup`: the server's --spec (EngineAdapter's arguments, every slot alike). `hooked`: the prefix cache
  // is on - a prompt is then cut where the serial server's hooked Engine::prefill call cuts it (prefill_cut).
  // `mtp_active_max`: above this many decoding rows a step drafts nothing.
  // `dflash`: the engine's drafter proposes, `mtp_k` is then its deepest K (--spec-max).
  SlotsEngineT(E& engine, uint32_t vocab_used, uint32_t mtp_k, bool lookup, bool hooked,
               uint32_t mtp_active_max = E::kMaxRows, bool dflash = false)
      : e_(engine), vocab_used_(vocab_used), hooked_(hooked), mtp_active_max_(mtp_active_max),
        df_(dflash && Traits::dflash(engine)), df_built_(df_), lookup_(lookup) {
    if (e_.slots() < 2) throw std::invalid_argument("SlotsEngine: the engine has one sequence slot");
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

  // Tests and the record.
  EngineAdapter& adapter(uint32_t slot) { return *adapters_.at(slot); }

  // b70-serve's reconfigure in place, with no request running: every slot's proposer at K (at most the slot's own
  // deepest), or none (0) - a step of several rows then drafts nothing, as on a server started with --spec off (the
  // MTP head or the drafter stays loaded).
  void set_spec(uint32_t k) {
    for (uint32_t s = 0; s < e_.slots(); ++s) {
      const uint32_t ks = std::min(k, built_k_[s]);
      EngineAdapter& a = on(s);   // its batched commit made, the slot selected
      if constexpr (requires { a.set_spec(ks, lookup_, df_built_, false); })
        a.set_spec(ks, lookup_, ks > 0 && df_built_, ks > 0 && df_built_ && kDflashLookup);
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
  bool share_page(uint32_t slot, uint32_t index, uint32_t from) override {
    return e_.kv_pool_pages() != 0 && e_.share_page(slot, index, from);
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
    const Pending& p = pending_.at(slot);
    if (p.on) return p.pos + p.j + 1;
    return on(slot).pos();
  }
  void reset(uint32_t slot) override {
    pending_.at(slot).on = false;   // discarded, as EngineAdapter::reset discards its own
    masked_.at(slot) = nullptr;
    on(slot).reset();
  }
  void set_media(uint32_t slot, std::shared_ptr<const runtime::PromptMedia> m) override {
    on(slot).set_media(std::move(m));   // the slot's own adapter: an engine without a vision tower refuses
  }

  // The serial server's cut (ReplicaEngine's): the whole prompt in the engine's own chunks, so a prompt prefilled
  // alone is bitwise the one-slot server's. A chunk stalls every decoding slot for its duration (the record measures
  // it).
  uint32_t prefill_cut(uint32_t /*slot*/, uint32_t pos, uint32_t remaining) override {
    return runtime::prefill_chunk_rows(pos, remaining, Traits::prefill_cap(e_), hooked_, E::kBlock,
                                       /*wide_stride=*/true, Traits::prefill_tail(e_), restore_grid() > 1,
                                       /*sub_blocks=*/kSnaps, sub_block_);
  }
  // An engine with prompt passes: a call's rows shared by the scheduler, at most its chunk cap a pass.
  // the engine copies a run's state at a point inside it during the pass (PrefillRunIn::snap)
  static constexpr bool kSnaps = requires(typename E::PrefillRunIn r) { r.snap; };
  bool pass_snaps() override { return kSnaps; }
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
  uint32_t pass_rows() override {
    if constexpr (kPass) return Traits::pass_rows(e_);
    return 0;
  }
  // Qwen3.8's floor (prefill::dense_pass_floor) holds for each pass: a tp call runs as two passes in flight, so
  // twice it there.
  uint32_t min_pass_rows() override {
    if constexpr (kPass && std::is_same_v<E, runtime::Engine>)
      return runtime::prefill::dense_pass_floor(e_.prefill_backend());
    if constexpr (kPass && std::is_same_v<E, runtime::TpEngine>)
      return 2 * runtime::prefill::dense_pass_floor(e_.prefill_backend());
    return 0;
  }
  void set_pass_cap(uint32_t, uint32_t rows) override { pass_cap_ = rows; }
  uint32_t passes() override {
    if constexpr (kPass) {
      if constexpr (requires { Traits::passes(e_); }) return Traits::passes(e_);
      else return Traits::kPasses;
    }
    return 1;
  }
  void prefill(const std::vector<Chunk>& chunks) override {
    if constexpr (kPass) {
      // the call's prompt chunks as ONE pass; then each chunk that ends its prompt has its head run and its first id
      // drawn (the slots share the logits row: one head at a time); then the split-last replays, in order.
      std::vector<typename E::PrefillRunIn> runs;
      for (const Chunk& c : chunks) {
        if (c.replay) continue;
        on(c.slot).prefill_begin();
        if constexpr (requires(typename E::PrefillRunIn r) { r.snaps; })
          runs.push_back({c.slot, c.ids, c.n, c.last, c.snap, c.snaps, c.n_snaps});
        else if constexpr (kSnaps)
          runs.push_back({c.slot, c.ids, c.n, c.last, c.snap});
        else runs.push_back({c.slot, c.ids, c.n, c.last});
      }
      if (!runs.empty()) {
        if constexpr (requires { e_.prefill_runs(runs, 0u); }) e_.prefill_runs(runs, std::exchange(pass_cap_, 0u));
        else e_.prefill_runs(runs);
      }
      for (const Chunk& c : chunks) {
        if (c.replay) continue;
        EngineAdapter& a = on(c.slot);
        if constexpr (std::is_void_v<decltype(e_.prefill_head(0u))>) {
          if (c.last) e_.prefill_head(c.slot);
          a.prefill_end();
        } else {   // the head's id (Inkling's adapter keeps it)
          a.prefill_end(c.last ? e_.prefill_head(c.slot) : 0u);
        }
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
      // The slots share the prefill scratch and the logits rows, so the prompt's last row is gone by the slot's first
      // step: a sampled request draws its first id here, from the row this chunk just wrote, with the adapter's
      // key, at the row's position, as the serial server draws it. A chunk that does not end the prompt keeps
      // the argmax (the row is not the prompt's last).
      a.sample_first(c.last && c.sampling != nullptr ? *c.sampling : server::Sampling{});
      redraw_first(c);
    }
  }
  // the slot's adapter peeks (its first id already drawn above).
  std::optional<uint32_t> pending_id(uint32_t slot, const server::Sampling& sampling) override {
    if (pending_.at(slot).on) return std::nullopt;
    return on(slot).pending_id(sampling);
  }

  static bool has_rows(E& e) {
    if constexpr (requires { e.rows_built(); }) return e.rows_built();
    return true;
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    if (rows.size() == 1 || !has_rows(e_)) {
      std::vector<uint32_t> ids;
      ids.reserve(rows.size());
      for (const Row& r : rows) {
        ++lone_steps_;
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
  // lookup inside MTP and the per-step draft choice per request, as the serial server's (a lone row is
  // its slot's EngineAdapter::step_drafts_or_confirmed; in a step of several rows a row the proposer answers verifies
  // the lookup drafts, up to its K, and the others draft with the head).
  bool mtp_lookup() override { return !df_ && adapters_[0]->mtp_lookup(); }
  bool chooses_drafts() override { return !df_ && adapters_[0]->chooses_drafts(); }
  uint32_t row_budget(uint32_t active) override {
    if (active <= 1 || !has_rows(e_)) return 0;   // the slot's own verify lists
    return active > mtp_active_max_ ? active : step_rows(active);
  }
  double row_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) override {
    // Qwen4 beside the drafter verifies a step of several requests a row group at a time (tp past 4 requests two
    // groups, by slot, one after the other): the group's batched draft passes, then its 16-row list split by the drafts
    // (two requests 8 each, three one at 8, four 4 each), or two requests at 4 rows each an 8-row list, a group's lone
    // request its own verify - each at its measured ms; a draft past what the lists take costs infinity - the deal
    // gives the 8 rows of three to the request likeliest to keep its drafts, and two requests the 8-row list unless
    // their drafts pay for the 16.
    if constexpr (requires { Traits::row_price(e_, slots, ks); })
      if (df_) return Traits::row_price(e_, slots, ks);
    if constexpr (Traits::kLookupInside) {   // Inkling's 8-row lists: the model's table (the plain step the unit)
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
  // The confidence cut of a step of several rows beside the drafter: after the draft pass each row's drafts are kept
  // at the running product of their selector probabilities calibrated by position (server::DraftCalib from `seed`, the
  // model's drafter's measured rates, then the rows this engine verifies), and the step verifies the count of each
  // row's drafts with the most expected ids per cost of the step (row_cost; server::deal_by_cost) - a row whose drafts
  // are unlikely to be kept verifies fewer, down to its pending id alone, where that makes the step's list cheaper. A
  // lone row's round takes its adapter's stop over the same seed (the one-request server's).
  void set_draft_calib(const server::DraftCalib::SeedTable& seed) {
    calib_.emplace(seed, 100.0);
    for (auto& a : adapters_) a->set_draft_stop(true, seed);
  }
  // The round costs the deal and the lone rows' stops price at (server::LiveCost: the model's table).
  void set_live_costs(server::LiveCost* live) {
    live_ = live;
    for (auto& a : adapters_) a->set_live_costs(live);
  }
  // lookup inside the drafter (its adapter's window), a lone row's and a batched row's alike
  uint32_t dflash_window() override {
    if constexpr (kDflashLookup) return adapters_[0]->dflash_window();
    return 0;
  }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    if (rows.size() == 1 || !has_rows(e_)) {
      std::vector<std::vector<uint32_t>> out;
      out.reserve(rows.size());
      for (const SpecRow& r : rows) {
        ++lone_steps_;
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
    e_.select(slot);
    Traits::commit(e_, *adapters_.at(slot), m, m < q.j ? unbanned(slot, q.drafts[m], q.row + m, q.pos + m) : q.next,
                   false);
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
  void save_state(uint32_t slot, void* host) override { on(slot).save_state(host); }
  void load_state(uint32_t slot, const void* host, uint32_t p) override {
    pending_.at(slot).on = false;
    masked_.at(slot) = nullptr;
    on(slot).load_state(host, p);
  }
  void save_kv(uint32_t slot, uint32_t b, uint32_t en, void* host) override { on(slot).save_kv(b, en, host); }
  void load_kv(uint32_t slot, uint32_t b, uint32_t en, const void* host) override { on(slot).load_kv(b, en, host); }

 private:
  uint32_t pass_cap_ = 0;   // set_pass_cap: the next prefill()'s, then 0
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
    if (r.dflash_lookup) {   // the serial server's lookup-inside-the-drafter iteration (ReplicaEngine's)
      if (r.lookup_cap != nullptr) *r.lookup_cap = a.lookup_cap(*r.sampling);
      auto run = a.step_drafts_or_many(*r.sampling, r.k, *r.propose);
      if (r.drafted != nullptr) *r.drafted = a.drafted(r.k);
      return run;
    }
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
    uint32_t pos = 0, j = 0, next = 0;
    uint32_t row = 0;   // the run's first row in the step's rows (its pending id's row is row + j)
    std::vector<uint32_t> drafts;
  };

  // The slot selected, its batched commit made (the adapter flushes its own at its next call).
  EngineAdapter& on(uint32_t slot) {
    EngineAdapter& a = *adapters_.at(slot);
    if constexpr (Traits::kCommitTogether) {   // the engine commits a row step's runs together (Inkling): every slot's
      for (uint32_t s = 0; s < e_.slots(); ++s) flush(s);
      // and commits a lone verify from its step scratch (the convolution rows, the drafter's taps), which this slot's
      // next call rewrites: every other slot's deferred lone commit first (this slot's stays for its truncate_to)
      for (uint32_t s = 0; s < e_.slots(); ++s)
        if (s != slot) {
          e_.select(s);
          adapters_[s]->flush_commit();
        }
    } else   // Qwen's engines commit a lone verify from the request's own buffers and drafter session: another request's
             // calls leave them (dflash_pool_test P11, tp_slots_test D5, qwen4exp_pool_test P8, qwen4exp_dflash_seqs_test)
      flush(slot);
    e_.select(slot);
    return a;
  }
  void flush(uint32_t slot) {
    Pending& q = pending_.at(slot);
    if (!q.on) return;
    q.on = false;
    e_.select(slot);
    // beside a drafter: one rows projection for every slot
    Traits::commit(e_, *adapters_.at(slot), q.j, q.next, /*defer_projection=*/true);
  }
  void flush_all() {
    for (uint32_t s = 0; s < e_.slots(); ++s) {
      flush(s);
      e_.select(s);
      adapters_[s]->flush_commit();
    }
  }

  // One batched iteration over several rows (the class comment). Returns per row its pending id and the kept drafts.
  std::vector<std::vector<uint32_t>> batched(const std::vector<SpecRow>& rows) {
    if constexpr (Traits::kMtp)
      if (!df_) return batched_mtp(rows);
    return batched_dflash(rows);
  }
  // A row step's candidate rows read once for its sampled rows that take them (server::top_rows_usable): the step's
  // rows [lo, lo + n) from the first such row to the last, `w` wide; w 0: none read (no such row, or the engine reads
  // each request's own - Traits::rows_top false or absent).
  struct StepTop {
    std::vector<uint32_t> ids;
    std::vector<float> logits;
    uint32_t lo = 0, n = 0, w = 0, cover = 0;
  };
  StepTop step_top(const std::vector<SpecRow>& rows, const std::vector<typename Traits::Run>& runs) {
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
          hi = r0 + runs[i].k + 1;
        }
        r0 += runs[i].k + 1;
      }
      if (w == 0 || hi == 0) return t;
      t.ids.resize(size_t(hi - lo) * w);
      t.logits.resize(t.ids.size());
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
          const uint32_t extra = std::min(ks[i] - r.k, spare);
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
    for (size_t i : mtp) {   // every row needs room for the deepest K
      e_.select(rows[i].slot);
      if (e_.max_verify_k() < deepest) deepest = 0;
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
    e_.verify_rows(runs);
    const uint32_t* ids = e_.rows_ids();
    const StepTop st = step_top(rows, runs);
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
      e_.select(r.slot);
      pd.pos = e_.pos();
      pd.j = acc.accepted;
      pd.row = r0;
      pd.next = unbanned(r.slot, acc.next_token, r0 + acc.accepted, pd.pos + acc.accepted);
      pd.drafts = drafts[i];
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
  // lookup inside the drafter answers verifies the lookup's drafts instead of drafting (Inkling's dflash_window).
  std::vector<std::vector<uint32_t>> batched_dflash(const std::vector<SpecRow>& rows) {
    ++batched_steps_;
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
    // A row the lookup answers verifies its drafts within the step's rows: its K, then the rows the deal left unused.
    uint32_t spare = step_rows(uint32_t(rows.size()));
    for (const SpecRow& r : rows) spare = spare > r.k + 1 ? spare - (r.k + 1) : 0;
    for (size_t i = 0; i < rows.size(); ++i) {
      const SpecRow& r = rows[i];
      EngineAdapter& a = *adapters_.at(r.slot);
      e_.select(r.slot);
      xs[i] = Traits::pending(e_, a, *r.sampling);
      ns[i] = a.pos();
      uint32_t kmax = e_.max_verify_k();
      if constexpr (requires { Traits::row_k(e_, slots, 0u); })   // the row lists' drafts this run of the step takes
        kmax = std::min(kmax, Traits::row_k(e_, slots, r.slot));
      uint32_t k = std::min({r.k, a.mtp_k(), kmax});
      if (r.dflash_lookup && r.propose != nullptr) {
        if (r.lookup_cap != nullptr) *r.lookup_cap = a.lookup_cap(*r.sampling);
        std::vector<uint32_t> d = (*r.propose)(xs[i]);
        if (!d.empty()) {
          looked[i] = true;
          const uint32_t extra = d.size() > r.k ? std::min(uint32_t(d.size()) - r.k, spare) : 0;
          spare -= extra;
          d.resize(std::min<size_t>({d.size(), size_t(r.k) + extra, kmax}));
          drafts[i] = d;
          k = uint32_t(d.size());
        }
      }
      if (!looked[i] && !r.sampling->greedy && !Traits::samples(e_)) k = 0;
      if (kDflashLookup && r.drafted != nullptr) *r.drafted = k;
      runs.push_back({r.slot, k});
      Traits::count_k(a, k);
      if (k == 0 || looked[i]) continue;
      SlotDraft d{r.slot, k, 0.0f, 0};
      if (!r.sampling->greedy) {   // step_dflash's keying: the request's own key
        Traits::seed_key(a, *r.sampling);
        d.seed = Traits::key(a);
        d.temperature = temps[i] = server::dflash_temperature(*r.sampling);
      }
      draft.push_back(d);
      anchors.push_back(xs[i]);
    }
    if (!draft.empty()) Traits::draft_rows(e_, draft, anchors);
    for (size_t i = 0; i < rows.size(); ++i)
      if (runs[i].k > 0 && !looked[i]) {
        const runtime::dflash::DFlashDraftOut& o = Traits::readback(e_, rows[i].slot);
        drafts[i].assign(o.ids, o.ids + runs[i].k);
      }
    std::vector<std::array<float, server::DraftCalib::kPositions>> p(rows.size());
    const bool cut = calib_ && !draft.empty() && std::ranges::none_of(looked, [](bool b) { return b; }) &&
                     row_cost(slots, std::vector<uint32_t>(rows.size(), 0)) > 0;
    if (cut) {   // the confidence cut (set_draft_calib)
      std::vector<std::vector<double>> kept(rows.size());
      std::vector<uint32_t> want(rows.size());
      uint32_t budget = 0;
      for (size_t i = 0; i < rows.size(); ++i) {
        want[i] = std::min(runs[i].k, server::DraftCalib::kPositions);
        budget += want[i] + 1;
        if (want[i] == 0) continue;
        const runtime::dflash::DFlashDraftOut& o = Traits::readback(e_, rows[i].slot);
        double s = 1.0;
        for (uint32_t j = 0; j < want[i]; ++j) {
          p[i][j] = float(server::dflash_q(o.cand_row(j), o.scores_row(j), runtime::dflash::DFlashDraftOut::kTopK,
                                           temps[i] > 0 ? temps[i] : 1.0f)
                              .prob(o.id(j)));
          kept[i].push_back(s *= calib_->rate(j, p[i][j]));
        }
      }
      const std::vector<uint32_t> ks =
          server::deal_by_cost(kept, want, budget, [&](const std::vector<uint32_t>& x) { return row_cost(slots, x); });
      for (size_t i = 0; i < rows.size(); ++i) {
        runs[i].k = ks[i];
        drafts[i].resize(ks[i]);
        if (rows[i].drafted != nullptr) *rows[i].drafted = ks[i];
      }
    }
    const uint32_t* ids = Traits::verify_rows(e_, runs, xs, drafts);
    const StepTop st = step_top(rows, runs);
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
      if (cut)   // the verified drafts up to the first rejection
        for (uint32_t j = 0; j < k && j <= acc.accepted; ++j) calib_->observe(j, p[i][j], j < acc.accepted);
      Pending& pd = pending_[r.slot];
      pd.on = true;
      e_.select(r.slot);
      pd.pos = e_.pos();
      pd.j = acc.accepted;
      pd.row = r0;
      pd.next = unbanned(r.slot, acc.next_token, r0 + acc.accepted, pd.pos + acc.accepted);
      pd.drafts = drafts[i];
      out[i].push_back(xs[i]);
      out[i].insert(out[i].end(), drafts[i].begin(), drafts[i].begin() + acc.accepted);
      Traits::count(a, k, acc.accepted, uint32_t(out[i].size()));
      r0 += k + 1;
    }
    return out;
  }

  // The rows a step of `requests` decoding rows may carry: the engine's; Inkling's 16-row lists from three requests on
  // (two keep the 8-row lists).
  uint32_t step_rows(uint32_t requests) const {
    if constexpr (Traits::kLookupInside)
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
  bool lookup_;       // the adapters' prompt lookup as built
  std::vector<uint32_t> built_k_;   // each slot's deepest K as built
  std::vector<std::unique_ptr<EngineAdapter>> adapters_;
  std::vector<Pending> pending_;
  std::vector<const server::Sampling*> masked_;   // each slot's request's mask (redraw_banned), null: none
  std::unique_ptr<l0::Mem> host_;
  uint64_t batched_steps_ = 0, lone_steps_ = 0;
  server::LiveCost* live_ = nullptr;        // set_live_costs
  std::optional<server::DraftCalib> calib_;   // set_draft_calib
  uint32_t live_pos_ = server::LiveCost::kFirstDepth;   // the rows' depth the deal prices at
};

using SlotsEngine = SlotsEngineT<runtime::Engine>;   // one card
using TpSlotsEngine = SlotsEngineT<runtime::TpEngine>;   // --parallel tp
using InklingSlotsEngine = SlotsEngineT<runtime::inkling2::Engine>;   // Inkling 2 Mini, one card (each card under replica)
using InklingTpSlotsEngine = SlotsEngineT<runtime::inkling2::TpEngine>;   // Inkling 2 Mini, --parallel tp

}  // namespace cli
