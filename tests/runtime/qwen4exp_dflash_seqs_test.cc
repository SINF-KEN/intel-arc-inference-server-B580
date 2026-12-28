// DFlash 2 beside several Qwen3.8-Flash-Next or Qwen4-35B-A3B requests on the KV page pool (tp, and one card for
// Qwen4-35B-A3B; two requests): each request
// drafts with its own drafter session (its ring, taps, control block and lists; the weights and scratch shared), so a
// request's greedy rounds beside the other's - interleaved on one thread, and in flight on two threads - are bitwise
// its rounds alone: the same ids AND the same drafts a round (greedy verify keeps the ids whatever the drafts are, so
// the drafts are what shows a session's ring or taps written by the other request). Request 1 starts from a snapshot
// of request 0's (the prefix cache's hit: the state and the drafter's ring moved between sessions), restored while
// request 0 decodes. A round of request 0 held across request 1's calls (b70-serve's lone round, its commit deferred to
// the request's next call: request 0 drafts and verifies, request 1 prefills its prompt and replays its last id, the
// split-last one-row verify, then request 0 commits and goes on) is its rounds alone too: its commit's inputs (the
// pending GDN rows, the wide form's commit list, the drafter session's taps) are its own. The drafter's sessions take the plan's bytes (dflash_seqs_bytes). One card (and tp up to 8
// requests: a list a card over row cards of their own) also runs b70-serve's step of several requests (Qwen4ExpEngine / Qwen4ExpTpEngine::build_rows): both requests' blocks in one batched draft
// (draft_tap_rows), one verify over their rows (verify_rows), each commit, at K 3 (4 rows each, their 8-row list) and at two requests'
// deepest K 7 (8 rows each); each request's ids are its ids alone at that K (the drafts may differ: the batched
// draft's attention sums in another order), and its state saved after the row steps (the flush of its pending rows)
// its state alone (one card and tp: a row's bits do not depend on the list that computes it). With seqs:N (N > 2,
// two cards up to 8: past 4 the drafter's lists and the row lists two groups of requests) a step of all N requests, each its own prompt, at K 3 against each
// alone the same way; then three of them with the middle one at the deepest K (8 rows, the other two 4) against each
// alone at its K; on tp with two groups, requests of both groups in one step (the 32-row list) at K 3 against each
// alone, and a request idle through those steps alone against itself alone. Past 4 requests a step at K 0 or K <= 1
// takes the narrow lists (1 or 2 rows a request) where they are built: all, all but one and past 8 six of them, the same
// way.
// On tp past 8 requests a batched draft of all of them at K 3 is one list: every request's drafts, candidates and scores
// are bitwise those of its session group drafted alone (a list of up to eight requests).
// With seqs:N a request's end snapshot copied beside the others' steps is the bytes of one taken alone.
// With seqs:N (N > 2) all N prompts - short completions beside long tool-call conversations - in one prefill_runs
// call as b70-serve packs a burst (tp: passes of the scratch's rows, the run that crosses a pass cut on the 64-position
// grid), each head after it: each request's state after its head and its rounds bitwise itself alone.
// Then twelve rounds of all N on the row lists as b70-serve runs them (each commit of the ids a request kept deferred to
// the next round; K 3, and K mixed 0..7), every kept logits row against the plain steps alone over the same ids.
// Request 0's rounds alone keep at least floor=PCT % of their drafts (greedy ids stay right whatever the drafter
// drafts, so only its acceptance shows a broken one).
//   qwen4exp_dflash_seqs_test <checkpoint> <drafter> <prompt.ids> one|tp [weights-cache-dir] [seqs:N] [floor=PCT] [refused|full|cuts|pause|behind]
// `full` (nothing else run): run_full_pool. `cuts` (nothing else run): run_cuts. `pause` (nothing else run): a request
// paused in its answer and resumed through cli::SlotsEngineT (pause_check.h). `drive` (nothing else run): run_drive. `behind` (nothing else
// run): run_behind.
// `refused` (tp, nothing else run): one card's submit refused by the driver in a request's own split draft, in the batched
// draft and in the verify over both requests, beside the other card's list where the pair runs together. Each call throws
// that error, and both requests restored from their snapshots without a reset go on with the clean run's ids.
// The real checkpoint and drafter (the drafter taps target layers 5..45, so no synthetic checkpoint carries it), planned
// and loaded as b70-serve does (cli::qwen4exp::settle with the drafter, max_len 16384, --host-experts gpu). One card
// runs Qwen4ExpEngine (Flash-Next does not fit one card, Qwen4-35B-A3B does). SKIP 77 without
// the files.
#include <algorithm>
#include <array>
#include <barrier>
#include <cmath>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <exception>
#include <memory>
#include <numeric>
#include <optional>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/hardware_gate.h"
#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "cli/qwen4exp_slots.h"
#include "loader/flash_next_dflash.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/behind_rounds.h"
#include "runtime/cut_calls.h"
#include "runtime/pause_check.h"
#include "runtime/qwen4exp_rig.h"
#include "runtime/refuse_submit.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kRounds = 24;

// a request's run: every id it generated, and every round's drafts
struct Run {
  Ids ids, drafts;
};

// a greedy round at the deepest K (or `kk`): draft, verify, the accepted prefix, the deferred commit (b70-serve's
// adapter's order)
template <class E>
void round(E& e, Run& run, uint32_t kk = 0) {
  const uint32_t k = std::min({e.max_draft(), e.max_verify_k(), kk ? kk : e.max_draft()});
  const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
  e.verify(k);
  const uint32_t* v = e.verify_ids();
  run.drafts.insert(run.drafts.end(), o.ids, o.ids + k);
  uint32_t j = 0;
  while (j < k && o.ids[j] == v[j]) ++j;
  run.ids.insert(run.ids.end(), v, v + j + 1);
  e.commit(j, v[j], true);
}

template <class E>
void rounds(E& e, Run& run, uint32_t kk = 0) {
  run.ids.push_back(e.pending());
  for (uint32_t i = 0; i < kRounds; ++i) round(e, run, kk);
}

// a step of the requests on the row lists (b70-serve's several-request step): one batched draft, one verify over
// their rows, each request's accepted prefix and deferred commit; run r is request slots[r] (r with no slots), drafting
// ks[r]
template <class E>
void rows_round(E& e, Run* run, const std::vector<uint32_t>& ks, const std::vector<uint32_t>& slots = {}) {
  const uint32_t n = uint32_t(ks.size());
  const auto slot = [&](uint32_t r) { return slots.empty() ? r : slots[r]; };
  std::vector<typename E::DraftRun> d;
  std::vector<typename E::Run> v;
  for (uint32_t r = 0; r < n; ++r) {
    d.push_back({slot(r), ks[r], 0.0f, 0});
    v.push_back({slot(r), ks[r]});
  }
  e.draft_tap_rows(d);
  std::vector<Ids> drafts(n);
  for (uint32_t r = 0; r < n; ++r) drafts[r].assign(e.tap_readback(slot(r)).ids, e.tap_readback(slot(r)).ids + ks[r]);
  e.verify_rows(v);
  const uint32_t* x = e.rows_ids();
  std::vector<std::pair<uint32_t, uint32_t>> kept(n);   // each request's accepted drafts and next id
  for (uint32_t r = 0; r < n; ++r) {
    uint32_t j = 0;
    while (j < ks[r] && drafts[r][j] == x[j]) ++j;
    run[r].drafts.insert(run[r].drafts.end(), drafts[r].begin(), drafts[r].end());
    run[r].ids.insert(run[r].ids.end(), x, x + j + 1);
    kept[r] = {j, x[j]};
    x += ks[r] + 1;
  }
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slot(r));
    e.commit(kept[r].first, kept[r].second, true);
  }
}

struct Snapshot {
  uint32_t at = 0;
  std::vector<uint8_t> state, kv;
};

// request 1's start: the snapshot (request 0's), then the rest of its prompt
template <class E>
void restore(E& e, const Snapshot& s, const Ids& prompt) {
  e.load_kv(0, s.at, s.kv.data());
  e.load_state(s.state.data(), s.at);
  e.prefill(Ids(prompt.begin() + s.at, prompt.end()));
}

const char* differs(const Run& a, const Run& b) {
  return a.ids != b.ids ? "ids" : a.drafts != b.drafts ? "drafts" : nullptr;
}

// the row lists' step's requests against each alone at K `k`: the number that differ
int compare(const Run* rows, const Run* alone_k, uint32_t requests, uint32_t k) {
  int bad = 0;
  for (uint32_t r = 0; r < requests; ++r) {
    const size_t n = std::min(rows[r].ids.size(), alone_k[r].ids.size());
    const bool same = std::equal(rows[r].ids.begin(), rows[r].ids.begin() + n, alone_k[r].ids.begin());
    size_t kept = 0;
    for (size_t i = 0; i < rows[r].drafts.size() && i < alone_k[r].drafts.size(); ++i)
      kept += rows[r].drafts[i] == alone_k[r].drafts[i];
    std::printf("dflash seqs: request %u of %u in the row lists' step (K %u, %zu ids, %zu alone): %s; drafts the same "
                "as alone %zu of %zu\n",
                r, requests, k, rows[r].ids.size(), alone_k[r].ids.size(),
                same && n > kRounds ? "its ids alone" : "DIFFERS from its ids alone", kept, rows[r].drafts.size());
    if (!same || n <= kRounds) {
      std::fprintf(stderr, "dflash seqs: request %u in the row lists' step at K %u: its ids differ from alone\n", r, k);
      ++bad;
    }
  }
  return bad;
}

// One step of the requests on the row lists (request slots[r] from prompts[r], drafting ks[r]) against the plain step:
// each request's k + 1 logits rows bitwise its one-row verifies alone over the same ids (teacher-forced: row j's id
// the step's draft j - 1, so a row's inputs are the step's whatever the argmaxes). The number of requests that differ.
template <class E>
int row_logits(E& e, const std::vector<Ids>& prompts, std::vector<uint32_t> ks, const std::vector<uint32_t>& slots,
               const char* what) {
  const uint32_t n = uint32_t(ks.size()), V = e.model().desc.vocab;
  if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)   // the list's deepest (past 8 requests the 64-row list's 3)
    if (n > 1)
      for (uint32_t r = 0; r < n; ++r) ks[r] = std::min(ks[r], e.run_max_k(slots, slots[r]));
  std::vector<typename E::DraftRun> d;
  std::vector<typename E::Run> v;
  std::vector<uint32_t> pend(n);
  uint32_t total = 0;
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.reset();
    e.prefill(prompts[r]);
    pend[r] = e.pending();
    if (ks[r] > 0) d.push_back({slots[r], ks[r], 0.0f, 0});   // a K 0 run verifies its pending id alone, no draft
    v.push_back({slots[r], ks[r]});
    total += ks[r] + 1;
  }
  if (!d.empty()) e.draft_tap_rows(d);
  std::vector<Ids> drafts(n);
  for (uint32_t r = 0; r < n; ++r)
    if (ks[r] > 0) drafts[r].assign(e.tap_readback(slots[r]).ids, e.tap_readback(slots[r]).ids + ks[r]);
  e.verify_rows(v);
  std::vector<float> rows(size_t(total) * V);
  for (uint32_t r = 0, r0 = 0; r < n; r0 += ks[r] + 1, ++r) e.read_rows_logits_into(rows.data() + size_t(r0) * V, r0, ks[r] + 1);
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.reset();
  }
  int bad = 0;
  std::vector<float> one(V);
  for (uint32_t r = 0, r0 = 0; r < n; r0 += ks[r] + 1, ++r) {
    e.select(slots[r]);
    e.prefill(prompts[r]);
    CHECK_EQ(e.pending(), pend[r]);
    int first = -1;
    double worst = 0;
    for (uint32_t j = 0; j <= ks[r]; ++j) {
      e.verify(0);
      e.read_logits_into(one.data(), 1);
      const float* g = rows.data() + size_t(r0 + j) * V;
      for (uint32_t i = 0; i < V; ++i) worst = std::max(worst, double(std::fabs(one[i] - g[i])));
      if (first < 0 && std::memcmp(one.data(), g, size_t(V) * 4) != 0) first = int(j);
      e.commit(0, j < ks[r] ? drafts[r][j] : e.verify_ids()[0]);
    }
    e.reset();
    std::printf("dflash seqs: %s: request %u (slot %u, K %u): its %u logits rows %s the plain steps alone%s\n", what, r,
                slots[r], ks[r], ks[r] + 1, first < 0 ? "bitwise" : "DIFFER from",
                first < 0 ? "" : (" from row " + std::to_string(first) + ", max |diff| " + std::to_string(worst)).c_str());
    if (first >= 0) ++bad;
  }
  return bad;
}

// `rounds` greedy rounds of the requests on the row lists as b70-serve runs them (their drafts in one batched pass,
// one verify over their rows, each request's commit of the ids it kept deferred to the next round's start), K by
// round and request from `ks` (cut to the request's group's rows), against plain steps alone over each request's kept
// ids: every logits row a round kept bitwise the plain step's at its position. The number of requests that differ.
template <class E>
int rounds_logits(E& e, const std::vector<Ids>& prompts, const std::vector<uint32_t>& slots, uint32_t rounds,
                  const std::vector<uint32_t>& ks, const char* what) {
  const uint32_t n = uint32_t(slots.size()), V = e.model().desc.vocab;
  std::vector<Ids> kept(n);                    // each request's ids from its pending id on
  std::vector<std::vector<float>> lg(n);       // ... the logits row at each kept id's position
  std::vector<std::pair<uint32_t, uint32_t>> held(n, {0, 0});
  bool holding = false;
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.reset();
    e.prefill(prompts[r]);
    kept[r].push_back(e.pending());
  }
  std::vector<float> rows;
  for (uint32_t round = 0; round < rounds; ++round) {
    if (holding)
      for (uint32_t r = 0; r < n; ++r) {
        e.select(slots[r]);
        e.commit(held[r].first, held[r].second, true);
      }
    std::vector<typename E::DraftRun> d;
    std::vector<typename E::Run> v;
    std::vector<uint32_t> k(n);
    uint32_t total = 0;
    for (uint32_t r = 0; r < n; ++r) {
      uint32_t kmax = e.rows_max_k(n);
      if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) kmax = e.run_max_k(slots, slots[r]);
      k[r] = std::min(ks[(round + r) % ks.size()], kmax);
      if (k[r] > 0) d.push_back({slots[r], k[r], 0.0f, 0});
      v.push_back({slots[r], k[r]});
      total += k[r] + 1;
    }
    if (!d.empty()) e.draft_tap_rows(d);
    std::vector<Ids> drafts(n);
    for (uint32_t r = 0; r < n; ++r) {
      if (k[r] == 0) continue;
      const auto& o = e.tap_readback(slots[r]);
      drafts[r].assign(o.ids, o.ids + k[r]);
    }
    e.verify_rows(v);
    rows.resize(size_t(total) * V);
    const uint32_t* ids = e.rows_ids();
    for (uint32_t r = 0, r0 = 0; r < n; r0 += k[r] + 1, ++r) {
      e.read_rows_logits_into(rows.data() + size_t(r0) * V, r0, k[r] + 1);
      uint32_t j = 0;
      while (j < k[r] && drafts[r][j] == ids[r0 + j]) ++j;
      for (uint32_t t = 0; t <= j; ++t) {
        lg[r].insert(lg[r].end(), rows.begin() + std::ptrdiff_t(size_t(r0 + t) * V),
                     rows.begin() + std::ptrdiff_t(size_t(r0 + t + 1) * V));
        kept[r].push_back(t < j ? drafts[r][t] : ids[r0 + j]);
      }
      held[r] = {j, ids[r0 + j]};
    }
    holding = true;
  }
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.commit(held[r].first, held[r].second, true);
    e.reset();
  }
  int bad = 0;
  std::vector<float> one(V);
  for (uint32_t r = 0; r < n; ++r) {
    e.select(slots[r]);
    e.prefill(prompts[r]);
    CHECK_EQ(e.pending(), kept[r][0]);
    const uint32_t m = uint32_t(lg[r].size() / V);
    int first = -1;
    for (uint32_t t = 0; t < m && first < 0; ++t) {
      e.verify(0);
      e.read_logits_into(one.data(), 1);
      if (std::memcmp(one.data(), lg[r].data() + size_t(t) * V, size_t(V) * 4) != 0) first = int(t);
      e.commit(0, kept[r][t + 1]);
    }
    e.reset();
    std::printf("dflash seqs: %s: request %u (slot %u): %u rounds, %u kept rows %s the plain steps alone%s\n", what, r,
                slots[r], rounds, m, first < 0 ? "bitwise" : "DIFFER from",
                first < 0 ? "" : (" from kept row " + std::to_string(first)).c_str());
    if (first >= 0) ++bad;
  }
  return bad;
}

// The batched draft of every request at K 3 in one list (tp past 8 requests; a drafter whose one pass takes eight: the
// first four of each session group) against the same requests drafted a session group at a time from the same state: each
// request's readback word for word. The number of requests that differ.
int one_list_drafts(rq::Qwen4ExpTpEngine& e, const std::vector<Ids>& prompts) {
  constexpr uint32_t K = 3;
  const uint32_t N = uint32_t(prompts.size()), g1 = rq::rows_group1(N);
  std::vector<rq::Qwen4ExpTpEngine::DraftRun> all;
  std::vector<runtime::TapDrafter::DraftRun> runs;
  for (uint32_t r = 0; r < N; ++r) {
    e.select(r);
    e.reset();
    e.prefill(prompts[r]);
    runs.push_back({r, K, 0.0f, 0});
  }
  // one pass over both session groups: every request, or four of each group
  if (e.tap_drafter()->draft_passes_of(runs).size() != 1)
    std::erase_if(runs, [&](const auto& x) { return x.slot >= g1 ? x.slot - g1 >= 4 : x.slot >= 4; });
  CHECK_EQ(e.tap_drafter()->draft_passes_of(runs).size(), size_t(1));
  for (const auto& x : runs) all.push_back({x.slot, K, 0.0f, 0});
  const uint32_t n = uint32_t(all.size());
  const auto split = std::find_if(all.begin(), all.end(), [&](const auto& x) { return x.slot >= g1; });
  const auto words = [&](uint32_t r) {   // k, anchor and pos, then each draft's id, choice, candidates and scores
    const runtime::dflash::DFlashDraftOut& o = e.tap_readback(r);
    std::vector<uint32_t> w{o.k, o.anchor, o.pos};
    for (uint32_t j = 0; j < K; ++j) {
      w.insert(w.end(), {o.ids[j], o.chosen[j]});
      w.insert(w.end(), o.cand[j], o.cand[j] + o.kTopK);
      for (const float* f : {o.unary[j], o.scores[j]}) {
        std::array<uint32_t, runtime::dflash::DFlashDraftOut::kTopK> bits;
        std::memcpy(bits.data(), f, sizeof bits);
        w.insert(w.end(), bits.begin(), bits.end());
      }
    }
    return w;
  };
  std::vector<std::vector<uint32_t>> one(n);
  e.draft_tap_rows(all);
  for (uint32_t i = 0; i < n; ++i) one[i] = words(all[i].slot);
  e.draft_tap_rows({all.begin(), split});
  e.draft_tap_rows({split, all.end()});
  int bad = 0;
  for (uint32_t i = 0; i < n; ++i) bad += one[i] != words(all[i].slot);
  std::printf("dflash seqs: %u requests' drafts at K %u in one list: %s\n", n, K,
              bad ? "DIFFER from their groups' lists" : "bitwise their groups' lists");
  std::vector<Run> on(n);
  std::vector<uint32_t> slots;
  for (const auto& x : all) slots.push_back(x.slot);
  rows_round(e, on.data(), std::vector<uint32_t>(n, K), slots);   // the step goes on from them
  for (uint32_t r = 0; r < N; ++r) {
    e.select(r);
    e.reset();
  }
  e.select(0);
  return bad;
}

template <class E>
int run(E& e, runtime::dflash::DFlashDrafter& d, const model::DFlashDesc& dd, loader::DraftFormat f, const Ids& base,
        double floor) {
  int bad = 0;
  const size_t more = d.buffers().bytes() - d.buffers().sz.total();
  const size_t plan = rq::dflash_seqs_bytes(dd, e.model().desc.hidden, e.model().desc.vocab, e.max_len(), f, e.seqs());
  std::printf("dflash seqs: the drafter's further sessions %zu B, planned %zu B\n", more, plan);
  if (more != plan) {
    std::fprintf(stderr, "dflash seqs: the drafter's sessions are not their plan\n");
    ++bad;
  }
  const Ids p0(base.begin(), base.begin() + 1500);
  const Ids p1(base.end() - 3000, base.end());
  Snapshot s;
  s.at = E::kBlock;
  e.select(0);
  e.reset();
  e.prefill(Ids(p1.begin(), p1.begin() + s.at));
  s.state.resize(e.state_bytes());
  s.kv.resize(e.kv_bytes(s.at));
  e.save_state(s.state.data());
  e.save_kv(0, s.at, s.kv.data());
  const auto start = [&](uint32_t r) {
    if (r == 0)
      e.prefill(p0);
    else
      restore(e, s, p1);
  };
  const auto reset_both = [&] {
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      e.reset();
    }
  };
  Run alone[2], both[2], flight[2];
  reset_both();
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    start(r);
    rounds(e, alone[r]);
    e.reset();
  }
  // interleaved on one thread: a round of each in turn
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    start(r);
    both[r].ids.push_back(e.pending());
  }
  for (uint32_t i = 0; i < kRounds; ++i)
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      round(e, both[r]);
    }
  reset_both();
  // in flight: each on its own thread, request 1 restoring and prefilling while request 0 decodes
  {
    std::exception_ptr err[2];
    std::barrier go(2);
    std::vector<std::thread> th;
    for (uint32_t r = 0; r < 2; ++r)
      th.emplace_back([&, r] {
        try {
          e.bind(r);
          if (r == 0) start(0);
          go.arrive_and_wait();
          if (r == 1) start(1);
          rounds(e, flight[r]);
        } catch (...) {
          err[r] = std::current_exception();
          go.arrive_and_drop();
        }
      });
    for (std::thread& t : th) t.join();
    for (const std::exception_ptr& x : err)
      if (x) std::rethrow_exception(x);
  }
  reset_both();
  // held: request 0's round held across request 1's calls (b70-serve's lone round: its commit waits in the request's
  // adapter until the request's next call) - request 0 drafts and verifies, request 1 prefills its prompt to its last
  // id and replays that id (the prefix cache's split-last: a one-row verify on its own lists and drafter session), then
  // request 0 commits and goes on
  Run held;
  {
    e.select(0);
    start(0);
    held.ids.push_back(e.pending());
    const uint32_t k = std::min(e.max_draft(), e.max_verify_k());
    const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
    const Ids dr(o.ids, o.ids + k);
    e.verify(k);
    const Ids v(e.verify_ids(), e.verify_ids() + k + 1);
    e.select(1);
    e.prefill(Ids(p1.begin(), p1.end() - 1));
    e.ingest({p1.back()});
    e.select(0);
    uint32_t j = 0;
    while (j < k && dr[j] == v[j]) ++j;
    held.drafts.insert(held.drafts.end(), dr.begin(), dr.end());
    held.ids.insert(held.ids.end(), v.begin(), v.begin() + j + 1);
    e.commit(j, v[j], true);
    for (uint32_t i = 1; i < kRounds; ++i) round(e, held);
  }
  reset_both();
  e.select(0);
  {
    const char* w = differs(held, alone[0]);
    std::printf("dflash seqs: request 0's round held across request 1's prompt and split-last replay: %s\n",
                w ? "DIFFERS from itself alone" : "bitwise itself alone");
    if (w) {
      std::fprintf(stderr, "dflash seqs: request 0's round held across request 1's calls: its %s differ\n", w);
      ++bad;
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    // the drafts kept: every round adds its kept drafts and one id more, after the pending id
    const double kept = 100.0 * double(alone[r].ids.size() - 1 - kRounds) / double(alone[r].drafts.size());
    std::printf("dflash seqs: request %u (%zu ids, %zu drafts alone, %.1f%% kept)\n", r, alone[r].ids.size(),
                alone[r].drafts.size(), kept);
    if (r == 0 && kept < floor) {
      std::fprintf(stderr, "dflash seqs: request 0 keeps %.1f%% of its drafts, under the floor of %.1f%%\n", kept,
                   floor);
      ++bad;
    }
    for (const auto& [what, x] : {std::pair{"interleaved with the other", &both[r]},
                                  std::pair{"in flight beside the other", &flight[r]}}) {
      const char* w = differs(*x, alone[r]);
      std::printf("dflash seqs: request %u %s: %s\n", r, what, w ? "DIFFERS from itself alone" : "bitwise itself alone");
      if (w) {
        std::fprintf(stderr, "dflash seqs: request %u %s: its %s differ\n", r, what, w);
        ++bad;
      }
    }
  }
  // both requests' prompts in one prompt pass (prefill_runs), each head after it: each request bitwise itself alone
  // (its prompt prefilled alone, at one chunk), its drafts too - the drafter's taps of its rows into its own ring
  {
    const uint32_t L = 1500;
    const auto prompt = [&](uint32_t r) { return Ids(base.begin() + r * 256, base.begin() + r * 256 + L); };
    if (2 * L > e.model().pf_rows) {
      std::printf("dflash seqs: the prompt pass needs %u rows a pass, the scratch has %u: not run\n", 2 * L,
                  e.model().pf_rows);
    } else {
      Run alone_p[2], pass[2];
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        e.reset();
        e.prefill(prompt(r));
        rounds(e, alone_p[r]);
        e.reset();
      }
      const Ids p[2] = {prompt(0), prompt(1)};
      std::vector<typename E::PrefillRunIn> in;
      for (uint32_t r = 0; r < 2; ++r) in.push_back({r, p[r].data(), L, true});
      e.prefill_runs(in);
      for (uint32_t r = 0; r < 2; ++r) e.prefill_head(r);
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        rounds(e, pass[r]);
      }
      reset_both();
      e.select(0);
      for (uint32_t r = 0; r < 2; ++r) {
        const char* w = differs(pass[r], alone_p[r]);
        std::printf("dflash seqs: request %u's prompt in one pass with the other's: %s\n", r,
                    w ? "DIFFERS from itself alone" : "bitwise itself alone");
        if (w) {
          std::fprintf(stderr, "dflash seqs: request %u's prompt in one pass: its %s differ\n", r, w);
          ++bad;
        }
      }
    }
  }
  // one short prompt alone in a call with its snapshot point on the 64-position grid (b70-serve's cold prompt beside
  // the prefix cache: one pass, its two parts split there): its state after its head and its rounds bitwise the prompt
  // prefilled alone, and request 1 restored from the point's snapshot (the prefix cache hit) then given the rest
  // bitwise too
  {
    const Ids p(base.begin(), base.begin() + 94);
    std::vector<uint8_t> whole(e.state_bytes()), got(e.state_bytes());
    Run alone_s, pass_s, hit_s;
    e.select(0);
    e.reset();
    e.prefill(p);
    e.save_state(whole.data());
    rounds(e, alone_s);
    e.reset();
    const std::vector<typename E::PrefillRunIn> in{{0, p.data(), uint32_t(p.size()), true, 64}};
    e.prefill_runs(in);
    Snapshot snap;
    snap.at = 64;
    snap.state.resize(e.state_bytes());
    snap.kv.resize(e.kv_bytes(64));
    e.snap_view(true);
    e.save_state(snap.state.data());
    e.save_kv(0, 64, snap.kv.data());
    e.snap_view(false);
    e.prefill_head(0);
    e.save_state(got.data());
    const bool end_ok = got == whole;
    rounds(e, pass_s);
    e.reset();
    e.select(1);
    e.reset();
    restore(e, snap, p);
    rounds(e, hit_s);
    e.reset();
    e.select(0);
    const char* w = differs(pass_s, alone_s);
    const char* wh = differs(hit_s, alone_s);
    std::printf("dflash seqs: one 94-id prompt in a call with its snapshot point at 64: its state after its head %s, "
                "its rounds %s; restored at 64 in another request, its rounds %s\n", end_ok ? "bitwise" : "DIFFERS",
                w ? "DIFFER from itself alone" : "bitwise itself alone", wh ? "DIFFER from it alone" : "bitwise it alone");
    if (!end_ok || w || wh) {
      std::fprintf(stderr, "dflash seqs: the call with a snapshot point differs from the prompt alone\n");
      ++bad;
    }
  }
  // all N requests' prompts in one call as b70-serve packs a burst (prefill_runs; on tp passes of the scratch's rows,
  // a run that crosses from one pass to the next cut on the 64-position grid), each head after it: short completions
  // beside long tool-call conversations, the lengths cut to the room the scheduler leaves and to each request's share
  // of the KV page pool (less its rounds' ids). Each request's state after its head, and its rounds, bitwise itself
  // alone (its prompt prefilled alone, in prefill()'s own chunks)
  if (e.seqs() > 2) {
    constexpr bool tp = std::is_same_v<E, rq::Qwen4ExpTpEngine>;
    const uint32_t n = e.seqs(), cap = e.model().pf_rows, passes = tp ? rq::kTpPfChunks : 1;
    const uint32_t room = passes * cap - (passes - 1) * rq::kGdnChunk;
    const uint32_t most = e.kv_pool_pages() ? e.kv_pool_pages() / n * runtime::kKvPage - 256 : UINT32_MAX;
    constexpr uint32_t kLens[8] = {45, 2100, 60, 1700, 2500, 50, 1300, 2300};
    uint64_t sum = 0;
    for (uint32_t r = 0; r < n; ++r) sum += kLens[r % 8];
    std::vector<Ids> ps(n);
    for (uint32_t r = 0; r < n; ++r) {
      const uint32_t L = std::clamp<uint32_t>(
          uint32_t(sum > room ? kLens[r % 8] * uint64_t(room) / sum : kLens[r % 8]), 1, most);
      const size_t at = size_t(r) * 256 % (base.size() - L);
      ps[r].assign(base.begin() + std::ptrdiff_t(at), base.begin() + std::ptrdiff_t(at + L));
    }
    std::vector<typename E::PrefillRunIn> in;
    uint32_t total = 0;
    for (uint32_t r = 0; r < n; ++r) {
      in.push_back({r, ps[r].data(), uint32_t(ps[r].size()), true});
      total += uint32_t(ps[r].size());
    }
    uint32_t n_pass = 1, crossed = 0;
    if constexpr (tp) {
      std::vector<rq::TpPassRun> tr;
      for (uint32_t r = 0; r < n; ++r) tr.push_back({0, uint32_t(ps[r].size()), 0});
      const auto pp = rq::tp_pass_parts(tr, cap, passes);
      n_pass = uint32_t(pp.size());
      for (const auto& pass : pp)
        for (const rq::TpPassPart& t : pass) crossed += t.pos != 0;
    }
    std::vector<std::vector<uint8_t>> st_alone(n);
    std::vector<Run> alone_b(n), pass_b(n);
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.reset();
      e.prefill(ps[r]);
      st_alone[r].resize(e.state_bytes());
      e.save_state(st_alone[r].data());
      rounds(e, alone_b[r]);
      e.reset();
    }
    e.prefill_runs(in);
    for (uint32_t r = 0; r < n; ++r) e.prefill_head(r);
    std::vector<uint8_t> st(e.state_bytes());
    std::vector<size_t> st_first(n, SIZE_MAX);
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.save_state(st.data());
      const auto m = std::mismatch(st.begin(), st.end(), st_alone[r].begin());
      if (m.first != st.end()) st_first[r] = size_t(m.first - st.begin());
      rounds(e, pass_b[r]);
    }
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.reset();
    }
    e.select(0);
    std::printf("dflash seqs: all %u prompts in one call (%u rows, %u pass(es) of %u rows, %u run(s) crossing a pass)\n",
                n, total, n_pass, cap, crossed);
    const size_t ring_at = st.size() - d.ring_bytes();
    for (uint32_t r = 0; r < n; ++r) {
      const char* w = differs(pass_b[r], alone_b[r]);
      const std::string where = st_first[r] == SIZE_MAX ? "bitwise"
                                : "DIFFERS from byte " + std::to_string(st_first[r]) + " of " +
                                      std::to_string(st.size()) + (st_first[r] >= ring_at ? " (the drafter's ring)" : "");
      std::printf("dflash seqs: request %u (%zu ids) in the call of all: state after its head %s its state alone; its "
                  "rounds %s\n", r, ps[r].size(), where.c_str(), w ? "DIFFER from itself alone" : "bitwise itself alone");
      if (w || st_first[r] != SIZE_MAX) {
        std::fprintf(stderr, "dflash seqs: request %u's prompt in the call of all differs from alone\n", r);
        ++bad;
      }
    }
  }
  if (e.rows_built()) {   // the step of several requests against each alone at the row lists' K
    // A request can skip drafting for consecutive shared verifies. Its committed taps must still
    // reach the ring before the next verify overwrites them.
    std::vector<uint8_t> state(e.state_bytes()), ring[2];
    for (const bool defer : {false, true}) {
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        start(r);
      }
      for (uint32_t i = 0; i < 2; ++i) {
        e.verify_rows({{0, 0}, {1, 0}});
        for (uint32_t r = 0; r < 2; ++r) {
          e.select(r);
          e.commit(0, e.rows_ids()[r], defer);
        }
      }
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        e.save_state(state.data());
        const auto first = state.end() - d.ring_bytes();
        if (!defer) {
          ring[r].assign(first, state.end());
        } else if (!std::equal(first, state.end(), ring[r].begin())) {
          std::fprintf(stderr, "dflash seqs: request %u lost committed rows when it skipped drafting\n", r);
          ++bad;
        }
      }
      reset_both();
      e.select(0);
    }
    for (const uint32_t k : {3u, e.rows_max_k(2)}) {
      Run alone_k[2], rows[2];
      std::vector<uint8_t> alone_state[2];
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        start(r);
        rounds(e, alone_k[r], k);
        alone_state[r].resize(e.state_bytes());
        e.save_state(alone_state[r].data());
        e.reset();
      }
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        start(r);
        rows[r].ids.push_back(e.pending());
      }
      for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows, {k, k});
      // each request's state after the row steps (the flush replays its pending rows) against its state alone
      for (uint32_t r = 0; r < 2; ++r) {
        e.select(r);
        e.save_state(state.data());
        const bool same = state == alone_state[r];
        std::printf("dflash seqs: request %u's state after the row lists' step at K %u: %s\n", r, k,
                    same ? "bitwise its state alone" : "DIFFERS from its state alone");
        if (!same) {
          std::fprintf(stderr, "dflash seqs: request %u's state after the row lists' step at K %u differs\n", r, k);
          ++bad;
        }
      }
      reset_both();
      e.select(0);
      bad += compare(rows, alone_k, 2, k);
    }
    // all N requests in one step at K 3, each its own prompt
    const uint32_t n = e.seqs();
    if (n > 2) {
      // (past 8 requests closer starts and shorter depths: sixteen prompts within the 4096 ids)
      const uint32_t step = n > 8 ? 128 : 256, grow = n > 8 ? 80 : 190;
      const auto prompt = [&](uint32_t r) { return Ids(base.begin() + r * step, base.begin() + r * step + 1500); };
      // each row list's rows against the plain steps alone, logits bitwise: all N at K 3, two at K 3 and at their
      // deepest K, three with the middle one at its deepest
      {
        std::vector<Ids> ps;
        std::vector<uint32_t> all(n);
        for (uint32_t r = 0; r < n; ++r) {
          ps.push_back(prompt(r));
          all[r] = r;
        }
        bad += row_logits(e, ps, std::vector<uint32_t>(n, 3), all, "all at K 3");
        if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)
          if (n > 8) bad += one_list_drafts(e, ps);
        bad += row_logits(e, {ps[0], ps[1]}, {3, 3}, {0, 1}, "two at K 3");
        bad += row_logits(e, {ps[0], ps[1]}, {e.rows_max_k(2), e.rows_max_k(2)}, {0, 1}, "two at their deepest K");
        bad += row_logits(e, {ps[0], ps[1], ps[2]}, {3, e.rows_max_k(3), 3}, {0, 1, 2}, "three, one at its deepest K");
        if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)
          if (rq::rows_group1(n) != 0)
            bad += row_logits(e, {ps[1], ps[3], ps[n - 1]}, {3, 3, 3}, {1, 3, n - 1},
                              n > 8 ? "both groups, the 16-row row card" : "both groups, the 32-row list");
        // past 8 requests a step of 2..4 on the 16-row row card (two on the top slots, two across the halves at their
        // deepest K), a step of up to 8 not all in 0..7 the 32-row list over its own requests (eight on the top slots)
        if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)
          if (n > 8) {
            bad += row_logits(e, {ps[n - 2], ps[n - 1]}, {3, 3}, {n - 2, n - 1}, "two on the top slots, the 16-row row card");
            bad += row_logits(e, {ps[3], ps[n - 4]}, {e.rows_max_k(2), e.rows_max_k(2)}, {3, n - 4},
                              "two across the halves at their deepest K, the 16-row row card");
            std::vector<Ids> top(ps.end() - 8, ps.end());
            std::vector<uint32_t> top_slots(8);
            std::iota(top_slots.begin(), top_slots.end(), n - 8);
            bad += row_logits(e, top, std::vector<uint32_t>(8, 3), top_slots, "eight on the top slots, a list of their own");
          }
        // the served deal's mixes (each request's K by its drafts' kept odds, down to its pending id alone) and
        // requests at different depths
        std::vector<Ids> deep;
        std::vector<uint32_t> mixed(n);
        for (uint32_t r = 0; r < n; ++r) {
          deep.push_back(Ids(base.begin() + r * step, base.begin() + r * step + 700 + r * grow));   // within a page each
          mixed[r] = (r * 3 + 1) % 4;
        }
        bad += row_logits(e, ps, mixed, all, "all, K mixed 0..3");
        bad += row_logits(e, deep, mixed, all, "all at their own depths, K mixed 0..3");
        bad += row_logits(e, deep, std::vector<uint32_t>(n, 0), all, "all at K 0");
        // past 4 requests (a step over both groups) the narrow lists where they are built: every request at 1 or 2 rows,
        // all at K 1, K mixed 0..1, all but the last (it idles in the list); past 8 six in 0..5 (the lists over 0..7)
        bad += row_logits(e, deep, std::vector<uint32_t>(n, 1), all, "all at K 1");
        {
          std::vector<uint32_t> low(n);
          for (uint32_t r = 0; r < n; ++r) low[r] = r % 2;
          bad += row_logits(e, deep, low, all, "all, K mixed 0..1");
        }
        if (n > 4) {
          const std::vector<Ids> head(deep.begin(), deep.end() - 1);
          const std::vector<uint32_t> heads(all.begin(), all.end() - 1);
          bad += row_logits(e, head, std::vector<uint32_t>(n - 1, 0), heads, "all but the last at K 0");
          bad += row_logits(e, head, std::vector<uint32_t>(n - 1, 1), heads, "all but the last at K 1");
        }
        if (n > 8) {
          const std::vector<Ids> six(deep.begin(), deep.begin() + 6);
          const std::vector<uint32_t> sixs(all.begin(), all.begin() + 6);
          bad += row_logits(e, six, std::vector<uint32_t>(6, 0), sixs, "six in 0..5 at K 0");
          bad += row_logits(e, six, {1, 0, 1, 1, 0, 1}, sixs, "six in 0..5, K mixed 0..1");
        }
        if (n >= 4) bad += row_logits(e, {deep[0], deep[1], deep[2], deep[3]}, {0, 2, 3, 1}, {0, 1, 2, 3}, "four, K mixed");
        bad += row_logits(e, {deep[0], deep[1]}, {e.rows_max_k(2), 0}, {0, 1}, "two, one at K 0");
        bad += row_logits(e, {deep[0], deep[1]}, {5, 2}, {0, 1}, "two at K 5 and 2");
        bad += row_logits(e, {deep[0], deep[1], deep[2]}, {0, e.rows_max_k(3), 1}, {0, 1, 2}, "three, K 0 / deepest / 1");
        bad += rounds_logits(e, ps, all, 12, {3, 3, 0, 2, 3, 1, 7}, "all, 12 rounds, K mixed");
        bad += rounds_logits(e, ps, all, 12, {3}, "all, 12 rounds at K 3");
      }
      std::vector<Run> alone_n(n), rows_n(n);
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.reset();
        e.prefill(prompt(r));
        rounds(e, alone_n[r], 3);
        e.reset();
      }
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.prefill(prompt(r));
        rows_n[r].ids.push_back(e.pending());
      }
      for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows_n.data(), std::vector<uint32_t>(n, 3));
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.reset();
      }
      e.select(0);
      bad += compare(rows_n.data(), alone_n.data(), n, 3);
      // the lists captured again to reach just past the requests' positions (rows_reach): the same ids
      {
        std::vector<Run> again(n);
        uint32_t deepest = 0;
        for (uint32_t r = 0; r < n; ++r) {
          e.select(r);
          e.prefill(prompt(r));
          again[r].ids.push_back(e.pending());
          deepest = std::max(deepest, e.pos());
        }
        e.set_rows_reach(1024);
        double ms[2] = {};   // the round that captures, the next one
        for (uint32_t i = 0; i < kRounds; ++i) {
          const auto t0 = std::chrono::steady_clock::now();
          rows_round(e, again.data(), std::vector<uint32_t>(n, 3));
          if (i < 2) ms[i] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        }
        std::printf("dflash seqs: the lists captured again to %u positions, the requests' deepest %u: that round %.0f ms, "
                    "the next %.0f\n", e.rows_reached(), deepest, ms[0], ms[1]);
        bad += e.rows_reached() < deepest || e.rows_reached() >= e.max_len();
        for (uint32_t r = 0; r < n; ++r) {
          e.select(r);
          e.reset();
        }
        e.select(0);
        bad += compare(again.data(), alone_n.data(), n, 3);
      }
      // request 0 ends: its snapshot's copies run beside the others' next steps (snap_beside) - the bytes a snapshot
      // taken with nothing beside it reads, and each of the others against itself alone
      {
        std::vector<Run> on(n);
        for (uint32_t r = 0; r < n; ++r) {
          e.select(r);
          e.prefill(prompt(r));
          on[r].ids.push_back(e.pending());
        }
        rows_round(e, on.data(), std::vector<uint32_t>(n, 3));   // its commit deferred, its rows not yet in its state
        e.select(0);
        const uint32_t at = e.pos();
        std::array<Snapshot, 2> snap;
        for (Snapshot& x : snap) x = {at, std::vector<uint8_t>(e.state_bytes()), std::vector<uint8_t>(e.kv_bytes(at))};
        e.snap_beside(true);
        e.save_state(snap[0].state.data());
        e.save_kv(0, at, snap[0].kv.data());
        e.snap_beside(false);
        std::vector<uint32_t> rest(n - 1);
        std::iota(rest.begin(), rest.end(), 1u);
        for (uint32_t i = 1; i < kRounds; ++i) rows_round(e, on.data() + 1, std::vector<uint32_t>(n - 1, 3), rest);
        e.snap_beside_wait();
        e.select(0);
        e.save_state(snap[1].state.data());
        e.save_kv(0, at, snap[1].kv.data());
        const bool same = snap[0].state == snap[1].state && snap[0].kv == snap[1].kv;
        std::printf("dflash seqs: request 0's end snapshot at %u beside the others' steps: %s\n", at,
                    same ? "the bytes of one alone" : "DIFFERS from one alone");
        bad += !same;
        for (uint32_t r = 0; r < n; ++r) {
          e.select(r);
          e.reset();
        }
        e.select(0);
        bad += compare(on.data() + 1, alone_n.data() + 1, n - 1, 3);
      }
      // three requests: request 1 at its deepest K (8 rows), 0 and 2 at K 3 (4 rows) - each against itself alone at
      // its K (the 3-request list with one 8-row run, rows_max_k(3))
      if (n >= 3 && e.rows_max_k(3) > rq::kMaxDraft) {
        const uint32_t kw = e.rows_max_k(3);
        Run wide_alone, rows3[3];
        e.select(1);
        e.reset();
        e.prefill(prompt(1));
        rounds(e, wide_alone, kw);
        e.reset();
        for (uint32_t r = 0; r < 3; ++r) {
          e.select(r);
          e.prefill(prompt(r));
          rows3[r].ids.push_back(e.pending());
        }
        for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows3, {3, kw, 3});
        for (uint32_t r = 0; r < 3; ++r) {
          e.select(r);
          e.reset();
        }
        e.select(0);
        bad += compare(&rows3[1], &wide_alone, 1, kw);
        for (uint32_t r : {0u, 2u}) bad += compare(&rows3[r], &alone_n[r], 1, 3);
      }
      // tp past 4 requests: a step over both row groups, the 32-row list (where built) with requests that do not
      // step (no rows in it, their state untouched) - requests 1, 3 and the last at K 3 each against itself alone,
      // then request 0, idle through those steps, alone against itself alone
      if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) {
        if (rq::rows_group1(n) != 0) {
          const std::vector<uint32_t> who{1, 3, n - 1};
          std::vector<Run> rows_w(who.size()), alone_w;
          Run idle;
          for (uint32_t r : {0u, 1u, 3u, n - 1}) {
            e.select(r);
            e.prefill(prompt(r));
          }
          for (size_t i = 0; i < who.size(); ++i) {
            e.select(who[i]);
            rows_w[i].ids.push_back(e.pending());
            alone_w.push_back(alone_n[who[i]]);
          }
          for (uint32_t i = 0; i < kRounds; ++i) rows_round(e, rows_w.data(), {3, 3, 3}, who);
          e.select(0);
          rounds(e, idle, 3);
          for (uint32_t r : {0u, 1u, 3u, n - 1}) {
            e.select(r);
            e.reset();
          }
          e.select(0);
          bad += compare(rows_w.data(), alone_w.data(), uint32_t(who.size()), 3);
          bad += compare(&idle, &alone_n[0], 1, 3);
        }
      }
    }
  }
  std::printf("dflash seqs %s\n", bad ? "FAILED" : "OK");
  return bad;
}
// A step of n - 1 requests with no page free (the other requests hold the rest), request 0's k + 1 rows ending at its
// page's end - the pages the scheduler took for its K - and the rows its list pads it to past it: no request fails, no
// page is taken, and each request's argmaxes are its own verify's. Then two more rounds once the pages are free.
template <class E>
int run_full_pool(E& e, const Ids& base) {
  const uint32_t n = e.seqs(), some = n - 1;
  int bad = 0;
  std::vector<std::vector<uint32_t>> mixes = {std::vector<uint32_t>(some, 2), std::vector<uint32_t>(some, 1),
                                              std::vector<uint32_t>(some, 0)};
  if (some == 2) mixes.push_back({5, 7});   // the lists of 8 rows a request
  if (some == 2) mixes.push_back({2, 5});
  for (const std::vector<uint32_t>& ks : mixes) {
    const auto run = [&](bool rows) {
      std::vector<Ids> got(some);
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.reset();
      }
      for (uint32_t r = 0; r < some; ++r) {
        const uint32_t len = r == 0 ? runtime::kKvPage - ks[0] - 1 : 300 + 20 * r;
        e.select(r);
        e.prefill(Ids(base.begin() + 100 * r, base.begin() + 100 * r + len));
        CHECK(e.take_pages(e.pos() + ks[r] + 1));
      }
      for (uint32_t r = n - 1; r > 0; --r) {   // a request holds its context's pages at most
        e.select(r);
        CHECK(e.take_pages(std::min(e.max_len(), (e.pages_held(r) + e.pages_free()) * runtime::kKvPage)));
      }
      e.select(0);   // the deepest a lookup's drafts may go there, whatever K the drafter was dealt
      CHECK_EQ(e.max_verify_k(), ks[0]);
      for (uint32_t step = 0; step < 3; ++step) {
        if (step == 0) CHECK_EQ(e.pages_free(), 0u);
        std::vector<typename E::Run> v;
        for (uint32_t r = 0; r < some; ++r) {
          e.select(r);
          CHECK(e.take_pages(e.pos() + ks[r] + 1));
          for (uint32_t i = 0; i < ks[r]; ++i) e.set_draft_input(i, base[100 * r + 7 * i + step]);
          v.push_back({r, ks[r]});
        }
        if (rows) e.verify_rows(v);
        for (uint32_t r = 0; r < some; ++r) {
          e.select(r);
          if (!rows) e.verify(ks[r]);
          got[r].insert(got[r].end(), e.verify_ids(), e.verify_ids() + ks[r] + 1);
        }
        for (uint32_t r = 0; r < some; ++r) {
          e.select(r);
          e.commit(0, e.verify_ids()[0], true);
        }
        if (step == 0) {
          bad += e.pages_held(0) != 1 || e.pages_free() != 0;
          e.select(n - 1);
          e.reset();
        }
      }
      return got;
    };
    const std::vector<Ids> alone = run(false), got = run(true);
    for (uint32_t r = 0; r < some; ++r) bad += got[r] != alone[r];
    std::printf("full pool: %u requests, request 0 at K %u at its page's end with no page free: %s\n", some, ks[0],
                bad ? "DIFFERS" : "each its own verify's ids");
  }
  for (uint32_t r = 0; r < n; ++r) {
    e.select(r);
    e.reset();
  }
  std::printf("full pool: %s\n", bad ? "FAILED" : "OK");
  return bad;
}
int run_refused(rq::Qwen4ExpTpEngine& e, const Ids& base) {
  const std::vector<uint32_t> ks{3, 3};
  std::array<Snapshot, 2> snap;
  std::array<uint32_t, 2> pend{};
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    e.reset();
    e.prefill(Ids(base.begin() + r * 256, base.begin() + r * 256 + 1500));
    snap[r] = {e.pos(), std::vector<uint8_t>(e.state_bytes()), std::vector<uint8_t>(e.kv_bytes(e.pos()))};
    pend[r] = e.pending();
    e.save_state(snap[r].state.data());
    e.save_kv(0, snap[r].at, snap[r].kv.data());
  }
  const auto restored = [&] {   // both requests at their prompts' ends
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      e.load_state(snap[r].state.data(), snap[r].at);
      e.load_kv(0, snap[r].at, snap[r].kv.data());
      e.set_token(pend[r]);
    }
    e.select(0);
  };
  const auto go_on = [&] {
    restored();
    std::array<Run, 2> got;
    for (uint32_t i = 0; i < 8; ++i) rows_round(e, got.data(), ks);
    return got;
  };
  const std::array<Run, 2> clean = go_on();
  int bad = 0;
  const auto check = [&](const char* what, int main, int side, const std::function<void()>& call) {
    bad += !submit_refused(what, main, side, call);
    const std::array<Run, 2> got = go_on();
    for (uint32_t r = 0; r < 2; ++r) {
      const char* d = differs(got[r], clean[r]);
      std::printf("refused: request %u restored after it: %s%s\n", r, d ? "DIFFERS: " : "the clean run's ids and drafts",
                  d ? d : "");
      bad += d != nullptr;
    }
  };
  const std::vector<rq::Qwen4ExpTpEngine::DraftRun> d{{0, 3, 0.0f, 0}, {1, 3, 0.0f, 0}};
  const std::vector<rq::Qwen4ExpTpEngine::Run> v{{0, 3}, {1, 3}};
  for (int card = 0; card < 2; ++card) {   // the drafts' two submits come from one thread, card 0's first
    const std::string on = " on card " + std::to_string(card);
    restored();
    check(("a request's draft" + on).c_str(), 1 + card, 0, [&] { e.draft_tap(3, 0.0f, 0); });
    restored();
    check(("the batched draft" + on).c_str(), 1 + card, 0, [&] { e.draft_tap_rows(d); });
    restored();
    e.draft_tap_rows(d);
    check(("the verify over both requests" + on).c_str(), card == 0, card == 1, [&] { e.verify_rows(v); });
  }
  // a verify over both that outlasts its wait: while it runs neither request is reset nor steps, and restored after it
  // both write the clean run's ids
  restored();
  e.draft_tap_rows(d);
  const auto error = [](const std::function<void()>& call) {
    try {
      call();
    } catch (const std::exception& x) {
      return std::string(x.what());
    }
    return std::string("NO ERROR");
  };
  const uint32_t ms = e.set_timeout(1);
  const std::string late = error([&] { e.verify_rows(v); }), held = error([&] { e.reset(); });
  e.set_timeout(ms);
  bad += late.find("did not finish within 1 ms") == std::string::npos;
  bad += held.find("is still running after 1 ms") == std::string::npos;
  const std::array<Run, 2> got = go_on();
  for (uint32_t r = 0; r < 2; ++r) {
    const char* x = differs(got[r], clean[r]);
    std::printf("late: request %u restored after it: %s%s\n", r, x ? "DIFFERS: " : "the clean run's ids and drafts", x ? x : "");
    bad += x != nullptr;
  }
  std::printf("late: the verify: %s\nlate: a reset beside it: %s\n", late.c_str(), held.c_str());
  std::printf("dflash seqs refused: %s\n", bad ? "FAILED" : "OK");
  return bad;
}

// A prompt read in cut calls beside a decoding request (tests/runtime/cut_calls.h): one pass of at most and of more than
// the small GEMM's rows, and on two cards two passes in flight.
template <class E>
int run_cuts(E& e, const Ids& base) {
  constexpr bool tp = std::is_same_v<E, rq::Qwen4ExpTpEngine>;
  const Ids ids(base.begin(), base.begin() + 4032);
  e.select(1);
  e.reset();
  e.prefill(Ids(base.begin(), base.begin() + 500));
  Run other;
  CutHooks<E> h;
  h.prefill = [&](std::span<const uint32_t> s) {
    e.prefill(Ids(s.begin(), s.end()));
    return e.pending();
  };
  h.run = [&](const typename E::PrefillRunIn& r, uint32_t cap) {
    if constexpr (tp) e.prefill_runs(std::span(&r, 1), cap);
    else e.prefill_runs(std::span(&r, 1));
    if (!r.last) return 0u;
    e.prefill_head(r.slot);
    e.select(r.slot);
    return e.pending();
  };
  h.follow = [&](uint32_t) {
    Run r;
    rounds(e, r);
    r.ids.insert(r.ids.end(), r.drafts.begin(), r.drafts.end());
    return r.ids;
  };
  h.beside = [&] { round(e, other); };
  std::vector<CutCase> cases{{448, 0}, {1344, 0}};
  if (tp) cases.push_back({2688, 1344});
  const int bad = cut_calls(e, 0, ids, cases, h);
  std::printf("dflash seqs cuts: %s\n", bad ? "FAILED" : "OK");
  return bad;
}
template <class E>
int run_pause(E& e, uint32_t vocab, const Ids& base) {
  cli::SlotsEngineT<E> se(e, vocab, std::min(7u, e.max_draft()), /*lookup=*/false, /*hooked=*/false, E::kMaxRows, true);
  const bool ok = pause_check::run(se, Ids(base.begin(), base.begin() + 1500), Ids(base.begin() + 1500, base.begin() + 2200),
                                   std::min(7u, e.max_draft()));
  std::printf("qwen4exp_dflash_seqs_test pause: %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}

// The drive holds the n-gram reads back longer than a step or a prompt chunk waits for its rows, under server::Scheduler
// as b70-serve runs it: a prompt's, about 6 s for all of them, and a step's, 2.5 s each, once each request has 20 ids. The
// call is given up, its requests are computed again, and every id is the one of the run without it, which comes second: a
// row read once is in the reader's cache. One request on the plain step, then two on the drafts' and the verify's lists.
template <class E>
int run_drive(E& e, uint32_t vocab, const Ids& base) {
  loader::Q4PleReader* const drive = e.model().ple_reader.get();
  if (!drive) {
    std::printf("SKIP: the n-gram table is in host memory\n");
    return 77;
  }
  const uint32_t k = std::min(7u, e.max_draft());
  struct Watched : cli::SlotsEngineT<E> {
    using cli::SlotsEngineT<E>::SlotsEngineT;
    uint32_t lost = 0;
    loader::Q4PleReader* drive = nullptr;
    bool state_lost(uint32_t slot) override {   // from the first lost request on the drive is fast again
      const bool l = cli::SlotsEngineT<E>::state_lost(slot);
      if (l) ++lost, drive->set_read_delay_us(0);
      return l;
    }
  } se(e, vocab, k, /*lookup=*/false, /*hooked=*/true, E::kMaxRows, true);
  se.drive = drive;
  constexpr uint32_t kPrompt = 900;
  pause_check::MallocAlloc alloc;
  struct Out {
    std::vector<Ids> ids = std::vector<Ids>(2);
    std::string error;
  };
  enum class Held { No, Prompt, Step };
  const auto run = [&](uint32_t n, uint32_t text, Held held) {
    Out r;
    server::PrefixSlots cache(se, size_t(8) << 30, alloc);
    server::SchedulerOptions o;
    o.spec.max_k = n == 1 ? 0 : k;
    se.set_spec(o.spec.max_k);
    se.lost = 0;
    if (held == Held::Prompt) {
      drive->landed(8192, 0.1);   // the pace of a fast drive: the lists are submitted before the rows have landed
      drive->set_read_delay_us(unsigned(6'000'000ull * drive->threads() / (uint64_t(kPrompt) * drive->heads())));
    }
    server::Scheduler s(se, o, &cache);
    for (uint32_t i = 0; i < n; ++i) {
      server::SchedRequest q;
      const auto at = base.begin() + 400 * text + 200 * i;
      q.prompt = Ids(at, at + kPrompt);
      q.max_tokens = 64;
      q.ignore_eos = true;
      q.sampling.greedy = true;
      q.on_token = [&r, i](uint32_t id) {
        r.ids[i].push_back(id);
        return true;
      };
      q.on_done = [&r](const server::Finish& f) { r.error += f.error; };
      CHECK(s.submit(std::move(q)) != nullptr);
    }
    bool armed = held != Held::Step;
    while (s.waiting() != 0 || s.active() != 0) {
      if (!armed && r.ids[0].size() >= 20 && (n == 1 || r.ids[1].size() >= 20)) {
        drive->set_read_delay_us(2'500'000);
        armed = true;
      }
      s.tick();
    }
    drive->set_read_delay_us(0);
    return r;
  };
  bool ok = true;
  uint32_t text = 0;
  for (const uint32_t n : {1u, 2u})
    for (const Held held : {Held::Prompt, Held::Step}) {
      const Out got = run(n, text, held);
      const uint32_t lost = se.lost;
      const Out want = run(n, text, Held::No);
      ++text;
      CHECK(want.error.empty() && want.ids[0].size() == 64 && want.ids[1].size() == (n == 1 ? 0u : 64u));
      const bool same = got.error.empty() && got.ids == want.ids;
      std::printf("drive: %u request%s, the rows of %s too late: %s, %s%s%s\n", n, n == 1 ? "" : "s",
                  held == Held::Prompt ? "a prompt" : "a step", lost ? "computed again" : "NOT GIVEN UP",
                  same ? "the same ids" : "OTHER IDS",
                  got.error.empty() ? "" : ": ", got.error.c_str());
      ok &= same && lost != 0;
    }
  std::printf("qwen4exp_dflash_seqs_test drive: %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}

// run_behind's requests: a 700-id prompt each (tests/runtime/behind_rounds.h).
template <class E>
int run_behind(E& e, const Ids& base) {
  const uint32_t n = e.seqs();
  std::vector<std::vector<uint32_t>> mixes = {std::vector<uint32_t>(n, 3), std::vector<uint32_t>(n, 1)};
  if (n == 2) mixes.push_back({7, 7});   // the lists of 8 rows a request
  if (n == 3) mixes.push_back({3, 7, 3});
  using Runs = std::vector<runtime::TapDrafter::DraftRun>;
  const auto runs = [](const Runs& d) {
    std::vector<typename E::DraftRun> v;
    for (const auto& x : d) v.push_back({x.slot, x.k, x.temperature, x.seed});
    return v;
  };
  return runtime::behind_rounds(
      e, n, mixes, e.tap_drafter()->ring_bytes(), e.model().desc.vocab, e.model().desc.vocab_used,
      [&](uint32_t r) {
        const uint32_t from = (n > 8 ? 128 : 256) * r;
        e.prefill(Ids(base.begin() + from, base.begin() + from + 700));
      },
      [&](const Runs& d) { e.draft_tap_rows(runs(d)); }, [&](const Runs& d) { return e.draft_behind(runs(d)); },
      [&](uint32_t r) -> const runtime::dflash::DFlashDraftOut& { return e.tap_readback(r); });
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: %s <checkpoint> <drafter> <prompt.ids> one|tp [weights-cache-dir] [seqs:N] [kv8] "
                 "[int8] [floor=PCT] [refused|full|cuts|pause|behind]\n",
                 argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const std::string mode = argv[4];
  CHECK(mode == "one" || mode == "tp");
  loader::DraftFormat f{};
  std::optional<loader::DFlashCheckpoint> ck;
  try {
    ck.emplace(loader::flash_next::open(argv[2], f));
  } catch (const std::exception& e) {
    std::printf("SKIP: the drafter: %s\n", e.what());
    return 77;
  }
  cq::DecodeArgs a;
  a.path = snap;
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : cli::Parallel::One;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.seqs = 2;
  a.max_len = cli::MaxLenArg{false, 16384};
  a.host_experts = rq::CpuExperts::Mode::Off;
  double floor = 0;
  bool refused = false, full_pool = false, cuts = false, pause = false, slow_drive = false, behind = false;
  for (int i = 5; i < argc; ++i) {
    const std::string x = argv[i];
    if (x.rfind("seqs:", 0) == 0)
      a.seqs = uint32_t(std::atoi(x.c_str() + 5));
    else if (x.rfind("floor=", 0) == 0)
      floor = std::atof(x.c_str() + 6);
    else if (x == "refused")
      refused = true;
    else if (x == "full")
      full_pool = true;
    else if (x == "cuts")
      cuts = true;
    else if (x == "pause")
      pause = true;
    else if (x == "drive")
      slow_drive = true;
    else if (x == "behind")
      behind = true;
    else if (x == "kv8")
      a.kv8 = true;
    else if (x == "int8")
      a.pp_backend = runtime::PrefillBackend::L0Int8;
    else
      a.weights_cache = x;
  }
  // the KV page pool is max_len's pages, shared: one page a request at least (each request's rows stay within a page)
  a.max_len = cli::MaxLenArg{false, std::max<uint32_t>(16384, a.seqs * runtime::kKvPage)};
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  loader::flash_next::check(*ck, {full.name, full.layers, full.hidden, full.vocab});
  a.dflash = ck->desc();
  a.df_format = f;
  const Ids base = qwen4exp_rig::read_ids(argv[3], full.vocab);
  {   // the ids the prompts read: the N requests' 1500-id prompts and their deepest rows (the step's starts and growth)
    const size_t step = a.seqs > 8 ? 128 : 256, grow = a.seqs > 8 ? 80 : 190, last = a.seqs - 1;
    CHECK(base.size() >= std::max<size_t>({3000, last * step + 1500, last * (step + grow) + 700}));
  }
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  a.cards = mode == "one" ? 1 : cli::hardware_gate(cli::Parallel::Tp).cards;
  if (a.cards < 2 && mode != "one") {
    std::printf("SKIP: two cards\n");
    return 77;
  }
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = loader::load_qwen4exp(
      ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
      s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
  model.desc.seqs = s.desc.seqs;
  CHECK(model.desc.seqs == a.seqs);
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck->desc().max_k());
  std::printf("dflash seqs: %s, max_len %u, the drafter %s\n", mode.c_str(), s.max_len,
              loader::draft_format_name(f));
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    if (rq::rows_drafter(e.model().desc)) {   // b70-serve's several requests on tp beside the batched drafter
      e.build_rows();
      CHECK(e.rows_built());
    }
    e.prepare_prefill();
    if (refused) return run_refused(e, base) ? 1 : 0;
    if (full_pool) return run_full_pool(e, base) ? 1 : 0;
    if (cuts) return run_cuts(e, base) ? 1 : 0;
    if (pause) return run_pause(e, full.vocab, base) ? 1 : 0;
    if (slow_drive) return run_drive(e, full.vocab, base);
    if (behind) return run_behind(e, base) ? 1 : 0;
    return run(e, drafter.d, ck->desc(), f, base, floor) ? 1 : 0;
  }
  runtime::PipelineOptions opt;
  rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, opt, {}, a.host_experts, &drafter.d);
  drafter.attach(e, ctx, s.max_len);
  e.build_rows();   // b70-serve's several requests on one card
  CHECK(e.rows_built());
  e.prepare_prefill();
  if (full_pool) return run_full_pool(e, base) ? 1 : 0;
  if (cuts) return run_cuts(e, base) ? 1 : 0;
  if (pause) return run_pause(e, full.vocab, base) ? 1 : 0;
  if (slow_drive) return run_drive(e, full.vocab, base);
  if (behind) return run_behind(e, base) ? 1 : 0;
  return run(e, drafter.d, ck->desc(), f, base, floor) ? 1 : 0;
}
