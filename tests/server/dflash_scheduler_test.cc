// host only: speculative decoding under the
// batching scheduler, against MockBatchEngine's speculative mode (tests/server/mock.h: one drafter ring per slot,
// a row's acceptance a function of its own slot's ring).
//
//   S1  lossless and isolated: four greedy requests together through a speculative engine (K by each request's own
//       AdaptiveK over MtpCost::dflash) emit exactly the ids the plain batched scheduler emits, and each request's
//       speculative record (iterations, drafts asked, drafts kept) equals the same request served ALONE - so no row
//       read another slot's ring and no request's K followed another's acceptance; the steps are batched (a step
//       carries several rows) and speculation happened (fewer iterations than ids).
//   S2  a request that ends inside a run - EOS (not emitted), max_tokens, a stop by on_token - keeps exactly the ids
//       consumed: the ids and the slot's final pos equal the plain scheduler's, the run's tail was handed back with
//       truncate_to, and the request-end snapshot sits at that pos.
//   S3  sampled rows draw from their own generator: a seeded request among greedy ones emits what it emits on the
//       plain scheduler.
//   S4  the ring follows a prefix-cache restore onto ANOTHER slot: request A on slot 0, then (slot 0 busy) its
//       continuation A' restored on slot 1 from A's request-end snapshot - its ids and speculative record equal the
//       uninterrupted session's (A then A' by Continue on one slot). The mutant (the ring not in the snapshot)
//       is caught: A''s record differs.
//   S5  a fixed K (SchedulerOptions::spec_fixed_k) asks every row for that K.
//   S6  row budget (BatchEngineIface::row_budget): with 4 rows decoding at K 3 an engine of 8 rows a step
//       gets at most 8 rows - every row its pending id, the drafts dealt one at a time round the rows (K 1 each at
//       four rows, 2 / 2 / 1 at three, the oldest first) - and one that drafts nothing above 2 rows gets plain rows;
//       the ids are the plain scheduler's either way.
//   Prompt lookup inside the drafter (SchedulerOptions::dflash_lookup_window), a request that repeats its prompt among
//   others that repeat nothing:
//   S7  it verifies its lookup's drafts and takes fewer iterations; every request's ids are those without lookup.
//   S8  8 and 16 requests in steps of two rows a request, no drafter's draft kept: every step within its rows, the
//       request inside its copy dealt the 3 drafts its list takes (its drafter's K is 0 by then), the ids unchanged.
//   S9  the request's K follows its drafter's iterations alone, whatever its lookup verifies kept.
//   S10 max_tokens inside a lookup run keeps exactly the ids consumed.
//   S11 an engine that verifies fewer drafts than were proposed (SpecRow::proposed): those are the request's record.
//   S12 drafts come back: at every model's step prices, on one card and two, 2 to 16 requests, text whose drafts were
//       all rejected turns into text whose drafts are kept, and from then on every request has a draft verified in most
//       steps - with a deal that gives nobody a draft, with a cut that takes a row's only draft and with one that takes
//       every draft it may; while the drafts stay rejected the retries grow rare. The ids are the plain scheduler's.
//   S13 --parallel replica of cards of several requests (cli::ReplicaEngine): each card's drafts are dealt by that
//       card's own cost table (BatchEngineIface::row_cost, the card's slot numbers), the ids unchanged.
//   S14 the step's prices alone bound a request's drafts, not the K its own acceptance gives on one request's lists, where
//       the engine says so (BatchEngineIface::prices_alone).
//   S15 an engine that cuts a step's drafts after full ones (BatchEngineIface::drafts_in_full): each request is dealt its
//       own K as far as the lists go, at prices that would deal none; the ids unchanged.
//   S16 S12 on every card of --parallel replica.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <limits>
#include <memory>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/replica_engine.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "server/adaptive_k.h"
#include "server/mock.h"
#include "server/scheduler.h"

namespace {

using server::Finish;
using server::SchedRequest;
using server::Scheduler;
using server::SchedulerOptions;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

struct Out {
  std::vector<uint32_t> ids;
  Finish fin;
  int done = 0;
};
struct Req {
  std::vector<uint32_t> prompt;
  uint32_t max_tokens = 40;
  server::Sampling s;
  uint32_t stop_after = 0;
};

Req R(std::vector<uint32_t> prompt, uint32_t max_tokens = 40, server::Sampling s = {}, uint32_t stop_after = 0) {
  Req r;
  r.prompt = std::move(prompt);
  r.max_tokens = max_tokens;
  r.s = s;
  r.stop_after = stop_after;
  return r;
}

std::vector<uint32_t> P(uint32_t key, uint32_t n) {
  std::vector<uint32_t> p{key};
  for (uint32_t i = 1; i < n; ++i) p.push_back(5000 + key * 131 + i);
  return p;
}

SchedRequest make(const Req& q, Out& out) {
  SchedRequest r;
  r.prompt = q.prompt;
  r.max_tokens = q.max_tokens;
  r.sampling = q.s;
  const uint32_t stop_after = q.stop_after;
  r.on_token = [&out, stop_after](uint32_t id) {
    out.ids.push_back(id);
    return stop_after == 0 || out.ids.size() < stop_after;
  };
  r.on_done = [&out](const Finish& f) {
    out.fin = f;
    ++out.done;
  };
  return r;
}

SchedulerOptions opts(uint32_t fixed_k = 0) {
  SchedulerOptions o;
  o.eos_ids = {248046};
  o.spec.max_k = 7;
  o.spec.cost = server::MtpCost::dflash(true, true);
  o.spec_fixed_k = fixed_k;
  return o;
}

void drain(Scheduler& s) {
  long work = 0;
  for (long idle = 0; s.waiting() != 0 || s.active() != 0;) {
    if (s.tick()) {
      CHECK(++work < 1000000);
      idle = 0;
    } else {
      CHECK(++idle < 200000);
      if (idle > 16) std::this_thread::sleep_for(std::chrono::microseconds(50));
      else std::this_thread::yield();
    }
  }
  CHECK(s.waiting() == 0 && s.active() == 0);
}

void configure(MockBatchEngine& e, uint32_t spec) {
  e.spec = spec;
  e.eos_at[11] = 3;   // EOS as the 3rd generated id
  e.eos_at[12] = 9;
}

std::vector<Out> serve(const std::vector<Req>& reqs, uint32_t slots, uint32_t spec, MockBatchEngine** keep = nullptr,
                       uint32_t fixed_k = 0) {
  static std::vector<std::unique_ptr<MockBatchEngine>> engines;   // outlive the call for inspection
  engines.push_back(std::make_unique<MockBatchEngine>(slots));
  MockBatchEngine& e = *engines.back();
  configure(e, spec);
  if (keep) *keep = &e;
  std::vector<Out> out(reqs.size());
  Scheduler s(e, opts(fixed_k));
  for (size_t i = 0; i < reqs.size(); ++i) CHECK(s.submit(make(reqs[i], out[i])) != nullptr);
  drain(s);
  for (const Out& o : out) CHECK_EQ(o.done, 1);
  return out;
}

void test_lossless_isolated() {
  const std::vector<Req> reqs = {R(P(1, 9)), R(P(2, 13)), R(P(3, 7)), R(P(4, 21))};
  const std::vector<Out> plain = serve(reqs, 4, 0);
  MockBatchEngine* eng = nullptr;
  const std::vector<Out> spec = serve(reqs, 4, 7, &eng);
  uint32_t ids = 0, iters = 0, multi = 0;
  for (size_t i = 0; i < reqs.size(); ++i) {
    CHECK(spec[i].ids == plain[i].ids);
    CHECK(spec[i].fin.reason == plain[i].fin.reason);
    const std::vector<Out> alone = serve({reqs[i]}, 1, 7);
    CHECK(alone[0].ids == spec[i].ids);
    CHECK_EQ(alone[0].fin.spec_iters, spec[i].fin.spec_iters);
    CHECK_EQ(alone[0].fin.spec_drafted, spec[i].fin.spec_drafted);
    CHECK_EQ(alone[0].fin.spec_accepted, spec[i].fin.spec_accepted);
    ids += uint32_t(spec[i].ids.size());
    iters += spec[i].fin.spec_iters;
  }
  for (const std::string& e : eng->events)
    if (e.rfind("spec", 0) == 0 && std::count(e.begin(), e.end(), ':') >= 2) ++multi;
  CHECK(iters < ids);
  CHECK(multi > 0);
  std::printf("S1: 4 requests, %u ids in %u speculative iterations (%u batched steps); ids = the plain scheduler's, "
              "every request's record = its record alone OK\n",
              ids, iters, multi);
}

void test_end_inside_run() {
  // EOS at the 3rd generated id; max_tokens 5; a stop after 4 ids by on_token; EOS at the 9th with min ids.
  std::vector<Req> reqs = {R(P(11, 9)), R(P(5, 10), 5), R(P(6, 8), 40, {}, 4), R(P(12, 6))};
  MockBatchEngine* pe = nullptr;
  MockBatchEngine* se = nullptr;
  const std::vector<Out> plain = serve(reqs, 4, 0, &pe);
  const std::vector<Out> spec = serve(reqs, 4, 7, &se);
  for (size_t i = 0; i < reqs.size(); ++i) {
    CHECK(spec[i].ids == plain[i].ids);
    CHECK(spec[i].fin.reason == plain[i].fin.reason);
    CHECK_EQ(spec[i].fin.completion_tokens, plain[i].fin.completion_tokens);
    const uint32_t slot = uint32_t(spec[i].fin.slot);
    CHECK_EQ(se->pos(slot), pe->pos(uint32_t(plain[i].fin.slot)));
  }
  CHECK(plain[0].fin.reason == Finish::Stop && plain[0].ids.size() == 2);   // EOS consumed, not emitted
  CHECK(plain[1].fin.reason == Finish::Length && plain[1].ids.size() == 5);
  CHECK(plain[2].fin.reason == Finish::Stop && plain[2].ids.size() == 4);
  CHECK(!se->truncations.empty());
  std::printf("S2: EOS / max_tokens / a stop inside a run keep exactly the consumed ids (pos = the plain run's), "
              "%zu runs handed back by truncate_to OK\n",
              se->truncations.size());
}

void test_sampled() {
  server::Sampling seeded;
  seeded.greedy = false;
  seeded.seed = 42;
  seeded.has_seed = true;
  const std::vector<Req> reqs = {R(P(1, 9)), R(P(7, 11), 30, seeded), R(P(3, 7))};
  const std::vector<Out> plain = serve(reqs, 3, 0);
  const std::vector<Out> spec = serve(reqs, 3, 7);
  for (size_t i = 0; i < reqs.size(); ++i) CHECK(spec[i].ids == plain[i].ids);
  std::printf("S3: a seeded sampled row among greedy ones draws what it draws on the plain scheduler OK\n");
}

// A, then its continuation A' = A + A's ids + a tail. `other_slot`: a long request X holds slot 0 when A' arrives,
// so A' is restored on slot 1 from the store; otherwise A' continues on slot 0. Returns A''s (anchor, kept) per
// iteration, from the engine's log of the slot A' ran on.
std::vector<std::pair<uint32_t, uint32_t>> continuation(bool other_slot, bool ring_in_state, Out* b_out) {
  MockBatchEngine e(2);
  configure(e, 7);
  e.ring_in_state = ring_in_state;
  MallocAlloc alloc;
  server::PrefixSlots cache(e, 1 << 20, alloc);
  Scheduler s(e, opts(), &cache);
  const std::vector<uint32_t> A = P(21, 10);
  Out a;
  CHECK(s.submit(make(R(A, 12), a)) != nullptr);
  drain(s);
  CHECK_EQ(a.fin.slot, 0);
  Out x;
  if (other_slot) {
    // X shares A's first 5 ids, so slot 0 (which holds A) is its best match; a request matching no slot would take
    // the slot that holds least, slot 1.
    std::vector<uint32_t> xp(A.begin(), A.begin() + 5);
    for (uint32_t t = 0; t < 4; ++t) xp.push_back(9100 + t);
    CHECK(s.submit(make(R(xp, 300), x)) != nullptr);
    s.tick();   // X granted slot 0
  }
  std::vector<uint32_t> a2 = A;
  a2.insert(a2.end(), a.ids.begin(), a.ids.end());
  for (uint32_t t : {9001u, 9002u, 9003u}) a2.push_back(t);
  Out& b = *b_out;
  const size_t before = e.spec_log[other_slot ? 1 : 0].size();
  CHECK(s.submit(make(R(a2, 24), b)) != nullptr);
  drain(s);
  CHECK_EQ(b.fin.slot, other_slot ? 1 : 0);
  CHECK_EQ(cache.last_kind(uint32_t(b.fin.slot)),
           other_slot ? server::PrefixCache::Plan::Restore : server::PrefixCache::Plan::Continue);
  CHECK_EQ(b.fin.cached_tokens, uint32_t(A.size() + a.ids.size()));
  const auto& log = e.spec_log[uint32_t(b.fin.slot)];
  return std::vector<std::pair<uint32_t, uint32_t>>(log.begin() + long(before), log.end());
}

void test_restore_other_slot() {
  Out ref, got, mutant;
  const auto lr = continuation(false, true, &ref), lg = continuation(true, true, &got),
             lm = continuation(true, false, &mutant);
  CHECK(got.ids == ref.ids && mutant.ids == ref.ids);   // the output never depends on the ring
  CHECK(lg == lr);
  CHECK(!lm.empty() && !lr.empty() && lm.front().first == lr.front().first && lm.front().second == 0 &&
        lr.front().second > 0);
  std::printf("S4: A' restored on slot 1 from A's request-end snapshot drafts exactly as the uninterrupted session "
              "(%zu iterations, the first at pos %u keeping %u); the ring-less snapshot keeps %u there OK\n",
              lg.size(), lg.front().first, lg.front().second, lm.front().second);
}

void test_fixed_k() {
  MockBatchEngine* e = nullptr;
  const std::vector<Out> out = serve({R(P(1, 9)), R(P(2, 13))}, 2, 7, &e, 3);
  CHECK(out[0].ids == serve({R(P(1, 9))}, 1, 0)[0].ids);
  bool all3 = true;
  for (const std::string& ev : e->events)
    if (ev.rfind("spec", 0) == 0)
      for (size_t at = ev.find(':'); at != std::string::npos; at = ev.find(':', at + 1)) all3 &= ev[at + 1] == '3';
  CHECK(all3);
  CHECK_EQ(out[0].fin.spec_drafted, 3 * out[0].fin.spec_iters);
  std::printf("S5: spec_fixed_k 3 asks every row for 3 drafts OK\n");
}

// an engine with a row budget (cli::SlotsEngine's rule: none for a lone row; `budget` rows a step; no drafts
// above `plain_above` rows).
struct BudgetMock : MockBatchEngine {
  using MockBatchEngine::MockBatchEngine;
  uint32_t budget = 8, plain_above = 8;
  uint32_t row_budget(uint32_t active) override {
    return active <= 1 ? 0 : active > plain_above ? active : budget;
  }
};

void test_row_budget() {
  const std::vector<Req> reqs = {R(P(1, 9), 60), R(P(2, 13), 60), R(P(3, 7), 60), R(P(4, 11), 60)};
  const std::vector<Out> plain = serve(reqs, 4, 0);
  for (uint32_t plain_above : {8u, 2u}) {
    BudgetMock e(4);
    configure(e, 7);
    e.plain_above = plain_above;
    std::vector<Out> out(reqs.size());
    {
      Scheduler s(e, opts(3));
      for (size_t i = 0; i < reqs.size(); ++i) CHECK(s.submit(make(reqs[i], out[i])) != nullptr);
      drain(s);
    }
    for (size_t i = 0; i < reqs.size(); ++i) CHECK(out[i].ids == plain[i].ids);
    size_t full = 0, lone3 = 0;
    for (const std::string& ev : e.events) {
      if (ev.rfind("spec", 0) != 0) continue;
      std::vector<std::pair<uint32_t, uint32_t>> rows;   // (slot, k) in row order
      for (size_t at = ev.find(':'); at != std::string::npos; at = ev.find(':', at + 1))
        rows.push_back({uint32_t(ev[at - 1] - '0'), uint32_t(ev[at + 1] - '0')});
      uint32_t n = 0;
      for (const auto& r : rows) n += r.second + 1;
      if (rows.size() == 1) {
        lone3 += rows[0].second == 3;
        continue;
      }
      CHECK(n <= 8);
      if (rows.size() > plain_above)
        for (const auto& r : rows) CHECK_EQ(r.second, 0u);
      // K 3 asked by every row in an 8-row budget: four rows K 1 each, three rows 2 / 2 / 1.
      if (plain_above == 8 && rows.size() >= 3) {
        std::vector<uint32_t> ks;
        for (const auto& r : rows) ks.push_back(r.second);
        std::sort(ks.begin(), ks.end());
        const std::vector<uint32_t> four{1, 1, 1, 1}, three{1, 2, 2};
        const bool dealt = rows.size() == 4 ? ks == four : ks == three;
        CHECK(dealt);
        full += rows.size() == 4;
      }
    }
    CHECK(plain_above == 2 || full > 0);
    (void)lone3;
    std::printf("S6: row budget 8, no drafts above %u rows - every step within it, the drafts dealt round the rows "
                "(%zu four-row steps at K 1 each), the plain scheduler's ids OK\n", plain_above, full);
  }
}

// Lookup inside the drafter on the mock's rows: a row whose proposer answers verifies those drafts, the others draft.
struct LookupMock : BudgetMock {
  explicit LookupMock(uint32_t n) : BudgetMock(n) { lookup = 7; }
  struct Checked {
    uint32_t slot, asked, k, kept;   // the K the scheduler gave, the drafts verified and kept
    bool looked;
  };
  std::vector<std::vector<Checked>> log;   // each step's rows
  bool priced = false;    // a cost table: a row's list takes 3 drafts at most, every step costs the same
  bool poor = false;      // no draft of the drafter's is kept
  using Table = std::function<double(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks)>;
  Table table;                                                 // a step's price
  // after the draft pass the engine cuts none of a row's drafts, a row's only one, or all - those a row must verify stay
  enum class Cut { None, Only, All } cut = Cut::None;
  size_t poor_steps = 0;                                       // no draft is kept in the first of these steps ...
  uint32_t poor_slot = UINT32_MAX;                             // ... of this slot's (every slot's)
  uint32_t verify_most = 7;   // the lookup drafts verified of those proposed
  uint32_t dflash_window() override { return window; }
  double row_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) override {
    if (table) return table(slots, ks);
    if (!priced) return 0;
    return std::ranges::any_of(ks, [](uint32_t k) { return k > 3; }) ? std::numeric_limits<double>::infinity() : 1.0;
  }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    std::vector<std::vector<uint32_t>> out;
    std::vector<Checked>& step = log.emplace_back();
    for (SpecRow r : rows) {
      std::vector<uint32_t> d;
      if (r.propose != nullptr) {
        CHECK(r.dflash_lookup);
        // a row with no budget to share runs on its request's own lists
        *r.lookup_cap = rows.size() == 1 || budget == 0 ? 7 : r.k;
        d = (*r.propose)(slot.at(r.slot).cur);
        if (d.size() > verify_most) {
          d.resize(verify_most);
          *r.proposed = verify_most;
        }
      }
      const uint32_t asked = r.k;
      const Proposer given = [&d](uint32_t) { return d; };
      r.propose = d.empty() ? nullptr : &given;
      if (!d.empty()) r.k = uint32_t(d.size());
      if (d.empty() && rows.size() > 1 && (cut == Cut::All || (cut == Cut::Only && r.k == 1))) {
        r.k = std::min(r.k, r.least);
        if (r.drafted) *r.drafted = r.k;
      }
      const uint32_t k = r.k;
      const bool rejected = log.size() <= poor_steps && (poor_slot == UINT32_MAX || poor_slot == r.slot);
      if (d.empty() && (poor || rejected)) r.k = 0;
      out.push_back(MockBatchEngine::step_spec({r})[0]);
      step.push_back({r.slot, asked, k, uint32_t(out.back().size() - 1), !d.empty()});
    }
    return out;
  }
  std::vector<Checked> rows_of(uint32_t s) const {
    std::vector<Checked> v;
    for (const auto& step : log)
      for (const Checked& r : step)
        if (r.slot == s) v.push_back(r);
    return v;
  }
};

constexpr uint32_t kCopyKey = 6031;   // the copying request's second prompt id: the mock's script key

// A request whose prompt holds a text of 60 ids and whose answer repeats its first `n`, then `after` ids of its own.
Req copying(LookupMock& e, uint32_t n, uint32_t after, uint32_t max_tokens) {
  std::vector<uint32_t> prompt{31, kCopyKey}, script;
  for (uint32_t i = 0; i < 60; ++i) prompt.push_back(7000 + i);
  for (uint32_t i = 0; i < 6; ++i) prompt.push_back(7900 + i);
  for (uint32_t i = 0; i < n; ++i) script.push_back(7000 + i);
  for (uint32_t i = 0; i < after; ++i) script.push_back(8000 + i);
  e.scripts[kCopyKey] = script;
  return R(prompt, max_tokens);
}

std::vector<Out> serve_on(LookupMock& e, const std::vector<Req>& reqs, bool lookup) {
  e.spec = 7;
  SchedulerOptions o = opts();
  o.dflash_lookup_window = lookup ? MockBatchEngine::window : 0;
  o.dflash_first_match = server::LookupInDFlash::kFirstMatch;
  o.dflash_lookup_deal = true;
  std::vector<Out> out(reqs.size());
  Scheduler s(e, o);
  for (size_t i = 0; i < reqs.size(); ++i) CHECK(s.submit(make(reqs[i], out[i])) != nullptr);
  drain(s);
  for (const Out& x : out) CHECK_EQ(x.done, 1);
  return out;
}

void test_lookup_among_others() {
  LookupMock on(4), off(4);
  on.budget = off.budget = 32;
  const std::vector<Req> reqs = {copying(on, 50, 0, 80), R(P(1, 9), 60), R(P(2, 13), 60), R(P(3, 7), 60)};
  copying(off, 50, 0, 80);
  const std::vector<Out> a = serve_on(on, reqs, true), b = serve_on(off, reqs, false);
  for (size_t i = 0; i < reqs.size(); ++i) CHECK(a[i].ids == b[i].ids);
  CHECK_EQ(a[0].ids.size(), size_t(50));
  size_t looked = 0;
  for (const auto& step : on.log)
    for (const auto& r : step) {
      looked += r.looked;
      CHECK(!r.looked || r.slot == uint32_t(a[0].fin.slot));
    }
  CHECK(looked > 0 && a[0].fin.spec_iters < b[0].fin.spec_iters);
  std::printf("S7: the request that repeats its prompt: %zu lookup verifies, %u iterations against %u; every request's "
              "ids those without lookup OK\n", looked, a[0].fin.spec_iters, b[0].fin.spec_iters);
}

void test_lookup_budget() {
  for (const uint32_t n : {8u, 16u}) {
    LookupMock on(n), off(n);
    std::vector<Req> reqs;
    for (uint32_t i = 1; i < n; ++i) reqs.push_back(R(P(i + 40, 9), 60));
    for (LookupMock* e : {&on, &off}) {
      e->budget = 2 * n;
      e->plain_above = n;
      e->priced = e->poor = true;
    }
    reqs.push_back(copying(on, 40, 0, 80));
    copying(off, 40, 0, 80);
    const std::vector<Out> a = serve_on(on, reqs, true), b = serve_on(off, reqs, false);
    for (size_t i = 0; i < reqs.size(); ++i) CHECK(a[i].ids == b[i].ids);
    size_t looked = 0;
    for (const auto& step : on.log) {
      if (step.size() < 2) continue;
      uint32_t rows = 0;
      for (const auto& r : step) {
        rows += r.k + 1;
        CHECK(r.k <= 3);
        if (r.looked && looked++ > 0) CHECK_EQ(r.k, 3u);   // the first: the K its drafter was dealt
      }
      CHECK(rows <= 2 * n);
    }
    CHECK(looked >= 5);
    std::printf("S8: %u requests in steps of %u rows: %zu lookup verifies of 3 drafts, every step within its rows, the "
                "ids those without lookup OK\n", n, 2 * n, looked);
  }
}

// The rounds a slot's row drafted in, from step `from` on up to `upto`.
uint32_t drafted_steps(const LookupMock& e, uint32_t slot, size_t from, size_t upto) {
  uint32_t n = 0;
  for (size_t i = from; i < std::min(upto, e.log.size()); ++i)
    for (const auto& r : e.log[i]) n += r.slot == slot && r.k > 0;
  return n;
}

struct StepPrices {
  std::string name;
  uint32_t requests, rows;   // a step's rows at most
  LookupMock::Table table;
};
std::vector<StepPrices> every_model() {
  namespace rq = runtime::qwen4exp;
  std::vector<StepPrices> v;
  const auto lists = [&](const char* name, const rq::RowsPrice& p, uint32_t most) {
    for (uint32_t n : {2u, 4u, 5u, 8u, 10u, 16u}) {
      if (n > most) break;
      const rq::TpRowsRoute r = n <= 8 ? rq::TpRowsRoute{rq::rows_group1(8), rq::kTpRows, false, false, true, {true, true},
                                                         {true, true}, true}
                                       : rq::TpRowsRoute{rq::rows_group1(16), rq::kTpRows64, true, true, true,
                                                         {true, true}, {true, true}, true};
      v.push_back({name, n, n == 2 ? 16 : 4 * n,
                   [&p, r](const auto& slots, const auto& ks) { return r.price(p, slots, ks, 32); }});
    }
  };
  lists("Qwen4, one card", rq::kRowsPriceOneCard, 8);
  lists("Qwen4, two cards", rq::kRowsPriceTp, 16);
  lists("Flash-Next, two cards", rq::kRowsPriceFlashNextTp, 16);
  const auto by_rows = [&](const char* name, server::RowCost c, uint32_t rows) {
    for (uint32_t n : {2u, 4u, 5u, 8u})
      v.push_back({name, n, rows, [c](const auto&, const auto& ks) { return c.step(ks); }});
  };
  by_rows("Qwen3.8", server::RowCost{true}, 32);
  by_rows("16-row lists", server::RowCost{true}, 16);
  // prices at which rejected drafts stop everybody, whatever the table
  for (uint32_t n : {4u, 5u, 10u})
    v.push_back({"steep", n, 4 * n, [](const auto&, const auto& ks) {
                   const uint32_t k = std::ranges::max(ks);
                   return k > 3 ? std::numeric_limits<double>::infinity() : k == 0 ? 16.0 : k == 1 ? 24.0 : 35.0;
                 }});
  return v;
}

constexpr size_t kPoorSteps = 60, kBack = kPoorSteps + 64;   // the steps whose drafts are rejected, and drafts are back

// The least a request of the card has drafts verified in, of its steps past kBack.
double back_share(const LookupMock& e, uint32_t requests) {
  CHECK(e.log.size() > kBack + 16);
  double least = 1;
  for (uint32_t s = 0; s < requests; ++s) {
    uint32_t in = 0;
    for (size_t i = kBack; i < e.log.size(); ++i)
      for (const auto& r : e.log[i]) in += r.slot == s;
    least = std::min(least, double(drafted_steps(e, s, kBack, e.log.size())) / std::max(in, 1u));
  }
  return least;
}

void test_drafts_again() {
  using Cut = LookupMock::Cut;
  uint32_t cases = 0;
  double least = 1;
  uint32_t most_retries = 0;
  for (const StepPrices& m : every_model()) {
    std::vector<Req> reqs;
    for (uint32_t i = 0; i < m.requests; ++i) reqs.push_back(R(P(i + 40, 9), 700));
    const std::vector<Out> plain = serve(reqs, m.requests, 0);
    for (const Cut cut : {Cut::None, Cut::Only, Cut::All})
      for (const bool never : {false, true}) {
        LookupMock e(m.requests);
        e.budget = m.rows;
        e.plain_above = m.requests;
        e.table = m.table;
        e.cut = cut;
        e.poor = never;
        e.poor_steps = kPoorSteps;
        const std::vector<Out> out = serve_on(e, reqs, false);
        for (size_t i = 0; i < reqs.size(); ++i) CHECK(out[i].ids == plain[i].ids);
        if (never) {
          for (uint32_t s = 0; s < m.requests; ++s)
            most_retries = std::max(most_retries, drafted_steps(e, s, 200, 456));
          continue;
        }
        const double share = back_share(e, m.requests);
        if (share <= 0.5)
          std::printf("S12: %s, %u requests, cut %d: a request has drafts verified in %.2f of its steps\n", m.name.c_str(),
                      m.requests, int(cut), share);
        CHECK(share > 0.5);
        least = std::min(least, share);
        ++cases;
      }
  }
  // one request of four at a price a row: the others go on drafting
  LookupMock one(4);
  one.budget = 16;
  one.plain_above = 4;
  one.poor_steps = kPoorSteps;
  one.poor_slot = 2;
  one.table = [](const auto&, const auto& ks) {
    double rows = 0;
    for (uint32_t k : ks) rows += k + 1;
    return 10.0 + 6.0 * rows;
  };
  std::vector<Req> four;
  for (uint32_t i = 0; i < 4; ++i) four.push_back(R(P(i + 40, 9), 700));
  serve_on(one, four, false);
  CHECK(back_share(one, 4) > 0.5);
  std::printf("S12: %u cases of prices, requests and cuts: once drafts are kept every request has some verified in %.2f of "
              "its steps or more; never kept: in %u of 256 at most; ids the plain scheduler's OK\n", cases, least,
              most_retries);
}

void test_drafts_in_full() {
  struct Full : LookupMock {
    using LookupMock::LookupMock;
    bool full = false;
    bool drafts_in_full(uint32_t, uint32_t requests) override { return full && requests <= 2; }
    double row_cost(const std::vector<uint32_t>&, const std::vector<uint32_t>& ks) override {
      uint32_t rows = 0;
      for (uint32_t k : ks) rows += k;
      return std::ranges::any_of(ks, [](uint32_t k) { return k > 5; }) ? std::numeric_limits<double>::infinity()
                                                                       : 1.0 + 100.0 * rows;
    }
  };
  const std::vector<Req> reqs = {R(P(1, 9), 60), R(P(2, 13), 60)};
  const std::vector<Out> plain = serve(reqs, 2, 0);
  for (const bool full : {false, true}) {
    Full e(2);
    e.budget = 16;
    e.full = full;
    const std::vector<Out> out = serve_on(e, reqs, false);
    for (size_t i = 0; i < reqs.size(); ++i) CHECK(out[i].ids == plain[i].ids);
    uint32_t steps = 0;
    for (const auto& step : e.log) {
      if (step.size() < 2) continue;
      ++steps;
      for (const auto& r : step) CHECK(full ? r.asked > 0 && r.asked <= 5 : r.asked <= 1);   // 1: a retry
    }
    CHECK(steps > 0);
  }
  std::printf("S15: drafts cut after the draft pass are dealt in full, as far as the lists go OK\n");
}

void test_deal_past_own_k() {
  struct Own : LookupMock {
    using LookupMock::LookupMock;
    bool prices_alone(uint32_t, uint32_t) override { return true; }
  } e(4);
  e.budget = 16;
  e.table = [](const auto&, const auto& ks) {   // a list of 4 rows a request, whatever they hold
    return std::ranges::any_of(ks, [](uint32_t k) { return k > 3; }) ? std::numeric_limits<double>::infinity() : 1.0;
  };
  e.spec = 7;
  SchedulerOptions o = opts();
  std::ranges::fill(o.spec.cost.draft, 9.0);   // alone a request drafts nothing
  const std::vector<Req> reqs = {R(P(1, 9), 60), R(P(2, 13), 60), R(P(3, 7), 60), R(P(4, 11), 60)};
  const std::vector<Out> plain = serve(reqs, 4, 0);
  std::vector<Out> out(reqs.size());
  {
    Scheduler s(e, o);
    for (size_t i = 0; i < reqs.size(); ++i) CHECK(s.submit(make(reqs[i], out[i])) != nullptr);
    drain(s);
  }
  for (size_t i = 0; i < reqs.size(); ++i) CHECK(out[i].ids == plain[i].ids);
  uint32_t steps = 0;
  for (const auto& step : e.log) {
    if (step.size() < 4) continue;
    ++steps;
    for (const auto& r : step) CHECK_EQ(r.asked, 3u);
  }
  CHECK(steps > 0);
  std::printf("S14: four requests that alone draft nothing fill the rows of their shared list OK\n");
}

void test_lookup_k_learning() {
  LookupMock e(2);
  e.budget = 0;   // the policy's own K, no deal
  e.poor = true;
  const std::vector<Req> reqs = {copying(e, 40, 40, 100), R(P(1, 9), 60)};
  const std::vector<Out> out = serve_on(e, reqs, true);
  CHECK_EQ(out[0].ids.size(), size_t(80));
  server::AdaptiveKOptions o = opts().spec;
  server::AdaptiveK own(o);
  uint32_t looked = 0, after = 0;
  for (const auto& r : e.rows_of(uint32_t(out[0].fin.slot))) {
    CHECK_EQ(r.asked, own.next());
    if (r.looked) {
      ++looked;
      continue;
    }
    after += looked > 0;
    own.observe(r.k, r.kept);
  }
  CHECK(looked > 0 && after > 10);
  std::printf("S9: %u lookup verifies leave the K of the %u drafter iterations after them as without them OK\n", looked,
              after);
}

void test_lookup_end_inside() {
  size_t inside = 0;
  for (uint32_t max_tokens = 20; max_tokens <= 28; ++max_tokens) {
    LookupMock on(2), off(2);
    on.budget = off.budget = 16;
    const std::vector<Req> reqs = {copying(on, 50, 0, max_tokens), R(P(1, 9), 60)};
    copying(off, 50, 0, max_tokens);
    const std::vector<Out> a = serve_on(on, reqs, true), b = serve_on(off, reqs, false);
    for (size_t i = 0; i < reqs.size(); ++i) CHECK(a[i].ids == b[i].ids);
    CHECK_EQ(a[0].ids.size(), size_t(max_tokens));
    CHECK(a[0].fin.reason == Finish::Length);
    const uint32_t s = uint32_t(a[0].fin.slot);
    CHECK_EQ(on.pos(s), off.pos(uint32_t(b[0].fin.slot)));
    inside += on.rows_of(s).back().looked && std::ranges::count(on.truncations, on.pos(s)) > 0;
  }
  CHECK(inside > 0);
  std::printf("S10: max_tokens inside a lookup run (%zu of 9 lengths) keeps exactly the ids consumed OK\n", inside);
}

void test_lookup_verified_fewer() {
  LookupMock e(2);
  e.budget = 16;
  e.verify_most = 2;
  const std::vector<Req> reqs = {copying(e, 50, 0, 80), R(P(1, 9), 60)};
  const std::vector<Out> out = serve_on(e, reqs, true);
  CHECK_EQ(out[0].ids.size(), size_t(50));
  uint32_t drafted = 0, looked = 0;
  for (const auto& r : e.rows_of(uint32_t(out[0].fin.slot))) {
    drafted += r.k;
    looked += r.looked;
    CHECK(!r.looked || r.k <= 2);
  }
  CHECK(looked > 0);
  CHECK_EQ(out[0].fin.spec_drafted, drafted);
  std::printf("S11: %u lookup verifies of at most 2 drafts, the request's record the drafts verified OK\n", looked);
}

// Four requests a card, a list of 32 rows a card, a table that prices a row past 3 drafts out: no step goes past it, and
// the table is only asked about the card's own slots.
void test_replica_row_cost() {
  struct Card : LookupMock {
    using LookupMock::LookupMock;
    size_t asked = 0;
    double row_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) override {
      for (uint32_t s : slots) CHECK(s < slot.size());
      CHECK_EQ(slots.size(), ks.size());
      ++asked;
      return LookupMock::row_cost(slots, ks);
    }
  };
  std::vector<Req> reqs;
  for (uint32_t i = 0; i < 8; ++i) reqs.push_back(R(P(1 + i, 7 + i), 60));
  const std::vector<Out> plain = serve(reqs, 8, 0);
  Card a(4), b(4);
  for (Card* c : {&a, &b}) {
    configure(*c, 7);
    c->budget = 32;
    c->priced = true;
  }
  cli::ReplicaEngine two({{nullptr, 2048, &a}, {nullptr, 2048, &b}}, /*hooked=*/false, /*wide_stride=*/true);
  std::vector<Out> out(reqs.size());
  {
    Scheduler s(two, opts(7));
    for (size_t i = 0; i < reqs.size(); ++i) CHECK(s.submit(make(reqs[i], out[i])) != nullptr);
    drain(s);
  }
  for (size_t i = 0; i < reqs.size(); ++i) CHECK(out[i].ids == plain[i].ids);
  for (const Card* c : {&a, &b}) {
    size_t drafted = 0;
    for (const auto& step : c->log)
      for (const auto& r : step) {
        CHECK(step.size() == 1 || r.k <= 3);
        drafted += step.size() > 1 && r.k == 3;
      }
    CHECK(c->asked > 0 && drafted > 0);
  }
  std::printf("S13: two cards of four requests, each card's drafts dealt by its own cost table OK\n");
}

void test_replica_drafts_again() {
  uint32_t cases = 0;
  for (const StepPrices& m : every_model()) {
    std::vector<Req> reqs;
    for (uint32_t i = 0; i < 2 * m.requests; ++i) reqs.push_back(R(P(i + 40, 9), 700));
    const std::vector<Out> plain = serve(reqs, 2 * m.requests, 0);
    for (const LookupMock::Cut cut : {LookupMock::Cut::None, LookupMock::Cut::Only, LookupMock::Cut::All}) {
      LookupMock a(m.requests), b(m.requests);
      for (LookupMock* c : {&a, &b}) {
        configure(*c, 7);
        c->budget = m.rows;
        c->plain_above = m.requests;
        c->table = m.table;
        c->cut = cut;
        c->poor_steps = kPoorSteps;
      }
      cli::ReplicaEngine two({{nullptr, 2048, &a}, {nullptr, 2048, &b}}, /*hooked=*/false, /*wide_stride=*/true);
      std::vector<Out> out(reqs.size());
      {
        Scheduler s(two, opts());
        for (size_t i = 0; i < reqs.size(); ++i) CHECK(s.submit(make(reqs[i], out[i])) != nullptr);
        drain(s);
      }
      for (size_t i = 0; i < reqs.size(); ++i) CHECK(out[i].ids == plain[i].ids);
      for (const LookupMock* c : {&a, &b}) CHECK(back_share(*c, m.requests) > 0.5);
      ++cases;
    }
  }
  std::printf("S16: %u cases on two cards each its own step: drafts come back on both OK\n", cases);
}

}  // namespace

int main() {
  test_lossless_isolated();
  test_end_inside_run();
  test_sampled();
  test_restore_other_slot();
  test_fixed_k();
  test_row_budget();
  test_lookup_among_others();
  test_lookup_budget();
  test_lookup_k_learning();
  test_drafts_again();
  test_deal_past_own_k();
  test_drafts_in_full();
  test_lookup_end_inside();
  test_lookup_verified_fewer();
  test_replica_row_cost();
  test_replica_drafts_again();
  std::printf("dflash_scheduler_test OK\n");
  return 0;
}
