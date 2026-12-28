// cli::ReplicaEngine (two single-sequence engines, one per card, behind server::BatchEngineIface)
// over two host mock engines (tests/server/mock.h StateMockEngine), driven by the real scheduler and the prefix
// cache per slot. Host only. Checks: every request's ids equal the same request alone on a fresh engine (the
// serial server's call sequence); each card's calls run on that card's own thread, the two cards' steps at once; a
// failure on one card ends that card's request only; a snapshot saved on card 0 restores on card 1 (one shared host
// store); the prompt cut where one runtime::Engine::prefill call cuts it; --prefix-split-last's replay; a lookup
// row's proposer reaches its card; cards that differ are refused. Replica x slots: cards with several
// slots (SlotsCard, a host stand-in for cli::SlotsEngine) - one call per card per step on its thread, ids as alone,
// the routing (affinity, then the card with the most free slots), a card's chunk and its decoding rows alternating,
// a card's failed row failing alone. A masked request's redraw (tool_choice none) reaches its card on the card's thread,
// and the prompt's last chunk carries its mask to a card with slots.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "cli/replica_engine.h"
#include "server/mock.h"
#include "server/scheduler.h"

namespace {

using Clock = std::chrono::steady_clock;
using server::Finish;
using server::SchedRequest;
using server::Scheduler;
using server::SchedulerOptions;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

std::atomic<int> g_in_step{0}, g_max_in_step{0};

// StateMockEngine that records the thread of every call, the size of every prefill call, and can sleep in a
// step (to see the two cards step at once) or fail at its n-th step.
struct CardMock : StateMockEngine {
  std::mutex mu;
  std::set<std::thread::id> threads;
  std::vector<size_t> prefill_calls;
  int step_ms = 0, prefill_ms = 0;
  uint32_t fail_step = 0, steps = 0;
  size_t proposals = 0;
  void seen() {
    std::lock_guard<std::mutex> lock(mu);
    threads.insert(std::this_thread::get_id());
  }
  void reset() override {
    seen();
    StateMockEngine::reset();
  }
  void prefill(const std::vector<uint32_t>& ids) override {
    seen();
    prefill_calls.push_back(ids.size());
    if (prefill_ms != 0) std::this_thread::sleep_for(std::chrono::milliseconds(prefill_ms));
    StateMockEngine::prefill(ids);
  }
  uint32_t step(const server::Sampling& s) override {
    seen();
    if (fail_step != 0 && ++steps == fail_step) throw std::runtime_error("mock card: device lost");
    const int now = ++g_in_step;
    int m = g_max_in_step.load();
    while (now > m && !g_max_in_step.compare_exchange_weak(m, now)) {
    }
    if (step_ms != 0) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    --g_in_step;
    return StateMockEngine::step(s);
  }
  uint32_t pos() override {
    seen();
    return StateMockEngine::pos();
  }
  void save_state(void* h) override {
    seen();
    StateMockEngine::save_state(h);
  }
  void load_state(const void* h, uint32_t at) override {
    seen();
    StateMockEngine::load_state(h, at);
  }
  void ingest(const std::vector<uint32_t>& ids) override {
    seen();
    StateMockEngine::ingest(ids);
  }
  // redraw_banned: the masks it was handed, on its thread
  bool redraws = false;
  size_t redrawn = 0;
  bool redraws_banned() override { return redraws; }
  void redraw_banned(const server::Sampling&) override {
    seen();
    ++redrawn;
  }
  // A lookup "verify": takes the proposal, keeps nothing (one plain step).
  uint32_t lookup_k = 0;
  uint32_t verify_k() override { return lookup_k; }
  std::vector<uint32_t> step_drafts(const server::Sampling& s, const Proposer& propose) override {
    (void)propose(cur);
    ++proposals;
    return {step(s)};
  }
};

std::vector<uint32_t> words() {
  std::vector<uint32_t> w;
  for (uint32_t i = 0; i < 24; ++i) w.push_back(1000 + i);
  return w;
}

void setup(CardMock& c, uint32_t maxlen = 1024) {
  c.words = words();
  c.maxlen = maxlen;
  c.kv.assign(maxlen, 0);
}

std::vector<uint32_t> P(uint32_t key, uint32_t n) {
  std::vector<uint32_t> p{key};
  for (uint32_t i = 1; i < n; ++i) p.push_back(5000 + key * 131 + i);
  return p;
}

// The request alone on a fresh card, as the serial server drives it (reset, one prefill, steps).
std::vector<uint32_t> alone(const std::vector<uint32_t>& prompt, uint32_t n, const server::Sampling& s = {}) {
  CardMock c;
  setup(c);
  c.reset();
  c.prefill(prompt);
  std::vector<uint32_t> out;
  for (uint32_t i = 0; i < n; ++i) out.push_back(c.step(s));
  return out;
}

struct Out {
  std::vector<uint32_t> ids;
  Finish fin;
  std::atomic<bool> done{false};
};

SchedRequest req(const std::vector<uint32_t>& prompt, uint32_t max_tokens, Out& out, const server::Sampling& s = {}) {
  SchedRequest r;
  r.prompt = prompt;
  r.max_tokens = max_tokens;
  r.sampling = s;
  r.on_token = [&out](uint32_t id) {
    out.ids.push_back(id);
    return true;
  };
  r.on_done = [&out](const Finish& f) {
    out.fin = f;
    out.done = true;
  };
  return r;
}

void drain(Scheduler& s) {
  long n = 0;
  while ((s.waiting() != 0 || s.active() != 0) && n++ < 1000000) s.tick();
  CHECK(s.waiting() == 0 && s.active() == 0);
}

// Fan-out and join, bitwise per card, threads.
void test_two_at_once() {
  CardMock c0, c1;
  setup(c0);
  setup(c1);
  c0.step_ms = c1.step_ms = 2;
  cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, /*hooked=*/true, /*wide_stride=*/true);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  server::Sampling seeded;
  seeded.greedy = false;
  seeded.seed = 11;
  seeded.has_seed = true;
  Out a, b;
  g_max_in_step = 0;
  CHECK(s.submit(req(P(1, 21), 30, a)) != nullptr);
  CHECK(s.submit(req(P(2, 13), 30, b, seeded)) != nullptr);
  drain(s);
  CHECK_EQ(a.fin.slot, 0);
  CHECK_EQ(b.fin.slot, 1);
  CHECK(a.ids == alone(P(1, 21), 30));
  CHECK(b.ids == alone(P(2, 13), 30, seeded));
  CHECK(b.ids != alone(P(2, 13), 30));
  // Each card's engine saw one thread, its own; never the scheduler's.
  CHECK_EQ(c0.threads.size(), size_t(1));
  CHECK_EQ(c1.threads.size(), size_t(1));
  CHECK(*c0.threads.begin() == eng.thread_of(0));
  CHECK(*c1.threads.begin() == eng.thread_of(1));
  CHECK(eng.thread_of(0) != eng.thread_of(1));
  CHECK(c0.threads.count(std::this_thread::get_id()) == 0);
  CHECK_EQ(g_max_in_step.load(), 2);   // the two cards stepped at once
  std::printf("two at once: each request's ids equal it alone on a fresh card; one thread per card; the cards "
              "step concurrently\n");
}

// card 1 fails mid-request; card 0's request finishes as alone.
void test_card_failure() {
  CardMock c0, c1;
  setup(c0);
  setup(c1);
  c1.fail_step = 4;
  cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, false, true);
  Scheduler s(eng, SchedulerOptions{});
  Out a, b;
  CHECK(s.submit(req(P(3, 9), 20, a)) != nullptr);
  CHECK(s.submit(req(P(4, 9), 20, b)) != nullptr);
  drain(s);
  CHECK_EQ(b.fin.reason, Finish::Error);
  CHECK(b.fin.error.find("device lost") != std::string::npos);
  CHECK_EQ(b.ids.size(), size_t(4));   // the fourth step's id was out with the third
  CHECK_EQ(a.fin.reason, Finish::Length);
  CHECK(a.ids == alone(P(3, 9), 20));
  // Card 1 serves again after a reset.
  c1.fail_step = 0;
  Out c;
  CHECK(s.submit(req(P(5, 9), 5, c)) != nullptr);
  drain(s);
  CHECK_EQ(c.fin.reason, Finish::Length);
  std::printf("card failure: card 1's error ended its request only (after 4 streamed ids); card 0's ran to the end\n");
}

// B3 on the host: A on card 0; X (sharing A's start) then holds card 0; A's continuation goes to card 1 and is
// restored there from the snapshot card 0 saved in the one host store.
void test_restore_across_cards() {
  CardMock c0, c1;
  setup(c0);
  setup(c1);
  cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, true, true);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  const std::vector<uint32_t> A = P(6, 19);
  Out a;
  CHECK(s.submit(req(A, 9, a)) != nullptr);
  drain(s);
  CHECK_EQ(a.fin.slot, 0);
  std::vector<uint32_t> xp(A.begin(), A.begin() + 6);
  xp.push_back(7777);
  Out x;
  CHECK(s.submit(req(xp, 500, x)) != nullptr);
  s.tick();
  std::vector<uint32_t> a2 = A;
  a2.insert(a2.end(), a.ids.begin(), a.ids.end());
  for (uint32_t t : {9001u, 9002u, 9003u}) a2.push_back(t);
  Out b;
  CHECK(s.submit(req(a2, 12, b)) != nullptr);
  drain(s);
  CHECK_EQ(x.fin.slot, 0);
  CHECK_EQ(b.fin.slot, 1);
  CHECK_EQ(cache.last_kind(1), server::PrefixCache::Plan::Restore);
  CHECK_EQ(b.fin.cached_tokens, uint32_t(A.size() + a.ids.size()));
  CHECK(c1.state_loads > 0);
  CHECK(b.ids == alone(a2, 12));
  std::printf("restore across cards: A's snapshot from card 0 restored on card 1 at %u, ids as a cold run\n",
              b.fin.cached_tokens);
}

// The prompt is cut where one Engine::prefill call cuts it: hooked (the cache on) at every stride end from the
// absolute position; without the hook every chunk from the call's start.
void test_prefill_cut() {
  {
    CardMock c0, c1;
    setup(c0);
    setup(c1);
    cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, true, true);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 1 << 20, alloc);
    Scheduler s(eng, SchedulerOptions{}, &cache);
    Out a;
    CHECK(s.submit(req(P(7, 30), 2, a)) != nullptr);
    drain(s);
    CHECK(c0.prefill_calls == std::vector<size_t>({8, 8, 8, 6}));
    // A continuation from pos 32 (30 + 2): the resident session continues; the tail is cut at the stride end 40.
    std::vector<uint32_t> p2 = P(7, 30);
    p2.insert(p2.end(), a.ids.begin(), a.ids.end());
    for (uint32_t i = 0; i < 12; ++i) p2.push_back(8000 + i);
    Out b;
    c0.prefill_calls.clear();
    CHECK(s.submit(req(p2, 2, b)) != nullptr);
    drain(s);
    CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Continue);
    CHECK(c0.prefill_calls == std::vector<size_t>({8, 4}));
  }
  {
    CardMock c0, c1;
    setup(c0);
    setup(c1);
    cli::ReplicaEngine eng({{&c0, 16}, {&c1, 16}}, false, true);
    CHECK_EQ(eng.prefill_cut(0, 0, 40), 16U);
    CHECK_EQ(eng.prefill_cut(0, 16, 40 - 16), 16U);
    CHECK_EQ(eng.prefill_cut(0, 32, 8), 8U);
    // Hooked, wide stride at cap 4096 over 2048-blocks: every 4096 from the absolute position.
    cli::ReplicaEngine wide({{&c0, 4096}, {&c1, 4096}}, true, true);
    CHECK_EQ(wide.prefill_cut(0, 5000, 100000), 8192U - 5000U);
  }
  {
    // tail, scaled (block 4, chunk 8, tail 12): a 30-id prompt runs 8-id chunks to 16 = (30 - 12)
    // rounded down to a block, then block-wide ones. The scheduler's cut carries the tail; the card's loop re-cuts
    // that one chunk with none, so an 8-id chunk reaches the card whole.
    CardMock c0, c1;
    setup(c0);
    setup(c1);
    cli::ReplicaEngine eng({{&c0, 8, nullptr, 12}, {&c1, 8, nullptr, 12}}, true, true);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 1 << 20, alloc);
    Scheduler s(eng, SchedulerOptions{}, &cache);
    Out a;
    CHECK(s.submit(req(P(7, 30), 2, a)) != nullptr);
    drain(s);
    CHECK(c0.prefill_calls == std::vector<size_t>({8, 8, 4, 4, 4, 2}));
  }
  {
    // on the engines' block and restore grid: a chunk of the scheduler's reaches the card whole, only the prompt's own
    // grid point (8960 of 9000 ids) is one more cut
    CardMock c0, c1;
    for (CardMock* c : {&c0, &c1}) {
      setup(*c, 16384);
      c->blk = 2048;
      c->grid = 64;
    }
    cli::ReplicaEngine eng({{&c0, 4096}, {&c1, 4096}}, true, true);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 1 << 20, alloc);
    Scheduler s(eng, SchedulerOptions{}, &cache);
    Out a;
    CHECK(s.submit(req(P(7, 9000), 2, a)) != nullptr);
    drain(s);
    CHECK(c0.prefill_calls == std::vector<size_t>({4096, 4096, 768, 40}));
  }
  std::printf("prefill cut: 8/8/8/6 hooked, a continuation from 32 cut at 40; unhooked from the call's start\n");
}

// --prefix-split-last through the replica engine: the last prompt id goes through the card's ingest.
void test_split_last_and_lookup() {
  CardMock c0, c1;
  setup(c0);
  setup(c1);
  cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, true, true);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  Out a;
  SchedRequest r = req(P(8, 12), 6, a);
  r.split_last = true;
  CHECK(s.submit(std::move(r)) != nullptr);
  drain(s);
  CHECK_EQ(c0.ingested, size_t(1));
  CHECK(c0.prefill_calls == std::vector<size_t>({8, 3}));
  CHECK(a.ids == alone(P(8, 12), 6));
  // A lookup row's proposer reaches its card's step_drafts.
  CardMock l0, l1;
  setup(l0);
  setup(l1);
  l0.lookup_k = l1.lookup_k = 3;
  cli::ReplicaEngine leng({{&l0, 8}, {&l1, 8}}, false, true);
  SchedulerOptions o;
  o.lookup = true;
  o.lookup_adaptive.max_k = 3;
  o.lookup_adaptive.cost = server::MtpCost::int8_head().with_free_drafts();
  Scheduler ls(leng, o);
  Out la, lb;
  CHECK(ls.submit(req(P(9, 10), 7, la)) != nullptr);
  CHECK(ls.submit(req(P(10, 10), 7, lb)) != nullptr);
  drain(ls);
  CHECK(l0.proposals > 0 && l1.proposals > 0);
  CHECK(la.ids == alone(P(9, 10), 7));
  std::printf("split-last: prefill 8 + 3, the last id ingested; lookup rows reach each card's step_drafts\n");
}

// The cards do not wait on each other. Card 1's long prefill (8 calls of 40 ms) leaves card 0's
// decode rate as it was idle; two prompts arriving together prefill on both cards at once. The scheduler's own
// thread (start()) drives it, as in the server.
void test_cards_do_not_wait() {
  CardMock c0, c1;
  setup(c0, 4096);
  setup(c1, 4096);
  c0.step_ms = c1.step_ms = 1;
  c0.prefill_ms = c1.prefill_ms = 40;
  cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, false, true);
  Scheduler s(eng, SchedulerOptions{});
  s.start();
  std::atomic<size_t> a_ids{0};
  std::atomic<bool> a_done{false}, b_first{false}, b_done{false};
  SchedRequest ra;
  ra.prompt = P(11, 4);
  ra.max_tokens = 3000;
  ra.on_token = [&](uint32_t) {
    ++a_ids;
    return true;
  };
  ra.on_done = [&](const Finish&) { a_done = true; };
  auto ja = s.submit(std::move(ra));
  CHECK(ja != nullptr);
  while (a_ids < 5) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const auto t0 = Clock::now();
  const size_t n0 = a_ids;
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  const double idle_rate = double(a_ids - n0) / std::chrono::duration<double>(Clock::now() - t0).count();
  SchedRequest rb;
  rb.prompt = P(12, 64);   // 8 card-1 calls of 40 ms
  rb.max_tokens = 3;
  rb.on_token = [&](uint32_t) {
    b_first = true;
    return true;
  };
  rb.on_done = [&](const Finish&) { b_done = true; };
  const auto t1 = Clock::now();
  const size_t n1 = a_ids;
  CHECK(s.submit(std::move(rb)) != nullptr);
  while (!b_first) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const double during = std::chrono::duration<double>(Clock::now() - t1).count();
  const double busy_rate = double(a_ids - n1) / during;
  CHECK(during >= 0.3);              // the prefill really took 8 x 40 ms
  CHECK(busy_rate >= 0.6 * idle_rate);   // card 0 decoded on while card 1 prefilled (lockstep: ~25 ids / s)
  s.cancel(ja);
  while (!a_done || !b_done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  // Two prompts together: both cards prefill at once - about one prompt's time, not two.
  std::atomic<int> firsts{0}, dones{0};
  const auto t2 = Clock::now();
  for (uint32_t k : {13u, 14u}) {
    SchedRequest r;
    r.prompt = P(k, 64);
    r.max_tokens = 1;
    r.on_token = [&](uint32_t) {
      ++firsts;
      return true;
    };
    r.on_done = [&](const Finish&) { ++dones; };
    CHECK(s.submit(std::move(r)) != nullptr);
  }
  while (dones < 2) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const double both = std::chrono::duration<double>(Clock::now() - t2).count();
  s.stop();
  CHECK_EQ(firsts.load(), 2);
  CHECK(both < 1.5 * 8 * 0.040);   // in series it would be >= 0.64 s
  std::printf("cards do not wait: card 0 at %.0f ids/s idle, %.0f ids/s while card 1 prefilled for %.2f s; two "
              "prompts together in %.2f s\n", idle_rate, busy_rate, during, both);
}

void test_cards_must_agree() {
  CardMock c0, c1;
  setup(c0);
  setup(c1);
  c1.blk = 8;
  bool threw = false;
  try {
    cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, true, true);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  // Per-card lengths: the scheduler sees each card's own max_len.
  CardMock d0, d1;
  setup(d0, 1024);
  setup(d1, 512);
  cli::ReplicaEngine eng({{&d0, 8}, {&d1, 8}}, false, true);
  CHECK_EQ(eng.max_len(), 1024U);
  CHECK_EQ(eng.slot_max_len(1), 512U);
  std::printf("cards that differ in block are refused; per-card max_len reported\n");
}

// Replica x slots: a host stand-in for cli::SlotsEngine - one card's slots, each a CardMock, behind
// server::BatchEngineIface. Records the thread of every call, the rows of every step call and the order of its prefill
// and step calls ('p' / 's'); a failing slot fails its own row only (SlotsFailed), as SlotsEngine's rows are separate.
struct SlotsCard : server::BatchEngineIface {
  std::vector<std::unique_ptr<CardMock>> slot;
  std::mutex mu;
  std::set<std::thread::id> threads;
  std::vector<size_t> step_rows;
  std::string log;
  uint32_t budget = 8;
  explicit SlotsCard(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
      slot.push_back(std::make_unique<CardMock>());
      setup(*slot.back());
    }
  }
  void seen() {
    std::lock_guard<std::mutex> lock(mu);
    threads.insert(std::this_thread::get_id());
  }
  uint32_t slots() override { return static_cast<uint32_t>(slot.size()); }
  uint32_t max_len() override { return slot[0]->maxlen; }
  uint32_t slot_max_len(uint32_t s) override { return slot.at(s)->maxlen; }
  uint32_t pos(uint32_t s) override {
    seen();
    return slot.at(s)->pos();
  }
  void reset(uint32_t s) override {
    seen();
    slot.at(s)->reset();
  }
  std::vector<bool> sampled_last;   // per prompt end: the chunk carried a sampled request's sampling
  size_t masked_last = 0;           // prompt ends whose chunk carried the request's mask
  bool redraws = false;
  std::vector<uint32_t> redrawn;    // the slots redraw_banned named
  bool redraws_banned() override { return redraws; }
  void redraw_banned(uint32_t s, const server::Sampling&) override {
    seen();
    redrawn.push_back(s);
  }
  void prefill(const std::vector<Chunk>& chunks) override {
    seen();
    log += 'p';
    for (const Chunk& c : chunks) {
      if (c.last) sampled_last.push_back(c.sampling != nullptr && !c.sampling->greedy);
      if (c.last && c.masked != nullptr) ++masked_last;
      std::vector<uint32_t> ids(c.ids, c.ids + c.n);
      if (c.replay) slot.at(c.slot)->ingest(ids);
      else slot.at(c.slot)->prefill(ids);
    }
  }
  std::optional<uint32_t> pending_id(uint32_t s, const server::Sampling& sampling) override {
    seen();
    return slot.at(s)->pending_id(sampling);
  }
  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    seen();
    log += 's';
    step_rows.push_back(rows.size());
    std::vector<uint32_t> ids(rows.size(), 0);
    std::vector<std::string> errors(rows.size());
    std::vector<std::vector<uint32_t>> runs(rows.size());
    bool failed = false;
    for (size_t i = 0; i < rows.size(); ++i) {
      try {
        ids[i] = slot.at(rows[i].slot)->step(*rows[i].sampling);
        runs[i] = {ids[i]};
      } catch (const std::exception& e) {
        errors[i] = e.what();
        failed = true;
      }
    }
    if (failed) throw server::SlotsFailed(std::move(errors), std::move(runs));
    return ids;
  }
  uint32_t row_budget(uint32_t active) override { return active <= 1 ? 0 : budget; }
  uint32_t window = 0;   // lookup inside the drafter (Inkling's slots)
  uint32_t dflash_window() override { return window; }
  uint32_t block() override { return slot[0]->blk; }
  size_t state_bytes() override { return slot[0]->state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return slot[0]->kv_bytes(n); }
  void save_state(uint32_t s, void* h) override {
    seen();
    slot.at(s)->save_state(h);
  }
  void load_state(uint32_t s, const void* h, uint32_t at) override {
    seen();
    slot.at(s)->load_state(h, at);
  }
  void save_kv(uint32_t s, uint32_t b, uint32_t e, void* h) override { slot.at(s)->save_kv(b, e, h); }
  void load_kv(uint32_t s, uint32_t b, uint32_t e, const void* h) override { slot.at(s)->load_kv(b, e, h); }
};

// Two cards of two slots: four requests at once, each as alone; one step call per card (its two rows), on that
// card's thread; the slots are card 0's then card 1's; the grants spread over the cards (the most free slots first).
void test_slots_per_card() {
  SlotsCard c0(2), c1(2);
  cli::ReplicaEngine eng({{nullptr, 8, &c0}, {nullptr, 8, &c1}}, /*hooked=*/false, /*wide_stride=*/true);
  CHECK_EQ(eng.slots(), 4U);
  CHECK_EQ(eng.card_of(0), 0U);
  CHECK_EQ(eng.card_of(1), 0U);
  CHECK_EQ(eng.card_of(2), 1U);
  CHECK_EQ(eng.card_of(3), 1U);
  CHECK_EQ(eng.card_row_budget(0, 2), 8U);
  CHECK_EQ(eng.card_row_budget(1, 1), 0U);
  Scheduler s(eng, SchedulerOptions{});
  server::Sampling seeded;
  seeded.greedy = false;
  seeded.seed = 5;
  seeded.has_seed = true;
  Out a, b, c, d;
  CHECK(s.submit(req(P(21, 17), 25, a)) != nullptr);
  CHECK(s.submit(req(P(22, 9), 25, b, seeded)) != nullptr);
  CHECK(s.submit(req(P(23, 12), 25, c)) != nullptr);
  CHECK(s.submit(req(P(24, 20), 25, d)) != nullptr);
  drain(s);
  // a: card 0 (2 free each, the first); b: card 1 (2 free against 1); c: card 0; d: card 1.
  CHECK_EQ(a.fin.slot, 0);
  CHECK_EQ(b.fin.slot, 2);
  CHECK_EQ(c.fin.slot, 1);
  CHECK_EQ(d.fin.slot, 3);
  CHECK(a.ids == alone(P(21, 17), 25));
  CHECK(b.ids == alone(P(22, 9), 25, seeded));
  CHECK(c.ids == alone(P(23, 12), 25));
  CHECK(d.ids == alone(P(24, 20), 25));
  CHECK_EQ(c0.threads.size(), size_t(1));
  CHECK_EQ(c1.threads.size(), size_t(1));
  CHECK(*c0.threads.begin() == eng.thread_of(0));
  CHECK(*c1.threads.begin() == eng.thread_of(1));
  CHECK(*std::max_element(c0.step_rows.begin(), c0.step_rows.end()) == 2);
  CHECK(*std::max_element(c1.step_rows.begin(), c1.step_rows.end()) == 2);
  // The prompt's last chunk reaches the card with its request's sampling (b, seeded, on card 1).
  CHECK(c0.sampled_last == std::vector<bool>({false, false}));
  CHECK(c1.sampled_last == std::vector<bool>({true, false}));
  std::printf("slots per card: 4 requests on 2 x 2 slots as alone; one step call per card on its thread; grants "
              "0, 2, 1, 3; the first id peeked on the card's thread; the sampling reaches the prompt's last chunk\n");
}

// The redraw of a masked request's banned id: on only where every card's engine redraws; the slot's own card on its
// thread (a single-sequence card's engine, a card's slots by their local number); the prompt's last chunk carries the
// mask to a card with slots, on its whole path and on the replay.
void test_redraw_forward() {
  std::vector<uint32_t> banned{7};
  server::Sampling mask;
  mask.ban(banned);
  {
    CardMock c0, c1;
    setup(c0);
    setup(c1);
    c0.redraws = true;
    cli::ReplicaEngine off({{&c0, 8}, {&c1, 8}}, false, true);
    CHECK(!off.redraws_banned());
    c1.redraws = true;
    cli::ReplicaEngine eng({{&c0, 8}, {&c1, 8}}, false, true);
    CHECK(eng.redraws_banned());
    eng.redraw_banned(1, mask);
    CHECK_EQ(c0.redrawn, size_t(0));
    CHECK_EQ(c1.redrawn, size_t(1));
    CHECK(c1.threads.count(eng.thread_of(1)) == 1 && c1.threads.count(std::this_thread::get_id()) == 0);
  }
  SlotsCard c0(2), c1(2);
  c0.redraws = c1.redraws = true;
  cli::ReplicaEngine eng({{nullptr, 8, &c0}, {nullptr, 8, &c1}}, false, true);
  CHECK(eng.redraws_banned());
  eng.redraw_banned(3, mask);
  CHECK(c0.redrawn.empty() && c1.redrawn == std::vector<uint32_t>({1}));
  const std::vector<uint32_t> p = P(31, 9);
  eng.reset(2);
  server::BatchEngineIface::Chunk whole{2, p.data(), uint32_t(p.size()), true};
  whole.masked = &mask;
  eng.prefill({whole});
  CHECK_EQ(c1.masked_last, size_t(1));
  eng.reset(2);
  server::BatchEngineIface::Chunk head{2, p.data(), uint32_t(p.size()) - 1, false};
  server::BatchEngineIface::Chunk last{2, p.data() + p.size() - 1, 1, true, true};
  head.masked = last.masked = &mask;
  eng.prefill({head});
  eng.prefill({last});
  CHECK_EQ(c1.masked_last, size_t(2));
  CHECK_EQ(c0.masked_last, size_t(0));
  std::printf("redraw forward: on only where every card redraws; the slot's card on its thread, by its local slot; the "
              "mask on the prompt's last chunk\n");
}

// Lookup inside the drafter on cards of several slots: the cards' window is the engine's.
void test_slots_lookup_window() {
  SlotsCard c0(2), c1(2);
  c0.window = c1.window = 16;
  cli::ReplicaEngine eng({{nullptr, 8, &c0}, {nullptr, 8, &c1}}, /*hooked=*/false, /*wide_stride=*/true);
  CHECK_EQ(eng.dflash_window(), 16U);
  std::printf("slots lookup window: cards of several slots report their drafter's lookup window\n");
}

// Routing: a continuation goes to the slot (card) holding its prefix even when the other card has more free slots;
// cold requests go to the card with the most free slots.
void test_slots_affinity() {
  SlotsCard c0(2), c1(2);
  cli::ReplicaEngine eng({{nullptr, 8, &c0}, {nullptr, 8, &c1}}, true, true);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  const std::vector<uint32_t> A = P(31, 14);
  Out a;
  CHECK(s.submit(req(A, 6, a)) != nullptr);
  drain(s);
  CHECK_EQ(a.fin.slot, 0);
  Out x, y;
  CHECK(s.submit(req(P(32, 9), 400, x)) != nullptr);   // cold: card 0 and 1 have 2 free - slot 1 holds nothing
  s.tick();
  CHECK(s.submit(req(P(33, 9), 400, y)) != nullptr);   // cold: card 1 has 2 free, card 0 one
  s.tick();
  std::vector<uint32_t> a2 = A;
  a2.insert(a2.end(), a.ids.begin(), a.ids.end());
  a2.push_back(9100);
  Out b;
  CHECK(s.submit(req(a2, 5, b)) != nullptr);           // its prefix on slot 0: card 0, though card 1 has more free
  drain(s);
  CHECK_EQ(x.fin.slot, 1);
  CHECK_EQ(y.fin.slot, 2);
  CHECK_EQ(b.fin.slot, 0);
  CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Continue);
  CHECK(b.ids == alone(a2, 5));
  std::printf("slots affinity: cold requests to the card with the most free slots (1, 2), the continuation to its "
              "slot 0\n");
}

// A card with slots beside a single-sequence card; a long prompt on a card whose other slot decodes: the card runs
// chunk, step, chunk, step (its rows sit out the ticks its chunk runs), and the other card steps on.
void test_slots_chunk_step_alternate() {
  SlotsCard c0(2);
  CardMock c1;
  setup(c1);
  cli::ReplicaEngine eng({{nullptr, 8, &c0}, {&c1, 8}}, false, true);
  CHECK_EQ(eng.slots(), 3U);
  CHECK_EQ(eng.card_of(2), 1U);
  CHECK_EQ(eng.card_row_budget(1, 1), 0U);
  Scheduler s(eng, SchedulerOptions{});
  Out a, b;
  CHECK(s.submit(req(P(41, 5), 300, a)) != nullptr);   // card 0 (2 free against 1): slot 0
  // A tick only polls the card's prefill (it runs on the card's thread): as drain, bound by ticks, not by time.
  for (long i = 0; i < 1000000 && a.ids.size() < 3; ++i) s.tick();
  CHECK(a.ids.size() >= 3);
  Out c;
  CHECK(s.submit(req(P(43, 5), 300, c)) != nullptr);   // card 1 (no request running there): slot 2
  CHECK(s.submit(req(P(42, 40), 4, b)) != nullptr);    // card 0's slot 1, the one free - 5 chunks of 8
  drain(s);
  CHECK_EQ(a.fin.slot, 0);
  CHECK_EQ(b.fin.slot, 1);
  CHECK_EQ(c.fin.slot, 2);
  CHECK(a.ids == alone(P(41, 5), 300));
  CHECK(b.ids == alone(P(42, 40), 4));
  CHECK(c.ids == alone(P(43, 5), 300));
  const std::string& log = c0.log;
  const size_t first = log.find('p', 1), last = log.rfind('p');
  CHECK(first != std::string::npos && last > first);
  CHECK_EQ(std::count(log.begin() + long(first), log.begin() + long(last) + 1, 'p'), long(5));
  for (size_t i = first; i < last; ++i) CHECK(log[i] != log[i + 1]);   // p s p s ... p
  std::printf("chunk / step alternate: card 0's calls %s...; a single-sequence card beside a slots card\n",
              log.substr(0, std::min<size_t>(log.size(), 20)).c_str());
}

// A row failing on a card with slots ends that request only: the card's other row and the other card's go on.
void test_slots_row_failure() {
  SlotsCard c0(2), c1(2);
  c0.slot[1]->fail_step = 4;
  cli::ReplicaEngine eng({{nullptr, 8, &c0}, {nullptr, 8, &c1}}, false, true);
  Scheduler s(eng, SchedulerOptions{});
  Out a, b, c;
  CHECK(s.submit(req(P(51, 9), 20, a)) != nullptr);   // slot 0
  CHECK(s.submit(req(P(52, 9), 20, b)) != nullptr);   // slot 2
  CHECK(s.submit(req(P(53, 9), 20, c)) != nullptr);   // slot 1: fails at its 4th step
  drain(s);
  CHECK_EQ(c.fin.slot, 1);
  CHECK_EQ(c.fin.reason, Finish::Error);
  CHECK(c.fin.error.find("device lost") != std::string::npos);
  CHECK_EQ(c.ids.size(), size_t(4));   // the fourth step's id was out with the third
  CHECK_EQ(a.fin.reason, Finish::Length);
  CHECK_EQ(b.fin.reason, Finish::Length);
  CHECK(a.ids == alone(P(51, 9), 20));
  CHECK(b.ids == alone(P(52, 9), 20));
  std::printf("slots row failure: card 0's slot 1 failed alone (after 4 streamed ids); its slot 0 and card 1 ran on\n");
}

}  // namespace

// a KV page pool per card. Two long requests go to the two cards (the one with the most free pages
// first), each served as alone; the first's next turn follows its prefix to its card (a continuation there); each
// card's pages are its own - the other card's stay as they were. Each card a pooled MockBatchEngine.
std::vector<uint32_t> pooled_alone(const std::vector<uint32_t>& prompt, uint32_t n) {
  MockBatchEngine e(1, 8192);
  e.blk = 256;
  Scheduler s(e, SchedulerOptions{});
  Out o;
  CHECK(s.submit(req(prompt, n, o)) != nullptr);
  drain(s);
  return o.ids;
}

void test_pool_per_card() {
  MockBatchEngine c0(2, 8192), c1(2, 8192);
  for (MockBatchEngine* c : {&c0, &c1}) {
    c->blk = 256;
    c->pool = 40;
    c->cut = 512;
  }
  cli::ReplicaEngine eng({{nullptr, 512, &c0}, {nullptr, 512, &c1}}, /*hooked=*/true, /*wide_stride=*/true);
  CHECK_EQ(eng.kv_pool_pages(), 80u);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 26, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  const std::vector<uint32_t> A = P(41, 6000), B = P(42, 6000);
  Out a, b;
  CHECK(s.submit(req(A, 20, a)) != nullptr);
  drain(s);
  CHECK(s.submit(req(B, 20, b)) != nullptr);
  drain(s);
  CHECK_EQ(a.fin.slot, 0);
  CHECK_EQ(b.fin.slot, 2);   // card 1: 40 free pages against card 0's 15
  CHECK(a.ids == pooled_alone(A, 20));
  CHECK(b.ids == pooled_alone(B, 20));
  CHECK_EQ(eng.card_pages_free(0), 15u);
  CHECK_EQ(eng.card_pages_free(1), 15u);
  std::vector<uint32_t> a2 = A;
  a2.insert(a2.end(), a.ids.begin(), a.ids.end());
  for (uint32_t i = 0; i < 5; ++i) a2.push_back(9100 + i);
  Out x;
  CHECK(s.submit(req(a2, 10, x)) != nullptr);
  drain(s);
  CHECK_EQ(x.fin.slot, 0);
  CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Continue);
  CHECK(x.ids == pooled_alone(a2, 10));
  CHECK_EQ(eng.card_pages_free(1), 15u);   // card 1 untouched
  std::printf("pool per card: two long requests on the two cards (25 pages each of 40), as alone; the first's next "
              "turn continues on its card\n");
}

// One KV page pool shared by single-sequence cards (Qwen3.8-Flash-Next's requests of one engine,
// cli::ReplicaEngine::SharedPool), a host model of it: pages of the mock's block, taken on a card's own thread.
struct HostPool {
  std::mutex mu;
  uint32_t total = 0, blk = 0;
  uint32_t held[2] = {0, 0};
  uint32_t free() {
    std::lock_guard<std::mutex> lock(mu);
    return total - held[0] - held[1];
  }
  bool take(uint32_t card, uint32_t upto) {
    std::lock_guard<std::mutex> lock(mu);
    const uint32_t want = (upto + blk - 1) / blk;
    if (want <= held[card]) return true;
    if (want - held[card] > total - held[0] - held[1]) return false;
    held[card] = want;
    return true;
  }
};
thread_local uint32_t t_card = 0;   // the card a worker thread runs (set by Card::on_thread)
struct PoolCard : CardMock {
  HostPool* pool = nullptr;
  uint32_t idx = 0;
  void reset() override {
    CardMock::reset();
    std::lock_guard<std::mutex> lock(pool->mu);
    pool->held[idx] = 0;   // the request's pages back to the pool
  }
};

void test_shared_pool() {
  HostPool hp;
  hp.blk = 4;
  hp.total = 16;   // one request's context: 64 positions of 4
  PoolCard c0, c1;
  for (uint32_t i = 0; i < 2; ++i) {
    PoolCard& c = i ? c1 : c0;
    setup(c, 64);
    c.pool = &hp;
    c.idx = i;
  }
  cli::ReplicaEngine::SharedPool sp{[&] { return hp.total; }, [&] { return hp.free(); },
                                    [&](uint32_t c) {
                                      std::lock_guard<std::mutex> lock(hp.mu);
                                      return hp.held[c];
                                    },
                                    [&](uint32_t upto) { return hp.take(t_card, upto); }};
  cli::ReplicaEngine eng({{&c0, 8, nullptr, 0, [] { t_card = 0; }}, {&c1, 8, nullptr, 0, [] { t_card = 1; }}},
                         /*hooked=*/true, /*wide_stride=*/true, sp);
  CHECK(eng.pool_shared());
  CHECK_EQ(eng.kv_pool_pages(), 16u);   // the pool once, not a card's each
  CHECK_EQ(eng.card_pool_pages(1), 16u);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  // A on card 0 ends and keeps its pages as an idle session; B (another prompt) needs more than the rest: card 0's
  // idle session leaves the pool for it, so B gets every id it asked for, as alone
  Out a, b;
  CHECK(s.submit(req(P(51, 30), 12, a)) != nullptr);
  drain(s);
  CHECK(a.ids == alone(P(51, 30), 12));
  CHECK(hp.held[a.fin.slot] > 8);
  CHECK(s.submit(req(P(52, 30), 12, b)) != nullptr);
  drain(s);
  CHECK(b.fin.slot != a.fin.slot);   // the empty card, whose free pages alone do not cover B
  CHECK_EQ(b.fin.completion_tokens, 12u);
  CHECK(b.ids == alone(P(52, 30), 12));
  CHECK(hp.held[0] + hp.held[1] <= hp.total);
  std::printf("shared pool: one pool across the cards, counted once; a request on one card takes the pages of the "
              "other card's idle session, as alone\n");
}

// Two pools, each shared by two single-sequence cards (--parallel replica of two pooled engines: Card::pool, the
// scheduler's pool_group): each pool counted once, a card's free pages its pool's, and a request takes pages only from
// its own pool's idle sessions - the other pool's idle session keeps its pages.
thread_local HostPool* t_pool = nullptr;
void test_pool_groups() {
  HostPool hp[2];
  PoolCard c[4];
  for (uint32_t g = 0; g < 2; ++g) {
    hp[g].blk = 4;
    hp[g].total = 16;
  }
  std::vector<cli::ReplicaEngine::Card> cards;
  std::vector<cli::ReplicaEngine::SharedPool> pools;
  for (uint32_t i = 0; i < 4; ++i) {
    setup(c[i], 64);
    c[i].pool = &hp[i / 2];
    c[i].idx = i % 2;
    cards.push_back({&c[i], 8, nullptr, 0, [i, p = &hp[i / 2]] {
                       t_card = i % 2;
                       t_pool = p;
                     },
                     i / 2});
  }
  for (uint32_t g = 0; g < 2; ++g)
    pools.push_back({[p = &hp[g]] { return p->total; }, [p = &hp[g]] { return p->free(); },
                     [p = &hp[g], g](uint32_t card) {
                       std::lock_guard<std::mutex> lock(p->mu);
                       return p->held[card - 2 * g];
                     },
                     [](uint32_t upto) { return t_pool->take(t_card, upto); }});
  cli::ReplicaEngine eng(cards, /*hooked=*/true, /*wide_stride=*/true, std::move(pools));
  CHECK(!eng.pool_shared());
  CHECK(eng.pool_group(0) == 0 && eng.pool_group(1) == 0 && eng.pool_group(2) == 1 && eng.pool_group(3) == 1);
  CHECK_EQ(eng.kv_pool_pages(), 32u);   // each pool once
  CHECK_EQ(eng.card_pool_pages(3), 16u);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  // one long request on each pool, both left as idle sessions; then two more long ones: each needs its own pool's idle
  // session's pages, never the other pool's
  Out a, b, x, y;
  CHECK(s.submit(req(P(61, 30), 12, a)) != nullptr);
  CHECK(s.submit(req(P(62, 30), 12, b)) != nullptr);
  drain(s);
  CHECK(a.ids == alone(P(61, 30), 12) && b.ids == alone(P(62, 30), 12));
  CHECK(eng.pool_group(a.fin.slot) != eng.pool_group(b.fin.slot));   // the emptier pool for the second
  CHECK(s.submit(req(P(63, 30), 12, x)) != nullptr);
  CHECK(s.submit(req(P(64, 30), 12, y)) != nullptr);
  drain(s);
  CHECK_EQ(x.fin.completion_tokens, 12u);
  CHECK_EQ(y.fin.completion_tokens, 12u);
  CHECK(x.ids == alone(P(63, 30), 12) && y.ids == alone(P(64, 30), 12));
  for (uint32_t g = 0; g < 2; ++g) CHECK(hp[g].held[0] + hp[g].held[1] <= hp[g].total);
  std::printf("pool groups: two pools of two cards, each counted once; long requests take their own pool's idle "
              "sessions' pages, as alone\n");
}

// Four cards as two pairs (ReplicaEngine's `pairs`): the two cards of a pool are one pair, the scheduler counts and
// queues per pair. A continuation returns to its session's pair, a pair's idle sessions are the only ones evicted for
// its requests.
void test_pairs() {
  HostPool hp[2];
  PoolCard c[4];
  for (uint32_t g = 0; g < 2; ++g) {
    hp[g].blk = 4;
    hp[g].total = 16;
  }
  std::vector<cli::ReplicaEngine::Card> cards;
  std::vector<cli::ReplicaEngine::SharedPool> pools;
  for (uint32_t i = 0; i < 4; ++i) {
    setup(c[i], 64);
    c[i].pool = &hp[i / 2];
    c[i].idx = i % 2;
    cards.push_back({&c[i], 8, nullptr, 0, [i, p = &hp[i / 2]] {
                       t_card = i % 2;
                       t_pool = p;
                     },
                     i / 2});
  }
  for (uint32_t g = 0; g < 2; ++g)
    pools.push_back({[p = &hp[g]] { return p->total; }, [p = &hp[g]] { return p->free(); },
                     [p = &hp[g], g](uint32_t card) {
                       std::lock_guard<std::mutex> lock(p->mu);
                       return p->held[card - 2 * g];
                     },
                     [](uint32_t upto) { return t_pool->take(t_card, upto); }});
  cli::ReplicaEngine eng(cards, /*hooked=*/true, /*wide_stride=*/true, pools, /*pairs=*/2);
  CHECK_EQ(eng.pairs(), 2u);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, SchedulerOptions{}, &cache);
  Out a, b;
  CHECK(s.submit(req(P(71, 30), 12, a)) != nullptr);
  CHECK(s.submit(req(P(72, 30), 12, b)) != nullptr);
  drain(s);
  CHECK(a.ids == alone(P(71, 30), 12) && b.ids == alone(P(72, 30), 12));
  CHECK(eng.pool_group(a.fin.slot) != eng.pool_group(b.fin.slot));   // sent together: one request each pair
  // B's conversation continues: back to B's pair
  std::vector<uint32_t> next = P(72, 30);
  next.insert(next.end(), b.ids.begin(), b.ids.end());
  for (uint32_t i = 0; i < 6; ++i) next.push_back(900 + i);
  Out b2;
  CHECK(s.submit(req(next, 6, b2)) != nullptr);
  drain(s);
  CHECK(b2.ids == alone(next, 6));
  CHECK_EQ(eng.pool_group(b2.fin.slot), eng.pool_group(b.fin.slot));
  CHECK(b2.fin.cached_tokens > 0);
  // a long request on each pair, then two more: each takes only its own pair's idle session's pages
  Out x, y;
  CHECK(s.submit(req(P(73, 30), 12, x)) != nullptr);
  CHECK(s.submit(req(P(74, 30), 12, y)) != nullptr);
  drain(s);
  CHECK(x.ids == alone(P(73, 30), 12) && y.ids == alone(P(74, 30), 12));
  for (uint32_t g = 0; g < 2; ++g) CHECK(hp[g].held[0] + hp[g].held[1] <= hp[g].total);
  std::printf("pairs: two pairs of two cards behind one engine: a request each pair, a continuation back to its pair, "
              "eviction within a pair\n");
}

int main() {
  test_pool_per_card();
  test_shared_pool();
  test_pool_groups();
  test_pairs();
  test_two_at_once();
  test_card_failure();
  test_restore_across_cards();
  test_prefill_cut();
  test_split_last_and_lookup();
  test_cards_must_agree();
  test_cards_do_not_wait();
  test_slots_per_card();
  test_slots_lookup_window();
  test_slots_affinity();
  test_slots_chunk_step_alternate();
  test_slots_row_failure();
  test_redraw_forward();
  std::printf("replica_engine_test: all cases passed\n");
  return 0;
}
