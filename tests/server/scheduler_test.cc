// the batching scheduler against a mock
// batched engine (tests/server/mock.h, MockBatchEngine), host only. Every request's ids
// must equal the same request served alone; the cases cover streaming order, per-row
// stops, disconnects, per-request seeds, the bounded queue, the prefix plan taken at the
// slot grant, both admission policies, and prefill fairness in mock ticks.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <memory>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "server/mock.h"
#include "server/chat_qwen4.h"
#include "server/scheduler.h"

namespace {

using server::Admission;
using server::Finish;
using server::SchedRequest;
using server::Scheduler;
using server::SchedulerOptions;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// What one request saw.
struct Out {
  std::vector<uint32_t> ids;
  std::vector<double> t;   // engine clock at each id
  Finish fin;
  int done_calls = 0;
  bool token_after_done = false;
};

struct Spec {
  std::vector<uint32_t> prompt;
  uint32_t max_tokens = 16;
  server::Sampling s;
  uint32_t stop_after = 0;   // on_token returns false at this many ids (0: never)
  uint32_t min_tokens = 0;
  bool ignore_eos = false;
};

std::vector<uint32_t> P(uint32_t key, uint32_t n) {
  std::vector<uint32_t> p{key};
  for (uint32_t i = 1; i < n; ++i) p.push_back(5000 + key * 131 + i);
  return p;
}

server::Sampling seeded(uint64_t seed) {
  server::Sampling s;
  s.greedy = false;
  s.seed = seed;
  s.has_seed = true;
  return s;
}

SchedRequest make(const Spec& spec, Out& out, const MockBatchEngine& eng) {
  SchedRequest r;
  r.prompt = spec.prompt;
  r.max_tokens = spec.max_tokens;
  r.sampling = spec.s;
  r.min_tokens = spec.min_tokens;
  r.ignore_eos = spec.ignore_eos;
  const uint32_t stop_after = spec.stop_after;
  r.on_token = [&out, &eng, stop_after](uint32_t id) {
    if (out.done_calls != 0) out.token_after_done = true;
    out.ids.push_back(id);
    out.t.push_back(eng.clock);
    return stop_after == 0 || out.ids.size() < stop_after;
  };
  r.on_done = [&out](const Finish& f) {
    out.fin = f;
    ++out.done_calls;
  };
  return r;
}

SchedulerOptions opts(uint32_t chunk = 512, Admission a = Admission::Interleave) {
  SchedulerOptions o;
  o.chunk = chunk;
  o.admission = a;
  o.eos_ids = {248046};
  return o;
}

void drain(Scheduler& s) {
  long n = 0;
  while ((s.waiting() != 0 || s.active() != 0) && n++ < 10000000) s.tick();
  CHECK(s.waiting() == 0 && s.active() == 0);
}

MockBatchEngine& configure(MockBatchEngine& e) {
  e.eos_at[11] = 3;   // A: EOS as its 3rd generated id
  e.eos_at[41] = 2;
  e.eos_at[42] = 2;
  return e;
}

// The reference: the request alone on a one-slot engine, no cache.
Out alone(const Spec& spec, uint32_t maxlen = 1024) {
  MockBatchEngine eng(1, maxlen);
  configure(eng);
  Scheduler s(eng, opts());
  Out out;
  CHECK(s.submit(make(spec, out, eng)) != nullptr);
  drain(s);
  CHECK_EQ(out.done_calls, 1);
  return out;
}

void same_as_alone(const char* what, const Spec& spec, const Out& got, uint32_t maxlen = 1024) {
  const Out ref = alone(spec, maxlen);
  if (got.ids != ref.ids) {
    std::fprintf(stderr, "%s: ids differ from the request served alone (%zu vs %zu)\n", what,
                 got.ids.size(), ref.ids.size());
    std::exit(1);
  }
  CHECK_EQ(got.fin.reason, ref.fin.reason);
  CHECK_EQ(got.done_calls, 1);
  CHECK(!got.token_after_done);
  CHECK_EQ(got.fin.completion_tokens, static_cast<uint32_t>(got.ids.size()));
}

void test_prompt_kv() {
  struct Rewindable : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    void truncate_to(uint32_t i, uint32_t at) override {
      Slot& s = slot.at(i);
      CHECK(at <= s.p);
      s.p = at;
      s.pending = false;
      s.state = 0;
      for (uint32_t j = 0; j < at; ++j) s.state = StateMockEngine::mix(s.state, s.kv[j]);
    }
  } eng(2);
  SchedulerOptions o = opts();
  o.reuse_prompt_kv = true;
  Scheduler scheduler(eng, o);
  const auto serve = [&](const Spec& spec, uint32_t cached) {
    Out out;
    CHECK(scheduler.submit(make(spec, out, eng)) != nullptr);
    drain(scheduler);
    same_as_alone("resident prompt", spec, out);
    CHECK_EQ(out.fin.cached_tokens, cached);
    return out.fin.slot;
  };
  const Spec a{P(1, 13), 4, {}}, b{P(2, 8), 3, {}};
  const int slot = serve(a, 0);
  CHECK(serve(b, 0) != slot);
  CHECK_EQ(serve(a, 12), slot);
  CHECK_EQ(serve({P(1, 16), 5, seeded(7)}, 12), slot);   // never reuse a decode row
  CHECK_EQ(serve({P(1, 10), 3, {}}, 9), slot);
  Spec edit = a;
  edit.prompt[5] = 77;
  CHECK_EQ(serve(edit, 5), slot);
  Spec bad = a;
  bad.prompt[8] = eng.bad_id;
  Out failed;
  CHECK(scheduler.submit(make(bad, failed, eng)) != nullptr);
  drain(scheduler);
  CHECK_EQ(failed.fin.reason, Finish::Error);
  serve(edit, 0);   // the failed write overwrote part of the old tail
  serve({{1}, 2, {}}, 0);

  // Both chats start with the same template. Keep the source review on its slot.
  Spec review{P(3, 512), 16, {}}, title{P(4, 25), 8, {}};
  std::copy_n(review.prompt.begin(), 3, title.prompt.begin());
  const int home = serve(review, 0);
  CHECK(serve(title, 0) != home);
  eng.peek = true;
  review.max_tokens = 1;
  CHECK_EQ(serve(review, 511), home);
  CHECK_EQ(eng.pos(home), 512u);   // the first id already ended the request
  review.max_tokens = 8;
  CHECK_EQ(serve(review, 511), home);
  CHECK_EQ(eng.pos(home), 519u);   // the eighth id needed no ninth prediction
}

// B1 at the scheduler, streaming order, (per-request seeds).
void test_batch_independence() {
  const std::vector<Spec> specs = {
      {P(1, 10), 30, {}},
      {P(2, 6), 30, seeded(7)},
      {P(3, 13), 25, seeded(7)},
      {P(4, 3), 40, {}},
  };
  MockBatchEngine eng(4);
  configure(eng);
  Scheduler s(eng, opts(4));   // chunks of 4: every prompt but the last is chunked
  std::vector<Out> outs(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
  drain(s);
  bool four_rows = false;
  for (const auto& e : eng.events) four_rows = four_rows || e == "step 0 1 2 3";
  CHECK(four_rows);
  for (size_t i = 0; i < specs.size(); ++i) {
    same_as_alone("batch independence", specs[i], outs[i]);
    CHECK_EQ(outs[i].fin.reason, Finish::Length);
  }
  CHECK(outs[1].ids != outs[2].ids);
  // The seeded request with other company (a different batch, other slots): same ids.
  MockBatchEngine eng2(2);
  configure(eng2);
  Scheduler s2(eng2, opts(512));
  Out other, again;
  CHECK(s2.submit(make({P(9, 20), 50, seeded(3)}, other, eng2)) != nullptr);
  s2.tick();
  s2.tick();
  CHECK(s2.submit(make(specs[1], again, eng2)) != nullptr);
  drain(s2);
  CHECK(again.ids == outs[1].ids);
  CHECK_EQ(again.fin.slot, 1);
  Spec other_seed = specs[1];
  other_seed.s = seeded(8);
  CHECK(alone(other_seed).ids != outs[1].ids);
  std::printf("batch independence and seeds: 4 rows in one step, each equal to its run alone\n");
}

// EOS, max_tokens and a stop string each end only their own row; every
// finished slot's final state is snapshotted before the slot is reused.
void test_per_row_stops() {
  MockBatchEngine eng(3);
  configure(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, opts(512), &cache);
  const std::vector<Spec> specs = {
      {P(11, 7), 50, {}},           // EOS as its 3rd id: 2 ids, Stop
      {P(12, 5), 5, {}},            // max_tokens: 5 ids, Length
      {P(13, 9), 50, {}, 4},        // a stop string at its 4th id: Stop
      {P(14, 6), 20, {}},           // waits for a slot
      {P(15, 4), 12, seeded(5)},    // waits for a slot
  };
  std::vector<Out> outs(specs.size());
  std::vector<std::string> last_event_at_done(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    SchedRequest r = make(specs[i], outs[i], eng);
    auto inner = r.on_done;
    r.on_done = [&, i, inner](const Finish& f) {
      last_event_at_done[i] = eng.events.back();
      inner(f);
    };
    CHECK(s.submit(std::move(r)) != nullptr);
  }
  drain(s);
  for (size_t i = 0; i < specs.size(); ++i) same_as_alone("per-row stops", specs[i], outs[i]);
  CHECK_EQ(outs[0].fin.reason, Finish::Stop);
  CHECK_EQ(outs[0].ids.size(), size_t(2));
  CHECK_EQ(outs[1].fin.reason, Finish::Length);
  CHECK_EQ(outs[1].ids.size(), size_t(5));
  CHECK_EQ(outs[2].fin.reason, Finish::Stop);
  CHECK_EQ(outs[2].ids.size(), size_t(4));
  CHECK_EQ(outs[3].fin.reason, Finish::Length);
  CHECK_EQ(outs[3].ids.size(), size_t(20));
  // The snapshot is the last engine call before on_done: at the slot's final pos, which is
  // the prompt plus every id a step consumed (the EOS that ended A included).
  const uint32_t consumed[] = {3, 5, 4, 20, 12};
  for (size_t i = 0; i < specs.size(); ++i) {
    const std::string want = MockBatchEngine::ev("save_state", uint32_t(outs[i].fin.slot),
                                                 uint32_t(specs[i].prompt.size()) + consumed[i]);
    if (last_event_at_done[i] != want) {
      std::fprintf(stderr, "request %zu: last event at done '%s', want '%s'\n", i,
                   last_event_at_done[i].c_str(), want.c_str());
      std::exit(1);
    }
  }
  // The two late requests took slots the first three freed.
  CHECK(outs[3].fin.slot >= 0 && outs[3].fin.slot < 3);
  CHECK(outs[4].fin.slot >= 0 && outs[4].fin.slot < 3);
  std::printf("per-row stops: EOS / max_tokens / stop string end one row each; "
              "final state snapshotted before reuse\n");
}

// Two rows ending in one step, the later one inside its run, on an engine that commits a step's runs together: every
// row's truncate_to comes before any request's end snapshot.
void test_ends_after_every_truncate() {
  uint32_t shared = 0;   // the steps where both rows ended
  for (uint32_t a = 16; a <= 23; ++a)
    for (uint32_t b = 16; b <= 23; ++b) {
      MockBatchEngine eng(2);
      configure(eng);
      eng.spec = 3;
      eng.commit_together = true;
      MallocAlloc alloc;
      server::PrefixSlots cache(eng, 1 << 20, alloc);
      Scheduler s(eng, opts(512), &cache);
      const std::vector<Spec> specs = {{P(31, 6), a, {}}, {P(32, 6), b, {}}};
      std::vector<Out> outs(specs.size());
      for (size_t i = 0; i < specs.size(); ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
      drain(s);
      for (size_t i = 0; i < eng.events.size(); ++i) {   // a step of both rows, then both end snapshots
        if (eng.events[i].rfind("spec 0:", 0) != 0 || eng.events[i].find(" 1:") == std::string::npos) continue;
        bool ended[2] = {false, false};
        for (size_t x = i + 1; x < eng.events.size() && eng.events[x].rfind("spec", 0) != 0; ++x)
          for (uint32_t r = 0; r < 2; ++r) ended[r] = ended[r] || eng.events[x].rfind("save_state " + std::to_string(r), 0) == 0;
        shared += ended[0] && ended[1];
      }
      for (size_t i = 0; i < specs.size(); ++i) {
        CHECK(outs[i].fin.reason != Finish::Error);
        same_as_alone("ends after every truncate", specs[i], outs[i]);
      }
    }
  CHECK(shared > 0);
  std::printf("rows ending in one step (%u): every truncate_to before the first end snapshot\n", shared);
}

// a disconnect frees the slot at the next tick; the others keep going.
void test_disconnect() {
  MockBatchEngine eng(2);
  configure(eng);
  Scheduler s(eng, opts());
  Out a, b, c, d;
  auto ja = s.submit(make({P(21, 5), 500, {}}, a, eng));
  auto jb = s.submit(make({P(22, 5), 40, {}}, b, eng));
  auto jc = s.submit(make({P(23, 5), 30, {}}, c, eng));
  CHECK(ja && jb && jc);
  while (a.ids.size() < 5) s.tick();
  CHECK_EQ(s.active(), size_t(2));
  CHECK_EQ(s.waiting(), size_t(1));
  s.cancel(ja);
  const size_t b_before = b.ids.size();
  s.tick();
  CHECK_EQ(a.done_calls, 1);
  CHECK_EQ(a.fin.reason, Finish::Cancelled);
  CHECK_EQ(a.fin.completion_tokens, 5U);
  CHECK(ja->finished());
  CHECK_EQ(b.ids.size(), b_before + 1);   // B's row did not stall
  CHECK_EQ(s.waiting(), size_t(0));       // C took A's slot at the same tick
  CHECK_EQ(c.ids.size(), size_t(1));
  // A waiting request cancelled before its grant never touches the engine.
  auto jd = s.submit(make({P(24, 5), 30, {}}, d, eng));
  s.cancel(jd);
  s.tick();
  CHECK_EQ(d.done_calls, 1);
  CHECK_EQ(d.fin.reason, Finish::Cancelled);
  CHECK_EQ(d.fin.slot, -1);
  drain(s);
  same_as_alone("disconnect, the neighbour", {P(22, 5), 40, {}}, b);
  same_as_alone("disconnect, the late request", {P(23, 5), 30, {}}, c);
  CHECK_EQ(a.ids.size(), size_t(5));

  // The same on the scheduler's own thread, the cancel from another thread.
  MockBatchEngine teng(2, 1 << 16);
  teng.step_us = 200;
  Scheduler ts(teng, opts());
  ts.start();
  std::atomic<size_t> e_ids{0};
  std::atomic<bool> e_done{false}, f_done{false};
  Finish e_fin, f_fin;
  SchedRequest e;
  e.prompt = P(25, 8);
  e.max_tokens = 60000;
  e.on_token = [&](uint32_t) { ++e_ids; return true; };
  e.on_done = [&](const Finish& f) { e_fin = f; e_done = true; };
  SchedRequest f;
  f.prompt = P(26, 8);
  f.max_tokens = 300;
  f.on_token = [](uint32_t) { return true; };
  f.on_done = [&](const Finish& fin) { f_fin = fin; f_done = true; };
  auto je = ts.submit(std::move(e));
  CHECK(ts.submit(std::move(f)) != nullptr);
  while (e_ids < 3) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  ts.cancel(je);
  while (!e_done || !f_done) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  ts.stop();
  CHECK_EQ(e_fin.reason, Finish::Cancelled);
  CHECK(e_fin.completion_tokens < 60000U);
  CHECK_EQ(f_fin.reason, Finish::Length);
  CHECK_EQ(f_fin.completion_tokens, 300U);
  std::printf("disconnect: slot freed at the next tick, neighbour emitted that tick; "
              "threaded cancel ends after %u ids\n", e_fin.completion_tokens);
}

// cancel_all (the server stopping): every request - decoding, prefilling a long prompt in chunks, or queued - ends
// Cancelled at the next tick, the prefilling one after the chunk it was given.
void test_cancel_all() {
  MockBatchEngine eng(2);
  configure(eng);
  Scheduler s(eng, opts(/*chunk=*/8));
  Out a, b, c;
  auto ja = s.submit(make({P(31, 5), 500, {}}, a, eng));
  CHECK(ja);
  while (a.ids.size() < 3) s.tick();
  auto jb = s.submit(make({P(32, 600), 30, {}}, b, eng));   // a chunk of 8 ids a tick beside A's row
  auto jc = s.submit(make({P(33, 5), 30, {}}, c, eng));     // no free slot: queued
  CHECK(jb && jc);
  for (int i = 0; i < 3; ++i) s.tick();
  CHECK(b.ids.empty());
  CHECK_EQ(s.waiting(), size_t(1));
  const size_t a_ids = a.ids.size();
  s.cancel_all();
  s.tick();
  for (const Out* o : {&a, &b, &c}) {
    CHECK_EQ(o->done_calls, 1);
    CHECK_EQ(o->fin.reason, Finish::Cancelled);
  }
  CHECK_EQ(a.ids.size(), a_ids);   // no step after the cancel
  CHECK(b.ids.empty());
  CHECK(s.waiting() == 0 && s.active() == 0);
  std::printf("cancel_all: a decoding, a prefilling and a queued request all end Cancelled at the next tick\n");
}

// the bounded queue, and the prefix plan taken at the slot grant.
void test_queue_and_plan_at_grant() {
  {
    MockBatchEngine eng(2);
    SchedulerOptions o = opts();
    o.queue_depth = 1;
    Scheduler s(eng, o);
    Out x[5];
    CHECK(s.submit(make({P(31, 4), 8, {}}, x[0], eng)) != nullptr);
    CHECK(s.submit(make({P(32, 4), 8, {}}, x[1], eng)) != nullptr);
    CHECK(s.submit(make({P(33, 4), 8, {}}, x[2], eng)) != nullptr);
    CHECK(s.submit(make({P(34, 4), 8, {}}, x[3], eng)) == nullptr);   // 2 slots + 1 queued
    s.tick();
    CHECK_EQ(s.active(), size_t(2));
    CHECK_EQ(s.waiting(), size_t(1));
    CHECK(s.submit(make({P(35, 4), 8, {}}, x[4], eng)) == nullptr);
    drain(s);
    CHECK_EQ(x[2].fin.reason, Finish::Length);
    CHECK_EQ(x[3].done_calls, 0);   // refused requests are never called back
  }
  {
    // One slot: B's prompt continues A's conversation (A's prompt and output, then a new
    // turn). B arrives while A decodes; at its arrival the slot holds only part of what
    // B needs. Its plan is taken when A's slot is granted to it: Continue on A's whole
    // session.
    const Spec a{P(36, 9), 6, {}};
    const Out a_alone = alone(a);
    Spec b{a.prompt, 10, {}};
    b.prompt.insert(b.prompt.end(), a_alone.ids.begin(), a_alone.ids.end());
    for (uint32_t i = 0; i < 5; ++i) b.prompt.push_back(7000 + i);
    MockBatchEngine eng(1);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 1 << 20, alloc);
    Scheduler s(eng, opts(), &cache);
    Out oa, ob;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    s.tick();
    s.tick();
    CHECK(s.submit(make(b, ob, eng)) != nullptr);
    drain(s);
    same_as_alone("plan at grant, A", a, oa);
    same_as_alone("plan at grant, B", b, ob);
    CHECK_EQ(ob.fin.cached_tokens, uint32_t(a.prompt.size() + a_alone.ids.size()));
    CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Continue);
    // C, a new conversation, takes the slot; then D continues A's again: a host restore.
    Spec c{P(37, 7), 4, {}};
    Spec d = b;
    d.prompt.push_back(7100);
    Out oc, od;
    CHECK(s.submit(make(c, oc, eng)) != nullptr);
    CHECK(s.submit(make(d, od, eng)) != nullptr);
    drain(s);
    same_as_alone("plan at grant, C", c, oc);
    same_as_alone("plan at grant, D (restored)", d, od);
    CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Restore);
    CHECK(od.fin.cached_tokens > 0);
    std::printf("queue full refused at slots + depth; plan at grant: B cached %u (Continue), "
                "D cached %u (Restore)\n", ob.fin.cached_tokens, od.fin.cached_tokens);
  }
}

// recompute_answers: B continues A's conversation (A's prompt and output, then a new turn) on A's slot. The slot's
// session ends in A's answer, which decode wrote, so it is not continued: B restores A's prompt-end snapshot and the
// prompt pass computes A's answer again.
void test_recompute_answers() {
  const Spec a{P(38, 9), 6, {}};
  const Out a_alone = alone(a);
  Spec b{a.prompt, 10, {}};
  b.prompt.insert(b.prompt.end(), a_alone.ids.begin(), a_alone.ids.end());
  for (uint32_t i = 0; i < 5; ++i) b.prompt.push_back(7200 + i);
  MockBatchEngine eng(1);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc, nullptr, /*recompute_answers=*/true);
  Scheduler s(eng, opts(), &cache);
  Out oa, ob;
  CHECK(s.submit(make(a, oa, eng)) != nullptr);
  drain(s);
  CHECK(s.submit(make(b, ob, eng)) != nullptr);
  drain(s);
  same_as_alone("recompute answers, A", a, oa);
  same_as_alone("recompute answers, B", b, ob);
  CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Restore);
  CHECK_EQ(ob.fin.cached_tokens, uint32_t(a.prompt.size()));
  std::printf("recompute answers: B over A's answer restores A's prompt end (%u cached, not %zu)\n",
              ob.fin.cached_tokens, a.prompt.size() + a_alone.ids.size());
}

// batched admission holds a burst, then prefills it in one call. The same with the slots' lengths
// as one page pool (`pool`).
void test_batched_admission(bool pool = false) {
  double now = 0;
  MockBatchEngine eng(4);
  if (pool) eng.pool = 4 * eng.maxlen / eng.blk;
  SchedulerOptions o = opts(512, Admission::Batched);
  o.burst_hold_s = 0.005;
  o.clock = [&now] { return now; };
  Scheduler s(eng, o);
  Out x[7];
  CHECK(s.submit(make({P(51, 6), 5, {}}, x[0], eng)) != nullptr);
  CHECK(!s.tick());   // held
  CHECK_NEAR(s.hold_remaining(), 0.005, 1e-12);
  now = 0.002;
  CHECK(s.submit(make({P(52, 9), 5, {}}, x[1], eng)) != nullptr);
  now = 0.003;
  CHECK(s.submit(make({P(53, 3), 5, {}}, x[2], eng)) != nullptr);
  CHECK(!s.tick());
  CHECK(eng.events.empty());
  now = 0.0051;
  CHECK(s.tick());
  // The grants reset slots 0..2, then one prefill call for the burst and one step.
  CHECK_EQ(eng.events.size(), size_t(5));
  CHECK_EQ(eng.events[3], std::string("prefill 0:6 1:9 2:3"));
  CHECK_EQ(eng.events[4], std::string("step 0 1 2"));
  drain(s);
  // A burst that fills the free slots is admitted at once.
  const size_t before = eng.events.size();
  for (int i = 3; i < 7; ++i) CHECK(s.submit(make({P(54 + i, 4), 3, {}}, x[i], eng)) != nullptr);
  CHECK(s.tick());
  // A pool grants the slot holding the fewest pages first, and a grant that gives up an idle session evicts it (one
  // more reset): the same four chunks in one call, in another slot order.
  if (pool) {
    const auto it = std::find_if(eng.events.begin() + before, eng.events.end(),
                                 [](const std::string& e) { return e.rfind("prefill ", 0) == 0; });
    CHECK(it != eng.events.end() && std::count(it->begin(), it->end(), ':') == 4);
  } else {
    CHECK_EQ(eng.events[before + 4], std::string("prefill 0:4 1:4 2:4 3:4"));
  }
  drain(s);
  for (int i = 0; i < 7; ++i) CHECK_EQ(x[i].fin.reason, Finish::Length);
  same_as_alone("batched admission", {P(52, 9), 5, {}}, x[1]);
  std::printf("batched admission%s: a 3-request burst held 5 ms then one prefill call\n", pool ? " (a page pool)" : "");
}

// Fairness: a running request's worst inter-token gap (mock ticks: a
// decode step costs 1, prefill 32 ids per tick) while a 32k prompt prefills.
double worst_gap(Admission a, uint32_t chunk, uint32_t* ttft_ticks, bool pool = false) {
  MockBatchEngine eng(4, 40000);
  if (pool) eng.pool = 4 * eng.maxlen / eng.blk;   // the four slots' positions as one pool
  SchedulerOptions o = opts(chunk, a);
  o.burst_hold_s = 0;
  Scheduler s(eng, o);
  const Spec r{P(61, 16), 3000, {}};
  const Spec l{P(62, 32768), 4, {}};
  Out orr, ol;
  CHECK(s.submit(make(r, orr, eng)) != nullptr);
  while (orr.ids.size() < 5) s.tick();
  const double t_arrive = eng.clock;
  CHECK(s.submit(make(l, ol, eng)) != nullptr);
  while (ol.done_calls == 0) s.tick();
  double gap = 0;
  for (size_t i = 1; i < orr.t.size(); ++i) gap = std::max(gap, orr.t[i] - orr.t[i - 1]);
  *ttft_ticks = static_cast<uint32_t>(ol.t.at(0) - t_arrive);
  same_as_alone("fairness, the long prompt", l, ol, 40000);
  return gap;
}

void test_fairness() {
  uint32_t ttft[3];
  const double g512 = worst_gap(Admission::Interleave, 512, &ttft[0]);
  const double g2048 = worst_gap(Admission::Interleave, 2048, &ttft[1]);
  const double gb = worst_gap(Admission::Batched, 512, &ttft[2]);
  std::printf("fairness (32768-id prompt while a request decodes; mock ticks, step = 1, "
              "prefill 32 ids/tick):\n"
              "  interleave chunk 512:  worst gap %.0f, long prompt's first id after %u\n"
              "  interleave chunk 2048: worst gap %.0f, first id after %u\n"
              "  batched admission:     worst gap %.0f, first id after %u\n",
              g512, ttft[0], g2048, ttft[1], gb, ttft[2]);
  CHECK(g512 <= 512.0 / 32 + 1 + 1e-9);
  CHECK(g2048 <= 2048.0 / 32 + 1 + 1e-9);
  CHECK(gb >= 32768.0 / 32);
  // a page pool changes nothing here.
  uint32_t t;
  CHECK_EQ(worst_gap(Admission::Interleave, 512, &t, true), g512);
  CHECK_EQ(t, ttft[0]);
  CHECK_EQ(worst_gap(Admission::Batched, 512, &t, true), gb);
  CHECK_EQ(t, ttft[2]);
}

// EOS rules as server.cc's: min_tokens and ignore_eos keep the EOS as an id; max_tokens 0.
void test_eos_rules_and_errors() {
  MockBatchEngine eng(2);
  configure(eng);
  Scheduler s(eng, opts());
  Out a, b, c, d, e;
  Spec sa{P(41, 4), 6, {}};
  sa.min_tokens = 3;     // the EOS at id 2 is below min_tokens: kept, generation goes on
  Spec sb{P(42, 4), 5, {}};
  sb.ignore_eos = true;
  CHECK(s.submit(make(sa, a, eng)) != nullptr);
  CHECK(s.submit(make(sb, b, eng)) != nullptr);
  CHECK(s.submit(make({P(43, 4), 0, {}}, c, eng)) != nullptr);
  drain(s);
  CHECK_EQ(a.ids.size(), size_t(6));
  CHECK_EQ(a.ids[1], 248046U);
  CHECK_EQ(b.ids.size(), size_t(5));
  CHECK_EQ(b.ids[1], 248046U);
  CHECK_EQ(c.ids.size(), size_t(0));
  CHECK_EQ(c.fin.reason, Finish::Length);
  same_as_alone("min_tokens", sa, a);
  same_as_alone("ignore_eos", sb, b);
  // A prefill that throws fails that request only.
  eng.bad_id = 9999;
  std::vector<uint32_t> bad = P(44, 6);
  bad[3] = 9999;
  CHECK(s.submit(make({bad, 5, {}}, d, eng)) != nullptr);
  CHECK(s.submit(make({P(45, 6), 9, {}}, e, eng)) != nullptr);
  drain(s);
  CHECK_EQ(d.fin.reason, Finish::Error);
  CHECK(d.fin.error.find("vocabulary") != std::string::npos);
  CHECK_EQ(e.fin.reason, Finish::Length);
  same_as_alone("after an error", {P(45, 6), 9, {}}, e);
  // Validation at submit.
  bool threw = false;
  try {
    s.submit(make({{}, 5, {}}, d, eng));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  threw = false;
  try {
    s.submit(make({P(46, 1024), 5, {}}, d, eng));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  // max_tokens is clamped to the slot's room.
  Out f;
  CHECK(s.submit(make({P(47, 1020), 100, {}}, f, eng)) != nullptr);
  drain(s);
  CHECK_EQ(f.ids.size(), size_t(4));
  std::printf("EOS rules, max_tokens 0 and clamping, a failing prefill: as server.cc\n");
}


// ---- the scheduler catches up with the server ---------------------------

// Per-slot lengths: a request goes to a free slot it fits, its max_tokens clamped to that
// slot's room; a prompt no slot fits is refused at submit.
void test_slot_lengths() {
  MockBatchEngine eng(2);
  eng.lens = {64, 1024};
  configure(eng);
  Scheduler s(eng, opts());
  Out a, b, c;
  CHECK(s.submit(make({P(71, 100), 8, {}}, a, eng)) != nullptr);   // fits slot 1 only
  CHECK(s.submit(make({P(72, 60), 100, {}}, b, eng)) != nullptr);  // slot 0: 4 ids of room
  drain(s);
  CHECK_EQ(a.fin.slot, 1);
  CHECK_EQ(a.ids.size(), size_t(8));
  CHECK_EQ(b.fin.slot, 0);
  CHECK_EQ(b.ids.size(), size_t(4));
  CHECK_EQ(b.fin.reason, Finish::Length);
  // Two long prompts and one long slot: the second waits for slot 1 (never slot 0).
  Out d, e;
  CHECK(s.submit(make({P(73, 200), 6, {}}, d, eng)) != nullptr);
  CHECK(s.submit(make({P(74, 300), 6, {}}, e, eng)) != nullptr);
  drain(s);
  CHECK_EQ(d.fin.slot, 1);
  CHECK_EQ(e.fin.slot, 1);
  same_as_alone("slot lengths, the waiting one", {P(74, 300), 6, {}}, e);
  bool threw = false;
  try {
    s.submit(make({P(75, 1024), 5, {}}, c, eng));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  std::printf("slot lengths: a 100-id prompt skips the 64-position slot; max_tokens clamped to the slot's room\n");
}

// --prefix-split-last: the prompt is prefilled to len - 1, the prompt-end
// snapshot taken there, the last id replayed; a later request whose prompt diverges at the
// last id restores at len - 1 on another slot.
void test_split_last() {
  MockBatchEngine eng(2);
  configure(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 1 << 20, alloc);
  Scheduler s(eng, opts(), &cache);
  const std::vector<uint32_t> prompt = P(81, 11);
  Out a;
  SchedRequest ra = make({prompt, 6, {}}, a, eng);
  ra.split_last = true;
  CHECK(s.submit(std::move(ra)) != nullptr);
  drain(s);
  same_as_alone("split-last", {prompt, 6, {}}, a);
  bool prefill10 = false, replay = false, snap10 = false;
  for (const auto& e : eng.events) {
    prefill10 = prefill10 || e == "prefill 0:10";
    replay = replay || (prefill10 && e == "replay 0:1");
    snap10 = snap10 || (prefill10 && !replay && e == MockBatchEngine::ev("save_state", 0, 10));
  }
  CHECK(prefill10 && replay && snap10);
  // B: the same conversation re-rendered (the last prompt id differs), on slot 1 while slot
  // 0 is busy: a host restore at len - 1.
  Out x, b;
  CHECK(s.submit(make({prompt, 400, {}}, x, eng)) != nullptr);   // slot 0 (its match)
  s.tick();
  std::vector<uint32_t> pb(prompt.begin(), prompt.end() - 1);
  pb.push_back(9999);
  pb.push_back(9998);
  SchedRequest rb = make({pb, 5, {}}, b, eng);
  rb.split_last = true;
  CHECK(s.submit(std::move(rb)) != nullptr);
  drain(s);
  CHECK_EQ(x.fin.slot, 0);
  CHECK_EQ(b.fin.slot, 1);
  CHECK_EQ(b.fin.cached_tokens, uint32_t(prompt.size() - 1));
  CHECK_EQ(cache.last_kind(1), server::PrefixCache::Plan::Restore);
  same_as_alone("split-last, restored at len - 1", {pb, 5, {}}, b);
  // Without a cache split_last is ignored (PrefixSession's rule): one prefill of the whole prompt.
  MockBatchEngine e2(1);
  Scheduler s2(e2, opts());
  Out c;
  SchedRequest rc = make({prompt, 3, {}}, c, e2);
  rc.split_last = true;
  CHECK(s2.submit(std::move(rc)) != nullptr);
  drain(s2);
  for (const auto& e : e2.events) CHECK(e != "replay 0:1");
  std::printf("split-last: prefill to len - 1, snapshot there, the last id replayed; B restored at %u\n",
              b.fin.cached_tokens);
}

// The disk tier under the scheduler: a request's entries are written through, and a new PrefixSlots over the same
// directory (a restart) restores the conversation's next turn from them, the ids the same as a cold run's.
void test_disk_restart() {
  const char* tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/scheduler_disk.XXXXXX";
  CHECK(::mkdtemp(dir.data()) != nullptr);
  server::DiskConfig disk;
  disk.dir = dir;
  disk.cap_bytes = size_t(1) << 30;
  disk.model = "mock";
  const Spec a{P(36, 9), 6, {}};
  const Out a_alone = alone(a);
  Spec d{a.prompt, 10, {}};
  d.prompt.insert(d.prompt.end(), a_alone.ids.begin(), a_alone.ids.end());
  for (uint32_t i = 0; i < 5; ++i) d.prompt.push_back(7000 + i);
  MallocAlloc alloc;
  {
    MockBatchEngine eng(1);
    server::PrefixSlots cache(eng, 1 << 20, alloc, &disk);
    Scheduler s(eng, opts(), &cache);
    Out oa;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    drain(s);
    same_as_alone("disk, first run", a, oa);
  }   // the writer finishes before the cache's memory goes back
  {
    MockBatchEngine eng(1);
    server::PrefixSlots cache(eng, 1 << 20, alloc, &disk);
    CHECK(cache.cache().disk_entries() > 0);
    CHECK_EQ(cache.cache().entries(), size_t(0));
    Scheduler s(eng, opts(), &cache);
    Out od;
    CHECK(s.submit(make(d, od, eng)) != nullptr);
    drain(s);
    same_as_alone("disk, restored after a restart", d, od);
    CHECK_EQ(cache.last_kind(0), server::PrefixCache::Plan::Restore);
    CHECK(od.fin.cached_tokens > 0);
    std::printf("disk tier: the next turn restored from disk after a restart, cached %u of %zu\n", od.fin.cached_tokens,
                d.prompt.size());
    s.stop();
  }   // the writer finishes before the directory goes
  std::filesystem::remove_all(dir);
}

SchedulerOptions lookup_opts(uint32_t history = 0) {
  SchedulerOptions o = opts();
  o.lookup = true;
  o.lookup_history = history;
  o.lookup_adaptive.max_k = 3;
  o.lookup_adaptive.cost = server::MtpCost::int8_head().with_free_drafts();
  return o;
}

// A prompt that repeats a phrase: prompt lookup finds matches.
std::vector<uint32_t> repetitive(uint32_t key, uint32_t n) {
  std::vector<uint32_t> p{key};
  for (uint32_t i = 1; i < n; ++i) p.push_back(1000 + (i * 7 + key) % 24);
  return p;
}

// Prompt lookup per request: the ids equal the plain run's; each slot's
// drafts come from its own request's ids only; a request's K sequence and acceptance are the
// same alone and in company.
void test_lookup_per_request() {
  const std::vector<Spec> specs = {{repetitive(91, 60), 40, {}}, {repetitive(92, 45), 40, seeded(5)}};
  // Alone, with lookup, on a one-slot engine; and the plain reference.
  std::vector<Out> alone_lk(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) {
    MockBatchEngine e(1);
    e.lookup = 3;
    e.echo = 24;
    Scheduler s(e, lookup_opts());
    CHECK(s.submit(make(specs[i], alone_lk[i], e)) != nullptr);
    drain(s);
    if (specs[i].s.greedy) CHECK(alone_lk[i].fin.spec_accepted > 0);
  }
  MockBatchEngine eng(2);
  eng.lookup = 3;
  eng.echo = 24;
  Scheduler s(eng, lookup_opts());
  std::vector<Out> outs(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
  drain(s);
  for (size_t i = 0; i < specs.size(); ++i) {
    // The plain reference: the same echo engine, no lookup.
    MockBatchEngine pe(1);
    pe.echo = 24;
    Scheduler ps(pe, opts());
    Out plain;
    CHECK(ps.submit(make(specs[i], plain, pe)) != nullptr);
    drain(ps);
    CHECK(outs[i].ids == plain.ids && alone_lk[i].ids == plain.ids);
    CHECK_EQ(outs[i].fin.spec_iters, alone_lk[i].fin.spec_iters);
    CHECK_EQ(outs[i].fin.spec_drafted, alone_lk[i].fin.spec_drafted);
    CHECK_EQ(outs[i].fin.spec_accepted, alone_lk[i].fin.spec_accepted);
    // Every draft is an id of this request's own prompt or output.
    const uint32_t slot = uint32_t(outs[i].fin.slot);
    std::set<uint32_t> own(specs[i].prompt.begin(), specs[i].prompt.end());
    own.insert(outs[i].ids.begin(), outs[i].ids.end());
    for (const auto& d : eng.proposals_of[slot])
      for (uint32_t id : d) CHECK(own.count(id) != 0);
  }
  // The key ids 91 / 92 are each in one prompt only: never drafted for the other.
  for (const auto& d : eng.proposals_of[uint32_t(outs[1].fin.slot)])
    for (uint32_t id : d) CHECK(id != 91);
  // lookup_history 1: the slot's earlier request's output seeds the next one's matcher; ids unchanged.
  MockBatchEngine eh(1);
  eh.lookup = 3;
  Scheduler sh(eh, lookup_opts(1));
  Out h1, h2;
  CHECK(sh.submit(make(specs[0], h1, eh)) != nullptr);
  drain(sh);
  CHECK(sh.submit(make({P(93, 9), 30, {}}, h2, eh)) != nullptr);
  drain(sh);
  same_as_alone("lookup history", {P(93, 9), 30, {}}, h2);
  // A lookup scheduler needs a verifying engine without its own proposer.
  MockBatchEngine plain(1);
  bool threw = false;
  try {
    Scheduler bad(plain, lookup_opts());
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  std::printf("lookup per request: ids as plain decode, drafts from the request's own ids, K and acceptance as "
              "alone (%u / %u drafts kept)\n", outs[0].fin.spec_accepted, outs[0].fin.spec_drafted);
}

// a failure on one card (SlotsFailed) ends that slot's request only.
void test_slot_failure() {
  {
    MockBatchEngine eng(2);
    configure(eng);
    eng.fail_at[1] = 3;   // slot 1's third step fails
    Scheduler s(eng, opts());
    Out a, b;
    CHECK(s.submit(make({P(101, 6), 20, {}}, a, eng)) != nullptr);
    CHECK(s.submit(make({P(102, 6), 20, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(b.fin.slot, 1);
    CHECK_EQ(b.fin.reason, Finish::Error);
    CHECK(b.fin.error.find("slot 1") != std::string::npos);
    CHECK_EQ(b.ids.size(), size_t(2));
    CHECK_EQ(a.fin.reason, Finish::Length);
    same_as_alone("a neighbour's card failed", {P(101, 6), 20, {}}, a);
  }
  {
    MockBatchEngine eng(2);
    configure(eng);
    eng.fail_prefill = true;
    eng.fail_at[0] = 1;   // slot 0's first prefill fails, in a batched admission call
    Scheduler s(eng, opts(512, Admission::Batched));
    Out a, b;
    CHECK(s.submit(make({P(103, 6), 9, {}}, a, eng)) != nullptr);
    CHECK(s.submit(make({P(104, 6), 9, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(a.fin.reason, Finish::Error);
    CHECK_EQ(b.fin.reason, Finish::Length);
    same_as_alone("a neighbour's prefill failed", {P(104, 6), 9, {}}, b);
  }
  std::printf("slot failure: a step or prefill failing on one card ends that request only\n");
}

// The engine's prefill cut and the overlapped prefill: a replica engine's chunks end where
// its card's one call would cut, and each prefill call runs beside the other card's step.
void test_prefill_cut_and_overlap() {
  // Review: a card's prefill must not slow the other card's decode. Each chunk keeps its card busy for
  // 5 polls (6 ticks); A, decoding, still gets one id EVERY tick while B's 30 ids prefill in 8 / 8 / 8 / 6.
  MockBatchEngine eng(2, 4096);
  configure(eng);
  eng.cut = 8;
  eng.overlap = true;
  eng.prefill_polls = 5;
  Scheduler s(eng, opts());
  Out a, b;
  CHECK(s.submit(make({P(111, 13), 400, {}}, a, eng)) != nullptr);   // 8 + 5, nothing else decoding
  while (a.ids.size() < 3) s.tick();
  CHECK(s.submit(make({P(112, 30), 4, {}}, b, eng)) != nullptr);
  size_t ticks = 0, b_prefill_ticks = 0;
  while (b.done_calls == 0) {
    const size_t before = a.ids.size();
    const bool b_prefilling = b.ids.empty();
    s.tick();
    ++ticks;
    if (b_prefilling) ++b_prefill_ticks;
    CHECK_EQ(a.ids.size(), before + 1);   // the idle rate: one id a tick
  }
  CHECK(b_prefill_ticks >= 4 * 6);   // B's four chunks really took their polls
  std::vector<std::string> pf;
  for (const auto& e : eng.events)
    if (e.rfind("prefill", 0) == 0) pf.push_back(e);
  const std::vector<std::string> want = {"prefill 0:8", "prefill 0:5", "prefill 1:8", "prefill 1:8", "prefill 1:8",
                                         "prefill 1:6"};
  CHECK(pf == want);
  s.cancel(nullptr);
  while (s.active() != 0) {
    const size_t before = a.ids.size();
    s.tick();
    CHECK(a.ids.size() == before + 1 || a.done_calls == 1);
  }
  same_as_alone("cut and overlap, A", {P(111, 13), 400, {}}, a, 4096);
  same_as_alone("cut and overlap, B", {P(112, 30), 4, {}}, b, 4096);
  std::printf("overlap: A got one id every one of %zu ticks while B's 8/8/8/6 chunks prefilled (%zu ticks)\n", ticks,
              b_prefill_ticks);
}

// Review: two prompts arriving together prefill at the same time, one on each card.
void test_parallel_prefill() {
  MockBatchEngine eng(2, 4096);
  configure(eng);
  eng.cut = 8;
  eng.overlap = true;
  eng.prefill_polls = 3;
  Scheduler s(eng, opts());
  Out a, b;
  CHECK(s.submit(make({P(113, 20), 6, {}}, a, eng)) != nullptr);
  CHECK(s.submit(make({P(114, 20), 6, {}}, b, eng)) != nullptr);
  s.tick();
  // The first tick started both slots' first chunks in one prefill_begin; nothing joined yet.
  std::vector<std::string> first;
  for (const auto& e : eng.events)
    if (e == "begin" || e.rfind("prefill", 0) == 0 || e.rfind("end", 0) == 0) first.push_back(e);
  CHECK(first == std::vector<std::string>({"begin", "prefill 0:8", "prefill 1:8"}));
  drain(s);
  // Every later begin also carried both slots' chunks (8 / 8 / 4 each), side by side.
  size_t both = 0;
  for (size_t i = 0; i + 2 < eng.events.size(); ++i)
    if (eng.events[i] == "begin" && eng.events[i + 1].rfind("prefill 0:", 0) == 0 &&
        eng.events[i + 2].rfind("prefill 1:", 0) == 0)
      ++both;
  CHECK_EQ(both, size_t(3));
  same_as_alone("parallel prefill, A", {P(113, 20), 6, {}}, a, 4096);
  same_as_alone("parallel prefill, B", {P(114, 20), 6, {}}, b, 4096);
  std::printf("parallel prefill: two prompts prefilled side by side, 3 chunks each\n");
}

// Review: a callback that throws ends its own request with Error and nothing else - mid-step beside the
// other slot's prefill in flight, and beside another row of the same step; on_done throwing changes nothing either.
void test_callback_throws() {
  {
    MockBatchEngine eng(2, 4096);
    configure(eng);
    eng.cut = 8;
    eng.overlap = true;
    eng.prefill_polls = 4;
    Scheduler s(eng, opts());
    Out a, b;
    SchedRequest ra = make({P(121, 9), 50, {}}, a, eng);
    auto inner = ra.on_token;
    ra.on_token = [inner, &a](uint32_t id) -> bool {
      if (a.ids.size() == 2) throw std::runtime_error("the streamer broke");
      return inner(id);
    };
    CHECK(s.submit(std::move(ra)) != nullptr);
    while (a.ids.size() < 1) s.tick();
    CHECK(s.submit(make({P(122, 40), 7, {}}, b, eng)) != nullptr);   // prefilling on slot 1 when A throws
    drain(s);
    CHECK_EQ(a.fin.reason, Finish::Error);
    CHECK(a.fin.error.find("streamer broke") != std::string::npos);
    CHECK_EQ(a.done_calls, 1);
    CHECK_EQ(b.fin.reason, Finish::Length);
    same_as_alone("a neighbour's callback threw", {P(122, 40), 7, {}}, b, 4096);
    // The engine recovered: both slots serve again, nothing left in flight.
    Out c, d;
    CHECK(s.submit(make({P(123, 17), 5, {}}, c, eng)) != nullptr);
    CHECK(s.submit(make({P(124, 23), 5, {}}, d, eng)) != nullptr);
    drain(s);
    same_as_alone("after the throw, C", {P(123, 17), 5, {}}, c, 4096);
    same_as_alone("after the throw, D", {P(124, 23), 5, {}}, d, 4096);
  }
  {
    MockBatchEngine eng(2);
    configure(eng);
    Scheduler s(eng, opts());
    Out a, b, c;
    SchedRequest ra = make({P(125, 6), 30, {}}, a, eng);
    auto inner = ra.on_token;
    ra.on_token = [inner, &a](uint32_t id) -> bool {
      if (a.ids.size() == 3) throw std::runtime_error("the parser broke");
      return inner(id);
    };
    CHECK(s.submit(std::move(ra)) != nullptr);
    CHECK(s.submit(make({P(126, 6), 30, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(a.fin.reason, Finish::Error);
    same_as_alone("the other row of the throwing step", {P(126, 6), 30, {}}, b);
    // on_done throwing: the request is over, the scheduler goes on.
    SchedRequest rc = make({P(127, 6), 4, {}}, c, eng);
    auto done = rc.on_done;
    rc.on_done = [done](const Finish& f) {
      done(f);
      throw std::runtime_error("on_done broke");
    };
    CHECK(s.submit(std::move(rc)) != nullptr);
    Out e;
    CHECK(s.submit(make({P(128, 6), 4, {}}, e, eng)) != nullptr);
    drain(s);
    CHECK_EQ(c.done_calls, 1);
    same_as_alone("after on_done threw", {P(128, 6), 4, {}}, e);
  }
  std::printf("callback throws: its own request ends with Error; the neighbour, the next requests unaffected\n");
}

}  // namespace

// PrefixSlots keys its cache by the batched engine's KV form, as PrefixSession
// does for EngineIface, so a bf16 entry is never restored into an int8 engine.
void test_kv_form() {
  struct Int8Engine : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    uint64_t kv_form() override { return 1; }
  };
  MallocAlloc alloc;
  MockBatchEngine bf16(2);
  configure(bf16);
  CHECK_EQ(server::PrefixSlots(bf16, 1 << 20, alloc).cache().kv_form(), uint64_t(0));
  Int8Engine int8(2);
  configure(int8);
  CHECK_EQ(server::PrefixSlots(int8, 1 << 20, alloc).cache().kv_form(), uint64_t(1));
  std::printf("kv form: PrefixSlots keys by the engine's KV form OK\n");
}

// with an engine that peeks (pending_id), each request's first id goes out after the prompt's last chunk,
// before the first step - plain and speculative - and every request ends exactly as without the peek: the same ids,
// reasons and engine calls, also when the first id ends it (EOS, max_tokens 1, a stop string at once). The chunk that
// ends the prompt carries the request's sampling: a sampled request's first id is drawn there.
// `pool`: the same with the slots' lengths as one page pool.
void test_first_id_peek(bool pool = false) {
  const std::vector<Spec> specs = {
      {P(1, 10), 12, {}},
      {P(2, 6), 12, seeded(7)},
      {P(21, 5), 12, {}},      // EOS as its first id
      {P(22, 5), 12, {}, 0, 1},   // EOS first but min_tokens 1
      {P(3, 7), 1, {}},        // max_tokens 1
      {P(4, 8), 12, {}, 1},    // a stop string at its first id
      {P(5, 9), 12, seeded(9)},
  };
  for (const uint32_t spec : {0u, 2u}) {
    std::vector<Out> outs[2];
    std::vector<std::string> events[2];
    std::vector<std::string> at_first(specs.size());
    for (const bool peek : {false, true}) {
      MockBatchEngine eng(3);
      configure(eng);
      if (pool) eng.pool = 3 * eng.maxlen / eng.blk;
      eng.eos_at[21] = 1;
      eng.eos_at[22] = 1;
      eng.spec = spec;
      eng.peek = peek;
      eng.sample_first = true;
      Scheduler s(eng, opts(4));
      std::vector<Out>& out = outs[peek];
      out.resize(specs.size());
      for (size_t i = 0; i < specs.size(); ++i) {
        SchedRequest r = make(specs[i], out[i], eng);
        auto inner = r.on_token;
        r.on_token = [&, i, inner, peek](uint32_t id) {
          if (peek && out[i].ids.empty()) at_first[i] = eng.events.back();
          return inner(id);
        };
        CHECK(s.submit(std::move(r)) != nullptr);
      }
      drain(s);
      events[peek] = eng.events;
    }
    CHECK(events[0] == events[1]);
    for (size_t i = 0; i < specs.size(); ++i) {
      const Out &a = outs[0][i], &b = outs[1][i];
      CHECK(a.ids == b.ids);
      CHECK_EQ(a.fin.reason, b.fin.reason);
      CHECK_EQ(a.fin.completion_tokens, b.fin.completion_tokens);
      CHECK_EQ(b.done_calls, 1);
      CHECK(!b.token_after_done);
      if (!b.ids.empty()) CHECK(at_first[i].rfind("prefill", 0) == 0);   // sent before the first step
    }
    MockBatchEngine ref(1);
    CHECK(outs[1][2].ids.empty() && outs[1][2].fin.reason == Finish::Stop);
    CHECK(outs[1][3].ids.size() > 1 && outs[1][3].ids[0] == ref.eos);
    CHECK(outs[1][4].ids.size() == 1 && outs[1][4].fin.reason == Finish::Length);
    CHECK(outs[1][5].ids.size() == 1 && outs[1][5].fin.reason == Finish::Stop);
    CHECK_EQ(outs[1][1].ids.at(0), ref.first_draw(specs[1].s));
    CHECK_EQ(outs[1][6].ids.at(0), ref.first_draw(specs[6].s));
  }
  std::printf("first id peeked%s: sent after the prompt's last chunk, the same ids and ends as without, plain and "
              "speculative; a sampled first id drawn at the prompt's end\n", pool ? " (a page pool)" : "");
}

// the per-step draft choice without lookup inside MTP (SchedulerOptions::step_k alone) - greedy rows
// of a speculative engine run StepK, batched and alone, and every request gives the ids it gives alone.
void test_step_k_without_lookup() {
  const std::vector<Spec> specs = {{P(1, 10), 30, {}}, {P(2, 6), 20, {}}};
  MockBatchEngine eng(2);
  configure(eng);
  eng.spec = 2;
  SchedulerOptions o = opts(512);
  o.step_k = true;
  Scheduler s(eng, o);
  std::vector<Out> outs(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
  drain(s);
  for (size_t i = 0; i < specs.size(); ++i) same_as_alone("step K without lookup", specs[i], outs[i]);
  std::printf("the per-step draft choice without lookup inside MTP: each request as alone\n");
}

// ---- admission by free KV pages, idle sessions evicted to the prefix cache ------------

// The fixed slots' lengths as one pool: a request may grow past any one slot's length; a prompt past the cap is
// refused at submit as before.
void test_slot_lengths_pool() {
  MockBatchEngine eng(2);
  eng.pool = (64 + 1024) / eng.blk;
  configure(eng);
  Scheduler s(eng, opts());
  Out a, b, c, d, e;
  CHECK(s.submit(make({P(71, 100), 8, {}}, a, eng)) != nullptr);
  CHECK(s.submit(make({P(72, 60), 100, {}}, b, eng)) != nullptr);   // no 64-position slot: all 100 ids
  drain(s);
  CHECK_EQ(a.ids.size(), size_t(8));
  CHECK_EQ(b.ids.size(), size_t(100));
  same_as_alone("pool lengths, past a fixed slot's end", {P(72, 60), 100, {}}, b);
  // Two long prompts run side by side: no long slot to wait for.
  CHECK(s.submit(make({P(73, 200), 6, {}}, d, eng)) != nullptr);
  CHECK(s.submit(make({P(74, 300), 6, {}}, e, eng)) != nullptr);
  s.tick();
  CHECK_EQ(s.active(), size_t(2));
  drain(s);
  CHECK(d.fin.slot != e.fin.slot);
  same_as_alone("pool lengths, the second long prompt", {P(74, 300), 6, {}}, e);
  bool threw = false;
  try {
    s.submit(make({P(75, 1024), 5, {}}, c, eng));
  } catch (const std::invalid_argument& error) {
    threw = std::string(error.what()).find("max_model_len is 1024") != std::string::npos;
  }
  CHECK(threw);
  std::printf("pool lengths: a request grows past a fixed slot's end; two long prompts at once; past the cap: 400\n");
}

// A 100k-token request beside two short ones: slot 0 of the fixed layout (46,080 at bf16) refuses it, a pool of the
// same card's 70 pages serves all three at once.
void test_pool_long_beside_short() {
  MockBatchEngine fixed(4, 46080);
  fixed.lens = {46080, 32768, 32768, 32768};
  Scheduler sf(fixed, opts());
  Out refused;
  bool threw = false;
  try {
    sf.submit(make({P(81, 100000), 40, {}}, refused, fixed));
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);

  MockBatchEngine eng(4, 70 * 2048);
  eng.blk = 2048;
  eng.pool = 70;
  Scheduler s(eng, opts());
  const std::vector<Spec> specs = {{P(81, 100000), 40, {}}, {P(82, 3000), 40, {}}, {P(83, 3000), 40, seeded(4)}};
  std::vector<Out> outs(specs.size());
  for (size_t i = 0; i < specs.size(); ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
  drain(s);
  bool three = false;
  for (const auto& ev : eng.events) three = three || (ev.rfind("step ", 0) == 0 && ev.size() == std::string("step 0 1 2").size());
  CHECK(three);
  for (size_t i = 0; i < specs.size(); ++i) {
    CHECK_EQ(outs[i].fin.reason, Finish::Length);
    same_as_alone("pool, long beside short", specs[i], outs[i], 70 * 2048);
  }
  std::printf("pool: a 100000-id prompt the fixed slots refuse runs beside two short ones (70 pages of 2048)\n");
}

// A request short of pages evicts the least recently used idle session; that session's next turn is a prefix cache
// hit restored from host memory, its ids those of the session served alone. Its entries stay pinned until then: with
// a store just big enough for A's and B's sessions, C's entries push out B's (idle on the card, not pinned), never A's.
void test_pool_evicts_idle() {
  size_t after_ab = 0;
  for (const bool tight : {false, true}) {
    MockBatchEngine eng(3, 8192);
    eng.blk = 256;
    eng.pool = 48;
    configure(eng);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, tight ? after_ab : size_t(1) << 26, alloc);
    Scheduler s(eng, opts(), &cache);
    const Spec a{P(91, 5000), 20, {}}, b{P(92, 5000), 20, {}}, c{P(93, 6000), 20, {}};
    Out oa, ob, oc;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    drain(s);
    CHECK(s.submit(make(b, ob, eng)) != nullptr);
    drain(s);
    if (!tight) after_ab = cache.cache().bytes_used();
    const uint32_t sa = uint32_t(oa.fin.slot), sb = uint32_t(ob.fin.slot);
    CHECK(sa != sb);
    CHECK_EQ(eng.pages_held(sa), 21u);   // prompt + a page of output + a row: 5257 positions
    CHECK_EQ(eng.pages_held(sb), 21u);
    CHECK(s.submit(make(c, oc, eng)) != nullptr);   // 25 pages, 6 free: A's session (the older) leaves the card
    drain(s);
    CHECK(uint32_t(oc.fin.slot) != sa && uint32_t(oc.fin.slot) != sb);
    CHECK_EQ(eng.pages_held(sa), 0u);
    CHECK_EQ(eng.pages_held(sb), 21u);
    same_as_alone("pool eviction, C", c, oc, 8192);
    // A's next turn: its whole conversation so far, then new ids. B's session (now the older) makes room.
    Spec a2{a.prompt, 10, {}};
    a2.prompt.insert(a2.prompt.end(), oa.ids.begin(), oa.ids.end());
    for (uint32_t i = 0; i < 5; ++i) a2.prompt.push_back(7200 + i);
    Out oa2;
    CHECK(s.submit(make(a2, oa2, eng)) != nullptr);
    drain(s);
    CHECK_EQ(cache.last_kind(uint32_t(oa2.fin.slot)), server::PrefixCache::Plan::Restore);
    CHECK_EQ(oa2.fin.cached_tokens, uint32_t(a.prompt.size() + oa.ids.size()));
    CHECK_EQ(eng.pages_held(sb), 0u);
    same_as_alone("pool eviction, A's next turn", a2, oa2, 8192);
    std::printf("pool: an idle session evicted for a new request; its next turn restored %u positions from the "
                "prefix cache%s\n", oa2.fin.cached_tokens,
                tight ? " (a store of exactly A's and B's sessions: A's entries held while C's were stored)" : "");
  }
}

// A full pool with no idle session: the newest decoding request pauses into the prefix store (its pages back) and
// resumes by a restore when pages free; every request's ids are those it gets alone. Without a store, the old rule:
// the request whose growth finds no page ends with length.
void test_pool_pauses_newest() {
  const Spec a{P(81, 2000), 2600, {}}, b{P(82, 2000), 2600, {}}, c{P(83, 2000), 2600, {}};
  for (const bool store : {true, false})
  for (const bool peek : {false, true})   // an engine that says its pending id (the first id peeked at a resume)
  for (const uint32_t spec : {0u, 2u}) {   // plain steps, and speculative ones (spec_rows' growth)
    MockBatchEngine eng(3, 8192);
    eng.spec = spec;
    eng.blk = 256;
    eng.pool = 40;   // 10240 positions: the three requests' 13800 do not fit at once
    eng.peek = peek;
    configure(eng);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
    Scheduler s(eng, opts(), store ? &cache : nullptr);
    Out oa, ob, oc;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    CHECK(s.submit(make(b, ob, eng)) != nullptr);
    CHECK(s.submit(make(c, oc, eng)) != nullptr);
    drain(s);
    if (store) {
      same_as_alone("pause, A", a, oa, 8192);
      same_as_alone("pause, B", b, ob, 8192);
      same_as_alone("pause, C (paused and resumed)", c, oc, 8192);
    } else {
      const int cut = (oa.fin.reason == Finish::Length && oa.ids.size() < a.max_tokens) +
                      (ob.fin.reason == Finish::Length && ob.ids.size() < b.max_tokens) +
                      (oc.fin.reason == Finish::Length && oc.ids.size() < c.max_tokens);
      CHECK(cut >= 1);
    }
  }
  std::printf("pool: the newest request paused into the prefix store when no page was left, resumed with the ids it "
              "gets alone; without a store the asker ends with length\n");
}

// A full pool with no idle session grows into the expert cache, a segment at a time, before anyone pauses: three
// requests that need 54 pages run on 40 and four borrowed segments of 4, each with the ids it gets alone and none cut
// even without a prefix store (where a pause is impossible). At the ceiling it borrows no more and the old rule takes
// over: the newest pauses (with a store) or the asker ends with length. When the requests end, every segment goes back
// (the idle sessions holding their pages leave the card for it: their snapshots are in the store).
void test_pool_borrows() {
  const Spec a{P(84, 2000), 2600, {}}, b{P(85, 2000), 2600, {}}, c{P(86, 2000), 2600, {}};
  for (const uint32_t segments : {4u, 2u})
  for (const bool store : {true, false})
  for (const uint32_t spec : {0u, 2u}) {
    MockBatchEngine eng(3, 8192);
    eng.spec = spec;
    eng.blk = 256;
    eng.pool = 40;
    eng.seg = 4;
    eng.segments = segments;
    configure(eng);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
    SchedulerOptions o = opts();
    o.pool_status = true;
    Scheduler s(eng, o, store ? &cache : nullptr);
    s.tick();   // the first tick publishes the pool's figures (/v1/status)
    const server::PoolStatus st = s.pool_status();
    CHECK_EQ(st.pages, 40u);
    CHECK_EQ(st.free, 40u);
    CHECK_EQ(st.borrowed, 0u);
    CHECK_EQ(st.ceiling, 40 + 4 * segments);
    CHECK_EQ(st.page_positions, 256u);
    Out oa, ob, oc;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    CHECK(s.submit(make(b, ob, eng)) != nullptr);
    CHECK(s.submit(make(c, oc, eng)) != nullptr);
    drain(s);
    CHECK(eng.borrows >= segments);   // every segment taken at the peak (one given back early may be taken again)
    if (segments == 4 || store) {
      same_as_alone("borrow, A", a, oa, 8192);
      same_as_alone("borrow, B", b, ob, 8192);
      same_as_alone("borrow, C", c, oc, 8192);
    } else {   // at the ceiling without a store: the asker ends with length
      const int cut = (oa.ids.size() < a.max_tokens) + (ob.ids.size() < b.max_tokens) + (oc.ids.size() < c.max_tokens);
      CHECK(cut >= 1);
    }
    if (segments == 4)   // nobody paused: no request resumed from the prefix store
      CHECK_EQ(oa.fin.cached_tokens + ob.fin.cached_tokens + oc.fin.cached_tokens, 0u);
    if (store) {
      CHECK_EQ(eng.borrowed, 0u);
      CHECK_EQ(eng.give_backs, eng.borrows);
    }
  }
  std::printf("pool: grew into the expert cache before pausing anyone (4 segments, every request its ids alone, none "
              "cut without a store); at the ceiling the newest paused; every segment back at the requests' end\n");
}

// Every slot holds an idle session, so new requests take a slot whose session they do not continue. Those sessions
// hold no entries in the host store past what the new request continues: with a store of exactly two sessions, X's
// sessions given up for Y's must not push Y's snapshots out, and Y's prompts sent again restore as with room to spare.
void test_pool_given_up_session_holds_nothing() {
  size_t after_x = 0;
  uint32_t roomy = 0;
  for (const bool tight : {false, true}) {
    MockBatchEngine eng(2, 8192);
    eng.blk = 256;
    eng.pool = 64;
    eng.cut = 512;   // prefill calls end at 512 and 1024: a snapshot at each, as the engine's 2048 chunks
    configure(eng);
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, tight ? after_x : size_t(1) << 26, alloc);
    Scheduler s(eng, opts(), &cache);
    auto round = [&](const std::vector<Spec>& specs) {
      std::vector<Out> outs(specs.size());
      for (size_t i = 0; i < specs.size(); ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
      drain(s);
      return outs;
    };
    round({{P(81, 1100), 20, {}}, {P(82, 1100), 20, {}}});
    if (!tight) after_x = cache.cache().bytes_used();
    const std::vector<Spec> y{{P(83, 1100), 20, {}}, {P(84, 1100), 20, {}}};
    round(y);
    const std::vector<Out> again = round(y);
    for (size_t i = 0; i < y.size(); ++i) {
      CHECK_EQ(cache.last_kind(uint32_t(again[i].fin.slot)), server::PrefixCache::Plan::Restore);
      if (!tight && i == 0) roomy = again[i].fin.cached_tokens;
      CHECK_EQ(again[i].fin.cached_tokens, roomy);
      same_as_alone("pool, a prompt sent again", y[i], again[i], 8192);
    }
  }
  std::printf("pool: sessions given up for new requests hold nothing; prompts sent again restore %u positions with a "
              "store of exactly two sessions\n", roomy);
}

// A request that shares only its first id with an idle long session takes a free slot, not its slot; when the
// requests need its pages it leaves the card as an eviction (its entries held), and its next turn restores it whole.
void test_pool_shared_first_id() {
  MockBatchEngine eng(4, 8192);
  eng.blk = 256;
  eng.pool = 40;
  configure(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
  Scheduler s(eng, opts(), &cache);
  const Spec l{P(7, 6000), 20, {}};
  Out ol;
  CHECK(s.submit(make(l, ol, eng)) != nullptr);
  drain(s);
  const uint32_t sl = uint32_t(ol.fin.slot);
  std::vector<Spec> shorts;
  for (uint32_t k = 0; k < 3; ++k) {
    Spec x{P(60 + k, 2000), 8, {}};
    x.prompt[0] = l.prompt[0];   // the same first id as the long session
    shorts.push_back(x);
  }
  std::vector<Out> os(3);
  for (uint32_t k = 0; k < 3; ++k) CHECK(s.submit(make(shorts[k], os[k], eng)) != nullptr);
  drain(s);
  // The first is granted while the long session still holds its pages: a free slot, not its slot. (Once it has left
  // the card its slot is as free as any other.)
  CHECK(uint32_t(os[0].fin.slot) != sl);
  for (uint32_t k = 0; k < 3; ++k) same_as_alone("pool, a short request beside an idle long session", shorts[k], os[k], 8192);
  CHECK(eng.pages_held(sl) < 25u);   // 25 + 3 x 9 pages > 40: the long session left the card (a short one may hold its slot)
  Spec l2{l.prompt, 10, {}};
  l2.prompt.insert(l2.prompt.end(), ol.ids.begin(), ol.ids.end());
  for (uint32_t i = 0; i < 5; ++i) l2.prompt.push_back(7300 + i);
  Out ol2;
  CHECK(s.submit(make(l2, ol2, eng)) != nullptr);
  drain(s);
  CHECK_EQ(cache.last_kind(uint32_t(ol2.fin.slot)), server::PrefixCache::Plan::Restore);
  CHECK_EQ(ol2.fin.cached_tokens, uint32_t(l.prompt.size() + ol.ids.size()));
  same_as_alone("pool, the long session's next turn", l2, ol2, 8192);
  std::printf("pool: requests sharing a long idle session's first id took a free slot; the session left the "
              "card for their pages and its next turn restored %u positions\n", ol2.fin.cached_tokens);
}

// requests with the same start share read-only pages. B starts as A's prompt does: its
// restore maps A's live pages instead of copying the blocks in, and B's ids are those of B alone. A's next turn
// rewrites its history inside the shared pages - its writes go to pages of its own (the mock refuses a write into a
// shared page) - and B continues unchanged; a third conversation takes A's slot while B still reads the pages; when
// every session ends the pool is whole again.
void test_pool_shared_pages() {
  MockBatchEngine eng(3, 8192);
  eng.blk = 256;
  eng.pool = 40;
  eng.cut = 512;   // chunks end every 512 ids, the cache's snapshots with them (the server's hooked cut)
  configure(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
  Scheduler s(eng, opts(), &cache);
  const Spec a{P(201, 2000), 20, {}};
  Out oa;
  CHECK(s.submit(make(a, oa, eng)) != nullptr);
  drain(s);
  Spec b{std::vector<uint32_t>(a.prompt.begin(), a.prompt.begin() + 1536), 20, {}};
  for (uint32_t i = 0; i < 500; ++i) b.prompt.push_back(9100 + i);
  Out ob;
  CHECK(s.submit(make(b, ob, eng)) != nullptr);
  drain(s);
  CHECK_EQ(cache.last_kind(uint32_t(ob.fin.slot)), server::PrefixCache::Plan::Restore);
  CHECK_EQ(ob.fin.cached_tokens, 1536u);
  CHECK_EQ(eng.shares, 6u);   // the blocks below the snapshot at 1536 B restarts from
  const uint32_t sa = uint32_t(oa.fin.slot), sb = uint32_t(ob.fin.slot);
  CHECK(sa != sb);
  for (uint32_t i = 0; i < 6; ++i) CHECK_EQ(eng.tab[sb][i], eng.tab[sa][i]);
  same_as_alone("pool, a request on shared pages", b, ob, 8192);
  // A's next turn rewrites its history at 1300, inside the shared pages.
  Spec a2{std::vector<uint32_t>(a.prompt.begin(), a.prompt.begin() + 1300), 12, {}};
  for (uint32_t i = 0; i < 300; ++i) a2.prompt.push_back(9600 + i);
  Out oa2;
  CHECK(s.submit(make(a2, oa2, eng)) != nullptr);
  drain(s);
  same_as_alone("pool, a turn rewriting history inside shared pages", a2, oa2, 8192);
  // A third conversation takes A's slot; B's next turn still reads the shared pages.
  const Spec c{P(202, 3000), 8, {}};
  Out oc;
  CHECK(s.submit(make(c, oc, eng)) != nullptr);
  drain(s);
  Spec b2{b.prompt, 10, {}};
  b2.prompt.insert(b2.prompt.end(), ob.ids.begin(), ob.ids.end());
  for (uint32_t i = 0; i < 5; ++i) b2.prompt.push_back(9900 + i);
  Out ob2;
  CHECK(s.submit(make(b2, ob2, eng)) != nullptr);
  drain(s);
  same_as_alone("pool, B's next turn on the shared pages", b2, ob2, 8192);
  for (uint32_t q = 0; q < 3; ++q) eng.reset(q);
  CHECK_EQ(eng.pages_free(), eng.pool);
  std::printf("pool: a request shared %u pages of an idle session; history rewritten in them went to private pages; "
              "the pool whole after every session\n", 6u);
}

// Every sequence running and no page free: the growing request ends with "length" where its pages end; the other
// finishes unchanged, plain and with the first id peeked. A prompt that fits the cap but not the free pages waits, and is served when pages return.
void test_pool_full() {
  // With the first id peeked too: the reservation covers the first step, so no request ends for want of a
  // page right after its first id went out.
  for (const bool peek : {false, true}) {
    MockBatchEngine eng(2, 4096);
    eng.blk = 256;
    eng.pool = 13;
    eng.peek = peek;
    Scheduler s(eng, opts());
    const Spec a{P(101, 1000), 2000, {}};   // 5 pages reserved (to 1280), then it grows
    const Spec b{P(102, 1700), 340, {}};    // 8 pages, ends at 2040: never grows
    Out oa, ob;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    CHECK(s.submit(make(b, ob, eng)) != nullptr);
    drain(s);
    CHECK_EQ(oa.fin.reason, Finish::Length);
    CHECK_EQ(oa.ids.size(), size_t(280));   // position 1280 is on no page
    const Out ra = alone(a, 4096);
    CHECK(std::equal(oa.ids.begin(), oa.ids.end(), ra.ids.begin()));
    same_as_alone("pool full, the other request", b, ob, 4096);
  }
  {
    MockBatchEngine eng(2, 4096);
    eng.blk = 256;
    eng.pool = 13;
    Scheduler s(eng, opts());
    const Spec a{P(103, 2500), 50, {}};   // 11 pages
    const Spec b{P(104, 1000), 10, {}};   // 5 pages, 2 free: waits
    Out oa, ob;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    CHECK(s.submit(make(b, ob, eng)) != nullptr);
    s.tick();
    CHECK_EQ(s.active(), size_t(1));
    CHECK_EQ(s.waiting(), size_t(1));
    drain(s);
    CHECK_EQ(ob.fin.reason, Finish::Length);
    CHECK(ob.t.at(0) > oa.t.back());   // served once A's pages came back
    same_as_alone("pool, the request that waited", b, ob, 4096);
  }
  std::printf("pool full: the growing request ends with length, the other unchanged; a request waits for pages\n");
}

// Replica x slots with a pool per card (8 slots, 4 on each of two cards): new requests sent together split evenly
// across the cards - a slot granted in the same tick has taken no pages yet, so its card must not look as free as
// the idle one.
void test_replica_spread() {
  struct TwoCards : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    uint32_t card_of(uint32_t s) override { return s / 4; }
    uint32_t card_pool_pages(uint32_t) override { return pool / 2; }
    uint32_t card_pages_free(uint32_t c) override {
      uint32_t held = 0;
      for (uint32_t s = 4 * c; s < 4 * c + 4; ++s) held += pages_held(s);
      return pool / 2 - held;
    }
  };
  for (const uint32_t n : {2u, 4u}) {
    TwoCards eng(8);
    eng.overlap = true;
    eng.pool = 8 * eng.maxlen / eng.blk;
    Scheduler s(eng, opts());
    std::vector<Out> outs(n);
    std::vector<Spec> specs;
    for (uint32_t i = 0; i < n; ++i) {
      specs.push_back({P(130 + i, 20), 6, {}});
      CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
    }
    drain(s);
    uint32_t on[2] = {0, 0};
    for (uint32_t i = 0; i < n; ++i) {
      ++on[eng.card_of(uint32_t(outs[i].fin.slot))];
      same_as_alone("replica spread", specs[i], outs[i]);
    }
    CHECK_EQ(on[0], n / 2);
    CHECK_EQ(on[1], n / 2);
  }
  std::printf("replica spread: 2 and 4 requests sent together split evenly over two cards of 4 slots\n");
}

// A card per slot (an engine's requests on one pool, Qwen3.8-Flash-Next's): two pools of 4 slots, one a pair of cards.
// Requests sent together split evenly across the pools - the running requests count per pool, not per slot's card.
void test_pool_group_spread() {
  struct TwoPools : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    uint32_t card_of(uint32_t s) override { return s; }
    uint32_t pool_group(uint32_t c) override { return c / 4; }
    uint32_t card_pool_pages(uint32_t) override { return pool / 2; }
    uint32_t card_pages_free(uint32_t c) override {
      uint32_t held = 0;
      for (uint32_t s = 4 * (c / 4); s < 4 * (c / 4) + 4; ++s) held += pages_held(s);
      return pool / 2 - held;
    }
  };
  for (const uint32_t n : {2u, 4u, 6u}) {
    TwoPools eng(8);
    eng.overlap = true;
    eng.pool = 8 * eng.maxlen / eng.blk;
    Scheduler s(eng, opts());
    std::vector<Out> outs(n);
    std::vector<Spec> specs;
    for (uint32_t i = 0; i < n; ++i) {
      specs.push_back({P(150 + i, 20), 6, {}});
      CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
    }
    drain(s);
    uint32_t on[2] = {0, 0};
    for (uint32_t i = 0; i < n; ++i) {
      ++on[uint32_t(outs[i].fin.slot) / 4];
      same_as_alone("pool group spread", specs[i], outs[i]);
    }
    CHECK_EQ(on[0], n / 2);
    CHECK_EQ(on[1], n / 2);
  }
  std::printf("pool group spread: 2, 4 and 6 requests sent together split evenly over two pools of 4 slots\n");
}

// A request that continues a session in a pool too small for it runs cold in the other pool instead of waiting for
// pages that cannot come (pool 0: 25 pages, pool 1: 60; each 2 slots).
void test_pool_group_spill() {
  struct TwoPools : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    bool hide1 = false;   // pool 1 reports no free page (to put the first session in pool 0)
    uint32_t card_of(uint32_t s) override { return s; }
    uint32_t pool_group(uint32_t c) override { return c / 2; }
    uint32_t card_pool_pages(uint32_t c) override { return c / 2 == 0 ? 25 : 60; }
    uint32_t card_pages_free(uint32_t c) override {
      const uint32_t g = c / 2;
      if (g == 1 && hide1) return 0;
      uint32_t held = 0;
      for (uint32_t s = 2 * g; s < 2 * g + 2; ++s) held += pages_held(s);
      return card_pool_pages(c) - held;
    }
  };
  TwoPools eng(4, 12288);
  eng.blk = 256;
  eng.overlap = true;
  eng.pool = 85;
  configure(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
  Scheduler s(eng, opts(), &cache);
  const Spec a{P(95, 3000), 20, {}};
  Out oa;
  eng.hide1 = true;
  CHECK(s.submit(make(a, oa, eng)) != nullptr);
  drain(s);
  eng.hide1 = false;
  CHECK(uint32_t(oa.fin.slot) / 2 == 0);
  Spec a2{a.prompt, 10, {}};
  a2.prompt.insert(a2.prompt.end(), oa.ids.begin(), oa.ids.end());
  for (uint32_t i = 0; i < 6000; ++i) a2.prompt.push_back(7300 + i % 50);
  Out oa2;
  CHECK(s.submit(make(a2, oa2, eng)) != nullptr);
  drain(s);
  CHECK_EQ(oa2.done_calls, 1);
  CHECK(uint32_t(oa2.fin.slot) / 2 == 1);
  same_as_alone("pool group spill", a2, oa2, 12288);
  std::printf("pool group spill: a continuation too big for its session's pool ran cold in the other pool\n");
}

// Two pairs of two slots (four cards: two tensor-parallel pairs behind one router), a KV page pool each: the
// scheduler counts, places and queues per pair (BatchEngineIface::pairs).
struct TwoPairs : MockBatchEngine {
  using MockBatchEngine::MockBatchEngine;
  uint32_t card_of(uint32_t s) override { return s; }
  uint32_t pool_group(uint32_t c) override { return c / 2; }
  uint32_t pairs() override { return 2; }
  uint32_t card_pool_pages(uint32_t) override { return pool / 2; }
  uint32_t card_pages_free(uint32_t c) override {
    uint32_t held = 0;
    for (uint32_t s = 2 * (c / 2); s < 2 * (c / 2) + 2; ++s) held += pages_held(s);
    return pool / 2 - held;
  }
  uint32_t held_in(uint32_t pair) { return pages_held(2 * pair) + pages_held(2 * pair + 1); }
};

TwoPairs& two_pairs(TwoPairs& e) {
  e.blk = 16;
  e.overlap = true;
  e.pool = 2 * (e.maxlen / e.blk);   // each pair's pool holds two full-length requests
  return static_cast<TwoPairs&>(configure(e));
}

// A request that continues a session goes back to the pair holding it, even though the other pair has more free
// pages; with no match the pair with the most free pages takes it (the first running count ties at zero).
void test_pairs_affinity_and_pages() {
  TwoPairs eng(4, 1024);
  two_pairs(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, size_t(1) << 24, alloc);
  Scheduler s(eng, opts(), &cache);
  const auto run = [&](const Spec& spec, Out& out) {
    CHECK(s.submit(make(spec, out, eng)) != nullptr);
    drain(s);
    CHECK_EQ(out.done_calls, 1);
  };
  const auto pair = [](const Out& o) { return uint32_t(o.fin.slot) / 2; };
  const Spec a{P(200, 400), 8, {}}, b{P(201, 40), 8, {}}, c{P(202, 40), 8, {}};
  Out oa, ob, oc;
  run(a, oa);
  CHECK_EQ(pair(oa), 0u);   // nothing held, nothing running: the first pair
  run(b, ob);
  run(c, oc);
  CHECK_EQ(pair(ob), 1u);   // pair 0 holds A's idle session: pair 1 has more free pages
  CHECK_EQ(pair(oc), 1u);   // and still does with B's beside
  Spec a2{a.prompt, 6, {}};
  a2.prompt.insert(a2.prompt.end(), oa.ids.begin(), oa.ids.end());
  for (uint32_t i = 0; i < 20; ++i) a2.prompt.push_back(7000 + i);
  Out oa2;
  run(a2, oa2);
  CHECK_EQ(pair(oa2), 0u);   // its session's pair, with fewer free pages
  CHECK(oa2.fin.cached_tokens > 0);
  same_as_alone("pairs affinity", a2, oa2);
  std::printf("pairs: a continuation returns to its session's pair; a cold request takes the pair with more free pages\n");
}

// Idle sessions leave their own pair's pool only: a request that needs pages beside full pools evicts in the pair it
// was placed on, the other pair's sessions keep their pages.
void test_pairs_eviction_isolation() {
  TwoPairs eng(4, 1024);
  two_pairs(eng);
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, size_t(1) << 24, alloc);
  Scheduler s(eng, opts(), &cache);
  for (uint32_t i = 0; i < 4; ++i) {   // two idle sessions of about 29 of 64 pages in each pair
    Out o;
    CHECK(s.submit(make({P(210 + i, 450), 4, {}}, o, eng)) != nullptr);
    drain(s);
  }
  CHECK(eng.held_in(0) > 50 && eng.held_in(1) > 50);
  const uint32_t before[2] = {eng.held_in(0), eng.held_in(1)};
  const Spec e{P(220, 450), 4, {}};
  Out oe;
  CHECK(s.submit(make(e, oe, eng)) != nullptr);
  drain(s);
  const uint32_t pe = uint32_t(oe.fin.slot) / 2, other = 1 - pe;
  CHECK_EQ(eng.held_in(other), before[other]);   // untouched
  CHECK(eng.held_in(pe) <= eng.pool / 2);
  CHECK_EQ(oe.done_calls, 1);
  same_as_alone("pairs eviction", e, oe);
  std::printf("pairs: a request that needs pages evicts idle sessions in its own pair only\n");
}

// One request runs on the first pair and the other pair's slots are never used; requests sent together split
// over the pairs, then more than the slots hold queue per pair: a pair that frees first takes the request waiting on
// the busy one (cold) instead of leaving it behind that pair's long requests.
void test_pairs_queue() {
  {
    TwoPairs eng(4, 1024);
    two_pairs(eng);
    Scheduler s(eng, opts());
    const Spec a{P(230, 60), 20, {}};
    Out oa;
    CHECK(s.submit(make(a, oa, eng)) != nullptr);
    drain(s);
    CHECK(oa.fin.slot >= 0 && oa.fin.slot < 2);
    CHECK_EQ(eng.held_in(1), 0u);
  }
  TwoPairs eng(4, 1024);
  two_pairs(eng);
  Scheduler s(eng, opts());
  // sent together: pair 0 gets the 1st and 3rd, pair 1 the 2nd and 4th (the long ones on pair 0, the short on pair 1)
  const Spec long1{P(231, 40), 300, {}}, short1{P(232, 40), 6, {}}, long2{P(233, 40), 300, {}}, short2{P(234, 40), 6, {}};
  Out ol1, os1, ol2, os2;
  CHECK(s.submit(make(long1, ol1, eng)) != nullptr);
  CHECK(s.submit(make(short1, os1, eng)) != nullptr);
  CHECK(s.submit(make(long2, ol2, eng)) != nullptr);
  CHECK(s.submit(make(short2, os2, eng)) != nullptr);
  s.tick();
  CHECK_EQ(s.active(), size_t(4));
  // two more while every slot runs: queued per pair (4 deep a pair, 8 in all), the 9th beyond them is refused
  const Spec w1{P(235, 40), 6, {}}, w2{P(236, 40), 6, {}};
  Out ow1, ow2;
  CHECK(s.submit(make(w1, ow1, eng)) != nullptr);
  CHECK(s.submit(make(w2, ow2, eng)) != nullptr);
  std::vector<Out> extra(6);
  for (uint32_t i = 0; i < 6; ++i) CHECK(s.submit(make({P(240 + i, 40), 6, {}}, extra[i], eng)) != nullptr);
  Out refused;
  CHECK(s.submit(make({P(250, 40), 6, {}}, refused, eng)) == nullptr);
  drain(s);
  for (const Out* o : {&ol1, &os1, &ol2, &os2, &ow1, &ow2}) CHECK_EQ(o->done_calls, 1);
  CHECK(uint32_t(ol1.fin.slot) / 2 == 0 && uint32_t(ol2.fin.slot) / 2 == 0);
  CHECK(uint32_t(os1.fin.slot) / 2 == 1 && uint32_t(os2.fin.slot) / 2 == 1);
  // the short pair's slots freed first and took the waiting requests, whichever pair they queued on
  CHECK(ow1.t.front() < ol1.t.back() && ow2.t.front() < ol1.t.back());
  std::printf("pairs: one request stays on one pair; requests wait per pair and a freed pair takes a waiting one\n");
}

// Replica x slots: a request that arrives while the other card runs a chunk starts on the idle card in that tick,
// without asking the busy card for its pages (the real engine asks on the card's thread, so the tick would wait
// behind the chunk and the two prompts would prefill one after the other).
void test_replica_busy_card(bool pass = false) {
  struct TwoCards : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    uint32_t asked_busy = 0;
    bool running(uint32_t c) const {
      for (uint32_t s = 4 * c; s < 4 * c + 4; ++s)
        if (const auto it = busy.find(s); it != busy.end() && it->second != 0) return true;
      return false;
    }
    uint32_t card_of(uint32_t s) override { return s / 4; }
    uint32_t card_pool_pages(uint32_t) override { return pool / 2; }
    uint32_t pages_held(uint32_t s) override {
      asked_busy += running(s / 4);
      return MockBatchEngine::pages_held(s);
    }
    uint32_t card_pages_free(uint32_t c) override {
      asked_busy += running(c);
      uint32_t held = 0;
      for (uint32_t s = 4 * c; s < 4 * c + 4; ++s) held += MockBatchEngine::pages_held(s);
      return pool / 2 - held;
    }
  };
  TwoCards eng(8);
  eng.overlap = true;
  eng.pass = pass ? 2048 : 0;   // a pass engine's cards: the same
  eng.prefill_polls = 1000;
  eng.pool = 8 * eng.maxlen / eng.blk;
  Scheduler s(eng, opts());
  const Spec a{P(140, 300), 6, {}}, b{P(150, 300), 6, {}};
  Out oa, ob;
  CHECK(s.submit(make(a, oa, eng)) != nullptr);
  s.tick();   // A's chunk starts on its card and runs
  CHECK(s.submit(make(b, ob, eng)) != nullptr);
  s.tick();
  CHECK_EQ(s.waiting(), size_t(0));   // B granted while A's chunk runs
  CHECK_EQ(eng.asked_busy, 0u);
  eng.prefill_polls = 0;
  drain(s);
  CHECK(eng.card_of(uint32_t(oa.fin.slot)) != eng.card_of(uint32_t(ob.fin.slot)));
  same_as_alone("replica busy card", a, oa);
  same_as_alone("replica busy card", b, ob);
  std::printf("replica busy card: a request arriving during the other card's chunk starts at once, the busy card "
              "not asked\n");
}

// Replica x slots, each card stepping on its own (steps_per_card): a request that arrives while both cards decode
// starts within a few steps, on the card with fewer running requests, and no card is asked for its pages while its
// step runs. (Each card's next step used to start in the tick that joined the last one, so the grants never saw a
// card idle and the request waited until one card had no row left.)
void test_replica_stepping_cards() {
  struct TwoCards : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    uint32_t step_polls = 3, asked_busy = 0;
    std::map<uint32_t, std::vector<std::vector<uint32_t>>> result;
    std::map<uint32_t, uint32_t> left;   // per card with a step in flight: polls until it is done
    bool stepping(uint32_t c) const { return left.count(c) != 0; }
    uint32_t card_of(uint32_t s) override { return s / 4; }
    uint32_t card_pool_pages(uint32_t) override { return pool / 2; }
    uint32_t pages_held(uint32_t s) override {
      asked_busy += stepping(s / 4);
      return MockBatchEngine::pages_held(s);
    }
    uint32_t card_pages_free(uint32_t c) override {
      asked_busy += stepping(c);
      uint32_t held = 0;
      for (uint32_t s = 4 * c; s < 4 * c + 4; ++s) held += MockBatchEngine::pages_held(s);
      return pool / 2 - held;
    }
    bool take_pages(uint32_t s, uint32_t upto) override {
      asked_busy += stepping(s / 4);
      return MockBatchEngine::take_pages(s, upto);
    }
    bool steps_per_card() override { return true; }
    void step_spec_begin(const std::vector<SpecRow>& rows) override {
      const uint32_t c = card_of(rows.at(0).slot);
      result[c] = step_spec(rows);
      left[c] = step_polls;
    }
    bool step_ready(uint32_t c) override {
      const auto it = left.find(c);
      return it == left.end() || it->second == 0 || --it->second == 0;
    }
    std::vector<std::vector<uint32_t>> step_spec_end(uint32_t c) override {
      left.erase(c);
      return std::move(result.at(c));
    }
  };
  TwoCards eng(8, 4096);
  configure(eng);
  eng.spec = 2;
  eng.overlap = true;
  eng.pool = 8 * eng.maxlen / eng.blk;
  Scheduler s(eng, opts());
  std::vector<Spec> specs;
  for (uint32_t i = 0; i < 6; ++i) specs.push_back({P(160 + i, 20), i < 5 ? 600u : 40u, {}});
  std::vector<Out> outs(specs.size());
  for (uint32_t i = 0; i < 5; ++i) CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
  for (int i = 0; i < 40; ++i) s.tick();   // all five decoding, three on one card and two on the other
  CHECK_EQ(s.active(), size_t(5));
  for (uint32_t i = 0; i < 5; ++i) CHECK(!outs[i].ids.empty());
  CHECK(eng.stepping(0) || eng.stepping(1));
  uint32_t running[2] = {0, 0};   // a running request's slot is not in Out until it ends: count the cards' pages
  for (uint32_t c = 0; c < 2; ++c)
    for (uint32_t sl = 4 * c; sl < 4 * c + 4; ++sl) running[c] += eng.MockBatchEngine::pages_held(sl) != 0;
  CHECK_EQ(running[0] + running[1], 5u);
  const uint32_t fewer = running[0] < running[1] ? 0 : 1;
  CHECK(s.submit(make(specs[5], outs[5], eng)) != nullptr);
  int ticks = 0;
  while (s.waiting() != 0 && ticks < 4 * int(eng.step_polls + 2)) {
    s.tick();
    ++ticks;
  }
  CHECK_EQ(s.waiting(), size_t(0));   // granted within a step or two of each card, not after a card emptied
  for (uint32_t i = 0; i < 5; ++i) CHECK(outs[i].fin.slot < 0);   // every earlier request still runs
  drain(s);
  CHECK_EQ(eng.card_of(uint32_t(outs[5].fin.slot)), fewer);
  CHECK_EQ(eng.asked_busy, 0u);
  for (uint32_t i = 0; i < specs.size(); ++i) same_as_alone("replica stepping cards", specs[i], outs[i], 4096);
  std::printf("replica stepping cards: a request arriving while both cards decode starts within a few steps, on the "
              "card with fewer requests, no stepping card asked\n");
}

// One "prefill" event's chunks (slot, rows).
std::vector<std::pair<uint32_t, uint32_t>> pass_calls_of(const std::string& e) {
  std::vector<std::pair<uint32_t, uint32_t>> call;
  size_t at = 8;
  while (at < e.size()) {
    const size_t colon = e.find(':', at), sp = e.find(' ', colon);
    call.push_back({uint32_t(std::stoul(e.substr(at, colon - at))),
                    uint32_t(std::stoul(e.substr(colon + 1, sp == std::string::npos ? std::string::npos : sp - colon - 1)))});
    at = sp == std::string::npos ? e.size() : sp + 1;
  }
  return call;
}
// The prompt-pass engine's calls: each "prefill" event's chunks (slot, rows) - Scheduler's pack_pass.
std::vector<std::vector<std::pair<uint32_t, uint32_t>>> pass_calls(const MockBatchEngine& eng) {
  std::vector<std::vector<std::pair<uint32_t, uint32_t>>> out;
  for (const auto& e : eng.events) {
    if (e.rfind("prefill ", 0) != 0) continue;
    std::vector<std::pair<uint32_t, uint32_t>> call;
    size_t at = 8;
    while (at < e.size()) {
      const size_t colon = e.find(':', at), sp = e.find(' ', colon);
      call.push_back({uint32_t(std::stoul(e.substr(at, colon - at))),
                      uint32_t(std::stoul(e.substr(colon + 1, sp == std::string::npos ? std::string::npos : sp - colon - 1)))});
      at = sp == std::string::npos ? e.size() : sp + 1;
    }
    out.push_back(call);
  }
  return out;
}

// pack_pass: a pass engine shares each call's rows max-min among the prefilling requests (spec: a request alone gets
// today's cut; short prompts take their whole rest; long prompts sent together end in the same pass; no chunk crosses
// a snapshot point; split-last replays after the pass; a request without pages sits out; pass_rows() == 0 is today).
// An idle pass engine holds a submitted request while the server still renders another it received (incoming()):
// the two are granted together and share the first pass; a request with none behind it, and one arriving beside
// running requests, is granted at once.
void test_pass_burst_hold() {
  double now = 0;
  MockBatchEngine eng(4, 8192);
  configure(eng);
  eng.cut = 2048;
  eng.pass = 2048;
  SchedulerOptions o = opts();
  o.clock = [&now] { return now; };
  Scheduler s(eng, o);
  Out a, b, c, d;
  s.incoming(2);   // A and B received
  CHECK(s.submit(make({P(211, 3000), 8, {}}, a, eng)) != nullptr);
  s.incoming(-1);
  CHECK(!s.tick());   // held: B is still being rendered
  CHECK_NEAR(s.hold_remaining(), server::kPassGatherS, 1e-12);
  now = 0.02;
  CHECK(s.submit(make({P(212, 3000), 8, {}}, b, eng)) != nullptr);
  s.incoming(-1);
  CHECK(s.tick());
  CHECK_EQ(s.waiting(), size_t(0));
  s.incoming(1);
  CHECK(s.submit(make({P(213, 300), 8, {}}, c, eng)) != nullptr);
  s.incoming(-1);
  s.tick();
  CHECK_EQ(s.waiting(), size_t(0));   // beside running requests: no hold
  drain(s);
  const auto calls = pass_calls(eng);
  CHECK_EQ(calls.at(0).size(), size_t(2));   // A and B in the first pass
  same_as_alone("pass gather, A", {P(211, 3000), 8, {}}, a, 8192);
  same_as_alone("pass gather, B", {P(212, 3000), 8, {}}, b, 8192);
  same_as_alone("pass gather, C", {P(213, 300), 8, {}}, c, 8192);
  CHECK(s.submit(make({P(214, 300), 8, {}}, d, eng)) != nullptr);   // alone, nothing behind it
  CHECK(s.tick());
  CHECK_EQ(s.waiting(), size_t(0));
  drain(s);
  same_as_alone("pass gather, D alone", {P(214, 300), 8, {}}, d, 8192);
  std::printf("pass gather: a request held while another is rendered, the two share the first pass; alone or beside "
              "running requests, granted at once\n");
}

// A pass engine that copies the state at a point inside a chunk (Chunk::snap): a prompt cut at its grid point (192
// of 200 ids) goes on to its end in the same call, the grid point's snapshot taken from the call's copy - one prefill
// call where the engine without it takes two (the tail its own call). A follow-up that keeps 195 of the ids restores
// at 192 either way and is served as alone.
void test_pass_snap() {
  for (const bool snaps : {false, true}) {
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.pass = 2048;
    eng.grid = 64;
    eng.snaps = snaps;
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 1 << 20, alloc);
    Scheduler s(eng, opts(), &cache);
    const std::vector<uint32_t> pa = P(221, 200);
    std::vector<uint32_t> pb(pa.begin(), pa.begin() + 195);
    for (uint32_t i = 0; i < 40; ++i) pb.push_back(7000 + i);
    Out a, b;
    CHECK(s.submit(make({pa, 8, {}}, a, eng)) != nullptr);
    drain(s);
    size_t calls = 0;
    bool snapped = false, saved = false;
    for (const std::string& e : eng.events) {
      if (e.rfind("prefill ", 0) == 0) ++calls;
      snapped = snapped || e.find("@192") != std::string::npos;
      saved = saved || (e.rfind("save_state ", 0) == 0 && e.ends_with(" @192"));
    }
    CHECK_EQ(calls, size_t(snaps ? 1 : 2));
    CHECK(snapped);
    CHECK(saved);
    eng.events.clear();
    CHECK(s.submit(make({pb, 8, {}}, b, eng)) != nullptr);
    drain(s);
    bool restored = false;
    for (const std::string& e : eng.events) restored = restored || (e.rfind("load_state ", 0) == 0 && e.ends_with(" @192"));
    CHECK(restored);
    same_as_alone("pass snap, A", {pa, 8, {}}, a, 8192);
    same_as_alone("pass snap, B", {pb, 8, {}}, b, 8192);
  }
  std::printf("pass snapshot point: the grid tail in the call before it (one call, two without), the point restored "
              "by a follow-up, both served as alone\n");
}

void test_pass_sub_block_snaps() {
  struct EnvGuard {
    std::string prev;
    bool had = false;
    EnvGuard() {
      if (const char* v = std::getenv("B70_PREFIX_SUB_BLOCK")) {
        had = true;
        prev = v;
      }
    }
    ~EnvGuard() {
      if (had) setenv("B70_PREFIX_SUB_BLOCK", prev.c_str(), 1);
      else unsetenv("B70_PREFIX_SUB_BLOCK");
    }
  } guard;

  // Invalid B70_PREFIX_SUB_BLOCK values are refused at startup (both directly and by Scheduler).
  for (const char* bad : {"foo", "100", "64x"}) {
    setenv("B70_PREFIX_SUB_BLOCK", bad, 1);
    bool threw = false;
    try {
      (void)runtime::prefix_sub_block(2048);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    MockBatchEngine bad_eng(2, 4096);
    bad_eng.blk = 2048;
    bad_eng.grid = 64;
    bool sched_threw = false;
    try {
      Scheduler bad_sched(bad_eng, opts());
    } catch (const std::invalid_argument&) {
      sched_threw = true;
    }
    CHECK(sched_threw);
  }
  // Sub-block cuts stay off unless the caller opts in (sub_blocks=true).
  setenv("B70_PREFIX_SUB_BLOCK", "512", 1);
  CHECK_EQ(runtime::prefill_chunk_rows(2048, 1726, 2048, true, 2048, true, 0, true, false), 1664u);
  CHECK_EQ(runtime::prefill_chunk_rows(2048, 1726, 2048, true, 2048, true, 0, true, true), 512u);

  // One pass captures all 4 mid-chunk snapshots (2560, 3072, 3584, 3712) in the final partial block [2048, 3774),
  // and a follow-up matching 3600 ids restores from 3584 instead of 2048.
  MockBatchEngine eng(4, 8192);
  configure(eng);
  eng.blk = 2048;
  eng.cut = 2048;
  eng.pass = 2048;
  eng.grid = 64;
  eng.snaps = true;
  MallocAlloc alloc;
  server::PrefixSlots cache(eng, 16 << 20, alloc);
  Scheduler s(eng, opts(), &cache);
  const std::vector<uint32_t> pa = P(229, 3774);
  std::vector<uint32_t> pb(pa.begin(), pa.begin() + 3600);
  for (uint32_t i = 0; i < 40; ++i) pb.push_back(8000 + i);
  Out a, b;
  CHECK(s.submit(make({pa, 8, {}}, a, eng)) != nullptr);
  drain(s);
  size_t calls = 0;
  bool seen_all = false;
  uint32_t saved_mask = 0;
  for (const std::string& e : eng.events) {
    if (e.rfind("prefill ", 0) == 0) {
      ++calls;
      if (e.find("@2560@3072@3584@3712") != std::string::npos) seen_all = true;
    }
    if (e.rfind("save_state ", 0) == 0) {
      if (e.ends_with(" @2560")) saved_mask |= 1u;
      if (e.ends_with(" @3072")) saved_mask |= 2u;
      if (e.ends_with(" @3584")) saved_mask |= 4u;
      if (e.ends_with(" @3712")) saved_mask |= 8u;
    }
  }
  CHECK_EQ(calls, size_t(2));   // [0, 2048) + single merged tail pass [2048, 3774)
  CHECK(seen_all);
  CHECK_EQ(saved_mask, 0xFu);

  eng.events.clear();
  CHECK(s.submit(make({pb, 8, {}}, b, eng)) != nullptr);
  drain(s);
  bool restored_3584 = false;
  for (const std::string& e : eng.events)
    restored_3584 = restored_3584 || (e.rfind("load_state ", 0) == 0 && e.ends_with(" @3584"));
  CHECK(restored_3584);
  same_as_alone("pass sub-block snaps, A", {pa, 8, {}}, a, 8192);
  same_as_alone("pass sub-block snaps, B", {pb, 8, {}}, b, 8192);
  // Wide 4096-row cap with block=2048 cuts at last_block=2048 so sub-block snapshots are not skipped.
  CHECK_EQ(runtime::prefill_chunk_rows(0, 3774, 4096, true, 2048, true, 0, true, true), 2048u);
  {
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.blk = 2048;
    eng.cut = 4096;
    eng.pass = 4096;
    eng.grid = 64;
    eng.snaps = true;
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 16 << 20, alloc);
    Scheduler s(eng, opts(), &cache);
    Out w;
    CHECK(s.submit(make({pa, 4, {}}, w, eng)) != nullptr);
    drain(s);
    bool seen_wide = false;
    for (const std::string& e : eng.events)
      if (e.find("@2560@3072@3584@3712") != std::string::npos) seen_wide = true;
    CHECK(seen_wide);
  }
  // Aggregate df_staging_cap() bounds total packed rows across concurrent prefill runs in pack_pass().
  {
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.blk = 2048;
    eng.cut = 2048;
    eng.pass = 2048;
    eng.grid = 64;
    eng.snaps = true;
    eng.staging_cap = 1024;
    Scheduler s(eng, opts());
    Out x, y;
    CHECK(s.submit(make({P(231, 900), 4, {}}, x, eng)) != nullptr);
    CHECK(s.submit(make({P(232, 900), 4, {}}, y, eng)) != nullptr);
    drain(s);
    for (const auto& call : pass_calls(eng)) {
      uint32_t sum = 0;
      for (const auto& [sl, nrows] : call) sum += nrows;
      CHECK(sum <= 1024u);
    }
    same_as_alone("df_staging_cap aggregate, X", {P(231, 900), 4, {}}, x, 8192);
    same_as_alone("df_staging_cap aggregate, Y", {P(232, 900), 4, {}}, y, 8192);
  }
  // When df_window() < run length and there are no mid-run snaps, pack_pass() charges only df_window() staged rows.
  {
    unsetenv("B70_PREFIX_SUB_BLOCK");
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.blk = 2048;
    eng.cut = 2048;
    eng.pass = 4096;
    eng.grid = 1;
    eng.snaps = true;
    eng.staging_cap = 1024;
    eng.staging_win = 512;
    Scheduler s(eng, opts());
    Out x, y;
    CHECK(s.submit(make({P(233, 2048), 4, {}}, x, eng)) != nullptr);
    CHECK(s.submit(make({P(234, 2048), 4, {}}, y, eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK_EQ(calls.size(), size_t(1));   // both 2048-row runs stage only 512 rows each -> 1024 <= staging_cap
    CHECK_EQ(calls[0].size(), size_t(2));
  }
  std::printf("pass sub-block snapshots: 4 mid-chunk shadows in one pass, wide cuts, aggregate df_staging_cap, restore at sub-block\n");
}

void test_pass_packing() {
  // one prefilling request: the same chunks as the engine without a pass
  for (const uint32_t pass : {0u, 2048u}) {
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = pass;
    Scheduler s(eng, opts());
    Out a;
    CHECK(s.submit(make({P(201, 5000), 8, {}}, a, eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK(calls == (std::vector<std::vector<std::pair<uint32_t, uint32_t>>>{{{0, 2048}}, {{0, 2048}}, {{0, 904}}}));
    same_as_alone("pass, a request alone", {P(201, 5000), 8, {}}, a, 8192);
  }
  {   // two short and one long: the short ones whole in the first pass, the long one the rest, in 64s
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    Scheduler s(eng, opts());
    Out a, b, c;
    CHECK(s.submit(make({P(202, 300), 8, {}}, a, eng)) != nullptr);
    CHECK(s.submit(make({P(203, 500), 8, {}}, b, eng)) != nullptr);
    CHECK(s.submit(make({P(204, 5000), 8, {}}, c, eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK(calls.at(0) == (std::vector<std::pair<uint32_t, uint32_t>>{{0, 300}, {1, 500}, {2, 1216}}));
    same_as_alone("pass, short A", {P(202, 300), 8, {}}, a, 8192);
    same_as_alone("pass, short B", {P(203, 500), 8, {}}, b, 8192);
    same_as_alone("pass, long C", {P(204, 5000), 8, {}}, c, 8192);
  }
  {   // eight long prompts sent together: 256 rows each a pass, all four passes together, every prompt ends in the last
    MockBatchEngine eng(8, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    Scheduler s(eng, opts());
    std::vector<Out> o(8);
    for (uint32_t i = 0; i < 8; ++i) CHECK(s.submit(make({P(210 + i, 1024), 4, {}}, o[i], eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK_EQ(calls.size(), size_t(4));
    for (const auto& call : calls) {
      CHECK_EQ(call.size(), size_t(8));
      for (const auto& [slot, n] : call) CHECK_EQ(n, 256U);
    }
    for (uint32_t i = 0; i < 8; ++i) same_as_alone("pass, eight together", {P(210 + i, 1024), 4, {}}, o[i], 8192);
  }
  {   // one request a pass ahead of three sent after it: the others catch up and all four end in the same pass
    MockBatchEngine eng(4, 16384);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    Scheduler s(eng, opts());
    std::vector<Out> o(4);
    CHECK(s.submit(make({P(250, 6145), 4, {}}, o[0], eng)) != nullptr);
    s.tick();   // its first pass alone: 2,048 rows ahead
    for (uint32_t i = 1; i < 4; ++i) CHECK(s.submit(make({P(250 + i, 6145), 4, {}}, o[i], eng)) != nullptr);
    drain(s);
    std::map<uint32_t, size_t> ends;   // the call each prompt ended in
    const auto calls = pass_calls(eng);
    std::map<uint32_t, uint32_t> at;
    for (size_t k = 0; k < calls.size(); ++k)
      for (const auto& [slot, n] : calls[k])
        if ((at[slot] += n) == 6145) ends[slot] = k;
    CHECK_EQ(ends.size(), size_t(4));
    for (const auto& [slot, k] : ends) CHECK_EQ(k, ends.begin()->second);
    for (uint32_t i = 0; i < 4; ++i) same_as_alone("pass, catching up", {P(250 + i, 6145), 4, {}}, o[i], 16384);
  }
  {   // snapshot points (the engine's cut, here every 1000 positions): no chunk crosses one
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.cut = 1000;
    eng.pass = 2048;
    Scheduler s(eng, opts());
    Out a, b, c;
    CHECK(s.submit(make({P(221, 3100), 4, {}}, a, eng)) != nullptr);
    CHECK(s.submit(make({P(222, 2900), 4, {}}, b, eng)) != nullptr);
    CHECK(s.submit(make({P(223, 700), 4, {}}, c, eng)) != nullptr);
    drain(s);
    std::map<uint32_t, uint32_t> at;
    for (const auto& call : pass_calls(eng))
      for (const auto& [slot, n] : call) {
        CHECK_EQ(at[slot] / 1000, (at[slot] + n - 1) / 1000);   // inside one 1000-position span
        at[slot] += n;
      }
    same_as_alone("pass, snapshot points A", {P(221, 3100), 4, {}}, a, 8192);
    same_as_alone("pass, snapshot points B", {P(222, 2900), 4, {}}, b, 8192);
  }
  {   // split-last: the replay after the pass, in the same call
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 1 << 24, alloc);
    Scheduler s(eng, opts(), &cache);
    Out a, b;
    SchedRequest ra = make({P(231, 11), 6, {}}, a, eng);
    ra.split_last = true;
    CHECK(s.submit(std::move(ra)) != nullptr);
    CHECK(s.submit(make({P(232, 3000), 6, {}}, b, eng)) != nullptr);
    drain(s);
    // slot 0: its prompt to len - 1, then its last id as the call's last chunk (the replay after the pass's runs)
    std::vector<uint32_t> a_chunks;
    bool replay_last = false;
    for (const auto& call : pass_calls(eng))
      for (size_t i = 0; i < call.size(); ++i)
        if (call[i].first == 0) {
          a_chunks.push_back(call[i].second);
          if (a_chunks.size() == 2) replay_last = i + 1 == call.size();
        }
    for (const auto& e : eng.events) replay_last = replay_last || e == "replay 0:1";   // alone in its call
    CHECK(a_chunks == std::vector<uint32_t>({10, 1}) && replay_last);
    same_as_alone("pass, split-last", {P(231, 11), 6, {}}, a, 8192);
    same_as_alone("pass, beside split-last", {P(232, 3000), 6, {}}, b, 8192);
  }
  {   // a request whose pages the pool cannot give sits out the call; the others go on
    struct Refuse : MockBatchEngine {
      using MockBatchEngine::MockBatchEngine;
      uint32_t refuse = UINT32_MAX, times = 0;
      bool take_pages(uint32_t i, uint32_t upto) override {
        if (i == refuse && times > 0) {
          --times;
          return false;
        }
        return MockBatchEngine::take_pages(i, upto);
      }
    } eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    eng.blk = 256;
    eng.pool = 64;
    Scheduler s(eng, opts());
    Out a, b;
    CHECK(s.submit(make({P(241, 3000), 4, {}}, a, eng)) != nullptr);
    CHECK(s.submit(make({P(242, 3000), 4, {}}, b, eng)) != nullptr);
    s.tick();   // grants (pages reserved) and the first pass
    eng.refuse = 1;
    eng.times = 1;
    const size_t before = pass_calls(eng).size();
    s.tick();
    const auto calls = pass_calls(eng);
    CHECK_EQ(calls.size(), before + 1);
    CHECK(calls.back() == (std::vector<std::pair<uint32_t, uint32_t>>{{0, 1024}}));   // slot 1 sat out
    drain(s);
    same_as_alone("pass, the request that sat out", {P(242, 3000), 4, {}}, b, 8192);
  }
  {   // four passes in flight (Qwen4ExpTpEngine's): eight prompts of a served burst, short completions beside long
      // tool-call conversations - every chunk starts on the 64-position grid and ends on it or at its prompt's end,
      // and a call of several runs leaves 64 rows a crossing between passes (the engine cuts a crossing run on the grid)
    MockBatchEngine eng(8, 8192);
    configure(eng);
    eng.cut = 4096;
    eng.pass = 1024;
    eng.n_passes = 4;
    Scheduler s(eng, opts());
    const uint32_t lens[8] = {45, 2100, 60, 1700, 2500, 50, 1300, 2300};
    std::vector<Out> o(8);
    for (uint32_t i = 0; i < 8; ++i) CHECK(s.submit(make({P(260 + i, lens[i]), 4, {}}, o[i], eng)) != nullptr);
    drain(s);
    std::map<uint32_t, uint32_t> at;
    for (const auto& call : pass_calls(eng)) {
      uint32_t rows = 0;
      for (const auto& [slot, n] : call) {
        CHECK_EQ(at[slot] % server::kPassRowAlign, 0U);
        at[slot] += n;
        CHECK(at[slot] % server::kPassRowAlign == 0 || at[slot] == lens[slot]);
        rows += n;
      }
      if (call.size() > 1) CHECK(rows <= 4 * 1024 - 3 * server::kPassRowAlign);
    }
    for (uint32_t i = 0; i < 8; ++i) {
      CHECK_EQ(at[i], lens[i]);
      same_as_alone("pass, four passes, a burst", {P(260 + i, lens[i]), 4, {}}, o[i], 8192);
    }
  }
  std::printf("pass packing: a request alone as today, short prompts whole, eight long ones end together, a request ahead waits for the others, no snapshot "
              "point crossed, split-last replayed, a request without pages sits out; four passes: every chunk on the "
              "64-grid, 64 rows a crossing left\n");
}

// Replica x slots with prompt passes: each card's prefilling requests share ONE pass of that card (pack_pass per
// card), the cards' passes started together; a request's ids are its alone ones.
void test_replica_pass() {
  struct TwoCards : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    uint32_t card_of(uint32_t s) override { return s / 4; }
    uint32_t card_pool_pages(uint32_t) override { return pool / 2; }
    uint32_t card_pages_free(uint32_t c) override {
      uint32_t held = 0;
      for (uint32_t s = 4 * c; s < 4 * c + 4; ++s) held += pages_held(s);
      return pool / 2 - held;
    }
  };
  TwoCards eng(8, 8192);
  eng.overlap = true;
  eng.cut = 2048;
  eng.pass = 2048;
  eng.pool = 8 * eng.maxlen / eng.blk;
  Scheduler s(eng, opts());
  std::vector<Out> outs(4);
  std::vector<Spec> specs;
  for (uint32_t i = 0; i < 4; ++i) {
    specs.push_back({P(160 + i, 3000), 6, {}});
    CHECK(s.submit(make(specs[i], outs[i], eng)) != nullptr);
  }
  s.tick();
  // the first begin: both cards' passes, two requests each at 1,024 rows
  std::vector<std::string> first;
  for (const auto& e : eng.events)
    if (e == "begin" || e.rfind("prefill", 0) == 0) first.push_back(e);
  CHECK(first.size() == 5 && first[0] == "begin");
  std::map<uint32_t, uint32_t> per_card;
  for (size_t i = 1; i < first.size(); ++i) {
    const auto call = pass_calls_of(first[i]);
    CHECK(call.size() == 1 && call[0].second == 1024);
    ++per_card[eng.card_of(call[0].first)];
  }
  CHECK(per_card[0] == 2 && per_card[1] == 2);
  drain(s);
  for (uint32_t i = 0; i < 4; ++i) same_as_alone("replica pass", specs[i], outs[i], 8192);
  std::printf("replica pass: each card's two requests shared its pass (1,024 rows each), both cards together\n");
}

// Row groups (BatchEngineIface::row_cost; Qwen4-35B-A3B tp past 4 requests verifies slots 0..3 and 4..7 one group
// after the other): three earlier requests leave idle sessions on slots 0..2, X runs on slot 3, and Y, sent while X
// decodes, joins X's group on the free slot holding least there (one group a step) instead of the empty slot 4 (two
// groups: two drafts and two verifies a step). An engine without a cost table (row_cost 0) keeps the old rule: slot 4.
void test_row_groups() {
  struct RowGroups : MockBatchEngine {
    using MockBatchEngine::MockBatchEngine;
    bool table = true;
    double row_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) override {
      if (!table) return 0;
      std::set<uint32_t> groups;
      for (uint32_t s : slots) groups.insert(s / 4);
      double c = double(groups.size());
      for (uint32_t k : ks) c += 0.1 * k;
      return c;
    }
  };
  for (const bool table : {true, false}) {
    RowGroups eng(8, 2048);
    eng.table = table;
    eng.blk = 16;
    eng.pool = 8 * 2048 / 16;
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
    Scheduler s(eng, opts(), &cache);
    std::vector<Spec> earlier;
    for (uint32_t i = 0; i < 3; ++i) {
      earlier.push_back({P(150 + i, 100 + 20 * i), 4, {}});
      Out o;
      CHECK(s.submit(make(earlier[i], o, eng)) != nullptr);
      drain(s);
      CHECK_EQ(uint32_t(o.fin.slot), i);
    }
    const Spec x{P(160, 40), 64, {}}, y{P(161, 40), 8, {}};
    Out ox, oy;
    CHECK(s.submit(make(x, ox, eng)) != nullptr);
    long n = 0;
    while (ox.ids.empty() && n++ < 100000) s.tick();
    CHECK(!ox.ids.empty() && ox.done_calls == 0);
    CHECK(s.submit(make(y, oy, eng)) != nullptr);
    drain(s);
    CHECK_EQ(uint32_t(ox.fin.slot), 3u);
    CHECK_EQ(uint32_t(oy.fin.slot), table ? 0u : 4u);   // slot 0 holds the least of slots 0..2
    same_as_alone("row groups, X", x, ox, 2048);
    same_as_alone("row groups, Y", y, oy, 2048);
  }
  std::printf("row groups: a request sent while another decodes joins its row group (row_cost); without a cost table "
              "the slot holding least as before\n");
}

// The stall budget (server/stall_budget.h): PassCost fits fixed + rows x per row to the measured calls and gives the
// rows within a budget on the 64-grid, never below the rows whose time equals the fixed time; nothing measured, no
// cut. In the scheduler (pack_pass), a prompt that arrives while another request decodes takes only those rows a
// call, so the decoding request waits at most the budget a step once the cost is known (its first call under load
// is cut by a fit of the one call measured before: a proportional cost); every cut ends on the 64-position grid; the
// ids are the request's alone; without the budget the call takes the whole pass. A prompt with nothing decoding is
// not cut.
void test_stall_budget() {
  {
    server::PassCost c;
    CHECK(!c.known());
    CHECK_EQ(c.rows_within(100), UINT32_MAX);
    c.add(1000, 120);   // one call: all of it per row
    CHECK_NEAR(c.fixed_ms(), 0, 1e-9);
    CHECK_NEAR(c.row_ms(), 0.12, 1e-9);
    CHECK_EQ(c.rows_within(100), 832u);   // 833 rows, on the grid
    c.add(384, 58.4);   // a second width: the line through both, 20 ms + 0.1 ms a row
    CHECK_NEAR(c.fixed_ms(), 20, 1e-6);
    CHECK_NEAR(c.row_ms(), 0.1, 1e-9);
    CHECK_EQ(c.rows_within(50), 256u);    // 300 rows
    CHECK_EQ(c.rows_within(10), 256u);    // the floor: 200 rows cost the fixed 20 ms, up to the grid
    CHECK_EQ(c.rows_within(1000), 9792u);
    for (int i = 0; i < 20; ++i) c.add(256, 45.6);   // the same width again and again: the fit holds
    CHECK_NEAR(c.fixed_ms(), 20, 1e-6);
    CHECK_NEAR(c.row_ms(), 0.1, 1e-9);
  }
  const auto run = [](double stall_ms, Out& a, Out& b, MockBatchEngine& eng) {
    eng.cut = 2048;
    eng.pass = 2048;
    eng.step_cost = 0.01;       // seconds: a 10 ms step
    eng.prefill_rate = 10000;   // 0.1 ms a row
    eng.prefill_fixed = 0.02;   // 20 ms a call
    SchedulerOptions o = opts();
    o.clock = [&eng] { return eng.clock; };
    o.stall_ms = stall_ms;
    Scheduler s(eng, o);
    CHECK(s.submit(make({P(301, 1000), 300, {}}, a, eng)) != nullptr);
    while (a.ids.empty()) s.tick();   // A decodes: its one call measured (1000 rows, 120 ms)
    const size_t calls = pass_calls(eng).size();
    CHECK(s.submit(make({P(302, 4000), 4, {}}, b, eng)) != nullptr);
    drain(s);
    return calls;
  };
  // A's waits longer than a step and the budget (a gap between two of its ids: a step and the call before it)
  const auto long_gaps = [](const Out& a) {
    uint32_t n = 0;
    for (size_t i = 1; i < a.t.size(); ++i) n += a.t[i] - a.t[i - 1] > 0.01 + 0.05 + 1e-9;
    return n;
  };
  {
    MockBatchEngine eng(2, 8192);
    configure(eng);
    Out a, b;
    const size_t before = run(50, a, b, eng);
    const auto calls = pass_calls(eng);
    uint32_t at = 0;
    for (size_t k = before; k < calls.size(); ++k) {
      CHECK_EQ(calls[k].size(), size_t(1));
      const uint32_t n = calls[k][0].second;
      at += n;
      CHECK(at == 4000 || at % 64 == 0);           // every cut on the grid
      if (k == before) CHECK_EQ(n, 384u);          // 50 ms at A's 0.12 ms a row: 416 rows
      // the fit: 20 ms + 0.1 ms a row; 4 x the 20 ms fixed cost (80 ms) is over the 50 ms budget: 600 rows
      if (k == before + 1) CHECK_EQ(n, 576u);
      CHECK(n <= 576u);
    }
    CHECK_EQ(at, 4000u);
    for (size_t i = 1; i < a.t.size(); ++i) CHECK(a.t[i] - a.t[i - 1] <= 0.01 + 0.08 + 1e-9);   // a step and 80 ms
    same_as_alone("stall budget, A decoding", {P(301, 1000), 300, {}}, a, 8192);
    same_as_alone("stall budget, B beside it", {P(302, 4000), 4, {}}, b, 8192);
  }
  {   // an engine floor above the budget's rows (Qwen3.8 l0-int8's 704): a cut takes 704 rows, or its whole cut to the
      // engine's chunk end (2048, 4000) where 704 would leave fewer than 704 before it: 704, 1344, 704, 1248
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.min_pass = 704;
    Out a, b;
    const size_t before = run(50, a, b, eng);
    const auto calls = pass_calls(eng);
    std::vector<uint32_t> ns;
    uint32_t at = 0;
    for (size_t k = before; k < calls.size(); ++k) {
      ns.push_back(calls[k][0].second);
      at += ns.back();
    }
    CHECK(ns == std::vector<uint32_t>({704, 1344, 704, 1248}));
    CHECK_EQ(at, 4000u);
    same_as_alone("stall budget at the engine's floor, B", {P(302, 4000), 4, {}}, b, 8192);
  }
  {   // two passes in flight (tp): a cut call runs as two halves on the grid, the first rounded up; a call whose second
      // half would be under a minimum run (192) stays one pass; the ids as alone
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.n_passes = 2;
    Out a, b;
    const size_t before = run(50, a, b, eng);
    const auto calls = pass_calls(eng);
    CHECK_EQ(eng.pass_caps.size(), calls.size());
    uint32_t halves = 0;
    for (size_t k = before; k < calls.size(); ++k) {
      const uint32_t n = calls[k][0].second, first = (n + 127) / 128 * 64;
      CHECK_EQ(eng.pass_caps[k], n - first >= 192 ? first : 0u);
      halves += eng.pass_caps[k] != 0;
    }
    CHECK(halves > 0);
    CHECK_EQ(eng.pass_caps[before], 192u);   // B's first call: 384 rows, 192 + 192
    same_as_alone("stall budget on two passes, B", {P(302, 4000), 4, {}}, b, 8192);
  }
  // A cut call's budget is at least kStallFixedFactor (4) x the fitted fixed cost: a 130 ms fixed cost cuts at ~520 ms
  // of rows, a 20 ms one at the 200 ms budget. A's call (1000 rows) and B's first (one point: all per row) fit the line;
  // B's second call is the one checked.
  for (const auto& [fixed, second] : {std::pair{0.13, 3840u}, std::pair{0.02, 1792u}}) {
    MockBatchEngine eng(2, 32768);
    configure(eng);
    eng.cut = 8192;
    eng.pass = 8192;
    eng.step_cost = 0.01;
    eng.prefill_rate = 10000;   // 0.1 ms a row
    eng.prefill_fixed = fixed;
    SchedulerOptions o = opts();
    o.clock = [&eng] { return eng.clock; };
    o.stall_ms = 200;
    Scheduler s(eng, o);
    Out a, b;
    CHECK(s.submit(make({P(305, 1000), 400, {}}, a, eng)) != nullptr);
    while (a.ids.empty()) s.tick();
    const size_t before = pass_calls(eng).size();
    CHECK(s.submit(make({P(306, 16000), 4, {}}, b, eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK(calls.size() > before + 2);
    CHECK_EQ(calls[before][0].second, fixed > 0.1 ? 832u : 1664u);   // 200 ms at A's all-per-row 0.23 / 0.12 ms
    CHECK_EQ(calls[before + 1][0].second, second);   // (520 - 130) / 0.1 = 3900; (200 - 20) / 0.1 = 1800
    same_as_alone("stall budget at 4 x the fixed cost, B", {P(306, 16000), 4, {}}, b, 32768);
  }
  {   // no budget: B's calls take the whole pass, A waits 225 ms and 215 ms for them
    MockBatchEngine eng(2, 8192);
    configure(eng);
    Out a, b;
    const size_t before = run(0, a, b, eng);
    const auto calls = pass_calls(eng);
    CHECK_EQ(calls.size(), before + 2);
    CHECK_EQ(calls[before][0].second, 2048u);
    CHECK_EQ(long_gaps(a), 2u);
    for (uint32_t cap : eng.pass_caps) CHECK_EQ(cap, 0u);   // nothing cut: as pass_rows() fills them
    same_as_alone("no stall budget, B", {P(302, 4000), 4, {}}, b, 8192);
  }
  {   // nothing decoding: a prompt alone is not cut, after the cost is known
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    eng.step_cost = 0.01;
    eng.prefill_rate = 10000;
    eng.prefill_fixed = 0.02;
    SchedulerOptions o = opts();
    o.clock = [&eng] { return eng.clock; };
    o.stall_ms = 50;
    Scheduler s(eng, o);
    Out a, b;
    CHECK(s.submit(make({P(303, 1000), 2, {}}, a, eng)) != nullptr);
    drain(s);
    CHECK(s.submit(make({P(304, 4000), 2, {}}, b, eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK_EQ(calls.size(), size_t(3));
    CHECK_EQ(calls[1][0].second, 2048u);
    CHECK_EQ(calls[2][0].second, 1952u);
  }
  std::printf("stall budget: a prompt beside a decoding request takes the rows within the budget a call, on the "
              "64-grid; the decoding request waits at most the budget a step once the cost is known; ids as alone\n");
}

void test_layer_sliced_prefill() {
  // 1. layer_sliced() bypasses rows_beside chunk-shrinking in pack_pass(), runs decode_round() mid-prefill,
  //    and bounds decode inter-token gaps.
  {
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    eng.sliced = true;
    eng.yield_slices = 4;
    eng.step_cost = 0.01;
    eng.prefill_rate = 10000;
    eng.prefill_fixed = 0.02;
    SchedulerOptions o = opts();
    o.clock = [&eng] { return eng.clock; };
    o.stall_ms = 50;
    Scheduler s(eng, o);
    Out a, b;
    CHECK(s.submit(make({P(311, 1000), 12, {}}, a, eng)) != nullptr);
    while (a.ids.empty()) s.tick();
    const size_t before = pass_calls(eng).size();
    CHECK(s.submit(make({P(312, 2048), 4, {}}, b, eng)) != nullptr);
    drain(s);
    const auto calls = pass_calls(eng);
    CHECK_EQ(calls.size(), before + 1);
    CHECK_EQ(calls[before][0].second, 2048u);
    CHECK(eng.yields_run > 0);
    for (size_t i = 1; i < a.t.size(); ++i) CHECK(a.t[i] - a.t[i - 1] < 0.08);
    same_as_alone("layer-sliced, A decoding", {P(311, 1000), 12, {}}, a, 8192);
    same_as_alone("layer-sliced, B injected", {P(312, 2048), 4, {}}, b, 8192);
  }
  // Four decode steps per slice: six remaining tokens finish on the second yield, before the next prompt.
  {
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = eng.pass = 2048;
    eng.sliced = true;
    eng.yield_slices = 4;
    setenv("B70_DECODE_PER_SLICE", "4", 1);
    Scheduler s(eng, opts());
    unsetenv("B70_DECODE_PER_SLICE");
    Out a, b;
    CHECK(s.submit(make({P(311, 1000), 7, {}}, a, eng)) != nullptr);
    while (a.ids.empty()) s.tick();
    CHECK(s.submit(make({P(312, 2048), 4, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(eng.yields_run, 2u);
    CHECK(a.t.back() < b.t.front());
    same_as_alone("multiple decode rounds", {P(311, 1000), 7, {}}, a, 8192);
    same_as_alone("prefill beside multiple rounds", {P(312, 2048), 4, {}}, b, 8192);
  }
  // 2. Early stop: when the only decoding slot finishes on the 1st yield slice, later slices skip yielding.
  {
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    eng.sliced = true;
    eng.yield_slices = 4;
    eng.step_cost = 0.01;
    eng.prefill_rate = 10000;
    eng.prefill_fixed = 0.02;
    SchedulerOptions o = opts();
    o.clock = [&eng] { return eng.clock; };
    Scheduler s(eng, o);
    Out a, b;
    CHECK(s.submit(make({P(313, 256), 2, {}}, a, eng)) != nullptr);
    while (a.ids.size() < 1) s.tick();
    CHECK(s.submit(make({P(314, 2048), 4, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(eng.yields_run, 1u);
    same_as_alone("layer-sliced early stop, A", {P(313, 256), 2, {}}, a, 8192);
    same_as_alone("layer-sliced early stop, B", {P(314, 2048), 4, {}}, b, 8192);
  }
  // 3. Elastic KV pool: a decoding slot needing a new borrowed segment during in_prefill_yield defers cleanly
  //    (zero borrows or give_backs during yield, never pauses or ends early) and borrows once prefill ends.
  {
    MockBatchEngine eng(2, 1024);
    configure(eng);
    eng.blk = 4;
    eng.pool = 3;
    eng.seg = 2;
    eng.segments = 2;
    eng.cut = 64;
    eng.pass = 64;
    eng.sliced = true;
    eng.yield_slices = 2;
    Scheduler s(eng, opts());
    Out a, b;
    CHECK(s.submit(make({P(315, 7), 6, {}}, a, eng)) != nullptr);
    while (a.ids.size() < 1) s.tick();
    CHECK(s.submit(make({P(316, 4), 2, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(eng.yield_borrows, 0u);
    CHECK_EQ(eng.yield_give_backs, 0u);
    CHECK_EQ(a.fin.reason, Finish::Length);
    CHECK_EQ(a.ids.size(), size_t(6));
    CHECK_EQ(b.fin.reason, Finish::Length);
    CHECK(eng.borrows >= 1u);
    same_as_alone("layer-sliced pool defer, A", {P(315, 7), 6, {}}, a, 1024);
    same_as_alone("layer-sliced pool defer, B", {P(316, 4), 2, {}}, b, 1024);
  }
  // 4. Forced tokens triggered during a prefill yield are not skipped: slot pauses further yield steps and
  //    replays its forced sequence right after prefill finishes.
  {
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    eng.sliced = true;
    eng.yield_slices = 4;
    Scheduler s(eng, opts());
    Out a, b;
    bool fired = false;
    bool took = false;
    SchedRequest ra = make({P(317, 128), 6, {}}, a, eng);
    ra.force_due = [&] { return a.ids.size() >= 2 && !fired; };
    ra.take_forced = [&](uint32_t) -> std::vector<uint32_t> {
      fired = true;
      took = true;
      return {1001, 1002};
    };
    CHECK(s.submit(std::move(ra)) != nullptr);
    while (a.ids.size() < 1) s.tick();
    CHECK(s.submit(make({P(318, 2048), 2, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK(took);
    CHECK_EQ(eng.yields_run, 1u);   // slot A hit pending_force on slice 1 -> no more yield steps
    CHECK(a.ids.size() == 6);
    CHECK_EQ(a.ids[2], 1001u);
    CHECK_EQ(a.ids[3], 1002u);
  }
  // 5. A slot cancelled while a prefill is yielding stops immediately on the next yield instead of stepping.
  {
    MockBatchEngine eng(2, 8192);
    configure(eng);
    eng.cut = 2048;
    eng.pass = 2048;
    eng.sliced = true;
    eng.yield_slices = 4;
    Scheduler s(eng, opts());
    Out a, b;
    std::shared_ptr<server::Job> ja;
    SchedRequest ra = make({P(319, 128), 20, {}}, a, eng);
    ra.force_due = [&] { return a.ids.size() == 2; };
    ra.take_forced = [](uint32_t) -> std::vector<uint32_t> {
      CHECK(false);   // cancellation supersedes the deferred force
      return {};
    };
    auto orig_tok = ra.on_token;
    ra.on_token = [&, orig_tok](uint32_t id) {
      const bool ok = orig_tok(id);
      if (a.ids.size() == 2 && ja) s.cancel(ja);
      return ok;
    };
    ja = s.submit(std::move(ra));
    CHECK(ja != nullptr);
    while (a.ids.size() < 1) s.tick();
    CHECK(s.submit(make({P(320, 2048), 2, {}}, b, eng)) != nullptr);
    drain(s);
    CHECK_EQ(a.fin.reason, Finish::Cancelled);
    CHECK_EQ(a.ids.size(), size_t(2));   // cancelled after 2nd token, did not keep stepping through yields
    CHECK_EQ(eng.yields_run, 1u);
  }
  std::printf("layer-sliced prefill: full pass width kept, mid-prefill decode yields, early clear, pool borrow deferred, pending force & cancel safe\n");
}

void test_prefix_hint_snap() {
  // qwen4_prompt reports the exact piece boundary after a leading system prompt or penultimate turn.
  {
    const nlohmann::ordered_json msgs = nlohmann::ordered_json::array({
        {{"role", "system"}, {"content", "Shared specification"}},
        {{"role", "user"}, {"content", "Question A"}},
    });
    size_t piece_end = 0;
    const auto pieces = server::qwen4_prompt(msgs, nlohmann::ordered_json::array(), {.effort = "off"}, nullptr,
                                             nullptr, &piece_end);
    CHECK(piece_end > 0 && piece_end < pieces.size());
    std::string prefix_text;
    for (size_t i = 0; i < piece_end; ++i) prefix_text += pieces[i].text;
    CHECK(prefix_text.find("Shared specification") != std::string::npos);
    CHECK(prefix_text.find("Question A") == std::string::npos);
  }
  // pass_snaps() engine: prompt A (3208 ids) with prefix_hint=3182 captures mid-chunk snapshot at 3136 alongside
  // 3200 in one pass, so prompt B (3206 ids sharing 3182 ids) immediately restores 3136 on first reuse instead of 2048.
  for (bool pass_snaps : {true, false}) {
    MockBatchEngine eng(4, 8192);
    configure(eng);
    eng.blk = 2048;
    eng.cut = 2048;
    eng.pass = 2048;
    eng.grid = 64;
    eng.snaps = pass_snaps;
    MallocAlloc alloc;
    server::PrefixSlots cache(eng, 32 << 20, alloc);
    Scheduler s(eng, opts(), &cache);
    const std::vector<uint32_t> pa = P(311, 3208);
    std::vector<uint32_t> pb(pa.begin(), pa.begin() + 3182);
    const std::vector<uint32_t> suffix = P(999, 24);
    pb.insert(pb.end(), suffix.begin(), suffix.end());

    Out sa;
    auto ra = make({pa, 2, {}}, sa, eng);
    ra.prefix_hint = 3182;
    s.submit(std::move(ra));
    drain(s);
    CHECK_EQ(sa.done_calls, 1);
    CHECK_EQ(sa.fin.cached_tokens, 0u);

    Out sb;
    auto rb = make({pb, 2, {}}, sb, eng);
    rb.prefix_hint = 3182;
    s.submit(std::move(rb));
    drain(s);
    CHECK_EQ(sb.done_calls, 1);
    CHECK_EQ(sb.fin.cached_tokens, 3136u);
  }
  std::printf("prefix_hint_snap: system/turn boundary checkpointing works with and without pass_snaps\n");
}

int main() {
  test_prompt_kv();
  test_recompute_answers();
  test_batch_independence();
  test_per_row_stops();
  test_ends_after_every_truncate();
  test_disconnect();
  test_cancel_all();
  test_queue_and_plan_at_grant();
  test_batched_admission();
  test_fairness();
  test_eos_rules_and_errors();
  test_kv_form();
  test_slot_lengths();
  test_split_last();
  test_disk_restart();
  test_lookup_per_request();
  test_slot_failure();
  test_prefill_cut_and_overlap();
  test_parallel_prefill();
  test_callback_throws();
  test_first_id_peek();
  test_first_id_peek(true);
  test_step_k_without_lookup();
  test_batched_admission(true);
  test_slot_lengths_pool();
  test_pool_long_beside_short();
  test_pool_evicts_idle();
  test_pool_shared_first_id();
  test_pool_given_up_session_holds_nothing();
  test_pool_pauses_newest();
  test_pool_borrows();
  test_pool_shared_pages();
  test_pool_full();
  test_replica_spread();
  test_pool_group_spread();
  test_pool_group_spill();
  test_pairs_affinity_and_pages();
  test_pairs_eviction_isolation();
  test_pairs_queue();
  test_replica_busy_card();
  test_replica_stepping_cards();
  test_pass_packing();
  test_pass_burst_hold();
  test_pass_snap();
  test_pass_sub_block_snaps();
  test_replica_busy_card(true);
  test_replica_pass();
  test_row_groups();
  test_stall_budget();
  test_layer_sliced_prefill();
  test_prefix_hint_snap();
  std::printf("scheduler_test: all cases passed\n");
  return 0;
}
