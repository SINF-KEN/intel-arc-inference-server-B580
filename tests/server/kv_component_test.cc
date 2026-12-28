// The shared KV memory as one component, host only: the scheduler, the prefix cache per slot and the page pool of
// the mock batched engine (tests/server/mock.h) under random sequences of requests.
//
// A sequence mixes new chats, chats that begin as another does (a common start of several pages), next turns, a
// turn that rewrites its history, the same prompt again and cancellations, on a pool too small for all of them, with
// and without pages borrowed in segments, plain steps and drafts, a store that holds everything and one that holds
// little. After every tick:
//   - a page's count is the number of requests' tables that hold it, and no page number lies outside the pool;
//   - a request's position lies on the pages it holds;
//   - the store uses no more than its budget;
// and at the end of a sequence:
//   - every request ended once, none with an error;
//   - a request that ended by its own rules has the ids it gets alone on an engine of one request; one the pool cut
//     short, or a cancelled one, has a start of them;
//   - with nothing running and nothing waiting, the borrowed segments are back once one more request has ended;
//   - the scheduler and the store gone, no host memory is left.
// The mock throws at a write to a position on no page or into a shared page, which ends that request with an error.
//
// Two cases built by hand follow the sequences: a request whose only free slot holds an idle session whose pages are
// mostly shared with a running chat, once sharing nothing with that session (the admission gives the session up and
// counts what came back) and once beginning as it does (the grant cuts the session, finds too few pages and puts the
// request back). The request waits and ends with its ids, its slot is not emptied again every tick, and the request
// behind it ends too. A third: its client leaves once it was put back. A fourth: a paused request and a slot whose
// session is a start of its ids.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "check.h"
#include "server/mock.h"
#include "server/scheduler.h"

namespace {

using server::Finish;
using server::SchedRequest;
using server::Scheduler;
using server::SchedulerOptions;

struct CountingAlloc : server::HostAlloc {
  std::map<void*, size_t> live;
  void* alloc(size_t n) override {
    void* p = std::malloc(n == 0 ? 1 : n);
    live[p] = n;
    return p;
  }
  void free(void* p, size_t n) override {
    CHECK(live.count(p) == 1);
    CHECK_EQ(live[p], n);
    live.erase(p);
    std::free(p);
  }
};

struct Out {
  std::vector<uint32_t> ids;
  Finish fin;
  int done_calls = 0;
  bool token_after_done = false;
};

struct Spec {
  std::vector<uint32_t> prompt;
  uint32_t max_tokens = 16;
};

SchedRequest make(const Spec& spec, Out& out) {
  SchedRequest r;
  r.prompt = spec.prompt;
  r.max_tokens = spec.max_tokens;
  r.on_token = [&out](uint32_t id) {
    if (out.done_calls != 0) out.token_after_done = true;
    out.ids.push_back(id);
    return true;
  };
  r.on_done = [&out](const Finish& f) {
    out.fin = f;
    ++out.done_calls;
  };
  return r;
}

SchedulerOptions opts() {
  SchedulerOptions o;
  o.chunk = 512;
  o.eos_ids = {248046};
  return o;
}

void tick(Scheduler& s) {
  try {
    s.tick();
  } catch (const std::exception& e) {
    std::fprintf(stderr, "kv_component_test: a tick threw: %s\n", e.what());
    std::exit(1);
  }
}

void drain(Scheduler& s) {
  long n = 0;
  while ((s.waiting() != 0 || s.active() != 0) && n++ < 2000000) tick(s);
  CHECK(s.waiting() == 0 && s.active() == 0);
}

// The request alone on an engine of one request, no store and no pool.
Out alone(const Spec& spec, uint32_t maxlen) {
  MockBatchEngine eng(1, maxlen);
  Scheduler s(eng, opts());
  Out out;
  CHECK(s.submit(make(spec, out)) != nullptr);
  drain(s);
  CHECK_EQ(out.done_calls, 1);
  return out;
}

bool starts_with(const std::vector<uint32_t>& whole, const std::vector<uint32_t>& start) {
  return start.size() <= whole.size() && std::equal(start.begin(), start.end(), whole.begin());
}

// The pool's tables and counts, and each request's position against its pages.
void check_pages(MockBatchEngine& eng) {
  std::map<uint32_t, uint32_t> held;
  for (uint32_t i = 0; i < eng.slot.size(); ++i) {
    const auto t = eng.tab.find(i);
    const size_t pages = t == eng.tab.end() ? 0 : t->second.size();
    if (t != eng.tab.end())
      for (const uint32_t p : t->second) {
        CHECK(p < eng.kv_pool_pages());
        ++held[p];
      }
    CHECK(size_t{eng.slot[i].p} <= pages * eng.blk);
  }
  for (const auto& [page, n] : eng.refs) {
    const auto h = held.find(page);
    CHECK_EQ(n, h == held.end() ? 0u : h->second);
  }
  for (const auto& [page, n] : held) {
    const auto r = eng.refs.find(page);
    CHECK(r != eng.refs.end() && r->second == n);
  }
  CHECK(held.size() <= eng.kv_pool_pages());
}

struct Sent {
  Spec spec;
  std::unique_ptr<Out> out = std::make_unique<Out>();
  std::shared_ptr<server::Job> job;
  bool cancelled = false;
};

// One random sequence.
void sequence(uint32_t seed) {
  std::mt19937 rng(seed);
  const auto pick = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
  // one request may grow to the whole pool and no further, as the servers plan it
  const uint32_t slots = pick(2, 5), blk = 64, pool = pick(16, 64), maxlen = std::min(4096u, pool * blk);
  CountingAlloc alloc;
  {
    MockBatchEngine eng(slots, maxlen);
    eng.blk = blk;
    eng.cut = 128;   // chunks end every 128 ids, the store's snapshots with them
    eng.pool = pool;
    eng.peek = pick(0, 1) != 0;
    eng.spec = pick(0, 1) != 0 ? 2 : 0;
    eng.keeps = pick(0, 3) != 0;
    if (pick(0, 2) == 0) {   // the pool grows by segments
      eng.seg = pick(1, 4);
      eng.segments = pick(1, 4);
    }
    const size_t budget = pick(0, 2) == 0 ? size_t(pick(2, 40)) * 1024 : size_t(1) << 24;
    server::PrefixSlots cache(eng, budget, alloc);
    Scheduler s(eng, opts(), &cache);
    std::vector<Sent> sent;
    // two starts that chats share: 300 ids, more than four pages
    std::vector<std::vector<uint32_t>> starts(2);
    for (uint32_t f = 0; f < 2; ++f)
      for (uint32_t i = 0; i < 300; ++i) starts[f].push_back(20000 + 1000 * f + i);
    uint32_t fresh = 30000;
    const auto tail = [&](std::vector<uint32_t>& p, uint32_t n) {
      for (uint32_t i = 0; i < n; ++i) p.push_back(fresh++);
    };
    const auto submit = [&](Spec spec) {
      if (spec.prompt.empty() || spec.prompt.size() + 1 > maxlen) return;
      Sent x;
      x.spec = std::move(spec);
      x.job = s.submit(make(x.spec, *x.out));
      if (x.job) sent.push_back(std::move(x));   // null: the queue is full
    };
    const auto after_tick = [&] {
      check_pages(eng);
      CHECK(cache.cache().bytes_used() <= cache.cache().budget());
      CHECK(s.active() <= slots);
    };
    for (int step = 0; step < 260; ++step) {
      const uint32_t what = pick(0, 99);
      if (what < 45) {
        for (uint32_t n = pick(1, 24); n-- > 0;) {
          tick(s);
          after_tick();
        }
      } else if (what < 60) {   // a new chat: on a shared start, or its own
        Spec x;
        if (pick(0, 3) != 0) x.prompt = starts[pick(0, 1)];
        tail(x.prompt, pick(1, 500));
        x.max_tokens = pick(1, 260);
        submit(std::move(x));
      } else if (what < 90) {   // an earlier chat that ended goes on
        std::vector<size_t> ended;
        for (size_t i = 0; i < sent.size(); ++i)
          if (sent[i].out->done_calls == 1 && sent[i].out->fin.reason != Finish::Error) ended.push_back(i);
        if (ended.empty()) continue;
        const Sent& old = sent[ended[pick(0, uint32_t(ended.size()) - 1)]];
        Spec x;
        x.prompt = old.spec.prompt;
        switch (pick(0, 3)) {
          case 0:   // the same prompt again
            break;
          case 1:   // its history rewritten from some point on
            x.prompt.resize(pick(1, uint32_t(x.prompt.size())));
            tail(x.prompt, pick(1, 120));
            break;
          default:   // the next turn: the prompt, the answer, new ids
            x.prompt.insert(x.prompt.end(), old.out->ids.begin(), old.out->ids.end());
            tail(x.prompt, pick(1, 120));
        }
        x.max_tokens = pick(1, 260);
        submit(std::move(x));
      } else if (!sent.empty()) {   // a client leaves
        Sent& x = sent[pick(0, uint32_t(sent.size()) - 1)];
        if (x.out->done_calls == 0) {
          s.cancel(x.job);
          x.cancelled = true;
        }
      }
    }
    drain(s);
    after_tick();
    // one more request ends with nothing waiting: the borrowed segments go back
    {
      Spec last;
      tail(last.prompt, 40);
      last.max_tokens = 3;
      submit(std::move(last));
      drain(s);
      after_tick();
      CHECK_EQ(eng.borrowed, 0u);
    }
    for (const Sent& x : sent) {
      const Out& o = *x.out;
      CHECK_EQ(o.done_calls, 1);
      CHECK(!o.token_after_done);
      if (o.fin.reason == Finish::Error) {
        std::fprintf(stderr, "kv_component_test: seed %u: a request of %zu ids ended with an error: %s\n", seed,
                     x.spec.prompt.size(), o.fin.error.c_str());
        std::exit(1);
      }
      const Out ref = alone(x.spec, maxlen);
      if (o.fin.reason == Finish::Cancelled) {
        CHECK(x.cancelled);
        CHECK(starts_with(ref.ids, o.ids));
        continue;
      }
      if (o.ids != ref.ids) {   // the pool cut it short: a start of its ids, ended with length
        if (!(o.fin.reason == Finish::Length && o.ids.size() < ref.ids.size() && starts_with(ref.ids, o.ids))) {
          std::fprintf(stderr, "kv_component_test: seed %u: a request of %zu ids got %zu ids, alone %zu, and they "
                               "differ\n", seed, x.spec.prompt.size(), o.ids.size(), ref.ids.size());
          std::exit(1);
        }
        continue;
      }
      CHECK_EQ(o.fin.reason, ref.fin.reason);
    }
  }
  CHECK(alloc.live.empty());   // the scheduler and the store are gone
}

// A request whose only free slot holds an idle session of 8 pages, 6 of them shared with a running chat, on a full
// pool: it waits for pages and ends with its ids; its slot is not emptied again every tick; the request behind it ends
// as well. `cut`: the request begins as the session does for two pages, so the grant cuts the session there, finds too
// few pages and puts the request back. `leaves`: its client then leaves, and it ends at once as cancelled.
void shared_pages_of_the_slot(bool cut, bool leaves = false) {
  const uint32_t maxlen = 8192;
  MockBatchEngine eng(3, maxlen);
  eng.blk = 256;
  eng.cut = 512;
  eng.pool = 21;
  CountingAlloc alloc;
  {
    server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
    Scheduler s(eng, opts(), &cache);
    const auto prompt = [](uint32_t key, uint32_t n) {
      std::vector<uint32_t> p;
      for (uint32_t i = 0; i < n; ++i) p.push_back(40000 + 1000 * key + i);
      return p;
    };
    // A runs long. C begins as A does and ends at once: its idle session holds 6 pages shared with A and 2 of its own.
    // B, unrelated, runs long. A and B then take the 6 pages that are free.
    const Spec a{prompt(1, 2000), 1300};
    Spec c{std::vector<uint32_t>(a.prompt.begin(), a.prompt.begin() + 1536), 4};
    for (uint32_t i = 0; i < 100; ++i) c.prompt.push_back(60000 + i);
    const Spec b{prompt(2, 600), 1300}, q{prompt(4, 300), 8};
    Spec r{prompt(3, 300), 8};
    if (cut) r.prompt.insert(r.prompt.begin(), a.prompt.begin(), a.prompt.begin() + 512);
    Out oa, ob, oc, orr, oq;
    CHECK(s.submit(make(a, oa)) != nullptr);
    for (int t = 0; t < 100 && oa.ids.empty(); ++t) tick(s);
    CHECK(!oa.ids.empty());
    CHECK(s.submit(make(c, oc)) != nullptr);
    for (int t = 0; t < 100 && oc.done_calls == 0; ++t) tick(s);
    CHECK_EQ(oc.done_calls, 1);
    const uint32_t sc = uint32_t(oc.fin.slot);
    CHECK_EQ(oc.fin.cached_tokens, 1536u);
    CHECK_EQ(eng.shares, 6u);
    CHECK_EQ(eng.pages_held(sc), 8u);
    CHECK(s.submit(make(b, ob)) != nullptr);
    for (int t = 0; t < 100 && ob.ids.empty(); ++t) tick(s);
    CHECK(!ob.ids.empty());
    CHECK_EQ(eng.pages_held(sc), 8u);   // B took the empty slot
    for (int t = 0; t < 4000 && eng.pages_free() != 0; ++t) tick(s);
    CHECK_EQ(eng.pages_free(), 0u);          // the pool is full,
    CHECK_EQ(eng.pages_held(sc), 8u);        // C's session still on the card,
    CHECK(oa.done_calls == 0 && ob.done_calls == 0);   // A and B running
    // R wants 3 pages (6 with the two it begins with); the only free slot is C's, and of its 8 pages 2 come back.
    const size_t events = eng.events.size();
    const auto job = s.submit(make(r, orr));
    CHECK(job != nullptr);
    CHECK(s.submit(make(q, oq)) != nullptr);
    uint32_t resets = 0, cuts = 0, waited = 0;
    size_t seen = events;
    for (; waited < 200000 && orr.ids.empty() && orr.done_calls == 0 && !(leaves && cuts != 0); ++waited) {
      tick(s);
      check_pages(eng);
      for (; seen < eng.events.size(); ++seen) {
        resets += eng.events[seen].starts_with("reset " + std::to_string(sc) + " ");
        cuts += eng.events[seen] == "keep " + std::to_string(sc) + " @512";
      }
    }
    CHECK_EQ(cuts, cut ? 1u : 0u);   // the session cut by one grant
    if (leaves) {   // put back, it waits before Q: it ends on the caller's thread
      CHECK(orr.done_calls == 0 && s.waiting() == 2);
      s.cancel(job);
      CHECK_EQ(orr.done_calls, 1);
      CHECK_EQ(orr.fin.reason, Finish::Cancelled);
      CHECK_EQ(s.waiting(), size_t(1));
    } else {
      CHECK(waited >= 8);                            // it waited for pages,
      CHECK(resets <= 3 || resets * 16 <= waited);   // its slot emptied for it a few times, not at every tick
    }
    while (s.waiting() != 0 || s.active() != 0) {
      tick(s);
      check_pages(eng);
    }
    const std::tuple<const char*, const Spec*, const Out*> all[] = {
        {"A", &a, &oa}, {"B", &b, &ob}, {"C", &c, &oc}, {"R", &r, &orr}, {"Q", &q, &oq}};
    for (const auto& [what, spec, out] : all) {
      if (out->fin.reason == Finish::Error) {
        std::fprintf(stderr, "kv_component_test: %s ended with an error: %s\n", what, out->fin.error.c_str());
        std::exit(1);
      }
      CHECK_EQ(out->done_calls, 1);
      if (out->fin.reason == Finish::Cancelled) {
        CHECK(leaves && out == &orr && out->ids.empty());
        continue;
      }
      CHECK(out->ids == alone(*spec, maxlen).ids);
    }
  }
  CHECK(alloc.live.empty());
  std::printf("kv component: a request whose slot's session shares pages with a running chat%s %s; the request "
              "behind it got its ids\n", cut ? ", cut by its grant," : "",
              leaves ? "was put back and ended when its client left" : "waited for its pages and got its ids");
}

// A paused request, its rows in host memory, and a free slot whose idle session is wholly a start of its ids, on
// pages mostly shared with a running chat: the request takes that slot only when the pool holds its rows, which stay in
// host memory while it waits; it ends with its ids.
void paused_and_a_start_of_it() {
  const uint32_t maxlen = 8192;
  MockBatchEngine eng(3, maxlen);
  eng.blk = 256;
  eng.cut = 512;
  eng.pool = 16;
  eng.peek = true;   // a paused request's next id is known: its rows go to host memory
  CountingAlloc alloc;
  {
    server::PrefixSlots cache(eng, size_t(1) << 26, alloc);
    Scheduler s(eng, opts(), &cache);
    std::vector<uint32_t> x;
    for (uint32_t i = 0; i < 1536; ++i) x.push_back(50000 + i);
    // C is the first four pages of A's prompt and 8 ids; P is C's next turn. A and P start together, cold.
    const Spec c{std::vector<uint32_t>(x.begin(), x.begin() + 1024), 8};
    Spec a{x, 1500}, p{c.prompt, 1500};
    for (uint32_t i = 0; i < 100; ++i) a.prompt.push_back(61000 + i);
    const std::vector<uint32_t> answer = alone(c, maxlen).ids;
    CHECK_EQ(answer.size(), size_t(8));
    p.prompt.insert(p.prompt.end(), answer.begin(), answer.end());
    for (uint32_t i = 0; i < 200; ++i) p.prompt.push_back(62000 + i);
    Out oa, op, oc;
    CHECK(s.submit(make(a, oa)) != nullptr);
    CHECK(s.submit(make(p, op)) != nullptr);
    // the pool fills and P, the newer, is paused
    for (int t = 0; t < 20000 && !(s.waiting() == 1 && !op.ids.empty()); ++t) {
      tick(s);
      check_pages(eng);
    }
    CHECK(s.waiting() == 1 && s.active() == 1 && oa.done_calls == 0 && op.done_calls == 0);
    // C runs beside A on A's pages and ends: its session is a start of P's ids
    const size_t events = eng.events.size();
    CHECK(s.submit(make(c, oc)) != nullptr);
    while (s.waiting() != 0 || s.active() != 0) {
      tick(s);
      check_pages(eng);
    }
    CHECK(eng.shares != 0);
    // P's state is loaded once, past its prompt (its rows from host memory), and no state after that: it is not
    // computed again from its prompt
    uint32_t resumed = 0, after = 0;
    for (size_t i = events; i < eng.events.size(); ++i) {
      const std::string& e = eng.events[i];
      if (!e.starts_with("load_state ")) continue;
      const bool past = std::stoul(e.substr(e.find('@') + 1)) > p.prompt.size();
      after = past ? 0 : after + (resumed != 0);
      resumed += past;
    }
    CHECK_EQ(resumed, 1u);
    CHECK_EQ(after, 0u);
    const std::tuple<const char*, const Spec*, const Out*> all[] = {{"A", &a, &oa}, {"P", &p, &op}, {"C", &c, &oc}};
    for (const auto& [what, spec, out] : all) {
      if (out->fin.reason == Finish::Error) {
        std::fprintf(stderr, "kv_component_test: %s ended with an error: %s\n", what, out->fin.error.c_str());
        std::exit(1);
      }
      CHECK_EQ(out->done_calls, 1);
      CHECK(out->ids == alone(*spec, maxlen).ids);
    }
  }
  CHECK(alloc.live.empty());
  std::printf("kv component: a paused request took a slot whose session is a start of its ids once the pool held its "
              "rows, which stayed in host memory until then\n");
}

}  // namespace

int main() {
  const uint32_t seeds = 60;
  for (uint32_t seed = 1; seed <= seeds; ++seed) sequence(seed);
  std::printf("kv component: %u random sequences; every request ended once, none with an error, with the ids it gets "
              "alone or a start of them; pages, positions and the store's budget held after every tick; no host memory "
              "left\n", seeds);
  for (const bool cut : {false, true}) shared_pages_of_the_slot(cut);
  shared_pages_of_the_slot(true, /*leaves=*/true);
  paused_and_a_start_of_it();
  std::printf("kv_component_test: ok\n");
  return 0;
}
