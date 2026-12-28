#pragma once
// A request that pauses in the middle of its answer writes the ids it writes without the pause: server::Scheduler::pause's
// and grant's calls on an engine with its kernels, over a pool's sequences 0 and 1.
//   - its session set aside whole (PrefixSlots::park), its pages another request's, its session put back on sequence 1
//     and its pending id through the decode step; then both requests in one step
//   - without host memory for the session: its prompt read again, its answer so far replayed through the decode step
//   - paused after a step it took with a second request, while the cards draft both requests' next round (held_draft.h);
//     then a third request ended there while the second goes on; both answers those of a request alone
// each greedy without drafts, greedy with drafts and seeded with drafts, at least 128 ids past the pause. For the greedy
// answers it also prints where one read again by the prompt pass parts from them: that pass may round a row another way.
// With drafts also left_out(): a prompt call that leaves rows out of the drafter's ring, and ring_at_point(): the ring at
// the point it is filled for. On an engine that reads on over
// its snapshot points (walks_on) also walked(). On a pool of K/V pages also kept_rows().
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "runtime/prefill_chunks.h"
#include "server/batch_engine.h"
#include "server/scheduler.h"

namespace pause_check {
using Ids = std::vector<uint32_t>;
constexpr uint32_t kBefore = 24, kPast = 132, kN = kBefore + 8 + kPast;   // 8: the run the pause falls into

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// A prompt call that leaves rows out of the drafter's ring (BatchEngineIface::Chunk::reach) leaves no row of an earlier
// position in it either: the state saved there is, byte for byte, that of a request whose ring never held one, and the
// answer written from there has the ids it has with the whole ring. Prints the rounds both take for it.
inline bool left_out(server::BatchEngineIface& e, const Ids& text, uint32_t k) {
  constexpr uint32_t kFirst = 320, kLeave = 640, kFar = 1u << 16;
  Ids prompt = text;   // a short one over again: some ids are left behind kLeave
  while (prompt.size() < kLeave + 64) prompt.insert(prompt.end(), text.begin(), text.end());
  server::Sampling s;
  s.greedy = true;
  std::mt19937_64 rng(1);
  const auto pages = [&](uint32_t upto) {
    if (e.kv_pool_pages() != 0) CHECK(e.take_pages(0, upto));
  };
  struct Run {
    std::vector<uint8_t> state;
    Ids ids;
    uint32_t rounds = 0;
  };
  // the prompt's first two calls with these reaches, the state behind them, the rest and an answer
  const auto run = [&](uint32_t reach0, uint32_t reach1) {
    Run r;
    e.reset(0);
    const uint32_t end = uint32_t(prompt.size());
    pages(end);
    const uint32_t cuts[] = {0, kFirst, kLeave, end}, reach[] = {reach0, reach1, 0};
    for (uint32_t i = 0; i < 3; ++i) {
      server::BatchEngineIface::Chunk c{0, prompt.data() + cuts[i], cuts[i + 1] - cuts[i], cuts[i + 1] == end, false, &s};
      c.reach = reach[i];
      e.prefill({c});
      if (cuts[i + 1] != kLeave) continue;
      r.state.resize(e.state_bytes());
      e.save_state(0, r.state.data());
    }
    for (; r.ids.size() < kN; ++r.rounds) {
      pages(e.pos(0) + k + 1);
      const std::vector<Ids> got = e.step_spec({{0, &s, &rng, k}});
      r.ids.insert(r.ids.end(), got[0].begin(), got[0].end());
    }
    r.ids.resize(kN);
    return r;
  };
  const Run whole = run(0, 0), never = run(kFar, kFar), before = run(0, kFar);
  const bool state = before.state == never.state, ids = never.ids == whole.ids && before.ids == whole.ids;
  std::printf("a drafter's ring without a prompt's first %u ids: %s, %s; %u ids in %u rounds, %u with the whole ring\n", kLeave,
              state ? "no row of an earlier position" : "a STALE row", ids ? "the same ids" : "OTHER ids", kN, never.rounds,
              whole.rounds);
  e.reset(0);
  return state && ids;
}

// A drafter's ring filled for the prompt's restore point alone is, there, the ring every call fills up to its own end: the
// same state byte for byte, then the same ids in each of the next kRounds rounds - with the same rows a drafter drafts the
// same at a position - and the same state behind them.
inline bool ring_at_point(server::BatchEngineIface& e, const Ids& text, uint32_t k) {
  constexpr uint32_t kIds = 3400, kRounds = 50, kStride = 1024;
  if (e.slot_max_len(0) < kIds + kRounds * (k + 1) + k + 1) {
    std::printf("a drafter's ring at the restore point: not run, %u positions a request\n", e.slot_max_len(0));
    return true;
  }
  Ids prompt;
  while (prompt.size() < kIds)
    prompt.insert(prompt.end(), text.begin(), text.begin() + std::min<size_t>(text.size(), kIds - prompt.size()));
  const uint32_t point = uint32_t(runtime::prefill_grid_point(kIds));
  server::Sampling s;
  s.greedy = true;
  std::mt19937_64 rng(1);
  const auto pages = [&](uint32_t upto) {
    if (e.kv_pool_pages() != 0) CHECK(e.take_pages(0, upto));
  };
  const auto state = [&] {
    std::vector<uint8_t> b(e.state_bytes());
    e.save_state(0, b.data());
    return b;
  };
  struct Run {
    std::vector<uint8_t> at_point, behind;
    std::vector<Ids> rounds;
  };
  const auto run = [&](uint32_t reach) {
    Run r;
    e.reset(0);
    pages(kIds);
    for (uint32_t at = 0; at < kIds; at = e.pos(0)) {
      if (at == point) r.at_point = state();
      const uint32_t left = std::min((at / kStride + 1) * kStride, at < point ? point : kIds) - at;
      const uint32_t cut = e.prefill_cut(0, at, left), n = cut ? std::min(cut, left) : left;
      server::BatchEngineIface::Chunk c{0, prompt.data() + at, n, at + n == kIds, false, &s};
      c.reach = at < point ? reach : 0;
      e.prefill({c});
    }
    while (r.rounds.size() < kRounds) {
      pages(e.pos(0) + k + 1);
      r.rounds.push_back(e.step_spec({{0, &s, &rng, k}})[0]);
    }
    r.behind = state();
    return r;
  };
  const Run every = run(0), one = run(point);
  const bool at_point = !one.at_point.empty() && one.at_point == every.at_point, behind = one.behind == every.behind;
  size_t same = 0, ids = 0;
  while (same < kRounds && one.rounds[same] == every.rounds[same]) ids += one.rounds[same++].size();
  std::printf("a drafter's ring filled for the restore point at %u alone: %s there, %s, %s after them\n", point,
              at_point ? "the same state" : "ANOTHER state",
              (same == kRounds ? "the same " + std::to_string(ids) + " ids in " + std::to_string(kRounds) + " rounds"
                               : "round " + std::to_string(same) + " PARTS, " + std::to_string(ids) + " ids behind the prompt")
                  .c_str(),
              behind ? "the same state" : "ANOTHER state");
  e.reset(0);
  return at_point && same == kRounds && behind;
}

// A prompt read in one call over its snapshot points (Chunk::walk) gives the answer it gives read cut by cut; so does one
// whose call was stopped behind its second point and went on in calls of its own, and one that starts on the other
// sequence from the state and K/V rows taken at that point while the call ran.
inline bool walked(server::BatchEngineIface& e, const Ids& text, uint32_t k) {
  const uint32_t block = e.block();
  const uint32_t n = std::min<uint32_t>(e.slot_max_len(0) - kN - 64, 9 * block + 300);
  if (n < 4 * block + 300) {
    std::printf("a prompt in one call over its snapshot points: not run, %u positions a request\n", e.slot_max_len(0));
    return true;
  }
  Ids prompt;
  while (prompt.size() < n) prompt.insert(prompt.end(), text.begin(), text.begin() + std::min<size_t>(text.size(), n - prompt.size()));
  server::Sampling s;
  s.greedy = true;
  std::mt19937_64 rng(1);
  e.set_hooked(true);
  const auto pages = [&](uint32_t slot, uint32_t upto) {
    if (e.kv_pool_pages() != 0) CHECK(e.take_pages(slot, upto));
  };
  const auto cuts = [&](uint32_t slot) {   // from the request's position on, a call a cut
    pages(slot, n);
    for (uint32_t at = e.pos(slot); at < n; at = e.pos(slot)) {
      const uint32_t c = std::min(n - at, e.prefill_cut(slot, at, n - at));
      e.prefill({{slot, prompt.data() + at, c, at + c == n, false, &s}});
    }
  };
  const auto answer = [&](uint32_t slot) {
    Ids ids;
    while (ids.size() < kN) {
      pages(slot, e.pos(slot) + k + 1);
      const std::vector<Ids> got = e.step_spec({{slot, &s, &rng, k}});
      ids.insert(ids.end(), got[0].begin(), got[0].end());
    }
    ids.resize(kN);
    return ids;
  };
  e.reset(0);
  cuts(0);
  const Ids want = answer(0);

  std::vector<uint32_t> points;
  std::vector<uint8_t> state(e.state_bytes()), kv;
  const auto walk = [&](size_t stop_behind) {   // 0: to the end
    points.clear();
    runtime::PromptWalk w;
    w.rows = e.prefill_cut(0, 0, UINT32_MAX / 2);
    w.at = [&](uint32_t at) {
      points.push_back(at);
      if (points.size() != 2) return;
      kv.resize(e.kv_bytes(at));
      e.save_state(0, state.data());
      e.save_kv(0, 0, at, kv.data());
    };
    w.stop = [&] { return stop_behind != 0 && points.size() >= stop_behind; };
    e.reset(0);
    pages(0, n);
    server::BatchEngineIface::Chunk c{0, prompt.data(), n, true, false, &s};
    c.cut_end = n;
    c.reach = uint32_t(runtime::restore_grid_point(n, e.restore_grid()));
    c.walk = &w;
    e.prefill({c});
  };
  walk(0);
  CHECK_EQ(e.pos(0), n);
  CHECK(points.size() >= 4);
  const bool one = answer(0) == want;
  const uint32_t at = points[1];
  e.reset(0);
  e.reset(1);
  pages(1, n);
  e.load_state(1, state.data(), at);
  e.load_kv(1, 0, at, kv.data());
  cuts(1);
  const bool from = answer(1) == want;
  e.reset(1);
  walk(2);
  const uint32_t ended = e.pos(0);
  CHECK(ended < n && ended % block == 0 && points.back() == ended);
  cuts(0);
  const bool stopped = answer(0) == want;
  std::printf("a prompt of %u ids in one call over %zu snapshot points: %s; from the point at %u: %s; stopped at %u: %s\n", n,
              points.size(), one ? "the same ids" : "OTHER ids", at, from ? "the same ids" : "OTHER ids", ended,
              stopped ? "the same ids" : "OTHER ids");
  e.reset(0);
  e.set_hooked(false);
  return one && from && stopped;
}

// A request that goes back to a point of its own rows (BatchEngineIface::keep_pages): the state alone is loaded, the K/V
// rows below the point stay on the card and the pages behind it go to another request at once. What it writes from there
// has the ids of a request that read the same prompt from its start; so has one on the pages given back.
inline bool kept_rows(server::BatchEngineIface& e, const Ids& text, const Ids& other, uint32_t k) {
  if (e.kv_pool_pages() == 0) return true;
  constexpr uint32_t kPage = runtime::kKvPage, kAt = kPage + 320, kLong = 2 * kPage + 700, kTurn = 500;
  const auto pages_of = [](uint32_t n) { return (n + kPage - 1) / kPage; };
  e.reset(0);
  e.reset(1);
  if (e.slot_max_len(0) < kLong + kN + 64 || e.pages_free() < 2 * pages_of(kLong + kN + 64)) {
    std::printf("K/V rows kept on the card: not run, %u positions a request, %u pages free\n", e.slot_max_len(0), e.pages_free());
    return true;
  }
  const auto cut = [](const Ids& from, size_t at, size_t n) {
    Ids out;
    for (size_t i = 0; i < n; ++i) out.push_back(from[(at + i) % from.size()]);
    return out;
  };
  const Ids head = cut(text, 0, kAt), old = cut(text, kAt, kLong - kAt), turn = cut(other, 100, kTurn), next = cut(other, 0, kLong);
  server::Sampling s;
  s.greedy = true;
  std::mt19937_64 rng(1);
  const auto read = [&](uint32_t slot, const Ids& ids, bool last) {
    CHECK(e.take_pages(slot, e.pos(slot) + uint32_t(ids.size())));
    for (uint32_t at = 0; at < ids.size();) {
      uint32_t n = uint32_t(ids.size()) - at;
      if (const uint32_t c = e.prefill_cut(slot, e.pos(slot), n)) n = std::min(n, c);
      if (const uint32_t rows = e.pass_rows()) n = std::min(n, rows);
      e.prefill({{slot, ids.data() + at, n, last && at + n == ids.size(), false, &s}});
      at += n;
    }
  };
  const auto answer = [&](uint32_t slot) {
    Ids ids;
    while (ids.size() < kN) {
      CHECK(e.take_pages(slot, e.pos(slot) + k + 1));
      if (e.spec_k() != 0 && k != 0) {
        const std::vector<Ids> got = e.step_spec({{slot, &s, &rng, k}});
        ids.insert(ids.end(), got[0].begin(), got[0].end());
      } else {
        ids.push_back(e.step_batch({{slot, &s, &rng}})[0]);
      }
    }
    ids.resize(kN);
    return ids;
  };
  read(0, head, false);
  read(0, turn, true);
  const Ids want = answer(0);
  e.reset(0);
  read(0, next, true);
  const Ids want_next = answer(0);

  e.reset(0);
  read(0, head, false);
  std::vector<uint8_t> state(e.state_bytes());
  e.save_state(0, state.data());
  read(0, old, true);
  (void)answer(0);
  const uint32_t free = e.pages_free(), held = e.pages_held(0);
  e.load_state(0, state.data(), kAt);
  CHECK(e.keep_pages(0, kAt));
  CHECK_EQ(e.pages_held(0), pages_of(kAt));
  CHECK_EQ(e.pages_free(), free + held - pages_of(kAt));
  read(1, next, true);   // on the pages given back
  const bool given = answer(1) == want_next;
  read(0, turn, true);
  const bool back = answer(0) == want;
  std::printf("back to %u of %u ids, its K/V rows kept on the card: %s; another request on the %u pages behind: %s\n", kAt, kLong,
              back ? "the same ids" : "OTHER ids", held - pages_of(kAt), given ? "the same ids" : "OTHER ids");
  e.reset(0);
  e.reset(1);
  return back && given;
}

// `prompt` and `other`: two texts to go on from, a few hundred ids each or more. `k`: the drafts asked for (0: none built).
inline bool run(server::BatchEngineIface& e, const Ids& prompt, const Ids& other, uint32_t k) {
  MallocAlloc alloc;
  server::PrefixSlots cache(e, size_t(8) << 30, alloc);
  std::mt19937_64 rng(1);
  bool ok = true;
  struct Case {
    const char* what;
    uint32_t k;
    server::Sampling s;
  };
  std::vector<Case> cases{{"greedy", 0, {}}};
  cases[0].s.greedy = true;
  if (k != 0) {
    cases.push_back({"greedy, drafts", k, cases[0].s});
    server::Sampling s;
    s.greedy = false;
    s.seed = 7;
    s.has_seed = true;
    cases.push_back({"seeded, drafts", k, s});
  }
  for (const Case& c : cases) {
    const auto pages = [&](uint32_t slot, uint32_t upto) {
      if (e.kv_pool_pages() != 0) CHECK(e.take_pages(slot, upto));
    };
    const auto read = [&](uint32_t slot, const Ids& ids, bool last) {
      e.reset(slot);
      pages(slot, uint32_t(ids.size()));
      for (uint32_t at = 0; at < ids.size();) {
        uint32_t n = uint32_t(ids.size()) - at;
        if (const uint32_t cut = e.prefill_cut(slot, at, n)) n = std::min(n, cut);
        if (const uint32_t rows = e.pass_rows()) n = std::min(n, rows);
        e.prefill({{slot, ids.data() + at, n, last && at + n == ids.size(), false, &c.s}});
        at += n;
      }
    };
    const auto replay = [&](uint32_t slot, const Ids& ids) {
      pages(slot, e.pos(slot) + uint32_t(ids.size()));
      for (uint32_t at = 0; at < ids.size();) {
        const uint32_t n = std::min(server::kReplayIds, uint32_t(ids.size()) - at);
        e.prefill({{slot, ids.data() + at, n, at + n == ids.size(), true, &c.s}});
        at += n;
      }
    };
    // steps of the requests in `who` until the first has `n` ids; what each wrote is appended to its out
    const auto write = [&](const std::vector<uint32_t>& who, const std::vector<Ids*>& out, size_t n) {
      while (out[0]->size() < n) {
        uint32_t kk = c.k;
        if (const uint32_t rows = e.row_budget(uint32_t(who.size()))) kk = std::min(kk, rows / uint32_t(who.size()) - 1);
        for (uint32_t s : who) pages(s, e.pos(s) + kk + 1);
        std::vector<Ids> got;
        if (e.spec_k() != 0) {
          std::vector<server::BatchEngineIface::SpecRow> rows;
          for (uint32_t s : who) rows.push_back({s, &c.s, &rng, kk});
          got = e.step_spec(rows);
        } else {
          std::vector<server::BatchEngineIface::Row> rows;
          for (uint32_t s : who) rows.push_back({s, &c.s, &rng});
          for (uint32_t id : e.step_batch(rows)) got.push_back({id});
        }
        for (size_t i = 0; i < who.size(); ++i) out[i]->insert(out[i]->end(), got[i].begin(), got[i].end());
      }
    };
    const auto agree = [](const Ids& a, const Ids& b) {
      size_t i = 0;
      while (i < kN && a[i] == b[i]) ++i;
      return i;
    };

    Ids want;
    read(0, prompt, true);
    write({0}, {&want}, kN);

    // paused, its pages given to the other request, resumed on sequence 1 beside it
    Ids got, beside;
    read(0, prompt, true);
    write({0}, {&got}, kBefore);
    const size_t at = got.size();
    const std::optional<uint32_t> pending = e.pending_id(0, c.s);
    CHECK(pending.has_value());
    CHECK_EQ(e.pos(0), uint32_t(prompt.size() + at));
    const uint64_t handle = cache.park(0);
    CHECK(handle != 0);
    read(0, other, true);
    write({0}, {&beside}, 8);
    cache.unpark(1, handle);
    CHECK_EQ(cache.cache().bytes_used(), size_t(0));
    CHECK_EQ(e.pos(1), uint32_t(prompt.size() + at));
    replay(1, {*pending});
    got.push_back(*pending);
    write({1, 0}, {&got, &beside}, kN);
    const size_t parked = agree(got, want);

    // no memory for the session: the ids it kept go through the decode step
    const Ids kept(want.begin(), want.begin() + at + 1);
    Ids again = kept;
    e.reset(0);
    read(1, prompt, false);
    replay(1, kept);
    write({1}, {&again}, kN);
    const size_t replayed = agree(again, want);

    std::printf("pause after %zu ids of %u (%s): its session set aside: %s", at, kN, c.what,
                parked == kN ? "the same ids" : ("PARTS at " + std::to_string(parked)).c_str());
    // paused and ended while the draft both requests' next round starts with is on the cards
    Ids alone, with, stay, gone;
    read(0, other, true);
    write({0}, {&alone}, kN);
    read(0, prompt, true);
    read(1, other, true);
    write({0, 1}, {&with, &stay}, kBefore);
    const std::optional<uint32_t> next = e.pending_id(0, c.s);
    CHECK(next.has_value());
    const uint64_t aside = cache.park(0);
    CHECK(aside != 0);
    read(0, prompt, true);
    write({1, 0}, {&stay, &gone}, stay.size() + 12);
    CHECK(std::equal(gone.begin(), gone.end(), want.begin()));
    e.reset(0);   // ended after a step both took
    write({1}, {&stay}, stay.size() + 4);
    cache.unpark(0, aside);
    replay(0, {*next});
    with.push_back(*next);
    write({0, 1}, {&with, &stay}, kN);
    write({1}, {&stay}, kN);
    const size_t back = agree(with, want), beside_it = agree(stay, alone), drafted = std::min(back, beside_it);

    std::printf("; its answer replayed: %s", replayed == kN ? "the same ids" : ("PARTS at " + std::to_string(replayed)).c_str());
    std::printf("; paused and ended under a draft: %s",
                drafted == kN ? "the same ids"
                              : ((back <= beside_it ? "PARTS at " : "the one beside it PARTS at ") + std::to_string(drafted)).c_str());
    if (c.s.greedy) {
      Ids whole = prompt, pass = kept;
      whole.insert(whole.end(), kept.begin(), kept.end());
      read(1, whole, true);
      write({1}, {&pass}, kN);
      const size_t n = agree(pass, want);
      std::printf("; read by the prompt pass: %s", n == kN ? "the same ids" : ("parts at " + std::to_string(n)).c_str());
    }
    std::printf("\n");
    ok &= parked == kN && replayed == kN && drafted == kN;
    e.reset(0);
    e.reset(1);
  }
  if (k != 0 && e.spec_k() != 0) ok &= left_out(e, prompt, k);
  if (k != 0 && e.spec_k() != 0) ok &= ring_at_point(e, prompt, k);
  if (k != 0 && e.spec_k() != 0 && e.walks_on()) ok &= walked(e, prompt, k);
  ok &= kept_rows(e, prompt, other, k);
  return ok;
}
}  // namespace pause_check
