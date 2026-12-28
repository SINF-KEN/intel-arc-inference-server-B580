// host only: the drafter's ring across a prefix-cache restore, through the
// request path (server::Scheduler over PrefixSlots, request_path.h) over a mock engine whose drafter ring fills exactly as runtime::Engine's
// does (tests/server/mock.h DrafterMockEngine: a prefill call projects the window of its end, every decode step its
// own position) and rides in save_state / load_state as the engine's does.
//
//   K   the store's key carries the drafter: server::store_root(kv_form, 0) is kv_form,
//       with a drafter it differs from kv_form and between two drafters and two KV forms; the
//       prefix cache's chain root is store_root(engine.kv_form(), engine.drafter_key()).
//   R1  restore-and-continue: turn 1 (prompt A, 6 ids generated, the request-end snapshot),
//       a side request that overwrites the ring, then turn 2 = turn 1 + its ids + B - restored from turn 1's
//       request-end snapshot - leaves the ring EQUAL to that of the uninterrupted session (turn 1 then turn 2 by
//       Continue), after the tail and after 6 more ids. The mutant without the ring in the snapshot (DFlash's engine)
//       is caught: its ring after the same restore differs.
//   R2  a restore at a block end followed by a tail at least the window long: the ring equals a cold prefill's
//       (the tail's own window covers every slot).
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <vector>

#include "check.h"
#include "engine_slots.h"
#include "mock.h"
#include "request_path.h"
#include "server/prefix_cache.h"

namespace {

using Ids = std::vector<uint32_t>;

struct MallocAlloc : server::HostAlloc {
  std::map<void*, size_t> live;
  void* alloc(size_t n) override {
    void* p = std::malloc(n);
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

Ids seq(uint32_t n, uint32_t from) {
  Ids v;
  for (uint32_t i = 0; i < n; ++i) v.push_back(from + (i * 7) % 23);
  return v;
}
Ids cat(Ids a, const Ids& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

DrafterMockEngine make_engine(bool ring_in_state) {
  DrafterMockEngine e;
  for (uint32_t i = 0; i < 16; ++i) e.words.push_back(500 + i);
  e.ring_in_state = ring_in_state;
  return e;
}

void test_key() {
  for (uint64_t form : {uint64_t(0), uint64_t(1), uint64_t(0x5EED)}) CHECK_EQ(server::store_root(form, 0), form);
  const uint64_t a = server::store_root(0, 11), b = server::store_root(0, 12), c = server::store_root(1, 11);
  CHECK(a != 0 && a != b && a != c && b != c);
  MallocAlloc m;
  DrafterMockEngine e = make_engine(true);
  {
    EngineSlots slots(e);
    RequestPath s(slots, 1 << 20, &m);
    CHECK_EQ(s.cache().cache().kv_form(), server::store_root(0, e.key));
    CHECK(s.cache().cache().kv_form() != 0);
  }
  StateMockEngine plain;
  for (uint32_t i = 0; i < 16; ++i) plain.words.push_back(500 + i);
  {
    EngineSlots slots(plain);
    RequestPath s(slots, 1 << 20, &m);
    CHECK_EQ(s.cache().cache().kv_form(), uint64_t(0));   // no drafter: the chain's root is the KV form
  }
  std::printf("K: store_root(form, 0) = form; a drafter's key changes the root; the prefix cache roots its chains "
              "there OK\n");
}

// The ring of the uninterrupted session and of the restored one, after turn 2 and after 6 more ids.
struct Rings {
  std::vector<uint64_t> after_tail, after_gen;
  Ids gen;
};

// Turn 1 (A, 6 ids), with `side` another session after it, then turn 2 = turn 1 + its ids + B.
Rings session(bool ring_in_state, const Ids& a, const Ids* side, const Ids& b) {
  MallocAlloc m;
  DrafterMockEngine e = make_engine(ring_in_state);
  EngineSlots slots(e);
  RequestPath s(slots, 1 << 20, &m);
  const Ids g1 = s.turn(a, 6).ids;
  if (side) (void)s.turn(*side, 3);   // cold, its own ring
  Rings r;
  const RequestPath::Turn t = s.turn(cat(cat(a, g1), b), 6, [&](size_t i) {
    if (i == 0) r.after_tail = e.ring;
  });
  CHECK(t.report.kind == (side ? server::PrefixCache::Plan::Restore : server::PrefixCache::Plan::Continue));
  CHECK_EQ(t.report.restart, uint32_t(a.size() + g1.size()));   // turn 1's request end
  r.gen = t.ids;
  r.after_gen = e.ring;
  return r;
}

void test_restore_and_continue() {
  // A: 11 ids (block 4, window 4: block-end snapshots at 4 and 8, the prompt end at 11); B: a 3-id tail - shorter
  // than the window, so the restored ring's older slots are the snapshot's own.
  const Ids a = seq(11, 100), side = seq(9, 300), b = seq(3, 200);
  const Rings ref = session(true, a, nullptr, b);
  const Rings got = session(true, a, &side, b);
  CHECK(got.gen == ref.gen);
  CHECK(got.after_tail == ref.after_tail);
  CHECK(got.after_gen == ref.after_gen);
  const Rings mutant = session(false, a, &side, b);
  CHECK(mutant.gen == ref.gen);                 // the output never depends on the ring
  CHECK(mutant.after_tail != ref.after_tail);   // ... but DFlash's restore leaves another session's ring
  std::printf("R1: restored from the request-end snapshot, the ring equals the uninterrupted session's after the "
              "tail and after 6 ids; the ring-less snapshot is caught OK\n");
}

void test_block_end_restore() {
  // Turn 1: 14 ids (block-end snapshots at 4, 8, 12).
  const Ids a = seq(14, 100), c = seq(9, 200);
  MallocAlloc m;
  // a restore at 8 followed by a tail >= the window: every ring slot is the tail's own projection.
  const Ids long_prompt = cat(Ids(a.begin(), a.begin() + 8), c);
  std::vector<uint64_t> cold_ring, ring;
  {
    DrafterMockEngine e = make_engine(true);
    e.reset();
    e.prefill(long_prompt);
    cold_ring = e.ring;
  }
  DrafterMockEngine e = make_engine(true);
  EngineSlots slots(e);
  RequestPath s(slots, 1 << 20, &m);
  (void)s.turn(a, 2);
  (void)s.turn(seq(7, 400), 1);   // another session
  const RequestPath::Turn t = s.turn(long_prompt, 1, [&](size_t) { ring = e.ring; });
  CHECK(t.report.kind == server::PrefixCache::Plan::Restore);
  CHECK_EQ(t.report.restart, 8u);
  CHECK(ring == cold_ring);
  std::printf("R2: a restore at a block end with a tail >= the window equals a cold prefill's ring OK\n");
}

}  // namespace

int main() {
  test_key();
  test_restore_and_continue();
  test_block_end_restore();
  std::printf("dflash_prefix_test OK\n");
  return 0;
}
