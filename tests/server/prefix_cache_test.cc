// the prefix cache store and the restart plan, host only.
// block = 4 positions, state 64 B, KV 8 B per position, over malloc. Every stored byte is
// a function of the ids it covers (KV of position p: the ids' hash up to p; the state at
// e: the hash up to e), so a plan's runs and state can be checked against the prompt: a
// wrong hit, a snapshot without its blocks, or a freed entry shows as a mismatch.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <map>
#include <random>
#include <vector>

#include "check.h"
#include "runtime/prefill_chunks.h"
#include "server/mock.h"
#include "server/prefix_cache.h"

namespace {

using server::PrefixCache;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kB = 4;
constexpr size_t kState = 64, kKv = 8;

struct MallocAlloc : server::HostAlloc {
  std::map<void*, size_t> live;
  size_t bytes = 0;
  void* alloc(size_t n) override {
    void* p = std::malloc(n);
    live[p] = n;
    bytes += n;
    return p;
  }
  void free(void* p, size_t n) override {
    CHECK(live.count(p) == 1);
    CHECK_EQ(live[p], n);
    live.erase(p);
    bytes -= n;
    std::free(p);
  }
};

uint64_t prefix_hash(const Ids& ids, uint32_t n) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < n; ++i) h = (h ^ ids[i]) * 1099511628211ull;
  return h;
}

// What the engine would copy for a session holding `ids`: the store's call, filled.
void store(PrefixCache& c, const Ids& ids, uint32_t end, bool anywhere = false) {
  const PrefixCache::Slot s = c.reserve(ids, end, end % kB == 0, false, anywhere);
  if (s.state) {
    std::memset(s.state, 0, kState);
    const uint64_t h = prefix_hash(ids, end);
    std::memcpy(s.state, &h, 8);
  }
  for (const auto& p : s.kv) {
    for (uint32_t q = p.begin; q < p.end; ++q) {
      const uint64_t h = prefix_hash(ids, q + 1);
      std::memcpy(static_cast<uint8_t*>(p.host) + size_t(q - p.begin) * kKv, &h, kKv);
    }
  }
  c.commit(s);
}

// A prefill of ids[from:] with the block hook: a call at every block end, then the end.
void prefill(PrefixCache& c, const Ids& ids, uint32_t from) {
  const uint32_t len = uint32_t(ids.size());
  for (uint32_t e = (from / kB + 1) * kB; e < len; e += kB) store(c, ids, e);
  store(c, ids, len);
  c.release();
}

// The plan's state and runs hold exactly the prompt's data, and the runs cover
// [kv_from, restart) contiguously.
void check_plan(const PrefixCache::Plan& p, const Ids& prompt) {
  CHECK(p.restart + 1 <= prompt.size());   // at least one id is always fed
  if (p.kind != PrefixCache::Plan::Restore) {
    CHECK(p.kv.empty());
    return;
  }
  uint64_t h = 0;
  std::memcpy(&h, p.state, 8);
  CHECK_EQ(h, prefix_hash(prompt, p.restart));
  uint32_t at = p.kv_from;
  for (const auto& r : p.kv) {
    CHECK_EQ(r.begin, at);
    for (uint32_t q = r.begin; q < r.end; ++q) {
      std::memcpy(&h, static_cast<const uint8_t*>(r.host) + size_t(q - r.begin) * kKv, 8);
      CHECK_EQ(h, prefix_hash(prompt, q + 1));
    }
    at = r.end;
  }
  CHECK_EQ(at, p.restart);
}

Ids seq(uint32_t n, uint32_t base) {
  Ids v(n);
  for (uint32_t i = 0; i < n; ++i) v[i] = base + i;
  return v;
}

Ids cat(Ids a, const Ids& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

Ids head(const Ids& a, size_t n) { return Ids(a.begin(), a.begin() + n); }

void test_plans() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  const Ids a = seq(10, 100);
  const Ids gen = seq(4, 500);

  // Nothing stored: cold; a valid resident prefix: continue.
  auto p = c.plan(a, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Cold && p.restart == 0);
  c.release();
  p = c.plan(a, head(a, 6), true);
  CHECK(p.kind == PrefixCache::Plan::Continue && p.restart == 6 && p.kv.empty());
  c.release();
  p = c.plan(a, head(a, 6), false);   // after a failure: never continue
  CHECK(p.kind == PrefixCache::Plan::Cold);
  c.release();

  // Request A (10 ids): blocks [0,4) [4,8), snapshots at 4, 8 and the prompt end 10.
  prefill(c, a, 0);
  CHECK_EQ(c.bytes_used(), 2 * 4 * kKv + 3 * kState + 2 * kKv);

  // Restore at the prompt end, resident unknown: every KV run from 0.
  const Ids b = cat(a, seq(5, 900));
  p = c.plan(b, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10 && p.kv_from == 0);
  CHECK_EQ(p.kv.size(), size_t(3));
  check_plan(p, b);
  c.release();

  // C4: a prompt equal to a snapshot's position restores below it (here the block end
  // at 8) and prefills; the server's own prompt-end snapshot sits at len - 1 for this.
  p = c.plan(a, cat(a, gen), true);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 8);
  CHECK(p.kv.empty() && p.kv_from == 8);   // the card holds A's KV already
  check_plan(p, a);
  c.release();

  // Divergence mid-block (at 9): the block-end snapshot at 8.
  Ids d = a;
  d[9] = 4242;
  d = cat(d, seq(3, 700));
  p = c.plan(d, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 8 && p.kv_from == 0);
  check_plan(p, d);
  c.release();

  // kv_from follows the common prefix with the resident, rounded down to the entry start:
  // resident = a[0:6] + other; the card's KV [0,6) is right, the block [4,8) is loaded.
  p = c.plan(d, cat(head(a, 6), seq(8, 3000)), true);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 8 && p.kv_from == 4);
  CHECK_EQ(p.kv.size(), size_t(1));
  check_plan(p, d);
  c.release();
  p = c.plan(d, a, true);   // resident agrees past the restart point: the state alone
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 8 && p.kv.empty());
  c.release();

  // a request shorter than the resident, a prefix of it (a retry of an
  // edited last message): never continue past the prompt; a snapshot <= len - 1.
  const Ids resident = cat(a, gen);
  for (uint32_t n : {7u, 9u, 11u, 13u}) {
    const Ids q = head(resident, n);
    p = c.plan(q, resident, true);
    CHECK(p.kind != PrefixCache::Plan::Continue);
    CHECK(p.restart <= n - 1);
    check_plan(p, q);
    c.release();
  }
  p = c.plan(head(a, 7), resident, true);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 4);
  c.release();

  // A deeper snapshot beats a shallower continuation: resident a[0:5], snapshot at 10.
  p = c.plan(b, head(a, 5), true);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10 && p.kv_from == 4);
  check_plan(p, b);
  c.release();

  // The request-end snapshot (generated ids included) serves the next turn.
  store(c, resident, 14);
  c.release();
  // The request-end snapshot at 14 is the prompt's own length: restore below it.
  p = c.plan(resident, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
  check_plan(p, resident);
  c.release();
  const Ids turn2 = cat(resident, seq(6, 1200));
  p = c.plan(turn2, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 14);
  check_plan(p, turn2);
  c.release();
  store(c, a, 9);                          // what the server stores: the snapshot at len - 1
  c.release();
  p = c.plan(a, cat(a, gen), true);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 9);
  c.release();
  CHECK_EQ(m.bytes, c.bytes_used());
  std::printf("plans: cold, continue, restore at a prompt end / block end / request end,"
              " kv_from, Review Focus 1 OK\n");
}

void test_budget() {
  // a budget smaller than one session.
  MallocAlloc m;
  const size_t block_bytes = kB * kKv, snap_bytes = kState;
  PrefixCache c(3 * block_bytes + 2 * snap_bytes, kState, kKv, kB, m);
  const Ids s1 = seq(24, 10);
  prefill(c, s1, 0);
  CHECK(c.bytes_used() <= c.budget());
  CHECK_EQ(m.bytes, c.bytes_used());
  auto p = c.plan(cat(s1, {1}), {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore);   // what did fit is usable
  check_plan(p, cat(s1, {1}));
  c.release();

  // A second session evicts the first one's leaves once nothing pins them; the plan's own
  // entries stay while the request runs.
  const Ids s2 = cat(head(s1, 4), seq(20, 5000));
  p = c.plan(s2, s1, true);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 4);
  const void* used_state = p.state;
  for (uint32_t e = 8; e < s2.size(); e += kB) {
    store(c, s2, e);
    CHECK(c.bytes_used() <= c.budget());
    CHECK(m.live.count(const_cast<void*>(used_state)) == 1);   // never the pinned entry
  }
  store(c, s2, uint32_t(s2.size()));
  c.release();
  CHECK(c.bytes_used() <= c.budget());
  p = c.plan(cat(s2, {2}), {}, false);
  check_plan(p, cat(s2, {2}));
  CHECK(p.restart >= 8);
  c.release();

  // A store that cannot fit anything skips it; the request goes on.
  PrefixCache tiny(snap_bytes - 1, kState, kKv, kB, m);
  const PrefixCache::Slot s = tiny.reserve(s1, 3, false);
  CHECK(s.empty());
  tiny.release();
  CHECK_EQ(tiny.bytes_used(), size_t(0));

  // release() unpins: with everything pinned nothing can be evicted, after it the LRU
  // leaves go.
  PrefixCache one(block_bytes + snap_bytes, kState, kKv, kB, m);
  prefill(one, head(s1, 5), 0);                      // block 0 + snapshot 4; 5 does not fit
  CHECK_EQ(one.bytes_used(), one.budget());
  p = one.plan(head(s1, 5), {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 4);
  const PrefixCache::Slot blocked = one.reserve(seq(8, 7000), 4, true);
  CHECK(blocked.empty());                            // everything is pinned
  one.release();
  const PrefixCache::Slot freed = one.reserve(seq(8, 7000), 4, true);
  CHECK(!freed.empty());
  one.commit(freed);
  one.release();
  CHECK(one.bytes_used() <= one.budget());
  std::printf("budget: bytes_used <= budget, pinned entries kept, skip when nothing fits,"
              " release() unpins (Review Focus 2) OK\n");
}

void test_second_chance() {
  MallocAlloc m;
  const Ids a = {1}, b = {2};
  for (bool enabled : {false, true}) {
    setenv("B70_PREFIX_SECOND_CHANCE", enabled ? "1" : "0", 1);
    PrefixCache c(2 * (kState + kKv), kState, kKv, kB, m);
    prefill(c, a, 0);
    CHECK_EQ(c.plan({1, 9}, {}, false).restart, 1u);
    c.release();
    prefill(c, b, 0);
    prefill(c, {3}, 0);
    bool snap = false;
    c.holds(a, 1, &snap);
    CHECK_EQ(snap, enabled);
    c.holds(b, 1, &snap);
    CHECK_EQ(snap, !enabled);
    prefill(c, {4}, 0);   // no second restore, no further protection
    c.holds(a, 1, &snap);
    CHECK(!snap);
    CHECK_EQ(c.bytes_used(), c.budget());
  }
  unsetenv("B70_PREFIX_SECOND_CHANCE");
}

void test_collision() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m,
                [](uint64_t, const uint32_t*, size_t) { return uint64_t(42); });
  const Ids a = seq(10, 100);
  Ids a2 = a;
  a2[1] = 9999;   // same hash (forced), different ids
  prefill(c, a, 0);
  auto p = c.plan(cat(a2, {5}), {}, false);
  CHECK(p.kind == PrefixCache::Plan::Cold);
  c.release();
  prefill(c, a2, 0);
  for (const Ids& q : {cat(a, {5}), cat(a2, {5})}) {
    p = c.plan(q, {}, false);
    CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
    check_plan(p, q);
    c.release();
  }
  std::printf("collision: a forced hash collision never matches different ids OK\n");
}

// the engine's KV form is the root of every hash chain (an int8 engine's entries
// are another key than a bf16 engine's for the same ids), and with it the cache works as
// before.
void test_kv_form() {
  MallocAlloc m;
  std::vector<uint64_t> parents;
  PrefixCache c(1 << 20, kState, kKv, kB, m,
                [&](uint64_t parent, const uint32_t* ids, size_t n) {
                  parents.push_back(parent);
                  uint64_t h = parent * 31 + n;
                  for (size_t i = 0; i < n; ++i) h = h * 1000003 + ids[i];
                  return h;
                },
                /*kv_form=*/1);
  const Ids a = seq(10, 100);
  prefill(c, a, 0);
  CHECK(!parents.empty());
  CHECK_EQ(parents.front(), uint64_t(1));   // the first block hangs off the root: the form
  auto p = c.plan(cat(a, {5}), {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
  check_plan(p, cat(a, {5}));
  c.release();
  std::printf("kv form: the chain's root is the engine's KV form, plans unchanged OK\n");
}

void test_stress() {
  std::mt19937 rng(7);
  for (int round = 0; round < 40; ++round) {
    MallocAlloc m;
    const size_t budget = 64 + rng() % 1500;
    PrefixCache c(budget, kState, kKv, kB, m);
    Ids resident;
    bool valid = false;
    for (int r = 0; r < 60; ++r) {
      // Prompts over a small alphabet so that prefixes are shared often.
      Ids q;
      if (valid && !resident.empty() && rng() % 2) q = head(resident, rng() % resident.size() + 1);
      const uint32_t extra = 1 + rng() % 14;
      for (uint32_t i = 0; i < extra; ++i) q.push_back(rng() % 3);
      auto p = c.plan(q, resident, valid);
      check_plan(p, q);
      if (p.kind == PrefixCache::Plan::Continue) CHECK(p.restart == resident.size());
      if (p.restart < q.size()) {
        for (uint32_t e = (p.restart / kB + 1) * kB; e < q.size(); e += kB) {
          store(c, q, e);
          CHECK(c.bytes_used() <= budget);
          check_plan(p, q);   // the pinned entries survive every store
        }
        store(c, q, uint32_t(q.size()));
      }
      c.release();
      CHECK(c.bytes_used() <= budget);
      CHECK_EQ(m.bytes, c.bytes_used());
      resident = q;
      for (uint32_t i = 0, n = rng() % 5; i < n; ++i) resident.push_back(rng() % 3);
      valid = rng() % 8 != 0;
      store(c, resident, uint32_t(resident.size()));
      c.release();
      CHECK(c.bytes_used() <= budget);
    }
  }
  std::printf("stress: 40 budgets x 60 requests, every plan's data equals the prompt's,"
              " bytes_used <= budget OK\n");
}

}  // namespace

// r34.serve (2026-11-04): an engine whose save_kv writes more than n x kv_bytes(1) for n positions -
// Qwen3.8-Flash-Next's blocks carry one compressed indexer key every 4 positions - gets entries sized by
// its own kv_bytes(n): a block kv_bytes(block), a snapshot its state and kv_bytes(end - base) (two allocations). Sized by
// kv_bytes(1) x n every entry was short and save_kv overran it into the next allocation.
void test_kv_bytes_fn() {
  MallocAlloc m;
  const auto kv = [](uint32_t n) { return size_t(n) * 8 + size_t(n / 4) * 5; };   // 8 B a position + 5 a 4-block
  PrefixCache c(1 << 20, kState, PrefixCache::KvBytesFn(kv), 8, m);
  const Ids a = seq(19, 100);
  PrefixCache::Slot s = c.reserve(a, 16, true);   // blocks [0, 8), [8, 16) and the snapshot at 16 (no KV)
  CHECK_EQ(s.kv.size(), size_t(2));
  CHECK(s.state != nullptr);
  c.commit(s);
  CHECK_EQ(c.bytes_used(), 2 * kv(8) + kState);
  s = c.reserve(a, 19, false);   // the snapshot at 19: state + KV [16, 19)
  CHECK_EQ(s.kv.size(), size_t(1));
  c.commit(s);
  CHECK_EQ(c.bytes_used(), 2 * kv(8) + 2 * kState + kv(3));
  // Every allocation: the two blocks, the two snapshots' states, and the snapshot at 19's tail on its own.
  std::vector<size_t> sizes;
  for (const auto& [p, n] : m.live) sizes.push_back(n);
  std::sort(sizes.begin(), sizes.end());
  std::vector<size_t> want = {kv(8), kv(8), kState, kState, kv(3)};
  std::sort(want.begin(), want.end());
  CHECK(sizes == want);
  c.release();
  std::printf("  kv_bytes(n): entries sized by the engine's own function (blocks %zu B, not %zu)\n", kv(8), 8 * kv(1));
}

// Under 4096-row chunks the blocks stay 2048 for hashing and
// the KV ranges, and the engine's hook fires only at chunk ends that are block ends - every
// second block (runtime/prefill_chunks.h). Here: block 4, the hook every 8 positions. A
// block end without a state is a stored KV block and no snapshot; a hit there resumes from
// the previous state point; the request-end snapshot is unaffected.
void prefill_wide(PrefixCache& c, const Ids& ids, uint32_t from) {
  const uint32_t len = uint32_t(ids.size()), stride = 2 * kB;
  for (uint32_t e = (from / stride + 1) * stride; e < len; e += stride) store(c, ids, e);
  store(c, ids, len);
  c.release();
}

void test_wide_chunks() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  const Ids a = seq(20, 100);
  prefill_wide(c, a, 0);
  // Blocks [0,4) .. [16,20) all stored (reserve stores every block below a hook's end),
  // snapshots only at 8, 16 and the request end 20: 5 + 3 entries.
  CHECK_EQ(c.entries(), size_t{8});
  // An even block end (16): restored there.
  {
    const Ids p = cat(head(a, 16), seq(5, 900));
    const PrefixCache::Plan pl = c.plan(p, {}, false);
    CHECK(pl.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(pl.restart, 16u);
    check_plan(pl, p);
    c.release();
  }
  // An odd block end (12, no state there): from the previous state point, 8 - at most one
  // block re-prefilled before the divergence.
  {
    const Ids p = cat(head(a, 12), seq(5, 900));
    const PrefixCache::Plan pl = c.plan(p, {}, false);
    CHECK(pl.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(pl.restart, 8u);
    check_plan(pl, p);
    c.release();
  }
  // The request end (20, not a block multiple of the hook's stride... and here a block end):
  // the next turn restores at 20.
  {
    const Ids p = cat(a, seq(5, 900));
    const PrefixCache::Plan pl = c.plan(p, {}, false);
    CHECK(pl.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(pl.restart, 20u);
    check_plan(pl, p);
    c.release();
  }
  // A request end off any block (22): its snapshot hangs off the block ending at 20.
  {
    const Ids b = cat(a, seq(2, 700));
    prefill_wide(c, b, 20);
    const Ids p = cat(b, seq(3, 900));
    const PrefixCache::Plan pl = c.plan(p, {}, false);
    CHECK(pl.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(pl.restart, 22u);
    check_plan(pl, p);
    c.release();
  }
  std::printf("wide chunks (4096-row chunks): even / odd block / request-end restores\n");
}

// Qwen3.8's mixed chunks - the hook calls Engine::prefill makes under runtime::prefill_chunk_rows
// with a tail (the rule itself, scaled by 512: block 4 = 2048, chunk 8 = 4096, tail 12 = 6144). A 64-id prompt
// (32768) hooks every 8 up to 48, then at 52 (= (64 - 12) rounded down to a block), 56, 60 and the end; a next turn
// that keeps a[0:d] restores at the last block end <= d over the tail - 60 (30720) for d = 63, where the hook every 8
// gave 56 (28672) - and on the 8-grid before it.
void prefill_mixed(PrefixCache& c, const Ids& ids, uint32_t from) {
  const uint32_t len = uint32_t(ids.size());
  for (uint32_t p = from; p < len;) {
    p += runtime::prefill_chunk_rows(p, len - p, 2 * kB, true, kB, /*wide_stride=*/true, 3 * kB);
    if (p < len && p % kB == 0) store(c, ids, p);
  }
  store(c, ids, len);
  c.release();
}

void test_tail() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  const Ids a = seq(64, 100);
  prefill_mixed(c, a, 0);
  // 16 blocks; snapshots at 8, 16, .., 48, 52, 56, 60 and the end 64.
  CHECK_EQ(c.entries(), size_t{16 + 10});
  const uint32_t cases[][2] = {{63, 60}, {61, 60}, {57, 56}, {53, 52}, {51, 48}, {47, 40}};
  for (const auto& dr : cases) {
    const Ids p = cat(head(a, dr[0]), seq(5, 900));
    const PrefixCache::Plan pl = c.plan(p, {}, false);
    CHECK(pl.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(pl.restart, dr[1]);
    check_plan(pl, p);
    c.release();
  }
  std::printf("mixed chunks : restarts a block apart over the tail, two before it\n");
}

// keep() holds an evicted session's blocks and snapshot against eviction until unkeep(); release() leaves
// them held; a session the store lacks gives no handle.
void test_keep() {
  MallocAlloc m;
  const size_t block_bytes = kB * kKv, snap_bytes = kState + 2 * kKv;
  PrefixCache c(2 * block_bytes + snap_bytes, kState, kKv, kB, m);
  const Ids s1 = seq(10, 10);
  store(c, s1, 10);                                  // blocks 0, 1 + a snapshot at 10: the whole budget
  c.release();
  CHECK_EQ(c.bytes_used(), c.budget());
  const uint64_t h = c.keep(s1, 10);
  CHECK(h != 0);
  CHECK_EQ(c.keep(seq(10, 9000), 10), uint64_t(0));  // nothing stored for it
  const PrefixCache::Slot blocked = c.reserve(seq(8, 7000), 4, true);
  CHECK(blocked.empty());                            // every entry is held
  c.release();
  auto p = c.plan(cat(s1, {1}), {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
  check_plan(p, cat(s1, {1}));
  c.release();
  c.unkeep(h);
  c.unkeep(h);                                       // a second unkeep does nothing
  const PrefixCache::Slot freed = c.reserve(seq(8, 7000), 4, true);
  CHECK(!freed.empty());
  c.commit(freed);
  c.release();
  std::printf("keep: an evicted session's entries held until unkeep OK\n");
}

// b70-serve's pinned store (cli/serve_adapters.h, PinnedAlloc): first fit over 2 GiB pieces in 64 KiB units, a free
// joining its neighbours inside a piece. Offsets only - the store never writes through its pointers.
struct PieceAlloc : server::HostAlloc {
  static constexpr size_t kUnit = size_t(64) << 10, kPiece = size_t(2) << 30, kStride = kPiece + kUnit;
  static constexpr uintptr_t kBase = 0x100000;
  std::map<size_t, size_t> free_;
  explicit PieceAlloc(size_t bytes) {
    size_t i = 0;
    for (size_t left = bytes / kUnit * kUnit; left > 0; ++i) {
      const size_t n = std::min(left, kPiece);
      free_[i * kStride] = n;
      left -= n;
    }
  }
  void* alloc(size_t bytes) override {
    const size_t n = (bytes + kUnit - 1) / kUnit * kUnit;
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->second < n) continue;
      const size_t off = it->first, len = it->second;
      free_.erase(it);
      if (len > n) free_[off + n] = len - n;
      return reinterpret_cast<void*>(kBase + off);
    }
    return nullptr;
  }
  void free(void* p, size_t bytes) override {
    size_t off = reinterpret_cast<uintptr_t>(p) - kBase, len = (bytes + kUnit - 1) / kUnit * kUnit;
    auto next = free_.lower_bound(off);
    if (next != free_.end() && next->first == off + len) {
      len += next->second;
      next = free_.erase(next);
    }
    if (next != free_.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second == off) {
        off = prev->first;
        len += prev->second;
        free_.erase(prev);
      }
    }
    free_[off] = len;
  }
};

// A long prompt in the server's pinned store, at Qwen3.8's sizes (bf16 KV with the MTP head's layer: 69,632 B a
// position, 142.6 MB a 2048-position block; the state 182.5 MB): a snapshot at every block end as the slots server
// stores them, then the prompt end and the request end. The store keeps the request-end snapshot - before the
// snapshot's state and tail were two allocations, the pieces held no hole for their sum after the churn and the
// store lost every snapshot, keeping only the blocks (b70-serve, a 123,110-id prompt, 16 GiB).
void test_pinned_pieces() {
  constexpr uint32_t kBlk = 2048, kPrompt = 123110, kEnd = 123174;
  constexpr size_t kPos = 69632, kSt = size_t(150994944) + 31457280 + 10240, kBudget = size_t(16) << 30;
  PieceAlloc m(kBudget);
  PrefixCache c(kBudget, kSt, PrefixCache::KvBytesFn([](uint32_t n) { return size_t(n) * kPos; }), kBlk, m);
  const Ids s = seq(kEnd, 77);
  const auto store_at = [&](uint32_t end) {
    const PrefixCache::Slot r = c.reserve(s, end, end % kBlk == 0);
    c.commit(r);
    c.release();
  };
  for (uint32_t e = kBlk; e < kPrompt; e += kBlk) store_at(e);
  store_at(kPrompt);
  store_at(kEnd);
  CHECK(c.bytes_used() <= c.budget());
  const PrefixCache::Plan p = c.plan(cat(s, {1}), {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore);
  CHECK_EQ(p.restart, kEnd);
  c.release();
  std::printf("pinned pieces: a %u-id session at Qwen3.8's sizes restores to its request end (%zu entries, %.2f of "
              "%.2f GB) OK\n", kEnd, c.entries(), c.bytes_used() / 1e9, c.budget() / 1e9);
}

// PrefixSession::begin's `cancelled` (a request whose client hung up, or a server stopping): asked at each snapshot
// point once it is stored, it stops the prompt pass at the first one where it says so - the mock engine's pos stays
// there - and begin() throws Cancelled. The same prompt then restores from that point, the deferred prompt-end snapshot of the
// cancelled begin() left nothing pinned, and the first ids are a cold run's.
void test_session_cancel() {
  const auto engine = [] {
    StateMockEngine e;
    for (uint32_t i = 0; i < 24; ++i) e.words.push_back(1000 + i);
    return e;
  };
  const Ids prompt = seq(30, 500);
  StateMockEngine e = engine(), cold = engine();
  MallocAlloc m;
  server::PrefixSession s(e, size_t(1) << 20, &m);
  uint32_t asked = 0;   // the snapshot points it was asked at
  const std::function<bool()> stop_past_10 = [&] {
    ++asked;
    return e.p >= 10;
  };
  bool thrown = false;
  try {
    (void)s.begin(prompt, false, /*defer_prompt_end=*/true, stop_past_10);
  } catch (const server::PrefixSession::Cancelled& c) {
    thrown = true;
    CHECK_EQ(c.at, 12u);
    CHECK_EQ(c.restart, 0u);
  }
  CHECK(thrown);
  CHECK_EQ(asked, 3u);   // at 4, 8 and 12
  CHECK_EQ(e.p, 12u);
  CHECK_EQ(e.prefilled, size_t(12));
  s.fail();   // what the server's request path does after any throw: nothing more to drop
  // not asked at the prompt's end: a predicate that is always true stops nothing there
  const Ids short_prompt = seq(4, 900);
  const std::function<bool()> always = [] { return true; };
  (void)s.begin(short_prompt, false, true, always);
  (void)s.store_deferred();
  CHECK_EQ(e.p, 4u);
  // the cancelled prompt again: a restore from its stored point at 12, then the rest; the ids are a cold run's
  const server::PrefixSession::Report r = s.begin(prompt, false, true);
  (void)s.store_deferred();
  CHECK(r.kind == PrefixCache::Plan::Restore);
  CHECK_EQ(r.restart, 12u);
  CHECK_EQ(e.prefilled, size_t(12 + 4 + 18));
  cold.prefill(prompt);
  const server::Sampling greedy;
  for (int i = 0; i < 8; ++i) CHECK_EQ(e.step(greedy), cold.step(greedy));
  std::printf("session cancel: the prompt pass stopped at the snapshot point 12 of 30, the retry restores there and "
              "generates the cold run's ids OK\n");
}

// the grid (PrefixCache's `grid`: EngineIface::restore_grid, the engines' 64 under 2048-position blocks; kB here): a
// snapshot the prompt pass wrote is a restore point below a longer prompt's end only on the grid - a prompt end off
// it is not, the grid point below it is - while one stored `anywhere` (a request end, decode's state) restores where
// it sits. A cache without a grid restores the prompt end.
void test_grid() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m, {}, 0, /*grid=*/kB);
  PrefixCache flat(1 << 20, kState, kKv, kB, m);
  const Ids a = seq(10, 100);
  for (PrefixCache* x : {&c, &flat}) {
    store(*x, a, 8);    // the prompt pass's grid point (a block end here)
    store(*x, a, 10);   // its prompt end, off the grid
    x->release();
  }
  const Ids p = cat(a, seq(3, 900));
  for (const auto& [x, want] : {std::pair{&c, 8u}, std::pair{&flat, 10u}}) {
    const PrefixCache::Plan pl = x->plan(p, {}, false);
    CHECK(pl.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(pl.restart, want);
    check_plan(pl, p);
    x->release();
  }
  const Ids r = cat(a, seq(3, 500));
  store(c, r, 13, /*anywhere=*/true);   // the request end of a's session
  c.release();
  const Ids q = cat(r, seq(2, 700));
  const PrefixCache::Plan pl = c.plan(q, {}, false);
  CHECK(pl.kind == PrefixCache::Plan::Restore);
  CHECK_EQ(pl.restart, 13u);
  check_plan(pl, q);
  c.release();
  std::printf("grid: a longer prompt restores the grid point below a prompt end, a request end where it sits OK\n");
}

// prompt_pass_only (the server's recompute_answers): a snapshot stored `anywhere` - a request end, decode's state - is
// never a restore point, so a prompt that resends the answer restores the grid point below the earlier prompt's end; a
// resident session that is not continued still keeps its KV on the card (the restore reads no block it holds), and
// without the switch the request end restores where it sits.
void test_prompt_pass_only() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m, {}, 0, /*grid=*/kB);
  c.prompt_pass_only(true);
  const Ids a = seq(10, 100);
  store(c, a, 8);    // the prompt pass's grid point (a block end here)
  store(c, a, 10);   // its prompt end, off the grid
  c.release();
  const Ids r = cat(a, seq(3, 500));
  store(c, r, 13, /*anywhere=*/true);   // the request end of a's session
  c.release();
  const Ids q = cat(r, seq(2, 700));
  PrefixCache::Plan pl = c.plan(q, {}, false);
  CHECK(pl.kind == PrefixCache::Plan::Restore);
  CHECK_EQ(pl.restart, 8u);
  CHECK_EQ(pl.kv_from, 0u);   // nothing on the card: every block from the store
  check_plan(pl, q);
  c.release();
  // the session on the card (a's prompt pass, then its answer), not continued: its blocks below 8 are not read in
  pl = c.plan(q, r, true, false, /*continues=*/false);
  CHECK(pl.kind == PrefixCache::Plan::Restore);
  CHECK_EQ(pl.restart, 8u);
  CHECK(pl.kv.empty());
  c.release();
  // not continued and nothing stored: cold
  PrefixCache bare(1 << 20, kState, kKv, kB, m, {}, 0, kB);
  bare.prompt_pass_only(true);
  CHECK(bare.plan(q, r, true, false, false).kind == PrefixCache::Plan::Cold);
  bare.release();
  c.prompt_pass_only(false);
  pl = c.plan(q, {}, false);
  CHECK_EQ(pl.restart, 13u);
  c.release();
  std::printf("prompt pass only: a resent answer restores the grid point below the prompt end, a session's own blocks "
              "stay on the card; without it the request end restores OK\n");
}

// PrefixSession::begin's `prefix_hint`: when a request's shared prefix ends off a block boundary, begin() splits the
// prompt pass at the grid-aligned boundary so the very next request with a different suffix restores there instead of
// falling back to the previous block end.
void test_prefix_hint() {
  StateMockEngine e;
  for (uint32_t i = 0; i < 32; ++i) e.words.push_back(2000 + i);
  MallocAlloc m;
  server::PrefixSession s(e, size_t(1) << 20, &m);
  const Ids shared = seq(18, 100);   // block = 4 -> off-block boundary at 18
  const Ids pa = cat(shared, seq(7, 500));
  const Ids pb = cat(shared, seq(6, 900));

  const server::PrefixSession::Report ra = s.begin(pa, false, true, {}, nullptr, false, UINT32_MAX, 18);
  (void)s.store_deferred();
  CHECK(ra.kind == PrefixCache::Plan::Cold);
  CHECK_EQ(ra.restart, 0u);
  CHECK_EQ(e.p, uint32_t(pa.size()));
  CHECK_EQ(e.prefilled, pa.size());
  (void)s.end();

  const server::PrefixSession::Report rb = s.begin(pb, false, true, {}, nullptr, false, UINT32_MAX, 18);
  (void)s.store_deferred();
  CHECK(rb.kind == PrefixCache::Plan::Restore);
  CHECK_EQ(rb.restart, 18u);   // restored the exact prefix_hint boundary, not block 16
  CHECK_EQ(e.p, uint32_t(pb.size()));
  CHECK_EQ(e.prefilled, pa.size() + 6u);
  std::printf("prefix_hint: serial PrefixSession snapshots off-block boundary and restores there on first reuse OK\n");
}

int main() {
  test_grid();
  test_prompt_pass_only();
  test_session_cancel();
  test_prefix_hint();
  test_keep();
  test_pinned_pieces();
  test_tail();
  test_wide_chunks();
  test_plans();
  test_kv_bytes_fn();
  test_budget();
  test_second_chance();
  test_collision();
  test_kv_form();
  test_stress();
  std::printf("prefix_cache_test OK\n");
  return 0;
}
