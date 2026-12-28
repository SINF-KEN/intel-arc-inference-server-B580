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

// An engine whose save_kv writes more than n x kv_bytes(1) for n positions -
// Qwen3.8-Flash-Next's blocks carry one compressed indexer key every 4 positions - gets entries sized by
// its own kv_bytes(n): a block kv_bytes(block), a snapshot its state and kv_bytes(end - base) (two allocations).
// Entries sized by kv_bytes(1) x n would be short, and save_kv would overrun them.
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

// Two snapshots of one session reserved before either is committed (a prompt call that stores its grid point and its
// end, the copies of both beside the next work): the second hangs under the blocks the first reserved. Both are hits
// once committed, every block is held once, and two that are never committed leave nothing.
void test_reserved_together() {
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  const Ids a = seq(14, 100);
  const auto fill = [](const PrefixCache::Slot& s) { std::memset(s.state, 0, kState); };
  for (const bool commit : {false, true}) {
    const PrefixCache::Slot grid = c.reserve(a, 9, false), end = c.reserve(a, 14, false);
    CHECK_EQ(grid.kv.size(), size_t(3));   // [0, 4), [4, 8), its tail
    CHECK_EQ(end.kv.size(), size_t(2));    // [8, 12), its tail
    fill(grid);
    fill(end);
    if (commit) {
      c.commit(grid);
      c.commit(end);
    }
    c.release();
    CHECK_EQ(c.entries(), size_t(commit ? 5 : 0));
  }
  for (const uint32_t at : {14u, 9u}) {
    Ids p(a.begin(), a.begin() + at);
    p.push_back(999);
    const PrefixCache::Plan plan = c.plan(p, {}, false);
    CHECK(plan.kind == PrefixCache::Plan::Restore);
    CHECK_EQ(plan.restart, at);
    c.release();
  }
  std::printf("two snapshots reserved together: both hits, their shared blocks held once OK\n");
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

// used(): the snapshot at the end of a chat's system prompt (12 ids) outlives the chat's later one (at 20) when the
// store is full and its last use is the newer; without the call it is the oldest leaf and goes first, and a new chat
// with that system prompt starts cold.
void test_used() {
  const Ids system = seq(12, 100), a = cat(system, seq(8, 900)), b = seq(4, 5000);
  const Ids next = cat(system, seq(6, 700));
  for (const bool use : {true, false}) {
    MallocAlloc m;
    PrefixCache c(5 * kB * kKv + 2 * kState, kState, kKv, kB, m);   // a's five blocks and its two snapshots, no more
    store(c, a, 12);
    store(c, a, 20);
    c.release();
    CHECK(!c.used(a, 8) && !c.used(a, 0));   // no snapshot there: nothing
    if (use) CHECK(!c.used(a, 12) && c.used(next, 12));   // the second call names the same twelve ids
    store(c, b, 4);
    c.release();
    const PrefixCache::Plan pl = c.plan(next, {}, false);
    CHECK_EQ(pl.restart, use ? 12u : 0u);
    if (use) check_plan(pl, next);
    c.release();
  }
  MallocAlloc m;
  PrefixCache c(5 * kB * kKv, kState, kKv, kB, m);
  CHECK(!c.used(a, 12) && !c.used(a, 11) && !c.used(b, 4));
  CHECK(c.used(a, 12) && c.used(a, 11) && c.used(b, 4));
  for (uint32_t i = 1; i < PrefixCache::kSystems; ++i) CHECK(!c.used(seq(12, 10000 + 100 * i), 12));
  CHECK(c.used(b, 4));      // the last kSystems are known
  CHECK(!c.used(a, 12));
  std::printf("used: a system prompt's snapshot in use outlives a chat's later one, a known one is told OK\n");
}

// runtime::system_end_point / system_point at the engines' block (2048) and grid (64), and on a pass without a grid.
void test_system_point() {
  using runtime::system_end_point, runtime::system_point;
  CHECK_EQ(system_end_point(4000, 2048, 64), 3968u);
  CHECK_EQ(system_end_point(4000, 2048, 1), 2048u);
  CHECK_EQ(system_end_point(0, 2048, 64), 0u);
  CHECK_EQ(system_point(3968, 0, 4100, 2048, 64), 3968u);
  CHECK_EQ(system_point(3968, 0, 3968, 2048, 64), 0u);      // nothing of the prompt after it
  CHECK_EQ(system_point(512, 0, 9000, 2048, 64), 512u);     // a quarter of a block to read
  CHECK_EQ(system_point(448, 0, 9000, 2048, 64), 0u);       // fewer
  CHECK_EQ(system_point(3968, 3456, 9000, 2048, 64), 3968u);
  CHECK_EQ(system_point(3968, 3520, 9000, 2048, 64), 0u);   // restored to within a quarter of a block of it
  CHECK_EQ(system_point(3968, 5000, 9000, 2048, 64), 0u);   // restored past it
  CHECK_EQ(system_point(2048, 0, 4096, 2048, 1), 2048u);    // no grid: a whole block after it too
  CHECK_EQ(system_point(2048, 0, 4095, 2048, 1), 0u);
  std::printf("system point: on the grid, from a quarter of a block on OK\n");
}

// Memory in regions of 940 B that go back to the system one at a time, as b70-serve's pinned pieces do.
struct RegionAlloc : server::HostAlloc {
  static constexpr size_t kRegion = 940;
  struct Region {
    size_t used = 0, live = 0;
    bool held = true;
  };
  std::vector<Region> r;
  std::map<const void*, std::pair<size_t, size_t>> at;   // allocation -> its region and size
  explicit RegionAlloc(size_t n) : r(n) {}
  ~RegionAlloc() override { CHECK(at.empty()); }
  void* alloc(size_t n) override {
    for (size_t i = 0; i < r.size(); ++i) {
      if (!r[i].held || r[i].used + n > kRegion) continue;
      r[i].used += n;
      ++r[i].live;
      void* p = std::malloc(n);
      at[p] = {i, n};
      return p;
    }
    return nullptr;
  }
  void free(void* p, size_t n) override {
    const auto it = at.find(p);
    CHECK(it != at.end() && it->second.second == n);
    r[it->second.first].used -= n;
    --r[it->second.first].live;
    at.erase(it);
    std::free(p);
  }
  size_t regions() const override { return r.size(); }
  size_t held_bytes() const override { return size_t(std::ranges::count_if(r, &Region::held)) * kRegion; }
  size_t region_of(const void* p) const override { return at.at(p).first; }
  size_t region_live(size_t i) const override { return r[i].live; }
  size_t region_bytes(size_t i) const override { return r[i].held ? kRegion : 0; }
  void give_back(size_t i) override {
    CHECK(r[i].held && r[i].live == 0);
    r[i].held = false;
  }
  bool take_back() override {
    const auto it = std::ranges::find(r, false, &Region::held);
    if (it == r.end()) return false;
    it->held = true;
    return true;
  }
};

// A machine short of memory gets the store's regions back one a look, the one used longest ago first; what is in use
// stays; what is left restores as before; with room again the regions come back.
void test_ease() {
  constexpr uint64_t kGiB = uint64_t(1) << 30;
  RegionAlloc m(6);
  PrefixCache c(6 * RegionAlloc::kRegion, kState, kKv, kB, m);
  uint64_t free_gib = 20;
  c.set_host_memory([&] { return common::HostMemory{128 * kGiB, free_gib * kGiB, true}; });
  std::vector<Ids> s;
  for (uint32_t i = 0; i < 6; ++i) {   // a session of 109 ids: 27 blocks of 32 B and a snapshot of 64 + 8 B, 936 B
    s.push_back(seq(109, 500 + i));
    store(c, s.back(), 109, true);
    c.release();
  }
  const auto held = [&](uint32_t i) {
    bool snap = false;
    return c.holds(s[i], 109, &snap) == 27 && snap;
  };
  CHECK(!c.ease());
  for (uint32_t i = 0; i < 6; ++i) CHECK(held(i) && m.region_live(i) == 29);
  Ids turn = s[0];
  turn.push_back(7);
  CHECK_EQ(c.plan(turn, {}, false).restart, 109u);   // the first session is used again: the second is now the oldest
  c.release();
  const uint64_t kept = c.keep(s[2], 109);
  PrefixCache::Aside aside;
  free_gib = 3;
  CHECK(!c.ease());
  CHECK(!held(1) && held(0) && held(2) && m.region_bytes(1) == 0);
  CHECK_EQ(c.budget(), 5 * RegionAlloc::kRegion);
  CHECK(!c.ease());   // the third is held: the fourth goes
  CHECK(held(2) && !held(3));
  free_gib = 7;       // enough, and the machine does not swap
  CHECK(!c.ease());
  CHECK_EQ(c.budget(), 4 * RegionAlloc::kRegion);
  CHECK(c.set_aside(20, &aside));   // a paused request's session: it takes an evicted one's room and is never dropped
  const size_t in = m.region_of(aside.state);
  free_gib = 1;
  while (!c.ease()) {
  }
  CHECK(held(2) && m.region_bytes(in) != 0);
  CHECK(c.budget() <= 2 * RegionAlloc::kRegion);
  turn = s[2];
  turn.push_back(7);
  CHECK_EQ(c.plan(turn, {}, false).restart, 109u);   // what stayed restores as before
  c.release();
  c.unkeep(kept);
  c.free_aside(&aside);
  CHECK(!c.ease());
  free_gib = 12;
  for (int i = 0; i < 8; ++i) CHECK(!c.ease());
  CHECK_EQ(c.budget(), 6 * RegionAlloc::kRegion);
  store(c, s[5], 109, true);
  c.release();
  CHECK(held(5));
  std::printf("ease: a machine short of memory gets the oldest regions back, one a look, and none that is in use OK\n");
}

// Chats whose snapshots fill the store, on a grid of 2: a chat of 15 ids leaves one at the block ends 4, 8 and 12, at
// the grid point 14 and at its request's end 15.
constexpr size_t kChat = 3 * kB * kKv + 5 * kState + (2 + 3) * kKv;

PrefixCache chats(size_t budget, server::HostAlloc& m) { return {budget, kState, kKv, kB, m, {}, 0, /*grid=*/2}; }

void chat(PrefixCache& c, const Ids& ids, uint32_t from = 0) {
  for (const uint32_t e : {4u, 8u, 12u, 14u, 15u}) {
    if (e <= from) continue;
    store(c, ids, e, /*anywhere=*/e == 15);
    c.release();
  }
}

void one_block(PrefixCache& c, uint32_t base) {   // a chat of one block and its snapshot: 96 B
  store(c, seq(4, base), 4);
  c.release();
}

bool has(const PrefixCache& c, const Ids& ids, uint32_t end) {
  bool snap = false;
  c.holds(ids, end, &snap);
  return snap;
}

// Where a turn that keeps the first `n` ids of a chat starts.
uint32_t starts(PrefixCache& c, const Ids& ids, uint32_t n) {
  const Ids p = cat(head(ids, n), seq(3, 90000));
  const PrefixCache::Plan pl = c.plan(p, {}, false);
  check_plan(pl, p);
  c.release();
  return pl.restart;
}

// Two chats in a store that cannot hold every snapshot of both: each loses its earlier ones, the oldest first, and both
// go on where they ended, or at the snapshot before it with the end rewritten. The one before the prompt's last points
// goes when no earlier one is left. With room nothing goes; with only the last two of each left the order is the last
// use's.
void test_old_snapshots() {
  const Ids a = seq(15, 100), b = seq(15, 1000);
  MallocAlloc m;
  {
    PrefixCache c = chats(2 * kChat, m);
    chat(c, a);
    chat(c, b);
    CHECK_EQ(c.bytes_used(), 2 * kChat);
    CHECK_EQ(c.entries(), size_t(2 * (3 + 5)));
    for (const Ids& s : {a, b})
      for (const auto& [n, at] : {std::pair{15u, 15u}, std::pair{14u, 14u}, std::pair{13u, 12u}, std::pair{9u, 8u},
                                   std::pair{5u, 4u}})
        CHECK_EQ(starts(c, s, n), at);
  }
  {
    PrefixCache c = chats(2 * (kChat - 2 * kState), m);   // three snapshots a chat
    chat(c, a);
    chat(c, b);
    CHECK_EQ(c.bytes_used(), c.budget());
    for (const Ids& s : {a, b})
      for (const auto& [n, at] : {std::pair{15u, 15u}, std::pair{14u, 14u}, std::pair{13u, 12u}, std::pair{9u, 0u}})
        CHECK_EQ(starts(c, s, n), at);
  }
  PrefixCache c = chats(2 * (kChat - 2 * kState) - kState, m);
  chat(c, a);
  chat(c, b);
  CHECK(!has(c, a, 12) && has(c, a, 14) && has(c, a, 15));
  CHECK(!has(c, b, 8) && has(c, b, 12) && has(c, b, 14) && has(c, b, 15));
  one_block(c, 5000);   // b's at 12, the last earlier one, then the one unused for longest
  CHECK(!has(c, b, 12) && !has(c, a, 14));
  CHECK(has(c, a, 15) && has(c, b, 14) && has(c, b, 15));
  one_block(c, 6000);
  CHECK(!has(c, a, 15) && has(c, b, 14) && has(c, b, 15));
  CHECK_EQ(starts(c, a, 15), 0u);
  CHECK_EQ(starts(c, b, 15), 15u);
  std::printf("earlier snapshots: a full store drops them first, a rewritten end starts at the one before; then the "
              "last use's order OK\n");
}

// Snapshots other chats start from stay when earlier ones go: where two chats part, also before the second has stored
// one of its own, and the end of a system prompt that a second chat brought. A prompt's end that only the same prompt
// whole starts at is an earlier one once the request's end is stored, and takes no other's place.
void test_shared_snapshots() {
  const Ids a = seq(15, 100), f = cat(head(a, 9), seq(6, 7000));
  MallocAlloc m;
  for (const bool stored : {false, true}) {
    PrefixCache c = chats(kChat + (stored ? kChat - 2 * (kB * kKv + kState) : 0), m);
    chat(c, a);
    CHECK_EQ(starts(c, f, 15), 8u);
    if (stored) chat(c, f, 8);
    one_block(c, 5000);
    if (stored) one_block(c, 6000);
    CHECK(!has(c, a, 4) && has(c, a, 8) && !has(c, a, 12) && !has(c, f, 12));
    CHECK_EQ(starts(c, f, 9), 8u);
    CHECK_EQ(starts(c, a, 15), 15u);
    if (stored) CHECK_EQ(starts(c, f, 15), 15u);
  }
  enum { OneChat, SecondChat, SecondChatFirst };   // the system prompt's end is 8; when its second call comes
  for (const int how : {OneChat, SecondChat, SecondChatFirst}) {
    PrefixCache c = chats(kChat, m);
    if (how == SecondChatFirst) CHECK(!c.used(a, 8) && c.used(f, 8));
    chat(c, a);
    if (how != SecondChatFirst) CHECK(!c.used(a, 8));
    if (how == SecondChat) CHECK(c.used(f, 8));
    chat(c, a);   // stored already: each used in turn
    one_block(c, 5000);
    CHECK(!has(c, a, 4) && has(c, a, 14) && has(c, a, 15));
    CHECK_EQ(has(c, a, 8), how != OneChat);
    CHECK_EQ(has(c, a, 12), how == OneChat);
  }
  constexpr size_t kHead = 8;
  PrefixCache c(kChat, kState, PrefixCache::KvBytesFn([](uint32_t n) { return size_t(n) * kKv; }), kB, m, {}, 0, kHead,
                /*grid=*/2);
  for (const uint32_t e : {4u, 8u, 12u, 13u, 15u}) {   // the prompt's end 13 with its head image
    c.commit(c.reserve(a, e, e % kB == 0, e == 13, e == 15));
    c.release();
  }
  CHECK_EQ(c.bytes_used(), c.budget());
  one_block(c, 5000);
  CHECK(!has(c, a, 4) && !has(c, a, 13));
  CHECK(has(c, a, 8) && has(c, a, 12) && has(c, a, 15));
  std::printf("shared snapshots: where chats part and a system prompt's end stay when earlier ones go OK\n");
}

// Sixteen chats of 17,000 ids read one after the other at Qwen3.8's sizes on two cards (bf16 KV, the state with the
// drafter's ring), in 32 GiB of pinned pieces: every next turn of every chat starts where the chat ended, though their
// snapshots alone would take more.
void test_sixteen_chats() {
  constexpr uint32_t kBlk = 2048, kChats = 16, kTurns = 4;
  constexpr size_t kPos = 65536, kSt = size_t(150994944) + 31457280 + 41943040, kBudget = size_t(32) << 30;
  PieceAlloc m(kBudget);
  PrefixCache c(kBudget, kSt, kPos, kBlk, m, {}, 0, runtime::kRestoreGrid);
  std::vector<Ids> s;
  for (uint32_t i = 0; i < kChats; ++i) s.push_back(seq(17000 + 37 * i, 1000000 * (i + 1)));
  size_t snapshots = 0;
  for (uint32_t turn = 0; turn < kTurns; ++turn)
    for (Ids& ids : s) {
      uint32_t at = 0;
      if (turn != 0) {
        const uint32_t end = uint32_t(ids.size());
        ids = cat(ids, seq(200, ids[0] + 100000 * turn));
        at = c.plan(ids, {}, false).restart;
        c.release();
        CHECK_EQ(at, end);
      }
      const auto put = [&](uint32_t end, bool anywhere) {
        c.commit(c.reserve(ids, end, end % kBlk == 0, false, anywhere));
        c.release();
        CHECK(has(c, ids, end));
        ++snapshots;
      };
      for (const uint32_t n = uint32_t(ids.size()); at < n;) {
        at = uint32_t(runtime::prefill_snapshot_point(at, n, 2 * kBlk, kBlk, /*tail=*/1));
        if (at < n) put(at, false);
      }
      ids = cat(ids, seq(300, ids[0] + 100000 * turn + 50000));   // the answer
      put(uint32_t(ids.size()), true);
    }
  CHECK(snapshots * kSt > c.budget());
  CHECK(c.bytes_used() <= c.budget());
  std::printf("sixteen chats: %zu snapshots of %.1f MB stored over %u turns, every turn starts where its chat ended "
              "(%.2f of %.2f GB) OK\n", snapshots, kSt / 1e6, kTurns, c.bytes_used() / 1e9, c.budget() / 1e9);
}

// A machine short of memory: a snapshot that later ones stand in for does not keep the region it lies in, however late
// it was used. The region of the chat used longest ago goes, not the one of a chat used since.
void test_ease_old_snapshots() {
  constexpr uint64_t kGiB = uint64_t(1) << 30;
  RegionAlloc m(3);
  PrefixCache c(3 * RegionAlloc::kRegion, kState, kKv, kB, m);
  uint64_t free_gib = 20;
  c.set_host_memory([&] { return common::HostMemory{128 * kGiB, free_gib * kGiB, true}; });
  const Ids n = seq(3, 100), o = seq(99, 1000), used_since = seq(108, 2000);
  const auto put = [&](const Ids& ids, uint32_t end) {
    store(c, ids, end);
    c.release();
  };
  put(n, 1);              // 72 B, beside o's 856 in the first region
  put(o, 99);
  put(used_since, 108);   // 928 B: the second
  CHECK_EQ(starts(c, n, 1), 1u);
  put(n, 2);              // the third
  put(n, 3);
  CHECK(m.region_live(0) == 28 && m.region_live(1) == 28 && m.region_live(2) == 4);
  free_gib = 3;
  CHECK(!c.ease());
  CHECK(m.region_bytes(0) == 0 && m.region_bytes(1) != 0 && m.region_bytes(2) != 0);
  CHECK(!has(c, n, 1) && !has(c, o, 99));
  CHECK_EQ(starts(c, used_since, 108), 108u);
  CHECK_EQ(starts(c, n, 3), 3u);
  std::printf("ease: an earlier snapshot does not hold its region OK\n");
}

// Custom low-memory floor (Mistral 5 with explicit --ram-gb leaving ~3 GiB free):
// stays resident at 3 GiB free, eases below 1.5 GiB, and reclaims once 3.5 GiB+ is free.
void test_ease_custom_low() {
  constexpr uint64_t kGiB = uint64_t(1) << 30;
  RegionAlloc m(2);
  PrefixCache c(2 * RegionAlloc::kRegion, kState, kKv, kB, m);
  c.set_host_low(uint64_t(1536) << 20);
  uint64_t free_mib = 3072;
  c.set_host_memory([&] { return common::HostMemory{32 * kGiB, free_mib << 20, true}; });
  const Ids a = seq(109, 900);
  store(c, a, 109, true);
  c.release();
  CHECK(!c.ease());
  CHECK_EQ(c.budget(), 2 * RegionAlloc::kRegion);
  free_mib = 1024;
  CHECK(!c.ease());
  CHECK_EQ(c.budget(), RegionAlloc::kRegion);
  free_mib = 3584;
  CHECK(!c.ease());
  CHECK_EQ(c.budget(), 2 * RegionAlloc::kRegion);
  std::printf("ease: custom host_low floor holds at 3 GiB, eases at 1 GiB, recovers at 3.5 GiB OK\n");
}

int main() {
  test_ease_custom_low();
  test_used();
  test_old_snapshots();
  test_shared_snapshots();
  test_sixteen_chats();
  test_ease_old_snapshots();
  test_system_point();
  test_reserved_together();
  test_grid();
  test_prompt_pass_only();
  test_keep();
  test_pinned_pieces();
  test_ease();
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
