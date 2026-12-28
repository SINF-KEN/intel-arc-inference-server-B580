// the prefix cache's disk tier, host only (src/server/prefix_disk.{h,cc} and PrefixCache::enable_disk), over a
// temporary directory. Block = 4 positions, state 64 B, KV 8 B per position, as in prefix_cache_test: every stored byte
// is a function of the ids it covers, so a plan read back from disk is checked against the prompt - a wrong hit, a
// torn read or a stale file shows as a mismatch.
#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "server/prefix_cache.h"

namespace {

namespace fs = std::filesystem;
using server::DiskConfig;
using server::PrefixCache;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kB = 4;
constexpr size_t kState = 64, kKv = 8;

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

uint64_t prefix_hash(const Ids& ids, uint32_t n) {
  uint64_t h = 1469598103934665603ull;
  for (uint32_t i = 0; i < n; ++i) h = (h ^ ids[i]) * 1099511628211ull;
  return h;
}

void store(PrefixCache& c, const Ids& ids, uint32_t end) {
  const PrefixCache::Slot s = c.reserve(ids, end, end % kB == 0, false, false, /*ring_from=*/end / 2);
  if (s.state) {
    std::memset(s.state, 0, kState);
    const uint64_t h = prefix_hash(ids, end);
    std::memcpy(s.state, &h, 8);
  }
  for (const auto& p : s.kv)
    for (uint32_t q = p.begin; q < p.end; ++q) {
      const uint64_t h = prefix_hash(ids, q + 1);
      std::memcpy(static_cast<uint8_t*>(p.host) + size_t(q - p.begin) * kKv, &h, kKv);
    }
  c.commit(s);
}

void prefill(PrefixCache& c, const Ids& ids) {
  const uint32_t len = uint32_t(ids.size());
  for (uint32_t e = kB; e < len; e += kB) store(c, ids, e);
  store(c, ids, len);
  c.release();
}

// The plan's state and runs hold exactly the prompt's data.
void check_plan(const PrefixCache::Plan& p, const Ids& prompt) {
  CHECK(p.restart + 1 <= prompt.size());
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

struct TempDir {
  std::string path;
  TempDir() {
    const char* tmp = std::getenv("TMPDIR");
    std::string t = std::string(tmp && *tmp ? tmp : "/tmp") + "/prefix_disk_test.XXXXXX";
    CHECK(::mkdtemp(t.data()) != nullptr);
    path = t;
  }
  ~TempDir() { fs::remove_all(path); }
  DiskConfig config(size_t cap = size_t(1) << 30, const char* model = "model-a") const {
    DiskConfig c;
    c.dir = path;
    c.cap_bytes = cap;
    c.model = model;
    c.cap_why = "test";
    return c;
  }
  // every *.kv file of every namespace
  std::vector<fs::path> files() const {
    std::vector<fs::path> out;
    std::error_code gone;
    for (fs::recursive_directory_iterator it(path, gone), end; !gone && it != end; it.increment(gone))
      if (it->path().extension() == ".kv" && it->is_regular_file(gone)) out.push_back(it->path());
    std::sort(out.begin(), out.end());
    return out;
  }
  uint64_t bytes() const {
    uint64_t n = 0;
    std::error_code gone;   // the pruner may delete a file as it is counted
    for (const auto& f : files()) n += fs::file_size(f, gone) * !gone;
    return n;
  }
};

template <class F>
void wait_for(const char* what, F done) {
  for (int i = 0; i < 15000; ++i) {   // 30 s: fdatasync on a busy disk takes seconds
    if (done()) return;
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  std::fprintf(stderr, "timed out waiting for %s\n", what);
  std::exit(1);
}

// A session of `n` ids stored: five entries for ten ids (blocks 4 and 8, snapshots 4, 8 and 10).
constexpr size_t kEntries10 = 5;

// An entry written through is there after a restart: a new cache on the same directory rebuilds the tree from the
// headers and restores the same plan, with the same bytes.
void test_restart() {
  TempDir dir;
  const Ids a = seq(10, 100), b = cat(a, seq(5, 900));
  PrefixCache::Plan before;
  std::vector<std::vector<uint8_t>> kv_before;   // the first cache's bytes, kept past its memory
  std::vector<uint8_t> state_before;
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == kEntries10; });
    before = c.plan(b, {}, false);
    CHECK(before.kind == PrefixCache::Plan::Restore && before.restart == 10);
    check_plan(before, b);
    CHECK_EQ(before.disk_entries, 0u);   // all of it in RAM
    for (const auto& r : before.kv) {
      const auto* p = static_cast<const uint8_t*>(r.host);
      kv_before.emplace_back(p, p + size_t(r.end - r.begin) * kKv);
    }
    state_before.assign(static_cast<const uint8_t*>(before.state), static_cast<const uint8_t*>(before.state) + kState);
    c.release();
  }
  CHECK_EQ(dir.files().size(), kEntries10);
  MallocAlloc m;
  {
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    CHECK_EQ(c.entries(), size_t(0));
    CHECK_EQ(c.disk_entries(), kEntries10);
    const PrefixCache::Plan after = c.plan(b, {}, false);
    CHECK(after.kind == PrefixCache::Plan::Restore && after.restart == before.restart && after.kv_from == 0);
    CHECK(before.ring_from == 5 && after.ring_from == 5);
    CHECK_EQ(after.disk_entries, uint32_t(kEntries10 - 2));   // the snapshot at 10 and the two blocks under it
    CHECK(after.disk_bytes > 0);
    check_plan(after, b);
    CHECK_EQ(after.kv.size(), before.kv.size());
    for (size_t i = 0; i < after.kv.size(); ++i) {
      CHECK_EQ(after.kv[i].end, before.kv[i].end);
      CHECK(std::memcmp(after.kv[i].host, kv_before[i].data(), kv_before[i].size()) == 0);
    }
    CHECK(std::memcmp(after.state, state_before.data(), kState) == 0);
    c.release();
    // a prompt that diverges at 9 restores the snapshot at 8
    Ids d = a;
    d[9] = 77;
    const PrefixCache::Plan p8 = c.plan(cat(d, seq(3, 800)), {}, false);
    CHECK(p8.kind == PrefixCache::Plan::Restore && p8.restart == 8);
    check_plan(p8, cat(d, seq(3, 800)));
    c.release();
  }
  CHECK(m.live.empty());
  std::printf("restart: a new cache on the directory restores the same plan from disk, bytes equal OK\n");
}

// An entry evicted from RAM keeps its file, stays in the tree as a stub and a later plan reads it back - through RAM,
// evicting what has been used least.
void test_evict_and_promote() {
  TempDir dir;
  MallocAlloc m;
  const Ids a = seq(10, 100), b = seq(10, 5000);
  PrefixCache c(300, kState, kKv, kB, m);   // one session of ten ids fits, not two
  c.enable_disk(dir.config());
  prefill(c, a);
  wait_for("a's writes", [&] { return c.disk_entries() == kEntries10; });
  prefill(c, b);
  wait_for("b's writes", [&] { return c.disk_entries() == 2 * kEntries10; });
  CHECK(c.entries() < 2 * kEntries10);       // a's entries went to disk only
  CHECK(c.bytes_used() <= c.budget());
  const Ids again = cat(a, seq(3, 700));
  const PrefixCache::Plan p = c.plan(again, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
  CHECK(p.disk_entries >= 1);
  check_plan(p, again);
  CHECK(c.bytes_used() <= c.budget());
  c.release();
  CHECK_EQ(dir.files().size(), 2 * kEntries10);   // nothing was lost on the way
  std::printf("evict: RAM eviction keeps the disk copy, a later plan promotes it (%u entries, %zu B read) OK\n",
              p.disk_entries, p.disk_bytes);
}

// A full RAM tier drops a chat's earlier snapshots before another chat's only one, though that was used longer ago;
// they are still on disk and a turn that starts there reads one back.
void test_old_snapshots() {
  TempDir dir;
  MallocAlloc m;
  const Ids b = seq(4, 5000), a = seq(15, 100), x = seq(4, 9000);
  constexpr size_t kOne = kB * kKv + kState;   // a block and its snapshot
  PrefixCache c(kOne + 3 * kOne + kState + 3 * kKv, kState, kKv, kB, m);   // b's, and a's at 4, 8, 12 and 15
  c.enable_disk(dir.config());
  prefill(c, b);
  prefill(c, a);
  CHECK_EQ(c.bytes_used(), c.budget());
  wait_for("the writes", [&] { return c.disk_entries() == 2 + 7; });
  prefill(c, x);
  for (const Ids& s : {b, a}) {
    const Ids next = cat(s, seq(3, 700));
    const PrefixCache::Plan p = c.plan(next, {}, false);
    CHECK_EQ(p.restart, uint32_t(s.size()));
    CHECK_EQ(p.disk_entries, 0u);   // all of it in RAM
    check_plan(p, next);
    c.release();
  }
  const Ids rewritten = cat(Ids(a.begin(), a.begin() + 9), seq(3, 800));
  const PrefixCache::Plan p = c.plan(rewritten, {}, false);
  CHECK_EQ(p.restart, 8u);
  CHECK_EQ(p.disk_entries, 1u);
  check_plan(p, rewritten);
  c.release();
  CHECK(c.bytes_used() <= c.budget());
  std::printf("earlier snapshots: they leave RAM first and come back from disk OK\n");
}

// A promotion larger than the RAM tier: the plan restores from an earlier point that fits, or runs cold - and returns.
void test_too_big_for_ram() {
  TempDir dir;
  const Ids a = seq(20, 100), prompt = cat(a, seq(2, 900));
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == 5 + 5; });   // blocks and snapshots at 4, 8, 12, 16 and 20
  }
  const size_t entries = dir.files().size();
  CHECK(entries >= 9);
  MallocAlloc m;
  PrefixCache c(150, kState, kKv, kB, m);   // a snapshot and two blocks at most
  c.enable_disk(dir.config());
  CHECK_EQ(c.disk_entries(), entries);
  const PrefixCache::Plan p = c.plan(prompt, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore);
  CHECK(p.restart < 20 && p.restart >= 4);
  check_plan(p, prompt);
  CHECK(c.bytes_used() <= c.budget());
  c.release();
  PrefixCache tiny(40, kState, kKv, kB, m);   // not even a snapshot: cold
  tiny.enable_disk(dir.config());
  const PrefixCache::Plan q = tiny.plan(prompt, {}, false);
  CHECK(q.kind == PrefixCache::Plan::Cold);
  tiny.release();
  std::printf("too big: a restore larger than the RAM tier falls back (restart %u of 20), and to cold when nothing fits OK\n",
              p.restart);
}

// A damaged payload is found by its checksum at promotion: the plan falls back to the next best restore point, the
// file is deleted and the entry never hits again. A truncated file never gets that far: the scan drops it.
void test_damaged_files() {
  TempDir dir;
  const Ids a = seq(10, 100), prompt = cat(a, seq(3, 900));
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == kEntries10; });
  }
  fs::path snap10, snap8;
  for (const auto& f : dir.files()) {
    const std::string n = f.filename().string();
    if (n.rfind("s-0000000a-", 0) == 0) snap10 = f;
    if (n.rfind("s-00000008-", 0) == 0) snap8 = f;
  }
  CHECK(!snap10.empty() && !snap8.empty());
  {   // one flipped byte in the payload
    const int fd = ::open(snap10.c_str(), O_RDWR);
    CHECK(fd >= 0);
    uint8_t byte = 0;
    CHECK(::pread(fd, &byte, 1, off_t(fs::file_size(snap10) - 1)) == 1);
    byte ^= 0x40;
    CHECK(::pwrite(fd, &byte, 1, off_t(fs::file_size(snap10) - 1)) == 1);
    ::close(fd);
  }
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    CHECK_EQ(c.disk_entries(), kEntries10);   // the header is fine
    const PrefixCache::Plan p = c.plan(prompt, {}, false);
    CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 8);   // the next best
    check_plan(p, prompt);
    c.release();
    CHECK(!fs::exists(snap10));
    CHECK_EQ(c.disk_entries(), kEntries10 - 1);
    const PrefixCache::Plan again = c.plan(prompt, {}, false);   // and it stays a miss
    CHECK(again.kind == PrefixCache::Plan::Restore && again.restart == 8);
    c.release();
  }
  fs::resize_file(snap8, fs::file_size(snap8) - 3);   // a torn write that was renamed anyway
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    CHECK(!fs::exists(snap8));            // deleted at start
    CHECK_EQ(c.disk_entries(), kEntries10 - 2);
    const PrefixCache::Plan p = c.plan(prompt, {}, false);
    CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 4);
    check_plan(p, prompt);
    c.release();
  }
  {   // a file that vanished between the scan and the restore (pruned by another process)
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    for (const auto& f : dir.files())
      if (f.filename().string().rfind("b-00000004-", 0) == 0) fs::remove(f);
    const PrefixCache::Plan p = c.plan(prompt, {}, false);
    CHECK(p.kind == PrefixCache::Plan::Cold);   // nothing below the first block survives
    c.release();
    CHECK_EQ(c.entries(), size_t(0));
  }
  std::printf("damaged: a flipped byte, a truncated file and a vanished file are misses, never a wrong restore OK\n");
}

// Another namespace never hits: the KV form, the state size, the model and a drafter each make their own.
void test_namespaces() {
  TempDir dir;
  const Ids a = seq(10, 100), prompt = cat(a, seq(3, 900));
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m, {}, /*kv_form=*/0);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == kEntries10; });
  }
  const auto restores = [&](PrefixCache& c, const DiskConfig& cfg) {
    c.enable_disk(cfg);
    const bool hit = c.disk_entries() != 0;
    const PrefixCache::Plan p = c.plan(prompt, {}, false);
    c.release();
    return hit || p.kind == PrefixCache::Plan::Restore;
  };
  MallocAlloc m;
  {
    PrefixCache c(1 << 20, kState, kKv, kB, m, {}, 0);
    CHECK(restores(c, dir.config()));   // the control: the same sizes, form and model do hit
  }
  {
    PrefixCache c(1 << 20, kState, kKv, kB, m, {}, /*kv_form=*/1);
    CHECK(!restores(c, dir.config()));
  }
  {
    PrefixCache c(1 << 20, kState + 8, kKv, kB, m, {}, 0);
    CHECK(!restores(c, dir.config()));
  }
  {
    PrefixCache c(1 << 20, kState, kKv + 8, kB, m, {}, 0);
    CHECK(!restores(c, dir.config()));
  }
  {
    PrefixCache c(1 << 20, kState, kKv, kB * 2, m, {}, 0);
    CHECK(!restores(c, dir.config()));
  }
  {
    PrefixCache c(1 << 20, kState, kKv, kB, m, {}, 0);
    CHECK(!restores(c, dir.config(size_t(1) << 30, "model-b")));
  }
  CHECK_EQ(dir.files().size(), kEntries10);   // the other namespaces' caches left this one's files alone
  std::printf("namespaces: another KV form, state size, KV size, block, or model never hits OK\n");
}

// Ids at or above 2^31 (an image position's key) are stored and compared as full u32.
void test_wide_ids() {
  TempDir dir;
  Ids a = seq(10, 0x80000000u - 3);
  a[9] = 0xFFFFFFFFu;
  const Ids prompt = cat(a, seq(3, 0xFFFFFF00u));
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == kEntries10; });
  }
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  c.enable_disk(dir.config());
  CHECK_EQ(c.disk_entries(), kEntries10);
  const PrefixCache::Plan p = c.plan(prompt, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
  check_plan(p, prompt);
  c.release();
  Ids near = prompt;   // the same ids but for the one that differs in the top bit
  near[2] ^= 0x80000000u;
  const PrefixCache::Plan q = c.plan(near, {}, false);
  CHECK(q.kind == PrefixCache::Plan::Cold || q.restart < 4);
  c.release();
  std::printf("wide ids: ids >= 2^31 round-trip through the files and are compared whole OK\n");
}

// Colliding chain values (the tree's own hash the same everywhere) never give a wrong hit through the disk either:
// the files are found by their own chain and checked against the ids, and a restore is the prompt's own bytes.
void test_collision() {
  TempDir dir;
  const PrefixCache::HashFn flat = [](uint64_t, const uint32_t*, size_t) -> uint64_t { return 7; };
  const Ids a = seq(10, 100), b = seq(10, 5000);
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m, flat);
    c.enable_disk(dir.config());
    prefill(c, a);
    prefill(c, b);
    wait_for("the writes", [&] { return c.disk_entries() == 2 * kEntries10; });
  }
  CHECK_EQ(dir.files().size(), 2 * kEntries10);   // two sessions, two sets of files, though every hash is the same
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m, flat);
  c.enable_disk(dir.config());
  CHECK_EQ(c.disk_entries(), 2 * kEntries10);
  for (const Ids& s : {a, b}) {
    const Ids prompt = cat(s, seq(3, 900));
    const PrefixCache::Plan p = c.plan(prompt, {}, false);
    CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 10);
    check_plan(p, prompt);                         // this prompt's own bytes, not the other session's
    c.release();
  }
  const Ids other = cat(seq(10, 77), seq(3, 900));
  const PrefixCache::Plan p = c.plan(other, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Cold);
  c.release();
  std::printf("collision: with every hash equal each session restores its own bytes from disk, an unrelated prompt nothing OK\n");
}

// Reading a deeper restore point in makes room by evicting, and the least recently used leaf may be a shallower
// candidate of the same plan with no file of its own (its write was skipped), which leaves the tree. When the deeper
// reads then fail (their files are gone), the plan falls back to that candidate: it must still be there and restored.
void test_fallback_after_eviction() {
  TempDir dir;
  const Ids a = seq(10, 100), prompt = cat(a, seq(3, 900));
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == kEntries10; });
  }
  MallocAlloc m;
  // the two blocks and the snapshot at 10 (32 + 32 + 80 B) fit beside the snapshot at 6 (80 B) but for one byte
  PrefixCache c(32 + 32 + 80 + 80 - 1, kState, kKv, kB, m);
  DiskConfig cfg = dir.config();
  cfg.queue_writes = 0;                   // nothing new is written: the snapshot at 6 stays in RAM only
  c.enable_disk(cfg);
  store(c, a, 6);
  c.release();
  CHECK_EQ(c.entries(), size_t(1));
  for (const auto& f : dir.files()) {    // the snapshots at 8 and 10 vanish after the scan
    const std::string n = f.filename().string();
    if (n.rfind("s-0000000a-", 0) == 0 || n.rfind("s-00000008-", 0) == 0) fs::remove(f);
  }
  const PrefixCache::Plan p = c.plan(prompt, {}, false);
  CHECK(p.kind == PrefixCache::Plan::Restore && p.restart == 6);
  check_plan(p, prompt);
  c.release();
  std::printf("fallback after eviction: a failed deeper read falls back to the file-less snapshot it would have "
              "evicted OK\n");
}

// A block with no file (here larger than the whole cap, so never written) whose snapshot has a file and went to disk:
// only the block leads to that stub, so when RAM is needed the block goes and the stub with it - before, the block
// could never be evicted and a third session found no room.
void test_parent_without_file() {
  TempDir dir;
  MallocAlloc m;
  constexpr size_t kState8 = 8, kWideKv = 1024;   // a block's file is over 4 KB, a block-end snapshot's under 200 B
  PrefixCache c(2 * (kB * kWideKv + kState8), kState8, kWideKv, kB, m);   // two sessions of one block each
  c.enable_disk(dir.config(2048));
  const Ids a = seq(4, 100), b = seq(4, 5000), d = seq(4, 9000);
  const auto put = [&](const Ids& ids) {
    const PrefixCache::Slot s = c.reserve(ids, kB, true);
    c.commit(s);
    c.release();
  };
  put(a);
  put(b);
  wait_for("the snapshots' writes", [&] { return c.disk_entries() == 2; });
  put(d);
  bool snap = false;
  CHECK_EQ(c.holds(d, kB, &snap), 1u);
  CHECK(snap);
  CHECK_EQ(c.holds(a, kB, &snap), 0u);   // a's block went, and its snapshot with it
  CHECK(!snap);
  CHECK(c.bytes_used() <= c.budget());
  wait_for("d's snapshot", [&] { return c.disk_entries() == 2; });
  CHECK_EQ(dir.files().size(), size_t(2));   // a's snapshot file deleted, b's and d's kept
  std::printf("parent without a file: evicted with the stub under it, the next session stored OK\n");
}

// An entry whose parent went while its file was being written loses the file when the write is reaped - but a newer
// entry of the same ids, stored meanwhile and written under the same name, keeps it. The writer is held on a named
// pipe in place of another entry's temporary file, so both writes finish before the cache reaps either.
void test_dead_write_same_name() {
  TempDir dir;
  const Ids a = seq(10, 100), x = seq(4, 7000), y = seq(4, 8000);
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, Ids(a.begin(), a.begin() + 4));
    wait_for("the writes", [&] { return c.disk_entries() == 2; });   // the block at 4 and the snapshot at 4
  }
  const fs::path ns = dir.files()[0].parent_path();
  const auto block_file = [&](const Ids& ids) {
    server::DiskMeta meta;
    meta.end = kB;
    meta.id = server::disk_chain(0, ids.data(), kB);
    return ns / server::disk_file_name(meta);
  };
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  c.enable_disk(dir.config());
  const fs::path fifo = ns / ("." + block_file(x).filename().string() + ".tmp");
  CHECK(::mkfifo(fifo.c_str(), 0644) == 0);
  store(c, x, kB);                       // the writer blocks opening x's block's temporary file
  store(c, a, 6);                        // the snapshot at 6 under a's block (on disk only), queued behind it
  c.release();
  fs::remove(block_file(a));             // a's block's file vanishes: the plan's read of it kills the snapshot at 6
  const Ids prompt = cat(a, seq(3, 900));
  CHECK(c.plan(prompt, {}, false).kind == PrefixCache::Plan::Cold);
  c.release();
  store(c, a, 6);                        // a new block and snapshot at 6, the snapshot under the dead one's name
  c.release();
  store(c, y, kB);                       // queued last: its file says the writer is done
  c.release();
  const int fd = ::open(fifo.c_str(), O_RDONLY);   // let the writer go (x's block cannot be written to a pipe)
  CHECK(fd >= 0);
  char sink[4096];
  while (::read(fd, sink, sizeof sink) > 0) {
  }
  ::close(fd);
  wait_for("the writer", [&] { return fs::exists(block_file(y)); });
  CHECK(c.plan(prompt, {}, false).restart == 6);   // reaps both writes of the snapshot's name, then restores it
  c.release();
  fs::path snap6;
  for (const auto& f : dir.files())
    if (f.filename().string().rfind("s-00000006-", 0) == 0) snap6 = f;
  CHECK(!snap6.empty());                 // the live snapshot's file
  std::printf("dead write, same name: the reaped write of a dead entry leaves the newer entry's file OK\n");
}

// A stub whose file is gone when a plan reads it leaves no name behind: the pruner reports a deleted file's name when
// its pass ends, which may be after that plan, and the report then finds no entry. Here a file is put back under the
// name and pruned; a second file's prune says the pruner is past the pass that reported the first.
void test_pruned_after_missing() {
  TempDir dir;
  const Ids a = seq(4, 100);
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == 2; });   // the block at 4 and the snapshot at 4
  }
  const uint64_t session = dir.bytes();
  server::DiskMeta meta;
  meta.end = kB;
  meta.id = server::disk_chain(0, a.data(), kB);
  const fs::path block = dir.files()[0].parent_path() / server::disk_file_name(meta);
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  c.enable_disk(dir.config(session));    // the cap: what the session holds
  // An old file larger than the cap, then a session of three times the cap: one of its writes starts a prune, which
  // deletes the oldest file first.
  const auto prune = [&](const fs::path& file, uint32_t base) {
    std::ofstream(file) << std::string(session + 1, 'x');
    fs::last_write_time(file, fs::file_time_type::clock::now() - std::chrono::minutes(30));
    prefill(c, seq(12, base));
    wait_for("the prune", [&] { return !fs::exists(file); });
  };
  fs::remove(block);                     // the plan's read finds it gone: the block and the snapshot under it die
  CHECK(c.plan(cat(a, seq(3, 900)), {}, false).kind == PrefixCache::Plan::Cold);
  c.release();
  prune(block, 2000);
  prune(block.parent_path() / "b-ffffffff-0000000000000000.kv", 3000);
  (void)c.disk_entries();                // reaps the block's name
  std::printf("pruned after a missing read: the name's later report finds no entry OK\n");
}

// The writer's queue is bounded: what does not fit is skipped, never waited for, and written once a later pass over
// the entry finds room.
void test_queue_full() {
  TempDir dir;
  MallocAlloc m;
  PrefixCache c(1 << 22, kState, kKv, kB, m);
  DiskConfig cfg = dir.config();
  cfg.queue_writes = 1;
  c.enable_disk(cfg);
  const Ids a = seq(400, 100);   // 100 blocks: 200 entries offered at once
  prefill(c, a);
  CHECK_EQ(c.entries(), size_t(100 + 100));
  wait_for("the queue to empty", [&] { return c.disk_entries() > 0; });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));
  const size_t first = c.disk_entries();
  CHECK(first < c.entries());   // some were skipped
  // The next stores of the same ids offer the missing ones again.
  for (int pass = 0; pass < 15000 && c.disk_entries() < c.entries(); ++pass) {
    for (uint32_t e = kB; e < 400; e += kB) store(c, a, e);
    store(c, a, 400);
    c.release();
    std::this_thread::sleep_for(std::chrono::milliseconds(2));
  }
  CHECK_EQ(c.disk_entries(), c.entries());
  CHECK_EQ(dir.files().size(), c.entries());
  std::printf("queue full: %zu of %zu entries written at first, the rest skipped and written on a later pass OK\n", first,
              c.entries());
}

// forget_disk deletes the namespace's files; stale temporaries go at start.
void test_forget_and_temporaries() {
  TempDir dir;
  const Ids a = seq(10, 100);
  {
    MallocAlloc m;
    PrefixCache c(1 << 20, kState, kKv, kB, m);
    c.enable_disk(dir.config());
    prefill(c, a);
    wait_for("the writes", [&] { return c.disk_entries() == kEntries10; });
    c.forget_disk();
    CHECK(dir.files().empty());
  }
  fs::path ns;
  for (const auto& e : fs::directory_iterator(dir.path))
    if (e.is_directory()) ns = e.path();
  CHECK(!ns.empty());
  std::FILE* f = std::fopen((ns / ".b-00000004-00000000000000aa-00000001.kv.tmp").c_str(), "w");
  CHECK(f != nullptr);
  std::fputs("half a file", f);
  std::fclose(f);
  MallocAlloc m;
  PrefixCache c(1 << 20, kState, kKv, kB, m);
  c.enable_disk(dir.config());
  size_t tmps = 0;
  for (const auto& e : fs::directory_iterator(ns))
    if (e.path().extension() == ".tmp") ++tmps;
  CHECK_EQ(tmps, size_t(0));
  std::printf("forget: the namespace's files are deleted on request and stale temporaries at start OK\n");
}

// The file side alone: the prune deletes the oldest files first, down to 90 % of the cap, across namespaces, and tells
// the cache which of its files went; read() checks the ids, the sizes and the payload.
void test_prune_and_read() {
  TempDir dir;
  server::DiskIdentity id;
  id.model = "m";
  id.root = 5;
  id.state_bytes = 0;
  id.kv_block_bytes = 1000;
  id.block = 4;
  const auto meta = [](uint32_t n, const Ids& ids) {
    server::DiskMeta m;
    m.begin = n * 4;
    m.end = n * 4 + 4;
    m.id = 1000 + n;
    m.parent_id = 999 + n;
    m.kv_bytes = 1000;
    m.ids = ids;
    return m;
  };
  const Ids ids = {1, 0x80000000u, 3, 0xFFFFFFFFu};
  std::vector<uint8_t> payload(1000);
  for (size_t i = 0; i < payload.size(); ++i) payload[i] = uint8_t(i * 7);
  std::vector<std::string> names;
  {
    server::PrefixDisk d(dir.config(), id);
    for (uint32_t n = 0; n < 10; ++n) {
      const server::DiskMeta m = meta(n, ids);
      names.push_back(server::disk_file_name(m));
      CHECK(d.write(names.back(), m, nullptr, payload.data(), nullptr));
    }
    // read() before the files exist
    std::vector<uint8_t> back(1000);
    CHECK(d.read("nope.kv", meta(0, ids), nullptr, back.data()) == server::PrefixDisk::Read::Missing);
  }   // the destructor writes what is queued
  CHECK_EQ(dir.files().size(), size_t(10));
  fs::path ns_dir = dir.files()[0].parent_path();
  {
    server::PrefixDisk d(dir.config(), id);
    std::vector<uint8_t> back(1000);
    CHECK(d.read(names[3], meta(3, ids), nullptr, back.data()) == server::PrefixDisk::Read::Ok);
    CHECK(back == payload);
    Ids other = ids;
    other[1] ^= 0x80000000u;   // the same sizes and hash, other ids: the file is not that entry
    CHECK(d.read(names[4], meta(4, other), nullptr, back.data()) == server::PrefixDisk::Read::Bad);
    CHECK(!fs::exists(ns_dir / names[4]));
    server::DiskMeta wrong = meta(5, ids);
    wrong.kv_bytes = 1001;
    CHECK(d.read(names[5], wrong, nullptr, back.data()) == server::PrefixDisk::Read::Bad);
  }
  // Eight files left, oldest first by modification time: n = 0 is the oldest. Another namespace's old file goes first.
  const fs::path other_ns = fs::path(dir.path) / std::string(32, 'a');
  fs::create_directories(other_ns);
  {
    std::ofstream(other_ns / "x.kv") << std::string(1000, 'x');
  }
  const auto base = fs::file_time_type::clock::now() - std::chrono::hours(10);
  fs::last_write_time(other_ns / "x.kv", base);
  std::vector<std::string> alive;
  for (uint32_t n = 0; n < 10; ++n) {
    if (!fs::exists(ns_dir / names[n])) continue;
    fs::last_write_time(ns_dir / names[n], base + std::chrono::minutes(n + 1));
    alive.push_back(names[n]);
  }
  CHECK_EQ(alive.size(), size_t(8));
  const uint64_t one = fs::file_size(ns_dir / alive[0]);
  const size_t cap = size_t(one * 6.5);   // 8 files and the other namespace's held: down to 90 % of 6.5 files, so five stay
  server::DiskConfig cfg = dir.config(cap);
  server::PrefixDisk d(cfg, id);
  wait_for("the prune", [&] { return dir.bytes() <= cap / 10 * 9; });   // the prune's goal: under the cap alone a sixth file can still be on its way out
  std::set<std::string> left;
  for (const auto& f : dir.files()) left.insert(f.filename().string());
  CHECK(!fs::exists(other_ns / "x.kv"));
  CHECK_EQ(left.size(), size_t(5));
  for (size_t i = 0; i < alive.size(); ++i) CHECK_EQ(left.count(alive[i]) == 1, i >= alive.size() - 5);   // the newest five
  std::vector<server::PrefixDisk::Done> done;
  std::vector<std::string> pruned;
  wait_for("the report", [&] {
    d.reap(done, pruned);
    return pruned.size() == 3;
  });
  CHECK(std::set<std::string>(pruned.begin(), pruned.end()) ==
        std::set<std::string>(alive.begin(), alive.begin() + 3));
  std::printf("prune: oldest first across namespaces, down to 90 %% of the cap (%zu B), reported to the cache; read() checks "
              "ids and sizes OK\n", cap);
}

}  // namespace

// One server per directory: the first takes the lock, a second (another open, as another process would) is refused.
void test_dir_lock() {
  TempDir t;
  CHECK(server::disk_dir_lock(t.path).empty());
  CHECK(server::disk_dir_lock(t.path).find("another server uses") != std::string::npos);
}

// A checkpoint's files key the namespace: the same directory gives the same hash, and a weights file written into it
// again (the same size, a later modification time) gives another.
void test_snapshot_hash() {
  TempDir t;
  std::ofstream(t.path + "/config.json") << "{}";
  const fs::path weights = fs::path(t.path) / "model.safetensors";
  std::ofstream(weights) << "weights";
  const uint64_t h = server::disk_snapshot_hash(t.path);
  CHECK_EQ(server::disk_snapshot_hash(t.path), h);
  std::ofstream(weights) << "WEIGHTS";
  fs::last_write_time(weights, fs::last_write_time(weights) + std::chrono::seconds(10));
  CHECK(server::disk_snapshot_hash(t.path) != h);
  std::printf("snapshot hash: the same files the same, a weights file written again another OK\n");
}

// The flags' part of the namespace: nothing without them (a server's namespace as it is), each flag its own part, and
// --deterministic another namespace than the same server without it.
void test_flags_identity() {
  CHECK_EQ(server::disk_flags_identity("", "", false), std::string());
  CHECK_EQ(server::disk_flags_identity("l0-int8", "", false), std::string(" prefill-backend l0-int8"));
  CHECK_EQ(server::disk_flags_identity("", "12", false), std::string(" layers 12"));
  CHECK_EQ(server::disk_flags_identity("l0-int8", "12", false), std::string(" prefill-backend l0-int8 layers 12"));
  CHECK_EQ(server::disk_flags_identity("", "", true), std::string(" deterministic"));
  CHECK_EQ(server::disk_flags_identity("l0-int8", "", true), std::string(" prefill-backend l0-int8 deterministic"));
  for (const char* pass : {"", "l0", "l0-int8"})
    CHECK(server::disk_flags_identity(pass, "", true) != server::disk_flags_identity(pass, "", false));
  std::printf("flags identity: empty without flags, --deterministic its own namespace OK\n");
}

// auto: half of what the filesystem can give the directory, at most 64 GiB, off under 1 GiB.
void test_auto_cap() {
  const uint64_t gib = uint64_t(1) << 30;
  CHECK_EQ(server::auto_disk_cap(10 * gib, 0), 5 * gib);
  CHECK_EQ(server::auto_disk_cap(1000 * gib, 20 * gib), server::kAutoDiskCapMax);
  CHECK_EQ(server::kAutoDiskCapMax, 64 * gib);
  CHECK_EQ(server::auto_disk_cap(gib, 0), uint64_t(0));
  std::printf("auto cap: half the filesystem's space, at most 64 GiB, off under 1 GiB OK\n");
}

int main() {
  test_restart();
  test_evict_and_promote();
  test_old_snapshots();
  test_too_big_for_ram();
  test_damaged_files();
  test_namespaces();
  test_wide_ids();
  test_collision();
  test_fallback_after_eviction();
  test_parent_without_file();
  test_dead_write_same_name();
  test_pruned_after_missing();
  test_queue_full();
  test_forget_and_temporaries();
  test_prune_and_read();
  test_dir_lock();
  test_snapshot_hash();
  test_flags_identity();
  test_auto_cap();
  std::printf("prefix_disk_test OK\n");
  return 0;
}
