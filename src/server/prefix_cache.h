#pragma once
// the prefix cache, host side. Pure host code: no device calls,
// testable without a GPU (tests/server/prefix_cache_test.cc, C4).
//
// The store holds two kinds of entry in pinned host memory, in a tree:
//   * a KV block: positions [b*block, (b+1)*block), K and V of every FA layer, in the
//     engine's save_kv host layout. Its parent is the block before it (the root for b = 0).
//   * a snapshot at position `end`: the recurrent state (save_state) plus the KV of
//     [base, end), base = the last block boundary <= end. Its parent is the block that ends
//     at base (the root when base = 0).
// Every entry stores the exact ids it covers and a 64-bit hash chain over them; a lookup
// matches the hash and then compares the ids, so a collision never produces a wrong hit.
// Eviction is LRU over leaves only by default (a block with a child is never evicted, so no snapshot
// outlives its blocks), and entries in use by the current request are pinned until
// release().
//
// PrefixSession is the request path over server::EngineIface: plan, restore, tail
// prefill with the block hook writing through, and the request-end snapshot. With
// `split_last` (b70-serve --prefix-split-last, chat only; off by default) it prefills the
// tail up to len - 1
// and feeds the last prompt id through one decode replay, so the prompt-end snapshot sits
// at len - 1: the next turn's history usually diverges exactly there (the template's
// "<think>\n" becomes "<think>\n\n</think>" when the client does not send the reasoning
// back), and the same prompt again restores at len - 1. The price: the
// last prompt id goes through decode's kernels, not prefill's, so a near-tie first token
// can differ from a cold run's, and on the synthetic C3 replay two such differences fail
// the tie rule. Without it (the default) the
// tail is one prefill and the prompt-end snapshot is at len. The prompt pass also stores a
// snapshot at the grid point, the last multiple of the engine's grid at least runtime::kGridMargin ids before the
// prompt's end (EngineIface::restore_grid, runtime::restore_grid_point: before a chat prompt's generation prompt),
// and a prompt-pass snapshot is a restore point for a longer prompt only on that grid: the prefill from there computes
// the rest as a cold run does (at most grid - 1 + kGridMargin positions again), so the hit reproduces a cold run bitwise. A restore of state decode
// wrote (the blocks of an earlier reply, its request-end snapshot, a resident session) carries
// decode's numerics, so the next turn can part from a cold run at a near tie: the one hit that
// keeps no such promise.
//
// The disk tier (prefix_disk.h; PrefixCache::enable_disk, off by default) keeps every committed entry in a directory as
// well: a writer thread copies it out after commit(), an entry evicted from RAM stays in the tree as a stub that only
// the disk holds, and plan() reads the stubs its restore needs back into pinned RAM (allocating as a store does) before
// it hands out the pointers. The tree is rebuilt from the files' headers at start, so a restarted server restores a
// session from disk. RAM stays the gateway: nothing is restored from disk without passing through it.
//
// without the split the prompt-end snapshot also keeps the engine's head image
// (EngineIface::save_head: the last prompt row's logits and the first generated id), so the
// same prompt again restores the whole of it - pos == len, the first id pending, no prefill.
// Only such a snapshot is a restore point at len; every other one stays at <= len - 1.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "server/deps.h"
#include "server/prefix_disk.h"

namespace server {

struct HostAlloc {                       // pinned host memory in b70_serve, malloc in tests
  virtual ~HostAlloc() = default;
  virtual void* alloc(size_t bytes) = 0;  // nullptr when it cannot
  virtual void free(void* p, size_t bytes) = 0;
};

class PrefixCache {
 public:
  // hash(parent_hash, ids, n): the hash chain step. Empty = the default (splitmix over the
  // ids); the tests inject a constant to force collisions.
  using HashFn = std::function<uint64_t(uint64_t, const uint32_t*, size_t)>;
  // `kv_form`: the engine's KV cache form (EngineIface::kv_form, 0 = bf16), the
  // root of every hash chain - an entry's bytes are save_kv's host layout IN THAT FORM, so
  // the same ids under another form are another key and never a hit. 0 leaves every hash
  // what it was.
  // `grid`: EngineIface::restore_grid - a snapshot the prompt pass wrote is a restore point that a prefill continues
  // from only at a multiple of it (or as a whole-prompt restore, which prefills nothing); one written with
  // `anywhere` (reserve) at any position. 1: every snapshot anywhere.
  PrefixCache(size_t budget_bytes, size_t state_bytes, size_t kv_bytes_per_pos, uint32_t block,
              HostAlloc& alloc, HashFn hash = {}, uint64_t kv_form = 0, uint32_t grid = 1);
  // `kv_bytes(n)`: the bytes save_kv writes for n positions from a block start - the engine's own
  // kv_bytes(n), which need not be n x kv_bytes(1): Qwen3.8-Flash-Next's blocks carry one compressed
  // indexer key every 4 positions (kv_bytes(1) holds none), so sizing by kv_bytes(1) x n under-allocates
  // every entry and save_kv overruns it into the next (r34.serve, 2026-11-04). The server's constructor.
  using KvBytesFn = std::function<size_t(uint32_t)>;
  // `head_bytes`: EngineIface::head_bytes, the image a prompt-end snapshot may keep beside its state and
  // KV (0: none).
  PrefixCache(size_t budget_bytes, size_t state_bytes, KvBytesFn kv_bytes, uint32_t block,
              HostAlloc& alloc, HashFn hash = {}, uint64_t kv_form = 0, size_t head_bytes = 0, uint32_t grid = 1)
    pre(block != 0 && grid != 0 && kv_bytes != nullptr);
  ~PrefixCache();
  // Turns the disk tier on, before the first use: creates cfg.dir's namespace for this cache's sizes and chain root,
  // rebuilds the tree's disk-only entries from the files' headers and says what it found. Throws std::runtime_error
  // naming what to do when the directory cannot be used.
  void enable_disk(const DiskConfig& cfg);
  // Deletes this cache's files (after the queued writes are done): the cache is dropped next, as reset does.
  void forget_disk();
  PrefixCache(const PrefixCache&) = delete;
  PrefixCache& operator=(const PrefixCache&) = delete;

  struct Entry;                          // opaque
  // One KV range to fill: engine.save_kv(begin, end, host).
  struct Piece {
    uint32_t begin, end;
    void* host;
  };
  // What a store call must copy: engine.save_state(state) if non-null, then every piece, then
  // engine.save_head(head) if non-null. Empty (state == nullptr, kv empty) when nothing is to be stored.
  struct Slot {
    void* state = nullptr;
    void* head = nullptr;                // a new snapshot asked for with `head`
    std::vector<Piece> kv;
    std::vector<Entry*> entries;         // for commit()
    bool empty() const { return state == nullptr && kv.empty(); }
  };
  // The block hook's store call. `ids` are the session's ids, at least `end` of them; the
  // card holds exactly ids[0:end). Stores every block of ids[0:floor(end/block)*block) the
  // store lacks (as many as the budget fits, in order) and a snapshot at `end` (if it is
  // not present and its blocks are). Entries reserved here are pinned until release().
  // `head`: the snapshot keeps the engine's head image too (head_bytes > 0 only) - the
  // prompt end's, so a later plan() may restore all of ids[0:end]. `anywhere`: the snapshot is a restore point off the
  // grid too - decode wrote its last rows (a request end), or --prefix-split-last's prompt end; neither is a cold run's
  // state, so neither restore promises a cold run's ids. A snapshot already present at `end` is kept as it is.
  // `is_block_end`: whether `end` is a multiple of the block.
  Slot reserve(const std::vector<uint32_t>& ids, uint32_t end, bool is_block_end, bool head = false,
               bool anywhere = false);
  void commit(const Slot& slot);         // after the engine has filled it
  // An engine may land a block hook's copies only as its prefill returns (Qwen4ExpEngine puts save_kv's copies on the
  // prefill's own lists and waits for them at its end), so the entries committed meanwhile get no file until then:
  // hold_writes(true) before the prefill, hold_writes(false) after it returns queues what was held. release() drops
  // what is still held (a prefill that threw).
  void hold_writes(bool hold);

  struct Plan {
    enum Kind { Cold, Continue, Restore } kind = Cold;
    uint32_t restart = 0;                // positions [0, restart) are reused
    uint32_t kv_from = 0;                // Restore: KV [kv_from, restart) comes from the host
    const void* state = nullptr;         // Restore
    const void* head = nullptr;          // Restore of the whole prompt: engine.load_head(head)
    struct Run {
      uint32_t begin, end;
      const void* host;
    };
    std::vector<Run> kv;                 // Restore: load_kv runs covering [kv_from, restart)
    uint32_t disk_entries = 0;           // the entries read back from disk for this plan, their bytes and the time
    size_t disk_bytes = 0;
    double disk_ms = 0;
  };
  // `resident` = the ids whose state and KV the card holds (resident.size() == pos),
  // `resident_valid` false after a failure. Pins the entries it returns until release().
  // `whole`: a snapshot at len that keeps a head image may be the restore point
  // (restart == len); otherwise restart <= len - 1. Below len a snapshot is a restore point at a multiple of the grid,
  // or anywhere when it was stored so (reserve's `anywhere`). `continues`: the resident session may be continued where
  // it ends; without it only its KV counts (the rows below a restore point it shares are not copied in again).
  Plan plan(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& resident,
            bool resident_valid, bool whole = false, bool continues = true);
  // Only snapshots the prompt pass wrote are restore points: one stored `anywhere` (decode wrote its last rows, or
  // --prefix-split-last's replay) never is (PrefixSession / PrefixSlots' `recompute_answers`).
  void prompt_pass_only(bool on) { prompt_pass_only_ = on; }
  // Unpins everything plan() and reserve() pinned; drops reserved entries never committed.
  void release();
  // an evicted session's entries - the blocks of ids[0:end) and the snapshot at `end`, as far as the store
  // has them - held until unkeep(handle), never evicted meanwhile, so its next turn restores them. release() leaves
  // them held. Returns the handle (0: nothing held); `restore_at` gets the position a later plan() can restore it to
  // from what is held - the snapshot's end, 0 when the store has none for it (its blocks alone restore nothing).
  uint64_t keep(const std::vector<uint32_t>& ids, uint32_t end, uint32_t* restore_at = nullptr)
    pre(end <= ids.size());
  // What the store holds of ids[0:end): its blocks from the start (how many) and whether the snapshot at `end`.
  uint32_t holds(const std::vector<uint32_t>& ids, uint32_t end, bool* snapshot) const
    pre(end <= ids.size() && snapshot != nullptr);
  void unkeep(uint64_t handle);

  size_t bytes_used() const { return used_; }
  uint64_t kv_form() const;              // the root of every chain
  size_t budget() const { return budget_; }
  size_t entries() const;                // in RAM
  size_t disk_entries();                 // with a complete file (in RAM as well, or only on disk)
  uint32_t block() const { return block_; }
  uint32_t grid() const { return grid_; }

 private:
  uint64_t hash(uint64_t parent, const uint32_t* ids, size_t n) const;
  Entry* find_block(Entry* parent, const uint32_t* ids) const;
  Entry* find_snap(Entry* parent, const uint32_t* ids, uint32_t end) const;
  bool clear_the_chimney(size_t bytes);  // makes room: evicts unpinned LRU leaves
  bool excommunicado();                  // evicts the least recently used unpinned leaf
  void* alloc(size_t bytes);             // alloc with eviction retries
  void everybody_wants_a_backstage_pass(const Entry& e);   // frees an entry: a block's one allocation, a snapshot's two
  void but_a_rooms_too_small_cant_fit_that_mass(Entry* e);   // unlinks an entry and frees it
  void pin(Entry* e);
  // the disk tier
  void reap();                           // the writer's finished writes and the pruner's deletions, into the tree
  void maybe_write(Entry* e, bool past_queue = false);   // queues a committed entry that has no file
  void touch(Entry* e);
  DiskMeta meta_of(const Entry& e) const;
  bool map_in(Entry* e);                 // gives a stub its memory
  bool promote(Entry* e);                // a stub's memory filled from its file
  bool bring_in(const std::vector<Entry*>& need);   // every stub of `need` promoted, `need` held meanwhile
  void to_stub(Entry* e);                // frees an entry that has a file and keeps it in the tree
  void mark_dead(Entry* e);              // an entry whose file is gone, and what hangs off it: never a hit again
  void reap_dead();

  size_t budget_, state_bytes_, head_bytes_;
  KvBytesFn kv_bytes_;
  uint32_t block_, grid_;
  bool prompt_pass_only_ = false;
  HostAlloc& alloc_;
  HashFn hash_;
  std::unique_ptr<Entry> root_;
  std::vector<std::unique_ptr<Entry>> all_;
  std::vector<Entry*> pinned_;
  std::map<uint64_t, std::vector<Entry*>> kept_;   // keep()'s entries by handle
  uint64_t next_keep_ = 0;
  size_t used_ = 0;
  uint64_t clock_ = 0;
  bool second_chance_ = false;
  size_t n_resident_ = 0, n_dead_ = 0;
  std::unique_ptr<PrefixDisk> disk_;
  std::map<std::string, Entry*> by_file_;   // file name -> the entry it belongs to
  bool holding_ = false;                 // hold_writes(true): maybe_write() keeps the entry in held_
  std::vector<Entry*> held_;             // pinned (reserve() and plan() pinned them) until release()
  uint32_t promoted_ = 0;                // the current plan()'s reads from disk
  size_t promoted_bytes_ = 0;
  double promoted_ms_ = 0;
};

// The final prompt id goes through decode, whose rounding can differ from prefill.
// Reuse only ids prefilled on the previous request and always regenerate the new logits.
uint32_t common_prefill(const std::vector<uint32_t>& prompt, const std::vector<uint32_t>& previous);

// A short side request can overwrite just the start of a long prompt. Keep those rows
// in the slot's unused tail and the rest in place. Only completed prompts populate ids.
struct PromptKv {
  static constexpr uint32_t kLong = 256;
  std::vector<uint32_t> ids, saved;
  uint32_t rows = 0;

  uint32_t match(const std::vector<uint32_t>& prompt) const;
  uint32_t begin(const std::vector<uint32_t>& prompt, uint32_t max_len, uint32_t max_tokens,
                 const std::function<void(uint32_t rows, uint32_t restore_at)>& move);
};

class PrefixSession {
 public:
  // `disk`: the disk tier's directory and cap (null: no disk tier). `recompute_answers`: a hit never resumes from state
  // decode wrote - a prompt that runs into an earlier answer restores the last prompt-pass snapshot before it and the
  // prompt pass computes the answer's ids again, so every restore is the state a cold prompt pass leaves; the request
  // end stores nothing decode wrote.
  PrefixSession(EngineIface& engine, size_t budget_bytes, HostAlloc* alloc, const DiskConfig* disk = nullptr,
                bool recompute_answers = false);
  ~PrefixSession();
  bool enabled() const { return cache_ != nullptr; }

  struct Report {
    PrefixCache::Plan::Kind kind = PrefixCache::Plan::Cold;
    uint32_t restart = 0;                // usage.prompt_tokens_details.cached_tokens
    size_t kv_bytes = 0;                 // host to device for the restore
    double restore_ms = 0, prefill_ms = 0, store_ms = 0;   // prefill_ms: the tail to
                                                            // len - 1 and the last id's replay
    double plan_ms = 0;                  // the cache lookup (the prompt's block hashes against the entries)
    double deferred_store_ms = 0;        // the prompt-end snapshot's state and KV, after the first id (in store_ms)
    uint32_t disk_entries = 0;           // entries read back from disk for the restore, their bytes and the time
    size_t disk_bytes = 0;               // (in plan_ms)
    double disk_ms = 0;
  };
  // begin() stopped by its `cancelled` predicate at a snapshot point inside the prompt: `at` ids of the prompt are on
  // the card and stored, a later plan() restores from them.
  struct Cancelled : std::runtime_error {
    Cancelled(uint32_t at, uint32_t restart);
    uint32_t at, restart;
  };
  // Leaves the engine at pos == prompt.size() with the first generated id pending.
  // Throws what the engine throws; the resident session is then unknown.
  // `defer_prompt_end` (without split_last): the prompt-end snapshot keeps its head image in the hook, its state and
  // KV wait for store_deferred() - which the caller makes before the first decode step, after the first id is out.
  // `cancelled` (with the cache on): asked at every snapshot point the prompt pass reaches before its end, once the
  // snapshot there is stored; true stops the pass there (the engine's hook throws, the chunks already submitted finish)
  // and begin() throws Cancelled, the resident session unknown as after any throw. With the cache off the engine has
  // no hook and the pass runs to its end.
  // `keys` (a prompt with images, server/images.h): the ids the cache matches and stores in place of `prompt`'s, which
  // the engine prefills.
  Report begin(const std::vector<uint32_t>& prompt, bool split_last = false, bool defer_prompt_end = false,
               const std::function<bool()>& cancelled = {}, const std::vector<uint32_t>* keys = nullptr,
               bool reuse_prompt_kv = false, uint32_t max_tokens = UINT32_MAX, uint32_t prefix_hint = 0);
  // The deferred prompt-end snapshot's state and KV (nothing without one). Returns the store time in ms.
  double store_deferred();
  void fed(uint32_t id);                 // every id step() returned: its KV is written
  // After the last frame: the request-end snapshot. Returns the store time in ms.
  double end();
  void fail();                           // the request failed after begin()

  PrefixCache* cache() { return cache_.get(); }

 private:
  void store(const std::vector<uint32_t>& ids, uint32_t end, bool is_block_end, bool head = false,
             bool anywhere = false);
  void fill(const PrefixCache::Slot& slot);   // the engine's state and KV into a reserved slot, then commit

  EngineIface& engine_;
  std::unique_ptr<PrefixCache> cache_;
  std::vector<uint32_t> resident_;
  PromptKv prompt_kv_;
  bool valid_ = false;
  // decode wrote the resident session's last rows (an id fed, or --prefix-split-last's replay): a prompt that extends
  // it continues there (not with recompute_answers), the one hit that cannot promise a cold run's ids. Off the grid a
  // resident prompt alone (no id fed yet) is not continued: the prompt restores its grid snapshot instead.
  bool decoded_ = false;
  bool recompute_ = false;              // the constructor's recompute_answers
  size_t pass_end_ = 0;                 // resident_[0:pass_end_) the prompt pass wrote (the rest decode)
  bool split_ = false;                  // begin()'s split_last, during its prefill
  const std::vector<uint32_t>* prompt_ = nullptr;   // the prompt being prefilled
  size_t head_at_ = 0;                  // the prompt-end hook's pos whose snapshot keeps the head (0: none)
  double store_ms_ = 0;
  bool defer_ = false;                  // begin()'s defer_prompt_end, during its prefill
  std::optional<PrefixCache::Slot> deferred_;   // the prompt-end snapshot awaiting store_deferred()
  const std::function<bool()>* cancel_ = nullptr;   // begin()'s `cancelled`, during its prefill
  size_t prefill_end_ = 0;              // the position the prefill ends at: no stop there
  uint32_t cancelled_at_ = 0;           // the snapshot point the hook stopped the prefill at (0: it did not)
};

const char* plan_kind_name(PrefixCache::Plan::Kind k);

// the root of every hash chain (PrefixCache's `kv_form` argument) for an engine's KV form and drafter
// (EngineIface::kv_form / drafter_key): `kv_form` itself without a drafter - every key what it was before drafters -
// and with one a mix of both, so neither a KV form nor a drafter ever restores another's bytes.
uint64_t store_root(uint64_t kv_form, uint64_t drafter_key);

}  // namespace server
