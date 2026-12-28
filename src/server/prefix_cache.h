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
// A full store drops snapshots first that later ones of the same chat stand in for (mark_old),
// then the least recently used leaf (a block with a child is never evicted, so no snapshot
// outlives its blocks); entries in use by the current request are pinned until release().
//
// PrefixSlots (server/scheduler.h) is the request path over it: plan, restore, the tail's prompt passes with a store at
// each snapshot point, and the request-end snapshot. With
// `split_last` (b70-serve --prefix-split-last, chat only; off by default) the prompt passes end at len - 1
// and the last prompt id goes through one decode replay, so the prompt-end snapshot sits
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
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <vector>

#include "common/host_memory.h"
#include "server/deps.h"
#include "server/prefix_disk.h"

namespace server {

struct HostAlloc {                       // pinned host memory in b70_serve, malloc in tests
  virtual ~HostAlloc() = default;
  virtual void* alloc(size_t bytes) = 0;  // nullptr when it cannot
  virtual void free(void* p, size_t bytes) = 0;
  // Memory held in regions that go back to the system one at a time (PrefixCache::ease). None (the default): it stays.
  virtual size_t regions() const { return 0; }
  virtual size_t held_bytes() const { return SIZE_MAX; }              // what the regions present hold
  virtual size_t region_of(const void* /*p*/) const { return 0; }     // the region an allocation lies in
  virtual size_t region_live(size_t /*r*/) const { return 0; }        // its allocations
  virtual size_t region_bytes(size_t /*r*/) const { return 0; }       // its size; 0: given back
  virtual void give_back(size_t /*r*/) {}   // a region without allocations goes back to the system
  virtual bool take_back() { return false; }   // a region given back is taken again; true once it is there
  virtual bool moving() { return false; }      // one is on its way, either way
};

class PrefixCache {
 public:
  // hash(parent_hash, ids, n): the hash chain step. Empty = the default (splitmix over the
  // ids); the tests inject a constant to force collisions.
  using HashFn = std::function<uint64_t(uint64_t, const uint32_t*, size_t)>;
  // `kv_form`: the engine's KV cache form (EngineIface::kv_form, 0 = bf16), the
  // root of every hash chain - an entry's bytes are save_kv's host layout IN THAT FORM, so
  // the same ids under another form are another key and never a hit. 0 adds nothing to a hash.
  // `grid`: EngineIface::restore_grid - a snapshot the prompt pass wrote is a restore point that a prefill continues
  // from only at a multiple of it (or as a whole-prompt restore, which prefills nothing); one written with
  // `anywhere` (reserve) at any position. 1: every snapshot anywhere.
  PrefixCache(size_t budget_bytes, size_t state_bytes, size_t kv_bytes_per_pos, uint32_t block,
              HostAlloc& alloc, HashFn hash = {}, uint64_t kv_form = 0, uint32_t grid = 1);
  // `kv_bytes(n)`: the bytes save_kv writes for n positions from a block start - the engine's own
  // kv_bytes(n), which need not be n x kv_bytes(1): Qwen3.8-Flash-Next's blocks carry one compressed
  // indexer key every 4 positions (kv_bytes(1) holds none), so sizing by kv_bytes(1) x n under-allocates
  // an entry and save_kv would overrun it into the next. The server's constructor.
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
  // `is_block_end`: whether `end` is a multiple of the block. `ring_from`: the drafter's ring in the state holds rows
  // from this position on (Plan::ring_from).
  Slot reserve(const std::vector<uint32_t>& ids, uint32_t end, bool is_block_end, bool head = false,
               bool anywhere = false, uint32_t ring_from = 0);
  // after the engine has filled it. `past_queue`: its files are queued whatever the disk's queue holds
  // (PrefixDisk::write): a prompt's points come faster than a steady flow of stores
  void commit(const Slot& slot, bool past_queue = false);
  // The entries of a slot when the engine cannot say that its copies into them ended: never a hit and never written to
  // disk, and their memory stays theirs, so a late copy lands in no other entry. Before release().
  void abandon(const Slot& slot);

  struct Plan {
    enum Kind { Cold, Continue, Restore } kind = Cold;
    uint32_t restart = 0;                // positions [0, restart) are reused
    uint32_t kv_from = 0;                // Restore: KV [kv_from, restart) comes from the host
    const void* state = nullptr;         // Restore
    const void* head = nullptr;          // Restore of the whole prompt: engine.load_head(head)
    uint32_t ring_from = 0;              // Restore: the drafter's ring there holds rows from this position on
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
  // --prefix-split-last's replay) never is (PrefixSlots' `recompute_answers`).
  void prompt_pass_only(bool on) { prompt_pass_only_ = on; }
  // The snapshot at `end` of ids[0:end) (0: none), as far as the store has it, counts as used now. A request path calls
  // it with the end of the chat's system prompt and tools at every turn, also one that restores further on, so the
  // point every new chat restores from is not evicted before the middles of chats that have moved past theirs; once a
  // second chat has named it, no later snapshot stands in for it.
  // True when an earlier call named the same ids (the last kSystems different ones are known): only then is the
  // snapshot worth taking, since a system prompt with a date or a folder in it comes in one chat alone.
  bool used(const std::vector<uint32_t>& ids, uint32_t end)
    pre(end <= ids.size());
  static constexpr size_t kSystems = 64;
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
  // Memory for a session set aside whole: its state and its KV [0, end) in block pieces, the budget's as the entries'
  // are but no entry - nothing restores it by its ids. False, and nothing held, when the budget cannot make the room;
  // nothing is evicted for one the budget could never hold (aside_bytes).
  struct Aside {
    void* state = nullptr;
    std::vector<Piece> kv;
  };
  size_t aside_bytes(uint32_t end) const;
  // The machine is short of host memory (common::HostPressure, looked at once a second, ten times a second while it is
  // short): the region whose newest entry is the oldest (one a full store drops first counts for none) goes back to the
  // system, its entries dropped, one a call; with room again a region is taken back. Called between engine calls. True
  // when memory is short and every region holds something in use.
  bool ease();
  // A test's memory in place of the machine's, looked at on every call.
  void set_host_memory(std::function<common::HostMemory()> look) { look_ = std::move(look); }
  // Free host memory floor below which ease() gives regions back (default: common::kHostLow).
  void set_host_low(uint64_t low) { pressure_.set_low(low); }
  bool set_aside(uint32_t end, Aside* aside)
    pre(aside != nullptr && aside->state == nullptr && aside->kv.empty());
  void free_aside(Aside* aside);

  size_t bytes_used() const { return used_; }
  uint64_t kv_form() const;              // the root of every chain
  size_t budget() const { return budget_; }
  size_t entries() const;                // in RAM
  size_t disk_entries();                 // with a complete file (in RAM as well, or only on disk)
  uint32_t block() const { return block_; }
  uint32_t grid() const { return grid_; }

 private:
  uint64_t hash(uint64_t parent, const uint32_t* ids, size_t n) const;
  Entry* find_block(Entry* parent, const uint32_t* ids, bool reserved = false) const;   // `reserved`: not committed too
  Entry* find_snap(Entry* parent, const uint32_t* ids, uint32_t end) const;
  bool clear_the_chimney(size_t bytes);  // makes room: evicts unpinned leaves
  bool excommunicado();                  // evicts one: an earlier snapshot of a line (mark_old), else the LRU leaf
  void mark_old();                       // Entry::old, for every entry
  bool evictable(const Entry& e) const;  // not in use, nor being written
  void evict(Entry* e);                  // a resident entry without resident children
  std::optional<size_t> oldest_region() const;   // ease()'s choice; none: every region holds something in use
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

  const size_t asked_;                   // the constructor's budget; budget_ is less while regions are given back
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
  struct System {
    uint64_t hash;
    uint32_t end;
    bool again;                          // named by more than one call
  };
  std::deque<System> systems_;                     // used()'s ids, hashed, the latest first
  uint64_t next_keep_ = 0;
  size_t used_ = 0;
  uint64_t clock_ = 0;
  bool second_chance_ = false;
  std::function<common::HostMemory()> look_;       // set_host_memory
  common::HostPressure pressure_;
  std::chrono::steady_clock::time_point next_look_{};
  size_t n_resident_ = 0, n_dead_ = 0;
  std::unique_ptr<PrefixDisk> disk_;
  std::map<std::string, Entry*> by_file_;   // file name -> the entry it belongs to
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

// What a request's prefix cache did: the plan's kind and the times.
struct PrefixReport {
  PrefixCache::Plan::Kind kind = PrefixCache::Plan::Cold;
  uint32_t restart = 0;                // usage.prompt_tokens_details.cached_tokens
  size_t kv_bytes = 0;                 // host to device for the restore
  double restore_ms = 0, prefill_ms = 0, store_ms = 0;   // prefill_ms: the tail's prompt passes and the last id's replay
  double plan_ms = 0;                  // the cache lookup (the prompt's block hashes against the entries)
  uint32_t disk_entries = 0;           // entries read back from disk for the restore, their bytes and the time
  size_t disk_bytes = 0;               // (in plan_ms)
  double disk_ms = 0;
};

const char* plan_kind_name(PrefixCache::Plan::Kind k);

// the root of every hash chain (PrefixCache's `kv_form` argument) for an engine's KV form and drafter
// (EngineIface::kv_form / drafter_key): `kv_form` itself without a drafter -
// and with one a mix of both, so neither a KV form nor a drafter ever restores another's bytes.
uint64_t store_root(uint64_t kv_form, uint64_t drafter_key);

}  // namespace server
