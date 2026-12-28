#pragma once
// the prefix cache's disk tier, file side. Pure host code (tests/server/prefix_disk_test.cc): no tree, no entries -
// PrefixCache (prefix_cache.cc) owns those and calls this for the files.
//
// Layout: DIR/<namespace>/<kind>-<end>-<id>.kv (disk_file_name: kind b or s, end in 8 hex digits, the entry's
// disk_chain id in 16), one file per entry (a KV block, or a snapshot with the tail KV after its last block boundary).
// The namespace is a hash of everything that makes an entry's bytes valid:
// the model as the server resolved it (its path and its files' names, sizes and times), the hash chain's root (the KV
// form and the drafter), the state, block and head sizes, the block length and the file format's version; an entry
// written under another namespace is never read. A file is the header (magic, version, namespace, kind, begin/end,
// the entry's id and its parent's, the exact ids, the two payload sizes, a checksum over the payload and one over the
// header), then the payload: the state (with the head image when the snapshot has one), then the KV, in save_kv's
// host layout.
//
// A writer thread takes the entries to write from a bounded queue and writes each to a temporary name, syncs it and
// renames it into place, so a crash leaves a whole file or none. A second thread keeps the whole DIR (every
// namespace: the files of older models age out too) under the cap by deleting the oldest files first, down to 90 % of
// it; a file's modification time is the last use of its entry (touch()).
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <mutex>
#include <string>
#include <thread>
#include <unordered_set>
#include <vector>

namespace server {

struct DiskConfig {
  std::string dir;               // empty: no disk tier
  size_t cap_bytes = 0;          // the most the whole of `dir` may hold
  std::string model;             // the checkpoint as the server resolved it (and what else changes its numerics)
  std::string cap_why;           // how the cap was chosen, for the startup line
  size_t queue_writes = 64;      // the most entries waiting for the writer (and 2 GiB of them); the rest are skipped
};

// What makes a file's bytes valid, besides the model.
struct DiskIdentity {
  std::string model;
  uint64_t root = 0;             // the hash chain's root: the KV form and the drafter
  uint64_t state_bytes = 0, kv_block_bytes = 0, head_bytes = 0;
  uint32_t block = 0;
};

// What a file says about its entry.
struct DiskMeta {
  bool is_block = true;
  uint32_t begin = 0, end = 0;
  uint64_t id = 0, parent_id = 0;   // disk_chain over the whole path from the root, and the parent's
  uint64_t state_bytes = 0;      // the payload's state region (with the head image); 0 for a block
  uint64_t kv_bytes = 0;         // its KV region
  bool head = false;             // the state region ends with a head image
  bool anywhere = false;         // a restore point off the grid (PrefixCache::reserve's `anywhere`)
  uint32_t ring_from = 0;        // PrefixCache::reserve's `ring_from`
  std::vector<uint32_t> ids;     // ids [begin, end), exact (full u32: an image position's key may be >= 2^31)
};

// A fast 64-bit checksum (several independent lanes; about the memory's speed). Not cryptographic: it catches a
// torn, truncated or rotted file, not an adversary.
uint64_t disk_checksum(const void* p, size_t n, uint64_t seed = 0);
std::string disk_file_name(const DiskMeta& m);
// An entry's id: a hash chain over every id from the root, with its own constants - the files are found by it, so
// two paths the tree's own (replaceable) hash cannot tell apart still never share a file or a parent.
uint64_t disk_chain(uint64_t parent_id, const uint32_t* ids, size_t n);

// "" when `dir` is a directory this process can create files in; else what to do about it.
std::string disk_dir_problem(const std::string& dir);
// Takes `dir`'s lock (an flock on dir/.lock) for the rest of the process, so a second server on the same directory
// is refused at its start instead of writing the same files and pruning the other's; "" when taken, else what to do.
std::string disk_dir_lock(const std::string& dir);
// The build's part of the namespace: a checksum over this executable and every compiled kernel in `kernel_dir`, byte
// for byte - another build may compute other numbers for the same ids.
uint64_t disk_build_hash(const std::string& kernel_dir);
// The checkpoint's files' part of it: a checksum over the name, size and modification time of every file in
// `snapshot` (config.json, the safetensors index, the weights; the hub's links followed). A local directory's path
// stays the same when weights are exported into it again; these do not.
uint64_t disk_snapshot_hash(const std::string& snapshot);
// The serve flags' part of it, those that change the numbers an entry holds: `prefill_backend` and `layers` as given
// ("" when not), and --deterministic, under which an engine computes other blocks (an int8 prompt pass at every
// width, the one-pass attention) and the store keeps no block decode wrote. Each is named only when set, so a server
// without them keeps the namespace it has.
std::string disk_flags_identity(const std::string& prefill_backend, const std::string& layers, bool deterministic);
// Free bytes on the filesystem holding `dir`, and the bytes `dir` already holds (every namespace).
uint64_t disk_free_bytes(const std::string& dir);
uint64_t disk_held_bytes(const std::string& dir);
// The most `auto` takes, so a model disk that is also the cache disk keeps its space: about 24 sessions of a
// 70,925-id prompt on Qwen4-35B-A3B (2.8 GB of entries each), twice the RAM tier's largest `auto`.
constexpr uint64_t kAutoDiskCapMax = uint64_t(64) << 30;
// The cap `--prefix-cache-disk-gb auto` takes: half of what the filesystem can give the directory (its free space
// and what the directory already holds), at most kAutoDiskCapMax, 0 when that is under 1 GiB.
uint64_t auto_disk_cap(uint64_t free_bytes, uint64_t held_bytes);

class PrefixDisk {
 public:
  // Creates DIR/<namespace>, removes its stale temporaries and starts the threads. Throws std::runtime_error naming
  // what to do when it cannot.
  PrefixDisk(const DiskConfig& cfg, const DiskIdentity& id);
  // Writes what is queued, then stops the threads: at most what the RAM tier holds, every queued entry being one of
  // its entries (the queue's limits bound the stores' steady flow; a prompt's entries pass them, write()).
  ~PrefixDisk();
  PrefixDisk(const PrefixDisk&) = delete;
  PrefixDisk& operator=(const PrefixDisk&) = delete;

  struct File {
    std::string name;
    DiskMeta meta;
    uint64_t bytes = 0;          // the file's size
  };
  // The namespace's files whose headers pass the checks (the payload is not read); the others are deleted.
  std::vector<File> scan();

  // Queues `state` (meta.state_bytes) and `kv` (meta.kv_bytes) to be written as `name`; both stay valid and
  // unchanged until reap() returns `token`. False when it was skipped: the queue is full or the entry is larger
  // than the cap (said once). `past_queue`: queued whatever the queue holds and not counted in it - a prompt's
  // entries come as fast as its calls (a
  // 70,925-id prompt's are 2.8 GB), while the queue's limits are there for a disk slower than a steady flow of stores;
  // the RAM tier already bounds them (and so what a shutdown may have to write out besides the queue).
  bool write(const std::string& name, const DiskMeta& meta, const void* state, const void* kv, void* token,
             bool past_queue = false);
  // Sets the file's modification time to now, on the writer thread.
  void touch(const std::string& name);
  void remove(const std::string& name);

  enum class Read { Ok, Missing, Bad };
  // Reads `name` into `state` and `kv` (sized by `want`) after checking that the file is what `want` describes - the
  // header, the exact ids, the size and the payload's checksum. Bad: the file is deleted.
  Read read(const std::string& name, const DiskMeta& want, void* state, void* kv);

  struct Done {
    void* token;
    bool ok;
  };
  // The writes finished since the last call (their data may be freed or evicted from then on) and the names of this
  // namespace's files the pruner deleted.
  void reap(std::vector<Done>& done, std::vector<std::string>& pruned);

  // Waits for the queue to empty, then deletes the namespace's files.
  void forget();

  const std::string& dir() const { return cfg_.dir; }
  const std::string& ns() const { return ns_; }
  size_t cap() const { return cap_; }

 private:
  struct Task {
    bool is_write = false;
    std::string name;
    DiskMeta meta;
    const void* state = nullptr;
    const void* kv = nullptr;
    void* token = nullptr;
    size_t bytes = 0;
    bool counted = false;        // in queued_writes_ / queued_bytes_
  };
  bool read_header(int fd, uint64_t file_bytes, DiskMeta& meta, uint64_t& payload_sum, uint64_t& payload_at) const;
  bool write_file(const Task& t);
  void run_writer();
  void run_pruner();
  void prune();
  void note_once(std::atomic<bool>& said, const std::string& what);
  std::string path(const std::string& name) const { return ns_dir_ + "/" + name; }

  DiskConfig cfg_;
  DiskIdentity id_;
  std::string ns_, ns_dir_;
  uint8_t ns_id_[16] = {};
  size_t cap_ = 0;

  std::mutex mu_;
  std::condition_variable writer_cv_, pruner_cv_, idle_cv_;
  std::deque<Task> tasks_;
  size_t queued_bytes_ = 0, queued_writes_ = 0;   // the writes queued or in the writer
  bool busy_ = false;            // the writer holds a task
  bool stop_ = false;
  bool prune_wanted_ = false;
  std::unordered_set<std::string> touching_;
  std::vector<Done> done_;
  std::vector<std::string> pruned_;
  std::atomic<uint64_t> held_{0};   // what the directory held at the pruner's last look, plus what was written since
  std::atomic<bool> said_queue_{false}, said_big_{false}, said_write_{false};
  std::thread writer_, pruner_;
};

}  // namespace server
