#pragma once
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "loader/qwen4exp_ple.h"

// Qwen3.8-Flash-Next's PLE q rows read from the drive on demand (--n-gram-location ssd) instead of pinned in host RAM: the
// int8 file's q shards opened O_DIRECT, a pool of threads doing blocking page-aligned preads (the pool is the queue
// depth), and a bounded row cache. The scales stay in RAM (the loader's ranges), so a row is one 4 KiB read - two
// pages, read as one 8 KiB request, for a row that straddles a page end (159 of 4,096 byte offsets: the q data starts
// at byte 376 of its shard, not on a page).
//
// issue(ids, n, dst) queues the rows of n row-positions (head h's global row id at ids[p x heads + h], q4_ple_ids')
// and returns at once: a cached row is copied into dst there, the rest are read by the pool - rows of one ticket that
// share a page read it once. collect(ticket) waits for them (and throws the first read error, naming the shard and
// the offset; the next ticket reads again - there is no other copy of the rows in RAM). Row (p, h)'s dim bytes land at
// dst + (p x heads + h) x dim. Any thread may issue; a ticket is collected once.
//
// The row cache: kQ4PleCacheRows rows (dim bytes each) keyed by the global row id, 8-way set-associative, least
// recently used within a set; shared by every request, since a row depends only on the ids and the table is read only.
namespace loader {

// the queue depth: a PCIe 3 x4 drive reads 4 KiB at random ~700k/s at depth 64, ~830k/s at 128 (the link's 3.4 GB/s)
inline constexpr unsigned kQ4PleReaderThreads = 128;
inline constexpr size_t kQ4PleCacheRows = size_t(1) << 20;   // 1M rows, 160 MB: more hold few further hits

// Whether the block device holding `path` (symlinks resolved) is rotational; its name into `dev`. False where sysfs
// does not say (not Linux).
bool q4_ple_rotational(const std::string& path, std::string* dev);

class Q4PleReader;
// --n-gram-location ssd at load: refuses a table on a rotational disk (naming the file, the device and both remedies), opens
// the reader and reads 512 random positions' rows as a probe; `line` the start-up line (the drive, the probe's rows/s,
// the row cache).
std::unique_ptr<Q4PleReader> q4_ple_open_reader(const Q4PleHost& h, std::string* line);

class Q4PleReader {
 public:
  // Opens `h`'s q shards (h may go after). Throws naming the shard when one cannot be opened O_DIRECT.
  Q4PleReader(const Q4PleHost& h, unsigned threads = kQ4PleReaderThreads, size_t cache_rows = kQ4PleCacheRows);
  ~Q4PleReader();
  Q4PleReader(const Q4PleReader&) = delete("runs its own threads; pass it by reference");
  Q4PleReader& operator=(const Q4PleReader&) = delete("runs its own threads; pass it by reference");

  uint64_t issue(const uint64_t* ids, size_t n, uint8_t* dst);
  // The rows into the row cache alone, for a later issue: no ticket, and a read that fails leaves its rows to it.
  void warm(const uint64_t* ids, size_t n) { (void)issue(ids, n, nullptr); }
  // The issues made while one lives wake the pool once, at its end, and only its first few threads (the others wake in
  // turn): a step of several requests queues a ticket each and up to 768 reads, and a wake of the whole pool costs its
  // thread 330 us.
  class Together {
   public:
    explicit Together(Q4PleReader* r) : r_(r) {   // null: nothing
      if (r_) ++r_->together_;
    }
    ~Together() {
      if (r_ && --r_->together_ == 0) r_->wake_first(r_->unwoken_.exchange(0));
    }
    Together(const Together&) = delete("wakes the pool at its scope's end");
    Together& operator=(const Together&) = delete("wakes the pool at its scope's end");

   private:
    Q4PleReader* r_;
  };
  void collect(uint64_t ticket);
  // Whether the ticket's reads have ended, waited for until `until`; collect() still takes the ticket.
  bool ended(uint64_t ticket, std::chrono::steady_clock::time_point until);
  // The seconds `rows` rows would take at the pace of the last large ticket (the start's probe, a prompt's chunks:
  // landed()), were none of them cached. landed: a ticket's reads took `s` seconds; fewer than kPaceReads say nothing
  // of the pace.
  double expected_s(size_t rows) const { return double(rows) * read_s_; }
  void landed(size_t reads, double s);
  size_t reads(uint64_t ticket);   // of a ticket not collected yet

  uint32_t heads() const { return uint32_t(qoff_.size()); }
  uint32_t dim() const { return dim_; }
  size_t cache_rows() const { return sets_ * kWays; }
  unsigned threads() const { return unsigned(pool_.size()); }
  // The counters since construction (or reset_counters): rows asked, cache hits, reads and their bytes, the time
  // collect waited, read latency percentiles (us).
  struct Counters {
    uint64_t rows = 0, hits = 0, reads = 0, bytes = 0;
    double chunk_max_s = 0;   // the longest landed()
    double collect_wait_s = 0, p50_us = 0, p99_us = 0, p999_us = 0;
  };
  Counters counters() const;
  void reset_counters();
  std::string line() const;   // "PLE reads: N rows, hit rate .., .. reads (.. MB), read p50 / p99 / p99.9 .., collect waited .. s"
  // Test hook: every read waits `us` microseconds before its pread.
  void set_read_delay_us(unsigned us) { delay_us_ = us; }

 private:
  static constexpr uint32_t kWays = 8;
  static constexpr size_t kWakeFirst = 8;   // the threads issue() wakes for a decode list's reads (the rest wake in turn)
  static constexpr uint64_t kPage = 4096;
  static constexpr size_t kPaceReads = 4096;
  static constexpr size_t kLatBuckets = 100001;   // 1 us each, the last one holds everything slower
  struct Target {
    uint8_t* dst;   // null: the cache alone (warm)
    uint32_t at;   // the row's byte in the read
    uint64_t id;   // its global id (the cache key)
  };
  struct Job {
    uint32_t head;
    uint32_t len;   // 4 KiB or 8 KiB
    uint64_t off;   // page-aligned file offset
    uint32_t t0, tn;   // its rows: the ticket's targets [t0, t0 + tn)
  };
  struct Ticket;
  void run();
  void wake(size_t jobs);   // for `jobs` reads just queued: the pool for a prompt chunk's
  void wake_first(size_t jobs);
  void read(Ticket& t, const Job& j, uint8_t* buf);
  bool cache_get(uint64_t id, uint8_t* dst);
  void cache_put(uint64_t id, const uint8_t* src);

  uint32_t dim_;
  std::vector<int> fd_;
  std::vector<std::string> path_;
  std::vector<uint64_t> qoff_, offsets_, rows_;
  // the cache: per set kWays tags (id + 1, 0 = empty) and ages, then the rows
  size_t sets_;
  std::vector<uint64_t> tag_, age_;
  std::vector<uint8_t> data_;
  std::array<std::mutex, 1024> set_mu_;
  std::atomic<uint64_t> clock_{0};

  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::shared_ptr<Ticket>> q_;   // the tickets with reads not yet taken, oldest first
  bool stop_ = false;
  std::map<uint64_t, std::shared_ptr<Ticket>> live_;
  uint64_t next_ticket_ = 1;
  std::vector<std::thread> pool_;
  std::atomic<unsigned> delay_us_{0};
  std::atomic<double> read_s_{0}, chunk_max_s_{0};
  std::atomic<uint32_t> together_{0};   // the live Together scopes
  std::atomic<size_t> unwoken_{0};      // the reads queued under them

  std::atomic<uint64_t> rows_n_{0}, hits_{0}, reads_{0}, bytes_{0}, wait_ns_{0};
  std::vector<std::atomic<uint32_t>> lat_;
};

}  // namespace loader
