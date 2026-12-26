#pragma once
// Zero-dependency raw Linux io_uring + O_DIRECT batched zero-copy reader for streaming
// cold MoE experts directly from NVMe without polluting the Linux page cache.
//
// Supports single-file and multi-shard checkpoints through one io_uring instance, both
// synchronous batched reads (`read_batch`) and non-blocking async submit/wait (`submit_async`
// + `wait_async`) so CPU workers can compute RAM-resident experts at 100% concurrency while
// NVMe DMAs cold experts straight into page-aligned slots. Falls back cleanly to pread when
// io_uring or O_DIRECT is unavailable.
#include <cstddef>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace loader {

struct NvmeReadReq {
  uint64_t offset = 0;       // 4096-byte aligned file offset when O_DIRECT is active
  uint32_t length = 0;       // 4096-byte aligned byte count when O_DIRECT is active
  uint32_t buf_index = 0;    // registered fixed-buffer slot index (used when registered)
  void* dst = nullptr;       // destination pointer (4096-byte aligned when O_DIRECT is active)
  uint32_t fd_index = 0;     // file index in multi-shard reader (0 for single-file)
  uint32_t min_bytes = 0;    // minimum valid bytes (0 => require exact `length`; >0 allows O_DIRECT EOF tail)
};

class NvmeUringReader {
 public:
  // Opens `path` (trying O_DIRECT first unless try_o_direct is false) and sets up an
  // io_uring with `queue_depth` entries (power of two, >= 4).
  NvmeUringReader(const std::string& path, uint32_t queue_depth = 64, bool try_o_direct = true);
  // Multi-file variant sharing a single io_uring across checkpoint shards.
  NvmeUringReader(const std::vector<std::string>& paths, uint32_t queue_depth = 64, bool try_o_direct = true);
  ~NvmeUringReader();

  NvmeUringReader(const NvmeUringReader&) = delete;
  NvmeUringReader& operator=(const NvmeUringReader&) = delete;

  // Registers caller-owned page-aligned staging buffers for zero-copy IORING_OP_READ_FIXED.
  // Returns true if kernel buffer registration succeeded.
  bool register_buffers(const std::vector<std::pair<void*, size_t>>& bufs);

  // Submits all requests in `reqs` in batched io_uring_enter waves and waits for completion.
  // Throws std::runtime_error on short read or kernel I/O error.
  void read_batch(const NvmeReadReq* reqs, size_t count);

  // Non-blocking async submit of up to `sq_entries` requests from `reqs[0..count)`.
  // Call `wait_async` with the exact same `reqs` and `count` before reading the destination
  // buffers; any overflow beyond `sq_entries` (or fallback preads when io_uring is inactive)
  // is completed inside `wait_async`.
  void submit_async(const NvmeReadReq* reqs, size_t count);
  void wait_async(const NvmeReadReq* reqs, size_t count);
  // Incremental async reaping: waits until at least one in-flight CQE completes from the
  // currently submitted wave (`count <= queue_capacity()`), fills `out_indices[0..n)` with
  // successfully completed request indices in `reqs`, and returns `n` (0 when none remain).
  // Call `wait_async` afterward to finish any additional waves or fallback reads.
  uint32_t wait_some_async(const NvmeReadReq* reqs, size_t count, uint32_t* out_indices, uint32_t max_out);
  // Drain only remaining in-flight CQEs (without submitting further waves or rethrowing),
  // safe to call during error unwind before recycling destination buffers.
  void drain_inflight(const NvmeReadReq* reqs, size_t count) noexcept;

  bool uring_active() const { return uring_active_; }
  bool o_direct_active(uint32_t fd_index = 0) const {
    return fd_index < fd_direct_.size() && fd_direct_[fd_index] != 0;
  }
  bool fixed_buffers_active() const { return fixed_bufs_; }
  uint32_t queue_capacity() const { return sq_entries_; }
  uint32_t inflight() const { return inflight_; }
  uint64_t total_reads() const { return total_reads_; }
  uint64_t total_bytes() const { return total_bytes_; }

 private:
  void init_files(const std::vector<std::string>& paths, uint32_t queue_depth, bool try_o_direct);
  void finish_cqe(const NvmeReadReq& req, int32_t res);

  std::vector<int> fds_;
  std::vector<uint8_t> fd_direct_;
  int ring_fd_ = -1;
  bool uring_active_ = false;
  bool fixed_bufs_ = false;
  uint32_t sq_entries_ = 0;
  uint32_t cq_entries_ = 0;
  uint32_t inflight_ = 0;

  void* sq_ring_ = nullptr;
  size_t sq_ring_sz_ = 0;
  void* cq_ring_ = nullptr;
  size_t cq_ring_sz_ = 0;
  void* sqes_ = nullptr;
  size_t sqes_sz_ = 0;

  uint32_t* sq_head_ = nullptr;
  uint32_t* sq_tail_ = nullptr;
  uint32_t* sq_mask_ = nullptr;
  uint32_t* sq_array_ = nullptr;
  uint32_t* cq_head_ = nullptr;
  uint32_t* cq_tail_ = nullptr;
  uint32_t* cq_mask_ = nullptr;
  void* cqes_ = nullptr;

  uint64_t total_reads_ = 0;
  uint64_t total_bytes_ = 0;
};

}  // namespace loader
