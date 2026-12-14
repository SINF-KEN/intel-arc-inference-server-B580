#pragma once
#include <atomic>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <thread>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/sync_event.h"
#include "loader/safetensors.h"
#include "runtime/buffers.h"
#include "runtime/prefill/bf16_packed3.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace runtime::prefill {

// Original [N][K] BF16 matrices, in the order the dense walk consumes them.
// Each pass traverses the list once, whether it has one token or a whole prompt.
//
// In auto (overlap=true) mode:
//   - VRAM and RAM weights are stored losslessly in Bf16Packed3 (69.9% size, 100% bit-exact).
//   - Small-batch decode/verify (rows <= 16) runs RAM & NVMe weights directly on CPU AVX-512 BF16
//     (fused decompress + vdpbf16ps at ~78 GB/s effective BF16) while GPU runs VRAM weights,
//     avoiding PCIe weight transfers entirely.
//   - Prefill (rows > 16) streams compressed Bf16Packed3 blobs over the dedicated Level Zero
//     copy engine into double-buffered VRAM staging and unpacks on GPU in parallel with DPAS GEMM.
//   - Any overflow weights on NVMe are prefetched through persistent O_DIRECT fds into a 3-slot
//     4096B-aligned plain-RAM ring buffer with zero per-tensor thread creation or page-cache bloat.
class Bf16Stream {
 public:
  Bf16Stream(l0::Context& ctx, const loader::SafetensorsSet& set, const model::ModelDesc& d,
             size_t gpu_budget, size_t host_budget, bool overlap);
  ~Bf16Stream();
  Bf16Stream(const Bf16Stream&) = delete;
  Bf16Stream& operator=(const Bf16Stream&) = delete;

  void begin(Context& cx, PrefillScratch& s, const l0::Mem& embed, uint32_t rows);
  void linear(Context& cx, KernelCache& kc, uint32_t layer, const model::FusedLinear& w, const uint16_t* x,
              uint32_t rows, float* out);
  void finish(Context& cx);

  bool overlap() const { return overlap_; }
  CpuPool* cpu_pool() const { return cpu_pool_.get(); }
  l0::Mem& dev_raw() { return *dev_raw_; }
  l0::Mem* dev_comp0() { return dev_comp_.empty() ? nullptr : &dev_comp_[0]; }
  const void* lm_head_packed() const { return lm_head_packed_ ? lm_head_packed_->ptr() : nullptr; }
  l0::Mem* host_x() { return host_x_.get(); }
  l0::Mem* host_out() { return host_out_.get(); }

 private:
  enum class Tier : uint8_t { Disk, Host, HostPci, Gpu };
  struct AlignedDeleter {
    void operator()(uint8_t* p) const noexcept { std::free(p); }
  };
  struct Part {
    uint32_t layer;
    model::LinearId id;
    const loader::TensorInfo* tensor;
    Tier tier = Tier::Disk;
    std::unique_ptr<l0::Mem> cache;                       // VRAM (Gpu) or serial Host
    std::unique_ptr<uint8_t, AlignedDeleter> host_blob;   // plain aligned RAM (overlap Host, 0 GPU GTT)
    size_t host_bytes = 0;                                // packed3 byte length (Host or packed Disk)
    uint64_t disk_cache_off = 0;                          // 4096B-aligned offset in packed3 NVMe overflow file
    size_t disk_cache_bytes = 0;                          // 4096B-aligned read length in packed3 NVMe overflow file
    bool disk_packed = false;
    bool is_pdep = false;                                 // true: Bf16PackedPdep (~67%), false: Bf16Packed3 (~70%)
  };
  struct DiskSlot {
    int part_idx = -1;
    size_t lead = 0;
    bool ready = false;
    bool in_use = false;
  };

  void open_direct_fds();
  void close_direct_fds();
  void read_direct(const loader::TensorInfo& t, void* aligned_buf, size_t& lead_out) const;
  void read_direct_fd(int fd, uint64_t off, uint64_t bytes, void* aligned_buf) const;
  size_t build_disk_packed_cache();

  // Background NVMe ring reader (overlap=true).
  void io_loop();
  void start_disk_pass();
  void stop_disk_pass();
  int acquire_disk_slot(int part_idx, const uint16_t*& ptr_out);
  void release_disk_slot(int slot);

  // Dedicated copy-engine double-buffer pipeline for prefill (rows > 16) and HostPci decode (rows <= 16).
  void enqueue_next_pci();
  void enqueue_next_host_pci();

  // Serial reference path (overlap=false).
  void prefetch_serial();
  const uint16_t* weight_serial(Context& cx, const Part& part);

  const loader::SafetensorsSet& set_;
  std::vector<Part> parts_;
  std::vector<int> direct_fds_;
  int disk_cache_fd_ = -1;                  // unlinked FS_NOCOW_FL + O_DIRECT packed3 NVMe overflow file
  bool overlap_;

  // Persistent worker pool for AVX-512 compression & CPU decode GEMM.
  std::unique_ptr<CpuPool> cpu_pool_;
  // Persistent 4-thread I/O pool for parallel O_DIRECT pread.
  std::unique_ptr<CpuPool> io_pool_;

  // Staging & device transfer buffers.
  static constexpr unsigned kRingSlots = 4;
  std::vector<l0::Mem> staging_;            // 2 host buffers (serial mode only)
  std::vector<std::unique_ptr<uint8_t, AlignedDeleter>> disk_ring_;  // kRingSlots 4096B-aligned plain RAM for true O_DIRECT
  std::vector<l0::Mem> pci_bounce_;         // 2 reusable zeMemAllocHost bounce buffers for prefill DMA (0 GTT bloat)
  std::unique_ptr<l0::Mem> dev_raw_;        // unpacked [N][K] BF16 on GPU (or transfer buf in serial)
  std::vector<l0::Mem> dev_comp_;           // 2 VRAM staging slots for copy engine (overlap)
  std::unique_ptr<l0::Mem> lm_head_packed_; // lossless Bf16Packed3 lm_head in VRAM (overlap)
  std::unique_ptr<l0::Mem> host_x_;         // tiny host activation bounce buffer (rows <= 16)
  std::unique_ptr<l0::Mem> host_out_;       // tiny host fp32 output bounce buffer (rows <= 16)

  // Dedicated copy engine & per-part event pool (overlap).
  std::unique_ptr<l0::CmdList> copy_cl_;
  std::unique_ptr<l0::SyncEventPool> events_;

  // Background NVMe ring state (overlap).
  std::thread io_thread_;
  std::mutex io_mu_;
  std::condition_variable io_cv_;
  std::vector<int> disk_parts_;
  DiskSlot ring_[kRingSlots];
  size_t disk_queue_pos_ = 0;
  uint64_t io_pass_gen_ = 0;
  bool io_active_ = false;
  bool io_cancel_ = false;
  bool io_stop_ = false;
  std::exception_ptr io_err_;

  // Per-pass cursor state.
  size_t cursor_ = 0;
  uint32_t pass_rows_ = 0;
  bool use_cpu_ = false;
  bool profile_ = false;
  double prof_t0_ = 0, prof_wait_ms_ = 0, prof_cpu_host_ms_ = 0, prof_disk_wait_ms_ = 0, prof_cpu_disk_ms_ = 0;
  size_t prof_host_raw_ = 0, prof_disk_raw_ = 0;

  // Prefill PCIe lookahead state (overlap && !use_cpu_) and HostPci decode lookahead (use_cpu_).
  std::vector<size_t> host_pci_parts_;
  size_t host_pci_cursor_ = 0;
  size_t pci_next_ = 0;
  unsigned pci_slot_ = 0;
  int slot_owner_[2] = {-1, -1};
  std::vector<int> part_pci_slot_;          // which dev_comp_ slot [0/1] holds part idx

  // Serial fallback state.
  size_t next_ = 0, slot_ = 0;
  std::future<void> reading_;
};

}  // namespace runtime::prefill
