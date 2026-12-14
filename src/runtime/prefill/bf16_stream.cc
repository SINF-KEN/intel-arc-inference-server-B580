#include "runtime/prefill/bf16_stream.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <unistd.h>
#if defined(__linux__)
#include <linux/fs.h>
#include <sys/ioctl.h>
#include <sys/statvfs.h>
#include <sys/vfs.h>
#endif

#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <print>
#include <stdexcept>

#include "runtime/prefill/bf16_plan.h"
#include "runtime/prefill/gemm_l0.h"

namespace runtime::prefill {

namespace {

constexpr uint32_t kCpuDecodeMaxRows = 16;
constexpr uint64_t kAlign = 4096;
constexpr uint64_t kIoChunk = uint64_t(4) << 20;

size_t round_up(size_t n, size_t align) { return (n + align - 1) / align * align; }

double now_ms() {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

}  // namespace

void Bf16Stream::open_direct_fds() {
  const auto& names = set_.file_names();
  direct_fds_.assign(names.size(), -1);
  // Look up path via any tensor in each file, or reconstruct from snapshot dir via first tensor.
  for (const auto& [name, t] : set_.tensors()) {
    (void)name;
    if (t.file < direct_fds_.size() && direct_fds_[t.file] < 0) {
      const std::string path = set_.file_path(t);
      int fd = ::open(path.c_str(), O_RDONLY | O_DIRECT);
      if (fd < 0) fd = ::open(path.c_str(), O_RDONLY);
      direct_fds_[t.file] = fd;
    }
  }
}

void Bf16Stream::close_direct_fds() {
  for (int& fd : direct_fds_) {
    if (fd >= 0) {
      ::close(fd);
      fd = -1;
    }
  }
}

void Bf16Stream::read_direct(const loader::TensorInfo& t, void* aligned_buf, size_t& lead_out) const {
  const uint64_t begin = set_.file_offset(t);
  const uint64_t bytes = set_.bytes(t);
  const uint64_t end = begin + bytes;
  const uint64_t aligned_begin = begin & ~(kAlign - 1);
  lead_out = size_t(begin - aligned_begin);
  if (bytes == 0) return;

  const int fd = (t.file < direct_fds_.size()) ? direct_fds_[t.file] : -1;
  if (fd < 0) {
    lead_out = 0;
    set_.read_into(t, aligned_buf, 4);
    return;
  }

  const uint64_t total_aligned = end - aligned_begin;
  const uint64_t nchunks = (total_aligned + kIoChunk - 1) / kIoChunk;
  std::atomic<uint64_t> next{0};
  std::atomic<bool> short_read{false};
  auto* dst = static_cast<uint8_t*>(aligned_buf);

  io_pool_->run([&](unsigned, unsigned) {
    for (uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < nchunks &&
                     !short_read.load(std::memory_order_relaxed);) {
      const uint64_t off = k * kIoChunk;
      const uint64_t at = aligned_begin + off;
      const uint64_t want = std::min(kIoChunk, end - at);
      const uint64_t len = (want + kAlign - 1) & ~(kAlign - 1);
      uint64_t got = 0;
      while (got < want) {
        const ssize_t n = ::pread(fd, dst + off + got, size_t(len - got), off_t(at + got));
        if (n <= 0) break;
        got += uint64_t(n);
      }
      if (got < want) {
        short_read.store(true, std::memory_order_relaxed);
        break;
      }
    }
  });
  if (short_read.load(std::memory_order_relaxed))
    throw std::runtime_error(set_.file_path(t) + ": short O_DIRECT read");
#if defined(__linux__)
  // Filesystems that silently fall back from O_DIRECT to buffered I/O (e.g. btrfs compress=zstd)
  // populate gigabytes of page cache per pass, which under high vm.swappiness pushes our packed
  // RAM weights into zram/swap. Evict each streamed extent immediately (a ~5us no-op on true O_DIRECT).
  (void)::posix_fadvise(fd, off_t(aligned_begin), off_t(end - aligned_begin), POSIX_FADV_DONTNEED);
#endif
}

void Bf16Stream::read_direct_fd(int fd, uint64_t off_base, uint64_t bytes, void* aligned_buf) const {
  if (bytes == 0) return;
  const uint64_t nchunks = (bytes + kIoChunk - 1) / kIoChunk;
  std::atomic<uint64_t> next{0};
  std::atomic<bool> short_read{false};
  auto* dst = static_cast<uint8_t*>(aligned_buf);

  io_pool_->run([&](unsigned, unsigned) {
    for (uint64_t k; (k = next.fetch_add(1, std::memory_order_relaxed)) < nchunks &&
                     !short_read.load(std::memory_order_relaxed);) {
      const uint64_t off = k * kIoChunk;
      const uint64_t want = std::min(kIoChunk, bytes - off);
      uint64_t got = 0;
      while (got < want) {
        const ssize_t n = ::pread(fd, dst + off + got, size_t(want - got), off_t(off_base + off + got));
        if (n <= 0) break;
        got += uint64_t(n);
      }
      if (got < want) {
        short_read.store(true, std::memory_order_relaxed);
        break;
      }
    }
  });
  if (short_read.load(std::memory_order_relaxed))
    throw std::runtime_error("Bf16Stream: short O_DIRECT read from packed3 overflow file");
}

size_t Bf16Stream::build_disk_packed_cache() {
#if !defined(__linux__)
  return 0;
#else
  if (disk_parts_.empty()) return 0;
  size_t disk_raw_est = 0;
  for (int idx : disk_parts_) disk_raw_est += set_.bytes(*parts_[size_t(idx)].tensor);
  const size_t need_bytes = size_t(double(disk_raw_est) * 0.72) + (2ull << 30);

  // Prefer the checkpoint's own directory (same NVMe), else /var/tmp; never use tmpfs (RAM).
  std::vector<std::string> dirs;
  const std::filesystem::path shard_dir =
      std::filesystem::path(set_.file_path(*parts_[size_t(disk_parts_[0])].tensor)).parent_path();
  if (!shard_dir.empty()) dirs.push_back(shard_dir.string());
  dirs.push_back("/var/tmp");

  int wfd = -1, rfd = -1;
  for (const auto& dir : dirs) {
    struct statfs sfs{};
    if (::statfs(dir.c_str(), &sfs) != 0) continue;
    constexpr unsigned long kTmpfsMagic = 0x01021994ul;
    constexpr unsigned long kRamfsMagic = 0x858458f6ul;
    if (static_cast<unsigned long>(sfs.f_type) == kTmpfsMagic ||
        static_cast<unsigned long>(sfs.f_type) == kRamfsMagic)
      continue;
    struct statvfs svfs{};
    if (::statvfs(dir.c_str(), &svfs) != 0) continue;
    if (uint64_t(svfs.f_bavail) * uint64_t(svfs.f_frsize) < need_bytes) continue;

    std::string tmpl = dir + "/.b70-bf16-packed3-XXXXXX";
    std::vector<char> path_buf(tmpl.begin(), tmpl.end());
    path_buf.push_back('\0');
    wfd = ::mkstemp(path_buf.data());
    if (wfd < 0) continue;
    // Disable CoW + compression on btrfs before writing any data -> pure hardware NVMe O_DIRECT speed.
    int fl = 0;
    if (::ioctl(wfd, FS_IOC_GETFLAGS, &fl) == 0) {
      fl |= FS_NOCOW_FL;
      (void)::ioctl(wfd, FS_IOC_SETFLAGS, &fl);
    }
    rfd = ::open(path_buf.data(), O_RDONLY | O_DIRECT);
    // Unlink immediately so zero temp files are ever left behind even on SIGKILL.
    (void)::unlink(path_buf.data());
    if (rfd >= 0) break;
    ::close(wfd);
    wfd = -1;
  }
  if (wfd < 0 || rfd < 0) return 0;

  std::vector<uint8_t> packed_tmp;
  size_t lead_cur = 0, lead_next = 0;
  std::future<void> next_read;
  read_direct(*parts_[size_t(disk_parts_[0])].tensor, disk_ring_[0].get(), lead_cur);

  uint64_t file_off = 0;
  size_t total_packed = 0;
  const size_t comp_slot = dev_comp_.empty() ? 0 : dev_comp_[0].size();
  bool write_ok = true;
  for (size_t k = 0; k < disk_parts_.size(); ++k) {
    const unsigned cur_b = unsigned(k & 1);
    const unsigned nxt_b = cur_b ^ 1;
    if (k + 1 < disk_parts_.size()) {
      const auto* nt = parts_[size_t(disk_parts_[k + 1])].tensor;
      void* dst = disk_ring_[nxt_b].get();
      next_read = std::async(std::launch::async, [this, nt, dst, &lead_next] {
        read_direct(*nt, dst, lead_next);
      });
    }

    auto& part = parts_[size_t(disk_parts_[k])];
    const uint32_t N = uint32_t(part.tensor->shape[0]);
    const uint32_t K = uint32_t(part.tensor->shape[1]);
    const auto* raw_ptr = reinterpret_cast<const uint16_t*>(disk_ring_[cur_b].get() + lead_cur);
    const size_t cbytes = pack_bf16_pdep(*cpu_pool_, raw_ptr, N, K, packed_tmp);
    const size_t rbytes = set_.bytes(*part.tensor);
    const bool keep_packed = (cbytes <= comp_slot && cbytes < rbytes);
    size_t padded = 0;
    if (keep_packed) {
      padded = round_up(cbytes, kAlign);
      packed_tmp.resize(padded, 0);
      size_t written = 0;
      while (written < padded) {
        const ssize_t n = ::pwrite(wfd, packed_tmp.data() + written, padded - written, off_t(file_off + written));
        if (n <= 0) {
          write_ok = false;
          break;
        }
        written += size_t(n);
      }
    }
    if (next_read.valid()) {
      next_read.get();
      lead_cur = lead_next;
    }
    if (!write_ok) break;
    if (keep_packed) {
      part.host_bytes = cbytes;
      part.disk_cache_off = file_off;
      part.disk_cache_bytes = padded;
      part.disk_packed = true;
      part.is_pdep = true;
      file_off += padded;
      total_packed += cbytes;
    }
  }

  if (write_ok) {
    (void)::fdatasync(wfd);
    (void)::posix_fadvise(wfd, 0, off_t(file_off), POSIX_FADV_DONTNEED);
    ::close(wfd);
    disk_cache_fd_ = rfd;
    return total_packed;
  }
  ::close(wfd);
  ::close(rfd);
  for (int idx : disk_parts_) parts_[size_t(idx)].disk_packed = false;
  return 0;
#endif
}

void Bf16Stream::io_loop() {
  uint64_t seen_gen = 0;
  for (;;) {
    int slot = -1;
    int part_idx = -1;
    uint64_t my_gen = 0;
    {
      std::unique_lock lock(io_mu_);
      io_cv_.wait(lock, [&] {
        if (io_stop_) return true;
        if (!io_active_ || io_cancel_) return false;
        if (disk_queue_pos_ >= disk_parts_.size()) return false;
        for (unsigned s = 0; s < kRingSlots; ++s)
          if (ring_[s].part_idx < 0 && !ring_[s].in_use) return true;
        return false;
      });
      if (io_stop_) return;
      my_gen = io_pass_gen_;
      seen_gen = my_gen;
      for (unsigned s = 0; s < kRingSlots; ++s) {
        if (ring_[s].part_idx < 0 && !ring_[s].in_use) {
          slot = int(s);
          part_idx = disk_parts_[disk_queue_pos_++];
          ring_[s].part_idx = part_idx;
          ring_[s].ready = false;
          break;
        }
      }
    }
    if (slot < 0) continue;

    size_t lead = 0;
    std::exception_ptr err;
    try {
      const auto& p = parts_[size_t(part_idx)];
      if (p.disk_packed && disk_cache_fd_ >= 0) {
        read_direct_fd(disk_cache_fd_, p.disk_cache_off, p.disk_cache_bytes, disk_ring_[size_t(slot)].get());
        lead = 0;
      } else {
        read_direct(*p.tensor, disk_ring_[size_t(slot)].get(), lead);
      }
    } catch (...) {
      err = std::current_exception();
    }

    {
      std::lock_guard lock(io_mu_);
      if (err && !io_err_) io_err_ = err;
      if (my_gen == io_pass_gen_ && !io_cancel_) {
        ring_[slot].lead = lead;
        ring_[slot].ready = true;
      } else {
        ring_[slot].part_idx = -1;
        ring_[slot].ready = false;
      }
    }
    io_cv_.notify_all();
    (void)seen_gen;
  }
}

void Bf16Stream::start_disk_pass() {
  if (disk_parts_.empty()) return;
  {
    std::lock_guard lock(io_mu_);
    io_cancel_ = false;
    io_err_ = nullptr;
    disk_queue_pos_ = 0;
    for (unsigned s = 0; s < kRingSlots; ++s) ring_[s] = {};
    ++io_pass_gen_;
    io_active_ = true;
  }
  io_cv_.notify_all();
}

void Bf16Stream::stop_disk_pass() {
  if (disk_parts_.empty()) return;
  {
    std::unique_lock lock(io_mu_);
    io_cancel_ = true;
    io_active_ = false;
    // Wait until any in-flight read_direct finishes touching ring slots.
    io_cv_.wait(lock, [&] {
      for (unsigned s = 0; s < kRingSlots; ++s)
        if (ring_[s].part_idx >= 0 && !ring_[s].ready) return false;
      return true;
    });
    for (unsigned s = 0; s < kRingSlots; ++s) ring_[s] = {};
  }
}

int Bf16Stream::acquire_disk_slot(int part_idx, const uint16_t*& ptr_out) {
  std::unique_lock lock(io_mu_);
  io_cv_.wait(lock, [&] {
    if (io_err_) return true;
    for (unsigned s = 0; s < kRingSlots; ++s)
      if (ring_[s].part_idx == part_idx && ring_[s].ready) return true;
    return false;
  });
  if (io_err_) std::rethrow_exception(io_err_);
  for (unsigned s = 0; s < kRingSlots; ++s) {
    if (ring_[s].part_idx == part_idx && ring_[s].ready) {
      ring_[s].in_use = true;
      ptr_out = reinterpret_cast<const uint16_t*>(disk_ring_[s].get() + ring_[s].lead);
      return int(s);
    }
  }
  throw std::logic_error("Bf16Stream: disk slot missing for part");
}

void Bf16Stream::release_disk_slot(int slot) {
  {
    std::lock_guard lock(io_mu_);
    ring_[slot] = {};
  }
  io_cv_.notify_all();
}

Bf16Stream::Bf16Stream(l0::Context& ctx, const loader::SafetensorsSet& set, const model::ModelDesc& d,
                       size_t gpu_budget, size_t host_budget, bool overlap)
    : set_(set), overlap_(overlap) {
  size_t total = 0, largest = 0;
  for (const auto& layer : d.layer_descs()) {
    const std::string prefix = "model.language_model." + model::Qwen35::layer_prefix(layer.index);
    for (const auto& w : layer.linears) {
      if (w.id == model::LinearId::AB) continue;   // resident, padded and tiled
      size_t n = 0;
      for (const auto& part : w.parts) {
        const auto name = prefix + part + ".weight";
        const auto it = set.tensors().find(name);
        if (it == set.tensors().end()) throw std::runtime_error("missing BF16 tensor " + name);
        const auto& t = it->second;
        if (t.dtype != "BF16" || t.shape.size() != 2 || t.shape[1] != w.shape.K || !t.shape[0] ||
            t.shape[0] % 256 || t.shape[0] > w.shape.N || set.bytes(t) != t.shape[0] * w.shape.K * 2)
          throw std::runtime_error(name + ": expected a BF16 matrix matching Qwen3.8-27B");
        n += t.shape[0];
        parts_.push_back({layer.index, w.id, &t, Tier::Disk, nullptr, nullptr, 0, 0, 0, false, false});
        total += set.bytes(t);
        largest = std::max(largest, set.bytes(t));
      }
      if (n != w.shape.N) throw std::runtime_error(prefix + w.parts.front() + ": wrong projection width");
    }
  }

  if (!overlap_) {
    // Reference serial mode: uncompressed GPU streaming without read-ahead or CPU offload.
    if (gpu_budget < largest) throw std::runtime_error("no room for the BF16 transfer buffer at this context");
    dev_raw_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, largest);
    gpu_budget = std::min(total, gpu_budget - largest);
    host_budget = std::min(total - gpu_budget, host_budget);
    for (unsigned i = 0; i < 2; ++i) staging_.emplace_back(ctx, l0::MemKind::Host, largest, kAlign);

    l0::CmdList imm = l0::CmdList::immediate(ctx);
    size_t gpu = 0, host = 0, seen = 0;
    for (auto& part : parts_) {
      const size_t bytes = set.bytes(*part.tensor);
      seen += bytes;
      const auto target = [&](size_t budget) { return size_t(double(budget) * double(seen) / double(total)); };
      if (gpu + bytes <= gpu_budget && gpu + bytes / 2 <= target(gpu_budget)) {
        part.cache = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
        part.tier = Tier::Gpu;
        set.read_into(*part.tensor, staging_.front().ptr(), 4);
        imm.copy(part.cache->ptr(), staging_.front().ptr(), bytes);
        gpu += bytes;
      } else if (host + bytes <= host_budget && host + bytes / 2 <= target(host_budget)) {
        part.cache = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, bytes);
        part.tier = Tier::Host;
        set.read_into(*part.tensor, part.cache->ptr(), 4);
        host += bytes;
      }
    }
    std::print(stderr, "BF16 body: {:.3f} GB on card, {:.3f} GB in RAM, {:.3f} GB read per pass, read-ahead off\n",
               gpu / 1e9, host / 1e9, (total - gpu - host) / 1e9);
    return;
  }

  // Advanced auto mode: lossless Bf16Packed3 compression + hybrid AVX-512 decode + async copy engine + O_DIRECT ring.
  // Drop any page cache faulted in during load_stream_base before allocating host blobs.
  set_.drop_page_cache();
  const size_t comp_slot = bf16_comp_slot_bytes(largest);
  const size_t gpu_scratch = largest + 2 * comp_slot;
  if (gpu_budget < gpu_scratch) throw std::runtime_error("no room for the BF16 transfer/unpack buffers at this context");
  dev_raw_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, largest);
  for (unsigned i = 0; i < 2; ++i) dev_comp_.emplace_back(ctx, l0::MemKind::Device, comp_slot);
  gpu_budget -= gpu_scratch;

  // Tiny host bounce buffers for CPU decode (rows <= 16) and 2 reusable PCIe bounce buffers for prefill DMA.
  host_x_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size_t(kCpuDecodeMaxRows) * d.intermediate * 2, 64);
  host_out_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, size_t(kCpuDecodeMaxRows) * (2 * d.intermediate) * 4, 64);
  const size_t stage_bytes = round_up(largest + 2 * kAlign, kAlign);
  for (unsigned i = 0; i < 2; ++i) pci_bounce_.emplace_back(ctx, l0::MemKind::Host, stage_bytes, kAlign);

  copy_cl_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx));
  events_ = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx},
                                                uint32_t(2 * parts_.size()));
  part_pci_slot_.assign(parts_.size(), -1);

  // Short 250us spin on cpu_pool_ bridges ~80us GPU norm/SwiGLU gaps between consecutive linears
  // without futex wake latency, while io_pool_ stays non-spinning so NVMe reads never contend.
  cpu_pool_ = std::make_unique<CpuPool>(0, /*spin=*/true);
  io_pool_ = std::make_unique<CpuPool>(4, /*spin=*/false);
  open_direct_fds();

  l0::CmdList imm = l0::CmdList::immediate(ctx);
  // Pack lm_head losslessly into VRAM before sizing body weights (~1.78 GB vs 2.54 GB raw BF16).
  {
    auto lm_it = set_.tensors().find("lm_head.weight");
    if (lm_it == set_.tensors().end()) lm_it = set_.tensors().find("model.language_model.lm_head.weight");
    if (lm_it == set_.tensors().end()) throw std::runtime_error("missing BF16 tensor lm_head.weight");
    const auto& lm_t = lm_it->second;
    if (lm_t.dtype != "BF16" || lm_t.shape.size() != 2 || lm_t.shape[0] != model::Qwen35::kVocab ||
        lm_t.shape[1] != d.hidden || set_.bytes(lm_t) != size_t(model::Qwen35::kVocab) * d.hidden * 2)
      throw std::runtime_error("lm_head.weight: expected BF16 [vocab, hidden] matching Qwen3.8-27B");
    const uint32_t lm_n = uint32_t(lm_t.shape[0]);
    const uint32_t lm_k = uint32_t(lm_t.shape[1]);
    const size_t lm_raw_alloc = round_up(set_.bytes(lm_t) + 2 * kAlign, kAlign);
    std::unique_ptr<uint8_t, AlignedDeleter> lm_raw(static_cast<uint8_t*>(std::aligned_alloc(kAlign, lm_raw_alloc)));
    if (!lm_raw) throw std::bad_alloc();
#if defined(__linux__)
    (void)madvise(lm_raw.get(), lm_raw_alloc, MADV_NOHUGEPAGE);
#endif
    size_t lm_lead = 0;
    read_direct(lm_t, lm_raw.get(), lm_lead);
    std::vector<uint8_t> lm_packed;
    const size_t lm_cbytes =
        pack_bf16_3bit(*cpu_pool_, reinterpret_cast<const uint16_t*>(lm_raw.get() + lm_lead), lm_n, lm_k, lm_packed);
    lm_raw.reset();
    if (lm_cbytes > gpu_budget) throw std::runtime_error("no VRAM room for packed lm_head at this context");
    lm_head_packed_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, lm_cbytes, 64);
    for (size_t off = 0; off < lm_cbytes; off += stage_bytes) {
      const size_t chunk = std::min(stage_bytes, lm_cbytes - off);
      std::memcpy(pci_bounce_[0].ptr(), lm_packed.data() + off, chunk);
      imm.copy(lm_head_packed_->as<uint8_t>() + off, pci_bounce_[0].ptr(), chunk);
    }
    gpu_budget -= lm_cbytes;
    std::print(stderr, "BF16 lm_head (packed3 lossless): {:.3f} GB BF16 in {:.3f} GB VRAM\n",
               set_.bytes(lm_t) / 1e9, lm_cbytes / 1e9);
  }

  // Allocate 4096B-aligned plain system RAM slots for true zero-copy O_DIRECT (Linux btrfs/xe
  // falls back to buffered page-cache I/O when pread targets zeMemAllocHost DRM GEM mappings).
  // Slots 0..1 double as startup load buffers so zero extra RAM is used during load.
  disk_ring_.reserve(kRingSlots);
  for (unsigned i = 0; i < kRingSlots; ++i) {
    auto* p = static_cast<uint8_t*>(std::aligned_alloc(kAlign, stage_bytes));
    if (!p) throw std::bad_alloc();
#if defined(__linux__)
    (void)madvise(p, stage_bytes, MADV_NOHUGEPAGE);
#endif
    disk_ring_.emplace_back(p);
  }

  // Estimate compressed total (~0.670x with 3-PDEP lossless prefix coding across Qwen3.8-27B) to
  // spread GPU, HostPci, Host, and Disk parts uniformly across all 64 layers.
  constexpr double kEstRatio = 0.670;
  const size_t usable_host_budget = host_budget;
  const size_t est_comp_total = size_t(double(total) * kEstRatio);
  const size_t eff_gpu_budget = std::min(est_comp_total, gpu_budget);
  const size_t eff_host_budget = std::min(est_comp_total > eff_gpu_budget ? est_comp_total - eff_gpu_budget : 0,
                                          usable_host_budget);
  // Carve a bounded slice of RAM weights into pinned HostPci buffers streamed by the async copy
  // engine to fused GPU GEMV concurrently with CPU AVX-512. Place both GPU-resident and HostPci
  // weights on sibling parts of multi-part linears (in_proj_qkv, up_proj, q_proj) so GPU GEMV and
  // PCIe DMA overlap 100% with CPU sibling parts with minimal gpu_wait!
  int pci_pct = cpu_has_avx512_bf16() ? 23 : 0;
  if (const char* env = std::getenv("B70_BF16_PCI_PCT")) pci_pct = std::clamp(std::atoi(env), 0, 40);
  const size_t eff_pci_budget =
      std::min(size_t(double(eff_host_budget) * double(pci_pct) / 100.0), (size_t(6) << 30) + (512u << 20));

  const auto est_part_bytes = [&](size_t i) -> size_t {
    return size_t(double(set.bytes(*parts_[i].tensor)) * kEstRatio) + 4096;
  };
  const auto is_qkvz_first = [&](size_t i) -> bool {
    return parts_[i].id == model::LinearId::QkvZ &&
           (i == 0 || parts_[i - 1].layer != parts_[i].layer || parts_[i - 1].id != model::LinearId::QkvZ) &&
           (i + 1 < parts_.size() && parts_[i + 1].layer == parts_[i].layer && parts_[i + 1].id == model::LinearId::QkvZ);
  };
  const auto is_gateup_second = [&](size_t i) -> bool {
    return i > 0 && parts_[i].id == model::LinearId::GateUp &&
           parts_[i - 1].layer == parts_[i].layer && parts_[i - 1].id == model::LinearId::GateUp;
  };
  const auto is_qkv_first = [&](size_t i) -> bool {
    return parts_[i].id == model::LinearId::Qkv &&
           (i == 0 || parts_[i - 1].layer != parts_[i].layer || parts_[i - 1].id != model::LinearId::Qkv) &&
           (i + 1 < parts_.size() && parts_[i + 1].layer == parts_[i].layer && parts_[i + 1].id == model::LinearId::Qkv);
  };

  // Pass 1: assign Tier::Gpu preferentially to overlap-eligible sibling parts (in_proj_qkv hidden
  // behind CPU in_proj_z, then evenly spaced up_proj hidden behind CPU gate_proj), spilling to
  // remaining parts only if GPU budget exceeds all overlap siblings (e.g. 32 GB cards).
  std::vector<Tier> planned(parts_.size(), Tier::Disk);
  size_t g_est = 0;
  {
    std::vector<size_t> qkvz_cands, up_cands;
    for (size_t i = 0; i < parts_.size(); ++i) {
      if (is_qkvz_first(i)) qkvz_cands.push_back(i);
      else if (is_gateup_second(i)) up_cands.push_back(i);
    }
    for (size_t idx : qkvz_cands) {
      const size_t est = est_part_bytes(idx);
      if (g_est + est <= eff_gpu_budget) {
        planned[idx] = Tier::Gpu;
        g_est += est;
      }
    }
    const size_t gpu_rem_for_up = eff_gpu_budget > g_est ? eff_gpu_budget - g_est : 0;
    size_t up_used = 0;
    for (size_t c = 0; c < up_cands.size(); ++c) {
      const size_t idx = up_cands[c];
      const size_t est = est_part_bytes(idx);
      const size_t targ = size_t(double(gpu_rem_for_up) * double(c + 1) / double(up_cands.size()));
      if (g_est + est <= eff_gpu_budget && up_used + est / 2 <= targ) {
        planned[idx] = Tier::Gpu;
        g_est += est;
        up_used += est;
      }
    }
    if (eff_gpu_budget > g_est) {
      size_t rem_raw = 0;
      for (size_t i = 0; i < parts_.size(); ++i)
        if (planned[i] == Tier::Disk) rem_raw += set.bytes(*parts_[i].tensor);
      const size_t gpu_extra = eff_gpu_budget - g_est;
      size_t extra_used = 0, seen = 0;
      for (size_t i = 0; i < parts_.size(); ++i) {
        if (planned[i] != Tier::Disk) continue;
        const size_t raw = set.bytes(*parts_[i].tensor);
        const size_t est = est_part_bytes(i);
        seen += raw;
        const size_t targ = rem_raw ? size_t(double(gpu_extra) * double(seen) / double(rem_raw)) : 0;
        if (g_est + est <= eff_gpu_budget && extra_used + est / 2 <= targ) {
          planned[i] = Tier::Gpu;
          g_est += est;
          extra_used += est;
        }
      }
    }
  }
  // Pass 2: fill 100% of total Host budget across remaining non-Gpu parts, keeping layers 0..7
  // free of Disk parts AND prioritizing multi-part siblings (GateUp, Qkv, QkvZ) in Host so
  // Pass 3 has the full sibling pool for zero-stall HostPci overlap (only standalone Down/OutProj/
  // OProj in layers >= 8 spill to Disk if RAM is tight).
  {
    const auto is_standalone = [&](size_t i) -> bool {
      return parts_[i].id == model::LinearId::Down || parts_[i].id == model::LinearId::OutProj ||
             parts_[i].id == model::LinearId::OProj;
    };
    size_t h_est = 0;
    // 2a. Keep all layers 0..7 and all multi-part siblings in Host first.
    for (size_t i = 0; i < parts_.size(); ++i) {
      if (planned[i] != Tier::Disk) continue;
      if (parts_[i].layer < 8 || !is_standalone(i)) {
        const size_t est = est_part_bytes(i);
        if (h_est + est <= eff_host_budget) {
          planned[i] = Tier::Host;
          h_est += est;
        }
      }
    }
    // 2b. Fill remaining Host budget proportionally across standalone parts in layers >= 8.
    size_t rem_raw = 0;
    for (size_t i = 0; i < parts_.size(); ++i)
      if (planned[i] == Tier::Disk) rem_raw += set.bytes(*parts_[i].tensor);
    const size_t h_rem = eff_host_budget > h_est ? eff_host_budget - h_est : 0;
    size_t extra_used = 0, seen = 0;
    for (size_t i = 0; i < parts_.size(); ++i) {
      if (planned[i] != Tier::Disk) continue;
      const size_t raw = set.bytes(*parts_[i].tensor);
      const size_t est = est_part_bytes(i);
      seen += raw;
      const size_t targ = rem_raw ? size_t(double(h_rem) * double(seen) / double(rem_raw)) : 0;
      if (h_est + est <= eff_host_budget && extra_used + est / 2 <= targ) {
        planned[i] = Tier::Host;
        h_est += est;
        extra_used += est;
      }
    }
  }
  // Pass 3: promote eligible sibling parts (remaining up_proj whose gate_proj is Host, and q_proj
  // whose k_proj/v_proj are Host) from Tier::Host to Tier::HostPci, evenly spaced across layers 2..63.
  if (eff_pci_budget > 0) {
    std::vector<size_t> cand;
    size_t cand_est_total = 0;
    for (size_t i = 0; i < parts_.size(); ++i) {
      if (planned[i] != Tier::Host || parts_[i].layer < 2) continue;
      if (is_gateup_second(i) && planned[i - 1] == Tier::Host) {
        cand.push_back(i);
        cand_est_total += est_part_bytes(i);
      } else if (is_qkv_first(i) && i + 2 < parts_.size() &&
                 planned[i + 1] == Tier::Host && planned[i + 2] == Tier::Host) {
        cand.push_back(i);
        cand_est_total += est_part_bytes(i);
      }
    }
    const size_t pci_target = std::min(eff_pci_budget, cand_est_total);
    size_t p_est = 0, cand_seen = 0;
    for (size_t idx : cand) {
      const size_t est = est_part_bytes(idx);
      cand_seen += est;
      const size_t targ = cand_est_total ? size_t(double(pci_target) * double(cand_seen) / double(cand_est_total)) : 0;
      if (p_est + est <= eff_pci_budget && p_est + est / 2 <= targ) {
        planned[idx] = Tier::HostPci;
        p_est += est;
      }
    }
  }

  // Collect list of parts to load at startup (Gpu + Host), read+compress pipelined!
  std::vector<size_t> to_load;
  to_load.reserve(parts_.size());
  for (size_t i = 0; i < parts_.size(); ++i)
    if (planned[i] != Tier::Disk) to_load.push_back(i);

  std::vector<uint8_t> packed_tmp;
  size_t gpu_comp = 0, gpu_raw = 0, pci_comp = 0, pci_raw = 0, host_comp = 0, host_raw = 0;

  if (!to_load.empty()) {
    size_t lead_cur = 0, lead_next = 0;
    std::future<void> next_read;
    read_direct(*parts_[to_load[0]].tensor, disk_ring_[0].get(), lead_cur);

    for (size_t k = 0; k < to_load.size(); ++k) {
      const unsigned cur_b = unsigned(k & 1);
      const unsigned nxt_b = cur_b ^ 1;
      if (k + 1 < to_load.size()) {
        const auto* nt = parts_[to_load[k + 1]].tensor;
        void* dst = disk_ring_[nxt_b].get();
        next_read = std::async(std::launch::async, [this, nt, dst, &lead_next] {
          read_direct(*nt, dst, lead_next);
        });
      }

      const size_t idx = to_load[k];
      auto& part = parts_[idx];
      const uint32_t N = uint32_t(part.tensor->shape[0]);
      const uint32_t K = uint32_t(part.tensor->shape[1]);
      const auto* raw_ptr = reinterpret_cast<const uint16_t*>(disk_ring_[cur_b].get() + lead_cur);
      // Use Bf16Packed3 (312 GB/s SWAR GPU GEMV) for HostPci q_proj (short k+v CPU sibling, ~0.27ms)
      // and tighter Bf16PackedPdep (67%, 88 GB/s eff CPU) everywhere else (eliminates NVMe overflow).
      const bool use_pdep = !(planned[idx] == Tier::HostPci && is_qkv_first(idx) &&
                              pci_comp + host_comp + set.bytes(*part.tensor) <= usable_host_budget);
      const size_t cbytes = use_pdep ? pack_bf16_pdep(*cpu_pool_, raw_ptr, N, K, packed_tmp)
                                     : pack_bf16_3bit(*cpu_pool_, raw_ptr, N, K, packed_tmp);
      part.is_pdep = use_pdep;
      const size_t rbytes = set.bytes(*part.tensor);

      if (planned[idx] == Tier::Gpu && gpu_comp + cbytes <= gpu_budget) {
        part.cache = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, cbytes, 64);
        part.tier = Tier::Gpu;
        for (size_t off = 0; off < cbytes; off += stage_bytes) {
          const size_t chunk = std::min(stage_bytes, cbytes - off);
          std::memcpy(pci_bounce_[cur_b].ptr(), packed_tmp.data() + off, chunk);
          imm.copy(part.cache->as<uint8_t>() + off, pci_bounce_[cur_b].ptr(), chunk);
        }
        gpu_comp += cbytes;
        gpu_raw += rbytes;
      } else if (planned[idx] == Tier::HostPci && cbytes <= comp_slot &&
                 pci_comp + host_comp + cbytes <= usable_host_budget) {
        part.cache = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, cbytes, 64);
        std::memcpy(part.cache->ptr(), packed_tmp.data(), cbytes);
        // Pre-pin GEM BO via a 64B copy so the first request incurs zero lazy GTT pinning stall.
        copy_cl_->copy(dev_comp_[0].ptr(), part.cache->ptr(), 64);
        part.host_bytes = cbytes;
        part.tier = Tier::HostPci;
        host_pci_parts_.push_back(idx);
        pci_comp += cbytes;
        pci_raw += rbytes;
      } else if (cbytes <= comp_slot && pci_comp + host_comp + cbytes <= usable_host_budget) {
        const size_t alloc_sz = round_up(cbytes, kAlign);
        auto* p = static_cast<uint8_t*>(std::aligned_alloc(kAlign, alloc_sz));
        if (!p) throw std::bad_alloc();
#if defined(__linux__)
        // Disable THP on multi-GB packed weight blobs (requires 4096B page-aligned pointer + length):
        // on kernels with THP=always and high vm.swappiness + zram, THP direct compaction swaps
        // gigabytes of earlier incompressible blobs into zram even while gigabytes of RAM are free.
        (void)madvise(p, alloc_sz, MADV_NOHUGEPAGE);
#endif
        part.host_blob.reset(p);
        part.host_bytes = cbytes;
        part.tier = Tier::Host;
        std::memcpy(part.host_blob.get(), packed_tmp.data(), cbytes);
        host_comp += cbytes;
        host_raw += rbytes;
      } else {
        part.tier = Tier::Disk;
      }

      if (next_read.valid()) {
        next_read.get();
        lead_cur = lead_next;
      }
    }
    copy_cl_->host_synchronize();
  }

  // Rescue any Disk-planned parts that still fit in remaining RAM/VRAM after actual packing
  // (avoids keeping a tiny NVMe overflow file + 713 MB disk ring for a single leftover tensor).
  for (size_t i = 0; i < parts_.size(); ++i) {
    if (parts_[i].tier != Tier::Disk) continue;
    const size_t est = est_part_bytes(i);
    if (pci_comp + host_comp + est > usable_host_budget && gpu_comp + est > gpu_budget) continue;
    size_t lead = 0;
    read_direct(*parts_[i].tensor, disk_ring_[0].get(), lead);
    const uint32_t N = uint32_t(parts_[i].tensor->shape[0]);
    const uint32_t K = uint32_t(parts_[i].tensor->shape[1]);
    const auto* raw_ptr = reinterpret_cast<const uint16_t*>(disk_ring_[0].get() + lead);
    const size_t cbytes = pack_bf16_pdep(*cpu_pool_, raw_ptr, N, K, packed_tmp);
    const size_t rbytes = set.bytes(*parts_[i].tensor);
    parts_[i].is_pdep = true;
    if (gpu_comp + cbytes <= gpu_budget) {
      parts_[i].cache = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, cbytes, 64);
      parts_[i].tier = Tier::Gpu;
      for (size_t off = 0; off < cbytes; off += stage_bytes) {
        const size_t chunk = std::min(stage_bytes, cbytes - off);
        std::memcpy(pci_bounce_[0].ptr(), packed_tmp.data() + off, chunk);
        imm.copy(parts_[i].cache->as<uint8_t>() + off, pci_bounce_[0].ptr(), chunk);
      }
      gpu_comp += cbytes;
      gpu_raw += rbytes;
    } else if (cbytes <= comp_slot && pci_comp + host_comp + cbytes <= usable_host_budget) {
      const size_t alloc_sz = round_up(cbytes, kAlign);
      auto* p = static_cast<uint8_t*>(std::aligned_alloc(kAlign, alloc_sz));
      if (!p) throw std::bad_alloc();
#if defined(__linux__)
      (void)madvise(p, alloc_sz, MADV_NOHUGEPAGE);
#endif
      parts_[i].host_blob.reset(p);
      parts_[i].host_bytes = cbytes;
      parts_[i].tier = Tier::Host;
      std::memcpy(parts_[i].host_blob.get(), packed_tmp.data(), cbytes);
      host_comp += cbytes;
      host_raw += rbytes;
    }
  }

  for (size_t i = 0; i < parts_.size(); ++i)
    if (parts_[i].tier == Tier::Disk) disk_parts_.push_back(int(i));

  // Pack disk-resident overflow parts into a contiguous unlinked FS_NOCOW_FL + O_DIRECT packed3 file
  // (30% fewer NVMe & PCIe bytes, pure hardware NVMe read speed, zero btrfs compression overhead).
  size_t disk_comp = 0;
  if (!disk_parts_.empty()) {
    disk_comp = build_disk_packed_cache();
    io_thread_ = std::thread([this] { io_loop(); });
  } else {
    disk_ring_.clear();
  }

  const size_t disk_raw = total - gpu_raw - pci_raw - host_raw;
  const char* penv = std::getenv("B70_BF16_PROFILE");
  profile_ = penv && penv[0] == '1';
  if (disk_comp > 0) {
    std::print(stderr,
               "BF16 body (pdep lossless): {:.3f} GB BF16 in {:.3f} GB VRAM, {:.3f} GB BF16 in {:.3f} GB PCI-RAM, "
               "{:.3f} GB BF16 in {:.3f} GB CPU-RAM, {:.3f} GB BF16 in {:.3f} GB NVMe/pass, CPU AVX512-BF16 {}, "
               "async copy engine on\n",
               gpu_raw / 1e9, gpu_comp / 1e9, pci_raw / 1e9, pci_comp / 1e9, host_raw / 1e9, host_comp / 1e9,
               disk_raw / 1e9, disk_comp / 1e9, cpu_has_avx512_bf16() ? "on" : "off");
  } else {
    std::print(stderr,
               "BF16 body (pdep lossless): {:.3f} GB BF16 in {:.3f} GB VRAM, {:.3f} GB BF16 in {:.3f} GB PCI-RAM, "
               "{:.3f} GB BF16 in {:.3f} GB CPU-RAM, {:.3f} GB NVMe/pass, CPU AVX512-BF16 {}, async copy engine on\n",
               gpu_raw / 1e9, gpu_comp / 1e9, pci_raw / 1e9, pci_comp / 1e9, host_raw / 1e9, host_comp / 1e9,
               disk_raw / 1e9, cpu_has_avx512_bf16() ? "on" : "off");
  }
}

Bf16Stream::~Bf16Stream() {
  if (reading_.valid()) reading_.wait();
  if (io_thread_.joinable()) {
    {
      std::lock_guard lock(io_mu_);
      io_cancel_ = true;
      io_stop_ = true;
    }
    io_cv_.notify_all();
    io_thread_.join();
  }
  if (disk_cache_fd_ >= 0) {
    ::close(disk_cache_fd_);
    disk_cache_fd_ = -1;
  }
  close_direct_fds();
}

void Bf16Stream::prefetch_serial() {
  while (next_ < parts_.size() && parts_[next_].cache) ++next_;
  if (next_ == parts_.size()) return;
  const auto* t = parts_[next_++].tensor;
  void* dst = staging_[slot_].ptr();
  reading_ = std::async(std::launch::deferred, [this, t, dst] { set_.read_into(*t, dst, 4); });
}

void Bf16Stream::enqueue_next_pci() {
  while (pci_next_ < parts_.size() && parts_[pci_next_].tier == Tier::Gpu) ++pci_next_;
  if (pci_next_ >= parts_.size()) return;

  const size_t idx = pci_next_++;
  const unsigned slot = pci_slot_;
  pci_slot_ ^= 1;
  part_pci_slot_[idx] = int(slot);

  if (slot_owner_[slot] >= 0)
    copy_cl_->wait_event(events_->handle(uint32_t(2 * slot_owner_[slot] + 1)));

  const auto& p = parts_[idx];
  const uint32_t ev_copied = uint32_t(2 * idx);
  if (p.tier == Tier::HostPci) {
    // Direct zero-copy DMA from pinned HostPci buffer (no bounce memcpy!).
    contract_assert(p.host_bytes <= dev_comp_[slot].size());
    copy_cl_->copy(dev_comp_[slot].ptr(), p.cache->ptr(), p.host_bytes);
    copy_cl_->barrier_signal(events_->handle(ev_copied));
  } else if (p.tier == Tier::Host) {
    // Wait until the previous PCIe copy from pci_bounce_[slot] has finished before refilling it.
    if (slot_owner_[slot] >= 0) events_->host_wait(uint32_t(2 * slot_owner_[slot]), UINT64_MAX);
    // Parallel memcpy into reusable pinned bounce buffer (~50 GB/s -> ~2.5 ms, overlapped with other slot's 8.7 ms DMA).
    auto* dst = pci_bounce_[slot].as<uint8_t>();
    const uint8_t* src = p.host_blob.get();
    const size_t nbytes = p.host_bytes;
    contract_assert(nbytes <= pci_bounce_[slot].size() && nbytes <= dev_comp_[slot].size());
    cpu_pool_->run([&](unsigned tid, unsigned nth) {
      const size_t b0 = nbytes * tid / nth;
      const size_t b1 = nbytes * (tid + 1) / nth;
      if (b1 > b0) std::memcpy(dst + b0, src + b0, b1 - b0);
    });
    copy_cl_->copy(dev_comp_[slot].ptr(), dst, nbytes);
    copy_cl_->barrier_signal(events_->handle(ev_copied));
  } else {
    // Wait until the previous PCIe copy from pci_bounce_[slot] finishes, bounce packed3 (or raw BF16)
    // from plain O_DIRECT disk_ring_ into pinned pci_bounce_[slot], and release the ring slot immediately.
    if (slot_owner_[slot] >= 0) events_->host_wait(uint32_t(2 * slot_owner_[slot]), UINT64_MAX);
    const uint16_t* disk_ptr = nullptr;
    const int rslot = acquire_disk_slot(int(idx), disk_ptr);
    auto* dst = pci_bounce_[slot].as<uint8_t>();
    const auto* src = reinterpret_cast<const uint8_t*>(disk_ptr);
    const size_t nbytes = p.disk_packed ? p.host_bytes : set_.bytes(*p.tensor);
    contract_assert(nbytes <= pci_bounce_[slot].size());
    cpu_pool_->run([&](unsigned tid, unsigned nth) {
      const size_t b0 = nbytes * tid / nth;
      const size_t b1 = nbytes * (tid + 1) / nth;
      if (b1 > b0) std::memcpy(dst + b0, src + b0, b1 - b0);
    });
    release_disk_slot(rslot);
    if (p.disk_packed) {
      contract_assert(nbytes <= dev_comp_[slot].size());
      copy_cl_->copy(dev_comp_[slot].ptr(), dst, nbytes);
      copy_cl_->barrier_signal(events_->handle(ev_copied));
    } else {
      // Uncompressed fallback exceeds dev_comp_ slot; linear() copies directly from pci_bounce_[slot] to dev_raw_.
      copy_cl_->barrier_signal(events_->handle(ev_copied));
    }
  }
  slot_owner_[slot] = int(idx);
}

void Bf16Stream::enqueue_next_host_pci() {
  if (host_pci_cursor_ >= host_pci_parts_.size()) return;
  const size_t idx = host_pci_parts_[host_pci_cursor_++];
  const unsigned slot = pci_slot_;
  pci_slot_ ^= 1;
  part_pci_slot_[idx] = int(slot);

  if (slot_owner_[slot] >= 0)
    copy_cl_->wait_event(events_->handle(uint32_t(2 * slot_owner_[slot] + 1)));

  const auto& p = parts_[idx];
  contract_assert(p.host_bytes <= dev_comp_[slot].size());
  copy_cl_->copy(dev_comp_[slot].ptr(), p.cache->ptr(), p.host_bytes);
  copy_cl_->barrier_signal(events_->handle(uint32_t(2 * idx)));
  slot_owner_[slot] = int(idx);
}

void Bf16Stream::begin(Context& cx, PrefillScratch& s, const l0::Mem& embed, uint32_t rows) {
  cursor_ = 0;
  pass_rows_ = rows;
  if (profile_) {
    prof_t0_ = now_ms();
    prof_wait_ms_ = prof_cpu_host_ms_ = prof_disk_wait_ms_ = prof_cpu_disk_ms_ = 0;
    prof_host_raw_ = prof_disk_raw_ = 0;
  }

  if (!overlap_) {
    if (reading_.valid()) reading_.get();
    next_ = slot_ = 0;
    prefetch_serial();
  } else {
    // Clean up any cancelled prior pass.
    if (copy_cl_) copy_cl_->host_synchronize();
    stop_disk_pass();
    start_disk_pass();

    use_cpu_ = (rows <= kCpuDecodeMaxRows) && cpu_has_avx512_bf16();
    if (!use_cpu_ || !host_pci_parts_.empty()) {
      pci_slot_ = 0;
      slot_owner_[0] = slot_owner_[1] = -1;
      std::fill(part_pci_slot_.begin(), part_pci_slot_.end(), -1);
      if (!use_cpu_) {
        for (uint32_t e = 0; e < events_->size(); ++e) events_->host_reset(e);
        pci_next_ = 0;
        enqueue_next_pci();
        enqueue_next_pci();
      } else {
        for (size_t idx : host_pci_parts_) {
          events_->host_reset(uint32_t(2 * idx));
          events_->host_reset(uint32_t(2 * idx + 1));
        }
        host_pci_cursor_ = 0;
        enqueue_next_host_pci();
        enqueue_next_host_pci();
      }
    }
  }

  const auto& emb = set_.tensors().at("model.language_model.embed_tokens.weight");
  const size_t stride = size_t(s.desc().hidden) * 2;
  for (uint32_t i = 0; i < rows; ++i) {
    const auto id = s.ids.as<uint32_t>()[i];
    if (id >= model::Qwen35::kVocab) throw std::out_of_range("token outside the embedding table");
    std::memcpy(embed.as<uint8_t>() + i * stride, set_.data(emb) + id * stride, stride);
  }
  cx.copy(s.resid.ptr(), embed.ptr(), rows * stride);
}

const uint16_t* Bf16Stream::weight_serial(Context& cx, const Part& part) {
  const size_t bytes = set_.bytes(*part.tensor);
  if (part.cache) {
    if (part.tier == Tier::Gpu) return part.cache->as<uint16_t>();
    cx.copy(dev_raw_->ptr(), part.cache->ptr(), bytes);
  } else {
    cx.wait();
    reading_.get();
    const void* src = staging_[slot_].ptr();
    slot_ ^= 1;
    prefetch_serial();
    cx.copy(dev_raw_->ptr(), src, bytes);
  }
  return dev_raw_->as<uint16_t>();
}

void Bf16Stream::linear(Context& cx, KernelCache& kc, uint32_t layer, const model::FusedLinear& w,
                        const uint16_t* x, uint32_t rows, float* out) {
  const uint32_t k = w.shape.K, pitch = w.shape.N;
  const size_t nparts = w.parts.size();

  if (!overlap_) {
    uint32_t offset = 0;
    for (size_t i = 0; i < nparts; ++i) {
      const auto& p = parts_.at(cursor_++);
      contract_assert(p.layer == layer && p.id == w.id);
      const auto* b = weight_serial(cx, p);
      const uint32_t n = uint32_t(p.tensor->shape[0]);
      gemm_bf16_rows(cx, kc, rows, k, n, x, b, out + offset, pitch);
      offset += n;
    }
    return;
  }

  if (use_cpu_) {
    // Hybrid decode/verify path (rows <= 16):
    // GPU handles VRAM-resident (Gpu) and async-PCIe-streamed (HostPci) parts via fused pf_gemv_bf16_3bit
    // concurrently while CPU AVX-512 handles Host + Disk parts!
    bool any_cpu = false;
    bool all_cpu = true;
    for (size_t i = 0; i < nparts; ++i) {
      const auto& p = parts_.at(cursor_ + i);
      contract_assert(p.layer == layer && p.id == w.id);
      if (p.tier == Tier::Gpu || p.tier == Tier::HostPci) all_cpu = false;
      else any_cpu = true;
    }

    auto launch_gpu_packed3 = [&](void* comp_ptr, uint32_t n, uint32_t col_off, bool is_pdep) {
      if (rows == 1) {
        cx.launch(kc("pf_unpack_bf16_3bit", is_pdep ? "pf_gemv_bf16_pdep_m1" : "pf_gemv_bf16_3bit_m1"),
                  (n + 7u) / 8u, 1, 1,
                  {PtrArg(comp_ptr), PtrArg(x), PtrArg(out + col_off), arg_val(n), arg_val(k)});
      } else if (rows <= 8) {
        cx.launch(kc("pf_unpack_bf16_3bit", is_pdep ? "pf_gemv_bf16_pdep_m8" : "pf_gemv_bf16_3bit_m8"),
                  (n + 7u) / 8u, 1, 1,
                  {PtrArg(comp_ptr), PtrArg(x), PtrArg(out + col_off), arg_val(rows), arg_val(n), arg_val(k),
                   arg_val(pitch)});
      } else {
        cx.launch(kc("pf_unpack_bf16_3bit", is_pdep ? "pf_unpack_bf16_pdep" : "pf_unpack_bf16_3bit"),
                  (n + 3u) / 4u, 1, 1,
                  {PtrArg(comp_ptr), PtrArg(dev_raw_->ptr()), arg_val(n), arg_val(k)});
        gemm_bf16_rows(cx, kc, rows, k, n, x, dev_raw_->as<uint16_t>(), out + col_off, pitch);
      }
    };

    auto launch_gpu_part = [&](size_t idx, uint32_t n, uint32_t col_off) {
      const auto& p = parts_.at(idx);
      if (p.tier == Tier::Gpu) {
        launch_gpu_packed3(p.cache->ptr(), n, col_off, p.is_pdep);
      } else {
        const int slot = part_pci_slot_[idx];
        contract_assert(slot == 0 || slot == 1);
        cx.wait_event(events_->handle(uint32_t(2 * idx)));
        launch_gpu_packed3(dev_comp_[size_t(slot)].ptr(), n, col_off, p.is_pdep);
        cx.signal(events_->handle(uint32_t(2 * idx + 1)));
        enqueue_next_host_pci();
      }
    };

    if (!any_cpu) {
      uint32_t offset = 0;
      for (size_t i = 0; i < nparts; ++i) {
        const size_t idx = cursor_++;
        const uint32_t n = uint32_t(parts_.at(idx).tensor->shape[0]);
        launch_gpu_part(idx, n, offset);
        offset += n;
      }
      return;
    }

    // Copy tiny activation x [rows][k] from GPU to host and wait once.
    const double tw0 = profile_ ? now_ms() : 0;
    cx.copy(host_x_->ptr(), x, size_t(rows) * k * 2);
    cx.wait();
    if (profile_) prof_wait_ms_ += now_ms() - tw0;

    // First, launch any GPU-resident or HostPci parts asynchronously so GPU + PCIe overlap with CPU!
    uint32_t offset = 0;
    for (size_t i = 0; i < nparts; ++i) {
      const size_t idx = cursor_ + i;
      const auto& p = parts_.at(idx);
      const uint32_t n = uint32_t(p.tensor->shape[0]);
      if (p.tier == Tier::Gpu || p.tier == Tier::HostPci) launch_gpu_part(idx, n, offset);
      offset += n;
    }

    // Next, compute all Host parts in one fused thread-pool pass (1 X permutation, 1 barrier),
    // then any Disk parts so NVMe read-ahead overlaps with Host compute!
    const auto* hx = host_x_->as<uint16_t>();
    auto* hout = host_out_->as<float>();
    Packed3Slice host_slices[8];
    size_t nhost = 0;
    size_t host_raw_sum = 0;
    offset = 0;
    for (size_t i = 0; i < nparts; ++i) {
      const auto& p = parts_.at(cursor_ + i);
      const uint32_t n = uint32_t(p.tensor->shape[0]);
      if (p.tier == Tier::Host) {
        host_slices[nhost++] = {p.host_blob.get(), offset};
        host_raw_sum += set_.bytes(*p.tensor);
      }
      offset += n;
    }
    if (nhost > 0) {
      const double tc0 = profile_ ? now_ms() : 0;
      gemm_pdep_batch_cpu(*cpu_pool_, host_slices, nhost, hx, rows, hout, pitch);
      if (profile_) {
        prof_cpu_host_ms_ += now_ms() - tc0;
        prof_host_raw_ += host_raw_sum;
      }
    }
    offset = 0;
    for (size_t i = 0; i < nparts; ++i) {
      const size_t idx = cursor_ + i;
      const auto& p = parts_.at(idx);
      const uint32_t n = uint32_t(p.tensor->shape[0]);
      if (p.tier == Tier::Disk) {
        const double td0 = profile_ ? now_ms() : 0;
        const uint16_t* dptr = nullptr;
        const int rslot = acquire_disk_slot(int(idx), dptr);
        const double td1 = profile_ ? now_ms() : 0;
        if (p.disk_packed)
          gemm_pdep_cpu(*cpu_pool_, reinterpret_cast<const uint8_t*>(dptr), hx, rows, hout + offset, pitch);
        else
          gemm_raw_bf16_cpu(*cpu_pool_, dptr, n, k, hx, rows, hout + offset, pitch);
        release_disk_slot(rslot);
        if (profile_) {
          prof_disk_wait_ms_ += td1 - td0;
          prof_cpu_disk_ms_ += now_ms() - td1;
          prof_disk_raw_ += set_.bytes(*p.tensor);
        }
      }
      offset += n;
    }

    // Copy CPU results back to GPU `out` (single contiguous copy if all parts ran on CPU).
    if (all_cpu) {
      cx.copy(out, hout, size_t(rows) * pitch * 4);
    } else {
      offset = 0;
      for (size_t i = 0; i < nparts; ++i) {
        const auto& p = parts_.at(cursor_ + i);
        const uint32_t n = uint32_t(p.tensor->shape[0]);
        if (p.tier != Tier::Gpu && p.tier != Tier::HostPci) {
          if (rows == 1 || pitch == n)
            cx.copy(out + offset, hout + offset, size_t(rows) * n * 4);
          else
            cx.copy_2d(out + offset, size_t(pitch) * 4, hout + offset, size_t(pitch) * 4, size_t(n) * 4, rows);
        }
        offset += n;
      }
    }
    cursor_ += nparts;
    return;
  }

  // Prefill GPU pipeline (rows > 16): dedicated copy engine double-buffered with GPU unpack + DPAS GEMM!
  uint32_t offset = 0;
  for (size_t i = 0; i < nparts; ++i) {
    const size_t idx = cursor_++;
    const auto& p = parts_.at(idx);
    contract_assert(p.layer == layer && p.id == w.id);
    const uint32_t n = uint32_t(p.tensor->shape[0]);

    if (p.tier == Tier::Gpu) {
      cx.launch(kc("pf_unpack_bf16_3bit", p.is_pdep ? "pf_unpack_bf16_pdep" : "pf_unpack_bf16_3bit"),
                (n + 3u) / 4u, 1, 1,
                {PtrArg(p.cache->ptr()), PtrArg(dev_raw_->ptr()), arg_val(n), arg_val(k)});
      gemm_bf16_rows(cx, kc, rows, k, n, x, dev_raw_->as<uint16_t>(), out + offset, pitch);
    } else {
      const int slot = part_pci_slot_[idx];
      contract_assert(slot == 0 || slot == 1);
      const uint32_t ev_copied = uint32_t(2 * idx);
      const uint32_t ev_done = uint32_t(2 * idx + 1);

      cx.wait_event(events_->handle(ev_copied));
      if (p.tier == Tier::Host || p.tier == Tier::HostPci || p.disk_packed) {
        cx.launch(kc("pf_unpack_bf16_3bit", p.is_pdep ? "pf_unpack_bf16_pdep" : "pf_unpack_bf16_3bit"),
                  (n + 3u) / 4u, 1, 1,
                  {PtrArg(dev_comp_[size_t(slot)].ptr()), PtrArg(dev_raw_->ptr()), arg_val(n), arg_val(k)});
        // dev_comp_[slot] is already free once unpack completes — start next PCIe copy before GEMM!
        cx.signal(events_->handle(ev_done));
        gemm_bf16_rows(cx, kc, rows, k, n, x, dev_raw_->as<uint16_t>(), out + offset, pitch);
      } else {
        // Raw BF16 fallback sits in pci_bounce_[slot]; copy directly to full-size dev_raw_ and finish before reuse.
        cx.copy(dev_raw_->ptr(), pci_bounce_[size_t(slot)].ptr(), set_.bytes(*p.tensor));
        cx.wait();
        cx.signal(events_->handle(ev_done));
        gemm_bf16_rows(cx, kc, rows, k, n, x, dev_raw_->as<uint16_t>(), out + offset, pitch);
      }
      enqueue_next_pci();
    }
    offset += n;
  }
}

void Bf16Stream::finish(Context& cx) {
  if (!overlap_) {
    contract_assert(cursor_ == parts_.size() && !reading_.valid());
    cx.wait();
    return;
  }
  contract_assert(cursor_ == parts_.size());
  if (!use_cpu_) {
    if (copy_cl_) copy_cl_->host_synchronize();
    cx.wait();
  } else if (profile_) {
    if (copy_cl_) copy_cl_->host_synchronize();
    cx.wait();
  }
  if (profile_) {
    const double total_ms = now_ms() - prof_t0_;
    std::print(stderr,
               "[bf16_prof] rows={} mode={} total={:.1f}ms | gpu_wait={:.1f}ms cpu_host={:.1f}ms ({:.1f} GB/s eff) "
               "disk_wait={:.1f}ms cpu_disk={:.1f}ms ({:.1f} GB/s) other={:.1f}ms\n",
               pass_rows_, use_cpu_ ? "cpu+gpu" : "gpu_pci", total_ms, prof_wait_ms_, prof_cpu_host_ms_,
               prof_cpu_host_ms_ > 0 ? (prof_host_raw_ / 1e6) / prof_cpu_host_ms_ : 0.0,
               prof_disk_wait_ms_, prof_cpu_disk_ms_,
               prof_cpu_disk_ms_ > 0 ? (prof_disk_raw_ / 1e6) / prof_cpu_disk_ms_ : 0.0,
               total_ms - prof_wait_ms_ - prof_cpu_host_ms_ - prof_disk_wait_ms_ - prof_cpu_disk_ms_);
  }
}

}  // namespace runtime::prefill
