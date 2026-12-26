#include "loader/nvme_uring.h"

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/uio.h>
#include <unistd.h>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <cstring>
#include <stdexcept>

#ifdef __linux__
#include <linux/io_uring.h>
#include <sys/syscall.h>
#endif

namespace loader {
namespace {

#ifdef __linux__
inline int sys_io_uring_setup(unsigned entries, struct io_uring_params* p) {
  return int(::syscall(__NR_io_uring_setup, entries, p));
}
inline int sys_io_uring_enter(int fd, unsigned to_submit, unsigned min_complete, unsigned flags) {
  return int(::syscall(__NR_io_uring_enter, fd, to_submit, min_complete, flags, nullptr, 0));
}
inline int sys_io_uring_register(int fd, unsigned opcode, const void* arg, unsigned nr_args) {
  return int(::syscall(__NR_io_uring_register, fd, opcode, arg, nr_args));
}
#endif

void pread_at_least(int fd, void* dst, uint32_t len, uint32_t min_bytes, uint64_t off) {
  const uint32_t need = min_bytes ? min_bytes : len;
  uint8_t* p = static_cast<uint8_t*>(dst);
  uint32_t done = 0;
  while (done < need) {
    const ssize_t r = ::pread(fd, p + done, len - done, off_t(off + done));
    if (r < 0 && errno == EINTR) continue;
    if (r < 0)
      throw std::runtime_error(std::string("NvmeUringReader: pread failed: ") + std::strerror(errno));
    if (r == 0) {
      if (done >= need) break;
      throw std::runtime_error("NvmeUringReader: pread hit EOF before required bytes");
    }
    done += uint32_t(r);
  }
}

}  // namespace

NvmeUringReader::NvmeUringReader(const std::string& path, uint32_t queue_depth, bool try_o_direct) {
  init_files({path}, queue_depth, try_o_direct);
}

NvmeUringReader::NvmeUringReader(const std::vector<std::string>& paths, uint32_t queue_depth, bool try_o_direct) {
  init_files(paths, queue_depth, try_o_direct);
}

void NvmeUringReader::init_files(const std::vector<std::string>& paths, uint32_t queue_depth, bool try_o_direct) {
  fds_.reserve(paths.size());
  fd_direct_.reserve(paths.size());
  try {
    for (const auto& path : paths) {
      int flags = O_RDONLY;
#ifdef O_DIRECT
      if (try_o_direct) flags |= O_DIRECT;
#endif
      int fd = ::open(path.c_str(), flags);
      uint8_t direct = 0;
#ifdef O_DIRECT
      if (fd >= 0 && try_o_direct) {
        direct = 1;
      } else if (fd < 0 && try_o_direct) {
        fd = ::open(path.c_str(), O_RDONLY);
      }
#endif
      if (fd < 0)
        throw std::runtime_error("NvmeUringReader: open(" + path + ") failed: " + std::strerror(errno));
      fds_.push_back(fd);
      fd_direct_.push_back(direct);
    }
  } catch (...) {
    for (int fd : fds_)
      if (fd >= 0) ::close(fd);
    fds_.clear();
    fd_direct_.clear();
    throw;
  }

  if (fds_.empty()) return;

#ifdef __linux__
  const uint32_t qd = std::max(4u, queue_depth);
  struct io_uring_params p {};
  const int rfd = sys_io_uring_setup(qd, &p);
  if (rfd < 0) return;

  ring_fd_ = rfd;
  sq_entries_ = p.sq_entries;
  cq_entries_ = p.cq_entries;

  size_t sring_sz = p.sq_off.array + size_t(p.sq_entries) * sizeof(uint32_t);
  size_t cring_sz = p.cq_off.cqes + size_t(p.cq_entries) * sizeof(struct io_uring_cqe);
  if (p.features & IORING_FEAT_SINGLE_MMAP) {
    sring_sz = std::max(sring_sz, cring_sz);
    cring_sz = sring_sz;
  }
  void* sq_ptr = ::mmap(nullptr, sring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQ_RING);
  if (sq_ptr == MAP_FAILED) {
    ::close(rfd);
    ring_fd_ = -1;
    return;
  }
  void* cq_ptr = sq_ptr;
  if (!(p.features & IORING_FEAT_SINGLE_MMAP)) {
    cq_ptr = ::mmap(nullptr, cring_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_CQ_RING);
    if (cq_ptr == MAP_FAILED) {
      ::munmap(sq_ptr, sring_sz);
      ::close(rfd);
      ring_fd_ = -1;
      return;
    }
  }
  const size_t sqes_sz = size_t(p.sq_entries) * sizeof(struct io_uring_sqe);
  void* sqes = ::mmap(nullptr, sqes_sz, PROT_READ | PROT_WRITE, MAP_SHARED | MAP_POPULATE, rfd, IORING_OFF_SQES);
  if (sqes == MAP_FAILED) {
    if (cq_ptr != sq_ptr) ::munmap(cq_ptr, cring_sz);
    ::munmap(sq_ptr, sring_sz);
    ::close(rfd);
    ring_fd_ = -1;
    return;
  }

  sq_ring_ = sq_ptr;
  sq_ring_sz_ = sring_sz;
  cq_ring_ = cq_ptr;
  cq_ring_sz_ = cring_sz;
  sqes_ = sqes;
  sqes_sz_ = sqes_sz;

  uint8_t* sb = static_cast<uint8_t*>(sq_ptr);
  uint8_t* cb = static_cast<uint8_t*>(cq_ptr);
  sq_head_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.head);
  sq_tail_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.tail);
  sq_mask_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.ring_mask);
  sq_array_ = reinterpret_cast<uint32_t*>(sb + p.sq_off.array);
  cq_head_ = reinterpret_cast<uint32_t*>(cb + p.cq_off.head);
  cq_tail_ = reinterpret_cast<uint32_t*>(cb + p.cq_off.tail);
  cq_mask_ = reinterpret_cast<uint32_t*>(cb + p.cq_off.ring_mask);
  cqes_ = cb + p.cq_off.cqes;
  uring_active_ = true;
#else
  (void)queue_depth;
  (void)try_o_direct;
#endif
}

NvmeUringReader::~NvmeUringReader() {
#ifdef __linux__
  if (ring_fd_ >= 0 && fixed_bufs_) sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
#endif
  if (sqes_) ::munmap(sqes_, sqes_sz_);
  if (cq_ring_ && cq_ring_ != sq_ring_) ::munmap(cq_ring_, cq_ring_sz_);
  if (sq_ring_) ::munmap(sq_ring_, sq_ring_sz_);
  if (ring_fd_ >= 0) ::close(ring_fd_);
  for (int fd : fds_)
    if (fd >= 0) ::close(fd);
}

bool NvmeUringReader::register_buffers(const std::vector<std::pair<void*, size_t>>& bufs) {
#ifdef __linux__
  if (!uring_active_ || bufs.empty()) return false;
  if (fixed_bufs_) {
    sys_io_uring_register(ring_fd_, IORING_UNREGISTER_BUFFERS, nullptr, 0);
    fixed_bufs_ = false;
  }
  std::vector<struct iovec> iovs(bufs.size());
  for (size_t i = 0; i < bufs.size(); ++i) {
    iovs[i].iov_base = bufs[i].first;
    iovs[i].iov_len = bufs[i].second;
  }
  if (sys_io_uring_register(ring_fd_, IORING_REGISTER_BUFFERS, iovs.data(), unsigned(iovs.size())) == 0) {
    fixed_bufs_ = true;
    return true;
  }
#else
  (void)bufs;
#endif
  return false;
}

void NvmeUringReader::finish_cqe(const NvmeReadReq& req, int32_t res) {
  const uint32_t need = req.min_bytes ? req.min_bytes : req.length;
  if (res < 0)
    throw std::runtime_error("NvmeUringReader: CQE error " + std::to_string(res) + " (" + std::strerror(-res) + ")");
  if (uint32_t(res) < need) {
    if (res == 0) throw std::runtime_error("NvmeUringReader: CQE hit EOF before required bytes");
    // Complete any short read cleanly via pread.
    pread_at_least(fds_[req.fd_index], static_cast<uint8_t*>(req.dst) + uint32_t(res), req.length - uint32_t(res),
                   need - uint32_t(res), req.offset + uint32_t(res));
  }
  ++total_reads_;
  total_bytes_ += req.length;
}

void NvmeUringReader::submit_async(const NvmeReadReq* reqs, size_t count) {
  inflight_ = 0;
  if (count == 0 || !uring_active_) return;
#ifdef __linux__
  auto* sqe_arr = static_cast<struct io_uring_sqe*>(sqes_);
  const uint32_t smask = *sq_mask_;
  const uint32_t wave = uint32_t(std::min<size_t>(sq_entries_, count));
  const uint32_t tail = std::atomic_ref<uint32_t>(*sq_tail_).load(std::memory_order_relaxed);
  for (uint32_t i = 0; i < wave; ++i) {
    const NvmeReadReq& r = reqs[i];
    const uint32_t idx = (tail + i) & smask;
    struct io_uring_sqe& sqe = sqe_arr[idx];
    std::memset(&sqe, 0, sizeof(sqe));
    sqe.opcode = fixed_bufs_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
    sqe.fd = fds_[r.fd_index];
    sqe.off = r.offset;
    sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(r.dst));
    sqe.len = r.length;
    sqe.buf_index = fixed_bufs_ ? uint16_t(r.buf_index) : 0u;
    sqe.user_data = uint64_t(i);
    sq_array_[idx] = idx;
  }
  const uint32_t target_head = tail + wave;
  std::atomic_ref<uint32_t>(*sq_tail_).store(target_head, std::memory_order_release);

  uint32_t left = wave;
  while (left > 0) {
    const int rc = sys_io_uring_enter(ring_fd_, left, 0, 0);
    const uint32_t cur_head = std::atomic_ref<uint32_t>(*sq_head_).load(std::memory_order_acquire);
    left = target_head - cur_head;
    if (rc < 0) {
      if (errno == EINTR) continue;
      inflight_ = wave - left;
      throw std::runtime_error(std::string("NvmeUringReader: async io_uring_enter failed: ") + std::strerror(errno));
    }
  }
  inflight_ = wave;
#endif
}

void NvmeUringReader::wait_async(const NvmeReadReq* reqs, size_t count) {
  if (count == 0) return;
  if (!uring_active_) {
    for (size_t i = 0; i < count; ++i) {
      pread_at_least(fds_[reqs[i].fd_index], reqs[i].dst, reqs[i].length, reqs[i].min_bytes, reqs[i].offset);
      ++total_reads_;
      total_bytes_ += reqs[i].length;
    }
    return;
  }
#ifdef __linux__
  auto* cqe_arr = static_cast<struct io_uring_cqe*>(cqes_);
  const uint32_t cmask = *cq_mask_;
  uint32_t remaining = inflight_;
  const uint32_t done_first = inflight_;
  inflight_ = 0;
  std::exception_ptr first_err;

  while (remaining > 0) {
    uint32_t head = std::atomic_ref<uint32_t>(*cq_head_).load(std::memory_order_relaxed);
    uint32_t ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
    if (head == ctail) {
      const int rc = sys_io_uring_enter(ring_fd_, 0, remaining, IORING_ENTER_GETEVENTS);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("NvmeUringReader: wait io_uring_enter failed: ") + std::strerror(errno));
      }
      ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
    }
    uint32_t reaped = 0;
    while (head != ctail) {
      const struct io_uring_cqe& cqe = cqe_arr[head & cmask];
      try {
        finish_cqe(reqs[size_t(cqe.user_data)], cqe.res);
      } catch (...) {
        if (!first_err) first_err = std::current_exception();
      }
      ++head;
      ++reaped;
    }
    std::atomic_ref<uint32_t>(*cq_head_).store(head, std::memory_order_release);
    remaining -= reaped;
  }
  if (first_err) std::rethrow_exception(first_err);
  if (done_first < count) read_batch(reqs + done_first, count - done_first);
#endif
}

uint32_t NvmeUringReader::wait_some_async(const NvmeReadReq* reqs, size_t count, uint32_t* out_indices,
                                          uint32_t max_out) {
  if (count == 0 || max_out == 0) return 0;
  if (!uring_active_) {
    if (inflight_ >= count) return 0;
    const uint32_t n = uint32_t(std::min<size_t>(max_out, count - inflight_));
    for (uint32_t i = 0; i < n; ++i) {
      const uint32_t idx = inflight_++;
      pread_at_least(fds_[reqs[idx].fd_index], reqs[idx].dst, reqs[idx].length, reqs[idx].min_bytes,
                     reqs[idx].offset);
      ++total_reads_;
      total_bytes_ += reqs[idx].length;
      out_indices[i] = idx;
    }
    return n;
  }
#ifdef __linux__
  if (inflight_ == 0) return 0;
  auto* cqe_arr = static_cast<struct io_uring_cqe*>(cqes_);
  const uint32_t cmask = *cq_mask_;
  uint32_t reaped = 0;
  std::exception_ptr first_err;

  while (reaped == 0 && inflight_ > 0) {
    uint32_t head = std::atomic_ref<uint32_t>(*cq_head_).load(std::memory_order_relaxed);
    uint32_t ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
    if (head == ctail) {
      const int rc = sys_io_uring_enter(ring_fd_, 0, 1, IORING_ENTER_GETEVENTS);
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("NvmeUringReader: wait_some io_uring_enter failed: ") +
                                 std::strerror(errno));
      }
      ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
    }
    while (head != ctail && reaped < max_out) {
      const struct io_uring_cqe& cqe = cqe_arr[head & cmask];
      const uint32_t idx = uint32_t(cqe.user_data);
      bool ok = false;
      try {
        finish_cqe(reqs[idx], cqe.res);
        ok = true;
      } catch (...) {
        if (!first_err) first_err = std::current_exception();
      }
      if (ok) out_indices[reaped++] = idx;
      ++head;
      --inflight_;
    }
    std::atomic_ref<uint32_t>(*cq_head_).store(head, std::memory_order_release);
    if (first_err) break;
  }
  if (first_err) std::rethrow_exception(first_err);
  return reaped;
#else
  (void)reqs;
  (void)out_indices;
  return 0;
#endif
}

void NvmeUringReader::drain_inflight(const NvmeReadReq* reqs, size_t count) noexcept {
  (void)reqs;
  (void)count;
  if (!uring_active_ || inflight_ == 0) return;
#ifdef __linux__
  uint32_t remaining = inflight_;
  inflight_ = 0;
  while (remaining > 0) {
    uint32_t head = std::atomic_ref<uint32_t>(*cq_head_).load(std::memory_order_relaxed);
    uint32_t ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
    if (head == ctail) {
      const int rc = sys_io_uring_enter(ring_fd_, 0, remaining, IORING_ENTER_GETEVENTS);
      if (rc < 0) {
        if (errno == EINTR) continue;
        break;
      }
      ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
    }
    uint32_t reaped = 0;
    while (head != ctail && reaped < remaining) {
      ++head;
      ++reaped;
    }
    std::atomic_ref<uint32_t>(*cq_head_).store(head, std::memory_order_release);
    remaining -= reaped;
  }
#endif
}

void NvmeUringReader::read_batch(const NvmeReadReq* reqs, size_t count) {
  if (count == 0) return;
  if (!uring_active_) {
    for (size_t i = 0; i < count; ++i) {
      pread_at_least(fds_[reqs[i].fd_index], reqs[i].dst, reqs[i].length, reqs[i].min_bytes, reqs[i].offset);
      ++total_reads_;
      total_bytes_ += reqs[i].length;
    }
    return;
  }
#ifdef __linux__
  auto* sqe_arr = static_cast<struct io_uring_sqe*>(sqes_);
  auto* cqe_arr = static_cast<struct io_uring_cqe*>(cqes_);
  const uint32_t smask = *sq_mask_;
  const uint32_t cmask = *cq_mask_;

  size_t pos = 0;
  while (pos < count) {
    const uint32_t wave = uint32_t(std::min<size_t>(sq_entries_, count - pos));
    const uint32_t tail = std::atomic_ref<uint32_t>(*sq_tail_).load(std::memory_order_relaxed);
    for (uint32_t i = 0; i < wave; ++i) {
      const NvmeReadReq& r = reqs[pos + i];
      const uint32_t idx = (tail + i) & smask;
      struct io_uring_sqe& sqe = sqe_arr[idx];
      std::memset(&sqe, 0, sizeof(sqe));
      sqe.opcode = fixed_bufs_ ? IORING_OP_READ_FIXED : IORING_OP_READ;
      sqe.fd = fds_[r.fd_index];
      sqe.off = r.offset;
      sqe.addr = uint64_t(reinterpret_cast<uintptr_t>(r.dst));
      sqe.len = r.length;
      sqe.buf_index = fixed_bufs_ ? uint16_t(r.buf_index) : 0u;
      sqe.user_data = uint64_t(pos + i);
      sq_array_[idx] = idx;
    }
    const uint32_t target_head = tail + wave;
    std::atomic_ref<uint32_t>(*sq_tail_).store(target_head, std::memory_order_release);

    uint32_t remaining = wave;
    uint32_t to_submit = wave;
    std::exception_ptr first_err;
    while (remaining > 0) {
      const int rc = sys_io_uring_enter(ring_fd_, to_submit, remaining, IORING_ENTER_GETEVENTS);
      const uint32_t cur_head = std::atomic_ref<uint32_t>(*sq_head_).load(std::memory_order_acquire);
      to_submit = target_head - cur_head;
      if (rc < 0) {
        if (errno == EINTR) continue;
        throw std::runtime_error(std::string("NvmeUringReader: io_uring_enter failed: ") + std::strerror(errno));
      }
      uint32_t head = std::atomic_ref<uint32_t>(*cq_head_).load(std::memory_order_relaxed);
      const uint32_t ctail = std::atomic_ref<uint32_t>(*cq_tail_).load(std::memory_order_acquire);
      uint32_t reaped = 0;
      while (head != ctail) {
        const struct io_uring_cqe& cqe = cqe_arr[head & cmask];
        try {
          finish_cqe(reqs[size_t(cqe.user_data)], cqe.res);
        } catch (...) {
          if (!first_err) first_err = std::current_exception();
        }
        ++head;
        ++reaped;
      }
      std::atomic_ref<uint32_t>(*cq_head_).store(head, std::memory_order_release);
      remaining -= reaped;
    }
    if (first_err) std::rethrow_exception(first_err);
    pos += wave;
  }
#endif
}

}  // namespace loader
