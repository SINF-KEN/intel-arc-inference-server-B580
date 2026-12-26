// Host unit test (+ optional --bench <file> mode) for loader::NvmeUringReader:
// verifies single-file, multi-file, async submit/wait, and EOF-tail O_DIRECT reads match exact bytes.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "loader/nvme_uring.h"

int main(int argc, char** argv) {
  if (argc > 2 && !std::strcmp(argv[1], "--bench")) {
    const std::string path = argv[2];
    const uint32_t slab = 1671168u;
    const uint32_t n_slots = 16;
    loader::NvmeUringReader rd(path, 64, true);
    std::vector<void*> bufs(n_slots);
    std::vector<std::pair<void*, size_t>> reg(n_slots);
    for (uint32_t i = 0; i < n_slots; ++i) {
      if (::posix_memalign(&bufs[i], 4096, slab) != 0) return 2;
      std::memset(bufs[i], 0, slab);
      reg[i] = {bufs[i], slab};
    }
    rd.register_buffers(reg);
    const int fd = ::open(path.c_str(), O_RDONLY);
    const off_t fsz = ::lseek(fd, 0, SEEK_END);
    ::close(fd);
    const uint64_t n_slabs = uint64_t(fsz) / slab;
    std::printf("NvmeUringReader: uring=%d o_direct=%d fixed=%d file=%.1f MB slabs=%llu\n",
                rd.uring_active(), rd.o_direct_active(), rd.fixed_buffers_active(), double(fsz) / 1e6,
                static_cast<unsigned long long>(n_slabs));
    for (uint32_t qd : {1u, 4u, 8u, 16u}) {
      constexpr uint32_t kTotal = 240;
      const auto t0 = std::chrono::steady_clock::now();
      for (uint32_t w = 0; w < kTotal; w += qd) {
        const uint32_t batch = std::min(qd, kTotal - w);
        std::vector<loader::NvmeReadReq> reqs(batch);
        for (uint32_t i = 0; i < batch; ++i) {
          const uint64_t sid = ((uint64_t(w + i) * 131u) % std::max<uint64_t>(1, n_slabs));
          reqs[i] = {sid * slab, slab, i, bufs[i]};
        }
        rd.read_batch(reqs.data(), batch);
      }
      const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
      const double mb_s = (double(kTotal) * double(slab) / (1024.0 * 1024.0)) / s;
      std::printf("  QD=%2u batched zero-copy: %.1f MiB/s (%.2f ms / 1.67 MB expert)\n",
                  qd, mb_s, (s * 1e3) / kTotal);
    }
    for (void* p : bufs) std::free(p);
    return 0;
  }

  // Functional tests: single-file fixed buffers + multi-file async submit/wait + unaligned EOF tail.
  char tmpl0[] = "/tmp/nvme_uring_test0_XXXXXX";
  char tmpl1[] = "/tmp/nvme_uring_test1_XXXXXX";
  const int fd0 = ::mkstemp(tmpl0);
  const int fd1 = ::mkstemp(tmpl1);
  if (fd0 < 0 || fd1 < 0) return 1;

  constexpr uint32_t kPages = 16, kPage = 4096;
  std::vector<uint8_t> golden0(kPages * kPage);
  for (size_t i = 0; i < golden0.size(); ++i) golden0[i] = uint8_t((i * 131u + 17u) & 0xFFu);
  // Second file has non-page-multiple tail (12 KiB + 137 B) to exercise O_DIRECT EOF tail handling.
  std::vector<uint8_t> golden1(3 * kPage + 137);
  for (size_t i = 0; i < golden1.size(); ++i) golden1[i] = uint8_t((i * 73u + 91u) & 0xFFu);

  const bool w_ok = ::write(fd0, golden0.data(), golden0.size()) == ssize_t(golden0.size()) &&
                    ::write(fd1, golden1.data(), golden1.size()) == ssize_t(golden1.size());
  ::close(fd0);
  ::close(fd1);
  if (!w_ok) {
    ::unlink(tmpl0);
    ::unlink(tmpl1);
    return 1;
  }

  int rc = 0;
  try {
    // 1) Single-file batched read with registered buffers
    {
      loader::NvmeUringReader rd(tmpl0, 16, true);
      void* arena = nullptr;
      if (::posix_memalign(&arena, 4096, kPages * kPage) != 0) return 2;
      std::memset(arena, 0, kPages * kPage);
      std::vector<std::pair<void*, size_t>> reg;
      for (uint32_t i = 0; i < kPages; ++i)
        reg.push_back({static_cast<uint8_t*>(arena) + size_t(i) * kPage, kPage});
      rd.register_buffers(reg);

      std::vector<loader::NvmeReadReq> reqs(kPages);
      for (uint32_t i = 0; i < kPages; ++i) {
        const uint32_t p = kPages - 1 - i;
        reqs[i] = {uint64_t(p) * kPage, kPage, p, static_cast<uint8_t*>(arena) + size_t(p) * kPage};
      }
      rd.read_batch(reqs.data(), reqs.size());
      if (std::memcmp(arena, golden0.data(), golden0.size()) != 0) {
        std::fprintf(stderr, "FAIL: single-file read bytes differ from golden\n");
        rc = 1;
      }
      std::free(arena);
    }

    // 2) Multi-file async submit_async + wait_async including EOF tail read
    {
      loader::NvmeUringReader rd(std::vector<std::string>{tmpl0, tmpl1}, 8, true);
      void* b0 = nullptr;
      void* b1 = nullptr;
      if (::posix_memalign(&b0, 4096, 4 * kPage) != 0 || ::posix_memalign(&b1, 4096, 4 * kPage) != 0) return 2;
      std::memset(b0, 0, 4 * kPage);
      std::memset(b1, 0, 4 * kPage);

      std::vector<loader::NvmeReadReq> reqs;
      for (uint32_t i = 0; i < 4; ++i)
        reqs.push_back({uint64_t(i + 2) * kPage, kPage, 0, static_cast<uint8_t*>(b0) + size_t(i) * kPage, 0, 0});
      reqs.push_back({0, 4 * kPage, 0, b1, 1, uint32_t(golden1.size())});

      rd.submit_async(reqs.data(), reqs.size());
      rd.wait_async(reqs.data(), reqs.size());

      if (std::memcmp(b0, golden0.data() + 2 * kPage, 4 * kPage) != 0 ||
          std::memcmp(b1, golden1.data(), golden1.size()) != 0) {
        std::fprintf(stderr, "FAIL: multi-file async bytes differ from golden\n");
        rc = 1;
      } else {
        std::printf("nvme_uring_test: uring=%d o_direct=%d,%d bytes=%llu PASS\n",
                    rd.uring_active(), rd.o_direct_active(0), rd.o_direct_active(1),
                    static_cast<unsigned long long>(rd.total_bytes()));
      }
      std::free(b0);
      std::free(b1);
    }

    // 3) Incremental wait_some_async reaping + drain_inflight safety
    {
      loader::NvmeUringReader rd(std::vector<std::string>{tmpl0, tmpl1}, 8, true);
      void* b0 = nullptr;
      if (::posix_memalign(&b0, 4096, 4 * kPage) != 0) return 2;
      std::memset(b0, 0, 4 * kPage);
      std::vector<loader::NvmeReadReq> reqs;
      for (uint32_t i = 0; i < 4; ++i)
        reqs.push_back({uint64_t(i) * kPage, kPage, 0, static_cast<uint8_t*>(b0) + size_t(i) * kPage, 0, 0});
      rd.submit_async(reqs.data(), reqs.size());
      uint32_t seen_mask = 0;
      uint32_t out_idx[4];
      for (;;) {
        const uint32_t n = rd.wait_some_async(reqs.data(), reqs.size(), out_idx, 2);
        if (n == 0) break;
        for (uint32_t i = 0; i < n; ++i) seen_mask |= (1u << out_idx[i]);
      }
      if (!rd.uring_active() || rd.inflight() > 0) rd.wait_async(reqs.data(), reqs.size());
      if (seen_mask != 0xFu || std::memcmp(b0, golden0.data(), 4 * kPage) != 0) {
        std::fprintf(stderr, "FAIL: wait_some_async bytes/mask mismatch (mask=0x%X)\n", seen_mask);
        rc = 1;
      }
      // Also verify drain_inflight drains without throwing when requests are outstanding.
      rd.submit_async(reqs.data(), reqs.size());
      rd.drain_inflight(reqs.data(), reqs.size());
      if (rd.inflight() != 0) {
        std::fprintf(stderr, "FAIL: drain_inflight left %u inflight\n", rd.inflight());
        rc = 1;
      }
      std::free(b0);
    }
  } catch (const std::exception& e) {
    std::fprintf(stderr, "FAIL: %s\n", e.what());
    rc = 1;
  }
  ::unlink(tmpl0);
  ::unlink(tmpl1);
  return rc;
}
