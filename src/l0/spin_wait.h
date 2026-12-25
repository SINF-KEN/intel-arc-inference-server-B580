#pragma once

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif

namespace l0 {

inline constexpr uint64_t kSpinSyncPauseNs = 200'000;      // 200 us pause spin
inline constexpr uint64_t kSpinSyncLimitNs = 20'000'000;   // 20 ms yield cap before blocking
inline constexpr uint32_t kSpinSyncBatch = 32;             // polls per clock read during spin phase

inline bool parse_spin_sync_env(const char* v) {
  if (!v || !*v || std::strcmp(v, "0") == 0) return false;
  if (std::strcmp(v, "1") == 0) return true;
  throw std::invalid_argument("B70_L0_SPIN_SYNC must be '0' or '1', got '" + std::string(v) + "'");
}

inline bool spin_sync_enabled() {
  static const bool on = parse_spin_sync_env(std::getenv("B70_L0_SPIN_SYNC"));
  return on;
}

inline void cpu_pause() noexcept {
#if defined(__x86_64__) || defined(_M_X64)
  _mm_pause();
#elif defined(__aarch64__)
  asm volatile("yield" ::: "memory");
#endif
}

// Polls query() until it stops returning `busy`, spinning with cpu_pause() for `spin_ns` (checking the clock
// every `Batch` polls to cut vDSO/clock overhead) and yielding between polls up to `yield_ns`, then calls
// block(remaining_ns) for the rest of `timeout_ns`. Returns whatever query() or block() returned.
template <class Clock = std::chrono::steady_clock, uint32_t Batch = 1, class R, class Query, class Block>
R spin_then_block(R busy, uint64_t timeout_ns, uint64_t spin_ns, uint64_t yield_ns, Query&& query,
                  Block&& block) {
  static_assert(Batch >= 1, "spin_then_block: Batch must be >= 1");
  if (timeout_ns == 0) return query();
  const auto t0 = Clock::now();
  const uint64_t spin_end = std::min(timeout_ns, spin_ns);
  const uint64_t yield_end = std::min(timeout_ns, yield_ns);
  bool yielding = spin_end == 0;
  for (;;) {
    if (!yielding && Batch > 1) {
      for (uint32_t i = 0; i < Batch; ++i) {
        const R r = query();
        if (r != busy) return r;
        cpu_pause();
      }
    } else {
      const R r = query();
      if (r != busy) return r;
    }
    const auto elapsed_dur = Clock::now() - t0;
    const uint64_t elapsed_ns =
        elapsed_dur.count() <= 0
            ? uint64_t{0}
            : static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed_dur).count());
    if (elapsed_ns >= yield_end) {
      if (timeout_ns == UINT64_MAX) return block(UINT64_MAX);
      if (elapsed_ns >= timeout_ns) return busy;
      return block(timeout_ns - elapsed_ns);
    }
    if (elapsed_ns >= spin_end) {
      yielding = true;
      std::this_thread::yield();
      continue;
    }
    if constexpr (Batch == 1) cpu_pause();
  }
}

template <class Clock = std::chrono::steady_clock, class R, class Query, class Block>
R spin_then_block_batched(R busy, uint64_t timeout_ns, uint64_t spin_ns, uint64_t yield_ns, Query&& query,
                          Block&& block) {
  return spin_then_block<Clock, kSpinSyncBatch>(busy, timeout_ns, spin_ns, yield_ns, std::forward<Query>(query),
                                                std::forward<Block>(block));
}

}  // namespace l0
