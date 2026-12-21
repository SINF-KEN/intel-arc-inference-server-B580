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

// Polls query() until it stops returning `busy`, spinning with cpu_pause() for `spin_ns` and
// yielding between polls up to `limit_ns`, then calls block(remaining_ns) for the rest of
// `timeout_ns`. Returns whatever query() or block() returned.
template <class Clock = std::chrono::steady_clock, class R, class Query, class Block>
R spin_then_block(R busy, uint64_t timeout_ns, uint64_t spin_ns, uint64_t yield_ns, Query&& query,
                  Block&& block) {
  if (timeout_ns == 0) return query();
  const auto t0 = Clock::now();
  const uint64_t spin_end = std::min(timeout_ns, spin_ns);
  const uint64_t yield_end = std::min(timeout_ns, yield_ns);
  for (;;) {
    const R r = query();
    if (r != busy) return r;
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
      std::this_thread::yield();
      continue;
    }
    cpu_pause();
  }
}

}  // namespace l0
