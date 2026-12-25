// Host-only tests for l0::spin_then_block and B70_L0_SPIN_SYNC parsing.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.h"
#include "l0/spin_wait.h"

namespace {

struct FakeClock {
  using rep = int64_t;
  using period = std::nano;
  using duration = std::chrono::nanoseconds;
  using time_point = std::chrono::time_point<FakeClock>;
  static constexpr bool is_steady = true;
  static inline int64_t now_ns = 0;
  static inline int64_t calls = 0;
  static time_point now() noexcept {
    ++calls;
    return time_point(duration(now_ns));
  }
};

}  // namespace

int main() {
  // Environment parser is fail-closed.
  CHECK(!l0::parse_spin_sync_env(nullptr));
  CHECK(!l0::parse_spin_sync_env(""));
  CHECK(!l0::parse_spin_sync_env("0"));
  CHECK(l0::parse_spin_sync_env("1"));
  for (const char* bad : {"2", "true", "on", "yes", " 1"}) {
    bool threw = false;
    try {
      (void)l0::parse_spin_sync_env(bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }

  // Immediate completion returns without touching the blocking fallback.
  {
    int polls = 0, blocks = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, UINT64_MAX, 200'000, 20'000'000,
        [&] {
          ++polls;
          return 0;
        },
        [&](uint64_t) {
          ++blocks;
          return 0;
        });
    CHECK_EQ(r, 0);
    CHECK_EQ(polls, 1);
    CHECK_EQ(blocks, 0);
  }

  // Completes during the spin window: never falls back to blocking.
  {
    FakeClock::now_ns = 0;
    int polls = 0, blocks = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, UINT64_MAX, 200'000, 20'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 50'000;
          return polls >= 4 ? 0 : 1;
        },
        [&](uint64_t) {
          ++blocks;
          return 99;
        });
    CHECK_EQ(r, 0);
    CHECK_EQ(polls, 4);
    CHECK_EQ(blocks, 0);
  }

  // Exceeding yield_ns falls back to block(UINT64_MAX) on unbounded waits.
  {
    FakeClock::now_ns = 0;
    int polls = 0, blocks = 0;
    uint64_t block_arg = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, UINT64_MAX, 200'000, 1'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 400'000;
          return 1;
        },
        [&](uint64_t rem) {
          ++blocks;
          block_arg = rem;
          return 7;
        });
    CHECK_EQ(r, 7);
    CHECK_EQ(blocks, 1);
    CHECK_EQ(block_arg, UINT64_MAX);
  }

  // Bounded timeout passes exact remaining nanoseconds to block() after yield_ns, including time spent
  // inside the initial query().
  {
    FakeClock::now_ns = 0;
    int polls = 0, blocks = 0;
    uint64_t block_arg = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, /*timeout_ns=*/5'000'000, 200'000, 1'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 600'000;
          return 1;
        },
        [&](uint64_t rem) {
          ++blocks;
          block_arg = rem;
          return 0;
        });
    CHECK_EQ(r, 0);
    CHECK_EQ(polls, 2);
    CHECK_EQ(blocks, 1);
    CHECK_EQ(block_arg, uint64_t{3'800'000});
  }

  // A slow initial query that exceeds yield_ns accounts for its own duration in block()'s remaining timeout.
  {
    FakeClock::now_ns = 0;
    int polls = 0, blocks = 0;
    uint64_t block_arg = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, /*timeout_ns=*/5'000'000, 200'000, 1'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 1'400'000;
          return 1;
        },
        [&](uint64_t rem) {
          ++blocks;
          block_arg = rem;
          return 0;
        });
    CHECK_EQ(r, 0);
    CHECK_EQ(polls, 1);
    CHECK_EQ(blocks, 1);
    CHECK_EQ(block_arg, uint64_t{3'600'000});
  }

  // A slow initial query that already exhausts timeout_ns returns busy immediately without blocking.
  {
    FakeClock::now_ns = 0;
    int polls = 0, blocks = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, /*timeout_ns=*/500'000, 200'000, 1'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 600'000;
          return 1;
        },
        [&](uint64_t) {
          ++blocks;
          return 0;
        });
    CHECK_EQ(r, 1);
    CHECK_EQ(polls, 1);
    CHECK_EQ(blocks, 0);
  }

  // Bounded timeout <= yield_ns never blocks after expiring.
  {
    FakeClock::now_ns = 0;
    int polls = 0, blocks = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, /*timeout_ns=*/500'000, 200'000, 20'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 300'000;
          return 1;
        },
        [&](uint64_t) {
          ++blocks;
          return 0;
        });
    CHECK_EQ(r, 1);
    CHECK_EQ(polls, 2);
    CHECK_EQ(blocks, 0);
  }

  // Non-blocking timeout (0) polls once and returns immediately.
  {
    int polls = 0, blocks = 0;
    const int r = l0::spin_then_block<FakeClock>(
        /*busy=*/1, /*timeout_ns=*/0, 200'000, 20'000'000,
        [&] {
          ++polls;
          return 1;
        },
        [&](uint64_t) {
          ++blocks;
          return 0;
        });
    CHECK_EQ(r, 1);
    CHECK_EQ(polls, 1);
    CHECK_EQ(blocks, 0);
  }

  // Batched spin phase checks the clock once per kSpinSyncBatch polls and still returns immediately when ready.
  {
    FakeClock::now_ns = 0;
    FakeClock::calls = 0;
    int polls = 0, blocks = 0;
    const int r = l0::spin_then_block_batched<FakeClock>(
        /*busy=*/1, UINT64_MAX, 200'000, 20'000'000,
        [&] {
          ++polls;
          FakeClock::now_ns += 1'000;
          return polls >= 70 ? 0 : 1;
        },
        [&](uint64_t) {
          ++blocks;
          return 99;
        });
    CHECK_EQ(r, 0);
    CHECK_EQ(polls, 70);
    CHECK_EQ(blocks, 0);
    // 1 initial now() + 2 batch-boundary now() calls (at poll 32 and poll 64); poll 70 returns before checking clock.
    CHECK_EQ(FakeClock::calls, int64_t{3});
  }

  std::printf("spin_wait_test OK\n");
  return 0;
}
