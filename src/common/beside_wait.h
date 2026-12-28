#pragma once
// Host work a thread puts off until it next waits for a card, so that it runs beside the card's work instead of before
// it: the l0 waits (Fence, Queue) call beside_wait() first. The scheduler wakes the requests' readers there.
#include <utility>

namespace common {

struct BesideWait {
  void (*run)(void*) noexcept = nullptr;
  void* arg = nullptr;
};
// The calling thread's put-off work (run null: none); taken when it runs.
inline constinit thread_local BesideWait beside;

inline void beside_wait() {
  if (beside.run) {
    const BesideWait b = std::exchange(beside, {});
    b.run(b.arg);
  }
}

}  // namespace common
