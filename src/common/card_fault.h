#pragma once
// A card the process cannot use any more: lost (the driver reset it), holding work that never ends, or full for good.
// Nothing the process does afterwards can bring it back, and freeing the card's lists or memory may wait without a
// bound, so the process ends with code 1 and no destructor runs. A server first answers its requests: while a
// FaultHandler lives, its function runs on a thread of its own, the engine's calls throw CardFault, and the process
// ends when the handler's owner is done, at the latest kFaultExit later. Without one the process ends at once.
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <functional>
#include <mutex>
#include <print>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>

namespace common {
struct CardFault : std::runtime_error {
  using std::runtime_error::runtime_error;
};

inline constexpr std::chrono::seconds kFaultExit{10};

namespace detail {
struct FaultState {
  std::mutex mu;
  std::atomic<bool> faulted{false};
  std::string text;   // written once, before `faulted`
  std::function<void()> handler;
  std::atomic<uint64_t> refused{0};
};
// never destroyed: the exit thread may outlive main's statics
inline FaultState& fault_state() {
  static FaultState* const s = new FaultState;
  return *s;
}
}  // namespace detail

inline bool card_faulted() { return detail::fault_state().faulted.load(std::memory_order_acquire); }
// The fault's text once card_faulted().
inline const std::string& card_fault_text() { return detail::fault_state().text; }
inline void throw_if_faulted() {
  if (card_faulted()) throw CardFault(card_fault_text());
}

[[noreturn]] inline void exit_faulted() {
  std::fflush(stderr);
  std::fflush(stdout);
  std::_Exit(1);
}
// For a thread that can neither return nor throw after a fault: the exit thread ends the process.
[[noreturn]] inline void park_until_exit() {
  for (;;) std::this_thread::sleep_for(kFaultExit);
}

// Records the first fault and starts the end of the process (above); a later one changes nothing.
inline void begin_card_fault(const std::string& text) {
  detail::FaultState& s = detail::fault_state();
  const std::lock_guard<std::mutex> lock(s.mu);
  if (s.faulted) return;
  std::print(stderr, "FATAL: {}\n", text);
  std::fflush(stderr);
  if (!s.handler) exit_faulted();
  s.text = text;
  s.faulted.store(true, std::memory_order_release);
  // a check that throws out of a destructor ends in terminate: that thread waits for the exit, the replies still go out
  std::set_terminate([] { park_until_exit(); });
  try {
    std::thread([] {
      std::this_thread::sleep_for(kFaultExit);
      exit_faulted();
    }).detach();
    std::thread(s.handler).detach();
  } catch (...) {
    exit_faulted();
  }
}
[[noreturn]] inline void card_fault(const std::string& text) {
  begin_card_fault(text);
  throw CardFault(card_fault_text());
}

// Out-of-device-memory errors so far (l0/error.h counts them): the server tells a full card by them.
inline void count_refused() { ++detail::fault_state().refused; }
inline uint64_t refused_count() { return detail::fault_state().refused; }

// While it lives a fault runs `on_fault` once instead of ending the process at once. Destroyed after a fault it ends
// the process: its owner has answered what it could.
class FaultHandler {
 public:
  explicit FaultHandler(std::function<void()> on_fault) {
    detail::FaultState& s = detail::fault_state();
    const std::lock_guard<std::mutex> lock(s.mu);
    s.handler = std::move(on_fault);
  }
  ~FaultHandler() {
    detail::FaultState& s = detail::fault_state();
    const std::lock_guard<std::mutex> lock(s.mu);
    if (s.faulted) exit_faulted();
    s.handler = nullptr;
  }
  FaultHandler(const FaultHandler&) = delete("one per scope: it takes the handler away when it ends");
  FaultHandler& operator=(const FaultHandler&) = delete("one per scope: it takes the handler away when it ends");
};
}  // namespace common
