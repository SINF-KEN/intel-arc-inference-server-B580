#pragma once
#include <atomic>
#include <cstdint>
#include <exception>
#include <functional>
#include <thread>

namespace runtime {

// One persistent host thread that runs a task beside the caller's: the tensor-parallel engines submit card 1's list
// here while the caller submits card 0's, so the two executes (~170 us each for a ~875-launch list, more when Shared
// pages migrate) overlap instead of running one after the other. The worker sleeps on an atomic wait between tasks.
class SideThread {
 public:
  SideThread() : t_([this] { loop(); }) {}
  ~SideThread() {
    stop_ = true;
    go_.fetch_add(1);
    go_.notify_one();
    t_.join();
  }
  SideThread(const SideThread&) = delete("runs its own threads; pass it by reference");
  SideThread& operator=(const SideThread&) = delete("runs its own threads; pass it by reference");

  // `f` runs on the side thread; join() waits for it and rethrows what it threw.
  void start(std::function<void()> f) {
    f_ = std::move(f);
    go_.fetch_add(1);
    go_.notify_one();
  }
  void join() {
    const uint32_t want = go_.load();
    for (uint32_t d = done_.load(); d != want; d = done_.load()) done_.wait(d);
    if (err_) {
      std::exception_ptr e = err_;
      err_ = nullptr;
      std::rethrow_exception(e);
    }
  }
  // f(card) for both cards, card 1's here and card 0's on the caller; returns when both have ended and throws what one
  // of them threw, card 0's first. For work that shares nothing it changes: each card's command lists are recorded so.
  template <class F>
  void both(F&& f) {
    start([&f] { f(1u); });
    try {
      f(0u);
    } catch (...) {
      try {
        join();
      } catch (...) {
      }
      throw;
    }
    join();
  }

 private:
  void loop() {
    uint32_t seen = 0;
    for (;;) {
      go_.wait(seen);
      seen = go_.load();
      if (stop_) return;
      try {
        f_();
      } catch (...) {
        err_ = std::current_exception();
      }
      done_.store(seen);
      done_.notify_one();
    }
  }

  std::function<void()> f_;
  std::exception_ptr err_;
  std::atomic<bool> stop_{false};
  std::atomic<uint32_t> go_{0}, done_{0};
  std::thread t_;   // last: started once the members above exist
};

}  // namespace runtime
