#pragma once
#include "l0/error.h"
#include "l0/queue.h"

namespace l0 {
// Host-side completion signal for one queue submission. wait() blocks, then
// resets, so the same fence serves every replay.
class Fence {
 public:
  explicit Fence(Queue& q);
  ~Fence();
  Fence(const Fence&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  Fence& operator=(const Fence&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  ze_fence_handle_t handle() const { return f_; }
  void wait();
  // wait at most `timeout_ns`. True (and the fence reset, as wait() does) when
  // the submission completed; false when it had not - the fence is left as it is, so the
  // caller can drain the queue and wait again. A pipeline-parallel step never waits
  // without a bound.
  bool wait_for(uint64_t timeout_ns);
  // Queue::execute's: the submission the next wait is for.
  void submitted(const std::shared_ptr<Submissions>& queue, uint64_t n) {
    queue_ = queue;
    n_ = n;
  }

 private:
  void ended() {
    if (queue_) queue_->waited(n_);
  }
  ze_fence_handle_t f_ = nullptr;
  Overdue overdue_;
  std::shared_ptr<Submissions> queue_;   // the submission it stands for (submitted())
  uint64_t n_ = 0;
};
}  // namespace l0
