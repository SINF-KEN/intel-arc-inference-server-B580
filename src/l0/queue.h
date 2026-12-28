#pragma once
#include <memory>

#include "l0/context.h"
#include "l0/in_flight.h"

namespace l0 {
class CmdList;
class Fence;

// One asynchronous compute queue on the device's compute ordinal.
class Queue {
 public:
  explicit Queue(Context& ctx, uint32_t ordinal = 0);
  ~Queue();
  Queue(const Queue&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  Queue& operator=(const Queue&) = delete("owns a Level Zero handle it destroys; pass it by reference");

  ze_command_queue_handle_t handle() const { return q_; }
  Context& context() const { return *ctx_; }
  // Submits a closed regular command list. fence may be null.
  void execute(CmdList& list, Fence* fence = nullptr);
  // Submits closed regular lists in order with one queue execution. A list whose last submission nobody has waited for
  // (its fence, a later one's, synchronize()) is refused: std::logic_error, nothing submitted.
  void execute(uint32_t count, ze_command_list_handle_t* lists, Fence* fence = nullptr);
  uint64_t submissions() const { return made_->made; }
  void synchronize();

 private:
  Context* ctx_;
  ze_command_queue_handle_t q_ = nullptr;
  std::shared_ptr<Submissions> made_ = std::make_shared<Submissions>();
};
}  // namespace l0
