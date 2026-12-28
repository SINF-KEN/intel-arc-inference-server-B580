#include "l0/queue.h"
#include "common/beside_wait.h"
#include "common/round_parts.h"
#include "l0/cmdlist.h"
#include "l0/error.h"
#include "l0/fence.h"
#include "l0/spin_wait.h"

namespace l0 {
ListsInFlight& lists_in_flight() {
  static ListsInFlight* const lists = new ListsInFlight;   // outlives every list a static object holds
  return *lists;
}

Queue::Queue(Context& ctx, uint32_t ordinal) : ctx_(&ctx) {
  ze_command_queue_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  d.ordinal = ordinal;
  d.index = 0;
  d.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  d.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ZE_CHECK(zeCommandQueueCreate(ctx.handle(), ctx.device(), &d, &q_));
}
Queue::~Queue() {
  if (q_) zeCommandQueueDestroy(q_);
}
void Queue::execute(CmdList& list, Fence* fence) {
  ze_command_list_handle_t h = list.handle();
  execute(1, &h, fence);
}
void Queue::execute(uint32_t count, ze_command_list_handle_t* lists, Fence* fence) {
  const std::span<const void* const> of(reinterpret_cast<const void* const*>(lists), count);
  lists_in_flight().check(of);
  if (common::round_parts) common::round_parts->submitting();
  ZE_CHECK(zeCommandQueueExecuteCommandLists(q_, count, lists, fence ? fence->handle() : nullptr));
  const uint64_t n = lists_in_flight().submitted(made_, of);
  if (fence) fence->submitted(made_, n);
  if (common::round_parts) common::round_parts->waiting();   // the card runs from here
}
void Queue::synchronize() {
  if (common::round_parts) common::round_parts->waiting();
  common::beside_wait();
  const uint64_t n = made_->made;
  ZE_CHECK(wait_in_pieces(UINT64_MAX, [&](uint64_t t) { return zeCommandQueueSynchronize(q_, t); }));
  made_->waited(n);
  if (common::round_parts) common::round_parts->waited();
}
}  // namespace l0
