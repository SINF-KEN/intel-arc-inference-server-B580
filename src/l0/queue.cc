#include "l0/queue.h"
#include "l0/cmdlist.h"
#include "l0/error.h"
#include "l0/fence.h"
#include "l0/spin_wait.h"

namespace l0 {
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
  ZE_CHECK(zeCommandQueueExecuteCommandLists(q_, count, lists, fence ? fence->handle() : nullptr));
  ++submissions_;
}
void Queue::synchronize() {
  const ze_result_t r =
      spin_sync_enabled()
          ? spin_then_block_batched(
                ZE_RESULT_NOT_READY, UINT64_MAX, kSpinSyncPauseNs, kSpinSyncLimitNs,
                [this] { return zeCommandQueueSynchronize(q_, 0); },
                [this](uint64_t rem) { return zeCommandQueueSynchronize(q_, rem); })
          : zeCommandQueueSynchronize(q_, UINT64_MAX);
  ZE_CHECK(r);
}
}  // namespace l0
