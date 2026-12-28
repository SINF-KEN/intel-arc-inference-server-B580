#include "l0/cmdlist.h"
#include <stdexcept>
#include <vector>
#include "common/copy_chunks.h"
#include "l0/error.h"
#include "l0/event.h"
#include "l0/in_flight.h"
#include "l0/kernel.h"
#include "l0/spin_wait.h"

namespace l0 {
CmdList CmdList::immediate(Context& ctx, uint32_t ordinal) {
  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = ordinal;
  qd.mode = ZE_COMMAND_QUEUE_MODE_SYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_list_handle_t l = nullptr;
  ZE_CHECK(zeCommandListCreateImmediate(ctx.handle(), ctx.device(), &qd, &l));
  return CmdList(l, true);
}

CmdList CmdList::immediate_async(Context& ctx, uint32_t ordinal) {
  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = ordinal;
  qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
#ifdef ZE_COMMAND_QUEUE_FLAG_COPY_OFFLOAD_HINT
  if (ordinal == 0) qd.flags |= ZE_COMMAND_QUEUE_FLAG_COPY_OFFLOAD_HINT;
#endif
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_list_handle_t l = nullptr;
  ze_result_t r = zeCommandListCreateImmediate(ctx.handle(), ctx.device(), &qd, &l);
  if (r != ZE_RESULT_SUCCESS && (qd.flags != ZE_COMMAND_QUEUE_FLAG_IN_ORDER)) {
    qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
    r = zeCommandListCreateImmediate(ctx.handle(), ctx.device(), &qd, &l);
  }
  ZE_CHECK(r);
  return CmdList(l, true);
}

CmdList CmdList::immediate_copy(Context& ctx) {
  const auto engines = ctx.copy_engines();
  return immediate_async(ctx, engines.empty() ? 0 : engines.front().ordinal);
}

CmdList CmdList::regular(Context& ctx, uint32_t ordinal) {
  ze_command_list_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  d.commandQueueGroupOrdinal = ordinal;
  d.flags = ZE_COMMAND_LIST_FLAG_IN_ORDER;
  ze_command_list_handle_t l = nullptr;
  ZE_CHECK(zeCommandListCreate(ctx.handle(), ctx.device(), &d, &l));
  return CmdList(l, false);
}

CmdList CmdList::regular_grouped(Context& ctx, uint32_t ordinal) {
  ze_command_list_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_COMMAND_LIST_DESC;
  d.commandQueueGroupOrdinal = ordinal;
  ze_command_list_handle_t l = nullptr;
  ZE_CHECK(zeCommandListCreate(ctx.handle(), ctx.device(), &d, &l));
  return CmdList(l, false, true);
}

CmdList::~CmdList() {
  if (!l_) return;
  if (!immediate_) lists_in_flight().destroyed(l_);
  zeCommandListDestroy(l_);
}
CmdList::CmdList(CmdList&& o) noexcept
    : l_(o.l_), immediate_(o.immediate_), grouped_(o.grouped_), in_group_(o.in_group_), pending_(o.pending_) {
  o.l_ = nullptr;
}

// Fix round A: a copy larger than common::kMaxCopyChunk goes to the driver as in-order
// pieces of at most 256 MiB (common/copy_chunks.h has why: NEO maps a >= 512 MB plain host
// source directly, and the userptr re-pin can time out under host memory pressure). Every
// upload - lm_head, the embed from the mmap, the int4 staging - comes through here.
void CmdList::copy(void* dst, const void* src, size_t bytes, ze_event_handle_t signal) {
  order();
  if (bytes <= common::kMaxCopyChunk) {
    ZE_CHECK(zeCommandListAppendMemoryCopy(l_, dst, src, bytes, signal, 0, nullptr));
    return;
  }
  if (signal != nullptr) {
    throw std::invalid_argument("CmdList::copy: signal event is only supported for single-chunk copies (<= 256 MiB)");
  }
  common::for_each_copy_chunk(bytes, common::kMaxCopyChunk, [&](size_t off, size_t n) {
    ZE_CHECK(zeCommandListAppendMemoryCopy(l_, static_cast<uint8_t*>(dst) + off,
                                           static_cast<const uint8_t*>(src) + off, n, nullptr, 0, nullptr));
  });
}
void CmdList::fill(void* dst, uint32_t pattern, size_t bytes, ze_event_handle_t signal) {
  order();
  ZE_CHECK(zeCommandListAppendMemoryFill(l_, dst, &pattern, sizeof pattern, bytes, signal, 0, nullptr));
}
void CmdList::launch(Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, Event* signal) {
  launch_ev(k, gx, gy, gz, signal ? signal->handle() : nullptr);
}
void CmdList::launch_ev(Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, ze_event_handle_t signal) {
  order();
  ze_group_count_t gc{gx, gy, gz};
  ZE_CHECK(zeCommandListAppendLaunchKernel(l_, k.handle(), &gc, signal, 0, nullptr));
}
void CmdList::barrier_signal(ze_event_handle_t e) {
  ZE_CHECK(zeCommandListAppendBarrier(l_, e, 0, nullptr));
  pending_ = false;   // it waits for every earlier command
}
void CmdList::wait_event(ze_event_handle_t e) {
  order();
  ZE_CHECK(zeCommandListAppendWaitOnEvents(l_, 1, &e));
}
void CmdList::reset_event(ze_event_handle_t e) {
  order();
  ZE_CHECK(zeCommandListAppendEventReset(l_, e));
}
void CmdList::barrier() {
  ZE_CHECK(zeCommandListAppendBarrier(l_, nullptr, 0, nullptr));
  pending_ = false;
}
void CmdList::close() {
  if (grouped_ && pending_) barrier();
  ZE_CHECK(zeCommandListClose(l_));
}
void CmdList::host_synchronize() {
  const ze_result_t r = wait_in_pieces(UINT64_MAX, [&](uint64_t t) { return zeCommandListHostSynchronize(l_, t); });
  check(r, "zeCommandListHostSynchronize");
}
bool CmdList::host_synchronize(uint64_t timeout_ns) {
  const ze_result_t r = wait_in_pieces(timeout_ns, [&](uint64_t t) { return zeCommandListHostSynchronize(l_, t); });
  overdue_.waited("zeCommandListHostSynchronize", timeout_ns, r);
  if (r == ZE_RESULT_NOT_READY) return false;
  check(r, "zeCommandListHostSynchronize");
  return true;
}
}  // namespace l0
