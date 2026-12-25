#include "l0/fence.h"
#include "l0/error.h"
#include "l0/spin_wait.h"

namespace l0 {
Fence::Fence(Queue& q) {
  ze_fence_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_FENCE_DESC;
  ZE_CHECK(zeFenceCreate(q.handle(), &d, &f_));
}
Fence::~Fence() {
  if (f_) zeFenceDestroy(f_);
}
bool Fence::wait_for(uint64_t timeout_ns) {
  const ze_result_t r =
      spin_sync_enabled() && timeout_ns > 0
          ? spin_then_block_batched(
                ZE_RESULT_NOT_READY, timeout_ns, kSpinSyncPauseNs, kSpinSyncLimitNs,
                [this] { return zeFenceQueryStatus(f_); },
                [this](uint64_t rem) { return zeFenceHostSynchronize(f_, rem); })
          : zeFenceHostSynchronize(f_, timeout_ns);
  if (r == ZE_RESULT_NOT_READY) return false;
  ZE_CHECK(r);
  ZE_CHECK(zeFenceReset(f_));
  return true;
}

void Fence::wait() {
  const ze_result_t r =
      spin_sync_enabled()
          ? spin_then_block_batched(
                ZE_RESULT_NOT_READY, UINT64_MAX, kSpinSyncPauseNs, kSpinSyncLimitNs,
                [this] { return zeFenceQueryStatus(f_); },
                [this](uint64_t rem) { return zeFenceHostSynchronize(f_, rem); })
          : zeFenceHostSynchronize(f_, UINT64_MAX);
  ZE_CHECK(r);
  ZE_CHECK(zeFenceReset(f_));
}
}  // namespace l0
