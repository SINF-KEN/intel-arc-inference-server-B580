#include "l0/fence.h"
#include "common/beside_wait.h"
#include "common/round_parts.h"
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
  if (common::round_parts) common::round_parts->waiting();
  common::beside_wait();
  const ze_result_t r = wait_in_pieces(timeout_ns, [&](uint64_t t) { return zeFenceHostSynchronize(f_, t); });
  overdue_.waited("zeFenceHostSynchronize", timeout_ns, r);
  if (r == ZE_RESULT_NOT_READY) return false;
  check(r, "zeFenceHostSynchronize");
  ended();
  ZE_CHECK(zeFenceReset(f_));
  if (common::round_parts) common::round_parts->waited();
  return true;
}

void Fence::wait() {
  if (common::round_parts) common::round_parts->waiting();
  common::beside_wait();
  const ze_result_t r = wait_in_pieces(UINT64_MAX, [&](uint64_t t) { return zeFenceHostSynchronize(f_, t); });
  check(r, "zeFenceHostSynchronize");
  ended();
  ZE_CHECK(zeFenceReset(f_));
  if (common::round_parts) common::round_parts->waited();
}
}  // namespace l0
