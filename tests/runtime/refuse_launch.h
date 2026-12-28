// A launch the driver refuses, for the tests of what the engine leaves behind (include it in the test's one source
// file): these definitions stand before the loader's in the program. refuse_after = n: the n-th launch appended after the next
// wait on an event (or, with refuse_armed set, from now on) returns out of device memory, once. never_ends: the driver
// reports this list's work not ready whatever the wait's bound; end_none: the refused list becomes it.
#pragma once
#include <dlfcn.h>
#include <level_zero/ze_api.h>

#include <algorithm>
#include <chrono>
#include <thread>

inline int refuse_after = 0;
inline bool refuse_armed = false, end_none = false;
inline ze_command_list_handle_t never_ends = nullptr;

extern "C" ze_result_t zeCommandListAppendWaitOnEvents(ze_command_list_handle_t l, uint32_t n, ze_event_handle_t* e) {
  static const auto real = reinterpret_cast<decltype(&zeCommandListAppendWaitOnEvents)>(
      dlsym(RTLD_NEXT, "zeCommandListAppendWaitOnEvents"));
  refuse_armed = refuse_after > 0;
  return real(l, n, e);
}
extern "C" ze_result_t zeCommandListAppendLaunchKernel(ze_command_list_handle_t l, ze_kernel_handle_t k,
                                                       const ze_group_count_t* g, ze_event_handle_t s, uint32_t n,
                                                       ze_event_handle_t* w) {
  static const auto real = reinterpret_cast<decltype(&zeCommandListAppendLaunchKernel)>(
      dlsym(RTLD_NEXT, "zeCommandListAppendLaunchKernel"));
  if (refuse_armed && --refuse_after == 0) {
    refuse_armed = false;
    if (end_none) never_ends = l;
    return ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY;
  }
  return real(l, k, g, s, n, w);
}
extern "C" ze_result_t zeCommandListHostSynchronize(ze_command_list_handle_t l, uint64_t timeout) {
  static const auto real = reinterpret_cast<decltype(&zeCommandListHostSynchronize)>(
      dlsym(RTLD_NEXT, "zeCommandListHostSynchronize"));
  if (never_ends && l == never_ends) {
    std::this_thread::sleep_for(std::chrono::nanoseconds(std::min<uint64_t>(timeout, 200'000'000'000)));
    return ZE_RESULT_NOT_READY;
  }
  return real(l, timeout);
}
