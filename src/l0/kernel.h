#pragma once
#include <cstdint>
#include "l0/error.h"

namespace l0 {
class Module;
// One kernel function with its argument state. Arguments are set by value;
// pointers are passed as the pointer value (sizeof(void*)).
class Kernel {
 public:
  Kernel(Module& m, const char* name);
  ~Kernel();
  Kernel(Kernel&& o) noexcept : k_(o.k_), reqd_group_set_(o.reqd_group_set_) {
    o.k_ = nullptr;
    o.reqd_group_set_ = false;
  }
  Kernel(const Kernel&) = delete("owns a Level Zero handle it destroys; move it");
  Kernel& operator=(const Kernel&) = delete("owns a Level Zero handle it destroys; move it");

  template <class T>
  void arg(uint32_t index, const T& value) {
    ZE_CHECK(zeKernelSetArgumentValue(k_, index, sizeof(T), &value));
  }
  void arg_ptr(uint32_t index, const void* p) { arg<const void*>(index, p); }
  void group_size(uint32_t x, uint32_t y = 1, uint32_t z = 1) {
    ZE_CHECK(zeKernelSetGroupSize(k_, x, y, z));
    reqd_group_set_ = false;
  }
  bool reqd_group_set() const { return reqd_group_set_; }
  void mark_reqd_group_set() { reqd_group_set_ = true; }
  // The kernel dereferences host-USM addresses it reads from memory (a pointer table), not from its arguments:
  // without this flag the driver need not make those allocations resident for it - on the GPU machine the first such
  // read faults (xe: "Fault response: Unsuccessful -EIO", DEVICE_LOST). probe_offload's po_page_check
  // and Qwen3.8-Flash-Next's PLE gather / check (q4_ple.cl) read the PLE table this way.
  void indirect_host() { ZE_CHECK(zeKernelSetIndirectAccess(k_, ZE_KERNEL_INDIRECT_ACCESS_FLAG_HOST)); }
  void prefer_large_cache() { (void)zeKernelSetCacheConfig(k_, ZE_CACHE_CONFIG_FLAG_LARGE_DATA); }
  ze_kernel_handle_t handle() const { return k_; }

 private:
  ze_kernel_handle_t k_ = nullptr;
  bool reqd_group_set_ = false;
};
}  // namespace l0
