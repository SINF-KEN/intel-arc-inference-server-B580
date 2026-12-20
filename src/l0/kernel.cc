#include "l0/kernel.h"
#include "l0/module.h"

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

namespace l0 {
namespace {
enum class SpillMode { Off, Warn, Error };
SpillMode parse_spill_mode() {
  const char* v = std::getenv("B70_CHECK_SPILL");
  if (!v || !*v) return SpillMode::Off;
  if (std::strcmp(v, "warn") == 0) return SpillMode::Warn;
  if (std::strcmp(v, "error") == 0) return SpillMode::Error;
  throw std::invalid_argument("B70_CHECK_SPILL must be 'warn' or 'error', got '" + std::string(v) + "'");
}
}  // namespace

Kernel::Kernel(Module& m, const char* name) {
  const SpillMode mode = parse_spill_mode();
  ze_kernel_desc_t d{};
  d.stype = ZE_STRUCTURE_TYPE_KERNEL_DESC;
  d.pKernelName = name;
  ZE_CHECK(zeKernelCreate(m.handle(), &d, &k_));
  if (mode != SpillMode::Off) {
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    const ze_result_t res = zeKernelGetProperties(k_, &kp);
    if (res != ZE_RESULT_SUCCESS) {
      zeKernelDestroy(k_);
      k_ = nullptr;
      if (res == ZE_RESULT_ERROR_DEVICE_LOST) {
        std::print(stderr, "FATAL: ZE_RESULT_ERROR_DEVICE_LOST in zeKernelGetProperties\n");
        std::abort();
      }
      throw Error("zeKernelGetProperties", res);
    }
    if (kp.spillMemSize > 0) {
      if (mode == SpillMode::Error) {
        zeKernelDestroy(k_);
        k_ = nullptr;
        throw std::runtime_error("l0::Kernel: '" + std::string(name) + "' spills " +
                                 std::to_string(kp.spillMemSize) + " B");
      }
      std::fprintf(stderr, "l0: kernel '%s' spills %u B (private=%u B, max_sg=%u)\n",
                   name, kp.spillMemSize, kp.privateMemSize, kp.maxSubgroupSize);
    }
  }
}
Kernel::~Kernel() {
  if (k_) zeKernelDestroy(k_);
}
}  // namespace l0
