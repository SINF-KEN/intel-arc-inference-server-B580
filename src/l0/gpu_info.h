#pragma once
// What the hardware gate (cli/hardware_check.h) reads of each visible GPU - l0::Context::gpu_infos fills it
// without creating a context. A plain struct, so the gate's rule is testable on any host.
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>

namespace l0 {
struct GpuInfo {
  uint32_t vendor_id = 0, device_id = 0;   // PCI ids (ze_device_properties_t)
  std::string name;
  uint32_t xe_cores = 0;                   // slices x sub-slices per slice: an Xe2 sub-slice is one Xe-core
  uint32_t eus = 0;
  uint32_t max_clock_mhz = 0;
  uint32_t ip_version = 0;
  uint32_t copy_engines = 0;
  size_t memory_bytes = 0;                 // as Context::memory_bytes()
  uint32_t guc_version = 0;                // GuC submission interface the xe driver reports, major << 16 | minor << 8 |
                                           // patch; 0 when it could not be read
};
constexpr bool is_d270(uint32_t device_id) { return device_id >= 0x674C && device_id <= 0x6756; }
// Whether a card gives right results on kernels built for ocloc device `target`: a D270 only on its own build.
constexpr bool runs_build(uint32_t device_id, std::string_view target) { return !is_d270(device_id) || target == "cri"; }
}  // namespace l0
