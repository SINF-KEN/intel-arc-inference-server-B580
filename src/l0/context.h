#pragma once
#include <level_zero/ze_api.h>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <utility>
#include <vector>
#include "l0/gpu_info.h"

namespace l0 {
class Module;
// A copy-only engine: its queue group (COPY without COMPUTE) and the engine's index in the group.
struct CopyEngine {
  uint32_t ordinal;
  uint32_t index;
};

// Driver init + one GPU device + one context. `device_index` counts GPU
// devices of the first driver, in enumeration order (default 0).
//
// Device selection: the CLIs run on
// the supported cards they find - device 0, or devices 0 and 1 under --parallel tp;
// probes and tests pass their index. `ZE_AFFINITY_MASK` sits underneath: it is a
// driver-level filter deciding which devices are enumerated at all. We never set
// it and nothing here reads it; under a mask the index refers to the masked
// (visible) view - the same renumbering the driver gives everyone.
class Context {
 public:
  explicit Context(uint32_t device_index = 0);
  // pipeline parallel: a view of GPU `device_index` - an explicit index, so
  // the environment is not consulted - inside `primary`'s Level Zero context. It is ONE context holding both devices: every allocation, module, list and
  // event made through either view lives in that context, so a cross-device copy, a peer
  // pointer or an event one device signals and the other waits on needs no handle
  // export. The view shares `primary`'s driver and context handle and does not destroy
  // the context; `primary` must outlive it. (zeContextCreate's context already spans
  // every device of the driver - this constructor only binds a second device to it.)
  Context(const Context& primary, uint32_t device_index);
  ~Context();

  // the GPU devices of the first driver, in the order an index (the view
  // above) counts them - what `ZE_AFFINITY_MASK` leaves visible. Initialises the
  // driver; no context is created.
  static uint32_t gpu_count();
  // zeDeviceCanAccessPeer(this view's device, other's device) - whether this
  // device can read and write `other`'s device memory (P4: refused, never assumed).
  bool can_access_peer(const Context& other) const;

  // The hardware gate's view (cli/hardware_check.h): every GPU the first driver shows -
  // what ZE_AFFINITY_MASK leaves visible - read without creating a context.
  static std::vector<GpuInfo> gpu_infos();
  // Intel compute-runtime's build number, the third field of its version (26.44.40734.11 -> 40734): the first
  // driver's zeDriverGetProperties driverVersion, which compute-runtime sets to 0x01030000 + that build; 0 when the
  // driver reports another form. Builds grow with every release.
  static uint32_t driver_build();
  // zeDeviceCanAccessPeer(visible GPU a, visible GPU b), without a context.
  static bool peer_access(uint32_t a, uint32_t b);
  // Measures bidirectional peer copy bandwidth (min of a->b and b->a in GB/s) for each requested pair `{a, b}`
  // inside one short-lived Level Zero context, using incompressible device buffers and copy-only queues.
  static std::vector<double> peer_bandwidth_gbps(uint32_t n_gpus,
                                                 const std::vector<std::pair<uint32_t, uint32_t>>& pairs);

  Context(const Context&) = delete("owns a Level Zero handle it destroys; pass it by reference");
  Context& operator=(const Context&) = delete("owns a Level Zero handle it destroys; pass it by reference");

  ze_context_handle_t handle() const { return ctx_; }
  ze_driver_handle_t driver() const { return driver_; }
  ze_device_handle_t device() const { return dev_; }
  const ze_device_properties_t& props() const { return props_; }
  const ze_device_compute_properties_t& compute() const { return compute_; }
  std::string name() const { return props_.name; }
  uint32_t eu_count() const {
    return props_.numSlices * props_.numSubslicesPerSlice * props_.numEUsPerSubslice;
  }
  uint32_t ip_version() const;
  uint32_t xe_cores() const { return props_.numSlices * props_.numSubslicesPerSlice; }
  // The device's total memory (zeDeviceGetMemoryProperties' totalSize, summed): the
  // "of <GB>" of Engine::memory_line() and the budget --max-len auto plans against.
  size_t memory_bytes() const;
  // Every copy-only engine of the device: the copy-only queue groups in ordinal order, each group's engines in index
  // order (empty: none). The copy-engine lists run on the first (a B70 has one).
  std::vector<CopyEngine> copy_engines() const;
  // Brings the scratch buffer of the card, which all its lists and queues share, to its final size: scratch_reserve
  // (src/kernels/scratch_reserve.cl, in `kernel_dir`) launched once a context, before any other kernel can be (Module's
  // constructor calls it). Works around a compute-runtime defect: when a kernel that needs more scratch replaces the
  // buffer, kernels already submitted read the new address or the freed buffer (page faults, the device lost, or wrong
  // results). Fixed in 26.48; drop this when that is the runtime the engine asks for.
  void reserve_scratch(const std::string& kernel_dir);
  static constexpr uint32_t kScratchReserve = 16384;   // bytes a thread: no built kernel needs more (scratch_size_test)
  // The device binary at `bin_path` on this device, loaded once and shared by everything that holds it: the kernels of a
  // command list are its own, the code they run is not. Freed with its last holder, which the context outlives. Any
  // thread.
  std::shared_ptr<Module> module(const std::string& bin_path);

 private:
  ze_driver_handle_t driver_ = nullptr;
  ze_device_handle_t dev_ = nullptr;
  ze_context_handle_t ctx_ = nullptr;
  ze_device_properties_t props_{};
  ze_device_compute_properties_t compute_{};
  bool owns_ = true;   // false for a view: the primary destroys the context
  std::once_flag scratch_reserved_;
  std::mutex modules_mu_;
  std::map<std::string, std::weak_ptr<Module>> modules_;   // by path
};
}  // namespace l0
