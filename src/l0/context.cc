#include "l0/context.h"
#include <drm/xe_drm.h>
#include <fcntl.h>
#include <sys/ioctl.h>
#include <unistd.h>
#include <algorithm>
#include <chrono>
#include <cstddef>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>
#include "l0/cmdlist.h"
#include "l0/error.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"

namespace l0 {
namespace {
// On a machine that requires the card lock (B70_REQUIRE_GPU_LOCK set), opening a device without holding it
// fails before zeInit: the lock holder exports B70_GPU_LOCK_HELD to the command it runs.
void require_gpu_lock_if_set() {
  if (std::getenv("B70_REQUIRE_GPU_LOCK") && !std::getenv("B70_GPU_LOCK_HELD"))
    throw std::runtime_error("this machine requires a GPU lock before a device opens (B70_REQUIRE_GPU_LOCK is set): "
                             "run the command under the machine's lock helper, which sets B70_GPU_LOCK_HELD");
}
}  // namespace

Context::Context(uint32_t device_index) {
  require_gpu_lock_if_set();
  ZE_CHECK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t n_drivers = 0;
  ZE_CHECK(zeDriverGet(&n_drivers, nullptr));
  if (n_drivers == 0) throw std::runtime_error("no Level Zero driver");
  std::vector<ze_driver_handle_t> drivers(n_drivers);
  ZE_CHECK(zeDriverGet(&n_drivers, drivers.data()));
  driver_ = drivers[0];

  uint32_t n_dev = 0;
  ZE_CHECK(zeDeviceGet(driver_, &n_dev, nullptr));
  std::vector<ze_device_handle_t> devs(n_dev);
  ZE_CHECK(zeDeviceGet(driver_, &n_dev, devs.data()));
  std::vector<ze_device_handle_t> gpus;
  for (auto d : devs) {
    ze_device_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ZE_CHECK(zeDeviceGetProperties(d, &p));
    if (p.type == ZE_DEVICE_TYPE_GPU) gpus.push_back(d);
  }
  if (device_index >= gpus.size())
    throw std::runtime_error("GPU index " + std::to_string(device_index) + " out of range (" +
                             std::to_string(gpus.size()) + " GPUs)");
  dev_ = gpus[device_index];
  props_.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ZE_CHECK(zeDeviceGetProperties(dev_, &props_));
  compute_.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
  ZE_CHECK(zeDeviceGetComputeProperties(dev_, &compute_));

  ze_context_desc_t cd{};
  cd.stype = ZE_STRUCTURE_TYPE_CONTEXT_DESC;
  ZE_CHECK(zeContextCreate(driver_, &cd, &ctx_));
}

Context::~Context() {
  if (ctx_ && owns_) zeContextDestroy(ctx_);
}

namespace {
// The GPUs of `driver`, in enumeration order - the same filter the primary constructor
// applies, for the additions below.
std::vector<ze_device_handle_t> gpus_of(ze_driver_handle_t driver) {
  uint32_t n_dev = 0;
  ZE_CHECK(zeDeviceGet(driver, &n_dev, nullptr));
  std::vector<ze_device_handle_t> devs(n_dev);
  ZE_CHECK(zeDeviceGet(driver, &n_dev, devs.data()));
  std::vector<ze_device_handle_t> gpus;
  for (auto d : devs) {
    ze_device_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ZE_CHECK(zeDeviceGetProperties(d, &p));
    if (p.type == ZE_DEVICE_TYPE_GPU) gpus.push_back(d);
  }
  return gpus;
}
}  // namespace

Context::Context(const Context& primary, uint32_t device_index)
    : driver_(primary.driver_), ctx_(primary.ctx_), owns_(false) {
  const std::vector<ze_device_handle_t> gpus = gpus_of(driver_);
  if (device_index >= gpus.size())
    throw std::runtime_error("GPU index " + std::to_string(device_index) + " out of range (" +
                             std::to_string(gpus.size()) + " GPUs)");
  dev_ = gpus[device_index];
  props_.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  ZE_CHECK(zeDeviceGetProperties(dev_, &props_));
  compute_.stype = ZE_STRUCTURE_TYPE_DEVICE_COMPUTE_PROPERTIES;
  ZE_CHECK(zeDeviceGetComputeProperties(dev_, &compute_));
}

void Context::reserve_scratch(const std::string& kernel_dir) {
  std::call_once(scratch_reserved_, [&] {
    Module m;
    m.load(*this, kernel_dir + "/scratch_reserve.bin");
    Kernel k(m, "scratch_reserve");
    Mem out(*this, MemKind::Shared, 16 * sizeof(uint32_t));
    std::memset(out.ptr(), 0, out.size());
    k.arg_ptr(0, out.ptr());
    k.group_size(16);
    CmdList imm = CmdList::immediate(*this);
    imm.launch(k, 1);
  });
}

std::shared_ptr<Module> Context::module(const std::string& bin_path) {
  const std::lock_guard lock(modules_mu_);
  std::weak_ptr<Module>& at = modules_[bin_path];
  std::shared_ptr<Module> m = at.lock();
  if (!m) at = m = std::make_shared<Module>(*this, bin_path);
  return m;
}

uint32_t Context::gpu_count() {
  require_gpu_lock_if_set();
  ZE_CHECK(zeInit(ZE_INIT_FLAG_GPU_ONLY));
  uint32_t n_drivers = 0;
  ZE_CHECK(zeDriverGet(&n_drivers, nullptr));
  if (n_drivers == 0) return 0;
  std::vector<ze_driver_handle_t> drivers(n_drivers);
  ZE_CHECK(zeDriverGet(&n_drivers, drivers.data()));
  return static_cast<uint32_t>(gpus_of(drivers[0]).size());
}

bool Context::can_access_peer(const Context& other) const {
  ze_bool_t ok = 0;
  ZE_CHECK(zeDeviceCanAccessPeer(dev_, other.dev_, &ok));
  return ok != 0;
}

namespace {
// Moved from Engine::memory_line(), unchanged: every memory the device
// reports, summed - one HBM/GDDR region on the B70 (32.530 GB).
size_t device_memory(ze_device_handle_t dev) {
  uint32_t n = 0;
  zeDeviceGetMemoryProperties(dev, &n, nullptr);
  std::vector<ze_device_memory_properties_t> props(n);
  for (auto& p : props) p.stype = ZE_STRUCTURE_TYPE_DEVICE_MEMORY_PROPERTIES;
  if (n) zeDeviceGetMemoryProperties(dev, &n, props.data());
  size_t total = 0;
  for (const auto& p : props) total += p.totalSize;
  return total;
}

uint32_t device_ip_version(ze_device_handle_t dev) {
  ze_device_ip_version_ext_t ip{};
  ip.stype = ZE_STRUCTURE_TYPE_DEVICE_IP_VERSION_EXT;
  ze_device_properties_t props{};
  props.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
  props.pNext = &ip;
  return zeDeviceGetProperties(dev, &props) == ZE_RESULT_SUCCESS ? ip.ipVersion : 0;
}

// The GuC submission interface version the xe driver reports for `dev`'s card, major << 16 | minor << 8 | patch: the
// card's render node is found from its PCI address under /sys and asked with DRM_XE_DEVICE_QUERY_UC_FW_VERSION (no
// root needed). 0 when the node is not there or not readable (a container without /sys or /dev/dri) or the driver
// does not answer.
uint32_t guc_interface_version(ze_device_handle_t dev) {
  ze_pci_ext_properties_t pci{};
  pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
  if (zeDevicePciGetPropertiesExt(dev, &pci) != ZE_RESULT_SUCCESS) return 0;
  const std::string drm = std::format("/sys/bus/pci/devices/{:04x}:{:02x}:{:02x}.{:x}/drm", pci.address.domain,
                                      pci.address.bus, pci.address.device, pci.address.function);
  std::error_code ec;
  for (const auto& entry : std::filesystem::directory_iterator(drm, ec)) {
    const std::string node = entry.path().filename().string();
    if (!node.starts_with("renderD")) continue;
    const int fd = open(("/dev/dri/" + node).c_str(), O_RDWR | O_CLOEXEC);
    if (fd < 0) return 0;
    drm_xe_query_uc_fw_version v{};
    v.uc_type = XE_QUERY_UC_TYPE_GUC_SUBMISSION;
    drm_xe_device_query q{};
    q.query = DRM_XE_DEVICE_QUERY_UC_FW_VERSION;
    q.size = sizeof v;
    q.data = reinterpret_cast<uintptr_t>(&v);
    const bool ok = ioctl(fd, DRM_IOCTL_XE_DEVICE_QUERY, &q) == 0;
    close(fd);
    return ok ? (v.major_ver << 16) | (v.minor_ver << 8) | v.patch_ver : 0;
  }
  return 0;
}

std::vector<ze_device_handle_t> visible_gpus() {
  // A host without the Level Zero loader or Intel's GPU driver gets one plain sentence here, not a raw
  // ze_result: the release tarball ships neither, they come from the host's packages.
  require_gpu_lock_if_set();
  const ze_result_t init = zeInit(ZE_INIT_FLAG_GPU_ONLY);
  uint32_t n_drivers = 0;
  if (init == ZE_RESULT_SUCCESS) ZE_CHECK(zeDriverGet(&n_drivers, nullptr));
  std::vector<ze_device_handle_t> gpus;
  if (init == ZE_RESULT_SUCCESS && n_drivers > 0) {
    std::vector<ze_driver_handle_t> drivers(n_drivers);
    ZE_CHECK(zeDriverGet(&n_drivers, drivers.data()));
    gpus = gpus_of(drivers[0]);
  }
  if (init != ZE_RESULT_SUCCESS || n_drivers == 0 || gpus.empty())
    throw std::runtime_error("no GPU on Level Zero: the Level Zero loader (libze1) or Intel's compute runtime "
                             "(libze-intel-gpu, the GPU driver) is missing - the release tarball needs both "
                             "installed on the host (or ZE_AFFINITY_MASK is hiding the cards)");
  return gpus;
}
std::vector<CopyEngine> copy_engines_of(ze_device_handle_t dev) {
  uint32_t n = 0;
  ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(dev, &n, nullptr));
  std::vector<ze_command_queue_group_properties_t> p(n);
  for (auto& q : p) q.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_GROUP_PROPERTIES;
  ZE_CHECK(zeDeviceGetCommandQueueGroupProperties(dev, &n, p.data()));
  std::vector<CopyEngine> e;
  for (uint32_t i = 0; i < n; ++i)
    if ((p[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COPY) &&
        !(p[i].flags & ZE_COMMAND_QUEUE_GROUP_PROPERTY_FLAG_COMPUTE))
      for (uint32_t q = 0; q < p[i].numQueues; ++q) e.push_back({i, q});
  return e;
}
}  // namespace

size_t Context::memory_bytes() const { return device_memory(dev_); }

uint32_t Context::ip_version() const { return device_ip_version(dev_); }

std::vector<CopyEngine> Context::copy_engines() const { return copy_engines_of(dev_); }

uint32_t Context::driver_build() {
  visible_gpus();   // zeInit, or the plain sentence when the driver is missing
  uint32_t n_drivers = 0;
  ZE_CHECK(zeDriverGet(&n_drivers, nullptr));
  std::vector<ze_driver_handle_t> drivers(n_drivers);
  ZE_CHECK(zeDriverGet(&n_drivers, drivers.data()));
  ze_driver_properties_t p{};
  p.stype = ZE_STRUCTURE_TYPE_DRIVER_PROPERTIES;
  ZE_CHECK(zeDriverGetProperties(drivers[0], &p));
  constexpr uint32_t kBase = 0x01030000;   // compute-runtime's driverVersion = kBase + its build number
  return p.driverVersion > kBase && p.driverVersion - kBase < 0x10000 ? p.driverVersion - kBase : 0;
}

std::vector<GpuInfo> Context::gpu_infos() {
  std::vector<GpuInfo> out;
  for (ze_device_handle_t d : visible_gpus()) {
    ze_device_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES;
    ZE_CHECK(zeDeviceGetProperties(d, &p));
    GpuInfo g;
    g.vendor_id = p.vendorId;
    g.device_id = p.deviceId;
    g.name = p.name;
    g.xe_cores = p.numSlices * p.numSubslicesPerSlice;
    g.eus = g.xe_cores * p.numEUsPerSubslice;
    g.max_clock_mhz = p.coreClockRate;
    g.ip_version = device_ip_version(d);
    g.copy_engines = static_cast<uint32_t>(copy_engines_of(d).size());
    g.memory_bytes = device_memory(d);
    g.guc_version = guc_interface_version(d);
    out.push_back(std::move(g));
  }
  return out;
}

bool Context::peer_access(uint32_t a, uint32_t b) {
  const std::vector<ze_device_handle_t> gpus = visible_gpus();
  if (a >= gpus.size() || b >= gpus.size())
    throw std::runtime_error("GPU index out of range (" + std::to_string(gpus.size()) + " GPUs)");
  ze_bool_t ok = 0;
  ZE_CHECK(zeDeviceCanAccessPeer(gpus[a], gpus[b], &ok));
  return ok != 0;
}

std::vector<double> Context::peer_bandwidth_gbps(uint32_t n_gpus,
                                                 const std::vector<std::pair<uint32_t, uint32_t>>& pairs) {
  std::vector<double> out(pairs.size(), 0.0);
  if (pairs.empty()) return out;
  constexpr size_t kProbeBytes = size_t(64) << 20;
  constexpr int kReps = 4;
  std::vector<bool> used(n_gpus, false);
  uint32_t first = n_gpus;
  for (const auto& [a, b] : pairs) {
    if (a >= n_gpus || b >= n_gpus)
      throw std::runtime_error("GPU index out of range in peer bandwidth probe");
    used[a] = true;
    used[b] = true;
    if (first == n_gpus) first = a;
  }
  Context root(first);
  std::vector<std::unique_ptr<Context>> views(n_gpus);
  std::vector<std::unique_ptr<Mem>> bufs(n_gpus);
  std::vector<std::unique_ptr<CmdList>> lists(n_gpus);
  // Pseudo-random non-zero seed defeats lossless compression on uncompressed-zero device copies.
  std::vector<uint32_t> seed(kProbeBytes / sizeof(uint32_t));
  uint32_t rng = 0x9E3779B9u;
  for (uint32_t& w : seed) {
    rng ^= rng << 13;
    rng ^= rng >> 17;
    rng ^= rng << 5;
    w = rng;
  }
  for (uint32_t i = 0; i < n_gpus; ++i) {
    if (!used[i]) continue;
    if (i != first) views[i] = std::make_unique<Context>(root, i);
    Context& ctx = (i == first) ? root : *views[i];
    bufs[i] = std::make_unique<Mem>(ctx, MemKind::Device, kProbeBytes);
    lists[i] = std::make_unique<CmdList>(CmdList::immediate_copy(ctx));
    lists[i]->copy(bufs[i]->ptr(), seed.data(), kProbeBytes);
    lists[i]->host_synchronize();
  }
  using Clock = std::chrono::steady_clock;
  const auto measure_dir = [&](uint32_t src, uint32_t dst) {
    lists[src]->copy(bufs[dst]->ptr(), bufs[src]->ptr(), kProbeBytes);
    lists[src]->host_synchronize();
    const auto t0 = Clock::now();
    for (int r = 0; r < kReps; ++r) lists[src]->copy(bufs[dst]->ptr(), bufs[src]->ptr(), kProbeBytes);
    lists[src]->host_synchronize();
    const double sec = std::chrono::duration<double>(Clock::now() - t0).count();
    return sec > 0.0 ? (kReps * double(kProbeBytes)) / (sec * 1e9) : 0.0;
  };
  for (size_t i = 0; i < pairs.size(); ++i) {
    const auto [a, b] = pairs[i];
    out[i] = std::min(measure_dir(a, b), measure_dir(b, a));
  }
  return out;
}
}  // namespace l0
