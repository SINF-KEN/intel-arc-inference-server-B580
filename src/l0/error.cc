#include "l0/error.h"

#include <atomic>
#include <chrono>
#include <format>
#include <vector>

#include "common/enum_reflect.h"
#include "common/host_memory.h"

namespace l0 {
namespace {
// The cards the driver calls lost, as "card 1 (PCI 0000:05:00.0)", counted as ZE_AFFINITY_MASK leaves them visible.
std::string lost_cards() {
  uint32_t n_drivers = 1, n = 0;
  ze_driver_handle_t driver = nullptr;
  if (zeDriverGet(&n_drivers, &driver) != ZE_RESULT_SUCCESS || n_drivers == 0) return "a card";
  zeDeviceGet(driver, &n, nullptr);
  std::vector<ze_device_handle_t> devs(n);
  zeDeviceGet(driver, &n, devs.data());
  std::string out;
  for (uint32_t i = 0; i < n; ++i) {
    if (n > 1 && zeDeviceGetStatus(devs[i]) != ZE_RESULT_ERROR_DEVICE_LOST) continue;
    out += std::format("{}card {}", out.empty() ? "" : " and ", i);
    ze_pci_ext_properties_t pci{};
    pci.stype = ZE_STRUCTURE_TYPE_PCI_EXT_PROPERTIES;
    if (zeDevicePciGetPropertiesExt(devs[i], &pci) == ZE_RESULT_SUCCESS)
      out += std::format(" (PCI {:04x}:{:02x}:{:02x}.{:x})", pci.address.domain, pci.address.bus, pci.address.device,
                         pci.address.function);
  }
  return out.empty() ? "a card (the driver does not say which)" : out;
}

std::string stuck_text(const char* call, ze_result_t r) {
  return std::format("a card's work does not end ({} -> {}). The process ends without freeing the card's memory: start "
                     "it again. If the card was out of memory, stop what else holds its memory first, or lower "
                     "--max-len", call, result_name(r));
}
}  // namespace

const char* result_name(ze_result_t r) {
  if (const char* name = common::enum_name(r)) return name;
  static thread_local char buf[32];
  std::snprintf(buf, sizeof buf, "ze_result_t(0x%x)", static_cast<unsigned>(r));
  return buf;
}
void device_lost(const char* call) {
  common::throw_if_faulted();
  common::card_fault(std::format("ZE_RESULT_ERROR_DEVICE_LOST in {}: the driver reset {}, and this process cannot use it "
                                 "again. Start it again; if the card is lost again or not found, reboot the machine (the "
                                 "kernel log, dmesg, has the reason)", call, lost_cards()));
}
void LateWait::second() {
  const uint64_t moved = common::host_swap().moved;
  if (++seconds_ == 1) {
    moved_ = moved;
    return;
  }
  constexpr uint64_t kMuch = uint64_t(64) << 20;
  static std::atomic<int64_t> said{INT64_MIN};   // one line a minute for every thread's waits
  const int64_t now = std::chrono::duration_cast<std::chrono::seconds>(
      std::chrono::steady_clock::now().time_since_epoch()).count();
  int64_t last = said;
  if (moved < moved_ + kMuch || (last != INT64_MIN && now - last < 60) || !said.compare_exchange_strong(last, now)) return;
  std::print(stderr, "warning: a card's work has taken {:d} s so far, and the machine moved {:.1f} GB to or from swap "
                     "meanwhile: {}\n", seconds_, double(moved - moved_) / 1e9, common::host_memory_advice());
}
void work_stuck(const char* call, ze_result_t r) { common::card_fault(stuck_text(call, r)); }
void end_process(const char* call, ze_result_t r) {
  common::begin_card_fault(stuck_text(call, r));
  common::park_until_exit();
}
}  // namespace l0
