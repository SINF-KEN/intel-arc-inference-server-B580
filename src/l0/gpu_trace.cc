#include "l0/gpu_trace.h"

#include <algorithm>
#include <cstdio>
#include <mutex>
#include <stdexcept>
#include <vector>

#include "common/chrome_trace.h"
#include "l0/error.h"

namespace l0 {
namespace {
uint32_t default_gpu_tid_for_device(ze_device_handle_t dev) {
  static std::mutex mu;
  static std::vector<ze_device_handle_t> devs;
  const std::lock_guard lock(mu);
  for (size_t i = 0; i < devs.size(); ++i) {
    if (devs[i] == dev) return common::chrome_trace::gpu_compute_tid(uint32_t(i));
  }
  const uint32_t idx = uint32_t(devs.size());
  devs.push_back(dev);
  return common::chrome_trace::gpu_compute_tid(idx);
}
}  // namespace

GpuClockAnchor::GpuClockAnchor(ze_device_handle_t dev, uint32_t gpu_tid)
    : dev_(dev), gpu_tid_(gpu_tid ? gpu_tid : default_gpu_tid_for_device(dev)) {
  ze_device_properties_t p{};
  p.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
  ZE_CHECK(zeDeviceGetProperties(dev_, &p));
  if (p.timerResolution == 0 || p.kernelTimestampValidBits == 0 || p.kernelTimestampValidBits > 64 ||
      p.timestampValidBits == 0 || p.timestampValidBits > 64) {
    throw std::runtime_error("GpuClockAnchor: invalid device timer calibration");
  }
  calib_.cycles_per_us = static_cast<double>(p.timerResolution) / 1e6;
  // Use the narrower width across global and kernel timestamps so modular subtraction stays consistent.
  calib_.valid_bits = std::min(p.kernelTimestampValidBits, p.timestampValidBits);
  mask_ = calib_.mask();
  half_period_us_ = calib_.valid_bits >= 64
                        ? 1e15
                        : static_cast<double>(uint64_t{1} << (calib_.valid_bits - 1)) / calib_.cycles_per_us;
  common::chrome_trace::set_gpu_name(p.name);
  recalibrate();
}

void GpuClockAnchor::recalibrate() {
  if (!dev_) return;
  uint64_t host_ns = 0, dev_ts = 0;
  // Take the tightest bracket across 3 samples to minimize jitter.
  double best_span = 1e30;
  bool got = false;
  ze_result_t last_err = ZE_RESULT_SUCCESS;
  for (int i = 0; i < 3; ++i) {
    const double t0 = common::chrome_trace::now_us();
    const ze_result_t r = zeDeviceGetGlobalTimestamps(dev_, &host_ns, &dev_ts);
    const double t1 = common::chrome_trace::now_us();
    if (r != ZE_RESULT_SUCCESS) {
      last_err = r;
      continue;
    }
    got = true;
    if (t1 - t0 < best_span) {
      best_span = t1 - t0;
      anchor_host_us_ = 0.5 * (t0 + t1);
      anchor_dev_ = dev_ts & mask_;
      last_cal_us_ = anchor_host_us_;
      valid_ = true;
    }
  }
  if (!got) {
    if (valid_ && common::chrome_trace::now_us() - last_cal_us_ >= 0.5 * half_period_us_) {
      valid_ = false;
    }
    std::fprintf(stderr, "chrome_trace: zeDeviceGetGlobalTimestamps failed (0x%X)\n", unsigned(last_err));
  }
}

void GpuClockAnchor::maybe_recalibrate(double interval_us) {
  const double safe_interval = std::min(interval_us, 0.25 * half_period_us_);
  if (!valid_ || common::chrome_trace::now_us() - last_cal_us_ >= safe_interval) {
    recalibrate();
  }
}

double GpuClockAnchor::to_host_us(uint64_t raw_dev_tick) const noexcept {
  if (!valid_) return 0.0;
  const uint64_t masked = raw_dev_tick & mask_;
  uint64_t diff = (masked - anchor_dev_) & mask_;
  int64_t signed_diff = 0;
  if (calib_.valid_bits < 64) {
    const uint64_t sign_bit = uint64_t{1} << (calib_.valid_bits - 1);
    if (diff & sign_bit) diff |= ~mask_;
  }
  signed_diff = static_cast<int64_t>(diff);
  return anchor_host_us_ + static_cast<double>(signed_diff) / calib_.cycles_per_us;
}

double GpuClockAnchor::duration_us(uint64_t raw_start, uint64_t raw_end) const noexcept {
  const uint64_t s = raw_start & mask_;
  const uint64_t e = raw_end & mask_;
  return static_cast<double>((e - s) & mask_) / calib_.cycles_per_us;
}

}  // namespace l0
