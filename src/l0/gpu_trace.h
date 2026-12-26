#pragma once
// Level Zero hardware kernel timestamp clock anchor correlated with host steady_clock
// microseconds for common::chrome_trace. Zero overhead when B70_CHROME_TRACE is unset.
#include <cstdint>

#include "l0/context.h"
#include "l0/event.h"

namespace l0 {

// Maps raw Level Zero device kernel timestamps onto common::chrome_trace::now_us()
// host microseconds using zeDeviceGetGlobalTimestamps, with periodic re-anchoring so
// narrower device timestamp counters stay correlated over long runs.
class GpuClockAnchor {
 public:
  GpuClockAnchor() = default;
  explicit GpuClockAnchor(ze_device_handle_t dev, uint32_t gpu_tid = 0);
  explicit GpuClockAnchor(Context& ctx, uint32_t gpu_tid = 0) : GpuClockAnchor(ctx.device(), gpu_tid) {}

  void recalibrate();
  void maybe_recalibrate(double interval_us = 30e6);
  double to_host_us(uint64_t raw_dev_tick) const noexcept;
  double duration_us(uint64_t raw_start, uint64_t raw_end) const noexcept;
  const TimerCalib& calib() const noexcept { return calib_; }
  uint32_t gpu_tid() const noexcept { return gpu_tid_; }
  bool valid() const noexcept { return valid_; }

 private:
  ze_device_handle_t dev_ = nullptr;
  TimerCalib calib_{};
  uint64_t mask_ = ~uint64_t{0};
  uint64_t anchor_dev_ = 0;
  double anchor_host_us_ = 0.0;
  double last_cal_us_ = 0.0;
  double half_period_us_ = 1e15;
  uint32_t gpu_tid_ = 1;
  bool valid_ = false;
};

}  // namespace l0
