#pragma once
// Level Zero hardware kernel timestamp clock anchor correlated with host steady_clock
// microseconds for common::chrome_trace. Zero overhead when B70_CHROME_TRACE is unset.
#include <cstdint>
#include <string_view>
#include <vector>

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

// Growable pool of HOST_VISIBLE | KERNEL_TIMESTAMP events that emits completed GPU
// kernel, copy and fill intervals into common::chrome_trace when drained after a sync.
class GpuTraceRing {
 public:
  GpuTraceRing(ze_context_handle_t ctx, ze_device_handle_t dev, uint32_t gpu_tid = 0);
  explicit GpuTraceRing(Context& ctx, uint32_t gpu_tid = 0) : GpuTraceRing(ctx.handle(), ctx.device(), gpu_tid) {}
  ~GpuTraceRing();
  GpuTraceRing(const GpuTraceRing&) = delete;
  GpuTraceRing& operator=(const GpuTraceRing&) = delete;

  // Allocate the next timestamp event for an appended command. Returns nullptr when tracing is off.
  ze_event_handle_t acquire(std::string_view cat, std::string_view name, std::string_view args = {},
                            uint64_t flow_in = 0, uint64_t flow_out = 0);

  // Drain every pending signalled event (call after the list/fence synchronized), emit Chrome
  // trace spans on the correlated host timeline, and reset the events for reuse.
  void drain();
  // Non-blocking drain: emit and recycle only events at the front of the ring that have already
  // completed on the GPU, leaving later in-flight GPU work undisturbed.
  void drain_completed();

  // Reset already-completed pending entries without querying (e.g., error unwind).
  void discard();

  const GpuClockAnchor& anchor() const noexcept { return anchor_; }
  size_t pending() const noexcept { return count_; }

 private:
  struct Record {
    uint64_t flow_in = 0;
    uint64_t flow_out = 0;
    char cat[24]{};
    char name[64]{};
    char args[128]{};
  };

  void grow();
  bool emit_and_reset(size_t slot);

  static constexpr uint32_t kPoolBlock = 256;
  ze_context_handle_t ctx_ = nullptr;
  ze_device_handle_t dev_ = nullptr;
  uint32_t gpu_tid_ = 1;
  GpuClockAnchor anchor_;
  std::vector<ze_event_pool_handle_t> pools_;
  std::vector<ze_event_handle_t> events_;
  std::vector<Record> records_;
  size_t head_ = 0;
  size_t count_ = 0;
};

}  // namespace l0
