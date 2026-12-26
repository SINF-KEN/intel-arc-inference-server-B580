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

GpuTraceRing::GpuTraceRing(ze_context_handle_t ctx, ze_device_handle_t dev, uint32_t gpu_tid)
    : ctx_(ctx), dev_(dev), anchor_(dev, gpu_tid) {
  gpu_tid_ = anchor_.gpu_tid();
  // Pre-allocate one full pool upfront so tracing never triggers mid-flight driver syncs.
  grow();
}

GpuTraceRing::~GpuTraceRing() {
  for (ze_event_handle_t e : events_) zeEventDestroy(e);
  for (ze_event_pool_handle_t p : pools_) zeEventPoolDestroy(p);
}

void GpuTraceRing::grow() {
  const size_t old_cap = events_.size();
  const size_t new_cap = old_cap + kPoolBlock;
  ze_event_pool_desc_t pd{};
  pd.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
  pd.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
  pd.count = kPoolBlock;
  ze_event_pool_handle_t pool = nullptr;
  ZE_CHECK(zeEventPoolCreate(ctx_, &pd, 1, &dev_, &pool));

  std::vector<ze_event_handle_t> created;
  created.reserve(kPoolBlock);
  try {
    for (uint32_t i = 0; i < kPoolBlock; ++i) {
      ze_event_desc_t ed{};
      ed.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
      ed.index = i;
      ed.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      ed.wait = 0;
      ze_event_handle_t ev = nullptr;
      ZE_CHECK(zeEventCreate(pool, &ed, &ev));
      created.push_back(ev);
    }
    std::vector<ze_event_handle_t> new_events;
    std::vector<Record> new_records;
    new_events.reserve(new_cap);
    new_records.reserve(new_cap);
    for (size_t i = 0; i < count_; ++i) {
      const size_t idx = (head_ + i) % old_cap;
      new_events.push_back(events_[idx]);
      new_records.push_back(records_[idx]);
    }
    for (size_t i = count_; i < old_cap; ++i) {
      const size_t idx = (head_ + i) % old_cap;
      new_events.push_back(events_[idx]);
      new_records.push_back(records_[idx]);
    }
    for (ze_event_handle_t ev : created) {
      new_events.push_back(ev);
      new_records.emplace_back();
    }
    pools_.push_back(pool);
    events_.swap(new_events);
    records_.swap(new_records);
    head_ = 0;
  } catch (...) {
    for (ze_event_handle_t ev : created) zeEventDestroy(ev);
    zeEventPoolDestroy(pool);
    throw;
  }
}

ze_event_handle_t GpuTraceRing::acquire(std::string_view cat, std::string_view name, std::string_view args,
                                        uint64_t flow_in, uint64_t flow_out) {
  if (!common::chrome_trace::enabled()) return nullptr;
  // Grow instead of querying/resetting events while in-order commands are still in flight:
  // mid-flight event resets on an immediate command list can serialize the GPU queue.
  if (count_ == events_.size()) grow();
  const size_t slot = (head_ + count_) % events_.size();
  ++count_;
  Record& rec = records_[slot];
  rec.flow_in = flow_in;
  rec.flow_out = flow_out;
  common::chrome_trace::copy_str(rec.cat, sizeof(rec.cat), cat);
  common::chrome_trace::copy_str(rec.name, sizeof(rec.name), name);
  common::chrome_trace::copy_json_args(rec.args, sizeof(rec.args), args);
  return events_[slot];
}

bool GpuTraceRing::emit_and_reset(size_t slot) {
  ze_kernel_timestamp_result_t ts{};
  const ze_result_t qr = zeEventQueryKernelTimestamp(events_[slot], &ts);
  if (qr == ZE_RESULT_SUCCESS && anchor_.valid()) {
    const Record& rec = records_[slot];
    const double start_us = anchor_.to_host_us(ts.global.kernelStart);
    const double dur_us = anchor_.duration_us(ts.global.kernelStart, ts.global.kernelEnd);
    common::chrome_trace::complete(common::chrome_trace::kPidGpu, gpu_tid_, rec.cat, rec.name, start_us, dur_us,
                                   rec.args);
    if (rec.flow_in) {
      common::chrome_trace::flow_end(rec.flow_in, common::chrome_trace::kPidGpu, gpu_tid_, rec.cat, rec.name,
                                     start_us);
    }
    if (rec.flow_out) {
      common::chrome_trace::flow_start(rec.flow_out, common::chrome_trace::kPidGpu, gpu_tid_, rec.cat, rec.name,
                                       start_us + dur_us);
    }
  } else if (qr == ZE_RESULT_NOT_READY) {
    return false;
  } else if (qr != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "chrome_trace: zeEventQueryKernelTimestamp failed (0x%X)\n", unsigned(qr));
  }
  const ze_result_t rr = zeEventHostReset(events_[slot]);
  if (rr != ZE_RESULT_SUCCESS) {
    std::fprintf(stderr, "chrome_trace: zeEventHostReset failed (0x%X)\n", unsigned(rr));
    return false;
  }
  return true;
}

void GpuTraceRing::drain() {
  anchor_.maybe_recalibrate();
  while (count_ > 0) {
    if (!emit_and_reset(head_)) break;
    head_ = (head_ + 1) % events_.size();
    --count_;
  }
}

void GpuTraceRing::drain_completed() {
  anchor_.maybe_recalibrate();
  while (count_ > 0) {
    const ze_result_t st = zeEventQueryStatus(events_[head_]);
    if (st == ZE_RESULT_NOT_READY) break;
    if (st != ZE_RESULT_SUCCESS) {
      std::fprintf(stderr, "chrome_trace: zeEventQueryStatus failed (0x%X)\n", unsigned(st));
      break;
    }
    if (!emit_and_reset(head_)) break;
    head_ = (head_ + 1) % events_.size();
    --count_;
  }
}

void GpuTraceRing::discard() {
  while (count_ > 0) {
    const ze_result_t st = zeEventQueryStatus(events_[head_]);
    if (st == ZE_RESULT_NOT_READY) break;
    if (zeEventHostReset(events_[head_]) != ZE_RESULT_SUCCESS) break;
    head_ = (head_ + 1) % events_.size();
    --count_;
  }
}

}  // namespace l0
