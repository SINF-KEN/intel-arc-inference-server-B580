#include "runtime/prefill/context.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <format>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/chrome_trace.h"
#include "common/copy_chunks.h"
#include "l0/error.h"
#include "l0/event.h"
#include "l0/gpu_trace.h"
#include "l0/spin_wait.h"
#include "runtime/prefill/group_args.h"

// The prefill Context: the Level Zero immediate list every prefill launch goes on.
namespace runtime::prefill {
namespace {
// After a refused append: the longest work the list can still hold ends well inside it - one 16384-row chunk of
// Qwen3.8-27B on one card deep in a 128k prompt.
constexpr std::chrono::seconds kRefusedWait{60};
constexpr uint64_t kLastWaitNs = 120'000'000'000;   // the destructor's: a prefill's own default bound
void zc(ze_result_t r, const char* what) {
  if (r == ZE_RESULT_SUCCESS) return;
  if (r == ZE_RESULT_ERROR_DEVICE_LOST) l0::device_lost(what);
  if (r == ZE_RESULT_ERROR_OUT_OF_DEVICE_MEMORY) common::count_refused();
  std::string b;
  b = std::format("0x{:X}", unsigned(r));
  throw std::runtime_error(std::string("prefill::Context: ") + what + " failed: " + b);
}
std::string kernel_name(ze_kernel_handle_t k) {
  size_t n = 0;
  if (zeKernelGetName(k, &n, nullptr) != ZE_RESULT_SUCCESS || n == 0) return "<unnamed kernel>";
  std::string s(n, '\0');
  if (zeKernelGetName(k, &n, s.data()) != ZE_RESULT_SUCCESS) return "<unnamed kernel>";
  if (!s.empty() && s.back() == '\0') s.pop_back();
  return s;
}

// Events are reused only after the list has drained. Pools grow in blocks so
// diagnostics also cover callers with thousands of launches between waits.
struct LaunchProfiler {
  static constexpr uint32_t kPoolSize = 256;
  ze_context_handle_t ctx;
  ze_device_handle_t dev;
  std::vector<ze_event_pool_handle_t> pools;
  std::vector<ze_event_handle_t> events;
  size_t pending = 0;
  double cycles_per_ms;
  uint64_t mask;
  Context::LaunchMetrics metrics;
  // B70_PREFILL_PROFILE=2: the kernel of every pending event, named in collect(); =3 adds its grid to the name, so
  // one entry's shapes are told apart.
  bool named, stat_named, gridded, chrome, keep_stats;
  std::unique_ptr<l0::GpuClockAnchor> anchor;
  std::vector<ze_kernel_handle_t> kernels;
  std::vector<std::array<uint32_t, 3>> grids;

  LaunchProfiler(ze_context_handle_t c, ze_device_handle_t d, bool force_stats = false) : ctx(c), dev(d) {
    const char* v = std::getenv("B70_PREFILL_PROFILE");
    chrome = common::chrome_trace::enabled();
    keep_stats =
        force_stats || (v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "2") == 0 || std::strcmp(v, "3") == 0));
    stat_named = v != nullptr && (std::strcmp(v, "2") == 0 || std::strcmp(v, "3") == 0);
    named = chrome || stat_named;
    gridded = v != nullptr && std::strcmp(v, "3") == 0;
    if (chrome) anchor = std::make_unique<l0::GpuClockAnchor>(dev);
    ze_device_properties_t prop{};
    prop.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;
    zc(zeDeviceGetProperties(dev, &prop), "profile device properties");
    if (!prop.timerResolution || !prop.kernelTimestampValidBits ||
        prop.kernelTimestampValidBits > 64)
      throw std::runtime_error("prefill profile: invalid device timer calibration");
    cycles_per_ms = double(prop.timerResolution) / 1000.0;
    mask = prop.kernelTimestampValidBits == 64 ? ~uint64_t{0}
        : (uint64_t{1} << prop.kernelTimestampValidBits) - 1;
  }
  ~LaunchProfiler() {
    for (auto e : events) zeEventDestroy(e);
    for (auto pool : pools) zeEventPoolDestroy(pool);
  }
  ze_event_handle_t next() {
    if (pending == events.size()) {
      if (events.size() % kPoolSize == 0) {
        ze_event_pool_desc_t desc{};
        desc.stype = ZE_STRUCTURE_TYPE_EVENT_POOL_DESC;
        desc.flags = ZE_EVENT_POOL_FLAG_HOST_VISIBLE | ZE_EVENT_POOL_FLAG_KERNEL_TIMESTAMP;
        desc.count = kPoolSize;
        ze_event_pool_handle_t pool = nullptr;
        zc(zeEventPoolCreate(ctx, &desc, 1, &dev, &pool), "profile event pool");
        pools.push_back(pool);
      }
      ze_event_desc_t desc{};
      desc.stype = ZE_STRUCTURE_TYPE_EVENT_DESC;
      desc.index = uint32_t(events.size() % kPoolSize);
      desc.signal = ZE_EVENT_SCOPE_FLAG_HOST;
      ze_event_handle_t event = nullptr;
      zc(zeEventCreate(pools.back(), &desc, &event), "profile event");
      events.push_back(event);
    }
    return events[pending];
  }
  void collect(bool allow_throw = true) {
    if (pending == 0) return;
    if (chrome && anchor) anchor->maybe_recalibrate();
    std::exception_ptr first_err;
    for (size_t i = 0; i < pending; ++i) {
      ze_kernel_timestamp_result_t ts{};
      const ze_result_t qr = zeEventQueryKernelTimestamp(events[i], &ts);
      if (qr == ZE_RESULT_SUCCESS) {
        const uint64_t start = ts.global.kernelStart & mask;
        const uint64_t end = ts.global.kernelEnd & mask;
        const double ms = double((end - start) & mask) / cycles_per_ms;
        if (keep_stats) metrics.gpu_ms += ms;
        if (named) {
          const auto& g = grids[i];
          const std::string kname = kernel_name(kernels[i]);
          if (chrome && anchor && anchor->valid()) {
            const double s_us = anchor->to_host_us(ts.global.kernelStart);
            const double d_us = anchor->duration_us(ts.global.kernelStart, ts.global.kernelEnd);
            char args[96];
            std::snprintf(args, sizeof(args), "\"grid\":\"%ux%ux%u\"", g[0], g[1], g[2]);
            common::chrome_trace::complete(common::chrome_trace::kPidGpu, anchor->gpu_tid(), "prefill", kname, s_us,
                                           d_us, args);
          }
          if (keep_stats && stat_named) {
            metrics.each.emplace_back(gridded ? std::format("{} [{} x {} x {}]", kname, g[0], g[1], g[2]) : kname, ms);
            metrics.span.emplace_back(double(start) / cycles_per_ms, double(end) / cycles_per_ms);
          }
        }
      } else if (!first_err) {
        if (allow_throw && keep_stats) {
          first_err = std::make_exception_ptr(
              std::runtime_error(std::format("prefill::Context: profile timestamp failed: 0x{:X}", unsigned(qr))));
        } else {
          std::fprintf(stderr, "chrome_trace: prefill timestamp query failed (0x%X)\n", unsigned(qr));
        }
      }
      const ze_result_t rr = zeEventHostReset(events[i]);
      if (rr != ZE_RESULT_SUCCESS && !first_err) {
        if (allow_throw && keep_stats) {
          first_err = std::make_exception_ptr(
              std::runtime_error(std::format("prefill::Context: profile event reset failed: 0x{:X}", unsigned(rr))));
        } else {
          std::fprintf(stderr, "chrome_trace: prefill event reset failed (0x%X)\n", unsigned(rr));
        }
      }
    }
    pending = 0;
    kernels.clear();
    grids.clear();
    if (first_err) std::rethrow_exception(first_err);
  }
};
}  // namespace

struct Context::Impl {
  ze_context_handle_t ctx;
  ze_device_handle_t dev;
  ze_command_list_handle_t list;
  bool side_by_side;       // the list has no in-order flag: order() puts the barriers
  size_t launches = 0;
  std::unique_ptr<LaunchProfiler> profiler;
  bool phase_waits = true;
  // An append the driver refused: what the list holds may never be reported ended (seen on a card with no memory left),
  // so every wait from then on shares one deadline, until one completes.
  bool refused = false;
  std::chrono::steady_clock::time_point deadline{};
  bool pending = false;    // a command since the last barrier (or the last wait that saw the list empty)
  bool in_group = false;
  GroupArgs group{};
  // Ahead of every command: what was appended before it completes first, except the other commands of its group
  void order() {
    if (side_by_side && pending && !in_group) barrier();
    pending = true;
  }
  void barrier() {
    append(zeCommandListAppendBarrier(list, nullptr, 0, nullptr), "zeCommandListAppendBarrier");
    pending = false;
  }
  void append(ze_result_t r, const char* what) {
    if (r != ZE_RESULT_SUCCESS && !refused) {
      refused = true;
      deadline = std::chrono::steady_clock::now() + kRefusedWait;
    }
    zc(r, what);
  }
  ze_result_t wait(uint64_t timeout_ns) {
    if (refused) {
      const auto left = std::chrono::nanoseconds(deadline - std::chrono::steady_clock::now()).count();
      timeout_ns = std::min(timeout_ns, uint64_t(std::max<int64_t>(left, 0)));
    }
    const ze_result_t r =
        l0::wait_in_pieces(timeout_ns, [&](uint64_t t) { return zeCommandListHostSynchronize(list, t); });
    if (r == ZE_RESULT_SUCCESS) refused = pending = false;
    return r;
  }
  // timestamp()'s clock, read on first use (0 = not yet).
  mutable double ts_hz = 0;
  mutable uint64_t ts_mask = 0;
};

Context::Context(ze_context_handle_t ze_ctx, ze_device_handle_t ze_dev, Groups groups) {
  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = 0;
  if (groups == Groups::InOrder) qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ze_command_list_handle_t list = nullptr;
  zc(zeCommandListCreateImmediate(ze_ctx, ze_dev, &qd, &list), "zeCommandListCreateImmediate");
  p_ = new Impl{ze_ctx, ze_dev, list, groups == Groups::SideBySide, 0, nullptr};
  const char* profile = std::getenv("B70_PREFILL_PROFILE");
  if (common::chrome_trace::enabled() ||
      (profile && (std::strcmp(profile, "1") == 0 || std::strcmp(profile, "2") == 0 || std::strcmp(profile, "3") == 0))) {
    try {
      p_->profiler = std::make_unique<LaunchProfiler>(ze_ctx, ze_dev);
    } catch (...) {
      zeCommandListDestroy(list);
      delete p_;
      throw;
    }
  }
}

Context::~Context() {
  if (!p_ || common::card_faulted()) return;   // the process ends: a lost card's list is not waited for
  // Keep timestamp events alive until any pending launches have finished.
  const ze_result_t r = p_->wait(kLastWaitNs);
  if (r != ZE_RESULT_SUCCESS) l0::end_process("prefill::Context: zeCommandListHostSynchronize", r);
  zeCommandListDestroy(p_->list);
  delete p_;
}

void Context::wait() {
  const ze_result_t r = p_->wait(UINT64_MAX);
  if (r == ZE_RESULT_NOT_READY) l0::work_stuck("prefill::Context: zeCommandListHostSynchronize", r);   // past the deadline
  zc(r, "zeCommandListHostSynchronize");
  if (p_->profiler && p_->profiler->chrome) {
    p_->profiler->collect(false);
  }
}

void Context::group_begin(std::span<const void* const> shared) {
  if (p_->in_group) throw std::runtime_error("prefill::Context::group: a group inside a group");
  if (p_->side_by_side && p_->pending) p_->barrier();
  p_->group.begin(shared);
  p_->in_group = true;
}

void Context::group_end() { p_->in_group = false; }

void Context::launch(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, uint32_t gz, std::span<const KernelArg> args,
                     l0::Event* signal) {
  launch_impl(k, gx, gy, gz, args, signal, nullptr);
}

void Context::launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::span<const KernelArg> args,
                     l0::Event* signal) {
  launch_impl(k.handle(), gx, gy, gz, args, signal, &k);
}

void Context::launch_impl(ze_kernel_handle_t k, uint32_t gx, uint32_t gy, uint32_t gz, std::span<const KernelArg> args,
                          l0::Event* signal, l0::Kernel* owner) {
  using Clock = std::chrono::steady_clock;
  const bool track_stats = p_->profiler && p_->profiler->keep_stats;
  const auto begin = track_stats ? Clock::now() : Clock::time_point{};
  if (p_->profiler && signal)
    throw std::runtime_error("prefill profile: explicit signal event conflicts with profiling");
  uint32_t i = 0;
  for (const KernelArg& a : args) {
    const ze_result_t r = zeKernelSetArgumentValue(k, i, a.size, a.ptr);
    if (r != ZE_RESULT_SUCCESS) {
      std::string b;
      b = std::format("0x{:X}", unsigned(r));
      throw std::runtime_error("prefill::Context::launch: " + kernel_name(k) + " argument " +
                               std::to_string(i) + " (" + std::to_string(a.size) +
                               " bytes) rejected: " + b);
    }
    ++i;
  }
  // The group size comes from the kernel's own reqd_work_group_size (every prefill kernel
  // declares one); a kernel without one is rejected by name, never launched at a guess.
  // When launched through l0::Kernel, cache the applied state on the kernel object so it
  // stays bound to that handle's lifetime (raw handles always validate and apply).
  if (!owner || !owner->reqd_group_set()) {
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zc(zeKernelGetProperties(k, &kp), "zeKernelGetProperties");
    if (kp.requiredGroupSizeX == 0)
      throw std::runtime_error("prefill::Context::launch: " + kernel_name(k) +
                               " has no reqd_work_group_size");
    zc(zeKernelSetGroupSize(k, kp.requiredGroupSizeX, kp.requiredGroupSizeY, kp.requiredGroupSizeZ),
       "zeKernelSetGroupSize");
    if (owner) owner->mark_reqd_group_set();
  }
  if (p_->in_group) {
    std::vector<const void*> ptrs;
    for (const KernelArg& a : args)
      if (a.size == sizeof(void*)) std::memcpy(&ptrs.emplace_back(), a.ptr, sizeof(void*));
    if (p_->group.add(ptrs))
      throw std::runtime_error("prefill::Context::group: " + kernel_name(k) +
                               " takes a buffer another launch of its group takes and the group does not share");
  }
  p_->order();
  ze_group_count_t g{gx, gy, gz};
  ze_event_handle_t event = p_->profiler ? p_->profiler->next()
                                       : signal ? signal->handle() : nullptr;
  p_->append(zeCommandListAppendLaunchKernel(p_->list, k, &g, event, 0,
                                             nullptr),
             "zeCommandListAppendLaunchKernel");
  if (p_->profiler) {
    ++p_->profiler->pending;
    if (p_->profiler->named) {
      p_->profiler->kernels.push_back(k);
      p_->profiler->grids.push_back({gx, gy, gz});
    }
    if (p_->profiler->keep_stats) {
      ++p_->profiler->metrics.launches;
      p_->profiler->metrics.host_submit_ms +=
          std::chrono::duration<double, std::milli>(Clock::now() - begin).count();
    }
  }
  ++p_->launches;
}

void Context::copy(void* dst, const void* src, size_t bytes) {
  p_->order();
  if (bytes <= common::kMaxCopyChunk) {
    p_->append(zeCommandListAppendMemoryCopy(p_->list, dst, src, bytes, nullptr, 0, nullptr),
               "zeCommandListAppendMemoryCopy");
    return;
  }
  // the l0::CmdList::copy rule (common/copy_chunks.h) - pieces of at most 256 MiB, each its own bytes, so no barrier
  // between them
  common::for_each_copy_chunk(bytes, common::kMaxCopyChunk, [&](size_t off, size_t n) {
    p_->append(zeCommandListAppendMemoryCopy(p_->list, static_cast<uint8_t*>(dst) + off,
                                             static_cast<const uint8_t*>(src) + off, n, nullptr, 0, nullptr),
               "zeCommandListAppendMemoryCopy");
  });
}

void Context::copy_2d(void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width,
                      size_t rows) {
  if (rows == 0) return;
  if (width > dst_pitch || width > src_pitch || dst_pitch > UINT32_MAX || src_pitch > UINT32_MAX ||
      rows > UINT32_MAX)
    throw std::runtime_error("prefill copy_2d: a row is wider than its pitch, or a pitch / count exceeds 32 bits");
  p_->order();
  const ze_copy_region_t region{0, 0, 0, uint32_t(width), uint32_t(rows), 0};   // depth 0: a 2D copy
  p_->append(zeCommandListAppendMemoryCopyRegion(p_->list, dst, &region, uint32_t(dst_pitch), 0, src, &region,
                                                 uint32_t(src_pitch), 0, nullptr, 0, nullptr),
             "zeCommandListAppendMemoryCopyRegion");
}

void Context::zero(void* dst, size_t bytes) {
  const uint32_t word = 0;
  p_->order();
  p_->append(zeCommandListAppendMemoryFill(p_->list, dst, &word, sizeof word, bytes, nullptr, 0, nullptr),
             "zeCommandListAppendMemoryFill");
}

void Context::signal(ze_event_handle_t e) {
  p_->append(zeCommandListAppendBarrier(p_->list, e, 0, nullptr), "zeCommandListAppendBarrier (signal)");
  p_->pending = false;   // a barrier: it waits for every earlier command
}

void Context::wait_event(ze_event_handle_t e) {
  p_->append(zeCommandListAppendWaitOnEvents(p_->list, 1, &e), "zeCommandListAppendWaitOnEvents");
  p_->pending = true;   // the next command behind a barrier: it reads what the event's signaller wrote
}

void Context::wait_arrival(const l0::SyncEventPool& pool, uint32_t card, uint32_t i) {
  pool.await(p_->list, card, i);
  p_->pending = true;   // as wait_event
}

void Context::timestamp(uint64_t* dst) {
  p_->order();
  p_->append(zeCommandListAppendWriteGlobalTimestamp(p_->list, dst, nullptr, 0, nullptr),
             "zeCommandListAppendWriteGlobalTimestamp");
}

bool Context::wait_for(uint64_t timeout_ns) {
  const ze_result_t r = p_->wait(timeout_ns);
  if (r == ZE_RESULT_NOT_READY) return false;
  zc(r, "zeCommandListHostSynchronize (bounded)");
  if (p_->profiler && p_->profiler->chrome) {
    p_->profiler->collect(false);
  }
  return true;
}

double Context::timestamp_ms(uint64_t begin, uint64_t end) const {
  if (p_->ts_hz == 0) {
    ze_device_properties_t prop{};
    prop.stype = ZE_STRUCTURE_TYPE_DEVICE_PROPERTIES_1_2;   // timerResolution in cycles/s
    zc(zeDeviceGetProperties(p_->dev, &prop), "timestamp device properties");
    if (!prop.timerResolution || !prop.timestampValidBits || prop.timestampValidBits > 64)
      throw std::runtime_error("prefill::Context: invalid device timer calibration");
    p_->ts_mask = prop.timestampValidBits == 64 ? ~uint64_t{0}
                                                : (uint64_t{1} << prop.timestampValidBits) - 1;
    p_->ts_hz = double(prop.timerResolution);
  }
  return double((end - begin) & p_->ts_mask) * 1000.0 / p_->ts_hz;
}

ze_context_handle_t Context::ze_context() const { return p_->ctx; }
ze_device_handle_t Context::ze_device() const { return p_->dev; }
ze_command_list_handle_t Context::l0_list() const { return p_->list; }
size_t Context::launches() const { return p_->launches; }
void Context::reset_launches() { p_->launches = 0; }

void Context::set_profiling(bool enabled) {
  wait();
  if (enabled) {
    if (!p_->profiler) {
      p_->profiler = std::make_unique<LaunchProfiler>(p_->ctx, p_->dev, true);
    } else {
      p_->profiler->keep_stats = true;
    }
  } else if (p_->profiler) {
    if (p_->profiler->chrome) {
      p_->profiler->keep_stats = false;
      p_->profiler->metrics = {};
    } else {
      p_->profiler.reset();
    }
  }
}

void Context::set_phase_waits(bool on) { p_->phase_waits = on; }
bool Context::phase_waits() const { return p_->phase_waits; }

Context::LaunchMetrics Context::take_launch_metrics() {
  if (!p_->profiler) return {};
  p_->profiler->collect();
  const auto metrics = p_->profiler->metrics;
  p_->profiler->metrics = {};
  return metrics;
}

}  // namespace runtime::prefill
