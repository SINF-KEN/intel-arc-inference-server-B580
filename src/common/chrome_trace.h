#pragma once
// Lightweight Chromium Trace Event Format (.json) profiler for Chrome DevTools Performance
// (Load profile...) and Perfetto UI (ui.perfetto.dev). Off with zero allocations unless
// B70_CHROME_TRACE=<path.json> is set in the environment.
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <mutex>
#include <string>
#include <string_view>
#include <vector>

namespace common::chrome_trace {

inline constexpr uint32_t kPidCpu = 1;
inline constexpr uint32_t kPidGpu = 2;
inline constexpr uint32_t kPidIo = 3;

inline constexpr uint32_t kTidMain = 1;
inline constexpr uint32_t kTidCpuExperts = 2;
inline constexpr uint32_t kTidMainBase = 10;
inline constexpr uint32_t kTidWorkerBase = 100;

inline constexpr uint32_t kTidGpuCompute = 1;
inline constexpr uint32_t kTidGpuCopy = 2;
inline constexpr uint32_t kTidGpuCardBase = 10;

inline constexpr uint32_t kTidNvme = 1;

inline constexpr uint32_t gpu_compute_tid(uint32_t card = 0) noexcept {
  return card == 0 ? kTidGpuCompute : kTidGpuCardBase + card;
}

enum class Kind : uint8_t {
  Complete,
  Instant,
  Counter,
  FlowStart,
  FlowEnd,
};

struct Event {
  double ts_us = 0.0;
  double dur_us = 0.0;
  double counter_val = 0.0;
  uint64_t flow_id = 0;
  uint32_t pid = 0;
  uint32_t tid = 0;
  Kind kind = Kind::Complete;
  char scope = 't';
  char cat[24]{};
  char name[64]{};
  char args[128]{};
};

inline void copy_str(char* dst, size_t cap, std::string_view src) noexcept {
  const size_t n = std::min(cap - 1, src.size());
  if (n) std::memcpy(dst, src.data(), n);
  dst[n] = '\0';
}

// Copies pre-formatted JSON object member pairs ("k":v,...) only when the whole string fits
// inside `cap - 1`, omitting oversized arguments intact rather than truncating invalid JSON.
inline void copy_json_args(char* dst, size_t cap, std::string_view src) noexcept {
  if (src.empty() || src.size() >= cap) {
    dst[0] = '\0';
    return;
  }
  std::memcpy(dst, src.data(), src.size());
  dst[src.size()] = '\0';
}

inline void write_escaped(FILE* f, const char* s) {
  std::fputc('"', f);
  for (; *s; ++s) {
    const unsigned char c = static_cast<unsigned char>(*s);
    if (c == '"' || c == '\\') {
      std::fputc('\\', f);
      std::fputc(c, f);
    } else if (c == '\n') {
      std::fputs("\\n", f);
    } else if (c == '\r') {
      std::fputs("\\r", f);
    } else if (c == '\t') {
      std::fputs("\\t", f);
    } else if (c >= 0x20) {
      std::fputc(c, f);
    }
  }
  std::fputc('"', f);
}

inline const char* devtools_color_for(uint32_t pid, uint32_t tid, std::string_view cat) noexcept {
  if (pid == kPidIo) return "error";
  if (pid == kPidGpu) {
    if (tid == kTidGpuCopy || cat == "copy" || cat == "fill") return "secondary-light";
    if (cat == "moe" || cat == "moe_vram") return "tertiary";
    if (cat == "lm_head" || cat == "head") return "warning";
    if (cat == "mixer_gdp" || cat == "mixer_dsa" || cat == "attn" || cat == "gdn") return "secondary";
    return "primary";
  }
  if (tid == kTidCpuExperts) return "tertiary-dark";
  if (tid >= kTidWorkerBase) return "tertiary-light";
  if (cat == "sync" || cat == "wait") return "warning";
  return "primary-light";
}

class Recorder {
 public:
  static Recorder& instance() {
    static Recorder r;
    return r;
  }

  bool enabled() const noexcept { return enabled_; }

  double now_us() const noexcept {
    const auto dt = std::chrono::steady_clock::now() - origin_;
    return std::chrono::duration<double, std::micro>(dt).count();
  }

  uint64_t next_flow_id() noexcept { return flow_seq_.fetch_add(1, std::memory_order_relaxed); }

  void set_gpu_name(std::string_view name) {
    if (!enabled_) return;
    std::lock_guard lock(mu_);
    if (gpu_name_ != name) {
      gpu_name_ = std::string(name);
      ++gen_;
    }
  }

  void record(const Event& ev) {
    if (!enabled_) return;
    std::lock_guard lock(mu_);
    if (max_events_ && events_.size() >= max_events_) {
      ++dropped_;
      ++gen_;
      return;
    }
    events_.push_back(ev);
    ++gen_;
    if (ev.pid == kPidCpu && ev.tid >= kTidWorkerBase) {
      max_worker_tid_ = std::max(max_worker_tid_, ev.tid);
    } else if (ev.pid == kPidCpu && ev.tid >= kTidMainBase && ev.tid < kTidWorkerBase) {
      max_main_tid_ = std::max(max_main_tid_, ev.tid);
    }
    if (ev.pid == kPidGpu && ev.tid >= kTidGpuCardBase) {
      max_gpu_card_ = std::max(max_gpu_card_, ev.tid - kTidGpuCardBase);
    }
  }

  void flush() { flush_impl(false); }

  ~Recorder() noexcept {
    try {
      flush_impl(true);
    } catch (...) {
    }
  }

 private:
  Recorder() : origin_(std::chrono::steady_clock::now()) {
    const char* p = std::getenv("B70_CHROME_TRACE");
    if (p && *p) {
      path_ = p;
      enabled_ = true;
      if (const char* m = std::getenv("B70_CHROME_TRACE_MAX_EVENTS"); m && *m) {
        max_events_ = std::strtoull(m, nullptr, 10);
      }
      if (const char* dt = std::getenv("B70_CHROME_TRACE_DEVTOOLS"); dt && std::strcmp(dt, "0") == 0) {
        devtools_tracks_ = false;
      }
      events_.reserve(std::min<size_t>(max_events_ ? max_events_ : 65536, 65536));
    }
  }

  bool write_file(const std::vector<Event>& snap, const std::string& gpu_name, uint32_t max_worker,
                  uint32_t max_main, uint32_t max_gpu_card, size_t dropped) const noexcept {
    FILE* f = std::fopen(path_.c_str(), "wb");
    if (!f) {
      std::fprintf(stderr, "chrome_trace: cannot open %s for writing\n", path_.c_str());
      return false;
    }
    char io_buf[64 * 1024];
    std::setvbuf(f, io_buf, _IOFBF, sizeof(io_buf));

    std::fputs("{\"traceEvents\":[\n", f);
    bool first = true;
    auto sep = [&] {
      if (!first) std::fputs(",\n", f);
      first = false;
    };

    // Anchor event required by Chrome DevTools Performance panel to initialize the timeline model.
    sep();
    std::fputs(
        "{\"cat\":\"disabled-by-default-devtools.timeline\",\"name\":\"TracingStartedInBrowser\","
        "\"ph\":\"I\",\"ts\":0,\"pid\":1,\"tid\":1,\"s\":\"g\","
        "\"args\":{\"data\":{\"frames\":[{\"frame\":\"b70\",\"url\":\"http://localhost:8000\","
        "\"name\":\"b70-inference\"}]}}}",
        f);

    auto meta_str = [&](uint32_t pid, uint32_t tid, const char* mname, const char* key, const char* val) {
      sep();
      std::fprintf(f, "{\"cat\":\"__metadata\",\"name\":\"%s\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,\"args\":{\"%s\":",
                   mname, pid, tid, key);
      write_escaped(f, val);
      std::fputs("}}", f);
    };
    auto meta_int = [&](uint32_t pid, uint32_t tid, const char* mname, const char* key, int val) {
      sep();
      std::fprintf(f,
                   "{\"cat\":\"__metadata\",\"name\":\"%s\",\"ph\":\"M\",\"pid\":%u,\"tid\":%u,"
                   "\"args\":{\"%s\":%d}}",
                   mname, pid, tid, key, val);
    };

    // Process and thread names: compatible with both Chrome DevTools Performance and Perfetto UI.
    meta_str(kPidCpu, 0, "process_name", "name", "Renderer");
    meta_str(kPidCpu, 0, "process_labels", "labels", "CPU Inference & Workers");
    meta_int(kPidCpu, 0, "process_sort_index", "sort_index", 1);
    meta_str(kPidCpu, kTidMain, "thread_name", "name", "CrRendererMain");
    meta_int(kPidCpu, kTidMain, "thread_sort_index", "sort_index", 1);
    meta_str(kPidCpu, kTidCpuExperts, "thread_name", "name", "CPU Experts Offload");
    meta_int(kPidCpu, kTidCpuExperts, "thread_sort_index", "sort_index", 2);
    if (max_main >= kTidMainBase) {
      for (uint32_t tid = kTidMainBase + 1; tid <= max_main; ++tid) {
        char tname[32];
        std::snprintf(tname, sizeof(tname), "CPU Submitter %u", tid - kTidMainBase);
        meta_str(kPidCpu, tid, "thread_name", "name", tname);
        meta_int(kPidCpu, tid, "thread_sort_index", "sort_index", int(tid));
      }
    }
    if (max_worker >= kTidWorkerBase) {
      for (uint32_t tid = kTidWorkerBase; tid <= max_worker; ++tid) {
        char tname[32];
        std::snprintf(tname, sizeof(tname), "CPU Worker %u", tid - kTidWorkerBase);
        meta_str(kPidCpu, tid, "thread_name", "name", tname);
        meta_int(kPidCpu, tid, "thread_sort_index", "sort_index", int(tid));
      }
    }

    meta_str(kPidGpu, 0, "process_name", "name", "GPU Process");
    meta_str(kPidGpu, 0, "process_labels", "labels", gpu_name.empty() ? "Intel Arc GPU" : gpu_name.c_str());
    meta_int(kPidGpu, 0, "process_sort_index", "sort_index", 2);
    meta_str(kPidGpu, kTidGpuCompute, "thread_name", "name", "CrGpuMain");
    meta_int(kPidGpu, kTidGpuCompute, "thread_sort_index", "sort_index", 1);
    meta_str(kPidGpu, kTidGpuCopy, "thread_name", "name", "GPU Copy Engine");
    meta_int(kPidGpu, kTidGpuCopy, "thread_sort_index", "sort_index", 2);
    for (uint32_t card = 1; card <= max_gpu_card; ++card) {
      const uint32_t tid = kTidGpuCardBase + card;
      char tname[32];
      std::snprintf(tname, sizeof(tname), "GPU %u Compute", card);
      meta_str(kPidGpu, tid, "thread_name", "name", tname);
      meta_int(kPidGpu, tid, "thread_sort_index", "sort_index", int(tid));
    }

    meta_str(kPidIo, 0, "process_name", "name", "NVMe io_uring O_DIRECT");
    meta_int(kPidIo, 0, "process_sort_index", "sort_index", 3);
    meta_str(kPidIo, kTidNvme, "thread_name", "name", "NVMe Direct I/O");
    meta_int(kPidIo, kTidNvme, "thread_sort_index", "sort_index", 1);

    uint64_t ext_id = 1;
    for (const Event& ev : snap) {
      sep();
      if (ev.kind == Kind::Complete) {
        const double dur = std::max(0.0, ev.dur_us);
        std::fputs("{\"cat\":", f);
        write_escaped(f, ev.cat);
        std::fputs(",\"name\":", f);
        write_escaped(f, ev.name);
        std::fprintf(f, ",\"ph\":\"X\",\"ts\":%.3f,\"dur\":%.3f,\"pid\":%u,\"tid\":%u", ev.ts_us, dur, ev.pid,
                     ev.tid);
        if (ev.args[0]) {
          std::fprintf(f, ",\"args\":{%s}", ev.args);
        }
        std::fputc('}', f);

        // Mirror GPU, CPU offload, worker and NVMe spans as Chrome DevTools Performance Extensibility
        // custom track entries (blink.user_timing) so Load profile... renders every hardware swimlane.
        if (devtools_tracks_ && (ev.pid != kPidCpu || ev.tid != kTidMain)) {
          const char* group = "Hardware Timeline";
          char track[48];
          if (ev.pid == kPidGpu) {
            if (ev.tid == kTidGpuCopy) {
              std::snprintf(track, sizeof(track), "GPU Copy Engine");
            } else if (ev.tid >= kTidGpuCardBase) {
              std::snprintf(track, sizeof(track), "GPU %u Compute", ev.tid - kTidGpuCardBase);
            } else {
              std::snprintf(track, sizeof(track), "%s", max_gpu_card > 0 ? "GPU 0 Compute" : "GPU Compute Queue");
            }
          } else if (ev.pid == kPidIo) {
            std::snprintf(track, sizeof(track), "NVMe io_uring O_DIRECT");
          } else if (ev.tid == kTidCpuExperts) {
            std::snprintf(track, sizeof(track), "CPU Experts Offload");
          } else if (ev.tid >= kTidMainBase && ev.tid < kTidWorkerBase) {
            std::snprintf(track, sizeof(track), "CPU Submitter %u", ev.tid - kTidMainBase);
          } else {
            group = "CPU AVX-512 Workers";
            std::snprintf(track, sizeof(track), "CPU Worker %u", ev.tid - kTidWorkerBase);
          }
          const char* color = devtools_color_for(ev.pid, ev.tid, ev.cat);
          const uint64_t eid = ext_id++;
          sep();
          std::fputs("{\"cat\":\"blink.user_timing\",\"name\":", f);
          write_escaped(f, ev.name);
          std::fprintf(f,
                       ",\"ph\":\"b\",\"id\":\"0x%llx\",\"ts\":%.3f,\"pid\":1,\"tid\":1,"
                       "\"args\":{\"detail\":\"{\\\"devtools\\\":{\\\"dataType\\\":\\\"track-entry\\\","
                       "\\\"trackGroup\\\":\\\"%s\\\",\\\"track\\\":\\\"%s\\\",\\\"color\\\":\\\"%s\\\"",
                       static_cast<unsigned long long>(eid), ev.ts_us, group, track, color);
          if (ev.args[0]) {
            std::fputs(",\\\"tooltipText\\\":\\\"", f);
            for (const char* p = ev.args; *p; ++p) {
              const unsigned char c = static_cast<unsigned char>(*p);
              if (c == '"' || c == '\\' || c < 0x20) continue;
              std::fputc(c, f);
            }
            std::fputs("\\\"", f);
          }
          std::fputs("}}\"}}", f);
          sep();
          std::fputs("{\"cat\":\"blink.user_timing\",\"name\":", f);
          write_escaped(f, ev.name);
          std::fprintf(f, ",\"ph\":\"e\",\"id\":\"0x%llx\",\"ts\":%.3f,\"pid\":1,\"tid\":1}",
                       static_cast<unsigned long long>(eid), ev.ts_us + dur);
        }
      } else if (ev.kind == Kind::Instant) {
        std::fputs("{\"cat\":", f);
        write_escaped(f, ev.cat);
        std::fputs(",\"name\":", f);
        write_escaped(f, ev.name);
        std::fprintf(f, ",\"ph\":\"I\",\"s\":\"%c\",\"ts\":%.3f,\"pid\":%u,\"tid\":%u", ev.scope, ev.ts_us, ev.pid,
                     ev.tid);
        if (ev.args[0]) std::fprintf(f, ",\"args\":{%s}", ev.args);
        std::fputc('}', f);
      } else if (ev.kind == Kind::Counter) {
        std::fputs("{\"cat\":\"counter\",\"name\":", f);
        write_escaped(f, ev.name);
        std::fprintf(f, ",\"ph\":\"C\",\"ts\":%.3f,\"pid\":%u,\"args\":{", ev.ts_us, ev.pid);
        write_escaped(f, ev.args);
        std::fprintf(f, ":%.3f}}", ev.counter_val);
      } else if (ev.kind == Kind::FlowStart || ev.kind == Kind::FlowEnd) {
        std::fputs("{\"cat\":", f);
        write_escaped(f, ev.cat);
        std::fputs(",\"name\":", f);
        write_escaped(f, ev.name);
        std::fprintf(f, ",\"ph\":\"%c\",\"id\":%llu,\"ts\":%.3f,\"pid\":%u,\"tid\":%u%s}",
                     ev.kind == Kind::FlowStart ? 's' : 'f', static_cast<unsigned long long>(ev.flow_id), ev.ts_us,
                     ev.pid, ev.tid, ev.kind == Kind::FlowEnd ? ",\"bp\":\"e\"" : "");
      }
    }

    std::fprintf(f,
                 "\n],\"metadata\":{\"clock-domain\":\"LINUX_CLOCK_MONOTONIC\","
                 "\"events\":%zu,\"dropped\":%zu}}\n",
                 snap.size(), dropped);
    const bool io_err = std::ferror(f) != 0;
    const bool close_err = std::fclose(f) != 0;
    if (io_err || close_err) {
      std::fprintf(stderr, "chrome_trace: write failed for %s\n", path_.c_str());
      return false;
    }
    std::fprintf(stderr, "chrome_trace: wrote %zu events (%zu dropped) to %s\n", snap.size(), dropped, path_.c_str());
    return true;
  }

  void flush_impl(bool shutdown) {
    if (!enabled_) return;
    std::lock_guard flock(flush_mu_);
    if (shutdown) {
      std::lock_guard lock(mu_);
      if (events_.empty() || gen_ == flushed_gen_) return;
      if (write_file(events_, gpu_name_, max_worker_tid_, max_main_tid_, max_gpu_card_, dropped_)) {
        flushed_gen_ = gen_;
      }
      return;
    }
    std::vector<Event> snap;
    std::string gpu_name;
    uint32_t max_worker = 0;
    uint32_t max_main = 0;
    uint32_t max_gpu_card = 0;
    size_t dropped = 0;
    uint64_t snap_gen = 0;
    {
      std::lock_guard lock(mu_);
      if (events_.empty() || gen_ == flushed_gen_) return;
      snap = events_;
      gpu_name = gpu_name_;
      max_worker = max_worker_tid_;
      max_main = max_main_tid_;
      max_gpu_card = max_gpu_card_;
      dropped = dropped_;
      snap_gen = gen_;
    }
    if (write_file(snap, gpu_name, max_worker, max_main, max_gpu_card, dropped)) {
      std::lock_guard lock(mu_);
      if (flushed_gen_ < snap_gen) flushed_gen_ = snap_gen;
    }
  }

  std::chrono::steady_clock::time_point origin_;
  std::string path_;
  std::string gpu_name_;
  bool enabled_ = false;
  bool devtools_tracks_ = true;
  size_t max_events_ = 300000;
  size_t dropped_ = 0;
  uint32_t max_worker_tid_ = 0;
  uint32_t max_main_tid_ = 0;
  uint32_t max_gpu_card_ = 0;
  uint64_t gen_ = 0;
  uint64_t flushed_gen_ = 0;
  std::atomic<uint64_t> flow_seq_{1};
  std::mutex mu_;
  std::mutex flush_mu_;
  std::vector<Event> events_;
};

inline bool enabled() noexcept { return Recorder::instance().enabled(); }
inline double now_us() noexcept { return Recorder::instance().now_us(); }
inline uint64_t next_flow_id() noexcept { return Recorder::instance().next_flow_id(); }
// Distinct CPU submitter track ID per calling thread so concurrent replica engines do not collide on kTidMain.
inline uint32_t current_main_tid() noexcept {
  static std::atomic<uint32_t> seq{0};
  thread_local const uint32_t tid = [] {
    const uint32_t idx = seq.fetch_add(1, std::memory_order_relaxed);
    if (idx == 0) return kTidMain;
    return kTidMainBase + std::min<uint32_t>(idx, kTidWorkerBase - kTidMainBase - 1);
  }();
  return tid;
}
inline void set_gpu_name(std::string_view name) { Recorder::instance().set_gpu_name(name); }
inline void flush() { Recorder::instance().flush(); }

inline void complete(uint32_t pid, uint32_t tid, std::string_view cat, std::string_view name, double ts_us,
                     double dur_us, std::string_view args = {}) {
  if (!enabled() || !std::isfinite(ts_us) || !std::isfinite(dur_us)) return;
  Event ev;
  ev.kind = Kind::Complete;
  ev.pid = pid;
  ev.tid = tid;
  ev.ts_us = ts_us;
  ev.dur_us = dur_us;
  copy_str(ev.cat, sizeof(ev.cat), cat);
  copy_str(ev.name, sizeof(ev.name), name);
  copy_json_args(ev.args, sizeof(ev.args), args);
  Recorder::instance().record(ev);
}

inline void instant(uint32_t pid, uint32_t tid, std::string_view cat, std::string_view name, double ts_us,
                    char scope = 't', std::string_view args = {}) {
  if (!enabled() || !std::isfinite(ts_us)) return;
  Event ev;
  ev.kind = Kind::Instant;
  ev.pid = pid;
  ev.tid = tid;
  ev.ts_us = ts_us;
  ev.scope = scope;
  copy_str(ev.cat, sizeof(ev.cat), cat);
  copy_str(ev.name, sizeof(ev.name), name);
  copy_json_args(ev.args, sizeof(ev.args), args);
  Recorder::instance().record(ev);
}

inline void counter(uint32_t pid, std::string_view name, double ts_us, std::string_view key, double val) {
  if (!enabled() || !std::isfinite(ts_us) || !std::isfinite(val)) return;
  Event ev;
  ev.kind = Kind::Counter;
  ev.pid = pid;
  ev.ts_us = ts_us;
  ev.counter_val = val;
  copy_str(ev.name, sizeof(ev.name), name);
  copy_str(ev.args, sizeof(ev.args), key);
  Recorder::instance().record(ev);
}

inline void flow_start(uint64_t id, uint32_t pid, uint32_t tid, std::string_view cat, std::string_view name,
                       double ts_us) {
  if (!enabled() || !id || !std::isfinite(ts_us)) return;
  Event ev;
  ev.kind = Kind::FlowStart;
  ev.flow_id = id;
  ev.pid = pid;
  ev.tid = tid;
  ev.ts_us = ts_us;
  copy_str(ev.cat, sizeof(ev.cat), cat);
  copy_str(ev.name, sizeof(ev.name), name);
  Recorder::instance().record(ev);
}

inline void flow_end(uint64_t id, uint32_t pid, uint32_t tid, std::string_view cat, std::string_view name,
                     double ts_us) {
  if (!enabled() || !id || !std::isfinite(ts_us)) return;
  Event ev;
  ev.kind = Kind::FlowEnd;
  ev.flow_id = id;
  ev.pid = pid;
  ev.tid = tid;
  ev.ts_us = ts_us;
  copy_str(ev.cat, sizeof(ev.cat), cat);
  copy_str(ev.name, sizeof(ev.name), name);
  Recorder::instance().record(ev);
}

class ScopedSpan {
 public:
  ScopedSpan(uint32_t pid, uint32_t tid, std::string_view cat, std::string_view name,
             std::string_view args = {}) noexcept
      : active_(enabled()), pid_(pid), tid_(tid) {
    if (active_) {
      t0_ = now_us();
      copy_str(cat_, sizeof(cat_), cat);
      copy_str(name_, sizeof(name_), name);
      copy_json_args(args_, sizeof(args_), args);
    }
  }
  ~ScopedSpan() {
    if (!active_) return;
    const double t1 = now_us();
    complete(pid_, tid_, cat_, name_, t0_, std::max(0.0, t1 - t0_), args_);
  }
  ScopedSpan(const ScopedSpan&) = delete;
  ScopedSpan& operator=(const ScopedSpan&) = delete;

 private:
  bool active_ = false;
  uint32_t pid_ = 0;
  uint32_t tid_ = 0;
  double t0_ = 0.0;
  char cat_[24];
  char name_[64];
  char args_[128];
};

}  // namespace common::chrome_trace
