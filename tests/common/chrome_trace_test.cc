#include <cmath>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <limits>
#include <print>
#include <stdexcept>
#include <string>
#include <sys/wait.h>
#include <unistd.h>

#include "common/chrome_trace.h"
#include "common/json.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

std::string read_all(const std::string& path) {
  std::ifstream in(path);
  check(bool(in), "trace file must exist and be readable");
  return std::string((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());
}

}  // namespace

int main() {
  const std::string base =
      (std::filesystem::temp_directory_path() / ("b70_chrome_trace_test_" + std::to_string(::getpid()))).string();
  const std::string shutdown_path = base + "_shutdown.json";
  const std::string path = base + "_main.json";
  std::error_code ec;
  std::filesystem::remove(shutdown_path, ec);
  std::filesystem::remove(path, ec);

  // Verify automatic shutdown flush in a child process before initializing the parent singleton.
  const pid_t pid = ::fork();
  check(pid >= 0, "fork failed");
  if (pid == 0) {
    ::setenv("B70_CHROME_TRACE", shutdown_path.c_str(), 1);
    ::unsetenv("B70_CHROME_TRACE_MAX_EVENTS");
    ::unsetenv("B70_CHROME_TRACE_DEVTOOLS");
    if (!common::chrome_trace::enabled()) std::exit(2);
    common::chrome_trace::complete(common::chrome_trace::kPidGpu, common::chrome_trace::kTidGpuCompute, "decode",
                                   "shutdown_span", 10.0, 5.0, "\"step\":1");
    // Deliberately omit flush() so ~Recorder() performs the write at exit.
    return 0;
  }
  int status = 0;
  check(::waitpid(pid, &status, 0) == pid && WIFEXITED(status) && WEXITSTATUS(status) == 0,
        "shutdown child process failed");
  {
    const common::json::Value doc = common::json::parse(read_all(shutdown_path));
    const common::json::Value* evs = doc.find("traceEvents");
    check(evs && evs->is_array(), "shutdown trace must contain traceEvents array");
    bool saw_shutdown = false;
    for (const auto& e : evs->arr()) {
      const auto* name = e.find("name");
      const auto* ph = e.find("ph");
      if (name && ph && name->is_string() && ph->is_string() && name->str() == "shutdown_span" && ph->str() == "X")
        saw_shutdown = true;
    }
    check(saw_shutdown, "shutdown destructor must flush buffered events");
    std::filesystem::remove(shutdown_path, ec);
  }

  ::setenv("B70_CHROME_TRACE", path.c_str(), 1);
  ::unsetenv("B70_CHROME_TRACE_MAX_EVENTS");
  ::unsetenv("B70_CHROME_TRACE_DEVTOOLS");
  check(common::chrome_trace::enabled(), "tracer must enable when B70_CHROME_TRACE is set");
  common::chrome_trace::set_gpu_name("Test GPU");

  const uint64_t fid = common::chrome_trace::next_flow_id();
  {
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "step",
                                        "unit_step", "\"rows\":4");
    const double t = common::chrome_trace::now_us();
    common::chrome_trace::flow_start(fid, common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "handoff",
                                     "cpu_to_gpu", t);
    common::chrome_trace::complete(common::chrome_trace::kPidGpu, common::chrome_trace::kTidGpuCompute, "linear",
                                   "test_kernel", t + 10.0, 25.0, "\"grid\":\"64x1x1\"");
    common::chrome_trace::complete(common::chrome_trace::kPidGpu, common::chrome_trace::gpu_compute_tid(1), "linear",
                                   "test_card1", t + 12.0, 20.0, std::string(200, 'x'));
    common::chrome_trace::flow_end(fid, common::chrome_trace::kPidGpu, common::chrome_trace::kTidGpuCompute, "handoff",
                                   "cpu_to_gpu", t + 10.0);
    common::chrome_trace::counter(common::chrome_trace::kPidCpu, "Instant tok/s", t + 35.0, "tok\"s\\rate", 75.5);
    // Non-finite events must be dropped so JSON output stays strictly valid.
    common::chrome_trace::counter(common::chrome_trace::kPidCpu, "Bad counter", t + 36.0, "bad",
                                  std::numeric_limits<double>::quiet_NaN());
  }
  common::chrome_trace::flush();
  const std::string raw = read_all(path);
  // Remove after flush; a second flush with no new events must be a no-op (not recreate the file).
  std::filesystem::remove(path, ec);
  common::chrome_trace::flush();
  check(!std::filesystem::exists(path), "idempotent flush must not rewrite when no new events were recorded");

  const common::json::Value doc = common::json::parse(raw);
  check(doc.is_object(), "trace root must be a JSON object");
  const common::json::Value* evs = doc.find("traceEvents");
  check(evs && evs->is_array(), "traceEvents must be a JSON array");

  bool saw_browser_start = false, saw_gpu_span = false, saw_card1 = false, saw_card1_meta = false, saw_cpu_span = false;
  bool saw_flow_s = false, saw_flow_f = false, saw_counter = false, saw_bad_counter = false, saw_devtools_track = false;
  const auto& arr = evs->arr();
  for (const auto& e : arr) {
    const auto* name = e.find("name");
    const auto* ph = e.find("ph");
    const auto* cat = e.find("cat");
    if (!name || !ph || !name->is_string() || !ph->is_string()) continue;
    const std::string& ns = name->str();
    const std::string& ps = ph->str();
    if (ns == "TracingStartedInBrowser") saw_browser_start = true;
    if (ns == "test_kernel" && ps == "X") saw_gpu_span = true;
    if (ns == "test_card1" && ps == "X") {
      saw_card1 = true;
      check(e.find("args") == nullptr, "oversized raw JSON args must be omitted intact rather than truncated");
    }
    if (ns == "thread_name" && ps == "M") {
      const auto* args = e.find("args");
      const auto* tname = args && args->is_object() ? args->find("name") : nullptr;
      if (tname && tname->is_string() && tname->str() == "GPU 1 Compute") saw_card1_meta = true;
    }
    if (ns == "unit_step" && ps == "X") saw_cpu_span = true;
    if (ns == "cpu_to_gpu" && ps == "s") saw_flow_s = true;
    if (ns == "cpu_to_gpu" && ps == "f") saw_flow_f = true;
    if (ns == "Instant tok/s" && ps == "C") saw_counter = true;
    if (ns == "Bad counter") saw_bad_counter = true;
    if (cat && cat->is_string() && cat->str() == "blink.user_timing" && ns == "test_kernel")
      saw_devtools_track = true;
  }
  check(saw_browser_start, "missing Chrome DevTools TracingStartedInBrowser metadata");
  check(saw_gpu_span && saw_card1 && saw_card1_meta, "missing multi-card GPU spans or metadata");
  check(saw_cpu_span, "missing CPU complete span");
  check(saw_flow_s && saw_flow_f, "missing flow start/end events");
  check(saw_counter && !saw_bad_counter, "counter escaping or NaN rejection failed");
  check(saw_devtools_track, "missing Chrome DevTools extensibility track entry");

  std::print("PASS chrome_trace_test ({} events verified)\n", arr.size());
  return 0;
}
