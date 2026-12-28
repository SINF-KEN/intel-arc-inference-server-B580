#include "runtime/prefill/profile.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <mutex>
#include <print>
#include <string>
#include <utility>
#include <vector>

namespace runtime::prefill {
namespace {

using Clock = std::chrono::steady_clock;
constexpr uint32_t kN = uint32_t(Phase::kCount);

const char* const kName[kN] = {
    "norm",       "dequant",     "gemm",        "slab_dequant", "slab_gemm", "i8_quant",
    "i8_requant", "i8_gemm",     "ab_proj",     "gdn_seed",
    "gdn_conv",   "gdn_l2norm",  "gdn_gate",    "gdn_A",       "gdn_solve", "gdn_wu",
    "gdn_A2",     "gdn_scan",    "gdn_head",    "silu",        "attn_prep", "attn_QK^T",
    "attn_softmax", "attn_PV",   "attn_gate",   "attn_flash", "head",
    "moe_route",  "moe_sort",    "moe_gather",  "moe_weights", "moe_gemm",  "moe_combine",
    "mtp_kv",     "draft_proj",  "setup"};

struct Acc {
  double ms[kN] = {};
  size_t waits[kN] = {};
  Context::LaunchMetrics launch[kN] = {};
  // B70_PREFILL_PROFILE=2: (phase, entry) -> (launches, device ms).
  std::map<std::pair<uint32_t, std::string>, std::pair<size_t, double>> trace;
};
Acc g_acc;
// two engines (--parallel replica) may prefill at once; the accumulators are guarded
// (only when B70_PREFILL_PROFILE=1 - the unprofiled path never takes it).
std::mutex g_acc_mu;

}  // namespace

bool profile_enabled() {
  static const bool on = [] {
    const char* v = std::getenv("B70_PREFILL_PROFILE");
    return v != nullptr && (std::strcmp(v, "1") == 0 || std::strcmp(v, "2") == 0 || std::strcmp(v, "3") == 0);
  }();
  return on;
}

void timed_wait(Context& cx, Phase p) {
  if (!profile_enabled()) {
    cx.wait();
    return;
  }
  const Clock::time_point t0 = Clock::now();
  cx.wait();
  const uint32_t i = uint32_t(p);
  const double ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  std::lock_guard<std::mutex> lock(g_acc_mu);
  g_acc.ms[i] += ms;
  ++g_acc.waits[i];
  const auto metrics = cx.take_launch_metrics();
  g_acc.launch[i].gpu_ms += metrics.gpu_ms;
  g_acc.launch[i].host_submit_ms += metrics.host_submit_ms;
  g_acc.launch[i].launches += metrics.launches;
  for (const auto& [name, gms] : metrics.each) {
    auto& t = g_acc.trace[{i, name}];
    ++t.first;
    t.second += gms;
  }
}

void profile_wait(Context& cx, Phase p) {
  if (!profile_enabled() || !cx.phase_waits()) return;
  timed_wait(cx, p);
}

void profile_reset() {
  std::lock_guard<std::mutex> lock(g_acc_mu);
  g_acc = Acc{};
}

void profile_report(const char* label, double wall_ms) {
  if (!profile_enabled()) return;
  std::lock_guard<std::mutex> lock(g_acc_mu);
  double total = 0;
  size_t waits = 0;
  Context::LaunchMetrics launch;
  for (uint32_t i = 0; i < kN; ++i) {
    total += g_acc.ms[i];
    waits += g_acc.waits[i];
    launch.gpu_ms += g_acc.launch[i].gpu_ms;
    launch.host_submit_ms += g_acc.launch[i].host_submit_ms;
    launch.launches += g_acc.launch[i].launches;
  }
  std::print(stderr,
             "\nprefill phase attribution -- {} (INSTRUMENTED: timestamp events and phase waits)\n"
             "  phase          wait_ms   L0_gpu_ms  L0_submit_ms   waits  L0_launches\n",
             label);
  for (uint32_t i = 0; i < kN; ++i)
    std::print(stderr, "  {:<13} {:8.1f}   {:9.1f}   {:11.1f}  {:6d}  {:11d}\n", kName[i],
               g_acc.ms[i], g_acc.launch[i].gpu_ms, g_acc.launch[i].host_submit_ms,
               g_acc.waits[i], g_acc.launch[i].launches);
  std::print(stderr, "  {:<13} {:8.1f}   {:9.1f}   {:11.1f}  {:6d}  {:11d}\n", "TOTAL",
             total, launch.gpu_ms, launch.host_submit_ms, waits, launch.launches);
  if (wall_ms > 0.0)
    std::print(stderr, "  instrumented prefill call wall: {:.1f} ms (includes setup and host work)\n",
               wall_ms);
  if (!g_acc.trace.empty()) {
    std::print(stderr, "  per-launch trace (B70_PREFILL_PROFILE=2): phase, entry, launches, L0_gpu_ms\n");
    for (const auto& [key, t] : g_acc.trace)
      std::print(stderr, "    {:<13} {:<36} {:8d} {:10.2f}\n", kName[key.first], key.second.c_str(), t.first,
                 t.second);
  }
  std::print(stderr,
             "  wait_ms is residual host synchronization time, not phase execution time.\n"
             "  L0_gpu_ms is kernel timestamp duration.\n"
             "  L0_submit_ms covers Context::launch, including event creation on first use.\n"
             "  GPU and host columns overlap: do not add them. Timestamp reads and other\n"
             "  host work are included only in call wall. Compare an independent unprofiled\n"
             "  run to measure instrumentation overhead. This table is diagnostic only.\n");
}

void profile_report_tp(Context& card0, Context& card1, size_t ids, double wall_ms) {
  std::array<Context::LaunchMetrics, 2> m{card0.take_launch_metrics(), card1.take_launch_metrics()};
  std::print(stderr, "tp prompt profile: {} ids in {:.1f} ms; card 0 kernels {:.1f} ms in {} launches (busy {:.1f} %), "
             "card 1 {:.1f} ms in {} launches (busy {:.1f} %)\n", ids, wall_ms, m[0].gpu_ms, m[0].launches,
             100.0 * m[0].gpu_ms / wall_ms, m[1].gpu_ms, m[1].launches, 100.0 * m[1].gpu_ms / wall_ms);
  if (m[0].each.empty()) return;
  std::map<std::string, std::array<std::pair<size_t, double>, 2>> by;
  for (uint32_t r = 0; r < 2; ++r)
    for (const auto& [name, ms] : m[r].each) {
      auto& e = by[name][r];
      ++e.first;
      e.second += ms;
    }
  std::vector<std::pair<std::string, std::array<std::pair<size_t, double>, 2>>> rows(by.begin(), by.end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    return a.second[0].second + a.second[1].second > b.second[0].second + b.second[1].second;
  });
  // the gaps: a card's idle between one launch's end and the next one's start, charged to the launch that waited (the
  // expert GEMM after a host experts' copy, the kernel after the other card's rows, ...); a gap across a timer wrap or
  // an overlap counts 0. Launches of a group run side by side: a gap starts where the last of those before it ended
  std::array<std::map<std::string, double>, 2> gap;
  std::array<double, 2> gaps{};
  for (uint32_t r = 0; r < 2; ++r) {
    double until = m[r].span.empty() ? 0.0 : m[r].span[0].second;
    for (size_t i = 1; i < m[r].span.size(); ++i) {
      const double g = m[r].span[i].first - until;
      until = g < -wall_ms ? m[r].span[i].second : std::max(until, m[r].span[i].second);   // the timer wrapped: from here
      if (g <= 0 || g > wall_ms) continue;
      gap[r][m[r].each[i].first] += g;
      gaps[r] += g;
    }
  }
  std::print(stderr, "  card 0 ms  share  launches   idle before | card 1 ms  share  launches   idle before | kernel "
             "(idle between launches: card 0 {:.1f} ms, card 1 {:.1f} ms)\n", gaps[0], gaps[1]);
  for (const auto& [name, e] : rows)
    std::print(stderr, "  {:9.1f} {:5.1f} % {:8} {:9.1f} ms | {:9.1f} {:5.1f} % {:8} {:9.1f} ms | {}\n", e[0].second,
               100.0 * e[0].second / wall_ms, e[0].first, gap[0][name], e[1].second, 100.0 * e[1].second / wall_ms,
               e[1].first, gap[1][name], name);
}

}  // namespace runtime::prefill
