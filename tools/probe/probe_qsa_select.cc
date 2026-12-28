// probe_qsa_select - Qwen3.8-Flash-Next's prompt-pass QSA select (q4_qsa.cl q4_qsa_select at M rows a chunk): the
// production binary against builds with other defines (tools/probe/CMakeLists.txt PSEL_ARMS), on synthetic score rows
// at a chunk's depths. A score is the indexer's form, ((relu(a0) + relu(a1)) + relu(a2) + relu(a3)) / sqrt(128) with
// a_h normal; `--zeros F` makes a fraction F of the keys score +0 (every head negative). Gate before any time: every
// arm's lists (count and positions) and diag equal production's on every row as raw words. Timing: one launch a
// sample, `rounds` rounds over the arms in a rotating order after a warm-up of each; medians.
//
//   probe_qsa_select [--M 8192] [--pos 24576] [--max-len 65792] [--zeros 0,0.5] [--rounds 9]
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <random>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace {

using runtime::prefill::arg_val;
using runtime::prefill::PtrArg;
constexpr uint32_t kListRow = 2064;
// tools/probe/CMakeLists.txt PSEL_ARMS, in its order
const char* const kArms[] = {"w1024", "w512"};

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
std::vector<double> split_d(const std::string& s) {
  std::vector<double> v;
  std::stringstream ss(s);
  std::string t;
  while (std::getline(ss, t, ',')) if (!t.empty()) v.push_back(std::atof(t.c_str()));
  return v;
}
void upload(l0::Context& ctx, void* dst, const void* src, size_t bytes) {
  l0::CmdList c = l0::CmdList::immediate(ctx);
  c.copy(dst, src, bytes);
}
void download(l0::Context& ctx, void* dst, const void* src, size_t bytes) {
  l0::CmdList c = l0::CmdList::immediate(ctx);
  c.copy(dst, src, bytes);
}

int run(uint32_t M, uint32_t pos, uint32_t max_len, double zeros, int rounds) {
  l0::Context ctx(0);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  const uint32_t stride = max_len / 4;
  if ((pos + M) / 4 > stride) throw std::runtime_error("pos + M past max_len");
  std::printf("# probe_qsa_select: M %u rows at positions %u..%u (blocks %u..%u), stride %u, zeros %.2f, device %s\n", M,
              pos, pos + M - 1, (pos + 1) / 4, (pos + M) / 4, stride, zeros, ctx.name().c_str());
  std::mt19937 rng(7);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::uniform_real_distribution<float> u(0.0f, 1.0f);
  std::vector<float> sc(size_t(M) * stride, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    const uint32_t n = (pos + m + 1) / 4;
    for (uint32_t b = 0; b < n; ++b) {
      float r = 0.0f;
      if (u(rng) >= zeros)
        for (int h = 0; h < 4; ++h) r = r + std::max(nd(rng) * 3.0f, 0.0f);
      sc[size_t(m) * stride + b] = r / std::sqrt(128.0f);
    }
  }
  l0::Mem scores(ctx, l0::MemKind::Device, sc.size() * 4), lists(ctx, l0::MemKind::Device, size_t(M) * kListRow * 4),
      diag(ctx, l0::MemKind::Device, size_t(M) * 8), ctrl(ctx, l0::MemKind::Device, 64 * 4), ts(ctx, l0::MemKind::Host, 64);
  upload(ctx, scores.ptr(), sc.data(), sc.size() * 4);
  std::vector<uint32_t> c(64, 0u);
  c[0] = pos;
  c[1] = M;
  upload(ctx, ctrl.ptr(), c.data(), c.size() * 4);
  uint64_t* stamp = ts.as<uint64_t>();

  struct Built {
    std::string tag;
    l0::Kernel* k;
  };
  std::vector<Built> arms = {{"prod", &kc(kernels::qwen4exp::pf_qsa_variant(M), "q4_qsa_select")}};
  for (const char* t : kArms) {
    try {
      arms.push_back({t, &kc(std::string("psel_") + t + "_M" + std::to_string(M), "q4_qsa_select")});
    } catch (const std::exception& e) {
      std::printf("# %s: not built (%s), skipped\n", t, e.what());
    }
  }
  auto launch = [&](const Built& b) {
    cx.launch(*b.k, 1, M, 1, {PtrArg(ctrl.ptr()), PtrArg(scores.ptr()), arg_val(stride), PtrArg(lists.ptr()), PtrArg(diag.ptr())});
  };
  std::vector<uint32_t> l0v(size_t(M) * kListRow), l1(l0v.size()), d0(size_t(M) * 2), d1(d0.size());
  std::vector<bool> ok(arms.size(), true);
  for (size_t i = 0; i < arms.size(); ++i) {
    std::vector<uint32_t> poison(l0v.size(), 0xA5A5A5A5u);
    upload(ctx, lists.ptr(), poison.data(), poison.size() * 4);
    launch(arms[i]);
    cx.wait();
    download(ctx, (i ? l1 : l0v).data(), lists.ptr(), l0v.size() * 4);
    download(ctx, (i ? d1 : d0).data(), diag.ptr(), d0.size() * 4);
    if (!i) continue;
    size_t bad = 0;
    for (uint32_t m = 0; m < M; ++m) {
      const uint32_t* a = l0v.data() + size_t(m) * kListRow;
      const uint32_t* b = l1.data() + size_t(m) * kListRow;
      bool same = a[2052] == b[2052] && std::equal(a, a + std::min(a[2052], 2052u), b) && d0[2 * m] == d1[2 * m] &&
                  d0[2 * m + 1] == d1[2 * m + 1];
      bad += !same;
    }
    std::printf("| check | %s | %zu of %u rows differ |\n", arms[i].tag.c_str(), bad, M);
    ok[i] = bad == 0;
  }
  auto timed = [&](const Built& b) {
    cx.timestamp(stamp);
    launch(b);
    cx.timestamp(stamp + 1);
    cx.wait();
    return cx.timestamp_ms(stamp[0], stamp[1]);
  };
  for (const Built& b : arms) timed(b);
  std::vector<std::vector<double>> ms(arms.size());
  for (int r = 0; r < rounds; ++r)
    for (size_t j = 0; j < arms.size(); ++j) {
      const size_t i = (j + size_t(r)) % arms.size();
      if (ok[i]) ms[i].push_back(timed(arms[i]));
    }
  std::printf("| arm | ms a launch | x prod |\n|---|---:|---:|\n");
  const double base = median(ms[0]);
  for (size_t i = 0; i < arms.size(); ++i)
    if (ok[i]) std::printf("| %s | %.3f | %.3f |\n", arms[i].tag.c_str(), median(ms[i]), median(ms[i]) / base);
  std::fflush(stdout);
  return std::all_of(ok.begin(), ok.end(), [](bool b) { return b; }) ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  try {
    uint32_t M = 8192, pos = 24576, max_len = 65792;
    std::string zs = "0,0.5";
    int rounds = 9;
    for (int i = 1; i < argc; ++i) {
      const std::string a = argv[i];
      if (a == "--M" && i + 1 < argc) M = uint32_t(std::atoi(argv[++i]));
      else if (a == "--pos" && i + 1 < argc) pos = uint32_t(std::atoi(argv[++i]));
      else if (a == "--max-len" && i + 1 < argc) max_len = uint32_t(std::atoi(argv[++i]));
      else if (a == "--zeros" && i + 1 < argc) zs = argv[++i];
      else if (a == "--rounds" && i + 1 < argc) rounds = std::max(1, std::atoi(argv[++i]));
      else {
        std::fprintf(stderr, "usage: probe_qsa_select [--M 8192] [--pos 24576] [--max-len 65792] [--zeros 0,0.5] "
                             "[--rounds 9]\n");
        return 2;
      }
    }
    int rc = 0;
    for (double z : split_d(zs)) rc |= run(M, pos, max_len, z, rounds);
    return rc;
  } catch (const std::exception& e) {
    std::fprintf(stderr, "probe_qsa_select FAILED: %s\n", e.what());
    return 2;
  }
}
