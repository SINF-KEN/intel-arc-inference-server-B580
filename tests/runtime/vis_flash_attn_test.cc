// vis_flash_attn_test - the vision towers' matrix-engine attention (vis_flash_attn) against its plain reference
// (vis_attn) on the card, on seeded random q, k, v; no model data. Both kernels run over the same qkv in the layout
// vis_qkv writes ([3][16][rows_total][HD] bf16, rows_total a multiple of 256), one launch a frame. Two arms: the Qwen
// tower's (HD = 72, vis_flash_attn against vis_attn) on frames of
//
//   56 x 90 = 5,040 patches     a 1,440 x 900 screenshot
//   68 x 120 = 8,160 patches    1,920 x 1,080
//   128 x 128 = 16,384 patches  the largest image at the default --vision-max-pixels (4,194,304): a surface 16,384
//                               rows high, the most the tower launches
//   8 x 12 = 96, 44 x 10 = 440  the oracle's small and tall cases
//   1,004 + 108 + 4             three frames in one buffer: lengths that are no multiple of a tile or a row block,
//                               and frames that do not start at row 0
//
// and Inkling's (HD = 64, vis_flash_attn_hd64 against vis_attn_hd64): one frame of the class token and the patches,
//
//   33, 73, 321                 8, 18 and 80 tokens (the oracle's small, tall and mid cases): 4k + 1 rows
//   5,185                       1,920 x 1,080, 1,296 tokens
//
// Every row of qkv past the last frame holds NaN or infinity (in the tower the rows past the image are uninitialised
// memory), so a kernel that reads one fails; in the three-frame case the rows around a frame are the other frames' real
// data, which a frame reading outside its own rows would mix into its result (check 1 catches it). The output rows and
// columns no frame owns hold a sentinel and must be untouched. Checks:
//
//   1. vis_flash_attn against its own algorithm computed here in double (the walk): keys 64 at a time (the kernel's
//      KT), the running maximum per tile, the softmax weights rounded to bf16 (rne) for P V while the row sums add
//      them unrounded, the output rounded to bf16. In bf16 ulps over the elements at least 1% of the largest
//      |reference|: at most kWalkUlp (4) at the worst element and kWalkMean (0.02) on average. An fp32 simulation of
//      the kernel is 99.75-100 % bit-equal to the walk on these inputs, at most 3 ulps apart, 0.001 on average.
//   2. Printed, not judged: vis_flash_attn and the walk against an fp32 attention computed here in double, and
//      against vis_attn (which keeps the weights fp32, 1 ulp from fp32). Rounding the weights to bf16, as torch's bf16
//      attention does, is itself 5-11 ulps from fp32 at the worst element and 0.22-0.27 on average on these peaked
//      softmaxes (the walk's own numbers below), so vis_flash_attn sits there too. Every head of the small frames;
//      heads 3 and 12 of the big ones.
//   3. determinism: a second run is bitwise the first.
//
// Prints the device time of one layer's attention for each of the two kernels on the 5,040, 8,160 and 16,384 frames
// (the tower runs it 27 times an image). Exit 77 (SKIP) without a card.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/vision/vision_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace {
using runtime::prefill::arg_val;
using runtime::prefill::PtrArg;
namespace kv = kernels::vision;

constexpr uint32_t kHeads = kv::kHeads;
constexpr int kWalkUlp = 4;
constexpr double kWalkMean = 0.02;
constexpr uint32_t kFlashKeys = 64;   // vis_flash_attn.cl's KT: the keys a tile of its walk
constexpr uint16_t kSentinel = 0xA5A5;

struct Case {
  const char* name;
  uint32_t head_dim;   // 72: the Qwen tower's kernels, 64: Inkling's
  std::vector<uint32_t> frames;
  bool timed;
};

uint32_t pad256(uint32_t v) { return (v + 255) / 256 * 256; }

struct Stats {
  int max_ulp = 0;
  double mean_ulp = 0;
  size_t exact = 0, n = 0, judged = 0;
};

// `got` against `ref`, the words of rows [seg0, seg0 + len) of the heads in `heads`
Stats compare(const std::vector<uint16_t>& got, const std::vector<uint16_t>& ref, uint32_t seg0, uint32_t len,
              const std::vector<uint32_t>& heads, uint32_t head_dim) {
  const uint32_t hidden = kHeads * head_dim;
  float top = 0;
  for (uint32_t r = seg0; r < seg0 + len; ++r)
    for (uint32_t h : heads)
      for (uint32_t d = 0; d < head_dim; ++d)
        top = std::max(top, std::fabs(common::bf16_to_f32(ref[size_t(r) * hidden + h * head_dim + d])));
  Stats s;
  for (uint32_t r = seg0; r < seg0 + len; ++r)
    for (uint32_t h : heads)
      for (uint32_t d = 0; d < head_dim; ++d) {
        const size_t i = size_t(r) * hidden + h * head_dim + d;
        ++s.n;
        s.exact += got[i] == ref[i];
        if (std::fabs(common::bf16_to_f32(ref[i])) < 0.01f * top) continue;
        const int u = ulps16(got[i], ref[i]);
        s.max_ulp = std::max(s.max_ulp, u);
        s.mean_ulp += u;
        ++s.judged;
      }
  s.mean_ulp /= double(std::max<size_t>(s.judged, 1));
  return s;
}

// softmax(q k^T / sqrt(head_dim)) v of one head of one frame in double, rounded to bf16, into rows seg0.. of `out`,
// and vis_flash_attn's walk of it (check 1) into `walk`
void exact_head(const std::vector<uint16_t>& qkv, uint32_t rows_total, uint32_t seg0, uint32_t len, uint32_t head,
                uint32_t head_dim, std::vector<uint16_t>& out, std::vector<uint16_t>& walk) {
  auto plane = [&](uint32_t which) { return &qkv[(size_t(which) * kHeads + head) * rows_total * head_dim]; };
  std::vector<float> q(size_t(len) * head_dim), k(q.size()), v(q.size());
  for (size_t i = 0; i < q.size(); ++i) {
    q[i] = common::bf16_to_f32(plane(0)[size_t(seg0) * head_dim + i]);
    k[i] = common::bf16_to_f32(plane(1)[size_t(seg0) * head_dim + i]);
    v[i] = common::bf16_to_f32(plane(2)[size_t(seg0) * head_dim + i]);
  }
  std::vector<double> s(len), acc(head_dim);
  for (uint32_t i = 0; i < len; ++i) {
    double top = -INFINITY;
    for (uint32_t j = 0; j < len; ++j) {
      double dot = 0;
      for (uint32_t d = 0; d < head_dim; ++d) dot += double(q[size_t(i) * head_dim + d]) * k[size_t(j) * head_dim + d];
      s[j] = dot / std::sqrt(double(head_dim));
      top = std::max(top, s[j]);
    }
    double sum = 0;
    std::fill(acc.begin(), acc.end(), 0.0);
    for (uint32_t j = 0; j < len; ++j) {
      const double p = std::exp(s[j] - top);
      sum += p;
      for (uint32_t d = 0; d < head_dim; ++d) acc[d] += p * v[size_t(j) * head_dim + d];
    }
    for (uint32_t d = 0; d < head_dim; ++d)
      out[size_t(seg0 + i) * kHeads * head_dim + head * head_dim + d] = common::f32_to_bf16(float(acc[d] / sum));
    // the walk: m the running maximum, each tile's weights against it, the earlier sums rescaled when it grows
    double m = -INFINITY, l = 0;
    std::fill(acc.begin(), acc.end(), 0.0);
    for (uint32_t t0 = 0; t0 < len; t0 += kFlashKeys) {
      const uint32_t t1 = std::min(len, t0 + kFlashKeys);
      const double mnew = std::max(m, *std::max_element(s.begin() + t0, s.begin() + t1));
      const double corr = std::exp(m - mnew);   // m = -inf on the first tile: 0
      l *= corr;
      for (double& a : acc) a *= corr;
      for (uint32_t j = t0; j < t1; ++j) {
        const float p = float(std::exp(s[j] - mnew));
        const double pb = common::bf16_to_f32(common::f32_to_bf16(p));
        l += p;
        for (uint32_t d = 0; d < head_dim; ++d) acc[d] += pb * v[size_t(j) * head_dim + d];
      }
      m = mnew;
    }
    for (uint32_t d = 0; d < head_dim; ++d)
      walk[size_t(seg0 + i) * kHeads * head_dim + head * head_dim + d] = common::f32_to_bf16(float(acc[d] / l));
  }
}
}  // namespace

int main() {
  uint32_t gpus = 0;
  try {
    gpus = l0::Context::gpu_count();
  } catch (const std::exception&) {   // no Level Zero driver at all
  }
  if (gpus == 0) {
    std::printf("SKIP: no Level Zero GPU\n");
    return 77;
  }
  l0::Context ctx(0);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  l0::CmdList io = l0::CmdList::immediate(ctx);

  const std::vector<Case> cases = {{"8 x 12", 72, {96}, false},
                                   {"44 x 10", 72, {440}, false},
                                   {"1004 + 108 + 4", 72, {1004, 108, 4}, false},
                                   {"56 x 90", 72, {5040}, true},
                                   {"68 x 120", 72, {8160}, true},
                                   {"128 x 128", 72, {16384}, true},
                                   {"Inkling 8 tokens", 64, {33}, false},
                                   {"Inkling 18 tokens", 64, {73}, false},
                                   {"Inkling 80 tokens", 64, {321}, false},
                                   {"Inkling 1,296 tokens", 64, {5185}, true}};
  const uint16_t nan_words[4] = {0x7FC0, 0xFFC1, 0x7F80, 0xFF80};   // quiet NaN, NaN, +inf, -inf
  bool ok = true;
  for (const Case& c : cases) {
    const uint32_t hd = c.head_dim, hidden = kHeads * hd;
    const bool inkling = hd == 64;
    const char* plain_name = inkling ? "vis_attn_hd64" : "vis_attn";
    const char* plain_entry = inkling ? "vis_attn_hd" : "vis_attn";
    const char* flash_name = inkling ? "vis_flash_attn_hd64" : "vis_flash_attn";
    const float scale_log2 = float(1.0 / std::sqrt(double(hd)) * 1.4426950408889634);
    uint32_t n = 0;
    for (uint32_t f : c.frames) n += f;
    const uint32_t rows_total = pad256(n);
    std::printf("%s: %zu frame(s), %u rows, rows_total %u\n", c.name, c.frames.size(), n, rows_total);

    std::vector<uint16_t> qkv(size_t(3) * kHeads * rows_total * hd);
    for (size_t i = 0; i < qkv.size(); ++i) qkv[i] = nan_words[(i / hd) % 4];
    {
      std::mt19937 rng(uint32_t(0x5EED + n));
      std::normal_distribution<float> nq(0.0f, 1.5f), nv(0.0f, 1.0f);   // scores of sigma 2.25: a peaked softmax
      for (uint32_t p = 0; p < 3 * kHeads; ++p)
        for (size_t i = 0; i < size_t(n) * hd; ++i)
          qkv[size_t(p) * rows_total * hd + i] = common::f32_to_bf16(p < 2 * kHeads ? nq(rng) : nv(rng));
    }
    const size_t out_bytes = size_t(rows_total) * hidden * 2;
    l0::Mem dq(ctx, l0::MemKind::Device, qkv.size() * 2), plain(ctx, l0::MemKind::Device, out_bytes),
        flash(ctx, l0::MemKind::Device, out_bytes);
    io.copy(dq.ptr(), qkv.data(), qkv.size() * 2);
    const std::vector<uint16_t> sentinels(size_t(rows_total) * hidden, kSentinel);
    auto reset = [&] {
      io.copy(plain.ptr(), sentinels.data(), sentinels.size() * 2);
      io.copy(flash.ptr(), sentinels.data(), sentinels.size() * 2);
    };
    // one launch a frame of binary `name` (entry `entry`; its grid: `rows` queries a work-group) into `out`
    auto run = [&](const char* name, const char* entry, unsigned rows, const l0::Mem& out) {
      uint32_t seg0 = 0;
      for (uint32_t f : c.frames) {
        cx.launch(kc(name, entry), (f + rows - 1) / rows, kHeads, 1,
                  {PtrArg(dq.ptr()), PtrArg(out.ptr()), arg_val(seg0), arg_val(f), arg_val(rows_total),
                   arg_val(scale_log2)});
        seg0 += f;
      }
    };
    auto run_plain = [&] { run(plain_name, plain_entry, kv::kAttnQueries, plain); };
    auto run_flash = [&] { run(flash_name, "vis_flash_attn", kv::kFlashQueries, flash); };
    reset();
    run_plain();
    run_flash();
    cx.wait();
    std::vector<uint16_t> ref(sentinels.size()), got(sentinels.size()), again(sentinels.size());
    io.copy(ref.data(), plain.ptr(), ref.size() * 2);
    io.copy(got.data(), flash.ptr(), got.size() * 2);

    // rows no frame owns are untouched
    bool untouched = true;
    for (size_t r = n; r < rows_total; ++r)
      for (uint32_t col = 0; col < hidden; ++col) untouched &= got[r * hidden + col] == kSentinel;
    std::printf("  rows past the frames untouched: %s\n", untouched ? "yes" : "**NO**");
    ok &= untouched;

    std::vector<uint32_t> all(kHeads), some = {3, 12};
    for (uint32_t h = 0; h < kHeads; ++h) all[h] = h;
    std::vector<uint16_t> exact(sentinels.size(), kSentinel), walk(sentinels.size(), kSentinel);
    uint32_t seg0 = 0;
    for (uint32_t f : c.frames) {
      const std::vector<uint32_t>& heads = f <= 1100 ? all : some;
      for (uint32_t h : heads) exact_head(qkv, rows_total, seg0, f, h, hd, exact, walk);
      const Stats vs_walk = compare(got, walk, seg0, f, heads, hd), vs_ref = compare(got, ref, seg0, f, all, hd),
                  vs_exact = compare(got, exact, seg0, f, heads, hd),
                  walk_exact = compare(walk, exact, seg0, f, heads, hd),
                  plain_exact = compare(ref, exact, seg0, f, heads, hd);
      const bool good = vs_walk.max_ulp <= kWalkUlp && vs_walk.mean_ulp <= kWalkMean;
      std::printf("  frame %u at %u over %zu head(s): vs the walk max %d mean %.3f ulp (%.2f%% bit-equal)  %s\n"
                  "    vs fp32 max %d mean %.3f (the walk: max %d mean %.3f; %s: max %d) | vs %s max %d mean %.3f\n",
                  f, seg0, heads.size(), vs_walk.max_ulp, vs_walk.mean_ulp,
                  100.0 * double(vs_walk.exact) / double(vs_walk.n), good ? "ok" : "**OUTSIDE THE BARS**",
                  vs_exact.max_ulp, vs_exact.mean_ulp, walk_exact.max_ulp, walk_exact.mean_ulp, plain_name,
                  plain_exact.max_ulp, plain_name, vs_ref.max_ulp, vs_ref.mean_ulp);
      ok &= good;
      seg0 += f;
    }

    reset();
    run_flash();
    cx.wait();
    io.copy(again.data(), flash.ptr(), again.size() * 2);
    const bool same = std::memcmp(got.data(), again.data(), got.size() * 2) == 0;
    std::printf("  second run bitwise the first: %s\n", same ? "yes" : "**NO**");
    ok &= same;

    if (c.timed) {
      auto time_ms = [&](auto&& run) {
        run();
        cx.wait();
        double best = 1e30, sum = 0;
        for (int i = 0; i < 5; ++i) {
          const auto t0 = std::chrono::steady_clock::now();
          run();
          cx.wait();
          const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
          best = std::min(best, ms);
          sum += ms;
        }
        return std::make_pair(best, sum / 5);
      };
      const auto tp = time_ms(run_plain), tf = time_ms(run_flash);
      std::printf("  one layer's attention, host-timed launch to wait, best / mean of 5: %s %.2f / %.2f ms, "
                  "%s %.2f / %.2f ms, %.1fx\n",
                  plain_name, tp.first, tp.second, flash_name, tf.first, tf.second, tp.first / tf.first);
    }
  }
  std::printf("%s\n", ok ? "PASS" : "FAIL");
  return ok ? 0 : 1;
}
