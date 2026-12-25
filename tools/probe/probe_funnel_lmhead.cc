// Live Intel Arc B580 + CPU probe for the 2-stage Lloyd-Max Funnel lm_head
// (gemv_q2_funnel.cl on GPU + AVX-512 Stage-2 exact INT8 rescore on CPU) vs full INT8 gemv_i8w.cl.
// Runs sequentially so peak VRAM stays <= ~550 MB even alongside another loaded model.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "cpu/cpu_pick.h"
#include "cpu/expert_int4.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/lm_head_funnel.h"
#include "loader/lm_head_int8.h"

namespace {
using Clock = std::chrono::steady_clock;
double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
}  // namespace

int main(int argc, char** argv) {
  constexpr uint32_t K = 2048, N = 248320, kTopK = 512;
  uint32_t reps = 20;
  for (int i = 1; i < argc; ++i)
    if (!std::strcmp(argv[i], "--reps") && i + 1 < argc) reps = unsigned(std::atoi(argv[++i]));

  l0::Context ctx(0);
  l0::Queue q(ctx);
  l0::Fence f(q);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  cpu::Pool pool(cpu::physical_cores(), cpu::pick_cpus(100));

  std::printf("device: %s | CPU: %u cores (%s)\n", ctx.name().c_str(), pool.threads(),
              cpu::isa_name(cpu::best_isa()));
  std::printf("shape: N=%u K=%u | INT8 VRAM=%.1f MB | Q2 Funnel VRAM=%.1f MB (saves %.1f MB = +%u Qwen4 experts)\n",
              N, K, loader::lm_head_int8_bytes(K, N) / 1e6, loader::funnel_q2_vram_bytes(K, N) / 1e6,
              (loader::lm_head_int8_bytes(K, N) - loader::funnel_q2_vram_bytes(K, N)) / 1e6,
              unsigned((loader::lm_head_int8_bytes(K, N) - loader::funnel_q2_vram_bytes(K, N)) / 1671168u));

  // Build synthetic realistic INT8 weights (Gaussian + sparse rows) and 8 peaked hidden vectors.
  std::vector<int8_t> h_i8(size_t(N) * K);
  std::vector<float> h_s8(N);
  {
    uint64_t st = 0x9E3779B97F4A7C15ULL;
    for (size_t i = 0; i < h_i8.size(); ++i) {
      st = st * 6364136223846793005ULL + 1442695040888963407ULL;
      h_i8[i] = int8_t(int((st >> 56) & 0x7Fu) - 64);
    }
    for (uint32_t n = 0; n < N; ++n) h_s8[n] = 0.001f + 0.0005f * float(n & 7u);
  }
  std::vector<uint16_t> h_x(size_t(8) * K);
  for (uint32_t m = 0; m < 8; ++m) {
    const uint32_t target = (m * 31337u + 1009u) % N;
    for (uint32_t k = 0; k < K; ++k) {
      const float v = float(h_i8[size_t(target) * K + k]) * 0.02f;
      h_x[size_t(m) * K + k] = common::f32_to_bf16(v);
    }
  }

  // 1) Measure full INT8 gemv_i8w (509.6 MB VRAM) for M = 1, 4, 8, then free VRAM before Stage 1.
  {
    std::vector<int8_t> h_i8_tiled(size_t(N) * K);
    for (uint32_t n = 0; n < N; ++n)
      for (uint32_t k = 0; k < K; ++k)
        h_i8_tiled[loader::int8_tiled_index(K, N, k, n)] = h_i8[size_t(n) * K + k];
    l0::Mem d_w(ctx, l0::MemKind::Device, h_i8_tiled.size());
    l0::Mem d_s(ctx, l0::MemKind::Device, h_s8.size() * 4);
    l0::Mem d_x(ctx, l0::MemKind::Device, h_x.size() * 2);
    l0::Mem d_out(ctx, l0::MemKind::Device, size_t(8) * N * 4);
    imm.copy(d_w.ptr(), h_i8_tiled.data(), h_i8_tiled.size());
    imm.copy(d_s.ptr(), h_s8.data(), h_s8.size() * 4);
    imm.copy(d_x.ptr(), h_x.data(), h_x.size() * 2);
    imm.host_synchronize();
    for (uint32_t M : {1u, 4u, 8u}) {
      const std::string v = "probe_i8w_M" + std::to_string(M) + "_K2048_N248320";
      l0::Module mod(ctx, kernels::path(v));
      l0::Kernel kern(mod, "gemv_i8w");
      kern.group_size(64);
      kern.arg_ptr(0, d_w.ptr());
      kern.arg_ptr(1, d_s.ptr());
      kern.arg_ptr(2, d_x.ptr());
      kern.arg_ptr(3, d_out.ptr());
      l0::CmdList list = l0::CmdList::regular(ctx);
      list.launch(kern, N / 64);
      list.close();
      for (int w = 0; w < 20; ++w) { q.execute(list, &f); f.wait(); }
      std::vector<double> ms;
      for (uint32_t r = 0; r < reps; ++r) {
        const auto t0 = Clock::now();
        q.execute(list, &f);
        f.wait();
        ms.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
      }
      const double med = median(ms);
      const double bw = (double(h_i8_tiled.size() + h_s8.size() * 4) + double(M) * N * 4.0) / (med * 1e6);
      std::printf("INT8 gemv_i8w  M=%u: %.3f ms (%.1f GB/s)\n", M, med, bw);
    }
  }

  // 2) Quantise & upload 2-bit Lloyd-Max Funnel Stage-1 (128.1 MB VRAM) and benchmark Stage 1 + Stage 2 CPU!
  std::vector<uint32_t> h_q2(loader::funnel_q2_weight_u32(K, N));
  std::vector<float> h_s2(N);
  const auto qt0 = Clock::now();
  loader::quantise_funnel_q2_from_int8(h_i8.data(), h_s8.data(), K, N, h_q2.data(), h_s2.data(), true, 6);
  std::printf("Q2 Lloyd-Max pack time (6 threads): %.1f ms\n",
              std::chrono::duration<double, std::milli>(Clock::now() - qt0).count());

  l0::Mem d_q2(ctx, l0::MemKind::Device, h_q2.size() * 4);
  l0::Mem d_s2(ctx, l0::MemKind::Device, h_s2.size() * 4);
  l0::Mem d_x(ctx, l0::MemKind::Device, h_x.size() * 2);
  l0::Mem d_out(ctx, l0::MemKind::Device, size_t(8) * N * 4);
  imm.copy(d_q2.ptr(), h_q2.data(), h_q2.size() * 4);
  imm.copy(d_s2.ptr(), h_s2.data(), h_s2.size() * 4);
  imm.copy(d_x.ptr(), h_x.data(), h_x.size() * 2);
  imm.host_synchronize();

  for (uint32_t M : {1u, 4u, 8u}) {
    const std::string v = "probe_q2_funnel_M" + std::to_string(M) + "_K2048_N248320";
    l0::Module mod(ctx, kernels::path(v));
    l0::Kernel kern(mod, "gemv_q2_funnel");
    kern.group_size(64);
    kern.arg_ptr(0, d_q2.ptr());
    kern.arg_ptr(1, d_s2.ptr());
    kern.arg_ptr(2, d_x.ptr());
    kern.arg_ptr(3, d_out.ptr());
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(kern, N / 64);
    list.close();
    for (int w = 0; w < 50; ++w) { q.execute(list, &f); f.wait(); }
    std::vector<double> ms_s1;
    for (uint32_t r = 0; r < reps; ++r) {
      const auto t0 = Clock::now();
      q.execute(list, &f);
      f.wait();
      ms_s1.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    }
    const double s1_ms = median(ms_s1);
    const double bw = (double(h_q2.size() * 4 + h_s2.size() * 4) + double(M) * N * 4.0) / (s1_ms * 1e6);

    // Read back GPU Stage-1 logits once to check correctness & extract realistic unique top-K IDs.
    std::vector<float> logits(size_t(M) * N);
    imm.copy(logits.data(), d_out.ptr(), logits.size() * 4);
    imm.host_synchronize();

    std::vector<uint32_t> unique_ids;
    std::vector<uint8_t> seen(N, 0);
    std::vector<uint32_t> idx(N);
    std::iota(idx.begin(), idx.end(), 0u);
    uint32_t top1_ok = 0;
    for (uint32_t m = 0; m < M; ++m) {
      const float* row = logits.data() + size_t(m) * N;
      std::nth_element(idx.begin(), idx.begin() + kTopK, idx.end(),
                       [row](uint32_t a, uint32_t b) { return row[a] > row[b]; });
      const uint32_t target = (m * 31337u + 1009u) % N;
      for (uint32_t i = 0; i < kTopK; ++i) {
        if (idx[i] == target) ++top1_ok;
        if (!seen[idx[i]]) {
          seen[idx[i]] = 1;
          unique_ids.push_back(idx[i]);
        }
      }
    }

    // Benchmark Stage-2 AVX-512 CPU exact INT8 rescore over the deduplicated shortlist (zero H2D!).
    std::vector<float> s2_out(size_t(M) * unique_ids.size());
    std::vector<double> us_s2;
    for (int r = 0; r < 11; ++r) {
      const auto t0 = Clock::now();
      loader::rescore_funnel_int8(h_i8.data(), h_s8.data(), K, h_x.data(), M, unique_ids.data(),
                                  uint32_t(unique_ids.size()), s2_out.data(), &pool, cpu::best_isa());
      if (r >= 2) us_s2.push_back(std::chrono::duration<double, std::micro>(Clock::now() - t0).count());
    }
    const double s2_us = median(us_s2);
    std::printf("Q2 Funnel      M=%u: Stage1=%.3f ms (%.1f GB/s) + Stage2(U=%zu CPU AVX-512)=%.3f ms => total=%.3f ms | planted top-1 in top-%u: %u/%u\n",
                M, s1_ms, bw, unique_ids.size(), s2_us / 1e3, s1_ms + s2_us / 1e3, kTopK, top1_ok, M);
  }
  return 0;
}
