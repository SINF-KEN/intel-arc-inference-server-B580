#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/inkling2_kernels.h"
#include "l0/cmdlist.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/expert_fp.h"

namespace {
namespace ink = kernels::inkling2;
using D = ink::D;
using common::ExpertFpFormat;
constexpr uint32_t rows = 64;

loader::ExpertFpMatrix matrix(ExpertFpFormat f, uint32_t K, uint32_t N) {
  const bool fp4 = f == ExpertFpFormat::Nvfp4;
  const auto bits = common::expert_fp_code_bits(f);
  const auto tile_words = common::expert_fp_tile_words(f);
  loader::ExpertFpMatrix w{f, K, N, std::vector<uint32_t>(size_t(N / 16) * (K / 64) * tile_words + fp4)};
  // Two nonzero columns in distinct tiles, with different block scales.
  // The dot can be evaluated exactly in either DPAS or scalar order.
  for (uint32_t n = 0; n < N; ++n) {
    for (uint32_t k : {0u, 65u}) {
      auto* tile = w.words.data() + (size_t(n / 16) * (K / 64) + k / 64) * tile_words;
      const auto lane = n % 16;
      const auto code = fp4 ? 1u + n % 15u : (n & 1u ? 0xa0u : 0x20u) + n % 16u;
      const auto scale = fp4 ? (k == 0 ? 0x38u : 0x30u) : (k == 0 ? 128u : 126u);
      tile[lane] |= code << ((k % 64) * bits);
      tile[32 * bits + lane / 4] |= scale << (8 * (lane % 4));
    }
  }
  if (fp4) w.words.back() = std::bit_cast<uint32_t>(.375f);
  return w;
}

float dot(const loader::ExpertFpMatrix& w, uint32_t n, const uint16_t* x) {
  // DPAS starts from positive zero, including when all products are -0.
  float sum = 0.f;
  for (uint32_t k : {0u, 65u})
    sum += common::bf16_to_f32(w.block_bf16(n, k)) * common::bf16_to_f32(x[k]);
  return sum * w.outer_scale();
}

// ---- the two-card int8 pass's gate||up: the rotated s4 copy (ink_s4_weight) and pf_moe_w4a8.cl INK_S4 -------------
constexpr uint32_t kG = D::hidden / 64, kFpTile = 144, kS4Tile = 136;
size_t fp4_block(uint32_t N) { return size_t(N / 16) * kG * kFpTile + 1; }
size_t s4_block(uint32_t N) { return size_t(N / 16) * kG * kS4Tile + 1; }
// `experts` random NVFP4 blocks of K hidden x N: every code, block scales over a 2^5 range (E4M3 0x28..0x50),
// outer scale 0.375 + e / 8.
std::vector<uint32_t> random_nvfp4(uint32_t N, uint32_t experts, std::mt19937& rng) {
  std::vector<uint32_t> w(fp4_block(N) * experts);
  for (uint32_t e = 0; e < experts; ++e) {
    uint32_t* b = w.data() + e * fp4_block(N);
    for (size_t t = 0; t < size_t(N / 16) * kG; ++t) {
      uint32_t* tile = b + t * kFpTile;
      for (uint32_t i = 0; i < 128; ++i) tile[i] = uint32_t(rng());
      for (uint32_t i = 128; i < kFpTile; ++i)
        tile[i] = (0x28u + rng() % 0x29u) | (0x28u + rng() % 0x29u) << 8 | (0x28u + rng() % 0x29u) << 16 |
                  (0x28u + rng() % 0x29u) << 24;
    }
    b[fp4_block(N) - 1] = std::bit_cast<uint32_t>(.375f + float(e) / 8.f);
  }
  return w;
}
// Expert block b's value at (n, k) without its outer scale.
float fp4_value(const uint32_t* b, uint32_t n, uint32_t k) {
  const uint32_t* tile = b + (size_t(n / 16) * kG + k / 64) * kFpTile;
  const uint32_t lane = n % 16, kk = k % 64;
  const float scale = common::e4m3_to_f32(uint8_t((tile[128 + (kk / 16) * 4 + lane / 4] >> (8 * (lane % 4))) & 255u));
  return common::e2m1_to_f32(uint8_t((tile[(kk / 8) * 16 + lane] >> (4 * (kk % 8))) & 15u)) * scale;
}
// The s4 copy's code (-8..7) at (n, k) and its group's step.
int s4_code(const uint32_t* b, uint32_t n, uint32_t k, float* step) {
  const uint32_t* tile = b + (size_t(n / 16) * kG + k / 64) * kS4Tile;
  const uint32_t lane = n % 16, kk = k % 64;
  *step = common::f16_to_f32(uint16_t(tile[128 + lane / 2] >> (16 * (lane % 2))));
  return int((tile[(kk / 8) * 16 + lane] >> (4 * (kk % 8))) & 15u) - 8;
}
l0::Mem upload_to(l0::Context& ctx, l0::CmdList& list, const void* p, size_t bytes) {
  l0::Mem mem(ctx, l0::MemKind::Device, bytes);
  list.copy(mem.ptr(), p, bytes);
  return mem;
}
// ink_s4_weight over `experts` blocks.
void make_s4(l0::Context& ctx, l0::CmdList& list, const l0::Mem& fp4, const l0::Mem& s4, uint32_t N, uint32_t experts,
             uint32_t gk) {
  l0::Module module(ctx, kernels::path("ink_int8_K2304"));
  auto k = module.kernel("ink_s4_weight");
  k.group_size(16);
  k.arg_ptr(0, fp4.ptr());
  k.arg_ptr(1, s4.ptr());
  k.arg(2, N);
  k.arg(3, gk);
  list.launch(k, N, experts);
}
struct S4Gemm {
  std::string name;
  uint32_t N, gk, wg_n, group;
};
// The engine's binary at `pp`'s and `tp`'s columns.
std::vector<S4Gemm> s4_gemms(uint32_t N) {
  return {{ink::prefill_expert_s4(N), N, ink::kPrefillExpertS4Step, ink::kPrefillExpertS4WgN, ink::kPrefillExpertGroup}};
}
struct S4Kernels {
  l0::Module rot, module;
  l0::Kernel quant, gather, gemm;
  S4Kernels(l0::Context& ctx, const S4Gemm& g)
      : rot(ctx, kernels::path("ink_int8_K2304")), module(ctx, kernels::path(g.name)), quant(rot.kernel("ink_quant_rot")),
        gather(module.kernel("pf_moe_gather_i8g")), gemm(module.kernel("pf_moe_w4a8")) {
    quant.group_size(16 * D::hidden / 256);
    gather.group_size(64);
    gemm.group_size(g.group);
  }
};
// ink_int8.cl's R_K on one column: the signs, then an orthonormal Walsh-Hadamard transform a 256 block.
void rotate(std::vector<double>& v) {
  for (uint32_t k = 0; k < v.size(); ++k)
    if (((k * 2654435761u) >> 15) & 1u) v[k] = -v[k];
  for (size_t b = 0; b < v.size(); b += 256) {
    for (uint32_t h = 1; h < 256; h <<= 1)
      for (uint32_t i = 0; i < 256; ++i)
        if (!(i & h)) {
          const double a = v[b + i], c = v[b + i + h];
          v[b + i] = a + c;
          v[b + i + h] = a - c;
        }
    for (uint32_t i = 0; i < 256; ++i) v[b + i] /= 16.0;
  }
}

// The copy: every rotated value within half a step of its code (or clamped at the grid's ends), each step's squared
// error no more than the max / 7 grid's, the outer scale carried; then the GEMM (rows rotated and quantised a row, two
// experts' items) against its host twin over the device's codes (within one bf16 step) and against the NVFP4 sums.
void check_s4(l0::Context& ctx, l0::CmdList& list, const S4Gemm& g) {
  constexpr uint32_t K = D::hidden, E = 2, M = 96;
  const uint32_t N = g.N;
  std::mt19937 rng(11 + N);
  const auto w = random_nvfp4(N, E, rng);
  auto wd = upload_to(ctx, list, w.data(), w.size() * 4);
  l0::Mem sd(ctx, l0::MemKind::Device, s4_block(N) * E * 4);
  make_s4(ctx, list, wd, sd, N, E, g.gk);
  std::vector<uint32_t> s4(s4_block(N) * E);
  list.copy(s4.data(), sd.ptr(), s4.size() * 4);
  double cerr = 0, cref = 0;
  uint32_t bad = 0;
  std::vector<double> col(K);
  for (uint32_t e = 0; e < E; ++e) {
    const uint32_t* fb = w.data() + e * fp4_block(N);
    const uint32_t* sb = s4.data() + e * s4_block(N);
    CHECK_EQ(sb[s4_block(N) - 1], fb[fp4_block(N) - 1]);
    for (uint32_t n = 0; n < N; ++n) {
      for (uint32_t k = 0; k < K; ++k) col[k] = fp4_value(fb, n, k);
      rotate(col);
      for (uint32_t g0 = 0; g0 < K; g0 += g.gk) {
        double amax = 0;
        for (uint32_t k = g0; k < g0 + g.gk; ++k) amax = std::max(amax, std::fabs(col[k]));
        const float st7 = common::f16_to_f32(common::f32_to_f16(float(amax) / 7.f));
        double sse = 0, sse7 = 0;
        float step = 0.f;
        for (uint32_t k = g0; k < g0 + g.gk; ++k) {
          const double v = col[k];
          const int q = s4_code(sb, n, k, &step);
          const double d = double(q) * step - v;
          const bool edge = (q == 7 && v > 7 * step) || (q == -8 && v < -8 * step);
          if (!edge && std::fabs(d) > 0.5 * step + 1e-6 * amax && bad++ < 8)
            std::fprintf(stderr, "s4 expert %u column %u k %u value %g code %d step %g\n", e, n, k, v, q, step);
          const double d7 = std::clamp(std::nearbyint(v / st7), -8.0, 7.0) * st7 - v;
          sse += d * d;
          sse7 += d7 * d7;
          cerr += d * d;
          cref += v * v;
        }
        if (sse > sse7 * (1 + 1e-4) + 1e-30 && bad++ < 8)
          std::fprintf(stderr, "s4 expert %u column %u k %u error %g above max / 7's %g\n", e, n, g0, sse, sse7);
      }
    }
  }
  CHECK_EQ(bad, 0u);

  std::vector<uint16_t> x(M * K);
  std::normal_distribution<float> nd(0.f, 1.f);
  for (auto& v : x) v = common::f32_to_bf16(nd(rng) * (rng() % 50 == 0 ? 8.f : 1.f));
  std::vector<uint32_t> row_tok(M), hdr(8, 0);
  for (uint32_t r = 0; r < M; ++r) row_tok[r] = r;
  hdr[2] = M;
  const std::array<uint32_t, 8> items{0, 0, 64, 0, 1, 64, 32, 0};
  auto xd = upload_to(ctx, list, x.data(), x.size() * 2), td = upload_to(ctx, list, row_tok.data(), M * 4),
       hd = upload_to(ctx, list, hdr.data(), hdr.size() * 4), id = upload_to(ctx, list, items.data(), sizeof(items));
  l0::Mem xq(ctx, l0::MemKind::Device, M * K), xs(ctx, l0::MemKind::Device, M * 4), xg(ctx, l0::MemKind::Device, M * K),
      xsg(ctx, l0::MemKind::Device, M * 4), out(ctx, l0::MemKind::Device, size_t(M) * N * 2);
  S4Kernels k(ctx, g);
  k.quant.arg_ptr(0, xd.ptr());
  k.quant.arg_ptr(1, xq.ptr());
  k.quant.arg_ptr(2, xs.ptr());
  list.launch(k.quant, M);
  k.gather.arg_ptr(0, xq.ptr());
  k.gather.arg_ptr(1, xs.ptr());
  k.gather.arg_ptr(2, hd.ptr());
  k.gather.arg_ptr(3, td.ptr());
  k.gather.arg_ptr(4, xg.ptr());
  k.gather.arg_ptr(5, xsg.ptr());
  list.launch(k.gather, M);
  k.gemm.arg_ptr(0, id.ptr());
  k.gemm.arg_ptr(1, xg.ptr());
  k.gemm.arg_ptr(2, xsg.ptr());
  k.gemm.arg_ptr(3, sd.ptr());
  k.gemm.arg_ptr(4, nullptr);
  k.gemm.arg_ptr(5, out.ptr());
  list.launch(k.gemm, N / g.wg_n, 2);
  std::vector<int8_t> q(M * K);
  std::vector<float> sc(M);
  std::vector<uint16_t> y(size_t(M) * N);
  list.copy(q.data(), xg.ptr(), q.size());
  list.copy(sc.data(), xsg.ptr(), sc.size() * 4);
  list.copy(y.data(), out.ptr(), y.size() * 2);
  double err2 = 0, ref2 = 0;
  uint32_t off = 0;
  for (uint32_t r = 0; r < M; ++r) {
    const uint32_t e = r < 64 ? 0 : 1;
    const uint32_t* fb = w.data() + e * fp4_block(N);
    const uint32_t* sb = s4.data() + e * s4_block(N);
    const float outer = std::bit_cast<float>(fb[fp4_block(N) - 1]);
    for (uint32_t n = 0; n < N; ++n) {
      float acc = 0.f;
      double exact = 0.0;
      for (uint32_t g0 = 0; g0 < K; g0 += g.gk) {
        int32_t t = 0;
        float step = 0.f;
        for (uint32_t kk = g0; kk < g0 + g.gk; ++kk) t += int32_t(q[r * K + kk]) * s4_code(sb, n, kk, &step);
        acc = std::fma(float(t), step, acc);
      }
      for (uint32_t kk = 0; kk < K; ++kk) exact += double(fp4_value(fb, n, kk)) * common::bf16_to_f32(x[r * K + kk]);
      exact *= outer;
      acc *= sc[r] * outer;
      const float got = common::bf16_to_f32(y[size_t(r) * N + n]);
      if (std::fabs(got - acc) > std::fabs(acc) / 128.f + 1e-6f && off++ < 8)
        std::fprintf(stderr, "s4 gemm row %u column %u got %.6g twin %.6g\n", r, n, got, acc);
      err2 += (double(got) - exact) * (double(got) - exact);
      ref2 += exact * exact;
    }
  }
  const double rel = std::sqrt(err2 / ref2);
  std::printf("%s: the copy %.4f relative RMS against the NVFP4 values; %u of %u outside one bf16 step of the twin; "
              "relL2 against the NVFP4 sums %.4f\n",
              g.name.c_str(), std::sqrt(cerr / cref), off, M * N, rel);
  CHECK_EQ(off, 0u);
  CHECK(rel < 0.25);
}

// --bench: a 4k chunk's gate||up at one layer (4,096 tokens x 8 routes = 256 rows on each of the 128 experts; and a
// 2,048-row chunk's 128), the NVFP4 form (kol_pf_gather + pf_moe_q4gemm) against the s4 copy's (ink_quant_rot +
// pf_moe_gather_i8g + pf_moe_w4a8), each also the GEMM alone; 10 launch sets a list, 3 warm-up replays, 3 rounds of 5
// replays interleaved, the median round.
double median3(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}
// Warm-up replays, then the lists' rounds interleaved: each list's median round, ms a launch set.
std::vector<double> time_lists(l0::Queue& queue, l0::Fence& fence, const std::vector<l0::CmdList*>& lists, uint32_t L) {
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    queue.execute(l, &fence);
    fence.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() * 1e3 / L;
  };
  for (int i = 0; i < 3; ++i)
    for (auto* l : lists) replay(*l);
  std::vector<std::vector<double>> rounds(lists.size());
  for (int r = 0; r < 3; ++r) {
    std::vector<double> sum(lists.size(), 0.0);
    for (int i = 0; i < 5; ++i)
      for (size_t j = 0; j < lists.size(); ++j) sum[j] += replay(*lists[j]);
    for (size_t j = 0; j < lists.size(); ++j) rounds[j].push_back(sum[j] / 5);
  }
  std::vector<double> m;
  for (auto& r : rounds) m.push_back(median3(r));
  return m;
}
int bench(l0::Context& ctx) {
  constexpr uint32_t K = D::hidden, E = D::experts, L = 10;
  auto list = l0::CmdList::immediate(ctx);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  for (const uint32_t N : {2304u, 1152u}) {
    std::mt19937 rng(5);
    const auto w = random_nvfp4(N, E, rng);
    auto wd = upload_to(ctx, list, w.data(), w.size() * 4);
    l0::Mem sd(ctx, l0::MemKind::Device, s4_block(N) * E * 4);
    for (const uint32_t per : {256u, 128u}) {
      const uint32_t C = per * E / D::top_k, S = per * E;
      std::vector<uint16_t> x(size_t(C) * K);
      std::normal_distribution<float> nd(0.f, 1.f);
      for (auto& v : x) v = common::f32_to_bf16(nd(rng));
      std::vector<uint32_t> row_tok(S), hdr(8, 0), items(4 * E);
      for (uint32_t e = 0; e < E; ++e) {
        for (uint32_t i = 0; i < per; ++i) row_tok[e * per + i] = (i * (C / per) + e) % C;
        items[4 * e] = e;
        items[4 * e + 1] = e * per;
        items[4 * e + 2] = per;
      }
      hdr[2] = S;
      auto xd = upload_to(ctx, list, x.data(), x.size() * 2), td = upload_to(ctx, list, row_tok.data(), S * 4),
           hd = upload_to(ctx, list, hdr.data(), hdr.size() * 4), id = upload_to(ctx, list, items.data(), items.size() * 4);
      l0::Mem xb(ctx, l0::MemKind::Device, size_t(S) * K * 2), xq(ctx, l0::MemKind::Device, size_t(C) * K),
          xs(ctx, l0::MemKind::Device, size_t(C) * 4), xg(ctx, l0::MemKind::Device, size_t(S) * K),
          xsg(ctx, l0::MemKind::Device, size_t(S) * 4), out(ctx, l0::MemKind::Device, size_t(S) * N * 2);
      l0::Module gm(ctx, kernels::path(std::string(N == 2304 ? ink::kPrefillMoe : ink::kTpPrefillMoe)));
      auto gather = gm.kernel("kol_pf_gather");
      gather.group_size(64);
      gather.arg_ptr(0, xd.ptr());
      gather.arg_ptr(1, hd.ptr());
      gather.arg_ptr(2, td.ptr());
      gather.arg_ptr(3, xb.ptr());
      const auto fp4_name = N == 2304 ? ink::prefill_expert(ExpertFpFormat::Nvfp4, true)
                                      : ink::tp_prefill_expert(ExpertFpFormat::Nvfp4, true);
      l0::Module fm(ctx, kernels::path(fp4_name));
      auto fp4 = fm.kernel("pf_moe_q4gemm");
      fp4.group_size(ink::kPrefillExpertGroup);
      fp4.arg_ptr(0, id.ptr());
      fp4.arg_ptr(1, xb.ptr());
      fp4.arg_ptr(2, wd.ptr());
      fp4.arg_ptr(3, nullptr);
      fp4.arg_ptr(4, out.ptr());
      auto a_full = l0::CmdList::regular(ctx), a_gemm = l0::CmdList::regular(ctx);
      for (uint32_t i = 0; i < L; ++i) {
        a_full.launch(gather, S);
        a_full.launch(fp4, N / 128, E);
        a_gemm.launch(fp4, N / 128, E);
      }
      a_full.close();
      a_gemm.close();
      for (const auto& g : s4_gemms(N)) {
        make_s4(ctx, list, wd, sd, N, E, g.gk);
        S4Kernels k(ctx, g);
        k.quant.arg_ptr(0, xd.ptr());
        k.quant.arg_ptr(1, xq.ptr());
        k.quant.arg_ptr(2, xs.ptr());
        k.gather.arg_ptr(0, xq.ptr());
        k.gather.arg_ptr(1, xs.ptr());
        k.gather.arg_ptr(2, hd.ptr());
        k.gather.arg_ptr(3, td.ptr());
        k.gather.arg_ptr(4, xg.ptr());
        k.gather.arg_ptr(5, xsg.ptr());
        k.gemm.arg_ptr(0, id.ptr());
        k.gemm.arg_ptr(1, xg.ptr());
        k.gemm.arg_ptr(2, xsg.ptr());
        k.gemm.arg_ptr(3, sd.ptr());
        k.gemm.arg_ptr(4, nullptr);
        k.gemm.arg_ptr(5, out.ptr());
        auto b_full = l0::CmdList::regular(ctx), b_gemm = l0::CmdList::regular(ctx);
        for (uint32_t i = 0; i < L; ++i) {
          b_full.launch(k.quant, C);
          b_full.launch(k.gather, S);
          b_full.launch(k.gemm, N / g.wg_n, E);
          b_gemm.launch(k.gemm, N / g.wg_n, E);
        }
        b_full.close();
        b_gemm.close();
        const auto m = time_lists(queue, fence, {&a_full, &b_full, &a_gemm, &b_gemm}, L);
        std::printf("bench N %u, %u rows an expert (%u-row chunk): NVFP4 gather + GEMM %.3f ms, %s quantiser + gather + "
                    "GEMM %.3f ms (%.3fx); GEMM alone %.3f / %.3f ms (%.3fx)\n",
                    N, per, C, m[0], g.name.c_str(), m[1], m[1] / m[0], m[2], m[3], m[3] / m[2]);
      }
    }
  }
  return 0;
}
// --bench-i8: `tp`'s int8 gate||up of one NVFP4 layer, the gathered form (ink_quant_rot + pf_moe_gather_i8g +
// pf_moe_w4a8 INK_S4 + ink_prefill_swiglu) against pf_moe_i8.cl's fused INK_S4 form (ink_quant_rot_g64 + pf_moe_i8_gu),
// chunks of 512-8,192 rows on random top-8 routes (the sort's layout: an expert's rows in whole 32-row tiles, 256-row
// items), interleaved pairs (time_lists). At 1,024 rows both forms' h against the double NVFP4 product and SwiGLU, on
// every 8th live row: relative RMS.
int bench_i8(l0::Context& ctx) {
  constexpr uint32_t K = D::hidden, E = D::experts, L = 10, N = 1152, HN = N / 2;
  auto list = l0::CmdList::immediate(ctx);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  std::mt19937 rng(7);
  const auto w = random_nvfp4(N, E, rng);
  auto wd = upload_to(ctx, list, w.data(), w.size() * 4);
  l0::Mem sd(ctx, l0::MemKind::Device, s4_block(N) * E * 4);
  make_s4(ctx, list, wd, sd, N, E, ink::kPrefillExpertS4Step);
  const S4Gemm g = s4_gemms(N)[0];
  S4Kernels k(ctx, g);
  auto g64 = k.rot.kernel("ink_quant_rot_g64");
  g64.group_size(16 * K / 256);
  l0::Module mm(ctx, kernels::path(std::string(ink::kTpPrefillMoe)));
  auto swiglu = mm.kernel("ink_prefill_swiglu");
  swiglu.group_size(ink::kTpSwigluGroup);
  std::vector<uint32_t> s4(s4_block(N) * E);
  list.copy(s4.data(), sd.ptr(), s4.size() * 4);
  {
    l0::Module fm(ctx, kernels::path(std::string(ink::kTpPrefillExpertI8)));
    auto fused = fm.kernel("pf_moe_i8_gu");
    ze_kernel_properties_t kp{};   // its own reqd_work_group_size (the row sub-groups an item: WGR)
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(fused.handle(), &kp);
    fused.group_size(kp.requiredGroupSizeX);
    const uint32_t wg_n = ink::kTpPrefillExpertI8WgN, parts = 4;
    for (const uint32_t C : {512u, 1024u, 2048u, 4096u, 8192u}) {
      std::vector<uint16_t> x(size_t(C) * K);
      std::normal_distribution<float> nd(0.f, 1.f);
      for (auto& v : x) v = common::f32_to_bf16(nd(rng) * (rng() % 50 == 0 ? 8.f : 1.f));
      std::vector<std::vector<uint32_t>> mine(E);
      std::vector<uint32_t> ids(E);
      for (uint32_t t = 0; t < C; ++t) {
        for (uint32_t e = 0; e < E; ++e) ids[e] = e;
        for (uint32_t j = 0; j < D::top_k; ++j) {
          std::swap(ids[j], ids[j + rng() % (E - j)]);
          mine[ids[j]].push_back(t);
        }
      }
      std::vector<uint32_t> row_tok, row_e, hdr(8, 0), items;
      for (uint32_t e = 0; e < E; ++e) {
        const uint32_t first = uint32_t(row_tok.size()), padded = (uint32_t(mine[e].size()) + 31) / 32 * 32;
        row_tok.insert(row_tok.end(), mine[e].begin(), mine[e].end());
        row_tok.resize(first + padded, 0xFFFFFFFFu);
        row_e.resize(first + padded, e);
        for (uint32_t r = 0; r < padded; r += 256) items.insert(items.end(), {e, first + r, std::min(256u, padded - r), 0u});
      }
      const uint32_t S = uint32_t(row_tok.size()), I = uint32_t(items.size() / 4);
      hdr[2] = S;
      auto xd = upload_to(ctx, list, x.data(), x.size() * 2), td = upload_to(ctx, list, row_tok.data(), S * 4),
           hd = upload_to(ctx, list, hdr.data(), hdr.size() * 4), id = upload_to(ctx, list, items.data(), items.size() * 4);
      l0::Mem xq(ctx, l0::MemKind::Device, size_t(C) * K), xs(ctx, l0::MemKind::Device, size_t(C) * (K / 64) * 4),
          xg(ctx, l0::MemKind::Device, size_t(S) * K), xsg(ctx, l0::MemKind::Device, size_t(S) * 4),
          gu(ctx, l0::MemKind::Device, size_t(S) * N * 2), ha(ctx, l0::MemKind::Device, size_t(S) * HN * 2),
          hb(ctx, l0::MemKind::Device, size_t(S) * HN * 2);
      k.quant.arg_ptr(0, xd.ptr());
      k.quant.arg_ptr(1, xq.ptr());
      k.quant.arg_ptr(2, xs.ptr());
      k.gather.arg_ptr(0, xq.ptr());
      k.gather.arg_ptr(1, xs.ptr());
      k.gather.arg_ptr(2, hd.ptr());
      k.gather.arg_ptr(3, td.ptr());
      k.gather.arg_ptr(4, xg.ptr());
      k.gather.arg_ptr(5, xsg.ptr());
      k.gemm.arg_ptr(0, id.ptr());
      k.gemm.arg_ptr(1, xg.ptr());
      k.gemm.arg_ptr(2, xsg.ptr());
      k.gemm.arg_ptr(3, sd.ptr());
      k.gemm.arg_ptr(4, nullptr);
      k.gemm.arg_ptr(5, gu.ptr());
      swiglu.arg_ptr(0, gu.ptr());
      swiglu.arg_ptr(1, hd.ptr());
      swiglu.arg_ptr(2, ha.ptr());
      g64.arg_ptr(0, xd.ptr());
      g64.arg_ptr(1, xq.ptr());
      g64.arg_ptr(2, xs.ptr());
      fused.arg_ptr(0, id.ptr());
      fused.arg_ptr(1, xq.ptr());
      fused.arg_ptr(2, xs.ptr());
      fused.arg_ptr(3, sd.ptr());
      fused.arg_ptr(4, nullptr);
      fused.arg_ptr(5, hb.ptr());
      fused.arg_ptr(6, nullptr);
      fused.arg_ptr(7, nullptr);
      fused.arg_ptr(8, td.ptr());
      fused.arg(9, 2u);
      const auto record_a = [&](l0::CmdList& l) {
        l.launch(k.quant, C);
        l.launch(k.gather, S);
        l.launch(k.gemm, N / g.wg_n, I);
        l.launch(swiglu, HN / (4 * ink::kTpSwigluGroup), S);
      };
      const auto record_b = [&](l0::CmdList& l) {
        l.launch(g64, C);
        l.launch(fused, N / wg_n, parts * I);
      };
      auto a = l0::CmdList::regular(ctx), b = l0::CmdList::regular(ctx);
      for (uint32_t i = 0; i < L; ++i) {
        record_a(a);
        record_b(b);
      }
      a.close();
      b.close();
      const auto m = time_lists(queue, fence, {&a, &b}, L);
      std::printf("i8 %u-row chunk (%u items): quant + gather + w4a8 + swiglu %.3f ms, quant g64 + fused %.3f ms "
                  "(%.3fx)\n", C, I, m[0], m[1], m[1] / m[0]);
      if (C != 1024) continue;
      list.launch(k.quant, C);
      list.launch(k.gather, S);
      list.launch(k.gemm, N / g.wg_n, I);
      list.launch(swiglu, HN / (4 * ink::kTpSwigluGroup), S);
      list.launch(g64, C);
      list.launch(fused, N / wg_n, parts * I);
      std::vector<uint16_t> ya(size_t(S) * HN), yb(ya.size());
      list.copy(ya.data(), ha.ptr(), ya.size() * 2);
      list.copy(yb.data(), hb.ptr(), yb.size() * 2);
      // [0] against the NVFP4 product, [1] against the s4 copy's (the rows' rotation and int8 alone)
      double ea[2] = {}, eb[2] = {}, ref[2] = {};
      std::vector<double> xrot(K);
      const auto swiglu_ref = [](double g, double u) {
        return 4 * std::tanh(g / 4) / (1 + std::exp(-g)) * 25 * std::tanh(u / 25);
      };
      for (uint32_t r = 0; r < S; r += 8) {
        if (row_tok[r] == 0xFFFFFFFFu) continue;
        const uint32_t* fb = w.data() + row_e[r] * fp4_block(N);
        const uint32_t* sb = s4.data() + row_e[r] * s4_block(N);
        const double outer = std::bit_cast<float>(fb[fp4_block(N) - 1]);
        const uint16_t* xr = x.data() + size_t(row_tok[r]) * K;
        for (uint32_t kk = 0; kk < K; ++kk) xrot[kk] = common::bf16_to_f32(xr[kk]);
        rotate(xrot);
        for (uint32_t i = 0; i < HN; ++i) {
          const uint32_t n = i / 16 * 32 + i % 16;
          double gs = 0, us = 0, gq = 0, uq = 0;
          float step = 0.f;
          for (uint32_t kk = 0; kk < K; ++kk) {
            const double xv = common::bf16_to_f32(xr[kk]);
            gs += xv * fp4_value(fb, n, kk);
            us += xv * fp4_value(fb, n + 16, kk);
            gq += xrot[kk] * s4_code(sb, n, kk, &step) * step;
            uq += xrot[kk] * s4_code(sb, n + 16, kk, &step) * step;
          }
          const double h[2] = {swiglu_ref(gs * outer, us * outer), swiglu_ref(gq * outer, uq * outer)};
          const double va = common::bf16_to_f32(ya[size_t(r) * HN + i]), vb = common::bf16_to_f32(yb[size_t(r) * HN + i]);
          for (int j = 0; j < 2; ++j) {
            ea[j] += (va - h[j]) * (va - h[j]);
            eb[j] += (vb - h[j]) * (vb - h[j]);
            ref[j] += h[j] * h[j];
          }
        }
      }
      std::printf("i8 1024-row chunk: h relative RMS against the NVFP4 product today's %.4f, fused %.4f; against "
                  "the s4 copy's product today's %.4f, fused %.4f\n", std::sqrt(ea[0] / ref[0]),
                  std::sqrt(eb[0] / ref[0]), std::sqrt(ea[1] / ref[1]), std::sqrt(eb[1] / ref[1]));
      uint64_t hh = 1469598103934665603ull;   // the fused h's bytes, to hold two builds of it equal
      for (uint32_t r = 0; r < S; ++r)
        if (row_tok[r] != 0xFFFFFFFFu)
          for (uint32_t i = 0; i < HN; ++i) hh = (hh ^ yb[size_t(r) * HN + i]) * 1099511628211ull;
      std::printf("i8 1024-row chunk: fused h FNV-1a %016llx\n", (unsigned long long)hh);
    }
  }
  return 0;
}
// ---- --against <dir> [--rows 2048,4096,8192] [--formats nvfp4,mxfp8] [--cards 1,2] [--a-dir D] --------------------
// The expert GEMMs of two kernel directories, A this build's unless --a-dir names one, B's <dir>/<variant>.bin: the bf16
// gate||up and down, one card's shapes and a card of two's, on random blocks of every code and scale byte, and (cards 2,
// nvfp4) the int8 pass's gate||up of a card of two (i8_gate_up_against). First items of 256, 224, .. 32 rows and of 8 to
// 40 rows that end inside a 32-row tile, then a chunk's items of random top-8 routes at each --rows (the sort's layout:
// an expert's rows in whole 32-row tiles, items of up to 256 rows). Every byte of the output buffer is equal, the rows
// between the items included; the chunks' launches are timed in turn (time_pairs). A variant B does not have is left
// out; exit 77 where it has none.
std::vector<uint32_t> random_fp_blocks(ExpertFpFormat f, uint32_t K, uint32_t N, uint32_t experts, std::mt19937& rng) {
  const bool fp4 = f == ExpertFpFormat::Nvfp4;
  const size_t tile = common::expert_fp_tile_words(f), codes = 32 * common::expert_fp_code_bits(f);
  const size_t block = size_t(N / 16) * (K / 64) * tile + fp4;
  std::vector<uint32_t> w(block * experts);
  for (uint32_t e = 0; e < experts; ++e) {
    uint32_t* b = w.data() + e * block;
    // The first block has every scale byte, the others the range real weights have (their sums stay finite).
    const auto scale = [&] { return e == 0 ? rng() & 255u : fp4 ? 0x28u + rng() % 0x29u : 112u + rng() % 24u; };
    for (size_t t = 0; t < size_t(N / 16) * (K / 64); ++t)
      for (size_t i = 0; i < tile; ++i)
        b[t * tile + i] = i < codes ? uint32_t(rng()) : scale() | scale() << 8 | scale() << 16 | scale() << 24;
    if (fp4) b[block - 1] = std::bit_cast<uint32_t>(.375f + float(e) / 8.f);
  }
  return w;
}
// Two lists in turn (A B, B A, ..) after three warm-up pairs: the medians in us a launch and the median B / A.
std::array<double, 3> time_pairs(l0::Queue& queue, l0::Fence& fence, l0::CmdList& a, l0::CmdList& b, uint32_t L) {
  const auto one = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    queue.execute(l, &fence);
    fence.wait();
    return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / L;
  };
  std::vector<double> ta, tb, tr;
  for (int p = 0; p < 3 + 21; ++p) {
    double x, y;
    if (p % 2 == 0) {
      x = one(a);
      y = one(b);
    } else {
      y = one(b);
      x = one(a);
    }
    if (p < 3) continue;
    ta.push_back(x);
    tb.push_back(y);
    tr.push_back(y / x);
  }
  return {median3(ta), median3(tb), median3(tr)};
}
// A chunk's items of random top-8 routes over C tokens, and each row's token (0xFFFFFFFF: a tile's padding).
struct Routed {
  std::vector<uint32_t> items, row_tok;
};
Routed route_items(uint32_t C, std::mt19937& rng) {
  constexpr uint32_t E = D::experts;
  std::vector<uint32_t> ids(E);
  std::vector<std::vector<uint32_t>> mine(E);
  for (uint32_t e = 0; e < E; ++e) ids[e] = e;
  for (uint32_t t = 0; t < C; ++t)
    for (uint32_t j = 0; j < D::top_k; ++j) {
      std::swap(ids[j], ids[j + rng() % (E - j)]);
      mine[ids[j]].push_back(t);
    }
  Routed o;
  for (uint32_t e = 0; e < E; ++e) {
    const uint32_t first = uint32_t(o.row_tok.size()), padded = (uint32_t(mine[e].size()) + 31) / 32 * 32;
    o.row_tok.insert(o.row_tok.end(), mine[e].begin(), mine[e].end());
    o.row_tok.resize(first + padded, 0xFFFFFFFFu);
    for (uint32_t r = 0; r < padded; r += 256)
      o.items.insert(o.items.end(), {e, first + r, std::min(256u, padded - r), 0u});
  }
  return o;
}
// The int8 pass's gate||up of a card of two (kTpPrefillExpertI8: the s4 copies, the rows read in place through the
// sort's row table) of the two directories: items of 8 to 256 rows, whole tiles and not, each with rows without a token
// at its end (none, a few, whole blocks of 8, all), then a chunk's items; every word of h is equal and the chunks are timed.
int i8_gate_up_against(l0::Context& ctx, const std::string& b_dir, const std::string& a_dir,
                       const std::vector<uint32_t>& chunks) {
  constexpr uint32_t K = D::hidden, N = D::inter, HN = N / 2, E = D::experts, L = 10, kNone = 0xFFFFFFFFu;
  const std::string v(ink::kTpPrefillExpertI8), pa = a_dir + "/" + v + ".bin", pb = b_dir + "/" + v + ".bin";
  if (!std::ifstream(pb).good()) return 0;
  auto list = l0::CmdList::immediate(ctx);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  l0::Module ma(ctx, pa), mb(ctx, pb);
  l0::Kernel ks[2] = {ma.kernel("pf_moe_i8_gu"), mb.kernel("pf_moe_i8_gu")};
  l0::Module rot(ctx, kernels::path("ink_int8_K2304"));
  auto quant = rot.kernel("ink_quant_rot_g64");
  quant.group_size(16 * K / 256);
  std::mt19937 rng(29);
  const auto w = random_nvfp4(N, E, rng);
  const auto wd = upload_to(ctx, list, w.data(), w.size() * 4);
  l0::Mem sd(ctx, l0::MemKind::Device, s4_block(N) * E * 4);
  make_s4(ctx, list, wd, sd, N, E, ink::kPrefillExpertS4Step);
  const auto check = [&](const Routed& o, uint32_t C, const char* what, bool timed) {
    const uint32_t I = uint32_t(o.items.size() / 4), S = uint32_t(o.row_tok.size());
    std::vector<uint16_t> x(size_t(C) * K);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (auto& f : x) f = common::f32_to_bf16(nd(rng) * (rng() % 50 == 0 ? 8.f : 1.f));
    const auto xd = upload_to(ctx, list, x.data(), x.size() * 2), id = upload_to(ctx, list, o.items.data(), o.items.size() * 4),
               td = upload_to(ctx, list, o.row_tok.data(), o.row_tok.size() * 4);
    l0::Mem xq(ctx, l0::MemKind::Device, size_t(C) * K), xs(ctx, l0::MemKind::Device, size_t(C) * (K / 64) * 4);
    quant.arg_ptr(0, xd.ptr());
    quant.arg_ptr(1, xq.ptr());
    quant.arg_ptr(2, xs.ptr());
    list.launch(quant, C);
    const size_t bytes = size_t(S) * HN * 2;
    l0::Mem out[2] = {{ctx, l0::MemKind::Device, bytes}, {ctx, l0::MemKind::Device, bytes}};
    std::vector<uint16_t> y[2];
    for (int j = 0; j < 2; ++j) {
      list.fill(out[j].ptr(), 0x5A5A5A5Au, bytes);
      ze_kernel_properties_t kp{};   // the binary's own work-group size
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(ks[j].handle(), &kp);
      ks[j].group_size(kp.requiredGroupSizeX);
      const void* arg[9] = {id.ptr(), xq.ptr(), xs.ptr(), sd.ptr(), nullptr, out[j].ptr(), nullptr, nullptr, td.ptr()};
      for (uint32_t i = 0; i < 9; ++i) ks[j].arg_ptr(i, arg[i]);
      ks[j].arg(9, 2u);
      list.launch(ks[j], N / ink::kTpPrefillExpertI8WgN, 4 * I);
      y[j].resize(bytes / 2);
      list.copy(y[j].data(), out[j].ptr(), bytes);
    }
    size_t differ = 0, written = 0, zero = 0, none = 0;
    for (size_t i = 0; i < y[0].size(); ++i) {
      differ += y[0][i] != y[1][i];
      written += y[0][i] != 0x5A5A;
      zero += y[0][i] == 0;
    }
    for (const uint32_t t : o.row_tok) none += t == kNone;
    CHECK(written > y[0].size() / 4);
    CHECK(zero < written);
    std::printf("%s %s: %u items, %u rows, %zu without a token: %zu of %zu words differ", v.c_str(), what, I, S, none, differ,
                y[0].size());
    if (timed) {
      l0::CmdList l[2] = {l0::CmdList::regular(ctx), l0::CmdList::regular(ctx)};
      for (int j = 0; j < 2; ++j) {
        for (uint32_t i = 0; i < L; ++i) l[j].launch(ks[j], N / ink::kTpPrefillExpertI8WgN, 4 * I);
        l[j].close();
      }
      const auto t = time_pairs(queue, fence, l[0], l[1], L);
      std::printf("; %.1f -> %.1f us (%.4fx)", t[0], t[1], t[2]);
    }
    std::printf("\n");
    std::fflush(stdout);
    CHECK_EQ(differ, size_t(0));
  };
  Routed o;
  uint32_t e = 0;
  constexpr uint32_t C = 256;
  for (const uint32_t rows : {256u, 224u, 192u, 160u, 128u, 96u, 64u, 32u, 8u, 15u, 24u, 33u, 40u, 63u, 100u, 255u})
    for (const uint32_t none : {0u, 3u, 8u, 21u, rows}) {   // rows without a token at the item's end
      const uint32_t first = uint32_t(o.row_tok.size());
      o.items.insert(o.items.end(), {e++ % E, first, rows, 0u});
      for (uint32_t i = 0; i < rows; ++i) o.row_tok.push_back(i + std::min(none, rows) < rows ? rng() % C : kNone);
      o.row_tok.resize(first + (rows + 31) / 32 * 32, kNone);
    }
  o.items.insert(o.items.end(), {kNone, 0u, 0u, 0u});
  check(o, C, "short items", false);
  for (const uint32_t c : chunks) check(route_items(c, rng), c, ("a chunk of " + std::to_string(c)).c_str(), true);
  return 1;
}
int gemms_against(l0::Context& ctx, const std::string& b_dir, const std::string& a_dir, const std::vector<uint32_t>& chunks,
                 const std::string& formats, const std::string& cards) {
  constexpr uint32_t E = D::experts, L = 10;
  auto list = l0::CmdList::immediate(ctx);
  l0::Queue queue(ctx);
  l0::Fence fence(queue);
  int ran = 0;
  for (const bool two : {false, true})
    for (int i = 0; i < 4; ++i) {
      const bool gate_up = i < 2;
      const auto format = i % 2 == 0 ? ExpertFpFormat::Nvfp4 : ExpertFpFormat::Mxfp8;
      if (cards.find(two ? '2' : '1') == std::string::npos ||
          formats.find(format == ExpertFpFormat::Nvfp4 ? "nvfp4" : "mxfp8") == std::string::npos)
        continue;
      const uint32_t inter = two ? D::inter / 2 : D::inter;
      const uint32_t K = gate_up ? D::hidden : inter, N = gate_up ? 2 * inter : D::hidden;
      const std::string v = two ? ink::tp_prefill_expert(format, gate_up) : ink::prefill_expert(format, gate_up);
      const std::string pa = a_dir + "/" + v + ".bin", pb = b_dir + "/" + v + ".bin";
      if (!std::ifstream(pb).good()) continue;
      l0::Module ma(ctx, pa), mb(ctx, pb);
      l0::Kernel ks[2] = {ma.kernel("pf_moe_q4gemm"), mb.kernel("pf_moe_q4gemm")};
      std::mt19937 rng(K + unsigned(format));
      const auto w = random_fp_blocks(format, K, N, E, rng);
      const auto wd = upload_to(ctx, list, w.data(), w.size() * 4);
      const auto check = [&](const std::vector<uint32_t>& items, uint32_t S, const char* what, bool timed) {
        const uint32_t I = uint32_t(items.size() / 4);
        std::vector<uint16_t> x(size_t(S) * K);
        std::normal_distribution<float> nd(0.f, 1.f);
        for (auto& f : x) f = common::f32_to_bf16(nd(rng));
        const auto xd = upload_to(ctx, list, x.data(), x.size() * 2), id = upload_to(ctx, list, items.data(), items.size() * 4);
        const size_t bytes = size_t(S) * N * 2;
        l0::Mem out[2] = {{ctx, l0::MemKind::Device, bytes}, {ctx, l0::MemKind::Device, bytes}};
        std::vector<uint16_t> y[2];
        for (int j = 0; j < 2; ++j) {
          list.fill(out[j].ptr(), 0x5A5A5A5Au, bytes);
          ks[j].group_size(ink::kPrefillExpertGroup);
          ks[j].arg_ptr(0, id.ptr());
          ks[j].arg_ptr(1, xd.ptr());
          ks[j].arg_ptr(2, wd.ptr());
          ks[j].arg_ptr(3, nullptr);
          ks[j].arg_ptr(4, out[j].ptr());
          list.launch(ks[j], N / 128, I);
          y[j].resize(bytes / 2);
          list.copy(y[j].data(), out[j].ptr(), bytes);
        }
        size_t differ = 0, written = 0;
        for (size_t i = 0; i < y[0].size(); ++i) {
          differ += y[0][i] != y[1][i];
          written += y[0][i] != 0x5A5A;
        }
        CHECK(written > y[0].size() / 4);
        std::printf("%s %s: %u items, %u rows: %zu of %zu words differ", v.c_str(), what, I, S, differ, y[0].size());
        if (timed) {
          l0::CmdList l[2] = {l0::CmdList::regular(ctx), l0::CmdList::regular(ctx)};
          for (int j = 0; j < 2; ++j) {
            for (uint32_t i = 0; i < L; ++i) l[j].launch(ks[j], N / 128, I);
            l[j].close();
          }
          const auto t = time_pairs(queue, fence, l[0], l[1], L);
          std::printf("; %.1f -> %.1f us (%.4fx)", t[0], t[1], t[2]);
        }
        std::printf("\n");
        std::fflush(stdout);
        CHECK_EQ(differ, size_t(0));
      };
      std::vector<uint32_t> items;
      uint32_t S = 0, e = 0;
      for (const uint32_t r : {256u, 224u, 192u, 160u, 128u, 96u, 64u, 32u, 8u, 15u, 24u, 33u, 40u, 100u, 255u}) {
        items.insert(items.end(), {e++, S, r, 0u});
        S += (r + 31) / 32 * 32;
      }
      items.insert(items.end(), {0xFFFFFFFFu, 0u, 0u, 0u});
      check(items, S, "short items", false);
      for (const uint32_t C : chunks) {
        const Routed o = route_items(C, rng);
        check(o.items, uint32_t(o.row_tok.size()), ("a chunk of " + std::to_string(C)).c_str(), true);
      }
      ++ran;
    }
  if (cards.find('2') != std::string::npos && formats.find("nvfp4") != std::string::npos)
    ran += i8_gate_up_against(ctx, b_dir, a_dir, chunks);
  if (!ran) std::printf("SKIP: %s has none of the expert GEMMs\n", b_dir.c_str());
  return ran ? 0 : 77;
}
}  // namespace

int main(int argc, char** argv) {
  l0::Context ctx(0);
  if (argc > 1 && std::strcmp(argv[1], "--bench") == 0) return bench(ctx);
  if (argc > 1 && std::strcmp(argv[1], "--bench-i8") == 0) return bench_i8(ctx);
  if (argc > 2 && std::strcmp(argv[1], "--against") == 0) {
    std::string a_dir = kernels::kernel_dir(), formats = "nvfp4,mxfp8", cards = "1,2";
    std::vector<uint32_t> chunks = {2048, 4096, 8192};
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--a-dir") a_dir = v;
      else if (k == "--formats") formats = v;
      else if (k == "--cards") cards = v;
      else if (k == "--rows") {
        chunks.clear();
        std::stringstream in(v);
        for (std::string r; std::getline(in, r, ',');) chunks.push_back(uint32_t(std::stoul(r)));
      }
    }
    return gemms_against(ctx, argv[2], a_dir, chunks, formats, cards);
  }
  auto list = l0::CmdList::immediate(ctx);
  const auto upload = [&](const auto& v) {
    l0::Mem mem(ctx, l0::MemKind::Device, v.size() * sizeof(v[0]));
    list.copy(mem.ptr(), v.data(), mem.size());
    return mem;
  };
  std::vector<uint16_t> x(rows * D::hidden), h(rows * D::inter);
  for (uint32_t r = 0; r < rows; ++r) {
    x[r * D::hidden] = common::f32_to_bf16(float(r % 13 + 1));
    x[r * D::hidden + 65] = common::f32_to_bf16(float(r % 7 + 1) / 16.f);
  }
  std::vector<uint16_t> y(rows * D::hidden);   // the GEMMs' bf16 rows (gate||up's 2 x inter = hidden wide)
  auto input = upload(x), hidden = upload(h), output = upload(y);
  const auto items = upload(std::array<uint32_t, 8>{0, 0, 32, 0, 0, 32, 32, 0});
  const auto header = upload(std::array<uint32_t, 4>{rows / 32, 0, rows, rows});   // the sort's header: rows tiled
  const auto gemm = [&](const std::string& name, const void* a, const l0::Mem& w, void* out) {
    l0::Module module(ctx, kernels::path(name));
    auto k = module.kernel("pf_moe_q4gemm");
    k.group_size(ink::kPrefillExpertGroup);
    k.arg_ptr(0, items.ptr());
    k.arg_ptr(1, a);
    k.arg_ptr(2, w.ptr());
    k.arg_ptr(3, nullptr);
    k.arg_ptr(4, out);
    list.launch(k, D::hidden / 128, 2);
  };
  for (auto format : {ExpertFpFormat::Nvfp4, ExpertFpFormat::Mxfp8}) {
    const auto gu = matrix(format, D::hidden, 2 * D::inter);
    const auto dn = matrix(format, D::inter, D::hidden);
    auto wgu = upload(gu.words), wdn = upload(dn.words);
    gemm(ink::prefill_expert(format, true), input.ptr(), wgu, output.ptr());
    {
      l0::Module module(ctx, kernels::path(std::string(ink::kPrefillMoe)));
      auto k = module.kernel("ink_prefill_swiglu");
      k.group_size(96);
      k.arg_ptr(0, output.ptr());
      k.arg_ptr(1, header.ptr());
      k.arg_ptr(2, hidden.ptr());
      list.launch(k, D::inter / (4 * 96), rows);
    }
    gemm(ink::prefill_expert(format, false), hidden.ptr(), wdn, output.ptr());
    list.copy(h.data(), hidden.ptr(), hidden.size());
    list.copy(y.data(), output.ptr(), output.size());
    for (uint32_t r = 0; r < rows; ++r) {
      for (uint32_t i = 0; i < D::inter; ++i) {
        const uint32_t n = i / 16 * 32 + i % 16;
        // The SwiGLU reads the gate||up GEMM's sums rounded to bf16.
        const float g = common::bf16_to_f32(common::f32_to_bf16(dot(gu, n, x.data() + r * D::hidden)));
        const float u = common::bf16_to_f32(common::f32_to_bf16(dot(gu, n + 16, x.data() + r * D::hidden)));
        const float capped_g = std::tanh(g / D::gate_cap) * D::gate_cap;
        const float capped_u = std::tanh(u / D::up_cap) * D::up_cap;
        const auto expected = common::f32_to_bf16(capped_g * (1.f / (1.f + std::exp(-g))) * capped_u);
        // The kernel's two exps and one divide land within one bf16 step of tanh / exp / divide each.
        const auto actual = h[r * D::inter + i];
        if (std::abs(int(actual) - int(expected)) > 1)
          std::fprintf(stderr, "format %u row %u column %u g %.9g u %.9g actual %04x expected %04x\n",
                       unsigned(format), r, i, g, u, unsigned(actual), unsigned(expected));
        CHECK(std::abs(int(actual) - int(expected)) <= 1);
      }
      for (uint32_t i = 0; i < D::hidden; ++i)
        CHECK_EQ(y[r * D::hidden + i], common::f32_to_bf16(dot(dn, i, h.data() + r * D::inter)));
    }
  }

  std::array<float, 3 * D::experts> logits{};
  std::array<float, D::experts> bias{};
  for (uint32_t i = 0; i < logits.size(); ++i) logits[i] = float(int(i * 13 % 51) - 25) / 8.f;
  for (uint32_t i = 0; i < bias.size(); ++i) bias[i] = float(i % 9) / 32.f;
  auto ld = upload(logits), bd = upload(bias);
  std::array<std::array<uint32_t, 32>, 3> route{};
  auto rd = upload(route);
  l0::Module module(ctx, kernels::path(ink::route()));
  auto k = module.kernel("kol_route");
  k.group_size(128);
  k.arg_ptr(0, ld.ptr());
  k.arg_ptr(1, bd.ptr());
  k.arg_ptr(2, rd.ptr());
  list.launch(k, 1, 3);
  list.copy(route.data(), rd.ptr(), rd.size());
  k.arg_ptr(0, static_cast<float*>(ld.ptr()) + D::experts);
  list.launch(k, 1, 1);
  std::array<uint32_t, 32> single{};
  list.copy(single.data(), rd.ptr(), sizeof(single));
  for (uint32_t i = 0; i < 2 * D::top_k; ++i) CHECK_EQ(route[1][i], single[i]);
  for (const uint32_t N : {2304u, 1152u})
    for (const auto& g : s4_gemms(N)) check_s4(ctx, list, g);
  std::puts("Inkling prompt expert GEMMs match the decoded-weight twin and routing matches decode");
}
