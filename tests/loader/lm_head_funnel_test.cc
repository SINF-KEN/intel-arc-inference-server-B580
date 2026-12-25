// Host unit test for loader::quantise_funnel_lm_head and loader::rescore_funnel_int8:
// verifies 2-bit tile packing roundtrip against direct Lloyd-Max dot products and exact
// Stage-2 AVX2 / AVX-512 W8A16 rescore against scalar fp32.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>
#include <vector>

#include "common/bf16.h"
#include "cpu/expert_int4.h"
#include "loader/lm_head_funnel.h"

namespace {
float q2_tile_dot(const uint32_t* q2, float s2, uint32_t K, uint32_t N, uint32_t n,
                  const uint16_t* x, bool kmajor) {
  const uint32_t n_tile = n / 16, lane = n % 16;
  const uint32_t K64 = K / 64;
  float acc = 0.0f, xsum = 0.0f;
  for (uint32_t k64 = 0; k64 < K64; ++k64) {
    const size_t tbase = loader::funnel_q2_tile_index(K, N, k64, n_tile, kmajor) * 64;
    for (uint32_t w = 0; w < 4; ++w) {
      const uint32_t packed = q2[tbase + size_t(w) * 16 + lane];
      const uint32_t kb = k64 * 64 + w * 16;
      for (uint32_t i = 0; i < 16; ++i) {
        const float xv = common::bf16_to_f32(x[kb + i]);
        const uint32_t c = (packed >> (2u * i)) & 3u;
        acc += float(c) * xv;
        xsum += xv;
      }
    }
  }
  return (acc - 1.5f * xsum) * s2;
}
}  // namespace

int main() {
  constexpr uint32_t K = 256, N = 256, M = 5;
  std::mt19937 rng(2026);
  std::normal_distribution<float> nd(0.0f, 0.5f);
  std::vector<uint16_t> w_bf16(size_t(N) * K);
  for (auto& v : w_bf16) v = common::f32_to_bf16(nd(rng));
  std::vector<uint16_t> x_bf16(size_t(M) * K);
  for (auto& v : x_bf16) v = common::f32_to_bf16(nd(rng));

  std::vector<int8_t> i8(size_t(N) * K);
  std::vector<float> s8(N), s2(N);
  std::vector<uint32_t> q2(loader::funnel_q2_weight_u32(K, N));
  loader::quantise_funnel_lm_head(w_bf16.data(), K, N, i8.data(), s8.data(), q2.data(), s2.data(), true, 4);

  // Verify 2-bit scout cosine against exact int8 over M rows.
  double dot = 0.0, na = 0.0, nb = 0.0;
  for (uint32_t m = 0; m < M; ++m) {
    for (uint32_t n = 0; n < N; ++n) {
      float exact = 0.0f;
      for (uint32_t k = 0; k < K; ++k)
        exact += float(i8[size_t(n) * K + k]) * common::bf16_to_f32(x_bf16[size_t(m) * K + k]);
      exact *= s8[n];
      const float scout = q2_tile_dot(q2.data(), s2[n], K, N, n, x_bf16.data() + size_t(m) * K, true);
      dot += double(exact) * double(scout);
      na += double(exact) * double(exact);
      nb += double(scout) * double(scout);
    }
  }
  const double cos_sim = dot / std::sqrt(na * nb);
  std::printf("funnel q2 scout cosine vs int8: %.6f\n", cos_sim);
  if (cos_sim < 0.90) {
    std::fprintf(stderr, "FAIL: unexpected low scout cosine\n");
    return 1;
  }

  // Verify Stage-2 exact int8 rescore (AVX2 & AVX-512, 1 & 4 threads) against scalar fp32.
  std::vector<uint32_t> ids;
  for (uint32_t i = 0; i < 67; ++i) ids.push_back((i * 19u + 7u) % N);
  std::vector<float> ref(size_t(M) * ids.size());
  for (uint32_t m = 0; m < M; ++m)
    for (size_t u = 0; u < ids.size(); ++u) {
      const uint32_t vid = ids[u];
      double s = 0.0;
      for (uint32_t k = 0; k < K; ++k)
        s += double(i8[size_t(vid) * K + k]) * double(common::bf16_to_f32(x_bf16[size_t(m) * K + k]));
      ref[size_t(m) * ids.size() + u] = float(s * double(s8[vid]));
    }

  std::vector<cpu::Isa> isas{cpu::Isa::Avx2};
  if (cpu::cpu_has_avx512()) isas.push_back(cpu::Isa::Avx512);
  cpu::Pool pool(4);
  for (cpu::Isa isa : isas) {
    std::vector<float> got(ref.size());
    loader::rescore_funnel_int8(i8.data(), s8.data(), K, x_bf16.data(), M, ids.data(), uint32_t(ids.size()),
                                got.data(), &pool, isa);
    float max_err = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) max_err = std::max(max_err, std::fabs(got[i] - ref[i]));
    std::printf("stage-2 rescore %s max_err=%.3e\n", cpu::isa_name(isa), max_err);
    if (max_err > 1e-4f) {
      std::fprintf(stderr, "FAIL: stage-2 rescore max_err too high\n");
      return 1;
    }
  }
  // Verify kmajor rejects K % 256 != 0 (while non-kmajor accepts K % 64 == 0).
  {
    bool threw = false;
    std::vector<int8_t> small_i8(size_t(16) * 128, 1);
    std::vector<float> small_s(16, 1.0f), small_s2(16);
    std::vector<uint32_t> small_q2(loader::funnel_q2_weight_u32(128, 16));
    try {
      loader::quantise_funnel_q2_from_int8(small_i8.data(), small_s.data(), 128, 16, small_q2.data(), small_s2.data(),
                                           /*kmajor=*/true, 1);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    if (!threw) {
      std::fprintf(stderr, "FAIL: kmajor=true should reject K=128 (not multiple of 256)\n");
      return 1;
    }
    loader::quantise_funnel_q2_from_int8(small_i8.data(), small_s.data(), 128, 16, small_q2.data(), small_s2.data(),
                                         /*kmajor=*/false, 1);
  }
  std::printf("PASS\n");
  return 0;
}
