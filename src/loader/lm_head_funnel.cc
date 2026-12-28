#include "loader/lm_head_funnel.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "common/bf16.h"
#include "cpu/expert_int4.h"
#include "loader/lm_head_int8.h"

namespace loader {
namespace {

void quantise_row_q2(const int8_t* qr, float s8, uint32_t K, uint32_t n, uint32_t N,
                     uint32_t* out_q2_tiled, float* out_s2, bool kmajor) {
  double sum_sq = 0.0;
  for (uint32_t k = 0; k < K; ++k) {
    const double v = double(qr[k]);
    sum_sq += v * v;
  }
  float sc_q = float(std::sqrt(sum_sq / double(K) + 1e-12)) * 0.9957f;
  // Two Lloyd-Max least-squares refinements over symmetric 4-level codebook {-1.5, -0.5, +0.5, +1.5}.
  for (int it = 0; it < 2; ++it) {
    const float inv_i = sc_q > 1e-12f ? 1.0f / sc_q : 0.0f;
    double num = 0.0, den = 0.0;
    for (uint32_t k = 0; k < K; ++k) {
      const float fv = float(qr[k]);
      const float x = fv * inv_i;
      const float qv = x < -1.0f ? -1.5f : (x < 0.0f ? -0.5f : (x < 1.0f ? 0.5f : 1.5f));
      num += double(fv) * double(qv);
      den += double(qv) * double(qv);
    }
    if (den > 1e-12 && num > 0.0) sc_q = float(num / den);
  }
  const float inv = sc_q > 1e-12f ? 1.0f / sc_q : 0.0f;
  out_s2[n] = sc_q * s8;

  const uint32_t n_tile = n / 16, lane = n % 16;
  const uint32_t K64 = K / 64;
  for (uint32_t k64 = 0; k64 < K64; ++k64) {
    const size_t tbase = funnel_q2_tile_index(K, N, k64, n_tile, kmajor) * 64;
    for (uint32_t w = 0; w < 4; ++w) {
      uint32_t packed = 0;
      const uint32_t kb = k64 * 64 + w * 16;
      for (uint32_t i = 0; i < 16; ++i) {
        const float x = float(qr[kb + i]) * inv;
        const uint32_t c = x < -1.0f ? 0u : (x < 0.0f ? 1u : (x < 1.0f ? 2u : 3u));
        packed |= c << (2u * i);
      }
      out_q2_tiled[tbase + size_t(w) * 16 + lane] = packed;
    }
  }
}

void run_threads(uint32_t N, unsigned threads, auto&& body) {
  if (threads == 0) threads = std::max(1u, std::thread::hardware_concurrency());
  const uint32_t nt = std::min(threads, std::max(1u, N / 16));
  if (nt <= 1) {
    body(0u, N);
    return;
  }
  std::vector<std::thread> workers;
  workers.reserve(nt - 1);
  const uint32_t tiles = N / 16;
  const uint32_t step = (tiles + nt - 1) / nt;
  for (uint32_t t = 1; t < nt; ++t) {
    const uint32_t n0 = std::min(N, t * step * 16);
    const uint32_t n1 = std::min(N, (t + 1) * step * 16);
    if (n0 >= n1) break;
    workers.emplace_back([&, n0, n1] { body(n0, n1); });
  }
  body(0u, std::min(N, step * 16));
  for (auto& w : workers) w.join();
}

// Stage-2 exact W8A16 dot products on host RAM (AVX2 and AVX-512), accumulating 4 candidate rows per pass
// so x[m][k] is loaded once per 4 vocabulary rows.
void dot_i8_avx2(const int8_t* w_i8, const float* s8, uint32_t K, const float* x_f32, uint32_t M,
                 const uint32_t* ids, uint32_t u0, uint32_t u1, float* out, uint32_t n_cand) {
  for (uint32_t u = u0; u < u1; ++u) {
    const uint32_t vid = ids[u];
    const int8_t* wr = w_i8 + size_t(vid) * K;
    const float sc = s8[vid];
    for (uint32_t m = 0; m < M; ++m) {
      const float* xr = x_f32 + size_t(m) * K;
      __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
      for (uint32_t k = 0; k < K; k += 16) {
        const __m128i b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k));
        const __m256 w0 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(b));
        const __m256 w1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(b, 8)));
        acc0 = _mm256_fmadd_ps(w0, _mm256_loadu_ps(xr + k), acc0);
        acc1 = _mm256_fmadd_ps(w1, _mm256_loadu_ps(xr + k + 8), acc1);
      }
      const __m256 sum = _mm256_add_ps(acc0, acc1);
      const __m128 lo = _mm256_castps256_ps128(sum);
      const __m128 hi = _mm256_extractf128_ps(sum, 1);
      __m128 s4 = _mm_add_ps(lo, hi);
      s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
      s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
      out[size_t(m) * n_cand + u] = _mm_cvtss_f32(s4) * sc;
    }
  }
}

#define B70_FUNNEL_AVX512 __attribute__((target("avx512f,avx512bw")))

template <uint32_t MR>
B70_FUNNEL_AVX512 void dot_i8_4rows_avx512(const int8_t* w0, const int8_t* w1, const int8_t* w2, const int8_t* w3,
                                           float sc0, float sc1, float sc2, float sc3,
                                           uint32_t K, const float* x_f32, float* out, uint32_t u, uint32_t n_cand) {
  __m512 a0[MR], a1[MR], a2[MR], a3[MR];
  for (uint32_t m = 0; m < MR; ++m) {
    a0[m] = _mm512_setzero_ps();
    a1[m] = _mm512_setzero_ps();
    a2[m] = _mm512_setzero_ps();
    a3[m] = _mm512_setzero_ps();
  }
  for (uint32_t k = 0; k < K; k += 16) {
    if ((k & 63u) == 0 && k + 256 < K) {
      _mm_prefetch(reinterpret_cast<const char*>(w0 + k + 256), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(w1 + k + 256), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(w2 + k + 256), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(w3 + k + 256), _MM_HINT_T0);
    }
    const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w0 + k))));
    const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w1 + k))));
    const __m512 f2 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w2 + k))));
    const __m512 f3 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(w3 + k))));
    for (uint32_t m = 0; m < MR; ++m) {
      const __m512 xv = _mm512_loadu_ps(x_f32 + size_t(m) * K + k);
      a0[m] = _mm512_fmadd_ps(f0, xv, a0[m]);
      a1[m] = _mm512_fmadd_ps(f1, xv, a1[m]);
      a2[m] = _mm512_fmadd_ps(f2, xv, a2[m]);
      a3[m] = _mm512_fmadd_ps(f3, xv, a3[m]);
    }
  }
  for (uint32_t m = 0; m < MR; ++m) {
    out[size_t(m) * n_cand + u + 0] = _mm512_reduce_add_ps(a0[m]) * sc0;
    out[size_t(m) * n_cand + u + 1] = _mm512_reduce_add_ps(a1[m]) * sc1;
    out[size_t(m) * n_cand + u + 2] = _mm512_reduce_add_ps(a2[m]) * sc2;
    out[size_t(m) * n_cand + u + 3] = _mm512_reduce_add_ps(a3[m]) * sc3;
  }
}

B70_FUNNEL_AVX512 void dot_i8_avx512(const int8_t* w_i8, const float* s8, uint32_t K, const float* x_f32, uint32_t M,
                                     const uint32_t* ids, uint32_t u0, uint32_t u1, float* out, uint32_t n_cand) {
  uint32_t u = u0;
  for (; u + 4 <= u1; u += 4) {
    if (u + 8 <= u1) {
      for (uint32_t p = 4; p < 8; ++p) {
        const char* np = reinterpret_cast<const char*>(w_i8 + size_t(ids[u + p]) * K);
        _mm_prefetch(np + 0, _MM_HINT_T0);
        _mm_prefetch(np + 64, _MM_HINT_T0);
        _mm_prefetch(np + 128, _MM_HINT_T0);
        _mm_prefetch(np + 192, _MM_HINT_T0);
      }
    }
    const uint32_t i0 = ids[u + 0], i1 = ids[u + 1], i2 = ids[u + 2], i3 = ids[u + 3];
    const int8_t *w0 = w_i8 + size_t(i0) * K, *w1 = w_i8 + size_t(i1) * K;
    const int8_t *w2 = w_i8 + size_t(i2) * K, *w3 = w_i8 + size_t(i3) * K;
    const float sc0 = s8[i0], sc1 = s8[i1], sc2 = s8[i2], sc3 = s8[i3];
    for (uint32_t m0 = 0; m0 < M;) {
      const uint32_t rem = M - m0;
      if (rem >= 4) {
        dot_i8_4rows_avx512<4>(w0, w1, w2, w3, sc0, sc1, sc2, sc3, K, x_f32 + size_t(m0) * K,
                               out + size_t(m0) * n_cand, u, n_cand);
        m0 += 4;
      } else if (rem == 3) {
        dot_i8_4rows_avx512<3>(w0, w1, w2, w3, sc0, sc1, sc2, sc3, K, x_f32 + size_t(m0) * K,
                               out + size_t(m0) * n_cand, u, n_cand);
        m0 += 3;
      } else if (rem == 2) {
        dot_i8_4rows_avx512<2>(w0, w1, w2, w3, sc0, sc1, sc2, sc3, K, x_f32 + size_t(m0) * K,
                               out + size_t(m0) * n_cand, u, n_cand);
        m0 += 2;
      } else {
        dot_i8_4rows_avx512<1>(w0, w1, w2, w3, sc0, sc1, sc2, sc3, K, x_f32 + size_t(m0) * K,
                               out + size_t(m0) * n_cand, u, n_cand);
        m0 += 1;
      }
    }
  }
  for (; u < u1; ++u) {
    const uint32_t vid = ids[u];
    const int8_t* wr = w_i8 + size_t(vid) * K;
    const float sc = s8[vid];
    for (uint32_t m = 0; m < M; ++m) {
      const float* xr = x_f32 + size_t(m) * K;
      __m512 acc0 = _mm512_setzero_ps(), acc1 = _mm512_setzero_ps();
      for (uint32_t k = 0; k < K; k += 32) {
        const __m512 f0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k))));
        const __m512 f1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(wr + k + 16))));
        acc0 = _mm512_fmadd_ps(f0, _mm512_loadu_ps(xr + k), acc0);
        acc1 = _mm512_fmadd_ps(f1, _mm512_loadu_ps(xr + k + 16), acc1);
      }
      out[size_t(m) * n_cand + u] = _mm512_reduce_add_ps(_mm512_add_ps(acc0, acc1)) * sc;
    }
  }
}

struct RescoreCtx {
  const int8_t* w_i8;
  const float* s8;
  const float* x_f32;
  const uint32_t* ids;
  float* out;
  uint32_t K, M, n_cand;
  bool avx512;
  alignas(64) std::atomic<uint32_t> next{0};
};

void rescore_worker(void* p, unsigned, unsigned) {
  RescoreCtx& c = *static_cast<RescoreCtx*>(p);
  constexpr uint32_t kChunk = 16;
  for (uint32_t u0; (u0 = c.next.fetch_add(kChunk, std::memory_order_relaxed)) < c.n_cand;) {
    const uint32_t u1 = std::min(u0 + kChunk, c.n_cand);
    if (c.avx512) dot_i8_avx512(c.w_i8, c.s8, c.K, c.x_f32, c.M, c.ids, u0, u1, c.out, c.n_cand);
    else dot_i8_avx2(c.w_i8, c.s8, c.K, c.x_f32, c.M, c.ids, u0, u1, c.out, c.n_cand);
  }
}

}  // namespace

void quantise_funnel_lm_head(const uint16_t* w_bf16, uint32_t K, uint32_t N,
                             int8_t* out_i8, float* out_s8,
                             uint32_t* out_q2_tiled, float* out_s2,
                             bool kmajor, unsigned threads) {
  const uint32_t k_align = kmajor ? 64u * kFunnelQ2KBlock : 64u;
  if (K == 0 || K % k_align != 0 || N == 0 || N % 16 != 0)
    throw std::invalid_argument("quantise_funnel_lm_head: K % " + std::to_string(k_align) +
                                " == 0 and N % 16 == 0 required");
  run_threads(N, threads, [&](uint32_t n0, uint32_t n1) {
    for (uint32_t n = n0; n < n1; ++n) {
      int8_t* qr = out_i8 + size_t(n) * K;
      const float sc8 = quantise_row_int8(w_bf16 + size_t(n) * K, K, qr);
      out_s8[n] = sc8;
      quantise_row_q2(qr, sc8, K, n, N, out_q2_tiled, out_s2, kmajor);
    }
  });
}

void quantise_funnel_q2_from_int8(const int8_t* w_i8, const float* s8, uint32_t K, uint32_t N,
                                  uint32_t* out_q2_tiled, float* out_s2,
                                  bool kmajor, unsigned threads) {
  const uint32_t k_align = kmajor ? 64u * kFunnelQ2KBlock : 64u;
  if (K == 0 || K % k_align != 0 || N == 0 || N % 16 != 0)
    throw std::invalid_argument("quantise_funnel_q2_from_int8: K % " + std::to_string(k_align) +
                                " == 0 and N % 16 == 0 required");
  run_threads(N, threads, [&](uint32_t n0, uint32_t n1) {
    for (uint32_t n = n0; n < n1; ++n)
      quantise_row_q2(w_i8 + size_t(n) * K, s8[n], K, n, N, out_q2_tiled, out_s2, kmajor);
  });
}

void quantise_funnel_q2_from_bf16(const uint16_t* w_bf16, uint32_t K, uint32_t N,
                                  uint32_t* out_q2_tiled, float* out_s2,
                                  bool kmajor, unsigned threads) {
  const uint32_t k_align = kmajor ? 64u * kFunnelQ2KBlock : 64u;
  if (K == 0 || K % k_align != 0 || N == 0 || N % 16 != 0)
    throw std::invalid_argument("quantise_funnel_q2_from_bf16: K % " + std::to_string(k_align) +
                                " == 0 and N % 16 == 0 required");
  run_threads(N, threads, [&](uint32_t n0, uint32_t n1) {
    std::vector<int8_t> qr(K);
    for (uint32_t n = n0; n < n1; ++n) {
      const float sc8 = quantise_row_int8(w_bf16 + size_t(n) * K, K, qr.data());
      quantise_row_q2(qr.data(), sc8, K, n, N, out_q2_tiled, out_s2, kmajor);
    }
  });
}

void rescore_funnel_int8(const int8_t* w_i8, const float* s8, uint32_t K,
                         const uint16_t* x_bf16, uint32_t M,
                         const uint32_t* cand_ids, uint32_t n_cand,
                         float* out_scores, cpu::Pool* pool, cpu::Isa isa) {
  if (K == 0 || K % 32 != 0) throw std::invalid_argument("rescore_funnel_int8: K % 32 == 0 required");
  if (M == 0 || n_cand == 0) return;
  if (isa == cpu::Isa::Avx512 && !cpu::cpu_has_avx512())
    throw std::runtime_error("rescore_funnel_int8: this CPU has no AVX-512");
  thread_local std::vector<float> x_f32;
  x_f32.resize(size_t(M) * K);
  for (size_t i = 0; i < size_t(M) * K; ++i) x_f32[i] = common::bf16_to_f32(x_bf16[i]);
  RescoreCtx ctx;
  ctx.w_i8 = w_i8;
  ctx.s8 = s8;
  ctx.x_f32 = x_f32.data();
  ctx.ids = cand_ids;
  ctx.out = out_scores;
  ctx.K = K;
  ctx.M = M;
  ctx.n_cand = n_cand;
  ctx.avx512 = isa == cpu::Isa::Avx512;
  if (pool) pool->run(rescore_worker, &ctx);
  else rescore_worker(&ctx, 0, 1);
}

}  // namespace loader
