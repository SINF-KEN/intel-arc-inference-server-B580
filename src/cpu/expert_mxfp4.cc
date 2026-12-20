#include "cpu/expert_mxfp4.h"

#include <immintrin.h>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <mutex>
#include <cstring>

#include "common/bf16.h"

namespace cpu {
namespace {

// Standard OCP FP4 E2M1 lookup table:
//   0..7:  +0.0, +0.5, +1.0, +1.5, +2.0, +3.0, +4.0, +6.0
//   8..15: -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0
alignas(64) constexpr float kE2m1F32[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f,
};

// Same E2M1 values multiplied by 2 as int8 so every value is exact in [-12, +12].
// AVX-512 / AVX2 unpack 32 E2M1 nibbles via vpshufb and multiply by 0.5 once per row.
alignas(64) constexpr int8_t kE2m1X2[16] = {
    0,  1,  2,  3,  4,  6,  8,  12,
    0, -1, -2, -3, -4, -6, -8, -12,
};

inline float ue8m0_to_f32(uint8_t s) {
  const uint32_t bits = uint32_t(s) << 23;
  float f = 0.0f;
  std::memcpy(&f, &bits, 4);
  return f;
}

inline float clamped_relu2_pos_bf16(float x, float clamp_scale, float inv_clamp) {
  if (x <= 0.0f) return 0.0f;
  const float c = clamp_scale * std::tanh(x * inv_clamp);
  const float cb = common::bf16_to_f32(common::f32_to_bf16(c));
  if (cb <= 0.0f) return 0.0f;
  return common::bf16_to_f32(common::f32_to_bf16(cb * cb));
}

// De-interleave x[0..K) into per-32-block even/odd halves (16 even floats, 16 odd floats)
// so MXFP4 low/high nibble lookups align directly with x without unpack instructions.
void pack_x_even_odd(const float* __restrict x, uint32_t K, float* __restrict x_ev, float* __restrict x_od) {
  const uint32_t blocks = K >> 5;
  for (uint32_t b = 0; b < blocks; ++b) {
    const float* xb = x + (b << 5);
    float* ev = x_ev + (b << 4);
    float* od = x_od + (b << 4);
    for (uint32_t p = 0; p < 16; ++p) {
      ev[p] = xb[2 * p];
      od[p] = xb[2 * p + 1];
    }
  }
}

// --- AVX2 dot product against packed even/odd x ---
float dot_mxfp4_avx2_packed(const uint8_t* __restrict q, const uint8_t* __restrict s,
                            const float* __restrict x_ev, const float* __restrict x_od, uint32_t K) {
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2));
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  __m256 acc0 = _mm256_setzero_ps();
  __m256 acc1 = _mm256_setzero_ps();

  const uint32_t blocks = K >> 5;
  for (uint32_t b = 0; b < blocks; ++b) {
    const __m256 vsc = _mm256_castsi256_ps(_mm256_set1_epi32(int(uint32_t(s[b]) << 23)));
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + (b << 4)));
    const __m128i lo_val = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, mask_lo));
    const __m128i hi_val = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo));

    const float* ev = x_ev + (b << 4);
    const float* od = x_od + (b << 4);
    __m256 p0 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo_val)), _mm256_loadu_ps(ev));
    __m256 p1 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo_val, 8))), _mm256_loadu_ps(ev + 8));
    __m256 p2 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi_val)), _mm256_loadu_ps(od));
    __m256 p3 = _mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi_val, 8))), _mm256_loadu_ps(od + 8));

    acc0 = _mm256_fmadd_ps(_mm256_add_ps(p0, p2), vsc, acc0);
    acc1 = _mm256_fmadd_ps(_mm256_add_ps(p1, p3), vsc, acc1);
  }
  __m256 sum = _mm256_add_ps(acc0, acc1);
  __m128 lo = _mm256_castps256_ps128(sum);
  __m128 hi = _mm256_extractf128_ps(sum, 1);
  __m128 s4 = _mm_add_ps(lo, hi);
  s4 = _mm_add_ps(s4, _mm_movehl_ps(s4, s4));
  s4 = _mm_add_ss(s4, _mm_shuffle_ps(s4, s4, 1));
  return _mm_cvtss_f32(s4) * 0.5f;
}

// --- AVX-512 4-row dot product against packed even/odd x (no unpack, branchless UE8M0) ---
__attribute__((target("avx512f,avx512bw,avx512vl")))
void dot4_mxfp4_avx512_packed(const uint8_t* __restrict q, const uint8_t* __restrict s,
                              uint32_t q_stride, uint32_t s_stride, const float* __restrict x_ev,
                              const float* __restrict x_od, uint32_t K, float out[4]) {
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2));
  const __m128i mask_lo = _mm_set1_epi8(0x0F);

  __m512 acc0 = _mm512_setzero_ps();
  __m512 acc1 = _mm512_setzero_ps();
  __m512 acc2 = _mm512_setzero_ps();
  __m512 acc3 = _mm512_setzero_ps();

  const uint8_t* q0 = q;
  const uint8_t* q1 = q + q_stride;
  const uint8_t* q2 = q + size_t(2) * q_stride;
  const uint8_t* q3 = q + size_t(3) * q_stride;
  const uint8_t* s0 = s;
  const uint8_t* s1 = s + s_stride;
  const uint8_t* s2 = s + size_t(2) * s_stride;
  const uint8_t* s3 = s + size_t(3) * s_stride;

  const uint32_t blocks = K >> 5;
  for (uint32_t b = 0; b < blocks; ++b) {
    const uint32_t boff = b << 4;
    const __m512 x0 = _mm512_loadu_ps(x_ev + boff);
    const __m512 x1 = _mm512_loadu_ps(x_od + boff);

#define M5_DO_ROW(QR, SB, ACC)                                                                           \
  do {                                                                                                   \
    const __m512 vsc = _mm512_castsi512_ps(_mm512_set1_epi32(int(uint32_t(SB) << 23)));                  \
    const __m128i bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>((QR) + boff));                \
    const __m128i lo_val = _mm_shuffle_epi8(lut, _mm_and_si128(bytes, mask_lo));                         \
    const __m128i hi_val = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(bytes, 4), mask_lo));      \
    const __m512 w0 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo_val));                                  \
    const __m512 w1 = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi_val));                                  \
    const __m512 prod = _mm512_fmadd_ps(w1, x1, _mm512_mul_ps(w0, x0));                                  \
    (ACC) = _mm512_fmadd_ps(prod, vsc, (ACC));                                                           \
  } while (0)
    M5_DO_ROW(q0, s0[b], acc0);
    M5_DO_ROW(q1, s1[b], acc1);
    M5_DO_ROW(q2, s2[b], acc2);
    M5_DO_ROW(q3, s3[b], acc3);
#undef M5_DO_ROW
  }
  out[0] = _mm512_reduce_add_ps(acc0) * 0.5f;
  out[1] = _mm512_reduce_add_ps(acc1) * 0.5f;
  out[2] = _mm512_reduce_add_ps(acc2) * 0.5f;
  out[3] = _mm512_reduce_add_ps(acc3) * 0.5f;
}

// x and the doubled E2M1 table are exactly representable in BF16. Start each
// pair at zero, then apply its block exponent with the same FP32 FMA as above.
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void dot4_bf16(const uint8_t* q, const uint8_t* s, const uint16_t* x, uint32_t K, float out[4]) {
  const __m512i table = _mm512_broadcast_i64x4(_mm256_setr_epi16(
      0, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40c0, 0x4100, 0x4140,
      0, -0x4080, -0x4000, -0x3fc0, -0x3f80, -0x3f40, -0x3f00, -0x3ec0));
  __m512 acc[4] = {};
  for (uint32_t b = 0; b < K / 32; ++b) {
    const auto a = (__m512bh)_mm512_loadu_si512(x + b * 32);
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
      const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + r * (K / 2) + b * 16));
      const auto lo = _mm256_cvtepu8_epi16(bytes);
      const auto pairs = _mm256_or_si256(lo, _mm256_slli_epi16(lo, 4));
      const auto ids = _mm512_and_si512(_mm512_cvtepu8_epi16(pairs), _mm512_set1_epi16(15));
      const auto w = (__m512bh)_mm512_permutexvar_epi16(ids, table);
      const auto prod = _mm512_dpbf16_ps(_mm512_setzero_ps(), a, w);
      acc[r] = _mm512_fmadd_ps(prod, _mm512_set1_ps(ue8m0_to_f32(s[r * (K / 32) + b])), acc[r]);
    }
  }
  for (uint32_t r = 0; r < 4; ++r) out[r] = _mm512_reduce_add_ps(acc[r]) * 0.5f;
}

// A first-touch expert still has row-major w2. Gather only live nibbles in
// increasing k order, matching the sparse transposed kernel's block sums.
void raw_sparse_block(const Mxfp4ExpertView& ex, uint32_t b, const uint8_t* nz_t, const float* nz_h,
                      uint32_t nnz, uint32_t latent, uint32_t inter, float* y) {
  const auto stride = _mm256_mullo_epi32(_mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7), _mm256_set1_epi32(inter / 2));
  for (uint32_t j = 0; j < latent; j += 8) {
    auto acc = _mm256_setzero_ps();
    const auto* base = ex.w2_q + size_t(j) * (inter / 2) + b * 16;
    for (uint32_t m = 0; m < nnz; ++m) {
      const auto* word = reinterpret_cast<const int*>(base + (nz_t[m] / 8) * 4);
      const auto v = _mm256_i32gather_epi32(word, stride, 1);
      const auto code = _mm256_and_si256(_mm256_srl_epi32(v, _mm_cvtsi32_si128(4 * (nz_t[m] % 8))),
                                         _mm256_set1_epi32(15));
      const auto w = _mm256_i32gather_ps(kE2m1F32, code, 4);
      acc = _mm256_fmadd_ps(w, _mm256_set1_ps(nz_h[m]), acc);
    }
    float scales[8];
    for (uint32_t k = 0; k < 8; ++k)
      scales[k] = ue8m0_to_f32(ex.w2_s[(j + k) * (inter / 32) + b]) * ex.route_weight;
    _mm256_storeu_ps(y + j, _mm256_fmadd_ps(acc, _mm256_loadu_ps(scales), _mm256_loadu_ps(y + j)));
  }
}

// --- AVX-512 sparse K-outer w2 accumulation for one 32-row block b of one expert ---
// Uses 16 ZMM accumulators (256 output columns per pass, zero register spills) and
// 512-bit vpshufb (4 chunks of 32 cols = 128 weights decoded in 2 instructions).
__attribute__((target("avx512f,avx512bw,avx512vl")))
void sparse_w2_block_avx512(const uint8_t* __restrict w2_q_t, const uint8_t* __restrict w2_s_t,
                            uint32_t b, const uint8_t* __restrict nz_t, const float* __restrict nz_h,
                            uint32_t nnz, uint32_t latent, float route_weight, float* __restrict y_local) {
  const __m512i lut512 = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2)));
  const __m512i mask512 = _mm512_set1_epi8(0x0F);
  const __m128i lut128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2));
  const __m128i mask128 = _mm_set1_epi8(0x0F);

  const uint32_t q_stride = latent >> 1;
  const uint32_t jblocks = latent >> 5;
  const uint32_t i_base = b << 5;
  const uint8_t* s_row = w2_s_t + size_t(b) * latent;
  const __m512 vrw = _mm512_set1_ps(route_weight * 0.5f);

  // Process 8 j-blocks (256 output columns = 16 ZMM accumulators) per pass
  for (uint32_t jb0 = 0; jb0 < jblocks; jb0 += 8) {
    const uint32_t nb = std::min<uint32_t>(8u, jblocks - jb0);
    __m512 acc[16];
    for (uint32_t u = 0; u < nb * 2; ++u) acc[u] = _mm512_setzero_ps();

    const uint32_t col_byte_off = jb0 << 4;
    if (nb == 8) {
      for (uint32_t m = 0; m < nnz; ++m) {
        const uint8_t* rq = w2_q_t + size_t(i_base + nz_t[m]) * q_stride + col_byte_off;
        if (m + 1 < nnz) {
          const uint8_t* nq = w2_q_t + size_t(i_base + nz_t[m + 1]) * q_stride + col_byte_off;
          _mm_prefetch(reinterpret_cast<const char*>(nq), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(nq + 64), _MM_HINT_T0);
        }
        const __m512 vhv = _mm512_set1_ps(nz_h[m]);

        // First 64 bytes -> 4 j-blocks (128 cols -> acc[0..7])
        {
          const __m512i b512 = _mm512_loadu_si512(rq);
          const __m512i lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(b512, mask512));
          const __m512i hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(b512, 4), mask512));
          acc[0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 0))), vhv, acc[0]);
          acc[1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 0))), vhv, acc[1]);
          acc[2] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 1))), vhv, acc[2]);
          acc[3] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 1))), vhv, acc[3]);
          acc[4] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 2))), vhv, acc[4]);
          acc[5] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 2))), vhv, acc[5]);
          acc[6] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 3))), vhv, acc[6]);
          acc[7] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 3))), vhv, acc[7]);
        }
        // Second 64 bytes -> 4 j-blocks (128 cols -> acc[8..15])
        {
          const __m512i b512 = _mm512_loadu_si512(rq + 64);
          const __m512i lo = _mm512_shuffle_epi8(lut512, _mm512_and_si512(b512, mask512));
          const __m512i hi = _mm512_shuffle_epi8(lut512, _mm512_and_si512(_mm512_srli_epi16(b512, 4), mask512));
          acc[8]  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 0))), vhv, acc[8]);
          acc[9]  = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 0))), vhv, acc[9]);
          acc[10] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 1))), vhv, acc[10]);
          acc[11] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 1))), vhv, acc[11]);
          acc[12] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 2))), vhv, acc[12]);
          acc[13] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 2))), vhv, acc[13]);
          acc[14] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(lo, 3))), vhv, acc[14]);
          acc[15] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm512_extracti32x4_epi32(hi, 3))), vhv, acc[15]);
        }
      }
    } else {
      for (uint32_t m = 0; m < nnz; ++m) {
        const uint8_t* rq = w2_q_t + size_t(i_base + nz_t[m]) * q_stride + col_byte_off;
        const __m512 vhv = _mm512_set1_ps(nz_h[m]);
        for (uint32_t u = 0; u < nb; ++u) {
          const __m128i b128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq + (u << 4)));
          const __m128i lo = _mm_shuffle_epi8(lut128, _mm_and_si128(b128, mask128));
          const __m128i hi = _mm_shuffle_epi8(lut128, _mm_and_si128(_mm_srli_epi16(b128, 4), mask128));
          acc[2 * u + 0] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(lo)), vhv, acc[2 * u + 0]);
          acc[2 * u + 1] = _mm512_fmadd_ps(_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(hi)), vhv, acc[2 * u + 1]);
        }
      }
    }

    // Scale by UE8M0(w2_s_t[b][j]) * (0.5 * route_weight) and accumulate into y_local
    for (uint32_t u = 0; u < nb; ++u) {
      const uint32_t j_off = (jb0 + u) << 5;
      const __m512i sv0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + j_off)));
      const __m512i sv1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + j_off + 16)));
      const __m512 sc0 = _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(sv0, 23)), vrw);
      const __m512 sc1 = _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(sv1, 23)), vrw);
      _mm512_storeu_ps(y_local + j_off, _mm512_fmadd_ps(acc[2 * u + 0], sc0, _mm512_loadu_ps(y_local + j_off)));
      _mm512_storeu_ps(y_local + j_off + 16,
                       _mm512_fmadd_ps(acc[2 * u + 1], sc1, _mm512_loadu_ps(y_local + j_off + 16)));
    }
  }
}

// --- AVX2 fallback for sparse K-outer w2 block ---
void sparse_w2_block_avx2(const uint8_t* __restrict w2_q_t, const uint8_t* __restrict w2_s_t,
                          uint32_t b, const uint8_t* __restrict nz_t, const float* __restrict nz_h,
                          uint32_t nnz, uint32_t latent, float route_weight, float* __restrict y_local) {
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2));
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const uint32_t q_stride = latent >> 1;
  const uint32_t jblocks = latent >> 5;
  const uint32_t i_base = b << 5;
  const uint8_t* s_row = w2_s_t + size_t(b) * latent;
  const float rw_half = route_weight * 0.5f;

  for (uint32_t jb = 0; jb < jblocks; ++jb) {
    __m256 a0 = _mm256_setzero_ps();
    __m256 a1 = _mm256_setzero_ps();
    __m256 a2 = _mm256_setzero_ps();
    __m256 a3 = _mm256_setzero_ps();
    const uint32_t col_off = jb << 4;
    for (uint32_t m = 0; m < nnz; ++m) {
      const uint8_t* rq = w2_q_t + size_t(i_base + nz_t[m]) * q_stride + col_off;
      const __m256 vhv = _mm256_set1_ps(nz_h[m]);
      const __m128i b128 = _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq));
      const __m128i lo = _mm_shuffle_epi8(lut, _mm_and_si128(b128, mask_lo));
      const __m128i hi = _mm_shuffle_epi8(lut, _mm_and_si128(_mm_srli_epi16(b128, 4), mask_lo));
      a0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), vhv, a0);
      a1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), vhv, a1);
      a2 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(hi)), vhv, a2);
      a3 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(hi, 8))), vhv, a3);
    }
    const uint32_t j_off = jb << 5;
    const __m256 vrw = _mm256_set1_ps(rw_half);
    auto finish8 = [&](__m256 a, uint32_t off) {
      const __m256i sv = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s_row + off)));
      const __m256 sc = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(sv, 23)), vrw);
      _mm256_storeu_ps(y_local + off, _mm256_fmadd_ps(a, sc, _mm256_loadu_ps(y_local + off)));
    };
    finish8(a0, j_off);
    finish8(a1, j_off + 8);
    finish8(a2, j_off + 16);
    finish8(a3, j_off + 24);
  }
}

struct FusedCtx {
  const Mxfp4ExpertView* experts;
  uint32_t count;
  const float* x_ev;
  const float* x_od;
  uint32_t latent;
  uint32_t inter;
  float clamp_scale;
  float inv_clamp;
  float* y_tls;   // [nthreads * latent]
  Isa isa;
  const uint16_t* x_bf16 = nullptr;
};

// Single-pass fused w1 + sparse w2 over all (expert, 32-row block) pairs.
void fused_w1_sparse_w2(void* p, unsigned tid, unsigned nthreads) {
  auto* c = static_cast<FusedCtx*>(p);
  const uint32_t nblocks = c->inter >> 5;
  const uint32_t total_units = c->count * nblocks;
  const uint32_t chunk = (total_units + nthreads - 1) / nthreads;
  const uint32_t u_start = std::min(total_units, tid * chunk);
  const uint32_t u_end = std::min(total_units, u_start + chunk);

  float* y_local = c->y_tls + size_t(tid) * c->latent;
  std::memset(y_local, 0, size_t(c->latent) * sizeof(float));

  const uint32_t w1_q_stride = c->latent >> 1;
  const uint32_t w1_s_stride = c->latent >> 5;

  uint8_t nz_t[32];
  float nz_h[32];

  for (uint32_t u = u_start; u < u_end; ++u) {
    const uint32_t e = u / nblocks;
    const uint32_t b = u % nblocks;
    const Mxfp4ExpertView& ex = c->experts[e];
    const uint32_t r0 = b << 5;
    uint32_t nnz = 0;

    if (c->isa == Isa::Avx512) {
      for (uint32_t t = 0; t < 32; t += 4) {
        if (t + 4 < 32) {
          _mm_prefetch(reinterpret_cast<const char*>(ex.w1_q + size_t(r0 + t + 4) * w1_q_stride), _MM_HINT_T0);
        }
        float o[4];
        if (c->x_bf16)
          dot4_bf16(ex.w1_q + size_t(r0 + t) * w1_q_stride, ex.w1_s + size_t(r0 + t) * w1_s_stride,
                    c->x_bf16, c->latent, o);
        else dot4_mxfp4_avx512_packed(ex.w1_q + size_t(r0 + t) * w1_q_stride,
                                 ex.w1_s + size_t(r0 + t) * w1_s_stride,
                                 w1_q_stride, w1_s_stride, c->x_ev, c->x_od, c->latent, o);
        for (uint32_t k = 0; k < 4; ++k) {
          if (o[k] > 0.0f) {
            const float hv = clamped_relu2_pos_bf16(o[k], c->clamp_scale, c->inv_clamp);
            if (hv > 0.0f) {
              nz_t[nnz] = uint8_t(t + k);
              nz_h[nnz] = hv;
              ++nnz;
            }
          }
        }
      }
      if (nnz > 0) {
        if (!ex.w2_transposed) raw_sparse_block(ex, b, nz_t, nz_h, nnz, c->latent, c->inter, y_local);
        else sparse_w2_block_avx512(ex.w2_q, ex.w2_s, b, nz_t, nz_h, nnz, c->latent, ex.route_weight, y_local);
      }
    } else {
      for (uint32_t t = 0; t < 32; ++t) {
        const float o = dot_mxfp4_avx2_packed(ex.w1_q + size_t(r0 + t) * w1_q_stride,
                                              ex.w1_s + size_t(r0 + t) * w1_s_stride,
                                              c->x_ev, c->x_od, c->latent);
        if (o > 0.0f) {
          const float hv = clamped_relu2_pos_bf16(o, c->clamp_scale, c->inv_clamp);
          if (hv > 0.0f) {
            nz_t[nnz] = uint8_t(t);
            nz_h[nnz] = hv;
            ++nnz;
          }
        }
      }
      if (nnz > 0) {
        if (!ex.w2_transposed) raw_sparse_block(ex, b, nz_t, nz_h, nnz, c->latent, c->inter, y_local);
        else sparse_w2_block_avx2(ex.w2_q, ex.w2_s, b, nz_t, nz_h, nnz, c->latent, ex.route_weight, y_local);
      }
    }
  }
}

// --- Legacy non-transposed 2-phase fallback (used when w2_transposed == false) ---
struct RawBatchCtx {
  const Mxfp4ExpertView* experts;
  uint32_t count;
  const float* x_ev;
  const float* x_od;
  uint32_t latent;
  uint32_t inter;
  float clamp_scale;
  float inv_clamp;
  float* h_buf;
  float* h_ev;
  float* h_od;
  float* y_out;
  Isa isa;
};

void raw_phase1_w1(void* p, unsigned tid, unsigned nthreads) {
  auto* c = static_cast<RawBatchCtx*>(p);
  const uint32_t total_rows = c->count * c->inter;
  const uint32_t chunk = ((total_rows + nthreads - 1) / nthreads + 3u) & ~3u;
  const uint32_t start = std::min(total_rows, tid * chunk);
  const uint32_t end = std::min(total_rows, start + chunk);
  const uint32_t q_stride = c->latent >> 1;
  const uint32_t s_stride = c->latent >> 5;

  uint32_t g = start;
  while (g < end) {
    const uint32_t e = g / c->inter;
    const uint32_t r = g % c->inter;
    const uint32_t rem_in_e = std::min(end - g, c->inter - r);
    const Mxfp4ExpertView& ex = c->experts[e];
    if (c->isa == Isa::Avx512 && rem_in_e >= 4) {
      float o[4];
      dot4_mxfp4_avx512_packed(ex.w1_q + size_t(r) * q_stride, ex.w1_s + size_t(r) * s_stride,
                               q_stride, s_stride, c->x_ev, c->x_od, c->latent, o);
      for (uint32_t k = 0; k < 4; ++k) {
        c->h_buf[g + k] = clamped_relu2_pos_bf16(o[k], c->clamp_scale, c->inv_clamp);
      }
      g += 4;
    } else {
      const float o = dot_mxfp4_avx2_packed(ex.w1_q + size_t(r) * q_stride, ex.w1_s + size_t(r) * s_stride,
                                            c->x_ev, c->x_od, c->latent);
      c->h_buf[g] = clamped_relu2_pos_bf16(o, c->clamp_scale, c->inv_clamp);
      g += 1;
    }
  }
}

void raw_phase2_w2(void* p, unsigned tid, unsigned nthreads) {
  auto* c = static_cast<RawBatchCtx*>(p);
  const uint32_t chunk = ((c->latent + nthreads - 1) / nthreads + 3u) & ~3u;
  const uint32_t start = std::min(c->latent, tid * chunk);
  const uint32_t end = std::min(c->latent, start + chunk);
  const uint32_t q_stride = c->inter >> 1;
  const uint32_t s_stride = c->inter >> 5;

  for (uint32_t j = start; j < end; ++j) c->y_out[j] = 0.0f;

  for (uint32_t e = 0; e < c->count; ++e) {
    const Mxfp4ExpertView& ex = c->experts[e];
    const float w = ex.route_weight;
    const float* hev = c->h_ev + size_t(e) * (c->inter >> 1);
    const float* hod = c->h_od + size_t(e) * (c->inter >> 1);
    uint32_t j = start;
    while (j < end) {
      const uint32_t rem = end - j;
      if (c->isa == Isa::Avx512 && rem >= 4) {
        float o[4];
        dot4_mxfp4_avx512_packed(ex.w2_q + size_t(j) * q_stride, ex.w2_s + size_t(j) * s_stride,
                                 q_stride, s_stride, hev, hod, c->inter, o);
        for (uint32_t k = 0; k < 4; ++k) c->y_out[j + k] += w * o[k];
        j += 4;
      } else {
        c->y_out[j] += w * dot_mxfp4_avx2_packed(ex.w2_q + size_t(j) * q_stride, ex.w2_s + size_t(j) * s_stride,
                                                 hev, hod, c->inter);
        j += 1;
      }
    }
  }
}

}  // namespace

void transpose_w2_mxfp4(const uint8_t* w2_q, const uint8_t* w2_s, uint8_t* w2_q_t, uint8_t* w2_s_t,
                        uint32_t latent, uint32_t inter) {
  const uint32_t src_q_stride = inter >> 1;
  const uint32_t dst_q_stride = latent >> 1;
  const uint32_t nblocks = inter >> 5;
  const uint32_t jblocks = latent >> 5;

  // Transpose scales [latent][nblocks] -> [nblocks][latent] in 16x16 L1-friendly tiles
  for (uint32_t j0 = 0; j0 < latent; j0 += 16) {
    for (uint32_t b0 = 0; b0 < nblocks; b0 += 16) {
      uint8_t tile[16][16];
      const uint32_t nb = std::min<uint32_t>(16u, nblocks - b0);
      for (uint32_t dj = 0; dj < 16; ++dj) {
        std::memcpy(tile[dj], w2_s + size_t(j0 + dj) * nblocks + b0, nb);
      }
      for (uint32_t db = 0; db < nb; ++db) {
        uint8_t* dst = w2_s_t + size_t(b0 + db) * latent + j0;
        for (uint32_t dj = 0; dj < 16; ++dj) dst[dj] = tile[dj][db];
      }
    }
  }

  // Stage each 32x32 nibble tile sequentially into a small stack buffer first so
  // power-of-two row stride (2048 B) never causes 32-way L1d cache-set thrashing.
  alignas(64) uint8_t lo_tile[16][16];
  alignas(64) uint8_t hi_tile[16][16];
  alignas(64) uint8_t out_tile[32][16];

  for (uint32_t jb = 0; jb < jblocks; ++jb) {
    const uint32_t j0 = jb << 5;
    const uint32_t dst_col_off = jb << 4;
    for (uint32_t b = 0; b < nblocks; ++b) {
      const uint32_t i0 = b << 5;
      const uint32_t src_byte_off = b << 4;
      for (uint32_t p = 0; p < 16; ++p) {
        std::memcpy(lo_tile[p], w2_q + size_t(j0 + p) * src_q_stride + src_byte_off, 16);
      }
      for (uint32_t p = 0; p < 16; ++p) {
        std::memcpy(hi_tile[p], w2_q + size_t(j0 + 16 + p) * src_q_stride + src_byte_off, 16);
      }
      for (uint32_t kb = 0; kb < 16; ++kb) {
        uint8_t* dst_even = out_tile[kb << 1];
        uint8_t* dst_odd = out_tile[(kb << 1) + 1];
        for (uint32_t p = 0; p < 16; ++p) {
          const uint8_t a = lo_tile[p][kb];
          const uint8_t c = hi_tile[p][kb];
          dst_even[p] = uint8_t((a & 0x0Fu) | ((c & 0x0Fu) << 4));
          dst_odd[p] = uint8_t((a >> 4) | (c & 0xF0u));
        }
      }
      for (uint32_t t = 0; t < 32; ++t) {
        std::memcpy(w2_q_t + size_t(i0 + t) * dst_q_stride + dst_col_off, out_tile[t], 16);
      }
    }
  }
}

namespace {

// Swizzles a row-major MXFP4 matrix Q [N][K/2], S [N][K/32] into subgroup-16 coalesced tiles:
//   Q_swiz: [N/16][K/32][16 k_bytes][16 lanes]
//   S_swiz: [N/16][K/32][16 lanes]
void swizzle_mxfp4_matrix_sg16(const uint8_t* q_src, const uint8_t* s_src, uint8_t* q_dst, uint8_t* s_dst,
                               uint32_t N, uint32_t K) {
  const uint32_t kblocks = K >> 5;
  const uint32_t q_stride = K >> 1;
  const uint32_t ntiles = N >> 4;
  alignas(64) uint8_t tile[16][16];

  for (uint32_t nt = 0; nt < ntiles; ++nt) {
    const uint32_t n0 = nt << 4;
    for (uint32_t b = 0; b < kblocks; ++b) {
      // Scales: [nt][b][16 lanes]
      uint8_t* sd = s_dst + (size_t(nt) * kblocks + b) * 16;
      for (uint32_t lane = 0; lane < 16; ++lane) {
        sd[lane] = s_src[size_t(n0 + lane) * kblocks + b];
      }
      // Quantized nibbles: copy 16x16 bytes into L1 then transpose [lane][j] -> [j][lane]
      for (uint32_t lane = 0; lane < 16; ++lane) {
        std::memcpy(tile[lane], q_src + size_t(n0 + lane) * q_stride + (size_t(b) << 4), 16);
      }
      uint8_t* qd = q_dst + (size_t(nt) * kblocks + b) * 256;
      for (uint32_t j = 0; j < 16; ++j) {
        uint8_t* row = qd + j * 16;
        for (uint32_t lane = 0; lane < 16; ++lane) row[lane] = tile[lane][j];
      }
    }
  }
}

}  // namespace

void swizzle_vram_mxfp4_expert(const uint8_t* src_expert, uint8_t* dst_expert, uint32_t latent, uint32_t inter) {
  const size_t w1_q_b = size_t(inter) * (latent >> 1);
  const size_t w1_s_b = size_t(inter) * (latent >> 5);
  const size_t w2_q_b = size_t(latent) * (inter >> 1);
  const size_t w2_s_b = size_t(latent) * (inter >> 5);
  swizzle_mxfp4_matrix_sg16(src_expert, src_expert + w1_q_b, dst_expert, dst_expert + w1_q_b, inter, latent);
  swizzle_mxfp4_matrix_sg16(src_expert + w1_q_b + w1_s_b, src_expert + w1_q_b + w1_s_b + w2_q_b,
                            dst_expert + w1_q_b + w1_s_b, dst_expert + w1_q_b + w1_s_b + w2_q_b, latent, inter);
  (void)w2_s_b;
}

void mxfp4_latent_experts_add(const Mxfp4ExpertView* experts, uint32_t count, const float* x_f32,
                              uint32_t latent, uint32_t inter, float clamp_scale, float* y_out,
                              std::vector<float>& scratch_h, Pool* pool, Isa isa) {
  if (count == 0) {
    std::memset(y_out, 0, size_t(latent) * sizeof(float));
    return;
  }

  const unsigned nthreads = pool ? pool->threads() : 1u;
  bool all_transposed = true;
  for (uint32_t e = 0; e < count; ++e) {
    if (!experts[e].w2_transposed) {
      all_transposed = false;
      break;
    }
  }

  if (all_transposed) {
    // scratch layout: [latent/2 x_ev] [latent/2 x_od] [nthreads * latent y_tls]
    const size_t need = size_t(latent) + size_t(nthreads) * latent;
    if (scratch_h.size() < need) scratch_h.resize(need);
    float* x_ev = scratch_h.data();
    float* x_od = x_ev + (latent >> 1);
    float* y_tls = x_ev + latent;
    pack_x_even_odd(x_f32, latent, x_ev, x_od);

    FusedCtx ctx{experts, count, x_ev, x_od, latent, inter, clamp_scale, 1.0f / clamp_scale, y_tls, isa};
    if (pool && pool->threads() > 1) {
      pool->run(fused_w1_sparse_w2, &ctx);
    } else {
      fused_w1_sparse_w2(&ctx, 0, 1);
    }

    // Reduce thread-local latent accumulators into y_out
    std::memcpy(y_out, y_tls, size_t(latent) * sizeof(float));
    for (unsigned t = 1; t < nthreads; ++t) {
      const float* yt = y_tls + size_t(t) * latent;
      for (uint32_t j = 0; j < latent; ++j) y_out[j] += yt[j];
    }
    return;
  }

  // Raw non-transposed fallback (scratch: x_ev, x_od, h_buf, h_ev, h_od)
  const size_t h_total = size_t(count) * inter;
  const size_t need = size_t(latent) + 2 * h_total;
  if (scratch_h.size() < need) scratch_h.resize(need);
  float* x_ev = scratch_h.data();
  float* x_od = x_ev + (latent >> 1);
  float* h_buf = x_ev + latent;
  float* h_ev = h_buf + h_total;
  float* h_od = h_ev + (h_total >> 1);
  pack_x_even_odd(x_f32, latent, x_ev, x_od);

  RawBatchCtx ctx{experts, count, x_ev, x_od, latent, inter, clamp_scale, 1.0f / clamp_scale,
                  h_buf, h_ev, h_od, y_out, isa};
  if (pool && pool->threads() > 1) {
    pool->run(raw_phase1_w1, &ctx);
  } else {
    raw_phase1_w1(&ctx, 0, 1);
  }
  for (uint32_t e = 0; e < count; ++e) {
    pack_x_even_odd(h_buf + size_t(e) * inter, inter, h_ev + size_t(e) * (inter >> 1),
                    h_od + size_t(e) * (inter >> 1));
  }
  if (pool && pool->threads() > 1) {
    pool->run(raw_phase2_w2, &ctx);
  } else {
    raw_phase2_w2(&ctx, 0, 1);
  }
}

double mxfp4_rows(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                  uint32_t ready, std::function_ref<void(uint32_t)> fetch, uint32_t latent, uint32_t inter,
                  float clamp, std::vector<float>& scratch, Pool& pool, Isa isa) {
  using Clock = std::chrono::steady_clock;
  const unsigned workers = pool.threads();
  const bool bf16 = isa == Isa::Avx512 && __builtin_cpu_supports("avx512bf16");
  const size_t stride = size_t(workers + 1) * latent;
  scratch.resize(rows.size() * stride);
  struct Row {
    Mxfp4ExpertView experts[10];
    FusedCtx ctx;
  };
  struct Job {
    uint32_t row, part, expert;
  };
  std::vector<Row> work(rows.size());
  std::vector<Job> hits, misses;
  for (uint32_t r = 0; r < rows.size(); ++r) {
    const auto& row = rows[r];
    auto& w = work[r];
    float* x = scratch.data() + r * stride;
    auto* packed = reinterpret_cast<uint16_t*>(x);
    if (bf16) {
      for (uint32_t j = 0; j < latent; ++j) packed[j] = common::f32_to_bf16(row.x[j]);
    } else pack_x_even_odd(row.x, latent, x, x + latent / 2);
    w.ctx = {w.experts, row.count, x, x + latent / 2, latent, inter, clamp, 1.0f / clamp,
             x + latent, isa, bf16 ? packed : nullptr};
    for (uint32_t i = 0; i < row.count; ++i) {
      w.experts[i] = views[row.index[i]];
      w.experts[i].route_weight = row.weight[i];
    }
    // Preserve each row's original reduction tree. Schedule adjacent slices of
    // the same expert together so repeated routes share cache lines.
    const uint32_t blocks = inter / 32;
    const uint32_t chunk = (row.count * blocks + workers - 1) / workers;
    for (uint32_t t = 0; t < workers; ++t) {
      const uint32_t first = t * chunk / blocks;
      if (first >= row.count) {
        std::fill_n(w.ctx.y_tls + size_t(t) * latent, latent, 0.0f);
        continue;
      }
      bool hit = true;
      for (uint32_t i = first; i < row.count && i * blocks < (t + 1) * chunk; ++i)
        if (row.index[i] >= ready) hit = false;
      (hit ? hits : misses).push_back({r, t, row.index[first]});
    }
  }
  auto order = [](const Job& a, const Job& b) { return a.expert < b.expert; };
  if (rows.size() > 1) {
    std::sort(hits.begin(), hits.end(), order);
    std::sort(misses.begin(), misses.end(), order);
  }
  std::exception_ptr error;
  std::mutex error_mu;
  std::atomic<uint32_t> next_io{ready}, next_job{0};
  const auto start = Clock::now();
  auto run = [&](unsigned tid) {
    if (tid < std::max(1u, workers / (hits.empty() ? 1 : 2))) {
      for (uint32_t i; (i = next_io++) < views.size();) {
        try {
          fetch(i);
        } catch (...) {
          std::lock_guard lock(error_mu);
          error = std::current_exception();
        }
      }
    }
    for (uint32_t i; (i = next_job++) < hits.size();) {
      const auto& j = hits[i];
      fused_w1_sparse_w2(&work[j.row].ctx, j.part, workers);
    }
  };
  const auto worker = [](void* p, unsigned t, unsigned) { (*static_cast<decltype(run)*>(p))(t); };
  pool.run(worker, &run);
  if (error) std::rethrow_exception(error);
  const double overlap = std::chrono::duration<double, std::milli>(Clock::now() - start).count();
  if (!misses.empty()) {
    hits.swap(misses);
    next_job = 0;
    pool.run(worker, &run);
  }
  for (uint32_t r = 0; r < rows.size(); ++r) {
    const float* parts = work[r].ctx.y_tls;
    std::copy_n(parts, latent, rows[r].y);
    for (uint32_t t = 1; t < workers; ++t)
      for (uint32_t j = 0; j < latent; ++j) rows[r].y[j] += parts[t * latent + j];
  }
  return ready < views.size() ? overlap : 0.0;
}

void mxfp4_latent_expert_ref(const Mxfp4ExpertView& e, const float* x_f32, uint32_t latent, uint32_t inter,
                             float clamp_scale, float* y_accum) {
  const float inv_clamp = 1.0f / clamp_scale;
  std::vector<float> h(inter, 0.0f);
  const uint32_t w1_qs = latent >> 1;
  const uint32_t w1_ss = latent >> 5;
  for (uint32_t i = 0; i < inter; ++i) {
    const uint8_t* qr = e.w1_q + size_t(i) * w1_qs;
    const uint8_t* sr = e.w1_s + size_t(i) * w1_ss;
    float sum = 0.0f;
    for (uint32_t b = 0; b < w1_ss; ++b) {
      const float sc = ue8m0_to_f32(sr[b]);
      float bsum = 0.0f;
      for (uint32_t j = 0; j < 16; ++j) {
        const uint8_t byte = qr[b * 16 + j];
        bsum += kE2m1F32[byte & 0x0F] * x_f32[b * 32 + 2 * j];
        bsum += kE2m1F32[byte >> 4] * x_f32[b * 32 + 2 * j + 1];
      }
      sum += bsum * sc;
    }
    h[i] = clamped_relu2_pos_bf16(sum, clamp_scale, inv_clamp);
  }

  const uint32_t w2_qs = inter >> 1;
  const uint32_t w2_ss = inter >> 5;
  for (uint32_t j = 0; j < latent; ++j) {
    const uint8_t* qr = e.w2_q + size_t(j) * w2_qs;
    const uint8_t* sr = e.w2_s + size_t(j) * w2_ss;
    float sum = 0.0f;
    for (uint32_t b = 0; b < w2_ss; ++b) {
      const float sc = ue8m0_to_f32(sr[b]);
      float bsum = 0.0f;
      for (uint32_t k = 0; k < 16; ++k) {
        const uint8_t byte = qr[b * 16 + k];
        bsum += kE2m1F32[byte & 0x0F] * h[b * 32 + 2 * k];
        bsum += kE2m1F32[byte >> 4] * h[b * 32 + 2 * k + 1];
      }
      sum += bsum * sc;
    }
    y_accum[j] += e.route_weight * sum;
  }
}

}  // namespace cpu
