#include "cpu/expert_mxfp4.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <mutex>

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

// In-register 16x16 byte transpose using 4 stages of SSE2 unpack instructions.
// Used by raw_sparse_block (eliminating slow Zen 4 gather instructions),
// transpose_w2_mxfp4, and swizzle_mxfp4_matrix_sg16.
inline void transpose_16x16_u8(const __m128i in[16], __m128i out[16]) {
  __m128i a[8], b[8];
#pragma GCC unroll 8
  for (int k = 0; k < 8; ++k) {
    a[k] = _mm_unpacklo_epi8(in[2 * k], in[2 * k + 1]);
    b[k] = _mm_unpackhi_epi8(in[2 * k], in[2 * k + 1]);
  }
  __m128i g[4][4];
#pragma GCC unroll 4
  for (int k = 0; k < 4; ++k) {
    g[0][k] = _mm_unpacklo_epi16(a[2 * k], a[2 * k + 1]);
    g[1][k] = _mm_unpackhi_epi16(a[2 * k], a[2 * k + 1]);
    g[2][k] = _mm_unpacklo_epi16(b[2 * k], b[2 * k + 1]);
    g[3][k] = _mm_unpackhi_epi16(b[2 * k], b[2 * k + 1]);
  }
#pragma GCC unroll 4
  for (int s = 0; s < 4; ++s) {
    const __m128i t0 = _mm_unpacklo_epi32(g[s][0], g[s][1]);
    const __m128i t1 = _mm_unpackhi_epi32(g[s][0], g[s][1]);
    const __m128i t2 = _mm_unpacklo_epi32(g[s][2], g[s][3]);
    const __m128i t3 = _mm_unpackhi_epi32(g[s][2], g[s][3]);
    out[4 * s + 0] = _mm_unpacklo_epi64(t0, t2);
    out[4 * s + 1] = _mm_unpackhi_epi64(t0, t2);
    out[4 * s + 2] = _mm_unpacklo_epi64(t1, t3);
    out[4 * s + 3] = _mm_unpackhi_epi64(t1, t3);
  }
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
// Multi-row template shares each decoded w1 block across MR in {1..4} rows routed
// to the same expert while preserving identical per-row floating-point order.
template <uint32_t MR>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void dot4_bf16_multi(const uint8_t* __restrict q, const uint8_t* __restrict s,
                     const uint16_t* const* __restrict xs, uint32_t K, float out[MR][4]) {
  const __m512i table = _mm512_broadcast_i64x4(_mm256_setr_epi16(
      0, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40c0, 0x4100, 0x4140,
      0, -0x4080, -0x4000, -0x3fc0, -0x3f80, -0x3f40, -0x3f00, -0x3ec0));
  const __m512i mask15 = _mm512_set1_epi16(15);
  __m512 acc[MR][4];
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m)
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) acc[m][r] = _mm512_setzero_ps();

  const uint32_t kb = K >> 5;
  const uint32_t qs = K >> 1;
  for (uint32_t b = 0; b < kb; ++b) {
    __m512bh av[MR];
#pragma GCC unroll 4
    for (uint32_t m = 0; m < MR; ++m)
      av[m] = (__m512bh)_mm512_loadu_si512(xs[m] + (b << 5));
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
      const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q + size_t(r) * qs + (b << 4)));
      const auto lo = _mm256_cvtepu8_epi16(bytes);
      const auto pairs = _mm256_or_si256(lo, _mm256_slli_epi16(lo, 4));
      const auto ids = _mm512_and_si512(_mm512_cvtepu8_epi16(pairs), mask15);
      const auto w = (__m512bh)_mm512_permutexvar_epi16(ids, table);
      const __m512 vsc = _mm512_castsi512_ps(_mm512_set1_epi32(int(uint32_t(s[size_t(r) * kb + b]) << 23)));
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m) {
        const auto prod = _mm512_dpbf16_ps(_mm512_setzero_ps(), av[m], w);
        acc[m][r] = _mm512_fmadd_ps(prod, vsc, acc[m][r]);
      }
    }
  }
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m)
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) out[m][r] = _mm512_reduce_add_ps(acc[m][r]) * 0.5f;
}

__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void dot4_bf16(const uint8_t* q, const uint8_t* s, const uint16_t* x, uint32_t K, float out[4]) {
  const uint16_t* xs[1] = {x};
  float tmp[1][4];
  dot4_bf16_multi<1>(q, s, xs, K, tmp);
  for (uint32_t r = 0; r < 4; ++r) out[r] = tmp[0][r];
}

// Gather-free AVX-512 sparse block kernel for first-touch row-major w2.
// Preserves exact m=0..nnz-1 FMA order and power-of-2 kE2m1X2 * (0.5 * route_weight)
// scaling so first-touch results are bitwise identical to sparse_w2_block_avx512.
__attribute__((target("avx512f,avx512bw,avx512vl")))
void raw_sparse_block_avx512(const Mxfp4ExpertView& ex, uint32_t b, const uint8_t* __restrict nz_t,
                             const float* __restrict nz_h, uint32_t nnz, uint32_t latent, uint32_t inter,
                             float* __restrict y) {
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2));
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m512 vrw = _mm512_set1_ps(ex.route_weight * 0.5f);
  const size_t q_stride = inter >> 1;
  const size_t s_stride = inter >> 5;

  for (uint32_t j = 0; j < latent; j += 16) {
    const uint8_t* base = ex.w2_q + size_t(j) * q_stride + (b << 4);
    if (j + 16 < latent) {
      const uint8_t* pnext = base + 16 * q_stride;
      for (uint32_t k = 0; k < 16; k += 4)
        _mm_prefetch(reinterpret_cast<const char*>(pnext + size_t(k) * q_stride), _MM_HINT_T0);
    }

    __m512 acc = _mm512_setzero_ps();
    if (nnz <= 4) {
      for (uint32_t m = 0; m < nnz; ++m) {
        const uint32_t bo = nz_t[m] >> 1;
        alignas(16) uint8_t b16[16];
#pragma GCC unroll 16
        for (uint32_t k = 0; k < 16; ++k) b16[k] = base[size_t(k) * q_stride + bo];
        const __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(b16));
        const __m128i nib = (nz_t[m] & 1u) ? _mm_and_si128(_mm_srli_epi16(v, 4), mask) : _mm_and_si128(v, mask);
        const __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, nib)));
        acc = _mm512_fmadd_ps(w, _mm512_set1_ps(nz_h[m]), acc);
      }
    } else {
      __m128i rows[16], cols[16];
#pragma GCC unroll 16
      for (uint32_t k = 0; k < 16; ++k)
        rows[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + size_t(k) * q_stride));
      transpose_16x16_u8(rows, cols);
      for (uint32_t m = 0; m < nnz; ++m) {
        const __m128i v = cols[nz_t[m] >> 1];
        const __m128i nib = (nz_t[m] & 1u) ? _mm_and_si128(_mm_srli_epi16(v, 4), mask) : _mm_and_si128(v, mask);
        const __m512 w = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_shuffle_epi8(lut, nib)));
        acc = _mm512_fmadd_ps(w, _mm512_set1_ps(nz_h[m]), acc);
      }
    }

    alignas(16) uint8_t s16[16];
    const uint8_t* sb = ex.w2_s + size_t(j) * s_stride + b;
#pragma GCC unroll 16
    for (uint32_t k = 0; k < 16; ++k) s16[k] = sb[size_t(k) * s_stride];
    const __m512i sv = _mm512_cvtepu8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(s16)));
    const __m512 sc = _mm512_mul_ps(_mm512_castsi512_ps(_mm512_slli_epi32(sv, 23)), vrw);
    _mm512_storeu_ps(y + j, _mm512_fmadd_ps(acc, sc, _mm512_loadu_ps(y + j)));
  }
}

// Gather-free AVX2 sparse block kernel for first-touch row-major w2.
void raw_sparse_block_avx2(const Mxfp4ExpertView& ex, uint32_t b, const uint8_t* __restrict nz_t,
                           const float* __restrict nz_h, uint32_t nnz, uint32_t latent, uint32_t inter,
                           float* __restrict y) {
  const __m128i lut = _mm_loadu_si128(reinterpret_cast<const __m128i*>(kE2m1X2));
  const __m128i mask = _mm_set1_epi8(0x0F);
  const __m256 vrw = _mm256_set1_ps(ex.route_weight * 0.5f);
  const size_t q_stride = inter >> 1;
  const size_t s_stride = inter >> 5;

  for (uint32_t j = 0; j < latent; j += 16) {
    const uint8_t* base = ex.w2_q + size_t(j) * q_stride + (b << 4);
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    if (nnz <= 4) {
      for (uint32_t m = 0; m < nnz; ++m) {
        const uint32_t bo = nz_t[m] >> 1;
        alignas(16) uint8_t b16[16];
        for (uint32_t k = 0; k < 16; ++k) b16[k] = base[size_t(k) * q_stride + bo];
        const __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(b16));
        const __m128i nib = (nz_t[m] & 1u) ? _mm_and_si128(_mm_srli_epi16(v, 4), mask) : _mm_and_si128(v, mask);
        const __m128i vals = _mm_shuffle_epi8(lut, nib);
        const __m256 vh = _mm256_set1_ps(nz_h[m]);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)), vh, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8))), vh, acc1);
      }
    } else {
      __m128i rows[16], cols[16];
      for (uint32_t k = 0; k < 16; ++k)
        rows[k] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + size_t(k) * q_stride));
      transpose_16x16_u8(rows, cols);
      for (uint32_t m = 0; m < nnz; ++m) {
        const __m128i v = cols[nz_t[m] >> 1];
        const __m128i nib = (nz_t[m] & 1u) ? _mm_and_si128(_mm_srli_epi16(v, 4), mask) : _mm_and_si128(v, mask);
        const __m128i vals = _mm_shuffle_epi8(lut, nib);
        const __m256 vh = _mm256_set1_ps(nz_h[m]);
        acc0 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(vals)), vh, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(vals, 8))), vh, acc1);
      }
    }

    alignas(16) uint8_t s16[16];
    const uint8_t* sb = ex.w2_s + size_t(j) * s_stride + b;
    for (uint32_t k = 0; k < 16; ++k) s16[k] = sb[size_t(k) * s_stride];
    const __m256i sv0 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s16)));
    const __m256i sv1 = _mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(s16 + 8)));
    const __m256 sc0 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(sv0, 23)), vrw);
    const __m256 sc1 = _mm256_mul_ps(_mm256_castsi256_ps(_mm256_slli_epi32(sv1, 23)), vrw);
    _mm256_storeu_ps(y + j, _mm256_fmadd_ps(acc0, sc0, _mm256_loadu_ps(y + j)));
    _mm256_storeu_ps(y + j + 8, _mm256_fmadd_ps(acc1, sc1, _mm256_loadu_ps(y + j + 8)));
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
        if (m + 2 < nnz) {
          const uint8_t* nq = w2_q_t + size_t(i_base + nz_t[m + 2]) * q_stride + col_byte_off;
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

struct SparseBlock {
  uint32_t nnz;
  uint8_t t[32];
  float h[32];
};
static_assert(sizeof(SparseBlock) % sizeof(float) == 0);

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
  const int32_t* w1_cache_id = nullptr;
  const SparseBlock* w1_cache = nullptr;
};

// Single-pass fused w1 + sparse w2 over all (expert, 32-row block) pairs.
// When a multi-row shared w1 precomputed SparseBlock is attached for slot `e`,
// skips redundant w1 evaluation and reads `(nz_t, nz_h, nnz)` directly.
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

  uint8_t nz_t_buf[32];
  float nz_h_buf[32];

  for (uint32_t u = u_start; u < u_end; ++u) {
    const uint32_t e = u / nblocks;
    const uint32_t b = u % nblocks;
    const Mxfp4ExpertView& ex = c->experts[e];
    const uint8_t* nz_t = nz_t_buf;
    const float* nz_h = nz_h_buf;
    uint32_t nnz = 0;

    const int32_t cid = c->w1_cache_id ? c->w1_cache_id[e] : -1;
    if (cid >= 0) {
      const SparseBlock& sb = c->w1_cache[size_t(cid) * nblocks + b];
      nnz = sb.nnz;
      nz_t = sb.t;
      nz_h = sb.h;
    } else {
      const uint32_t r0 = b << 5;
      if (c->isa == Isa::Avx512) {
        for (uint32_t t = 0; t < 32; t += 4) {
          if (t + 4 < 32) {
            _mm_prefetch(reinterpret_cast<const char*>(ex.w1_q + size_t(r0 + t + 4) * w1_q_stride), _MM_HINT_T0);
          }
          float o[4];
          if (c->x_bf16)
            dot4_bf16(ex.w1_q + size_t(r0 + t) * w1_q_stride, ex.w1_s + size_t(r0 + t) * w1_s_stride,
                      c->x_bf16, c->latent, o);
          else
            dot4_mxfp4_avx512_packed(ex.w1_q + size_t(r0 + t) * w1_q_stride,
                                     ex.w1_s + size_t(r0 + t) * w1_s_stride,
                                     w1_q_stride, w1_s_stride, c->x_ev, c->x_od, c->latent, o);
          for (uint32_t k = 0; k < 4; ++k) {
            if (o[k] > 0.0f) {
              const float hv = clamped_relu2_pos_bf16(o[k], c->clamp_scale, c->inv_clamp);
              if (hv > 0.0f) {
                nz_t_buf[nnz] = uint8_t(t + k);
                nz_h_buf[nnz] = hv;
                ++nnz;
              }
            }
          }
        }
      } else {
        for (uint32_t t = 0; t < 32; ++t) {
          const float o = dot_mxfp4_avx2_packed(ex.w1_q + size_t(r0 + t) * w1_q_stride,
                                                ex.w1_s + size_t(r0 + t) * w1_s_stride,
                                                c->x_ev, c->x_od, c->latent);
          if (o > 0.0f) {
            const float hv = clamped_relu2_pos_bf16(o, c->clamp_scale, c->inv_clamp);
            if (hv > 0.0f) {
              nz_t_buf[nnz] = uint8_t(t);
              nz_h_buf[nnz] = hv;
              ++nnz;
            }
          }
        }
      }
    }

    if (nnz > 0) {
      if (c->isa == Isa::Avx512) {
        if (!ex.w2_transposed) raw_sparse_block_avx512(ex, b, nz_t, nz_h, nnz, c->latent, c->inter, y_local);
        else sparse_w2_block_avx512(ex.w2_q, ex.w2_s, b, nz_t, nz_h, nnz, c->latent, ex.route_weight, y_local);
      } else {
        if (!ex.w2_transposed) raw_sparse_block_avx2(ex, b, nz_t, nz_h, nnz, c->latent, c->inter, y_local);
        else sparse_w2_block_avx2(ex.w2_q, ex.w2_s, b, nz_t, nz_h, nnz, c->latent, ex.route_weight, y_local);
      }
    }
  }
}

// --- Legacy non-transposed 2-phase fallback (used by mxfp4_latent_experts_add when !all_transposed) ---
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

struct SharedW1User {
  uint32_t row;
  uint32_t cache_id;
};

struct SharedW1Job {
  uint32_t view_idx;
  uint32_t b0;
  uint32_t b1;
  uint32_t user_off;
  uint32_t user_cnt;
};

// Evaluates w1 for one shared expert over blocks [job.b0, job.b1), loading w1 once per 4 rows.
void run_shared_w1_job(const SharedW1Job& job, const std::span<const Mxfp4ExpertView>& views,
                       const std::vector<SharedW1User>& users, const std::vector<const uint16_t*>& row_x_bf16,
                       uint32_t latent, uint32_t nblocks, float clamp, float inv_clamp, SparseBlock* w1_cache) {
  const Mxfp4ExpertView& ex = views[job.view_idx];
  const uint32_t q_stride = latent >> 1;
  const uint32_t s_stride = latent >> 5;

  for (uint32_t u0 = 0; u0 < job.user_cnt;) {
    const uint32_t mr = std::min<uint32_t>(4u, job.user_cnt - u0);
    const uint16_t* xs[4];
    SparseBlock* sbs[4];
    for (uint32_t m = 0; m < mr; ++m) {
      const auto& usr = users[job.user_off + u0 + m];
      xs[m] = row_x_bf16[usr.row];
      sbs[m] = w1_cache + size_t(usr.cache_id) * nblocks;
    }

    for (uint32_t b = job.b0; b < job.b1; ++b) {
      const uint32_t r0 = b << 5;
      for (uint32_t m = 0; m < mr; ++m) sbs[m][b].nnz = 0;
      for (uint32_t t = 0; t < 32; t += 4) {
        if (t + 4 < 32) {
          _mm_prefetch(reinterpret_cast<const char*>(ex.w1_q + size_t(r0 + t + 4) * q_stride), _MM_HINT_T0);
        }
        const uint8_t* qp = ex.w1_q + size_t(r0 + t) * q_stride;
        const uint8_t* sp = ex.w1_s + size_t(r0 + t) * s_stride;
        float o[4][4];
        if (mr == 4) dot4_bf16_multi<4>(qp, sp, xs, latent, o);
        else if (mr == 3) dot4_bf16_multi<3>(qp, sp, xs, latent, o);
        else if (mr == 2) dot4_bf16_multi<2>(qp, sp, xs, latent, o);
        else dot4_bf16_multi<1>(qp, sp, xs, latent, o);

        for (uint32_t m = 0; m < mr; ++m) {
          SparseBlock& sb = sbs[m][b];
          uint32_t nnz = sb.nnz;
          for (uint32_t k = 0; k < 4; ++k) {
            if (o[m][k] > 0.0f) {
              const float hv = clamped_relu2_pos_bf16(o[m][k], clamp, inv_clamp);
              if (hv > 0.0f) {
                sb.t[nnz] = uint8_t(t + k);
                sb.h[nnz] = hv;
                ++nnz;
              }
            }
          }
          sb.nnz = nnz;
        }
      }
    }
    u0 += mr;
  }
}

void spin_barrier(std::atomic<unsigned>& arrived, std::atomic<unsigned>& gen, unsigned workers) {
  const unsigned g = gen.load(std::memory_order_relaxed);
  if (arrived.fetch_add(1, std::memory_order_acq_rel) + 1 == workers) {
    arrived.store(0, std::memory_order_relaxed);
    gen.store(g + 1, std::memory_order_release);
  } else {
    while (gen.load(std::memory_order_acquire) == g) _mm_pause();
  }
}

double mxfp4_rows_impl(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                       uint32_t ready, std::function_ref<void(uint32_t)>* fetch_cb,
                       std::function_ref<void()>* wait_io_cb, uint32_t latent, uint32_t inter,
                       float clamp, std::vector<float>& scratch, Pool& pool, Isa isa) {
  using Clock = std::chrono::steady_clock;
  const unsigned workers = pool.threads();
  const bool bf16 = isa == Isa::Avx512 && __builtin_cpu_supports("avx512bf16");
  const uint32_t blocks = inter >> 5;
  const float inv_clamp = 1.0f / clamp;

  struct RowWork {
    Mxfp4ExpertView experts[10];
    int32_t cache_id[10];
    FusedCtx ctx;
  };
  struct Job {
    uint32_t row, part, expert;
  };

  // Detect experts shared across >= 2 rows (MTP verify M=4, prompt prefill M=32) so w1 is
  // loaded once from DRAM per 4 rows instead of once per row (bitwise identical output).
  std::vector<SharedW1User> shared_users;
  std::vector<SharedW1Job> w1_hit_jobs, w1_miss_jobs;
  std::vector<RowWork> work(rows.size());
  for (auto& w : work) std::fill_n(w.cache_id, 10, -1);

  uint32_t total_cache_slots = 0;
  if (bf16 && rows.size() > 1 && !views.empty()) {
    std::vector<uint32_t> counts(views.size(), 0);
    for (uint32_t r = 0; r < rows.size(); ++r)
      for (uint32_t i = 0; i < rows[r].count; ++i) ++counts[rows[r].index[i]];

    std::vector<uint32_t> offsets(views.size() + 1, 0);
    for (size_t v = 0; v < views.size(); ++v) {
      offsets[v + 1] = offsets[v] + (counts[v] >= 2 ? counts[v] : 0u);
    }
    total_cache_slots = offsets.back();
    if (total_cache_slots > 0) {
      shared_users.resize(total_cache_slots);
      std::vector<uint32_t> cur = offsets;
      for (uint32_t r = 0; r < rows.size(); ++r) {
        for (uint32_t i = 0; i < rows[r].count; ++i) {
          const uint32_t v = rows[r].index[i];
          if (counts[v] < 2) continue;
          const uint32_t cid = cur[v]++;
          shared_users[cid] = {r, cid};
          work[r].cache_id[i] = int32_t(cid);
        }
      }
      constexpr uint32_t kBand = 8;
      for (uint32_t v = 0; v < views.size(); ++v) {
        if (counts[v] < 2) continue;
        auto& dst = v < ready ? w1_hit_jobs : w1_miss_jobs;
        for (uint32_t b0 = 0; b0 < blocks; b0 += kBand) {
          dst.push_back({v, b0, std::min(blocks, b0 + kBand), offsets[v], counts[v]});
        }
      }
    }
  }

  const size_t stride = size_t(workers + 1) * latent;
  const size_t cache_floats = size_t(total_cache_slots) * blocks * (sizeof(SparseBlock) / sizeof(float));
  const size_t need_floats = rows.size() * stride + cache_floats;
  if (scratch.size() < need_floats) scratch.resize(need_floats);
  SparseBlock* w1_cache = total_cache_slots
                              ? reinterpret_cast<SparseBlock*>(scratch.data() + rows.size() * stride)
                              : nullptr;

  std::vector<const uint16_t*> row_x_bf16(rows.size(), nullptr);
  std::vector<Job> hits, misses;
  hits.reserve(rows.size() * workers);

  for (uint32_t r = 0; r < rows.size(); ++r) {
    const auto& row = rows[r];
    auto& w = work[r];
    float* x = scratch.data() + r * stride;
    auto* packed = reinterpret_cast<uint16_t*>(x);
    if (bf16) {
      for (uint32_t j = 0; j < latent; ++j) packed[j] = common::f32_to_bf16(row.x[j]);
      row_x_bf16[r] = packed;
    } else {
      pack_x_even_odd(row.x, latent, x, x + latent / 2);
    }
    w.ctx = {w.experts, row.count, x, x + latent / 2, latent, inter, clamp, inv_clamp,
             x + latent, isa, bf16 ? packed : nullptr, total_cache_slots ? w.cache_id : nullptr, w1_cache};
    for (uint32_t i = 0; i < row.count; ++i) {
      w.experts[i] = views[row.index[i]];
      w.experts[i].route_weight = row.weight[i];
    }
    // Preserve each row's original reduction tree. Schedule adjacent slices of
    // the same expert together so repeated routes share cache lines.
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
  double fetch_ms = 0.0;

  if (wait_io_cb) {
    // Async io_uring path: 100% of worker threads compute RAM hits while NVMe DMA runs
    // concurrently, then one thread reaps completions and all workers evaluate cold misses
    // inside the same pool dispatch (zero thread starvation, zero second pool wakeup).
    const bool has_misses = ready < views.size();
    std::atomic<uint32_t> next_w1h{0}, next_hit{0}, next_w1m{0}, next_miss{0};
    std::atomic<unsigned> bar_arr{0}, bar_gen{0};
    std::atomic<bool> io_claimed{false}, io_done{!has_misses};

    auto run_async = [&](unsigned) {
      if (!w1_hit_jobs.empty()) {
        for (uint32_t i; (i = next_w1h.fetch_add(1, std::memory_order_relaxed)) < w1_hit_jobs.size();) {
          run_shared_w1_job(w1_hit_jobs[i], views, shared_users, row_x_bf16, latent, blocks, clamp, inv_clamp,
                            w1_cache);
        }
        spin_barrier(bar_arr, bar_gen, workers);
      }
      for (uint32_t i; (i = next_hit.fetch_add(1, std::memory_order_relaxed)) < hits.size();) {
        const auto& j = hits[i];
        fused_w1_sparse_w2(&work[j.row].ctx, j.part, workers);
      }
      if (!has_misses) return;

      if (!io_claimed.exchange(true, std::memory_order_acq_rel)) {
        const auto t_wait = Clock::now();
        try {
          (*wait_io_cb)();
        } catch (...) {
          std::lock_guard lock(error_mu);
          error = std::current_exception();
        }
        fetch_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wait).count();
        io_done.store(true, std::memory_order_release);
      } else {
        while (!io_done.load(std::memory_order_acquire)) _mm_pause();
      }
      if (error) return;

      if (!w1_miss_jobs.empty()) {
        for (uint32_t i; (i = next_w1m.fetch_add(1, std::memory_order_relaxed)) < w1_miss_jobs.size();) {
          run_shared_w1_job(w1_miss_jobs[i], views, shared_users, row_x_bf16, latent, blocks, clamp, inv_clamp,
                            w1_cache);
        }
        spin_barrier(bar_arr, bar_gen, workers);
      }
      for (uint32_t i; (i = next_miss.fetch_add(1, std::memory_order_relaxed)) < misses.size();) {
        const auto& j = misses[i];
        fused_w1_sparse_w2(&work[j.row].ctx, j.part, workers);
      }
    };
    const auto worker = [](void* p, unsigned t, unsigned) { (*static_cast<decltype(run_async)*>(p))(t); };
    pool.run(worker, &run_async);
    if (error) std::rethrow_exception(error);
  } else {
    // Callback-fetch path (unit tests and non-uring callers).
    std::atomic<uint32_t> next_io{ready}, next_w1h{0}, next_hit{0}, next_w1m{0}, next_miss{0};
    std::atomic<unsigned> bar_arr{0}, bar_gen{0};
    const auto start = Clock::now();
    const unsigned io_threads = ready < views.size() ? std::max(1u, workers / (hits.empty() && w1_hit_jobs.empty() ? 1 : 2)) : 0u;
    const unsigned hit_workers = workers - io_threads;

    auto run_cb = [&](unsigned tid) {
      if (tid < io_threads) {
        for (uint32_t i; (i = next_io.fetch_add(1, std::memory_order_relaxed)) < views.size();) {
          try {
            (*fetch_cb)(i);
          } catch (...) {
            std::lock_guard lock(error_mu);
            error = std::current_exception();
          }
        }
      }
      if (!w1_hit_jobs.empty() && (tid >= io_threads || hit_workers == 0)) {
        for (uint32_t i; (i = next_w1h.fetch_add(1, std::memory_order_relaxed)) < w1_hit_jobs.size();) {
          run_shared_w1_job(w1_hit_jobs[i], views, shared_users, row_x_bf16, latent, blocks, clamp, inv_clamp,
                            w1_cache);
        }
      }
      if (!w1_hit_jobs.empty()) spin_barrier(bar_arr, bar_gen, workers);
      for (uint32_t i; (i = next_hit.fetch_add(1, std::memory_order_relaxed)) < hits.size();) {
        const auto& j = hits[i];
        fused_w1_sparse_w2(&work[j.row].ctx, j.part, workers);
      }
    };
    const auto worker1 = [](void* p, unsigned t, unsigned) { (*static_cast<decltype(run_cb)*>(p))(t); };
    pool.run(worker1, &run_cb);
    if (error) std::rethrow_exception(error);
    fetch_ms = ready < views.size() ? std::chrono::duration<double, std::milli>(Clock::now() - start).count() : 0.0;

    if (!misses.empty() || !w1_miss_jobs.empty()) {
      auto run_m = [&](unsigned) {
        if (!w1_miss_jobs.empty()) {
          for (uint32_t i; (i = next_w1m.fetch_add(1, std::memory_order_relaxed)) < w1_miss_jobs.size();) {
            run_shared_w1_job(w1_miss_jobs[i], views, shared_users, row_x_bf16, latent, blocks, clamp, inv_clamp,
                              w1_cache);
          }
          spin_barrier(bar_arr, bar_gen, workers);
        }
        for (uint32_t i; (i = next_miss.fetch_add(1, std::memory_order_relaxed)) < misses.size();) {
          const auto& j = misses[i];
          fused_w1_sparse_w2(&work[j.row].ctx, j.part, workers);
        }
      };
      const auto worker2 = [](void* p, unsigned t, unsigned) { (*static_cast<decltype(run_m)*>(p))(t); };
      pool.run(worker2, &run_m);
    }
  }

  for (uint32_t r = 0; r < rows.size(); ++r) {
    const float* parts = work[r].ctx.y_tls;
    std::copy_n(parts, latent, rows[r].y);
    for (uint32_t t = 1; t < workers; ++t)
      for (uint32_t j = 0; j < latent; ++j) rows[r].y[j] += parts[size_t(t) * latent + j];
  }
  return fetch_ms;
}

}  // namespace

void transpose_w2_mxfp4(const uint8_t* w2_q, const uint8_t* w2_s, uint8_t* w2_q_t, uint8_t* w2_s_t,
                        uint32_t latent, uint32_t inter) {
  const uint32_t src_q_stride = inter >> 1;
  const uint32_t dst_q_stride = latent >> 1;
  const uint32_t nblocks = inter >> 5;
  const uint32_t jblocks = latent >> 5;

  // Transpose scales [latent][nblocks] -> [nblocks][latent] in 16x16 SIMD tiles
  for (uint32_t j0 = 0; j0 < latent; j0 += 16) {
    for (uint32_t b0 = 0; b0 < nblocks; b0 += 16) {
      const uint32_t nb = std::min<uint32_t>(16u, nblocks - b0);
      if (nb == 16) {
        __m128i in[16], out[16];
#pragma GCC unroll 16
        for (uint32_t dj = 0; dj < 16; ++dj)
          in[dj] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2_s + size_t(j0 + dj) * nblocks + b0));
        transpose_16x16_u8(in, out);
#pragma GCC unroll 16
        for (uint32_t db = 0; db < 16; ++db)
          _mm_storeu_si128(reinterpret_cast<__m128i*>(w2_s_t + size_t(b0 + db) * latent + j0), out[db]);
      } else {
        uint8_t tile[16][16];
        for (uint32_t dj = 0; dj < 16; ++dj)
          std::memcpy(tile[dj], w2_s + size_t(j0 + dj) * nblocks + b0, nb);
        for (uint32_t db = 0; db < nb; ++db) {
          uint8_t* dst = w2_s_t + size_t(b0 + db) * latent + j0;
          for (uint32_t dj = 0; dj < 16; ++dj) dst[dj] = tile[dj][db];
        }
      }
    }
  }

  // Transpose 32x32 nibble tiles in registers using 16x16 SIMD byte transposes.
  const __m128i mask_lo = _mm_set1_epi8(0x0F);
  const __m128i mask_hi = _mm_set1_epi8(int8_t(0xF0));

  for (uint32_t jb = 0; jb < jblocks; ++jb) {
    const uint32_t j0 = jb << 5;
    const uint32_t dst_col_off = jb << 4;
    for (uint32_t b = 0; b < nblocks; ++b) {
      const uint32_t i0 = b << 5;
      const uint32_t src_byte_off = b << 4;
      __m128i lo_in[16], hi_in[16], lo_t[16], hi_t[16];
#pragma GCC unroll 16
      for (uint32_t p = 0; p < 16; ++p)
        lo_in[p] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2_q + size_t(j0 + p) * src_q_stride + src_byte_off));
#pragma GCC unroll 16
      for (uint32_t p = 0; p < 16; ++p)
        hi_in[p] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w2_q + size_t(j0 + 16 + p) * src_q_stride + src_byte_off));
      transpose_16x16_u8(lo_in, lo_t);
      transpose_16x16_u8(hi_in, hi_t);
#pragma GCC unroll 16
      for (uint32_t kb = 0; kb < 16; ++kb) {
        const __m128i a = lo_t[kb];
        const __m128i c = hi_t[kb];
        const __m128i ev = _mm_or_si128(_mm_and_si128(a, mask_lo), _mm_slli_epi16(_mm_and_si128(c, mask_lo), 4));
        const __m128i od = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), mask_lo), _mm_and_si128(c, mask_hi));
        _mm_storeu_si128(reinterpret_cast<__m128i*>(w2_q_t + size_t(i0 + (kb << 1)) * dst_q_stride + dst_col_off), ev);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(w2_q_t + size_t(i0 + (kb << 1) + 1) * dst_q_stride + dst_col_off), od);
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

  for (uint32_t nt = 0; nt < ntiles; ++nt) {
    const uint32_t n0 = nt << 4;
    for (uint32_t b = 0; b < kblocks; ++b) {
      uint8_t* sd = s_dst + (size_t(nt) * kblocks + b) * 16;
      for (uint32_t lane = 0; lane < 16; ++lane)
        sd[lane] = s_src[size_t(n0 + lane) * kblocks + b];

      __m128i in[16], out[16];
#pragma GCC unroll 16
      for (uint32_t lane = 0; lane < 16; ++lane)
        in[lane] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_src + size_t(n0 + lane) * q_stride + (size_t(b) << 4)));
      transpose_16x16_u8(in, out);
      uint8_t* qd = q_dst + (size_t(nt) * kblocks + b) * 256;
#pragma GCC unroll 16
      for (uint32_t j = 0; j < 16; ++j)
        _mm_storeu_si128(reinterpret_cast<__m128i*>(qd + j * 16), out[j]);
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

    std::memcpy(y_out, y_tls, size_t(latent) * sizeof(float));
    for (unsigned t = 1; t < nthreads; ++t) {
      const float* yt = y_tls + size_t(t) * latent;
      for (uint32_t j = 0; j < latent; ++j) y_out[j] += yt[j];
    }
    return;
  }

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
  return mxfp4_rows_impl(rows, views, ready, &fetch, nullptr, latent, inter, clamp, scratch, pool, isa);
}

double mxfp4_rows_async(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                        uint32_t ready, std::function_ref<void()> wait_io, uint32_t latent, uint32_t inter,
                        float clamp, std::vector<float>& scratch, Pool& pool, Isa isa) {
  return mxfp4_rows_impl(rows, views, ready, nullptr, &wait_io, latent, inter, clamp, scratch, pool, isa);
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
