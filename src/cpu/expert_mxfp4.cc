#include "cpu/expert_mxfp4.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
#include <exception>
#include <memory>
#include <mutex>

#include "common/bf16.h"
#include "common/chrome_trace.h"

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

// Fast inline tanh(y) for y in (0, 5.5) accurate to < 1.5e-6 (~2500x tighter than BF16 half-ULP),
// avoiding libm calls that clobber live ZMM registers inside AVX-512 MoE bands.
inline float fast_tanh_pos(float y) {
  if (y <= 1.5f) {
    const float y2 = y * y;
    const float num = y * (135135.0f + y2 * (17325.0f + y2 * (378.0f + y2)));
    const float den = 135135.0f + y2 * (62370.0f + y2 * (3150.0f + 28.0f * y2));
    return num / den;
  }
  const float t = -2.8853900817779268f * y;  // -2 / ln(2)
  const float kf = std::nearbyint(t);
  const float f = t - kf;
  const float p = 1.0f + f * (0.69314718f + f * (0.24022651f + f * (0.05550411f + f * (0.00961813f + 0.00133336f * f))));
  const uint32_t scale_bits = uint32_t(127 + int(kf)) << 23;
  float scale;
  std::memcpy(&scale, &scale_bits, 4);
  const float e = p * scale;
  return (1.0f - e) / (1.0f + e);
}

inline uint16_t clamped_relu2_bits(float x, float clamp_scale, float inv_clamp) {
  if (x <= 0.0f) return 0;
  const float scaled = x * inv_clamp;
  // tanh(5.5) = 0.9999666: within 3.3e-5 of 1.0, >100x below BF16 half-ULP (3.9e-3).
  // Restrict the shortcut to BF16-representable clamp_scale values (e.g. default 16.0)
  // so arbitrary non-BF16 checkpoint clamps preserve exact std::tanh rounding.
  const float clamp_bf16 = common::bf16_to_f32(common::f32_to_bf16(clamp_scale));
  if (scaled >= 5.5f && clamp_scale == clamp_bf16) {
    return common::f32_to_bf16(clamp_bf16 * clamp_bf16);
  }
  float c = (scaled < 5.5f) ? (clamp_scale * fast_tanh_pos(scaled)) : (clamp_scale * std::tanh(scaled));
  uint32_t c_bits = 0;
  std::memcpy(&c_bits, &c, 4);
  const uint32_t low = c_bits & 0xFFFFu;
  if (low >= 0x7FC0u && low <= 0x8040u) [[unlikely]] {
    c = clamp_scale * std::tanh(scaled);
  }
  const float cb = common::bf16_to_f32(common::f32_to_bf16(c));
  if (cb <= 0.0f) return 0;
  return common::f32_to_bf16(cb * cb);
}

inline float clamped_relu2_pos_bf16(float x, float clamp_scale, float inv_clamp) {
  return common::bf16_to_f32(clamped_relu2_bits(x, clamp_scale, inv_clamp));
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
// Because table[0..15] == table[16..31] and vpermw reads only bits [4:0], no & 15 mask is needed.
template <uint32_t MR, bool Paired>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void dot4_bf16_multi(const uint8_t* __restrict q, const uint8_t* __restrict s, const uint8_t* next_q,
                     const uint16_t* const* __restrict xs, uint32_t K, float out[MR][4]) {
  const __m512i table = _mm512_broadcast_i64x4(_mm256_setr_epi16(
      0, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40c0, 0x4100, 0x4140,
      0, -0x4080, -0x4000, -0x3fc0, -0x3f80, -0x3f40, -0x3f00, -0x3ec0));
  __m512 acc[MR][4];
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m)
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) acc[m][r] = _mm512_setzero_ps();

  const uint32_t kb = K >> 5;
  const uint32_t qs = K >> 1;

  // Check once per 4-row group whether all UE8M0 scales lie in [1, 251] (normal BF16 range after
  // exponent-shifting E2M1x2 weights in {0..12}). When true (~100% of real weights), shift the
  // 16-entry BF16 lookup table once per row (masking out zero entries 0,8,16,24 via 0xFEFEFEFE)
  // and accumulate directly with vdpbf16ps — eliminating per-row zero-init vmovaps + vfmadd231ps.
  bool all_normal = true;
  if (kb == 24u) {
    const __m512i ones64 = _mm512_set1_epi8(1);
    const __m512i lim64 = _mm512_set1_epi8(char(250));
    const __m512i s0 = _mm512_sub_epi8(_mm512_loadu_si512(s), ones64);
    const __m256i s1 = _mm256_sub_epi8(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(s + 64)),
                                       _mm256_set1_epi8(1));
    const uint64_t bad0 = uint64_t(_mm512_cmpgt_epu8_mask(s0, lim64));
    const uint32_t bad1 = uint32_t(_mm256_cmpgt_epu8_mask(s1, _mm256_set1_epi8(char(250))));
    all_normal = (bad0 | bad1) == 0u;
  } else {
    for (uint32_t i = 0; i < 4u * kb; ++i) {
      if (uint32_t(s[i] - 1u) > 250u) {
        all_normal = false;
        break;
      }
    }
  }

  if (all_normal) [[likely]] {
    const __mmask32 nz_tbl = 0xFEFEFEFEu;
    for (uint32_t b = 0; b < kb; ++b) {
      // Four rows consume 4 x 16 bytes per block. Stream the next four rows
      // one cache line at a time, with no per-row prefetch branches.
      _mm_prefetch(reinterpret_cast<const char*>(next_q + size_t(b) * 64), _MM_HINT_T0);
      __m512bh av[MR];
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m)
        av[m] = (__m512bh)_mm512_loadu_si512(xs[m] + (b << 5));
      __m512i pair;
#pragma GCC unroll 4
      for (uint32_t r = 0; r < 4; ++r) {
        __m512i indices;
        if constexpr (Paired) {
          if (!(r & 1)) {
            const auto* p = reinterpret_cast<const __m256i*>(q + size_t(b) * 64 + r * 16);
            pair = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p));
          }
          indices = (r & 1) ? _mm512_srli_epi16(pair, 4) : pair;
        } else {
          const uint8_t* qp = q + size_t(r) * qs + (b << 4);
          const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
          const auto lo = _mm256_cvtepu8_epi16(bytes);
          indices = _mm512_cvtepu8_epi16(_mm256_or_si256(lo, _mm256_slli_epi16(lo, 4)));
        }
        const __m512i ed = _mm512_set1_epi16(int16_t((int(s[size_t(r) * kb + b]) - 127) << 7));
        const __m512i stbl = _mm512_mask_add_epi16(table, nz_tbl, table, ed);
        const auto ws = (__m512bh)_mm512_permutexvar_epi16(indices, stbl);
#pragma GCC unroll 4
        for (uint32_t m = 0; m < MR; ++m) {
          acc[m][r] = _mm512_dpbf16_ps(acc[m][r], av[m], ws);
        }
      }
    }
  } else {
    for (uint32_t b = 0; b < kb; ++b) {
      _mm_prefetch(reinterpret_cast<const char*>(next_q + size_t(b) * 64), _MM_HINT_T0);
      __m512bh av[MR];
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m)
        av[m] = (__m512bh)_mm512_loadu_si512(xs[m] + (b << 5));
      __m512i pair;
#pragma GCC unroll 4
      for (uint32_t r = 0; r < 4; ++r) {
        __m512i indices;
        if constexpr (Paired) {
          if (!(r & 1)) {
            const auto* p = reinterpret_cast<const __m256i*>(q + size_t(b) * 64 + r * 16);
            pair = _mm512_cvtepu8_epi16(_mm256_loadu_si256(p));
          }
          indices = (r & 1) ? _mm512_srli_epi16(pair, 4) : pair;
        } else {
          const uint8_t* qp = q + size_t(r) * qs + (b << 4);
          const auto bytes = _mm_loadu_si128(reinterpret_cast<const __m128i*>(qp));
          const auto lo = _mm256_cvtepu8_epi16(bytes);
          indices = _mm512_cvtepu8_epi16(_mm256_or_si256(lo, _mm256_slli_epi16(lo, 4)));
        }
        const auto w = (__m512bh)_mm512_permutexvar_epi16(indices, table);
        const __m512 vsc = _mm512_castsi512_ps(_mm512_set1_epi32(int(uint32_t(s[size_t(r) * kb + b]) << 23)));
#pragma GCC unroll 4
        for (uint32_t m = 0; m < MR; ++m) {
          const auto prod = _mm512_dpbf16_ps(_mm512_setzero_ps(), av[m], w);
          acc[m][r] = _mm512_fmadd_ps(prod, vsc, acc[m][r]);
        }
      }
    }
  }
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m) {
    // Finish four dots together, keeping GCC's _mm512_reduce_add_ps tree (8, 4, 2, 1).
    __m128 v[4];
#pragma GCC unroll 4
    for (uint32_t r = 0; r < 4; ++r) {
      const __m512 a = acc[m][r];
      const __m256 hi = _mm256_castpd_ps(_mm512_extractf64x4_pd(_mm512_castps_pd(a), 1));
      const __m256 sum = _mm256_add_ps(hi, _mm512_castps512_ps256(a));
      v[r] = _mm_add_ps(_mm256_extractf128_ps(sum, 1), _mm256_castps256_ps128(sum));
    }
    _MM_TRANSPOSE4_PS(v[0], v[1], v[2], v[3]);
    const __m128 dots = _mm_add_ps(_mm_add_ps(v[0], v[2]), _mm_add_ps(v[1], v[3]));
    _mm_storeu_ps(out[m], _mm_mul_ps(dots, _mm_set1_ps(0.5f)));
  }
}

// BF16 lookup table for doubled E2M1 values {0, ±1, ±2, ±3, ±4, ±6, ±8, ±12}.
// Exact in BF16; paired with BF16-rounded clamped_relu2 activations via vdpbf16ps.
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
inline __m512i e2m1_x2_bf16_table() {
  return _mm512_broadcast_i64x4(_mm256_setr_epi16(
      0, 0x3f80, 0x4000, 0x4040, 0x4080, 0x40c0, 0x4100, 0x4140,
      0, -0x4080, -0x4000, -0x3fc0, -0x3f80, -0x3f40, -0x3f00, -0x3ec0));
}

// Multi-row gather-free AVX-512 BF16 sparse block kernel for first-touch row-major w2.
// Pairs fixed even/odd neurons (2k, 2k+1) via vdpbf16ps (both nibbles live in byte k of each
// 16-byte block), sharing loads, 16x16 transposes, and vpermw decodes across MR in {1..4} rows
// while preserving bitwise identity across MR=1..4 and between raw and transposed w2.
template <uint32_t MR>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void raw_sparse_block_avx512_bf16_multi(const Mxfp4ExpertView& ex, uint32_t b,
                                        const uint32_t h_pairs[MR][16], const uint16_t pair_mask[MR],
                                        uint32_t any_mask, uint32_t even_mask, uint32_t odd_mask,
                                        uint32_t j0, uint32_t j1, uint32_t inter, const float rw[MR],
                                        float* __restrict const y_dst[MR]) {
  const __m512i table = e2m1_x2_bf16_table();
  const size_t q_stride = inter >> 1;
  const size_t s_stride = inter >> 5;
  const uint32_t n_active_pairs = uint32_t(__builtin_popcount(any_mask));
  __m512 vrw[MR];
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m) vrw[m] = _mm512_set1_ps(rw[m] * 0.5f);

  for (uint32_t j = j0; j < j1; j += 16) {
    const uint8_t* base = ex.w2_q + size_t(j) * q_stride + (b << 4);
    if (j + 16 < j1) {
      const uint8_t* pnext = base + 16 * q_stride;
      for (uint32_t k = 0; k < 16; ++k)
        _mm_prefetch(reinterpret_cast<const char*>(pnext + size_t(k) * q_stride), _MM_HINT_T0);
    }

    __m512 acc[MR];
#pragma GCC unroll 4
    for (uint32_t m = 0; m < MR; ++m) acc[m] = _mm512_setzero_ps();

    if (n_active_pairs <= 4) {
      uint32_t msk = any_mask;
      while (msk) {
        const uint32_t k = uint32_t(__builtin_ctz(msk));
        msk &= msk - 1u;
        alignas(16) uint8_t b16[16];
#pragma GCC unroll 16
        for (uint32_t r = 0; r < 16; ++r) b16[r] = base[size_t(r) * q_stride + k];
        const __m128i v = _mm_load_si128(reinterpret_cast<const __m128i*>(b16));
        const __m128i n0 = ((even_mask >> k) & 1u) ? v : _mm_setzero_si128();
        const __m128i n1 = ((odd_mask >> k) & 1u) ? _mm_srli_epi16(v, 4) : _mm_setzero_si128();
        const __m256i paired = _mm256_set_m128i(_mm_unpackhi_epi8(n0, n1), _mm_unpacklo_epi8(n0, n1));
        const __m512bh w = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(paired), table);
#pragma GCC unroll 4
        for (uint32_t m = 0; m < MR; ++m) {
          const __m512bh vhp = (__m512bh)_mm512_set1_epi32(int(h_pairs[m][k]));
          acc[m] = _mm512_dpbf16_ps(acc[m], w, vhp);
        }
      }
    } else {
      __m128i rows[16], cols[16];
#pragma GCC unroll 16
      for (uint32_t r = 0; r < 16; ++r)
        rows[r] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(base + size_t(r) * q_stride));
      transpose_16x16_u8(rows, cols);
      uint32_t msk = any_mask;
      while (msk) {
        const uint32_t k = uint32_t(__builtin_ctz(msk));
        msk &= msk - 1u;
        const __m128i v = cols[k];
        const __m128i n0 = ((even_mask >> k) & 1u) ? v : _mm_setzero_si128();
        const __m128i n1 = ((odd_mask >> k) & 1u) ? _mm_srli_epi16(v, 4) : _mm_setzero_si128();
        const __m256i paired = _mm256_set_m128i(_mm_unpackhi_epi8(n0, n1), _mm_unpacklo_epi8(n0, n1));
        const __m512bh w = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(paired), table);
#pragma GCC unroll 4
        for (uint32_t m = 0; m < MR; ++m) {
          const __m512bh vhp = (__m512bh)_mm512_set1_epi32(int(h_pairs[m][k]));
          acc[m] = _mm512_dpbf16_ps(acc[m], w, vhp);
        }
      }
    }

    alignas(16) uint8_t s16[16];
    const uint8_t* sb = ex.w2_s + size_t(j) * s_stride + b;
#pragma GCC unroll 16
    for (uint32_t r = 0; r < 16; ++r) s16[r] = sb[size_t(r) * s_stride];
    const __m512i sv = _mm512_cvtepu8_epi32(_mm_load_si128(reinterpret_cast<const __m128i*>(s16)));
    const __m512 sc_raw = _mm512_castsi512_ps(_mm512_slli_epi32(sv, 23));
#pragma GCC unroll 4
    for (uint32_t m = 0; m < MR; ++m) {
      if (MR == 1 || pair_mask[m]) {
        const __m512 sc = _mm512_mul_ps(sc_raw, vrw[m]);
        _mm512_storeu_ps(y_dst[m] + j, _mm512_fmadd_ps(acc[m], sc, _mm512_loadu_ps(y_dst[m] + j)));
      }
    }
  }
}

// Multi-row AVX-512 BF16 sparse K-outer w2 accumulation for transposed w2_q_t / w2_s_t.
// Shares active w2_q_t row loads and vpermw E2M1 decodes across MR in {1..4} rows hitting
// the same expert while keeping exact register-spill-free ZMM blocking (16..24 accumulators)
// and bitwise identity across MR=1..4 and raw_sparse_block_avx512_bf16_multi.
template <uint32_t MR>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void sparse_w2_block_avx512_bf16_multi(const uint8_t* __restrict w2_q_t, const uint8_t* __restrict w2_s_t,
                                       uint32_t b, const uint32_t h_pairs[MR][16], const uint16_t pair_mask[MR],
                                       uint32_t any_mask, uint32_t even_mask, uint32_t odd_mask,
                                       uint32_t latent, const float rw[MR], float* __restrict const y_dst[MR]) {
  const __m512i table = e2m1_x2_bf16_table();
  const uint32_t q_stride = latent >> 1;
  const uint32_t jblocks = latent >> 5;
  const uint32_t i_base = b << 5;
  const uint8_t* s_row = w2_s_t + size_t(b) * latent;

  // Keep total live ZMM accumulators <= 16 so MR=1..4 stay completely register-spill-free on Zen 4
  // (32 ZMMs: <=16 acc + 1 table + <=4 vhp + 4 decode temps = <=25 ZMMs; vrw computed only in epilogue).
  constexpr uint32_t kJbStep = (MR == 1) ? 8u : (MR == 2 ? 4u : 2u);
  constexpr uint32_t kPairs = kJbStep >> 1;

  for (uint32_t jb0 = 0; jb0 < jblocks; jb0 += kJbStep) {
    const uint32_t nb = std::min<uint32_t>(kJbStep, jblocks - jb0);
    const uint32_t col_byte_off = jb0 << 4;

    if (nb == kJbStep) {
      __m512 acc[MR][2 * kJbStep];
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m)
        for (uint32_t u = 0; u < 2 * kJbStep; ++u) acc[m][u] = _mm512_setzero_ps();

      uint32_t msk = any_mask;
      while (msk) {
        const uint32_t k = uint32_t(__builtin_ctz(msk));
        msk &= msk - 1u;
        const bool has0 = ((even_mask >> k) & 1u) != 0;
        const bool has1 = ((odd_mask >> k) & 1u) != 0;
        const uint8_t* rq0 = has0 ? (w2_q_t + size_t(i_base + (k << 1)) * q_stride + col_byte_off) : nullptr;
        const uint8_t* rq1 = has1 ? (w2_q_t + size_t(i_base + (k << 1) + 1) * q_stride + col_byte_off) : nullptr;

        __m512bh vhp[MR];
#pragma GCC unroll 4
        for (uint32_t m = 0; m < MR; ++m) {
          vhp[m] = (__m512bh)_mm512_set1_epi32(int(h_pairs[m][k]));
        }

#pragma GCC unroll 4
        for (uint32_t p = 0; p < kPairs; ++p) {
          const __m256i b0 = has0 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rq0 + (p << 5))) : _mm256_setzero_si256();
          const __m256i b1 = has1 ? _mm256_loadu_si256(reinterpret_cast<const __m256i*>(rq1 + (p << 5))) : _mm256_setzero_si256();
          const __m256i hi0 = _mm256_srli_epi16(b0, 4);
          const __m256i hi1 = _mm256_srli_epi16(b1, 4);
          const __m512bh w_lo0 = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_unpacklo_epi8(b0, b1)), table);
          const __m512bh w_lo1 = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_unpackhi_epi8(b0, b1)), table);
          const __m512bh w_hi0 = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_unpacklo_epi8(hi0, hi1)), table);
          const __m512bh w_hi1 = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(_mm256_unpackhi_epi8(hi0, hi1)), table);
#pragma GCC unroll 4
          for (uint32_t m = 0; m < MR; ++m) {
            acc[m][4 * p + 0] = _mm512_dpbf16_ps(acc[m][4 * p + 0], w_lo0, vhp[m]);
            acc[m][4 * p + 1] = _mm512_dpbf16_ps(acc[m][4 * p + 1], w_lo1, vhp[m]);
            acc[m][4 * p + 2] = _mm512_dpbf16_ps(acc[m][4 * p + 2], w_hi0, vhp[m]);
            acc[m][4 * p + 3] = _mm512_dpbf16_ps(acc[m][4 * p + 3], w_hi1, vhp[m]);
          }
        }
      }

      __m512 vrw[MR];
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m) vrw[m] = _mm512_set1_ps(rw[m] * 0.5f);

#pragma GCC unroll 4
      for (uint32_t p = 0; p < kPairs; ++p) {
        const uint32_t ja = (jb0 + 2 * p) << 5;
        const __m512i sva0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + ja)));
        const __m512i sva1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + ja + 16)));
        const __m512 sra0 = _mm512_castsi512_ps(_mm512_slli_epi32(sva0, 23));
        const __m512 sra1 = _mm512_castsi512_ps(_mm512_slli_epi32(sva1, 23));

        const uint32_t jb = (jb0 + 2 * p + 1) << 5;
        const __m512i svb0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + jb)));
        const __m512i svb1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + jb + 16)));
        const __m512 srb0 = _mm512_castsi512_ps(_mm512_slli_epi32(svb0, 23));
        const __m512 srb1 = _mm512_castsi512_ps(_mm512_slli_epi32(svb1, 23));

#pragma GCC unroll 4
        for (uint32_t m = 0; m < MR; ++m) {
          if (MR == 1 || pair_mask[m]) {
            const __m512 lo_a = _mm512_shuffle_f32x4(acc[m][4 * p + 0], acc[m][4 * p + 1], 0x44);
            const __m512 lo_b = _mm512_shuffle_f32x4(acc[m][4 * p + 0], acc[m][4 * p + 1], 0xEE);
            const __m512 hi_a = _mm512_shuffle_f32x4(acc[m][4 * p + 2], acc[m][4 * p + 3], 0x44);
            const __m512 hi_b = _mm512_shuffle_f32x4(acc[m][4 * p + 2], acc[m][4 * p + 3], 0xEE);

            float* ym = y_dst[m];
            _mm512_storeu_ps(ym + ja, _mm512_fmadd_ps(lo_a, _mm512_mul_ps(sra0, vrw[m]), _mm512_loadu_ps(ym + ja)));
            _mm512_storeu_ps(ym + ja + 16, _mm512_fmadd_ps(hi_a, _mm512_mul_ps(sra1, vrw[m]), _mm512_loadu_ps(ym + ja + 16)));
            _mm512_storeu_ps(ym + jb, _mm512_fmadd_ps(lo_b, _mm512_mul_ps(srb0, vrw[m]), _mm512_loadu_ps(ym + jb)));
            _mm512_storeu_ps(ym + jb + 16, _mm512_fmadd_ps(hi_b, _mm512_mul_ps(srb1, vrw[m]), _mm512_loadu_ps(ym + jb + 16)));
          }
        }
      }
    } else {
      __m512 vrw[MR];
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m) vrw[m] = _mm512_set1_ps(rw[m] * 0.5f);
      __m512 acc[MR][2 * kJbStep];
      for (uint32_t m = 0; m < MR; ++m)
        for (uint32_t u = 0; u < nb * 2; ++u) acc[m][u] = _mm512_setzero_ps();

      uint32_t msk = any_mask;
      while (msk) {
        const uint32_t k = uint32_t(__builtin_ctz(msk));
        msk &= msk - 1u;
        const bool has0 = ((even_mask >> k) & 1u) != 0;
        const bool has1 = ((odd_mask >> k) & 1u) != 0;
        const uint8_t* rq0 = has0 ? (w2_q_t + size_t(i_base + (k << 1)) * q_stride + col_byte_off) : nullptr;
        const uint8_t* rq1 = has1 ? (w2_q_t + size_t(i_base + (k << 1) + 1) * q_stride + col_byte_off) : nullptr;
        for (uint32_t u = 0; u < nb; ++u) {
          const __m128i b0 = has0 ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq0 + (u << 4))) : _mm_setzero_si128();
          const __m128i b1 = has1 ? _mm_loadu_si128(reinterpret_cast<const __m128i*>(rq1 + (u << 4))) : _mm_setzero_si128();
          const __m128i hi0 = _mm_srli_epi16(b0, 4);
          const __m128i hi1 = _mm_srli_epi16(b1, 4);
          const __m256i plo = _mm256_set_m128i(_mm_unpackhi_epi8(b0, b1), _mm_unpacklo_epi8(b0, b1));
          const __m256i phi = _mm256_set_m128i(_mm_unpackhi_epi8(hi0, hi1), _mm_unpacklo_epi8(hi0, hi1));
          const __m512bh w_lo = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(plo), table);
          const __m512bh w_hi = (__m512bh)_mm512_permutexvar_epi16(_mm512_cvtepu8_epi16(phi), table);
          for (uint32_t m = 0; m < MR; ++m) {
            const __m512bh vhp = (__m512bh)_mm512_set1_epi32(int(h_pairs[m][k]));
            acc[m][2 * u + 0] = _mm512_dpbf16_ps(acc[m][2 * u + 0], w_lo, vhp);
            acc[m][2 * u + 1] = _mm512_dpbf16_ps(acc[m][2 * u + 1], w_hi, vhp);
          }
        }
      }
      for (uint32_t u = 0; u < nb; ++u) {
        const uint32_t j_off = (jb0 + u) << 5;
        const __m512i sv0 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + j_off)));
        const __m512i sv1 = _mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(s_row + j_off + 16)));
        const __m512 sr0 = _mm512_castsi512_ps(_mm512_slli_epi32(sv0, 23));
        const __m512 sr1 = _mm512_castsi512_ps(_mm512_slli_epi32(sv1, 23));
        for (uint32_t m = 0; m < MR; ++m) {
          if (MR == 1 || pair_mask[m]) {
            float* ym = y_dst[m];
            _mm512_storeu_ps(ym + j_off, _mm512_fmadd_ps(acc[m][2 * u + 0], _mm512_mul_ps(sr0, vrw[m]), _mm512_loadu_ps(ym + j_off)));
            _mm512_storeu_ps(ym + j_off + 16,
                             _mm512_fmadd_ps(acc[m][2 * u + 1], _mm512_mul_ps(sr1, vrw[m]), _mm512_loadu_ps(ym + j_off + 16)));
          }
        }
      }
    }
  }
}

// Fused W1 + sparse W2 for one distinct expert over block band [b0, b1), sharing both W1 and W2
// weight loads and decodes across MR in {1..4} routed rows with zero intermediate barrier or cache.
template <uint32_t MR, bool Transposed = true>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void fused_expert_band_bf16(const Mxfp4ExpertView& ex, uint32_t b0, uint32_t b1,
                            const uint16_t* const xs[MR], const float rw[MR],
                            float* __restrict const y_dst[MR], uint32_t latent, uint32_t inter,
                            float clamp_scale, float inv_clamp) {
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m) std::memset(y_dst[m], 0, size_t(latent) * sizeof(float));

  const uint32_t w1_q_stride = latent >> 1;
  const uint32_t w1_s_stride = latent >> 5;

  // Four consecutive raw W2 blocks share a cache line in each output row. Keep
  // their activations local and consume them in order before moving to the next tile.
  struct Block {
    uint32_t pairs[MR][16];
    uint16_t mask[MR];
    uint32_t even, odd;
  } blocks[Transposed ? 1 : 4];
  for (uint32_t b = b0; b < b1; ++b) {
    const uint32_t r0 = b << 5;
    auto& block = blocks[Transposed ? 0 : (b - b0) % 4];
    auto& h_pairs = block.pairs;
    auto& pair_mask = block.mask;
#pragma GCC unroll 4
    for (uint32_t m = 0; m < MR; ++m) pair_mask[m] = 0;
    uint32_t even_mask = 0u, odd_mask = 0u;

    if constexpr (Transposed) {
      // Prefetch W2 scale row for block b (768 bytes = 12 cache lines) ahead of sparse_w2.
      const uint8_t* ws = ex.w2_s + size_t(b) * latent;
      for (uint32_t off = 0; off < latent; off += 64)
        _mm_prefetch(reinterpret_cast<const char*>(ws + off), _MM_HINT_T0);
    }
    for (uint32_t t = 0; t < 32; t += 4) {
      const uint32_t next = std::min(r0 + t + 8, inter - 4);
      float o[MR][4];
      const auto* q = ex.w1_q + size_t(r0 + t) * w1_q_stride;
      const auto* s = ex.w1_s + size_t(r0 + t) * w1_s_stride;
      const auto* pf = ex.w1_q + size_t(next) * w1_q_stride;
      _mm_prefetch(reinterpret_cast<const char*>(ex.w1_s + size_t(next) * w1_s_stride), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(ex.w1_s + size_t(next) * w1_s_stride + 64), _MM_HINT_T0);
      if (Transposed && ex.w1_paired) dot4_bf16_multi<MR, true>(q, s, pf, xs, latent, o);
      else dot4_bf16_multi<MR, false>(q, s, pf, xs, latent, o);
      const uint32_t p0 = t >> 1;
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m) {
        for (uint32_t dp = 0; dp < 2; ++dp) {
          const uint16_t h0 = clamped_relu2_bits(o[m][2 * dp], clamp_scale, inv_clamp);
          const uint16_t h1 = clamped_relu2_bits(o[m][2 * dp + 1], clamp_scale, inv_clamp);
          const uint32_t hp = uint32_t(h0) | (uint32_t(h1) << 16);
          const uint32_t pk = p0 + dp;
          h_pairs[m][pk] = hp;
          if (hp) {
            pair_mask[m] |= uint16_t(1u << pk);
            if (h0) even_mask |= (1u << pk);
            if (h1) odd_mask |= (1u << pk);
          }
        }
      }
      if constexpr (Transposed) {
        // Fetch each active W2 row once, while the remaining W1 dots are still in flight.
        for (uint32_t i = 0; i < 4; ++i) {
          const uint32_t mask = (i & 1) ? odd_mask : even_mask;
          if ((mask >> (p0 + (i >> 1))) & 1u) {
            const auto* row = ex.w2_q + size_t(r0 + t + i) * w1_q_stride;
            for (uint32_t off = 0; off < w1_q_stride; off += 64)
              _mm_prefetch(reinterpret_cast<const char*>(row + off), _MM_HINT_T0);
          }
        }
      }
    }

    const uint32_t any_mask = even_mask | odd_mask;
    if constexpr (Transposed) {
      if (any_mask)
        sparse_w2_block_avx512_bf16_multi<MR>(ex.w2_q, ex.w2_s, b, h_pairs, pair_mask, any_mask, even_mask, odd_mask,
                                              latent, rw, y_dst);
      continue;
    }
    block.even = even_mask;
    block.odd = odd_mask;
    const uint32_t count = (b - b0) % 4 + 1;
    if (count < 4 && b + 1 < b1) continue;
    for (uint32_t j = 0; j < latent; j += 64) {
      for (uint32_t i = 0; i < count; ++i) {
        const auto& h = blocks[i];
        if (h.even | h.odd)
          raw_sparse_block_avx512_bf16_multi<MR>(ex, b + 1 - count + i, h.pairs, h.mask, h.even | h.odd,
                                                 h.even, h.odd, j, std::min(j + 64, latent), inter, rw, y_dst);
      }
    }
  }
}

// Stage-1 W1-only + Stage-2 raw-W2-only split helpers for W1-first NVMe CQE pipelining.
// Produces bitwise identical outputs to fused_expert_band_bf16<MR, false> while letting CPU
// workers compute W1 as soon as W1 DMA chunks arrive and W2 is still streaming from NVMe.
struct ColdBlockAct {
  uint32_t pairs[4][16];
  uint16_t mask[4];
  uint32_t even;
  uint32_t odd;
};

template <uint32_t MR>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void w1_band_bf16_raw(const Mxfp4ExpertView& ex, uint32_t b0, uint32_t b1,
                      const uint16_t* const xs[MR], uint32_t latent, uint32_t inter,
                      float clamp_scale, float inv_clamp, ColdBlockAct* out_blocks) {
  const uint32_t w1_q_stride = latent >> 1;
  const uint32_t w1_s_stride = latent >> 5;
  for (uint32_t b = b0; b < b1; ++b) {
    const uint32_t r0 = b << 5;
    auto& block = out_blocks[b - b0];
#pragma GCC unroll 4
    for (uint32_t m = 0; m < MR; ++m) block.mask[m] = 0;
    uint32_t even_mask = 0u, odd_mask = 0u;
    for (uint32_t t = 0; t < 32; t += 4) {
      const uint32_t next = std::min(r0 + t + 8, inter - 4);
      float o[MR][4];
      const auto* q = ex.w1_q + size_t(r0 + t) * w1_q_stride;
      const auto* s = ex.w1_s + size_t(r0 + t) * w1_s_stride;
      const auto* pf = ex.w1_q + size_t(next) * w1_q_stride;
      _mm_prefetch(reinterpret_cast<const char*>(ex.w1_s + size_t(next) * w1_s_stride), _MM_HINT_T0);
      _mm_prefetch(reinterpret_cast<const char*>(ex.w1_s + size_t(next) * w1_s_stride + 64), _MM_HINT_T0);
      dot4_bf16_multi<MR, false>(q, s, pf, xs, latent, o);
      const uint32_t p0 = t >> 1;
#pragma GCC unroll 4
      for (uint32_t m = 0; m < MR; ++m) {
        for (uint32_t dp = 0; dp < 2; ++dp) {
          const uint16_t h0 = clamped_relu2_bits(o[m][2 * dp], clamp_scale, inv_clamp);
          const uint16_t h1 = clamped_relu2_bits(o[m][2 * dp + 1], clamp_scale, inv_clamp);
          const uint32_t hp = uint32_t(h0) | (uint32_t(h1) << 16);
          const uint32_t pk = p0 + dp;
          block.pairs[m][pk] = hp;
          if (hp) {
            block.mask[m] |= uint16_t(1u << pk);
            if (h0) even_mask |= (1u << pk);
            if (h1) odd_mask |= (1u << pk);
          }
        }
      }
    }
    block.even = even_mask;
    block.odd = odd_mask;
  }
}

template <uint32_t MR>
__attribute__((target("avx512bf16,avx512bw,avx512vl")))
void w2_band_bf16_raw(const Mxfp4ExpertView& ex, uint32_t b0, uint32_t b1,
                      const ColdBlockAct* blocks, const float rw[MR],
                      float* __restrict const y_dst[MR], uint32_t latent, uint32_t inter) {
#pragma GCC unroll 4
  for (uint32_t m = 0; m < MR; ++m) std::memset(y_dst[m], 0, size_t(latent) * sizeof(float));
  for (uint32_t base = b0; base < b1; base += 4) {
    const uint32_t count = std::min(4u, b1 - base);
    for (uint32_t j = 0; j < latent; j += 64) {
      for (uint32_t i = 0; i < count; ++i) {
        const auto& h = blocks[(base - b0) + i];
        if (h.even | h.odd)
          raw_sparse_block_avx512_bf16_multi<MR>(ex, base + i, h.pairs, h.mask, h.even | h.odd,
                                                 h.even, h.odd, j, std::min(j + 64, latent), inter, rw, y_dst);
      }
    }
  }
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
      for (uint32_t k = 0; k < 16; ++k)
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
        if (m + 4 < nnz) {
          const uint8_t* nq = w2_q_t + size_t(i_base + nz_t[m + 4]) * q_stride + col_byte_off;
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
  float* y_tls;   // [kFusedParts * latent]
  Isa isa;
};

// Single-pass fused w1 + sparse w2 over all (expert, 32-row block) pairs (AVX-512 FP32 / AVX2 fallback).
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
    uint32_t nnz = 0;

    const uint32_t r0 = b << 5;
    if (c->isa == Isa::Avx512) {
      for (uint32_t t = 0; t < 32; t += 4) {
        if (t + 4 < 32) {
          const uint8_t* pf = ex.w1_q + size_t(r0 + t + 4) * w1_q_stride;
          _mm_prefetch(reinterpret_cast<const char*>(pf), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf + w1_q_stride), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf + 2 * w1_q_stride), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(pf + 3 * w1_q_stride), _MM_HINT_T0);
        }
        float o[4];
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

    if (nnz > 0) {
      if (c->isa == Isa::Avx512) {
        if (!ex.w2_transposed) raw_sparse_block_avx512(ex, b, nz_t_buf, nz_h_buf, nnz, c->latent, c->inter, y_local);
        else sparse_w2_block_avx512(ex.w2_q, ex.w2_s, b, nz_t_buf, nz_h_buf, nnz, c->latent, ex.route_weight, y_local);
      } else {
        if (!ex.w2_transposed) raw_sparse_block_avx2(ex, b, nz_t_buf, nz_h_buf, nnz, c->latent, c->inter, y_local);
        else sparse_w2_block_avx2(ex.w2_q, ex.w2_s, b, nz_t_buf, nz_h_buf, nnz, c->latent, ex.route_weight, y_local);
      }
    }
  }
}

__attribute__((target("avx512f")))
void reduce_y_avx512_range(float* dst, const float* parts, uint32_t workers, uint32_t latent, uint32_t j0, uint32_t j1) {
  uint32_t j = j0;
  for (; j + 16 <= j1; j += 16) {
    __m512 acc = _mm512_loadu_ps(parts + j);
    for (uint32_t t = 1; t < workers; ++t) {
      acc = _mm512_add_ps(acc, _mm512_loadu_ps(parts + size_t(t) * latent + j));
    }
    _mm512_storeu_ps(dst + j, acc);
  }
  for (; j < j1; ++j) {
    float v = parts[j];
    for (uint32_t t = 1; t < workers; ++t) v += parts[size_t(t) * latent + j];
    dst[j] = v;
  }
}

__attribute__((target("avx512f")))
void reduce_y_avx512(float* dst, const float* parts, uint32_t workers, uint32_t latent) {
  reduce_y_avx512_range(dst, parts, workers, latent, 0u, latent);
}

enum class ReduceMode : uint8_t { Serial, ParallelBarrier, ParallelSingleRow, InlineCountdown };

// Unified async worker scheduler shared by AVX-512 BF16 and AVX-512 FP32 / AVX2 paths:
// overlaps optional parallel promotion and RAM-hit evaluation with in-flight NVMe DMA,
// incrementally dispatches cold-miss work as W1/W2 CQEs arrive, and optionally reduces in parallel.
// wait_some_cb encodes each notification as (view_idx << 1) | stage (stage 0 = W1 ready, stage 1 = W2 ready).
template <class RunHit, class RunMiss, class RunMissW1, class RunMissW2, class CanSplit, class MissView, class MissReady,
          class ReduceRow>
double run_async_pipelined(size_t n_hits, size_t n_misses, uint32_t ready, uint32_t total_views,
                           uint32_t n_rows, ReduceMode reduce_mode,
                           std::function_ref<void(unsigned, unsigned)>* promote_cb,
                           std::function_ref<uint32_t(uint32_t*, uint32_t)>* wait_some_cb,
                           std::function_ref<void()> wait_io_cb, Pool& pool,
                           RunHit&& run_hit, RunMiss&& run_miss, RunMissW1&& run_miss_w1, RunMissW2&& run_miss_w2,
                           CanSplit&& can_split, MissView&& miss_view, MissReady&& miss_ready, ReduceRow&& reduce_row,
                           std::function_ref<void()>* on_tick_cb = nullptr) {
  using Clock = std::chrono::steady_clock;
  const unsigned workers = pool.threads();
  const bool has_misses = ready < total_views;
  const uint32_t n_cold = has_misses ? (total_views - ready) : 0u;
  const bool incremental = wait_some_cb != nullptr && n_cold >= 1 && workers > 1 && n_misses > 0;
  const bool do_par_reduce =
      (reduce_mode == ReduceMode::ParallelBarrier && n_rows > 1 && workers > 1) ||
      (reduce_mode == ReduceMode::ParallelSingleRow && n_rows == 1 && workers > 1);

  std::atomic<uint32_t> next_hit{0}, next_miss{0}, next_reduce{0};
  std::atomic<unsigned> bar_arr{0}, bar_gen{0};
  std::atomic<bool> io_claimed{false}, io_done{!has_misses}, failed{false};
  constexpr uint32_t kStackCold = 64;
  constexpr size_t kStackMiss = 512;
  // Bitmask per cold expert: bit 0 = W1 ready, bit 1 = W2 ready (3 = fully ready).
  std::atomic<uint8_t> cold_ready_stack[kStackCold];
  std::unique_ptr<std::atomic<uint8_t>[]> cold_ready_heap;
  std::atomic<uint8_t>* cold_ready_ptr = cold_ready_stack;
  if (incremental) {
    if (n_cold > kStackCold) {
      cold_ready_heap = std::make_unique<std::atomic<uint8_t>[]>(n_cold);
      cold_ready_ptr = cold_ready_heap.get();
    }
    for (uint32_t i = 0; i < n_cold; ++i) cold_ready_ptr[i].store(0, std::memory_order_relaxed);
  }
  // Per-miss-job state: 0 = unclaimed, 1 = W1 running, 2 = W1 done (awaiting W2), 3 = W2 running/done.
  std::atomic<uint8_t> miss_claimed_stack[kStackMiss];
  std::unique_ptr<std::atomic<uint8_t>[]> miss_claimed_heap;
  std::atomic<uint8_t>* miss_claimed_ptr = miss_claimed_stack;
  if (incremental) {
    if (n_misses > kStackMiss) {
      miss_claimed_heap = std::make_unique<std::atomic<uint8_t>[]>(n_misses);
      miss_claimed_ptr = miss_claimed_heap.get();
    }
    for (size_t i = 0; i < n_misses; ++i) miss_claimed_ptr[i].store(0, std::memory_order_relaxed);
  }
  std::atomic<uint32_t> miss_remaining{uint32_t(n_misses)};
  std::exception_ptr error;
  std::mutex error_mu;
  double fetch_ms = 0.0;

  auto run_async = [&](unsigned tid) {
    const uint32_t wtid = common::chrome_trace::kTidWorkerBase + tid;
    if (promote_cb) {
      {
        common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe",
                                            "mxfp4_promote_parallel");
        (*promote_cb)(tid, workers);
      }
      spin_barrier(bar_arr, bar_gen, workers);
    }
    if (n_hits > 0) {
      common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe", "mxfp4_hits_w1w2");
      for (uint32_t i; (i = next_hit.fetch_add(1, std::memory_order_relaxed)) < n_hits;) {
        run_hit(i);
        if (on_tick_cb) (*on_tick_cb)();
      }
    }
    if (has_misses) {
      if (incremental) {
        if (!io_claimed.exchange(true, std::memory_order_acq_rel)) {
          const auto t_wait = Clock::now();
          {
            common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "io_wait", "mxfp4_wait_nvme");
            try {
              uint32_t done_tok[32];
              for (;;) {
                const uint32_t got = (*wait_some_cb)(done_tok, 32);
                if (got == 0) break;
                for (uint32_t g = 0; g < got; ++g) {
                  const uint32_t v = done_tok[g] >> 1;
                  const uint8_t bit = uint8_t(1u << (done_tok[g] & 1u));
                  if (v >= ready && v < total_views) {
                    cold_ready_ptr[v - ready].fetch_or(bit, std::memory_order_release);
                  }
                }
              }
              wait_io_cb();
              for (uint32_t i = 0; i < n_cold; ++i) cold_ready_ptr[i].store(3u, std::memory_order_release);
            } catch (...) {
              {
                std::lock_guard lock(error_mu);
                error = std::current_exception();
              }
              failed.store(true, std::memory_order_release);
            }
          }
          fetch_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wait).count();
          io_done.store(true, std::memory_order_release);
        }
        while (miss_remaining.load(std::memory_order_acquire) > 0 && !failed.load(std::memory_order_acquire)) {
          bool did_work = false;
          const bool all_io = io_done.load(std::memory_order_acquire);
          for (size_t i = 0; i < n_misses; ++i) {
            uint8_t st = miss_claimed_ptr[i].load(std::memory_order_acquire);
            if (st == 3u || st == 1u) continue;
            if (st == 2u) {
              const uint32_t v = miss_view(i);
              if (all_io || (cold_ready_ptr[v - ready].load(std::memory_order_acquire) & 2u)) {
                uint8_t exp = 2u;
                if (miss_claimed_ptr[i].compare_exchange_strong(exp, 3u, std::memory_order_acq_rel)) {
                  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe",
                                                      "mxfp4_miss_w2");
                  run_miss_w2(i);
                  miss_remaining.fetch_sub(1, std::memory_order_release);
                  did_work = true;
                  break;
                }
              }
              continue;
            }
            // st == 0: check if fully ready (fused) or W1-only ready (split pipeline).
            if (miss_ready(i, cold_ready_ptr, all_io)) {
              uint8_t exp = 0u;
              if (miss_claimed_ptr[i].compare_exchange_strong(exp, 3u, std::memory_order_acq_rel)) {
                common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe", "mxfp4_miss_w1w2");
                run_miss(i);
                miss_remaining.fetch_sub(1, std::memory_order_release);
                did_work = true;
                break;
              }
            } else if (can_split(i)) {
              const uint32_t v = miss_view(i);
              if (cold_ready_ptr[v - ready].load(std::memory_order_acquire) & 1u) {
                uint8_t exp = 0u;
                if (miss_claimed_ptr[i].compare_exchange_strong(exp, 1u, std::memory_order_acq_rel)) {
                  {
                    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe",
                                                        "mxfp4_miss_w1");
                    run_miss_w1(i);
                  }
                  if (cold_ready_ptr[v - ready].load(std::memory_order_acquire) & 2u) {
                    miss_claimed_ptr[i].store(3u, std::memory_order_release);
                    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe",
                                                        "mxfp4_miss_w2");
                    run_miss_w2(i);
                    miss_remaining.fetch_sub(1, std::memory_order_release);
                  } else {
                    miss_claimed_ptr[i].store(2u, std::memory_order_release);
                  }
                  did_work = true;
                  break;
                }
              }
            }
          }
          if (!did_work) {
            if (on_tick_cb) (*on_tick_cb)();
            if (io_done.load(std::memory_order_acquire) && miss_remaining.load(std::memory_order_acquire) == 0) {
              break;
            }
            _mm_pause();
          }
        }
      } else {
        if (!io_claimed.exchange(true, std::memory_order_acq_rel)) {
          common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "io_wait", "mxfp4_wait_nvme");
          const auto t_wait = Clock::now();
          try {
            wait_io_cb();
          } catch (...) {
            {
              std::lock_guard lock(error_mu);
              error = std::current_exception();
            }
            failed.store(true, std::memory_order_release);
          }
          fetch_ms = std::chrono::duration<double, std::milli>(Clock::now() - t_wait).count();
          io_done.store(true, std::memory_order_release);
        } else {
          common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "io_wait", "mxfp4_stall_nvme");
          while (!io_done.load(std::memory_order_acquire)) {
            if (on_tick_cb) (*on_tick_cb)();
            _mm_pause();
          }
        }
        if (!failed.load(std::memory_order_acquire) && n_misses > 0) {
          common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_moe", "mxfp4_miss_w1w2");
          for (uint32_t i; (i = next_miss.fetch_add(1, std::memory_order_relaxed)) < n_misses;) run_miss(i);
        }
      }
    }
    if (do_par_reduce) {
      spin_barrier(bar_arr, bar_gen, workers);
      if (failed.load(std::memory_order_acquire)) return;
      if (reduce_mode == ReduceMode::ParallelSingleRow) {
        reduce_row(tid);
      } else {
        for (uint32_t r; (r = next_reduce.fetch_add(1, std::memory_order_relaxed)) < n_rows;) reduce_row(r);
      }
    }
  };
  const auto worker = [](void* p, unsigned t, unsigned) { (*static_cast<decltype(run_async)*>(p))(t); };
  pool.run(worker, &run_async);
  if (error) std::rethrow_exception(error);
  if (reduce_mode != ReduceMode::InlineCountdown && !do_par_reduce) {
    for (uint32_t r = 0; r < n_rows; ++r) reduce_row(r);
  }
  return fetch_ms;
}

// Fixed deterministic block band size for fused AVX-512 BF16 W1+W2 union batching.
// 16 blocks = 512 intermediate rows per band (8 bands for inter=4096): keeps per-(row, slot, band)
// partials compact in L2/L3 while giving 8 parallel tasks per distinct expert and exact bitwise
// parity across M=1..32, raw vs transposed w2, and thread counts.
constexpr uint32_t kBf16Band = 16;

// Fixed deterministic reduction-tree partition count per row for non-BF16 fallback paths.
constexpr uint32_t kFusedParts = 32;

double mxfp4_rows_bf16_impl(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                            uint32_t ready, std::function_ref<void()> wait_io_cb,
                            std::function_ref<void(unsigned, unsigned)>* promote_cb,
                            std::function_ref<uint32_t(uint32_t*, uint32_t)>* wait_some_cb,
                            std::function_ref<void()>* on_tick_cb,
                            uint32_t latent, uint32_t inter,
                            float clamp, std::vector<float>& scratch, Pool& pool) {
  const uint32_t blocks = inter >> 5;
  const uint32_t nbands = (blocks + kBf16Band - 1u) / kBf16Band;
  const float inv_clamp = 1.0f / clamp;

  struct BandUser {
    uint32_t row;
    uint32_t slot;
    float weight;
  };
  struct BandJob {
    uint32_t view_idx;
    uint32_t b0;
    uint32_t b1;
    uint32_t band;
    uint32_t user_off;
    uint32_t user_cnt;
  };

  struct Bf16Workspace {
    std::vector<uint32_t> slot_base;
    std::vector<uint32_t> counts, offsets, cur;
    std::vector<BandUser> users;
    std::vector<const uint16_t*> row_x_bf16;
    std::vector<BandJob> hits, misses;
    std::vector<ColdBlockAct> cold_acts;
  };
  thread_local Bf16Workspace tls_ws;
  auto& slot_base = tls_ws.slot_base;
  auto& counts = tls_ws.counts;
  auto& offsets = tls_ws.offsets;
  auto& cur = tls_ws.cur;
  auto& users = tls_ws.users;
  auto& row_x_bf16 = tls_ws.row_x_bf16;
  auto& hits = tls_ws.hits;
  auto& misses = tls_ws.misses;
  auto& cold_acts = tls_ws.cold_acts;

  slot_base.resize(rows.size() + 1);
  slot_base[0] = 0;
  for (uint32_t r = 0; r < rows.size(); ++r) slot_base[r + 1] = slot_base[r] + rows[r].count;
  const uint32_t total_slots = slot_base.back();

  counts.assign(views.size(), 0);
  for (uint32_t r = 0; r < rows.size(); ++r)
    for (uint32_t s = 0; s < rows[r].count; ++s) ++counts[rows[r].index[s]];

  offsets.assign(views.size() + 1, 0);
  for (size_t v = 0; v < views.size(); ++v) offsets[v + 1] = offsets[v] + counts[v];

  users.resize(total_slots);
  cur = offsets;
  for (uint32_t r = 0; r < rows.size(); ++r) {
    for (uint32_t s = 0; s < rows[r].count; ++s) {
      const uint32_t v = rows[r].index[s];
      users[cur[v]++] = {r, slot_base[r] + s, rows[r].weight[s]};
    }
  }

  // Order the experts once, before expanding each into its consecutive bands.
  cur.clear();
  for (uint32_t v = 0; v < views.size(); ++v)
    if (counts[v]) cur.push_back(v);
  if (rows.size() > 1) {
    std::sort(cur.begin(), cur.end(), [&](uint32_t a, uint32_t b) {
      return counts[a] != counts[b] ? counts[a] > counts[b] : a < b;
    });
  }
  hits.clear();
  misses.clear();
  for (uint32_t v : cur) {
    auto& dst = v < ready ? hits : misses;
    for (uint32_t p = 0; p < nbands; ++p) {
      const uint32_t b0 = p * kBf16Band;
      dst.push_back({v, b0, std::min(blocks, b0 + kBf16Band), p, offsets[v], counts[v]});
    }
  }

  const size_t x_floats = (((rows.size() * size_t(latent) + 1u) >> 1) + 15u) & ~size_t(15);
  const size_t need_floats = x_floats + size_t(total_slots) * nbands * latent;
  if (scratch.size() < need_floats) scratch.resize(need_floats);

  auto* x_bf16_base = reinterpret_cast<uint16_t*>(scratch.data());
  float* y_parts = scratch.data() + x_floats;

  row_x_bf16.resize(rows.size());
  for (uint32_t r = 0; r < rows.size(); ++r) {
    uint16_t* dst_x = x_bf16_base + size_t(r) * latent;
    for (uint32_t j = 0; j < latent; ++j) dst_x[j] = common::f32_to_bf16(rows[r].x[j]);
    row_x_bf16[r] = dst_x;
  }

  auto run_band = [&](const BandJob& job) {
    const uint16_t* xs[4];
    float rw[4];
    float* ys[4];
    const Mxfp4ExpertView& ex = views[job.view_idx];
    auto run = [&]<uint32_t MR>() {
      if (ex.w2_transposed)
        fused_expert_band_bf16<MR>(ex, job.b0, job.b1, xs, rw, ys, latent, inter, clamp, inv_clamp);
      else
        fused_expert_band_bf16<MR, false>(ex, job.b0, job.b1, xs, rw, ys, latent, inter, clamp, inv_clamp);
    };
    // Keep the band in one core's L2 for all groups sharing this expert.
    for (uint32_t off = 0; off < job.user_cnt; off += 4) {
      const uint32_t mr = std::min(4u, job.user_cnt - off);
      for (uint32_t m = 0; m < mr; ++m) {
        const auto& u = users[job.user_off + off + m];
        xs[m] = row_x_bf16[u.row];
        rw[m] = u.weight;
        ys[m] = y_parts + (size_t(u.slot) * nbands + job.band) * latent;
      }
      switch (mr) {
        case 4: run.operator()<4>(); break;
        case 3: run.operator()<3>(); break;
        case 2: run.operator()<2>(); break;
        default: run.operator()<1>(); break;
      }
    }
  };

  auto reduce_row = [&](uint32_t r) {
    if (rows[r].count == 0) {
      std::memset(rows[r].y, 0, size_t(latent) * sizeof(float));
    } else {
      reduce_y_avx512(rows[r].y, y_parts + size_t(slot_base[r]) * nbands * latent,
                      rows[r].count * nbands, latent);
    }
  };

  const bool use_row_countdown = rows.size() > 1 && pool.threads() > 1 && rows.size() <= 32;
  std::atomic<uint32_t> row_left[32];
  if (use_row_countdown) {
    for (uint32_t r = 0; r < rows.size(); ++r) {
      row_left[r].store(rows[r].count * nbands, std::memory_order_relaxed);
    }
  }
  if (!misses.empty() && wait_some_cb != nullptr) {
    const size_t need_acts = misses.size() * size_t(kBf16Band);
    if (cold_acts.size() < need_acts) cold_acts.resize(need_acts);
  }

  auto finish_row_countdown = [&](const BandJob& job) {
    if (use_row_countdown) {
      for (uint32_t u = 0; u < job.user_cnt; ++u) {
        const uint32_t r = users[job.user_off + u].row;
        if (row_left[r].fetch_sub(1, std::memory_order_acq_rel) == 1) {
          reduce_row(r);
        }
      }
    }
  };
  auto run_band_and_reduce = [&](const BandJob& job) {
    run_band(job);
    finish_row_countdown(job);
  };
  auto run_miss_w1 = [&](size_t mi) {
    const auto& job = misses[mi];
    const uint16_t* xs[4];
    const Mxfp4ExpertView& ex = views[job.view_idx];
    const uint32_t mr = job.user_cnt;
    for (uint32_t m = 0; m < mr; ++m) xs[m] = row_x_bf16[users[job.user_off + m].row];
    ColdBlockAct* dst = cold_acts.data() + mi * size_t(kBf16Band);
    switch (mr) {
      case 4: w1_band_bf16_raw<4>(ex, job.b0, job.b1, xs, latent, inter, clamp, inv_clamp, dst); break;
      case 3: w1_band_bf16_raw<3>(ex, job.b0, job.b1, xs, latent, inter, clamp, inv_clamp, dst); break;
      case 2: w1_band_bf16_raw<2>(ex, job.b0, job.b1, xs, latent, inter, clamp, inv_clamp, dst); break;
      default: w1_band_bf16_raw<1>(ex, job.b0, job.b1, xs, latent, inter, clamp, inv_clamp, dst); break;
    }
  };
  auto run_miss_w2 = [&](size_t mi) {
    const auto& job = misses[mi];
    float rw[4];
    float* ys[4];
    const Mxfp4ExpertView& ex = views[job.view_idx];
    const uint32_t mr = job.user_cnt;
    for (uint32_t m = 0; m < mr; ++m) {
      const auto& u = users[job.user_off + m];
      rw[m] = u.weight;
      ys[m] = y_parts + (size_t(u.slot) * nbands + job.band) * latent;
    }
    const ColdBlockAct* src = cold_acts.data() + mi * size_t(kBf16Band);
    switch (mr) {
      case 4: w2_band_bf16_raw<4>(ex, job.b0, job.b1, src, rw, ys, latent, inter); break;
      case 3: w2_band_bf16_raw<3>(ex, job.b0, job.b1, src, rw, ys, latent, inter); break;
      case 2: w2_band_bf16_raw<2>(ex, job.b0, job.b1, src, rw, ys, latent, inter); break;
      default: w2_band_bf16_raw<1>(ex, job.b0, job.b1, src, rw, ys, latent, inter); break;
    }
    finish_row_countdown(job);
  };

  const bool par_single = !use_row_countdown && rows.size() == 1 && pool.threads() > 1 && rows[0].count > 0;
  const uint32_t n_workers = pool.threads();
  auto reduce_dispatch = [&](uint32_t arg) {
    if (par_single) {
      const uint32_t vecs = latent >> 4;
      const uint32_t vchunk = (vecs + n_workers - 1u) / n_workers;
      const uint32_t j0 = std::min(latent, arg * vchunk * 16u);
      const uint32_t j1 = (arg + 1u == n_workers) ? latent : std::min(latent, j0 + vchunk * 16u);
      if (j1 > j0) reduce_y_avx512_range(rows[0].y, y_parts, rows[0].count * nbands, latent, j0, j1);
    } else {
      reduce_row(arg);
    }
  };

  const double fetch_ms = run_async_pipelined(
      hits.size(), misses.size(), ready, uint32_t(views.size()), uint32_t(rows.size()),
      use_row_countdown ? ReduceMode::InlineCountdown
                        : (par_single ? ReduceMode::ParallelSingleRow : ReduceMode::ParallelBarrier),
      promote_cb, wait_some_cb, wait_io_cb, pool,
      [&](size_t i) { run_band_and_reduce(hits[i]); },
      [&](size_t i) { run_band_and_reduce(misses[i]); },
      run_miss_w1, run_miss_w2,
      [&](size_t i) {
        const auto& j = misses[i];
        return j.user_cnt <= 4u && !views[j.view_idx].w2_transposed;
      },
      [&](size_t i) { return misses[i].view_idx; },
      [&](size_t i, const std::atomic<uint8_t>* cold_ready, bool all_io) {
        return all_io || cold_ready[misses[i].view_idx - ready].load(std::memory_order_acquire) == 3u;
      },
      reduce_dispatch, on_tick_cb);
  if (use_row_countdown) {
    for (uint32_t r = 0; r < rows.size(); ++r)
      if (rows[r].count == 0) reduce_row(r);
  }
  return fetch_ms;
}

double mxfp4_rows_impl(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                       uint32_t ready, std::function_ref<void()> wait_io_cb,
                       std::function_ref<void(unsigned, unsigned)>* promote_cb,
                       std::function_ref<uint32_t(uint32_t*, uint32_t)>* wait_some_cb,
                       std::function_ref<void()>* on_tick_cb,
                       uint32_t latent, uint32_t inter,
                       float clamp, std::vector<float>& scratch, Pool& pool, Isa isa) {
  if (mxfp4_bf16(isa)) {
    return mxfp4_rows_bf16_impl(rows, views, ready, wait_io_cb, promote_cb, wait_some_cb, on_tick_cb,
                                latent, inter, clamp, scratch, pool);
  }

  const uint32_t blocks = inter >> 5;
  const float inv_clamp = 1.0f / clamp;

  struct RowWork {
    Mxfp4ExpertView experts[10];
    FusedCtx ctx;
  };
  struct Job {
    uint32_t row, part, expert, bstart;
    uint32_t cold_cnt;
    uint32_t cold_views[4];
  };

  struct RowsWorkspace {
    std::vector<RowWork> work;
    std::vector<Job> hits, misses;
  };
  thread_local RowsWorkspace tls_ws;
  auto& work = tls_ws.work;
  auto& hits = tls_ws.hits;
  auto& misses = tls_ws.misses;

  work.resize(rows.size());
  const size_t stride = size_t(kFusedParts + 1) * latent;
  const size_t need_floats = rows.size() * stride;
  if (scratch.size() < need_floats) scratch.resize(need_floats);

  hits.clear();
  misses.clear();

  for (uint32_t r = 0; r < rows.size(); ++r) {
    const auto& row = rows[r];
    auto& w = work[r];
    float* x = scratch.data() + r * stride;
    pack_x_even_odd(row.x, latent, x, x + latent / 2);
    w.ctx = {w.experts, row.count, x, x + latent / 2, latent, inter, clamp, inv_clamp, x + latent, isa};
    for (uint32_t i = 0; i < row.count; ++i) {
      w.experts[i] = views[row.index[i]];
      w.experts[i].route_weight = row.weight[i];
    }
    const uint32_t chunk = (row.count * blocks + kFusedParts - 1) / kFusedParts;
    for (uint32_t t = 0; t < kFusedParts; ++t) {
      const uint32_t u0 = t * chunk;
      const uint32_t first = u0 / blocks;
      if (first >= row.count) {
        std::fill_n(w.ctx.y_tls + size_t(t) * latent, latent, 0.0f);
        continue;
      }
      Job jb{r, t, row.index[first], u0 % blocks, 0, {}};
      bool hit = true;
      for (uint32_t i = first; i < row.count && i * blocks < (t + 1) * chunk; ++i) {
        const uint32_t v = row.index[i];
        if (v >= ready) {
          hit = false;
          if (jb.cold_cnt < 4) {
            bool dup = false;
            for (uint32_t q = 0; q < jb.cold_cnt; ++q)
              if (jb.cold_views[q] == v) dup = true;
            if (!dup) jb.cold_views[jb.cold_cnt++] = v;
          } else {
            jb.cold_cnt = 5;
          }
        }
      }
      (hit ? hits : misses).push_back(jb);
    }
  }
  auto order = [](const Job& a, const Job& b) {
    if (a.expert != b.expert) return a.expert < b.expert;
    return a.bstart < b.bstart;
  };
  if (rows.size() > 1) {
    std::sort(hits.begin(), hits.end(), order);
    std::sort(misses.begin(), misses.end(), order);
  }

  return run_async_pipelined(
      hits.size(), misses.size(), ready, uint32_t(views.size()), uint32_t(rows.size()), ReduceMode::Serial,
      promote_cb, wait_some_cb, wait_io_cb, pool,
      [&](size_t i) { fused_w1_sparse_w2(&work[hits[i].row].ctx, hits[i].part, kFusedParts); },
      [&](size_t i) { fused_w1_sparse_w2(&work[misses[i].row].ctx, misses[i].part, kFusedParts); },
      [](size_t) {}, [](size_t) {}, [](size_t) { return false; },
      [&](size_t i) { return misses[i].cold_views[0]; },
      [&](size_t i, const std::atomic<uint8_t>* cold_ready, bool io_done) {
        const auto& j = misses[i];
        if (j.cold_cnt > 4) return io_done;
        for (uint32_t q = 0; q < j.cold_cnt; ++q)
          if (cold_ready[j.cold_views[q] - ready].load(std::memory_order_acquire) != 3u) return false;
        return true;
      },
      [&](uint32_t r) {
        const float* parts = work[r].ctx.y_tls;
        if (isa == Isa::Avx512) {
          reduce_y_avx512(rows[r].y, parts, kFusedParts, latent);
        } else {
          std::copy_n(parts, latent, rows[r].y);
          for (uint32_t t = 1; t < kFusedParts; ++t)
            for (uint32_t j = 0; j < latent; ++j) rows[r].y[j] += parts[size_t(t) * latent + j];
        }
      },
      on_tick_cb);
}

}  // namespace

void transpose_w2_mxfp4_slice(const uint8_t* w2_q, const uint8_t* w2_s, uint8_t* w2_q_t, uint8_t* w2_s_t,
                              uint32_t latent, uint32_t inter, uint32_t b_begin, uint32_t b_end) {
  const uint32_t src_q_stride = inter >> 1;
  const uint32_t dst_q_stride = latent >> 1;
  const uint32_t nblocks = inter >> 5;
  const uint32_t jblocks = latent >> 5;
  b_end = std::min(b_end, nblocks);
  if (b_begin >= b_end) return;

  // Transpose scales [latent][b_begin..b_end) -> [b_begin..b_end)[latent] in 16x16 SIMD tiles
  for (uint32_t j0 = 0; j0 < latent; j0 += 16) {
    for (uint32_t b0 = b_begin; b0 < b_end; b0 += 16) {
      const uint32_t nb = std::min<uint32_t>(16u, b_end - b0);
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
    for (uint32_t b = b_begin; b < b_end; ++b) {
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

void pair_w1_mxfp4_slice(uint8_t* q, uint32_t latent, uint32_t inter, uint32_t r0, uint32_t r1) {
  const uint32_t stride = latent / 2;
  const uint32_t gbytes = 4 * stride;
  uint8_t stack_buf[4096];
  std::vector<uint8_t> heap_buf;
  uint8_t* tmp = stack_buf;
  if (gbytes > sizeof(stack_buf)) {
    heap_buf.resize(gbytes);
    tmp = heap_buf.data();
  }
  const uint32_t end = std::min(r1, inter);
  const __m128i low = _mm_set1_epi8(15);
  q += size_t(r0) * stride;
  for (uint32_t r = r0; r < end; r += 4, q += gbytes) {
    for (uint32_t b = 0; b < stride; b += 16) {
      for (uint32_t i = 0; i < 4; i += 2) {
        const auto* src = q + i * stride + b;
        const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
        const auto c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + stride));
        const auto even = _mm_or_si128(_mm_and_si128(a, low), _mm_andnot_si128(low, _mm_slli_epi16(c, 4)));
        const auto odd = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(a, 4), low), _mm_andnot_si128(low, c));
        auto* dst = reinterpret_cast<__m128i*>(tmp + b * 4 + i * 16);
        _mm_storeu_si128(dst, _mm_unpacklo_epi8(even, odd));
        _mm_storeu_si128(dst + 1, _mm_unpackhi_epi8(even, odd));
      }
    }
    std::memcpy(q, tmp, gbytes);
  }
}

void pair_w1_mxfp4(uint8_t* q, uint8_t* /*tmp*/, uint32_t latent, uint32_t inter) {
  pair_w1_mxfp4_slice(q, latent, inter, 0, inter);
}

void transpose_w2_mxfp4(const uint8_t* w2_q, const uint8_t* w2_s, uint8_t* w2_q_t, uint8_t* w2_s_t,
                        uint32_t latent, uint32_t inter) {
  transpose_w2_mxfp4_slice(w2_q, w2_s, w2_q_t, w2_s_t, latent, inter, 0, inter >> 5);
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
      const size_t tidx = (kblocks == 24) ? ((size_t(b >> 2) * ntiles + nt) * 4 + (b & 3u)) : (size_t(nt) * kblocks + b);
      uint8_t* sd = s_dst + tidx * 16;
      for (uint32_t lane = 0; lane < 16; ++lane)
        sd[lane] = s_src[size_t(n0 + lane) * kblocks + b];

      __m128i in[16], out[16];
#pragma GCC unroll 16
      for (uint32_t lane = 0; lane < 16; ++lane)
        in[lane] = _mm_loadu_si128(reinterpret_cast<const __m128i*>(q_src + size_t(n0 + lane) * q_stride + (size_t(b) << 4)));
      transpose_16x16_u8(in, out);
      uint8_t* qd = q_dst + tidx * 256;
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

double mxfp4_rows_async_pipelined(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                                  uint32_t ready, bool has_promote,
                                  std::function_ref<void(unsigned, unsigned)> promote_slice, bool has_wait_some,
                                  std::function_ref<uint32_t(uint32_t*, uint32_t)> wait_some_io,
                                  std::function_ref<void()> wait_all_io, uint32_t latent, uint32_t inter,
                                  float clamp, std::vector<float>& scratch, Pool& pool, Isa isa,
                                  bool has_tick, std::function_ref<void()> on_tick) {
  return mxfp4_rows_impl(rows, views, ready, wait_all_io, has_promote ? &promote_slice : nullptr,
                         has_wait_some ? &wait_some_io : nullptr, has_tick ? &on_tick : nullptr,
                         latent, inter, clamp, scratch, pool, isa);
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
