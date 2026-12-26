#include "cpu/expert_q4.h"

#include <immintrin.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <simd>
#include <stdexcept>
#include <vector>

#include "common/bf16.h"
#include "common/chrome_trace.h"

namespace cpu {
namespace {

constexpr uint32_t kTile = 136;   // u32 a (n-tile, k-group): 128 of nibbles, 8 of f16 scales
constexpr uint32_t kMaxUpKs = 4;  // max in-work-group gate||up K slices (UP_KS)
constexpr uint32_t kMaxDnKs = 2;  // max in-work-group down K slices (DN_KS)

inline float rf(float f) { return common::bf16_to_f32(common::f32_to_bf16(f)); }

// q4_moe.cl's exp_torch, step for step (tests/kernels/eager_attn_ref.h's twin).
float exp_torch(float d) {
  const int q = int(std::nearbyint(d * 1.442695040888963407359924681001892137426645954152985934135449406931f));
  const float qf = float(q);
  float s = std::fma(qf, -0.693145751953125f, d);
  s = std::fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = std::fma(u, s, 0.00139304355252534151077271f);
  u = std::fma(u, s, 0.00833336077630519866943359f);
  u = std::fma(u, s, 0.0416664853692054748535156f);
  u = std::fma(u, s, 0.166666671633720397949219f);
  u = std::fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + std::fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  const auto pow2i = [](int e) {
    const uint32_t b = uint32_t(e + 127) << 23;
    float f;
    std::memcpy(&f, &b, 4);
    return f;
  };
  u = u * pow2i(q >> 1);
  return u * pow2i(q - (q >> 1));
}
inline uint16_t silu_up(float gate, float up) {
  const float g = rf(gate), u = rf(up);
  return common::f32_to_bf16(rf(g / (1.0f + exp_torch(-g))) * u);
}

using f8 = std::simd::vec<float, 8>;   // one ymm
using i8 = std::simd::vec<int32_t, 8>;
using u8 = std::simd::vec<uint32_t, 8>;

// std::simd has no fma, and -ffp-contract=off keeps a * b + c two roundings: the intrinsic, on the same ymm.
inline f8 fmadd(f8 a, f8 b, f8 c) { return _mm256_fmadd_ps(a, b, c); }

inline void bf16_to_f32_avx2(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 8 <= n; i += 8) {
    const __m128i h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + i));
    const __m256i u = _mm256_slli_epi32(_mm256_cvtepu16_epi32(h), 16);
    _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(u));
  }
  for (; i < n; ++i) dst[i] = common::bf16_to_f32(src[i]);
}

// One n-tile's 16 columns over k-groups [0, ng) from `tile` (its group g0), R rows of fp32 x (row stride ld, at
// k = 64 g0): res[r][lane]. Lanes 0..7 then 8..15, a ymm each. The first product of a word is a multiply where the
// card adds it to 0: equal except for the sign of a zero, which the group sum (from +0) absorbs.
template <int R>
inline void tile_dot(const uint32_t* tile, uint32_t ng, const float* x, size_t ld, float* res) {
  for (int h = 0; h < 2; ++h) {
    f8 acc[R];
    for (int r = 0; r < R; ++r) acc[r] = f8(0.0f);
    const uint32_t* t = tile;
    for (uint32_t g = 0; g < ng; ++g, t += kTile) {
      if (g + 2 < ng) _mm_prefetch(reinterpret_cast<const char*>(t + 2 * kTile), _MM_HINT_T0);
      f8 gacc[R];
      for (int r = 0; r < R; ++r) gacc[r] = f8(0.0f);
      for (int j = 0; j < 8; ++j) {
        u8 w = std::simd::unchecked_load<u8>(t + j * 16 + h * 8, 8);
        f8 a[R];
        {
          const f8 c0 = f8(i8(w & 0xFu) - 8);
          for (int r = 0; r < R; ++r) a[r] = c0 * f8(x[size_t(r) * ld + size_t(g) * 64 + j * 8]);
        }
        for (int i = 1; i < 8; ++i) {
          w >>= 4;
          const f8 ci = f8(i8(w & 0xFu) - 8);
          for (int r = 0; r < R; ++r) a[r] = fmadd(ci, f8(x[size_t(r) * ld + size_t(g) * 64 + j * 8 + i]), a[r]);
        }
        for (int r = 0; r < R; ++r) gacc[r] = gacc[r] + a[r];
      }
      // the 8 f16 scales sit in the uint32 tile: vcvtph2ps reads them where a float16_t load would alias them
      const f8 sc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t + 128 + h * 4)));
      for (int r = 0; r < R; ++r) acc[r] = acc[r] + gacc[r] * sc;
    }
    for (int r = 0; r < R; ++r) std::simd::unchecked_store(acc[r], res + r * 16 + h * 8, 8);
  }
}

#define B70_AVX512 __attribute__((target("avx512f,avx512bw")))

B70_AVX512 inline void bf16_to_f32_avx512(const uint16_t* src, float* dst, size_t n) {
  size_t i = 0;
  for (; i + 16 <= n; i += 16) {
    const __m256i h = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(src + i));
    const __m512i u = _mm512_slli_epi32(_mm512_cvtepu16_epi32(h), 16);
    _mm512_storeu_ps(dst + i, _mm512_castsi512_ps(u));
  }
  for (; i < n; ++i) dst[i] = common::bf16_to_f32(src[i]);
}

B70_AVX512 inline __m512 rf512(__m512 f) {
  const __m512i u = _mm512_castps_si512(f);
  const __m512i bias =
      _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)), _mm512_set1_epi32(0x7FFF));
  return _mm512_castsi512_ps(_mm512_and_si512(_mm512_add_epi32(u, bias), _mm512_set1_epi32(int(0xFFFF0000u))));
}

B70_AVX512 inline __m256i f32_to_bf16_512(__m512 f) {
  const __m512i u = _mm512_castps_si512(f);
  const __m512i bias =
      _mm512_add_epi32(_mm512_and_si512(_mm512_srli_epi32(u, 16), _mm512_set1_epi32(1)), _mm512_set1_epi32(0x7FFF));
  return _mm512_cvtepi32_epi16(_mm512_srli_epi32(_mm512_add_epi32(u, bias), 16));
}

// 16-lane AVX-512 twin of exp_torch, bitwise for every finite input.
B70_AVX512 inline __m512 exp_torch512(__m512 d) {
  const __m512 log2e = _mm512_set1_ps(1.442695040888963407359924681001892137426645954152985934135449406931f);
  const __m512 qf = _mm512_roundscale_ps(_mm512_mul_ps(d, log2e), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512i q = _mm512_cvtps_epi32(qf);
  __m512 s = _mm512_fmadd_ps(qf, _mm512_set1_ps(-0.693145751953125f), d);
  s = _mm512_fmadd_ps(qf, _mm512_set1_ps(-1.428606765330187045e-06f), s);
  __m512 u = _mm512_set1_ps(0.000198527617612853646278381f);
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.00139304355252534151077271f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.00833336077630519866943359f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.0416664853692054748535156f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.166666671633720397949219f));
  u = _mm512_fmadd_ps(u, s, _mm512_set1_ps(0.5f));
  const __m512 ss = _mm512_mul_ps(s, s);
  u = _mm512_add_ps(_mm512_set1_ps(1.0f), _mm512_fmadd_ps(ss, u, s));
  const __m512i qh = _mm512_srai_epi32(q, 1);
  const __m512i qr = _mm512_sub_epi32(q, qh);
  const __m512i c127 = _mm512_set1_epi32(127);
  const __m512 p1 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(qh, c127), 23));
  const __m512 p2 = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_add_epi32(qr, c127), 23));
  u = _mm512_mul_ps(_mm512_mul_ps(u, p1), p2);
  const __mmask16 lo = _mm512_cmp_ps_mask(d, _mm512_set1_ps(-104.0f), _CMP_LT_OQ);
  const __mmask16 hi = _mm512_cmp_ps_mask(_mm512_set1_ps(100.0f), d, _CMP_LT_OQ);
  u = _mm512_mask_blend_ps(lo, u, _mm512_setzero_ps());
  u = _mm512_mask_blend_ps(hi, u, _mm512_set1_ps(INFINITY));
  return u;
}

B70_AVX512 inline __m256i silu_up512(__m512 gate, __m512 up) {
  const __m512 g = rf512(gate);
  const __m512 u = rf512(up);
  const __m512 ng = _mm512_castsi512_ps(_mm512_xor_epi32(_mm512_castps_si512(g), _mm512_set1_epi32(int(0x80000000u))));
  const __m512 sig = _mm512_div_ps(g, _mm512_add_ps(_mm512_set1_ps(1.0f), exp_torch512(ng)));
  return f32_to_bf16_512(_mm512_mul_ps(rf512(sig), u));
}

// Intrinsics, not std::simd: a vec takes its registers from -march, so 16 floats under this target attribute are two ymm.
// The same, the 16 lanes in one zmm: each lane's operations in the same order, so the same bits. A code becomes its
// float (c - 8) by a 16-entry table lookup (vpermps reads an index's low 4 bits: a shift, no mask, sub or convert).
// Interchanging the nibble loop outside the row loop keeps one unpacked weight vector live instead of eight, avoiding
// register spills at R = 5..8 while running all R FMA chains in parallel.
// VNNI / AVX512-BF16 dot products are not used: they take int8 or bf16-pair inputs and sum in another order.
template <int R>
B70_AVX512 inline void tile_dot512_zmm(const uint32_t* tile, uint32_t ng, const float* x, size_t ld, __m512 acc[R]) {
  const __m512 lut = _mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
  for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
  const uint32_t* t = tile;
  for (uint32_t g = 0; g < ng; ++g, t += kTile) {
    if (g + 2 < ng) {
      const char* pf = reinterpret_cast<const char*>(t + 2 * kTile);
      _mm_prefetch(pf + 0, _MM_HINT_T0);
      _mm_prefetch(pf + 256, _MM_HINT_T0);
      _mm_prefetch(pf + 512, _MM_HINT_T0);
    }
    __m512 gacc[R];
    for (int r = 0; r < R; ++r) gacc[r] = _mm512_setzero_ps();
    const float* xg = x + size_t(g) * 64;
    if constexpr (R <= 2) {
      // Unroll j by 2 so two independent FMA chains hide Zen 4's 4-cycle FMA latency while
      // summing gacc = (gacc + a0) + a1 in exact ascending j order (bitwise identical).
      for (int j = 0; j < 8; j += 2) {
        if (g + 1 < ng) {
          _mm_prefetch(reinterpret_cast<const char*>(t + kTile + j * 16), _MM_HINT_T0);
          _mm_prefetch(reinterpret_cast<const char*>(t + kTile + (j + 1) * 16), _MM_HINT_T0);
        }
        const __m512i w0 = _mm512_loadu_si512(t + j * 16);
        const __m512i w1 = _mm512_loadu_si512(t + (j + 1) * 16);
        __m512 a0[R], a1[R];
        {
          const __m512 c0 = _mm512_permutexvar_ps(w0, lut);
          const __m512 c1 = _mm512_permutexvar_ps(w1, lut);
          for (int r = 0; r < R; ++r) {
            a0[r] = _mm512_mul_ps(c0, _mm512_set1_ps(xg[size_t(r) * ld + j * 8]));
            a1[r] = _mm512_mul_ps(c1, _mm512_set1_ps(xg[size_t(r) * ld + (j + 1) * 8]));
          }
        }
        for (int i = 1; i < 8; ++i) {
          const __m512 c0 = _mm512_permutexvar_ps(_mm512_srli_epi32(w0, 4 * i), lut);
          const __m512 c1 = _mm512_permutexvar_ps(_mm512_srli_epi32(w1, 4 * i), lut);
          for (int r = 0; r < R; ++r) {
            a0[r] = _mm512_fmadd_ps(c0, _mm512_set1_ps(xg[size_t(r) * ld + j * 8 + i]), a0[r]);
            a1[r] = _mm512_fmadd_ps(c1, _mm512_set1_ps(xg[size_t(r) * ld + (j + 1) * 8 + i]), a1[r]);
          }
        }
        for (int r = 0; r < R; ++r) gacc[r] = _mm512_add_ps(_mm512_add_ps(gacc[r], a0[r]), a1[r]);
      }
    } else {
      for (int j = 0; j < 8; ++j) {
        if (g + 1 < ng) _mm_prefetch(reinterpret_cast<const char*>(t + kTile + j * 16), _MM_HINT_T0);
        const __m512i w = _mm512_loadu_si512(t + j * 16);
        __m512 a[R];
        {
          const __m512 c0 = _mm512_permutexvar_ps(w, lut);
          for (int r = 0; r < R; ++r) a[r] = _mm512_mul_ps(c0, _mm512_set1_ps(xg[size_t(r) * ld + j * 8]));
        }
        for (int i = 1; i < 8; ++i) {
          const __m512 ci = _mm512_permutexvar_ps(_mm512_srli_epi32(w, 4 * i), lut);
          for (int r = 0; r < R; ++r) a[r] = _mm512_fmadd_ps(ci, _mm512_set1_ps(xg[size_t(r) * ld + j * 8 + i]), a[r]);
        }
        for (int r = 0; r < R; ++r) gacc[r] = _mm512_add_ps(gacc[r], a[r]);
      }
    }
    const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 128)));
    for (int r = 0; r < R; ++r) acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(gacc[r], sc));
  }
}

// gate||up unit p (intermediate columns [16 p, 16 p + 16)): work-group blk = p / 2 of q4_moe_gate_up, its gate tile
// 4 blk + 2 (p % 2) and the up tile after it; the up_ks K slices merged by the kernels' pairwise tree.
template <int R>
void gate_up_unit_avx2(const uint32_t* gu, uint32_t p, const float* x, uint16_t* h, const Q4Shape& sh) {
  const uint32_t ng = sh.hidden / 64, ks = sh.up_ks, gt = (p / 2) * 4 + 2 * (p % 2);
  float s[2][kMaxUpKs][R * 16]{};
  for (uint32_t u = 0; u < 2; ++u)
    for (uint32_t q = 0; q < ks; ++q) {
      const uint32_t g0 = q * (ng / ks);
      tile_dot<R>(gu + (size_t(gt + u) * ng + g0) * kTile, ng / ks, x + size_t(g0) * 64, sh.hidden, s[u][q]);
    }
  for (int r = 0; r < R; ++r)
    for (uint32_t l = 0; l < 16; ++l) {
      float v[2];
      for (uint32_t u = 0; u < 2; ++u) {
        float a[kMaxUpKs]{};
        for (uint32_t q = 0; q < ks; ++q) a[q] = s[u][q][r * 16 + l];
        for (uint32_t st = ks / 2; st > 0; st >>= 1)
          for (uint32_t q = 0; q < st; ++q) a[q] += a[q + st];
        v[u] = a[0];
      }
      h[size_t(r) * sh.inter + p * 16 + l] = silu_up(v[0], v[1]);
    }
}

template <int R>
B70_AVX512 void gate_up_unit_avx512(const uint32_t* gu, uint32_t p, const float* x, uint16_t* h, const Q4Shape& sh) {
  const uint32_t ng = sh.hidden / 64, ks = sh.up_ks, gt = (p / 2) * 4 + 2 * (p % 2);
  const uint32_t sg = ng / ks;
  __m512 v[2][R];
  for (uint32_t u = 0; u < 2; ++u) {
    const uint32_t* base = gu + size_t(gt + u) * ng * kTile;
    if (ks == 1) {
      tile_dot512_zmm<R>(base, sg, x, sh.hidden, v[u]);
    } else if (ks == 2) {
      __m512 s0[R], s1[R];
      tile_dot512_zmm<R>(base, sg, x, sh.hidden, s0);
      tile_dot512_zmm<R>(base + size_t(sg) * kTile, sg, x + size_t(sg) * 64, sh.hidden, s1);
      for (int r = 0; r < R; ++r) v[u][r] = _mm512_add_ps(s0[r], s1[r]);
    } else {
      __m512 s0[R], s1[R], s2[R], s3[R];
      tile_dot512_zmm<R>(base, sg, x, sh.hidden, s0);
      tile_dot512_zmm<R>(base + size_t(sg) * kTile, sg, x + size_t(sg) * 64, sh.hidden, s1);
      tile_dot512_zmm<R>(base + size_t(2 * sg) * kTile, sg, x + size_t(2 * sg) * 64, sh.hidden, s2);
      tile_dot512_zmm<R>(base + size_t(3 * sg) * kTile, sg, x + size_t(3 * sg) * 64, sh.hidden, s3);
      for (int r = 0; r < R; ++r)
        v[u][r] = _mm512_add_ps(_mm512_add_ps(s0[r], s2[r]), _mm512_add_ps(s1[r], s3[r]));
    }
  }
  for (int r = 0; r < R; ++r)
    _mm256_storeu_si256(reinterpret_cast<__m256i*>(h + size_t(r) * sh.inter + p * 16), silu_up512(v[0][r], v[1][r]));
}

// down n-tile nt: the dn_ks K slices merged by the kernels' pairwise tree.
template <int R>
void down_unit_avx2(const uint32_t* dn, uint32_t nt, const float* h, float* const* out, const Q4Shape& sh) {
  const uint32_t ng = sh.inter / 64, ks = sh.dn_ks;
  float s[kMaxDnKs][R * 16]{};
  for (uint32_t q = 0; q < ks; ++q) {
    const uint32_t g0 = q * (ng / ks);
    tile_dot<R>(dn + (size_t(nt) * ng + g0) * kTile, ng / ks, h + size_t(g0) * 64, sh.inter, s[q]);
  }
  for (int r = 0; r < R; ++r)
    for (uint32_t l = 0; l < 16; ++l) {
      float a[kMaxDnKs]{};
      for (uint32_t q = 0; q < ks; ++q) a[q] = s[q][r * 16 + l];
      for (uint32_t st = ks / 2; st > 0; st >>= 1)
        for (uint32_t q = 0; q < st; ++q) a[q] += a[q + st];
      out[r][nt * 16 + l] = a[0];
    }
}

template <int R>
B70_AVX512 void down_unit_avx512(const uint32_t* dn, uint32_t nt, const float* h, float* const* out, const Q4Shape& sh) {
  const uint32_t ng = sh.inter / 64, ks = sh.dn_ks;
  const uint32_t* base = dn + size_t(nt) * ng * kTile;
  if (ks == 1) {
    __m512 a[R];
    tile_dot512_zmm<R>(base, ng, h, sh.inter, a);
    for (int r = 0; r < R; ++r) _mm512_storeu_ps(out[r] + nt * 16, a[r]);
    return;
  }
  const uint32_t sg = ng / 2;
  __m512 s0[R], s1[R];
  tile_dot512_zmm<R>(base, sg, h, sh.inter, s0);
  tile_dot512_zmm<R>(base + size_t(sg) * kTile, sg, h + size_t(sg) * 64, sh.inter, s1);
  for (int r = 0; r < R; ++r) _mm512_storeu_ps(out[r] + nt * 16, _mm512_add_ps(s0[r], s1[r]));
}

// Both phases run inside one Pool::run call with an atomic barrier between gate||up and down, cutting thread-pool
// dispatches in half per layer. Chunking gate||up by kGuChunk = 2 halves atomic counter contention across cores
// while preserving fine dynamic load balance.
constexpr uint32_t kGuChunk = 2;   // gate||up n-tiles a unit
constexpr uint32_t kChunk = 4;     // down n-tiles a unit
struct Batch {
  const Q4Job* jobs;
  uint32_t count = 0;
  Q4Shape sh;
  uint16_t* h;   // bf16 [count][kMaxRows][sh.inter]: phase 1 writes it, phase 2 reads it
  alignas(64) std::atomic<uint32_t> next_gu{0};
  alignas(64) std::atomic<uint32_t> gu_done{0};
  alignas(64) std::atomic<uint32_t> next_dn{0};
};

template <bool W, int R>
void gu_unit(const Batch& b, const Q4Job& j, uint16_t* h, uint32_t u, const float* mine) {
  const uint32_t gu_tiles = b.sh.inter / 16;
  const uint32_t end = std::min(u * kGuChunk + kGuChunk, gu_tiles);
  for (uint32_t t = u * kGuChunk; t < end; ++t) {
    if constexpr (W) gate_up_unit_avx512<R>(j.gu, t, mine, h, b.sh);
    else gate_up_unit_avx2<R>(j.gu, t, mine, h, b.sh);
  }
}
template <bool W, int R>
void dn_unit(const Batch& b, const Q4Job& j, uint32_t u, const float* mine) {
  const uint32_t dn_tiles = b.sh.hidden / 16;
  const uint32_t end = std::min(u * kChunk + kChunk, dn_tiles);
  for (uint32_t t = u * kChunk; t < end; ++t) {
    if constexpr (W) down_unit_avx512<R>(j.dn, t, mine, j.out, b.sh);
    else down_unit_avx2<R>(j.dn, t, mine, j.out, b.sh);
  }
}

template <bool W>
void run_both(void* p, unsigned tid, unsigned nt) {
  Batch& b = *static_cast<Batch*>(p);
  const uint32_t wtid = common::chrome_trace::kTidWorkerBase + tid;
  thread_local std::vector<float> mine;
  const uint32_t gu_tiles = b.sh.inter / 16;
  const uint32_t per_gu = (gu_tiles + kGuChunk - 1) / kGuChunk;
  const uint32_t total_gu = b.count * per_gu;
  const uint16_t* have_x[kMaxRows]{};
  uint32_t have_n = 0;
  {
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_q4", "q4_gate_up");
    for (uint32_t g; (g = b.next_gu.fetch_add(1, std::memory_order_relaxed)) < total_gu;) {
      const uint32_t e = g / per_gu, u = g % per_gu;
      const Q4Job& j = b.jobs[e];
      uint16_t* h = b.h + size_t(e) * kMaxRows * b.sh.inter;
      if (mine.size() < size_t(j.n) * b.sh.hidden) mine.resize(size_t(j.n) * b.sh.hidden);
      for (uint32_t r = 0; r < j.n; ++r) {
        if (r >= have_n || have_x[r] != j.x[r]) {
          have_x[r] = j.x[r];
          if constexpr (W) bf16_to_f32_avx512(j.x[r], mine.data() + size_t(r) * b.sh.hidden, b.sh.hidden);
          else bf16_to_f32_avx2(j.x[r], mine.data() + size_t(r) * b.sh.hidden, b.sh.hidden);
        }
      }
      have_n = j.n;
      switch (j.n) {
        case 1: gu_unit<W, 1>(b, j, h, u, mine.data()); break;
        case 2: gu_unit<W, 2>(b, j, h, u, mine.data()); break;
        case 3: gu_unit<W, 3>(b, j, h, u, mine.data()); break;
        case 4: gu_unit<W, 4>(b, j, h, u, mine.data()); break;
        case 5: gu_unit<W, 5>(b, j, h, u, mine.data()); break;
        case 6: gu_unit<W, 6>(b, j, h, u, mine.data()); break;
        case 7: gu_unit<W, 7>(b, j, h, u, mine.data()); break;
        default: gu_unit<W, 8>(b, j, h, u, mine.data()); break;
      }
    }
  }
  if (nt > 1) {
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "sync", "q4_barrier");
    b.gu_done.fetch_add(1, std::memory_order_acq_rel);
    while (b.gu_done.load(std::memory_order_acquire) < nt) _mm_pause();
  }
  const uint32_t dn_tiles = b.sh.hidden / 16;
  const uint32_t per_dn = (dn_tiles + kChunk - 1) / kChunk;
  const uint32_t total_dn = b.count * per_dn;
  uint32_t have = ~0u;
  {
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, wtid, "cpu_q4", "q4_down");
    for (uint32_t g; (g = b.next_dn.fetch_add(1, std::memory_order_relaxed)) < total_dn;) {
      const uint32_t e = g / per_dn, u = g % per_dn;
      const Q4Job& j = b.jobs[e];
      if (e != have) {
        have = e;
        const uint16_t* h = b.h + size_t(e) * kMaxRows * b.sh.inter;
        const size_t n_el = size_t(j.n) * b.sh.inter;
        if (mine.size() < n_el) mine.resize(n_el);
        if constexpr (W) bf16_to_f32_avx512(h, mine.data(), n_el);
        else bf16_to_f32_avx2(h, mine.data(), n_el);
      }
      switch (j.n) {
        case 1: dn_unit<W, 1>(b, j, u, mine.data()); break;
        case 2: dn_unit<W, 2>(b, j, u, mine.data()); break;
        case 3: dn_unit<W, 3>(b, j, u, mine.data()); break;
        case 4: dn_unit<W, 4>(b, j, u, mine.data()); break;
        case 5: dn_unit<W, 5>(b, j, u, mine.data()); break;
        case 6: dn_unit<W, 6>(b, j, u, mine.data()); break;
        case 7: dn_unit<W, 7>(b, j, u, mine.data()); break;
        default: dn_unit<W, 8>(b, j, u, mine.data()); break;
      }
    }
  }
}

}  // namespace

void q4_experts(const Q4Job* jobs, uint32_t count, Pool* pool, Isa isa, const Q4Shape& sh) {
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  contract_assert(std::all_of(jobs, jobs + count,
                              [](const Q4Job& j) { return j.n >= 1 && j.n <= kMaxRows; }));
  if (sh.hidden == 0 || sh.hidden % 64 != 0 || sh.inter == 0 || sh.inter % 64 != 0 || sh.up_ks == 0 ||
      sh.up_ks > kMaxUpKs || (sh.up_ks & (sh.up_ks - 1)) != 0 || (sh.hidden / 64) % sh.up_ks != 0 || sh.dn_ks == 0 ||
      sh.dn_ks > kMaxDnKs || (sh.dn_ks & (sh.dn_ks - 1)) != 0 || (sh.inter / 64) % sh.dn_ks != 0)
    throw std::invalid_argument("q4_experts: unsupported Q4Shape");
  if (isa == Isa::Avx512 && !cpu_has_avx512()) throw std::runtime_error("q4_experts: this CPU has no AVX-512");
  if (count == 0) return;
  thread_local std::vector<uint16_t> h;
  h.resize(size_t(count) * kMaxRows * sh.inter);
  const auto fn = isa == Isa::Avx512 ? run_both<true> : run_both<false>;
  Batch b;
  b.jobs = jobs;
  b.count = count;
  b.sh = sh;
  b.h = h.data();
  if (pool) pool->run(fn, &b);
  else fn(&b, 0, 1);
}

void q4_experts(const Q4Job* jobs, uint32_t count, Pool* pool, Isa isa, uint32_t inter) {
  q4_experts(jobs, count, pool, isa, Q4Shape{kQ4Hidden, inter, 4, inter == kQ4Inter ? 2u : 1u});
}

void q4_expert(const uint32_t* gu, const uint32_t* dn, const uint16_t* const* x, uint32_t n, float* const* out,
               Pool* pool, Isa isa, const Q4Shape& sh) {
  Q4Job j;
  j.gu = gu;
  j.dn = dn;
  j.n = n;
  for (uint32_t r = 0; r < n; ++r) {
    j.x[r] = x[r];
    j.out[r] = out[r];
  }
  q4_experts(&j, 1, pool, isa, sh);
}

void q4_expert(const uint32_t* gu, const uint32_t* dn, const uint16_t* const* x, uint32_t n, float* const* out,
               Pool* pool, Isa isa, uint32_t inter) {
  q4_expert(gu, dn, x, n, out, pool, isa, Q4Shape{kQ4Hidden, inter, 4, inter == kQ4Inter ? 2u : 1u});
}

}  // namespace cpu
