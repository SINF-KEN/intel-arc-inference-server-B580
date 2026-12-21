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
      // the 8 f16 scales sit in the uint32 tile: vcvtph2ps reads them where a float16_t load would alias them
      const f8 sc = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(t + 128 + h * 4)));
      f8 gacc[R];
      for (int r = 0; r < R; ++r) gacc[r] = f8(0.0f);
      for (int j = 0; j < 8; ++j) {
        u8 w = std::simd::unchecked_load<u8>(t + j * 16 + h * 8, 8);
        f8 c[8];
        for (int i = 0; i < 8; ++i) {
          c[i] = f8(i8(w & 0xFu) - 8);
          w >>= 4;
        }
        for (int r = 0; r < R; ++r) {
          const float* xv = x + size_t(r) * ld + size_t(g) * 64 + j * 8;
          f8 a = c[0] * f8(xv[0]);
          for (int i = 1; i < 8; ++i) a = fmadd(c[i], f8(xv[i]), a);
          gacc[r] = gacc[r] + a;
        }
      }
      for (int r = 0; r < R; ++r) acc[r] = acc[r] + gacc[r] * sc;
    }
    for (int r = 0; r < R; ++r) std::simd::unchecked_store(acc[r], res + r * 16 + h * 8, 8);
  }
}

#define B70_AVX512 __attribute__((target("avx512f")))
// Intrinsics, not std::simd: a vec takes its registers from -march, so 16 floats under this target attribute are two ymm.
// The same, the 16 lanes in one zmm: each lane's operations in the same order, so the same bits. A code becomes its
// float (c - 8) by a 16-entry table lookup (vpermps reads an index's low 4 bits: a shift, no mask, sub or convert).
// VNNI / AVX512-BF16 dot products are not used: they take int8 or bf16-pair inputs and sum in another order.
template <int R>
B70_AVX512 inline void tile_dot512(const uint32_t* tile, uint32_t ng, const float* x, size_t ld, float* res) {
  const __m512 lut = _mm512_setr_ps(-8, -7, -6, -5, -4, -3, -2, -1, 0, 1, 2, 3, 4, 5, 6, 7);
  __m512 acc[R];
  for (int r = 0; r < R; ++r) acc[r] = _mm512_setzero_ps();
  const uint32_t* t = tile;
  for (uint32_t g = 0; g < ng; ++g, t += kTile) {
    const __m512 sc = _mm512_cvtph_ps(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(t + 128)));
    __m512 gacc[R];
    for (int r = 0; r < R; ++r) gacc[r] = _mm512_setzero_ps();
    for (int j = 0; j < 8; ++j) {
      const __m512i w = _mm512_loadu_si512(t + j * 16);
      __m512 c[8];
      for (int i = 0; i < 8; ++i) c[i] = _mm512_permutexvar_ps(_mm512_srli_epi32(w, 4 * i), lut);
      for (int r = 0; r < R; ++r) {
        const float* xv = x + size_t(r) * ld + size_t(g) * 64 + j * 8;
        __m512 a = _mm512_mul_ps(c[0], _mm512_set1_ps(xv[0]));
        for (int i = 1; i < 8; ++i) a = _mm512_fmadd_ps(c[i], _mm512_set1_ps(xv[i]), a);
        gacc[r] = _mm512_add_ps(gacc[r], a);
      }
    }
    for (int r = 0; r < R; ++r) acc[r] = _mm512_add_ps(acc[r], _mm512_mul_ps(gacc[r], sc));
  }
  for (int r = 0; r < R; ++r) _mm512_storeu_ps(res + r * 16, acc[r]);
}
template <int R, bool W>
inline void tile(const uint32_t* t, uint32_t ng, const float* x, size_t ld, float* res) {
  if constexpr (W) tile_dot512<R>(t, ng, x, ld, res);
  else tile_dot<R>(t, ng, x, ld, res);
}

// gate||up unit p (intermediate columns [16 p, 16 p + 16)): work-group blk = p / 2 of q4_moe_gate_up, its gate tile
// 4 blk + 2 (p % 2) and the up tile after it; the up_ks K slices merged by the kernels' pairwise tree.
template <int R, bool W>
void gate_up_unit(const uint32_t* gu, uint32_t p, const float* x, uint16_t* h, const Q4Shape& sh) {
  const uint32_t ng = sh.hidden / 64, ks = sh.up_ks, gt = (p / 2) * 4 + 2 * (p % 2);
  float s[2][kMaxUpKs][R * 16];
  for (uint32_t u = 0; u < 2; ++u)
    for (uint32_t q = 0; q < ks; ++q) {
      const uint32_t g0 = q * (ng / ks);
      tile<R, W>(gu + (size_t(gt + u) * ng + g0) * kTile, ng / ks, x + size_t(g0) * 64, sh.hidden, s[u][q]);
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
// down n-tile nt: the dn_ks K slices merged by the kernels' pairwise tree.
template <int R, bool W>
void down_unit(const uint32_t* dn, uint32_t nt, const float* h, float* const* out, const Q4Shape& sh) {
  const uint32_t ng = sh.inter / 64, ks = sh.dn_ks;
  float s[kMaxDnKs][R * 16];
  for (uint32_t q = 0; q < ks; ++q) {
    const uint32_t g0 = q * (ng / ks);
    tile<R, W>(dn + (size_t(nt) * ng + g0) * kTile, ng / ks, h + size_t(g0) * 64, sh.inter, s[q]);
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

// A phase's units go out from a shared counter (the box's cores are shared: no static split), over every expert of the
// batch (expert-major). A thread copies an expert's activations into its own buffer when it takes a unit of another
// expert than its last (expert_int4.cc's lesson: reading lines another core wrote cost 2-4x at 22 threads).
constexpr uint32_t kChunk = 4;   // down n-tiles a unit
struct Phase {
  const Q4Job* jobs;
  uint32_t count = 0;
  Q4Shape sh;
  uint16_t* h;   // bf16 [count][kMaxRows][sh.inter]: phase 1 writes it, phase 2 reads it
  bool down = false;
  alignas(64) std::atomic<uint32_t> next{0};
};
template <bool W, int R>
void unit(const Phase& ph, const Q4Job& j, uint16_t* h, uint32_t u, const float* mine) {
  if (!ph.down) {
    gate_up_unit<R, W>(j.gu, u, mine, h, ph.sh);
  } else {
    const uint32_t dn_tiles = ph.sh.hidden / 16;
    for (uint32_t t = u * kChunk; t < std::min(u * kChunk + kChunk, dn_tiles); ++t)
      down_unit<R, W>(j.dn, t, mine, j.out, ph.sh);
  }
}
template <bool W>
void run_phase(void* p, unsigned, unsigned) {
  Phase& ph = *static_cast<Phase*>(p);
  thread_local std::vector<float> mine;
  const uint32_t dn_tiles = ph.sh.hidden / 16;
  const uint32_t per = ph.down ? (dn_tiles + kChunk - 1) / kChunk : ph.sh.inter / 16;   // 16 columns a gate||up unit
  uint32_t have = ~0u;
  for (uint32_t g; (g = ph.next.fetch_add(1, std::memory_order_relaxed)) < ph.count * per;) {
    const uint32_t e = g / per, u = g % per;
    const Q4Job& j = ph.jobs[e];
    uint16_t* h = ph.h + size_t(e) * kMaxRows * ph.sh.inter;
    if (e != have) {
      have = e;
      if (!ph.down) {
        mine.resize(size_t(j.n) * ph.sh.hidden);
        for (uint32_t r = 0; r < j.n; ++r)
          for (uint32_t k = 0; k < ph.sh.hidden; ++k) mine[size_t(r) * ph.sh.hidden + k] = common::bf16_to_f32(j.x[r][k]);
      } else {
        mine.resize(size_t(j.n) * ph.sh.inter);
        for (size_t i = 0; i < size_t(j.n) * ph.sh.inter; ++i) mine[i] = common::bf16_to_f32(h[i]);
      }
    }
    switch (j.n) {
      case 1: unit<W, 1>(ph, j, h, u, mine.data()); break;
      case 2: unit<W, 2>(ph, j, h, u, mine.data()); break;
      case 3: unit<W, 3>(ph, j, h, u, mine.data()); break;
      case 4: unit<W, 4>(ph, j, h, u, mine.data()); break;
      case 5: unit<W, 5>(ph, j, h, u, mine.data()); break;
      case 6: unit<W, 6>(ph, j, h, u, mine.data()); break;
      case 7: unit<W, 7>(ph, j, h, u, mine.data()); break;
      default: unit<W, 8>(ph, j, h, u, mine.data()); break;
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
  const auto fn = isa == Isa::Avx512 ? run_phase<true> : run_phase<false>;
  Phase p1;
  p1.jobs = jobs;
  p1.count = count;
  p1.sh = sh;
  p1.h = h.data();
  Phase p2;
  p2.jobs = jobs;
  p2.count = count;
  p2.sh = sh;
  p2.h = h.data();
  p2.down = true;
  if (pool) {
    pool->run(fn, &p1);
    pool->run(fn, &p2);
  } else {
    fn(&p1, 0, 1);
    fn(&p2, 0, 1);
  }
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
