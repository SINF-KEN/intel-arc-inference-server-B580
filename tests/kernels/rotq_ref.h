#pragma once
// The CPU reference of the int8 prompt pass's rotation and quantisation from fp32 (kernels/prefill/pf_rotq.h), bit
// for bit: every kernel that rotates and quantises a producer's fp32 row is checked against these functions on the
// fp32 row it rotated (its RQ_DUMP form writes that row), not against the bf16-row forms: this path has no bf16
// rounding before the rotation, so the words and scales differ from theirs by design.
//
// The arithmetic, in order (each step one fp32 rounding, no contraction):
//   1. v[k] = f[k] x sgn[k]                     the signs D_K (exact: +-1); none for the int3 experts' rotation
//   2. each block of `block` values: the Sylvester FWHT over the natural index, strides 1, 2 .. block / 2 ascending,
//      the lower index a + b, the upper a - b
//   3. v[k] = v[k] x scale                      1 / 32 (H_1024), 1 / 16 (H_256), 0x1.6a09e6p-4 (the int3 H_128)
//   4. per row:   amax = max |v| (fmax from 0), s = amax / 127, iv = s == 0 ? 0 : 1 / s, q = sat(rte(v x iv))
//      per group of 64 consecutive values: m = max |v|, s = m / 127, inv = m > 0 ? 127 / m : 0, q = sat(rte(v x inv))
//   (the per-row rule is pf_had.h's, the per-group rule pf_moe_i8.cl's: each granularity keeps its own)
// A row narrower than its blocks (Qwen3.8 tp's down at 8704, Flash-Next's hidden 2560) is zero-extended to whole
// blocks before step 1; the zeros take part in the rotation and the maximum.
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace rotq_ref {

inline constexpr float kInt3Scale = 0x1.6a09e6p-4f;   // q4_exp_rot.cl's RSCALE, sqrt(2) / 16 rounded once

inline int8_t sat_rte(float v) {
  const float r = std::nearbyint(v);   // the default rounding mode: to nearest even
  return int8_t(std::fmax(-128.0f, std::fmin(127.0f, r)));
}

// steps 1-3 over a whole row (row.size() a multiple of block); sgn null: no signs
inline void rotate(std::vector<float>& row, uint32_t block, float scale, const float* sgn) {
  if (sgn)
    for (size_t k = 0; k < row.size(); ++k) row[k] = row[k] * sgn[k];
  for (size_t b = 0; b < row.size(); b += block)
    for (uint32_t h = 1; h < block; h <<= 1)
      for (uint32_t i = 0; i < block; i += 2 * h)
        for (uint32_t j = i; j < i + h; ++j) {
          const float a = row[b + j], c = row[b + j + h];
          row[b + j] = a + c;
          row[b + j + h] = a - c;
        }
  for (float& v : row) v = v * scale;
}

// step 4, one scale a row: the row's scale, its int8 words into q
inline float quant_row(const std::vector<float>& v, int8_t* q) {
  float amax = 0.0f;
  for (float x : v) amax = std::fmax(amax, std::fabs(x));
  const float s = amax / 127.0f;
  const float iv = s == 0.0f ? 0.0f : 1.0f / s;
  for (size_t k = 0; k < v.size(); ++k) q[k] = sat_rte(v[k] * iv);
  return s;
}

// step 4, one scale a 64-value group: scales into s[v.size() / 64]
inline void quant_g64(const std::vector<float>& v, int8_t* q, float* s) {
  for (size_t g = 0; g * 64 < v.size(); ++g) {
    float m = 0.0f;
    for (size_t i = 0; i < 64; ++i) m = std::fmax(m, std::fabs(v[g * 64 + i]));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    for (size_t i = 0; i < 64; ++i) q[g * 64 + i] = sat_rte(v[g * 64 + i] * inv);
    s[g] = m / 127.0f;
  }
}

// One row of `n` fp32 values the way a dense linear's operand is made: zero-extended to `kq`, signs, H_block, scale,
// one scale a row.
inline float dense_row(const float* f, uint32_t n, uint32_t kq, uint32_t block, float scale, const float* sgn,
                       int8_t* q) {
  std::vector<float> r(kq, 0.0f);
  for (uint32_t k = 0; k < n; ++k) r[k] = f[k];
  rotate(r, block, scale, sgn);
  return quant_row(r, q);
}

}  // namespace rotq_ref
