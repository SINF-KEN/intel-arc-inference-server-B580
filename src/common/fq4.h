#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>

#include "common/bf16.h"

// Muse Glimmer 1.5's quantised forms (meta-models/Muse-Glimmer-1.5-30B-INT4): the packed int4 weights, the per-token
// int8 activations and the 4-bit K/V of the global layers. These are the host references the loader and the kernels
// are held to; tools/oracle/muse_ref.py states the same arithmetic in torch (quant_act_int8, qdq_fq4,
// qdq_k_interleaved, dequant_fq4), and tests/loader/muse_fq4_fixture_test.cc holds the two to each other bit for bit.
// Every step is a single fp32 operation in the oracle's order: no fused multiply-add (an ISO C++ build does not
// contract them).
namespace common {

// fp32 -> IEEE half, round to nearest even, subnormals KEPT (f32_to_f16 flushes them, torch's .half() does not; the
// release's scale floor 2^-24 is the smallest half subnormal). Finite inputs only.
inline uint16_t f32_to_f16_rne(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  const uint32_t sign = (u >> 16) & 0x8000u;
  const int32_t exp = int32_t((u >> 23) & 0xFFu) - 127 + 15;
  uint32_t man = (u & 0x7FFFFFu) | 0x800000u;                    // 24 bits with the implicit one
  if ((u & 0x7FFFFFFFu) == 0) return uint16_t(sign);
  if (exp >= 31) return uint16_t(sign | 0x7C00u);
  // a normal half keeps 11 of the 24 bits; a subnormal one 11 - (1 - exp) of them
  const int32_t drop = exp > 0 ? 13 : 14 - exp;
  if (drop > 24) return uint16_t(sign);                           // below half of 2^-24: rounds to zero
  const uint32_t kept = man >> drop, rem = man & ((1u << drop) - 1u), halfway = 1u << (drop - 1);
  uint32_t h = kept + ((rem > halfway || (rem == halfway && (kept & 1u))) ? 1u : 0u);
  // the exponent field is added below; a carry out of the mantissa moves into it, as RNE should
  h = exp > 0 ? (uint32_t(exp - 1) << 10) + h : h;
  return uint16_t(sign | h);
}

// Packed fractional_q4, packed_quant_config.json's language-model layout: codes [N][K/2] u8 with column 2j in the low
// nibble, fp16 scale and fractional offset [N][K/256]. w = (q + offset) * scale in fp32, one cast to bf16; the release
// says every module lands on its trained bf16 values exactly.
struct Fq4Packed {
  static constexpr uint32_t kGroup = 256;
  uint32_t K = 0, N = 0;
  const uint8_t* codes = nullptr;
  const uint16_t* scale = nullptr;
  const uint16_t* offset = nullptr;

  uint32_t code(uint32_t n, uint32_t k) const {
    const uint8_t b = codes[size_t(n) * (K / 2) + k / 2];
    return k % 2 ? b >> 4 : b & 0x0Fu;
  }
  float at(uint32_t n, uint32_t k) const {
    const size_t g = size_t(n) * (K / kGroup) + k / kGroup;
    return (float(code(n, k)) + f16_to_f32(offset[g])) * f16_to_f32(scale[g]);
  }
  uint16_t bf16_at(uint32_t n, uint32_t k) const { return f32_to_bf16(at(n, k)); }
};

// One token's int8 activation (Meta's ExecuTorch quantize_per_token_int8) of a row of bf16 values `x`:
// s = fp16(max(amax * fp32(1/127), 2^-24)), c = rtne(x / s) clamped to [-127, 127]. Returns s as its fp16 word;
// `codes` gets c. The GEMM in the qat recipe reads bf16(c * s) (act_int8_value).
inline uint16_t act_int8(const uint16_t* x, uint32_t n, int8_t* codes) {
  float amax = 0;
  for (uint32_t i = 0; i < n; ++i) amax = std::max(amax, std::fabs(bf16_to_f32(x[i])));
  const uint16_t s16 = f32_to_f16_rne(std::max(amax * float(1.0 / 127.0), 0x1p-24f));
  const float s = f16_to_f32(s16);
  for (uint32_t i = 0; i < n; ++i)
    codes[i] = int8_t(std::clamp(std::nearbyint(bf16_to_f32(x[i]) / s), -127.0f, 127.0f));
  return s16;
}
// bf16(c * s) as the oracle holds it: a code of 0 keeps x's sign (rtne of a small negative x / s is -0), so the value is
// -0 there. The int8 code cannot carry it; a GEMM reads -0 and +0 as the same product.
inline uint16_t act_int8_value(uint16_t x, int8_t code, uint16_t scale) {
  const float c = code ? float(code) : std::copysign(0.0f, bf16_to_f32(x));
  return f32_to_bf16(c * f16_to_f32(scale));
}

// The 4-bit K/V round trip of one group of `n` bf16 values (ExecuTorch's fractional_q4_qdq, groups of 32 along
// head_dim): span = max - min (|max| when that is not positive), s = fp16(max(span * fp32(1/15), 2^-24)),
// o = fp16(min / s), c = rtne(x / s - o) clamped to [0, 15], x' = bf16((c + o) * s). `stride` steps through the group's
// elements, `out` takes x' at the same places.
inline void kv_fq4_qdq(const uint16_t* x, uint32_t n, uint32_t stride, uint16_t* out) {
  float lo = bf16_to_f32(x[0]), hi = lo;
  for (uint32_t i = 1; i < n; ++i) {
    const float v = bf16_to_f32(x[size_t(i) * stride]);
    lo = std::min(lo, v);
    hi = std::max(hi, v);
  }
  float span = hi - lo;
  if (!(span > 0)) span = std::fabs(hi);
  const float s = f16_to_f32(f32_to_f16_rne(std::max(span * float(1.0 / 15.0), 0x1p-24f)));
  const float o = f16_to_f32(f32_to_f16_rne(lo / s));
  for (uint32_t i = 0; i < n; ++i) {
    const float c = std::clamp(std::nearbyint(bf16_to_f32(x[size_t(i) * stride]) / s - o), 0.0f, 15.0f);
    out[size_t(i) * stride] = f32_to_bf16((c + o) * s);
  }
}

// One head's V (head_dim d, the release's order): groups of 32 consecutive dims.
inline void kv_fq4_qdq_v(const uint16_t* v, uint32_t d, uint16_t* out) {
  for (uint32_t g = 0; g < d; g += 32) kv_fq4_qdq(v + g, 32, 1, out + g);
}

// One head's K, given in the release's half-split (rotate_half) order: the groups run in ExecuTorch's interleaved
// order (its converter interleaves the q/k rows), slot 2i holding dim i and slot 2i + 1 dim d/2 + i. So group j is dims
// 16j..16j+15 and d/2+16j..d/2+16j+15. Slot order inside a group does not change the result (min, max, then each
// element on its own), so the two halves are rounded as one group of 32.
inline void kv_fq4_qdq_k(const uint16_t* k, uint32_t d, uint16_t* out) {
  for (uint32_t j = 0; j < d / 32; ++j) {
    uint16_t in[32], q[32];
    for (uint32_t i = 0; i < 16; ++i) {
      in[i] = k[16 * j + i];
      in[16 + i] = k[d / 2 + 16 * j + i];
    }
    kv_fq4_qdq(in, 32, 1, q);
    for (uint32_t i = 0; i < 16; ++i) {
      out[16 * j + i] = q[i];
      out[d / 2 + 16 * j + i] = q[16 + i];
    }
  }
}

}  // namespace common
