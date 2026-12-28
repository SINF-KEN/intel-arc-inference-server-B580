// lfm3_conv.cl - LFM3's short convolution over one pass's rows (d1-Omni-2B's conv layers), between in_proj and
// out_proj:
//
//   lfm3_short_conv(partials, taps, y, C)   grid (HIDDEN / 256, C), WG 256; work-item = (row t, channel c)
//     partials  fp32 [C][LD]       in_proj's sums, columns B | C | x (HIDDEN each, in that order); PART_BF16: the
//                                  W8A8 GEMM's bf16 store of them (rne(partials), the words read below)
//     taps      fp32 [TAPS][HIDDEN]  the depthwise weights (bf16 values), tap-major (the checkpoint's
//                                  [HIDDEN][TAPS] transposed: one tap's channels contiguous), tap 0 the oldest
//     y         bf16 [C][HIDDEN]   out_proj's A operand
//
//   b, c, x = rne(partials)                             the linear's bf16 output
//   bx[t']  = rne(b[t'] x[t'])                         B * x, bf16
//   acc     = Σ_{k < TAPS, t + k - L >= 0} bx[t + k - L] · taps[c][k]   L = TAPS - 1; fp32, k ascending: each product
//             rounded to fp32, then added (no fused multiply-add) - the GPU kernel LFM3 serves with (transformers'
//             integrations/lfm3.py `_prefill`, Triton with fp fusion off), one bf16 rounding of acc
//   y[t][c] = rne(c[t] · rne(acc))                     C * conv, bf16
//
// One pass is one sequence (rows 0 .. C - 1 from position 0): a row's window never reaches past row 0.
// SEGS (LFM3's text model; undefined on every other command line): a pass holds several sequences one after another
// and `seg` (the last argument, u32 [C][4]) names each row's: seg[4 t] is the first row of row t's sequence, and a tap
// before it reads zero, as a tap before row 0 does - each sequence's rows are its own pass's.
// TAPS is the kernel's length: 7 in LFM3's text model (the default), 3 in d1-Omni-2B's audio encoder (HIDDEN 768).
//
//   CONV_QUANT (W8A8, with PART_BF16):
//   lfm3_short_conv_quant(partials, taps, sgn, xq, xs)   grid (1, C), HIDDEN / 1024 x HAD_SG sub-groups a row
//     the same y, each row then rotated by R_K and quantised (prefill/pf_had.h, pf_quant_had's bytes) into out_proj's
//     int8 rows xq [C][HIDDEN] and row scales xs [C]; y is not written. Sub-group (b, s) holds channel
//     b 1024 + 16 (s CQ_J + i) + lane in v[i] (pf_quant_had's layout at HAD_SG 1).
#pragma OPENCL FP_CONTRACT OFF
#ifndef HIDDEN
#error "lfm3_conv: HIDDEN must be defined"
#endif
#ifndef LD
#define LD (3 * HIDDEN)
#endif
#ifndef TAPS
#define TAPS 7
#endif
#define WG_CONV 256
#if HIDDEN % WG_CONV
#error "lfm3_conv: HIDDEN is whole work-groups"
#endif

#include "bf16.h"
// CVT 1 (LFM3's builds): the bf16 words by the hardware fp32 -> bf16 convert (round to nearest even), one instruction
// in place of bf16.h's add-and-shift; the same word for every finite value (pf_int8.cl's I8_CVT).
#ifndef CVT
#define CVT 0
#endif
#if CVT
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)
#endif
inline float rf(float f) { return bf16f(rne_bf16(f)); }
#ifdef PART_BF16
#define PART_T ushort
#define PART(i) bf16f(partials[i])
#else
#define PART_T float
#define PART(i) rf(partials[i])
#endif

#ifndef CONV_QUANT
__attribute__((reqd_work_group_size(WG_CONV, 1, 1)))
__kernel void lfm3_short_conv(__global const PART_T* restrict partials, __global const float* restrict taps,
#ifdef SEGS
                              __global ushort* restrict y, uint C, __global const uint* restrict seg) {
#else
                              __global ushort* restrict y, uint C) {
#endif
  const uint c = get_group_id(0) * WG_CONV + get_local_id(0);
  const uint t = get_group_id(1);
  if (t >= C) return;
#ifdef SEGS
  const uint s0 = seg[4u * t];
#endif
  float acc = 0.0f;
  for (uint k = 0; k < TAPS; ++k) {
#ifdef SEGS
    if (t + k < s0 + (TAPS - 1)) continue;   // position t + k - (TAPS - 1) before the sequence's first row
#else
    if (t + k < TAPS - 1) continue;   // position t + k - (TAPS - 1) before row 0
#endif
    const size_t row = (size_t)(t + k - (TAPS - 1)) * LD;
    const float bx = rf(PART(row + c) * PART(row + 2 * HIDDEN + c));
    const float p = bx * taps[(size_t)k * HIDDEN + c];
    acc = acc + p;
  }
  y[(size_t)t * HIDDEN + c] = rne_bf16(PART((size_t)t * LD + HIDDEN + c) * rf(acc));
}
#else  // CONV_QUANT
#ifndef PART_BF16
#error "lfm3_conv CONV_QUANT: over the W8A8 GEMM's bf16 store (PART_BF16)"
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define NBLK (HIDDEN / 1024)
#ifndef HAD_SG
#define HAD_SG 1
#endif
#define CQ_J (64u / HAD_SG)   // channels a lane holds
#include "prefill/pf_had.h"

__attribute__((reqd_work_group_size(16 * NBLK * HAD_SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void lfm3_short_conv_quant(__global const ushort* restrict partials, __global const float* restrict taps,
                                    __global const float* restrict sgn, __global char* restrict xq,
#ifdef SEGS
                                    __global float* restrict xs, __global const uint* restrict seg) {
#else
                                    __global float* restrict xs) {
#endif
  const uint t = get_group_id(1);
#ifdef SEGS
  const uint s0 = seg[4u * t];
#endif
  const uint sgi = get_sub_group_id(), l = get_sub_group_local_id();
  const uint e0 = (sgi / HAD_SG) * 1024u + (sgi % HAD_SG) * CQ_J * 16u;   // the sub-group's first channel
  __local float red[NBLK * HAD_SG];
#if HAD_SG > 1
  __local float xch[HIDDEN];
#endif
  float v[CQ_J];
#pragma unroll
  for (uint r = 0; r < CQ_J / 8u; ++r) {
    const uint c0 = e0 + r * 128u;   // lane l's channels c0 + 16 q + l
    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    for (uint k = 0; k < TAPS; ++k) {
#ifdef SEGS
      if (t + k < s0 + (TAPS - 1)) continue;
#else
      if (t + k < TAPS - 1) continue;
#endif
      const size_t row = (size_t)(t + k - (TAPS - 1)) * LD;
      ushort b8[8], x8[8];
      float w8[8];
      vstore8(intel_sub_group_block_read_us8(partials + row + c0), 0, b8);
      vstore8(intel_sub_group_block_read_us8(partials + row + 2 * HIDDEN + c0), 0, x8);
      vstore8(as_float8(intel_sub_group_block_read8((__global const uint*)(taps + (size_t)k * HIDDEN + c0))), 0, w8);
#pragma unroll
      for (uint q = 0; q < 8u; ++q) {
        const float bx = rf(bf16f(b8[q]) * bf16f(x8[q]));
        const float p = bx * w8[q];
        acc[q] = acc[q] + p;
      }
    }
    ushort c8[8];
    vstore8(intel_sub_group_block_read_us8(partials + (size_t)t * LD + HIDDEN + c0), 0, c8);
    float s8[8];
    vstore8(as_float8(intel_sub_group_block_read8((__global const uint*)(sgn + c0))), 0, s8);
#pragma unroll
    for (uint q = 0; q < 8u; ++q) v[8u * r + q] = bf16f(rne_bf16(bf16f(c8[q]) * rf(acc[q]))) * s8[q];
  }
#if HAD_SG > 1
  pf_had_quant_split(v, red, xch, xq + (size_t)t * HIDDEN, xs + t);
#else
  pf_had_quant(v, red, xq + (size_t)t * HIDDEN, xs + t);
#endif
}
#endif  // CONV_QUANT
