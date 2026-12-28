// pf_tp_i8.cl - a prompt pass's partial sums as int8 rows between two cards (runtime/prefill/tp_i8_sums.h): a card's
// half of a row-parallel output packed to int8 rows with one fp32 scale a row and 64 columns, and the two cards'
// packed halves added.
//
//   pf_tp_pack_i8(x, q, s, rows)              grid (ceil(rows / 4))
//     x bf16 [rows][K] (IN_F32 1: fp32, quantised as it is, no bf16 rounding first), q int8 [rows][K], s fp32
//     [rows][K / 64]. A row's 64-column group: m = max |x|, q = the nearest even integer of x (127 / m), saturated,
//     s = m / 127; an all-zero group 0 and 0. On bf16 rows pf_moe_i8.cl's pf_moe_i8_quant, byte for byte.
//   pf_tp_sum_i8(q0, s0, q1, s1, out, rows)   grid (ceil(rows / 4))
//     q0, s0 card 0's packed half, q1, s1 card 1's; out bf16 [rows][K] (OUT_F32 1: fp32). A value is q0 s0 + q1 s1, each
//     product and the sum rounded to fp32 once, then to bf16. Both cards run it on the same operands in the same order, so
//     they hold the same bits.
//
// Every pointer is at the first row of the launch's rows; nothing past them is read or written. One sub-group a row,
// four rows a work-group.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL FP_CONTRACT OFF

#if !defined(K) || K % 128 != 0
#error "pf_tp_i8: K, the rows' width, whole pairs of 64-column groups"
#endif
#ifndef IN_F32
#define IN_F32 0
#endif
#ifndef OUT_F32
#define OUT_F32 0
#endif

#include "bf16.h"

#define SG 16
#define GROUP 64
#define G (K / GROUP)
#define ROWS_WG 4

#if IN_F32
#define IN_T float
#else
#define IN_T ushort
#endif
#if OUT_F32
#define OUT_T float
#else
#define OUT_T ushort
#endif

// The 64 values at p, lane l's components p[l], p[l + 16], p[l + 32], p[l + 48]
inline float4 load_group(__global const IN_T* p) {
#if IN_F32
  return as_float4(intel_sub_group_block_read4((__global const uint*)p));
#else
  const ushort4 v = intel_sub_group_block_read_us4(p);
  return (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
#endif
}
inline void store_group(__global OUT_T* p, float4 v) {
#if OUT_F32
  intel_sub_group_block_write4((__global uint*)p, as_uint4(v));
#else
  intel_sub_group_block_write_us4(p, (ushort4)(rne_bf16(v.s0), rne_bf16(v.s1), rne_bf16(v.s2), rne_bf16(v.s3)));
#endif
}

__attribute__((reqd_work_group_size(SG * ROWS_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_tp_pack_i8(__global const IN_T* restrict x, __global uchar* restrict q, __global float* restrict s,
                            uint rows) {
  const uint t = get_group_id(0) * ROWS_WG + get_sub_group_id();
  if (t >= rows) return;
  const uint lane = get_sub_group_local_id();
  for (uint g = 0; g < G; ++g) {
    const size_t at = (size_t)t * K + g * GROUP;
    const float4 v = load_group(x + at), a = fabs(v);
    const float m = sub_group_reduce_max(fmax(fmax(a.s0, a.s1), fmax(a.s2, a.s3)));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    intel_sub_group_block_write_uc4(q + at, as_uchar4(convert_char4_sat_rte(v * inv)));
    if (lane == 0u) s[(size_t)t * G + g] = m / 127.0f;
  }
}

__attribute__((reqd_work_group_size(SG * ROWS_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_tp_sum_i8(__global const uchar* restrict q0, __global const float* restrict s0,
                           __global const uchar* restrict q1, __global const float* restrict s1,
                           __global OUT_T* restrict out, uint rows) {
  const uint t = get_group_id(0) * ROWS_WG + get_sub_group_id();
  if (t >= rows) return;
  for (uint g = 0; g < G; ++g) {
    const size_t at = (size_t)t * K + g * GROUP, sg = (size_t)t * G + g;
    const float4 a = convert_float4(as_char4(intel_sub_group_block_read_uc4(q0 + at))) * s0[sg];
    const float4 b = convert_float4(as_char4(intel_sub_group_block_read_uc4(q1 + at))) * s1[sg];
    store_group(out + at, a + b);
  }
}
