// pf_norm_fused.cl - the
// residual fold and the RMSNorm of one row in ONE launch, BITWISE pf_prep.cl's pf_res_fold + pf_norm_finish.
//
// One work-group of 256 lanes owns a whole row (grid (1, M)), so the norm's sum never leaves the work-group:
//   1. the fold, element for element pf_res_fold's (S_PREV 0: the residual as it is; 1: rne(f32(resid) +
//      f32(rne(0.0f + partials)))), the folded row written back, each square fma(v, v, 0.0f) parked in SLM;
//   2. the FOLD_G group sums in pf_res_fold's own tree: group g covers [g FOLD_CHUNK, +FOLD_CHUNK) and its
//      256-lane pairwise tree (stride 128 .. 1, lanes past the chunk an exact 0.0f) is evaluated by one
//      sub-group - strides 128 .. 16 in registers, 8 .. 1 by shuffles: the same pairs, the same adds;
//   3. pf_norm_finish's arithmetic: the group sums added in ascending g from 0.0f, mean = total / K,
//      rstd = 1 / sqrt(mean + 1e-6f), x = rne(f32(r) * rstd * w[k]).
// No sum is re-associated and no rounding point moves, so x and the residual are the two-launch walk's
// bytes; tests/prefill/pf_prep_test.cc compares every byte. The group sums are not written.
//
// the MTP head's prompt pass (runtime/prefill/step.cc step_mtp_kv), two more forms of the same text:
//   ZERO_RESID (S_PREV 1): pf_res_fold's _Z fold - the residual starts at the partials, rne(0.0f + partials) -
//      then the norm: the head's input_layernorm over fc's output, bitwise pf_res_fold _Z + pf_norm_finish.
//   MTP_FRONT (S_PREV 0): kernel pf_mtp_front, grid (1, M, 2) - pf_embed_gather of ids[m] and the two pre-fc norms
//      in one launch: z 0 the embedding row normed by w_e into x[m][0, K), z 1 the hidden row hid[m] normed by w_h
//      into x[m][K, 2K) (pf_norm_finish's X_STRIDE 2K). The S_PREV 0 fold writes its row back unchanged, so only x
//      is written: bitwise the five launches (gather, fold + finish twice).
// NORM_QUANT: kernels pf_res_norm_quant and pf_norm_finish_quant (below), the int8 prompt pass's norm ending in
//   pf_quant_had's rotation and quantisation.
// NORM_F32 (NORM_QUANT, not KOL_NORM): the rotation starts from the norm's fp32 value f32(r) * rstd * w[k], without
//   its bf16 rounding (prefill/pf_rotq.h; tests/kernels/rotq_ref.h's dense_row of that value is the reference).
//   NORM_X (with NORM_F32): the kernels also write pf_res_norm's bf16 rows x = rne(f32(r) * rstd * w[k]) (an
//   argument `x` after xs, [M][K]) - the input norm of a layer whose rows have a bf16 reader beside the int8 linear.
//   RQ_DUMP (test builds): a last argument `dump`, fp32 [M][K], the value the rotation starts from before its sign.
// KOL_NORM (NORM_QUANT only): the norm in Kolibri's form, kol_prep.cl's kol_norm_finish - x̂ rounded first and plain
//   w, rne(f32(rne(r · rstd)) · w[k]), eps KOL_EPS (default 1e-6f) - LFM3's (d1-Omni-2B) W8A8 pass.
// SANDWICH (NORM_QUANT, KOL_NORM, S_PREV 1): kernel pf_sandwich_norm_quant in place of pf_res_norm_quant - LFM3's
//   sandwich and the next norm in one launch: a = rne(0.0f + partials), resid = rne(resid + post_norm(a)), then the
//   norm of the new residual, rotated and quantised; bitwise pf_res_fold _Z + kol_post_add + kol_norm_finish +
//   pf_quant_had (a, x and the group sums are not written). Without NORM_QUANT, kernel pf_sandwich_norm: the same
//   walk ending in the norm's bf16 rows x (LFM3's bf16 pass, and its W8A8 pass's last sandwich before the head);
//   bitwise pf_res_fold _Z + kol_post_add + kol_norm_finish.
// PART_BF16 (SANDWICH): the sub-block's output arrives as the int8 GEMM's bf16 store, rne(partials), a's words.

#ifndef K
#error "pf_norm_fused: K (the hidden size) must be defined"
#endif
#ifndef S_PREV
#define S_PREV 0
#endif
#if S_PREV > 1
#error "pf_norm_fused: S_PREV is 0 or 1"
#endif
#ifndef FOLD_G
#define FOLD_G 20
#endif
#ifndef ZERO_RESID
#define ZERO_RESID 0
#endif
#if ZERO_RESID && S_PREV != 1
#error "pf_norm_fused: ZERO_RESID starts the residual at the partials (S_PREV 1)"
#endif
#define WG 256
#define SG 16
#define FOLD_CHUNK ((K + FOLD_G - 1) / FOLD_G)
#define PER ((K + WG - 1) / WG)   /* elements a lane folds */
#if FOLD_CHUNK > WG
#error "pf_norm_fused: a fold group wider than the work-group (pf_res_fold's lanes would add twice)"
#endif
#ifndef NORM_QUANT
#define NORM_QUANT 0
#endif
#ifndef KOL_NORM
#define KOL_NORM 0
#endif
#ifndef KOL_EPS
#define KOL_EPS 1e-6f
#endif
#ifndef SANDWICH
#define SANDWICH 0
#endif
#ifndef NORM_F32
#define NORM_F32 0
#endif
#ifndef NORM_X
#define NORM_X 0
#endif
#if NORM_F32 && (!NORM_QUANT || KOL_NORM || SANDWICH)
#error "pf_norm_fused: NORM_F32 is pf_res_norm_quant's and pf_norm_finish_quant's, on the plain norm"
#endif
#if NORM_X && !NORM_F32
#error "pf_norm_fused: NORM_X writes the bf16 rows beside the fp32 form's int8 rows (NORM_F32)"
#endif
#if defined(RQ_DUMP) && !NORM_F32
#error "pf_norm_fused: RQ_DUMP dumps the fp32 form's values (NORM_F32)"
#endif
#if NORM_F32
#pragma OPENCL FP_CONTRACT OFF
#endif
#if KOL_NORM && !(NORM_QUANT || SANDWICH)
#error "pf_norm_fused: KOL_NORM is built only for NORM_QUANT and SANDWICH"
#endif
#if SANDWICH && !(KOL_NORM && S_PREV == 1)
#error "pf_norm_fused: SANDWICH folds a sub-block's output (S_PREV 1) into Kolibri's norm (KOL_NORM)"
#endif
#if defined(MTP_FRONT) && S_PREV != 0
#error "pf_norm_fused: MTP_FRONT norms rows as they are (S_PREV 0)"
#endif

#include "bf16.h"

// Step 2: the FOLD_G group sums of the squares in sq, sub-group sg of nsg taking groups sg, sg + nsg, ...
__attribute__((always_inline)) inline void fold_group_sums(__local const float* sq, __local float* gs, uint sg,
                                                           uint lane, uint nsg) {
  for (uint g = sg; g < FOLD_G; g += nsg) {
    const uint k0 = g * FOLD_CHUNK;
    const uint n = min((uint)FOLD_CHUNK, (uint)K - k0);
    float a[8];
#pragma unroll
    for (uint t = 0; t < 8; ++t) {   // stride 128
      const uint i = lane + SG * t;
      const float lo = i < n ? sq[k0 + i] : 0.0f;
      const float hi = i + 128 < n ? sq[k0 + i + 128] : 0.0f;
      a[t] = lo + hi;
    }
    float b[4];
#pragma unroll
    for (uint t = 0; t < 4; ++t) b[t] = a[t] + a[t + 4];   // stride 64
    const float c0 = b[0] + b[2], c1 = b[1] + b[3];        // stride 32
    float d = c0 + c1;                                     // stride 16
    d = d + intel_sub_group_shuffle(d, (lane + 8) & 15);   // 8 (lanes < 8 matter)
    d = d + intel_sub_group_shuffle(d, (lane + 4) & 15);   // 4
    d = d + intel_sub_group_shuffle(d, (lane + 2) & 15);   // 2
    d = d + intel_sub_group_shuffle(d, (lane + 1) & 15);   // 1
    if (lane == 0) gs[g] = d;
  }
}

#if NORM_QUANT || SANDWICH
// pf_res_norm_quant: the int8 prompt pass's norm whose only reader is an int8 linear (the post-attention norm before
// gate||up) - the rows go straight into pf_had.h's rotation and quantisation, the int8 words and scale pf_quant_had
// makes of the bf16 rows pf_res_norm writes; x is not written. Grid (1, M), NBLK HAD_SG sub-groups a row: sub-group
// (b, s) holds j = s NQ_J + i of 1024-block b, lane l element 16 j + l in v[i] (pf_quant_had's layout at HAD_SG 1)
// for the fold and the norm alike. The group sums are fold_group_sums' tree over the same squares, evaluated in the
// registers that hold them: group g's FOLD_CHUNK elements are GJ j values of one sub-group, its tree's pair (i,
// i + 128) the j values t and t + 8, the strides 64 .. 16 the register pairs below and 8 .. 1 the same shuffles.
// xq [M][K] int8, xs [M], sgn the rotation's signs over K.
// HAD_SG (default 1): sub-groups a 1024-block - more lanes a row, a shorter walk a row at low row counts; the
// rotation's last stages through SLM (pf_had.h's pf_had_quant_split).
#if K % 1024 != 0
#error "pf_norm_fused: NORM_QUANT rotates whole 1024-blocks (SANDWICH holds the same layout)"
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define NBLK (K / 1024)
#ifndef HAD_SG
#define HAD_SG 1
#endif
#define NQ_J (64u / HAD_SG)          /* j values a lane holds */
#define GJ (FOLD_CHUNK / 16)         /* j values a fold group spans */
#if FOLD_CHUNK != 128 && FOLD_CHUNK != 256
#error "pf_norm_fused: NORM_QUANT's group tree is built for fold groups of 128 or 256 elements"
#endif
#if (64 / HAD_SG) % (FOLD_CHUNK / 16) != 0
#error "pf_norm_fused: a fold group wider than a sub-group's j values"
#endif
#if NORM_QUANT
#include "prefill/pf_had.h"
#endif
#define NQ_WG (SG * NBLK * HAD_SG)

// The fold groups a sub-group holds, each fold_group_sums' tree over the squares fma(x, x, 0.0f) of its values
// v[GJ i ..], into gs[g0 + i]
#define SQ(x) fma((x), (x), 0.f)
__attribute__((always_inline)) inline void group_sums_reg(__private const float* v, __local float* gs, uint g0,
                                                          uint lane) {
#pragma unroll
  for (uint i = 0; i < NQ_J / GJ; ++i) {
    float a[8];
#pragma unroll
    for (uint t = 0; t < 8; ++t)   // stride 128
#if GJ == 16
      a[t] = SQ(v[GJ * i + t]) + SQ(v[GJ * i + 8 + t]);
#else
      a[t] = SQ(v[GJ * i + t]) + 0.0f;
#endif
    float b[4];
#pragma unroll
    for (uint t = 0; t < 4; ++t) b[t] = a[t] + a[t + 4];   // stride 64
    const float c0 = b[0] + b[2], c1 = b[1] + b[3];        // stride 32
    float d = c0 + c1;                                     // stride 16
    d = d + intel_sub_group_shuffle(d, (lane + 8) & 15);   // 8 (lanes < 8 matter)
    d = d + intel_sub_group_shuffle(d, (lane + 4) & 15);   // 4
    d = d + intel_sub_group_shuffle(d, (lane + 2) & 15);   // 2
    d = d + intel_sub_group_shuffle(d, (lane + 1) & 15);   // 1
    if (lane == 0) gs[g0 + i] = d;
  }
}
#if NORM_QUANT
// The fp32 forms' extra arguments and the row's pointers passed on to norm_had_quant
#if NORM_X
#define NQ_X_ARG , __global ushort* restrict x
#define NQ_X_ROW , x + (size_t)m * K
#else
#define NQ_X_ARG
#define NQ_X_ROW
#endif
#ifdef RQ_DUMP
#define NQ_DUMP_ARG , __global float* restrict dump
#define NQ_DUMP_ROW , dump + (size_t)m * K
#else
#define NQ_DUMP_ARG
#define NQ_DUMP_ROW
#endif
// pf_norm_finish's arithmetic over the sub-group's values v (the row's sum of squares `total`; e0 the sub-group's
// first element), each normed value times its sign, then the rotation and quantisation into the row's xq / xs.
// NORM_F32: the normed value is not rounded to bf16 first; NORM_X: its bf16 word into the row's x.
__attribute__((always_inline)) inline void norm_had_quant(__private float* v, float total, uint e0,
                                                          __global const float* restrict norm_w,
                                                          __global const float* restrict sgn, __local float* red,
                                                          __local float* xch, __global char* restrict xq,
                                                          __global float* restrict xs NQ_X_ARG NQ_DUMP_ARG) {
#if KOL_NORM
  const float rstd = 1.0f / sqrt(total / (float)K + KOL_EPS);
#else
  const float mean = total / (float)K;
  const float rstd = 1.0f / sqrt(mean + 1e-6f);
#endif
#pragma unroll
  for (uint r = 0; r < NQ_J / 8u; ++r) {
    const float8 w8 = as_float8(intel_sub_group_block_read8((__global const uint*)(norm_w + e0 + r * 128u)));
    const float8 s8 = as_float8(intel_sub_group_block_read8((__global const uint*)(sgn + e0 + r * 128u)));
    const float wv[8] = {w8.s0, w8.s1, w8.s2, w8.s3, w8.s4, w8.s5, w8.s6, w8.s7};
    const float sv[8] = {s8.s0, s8.s1, s8.s2, s8.s3, s8.s4, s8.s5, s8.s6, s8.s7};
#if NORM_F32
    float f[8];
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      f[q] = v[8u * r + q] * rstd * wv[q];
      v[8u * r + q] = f[q] * sv[q];
    }
#if NORM_X
    intel_sub_group_block_write_us8(x + e0 + r * 128u,
                                    (ushort8)(rne_bf16(f[0]), rne_bf16(f[1]), rne_bf16(f[2]), rne_bf16(f[3]),
                                              rne_bf16(f[4]), rne_bf16(f[5]), rne_bf16(f[6]), rne_bf16(f[7])));
#endif
#ifdef RQ_DUMP
    intel_sub_group_block_write8((__global uint*)(dump + e0 + r * 128u),
                                 as_uint8((float8)(f[0], f[1], f[2], f[3], f[4], f[5], f[6], f[7])));
#endif
#else
#pragma unroll
    for (uint q = 0; q < 8u; ++q)
#if KOL_NORM
      v[8u * r + q] = bf16f(rne_bf16(bf16f(rne_bf16(v[8u * r + q] * rstd)) * wv[q])) * sv[q];
#else
      v[8u * r + q] = bf16f(rne_bf16(v[8u * r + q] * rstd * wv[q])) * sv[q];
#endif
#endif  // NORM_F32
  }
#if HAD_SG > 1
  pf_had_quant_split(v, red, xch, xq, xs);
#else
  pf_had_quant(v, red, xq, xs);
#endif
}
#else
// Kolibri's norm over the sub-group's values v (the row's sum of squares `total`), its bf16 rows into the row's x
__attribute__((always_inline)) inline void norm_x_bf16(__private const float* v, float total, uint e0,
                                                       __global const float* restrict norm_w,
                                                       __global ushort* restrict x) {
  const float rstd = 1.0f / sqrt(total / (float)K + KOL_EPS);
#pragma unroll
  for (uint r = 0; r < NQ_J / 8u; ++r) {
    const float8 w8 = as_float8(intel_sub_group_block_read8((__global const uint*)(norm_w + e0 + r * 128u)));
    const float wv[8] = {w8.s0, w8.s1, w8.s2, w8.s3, w8.s4, w8.s5, w8.s6, w8.s7};
    ushort xb[8];
#pragma unroll
    for (uint q = 0; q < 8u; ++q) xb[q] = rne_bf16(bf16f(rne_bf16(v[8u * r + q] * rstd)) * wv[q]);
    intel_sub_group_block_write_us8(x + e0 + r * 128u,
                                    (ushort8)(xb[0], xb[1], xb[2], xb[3], xb[4], xb[5], xb[6], xb[7]));
  }
}
#endif  // NORM_QUANT
// The row's sum of squares: the group sums in ascending g from 0.0f
__attribute__((always_inline)) inline float group_total(__local const float* gs) {
  float total = 0.f;
  for (uint g = 0; g < FOLD_G; ++g) total += gs[g];
  return total;
}
#if NORM_QUANT && HAD_SG > 1
#define NQ_XCH __local float xch[K];
#else
#define NQ_XCH __local float* xch = 0;
#endif
#if SANDWICH
// pf_sandwich_norm_quant: LFM3's sandwich (the sub-block's partials -> a, its post norm added to the residual) and the
// next norm, rotated and quantised, a row a work-group (grid (1, M), the layout above). The two group-sum trees are
// pf_res_fold's over a² and kol_post_add's over the new residual's squares (one element a lane of its 256 at
// FOLD_CHUNK 128: the same pairs as fold_group_sums).
__attribute__((reqd_work_group_size(NQ_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef PART_BF16
#define PART_T ushort
#else
#define PART_T float
#endif
#if NORM_QUANT
__kernel void pf_sandwich_norm_quant(__global const PART_T* restrict partials,
                                     __global ushort* restrict resid,
                                     __global const float* restrict post_w,
                                     __global const float* restrict norm_w,
                                     __global const float* restrict sgn,
                                     __global char* restrict xq, __global float* restrict xs) {
#else
__kernel void pf_sandwich_norm(__global const PART_T* restrict partials,
                               __global ushort* restrict resid,
                               __global const float* restrict post_w,
                               __global const float* restrict norm_w,
                               __global ushort* restrict x) {
#endif
  const uint m = get_group_id(1);
  const uint sgi = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint e0 = (sgi / HAD_SG) * 1024u + (sgi % HAD_SG) * NQ_J * 16u, g0 = e0 / FOLD_CHUNK;
  __local float gs_a[FOLD_G], gs[FOLD_G];
#if NORM_QUANT
  __local float red[NBLK * HAD_SG];
  NQ_XCH
#endif
  __global ushort* rp = resid + (size_t)m * K + e0;
  float v[NQ_J];
#pragma unroll
  for (uint r = 0; r < NQ_J / 8u; ++r) {
#ifdef PART_BF16
    const ushort8 p8 = intel_sub_group_block_read_us8(partials + (size_t)m * K + e0 + r * 128u);
    const ushort pv[8] = {p8.s0, p8.s1, p8.s2, p8.s3, p8.s4, p8.s5, p8.s6, p8.s7};
#pragma unroll
    for (uint q = 0; q < 8u; ++q) v[8u * r + q] = bf16f(pv[q]);
#else
    const float8 p8 =
        as_float8(intel_sub_group_block_read8((__global const uint*)(partials + (size_t)m * K + e0 + r * 128u)));
    const float pv[8] = {p8.s0, p8.s1, p8.s2, p8.s3, p8.s4, p8.s5, p8.s6, p8.s7};
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      float acc = 0.f;
      acc += pv[q];
      const float a = bf16f(rne_bf16(acc));
      v[8u * r + q] = a;
    }
#endif
  }
  group_sums_reg(v, gs_a, g0, lane);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rstd_a = 1.0f / sqrt(group_total(gs_a) / (float)K + KOL_EPS);
#pragma unroll
  for (uint r = 0; r < NQ_J / 8u; ++r) {
    const ushort8 u8 = intel_sub_group_block_read_us8(rp + r * 128u);
    ushort rb[8] = {u8.s0, u8.s1, u8.s2, u8.s3, u8.s4, u8.s5, u8.s6, u8.s7};
    const float8 w8 = as_float8(intel_sub_group_block_read8((__global const uint*)(post_w + e0 + r * 128u)));
    const float wv[8] = {w8.s0, w8.s1, w8.s2, w8.s3, w8.s4, w8.s5, w8.s6, w8.s7};
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      const ushort n = rne_bf16(bf16f(rne_bf16(v[8u * r + q] * rstd_a)) * wv[q]);
      rb[q] = rne_bf16(bf16f(rb[q]) + bf16f(n));
      const float x = bf16f(rb[q]);
      v[8u * r + q] = x;
    }
    intel_sub_group_block_write_us8(rp + r * 128u,
                                    (ushort8)(rb[0], rb[1], rb[2], rb[3], rb[4], rb[5], rb[6], rb[7]));
  }
  group_sums_reg(v, gs, g0, lane);
  barrier(CLK_LOCAL_MEM_FENCE);
#if NORM_QUANT
  norm_had_quant(v, group_total(gs), e0, norm_w, sgn, red, xch, xq + (size_t)m * K, xs + m);
#else
  norm_x_bf16(v, group_total(gs), e0, norm_w, x + (size_t)m * K);
#endif
}
#elif NORM_QUANT
__attribute__((reqd_work_group_size(NQ_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_res_norm_quant(__global const float* restrict partials,
                                __global ushort* restrict resid,
                                __global const float* restrict norm_w,
                                __global const float* restrict sgn,
                                __global char* restrict xq, __global float* restrict xs NQ_X_ARG, uint m_count
                                NQ_DUMP_ARG) {
  const uint m = get_group_id(1);
  const uint sgi = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint e0 = (sgi / HAD_SG) * 1024u + (sgi % HAD_SG) * NQ_J * 16u;
  __local float gs[FOLD_G];
  __local float red[NBLK * HAD_SG];
  NQ_XCH
  __global ushort* rp = resid + (size_t)m * K + e0;
  float v[NQ_J];
#pragma unroll
  for (uint r = 0; r < NQ_J / 8u; ++r) {
    const ushort8 u8 = intel_sub_group_block_read_us8(rp + r * 128u);
    ushort rb[8] = {u8.s0, u8.s1, u8.s2, u8.s3, u8.s4, u8.s5, u8.s6, u8.s7};
#if S_PREV == 1
    const float8 p8 =
        as_float8(intel_sub_group_block_read8((__global const uint*)(partials + (size_t)m * K + e0 + r * 128u)));
    const float pv[8] = {p8.s0, p8.s1, p8.s2, p8.s3, p8.s4, p8.s5, p8.s6, p8.s7};
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      float acc = 0.f;
      acc += pv[q];
      rb[q] = rne_bf16(bf16f(rb[q]) + bf16f(rne_bf16(acc)));
    }
    intel_sub_group_block_write_us8(rp + r * 128u,
                                    (ushort8)(rb[0], rb[1], rb[2], rb[3], rb[4], rb[5], rb[6], rb[7]));
#endif
#pragma unroll
    for (uint q = 0; q < 8u; ++q) {
      const float x = bf16f(rb[q]);
      v[8u * r + q] = x;
    }
  }
  group_sums_reg(v, gs, e0 / FOLD_CHUNK, lane);
  barrier(CLK_LOCAL_MEM_FENCE);
  norm_had_quant(v, group_total(gs), e0, norm_w, sgn, red, xch, xq + (size_t)m * K, xs + m NQ_X_ROW NQ_DUMP_ROW);
}
#endif  // SANDWICH

#if NORM_QUANT
// pf_norm_finish_quant: pf_norm_finish's norm over the group sums a fold launch wrote (sumsq [FOLD_G][m_count], the
// tp card's pf_tp_res_fold), ending in the same rotation and quantisation - the tp unit's norm before gate||up. Grid
// (1, M), the layout above; bitwise pf_norm_finish then pf_quant_had.
__attribute__((reqd_work_group_size(NQ_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_norm_finish_quant(__global const float* restrict sumsq,
                                   __global const ushort* restrict resid,
                                   __global const float* restrict norm_w,
                                   __global const float* restrict sgn,
                                   __global char* restrict xq, __global float* restrict xs NQ_X_ARG,
                                   uint m_count NQ_DUMP_ARG) {
  const uint m = get_group_id(1);
  const uint sgi = get_sub_group_id();
  const uint e0 = (sgi / HAD_SG) * 1024u + (sgi % HAD_SG) * NQ_J * 16u;
  __local float red[NBLK * HAD_SG];
  NQ_XCH
  float total = 0.f;
  for (uint g = 0; g < FOLD_G; ++g) total += sumsq[(size_t)g * m_count + m];
  __global const ushort* rp = resid + (size_t)m * K + e0;
  float v[NQ_J];
#pragma unroll
  for (uint r = 0; r < NQ_J / 8u; ++r) {
    const ushort8 u8 = intel_sub_group_block_read_us8(rp + r * 128u);
    const ushort rb[8] = {u8.s0, u8.s1, u8.s2, u8.s3, u8.s4, u8.s5, u8.s6, u8.s7};
#pragma unroll
    for (uint q = 0; q < 8u; ++q) v[8u * r + q] = bf16f(rb[q]);
  }
  norm_had_quant(v, total, e0, norm_w, sgn, red, xch, xq + (size_t)m * K, xs + m NQ_X_ROW NQ_DUMP_ROW);
}
#endif  // NORM_QUANT
#else
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef MTP_FRONT
__kernel void pf_mtp_front(__global const uint* restrict ids,
                           __global const ushort* restrict embed,
                           __global const ushort* restrict hid,
                           __global const float* restrict w_e,
                           __global const float* restrict w_h,
                           __global ushort* restrict x_out, uint m_count) {
#else
__kernel void pf_res_norm(__global const float* restrict partials,
                          __global ushort* restrict resid,
                          __global const float* restrict norm_w,
                          __global ushort* restrict x_out, uint m_count) {
#endif
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sg = lid / SG, lane = lid % SG;
  __local float sq[K];
  __local float gs[FOLD_G];
#ifdef MTP_FRONT
  const uint z = get_group_id(2);
  __global const ushort* rp = z == 0 ? embed + (size_t)ids[m] * K : hid + (size_t)m * K;
  __global const float* restrict norm_w = z == 0 ? w_e : w_h;
#else
  __global ushort* rp = resid + (size_t)m * K;
#endif

  ushort rb[PER];
#pragma unroll
  for (uint i = 0; i < PER; ++i) {
    const uint k = lid + i * WG;
    if (k < K) {
#if S_PREV == 0
      const ushort r_b = rp[k];
#else
      float acc = 0.f;
      acc += partials[(size_t)m * K + k];
#if ZERO_RESID
      const ushort r_b = rne_bf16(acc);
#else
      const ushort r_b = rne_bf16(bf16f(rp[k]) + bf16f(rne_bf16(acc)));
#endif
      rp[k] = r_b;
#endif
      rb[i] = r_b;
      const float v = bf16f(r_b);
      sq[k] = fma(v, v, 0.f);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  fold_group_sums(sq, gs, sg, lane, WG / SG);
  barrier(CLK_LOCAL_MEM_FENCE);

  float total = 0.f;
  for (uint g = 0; g < FOLD_G; ++g) total += gs[g];
  const float mean = total / (float)K;
  const float rstd = 1.0f / sqrt(mean + 1e-6f);
#pragma unroll
  for (uint i = 0; i < PER; ++i) {
    const uint k = lid + i * WG;
#ifdef MTP_FRONT
    if (k < K) x_out[(size_t)m * 2 * K + z * K + k] = rne_bf16(bf16f(rb[i]) * rstd * norm_w[k]);
#else
    if (k < K) x_out[(size_t)m * K + k] = rne_bf16(bf16f(rb[i]) * rstd * norm_w[k]);
#endif
  }
}
#endif  // NORM_QUANT || SANDWICH
