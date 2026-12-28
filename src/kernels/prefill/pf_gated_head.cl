// pf_gated_head.cl -- `Qwen3_5RMSNormGated` over one GDN v-head at runtime `M`
// and S = 1. Grid (48 v-heads, M), work-group 128, so lane `i` owns channel `i`
// and the variance tree is exactly the 128 lanes.
//
// `src/kernels/prep.cl:355-385` at runtime `M`: `uint m_count` is the last
// argument and the `z` load's stride. All five RNE points
// (`o_b`, `z_b`, `n_b`, `t_b`, the final product), the 128-lane variance tree,
// `1.0f / sqrt(var + 1e-6f)` and the `silu` factor LAST are the numerics
// contract -- `tests/prefill/pf_attn_test.cc` holds the M = 1
// output bit-identical to `prep_gated_head_M1`, which is only available because
// this is the same text.
//
// Decode's `GATED_S` is 1 too (qkv||z runs unsplit, model::Qwen35's table): this
// file differs from `prep_gated_head_M<M>` only in the runtime `M`.
//
//   o_b = rne_bf16(gdn_o[m][h][i])                    (recurrence output -> bf16)
//   z_b = rne_bf16(qkvz_partials[m][Z_OFF + h.128 + i])
//   var = mean_i(f32(o_b)^2)                          (128 -> 64 -> ... -> 1)
//   n_b = rne_bf16(f32(o_b) . (1 / sqrt(var + 1e-6)))
//   t_b = rne_bf16(f32(gated_w[i]) . f32(n_b))        (plain w, NO +1)
//   x_out[m][h.128+i] = rne_bf16(f32(t_b) . silu_f32(f32(z_b)))

#define GATED_S 1
#if GATED_S != 1
#error "pf_gated_head: the prefill path folds ONE slice"
#endif
// Unset GDN_K_HEADS / GDN_V_HEADS: Qwen3.8's. Another
// model's heads (prep.cl's prep_gated_head pair), named `_GK<k>V<v>`.
#ifndef GDN_V_HEADS
#define GATED_HEADS 48
#define HEAD_DIM 128
#define QKVZ_N 16384
#define Z_OFF 10240
#else
#ifndef GDN_K_HEADS
#error "pf_gated_head: GDN_V_HEADS needs GDN_K_HEADS"
#endif
#define GATED_HEADS GDN_V_HEADS
#define HEAD_DIM 128
#define Z_OFF ((2 * GDN_K_HEADS + GDN_V_HEADS) * HEAD_DIM)   /* the conv channels */
#define QKVZ_N (Z_OFF + GDN_V_HEADS * HEAD_DIM)
#endif
#define GATED_OUT_N (GATED_HEADS * HEAD_DIM)
#define WG_GATED 128

#include "bf16.h"

inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }

// Qwen3.8-Flash-Next's gated norm multiplies by sigmoid(z) (`output_gate_type: sigmoid`) where Qwen3.5 /
// Qwen3.8 multiply by silu(z): -DGDN_GATE_SIGMOID=1 builds pf_gated_head_SIG with the sigmoid as
// 1 / (1 + exp_torch(-z)) (Sleef's expf u10 step for step - prep.cl's _SIG twin; the host twin is
// tests/kernels/qwen4exp_ref.h gated_head_sig) and FP_CONTRACT off from here on in that binary only. Unset,
// GATED_ACT(z) is `silu_f32(z)`.
#ifdef GDN_GATE_SIGMOID
#pragma OPENCL FP_CONTRACT OFF
inline float exp_torch(float d) {
  const int q = convert_int_rte(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  const float qf = (float)q;
  float s = fma(qf, -0.693145751953125f, d);
  s = fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fma(u, s, 0.00139304355252534151077271f);
  u = fma(u, s, 0.00833336077630519866943359f);
  u = fma(u, s, 0.0416664853692054748535156f);
  u = fma(u, s, 0.166666671633720397949219f);
  u = fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  u = u * as_float((uint)((q >> 1) + 127) << 23);
  return u * as_float((uint)((q - (q >> 1)) + 127) << 23);
}
#define GATED_ACT(z) (1.0f / (1.0f + exp_torch(-(z))))
#else
#define GATED_ACT(z) silu_f32(z)
#endif

__attribute__((reqd_work_group_size(WG_GATED, 1, 1)))
__kernel void pf_gated_head(__global const float* restrict qkvz_partials,
                            __global const float* restrict gdn_o,
                            __global const ushort* restrict gated_w,
                            __global ushort* restrict x_out, uint m_count) {
  const uint h = get_group_id(0);
  const uint m = get_group_id(1);
  const uint i = get_local_id(0);
  __local float red[HEAD_DIM];

  const ushort o_b = rne_bf16(gdn_o[((size_t)m * GATED_HEADS + h) * HEAD_DIM + i]);
  float za = 0.f;
  for (uint s = 0; s < GATED_S; ++s)
    za += qkvz_partials[((size_t)s * m_count + m) * QKVZ_N + Z_OFF + h * HEAD_DIM + i];
  const ushort z_b = rne_bf16(za);

  const float o_f = bf16f(o_b);
  red[i] = o_f * o_f;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = WG_GATED / 2; stride > 0; stride >>= 1) {
    if (i < stride) red[i] += red[i + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float var = red[0] / (float)HEAD_DIM;
  const float rstd = 1.0f / sqrt(var + 1e-6f);

  const ushort n_b = rne_bf16(o_f * rstd);
  const ushort t_b = rne_bf16(bf16f(gated_w[i]) * bf16f(n_b));
  x_out[(size_t)m * GATED_OUT_N + h * HEAD_DIM + i] =
      rne_bf16(bf16f(t_b) * GATED_ACT(bf16f(z_b)));
}

#if HEAD_SG
// pf_gated_head_sg: the same per-(position, head) arithmetic with one sub-group a (position, head) instead of a
// 128-lane work-group: lane l holds channels l + 16 u (u 0..7), and the variance tree takes pf_gated_head's pairs
// in the same order - strides 64, 32, 16 in registers, 8 .. 1 by shuffles (pf_gdn_front.cl's l2norm form) - so
// no barrier is left. Grid (heads / HEAD_SG_N, M), work-group HEAD_SG_N sub-groups.
#pragma OPENCL FP_CONTRACT OFF
#define HEAD_SG_N 8
#if GATED_HEADS % HEAD_SG_N != 0
#error "pf_gated_head_sg: whole work-groups of heads"
#endif
// QKVZ_BF16 1: z arrives as the bf16 word z_b rounds it to (pf_gemm's C_BF16); `0.f +` still maps a -0 to +0.
#ifndef QKVZ_BF16
#define QKVZ_BF16 0
#endif
#if QKVZ_BF16
#define QKVZ_T ushort
#define QKVZ_F(v) bf16f(v)
#else
#define QKVZ_T float
#define QKVZ_F(v) v
#endif
// HAD_F32 1: pf_gated_head_had's rotation starts from the fp32 product f32(t_b) x act(z), without its bf16 rounding
// (o_b, z_b, n_b and t_b rounded as ever; prefill/pf_rotq.h, tests/kernels/rotq_ref.h's dense_row of that product) -
// gated_head_sg_words returns the product, and pf_gated_head_sg (bf16 words) is not in the binary.
// RQ_DUMP (test builds, with HAD_F32): a last argument `dump`, fp32 [M][GATED_OUT_N], that product.
#ifndef HAD_F32
#define HAD_F32 0
#endif
#if defined(RQ_DUMP) && !HAD_F32
#error "pf_gated_head: RQ_DUMP dumps the fp32 form's values (HAD_F32)"
#endif
#if HAD_F32
#define HEAD_W_T float
#define HEAD_W(v) (v)
#define HEAD_WF(w) (w)
#else
#define HEAD_W_T ushort
#define HEAD_W(v) rne_bf16(v)
#define HEAD_WF(w) bf16f(w)
#endif
// Lane l's eight output words of position m, head h: channels l + 16 u in w[u].
__attribute__((always_inline)) inline void gated_head_sg_words(__global const QKVZ_T* restrict qkvz_partials,
                                                               __global const float* restrict gdn_o,
                                                               __global const ushort* restrict gated_w, uint m,
                                                               uint h, uint l, __private HEAD_W_T* w) {
  // sub-group block reads: lane l's value u is element l + 16 u of the head's 128
  const size_t ob = ((size_t)m * GATED_HEADS + h) * HEAD_DIM;
  const size_t zb = (size_t)m * QKVZ_N + Z_OFF + h * HEAD_DIM;
#if HEAD_OBF16
  const ushort8 o8 = intel_sub_group_block_read_us8((__global const ushort*)gdn_o + ob);   // the scan wrote o_b itself
#else
  const float8 o8 = as_float8(intel_sub_group_block_read8((__global const uint*)(gdn_o + ob)));
#endif
#if QKVZ_BF16
  const ushort8 z8 = intel_sub_group_block_read_us8(qkvz_partials + zb);
#else
  const float8 z8 = as_float8(intel_sub_group_block_read8((__global const uint*)(qkvz_partials + zb)));
#endif
  const ushort8 g8 = intel_sub_group_block_read_us8(gated_w);
  const ushort gw[8] = {g8.s0, g8.s1, g8.s2, g8.s3, g8.s4, g8.s5, g8.s6, g8.s7};
#if HEAD_OBF16
  const ushort ov[8] = {o8.s0, o8.s1, o8.s2, o8.s3, o8.s4, o8.s5, o8.s6, o8.s7};
#else
  const float ov[8] = {o8.s0, o8.s1, o8.s2, o8.s3, o8.s4, o8.s5, o8.s6, o8.s7};
#endif
  const QKVZ_T zv[8] = {z8.s0, z8.s1, z8.s2, z8.s3, z8.s4, z8.s5, z8.s6, z8.s7};
  float of[8], sq[8], zf[8];
#pragma unroll
  for (uint u = 0; u < 8; ++u) {
#if HEAD_OBF16
    of[u] = bf16f(ov[u]);
#else
    of[u] = bf16f(rne_bf16(ov[u]));
#endif
    float za = 0.f;
    za += QKVZ_F(zv[u]);
    zf[u] = bf16f(rne_bf16(za));
    sq[u] = of[u] * of[u];
  }
  float a[4];
#pragma unroll
  for (uint u = 0; u < 4; ++u) a[u] = sq[u] + sq[u + 4];   // stride 64
  const float b0 = a[0] + a[2], b1 = a[1] + a[3];          // stride 32
  float d = b0 + b1;                                       // stride 16
  d = d + intel_sub_group_shuffle(d, (l + 8) & 15);        // 8
  d = d + intel_sub_group_shuffle(d, (l + 4) & 15);        // 4
  d = d + intel_sub_group_shuffle(d, (l + 2) & 15);        // 2
  d = d + intel_sub_group_shuffle(d, (l + 1) & 15);        // 1
  const float var = sub_group_broadcast(d, 0) / (float)HEAD_DIM;
  const float rstd = 1.0f / sqrt(var + 1e-6f);
#pragma unroll
  for (uint u = 0; u < 8; ++u) {
    const ushort n_b = rne_bf16(of[u] * rstd);
    const ushort t_b = rne_bf16(bf16f(gw[u]) * bf16f(n_b));
    w[u] = HEAD_W(bf16f(t_b) * GATED_ACT(zf[u]));
  }
}
#if !HAD_F32
__attribute__((reqd_work_group_size(16 * HEAD_SG_N, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gated_head_sg(__global const QKVZ_T* restrict qkvz_partials,
                               __global const float* restrict gdn_o,
                               __global const ushort* restrict gated_w,
                               __global ushort* restrict x_out, uint m_count) {
  const uint h = get_group_id(0) * HEAD_SG_N + get_sub_group_id();
  const uint m = get_group_id(1);
  const uint l = get_sub_group_local_id();
  ushort w[8];
  gated_head_sg_words(qkvz_partials, gdn_o, gated_w, m, h, l, w);
#pragma unroll
  for (uint u = 0; u < 8; ++u) x_out[(size_t)m * GATED_OUT_N + h * HEAD_DIM + l + 16 * u] = w[u];
}
#endif  // !HAD_F32

// pf_gated_head_had: the int8 prompt pass's head - each position's words go straight into pf_had.h's rotation and
// quantisation (pf_int8.cl's pf_quant_had over the row pf_gated_head_sg writes, the same int8 words and scale), not
// to x_out. Grid (1, M), work-group GATED_HEADS / 8 sub-groups: sub-group b holds 1024-block b, its heads 8 b .. 8 b + 7
// one after another (head 8 b + i's channel 16 u + l is the block's element 16 (8 i + u) + l, pf_quant_had's v[8 i + u]).
// xq [M][GATED_OUT_N] int8, xs [M] (the int8 linear's activations), sgn the rotation's signs over GATED_OUT_N.
#define NBLK (GATED_HEADS / 8)
#include "prefill/pf_had.h"
__attribute__((reqd_work_group_size(16 * NBLK, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gated_head_had(__global const QKVZ_T* restrict qkvz_partials,
                                __global const float* restrict gdn_o,
                                __global const ushort* restrict gated_w,
                                __global const float* restrict sgn, __global char* restrict xq,
                                __global float* restrict xs
#ifdef RQ_DUMP
                                , __global float* restrict dump
#endif
                                ) {
  const uint m = get_group_id(1);
  const uint b = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  __local float red[NBLK];
  float v[64];
#pragma unroll
  for (uint i = 0; i < 8u; ++i) {
    HEAD_W_T w[8];
    gated_head_sg_words(qkvz_partials, gdn_o, gated_w, m, 8u * b + i, l, w);
#ifdef RQ_DUMP
    intel_sub_group_block_write8((__global uint*)(dump + (size_t)m * GATED_OUT_N + b * 1024u + i * 128u),
                                 as_uint8((float8)(w[0], w[1], w[2], w[3], w[4], w[5], w[6], w[7])));
#endif
    const float8 sg = as_float8(intel_sub_group_block_read8((__global const uint*)(sgn + b * 1024u + i * 128u)));
    v[8u * i + 0u] = HEAD_WF(w[0]) * sg.s0; v[8u * i + 1u] = HEAD_WF(w[1]) * sg.s1;
    v[8u * i + 2u] = HEAD_WF(w[2]) * sg.s2; v[8u * i + 3u] = HEAD_WF(w[3]) * sg.s3;
    v[8u * i + 4u] = HEAD_WF(w[4]) * sg.s4; v[8u * i + 5u] = HEAD_WF(w[5]) * sg.s5;
    v[8u * i + 6u] = HEAD_WF(w[6]) * sg.s6; v[8u * i + 7u] = HEAD_WF(w[7]) * sg.s7;
  }
  pf_had_quant(v, red, xq + (size_t)m * GATED_OUT_N, xs + m);
}
#endif
