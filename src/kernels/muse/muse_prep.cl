// muse_prep.cl - Muse Glimmer 1.5's kernels between the GEMVs (the qat recipe of tools/oracle/muse_ref.py, op for op;
// tests/kernels/muse_prep_test.cc repeats every chain on the host - edit the two together). Grid dimension 1 is the
// row m of M; a linear's split-K partials are gemv.cl's fp32 [nslices][M][N] (PART_BF16=0, decode), summed in slice
// order and rounded to bf16 once, or pf_gemm_T0_B16's bf16 [M][N] (PART_BF16=1, prefill).
//
//   muse_embed(ids, codes, scale, offset, h)              grid (1, M), WG 512   row m's int4 embedding row, the
//                                                                               weightless norm
//   muse_norm_q(h, gain, xq)                              grid (1, M), WG 512   a centred norm, the int8 activation
//   muse_attn_prep(ctrl, part, ns, rope, q, k, v, g)      grid (68, M), WG 128  q|k|v|g: the head norms, the query
//                                                                               scale, RoPE or the 4-bit K/V
//   muse_gate_q(o, g, xq)                                 grid (1, M), WG 512   o x sigmoid(g), the int8 activation
//   muse_gate_q_tab(o, g, sig_tab, xq)                    grid (1, M), WG 512   muse_gate_q via bf16 sigmoid LUT
//   muse_post_add_q(part, ns, post, h, next, xq)          grid (1, M), WG 512   the post norm, the residual add, the
//                                                                               next norm and its int8 activation
//   muse_post_a(part, ns, a, ss)                          grid (HIDDEN / 256, M), WG 256  decode's post-add phase 1:
//                                                                               slice sum to bf16 a and WG sum of squares
//   muse_post_h(a, ss_a, G, post, h, next, ss_h, mh, mn)  grid (HIDDEN / 256, M), WG 256  phase 2: post norm, residual
//                                                                               add, WG sum of squares and max |h * next|
//   muse_post_norm_q(h, next, ss_h, mh, mn, G, xq)        grid (HIDDEN / 256, M), WG 256  phase 3: next norm and int8
//                                                                               activation from phase 2's reductions
//   muse_swiglu_q(part, ns, xq)                           grid (1, M), WG 512   gate|up's SwiGLU, its int8 activation
//   muse_swiglu_q_tab(part, silu_tab, xq)                 grid (1, M), WG 512   muse_swiglu_q via fp32 SiLU LUT
//   muse_swiglu_h(part, ns, h, amax)                      grid (INTER / 256, M), WG 256   decode's SwiGLU over
//                                                                               many work-groups: h bf16 [M][INTER]
//                                                                               and each work-group's amax [M][G]
//   muse_quant_row(h, amax, G, n, xq)                     grid (n / 256, M), WG 256  the int8 activation of h [M][n]
//                                                                               from the G amaxes (QUANT_ROW's values)
//   muse_head(part, ns, logits)                           grid (VOCAB / 256, M), WG 256   the soft-capped logits
//   muse_dequant(codes, scale, offset, w, K, N)           grid (N / 256, K / 8), WG 256   a linear's bf16 weights
//                                                                               [K][N] for the prompt pass's GEMM
//   muse_kv_widen(kc, vc, kv_so, wk, wv, depth)           grid (ceil(depth/16), KV_HEADS), WG 256  one-pass 4-bit -> bf16
//                                                                               widen of a global layer's K/V cache
//   muse_silu_table(tab) / muse_sig_table(tab)            grid (256, 1), WG 256  one-time 65536-entry LUTs over bf16
//
// KV_PAGED (the KV page in positions, runtime::kKvPage; undefined on every other command line), a global layer's builds:
// the cache is the layer's pool of pages, and muse_attn_prep and muse_kv_widen take the page table as a last argument,
// `pages`: position p of a slot is cache row pages[(slot x CTRL_KV_STRIDE + p) / KV_PAGED] x KV_PAGED + p % KV_PAGED
// (muse_kv_widen: of the request whose part of the table it is given). The values are the flat cache's.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF

#if !defined(HIDDEN) || !defined(INTER) || !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(VOCAB)
#error "muse_prep: HIDDEN, INTER, Q_HEADS, KV_HEADS and VOCAB must be defined"
#endif
#ifndef M
#define M 1
#endif
#ifndef PART_BF16
#define PART_BF16 0
#endif
#ifndef OUT_I8
#define OUT_I8 0
#endif
#ifndef TP_WORLD
#define TP_WORLD 1
#endif
#ifndef RMS_EPS
#define RMS_EPS 1e-5f
#endif
#ifndef POST_EPS
#define POST_EPS 1e-8f
#endif
#ifndef QK_SCALE
#define QK_SCALE 3.87f
#endif
#ifndef MULT
#define MULT 0.19611613513818404f
#endif
#ifndef CAP
#define CAP 20.0f
#endif
#ifndef WINDOW
#define WINDOW 0   /* 0: a global layer (NoPE, 4-bit K/V, the cache by position); else a sliding layer's ring */
#endif
#ifndef RING
#define RING 0
#endif
#if defined(KV_PAGED) && WINDOW != 0
#error "muse_prep KV_PAGED: a global layer's cache"
#endif
#ifdef KV_PAGED
#define PAGES_ARG , __global const uint* restrict pages
#define CACHE_ROW(p) ((size_t)pages[(p) / KV_PAGED] * KV_PAGED + (p) % KV_PAGED)
#else
#define PAGES_ARG
#endif
#define HD 128
#define Q_N (Q_HEADS * HD)
#define KV_N (KV_HEADS * HD)
#define QKVG_N (2 * Q_N + 2 * KV_N)
#define WG 512
// Multi-slot batched decode/verify words in Control::deep_cur (0 on single-slot lists):
//   CTRL_ROW_POS + m   -> position of row m
//   CTRL_ROW_SLOT + m  -> sequence slot of row m
//   CTRL_KV_STRIDE     -> global KV rows per slot (max_len); non-zero activates per-row slot/pos indexing
#ifndef CTRL_ROW_POS
#define CTRL_ROW_POS 64
#endif
#ifndef CTRL_ROW_SLOT
#define CTRL_ROW_SLOT 80
#endif
#ifndef CTRL_KV_STRIDE
#define CTRL_KV_STRIDE 96
#endif

#include "bf16.h"
#if TP_WORLD == 2 && !OUT_I8 && !PART_BF16
#define TP_MROWS 16u
#define FOLD_G (HIDDEN / 256)
#define DATA_WORDS (TP_MROWS * (HIDDEN / 2))
#define J_CHUNKS (FOLD_G * TP_MROWS)
#include "tp_wire.h"
#include "tp_mail.h"
#endif
// Hardware fp32 -> bf16 convert (round to nearest even): 1 instruction, same word as bf16.h for every finite value.
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline float rf(float f) { return bf16f(rne_bf16(f)); }
// fp32 -> fp16 -> fp32, round to nearest even, subnormals kept (common::f32_to_f16_rne).
inline float f16r(float f) {
  half h;
  vstore_half_rte(f, 0, &h);
  return vload_half(0, &h);
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }

// Exact original pairwise tree over WG = 512 (strides 256..32 in SLM, then 16..1 via SIMD32 shuffle_down in sg 0):
// bit-identical to the flat tree with half the barriers. Under OUT_I8=1 (l0-int8 prefill), use a 2-barrier two-level
// sub-group reduction (matching wg_max) to cut RMSNorm barrier overhead from 7 to 2 per reduction.
inline float wg_sum(float v, __local float* t) {
#if OUT_I8
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  v = sub_group_reduce_add(v);
  if (lane == 0u) t[sg] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0u) {
    const float r = sub_group_reduce_add(lane < 16u ? t[lane] : 0.0f);
    if (lane == 0u) t[0] = r;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float res = t[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
#else
  const uint l = get_local_id(0);
  t[l] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = WG / 2; s >= 32; s >>= 1) {
    if (l < s) t[l] += t[l + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (get_sub_group_id() == 0) {
    float r = t[l];
    for (uint d = 16; d > 0; d >>= 1) r += intel_sub_group_shuffle_down(r, r, d);
    if (l == 0) t[0] = r;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float res = t[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
#endif
}
inline float wg_max(float v, __local float* t) {
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (uint d = 16; d > 0; d >>= 1) v = fmax(v, intel_sub_group_shuffle_down(v, v, d));
  if (lane == 0) t[sg] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    float r = lane < 16u ? t[lane] : 0.0f;
    for (uint d = 8; d > 0; d >>= 1) r = fmax(r, intel_sub_group_shuffle_down(r, r, d));
    if (lane == 0) t[0] = r;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float res = t[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  return res;
}

// A linear's output column n of row m: bf16 directly (prefill, PART_BF16=1) or fp32 slices summed in order (decode).
#if PART_BF16
#define PART_T ushort
inline float lin_out(__global const ushort* part, uint ns, uint N, uint m, uint n) {
  (void)ns;
  return bf16f(part[(size_t)m * N + n]);
}
#else
#define PART_T float
inline float lin_out(__global const float* part, uint ns, uint N, uint m, uint n) {
  float a = 0.0f;
  for (uint s = 0; s < ns; ++s) a += part[((size_t)s * M + m) * N + n];
  return rf(a);
}
#endif

// The int8 activation of a row held VPT values a work-item (element l + i WG at y[i]), written as rne(c * s)
// (OUT_I8=0) or vectorized 4-wide (k = i * 2048 + 4 * l) directly as packed uint (4 x int8) codes xq_i8 [Mp][n],
// row scale xs [Mp], and transposed group-256 code sums xsum [n/256][Mp] (OUT_I8=1) with one WG barrier total.
#if OUT_I8
#define VPT4_H ((HIDDEN + 4 * WG - 1) / (4 * WG))
#define VPT4_I ((INTER + 4 * WG - 1) / (4 * WG))
#define VPT4_Q ((Q_N + 4 * WG - 1) / (4 * WG))
inline uchar q_i8(float v, float sq, int* s) {
  const int c = (int)clamp(rint(v / sq), -127.0f, 127.0f);
  *s += c;
  return (uchar)c;
}
#define QUANT_ROW_I8_V4(VPT4, v4_expr, n, xq_i8, xs, xsum, Mp)                          \
  do {                                                                                  \
    const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));                        \
    if (l == 0u) (xs)[m] = sq;                                                          \
    const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();                \
    __global uint* restrict qout4 = (__global uint*)((xq_i8) + (size_t)m * (n));        \
    for (uint i = 0; i < (VPT4); ++i) {                                                 \
      const uint k = i * (4u * WG) + l * 4u;                                            \
      int s = 0;                                                                        \
      if (k < (n)) {                                                                    \
        const float4 v = (v4_expr);                                                     \
        const uint p4 = (uint)q_i8(v.s0, sq, &s) |                                      \
                        ((uint)q_i8(v.s1, sq, &s) << 8) |                               \
                        ((uint)q_i8(v.s2, sq, &s) << 16) |                              \
                        ((uint)q_i8(v.s3, sq, &s) << 24);                               \
        qout4[k >> 2] = p4;                                                             \
      }                                                                                 \
      for (uint d = 16; d > 0; d >>= 1) s += intel_sub_group_shuffle_down(s, s, d);     \
      if (lane == 0u) gsum[i * 16u + sg] = s;                                           \
    }                                                                                   \
    barrier(CLK_LOCAL_MEM_FENCE);                                                       \
    const uint G = (n) >> 8;                                                            \
    if (l < G) (xsum)[(size_t)l * (Mp) + m] = (float)(gsum[2u * l] + gsum[2u * l + 1u]);\
  } while (0)
#else
#define QUANT_ROW(VPT, y, n, out)                                                     \
  do {                                                                                \
    float am = 0.0f;                                                                  \
    for (uint i = 0; i < (VPT); ++i) am = fmax(am, fabs(y[i]));                       \
    am = wg_max(am, tmp);                                                             \
    const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));                      \
    for (uint i = 0; i < (VPT); ++i) {                                                \
      const uint k = l + i * WG;                                                      \
      if (k < (n)) (out)[k] = rne_bf16(clamp(rint(y[i] / sq), -127.0f, 127.0f) * sq); \
    }                                                                                 \
  } while (0)
#endif

#define VPT_H ((HIDDEN + WG - 1) / WG)
#define VPT_I ((INTER + WG - 1) / WG)
#define VPT_Q ((Q_N + WG - 1) / WG)

#if !OUT_I8
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_embed(__global const uint* restrict ids, __global const uchar* restrict codes,
                         __global const half* restrict scale, __global const half* restrict offset,
                         __global ushort* restrict h) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  const size_t row = ids[m];
  float e[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    e[i] = 0.0f;
    if (k < HIDDEN) {
      const uchar b = codes[row * (HIDDEN / 2) + k / 2];
      const float q = (float)(k % 2 ? b >> 4 : b & 0xF);
      const size_t g = row * (HIDDEN / 256) + k / 256;
      e[i] = rf((q + vload_half(g, offset)) * vload_half(g, scale));
      ss += e[i] * e[i];
    }
  }
  const float rstd = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    if (k < HIDDEN) h[(size_t)m * HIDDEN + k] = rne_bf16(e[i] * rstd);
  }
}
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
#if OUT_I8
__kernel void muse_norm_q(__global const ushort* restrict h, __global const float* restrict gain,
                          __global char* restrict xq, __global float* restrict xs, __global float* restrict xsum,
                          uint Mp) {
  __local float tmp[16];
  __local int gsum[VPT4_H * 16];
  const uint m = get_group_id(1), l = get_local_id(0);
  __global const ushort* restrict hr = h + (size_t)m * HIDDEN;
  float4 x[VPT4_H];
  float ss = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const ushort4 hv = vload4(0, hr + k);
      x[i] = (float4)(bf16f(hv.s0), bf16f(hv.s1), bf16f(hv.s2), bf16f(hv.s3));
      ss += x[i].s0 * x[i].s0 + x[i].s1 * x[i].s1 + x[i].s2 * x[i].s2 + x[i].s3 * x[i].s3;
    } else {
      x[i] = (float4)(0.0f);
    }
  }
  const float rstd = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  float am = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const float4 gv = vload4(0, gain + k);
      x[i] = (float4)(rf(x[i].s0 * rstd * gv.s0), rf(x[i].s1 * rstd * gv.s1),
                      rf(x[i].s2 * rstd * gv.s2), rf(x[i].s3 * rstd * gv.s3));
      am = fmax(am, fmax(fmax(fabs(x[i].s0), fabs(x[i].s1)), fmax(fabs(x[i].s2), fabs(x[i].s3))));
    }
  }
  am = wg_max(am, tmp);
  QUANT_ROW_I8_V4(VPT4_H, x[i], HIDDEN, xq, xs, xsum, Mp);
}
#else
__kernel void muse_norm_q(__global const ushort* restrict h, __global const float* restrict gain,
                          __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float x[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    x[i] = k < HIDDEN ? bf16f(h[(size_t)m * HIDDEN + k]) : 0.0f;
    ss += x[i] * x[i];
  }
  const float rstd = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    x[i] = k < HIDDEN ? rf(x[i] * rstd * gain[k]) : 0.0f;
  }
  QUANT_ROW(VPT_H, x, HIDDEN, xq + (size_t)m * HIDDEN);
}
#endif

#if OUT_I8
// Zero-SLM, zero-barrier sliding-layer prefill attn_prep: 1 SIMD32 sub-group per head (4 SGs/WG, grid (17, C)),
// each lane holds RoPE pair (2*l, 2*l+1, 64+2*l, 64+2*l+1) in registers with coalesced vload2/vstore2.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_attn_prep_sl(__global const uint* restrict ctrl, __global const ushort* restrict part,
                                __global const float* restrict rope, __global ushort* restrict q,
                                __global ushort* restrict kc, __global ushort* restrict vc,
                                __global ushort* restrict g) {
  const uint m = get_group_id(1);
  if (m >= min(ctrl[CTRL_NACT], (uint)M)) return;
  const uint w = get_group_id(0) * 4u + get_sub_group_id();
  if (w >= 2 * Q_HEADS + 2 * KV_HEADS) return;
  const uint l = get_sub_group_local_id();
  const uint i = l * 2u;
  const size_t prow = (size_t)m * QKVG_N;
  if (w >= Q_HEADS + 2 * KV_HEADS) {
    const uint gh = w - Q_HEADS - 2 * KV_HEADS;
    const size_t src = prow + Q_N + 2 * KV_N + gh * HD;
    const size_t dst = (size_t)m * Q_N + gh * HD;
    vstore2(vload2(0, part + src + i), 0, g + dst + i);
    vstore2(vload2(0, part + src + 64u + i), 0, g + dst + 64u + i);
    return;
  }
  const uint pos = ctrl[CTRL_POS] + m;
  const size_t rrow = pos & (RING - 1);
  const bool is_q = w < Q_HEADS, is_k = !is_q && w < Q_HEADS + KV_HEADS;
  const uint col = is_q ? w * HD : is_k ? Q_N + (w - Q_HEADS) * HD : Q_N + KV_N + (w - Q_HEADS - KV_HEADS) * HD;
  const ushort2 a = vload2(0, part + prow + col + i);
  const ushort2 b = vload2(0, part + prow + col + 64u + i);
  if (!(is_q || is_k)) {
    const size_t dst = (rrow * KV_HEADS + (w - Q_HEADS - KV_HEADS)) * HD;
    vstore2(a, 0, vc + dst + i);
    vstore2(b, 0, vc + dst + 64u + i);
    return;
  }
  float x0 = bf16f(a.x), x1 = bf16f(a.y), x2 = bf16f(b.x), x3 = bf16f(b.y);
  float ss = x0 * x0 + x1 * x1 + x2 * x2 + x3 * x3;
  for (uint d = 16; d > 0; d >>= 1) ss += intel_sub_group_shuffle_down(ss, ss, d);
  ss = sub_group_broadcast(ss, 0u);
  const float rstd = 1.0f / sqrt(ss / (float)HD + RMS_EPS);
  x0 = rf(x0 * rstd); x1 = rf(x1 * rstd); x2 = rf(x2 * rstd); x3 = rf(x3 * rstd);
  if (is_q) {
    x0 = rf(x0 * QK_SCALE); x1 = rf(x1 * QK_SCALE); x2 = rf(x2 * QK_SCALE); x3 = rf(x3 * QK_SCALE);
  }
  const float2 c = vload2(0, rope + (size_t)pos * HD + i);
  const float2 sn = vload2(0, rope + (size_t)pos * HD + 64u + i);
  const ushort2 o0 = (ushort2)(rne_bf16(x0 * c.x - x2 * sn.x), rne_bf16(x1 * c.y - x3 * sn.y));
  const ushort2 o1 = (ushort2)(rne_bf16(x0 * sn.x + x2 * c.x), rne_bf16(x1 * sn.y + x3 * c.y));
  if (is_q) {
    const size_t dst = ((size_t)m * Q_HEADS + w) * HD;
    vstore2(o0, 0, q + dst + i);
    vstore2(o1, 0, q + dst + 64u + i);
  } else {
    const size_t dst = (rrow * KV_HEADS + (w - Q_HEADS)) * HD;
    vstore2(o0, 0, kc + dst + i);
    vstore2(o1, 0, kc + dst + 64u + i);
  }
}
#else

// Work-group w: q head w (w < Q_HEADS), k head (w - Q_HEADS) (< KV_HEADS more), v head, then the gate's Q_HEADS
// slices of 128. Work-item d is dim d. q goes to `q` as bf16 [M][Q_HEADS][128], the gate to `g` bf16 [M][Q_N].
// Sliding (WINDOW != 0): RoPE from `rope`, K and V written as bf16 [RING][KV_HEADS][128] at row (pos + m) & (RING - 1).
// Global (WINDOW == 0): packed 4-bit K/V (320 B/pos) at row pos + m -- kc, vc u32 [rows][KV_HEADS][16] (8 nibbles/word),
// kv_so u32 [rows][KV_HEADS][8] (4 K then 4 V groups of packed f16 {scale, offset}).
__attribute__((reqd_work_group_size(HD, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
#if WINDOW == 0
__kernel void muse_attn_prep(__global const uint* restrict ctrl, __global const PART_T* restrict part, uint ns,
                             __global uint* restrict kv_so, __global ushort* restrict q,
                             __global uint* restrict kc, __global uint* restrict vc, __global ushort* restrict g
                             PAGES_ARG) {
#else
__kernel void muse_attn_prep(__global const uint* restrict ctrl, __global const PART_T* restrict part, uint ns,
                             __global const float* restrict rope, __global ushort* restrict q,
                             __global ushort* restrict kc, __global ushort* restrict vc, __global ushort* restrict g) {
#endif
  __local float t[HD];
#if WINDOW == 0
  __local uint qc[HD];
#endif
  const uint w = get_group_id(0), m = get_group_id(1), d = get_local_id(0);
  if (m >= min(ctrl[CTRL_NACT], (uint)M)) return;
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  const uint pos = kv_stride ? ctrl[CTRL_ROW_POS + m] : (ctrl[CTRL_POS] + m);
  const uint slot = kv_stride ? ctrl[CTRL_ROW_SLOT + m] : 0u;
  if (w >= Q_HEADS + 2 * KV_HEADS) {   // the gate
    const uint n = Q_N + 2 * KV_N + (w - Q_HEADS - 2 * KV_HEADS) * HD + d;
    g[(size_t)m * Q_N + n - Q_N - 2 * KV_N] = rne_bf16(lin_out(part, ns, QKVG_N, m, n));
    return;
  }
  const bool is_q = w < Q_HEADS, is_k = !is_q && w < Q_HEADS + KV_HEADS;
  const uint col = is_q ? w * HD : is_k ? Q_N + (w - Q_HEADS) * HD : Q_N + KV_N + (w - Q_HEADS - KV_HEADS) * HD;
  float x = lin_out(part, ns, QKVG_N, m, col + d);
  if (!(is_q || is_k)) {   // v: as the linear gives it
#if WINDOW == 0
    t[d] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
  } else {
    // Exact 128-wide pairwise tree (strides 64, 32 in SLM, then 16..1 via SIMD32 shuffle_down in sg 0).
    t[d] = x * x;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 64u) t[d] += t[d + 64u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (d < 32u) t[d] += t[d + 32u];
    barrier(CLK_LOCAL_MEM_FENCE);
    if (get_sub_group_id() == 0) {
      float r = t[d];
      for (uint s = 16; s > 0; s >>= 1) r += intel_sub_group_shuffle_down(r, r, s);
      if (d == 0) t[0] = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float rstd = 1.0f / sqrt(t[0] / (float)HD + RMS_EPS);
    barrier(CLK_LOCAL_MEM_FENCE);
    x = rf(x * rstd);
    if (is_q) x = rf(x * QK_SCALE);
    t[d] = x;
    barrier(CLK_LOCAL_MEM_FENCE);
#if WINDOW != 0
    // RoPE, rotate_half: dims d < 64 pair with d + 64; the table is fp32 [pos][2][64] (cos, then sin)
    const uint i = d % (HD / 2);
    const float c = rope[(size_t)pos * HD + i], sn = rope[(size_t)pos * HD + HD / 2 + i];
    const float x1 = t[i], x2 = t[i + HD / 2];
    x = d < HD / 2 ? rf(x1 * c - x2 * sn) : rf(x1 * sn + x2 * c);
#endif
  }
#if WINDOW == 0
  if (is_q) {
    q[((size_t)m * Q_HEADS + w) * HD + d] = rne_bf16(x);
    return;
  }
  // Packed 4-bit K/V, groups of 32: V's dims 32 j .. 32 j + 31, K's 16 j .. 16 j + 15 and 64 + 16 j .. + 15.
  const uint j = is_k ? (d % 64u) / 16u : d / 32u;
  float lo = INFINITY, hi = -INFINITY;
  for (uint e = 0; e < 32u; ++e) {
    const uint dd = is_k ? (e < 16u ? 16u * j + e : 64u + 16u * j + e - 16u) : 32u * j + e;
    lo = fmin(lo, t[dd]);
    hi = fmax(hi, t[dd]);
  }
  float span = hi - lo;
  if (!(span > 0.0f)) span = fabs(hi);
  half hs, ho;
  vstore_half_rte(fmax(span * (1.0f / 15.0f), 0x1p-24f), 0, &hs);
  const float s = vload_half(0, &hs);
  vstore_half_rte(lo / s, 0, &ho);
  const float o = vload_half(0, &ho);
  qc[d] = (uint)clamp(rint(x / s - o), 0.0f, 15.0f);
  barrier(CLK_LOCAL_MEM_FENCE);
#ifdef KV_PAGED
  const size_t row = CACHE_ROW(slot * kv_stride + pos);
#else
  const size_t row = (size_t)slot * kv_stride + pos;
#endif
  const size_t kh = is_k ? (w - Q_HEADS) : (w - Q_HEADS - KV_HEADS);
  if (d < 16u) {
    const uint b = d * 8u;
    const uint packed =
        qc[b] | (qc[b + 1u] << 4) | (qc[b + 2u] << 8) | (qc[b + 3u] << 12) |
        (qc[b + 4u] << 16) | (qc[b + 5u] << 20) | (qc[b + 6u] << 24) | (qc[b + 7u] << 28);
    if (is_k)
      kc[(row * KV_HEADS + kh) * 16u + d] = packed;
    else
      vc[(row * KV_HEADS + kh) * 16u + d] = packed;
  }
  if (is_k) {
    if (d < 64u && (d & 15u) == 0u)
      kv_so[(row * KV_HEADS + kh) * 8u + (d >> 4)] = (uint)as_ushort(hs) | ((uint)as_ushort(ho) << 16);
  } else {
    if ((d & 31u) == 0u)
      kv_so[(row * KV_HEADS + kh) * 8u + 4u + (d >> 5)] = (uint)as_ushort(hs) | ((uint)as_ushort(ho) << 16);
  }
#else
  const size_t row = (size_t)slot * RING + (pos & (RING - 1));
  if (is_q)
    q[((size_t)m * Q_HEADS + w) * HD + d] = rne_bf16(x);
  else if (is_k)
    kc[(row * KV_HEADS + (w - Q_HEADS)) * HD + d] = rne_bf16(x);
  else
    vc[(row * KV_HEADS + (w - Q_HEADS - KV_HEADS)) * HD + d] = rne_bf16(x);
#endif
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_gate_q(__global const ushort* restrict o, __global const ushort* restrict g,
                          __global ushort* restrict xq) {
  __local float tmp[16];
  const uint m = get_group_id(1), l = get_local_id(0);
  float y[VPT_Q];
  for (uint i = 0; i < VPT_Q; ++i) {
    const size_t k = (size_t)m * Q_N + l + i * WG;
    y[i] = l + i * WG < Q_N ? rf(rf(sigmoid_f(bf16f(g[k]))) * bf16f(o[k])) : 0.0f;
  }
  QUANT_ROW(VPT_Q, y, Q_N, xq + (size_t)m * Q_N);
}

// Bit-exact muse_gate_q reading rne(sigmoid(bf16)) from a 65536-entry LUT (zero exp calls).
#endif
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
#if OUT_I8
__kernel void muse_gate_q_tab(__global const ushort* restrict o, __global const ushort* restrict g,
                              __global const ushort* restrict sig_tab, __global char* restrict xq,
                              __global float* restrict xs, __global float* restrict xsum, uint Mp) {
  __local float tmp[16];
  __local int gsum[VPT4_Q * 16];
  const uint m = get_group_id(1), l = get_local_id(0);
  __global const ushort* restrict orow = o + (size_t)m * Q_N;
  __global const ushort* restrict grow = g + (size_t)m * Q_N;
  float4 y[VPT4_Q];
  float am = 0.0f;
  for (uint i = 0; i < VPT4_Q; ++i) {
    const uint col = i * (4u * WG) + l * 4u;
    if (col < Q_N) {
      const ushort4 ov = vload4(0, orow + col);
      const ushort4 gv = vload4(0, grow + col);
      y[i] = (float4)(rf(bf16f(sig_tab[gv.s0]) * bf16f(ov.s0)), rf(bf16f(sig_tab[gv.s1]) * bf16f(ov.s1)),
                      rf(bf16f(sig_tab[gv.s2]) * bf16f(ov.s2)), rf(bf16f(sig_tab[gv.s3]) * bf16f(ov.s3)));
      am = fmax(am, fmax(fmax(fabs(y[i].s0), fabs(y[i].s1)), fmax(fabs(y[i].s2), fabs(y[i].s3))));
    } else {
      y[i] = (float4)(0.0f);
    }
  }
  am = wg_max(am, tmp);
  QUANT_ROW_I8_V4(VPT4_Q, y[i], Q_N, xq, xs, xsum, Mp);
}
#else
__kernel void muse_gate_q_tab(__global const ushort* restrict o, __global const ushort* restrict g,
                              __global const ushort* restrict sig_tab, __global ushort* restrict xq) {
  __local float tmp[16];
  const uint m = get_group_id(1), l = get_local_id(0);
  ushort y[VPT_Q];
  float am = 0.0f;
  for (uint i = 0; i < VPT_Q; ++i) {
    const uint col = l + i * WG;
    if (col < Q_N) {
      const size_t k = (size_t)m * Q_N + col;
      const ushort yu = rne_bf16(bf16f(sig_tab[g[k]]) * bf16f(o[k]));
      y[i] = yu;
      am = fmax(am, fabs(bf16f(yu)));
    } else {
      y[i] = 0;
    }
  }
  am = wg_max(am, tmp);
  const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));
  __global ushort* restrict out = xq + (size_t)m * Q_N;
  for (uint i = 0; i < VPT_Q; ++i) {
    const uint col = l + i * WG;
    if (col < Q_N) out[col] = rne_bf16(clamp(rint(bf16f(y[i]) / sq), -127.0f, 127.0f) * sq);
  }
}
#endif

// The sub-block's output a (o_proj's or down's partials), its post norm (eps POST_EPS), h += it, then the next
// norm (the next layer's input norm, or the final norm before lm_head) and its int8 activation.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
#if OUT_I8
__kernel void muse_post_add_q(__global const PART_T* restrict part, uint ns, __global const float* restrict post,
                              __global ushort* restrict h, __global const float* restrict next,
                              __global char* restrict xq, __global float* restrict xs, __global float* restrict xsum,
                              uint Mp) {
  (void)ns;
  __local float tmp[16];
  __local int gsum[VPT4_H * 16];
  const uint m = get_group_id(1), l = get_local_id(0);
  __global const ushort* restrict pr = part + (size_t)m * HIDDEN;
  __global ushort* restrict hr = h + (size_t)m * HIDDEN;
  float4 a[VPT4_H];
  float ss = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const ushort4 pv = vload4(0, pr + k);
      a[i] = (float4)(bf16f(pv.s0), bf16f(pv.s1), bf16f(pv.s2), bf16f(pv.s3));
      ss += a[i].s0 * a[i].s0 + a[i].s1 * a[i].s1 + a[i].s2 * a[i].s2 + a[i].s3 * a[i].s3;
    } else {
      a[i] = (float4)(0.0f);
    }
  }
  const float ra = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + POST_EPS);
  ss = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const ushort4 hv = vload4(0, hr + k);
      const float4 pw = vload4(0, post + k);
      a[i] = (float4)(rf(bf16f(hv.s0) + rf(a[i].s0 * ra * pw.s0)), rf(bf16f(hv.s1) + rf(a[i].s1 * ra * pw.s1)),
                      rf(bf16f(hv.s2) + rf(a[i].s2 * ra * pw.s2)), rf(bf16f(hv.s3) + rf(a[i].s3 * ra * pw.s3)));
      vstore4((ushort4)(rne_bf16(a[i].s0), rne_bf16(a[i].s1), rne_bf16(a[i].s2), rne_bf16(a[i].s3)), 0, hr + k);
      ss += a[i].s0 * a[i].s0 + a[i].s1 * a[i].s1 + a[i].s2 * a[i].s2 + a[i].s3 * a[i].s3;
    }
  }
  const float rh = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  float am = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const float4 nw = vload4(0, next + k);
      a[i] = (float4)(rf(a[i].s0 * rh * nw.s0), rf(a[i].s1 * rh * nw.s1),
                      rf(a[i].s2 * rh * nw.s2), rf(a[i].s3 * rh * nw.s3));
      am = fmax(am, fmax(fmax(fabs(a[i].s0), fabs(a[i].s1)), fmax(fabs(a[i].s2), fabs(a[i].s3))));
    }
  }
  am = wg_max(am, tmp);
  QUANT_ROW_I8_V4(VPT4_H, a[i], HIDDEN, xq, xs, xsum, Mp);
}
#if TP_WORLD == 2
// Prefill TP post-add + next norm + int8 activation over card 0's (p0) and card 1's (p1) bf16 GEMM partials.
// Card 0 passes (own, peer), card 1 passes (peer, own) so both sum p0 + p1 in identical order before post-norm.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_post_add_q_tp(__global const ushort* restrict p0, __global const ushort* restrict p1,
                                 __global const float* restrict post, __global ushort* restrict h,
                                 __global const float* restrict next, __global char* restrict xq,
                                 __global float* restrict xs, __global float* restrict xsum, uint Mp) {
  __local float tmp[16];
  __local int gsum[VPT4_H * 16];
  const uint m = get_group_id(1), l = get_local_id(0);
  __global const ushort* restrict p0r = p0 + (size_t)m * HIDDEN;
  __global const ushort* restrict p1r = p1 + (size_t)m * HIDDEN;
  __global ushort* restrict hr = h + (size_t)m * HIDDEN;
  float4 a[VPT4_H];
  float ss = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const ushort4 v0 = vload4(0, p0r + k);
      const ushort4 v1 = vload4(0, p1r + k);
      a[i] = (float4)(rf(bf16f(v0.s0) + bf16f(v1.s0)), rf(bf16f(v0.s1) + bf16f(v1.s1)),
                      rf(bf16f(v0.s2) + bf16f(v1.s2)), rf(bf16f(v0.s3) + bf16f(v1.s3)));
      ss += a[i].s0 * a[i].s0 + a[i].s1 * a[i].s1 + a[i].s2 * a[i].s2 + a[i].s3 * a[i].s3;
    } else {
      a[i] = (float4)(0.0f);
    }
  }
  const float ra = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + POST_EPS);
  ss = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const ushort4 hv = vload4(0, hr + k);
      const float4 pw = vload4(0, post + k);
      a[i] = (float4)(rf(bf16f(hv.s0) + rf(a[i].s0 * ra * pw.s0)), rf(bf16f(hv.s1) + rf(a[i].s1 * ra * pw.s1)),
                      rf(bf16f(hv.s2) + rf(a[i].s2 * ra * pw.s2)), rf(bf16f(hv.s3) + rf(a[i].s3 * ra * pw.s3)));
      vstore4((ushort4)(rne_bf16(a[i].s0), rne_bf16(a[i].s1), rne_bf16(a[i].s2), rne_bf16(a[i].s3)), 0, hr + k);
      ss += a[i].s0 * a[i].s0 + a[i].s1 * a[i].s1 + a[i].s2 * a[i].s2 + a[i].s3 * a[i].s3;
    }
  }
  const float rh = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  float am = 0.0f;
  for (uint i = 0; i < VPT4_H; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < HIDDEN) {
      const float4 nw = vload4(0, next + k);
      a[i] = (float4)(rf(a[i].s0 * rh * nw.s0), rf(a[i].s1 * rh * nw.s1),
                      rf(a[i].s2 * rh * nw.s2), rf(a[i].s3 * rh * nw.s3));
      am = fmax(am, fmax(fmax(fabs(a[i].s0), fabs(a[i].s1)), fmax(fabs(a[i].s2), fabs(a[i].s3))));
    }
  }
  am = wg_max(am, tmp);
  QUANT_ROW_I8_V4(VPT4_H, a[i], HIDDEN, xq, xs, xsum, Mp);
}
#endif
#else
__kernel void muse_post_add_q(__global const PART_T* restrict part, uint ns, __global const float* restrict post,
                              __global ushort* restrict h, __global const float* restrict next,
                              __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float a[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    a[i] = k < HIDDEN ? lin_out(part, ns, HIDDEN, m, k) : 0.0f;
    ss += a[i] * a[i];
  }
  const float ra = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + POST_EPS);
  ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    if (k < HIDDEN) {
      const size_t at = (size_t)m * HIDDEN + k;
      a[i] = rf(bf16f(h[at]) + rf(a[i] * ra * post[k]));
      h[at] = rne_bf16(a[i]);
      ss += a[i] * a[i];
    }
  }
  const float rh = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    a[i] = k < HIDDEN ? rf(a[i] * rh * next[k]) : 0.0f;
  }
  QUANT_ROW(VPT_H, a, HIDDEN, xq + (size_t)m * HIDDEN);
}
#if TP_WORLD == 2 && PART_BF16
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_post_add_q_tp(__global const ushort* restrict p0, __global const ushort* restrict p1,
                                 __global const float* restrict post, __global ushort* restrict h,
                                 __global const float* restrict next, __global ushort* restrict xq) {
  __local float tmp[WG];
  const uint m = get_group_id(1), l = get_local_id(0);
  float a[VPT_H], ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    if (k < HIDDEN) {
      const size_t at = (size_t)m * HIDDEN + k;
      a[i] = rf(bf16f(p0[at]) + bf16f(p1[at]));
    } else {
      a[i] = 0.0f;
    }
    ss += a[i] * a[i];
  }
  const float ra = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + POST_EPS);
  ss = 0.0f;
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    if (k < HIDDEN) {
      const size_t at = (size_t)m * HIDDEN + k;
      a[i] = rf(bf16f(h[at]) + rf(a[i] * ra * post[k]));
      h[at] = rne_bf16(a[i]);
      ss += a[i] * a[i];
    }
  }
  const float rh = 1.0f / sqrt(wg_sum(ss, tmp) / (float)HIDDEN + RMS_EPS);
  for (uint i = 0; i < VPT_H; ++i) {
    const uint k = l + i * WG;
    a[i] = k < HIDDEN ? rf(a[i] * rh * next[k]) : 0.0f;
  }
  QUANT_ROW(VPT_H, a, HIDDEN, xq + (size_t)m * HIDDEN);
}
#endif
#endif

#if !OUT_I8

// Decode's post-add + norm split across HIDDEN / 256 work-groups of 256 (16 sub-groups of 16): a 16-lane shuffle tree
// then a 16-sub-group shuffle tree (one barrier per reduction). Phase 2 tracks each work-group's winning (hn, next)
// pair for |hn * next|: since hn and next are bf16, their product is exact in fp32 and distinct products are separated
// by at least 2^-15 relative, so argmax |hn * next| gives the same amax after multiplying by rh and rounding to bf16.
inline float wg256_sum(float v, __local float* s) {
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (uint d = 8; d > 0; d >>= 1) v += intel_sub_group_shuffle_down(v, v, d);
  if (lane == 0) s[sg] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float r = 0.0f;
  if (sg == 0) {
    r = s[lane];
    for (uint d = 8; d > 0; d >>= 1) r += intel_sub_group_shuffle_down(r, r, d);
  }
  return r;
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_post_a(__global const PART_T* restrict part, uint ns, __global ushort* restrict a_out,
                          __global float* restrict ss_out) {
  __local float s[16];
  const uint k = get_global_id(0), m = get_group_id(1);
  float a = 0.0f;
  if (k < HIDDEN) {
#if !PART_BF16
    if (ns == 1u) {
      const ushort b = rne_bf16(part[(size_t)m * HIDDEN + k]);
      a_out[(size_t)m * HIDDEN + k] = b;
      a = bf16f(b);
    } else
#endif
    {
      a = lin_out(part, ns, HIDDEN, m, k);
      a_out[(size_t)m * HIDDEN + k] = rne_bf16(a);
    }
  }
  const float sum = wg256_sum(a * a, s);
  if (get_local_id(0) == 0) ss_out[(size_t)m * get_num_groups(0) + get_group_id(0)] = sum;
}

#if TP_WORLD == 2 && !PART_BF16
inline float wg128_sum(float v, __local float* s) {
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  for (uint d = 8; d > 0; d >>= 1) v += intel_sub_group_shuffle_down(v, v, d);
  if (lane == 0) s[sg] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float r = 0.0f;
  if (sg == 0) {
    r = lane < 8u ? s[lane] : 0.0f;
    for (uint d = 4; d > 0; d >>= 1) r += intel_sub_group_shuffle_down(r, r, d);
  }
  return r;
}

// Fused TP=2 decode/verify mailbox all-reduce + muse_post_a with bf16-packed pairs (two bf16s per 32-bit mailbox word:
// 2x fewer P2P bytes and system-scope loads than fp32, cutting M=16 verify P2P from 44.3 MB to 22.1 MB). Both cards
// round their own partial to bf16 before summing in fixed card-0 + card-1 order -> bitwise card 0 == card 1 and
// bitwise Property R across M=1..16. One binary serves both ranks via `rank`.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_post_a_tp(__global const float* restrict part, uint ns, __global uint* peer_land,
                             __global uint* land, __global uint* ctr, __global uint* state, uint spin_limit,
                             uint rank, __global ushort* restrict a_out, __global float* restrict ss_out) {
  __local float s[8];
  __local uint s_n;
  const uint g = get_group_id(0), m = get_group_id(1), lid = get_local_id(0);
  const uint k0 = g * 256u + 2u * lid;
  const uint j = g * TP_MROWS + m;
  if (lid == 0u) s_n = tp_next(ctr, g, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  const size_t row = (size_t)(s_n & 1u) * DATA_WORDS + (size_t)m * (HIDDEN / 2);
  ushort b0 = 0, b1 = 0;
  if (k0 + 1u < HIDDEN) {
    float loc0 = 0.0f, loc1 = 0.0f;
    if (ns == 1u) {
      const size_t off = (size_t)m * HIDDEN + k0;
      loc0 = part[off];
      loc1 = part[off + 1u];
    } else {
      for (uint sl = 0; sl < ns; ++sl) {
        const size_t off = ((size_t)sl * M + m) * HIDDEN + k0;
        loc0 += part[off];
        loc1 += part[off + 1u];
      }
    }
    b0 = rne_bf16(loc0);
    b1 = rne_bf16(loc1);
    const uint p = (uint)b0 | ((uint)b1 << 16);
    mail_put(peer_land + row + (k0 >> 1), as_float(p == ~0u ? 0x7fc07fc0u : p));
  }
  float sq = 0.0f;
  if (k0 + 1u < HIDDEN) {
    const uint w = as_uint(mail_take(land, row + (k0 >> 1), state, spin_limit, j));
    const float a0 = bf16f(b0), a1 = bf16f(b1);
    const float r0 = bf16f((ushort)(w & 0xFFFFu)), r1 = bf16f((ushort)(w >> 16));
    const float s0 = (rank == 0u) ? ((0.0f + a0) + r0) : ((0.0f + r0) + a0);
    const float s1 = (rank == 0u) ? ((0.0f + a1) + r1) : ((0.0f + r1) + a1);
    const ushort o0 = rne_bf16(s0), o1 = rne_bf16(s1);
    const size_t out_off = (size_t)m * HIDDEN + k0;
    a_out[out_off] = o0;
    a_out[out_off + 1u] = o1;
    const float f0 = bf16f(o0), f1 = bf16f(o1);
    sq = f0 * f0 + f1 * f1;
  }
  const float sum_sq = wg128_sum(sq, s);
  if (lid == 0u) ss_out[(size_t)m * get_num_groups(0) + g] = sum_sq;
}
#endif

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_post_h(__global const ushort* restrict a_in, __global const float* restrict ss_a, uint G,
                          __global const float* restrict post, __global ushort* restrict h,
                          __global const float* restrict next, __global float* restrict ss_h,
                          __global float* restrict max_hn, __global float* restrict max_next) {
  __local float ts[16], tp[16], th[16], tn[16];
  const uint k = get_global_id(0), m = get_group_id(1);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  float tot = 0.0f;
  for (uint g = 0; g < G; ++g) tot += ss_a[(size_t)m * G + g];
  const float ra = 1.0f / sqrt(tot / (float)HIDDEN + POST_EPS);
  float hn = 0.0f, nx = 0.0f, p = -1.0f;
  if (k < HIDDEN) {
    const size_t at = (size_t)m * HIDDEN + k;
    hn = rf(bf16f(h[at]) + rf(bf16f(a_in[at]) * ra * post[k]));
    h[at] = rne_bf16(hn);
    nx = next[k];
    p = fabs(hn * nx);
  }
  float ss = hn * hn, bh = hn, bn = nx, bp = p;
  for (uint d = 8; d > 0; d >>= 1) {
    ss += intel_sub_group_shuffle_down(ss, ss, d);
    const float op = intel_sub_group_shuffle_down(bp, bp, d);
    const float oh = intel_sub_group_shuffle_down(bh, bh, d);
    const float on = intel_sub_group_shuffle_down(bn, bn, d);
    if (op > bp) { bp = op; bh = oh; bn = on; }
  }
  if (lane == 0) { ts[sg] = ss; tp[sg] = bp; th[sg] = bh; tn[sg] = bn; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    ss = ts[lane]; bp = tp[lane]; bh = th[lane]; bn = tn[lane];
    for (uint d = 8; d > 0; d >>= 1) {
      ss += intel_sub_group_shuffle_down(ss, ss, d);
      const float op = intel_sub_group_shuffle_down(bp, bp, d);
      const float oh = intel_sub_group_shuffle_down(bh, bh, d);
      const float on = intel_sub_group_shuffle_down(bn, bn, d);
      if (op > bp) { bp = op; bh = oh; bn = on; }
    }
    if (lane == 0) {
      const size_t idx = (size_t)m * get_num_groups(0) + get_group_id(0);
      ss_h[idx] = ss;
      max_hn[idx] = bh;
      max_next[idx] = bn;
    }
  }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_post_norm_q(__global const ushort* restrict h, __global const float* restrict next,
                               __global const float* restrict ss_h, __global const float* restrict max_hn,
                               __global const float* restrict max_next, uint G, __global ushort* restrict xq) {
  const uint k = get_global_id(0), m = get_group_id(1);
  float tot = 0.0f;
  for (uint g = 0; g < G; ++g) tot += ss_h[(size_t)m * G + g];
  const float rh = 1.0f / sqrt(tot / (float)HIDDEN + RMS_EPS);
  float am = 0.0f;
  for (uint g = 0; g < G; ++g) {
    const size_t idx = (size_t)m * G + g;
    am = fmax(am, fabs(rf(max_hn[idx] * rh * max_next[idx])));
  }
  const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));
  if (k < HIDDEN) {
    const size_t at = (size_t)m * HIDDEN + k;
    const float y = rf(bf16f(h[at]) * rh * next[k]);
    xq[at] = rne_bf16(clamp(rint(y / sq), -127.0f, 127.0f) * sq);
  }
}

// Single-WG vectorized SwiGLU + int8 activation for single-slice decode/verify (WG 1024, SIMD32 = 32 SGs, 2 barriers):
// 0.27 ms across M=1..16 (52 launches) vs 0.38 ms at M=1 and 1.41 ms at M=16 for muse_swiglu_h + muse_quant_row.
__attribute__((reqd_work_group_size(1024, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_swiglu_q_sg(__global const PART_T* restrict part, __global ushort* restrict xq) {
  __local float slm[32];
  const uint l = get_local_id(0), m = get_group_id(1);
  const size_t row = (size_t)m * (2u * INTER);
  __global const PART_T* restrict gt_r = part + row;
  __global const PART_T* restrict up_r = gt_r + INTER;
  const uint vpt4 = (INTER + 4095u) / 4096u;
  ushort4 y[(INTER + 4095u) / 4096u];
  float am = 0.0f;
#pragma unroll
  for (uint i = 0; i < vpt4; ++i) {
    const uint k = i * 4096u + l * 4u;
    if (k < INTER) {
#if PART_BF16
      const ushort4 gv = vload4(0, gt_r + k), uv = vload4(0, up_r + k);
      const float g0 = bf16f(gv.s0), g1 = bf16f(gv.s1), g2 = bf16f(gv.s2), g3 = bf16f(gv.s3);
      const float u0 = bf16f(uv.s0), u1 = bf16f(uv.s1), u2 = bf16f(uv.s2), u3 = bf16f(uv.s3);
#else
      const float4 gv = vload4(0, gt_r + k), uv = vload4(0, up_r + k);
      const float g0 = rf(gv.s0), g1 = rf(gv.s1), g2 = rf(gv.s2), g3 = rf(gv.s3);
      const float u0 = rf(uv.s0), u1 = rf(uv.s1), u2 = rf(uv.s2), u3 = rf(uv.s3);
#endif
      const ushort y0 = rne_bf16(g0 * sigmoid_f(g0) * u0);
      const ushort y1 = rne_bf16(g1 * sigmoid_f(g1) * u1);
      const ushort y2 = rne_bf16(g2 * sigmoid_f(g2) * u2);
      const ushort y3 = rne_bf16(g3 * sigmoid_f(g3) * u3);
      y[i] = (ushort4)(y0, y1, y2, y3);
      am = fmax(am, fmax(fmax(fabs(bf16f(y0)), fabs(bf16f(y1))), fmax(fabs(bf16f(y2)), fabs(bf16f(y3)))));
    } else {
      y[i] = (ushort4)(0);
    }
  }
  const float sg_m = sub_group_reduce_max(am);
  if (get_sub_group_local_id() == 0u) slm[get_sub_group_id()] = sg_m;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_sub_group_id() == 0u) {
    const uint lane = get_sub_group_local_id();
    const float mx = sub_group_reduce_max(slm[lane]);
    if (lane == 0u) slm[0] = mx;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float sq = f16r(fmax(slm[0] * (1.0f / 127.0f), 0x1p-24f));
  __global ushort* restrict xr = xq + (size_t)m * INTER;
#pragma unroll
  for (uint i = 0; i < vpt4; ++i) {
    const uint k = i * 4096u + l * 4u;
    if (k < INTER) {
      const ushort4 qb = (ushort4)(
          rne_bf16(clamp(rint(bf16f(y[i].s0) / sq), -127.0f, 127.0f) * sq),
          rne_bf16(clamp(rint(bf16f(y[i].s1) / sq), -127.0f, 127.0f) * sq),
          rne_bf16(clamp(rint(bf16f(y[i].s2) / sq), -127.0f, 127.0f) * sq),
          rne_bf16(clamp(rint(bf16f(y[i].s3) / sq), -127.0f, 127.0f) * sq));
      vstore4(qb, 0, xr + k);
    }
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_swiglu_q(__global const PART_T* restrict part, uint ns, __global ushort* restrict xq) {
  __local float tmp[16];
  const uint m = get_group_id(1), l = get_local_id(0);
  float y[VPT_I];
  for (uint i = 0; i < VPT_I; ++i) {
    const uint k = l + i * WG;
    y[i] = 0.0f;
    if (k < INTER) {
      const float gt = lin_out(part, ns, 2 * INTER, m, k), up = lin_out(part, ns, 2 * INTER, m, INTER + k);
      y[i] = rf(gt * sigmoid_f(gt) * up);
    }
  }
  QUANT_ROW(VPT_I, y, INTER, xq + (size_t)m * INTER);
}

// Prefill SwiGLU via fp32 SiLU LUT (silu_tab[bf16(gt)] = gt * sigmoid(gt) in fp32, bit-exact to muse_swiglu_q) with
// bf16 intermediates in ushort y[VPT_I] (half the register footprint of float y[VPT_I]).
#endif
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
#if OUT_I8
__kernel void muse_swiglu_q_tab(__global const PART_T* restrict part, __global const float* restrict silu_tab,
                                __global char* restrict xq, __global float* restrict xs,
                                __global float* restrict xsum, uint Mp) {
  __local float tmp[16];
  __local int gsum[VPT4_I * 16];
  const uint m = get_group_id(1), l = get_local_id(0);
  __global const ushort* restrict gt_r = part + (size_t)m * (2 * INTER);
  __global const ushort* restrict up_r = gt_r + INTER;
  ushort4 y[VPT4_I];
  float am = 0.0f;
  for (uint i = 0; i < VPT4_I; ++i) {
    const uint k = i * (4u * WG) + l * 4u;
    if (k < INTER) {
      const ushort4 gv = vload4(0, gt_r + k);
      const ushort4 uv = vload4(0, up_r + k);
      const ushort y0 = rne_bf16(silu_tab[gv.s0] * bf16f(uv.s0));
      const ushort y1 = rne_bf16(silu_tab[gv.s1] * bf16f(uv.s1));
      const ushort y2 = rne_bf16(silu_tab[gv.s2] * bf16f(uv.s2));
      const ushort y3 = rne_bf16(silu_tab[gv.s3] * bf16f(uv.s3));
      y[i] = (ushort4)(y0, y1, y2, y3);
      am = fmax(am, fmax(fmax(fabs(bf16f(y0)), fabs(bf16f(y1))), fmax(fabs(bf16f(y2)), fabs(bf16f(y3)))));
    } else {
      y[i] = (ushort4)(0);
    }
  }
  am = wg_max(am, tmp);
  QUANT_ROW_I8_V4(VPT4_I, (float4)(bf16f(y[i].s0), bf16f(y[i].s1), bf16f(y[i].s2), bf16f(y[i].s3)),
                  INTER, xq, xs, xsum, Mp);
}
#else
__kernel void muse_swiglu_q_tab(__global const PART_T* restrict part, __global const float* restrict silu_tab,
                                __global ushort* restrict xq) {
  __local float tmp[16];
  const uint m = get_group_id(1), l = get_local_id(0);
  ushort y[VPT_I];
  float am = 0.0f;
  const size_t row_off = (size_t)m * (2 * INTER);
  for (uint i = 0; i < VPT_I; ++i) {
    const uint k = l + i * WG;
    if (k < INTER) {
#if PART_BF16
      const ushort gu = part[row_off + k];
      const float up = bf16f(part[row_off + INTER + k]);
#else
      const ushort gu = rne_bf16(part[row_off + k]);
      const float up = rf(part[row_off + INTER + k]);
#endif
      const ushort yu = rne_bf16(silu_tab[gu] * up);
      y[i] = yu;
      am = fmax(am, fabs(bf16f(yu)));
    } else {
      y[i] = 0;
    }
  }
  am = wg_max(am, tmp);
  const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));
  __global ushort* restrict out = xq + (size_t)m * INTER;
  for (uint i = 0; i < VPT_I; ++i) {
    const uint k = l + i * WG;
    if (k < INTER) out[k] = rne_bf16(clamp(rint(bf16f(y[i]) / sq), -127.0f, 127.0f) * sq);
  }
}
#endif

#if !OUT_I8

// muse_swiglu_q's work at decode's one row on one work-group read 640 KB of partials through one Xe core: 103 us a
// layer. Split over INTER / 256 work-groups, then the activation's scale from their amaxes: the same values (the
// max is exact in any order).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_swiglu_h(__global const PART_T* restrict part, uint ns, __global ushort* restrict h,
                            __global float* restrict amax) {
  __local float t[16];
  const uint k = get_global_id(0), m = get_group_id(1);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  float y = 0.0f;
  if (k < INTER) {
    const float gt = lin_out(part, ns, 2 * INTER, m, k), up = lin_out(part, ns, 2 * INTER, m, INTER + k);
    y = rf(gt * sigmoid_f(gt) * up);
    h[(size_t)m * INTER + k] = rne_bf16(y);
  }
  float am = fabs(y);
  for (uint d = 8; d > 0; d >>= 1) am = fmax(am, intel_sub_group_shuffle_down(am, am, d));
  if (lane == 0) t[sg] = am;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0) {
    float r = t[lane];
    for (uint d = 8; d > 0; d >>= 1) r = fmax(r, intel_sub_group_shuffle_down(r, r, d));
    if (lane == 0) amax[(size_t)m * get_num_groups(0) + get_group_id(0)] = r;
  }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_quant_row(__global const ushort* restrict h, __global const float* restrict amax, uint G, uint n,
                             __global ushort* restrict xq) {
  const uint k = get_global_id(0), m = get_group_id(1);
  float am = 0.0f;
  for (uint g = 0; g < G; ++g) am = fmax(am, amax[(size_t)m * G + g]);
  const float sq = f16r(fmax(am * (1.0f / 127.0f), 0x1p-24f));
  if (k < n) xq[(size_t)m * n + k] = rne_bf16(clamp(rint(bf16f(h[(size_t)m * n + k]) / sq), -127.0f, 127.0f) * sq);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_head(__global const PART_T* restrict part, uint ns, __global float* restrict logits) {
  const uint n = get_global_id(0), m = get_group_id(1);
  if (n >= VOCAB) return;
  logits[(size_t)m * VOCAB + n] = tanh(lin_out(part, ns, VOCAB, m, n) * MULT / CAP) * CAP;
}

// One layout-0 word (8 codes of column n) per work-item with hardware bf16 convert: w[k][n] = bf16((q + o) * s).
// (4 words/item measured 200.8 vs 192.4 ms on 3240 ids due to strided write-buffer pressure; 4 cols/item measured 211;
// 2D-block full-matrix measured 215.7.)
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_dequant(__global const uint* restrict codes, __global const half* restrict scale,
                           __global const half* restrict offset, __global ushort* restrict w, uint K, uint N) {
  const uint n = get_global_id(0), r = get_global_id(1);
  const uint word = codes[(size_t)r * N + n] ^ 0x88888888u;
  const size_t g = (size_t)(r >> 5) * N + n;
  const float s = vload_half(g, scale), o = vload_half(g, offset);
#pragma unroll
  for (uint i = 0; i < 8u; ++i)
    w[(size_t)(8u * r + i) * N + n] = rne_bf16(((float)((word >> (4u * i)) & 0xFu) + o) * s);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_silu_table(__global float* restrict tab) {
  const uint h = get_global_id(0);
  const float x = bf16f((ushort)h);
  tab[h] = x * sigmoid_f(x);
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_sig_table(__global ushort* restrict tab) {
  const uint h = get_global_id(0);
  tab[h] = rne_bf16(sigmoid_f(bf16f((ushort)h)));
}

#if WINDOW == 0
// One-pass widen of a global layer's packed 4-bit K/V cache [0..depth) (320 B/pos) into reusable bf16 scratch
// [depth][KV_HEADS][128] (1 KiB/pos) so prompt-pass flash attention runs the zero-SLM bf16 path once per layer.
// Grid: (ceil(depth / 16), KV_HEADS, 1), WG 256 (16 SIMD16 sub-groups = 16 rows, 16 lanes = 16 u32 words / row).
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_kv_widen(__global const uint* restrict kc, __global const uint* restrict vc,
                            __global const uint* restrict kv_so, __global ushort* restrict wk,
                            __global ushort* restrict wv, uint depth PAGES_ARG) {
  const uint row = get_group_id(0) * 16u + get_sub_group_id();
  if (row >= depth) return;
  const uint j = get_group_id(1), l = get_sub_group_local_id();
  const size_t base = (size_t)row * KV_HEADS + j;
#ifdef KV_PAGED
  const size_t from = CACHE_ROW(row) * KV_HEADS + j;
#else
  const size_t from = base;
#endif
  const uint kw = kc[from * 16u + l];
  const uint kso = kv_so[from * 8u + ((l >> 1) & 3u)];
  const float ks = (float)as_half((ushort)(kso & 0xFFFFu)), ko = (float)as_half((ushort)(kso >> 16));
  ushort ko8[8];
#pragma unroll
  for (uint i = 0; i < 8u; ++i) ko8[i] = rne_bf16(((float)((kw >> (4u * i)) & 0xFu) + ko) * ks);
  vstore8(vload8(0, ko8), 0, wk + base * HD + l * 8u);

  const uint vw = vc[from * 16u + l];
  const uint vso = kv_so[from * 8u + 4u + (l >> 2)];
  const float vs = (float)as_half((ushort)(vso & 0xFFFFu)), vo = (float)as_half((ushort)(vso >> 16));
  ushort vo8[8];
#pragma unroll
  for (uint i = 0; i < 8u; ++i) vo8[i] = rne_bf16(((float)((vw >> (4u * i)) & 0xFu) + vo) * vs);
  vstore8(vload8(0, vo8), 0, wv + base * HD + l * 8u);
}
#endif
#endif
