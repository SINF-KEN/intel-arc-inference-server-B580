// q4_hc.cl - Qwen3.8-Flash-Next's hyper-connections. The residual is H, 4
// streams x 2560 bf16 per row; a gated residual is THREE launches - q4_hc_combine_norm, gemv_bf16 {10240, 336}
// (down's 320 rows and block_inject's 4, padded; gemv_bf16.cl unchanged, fp32 out) and q4_hc_up_mix. Two families,
// each compiled only when its defines are given:
//
//   q4_hc_combine_norm(ctrl, H, src, inj, norm_w, xn)        HC_SRC   grid (4 streams, M), WG 256 (HC_SG: 32)
//   q4_hc_up_mix(ctrl, down_f32, up, xn, x, inj)              UP_DOWN  grid (2560 / 16, M), WG 64
//
// **The pending combine (vLLM's fusion, V/nvidia/hyperconnection.py:177-203).** A block's output y and its
// inject weights inj are NOT folded into H by the block: the NEXT combine_norm folds them, once, then norms -
// so one launch does the reference's `H = H0 + y (x) inj` (M:1294-1301: the product rounded to bf16, then the
// add rounded) and the next gated residual's grouped norm. What is folded is the variant (the binary's name):
//   HC_SRC 0  _E   layer 0: H[s] = the embedding row (embed_gather's), every stream (M:1472's repeat)
//   HC_SRC 1  _S<S> the mixer's GEMV split-K slices: y = rne(sum_{j < SRC_S} slices[j][m][k]) ascending j; with
//             SRC_RNE (the tp prompt pass's _S2: the two cards' fp32 partials of a chunk of at most 1024 rows) each
//             slice rounded first, y = rne(sum_j f32(rne(slices[j][m][k]))) - _B2's sum of the bf16 partials a longer
//             chunk crosses, so a row's fold is the same at every chunk row count
//   HC_SRC 2  _Y   the MoE block's bf16 output
//   HC_SRC 3  _X   nothing (H already materialised: the PLE block's output, the two-card hand-off's landing)
//   HC_SRC 4  _B<S> a tensor-parallel MoE block's bf16 partials: y = rne(sum_{j < SRC_S} f32(slices[j][m][k])) ascending j
//   HC_NORM 0 _NN  combine only (the PLE layer's prologue, device 0's last launch on two cards): no xn
// then, unless _NN, per stream s:  xn[m][s][k] = rne(f32(H) x rstd_s x (1 + w)[s x 2560 + k])  with rstd_s over
// the stream's 2560 values: lane i accumulates fma(h, h, acc) over k = i + 256 j, j ascending, then the pairwise
// tree 128 .. 1; 1 / sqrt(sum / 2560 + 1e-6) (correctly rounded; never rsqrt). One work-group owns one (stream,
// row): no cross-work-group dependency, so the combine and the norm are one launch.
// The wide verify lists run the normed _Y (and under tp _S1) in the launch that makes y (q4_hc_tail.h: the MoE finish,
// tp_sum), the same bits.
//
// **q4_hc_up_mix** (M:1013-1023, rounding at every point the reference rounds): down's 320 bf16 rows ->
//   a_j = rne(silu(f32(rne(f32(rne(d_j)) / 4))))                (each work-group recomputes the 320: SLM)
//   g[s][c] = rne(sigmoid(f32(rne(sum_j a_j x up[j][s x 2560 + c]))))   one fma chain, j ascending (the up
//             linear's {K 320, N 10240} gemv_bf16 tiles; bf16 x bf16 products are exact, so the chain is
//             contraction-proof)
//   x[m][c]  = rne(((p0 + p1) + p2 + p3) / 4),  p_s = rne(f32(g[s][c]) x f32(xn[s][c]))     (.mean(dim=-2))
//   UP_INJECT 1 (_I): work-group 0 writes inj[m][s] = rne(2 x rne(sigmoid(rne(rne(d_{320+s}) / 4)))), the 4
//             block_inject rows; the final mixer (_I absent) has none
// Every sigmoid / SiLU is 1 / (1 + exp_torch(-x)) / x / (1 + exp_torch(-x)): exp_torch is Sleef's expf u10 step
// for step (torch's Vectorized<float>::exp; tests/kernels/eager_attn_ref.h's), so this file and tests/kernels/qwen4exp_ref.h
// (hc_combine_norm, hc_up_mix) agree bit for bit.
//
// **the int8 form** (loader::Q4HcOffsets; the only form the lists bind): each
// linear's weights are int8 tiles [N/16][K/16][16 k][16 n] (element (k, n) at (n / 16) x 16K + 16k + n % 16; n-major,
// not the output heads' k-major order: these kernels split a tile's K across
// sub-groups over only 20-21 tiles, N 320 / 336) and its
// fp16 scales [K/32][N] follow the tiles directly (one per 32 k of a column: loader::quantise_int8_g32_tiled). Judged,
// not bitwise against the bf16 form; each kernel below is bitwise its host twin (tests/kernels/qwen4exp_ref.h). With
// g = a group of 32 k:  t_g = fma chain over the group's k ascending of f32(q) x v (exact products), then
// acc = fma(t_g, f32(s_g), acc), g ascending.
//   q4_hc_down_i8(w, x, out)                 HC_DOWN_I8 = N (336 / 320)   grid N / 16, WG 16 x DN_KS
//       the down||inject GEMV in place of gemv_bf16 (same arguments, fp32 [M][N] out): sub-group q of a tile owns
//       k in [q K / DN_KS, (q + 1) K / DN_KS) and its own acc; the slices merge by gemv_bf16's tree (strides
//       DN_KS / 2 .. 1). Sub-group block reads (cl_intel_subgroups), as gemv_i8w.
//   q4_hc_up_mix ... _Q8                     UP_I8 = 1: the up linear's chain above in place of the bf16 fma chain;
//       everything else (activations, sigmoid, mean, inject) unchanged; the one-row and the _R forms
//   q4_hc_slab_i8(w, out, n0, ns)            HC_SLAB_I8 = N   grid (ns / 16, K / 8), WG 16
//       the prefill's down||inject slab in place of kol_pf_bf16_slab (same arguments and grid):
//       out[k][c] = rne_bf16(f32(q) x f32(s)) for n = n0 + c < N, else 0
//
// **the decode mixers tuned** (each form bitwise the one before it):
//   UP_BLK 1 (_B)    the up-mix reads its weights by sub-group block reads: a sub-group (16 lanes) is one stream's 16
//                    columns, one weight tile, so a lane gets 16 k (int8) / 8 k (bf16) a read instead of one scalar
//                    load a k at stride 16; the fma chain and its order are unchanged
//   UP_KSL 5 (int8 _B at one row; work-group 320) the 10 k-groups over 5 sub-groups, each reading its two groups and
//                    the row's xn before the activations; the chain run by slice 0 from SLM in group order. The
//                    verify rows keep UP_PF 3 (one work-group of 64 a row, three groups read ahead): served, the split
//                    form at every M ran x0.984 (verify rows 1-2 % dearer)
//   _R<M>C16         at M >= 2 (the verify): the _R form below over all M rows in one work-group (grid (160, 1)), each
//                    weight read once for the M rows instead of once a row
//   DN_ACT 1 (_A)    q4_hc_down_i8's merged lanes write a_j (n < 320) and the inject value (320 <= n < 324) in place
//                    of the raw sums; UP_ACT 1 (_A) the up-mix reads them instead of computing the 320 SiLUs in each
//                    of its 160 work-groups (the int8 form only: the bf16 down is gemv_bf16)
//   _KR8 _A          at 5..8 and 16 rows: the UP_KSL form below with every k-group its own sub-group and eight rows a
//                    work-group (UP_KR), each weight tile read once for the rows and their chains run side by side,
//                    over the activations the down wrote (_A, read straight from down_f32: no SLM copy, no barrier).
//   The lists bind _B (one work-group a row) and the down's raw sums at 2..4 rows; _R<M>C16 with _A is the bench's
//   pair only
//
// Plain OpenCL C (no sub-group functions) but q4_hc_down_i8 and the up-mix's _B (its chain's activations taken by
// sub_group_broadcast: fma32b).
#pragma OPENCL FP_CONTRACT OFF

#ifndef M
#define M 1
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "q4_hc: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
// The shapes are defines with Flash-Next's values as defaults (every existing binary leaves them
// unset); a shape set's builds pass its own (kernels::qwen4exp::Q4Shapes, the _D<hidden> names).
#ifndef HIDDEN
#define HIDDEN 2560
#endif
#ifndef HC
#define HC 4
#endif
#define HCN (HC * HIDDEN)
#ifndef LOW
#define LOW 320
#endif
#if HC != 4 || HIDDEN % 256 != 0 || LOW % 32 != 0
#error "q4_hc: 4 streams (the means are written out), HIDDEN whole 256-lane rows, LOW whole 32-k groups"
#endif
#define PER_LANE (HIDDEN / 256)   /* 10 */

#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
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
inline float sigmoid_t(float x) { return 1.0f / (1.0f + exp_torch(-x)); }
inline float silu_t(float x) { return x / (1.0f + exp_torch(-x)); }
// down's row d -> a_j = rne(silu(f32(rne(f32(rne(d_j)) / 4)))), inj_s = rne(2 x rne(sigmoid(rne(rne(d_{320+s}) / 4))))
inline float hc_act(float d) { return rf(silu_t(rf(rf(d) / 4.0f))); }
inline float hc_inj(float d) { return rf(2.0f * rf(sigmoid_t(rf(rf(d) / 4.0f)))); }

inline uint n_rows(__global const uint* restrict ctrl) {
  const uint n = ctrl[CTRL_NACT];
  return n > M ? M : n;
}

// ---------------------------------------------------------------------------------------------------------------
#ifdef HC_SRC
#ifndef HC_NORM
#error "q4_hc_combine_norm: HC_NORM must be defined (1, or 0 for _NN)"
#endif
#if (HC_SRC == 1 || HC_SRC == 4) && !defined(SRC_S)
#error "q4_hc_combine_norm _S: SRC_S (the mixer GEMV's split-K) must be defined"
#endif
#define WG_HC 256
//   src   HC_SRC 0: bf16 [M][2560] (the embedding row); 1: fp32 [SRC_S][M][2560]; 2: bf16 [M][2560]; 3: unread;
//         4: bf16 [SRC_S][M][2560]
//   inj   fp32 [M][4] (bf16 values, q4_hc_up_mix's)        H bf16 [M][4][2560]        xn bf16 [M][4][2560]
#ifndef HC_SG
#define HC_SG (M >= 2048)
#endif
#ifndef HC_RSTD
#define HC_RSTD 0
#endif
#ifndef SRC_RNE
#define SRC_RNE 0
#endif
#if HC_RSTD && (!HC_SG || !HC_NORM)
#error "q4_hc_combine_norm _RS: the prompt pass's sub-group form with the norm"
#endif
#if HC_SG
// HC_SG (the prompt pass's builds, M >= 2048): two sub-groups of 16 own the (stream, row), same grid (4, M) - sub-group
// e the 256-lane form's lanes i = 128 e + 16 c + l (lane l, c < 8). A sub-group block read of 128 values at 256 j +
// 128 e puts value 128 e + 16 c + l of the slice in lane l, component c, so each i's fma chain over j is the 256-lane
// form's; the tree's stride 128 pairs the two sub-groups (SLM), 64 / 32 / 16 components inside a lane, 8 .. 1 lanes
// (shuffles): bitwise the 256-lane form, with 256-byte block reads and writes in place of 32-byte ones, the row's H
// kept in registers for the norm.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
inline float8 bf16f8(ushort8 v) { return as_float8(convert_uint8(v) << 16); }
inline ushort8 rne8(float8 f) { return intel_convert_bfloat168_as_ushort8(f); }   // bf16.h's rne_bf16
inline ushort8 rd8(__global const ushort* p) { return intel_sub_group_block_read_us8(p); }
inline float8 rd8f(__global const float* p) { return as_float8(intel_sub_group_block_read8((__global const uint*)p)); }
#if HC_MOE_K
// Cooperatively form the rank-ordered MoE row once in SLM. The same two subgroups per HC stream then fold and norm.
#define HC_FOLD_GROUP 128
#else
#define HC_FOLD_GROUP 32
#endif
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(HC_FOLD_GROUP, 1, 1)))
__kernel void q4_hc_combine_norm(__global const uint* restrict ctrl, __global ushort* restrict H,
                                 __global const void* restrict src, __global const float* restrict inj,
                                 __global const float* restrict norm_w, __global ushort* restrict xn
#if HC_MOE_K
                                 , __global const uint* restrict route, __global const uint* restrict hdr,
                                 __global const uint* restrict pair_row
#endif
                                 ) {
  const uint m = get_group_id(1);
  if (m >= n_rows(ctrl)) return;
  const uint l = get_sub_group_local_id();
#if HC_MOE_K
  const uint sg = get_sub_group_id();
  const uint s = sg / 2, e = sg % 2;
  __local ushort yrow[HIDDEN];
  __global const ushort* restrict y = (__global const ushort*)src;
  __global const uint* restrict rr = route + (size_t)m * 32;
  for (uint k0 = sg * 128; k0 < HIDDEN; k0 += 8 * 128) {
    float8 sum = (float8)(0.0f);
#pragma unroll
    for (uint k = 0; k < HC_MOE_K; ++k) {
      const uint r = pair_row[(size_t)m * HC_MOE_K + k];
      sum += bf16f8(rne8(bf16f8(rd8(y + (size_t)r * HIDDEN + k0)) * as_float(rr[16 + k])));
    }
    const ushort8 sh = rd8(y + (size_t)(hdr[1] + m) * HIDDEN + k0);
    const ushort8 v = rne8(bf16f8(rne8(sum)) + bf16f8(rne8(bf16f8(sh) * as_float(rr[26]))));
    for (uint c = 0; c < 8; ++c) yrow[k0 + 16 * c + l] = v[c];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#else
  const uint s = get_group_id(0);
  const uint e = get_sub_group_id();
#endif
  __global ushort* restrict h = H + (size_t)m * HCN + (size_t)s * HIDDEN;
  ushort8 hb[PER_LANE];
  float8 acc = (float8)(0.0f);
#if HC_SRC == 1 || HC_SRC == 2 || HC_SRC == 4
  const float w_inj = inj[m * HC + s];
#endif
  for (uint j = 0; j < PER_LANE; ++j) {
    const uint k0 = 256u * j + 128u * e;
#if HC_SRC == 0
    const ushort8 b = rd8((__global const ushort*)src + (size_t)m * HIDDEN + k0);
#elif HC_SRC == 1
    float8 ys = (float8)(0.0f);
    for (uint q = 0; q < SRC_S; ++q) {
      const float8 p = rd8f((__global const float*)src + ((size_t)q * M + m) * HIDDEN + k0);
      ys += SRC_RNE ? bf16f8(rne8(p)) : p;
    }
    const ushort8 b = rne8(bf16f8(rd8(h + k0)) + bf16f8(rne8(bf16f8(rne8(ys)) * w_inj)));
#elif HC_SRC == 4
    float8 ys = (float8)(0.0f);
    for (uint q = 0; q < SRC_S; ++q) ys += bf16f8(rd8((__global const ushort*)src + ((size_t)q * M + m) * HIDDEN + k0));
    const ushort8 b = rne8(bf16f8(rd8(h + k0)) + bf16f8(rne8(bf16f8(rne8(ys)) * w_inj)));
#elif HC_SRC == 2
#if HC_MOE_K
    ushort8 words;
    for (uint c = 0; c < 8; ++c) words[c] = yrow[k0 + 16 * c + l];
    const float8 y = bf16f8(words);
#else
    const float8 y = bf16f8(rd8((__global const ushort*)src + (size_t)m * HIDDEN + k0));
#endif
    const ushort8 b = rne8(bf16f8(rd8(h + k0)) + bf16f8(rne8(y * w_inj)));
#else
    const ushort8 b = rd8(h + k0);
#endif
#if HC_SRC != 3
    intel_sub_group_block_write_us8(h + k0, b);
#endif
    hb[j] = b;
    const float8 v = bf16f8(b);
    acc = fma(v, v, acc);
  }
#if HC_NORM
  #if HC_MOE_K
  __local float8 part[4][16];
  __local float rs[4];
  if (e == 1) part[s][l] = acc;
#else
  __local float8 part[1][16];
  __local float rs[1];
  if (e == 1) part[0][l] = acc;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
#if HC_MOE_K
  const uint stream_slot = s;
#else
  const uint stream_slot = 0;
#endif
  const float8 t8 = acc + part[stream_slot][l];   // sub-group 0's (stride 128)
  const float4 t4 = t8.lo + t8.hi;
  const float2 t2 = t4.lo + t4.hi;
  float t = t2.lo + t2.hi;
  for (uint d = 8; d > 0; d >>= 1) t += intel_sub_group_shuffle_xor(t, d);
  if (e == 0 && l == 0) rs[stream_slot] = 1.0f / sqrt(t / (float)HIDDEN + 1e-6f);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rstd = rs[stream_slot];
#if HC_RSTD
  // _RS: the row's rstd per stream, fp32 [M][4] in xn's place; the down GEMM and the up-mix's fin normalise H as they
  // load it (pf_gemm.cl NORM_A), so xn is never written
  if (e == 0 && l == 0) ((__global float*)xn)[(size_t)m * HC + s] = rstd;
  (void)norm_w;
#else
  __global const float* restrict w = norm_w + (size_t)s * HIDDEN;
  __global ushort* restrict o = xn + (size_t)m * HCN + (size_t)s * HIDDEN;
  for (uint j = 0; j < PER_LANE; ++j) {
    const uint k0 = 256u * j + 128u * e;
    intel_sub_group_block_write_us8(o + k0, rne8(bf16f8(hb[j]) * rstd * rd8f(w + k0)));
  }
#endif
#else
  (void)acc;
  (void)norm_w;
  (void)xn;
#endif
}
#else
// HC_TREE (the 256-lane form's default; _T0 the bench's form before it): the norm's weights are read before the row
// check, so their reads run under the Control word's and the row's instead of after the sum; the sum takes two barriers
// in place of nine - the 16 sub-groups' partials go to SLM once, sub-group 0 adds them in the tree's pairs (strides 128
// .. 16 are sub-groups 8 .. 1 apart) and its lanes by shuffles (8 .. 1): every addition the tree's, in its order.
#ifndef HC_TREE
#define HC_TREE 1
#endif
#if HC_TREE
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__attribute__((reqd_work_group_size(WG_HC, 1, 1)))
__kernel void q4_hc_combine_norm(__global const uint* restrict ctrl, __global ushort* restrict H,
                                 __global const void* restrict src, __global const float* restrict inj,
                                 __global const float* restrict norm_w, __global ushort* restrict xn) {
  const uint s = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
#if HC_NORM && HC_TREE
  float wv[PER_LANE];
  for (uint j = 0; j < PER_LANE; ++j) wv[j] = norm_w[(size_t)s * HIDDEN + lid + 256u * j];
#endif
  if (m >= n_rows(ctrl)) return;   // uniform
  __global ushort* restrict h = H + (size_t)m * HCN + (size_t)s * HIDDEN;
  float hv[PER_LANE];
  float acc = 0.0f;
#if HC_SRC == 1 || HC_SRC == 2 || HC_SRC == 4
  const float w_inj = inj[m * HC + s];
#endif
  for (uint j = 0; j < PER_LANE; ++j) {
    const uint k = lid + 256u * j;
#if HC_SRC == 0
    const ushort hb = ((__global const ushort*)src)[(size_t)m * HIDDEN + k];
    h[k] = hb;
#elif HC_SRC == 1
    float ys = 0.0f;
    for (uint q = 0; q < SRC_S; ++q) {
      const float p = ((__global const float*)src)[((size_t)q * M + m) * HIDDEN + k];
      ys += SRC_RNE ? rf(p) : p;
    }
    const ushort hb = rne_bf16(bf16f(h[k]) + rf(rf(ys) * w_inj));
    h[k] = hb;
#elif HC_SRC == 4
    float ys = 0.0f;
    for (uint q = 0; q < SRC_S; ++q) ys += bf16f(((__global const ushort*)src)[((size_t)q * M + m) * HIDDEN + k]);
    const ushort hb = rne_bf16(bf16f(h[k]) + rf(rf(ys) * w_inj));
    h[k] = hb;
#elif HC_SRC == 2
    const float y = bf16f(((__global const ushort*)src)[(size_t)m * HIDDEN + k]);
    const ushort hb = rne_bf16(bf16f(h[k]) + rf(y * w_inj));
    h[k] = hb;
#else
    const ushort hb = h[k];
#endif
    hv[j] = bf16f(hb);
    acc = fma(hv[j], hv[j], acc);
  }
#if HC_NORM
  __local float red[WG_HC];
  red[lid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
#if HC_TREE
  __local float rs;
  if (lid < 16) {   // sub-group 0: v[g] = lane lid of sub-group g
    float v[WG_HC / 16];
    for (uint g = 0; g < WG_HC / 16; ++g) v[g] = red[16u * g + lid];
    for (uint st = WG_HC / 32; st > 0; st >>= 1)
      for (uint g = 0; g < st; ++g) v[g] += v[g + st];
    float t = v[0];
    for (uint d = 8; d > 0; d >>= 1) t += intel_sub_group_shuffle_xor(t, d);
    if (lid == 0) rs = 1.0f / sqrt(t / (float)HIDDEN + 1e-6f);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rstd = rs;
#else
  for (uint stride = WG_HC / 2; stride > 0; stride >>= 1) {
    if (lid < stride) red[lid] += red[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rstd = 1.0f / sqrt(red[0] / (float)HIDDEN + 1e-6f);
  __global const float* restrict w = norm_w + (size_t)s * HIDDEN;
#endif
  __global ushort* restrict o = xn + (size_t)m * HCN + (size_t)s * HIDDEN;
  for (uint j = 0; j < PER_LANE; ++j) {
    const uint k = lid + 256u * j;
#if HC_TREE
    o[k] = rne_bf16(hv[j] * rstd * wv[j]);
#else
    o[k] = rne_bf16(hv[j] * rstd * w[k]);
#endif
  }
#else
  (void)acc;
  (void)norm_w;
  (void)xn;
#endif
}
#endif  // HC_SG
#endif  // HC_SRC

// ---------------------------------------------------------------------------------------------------------------
#ifdef UP_GEMM
// The prompt pass's up-mix on the matrix engine (the int8 form), three launches around a pf_gemm in place of the _R
// form's fma chains (2 x 320 x 10240 FLOP a row, ~6 TFLOPS as a chain at 32k on tp):
//   q4_hc_up_act(ctrl, down_f32, a, inj)   grid (M), WG 64   down_f32 fp32 [M][UP_GEMM] -> a bf16 [M][640]: a_j at j
//       and again at 320 + j (each a_j is a bf16 value: hc_act rounds), inj fp32 [M][4] (the _R form's values)
//   q4_hc_up_slab_i8(w, out, n0, ns)       grid (ns / 16, 640 / 8), WG 16   the int8 up tiles {K 320, N 10240} and
//       their fp16 scales -> the bf16 slab [640][ns]: row k < 320 hi = rne(q x s), row 320 + k lo = rne(q x s - hi).
//       q x s is exact in fp32 (8 x 11 bits) and hi + lo carries 16 of its bits, so a x hi + a x lo summed in fp32
//       by DPAS is the _R form's sum to within fp32 rounding (its order differs: not bitwise)
//       (slab column j: weight column UP_COL(j), the four streams of 16 columns side by side)
//   q4_hc_up_fin(ctrl, sums, xn, x)        grid (2560 / 64, M), WG 64   sums fp32 [M][10240] (the pf_gemm's, UP_COL),
//       xn bf16 [M][4][2560] -> x bf16 [M][2560]: the _R form's gate, product and 4-stream mean
#define UP_K2 (2 * LOW)
// The slab's (and the sums') column j holds weight column UP_COL(j): stream (j % 64) / 16 of column 16 (j / 64) + j % 16,
// so pf_gemm's four atoms a sub-group are one column block's four streams (pf_gemm.cl HC_FIN: the fin in its epilogue)
#define UP_COL(j) ((((j) % 64) / 16) * HIDDEN + ((j) / 64) * 16 + (j) % 16)
#define UP_SUM(c, s) (((c) / 16) * 64 + (s) * 16 + (c) % 16)
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void q4_hc_up_act(__global const uint* restrict ctrl, __global const float* restrict down_f32,
                           __global ushort* restrict a, __global float* restrict inj) {
  const uint m = get_group_id(0), lid = get_local_id(0);
  if (m >= n_rows(ctrl)) return;   // uniform
  for (uint j = lid; j < LOW; j += 64) {
    const ushort v = rne_bf16(hc_act(down_f32[(size_t)m * UP_GEMM + j]));
    a[(size_t)m * UP_K2 + j] = v;
    a[(size_t)m * UP_K2 + LOW + j] = v;
  }
  if (lid < HC) inj[m * HC + lid] = hc_inj(down_f32[(size_t)m * UP_GEMM + LOW + lid]);
}
#if UP_ROW_I8
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void q4_hc_up_act_i8(__global const uint* restrict ctrl, __global const float* restrict down_f32,
                              __global char* restrict a, __global float* restrict xs,
                              __global float* restrict inj) {
  const uint m = get_group_id(0), lid = get_local_id(0);
  if (m >= n_rows(ctrl)) return;
  const __global float* down = down_f32 + (size_t)m * UP_GEMM;
  float v[LOW / 64];
  float amax = 0.0f;
#pragma unroll
  for (uint j = 0; j < LOW / 64; ++j) {
    v[j] = hc_act(down[64u * j + lid]);
    amax = fmax(amax, fabs(v[j]));
  }
  __local float maxes[4];
  amax = sub_group_reduce_max(amax);
  if ((lid & 15u) == 0) maxes[lid / 16u] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float scale = fmax(fmax(maxes[0], maxes[1]), fmax(maxes[2], maxes[3])) / 127.0f;
  const float inv = scale == 0.0f ? 0.0f : 1.0f / scale;
#pragma unroll
  for (uint j = 0; j < LOW / 64; ++j)
    a[(size_t)m * LOW + 64u * j + lid] = convert_char_sat_rte(v[j] * inv);
  if (lid == 0) xs[m] = scale;
  if (lid < HC) inj[m * HC + lid] = hc_inj(down[LOW + lid]);
}

// Requantize the loaded group-32 values to one scale per output column and pack VNNI-4.
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void q4_hc_up_requant(__global const uchar* restrict w, __global uint* restrict w8,
                               __global float* restrict ws) {
  const uint j = get_global_id(0), n = UP_COL(j);
  const __global char* tile = (__global const char*)w + (size_t)(n / 16u) * LOW * 16u + n % 16u;
  const __global half* sc = (const __global half*)(w + (size_t)LOW * HCN);
  float amax = 0.0f;
  for (uint k = 0; k < LOW; k += 32) {
    float qmax = 0.0f;
    for (uint i = 0; i < 32; ++i) qmax = fmax(qmax, fabs((float)tile[(k + i) * 16u]));
    amax = fmax(amax, qmax * vload_half((size_t)(k / 32u) * HCN + n, sc));
  }
  const float scale = amax / 127.0f;
  ws[j] = scale;
  for (uint k = 0; k < LOW; k += 32) {
    const float mul = scale == 0.0f ? 0.0f : vload_half((size_t)(k / 32u) * HCN + n, sc) / scale;
    for (uint i = 0; i < 32; i += 4) {
      char4 q;
      for (uint r = 0; r < 4; ++r) q[r] = convert_char_sat_rte((float)tile[(k + i + r) * 16u] * mul);
      w8[(size_t)((k + i) / 4u) * HCN + j] = as_uint(q);
    }
  }
}
#endif
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void q4_hc_up_slab_i8(__global const uchar* restrict w, __global ushort* restrict out, const uint n0,
                               const uint ns) {
  const uint lane = get_local_id(0);
  const uint t = get_group_id(0);
  const uint k8 = get_group_id(1);   // 8 rows of the 640
  const uint j = n0 + t * 16 + lane;   // the slab column; its weight column below (UP_COL)
  const uint n = UP_COL(j);
  const uint lo = k8 >= LOW / 8;
  const uint k0 = (k8 % (LOW / 8)) * 8;
  __global ushort* restrict o = out + (size_t)(k8 * 8) * ns + t * 16 + lane;
  __global const char* restrict tile = (__global const char*)w + (size_t)(n / 16) * LOW * 16 + n % 16;
  __global const half* restrict sc = (__global const half*)(w + (size_t)LOW * HCN);
  const float sv = vload_half((size_t)(k0 / 32) * HCN + n, sc);   // 8 k of one 32-k group
  for (uint i = 0; i < 8; ++i) {
    const float v = (float)tile[(size_t)(k0 + i) * 16] * sv;
    const ushort hi = rne_bf16(v);
    o[(size_t)i * ns] = lo ? rne_bf16(v - bf16f(hi)) : hi;
  }
}
// FIN_F32 1: q4_hc_up_fin also stores its fp32 value (the 4-stream mean before its bf16 rounding) into `xf`, fp32
// [M][HIDDEN], after x. FIN_Q64 1 (with FIN_F32): and that value quantised a row and 64-column group -
// pf_moe_i8.cl's pf_moe_i8_quant rule and layout from the fp32 value (tests/kernels/rotq_ref.h's quant_g64) - into `gq`
// int8 [M][HIDDEN] and `gs` fp32 [M][HIDDEN / 64] after xf: the work-group is one row's group, its four sub-groups'
// maxima meet in local memory. pf_int8.cl's HC8_FIN and pf_gemm.cl's HC_FIN take the same defines.
#ifndef FIN_F32
#define FIN_F32 0
#endif
#ifndef FIN_Q64
#define FIN_Q64 0
#endif
#if FIN_Q64 && !FIN_F32
#error "q4_hc_up_fin: FIN_Q64 quantises FIN_F32's fp32 value"
#endif
#if FIN_Q64
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#endif
__attribute__((reqd_work_group_size(64, 1, 1)))
#if FIN_Q64
__attribute__((intel_reqd_sub_group_size(16)))
#endif
__kernel void q4_hc_up_fin(__global const uint* restrict ctrl, __global const float* restrict sums,
                           __global const ushort* restrict xn, __global ushort* restrict x
#if FIN_F32
                           , __global float* restrict xf
#endif
#if FIN_Q64
                           , __global uchar* restrict gq, __global float* restrict gs
#endif
                           ) {
  const uint m = get_group_id(1);
  if (m >= n_rows(ctrl)) return;   // uniform
  const uint c = get_group_id(0) * 64 + get_local_id(0);
  float p[HC];
  for (uint s = 0; s < HC; ++s) {
    const size_t n = (size_t)m * HCN + s * HIDDEN + c;
    p[s] = rf(rf(sigmoid_t(rf(sums[(size_t)m * HCN + UP_SUM(c, s)]))) * bf16f(xn[n]));
  }
#if FIN_F32
  const float f = (((p[0] + p[1]) + p[2]) + p[3]) / 4.0f;
  x[(size_t)m * HIDDEN + c] = rne_bf16(f);
  xf[(size_t)m * HIDDEN + c] = f;
#else
  x[(size_t)m * HIDDEN + c] = rne_bf16((((p[0] + p[1]) + p[2]) + p[3]) / 4.0f);
#endif
#if FIN_Q64
  __local float red[4];
  const float sm = sub_group_reduce_max(fabs(f));
  if (get_sub_group_local_id() == 0u) red[get_sub_group_id()] = sm;
  barrier(CLK_LOCAL_MEM_FENCE);
  float gm = 0.0f;
  for (uint i = 0; i < 4; ++i) gm = fmax(gm, red[i]);
  const float inv = gm > 0.0f ? 127.0f / gm : 0.0f;
  gq[(size_t)m * HIDDEN + c] = (uchar)convert_char_sat_rte(f * inv);
  if (get_local_id(0) == 0u) gs[(size_t)m * (HIDDEN / 64) + get_group_id(0)] = gm / 127.0f;
#endif
}
#endif  // UP_GEMM

#ifdef UP_DOWN
#ifndef UP_INJECT
#error "q4_hc_up_mix: UP_INJECT must be defined (1: _I, 0: the final mixer)"
#endif
#if UP_DOWN < LOW + 4 * UP_INJECT
#error "q4_hc_up_mix: UP_DOWN (the down GEMV's row pitch) must hold the 320 rows and the inject's 4"
#endif
#ifndef UP_I8
#define UP_I8 0
#endif
#ifndef UP_BLK
#define UP_BLK 0
#endif
#ifndef UP_ACT
#define UP_ACT 0
#endif
#ifndef UP_PF
#define UP_PF 0
#endif
#if UP_PF && (!UP_I8 || !UP_BLK || UP_PF > LOW / 32)
#error "q4_hc_up_mix _P: the int8 _B form, at most LOW / 32 k-groups ahead"
#endif
#if UP_ACT && !UP_I8
#error "q4_hc_up_mix _A: only the int8 form's down (q4_hc_down_i8 _A) writes the activations"
#endif
#if UP_ACT   // down_f32 holds a_j and the inject values (q4_hc_down_i8 _A)
#define UP_A(v) (v)
#define UP_INJ(v) (v)
#else
#define UP_A(v) hc_act(v)
#define UP_INJ(v) hc_inj(v)
#endif
#if UP_BLK
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define UP_SG __attribute__((intel_reqd_sub_group_size(16)))
// t = the fma chain over 8 k ascending: a[0..7] x w's lanes in order (the scalar loop's arithmetic)
inline float fma8(__local const float* a, float8 w, float t) {
  t = fma(a[0], w.s0, t); t = fma(a[1], w.s1, t); t = fma(a[2], w.s2, t); t = fma(a[3], w.s3, t);
  t = fma(a[4], w.s4, t); t = fma(a[5], w.s5, t); t = fma(a[6], w.s6, t); t = fma(a[7], w.s7, t);
  return t;
}
// t = the fma chain over one 32-k group (k ascending, the four fma8 calls' arithmetic and order): lane l reads
// activations k = l and 16 + l from SLM and each product takes its value by sub_group_broadcast at a constant lane -
// two SLM reads a lane for the group in place of 32 uniform ones
inline float fma32b(__local const float* ak, float16 w0, float16 w1, float t) {
  const uint l = get_sub_group_local_id();
  const float a0 = ak[l], a1 = ak[16 + l];
  t = fma(sub_group_broadcast(a0, 0), w0.s0, t); t = fma(sub_group_broadcast(a0, 1), w0.s1, t);
  t = fma(sub_group_broadcast(a0, 2), w0.s2, t); t = fma(sub_group_broadcast(a0, 3), w0.s3, t);
  t = fma(sub_group_broadcast(a0, 4), w0.s4, t); t = fma(sub_group_broadcast(a0, 5), w0.s5, t);
  t = fma(sub_group_broadcast(a0, 6), w0.s6, t); t = fma(sub_group_broadcast(a0, 7), w0.s7, t);
  t = fma(sub_group_broadcast(a0, 8), w0.s8, t); t = fma(sub_group_broadcast(a0, 9), w0.s9, t);
  t = fma(sub_group_broadcast(a0, 10), w0.sa, t); t = fma(sub_group_broadcast(a0, 11), w0.sb, t);
  t = fma(sub_group_broadcast(a0, 12), w0.sc, t); t = fma(sub_group_broadcast(a0, 13), w0.sd, t);
  t = fma(sub_group_broadcast(a0, 14), w0.se, t); t = fma(sub_group_broadcast(a0, 15), w0.sf, t);
  t = fma(sub_group_broadcast(a1, 0), w1.s0, t); t = fma(sub_group_broadcast(a1, 1), w1.s1, t);
  t = fma(sub_group_broadcast(a1, 2), w1.s2, t); t = fma(sub_group_broadcast(a1, 3), w1.s3, t);
  t = fma(sub_group_broadcast(a1, 4), w1.s4, t); t = fma(sub_group_broadcast(a1, 5), w1.s5, t);
  t = fma(sub_group_broadcast(a1, 6), w1.s6, t); t = fma(sub_group_broadcast(a1, 7), w1.s7, t);
  t = fma(sub_group_broadcast(a1, 8), w1.s8, t); t = fma(sub_group_broadcast(a1, 9), w1.s9, t);
  t = fma(sub_group_broadcast(a1, 10), w1.sa, t); t = fma(sub_group_broadcast(a1, 11), w1.sb, t);
  t = fma(sub_group_broadcast(a1, 12), w1.sc, t); t = fma(sub_group_broadcast(a1, 13), w1.sd, t);
  t = fma(sub_group_broadcast(a1, 14), w1.se, t); t = fma(sub_group_broadcast(a1, 15), w1.sf, t);
  return t;
}
// The sub-group's weights by block reads: lane l gets column n0 + l of the tile, component i its k (tile + i x 16).
inline float16 up_i8_16k(__global const uchar* tile) {   // 16 k of an int8 tile
  return convert_float16(as_char16(intel_sub_group_block_read_uc16(tile)));
}
inline float8 up_bf16_8k(__global const ushort* tile) {   // one k-octet of a bf16 tile
  return as_float8(convert_uint8(intel_sub_group_block_read_us8(tile)) << 16);
}
#else
#define UP_SG
#endif
#define WG_UP 64
#define K8 (LOW / 8)   /* 40 k-octets of the up tiles */
//   down_f32  fp32 [M][UP_DOWN]   gemv_bf16's output (320 down rows, then the 4 inject rows under _I)
//   up        bf16 gemv_bf16 tiles {K 320, N 10240}: [n_tile][k_octet][8 k][16 n]; _Q8: int8 tiles, then the scales
//   xn        bf16 [M][4][2560]   x bf16 [M][2560]   inj fp32 [M][4]
#ifdef UP_ROWS
// _R<UP_ROWS>[C<UP_COLS>] (the prefill's, M = 2048; decode's at M = UP_ROWS >= 2): one work-group owns
// UP_ROWS rows of UP_COLS columns (4 x UP_COLS lanes, a lane a (stream, column)), so each up weight is read once for
// UP_ROWS rows and each row's 320 activations are computed once for UP_COLS columns; every row's arithmetic is the
// one-row form's, in its order. Grid (2560 / UP_COLS, M / UP_ROWS).
#ifndef UP_COLS
#define UP_COLS 16
#endif
#define WG_UR (HC * UP_COLS)
#if UP_ROWS * HC > WG_UR
#error "q4_hc_up_mix _R: the inject rows (UP_ROWS x 4) must fit one work-group"
#endif
#if UP_BLK && UP_COLS % 16 != 0
#error "q4_hc_up_mix _R _B: a sub-group's 16 lanes must be one weight tile's columns"
#endif
UP_SG __attribute__((reqd_work_group_size(WG_UR, 1, 1)))
__kernel void q4_hc_up_mix(__global const uint* restrict ctrl, __global const float* restrict down_f32,
                           __global const ushort* restrict up, __global const ushort* restrict xn,
                           __global ushort* restrict x, __global float* restrict inj) {
  const uint g = get_group_id(0);
  const uint m0 = get_group_id(1) * UP_ROWS;
  const uint lid = get_local_id(0);
  const uint nact = n_rows(ctrl);
  if (m0 >= nact) return;   // uniform
  const uint nr = min((uint)UP_ROWS, nact - m0);
  __local float a[UP_ROWS * LOW];
  __local float p[UP_ROWS * WG_UR];
  for (uint i = lid; i < UP_ROWS * LOW; i += WG_UR) {
    const uint r = i / LOW, jj = i % LOW;
    a[i] = r < nr ? UP_A(down_f32[(size_t)(m0 + r) * UP_DOWN + jj]) : 0.0f;
  }
#if UP_INJECT
  if (g == 0 && lid < nr * HC) {
    const uint r = lid / HC, s = lid % HC;
    inj[(m0 + r) * HC + s] = UP_INJ(down_f32[(size_t)(m0 + r) * UP_DOWN + LOW + s]);
  }
#else
  (void)inj;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint s = lid / UP_COLS, ci = lid % UP_COLS;
  const uint c = g * UP_COLS + ci, n = s * HIDDEN + c;
#if UP_I8
  float acc[UP_ROWS];
  for (uint r = 0; r < UP_ROWS; ++r) acc[r] = 0.0f;
#if UP_BLK
  __global const uchar* restrict tile = (__global const uchar*)up + (size_t)(n / 16) * LOW * 16;   // the sub-group's
#else
  __global const char* restrict tile = (__global const char*)up + (size_t)(n / 16) * LOW * 16 + n % 16;
#endif
  __global const half* restrict sc = (__global const half*)((__global const uchar*)up + (size_t)LOW * HCN);
  for (uint kg = 0; kg < LOW / 32; ++kg) {   // kg: the 32-k group (g is the work-group)
    float t[UP_ROWS];
    for (uint r = 0; r < UP_ROWS; ++r) t[r] = 0.0f;
#if UP_BLK
    const float16 w0 = up_i8_16k(tile + kg * 512), w1 = up_i8_16k(tile + kg * 512 + 256);
    for (uint r = 0; r < UP_ROWS; ++r) {
      __local const float* ar = a + r * LOW + kg * 32;
      t[r] = fma8(ar + 24, w1.hi, fma8(ar + 16, w1.lo, fma8(ar + 8, w0.hi, fma8(ar, w0.lo, t[r]))));
    }
#else
    for (uint i = 0; i < 32; ++i) {
      const float wv = (float)tile[(size_t)(kg * 32 + i) * 16];
      for (uint r = 0; r < UP_ROWS; ++r) t[r] = fma(a[r * LOW + kg * 32 + i], wv, t[r]);
    }
#endif
    const float sv = vload_half((size_t)kg * HCN + n, sc);
    for (uint r = 0; r < UP_ROWS; ++r) acc[r] = fma(t[r], sv, acc[r]);
  }
#else
  float acc[UP_ROWS];
  for (uint r = 0; r < UP_ROWS; ++r) acc[r] = 0.0f;
#if UP_BLK
  __global const ushort* restrict tile = up + (size_t)(n / 16) * K8 * 128;   // the sub-group's
  for (uint k8 = 0; k8 < K8; ++k8) {
    const float8 w = up_bf16_8k(tile + k8 * 128);
    for (uint r = 0; r < UP_ROWS; ++r) acc[r] = fma8(a + r * LOW + k8 * 8, w, acc[r]);
  }
#else
  __global const ushort* restrict tile = up + (size_t)(n / 16) * K8 * 128 + n % 16;
  for (uint k8 = 0; k8 < K8; ++k8)
    for (uint i = 0; i < 8; ++i) {
      const float wv = bf16f(tile[(size_t)k8 * 128 + i * 16]);
      for (uint r = 0; r < UP_ROWS; ++r) acc[r] = fma(a[r * LOW + k8 * 8 + i], wv, acc[r]);
    }
#endif
#endif
  for (uint r = 0; r < UP_ROWS; ++r)
    if (r < nr) {
      const float gv = rf(sigmoid_t(rf(acc[r])));
      p[r * WG_UR + lid] = rf(gv * bf16f(xn[(size_t)(m0 + r) * HCN + n]));
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lid; i < nr * UP_COLS; i += WG_UR) {
    const uint r = i / UP_COLS, l = i % UP_COLS;
    __local const float* restrict pr = p + r * WG_UR;
    x[(size_t)(m0 + r) * HIDDEN + g * UP_COLS + l] =
        rne_bf16((((pr[l] + pr[UP_COLS + l]) + pr[2 * UP_COLS + l]) + pr[3 * UP_COLS + l]) / 4.0f);
  }
}
#elif defined(UP_KSL)
// UP_KSL (the int8 _B form, one work-group a row): UP_KSL sub-groups a (stream, 16 columns) split its 10 k-groups -
// sub-group q takes groups q, q + UP_KSL, ... and reads them, and the row's xn value, before the 320 activations are
// computed - so the launch has UP_KSL x 640 sub-groups. Each group's t_g and scale go to SLM and slice 0 runs the
// chain acc = fma(t_g, s_g, acc) over g ascending: the _B form's arithmetic and order (bitwise).
// UP_KR (_KR<n>, the verify rows): a work-group owns UP_KR rows, grid (hidden / 16, M / UP_KR) - each sub-group's
// weight tiles are read once for the UP_KR rows and multiplied into each row's activations (from SLM, or under _A
// straight from down_f32), the rows' chains side by side, and slice q finishes rows q, q + UP_KSL, ...; every row's
// chain is the one-row form's (bitwise).
#if !UP_I8 || !UP_BLK || UP_PF || (LOW / 32) % UP_KSL != 0
#error "q4_hc_up_mix _KS: the int8 _B form without _P, UP_KSL dividing the 10 k-groups"
#endif
#ifndef UP_KR
#define UP_KR 1
#endif
#if UP_KR * HC > WG_UP * UP_KSL
#error "q4_hc_up_mix _KR: the inject rows (UP_KR x 4) must fit one work-group"
#endif
#define UP_NG (LOW / 32 / UP_KSL)
#define UP_XR ((UP_KR + UP_KSL - 1) / UP_KSL)   /* the rows a slice finishes */
UP_SG __attribute__((reqd_work_group_size(WG_UP * UP_KSL, 1, 1)))
__kernel void q4_hc_up_mix(__global const uint* restrict ctrl, __global const float* restrict down_f32,
                           __global const ushort* restrict up, __global const ushort* restrict xn,
                           __global ushort* restrict x, __global float* restrict inj) {
  const uint g = get_group_id(0);
  const uint m0 = get_group_id(1) * UP_KR;
  const uint lid = get_local_id(0);
  const uint nact = n_rows(ctrl);
  if (m0 >= nact) return;   // uniform
  const uint nr = min((uint)UP_KR, nact - m0);
#if !UP_ACT
  __local float a[UP_KR * LOW];
#endif
  __local float tg[UP_KR][LOW / 32][WG_UP], sg[LOW / 32][WG_UP];
  __local float p[UP_KR][WG_UP];
  __global const float* restrict d = down_f32 + (size_t)m0 * UP_DOWN;
  const uint q = lid / WG_UP, l = lid % WG_UP;   // the K slice; l: the (stream, column) lane of the _B form
  const uint s = l / 16, ci = l % 16;
  const uint c = g * 16 + ci, n = s * HIDDEN + c;
  __global const uchar* restrict tile = (__global const uchar*)up + (size_t)(n / 16) * LOW * 16;
  __global const half* restrict sc = (__global const half*)((__global const uchar*)up + (size_t)LOW * HCN);
  uchar16 pw0[UP_NG], pw1[UP_NG];
  float psc[UP_NG];
  float xv[UP_XR];   // read before the chain: its latency under the weights'
  for (uint i = 0; i < UP_XR; ++i) {
    const uint r = q + i * UP_KSL;
    xv[i] = r < nr ? bf16f(xn[(size_t)(m0 + r) * HCN + n]) : 0.0f;
  }
  for (uint i = 0; i < UP_NG; ++i) {
    const uint kg = q + i * UP_KSL;
    pw0[i] = intel_sub_group_block_read_uc16(tile + kg * 512);
    pw1[i] = intel_sub_group_block_read_uc16(tile + kg * 512 + 256);
    psc[i] = vload_half((size_t)kg * HCN + n, sc);
  }
#if UP_ACT   // the down's activations (_A): each sub-group reads its k-groups' from down_f32, no SLM copy
  float da0[UP_NG][UP_KR], da1[UP_NG][UP_KR];
  for (uint i = 0; i < UP_NG; ++i)
    for (uint r = 0; r < UP_KR; ++r) {
      const uint kg = q + i * UP_KSL;
      da0[i][r] = r < nr ? d[(size_t)r * UP_DOWN + kg * 32 + ci] : 0.0f;
      da1[i][r] = r < nr ? d[(size_t)r * UP_DOWN + kg * 32 + 16 + ci] : 0.0f;
    }
#else
  for (uint jj = lid; jj < UP_KR * LOW; jj += WG_UP * UP_KSL) {
    const uint r = jj / LOW;
    a[jj] = r < nr ? UP_A(d[(size_t)r * UP_DOWN + jj % LOW]) : 0.0f;
  }
#endif
#if UP_INJECT
  if (g == 0 && lid < nr * HC)
    inj[(m0 + lid / HC) * HC + lid % HC] = UP_INJ(d[(size_t)(lid / HC) * UP_DOWN + LOW + lid % HC]);
#else
  (void)inj;
#endif
#if !UP_ACT
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  for (uint i = 0; i < UP_NG; ++i) {
    const uint kg = q + i * UP_KSL;
    const float16 w0 = convert_float16(as_char16(pw0[i])), w1 = convert_float16(as_char16(pw1[i]));
    // fma32b's chain for every row at once (k outer, the rows inner: UP_KR independent chains in flight), each row's
    // in fma32b's order
    float a0[UP_KR], a1[UP_KR], t[UP_KR];
    for (uint r = 0; r < UP_KR; ++r) {
#if UP_ACT
      a0[r] = da0[i][r];
      a1[r] = da1[i][r];
#else
      a0[r] = a[r * LOW + kg * 32 + ci];
      a1[r] = a[r * LOW + kg * 32 + 16 + ci];
#endif
      t[r] = 0.0f;
    }
#define UP_RK(v, j, w) for (uint r = 0; r < UP_KR; ++r) t[r] = fma(sub_group_broadcast(v[r], j), w, t[r])
    UP_RK(a0, 0, w0.s0); UP_RK(a0, 1, w0.s1); UP_RK(a0, 2, w0.s2); UP_RK(a0, 3, w0.s3); UP_RK(a0, 4, w0.s4);
    UP_RK(a0, 5, w0.s5); UP_RK(a0, 6, w0.s6); UP_RK(a0, 7, w0.s7); UP_RK(a0, 8, w0.s8); UP_RK(a0, 9, w0.s9);
    UP_RK(a0, 10, w0.sa); UP_RK(a0, 11, w0.sb); UP_RK(a0, 12, w0.sc); UP_RK(a0, 13, w0.sd); UP_RK(a0, 14, w0.se);
    UP_RK(a0, 15, w0.sf); UP_RK(a1, 0, w1.s0); UP_RK(a1, 1, w1.s1); UP_RK(a1, 2, w1.s2); UP_RK(a1, 3, w1.s3);
    UP_RK(a1, 4, w1.s4); UP_RK(a1, 5, w1.s5); UP_RK(a1, 6, w1.s6); UP_RK(a1, 7, w1.s7); UP_RK(a1, 8, w1.s8);
    UP_RK(a1, 9, w1.s9); UP_RK(a1, 10, w1.sa); UP_RK(a1, 11, w1.sb); UP_RK(a1, 12, w1.sc); UP_RK(a1, 13, w1.sd);
    UP_RK(a1, 14, w1.se); UP_RK(a1, 15, w1.sf);
#undef UP_RK
    for (uint r = 0; r < UP_KR; ++r)
      if (r < nr) tg[r][kg][l] = t[r];
    sg[kg][l] = psc[i];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = 0; i < UP_XR; ++i) {
    const uint r = q + i * UP_KSL;
    if (r < nr) {
      float acc = 0.0f;
      for (uint kg = 0; kg < LOW / 32; ++kg) acc = fma(tg[r][kg][l], sg[kg][l], acc);
      const float gv = rf(sigmoid_t(rf(acc)));
      p[r][l] = rf(gv * xv[i]);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lid; i < nr * 16; i += WG_UP * UP_KSL) {
    const uint r = i / 16, cj = i % 16;
    x[(size_t)(m0 + r) * HIDDEN + g * 16 + cj] =
        rne_bf16((((p[r][cj] + p[r][16 + cj]) + p[r][32 + cj]) + p[r][48 + cj]) / 4.0f);
  }
}
#else
UP_SG __attribute__((reqd_work_group_size(WG_UP, 1, 1)))
__kernel void q4_hc_up_mix(__global const uint* restrict ctrl, __global const float* restrict down_f32,
                           __global const ushort* restrict up, __global const ushort* restrict xn,
                           __global ushort* restrict x, __global float* restrict inj) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  if (m >= n_rows(ctrl)) return;   // uniform
  __local float a[LOW];
  __local float p[WG_UP];
  __global const float* restrict d = down_f32 + (size_t)m * UP_DOWN;
#if UP_PF
  // UP_PF (_P<n>, the int8 _B form): the first UP_PF k-groups' weight tiles and scales are read before the 320
  // activations are computed, so their memory latency runs under the SiLUs; the arithmetic and its order are the _B
  // form's (bitwise).
  const uint s = lid / 16, ci = lid % 16;
  const uint c = g * 16 + ci, n = s * HIDDEN + c;
  __global const uchar* restrict tile = (__global const uchar*)up + (size_t)(n / 16) * LOW * 16;
  __global const half* restrict sc = (__global const half*)((__global const uchar*)up + (size_t)LOW * HCN);
  uchar16 pw0[UP_PF], pw1[UP_PF];
  float psc[UP_PF];
  const float xv = bf16f(xn[(size_t)m * HCN + n]);   // read with the weights: its latency under theirs
  for (uint kg = 0; kg < UP_PF; ++kg) {
    pw0[kg] = intel_sub_group_block_read_uc16(tile + kg * 512);
    pw1[kg] = intel_sub_group_block_read_uc16(tile + kg * 512 + 256);
    psc[kg] = vload_half((size_t)kg * HCN + n, sc);
  }
  for (uint jj = lid; jj < LOW; jj += WG_UP) a[jj] = UP_A(d[jj]);
#if UP_INJECT
  if (g == 0 && lid < HC) inj[m * HC + lid] = UP_INJ(d[LOW + lid]);
#else
  (void)inj;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc = 0.0f;
  for (uint kg = 0; kg < LOW / 32; ++kg) {
    float t = 0.0f;
    const bool pre = kg < UP_PF;
    const float16 w0 = pre ? convert_float16(as_char16(pw0[kg % UP_PF])) : up_i8_16k(tile + kg * 512);
    const float16 w1 = pre ? convert_float16(as_char16(pw1[kg % UP_PF])) : up_i8_16k(tile + kg * 512 + 256);
    __local const float* ak = a + kg * 32;
    t = fma32b(ak, w0, w1, t);
    acc = fma(t, pre ? psc[kg % UP_PF] : vload_half((size_t)kg * HCN + n, sc), acc);
  }
#else
  for (uint jj = lid; jj < LOW; jj += WG_UP) a[jj] = UP_A(d[jj]);
#if UP_INJECT
  if (g == 0 && lid < HC) inj[m * HC + lid] = UP_INJ(d[LOW + lid]);
#else
  (void)inj;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint s = lid / 16, ci = lid % 16;   // _B: sub-group s, lane ci
  const uint c = g * 16 + ci, n = s * HIDDEN + c;
#endif
#if UP_PF
#elif UP_I8
  float acc = 0.0f;
#if UP_BLK
  __global const uchar* restrict tile = (__global const uchar*)up + (size_t)(n / 16) * LOW * 16;   // the sub-group's
#else
  __global const char* restrict tile = (__global const char*)up + (size_t)(n / 16) * LOW * 16 + n % 16;
#endif
  __global const half* restrict sc = (__global const half*)((__global const uchar*)up + (size_t)LOW * HCN);
  for (uint kg = 0; kg < LOW / 32; ++kg) {   // kg: the 32-k group (g is the work-group)
    float t = 0.0f;
#if UP_BLK
    const float16 w0 = up_i8_16k(tile + kg * 512), w1 = up_i8_16k(tile + kg * 512 + 256);
    t = fma32b(a + kg * 32, w0, w1, t);
#else
    for (uint i = 0; i < 32; ++i) t = fma(a[kg * 32 + i], (float)tile[(size_t)(kg * 32 + i) * 16], t);
#endif
    acc = fma(t, vload_half((size_t)kg * HCN + n, sc), acc);
  }
#else
  float acc = 0.0f;
#if UP_BLK
  __global const ushort* restrict tile = up + (size_t)(n / 16) * K8 * 128;   // the sub-group's
  for (uint k8 = 0; k8 < K8; ++k8) acc = fma8(a + k8 * 8, up_bf16_8k(tile + k8 * 128), acc);
#else
  __global const ushort* restrict tile = up + (size_t)(n / 16) * K8 * 128 + n % 16;
  for (uint k8 = 0; k8 < K8; ++k8)
    for (uint i = 0; i < 8; ++i) acc = fma(a[k8 * 8 + i], bf16f(tile[(size_t)k8 * 128 + i * 16]), acc);
#endif
#endif
  const float gv = rf(sigmoid_t(rf(acc)));
#if UP_PF
  p[lid] = rf(gv * xv);
#else
  p[lid] = rf(gv * bf16f(xn[(size_t)m * HCN + n]));
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) x[(size_t)m * HIDDEN + c] = rne_bf16((((p[lid] + p[16 + lid]) + p[32 + lid]) + p[48 + lid]) / 4.0f);
}
#endif  // UP_ROWS / UP_KSL
#endif  // UP_DOWN

// ---------------------------------------------------------------------------------------------------------------
#ifdef HC_DOWN_I8
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef DN_KS
#error "q4_hc_down_i8: DN_KS (the sub-groups splitting a tile's K) must be defined"
#endif
#ifndef DN_ACT
#define DN_ACT 0
#endif
#define DN_N HC_DOWN_I8
#define DN_G (HCN / 32 / DN_KS)   /* groups of 32 k a sub-group */
#if (HCN / 32) % DN_KS != 0 || (DN_KS & (DN_KS - 1)) != 0 || DN_N % 16 != 0
#error "q4_hc_down_i8: DN_KS must be a power of two dividing K / 32, N whole 16-column tiles"
#endif
// DN_MR (the _R<MR> builds): a work-group DN_MR of the M rows, grid (N / 16, M / DN_MR). The grid is only N / 16 = 16..21
// work-groups, each looping over every row, so at the 16-row list the launch is a few work-groups' row loops; split by
// rows it fills the card. A row's chain and tree are the one-group build's, so every row is bitwise.
#ifndef DN_MR
#define DN_MR M
#endif
// DN_DPAS (on by default, at most 16 rows a work-group: two 8-row operands sharing the weights past 8 rows): a
// group's two 16-k dots of every row on the bf16 DPAS (the int8 weights and the bf16 activations exact as bf16
// operands, the products exact), then acc = fma(t, scale, acc) a group as the scalar chain does; only the fp32 order
// inside a group's 32 terms differs from that chain (the matrix engine's). A row's DPAS dot does not depend on the
// rows beside it, so every list - the plain step, 2..4, 5..8 and 16 rows - computes a row's bits alike. DN_DPAS=0
// (_SC): the scalar chain, qwen4exp_kernels_test --bench-hc-dpas's reference.
#ifndef DN_DPAS
#define DN_DPAS 1
#endif
#if DN_DPAS && DN_MR > 16
#error "q4_hc_down_i8 DN_DPAS: at most 16 rows a work-group (two DPAS operands)"
#endif
#if M % DN_MR != 0
#error "q4_hc_down_i8: DN_MR must divide M"
#endif
//   w    int8 tiles {K 10240, N}, then fp16 scales [320][N]      x  bf16 [M][10240] (xn)      out  fp32 [M][N]
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(16 * DN_KS, 1, 1)))
__kernel void q4_hc_down_i8(__global const uchar* restrict w, __global const ushort* restrict x,
                            __global float* restrict out) {
  __local float red[DN_KS][DN_MR][16];
  const uint lane = get_sub_group_local_id();
  const uint q = get_sub_group_id();
  const uint n = get_group_id(0) * 16 + lane;
  const uint g0 = q * DN_G;
  const uint r0 = get_group_id(1) * DN_MR;   // the work-group's first row
  x += (size_t)r0 * HCN;
  out += (size_t)r0 * DN_N;
  __global const uchar* tile = w + (size_t)get_group_id(0) * HCN * 16 + (size_t)g0 * 512;
  __global const half* restrict sc = (__global const half*)(w + (size_t)HCN * DN_N);
  float acc[DN_MR];
#if DN_DPAS
#define DN_R0 (DN_MR < 8 ? DN_MR : 8)   /* the rows of the first operand; the second holds rows 8.. */
  float8 av = (float8)(0.0f);   // row r in element r (rows past DN_MR stay 0)
#if DN_MR > 8
  float8 av1 = (float8)(0.0f);   // row 8 + r in element r
#endif
  for (uint g = g0; g < g0 + DN_G; ++g, tile += 512) {
    // B: the group's 32 k of column `lane` (two block reads of 16 k), int8 -> bf16 exactly (|q| <= 128 has 8 bits)
    const ushort16 b0 =
        convert_ushort16(as_uint16(convert_float16(as_char16(intel_sub_group_block_read_uc16(tile)))) >> 16);
    const ushort16 b1 =
        convert_ushort16(as_uint16(convert_float16(as_char16(intel_sub_group_block_read_uc16(tile + 256)))) >> 16);
    const float sv = vload_half((size_t)g * DN_N + n, sc);
    // A: the rows' 16 k a lane each (lane = k)
    short8 a0 = (short8)(0), a1 = (short8)(0);
    __attribute__((opencl_unroll_hint))
    for (uint m = 0; m < DN_R0; ++m) {
      ((short*)&a0)[m] = as_short(intel_sub_group_block_read_us(x + (size_t)m * HCN + g * 32));
      ((short*)&a1)[m] = as_short(intel_sub_group_block_read_us(x + (size_t)m * HCN + g * 32 + 16));
    }
    float8 t = intel_sub_group_bf16_bf16_matrix_mad_k16(a0, as_int8(b0), (float8)(0.0f));
    t = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, as_int8(b1), t);
    av = fma(t, (float8)(sv), av);
#if DN_MR > 8
    short8 c0 = (short8)(0), c1 = (short8)(0);
    __attribute__((opencl_unroll_hint))
    for (uint m = 8; m < DN_MR; ++m) {
      ((short*)&c0)[m - 8] = as_short(intel_sub_group_block_read_us(x + (size_t)m * HCN + g * 32));
      ((short*)&c1)[m - 8] = as_short(intel_sub_group_block_read_us(x + (size_t)m * HCN + g * 32 + 16));
    }
    float8 t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(c0, as_int8(b0), (float8)(0.0f));
    t1 = intel_sub_group_bf16_bf16_matrix_mad_k16(c1, as_int8(b1), t1);
    av1 = fma(t1, (float8)(sv), av1);
#endif
  }
  {
    float avs[16];
    vstore8(av, 0, avs);
#if DN_MR > 8
    vstore8(av1, 1, avs);
#endif
    for (uint m = 0; m < DN_MR; ++m) acc[m] = avs[m];
  }
#undef DN_R0
#else
  for (uint m = 0; m < DN_MR; ++m) acc[m] = 0.0f;
  for (uint g = g0; g < g0 + DN_G; ++g, tile += 512) {
    const float16 w0 = convert_float16(as_char16(intel_sub_group_block_read_uc16(tile)));
    const float16 w1 = convert_float16(as_char16(intel_sub_group_block_read_uc16(tile + 256)));
    const float sv = vload_half((size_t)g * DN_N + n, sc);
    for (uint m = 0; m < DN_MR; ++m) {
      const ushort16 x0 = vload16(0, x + (size_t)m * HCN + g * 32);
      const ushort16 x1 = vload16(0, x + (size_t)m * HCN + g * 32 + 16);
      float t = 0.0f;
      t = fma(w0.s0, bf16f(x0.s0), t); t = fma(w0.s1, bf16f(x0.s1), t);
      t = fma(w0.s2, bf16f(x0.s2), t); t = fma(w0.s3, bf16f(x0.s3), t);
      t = fma(w0.s4, bf16f(x0.s4), t); t = fma(w0.s5, bf16f(x0.s5), t);
      t = fma(w0.s6, bf16f(x0.s6), t); t = fma(w0.s7, bf16f(x0.s7), t);
      t = fma(w0.s8, bf16f(x0.s8), t); t = fma(w0.s9, bf16f(x0.s9), t);
      t = fma(w0.sa, bf16f(x0.sa), t); t = fma(w0.sb, bf16f(x0.sb), t);
      t = fma(w0.sc, bf16f(x0.sc), t); t = fma(w0.sd, bf16f(x0.sd), t);
      t = fma(w0.se, bf16f(x0.se), t); t = fma(w0.sf, bf16f(x0.sf), t);
      t = fma(w1.s0, bf16f(x1.s0), t); t = fma(w1.s1, bf16f(x1.s1), t);
      t = fma(w1.s2, bf16f(x1.s2), t); t = fma(w1.s3, bf16f(x1.s3), t);
      t = fma(w1.s4, bf16f(x1.s4), t); t = fma(w1.s5, bf16f(x1.s5), t);
      t = fma(w1.s6, bf16f(x1.s6), t); t = fma(w1.s7, bf16f(x1.s7), t);
      t = fma(w1.s8, bf16f(x1.s8), t); t = fma(w1.s9, bf16f(x1.s9), t);
      t = fma(w1.sa, bf16f(x1.sa), t); t = fma(w1.sb, bf16f(x1.sb), t);
      t = fma(w1.sc, bf16f(x1.sc), t); t = fma(w1.sd, bf16f(x1.sd), t);
      t = fma(w1.se, bf16f(x1.se), t); t = fma(w1.sf, bf16f(x1.sf), t);
      acc[m] = fma(t, sv, acc[m]);
    }
  }
#endif
  for (uint m = 0; m < DN_MR; ++m) red[q][m][lane] = acc[m];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = DN_KS / 2; stride > 0; stride >>= 1) {
    if (q < stride)
      for (uint m = 0; m < DN_MR; ++m) red[q][m][lane] += red[q + stride][m][lane];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#if DN_ACT   // _A: the up-mix's a_j and inject values (columns 324.. are padding, left raw); sub-group m writes row m
  for (uint m = q; m < DN_MR; m += DN_KS) {
    const float v = red[0][m][lane];
    out[(size_t)m * DN_N + n] = n < LOW ? hc_act(v) : n < LOW + HC ? hc_inj(v) : v;
  }
#else
  if (q == 0)
    for (uint m = 0; m < DN_MR; ++m) out[(size_t)m * DN_N + n] = red[0][m][lane];
#endif
}
#endif  // HC_DOWN_I8

// ---------------------------------------------------------------------------------------------------------------
#ifdef HC_SLAB_I8
#define SL_N HC_SLAB_I8
#if SL_N % 16 != 0
#error "q4_hc_slab_i8: N must be whole 16-column tiles"
#endif
//   w    int8 tiles {K 10240, N}, then fp16 scales [320][N]      out  bf16 [K][ns] row-major (pf_gemm's B operand)
__attribute__((reqd_work_group_size(16, 1, 1)))
__kernel void q4_hc_slab_i8(__global const uchar* restrict w, __global ushort* restrict out, const uint n0,
                            const uint ns) {
  const uint lane = get_local_id(0);
  const uint t = get_group_id(0);
  const uint k8 = get_group_id(1);
  __global ushort* restrict o = out + (size_t)(k8 * 8) * ns + t * 16 + lane;
  if (n0 + t * 16 >= SL_N) {   // uniform per work-group (N % 16 == 0)
    for (uint i = 0; i < 8; ++i) o[(size_t)i * ns] = (ushort)0;
    return;
  }
  const uint n = n0 + t * 16 + lane;
  __global const char* restrict tile = (__global const char*)w + (size_t)(n / 16) * HCN * 16 + n % 16;
  __global const half* restrict sc = (__global const half*)(w + (size_t)HCN * SL_N);
  const float sv = vload_half((size_t)(k8 / 4) * SL_N + n, sc);   // 8 k of one 32-k group
  for (uint i = 0; i < 8; ++i) o[(size_t)i * ns] = rne_bf16((float)tile[(size_t)(k8 * 8 + i) * 16] * sv);
}
#endif  // HC_SLAB_I8
