// kol_prep.cl - Kolibri-1's between-GEMV kernels. Three families, each compiled only when
// its defines are given (one binary per family and shape):
//
//   kol_norm_finish(sumsq, resid, w, x)                    NORM_G   grid (NORM_WGS, M), WG 256
//   kol_post_add(sumsq_a, a, w, resid, sumsq_out)          POST_G   grid (POST_G, M),   WG 256
//   kol_attn_prep(ctrl, partials, qkn, rope, attn_q,       QKV_N    grid (Q + 2 KV heads, M), WG 128
//                 kv_k, kv_v)                                    LFM3: grid (1, M), WG 16 (Q + 2 KV heads)
//
// The reference is tools/oracle/kolibri_ref.py, op for op; tests/kernels/kolibri_ref.h
// repeats every chain below - edit the two together. The rounding discipline is prep.cl's: a linear's
// split-K partials summed in fp32 and rounded to bf16 once, every elementwise op widened to fp32 and
// rounded. Kolibri's norm is PLAIN w with x̂ rounded first: `w * bf16(x * rsqrt(mean(x²) + eps))` -
// two roundings, not prep.cl's one.
//
// **The sandwich**: x += post_attn_norm(attn(...)) and
// x += post_ffn_norm(moe(...)) - the post norms normalise the sub-block's OWN bf16 output before the
// add. So a sub-block's output is never folded into the residual directly: prep.cl's prep_res_fold
// with ZERO_RESID writes it (o_proj's partials) or re-reads it (the MoE output, SP0) into its own row
// and reduces its Σ², and kol_post_add normalises it, adds, and reduces the new residual's Σ² for the
// next norm.
//
// **No sub-group function anywhere in this file** but LFM3's kol_attn_prep.
//
// LFM3 (LFM3's text model, d1-Omni-2B; undefined on every other command line): KOL_EPS 1e-5 from the command line,
// and kol_attn_prep in LFM3's form - q||k||v||gate (the per-head output gate's Q_HEADS columns after v) at row pitch
// QKV_LD, RoPE in every attention layer from the layer kind's table (the full layers' zero-tail partial table: its
// unrotated dims read cos 1, sin 0), `q·cos + rot(q)·sin` in fp32 with ONE rounding (no contraction: the products
// rounded to fp32, then added), the keys at row pos + m (the pass's own buffer, no ring), and each row's head gate
// rne(sigmoid(rne(x))) into `gate_out` [M][Q_HEADS], q into `attn_q` as bf16; one sub-group a head (the form's comment
// at its kernel). With PART_BF16 (LFM3's W8A8 pass) q||k||v||gate arrives as the GEMM's bf16 store, the same words.
//
// LFM2 (with LFM3: d1-Omni-2B's audio encoder, an LFM2; undefined on every other command line): kol_attn_prep in the
// same one-sub-group-a-head form at head_dim 96 - q||k||v alone (no gate columns, no gate output), the per-head norm's
// Σ² over 96 dims, and RoPE over the whole head as torch computes it on bf16 tensors, three roundings:
// rne(rne(q·cos) + rne(rot(q)·sin)), rot pairing dim d with d + 48, from a table [max_len][2][48] of bf16 values.
//
// SEGS (with LFM3, not LFM2; undefined on every other command line): a pass holds several sequences one after another
// and `seg` (the last argument, u32 [rows][4]) names each row's: seg[4 r] is the first row of row r's sequence, and
// RoPE is read at r - seg[4 r] - every sequence starts at position 0, as in its own pass. The cache rows stay r.
#ifdef LFM3
#pragma OPENCL FP_CONTRACT OFF
#endif
#ifndef M
#define M 1
#endif
#ifndef K
#define K 2560              /* hidden */
#endif
#ifndef KOL_EPS
#define KOL_EPS 1e-6f
#endif

#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
// One element of Kolibri's RMSNorm: rne(f32(rne(x · rstd)) · w).
inline ushort kol_norm_elem(float x, float rstd, float w) { return rne_bf16(rf(x * rstd) * w); }

// ---------------------------------------------------------------------------------------
// kol_norm_finish - stage B after prep.cl's prep_res_fold (stage A, unchanged):
//   rstd        = 1 / sqrt(Σ_{g ascending} sumsq[g][m] / K + 1e-6)      never rsqrt
//   x[m][k]     = rne(f32(rne(f32(resid[m][k]) · rstd)) · w[k])
#ifdef NORM_G
#ifndef NORM_WGS
#error "kol_norm_finish: NORM_WGS must be defined"
#endif
#define WG_NORM 256
#define NORM_CHUNK ((K + NORM_WGS - 1) / NORM_WGS)
__attribute__((reqd_work_group_size(WG_NORM, 1, 1)))
__kernel void kol_norm_finish(__global const float* restrict sumsq, __global const ushort* restrict resid,
                              __global const float* restrict norm_w, __global ushort* restrict x_out) {
  const uint w = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  float total = 0.f;
  for (uint g = 0; g < NORM_G; ++g) total += sumsq[(size_t)g * M + m];
  const float rstd = 1.0f / sqrt(total / (float)K + KOL_EPS);
  const __global ushort* rp = resid + (size_t)m * K;
  const uint k0 = w * NORM_CHUNK;
  uint k1 = k0 + NORM_CHUNK;
  if (k1 > K) k1 = K;
  for (uint k = k0 + lid; k < k1; k += WG_NORM)
    x_out[(size_t)m * K + k] = kol_norm_elem(bf16f(rp[k]), rstd, norm_w[k]);
}
#endif  // NORM_G

// ---------------------------------------------------------------------------------------
// kol_post_add - the sandwich's post norm and the residual add, fused with the next norm's stage A.
// `a` is the sub-block's bf16 output [M][K] and `sumsq_a` its POST_G chunk sums (prep_res_fold
// ..._Z or ..._SP0 wrote both); work-group g owns chunk g (K / POST_G columns):
//   rstd_a = 1 / sqrt(Σ_{g ascending} sumsq_a[g][m] / K + 1e-6)
//   n      = rne(f32(rne(f32(a[m][k]) · rstd_a)) · w[k])                post_*_norm(sub-block)
//   r      = rne(f32(resid[m][k]) + f32(n));  resid[m][k] = r              x += ...
//   sumsq_out[g][m] = prep_res_fold's chunk tree over f32(r)²            (same chunking, same tree)
#ifdef POST_G
#define WG_POST 256
#define POST_CHUNK ((K + POST_G - 1) / POST_G)
__attribute__((reqd_work_group_size(WG_POST, 1, 1)))
__kernel void kol_post_add(__global const float* restrict sumsq_a, __global const ushort* restrict a,
                           __global const float* restrict norm_w, __global ushort* restrict resid,
                           __global float* restrict sumsq_out) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  __local float red[WG_POST];
  float total = 0.f;
  for (uint q = 0; q < POST_G; ++q) total += sumsq_a[(size_t)q * M + m];
  const float rstd = 1.0f / sqrt(total / (float)K + KOL_EPS);
  __global ushort* rp = resid + (size_t)m * K;
  const __global ushort* ap = a + (size_t)m * K;
  const uint k0 = g * POST_CHUNK;
  uint k1 = k0 + POST_CHUNK;
  if (k1 > K) k1 = K;
  float acc2 = 0.f;
  for (uint k = k0 + lid; k < k1; k += WG_POST) {
    const ushort n = kol_norm_elem(bf16f(ap[k]), rstd, norm_w[k]);
    const ushort r = rne_bf16(bf16f(rp[k]) + bf16f(n));
    rp[k] = r;
    const float v = bf16f(r);
    acc2 = fma(v, v, acc2);
  }
  red[lid] = acc2;   // a lane with no element contributes an exact 0.0f (prep_res_fold's tree)
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = WG_POST / 2; stride > 0; stride >>= 1) {
    if (lid < stride) red[lid] += red[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) sumsq_out[(size_t)g * M + m] = red[0];
}
#endif  // POST_G

// ---------------------------------------------------------------------------------------
// kol_attn_prep - q / k / v out of the fused q||k||v GEMV: the per-head RMSNorm of q and k, RoPE in the
// sliding layers only (the full layers are NoPE), the cache writes. Grid (Q_HEADS + 2 KV_HEADS, M),
// work-group HD (128), work-item d owns dim d of one head: work-groups 0..Q-1 are q heads, Q.. Q+KV-1
// k heads, the last KV the v heads.
//
//   x_b   = rne(Σ_{s < QKV_S} partials[s][m][col])                    the linear's bf16 output
//   rstd  = 1 / sqrt(tree_d(fma(x_b, x_b, 0)) / 128 + 1e-6)              q, k: per head (128-lane tree)
//   y     = rne(f32(rne(x_b · rstd)) · w_qk[d])                          q_norm / k_norm, plain w
//   SLIDING: y = rne(f32(rne(y · cos)) + f32(rne(rot(y) · sin)))        rot(y)[d] = d < 64 ? -y[d+64] : y[d-64]
//   q -> attn_q[m][h][d] (fp32 of a bf16 value); k -> kv_k[row][j][d]; v = x_b -> kv_v[row][j][d]
//   row = SLIDING ? (pos + m) & (RING - 1) : pos + m                     the ring / the growing cache
//
// `qkn` is the layer's q_norm [128] then k_norm [128] (fp32, loader::KolLayer::norms + 4 hidden);
// `rope` the RoPE table [max_len][2][64] (read only when SLIDING).
#ifdef QKV_N
#ifndef QKV_S
#error "kol_attn_prep: QKV_S (the fused GEMV's split-K) must be defined"
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "kol_attn_prep: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#if !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(HD) || !defined(SLIDING) || !defined(RING)
#error "kol_attn_prep: Q_HEADS, KV_HEADS, HD, SLIDING and RING must be defined"
#endif
#ifdef LFM3
#ifdef LFM2
#if QKV_N != (Q_HEADS + 2 * KV_HEADS) * HD || !defined(QKV_LD) || QKV_S != 1 || SLIDING || RING
#error "kol_attn_prep LFM2: q||k||v, (Q_HEADS + 2 KV_HEADS) x HD wide at pitch QKV_LD, S 1, no ring"
#endif
#if HD != 96 || defined(PART_BF16)
#error "kol_attn_prep LFM2: head_dim 96, over the GEMM's fp32 sums"
#endif
#else
#if QKV_N != (Q_HEADS + 2 * KV_HEADS) * HD + Q_HEADS || !defined(QKV_LD) || QKV_S != 1 || SLIDING || RING
#error "kol_attn_prep LFM3: q||k||v||gate, (Q_HEADS + 2 KV_HEADS) x HD + Q_HEADS wide at pitch QKV_LD, S 1, no ring"
#endif
#if HD != 128 || Q_HEADS > 16
#error "kol_attn_prep LFM3: head_dim 128, at most 16 gates (one a lane)"
#endif
#endif
#if defined(SEGS) && defined(LFM2)
#error "kol_attn_prep SEGS: LFM3's text form"
#endif
// LFM3's form: one sub-group a head (sub-groups 0..Q-1 the q heads, then the k heads, then the v heads), grid (1, M),
// one row a work-group; lane l holds dims l + 16 j in its j-th value. The 128-lane tree's pairs are kept: d + 64,
// d + 32, d + 16 in the lane's registers, then d + 8 .. d + 1 across the lanes (xor shuffles: the two lanes of a pair
// add the same two values) - the per-head sums, and so every output, the one-head-a-work-group form's bytes. q goes out
// as bf16 (attn_q [M][Q_HEADS][HD]); the first v head's sub-group writes the row's gates (lane = head).
// LFM2 (head_dim 96): a lane holds 6 values, read and written as blocks of 4 and 2; the Σ² pairs are d + 48 in the
// lane's registers, then the lane's three sums in order ((d, d + 16), d + 32), then d + 8 .. d + 1 across the lanes.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define HALF (HD / 2)
#define HJ (HD / 16)   /* values a lane holds */
#ifdef PART_BF16
// the W8A8 GEMM's bf16 store of q||k||v||gate (rne of the sum: the word rf() makes of the fp32 sums below)
#define PART_T ushort
inline void head_in(__global const ushort* restrict p, size_t at, float* x) {
  ushort t[HJ];
  vstore8(intel_sub_group_block_read_us8(p + at), 0, t);
#pragma unroll
  for (uint j = 0; j < HJ; ++j) x[j] = bf16f(t[j]);
}
inline float gate_in(__global const ushort* restrict p, size_t at) { return bf16f(p[at]); }
#else
#define PART_T float
inline void head_in(__global const float* restrict p, size_t at, float* x) {
  float t[HJ];
#ifdef LFM2
  vstore4(as_float4(intel_sub_group_block_read4((const __global uint*)(p + at))), 0, t);
  vstore2(as_float2(intel_sub_group_block_read2((const __global uint*)(p + at + 64))), 2, t);
#else
  vstore8(as_float8(intel_sub_group_block_read8((const __global uint*)(p + at))), 0, t);
#endif
#pragma unroll
  for (uint j = 0; j < HJ; ++j) x[j] = rf(t[j]);
}
inline float gate_in(__global const float* restrict p, size_t at) { return rf(p[at]); }
#endif
// A head's HJ values a lane, out
#ifdef LFM2
#define head_out(p, t) do { intel_sub_group_block_write_us4((p), vload4(0, (t))); intel_sub_group_block_write_us2((p) + 64, vload2(2, (t))); } while (0)
#else
#define head_out(p, t) intel_sub_group_block_write_us8((p), vload8(0, (t)))
#endif
#ifdef LFM2
#define GATE_ARG
#else
#define GATE_ARG , __global float* restrict gate_out
#endif
#ifdef SEGS
#define ROPE_ROW (row - seg[4u * row])   /* the row's position in its sequence */
#else
#define ROPE_ROW row
#endif
__attribute__((reqd_work_group_size(16 * (Q_HEADS + 2 * KV_HEADS), 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void kol_attn_prep(__global const uint* restrict ctrl, __global const PART_T* restrict partials,
                            __global const float* restrict qkn, __global const float* restrict rope,
                            __global ushort* restrict attn_q, __global ushort* restrict kv_k,
#ifdef SEGS
                            __global ushort* restrict kv_v GATE_ARG, __global const uint* restrict seg) {
#else
                            __global ushort* restrict kv_v GATE_ARG) {
#endif
  const uint sg = get_sub_group_id(), l = get_sub_group_local_id();
  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  const uint kind = sg < Q_HEADS ? 0u : (sg < Q_HEADS + KV_HEADS ? 1u : 2u);   // q, k, v
  const uint h = kind == 0 ? sg : (kind == 1 ? sg - Q_HEADS : sg - Q_HEADS - KV_HEADS);
  const size_t col = (size_t)(kind == 0 ? 0 : (kind == 1 ? Q_HEADS * HD : (Q_HEADS + KV_HEADS) * HD)) +
                     (size_t)h * HD;
  const uint m = get_group_id(1);
  if (m >= n_act) return;   // uniform across the work-group
  const size_t row = (size_t)(pos + m);
  float xb[HJ];
  head_in(partials, (size_t)m * QKV_LD + col, xb);
  ushort out[HJ];
  if (kind == 2) {   // v: the linear's output, no norm, no rotation; the gates: rne(sigmoid(rne(x))) after v
#pragma unroll
    for (uint j = 0; j < HJ; ++j) out[j] = rne_bf16(xb[j]);
    head_out(kv_v + (row * KV_HEADS + h) * HD, out);
#ifndef LFM2
    if (h == 0 && l < Q_HEADS) {
      const float g = gate_in(partials, (size_t)m * QKV_LD + (Q_HEADS + 2 * KV_HEADS) * HD + l);
      gate_out[(size_t)m * Q_HEADS + l] = rf(1.0f / (1.0f + exp(-g)));
    }
#endif
    return;
  }
  float w[HJ], s[HJ];
#ifdef LFM2
  vstore4(as_float4(intel_sub_group_block_read4((const __global uint*)(qkn + (kind == 0 ? 0 : HD)))), 0, w);
  vstore2(as_float2(intel_sub_group_block_read2((const __global uint*)(qkn + (kind == 0 ? 0 : HD) + 64))), 2, w);
#else
  vstore8(as_float8(intel_sub_group_block_read8((const __global uint*)(qkn + (kind == 0 ? 0 : HD)))), 0, w);
#endif
#pragma unroll
  for (uint j = 0; j < HJ; ++j) s[j] = fma(xb[j], xb[j], 0.0f);
#ifdef LFM2
#pragma unroll
  for (uint j = 0; j < 3u; ++j) s[j] += s[j + 3u];   // d + 48
  float t = (s[0] + s[1]) + s[2];
#else
#pragma unroll
  for (uint j = 0; j < 4u; ++j) s[j] += s[j + 4u];   // the tree's strides 64, 32, 16
#pragma unroll
  for (uint j = 0; j < 2u; ++j) s[j] += s[j + 2u];
  float t = s[0] + s[1];
#endif
#pragma unroll
  for (uint x = 8u; x > 0u; x >>= 1) t += sub_group_shuffle_xor(t, x);   // 8, 4, 2, 1
  const float rstd = 1.0f / sqrt(t / (float)HD + KOL_EPS);
  float y[HJ];
#pragma unroll
  for (uint j = 0; j < HJ; ++j) y[j] = bf16f(kol_norm_elem(xb[j], rstd, w[j]));
  // RoPE from the layer kind's table [max_len][2][HALF]: dim l + 16 j's cos / sin at l + 16 (j % (HJ / 2))
  const __global float* restrict cs = rope + ROPE_ROW * 2 * HALF;
  float c[HJ / 2], sn[HJ / 2];
#ifdef LFM2
#pragma unroll
  for (uint j = 0; j < HJ / 2; ++j) {
    c[j] = as_float(intel_sub_group_block_read((const __global uint*)(cs + 16u * j)));
    sn[j] = as_float(intel_sub_group_block_read((const __global uint*)(cs + HALF + 16u * j)));
  }
#else
  vstore4(as_float4(intel_sub_group_block_read4((const __global uint*)cs)), 0, c);
  vstore4(as_float4(intel_sub_group_block_read4((const __global uint*)(cs + HALF))), 0, sn);
#endif
#pragma unroll
  for (uint j = 0; j < HJ; ++j) {
    const float rot = j < HJ / 2 ? -y[j + HJ / 2] : y[j - HJ / 2];
    const float yc = y[j] * c[j % (HJ / 2)], rs = rot * sn[j % (HJ / 2)];
#ifdef LFM2
    out[j] = rne_bf16(rf(yc) + rf(rs));
#else
    out[j] = rne_bf16(yc + rs);
#endif
  }
  if (kind == 0)
    head_out(attn_q + ((size_t)m * Q_HEADS + h) * HD, out);
  else
    head_out(kv_k + (row * KV_HEADS + h) * HD, out);
}
#else  // LFM3
#if QKV_N != (Q_HEADS + 2 * KV_HEADS) * HD
#error "kol_attn_prep: q||k||v is (Q_HEADS + 2 KV_HEADS) x HD wide"
#endif
#if SLIDING && (RING == 0 || (RING & (RING - 1)) != 0)
#error "kol_attn_prep: the sliding ring is a power of two"
#endif
#ifndef ROPE
#define ROPE SLIDING
#endif
#define HALF (HD / 2)
inline float qkv_sum(__global const float* restrict p, uint m, size_t col) {
  float v = 0.0f;
  for (uint s = 0; s < QKV_S; ++s) v += p[((size_t)s * M + m) * QKV_N + col];
  return v;
}
__attribute__((reqd_work_group_size(HD, 1, 1)))
__kernel void kol_attn_prep(__global const uint* restrict ctrl, __global const float* restrict partials,
                            __global const float* restrict qkn, __global const float* restrict rope,
                            __global float* restrict attn_q, __global ushort* restrict kv_k,
                            __global ushort* restrict kv_v
#ifdef Q3_BATCH_SLOTS
                            , __global const uint* restrict slot_table, ulong kv_pos_stride
#endif
                            ) {
  const uint wg = get_group_id(0);
  const uint m = get_group_id(1);
  const uint d = get_local_id(0);
  __local float xs[HD];
  __local float red[HD];
#ifndef Q3_BATCH_SLOTS
  const uint pos = ctrl[CTRL_POS];
#endif
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;   // uniform across the work-group

  const uint kind = wg < Q_HEADS ? 0u : (wg < Q_HEADS + KV_HEADS ? 1u : 2u);   // q, k, v
  const uint h = kind == 0 ? wg : (kind == 1 ? wg - Q_HEADS : wg - Q_HEADS - KV_HEADS);
  const size_t col = (size_t)(kind == 0 ? 0 : (kind == 1 ? Q_HEADS * HD : (Q_HEADS + KV_HEADS) * HD)) +
                     (size_t)h * HD + d;
  const float xb = rf(qkv_sum(partials, m, col));
#ifdef Q3_BATCH_SLOTS
  const uint bslot = slot_table[m * 2];
  const uint p = slot_table[m * 2 + 1];
  const size_t row = (size_t)bslot * (size_t)kv_pos_stride + (size_t)p;
#else
  const uint p = pos + m;
#if SLIDING
  const size_t row = (size_t)(p & (RING - 1));
#else
  const size_t row = (size_t)p;
#endif
#endif
  if (kind == 2) {   // v: the linear's output, no norm, no rotation
    kv_v[(row * KV_HEADS + h) * HD + d] = rne_bf16(xb);
    return;
  }
  red[d] = fma(xb, xb, 0.0f);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = HD / 2; stride > 0; stride >>= 1) {
    if (d < stride) red[d] += red[d + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rstd = 1.0f / sqrt(red[0] / (float)HD + KOL_EPS);
  const float y = bf16f(kol_norm_elem(xb, rstd, qkn[(kind == 0 ? 0 : HD) + d]));
#if ROPE
  xs[d] = y;
  barrier(CLK_LOCAL_MEM_FENCE);
  const __global float* restrict cs = rope + (size_t)p * 2 * HALF;
  const uint ii = d % HALF;
  const float c = cs[ii], sn = cs[HALF + ii];
  const float rot = d < HALF ? -xs[d + HALF] : xs[d - HALF];
  const ushort out = rne_bf16(rf(y * c) + rf(rot * sn));
#else
  (void)rope;
  (void)xs;
  const ushort out = rne_bf16(y);
#endif
  if (kind == 0)
    attn_q[((size_t)m * Q_HEADS + h) * HD + d] = bf16f(out);
  else
    kv_k[(row * KV_HEADS + h) * HD + d] = out;
}
#endif  // LFM3
#endif  // QKV_N
