// pf_attn_prep.cl -- the widened `attn_prep`: q/k RMSNorm, partial RoPE, and
// the chunk's K/V written into the cache at absolute positions. Grid
// (24 q-heads + 4 kv-heads, C), work-group 256; work-item `i` owns dim `i`, so
// the norm's reduction domain is exactly the work-group.
//
// `src/kernels/attn.cl`'s attn_prep with three differences:
//
//   1. **No `M` in the build.** Every output stride this kernel writes is
//      M-independent (`attn_q`/`attn_gate` are `[.][24*256]`, the KV caches are
//      indexed by absolute position, and the partials row base is
//      `m * QKV_N`), so the row count is the grid's alone.
//   2. `QKV_S` is **1**, not decode's 2: the prefill linears run
//      unsplit, so the fold before the linear's bf16 rounding is one term.
//   3. No `ATTN_BLOCK` / `MAXLEN`: `attn_prep` expands neither.
//
// `if (m >= n_act) return;` is the kernel's own contract -- the
// caller may round the grid up -- and it is uniform across the work-group.
//
// The rounding discipline is attn.cl's: the norm
// widens to fp32, sums squares in fp32 (the 256-lane pairwise tree), uses
// `1.0f / sqrt(mean + 1e-6f)` and never `rsqrt`, multiplies by the fp32
// `(1 + w)` weight the loader baked, rounds back to bf16 and widens again;
// RoPE runs on that fp32 value as one rounded product plus one `fma`;
// `attn_q` keeps the fp32 result and the cached k is `rne_bf16` of it; `kv_v`
// is `rne_bf16(partials)` and is never normed or roped.
//
// **`attn_q` and `attn_gate` are fp32 here**, as decode's `attn_decode`/`attn_reduce` read them.
//
// **`Q_BF16` is a SECOND BINARY.**
// `-D Q_BF16=1` builds `pf_attn_prep_q16`, which the composed path binds (its attention takes bf16 DPAS operands: one
// more `rne_bf16` at the store); the
// unflagged `pf_attn_prep` writes fp32 `attn_q` and fp32 `attn_gate`,
// bit-identical to `attn_prep_M{M}` (tests/prefill/pf_attn_test.cc). Everything above the store
// -- the norm, its tree, the rstd, the RoPE -- is ONE piece of text in both.
//
// Two consequences of `Q_BF16` that are contract, not detail:
//   * `attn_q` is a bf16 `[C][24][256]` buffer (`PrefillScratch::pf_q`), passed
//     through the `__global float*` parameter and cast at the store, so both binaries share ONE argument list.
//   * **the gate is not written at all.** `pf_attn_gate` (pf_attn.cl) reads it
//     straight out of `qkv_partials`, which is still the qkv linear's output at
//     that point in the walk. The argument stays in the signature
//     (the caller passes a null pointer) so the two binaries keep one ABI.

#ifndef CTRL_POS
#error "pf_attn_prep: CTRL_POS must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef CTRL_NACT
#error "pf_attn_prep: CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef QNORM_OFF
#error "pf_attn_prep: QNORM_OFF must be defined (loader/small_layout.h kFaOffQNorm / 4)"
#endif
#ifndef KNORM_OFF
#error "pf_attn_prep: KNORM_OFF must be defined (loader/small_layout.h kFaOffKNorm / 4)"
#endif

// The model's dimensions (model::Qwen35). Unset FA_Q_HEADS / FA_KV_HEADS they are Qwen3.8's.
// Another model's heads (attn.cl's pair), named `_Q<q>KV<kv>` (16 / 2:
// q||k||v 9216).
#ifndef FA_Q_HEADS
#define Q_HEADS 24        /* full-attention q-heads */
#define KV_HEADS 4        /* k/v heads */
#define HD 256            /* head dim, q, k and v alike */
#define QKV_N 14336       /* q||gate (12288) || k (1024) || v (1024) */
#define K_OFF 12288
#define V_OFF 13312
#define ROT_HALF 32       /* partial_rotary_factor 0.25 of 256 -> 64 dims, 32 pairs */
#define ROT_DIM 64
#else
#ifndef FA_KV_HEADS
#error "pf_attn_prep: FA_Q_HEADS needs FA_KV_HEADS"
#endif
#define Q_HEADS FA_Q_HEADS
#define KV_HEADS FA_KV_HEADS
#define HD 256
#define K_OFF (2 * FA_Q_HEADS * HD)                /* q||gate per head */
#define V_OFF (K_OFF + FA_KV_HEADS * HD)
#define QKV_N (V_OFF + FA_KV_HEADS * HD)
#define ROT_HALF 32
#define ROT_DIM 64
#if FA_Q_HEADS % FA_KV_HEADS != 0
#error "pf_attn_prep: q-heads must be a multiple of kv-heads"
#endif
#endif

#define QKV_S 1
#if QKV_S != 1
#error "pf_attn_prep: the prefill path folds ONE slice"
#endif

// 0 = decode's fp32 `attn_q` + fp32 `attn_gate` (the identity
// binary); 1 = the composed path's bf16 `attn_q` and no gate write.
#ifndef Q_BF16
#define Q_BF16 0
#endif

#define WG_PREP 256

// KV_ONLY (a caller that reads the cached K / V and never attn_q - the MTP head's prompt pass): grid
// (KV_HEADS, C), work-group w is the full grid's Q_HEADS + w, the same text; no q-head work-group runs.

// KV_PAGED (the KV page in positions, runtime::kKvPage; undefined on every other command line):
// kv_k / kv_v are the layer's whole cache and a last argument `pages` maps the KV pages - position pos + m is cache
// row pages[(pos + m) / KV_PAGED] x KV_PAGED + (pos + m) % KV_PAGED. The values written are unchanged.

#include "bf16.h"

// -DMROPE_ROWS (Qwen4's M-RoPE, mrope.h): a last argument `rpos` holds each row's (t, h, w) and frequency i's cos / sin
// come from the row of its axis. Unset, RCS(ii) is the row pointer `cs` and the source below is byte for byte what it
// was.
#ifdef MROPE_ROWS
#include "mrope.h"
#define RCS(ii) (rope + (size_t)rpos[(pos % MROPE_BLK + m) * 3 + mrope_axis(ii)] * 2 * ROT_HALF)
#else
#define RCS(ii) cs
#endif

// The fold before the linear's bf16 rounding. attn.cl sums `QKV_S` slices at
// stride `s * M`; at QKV_S = 1 there is one slice, the stride is unreachable
// and the row base is simply `m * QKV_N` -- which is the ONE place `M` was used
// in this kernel besides the `n_act` clamp, and why this file compiles without
// knowing the chunk width. A one-term ascending sum is the same value as
// decode's when its slices 1.. are +0.0f, which is exactly how
// `tests/prefill/pf_attn_test.cc` drives the bit-identity comparison.
inline float qkv_sum(__global const float* restrict p, uint m, size_t col) {
  return p[(size_t)m * QKV_N + col];
}

// PREP_SG (on unless the command line sets it 0): one sub-group a (head, row) - grid (q-heads + kv-heads, C) as below,
// work-group 16 (kernels::kPfPrepWg). Lane l holds dims l + 16 j in its j-th value, every value in registers: the
// norm's 256-lane tree keeps its pairs (d + 128 .. d + 16 in the lane's registers, then d + 8 .. d + 1 across the
// lanes by xor shuffles: the two lanes of a pair add the same two values), so every output is the work-group form's
// (the kernel after #else).
#ifndef PREP_SG
#define PREP_SG 1
#endif
#if PREP_SG
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define SGJ 16   /* the values a lane holds */
inline void sg_in(__global const float* restrict p, float* x) {   // p[l + 16 j]
  vstore8(as_float8(intel_sub_group_block_read8((const __global uint*)p)), 0, x);
  vstore8(as_float8(intel_sub_group_block_read8((const __global uint*)(p + 128))), 1, x);
}
inline void sg_out16(__global ushort* restrict p, const float* x) {   // rne_bf16(x) at p[l + 16 j]
  ushort b[SGJ];
#pragma unroll
  for (uint j = 0; j < SGJ; ++j) b[j] = rne_bf16(x[j]);
  intel_sub_group_block_write_us8(p, vload8(0, b));
  intel_sub_group_block_write_us8(p + 128, vload8(1, b));
}

__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_attn_prep(__global const uint* restrict ctrl,
                           __global const float* restrict qkv_partials,
                           __global const float* restrict fa_small,
                           __global const float* restrict rope,
                           __global float* restrict attn_q,
                           __global float* restrict attn_gate,
                           __global ushort* restrict kv_k,
                           __global ushort* restrict kv_v
#ifdef KV_PAGED
                           , __global const uint* restrict pages
#endif
#ifdef MROPE_ROWS
                           , __global const uint* restrict rpos
#endif
                           ) {
#ifdef KV_ONLY
  const uint wg = Q_HEADS + get_group_id(0);
#else
  const uint wg = get_group_id(0);
#endif
  const uint m = get_group_id(1);
  const uint l = get_sub_group_local_id();
  const uint pos = ctrl[CTRL_POS];
  if (m >= ctrl[CTRL_NACT]) return;   // uniform across the work-group

  const bool is_q = wg < Q_HEADS;
  const uint h = is_q ? wg : wg - Q_HEADS;
  const size_t base = is_q ? (size_t)h * 2 * HD : (size_t)K_OFF + (size_t)h * HD;
  __global const float* restrict row = qkv_partials + (size_t)m * QKV_N;

  float x[SGJ], w[SGJ], s[SGJ];
  sg_in(row + base, x);
  sg_in(fa_small + (is_q ? QNORM_OFF : KNORM_OFF), w);
#pragma unroll
  for (uint j = 0; j < SGJ; ++j) {
    x[j] = bf16f(rne_bf16(x[j]));
    s[j] = fma(x[j], x[j], 0.0f);   // x x, rounded once
  }
#pragma unroll
  for (uint j = 0; j < 8u; ++j) s[j] += s[j + 8u];   // the tree's strides 128, 64, 32, 16
#pragma unroll
  for (uint j = 0; j < 4u; ++j) s[j] += s[j + 4u];
#pragma unroll
  for (uint j = 0; j < 2u; ++j) s[j] += s[j + 2u];
  float t = s[0] + s[1];
#pragma unroll
  for (uint d = 8u; d > 0u; d >>= 1) t += sub_group_shuffle_xor(t, d);   // 8, 4, 2, 1
  const float mean = t / (float)HD;
  const float rstd = 1.0f / sqrt(mean + 1e-6f);             // never rsqrt
  float y[SGJ];
#pragma unroll
  for (uint j = 0; j < SGJ; ++j) y[j] = bf16f(rne_bf16(x[j] * rstd * w[j]));

  // the partial RoPE below over dims 0..63 (values 0..3): cos / sin of dim l + 16 j at l + 16 (j % 2)
#ifdef MROPE_ROWS
  // a row whose three positions are one (every text token) is that table row, block read as below; an image token's
  // frequencies l and l + 16 come from their axes' rows. The branch is uniform: the sub-group is one row's.
  __global const uint* restrict p3 = rpos + (pos % MROPE_BLK + m) * 3;
  float2 c, sn;
  if (p3[0] == p3[1] && p3[0] == p3[2]) {
    __global const float* restrict cs = rope + (size_t)p3[0] * 2 * ROT_HALF;
    c = as_float2(intel_sub_group_block_read2((const __global uint*)cs));
    sn = as_float2(intel_sub_group_block_read2((const __global uint*)(cs + ROT_HALF)));
  } else {
    c = (float2)(RCS(l)[l], RCS(l + 16u)[l + 16u]);
    sn = (float2)(RCS(l)[ROT_HALF + l], RCS(l + 16u)[ROT_HALF + l + 16u]);
  }
#else
  __global const float* restrict cs = rope + (size_t)(pos + m) * 2 * ROT_HALF;
  const float2 c = as_float2(intel_sub_group_block_read2((const __global uint*)cs));
  const float2 sn = as_float2(intel_sub_group_block_read2((const __global uint*)(cs + ROT_HALF)));
#endif
  float o[SGJ];
  {
    const float t0 = y[2] * sn.s0, t1 = y[3] * sn.s1;
    o[0] = fma(y[0], c.s0, -t0);
    o[1] = fma(y[1], c.s1, -t1);
    const float t2 = y[0] * sn.s0, t3 = y[1] * sn.s1;
    o[2] = fma(y[2], c.s0, t2);
    o[3] = fma(y[3], c.s1, t3);
  }
#pragma unroll
  for (uint j = 4; j < SGJ; ++j) o[j] = y[j];

  if (is_q) {
#if Q_BF16
    sg_out16((__global ushort*)attn_q + ((size_t)m * Q_HEADS + h) * HD, o);
#else
    __global float* restrict qo = attn_q + ((size_t)m * Q_HEADS + h) * HD;
    __global float* restrict go = attn_gate + ((size_t)m * Q_HEADS + h) * HD;
    sg_in(row + base + HD, x);
#pragma unroll
    for (uint j = 0; j < SGJ; ++j) {
      qo[l + 16u * j] = o[j];
      go[l + 16u * j] = bf16f(rne_bf16(x[j]));
    }
#endif
  } else {
#ifndef KV_PAGED
    const size_t slot = ((size_t)(pos + m) * KV_HEADS + h) * HD;
#else
    const uint vp = pos + m;
    const size_t slot = (((size_t)pages[vp / KV_PAGED] * KV_PAGED + vp % KV_PAGED) * KV_HEADS + h) * HD;
#endif
    sg_out16(kv_k + slot, o);
    sg_in(row + V_OFF + (size_t)h * HD, x);
    sg_out16(kv_v + slot, x);
  }
}
#else  // PREP_SG
__attribute__((reqd_work_group_size(WG_PREP, 1, 1)))
__kernel void pf_attn_prep(__global const uint* restrict ctrl,
                           __global const float* restrict qkv_partials,
                           __global const float* restrict fa_small,
                           __global const float* restrict rope,
                           __global float* restrict attn_q,
                           __global float* restrict attn_gate,
                           __global ushort* restrict kv_k,
                           __global ushort* restrict kv_v
#ifdef KV_PAGED
                           , __global const uint* restrict pages
#endif
#ifdef MROPE_ROWS
                           , __global const uint* restrict rpos
#endif
                           ) {
#ifdef KV_ONLY
  const uint wg = Q_HEADS + get_group_id(0);
#else
  const uint wg = get_group_id(0);
#endif
  const uint m = get_group_id(1);
  const uint i = get_local_id(0);
  __local float red[WG_PREP];   // the norm's sum of squares
  __local float nrm[HD];        // the normalised head, fp32 -- RoPE needs dim i+-32

  const uint pos = ctrl[CTRL_POS];
  const uint n_act = ctrl[CTRL_NACT];
  if (m >= n_act) return;       // uniform across the work-group

  const bool is_q = wg < Q_HEADS;
  const uint h = is_q ? wg : wg - Q_HEADS;                  // q-head, or kv-head j
  __global const float* restrict nw = fa_small + (is_q ? QNORM_OFF : KNORM_OFF);
  const size_t base = is_q ? (size_t)h * 2 * HD : (size_t)K_OFF + (size_t)h * HD;

  const float xf = bf16f(rne_bf16(qkv_sum(qkv_partials, m, base + i)));
  red[i] = xf * xf;                                        // one term per lane
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = WG_PREP / 2; stride > 0; stride >>= 1) {
    if (i < stride) red[i] += red[i + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float mean = red[0] / (float)HD;
  const float rstd = 1.0f / sqrt(mean + 1e-6f);             // never rsqrt
  nrm[i] = bf16f(rne_bf16(xf * rstd * nw[i]));
  barrier(CLK_LOCAL_MEM_FENCE);

  // Partial RoPE, rotate_half over the 64-slice (docs/03-models.md: non-interleaved
  // halves, dims 64..255 untouched):
  //   out_i      = x_i.cos_i     - x_{i+32}.sin_i
  //   out_{i+32} = x_{i+32}.cos_i + x_i.sin_i
#ifndef MROPE_ROWS
  __global const float* restrict cs = rope + (size_t)(pos + m) * 2 * ROT_HALF;
#endif
  float outv;
  if (i < ROT_HALF) {
    const float c = RCS(i)[i], s = RCS(i)[ROT_HALF + i];
    const float t = nrm[i + ROT_HALF] * s;
    outv = fma(nrm[i], c, -t);
  } else if (i < ROT_DIM) {
    const uint ii = i - ROT_HALF;
    const float c = RCS(ii)[ii], s = RCS(ii)[ROT_HALF + ii];
    const float t = nrm[ii] * s;
    outv = fma(nrm[i], c, t);
  } else {
    outv = nrm[i];
  }

  if (is_q) {
#if Q_BF16
    // The bf16 q's one extra rounding, at the store and nowhere else.
    ((__global ushort*)attn_q)[((size_t)m * Q_HEADS + h) * HD + i] = rne_bf16(outv);
#else
    attn_q[((size_t)m * Q_HEADS + h) * HD + i] = outv;
    attn_gate[((size_t)m * Q_HEADS + h) * HD + i] =
        bf16f(rne_bf16(qkv_sum(qkv_partials, m, base + HD + i)));
#endif
  } else {
#ifndef KV_PAGED
    const size_t slot = ((size_t)(pos + m) * KV_HEADS + h) * HD + i;
#else
    const uint vp = pos + m;
    const size_t slot = (((size_t)pages[vp / KV_PAGED] * KV_PAGED + vp % KV_PAGED) * KV_HEADS + h) * HD + i;
#endif
    kv_k[slot] = rne_bf16(outv);
    kv_v[slot] = rne_bf16(qkv_sum(qkv_partials, m, V_OFF + (size_t)h * HD + i));
  }
}
#endif  // PREP_SG
