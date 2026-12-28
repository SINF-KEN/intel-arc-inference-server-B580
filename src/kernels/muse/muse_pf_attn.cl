// muse_pf_attn.cl - Muse Glimmer 1.5's prompt-pass flash attention at head_dim 128, 32 q / 2 kv heads (GQA 16):
//
//   muse_pf_flash_attn(q, kv_k, kv_v, out, pos, C)   grid (ceil(C / RPW), KV_HEADS, 1), WG 16 * 2 * RPW, 256 GRF
//     q      bf16 [PF_C][Q_HEADS][128]   muse_attn_prep's q at M = PF_C
//     kv_k   bf16 [rows][KV_HEADS][128]  SLIDING: 8192-row ring (key k at row k & (RING - 1));
//     kv_v                               GLOBAL: widened bf16 scratch [depth][KV_HEADS][128] from muse_kv_widen
//     out    bf16 [C][Q_HEADS x 128]     rne(o / l)
//
//   SPLIT=1 (global layers only): splits [0..depth) across grid.z spans of `span` keys (aligned to KT), writing
//   unnormalized fp32 partials Op [nsp][C][Q_HEADS][128] and ML [2][nsp][C][Q_HEADS] into reusable prefill scratch;
//   muse_pf_attn_merge (grid (Q_HEADS, C, 1), WG 128) folds the spans into bf16 out.
//
// PAIR GQA-16 head folding (RB = 2, 2 SGs per row): each pair of sub-groups (k = 0, 1) owns ALL 16 query heads (two
// 8-row BF16 DPAS blocks) of ONE query row, splitting the 128 output dims 64 + 64 (O = 8 float8 = 64 GRF/SG -> zero
// spills). In Q*K^T, SG k scores its HKA = KT / 32 key atoms for both head-halves (batched K loads under PIPE_QK=1),
// holding Q in registers (Q_REG=1); in P*V, SG k reads V for its 64 dims and multiplies both head-halves using
// exact hi + lo bf16 P (~15-bit accuracy, within 1 bf16 ulp of fp64). Row blocks dispatch heavy-first to eliminate
// causal-triangle tail waves.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#ifndef KT
#error "muse_pf_attn: KT (KV positions per tile, 64 or 128) must be defined"
#endif
#if KT != 64 && KT != 128
#error "muse_pf_attn: PAIR kernel requires KT == 64 or KT == 128"
#endif
#if !defined(RPW) || RPW < 1
#error "muse_pf_attn: RPW (rows per work-group) must be defined"
#endif
#if !defined(Q_HEADS) || !defined(KV_HEADS)
#error "muse_pf_attn: Q_HEADS and KV_HEADS must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0 || (Q_HEADS / KV_HEADS) != 16
#error "muse_pf_attn: GQA must be 16"
#endif
#if !defined(WINDOW) || !defined(RING) || !defined(PF_C)
#error "muse_pf_attn: WINDOW, RING and PF_C must be defined (WINDOW 0 / RING 0: a global layer)"
#endif
#define SLIDING (WINDOW > 0)
#if SLIDING && (RING == 0 || (RING & (RING - 1)) != 0 || RING % KT != 0 || RING < PF_C + WINDOW - 1)
#error "muse_pf_attn: the ring is a power of two of whole KT tiles holding a chunk and its window"
#endif
#if !SLIDING && RING != 0
#error "muse_pf_attn: a global layer has no ring (RING 0)"
#endif
#ifndef SPLIT
#define SPLIT 0
#endif
#if SPLIT && SLIDING
#error "muse_pf_attn: SPLIT=1 is for global layers only (WINDOW 0)"
#endif
#ifndef EXP2
#define EXP2 0
#endif
#ifndef Q_REG
#define Q_REG 0
#endif
#ifndef PIPE_QK
#define PIPE_QK 0
#endif
#define GQA 16
#define SG 16
#define HD 128
#define NDA (HD / 16)                                  /* 8 dim-atoms */
#define NDAO (NDA / 2)                                 /* 4 dim-atoms per SG */
#define NKA (KT / 16)                                  /* 4 or 8 key atoms per tile */
#define HKA (NKA / 2)                                  /* 2 or 4 key atoms per SG */
#define SGS (2 * RPW)                                  /* 2 SGs per row x RPW rows */
#define SSCALE 0.08838834764831845f                    /* 1 / sqrt(128) */
#if EXP2
#define SSCALE_E (SSCALE * 1.4426950408889634f)        /* exact IEEE exp2 in log2 domain */
#define PF_EXP(x) exp2(x)
#else
#define SSCALE_E SSCALE
#define PF_EXP(x) exp(x)
#endif

#include "bf16.h"
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }

__attribute__((reqd_work_group_size(SG * SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_pf_flash_attn(__global const ushort* restrict Q, __global const ushort* restrict Kc,
                                 __global const ushort* restrict Vc,
#if SPLIT
                                 __global float* restrict Op, __global float* restrict ML,
                                 uint pos, uint C, uint span
#else
                                 __global ushort* restrict out, uint pos, uint C
#endif
) {
  // SLM per pair (KT=64 -> 8.75 KB total, fits 8 WGs/Xe-core at 32/32 thread slots):
  // sm_m: per-SG local tile max [pair][k][rb][8]
  // sm_l: per-SG local row psum [pair][k][rb][8]
  // sm_p: hi + lo bf16 P [pair][ka][rb][2][64 u32] for block_write4 / block_read4
  __local float sm_m[RPW][2][2][8];
  __local float sm_l[RPW][2][2][8];
  __local uint sm_p[RPW][NKA][2][2][64];

  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint p = s >> 1, k = s & 1u;
  const uint j = get_group_id(1);
#if SPLIT
  const uint sp = get_group_id(2), nsp = get_num_groups(2);
  const uint rg = (uint)get_group_id(0);
#else
  // Heavy-first dispatch: longest causal rows start first to avoid tail waves on the triangle.
  const uint rg = (uint)get_num_groups(0) - 1u - (uint)get_group_id(0);
#endif
  const uint row0 = rg * (uint)RPW;
  const uint row = row0 + p;
  const uint row_safe = min(row, C - 1u);
  const uint h0 = j * GQA;
  const uint depth = pos + C;
  const uint p0 = pos + row_safe;
  const int kv_w = KV_HEADS * HD * 2, kv_p = KV_HEADS * HD * 2;
  __global const ushort* restrict Q_row = Q + ((size_t)row_safe * Q_HEADS + h0) * HD;
  const int q_w = HD * 2, q_h = GQA, q_p = HD * 2;
  const uint last_row = min(pos + row0 + (uint)RPW, depth);
#if SLIDING
  const int rows_h = RING;
  const uint p_lo = pos + row0;
  const uint tstart = p_lo > (uint)(WINDOW - 1) ? (p_lo - (uint)(WINDOW - 1)) / KT * KT : 0u;
  const uint last = last_row;
#define KROW(t) ((t) & (uint)(RING - 1))
#elif SPLIT
  const int rows_h = (int)depth;
  const uint tstart = sp * span;
  const uint last = min(last_row, tstart + span);
  if (tstart >= last_row) return;
#define KROW(t) (t)
#else
  const int rows_h = (int)depth;
  const uint tstart = 0u;
  const uint last = last_row;
#define KROW(t) (t)
#endif

  float8 o[2][NDAO];
#pragma unroll
  for (uint rb = 0; rb < 2u; ++rb)
#pragma unroll
    for (uint dd = 0; dd < NDAO; ++dd) o[rb][dd] = (float8)(0.0f);
  float8 m[2], lsum[2];
  m[0] = (float8)(-INFINITY); m[1] = (float8)(-INFINITY);
  lsum[0] = (float8)(0.0f);   lsum[1] = (float8)(0.0f);

#if Q_REG
  short8 qreg[2][NDA];
#pragma unroll
  for (uint kk2 = 0; kk2 < NDA / 2; ++kk2) {
    ushort qf[32];
    intel_sub_group_2d_block_read_16b_16r16x2c((__global void*)Q_row, q_w, q_h, q_p, (int2)((int)(32u * kk2), 0), qf);
#pragma unroll
    for (uint c = 0; c < 2u; ++c) {
      qreg[0][2u * kk2 + c] = as_short8(vload8(0, qf + c * 16u));
      qreg[1][2u * kk2 + c] = as_short8(vload8(0, qf + c * 16u + 8u));
    }
  }
#endif

  for (uint t0 = tstart; t0 < last; t0 += KT) {
    const uint kr = KROW(t0);
    float8 sacc[2][HKA];
#pragma unroll
    for (uint rb = 0; rb < 2u; ++rb)
#pragma unroll
      for (uint b = 0; b < HKA; ++b) sacc[rb][b] = (float8)(0.0f);

    // Step 1: SG k scores key atoms {HKA*k .. HKA*(k+1)-1} for ALL 16 Q-heads (2 DPAS per K load).
#if Q_REG && PIPE_QK
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk) {
      uint kb[HKA][8];
#pragma unroll
      for (uint b = 0; b < HKA; ++b)
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)Kc, kv_w, rows_h, kv_p,
            (int2)((int)((j * HD + 16u * kk) / 2u), (int)(kr + 16u * (HKA * k + b))), kb[b]);
      const short8 qa0 = qreg[0][kk];
      const short8 qa1 = qreg[1][kk];
#pragma unroll
      for (uint b = 0; b < HKA; ++b) {
        const int8 km = as_int8(vload8(0, kb[b]));
        sacc[0][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, km, sacc[0][b]);
        sacc[1][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, km, sacc[1][b]);
      }
    }
#elif Q_REG
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk) {
      const short8 qa0 = qreg[0][kk];
      const short8 qa1 = qreg[1][kk];
#pragma unroll
      for (uint b = 0; b < HKA; ++b) {
        uint kb[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)Kc, kv_w, rows_h, kv_p,
            (int2)((int)((j * HD + 16u * kk) / 2u), (int)(kr + 16u * (HKA * k + b))), kb);
        const int8 km = as_int8(vload8(0, kb));
        sacc[0][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, km, sacc[0][b]);
        sacc[1][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, km, sacc[1][b]);
      }
    }
#else
#pragma unroll
    for (uint kk2 = 0; kk2 < NDA / 2; ++kk2) {
      ushort qf[32];
      intel_sub_group_2d_block_read_16b_16r16x2c((__global void*)Q_row, q_w, q_h, q_p, (int2)((int)(32u * kk2), 0),
                                                 qf);
#pragma unroll
      for (uint c = 0; c < 2u; ++c) {
        const uint kk = 2u * kk2 + c;
        const short8 qa0 = as_short8(vload8(0, qf + c * 16u));
        const short8 qa1 = as_short8(vload8(0, qf + c * 16u + 8u));
#pragma unroll
        for (uint b = 0; b < HKA; ++b) {
          uint kb[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)Kc, kv_w, rows_h, kv_p,
              (int2)((int)((j * HD + 16u * kk) / 2u), (int)(kr + 16u * (HKA * k + b))), kb);
          const int8 km = as_int8(vload8(0, kb));
          sacc[0][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, km, sacc[0][b]);
          sacc[1][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, km, sacc[1][b]);
        }
      }
    }
#endif

#if SLIDING
    const bool full_tile = (t0 + (uint)KT <= pos + row0) && (t0 + (uint)WINDOW > pos + row0 + (uint)RPW - 1u);
#else
    const bool full_tile = (t0 + (uint)KT <= pos + row0);
#endif
    float8 lm[2];
#pragma unroll
    for (uint rb = 0; rb < 2u; ++rb) {
      float8 tmax = (float8)(-INFINITY);
#pragma unroll
      for (uint b = 0; b < HKA; ++b) {
        if (full_tile) {
          sacc[rb][b] *= SSCALE_E;
        } else {
          const uint key = t0 + 16u * (HKA * k + b) + l;
#if SLIDING
          const bool vis = (key <= p0 && key + (uint)WINDOW > p0);
#else
          const bool vis = (key <= p0);
#endif
          sacc[rb][b] = vis ? sacc[rb][b] * SSCALE_E : (float8)(-INFINITY);
        }
        tmax = fmax(tmax, sacc[rb][b]);
      }
      lm[rb].s0 = sub_group_reduce_max(tmax.s0); lm[rb].s1 = sub_group_reduce_max(tmax.s1);
      lm[rb].s2 = sub_group_reduce_max(tmax.s2); lm[rb].s3 = sub_group_reduce_max(tmax.s3);
      lm[rb].s4 = sub_group_reduce_max(tmax.s4); lm[rb].s5 = sub_group_reduce_max(tmax.s5);
      lm[rb].s6 = sub_group_reduce_max(tmax.s6); lm[rb].s7 = sub_group_reduce_max(tmax.s7);
      if (l == 0u) vstore8(lm[rb], 0, &sm_m[p][k][rb][0]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 2: Online softmax on SG k's HKA key atoms, rescale O[rb][0..3], exchange P + psum through SLM.
    float8 corr[2];
#pragma unroll
    for (uint rb = 0; rb < 2u; ++rb) {
      const float8 om = vload8(0, &sm_m[p][1u - k][rb][0]);
      const float8 mnew = fmax(m[rb], fmax(lm[rb], om));
      const float8 msafe = m_safe(mnew);
      corr[rb] = PF_EXP(m[rb] - msafe);
      m[rb] = mnew;
#pragma unroll
      for (uint dd = 0; dd < NDAO; ++dd) o[rb][dd] *= corr[rb];

      float8 psum = (float8)(0.0f);
#pragma unroll
      for (uint b = 0; b < HKA; ++b) {
        const float8 pv = PF_EXP(sacc[rb][b] - msafe);
        psum += pv;
        short8 pa, pl;
#define CV_HL(r)                                                            \
  {                                                                         \
    const ushort hb = rne_bf16(pv.s##r);                                    \
    pa.s##r = as_short(hb);                                                 \
    pl.s##r = as_short(rne_bf16(pv.s##r - bf16f(hb)));                      \
  }
        CV_HL(0) CV_HL(1) CV_HL(2) CV_HL(3) CV_HL(4) CV_HL(5) CV_HL(6) CV_HL(7)
#undef CV_HL
        intel_sub_group_block_write4(&sm_p[p][HKA * k + b][rb][0][0], as_uint4(pa));
        intel_sub_group_block_write4(&sm_p[p][HKA * k + b][rb][1][0], as_uint4(pl));
      }
      float8 rsum;
      rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);
      rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);
      rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);
      rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
      if (l == 0u) vstore8(rsum, 0, &sm_l[p][k][rb][0]);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Step 3: SG k accumulates P*V for its 64 dims (4 dim-atoms), 4 DPAS per V operand.
#pragma unroll
    for (uint rb = 0; rb < 2u; ++rb) {
      const float8 r0 = vload8(0, &sm_l[p][0][rb][0]);
      const float8 r1 = vload8(0, &sm_l[p][1][rb][0]);
      lsum[rb] = lsum[rb] * corr[rb] + (r0 + r1);
    }
#pragma unroll
    for (uint b = 0; b < NKA; b += 2u) {
      const short8 pa0_0 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b][0][0][0]));
      const short8 pl0_0 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b][0][1][0]));
      const short8 pa1_0 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b][1][0][0]));
      const short8 pl1_0 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b][1][1][0]));
      const short8 pa0_1 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b + 1u][0][0][0]));
      const short8 pl0_1 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b + 1u][0][1][0]));
      const short8 pa1_1 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b + 1u][1][0][0]));
      const short8 pl1_1 = as_short8(intel_sub_group_block_read4((__local const uint*)&sm_p[p][b + 1u][1][1][0]));
#pragma unroll
      for (uint dd = 0; dd < NDAO; dd += 2u) {
        uint vb[32];
        intel_sub_group_2d_block_read_transform_16b_32r16x2c(
            (__global void*)Vc, kv_w, rows_h, kv_p,
            (int2)((int)(j * HD + 16u * (k * NDAO + dd)), (int)(kr + 16u * b)), vb);
#pragma unroll
        for (uint c = 0; c < 2u; ++c) {
          const int8 vv0 = as_int8(vload8(0, vb + c * 16u));
          const int8 vv1 = as_int8(vload8(0, vb + c * 16u + 8u));
          o[0][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa0_0, vv0, o[0][dd + c]);
          o[0][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl0_0, vv0, o[0][dd + c]);
          o[1][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa1_0, vv0, o[1][dd + c]);
          o[1][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl1_0, vv0, o[1][dd + c]);
          o[0][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa0_1, vv1, o[0][dd + c]);
          o[0][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl0_1, vv1, o[0][dd + c]);
          o[1][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa1_1, vv1, o[1][dd + c]);
          o[1][dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl1_1, vv1, o[1][dd + c]);
        }
      }
    }
  }
#undef KROW

  if (row >= C) return;
#if SPLIT
  const size_t base = ((size_t)sp * C + row) * Q_HEADS + h0;
#pragma unroll
  for (uint rb = 0; rb < 2u; ++rb)
#pragma unroll
    for (uint dd = 0; dd < NDAO; ++dd) {
      float wv[8];
      vstore8(o[rb][dd], 0, wv);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        Op[(base + rb * 8u + r) * HD + 16u * (k * NDAO + dd) + l] = wv[r];
    }
  if (k == 0u && l == 0u) {
    vstore8(m[0], 0, ML + base);
    vstore8(m[1], 0, ML + base + 8u);
    const size_t lbase = (size_t)nsp * C * Q_HEADS + base;
    vstore8(lsum[0], 0, ML + lbase);
    vstore8(lsum[1], 0, ML + lbase + 8u);
  }
#else
#pragma unroll
  for (uint rb = 0; rb < 2u; ++rb)
#pragma unroll
    for (uint dd = 0; dd < NDAO; ++dd) {
      float wv[8];
      vstore8(o[rb][dd] / lsum[rb], 0, wv);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        out[((size_t)row * Q_HEADS + h0 + rb * 8u + r) * HD + 16u * (k * NDAO + dd) + l] = rne_bf16(wv[r]);
    }
#endif
}

#if SPLIT
// Merge split-K partials across spans 0 .. (pos + row) / span: grid (Q_HEADS, C, 1), WG 128.
__attribute__((reqd_work_group_size(HD, 1, 1)))
__kernel void muse_pf_attn_merge(__global const float* restrict Op, __global const float* restrict ML,
                                 __global ushort* restrict out, uint pos, uint C, uint nsp, uint span) {
  const uint h = get_group_id(0), row = get_group_id(1), d = get_local_id(0);
  const uint max_sp = min(nsp, (pos + row) / span + 1u);
  const size_t stride = (size_t)C * Q_HEADS;
  const size_t l_off = (size_t)nsp * stride;
  const size_t idx0 = (size_t)row * Q_HEADS + h;
  float M = -INFINITY;
  for (uint sp = 0; sp < max_sp; ++sp) M = fmax(M, ML[sp * stride + idx0]);
  float L = 0.0f, acc = 0.0f;
  for (uint sp = 0; sp < max_sp; ++sp) {
    const float w = PF_EXP(ML[sp * stride + idx0] - M);
    L += w * ML[l_off + sp * stride + idx0];
    acc = fma(w, Op[(sp * stride + idx0) * HD + d], acc);
  }
  out[idx0 * HD + d] = rne_bf16(acc / L);
}
#endif
