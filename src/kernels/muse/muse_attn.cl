// muse_attn.cl - Muse Glimmer 1.5's decode attention (the qat recipe's: fp32 scores, softmax and P V, rounded once)
// at head_dim 128, 32 q / 2 kv heads (GQA 16), over a SLIDING layer's window through the ring or a GLOBAL (NoPE)
// layer's cache:
//
//   muse_attn_decode(ctrl, attn_q, kv_k, kv_v, [kv_so,] attn_acc, attn_ms)  grid (KV_HEADS, TGT, M), WG 32 (2 SGs), 256 GRF
//   muse_attn_reduce(ctrl, attn_acc, attn_ms, attn_out)                     grid (Q_HEADS, M),    WG 128
//   muse_attn_reduce_gate(ctrl, attn_acc, attn_ms, g, attn_out, amax)       grid (Q_HEADS, M),    WG 128
//     attn_q     bf16 [M][Q_HEADS][128]        muse_attn_prep's q
//     kv_k/kv_v  SLIDING: bf16 [RING][KV_HEADS][128]; GLOBAL: packed 4-bit K, V u32 [max_len][KV_HEADS][16],
//                plus kv_so u32 [max_len][KV_HEADS][8] (4 K + 4 V f16 {s, o})
//     attn_acc   fp32 [Q_HEADS][TGT][M][128]   512-byte-aligned per-block output accumulators
//     attn_ms    float2 [Q_HEADS][TGT][M]      per-block {m, lsum}
//     attn_out   bf16 [M][Q_HEADS x 128]       rne(acc / sm), or gated rne(rne(sigmoid(g)) * rne(acc / sm))
//     amax       fp32 [M][Q_HEADS]             per-head amax of the gated output for muse_quant_row
//
// GQA 16 means even M = 1 decode has 16 query heads per KV head: two 8-row BF16 DPAS blocks. Each work-group holds
// 2 sub-groups (heads 0..7 and 8..15 of one KV head, sharing K and V in L1) and walks 32-key tiles with zero SLM and
// zero barriers: K^T via transposed 32-bit 2D block reads, V via VNNI-transform 2D block reads, fp32 online softmax
// with P split into hi + lo bf16 halves (~16-bit accuracy, within 1 bf16 ulp of fp64).
//
//   * the keys of row m: [lo_m, hi_m], hi_m = pos + m, lo_m = hi_m + 1 - WINDOW (clamped at 0) in a sliding layer
//     (the window includes the query), 0 in a global one; a key outside [lo_m, hi_m] scores -INF (weight exact 0).
//   * GLOBAL: blocks of blk_keys(pos + m + 1) keys (multiples of 32) from 0, rows = positions. A block is one
//     work-group whatever the row count and costs a partial result a head and row to write and to sum, so few and long
//     blocks are the fastest for lists of 4 to 16 rows, and level with more of them for one row up to 32k keys.
//   * SLIDING: ABSOLUTE 32-key blocks [base + 32 b, + 32) from base = lo_0 rounded down to 32 (65 blocks for the
//     2048-key window); key p is ring row p & (RING - 1). RING is a multiple of 32, so every 32-key tile is contiguous
//     ring rows and no 2D read ever crosses the ring's end.
//
// KV_PAGED (the KV page in positions, runtime::kKvPage; undefined on every other command line), GLOBAL only: kv_k, kv_v
// and kv_so are the layer's pool of pages, and both decode entries take the page table as a last argument, `pages`,
// CTRL_KV_STRIDE / KV_PAGED entries a slot: position p of a slot is row pages[(slot x stride + p) / KV_PAGED] x
// KV_PAGED + p % KV_PAGED (stride 0: slot 0). A block may start inside a page and end in another one, so the page is
// looked up where keys are read: 32 or 16 of them from a multiple of as many, which never lie in two pages. Every
// output byte is the flat cache's.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef M
#define M 1
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "muse_attn: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
// Multi-slot batched decode/verify words in Control::deep_cur (0 on single-slot lists):
#ifndef CTRL_ROW_POS
#define CTRL_ROW_POS 64
#endif
#ifndef CTRL_ROW_SLOT
#define CTRL_ROW_SLOT 80
#endif
#ifndef CTRL_KV_STRIDE
#define CTRL_KV_STRIDE 96
#endif
#ifndef CTRL_SHARED_RG
#define CTRL_SHARED_RG 97
#endif
#if !defined(TGT) || !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(WINDOW) || !defined(RING)
#error "muse_attn: TGT, Q_HEADS, KV_HEADS, WINDOW and RING must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0 || (Q_HEADS / KV_HEADS) % 8 != 0
#error "muse_attn: GQA must be a multiple of 8 (DPAS rows)"
#endif
#if M < 1 || M > 16
#error "muse_attn: 1 to 16 rows"
#endif
#define SLIDING (WINDOW != 0)
#if !SLIDING && M >= 4
#ifndef SHARED_RG
#define SHARED_RG (M >= 16 ? 16 : (M >= 8 ? 8 : M))
#endif
#ifndef SH_KT
#define SH_KT ((SHARED_RG == 16 || (SHARED_RG == 8 && KV_HEADS == 1)) ? 128u : 64u)
#endif
#if M % SHARED_RG != 0 || (SH_KT != 64 && SH_KT != 128)
#error "muse_attn: invalid SHARED_RG / SH_KT"
#endif
#endif
#if SLIDING && ((RING % 64) != 0 || RING < WINDOW + M || (WINDOW + 62) / 64 + 1 > TGT)
#error "muse_attn: the ring is whole 64-key blocks holding the window, and the window's blocks fit TGT"
#endif
#if defined(KV_PAGED) && (SLIDING || KV_PAGED % 32 != 0)
#error "muse_attn KV_PAGED: a global layer's cache, a page of whole 32-key tiles"
#endif
#define GQA (Q_HEADS / KV_HEADS)
#define HD 128
#define OUT_N (Q_HEADS * HD)
#define SG 16
#define NDA (HD / 16)          /* 8 dim-atoms */
#define KT 32
#define NKA (KT / 16)          /* 2 key-atoms per tile */
#define DEC_SGS (GQA / 8)      /* 2 sub-groups per work-group */
#define WG HD                  /* 128 for reduce */
#define SSCALE 0.08838834764831845f   /* 1 / sqrt(128) */
#define SSCALE_L2 (SSCALE * 1.4426950408889634f)
#define LN2_F 0.6931471805599453f

#include "bf16.h"
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline float rf(float f) { return bf16f(rne_bf16(f)); }
inline float f16r(float f) {
  half h;
  vstore_half_rte(f, 0, &h);
  return vload_half(0, &h);
}
inline float sigmoid_f(float x) { return 1.0f / (1.0f + exp(-x)); }
inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }
#if !SLIDING
inline float f16_lo(uint u) { return (float)as_half((ushort)(u & 0xFFFFu)); }
inline float f16_hi(uint u) { return (float)as_half((ushort)(u >> 16)); }
inline uint dq_pair(uint w, uint sh, float o, float s) {
  const ushort b0 = rne_bf16(((float)((w >> sh) & 0xFu) + o) * s);
  const ushort b1 = rne_bf16(((float)((w >> (sh + 4u)) & 0xFu) + o) * s);
  return as_uint((ushort2)(b0, b1));
}
#if KV_HEADS == 1
// At KV_HEADS=1 a kv_so row is 32 B (< Xe2's 64 B 2D block read minimum width/pitch), so load 8 u32s per lane directly.
#define LOAD_SO16(kv_so, so_w, rows_h, so_p, j, r0, l, so)                                              \
  do {                                                                                                  \
    (void)(so_w); (void)(so_p); (void)(j);                                                              \
    const uint _so_r = (r0) + (l);                                                                      \
    const uint8 _so_v = ((int)_so_r < (rows_h)) ? vload8(0, (kv_so) + (size_t)_so_r * 8u) : (uint8)(0u); \
    vstore8(_so_v, 0, (so));                                                                            \
  } while (0)
#else
#define LOAD_SO16(kv_so, so_w, rows_h, so_p, j, r0, l, so)                                              \
  intel_sub_group_2d_block_read_transpose_32b_16r8x1c(                                                  \
      (__global void*)(kv_so), (so_w), (rows_h), (so_p), (int2)((int)((j) * 8u), (int)(r0)), (so))
#endif
#endif

// Where the entries read a global row's keys: in the slot's flat rows, or in the page that holds them.
#ifdef KV_PAGED
#define PAGES_ARG , __global const uint* restrict pages
// Declares the page of key p of the slot whose table starts at `first`: its rows of K, V and the scales, and how many of
// them hold keys up to `last` (rows past those read as zeros, as past the flat cache's last key).
#define PAGE_OF(p, first, last)                                                        \
  const size_t pg_row = (size_t)pages[(first) + (p) / KV_PAGED] * KV_PAGED * KV_HEADS; \
  __global const uint* pg_k = kv_k + pg_row * 16u;                                     \
  __global const uint* pg_v = kv_v + pg_row * 16u;                                     \
  __global const uint* pg_so = kv_so + pg_row * 8u;                                    \
  const int pg_h = (int)min((last) + 1u - (p) / KV_PAGED * KV_PAGED, (uint)KV_PAGED);
#define PAGE_ROW(p) ((p) % KV_PAGED)
#define ROWS_K pg_k
#define ROWS_V pg_v
#define ROWS_SO pg_so
#define ROWS_H pg_h
#else
#define PAGES_ARG
#define PAGE_OF(p, first, last)
#define PAGE_ROW(p) p
#define ROWS_K kv_k
#define ROWS_V kv_v
#define ROWS_SO kv_so
#define ROWS_H rows_h
#endif

#define BLK_MIN 128u   /* a global row's shortest block (runtime::muse::kFullBlockMin) */
inline uint blk_keys(uint len) {
  uint p = (len + TGT - 1) / TGT;
  p = (p + 31u) & ~31u;
  return max(BLK_MIN, p);
}
inline uint key_lo(uint hi) {
#if SLIDING
  return hi + 1 > WINDOW ? hi + 1 - WINDOW : 0u;
#else
  (void)hi;
  return 0u;
#endif
}
inline uint key_row(uint p) {
#if SLIDING
  return p & (RING - 1);
#else
  return p;
#endif
}

__attribute__((reqd_work_group_size(SG * DEC_SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#if SLIDING
__kernel void muse_attn_decode(__global const uint* restrict ctrl, __global const ushort* restrict attn_q,
                               __global const ushort* restrict kv_k, __global const ushort* restrict kv_v,
                               __global float* restrict attn_acc, __global float2* restrict attn_ms) {
#else
__kernel void muse_attn_decode(__global const uint* restrict ctrl, __global const ushort* restrict attn_q,
                               __global const uint* restrict kv_k, __global const uint* restrict kv_v,
                               __global const uint* restrict kv_so, __global float* restrict attn_acc,
                               __global float2* restrict attn_ms PAGES_ARG) {
  // Single shared 8 KB SLM buffer for K then V (8,192 B/WG -> 16 WGs/Xe-core = 32/32 thread slots).
  __local uint smem_kv[NKA][NDA][8][16];
#endif
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();

  const uint pos = ctrl[CTRL_POS];
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (n_act == 0) return;

  const uint h0 = j * GQA + sg * 8u;
#if SLIDING
  const int kv_w = KV_HEADS * HD * 2, kv_p = KV_HEADS * HD * 2;
  const int rows_h = RING;
#else
  const int kq_w = KV_HEADS * 16 * 4, kq_p = kq_w;
  const int so_w = KV_HEADS * 8 * 4, so_p = so_w;
#endif

  const uint m = get_group_id(2);
  if (m >= n_act) return;
  {
    const uint bound = kv_stride ? ctrl[CTRL_ROW_POS + m] : (pos + m);
    const uint slot = kv_stride ? ctrl[CTRL_ROW_SLOT + m] : 0u;
#if SLIDING
    kv_k += (size_t)slot * RING * KV_HEADS * HD;
    kv_v += (size_t)slot * RING * KV_HEADS * HD;
#elif defined(KV_PAGED)
    const uint first_page = slot * kv_stride / KV_PAGED;
#else
    kv_k += (size_t)slot * kv_stride * KV_HEADS * 16u;
    kv_v += (size_t)slot * kv_stride * KV_HEADS * 16u;
    kv_so += (size_t)slot * kv_stride * KV_HEADS * 8u;
#endif
    const uint lo = key_lo(bound);
#if SLIDING
    const uint base = lo & ~63u;
    const uint s = 64u;
    const uint bstart = base + blk * s;
#else
    const uint s = blk_keys(bound + 1u);
    const uint bstart = blk * s;
#ifndef KV_PAGED
    const int rows_h = (int)(bound + 1u);
#endif
#endif
    if (bstart > bound) return;
    const uint bend = min(bstart + s, bound + 1u);

    short8 qa[NDA];
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk) {
      ushort t[8];
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        t[r] = attn_q[((size_t)m * Q_HEADS + h0 + r) * HD + 16u * kk + l];
      qa[kk] = as_short8(vload8(0, t));
    }

    float8 o[NDA];
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
    float8 mx = (float8)(-INFINITY), lsum = (float8)(0.0f);

    for (uint t0 = bstart; t0 < bend; t0 += KT) {
#ifdef KV_PAGED
      PAGE_OF(t0, first_page, bound)
      const uint kr = PAGE_ROW(t0);
#else
      const uint kr = key_row(t0);
#endif
      float8 sacc[NKA];
      sacc[0] = (float8)(0.0f);
      sacc[1] = (float8)(0.0f);
#if SLIDING
#pragma unroll
      for (uint kk = 0; kk < NDA; ++kk) {
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          uint kb[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)kv_k, kv_w, rows_h, kv_p,
              (int2)((int)((j * HD + 16u * kk) / 2u), (int)(kr + 16u * b)), kb);
          sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, kb)), sacc[b]);
        }
      }
#else
      // Cooperative 2-SG dequant of 32 keys into shared 8 KB smem_kv (block_write8 / block_read8).
      uint vso[4];
      if (t0 > bstart) barrier(CLK_LOCAL_MEM_FENCE);
      {
        uint so[8];
        LOAD_SO16(ROWS_SO, so_w, ROWS_H, so_p, j, kr + 16u * sg, l, so);
        vso[0] = so[4]; vso[1] = so[5]; vso[2] = so[6]; vso[3] = so[7];
        float ks[4], ko[4];
#pragma unroll
        for (uint g = 0; g < 4u; ++g) {
          ks[g] = f16_lo(so[g]);
          ko[g] = f16_hi(so[g]);
        }
        for (uint h = 0; h < 2u; ++h) {
          uint kw[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)ROWS_K, kq_w, ROWS_H, kq_p, (int2)((int)(j * 16u + h * 8u), (int)(kr + 16u * sg)), kw);
#pragma unroll
          for (uint g = 0; g < 4u; ++g) {
            const uint kk = h * 4u + g;
            const float s = ks[g], o_ = ko[g];
            const uint w0 = kw[2u * g], w1 = kw[2u * g + 1u];
            const uint8 kvec = (uint8)(dq_pair(w0, 0u, o_, s), dq_pair(w0, 8u, o_, s),
                                       dq_pair(w0, 16u, o_, s), dq_pair(w0, 24u, o_, s),
                                       dq_pair(w1, 0u, o_, s), dq_pair(w1, 8u, o_, s),
                                       dq_pair(w1, 16u, o_, s), dq_pair(w1, 24u, o_, s));
            intel_sub_group_block_write8(&smem_kv[sg][kk][0][0], kvec);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (uint kk = 0; kk < NDA; ++kk) {
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          const uint8 kb = intel_sub_group_block_read8((__local const uint*)&smem_kv[b][kk][0][0]);
          sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(kb), sacc[b]);
        }
      }
#endif
#if SLIDING
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
        const uint key = t0 + 16u * b + l;
        const bool vis = (key <= bound && key >= lo);
        sacc[b] = vis ? sacc[b] * SSCALE : (float8)(-INFINITY);
      }
#else
      if (t0 + 31u <= bound) {
        sacc[0] *= SSCALE_L2;
        sacc[1] *= SSCALE_L2;
      } else {
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          const uint key = t0 + 16u * b + l;
          sacc[b] = (key <= bound) ? sacc[b] * SSCALE_L2 : (float8)(-INFINITY);
        }
      }
#endif

      const float8 tmax = fmax(sacc[0], sacc[1]);
      float8 mnew;
      mnew.s0 = fmax(mx.s0, sub_group_reduce_max(tmax.s0));
      mnew.s1 = fmax(mx.s1, sub_group_reduce_max(tmax.s1));
      mnew.s2 = fmax(mx.s2, sub_group_reduce_max(tmax.s2));
      mnew.s3 = fmax(mx.s3, sub_group_reduce_max(tmax.s3));
      mnew.s4 = fmax(mx.s4, sub_group_reduce_max(tmax.s4));
      mnew.s5 = fmax(mx.s5, sub_group_reduce_max(tmax.s5));
      mnew.s6 = fmax(mx.s6, sub_group_reduce_max(tmax.s6));
      mnew.s7 = fmax(mx.s7, sub_group_reduce_max(tmax.s7));
      const float8 msafe = m_safe(mnew);
      if (t0 > bstart) {
#if SLIDING
        const float8 corr = exp(mx - msafe);
#else
        const float8 corr = exp2(mx - msafe);
#endif
        lsum *= corr;
#pragma unroll
        for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;
      }

      float8 psum = (float8)(0.0f);
      short8 pa[NKA], pl[NKA];
#define CV_HL(r)                                                            \
  {                                                                         \
    const ushort hb = rne_bf16(p.s##r);                                     \
    pa[b].s##r = as_short(hb);                                              \
    pl[b].s##r = as_short(rne_bf16(p.s##r - bf16f(hb)));                    \
  }
#pragma unroll
      for (uint b = 0; b < NKA; ++b) {
#if SLIDING
        const float8 p = exp(sacc[b] - msafe);
#else
        const float8 p = exp2(sacc[b] - msafe);
#endif
        psum += p;
        CV_HL(0) CV_HL(1) CV_HL(2) CV_HL(3) CV_HL(4) CV_HL(5) CV_HL(6) CV_HL(7)
      }
#undef CV_HL
      float8 rsum;
      rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);
      rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);
      rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);
      rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
      lsum += rsum;
      mx = mnew;

#if SLIDING
#pragma unroll
      for (uint dd = 0; dd < NDA; dd += 2) {
        uint vb[32];
        intel_sub_group_2d_block_read_transform_16b_32r16x2c(
            (__global void*)kv_v, kv_w, rows_h, kv_p, (int2)((int)(j * HD + 16u * dd), (int)kr), vb);
#pragma unroll
        for (uint c = 0; c < 2u; ++c)
#pragma unroll
          for (uint ks = 0; ks < 2u; ++ks) {
            const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));
            o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[ks], vv, o[dd + c]);
            o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[ks], vv, o[dd + c]);
          }
      }
#else
      // Cooperative 2-SG dequant of 32 keys of V into shared 8 KB smem_kv (VNNI-packed via shuffle_xor(1)).
      barrier(CLK_LOCAL_MEM_FENCE);
      {
        const bool odd = (l & 1u) != 0u;
        for (uint h = 0; h < 2u; ++h) {
          uint vw[8];
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)ROWS_V, kq_w, ROWS_H, kq_p, (int2)((int)(j * 16u + h * 8u), (int)(kr + 16u * sg)), vw);
          const float vs0 = f16_lo(vso[h * 2u]), vo0 = f16_hi(vso[h * 2u]);
          const float vs1 = f16_lo(vso[h * 2u + 1u]), vo1 = f16_hi(vso[h * 2u + 1u]);
#pragma unroll
          for (uint dloc = 0; dloc < 4u; ++dloc) {
            const uint dd = h * 4u + dloc;
            const float s = dloc < 2u ? vs0 : vs1, o_ = dloc < 2u ? vo0 : vo1;
            const uint w0 = vw[2u * dloc], w1 = vw[2u * dloc + 1u];
            uint pv[8];
#pragma unroll
            for (uint e = 0; e < 8u; ++e) {
              const ushort a = rne_bf16(((float)((w0 >> (4u * e)) & 0xFu) + o_) * s);
              const ushort b_ = rne_bf16(((float)((w1 >> (4u * e)) & 0xFu) + o_) * s);
              const ushort recv = intel_sub_group_shuffle_xor(odd ? a : b_, 1u);
              pv[e] = odd ? as_uint((ushort2)(recv, b_)) : as_uint((ushort2)(a, recv));
            }
            vstore8(vload8(0, pv), 0, &smem_kv[sg][dd][0][0] + l * 8u);
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (uint dd = 0; dd < NDA; ++dd) {
#pragma unroll
        for (uint ks = 0; ks < 2u; ++ks) {
          const int8 vmat = as_int8(intel_sub_group_block_read8((__local const uint*)&smem_kv[ks][dd][0][0]));
          o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[ks], vmat, o[dd]);
          o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[ks], vmat, o[dd]);
        }
      }
#endif
    }

#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) {
      float ov[8];
      vstore8(o[dd], 0, ov);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        attn_acc[(((size_t)(h0 + r) * TGT + blk) * M + m) * HD + 16u * dd + l] = ov[r];
    }
    if (l == 0) {
      float mv[8], lv[8];
#if SLIDING
      vstore8(mx, 0, mv);
#else
      vstore8(mx * LN2_F, 0, mv);
#endif
      vstore8(lsum, 0, lv);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        attn_ms[((size_t)(h0 + r) * TGT + blk) * M + m] = (float2)(mv[r], lv[r]);
    }
  }
}

#if !SLIDING && M >= 4
// Unified single-pass shared-KV global verify decode for M in {4, 8, 16} (WG = 2 * SHARED_RG SGs, SH_KT in {64, 128}):
//   - All work-group SGs cooperatively dequant SH_KT keys of 4-bit K (first half) and V (second half) once into SLM
//     (32 KB for KT=64, 64 KB for KT=128; zero redundant KV reads across all SHARED_RG rows; only 2 barriers/tile).
//   - Non-pair layout (1 row x 8 Q heads x all 128 output dims per SG) keeps softmax and hi + lo bf16 P in
//     registers with zero sm_m/sm_l/sm_p traffic, in 256 GRF with zero spills.
//   - Every output bit is muse_attn_decode's for the same row: the softmax steps 32 keys as its tile does, each row
//     over its own keys only. One block length serves the list (blk_keys of its last row), so the host launches this
//     entry only for rows of one request whose block lengths are equal; any other list takes muse_attn_decode.
#define SH_NKA (SH_KT / 16u)
#define SH_WG_SGS (DEC_SGS * SHARED_RG)

__attribute__((reqd_work_group_size(SG * SH_WG_SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_attn_decode_shared(__global const uint* restrict ctrl, __global const ushort* restrict attn_q,
                                      __global const uint* restrict kv_k, __global const uint* restrict kv_v,
                                      __global const uint* restrict kv_so, __global float* restrict attn_acc,
                                      __global float2* restrict attn_ms PAGES_ARG) {
  __local uint smem_k[SH_NKA][NDA][8][16];
  __local uint smem_v[SH_NKA][NDA][8][16];

  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint m0 = get_group_id(2) * (uint)SHARED_RG;
  const uint sg = get_sub_group_id();
  const uint l = get_sub_group_local_id();

  const uint pos = ctrl[CTRL_POS];
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  const uint gend = min(m0 + (uint)SHARED_RG, n_act);
  if (m0 >= gend) return;

  const uint slot = kv_stride ? ctrl[CTRL_ROW_SLOT + m0] : 0u;
  uint gmax;
  if (kv_stride == 0u) {
    gmax = pos + gend - 1u;
  } else {
    gmax = ctrl[CTRL_ROW_POS + m0];
    for (uint r = m0 + 1u; r < gend; ++r) gmax = max(gmax, ctrl[CTRL_ROW_POS + r]);
  }
  const uint s = blk_keys(gmax + 1u);
  const uint bstart = blk * s;
  if (bstart > gmax) return;
  const uint bend = min(bstart + s, gmax + 1u);
#ifdef KV_PAGED
  const uint first_page = slot * kv_stride / KV_PAGED;
#else
  const int rows_h = (int)(gmax + 1u);

  kv_k += (size_t)slot * kv_stride * KV_HEADS * 16u;
  kv_v += (size_t)slot * kv_stride * KV_HEADS * 16u;
  kv_so += (size_t)slot * kv_stride * KV_HEADS * 8u;
#endif

  const int kq_w = KV_HEADS * 16 * 4, kq_p = kq_w;
  const int so_w = KV_HEADS * 8 * 4, so_p = so_w;

  const uint rm = sg >> 1u;
  const uint hh = sg & 1u;
  const uint m = m0 + rm;
  const bool active_row = (m < gend);
  const uint mq = active_row ? m : m0;
  const uint bound = active_row ? (kv_stride ? ctrl[CTRL_ROW_POS + m] : (pos + m)) : 0u;
  const uint h0 = j * GQA + hh * 8u;

  short8 qa[NDA];
#pragma unroll
  for (uint kk = 0; kk < NDA; ++kk) {
    ushort t[8];
#pragma unroll
    for (uint r = 0; r < 8u; ++r)
      t[r] = attn_q[((size_t)mq * Q_HEADS + h0 + r) * HD + 16u * kk + l];
    qa[kk] = as_short8(vload8(0, t));
  }

  float8 o[NDA];
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
  float8 mx = (float8)(-INFINITY), lsum = (float8)(0.0f);

  const bool odd = (l & 1u) != 0u;
  const uint half_sgs = (uint)(SH_WG_SGS / 2);
  const uint tasks_per_half = SH_NKA * 2u;
  for (uint t0 = bstart; t0 < bend; t0 += SH_KT) {
    if (t0 > bstart) barrier(CLK_LOCAL_MEM_FENCE);

    if (sg < half_sgs) {
#pragma unroll
      for (uint ti = sg; ti < tasks_per_half; ti += half_sgs) {
        const uint db = ti >> 1u;
        const uint dh = ti & 1u;
        const uint r0 = t0 + 16u * db;
        if (r0 < bend) {
          PAGE_OF(r0, first_page, gmax)
          uint so[8], kw[8];
          LOAD_SO16(ROWS_SO, so_w, ROWS_H, so_p, j, PAGE_ROW(r0), l, so);
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)ROWS_K, kq_w, ROWS_H, kq_p, (int2)((int)(j * 16u + dh * 8u), (int)PAGE_ROW(r0)), kw);
#pragma unroll
          for (uint g = 0; g < 4u; ++g) {
            const uint kk = dh * 4u + g;
            const float ks = f16_lo(so[g]), ko = f16_hi(so[g]);
            const uint w0 = kw[2u * g], w1 = kw[2u * g + 1u];
            const uint8 kvec = (uint8)(dq_pair(w0, 0u, ko, ks), dq_pair(w0, 8u, ko, ks),
                                       dq_pair(w0, 16u, ko, ks), dq_pair(w0, 24u, ko, ks),
                                       dq_pair(w1, 0u, ko, ks), dq_pair(w1, 8u, ko, ks),
                                       dq_pair(w1, 16u, ko, ks), dq_pair(w1, 24u, ko, ks));
            intel_sub_group_block_write8(&smem_k[db][kk][0][0], kvec);
          }
        }
      }
    } else {
      const uint vsg = sg - half_sgs;
#pragma unroll
      for (uint ti = vsg; ti < tasks_per_half; ti += half_sgs) {
        const uint db = ti >> 1u;
        const uint dh = ti & 1u;
        const uint r0 = t0 + 16u * db;
        if (r0 < bend) {
          PAGE_OF(r0, first_page, gmax)
          uint so[8], vw[8];
          LOAD_SO16(ROWS_SO, so_w, ROWS_H, so_p, j, PAGE_ROW(r0), l, so);
          intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
              (__global void*)ROWS_V, kq_w, ROWS_H, kq_p, (int2)((int)(j * 16u + dh * 8u), (int)PAGE_ROW(r0)), vw);
          const uint vso0 = so[4u + dh * 2u], vso1 = so[4u + dh * 2u + 1u];
          const float vs0 = f16_lo(vso0), vo0 = f16_hi(vso0);
          const float vs1 = f16_lo(vso1), vo1 = f16_hi(vso1);
#pragma unroll
          for (uint dloc = 0; dloc < 4u; ++dloc) {
            const uint dd = dh * 4u + dloc;
            const float vs = dloc < 2u ? vs0 : vs1, vo = dloc < 2u ? vo0 : vo1;
            const uint w0 = vw[2u * dloc], w1 = vw[2u * dloc + 1u];
            uint pv[8];
#pragma unroll
            for (uint e = 0; e < 8u; ++e) {
              const ushort a = rne_bf16(((float)((w0 >> (4u * e)) & 0xFu) + vo) * vs);
              const ushort b_ = rne_bf16(((float)((w1 >> (4u * e)) & 0xFu) + vo) * vs);
              const ushort recv = intel_sub_group_shuffle_xor(odd ? a : b_, 1u);
              pv[e] = odd ? as_uint((ushort2)(recv, b_)) : as_uint((ushort2)(a, recv));
            }
            vstore8(vload8(0, pv), 0, &smem_v[db][dd][0][0] + l * 8u);
          }
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
    for (uint sub_k = 0; sub_k < SH_NKA; sub_k += 2u) {
      const uint t_sub = t0 + 16u * sub_k;
      if (t_sub >= bend) break;
      // muse_attn_decode's tile, operation for operation: 32 keys a softmax step, and a row's walk ends at the tile
      // that holds its last key.
      if (!active_row || t_sub > bound) continue;
      float8 sacc[2];
      sacc[0] = (float8)(0.0f);
      sacc[1] = (float8)(0.0f);
#pragma unroll
      for (uint kk = 0; kk < NDA; ++kk) {
#pragma unroll
        for (uint b = 0; b < 2u; ++b) {
          const uint8 kb = intel_sub_group_block_read8((__local const uint*)&smem_k[sub_k + b][kk][0][0]);
          sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(kb), sacc[b]);
        }
      }
      if (t_sub + 31u <= bound) {
        sacc[0] *= SSCALE_L2;
        sacc[1] *= SSCALE_L2;
      } else {
#pragma unroll
        for (uint b = 0; b < 2u; ++b) {
          const uint key = t_sub + 16u * b + l;
          sacc[b] = (key <= bound) ? sacc[b] * SSCALE_L2 : (float8)(-INFINITY);
        }
      }
      const float8 tmax = fmax(sacc[0], sacc[1]);
      float8 mnew;
      mnew.s0 = fmax(mx.s0, sub_group_reduce_max(tmax.s0));
      mnew.s1 = fmax(mx.s1, sub_group_reduce_max(tmax.s1));
      mnew.s2 = fmax(mx.s2, sub_group_reduce_max(tmax.s2));
      mnew.s3 = fmax(mx.s3, sub_group_reduce_max(tmax.s3));
      mnew.s4 = fmax(mx.s4, sub_group_reduce_max(tmax.s4));
      mnew.s5 = fmax(mx.s5, sub_group_reduce_max(tmax.s5));
      mnew.s6 = fmax(mx.s6, sub_group_reduce_max(tmax.s6));
      mnew.s7 = fmax(mx.s7, sub_group_reduce_max(tmax.s7));
      const float8 msafe = m_safe(mnew);
      if (t_sub > bstart) {
        const float8 corr = exp2(mx - msafe);
        lsum *= corr;
#pragma unroll
        for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;
      }
      float8 psum = (float8)(0.0f);
      short8 pa[2], pl[2];
#define CV_HL(r)                                                            \
  {                                                                         \
    const ushort hb = rne_bf16(p.s##r);                                     \
    pa[b].s##r = as_short(hb);                                              \
    pl[b].s##r = as_short(rne_bf16(p.s##r - bf16f(hb)));                    \
  }
#pragma unroll
      for (uint b = 0; b < 2u; ++b) {
        const float8 p = exp2(sacc[b] - msafe);
        psum += p;
        CV_HL(0) CV_HL(1) CV_HL(2) CV_HL(3) CV_HL(4) CV_HL(5) CV_HL(6) CV_HL(7)
      }
#undef CV_HL
      float8 rsum;
      rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);
      rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);
      rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);
      rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
      lsum += rsum;
      mx = mnew;

      // The key atoms past the list's last key hold nothing (their P is 0 in muse_attn_decode, which adds 0 there).
      const uint nka_live = min(2u, (bend - t_sub + 15u) >> 4);
#pragma unroll
      for (uint dd = 0; dd < NDA; ++dd) {
        for (uint ks = 0; ks < nka_live; ++ks) {
          const int8 vmat = as_int8(intel_sub_group_block_read8((__local const uint*)&smem_v[sub_k + ks][dd][0][0]));
          o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[ks], vmat, o[dd]);
          o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[ks], vmat, o[dd]);
        }
      }
    }
  }

  if (active_row && bstart <= bound) {
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) {
      float ov[8];
      vstore8(o[dd], 0, ov);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        attn_acc[(((size_t)(h0 + r) * TGT + blk) * M + m) * HD + 16u * dd + l] = ov[r];
    }
    if (l == 0u) {
      float mv[8], lv[8];
      vstore8(mx * LN2_F, 0, mv);
      vstore8(lsum, 0, lv);
#pragma unroll
      for (uint r = 0; r < 8u; ++r)
        attn_ms[((size_t)(h0 + r) * TGT + blk) * M + m] = (float2)(mv[r], lv[r]);
    }
  }
}
#endif

inline uint reduce_nb(uint bound, uint m, uint pos, uint n_act, uint kv_stride, uint shared_rg,
                      __global const uint* restrict ctrl) {
#if SLIDING
  (void)m; (void)pos; (void)n_act; (void)kv_stride; (void)shared_rg; (void)ctrl;
  uint nb = (bound - (key_lo(bound) & ~63u)) / 64u + 1u;
#else
  uint gmax = bound;
  if (shared_rg > 1u) {
    const uint m0 = (m / shared_rg) * shared_rg;
    const uint gend = min(m0 + shared_rg, n_act);
    if (kv_stride == 0u) {
      gmax = pos + gend - 1u;
    } else {
      gmax = ctrl[CTRL_ROW_POS + m0];
      for (uint r = m0 + 1u; r < gend; ++r) gmax = max(gmax, ctrl[CTRL_ROW_POS + r]);
    }
  }
  uint nb = bound / blk_keys(gmax + 1u) + 1u;
#endif
  return nb > TGT ? TGT : nb;
}

// Common reduction of one head's blocks: loads {m, lsum}, finds global max, computes exp(bmx - gmx) once per block in
// parallel across lanes, then sums weighted lsum and acc with zero branches.
inline float reduce_head(uint h, uint m, uint d, uint nb, __global const float* restrict attn_acc,
                         __global const float2* restrict attn_ms, __local float* hmx, __local float* hsm,
                         __local float* hw) {
  for (uint b = d; b < nb; b += WG) {
    const float2 ms = attn_ms[((size_t)h * TGT + b) * M + m];
    hmx[b] = ms.x;
    hsm[b] = ms.y;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float gmx = -INFINITY;
  for (uint b = 0; b < nb; ++b) gmx = fmax(gmx, hmx[b]);
  for (uint b = d; b < nb; b += WG) hw[b] = hmx[b] > -INFINITY ? exp(hmx[b] - gmx) : 0.0f;
  barrier(CLK_LOCAL_MEM_FENCE);
  float sm = 0.0f, acc = 0.0f;
  for (uint b = 0; b < nb; ++b) sm = fma(hsm[b], hw[b], sm);
  __global const float* restrict ap = attn_acc + (((size_t)h * TGT) * M + m) * HD + d;
  const size_t stride = (size_t)M * HD;
  uint b = 0;
  for (; b + 4u <= nb; b += 4u) {
    const float a0 = ap[(size_t)(b + 0u) * stride];
    const float a1 = ap[(size_t)(b + 1u) * stride];
    const float a2 = ap[(size_t)(b + 2u) * stride];
    const float a3 = ap[(size_t)(b + 3u) * stride];
    acc = fma(a0, hw[b + 0u], acc);
    acc = fma(a1, hw[b + 1u], acc);
    acc = fma(a2, hw[b + 2u], acc);
    acc = fma(a3, hw[b + 3u], acc);
  }
  for (; b < nb; ++b) acc = fma(ap[(size_t)b * stride], hw[b], acc);
  return acc / sm;
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_attn_reduce(__global const uint* restrict ctrl, __global const float* restrict attn_acc,
                               __global const float2* restrict attn_ms, __global ushort* restrict attn_out) {
  const uint h = get_group_id(0), m = get_group_id(1), d = get_local_id(0);
  __local float hmx[TGT], hsm[TGT], hw[TGT];
  const uint pos = ctrl[CTRL_POS];
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;
  const uint bound = kv_stride ? ctrl[CTRL_ROW_POS + m] : (pos + m);
  const uint shared_rg = ctrl[CTRL_SHARED_RG];
  const float o = reduce_head(h, m, d, reduce_nb(bound, m, pos, n_act, kv_stride, shared_rg, ctrl), attn_acc, attn_ms,
                              hmx, hsm, hw);
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(o);
}

// Fused attention reduce + output gate + per-head amax (fed into muse_quant_row for the int8 activation).
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_attn_reduce_gate(__global const uint* restrict ctrl, __global const float* restrict attn_acc,
                                    __global const float2* restrict attn_ms, __global const ushort* restrict g,
                                    __global ushort* restrict attn_out, __global float* restrict amax) {
  const uint h = get_group_id(0), m = get_group_id(1), d = get_local_id(0);
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  __local float hmx[TGT], hsm[TGT], hw[TGT], tam[WG / SG];
  const uint pos = ctrl[CTRL_POS];
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;
  const uint bound = kv_stride ? ctrl[CTRL_ROW_POS + m] : (pos + m);
  const uint shared_rg = ctrl[CTRL_SHARED_RG];
  const float o = rf(reduce_head(h, m, d, reduce_nb(bound, m, pos, n_act, kv_stride, shared_rg, ctrl), attn_acc,
                                 attn_ms, hmx, hsm, hw));
  const size_t idx = (size_t)m * OUT_N + (size_t)h * HD + d;
  const float y = rf(rf(sigmoid_f(bf16f(g[idx]))) * o);
  attn_out[idx] = rne_bf16(y);
  float am = fabs(y);
  for (uint s = SG / 2; s > 0; s >>= 1) am = fmax(am, intel_sub_group_shuffle_down(am, am, s));
  if (lane == 0) tam[sg] = am;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (d == 0) {
    float r = tam[0];
    for (uint i = 1; i < WG / SG; ++i) r = fmax(r, tam[i]);
    amax[(size_t)m * Q_HEADS + h] = r;
  }
}

// Single-WG fused attention reduce + output gate + int8 activation (grid (1, M), WG Q_HEADS * 32, SIMD32 = Q_HEADS
// heads x 4 dims/lane). Eliminates attn_out/amax global round-trip and muse_quant_row launch; uses broadcast-weighted
// chunks of 32 blocks (zero SLM for block weights) and nb==1 fast path.
__attribute__((reqd_work_group_size(Q_HEADS * 32, 1, 1)))
__attribute__((intel_reqd_sub_group_size(32)))
__kernel void muse_attn_reduce_gate_q(__global const uint* restrict ctrl, __global const float* restrict attn_acc,
                                      __global const float2* restrict attn_ms, __global const ushort* restrict g,
                                      __global ushort* restrict xq) {
  __local float slm[32];
  const uint h = get_sub_group_id(), lane = get_sub_group_local_id(), m = get_group_id(1);
  const uint pos = ctrl[CTRL_POS];
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  const uint n_act = min(ctrl[CTRL_NACT], (uint)M);
  if (m >= n_act) return;
  const uint bound = kv_stride ? ctrl[CTRL_ROW_POS + m] : (pos + m);
  const uint shared_rg = ctrl[CTRL_SHARED_RG];
  const uint nb = reduce_nb(bound, m, pos, n_act, kv_stride, shared_rg, ctrl);

  float4 sum;
  float inv;
  if (nb == 1u) {
    const size_t idx = ((size_t)h * TGT) * M + m;
    const float2 msi = attn_ms[idx];
    inv = msi.y > 0.0f ? (1.0f / msi.y) : 0.0f;
    sum = vload4(0, attn_acc + idx * HD + lane * 4u);
  } else {
    float lmx = -INFINITY;
    for (uint b = lane; b < nb; b += 32u) lmx = fmax(lmx, attn_ms[((size_t)h * TGT + b) * M + m].x);
    const float mx = sub_group_reduce_max(lmx);
    sum = (float4)(0.0f);
    float denom = 0.0f;
    __global const float* restrict ap = attn_acc + (((size_t)h * TGT) * M + m) * HD + lane * 4u;
    const size_t stride = (size_t)M * HD;
    for (uint b0 = 0; b0 < nb; b0 += 32u) {
      const uint b = b0 + lane;
      float w = 0.0f, d = 0.0f;
      if (b < nb) {
        const float2 msi = attn_ms[((size_t)h * TGT + b) * M + m];
        if (msi.x > -INFINITY) {
          w = exp(msi.x - mx);
          d = msi.y * w;
        }
      }
      denom += sub_group_reduce_add(d);
      const uint cnt = min(32u, nb - b0);
      for (uint j = 0; j < cnt; ++j) {
        const float wj = sub_group_broadcast(w, j);
        sum = fma(vload4(0, ap + (size_t)(b0 + j) * stride), (float4)(wj), sum);
      }
    }
    inv = denom > 0.0f ? (1.0f / denom) : 0.0f;
  }
  const size_t goff = ((size_t)m * Q_HEADS + h) * HD + lane * 4u;
  const ushort4 gv = vload4(0, g + goff);
  const ushort4 y = (ushort4)(
      rne_bf16(rf(sigmoid_f(bf16f(gv.s0))) * rf(sum.s0 * inv)),
      rne_bf16(rf(sigmoid_f(bf16f(gv.s1))) * rf(sum.s1 * inv)),
      rne_bf16(rf(sigmoid_f(bf16f(gv.s2))) * rf(sum.s2 * inv)),
      rne_bf16(rf(sigmoid_f(bf16f(gv.s3))) * rf(sum.s3 * inv)));
  const float am = fmax(fmax(fabs(bf16f(y.s0)), fabs(bf16f(y.s1))), fmax(fabs(bf16f(y.s2)), fabs(bf16f(y.s3))));
  const float sg_m = sub_group_reduce_max(am);
  if (lane == 0u) slm[h] = sg_m;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (h == 0u) {
    const float mx = sub_group_reduce_max(lane < (uint)Q_HEADS ? slm[lane] : 0.0f);
    if (lane == 0u) slm[0] = mx;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float sq = f16r(fmax(slm[0] * (1.0f / 127.0f), 0x1p-24f));
  const ushort4 qb = (ushort4)(
      rne_bf16(clamp(rint(bf16f(y.s0) / sq), -127.0f, 127.0f) * sq),
      rne_bf16(clamp(rint(bf16f(y.s1) / sq), -127.0f, 127.0f) * sq),
      rne_bf16(clamp(rint(bf16f(y.s2) / sq), -127.0f, 127.0f) * sq),
      rne_bf16(clamp(rint(bf16f(y.s3) / sq), -127.0f, 127.0f) * sq));
  vstore4(qb, 0, xq + goff);
}

// Multi-WG global-attention reduce + gate + per-half-head amax (grid (Q_HEADS * 2, M), WG 64, 4 SGs of 16): splits
// HD=128 across 2 WGs per Q-head so M=1 saturates all 32 Xe-cores on TP=2 (64 WGs on 1-card) and M=16 launches 512
// WGs instead of 16, eliminating the single-Xe-core 54-436 MB attn_acc bottleneck at 32k-128k. Paired with
// muse_quant_row(G = 2 * Q_HEADS, n = OUT_N). Bitwise row-independent (Property R) across M=1..16.
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_attn_reduce_gate_h2(__global const uint* restrict ctrl, __global const float* restrict attn_acc,
                                       __global const float2* restrict attn_ms, __global const ushort* restrict g,
                                       __global ushort* restrict attn_out, __global float* restrict amax) {
  __local float hw[TGT], hsm[TGT], red[4];
  // The work-group's maximum and sum have words of their own: sub-group 0 writes its next partial into red[0] while
  // the others may still be reading the result.
  __local float wg_max, wg_sum;
  const uint grp = get_group_id(0), m = get_group_id(1), lid = get_local_id(0);
  const uint h = grp >> 1u, half_id = grp & 1u;
  const uint d = half_id * 64u + lid;
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint pos = ctrl[CTRL_POS];
  const uint kv_stride = ctrl[CTRL_KV_STRIDE];
  const uint n_act = min(ctrl[CTRL_NACT], (uint)M);
  const size_t out_idx = (size_t)m * OUT_N + (size_t)h * HD + d;
  if (m >= n_act) {
    attn_out[out_idx] = 0;
    if (lid == 0u) amax[(size_t)m * (2u * Q_HEADS) + grp] = 0.0f;
    return;
  }
  const uint bound = kv_stride ? ctrl[CTRL_ROW_POS + m] : (pos + m);
  const uint shared_rg = ctrl[CTRL_SHARED_RG];
  const uint nb = reduce_nb(bound, m, pos, n_act, kv_stride, shared_rg, ctrl);

  float o;
  if (nb == 1u) {
    const size_t idx = ((size_t)h * TGT) * M + m;
    const float2 ms = attn_ms[idx];
    o = ms.y > 0.0f ? (attn_acc[idx * HD + d] / ms.y) : 0.0f;
  } else {
    float lmx = -INFINITY;
    for (uint b = lid; b < nb; b += 64u) {
      const float2 ms = attn_ms[((size_t)h * TGT + b) * M + m];
      hw[b] = ms.x;
      hsm[b] = ms.y;
      lmx = fmax(lmx, ms.x);
    }
    lmx = sub_group_reduce_max(lmx);
    if (lane == 0u) red[sg] = lmx;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
      const float r = sub_group_reduce_max(lane < 4u ? red[lane] : -INFINITY);
      if (lane == 0u) wg_max = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gmx = wg_max;
    float lsm = 0.0f;
    for (uint b = lid; b < nb; b += 64u) {
      const float w = hw[b] > -INFINITY ? exp(hw[b] - gmx) : 0.0f;
      hw[b] = w;
      lsm = fma(hsm[b], w, lsm);
    }
    lsm = sub_group_reduce_add(lsm);
    if (lane == 0u) red[sg] = lsm;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg == 0u) {
      const float r = sub_group_reduce_add(lane < 4u ? red[lane] : 0.0f);
      if (lane == 0u) wg_sum = r;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv = wg_sum > 0.0f ? (1.0f / wg_sum) : 0.0f;
    float acc = 0.0f;
    __global const float* restrict ap = attn_acc + (((size_t)h * TGT) * M + m) * HD + d;
    const size_t stride = (size_t)M * HD;
    uint b = 0u;
    for (; b + 4u <= nb; b += 4u) {
      const float a0 = ap[(size_t)(b + 0u) * stride];
      const float a1 = ap[(size_t)(b + 1u) * stride];
      const float a2 = ap[(size_t)(b + 2u) * stride];
      const float a3 = ap[(size_t)(b + 3u) * stride];
      acc = fma(a0, hw[b + 0u], acc);
      acc = fma(a1, hw[b + 1u], acc);
      acc = fma(a2, hw[b + 2u], acc);
      acc = fma(a3, hw[b + 3u], acc);
    }
    for (; b < nb; ++b) acc = fma(ap[(size_t)b * stride], hw[b], acc);
    o = acc * inv;
  }
  const float y = rf(rf(sigmoid_f(bf16f(g[out_idx]))) * rf(o));
  attn_out[out_idx] = rne_bf16(y);
  const float am = sub_group_reduce_max(fabs(y));
  if (lane == 0u) red[sg] = am;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg == 0u) {
    const float r = sub_group_reduce_max(lane < 4u ? red[lane] : 0.0f);
    if (lane == 0u) amax[(size_t)m * (2u * Q_HEADS) + grp] = r;
  }
}
