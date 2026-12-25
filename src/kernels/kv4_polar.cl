// kv4_polar.cl - Asymmetric K8/V4 rotated PolarQuant KV cache kernels for Xe2.
//
// Keeps K in rotated INT8 (kv8.cl layout) and quantizes FWHT-rotated V to 4-bit Gaussian Lloyd-Max
// (128 B/head: -24.8% KV vs kv8, -62.1% vs bf16). Decode reconstructs centroids with an odd quintic
// polynomial over exact integer v = 2*nib - 15 (20.215 dB SNR, zero shuffles/SLM/spills on Xe2).
//
// Defines:
//   KV4_PACK=1        build kv4_polar_pack (bf16 -> FWHT-256 -> 4-bit nibble-packed V + fp16 scale)
//   KV4_DEC=1         build attn_decode_v2_k8v4 (pairs with kv8.cl's attn_reduce_v2_kv8)
//   KV4_SCALE_NORM=0  0: OLS scale <c,y>/<c,c> (default); 1: norm-preserving ||y||/||c||
//   SPARSE_V=0        0: software-pipelined dense V4 loads; 1: skip V4 load when wave peak wt < 1e-6f
//   FA_Q_HEADS / FA_KV_HEADS  head geometry (default 24 / 4)
#ifndef KV4_PACK
#define KV4_PACK 0
#endif
#ifndef KV4_DEC
#define KV4_DEC 0
#endif
#if KV4_PACK + KV4_DEC != 1
#error "kv4_polar: define exactly one of KV4_PACK, KV4_DEC"
#endif

#ifndef KV4_SCALE_NORM
#define KV4_SCALE_NORM 0
#endif
#ifndef SPARSE_V
#define SPARSE_V 0
#endif
#ifndef SPARSE_V_THRESH
#define SPARSE_V_THRESH 1.0e-6f
#endif

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#ifndef FA_Q_HEADS
#define Q_HEADS 24
#define KV_HEADS 4
#else
#ifndef FA_KV_HEADS
#error "kv4_polar: FA_Q_HEADS requires FA_KV_HEADS"
#endif
#define Q_HEADS FA_Q_HEADS
#define KV_HEADS FA_KV_HEADS
#endif
#define GQA (Q_HEADS / KV_HEADS)
#define HD 256
#define KV4_BYTES 128u
#define KV4_WG 256
#define SG 16

#include "bf16.h"
#include "kv8_scheme.h"

// Odd quintic approximation of the 16 N(0, 1) Lloyd-Max centroids over exact integer v = 2*nib - 15
// (MSE = 0.009518, 20.215 dB SNR vs 20.222 dB exact). 12582927.0f = 0x4B400000 + 15 is exact in fp32.
inline float kv4_centroid_poly(uint nib) {
  const float v = as_float(0x4B400000u + (nib << 1)) - 12582927.0f;
  const float v2 = v * v;
  return fma(v2, fma(v2, 9.6440625e-7f, 5.275e-6f), 0.131895645f) * v;
}

#if KV4_PACK
// Exact 256-point FWHT across 16 sub-groups of 16 lanes (2 barriers, bank-conflict-free SLM transpose).
inline float kv4_fwht256(float v, uint i, __local float* buf) {
  const uint sg = i >> 4;
  const uint ln = i & 15u;
  for (uint h = 1u; h < 16u; h <<= 1) {
    const float o = intel_sub_group_shuffle_xor(v, h);
    v = (ln & h) ? (o - v) : (v + o);
  }
  buf[i + sg] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint t = (ln << 4) | sg;
  v = buf[t + ln];
  for (uint h = 1u; h < 16u; h <<= 1) {
    const float o = intel_sub_group_shuffle_xor(v, h);
    v = (ln & h) ? (o - v) : (v + o);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  buf[t + ln] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  v = buf[i + sg];
  barrier(CLK_LOCAL_MEM_FENCE);
  return v;
}

// Branchless 3-step binary search on |z| against the 7 positive Gaussian Lloyd-Max midpoints.
inline uint kv4_quantize_nibble(float z) {
  const float a = fabs(z);
  uint mag = 0u;
  if (a >= 1.10029730f) {
    mag = (a >= 1.84460635f) ? ((a >= 2.40180329f) ? 7u : 6u)
                             : ((a >= 1.43820984f) ? 5u : 4u);
  } else {
    mag = (a >= 0.52308892f) ? ((a >= 0.80044054f) ? 3u : 2u)
                             : ((a >= 0.25860397f) ? 1u : 0u);
  }
  return z >= 0.0f ? (8u + mag) : (7u - mag);
}

inline float kv4_wg_sum(float v, uint sg, uint ln, __local float* red) {
  const float s = sub_group_reduce_add(v);
  if (ln == 0u) red[sg] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  float total = 0.0f;
  if (sg == 0u) total = sub_group_reduce_add(red[ln]);
  if (sg == 0u && ln == 0u) red[0] = total;
  barrier(CLK_LOCAL_MEM_FENCE);
  return red[0];
}

// Grid: (KV_HEADS, nrows). Rotates bf16 V rows with kv8's exact FWHT + KV8_SIGNS, quantizes to 4-bit
// PolarQuant (2 nibbles/byte, low nibble = even dim, high nibble = odd dim), and stores fp16 scale.
__attribute__((reqd_work_group_size(KV4_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void kv4_polar_pack(__global const ushort* restrict v_bf16,
                             __global uchar* restrict v4_out,
                             __global ushort* restrict v_scale,
                             uint row_offset) {
  const uint h = get_group_id(0);
  const uint r = get_group_id(1);
  const uint i = get_local_id(0);
  const uint sg = i >> 4;
  const uint ln = i & 15u;
  __local float xch[HD + 16];
  __local float red[16];

  const size_t row = (size_t)(row_offset + r) * KV_HEADS + h;
  const float x = bf16f(v_bf16[((size_t)r * KV_HEADS + h) * HD + i]);
  const float y = kv8_flip(kv4_fwht256(x, i, xch), i) * 0.0625f;

  const float sum_y2 = kv4_wg_sum(y * y, sg, ln, red);
  const float rms = sqrt(sum_y2) * 0.0625f;  // sqrt(sum_y2 / 256)
  const float z = rms > 0.0f ? (y / rms) : 0.0f;

  const uint q = kv4_quantize_nibble(z);
  const float c = kv4_centroid_poly(q);

  const float sum_c2 = kv4_wg_sum(c * c, sg, ln, red);
#if KV4_SCALE_NORM
  const float scale = sum_c2 > 0.0f ? sqrt(sum_y2 / sum_c2) : 0.0f;
#else
  const float sum_cy = kv4_wg_sum(c * y, sg, ln, red);
  const float scale = sum_c2 > 0.0f ? fmax(0.0f, sum_cy / sum_c2) : 0.0f;
#endif

  if (i == 0u) v_scale[row] = kv8_f16_rne(scale);
  const uint q_odd = intel_sub_group_shuffle_xor(q, 1u);
  if ((i & 1u) == 0u) v4_out[row * KV4_BYTES + (i >> 1)] = (uchar)(q | (q_odd << 4));
}

// Companion exact K8 packer for standalone probes/tests (bf16 -> exact kv8_rotate -> int8 + fp16 scale).
__attribute__((reqd_work_group_size(KV4_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void kv8_rot_pack(__global const ushort* restrict in_bf16,
                           __global char* restrict out_i8,
                           __global ushort* restrict out_scale,
                           uint row_offset) {
  const uint h = get_group_id(0);
  const uint r = get_group_id(1);
  const uint i = get_local_id(0);
  const uint sg = i >> 4;
  const uint ln = i & 15u;
  __local float xch[HD + 16];
  __local float red[16];

  const size_t row = (size_t)(row_offset + r) * KV_HEADS + h;
  const float x = bf16f(in_bf16[((size_t)r * KV_HEADS + h) * HD + i]);
  const float y = kv8_flip(kv4_fwht256(x, i, xch), i) * 0.0625f;

  const float a = sub_group_reduce_max(fabs(y));
  if (ln == 0u) red[sg] = a;
  barrier(CLK_LOCAL_MEM_FENCE);
  float amax = 0.0f;
  if (sg == 0u) amax = sub_group_reduce_max(red[ln]);
  if (sg == 0u && ln == 0u) red[0] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);

  const ushort s16 = kv8_f16_rne(red[0] / 127.0f);
  const float sf = kv8_f16f(s16);
  float q = sf == 0.0f ? 0.0f : rint(y / sf);
  q = fmin(fmax(q, -127.0f), 127.0f);
  out_i8[row * HD + i] = (char)(int)q;
  if (i == 0u) out_scale[row] = s16;
}
#endif  // KV4_PACK

#if KV4_DEC
#ifndef M
#define M 1
#endif
#ifndef CTRL_POS
#define CTRL_POS 0
#endif
#ifndef CTRL_NACT
#define CTRL_NACT 1
#endif
#ifndef TGT
#define TGT 32
#endif

#define WAVE_P 16
#define PER_LANE 16
#define PART 258
#define NPR (M * GQA)
#define NOWN ((NPR + SG - 1) / SG)
#define DOT_SLM (NPR <= 8)
#define PFD 2u
#define SSCALE 0.0625f
#define EXPF(x) exp(x)

inline uint v2_ppw(uint len) {
  uint p = (len + TGT - 1u) / TGT;
  p = (p + 63u) & ~63u;
  return max(64u, p);
}

inline float kv4_decode_scale(__global const ushort* p, size_t index) {
  return vload_half(index, (__global const half*)p);
}

inline float kv8_deq(int x, float s, float ns) { return fma(as_float(0x4B400000 + x), s, ns); }

inline void load_k8(__global const char* restrict kv_k, __global const ushort* restrict k_scale,
                    uint p, uint j, bool ok, char* kq, float* ksc) {
  if (ok) {
    const size_t r = (size_t)p * KV_HEADS + j;
    __global const uchar* row = (__global const uchar*)(kv_k + r * HD);
    *ksc = kv4_decode_scale(k_scale, r);
    const uchar8 a = intel_sub_group_block_read_uc8(row);
    const uchar8 b = intel_sub_group_block_read_uc8(row + 128);
    kq[0] = as_char(a.s0);  kq[1] = as_char(a.s1);  kq[2] = as_char(a.s2);  kq[3] = as_char(a.s3);
    kq[4] = as_char(a.s4);  kq[5] = as_char(a.s5);  kq[6] = as_char(a.s6);  kq[7] = as_char(a.s7);
    kq[8] = as_char(b.s0);  kq[9] = as_char(b.s1);  kq[10] = as_char(b.s2); kq[11] = as_char(b.s3);
    kq[12] = as_char(b.s4); kq[13] = as_char(b.s5); kq[14] = as_char(b.s6); kq[15] = as_char(b.s7);
  } else {
    for (uint t = 0; t < PER_LANE; ++t) kq[t] = 0;
    *ksc = 0.0f;
  }
}

// Bijection over [0, 255]: 4 sub-groups share one 16r x 16x1c (32-byte wide) 2D block load of 64 nibbles/row.
inline uint v4_dim(uint sgid, uint lane) { return 64u * (sgid >> 2) + 4u * lane + (sgid & 3u); }

inline void load_v4(__global const uchar* restrict kv_v4, __global const ushort* restrict v_scale,
                    uint p0, uint j, uint sgid, uint lane, uint last, float* vreg) {
  ushort packed[WAVE_P];
  intel_sub_group_2d_block_read_16b_16r16x1c((__global void*)(kv_v4 + (size_t)j * KV4_BYTES),
      KV4_BYTES, last + 1u, KV_HEADS * KV4_BYTES, (int2)((int)((sgid >> 2) * 16u), (int)p0), packed);
  const uint p = p0 + lane;
  const float scale = p <= last ? kv4_decode_scale(v_scale, (size_t)p * KV_HEADS + j) : 0.0f;
  const uint shift = (sgid & 3u) * 4u;
#pragma unroll
  for (uint s = 0; s < WAVE_P; ++s) {
    const uint nib = ((uint)packed[s] >> shift) & 0xFu;
    vreg[s] = kv4_centroid_poly(nib) * intel_sub_group_shuffle(scale, s);
  }
}

// Same output partials contract as attn_decode_v2_kv8: [Q_HEADS][TGT][M][258] (pairs with attn_reduce_v2_kv8).
__attribute__((reqd_work_group_size(KV4_WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_decode_v2_k8v4(__global const uint* restrict ctrl,
                                  __global const float* restrict attn_q,
                                  __global const char* restrict kv_k,
                                  __global const ushort* restrict k_scale,
                                  __global const uchar* restrict kv_v4,
                                  __global const ushort* restrict v_scale,
                                  __global float* restrict attn_part) {
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;
  const uint lane = lid % SG;

  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (n_act == 0) return;

  const uint s0 = v2_ppw(pos + 1u);
  const uint s1 = v2_ppw(pos + n_act);
  uint msplit = 1u;
  while (msplit < n_act && v2_ppw(pos + msplit + 1u) == s0) ++msplit;
  const bool live0 = blk * s0 < pos + msplit;
  const bool live1 = msplit < n_act && blk * s1 < pos + n_act;
  if (!live0 && !live1) return;

  __local float qpack[NPR * HD];
#if DOT_SLM
  __local float dot_x[NPR][WAVE_P * (SG + 1)];
#else
  __local float sc_x[2][NPR][WAVE_P];
#endif
  __local float wt_x[2][NPR][WAVE_P];
  __local float rs_x[2][NPR];
#if SPARSE_V
  __local float wmax_x[2][NPR];
#endif

  for (uint i = lid; i < NPR * HD; i += KV4_WG) {
    const uint pr = i / HD, d = i % HD;
    const uint m = pr / GQA, qhl = pr % GQA;
    qpack[i] = m < n_act ? attn_q[((size_t)m * Q_HEADS + j * GQA + qhl) * HD + d] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float mx[NOWN], sm[NOWN], acc[NPR];
  for (uint k = 0; k < NOWN; ++k) { mx[k] = -INFINITY; sm[k] = 0.0f; }
  for (uint q = 0; q < NPR; ++q) acc[q] = 0.0f;
  const uint dim = v4_dim(sgid, lane);
  uint wc = 0u;

  for (uint g = 0u; g < 2u; ++g) {
    const uint mlo = g ? msplit : 0u, mhi = g ? n_act : msplit;
    if (mlo >= mhi) continue;
    const uint s = g ? s1 : s0;
    const uint end = pos + mhi;
    const uint bstart = blk * s;
    if (bstart >= end) continue;
    const uint bend = min(bstart + s, end);
    const uint last = end - 1u;
    const uint nwaves = (bend - bstart + WAVE_P - 1u) / WAVE_P;

    char kq[PER_LANE];
    float ksc, vreg[WAVE_P];
    load_k8(kv_k, k_scale, bstart + sgid, j, bstart + sgid <= last, kq, &ksc);
#if !SPARSE_V
    load_v4(kv_v4, v_scale, bstart, j, sgid, lane, last, vreg);
#endif

    for (uint w = 0u; w < nwaves; ++w, ++wc) {
      const uint p0 = bstart + w * WAVE_P;
      const uint buf = wc & 1u;

      // Prefetch K (sub-groups 0..3) and K scales (8). Dense mode also prefetches V4 halves (4..5) and V scales (9).
      if (w + PFD < nwaves) {
        if (sgid < 4u)
          intel_sub_group_2d_block_prefetch_16b_16r16x2c(
              (__global void*)(kv_k + (size_t)j * HD), HD, last + 1u, KV_HEADS * HD,
              (int2)((int)(32u * sgid), (int)(p0 + PFD * WAVE_P)));
#if !SPARSE_V
        if (sgid == 4u || sgid == 5u)
          intel_sub_group_2d_block_prefetch_16b_16r16x2c(
              (__global void*)(kv_v4 + (size_t)j * KV4_BYTES), KV4_BYTES, last + 1u, KV_HEADS * KV4_BYTES,
              (int2)((int)(32u * (sgid - 4u)), (int)(p0 + PFD * WAVE_P)));
        if (sgid == 8u || sgid == 9u)
          prefetch((sgid == 8u ? k_scale : v_scale) + (size_t)(p0 + PFD * WAVE_P) * KV_HEADS, WAVE_P * KV_HEADS);
#else
        if (sgid == 8u)
          prefetch(k_scale + (size_t)(p0 + PFD * WAVE_P) * KV_HEADS, WAVE_P * KV_HEADS);
#endif
      }

#pragma unroll
      for (uint pr = 0; pr < NPR; ++pr) {
        const uint m = pr / GQA;
        if (m < mlo || m >= mhi) continue;
        float qv[PER_LANE];
        const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[pr * HD]);
        const uint8 qb = intel_sub_group_block_read8((__local const uint*)&qpack[pr * HD + 128]);
        qv[0] = as_float(qa.s0); qv[1] = as_float(qa.s1); qv[2] = as_float(qa.s2);
        qv[3] = as_float(qa.s3); qv[4] = as_float(qa.s4); qv[5] = as_float(qa.s5);
        qv[6] = as_float(qa.s6); qv[7] = as_float(qa.s7);
        qv[8] = as_float(qb.s0); qv[9] = as_float(qb.s1); qv[10] = as_float(qb.s2);
        qv[11] = as_float(qb.s3); qv[12] = as_float(qb.s4); qv[13] = as_float(qb.s5);
        qv[14] = as_float(qb.s6); qv[15] = as_float(qb.s7);
        float a = 0.0f;
        const float nks = -12582912.0f * ksc;
        for (uint t = 0; t < PER_LANE; ++t) a = fma(qv[t], kv8_deq(kq[t], ksc, nks), a);
#if DOT_SLM
        dot_x[pr][sgid * (SG + 1) + lane] = a;
#else
        for (uint stride = SG / 2; stride > 0; stride >>= 1)
          a += intel_sub_group_shuffle_down(a, a, stride);
        if (lane == 0) sc_x[buf][pr][sgid] = a;
#endif
      }
      barrier(CLK_LOCAL_MEM_FENCE);

#pragma unroll
      for (uint k = 0; k < NOWN; ++k) {
        const uint pr = sgid + SG * k;
        if (pr >= NPR) continue;
        const uint m = pr / GQA;
        if (m < mlo || m >= mhi) {
#if SPARSE_V
          if (lane == 0) wmax_x[buf][pr] = 0.0f;
#endif
          continue;
        }
        const uint bound = pos + m;
#if DOT_SLM
        float x[SG];
        for (uint l = 0; l < SG; ++l) x[l] = dot_x[pr][lane * (SG + 1) + l];
        for (uint stride = SG / 2; stride > 0; stride >>= 1)
          for (uint l = 0; l < stride; ++l) x[l] += x[l + stride];
        const float mine = p0 + lane <= bound ? x[0] * SSCALE : -INFINITY;
#else
        const float mine = p0 + lane <= bound ? sc_x[buf][pr][lane] * SSCALE : -INFINITY;
#endif
        const float nmx = fmax(mx[k], sub_group_reduce_max(mine));
        float resc, wl;
        if (nmx > -INFINITY) {
          resc = EXPF(mx[k] - nmx);
          wl = EXPF(mine - nmx);
        } else {
          resc = 1.0f;
          wl = 0.0f;
        }
        float ssum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) ssum += intel_sub_group_shuffle(wl, s2);
        if (nmx > -INFINITY) {
          sm[k] = fma(sm[k], resc, ssum);
          mx[k] = nmx;
        }
        wt_x[buf][pr][lane] = wl;
        if (lane == 0) rs_x[buf][pr] = resc;
#if SPARSE_V
        const float wmx = sub_group_reduce_max(wl);
        if (lane == 0) wmax_x[buf][pr] = wmx;
#endif
      }
      barrier(CLK_LOCAL_MEM_FENCE);

#if SPARSE_V
      float wave_peak = 0.0f;
#pragma unroll
      for (uint pr = 0; pr < NPR; ++pr) wave_peak = fmax(wave_peak, wmax_x[buf][pr]);
      if (wave_peak >= SPARSE_V_THRESH) {
        load_v4(kv_v4, v_scale, p0, j, sgid, lane, last, vreg);
#pragma unroll
        for (uint pr = 0; pr < NPR; ++pr) {
          const uint m = pr / GQA;
          if (m < mlo || m >= mhi) continue;
          const float wl = wt_x[buf][pr][lane];
          float tsum = 0.0f;
          for (uint s2 = 0; s2 < WAVE_P; ++s2) tsum = fma(intel_sub_group_shuffle(wl, s2), vreg[s2], tsum);
          acc[pr] = fma(acc[pr], rs_x[buf][pr], tsum);
        }
      } else {
#pragma unroll
        for (uint pr = 0; pr < NPR; ++pr) {
          const uint m = pr / GQA;
          if (m < mlo || m >= mhi) continue;
          acc[pr] *= rs_x[buf][pr];
        }
      }
      if (w + 1u < nwaves)
        load_k8(kv_k, k_scale, p0 + WAVE_P + sgid, j, p0 + WAVE_P + sgid <= last, kq, &ksc);
#else
#pragma unroll
      for (uint pr = 0; pr < NPR; ++pr) {
        const uint m = pr / GQA;
        if (m < mlo || m >= mhi) continue;
        const float wl = wt_x[buf][pr][lane];
        float tsum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) tsum = fma(intel_sub_group_shuffle(wl, s2), vreg[s2], tsum);
        acc[pr] = fma(acc[pr], rs_x[buf][pr], tsum);
      }
      if (w + 1u < nwaves) {
        load_k8(kv_k, k_scale, p0 + WAVE_P + sgid, j, p0 + WAVE_P + sgid <= last, kq, &ksc);
        load_v4(kv_v4, v_scale, p0 + WAVE_P, j, sgid, lane, last, vreg);
      }
#endif
    }

#pragma unroll
    for (uint pr = 0; pr < NPR; ++pr) {
      const uint m = pr / GQA, qhl = pr % GQA;
      if (m < mlo || m >= mhi) continue;
      __global float* restrict out =
          attn_part + (((size_t)(j * GQA + qhl) * TGT + blk) * M + m) * PART;
      out[2 + dim] = acc[pr];
      if (pr % SG == sgid && lane == 0) { out[0] = mx[pr / SG]; out[1] = sm[pr / SG]; }
    }
  }
}
#endif  // KV4_DEC
