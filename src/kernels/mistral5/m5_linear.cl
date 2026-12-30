// Mistral 5 tiled W8A16 / W4A16 projections, BF16 linears and greedy selection.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "bf16.h"

#define SG 16

// A subgroup owns 16 output columns. For a small projection the four
// subgroups split K, always at the same boundaries, including M=1.
// Each weight is shared by up to four rows without changing FMA order.
inline float4 load_x(__global const ushort* x, uint k, uint K, uint rows) {
  return (float4)(bf16f(x[k]), rows > 1 ? bf16f(x[K + k]) : 0.0f,
                  rows > 2 ? bf16f(x[2 * K + k]) : 0.0f, rows > 3 ? bf16f(x[3 * K + k]) : 0.0f);
}

inline float4 broadcast_x(float4 v, uint j) {
  return (float4)(sub_group_broadcast(v.s0, j), sub_group_broadcast(v.s1, j),
                  sub_group_broadcast(v.s2, j), sub_group_broadcast(v.s3, j));
}

// Match upload_linear_int8. The wide projections never split K.
inline uint i8_tile(uint nt, uint g, uint K, uint N) {
  return ((N >= 4096 || (N >= 3072 && K >= 1536)) && K % 64 == 0)
             ? ((g / 4) * (N / 16) + nt) * 4 + g % 4
             : nt * (K / 16) + g;
}

// Match upload_linear_int4: 512B-aligned tiles in K-major 2 KiB runs for wide projections (N >= 3072, ng % 4 == 0).
inline uint i4_tile(uint nt, uint g, uint ng, uint N) {
  return (N >= 3072u && (ng & 3u) == 0u) ? (((g >> 2) * (N >> 4) + nt) * 4u + (g & 3u)) : (nt * ng + g);
}

inline ushort m5_clamped_relu2_val(float xv, float clamp_scale) {
  if (xv <= 0.0f) return (ushort)0;
  const float sc = xv / clamp_scale;
  const float cb = bf16f(rne_bf16(clamp_scale));
  if (sc >= 5.5f && clamp_scale == cb) return rne_bf16(cb * cb);
  const float c = bf16f(rne_bf16(clamp_scale * tanh(sc)));
  return c > 0.0f ? rne_bf16(c * c) : (ushort)0;
}

// Bit-exact signed 4-bit decode (nib in 0..15 -> -8.0f..+7.0f) via magic float 2^23.
inline float i4_sym_f32(uint nib) {
  return as_float(0x4B000000u | nib) - 8388616.0f;
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_linear(__global const uchar* w, __global const float* scales,
                        __global const ushort* x, __global float* out, uint K, uint N,
                        uint rows, uint int4_w, uint split, float clamp_scale) {
  const uint sg = get_local_id(0) >> 4;
  const uint lane = get_local_id(0) & 15;
  const uint nt = split ? get_group_id(0) : get_group_id(0) * 4 + sg;
  const uint n = nt * 16 + lane;
  const uint row = get_group_id(1) * 4;
  x += row * K;
  rows = min(4u, rows - row);
  const uint groups = K / (int4_w ? 64 : 16);
  const uint first = split ? sg * (groups / 4) : 0;
  const uint end = split && sg != 3 ? first + groups / 4 : groups;
  float4 acc = 0.0f;
#define M5_I4_LOOP(SUM_DECL, LOAD_V, FMA_V, ACC_UPDATE)                                 \
  if (first < end) {                                                                    \
    __global const uint* w_u32 = (__global const uint*)w;                               \
    __global const ushort* sc_u16 = (__global const ushort*)scales;                     \
    const size_t tidx0 = (size_t)i4_tile(nt, first, groups, N);                         \
    uint8 q8_cur = intel_sub_group_block_read8(w_u32 + tidx0 * 128u);                   \
    float sc_cur = (float)as_half(intel_sub_group_block_read_us(sc_u16 + tidx0 * 16u)); \
    for (uint g = first; g < end; ++g) {                                                \
      const uint8 q8 = q8_cur;                                                          \
      const float sc = sc_cur;                                                          \
      if (g + 1 < end) {                                                                \
        const size_t ntidx = (size_t)i4_tile(nt, g + 1u, groups, N);                    \
        q8_cur = intel_sub_group_block_read8(w_u32 + ntidx * 128u);                     \
        sc_cur = (float)as_half(intel_sub_group_block_read_us(sc_u16 + ntidx * 16u));   \
      }                                                                                 \
      const uint qs[8] = {q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7};      \
      SUM_DECL                                                                          \
      _Pragma("unroll")                                                                 \
      for (uint t = 0; t < 4; ++t) {                                                    \
        const uint xbase = g * 64 + t * 16;                                       \
        LOAD_V                                                                          \
        _Pragma("unroll")                                                               \
        for (uint i = 0; i < 2; ++i) {                                                  \
          const uint q = qs[t * 2 + i];                                                 \
          _Pragma("unroll")                                                             \
          for (uint j = 0; j < 8; ++j) {                                                \
            const uint bj = 8 * i + j;                                                  \
            const float a = i4_sym_f32((q >> (4 * j)) & 15u);                           \
            FMA_V                                                                       \
          }                                                                             \
        }                                                                               \
      }                                                                                 \
      ACC_UPDATE                                                                        \
    }                                                                                   \
  }

#define M5_I8_LOOP(LOAD_V, FMA_V)                                                       \
  for (uint g = first; g < end; g += 4) {                                               \
    __global const uchar* tile = w + i8_tile(nt, g, K, N) * 256;                        \
    char16 q[4];                                                                        \
    _Pragma("unroll")                                                                   \
    for (uint t = 0; t < 4; ++t) q[t] = as_char16(intel_sub_group_block_read_uc16(tile + t * 256)); \
    _Pragma("unroll")                                                                   \
    for (uint t = 0; t < 4; ++t) {                                                      \
      const uint xbase = (g + t) * 16;                                            \
      LOAD_V                                                                            \
      const float16 wf = convert_float16(q[t]);                                         \
      _Pragma("unroll")                                                                 \
      for (uint j = 0; j < 16; ++j) {                                                   \
        const float wj = wf[j];                                                         \
        FMA_V                                                                           \
      }                                                                                 \
    }                                                                                   \
  }

  const bool i8_fast = (split ? (K % 256 == 0) : (K % 64 == 0));
  if (int4_w) {
    if (rows == 1) {
      M5_I4_LOOP(float sum = 0.0f;,
                 const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase));,
                 sum = fma(a, sub_group_broadcast(v0, bj), sum);,
                 acc.s0 = fma(sum, sc, acc.s0);)
    } else if (rows == 2) {
      M5_I4_LOOP(float2 sum = 0.0f;,
                 const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase)); const float v1 = bf16f(intel_sub_group_block_read_us(x + K + xbase));,
                 sum.s0 = fma(a, sub_group_broadcast(v0, bj), sum.s0);
                 sum.s1 = fma(a, sub_group_broadcast(v1, bj), sum.s1);,
                 acc.s0 = fma(sum.s0, sc, acc.s0); acc.s1 = fma(sum.s1, sc, acc.s1);)
    } else if (rows == 3) {
      M5_I4_LOOP(float3 sum = 0.0f;,
                 const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase)); const float v1 = bf16f(intel_sub_group_block_read_us(x + K + xbase));
                 const float v2 = bf16f(intel_sub_group_block_read_us(x + 2 * K + xbase));,
                 sum.s0 = fma(a, sub_group_broadcast(v0, bj), sum.s0);
                 sum.s1 = fma(a, sub_group_broadcast(v1, bj), sum.s1);
                 sum.s2 = fma(a, sub_group_broadcast(v2, bj), sum.s2);,
                 acc.s0 = fma(sum.s0, sc, acc.s0); acc.s1 = fma(sum.s1, sc, acc.s1);
                 acc.s2 = fma(sum.s2, sc, acc.s2);)
    } else {
      M5_I4_LOOP(float4 sum = 0.0f;,
                 const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase)); const float v1 = bf16f(intel_sub_group_block_read_us(x + K + xbase));
                 const float v2 = bf16f(intel_sub_group_block_read_us(x + 2 * K + xbase)); const float v3 = bf16f(intel_sub_group_block_read_us(x + 3 * K + xbase));,
                 sum.s0 = fma(a, sub_group_broadcast(v0, bj), sum.s0);
                 sum.s1 = fma(a, sub_group_broadcast(v1, bj), sum.s1);
                 sum.s2 = fma(a, sub_group_broadcast(v2, bj), sum.s2);
                 sum.s3 = fma(a, sub_group_broadcast(v3, bj), sum.s3);,
                 acc = fma(sum, (float4)sc, acc);)
    }
  } else if (i8_fast) {
    // Each of the four K slices must end on a whole group of four reads.
    if (rows == 1) {
      M5_I8_LOOP(const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase));,
                 acc.s0 = fma(wj, sub_group_broadcast(v0, j), acc.s0);)
    } else if (rows == 2) {
      M5_I8_LOOP(const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase)); const float v1 = bf16f(intel_sub_group_block_read_us(x + K + xbase));,
                 acc.s0 = fma(wj, sub_group_broadcast(v0, j), acc.s0);
                 acc.s1 = fma(wj, sub_group_broadcast(v1, j), acc.s1);)
    } else if (rows == 3) {
      M5_I8_LOOP(const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase)); const float v1 = bf16f(intel_sub_group_block_read_us(x + K + xbase));
                 const float v2 = bf16f(intel_sub_group_block_read_us(x + 2 * K + xbase));,
                 acc.s0 = fma(wj, sub_group_broadcast(v0, j), acc.s0);
                 acc.s1 = fma(wj, sub_group_broadcast(v1, j), acc.s1);
                 acc.s2 = fma(wj, sub_group_broadcast(v2, j), acc.s2);)
    } else {
      M5_I8_LOOP(const float v0 = bf16f(intel_sub_group_block_read_us(x + xbase)); const float v1 = bf16f(intel_sub_group_block_read_us(x + K + xbase));
                 const float v2 = bf16f(intel_sub_group_block_read_us(x + 2 * K + xbase)); const float v3 = bf16f(intel_sub_group_block_read_us(x + 3 * K + xbase));,
                 acc.s0 = fma(wj, sub_group_broadcast(v0, j), acc.s0);
                 acc.s1 = fma(wj, sub_group_broadcast(v1, j), acc.s1);
                 acc.s2 = fma(wj, sub_group_broadcast(v2, j), acc.s2);
                 acc.s3 = fma(wj, sub_group_broadcast(v3, j), acc.s3);)
    }
  } else if (rows == 1) {
    for (uint g = first; g < end; ++g) {
      const char16 q = as_char16(intel_sub_group_block_read_uc16(w + i8_tile(nt, g, K, N) * 256));
      const float v = bf16f(x[g * 16 + lane]);
#pragma unroll
      for (uint j = 0; j < 16; ++j) acc.s0 = fma((float)q[j], sub_group_broadcast(v, j), acc.s0);
    }
  } else {
    for (uint g = first; g < end; ++g) {
      const char16 q = as_char16(intel_sub_group_block_read_uc16(w + i8_tile(nt, g, K, N) * 256));
      const float4 v = load_x(x, g * 16 + lane, K, rows);
#pragma unroll
      for (uint j = 0; j < 16; ++j) acc = fma((float4)((float)q[j]), broadcast_x(v, j), acc);
    }
  }
#undef M5_I8_LOOP
#undef M5_I4_LOOP
  __local float4 sm[4][16];
  if (split) {
    sm[sg][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg != 0) return;
    acc = sm[0][lane] + sm[1][lane] + sm[2][lane] + sm[3][lane];
  }
  if (!int4_w) acc *= scales[n];
  if (clamp_scale > 0.0f) {
    __global ushort* ob = (__global ushort*)out;
    for (uint i = 0; i < rows; ++i) ob[(row + i) * N + n] = m5_clamped_relu2_val(acc[i], clamp_scale);
  } else {
    for (uint i = 0; i < rows; ++i) out[(row + i) * N + n] = acc[i];
  }
}

// Opt-in prompt pass. The integer weights are exact BF16 operands. DPAS
// groups products differently from the serial FMAs, so verification never
// switches to this kernel based on the number of drafts.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_dpas(__global const uchar* w, __global const float* scales,
                      __global const ushort* x, __global float* out, uint K, uint N,
                      uint rows, uint int4_w, float clamp_scale) {
  const uint lane = get_local_id(0) & 15;
  const uint nt = get_group_id(0) * 4 + get_local_id(0) / 16;
  const uint n = nt * 16 + lane;
  const uint row = get_group_id(1) * 8;
  float8 acc = 0.0f;
  const uint ng = K / 64u;
  for (uint g = 0; g < ng; ++g) {
    const size_t tidx = int4_w ? (size_t)i4_tile(nt, g, ng, N) : 0u;
    uint qs[8];
    if (int4_w) {
      const uint8 q8 = intel_sub_group_block_read8((__global const uint*)w + tidx * 128u);
      qs[0] = q8.s0; qs[1] = q8.s1; qs[2] = q8.s2; qs[3] = q8.s3;
      qs[4] = q8.s4; qs[5] = q8.s5; qs[6] = q8.s6; qs[7] = q8.s7;
    }
    float8 sum = 0.0f;
    for (uint t = 0; t < 4; ++t) {
      short8 a;
      int8 b;
#pragma unroll
      for (uint i = 0; i < 8; ++i)
        a[i] = x[min(row + i, rows - 1) * K + g * 64 + t * 16 + lane];
      if (int4_w) {
#pragma unroll
        for (uint j = 0; j < 2; ++j) {
          uint q = qs[t * 2 + j];
#pragma unroll
          for (uint i = 0; i < 4; ++i) {
            float lo = (float)((int)(q & 15) - 8);
            float hi = (float)((int)((q >> 4) & 15) - 8);
            b[j * 4 + i] = (as_uint(lo) >> 16) | (as_uint(hi) & 0xffff0000u);
            q >>= 8;
          }
        }
      } else {
        const char16 q = as_char16(intel_sub_group_block_read_uc16(w + i8_tile(nt, g * 4 + t, K, N) * 256));
#pragma unroll
        for (uint i = 0; i < 8; ++i)
          b[i] = (as_uint((float)q[2 * i]) >> 16) | (as_uint((float)q[2 * i + 1]) & 0xffff0000u);
      }
      sum = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, sum);
    }
    const float sc = int4_w ? (float)as_half(intel_sub_group_block_read_us((__global const ushort*)scales + tidx * 16u)) : 1.0f;
    acc = fma(sum, (float8)sc, acc);
  }
  if (!int4_w) acc *= scales[n];
  if (clamp_scale > 0.0f) {
    __global ushort* ob = (__global ushort*)out;
    for (uint i = 0; i < min(8u, rows - row); ++i) ob[(row + i) * N + n] = m5_clamped_relu2_val(acc[i], clamp_scale);
  } else {
    for (uint i = 0; i < min(8u, rows - row); ++i) out[(row + i) * N + n] = acc[i];
  }
}

// Row-major BF16 GEMV: w [N][K] bf16, x [K] bf16 -> out [N] fp32.
// Grid: (ceil(N / 4), 1, 1), WG: (64, 1, 1) — 4 subgroups, 1 output row per subgroup.
// Uses coalesced 4-way unrolled loads (64 bf16 per iteration when K % 64 == 0).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_gemv_bf16(__global const ushort* restrict w,
                           __global const ushort* restrict x,
                           __global float* restrict out,
                           uint K,
                           uint N) {
  x += get_group_id(1) * K;
  out += get_group_id(1) * N;
  const uint sgid = get_local_id(0) >> 4;
  const uint lane = get_local_id(0) & 15;
  const uint n = get_group_id(0) * 4 + sgid;
  if (n >= N) return;

  __global const ushort* row = w + (size_t)n * K;
  float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  uint k0 = 0;
  if ((((size_t)row | (size_t)x) & 3u) == 0u) {
    for (; k0 + 128 <= K; k0 += 128) {
      const ushort8 w8 = intel_sub_group_block_read_us8(row + k0);
      const ushort8 x8 = intel_sub_group_block_read_us8(x + k0);
      acc0 = fma(bf16f(w8.s0), bf16f(x8.s0), acc0);
      acc1 = fma(bf16f(w8.s1), bf16f(x8.s1), acc1);
      acc2 = fma(bf16f(w8.s2), bf16f(x8.s2), acc2);
      acc3 = fma(bf16f(w8.s3), bf16f(x8.s3), acc3);
      acc0 = fma(bf16f(w8.s4), bf16f(x8.s4), acc0);
      acc1 = fma(bf16f(w8.s5), bf16f(x8.s5), acc1);
      acc2 = fma(bf16f(w8.s6), bf16f(x8.s6), acc2);
      acc3 = fma(bf16f(w8.s7), bf16f(x8.s7), acc3);
    }
  }
  uint k = k0 + lane;
  for (; k + 48 < K; k += 64) {
    acc0 = fma(bf16f(row[k]), bf16f(x[k]), acc0);
    acc1 = fma(bf16f(row[k + 16]), bf16f(x[k + 16]), acc1);
    acc2 = fma(bf16f(row[k + 32]), bf16f(x[k + 32]), acc2);
    acc3 = fma(bf16f(row[k + 48]), bf16f(x[k + 48]), acc3);
  }
  float acc = (acc0 + acc1) + (acc2 + acc3);
  for (; k < K; k += 16) {
    acc = fma(bf16f(row[k]), bf16f(x[k]), acc);
  }
  acc = sub_group_reduce_add(acc);
  if (lane == 0) out[n] = acc;
}

// 4-way K-split multi-row BF16 GEMV for narrow projections (N <= 128, e.g. gdp_w_decay_beta N=96,
// dsa_idx_wk N=128): 1 output row per WG -> 96/128 WGs saturating all 20 Xe2 cores while sharing
// BF16 weights across up to 4 rows with identical fixed K-quarter reduction order across M=1..32.
// Grid: (N, ceil(rows / 4), 1), WG: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_gemv_bf16_ksplit(__global const ushort* restrict w,
                                  __global const ushort* restrict x,
                                  __global float* restrict out,
                                  uint K,
                                  uint N,
                                  uint rows) {
  const uint sgid = get_local_id(0) >> 4;
  const uint lane = get_local_id(0) & 15u;
  const uint n = get_group_id(0);
  const uint r0 = get_group_id(1) * 4u;
  const uint rc = min(4u, rows - r0);
  const uint qk = K >> 2;
  const uint k_beg = sgid * qk;
  const uint k_end = k_beg + qk;

  __global const ushort* row = w + (size_t)n * K;
  __global const ushort* xr = x + (size_t)r0 * K;
  float4 y = (float4)0.0f;

  if (rc == 1u) {
    float4 a0 = (float4)0.0f;
    for (uint k = k_beg; k < k_end; k += 128u) {
      const ushort8 w8 = intel_sub_group_block_read_us8(row + k);
      const ushort8 x0 = intel_sub_group_block_read_us8(xr + k);
      a0.s0 = fma(bf16f(w8.s0), bf16f(x0.s0), a0.s0);
      a0.s1 = fma(bf16f(w8.s1), bf16f(x0.s1), a0.s1);
      a0.s2 = fma(bf16f(w8.s2), bf16f(x0.s2), a0.s2);
      a0.s3 = fma(bf16f(w8.s3), bf16f(x0.s3), a0.s3);
      a0.s0 = fma(bf16f(w8.s4), bf16f(x0.s4), a0.s0);
      a0.s1 = fma(bf16f(w8.s5), bf16f(x0.s5), a0.s1);
      a0.s2 = fma(bf16f(w8.s6), bf16f(x0.s6), a0.s2);
      a0.s3 = fma(bf16f(w8.s7), bf16f(x0.s7), a0.s3);
    }
    y.s0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
  } else if (rc == 2u) {
    float4 a0 = (float4)0.0f, a1 = (float4)0.0f;
    for (uint k = k_beg; k < k_end; k += 128u) {
      const ushort8 w8 = intel_sub_group_block_read_us8(row + k);
      const ushort8 x0 = intel_sub_group_block_read_us8(xr + k);
      const ushort8 x1 = intel_sub_group_block_read_us8(xr + K + k);
      const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
      const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
      a0.s0 = fma(w0, bf16f(x0.s0), a0.s0); a1.s0 = fma(w0, bf16f(x1.s0), a1.s0);
      a0.s1 = fma(w1, bf16f(x0.s1), a0.s1); a1.s1 = fma(w1, bf16f(x1.s1), a1.s1);
      a0.s2 = fma(w2, bf16f(x0.s2), a0.s2); a1.s2 = fma(w2, bf16f(x1.s2), a1.s2);
      a0.s3 = fma(w3, bf16f(x0.s3), a0.s3); a1.s3 = fma(w3, bf16f(x1.s3), a1.s3);
      a0.s0 = fma(w4, bf16f(x0.s4), a0.s0); a1.s0 = fma(w4, bf16f(x1.s4), a1.s0);
      a0.s1 = fma(w5, bf16f(x0.s5), a0.s1); a1.s1 = fma(w5, bf16f(x1.s5), a1.s1);
      a0.s2 = fma(w6, bf16f(x0.s6), a0.s2); a1.s2 = fma(w6, bf16f(x1.s6), a1.s2);
      a0.s3 = fma(w7, bf16f(x0.s7), a0.s3); a1.s3 = fma(w7, bf16f(x1.s7), a1.s3);
    }
    y.s0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
    y.s1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
  } else if (rc == 3u) {
    float4 a0 = (float4)0.0f, a1 = (float4)0.0f, a2 = (float4)0.0f;
    for (uint k = k_beg; k < k_end; k += 128u) {
      const ushort8 w8 = intel_sub_group_block_read_us8(row + k);
      const ushort8 x0 = intel_sub_group_block_read_us8(xr + k);
      const ushort8 x1 = intel_sub_group_block_read_us8(xr + K + k);
      const ushort8 x2 = intel_sub_group_block_read_us8(xr + 2u * K + k);
      const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
      const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
      a0.s0 = fma(w0, bf16f(x0.s0), a0.s0); a1.s0 = fma(w0, bf16f(x1.s0), a1.s0); a2.s0 = fma(w0, bf16f(x2.s0), a2.s0);
      a0.s1 = fma(w1, bf16f(x0.s1), a0.s1); a1.s1 = fma(w1, bf16f(x1.s1), a1.s1); a2.s1 = fma(w1, bf16f(x2.s1), a2.s1);
      a0.s2 = fma(w2, bf16f(x0.s2), a0.s2); a1.s2 = fma(w2, bf16f(x1.s2), a1.s2); a2.s2 = fma(w2, bf16f(x2.s2), a2.s2);
      a0.s3 = fma(w3, bf16f(x0.s3), a0.s3); a1.s3 = fma(w3, bf16f(x1.s3), a1.s3); a2.s3 = fma(w3, bf16f(x2.s3), a2.s3);
      a0.s0 = fma(w4, bf16f(x0.s4), a0.s0); a1.s0 = fma(w4, bf16f(x1.s4), a1.s0); a2.s0 = fma(w4, bf16f(x2.s4), a2.s0);
      a0.s1 = fma(w5, bf16f(x0.s5), a0.s1); a1.s1 = fma(w5, bf16f(x1.s5), a1.s1); a2.s1 = fma(w5, bf16f(x2.s5), a2.s1);
      a0.s2 = fma(w6, bf16f(x0.s6), a0.s2); a1.s2 = fma(w6, bf16f(x1.s6), a1.s2); a2.s2 = fma(w6, bf16f(x2.s6), a2.s2);
      a0.s3 = fma(w7, bf16f(x0.s7), a0.s3); a1.s3 = fma(w7, bf16f(x1.s7), a1.s3); a2.s3 = fma(w7, bf16f(x2.s7), a2.s3);
    }
    y.s0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
    y.s1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
    y.s2 = sub_group_reduce_add((a2.s0 + a2.s1) + (a2.s2 + a2.s3));
  } else {
    float4 a0 = (float4)0.0f, a1 = (float4)0.0f, a2 = (float4)0.0f, a3 = (float4)0.0f;
    for (uint k = k_beg; k < k_end; k += 128u) {
      const ushort8 w8 = intel_sub_group_block_read_us8(row + k);
      const ushort8 x0 = intel_sub_group_block_read_us8(xr + k);
      const ushort8 x1 = intel_sub_group_block_read_us8(xr + K + k);
      const ushort8 x2 = intel_sub_group_block_read_us8(xr + 2u * K + k);
      const ushort8 x3 = intel_sub_group_block_read_us8(xr + 3u * K + k);
      const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
      const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
#define M5_BK_STEP(W, C, S)                                                                    \
      a0.C = fma((W), bf16f(x0.S), a0.C); a1.C = fma((W), bf16f(x1.S), a1.C);                  \
      a2.C = fma((W), bf16f(x2.S), a2.C); a3.C = fma((W), bf16f(x3.S), a3.C);
      M5_BK_STEP(w0, s0, s0) M5_BK_STEP(w1, s1, s1) M5_BK_STEP(w2, s2, s2) M5_BK_STEP(w3, s3, s3)
      M5_BK_STEP(w4, s0, s4) M5_BK_STEP(w5, s1, s5) M5_BK_STEP(w6, s2, s6) M5_BK_STEP(w7, s3, s7)
#undef M5_BK_STEP
    }
    y.s0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
    y.s1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
    y.s2 = sub_group_reduce_add((a2.s0 + a2.s1) + (a2.s2 + a2.s3));
    y.s3 = sub_group_reduce_add((a3.s0 + a3.s1) + (a3.s2 + a3.s3));
  }

  __local float4 sm[4];
  if (lane == 0u) sm[sgid] = y;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (get_local_id(0) == 0u) {
    const float4 tot = (sm[0] + sm[1]) + (sm[2] + sm[3]);
    for (uint r = 0u; r < rc; ++r) out[(size_t)(r0 + r) * N + n] = tot[r];
  }
}

// 2-stage deterministic argmax over V floats (ties to smaller index).
// Stage 1: Grid = (256, 1, 1), WG = (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_argmax_s1(__global const float* restrict logits,
                           __global uint* restrict part_ids,
                           __global float* restrict part_vals,
                           uint V) {
  logits += get_group_id(1) * V;
  part_ids += get_group_id(1) * 256;
  part_vals += get_group_id(1) * 256;
  const uint gid = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;

  float bv = -INFINITY;
  uint bi = V;
  for (uint i = gid * 256 + lid; i < V; i += 256 * 256) {
    const float v = logits[i];
    if (v > bv || (v == bv && i < bi)) {
      bv = v;
      bi = i;
    }
  }
  for (uint st = 8; st > 0; st >>= 1) {
    const float ov = intel_sub_group_shuffle_xor(bv, st);
    const uint oi = intel_sub_group_shuffle_xor(bi, st);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __local float sm_v[16];
  __local uint sm_i[16];
  if (lane == 0) { sm_v[sgid] = bv; sm_i[sgid] = bi; }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    bv = sm_v[lane];
    bi = sm_i[lane];
    for (uint st = 8; st > 0; st >>= 1) {
      const float ov = intel_sub_group_shuffle_xor(bv, st);
      const uint oi = intel_sub_group_shuffle_xor(bi, st);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) {
      part_ids[gid] = bi;
      part_vals[gid] = bv;
    }
  }
}

// Stage 2: Grid = (1, 1, 1), WG = (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_argmax_s2(__global const uint* restrict part_ids,
                           __global const float* restrict part_vals,
                           __global uint* restrict out_id) {
  part_ids += get_group_id(1) * 256;
  part_vals += get_group_id(1) * 256;
  out_id += get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;

  float bv = part_vals[lid];
  uint bi = part_ids[lid];
  for (uint st = 8; st > 0; st >>= 1) {
    const float ov = intel_sub_group_shuffle_xor(bv, st);
    const uint oi = intel_sub_group_shuffle_xor(bi, st);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __local float sm_v[16];
  __local uint sm_i[16];
  if (lane == 0) { sm_v[sgid] = bv; sm_i[sgid] = bi; }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    bv = sm_v[lane];
    bi = sm_i[lane];
    for (uint st = 8; st > 0; st >>= 1) {
      const float ov = intel_sub_group_shuffle_xor(bv, st);
      const uint oi = intel_sub_group_shuffle_xor(bi, st);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) out_id[0] = bi;
  }
}

// Stage-1b candidate extractor for the 2-bit funnel lm_head:
// Grid = (256, rows, 1), WG = (256, 1, 1). Each WG scans 16-wide coalesced slices interleaved
// across the entire vocabulary so frequent low-ID tokens spread evenly across all 256 buckets,
// then emits the top-4 (id, score) pairs per WG (1,024 candidates/row = 8 KB D2H).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_funnel_topk(__global const float* restrict logits,
                             __global uint* restrict out_ids,
                             __global float* restrict out_vals,
                             uint V) {
  const uint row = get_group_id(1);
  logits += (size_t)row * V;
  out_ids += (size_t)row * 1024;
  out_vals += (size_t)row * 1024;

  const uint gid = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;

  // For V <= 262144 each thread inspects at most 4 elements; cache them in registers.
  float rv[4];
  uint ri[4];
#pragma unroll
  for (uint s = 0; s < 4; ++s) {
    const uint idx = ((s * 16u + sgid) * 256u + gid) * 16u + lane;
    ri[s] = idx;
    rv[s] = idx < V ? logits[idx] : -INFINITY;
  }

  __local float sm_v[16];
  __local uint sm_i[16];
  __local uint win_id_sm;

  for (uint k = 0; k < 4; ++k) {
    float bv = -INFINITY;
    uint bi = V;
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      if (rv[s] > bv || (rv[s] == bv && ri[s] < bi)) {
        bv = rv[s];
        bi = ri[s];
      }
    }
    for (uint st = 8; st > 0; st >>= 1) {
      const float ov = intel_sub_group_shuffle_xor(bv, st);
      const uint oi = intel_sub_group_shuffle_xor(bi, st);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0) { sm_v[sgid] = bv; sm_i[sgid] = bi; }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (sgid == 0) {
      bv = sm_v[lane];
      bi = sm_i[lane];
      for (uint st = 8; st > 0; st >>= 1) {
        const float ov = intel_sub_group_shuffle_xor(bv, st);
        const uint oi = intel_sub_group_shuffle_xor(bi, st);
        if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
      }
      if (lane == 0) {
        out_ids[gid * 4 + k] = bi;
        out_vals[gid * 4 + k] = bv;
        win_id_sm = bi;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const uint win = win_id_sm;
#pragma unroll
    for (uint s = 0; s < 4; ++s) {
      if (ri[s] == win) { rv[s] = -INFINITY; ri[s] = V; }
    }
  }
}

// Stage-2 GPU INT8 rescore for draft lm_head candidates against the existing tiled INT8 lm_head in VRAM.
// Grid: (n_cand, 1, 1), WG: (64, 1, 1) — 4 subgroups split K into 4 quarters per candidate ID.
// Picks k_per_bucket candidates per 4-slot bucket emitted by m5_funnel_topk, writes exact INT8 logits
// into both `cand_vals[ci]` and `logits[id]` (so sampled draft passes also see exact top-K scores).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_lm_head_rescore_i8(__global const uchar* restrict w,
                                    __global const float* restrict scales,
                                    __global const ushort* restrict x,
                                    __global const uint* restrict cand_ids,
                                    __global float* restrict cand_vals,
                                    __global float* restrict logits,
                                    uint K,
                                    uint N,
                                    uint k_per_bucket) {
  const uint ci = get_group_id(0);
  const uint bucket = ci / k_per_bucket;
  const uint slot = ci - bucket * k_per_bucket;
  const uint id = cand_ids[bucket * 4u + slot];
  const uint lid = get_local_id(0);
  if (id >= N) {
    if (lid == 0u) cand_vals[ci] = -INFINITY;
    return;
  }

  const uint sg = lid >> 4;
  const uint lane = lid & 15u;
  const uint nt = id >> 4;
  const uint col = id & 15u;
  const uint groups = K >> 4;
  const uint qg = groups >> 2;
  const uint first = sg * qg;
  const uint end = (sg == 3u) ? groups : (first + qg);

  float acc = 0.0f;
  if (N >= 4096u && (K & 255u) == 0u) {
    for (uint g = first; g < end; g += 4u) {
      __global const uchar* base = w + (size_t)i8_tile(nt, g, K, N) * 256u + lane * 16u + col;
#pragma unroll
      for (uint t = 0; t < 4u; ++t) {
        const float wf = (float)((char)base[t * 256u]);
        acc = fma(wf, bf16f(x[(g + t) * 16u + lane]), acc);
      }
    }
  } else {
    for (uint g = first; g < end; ++g) {
      const float wf = (float)((char)w[(size_t)i8_tile(nt, g, K, N) * 256u + lane * 16u + col]);
      acc = fma(wf, bf16f(x[g * 16u + lane]), acc);
    }
  }

  acc = sub_group_reduce_add(acc);
  __local float sm[4];
  if (lane == 0u) sm[sg] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0u) {
    const float score = ((sm[0] + sm[1]) + (sm[2] + sm[3])) * scales[id];
    cand_vals[ci] = score;
    logits[id] = score;
  }
}

// Single-WG argmax + softmax confidence share over `n_cand` rescored draft candidates.
// Grid: (1, 1, 1), WG: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_draft_select(__global const uint* restrict cand_ids,
                              __global const float* restrict cand_vals,
                              __global uint* restrict out_id,
                              __global float* restrict out_share,
                              uint n_cand,
                              uint k_per_bucket,
                              uint V) {
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15u;

  float bv = -INFINITY;
  uint bi = V;
  for (uint ci = lid; ci < n_cand; ci += 256u) {
    const uint bucket = ci / k_per_bucket;
    const uint slot = ci - bucket * k_per_bucket;
    const uint id = cand_ids[bucket * 4u + slot];
    const float v = cand_vals[ci];
    if (id < V && (v > bv || (v == bv && id < bi))) {
      bv = v;
      bi = id;
    }
  }
  for (uint st = 8u; st > 0u; st >>= 1) {
    const float ov = intel_sub_group_shuffle_xor(bv, st);
    const uint oi = intel_sub_group_shuffle_xor(bi, st);
    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
  }
  __local float sm_v[16];
  __local uint sm_i[16];
  if (lane == 0u) { sm_v[sgid] = bv; sm_i[sgid] = bi; }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    bv = sm_v[lane];
    bi = sm_i[lane];
    for (uint st = 8u; st > 0u; st >>= 1) {
      const float ov = intel_sub_group_shuffle_xor(bv, st);
      const uint oi = intel_sub_group_shuffle_xor(bi, st);
      if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
    }
    if (lane == 0u) {
      sm_v[0] = bv;
      out_id[0] = bi < V ? bi : 0u;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const float best = sm_v[0];
  float mass = 0.0f;
  for (uint ci = lid; ci < n_cand; ci += 256u) {
    const float v = cand_vals[ci];
    if (v > -INFINITY) mass += exp(v - best);
  }
  mass = sub_group_reduce_add(mass);
  if (lane == 0u) sm_v[sgid] = mass;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float tot = sub_group_reduce_add(sm_v[lane]);
    if (lane == 0u) out_share[0] = tot > 0.0f ? (1.0f / tot) : 0.0f;
  }
}

// Fast GPU softmax denominator reduction over full vocabulary V (e.g. 262,144) for top_k == 0
// sampling: computes exact sum_{i < V} exp((logits[r, i] - cand_vals[r, 0]) / T) across 64 chunks
// (~8 us out of L2 cache, 256 B D2H/row), eliminating 1.05 MB D2H read_logits() fallbacks in
// server::filter_top_p when top_p's cut falls inside the top-64 candidates.
// Grid: (64, rows, 1), WG: (256, 1, 1), SG: 32.
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_softmax_sum(__global const float* restrict logits,
                             __global const float* restrict cand_vals,
                             __global float* restrict part_sum,
                             uint V,
                             uint stride,
                             uint cand_stride,
                             float inv_temp) {
  const uint chunk = get_group_id(0);
  const uint r = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 5;
  const uint lane = lid & 31u;

  const float top = cand_vals[(size_t)r * cand_stride];
  float acc = 0.0f;
  if (isfinite(top)) {
    const uint base = chunk * 4096u;
    const uint end = min(V, base + 4096u);
    __global const float* row = logits + (size_t)r * stride;
    for (uint i = base + lid; i < end; i += 256u) {
      const float v = row[i];
      if (v != v) { acc = NAN; break; }
      const float d = (v - top) * inv_temp;
      if (d > -52.0f) acc += exp(d);
    }
  }
  acc = sub_group_reduce_add(acc);
  __local float sm[8];
  if (lane == 0u) sm[sgid] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sgid == 0u) {
    const float v = (lane < 8u) ? sm[lane] : 0.0f;
    const float tot = sub_group_reduce_add(v);
    if (lane == 0u) part_sum[(size_t)r * 64u + chunk] = tot;
  }
}
