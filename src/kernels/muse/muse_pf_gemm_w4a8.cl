// muse_pf_gemm_w4a8.cl - Muse Glimmer 1.5's native group-256 W4A8 prefill GEMM using Battlemage's 366.90 TIOP/s
// mixed int8 x s4 k32 DPAS directly on pre-flipped signed layout-0 FQ4 weights (zero inner-loop xors, zero
// muse_dequant, zero bf16 weight buffer):
//
//   C[m][n] bf16 = rne(xs[m] * sum_{g=0}^{K/256-1} ( (sum_{k in g} xq[m][k] * s4[k][n]
//                                                     + xsum[g][m] * (o[g][n] + 8)) * s[g][n] ))
//
// Inputs produced directly by muse_prep.cl (OUT_I8=1):
//   xq16   int8 [M][K] viewed as ushort [M][K/2]
//   xs     fp32 [M]
//   xsum   fp32 [K/256][M] (transposed so each sub-group's 32 rows load in one intel_sub_group_block_read2)
//   qw     u32 [K/8][N] holding two's-complement signed 4-bit nibbles (q ^ 8, pre-flipped at repack time)
//
// WG 128 x 256 (32 SGs: 4m x 8n, SG 32m x 32n, NA=4, NB=2): balanced 8 KB A + 8 KB B per 64-k sub-tile
// (8x L1 reuse on A), RASTER_G=8 square 1024 x 1024 wave in L2, 256 GRF, zero SLM, zero WG barriers, 64 DPAS
// (8 per accumulator) per 256-k group rescale with offset/scale folds interleaved behind XMX DPAS.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef RASTER_G
#define RASTER_G 8
#endif
#ifndef PFD
#define PFD 3
#endif

#define SG 16
#define WG_M 128
#define WG_N 256
#define SG_M 32
#define SG_N 32
#define NA 4
#define NB 2
#define GROUP 256
#define SUB 64

#include "bf16.h"
#include "i8_i4.h"
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

__attribute__((reqd_work_group_size(512, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_pf_gemm_w4a8(__global const ushort* restrict xq16, __global const float* restrict xs,
                                __global const float* restrict xsum, __global const uint* restrict qw,
                                __global const half* restrict wscale, __global const half* restrict woffset,
                                __global ushort* restrict C, uint M, uint K, uint N, uint ldc) {
  // Grouped 2D raster (RASTER_G=8): a 32-WG wave holds 8 M-tiles (1024 rows) x 4 N-tiles (1024 cols) inside L2.
  const uint wid = (uint)get_group_id(0) + (uint)get_num_groups(0) * (uint)get_group_id(1);
  const uint nn = (uint)get_num_groups(1), nm = (uint)get_num_groups(0);
  const uint g0 = wid / ((uint)RASTER_G * nn) * (uint)RASTER_G;
  const uint gm = min((uint)RASTER_G, nm - g0);
  const uint t = wid - g0 * nn;
  const uint m0 = (g0 + t % gm) * WG_M;
  const uint n0 = (t / gm) * WG_N;

  const uint s = get_sub_group_id();      // 0..31
  const uint sm = s >> 3;                 // 0..3
  const uint sn = s & 7u;                 // 0..7
  const uint mb = m0 + SG_M * sm;
  const uint nb = n0 + SG_N * sn;

  const int x_w = (int)K, x_h = (int)M, x_p = (int)K;                   // int8 [M][K] viewed as ushort [M][K/2]
  const int q_w = (int)(N * 4u), q_h = (int)(K / 8u), q_p = (int)(N * 4u);
  const int c_w = (int)(N * 2u), c_h = (int)M, c_p = (int)(ldc * 2u);
  const uint G = K / GROUP;
  const uint NSUB = K / SUB;

  float8 accf[NA][NB];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) accf[a][b] = (float8)(0.0f);

#define W4A8_PREFETCH(kpf_val)                                                                          \
  do {                                                                                                  \
    const int kpf = (int)(kpf_val);                                                                     \
    if (s < 16u)                                                                                        \
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)xq16, x_w, x_h, x_p,                \
                                                    (int2)(kpf / 2, (int)(m0 + 8u * s)));               \
    intel_sub_group_2d_block_prefetch_32b_4r16x1c(                                                      \
        (__global void*)qw, q_w, q_h, q_p,                                                              \
        (int2)((int)(n0 + 16u * (s >> 1)), kpf / 8 + 4 * (int)(s & 1u)));                               \
  } while (0)

#define W4A8_SHUF8(src, base)                                                                         \
  (float8)(intel_sub_group_shuffle((src), (base) + 0), intel_sub_group_shuffle((src), (base) + 1),    \
           intel_sub_group_shuffle((src), (base) + 2), intel_sub_group_shuffle((src), (base) + 3),    \
           intel_sub_group_shuffle((src), (base) + 4), intel_sub_group_shuffle((src), (base) + 5),    \
           intel_sub_group_shuffle((src), (base) + 6), intel_sub_group_shuffle((src), (base) + 7))

#pragma unroll
  for (uint pf = 0; pf < (uint)PFD; ++pf) W4A8_PREFETCH(pf * SUB);

  for (uint g = 0; g < G; ++g) {
    int8 acci[NA][NB];
#pragma unroll
    for (int a = 0; a < NA; ++a)
#pragma unroll
      for (int b = 0; b < NB; ++b) acci[a][b] = (int8)(0);

    float wsc[NB], wob[NB];
    float xs0 = 0.0f, xs1 = 0.0f;

    // 4 sub-tiles of 64 k (= 8 k32 DPAS per accumulator) accumulated in int32 before one fp32 group rescale.
#pragma unroll
    for (uint sub = 0; sub < 4u; ++sub) {
      const uint st = g * 4u + sub;
      const uint k0 = st * SUB;

      ushort afrag[64];
      intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)xq16, x_w, x_h, x_p,
                                                 (int2)((int)(k0 / 2u), (int)mb), afrag);
      uint wv[NB][8];
#pragma unroll
      for (int b = 0; b < NB; ++b)
        intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)qw, q_w, q_h, q_p,
                                                  (int2)((int)(nb + 16u * (uint)b), (int)(k0 / 8u)), wv[b]);

      if (st + (uint)PFD < NSUB) W4A8_PREFETCH((st + (uint)PFD) * SUB);

      // Issue group metadata loads before sub=3's 16 DPAS so memory latency hides behind XMX execution.
      if (sub == 3u) {
        const uint2 xsu = intel_sub_group_block_read2((__global const uint*)(xsum + (size_t)g * M + mb));
        xs0 = as_float(xsu.x);
        xs1 = as_float(xsu.y);
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const size_t goff = (size_t)g * N + nb + 16u * (uint)b;
          wsc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(wscale + goff)));
          wob[b] = ((float)as_half(intel_sub_group_block_read_us((__global const ushort*)(woffset + goff))) + 8.0f) *
                   wsc[b];
        }
      }

#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        short8 af[NA];
#pragma unroll
        for (int a = 0; a < NA; ++a) af[a] = as_short8(vload8(0, afrag + (uint)(ks * 32 + 8 * a)));
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const W4K32 bv = w4k32(as_int4(vload4(0, wv[b] + (uint)(4 * ks))));
#pragma unroll
          for (int a = 0; a < NA; ++a) acci[a][b] = i8_i4_mad(af[a], bv, acci[a][b]);
        }
      }
    }

    // Group-256 boundary rescale with fractional offset: accf += xsum[g][m] * ((o + 8) * s) + acci * s.
    const float8 smg[NA] = {W4A8_SHUF8(xs0, 0), W4A8_SHUF8(xs0, 8), W4A8_SHUF8(xs1, 0), W4A8_SHUF8(xs1, 8)};
#pragma unroll
    for (int a = 0; a < NA; ++a) {
#pragma unroll
      for (int b = 0; b < NB; ++b) {
        accf[a][b] = fma(smg[a], (float8)(wob[b]), accf[a][b]);
        accf[a][b] = fma(convert_float8(acci[a][b]), (float8)(wsc[b]), accf[a][b]);
      }
    }
  }

  // Epilogue: apply per-token activation scale xs[m] once (1 block read for all 32 rows) and store C_BF16.
  const uint2 rsu = intel_sub_group_block_read2((__global const uint*)(xs + mb));
  const float r0 = as_float(rsu.x), r1 = as_float(rsu.y);
  const float8 rsv[NA] = {W4A8_SHUF8(r0, 0), W4A8_SHUF8(r0, 8), W4A8_SHUF8(r1, 0), W4A8_SHUF8(r1, 8)};
  const uint lane = get_sub_group_local_id();
#define W4A8_B16_ROW(r)                                                                                \
  do {                                                                                                 \
    const uint v = (uint)rne_bf16(lo.s##r) | ((uint)rne_bf16(hi.s##r) << 16);                          \
    const uint y0 = intel_sub_group_shuffle(v, (2u * lane) & 15u);                                     \
    const uint y1 = intel_sub_group_shuffle(v, (2u * lane + 1u) & 15u);                                \
    cv[r] = lane < 8u ? (y0 & 0xFFFFu) | (y1 << 16) : (y0 >> 16) | (y1 & 0xFFFF0000u);                 \
  } while (0)
#pragma unroll
  for (int a = 0; a < NA; ++a) {
    const float8 lo = accf[a][0] * rsv[a];
    const float8 hi = accf[a][1] * rsv[a];
    uint cv[8];
    W4A8_B16_ROW(0); W4A8_B16_ROW(1); W4A8_B16_ROW(2); W4A8_B16_ROW(3);
    W4A8_B16_ROW(4); W4A8_B16_ROW(5); W4A8_B16_ROW(6); W4A8_B16_ROW(7);
    intel_sub_group_2d_block_write_32b_8r16x1c(
        (__global void*)C, c_w, c_h, c_p, (int2)((int)(nb >> 1), (int)(mb + 8u * (uint)a)), cv);
  }
#undef W4A8_B16_ROW
#undef W4A8_SHUF8
#undef W4A8_PREFETCH
}
