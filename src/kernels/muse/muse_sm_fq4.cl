// muse_sm_fq4.cl - Small-M (M <= 16) XMX DPAS linear kernels for Muse Glimmer 1.5 decode/verify and DFlash 2:
//   muse_sm_fq4(A, QW, SC, OF, C, M, K, N, n_off, ld_n)
//     A    bf16 [M][K] row-major (M in 1..MAX_M)
//     QW   u32  [K/8][ld_n] layout-0 fractional_q4 packed (signed-flipped ^= 0x88888888u at upload)
//     SC   f16  [K/256][ld_n]
//     OF   f16  [K/256][ld_n]
//     C    f32  [M][N] row-major (columns [n_off, n_off + N) of the weight matrix)
//   muse_sm_bf16(A, B, C, M, K, N)
//     A    bf16 [M][K] row-major (M in 1..16)
//     B    bf16 [K][N] row-major (transposed once at load)
//     C    f32  [M][N] row-major
//
// Builds:
//   FQ_KS=3/4: in-WG K-split across 128-element pairs (2 groups of 64 sharing one 256-elem quant group scale/offset).
//   MAX_M=8 (USE_16R=0, PACK_U16=0: two 8r16x1c reads + ushort2 pack) and MAX_M=16 (USE_16R=1, PACK_U16=1: single
//   16r16x1c read + ushort16 pack) sum the exact same groups in the exact same order, keeping M=1..16 bitwise
//   row-independent (Property R).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef FQ_KS
#define FQ_KS 4
#endif
#ifndef MAX_M
#define MAX_M 16
#endif
#ifndef USE_16R
#define USE_16R 1
#endif
#ifndef PACK_U16
#define PACK_U16 0
#endif

#define SG 16
#define WG_K 32
#define GROUP 64
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline ushort fq4_one(uint w, int shift, float o, float s) {
  return rne_bf16(((float)((w >> shift) & 0xFu) + o) * s);
}

inline int8 fq4_half(uint w0, uint w1, float o, float s) {
  w0 ^= 0x88888888u;
  w1 ^= 0x88888888u;
#if PACK_U16
  ushort16 v;
  v.s0 = fq4_one(w0, 0, o, s);  v.s1 = fq4_one(w0, 4, o, s);
  v.s2 = fq4_one(w0, 8, o, s);  v.s3 = fq4_one(w0, 12, o, s);
  v.s4 = fq4_one(w0, 16, o, s); v.s5 = fq4_one(w0, 20, o, s);
  v.s6 = fq4_one(w0, 24, o, s); v.s7 = fq4_one(w0, 28, o, s);
  v.s8 = fq4_one(w1, 0, o, s);  v.s9 = fq4_one(w1, 4, o, s);
  v.sa = fq4_one(w1, 8, o, s);  v.sb = fq4_one(w1, 12, o, s);
  v.sc = fq4_one(w1, 16, o, s); v.sd = fq4_one(w1, 20, o, s);
  v.se = fq4_one(w1, 24, o, s); v.sf = fq4_one(w1, 28, o, s);
  return as_int8(v);
#else
  uint8 v;
  v.s0 = as_uint((ushort2)(fq4_one(w0, 0, o, s), fq4_one(w0, 4, o, s)));
  v.s1 = as_uint((ushort2)(fq4_one(w0, 8, o, s), fq4_one(w0, 12, o, s)));
  v.s2 = as_uint((ushort2)(fq4_one(w0, 16, o, s), fq4_one(w0, 20, o, s)));
  v.s3 = as_uint((ushort2)(fq4_one(w0, 24, o, s), fq4_one(w0, 28, o, s)));
  v.s4 = as_uint((ushort2)(fq4_one(w1, 0, o, s), fq4_one(w1, 4, o, s)));
  v.s5 = as_uint((ushort2)(fq4_one(w1, 8, o, s), fq4_one(w1, 12, o, s)));
  v.s6 = as_uint((ushort2)(fq4_one(w1, 16, o, s), fq4_one(w1, 20, o, s)));
  v.s7 = as_uint((ushort2)(fq4_one(w1, 24, o, s), fq4_one(w1, 28, o, s)));
  return as_int8(v);
#endif
}

inline void run_group(__global const ushort* restrict A, int a_w, int a_h, int a_p, uint M, uint g,
                      const __private uint* w, float of, float sc, __private float8* acc0
#if MAX_M > 8
                      ,
                      __private float8* acc1
#endif
) {
#pragma unroll
  for (int h = 0; h < 2; ++h) {
    const uint k0 = g * GROUP + (uint)h * WG_K;
    ushort a0[16];
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                              (int2)(0, 0), a0);
#if MAX_M > 8
    ushort a1[16];
    if (M > 8u) {
      intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                                (int2)(0, 8), a1);
    }
#endif
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const short8 af0 = as_short8(vload8(0, a0 + s * 8));
      const int8 bv = fq4_half(w[4 * h + 2 * s], w[4 * h + 2 * s + 1], of, sc);
      *acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(af0, bv, *acc0);
#if MAX_M > 8
      if (M > 8u) {
        const short8 af1 = as_short8(vload8(0, a1 + s * 8));
        *acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(af1, bv, *acc1);
      }
#endif
    }
  }
}

// Grid: (N / 16, 1, 1), WG: 16 * FQ_KS. Sub-groups split K in 128-element pairs and reduce in SLM.
__attribute__((reqd_work_group_size(SG * FQ_KS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_sm_fq4(__global const ushort* restrict A, __global const uint* restrict QW,
                          __global const half* restrict SC, __global const half* restrict OF,
                          __global float* restrict C, uint M, uint K, uint N, uint n_off, uint ld_n) {
  __local float red[FQ_KS][MAX_M][SG];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint n_local = get_group_id(0) * 16u;
  const uint col = n_off + n_local;
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(K * 2u);
  const uint num_pairs = K / 128u;
  const uint p_beg = (num_pairs * ks) / FQ_KS;
  const uint p_end = (num_pairs * (ks + 1u)) / FQ_KS;

  float8 acc0 = (float8)(0.0f);
#if MAX_M > 8
  float8 acc1 = (float8)(0.0f);
#endif

  for (uint pr = p_beg; pr < p_end; ++pr) {
    const uint g0 = pr * 2u;
    const uint g1 = g0 + 1u;
    const size_t qg = (size_t)(pr >> 1) * ld_n + col;
#if USE_16R
    uint w16[16];
    intel_sub_group_2d_block_read_32b_16r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u), (int)(ld_n * 4u),
                                               (int2)((int)col, (int)(g0 * 8u)), w16);
    const float sc = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)SC + qg));
    const float of = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)OF + qg));
#if MAX_M > 8
    run_group(A, a_w, a_h, a_p, M, g0, w16, of, sc, &acc0, &acc1);
    run_group(A, a_w, a_h, a_p, M, g1, w16 + 8, of, sc, &acc0, &acc1);
#else
    run_group(A, a_w, a_h, a_p, M, g0, w16, of, sc, &acc0);
    run_group(A, a_w, a_h, a_p, M, g1, w16 + 8, of, sc, &acc0);
#endif
#else
    uint w0[8], w1[8];
    intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u), (int)(ld_n * 4u),
                                              (int2)((int)col, (int)(g0 * 8u)), w0);
    intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)QW, (int)(ld_n * 4u), (int)(K / 8u), (int)(ld_n * 4u),
                                              (int2)((int)col, (int)(g1 * 8u)), w1);
    const float sc = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)SC + qg));
    const float of = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)OF + qg));
#if MAX_M > 8
    run_group(A, a_w, a_h, a_p, M, g0, w0, of, sc, &acc0, &acc1);
    run_group(A, a_w, a_h, a_p, M, g1, w1, of, sc, &acc0, &acc1);
#else
    run_group(A, a_w, a_h, a_p, M, g0, w0, of, sc, &acc0);
    run_group(A, a_w, a_h, a_p, M, g1, w1, of, sc, &acc0);
#endif
#endif
  }

  const float o0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
  for (uint r = 0; r < 8u && r < M; ++r) red[ks][r][lane] = o0[r];
#if MAX_M > 8
  if (M > 8u) {
    const float o1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
    for (uint r = 8u; r < M; ++r) red[ks][r][lane] = o1[r - 8u];
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ks == 0u) {
    for (uint r = 0; r < M; ++r) {
      float sum = red[0][r][lane];
#pragma unroll
      for (uint k = 1; k < FQ_KS; ++k) sum = sum + red[k][r][lane];
      C[(size_t)r * N + n_local + lane] = sum;
    }
  }
}

#ifndef SKIP_BF16
// Small-M bf16 DPAS GEMM with in-WG K-split (KS = 4) for narrow N (conv kernel_projection N=1664, selector N=256).
// Grid: (N / 16, 1, 1), WG: 16 * 4 (64 threads). B is bf16 [K][N] row-major; K a multiple of 32.
#define BF_KS 4
__attribute__((reqd_work_group_size(SG * BF_KS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_sm_bf16(__global const ushort* restrict A, __global const ushort* restrict B,
                           __global float* restrict C, uint M, uint K, uint N) {
  __local float red[BF_KS][16][SG];
  const uint ks = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint nb = get_group_id(0) * 16u;
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(K * 2u);
  const int b_w = (int)(N * 2u), b_h = (int)K, b_p = (int)(N * 2u);
  const uint nkt = K / WG_K;
  const uint t_beg = (nkt * ks) / BF_KS;
  const uint t_end = (nkt * (ks + 1u)) / BF_KS;

  float8 acc0 = (float8)(0.0f);
  float8 acc1 = (float8)(0.0f);

  for (uint t = t_beg; t < t_end; ++t) {
    const uint k0 = t * WG_K;
    ushort a0[16], a1[16];
    uint bt[16];
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                              (int2)(0, 0), a0);
    if (M > 8u) {
      intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                                (int2)(0, 8), a1);
    }
    intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void*)B, b_w, b_h, b_p,
                                                         (int2)((int)nb, (int)k0), bt);
#pragma unroll
    for (int s = 0; s < 2; ++s) {
      const short8 af0 = as_short8(vload8(0, a0 + s * 8));
      const int8 bv = as_int8(vload8(0, bt + s * 8));
      acc0 = intel_sub_group_bf16_bf16_matrix_mad_k16(af0, bv, acc0);
      if (M > 8u) {
        const short8 af1 = as_short8(vload8(0, a1 + s * 8));
        acc1 = intel_sub_group_bf16_bf16_matrix_mad_k16(af1, bv, acc1);
      }
    }
  }

  const float o0[8] = {acc0.s0, acc0.s1, acc0.s2, acc0.s3, acc0.s4, acc0.s5, acc0.s6, acc0.s7};
  for (uint r = 0; r < 8u && r < M; ++r) red[ks][r][lane] = o0[r];
  if (M > 8u) {
    const float o1[8] = {acc1.s0, acc1.s1, acc1.s2, acc1.s3, acc1.s4, acc1.s5, acc1.s6, acc1.s7};
    for (uint r = 8u; r < M; ++r) red[ks][r][lane] = o1[r - 8u];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ks == 0u) {
    for (uint r = 0; r < M; ++r) {
      float sum = red[0][r][lane];
#pragma unroll
      for (uint k = 1; k < BF_KS; ++k) sum = sum + red[k][r][lane];
      C[(size_t)r * N + nb + lane] = sum;
    }
  }
}
#endif
