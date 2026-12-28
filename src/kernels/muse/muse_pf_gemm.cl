// muse_pf_gemm.cl - Muse Glimmer 1.5's direct on-the-fly FQ4 prefill GEMM (no bf16 weight slab, no muse_dequant):
//   C[M][N] bf16 = rne(A[M][K] bf16 x bf16((codes + offset) * scale))
//
// Bit-identical to muse_dequant + pf_gemm_T0_B16: each weight is intel_convert_bfloat16_as_ushort(((float)q + o) * s)
// packed into DPAS VNNI pairs (even k low, odd k high), multiplied through the exact same k16 DPAS chain in k order,
// and rounded to bf16 via 2D block store.
//
// Grid: (M / (8 * NA), N / (16 * NB * SN)) -- M axis fastest so consecutive work-groups share the same packed FQ4
// weight columns in L2 cache. WG: 16 * SN, 256 GRF.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef NA
#define NA 8
#endif
#ifndef NB
#define NB 1
#endif
#ifndef SN
#define SN 4
#endif
#ifndef PFD
#define PFD 2
#endif
#if NA != 4 && NA != 8
#error "muse_pf_gemm: NA must be 4 or 8"
#endif
#if NB != 1 && NB != 2
#error "muse_pf_gemm: NB must be 1 or 2"
#endif

#define SG 16
#define WG_K 32
#define GROUP 64
#define R (8 * NA)
#define RA 32
#define NR (R / RA)
#define CN (16 * NB)

#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

inline uint fq4_pair(uint w, int p, float o, float s) {
  const float lo = (float)((w >> (8 * p)) & 0xFu);
  const float hi = (float)((w >> (8 * p + 4)) & 0xFu);
  return ((uint)rne_bf16((hi + o) * s) << 16) | (uint)rne_bf16((lo + o) * s);
}

inline int8 fq4_half(uint w0, uint w1, float o, float s) {
  uint8 v;
  v.s0 = fq4_pair(w0, 0, o, s);
  v.s1 = fq4_pair(w0, 1, o, s);
  v.s2 = fq4_pair(w0, 2, o, s);
  v.s3 = fq4_pair(w0, 3, o, s);
  v.s4 = fq4_pair(w1, 0, o, s);
  v.s5 = fq4_pair(w1, 1, o, s);
  v.s6 = fq4_pair(w1, 2, o, s);
  v.s7 = fq4_pair(w1, 3, o, s);
  return as_int8(v);
}

inline void load_group(__global const uint* QW, __global const half* SC, __global const half* OF, uint K, uint N,
                       uint g, uint n, __private uint* w, __private float* scale, __private float* off) {
  intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)QW, (int)(N * 4u), (int)(K / 8u), (int)(N * 4u),
                                            (int2)((int)n, (int)(g * 8u)), w);
#pragma unroll
  for (int i = 0; i < 8; ++i) w[i] ^= 0x88888888u;
  const size_t qg = (size_t)(g >> 2) * N + n;
  *scale = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)SC + qg));
  *off = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)OF + qg));
}

inline void prefetch_a(__global const ushort* A, int a_w, int a_h, int a_p, int k, int mb) {
  intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void*)A, a_w, a_h, a_p, (int2)(k, mb));
#if NA == 8
  intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void*)A, a_w, a_h, a_p, (int2)(k, mb + 32));
#endif
}

__attribute__((reqd_work_group_size(SG * SN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void muse_pf_gemm_fq4(__global const ushort* restrict A, __global const uint* restrict QW,
                               __global const half* restrict SC, __global const half* restrict OF,
                               __global ushort* restrict C, uint M, uint K, uint N, uint lda, uint ldc) {
  const uint s = get_sub_group_id();
  const uint mb = get_group_id(0) * R;
  const uint nb = get_group_id(1) * (CN * SN) + CN * s;
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(lda * 2u);
  const uint num_groups = K / GROUP;

  float8 acc[NA][NB];
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);

  prefetch_a(A, a_w, a_h, a_p, 0, (int)mb);
  prefetch_a(A, a_w, a_h, a_p, WG_K, (int)mb);
#pragma unroll
  for (int d = 1; d <= PFD; ++d)
    if ((uint)d < num_groups)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void*)QW, (int)(N * 4u), (int)(K / 8u),
                                                      (int)(N * 4u), (int2)((int)(nb + 16u * b), 8 * d));

  uint wq[NB][8];
  float sc[NB], of[NB];
#pragma unroll
  for (int b = 0; b < NB; ++b) load_group(QW, SC, OF, K, N, 0u, nb + 16u * b, wq[b], &sc[b], &of[b]);

  for (uint g = 0; g < num_groups; ++g) {
#if SN > 1
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
#endif
    uint wn[NB][8];
    float sn_[NB], on_[NB];
    if (g + 1u < num_groups) {
#pragma unroll
      for (int b = 0; b < NB; ++b) load_group(QW, SC, OF, K, N, g + 1u, nb + 16u * b, wn[b], &sn_[b], &on_[b]);
    }
    if (g + 1u + (uint)PFD < num_groups) {
#pragma unroll
      for (int b = 0; b < NB; ++b)
        intel_sub_group_2d_block_prefetch_32b_8r16x1c((__global void*)QW, (int)(N * 4u), (int)(K / 8u),
                                                      (int)(N * 4u),
                                                      (int2)((int)(nb + 16u * b), (int)((g + 1u + (uint)PFD) * 8u)));
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
      const uint k0 = g * GROUP + (uint)h * WG_K;
      ushort afrag[NR][2 * RA];
#pragma unroll
      for (int r = 0; r < NR; ++r)
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)(A + k0), a_w - (int)(2u * k0), a_h, a_p,
                                                   (int2)(0, (int)mb + RA * r), afrag[r]);
      if (g + 1u < num_groups)
        prefetch_a(A + k0 + GROUP, a_w - (int)(2u * (k0 + GROUP)), a_h, a_p, 0, (int)mb);
#pragma unroll
      for (int ks = 0; ks < 2; ++ks) {
        short8 af[NA];
#pragma unroll
        for (int a = 0; a < NA; ++a)
          af[a] = as_short8(vload8(0, afrag[a / (RA / 8)] + (uint)(ks * RA + 8 * (a % (RA / 8)))));
#pragma unroll
        for (int b = 0; b < NB; ++b) {
          const int8 bv = fq4_half(wq[b][4 * h + 2 * ks], wq[b][4 * h + 2 * ks + 1], of[b], sc[b]);
#pragma unroll
          for (int a = 0; a < NA; ++a)
            acc[a][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(af[a], bv, acc[a][b]);
        }
      }
    }
#pragma unroll
    for (int b = 0; b < NB; ++b) {
#pragma unroll
      for (int j = 0; j < 8; ++j) wq[b][j] = wn[b][j];
      sc[b] = sn_[b];
      of[b] = on_[b];
    }
#if SN > 1
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
#endif
  }

  const int c_w = (int)(N * 2u), c_h = (int)M, c_p = (int)(ldc * 2u);
#pragma unroll
  for (int a = 0; a < NA; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      ushort cv[8];
      cv[0] = rne_bf16(acc[a][b].s0); cv[1] = rne_bf16(acc[a][b].s1);
      cv[2] = rne_bf16(acc[a][b].s2); cv[3] = rne_bf16(acc[a][b].s3);
      cv[4] = rne_bf16(acc[a][b].s4); cv[5] = rne_bf16(acc[a][b].s5);
      cv[6] = rne_bf16(acc[a][b].s6); cv[7] = rne_bf16(acc[a][b].s7);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)C, c_w, c_h, c_p,
                                                 (int2)((int)(nb + 16u * b), (int)(mb + 8u * a)), cv);
    }
}
