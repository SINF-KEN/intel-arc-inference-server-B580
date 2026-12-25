// gemv_q2_funnel.cl - 2-bit Lloyd-Max weights x bf16 activations, M in [1, 8]: Stage-1 scout
// for a two-stage lm_head (128.1 MB VRAM at 248320 x 2048 vs 509.6 MB for int8).
//
// Each 2-bit code c in {0, 1, 2, 3} represents (c - 1.5) * scale[n]. Embedding c in fp32
// exponent 2^1 via `as_float(0x40000000u | (c << 21))` produces exact {2.0, 2.5, 3.0, 3.5}
// = 0.5 * (c - 1.5) + 2.75 with zero integer-to-float conversion:
//   sum_k (c_k - 1.5) * x_k = 2.0 * (sum_k m_k * x_k - 2.75 * sum_k x_k).
//
// Zero SLM and zero barriers: each lane loads one bf16 activation per 16-k chunk, broadcasts
// across the SIMD16 sub-group via sub_group_broadcast, accumulates xsum with sub_group_reduce_add,
// and unpacks each 2-bit weight once across all M rows.
//
// Tile layout: 256-byte [4 uint][16 n] tiles covering 64 k x 16 n, ordered k-major in blocks of
// GEMV_KMAJOR_B consecutive k64 steps ([K/64/B][N/16][B]) when GEMV_KMAJOR is 1, else n-major
// ([N/16][K/64]). One intel_sub_group_block_read4 hands lane (n % 16) its 64 packed 2-bit codes.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef M
#define M 1
#endif
#ifndef COLS_PER_WG
#define COLS_PER_WG 64
#endif
#define SG 16
#define TILES_PER_WG (COLS_PER_WG / SG)
#define WG_N (SG * TILES_PER_WG)
#define K64 (K / 64)

#ifndef GEMV_KMAJOR
#define GEMV_KMAJOR 1
#endif
#ifndef GEMV_KMAJOR_B
#define GEMV_KMAJOR_B 4
#endif
#ifndef GEMV_AHEAD
#define GEMV_AHEAD 2
#endif

#if (COLS_PER_WG % SG) != 0 || COLS_PER_WG < SG
#error "COLS_PER_WG must be a positive multiple of 16"
#endif
#if (N % COLS_PER_WG) != 0
#error "N must be a multiple of COLS_PER_WG"
#endif
#if (K % 64) != 0
#error "K must be a multiple of 64"
#endif
#if (K64 % GEMV_AHEAD) != 0
#error "GEMV_AHEAD must divide K / 64"
#endif
#if GEMV_KMAJOR && (K64 % GEMV_KMAJOR_B) != 0
#error "GEMV_KMAJOR_B must divide K / 64"
#endif

#define Q2_AT(k64, nt) \
  ((((size_t)(k64) / GEMV_KMAJOR_B) * (N / 16) + (nt)) * GEMV_KMAJOR_B + (k64) % GEMV_KMAJOR_B)

inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

// One 16-k step: each lane loads x[m][koff + lane] once (16x fewer L1 loads & bf16 conversions),
// accumulates its lane partial of xsum locally, then unpacks each 2-bit code once across all M rows.
#define Q2_STEP16(WORD, KOFF)                                                               \
  do {                                                                                      \
    float xm[M];                                                                            \
    __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; ++m) {                       \
      xm[m] = bf16f(x[(size_t)m * K + (KOFF) + lane]);                                      \
      xsum[m] += xm[m];                                                                     \
    }                                                                                       \
    uint _q = (WORD);                                                                       \
    __attribute__((opencl_unroll_hint)) for (uint i = 0; i < 16; ++i) {                     \
      const float wf = as_float(0x40000000u | ((_q << 21) & 0x00600000u));                  \
      _q >>= 2;                                                                             \
      __attribute__((opencl_unroll_hint)) for (int m = 0; m < M; ++m)                       \
        acc[m] = fma(wf, sub_group_broadcast(xm[m], i), acc[m]);                            \
    }                                                                                       \
  } while (0)

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG_N, 1, 1)))
__kernel void gemv_q2_funnel(__global const uint* restrict w,
                             __global const float* restrict scales,
                             __global const ushort* restrict x,
                             __global float* restrict out) {
  const uint lane = get_sub_group_local_id();
  const uint n_tile = get_group_id(0) * TILES_PER_WG + get_sub_group_id();
  const uint n = n_tile * SG + lane;

  float acc[M];
  float xsum[M];
  for (int m = 0; m < M; ++m) {
    acc[m] = 0.0f;
    xsum[m] = 0.0f;
  }

  for (uint k0 = 0; k0 < K64; k0 += GEMV_AHEAD) {
    uint4 wq[GEMV_AHEAD];
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < GEMV_AHEAD; ++j) {
#if GEMV_KMAJOR
      const __global uint* tile = w + Q2_AT(k0 + j, n_tile) * 64;
#else
      const __global uint* tile = w + ((size_t)n_tile * K64 + (k0 + j)) * 64;
#endif
      wq[j] = intel_sub_group_block_read4(tile);
    }
    __attribute__((opencl_unroll_hint)) for (uint j = 0; j < GEMV_AHEAD; ++j) {
      const uint kb = (k0 + j) * 64;
      Q2_STEP16(wq[j].s0, kb +  0);
      Q2_STEP16(wq[j].s1, kb + 16);
      Q2_STEP16(wq[j].s2, kb + 32);
      Q2_STEP16(wq[j].s3, kb + 48);
    }
  }

  const float s2 = 2.0f * scales[n];
  for (int m = 0; m < M; ++m)
    out[(size_t)m * N + n] = (acc[m] - 2.75f * sub_group_reduce_add(xsum[m])) * s2;
}
