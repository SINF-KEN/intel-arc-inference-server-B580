// pf_gdn_wy.cl - `gdn_chunk` part B: the intra-chunk WY representation.
// `A`, the unit-lower-triangular solve `T = (I + A)^-1`, the `W`/`U` recompute,
// and `A2`. Four stages, one file - plus the `*_legacy` entries the
// bitwise tests pin, and `pf_gdn_solve_register`.
//
// **THE SIGN IS `(I + A)^-1`, not `(I - A)^-1`.** FLA stores `A` positive and
// negates its strictly lower half when staging the solve (`solve_tril.py:82`),
// so the object `pf_gdn_solve` produces inverts `I + A`. The long block above
// entry (3) derives it.
//
// The algorithm is transcribed once in `tests/prefill/gdn_chunk_ref.h` and
// **that file and this one must be edited together**. FLA's stages, for the
// record: `chunk_scaled_dot_kkt.py:82-112` (A), `solve_tril.py:64-100` (T),
// `wy_fast.py:69-115` (vb/kb, w/u), `chunk_o.py:90-125` (A2).
//
// Every kernel's grid is **(48 heads, ceil(C/64))**; `c_count` is the call's
// total position count, so the tail chunk's live length is
// `L = min(CT, c_count - chunk*CT)` and every loop is bounded by it. Entries of
// `A`, `T` and `A2` outside `[0,L) x [0,L)` are written **exactly 0.0f**,
// including `T`'s dead diagonal - the convention `gdn_wy_test` asserts.
//
// ---------------------------------------------------------------------------
// THE MASK PAIR - the one thing to check by reading the two kernels together
// ---------------------------------------------------------------------------
//   pf_gdn_A :  A[i][j] = beta[i] * (k_i . k_j) * exp(gc[i]-gc[j])   for  i > j
//   pf_gdn_A2: A2[i][j] =           (q_i . k_j) * exp(gc[i]-gc[j])   for  j <= i
//
// **A2's mask INCLUDES the diagonal (`<=`, chunk_o.py:123) and A's does NOT
// (`>`, chunk_scaled_dot_kkt.py:108).** Getting the pair backwards is an
// off-by-one in the recurrence that a 64-position test catches and a
// 1-position test does not. They differ in exactly three things - the left
// operand, the `beta[i]` factor, and that mask - and they are written adjacent
// below so a reader checks them against each other on one screen.
//
// ---------------------------------------------------------------------------
// Rounding and reduction discipline
// ---------------------------------------------------------------------------
//   * every 128-term dot uses gdn_step.cl:52-65's band tree: band `b`
//     accumulates 8 terms in ASCENDING kk with explicit `fma`, then the 16
//     band partials collapse with stride = 8, 4, 2, 1. The tree's ORDER is what
//     the host reference reproduces; that it runs inside one work-item here and
//     across 16 subgroups in `pf_gdn_scan` does not change the order.
//   * `q` is read as `f32(word) * Q_SCALE` - the scale is applied at READ, in
//     fp32, after the l2norm's bf16 round (P6). `k` is read unscaled (P7);
//     the `* 1.0f` in the shared dot is exact and is there so both callers use
//     one function.
//   * **Q1-Q4, the four bf16 roundings the chunked form ADDS** and for which
//     decode has no twin, all live in `pf_gdn_wu`:
//       Q1 vb[j][x] = rne(v[j][x] * beta[j])                  wy_fast.py:88
//       Q2 kb[j][k] = rne(k[j][k] * beta[j] * exp(gc[j]))     wy_fast.py:110
//       Q3 u[i][x]  = rne(SUM_{j<=i} T[i][j] * f32(vb[j][x])) wy_fast.py:89
//       Q4 w[i][k]  = rne(SUM_{j<=i} T[i][j] * f32(kb[j][k])) wy_fast.py:112
//     They are kept because they are the reference vLLM runs, and they are the
//     dominant term of the numerics band. Each expression is
//     rounded ONCE, at its end, as FLA's `.to(dtype)` does.
//   * `T` is **fp32**, deviating from FLA's `solve_tril(..., output_dtype =
//     k.dtype)` (chunk.py:47-49) - deliberate.

// Unset GDN_K_HEADS / GDN_V_HEADS these are
// Qwen3.8's; -DGDN_K_HEADS / -DGDN_V_HEADS give another
// model's (16 / 32: conv rows 8192, 2 v-heads per k-head), named `_GK<k>V<v>`.
#ifndef GDN_V_HEADS
#define HEADS 48
#define DIM 128
#define CONV_ROWS 10240
#define Q_OFF 0
#define K_OFF 2048
#define V_OFF 4096
#define V_PER_K 3         /* repeat_interleave(., 48 / 16): v-heads per k-head */
#else
#ifndef GDN_K_HEADS
#error "pf_gdn_wy: GDN_V_HEADS needs GDN_K_HEADS"
#endif
#define HEADS GDN_V_HEADS
#define DIM 128
#define CONV_ROWS ((2 * GDN_K_HEADS + GDN_V_HEADS) * DIM)
#define Q_OFF 0
#define K_OFF (GDN_K_HEADS * DIM)
#define V_OFF (2 * GDN_K_HEADS * DIM)
#define V_PER_K (GDN_V_HEADS / GDN_K_HEADS)
#if GDN_V_HEADS % GDN_K_HEADS != 0
#error "pf_gdn_wy: v-heads must be a multiple of k-heads"
#endif
#endif
#define CT 64             /* the FLA intra-chunk size (PrefillScratch::kGdnChunk) */
#define BANDS 16
#define BAND_K 8
#define Q_SCALE 0.08838834764831845f   /* 1/sqrt(128), applied to q in fp32 */

#define WG_TRI 256        /* pf_gdn_A / pf_gdn_A2 / pf_gdn_wu */
#define WG_SOLVE 64       /* one lane per column j */

/* pf_gdn_A2's / pf_gdn_A's quadrant tiling after the quadrant retiling - see (2) below. */
#define AQ 32             /* quadrant edge: CT / 2, so grid.z is 2 x 2 */
#define ASG 16            /* SIMD16 - the deliberate width, see (2) */
#define TI 2              /* output positions per work-item */
#define TJ 2              /* output columns per work-item */

/* pf_gdn_wu's tiling - see the header block above (4). */
#define SG 16             /* SIMD16: 16 subgroups of 16 lanes, see (4) */
#define WU_COLS 64        /* output columns per work-group: 128 / 2 (grid.z) */
#define TS_LD 68          /* TsT's row stride: 64 padded to a multiple of 4 */
#define PB 4              /* positions per block; each subgroup owns two blocks */
#define VPW 2             /* output columns per lane */
/* WU_B16 1: pf_gdn_wu stages vb / kb as the bf16 words Q1 / Q2 round them to (fp32 otherwise: that word
   widened), halving their SLM: 34,304 B a work-group, three resident per Xe-core instead of two. Bitwise. */
#ifndef WU_B16
#define WU_B16 0
#endif

#include "bf16.h"

// gdn_step.cl:52-65's band tree, over two SLM-staged bf16 rows. `ascale` is
// 1.0f for `k` (exact) and Q_SCALE for `q`.
inline float band_dot(__local const ushort* restrict a, __local const ushort* restrict b,
                      float ascale) {
  float p[BANDS];
  for (uint band = 0; band < BANDS; ++band) {
    float acc = 0.0f;
    for (uint j = 0; j < BAND_K; ++j) {          // ascending within the band
      const uint k = band * BAND_K + j;
      acc = fma(bf16f(a[k]) * ascale, bf16f(b[k]), acc);
    }
    p[band] = acc;
  }
  for (uint stride = BANDS / 2; stride > 0; stride >>= 1) {
    for (uint band = 0; band < stride; ++band) p[band] += p[band + stride];
  }
  return p[0];
}

// ---------------------------------------------------------------------------
// `band_dot`'s tree, for a TI x TJ = 2 x 2 output TILE, over fp32 rows already
// staged in SLM. `a0`/`a1` are the tile's two LEFT rows (already
// carrying `ascale`, which is why there is no scale parameter here), `b0`/`b1`
// its two RIGHT rows; the result is
//     .s0 = a0.b0   .s1 = a0.b1   .s2 = a1.b0   .s3 = a1.b1
// and each component is bit-for-bit `band_dot`'s value for that pair.
// ---------------------------------------------------------------------------
inline float4 band4(__local const float* restrict a0, __local const float* restrict a1,
                    __local const float* restrict b0, __local const float* restrict b1,
                    uint kb) {
  float4 acc = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
#pragma unroll
  for (uint t = 0; t < BAND_K; ++t) {          // ascending within the band
    const float x0 = a0[kb + t], x1 = a1[kb + t];
    const float y0 = b0[kb + t], y1 = b1[kb + t];
    acc.s0 = fma(x0, y0, acc.s0);
    acc.s1 = fma(x0, y1, acc.s1);
    acc.s2 = fma(x1, y0, acc.s2);
    acc.s3 = fma(x1, y1, acc.s3);
  }
  return acc;
}

// The 16 band partials collapsed in EXACTLY `band_dot`'s order. Its loop
//     for (stride = 8, 4, 2, 1) for (b < stride) p[b] += p[b + stride]
// expands to the balanced tree
//     ( ((P0+P8)+(P4+P12)) + ((P2+P10)+(P6+P14)) )
//   + ( ((P1+P9)+(P5+P13)) + ((P3+P11)+(P7+P15)) )
// -- the bands in bit-reversed order, paired. Written as the statements below
// rather than as a `p[16]` array, the live set is FOUR float4 values instead of
// sixteen, which is what lets the tile fit at SIMD16 with room to spare; the
// expression is the same one, term for term and parenthesis for parenthesis,
// and that is the whole reason the rewrite is bitwise.
inline float4 tile_dot(__local const float* restrict a0, __local const float* restrict a1,
                       __local const float* restrict b0, __local const float* restrict b1) {
#define BD(b) band4(a0, a1, b0, b1, (b) * BAND_K)
  float4 s0 = BD(0) + BD(8);                   // q[0]
  s0 = s0 + (BD(4) + BD(12));                  // r[0] = q[0] + q[4]
  float4 t2 = BD(2) + BD(10);                  // q[2]
  t2 = t2 + (BD(6) + BD(14));                  // r[2] = q[2] + q[6]
  s0 = s0 + t2;                                // s[0] = r[0] + r[2]
  float4 s1 = BD(1) + BD(9);                   // q[1]
  s1 = s1 + (BD(5) + BD(13));                  // r[1] = q[1] + q[5]
  float4 t3 = BD(3) + BD(11);                  // q[3]
  t3 = t3 + (BD(7) + BD(15));                  // r[3] = q[3] + q[7]
  s1 = s1 + t3;                                // s[1] = r[1] + r[3]
  return s0 + s1;
#undef BD
}

// Stage L rows of one 128-wide slice of `xb` into SLM, row-major [L][DIM].
inline void stage_rows(__global const ushort* restrict xb, uint base_m, uint L, uint off,
                       __local ushort* restrict dst) {
  for (uint p = get_local_id(0); p < L * DIM; p += WG_TRI) {
    const uint i = p / DIM, d = p % DIM;
    dst[p] = xb[(size_t)(base_m + i) * CONV_ROWS + off + d];
  }
}

// ---------------------------------------------------------------------------
// (1) A[i][j] = beta[i] * (k_i . k_j) * exp(gc[i] - gc[j])   for i > j, else 0.
//
//     The quadrant grid, 2 x 2 tile, fp32 row-major staging and `tile_dot` are
//     (2)'s, and `ascale` is 1.0f here so the staged value is plainly
//     `f32(k_word)`. 32,768 B of SLM: 4 work-groups x 16 threads at SIMD16 fill an Xe-core's 64 slots.
//     Two things are its own:
//       * **both operands are `k`**, from the quadrant's `i` rows and its `j`
//         rows; when `iz == jz` those are the SAME rows, so `kjs` is not staged
//         and the right-hand pointers aim at `kis`. The test is work-group
//         uniform, so the barrier stays uniform.
//       * **the staging loop clamps the ROW rather than guarding the LOAD, and
//         moves four values at a time.** `ri = min(gi, L-1)` is always a live
//         row, so the global read is unconditional and in bounds and the `< L`
//         test is a select on the loaded value; one `vload4` of ushort4 and one
//         `vstore4` of float4 pay the 64-bit global address once per four
//         values.
//
//     Bit-equal to `pf_gdn_A_legacy` below.
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__attribute__((intel_reqd_sub_group_size(ASG)))
__kernel void pf_gdn_A(__global const ushort* restrict xb,
                       __global const float* restrict g_cum,
                       __global const float* restrict beta,
                       __global float* restrict A, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1), z = get_group_id(2);
  const uint iz = z >> 1, jz = z & 1u;
  const uint kh = h / V_PER_K;                    // repeat_interleave(., V_PER_K)
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint lid = get_local_id(0);
  const uint bi = lid / ASG, bj = lid % ASG;
  const uint i0 = iz * AQ + bi * TI, j0 = jz * AQ + bj * TJ;

  __global float* restrict At = A + ((size_t)(chunk * HEADS + h) * CT) * CT;
  if (iz == 0 && jz == 1) {                       // wholly on the masked side
#pragma unroll
    for (uint a = 0; a < TI; ++a)
      vstore2((float2)(0.0f, 0.0f), 0, At + (size_t)(i0 + a) * CT + j0);
    return;
  }

  __local float kis[AQ * DIM], kjs[AQ * DIM];
  const bool split = iz != jz;                    // work-group uniform
  const uint kbase = K_OFF + kh * DIM;
  const float4 zero4 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint p = lid; p < AQ * DIM / 4; p += WG_TRI) {
    const uint r = p / (DIM / 4), d = (p % (DIM / 4)) * 4;
    const uint gi = iz * AQ + r;
    const ushort4 wi =
        vload4(0, xb + (size_t)(base_m + min(gi, L - 1)) * CONV_ROWS + kbase + d);
    vstore4(gi < L ? (float4)(bf16f(wi.s0), bf16f(wi.s1), bf16f(wi.s2), bf16f(wi.s3)) : zero4,
            0, kis + r * DIM + d);
    if (split) {
      const uint gj = jz * AQ + r;
      const ushort4 wj =
          vload4(0, xb + (size_t)(base_m + min(gj, L - 1)) * CONV_ROWS + kbase + d);
      vstore4(gj < L ? (float4)(bf16f(wj.s0), bf16f(wj.s1), bf16f(wj.s2), bf16f(wj.s3)) : zero4,
              0, kjs + r * DIM + d);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __local const float* restrict ksj = split ? kjs : kis;
  const uint ir = bi * TI * DIM, jr = bj * TJ * DIM;
  const float4 dot = tile_dot(kis + ir, kis + ir + DIM, ksj + jr, ksj + jr + DIM);
  const float dv[4] = {dot.s0, dot.s1, dot.s2, dot.s3};

  const float gi[TI] = {
      i0 < L ? g_cum[(size_t)(base_m + i0) * HEADS + h] : 0.0f,
      i0 + 1 < L ? g_cum[(size_t)(base_m + i0 + 1) * HEADS + h] : 0.0f};
  const float gj[TJ] = {
      j0 < L ? g_cum[(size_t)(base_m + j0) * HEADS + h] : 0.0f,
      j0 + 1 < L ? g_cum[(size_t)(base_m + j0 + 1) * HEADS + h] : 0.0f};
  const float bt[TI] = {
      i0 < L ? beta[(size_t)(base_m + i0) * HEADS + h] : 0.0f,
      i0 + 1 < L ? beta[(size_t)(base_m + i0 + 1) * HEADS + h] : 0.0f};

#pragma unroll
  for (uint a = 0; a < TI; ++a) {
    const uint i = i0 + a;
    // NOTE: strict `i > j` - see the mask pair in the header.
    const float v0 =
        (i < L && j0 < L && i > j0) ? bt[a] * dv[a * TJ] * exp(gi[a] - gj[0]) : 0.0f;
    const float v1 = (i < L && j0 + 1 < L && i > j0 + 1)
                         ? bt[a] * dv[a * TJ + 1] * exp(gi[a] - gj[1])
                         : 0.0f;
    vstore2((float2)(v0, v1), 0, At + (size_t)i * CT + j0);
  }
}

// ---------------------------------------------------------------------------
// (1b) `pf_gdn_A` EXACTLY as it stood before rewrite, kept as the
//      bitwise reference for `tests/prefill/gdn_wy_test.cc` case 7 and launched
//      by nothing else. Its grid is (48, nchunks, 1).
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__kernel void pf_gdn_A_legacy(__global const ushort* restrict xb,
                              __global const float* restrict g_cum,
                              __global const float* restrict beta,
                              __global float* restrict A, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1);
  const uint kh = h / V_PER_K;                    // repeat_interleave(., V_PER_K)
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);

  __local ushort ks[CT * DIM];
  __local float gcs[CT], bts[CT];
  stage_rows(xb, base_m, L, K_OFF + kh * DIM, ks);
  if (get_local_id(0) < L) {
    const uint i = get_local_id(0);
    gcs[i] = g_cum[(size_t)(base_m + i) * HEADS + h];
    bts[i] = beta[(size_t)(base_m + i) * HEADS + h];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  __global float* restrict At = A + ((size_t)(chunk * HEADS + h) * CT) * CT;
  for (uint p = get_local_id(0); p < CT * CT; p += WG_TRI) {
    const uint i = p / CT, j = p % CT;
    float val = 0.0f;
    if (i < L && j < L && i > j)                  // NOTE: strict - see the header
      val = bts[i] * band_dot(ks + i * DIM, ks + j * DIM, 1.0f) * exp(gcs[i] - gcs[j]);
    At[p] = val;
  }
}

// ---------------------------------------------------------------------------
// (2) A2[i][j] = (q_i . k_j) * exp(gc[i] - gc[j])   for j <= i, else 0.
//     Identical to (1) except: the left operand is q scaled by Q_SCALE, there
//     is no beta[i] factor, and the mask INCLUDES the diagonal.
//
//     * **Grid (48 heads, nchunks, 4).** `z` names a quadrant: `iz = z >> 1`
//       owns `i in [32*iz, 32*iz+32)` and `jz = z & 1` owns the same range of
//       `j`, so a work-group holds 1024 of the 4096 outputs and stages only the
//       32 q rows and 32 k rows it needs. The quadrant (iz = 0, jz = 1) is
//       **entirely above the diagonal** -- every entry has j >= 32 > i -- so it
//       writes its 1024 exact `0.0f`s and returns without staging.
//     * **`qs`/`ks` staged as fp32**, holding `f32(q_word) * Q_SCALE` and
//       `f32(k_word)`, widened once at staging
//       instead of once per use. **SLM: 2 x 32 x 128 x 4 = exactly 32,768 B**,
//       which is 4 work-groups per Xe-core. `gcs` therefore does NOT live in
//       SLM -- 256 B more would drop that to 3 -- and is read from global.
//     * **`intel_reqd_sub_group_size(16)`.** At
//       32,768 B an Xe-core holds 4 work-groups at either width, so the width
//       decides residency: 4 x 16 = **64 threads at SIMD16**, the whole budget,
//       against 4 x 8 = 32 at SIMD32.
//     * **A 2 x 2 output tile.** `bi = lid >> 4`, `bj = lid & 15`; the work-item
//       owns i in {32iz+2bi, +1} and j in {32jz+2bj, +1}. `bi` is uniform
//       inside a SIMD16 thread, so the `qs` reads broadcast and the thread's 16
//       lanes store 32 contiguous fp32 of one A2 row -- a coalesced 128 B write.
//     * **The staging loop is `pf_gdn_A`'s**: it clamps the ROW (`min(gi, L-1)` is
//       always live, so the global read is unconditional and in bounds and the
//       `< L` test is a select on the loaded value) and moves four values at a
//       time with one `vload4` of `ushort4` and one `vstore4` of `float4`.
//
//     `tile_dot` above is `band_dot`'s expression, term for term, so the kernel is bit-equal to
//     `pf_gdn_A2_legacy` below (`gdn_wy_test` case 7).
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__attribute__((intel_reqd_sub_group_size(ASG)))
__kernel void pf_gdn_A2(__global const ushort* restrict xb,
                        __global const float* restrict g_cum,
                        __global float* restrict A2, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1), z = get_group_id(2);
  const uint iz = z >> 1, jz = z & 1u;
  const uint kh = h / V_PER_K;
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint lid = get_local_id(0);
  const uint bi = lid / ASG, bj = lid % ASG;    // a 16 x 16 grid of 2 x 2 tiles
  const uint i0 = iz * AQ + bi * TI, j0 = jz * AQ + bj * TJ;

  __global float* restrict At = A2 + ((size_t)(chunk * HEADS + h) * CT) * CT;
  if (iz == 0 && jz == 1) {                     // wholly above the diagonal
#pragma unroll
    for (uint a = 0; a < TI; ++a)
      vstore2((float2)(0.0f, 0.0f), 0, At + (size_t)(i0 + a) * CT + j0);
    return;
  }

  __local float qs[AQ * DIM], ks[AQ * DIM];
  const uint qbase = Q_OFF + kh * DIM, kbase = K_OFF + kh * DIM;
  const float4 zero4 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint p = lid; p < AQ * DIM / 4; p += WG_TRI) {
    const uint r = p / (DIM / 4), d = (p % (DIM / 4)) * 4;
    const uint gi = iz * AQ + r, gj = jz * AQ + r;
    const ushort4 wq =
        vload4(0, xb + (size_t)(base_m + min(gi, L - 1)) * CONV_ROWS + qbase + d);
    vstore4(gi < L ? (float4)(bf16f(wq.s0) * Q_SCALE, bf16f(wq.s1) * Q_SCALE,
                              bf16f(wq.s2) * Q_SCALE, bf16f(wq.s3) * Q_SCALE)
                   : zero4,
            0, qs + r * DIM + d);
    const ushort4 wk =
        vload4(0, xb + (size_t)(base_m + min(gj, L - 1)) * CONV_ROWS + kbase + d);
    vstore4(gj < L ? (float4)(bf16f(wk.s0), bf16f(wk.s1), bf16f(wk.s2), bf16f(wk.s3)) : zero4,
            0, ks + r * DIM + d);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint qr = bi * TI * DIM, kr = bj * TJ * DIM;
  const float4 dot = tile_dot(qs + qr, qs + qr + DIM, ks + kr, ks + kr + DIM);
  const float dv[4] = {dot.s0, dot.s1, dot.s2, dot.s3};

  // `gcs` is read here rather than staged: 256 B of SLM would cost the fourth
  // resident work-group. Rows past L read 0.0f and are masked away below.
  const float gi[TI] = {
      i0 < L ? g_cum[(size_t)(base_m + i0) * HEADS + h] : 0.0f,
      i0 + 1 < L ? g_cum[(size_t)(base_m + i0 + 1) * HEADS + h] : 0.0f};
  const float gj[TJ] = {
      j0 < L ? g_cum[(size_t)(base_m + j0) * HEADS + h] : 0.0f,
      j0 + 1 < L ? g_cum[(size_t)(base_m + j0 + 1) * HEADS + h] : 0.0f};

#pragma unroll
  for (uint a = 0; a < TI; ++a) {
    const uint i = i0 + a;
    const float v0 =
        (i < L && j0 < L && j0 <= i) ? dv[a * TJ] * exp(gi[a] - gj[0]) : 0.0f;
    const float v1 =
        (i < L && j0 + 1 < L && j0 + 1 <= i) ? dv[a * TJ + 1] * exp(gi[a] - gj[1]) : 0.0f;
    vstore2((float2)(v0, v1), 0, At + (size_t)i * CT + j0);
  }
}

// ---------------------------------------------------------------------------
// (2c) `pf_gdn_A2_hilo` - the walk's A2: `pf_gdn_A2`
//      above, the same grid, staging, `tile_dot`, gate and mask, line for line,
//      with ONE difference: instead of storing the fp32 value it stores the scan's
//      DPAS B-operand words for it, `hi = rne(v)` and `lo = rne(v - hi)`
//      (pf_gdn_scan.cl entry (3); the packed layout is
//      src/runtime/prefill/gdn_a2_pack.h). Only the A2_BLKS blocks on or below the
//      diagonal are stored: block (bnt, bkb), bkb <= bnt, is 16 rows i of 8 uints,
//      uint r holding columns j = 16 bkb + 2r (low half) and +1 (high half), at
//      `((bnt (bnt + 1)) / 2 + bkb) * 128 + (i % 16) * 8 + r`; the lo words follow
//      the hi ones at +A2HL_LO. A work-item's 2 x 2 tile is two such uints of each.
//      Quadrant (0, 1) holds no stored block and writes nothing.
//
//      The value split is the value `pf_gdn_A2` stores: `gdn_chunk_test` case 7 packs `pf_gdn_A2`'s
//      output on the host and compares every word. FP_CONTRACT is off in the body
//      so `v - hi` cannot become an `fma` with the product that made `v`.
// ---------------------------------------------------------------------------
#define A2_BLKS 10                    /* pf_gdn_scan.cl's: the live (nt, kb) blocks */
#define A2HL_LO (A2_BLKS * 16 * 8)    /* 1,280 uints: the lo words' offset */
#define A2HL_WORDS (2 * A2HL_LO)      /* 2,560 uints per (sub-chunk, head) */
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__attribute__((intel_reqd_sub_group_size(ASG)))
__kernel void pf_gdn_A2_hilo(__global const ushort* restrict xb,
                             __global const float* restrict g_cum,
                             __global uint* restrict A2hl, uint c_count) {
#pragma OPENCL FP_CONTRACT OFF
  const uint h = get_group_id(0), chunk = get_group_id(1), z = get_group_id(2);
  const uint iz = z >> 1, jz = z & 1u;
  const uint kh = h / V_PER_K;
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint lid = get_local_id(0);
  const uint bi = lid / ASG, bj = lid % ASG;    // a 16 x 16 grid of 2 x 2 tiles
  const uint i0 = iz * AQ + bi * TI, j0 = jz * AQ + bj * TJ;

  if (iz == 0 && jz == 1) return;               // wholly above the diagonal: no stored block
  __global uint* restrict Ht = A2hl + (size_t)(chunk * HEADS + h) * A2HL_WORDS;

  __local float qs[AQ * DIM], ks[AQ * DIM];
  const uint qbase = Q_OFF + kh * DIM, kbase = K_OFF + kh * DIM;
  const float4 zero4 = (float4)(0.0f, 0.0f, 0.0f, 0.0f);
  for (uint p = lid; p < AQ * DIM / 4; p += WG_TRI) {
    const uint r = p / (DIM / 4), d = (p % (DIM / 4)) * 4;
    const uint gi = iz * AQ + r, gj = jz * AQ + r;
    const ushort4 wq =
        vload4(0, xb + (size_t)(base_m + min(gi, L - 1)) * CONV_ROWS + qbase + d);
    vstore4(gi < L ? (float4)(bf16f(wq.s0) * Q_SCALE, bf16f(wq.s1) * Q_SCALE,
                              bf16f(wq.s2) * Q_SCALE, bf16f(wq.s3) * Q_SCALE)
                   : zero4,
            0, qs + r * DIM + d);
    const ushort4 wk =
        vload4(0, xb + (size_t)(base_m + min(gj, L - 1)) * CONV_ROWS + kbase + d);
    vstore4(gj < L ? (float4)(bf16f(wk.s0), bf16f(wk.s1), bf16f(wk.s2), bf16f(wk.s3)) : zero4,
            0, ks + r * DIM + d);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint qr = bi * TI * DIM, kr = bj * TJ * DIM;
  const float4 dot = tile_dot(qs + qr, qs + qr + DIM, ks + kr, ks + kr + DIM);
  const float dv[4] = {dot.s0, dot.s1, dot.s2, dot.s3};

  const float gi[TI] = {
      i0 < L ? g_cum[(size_t)(base_m + i0) * HEADS + h] : 0.0f,
      i0 + 1 < L ? g_cum[(size_t)(base_m + i0 + 1) * HEADS + h] : 0.0f};
  const float gj[TJ] = {
      j0 < L ? g_cum[(size_t)(base_m + j0) * HEADS + h] : 0.0f,
      j0 + 1 < L ? g_cum[(size_t)(base_m + j0 + 1) * HEADS + h] : 0.0f};

  const uint bkb = j0 / 16, r = (j0 % 16) / 2;
#pragma unroll
  for (uint a = 0; a < TI; ++a) {
    const uint i = i0 + a, bnt = i / 16;
    if (bkb > bnt) continue;                    // the diagonal quadrants' upper block
    const float v0 =
        (i < L && j0 < L && j0 <= i) ? dv[a * TJ] * exp(gi[a] - gj[0]) : 0.0f;
    const float v1 =
        (i < L && j0 + 1 < L && j0 + 1 <= i) ? dv[a * TJ + 1] * exp(gi[a] - gj[1]) : 0.0f;
    const ushort h0 = rne_bf16(v0), h1 = rne_bf16(v1);
    const size_t p = (size_t)(((bnt * (bnt + 1)) >> 1) + bkb) * 128 + (i % 16) * 8 + r;
    Ht[p] = ((uint)h1 << 16) | (uint)h0;
    Ht[A2HL_LO + p] = ((uint)rne_bf16(v1 - bf16f(h1)) << 16) | (uint)rne_bf16(v0 - bf16f(h0));
  }
}

// ---------------------------------------------------------------------------
// (2b) `pf_gdn_A2_legacy`: the untiled A2, grid (48, nchunks, 1), the
//      bitwise reference for `tests/prefill/gdn_wy_test.cc`, launched by
//      nothing else -- `src/runtime/prefill/gdn.cc` binds only the tiled kernel
//      above.
//
//      Device-vs-device is the only comparison that can be bit-exact -- the host
//      reference's `exp` is correctly rounded where the device's is 3 ulp,
//      which is why case 4's host bar is <= 4 fp32 ulp and not equality.
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__kernel void pf_gdn_A2_legacy(__global const ushort* restrict xb,
                               __global const float* restrict g_cum,
                               __global float* restrict A2, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1);
  const uint kh = h / V_PER_K;
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);

  __local ushort ks[CT * DIM], qs[CT * DIM];
  __local float gcs[CT];
  stage_rows(xb, base_m, L, K_OFF + kh * DIM, ks);
  stage_rows(xb, base_m, L, Q_OFF + kh * DIM, qs);
  if (get_local_id(0) < L)
    gcs[get_local_id(0)] = g_cum[(size_t)(base_m + get_local_id(0)) * HEADS + h];
  barrier(CLK_LOCAL_MEM_FENCE);

  __global float* restrict At = A2 + ((size_t)(chunk * HEADS + h) * CT) * CT;
  for (uint p = get_local_id(0); p < CT * CT; p += WG_TRI) {
    const uint i = p / CT, j = p % CT;
    float val = 0.0f;
    if (i < L && j < L && j <= i)                 // NOTE: the diagonal IS included
      val = band_dot(qs + i * DIM, ks + j * DIM, Q_SCALE) * exp(gcs[i] - gcs[j]);
    At[p] = val;
  }
}

// ---------------------------------------------------------------------------
// (3) **T = (I + A)^-1**, IN PLACE over A. Grid (48, nchunks), WG 64 = one lane
//     per column j.
//
//     **THE SIGN.** FLA negates `A` on the way in - `solve_tril.py:82` is
//     `b_A = -tl.where(m_A, b_A, 0)` - so with `A` stored positive by
//     `pf_gdn_A` (as `chunk_scaled_dot_kkt.py` stores it), the object this
//     kernel produces is `(I + A)^-1`. algebra section writes
//     `T = (I - A)^-1`, which is a **transcription error in the plan**: at
//     L = 2 the recurrence needs the coefficient on `Delta_0` in `vn_1` to be
//     `-beta_1 exp(g_1) (k_1 . k_0)`, i.e. exactly `-A[1][0]`, and
//     `(I - A)^-1` supplies `+A[1][0]`. Derived by hand and then confirmed
//     against the FLA line above; the end-to-end band in
//     `tests/prefill/gdn_chunk_test.cc` is what surfaced it, because an
//     `(I - A) T = I` identity check passes either way.
//
//     The negation is applied at staging, where FLA applies it, and the
//     substitution below is then the plain one, `i` ascending:
//         T[i][j] = As[i][j] + SUM_{j<l<i} As[i][l] * T[l][j],   As = -A
//     `As[i][*]` is read at step i, BEFORE row i is overwritten; `T[l][*]` for
//     l < i is already written. `l` ascending, explicit fma.
//
//     **The two barriers are the whole correctness argument for the in-place
//     solve.** The first separates "every lane has READ row i's As values" from
//     "row i becomes T"; the second separates that write from step i+1's reads.
//     Rows >= L stay zero - the kernel must NOT write the identity diagonal
//     past L - and lanes j > i write nothing.
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_SOLVE, 1, 1)))
__kernel void pf_gdn_solve(__global float* restrict A, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1);
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint j = get_local_id(0);

  __local float As[CT * CT];
  __global float* restrict At = A + ((size_t)(chunk * HEADS + h) * CT) * CT;
  for (uint p = j; p < CT * CT; p += WG_SOLVE) {
    const uint pi = p / CT, pj = p % CT;
    As[p] = pi > pj ? -At[p] : 0.0f;             // solve_tril.py:82
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint i = 0; i < L; ++i) {
    float acc = 0.0f;
    if (j < i) {
      acc = As[i * CT + j];
      for (uint l = j + 1; l < i; ++l) acc = fma(As[i * CT + l], As[l * CT + j], acc);
    } else if (j == i) {
      acc = 1.0f;
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // every lane has READ row i's A values
    if (j <= i) As[i * CT + j] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);   // row i is T before step i+1 reads it
  }

  for (uint p = j; p < CT * CT; p += WG_SOLVE) At[p] = As[p];
}

// ---------------------------------------------------------------------------
// (3b) **T = (I + A)^-1 with A and T in SEPARATE SLM arrays.** Unbound: the walk binds (3). Identical signature, grid
//      and work-group, and bit-equal to (3): every value is produced by the
//      same expression, in the same order, from the same operands:
//        * the staging conversion is (3)'s, so the
//          dead tail's strictly-lower entries carry `-0.0f` here exactly as
//          they do there -- `pf_gdn_A` writes `+0.0f` outside [0,L)^2 and the
//          negation at staging flips its sign bit. That is why `Ts` is SEEDED FROM THE
//          SAME EXPRESSION rather than zeroed;
//        * `acc = As[i*CT+j]` then `fma(As[i*CT+l], T[l][j], acc)` with `l`
//          ascending, one fp32 accumulator, no reassociation;
//        * the live diagonal is `1.0f`, lanes `j > i` write nothing, and rows
//          `i >= L` are never touched.
//
//      **No row barriers.** The `T` dependency is entirely intra-lane: lane `j` reads `T[l][j]`, which it
//      wrote itself at step `l`. (3)'s two barriers a row guard the `A` read, which shares its storage with `T`;
//      here `As` is immutable after staging. What is left is one barrier
//      after staging and one before the final copy, 2 instead of 128.
//
//      **The output is staged through SLM.** The final copy is the
//      coalesced `for (p = j; p < CT*CT; p += WG_SOLVE)` of (3) -- 64 lanes on
//      64 consecutive words; each lane writing its own column
//      would be a stride-`CT` global write.
//
//      SLM: 32 KiB per work-group, against (3)'s 16. A private `float t[CT]` indexed by a runtime `l`
//      would go to scratch.
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_SOLVE, 1, 1)))
__kernel void pf_gdn_solve_register(__global float* restrict A, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1);
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint j = get_local_id(0);

  __local float As[CT * CT];                     // immutable after staging
  __local float Ts[CT * CT];                     // column j is lane j's alone
  __global float* restrict At = A + ((size_t)(chunk * HEADS + h) * CT) * CT;
  for (uint p = j; p < CT * CT; p += WG_SOLVE) {
    const uint pi = p / CT, pj = p % CT;
    const float v = pi > pj ? -At[p] : 0.0f;     // solve_tril.py:82, as in (3)
    As[p] = v;
    Ts[p] = v;                                   // the entries the loop never
  }                                              // writes, bit for bit as (3)
  barrier(CLK_LOCAL_MEM_FENCE);

  // No barrier in this loop: `As` is read-only and lane `j` reads only column
  // `j` of `Ts`, which no other lane writes.
  for (uint i = 0; i < L; ++i) {
    if (j < i) {
      float acc = As[i * CT + j];
      for (uint l = j + 1; l < i; ++l) acc = fma(As[i * CT + l], Ts[l * CT + j], acc);
      Ts[i * CT + j] = acc;
    } else if (j == i) {
      Ts[i * CT + j] = 1.0f;
    }
  }

  barrier(CLK_LOCAL_MEM_FENCE);   // every column is T before the copy reads it
  for (uint p = j; p < CT * CT; p += WG_SOLVE) At[p] = Ts[p];
}

// ---------------------------------------------------------------------------
// (4) vb/kb (Q1/Q2), then u = T*vb and w = T*kb (Q3/Q4), stored bf16.
//       w, u  bf16 [C][48][128], indexed ((m * 48 + h) * 128 + x)
//
//     * **Grid (48 heads, nchunks, 2).** `get_group_id(2)` picks which 64 of the
//       128 output columns this work-group owns. That halves the operand
//       staging, which is what buys the fp32 staging below.
//     * **`vbs`/`kbs` are staged as fp32**, holding `f32(rne(...))` - the
//       rounded bf16 value, widened once at staging instead of once per use; a bf16 value is
//       exact in fp32 by construction.
//     * **`T` is staged TRANSPOSED**, `TsT[j][i] = T[i][j]`, at row stride
//       TS_LD = 68 so that four consecutive `i` at one `j` are one 16 B aligned
//       vector read. 68 rather than 65 (conflict-free writes, unaligned reads)
//       or 64 (aligned reads, 16-way conflicted writes).
//     * **An 8 x 2 output tile per work-item, whose 8 positions are a MIRROR
//       PAIR.** Subgroup `sgid` takes `cs = sgid & 1` (which 32 of the 64
//       columns) and `b = sgid >> 1` (which pair of position blocks); lane `l`
//       owns the two CONSECUTIVE columns `32*cs + 2l` and `+1`, so a subgroup
//       reads 128 contiguous bytes of `vbs` and of `kbs` per `j`.
//
//       **Why mirrored, and not 8 consecutive positions.** The sum is
//       triangular. A tile of `i = 56..63` would carry 484 of the work-group's
//       2080 `(i,j)` pairs against a mean of 260 - 1.86x - and a work-group
//       finishes when its slowest subgroup does. Pairing the low block `4b..4b+3`
//       with its mirror `60-4b..63-4b` gives EVERY subgroup exactly
//       `(16b+10) + (16(15-b)+10) = 260` pairs.
//
//     The loop runs in two phases so it is exactly as long as it must be: phase
//     A over `j = 0 .. min(4b+3, L-1)` with both blocks, phase B over the rest
//     of the high block's range with the high block alone. **Ascending `j`, one
//     accumulator per output, contiguous across the two phases - so the
//     association is the one `gdn_chunk_ref::wu` documents, bit-equal to `pf_gdn_wu_legacy` below.**
//
//     No mask is needed on the triangle: `pf_gdn_solve` writes exactly `0.0f`
//     for `j > i`, so the 12 of 260 pairs a block's shared `j` range
//     over-runs cost `fma(0.0f, vb, acc)`, which is a bitwise no-op - `0*x` is
//     `+/-0` for finite `x`, `acc` is never `-0.0f` (it starts at `+0.0f` and an
//     exactly-cancelling sum returns `+0.0f` under round-to-nearest), and
//     `acc + 0.0f` is `acc`. The `j` range is still clamped to `L-1`, so no
//     work-item reads a `vbs`/`kbs` row the staging loop did not write.
//
//     SLM: TsT 64x68 fp32 (17,408 B) + vbs and kbs 64x64 fp32 (16,384 B each)
//     + bts/egs (512 B) = **50,688 B**.
//
//     **Keep SIMD16**: at SIMD32 the 32 fp32 accumulators take half the register file and an Xe-core, which
//     holds 2 work-groups of this SLM either way, runs 16 threads instead of 32.
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gdn_wu(__global const ushort* restrict xb,
                        __global const float* restrict T,
                        __global const float* restrict g_cum,
                        __global const float* restrict beta,
                        __global ushort* restrict w,
                        __global ushort* restrict u, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1), cxh = get_group_id(2);
  const uint kh = h / V_PER_K;
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG, lane = lid % SG;
  const uint cs = sgid & 1u;                 // which 32 of this group's 64 columns
  const uint b = sgid >> 1;                  // which mirror pair of position blocks
  const uint c0 = cs * (SG * VPW) + lane * VPW;   // first column inside the 64-wide half
  const uint dcol = cxh * WU_COLS;                // the half's base in the 128-wide head dim

  __local float TsT[CT * TS_LD];
#if WU_B16
  __local ushort vbs[CT * WU_COLS], kbs[CT * WU_COLS];
#else
  __local float vbs[CT * WU_COLS], kbs[CT * WU_COLS];
#endif
  __local float bts[CT], egs[CT];

  __global const float* restrict Tt = T + ((size_t)(chunk * HEADS + h) * CT) * CT;
  // TsT[j][i] = T[i][j]. The global read is coalesced; the SLM write strides by
  // TS_LD, which is the 4-way conflict the header prices.
  for (uint p = lid; p < CT * CT; p += WG_TRI) TsT[(p % CT) * TS_LD + (p / CT)] = Tt[p];
  if (lid < L) {
    const size_t idx = (size_t)(base_m + lid) * HEADS + h;
    bts[lid] = beta[idx];
    egs[lid] = exp(g_cum[idx]);                   // one exp per (j, head)
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < L * WU_COLS; p += WG_TRI) {
    const uint j = p / WU_COLS, d = p % WU_COLS;
    const size_t row = (size_t)(base_m + j) * CONV_ROWS;
    const float v = bf16f(xb[row + V_OFF + h * DIM + dcol + d]);
    const float kv = bf16f(xb[row + K_OFF + kh * DIM + dcol + d]);
#if WU_B16
    vbs[p] = rne_bf16(v * bts[j]);                                              // Q1
    kbs[p] = rne_bf16(kv * bts[j] * egs[j]);                                    // Q2
#else
    vbs[p] = bf16f(rne_bf16(v * bts[j]));                                       // Q1
    kbs[p] = bf16f(rne_bf16(kv * bts[j] * egs[j]));                             // Q2
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint il = b * PB;                    // the low block's first position
  const uint ih = CT - PB - b * PB;          // 60 - 4b, its mirror
  // A block that starts past L has no live output; its `j` range is empty and
  // its accumulators are never stored.
  const int jl = il < L ? (int)min(il + PB - 1, L - 1) : -1;
  const int jh = ih < L ? (int)min(ih + PB - 1, L - 1) : -1;

  float au[2 * PB][VPW], aw[2 * PB][VPW];
#pragma unroll
  for (uint p = 0; p < 2 * PB; ++p) {
    au[p][0] = 0.0f; au[p][1] = 0.0f;
    aw[p][0] = 0.0f; aw[p][1] = 0.0f;
  }

  // --- phase A: both blocks, j ascending -----------------------------------
  for (int j = 0; j <= jl; ++j) {
#if WU_B16
    const ushort2 vw = vload2(0, vbs + (uint)j * WU_COLS + c0), kw = vload2(0, kbs + (uint)j * WU_COLS + c0);
    const float2 vv = (float2)(bf16f(vw.s0), bf16f(vw.s1)), kk = (float2)(bf16f(kw.s0), bf16f(kw.s1));
#else
    const float2 vv = vload2(0, vbs + (uint)j * WU_COLS + c0);
    const float2 kk = vload2(0, kbs + (uint)j * WU_COLS + c0);
#endif
    const float4 tl = vload4(0, TsT + (uint)j * TS_LD + il);
    const float4 th = vload4(0, TsT + (uint)j * TS_LD + ih);
    const float tv[2 * PB] = {tl.s0, tl.s1, tl.s2, tl.s3, th.s0, th.s1, th.s2, th.s3};
#pragma unroll
    for (uint p = 0; p < 2 * PB; ++p) {
      au[p][0] = fma(tv[p], vv.s0, au[p][0]);
      au[p][1] = fma(tv[p], vv.s1, au[p][1]);
      aw[p][0] = fma(tv[p], kk.s0, aw[p][0]);
      aw[p][1] = fma(tv[p], kk.s1, aw[p][1]);
    }
  }

  // --- phase B: the high block alone, j continuing to ascend ----------------
  for (int j = jl + 1; j <= jh; ++j) {
#if WU_B16
    const ushort2 vw = vload2(0, vbs + (uint)j * WU_COLS + c0), kw = vload2(0, kbs + (uint)j * WU_COLS + c0);
    const float2 vv = (float2)(bf16f(vw.s0), bf16f(vw.s1)), kk = (float2)(bf16f(kw.s0), bf16f(kw.s1));
#else
    const float2 vv = vload2(0, vbs + (uint)j * WU_COLS + c0);
    const float2 kk = vload2(0, kbs + (uint)j * WU_COLS + c0);
#endif
    const float4 th = vload4(0, TsT + (uint)j * TS_LD + ih);
    const float tv[PB] = {th.s0, th.s1, th.s2, th.s3};
#pragma unroll
    for (uint t = 0; t < PB; ++t) {
      const uint p = PB + t;
      au[p][0] = fma(tv[t], vv.s0, au[p][0]);
      au[p][1] = fma(tv[t], vv.s1, au[p][1]);
      aw[p][0] = fma(tv[t], kk.s0, aw[p][0]);
      aw[p][1] = fma(tv[t], kk.s1, aw[p][1]);
    }
  }

#pragma unroll
  for (uint p = 0; p < 2 * PB; ++p) {
    const uint i = p < PB ? il + p : ih + (p - PB);
    if (i < L) {
      const size_t out = ((size_t)(base_m + i) * HEADS + h) * DIM + dcol + c0;
      u[out + 0] = rne_bf16(au[p][0]);                                          // Q3
      u[out + 1] = rne_bf16(au[p][1]);
      w[out + 0] = rne_bf16(aw[p][0]);                                          // Q4
      w[out + 1] = rne_bf16(aw[p][1]);
    }
  }
}

// ---------------------------------------------------------------------------
// (4b) `pf_gdn_wu_legacy`: the untiled W / U, grid (48, nchunks, 1), one work-item owning all 128 columns - the
//      bitwise reference for `tests/prefill/gdn_wy_test.cc`, launched by
//      nothing else - `src/runtime/prefill/gdn.cc` binds only the tiled kernel
//      above.
//
//      Device-vs-device is the only comparison that can be bit-exact for `w` (whose
//      Q2 factor `exp(gc[j])` is 3 ulp on the device and correctly rounded on
//      the host, which is why the host bar for `w` is <= 2 bf16 ulp).
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_TRI, 1, 1)))
__kernel void pf_gdn_wu_legacy(__global const ushort* restrict xb,
                               __global const float* restrict T,
                               __global const float* restrict g_cum,
                               __global const float* restrict beta,
                               __global ushort* restrict w,
                               __global ushort* restrict u, uint c_count) {
  const uint h = get_group_id(0), chunk = get_group_id(1);
  const uint kh = h / V_PER_K;
  const uint base_m = chunk * CT;
  const uint L = min((uint)CT, c_count - base_m);
  const uint lid = get_local_id(0);

  __local float Ts[CT * CT];
  __local ushort vbs[CT * DIM], kbs[CT * DIM];
  __local float bts[CT], egs[CT];

  __global const float* restrict Tt = T + ((size_t)(chunk * HEADS + h) * CT) * CT;
  for (uint p = lid; p < CT * CT; p += WG_TRI) Ts[p] = Tt[p];
  if (lid < L) {
    const size_t idx = (size_t)(base_m + lid) * HEADS + h;
    bts[lid] = beta[idx];
    egs[lid] = exp(g_cum[idx]);                   // one exp per (j, head)
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < L * DIM; p += WG_TRI) {
    const uint j = p / DIM, d = p % DIM;
    const size_t row = (size_t)(base_m + j) * CONV_ROWS;
    const float v = bf16f(xb[row + V_OFF + h * DIM + d]);
    const float kv = bf16f(xb[row + K_OFF + kh * DIM + d]);
    vbs[p] = rne_bf16(v * bts[j]);                                              // Q1
    kbs[p] = rne_bf16(kv * bts[j] * egs[j]);                                    // Q2
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint p = lid; p < L * DIM; p += WG_TRI) {
    const uint i = p / DIM, x = p % DIM;
    float au = 0.0f, aw = 0.0f;
    for (uint j = 0; j <= i; ++j) {               // j ascending, explicit fma
      const float t = Ts[i * CT + j];
      au = fma(t, bf16f(vbs[j * DIM + x]), au);
      aw = fma(t, bf16f(kbs[j * DIM + x]), aw);
    }
    const size_t out = ((size_t)(base_m + i) * HEADS + h) * DIM + x;
    u[out] = rne_bf16(au);                                                      // Q3
    w[out] = rne_bf16(aw);                                                      // Q4
  }
}
