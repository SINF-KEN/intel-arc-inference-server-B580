// pf_gemm - the prefill GEMM on the Level Zero list: 256 x 256 tiles,
// a 32-dpas k-tile body, 2D block loads, a 2-deep prefetch and a split barrier.
//   * lda / ldb / ldc are runtime arguments;
//   * a batch index l = get_group_id(2) offsets A, B and C by strideA/B/C elements
//     (one launch per batched GEMM);
//   * TRANSB=1 reads B stored [N][K] (K contiguous: the KV cache) with transposed 32-bit
//     loads instead of the VNNI-transform loads of a [K][N] B.
//
//   C[l][m][n] fp32 = Σ_k A[l][m][k] · B[l][k][n],   0 <= m < M, 0 <= n < N, 0 <= k < K
//   A: bf16, element (m, k) at A + l·strideA + m·lda + k
//   B: bf16, TRANSB 0: (k, n) at B + l·strideB + k·ldb + n ;  TRANSB 1: (k, n) at B + l·strideB + n·ldb + k
//   C: fp32, (m, n) at C + l·strideC + m·ldc + n
//
// Requirements (runtime::prefill::gemm_l0 asserts every one before launching):
//   M % 256 == 0 and N % 256 == 0 -- the CALLER pads (the padding is computed
//   and never read); K % 32 == 0; every base (after the batch offset) 64-byte aligned;
//   lda·2, ldb·2, ldc·4 multiples of 16 bytes; lda >= K; ldb >= N (T0) or >= K (T1);
//   ldc >= N. The `width` of every 2D block descriptor below is the LOGICAL matrix width
//   in bytes and the `pitch` is the leading dimension, so a read never clamps inside the
//   matrix and never reaches past it.
//
// TRANSB's B fragment. The DPAS B operand for one k-step is, per lane n, eight 32-bit words
// holding (B[2t][n], B[2t+1][n]) pairs, even k in the low half. With B stored [N][K]
// (K contiguous) those pairs are ADJACENT 16-bit words, so the [N][K] surface read as
// 32-bit [N][K/2] already holds every operand word; a TRANSPOSED 2D block load
// (intel_sub_group_2d_block_read_transpose_32b_16r8x1c: 16 rows x 8 dwords, lane = row =
// n, registers = dword columns = k-pairs) delivers lane n's 8 k-pairs = one k half-tile of
// one n-atom. Eight of them (four n-atoms x two k-halves) cover the subgroup's 64 n for a
// whole 32-k tile, against two transform loads on the T0 side. (The driver declares
// only the 8-dword row, so each n-atom's fragment is two 8-dword loads.) Same dpas instructions, same k
// order, so the two variants are bitwise equal.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#ifndef TRANSB
#error "pf_gemm: TRANSB must be defined (0: B is [K][N]; 1: B is [N][K])"
#endif

// SILU_EPI: the gate||up epilogue, a THIRD variant
// (pf_gemm_T0_SILU).
//
// `pf_silu_mul` (pf_prep.cl) reads the fp32 [M][34816] `partials` this GEMM
// writes and emits bf16 x [M][17408]. Its two operands are 16 columns apart --
// `gflat = (k/16).32 + k%16`, `uflat = gflat + 16` -- and a subgroup's four
// 16-wide n-atoms sit at n0 + 64.sn + 16.b with n0 a multiple of 256, so
// (n0 + 64.sn + 16.b)/16 has the parity of b: **atom b = 2p is a gate block and
// atom b = 2p+1 is its up block**, both already in this subgroup's registers,
// one lane per column, with no cross-lane traffic and no SLM. The epilogue
// therefore runs pf_silu_mul's whole chain itself and stores bf16, and the fp32
// [2048][34816] intermediate is never written and never read.
//
// The x column of gate column `gflat` is (gflat/32).16 + gflat%16 = gflat/2 +
// lane (lane < 16), so a subgroup's two pairs land on 16 CONTIGUOUS bf16 each.
// The caller passes X = x + n0_slab/2 and carries `ldx` in the `ldc` slot; the
// slab base is a multiple of 1024 and hence of 32, which is what makes the
// parity above a property of the launch-local n0 as well as the global column.
#ifndef SILU_EPI
#define SILU_EPI 0
#endif
#ifndef RASTER
#define RASTER 0
#endif
#ifndef RASTER_G
#define RASTER_G 1
#endif
#if SILU_EPI && TRANSB
#error "pf_gemm: the SiLU epilogue belongs to the gate||up slab GEMM, whose B is [K][N]"
#endif
// C_BF16 1: C is bf16, rne_bf16 of each fp32 sum - a qkv||z, whose every reader (pf_gdn_front,
// pf_gated_head) rounds the fp32 partial to that word first; `C_base` carries the bf16 C and `ldc` its pitch in
// elements. Unlike S2(b) below, the bytes saved are the readers', not this epilogue's.
#ifndef C_BF16
#define C_BF16 0
#endif
#if C_BF16 && (SILU_EPI || TRANSB)
#error "pf_gemm: the bf16 C is the untransposed plain GEMM's"
#endif
// COL_SCALE 1 (Inkling's int8 linears): each fp32 sum times its column's scale before the store, the product the
// separate pass (pf_ink_scale) formed from the stored sum; `col_scale` is the scale of C's column 0.
#ifndef COL_SCALE
#define COL_SCALE 0
#endif
#if COL_SCALE && (SILU_EPI || TRANSB || C_BF16)
#error "pf_gemm: the column scale is the plain fp32 epilogue's"
#endif
// HC_FIN = the hidden width (Qwen3.8-Flash-Next's hyper-connection up-mix, 2560): q4_hc_up_fin (q4_hc.cl) in the
// epilogue. The up linear's slab (q4_hc_up_slab_i8 _P) lays its 4 x hidden columns so that slab column j holds stream
// (j % 64) / 16 of output column 16 (j / 64) + j % 16: a sub-group's four 16-wide atoms are the four streams of the
// same 16 columns, one lane a column, so the gate, the product with xn and the 4-stream mean run on the registers and
// the fp32 [M][4 x hidden] sums are never written. `C_base` carries x (bf16, offset by the slab's n0 / 4), `ldc` its
// pitch; `xn` bf16 [M][4][hidden], offset the same. The fin's arithmetic, in its order: bitwise.
#ifndef HC_FIN
#define HC_FIN 0
#endif
#if HC_FIN && (SILU_EPI || TRANSB || C_BF16 || COL_SCALE)
#error "pf_gemm: the up-mix's fin is the untransposed slab GEMM's own epilogue"
#endif
// HC_SIG 1 (with HC_FIN): the gate rf(sigmoid_t(rf(sum))) read from `sig`, a 65536-entry table over every bf16 input
// (sig[h] = rne(sigmoid_t(bf16f(h))): loader::q4_hc_sig_table, held word for word by probe_hc_fin to pf_hc_sig_table,
// the card's own): bitwise the inline form, one gather in place of the exp chain and the divide.
// SILU_SIG 1 (with SILU_EPI): the same for the SiLU, sig[h] = rne(silu_f32(bf16f(h))) - the table pf_silu_table
// below writes on the card itself (OpenCL's `exp` has no host copy; KernelCache::silu_table runs it once a device),
// the one every SiLU epilogue built with SILU_SIG reads (pf_int8.cl, pf_moe_q4gemm.cl, pf_moe_w4a8.cl): equal word
// for word to the inline chain at every non-NaN input (pf_prep_test).
#ifndef HC_SIG
#define HC_SIG 0
#endif
#if HC_SIG && !HC_FIN
#error "pf_gemm: the gate table is the up-mix fin's"
#endif
// FIN_F32 1 (with HC_FIN): the fin also stores its fp32 value (the 4-stream mean before its bf16 rounding) into `xf`,
// fp32 at pitch HC_FIN, offset as x is - one more argument, last. FIN_Q64 1 (with FIN_F32): and that value quantised a
// row and 64-column group (pf_moe_i8_quant's rule and layout from the fp32 value: tests/kernels/rotq_ref.h's
// quant_g64) into `gq` int8 at pitch HC_FIN and `gs` fp32 at pitch HC_FIN / 64, offset as x is, after xf - a
// work-group's four column sub-groups hold one group of each of its rows (pf_int8.cl's HC8_FIN forms, the same
// defines). x's bf16 rows are written as without them.
#ifndef FIN_F32
#define FIN_F32 0
#endif
#ifndef FIN_Q64
#define FIN_Q64 0
#endif
#if (FIN_F32 && (!HC_FIN || WG_M != 128)) || (FIN_Q64 && (!FIN_F32 || HC_FIN % 64 != 0))
#error "pf_gemm: FIN_F32 is the up-mix fin's at 128 rows a work-group, FIN_Q64 its fp32 rows' quantiser"
#endif
#if FIN_Q64
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#define FIN_ARGS , __global float* restrict xf, __global uchar* restrict gq, __global float* restrict gs
#elif FIN_F32
#define FIN_ARGS , __global float* restrict xf
#else
#define FIN_ARGS
#endif
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
#if SILU_SIG && !SILU_EPI
#error "pf_gemm: the SiLU table is the SiLU epilogue's"
#endif
//
// **The other linears store fp32.** The driver declares no 16-bit block write wider or taller than
// `..._16b_8r16x1c`, so a bf16 C tile needs exactly as MANY store messages as
// the fp32 one, and this epilogue is bound by
// the message count, not the bytes. The residual add in the store is pf_gemm_i8's alone (pf_int8.cl RESID_EPI).
#define SG 16
// WG_M 128 (the up-mix's _HCFIN builds, the hyper-connection down's _M128): 16 sub-groups a work-group, so two work-groups share a core and one's
// epilogue (the fin's four sigmoids an output) runs beside the other's DPAS; the same tiles a sub-group, the same chain.
// WG_M 64 (the hyper-connection down's _M64): 8 sub-groups, twice the work-groups of _M128 for a chunk of rows whose
// 128-row blocks leave cores idle (2048 rows: 16 of 32); the same tiles and chain, so the same sums.
#ifndef WG_M
#define WG_M 256
#endif
#if WG_M != 256 && ((WG_M != 128 && WG_M != 64) || TRANSB)
#error "pf_gemm: WG_M is 256, or 128 or 64 with B [K][N]"
#endif
#define WG_N 256
#define WG_K 32
// TAIL_ATOM T (WG_M 128 or 64, the plain fp32 form): the last column block's work-groups also take the 16 columns
// [N, N + 16) - a hyper-connection down's inject columns past its 256 down columns - in T more sub-groups, each WG_M / T
// of the tile's rows x the 16 columns, in the tile's k order and barriers. Every sum is the one the 16 columns get
// inside a 256-column tile (a DPAS output row and column depend only on their own A row and B column). The caller's
// ldb and ldc reach N + 16. Qwen4-35B-A3B's 4096 x 8192 x 256 on card 0 (qwen4exp_pf_kernels_test --bench-hc): 185 us
// without the columns; T 1 314, T 2 192 (the build), T 4 194; one more DPAS a k half in each of the 16 sub-groups
// instead spilled (256 GRF): 322.
#ifndef TAIL_ATOM
#define TAIL_ATOM 0
#endif
#if TAIL_ATOM && (WG_M == 256 || (WG_M / 32) % TAIL_ATOM != 0 || TRANSB || SILU_EPI || C_BF16 || HC_FIN || COL_SCALE)
#error "pf_gemm: the tail atom is the plain fp32 form's at WG_M 128 or 64"
#endif

#if SILU_EPI
// **Copied verbatim from pf_prep.cl**, which is the numerics contract: both
// bf16 RNE steps, plain `exp` (never `native_exp`), and silu kept as the LAST
// factor so everything before it stays bit-comparable with the host. The two
// files must be edited together -- pf_prep.cl's header already says that of
// prep.cl, and this is the same relationship one level out.
#include "bf16.h"
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }
#if SILU_SIG
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void pf_silu_table(__global ushort* restrict sig) {
  const uint h = get_global_id(0);
  sig[h] = rne_bf16(silu_f32(bf16f((ushort)h)));
}
#endif
#endif
#if C_BF16
#include "bf16.h"
#endif
#if HC_FIN
// **Copied verbatim from q4_hc.cl** (rf, exp_torch, sigmoid_t), the numerics contract of q4_hc_up_fin: edit together.
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
inline float exp_torch(float d) {
  const int q = convert_int_rte(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  const float qf = (float)q;
  float s = fma(qf, -0.693145751953125f, d);
  s = fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fma(u, s, 0.00139304355252534151077271f);
  u = fma(u, s, 0.00833336077630519866943359f);
  u = fma(u, s, 0.0416664853692054748535156f);
  u = fma(u, s, 0.166666671633720397949219f);
  u = fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  u = u * as_float((uint)((q >> 1) + 127) << 23);
  return u * as_float((uint)((q - (q >> 1)) + 127) << 23);
}
inline float sigmoid_t(float x) { return 1.0f / (1.0f + exp_torch(-x)); }
#if HC_SIG
// the gate table: grid (65536 / 256), WG 256
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void pf_hc_sig_table(__global ushort* restrict sig) {
  const uint h = get_global_id(0);
  sig[h] = rne_bf16(sigmoid_t(bf16f((ushort)h)));
}
#endif
#endif

// NORM_A = the hidden width (a hyper-connection's down GEMM, the plain fp32 form; or with HC_FIN its up-mix fin): A
// (or HC_FIN's xn) is H itself, bf16 [M][4][NORM_A], and each value is the grouped norm's xn as it is loaded -
// rne(f32(h) x rs[m][s] x nw[s x NORM_A + k]), the combine's arithmetic in its order (q4_hc.cl _RS writes rs, the
// row's rstd per stream, in place of xn) - so the combine writes no xn and nothing reads it: bitwise. `rs` fp32
// [M][4] and `nw` fp32 [4 x NORM_A] are the last two arguments.
#ifndef NORM_A
#define NORM_A 0
#endif
#if NORM_A && (TRANSB || SILU_EPI || C_BF16 || COL_SCALE || NORM_A % WG_K != 0 || (HC_FIN && HC_FIN != NORM_A))
#error "pf_gemm: the loaded norm is the hyper-connection down's or its fin's"
#endif
#if NORM_A
#define NORM_ARGS , __global const float* restrict rs, __global const float* restrict nw
#if !HC_FIN
#include "bf16.h"
#endif
// The down GEMM normalises each A value once: per k-tile, main sub-group (sm, sn) reads rows 32 sm + 8 sn .. + 7 of the
// tile (raw[c x 8 + r] = A[row r][k0 + 16 c + lane]), normalises them and stores them to SLM in three buffers
// [buf][32-row stripe][k half c][8-row group g][lane][8 rows], a tile ahead of its DPAS; every sub-group (the tail
// atom's too) feeds DPAS from its 32-row stripe in SLM (afrag[c x 32 + 8 g + i] = A[8 g + i][k0 + 16 c + lane]).
// The rstd and the weights are loaded a tile ahead.
// rv: lane l's row 8 g + l % 8 rstd at the k-tile's stream; w0 / w1 the norm weight at k0 + lane / k0 + 16 + lane
inline void an_write(__local ushort* p, uint g, const ushort* raw, float rv, float w0, float w1) {
  const uint l = get_sub_group_local_id();
#pragma unroll
  for (int c = 0; c < 2; ++c) {
    ushort8 v;
#pragma unroll
    for (int r = 0; r < 8; ++r)
      v[r] = rne_bf16(bf16f(raw[c * 8 + r]) * intel_sub_group_shuffle(rv, (uint)r) * (c ? w1 : w0));
    vstore8(v, 0, p + (((uint)c * 4u + g) * 16u + l) * 8u);
  }
}
// DPAS's A operand for k half ks, rows 8 a .. 8 a + 7 of the stripe at p (afrag's (ks x 32 + 8 a) octet)
inline short8 an_af(__local const ushort* p, int ks, int a) {
  return as_short8(vload8(0, p + (((uint)ks * 4u + (uint)a) * 16u + get_sub_group_local_id()) * 8u));
}
#define AN_STRIPE (2 * 4 * 16 * 8)   /* ushorts a 32-row stripe */
#else
#define NORM_ARGS
#endif

__attribute__((reqd_work_group_size(2 * WG_M + SG * TAIL_ATOM, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gemm(__global const ushort* restrict A_base,
                      __global const ushort* restrict B_base,
                      __global float* restrict C_base,
                      uint M, uint K, uint N, uint lda, uint ldb, uint ldc,
#if COL_SCALE
                      ulong strideA, ulong strideB, ulong strideC, __global const float* restrict col_scale) {
#elif SILU_SIG
                      ulong strideA, ulong strideB, ulong strideC, __global const ushort* restrict sig) {
#elif HC_FIN && HC_SIG
                      ulong strideA, ulong strideB, ulong strideC, __global const ushort* restrict xn,
                      __global const ushort* restrict sig NORM_ARGS FIN_ARGS) {
#elif HC_FIN
                      ulong strideA, ulong strideB, ulong strideC, __global const ushort* restrict xn NORM_ARGS
                      FIN_ARGS) {
#else
                      ulong strideA, ulong strideB, ulong strideC NORM_ARGS) {
#endif
#if RASTER
#if RASTER_G > 1
  // Grouped 2D raster: groups of RASTER_G row blocks walked M-fastest inside each group and N-outer, so a 32-WG wave
  // over a wide full-N launch holds RASTER_G row blocks x (32 / RASTER_G) column blocks inside L2 without slabs.
  const uint wid = get_group_id(0) + get_num_groups(0) * get_group_id(1);
  const uint nn = (uint)get_num_groups(1), nm = (uint)get_num_groups(0);
  const uint g0 = wid / ((uint)RASTER_G * nn) * (uint)RASTER_G;
  const uint gm = min((uint)RASTER_G, nm - g0);
  const uint t = wid - g0 * nn;
  const uint gx = g0 + t % gm;
  const uint gy = t / gm;
#else
  // The work-group order with the N axis fastest: the dispatch walks group ids x-first, so
  // consecutive work-groups take the same row block's column blocks (a 1024-column slab is 4
  // of them) and a wave of 32 holds 8 row blocks x 4 column blocks of the tile grid instead
  // of 16 x 2 - each A row block is read from memory once per slab, not once per wave.
  const uint wid = get_group_id(0) + get_num_groups(0) * get_group_id(1);
  const uint gx = wid / get_num_groups(1);   // M axis
  const uint gy = wid % get_num_groups(1);   // N axis
#endif
#else
  const uint gx = get_group_id(0);   // M axis: consecutive ids share a B column block
  const uint gy = get_group_id(1);   // N axis
#endif
  const ulong l = get_group_id(2);   // batch
  __global const ushort* restrict A = A_base + l * strideA;
  __global const ushort* restrict B = B_base + l * strideB;
#if SILU_EPI
  // `C_base` carries x (bf16) and `ldc` carries `ldx`; nothing writes fp32 here.
  __global ushort* restrict X = (__global ushort*)C_base + l * strideC;
  const uint ldx = ldc;
#elif C_BF16 || HC_FIN
  __global ushort* restrict C = (__global ushort*)C_base + l * strideC;
#else
  __global float* restrict C = C_base + l * strideC;
#endif
  const uint m0 = gx * WG_M;
  const uint n0 = gy * WG_N;
  const uint s = get_sub_group_id();   // 0..31
  const uint sm = s >> 2;              // 0..7: rows m0 + 32 sm .. +31
  const uint sn = s & 3u;              // 0..3: cols n0 + 64 sn .. +63

  // 2D block descriptors: (width bytes, height rows, pitch bytes).
  const int a_w = (int)(K * 2u), a_h = (int)M, a_p = (int)(lda * 2u);
#if TRANSB
  const int b_w = (int)(K * 2u), b_h = (int)N, b_p = (int)(ldb * 2u);   // [N][K] seen as [N][K/2] dwords
#else
  const int b_w = (int)(N * 2u), b_h = (int)K, b_p = (int)(ldb * 2u);   // [K][N]
#endif
#if SILU_EPI
  // The x window this LAUNCH owns: a slab's N interleaved columns are N/2 x
  // columns, so the descriptor is N bytes wide from X (which the caller already
  // offset to the slab's first x column) over a row pitch of ldx. Exactly the
  // arrangement the fp32 `c_w` below has -- a 1024-column window inside a
  // 34816-wide matrix -- one element size down.
  const int x_w = (int)(N * 2u), x_h = (int)M, x_p = (int)(ldx * 2u);
#elif C_BF16
  const int c_w = (int)(N * 2u), c_h = (int)M, c_p = (int)(ldc * 2u);
#elif HC_FIN
  // x: the launch's N / 4 columns; xn: its four streams, the last at 3 x hidden past the first
  const int c_w = (int)(N / 2u), c_h = (int)M, c_p = (int)(ldc * 2u);
  const int xn_w = (int)((3u * HC_FIN + N / 4u) * 2u), xn_p = (int)(4u * HC_FIN * 2u);
#else
  const int c_w = (int)(N * 4u), c_h = (int)M, c_p = (int)(ldc * 4u);
#endif
  const uint num_k_tiles = K / WG_K;
#if NORM_A && !HC_FIN
  __local ushort an[3 * (WG_M / 32) * AN_STRIPE];
#define AN_AT(t, stripe) (an + ((t) % 3u) * (WG_M / 32) * AN_STRIPE + (stripe) * AN_STRIPE)
#endif
#if TAIL_ATOM
  if (s >= 2u * WG_M / SG) {   // a tail sub-group: 32-row blocks j0 .. j0 + TJ - 1
#define TJ (WG_M / 32 / TAIL_ATOM)
    const uint j0 = (s - 2u * WG_M / SG) * TJ;
    const bool tail = n0 + WG_N == N;   // uniform
    const int bt_w = (int)((N + 16u) * 2u), ct_w = (int)((N + 16u) * 4u);
    float8 at[TJ][4];   // rows m0 + 32 (j0 + j) + 8 a
#pragma unroll
    for (int j = 0; j < TJ; ++j)
#pragma unroll
      for (int a = 0; a < 4; ++a) at[j][a] = (float8)(0.0f);
#if NORM_A
    barrier(CLK_LOCAL_MEM_FENCE);   // the main sub-groups' normalised tile 0 is in SLM
#endif
    for (uint t = 0; t < num_k_tiles; ++t) {
      const uint k0 = t * WG_K;
      intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
      if (tail) {
        uint bt[16];   // 32 k x the 16 columns, VNNI as bfrag
        intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void*)B, bt_w, b_h, b_p,
                                                             (int2)((int)N, (int)k0), bt);
        if (t + 2 < num_k_tiles && j0 == 0)
#pragma unroll
          for (int i = 0; i < 4; ++i)
            intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, bt_w, b_h, b_p,
                                                          (int2)((int)N, (int)((t + 2) * WG_K) + 8 * i));
#pragma unroll
        for (int j = 0; j < TJ; ++j) {
#if NORM_A
          __local const ushort* restrict ap = AN_AT(t, j0 + (uint)j);
#define AF_(ks, a) an_af(ap, ks, a)
#else
          ushort afrag[64];
          intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)A, a_w, a_h, a_p,
                                                     (int2)((int)k0, (int)(m0 + 32u * (j0 + (uint)j))), afrag);
#define AF_(ks, a) as_short8(vload8(0, afrag + (uint)((ks) * 32 + 8 * (a))))
#endif
#pragma unroll
          for (int ks = 0; ks < 2; ++ks) {
            const int8 bv = as_int8(vload8(0, bt + (uint)(8 * ks)));
#pragma unroll
            for (int a = 0; a < 4; ++a)
              at[j][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(AF_(ks, a), bv, at[j][a]);
#undef AF_
          }
        }
      }
      intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
    }
    if (tail)
#pragma unroll
      for (int j = 0; j < TJ; ++j)
#pragma unroll
        for (int a = 0; a < 4; ++a)
          intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)C, ct_w, c_h, c_p,
                                                     (int2)((int)N, (int)(m0 + 32u * (j0 + (uint)j) + 8u * (uint)a)),
                                                     (__private uint*)&at[j][a]);
    return;
#undef TJ
  }
#endif

  float8 acc[4][4];
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b) acc[a][b] = (float8)(0.0f);

  // --- prologue: prefetch k-tiles 0 and 1. A: subgroup s takes rows m0+8s..+7 of the
  // 256 x 32 tile. B (T0): 8 k-rows x 32 n per subgroup over the 32 x 256 tile.
  // B (T1): the tile is 256 n-rows x 32 k; subgroup s takes rows n0+8s..+7.
#pragma unroll
  for (int pf = 0; pf < 2; ++pf) {
    const int k_pf = pf * WG_K;
    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)A, a_w, a_h, a_p,
                                                  (int2)(k_pf, (int)(m0 + 8u * s)));
#if TRANSB
    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, b_w, b_h, b_p,
                                                  (int2)(k_pf, (int)(n0 + 8u * s)));
#else
    intel_sub_group_2d_block_prefetch_16b_8r16x2c(
        (__global void*)B, b_w, b_h, b_p,
        (int2)((int)(n0 + 32u * (s & 7u)), k_pf + (int)(8u * (s >> 3))));
#if WG_M == 128
    intel_sub_group_2d_block_prefetch_16b_8r16x2c(
        (__global void*)B, b_w, b_h, b_p,
        (int2)((int)(n0 + 32u * (s & 7u)), k_pf + 16 + (int)(8u * (s >> 3))));
#elif WG_M == 64
#pragma unroll
    for (int i = 1; i < 4; ++i)
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, b_w, b_h, b_p,
                                                    (int2)((int)(n0 + 32u * (s & 7u)), k_pf + 8 * i));
#endif
#endif
  }

#if NORM_A && !HC_FIN
  const uint ar = m0 + 32u * sm + 8u * sn;   // this sub-group's 8 rows of the tile to normalise
  const uint ln = get_sub_group_local_id();
  ushort raw[16];
  // tile 0 normalised before the loop, tile t + 1 in iteration t beside tile t's DPAS (three buffers: a buffer is
  // rewritten only after a split barrier its last readers arrived at after reading it)
  // the next tile's raw rows, rstd and weights are loaded an iteration ahead of their normalisation
  const float* restrict rrow = rs + (size_t)(ar + (ln & 7u)) * 4u;
  intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_w, a_h, a_p, (int2)(0, (int)ar), raw);
  an_write(AN_AT(0u, sm), sn, raw, rrow[0], nw[ln], nw[16u + ln]);
  float rvn = 0.0f, w0n = 0.0f, w1n = 0.0f;
  if (num_k_tiles > 1) {
    intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_w, a_h, a_p, (int2)(WG_K, (int)ar), raw);
    rvn = rrow[WG_K / NORM_A];
    w0n = nw[WG_K + ln];
    w1n = nw[WG_K + 16u + ln];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
  for (uint t = 0; t < num_k_tiles; ++t) {
    const uint k0 = t * WG_K;
#if NORM_A && !HC_FIN
    if (t + 1 < num_k_tiles) {
      const uint k2 = k0 + 2u * WG_K;
      an_write(AN_AT(t + 1u, sm), sn, raw, rvn, w0n, w1n);
      if (t + 2 < num_k_tiles) {
        intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)A, a_w, a_h, a_p, (int2)((int)k2, (int)ar), raw);
        rvn = rrow[k2 / NORM_A];
        w0n = nw[k2 + ln];
        w1n = nw[k2 + 16u + ln];
      }
    }
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
    __local const ushort* restrict ap = AN_AT(t, sm);
#else
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);

    // A: 32 m x 32 k, one message. afrag[c*32 + r] = A[m0+32sm+r][k0+16c+lane].
    ushort afrag[64];
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)A, a_w, a_h, a_p,
                                               (int2)((int)k0, (int)(m0 + 32u * sm)), afrag);
#endif

#if TRANSB
    // B: eight transposed dword loads, two per n-atom b. S0's build gate found
    // intel_sub_group_2d_block_read_transpose_32b_16r16x1c undeclared on this driver
    // (ocloc: "did you mean intel_sub_group_2d_block_read_transpose_32b_16r8x1c?" --
    // only the 8-dword-wide row is exposed); each n-atom's 16-dword fragment is instead
    // two 8-dword transposed loads, one per k half-tile ks -- exactly the split the dpas
    // loop below already reads by (same k order, same lane, so still bitwise-equality
    // candidate). bfrag[b][8ks + j] holds, for lane n = n0+64sn+16b+lane,
    // the pair (B[k0+16ks+2j][n], B[k0+16ks+2j+1][n]), even k low.
    uint bfrag[4][16];
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int ks = 0; ks < 2; ++ks)
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)B, b_w, b_h, b_p,
            (int2)((int)(k0 / 2u) + 8 * ks, (int)(n0 + 64u * sn + 16u * b)), bfrag[b] + 8 * ks);
#else
    // B: 32 k x 64 n, two VNNI-transform messages.
    // bfrag[h][c*16 + j] = (B[k0+2j+1][n0+64sn+32h+16c+lane] << 16) | B[k0+2j][...].
    uint bfrag[2][32];
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(
        (__global void*)B, b_w, b_h, b_p, (int2)((int)(n0 + 64u * sn), (int)k0), bfrag[0]);
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(
        (__global void*)B, b_w, b_h, b_p, (int2)((int)(n0 + 64u * sn + 32u), (int)k0), bfrag[1]);
#endif

    if (t + 2 < num_k_tiles) {   // prefetch k-tile t+2
      const int k_pf = (int)((t + 2) * WG_K);
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)A, a_w, a_h, a_p,
                                                    (int2)(k_pf, (int)(m0 + 8u * s)));
#if TRANSB
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, b_w, b_h, b_p,
                                                    (int2)(k_pf, (int)(n0 + 8u * s)));
#else
      intel_sub_group_2d_block_prefetch_16b_8r16x2c(
          (__global void*)B, b_w, b_h, b_p,
          (int2)((int)(n0 + 32u * (s & 7u)), k_pf + (int)(8u * (s >> 3))));
#if WG_M == 128
      intel_sub_group_2d_block_prefetch_16b_8r16x2c(
          (__global void*)B, b_w, b_h, b_p,
          (int2)((int)(n0 + 32u * (s & 7u)), k_pf + 16 + (int)(8u * (s >> 3))));
#elif WG_M == 64
#pragma unroll
      for (int i = 1; i < 4; ++i)
        intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)B, b_w, b_h, b_p,
                                                      (int2)((int)(n0 + 32u * (s & 7u)), k_pf + 8 * i));
#endif
#endif
    }

    // 32 dpas per k-tile, b-outer a-inner (four consecutive dpas share src1).
#pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      short8 af[4];
#pragma unroll
      for (int a = 0; a < 4; ++a)
#if NORM_A && !HC_FIN
        af[a] = an_af(ap, ks, a);
#else
        af[a] = as_short8(vload8(0, afrag + (uint)(ks * 32 + 8 * a)));
#endif
#pragma unroll
      for (int b = 0; b < 4; ++b) {
#if TRANSB
        const int8 bv = as_int8(vload8(0, bfrag[b] + (uint)(8 * ks)));
#else
        const int h = b >> 1, c = b & 1;
        const int8 bv = as_int8(vload8(0, bfrag[h] + (uint)(c * 16 + 8 * ks)));
#endif
#pragma unroll
        for (int a = 0; a < 4; ++a)
          acc[a][b] = intel_sub_group_bf16_bf16_matrix_mad_k16(af[a], bv, acc[a][b]);
      }
    }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }

#if SILU_EPI
  // epilogue: pf_silu_mul's chain over the two gate||up atom pairs this subgroup
  // already holds, then 16 contiguous bf16 per row. acc[a][b].sR is
  // C[m0+32sm+8a+R][n0+64sn+16b+lane], lane being the subgroup-local id -- the
  // 2D block write in the #else branch below states that mapping, and this
  // reads the same registers before storing them.
  // Eight stores per subgroup, 8 rows x 32 B each -- the SAME 2D block write
  // shape the fp32 epilogue uses, one element size down.
#if SILU_SIG
#define PF_SILU(g) sig[g]
#else
#define PF_SILU(g) rne_bf16(silu_f32(bf16f(g)))
#endif
#define PF_SILU_ROW(r)                                             \
  do {                                                             \
    const ushort g_b = rne_bf16(gv.s##r), u_b = rne_bf16(uv.s##r); \
    const ushort s_b = PF_SILU(g_b);                               \
    xv[r] = rne_bf16(bf16f(s_b) * bf16f(u_b));                     \
  } while (0)
#pragma unroll
  for (int a = 0; a < 4; ++a) {
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      const uint ng = n0 + 64u * sn + 32u * (uint)p;   // the GATE atom's column base
      ushort xv[8];
      PF_SILU_ROW(0); PF_SILU_ROW(1); PF_SILU_ROW(2); PF_SILU_ROW(3);
      PF_SILU_ROW(4); PF_SILU_ROW(5); PF_SILU_ROW(6); PF_SILU_ROW(7);
      intel_sub_group_2d_block_write_16b_8r16x1c(
          (__global void*)X, x_w, x_h, x_p,
          (int2)((int)(ng >> 1), (int)(m0 + 32u * sm + 8u * a)), xv);
    }
  }
#undef PF_SILU_ROW
#undef PF_SILU
#elif C_BF16
  // epilogue: the rounded sums of two adjacent atoms (32 columns) packed by two shuffles a row into lane l's
  // column pair (2l, 2l + 1), then one 32-bit block write, 8 rows x 64 B: 8 stores per subgroup, half the fp32
  // form's 16 (the store is bound by the message count, S2(b) below).
  const uint lane = get_sub_group_local_id();
#define PF_B16_ROW(r)                                                                                  \
  do {                                                                                                 \
    const uint v = (uint)rne_bf16(lo.s##r) | ((uint)rne_bf16(hi.s##r) << 16);                          \
    const uint y0 = intel_sub_group_shuffle(v, (2u * lane) & 15u);                                     \
    const uint y1 = intel_sub_group_shuffle(v, (2u * lane + 1u) & 15u);                                \
    cv[r] = lane < 8u ? (y0 & 0xFFFFu) | (y1 << 16) : (y0 >> 16) | (y1 & 0xFFFF0000u);                 \
  } while (0)
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int p = 0; p < 2; ++p) {
      const float8 lo = acc[a][2 * p], hi = acc[a][2 * p + 1];
      uint cv[8];
      PF_B16_ROW(0); PF_B16_ROW(1); PF_B16_ROW(2); PF_B16_ROW(3);
      PF_B16_ROW(4); PF_B16_ROW(5); PF_B16_ROW(6); PF_B16_ROW(7);
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, c_h, c_p,
          (int2)((int)((n0 + 64u * sn + 32u * (uint)p) >> 1), (int)(m0 + 32u * sm + 8u * a)), cv);
    }
#undef PF_B16_ROW
#elif HC_FIN
  // epilogue: acc[a][b].sR is stream b of x column c0 + lane, row m0 + 32 sm + 8 a + R
  const uint c0 = (n0 + 64u * sn) >> 2;
#if FIN_Q64
  float fq[4][8];   // the sub-group's 32 rows x 16 columns of the fin's fp32 value
#endif
#if NORM_A   // xn carries H: stream b's norm weight at column c0 + lane
  const uint ln = get_sub_group_local_id();
  float wn[4];
#pragma unroll
  for (int b = 0; b < 4; ++b) wn[b] = nw[(uint)b * NORM_A + c0 + ln];
  // lane l: row m0 + 32 sm + 8 a + l % 8's rstd at stream l / 8 (r01) and 2 + l / 8 (r23), all four a loaded at once
  float r01[4], r23[4];
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const size_t ri = (size_t)(m0 + 32u * sm + 8u * (uint)a + (ln & 7u)) * 4u + (ln >> 3);
    r01[a] = rs[ri];
    r23[a] = rs[ri + 2u];
  }
#endif
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    const int row = (int)(m0 + 32u * sm + 8u * (uint)a);
    ushort xv[4][8];
#pragma unroll
    for (int b = 0; b < 4; ++b)
      intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)xn, xn_w, c_h, xn_p,
                                                (int2)((int)((uint)b * HC_FIN + c0), row), xv[b]);
#if NORM_A
#pragma unroll
    for (int b = 0; b < 4; ++b)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        xv[b][r] = rne_bf16(bf16f(xv[b][r]) * intel_sub_group_shuffle(b < 2 ? r01[a] : r23[a], (uint)((b & 1) * 8 + r)) *
                            wn[b]);
#endif
    ushort ov[8];
#if FIN_F32
    float fv[8];
#endif
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      float p[4];
#pragma unroll
      for (int b = 0; b < 4; ++b)
#if HC_SIG
        p[b] = rf(bf16f(sig[rne_bf16(acc[a][b][r])]) * bf16f(xv[b][r]));
#else
        p[b] = rf(rf(sigmoid_t(rf(acc[a][b][r]))) * bf16f(xv[b][r]));
#endif
#if FIN_F32
      fv[r] = (((p[0] + p[1]) + p[2]) + p[3]) / 4.0f;
      ov[r] = rne_bf16(fv[r]);
#else
      ov[r] = rne_bf16((((p[0] + p[1]) + p[2]) + p[3]) / 4.0f);
#endif
    }
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)C, c_w, c_h, c_p, (int2)((int)c0, row), ov);
#if FIN_F32
    intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)xf, (int)N, c_h, 4 * HC_FIN, (int2)((int)c0, row),
                                               (__private uint*)fv);
#endif
#if FIN_Q64
#pragma unroll
    for (int r = 0; r < 8; ++r) fq[a][r] = fv[r];
#endif
  }
#if FIN_Q64
  // each row's max |f| over this sub-group's 16 columns (lanes 0-7 store a block's eight rows), then lane l takes
  // the sub-group's rows l and l + 16: the max over the four column sub-groups of the row's group, 127 / max
  __local float red[4][WG_M];
  const uint ql = get_sub_group_local_id();
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    float mine = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float mr = sub_group_reduce_max(fabs(fq[a][r]));
      mine = ql == (uint)r ? mr : mine;
    }
    if (ql < 8u) red[sn][32u * sm + 8u * (uint)a + ql] = mine;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float inv[2];
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    const uint rw = 32u * sm + ql + 16u * i;
    float gm = 0.0f;
#pragma unroll
    for (uint j = 0; j < 4; ++j) gm = fmax(gm, red[j][rw]);
    inv[i] = gm > 0.0f ? 127.0f / gm : 0.0f;
    if (sn == 0u && m0 + rw < M) gs[(size_t)(m0 + rw) * (HC_FIN / 64) + c0 / 64u] = gm / 127.0f;
  }
#pragma unroll
  for (int a = 0; a < 4; ++a) {
    uchar qv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r)
      qv[r] = (uchar)convert_char_sat_rte(fq[a][r] * intel_sub_group_shuffle(inv[(8 * a + r) / SG], (uint)((8 * a + r) % SG)));
    intel_sub_group_2d_block_write_8b_8r16x1c((__global void*)gq, (int)(N / 4u), c_h, HC_FIN,
                                              (int2)((int)c0, (int)(m0 + 32u * sm + 8u * (uint)a)), qv);
  }
#endif
#else
#if COL_SCALE
#pragma unroll
  for (int b = 0; b < 4; ++b) {
    const float cs = col_scale[n0 + 64u * sn + 16u * b + get_sub_group_local_id()];
#pragma unroll
    for (int a = 0; a < 4; ++a) acc[a][b] *= cs;
  }
#endif
  // epilogue: 16 stores per subgroup, 8 rows x 64 B each, no C read.
#pragma unroll
  for (int a = 0; a < 4; ++a)
#pragma unroll
    for (int b = 0; b < 4; ++b)
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, c_h, c_p,
          (int2)((int)(n0 + 64u * sn + 16u * b), (int)(m0 + 32u * sm + 8u * a)),
          (__private uint*)&acc[a][b]);
#endif
}
