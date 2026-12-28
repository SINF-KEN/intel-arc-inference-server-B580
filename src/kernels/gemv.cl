// gemv.cl - int4 (group 64, symmetric) weights x bf16 activations, M in [1,8].
// Weight-stationary: a subgroup owns 16 consecutive n and streams
// its K-range once; the M activation rows are re-read per k-group from L1/L2
// (16 lanes hit the same line: a broadcast load, no shuffles). Split-K: grid
// dim 1 is the slice s; slices write separate fp32 partials and the consumer
// (prep) sums them, so no atomics and bitwise-identical replays.
//
// Compile-time: M (tokens), K, N, S (split-K slices, S | K/64), LAYOUT (0 GPTQ
// native: w[K/8][N] u32 + scales[K/64][N] f16; 1 tiled: per (n_tile, g) 512 B
// nibbles [k_octet][n] then 32 B of f16 scales, contiguous along K; 4 int8 GPTQ
// native, the W8A16 export's dense linears: w[K/4][N] u32 - code k in byte k % 4
// of word k / 4, stored q + 128 - + the same scales, 16 words a k-group).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef M
#define M 1
#endif
#ifndef LAYOUT
#define LAYOUT 0
#endif
#ifndef GEMV_BLOCK2D
#define GEMV_BLOCK2D 0
#endif
#ifndef GEMV_DEQ_SHIFT
#define GEMV_DEQ_SHIFT 0
#endif
// GEMV_AHEAD A: a subgroup issues A k-groups' weight and scale loads before it computes the first of them, so A
// round trips are in flight instead of one. The arithmetic and its order are unchanged (bitwise the A = 1 form).
// For the narrow shapes whose few work-groups leave the device latency bound (a tensor parallel card's halves).
#ifndef GEMV_AHEAD
#define GEMV_AHEAD 1
#endif
// GEMV_KMAJOR 1 (layout 1 only): the 544 B tiles ordered [g][n_tile] instead of [n_tile][g]
// (common::tiles_k_major, one repack at load), so at each k-group the launch's sub-groups read neighbouring tiles
// rather than each walking its own slab of K, which reads faster. Same
// loads, same arithmetic and order: bitwise the [n_tile][g] build.
#ifndef GEMV_KMAJOR
#define GEMV_KMAJOR 0
#endif
#if GEMV_KMAJOR && LAYOUT != 1
#error "gemv: GEMV_KMAJOR is layout 1 only"
#endif
// GEMV_KSL (a tensor parallel card's qkv||z): KSL sub-groups split each 16-column tile's k-groups of the slice
// inside the work-group - sub-group q takes groups q, q + KSL, q + 2 KSL, ... of the slice, so the tile's sub-groups read
// one contiguous run together - and SLM's fixed pairwise tree (gemv_bf16.cl's, prep.cl's: strides KSL/2 .. 1) folds them
// into the slice's one partial. The grid (N / 64, S) and the output are unchanged; the work-group is 64 x KSL work-items
// and the launch KSL x the sub-groups. The sum's order is not the unsplit chain's (judged, not bitwise).
#ifndef GEMV_KSL
#define GEMV_KSL 1
#endif
// GEMV_KSL_ORDER 1 (with GEMV_KSL): the K split kept bitwise - each sub-group stores its k-groups' terms (the group's
// fp32 sum and its scale) to SLM, and the tile's first sub-group adds them in k-group order, the unsplit chain's
// acc += sum x scale. A latency-bound shape's chains are KSL x shorter on KSL x the sub-groups, the sum unchanged.
#ifndef GEMV_KSL_ORDER
#define GEMV_KSL_ORDER 0
#endif
// GEMV_XBCAST 1: each lane loads 4 of a k-group's 64 activations of a row (one message a row, beside the weights) and
// converts them, and the dot takes each activation from its lane by sub_group_broadcast (a scalar region operand) -
// instead of every lane reading all 64 as uniform loads and converting each one in a scalar instruction (2 a value,
// ~128 of a k-group's ~410). The same fp32 values in the same order: bitwise the 0 form.
#ifndef GEMV_XBCAST
#define GEMV_XBCAST 0
#endif
// GEMV_FQ4 (Muse Glimmer 1.5, loader/muse15_layout.h): the layout-0 words hold the release's unsigned codes q, `scales`
// the f16 s and `foffs` the f16 o [K/256][N] (w = (q + o) * s per group of 256 k); each weight is bf16((q + o) x s)
// made in registers - Fq4Packed::bf16_at's arithmetic, the trained bf16 weight - and a group's sum is the product.
#ifndef GEMV_FQ4
#define GEMV_FQ4 0
#endif
// FQ4_SIGNED 1 (with GEMV_FQ4): codes are stored pre-flipped (q ^ 8, two's complement s4) for zero-xor W4A8 DPAS.
#ifndef FQ4_SIGNED
#define FQ4_SIGNED 0
#endif
// GEMV_NCOL 2 (layout 0, M=1..8, GEMV_KSL 1): each sub-group owns two 16-column tiles (SG_PER_WG 2 -> still 64
// columns per work-group, grid unchanged), sharing each 64-k group's activation loads/conversions and interleaving
// two independent FMA chains per lane. Bitwise the GEMV_NCOL 1 form.
#ifndef GEMV_NCOL
#define GEMV_NCOL 1
#endif
#if GEMV_NCOL != 1 && GEMV_NCOL != 2
#error "gemv: GEMV_NCOL must be 1 or 2"
#endif
#if GEMV_NCOL > 1 && (LAYOUT != 0 || GEMV_KSL > 1 || GEMV_TP_SEND || TP_FOLD_SEND)
#error "gemv: GEMV_NCOL > 1 is layout 0 with one sub-group a tile"
#endif
#if GEMV_FQ4 && (LAYOUT != 0 || GEMV_KSL > 1 || GEMV_TP_SEND || TP_FOLD_SEND)
#error "gemv: GEMV_FQ4 is layout 0 with one sub-group a tile"
#endif
#if GEMV_FQ4 && K % 256 != 0
#error "gemv: GEMV_FQ4 wants whole 256-k groups"
#endif
#if GEMV_KSL_ORDER && GEMV_KSL < 2
#error "gemv: GEMV_KSL_ORDER splits K over GEMV_KSL > 1 sub-groups"
#endif
#if GEMV_BLOCK2D
#if LAYOUT != 0
#error "gemv: GEMV_BLOCK2D is layout 0 only"
#endif
#if GEMV_BLOCK2D != 8
#error "gemv: GEMV_BLOCK2D must be 8 (one 64-K group)"
#endif
#endif
#define SG 16
#if GEMV_NCOL > 1
#define SG_PER_WG (4 / GEMV_NCOL)
#define WG_N (SG * SG_PER_WG * GEMV_NCOL)
#define WG_ITEMS (SG * SG_PER_WG)
#else
#define SG_PER_WG 4
#define WG_N (SG * SG_PER_WG)
#endif
#define GROUP 64
#define G (K / GROUP)
#define G_PER_S (G / S)
#define TILE_U32 136   /* 128 u32 of nibbles + 8 u32 of scales = 544 B */
#if LAYOUT == 4
#define WPG 16   /* a k-group's words of a column: 4 int8 codes a word */
#if GEMV_BLOCK2D || GEMV_DEQ_SHIFT || GEMV_KMAJOR
#error "gemv LAYOUT 4: the plain int8 read (no 2D read, nibble shift or k-major tiles)"
#endif
#else
#define WPG 8
#endif
// The host's require on N (capture.cc), here too: a binary built at any other shape would leave columns or k-groups
// unread.
#if N % WG_N != 0
#error "gemv: N must be a multiple of 64 (one work-group's columns)"
#endif
#if K % GROUP != 0 || G % S != 0
#error "gemv: K must be whole 64-row groups and S must divide K / 64"
#endif
#if G_PER_S % GEMV_AHEAD != 0
#error "gemv: GEMV_AHEAD must divide the k-groups of a slice"
#endif
#if (GEMV_KSL & (GEMV_KSL - 1)) != 0 || G_PER_S % (GEMV_KSL * GEMV_AHEAD) != 0
#error "gemv: GEMV_KSL must be a power of two (the tree) and KSL x GEMV_AHEAD must divide the k-groups of a slice"
#endif
#if GEMV_KSL > 1
#define G_FIRST(g0) ((g0) + q)
#define G_STRIDE (GEMV_AHEAD * GEMV_KSL)
#define G_AT(ga, a) ((ga) + (a) * GEMV_KSL)
#else
#define G_FIRST(g0) g0
#define G_STRIDE GEMV_AHEAD
#define G_AT(ga, a) ga + a
#endif
// GEMV_TP_SEND (Qwen3.8-Flash-Next tp decode's out_proj / o_proj): tp.cl's tp_send folded into the linear -
// each work-group is one chunk of the crossing per row (its 64 columns of slice s: chunk s x N / 64 + group x, row m)
// and writes its partial both to `out` and to the peer's landing (tp_wire.h's layout at [S][M][N]), then the stamp
// lines and the flags, as tp_send does. tp.cl's tp_sum under TP_WIRE_COLS 64 waits for these chunks. The arithmetic
// is unchanged; every other binary leaves it unset.
#ifndef GEMV_TP_SEND
#define GEMV_TP_SEND 0
#endif
#if GEMV_TP_SEND
#if GEMV_KSL > 1
#error "gemv GEMV_TP_SEND: one sub-group a tile (GEMV_KSL 1)"
#endif
#ifndef TP_MROWS   // the landing's rows: 8, or 16 for the 16-row verify list's own landing
#define TP_MROWS 8
#endif
#if M > TP_MROWS
#error "gemv GEMV_TP_SEND: M <= TP_MROWS (the landing's rows)"
#endif
#define DATA_WORDS (S * TP_MROWS * N)
#define J_CHUNKS ((N / WG_N) * S * TP_MROWS)
#include "tp_wire.h"
#endif
// TP_FOLD_SEND (Qwen3.8 tp's out_proj / o_proj / down at the folded crossing): tp.cl's folded tp_send as this
// linear's tail (tp_fold_send.h - the last work-group under a chunk sums its slices and sends it); the arithmetic is
// unchanged; every other binary leaves it unset.
#ifndef TP_FOLD_SEND
#define TP_FOLD_SEND 0
#endif
#if TP_FOLD_SEND
#if GEMV_TP_SEND
#error "gemv: GEMV_TP_SEND or TP_FOLD_SEND"
#endif
#if GEMV_KSL > 1
#error "gemv TP_FOLD_SEND: one sub-group a tile (GEMV_KSL 1)"
#endif
#define WG_COLS WG_N
#include "tp_fold_send.h"
#endif

inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

// 8 nibbles of one u32 word times 8 consecutive activations.
// Each weight is an exact int in [-8, 7] (4 bits) and each activation is bf16 (8 bits), so
// the product is exact in fp32 and fma(f, x, a) is bitwise identical to a += f * x.
inline float dot8(uint word, ushort8 xv) {
#if GEMV_DEQ_SHIFT
  const uint u = word ^ 0x88888888u;
  float a = 0.f;
  a = fma((float)(((int)(u << 28)) >> 28), bf16f(xv.s0), a);
  a = fma((float)(((int)(u << 24)) >> 28), bf16f(xv.s1), a);
  a = fma((float)(((int)(u << 20)) >> 28), bf16f(xv.s2), a);
  a = fma((float)(((int)(u << 16)) >> 28), bf16f(xv.s3), a);
  a = fma((float)(((int)(u << 12)) >> 28), bf16f(xv.s4), a);
  a = fma((float)(((int)(u <<  8)) >> 28), bf16f(xv.s5), a);
  a = fma((float)(((int)(u <<  4)) >> 28), bf16f(xv.s6), a);
  a = fma((float)(((int)(u      )) >> 28), bf16f(xv.s7), a);
  return a;
#else
  float a = 0.f;
  a = fma((float)((int)((word      ) & 0xFu) - 8), bf16f(xv.s0), a);
  a = fma((float)((int)((word >>  4) & 0xFu) - 8), bf16f(xv.s1), a);
  a = fma((float)((int)((word >>  8) & 0xFu) - 8), bf16f(xv.s2), a);
  a = fma((float)((int)((word >> 12) & 0xFu) - 8), bf16f(xv.s3), a);
  a = fma((float)((int)((word >> 16) & 0xFu) - 8), bf16f(xv.s4), a);
  a = fma((float)((int)((word >> 20) & 0xFu) - 8), bf16f(xv.s5), a);
  a = fma((float)((int)((word >> 24) & 0xFu) - 8), bf16f(xv.s6), a);
  a = fma((float)((int)((word >> 28) & 0xFu) - 8), bf16f(xv.s7), a);
  return a;
#endif
}

#if GEMV_FQ4
// The weight of code q: bf16((q + o) x s), round to nearest even by the hardware fp32 -> bf16 convert (one
// instruction, the same word for every finite value; pf_int8.cl's I8_CVT), as fp32. (bf16.h's add-and-mask: 8-11 %
// slower at every Muse shape, muse_gemv_test - the form is ALU bound.)
inline float fq4w(uint q, float o, float s) {
  return as_float((uint)intel_convert_bfloat16_as_ushort(((float)q + o) * s) << 16);
}
inline float dot8_ex(uint word, ushort8 xv, float o, float s) {
#if FQ4_SIGNED
  word ^= 0x88888888u;
#endif
  float a = 0.f;
  a += fq4w((word      ) & 0xFu, o, s) * bf16f(xv.s0);
  a += fq4w((word >>  4) & 0xFu, o, s) * bf16f(xv.s1);
  a += fq4w((word >>  8) & 0xFu, o, s) * bf16f(xv.s2);
  a += fq4w((word >> 12) & 0xFu, o, s) * bf16f(xv.s3);
  a += fq4w((word >> 16) & 0xFu, o, s) * bf16f(xv.s4);
  a += fq4w((word >> 20) & 0xFu, o, s) * bf16f(xv.s5);
  a += fq4w((word >> 24) & 0xFu, o, s) * bf16f(xv.s6);
  a += fq4w((word >> 28) & 0xFu, o, s) * bf16f(xv.s7);
  return a;
}
#endif
#if LAYOUT == 4
// 4 int8 codes of one u32 word times 4 consecutive activations: signext8(q ^ 0x80) == q - 128 for every byte q, the
// products added in k order from 0 (dot8's chain at 4 a word).
inline float dot4_i8(uint word, ushort4 xv) {
  const uint u = word ^ 0x80808080u;
  float a = 0.f;
  a += (float)(((int)(u << 24)) >> 24) * bf16f(xv.s0);
  a += (float)(((int)(u << 16)) >> 24) * bf16f(xv.s1);
  a += (float)(((int)(u <<  8)) >> 24) * bf16f(xv.s2);
  a += (float)(((int)(u      )) >> 24) * bf16f(xv.s3);
  return a;
}
#if GEMV_XBCAST
// dot4_i8 with the activations from the lanes: activation 4 j + i of the k-group is component i of lane j's xf.
inline float dot4_i8_xb(uint word, const float* xf, const int j) {
  const uint u = word ^ 0x80808080u;
  float a = 0.f;
  a += (float)(((int)(u << 24)) >> 24) * sub_group_broadcast(xf[0], j);
  a += (float)(((int)(u << 16)) >> 24) * sub_group_broadcast(xf[1], j);
  a += (float)(((int)(u <<  8)) >> 24) * sub_group_broadcast(xf[2], j);
  a += (float)(((int)(u      )) >> 24) * sub_group_broadcast(xf[3], j);
  return a;
}
#endif
#endif

#if GEMV_XBCAST
// dot8's arithmetic with the activations from the lanes: activation 8 j + i of the k-group is component i % 4 of lane
// 2 j + i / 4's xf.
#define XB(i) sub_group_broadcast(xf[(i) & 3], 2 * j + (i) / 4)
#if GEMV_FQ4
inline float dot8_xb(uint word, const float* xf, const int j, float o, float s) {
#if FQ4_SIGNED
  word ^= 0x88888888u;
#endif
  float a = 0.f;
  a += fq4w((word      ) & 0xFu, o, s) * XB(0);
  a += fq4w((word >>  4) & 0xFu, o, s) * XB(1);
  a += fq4w((word >>  8) & 0xFu, o, s) * XB(2);
  a += fq4w((word >> 12) & 0xFu, o, s) * XB(3);
  a += fq4w((word >> 16) & 0xFu, o, s) * XB(4);
  a += fq4w((word >> 20) & 0xFu, o, s) * XB(5);
  a += fq4w((word >> 24) & 0xFu, o, s) * XB(6);
  a += fq4w((word >> 28) & 0xFu, o, s) * XB(7);
  return a;
}
#else
inline float dot8_xb(uint word, const float* xf, const int j) {
#if GEMV_DEQ_SHIFT
  const uint u = word ^ 0x88888888u;
  float a = 0.f;
  a = fma((float)(((int)(u << 28)) >> 28), XB(0), a);
  a = fma((float)(((int)(u << 24)) >> 28), XB(1), a);
  a = fma((float)(((int)(u << 20)) >> 28), XB(2), a);
  a = fma((float)(((int)(u << 16)) >> 28), XB(3), a);
  a = fma((float)(((int)(u << 12)) >> 28), XB(4), a);
  a = fma((float)(((int)(u <<  8)) >> 28), XB(5), a);
  a = fma((float)(((int)(u <<  4)) >> 28), XB(6), a);
  a = fma((float)(((int)(u      )) >> 28), XB(7), a);
  return a;
#else
  float a = 0.f;
  a = fma((float)((int)((word      ) & 0xFu) - 8), XB(0), a);
  a = fma((float)((int)((word >>  4) & 0xFu) - 8), XB(1), a);
  a = fma((float)((int)((word >>  8) & 0xFu) - 8), XB(2), a);
  a = fma((float)((int)((word >> 12) & 0xFu) - 8), XB(3), a);
  a = fma((float)((int)((word >> 16) & 0xFu) - 8), XB(4), a);
  a = fma((float)((int)((word >> 20) & 0xFu) - 8), XB(5), a);
  a = fma((float)((int)((word >> 24) & 0xFu) - 8), XB(6), a);
  a = fma((float)((int)((word >> 28) & 0xFu) - 8), XB(7), a);
  return a;
#endif
}
#endif
#undef XB
#endif

__attribute__((intel_reqd_sub_group_size(SG)))
#if GEMV_NCOL > 1
#if GEMV_KSL > 1
__attribute__((reqd_work_group_size(WG_ITEMS * GEMV_KSL, 1, 1)))
#else
__attribute__((reqd_work_group_size(WG_ITEMS, 1, 1)))
#endif
#else
#if GEMV_KSL > 1
__attribute__((reqd_work_group_size(WG_N * GEMV_KSL, 1, 1)))
#else
__attribute__((reqd_work_group_size(WG_N, 1, 1)))
#endif
#endif
__kernel void gemv(__global const uint* restrict w,
                   __global const half* restrict scales,
#if GEMV_FQ4
                   __global const half* restrict foffs,
#endif
                   __global const ushort* restrict x,
                   __global float* restrict out
#if GEMV_TP_SEND
                   , __global uint* land, __global uint* ctr
#endif
#if TP_FOLD_SEND
                   , __global uint* land, __global uint* ctr, __global float* own
#endif
                   ) {
  const uint lane = get_sub_group_local_id();
#if GEMV_FQ4 || GEMV_NCOL > 1
  const uint n_tile = (get_group_id(0) * SG_PER_WG + get_sub_group_id()) * GEMV_NCOL;
  const uint n = n_tile * SG + lane;
  const uint s = get_group_id(1);
  const uint g0 = s * G_PER_S;
  const uint g1 = g0 + G_PER_S;

  float acc[GEMV_NCOL][M];
  for (int c = 0; c < GEMV_NCOL; ++c)
    for (int m = 0; m < M; ++m) acc[c][m] = 0.f;

  for (uint ga = G_FIRST(g0); ga < g1; ga += G_STRIDE) {
    uint wva[GEMV_AHEAD][GEMV_NCOL][8];
    float scalea[GEMV_AHEAD][GEMV_NCOL];
#if GEMV_FQ4
    float offa[GEMV_AHEAD][GEMV_NCOL];
#endif
#if GEMV_XBCAST
    ushort4 xua[GEMV_AHEAD][M];
#endif
    __attribute__((opencl_unroll_hint)) for (uint a = 0; a < GEMV_AHEAD; ++a) {
      const uint g = G_AT(ga, a);
      __attribute__((opencl_unroll_hint)) for (uint c = 0; c < GEMV_NCOL; ++c) {
        __private uint* wv = wva[a][c];
        const uint nt = n_tile + c;
        const uint nc = n + c * SG;
#if GEMV_BLOCK2D
        intel_sub_group_2d_block_read_32b_8r16x1c(
            (__global void*)(__global uint*)w, (int)(N * 4u), (int)(K / 8u), (int)(N * 4u),
            (int2)((int)(nt * SG), (int)(g * 8u)), wv);
#else
        __global const uint* wp = w + (size_t)(g * 8) * N + nc;
        for (int j = 0; j < 8; ++j) wv[j] = wp[(size_t)j * N];
#endif
#if GEMV_FQ4
        scalea[a][c] = (float)scales[(size_t)(g >> 2) * N + nc];
        offa[a][c] = (float)foffs[(size_t)(g >> 2) * N + nc];
#else
        scalea[a][c] = (float)scales[(size_t)g * N + nc];
#endif
      }
#if GEMV_XBCAST
      for (int m = 0; m < M; ++m) xua[a][m] = vload4(lane, x + (size_t)m * K + g * GROUP);
#endif
    }
    __attribute__((opencl_unroll_hint)) for (uint a = 0; a < GEMV_AHEAD; ++a) {
      const uint g = G_AT(ga, a);
      float gacc[GEMV_NCOL][M];
      for (int c = 0; c < GEMV_NCOL; ++c)
        for (int m = 0; m < M; ++m) gacc[c][m] = 0.f;
#if GEMV_XBCAST
      float xfa[M][4];
      for (int m = 0; m < M; ++m) {
        xfa[m][0] = bf16f(xua[a][m].s0); xfa[m][1] = bf16f(xua[a][m].s1);
        xfa[m][2] = bf16f(xua[a][m].s2); xfa[m][3] = bf16f(xua[a][m].s3);
      }
      __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; ++j)
        for (int m = 0; m < M; ++m)
          __attribute__((opencl_unroll_hint)) for (int c = 0; c < GEMV_NCOL; ++c)
#if GEMV_FQ4
            gacc[c][m] += dot8_xb(wva[a][c][j], xfa[m], j, offa[a][c], scalea[a][c]);
#else
            gacc[c][m] += dot8_xb(wva[a][c][j], xfa[m], j);
#endif
#else
      for (int j = 0; j < 8; ++j) {
        for (int m = 0; m < M; ++m) {
          ushort8 xv = vload8(0, x + (size_t)m * K + g * GROUP + j * 8);
          __attribute__((opencl_unroll_hint)) for (int c = 0; c < GEMV_NCOL; ++c)
#if GEMV_FQ4
            gacc[c][m] += dot8_ex(wva[a][c][j], xv, offa[a][c], scalea[a][c]);
#else
            gacc[c][m] += dot8(wva[a][c][j], xv);
#endif
        }
      }
#endif
#if GEMV_FQ4
      for (int c = 0; c < GEMV_NCOL; ++c)
        for (int m = 0; m < M; ++m) acc[c][m] += gacc[c][m];
#else
      for (int c = 0; c < GEMV_NCOL; ++c)
        for (int m = 0; m < M; ++m) acc[c][m] += gacc[c][m] * scalea[a][c];
#endif
    }
  }
  for (int c = 0; c < GEMV_NCOL; ++c)
    for (int m = 0; m < M; ++m) out[((size_t)s * M + m) * N + n + c * SG] = acc[c][m];
#else
#if GEMV_KSL_ORDER
  // [k-group of the slice][column tile][m][lane]: each group's fp32 sum, and its scale, for the ordered chain.
  __local float term[G_PER_S][SG_PER_WG][M][SG];
  __local float term_scale[G_PER_S][SG_PER_WG][SG];
#endif
#ifdef GEMV_SLICE_FIRST
  // Adjacent subgroups walk adjacent K slices of the same output tile.
  // The destination still indexes the original slice, so its fold is unchanged.
  const uint linear = (get_group_id(1) * (N / WG_N) + get_group_id(0)) * SG_PER_WG + get_sub_group_id();
  const uint n_tile = linear / S;
  const uint s = linear % S;
#else
  const uint s = get_group_id(1);
#if GEMV_KSL > 1
#if !GEMV_KSL_ORDER
  // [sub-group][m][lane]: each K slice's fp32 partial of its column, for the tree.
  __local float red[SG_PER_WG * GEMV_KSL][M][SG];
#endif
  const uint sg = get_sub_group_id();
  const uint q = sg / SG_PER_WG;   // the K slice; the column tile is sg % SG_PER_WG
  const uint n_tile = get_group_id(0) * SG_PER_WG + sg % SG_PER_WG;
#else
  const uint n_tile = get_group_id(0) * SG_PER_WG + get_sub_group_id();
#endif
#endif
  const uint n = n_tile * SG + lane;
  const uint g0 = s * G_PER_S;
  const uint g1 = g0 + G_PER_S;

  float acc[M];
  for (int m = 0; m < M; ++m) acc[m] = 0.f;

  for (uint ga = G_FIRST(g0); ga < g1; ga += G_STRIDE) {
    uint wva[GEMV_AHEAD][WPG];
    float scalea[GEMV_AHEAD];
#if GEMV_XBCAST
    ushort4 xua[GEMV_AHEAD][M];
#endif
    __attribute__((opencl_unroll_hint)) for (uint a = 0; a < GEMV_AHEAD; ++a) {
      const uint g = G_AT(ga, a);
      __private uint* wv = wva[a];
#if LAYOUT == 0
#if GEMV_BLOCK2D
      // One message reads this subgroup's 16 columns across the eight u32 rows
      // of a 64-K group from the GPTQ-native [K/8][N] surface.
      intel_sub_group_2d_block_read_32b_8r16x1c(
          (__global void*)(__global uint*)w, (int)(N * 4u), (int)(K / 8u), (int)(N * 4u),
          (int2)((int)(n_tile * SG), (int)(g * 8u)), wv);
#else
      __global const uint* wp = w + (size_t)(g * 8) * N + n;
      for (int j = 0; j < 8; ++j) wv[j] = wp[(size_t)j * N];
#endif
      scalea[a] = (float)scales[(size_t)g * N + n];
#elif LAYOUT == 4
      __global const uint* wp = w + (size_t)(g * 16) * N + n;
      for (int j = 0; j < 16; ++j) wv[j] = wp[(size_t)j * N];
      scalea[a] = (float)scales[(size_t)g * N + n];
#else
#if GEMV_KMAJOR
      __global const uint* tile = w + ((size_t)g * (N / SG) + n_tile) * TILE_U32;
#else
      __global const uint* tile = w + ((size_t)n_tile * G + g) * TILE_U32;
#endif
      uint8 blk = intel_sub_group_block_read8(tile);
      wv[0] = blk.s0; wv[1] = blk.s1; wv[2] = blk.s2; wv[3] = blk.s3;
      wv[4] = blk.s4; wv[5] = blk.s5; wv[6] = blk.s6; wv[7] = blk.s7;
      ushort sh = intel_sub_group_block_read_us((__global const ushort*)(tile + 128));
      scalea[a] = (float)as_half(sh);
#endif
#if GEMV_XBCAST
      for (int m = 0; m < M; ++m) xua[a][m] = vload4(lane, x + (size_t)m * K + g * GROUP);
#endif
    }
    __attribute__((opencl_unroll_hint)) for (uint a = 0; a < GEMV_AHEAD; ++a) {
      const uint g = G_AT(ga, a);
      const __private uint* wv = wva[a];
      const float scale = scalea[a];
      float gacc[M];
      for (int m = 0; m < M; ++m) gacc[m] = 0.f;
#if GEMV_XBCAST
      float xfa[M][4];
      for (int m = 0; m < M; ++m) {
        xfa[m][0] = bf16f(xua[a][m].s0); xfa[m][1] = bf16f(xua[a][m].s1);
        xfa[m][2] = bf16f(xua[a][m].s2); xfa[m][3] = bf16f(xua[a][m].s3);
      }
#if LAYOUT == 4
      __attribute__((opencl_unroll_hint)) for (int j = 0; j < 16; ++j)
        for (int m = 0; m < M; ++m) gacc[m] += dot4_i8_xb(wv[j], xfa[m], j);
#else
      __attribute__((opencl_unroll_hint)) for (int j = 0; j < 8; ++j)
        for (int m = 0; m < M; ++m) gacc[m] += dot8_xb(wv[j], xfa[m], j);
#endif
#elif LAYOUT == 4
      for (int j = 0; j < 16; ++j) {
        for (int m = 0; m < M; ++m) {
          ushort4 xv = vload4(0, x + (size_t)m * K + g * GROUP + j * 4);
          gacc[m] += dot4_i8(wv[j], xv);
        }
      }
#else
      for (int j = 0; j < 8; ++j) {
        for (int m = 0; m < M; ++m) {
          ushort8 xv = vload8(0, x + (size_t)m * K + g * GROUP + j * 8);
          gacc[m] += dot8(wv[j], xv);
        }
      }
#endif
#if GEMV_KSL_ORDER
      for (int m = 0; m < M; ++m) term[g - g0][sg % SG_PER_WG][m][lane] = gacc[m];
      term_scale[g - g0][sg % SG_PER_WG][lane] = scale;
#else
      for (int m = 0; m < M; ++m) acc[m] += gacc[m] * scale;
#endif
    }
  }
#if GEMV_KSL_ORDER
  barrier(CLK_LOCAL_MEM_FENCE);
  if (q == 0)
    for (uint gi = 0; gi < G_PER_S; ++gi) {
      const float scale = term_scale[gi][sg][lane];
      for (int m = 0; m < M; ++m) acc[m] += term[gi][sg][m][lane] * scale;
    }
#endif

#if GEMV_TP_SEND
  // tp_send for the chunks (c, m), m < M: the call numbers, each row's 64 words here and in the peer's landing, the
  // stamp lines, the flags.
  const uint lid = get_local_id(0);
  const uint c = s * (N / WG_N) + get_group_id(0);
  __local uint s_n[M];
  if (lid == 0)
    for (uint m = 0; m < M; ++m) s_n[m] = tp_next(ctr, c, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int m = 0; m < M; ++m) {
    const size_t e = ((size_t)s * M + m) * N + n;
    out[e] = acc[m];
    land[(s_n[m] & 1u) * DATA_WORDS + e] = as_uint(acc[m]);
  }
  for (uint i = lid; i < M * TP_TRAILER_STRIDE; i += WG_N) {
    const uint m = i / TP_TRAILER_STRIDE;
    const uint t = s_n[m];
    land[TRAILER(t & 1u, c * TP_MROWS + m) + i % TP_TRAILER_STRIDE] = t;
  }
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    for (uint m = 0; m < M; ++m) {
      const uint t = s_n[m];
      *(volatile __global uint*)(land + FLAG(t & 1u, c * TP_MROWS + m)) = t;
    }
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  }
#elif GEMV_KSL_ORDER
  if (q == 0)
    for (int m = 0; m < M; ++m) out[((size_t)s * M + m) * N + n] = acc[m];
#elif GEMV_KSL > 1
  for (int m = 0; m < M; ++m) red[sg][m][lane] = acc[m];
  barrier(CLK_LOCAL_MEM_FENCE);
  // The fixed tree: slice q < stride adds slice q + stride of the same column tile (SG_PER_WG sub-groups apart).
  for (uint stride = GEMV_KSL / 2; stride > 0; stride >>= 1) {
    if (q < stride)
      for (int m = 0; m < M; ++m) red[sg][m][lane] += red[sg + stride * SG_PER_WG][m][lane];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (q == 0)
    for (int m = 0; m < M; ++m) out[((size_t)s * M + m) * N + n] = red[sg][m][lane];
#else
  for (int m = 0; m < M; ++m) out[((size_t)s * M + m) * N + n] = acc[m];
#if TP_FOLD_SEND
  __local uint tpf[TPF_LOCAL];
  tp_fold_send(out, land, ctr, own, tpf);
#endif
#endif
#endif
}
