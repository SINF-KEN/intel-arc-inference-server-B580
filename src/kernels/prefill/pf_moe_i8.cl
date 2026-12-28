// pf_moe_i8 - the int8 prompt pass's (`--prefill-backend l0-int8`) MoE experts on the int8 DPAS: the int4 expert blocks
// (layout 1, the nibble xor 8 is the whole weight conversion: the native s4 operand) against int8 rows, per 64-k group
// an int32 sum of two k32 DPAS rescaled in fp32 by the block's f16 group scale x the row's group scale. Lossy (the
// rows' int8), deterministic: a row's value depends on its own row and the block only.
//
//   pf_moe_i8_gu(items, xq, xs, W, W_sh, h, hq, hs, row_tok, bf16_rows[, sig])  grid (N / WG_N, items)
//     gate||up + SiLU x up + the int8 quantisation of h in one launch. A is the chunk's x as int8 a token and 64-k
//     group (pf_moe_i8_quant's xq [C][K], xs [C][K / 64]), read in place through the sort's row table (row_tok, NONE
//     a zero row): the work-group stages each 64-k group of its item's 64 rows in local memory as the
//     DPAS A register image, one group ahead (pf_moe_q4gemm.cl's A_IDX scheme, three buffers and the split barrier),
//     and spans WGN sub-groups of 16 NB columns, each column block WGR row sub-groups of 64 / WGR rows. The
//     epilogue is pf_moe_gemm.cl's SiLU chain to bf16 h, then each row's 64-column groups of h to int8
//     (s = max |h| / 127, one fp32 scale a row and group; the work-group's sub-groups meet in local memory for a
//     group's max): hq [rows][N / 2] int8, hs in 8-row blocks [rows / 8][N / 128][8] (the down reads a block's eight
//     rows' scales of a group in one load). `bf16_rows` 1: the shared expert's rows are written bf16 to h instead
//     ([rows][N / 2], for a tp card's combine down, which reads them bf16); 2: every row (for the bf16 down).
//   pf_moe_i8_quant(x, xq, xs, C)                                              grid (C / 4)
//     x to int8 a token and 64-k group for the gate||up (one sub-group a token).
//   pf_moe_i8_dn(items, hq, hs, W, W_sh, out)                                  grid (N / WG_N, items / WGM)
//     the down over pf_moe_i8_gu's int8 rows: 2D block reads of hq (32 rows a message, or with DN_A8 an 8-row block
//     a message straight into the DPAS operands), bf16 out [rows][N] (pf_moe_q4gemm.cl's plain epilogue, the
//     hardware's bf16 rounding). A null W_sh skips the shared expert's items (a tp card's combine down runs them).
//
// Both take pf_moe_sort_mw's work items (block, first row, rows <= 64, -): a sub-group is 64 / WGR rows x 16 NB
// columns, and a 32-row item (an expert's odd last tile) runs its first 32 rows' DPAS only (WGR 2: its second row
// sub-group idles); stores stop at the item's last row.
// pf_moe_i8_dn's WGM row sub-groups a work-group (the grid's y is the items / WGM, the scan pads NONE to a multiple of
// WGM) pair that many items to one work-group: the pair's weight tiles cross L2 once, L1 the second time - half the
// weight traffic a row, every output byte the WGM 1 form's (a row's value depends on its own row and the block only).
// Q4_EXPERT_TABLE 1: W is the layer's table row, block e's address at W[e] (u64; VRAM or pinned host memory).
// INK_S4 1 (pf_moe_i8_gu only: Inkling's two-card `l0-int8` gate||up): W is ink_int8.cl's rotated s4 copy of the NVFP4
// blocks (ink_s4_weight: a column's step every 256 k, repeated in each 64-k tile's scales; each block followed by its
// NVFP4 outer scale, one fp32 word), xq / xs the rows rotated and quantised a token and 64-k group (ink_int8.cl's
// ink_quant_rot_g64). The sort's items are up to 256 rows: an item runs on four work-groups of 64 (grid
// (N / WG_N, 4 items)). The epilogue: each sum times the outer scale rounded once to bf16, then kol_pf_moe.cl's
// ink_prefill_swiglu (the softcapped SwiGLU) with the hardware's exp and divide (native_exp, native_divide) into bf16
// h [rows][N / 2]; no int8 h (the down reads bf16). The h error against the
// s4 copy's product is that of the correctly rounded exp and divide to four places.
//
// EXP_BITS 3 (the `_X3` binaries: Flash-Next's int3 routed experts, their inputs rotated): a routed item's tiles are
// int3 (q4_exp3.h: the same nibble words, so the s4 operand is code - 4), the shared expert's int4. pf_moe_i8_gu takes
// two more arguments, the rotated rows' int8 xqr / xsr (pf_moe_i8_quant of x_rot) that the routed items read, and is
// run with bf16_rows 2 (h bf16, every row); pf_moe_i8_hquant(h, hq, hs, rows) then quantises h as the epilogue would -
// after q4_exp_rot.cl's q4_rot_h has rotated the routed rows in place (the rotation's block crosses the tp cut, so it
// cannot sit in the epilogue). The down reads int3 tiles for the routed items.
//
// The operands from fp32 (the `_F32` binaries, PF_MOE_I8_GU's): tests/kernels/rotq_ref.h's quant_g64 is their reference.
// QUANT_F32 1: pf_moe_i8_quant reads fp32 rows (the hyper-connection fin's FIN_F32 rows) in place of bf16 ones.
// H_F32 1: pf_moe_i8_gu's SwiGLU product silu(gate) x up keeps its fp32 value (the gate, the up and the SiLU rounded
// as in the bf16 form) into the int8 quantisation of h. The rows written to h: bf16_rows 1, the shared expert's bf16
// rows, rounded from that value (the bf16 form's words); bf16_rows 2 (EXP_BITS 3), the routed items' rows as fp32
// ([rows][N / 2] floats) for q4_exp_rot.cl's q4_rot_h_quant, which rotates and quantises them - the shared expert's
// rows are not rotated, so its items take the int8 epilogue. No pf_moe_i8_hquant in these binaries.
// RQ_DUMP 1 (with H_F32; test builds only): one more argument, last, `dump` fp32 [rows][N / 2]: the fp32 h of every
// row the epilogue quantises.
// EXP_BITS 8 (the `_X8` binaries: the W8A16 export): every block, the shared expert's too, is int8 tiles (264 u32:
// word j of the lane's column holds k 4j .. 4j + 3, code + 128 in byte k % 4, the f16 scales at word 256); the code
// xor 0x80 is the signed int8 operand, so each 64-k group is two i8 x i8 k32 DPAS, rescaled as the int4 form's.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#if !defined(K) || !defined(N) || !defined(EXPERTS)
#error "pf_moe_i8: K, N (one expert block) and EXPERTS must be defined"
#endif
#ifndef NB
#define NB 2
#endif
#ifndef WGN
#define WGN 8
#endif
// WGM (pf_moe_i8_dn only): the row sub-groups a work-group along m, one of pf_moe_sort_mw's work items each; the
// work-group's WGM x WGN sub-groups
#ifndef WGM
#define WGM 1
#endif
#if WGM < 1 || WGM > 4
#error "pf_moe_i8: WGM 1..4"
#endif
// WGR: the row sub-groups an item's 64 rows split into, 64 / WGR rows each (WGR 2: half the accumulators); the
// work-group's WGN x WGR sub-groups (pf_moe_i8_dn: WGM x WGR x WGN)
#ifndef WGR
#define WGR 1
#endif
#if WGR != 1 && WGR != 2
#error "pf_moe_i8: WGR 1 or 2"
#endif
#ifndef Q4_EXPERT_TABLE
#define Q4_EXPERT_TABLE 0
#endif
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
#ifndef PF_W
#define PF_W 2   /* the weight tiles prefetched into L1 this many groups ahead */
#endif
#ifndef INK_S4
#define INK_S4 0
#endif
#ifndef QUANT_F32
#define QUANT_F32 0
#endif
#ifndef H_F32
#define H_F32 0
#endif
#if (QUANT_F32 || H_F32) && (INK_S4 || !defined(PF_MOE_I8_GU))
#error "pf_moe_i8: QUANT_F32 and H_F32 are the gate||up binary's (not the s4 copy's softcapped SwiGLU)"
#endif
#if defined(RQ_DUMP) && !H_F32
#error "pf_moe_i8: RQ_DUMP dumps H_F32's fp32 h"
#endif

#define SG 16
#define NONE 0xFFFFFFFFu
#define GROUP 64
#define TILE_U32 136
#define NA 8
#define R 64
#define CN (16 * NB)
#define WG_N (CN * WGN)
#define G (K / GROUP)
#ifndef EXP_BITS
#define EXP_BITS 4
#endif
#if EXP_BITS == 8
#if INK_S4
#error "pf_moe_i8 EXP_BITS 8: the int8 GPTQ tiles only (not the s4 copy)"
#endif
#define TILE8_U32 264
#define BLK_U32 ((size_t)(N / 16) * G * TILE8_U32)
#define T_W TILE8_U32
#define T_SC 256
#define BW_T int8
// a lane's 64-byte line of a 1,056-byte tile (the scales' last 32 bytes left to the read)
#define PF_LANE(l) (l)
#elif EXP_BITS == 3
#if INK_S4
#error "pf_moe_i8 EXP_BITS 3: the int4 layout-1 blocks only (not the s4 copy)"
#endif
#include "q4_exp3.h"
#define BLK_U32 ((size_t)(N / 16) * G * TILE3_U32)
// item e's tile words and scale word (uniform across a sub-group), its 8 nibble words of the lane
#define T_W (e == EXPERTS ? TILE_U32 : TILE3_U32)
#define T_SC (e == EXPERTS ? 128 : TILE3_SCALES)
#define T_READ(v, tl)                     \
  uint8 v;                                \
  if (e == EXPERTS) {                     \
    v = intel_sub_group_block_read8(tl);  \
  } else {                                \
    uint w3_[8];                          \
    load_tile3(tl, w3_);                  \
    v = vload8(0, w3_);                   \
  }
#else
#define BLK_U32 ((size_t)(N / 16) * G * TILE_U32 + INK_S4)
#define T_W TILE_U32
#define T_SC 128
#define T_READ(v, tl) const uint8 v = intel_sub_group_block_read8(tl);
#endif
#ifndef BW_T
#define BW_T W4K32
#define PF_LANE(l) min(l, (uint)(T_W - 1) / 16u)   /* lanes past an int3 tile's end take its last line */
#endif
#if N % WG_N != 0 || K % GROUP != 0
#error "pf_moe_i8: N whole work-group blocks, K whole 64-k groups"
#endif

#include "bf16.h"
#include "i8_i4.h"

enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);

// a lane's 64-byte line of a tile (pf_off: lanes 0-8 cover an int4 tile's 544 bytes, 0-6 an int3 tile's 416), into L1
#define PREFETCH_GROUP(gg)                                                                                         \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * T_W + pf_off, 0, LSC_LDCC_L1C_L3C);
#if EXP_BITS == 8
// group gg's 16 NB columns: 16 words a lane (its column's 64 codes, xor 0x80: signed) and the column's f16 scale
#define LOAD_GROUP(gg)                                                                             \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * T_W;       \
    const uint8 v0 = intel_sub_group_block_read8(tl), v1 = intel_sub_group_block_read8(tl + 128);  \
    bw[b][0] = as_int8(v0 ^ (uint8)(0x80808080u));                                                 \
    bw[b][1] = as_int8(v1 ^ (uint8)(0x80808080u));                                                 \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + T_SC)));    \
  }
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = intel_sub_group_i8_i8_matrix_mad_k32(a0, bw[b][0], (int8)(0));                                   \
    t = intel_sub_group_i8_i8_matrix_mad_k32(a1, bw[b][1], t);                                                 \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }
#else
// group gg's 16 NB columns: 8 words a lane (its column's 64 nibbles) and the column's f16 scale. The two k32 operands are
// i8_i4.h's: the s4 nibbles, or their bytes, widened once a group
#define LOAD_GROUP(gg)                                                                             \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = Wb + ((size_t)((nb + 16u * (uint)b) / 16u) * G + (gg)) * T_W;       \
    T_READ(v, tl)                                                                                  \
    bw[b][0] = w4k32(as_int4(v.lo ^ (uint4)(0x88888888u)));                                        \
    bw[b][1] = w4k32(as_int4(v.hi ^ (uint4)(0x88888888u)));                                        \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + T_SC)));    \
  }
// one group's DPAS: rows' 8-row block a (its two k32 halves a0, a1, its rows' scales xr) against every column block
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = i8_i4_mad(a0, bw[b][0], (int8)(0));                                                              \
    t = i8_i4_mad(a1, bw[b][1], t);                                                                            \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }
#endif

// Ablations, for the kernel bench only (qwen4exp_pf_glue_test --moe-i8-against --b-dir; the bytes are wrong), one define
// each, to time what a part of the kernel costs:
//   ABL_DPAS  the two DPAS of an atom become one integer add (the convert, the rescale and the fma stay)
//   ABL_RS    the group's int32 sum is added to the accumulator as it is (no convert, no scale, no fma)
//   ABL_W     the weight tiles are neither read nor prefetched
//   ABL_A     the A rows are neither read nor staged
//   ABL_EPI   the epilogue is the sum of the accumulators, stored once
#ifdef ABL_DPAS
#undef GROUP_DPAS
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    const int8 t = (int8)((int)(a0).s0 + (int)(a1).s0 + bw[b][0].x + bw[b][1].x);                              \
    acc[a][b] = fma(convert_float8(t), (xr) * sc[b], acc[a][b]);                                               \
  }
#endif
#ifdef ABL_RS
#undef GROUP_DPAS
#define GROUP_DPAS(a0, a1, xr, a)                                                                              \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    int8 t = i8_i4_mad(a0, bw[b][0], (int8)(0));                                                              \
    t = i8_i4_mad(a1, bw[b][1], t);                                                                            \
    acc[a][b] += as_float8(t);                                                                                 \
  }
#endif
#ifdef ABL_W
#undef LOAD_GROUP
#undef PREFETCH_GROUP
#define LOAD_GROUP(gg)                                                                                         \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                             \
    bw[b][0] = (BW_T)((int)(gg) + b);                                                                          \
    bw[b][1] = (BW_T)((int)(gg) ^ b);                                                                          \
    sc[b] = 1.0f + (float)(gg);                                                                                \
  }
#define PREFETCH_GROUP(gg) {}
#endif

#ifdef PF_MOE_I8_GU
// ---- gate||up + SiLU + int8 h ---------------------------------------------------------------------------------
#define HN (N / 2)
#define HG (HN / GROUP)                         /* h's 64-column groups: the down's scales a row */
#define SPG (2 * GROUP / CN)                    /* sub-groups a 64-column group of h */
#define NAH (NA / WGR)                         /* 8-row blocks a sub-group */
#define A_LPR (WGN * WGR >= 32 ? 8 : WGN * WGR >= 16 ? 4 : 2) /* staging lanes a row */
#define A_KPL (GROUP / A_LPR)                   /* bytes a staging lane (of a row's 64-k group) */
#if NB % 2 || (WG_N % (2 * GROUP) && !INK_S4) || CN > 2 * GROUP || WGN * WGR < 8 || WGN > 32
#error "pf_moe_i8_gu: (gate, up) atom pairs, whole 64-column groups of h a work-group, a sub-group inside one, 8+ sub-groups"
#endif
#if INK_S4 && SILU_SIG
#error "pf_moe_i8_gu: INK_S4's epilogue is the softcapped SwiGLU"
#endif
#if A_KPL == 32
#define AV uint8
#define AV_LOAD vload8
#elif A_KPL == 16
#define AV uint4
#define AV_LOAD vload4
#else
#define AV uint2
#define AV_LOAD vload2
#endif
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }
#if INK_S4
// kol_pf_moe.cl's: tanh(a) for 0 <= a < 1/16, its series to a^7
inline float ink_tanh_small(float a) {
  const float s = a * a;
  return a + a * s * (-1.f / 3.f + s * (2.f / 15.f + s * (-17.f / 315.f)));
}
#endif

__attribute__((reqd_work_group_size(SG * WGN * WGR, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_gu(__global const uint* restrict items, __global const uchar* restrict xq,
                           __global const float* restrict xs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict h,
                           __global uchar* restrict hq, __global float* restrict hs,
                           __global const uint* restrict row_tok, uint bf16_rows
#if SILU_SIG
                           , __global const ushort* restrict sig
#endif
#if EXP_BITS == 3
                           , __global const uchar* restrict xqr, __global const float* restrict xsr
#endif
#ifdef RQ_DUMP
                           , __global float* restrict dump
#endif
                           ) {
#if INK_S4
  const uint it = get_group_id(1) / 4u, part = R * (get_group_id(1) % 4u);
#else
  const uint it = get_group_id(1), part = 0u;
#endif
  const uint e = items[4 * it];
  if (e == NONE || (e == EXPERTS && W_sh == 0)) return;   // uniform; the barriers below follow
  if (e != EXPERTS && W == 0) return;
  if (INK_S4 && items[4 * it + 2] <= part) return;        // uniform: past the item
  const uint row0 = items[4 * it + 1] + part;
  const uint rows = items[4 * it + 2] - part;
  const uint s = WGR == 1 ? get_sub_group_id() : get_sub_group_id() % WGN;   // column sub-group
  const uint rh = WGR == 1 ? 0u : get_sub_group_id() / WGN, lane = get_sub_group_local_id();   // row sub-group
  const uint nb = get_group_id(0) * WG_N + CN * s;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =
      e == EXPERTS ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  const bool full = rows >= 64u;
  const uint pf_off = 16u * PF_LANE(lane);
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  BW_T bw[NB][2];
  float sc[NB];
  // A image of a group: row 8 blk + r, byte j of the 64 at ((blk 2 + j / 32) 8 + r) 32 + j % 32 - lane l of a k32
  // DPAS operand holds row r's bytes 2 l, 2 l + 1
  __local uint a_slm[3][R * GROUP / 4];
  __local float x_slm[3][R];
  const uint lid = get_local_id(0);
  const bool stager = lid < R * A_LPR;
  const uint a_row = lid / A_LPR, a_k = A_KPL * (lid % A_LPR);
  const uint a_tok = stager && a_row < rows ? row_tok[row0 + a_row] : NONE;
#if EXP_BITS == 3   // a routed item reads the rotated rows
  const __global uchar* restrict a_src = (e == EXPERTS ? xq : xqr) + (size_t)(a_tok == NONE ? 0u : a_tok) * K + a_k;
  const __global float* restrict xs_a = e == EXPERTS ? xs : xsr;
#else
  const __global uchar* restrict a_src = xq + (size_t)(a_tok == NONE ? 0u : a_tok) * K + a_k;
#define xs_a xs
#endif
  const uint a_dst = (((a_row / 8u) * 2u + a_k / 32u) * 8u + a_row % 8u) * 32u + a_k % 32u;
  AV a_next;
  float x_next = 0.0f;
#ifdef ABL_A
#define A_STAGE(gg) do { } while (0)
#define A_STORE(bf) do { } while (0)
#else
#define A_STAGE(gg)                                                                              \
  do {                                                                                           \
    a_next = a_tok == NONE ? (AV)(0u) : AV_LOAD(0, (const __global uint*)(a_src + (gg) * GROUP)); \
    if (a_k == 0) x_next = a_tok == NONE ? 0.0f : xs_a[(size_t)a_tok * G + (gg)];                \
  } while (0)
#define A_STORE(bf)                                                                   \
  do {                                                                                \
    if (stager) {                                                                     \
      *(__local AV*)((__local uchar*)a_slm[bf] + a_dst) = a_next;                     \
      if (a_k == 0) x_slm[bf][a_row] = x_next;                                        \
    }                                                                                 \
  } while (0)
#endif
  for (uint d = 0; d < PF_W && d < G; ++d) { PREFETCH_GROUP(d) }
  A_STAGE(0u);
  A_STORE(0);
  if (G > 1) A_STAGE(1u);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint g = 0; g < G; ++g) {
    if (g + PF_W < G) { PREFETCH_GROUP(g + PF_W) }
    LOAD_GROUP(g)
    if (g + 1 < G) {
      A_STORE((g + 1) % 3u);
      if (g + 2 < G) A_STAGE(g + 2);
    }
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);
    __local const ushort* restrict ab = (__local const ushort*)a_slm[g % 3u];
    __local const float* restrict xb = x_slm[g % 3u];
#pragma unroll
    for (int a = 0; a < NAH; ++a)
      if (rh * NAH + (uint)a < 4u || full) {   // this sub-group's 8-row block rh NAH + a
        const uint ag = rh * NAH + (uint)a;
        const short8 a0 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag) * 128u));
        const short8 a1 = as_short8(intel_sub_group_block_read_us8(ab + (2u * ag + 1u) * 128u));
        const float8 xr = vload8(0, xb + 8u * ag);
        GROUP_DPAS(a0, a1, xr, a)
      }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }
#undef A_STAGE
#undef A_STORE
#if EXP_BITS != 3
#undef xs_a
#endif

#if INK_S4
  // atom 2p gate, 2p + 1 its up: each sum x the outer scale rounded to bf16, packed g | u << 16 (the accumulators end
  // there: the SwiGLU's exps and divides then have the registers; with them live it spilled), then
  // ink_prefill_swiglu's h into h
  const float outer = as_float(Wb[BLK_U32 - 1]);
  uint gu[NAH][NB / 2][8];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p)
#pragma unroll
      for (int r = 0; r < 8; ++r)
        gu[a][p][r] = (uint)rne_bf16(acc[a][2 * p][r] * outer) | (uint)rne_bf16(acc[a][2 * p + 1][r] * outer) << 16;
  const int live = min((int)R, (int)rows);
  __global ushort* restrict X = h + (size_t)row0 * HN;
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      ushort xv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) {
        const float g = as_float(gu[a][p][r] << 16), u = as_float(gu[a][p][r] & 0xFFFF0000u);
        const float ga = fabs(g) * 0.25f, ub = fabs(u) * 0.04f;
        const float q = native_exp(-2.f * ga), pe = native_exp(-2.f * ub), q2 = q * q;
        const float num = (ga < 0.0625f ? ink_tanh_small(ga) : 1.f - q) * (ub < 0.0625f ? ink_tanh_small(ub) : 1.f - pe) *
                          (g < 0.f ? q2 : 1.f);
        const float den = (ga < 0.0625f ? 1.f : 1.f + q) * (ub < 0.0625f ? 1.f : 1.f + pe) * (1.f + q2);
        xv[r] = rne_bf16(as_float(as_uint(100.f * native_divide(num, den)) | ((as_uint(g) ^ as_uint(u)) & 0x80000000u)));
      }
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, N, live, N,
                                                 (int2)((int)((nb + 32u * (uint)p) >> 1), 8 * (int)(rh * NAH) + 8 * a),
                                                 xv);
    }
#elif defined(ABL_EPI)
  {
    float8 sum = acc[0][0];
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        if (a || b) sum += acc[a][b];
    ushort xv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) xv[r] = rne_bf16(sum[r]);
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)(h + (size_t)row0 * HN), N, min((int)R, (int)rows), N,
                                               (int2)((int)(nb >> 1), 8 * (int)(rh * NAH)), xv);
  }
#else
  // pf_moe_gemm.cl's SiLU chain: atom 2p gate, 2p + 1 its up; h's bf16 value back into the gate's accumulator
#if SILU_SIG
#define PF_SILU(g) sig[g]
#else
#define PF_SILU(g) rne_bf16(silu_f32(bf16f(g)))
#endif
  const int live = min((int)R, (int)rows);
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      const float8 gv = acc[a][2 * p], uv = acc[a][2 * p + 1];
      float8 hv;
#if H_F32
#define PF_SILU_ROW(r) hv.s##r = bf16f(PF_SILU(rne_bf16(gv.s##r))) * bf16f(rne_bf16(uv.s##r));
#else
#define PF_SILU_ROW(r) hv.s##r = bf16f(rne_bf16(bf16f(PF_SILU(rne_bf16(gv.s##r))) * bf16f(rne_bf16(uv.s##r))));
#endif
      PF_SILU_ROW(0) PF_SILU_ROW(1) PF_SILU_ROW(2) PF_SILU_ROW(3) PF_SILU_ROW(4) PF_SILU_ROW(5) PF_SILU_ROW(6)
      PF_SILU_ROW(7)
#undef PF_SILU_ROW
      acc[a][2 * p] = hv;
    }
#undef PF_SILU
#if H_F32
#if EXP_BITS == 3
  if (bf16_rows == 2u && e != EXPERTS) {   // uniform: a routed item's rows fp32 into h, for the rotation
    __global float* restrict Xf = (__global float*)h + (size_t)row0 * HN;
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int p = 0; p < NB / 2; ++p)
        intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)Xf, 2 * N, live, 2 * N,
                                                   (int2)((int)((nb + 32u * (uint)p) >> 1),
                                                          8 * (int)(rh * NAH) + 8 * a),
                                                   (__private uint*)&acc[a][2 * p]);
    return;
  }
#endif
  if (e == EXPERTS && bf16_rows == 1u) {   // uniform: the shared expert's rows bf16 into h
#else
  if (bf16_rows == 2u || (e == EXPERTS && bf16_rows == 1u)) {   // uniform: the rows bf16 into h
#endif
    __global ushort* restrict X = h + (size_t)row0 * HN;
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int p = 0; p < NB / 2; ++p) {
        ushort xv[8];
#pragma unroll
#if H_F32
        for (int r = 0; r < 8; ++r) xv[r] = rne_bf16(acc[a][2 * p][r]);
#else
        for (int r = 0; r < 8; ++r) xv[r] = (ushort)(as_uint(acc[a][2 * p][r]) >> 16);
#endif
        intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, N, live, N,
                                                   (int2)((int)((nb + 32u * (uint)p) >> 1),
                                                          8 * (int)(rh * NAH) + 8 * a), xv);
      }
    return;
  }
#ifdef RQ_DUMP
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p)
      intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)(dump + (size_t)row0 * HN), 2 * N, live, 2 * N,
                                                 (int2)((int)((nb + 32u * (uint)p) >> 1), 8 * (int)(rh * NAH) + 8 * a),
                                                 (__private uint*)&acc[a][2 * p]);
#endif
  // each row's max |h| over this sub-group's columns (lanes 0-7 store a block's eight), then lane l takes rows l,
  // l + 16, l + 32, l + 48 (of its row sub-group's: l + 16 (rh RI + i)): the max over the SPG sub-groups of its
  // 64-column group, the factor 127 / max
#define RI (R / SG / WGR)   /* rows a lane */
  __local float red[WGN][R];
#pragma unroll
  for (int a = 0; a < NAH; ++a) {
    float8 m = fabs(acc[a][0]);
#pragma unroll
    for (int p = 1; p < NB / 2; ++p) m = fmax(m, fabs(acc[a][2 * p]));
    float mine = 0.0f;
#pragma unroll
    for (int r = 0; r < 8; ++r) {
      const float mr = sub_group_reduce_max(m[r]);
      mine = lane == (uint)r ? mr : mine;
    }
    if (lane < 8u) red[s][8u * (rh * NAH + (uint)a) + lane] = mine;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint s0 = s / SPG * SPG;
  const uint hc = nb / 2u;   // this sub-group's first h column
  float inv[RI];
#pragma unroll
  for (int i = 0; i < RI; ++i) {
    const uint row = lane + SG * (rh * RI + (uint)i);
    float gm = red[s0][row];
#pragma unroll
    for (uint j = 1; j < SPG; ++j) gm = fmax(gm, red[s0 + j][row]);
    inv[i] = gm > 0.0f ? 127.0f / gm : 0.0f;
    if (s == s0 && row < (uint)live) {   // the group's scale
      const uint rr = row0 + row;
      hs[((size_t)(rr / 8u) * HG + hc / GROUP) * 8u + rr % 8u] = gm / 127.0f;
    }
  }
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int p = 0; p < NB / 2; ++p) {
      uchar qv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r)
        qv[r] = (uchar)convert_char_sat_rte(acc[a][2 * p][r] * intel_sub_group_shuffle(inv[(8 * a + r) / SG], (8 * a + r) % SG));
      intel_sub_group_2d_block_write_8b_8r16x1c((__global void*)(hq + (size_t)row0 * HN), HN, live, HN,
                                                (int2)((int)(hc + 16u * (uint)p), 8 * (int)(rh * NAH) + 8 * a), qv);
    }
#undef RI
#endif
}

// x [C][K] bf16 -> int8 a token and 64-k group, xq [C][K] and xs [C][K / 64] (s = max |x| / 127, 0 for an all-zero
// group): one sub-group a token, two 64-k groups a step - a block read is strided (lane l, register j holds
// value l + 16 j), so one us8 block read covers groups g and g + 1: lane l's v.s0..s3 group g's values
// l, l + 16, l + 32, l + 48 and v.s4..s7 group g + 1's, and one uc8 block write puts the two groups' bytes back.
// Each group's max, scale and quantisation are the one-group-a-step form's, so the bytes are its.
#if K % 128 != 0
#error "pf_moe_i8_quant: K whole 128-column pairs of 64-k groups"
#endif
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#if QUANT_F32
__kernel void pf_moe_i8_quant(__global const float* restrict x, __global uchar* restrict xq, __global float* restrict xs,
                              uint C) {
#else
__kernel void pf_moe_i8_quant(__global const ushort* restrict x, __global uchar* restrict xq, __global float* restrict xs,
                              uint C) {
#endif
  const uint t = get_group_id(0) * 4u + get_sub_group_id();
  if (t >= C) return;
  const uint lane = get_sub_group_local_id();
#pragma unroll 4
  for (uint g = 0; g < G; g += 2) {
#if QUANT_F32
    const float8 v = as_float8(intel_sub_group_block_read8((__global const uint*)(x + (size_t)t * K + g * GROUP)));
    const float4 fa = v.lo, fb = v.hi;
#else
    const ushort8 v = intel_sub_group_block_read_us8(x + (size_t)t * K + g * GROUP);
    const float4 fa = (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
    const float4 fb = (float4)(bf16f(v.s4), bf16f(v.s5), bf16f(v.s6), bf16f(v.s7));
#endif
    const float ma = sub_group_reduce_max(fmax(fmax(fabs(fa.s0), fabs(fa.s1)), fmax(fabs(fa.s2), fabs(fa.s3))));
    const float mb = sub_group_reduce_max(fmax(fmax(fabs(fb.s0), fabs(fb.s1)), fmax(fabs(fb.s2), fabs(fb.s3))));
    const float inva = ma > 0.0f ? 127.0f / ma : 0.0f;
    const float invb = mb > 0.0f ? 127.0f / mb : 0.0f;
    uchar8 qv;
    qv.s0123 = as_uchar4(convert_char4_sat_rte(fa * inva));
    qv.s4567 = as_uchar4(convert_char4_sat_rte(fb * invb));
    intel_sub_group_block_write_uc8(xq + (size_t)t * K + g * GROUP, qv);
    if (lane == 0u) {
      xs[(size_t)t * G + g] = ma / 127.0f;
      xs[(size_t)t * G + g + 1u] = mb / 127.0f;
    }
  }
}
#if EXP_BITS == 3 && !H_F32
// h bf16 [rows][N / 2] -> hq int8 [rows][N / 2] and hs [rows / 8][N / 128][8]: the gate||up epilogue's quantisation
// (each row's 64-column groups, s = max |h| / 127, convert_char_sat_rte of h x 127 / max), one sub-group a row - the
// same bytes as the epilogue's from the same h.
__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_hquant(__global const ushort* restrict h, __global uchar* restrict hq, __global float* restrict hs,
                               uint rows) {
  const uint r = get_group_id(0) * 4u + get_sub_group_id();
  if (r >= rows) return;
  const uint lane = get_sub_group_local_id();
  for (uint g = 0; g < HG; ++g) {
    const ushort4 v = intel_sub_group_block_read_us4(h + (size_t)r * HN + g * GROUP);
    const float4 f = (float4)(bf16f(v.s0), bf16f(v.s1), bf16f(v.s2), bf16f(v.s3));
    const float m = sub_group_reduce_max(fmax(fmax(fabs(f.s0), fabs(f.s1)), fmax(fabs(f.s2), fabs(f.s3))));
    const float inv = m > 0.0f ? 127.0f / m : 0.0f;
    intel_sub_group_block_write_uc4(hq + (size_t)r * HN + g * GROUP, as_uchar4(convert_char4_sat_rte(f * inv)));
    if (lane == 0u) hs[((size_t)(r / 8u) * HG + g) * 8u + r % 8u] = m / 127.0f;
  }
}
#endif
#endif  // PF_MOE_I8_GU

#ifdef PF_MOE_I8_DN
// ---- down over int8 h -----------------------------------------------------------------------------------------
#define NAH (NA / WGR)   /* 8-row blocks a sub-group */
#ifndef DN_A8
#define DN_A8 0
#endif
#if DN_A8
ushort16 __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(long base, int width_m1, int height_m1, int pitch_m1, int2 coord);
#endif
// group g's tiles from the column block's tile pointer wt (column block b's tiles G tiles on): a pointer bump a group
// and immediate offsets, no 64-bit tile address rebuilt a group
#if EXP_BITS == 8
#define DN_LOAD(wt)                                                                                \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = (wt) + (size_t)b * G * T_W;                                          \
    const uint8 v0 = intel_sub_group_block_read8(tl), v1 = intel_sub_group_block_read8(tl + 128);  \
    bw[b][0] = as_int8(v0 ^ (uint8)(0x80808080u));                                                 \
    bw[b][1] = as_int8(v1 ^ (uint8)(0x80808080u));                                                 \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + T_SC)));    \
  }
#else
#define DN_LOAD(wt)                                                                                \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) {                                                 \
    __global const uint* tl = (wt) + (size_t)b * G * T_W;                                          \
    T_READ(v, tl)                                                                                  \
    bw[b][0] = w4k32(as_int4(v.lo ^ (uint4)(0x88888888u)));                                        \
    bw[b][1] = w4k32(as_int4(v.hi ^ (uint4)(0x88888888u)));                                        \
    sc[b] = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tl + T_SC)));    \
  }
#endif
#define DN_PREFETCH(wt)                                                                                            \
  _Pragma("unroll") for (int b = 0; b < NB; ++b) __builtin_IB_lsc_prefetch_global_uint(                            \
      (wt) + (size_t)b * G * T_W + pf_off, 0, LSC_LDCC_L1C_L3C);
#ifdef ABL_W
#undef DN_LOAD
#undef DN_PREFETCH
#define DN_LOAD(wt) LOAD_GROUP(g)
#define DN_PREFETCH(wt) {}
#endif
__attribute__((reqd_work_group_size(SG * WGM * WGR * WGN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_moe_i8_dn(__global const uint* restrict items, __global const uchar* restrict A,
                           __global const float* restrict hs, __global const uint* restrict W,
                           __global const uint* restrict W_sh, __global ushort* restrict out) {
  const uint it0 = get_group_id(1) * WGM;   // WGM items a work-group, the scan padded NONE to a multiple
  const uint s = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint mg = s / (WGN * WGR), rh = s / WGN % WGR, ng = s % WGN;   // item, row part, column block
  const uint it = it0 + mg;
  const uint e = items[4 * it];
  // the second row part of a 32-row item idles as an absent item does
  const bool act = e != NONE && (e == EXPERTS ? W_sh != 0 : W != 0) && (rh == 0u || items[4 * it + 2] >= 64u);
  if (items[4 * it0] == NONE) return;   // uniform: the NONE tail is contiguous
  const uint mb = items[4 * it + 1];
  const uint rows = act ? items[4 * it + 2] : 0u;
  const uint nb = get_group_id(0) * WG_N + CN * ng;
#if Q4_EXPERT_TABLE
  __global const uint* restrict Wb =   // an idle half of a pair (e NONE, or W null) reads no table row
      e == EXPERTS || !act ? W_sh : (__global const uint*)(intptr_t)((__global const ulong*)W)[e];
#else
  __global const uint* restrict Wb = e == EXPERTS ? W_sh : W + (size_t)e * BLK_U32;
#endif
  __global const uint* wt = Wb + (size_t)(nb / 16u) * G * T_W;   // group g's tile of column block 0
  __global const uchar* restrict Ab = A + (size_t)(mb + 8u * NAH * rh) * K;   // this row part's first row
  __global const float* hp = hs + (size_t)(mb / 8u + NAH * rh) * G * 8u;      // its first 8-row block's scales
  const bool full = rows >= 64u;
  const uint pf_off = 16u * PF_LANE(lane);
  float8 acc[NAH][NB];
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
  BW_T bw[NB][2];
  float sc[NB];
  for (uint d = 0; d < PF_W && d < G; ++d) { if (act) DN_PREFETCH(wt + d * T_W) }
  for (uint g = 0; g < G; ++g, wt += T_W, hp += 8) {
    if (g + PF_W < G) { if (act) DN_PREFETCH(wt + PF_W * T_W) }
    if (act) DN_LOAD(wt)
#if !DN_A8
    // 32 rows x 64 int8 k a message: afrag[r][c 32 + i] = the k32 half c of row i
    ushort afrag[NAH / 4][64];
#pragma unroll
    for (int r = 0; r < NAH / 4; ++r)
      if (act && (r == 0 || full)) {
#ifdef ABL_A
        for (int i = 0; i < 64; ++i) afrag[r][i] = (ushort)g;
#else
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)(Ab + (size_t)(32 * r) * K), K, 32, K,
                                                   (int2)((int)(g * GROUP / 2u), 0), afrag[r]);
#endif
      }
#endif
#pragma unroll
    for (int a = 0; a < NAH; ++a)
      if (act && (NAH * rh + (uint)a < 4u || full)) {
#if DN_A8
        // an 8-row block a message, straight into the DPAS operands
#ifdef ABL_A
        const ushort16 av = (ushort16)((ushort)g);
#else
        const ushort16 av = __builtin_IB_subgroup_block_read_flat_u16_m8k16v2(
            (long)(Ab + (size_t)(8 * a) * K), K - 1, 7, K - 1, (int2)((int)(g * GROUP / 2u), 0));
#endif
        const short8 a0 = as_short8(av.lo), a1 = as_short8(av.hi);
#else
        const short8 a0 = as_short8(vload8(0, afrag[a / 4] + (uint)(8 * (a % 4))));
        const short8 a1 = as_short8(vload8(0, afrag[a / 4] + (uint)(32 + 8 * (a % 4))));
#endif
        const float8 xr = vload8(0, hp + (size_t)a * G * 8u);
        GROUP_DPAS(a0, a1, xr, a)
      }
  }
  // the bf16 rounding is the hardware's (to nearest even, as rne_bf16 on every finite sum): one mov a register
  const int live = act ? min((int)R, (int)rows) : 0;
  __global ushort* restrict Y = out + (size_t)mb * N;
#ifdef ABL_EPI
  if (act) {
    float8 sum = acc[0][0];
#pragma unroll
    for (int a = 0; a < NAH; ++a)
#pragma unroll
      for (int b = 0; b < NB; ++b)
        if (a || b) sum += acc[a][b];
    ushort yv[8];
#pragma unroll
    for (int r = 0; r < 8; ++r) yv[r] = intel_convert_bfloat16_as_ushort(sum[r]);
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2, (int2)((int)nb, 8 * (int)(NAH * rh)),
                                               yv);
  }
#else
  if (act)
#pragma unroll
  for (int a = 0; a < NAH; ++a)
#pragma unroll
    for (int b = 0; b < NB; ++b) {
      ushort yv[8];
#pragma unroll
      for (int r = 0; r < 8; ++r) yv[r] = intel_convert_bfloat16_as_ushort(acc[a][b][r]);
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Y, N * 2, live, N * 2,
                                                 (int2)((int)(nb + 16u * (uint)b), 8 * (int)(NAH * rh) + 8 * a), yv);
    }
#endif
}
#endif  // PF_MOE_I8_DN
