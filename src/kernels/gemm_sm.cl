// gemm_sm.cl - the small-M decode / verify GEMM: M = 2..16 activation rows (32 and 64)
// against the decode weights through bf16 DPAS, one dequant per weight tile for every row.
//
// The production form of stand-in (tools/probe/probe_small_m.cl, arm `bf16 wB`): the
// orientation, type and S the first sweep chose - weights on the DPAS B operand, bf16, the shape's
// production split-K S. It reads exactly the bytes gemv / gemv_i8w read and writes exactly the
// output they write, with the same kernel arguments in the same order, so a capture site swaps the
// variant name, the entry point, the work-group and the grid and nothing else:
//
//   gemm_sm      int4 g64 symmetric, LAYOUT 0 (GPTQ qweight [K/8][N] u32 + f16 scales [K/64][N]) or
//                LAYOUT 1 (544-byte tiles, common/repack.h) - gemv.cl's (w, scales, x, out); slice s
//                writes out[(s M + m) N + n], the layout prep_res_fold / prep_silu_mul / attn_prep /
//                gdn_step read.
//                LAYOUT 3 (the DFlash 2-bit candidate head): 288-byte tiles, a 16-column
//                tile's g64 group as 16 lanes x 4 words of 16 two-bit codes (value (c - 1.5) x scale; word d holds
//                k 16 d .. 16 d + 15) then its 16 f16 scales (loader/dflash_repack.h, dflash_candidate_head2)
//                LAYOUT 4 (the W8A16 export's int8 g64 dense linears): GPTQ's 8-bit qweight [K/4][N] u32 - code k
//                in byte k % 4 of word k / 4, stored q + 128 - + f16 scales [K/64][N]; layout 0's arguments, output,
//                forms and order, the B operand's bf16 pairs the codes - 128 (exact) instead of the nibbles - 8
//   gemm_sm_i8w  LAYOUT 2: the int8 weights [N/16][K/16][16 k][16 n] ([K/16][N/16] under GEMV_KMAJOR) + fp32
//                column scales [N] (loader/lm_head_int8.h; the int8 lm_head, the DFlash drafter's int8 linears) -
//                gemv_i8w.cl's (w, scales, x, out); writes out[m N + n], scaled.
//
// Compile-time knobs (src/kernels/CMakeLists.txt, from kernels::small_m_tuning - one row per shape):
//   M, K, N, S   rows (1..16), the weight shape, the output's split-K slices (S | K/64; 1 for LAYOUT 2
//                and for SPLITK 1)
//   SPLITK       0: grid split-K - dimension 1 of the grid is the slice, four 16-column sub-groups a
//                work-group (gemv's 64 work-items, grid (N/64, S)); 1: the in-work-group split-K
// - 2 column sub-groups x 8 K-slice sub-groups (256 work-items, grid
//                (N/32, 1)), groups interleaved across the slices, the slices reduced through SLM in
//                slice order; the output is then ONE slice (S must be 1). WG_KSL: another slice count than 8;
//                2: the same work-group and interleave (grid (N/32, S)), int4 only, kept bitwise SPLITK 0 - each
//                group's DPAS sum and scale stored to SLM and the column's first sub-group adding them in group
//                order (SPLITK 0's acc += group x scale), the output SPLITK 0's S slices
//   DEQ          0: xor + arithmetic shift (gemv's GEMV_DEQ_SHIFT); 1: the magic-exponent form - the
//                nibble OR'd into the mantissa of bf16 0x4300 (= 128 + q) and 136 subtracted in fp32.
//                Both produce the exact bf16 integer q - 8, so the DPAS inputs - and the output - are
//                bit-identical; DEQ is a speed knob only. LAYOUT 3: 1 + c / 4 and the offset after the
//                DPAS (pair2m) - not bitwise DEQ 0
//   BLK2D        LAYOUT 0: the weights by one 2D block read (gemv's GEMV_BLOCK2D cell)
//   GEMV_KMAJOR  LAYOUT 2: the 256-byte [16 k][16 n] tiles ordered [K/16][N/16] instead of
//                [N/16][K/16] (gemv_i8w.cl's knob of the same name; set at an output head's width while
//                loader::kInt8HeadKMajor holds) - the same tiles and arithmetic in the same order: bitwise
//   COLS_SG, NT, WPF, XA2D  the column sub-groups a work-group, the column tiles a sub-group, the weights a group
//                ahead, the rows by 2D block reads (at their defines below): thread shape and load path only - bitwise
//   ROWSUM       LAYOUT 3, DEQ 1: the group's DPAS(a, ones) sums, the same for every column, read from `scales` as a
//                [K/64][ROWS] fp32 table instead of run beside each column tile's DPAS; gemm_sm_rowsum (this binary's
//                second entry, grid (K/64, row blocks), one sub-group) writes the table from the same A operands and
//                chain - bitwise
//   (256 GRF is the ocloc option -cl-intel-256-GRF-per-thread on the variant's line, not a define)
//
// **Property R (held by tests/kernels/gemm_sm_test.cc at every built M):** a DPAS output
// row depends only on its own A row; the per-group order (4 x k16 DPAS from a zero accumulator, then
// acc += group x scale in fp32; LAYOUT 2: one DPAS chain over all K, the column scale at the end),
// the row block of 8, S and the work-group shape do not depend on M. So row m's output is bitwise
// the same at every M >= 2 of a variant row and whatever the other rows hold. Rows past M are zero
// A rows and never stored. Against gemv (M = 1) rows differ by accumulation order.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#include "head_gate.h"   /* GATE: the full head or the candidate pass, chosen a step */

#ifndef M
#error "gemm_sm: M"
#endif
// INK_REL_N: the relative query's columns in the fused attention projections (Inkling 2 Mini: 24 heads x 16; a
// `--parallel tp` card's 12 heads: 192).
#ifndef INK_REL_N
#define INK_REL_N 384
#endif
// BATCH_ROWS (with INK_ATTN_POST: Inkling's row steps; undefined elsewhere): rows of several requests - the row table
// `rows` (runtime::BatchRowTable, BROW_* words; a request's rows one run) and the requests' history stride after
// `next`. A row's convolution reads its run's earlier rows - their values summed again from the work-group's slices, in
// the order `out` got them - then its request's history (history + request x hist_stride): ink_post_conv's row form on
// o_proj's own columns, each row's values the one-row build's.
#if INK_ATTN_POST && (LAYOUT != 2 || SPLITK != 1 || QKV_NKV || (M != 1 && !defined(BATCH_ROWS)))
#error "gemm_sm INK_ATTN_POST: the int8 in-work-group split, one row or a row step's (BATCH_ROWS)"
#endif
#if defined(BATCH_ROWS) && (!INK_ATTN_POST || !defined(BROW_WORDS) || !defined(BROW_SLOT))
#error "gemm_sm BATCH_ROWS: INK_ATTN_POST's row form, with the row table's BROW_* words"
#endif
#ifndef LAYOUT
#define LAYOUT 0
#endif
#ifndef SPLITK
#define SPLITK 0
#endif
#ifndef DEQ
#define DEQ 0
#endif
#ifndef ROWSUM
#define ROWSUM 0
#endif
#ifndef BLK2D
#define BLK2D 0
#endif
#ifndef GEMV_KMAJOR
#define GEMV_KMAJOR 0
#endif
// GEMV_KMAJOR_B B (with GEMV_KMAJOR, K-blocked form): B consecutive k16 steps of a tile kept together,
// the B-step blocks in k-major order - tile (k16, nt) at ((k16 / B) x N/16 + nt) x B + k16 % B; 1: plain k-major.
#ifndef GEMV_KMAJOR_B
#define GEMV_KMAJOR_B 1
#endif
// I8_N_STRIDE (default N): the k-major order's columns a k-block, when the N columns read are a run of a wider
// weight's (a `--parallel tp` card's half of Inkling's head: the pointer at its first tile, the stride the head's).
#ifndef I8_N_STRIDE
#define I8_N_STRIDE N
#endif
#define I8_AT(k16, nt) ((((size_t)(k16) / GEMV_KMAJOR_B) * (I8_N_STRIDE / 16) + (nt)) * GEMV_KMAJOR_B + (k16) % GEMV_KMAJOR_B)
// I8_AHEAD 1 (LAYOUT 2): the next k-group's four tiles read one iteration ahead, into registers, while
// this group's DPAS run - the same tiles and arithmetic in the same order: bitwise.
#ifndef I8_AHEAD
#define I8_AHEAD 0
#endif
#if I8_AHEAD && LAYOUT != 2
#error "gemm_sm: I8_AHEAD is the int8 form's (LAYOUT 2) only"
#endif
#if GEMV_KMAJOR
#define I8_G(g, d) (w + I8_AT((g) * 4u + (d), n_tile) * 256u)
#else
#define I8_G(g, d) (w + ((size_t)n_tile * (K / 16) + (g) * 4u + (d)) * 256u)
#endif
#if SPLITK == 0
#define NSGN 4
#define KSL 1
#else
#define NSGN 2
// WG_KSL (SPLITK 1): the K-slice sub-groups a work-group (default 8); Inkling's drafter's K 2304 / 6912
// (36 / 108 groups) split by 4 or 12
#ifndef WG_KSL
#define WG_KSL 8
#endif
#define KSL WG_KSL
#endif
// COLS_SG n: the column sub-groups a work-group when not the form's own (4 grid split-K, 2 in-work-group); NT n: the
// 16-column tiles a sub-group (the group's A operands read once for all n, each tile's chain as at NT 1); WPF 1 (LAYOUT
// 1): the next group's tiles read one iteration ahead into registers; XA2D 1: a row block's A operands by two 2D block
// reads of the rows (8 rows x 16 k x 2 blocks, height M: rows past M read zero) the DPAS take in place, for 8 block
// reads and the moves into the operand. Each is a thread shape or a load path: every column's arithmetic is the same
// in the same order, so the output is bitwise the form without them.
#ifdef COLS_SG
#undef NSGN
#define NSGN COLS_SG
#endif
#ifndef NT
#define NT 1
#endif
#ifndef WPF
#define WPF 0
#endif
#ifndef XA2D
#define XA2D 0
#endif
#if (NT != 1 || defined(COLS_SG)) && ((LAYOUT > 1 && LAYOUT != 4) || SPLITK == 2 || defined(QKV_NKV) || INK_ATTN_POST || TP_FOLD_SEND || \
                                       GEMV_TP_SEND)
#error "gemm_sm: COLS_SG and NT are the int4 grid and in-work-group split-K forms'"
#endif
#if WPF && (LAYOUT != 1 || SPLITK == 2)
#error "gemm_sm: WPF is layout 1's (grid or in-work-group split-K)"
#endif

#define SG 16
#define WG (SG * NSGN * KSL)
#define GROUP 64
#define G (K / GROUP)
#define G_PER_S (G / S)
#define G_PER_SG (G_PER_S / KSL)
#define TILE_U32 136
#define RB ((M + 7) / 8)          /* row blocks of 8 */
#define ROWS (RB * 8)

#if M < 1 || M > 64
#error "gemm_sm: M in [1, 64]"
#endif
#if (K % GROUP) != 0 || (G % S) != 0 || (G_PER_S % KSL) != 0
#error "gemm_sm: S | K/64 and KSL | K/64/S"
#endif
#if QKV_NKV && (LAYOUT != 2 || QKV_NKV % (SG * NSGN) != 0)
#error "gemm_sm: grouped Q/K/V requires int8 weights and whole work-group widths"
#endif
#if (N % (SG * NSGN * NT)) != 0
#error "gemm_sm: N must be a multiple of 16 x NSGN x NT"
#endif
// ORD_ROUNDS (SPLITK 2, on where a sub-group has at least 4 groups of the slice): the ordered sum a round at a time -
// round i's KSL groups (sub-group ks's i-th, groups i KSL + ks) to SLM, a barrier, and the column's first sub-group adding
// them in group order while the others run round i + 1 (two buffers by round parity: a buffer is written again only after
// the barrier the adder reaches when done with it). The same terms added in the same order, bitwise; the SLM holds two
// rounds' terms instead of every group's, so more work-groups fit an Xe core (64 KB). At 2 groups a sub-group the plain
// form is faster.
#ifndef ORD_ROUNDS
#define ORD_ROUNDS (G_PER_SG >= 4)
#endif
#if SPLITK == 2 && ((LAYOUT > 1 && LAYOUT != 4) || defined(QKV_NKV) || INK_ATTN_POST)
#error "gemm_sm: the ordered in-work-group split-K (SPLITK 2) is int4 only"
#endif
#if SPLITK == 1 && S != 1
#error "gemm_sm: the in-work-group split-K writes one slice (S 1)"
#endif
#if LAYOUT == 2 && S != 1
#error "gemm_sm: the int8 form has no grid split-K (gemv_i8w's contract)"
#endif
#if BLK2D && LAYOUT != 0
#error "gemm_sm: BLK2D is layout 0 only"
#endif
// TP_FOLD_SEND (Qwen3.8 tp's out_proj / o_proj / down at the folded crossing, verify rows): tp.cl's folded
// tp_send as this linear's tail (tp_fold_send.h), the grid split-K int4 form only; every other binary leaves it unset.
#ifndef TP_FOLD_SEND
#define TP_FOLD_SEND 0
#endif
#if TP_FOLD_SEND
#if SPLITK || LAYOUT > 1 || defined(QKV_NKV) || defined(GATE)
#error "gemm_sm TP_FOLD_SEND: the grid split-K int4 form"
#endif
#define WG_COLS (SG * NSGN)
#include "tp_fold_send.h"
#endif
// GEMV_TP_SEND (Qwen3.8-Flash-Next tp's out_proj / o_proj in the 16-row list): gemv.cl's GEMV_TP_SEND tail - each
// work-group's columns of slice s (64, or 32 under the in-work-group split-K) are one chunk of the crossing a row,
// written to `out` and to the peer's landing ([S][M][N], TP_MROWS rows), then one stamp line and one flag for all its
// rows (tp_send_stamps); tp.cl's tp_sum under TP_WIRE_COLS 32 waits for them. The int4 forms only; every other binary
// leaves it unset.
#ifndef GEMV_TP_SEND
#define GEMV_TP_SEND 0
#endif
#if GEMV_TP_SEND
#if (LAYOUT > 1 && LAYOUT != 4) || SPLITK == 2 || TP_FOLD_SEND || defined(QKV_NKV) || defined(GATE) || INK_ATTN_POST
#error "gemm_sm GEMV_TP_SEND: the int4 forms and the int8 GPTQ one (LAYOUT 4)"
#endif
#ifndef TP_MROWS
#define TP_MROWS 8
#endif
#if M > TP_MROWS
#error "gemm_sm GEMV_TP_SEND: M <= TP_MROWS (the landing's rows)"
#endif
#define DATA_WORDS (S * TP_MROWS * N)
#define J_CHUNKS ((N / (SG * NSGN)) * S * TP_MROWS)
#include "tp_wire.h"
// After the work-group's stores to the landing: chunk c's stamp line, then (lane 0) its flag - one of each for all
// the chunk's rows, at row 0's j (every row's call number is the same: tp_next keeps a chunk's rows level), which
// tp.cl's TP_WIRE_COLS 32 tp_sum waits on for every row.
inline void tp_send_stamps(__global uint* land, __local const uint* s_n, uint c) {
  const uint lid = get_local_id(0);
  const uint t = s_n[0];
  if (lid < TP_TRAILER_STRIDE) land[TRAILER(t & 1u, c * TP_MROWS) + lid] = t;
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    *(volatile __global uint*)(land + FLAG(t & 1u, c * TP_MROWS)) = t;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  }
}
#endif
// NORM_X (Qwen3.8's linears after a residual norm - qkv||z, q||k||v, gate||up, one card's and a tp card's rows): the
// norm's finish (prep.cl prep_norm_finish) in the activation load. `x` is then the folded residual rows (prep_res_fold's
// or tp_res_fold's `resid`) and two arguments follow `out`: the fold's NORM_G sums of squares a row ([NORM_G][M]) and
// the fp32 (1 + w) weight. Every lane takes a row's rstd as the finish does (the NORM_G sums in ascending order,
// 1 / sqrt(mean + 1e-6)) and loads x as rne_bf16(f32(resid) x rstd x w), the finish's chain, so the DPAS operands - and
// the output - are bitwise the plain build's over the finish's x.
// NORM_X_OUT (qkv||z, whose x a||b reads next): a third argument, the x rows, written as the finish writes them - k-group
// g's 64 columns by the first column sub-group of work-group g (a work-group for every k-group).
// SILU_OUT (one card's gate||up, the 2x8 work-group): prep_silu_mul's chain at SILU_S 1 as the epilogue. The work-group's
// two column sub-groups hold a 16-column gate block and its up block (the loader's 16-column interleave), so it writes
// the block's 16 bf16 activations silu(g) x u into `out`, read as ushort [M][N / 2], in place of the one slice.
#ifndef NORM_X
#define NORM_X 0
#endif
#ifndef NORM_X_OUT
#define NORM_X_OUT 0
#endif
#ifndef SILU_OUT
#define SILU_OUT 0
#endif
#ifndef NORM_G
#define NORM_G 20
#endif
#if NORM_X && (LAYOUT > 1 || XA2D || defined(QKV_NKV) || defined(GATE) || TP_FOLD_SEND || GEMV_TP_SEND)
#error "gemm_sm NORM_X: the int4 forms with the plain row read"
#endif
#if (NORM_X_OUT || SILU_OUT) && !NORM_X
#error "gemm_sm NORM_X_OUT / SILU_OUT: with NORM_X"
#endif
#if NORM_X_OUT && (N / (SG * NSGN * NT)) < G
#error "gemm_sm NORM_X_OUT: a work-group for every k-group"
#endif
#if SILU_OUT && (SPLITK != 1 || NSGN != 2 || NT != 1)
#error "gemm_sm SILU_OUT: the 2x8 work-group, one gate and one up tile"
#endif
#if NORM_X
#include "bf16.h"
#endif
#if SILU_OUT
// prep.cl's silu_f32, token for token
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }
#endif

#if SPLITK && LAYOUT == 3
#error "gemm_sm: the 2-bit form has no in-work-group split-K"
#endif
#if DEQ && (LAYOUT == 2 || LAYOUT == 4)
#error "gemm_sm: DEQ is an int4 knob"
#endif
#if GEMV_KMAJOR && LAYOUT != 2
#error "gemm_sm: GEMV_KMAJOR is the int8 form's (LAYOUT 2) only"
#endif

// Component r of a float8 (r is a compile-time constant once the loops unroll).
inline float f8(float8 v, int r) {
  switch (r) {
    case 0: return v.s0; case 1: return v.s1; case 2: return v.s2; case 3: return v.s3;
    case 4: return v.s4; case 5: return v.s5; case 6: return v.s6; default: return v.s7;
  }
}

#if LAYOUT == 2
// A small integer (|v| <= 127) as bf16 bits: exact, the float's low 16 bits are zero.
inline uint int_bf16_hi(int v) { return as_uint((float)v) & 0xFFFF0000u; }
inline uint int_bf16_lo(int v) { return as_uint((float)v) >> 16; }
#else
// One int4 nibble (index i of the word: k = 8 j + i) as the bf16 integer q - 8, in the low 16 bits
// (lo) or the high 16 bits (hi) of the result.
#if DEQ == 0
inline int nib_s(uint word, uint i) { return ((int)((word ^ 0x88888888u) << (28u - 4u * i))) >> 28; }
inline uint nib_lo(uint word, uint i) { return as_uint((float)nib_s(word, i)) >> 16; }
inline uint nib_hi(uint word, uint i) { return as_uint((float)nib_s(word, i)) & 0xFFFF0000u; }
#else
inline float nib_f(uint word, uint i) {
  return as_float((0x4300u | ((word >> (4u * i)) & 0xFu)) << 16) - 136.0f;
}
inline uint nib_lo(uint word, uint i) { return as_uint(nib_f(word, i)) >> 16; }
inline uint nib_hi(uint word, uint i) { return as_uint(nib_f(word, i)) & 0xFFFF0000u; }
#endif
// Nibbles 2p (low k) and 2p + 1 as one bf16 pair: the DPAS B operand's per-lane dword.
inline int pair_bf16(uint word, uint p) {
  return (int)(nib_hi(word, 2u * p + 1u) | nib_lo(word, 2u * p));
}
#if LAYOUT == 4
// int8 codes 2p (low k) and 2p + 1 of a word as one bf16 pair of q - 128 (|v| <= 128: exact in bf16).
inline int pair_i8(uint word, uint p) {
  const uint u = word ^ 0x80808080u;
  const int lo = ((int)(u << (24u - 16u * p))) >> 24, hi = ((int)(u << (16u - 16u * p))) >> 24;
  return (int)((as_uint((float)hi) & 0xFFFF0000u) | (as_uint((float)lo) >> 16));
}
#define WPG 16   /* a k-group's words of a column */
#else
#define WPG 8
#endif
#endif

#if LAYOUT == 3
// a 2-bit code c (index i of the word) as the bf16 c - 1.5 (exact), and codes 2p, 2p + 1 as the
// B operand's dword (low k in the low half).
#define TILE2_U32 72   /* 16 lanes x 4 words of 16 codes, then 16 f16 scales */
inline uint c2_bits(uint word, uint i) { return as_uint((float)((word >> (2u * i)) & 3u) - 1.5f); }
inline int pair2(uint word, uint p) {
  return (int)((c2_bits(word, 2u * p + 1u) & 0xFFFF0000u) | (c2_bits(word, 2u * p) >> 16));
}
// DEQ 1: the codes as bf16 1 + c / 4 (the codes OR'd into 1.0's mantissa, both halves at once) and
// c - 1.5 = 4 (1 + c / 4) - 5.5 taken after the DPAS: the group's 4 x DPAS(a, b') - 5.5 x DPAS(a, ones), then the
// scale. Fewer instructions a code than pair2's convert; unlike int4's DEQ another rounding, so not bitwise DEQ 0.
inline int pair2m(uint word, uint p) {
  const uint n = word >> (4u * p);
  return (int)(0x3F803F80u | ((n & 3u) << 5) | ((n & 12u) << 19));
}
#if DEQ
#define PAIR2(w, p) pair2m(w, p)
#else
#define PAIR2(w, p) pair2(w, p)
#endif
#endif

// The A operand of k16 step d for row block rb: lane l holds row (rb*8 + r)'s element 16 d + l in .s(r).
#define A_OPERAND(a, xa, rb, d)                                                                    \
  a.s0 = xa[(rb) * 8 + 0][d]; a.s1 = xa[(rb) * 8 + 1][d]; a.s2 = xa[(rb) * 8 + 2][d];              \
  a.s3 = xa[(rb) * 8 + 3][d]; a.s4 = xa[(rb) * 8 + 4][d]; a.s5 = xa[(rb) * 8 + 5][d];              \
  a.s6 = xa[(rb) * 8 + 6][d]; a.s7 = xa[(rb) * 8 + 7][d];

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
#if LAYOUT == 2
__kernel void gemm_sm_i8w(__global const uchar* restrict w,
                          __global const float* restrict scales,
                          __global const ushort* restrict x,
                          __global float* restrict out
#if INK_ATTN_POST
                          , __global const float* history, __global const float* taps,
                            __global const float* residual, __global float* next
#ifdef BATCH_ROWS
                          , __global const uint* rows, uint hist_stride
#endif
#endif
#if QKV_NKV
                          , __global const uchar* wk, __global const float* sk, __global const ushort* xk, __global float* ok
                          , __global const uchar* wv, __global const float* sv, __global const ushort* xv, __global float* ov
#if INK_ATTN_PROJECTIONS
                          , __global const uchar* wg, __global const float* sgate, __global float* og
                          , __global const uchar* wr, __global const float* sr, __global float* orr
                          , __global const uchar* ws, __global const float* ss, __global float* os
#endif
#endif
                          GATE_ARG) {
#else
__kernel void gemm_sm(__global const uint* restrict w,
                      __global const half* restrict scales,
                      __global const ushort* restrict x,
                      __global float* restrict out GATE_ARG
#if TP_FOLD_SEND
                      , __global uint* land, __global uint* ctr, __global float* own
#endif
#if GEMV_TP_SEND
                      , __global uint* land, __global uint* ctr
#endif
#if NORM_X
                      , __global const float* restrict sumsq, __global const float* restrict norm_w
#endif
#if NORM_X_OUT
                      , __global ushort* restrict x_out
#endif
                      ) {
#endif
  GATE_RETURN
#if QKV_NKV
  uint group = get_group_id(0);
  uint columns = N;
  const uint cols_per_group = SG * NSGN;
#if INK_ATTN_PROJECTIONS
  const uint block = cols_per_group;
  const uint qkv_groups = (N + 2 * QKV_NKV) / block;
  if (group >= qkv_groups) {
    group -= qkv_groups;
    if (group < N / block) {
      w = wg; scales = sgate; out = og;
    } else {
      group -= N / block;
      if (group < INK_REL_N / block) {
        columns = INK_REL_N;
        w = wr; scales = sr; out = orr;
      } else {
        group -= INK_REL_N / block;
        columns = 64;
        w = ws; scales = ss; out = os;
      }
    }
  } else
#endif
  if (group >= N / cols_per_group) {
    group -= N / cols_per_group;
    if (group < QKV_NKV / cols_per_group) {
      w = wk; scales = sk; x = xk; out = ok;
    } else {
      group -= QKV_NKV / cols_per_group;
      w = wv; scales = sv; x = xv; out = ov;
    }
    columns = QKV_NKV;
  }
#endif
  const uint lane = get_sub_group_local_id();
  const uint sg = get_sub_group_id();
  const uint col_sg = sg % NSGN;
  const uint ks = sg / NSGN;
#if QKV_NKV
  const uint n_tile = group * NSGN + col_sg;
#else
  const uint n_tile = (get_group_id(0) * NSGN + col_sg) * NT;   // this sub-group's first tile (NT of them)
#endif
  const uint n0 = n_tile * SG;
  const uint n = n0 + lane;
  const uint s = get_group_id(1);
  const uint gbase = s * G_PER_S + ks;
#if NORM_X
  // prep_norm_finish's rstd of each row
  float rstd[ROWS];
  for (int r = 0; r < ROWS; ++r) {
    rstd[r] = 0.f;
    if (r < M) {
      float total = 0.f;
      for (uint q = 0; q < NORM_G; ++q) total += sumsq[(size_t)q * M + r];
      const float mean = total / (float)K;
      rstd[r] = 1.0f / sqrt(mean + 1e-6f);
    }
  }
#endif

  float8 acc[NT * RB];   // tile t's row block rb at t RB + rb
  for (int e = 0; e < NT * RB; ++e) acc[e] = (float8)0.0f;
#if SPLITK == 2 && ORD_ROUNDS
  // [round parity][K-slice sub-group][column sub-group][row block][lane]: a round's KSL groups (header, ORD_ROUNDS)
  __local float8 term[2][KSL][NSGN][RB][SG];
  __local float term_scale[2][KSL][NSGN][SG];
#elif SPLITK == 2
  // [group of the slice][column sub-group][row block][lane]: each group's DPAS sum, and its scale, for the ordered chain
  __local float8 term[G_PER_S][NSGN][RB][SG];
  __local float term_scale[G_PER_S][NSGN][SG];
#endif
#if I8_AHEAD
  char16 wn[4];
  for (int d = 0; d < 4; ++d) wn[d] = as_char16(intel_sub_group_block_read_uc16(I8_G(gbase, d)));
#endif
#if WPF
  // the tiles of the sub-group's first group; the walk reads each next group's while this one's DPAS run
  uint8 wnb[NT];
  ushort wns[NT];
  for (int t = 0; t < NT; ++t) {
    __global const uint* tile = w + ((size_t)(n_tile + t) * G + gbase) * TILE_U32;
    wnb[t] = intel_sub_group_block_read8(tile);
    wns[t] = intel_sub_group_block_read_us((__global const ushort*)(tile + 128));
  }
#endif
#if LAYOUT == 0 && BLK2D && SPLITK != 2 && NT == 1 && !defined(QKV_NKV)
#define L0_WPF 1
#else
#define L0_WPF 0
#endif
#if L0_WPF
  uint wn0[8];
  intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)w, (int)(N * 4u), (int)(K / 8u),
                                            (int)(N * 4u), (int2)((int)n0, (int)(gbase * 8u)), wn0);
  float wns0 = (float)scales[(size_t)gbase * N + n];
#endif

  for (uint i = 0; i < G_PER_SG; ++i) {
    const uint g = gbase + i * KSL;
#if XA2D
    // ---- the activation rows of this group: [row block][8 d + r], row rb 8 + r of k16 step d, this lane's k ------
    ushort xr[RB][32];
    for (int rb = 0; rb < RB; ++rb) {
      intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)x, (int)(K * 2u), (int)M, (int)(K * 2u),
                                                (int2)((int)(g * GROUP), rb * 8), &xr[rb][0]);
      intel_sub_group_2d_block_read_16b_8r16x2c((__global void*)x, (int)(K * 2u), (int)M, (int)(K * 2u),
                                                (int2)((int)(g * GROUP + 32u), rb * 8), &xr[rb][16]);
    }
#define A_OP(a, rb, d) a = as_short8(vload8(d, xr[rb]));
#else
    // ---- the activation rows of this group: [row][k16 step], lane l = element 16 d + l -------
    ushort xa[ROWS][4];
#if NORM_X
    // the norm weight of this lane's four k (16 d + lane), the same for every row
    float nw[4];
    for (int d = 0; d < 4; ++d) nw[d] = norm_w[g * GROUP + d * SG + lane];
#endif
    for (int r = 0; r < ROWS; ++r) {
      ushort4 v = (ushort4)0;
      if (r < M) v = intel_sub_group_block_read_us4(x + (size_t)r * K + g * GROUP);
#if NORM_X
      if (r < M) {
        v.s0 = rne_bf16(bf16f(v.s0) * rstd[r] * nw[0]);
        v.s1 = rne_bf16(bf16f(v.s1) * rstd[r] * nw[1]);
        v.s2 = rne_bf16(bf16f(v.s2) * rstd[r] * nw[2]);
        v.s3 = rne_bf16(bf16f(v.s3) * rstd[r] * nw[3]);
      }
#endif
      xa[r][0] = v.s0; xa[r][1] = v.s1; xa[r][2] = v.s2; xa[r][3] = v.s3;
    }
#if NORM_X_OUT
    if (col_sg == 0 && g == get_group_id(0))
      for (int r = 0; r < M; ++r)
        intel_sub_group_block_write_us4(x_out + (size_t)r * K + g * GROUP,
                                        (ushort4)(xa[r][0], xa[r][1], xa[r][2], xa[r][3]));
#endif
#define A_OP(a, rb, d) A_OPERAND(a, xa, rb, d)
#endif
#if LAYOUT == 2
    // ---- int8: four 256-byte [16 k][16 n] tiles, k16 steps 4 g .. 4 g + 3 -------------------
#if GEMV_KMAJOR
#define I8_TILE(d) (w + I8_AT(g * 4u + (d), n_tile) * 256u)
#else
    __global const uchar* tile = w + ((size_t)n_tile * (K / 16) + g * 4u) * 256u;
#define I8_TILE(d) (tile + (d) * 256)
#endif
    for (int d = 0; d < 4; ++d) {
#if I8_AHEAD
      const char16 c = wn[d];
      if (i + 1 < G_PER_SG) wn[d] = as_char16(intel_sub_group_block_read_uc16(I8_G(g + KSL, d)));
#else
      const char16 c = as_char16(intel_sub_group_block_read_uc16(I8_TILE(d)));
#endif
      int8 b;
      b.s0 = (int)(int_bf16_hi(c.s1) | int_bf16_lo(c.s0));
      b.s1 = (int)(int_bf16_hi(c.s3) | int_bf16_lo(c.s2));
      b.s2 = (int)(int_bf16_hi(c.s5) | int_bf16_lo(c.s4));
      b.s3 = (int)(int_bf16_hi(c.s7) | int_bf16_lo(c.s6));
      b.s4 = (int)(int_bf16_hi(c.s9) | int_bf16_lo(c.s8));
      b.s5 = (int)(int_bf16_hi(c.sb) | int_bf16_lo(c.sa));
      b.s6 = (int)(int_bf16_hi(c.sd) | int_bf16_lo(c.sc));
      b.s7 = (int)(int_bf16_hi(c.sf) | int_bf16_lo(c.se));
      for (int rb = 0; rb < RB; ++rb) {
        short8 a;
        A_OP(a, rb, d)
        acc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, acc[rb]);
      }
    }
#elif LAYOUT == 3
    // ---- 2-bit: the group's four u32 rows of this lane's column (word d = k 16 d .. 16 d + 15) and its scale --
    __global const uint* tile = w + ((size_t)n_tile * G + g) * TILE2_U32;
    const uint4 blk = intel_sub_group_block_read4(tile);
    const float scale = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tile + 64)));
    float8 gacc[RB];
    for (int rb = 0; rb < RB; ++rb) gacc[rb] = (float8)0.0f;
#if DEQ && ROWSUM
    // the group's rows' DPAS(a, ones) sums, the same for every column: read from `scales` ([G][ROWS] fp32)
    float8 sacc[RB];
    for (int rb = 0; rb < RB; ++rb) sacc[rb] = vload8(0, (__global const float*)scales + (size_t)g * ROWS + rb * 8);
#elif DEQ
    float8 sacc[RB];
    for (int rb = 0; rb < RB; ++rb) sacc[rb] = (float8)0.0f;
#endif
    for (int d = 0; d < 4; ++d) {
      const uint w0 = d == 0 ? blk.s0 : d == 1 ? blk.s1 : d == 2 ? blk.s2 : blk.s3;
      int8 b;
      b.s0 = PAIR2(w0, 0); b.s1 = PAIR2(w0, 1); b.s2 = PAIR2(w0, 2); b.s3 = PAIR2(w0, 3);
      b.s4 = PAIR2(w0, 4); b.s5 = PAIR2(w0, 5); b.s6 = PAIR2(w0, 6); b.s7 = PAIR2(w0, 7);
      for (int rb = 0; rb < RB; ++rb) {
        short8 a;
        A_OP(a, rb, d)
        gacc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, gacc[rb]);
#if DEQ && !ROWSUM
        sacc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, (int8)(0x3F803F80), sacc[rb]);
#endif
      }
    }
#if DEQ
    for (int rb = 0; rb < RB; ++rb) acc[rb] += (gacc[rb] * 4.0f - sacc[rb] * 5.5f) * scale;
#else
    for (int rb = 0; rb < RB; ++rb) acc[rb] += gacc[rb] * scale;
#endif
#else
    // ---- int4: per tile of the sub-group (n_tile + t, column n + 16 t), the group's eight u32 rows of this lane's
    // column and its scale
    for (int t = 0; t < NT; ++t) {
      uint wv[WPG];
      float scale;
#if LAYOUT == 4
      for (int j = 0; j < 16; ++j) wv[j] = w[(size_t)(g * 16 + j) * N + n + t * SG];
      scale = (float)scales[(size_t)g * N + n + t * SG];
#elif LAYOUT == 0
#if L0_WPF
      for (int j = 0; j < 8; ++j) wv[j] = wn0[j];
      scale = wns0;
      if (i + 1 < G_PER_SG) {
        const uint gn = g + KSL;
        intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)w, (int)(N * 4u), (int)(K / 8u),
                                                  (int)(N * 4u), (int2)((int)n0, (int)(gn * 8u)), wn0);
        wns0 = (float)scales[(size_t)gn * N + n];
      }
#else
#if BLK2D
      intel_sub_group_2d_block_read_32b_8r16x1c((__global void*)w, (int)(N * 4u), (int)(K / 8u),
                                                (int)(N * 4u), (int2)((int)(n0 + t * SG), (int)(g * 8u)), wv);
#else
      for (int j = 0; j < 8; ++j) wv[j] = w[(size_t)(g * 8 + j) * N + n + t * SG];
#endif
      scale = (float)scales[(size_t)g * N + n + t * SG];
#endif
#else
#if WPF
      const uint8 blk = wnb[t];
      scale = (float)as_half(wns[t]);
      if (i + 1 < G_PER_SG) {
        __global const uint* next = w + ((size_t)(n_tile + t) * G + g + KSL) * TILE_U32;
        wnb[t] = intel_sub_group_block_read8(next);
        wns[t] = intel_sub_group_block_read_us((__global const ushort*)(next + 128));
      }
#else
      __global const uint* tile = w + ((size_t)(n_tile + t) * G + g) * TILE_U32;
      const uint8 blk = intel_sub_group_block_read8(tile);
      scale = (float)as_half(intel_sub_group_block_read_us((__global const ushort*)(tile + 128)));
#endif
      wv[0] = blk.s0; wv[1] = blk.s1; wv[2] = blk.s2; wv[3] = blk.s3;
      wv[4] = blk.s4; wv[5] = blk.s5; wv[6] = blk.s6; wv[7] = blk.s7;
#endif
      // Dequantised once into the B operand, used by every row block; the group's DPAS chain from
      // zero, then the g64 scale in fp32 (the checkpoint's semantics - no scale folded into bf16).
      float8 gacc[RB];
      for (int rb = 0; rb < RB; ++rb) gacc[rb] = (float8)0.0f;
      for (int d = 0; d < 4; ++d) {
#if LAYOUT == 4   // k16 step d: words 4 d .. 4 d + 3 (k 16 d .. 16 d + 15), two bf16 pairs a word
        int8 b;
        b.s0 = pair_i8(wv[4 * d], 0); b.s1 = pair_i8(wv[4 * d], 1); b.s2 = pair_i8(wv[4 * d + 1], 0);
        b.s3 = pair_i8(wv[4 * d + 1], 1); b.s4 = pair_i8(wv[4 * d + 2], 0); b.s5 = pair_i8(wv[4 * d + 2], 1);
        b.s6 = pair_i8(wv[4 * d + 3], 0); b.s7 = pair_i8(wv[4 * d + 3], 1);
#else
        const uint w0 = wv[2 * d], w1 = wv[2 * d + 1];
        int8 b;
        b.s0 = pair_bf16(w0, 0); b.s1 = pair_bf16(w0, 1); b.s2 = pair_bf16(w0, 2); b.s3 = pair_bf16(w0, 3);
        b.s4 = pair_bf16(w1, 0); b.s5 = pair_bf16(w1, 1); b.s6 = pair_bf16(w1, 2); b.s7 = pair_bf16(w1, 3);
#endif
        for (int rb = 0; rb < RB; ++rb) {
          short8 a;
          A_OP(a, rb, d)
          gacc[rb] = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, gacc[rb]);
        }
      }
#if SPLITK == 2 && ORD_ROUNDS
      for (int rb = 0; rb < RB; ++rb) term[i & 1][ks][col_sg][rb][lane] = gacc[rb];
      term_scale[i & 1][ks][col_sg][lane] = scale;
      barrier(CLK_LOCAL_MEM_FENCE);
      if (ks == 0)   // round i's groups i KSL .. i KSL + KSL - 1, in group order
        for (uint j = 0; j < KSL; ++j) {
          const float sc = term_scale[i & 1][j][col_sg][lane];
          for (int rb = 0; rb < RB; ++rb) acc[rb] += term[i & 1][j][col_sg][rb][lane] * sc;
        }
#elif SPLITK == 2
      for (int rb = 0; rb < RB; ++rb) term[g - s * G_PER_S][col_sg][rb][lane] = gacc[rb];
      term_scale[g - s * G_PER_S][col_sg][lane] = scale;
#else
      for (int rb = 0; rb < RB; ++rb) acc[t * RB + rb] += gacc[rb] * scale;
#endif
    }
#endif
  }
#if SPLITK == 2 && ORD_ROUNDS
  if (ks != 0) return;
#elif SPLITK == 2
  barrier(CLK_LOCAL_MEM_FENCE);
  if (ks != 0) return;
  for (uint gi = 0; gi < G_PER_S; ++gi) {
    const float scale = term_scale[gi][col_sg][lane];
    for (int rb = 0; rb < RB; ++rb) acc[rb] += term[gi][col_sg][rb][lane] * scale;
  }
#endif

  // ---- the end of the K walk: acc[t RB + rb].s(r) = row rb*8 + r, column n + 16 t -------------
#if SPLITK == 1
  __local float red[KSL][NSGN * NT][ROWS][SG];
#if GEMV_TP_SEND
  const uint c = s * (N / (SG * NSGN)) + get_group_id(0);
  __local uint s_n[M];
  if (get_local_id(0) == 0)
    for (uint m = 0; m < M; ++m) s_n[m] = tp_next(ctr, c, m);
#endif
  for (int t = 0; t < NT; ++t)
    for (int rb = 0; rb < RB; ++rb)
      for (int r = 0; r < 8; ++r) red[ks][col_sg * NT + t][rb * 8 + r][lane] = f8(acc[t * RB + rb], r);
  barrier(CLK_LOCAL_MEM_FENCE);
#if SILU_OUT
  // a row a sub-group: the gate column (column sub-group 0's) and the up column (1's) summed over the K slices as below,
  // then prep_silu_mul's chain at SILU_S 1, its 0.f + the slice included
  for (uint e = sg; e < M; e += KSL * NSGN) {
    float vg = red[0][0][e][lane], vu = red[0][1][e][lane];
    for (uint j = 1; j < KSL; ++j) {
      vg += red[j][0][e][lane];
      vu += red[j][1][e][lane];
    }
    float ga = 0.f, ua = 0.f;
    ga += vg;
    ua += vu;
    const ushort g_b = rne_bf16(ga), u_b = rne_bf16(ua);
    const ushort s_b = rne_bf16(silu_f32(bf16f(g_b)));
    ((__global ushort*)out)[(size_t)e * (N / 2) + get_group_id(0) * SG + lane] = rne_bf16(bf16f(s_b) * bf16f(u_b));
  }
#else
  for (uint e = ks; e < M; e += KSL)
  for (int t = 0; t < NT; ++t) {
    float v = red[0][col_sg * NT + t][e][lane];
    for (uint j = 1; j < KSL; ++j) v += red[j][col_sg * NT + t][e][lane];
#if LAYOUT == 2
    v *= scales[n];
#endif
    out[((size_t)s * M + e) * N + n + t * SG] = v;
#if GEMV_TP_SEND
    land[(s_n[e] & 1u) * DATA_WORDS + ((size_t)s * M + e) * N + n] = as_uint(v);
#endif
#if INK_ATTN_POST
    {
      // Inkling's o_proj at one row: gemv_i8w.cl INK_ATTN_POST's output convolution and partial
      // sum, on this column's value.
#pragma OPENCL FP_CONTRACT OFF
      float sum = 0.f;
#ifdef BATCH_ROWS
      // row e's run's rows before it, up to the convolution's 3 (ink_glue.cl run_back); the taps before them its
      // request's history, chronological
      const uint req = rows[e * BROW_WORDS + BROW_SLOT];
      uint back = 0;
      while (back < min(e, 3u) && rows[(e - back - 1u) * BROW_WORDS + BROW_SLOT] == req) ++back;
      __global const float* hist = history + (size_t)req * hist_stride;
      for (uint tap = 0; tap < 3; ++tap) {
        float prev;
        if (tap + back < 3u) {
          prev = hist[(tap + back) * N + n];
        } else {   // row e + tap - 3's value of this column: the slices in `out`'s order, then the column's scale
          const uint r = e + tap - 3u;
          prev = red[0][col_sg * NT + t][r][lane];
          for (uint j = 1; j < KSL; ++j) prev += red[j][col_sg * NT + t][r][lane];
          prev *= scales[n];
        }
        sum += taps[n * 4 + tap] * prev;
      }
      sum += taps[n * 4 + 3] * v;
      const size_t o = (size_t)e * N + n;
      next[o] = (v + sum) / sqrt(5.f) + (residual ? residual[o] : 0.f);
#else
      for (uint tap = 0; tap < 3; ++tap) sum += taps[n * 4 + tap] * history[tap * N + n];
      sum += taps[n * 4 + 3] * v;
      next[n] = (v + sum) / sqrt(5.f) + (residual ? residual[n] : 0.f);
#endif
    }
#endif
  }
#endif
#if GEMV_TP_SEND
  tp_send_stamps(land, s_n, c);
#endif
#elif GEMV_TP_SEND
  // tp_send for the chunks (c, m), m < M: the call numbers, each row's 64 words here and in the peer's landing, the
  // stamp lines, the flags (gemv.cl's tail).
  const uint lid = get_local_id(0);
  const uint c = s * (N / (SG * NSGN)) + get_group_id(0);
  __local uint s_n[M];
  if (lid == 0)
    for (uint m = 0; m < M; ++m) s_n[m] = tp_next(ctr, c, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (int rb = 0; rb < RB; ++rb)
    for (int r = 0; r < 8; ++r) {
      const int m = rb * 8 + r;
      if (m < M) {
        const size_t e = ((size_t)s * M + m) * N + n;
        const float v = f8(acc[rb], r);
        out[e] = v;
        land[(s_n[m] & 1u) * DATA_WORDS + e] = as_uint(v);
      }
    }
  tp_send_stamps(land, s_n, c);
#else
#if LAYOUT == 2
  const float cs = scales[n];
#endif
  for (int rb = 0; rb < RB; ++rb)
    for (int r = 0; r < 8; ++r) {
      const int m = rb * 8 + r;
      if (m < M) {
#if LAYOUT == 2
#if QKV_NKV
        out[(size_t)m * columns + n] = f8(acc[rb], r) * cs;
#else
        out[(size_t)m * N + n] = f8(acc[rb], r) * cs;
#endif
#else
        for (int t = 0; t < NT; ++t) out[((size_t)s * M + m) * N + n + t * SG] = f8(acc[t * RB + rb], r);
#endif
      }
    }
#if TP_FOLD_SEND
  __local uint tpf[TPF_LOCAL];
  tp_fold_send(out, land, ctr, own, tpf);
#endif
#endif
}

#if ROWSUM
#if LAYOUT != 3 || !DEQ
#error "gemm_sm ROWSUM: the 2-bit form's magic dequant"
#endif
// row block rb's DPAS(a, ones) sums of group g (k16 steps 0..3 from zero, gemm_sm's A operands): every lane's float8 is
// the same (the B operand is ones), lane 0 stores it at sums[g ROWS + 8 rb ..]
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG, 1, 1)))
__kernel void gemm_sm_rowsum(__global const ushort* restrict x, __global float* restrict sums) {
  const uint g = get_group_id(0), rb = get_group_id(1), lane = get_sub_group_local_id();
  float8 sacc = (float8)0.0f;
  for (int d = 0; d < 4; ++d) {
    ushort a8[8];
    for (int r = 0; r < 8; ++r) {
      const uint row = rb * 8 + r;
      a8[r] = row < M ? x[(size_t)row * K + g * 64 + d * SG + lane] : (ushort)0;
    }
    const short8 a = (short8)(a8[0], a8[1], a8[2], a8[3], a8[4], a8[5], a8[6], a8[7]);
    sacc = intel_sub_group_bf16_bf16_matrix_mad_k16(a, (int8)(0x3F803F80), sacc);
  }
  if (lane == 0) vstore8(sacc, 0, sums + (size_t)g * ROWS + rb * 8);
}
#endif
