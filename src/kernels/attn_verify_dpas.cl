// attn_verify_dpas.cl - the verify step's attention on DPAS, in v2's blocking and partials.
//
// `attn_verify_dpas` (bf16 KV) / `attn_verify_dpas_kv8` (int8 KV, KV8 = 1) stand in for attn_v2.cl's
// `attn_decode_v2` / kv8.cl's `attn_decode_v2_kv8` in an M >= 2 verify list when the capture's rule
// (src/runtime/verify_attn.h) says so. They read the same attn_q and KV cache and write the SAME
// partials, so the reduce is the existing `attn_reduce_v2` (`attn_reduce_v2_kv8`) of the
// `attn_v2_M<M>_T32[_KV8]` binary - no new reduce:
//
//   attn_verify_dpas(ctrl, attn_q, kv_k, kv_v, attn_part)                         grid (4, TGT)
//   attn_verify_dpas_kv8(ctrl, attn_q, kv_k, k_scale, kv_v, v_scale, attn_part)   grid (4, TGT)
//     attn_part fp32 [24][TGT][M][258] {mx (natural log), sm, acc[256]} - attn_v2.cl's meaning
//
// ---------------------------------------------------------------------------------------------
// v2's blocking, exactly (attn_v2.cl's header, change 1)
// ---------------------------------------------------------------------------------------------
// Row m of a launch at pos attends to keys [0, pos + m]. Its stride is ppw(pos + m + 1); the rows
// of one launch have at most two strides: rows [0, msplit) at s0 and [msplit, n_act) at s1. For
// row group g (stride s, keys [0, end), end = pos + its last row + 1) work-group (j, blk) walks
// positions [blk s, min((blk + 1) s, end)) - the positions attn_decode_v2 walks for those rows - and
// writes the partial of (q head, blk, m) for every row of the group. attn_reduce_v2 reads row m's
// nb = (pos + m) / ppw(pos + m + 1) + 1 blocks, each of which starts at or before pos + m.
//
// ---------------------------------------------------------------------------------------------
// Inside a work-group
// ---------------------------------------------------------------------------------------------
// The 6 x M (q head, row) pairs of kv head j are the DPAS A rows, 8 to a row block (rb):
//   PACK_H = 1 (`h`, pf_flash_attn's packing): one q head's rows m = 8 i .. 8 i + 7 per row block,
//              RB = 6 ceil(M / 8) blocks (A rows past M are empty);
//   PACK_H = 0 (`g`): the pairs p = qhl M + m packed 8 to a block, RB = ceil(6 M / 8).
// Sub-group s: slice k = s / (RB DS), row block rb = (s / DS) % RB, dim half ds = s % DS, where
// DS = 256 / DSPLIT sub-groups share a row block's scores and own DSPLIT output dims each.
// A walk's tiles are KT keys anchored at the block start: tile i = [bstart + i KT, + KT) (KT divides
// 64, so a tile never crosses the block's end); slice k takes tiles i = k, k + KS, k + 2 KS, ...
// Per tile (pf_flash_attn.cl's idioms):
//   S (8 rows x 16 keys per key atom) = sum over 16 dim atoms of DPAS(q atom, K^T atom): q from SLM
//     (bf16, staged once), K^T by the transposed 32-bit 2D block read, surface height `end` (KV8: the
//     same read over the int8 rows, 16 keys x 32 dims a message, each byte widened to its exact bf16);
//   QSPLIT = 1: q = hi + lo, hi = rne_bf16(q), lo = rne_bf16(q - hi), two DPAS per atom (hi first) -
//     ~16 significant bits of q, against fp32 q in v2; QSPLIT = 0: hi alone (prefill's rounding);
//   s = S * 1/16 (KV8: (S * k_scale) * 1/16); a row's keys past its bound pos + m, and every key of a
//     row outside the group being walked, are -INF;
//   online softmax per row in fp32 with `exp`: mnew = max(m, max over the tile's keys);
//     when mnew = -INF the row has seen no key yet and the tile is skipped whole (corr 1, p 0 - as
//     v2's waves: exp(-INF - -INF) is the only NaN); else corr = exp(m - mnew), p = exp(s - mnew);
//     sm = sm corr + sum p (fp32 p), O = O corr + P V with P = rne_bf16(p) (KV8: rne_bf16(p v_scale))
//     as the DPAS A operand - S's layout, so P goes to PV with no data movement; V by the
//     VNNI-transform 2D read (KV8: the 8-bit transform read, key pairs widened to exact bf16);
//   PSPLIT = 1: P = hi + lo like q's (QSPLIT), two DPAS per key atom pair (hi first) - ~16 significant
//     bits of p; PSPLIT = 0: hi alone. Production builds take 1: P's
//     bf16 rounding (2^-9 a weight) is not averaged away on real heads - their blocks' P V partly
//     cancel in the merge, so a row's error grows to 1 - cos ~2e-5 against fp64 (v2: ~1e-8), enough over
//     16 FA layers to move a verify row's argmax. Random-data tests (cos ~0.99999 either way) cannot see it.
// The KS slices of a row block merge in SLM in slice order 0, 1, ..., KS - 1 (attn_reduce_v2's
// formulas: nmx = max; a = exp(m_a - nmx), b = exp(m_b - nmx); sm = fma(sm_a, a, sm_b b),
// acc = fma(acc_a, a, acc_b b); both -INF: unchanged), the last slice writing the partial.
//
// ---------------------------------------------------------------------------------------------
// PAIR = 1 (who computes what - every value, operand and order is as above)
// ---------------------------------------------------------------------------------------------
// KT 32, DSPLIT 128 (two key atoms a tile, two sub-groups a row block). It reads (and, KV8, widens) each V tile once
// a slice instead of once a row block. Per tile step:
//   S: sub-group ds of row block rb computes key atom ds only (its DPAS chain as above), scales and
//     masks it, and the pair swaps the two atoms through SLM (barrier 1) - both then hold S whole
//     and run the same softmax (bit-identical inputs, so identical P, corr, m, sm);
//   P V: the pair publishes P (hi, lo) and corr in SLM (barrier 2); the slice's SPS sub-groups own
//     dim atoms [a0, a0 + na) for EVERY row block, so each V element is read (and widened) once a
//     slice. Each O accumulator takes corr then hi kh 0, hi kh 1, lo kh 0, lo kh 1 as above;
//   PVX extra sub-groups a slice (M >= 3: 6 + 2 = 8, so a work-group is 32 sub-groups - a whole core
//     at 256 GRF) only own dim atoms; while the pairs compute S they prefetch the step's V rows;
//   the slice merge is split the same way: the dim owners merge O, the pair's ds 0 its
//     sums and maxima; each slice's own row maxima go to SLM, and the merged maximum before slice k
//     is their fmax chain (= the one-owner merge's nmx, or both -INF).
// The steps a slice takes are ceil(ntile / KS) for every sub-group (two barriers each); a step past
// a slice's last tile only meets them.
//
// ---------------------------------------------------------------------------------------------
// Property R (a row bitwise equal at the same key count in any M >= 2 launch)
// ---------------------------------------------------------------------------------------------
// Row m's tiles, their slices and the merge order depend only on its own key count (its stride and
// block start); a tile past its bound but inside the group's walk is all -INF for it, which leaves
// its state bit for bit (corr = exp(0) = 1, p = 0, 0 x V = 0; or the whole-skip above); a DPAS output
// row depends only on its A row; the row max and sum are per row (one component of the sub-group
// reductions). So nothing in a row's result depends on M, its slot, or the other rows - PROVIDED one
// setting (KT, KS, QSPLIT, PSPLIT) serves every M of a KV form. PACK changes a row's
// slot only; DSPLIT, PAIR, PVX and GRF change who computes a value, not the value (production's M = 2..4
// lines differ from M = 5..8's there; tests/kernels/attn_verify_bitwise_test.cc holds every M to one
// reference build word for word).
//
// ---------------------------------------------------------------------------------------------
// The knobs (one define each) and what #errors
// ---------------------------------------------------------------------------------------------
//   M       2..8 (16: tools/probe only - no reduce or list exists there)
//   KT      32 | 64            keys per tile (16 is not built: the PV loop takes key atoms in pairs)
//   PACK_H  0 (g) | 1 (h)
//   KS      1 | 2 | 4 | 8      key slices per work-group
//   DSPLIT  256 | 128          output dims per sub-group
//   QSPLIT  0 | 1
//   PSPLIT  0 | 1              P in bf16 (0) or as hi + lo (1, the production line)
//   KV8     0 | 1
//   PAIR    0 | 1              (default 0) the pair split above: needs KT 32, DSPLIT 128; at KS 1 (the
//                              16-row line, bf16) there is no slice merge and the exchange is the pair sub-groups'
//                              at DSPLIT 256 (KS > 1; SOLO, the 5..8-row lines) S splits by key atom and SRB row
//                              blocks (K read and widened once for them), one owner a row block runs its softmax, and
//                              P V splits as PAIR's: 6 row blocks + PVX fit 32 sub-groups at KS 4, where PAIR's 12 do not
//   SRB     1 | 2 | 3          (default 2, SOLO) row blocks a score sub-group computes: 2 ceil(RB / SRB) of them a slice
//   PVX     0 | 2 | ...        (default 0, PAIR) P V-only sub-groups a slice, keeping it even (SOLO: any count)
//   PVR     1 | 2 | ...        (default 1, PAIR at KS 1) the sub-groups split into PVR groups, each owning RB / PVR
//                              row blocks' P V (its dim atoms over SPS / PVR sub-groups): V read PVR times, fewer
//                              accumulators and P V DPAS a sub-group
//   EAGER   1: the eager build - plain loads, no sub-group
//           function at all: one work-item per (q head, row) runs the same walk (blocks, tiles,
//           slices, masks, the P rounding, the slice merge order, the partial layout) with a scalar
//           tile product (16-dim atoms ascending, hi then lo). Never a production line.
//   GRF     the ocloc option -cl-intel-256-GRF-per-thread on the command line (not a define).
// Work-group = 16 (RB DS + PVX) KS lanes: at most 512 (a 256-GRF work-group's 32 sub-groups); the probe
// builds the 1024-lane shapes at 128 GRF only. SLM: q (RB x 4 KB, x 2 at QSPLIT) + the slice merge
// (RB x 8 KB at KS > 1) + PAIR's exchange (512 B a sub-group, 1.5 KB a slice and row block) <= 128 KB.
//
// Heads: Qwen3.8's 24 q / 4 kv, or a tensor-parallel card's half, 12 q / 2 kv - the
// same groups of 6, so a work-group's walk, operands and order are the 24 / 4 build's for those heads (property R:
// row for row bitwise the one-card kernel's heads 12 r .. 12 r + 11); the grid is (2, TGT). 16 q /
// 2 kv (groups of 8, GQA 8) in wide lookup verify lists only - an M 8 build in row chunks (RCHUNK 16 / 32 / 64),
// since 16 rows of 8 heads would need the whole 128 KB of SLM for q alone. And row lists of 16 / 32 rows
// across sequences (BATCH_ROWS, runs of up to 8 rows). Another model's heads keep v2 (the rule).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#ifndef M
#error "attn_verify_dpas: M must be defined"
#endif
#ifndef CTRL_POS
#error "attn_verify_dpas: CTRL_POS must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef CTRL_NACT
#error "attn_verify_dpas: CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef TGT
#error "attn_verify_dpas: TGT must be defined (runtime::DecodeScratch::kAttnV2Blocks)"
#endif
#if !defined(KT) || !defined(PACK_H) || !defined(KS) || !defined(DSPLIT) || !defined(QSPLIT) || !defined(PSPLIT) || \
    !defined(KV8)
#error "attn_verify_dpas: KT, PACK_H, KS, DSPLIT, QSPLIT, PSPLIT and KV8 must all be defined"
#endif
#ifndef EAGER
#define EAGER 0
#endif
#ifndef PAIR
#define PAIR 0
#endif
#ifndef PVX
#define PVX 0
#endif
#if defined(FA_Q_HEADS) != defined(FA_KV_HEADS)
#error "attn_verify_dpas: FA_Q_HEADS and FA_KV_HEADS come together"
#endif
#if defined(FA_Q_HEADS) && !(FA_Q_HEADS == 12 && FA_KV_HEADS == 2) && !(FA_Q_HEADS == 16 && FA_KV_HEADS == 2)
#error "attn_verify_dpas: Qwen3.8's 24 / 4, a TP card's 12 / 2 or 16 / 2 heads; others keep attn_v2"
#endif
#if defined(FA_Q_HEADS) && FA_Q_HEADS == 16 && (M != 8 || !(defined(RCHUNK) || defined(BATCH_ROWS)))
#error "attn_verify_dpas: 16 / 2 heads are an M 8 build in row chunks (RCHUNK) or runs (BATCH_ROWS)"
#endif
// TREE (undefined on every other command line): the 16-row list over a draft tree (src/kernels/tree_desc.h, in Control
// from word CTRL_TREE), as the one form's 16-row list runs: the 8-row line (SOLO, KS 4) in two row chunks of 8
// (RCHUNK 16). Row m at depth d walks the keys a chain list's row d walks, in the same blocks, tiles, lanes and order:
// [0, pos + d], its list key pos + t being the K / V of its ancestor at depth t (list row path[m][t], slot
// pos + path[m][t]). So both chunks walk from the list's pos, a row's key index its depth (a chunk's keys up to its
// deepest row's); its stride, group and the reduce's block count come from pos + d. A tile holding list keys takes
// their scores from one product of q against the list's 16 slots (a DPAS output word depends only on its A row and its
// key's K column, so the score is the chain's) moved to the path's lanes. A row off the top-1 chain takes P zero in such
// a tile's P V (a DPAS output row is its accumulator row plus its A row's products: it keeps its corrected O exactly);
// the walk saves that tile's P of the row, and every slice's O and row maximum, in `tfix` (TF_O / TF_M / TF_P below), and
// the second kernel attn_verify_tree_pv (grid (32, 24), 256 lanes: work-group (row, block slot), q head; sub-group a dim
// atom) runs the row's P V over V gathered in its path's order from that O - the same DPAS chain on the same operands -
// and the slice merge, and writes the row's O words of the partial. So a row is bitwise the chain list's row of its
// path, whatever the rest of the tree holds; a chain's tree is the one form's 16-row list exactly. The walk carries no
// per-row loop: compiled into it, one slows the whole walk even where it never runs.
#ifdef TREE
#if M != 8 || !defined(RCHUNK) || KV8 || defined(KV_PAGED) || defined(BATCH_ROWS) || EAGER || !defined(CTRL_TREE)
#error "attn_verify_dpas TREE: the one-card 8-row line in row chunks of the 16-row list, bf16 KV, unpaged, CTRL_TREE"
#endif
#if RCHUNK != 16
#error "attn_verify_dpas TREE: the 16-row list (RCHUNK 16)"
#endif
#include "tree_desc.h"
#endif
#if !((M >= 1 && M <= 8) || M == 16)
#error "attn_verify_dpas: M is 1..8 (1: a several-request server's plain step; 16 for the probe's record)"
#endif
// RCHUNK (undefined on every other command line): the 32- or 64-row verify list's attention as row
// chunks of 16. The build is M 16 (the 16-row line's levers); work-group (c, j, blk) - the chunk c on grid dimension
// 0, so a block's chunks are dispatched side by side and its K / V tiles come from memory once and from the cache
// for the other chunks - is exactly the 16-row kernel's work-group (j, blk) launched at pos + 16 c with
// rows 16 c .. 16 c + 15 - the same walk, operands and order (property R), so each row is bitwise the 16-row list's
// row at the same key count. It reads q rows 16 c .. and writes the partials of a list of RCHUNK rows
// ([24][TGT][RCHUNK][258]). At 16 / 2 heads the build is M 8 (chunks of 8 rows) and RCHUNK 16, 32 or
// 64 - every wide list, the 16-row one too; at 24 / 4 the M 8 build at 8 key blocks is one sequence's 16-, 32- and
// 64-row lists (runtime/verify_attn.h, one_form_attn), each row bitwise the 8-row line's.
#ifdef RCHUNK
#if EAGER || !((M == 16 && (RCHUNK == 32 || RCHUNK == 64)) || (M == 8 && (RCHUNK == 16 || RCHUNK == 32 || RCHUNK == 64)))
#error "attn_verify_dpas RCHUNK: an M 16 DPAS build at 32 or 64 rows, or an M 8 one at 16, 32 or 64"
#endif
#define PROWS RCHUNK
#if M == 16
#define RCROWS 16u
#else
#define RCROWS 8u
#endif
#else
#define PROWS M
#endif
// BATCH_ROWS (undefined on every other command line): the 16- and 32-row lists of several sequences
// (runtime::build_rows). A run - one sequence's consecutive rows, at most 8 (each sequence once a step, check_rows) - is
// the one-sequence verify of its rows: work-group (j, blk, z) is exactly the M 8 kernel's work-group (j, blk) launched
// at the z-th run's first position with its rows, over its sequence's KV (the row word BROW_KVB, its first page in the
// table's positions) - the same walk, operands and order (property R), so each row is bitwise the one-sequence DPAS
// verify's row at the same key count and KV. It reads q at the run's first row r0 and writes row m's partials where
// attn_v2's row build over groups of M rows has them (group (r0 + m) / M, row (r0 + m) % M: [g][24][TGT][M][258]), so
// the reduce is that build's attn_reduce_v2 a group. The rows past n_active up to ROWS_W (the table's padding) get a
// partial of their block 0 that reduces to 0 (mx 0, sm 1, acc 0), written by work-groups (j, 0, 0). A run past the
// table's last returns. Grid (4, TGT, the sequences); always paged (the row lists are the slots engine's).
#ifdef BATCH_ROWS
#if EAGER || defined(RCHUNK) || !defined(KV_PAGED) || M != 8 || !defined(ROWS_W) || !defined(BROW_WORDS) || \
    !defined(BROW_POS) || !defined(BROW_KVB) || !defined(BROW_SLOT)
#error "attn_verify_dpas BATCH_ROWS: the paged M 8 DPAS build with ROWS_W and the row table's BROW_* words"
#endif
#define PART_AT(qh, mm) \
  attn_part + ((size_t)((r0 + (mm)) / M) * Q_HEADS * TGT * M + ((size_t)(qh) * TGT + blk) * M + (r0 + (mm)) % M) * PART
#else
#define PART_AT(qh, mm) attn_part + (((size_t)(qh) * TGT + blk) * PROWS + mm) * PART
#endif
// SLICE_WG 2 (undefined on every other command line): a block's KS key slices over two work-groups, grid (KV_HEADS, TGT,
// 2). A tensor-parallel card's 8-row line at 8 key blocks is 2 kv heads x 8 blocks = 16 work-groups, half the card's
// Xe cores, each walking its block over KS slices; split, the card runs 32 of KS / 2 slices each. Work-group z holds
// slices z KSL .. z KSL + KSL - 1 (KSL = KS / 2) and walks their tiles exactly as the whole work-group's slices do (tile
// i of the block in slice i % KS, the same steps and operands): each slice's state is the unsplit walk's. Work-group
// 0 merges its slices in slice order into the partial (the merged state of slices 0 .. KSL - 1); work-group
// 1 writes each of its slices' own state (mx, sm, acc[256]) after the list's partials in attn_part (XPART_AT: slice
// s - KSL at [s - KSL][Q_HEADS][TGT][M][258]), and attn_verify_slice_merge, launched after it, adds them to the partial
// in slice order by the walk's merge, op for op. So every partial word is the unsplit kernel's: bitwise.
#ifdef SLICE_WG
#define KSL (KS / 2)                            /* the slices a work-group holds */
#define KG (get_group_id(2) * KSL + k)          /* the slice's place among the block's KS */
#define XPART_AT(s, qh, mm) \
  attn_part + ((size_t)Q_HEADS * TGT * PROWS + (((size_t)(s) * Q_HEADS + (qh)) * TGT + blk) * PROWS + (mm)) * PART
#else
#define KSL KS
#define KG k
#endif
#ifdef TREE
// tfix (runtime::kernels::attn_tree_fix_bytes, at up to 8 slices): per (q head, list row, block slot sl = blk - pos /
// the row's stride, slice) fp32 O [HD], then the fp32 row maxima, then per (q head, chunk, row group g, its block slot,
// slice) the list tile's P as bf16 [4][8 rows][16 keys] (hi keys 0..15, hi 16..31, lo 0..15, lo 16..31)
#define TF_IDX(qh, gm, sl, k) ((((size_t)(qh) * 16u + (gm)) * 2u + (sl)) * KS + (k))
#define TF_N ((size_t)Q_HEADS * 16u * 2u * KS)
#define TF_O(qh, gm, sl, k) (tfix + TF_IDX(qh, gm, sl, k) * HD)
#define TF_M(qh, gm, sl, k) (tfix + TF_N * HD + TF_IDX(qh, gm, sl, k))
#define TF_P(qh, c, g, sl, k) \
  ((__global ushort*)(tfix + TF_N * (HD + 1)) + (((((size_t)(qh) * 2u + (c)) * 2u + (g)) * 2u + (sl)) * KS + (k)) * 512u)
#endif
#if KT != 32 && KT != 64
#error "attn_verify_dpas: KT is 32 or 64"
#endif
#if KS != 1 && KS != 2 && KS != 4 && KS != 8
#error "attn_verify_dpas: KS is 1, 2, 4 or 8"
#endif
#if DSPLIT != 256 && DSPLIT != 128
#error "attn_verify_dpas: DSPLIT is 256 or 128"
#endif

#ifdef FA_Q_HEADS
#define Q_HEADS FA_Q_HEADS
#define KV_HEADS FA_KV_HEADS
#else
#define Q_HEADS 24
#define KV_HEADS 4
#endif
#if defined(FA_Q_HEADS) && FA_Q_HEADS == 16
#define GQA 8
#else
#define GQA 6
#endif
#define HD 256
#define SG 16
#define PART 258
#define NDA (HD / 16)                 /* dim atoms */
#define NKA (KT / 16)                 /* key atoms per tile */
#define DS (HD / DSPLIT)              /* sub-groups sharing a row block */
#define NDD (DSPLIT / 16)             /* dim atoms a sub-group owns */
#define SSCALE 0.0625f                /* attn_v2's form: exp and 1/16 */
#if PACK_H
#define MB ((M + 7) / 8)
#define RB (GQA * MB)
#else
#define RB ((GQA * M + 7) / 8)
#endif
#define SPS (RB * DS + PVX)           /* sub-groups a slice */
#ifndef PVR
#define PVR 1
#endif
// SOLO: PAIR at DSPLIT 256 (KS > 1, the 5..8-row lines) - S by (key atom, SRB row blocks) into SLM, one owner a row
// block (sub-group rb) for its softmax; P V and the merge split as PAIR's, the merge's O staging in the q staging's SLM
// (q is dead by then).
#define SOLO (PAIR && DS == 1)
#if defined(SLICE_WG) && (SLICE_WG != 2 || !SOLO || KS < 2 || EAGER || defined(RCHUNK) || defined(BATCH_ROWS) || \
                          defined(TREE))
#error "attn_verify_dpas SLICE_WG: 2, the SOLO line's slices of one list (no RCHUNK, BATCH_ROWS or TREE)"
#endif
#if defined(TREE) && (!SOLO || KS == 1)
#error "attn_verify_dpas TREE: the SOLO line (PAIR, DSPLIT 256, KS > 1)"
#endif
#ifndef SRB
#define SRB 2                                   /* SOLO: row blocks a score sub-group computes one key atom of */
#endif
#define NSS (2 * ((RB + SRB - 1) / SRB))        /* SOLO: score sub-groups a slice (key atom x row-block group) */
#if SOLO && RB + PVX < NSS
#error "attn_verify_dpas SOLO: a slice needs NSS sub-groups (raise PVX or SRB)"
#endif
#if PAIR && (KT != 32 || (DSPLIT != 128 && (DSPLIT != 256 || KS == 1)))
#error "attn_verify_dpas: PAIR needs KT 32 and DSPLIT 128 (or 256 at KS > 1)"
#endif
#if PVX && (!PAIR || (!SOLO && SPS % 2))
#error "attn_verify_dpas: PVX needs PAIR and keeps a slice's sub-group count even"
#endif
#if PVR != 1 && (!PAIR || KS != 1 || RB % PVR || SPS % PVR)
#error "attn_verify_dpas: PVR needs PAIR at KS 1 and divides the row blocks and the sub-groups"
#endif
#if PAIR && KS == 1 && KV8
#error "attn_verify_dpas: PAIR at KS 1 (the 16-row line) is built for bf16 KV only"
#endif
#define NSG (SPS * KSL)
#define WG (SG * NSG)
#if WG > 1024
#error "attn_verify_dpas: more than 1024 lanes a work-group (RB x DS x KS sub-groups of 16)"
#endif
#define QS_BYTES (RB * NDA * 128 * 2 * (1 + QSPLIT))
#define MERGE_BYTES (KS > 1 ? RB * 8 * HD * 4 + (PAIR ? 0 : RB * DS * 8 * 2 * 4) : 0)
// PAIR's arrays at their sizes: the S exchange (at KS 1 for the pair sub-groups only), P and corr a slice and row
// block, and at KS > 1 the slices' row maxima and the merged sums.
#define PAIR_BYTES (PAIR ? (SOLO ? KSL * RB * 1024 : (KS == 1 ? RB * DS : NSG) * 512) + KSL * RB * (4 * 256 + 512) + (KS > 1 ? (KSL + 1) * RB * 32 : 0) : 0)
#if SOLO
#define QM_BYTES (QS_BYTES > MERGE_BYTES ? QS_BYTES : MERGE_BYTES)   /* q staging and the merge's O share it */
#else
#define QM_BYTES (QS_BYTES + MERGE_BYTES)
#endif
#if QM_BYTES + PAIR_BYTES > 131072
#error "attn_verify_dpas: SLM over 128 KB (q staging + slice merge)"
#endif

// KV_PAGED (the KV page in positions, runtime::kKvPage; undefined on every other command line): the
// KV arguments are the layer's whole cache and a last argument `pages` maps the KV pages - key p is cache row
// pages[p / KV_PAGED] x KV_PAGED + p % KV_PAGED (its scales the same row). A tile (KT keys from a multiple of KT) is in
// one page: the walk looks the page up when a tile starts in another one, and every K / V read and scale load of the
// tile goes through that page (KV_K / KV_V / KV_KS / KV_VS), its surface rows the page's up to `end` (KV_H), its keys
// page-relative (KV_Y, KV_KEY). Masks and bounds stay in the walk's positions. Unpaged the names below are the
// arguments and the walk's own values, token for token.
#ifdef KV_PAGED
#if EAGER || KV_PAGED % KT != 0
#error "attn_verify_dpas KV_PAGED: the DPAS kernel, whole tiles a page"
#endif
#define KV_K kpg
#define KV_V vpg
#define KV_KS kspg
#define KV_VS vspg
#define KV_H ph
#define KV_Y(t) ((t) - pgs)
#define KV_KEY(k) ((k) - pgs)
#else
#define KV_K kv_k
#define KV_V kv_v
#define KV_KS k_scale
#define KV_VS v_scale
#define KV_H end
#define KV_Y(t) t
#define KV_KEY(k) k
#endif

#include "bf16.h"
#if KV8
// kv8.cl's binary16 -> fp32, op for op (src/common/kv8.h f16f).
inline float kv8_f16f(ushort h) {
  const uint e = (h >> 10) & 0x1Fu, m = h & 0x3FFu;
  const float v = e == 0u ? (float)m * 5.9604644775390625e-08f
                          : as_float(((e + 112u) << 23) | (m << 13));
  return (h & 0x8000u) ? -v : v;
}
// An int8 as its exact bf16 bits.
inline uint kv8_bf(char c) { return as_uint((float)c) >> 16; }
// Four int8 (a dword, low byte first) as two dwords of exact bf16 pairs, low byte first.
inline uint2 kv8_bf4(uint w) {
  return (uint2)(kv8_bf(as_char((uchar)(w & 0xFFu))) | (kv8_bf(as_char((uchar)((w >> 8) & 0xFFu))) << 16),
                 kv8_bf(as_char((uchar)((w >> 16) & 0xFFu))) | (kv8_bf(as_char((uchar)(w >> 24))) << 16));
}
#endif

inline uint v2_ppw(uint len) {
  uint p = (len + TGT - 1) / TGT;
  p = (p + 63u) & ~63u;
  return max(64u, p);
}

// Row block rb's A row r -> (q head in the group, row); `ok` false for an empty A row.
inline void row_of(uint rb, uint r, uint* qhl, uint* m, bool* ok) {
#if PACK_H
  *qhl = rb / MB;
  *m = (rb % MB) * 8u + r;
  *ok = *m < M;
#else
  const uint p = rb * 8u + r;
  *qhl = p / M;
  *m = p % M;
  *ok = p < GQA * M;
#endif
}

// The q operand's bf16 halves (QSPLIT): hi = rne(q), lo = rne(q - hi).
inline ushort q_hi(float q) { return rne_bf16(q); }
inline ushort q_lo(float q) { return rne_bf16(q - bf16f(rne_bf16(q))); }

// The slice merge / attn_reduce_v2's block merge, one value: (ma, sa, aa) <- (ma, sa, aa) + (mb, sb, ab).
inline void merge1(float* ma, float* sa, float* aa, float mb, float sb, float ab) {
  const float nmx = fmax(*ma, mb);
  if (nmx > -INFINITY) {
    const float a = exp(*ma - nmx), b = exp(mb - nmx);
    *sa = fma(*sa, a, sb * b);
    *aa = fma(*aa, a, ab * b);
    *ma = nmx;
  }
}

#if KV8
#define KV_ARGS __global const char* restrict kv_k, __global const ushort* restrict k_scale, \
                __global const char* restrict kv_v, __global const ushort* restrict v_scale
#define ENTRY attn_verify_dpas_kv8
#else
#define KV_ARGS __global const ushort* restrict kv_k, __global const ushort* restrict kv_v
#define ENTRY attn_verify_dpas
#endif

#if EAGER
// =============================================================================================
// EAGER: the same walk per (q head, row), one work-item each, plain loads (header).
// =============================================================================================
// K / V element i of key p (kv head j in scope); under KV8 the int8 value - the key's K scale goes on
// the score and its V scale into P, as in the DPAS body.
#if KV8
#define K_AT(p, i) ((float)kv_k[((size_t)(p) * KV_HEADS + j) * HD + (i)])
#define V_AT(p, i) ((float)kv_v[((size_t)(p) * KV_HEADS + j) * HD + (i)])
#else
#define K_AT(p, i) bf16f(kv_k[((size_t)(p) * KV_HEADS + j) * HD + (i)])
#define V_AT(p, i) bf16f(kv_v[((size_t)(p) * KV_HEADS + j) * HD + (i)])
#endif
// The eager work-group: 64 work-items whatever the levers; work-item i runs
// the pairs i, i + 64, ... (pair = qhl M + m).
#define EAGER_WG 64

__attribute__((reqd_work_group_size(EAGER_WG, 1, 1)))
__kernel void ENTRY(__global const uint* restrict ctrl, __global const float* restrict attn_q, KV_ARGS,
                    __global float* restrict attn_part) {
  const uint j = get_group_id(0), blk = get_group_id(1), lid = get_local_id(0);
  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (n_act == 0) return;
  const uint s0 = v2_ppw(pos + 1), s1 = v2_ppw(pos + n_act);
  uint msplit = 1;
  while (msplit < n_act && v2_ppw(pos + msplit + 1) == s0) ++msplit;
  for (uint pr = lid; pr < GQA * M; pr += EAGER_WG) {
    const uint qhl = pr / M, m = pr % M;
    if (m >= n_act) continue;
    const uint g = m < msplit ? 0u : 1u;
    const uint s = g ? s1 : s0;
    const uint end = pos + (g ? n_act : msplit);
    const uint bstart = blk * s;
    if (bstart >= end) continue;                 // v2 writes no partial for a group not live here
    const uint bend = min(bstart + s, end);
    const uint ntile = (bend - bstart + KT - 1) / KT;
    const uint bound = pos + m;
    const uint qh = j * GQA + qhl;
    __global const float* q = attn_q + ((size_t)m * Q_HEADS + qh) * HD;
    float tm = -INFINITY, tsm = 0.0f, tacc[HD];   // the merged state, slices 0 .. k - 1
    for (uint d = 0; d < HD; ++d) tacc[d] = 0.0f;
    for (uint k = 0; k < KS; ++k) {
      float rm = -INFINITY, rsm = 0.0f, racc[HD];
      for (uint d = 0; d < HD; ++d) racc[d] = 0.0f;
      for (uint i = k; i < ntile; i += KS) {
        const uint t0 = bstart + i * KT;
        float sc[KT], pr16[KT], prl[KT];   // P's bf16 hi (and lo at PSPLIT)
        float tmax = -INFINITY;
        for (uint t = 0; t < KT; ++t) {
          const uint key = t0 + t;
          float a = 0.0f;
          if (key < end) {
            for (uint kk = 0; kk < NDA; ++kk) {   // one DPAS atom: 16 dims, hi then lo
              float th = 0.0f;
              for (uint e = 0; e < 16; ++e)
                th = fma(bf16f(q_hi(q[16 * kk + e])), K_AT(key, 16 * kk + e), th);
              a += th;
#if QSPLIT
              float tl = 0.0f;
              for (uint e = 0; e < 16; ++e)
                tl = fma(bf16f(q_lo(q[16 * kk + e])), K_AT(key, 16 * kk + e), tl);
              a += tl;
#endif
            }
          }
#if KV8
          const float sk = key < end ? kv8_f16f(k_scale[(size_t)key * KV_HEADS + j]) : 0.0f;
          sc[t] = key <= bound ? (a * sk) * SSCALE : -INFINITY;
#else
          sc[t] = key <= bound ? a * SSCALE : -INFINITY;
#endif
          tmax = fmax(tmax, sc[t]);
        }
        const float mnew = fmax(rm, tmax);
        if (!(mnew > -INFINITY)) continue;       // nothing seen yet: the tile is skipped whole
        const float corr = exp(rm - mnew);
        float psum = 0.0f;
        for (uint t = 0; t < KT; ++t) {
          const float p = exp(sc[t] - mnew);
          psum += p;
#if KV8
          const uint key = t0 + t;
          const float sv = key < end ? kv8_f16f(v_scale[(size_t)key * KV_HEADS + j]) : 0.0f;
          const float pv = p * sv;
#else
          const float pv = p;
#endif
          pr16[t] = bf16f(rne_bf16(pv));
          prl[t] = PSPLIT ? bf16f(rne_bf16(pv - pr16[t])) : 0.0f;
        }
        rsm = rsm * corr + psum;
        rm = mnew;
        for (uint d = 0; d < HD; ++d) {
          float o = racc[d] * corr;
          for (uint t = 0; t < KT; ++t) {
            const uint key = t0 + t;
            const float vv = key < end ? V_AT(key, d) : 0.0f;
            o = fma(pr16[t], vv, o);
          }
#if PSPLIT
          for (uint t = 0; t < KT; ++t) {
            const uint key = t0 + t;
            const float vv = key < end ? V_AT(key, d) : 0.0f;
            o = fma(prl[t], vv, o);
          }
#endif
          racc[d] = o;
        }
      }
      if (k == 0) {
        tm = rm; tsm = rsm;
        for (uint d = 0; d < HD; ++d) tacc[d] = racc[d];
      } else {
        for (uint d = 0; d < HD; ++d) {
          float mm = tm, ss = tsm;
          merge1(&mm, &ss, &tacc[d], rm, rsm, racc[d]);
          if (d == HD - 1) { tm = mm; tsm = ss; }
        }
      }
    }
    __global float* restrict out = attn_part + (((size_t)qh * TGT + blk) * M + m) * PART;
    out[0] = tm;
    out[1] = tsm;
    for (uint d = 0; d < HD; ++d) out[2 + d] = tacc[d];
  }
}

#else  // !EAGER
// =============================================================================================
// The DPAS kernel.
// =============================================================================================
#define FOR8(X) X(0) X(1) X(2) X(3) X(4) X(5) X(6) X(7)

// S += q K^T for key atom `kbase` (16 keys from it, lane = key) of row block rb: 16 dim atoms ascending, hi then lo.
#if KV8
// int8 K: 16 keys x 32 dims a transposed 2D read (lane = key, dword z = its dims 32 kp + 4 z .. + 3; rows past
// `end` read as 0), each dim atom widened to exact bf16.
#define S_ATOM(sacc_b, kbase)                                                                          \
  _Pragma("unroll") for (uint kp = 0; kp < NDA / 2; ++kp) {                                           \
    uint k8[8];                                                                                       \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)KV_K, KV_HEADS * HD, (int)KV_H, \
                                                        KV_HEADS * HD,                                \
                                                        (int2)((int)((j * HD + 32u * kp) / 4u), (int)(KV_Y(kbase))), k8); \
    _Pragma("unroll") for (uint h = 0; h < 2u; ++h) {                                                 \
      const uint kk = 2u * kp + h;                                                                    \
      uint kb[8];                                                                                     \
      _Pragma("unroll") for (uint z = 0; z < 4u; ++z) {                                               \
        const uint2 pr = kv8_bf4(k8[4u * h + z]);                                                     \
        kb[2u * z] = pr.x;                                                                            \
        kb[2u * z + 1u] = pr.y;                                                                       \
      }                                                                                               \
      S_DPAS(sacc_b, kk, kb)                                                                          \
    }                                                                                                 \
  }
#else
#define S_ATOM(sacc_b, kbase)                                                                          \
  _Pragma("unroll") for (uint kk = 0; kk < NDA; ++kk) {                                               \
    uint kb[8];                                                                                       \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)KV_K, KV_HEADS * HD * 2, (int)KV_H, \
                                                        KV_HEADS * HD * 2,                            \
                                                        (int2)((int)((j * HD + 16u * kk) / 2u), (int)(KV_Y(kbase))), kb); \
    S_DPAS(sacc_b, kk, kb)                                                                            \
  }
#endif
#if QSPLIT
#define S_DPAS(sacc_b, kk, kb)                                                                         \
  {                                                                                                   \
    const short8 qa = as_short8(intel_sub_group_block_read_us8(&qs[(rb * NDA + (kk)) * 128]));        \
    const short8 ql = as_short8(intel_sub_group_block_read_us8(&qsl[(rb * NDA + (kk)) * 128]));       \
    sacc_b = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(vload8(0, kb)), sacc_b);            \
    sacc_b = intel_sub_group_bf16_bf16_matrix_mad_k16(ql, as_int8(vload8(0, kb)), sacc_b);            \
  }
#else
#define S_DPAS(sacc_b, kk, kb)                                                                         \
  {                                                                                                   \
    const short8 qa = as_short8(intel_sub_group_block_read_us8(&qs[(rb * NDA + (kk)) * 128]));        \
    sacc_b = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(vload8(0, kb)), sacc_b);            \
  }
#endif
// SOLO: S_ATOM for row blocks r0 .. r0 + SRB - 1 (those < RB) into sr[], each K atom read (and widened) once for all.
#define S_RB_DPAS(sr, r0, kk, kb)                                                                      \
  _Pragma("unroll") for (uint i = 0; i < SRB; ++i)                                                    \
    if ((r0) + i < RB) {                                                                              \
      const short8 qa = as_short8(intel_sub_group_block_read_us8(&qs[(((r0) + i) * NDA + (kk)) * 128])); \
      sr[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(vload8(0, kb)), sr[i]);            \
      S_RB_LO(sr, r0, kk, kb)                                                                         \
    }
#if QSPLIT
#define S_RB_LO(sr, r0, kk, kb)                                                                        \
  {                                                                                                   \
    const short8 ql = as_short8(intel_sub_group_block_read_us8(&qsl[(((r0) + i) * NDA + (kk)) * 128])); \
    sr[i] = intel_sub_group_bf16_bf16_matrix_mad_k16(ql, as_int8(vload8(0, kb)), sr[i]);              \
  }
#else
#define S_RB_LO(sr, r0, kk, kb)
#endif
#if KV8
#define S_ATOM_RB(sr, r0, kbase)                                                                       \
  _Pragma("unroll") for (uint kp = 0; kp < NDA / 2; ++kp) {                                           \
    uint k8[8];                                                                                       \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)KV_K, KV_HEADS * HD, (int)KV_H, \
                                                        KV_HEADS * HD,                                \
                                                        (int2)((int)((j * HD + 32u * kp) / 4u), (int)(KV_Y(kbase))), k8); \
    _Pragma("unroll") for (uint h = 0; h < 2u; ++h) {                                                 \
      const uint kk = 2u * kp + h;                                                                    \
      uint kb[8];                                                                                     \
      _Pragma("unroll") for (uint z = 0; z < 4u; ++z) {                                               \
        const uint2 pr = kv8_bf4(k8[4u * h + z]);                                                     \
        kb[2u * z] = pr.x;                                                                            \
        kb[2u * z + 1u] = pr.y;                                                                       \
      }                                                                                               \
      S_RB_DPAS(sr, r0, kk, kb)                                                                       \
    }                                                                                                 \
  }
#else
#define S_ATOM_RB(sr, r0, kbase)                                                                       \
  _Pragma("unroll") for (uint kk = 0; kk < NDA; ++kk) {                                               \
    uint kb[8];                                                                                       \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)KV_K, KV_HEADS * HD * 2, (int)KV_H, \
                                                        KV_HEADS * HD * 2,                            \
                                                        (int2)((int)((j * HD + 16u * kk) / 2u), (int)(KV_Y(kbase))), kb); \
    S_RB_DPAS(sr, r0, kk, kb)                                                                         \
  }
#endif
// s = S * 1/16 (KV8: (S * k_scale) * 1/16) for the keys kbase + lane, -INF past each row's bound.
#ifdef TREE
// TREE: the bound test at the row's depth (bnd = pos + d); a lane at list depth t >= 0 takes row r's score of the
// list row path[r][t] from slx (lane = list row; at M 8 A row r is the chunk's row r). An atom wholly below pos (uniform over the sub-group) takes the
// bound test alone.
#define S_MASK(sacc_b, kbase)                                                                          \
  {                                                                                                   \
    const int key = (int)((kbase) + l);                                                               \
    if ((int)(kbase) + 15 < (int)pos) {                                                               \
      _Pragma("unroll") for (uint r = 0; r < 8u; ++r) sacc_b[r] = key <= bnd[r] ? sacc_b[r] * SSCALE : -INFINITY; \
    } else {                                                                                          \
      const int t = key - (int)pos;                                                                   \
      const uint ti = (uint)clamp(t, 0, 15);                                                          \
      _Pragma("unroll") for (uint r = 0; r < 8u; ++r) {                                               \
        const float sl = slx[(k * RB + rb) * 128u + r * 16u + ((uint)path_l[r * 16u + ti] & 15u)];     \
        sacc_b[r] = key <= bnd[r] ? (t < 0 ? sacc_b[r] : sl) * SSCALE : -INFINITY;                    \
      }                                                                                               \
    }                                                                                                 \
  }
#elif KV8
#define S_MASK(sacc_b, kbase)                                                                          \
  {                                                                                                   \
    const int key = (int)((kbase) + l);                                                               \
    const float sk = (uint)key < end ? kv8_f16f(KV_KS[(size_t)KV_KEY(key) * KV_HEADS + j]) : 0.0f;    \
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r)                                                   \
      sacc_b[r] = key <= bnd[r] ? (sacc_b[r] * sk) * SSCALE : -INFINITY;                              \
  }
#else
#define S_MASK(sacc_b, kbase)                                                                          \
  {                                                                                                   \
    const int key = (int)((kbase) + l);                                                               \
    _Pragma("unroll") for (uint r = 0; r < 8u; ++r) sacc_b[r] = key <= bnd[r] ? sacc_b[r] * SSCALE : -INFINITY; \
  }
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void ENTRY(__global const uint* restrict ctrl, __global const float* restrict attn_q, KV_ARGS,
                    __global float* restrict attn_part
#ifdef TREE
                    , __global float* restrict tfix
#endif
#ifdef BATCH_ROWS
                    , __global const uint* restrict rows
#endif
#ifdef KV_PAGED
                    , __global const uint* restrict pages
#endif
                    ) {
#if defined(RCHUNK) && defined(TREE)
  // the last block first: the work-groups holding the list keys (the most work a tree adds) start in the first wave
  const uint j = get_group_id(1), blk = TGT - 1u - get_group_id(2);
#elif defined(RCHUNK)
  const uint j = get_group_id(1), blk = get_group_id(2);
#else
  const uint j = get_group_id(0), blk = get_group_id(1);
#endif
  const uint lid = get_local_id(0);
  const uint sgid = get_sub_group_id(), l = get_sub_group_local_id();
  const uint k = sgid / SPS;                    // key slice
  const uint qi = sgid % SPS;                   // place in the slice
  const bool helper = qi >= RB * DS;            // PVX: a P V-only sub-group (no row block)
  const uint rb = helper ? 0u : qi / DS;        // row block
  const uint ds = qi % DS;                      // dim half (PAIR: key atom)

#ifdef RCHUNK
  const uint c0 = RCROWS * get_group_id(0);     // the chunk's first row
#ifdef TREE
  // a tree's chunk walks from the list's pos: n_row rows, keys up to 1 + its deepest row's depth (header, TREE)
  const uint pos = ctrl[CTRL_POS];
  const uint n_tot = min(ctrl[CTRL_NACT], (uint)RCHUNK);   // the list's rows: its keys pos .. pos + n_tot - 1
  const uint n_row = n_tot > c0 ? min(n_tot - c0, (uint)M) : 0u;
  uint n_act = 0;
  for (uint m = 0; m < n_row; ++m)
    n_act = max(n_act, min((uint)((__global const uchar*)(ctrl + CTRL_TREE))[TREE_DEPTH + c0 + m], 15u) + 1u);
#else
  const uint pos = ctrl[CTRL_POS] + c0;
  uint n_act = ctrl[CTRL_NACT];
  n_act = n_act > c0 ? n_act - c0 : 0u;
#endif
  attn_q += (size_t)c0 * Q_HEADS * HD;
  attn_part += (size_t)c0 * PART;
#elif defined(BATCH_ROWS)
  // The z-th run of the table (header, BATCH_ROWS); uniform across the work-group.
  const uint n_tot = min(ctrl[CTRL_NACT], (uint)ROWS_W), z = get_group_id(2);
  if (z == 0 && blk == 0)   // the padding rows' partials (header)
    for (uint i = lid; i < (ROWS_W - n_tot) * GQA * PART; i += WG) {
      const uint R = n_tot + i / (GQA * PART), qhl = (i / PART) % GQA, w = i % PART;
      attn_part[((size_t)(R / M) * Q_HEADS * TGT * M + ((size_t)(j * GQA + qhl) * TGT) * M + R % M) * PART + w] =
          w == 1 ? 1.0f : 0.0f;
    }
  uint r0 = 0;
  for (uint zi = 0; zi < z && r0 < n_tot; ++zi) {
    const uint slot = rows[r0 * BROW_WORDS + BROW_SLOT];
    while (r0 < n_tot && rows[r0 * BROW_WORDS + BROW_SLOT] == slot) ++r0;
  }
  if (r0 >= n_tot) return;
  uint n_act = 1;
  while (r0 + n_act < n_tot && rows[(r0 + n_act) * BROW_WORDS + BROW_SLOT] == rows[r0 * BROW_WORDS + BROW_SLOT]) ++n_act;
  const uint pos = rows[r0 * BROW_WORDS + BROW_POS];
  pages += rows[r0 * BROW_WORDS + BROW_KVB] / KV_PAGED;   // the sequence's first page in the table
  attn_q += (size_t)r0 * Q_HEADS * HD;
#else
  const uint pos = ctrl[CTRL_POS];
  uint n_act = ctrl[CTRL_NACT];
#endif
#ifdef TREE
#define NROWS n_row   /* the chunk's rows (n_act: its key indices) */
#else
#define NROWS n_act
  if (n_act > M) n_act = M;
#endif
  if (n_act == 0) return;
  const uint s0 = v2_ppw(pos + 1), s1 = v2_ppw(pos + n_act);
  uint msplit = 1;
  while (msplit < n_act && v2_ppw(pos + msplit + 1) == s0) ++msplit;
  const bool live0 = blk * s0 < pos + msplit;
  const bool live1 = msplit < n_act && blk * s1 < pos + n_act;
  if (!live0 && !live1) return;                 // uniform over the work-group, before any barrier

  // q as bf16 A atoms in SLM: qs[(rb * 16 + kk) * 128 + r * 16 + lane] = q[row r of rb][16 kk + lane].
#if SOLO
  __local uint qm[QM_BYTES / 4];
  __local ushort* const qs = (__local ushort*)qm;
#if QSPLIT
  __local ushort* const qsl = qs + RB * NDA * 128;
#endif
#else
  __local ushort qs[RB * NDA * 128];
#if QSPLIT
  __local ushort qsl[RB * NDA * 128];
#endif
#endif
#ifdef TREE
  // Each row's depth, its path (path_l[m][t]: the list row of its ancestor at depth t, itself at its depth) and whether
  // it is the top-1 chain's row (its ancestors rows 0 .. m), read beside q's staging; indexed by the chunk's row m (list
  // row c0 + m). Lane (m, a) of the first 128: a is the row's ancestor at depth[a] when bit a of its anc is set - no walk.
  __local uchar dep_l[M], path_l[M * 16], chn_l[M];
  if (lid < M * 16) {
    __global const uchar* const td = (__global const uchar*)(ctrl + CTRL_TREE);
    __global const ushort* const anc = (__global const ushort*)(td + TREE_ANC);
    const uint m = lid / 16u, a = lid % 16u, gm = c0 + m, am = anc[gm];
    const uint da = min((uint)td[TREE_DEPTH + a], 15u);
    if ((am >> a) & 1u) path_l[m * 16u + da] = (uchar)a;
    if (a == gm) {
      dep_l[m] = (uchar)da;
      chn_l[m] = am == (2u << gm) - 1u ? 1 : 0;
    }
  }
#define ROWK(mm) ((uint)dep_l[mm])   /* the row's key index: its depth */
#else
#define ROWK(mm) (mm)
#endif
  for (uint i = lid; i < RB * NDA * 128; i += WG) {
    const uint b = i / (NDA * 128), kk = (i / 128) % NDA, r = (i / 16) % 8, e = i % 16;
    uint qhl, m;
    bool ok;
    row_of(b, r, &qhl, &m, &ok);
    const float qv = ok && m < NROWS ? attn_q[((size_t)m * Q_HEADS + j * GQA + qhl) * HD + 16 * kk + e] : 0.0f;
    qs[i] = q_hi(qv);
#if QSPLIT
    qsl[i] = q_lo(qv);
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // This sub-group's rows: (q head, row) per component, the row's bound in each group (-1 = not in it).
  uint8 qhv;
  int8 bnd0, bnd1;
  uint8 mv;
  int8 okv;
#define ROWS(r)                                                                         \
  {                                                                                     \
    uint qq, mm;                                                                        \
    bool oo;                                                                            \
    row_of(rb, r, &qq, &mm, &oo);                                                       \
    oo = oo && mm < NROWS;                                                              \
    qhv.s##r = qq;                                                                      \
    mv.s##r = mm;                                                                       \
    okv.s##r = oo ? 1 : 0;                                                              \
    bnd0.s##r = oo && ROWK(mm) < msplit ? (int)(pos + ROWK(mm)) : -1;                   \
    bnd1.s##r = oo && ROWK(mm) >= msplit ? (int)(pos + ROWK(mm)) : -1;                  \
  }
  FOR8(ROWS)
#undef ROWS

#if PAIR && KS == 1
  // KS 1 (the 16-row line): the slice's sub-groups form PVR groups of PG; group h owns row blocks [h NRO, + NRO) and
  // its sub-groups split the dim atoms over them as below. Each V atom is read PVR times a work-group.
#define PG (SPS / PVR)
#define NRO (RB / PVR)
#define NAM ((NDA + PG - 1) / PG)               /* the most dim atoms a sub-group owns */
  const uint rb0 = (qi / PG) * NRO, qo = qi % PG;
  const uint a0 = (NDA * qo) / PG, na = (NDA * (qo + 1u)) / PG - a0;   // its dim atoms [a0, a0 + na)
  float8 o[NRO][NAM];                           // [row block - rb0][owned atom]
#pragma unroll
  for (uint r3 = 0; r3 < NRO; ++r3)
#pragma unroll
    for (uint a = 0; a < NAM; ++a) o[r3][a] = (float8)(0.0f);
  __local float sx[RB * DS * 128];              // [pair sub-group][r * 16 + lane]: its key atom of S
  __local ushort spp[RB * 4 * 128];             // [row block][pa 0, pa 1, pl 0, pl 1][r * 16 + lane]
  __local float spc[RB * 128];                  // [row block][r * 16 + lane]: the step's corr
#elif PAIR
#define NAM ((NDA + SPS - 1) / SPS)             /* the most dim atoms a sub-group owns */
  const uint a0 = (NDA * qi) / SPS, na = (NDA * (qi + 1u)) / SPS - a0;   // its dim atoms [a0, a0 + na)
  float8 o[RB][NAM];                            // [row block][owned atom]
#pragma unroll
  for (uint r2 = 0; r2 < RB; ++r2)
#pragma unroll
    for (uint a = 0; a < NAM; ++a) o[r2][a] = (float8)(0.0f);
#if SOLO
  __local float sx[KSL * RB * 2 * 128];         // [slice][row block][key atom][r * 16 + lane]: raw S
#ifdef TREE
  __local float slx[KS * RB * 128];             // [slice][row block][r * 16 + list row]: raw S against the list slots
#endif
#else
  __local float sx[NSG * 128];                  // [sub-group][r * 16 + lane]: its key atom of S
#endif
  __local ushort spp[KSL * RB * 4 * 128];       // [slice][row block][pa 0, pa 1, pl 0, pl 1][r * 16 + lane]
  __local float spc[KSL * RB * 128];            // [slice][row block][r * 16 + lane]: the step's corr
#else
  float8 o[NDD];
#pragma unroll
  for (uint dd = 0; dd < NDD; ++dd) o[dd] = (float8)(0.0f);
#endif
  float8 mrow = (float8)(-INFINITY), lsum = (float8)(0.0f);
#ifdef KV_PAGED
  // The page the reads are at: virtual page pgv (from position pgs), its rows and scales.
  uint pgv = ~0u, pgs = 0;
#if KV8
  __global const char* kpg = kv_k;
  __global const char* vpg = kv_v;
  __global const ushort* kspg = k_scale;
  __global const ushort* vspg = v_scale;
#else
  __global const ushort* kpg = kv_k;
  __global const ushort* vpg = kv_v;
#endif
#define KV_PAGE_AT(t)                                                                   \
  if ((t) / KV_PAGED != pgv) {                                                          \
    pgv = (t) / KV_PAGED;                                                               \
    pgs = pgv * KV_PAGED;                                                               \
    const size_t pr = (size_t)pages[pgv] * KV_PAGED * KV_HEADS;                         \
    kpg = kv_k + pr * HD;                                                               \
    vpg = kv_v + pr * HD;                                                               \
    KV_PAGE_SCALES(pr)                                                                  \
  }
#if KV8
#define KV_PAGE_SCALES(pr) kspg = k_scale + (pr); vspg = v_scale + (pr);
#else
#define KV_PAGE_SCALES(pr)
#endif
#endif

  for (uint g = 0; g < 2; ++g) {
    const bool live = g ? live1 : live0;
    if (!live) continue;                        // uniform
    const uint s = g ? s1 : s0;
    const uint end = pos + (g ? n_act : msplit);
    const int8 bnd = g ? bnd1 : bnd0;
    const uint bstart = blk * s;
    const uint bend = min(bstart + s, end);
    const uint ntile = (bend - bstart + KT - 1) / KT;
#if PAIR
    const uint nit = (ntile + KS - 1) / KS;     // uniform over the work-group: two barriers a step
    for (uint it = 0; it < nit; ++it) {
      const uint ti = KG + it * KS;
      const uint t0 = bstart + ti * KT;
      const bool act = ti < ntile, qk = act && !helper;
#ifdef KV_PAGED
      if (act) { KV_PAGE_AT(t0) }
      const int ph = (int)min(end - pgs, (uint)KV_PAGED);   // the page's rows the surfaces may read
#endif
#if PVX
      if (helper && act) {                      // the step's V rows into the cache while the pairs compute S
        for (uint c = qi - RB * DS; c < HD * (KV8 ? 1u : 2u) / 64u; c += PVX)
          intel_sub_group_2d_block_prefetch_16b_32r16x2c(
              (__global void*)((__global const char*)KV_V + (size_t)j * HD * (KV8 ? 1u : 2u)), HD * (KV8 ? 1 : 2),
              (int)KV_H, KV_HEADS * HD * (KV8 ? 1 : 2), (int2)((int)(32u * c), (int)KV_Y(t0)));
      }
#endif
#if SOLO
      // ---- S: sub-group (g, b) = (qi / 2, qi % 2) computes key atom b of row blocks [g SRB, + SRB) (K read and
      // widened once for them), raw into SLM; then row block qi's owner reads both atoms, scales and masks ----
      if (act && qi < NSS) {
        const uint sb = qi & 1u, r0 = (qi >> 1) * SRB;
        float8 sr[SRB];
#pragma unroll
        for (uint i = 0; i < SRB; ++i) sr[i] = (float8)(0.0f);
        S_ATOM_RB(sr, r0, t0 + 16u * sb)
#pragma unroll
        for (uint i = 0; i < SRB; ++i)
          if (r0 + i < RB) intel_sub_group_block_write8((__local uint*)&sx[((k * RB + r0 + i) * 2u + sb) * 128u], as_uint8(sr[i]));
#ifdef TREE
        // a tile holding list keys: key atom 0's sub-groups also take q K^T against the 16 list slots (S_ATOM_RB at
        // pos - the walk's own product for each key, so a score moved to a row's path is the one the chain list
        // computes for it) into slx (uniform)
        if (sb == 0u && t0 + KT > pos) {
          const uint end = pos + n_tot;   // the surface's rows: every list row (a row's ancestors may lie past its depth)
#pragma unroll
          for (uint i = 0; i < SRB; ++i) sr[i] = (float8)(0.0f);
          S_ATOM_RB(sr, r0, pos)
#pragma unroll
          for (uint i = 0; i < SRB; ++i)
            if (r0 + i < RB) intel_sub_group_block_write8((__local uint*)&slx[(k * RB + r0 + i) * 128u], as_uint8(sr[i]));
        }
#endif
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (qk) {
        float8 sacc[NKA];
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          sacc[b] = as_float8(intel_sub_group_block_read8((__local const uint*)&sx[((k * RB + rb) * 2u + b) * 128u]));
          S_MASK(sacc[b], t0 + 16u * b)
        }
#else
      // ---- S's key atom ds, scaled and masked, swapped with the pair's other atom ----
      float8 so = (float8)(0.0f);
      if (qk) {
        S_ATOM(so, t0 + 16u * ds)
        S_MASK(so, t0 + 16u * ds)
        intel_sub_group_block_write8((__local uint*)&sx[sgid * 128u], as_uint8(so));
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      if (qk) {
        const float8 sp = as_float8(intel_sub_group_block_read8((__local const uint*)&sx[(sgid ^ 1u) * 128u]));
        float8 sacc[NKA];
        sacc[0] = ds == 0u ? so : sp;
        sacc[1] = ds == 0u ? sp : so;
#endif
        float8 tmax = (float8)(-INFINITY);
#pragma unroll
        for (uint b = 0; b < NKA; ++b) tmax = fmax(tmax, sacc[b]);
#if KV8
        float svl[NKA];
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          const uint key = t0 + 16u * b + l;
          svl[b] = key < end ? kv8_f16f(KV_VS[(size_t)KV_KEY(key) * KV_HEADS + j]) : 0.0f;
        }
#endif
#else
    for (uint ti = k; ti < ntile; ti += KS) {   // uniform per sub-group; no barrier inside
      const uint t0 = bstart + ti * KT;
#ifdef KV_PAGED
      KV_PAGE_AT(t0)
      const int ph = (int)min(end - pgs, (uint)KV_PAGED);
#endif
      {
        // ---- S = q K^T over 16 dim atoms ----
        float8 sacc[NKA];
#pragma unroll
        for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);
#if KV8
#pragma unroll
        for (uint b = 0; b < NKA; ++b) S_ATOM(sacc[b], t0 + 16u * b)
#else
#pragma unroll
        for (uint kk = 0; kk < NDA; ++kk) {     // main's order: q's atom read once for both key atoms
          const short8 qa = as_short8(intel_sub_group_block_read_us8(&qs[(rb * NDA + kk) * 128]));
#if QSPLIT
          const short8 ql = as_short8(intel_sub_group_block_read_us8(&qsl[(rb * NDA + kk) * 128]));
#endif
#pragma unroll
          for (uint b = 0; b < NKA; ++b) {
            uint kb[8];
            intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
                (__global void*)KV_K, KV_HEADS * HD * 2, (int)KV_H, KV_HEADS * HD * 2,
                (int2)((int)((j * HD + 16u * kk) / 2u), (int)(KV_Y(t0) + 16u * b)), kb);
            sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(vload8(0, kb)), sacc[b]);
#if QSPLIT
            sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(ql, as_int8(vload8(0, kb)), sacc[b]);
#endif
          }
        }
#endif
        // ---- scale, mask, the row max (component r = A row r, lane = key t0 + 16 b + l) ----
        float8 tmax = (float8)(-INFINITY);
#if KV8
        float svl[NKA];
#endif
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          S_MASK(sacc[b], t0 + 16u * b)
#if KV8
          const uint key = t0 + 16u * b + l;
          svl[b] = key < end ? kv8_f16f(KV_VS[(size_t)KV_KEY(key) * KV_HEADS + j]) : 0.0f;
#endif
          tmax = fmax(tmax, sacc[b]);
        }
#endif  // PAIR
        float8 mnew;
#define RED(r) mnew.s##r = fmax(mrow.s##r, sub_group_reduce_max(tmax.s##r));
        FOR8(RED)
#undef RED
        // corr / p with the whole-skip of a row that has seen no key yet (header)
        const int8 seen = isfinite(mnew);       // -1 where mnew is finite
        const float8 corr = select((float8)(1.0f), exp(mrow - mnew), seen);
        float8 psum = (float8)(0.0f);
        short8 pa[NKA];
#if PSPLIT
        short8 pl[NKA];                         // P's lo half (header, PSPLIT)
#endif
#pragma unroll
        for (uint b = 0; b < NKA; ++b) {
          const float8 p = select((float8)(0.0f), exp(sacc[b] - mnew), seen);
          psum += p;
#if KV8
          const float8 pv = p * svl[b];
#else
          const float8 pv = p;
#endif
#if PSPLIT
#define CV(r)                                                   \
  {                                                             \
    const ushort hi = rne_bf16(pv.s##r);                        \
    pa[b].s##r = as_short(hi);                                  \
    pl[b].s##r = as_short(rne_bf16(pv.s##r - bf16f(hi)));       \
  }
#else
#define CV(r) pa[b].s##r = as_short(rne_bf16(pv.s##r));
#endif
          FOR8(CV)
#undef CV
        }
        float8 rsum;
#define SUM(r) rsum.s##r = sub_group_reduce_add(psum.s##r);
        FOR8(SUM)
#undef SUM
        lsum = select(lsum, lsum * corr + rsum, seen);
        mrow = select(mrow, mnew, seen);
#if PAIR
        // publish the row block's P and corr (ds 0 the hi halves and corr, ds 1 the lo halves: equal in the pair)
        if (ds == 0u) {
          intel_sub_group_block_write_us8(&spp[((k * RB + rb) * 4u + 0u) * 128u], as_ushort8(pa[0]));
          intel_sub_group_block_write_us8(&spp[((k * RB + rb) * 4u + 1u) * 128u], as_ushort8(pa[1]));
          intel_sub_group_block_write8((__local uint*)&spc[(k * RB + rb) * 128u], as_uint8(corr));
#if SOLO
        }
        {
#else
        } else {
#endif
          intel_sub_group_block_write_us8(&spp[((k * RB + rb) * 4u + 2u) * 128u], as_ushort8(pl[0]));
          intel_sub_group_block_write_us8(&spp[((k * RB + rb) * 4u + 3u) * 128u], as_ushort8(pl[1]));
        }
#ifdef TREE
        if (t0 + KT > pos) {   // a tile holding list keys: the row block's P for attn_verify_tree_pv (header)
          __global ushort* const tp = TF_P(j * GQA + rb, c0 / RCROWS, g, blk - pos / s, k);
          intel_sub_group_block_write_us8(tp, as_ushort8(pa[0]));
          intel_sub_group_block_write_us8(tp + 128u, as_ushort8(pa[1]));
          intel_sub_group_block_write_us8(tp + 256u, as_ushort8(pl[0]));
          intel_sub_group_block_write_us8(tp + 384u, as_ushort8(pl[1]));
        }
#endif
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#if KS == 1
      if (act) {
        // ---- O += P V: this sub-group's dim atoms, its group's row blocks; P and corr read a row block at a time ----
#pragma unroll
        for (uint a = 0; a < NAM; ++a) {
          if (a >= na) break;                   // uniform
          const uint dim0 = 16u * (a0 + a);
          uint vb[16];                          // 32 keys x 16 dims as key pairs (VNNI; rows past `end`: 0)
          intel_sub_group_2d_block_read_transform_16b_32r16x1c(
              (__global void*)KV_V, KV_HEADS * HD * 2, (int)KV_H, KV_HEADS * HD * 2, (int2)((int)(j * HD + dim0), (int)KV_Y(t0)),
              vb);
#pragma unroll
          for (uint r3 = 0; r3 < NRO; ++r3) {
            const uint r2 = rb0 + r3;
            const float8 cr = as_float8(intel_sub_group_block_read8((__local const uint*)&spc[r2 * 128u]));
            short8 pr[4];
#pragma unroll
            for (uint i = 0; i < 4u; ++i) pr[i] = as_short8(intel_sub_group_block_read_us8(&spp[(r2 * 4u + i) * 128u]));
            o[r3][a] *= cr;
            o[r3][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[0], as_int8(vload8(0, vb)), o[r3][a]);
            o[r3][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[1], as_int8(vload8(0, vb + 8u)), o[r3][a]);
#if PSPLIT
            o[r3][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[2], as_int8(vload8(0, vb)), o[r3][a]);
            o[r3][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[3], as_int8(vload8(0, vb + 8u)), o[r3][a]);
#endif
          }
        }
      }
#else
      if (act) {
#if SOLO
        // ---- O += P V: this sub-group's dim atoms (V read and widened first), then a row block at a time ----
        uint vb[NAM][16];                       // 32 keys x 16 dims as key pairs (VNNI; rows past `end`: 0)
#pragma unroll
        for (uint a = 0; a < NAM; ++a) {
          if (a >= na) break;                   // uniform
          const uint dim0 = 16u * (a0 + a);
#if KV8
          uint v4[8];
          intel_sub_group_2d_block_read_transform_8b_32r16x1c(
              (__global void*)KV_V, KV_HEADS * HD, (int)KV_H, KV_HEADS * HD, (int2)((int)(j * HD + dim0), (int)KV_Y(t0)), v4);
#pragma unroll
          for (uint i = 0; i < 8u; ++i) {
            const uint2 pw = kv8_bf4(v4[i]);
            vb[a][2u * i] = pw.x;
            vb[a][2u * i + 1u] = pw.y;
          }
#else
          intel_sub_group_2d_block_read_transform_16b_32r16x1c(
              (__global void*)KV_V, KV_HEADS * HD * 2, (int)KV_H, KV_HEADS * HD * 2, (int2)((int)(j * HD + dim0), (int)KV_Y(t0)),
              vb[a]);
#endif
        }
#ifdef TREE
        // A tile holding list keys: the rows off the top-1 chain take P zero below and keep their corrected O exactly
        // (their P V is attn_verify_tree_pv's, header)
        short8 offm = (short8)(0);            // -1: a row off the top-1 chain
        if (t0 + KT > pos) {
#define OFFM(r) offm.s##r = r < n_row && !chn_l[r] ? (short)-1 : (short)0;
          FOR8(OFFM)
#undef OFFM
        }
#endif
#pragma unroll
        for (uint r2 = 0; r2 < RB; ++r2) {
          short8 pr[4];
#pragma unroll
          for (uint i = 0; i < 4u; ++i)
            pr[i] = as_short8(intel_sub_group_block_read_us8(&spp[((k * RB + r2) * 4u + i) * 128u]));
#ifdef TREE
#pragma unroll
          for (uint i = 0; i < 4u; ++i) pr[i] = select(pr[i], (short8)(0), offm);
#endif
          const float8 cr = as_float8(intel_sub_group_block_read8((__local const uint*)&spc[(k * RB + r2) * 128u]));
#pragma unroll
          for (uint a = 0; a < NAM; ++a) {
            o[r2][a] *= cr;
            if (a >= na) continue;              // uniform
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[0], as_int8(vload8(0, vb[a])), o[r2][a]);
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[1], as_int8(vload8(0, vb[a] + 8u)), o[r2][a]);
#if PSPLIT
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[2], as_int8(vload8(0, vb[a])), o[r2][a]);
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[3], as_int8(vload8(0, vb[a] + 8u)), o[r2][a]);
#endif
          }
        }
#else
        // ---- O += P V: this sub-group's dim atoms, every row block ----
        short8 pr[RB][4];
#pragma unroll
        for (uint r2 = 0; r2 < RB; ++r2) {
#pragma unroll
          for (uint i = 0; i < 4u; ++i)
            pr[r2][i] = as_short8(intel_sub_group_block_read_us8(&spp[((k * RB + r2) * 4u + i) * 128u]));
          const float8 cr = as_float8(intel_sub_group_block_read8((__local const uint*)&spc[(k * RB + r2) * 128u]));
#pragma unroll
          for (uint a = 0; a < NAM; ++a) o[r2][a] *= cr;
        }
#pragma unroll
        for (uint a = 0; a < NAM; ++a) {
          if (a >= na) break;                   // uniform
          const uint dim0 = 16u * (a0 + a);
          uint vb[16];                          // 32 keys x 16 dims as key pairs (VNNI; rows past `end`: 0)
#if KV8
          uint v4[8];
          intel_sub_group_2d_block_read_transform_8b_32r16x1c(
              (__global void*)KV_V, KV_HEADS * HD, (int)KV_H, KV_HEADS * HD, (int2)((int)(j * HD + dim0), (int)KV_Y(t0)), v4);
#pragma unroll
          for (uint i = 0; i < 8u; ++i) {
            const uint2 pw = kv8_bf4(v4[i]);
            vb[2u * i] = pw.x;
            vb[2u * i + 1u] = pw.y;
          }
#else
          intel_sub_group_2d_block_read_transform_16b_32r16x1c(
              (__global void*)KV_V, KV_HEADS * HD * 2, (int)KV_H, KV_HEADS * HD * 2, (int2)((int)(j * HD + dim0), (int)KV_Y(t0)),
              vb);
#endif
#pragma unroll
          for (uint r2 = 0; r2 < RB; ++r2) {
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[r2][0], as_int8(vload8(0, vb)), o[r2][a]);
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[r2][1], as_int8(vload8(0, vb + 8u)), o[r2][a]);
#if PSPLIT
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[r2][2], as_int8(vload8(0, vb)), o[r2][a]);
            o[r2][a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[r2][3], as_int8(vload8(0, vb + 8u)), o[r2][a]);
#endif
          }
        }
#endif  // SOLO
      }
#endif  // KS == 1
#else
#pragma unroll
        for (uint dd = 0; dd < NDD; ++dd) o[dd] *= corr;
        // ---- O += P V over this sub-group's dims [ds DSPLIT, + DSPLIT) ----
#pragma unroll
        for (uint b = 0; b < NKA; b += 2)
#pragma unroll
          for (uint dd = 0; dd < NDD; dd += 2) {
            const uint dim0 = ds * DSPLIT + 16u * dd;
            uint vb[32];   // [c * 16 + jj]: c = dim half of 32 dims, jj = key pair of 32 keys
#if KV8
#pragma unroll
            for (uint c = 0; c < 2u; ++c) {
              // 32 keys x 16 dims of int8 V by the 8-bit VNNI-transform read (lane = dim; dword i = keys 4 i .. 4 i + 3,
              // rows past `end` read as 0), then each key pair as two exact bf16
              uint v4[8];
              intel_sub_group_2d_block_read_transform_8b_32r16x1c(
                  (__global void*)KV_V, KV_HEADS * HD, (int)KV_H, KV_HEADS * HD,
                  (int2)((int)(j * HD + dim0 + 16u * c), (int)(KV_Y(t0) + 16u * b)), v4);
#pragma unroll
              for (uint i = 0; i < 8u; ++i) {
                const uint2 pw = kv8_bf4(v4[i]);
                vb[c * 16u + 2u * i] = pw.x;
                vb[c * 16u + 2u * i + 1u] = pw.y;
              }
            }
#else
            intel_sub_group_2d_block_read_transform_16b_32r16x2c(
                (__global void*)KV_V, KV_HEADS * HD * 2, (int)KV_H, KV_HEADS * HD * 2,
                (int2)((int)(j * HD + dim0), (int)(KV_Y(t0) + 16u * b)), vb);
#endif
#pragma unroll
            for (uint c = 0; c < 2u; ++c)
#pragma unroll
              for (uint kh = 0; kh < 2u; ++kh)
                o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    pa[b + kh], as_int8(vload8(0, vb + c * 16u + 8u * kh)), o[dd + c]);
#if PSPLIT
#pragma unroll
            for (uint c = 0; c < 2u; ++c)
#pragma unroll
              for (uint kh = 0; kh < 2u; ++kh)
                o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(
                    pl[b + kh], as_int8(vload8(0, vb + c * 16u + 8u * kh)), o[dd + c]);
#endif
          }
      }
#endif  // PAIR
    }
  }

#ifdef TREE
  // the rows off the top-1 chain whose list keys start in or before this block: this slice's O and row maximum for
  // attn_verify_tree_pv (header)
#define TOWN(r)                                                                                       \
  {                                                                                                   \
    const uint d = dep_l[r], s = d < msplit ? s0 : s1;                                                \
    if (r < n_row && !chn_l[r] && blk * s <= pos + d && blk * s + s > pos) {                           \
      const uint sl = blk - pos / s;                                                                  \
      _Pragma("unroll") for (uint r2 = 0; r2 < RB; ++r2)                                              \
        _Pragma("unroll") for (uint a = 0; a < NAM; ++a)                                              \
          if (a < na) TF_O(j * GQA + r2, c0 + r, sl, k)[16u * (a0 + a) + l] = o[r2][a].s##r;          \
      if (!helper && l == 0u) *TF_M(j * GQA + rb, c0 + r, sl, k) = mrow.s##r;                         \
    }                                                                                                 \
  }
  FOR8(TOWN)
#undef TOWN
#endif
  // ---- the slice merge (slice order) and the partial write ----
#if PAIR && KS == 1
  // No slice merge: the dim owners write O for their row blocks, the pair's ds 0 its row maxima and sums.
#pragma unroll
  for (uint r3 = 0; r3 < NRO; ++r3) {
#define OUT(r)                                                                          \
  {                                                                                     \
    uint qq, mm;                                                                        \
    bool oo;                                                                            \
    row_of(rb0 + r3, r, &qq, &mm, &oo);                                                 \
    if (oo && mm < NROWS && (ROWK(mm) < msplit ? live0 : live1)) {                      \
      __global float* restrict out = PART_AT(j * GQA + qq, mm); \
      _Pragma("unroll") for (uint a = 0; a < NAM; ++a)                                  \
        if (a < na) out[2 + 16u * (a0 + a) + l] = o[r3][a].s##r;                        \
    }                                                                                   \
  }
    FOR8(OUT)
#undef OUT
  }
  if (ds == 0u && l == 0u && !helper) {
#define OUTS(r)                                                                         \
  if (okv.s##r && ((ROWK(mv.s##r) < msplit) ? live0 : live1)) {                         \
    __global float* restrict out =                                                      \
        PART_AT(j * GQA + qhv.s##r, mv.s##r); \
    out[0] = mrow.s##r;                                                                 \
    out[1] = lsum.s##r;                                                                 \
  }
    FOR8(OUTS)
#undef OUTS
  }
#elif PAIR
#ifdef SLICE_WG
  // the second work-group: each slice's own state for attn_verify_slice_merge, written as the merge's last slice
  // writes the partial (header, SLICE_WG); uniform over the work-group
  if (get_group_id(2) > 0u) {
#pragma unroll
    for (uint r2 = 0; r2 < RB; ++r2) {
#define RAW(r)                                                                          \
  {                                                                                     \
    uint qq, mm;                                                                        \
    bool oo;                                                                            \
    row_of(r2, r, &qq, &mm, &oo);                                                       \
    if (oo && mm < NROWS && (ROWK(mm) < msplit ? live0 : live1)) {                      \
      __global float* restrict out = XPART_AT(k, j * GQA + qq, mm);                     \
      _Pragma("unroll") for (uint a = 0; a < NAM; ++a)                                  \
        if (a < na) out[2 + 16u * (a0 + a) + l] = o[r2][a].s##r;                        \
      if (r2 == rb && ds == 0u && l == 0u && !helper) { out[0] = mrow.s##r; out[1] = lsum.s##r; } \
    }                                                                                   \
  }
      FOR8(RAW)
#undef RAW
    }
    return;
  }
#endif
  // Split as P V was (header): the dim owners merge O for every row block, the pair's ds 0 its sums and maxima.
#if SOLO
  __local float* const macc = (__local float*)qm;   // [rb][r][dim]: q's staging, read last before the barrier below
#else
  __local float macc[RB * 8 * HD];              // [rb][r][dim]
#endif
  __local float mown[KSL * RB * 8];             // [slice][rb][r]: the slice's own row maximum
  __local float msm[RB * 8];                    // [rb][r]: the merged row sum so far
  if (ds == 0u && !helper) {
#define PM(r) if (l == r) mown[(k * RB + rb) * 8u + r] = mrow.s##r;
    FOR8(PM)
#undef PM
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint k2 = 0; k2 < KSL; ++k2) {
    if (k == k2) {
      if (k2 > 0) {
#pragma unroll
        for (uint r2 = 0; r2 < RB; ++r2) {
#define MRG(r)                                                                          \
  {                                                                                     \
    float ma = mown[r2 * 8u + r];                                                       \
    for (uint k3 = 1; k3 < k2; ++k3) ma = fmax(ma, mown[(k3 * RB + r2) * 8u + r]);      \
    const float mb = mown[(k2 * RB + r2) * 8u + r];                                     \
    const float nmx = fmax(ma, mb);                                                     \
    if (nmx > -INFINITY) {                                                              \
      const float ca = exp(ma - nmx), cb = exp(mb - nmx);                               \
      _Pragma("unroll") for (uint a = 0; a < NAM; ++a)                                  \
        if (a < na) {                                                                   \
          const float aa = macc[(r2 * 8u + r) * HD + 16u * (a0 + a) + l];               \
          o[r2][a].s##r = fma(aa, ca, o[r2][a].s##r * cb);                              \
        }                                                                               \
      if (r2 == rb && ds == 0u && !helper) {                                            \
        lsum.s##r = fma(msm[rb * 8u + r], ca, lsum.s##r * cb);                          \
        mrow.s##r = nmx;                                                                \
      }                                                                                 \
    }                                                                                   \
  }
          FOR8(MRG)
#undef MRG
        }
      }
      if (k2 + 1 < KSL) {
#pragma unroll
        for (uint r2 = 0; r2 < RB; ++r2)
#pragma unroll
          for (uint a = 0; a < NAM; ++a)
            if (a < na) {
#define PUT(r) macc[(r2 * 8u + r) * HD + 16u * (a0 + a) + l] = o[r2][a].s##r;
              FOR8(PUT)
#undef PUT
            }
        if (ds == 0u && l == 0u && !helper) {
#define PUTS(r) msm[rb * 8u + r] = lsum.s##r;
          FOR8(PUTS)
#undef PUTS
        }
      } else {
#pragma unroll
        for (uint r2 = 0; r2 < RB; ++r2) {
#define OUT(r)                                                                          \
  {                                                                                     \
    uint qq, mm;                                                                        \
    bool oo;                                                                            \
    row_of(r2, r, &qq, &mm, &oo);                                                       \
    if (oo && mm < NROWS && (ROWK(mm) < msplit ? live0 : live1)) {                      \
      __global float* restrict out = PART_AT(j * GQA + qq, mm); \
      _Pragma("unroll") for (uint a = 0; a < NAM; ++a)                                  \
        if (a < na) out[2 + 16u * (a0 + a) + l] = o[r2][a].s##r;                        \
      if (r2 == rb && ds == 0u && l == 0u && !helper) { out[0] = mrow.s##r; out[1] = lsum.s##r; } \
    }                                                                                   \
  }
          FOR8(OUT)
#undef OUT
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#else
#define OUT(r)                                                                          \
  if (okv.s##r && ((ROWK(mv.s##r) < msplit) ? live0 : live1)) {                         \
    __global float* restrict out =                                                      \
        PART_AT(j * GQA + qhv.s##r, mv.s##r); \
    _Pragma("unroll") for (uint dd = 0; dd < NDD; ++dd) out[2 + ds * DSPLIT + 16u * dd + l] = o[dd].s##r; \
    if (ds == 0 && l == 0) { out[0] = mrow.s##r; out[1] = lsum.s##r; }                  \
  }
#if KS == 1
  FOR8(OUT)
#else
  __local float macc[RB * 8 * HD];              // [rb][r][dim]
  __local float mms[RB * DS * 8 * 2];           // [rb][ds][r]{m, sm}: one copy per dim half
  for (uint k2 = 0; k2 < KS; ++k2) {
    if (k == k2) {
      __local float* ms = &mms[((rb * DS + ds) * 8) * 2];
      if (k2 > 0) {                             // merge the slices before this one into mine
#define MRG(r)                                                                          \
  {                                                                                     \
    const float ma = ms[2 * r], sa = ms[2 * r + 1];                                     \
    const float nmx = fmax(ma, mrow.s##r);                                              \
    if (nmx > -INFINITY) {                                                              \
      const float ca = exp(ma - nmx), cb = exp(mrow.s##r - nmx);                        \
      _Pragma("unroll") for (uint dd = 0; dd < NDD; ++dd) {                                          \
        const float aa = macc[(rb * 8 + r) * HD + ds * DSPLIT + 16u * dd + l];          \
        o[dd].s##r = fma(aa, ca, o[dd].s##r * cb);                                      \
      }                                                                                 \
      lsum.s##r = fma(sa, ca, lsum.s##r * cb);                                          \
      mrow.s##r = nmx;                                                                  \
    }                                                                                   \
  }
        FOR8(MRG)
#undef MRG
      }
      if (k2 + 1 < KS) {
#define PUT(r)                                                                          \
  _Pragma("unroll") for (uint dd = 0; dd < NDD; ++dd) macc[(rb * 8 + r) * HD + ds * DSPLIT + 16u * dd + l] = o[dd].s##r; \
  if (l == 0) { ms[2 * r] = mrow.s##r; ms[2 * r + 1] = lsum.s##r; }
        FOR8(PUT)
#undef PUT
      } else {
        FOR8(OUT)
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#endif
#undef OUT
#endif  // PAIR
}

#ifdef SLICE_WG
// The second work-group's slices into the first one's partial (header, SLICE_WG): work-group (q head, block), lane d
// one output dim; per live row, slices KSL .. KS - 1 in order by the walk's merge (the maximum so far against the
// slice's own, both -INF keeping the later slice's state), the row's maximum and sum on every lane, lane 0 writing them.
// The live rows are the walk's (its strides, groups and bounds).
__attribute__((reqd_work_group_size(HD, 1, 1)))
__kernel void attn_verify_slice_merge(__global const uint* restrict ctrl, __global float* restrict attn_part) {
  const uint blk = get_group_id(1), qh = get_group_id(0), d = get_local_id(0);
  const uint pos = ctrl[CTRL_POS];
  const uint n_act = min(ctrl[CTRL_NACT], (uint)M);
  if (n_act == 0) return;
  const uint s0 = v2_ppw(pos + 1), s1 = v2_ppw(pos + n_act);
  uint msplit = 1;
  while (msplit < n_act && v2_ppw(pos + msplit + 1) == s0) ++msplit;
  const bool live0 = blk * s0 < pos + msplit;
  const bool live1 = msplit < n_act && blk * s1 < pos + n_act;
  for (uint mm = 0; mm < n_act; ++mm) {
    if (!(mm < msplit ? live0 : live1)) continue;   // uniform
    __global float* restrict out = PART_AT(qh, mm);
    float ma = out[0], sa = out[1], aa = out[2 + d];
    for (uint s = 0; s < KSL; ++s) {
      __global const float* restrict sl = XPART_AT(s, qh, mm);
      const float mb = sl[0];
      const float nmx = fmax(ma, mb);
      if (nmx > -INFINITY) {
        const float ca = exp(ma - nmx), cb = exp(mb - nmx);
        aa = fma(aa, ca, sl[2 + d] * cb);
        sa = fma(sa, ca, sl[1] * cb);
        ma = nmx;
      } else {
        aa = sl[2 + d];
        sa = sl[1];
        ma = mb;
      }
    }
    barrier(CLK_GLOBAL_MEM_FENCE);   // every lane has read the row's maximum and sum
    out[2 + d] = aa;
    if (d == 0u) {
      out[0] = ma;
      out[1] = sa;
    }
  }
}
#endif

#ifdef TREE
// The rows off the top-1 chain (header, TREE): work-group (2 row + sl, q head), sub-group a dim atom. The row's walk
// values as the walk derives them for its chunk (lane = list row); for each slice its list tile's P V over V in the
// row's path order from the slice's saved O (the walk's DPAS chain, the row in A row 0: a DPAS output row is its own),
// then the slice merge in slice order as the walk's, into the row's O words of the block's partial (its maximum and sum
// are the walk's).
__attribute__((reqd_work_group_size(SG * NDA, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_verify_tree_pv(__global const uint* restrict ctrl, __global const ushort* restrict kv_v,
                                  __global const float* restrict tfix, __global float* restrict attn_part) {
  const uint gm = get_group_id(0) / 2u, sl = get_group_id(0) % 2u, qh = get_group_id(1), j = qh / GQA;
  const uint dim0 = 16u * get_sub_group_id(), l = get_sub_group_local_id();
  __global const uchar* const td = (__global const uchar*)(ctrl + CTRL_TREE);
  const uint pos = ctrl[CTRL_POS];
  const uint n_tot = min(ctrl[CTRL_NACT], (uint)RCHUNK);
  const uint am = ((__global const ushort*)(td + TREE_ANC))[gm];
  if (gm >= n_tot || am == (2u << gm) - 1u) return;   // past the list, or the top-1 chain's row (uniform)
  const uint dl = min((uint)td[TREE_DEPTH + l], 15u);   // lane l: list row l's depth
  const uint c0 = gm / RCROWS * RCROWS;
  const uint n_act = sub_group_reduce_max(l >= c0 && l < min(c0 + (uint)M, n_tot) ? dl + 1u : 0u);
  const uint s0 = v2_ppw(pos + 1), s1 = v2_ppw(pos + n_act);
  uint msplit = 1;
  while (msplit < n_act && v2_ppw(pos + msplit + 1) == s0) ++msplit;
  const uint d = sub_group_broadcast(dl, gm);
  const uint g = d < msplit ? 0u : 1u, s = g ? s1 : s0, end = pos + (g ? n_act : msplit);
  const uint blk = pos / s + sl, bstart = blk * s;
  if (blk >= TGT || bstart > pos + d) return;   // no block slot sl for the row (uniform)
  uint pl = 0;                                  // lane t: the list row of the row's ancestor at depth t
  for (uint a = 0; a < 16u; ++a)
    if (((am >> a) & 1u) && sub_group_broadcast(dl, a) == l) pl = a;
  const uint ntile = (min(bstart + s, end) - bstart + KT - 1) / KT;
  const uint tfirst = pos >= bstart + KT ? (pos - bstart - KT) / KT + 1u : 0u;   // the first tile holding list keys
  float on[KS], mk[KS];
#pragma unroll
  for (uint k = 0; k < KS; ++k) {
    on[k] = TF_O(qh, gm, sl, k)[dim0 + l];
    mk[k] = *TF_M(qh, gm, sl, k);
  }
#pragma unroll
  for (uint k = 0; k < KS; ++k) {
    // the slice's tile holding list keys (tiles k, k + KS, ...; at most two hold them, consecutive)
    const uint ti = tfirst + (k + KS - tfirst % KS) % KS;
    if (ti >= ntile) continue;
    const uint t0 = bstart + ti * KT;
    // the walk's V tile, its list keys pos + t (t <= d) the V of the row's ancestor at depth t
    uint vb[16];
    intel_sub_group_2d_block_read_transform_16b_32r16x1c((__global void*)kv_v, KV_HEADS * HD * 2, (int)end,
                                                         KV_HEADS * HD * 2, (int2)((int)(j * HD + dim0), (int)t0), vb);
#pragma unroll
    for (uint q = 0; q < 2u * 16u; ++q) {
      const int t = (int)(t0 + q) - (int)pos;
      if (t >= 0 && t <= (int)d) {
        const uint w = kv_v[((size_t)(pos + intel_sub_group_shuffle(pl, (uint)t)) * KV_HEADS + j) * HD + dim0 + l];
        vb[q / 2u] = (q & 1u) ? (vb[q / 2u] & 0xFFFFu) | (w << 16) : (vb[q / 2u] & 0xFFFF0000u) | w;
      }
    }
    __global const ushort* const pp = TF_P(qh, c0 / RCROWS, g, sl, k) + (gm - c0) * 16u + l;
    short8 pr[4];
#pragma unroll
    for (uint i = 0; i < 4u; ++i) {
      pr[i] = (short8)(0);
      pr[i].s0 = as_short(pp[i * 128u]);
    }
    float8 o = (float8)(0.0f);
    o.s0 = on[k];
    o = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[0], as_int8(vload8(0, vb)), o);
    o = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[1], as_int8(vload8(0, vb + 8u)), o);
#if PSPLIT
    o = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[2], as_int8(vload8(0, vb)), o);
    o = intel_sub_group_bf16_bf16_matrix_mad_k16(pr[3], as_int8(vload8(0, vb + 8u)), o);
#endif
    on[k] = o.s0;
  }
  float acc = on[0];
#pragma unroll
  for (uint k2 = 1; k2 < KS; ++k2) {
    float ma = mk[0];
    for (uint k3 = 1; k3 < k2; ++k3) ma = fmax(ma, mk[k3]);
    const float mb = mk[k2], nmx = fmax(ma, mb);
    if (nmx > -INFINITY) {
      const float ca = exp(ma - nmx), cb = exp(mb - nmx);
      acc = fma(acc, ca, on[k2] * cb);
    } else {
      acc = on[k2];
    }
  }
  attn_part[(((size_t)qh * TGT + blk) * RCHUNK + gm) * PART + 2u + dim0 + l] = acc;
}
#endif
#endif  // EAGER
