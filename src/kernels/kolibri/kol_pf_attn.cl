// kol_pf_attn.cl - Kolibri-1's prefill attention - flash
// attention carried to head_dim 128, at GQA 12, with Kolibri's two layer kinds and no output gate:
//
//   kol_pf_flash_attn(q, kv_k, kv_v, out, pos, C)   grid (ceil(C / RPW), KV_HEADS, GQA / HPW), 256 GRF
//     q      fp32 [kPfC][Q_HEADS][128]   kol_attn_prep's q (bf16 values: q/k head norm, RoPE in a sliding
//                                       layer) - Kolibri's decode prep kernel at M = kPfC, S = 1
//     kv_k   bf16 [rows][KV_HEADS][128]  this layer's keys: SLIDING the 4096-slot ring (key k at row
//     kv_v                              k & (RING - 1)), else the growing cache (key k at row k); the
//                                       chunk's own rows were written by kol_attn_prep first
//     out    bf16 [C][Q_HEADS x 128]     rne(o / l) - o_proj's A operand (no gate: Kolibri has none)
//
// **The window** (pinned: 513 keys INCLUDING the query). Row t of a chunk at `pos` sits
// at p = pos + t and sees keys k with k <= p and, SLIDING, k > p - WINDOW (i.e. k >= p - 512) - some
// from the ring (positions before pos, the previous chunks' writes) and some from this chunk. A sub-
// group's 8 rows start at p0 = pos + r0; its key tiles run from KT x floor(max(0, p0 - (WINDOW - 1)) /
// KT) (SLIDING; 0 for a full layer) up to its last row: ABSOLUTE multiples of KT, and RING % KT == 0, so
// every tile is KT contiguous ring rows and no 2D block read crosses the ring's end. A chunk of kPfC =
// 2048 rows needs keys [pos - 512, pos + 2047]: 2560 < 4096 slots, so this chunk's writes never
// overwrite a key one of its rows still reads (the reason for Kolibri's 4096-slot ring).
//
// **A wholly masked tile adds exact zeros.** Every tile a row walks lies within its group's span, but a
// row's FIRST tile may hold none of ITS keys (the group's first row reaches further back): the online
// softmax runs with m_safe = (m_new == -INF ? 0 : m_new), so such a tile leaves (m, l, o) exactly as
// they were (corr = exp(-INF) = 0 on zeros, p = exp(-INF) = 0); once a key was seen the update is
// the plain flash update (m_safe = m_new). So a row's result depends on the tiles that hold its keys -
// a function of its ABSOLUTE position alone, whatever chunk or row group it rides in: the prefill
// split argument (a split at a multiple of 64 is bitwise).
//
// **The flash walk at head_dim 128:** a sub-group owns 8 query rows of one head; O is NDA
// float8 (8 rows x 128 dims) in registers; S for one KV tile is KT/16 float8 with the row in the
// component and the key in the lane - the bf16 DPAS A-operand layout, so P goes to P·V with no data
// movement; K^T through the transposed 32-bit 2D read, V through the VNNI-transform read; the fp32
// online softmax; P as the P·V operand (two bf16 halves, KOL_PV_HL); q read from the prep's fp32 rows once (a row
// past C reads row C - 1: finite, never written); the scale 1 / sqrt(128).
// LFM3 (LFM3's text model, d1-Omni-2B; undefined on every other command line): one pass's own K / V rows, no ring
// (key k at row k), pos 0, q as kol_attn_prep LFM3 writes it (bf16 [C][Q_HEADS][128]). A sliding layer (WINDOW 256)
// is causal in its window; a full layer runs d1's `set` mask over the packed rows `[state][q1]..[qn]`: a state row
// (row < S) sees every row, every row sees the state, a question row sees its own question's rows `qspan[row]` =
// {first, end} - both ways, nothing causal. A state row's walk takes every key tile; a question row block takes the
// state's tiles, then the tiles from its first row's question start to its last row's question end. Epilogue:
// rne(rne(O / l) x g), g the row's head gate (kol_prep.cl LFM3's gate_out [C][Q_HEADS], a bf16 value).
// LFM2 (with LFM3 and QLANE: d1-Omni-2B's audio encoder, an LFM2; undefined on every other command line): the sliding
// layers' walk over one clip's rows at head_dim HD = 96 (6 dim atoms, scale 96^-0.5), causal in its window, with no
// gate: the epilogue is rne(O / l), and the kernel takes neither the `set` mask's arguments nor a gate.
#ifndef LFM3
#define LFM3 0
#endif
#ifndef LFM2
#define LFM2 0
#endif
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
// KV8 (`--kv-cache int8`; undefined on every other command line): Inkling's FULL layer over the int8 cache
// (kv8_scheme.h at head_dim 128, written by ink_prep.cl's INK_KV8 prefill build): Kc / Vc int8 [rows][KV_HEADS][128],
// their fp16 scales Ks / Vs [rows][KV_HEADS] after them; Q is the ROTATED q. kv8.cl's flash rule: K's int8 is the bf16
// DPAS operand as is (exact) and the dot is multiplied by the key's scale before the score scale; V's int8 likewise,
// its scale folded into P (P s_v, then the hi / lo halves); the row sum is P's, unscaled. The epilogue un-rotates
// each row's O / l (FWHT across the lanes, then the dim atoms) before the gate.
#ifndef KV8
#define KV8 0
#endif
#if KV8
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#endif
#ifndef KT
#error "kol_pf_attn: KT (KV positions per tile, a multiple of 32) must be defined"
#endif
#if KT % 32
#error "kol_pf_attn: KT must be a multiple of 32 (the P·V loop takes key atoms in pairs)"
#endif
#if !defined(RPW) || RPW % 8
#error "kol_pf_attn: RPW (rows per work-group per head) must be a multiple of 8"
#endif
#if !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(HPW)
#error "kol_pf_attn: Q_HEADS, KV_HEADS and HPW must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0 || (Q_HEADS / KV_HEADS) % HPW != 0
#error "kol_pf_attn: q-heads must be a multiple of kv-heads, and the GQA group of HPW"
#endif
#if !defined(EXP2) || !defined(WINDOW) || !defined(RING)
#error "kol_pf_attn: EXP2, WINDOW and RING must be defined (WINDOW 0 / RING 0: a full layer)"
#endif
#define SLIDING (WINDOW > 0)
#if SLIDING && !LFM3 && (RING == 0 || (RING & (RING - 1)) != 0 || RING % KT != 0 || RING < 2048 + WINDOW - 1)
#error "kol_pf_attn: the ring is a power of two of whole KT tiles holding a chunk and its window"
#endif
#if !SLIDING && RING != 0
#error "kol_pf_attn: a full layer has no ring (RING 0)"
#endif
#if LFM3 && (RING != 0 || PAIR || INK_PREFILL || KV8 || SPLIT)
#error "kol_pf_attn LFM3: the 8-row form over the pass's own rows (no ring, PAIR, INK_PREFILL, KV8 or SPLIT)"
#endif
// QLANE (LFM3's layers; undefined on every other command line): the transposed walk, the query in the lane, under the
// full layers' `set` mask or the sliding window (the form's comment at its kernel).
#ifndef QLANE
#define QLANE 0
#endif
#if QLANE && (!LFM3 || RPW != 16)
#error "kol_pf_attn QLANE: LFM3's layers, RPW 16 (a sub-group's rows)"
#endif
#if LFM2 && !(QLANE && SLIDING)
#error "kol_pf_attn LFM2: the sliding window on the query-in-the-lane walk (LFM3, QLANE, WINDOW)"
#endif
// SEGS (LFM3's text layers; undefined on every other command line): a pass holds several sequences one after another
// and `seg` (the last argument, u32 [C][4]) names each row's: seg[4 r] the first row g0 of row r's sequence,
// seg[4 r + 1] its end g1, seg[4 r + 2] the end of its state rows [g0, seg[4 r + 2]). A row sees keys of its own
// sequence only - the window stops at g0; under the `set` mask a state row sees [g0, g1), every row its sequence's
// state, a question row its `qspan` (absolute rows) - and `S` is not read. The key tiles are counted from g0, not from
// row 0, so a key sits in the tile and at the place it has in its sequence's own pass: the same scores, maxima, sums
// and P V in the same order, and each sequence's rows are its own pass's bytes. A row block that holds rows of several
// sequences walks once a sequence, the other sequences' rows masked (they see no key and are not written) - a row's
// numbers do not depend on the rows beside it.
#ifndef SEGS
#define SEGS 0
#endif
#if SEGS && (!LFM3 || LFM2 || !(QLANE || SLIDING))
#error "kol_pf_attn SEGS: LFM3's text layers - the query-in-the-lane forms, or the 8-row sliding form"
#endif
#ifndef HD
#define HD 128
#endif
#if LFM2 ? HD != 96 : HD != 128
#error "kol_pf_attn: head_dim 128 (LFM2: 96)"
#endif
#if KV8 && (SLIDING || !INK_PREFILL)
#error "kol_pf_attn KV8: Inkling's full layers (INK_PREFILL, WINDOW 0, the default path)"
#endif
// OUT_F32 1 (Inkling's prompt forms, the int8 prompt pass's operands from fp32): `out` is fp32 [C][Q_HEADS x 128], the
// gated output w / (1 + exp(-gate)) stored without its bf16 rounding (each value rounds to the bf16 form's word) -
// ink_int8.cl's ink_quant_rot QUANT_F32 reads the rows (a rotation block is two q heads, more than a work-group
// holds of a row).
#ifndef OUT_F32
#define OUT_F32 0
#endif
#if OUT_F32
#define OUT_T float
#define OUT_GATED(v) (v)
#else
#define OUT_T ushort
#define OUT_GATED(v) rne_bf16(v)
#endif
#ifndef PAIR
#define PAIR 0
#endif
// HEAVY_FIRST (the full layers' causal PAIR forms): the row blocks dispatched last first, so the work-groups with the
// longest key walks start first and the short ones fill the tail; each block's arithmetic unchanged (bitwise).
#ifndef HEAVY_FIRST
#define HEAVY_FIRST 0
#endif
#if HEAVY_FIRST && (!PAIR || SLIDING || defined(BATCH_ROWS))
#error "kol_pf_attn HEAVY_FIRST: the full layers' PAIR forms over one chunk's row blocks"
#endif
#if PAIR && (!INK_PREFILL || KT != 64 || RPW != 16)
#error "kol_pf_attn PAIR: Inkling's default path (INK_PREFILL), KT 64, RPW 16"
#endif
// PAIR_K2D / PAIR_V2D (for Inkling; undefined on every other command line): the bf16 PAIR form's K and V
// operands by 2D block reads instead of one row a lane / one 64-dim row a key - K a key atom's 16 dims in one transposed
// 32-bit read (lane = key, the words of pf_flash_attn's PAIR), V two key atoms x two dim atoms in one VNNI-transform
// read. The same words reach the same DPAS in the same order: bitwise. Rows past the surface read as zeros (keys past
// depth: masked scores, P 0); on a ring the last tile's surface ends at depth's slot (a tile never wraps), so no slot
// past depth (an older key, or memory never written) reaches P V.
#ifndef PAIR_K2D
#define PAIR_K2D 0
#endif
#ifndef PAIR_V2D
#define PAIR_V2D 0
#endif
#if (PAIR_K2D || PAIR_V2D) && !(PAIR && !KV8)
#error "kol_pf_attn PAIR_K2D / PAIR_V2D: the bf16 PAIR form"
#endif
#ifndef KV8_SHARE
#define KV8_SHARE 0
#endif
#if KV8_SHARE && !(PAIR && KV8 && HPW == 3)
#error "kol_pf_attn KV8_SHARE: the KV8 PAIR form at HPW 3 (six sub-groups widen each tile once)"
#endif
// KV8_I8S (the int8 prompt pass `--prefill-backend l0-int8` on the int8 cache; undefined on every other
// command line): int8 scores, kv8.cl's KV8_I8S rule at head_dim 128. Each row's rotated q is rounded to bf16 (as the
// bf16 score's operand), then quantised per row and head over its 128 dims - s = amax / 127 (fp32), q8 = s == 0 ? 0 :
// clamp(rint(q / s), -127, 127) - in the registers of the work-group that reads it; K's int8 rows are the int8 DPAS B
// operand as read (no widening, no K tile in SLM), four 32-dim DPAS a row block and key atom into an int32 sum (exact:
// |dot| <= 128 x 127 x 127 < 2^24); s = ((float(dot) x s_q) x s_k) x SCORE_SCALE. Softmax, P and P V (V widened once
// a work-group, KV8_SHARE) unchanged.
#ifndef KV8_I8S
#define KV8_I8S 0
#endif
#if KV8_I8S && !KV8_SHARE
#error "kol_pf_attn KV8_I8S: the KV8_SHARE PAIR form"
#endif
// PV_ONE (the PAIR and QLANE forms): P as one bf16 operand (rne of P, or of P s_v on the int8 cache) instead of the
// hi + lo halves - one P V DPAS a key atom and dim atom instead of two. Not bitwise the two-half form.
#ifndef PV_ONE
#define PV_ONE 0
#endif
#if PV_ONE && !PAIR && !QLANE
#error "kol_pf_attn PV_ONE: the PAIR and QLANE forms"
#endif
// SPLIT=1: the split-K form of the full layers' PAIR form, built only as VERIFY (below).
// Grid (ceil(C / 16), KV_HEADS, (GQA / HPW) x n): work-group span i walks keys [i span, i span + span) only, the
// last span to its rows' causal end, so every span but the last holds keys below pos, which every row sees. Each
// span starts from no key (m -INF, l 0, no sink) and writes its unnormalised O, m and l to `part` [n][C][Q_HEADS]
// {m, l, O[128]} (the KV8 O still rotated); kol_pf_flash_merge folds the sink and the spans in order (kol_attn.cl's
// reduce rule), un-rotates (KV8) and gates. Not bitwise the unsplit walk: the f32 judge.
#ifndef SPLIT
#define SPLIT 0
#endif
#if OUT_F32 && (!INK_PREFILL || SPLIT)
#error "kol_pf_attn OUT_F32: Inkling's prompt forms (INK_PREFILL; not the verify forms' spans)"
#endif
#if SPLIT && (!PAIR || (SLIDING && !defined(BATCH_ROWS)) || EXP2)
#error "kol_pf_attn SPLIT: the full layers' PAIR form (a row step's: the window visits too), natural exp"
#endif
// VERIFY=1: the SPLIT form as a decode list's verify attention at depth - pos and the rows read
// from the Control block (ctrl[CTRL_POS], ctrl[CTRL_NACT], at most 16 rows: one row group), the span from pos and
// the grid's spans, so a recorded list replays at every position; the merge likewise. The rows' q, relative query,
// sinks, gate and output in kol_attn's layouts, which are the prompt pass's at C = n_active.
#ifndef VERIFY
#define VERIFY 0
#endif
#if VERIFY && (!SPLIT || !defined(CTRL_POS) || !defined(CTRL_NACT))
#error "kol_pf_attn VERIFY: the SPLIT form, with CTRL_POS and CTRL_NACT"
#endif
#if SPLIT && !VERIFY
#error "kol_pf_attn SPLIT: the VERIFY form only"
#endif
// KV_PAGED (Inkling's full visits, the bound PAIR forms; the KV page in positions, runtime::kKvPage; undefined on every
// other command line): Kc / Vc (and KV8's Ks / Vs) are the visit's whole page pool and `pages` (the last argument) the
// request's page table - key t is cache row pages[t / KV_PAGED] x KV_PAGED + t % KV_PAGED. A KT tile is KT aligned
// keys, so it never crosses a page: each tile looks its page up once and reads its rows through the unmoved bases,
// the surfaces ending at the page's last key below depth. Every tile, value and order is the contiguous build's.
// BATCH_ROWS (Inkling's row steps of several requests; undefined elsewhere): the VERIFY form over a row step's rows,
// the row table `rows` (runtime::BatchRowTable, BROW_* words) and the rings' request stride after `part`. Grid x is the
// step's runs: work-group x takes the x-th maximal run of one request (kol_attn.cl's walk) - its rows at consecutive
// positions from its first row's, its keys its request's (SLIDING: its ring at Kc / Vc + request x ring_stride; full:
// its pages from pages + kv_base / KV_PAGED) - and a work-group past the step's runs returns. The run's keys from its
// first row's window (full: 0) to its last row split into the grid's spans of whole tiles, ceil(tiles / spans) each, so
// a row's partials depend on its run alone (bitwise in any step); the partials and the merge are VERIFY's at the step's
// rows (n_active), a row at its step row. The bound, window, relative bias and masks are the prompt flash's.
#if defined(BATCH_ROWS) && (!VERIFY || !defined(BROW_WORDS) || (!SLIDING && !defined(KV_PAGED)))
#error "kol_pf_attn BATCH_ROWS: the VERIFY form, the row table's BROW_* words, the full visits paged"
#endif
// QSPLIT (the row step's forms, bf16 K2D / KV8_SHARE; undefined elsewhere): q as hi + lo, hi = rne_bf16(q), lo =
// rne_bf16(q - hi), two DPAS a dim atom (hi first) - ~16 significant bits of q against bf16's 8 (attn_verify_dpas.cl's
// QSPLIT). A row step's rows are scored this way at every depth: against the one-request decode attention's fp32 q,
// the outputs' cosine 1 - 2e-7 with one bf16 q, 1 - 2e-10 with the halves (inkling2_pool_kernels_test).
#ifndef QSPLIT
#define QSPLIT 0
#endif
#if QSPLIT && (KV8_I8S || !(PAIR_K2D || KV8_SHARE))
#error "kol_pf_attn QSPLIT: the bf16 K2D and KV8_SHARE PAIR forms"
#endif
// A row step's run is at most 8 rows (runtime::inkling2::kRows): its work-groups walk row block 0 only (RBS 1) - half
// the DPAS, q and relative bias work of the 16-row form.
#ifdef BATCH_ROWS
#define RBS 1u
#else
#define RBS 2u                /* the work-group's row blocks of 8 rows */
#endif
#ifdef BATCH_ROWS
#define ROWA(x) (m0 + (x))   /* the step's row of the run's row x */
#define PART_N n_act
#else
#define ROWA(x) (x)
#define PART_N C
#endif
#if defined(KV_PAGED) && (!PAIR || SLIDING || KV_PAGED % KT != 0 || (KV8 ? !KV8_SHARE : !(PAIR_K2D && PAIR_V2D)))
#error "kol_pf_attn KV_PAGED: the full layers' bound PAIR forms (K2D / V2D, KV8_SHARE), whole tiles a page"
#endif
#define GQA (Q_HEADS / KV_HEADS)
#if LFM3
#define Q_T ushort                     /* q's bf16 words */
#define Q_BF(x) (x)
#else
#define Q_T float                      /* q's bf16 values as fp32 */
#define Q_BF(x) rne_bf16(x)
#endif
#define SG 16
#define NDA (HD / 16)                  /* 8 dim-atoms of O (LFM2: 6) */
#define NKA (KT / 16)                  /* key atoms of S per tile */
#define SGS (HPW * RPW / 8)            /* sub-groups per work-group */
#if LFM2
#define SSCALE 0.10206207261596575f    /* 1 / sqrt(96), as fp32 */
#else
#define SSCALE 0.08838834764831845f    /* 1 / sqrt(128), as fp32 (the reference's d ** -0.5) */
#endif
#if EXP2
#define SCORE_SCALE (SSCALE * M_LOG2E_F)   /* scores in the log2 domain */
#define LOG2_DOMAIN M_LOG2E_F              /* the PAIR form's relative bias and sinks there too */
#define EXPF(x) exp2(x)
#else
#define SCORE_SCALE SSCALE
#define LOG2_DOMAIN 1.0f
#define EXPF(x) exp(x)
#endif

#include "bf16.h"
// CVT 1 (LFM3's builds): the bf16 words by the hardware fp32 -> bf16 convert (round to nearest even), one instruction
// in place of bf16.h's add-and-shift; the same word for every finite value (pf_int8.cl's I8_CVT).
#ifndef CVT
#define CVT 0
#endif
#if CVT
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)
#endif
#if KV8
#if SPLIT
#define KV8_N HD
#endif
#include "kv8_scheme.h"
#define KV_T char
// int8 -> bf16 bits, exact (|q| <= 127).
inline uint i8_bf16(char c) { return as_uint((float)c) >> 16; }
#else
#define KV_T ushort
#endif
// One score as the walk uses it: the default path scales the fp32 dot; the eager one rounds the dot (the
// bf16 matmul's output) and the scaled score (the bf16 multiply).
inline float score_of(float dot) {
  return dot * SCORE_SCALE;
}
// The online softmax's reference point: m itself, or 0 while a row has seen no key (m = -INF).
inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }

#if PAIR
// PAIR=1 (at head_dim 128; bf16 or KV8): pf_flash_attn.cl's PAIR form - two
// sub-groups share 16 query rows of one head, so every K / V operand (and KV8's widening of it) feeds two row blocks'
// DPAS instead of one. Who computes what changes; no value, operand or order does (bitwise the 8-row form below):
//   S     sub-group k scores key atoms 2k, 2k + 1 for both row blocks: the same DPAS chain over the dims (KV8: then the
//         key's scale), the relative bias from the same table columns and fma chain, the same mask; the row maxima
//         meet in SLM, mnew = fmax(m, fmax(max of atoms 0-1, max of atoms 2-3)) - a max of the same set.
//   l     psum keeps its order ((p0 + p1) + p2) + p3: sub-group 0 publishes p0 + p1, sub-group 1 adds p2, p3, reduces
//         and owns l (from the sink's 1); it hands l over once, after the walk.
//   P V   both publish their atoms' P halves (KV8: P times the key's V scale first) in SLM; sub-group k owns dim atoms
//         4k .. 4k + 3 of O for both row blocks over all four key atoms in order (hi then lo).
//   KV8   the un-rotation's last dim-atom stage pairs atom dd with dd + 4: the halves meet in SLM, sub-group 0 keeps
//         a + c, sub-group 1 a - c.
// Row block 0 may walk one tile more than in the 8-row form (and row block 1, SLIDING, one before its window), wholly
// masked for it: m starts at the sink, so corr is 1 and P 0, and its numbers stay the same. A work-group is HPW pairs
// (q heads of one kv head) on the same 16 rows, so the barriers are uniform. Grid (ceil(C / 16), KV_HEADS, GQA / HPW).
__attribute__((reqd_work_group_size(SG * 2 * HPW, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void kol_pf_flash_attn(__global const float* restrict Q, __global const KV_T* restrict Kc,
                                __global const KV_T* restrict Vc,
#if KV8
                                __global const ushort* restrict Ks, __global const ushort* restrict Vs,
#endif
                                __global OUT_T* restrict out,
#if VERIFY
                                __global const uint* restrict ctrl,
#else
                                uint pos, uint C,
#endif
                                __global const float* restrict relative, __global const float* restrict table,
                                __global const float* restrict sinks, __global const float* restrict gate
#if VERIFY
                                , __global float* restrict part
#ifdef BATCH_ROWS
                                , __global const uint* restrict rows, uint ring_stride
#endif
#endif
#ifdef KV_PAGED
                                , __global const uint* restrict pages
#endif
                                ) {
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint k = s & 1u, hp = s >> 1;                                   // key half / dim half; the pair
  const uint j = get_group_id(1);                                       // kv head
#if SPLIT
  const uint span_i = get_group_id(2) / (GQA / HPW), spans = get_num_groups(2) / (GQA / HPW);
  const uint h = j * GQA + get_group_id(2) % (GQA / HPW) * HPW + hp;   // q head
#ifdef BATCH_ROWS
  const uint n_act = min(ctrl[CTRL_NACT], 16u);
  uint m0 = 0;
  for (uint z = get_group_id(0); z > 0 && m0 < n_act; --z) {
    const uint rq = rows[m0 * BROW_WORDS + BROW_SLOT];
    do ++m0; while (m0 < n_act && rows[m0 * BROW_WORDS + BROW_SLOT] == rq);
  }
  if (m0 >= n_act) return;                                              // uniform over the work-group
  const uint req = rows[m0 * BROW_WORDS + BROW_SLOT];
  uint C = 1;                                                           // the run's rows
  while (C < 8u * RBS && m0 + C < n_act && rows[(m0 + C) * BROW_WORDS + BROW_SLOT] == req) ++C;
  const uint pos = rows[m0 * BROW_WORDS + BROW_POS];
#if SLIDING
  Kc += (size_t)req * ring_stride;
  Vc += (size_t)req * ring_stride;
#else
  pages += rows[m0 * BROW_WORDS + BROW_KVB] / KV_PAGED;
#endif
#elif VERIFY
  const uint pos = ctrl[CTRL_POS], C = min(ctrl[CTRL_NACT], 16u), span = pos / spans / 64u * 64u;
#endif
#else
  const uint h = j * GQA + get_group_id(2) * HPW + hp;                  // q head
#endif
#ifdef BATCH_ROWS
  const uint r0 = 0u;
#elif HEAVY_FIRST
  const uint r0 = (get_num_groups(0) - 1u - get_group_id(0)) * 16u;     // the last row block (longest walk) first
  if (r0 >= C) return;                                                  // uniform over the work-group
#else
  const uint r0 = get_group_id(0) * 16u;                                // first of 16 rows
  if (r0 >= C) return;                                                  // uniform over the work-group
#endif
  const uint depth = pos + C;
  const uint p0 = pos + r0;                                             // row block rb starts at p0 + 8 rb
#if SLIDING
  const uint tstart = p0 > (uint)(WINDOW - 1) ? (p0 - (uint)(WINDOW - 1)) / KT * KT : 0u;
#define KROW(t) ((t) & (uint)(RING - 1))
#else
  const uint tstart = 0u;
#ifdef KV_PAGED
#define KROW(t) ((t) + kdelta)
#else
#define KROW(t) (t)
#endif
#endif
// A full layer's K / V surface height (its rows past depth read as zeros) and a key's scale row.
#ifdef KV_PAGED
#define KDEPTH kv_h
#define KSROW(x) ((x) + kdelta)
#else
#define KDEPTH (int)depth
#define KSROW(x) x
#endif
  __local float smax[HPW * 32];      // [pair][k][16 rows]: the tile's row maxima of key half k
  __local float sbuf[HPW * 1280];    // [pair]: sa, then sp
  __local float* const sa = sbuf + hp * 1280u;   // [rb][r * 16 + lane]: sub-group 0's p0 + p1
  __local ushort* const sp = (__local ushort*)(sa + 256);   // [half][rb * 4 + b][r * 16 + lane]: P's hi / lo, bf16
  __local float sl[HPW * 16];        // [pair][16 rows]: l after the walk
#if KV8_SHARE
  // KV8_SHARE=1: the work-group's six sub-groups widen each K / V tile ONCE into SLM for the
  // three heads (bitwise: the same bf16 words, the same DPAS order). A widened unit is 16 words a lane, [z][lane]:
  // K unit 4 p + a = key atom a x dims 32 p .. 32 p + 31 (units 0-7 in kvw, 8-15 in sbuf, free until the softmax);
  // V unit 8 hv + da = dim atom da x keys 32 hv .. 32 hv + 31, all in kvw (sbuf holds P then). 16 KB more SLM: 32 KB a
  // work-group, four resident an Xe-core (128 KB) instead of five.
  __local uint kvw[4096];
#define KV8_UNIT(u) (((u) < 8u ? kvw : (__local uint*)sbuf) + ((u) & 7u) * 256u)
#endif

#if KV8_I8S
  // Q, 16 rows x 128 dims as int8: qi[rb][c].s_r = q8 of dims 32 c + 2 lane, + 1 (the int8 DPAS A operand), qsr[rb].s_r
  // its row's scale.
  short8 qi[2][NDA / 2];
  float8 qsr[2];
#else
  // Q, 16 rows x 128 dims: qa[rb][kk].s_r = q[r0 + 8 rb + r][h][16 kk + lane].
  short8 qa[2][NDA];
#if QSPLIT
  short8 ql[2][NDA];   // q's lo halves, as qa
#endif
#endif
  float8 m[2], lsum[2] = {(float8)(1.0f), (float8)(1.0f)};
  float rqv[2][8];   // row 8 rb + r's relative query, lane d holding component d
#pragma unroll
  for (uint rb = 0; rb < RBS; ++rb) {
#if KV8_I8S
    ushort qw[NDA / 2][8];
    float qsv[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const uint row = min(r0 + 8u * rb + r, C - 1u);
      const __global float* qr = Q + ((size_t)ROWA(row) * Q_HEADS + h) * HD + 2u * l;
      float qv[NDA];
      float amax = 0.0f;
#pragma unroll
      for (uint c = 0; c < NDA / 2; ++c) {
        const float2 v = vload2(0, qr + 32u * c);
        qv[2 * c] = bf16f(rne_bf16(v.s0));
        qv[2 * c + 1] = bf16f(rne_bf16(v.s1));
        amax = fmax(amax, fmax(fabs(qv[2 * c]), fabs(qv[2 * c + 1])));
      }
      const float sq = sub_group_reduce_max(amax) / 127.0f;
      qsv[r] = sq;
#pragma unroll
      for (uint c = 0; c < NDA / 2; ++c) {
        const float lo = sq == 0.0f ? 0.0f : fmin(fmax(rint(qv[2 * c] / sq), -127.0f), 127.0f);
        const float hi = sq == 0.0f ? 0.0f : fmin(fmax(rint(qv[2 * c + 1] / sq), -127.0f), 127.0f);
        qw[c][r] = (ushort)((uint)(uchar)(char)(int)lo | ((uint)(uchar)(char)(int)hi << 8));
      }
    }
#pragma unroll
    for (uint c = 0; c < NDA / 2; ++c) qi[rb][c] = as_short8(vload8(0, qw[c]));
    qsr[rb] = vload8(0, qsv);
#else
#pragma unroll
    for (uint kk = 0; kk < NDA; ++kk) {
      ushort t[8];
#if QSPLIT
      ushort tl[8];
#endif
#pragma unroll
      for (uint r = 0; r < 8; ++r) {
        const uint row = min(r0 + 8u * rb + r, C - 1u);
        const float qv = Q[((size_t)ROWA(row) * Q_HEADS + h) * HD + 16u * kk + l];
        t[r] = rne_bf16(qv);
#if QSPLIT
        tl[r] = rne_bf16(qv - bf16f(t[r]));
#endif
      }
      qa[rb][kk] = as_short8(vload8(0, t));
#if QSPLIT
      ql[rb][kk] = as_short8(vload8(0, tl));
#endif
    }
#endif
    float sink[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const uint row = min(r0 + 8u * rb + r, C - 1u);
      sink[r] = sinks[(size_t)ROWA(row) * 64 + h];
      rqv[rb][r] = relative[((size_t)ROWA(row) * Q_HEADS + h) * 16 + l];
    }
#if SPLIT
    m[rb] = (float8)(-INFINITY);
    lsum[rb] = (float8)(0.0f);
#else
    m[rb] = vload8(0, sink) * LOG2_DOMAIN;
#endif
  }
  float8 o[2][NDA / 2];
#pragma unroll
  for (uint rb = 0; rb < RBS; ++rb)
#pragma unroll
    for (uint dd = 0; dd < NDA / 2; ++dd) o[rb][dd] = (float8)(0.0f);
  const uint last = min(depth, p0 + 16u);
#if SPLIT
#ifdef BATCH_ROWS
  const uint span = ((last - tstart + KT - 1u) / KT + spans - 1u) / spans * KT;
#endif
  const uint t_first = tstart + span_i * span, t_end = span_i + 1u == spans ? last : min(last, t_first + span);
#else
  const uint t_first = tstart, t_end = last;
#endif

  uint t0 = t_first;
#if !SLIDING
#define PAIR_TILE_BIAS 0
  for (; t0 < t_end && (int)p0 - (int)(t0 + KT - 1u) >= 1024; t0 += KT) {   // every row 1024+ keys past the tile
#include "kolibri/kol_pf_pair_tile.h"
  }
#undef PAIR_TILE_BIAS
#endif
#define PAIR_TILE_BIAS 1
  for (; t0 < t_end; t0 += KT) {
#include "kolibri/kol_pf_pair_tile.h"
  }
#undef PAIR_TILE_BIAS
#undef KROW
#undef KDEPTH
#undef KSROW
#if KV8_SHARE
#undef KV8_UNIT
#endif
  if (k == 1 && l == 0) {
    vstore8(lsum[0], 0, sl + hp * 16u);
    vstore8(lsum[1], 0, sl + hp * 16u + 8u);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if SPLIT
  // This span's partials, rows below C: O by its dim atoms, m and l by sub-group 0's lane 0.
#pragma unroll
  for (uint rb = 0; rb < RBS; ++rb) {
    const uint rr = r0 + 8u * rb;
    if (rr >= C) break;
    float mv[8], lv[8];
    vstore8(m[rb], 0, mv);
    vstore8(vload8(0, sl + hp * 16u + 8u * rb), 0, lv);
#pragma unroll
    for (uint dd = 0; dd < NDA / 2; ++dd) {
      float wv[8];
      vstore8(o[rb][dd], 0, wv);
      for (uint r = 0; r < 8; ++r) {
        const uint row = rr + r;
        if (row >= C) break;
        part[(((size_t)span_i * PART_N + ROWA(row)) * Q_HEADS + h) * (HD + 2) + 2u + 16u * (4u * k + dd) + l] = wv[r];
      }
    }
    if (k == 0 && l == 0)
      for (uint r = 0; r < 8; ++r) {
        const uint row = rr + r;
        if (row >= C) break;
        __global float* p = part + (((size_t)span_i * PART_N + ROWA(row)) * Q_HEADS + h) * (HD + 2);
        p[0] = mv[r];
        p[1] = lv[r];
      }
  }
#elif KV8
  // The 8-row form's KV8 epilogue on this sub-group's dim atoms: O / l, the signs, the FWHT across the lanes, the
  // dim-atom stages 16 and 32 here, 64 with the other half through SLM, x 1/8, the gate.
  float8 u[2][NDA / 2];
#pragma unroll
  for (uint rb = 0; rb < RBS; ++rb) {
    const float8 ls = vload8(0, sl + hp * 16u + 8u * rb);
#pragma unroll
    for (uint dd = 0; dd < NDA / 2; ++dd) {
      const uint di = 16u * (4u * k + dd) + l;
      float8 w = o[rb][dd] / ls;
      w.s0 = kv8_flip(w.s0, di); w.s1 = kv8_flip(w.s1, di); w.s2 = kv8_flip(w.s2, di); w.s3 = kv8_flip(w.s3, di);
      w.s4 = kv8_flip(w.s4, di); w.s5 = kv8_flip(w.s5, di); w.s6 = kv8_flip(w.s6, di); w.s7 = kv8_flip(w.s7, di);
      u[rb][dd] = w;
    }
#pragma unroll
    for (uint hs = 1u; hs < 16u; hs <<= 1)
#pragma unroll
      for (uint dd = 0; dd < NDA / 2; ++dd) {
        const float8 v = u[rb][dd];
        float8 w;
        w.s0 = intel_sub_group_shuffle_xor(v.s0, hs); w.s1 = intel_sub_group_shuffle_xor(v.s1, hs);
        w.s2 = intel_sub_group_shuffle_xor(v.s2, hs); w.s3 = intel_sub_group_shuffle_xor(v.s3, hs);
        w.s4 = intel_sub_group_shuffle_xor(v.s4, hs); w.s5 = intel_sub_group_shuffle_xor(v.s5, hs);
        w.s6 = intel_sub_group_shuffle_xor(v.s6, hs); w.s7 = intel_sub_group_shuffle_xor(v.s7, hs);
        u[rb][dd] = (l & hs) ? w - v : v + w;
      }
#pragma unroll
    for (uint ka = 1u; ka < NDA / 2; ka <<= 1)
#pragma unroll
      for (uint dd = 0; dd < NDA / 2; ++dd)
        if (!(dd & ka)) {
          const float8 a = u[rb][dd], c = u[rb][dd + ka];
          u[rb][dd] = a + c;
          u[rb][dd + ka] = a - c;
        }
  }
  // The halves meet one row block at a time in the walk's SLM (sa / sp, free now): [k][dd][r * 16 + lane].
#pragma unroll
  for (uint rb = 0; rb < RBS; ++rb) {
    const uint rr = r0 + 8u * rb;
    if (rb) barrier(CLK_LOCAL_MEM_FENCE);                               // row block 0's reads are done
#pragma unroll
    for (uint dd = 0; dd < NDA / 2; ++dd)
      intel_sub_group_block_write8((__local uint*)(sa + (k * 4u + dd) * 128u), as_uint8(u[rb][dd]));
    barrier(CLK_LOCAL_MEM_FENCE);
    if (rr >= C) continue;                                              // a block wholly past C is not written
#pragma unroll
    for (uint dd = 0; dd < NDA / 2; ++dd) {
      const float8 x = as_float8(intel_sub_group_block_read8((__local const uint*)(sa + ((1u - k) * 4u + dd) * 128u)));
      const float8 w = k == 0 ? u[rb][dd] + x : x - u[rb][dd];
      float wv[8];
      vstore8(w * 0.125f, 0, wv);
      for (uint r = 0; r < 8; ++r) {
        const uint row = rr + r;
        if (row >= C) break;
        const size_t i = ((size_t)row * Q_HEADS + h) * HD + 16u * (4u * k + dd) + l;
        out[i] = OUT_GATED(wv[r] / (1.f + exp(-gate[i])));
      }
    }
  }
#else
#pragma unroll
  for (uint rb = 0; rb < RBS; ++rb) {
    const uint rr = r0 + 8u * rb;
    if (rr >= C) break;                                                 // a block wholly past C is not written
    const float8 ls = vload8(0, sl + hp * 16u + 8u * rb);
#pragma unroll
    for (uint dd = 0; dd < NDA / 2; ++dd) {
      const float8 w = o[rb][dd] / ls;
      float wv[8];
      vstore8(w, 0, wv);
      for (uint r = 0; r < 8; ++r) {
        const uint row = rr + r;
        if (row >= C) break;
        const size_t i = ((size_t)row * Q_HEADS + h) * HD + 16u * (4u * k + dd) + l;
        out[i] = OUT_GATED(wv[r] / (1.f + exp(-gate[i])));
      }
    }
  }
#endif
}
#elif QLANE
// QLANE=1 (LFM3's layers: d1's `set` mask, or the sliding window, over the pass's own rows, pos 0): the transposed
// walk. A sub-group owns RPW = 16 query rows of one head with the QUERY IN THE LANE:
//   S^T    = K Q^T a key tile (KT keys): A = 8 keys x 16 dims of K as its rows lie (one 2D read, 32 keys x 32 dims);
//            B = Q^T, the lane's row's 16 dims as VNNI pairs, staged once in local memory (bf16, 4 KB a sub-group; a
//            lane reads back only the words it wrote, so no barrier). Component r of sc[b] = key t0 + 8 b + r.
//   softmax  a row's max and sum are its lane's own, over the components: no sub-group reductions. fp32, natural
//            exp, the reference point 0 until the lane's first key (as the 8-row form); O^T is rescaled only when
//            some lane's max moved (corr < 1; x 1 is exact on the others).
//   O^T   += V^T P^T: A = V^T, 8 dims x 16 keys, from the transposed 32-bit read (lane = key, word z = dims 2 z,
//            2 z + 1); B = P^T as the softmax leaves it (the lane's 16 keys paired in place: words 0-3 from sc[2 c],
//            4-7 from sc[2 c + 1]); P as hi + lo bf16 halves, each V operand used by both (PV_ONE: P as one bf16).
//            Component r of o[d] = dim 8 d + r.
// The 8-row form's roundings (q, K, V bf16, fp32 scores and softmax, P hi + lo, rne(rne(O / l) x g)), the dot and
// P V summed in another order: not bitwise it. A key a row does not see scores -INF and adds exact zeros (corr 1,
// P 0), so a row's output depends on its visible keys alone, whatever tiles its block walks: a question's rows are
// bitwise whatever another question's keys are. A block walks the state's tiles, then the tiles from its first row's
// question start to its last row's question end (every tile when it holds a state row); SLIDING (keys (row - WINDOW,
// row]) the tiles from its first row's first key to its last row. HPW heads a work-group (one kv head's: its K / V
// tiles read by all), grid (ceil(C / 16), KV_HEADS, GQA / HPW).
__attribute__((reqd_work_group_size(SG * HPW, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void kol_pf_flash_attn(__global const Q_T* restrict Q, __global const ushort* restrict Kc,
                                __global const ushort* restrict Vc, __global ushort* restrict out, uint pos, uint C
#if !LFM2
                                , uint S, __global const uint* restrict qspan, __global const float* restrict gate
#endif
#if SEGS
                                , __global const uint* restrict seg
#endif
                                ) {
  // sub-group s's Q^T from s NDA 128 words: dim atom kk's word i of lane l at kk 128 + 16 i + l
  __local uint qt[HPW * NDA * 8 * SG];
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint j = get_group_id(1);                                       // kv head
  const uint h = j * GQA + get_group_id(2) * HPW + s;                   // q head
  const uint row = get_group_id(0) * RPW + l;                           // the lane's row
  const uint rq = min(row, C - 1u);                                     // a row past C reads row C - 1's
  __local uint* qs = qt + s * NDA * 8u * SG;
#pragma unroll
  for (uint kk = 0; kk < NDA; ++kk)   // dims 16 kk .. + 15 of the lane's row as 8 VNNI words
    intel_sub_group_block_write8(qs + kk * 8u * SG,
                                 vload8(0, (const __global uint*)(Q + ((size_t)rq * Q_HEADS + h) * HD + 16u * kk)));
#if SEGS
  // the block's rows a sequence at a time: [g0, g1) is row sr's, `act` the lanes whose row it holds
  const uint r0 = get_group_id(0) * RPW;
  const uint r_end = min(C, r0 + RPW);
  for (uint sr = r0, g1; sr < r_end; sr = g1) {
  const uint g0 = seg[4u * sr];
  g1 = seg[4u * sr + 1u];
  const bool act = row >= g0 && row < g1;
#if SLIDING
  const uint t_end = min(g1, r0 + RPW);
#else
  // the lane's keys past its sequence's state [g0, st): its question's [lo, hi); a state row's every key of [g0, g1)
  const uint st = seg[4u * sr + 2u];
  const uint lo = !act ? g1 : (row < st ? g0 : qspan[2 * rq]), hi = !act ? g0 : (row < st ? g1 : qspan[2 * rq + 1]);
  const uint s_end = g0 + (st - g0 + KT - 1u) / KT * KT;
  const uint t_skip = max(s_end, g0 + (sub_group_reduce_min(lo) - g0) / KT * KT);
  const uint t_end = sub_group_reduce_max(hi);
#endif
#elif SLIDING
  const uint r0 = get_group_id(0) * RPW;
  const uint t_end = min(C, r0 + RPW);
#else
  // the lane's keys past the state: its question's [lo, hi); a state row's every key
  const uint lo = rq < S ? 0u : qspan[2 * rq], hi = rq < S ? C : qspan[2 * rq + 1];
  const uint s_end = (S + KT - 1u) / KT * KT;
  const uint t_skip = max(s_end, sub_group_reduce_min(lo) / KT * KT);
  const uint t_end = sub_group_reduce_max(hi);
#endif
  const int kv_w = KV_HEADS * HD * 2;                                   // the K / V surfaces: bytes a row, C rows

  float8 o[2 * NDA];
#pragma unroll
  for (uint d = 0; d < 2 * NDA; ++d) o[d] = (float8)(0.0f);
  float m = -INFINITY, lsum = 0.0f;
#if SEGS && SLIDING
  for (uint t0 = g0 + (sr - g0 > (uint)(WINDOW - 1) ? (sr - g0 - (uint)(WINDOW - 1)) / KT * KT : 0u); t0 < t_end;
       t0 += KT) {
#elif SEGS
  for (uint t0 = g0; t0 < t_end; t0 = (t0 + KT >= s_end && t0 + KT < t_skip) ? t_skip : t0 + KT) {
#elif SLIDING
  for (uint t0 = r0 > (uint)(WINDOW - 1) ? (r0 - (uint)(WINDOW - 1)) / KT * KT : 0u; t0 < t_end; t0 += KT) {
#else
  for (uint t0 = 0; t0 < t_end; t0 = (t0 + KT >= s_end && t0 + KT < t_skip) ? t_skip : t0 + KT) {
#endif
    float8 sc[KT / 8];
#pragma unroll
    for (uint b = 0; b < KT / 8; ++b) sc[b] = (float8)(0.0f);
#pragma unroll
    for (uint kp = 0; kp < NDA; kp += 2)
#pragma unroll
      for (uint kb = 0; kb < KT / 32; ++kb) {
        ushort kf[64];   // keys t0 + 32 kb .. + 31 x dims 16 kp .. + 31: dim atom kp + c's key block a at 32 c + 8 a
        intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)Kc, kv_w, (int)C, kv_w,
                                                   (int2)((int)(j * HD + 16u * kp), (int)(t0 + 32u * kb)), kf);
#pragma unroll
        for (uint c = 0; c < 2u; ++c) {
          const int8 qb = as_int8(intel_sub_group_block_read8(qs + (kp + c) * 8u * SG));
#pragma unroll
          for (uint a = 0; a < 4u; ++a)
            sc[4u * kb + a] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(vload8(0, kf + 32u * c + 8u * a)),
                                                                        qb, sc[4u * kb + a]);
        }
      }
    float8 t8 = (float8)(-INFINITY);
#pragma unroll
    for (uint b = 0; b < KT / 8; ++b) {
      const uint8 key = (uint8)(t0 + 8u * b) + (uint8)(0u, 1u, 2u, 3u, 4u, 5u, 6u, 7u);
#if SEGS && SLIDING
      const int8 vis = (key >= (uint8)g0) & (key <= (uint8)row) & ((uint8)row < (uint8)g1) &
                       (key + (uint8)WINDOW > (uint8)row);
#elif SEGS
      const int8 vis = (key >= (uint8)g0) & ((key < (uint8)(act ? st : g0)) | ((key >= (uint8)lo) & (key < (uint8)hi)));
#elif SLIDING
      const int8 vis = (key < (uint8)C) & (key <= (uint8)row) & (key + (uint8)WINDOW > (uint8)row);
#else
      const int8 vis = (key < (uint8)C) & ((key < (uint8)S) | ((key >= (uint8)lo) & (key < (uint8)hi)));
#endif
      sc[b] = select((float8)(-INFINITY), sc[b] * SCORE_SCALE, vis);
      t8 = fmax(t8, sc[b]);
    }
    const float4 t4 = fmax(t8.lo, t8.hi);
    const float2 t2 = fmax(t4.lo, t4.hi);
    const float mnew = fmax(m, fmax(t2.lo, t2.hi));
    const float msafe = mnew == -INFINITY ? 0.0f : mnew;
    const float corr = EXPF(m - msafe);          // m = -INF before the lane's first key: EXPF(-INF) = 0
    float8 psum = (float8)(0.0f);
    int8 ph[KT / 16];
#if !PV_ONE
    int8 pl[KT / 16];
#endif
#pragma unroll
    for (uint c = 0; c < KT / 16; ++c) {
      uint wh[8];
#if !PV_ONE
      uint wl[8];
#endif
#pragma unroll
      for (uint hb = 0; hb < 2u; ++hb) {
        const float8 p = EXPF(sc[2u * c + hb] - msafe);   // masked: EXPF(-INF) = 0 (hi and lo both 0)
        psum += p;
        float pv[8];
        vstore8(p, 0, pv);
#pragma unroll
        for (uint i = 0; i < 4u; ++i) {
          const ushort a0 = rne_bf16(pv[2u * i]), a1 = rne_bf16(pv[2u * i + 1u]);
          wh[4u * hb + i] = (uint)a0 | (uint)a1 << 16;
#if !PV_ONE
          wl[4u * hb + i] =
              (uint)rne_bf16(pv[2u * i] - bf16f(a0)) | (uint)rne_bf16(pv[2u * i + 1u] - bf16f(a1)) << 16;
#endif
        }
      }
      ph[c] = as_int8(vload8(0, wh));
#if !PV_ONE
      pl[c] = as_int8(vload8(0, wl));
#endif
    }
    const float4 s4 = psum.lo + psum.hi;
    const float2 s2 = s4.lo + s4.hi;
    lsum = lsum * corr + (s2.lo + s2.hi);
    m = mnew;
    if (sub_group_reduce_min(corr) < 1.0f) {
#pragma unroll
      for (uint d = 0; d < 2 * NDA; ++d) o[d] *= corr;
    }
#pragma unroll
    for (uint c = 0; c < KT / 16; ++c)
#pragma unroll
      for (uint dp = 0; dp < NDA; ++dp) {
        uint vt[8];   // lane = key t0 + 16 c + lane, word z = dims 16 dp + 2 z, + 1
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c(
            (__global void*)Vc, kv_w, (int)C, kv_w, (int2)((int)((j * HD + 16u * dp) / 2u), (int)(t0 + 16u * c)), vt);
#pragma unroll
        for (uint e = 0; e < 2u; ++e) {
          const short8 va = as_short8(vload4(e, vt));   // dims 16 dp + 8 e .. + 7
          o[2u * dp + e] = intel_sub_group_bf16_bf16_matrix_mad_k16(va, ph[c], o[2u * dp + e]);
#if !PV_ONE
          o[2u * dp + e] = intel_sub_group_bf16_bf16_matrix_mad_k16(va, pl[c], o[2u * dp + e]);
#endif
        }
      }
  }
#if SEGS
  if (act) {
#else
  if (row < C) {
#endif
#if !LFM2
    const float g = gate[(size_t)row * Q_HEADS + h];
#endif
    __global ushort* op = out + ((size_t)row * Q_HEADS + h) * HD;
#pragma unroll
    for (uint d = 0; d < 2 * NDA; ++d) {
      float wv[8];
      vstore8(o[d] / lsum, 0, wv);
      ushort u[8];
#pragma unroll
#if LFM2
      for (uint r = 0; r < 8u; ++r) u[r] = rne_bf16(wv[r]);
#else
      for (uint r = 0; r < 8u; ++r) u[r] = rne_bf16(bf16f(rne_bf16(wv[r])) * g);
#endif
      vstore8(vload8(0, u), 0, op + 8u * d);
    }
  }
#if SEGS
  }   // the block's next sequence
#endif
}
#else
__attribute__((reqd_work_group_size(SG * SGS, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void kol_pf_flash_attn(__global const Q_T* restrict Q, __global const KV_T* restrict Kc,
                                __global const KV_T* restrict Vc,
#if KV8
                                __global const ushort* restrict Ks, __global const ushort* restrict Vs,
#endif
                                __global OUT_T* restrict out, uint pos,
#if INK_PREFILL
                                uint C, __global const float* restrict relative,
                                __global const float* restrict table, __global const float* restrict sinks,
                                __global const float* restrict gate) {
#elif LFM3 && SEGS
                                uint C, uint S, __global const uint* restrict qspan,
                                __global const float* restrict gate, __global const uint* restrict seg) {
#elif LFM3
                                uint C, uint S, __global const uint* restrict qspan,
                                __global const float* restrict gate) {
#else
                                uint C) {
#endif
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint j = get_group_id(1);                                       // kv head
  const uint h = j * GQA + get_group_id(2) * HPW + s / (RPW / 8u);      // q head
  const uint r0 = get_group_id(0) * RPW + 8u * (s % (RPW / 8u));        // first of 8 rows
  if (r0 >= C) return;                                                  // no barriers below
  const uint depth = pos + C;
  const uint p0 = pos + r0;                                             // the group's first position
#if SEGS
  const int rows_h = (int)depth;                                        // the pass's own rows, no ring
#define KROW(t) (t)
#elif SLIDING && LFM3
  const int rows_h = (int)depth;                                        // the pass's own rows, no ring
  const uint tstart = p0 > (uint)(WINDOW - 1) ? (p0 - (uint)(WINDOW - 1)) / KT * KT : 0u;
#define KROW(t) (t)
#elif SLIDING
  const int rows_h = RING;                                              // the ring's rows
  const uint tstart = p0 > (uint)(WINDOW - 1) ? (p0 - (uint)(WINDOW - 1)) / KT * KT : 0u;
#define KROW(t) ((t) & (uint)(RING - 1))
#else
  const int rows_h = (int)depth;                                        // rows past depth read as zero
  const uint tstart = 0u;
#define KROW(t) (t)
#endif
  const int kt_w = KV_HEADS * HD * 2, kt_p = KV_HEADS * HD * 2;
  const int v_w = KV_HEADS * HD * 2, v_p = KV_HEADS * HD * 2;

  // Q, 8 rows x 128 dims as NDA A operands: qa[kk].s_r = q[r0 + r][h][16 kk + lane].
  short8 qa[NDA];
#pragma unroll
  for (uint kk = 0; kk < NDA; ++kk) {
    ushort t[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const uint row = min(r0 + r, C - 1u);
      t[r] = Q_BF(Q[((size_t)row * Q_HEADS + h) * HD + 16u * kk + l]);
    }
    qa[kk] = as_short8(vload8(0, t));
  }

#if SEGS
  // the 8 rows a sequence at a time: [g0, g1) is row sr's, its tiles counted from g0
  const uint r_end = min(C, r0 + 8u);
  for (uint sr = r0, g1; sr < r_end; sr = g1) {
  const uint g0 = seg[4u * sr];
  g1 = seg[4u * sr + 1u];
  const uint tstart = g0 + (sr - g0 > (uint)(WINDOW - 1) ? (sr - g0 - (uint)(WINDOW - 1)) / KT * KT : 0u);
#endif
  float8 o[NDA];
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) o[dd] = (float8)(0.0f);
#if INK_PREFILL
  float8 m, lsum = (float8)(1.0f);
  float sink[8];
#pragma unroll
  for (uint r = 0; r < 8; ++r)
    sink[r] = sinks[(size_t)min(r0 + r, C - 1u) * 64 + h];
  m = vload8(0, sink);
  float rqv[8];   // row r's relative query, lane d holding component d (KOL_BIAS broadcasts it)
#pragma unroll
  for (uint r = 0; r < 8; ++r) rqv[r] = relative[((size_t)min(r0 + r, C - 1u) * Q_HEADS + h) * 16 + l];
#else
  float8 m = (float8)(-INFINITY), lsum = (float8)(0.0f);
#endif
#if LFM3 && !SLIDING
  // the set mask's walk: [0, s_end) then [t_skip, t_end); a state row block walks every tile
  uint qs[8], qe[8];
#pragma unroll
  for (uint r = 0; r < 8; ++r) {
    const uint row = min(r0 + r, C - 1u);
    qs[r] = qspan[2 * row];
    qe[r] = qspan[2 * row + 1];
  }
  const bool state_block = r0 < S;
  const uint s_end = state_block ? depth : (S + KT - 1u) / KT * KT;
  const uint t_skip = state_block ? s_end : max(s_end, qs[0] / KT * KT);
  const uint t_end = state_block ? depth : qe[7];
#elif SEGS
  const uint last = min(g1, p0 + 8u);                   // keys this SG's rows of the sequence can see
#else
  const uint last = min(depth, p0 + 8u);                // keys this SG's rows can see
#endif

  // The score tile at absolute key t0: S = Q K^T over KT keys, scored (score_of) and masked. Component
  // r = row r0 + r; lane = key t0 + 16 b + lane; the 2D read at ring row KROW(t0) + 16 b.
#if INK_PREFILL
#define KOL_SCORES(t0)                                                                                      \
  float8 sacc[NKA];                                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);                                \
  _Pragma("unroll") for (uint kk = 0; kk < NDA; ++kk)                                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                        \
    const uint row = KROW(min((t0) + 16u * b + l, depth - 1));                                              \
    const __global uint* words = (const __global uint*)                                                     \
        (Kc + (size_t)row * KV_HEADS * HD + j * HD + 16u * kk);                                             \
    sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, words)), sacc[b]);         \
  }                                                                                                         \
  KOL_BIAS(t0)                                                                                              \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                        \
    const uint key = (t0) + 16u * b + l;                                                                    \
    KOL_MASK(0) KOL_MASK(1) KOL_MASK(2) KOL_MASK(3) KOL_MASK(4) KOL_MASK(5) KOL_MASK(6) KOL_MASK(7)         \
  }
// The relative bias of a tile: row r's distance to key t0 + 16 b + l is row 0's to lane l - r, so each table
// column is read once a tile (NKA + 1 lane segments, one a key atom and one before) and shifted to the rows by a
// shuffle. The same fma chain a score (d ascending from 0); out-of-range distances read a clamped column and are
// dropped by KOL_MASK. A tile with no key within 1,024 of its rows (a full layer's early keys) skips it.
#define KOL_BIAS(t0)                                                                                        \
  float8 bias[NKA];                                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) bias[b] = (float8)(0.0f);                                \
  if ((int)p0 - (int)((t0) + KT - 1u) < 1024) {                                                             \
    const int dbase = (int)p0 - (int)(t0) - (int)l;                                                          \
    _Pragma("unroll") for (uint d = 0; d < 16; ++d) {                                                       \
      float prev = table[d * 1024 + clamp(dbase + 16, 0, 1023)];                                            \
      _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                    \
        const float cur = table[d * 1024 + clamp(dbase - 16 * (int)b, 0, 1023)];                            \
        KOL_BIAS_ROW(0) KOL_BIAS_ROW(1) KOL_BIAS_ROW(2) KOL_BIAS_ROW(3)                                     \
        KOL_BIAS_ROW(4) KOL_BIAS_ROW(5) KOL_BIAS_ROW(6) KOL_BIAS_ROW(7)                                     \
        prev = cur;                                                                                         \
      }                                                                                                     \
    }                                                                                                       \
  }
#define KOL_BIAS_ROW(r)                                                                                     \
  bias[b].s##r = fma(sub_group_broadcast(rqv[r], d), intel_sub_group_shuffle_up(prev, cur, (uint)(r)), bias[b].s##r);
#else
#define KOL_SCORES(t0)                                                                      \
  float8 sacc[NKA];                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);                \
  _Pragma("unroll") for (uint kk = 0; kk < NDA; ++kk)                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                        \
    uint kb[8];                                                                             \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c(                                    \
        (__global void*)Kc, kt_w, rows_h, kt_p,                                             \
        (int2)((int)((j * HD + 16u * kk) / 2u), (int)(KROW(t0) + 16u * b)), kb);            \
    sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, kb)), sacc[b]); \
  }                                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                        \
    const uint key = (t0) + 16u * b + l;                                                    \
    KOL_MASK(0) KOL_MASK(1) KOL_MASK(2) KOL_MASK(3) KOL_MASK(4) KOL_MASK(5) KOL_MASK(6) KOL_MASK(7) \
  }
#endif
#if KV8
#undef KOL_SCORES
// KV8: a key atom's 32 dims (two dim atoms) in one transposed 2D read of the int8 rows (lane = key, uint z = dims
// 4 z .. 4 z + 3), widened to bf16 words (exact), the two DPAS in the dim order; then each lane's key scale on its
// scores (key in the lane). Rows past depth read as zeros; their scores are masked.
#define KOL_SCORES(t0)                                                                                      \
  float8 sacc[NKA];                                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);                                \
  _Pragma("unroll") for (uint kk = 0; kk < NDA; kk += 2)                                                    \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                        \
    uint k4[8], kb[16];                                                                                     \
    intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)Kc, KV_HEADS * HD, (int)depth,      \
        KV_HEADS * HD, (int2)((int)((j * HD + 16u * kk) / 4u), (int)((t0) + 16u * b)), k4);                 \
    _Pragma("unroll") for (uint z = 0; z < 8u; ++z) {                                                       \
      const char4 c4 = as_char4(k4[z]);                                                                     \
      kb[2u * z] = i8_bf16(c4.s0) | i8_bf16(c4.s1) << 16;                                                   \
      kb[2u * z + 1u] = i8_bf16(c4.s2) | i8_bf16(c4.s3) << 16;                                              \
    }                                                                                                       \
    sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk], as_int8(vload8(0, kb)), sacc[b]);            \
    sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa[kk + 1], as_int8(vload8(1, kb)), sacc[b]);        \
  }                                                                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b)                                                          \
    sacc[b] *= vload_half((size_t)min((t0) + 16u * b + l, depth - 1) * KV_HEADS + j, (__global const half*)Ks); \
  KOL_BIAS(t0)                                                                                              \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                        \
    const uint key = (t0) + 16u * b + l;                                                                    \
    KOL_MASK(0) KOL_MASK(1) KOL_MASK(2) KOL_MASK(3) KOL_MASK(4) KOL_MASK(5) KOL_MASK(6) KOL_MASK(7)         \
  }
#endif
#if LFM3 && !SLIDING
#define KOL_VISIBLE(r) (key < depth && (p0 + r < S || key < S || (key >= qs[r] && key < qe[r])))
#elif SEGS
#define KOL_VISIBLE(r) (key >= g0 && key <= p0 + r && p0 + r < g1 && key + (uint)WINDOW > p0 + r)
#elif SLIDING
#define KOL_VISIBLE(r) (key <= p0 + r && key < depth && key + (uint)WINDOW > p0 + r)
#else
#define KOL_VISIBLE(r) (key <= p0 + r && key < depth)
#endif
#if INK_PREFILL
#define KOL_MASK(r)                                                                         \
  sacc[b].s##r = KOL_VISIBLE(r) && r0 + r < C                                                   \
      ? score_of(sacc[b].s##r) + (p0 + r - key < 1024u ? bias[b].s##r : 0.f) : -INFINITY;
#else
#define KOL_MASK(r) sacc[b].s##r = KOL_VISIBLE(r) ? score_of(sacc[b].s##r) : -INFINITY;
#endif

  // P·V for one tile: A = pa[b] (8 rows x 16 keys), B = V (16 keys x 16 dims, VNNI).
#define KOL_PV(t0)                                                                          \
  _Pragma("unroll") for (uint b = 0; b < NKA; b += 2)                                       \
  _Pragma("unroll") for (uint dd = 0; dd < NDA; dd += 2) {                                  \
    uint vb[32];                                                                            \
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(                                   \
        (__global void*)Vc, v_w, rows_h, v_p, (int2)((int)(j * HD + 16u * dd), (int)(KROW(t0) + 16u * b)), vb); \
    _Pragma("unroll") for (uint c = 0; c < 2u; ++c)                                         \
    _Pragma("unroll") for (uint ks = 0; ks < 2u; ++ks)                                      \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(                                 \
          pa[b + ks], as_int8(vload8(0, vb + c * 16u + 8u * ks)), o[dd + c]);               \
  }
  // The default path's P·V: P = hi + lo, both bf16 (hi = rne(p), lo = rne(p - hi): p to ~16 bits), each V
  // tile read once and multiplied by both halves - fp32 P to within 2^-17 of each p instead of bf16's 2^-9.
#if INK_PREFILL
// A key's 64 dims in one block read (lane l: dims 16 c + l, c < 4), 16 keys a half: 32 reads a key atom,
// not 128. The same words and DPAS order (atom b, then dim block dd, the hi half then lo).
#define KOL_PV_HL(t0)                                                                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b)                                                          \
  _Pragma("unroll") for (uint hv = 0; hv < 2u; ++hv) {                                                \
    ushort vk[16][4];                                                                                       \
    _Pragma("unroll") for (uint k = 0; k < 16; ++k) {                                                       \
      const uint row = KROW(min((t0) + 16u * b + k, depth - 1));                                            \
      vstore4(intel_sub_group_block_read_us4(Vc + (size_t)row * KV_HEADS * HD + j * HD + 64u * hv), 0, vk[k]); \
    }                                                                                                       \
    _Pragma("unroll") for (uint c = 0; c < 4u; ++c) {                                                       \
      const uint dd = 4u * hv + c;                                                                        \
      uint pairs[8];                                                                                        \
      _Pragma("unroll") for (uint k = 0; k < 8; ++k) pairs[k] = (uint)vk[2 * k][c] | ((uint)vk[2 * k + 1][c] << 16); \
      const int8 vv = as_int8(vload8(0, pairs));                                                            \
      o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b], vv, o[dd]);                                   \
      o[dd] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[b], vv, o[dd]);                                   \
    }                                                                                                       \
  }
#else
#define KOL_PV_HL(t0)                                                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; b += 2)                                       \
  _Pragma("unroll") for (uint dd = 0; dd < NDA; dd += 2) {                                  \
    uint vb[32];                                                                            \
    intel_sub_group_2d_block_read_transform_16b_32r16x2c(                                   \
        (__global void*)Vc, v_w, rows_h, v_p, (int2)((int)(j * HD + 16u * dd), (int)(KROW(t0) + 16u * b)), vb); \
    _Pragma("unroll") for (uint c = 0; c < 2u; ++c)                                         \
    _Pragma("unroll") for (uint ks = 0; ks < 2u; ++ks) {                                    \
      const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));                           \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b + ks], vv, o[dd + c]);      \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[b + ks], vv, o[dd + c]);      \
    }                                                                                       \
  }
#endif
#if KV8
#undef KOL_PV_HL
// KV8: two key atoms x one dim atom in one transform read of the int8 rows (lane = dim, uint z = keys 4 z .. 4 z + 3),
// widened to the bf16 VNNI words (keys 2 i, 2 i + 1); the DPAS order of each O atom is the one-row reads' (atom b's
// hi then lo, then b + 1's).
#define KOL_PV_HL(t0)                                                                                       \
  _Pragma("unroll") for (uint b = 0; b < NKA; b += 2)                                                       \
  _Pragma("unroll") for (uint dd = 0; dd < NDA; dd += 2) {                                                  \
    uint vb[32];                                                                                            \
    _Pragma("unroll") for (uint c = 0; c < 2u; ++c) {                                                       \
      uint v4[8];                                                                                           \
      intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)Vc, KV_HEADS * HD, (int)depth,    \
          KV_HEADS * HD, (int2)((int)(j * HD + 16u * (dd + c)), (int)((t0) + 16u * b)), v4);                \
      _Pragma("unroll") for (uint z = 0; z < 8u; ++z) {                                                     \
        const char4 c4 = as_char4(v4[z]);                                                                   \
        vb[c * 16u + 2u * z] = i8_bf16(c4.s0) | i8_bf16(c4.s1) << 16;                                       \
        vb[c * 16u + 2u * z + 1u] = i8_bf16(c4.s2) | i8_bf16(c4.s3) << 16;                                  \
      }                                                                                                     \
    }                                                                                                       \
    _Pragma("unroll") for (uint c = 0; c < 2u; ++c)                                                         \
    _Pragma("unroll") for (uint ks = 0; ks < 2u; ++ks) {                                                    \
      const int8 vv = as_int8(vload8(0, vb + c * 16u + 8u * ks));                                           \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pa[b + ks], vv, o[dd + c]);                      \
      o[dd + c] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl[b + ks], vv, o[dd + c]);                      \
    }                                                                                                       \
  }
#endif

#define KOL_ROWMAX()                                                                        \
  float8 tmax = (float8)(-INFINITY);                                                        \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) tmax = fmax(tmax, sacc[b]);              \
  float8 mnew;                                                                              \
  mnew.s0 = fmax(m.s0, sub_group_reduce_max(tmax.s0));                                      \
  mnew.s1 = fmax(m.s1, sub_group_reduce_max(tmax.s1));                                      \
  mnew.s2 = fmax(m.s2, sub_group_reduce_max(tmax.s2));                                      \
  mnew.s3 = fmax(m.s3, sub_group_reduce_max(tmax.s3));                                      \
  mnew.s4 = fmax(m.s4, sub_group_reduce_max(tmax.s4));                                      \
  mnew.s5 = fmax(m.s5, sub_group_reduce_max(tmax.s5));                                      \
  mnew.s6 = fmax(m.s6, sub_group_reduce_max(tmax.s6));                                      \
  mnew.s7 = fmax(m.s7, sub_group_reduce_max(tmax.s7));                                      \
  const float8 msafe = m_safe(mnew);
#define KOL_ROWSUM(psum, rsum)                                                              \
  float8 rsum;                                                                              \
  rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);         \
  rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);         \
  rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);         \
  rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
#define KOL_CV(r) pa[b].s##r = as_short(rne_bf16(p.s##r));
#define KOL_CV_HL(r)                                                                        \
  {                                                                                         \
    const ushort hb = rne_bf16(p.s##r);                                                     \
    pa[b].s##r = as_short(hb);                                                              \
    pl[b].s##r = as_short(rne_bf16(p.s##r - bf16f(hb)));                                    \
  }
#if KV8
#undef KOL_CV_HL
// KV8: P times the lane's key's V scale (one fp32 rounding), then the halves; psum stays P's.
#define KOL_CV_HL(r)                                                                                        \
  {                                                                                                         \
    const float pv = p.s##r * vload_half((size_t)min(t0 + 16u * b + l, depth - 1) * KV_HEADS + j,           \
                                         (__global const half*)Vs);                                         \
    const ushort hb = rne_bf16(pv);                                                                         \
    pa[b].s##r = as_short(hb);                                                                              \
    pl[b].s##r = as_short(rne_bf16(pv - bf16f(hb)));                                                        \
  }
#endif

  // The default path: the online softmax, P = EXPF(s - m) as hi + lo bf16 halves for P·V (KOL_PV_HL), O / l
  // last. A single bf16 P (2^-9 per weight against the fp32 l) moves the prompt pass off
  // decode's fp32-P attention.
#if LFM3 && !SLIDING
  for (uint t0 = 0; t0 < t_end; t0 = (t0 + KT >= s_end && t0 + KT < t_skip) ? t_skip : t0 + KT) {
#else
  for (uint t0 = tstart; t0 < last; t0 += KT) {
#endif
    KOL_SCORES(t0)
    KOL_ROWMAX()
    const float8 corr = EXPF(m - msafe);         // m = -INF before a row's first key: EXPF(-INF) = 0
    float8 psum = (float8)(0.0f);
    short8 pa[NKA], pl[NKA];
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      const float8 p = EXPF(sacc[b] - msafe);    // masked: EXPF(-INF) = 0 (hi and lo both 0)
      psum += p;
      KOL_CV_HL(0) KOL_CV_HL(1) KOL_CV_HL(2) KOL_CV_HL(3) KOL_CV_HL(4) KOL_CV_HL(5) KOL_CV_HL(6) KOL_CV_HL(7)
    }
    KOL_ROWSUM(psum, rsum)
    lsum = lsum * corr + rsum;
    m = mnew;
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) o[dd] *= corr;
    KOL_PV_HL(t0)
  }
#undef KOL_SCORES
#undef KOL_BIAS
#undef KOL_BIAS_ROW
#undef KOL_VISIBLE
#undef KOL_MASK
#undef KOL_PV
#undef KOL_PV_HL
#undef KOL_ROWMAX
#undef KOL_ROWSUM
#undef KOL_CV
#undef KOL_CV_HL
#undef KROW

#if KV8
  // KV8's epilogue: O / l un-rotated per row (kv8.h unrotate_n: the signs, the FWHT's stages h = 1..8 across the
  // lanes, then 16, 32, 64 across the dim atoms, x 1/8), then the gate, as below.
  float8 u[NDA];
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) {
    u[dd] = o[dd] / lsum;
    u[dd].s0 = kv8_flip(u[dd].s0, 16u * dd + l); u[dd].s1 = kv8_flip(u[dd].s1, 16u * dd + l);
    u[dd].s2 = kv8_flip(u[dd].s2, 16u * dd + l); u[dd].s3 = kv8_flip(u[dd].s3, 16u * dd + l);
    u[dd].s4 = kv8_flip(u[dd].s4, 16u * dd + l); u[dd].s5 = kv8_flip(u[dd].s5, 16u * dd + l);
    u[dd].s6 = kv8_flip(u[dd].s6, 16u * dd + l); u[dd].s7 = kv8_flip(u[dd].s7, 16u * dd + l);
  }
#pragma unroll
  for (uint hs = 1u; hs < 16u; hs <<= 1)
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd) {
      const float8 v = u[dd];
      float8 w;
      w.s0 = intel_sub_group_shuffle_xor(v.s0, hs); w.s1 = intel_sub_group_shuffle_xor(v.s1, hs);
      w.s2 = intel_sub_group_shuffle_xor(v.s2, hs); w.s3 = intel_sub_group_shuffle_xor(v.s3, hs);
      w.s4 = intel_sub_group_shuffle_xor(v.s4, hs); w.s5 = intel_sub_group_shuffle_xor(v.s5, hs);
      w.s6 = intel_sub_group_shuffle_xor(v.s6, hs); w.s7 = intel_sub_group_shuffle_xor(v.s7, hs);
      u[dd] = (l & hs) ? w - v : v + w;
    }
#pragma unroll
  for (uint k = 1u; k < NDA; k <<= 1)
#pragma unroll
    for (uint dd = 0; dd < NDA; ++dd)
      if (!(dd & k)) {
        const float8 a = u[dd], c = u[dd + k];
        u[dd] = a + c;
        u[dd + k] = a - c;
      }
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) {
    float wv[8];
    vstore8(u[dd] * 0.125f, 0, wv);
    for (uint r = 0; r < 8; ++r) {
      const uint row = r0 + r;
      if (row >= C) break;
      const size_t i = ((size_t)row * Q_HEADS + h) * HD + 16u * dd + l;
      out[i] = OUT_GATED(wv[r] / (1.f + exp(-gate[i])));
    }
  }
#else
  // The epilogue: per element (row r0 + r, dim 16 dd + lane), bf16 [C][Q_HEADS x 128].
#pragma unroll
  for (uint dd = 0; dd < NDA; ++dd) {
    const float8 w = o[dd] / lsum;
    float wv[8];
    vstore8(w, 0, wv);
    for (uint r = 0; r < 8; ++r) {
      const uint row = r0 + r;
      if (row >= C) break;
#if SEGS
      if (row < g0 || row >= g1) continue;
#endif
#if INK_PREFILL
      const size_t i = ((size_t)row * Q_HEADS + h) * HD + 16u * dd + l;
      out[i] = OUT_GATED(wv[r] / (1.f + exp(-gate[i])));
#elif LFM3
      out[((size_t)row * Q_HEADS + h) * HD + 16u * dd + l] =
          rne_bf16(bf16f(rne_bf16(wv[r])) * gate[(size_t)row * Q_HEADS + h]);
#else
      out[((size_t)row * Q_HEADS + h) * HD + 16u * dd + l] = rne_bf16(wv[r]);
#endif
    }
  }
#endif
#if SEGS
  }   // the block's next sequence
#endif
}
#endif  // PAIR

#if SPLIT
// kol_pf_flash_merge: row `row`'s spans of q head h folded into out - grid (Q_HEADS, C), work-group 128,
// work-item d = dim d. kol_attn_reduce's rule: from the sink (mx = sink, sm = 1), the spans ascending, a span that saw
// no key (m -INF) skipped; rne(O / l) gated (KV8: un-rotated first).
__attribute__((reqd_work_group_size(HD, 1, 1)))
__kernel void kol_pf_flash_merge(__global const float* restrict part, __global ushort* restrict out,
                                 __global const uint* restrict ctrl, uint spans, __global const float* restrict sinks,
                                 __global const float* restrict gate) {
  const uint h = get_group_id(0), row = get_group_id(1), d = get_local_id(0);
  const uint C = min(ctrl[CTRL_NACT], 16u);
  if (row >= C) return;
  float mx = sinks[(size_t)row * 64 + h], sm = 1.0f, acc = 0.0f;
  for (uint sp = 0; sp < spans; ++sp) {
    const __global float* p = part + (((size_t)sp * C + row) * Q_HEADS + h) * (HD + 2);
    const float bmx = p[0];
    if (!(bmx > -INFINITY)) continue;
    const float nmx = fmax(mx, bmx);
    const float a = exp(mx - nmx), bs = exp(bmx - nmx);
    sm = fma(sm, a, p[1] * bs);
    acc = fma(acc, a, p[2 + d] * bs);
    mx = nmx;
  }
  const size_t i = ((size_t)row * Q_HEADS + h) * HD + d;
#if KV8
  __local float rot[HD];
  out[i] = rne_bf16(kv8n_unrotate(acc / sm, d, rot) / (1.0f + exp(-gate[i])));
#else
  out[i] = rne_bf16((acc / sm) / (1.0f + exp(-gate[i])));
#endif
}
#endif
