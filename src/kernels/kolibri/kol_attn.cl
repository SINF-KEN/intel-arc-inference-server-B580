// kol_attn.cl - Kolibri-1's decode attention, v2 (src/kernels/attn_v2.cl)
// carried to head_dim 128, here at GQA 12 without a gate, over a SLIDING window through
// the ring (WINDOW 513, RING 4096) or a FULL (NoPE) layer's growing cache (WINDOW 0). attn_v2.cl is
// untouched.
//
//   kol_attn_decode(ctrl, attn_q, kv_k, kv_v, attn_part)    grid (KV_HEADS, TGT), WG 128
//   kol_attn_reduce(ctrl, attn_part, attn_out)              grid (Q_HEADS, M),    WG 128
//     attn_q     fp32 [M][Q_HEADS][128]     kol_attn_prep's q (bf16 values)
//     kv_k/kv_v  bf16 [rows][KV_HEADS][128] this layer's ring (rows = RING) or cache (rows = max_len)
//     attn_part  fp32 [Q_HEADS][TGT][M][130]   {mx, sm, acc[128]} per block
//     attn_out   bf16 [M][Q_HEADS x 128]    o_proj's input
//
// **What is v2's at head_dim 128, unchanged:** a work-group of 128 = 8 sub-groups x 16 lanes, work-item d
// owning dim d of every q head of the kv head; waves of 16 positions, sub-group s owning two; a K row
// one sub-group block read; the score dot 8 fmas per lane then the 16-lane shuffle tree; the online
// softmax in fp32 with `exp`; the ascending orders of the sums and of the block merge; the V 2D block
// read; a position past row m's bound scores -INF, weight exactly 0.
//
// **What is Kolibri's:**
//   * GQA 12 (NPR = M x 12 (q, row) pairs per wave); no gate - attn_out = rne(acc / sm).
//   * the keys of row m: [lo_m, hi_m], hi_m = pos + m, lo_m = hi_m - 512 (clamped at 0) in a sliding
//     layer, 0 in a full one; a key below lo_m also scores -INF.
//   * FULL: the blocks are v2's - ppw(L) over L = pos + m + 1 keys from 0, rows = positions.
//   * SLIDING: the blocks are ABSOLUTE 64-key blocks [base + 64 b, + 64) from base = lo_0 rounded
//     down to 64 (at most 10 blocks for 513 + 3 keys, <= TGT); key p is ring row p & (RING - 1).
//     RING is a multiple of 64, so a 64-aligned block - and every 16-key wave in it - is 16 / 64
//     contiguous ring rows: no 2D read ever crosses the ring's end.
//   * the reduce merges only blocks that saw a key of the row (bmx > -INF): a block wholly below
//     lo_m holds {-INF, 0, 0}.
//
// Flash keeps the probabilities in fp32 (one rounding at the end). Card only:
// sub-group shuffles, reductions and 2D block reads.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

// KV8 (`--kv-cache int8`; undefined on every other command line): a FULL layer's int8 cache (kv8_scheme.h at
// head_dim 128, written by ink_prep.cl's INK_KV8 build): kv_k / kv_v int8 [rows][KV_HEADS][128] and their fp16 scales
// k_scale / v_scale [rows][KV_HEADS] after them in the argument list. attn_q is the ROTATED q. K and V are read exactly
// (q8 x scale in fp32, kv8.cl's decode rule) into the same arithmetic as the bf16 build's values; the reduce un-rotates
// each head's output before the gate. Every other value and order is the build without it.
#ifndef KV8
#define KV8 0
#endif
#if KV8
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#endif

#ifndef M
#define M 1
#endif
#if !defined(CTRL_POS) || !defined(CTRL_NACT)
#error "kol_attn: CTRL_POS / CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#if !defined(TGT) || !defined(Q_HEADS) || !defined(KV_HEADS) || !defined(WINDOW) || !defined(RING)
#error "kol_attn: TGT, Q_HEADS, KV_HEADS, WINDOW and RING must be defined"
#endif
#if Q_HEADS % KV_HEADS != 0
#error "kol_attn: q-heads must be a multiple of kv-heads"
#endif
// M 9..16: Inkling's row steps of several requests (BATCH_ROWS) only.
#if M < 1 || (!REL_BIAS && M > 4) || (REL_BIAS && M > 8 && !(defined(BATCH_ROWS) && M <= 16))
#error "kol_attn: unsupported row count"
#endif
#if REL_BIAS && !defined(REL_DIM)
#error "kol_attn: REL_DIM must accompany the relative bias extent"
#endif
#define SLIDING (WINDOW != 0)
// ATTN_SPLIT (Inkling at M > 1: the one-request builds' window and full visits, and the row steps' window visits): a
// pair's wave weights (the bias, the max, the exps, their sum) computed by one sub-group - pair pr by sub-group pr %
// NSG - into local memory, not by all eight; each sub-group then takes its dims' P V from them. The same values in the
// same order: bitwise the unsplit form.
// ATTN_SPLIT=2 (the full visits of Inkling's row steps, and under --deterministic a lone request's full-visit verify;
// the window visits keep ATTN_SPLIT 1, and a lone request's deep lists by default the split DPAS flash): the split
// with one barrier a wave and two local-memory messages a pair and sub-group. Who computes what, and when, changes;
// no value or order does - bitwise the forms above:
//   scores   a sub-group's two positions' dots of every pair collected a lane a pair and written as one block a
//            position (sc_p [position][pair]) - not a store a pair; the next wave's scores are computed before the
//            barrier that ends this wave's weights (both double buffered), so a wave costs one barrier, not two.
//   weights  the pair's owner keeps its running max and sum in its registers and its relative q a dim a lane (read
//            once, not a wave), and writes the wave's 16 weights a lane with the rescale beside them as one block.
//   P V      every sub-group reads that block once and takes weight s from lane s - not 17 loads a pair.
// Every sub-group shuffle and broadcast runs with all of the sub-group's lanes active (a value taken from a lane that
// a branch has switched off is undefined): the dot leaves lane 0 before the lane that keeps it is picked, and the
// relative bias is computed for the whole wave - a key past the bias extent or the row's bound at the table's last
// distance - before the keys the row sees are selected.
#ifndef ATTN_SPLIT
#define ATTN_SPLIT 0
#endif
#if ATTN_SPLIT == 2 && REL_BIAS && REL_DIM != 16
#error "ATTN_SPLIT=2 holds a pair's relative q a dim a lane: REL_DIM 16"
#endif
#if KV8 && (SLIDING || !GATE)
#error "kol_attn KV8: the full layers' cache only (the rings stay bf16), with the output gate (Inkling's form)"
#endif
#if SLIDING && ((RING % 64) != 0 || RING < WINDOW + M || (WINDOW + M + 63) / 64 + 1 > TGT)
#error "kol_attn: the ring is whole 64-key blocks holding the window, and the window's blocks fit TGT"
#endif
// KV_PAGED (Inkling's full visits; the KV page in positions, runtime::kKvPage; undefined on every other command line):
// kv_k / kv_v (and KV8's scales) are the visit's whole page pool and `pages` (the last argument) the request's page
// table: position p is cache row pages[p / KV_PAGED] x KV_PAGED + p % KV_PAGED. A wave's 16 positions (KV8: the even
// wave's 32) never cross a page, so the walk looks a page up when a wave starts in another and loads at its cache rows,
// the V surface ending at the page's last readable row - attn_v2.cl's form: every block, wave, value and order is the
// contiguous build's.
// BATCH_ROWS (Inkling's row steps; undefined elsewhere): rows of several requests, the row table `rows` (runtime::
// BatchRowTable, BROW_* words) after `attn_part` (decode) / `ctrl` (reduce). Row m's position and request come from the
// table; the groups are the maximal runs of one request (SLIDING: its whole run - its blocks absolute from its first
// row's window; FULL: at one stride, as attn_v2.cl's rows form), each over its own keys - the ring at kv_k / kv_v +
// request x ring_stride elements (SLIDING), its pages from pages + kv_base / KV_PAGED (FULL). A row sees the blocks,
// waves and orders of its request's step alone: bitwise per row. Grid z is the step's runs: work-group z takes the z-th
// run (a request's rows, at most RUN_ROWS) alone - its pairs' registers a run's, not the step's (at 16 rows the step's
// 48 pairs a lane spilled: four requests' 4 rows took 14.2 ms a step against 4.8 for their 2 rows at 8) - and a
// work-group past the step's runs returns. Every run's work is the one-work-group form's: bitwise.
#if defined(KV_PAGED) && (SLIDING || KV_PAGED % 32 != 0)
#error "kol_attn KV_PAGED: the full layers, a page of whole 32-key wave pairs"
#endif
#define GQA (Q_HEADS / KV_HEADS)
// ATTN_RSPLIT (Inkling tp's verify rows): a (kv head, block)'s rows over ATTN_RSPLIT work-groups - grid z, RROWS rows
// each - so a launch of half the heads keeps one card's work-group count, each walking half the pairs. A pair's
// waves, sums and stores are the unsplit form's in the same order: bitwise.
#ifndef ATTN_RSPLIT
#define ATTN_RSPLIT 1
#endif
#if ATTN_RSPLIT > 1
#define RROWS ((M + ATTN_RSPLIT - 1) / ATTN_RSPLIT)
#define LPR (RROWS * GQA)
#define PAIR_M(pr) (m0 + (pr) / GQA)
#elif defined(BATCH_ROWS)
#define RUN_ROWS (M < 8 ? M : 8)
#define LPR (RUN_ROWS * GQA)
#define PAIR_M(pr) ((pr) / GQA)   /* a row of the run, from its first (m0) */
#else
#define LPR NPR
#define PAIR_M(pr) ((pr) / GQA)
#endif
#if defined(BATCH_ROWS) && (!defined(BROW_WORDS) || (!SLIDING && !defined(KV_PAGED)) || ATTN_RSPLIT > 1)
#error "kol_attn BATCH_ROWS: the row table's BROW_* words; the full layers paged; not the row split"
#endif
#ifdef BATCH_ROWS
#define ROWS_LIVE nr          /* the run's rows */
#define ROW_ABS(m) (m0 + (m))  /* the step's row of the run's row m */
#else
#define ROWS_LIVE n_act
#define ROW_ABS(m) (m)
#endif
#define HD 128
#define OUT_N (Q_HEADS * HD)
#define WAVE_P 16
#define SG 16
#define NSG (HD / SG)          /* 8 sub-groups */
#define PPS (WAVE_P / NSG)     /* 2 positions of a wave per sub-group */
#define PER_LANE (HD / SG)     /* 8 elements of a 128-dim dot per lane */
#define PART (HD + 2)
#define WG HD
#define NPR (M * GQA)
#define SSCALE 0.08838834764831845f   /* 1 / sqrt(128) */

#include "bf16.h"
#if KV8
#define KV8_N HD
#include "kv8_scheme.h"
#define KV_T char
#define KREG_T float
#define KVAL(x) (x)
#else
#define KV_T ushort
#define KREG_T ushort
#define KVAL(x) bf16f(x)
#endif
#if KV8
#define KV8_ARG(x) x,
#define KV8_VARG(x) x, v4, vsc,
#define KV8_VDECL uint v4[8]; float vsc[2];
#else
#define KV8_ARG(x)
#define KV8_VARG(x)
#define KV8_VDECL
#endif

inline uint v2_ppw(uint len) {
  uint p = (len + TGT - 1) / TGT;
  p = (p + 63u) & ~63u;
  return max(64u, p);
}
inline uint key_lo(uint hi) {
#if SLIDING
  return hi + 1 > WINDOW ? hi + 1 - WINDOW : 0u;
#else
  (void)hi;
  return 0u;
#endif
}
inline uint key_row(uint p) {
#if SLIDING
  return p & (RING - 1);
#else
  return p;
#endif
}

// One K row's 8 elements for this lane: dim lane + 16 t, t ascending.
#if KV8
inline void load_k(__global const char* restrict kv_k, __global const ushort* restrict k_scale, uint p, uint j, bool ok,
                   float* kreg) {
  if (ok) {   // uniform within the sub-group
    const uchar8 a = intel_sub_group_block_read_uc8((__global const uchar*)(kv_k + ((size_t)p * KV_HEADS + j) * HD));
    const float s = vload_half((size_t)p * KV_HEADS + j, (__global const half*)k_scale);   // exact (kv8_f16f's value)
    kreg[0] = (float)as_char(a.s0) * s; kreg[1] = (float)as_char(a.s1) * s; kreg[2] = (float)as_char(a.s2) * s;
    kreg[3] = (float)as_char(a.s3) * s; kreg[4] = (float)as_char(a.s4) * s; kreg[5] = (float)as_char(a.s5) * s;
    kreg[6] = (float)as_char(a.s6) * s; kreg[7] = (float)as_char(a.s7) * s;
  } else {
    for (uint t = 0; t < PER_LANE; ++t) kreg[t] = 0.0f;
  }
}
#else
inline void load_k(__global const ushort* restrict kv_k, uint p, uint j, bool ok, ushort* kreg) {
  if (ok) {   // uniform within the sub-group: p is the sub-group's position
    const ushort8 a = intel_sub_group_block_read_us8(kv_k + ((size_t)key_row(p) * KV_HEADS + j) * HD);
    kreg[0] = a.s0; kreg[1] = a.s1; kreg[2] = a.s2; kreg[3] = a.s3;
    kreg[4] = a.s4; kreg[5] = a.s5; kreg[6] = a.s6; kreg[7] = a.s7;
  } else {
    for (uint t = 0; t < PER_LANE; ++t) kreg[t] = (ushort)0;
  }
}
#endif

// The wave's 16 V values of dim `lid` (sub-group sgid holds dims 16 sgid .. +15), position p0 + s at
// register s; outside [first, last] 0. p0 is 16-aligned, so the 16 rows are contiguous (in the ring:
// RING is whole 64-row blocks). The surface: the ring's RING rows, or the cache's last + 1. KV8: one block read of 16
// codes a position, times its scale.
#if KV8
// Two waves (32 positions, p0 32-aligned at the even wave) of this lane's dim in one transform read - uint z holds
// positions 4 z .. 4 z + 3 - and their 32 scales one a lane (vsc[h]: position p0 + 16 h + lane), loaded at the even
// wave; the odd wave reads the second half. The values are the one-position reader's: q8 x f16(scale), 0 past last.
inline void load_v(__global const char* restrict kv_v, __global const ushort* restrict v_scale, __private uint* v4, __private float* vsc,
                   uint p0, uint j, uint sgid, uint first, uint last, float* vreg) {
  (void)first;   // 0: a full layer
  const uint odd = (p0 >> 4) & 1u, lane = get_sub_group_local_id();
  if (odd == 0u) {   // uniform
    intel_sub_group_2d_block_read_transform_8b_32r16x1c((__global void*)(kv_v + (size_t)j * HD), HD, (int)last + 1,
                                                        KV_HEADS * HD, (int2)((int)(SG * sgid), (int)p0), v4);
    for (uint h = 0; h < 2u; ++h) {
      const uint p = p0 + 16u * h + lane;
      vsc[h] = p <= last ? vload_half((size_t)p * KV_HEADS + j, (__global const half*)v_scale) : 0.0f;
    }
  }
  const float sc = odd ? vsc[1] : vsc[0];
#pragma unroll
  for (uint s = 0; s < WAVE_P; ++s) {
    const uint w = odd ? v4[4u + (s >> 2)] : v4[s >> 2];
    vreg[s] = (float)as_char((uchar)(w >> (8u * (s & 3u)))) * intel_sub_group_shuffle(sc, s);
  }
}
#else
inline void load_v(__global const ushort* restrict kv_v, uint p0, uint j, uint sgid, uint first, uint last,
                   ushort* vreg) {
  ushort vb[WAVE_P];
#if SLIDING
  const int height = RING;
#else
  const int height = (int)last + 1;
#endif
  intel_sub_group_2d_block_read_16b_16r16x1c((__global void*)(kv_v + (size_t)j * HD), HD * 2, height,
                                             KV_HEADS * HD * 2, (int2)((int)(SG * sgid), (int)key_row(p0)), vb);
  for (uint s = 0; s < WAVE_P; ++s) vreg[s] = (p0 + s <= last && p0 + s >= first) ? vb[s] : (ushort)0;
}
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void kol_attn_decode(__global const uint* restrict ctrl, __global const float* restrict attn_q,
#ifdef BATCH_ROWS
                              __global const KV_T* restrict kv_k_all, __global const KV_T* restrict kv_v_all,
#else
                              __global const KV_T* restrict kv_k, __global const KV_T* restrict kv_v,
#endif
#if KV8
                              __global const ushort* restrict k_scale, __global const ushort* restrict v_scale,
#endif
                              __global float* restrict attn_part
#if REL_BIAS
                              , __global const float* restrict relative_q,
                                __global const float* restrict relative_table
#endif
#ifdef BATCH_ROWS
                              , __global const uint* restrict rows, uint ring_stride
#endif
#ifdef KV_PAGED
                              , __global const uint* restrict pages
#endif
#ifdef Q3_BATCH_SLOTS
                              , __global const uint* restrict slot_table, ulong kv_stride
#endif
                              ) {
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;
  const uint lane = lid % SG;

#ifdef Q3_BATCH_SLOTS
  const uint bm = get_group_id(2);
  if (bm >= ctrl[CTRL_NACT]) return;
  const uint bslot = slot_table[bm * 2];
  const uint pos = slot_table[bm * 2 + 1];
  attn_q += (size_t)bm * Q_HEADS * HD;
  kv_k += (size_t)bslot * (size_t)kv_stride;
  kv_v += (size_t)bslot * (size_t)kv_stride;
  attn_part += (size_t)bm * Q_HEADS * TGT * PART;
  const uint n_act = 1;
#else
#ifndef BATCH_ROWS
  const uint pos = ctrl[CTRL_POS];
#endif
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (n_act == 0) return;
#endif

#ifdef BATCH_ROWS
  // The work-group's run: the z-th of the step's maximal runs of one request, rows [m0, m0 + nr); its rows' positions.
  // The block is live for a row when it starts at or before the row's position (SLIDING: from the run's base; a
  // group is live iff its last row is).
  uint m0 = 0;
  for (uint z = get_group_id(2); z > 0 && m0 < n_act; --z) {
    const uint req = rows[m0 * BROW_WORDS + BROW_SLOT];
    do ++m0; while (m0 < n_act && rows[m0 * BROW_WORDS + BROW_SLOT] == req);
  }
  if (m0 >= n_act) return;
  const uint req = rows[m0 * BROW_WORDS + BROW_SLOT];
  uint nr = 1;
  while (nr < RUN_ROWS && m0 + nr < n_act && rows[(m0 + nr) * BROW_WORDS + BROW_SLOT] == req) ++nr;
  // A run's rows sit at consecutive positions (runtime::inkling2::Engine::rows_step), row m at its first's + m: the
  // positions as the one-request form's pos + m, no array indexed by the group bounds (one request's 8 rows over the
  // window visits 1.87 -> 1.66 ms a step).
  const uint rpos = rows[m0 * BROW_WORDS + BROW_POS];
#define RP(m) (rpos + (m))
  bool live = false;
  for (uint m = 0; m < nr; ++m) {
#if SLIDING
    if ((key_lo(RP(0)) & ~63u) + blk * 64u <= RP(m)) live = true;
#else
    if (blk * v2_ppw(RP(m) + 1) <= RP(m)) live = true;
#endif
  }
  if (!live) return;
#elif SLIDING
  // One group of rows, absolute 64-key blocks from base.
  const uint base = key_lo(pos) & ~63u;
  const uint s0 = 64u, s1 = 64u;
  const uint msplit = n_act;
  const bool live0 = base + blk * 64u < pos + n_act;
  const bool live1 = false;
#else
  const uint base = 0u;
  const uint s0 = v2_ppw(pos + 1);
  const uint s1 = v2_ppw(pos + n_act);
  uint msplit = 1;
  while (msplit < n_act && v2_ppw(pos + msplit + 1) == s0) ++msplit;
  const bool live0 = blk * s0 < pos + msplit;
  const bool live1 = msplit < n_act && blk * s1 < pos + n_act;
#endif
#ifndef BATCH_ROWS
  if (!live0 && !live1) return;
#endif
#if ATTN_RSPLIT > 1
  const uint m0 = get_group_id(2) * RROWS;
#endif

  __local float qpack[LPR * HD];              // [m][qhl][128]
#if ATTN_SPLIT == 2
#define OPR ((LPR + NSG - 1) / NSG)           /* the pairs a sub-group owns: pair sg + NSG i */
#define NCH ((LPR + SG - 1) / SG)             /* a position's scores in blocks of 16 pairs */
  __local float sc_p[2][WAVE_P][NCH * SG];    // the wave's raw dots [position][pair], double buffered
  __local uint swr[2][LPR][2 * SG];           // a pair's wave weights a lane, then its rescale; double buffered
#else
  __local float sc_x[2][LPR][WAVE_P];         // the wave's raw dots, double buffered
#endif
  for (uint i = lid; i < LPR * HD; i += WG) {
    const uint pr = i / HD, d = i % HD;
    const uint m = PAIR_M(pr), qhl = pr % GQA;
    qpack[i] = m < ROWS_LIVE ? attn_q[((size_t)ROW_ABS(m) * Q_HEADS + j * GQA + qhl) * HD + d] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

#if ATTN_SPLIT == 2
  float omx[OPR], osm[OPR], acc[LPR];         // the owned pairs' running max and sum (uniform); every pair's dim
  for (uint i = 0; i < OPR; ++i) { omx[i] = -INFINITY; osm[i] = 0.0f; }
  for (uint q = 0; q < LPR; ++q) acc[q] = 0.0f;
#if REL_BIAS
  float rq[OPR];                              // the owned pairs' relative q: lane d its dim d
#pragma unroll
  for (uint i = 0; i < OPR; ++i) {
    const uint pr = sgid + NSG * i, m = PAIR_M(pr);
    const bool have = pr < LPR && m < ROWS_LIVE;   // else row 0's, never used
    const __global float* r = relative_q + ((size_t)ROW_ABS(have ? m : 0u) * Q_HEADS + j * GQA + pr % GQA) * REL_DIM;
    rq[i] = as_float(intel_sub_group_block_read((__global const uint*)r));
  }
#endif
// The scores of the wave in kreg into sc_p[sb]: this sub-group's two positions, every pair of the group.
#define PIPE_SCORES(sb)                                                                                     \
  {                                                                                                         \
    float sv[PPS][NCH];                                                                                     \
    for (uint pp = 0; pp < PPS; ++pp)                                                                       \
      for (uint ch = 0; ch < NCH; ++ch) sv[pp][ch] = 0.0f;                                                  \
    _Pragma("unroll") for (uint pr = 0; pr < LPR; ++pr) {                                                   \
      const uint m = PAIR_M(pr);                                                                            \
      if (m < mlo || m >= mhi) continue; /* uniform */                                                      \
      const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[pr * HD]);                   \
      float qv[PER_LANE];                                                                                   \
      qv[0] = as_float(qa.s0); qv[1] = as_float(qa.s1); qv[2] = as_float(qa.s2);                            \
      qv[3] = as_float(qa.s3); qv[4] = as_float(qa.s4); qv[5] = as_float(qa.s5);                            \
      qv[6] = as_float(qa.s6); qv[7] = as_float(qa.s7);                                                     \
      for (uint pp = 0; pp < PPS; ++pp) {                                                                   \
        float a = 0.0f;                                                                                     \
        for (uint t = 0; t < PER_LANE; ++t) a = fma(qv[t], KVAL(kreg[pp][t]), a);                           \
        for (uint stride = SG / 2; stride > 0; stride >>= 1)                                                \
          a += intel_sub_group_shuffle_down(a, a, stride);                                                  \
        const float dot = sub_group_broadcast(a, 0u); /* lane 0: the dot */                                 \
        sv[pp][pr / SG] = lane == pr % SG ? dot : sv[pp][pr / SG];                                          \
      }                                                                                                     \
    }                                                                                                       \
    for (uint pp = 0; pp < PPS; ++pp)                                                                       \
      for (uint ch = 0; ch < NCH; ++ch)                                                                     \
        intel_sub_group_block_write((__local uint*)&sc_p[sb][sgid + NSG * pp][ch * SG], as_uint(sv[pp][ch])); \
  }
#elif ATTN_SPLIT
  __local float smx[LPR], ssm[LPR], srs[LPR], swl[LPR][WAVE_P];   // each pair's running max and sum, its wave's weights
  float acc[LPR];
  for (uint q = 0; q < LPR; ++q) acc[q] = 0.0f;
  if (lid < LPR) { smx[lid] = -INFINITY; ssm[lid] = 0.0f; }
#else
  float mx[LPR], sm[LPR], acc[LPR];
  for (uint q = 0; q < LPR; ++q) { mx[q] = -INFINITY; sm[q] = 0.0f; acc[q] = 0.0f; }
#endif
  uint wc = 0;

#ifdef BATCH_ROWS
  for (uint mlo = 0, mhi = 0; mlo < nr; mlo = mhi) {
    // The group: the run's rows (FULL: at mlo's stride); its keys are its request's.
    mhi = mlo + 1;
#if SLIDING
    mhi = nr;
    const uint s = 64u, base = key_lo(RP(mlo)) & ~63u;
    __global const KV_T* restrict kv_k = kv_k_all + (size_t)req * ring_stride;
    __global const KV_T* restrict kv_v = kv_v_all + (size_t)req * ring_stride;
#else
    const uint s = v2_ppw(RP(mlo) + 1), base = 0u;
    while (mhi < nr && v2_ppw(RP(mhi) + 1) == s) ++mhi;
    __global const KV_T* restrict kv_k = kv_k_all;
    __global const KV_T* restrict kv_v = kv_v_all;
    __global const uint* restrict row_pages = pages + rows[m0 * BROW_WORDS + BROW_KVB] / KV_PAGED;
#endif
    const uint end = RP(mhi - 1) + 1u;
    const uint first = key_lo(RP(mlo));   // the group's lowest visible key
#else
  for (uint g = 0; g < 2; ++g) {
    const uint mlo = g ? msplit : 0u, mhi = g ? n_act : msplit;
    if (mlo >= mhi) continue;
#if ATTN_RSPLIT > 1
    if (max(mlo, m0) >= min(mhi, m0 + RROWS)) continue;   // none of this work-group's rows: uniform
#endif
    const uint s = g ? s1 : s0;
    const uint end = pos + mhi;
    const uint first = key_lo(pos + mlo);   // the group's lowest visible key
#ifdef KV_PAGED
    __global const uint* restrict row_pages = pages;
#endif
#endif
    const uint bstart = base + blk * s;
    if (bstart >= end) continue;
    const uint bend = min(bstart + s, end);
    const uint last = end - 1;
    const uint nwaves = (bend - bstart + WAVE_P - 1) / WAVE_P;

    KV8_VDECL
    KREG_T kreg[PPS][PER_LANE], vreg[WAVE_P];
#ifdef KV_PAGED
    // A wave's cache rows: its positions plus its page's delta (uint, wrapping); lastr the page's last readable row.
    uint pgv = bstart / KV_PAGED;
    uint delta = row_pages[pgv] * KV_PAGED - pgv * KV_PAGED;
    uint lastr = min(last, pgv * KV_PAGED + KV_PAGED - 1u) + delta;
    for (uint pp = 0; pp < PPS; ++pp) {
      const uint p = bstart + sgid + NSG * pp;
      load_k(kv_k, KV8_ARG(k_scale) p + delta, j, p <= last && p >= first, kreg[pp]);
    }
    load_v(kv_v, KV8_VARG(v_scale) bstart + delta, j, sgid, 0u, lastr, vreg);
#else
    for (uint pp = 0; pp < PPS; ++pp) {
      const uint p = bstart + sgid + NSG * pp;
      load_k(kv_k, KV8_ARG(k_scale) p, j, p <= last && p >= first, kreg[pp]);
    }
    load_v(kv_v, KV8_VARG(v_scale) bstart, j, sgid, first, last, vreg);
#endif
#if ATTN_SPLIT == 2
    PIPE_SCORES(wc & 1u)
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    for (uint w = 0; w < nwaves; ++w, ++wc) {
      const uint p0 = bstart + w * WAVE_P;
      const uint buf = wc & 1u;
#if ATTN_SPLIT == 2
      // this wave's weights by each pair's owner, from the scores written before the last barrier
#pragma unroll
      for (uint i = 0; i < OPR; ++i) {
        const uint pr = sgid + NSG * i;
        if (pr >= LPR) break;                 // uniform within the sub-group
        const uint m = PAIR_M(pr);
        if (m < mlo || m >= mhi) continue;    // uniform
        const float mxp = omx[i];
#ifdef BATCH_ROWS
        const uint bound = RP(m), lo = key_lo(bound);
#else
        const uint bound = pos + m, lo = key_lo(bound);
#endif
        const uint p = p0 + lane;
#if REL_BIAS
        const uint distance = bound - p;      // past the bound: wraps, beyond the extent
        float bias = 0.0f;
        if (p0 <= bound && bound - p0 < REL_BIAS + WAVE_P - 1u) {   // uniform: a key of the wave within the extent
          const uint dt = min(distance, REL_BIAS - 1u);
#pragma unroll
          for (uint d = 0; d < REL_DIM; ++d)
            bias = fma(intel_sub_group_shuffle(rq[i], d), relative_table[d * REL_BIAS + dt], bias);
        }
        float mine = sc_p[buf][lane][pr] * SSCALE;
        if (distance < REL_BIAS) mine += bias;
        if (!(p <= bound && p >= lo)) mine = -INFINITY;
#else
        const float mine = (p <= bound && p >= lo) ? sc_p[buf][lane][pr] * SSCALE : -INFINITY;
#endif
        const float nmx = fmax(mxp, sub_group_reduce_max(mine));
        float resc, wl;
        if (nmx > -INFINITY) {
          resc = exp(mxp - nmx);
          wl = exp(mine - nmx);
        } else {
          resc = 1.0f;
          wl = 0.0f;
        }
        float ssum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) ssum += intel_sub_group_shuffle(wl, s2);   // ascending s
        intel_sub_group_block_write2(swr[buf][pr], (uint2)(as_uint(wl), as_uint(resc)));
        if (nmx > -INFINITY) {
          osm[i] = fma(osm[i], resc, ssum);
          omx[i] = nmx;
        }
      }
      // the next wave's K and its scores, before the barrier
      if (w + 1 < nwaves) {
#ifdef KV_PAGED
        const uint q0 = p0 + WAVE_P;
        if (q0 / KV_PAGED != pgv) {   // uniform: the next wave starts a page
          pgv = q0 / KV_PAGED;
          delta = row_pages[pgv] * KV_PAGED - pgv * KV_PAGED;
          lastr = min(last, pgv * KV_PAGED + KV_PAGED - 1u) + delta;
        }
        for (uint pp = 0; pp < PPS; ++pp) {
          const uint p = q0 + sgid + NSG * pp;
          load_k(kv_k, KV8_ARG(k_scale) p + delta, j, p <= last && p >= first, kreg[pp]);
        }
#else
        for (uint pp = 0; pp < PPS; ++pp) {
          const uint p = p0 + WAVE_P + sgid + NSG * pp;
          load_k(kv_k, KV8_ARG(k_scale) p, j, p <= last && p >= first, kreg[pp]);
        }
#endif
        PIPE_SCORES(buf ^ 1u)
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (uint pr = 0; pr < LPR; ++pr) {
        const uint m = PAIR_M(pr);
        if (m < mlo || m >= mhi) continue;    // uniform
        const uint2 wr = intel_sub_group_block_read2((__local const uint*)swr[buf][pr]);
        const float wl = as_float(wr.s0);     // lane s: the weight of position p0 + s
        float tsum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2)   // ascending s
          tsum = fma(intel_sub_group_shuffle(wl, s2), KVAL(vreg[s2]), tsum);
        acc[pr] = fma(acc[pr], as_float(wr.s1), tsum);
      }
      if (w + 1 < nwaves) {   // the next wave's V, once this wave's is used (its page is the K's above)
#ifdef KV_PAGED
        load_v(kv_v, KV8_VARG(v_scale) p0 + WAVE_P + delta, j, sgid, 0u, lastr, vreg);
#else
        load_v(kv_v, KV8_VARG(v_scale) p0 + WAVE_P, j, sgid, first, last, vreg);
#endif
      }
#else
#pragma unroll
      for (uint pr = 0; pr < LPR; ++pr) {
        const uint m = PAIR_M(pr);
        if (m < mlo || m >= mhi) continue;    // uniform
        const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[pr * HD]);
        float qv[PER_LANE];
        qv[0] = as_float(qa.s0); qv[1] = as_float(qa.s1); qv[2] = as_float(qa.s2);
        qv[3] = as_float(qa.s3); qv[4] = as_float(qa.s4); qv[5] = as_float(qa.s5);
        qv[6] = as_float(qa.s6); qv[7] = as_float(qa.s7);
        for (uint pp = 0; pp < PPS; ++pp) {
          float a = 0.0f;
          for (uint t = 0; t < PER_LANE; ++t) a = fma(qv[t], KVAL(kreg[pp][t]), a);
          for (uint stride = SG / 2; stride > 0; stride >>= 1)
            a += intel_sub_group_shuffle_down(a, a, stride);
          if (lane == 0) sc_x[buf][pr][sgid + NSG * pp] = a;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#if ATTN_SPLIT
      for (uint pr = sgid; pr < LPR; pr += NSG) {   // the pair's owner sub-group
        const uint m = PAIR_M(pr);
        if (m < mlo || m >= mhi) continue;    // uniform
        const float mxp = smx[pr];
        #ifdef BATCH_ROWS
        const uint bound = RP(m), lo = key_lo(bound);
#else
        const uint bound = pos + m, lo = key_lo(bound);
#endif
        const uint p = p0 + lane;
#if REL_BIAS
        float mine = -INFINITY;
        if (p <= bound && p >= lo) {
          mine = sc_x[buf][pr][lane] * SSCALE;
          const uint distance = bound - p;
          if (distance < REL_BIAS) {
            const __global float* r = relative_q + ((size_t)ROW_ABS(m) * Q_HEADS + j * GQA + pr % GQA) * REL_DIM;
            float bias = 0.0f;
#pragma unroll
            for (uint d = 0; d < REL_DIM; ++d) bias = fma(r[d], relative_table[d * REL_BIAS + distance], bias);
            mine += bias;
          }
        }
#else
        const float mine = (p <= bound && p >= lo) ? sc_x[buf][pr][lane] * SSCALE : -INFINITY;
#endif
        const float nmx = fmax(mxp, sub_group_reduce_max(mine));
        float resc, wl;
        if (nmx > -INFINITY) {
          resc = exp(mxp - nmx);
          wl = exp(mine - nmx);
        } else {
          resc = 1.0f;
          wl = 0.0f;
        }
        float ssum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) ssum += intel_sub_group_shuffle(wl, s2);   // ascending s
        swl[pr][lane] = wl;
        if (lane == 0) {
          srs[pr] = resc;
          if (nmx > -INFINITY) {
            ssm[pr] = fma(ssm[pr], resc, ssum);
            smx[pr] = nmx;
          }
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
      for (uint pr = 0; pr < LPR; ++pr) {
        const uint m = PAIR_M(pr);
        if (m < mlo || m >= mhi) continue;    // uniform
        float tsum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) tsum = fma(swl[pr][s2], KVAL(vreg[s2]), tsum);   // ascending s
        acc[pr] = fma(acc[pr], srs[pr], tsum);
      }
#else
#pragma unroll
      for (uint pr = 0; pr < LPR; ++pr) {
        const uint m = PAIR_M(pr);
        if (m < mlo || m >= mhi) continue;    // uniform
        #ifdef BATCH_ROWS
        const uint bound = RP(m), lo = key_lo(bound);
#else
        const uint bound = pos + m, lo = key_lo(bound);
#endif
        const uint p = p0 + lane;
#if REL_BIAS
        float mine = -INFINITY;
        if (p <= bound && p >= lo) {
          mine = sc_x[buf][pr][lane] * SSCALE;
          const uint distance = bound - p;
          if (distance < REL_BIAS) {
            const __global float* r = relative_q + ((size_t)ROW_ABS(m) * Q_HEADS + j * GQA + pr % GQA) * REL_DIM;
            float bias = 0.0f;
#pragma unroll
            for (uint d = 0; d < REL_DIM; ++d) bias = fma(r[d], relative_table[d * REL_BIAS + distance], bias);
            mine += bias;
          }
        }
#else
        const float mine = (p <= bound && p >= lo) ? sc_x[buf][pr][lane] * SSCALE : -INFINITY;
#endif
        const float nmx = fmax(mx[pr], sub_group_reduce_max(mine));
        float resc, wl;
        if (nmx > -INFINITY) {
          resc = exp(mx[pr] - nmx);
          wl = exp(mine - nmx);
        } else {
          resc = 1.0f;
          wl = 0.0f;
        }
        float ssum = 0.0f, tsum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) {   // ascending s
          const float ws = intel_sub_group_shuffle(wl, s2);
          ssum += ws;
          tsum = fma(ws, KVAL(vreg[s2]), tsum);
        }
        if (nmx > -INFINITY) {
          sm[pr] = fma(sm[pr], resc, ssum);
          mx[pr] = nmx;
        }
        acc[pr] = fma(acc[pr], resc, tsum);
      }
#endif
      if (w + 1 < nwaves) {
#ifdef KV_PAGED
        const uint q0 = p0 + WAVE_P;
        if (q0 / KV_PAGED != pgv) {   // uniform: the next wave starts a page
          pgv = q0 / KV_PAGED;
          delta = row_pages[pgv] * KV_PAGED - pgv * KV_PAGED;
          lastr = min(last, pgv * KV_PAGED + KV_PAGED - 1u) + delta;
        }
        for (uint pp = 0; pp < PPS; ++pp) {
          const uint p = q0 + sgid + NSG * pp;
          load_k(kv_k, KV8_ARG(k_scale) p + delta, j, p <= last && p >= first, kreg[pp]);
        }
        load_v(kv_v, KV8_VARG(v_scale) q0 + delta, j, sgid, 0u, lastr, vreg);
#else
        for (uint pp = 0; pp < PPS; ++pp) {
          const uint p = p0 + WAVE_P + sgid + NSG * pp;
          load_k(kv_k, KV8_ARG(k_scale) p, j, p <= last && p >= first, kreg[pp]);
        }
        load_v(kv_v, KV8_VARG(v_scale) p0 + WAVE_P, j, sgid, first, last, vreg);
#endif
      }
#endif  // ATTN_SPLIT == 2
    }
#pragma unroll
    for (uint pr = 0; pr < LPR; ++pr) {
      const uint m = PAIR_M(pr), qhl = pr % GQA;
      if (m < mlo || m >= mhi) continue;
      __global float* restrict out = attn_part + (((size_t)(j * GQA + qhl) * TGT + blk) * M + ROW_ABS(m)) * PART;
      out[2 + lid] = acc[pr];
#if ATTN_SPLIT == 2
#elif ATTN_SPLIT
      if (lid == 0) { out[0] = smx[pr]; out[1] = ssm[pr]; }
#else
      if (lid == 0) { out[0] = mx[pr]; out[1] = sm[pr]; }
#endif
    }
#if ATTN_SPLIT == 2
#pragma unroll
    for (uint i = 0; i < OPR; ++i) {          // each pair's max and sum from its owner
      const uint pr = sgid + NSG * i;
      if (pr >= LPR) break;
      const uint m = PAIR_M(pr), qhl = pr % GQA;
      if (m < mlo || m >= mhi || lane != 0) continue;
      __global float* restrict out = attn_part + (((size_t)(j * GQA + qhl) * TGT + blk) * M + ROW_ABS(m)) * PART;
      out[0] = omx[i];
      out[1] = osm[i];
    }
#endif
  }
}

// kol_attn_reduce - grid (Q_HEADS, M), work-group 128, work-item d = dim d: row m's blocks merged
// ascending (a block that saw none of the row's keys - bmx -INF - is skipped), rne(acc / sm).
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void kol_attn_reduce(__global const uint* restrict ctrl, __global const float* restrict attn_part,
                              __global ushort* restrict attn_out
#if SINK_TOK
                              , __global const float* restrict sinks
#endif
#if GATE
                              , __global const float* restrict gate
#endif
#ifdef BATCH_ROWS
                              , __global const uint* restrict rows
#endif
#ifdef Q3_BATCH_SLOTS
                              , __global const uint* restrict slot_table
#endif
                              ) {
  const uint h = get_group_id(0);
#ifdef Q3_BATCH_SLOTS
  const uint bm = get_group_id(1);
  const uint m = 0;
#else
  const uint m = get_group_id(1);
#endif
  const uint d = get_local_id(0);
  __local float hmx[TGT], hsm[TGT];
#ifdef Q3_BATCH_SLOTS
  if (bm >= ctrl[CTRL_NACT]) return;
  const uint pos = slot_table[bm * 2 + 1];
  attn_part += (size_t)bm * Q_HEADS * TGT * PART;
  attn_out += (size_t)bm * Q_HEADS * HD;
#else
#ifndef BATCH_ROWS
  const uint pos = ctrl[CTRL_POS];
#endif
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;
#endif
#ifdef BATCH_ROWS
  // the row's position and its run's first (SLIDING: the run's blocks start at that row's window)
  const uint pm = rows[m * BROW_WORDS + BROW_POS], req = rows[m * BROW_WORDS + BROW_SLOT];
  uint f = m;
  while (f > 0 && rows[(f - 1) * BROW_WORDS + BROW_SLOT] == req) --f;
#if SLIDING
  uint nb = (pm - (key_lo(rows[f * BROW_WORDS + BROW_POS]) & ~63u)) / 64u + 1u;
#else
  uint nb = pm / v2_ppw(pm + 1) + 1;
#endif
#elif SLIDING
  uint nb = (pos + m - (key_lo(pos) & ~63u)) / 64u + 1u;
#else
  uint nb = (pos + m) / v2_ppw(pos + m + 1) + 1;
#endif
  if (nb > TGT) nb = TGT;
  for (uint b = d; b < nb; b += WG) {
    __global const float* restrict p = attn_part + (((size_t)h * TGT + b) * M + m) * PART;
    hmx[b] = p[0];
    hsm[b] = p[1];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if SINK_TOK
  float mx = sinks[(size_t)m * SINK_PITCH + h], sm = 1.0f, acc = 0.0f;
#else
  float mx = -INFINITY, sm = 0.0f, acc = 0.0f;
#endif
  for (uint b = 0; b < nb; ++b) {
    const float bmx = hmx[b], bsm = hsm[b];
    if (!(bmx > -INFINITY)) continue;   // a block below the row's window
    const float bacc = attn_part[(((size_t)h * TGT + b) * M + m) * PART + 2 + d];
    const float nmx = fmax(mx, bmx);
    const float a = exp(mx - nmx);
    const float bs = exp(bmx - nmx);
    sm = fma(sm, a, bsm * bs);
    acc = fma(acc, a, bacc * bs);
    mx = nmx;
  }
#if KV8 && GATE
  __local float rot[HD];
  const size_t out = (size_t)m * OUT_N + (size_t)h * HD + d;
  attn_out[out] = rne_bf16(kv8n_unrotate(acc / sm, d, rot) / (1.0f + exp(-gate[out])));
#elif GATE
  const size_t out = (size_t)m * OUT_N + (size_t)h * HD + d;
  attn_out[out] = rne_bf16((acc / sm) / (1.0f + exp(-gate[out])));
#else
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(acc / sm);
#endif
}
