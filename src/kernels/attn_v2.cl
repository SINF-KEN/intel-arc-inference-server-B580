// attn_v2.cl - the decode attention, v2: the pair
// `attn_decode_v2` + `attn_reduce_v2`. attn.cl's `attn_decode` + `attn_reduce` (v1) are its test reference;
// `attn_prep` (attn.cl) is shared: v2 reads v1's attn_q / attn_gate
// and KV caches, and writes the same attn_out.
//
//  1. **The stride is per ROW and a function of that row's key count alone.** Row m of
//     a step attends to L_m = pos + m + 1 positions and walks them in blocks of
//         ppw(L) = max(64, roundup64(ceil(L / TGT))),   TGT = 32
//     positions per work-group (at most TGT blocks for any L). Row m of any launch sees exactly the blocks, waves and orders of the M = 1
//     step at pos + m, so verify rows are bitwise the plain steps (tested by
//     tests/kernels/attn_v2_test.cc). ppw is a step function of L that moves every
//     2048 keys, so the rows of one launch (L spans <= 3) have at most two strides:
//     rows [0, msplit) at s0 and [msplit, n_active) at s1. A work-group runs the two
//     row groups one after the other (the second only when s1 != s0, i.e. for at most
//     three positions in 2048), each over its own positions.
//     No Control word and no cached value: the stride is recomputed from `pos` every
//     step, so a restored snapshot or a rewound pos needs nothing.
//  2. **The grid is (4 kv heads, TGT) and the partial table [24][TGT][M][258]**, not
//     MAXLEN / 64 blocks: no row needs more than TGT work-groups, so v2 has no
//     max_len-dependent code (one binary per M serves every max_len) and no idle grid.
//     The V 2D block read takes the surface height from `last + 1`, not MAXLEN, so a
//     wave's rows past the last written position read as zero and never past the cache.
//
// The wave: grid (4, TGT), work-group 256 = 16 sub-groups of 16,
// sub-group s owns position p0 + s of a 16-position wave. K by two sub-group block
// reads per row (lane l element t = dim l + 16 t - attn.cl's order), V by one 2D block
// read per sub-group per wave (16 positions x 16 dims, lane = dim). One K/V wave feeds
// all 6 x M (q head, row) pairs: the score dot in attn.cl's per-lane fma order and its
// pairwise tree (stride 8, 4, 2, 1) by shuffles, q read from SLM by block reads; ONE
// barrier per wave publishes the raw dots (double-buffered SLM by a wave counter that
// runs across the two row groups); lane s computes position s's weight and the weights
// are broadcast in ascending s for the sum and the V fma (attn.cl's orders).
// Scores use attn.cl's `exp` and 1/16 scale; the command lines' -DEXP2=0 is inert.
//
// Masking: row m's bound is pos + m. A position past it scores -INF, weight exactly 0,
// which adds +-0 to the sums - so a longer walk (the verify's group end) is neutral to
// row m, which is the bitwise claim above. Whole-wave-masked rows keep (mx, sm, acc).
//
//   attn_decode_v2(ctrl, attn_q, kv_k, kv_v, attn_part)   grid (4, TGT), WG 256
//   attn_reduce_v2(ctrl, attn_part, attn_gate, attn_out)  grid (24, M),  WG 256
//     attn_part  fp32 [24][TGT][M][258]  {mx, sm, acc[256]}
//     the rest as attn.cl's header.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#ifndef M
#define M 1
#endif
#ifndef CTRL_POS
#error "attn_v2: CTRL_POS must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef CTRL_NACT
#error "attn_v2: CTRL_NACT must be defined (src/kernels/CMakeLists.txt)"
#endif
#ifndef TGT
#error "attn_v2: TGT must be defined (src/kernels/CMakeLists.txt; runtime::DecodeScratch::kAttnV2Blocks)"
#endif

// another model's heads come in as -DFA_Q_HEADS / -DFA_KV_HEADS (the binary
// is `_Q<q>KV<kv>`, kernels::fa_suffix); unset, the five lines below are Qwen3.8's,
// token for token. At 16 / 2: GQA 8, so NPR = 8 x M (q, row) pairs per wave and
// 8 KB x M of SLM for qpack.
#ifndef FA_Q_HEADS
#define Q_HEADS 24
#define KV_HEADS 4
#define GQA 6
#define HD 256
#define OUT_N 6144
#else
#ifndef FA_KV_HEADS
#error "attn_v2: FA_Q_HEADS needs FA_KV_HEADS"
#endif
#define Q_HEADS FA_Q_HEADS
#define KV_HEADS FA_KV_HEADS
#define GQA (FA_Q_HEADS / FA_KV_HEADS)
#define HD 256
#define OUT_N (FA_Q_HEADS * HD)
#if FA_Q_HEADS % FA_KV_HEADS != 0
#error "attn_v2: q-heads must be a multiple of kv-heads"
#endif
#endif
#define WAVE_P 16
#define SG 16
#define PER_LANE 16
#define PART 258
#define WG 256
#define NPR (M * GQA)
#define SSCALE 0.0625f
#define EXPF(x) exp(x)

// M = 5..8: verify probe (B70_VERIFY_M8). qpack is 6 KB x M (48 KB at 8, under
// the 128 KB a work-group may hold) and mx / sm / acc hold 6 x M floats per lane; the rows
// of one launch still span at most two strides (ppw moves every 2048 keys).
// M = 16: built only for its attn_reduce_v2 - the 16-row verify list's attention is attn_verify_dpas.
// M = 32 / 64: REDUCE_ONLY - attn_reduce_v2 alone for the deep verify lists.
#if M < 1 || (M > 8 && M != 16 && !(defined(REDUCE_ONLY) && (M == 32 || M == 64)))
#error "attn_v2: M is 1..8 (16 for the wide verify list's reduce; 32 / 64 REDUCE_ONLY)"
#endif

// BATCH_ROWS (undefined on every existing command line): rows of DIFFERENT sequences. Both
// kernels take the row table `rows` (runtime::BatchRowTable, words BROW_*) as a last argument and row m's position
// and KV base come from it instead of Control::pos + m; attn_decode_v2's K / V arguments are the whole layer
// (`kv_k_all` / `kv_v_all`), a group reading its slot's keys at kv_base. The groups become the maximal runs of rows
// of ONE slot at ONE stride (a slot's rows are consecutive positions, so at most two strides a slot, as above): a
// work-group walks them one after the other, each over its own slot's keys and with its own wave loads - rows of
// different slots share no K / V wave (their attention costs add). Row m still sees exactly the
// blocks, waves and orders of the M = 1 step at its position over its slot's keys, so it is bitwise that step.
#ifdef BATCH_ROWS
#if !defined(BROW_WORDS) || !defined(BROW_POS) || !defined(BROW_KVB) || !defined(BROW_SLOT)
#error "attn_v2 BATCH_ROWS: the row table's BROW_* words must be defined (src/kernels/CMakeLists.txt)"
#endif
#endif

// KV_PAGED (the KV page in positions, runtime::kKvPage; undefined on every other command line):
// attn_decode_v2's kv_k / kv_v are the layer's whole cache and its last argument `pages` maps the KV pages - position
// p of the walk (with BATCH_ROWS: kv_base + p, the slot's first position in the table's positions) is cache row
// pages[p / KV_PAGED] x KV_PAGED + p % KV_PAGED. A wave's 16 positions are 16-aligned, so they never cross a page:
// the walk looks a page up when its next wave starts in another one (once per KV_PAGED keys) and loads the wave at its
// cache rows through the unmoved bases, the V surface ending at the page's last readable row. Every block, wave, value
// and order is the contiguous kernel's, so the partials are bitwise.
// TREE (undefined on every other command line): the reduce of the 16-row list over a draft tree (attn_verify_dpas.cl's
// TREE build): row m at depth d (src/kernels/tree_desc.h, in Control from word CTRL_TREE) reduces the blocks of a row
// at pos + d, the chain list's row of its path.
#ifdef TREE
#if M != 16 || !defined(REDUCE_ONLY) || defined(BATCH_ROWS) || !defined(CTRL_TREE)
#error "attn_v2 TREE: the 16-row REDUCE_ONLY build with CTRL_TREE"
#endif
#include "tree_desc.h"
#endif

#if defined(KV_PAGED) && (KV_PAGED % WAVE_P != 0)
#error "attn_v2 KV_PAGED: a page must hold whole waves"
#endif

#include "bf16.h"
inline float sigmoid_f32(float x) { return 1.0f / (1.0f + exp(-x)); }

// Positions per work-group for a row attending to `len` keys (header, change 1).
inline uint v2_ppw(uint len) {
  uint p = (len + TGT - 1) / TGT;
  p = (p + 63u) & ~63u;
  return max(64u, p);
}

// One K row's 16 elements for this lane: dim lane + 16 t, t ascending.
inline void load_k(__global const ushort* restrict kv_k, uint p, uint j, bool ok, ushort* kreg) {
  if (ok) {   // uniform within the sub-group: p is the sub-group's position
    __global const ushort* row = kv_k + ((size_t)p * KV_HEADS + j) * HD;
    const ushort8 a = intel_sub_group_block_read_us8(row);
    const ushort8 b = intel_sub_group_block_read_us8(row + 128);
    kreg[0] = a.s0; kreg[1] = a.s1; kreg[2] = a.s2; kreg[3] = a.s3;
    kreg[4] = a.s4; kreg[5] = a.s5; kreg[6] = a.s6; kreg[7] = a.s7;
    kreg[8] = b.s0; kreg[9] = b.s1; kreg[10] = b.s2; kreg[11] = b.s3;
    kreg[12] = b.s4; kreg[13] = b.s5; kreg[14] = b.s6; kreg[15] = b.s7;
  } else {
    for (uint t = 0; t < PER_LANE; ++t) kreg[t] = (ushort)0;
  }
}

// The wave's 16 V values of dim `lid`, position p0 + s at register s; past `last` 0.
inline void load_v(__global const ushort* restrict kv_v, uint p0, uint j, uint sgid, uint last,
                   ushort* vreg) {
  ushort vb[WAVE_P];
  intel_sub_group_2d_block_read_16b_16r16x1c((__global void*)(kv_v + (size_t)j * HD), HD * 2,
                                             last + 1, KV_HEADS * HD * 2,
                                             (int2)((int)(SG * sgid), (int)p0), vb);
  for (uint s = 0; s < WAVE_P; ++s) vreg[s] = p0 + s <= last ? vb[s] : (ushort)0;
}

#ifndef REDUCE_ONLY   // the 32- / 64-row lists build the reduce alone (their attention is attn_verify_dpas)
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void attn_decode_v2(__global const uint* restrict ctrl,
                             __global const float* restrict attn_q,
#ifndef BATCH_ROWS
                             __global const ushort* restrict kv_k,
                             __global const ushort* restrict kv_v,
#else
                             __global const ushort* restrict kv_k_all,
                             __global const ushort* restrict kv_v_all,
#endif
                             __global float* restrict attn_part
#ifdef BATCH_ROWS
                             , __global const uint* restrict rows
#endif
#ifdef KV_PAGED
                             , __global const uint* restrict pages
#endif
                             ) {
  const uint j = get_group_id(0);
  const uint blk = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;
  const uint lane = lid % SG;

#ifndef BATCH_ROWS
  const uint pos = ctrl[CTRL_POS];
#endif
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (n_act == 0) return;

#ifndef BATCH_ROWS
  // The (at most two) row groups: rows [0, msplit) at s0, [msplit, n_act) at s1.
  const uint s0 = v2_ppw(pos + 1);
  const uint s1 = v2_ppw(pos + n_act);
  uint msplit = 1;
  while (msplit < n_act && v2_ppw(pos + msplit + 1) == s0) ++msplit;
  // Uniform early-out: this block holds no position of either group.
  const bool live0 = blk * s0 < pos + msplit;
  const bool live1 = msplit < n_act && blk * s1 < pos + n_act;
  if (!live0 && !live1) return;
#ifdef KV_PAGED
  // The first group's first page, read before q is staged so its latency hides behind that (the walk's first loads
  // need it); a block past the sequence reads no entry.
  const uint pg0v = blk * s0 / KV_PAGED;
  const uint pg0p = live0 ? pages[pg0v] : 0u;
#endif
#else
  // The rows' positions, slots and KV bases; the block is live for a row when it starts at or before the row's
  // position at the row's stride (a group is live iff its last row is).
  // rp is read at constant rows only (the unrolled loops); a row picked at run time (the groups' mlo / mhi) reads the
  // table itself - a register array indexed at run time sits in private memory (576-1536 B a thread at M = 3..8).
#define ROWW(m, w) rows[(m) * BROW_WORDS + (w)]
  uint rp[M];
  bool live = false;
  for (uint m = 0; m < M; ++m) {
    rp[m] = m < n_act ? ROWW(m, BROW_POS) : 0u;
    if (m < n_act && blk * v2_ppw(rp[m] + 1) <= rp[m]) live = true;
  }
  if (!live) return;
#endif

  __local float qpack[NPR * HD];              // [m][qhl][256], 6 KB x M
  __local float sc_x[2][NPR][WAVE_P];         // the wave's raw dots, double buffered
  for (uint i = lid; i < NPR * HD; i += WG) {
    const uint pr = i / HD, d = i % HD;       // pr = m * GQA + qhl
    const uint m = pr / GQA, qhl = pr % GQA;
    qpack[i] = m < n_act ? attn_q[((size_t)m * Q_HEADS + j * GQA + qhl) * HD + d] : 0.0f;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float mx[NPR], sm[NPR], acc[NPR];
  for (uint q = 0; q < NPR; ++q) { mx[q] = -INFINITY; sm[q] = 0.0f; acc[q] = 0.0f; }
  uint wc = 0;                                // waves run by this work-group: the sc_x buffer

#ifndef BATCH_ROWS
  for (uint g = 0; g < 2; ++g) {
    const uint mlo = g ? msplit : 0u, mhi = g ? n_act : msplit;
    if (mlo >= mhi) continue;                 // uniform
    const uint s = g ? s1 : s0;
    const uint end = pos + mhi;               // positions [0, end) are this group's keys
#else
  for (uint mlo = 0, mhi = 0; mlo < n_act; mlo = mhi) {
    // The group: rows of mlo's slot at mlo's stride (header, BATCH_ROWS); its keys are its slot's [0, end).
    const uint s = v2_ppw(ROWW(mlo, BROW_POS) + 1);
    mhi = mlo + 1;
    while (mhi < n_act && ROWW(mhi, BROW_SLOT) == ROWW(mlo, BROW_SLOT) && v2_ppw(ROWW(mhi, BROW_POS) + 1) == s) ++mhi;
    const uint end = ROWW(mhi - 1, BROW_POS) + 1;
#ifndef KV_PAGED
    __global const ushort* restrict kv_k = kv_k_all + (size_t)ROWW(mlo, BROW_KVB) * KV_HEADS * HD;
    __global const ushort* restrict kv_v = kv_v_all + (size_t)ROWW(mlo, BROW_KVB) * KV_HEADS * HD;
#else
    __global const ushort* restrict kv_k = kv_k_all;
    __global const ushort* restrict kv_v = kv_v_all;
    const uint pgo = ROWW(mlo, BROW_KVB) / KV_PAGED;   // the slot's first page in the table
#endif
#endif
    const uint bstart = blk * s;
    if (bstart >= end) continue;              // uniform
    const uint bend = min(bstart + s, end);
    const uint last = end - 1;
    const uint nwaves = (bend - bstart + WAVE_P - 1) / WAVE_P;

    ushort kreg[PER_LANE], vreg[WAVE_P];
#ifndef KV_PAGED
    load_k(kv_k, bstart + sgid, j, bstart + sgid <= last, kreg);
    load_v(kv_v, bstart, j, sgid, last, vreg);
#else
#ifndef BATCH_ROWS
    const uint pgo = 0;
#endif
    // The loads take cache rows: a wave's positions plus its page's delta (the page's first cache row less its first
    // position; uint arithmetic, wrapping), through the unmoved bases; lastr the page's last readable cache row.
    uint pgv = bstart / KV_PAGED;
#ifndef BATCH_ROWS
    uint delta = (live0 && pgv == pg0v ? pg0p : pages[pgv]) * KV_PAGED - pgv * KV_PAGED;
#else
    uint delta = pages[pgo + pgv] * KV_PAGED - pgv * KV_PAGED;
#endif
    uint lastr = min(last, pgv * KV_PAGED + KV_PAGED - 1u) + delta;
    load_k(kv_k, bstart + sgid + delta, j, bstart + sgid <= last, kreg);
    load_v(kv_v, bstart + delta, j, sgid, lastr, vreg);
#endif
    for (uint w = 0; w < nwaves; ++w, ++wc) {
      const uint p0 = bstart + w * WAVE_P;
      const uint buf = wc & 1u;
      // Scores: sub-group sgid owns position p0 + sgid; attn.cl's per-lane fma order,
      // then its pairwise tree by shuffles; lane 0 holds the dot.
#pragma unroll
      for (uint pr = 0; pr < NPR; ++pr) {
        const uint m = pr / GQA;
        if (m < mlo || m >= mhi) continue;    // uniform
        float qv[PER_LANE];
        const uint8 qa = intel_sub_group_block_read8((__local const uint*)&qpack[pr * HD]);
        const uint8 qb = intel_sub_group_block_read8((__local const uint*)&qpack[pr * HD + 128]);
        qv[0] = as_float(qa.s0); qv[1] = as_float(qa.s1); qv[2] = as_float(qa.s2);
        qv[3] = as_float(qa.s3); qv[4] = as_float(qa.s4); qv[5] = as_float(qa.s5);
        qv[6] = as_float(qa.s6); qv[7] = as_float(qa.s7);
        qv[8] = as_float(qb.s0); qv[9] = as_float(qb.s1); qv[10] = as_float(qb.s2);
        qv[11] = as_float(qb.s3); qv[12] = as_float(qb.s4); qv[13] = as_float(qb.s5);
        qv[14] = as_float(qb.s6); qv[15] = as_float(qb.s7);
        float a = 0.0f;
        for (uint t = 0; t < PER_LANE; ++t) a = fma(qv[t], bf16f(kreg[t]), a);
        for (uint stride = SG / 2; stride > 0; stride >>= 1)
          a += intel_sub_group_shuffle_down(a, a, stride);
        if (lane == 0) sc_x[buf][pr][sgid] = a;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      // The online update, per row: lane s owns position p0 + s.
#pragma unroll
      for (uint pr = 0; pr < NPR; ++pr) {
        const uint m = pr / GQA;
        if (m < mlo || m >= mhi) continue;    // uniform
#ifndef BATCH_ROWS
        const uint bound = pos + m;
#else
        const uint bound = rp[m];
#endif
        const float mine = p0 + lane <= bound ? sc_x[buf][pr][lane] * SSCALE : -INFINITY;
        const float nmx = fmax(mx[pr], sub_group_reduce_max(mine));   // max: exact in any order
        float resc, wl;
        if (nmx > -INFINITY) {
          resc = EXPF(mx[pr] - nmx);
          wl = EXPF(mine - nmx);
        } else {
          resc = 1.0f;
          wl = 0.0f;
        }
        float ssum = 0.0f, tsum = 0.0f;
        for (uint s2 = 0; s2 < WAVE_P; ++s2) {   // ascending s, as attn.cl
          const float ws = intel_sub_group_shuffle(wl, s2);
          ssum += ws;
          tsum = fma(ws, bf16f(vreg[s2]), tsum);
        }
        if (nmx > -INFINITY) {
          sm[pr] = fma(sm[pr], resc, ssum);
          mx[pr] = nmx;
        }
        acc[pr] = fma(acc[pr], resc, tsum);
      }
      if (w + 1 < nwaves) {
#ifndef KV_PAGED
        load_k(kv_k, p0 + WAVE_P + sgid, j, p0 + WAVE_P + sgid <= last, kreg);
        load_v(kv_v, p0 + WAVE_P, j, sgid, last, vreg);
#else
        const uint q0 = p0 + WAVE_P;
        if (q0 / KV_PAGED != pgv) {           // uniform: the next wave starts a page
          pgv = q0 / KV_PAGED;
          delta = pages[pgo + pgv] * KV_PAGED - pgv * KV_PAGED;
          lastr = min(last, pgv * KV_PAGED + KV_PAGED - 1u) + delta;
        }
        load_k(kv_k, q0 + sgid + delta, j, q0 + sgid <= last, kreg);
        load_v(kv_v, q0 + delta, j, sgid, lastr, vreg);
#endif
      }
    }
#pragma unroll
    for (uint pr = 0; pr < NPR; ++pr) {
      const uint m = pr / GQA, qhl = pr % GQA;
      if (m < mlo || m >= mhi) continue;
      __global float* restrict out =
          attn_part + (((size_t)(j * GQA + qhl) * TGT + blk) * M + m) * PART;
      out[2 + lid] = acc[pr];
      if (lid == 0) { out[0] = mx[pr]; out[1] = sm[pr]; }
    }
  }
}
#endif

// attn_reduce_v2 - grid (24 q heads, M), work-group 256, work-item d = dim d: attn.cl's
// attn_reduce over row m's nb = (pos + m) / ppw(pos + m + 1) + 1 <= TGT partials,
// ascending, merged as the decode kernel's EXPF.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void attn_reduce_v2(__global const uint* restrict ctrl,
                             __global const float* restrict attn_part,
                             __global const float* restrict attn_gate,
                             __global ushort* restrict attn_out
#ifdef BATCH_ROWS
                             , __global const uint* restrict rows
#endif
                             ) {
  const uint h = get_group_id(0);
  const uint m = get_group_id(1);
  const uint d = get_local_id(0);
  __local float hmx[TGT], hsm[TGT];
#ifndef BATCH_ROWS
  const uint pos = ctrl[CTRL_POS];
#endif
  uint n_act = ctrl[CTRL_NACT];
  if (n_act > M) n_act = M;
  if (m >= n_act) return;                    // uniform
#ifdef TREE
  const uint pm = pos + ((__global const uchar*)(ctrl + CTRL_TREE))[TREE_DEPTH + m];   // the row's key index (header)
  uint nb = pm / v2_ppw(pm + 1) + 1;
#elif !defined(BATCH_ROWS)
  uint nb = (pos + m) / v2_ppw(pos + m + 1) + 1;
#else
  const uint pm = rows[m * BROW_WORDS + BROW_POS];   // the row's position (header, BATCH_ROWS)
  uint nb = pm / v2_ppw(pm + 1) + 1;
#endif
  if (nb > TGT) nb = TGT;                    // never taken (header); an overrun guard
  for (uint b = d; b < nb; b += WG) {
    __global const float* restrict p = attn_part + (((size_t)h * TGT + b) * M + m) * PART;
    hmx[b] = p[0];
    hsm[b] = p[1];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float mx = -INFINITY, sm = 0.0f, acc = 0.0f;
  for (uint b = 0; b < nb; ++b) {            // ascending block order
    const float bmx = hmx[b], bsm = hsm[b];
    const float bacc = attn_part[(((size_t)h * TGT + b) * M + m) * PART + 2 + d];
    const float nmx = fmax(mx, bmx);         // finite: block b starts at or before pos + m
    const float a = EXPF(mx - nmx);          // mx = -INF on the first block -> 0
    const float bs = EXPF(bmx - nmx);
    sm = fma(sm, a, bsm * bs);
    acc = fma(acc, a, bacc * bs);
    mx = nmx;
  }
  const float o = acc / sm;
  const float g = attn_gate[((size_t)m * Q_HEADS + h) * HD + d];
  attn_out[(size_t)m * OUT_N + (size_t)h * HD + d] = rne_bf16(bf16f(rne_bf16(o)) * sigmoid_f32(g));
}
