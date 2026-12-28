// df_select.cl - DFlash 2's candidate selector walk, or DFlash v1's per-row pick,
// over df_topk's candidates - one work-group, K sequential rows. Twin: tests/kernels/dflash_ref.h edge_scores() /
// choose(); the semantics are dflash_ref.py's score_edges / selector_walk (vLLM dflash2/speculator.py).
//
//   df_select  grid (1), WG TOPK·QS (256): for j = 0 .. K-1 (K = dctl.k):
//     prev  = j == 0 ? the anchor (ctrl.cur_token[0]) : the id chosen at row j - 1        (a real id, never an index)
//     V2:   S[c] = unary[j][c] + Σ_q (Σ_{r in slice q} (pred[prev][r] · hid[j + 1][r]) · succ[cand[j][c]][r]),
//           lane (c, q) = (lid / QS, lid % QS) sums its RANK / QS slice ascending, then lane c adds the QS slices
//           ascending; V1: S[c] = unary[j][c]
//     pick  T = dctl.temperature: T == 0 -> argmax (ties: the lower c; NaN never wins); else Gumbel-argmax of
//           S[c] / T - log(-log1p(-u)), u = murmur3(seed, p + j + 2^30, cand id) (vLLM gumbel.py's keying: the same
//           (seed, position, token) always draws the same uniform; the salt keeps draft noise off the target's)
//     write the readback (`out`, runtime/dflash/dflash_control.h's DFlashDraftOut words): ids[j], chosen[j], the
//           row's candidates, unary and realized scores S; and ctrl.cur_token[1 + j] = the id - the verify list's
//           draft rows (Engine::verify reads cur_token[1..k]).
//
// hid is the selector's hidden_projection over the block's rows, [M][RANK]: row j + 1 is mask row j's.
// SEL_CAP: S[c] = SEL_CAP · tanh((unary[j][c] + Σ) / SEL_CAP) - selector_softcap_mode after_correction,
// the unary logits uncapped (df_topk_stage2's softcap 0); without it S[c] as above.
//
// The walk's chain a row is the predecessor's codebook row and the pick: every row's candidates and unary are staged
// in SLM before the walk, (V2) successor rows stream per step with next-row successor and predecessor prefetches,
// and the pick runs on sub-group 0 (lane c = candidate c: the scores, the Gumbel terms and the readback's
// words at once, the argmax by sub-group reductions). The same products, sums and picks as one lane walking c
// ascending: bitwise (tests/kernels/dflash_head_kernels_test.cc --bench compares the outputs with another build's).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF

#ifndef TOPK
#define TOPK 16
#endif
#ifndef QS
#define QS 16
#endif
#ifndef MAXR
#define MAXR 8
#endif
#ifndef V2
#define V2 1
#endif
#define WG (TOPK * QS)
#define NO_IDX 0x7FFFFFFFu
#define SALT 1073741824u
// DFlashDraftOut's words (runtime/dflash/dflash_control.h static_asserts the same numbers).
#define OUT_K 0
#define OUT_ANCHOR 1
#define OUT_POS 2
#define OUT_IDS 4
#define OUT_CHOSEN (OUT_IDS + MAXR)
#define OUT_CAND (OUT_CHOSEN + MAXR)
#define OUT_UNARY (OUT_CAND + MAXR * TOPK)
#define OUT_SCORES (OUT_UNARY + MAXR * TOPK)
#if MAXR > 8 && !defined(DSPINE)
#if MAXR > 16 || !defined(CTRL_CUR8)
#error "V2 MAXR > 8 requires MAXR <= 16 and CTRL_CUR8"
#endif
#undef OUT_CHOSEN
#undef OUT_CAND
#undef OUT_UNARY
#undef OUT_SCORES
#define OUT_CHOSEN (OUT_IDS + 8)
#define OUT_CAND (OUT_CHOSEN + 8)
#define OUT_UNARY (OUT_CAND + 8 * TOPK)
#define OUT_SCORES (OUT_UNARY + 8 * TOPK)
#define OUT_X (OUT_SCORES + 8 * TOPK)
#define OUT_XIDS OUT_X
#define OUT_XCHOSEN (OUT_X + 8)
#define OUT_XCAND (OUT_X + 16)
#define OUT_XUNARY (OUT_XCAND + 8 * TOPK)
#define OUT_XSCORES (OUT_XUNARY + 8 * TOPK)
#define V2_ROW_AT(lo, hi, j, w) ((j) < 8 ? (lo) + (j) * (w) : (hi) + ((j) - 8) * (w))
#endif
#if TOPK != 16 || QS != 16
#error "a candidate's QS lanes and the TOPK picking lanes are each one 16-lane sub-group"
#endif
#if V2 && ((RANK % QS) != 0 || !defined(VROWS))
#error "V2 needs VROWS (the codebooks' rows) and RANK a multiple of QS"
#endif

#ifndef FOLD_HID
#define FOLD_HID 16
#endif

inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

inline uint rotl32(uint v, uint s) { return (v << s) | (v >> (32u - s)); }
inline uint mm_mix(uint h, uint key) {
  key *= 0xCC9E2D51u;
  key = rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}
inline float murmur3_uniform(uint seed_lo, uint seed_hi, uint pos, uint key) {
  uint h = 0;
  h = mm_mix(h, seed_lo);
  h = mm_mix(h, seed_hi);
  h = mm_mix(h, pos);
  h = mm_mix(h, key);
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return (float)(h >> 16) * 0x1p-16f + ((float)(h & 0xFFFFu) + 0.5f) * 0x1p-32f;
}

#ifndef DSPINE
// SEQS (the batched draft): grid (blocks) - block z of the row table (df_prep.cl's `seqs`) walks its own
// rows: its anchor, pos, K, temperature and seed from the table, its candidates at head rows row0 + j (hid row
// row0 + j + 1), its drafts into its slot's Control (ctrl<z>) and readback (out<z>). ROWS: the
// table's and the selector projection's rows (32: four blocks of up to MAXR, SEQS 4; 64: eight, SEQS 8), MAXR's by default.
#ifndef ROWS
#define ROWS MAXR
#endif
#ifdef SEQS
#define SQ(z, f) seqs[ROWS + 8 * (z) + (f)]
#define RJ(j) (row0 + (j))
#else
#define RJ(j) (j)
#endif
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(QS)))
#ifdef SEQS
__kernel void df_select(__global const uint* restrict seqs, __global uint* restrict ctrl0, __global uint* restrict ctrl1,
                        __global uint* restrict ctrl2, __global uint* restrict ctrl3,
#if SEQS == 8
                        __global uint* restrict ctrl4, __global uint* restrict ctrl5, __global uint* restrict ctrl6,
                        __global uint* restrict ctrl7,
#endif
                        __global const uint* restrict cand, __global const float* restrict unary,
                        __global const float* restrict hid, __global const ushort* restrict pred,
                        __global const ushort* restrict succ, __global uint* restrict out0, __global uint* restrict out1,
                        __global uint* restrict out2, __global uint* restrict out3
#if SEQS == 8
                        , __global uint* restrict out4, __global uint* restrict out5, __global uint* restrict out6,
                        __global uint* restrict out7
#endif
                        ) {
#else
__kernel void df_select(__global uint* restrict ctrl, __global const uint* restrict dctl,
                        __global const uint* restrict cand, __global const float* restrict unary,
                        __global const float* restrict hid, __global const ushort* restrict pred,
                        __global const ushort* restrict succ, __global uint* restrict out) {
#endif
#ifdef FOLD   // the int4 selector projection's split-K slices, folded once a row for every candidate
  __local float folded[RANK];
#endif
  __local float part[TOPK * (QS + 1)];
  __local uint cand_l[(MAXR - 1) * TOPK];
  __local float unary_l[(MAXR - 1) * TOPK];
  __local uint prev_l;
  const uint lid = get_local_id(0);
#ifdef SEQS
  const uint z = get_group_id(0), row0 = SQ(z, 0);
  if (SQ(z, 1) == 0) return;   // the slot drafts nothing this step (uniform: the whole group returns)
#if SEQS == 8
  __global uint* restrict ctrl = z < 4 ? (z == 0 ? ctrl0 : z == 1 ? ctrl1 : z == 2 ? ctrl2 : ctrl3)
                                       : (z == 4 ? ctrl4 : z == 5 ? ctrl5 : z == 6 ? ctrl6 : ctrl7);
  __global uint* restrict out = z < 4 ? (z == 0 ? out0 : z == 1 ? out1 : z == 2 ? out2 : out3)
                                      : (z == 4 ? out4 : z == 5 ? out5 : z == 6 ? out6 : out7);
#else
  __global uint* restrict ctrl = z == 0 ? ctrl0 : z == 1 ? ctrl1 : z == 2 ? ctrl2 : ctrl3;
  __global uint* restrict out = z == 0 ? out0 : z == 1 ? out1 : z == 2 ? out2 : out3;
#endif
  const uint p = SQ(z, 2), anchor = SQ(z, 4);
  uint K = SQ(z, 3);
  if (K > ROWS - 1 - row0) K = ROWS - 1 - row0;
#if ROWS != MAXR
  if (K > MAXR - 1) K = MAXR - 1;
#endif
  const float T = as_float(SQ(z, 5));
  const uint seed_lo = SQ(z, 6), seed_hi = SQ(z, 7);
#else
  const uint p = ctrl[CTRL_POS], anchor = ctrl[CTRL_CUR];
  uint K = dctl[DCTL_K];
  if (K > MAXR - 1) K = MAXR - 1;
  const float T = as_float(dctl[DCTL_TEMP]);
  const uint seed_lo = dctl[DCTL_SEED_LO], seed_hi = dctl[DCTL_SEED_HI];
#endif
#if !V2
  // v1 samples over its whole head, which this readback cannot carry: at T != 0 (an engine bug past the host's
  // runtime::dflash::set_draft_params) draft nothing - k 0, Control untouched - rather than greedy drafts that a
  // sampled acceptance would read with the wrong q.
  if (T != 0.0f) K = 0;
#endif
  if (lid == 0) {
    prev_l = anchor;
    out[OUT_K] = K;
    out[OUT_ANCHOR] = anchor;
    out[OUT_POS] = p;
  }
  // Stage each row's candidates and unary logits in SLM (avoiding private register arrays that spill on Xe2),
  // and stream successor rows per step with next-row prefetch.
  const uint c = lid / QS, q = lid % QS;
  const uint total_c = K * TOPK;
  for (uint idx = lid; idx < total_c; idx += WG) {
    const uint row = idx / TOPK, col = idx % TOPK;
    cand_l[idx] = cand[(size_t)RJ(row) * TOPK + col];
    unary_l[idx] = unary[(size_t)RJ(row) * TOPK + col];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if V2
#define PER (RANK / QS)
  if (K > 0) {
    const uint id0 = cand_l[c];
    if (id0 < VROWS) prefetch(succ + (size_t)id0 * RANK + q * PER, PER);
    if (c == 0 && anchor < VROWS) prefetch(pred + (size_t)anchor * RANK + q * PER, PER);
  }
#endif
  for (uint j = 0; j < MAXR - 1; ++j) {
    if (j >= K) break;   // uniform
    const uint prev = prev_l;
#if V2
    const uint cid = cand_l[j * TOPK + c];
    if (j + 1 < K) {
      const uint next_cid = cand_l[(j + 1) * TOPK + c];
      if (next_cid < VROWS) prefetch(succ + (size_t)next_cid * RANK + q * PER, PER);
      if (cid < VROWS) prefetch(pred + (size_t)cid * RANK + q * PER, PER);
    }
#ifdef FOLD
    for (uint r = lid; r < RANK; r += WG) {
      float a = 0.0f;
      for (uint s = 0; s < FOLD_HID; ++s) a = a + hid[((size_t)s * ROWS + RJ(j) + 1) * RANK + r];
      folded[r] = a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    {
#ifdef FOLD
      __local const float* hr = folded;
#else
      __global const float* hr = hid + (size_t)(RJ(j) + 1) * RANK;
#endif
      float a = 0.0f;
#if MAXR > 8
      if (prev < VROWS && cid < VROWS)
#pragma unroll
        for (uint k = 0; k < PER; ++k) {
          const uint r = q * PER + k;
          const float P = bf16f(pred[(size_t)prev * RANK + r]) * hr[r];
          a = a + P * bf16f(succ[(size_t)cid * RANK + r]);
        }
#else
      if (prev < VROWS)   // an engine bug (an id past the codebooks) scores 0, never reads past them
        for (uint k = 0; k < PER; ++k) {
          const uint r = q * PER + k;
          const float P = bf16f(pred[(size_t)prev * RANK + r]) * hr[r];
          const ushort sv_k = cid >= VROWS ? (ushort)0 : succ[(size_t)cid * RANK + r];
          a = a + P * bf16f(sv_k);
        }
#endif
      part[c * (QS + 1) + q] = a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif
    if (lid < TOPK) {   // sub-group 0, lane lid = candidate lid
      const uint pc_j = cand_l[j * TOPK + lid];
      const float pu_j = unary_l[j * TOPK + lid];
#if V2
      float t = 0.0f;
      for (uint w = 0; w < QS; ++w) t = t + part[lid * (QS + 1) + w];
#ifdef SEL_CAP   // the softcap after the correction (Inkling's drafter; its unary arrives raw)
      const float sc = SEL_CAP * tanh((pu_j + t) / SEL_CAP);
#else
      const float sc = pu_j + t;
#endif
#else
      const float sc = pu_j;
#endif
      float x = sc;
#if V2
      if (T != 0.0f) {
        const float u = murmur3_uniform(seed_lo, seed_hi, p + j + SALT, pc_j);
        x = x / T - log(-log1p(-u));
      }
#endif
      // a walk over c ascending that takes the first non-NaN x, then any strictly larger: the lowest c holding the
      // largest non-NaN x; c 0 when every x is NaN
      const float m = sub_group_reduce_max(isnan(x) ? -INFINITY : x);
      const uint low = sub_group_reduce_min(!isnan(x) && x == m ? lid : (uint)TOPK);
      const uint best = low == TOPK ? 0 : low;
      const uint id = sub_group_broadcast(pc_j, best);
#if MAXR > 8
      out[V2_ROW_AT(OUT_CAND, OUT_XCAND, j, TOPK) + lid] = pc_j;
      out[V2_ROW_AT(OUT_UNARY, OUT_XUNARY, j, TOPK) + lid] = as_uint(pu_j);
      out[V2_ROW_AT(OUT_SCORES, OUT_XSCORES, j, TOPK) + lid] = as_uint(sc);
      if (lid == 0) {
        out[V2_ROW_AT(OUT_IDS, OUT_XIDS, j, 1)] = id;
        out[V2_ROW_AT(OUT_CHOSEN, OUT_XCHOSEN, j, 1)] = best;
        ctrl[CTRL_CUR + 1 + j] = id;
        if (j < 7) ctrl[CTRL_CUR8 + 1 + j] = id;
        prev_l = id;
      }
#else
      out[OUT_CAND + j * TOPK + lid] = pc_j;
      out[OUT_UNARY + j * TOPK + lid] = as_uint(pu_j);
      out[OUT_SCORES + j * TOPK + lid] = as_uint(sc);
      if (lid == 0) {
        out[OUT_IDS + j] = id;
        out[OUT_CHOSEN + j] = best;
        ctrl[CTRL_CUR + 1 + j] = id;
        prev_l = id;
      }
#endif
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
#else   // DSPINE

// DSPINE: tencent/Qwen3.8-27B-DSpine-b16's serial refinement walk (dspine_mlx RefinementTail.greedy), one work-group,
// K <= MAXR - 1 sequential rows. Twin: tests/kernels/dflash_ref.h dspine_walk(). Per row j (mask row j + 1):
//   sender  prev = j == 0 ? the anchor : the id chosen at row j - 1
//   m[r]    = sigmoid((q[r] + G[prev][r]) + bias[r]) · V[prev][r], q = bf16(packed[j + 1][r]) (the last bridge's
//             gate projection), G | V = TSV[prev] (bf16 [VROWS][2 RANK])
//   S[c]    = unary[j][c] + rms[j + 1] · Σ_q (Σ_{r in slice q} m[r] · TG[cand[j][c]][r]) - unary the base logits
//             ((raw · norm_w) · head[cand]), TG bf16 [VROWS][RANK]; lane (c, q) sums its RANK / QS slice ascending,
//             lane c adds the QS partials ascending (V2's order)
//   pick    df_select's: argmax (ties: the lower c; NaN never wins) or Gumbel-argmax at T with the same keying, over
//           S[c] / rms[j + 1] - the row's logits in their units (the raw row's scores are ~rms times them), so the
//           draws follow softmax(S / rms / T), the q the sampled acceptance reads (DFlashDraftOut::pair_rms)
// The readback as df_select's for rows j < 8 (DFlashDraftOut's words); rows 8.. in its extension after them (OUT_X*:
// ids, chosen, then the 16-word rows of candidates, unary and scores - runtime/dflash/dflash_control.h); the drafts go
// to ctrl[CTRL_CUR + 1 + j] (a 16-row build binds the wide control words: CTRL_CUR = Control::wide_cur), drafts 1..7
// also to ctrl[CTRL_CUR8 + 1 + j] (Control::cur_token, which the 8-row verify lists read at K <= 7).
#if (RANK % QS) != 0 || !defined(VROWS) || !defined(CTRL_CUR8)
#error "DSPINE needs VROWS (TSV's and TG's rows), RANK a multiple of QS and CTRL_CUR8"
#endif
#if MAXR > 16
#error "DSPINE: the readback holds 16 rows"
#endif
#undef OUT_CHOSEN
#undef OUT_CAND
#undef OUT_UNARY
#undef OUT_SCORES
#define OUT_CHOSEN (OUT_IDS + 8)
#define OUT_CAND (OUT_CHOSEN + 8)
#define OUT_UNARY (OUT_CAND + 8 * TOPK)
#define OUT_SCORES (OUT_UNARY + 8 * TOPK)
#define OUT_X (OUT_SCORES + 8 * TOPK)
#define OUT_XIDS OUT_X
#define OUT_XCHOSEN (OUT_X + 8)
#define OUT_XCAND (OUT_X + 16)
#define OUT_XUNARY (OUT_XCAND + 8 * TOPK)
#define OUT_XSCORES (OUT_XUNARY + 8 * TOPK)
#define ROW_AT(lo, hi, j, w) ((j) < 8 ? (lo) + (j) * (w) : (hi) + ((j) - 8) * (w))
#define PER (RANK / QS)
inline float rbf(float f) {   // bf16 round-to-nearest-even and back (NaN stays NaN)
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return f;
  return as_float(((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16) << 16);
}
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(QS)))
__kernel void df_select(__global uint* restrict ctrl, __global const uint* restrict dctl,
                        __global const uint* restrict cand, __global const float* restrict unary,
                        __global const float* restrict packed, __global const float* restrict rms,
                        __global const ushort* restrict tsv, __global const ushort* restrict tg,
                        __global const float* restrict bias, __global uint* restrict out) {
  __local float part[TOPK * QS];
  __local uint prev_l;
  const uint lid = get_local_id(0), c = lid / QS, q = lid % QS;
  const uint p = ctrl[CTRL_POS], anchor = ctrl[CTRL_CUR];
  uint K = dctl[DCTL_K];
  if (K > MAXR - 1) K = MAXR - 1;
  const float T = as_float(dctl[DCTL_TEMP]);
  const uint seed_lo = dctl[DCTL_SEED_LO], seed_hi = dctl[DCTL_SEED_HI];
  if (lid == 0) {
    prev_l = anchor;
    out[OUT_K] = K;
    out[OUT_ANCHOR] = anchor;
    out[OUT_POS] = p;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = 0; j < MAXR - 1; ++j) {
    if (j >= K) break;   // uniform
    const uint prev = prev_l;
    const uint id = cand[(size_t)j * TOPK + c];
    {
      __global const float* qr = packed + (size_t)(j + 1) * 3 * RANK;
      float a = 0.0f;
      if (prev < VROWS && id < VROWS)   // an engine bug (an id past the tables) scores 0, never reads past them
        for (uint k = 0; k < PER; ++k) {
          const uint r = q * PER + k;
          const float g = 1.0f / (1.0f + exp(-((rbf(qr[r]) + bf16f(tsv[(size_t)prev * 2 * RANK + r])) + bias[r])));
          const float m = g * bf16f(tsv[(size_t)prev * 2 * RANK + RANK + r]);
          a = a + m * bf16f(tg[(size_t)id * RANK + r]);
        }
      part[c * QS + q] = a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < TOPK) {   // sub-group 0, lane lid = candidate lid
      const uint pc = cand[(size_t)j * TOPK + lid];
      const float pu = unary[(size_t)j * TOPK + lid];
      float t = 0.0f;
      for (uint w = 0; w < QS; ++w) t = t + part[lid * QS + w];
      const float sc = pu + rms[j + 1] * t;
      float x = sc;
      if (T != 0.0f) {
        const float u = murmur3_uniform(seed_lo, seed_hi, p + j + SALT, pc);
        x = (x / rms[j + 1]) / T - log(-log1p(-u));
      }
      const float mx = sub_group_reduce_max(isnan(x) ? -INFINITY : x);
      const uint low = sub_group_reduce_min(!isnan(x) && x == mx ? lid : (uint)TOPK);
      const uint best = low == TOPK ? 0 : low;
      const uint pick = sub_group_broadcast(pc, best);
      out[ROW_AT(OUT_CAND, OUT_XCAND, j, TOPK) + lid] = pc;
      out[ROW_AT(OUT_UNARY, OUT_XUNARY, j, TOPK) + lid] = as_uint(pu);
      out[ROW_AT(OUT_SCORES, OUT_XSCORES, j, TOPK) + lid] = as_uint(sc);
      if (lid == 0) {
        out[ROW_AT(OUT_IDS, OUT_XIDS, j, 1)] = pick;
        out[ROW_AT(OUT_CHOSEN, OUT_XCHOSEN, j, 1)] = best;
        ctrl[CTRL_CUR + 1 + j] = pick;
        if (j < 7) ctrl[CTRL_CUR8 + 1 + j] = pick;
        prev_l = pick;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// ds_table: the walk's scores for every sender, grid (MAXR - 1 rows, TOPK senders), WG 256 - the pairwise table a
// draft tree is built from (runtime/draft_tree.h). Work-group (j, s) scores row j's 16 candidates with sender s, row
// j - 1's candidate s (row 0: the anchor, every s), by df_select's lanes, terms and order, so the entry of the walk's
// own sender is bitwise the score the walk picked by. out[OUT_PAIR + (j TOPK + s) TOPK + c] (DFlashDraftOut::pair);
// work-group (j, 0) also writes the row's rms[j + 1] (DFlashDraftOut::pair_rms): the scores are in the raw row's units,
// the logits of its normalised row about score / rms.
#define OUT_PAIR (OUT_XSCORES + 8 * TOPK)
#define OUT_PAIR_RMS (OUT_PAIR + (MAXR - 1) * TOPK * TOPK)
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(QS)))
__kernel void ds_table(__global const uint* restrict ctrl, __global const uint* restrict cand,
                       __global const float* restrict unary, __global const float* restrict packed,
                       __global const float* restrict rms, __global const ushort* restrict tsv,
                       __global const ushort* restrict tg, __global const float* restrict bias,
                       __global uint* restrict out) {
  __local float part[TOPK * QS];
  const uint lid = get_local_id(0), c = lid / QS, q = lid % QS;
  const uint j = get_group_id(0), s = get_group_id(1);
  const uint prev = j == 0 ? ctrl[CTRL_CUR] : cand[(size_t)(j - 1) * TOPK + s];
  const uint id = cand[(size_t)j * TOPK + c];
  __global const float* qr = packed + (size_t)(j + 1) * 3 * RANK;
  float a = 0.0f;
  if (prev < VROWS && id < VROWS)
    for (uint k = 0; k < PER; ++k) {
      const uint r = q * PER + k;
      const float g = 1.0f / (1.0f + exp(-((rbf(qr[r]) + bf16f(tsv[(size_t)prev * 2 * RANK + r])) + bias[r])));
      const float m = g * bf16f(tsv[(size_t)prev * 2 * RANK + RANK + r]);
      a = a + m * bf16f(tg[(size_t)id * RANK + r]);
    }
  part[c * QS + q] = a;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < TOPK) {
    float t = 0.0f;
    for (uint w = 0; w < QS; ++w) t = t + part[lid * QS + w];
    out[OUT_PAIR + (j * TOPK + s) * TOPK + lid] = as_uint(unary[(size_t)j * TOPK + lid] + rms[j + 1] * t);
  }
  if (s == 0 && lid == 0) out[OUT_PAIR_RMS + j] = as_uint(rms[j + 1]);
}
#endif
