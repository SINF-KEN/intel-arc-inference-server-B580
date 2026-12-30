// full-vocabulary top64. Each lane sorts at most 16 inputs; subgroup reductions merge their heads.
// The final candidate list contains real ids only. NaN never wins; ties choose the lower id.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF
#include "head_gate.h"   /* GATE 2: the main head's candidates at verify, greedy steps only */
#define WG 256
#ifndef SG
#define SG 32   /* 8 sub-groups a work-group: twice the work-groups resident on a core than at 16 */
#endif
#ifndef C
#define C 64   /* the candidates a row (80 for the 2-bit head) */
#endif
#define CH 4096
#define CHUNKS ((N + CH - 1) / CH)
#define PER1 (CH / WG)
#define PER2 ((CHUNKS * C + WG - 1) / WG)
#define NO_IDX 0x7FFFFFFFu

inline int better(float a, uint ai, float b, uint bi) { return a > b || (a == b && ai < bi); }
// A lane's sorted list, best first: LMAX + 1 named values and ids, of which a kernel uses the first n (a constant). The
// entries from n on are never written and stay (-inf, NO_IDX). No array and no place found at run time, so every entry
// is a register: an array indexed by the insert's place or a pick's cursor is kept in per-thread scratch memory (8 KB a
// thread), and the first launch that needed that scratch after a request had run lost the device.
#define LMAX 20
#if PER1 > LMAX || PER2 > LMAX
#error "df_candidate: a lane's list holds at most LMAX entries"
#endif
#define L_ALL(F) F(0) F(1) F(2) F(3) F(4) F(5) F(6) F(7) F(8) F(9) F(10) F(11) F(12) F(13) F(14) F(15) F(16) F(17) \
  F(18) F(19) F(20)
#define L_DOWN(F, n) F(n, 19, 18) F(n, 18, 17) F(n, 17, 16) F(n, 16, 15) F(n, 15, 14) F(n, 14, 13) F(n, 13, 12) \
  F(n, 12, 11) F(n, 11, 10) F(n, 10, 9) F(n, 9, 8) F(n, 8, 7) F(n, 7, 6) F(n, 6, 5) F(n, 5, 4) F(n, 4, 3) F(n, 3, 2) \
  F(n, 2, 1) F(n, 1, 0)
#define L_UP(F, n) F(n, 0, 1) F(n, 1, 2) F(n, 2, 3) F(n, 3, 4) F(n, 4, 5) F(n, 5, 6) F(n, 6, 7) F(n, 7, 8) F(n, 8, 9) \
  F(n, 9, 10) F(n, 10, 11) F(n, 11, 12) F(n, 12, 13) F(n, 13, 14) F(n, 14, 15) F(n, 15, 16) F(n, 16, 17) F(n, 17, 18) \
  F(n, 18, 19) F(n, 19, 20)
#define L_DECL(k) float lv##k = -INFINITY; uint li##k = NO_IDX;
// (x, i) into the list's first n, after the entries it is not better than. From the last entry up, s_ holds "better
// than every entry from here to the last": such an entry takes the one above it, or (x, i) where that run ends.
#define L_INSERT_STEP(n, k, j) \
  if ((k) < (n)) { \
    if ((k) == (n) - 1) s_ = better(x_, i_, lv##k, li##k); \
    const int s1_ = s_ && better(x_, i_, lv##j, li##j); \
    lv##k = s_ ? (s1_ ? lv##j : x_) : lv##k; \
    li##k = s_ ? (s1_ ? li##j : i_) : li##k; \
    s_ = s1_; \
  }
#define L_INSERT(n, x, i) \
  { \
    const float x_ = (x); \
    const uint i_ = (i); \
    int s_ = 0; \
    L_DOWN(L_INSERT_STEP, n) \
    if ((n) == 1) s_ = better(x_, i_, lv0, li0); \
    lv0 = s_ ? x_ : lv0; \
    li0 = s_ ? i_ : li0; \
  }
// the list without its head, where `take`: each entry takes the next one, the last (-inf, NO_IDX)
#define L_POP_STEP(n, k, j) \
  if ((k) < (n)) { \
    lv##k = take_ ? lv##j : lv##k; \
    li##k = take_ ? li##j : li##k; \
  }
#define L_POP(n, take) \
  { \
    const int take_ = (take); \
    L_UP(L_POP_STEP, n) \
  }
// The work-group's best of the lanes' heads (x, i), a lane out of entries passing (-inf, NO_IDX).
// Three workgroup barriers per pick, independent of C; no private 64-element output arrays.
inline uint pick(float x, uint i, __local float* sv, __local uint* si, float* value) {
  const uint lid = get_local_id(0), sg = get_sub_group_id();
  const float mx = sub_group_reduce_max(x);
  const uint mi = sub_group_reduce_min(x == mx ? i : NO_IDX);
  if (get_sub_group_local_id() == 0) { sv[sg] = mx; si[sg] = mi; }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0) {
    float best = sv[0];
    uint bi = si[0];
    for (uint s = 1; s < WG / SG; ++s)
      if (better(sv[s], si[s], best, bi)) { best = sv[s]; bi = si[s]; }
    sv[0] = best;
    si[0] = bi;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float best = sv[0];
  const uint bi = si[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  *value = best;
  return bi;
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_candidate_stage1(__global const float* restrict logits, __global float* restrict part) {
  const uint chunk = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  __local float sv[WG / SG];
  __local uint si[WG / SG];
  L_ALL(L_DECL)
  for (uint k = 0; k < PER1; ++k) {
    const uint i = chunk * CH + k * WG + lid;
    if (i < USED) L_INSERT(PER1, logits[(size_t)r * N + i], i)
  }
  for (uint c = 0; c < C; ++c) {
    float value;
    const uint i = pick(lv0, li0, sv, si, &value);
    L_POP(PER1, i != NO_IDX && li0 == i)
    if (lid == 0) {
      const size_t at = ((size_t)r * CHUNKS + chunk) * C * 2 + c * 2;
      part[at] = value;
      part[at + 1] = (float)i;
    }
  }
}

// Row r's C best of the chunks' lists, best first, into cand[r][C] and (val non-null) their values into val[r][C]
// (-inf past the live ones).
inline void stage2_rank(__global const float* restrict part, __global uint* restrict cand, __global float* restrict val,
                        __local float* sv, __local uint* si) {
  const uint r = get_group_id(0), lid = get_local_id(0);
  L_ALL(L_DECL)
  for (uint k = 0; k < PER2; ++k) {
    const uint i = k * WG + lid;
    if (i < CHUNKS * C) {
      const size_t at = ((size_t)r * CHUNKS * C + i) * 2;
      const float fi = part[at + 1];
      if (fi < (float)USED) L_INSERT(PER2, part[at], (uint)fi)
    }
  }
  for (uint c = 0; c < C; ++c) {
    float value;
    const uint i = pick(lv0, li0, sv, si, &value);
    L_POP(PER2, i != NO_IDX && li0 == i)
    if (lid == 0) {
      cand[(size_t)r * C + c] = i;
      if (val) val[(size_t)r * C + c] = value;
    }
  }
}

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_candidate_stage2(__global const float* restrict part, __global uint* restrict cand GATE_ARG) {
  GATE_RETURN
  __local float sv[WG / SG];
  __local uint si[WG / SG];
  stage2_rank(part, cand, 0, sv, si);
}

// stage 2 with the values: a sampled verify row's top C (ids and logits, best first) - what the host's acceptance
// filters instead of the whole row when the request's top-k is at most C (server::filter_top).
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_candidate_values(__global const float* restrict part, __global uint* restrict cand,
                                  __global float* restrict val) {
  __local float sv[WG / SG];
  __local uint si[WG / SG];
  stage2_rank(part, cand, val, sv, si);
}

// stage 1 by a radix select instead of 64 serial picks - the same 64 (value, id) pairs of the
// chunk (the best by `better`: larger value, then the lower id; NaN never), written in the lanes' order (lane by lane,
// each lane's ids ascending) rather than rank order. Stage 2 re-sorts them (its insert is order-free), so `cand` is
// bitwise stage 1's. A value's key is its float bits made orderable; eight 4-bit passes over the WG's 4096 keys find
// the 64th best key T (a histogram of the keys under the prefix found so far, summed over the sub-groups in SLM);
// every key > T is taken, and of the keys equal to T the lowest ids fill the rest (all of them in one go when they
// all fit - the case without ties).
inline uint okey(float x) {
  if (x != x) return 0u;   // NaN never wins
  const uint u = as_uint(x);
  return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

// a work-group exclusive count of `mine` over the lanes before this one (offs: WG / SG words of SLM, not to be
// written again before another barrier)
inline uint wg_before(uint mine, __local uint* offs, uint* total) {
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id();
  const uint before = sub_group_scan_exclusive_add(mine);
  if (lane == SG - 1) offs[sg] = before + mine;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint at = before, all = 0;
  for (uint g = 0; g < WG / SG; ++g) {
    if (g < sg) at += offs[g];
    all += offs[g];
  }
  *total = all;
  return at;
}

inline void select1_radix(const uint* key, const float* val, uint chunk, uint r, __global float* restrict part,
                          __local uint (*hist)[16], __local uint* tot, __local uint* offs, __local uchar* eq_take) {
  const uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  uint prefix = 0, need = C, eq_count = 0;
  for (int shift = 28; shift >= 0; shift -= 4) {
    const uint hi_mask = shift == 28 ? 0u : ~((1u << (shift + 4)) - 1u);
    uint cnt[16];
    for (uint b = 0; b < 16; ++b) cnt[b] = 0;
    for (uint k = 0; k < PER1; ++k)
      if (key[k] != 0u && (key[k] & hi_mask) == prefix) ++cnt[(key[k] >> shift) & 15u];
    for (uint b = 0; b < 16; ++b) {
      const uint s = sub_group_reduce_add(cnt[b]);
      if (lane == 0) hist[sg][b] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < 16) {
      uint s = 0;
      for (uint g = 0; g < WG / SG; ++g) s += hist[g][lid];
      tot[lid] = s;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    uint b = 15;
    for (;; --b) {   // the digit of the need-th best key under the prefix
      if (tot[b] >= need || b == 0) break;
      need -= tot[b];
    }
    prefix |= b << shift;
    eq_count = tot[b];
    barrier(CLK_LOCAL_MEM_FENCE);   // tot / hist are rewritten by the next pass
  }
  // prefix = T; `need` keys equal to T are taken, eq_count exist (all of them when need == eq_count).
  const bool all_eq = need >= eq_count;
  if (!all_eq) {
    for (uint k = 0; k < PER1; ++k) eq_take[k * WG + lid] = key[k] == prefix && key[k] != 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid == 0) {
      uint left = need;
      for (uint j = 0; j < CH; ++j)
        if (eq_take[j]) {
          if (left) --left;
          else eq_take[j] = 0;
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  uint mine = 0;
  for (uint k = 0; k < PER1; ++k) {
    const bool take = key[k] != 0u && (key[k] > prefix || (key[k] == prefix && (all_eq || eq_take[k * WG + lid])));
    mine += take;
  }
  uint total;
  uint at_c = wg_before(mine, offs, &total);
  for (uint k = 0; k < PER1; ++k) {
    const bool take = key[k] != 0u && (key[k] > prefix || (key[k] == prefix && (all_eq || eq_take[k * WG + lid])));
    if (take) {
      const size_t at = ((size_t)r * CHUNKS + chunk) * C * 2 + at_c * 2;
      part[at] = val[k];
      part[at + 1] = (float)(chunk * CH + k * WG + lid);
      ++at_c;
    }
  }
}

// The C-th largest of the work-group's 256 lane best keys `mk`, for every lane (the key ranking all 256 against all
// 256 finds). Each sub-group's (C / (WG / SG))-th largest first: the smallest of those, t0, has at least C lane bests
// at or above it, so the C-th largest is at or above it too, and only the lanes at or above t0 (~100 of 256 on iid
// logits) are ranked against each other - SG + ~100 / SG x SG shuffles a lane instead of 256. `best` WG words, `sgq`
// WG / SG, `tot` 2 (the count, then the key).
#if C % (WG / SG) != 0
#error "df_candidate: C a multiple of the sub-group count"
#endif
inline uint lane_best_kth(uint mk, __local uint* best, __local uint* sgq, __local uint* tot) {
  const uint lid = get_local_id(0), lane = get_sub_group_local_id();
  uint gt = 0, ge = 0;
  for (uint t = 0; t < SG; ++t) {
    const uint b = sub_group_shuffle(mk, t);
    gt += b > mk;
    ge += b >= mk;
  }
  if (gt < C / (WG / SG) && ge >= C / (WG / SG)) sgq[get_sub_group_id()] = mk;   // every such lane holds the same key
  if (lid == 0) tot[1] = 0;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint t0 = sub_group_reduce_min(lane < WG / SG ? sgq[lane] : 0xFFFFFFFFu);
  if (mk >= t0) best[atomic_inc(&tot[1])] = mk;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint n = tot[1];
  if (get_sub_group_id() * SG < n) {
    const uint o = best[min(lid, n - 1)];
    gt = 0;
    ge = 0;
    for (uint j0 = 0; j0 < n; j0 += SG) {
      const uint j = j0 + lane, other = j < n ? best[j] : 0u;   // 0: past the n, counted under ge alone
      for (uint t = 0; t < SG; ++t) {
        const uint b = sub_group_shuffle(other, t);
        gt += b > o;
        ge += b >= o;
      }
    }
    if (o == 0u) ge -= (n + SG - 1) / SG * SG - n;
    if (lid < n && gt < C && ge >= C) tot[0] = o;   // every such entry holds the same key
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  return tot[0];
}

// The same pairs in the same places by a threshold first: T = the C-th largest of the 256 lanes' best keys. At least
// C keys are >= T (those lanes' best), so the chunk's C best all are: the keys >= T (~C x 1.2 of 4096 on iid
// logits) are gathered into SLM in the lanes' order, each ranked against the others by `better`, and the ones ranked
// under C written in that order - radix_select's places. More than WG of them (or fewer than C live lanes) take
// the radix select.
#define SCAP WG
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_candidate_select1(__global const float* restrict logits, __global float* restrict part GATE_ARG) {
  GATE_RETURN
  const uint chunk = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  __local uint hist[WG / SG][16];
  __local uint tot[16];
  __local uint offs[WG / SG], offs2[WG / SG], sgq[WG / SG];
  __local uchar eq_take[CH];
  __local uint best[WG];
  __local uint skey[SCAP];
  __local uint sid[SCAP];
  __local float sval[SCAP];
  uint key[PER1];
  float val[PER1];
  uint mk = 0;
  for (uint k = 0; k < PER1; ++k) {
    const uint i = chunk * CH + k * WG + lid;
    val[k] = i < USED ? logits[(size_t)r * N + i] : -INFINITY;
    key[k] = i < USED ? okey(val[k]) : 0u;
    mk = max(mk, key[k]);
  }
  const uint T = lane_best_kth(mk, best, sgq, tot);
  uint mine = 0;
  for (uint k = 0; k < PER1; ++k) mine += key[k] != 0u && key[k] >= T;
  uint S;
  uint at = wg_before(mine, offs, &S);
  if (T == 0u || S > SCAP) {
    select1_radix(key, val, chunk, r, part, hist, tot, offs, eq_take);
    return;
  }
  for (uint k = 0; k < PER1; ++k)
    if (key[k] != 0u && key[k] >= T) {
      skey[at] = key[k];
      sid[at] = chunk * CH + k * WG + lid;
      sval[at] = val[k];
      ++at;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  // each lane's survivor against all of them, 16 at a time through the sub-group (the key above its id's
  // complement: larger value, then the lower id - unique)
  const ulong mine64 = lid < S ? ((ulong)skey[lid] << 32) | (ulong)~sid[lid] : 0ul;
  uint rank = 0;
  for (uint j0 = 0; get_sub_group_id() * SG < S && j0 < S; j0 += SG) {
    const uint j = j0 + get_sub_group_local_id();
    const ulong other = j < S ? ((ulong)skey[j] << 32) | (ulong)~sid[j] : 0ul;
    for (uint t = 0; t < SG; ++t) rank += sub_group_shuffle(other, t) > mine64;
  }
  const uint taken = lid < S && rank < C;
  uint all;
  const uint at_c = wg_before(taken, offs2, &all);
  if (taken) {
    const size_t o = ((size_t)r * CHUNKS + chunk) * C * 2 + at_c * 2;
    part[o] = sval[lid];
    part[o + 1] = (float)sid[lid];
  }
}

// stage 2 by the same radix select, for a consumer that does not read the candidates' order (df_rerank: it
// scores each and takes its top 16 by value, then the lower id). The same C ids as df_candidate_stage2 - the best of
// the chunks' lists by `better` - written in the pairs' lanes' order (not by rank), NO_IDX past the live ones. Each
// live entry's key is (its value's orderable bits, the complement of its id), unique, so the C best are the keys >= the
// C-th: eight 4-bit passes over the value bits, then, only when the C-th value is tied past the count, eight over the
// id bits among the entries of that value.
inline void radix_step(const uint* key, const bool* in, int shift, uint* prefix, uint* need, uint* eq_count,
                       __local uint (*hist)[16], __local uint* tot) {
  const uint sg = get_sub_group_id(), lane = get_sub_group_local_id(), lid = get_local_id(0);
  const uint hi_mask = shift == 28 ? 0u : ~((1u << (shift + 4)) - 1u);
  uint cnt[16];
  for (uint b = 0; b < 16; ++b) cnt[b] = 0;
  for (uint k = 0; k < PER2; ++k)
    if (in[k] && (key[k] & hi_mask) == *prefix) ++cnt[(key[k] >> shift) & 15u];
  for (uint b = 0; b < 16; ++b) {
    const uint s = sub_group_reduce_add(cnt[b]);
    if (lane == 0) hist[sg][b] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < 16) {
    uint s = 0;
    for (uint g = 0; g < WG / SG; ++g) s += hist[g][lid];
    tot[lid] = s;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint b = 15;
  for (;; --b) {
    if (tot[b] >= *need || b == 0) break;
    *need -= tot[b];
  }
  *prefix |= b << shift;
  *eq_count = tot[b];
  barrier(CLK_LOCAL_MEM_FENCE);
}

// the radix select of the C best keys over the row's entries, written in the lanes' order (lane by lane, each lane's
// entries ascending); NO_IDX past the live ones
inline void select2_radix(const uint* hk, const uint* lk, const bool* live, uint r, __global uint* restrict cand,
                          __local uint (*hist)[16], __local uint* tot, __local uint* offs) {
  const uint lid = get_local_id(0), sg = get_sub_group_id(), lane = get_sub_group_local_id();
  bool tie[PER2];
  uint thi = 0, need = C, eq_count = 0;
  for (int shift = 28; shift >= 0; shift -= 4) radix_step(hk, live, shift, &thi, &need, &eq_count, hist, tot);
  // thi = the C-th best value's key; `need` of its eq_count entries are taken (the lower ids when fewer than all)
  const bool all_eq = need >= eq_count;
  uint tlo = 0;
  if (!all_eq) {
    for (uint k = 0; k < PER2; ++k) tie[k] = live[k] && hk[k] == thi;
    for (int shift = 28; shift >= 0; shift -= 4) radix_step(lk, tie, shift, &tlo, &need, &eq_count, hist, tot);
  }
  uint mine = 0;
  for (uint k = 0; k < PER2; ++k)
    mine += live[k] && (hk[k] > thi || (hk[k] == thi && (all_eq || lk[k] >= tlo)));
  const uint before = sub_group_scan_exclusive_add(mine);
  if (lane == SG - 1) offs[sg] = before + mine;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint at_c = before, taken = 0;
  for (uint g = 0; g < WG / SG; ++g) {
    if (g < sg) at_c += offs[g];
    taken += offs[g];
  }
  for (uint k = 0; k < PER2; ++k)
    if (live[k] && (hk[k] > thi || (hk[k] == thi && (all_eq || lk[k] >= tlo)))) cand[(size_t)r * C + at_c++] = ~lk[k];
  if (lid >= taken && lid < C) cand[(size_t)r * C + lid] = NO_IDX;
}

// The radix select's cand by a threshold first, as df_candidate_select1: T = the C-th largest of the 256 lanes' best
// value keys, so at least C entries are >= T and the C best all are. Those (~C x 1.2 of the row's CHUNKS x C) are
// gathered into SLM in the lanes' order, each ranked by its (value key, id complement) against the others through
// sub-group shuffles, and the ones ranked under C written in that order - the radix select's places, so cand is
// byte for byte its. More than SCAP of them, fewer than C live lanes, or a ranking that does not take exactly C
// (two entries of one key: a chunk's stale tail) take the radix select.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_candidate_select2(__global const float* restrict part, __global uint* restrict cand GATE_ARG) {
  GATE_RETURN
  const uint r = get_group_id(0), lid = get_local_id(0);
  __local uint hist[WG / SG][16];
  __local uint tot[16];
  __local uint offs[WG / SG], offs2[WG / SG], sgq[WG / SG];
  __local uint best[WG];
  __local uint shk[SCAP], slk[SCAP];
  uint hk[PER2], lk[PER2];
  bool live[PER2];
  uint mk = 0;
  for (uint k = 0; k < PER2; ++k) {
    const uint i = k * WG + lid;
    hk[k] = 0u;
    lk[k] = 0u;
    if (i < CHUNKS * C) {
      const size_t at = ((size_t)r * CHUNKS * C + i) * 2;
      const float fi = part[at + 1];
      if (fi < (float)USED) {
        hk[k] = okey(part[at]);
        lk[k] = ~(uint)fi;
      }
    }
    live[k] = hk[k] != 0u;
    mk = max(mk, hk[k]);
  }
  const uint T = lane_best_kth(mk, best, sgq, tot);
  uint mine = 0;
  for (uint k = 0; k < PER2; ++k) mine += live[k] && hk[k] >= T;
  uint S;
  uint at = wg_before(mine, offs, &S);
  if (T == 0u || S > SCAP) {
    select2_radix(hk, lk, live, r, cand, hist, tot, offs);
    return;
  }
  for (uint k = 0; k < PER2; ++k)
    if (live[k] && hk[k] >= T) {
      shk[at] = hk[k];
      slk[at] = lk[k];
      ++at;
    }
  barrier(CLK_LOCAL_MEM_FENCE);
  const ulong mine64 = lid < S ? ((ulong)shk[lid] << 32) | (ulong)slk[lid] : 0ul;
  uint rank = 0;
  for (uint j0 = 0; get_sub_group_id() * SG < S && j0 < S; j0 += SG) {
    const uint j = j0 + get_sub_group_local_id();
    const ulong other = j < S ? ((ulong)shk[j] << 32) | (ulong)slk[j] : 0ul;
    for (uint t = 0; t < SG; ++t) rank += sub_group_shuffle(other, t) > mine64;
  }
  const uint taken = lid < S && rank < C;
  uint all;
  const uint at_c = wg_before(taken, offs2, &all);
  if (all != C) {
    select2_radix(hk, lk, live, r, cand, hist, tot, offs);
    return;
  }
  if (taken) cand[(size_t)r * C + at_c] = ~slk[lid];
}

inline float unkey(uint k) {
  return as_float((k & 0x80000000u) ? (k & 0x7FFFFFFFu) : ~k);
}

// Fast rank-ordered stage 2 with values (bit-identical to df_candidate_values):
// Uses the same threshold + subgroup-shuffle parallel ranking as df_candidate_select2
// (5 workgroup barriers instead of 192), scattering directly to cand[r*C + rank] and val[r*C + rank].
// Keeps only hk[PER2] in registers (0 B register spill even at K=80/128), re-reading ids from L1
// only for the ~C*1.2 survivors and for the exact fallback when T==0, S>SCAP, or rank collides.
__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_candidate_select2_values(__global const float* restrict part, __global uint* restrict cand,
                                          __global float* restrict val) {
  const uint r = get_group_id(0), lid = get_local_id(0);
  __local uint tot[16];
  __local uint offs[WG / SG], offs2[WG / SG], sgq[WG / SG];
  __local uint best[WG];
  __local uint shk[SCAP], slk[SCAP];
  __local float sv[WG / SG];
  __local uint si[WG / SG];

  uint hk[PER2];
  uint mk = 0;
  for (uint k = 0; k < PER2; ++k) {
    const uint i = k * WG + lid;
    hk[k] = 0u;
    if (i < CHUNKS * C) {
      const size_t at = ((size_t)r * CHUNKS * C + i) * 2;
      const float fi = part[at + 1];
      if (fi < (float)USED) hk[k] = okey(part[at]);
    }
    mk = max(mk, hk[k]);
  }
  const uint T = lane_best_kth(mk, best, sgq, tot);
  uint mine = 0;
  for (uint k = 0; k < PER2; ++k) mine += hk[k] != 0u && hk[k] >= T;
  uint S;
  uint at = wg_before(mine, offs, &S);
  if (T != 0u && S <= SCAP) {
    for (uint k = 0; k < PER2; ++k)
      if (hk[k] != 0u && hk[k] >= T) {
        const size_t pat = ((size_t)r * CHUNKS * C + (k * WG + lid)) * 2;
        shk[at] = hk[k];
        slk[at] = ~(uint)part[pat + 1];
        ++at;
      }
    if (lid < C) best[lid] = 0u;
    barrier(CLK_LOCAL_MEM_FENCE);
    const ulong mine64 = lid < S ? ((ulong)shk[lid] << 32) | (ulong)slk[lid] : 0ul;
    uint rank = 0;
    for (uint j0 = 0; get_sub_group_id() * SG < S && j0 < S; j0 += SG) {
      const uint j = j0 + get_sub_group_local_id();
      const ulong other = j < S ? ((ulong)shk[j] << 32) | (ulong)slk[j] : 0ul;
      for (uint t = 0; t < SG; ++t) rank += sub_group_shuffle(other, t) > mine64;
    }
    const uint taken = lid < S && rank < C;
    if (taken) atomic_inc(&best[rank]);
    uint all;
    (void)wg_before(taken, offs2, &all);
    const uint bad_slot = (lid < C && best[lid] != 1u) ? 1u : 0u;
    uint bad_total;
    (void)wg_before(bad_slot, offs, &bad_total);
    if (all == C && bad_total == 0u) {
      if (taken) {
        cand[(size_t)r * C + rank] = ~slk[lid];
        val[(size_t)r * C + rank] = unkey(shk[lid]);
      }
      return;
    }
  }
  // Exact fallback (only if <C live entries, >SCAP ties at threshold T, or duplicate IDs in `part`).
  uint used_mask = 0u;
  for (uint c = 0; c < C; ++c) {
    float bv = -INFINITY;
    uint bi = NO_IDX;
    for (uint k = 0; k < PER2; ++k) {
      if (hk[k] == 0u || ((used_mask >> k) & 1u)) continue;
      const size_t pat = ((size_t)r * CHUNKS * C + (k * WG + lid)) * 2;
      const float v = unkey(hk[k]);
      const uint id = (uint)part[pat + 1];
      if (better(v, id, bv, bi)) {
        bv = v;
        bi = id;
      }
    }
    float value;
    const uint win = pick(bv, bi, sv, si, &value);
    if (lid == 0) {
      cand[(size_t)r * C + c] = win;
      val[(size_t)r * C + c] = value;
    }
    if (win != NO_IDX) {
      const uint win_hk = okey(value);
      for (uint k = 0; k < PER2; ++k) {
        if (hk[k] == win_hk && !((used_mask >> k) & 1u)) {
          const size_t pat = ((size_t)r * CHUNKS * C + (k * WG + lid)) * 2;
          if ((uint)part[pat + 1] == win) {
            used_mask |= (1u << k);
            break;
          }
        }
      }
    }
  }
}
