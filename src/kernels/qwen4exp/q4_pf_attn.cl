// q4_pf_attn.cl - Qwen3.8-Flash-Next's prefill QSA attention for the rows past the dense range - every row
// at a position p >= 2051 of a chunk attends its OWN selection (q4_qsa_select's list: the top 512 blocks expanded and
// the open block's tail, ascending, 2048..2051 positions), so the dense flash (prefill/pf_flash_attn.cl, which the
// walk binds for the rows p <= 2050) does not apply. flash idioms (DPAS bf16 x bf16 -> fp32, the score
// tile with the row in the component and the key in the lane - the A operand of P.V with no data movement - the fp32
// online softmax) carried to a GATHERED key set. One binary per form (kernels::qwen4exp::pf_sparse_attn_variant):
//
//   q4_pf_sparse_attn(Q, Kc, Vc, lists, O, r0, rows)    grid (C - r0, KV_HEADS), WG 32 (2 sub-groups of 16)
//     Q      bf16 [C][24][256]        pf_attn_prep_q16's q (q / k (1 + w) norms, partial RoPE at p)
//     Kc/Vc  bf16 [max_len][2][256]   this layer's cache, rows by position (the chunk's own rows written first)
//     lists  u32 [C][LIST_ROW]        q4_qsa_select's rows at M = C: positions [0, count), count at COUNT_W
//     O      fp32 [24][rows][256]     pf_o's layout (pf_flash_attn's), so pf_attn's gate (pf_attn_gate, the
//                                     _Q24KV2 binary) applies to the dense and the sparse rows alike
//
// **The tile.** Work-group (row r0 + x, kv head j): the row's 12 q heads of kv head j are the DPAS M, padded to 16:
// sub-group 0 owns heads 12 j .. 12 j + 7, sub-group 1 heads 12 j + 8 .. 12 j + 11 and four zero rows (their output is
// never written). A tile is KT list entries, ascending (the reference's masked-row order); lane l of a 16-key atom
// owns list entry t0 + 16 b + l: its position read from the list (entries past the count read entry count - 1 - a
// valid address - and are masked to -INF), its K row 16 dims at a time as the DPAS B operand (8 dwords = the VNNI
// pairs of one key column; WIDE: a lane reads two atoms' 64 bytes, a whole cache line, at once), S = Q K^T per atom,
// scaled by 1/16, masked. GQA <= 8 (Qwen4-35B-A3B's 16 / 2, a tp card's 8 / 1): both sub-groups hold the same 8 heads,
// and each scores one of the tile's two key atoms (KT 32) - the tile's max per head meets in local memory (Ms),
// sub-group 1's fp32 p goes to sub-group 0 (Pf) for the row sum p0 + p1, the one-sub-group walk's order; two barriers a
// tile.
// **The softmax**: online form at fp32 - m_new = max(m, the tile's max), corr =
// exp(m - m_safe), p = exp(s - m_safe) rounded to bf16 as the P.V operand, l = l corr + sum p, O = O corr + P V;
// O / l at the end - natural `exp` (EXP2 0: q4_qsa_attn's decode form, never native_exp). m_safe is 0 while a row
// has seen no key (a row's first tile always holds one: count >= 2048).
// **KV8** (`--kv-cache int8`; the `_KV8` binaries, unset in every other): Q is the ROTATED q
// (kv8.cl's attn_prep_kv8, PF = 1), Kc / Vc the rotated int8 cache with fp16 scales Ks / Vs [max_len][KV_HEADS] (two
// more arguments, last), O still in the rotated basis (pf_attn_gate_kv8 un-rotates it). A key's 32 codes of two dim
// atoms are one 32-byte load, each code exactly its bf16 (kv8.cl's kv8_bf4), so S = Q K^T is the integer dot; the score
// is times the key's scale (lane = key), then 1/16. V's codes likewise (the lane's dim of the atom's keys); the key's V
// scale goes into P before its bf16 rounding (pa = rne(p x sv)), the row sum stays sum p - kv8.cl's flash rule. The
// work-group holds all 12 q heads of its kv head, so each gathered row is read and widened once.
//
// **KV_PAGED** (the KV page in positions, runtime::kKvPage; undefined on every other command line): Kc / Vc (and the
// int8 scales) are the layer's whole cache of the KV page pool and a last argument `pages` maps its pages - a list
// entry's position p is read at cache row pages[p / KV_PAGED] x KV_PAGED + p % KV_PAGED (the tile's kp words hold the
// rows, every load below reads through them). The values and the orders are the contiguous kernel's.
//
// **P.V** as O^T += V^T P^T - the A operand a gathered key's own 8 dims (lane = key: one 32-byte load serves two 8-dim
// blocks, WIDE four 64 bytes), the B operand P^T from local memory (each sub-group's P rows written there, VNNI pairs of
// keys read back as dwords), the accumulators dims x heads (lane = head). Sub-group s then holds dims 128 s .. 128 s +
// 127 of all 16 (12 live, or 8 at GQA <= 8) heads, so each gathered V row is read once a work-group. The same products
// and sums in the same order as a gather of V lane = dim (the corrections, then the tile's atoms ascending): the GQA <= 8
// form is bitwise its one-sub-group P.V (tests/kernels/qwen4exp_pf_sparse_test.cc).
// tests/kernels/qwen4exp_pf_ref.h sparse_attn_fp64 is the default form's walk in fp64 (the cosine >= 0.99999 bar of
// qwen4exp_pf_kernels_test on the card); sparse_row_eager the eager chain. Card only: DPAS and sub-group
// broadcasts / reductions.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#if !defined(KT) || KT % 16 != 0 || KT < 16 || KT > 64
#error "q4_pf_sparse_attn: KT (list entries per tile) is a multiple of 16 in [16, 64]"
#endif
#if !defined(LIST_ROW) || !defined(COUNT_W)
#error "q4_pf_sparse_attn: LIST_ROW and COUNT_W must be defined (kernels::qwen4exp)"
#endif
// a tensor-parallel card's heads (12 q / 1 kv) come in as -DQ4_Q_HEADS / -DQ4_KV_HEADS; unset, one
// card's.
#ifdef Q4_Q_HEADS
#define Q_HEADS Q4_Q_HEADS
#define KV_HEADS Q4_KV_HEADS
#else
#define Q_HEADS 24
#define KV_HEADS 2
#endif
#ifndef GQA
#define GQA 12
#endif
#ifndef HD
#define HD 256
#endif
#define SG 16
#define NDA (HD / 16)          /* 16 dim-atoms of O */
#define NKA (KT / 16)          /* key atoms per tile */
#ifndef SSCALE
#define SSCALE 0.0625f         /* 1 / sqrt(256) */
#endif
#if GQA * KV_HEADS != Q_HEADS || GQA < 1 || GQA > 16 || HD != 256
#error "q4_pf_sparse_attn: GQA = Q_HEADS / KV_HEADS in 1..16 (one or two sub-groups of 8 q heads), HD 256"
#endif

#include "bf16.h"
#ifndef KV8
#define KV8 0
#endif
// **QSA_IDX4** (set on the int8-cache binaries where it is faster; unset in every other): the cache rows of a
// lane's two list entries a tile (t0 + l, t0 + 16 + l) read 4 tiles ahead into a ring of registers, so no gathered K / V
// load waits on its list word (and, paged, its page word). The same rows, the same values: every O word.
// Set on _KV8 and Flash-Next's _KV8_I8SQ; not on the bf16 forms, Qwen4's _KV8_I8SQ or any _KV8_I8S.
#ifndef QSA_IDX4
#define QSA_IDX4 0
#endif
// WIDE: a lane's K and V loads 64 bytes (two dim atoms, four 8-dim blocks) - at GQA <= 8 and on the int8 cache; the
// bf16 GQA > 8 forms take 32 bytes, which is faster there. The same values either way.
#define WIDE (GQA <= 8 || KV8)
#if GQA <= 8 && KT != 32
#error "q4_pf_sparse_attn: GQA <= 8 splits a tile's two key atoms over the two sub-groups (KT 32)"
#endif
// **KV8_I8S** (the int8 prompt pass over the int8 cache, `--prefill-backend l0-int8`; the `_KV8_I8S` binaries): Q is
// int8 with QS [C][Q_HEADS] fp32 beside it (kv8.cl's writer under KV8_I8S: each rotated q row and head over its 256
// dims, s = amax / 127), and the scores are int8 DPAS of Q's and K's codes, 32 dims a step, into an int32 sum, then
// ((float(dot) x s_q) x s_k) x 1/16 - Qwen3.8's KV8_I8S rule (kv8.cl). Softmax, P and P.V are KV8's, unchanged.
#ifndef KV8_I8S
#define KV8_I8S 0
#endif
#if KV8_I8S && !KV8
#error "q4_pf_sparse_attn: KV8_I8S scores the int8 cache (KV8)"
#endif
// **KV8_I8S_QIN** (with KV8_I8S; the `_KV8_I8SQ` binaries): Q is KV8's bf16 rotated q and no QS: the work-group
// quantises its row's heads itself once, before the walk - kv8.cl's kv8_store_q to the bit (s = amax / 127 over the
// head's 256 bf16 values, q8 = s == 0 ? 0 : clamp(rint(q / s), -127, 127)) - and holds them as the int8 DPAS A
// operands. So a chunk with dense rows (whose flash reads the bf16 q) scores its sparse rows by int8 too, under `l0` and
// `l0-int8` alike; the scores are then the _KV8_I8S binary's on the writer's q8, every O word.
#ifndef KV8_I8S_QIN
#define KV8_I8S_QIN 0
#endif
#if KV8_I8S_QIN && !KV8_I8S
#error "q4_pf_sparse_attn: KV8_I8S_QIN quantises Q for KV8_I8S's scores"
#endif
#if KV8
#include "kv8_scheme.h"
#include "kv4.h"
#define KV_T char
#if KV8_I8S_QIN
#define KV8_SCALE_ARGS , __global const ushort* restrict Ks, __global const ushort* restrict Vs
#elif KV8_I8S
#define Q_T char
#define KV8_SCALE_ARGS , __global const ushort* restrict Ks, __global const ushort* restrict Vs, __global const float* restrict QS
#else
#define KV8_SCALE_ARGS , __global const ushort* restrict Ks, __global const ushort* restrict Vs
#endif
// An int8 as its exact bf16 bits; four codes as two bf16 pairs (kv8.cl's kv8_bf / kv8_bf4).
inline uint kv8_bf(char c) { return as_uint((float)c) >> 16; }
inline uint2 kv8_bf4(uint w) {
  const char4 c = as_char4(w);
  return (uint2)(kv8_bf(c.s0) | (kv8_bf(c.s1) << 16), kv8_bf(c.s2) | (kv8_bf(c.s3) << 16));
}
// 16 codes (one key's dim atom) as the DPAS B operand's 8 bf16 pairs
inline uint8 kv8_atom(__global const char* p) {
#if KV4
  const uint4 w = kv4_load16(p);
#else
  const uint4 w = vload4(0, (__global const uint*)p);
#endif
  return (uint8)(kv8_bf4(w.s0), kv8_bf4(w.s1), kv8_bf4(w.s2), kv8_bf4(w.s3));
}
// 32 codes (two of a key's dim atoms) as two DPAS B operands' 8 bf16 pairs each
inline uint16 kv8_atom2(__global const char* p) {
#if KV4
  const uint8 w = kv4_load32(p);
#else
  const uint8 w = vload8(0, (__global const uint*)p);
#endif
  return (uint16)(kv8_bf4(w.s0), kv8_bf4(w.s1), kv8_bf4(w.s2), kv8_bf4(w.s3), kv8_bf4(w.s4), kv8_bf4(w.s5),
                  kv8_bf4(w.s6), kv8_bf4(w.s7));
}
#else
#define KV_T ushort
#define KV8_SCALE_ARGS
#endif
#ifndef Q_T
#define Q_T ushort
#endif
#if KV8
#define V_ROW32(p, d) kv8_atom2(Vc + KV_BYTES(((size_t)(p) * KV_HEADS + j) * HD + (d)))
#define V_ROW8(p, d) kv8_atom8(Vc + KV_BYTES(((size_t)(p) * KV_HEADS + j) * HD + (d)))
// 8 codes as 4 bf16 pairs
inline uint4 kv8_atom8(__global const char* p) {
#if KV4
  const uint2 w = kv4_expand(*(__global const uint*)p);
#else
  const uint2 w = vload2(0, (__global const uint*)p);
#endif
  return (uint4)(kv8_bf4(w.s0), kv8_bf4(w.s1));
}
#else
#define V_ROW32(p, d) vload16(0, (__global const uint*)(Vc + ((size_t)(p) * KV_HEADS + j) * HD + (d)))
#define V_ROW8(p, d) vload4(0, (__global const uint*)(Vc + ((size_t)(p) * KV_HEADS + j) * HD + (d)))
#endif
// component i of a float8 (i uniform per lane, not per sub-group)
inline float comp8(float8 v, uint i) {
  return i == 0 ? v.s0 : i == 1 ? v.s1 : i == 2 ? v.s2 : i == 3 ? v.s3 : i == 4 ? v.s4 : i == 5 ? v.s5 : i == 6 ? v.s6 : v.s7;
}
inline float score_of(float dot) {
  return dot * SSCALE;
}
inline float8 m_safe(float8 m) { return select(m, (float8)(0.0f), isequal(m, (float8)(-INFINITY))); }

__attribute__((reqd_work_group_size(2 * SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void q4_pf_sparse_attn(__global const Q_T* restrict Q, __global const KV_T* restrict Kc,
                                __global const KV_T* restrict Vc, __global const uint* restrict lists,
                                __global float* restrict O, uint r0, uint rows KV8_SCALE_ARGS
#ifdef KV_PAGED
                                , __global const uint* restrict pages
#endif
                                ) {
  const uint s = get_sub_group_id(), l = get_sub_group_local_id();
  const uint m = r0 + get_group_id(0);                 // the chunk's row
  const uint j = get_group_id(1);                      // kv head
#if GQA > 8
  const uint hb = j * GQA + 8u * s;                    // the sub-group's first q head
  const uint nh = s == 0 ? 8u : GQA - 8u;              // its live heads (8, 4)
#else
  const uint hb = j * GQA, nh = GQA;                   // every q head of kv head j, in both sub-groups
#endif
  __global const uint* restrict list = lists + (size_t)m * LIST_ROW;
  const uint count = list[COUNT_W];

  // o[mb] component r = dim 128 s + 8 mb + r, lane = head j GQA + lane (lanes past GQA: the zero-padded rows)
#define NMB (HD / 2 / 8)
  float8 o[NMB];
#pragma unroll
  for (uint mb = 0; mb < NMB; ++mb) o[mb] = (float8)(0.0f);
  __local ushort Ps[2][16][KT];   // [tile parity][head row 8 s + r][list entry]: P as the B operand's source
  __local float Cs[2][16];        // [tile parity][head row]: the tile's correction
  __local float Ls[16];           // the rows' sums at the end
#if GQA <= 8
  __local float Ms[2][8];         // [sub-group][head]: its atom's max
  __local float Pf[16][8];        // [lane][head]: sub-group 1's p
#endif
  float8 mrow = (float8)(-INFINITY), lsum = (float8)(0.0f);

#if KV8
  // a key's dims 32 k2 .. 32 k2 + 31 as 16 bf16 pairs from one 32-byte load; its K scale into the scores' lane
#if KV4
#define K_CODES(p, kk) kv4_load32(Kc + (((size_t)(p) * KV_HEADS + j) * HD + 32u * (kk)) / 2)
#else
#define K_CODES(p, kk) vload8(0, (__global const uint*)(Kc + ((size_t)(p) * KV_HEADS + j) * HD + 32u * (kk)))
#endif
#define K_ATOM2(p, k2) kv8_atom2(Kc + KV_BYTES(((size_t)(p) * KV_HEADS + j) * HD + 32u * (k2)))
#define K_ATOM(p, kk) kv8_atom(Kc + KV_BYTES(((size_t)(p) * KV_HEADS + j) * HD + 16u * (kk)))
#define K_SCALE(b) sacc[b] *= kv8_f16f(Ks[(size_t)kp[b] * KV_HEADS + j]);
#else
#define K_ATOM2(p, k2) vload16(0, (__global const uint*)(Kc + ((size_t)(p) * KV_HEADS + j) * HD + 32u * (k2)))
#define K_ATOM(p, kk) vload8(0, (__global const uint*)(Kc + ((size_t)(p) * KV_HEADS + j) * HD + 16u * (kk)))
#define K_SCALE(b)
#endif
  // Q as the DPAS A operand for dims 16 kk .. 16 kk + 15: component r = head hb + r (zero past nh), lane = the dim.
#define Q_ATOM(kk, qa)                                                                       \
  {                                                                                          \
    ushort t_[8];                                                                            \
    _Pragma("unroll") for (uint r = 0; r < 8; ++r)                                           \
      t_[r] = r < nh ? Q[((size_t)m * Q_HEADS + hb + r) * HD + 16u * (kk) + l] : (ushort)0;  \
    qa = as_short8(vload8(0, t_));                                                           \
  }
#if GQA <= 8 && !KV8
  // The bf16 GQA <= 8 forms read Q's A operands from local memory, staged once: Q does not change over the walk, so
  // its 128 scalar loads above were hoisted out of it into registers beside o's 128 and spilled 1216 - 1536 bytes a
  // thread (and that kernel's scratch writes faulted card 0 in tp once the 16-row decode list's kernels had run on
  // the card: a repeat request then a 31k prompt). The barriers in the walk keep these reads in it. Same values.
  __local short8 Qa[HD / 16][16];   // [dim atom][lane]
  for (uint kk = s; kk < HD / 16; kk += 2) {
    short8 qa;
    Q_ATOM(kk, qa)
    Qa[kk][l] = qa;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#undef Q_ATOM
#define Q_ATOM(kk, qa) qa = Qa[kk][l];
#endif
#if KV8_I8S_QIN
  // the sub-group's heads quantised from the bf16 q (component r = head hb + r; 0 past nh): lane l reads the dim pairs
  // 32 kk + 2 l, + 1 of each head, the A operands' layout below, and the head's amax is the sub-group's
  float8 qsr;
  short8 qa8[HD / 32u];
  {
    float t_[8];
    ushort a_[HD / 32u][8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      t_[r] = 0.0f;
#pragma unroll
      for (uint kk = 0; kk < HD / 32u; ++kk) a_[kk][r] = (ushort)0;
      if (r < nh) {   // uniform over the sub-group
        __global const uint* restrict qw = (__global const uint*)(Q + ((size_t)m * Q_HEADS + hb + r) * HD);
        uint w_[HD / 32u];
        float am = 0.0f;
#pragma unroll
        for (uint kk = 0; kk < HD / 32u; ++kk) {
          w_[kk] = qw[16u * kk + l];
          am = fmax(am, fmax(fabs(bf16f((ushort)w_[kk])), fabs(bf16f((ushort)(w_[kk] >> 16)))));
        }
        const float sf = sub_group_reduce_max(am) / 127.0f;
        t_[r] = sf;
#pragma unroll
        for (uint kk = 0; kk < HD / 32u; ++kk) {
          float lo = sf == 0.0f ? 0.0f : rint(bf16f((ushort)w_[kk]) / sf);
          float hi = sf == 0.0f ? 0.0f : rint(bf16f((ushort)(w_[kk] >> 16)) / sf);
          lo = fmin(fmax(lo, -127.0f), 127.0f);
          hi = fmin(fmax(hi, -127.0f), 127.0f);
          a_[kk][r] = (ushort)((uchar)(char)(int)lo | ((uint)(uchar)(char)(int)hi << 8));
        }
      }
    }
    qsr = vload8(0, t_);
#pragma unroll
    for (uint kk = 0; kk < HD / 32u; ++kk) qa8[kk] = as_short8(vload8(0, a_[kk]));
  }
#define Q8_ATOM(kk, qa) qa = qa8[kk];
#define Q8_FOR _Pragma("unroll") for   /* qa8 indexed by constants: kept in registers */
#elif KV8_I8S
  // the sub-group's heads' q scales (component r = head hb + r; 0 past nh, whose rows are never written)
  float8 qsr;
  {
    float t_[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r) t_[r] = r < nh ? QS[(size_t)m * Q_HEADS + hb + r] : 0.0f;
    qsr = vload8(0, t_);
  }
#define Q8_ATOM(kk, qa)                                                                      \
  {                                                                                          \
    ushort t_[8];                                                                            \
    _Pragma("unroll") for (uint r = 0; r < 8; ++r)                                           \
      t_[r] = r < nh ? ((__global const ushort*)(Q + ((size_t)m * Q_HEADS + hb + r) * HD + 32u * (kk)))[l] : (ushort)0; \
    qa = as_short8(vload8(0, t_));                                                           \
  }
#define Q8_FOR for
#endif
#if KV8_I8S
  // Q's int8 A operand for dims 32 kk .. 32 kk + 31: component r = head hb + r, lane l = dims 32 kk + 2 l, + 1; K's B
  // operand a key's 32 codes (lane = key, 8 words of 4 codes, the lowest dim low), one 32-byte load
#define DOTS()                                                                               \
  int8 iacc[NKA];                                                                            \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) iacc[b] = (int8)(0);                      \
  Q8_FOR (uint kk = 0; kk < HD / 32u; ++kk) {                                               \
    short8 qa;                                                                               \
    Q8_ATOM(kk, qa)                                                                          \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                       \
      const uint8 kb = K_CODES(kp[b], kk); \
      iacc[b] = intel_sub_group_i8_i8_matrix_mad_k32(qa, as_int8(kb), iacc[b]);              \
    }                                                                                        \
  }                                                                                          \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = convert_float8(iacc[b]) * qsr;
#elif WIDE
// two dim atoms a step: each key's 32 dims one 64-byte load (a whole cache line), atom 2 k2 then 2 k2 + 1 into the sum
#define DOTS()                                                                               \
  for (uint k2 = 0; k2 < NDA / 2u; ++k2) {                                                   \
    short8 qa0, qa1;                                                                         \
    Q_ATOM(2u * k2, qa0)                                                                     \
    Q_ATOM(2u * k2 + 1u, qa1)                                                                \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                       \
      const uint16 kb = K_ATOM2(kp[b], k2);                                                  \
      sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa0, as_int8(kb.lo), sacc[b]);      \
      sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa1, as_int8(kb.hi), sacc[b]);      \
    }                                                                                        \
  }
#else
#define DOTS()                                                                               \
  for (uint kk = 0; kk < NDA; ++kk) {                                                        \
    short8 qa;                                                                               \
    Q_ATOM(kk, qa)                                                                           \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                       \
      const uint8 kb = K_ATOM(kp[b], kk);                                                    \
      sacc[b] = intel_sub_group_bf16_bf16_matrix_mad_k16(qa, as_int8(kb), sacc[b]);          \
    }                                                                                        \
  }
#endif
  // The tile's scores: sacc[b] component r = head r, lane = list entry t0 + 16 b + l (its position kp[b]).
#ifdef KV_PAGED
#define ROW_OF(e) (pages[list[e] / KV_PAGED] * KV_PAGED + list[e] % KV_PAGED)
#else
#define ROW_OF(e) list[e]
#endif
#if QSA_IDX4
  // entry t0 + 16 b + l of the tile at tbase: kq.s0 (b = 0) or kq.s1 (b = 1) - the tile's rows from the ring
#define KP_LOAD(t0)                                                                          \
  uint kp[NKA];                                                                              \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b)                                           \
    kp[b] = (((t0) - tbase) / 16u + b) != 0u ? kq.s1 : kq.s0;
#elif defined(KV_PAGED)
#define KP_LOAD(t0)                                                                          \
  uint kp[NKA];                                                                              \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                         \
    const uint p_ = list[min((t0) + 16u * b + l, count - 1u)];                               \
    kp[b] = pages[p_ / KV_PAGED] * KV_PAGED + p_ % KV_PAGED;                                 \
  }
#else
#define KP_LOAD(t0)                                                                          \
  uint kp[NKA];                                                                              \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b)                                           \
    kp[b] = list[min((t0) + 16u * b + l, count - 1u)];
#endif
#define SCORES(t0)                                                                           \
  KP_LOAD(t0)                                                                                \
  float8 sacc[NKA];                                                                          \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) sacc[b] = (float8)(0.0f);                 \
  DOTS()                                                                                     \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                         \
    const bool live = (t0) + 16u * b + l < count;                                            \
    K_SCALE(b)                                                                               \
    sacc[b].s0 = live ? score_of(sacc[b].s0) : -INFINITY;                                    \
    sacc[b].s1 = live ? score_of(sacc[b].s1) : -INFINITY;                                    \
    sacc[b].s2 = live ? score_of(sacc[b].s2) : -INFINITY;                                    \
    sacc[b].s3 = live ? score_of(sacc[b].s3) : -INFINITY;                                    \
    sacc[b].s4 = live ? score_of(sacc[b].s4) : -INFINITY;                                    \
    sacc[b].s5 = live ? score_of(sacc[b].s5) : -INFINITY;                                    \
    sacc[b].s6 = live ? score_of(sacc[b].s6) : -INFINITY;                                    \
    sacc[b].s7 = live ? score_of(sacc[b].s7) : -INFINITY;                                    \
  }
#define ROWMAX()                                                                             \
  float8 tmax = (float8)(-INFINITY);                                                         \
  _Pragma("unroll") for (uint b = 0; b < NKA; ++b) tmax = fmax(tmax, sacc[b]);               \
  float8 mnew;                                                                               \
  mnew.s0 = fmax(mrow.s0, sub_group_reduce_max(tmax.s0));                                    \
  mnew.s1 = fmax(mrow.s1, sub_group_reduce_max(tmax.s1));                                    \
  mnew.s2 = fmax(mrow.s2, sub_group_reduce_max(tmax.s2));                                    \
  mnew.s3 = fmax(mrow.s3, sub_group_reduce_max(tmax.s3));                                    \
  mnew.s4 = fmax(mrow.s4, sub_group_reduce_max(tmax.s4));                                    \
  mnew.s5 = fmax(mrow.s5, sub_group_reduce_max(tmax.s5));                                    \
  mnew.s6 = fmax(mrow.s6, sub_group_reduce_max(tmax.s6));                                    \
  mnew.s7 = fmax(mrow.s7, sub_group_reduce_max(tmax.s7));                                    \
  const float8 msafe = m_safe(mnew);
#define ROWSUM(psum, rsum)                                                                   \
  float8 rsum;                                                                               \
  rsum.s0 = sub_group_reduce_add(psum.s0); rsum.s1 = sub_group_reduce_add(psum.s1);          \
  rsum.s2 = sub_group_reduce_add(psum.s2); rsum.s3 = sub_group_reduce_add(psum.s3);          \
  rsum.s4 = sub_group_reduce_add(psum.s4); rsum.s5 = sub_group_reduce_add(psum.s5);          \
  rsum.s6 = sub_group_reduce_add(psum.s6); rsum.s7 = sub_group_reduce_add(psum.s7);
#define TO_BF16(pa, p)                                                                       \
  pa.s0 = as_short(rne_bf16(p.s0)); pa.s1 = as_short(rne_bf16(p.s1));                        \
  pa.s2 = as_short(rne_bf16(p.s2)); pa.s3 = as_short(rne_bf16(p.s3));                        \
  pa.s4 = as_short(rne_bf16(p.s4)); pa.s5 = as_short(rne_bf16(p.s5));                        \
  pa.s6 = as_short(rne_bf16(p.s6)); pa.s7 = as_short(rne_bf16(p.s7));
  // the tile's P rows of this sub-group's heads into Ps[t] (lane = entry), its corrections into Cs[t]; after the
  // barrier each sub-group's half of the dims (PV_T_ACC): o *= corr (lane = head), then o += V^T P^T an atom at a time
#define PV_T_PUT(t)                                                                                     \
  {                                                                                                     \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                  \
      const ushort8 pw = as_ushort8(pa[b]);                                                             \
      Ps[t][8 * s + 0][16 * b + l] = pw.s0; Ps[t][8 * s + 1][16 * b + l] = pw.s1;                     \
      Ps[t][8 * s + 2][16 * b + l] = pw.s2; Ps[t][8 * s + 3][16 * b + l] = pw.s3;                     \
      Ps[t][8 * s + 4][16 * b + l] = pw.s4; Ps[t][8 * s + 5][16 * b + l] = pw.s5;                     \
      Ps[t][8 * s + 6][16 * b + l] = pw.s6; Ps[t][8 * s + 7][16 * b + l] = pw.s7;                     \
    }                                                                                                   \
    if (l < 8) Cs[t][8 * s + l] = comp8(corr, l);                                                       \
  }
#define PV_T_ACC(t)                                                                                     \
  {                                                                                                     \
    const float cl = Cs[t][l];                                                                          \
    _Pragma("unroll") for (uint mb = 0; mb < NMB; ++mb) o[mb] *= cl;                                    \
    _Pragma("unroll") for (uint b = 0; b < NKA; ++b) {                                                  \
      const int8 pb = as_int8(vload8(0, (__local const uint*)&Ps[t][l][16 * b]));                       \
      V_DPAS(b)                                                                                         \
    }                                                                                                   \
  }
#if WIDE
// o += the A operand of a key's 32 dims (one 64-byte load) x pb, four 8-dim blocks
#define V_DPAS(b)                                                                                       \
  _Pragma("unroll") for (uint q = 0; q < NMB / 4; ++q) {                                                \
    const uint16 v = V_ROW32(kp[b], 128u * s + 32u * q);                                                \
    o[4 * q] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v.s0123), pb, o[4 * q]);             \
    o[4 * q + 1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v.s4567), pb, o[4 * q + 1]);     \
    o[4 * q + 2] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v.s89ab), pb, o[4 * q + 2]);     \
    o[4 * q + 3] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v.scdef), pb, o[4 * q + 3]);     \
  }
#else
#define V_DPAS(b)                                                                                       \
  _Pragma("unroll") for (uint q = 0; q < NMB / 2; ++q) {                                                \
    const uint4 v0 = V_ROW8(kp[b], 128u * s + 16u * q), v1 = V_ROW8(kp[b], 128u * s + 16u * q + 8u);   \
    o[2 * q] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v0), pb, o[2 * q]);                  \
    o[2 * q + 1] = intel_sub_group_bf16_bf16_matrix_mad_k16(as_short8(v1), pb, o[2 * q + 1]);          \
  }
#endif
#if QSA_IDX4
  // kr[i]: the rows of the tile i ahead (entries past the count read entry count - 1, as KP_LOAD's)
#define RING_ROWS(tt) (uint2)(ROW_OF(min((tt) + l, count - 1u)), ROW_OF(min((tt) + 16u + l, count - 1u)))
  uint2 kr[4];
#pragma unroll
  for (uint i = 0; i < 4u; ++i) kr[i] = RING_ROWS(i * KT);
#endif
  uint tp = 0;
  for (uint t0 = 0; t0 < count; t0 += KT) {
#if QSA_IDX4
    const uint tbase = t0;
    const uint2 kq = kr[0];
    kr[0] = kr[1]; kr[1] = kr[2]; kr[2] = kr[3];
    kr[3] = RING_ROWS(min(t0 + 4u * KT, count - 1u));
#endif
#if GQA <= 8
    // sub-group s scores the tile's atom s (entries t0 + 16 s ..), the tile's max per head from both through Ms; its P
    // rows into Ps, sub-group 1's fp32 p to sub-group 0 (Pf) for the row sum p0 + p1 - the one-sub-group walk's values
    float8 mnew;
    {
#undef NKA
#define NKA 1u
      SCORES(t0 + 16u * s)
      float8 red;
      red.s0 = sub_group_reduce_max(sacc[0].s0); red.s1 = sub_group_reduce_max(sacc[0].s1);
      red.s2 = sub_group_reduce_max(sacc[0].s2); red.s3 = sub_group_reduce_max(sacc[0].s3);
      red.s4 = sub_group_reduce_max(sacc[0].s4); red.s5 = sub_group_reduce_max(sacc[0].s5);
      red.s6 = sub_group_reduce_max(sacc[0].s6); red.s7 = sub_group_reduce_max(sacc[0].s7);
      if (l < 8) Ms[s][l] = comp8(red, l);
      barrier(CLK_LOCAL_MEM_FENCE);
      mnew = fmax(mrow, fmax(vload8(0, Ms[0]), vload8(0, Ms[1])));
      const float8 msafe = m_safe(mnew);
      const float8 corr = exp(mrow - msafe);
      const float8 p = exp(sacc[0] - msafe);
      short8 pa;
#if KV8
      const float8 pv = p * kv8_f16f(Vs[(size_t)kp[0] * KV_HEADS + j]);
      TO_BF16(pa, pv)
#else
      TO_BF16(pa, p)
#endif
      const ushort8 pw = as_ushort8(pa);
      Ps[0][0][16 * s + l] = pw.s0; Ps[0][1][16 * s + l] = pw.s1; Ps[0][2][16 * s + l] = pw.s2;
      Ps[0][3][16 * s + l] = pw.s3; Ps[0][4][16 * s + l] = pw.s4; Ps[0][5][16 * s + l] = pw.s5;
      Ps[0][6][16 * s + l] = pw.s6; Ps[0][7][16 * s + l] = pw.s7;
      if (s != 0) vstore8(p, 0, Pf[l]);
      else if (l < 8) Cs[0][l] = comp8(corr, l);
      barrier(CLK_LOCAL_MEM_FENCE);
      if (s == 0) {
        const float8 psum = p + vload8(0, Pf[l]);
        ROWSUM(psum, rsum)
        lsum = lsum * corr + rsum;
      }
#undef NKA
#define NKA (KT / 16)
    }
    mrow = mnew;
    {
      KP_LOAD(t0)
      PV_T_ACC(0)
    }
#else
    SCORES(t0)
    ROWMAX()
    const float8 corr = exp(mrow - msafe);       // mrow = -INF before a row's first key: exp(-INF) = 0
    float8 psum = (float8)(0.0f);
    short8 pa[NKA];
#pragma unroll
    for (uint b = 0; b < NKA; ++b) {
      const float8 p = exp(sacc[b] - msafe);     // masked: exp(-INF) = 0
      psum += p;
#if KV8
      const float8 pv = p * kv8_f16f(Vs[(size_t)kp[b] * KV_HEADS + j]);
      TO_BF16(pa[b], pv)
#else
      TO_BF16(pa[b], p)
#endif
    }
    ROWSUM(psum, rsum)
    lsum = lsum * corr + rsum;
    mrow = mnew;
    PV_T_PUT(tp)
    barrier(CLK_LOCAL_MEM_FENCE);
    PV_T_ACC(tp)
    tp ^= 1u;
#endif
  }
#undef Q_ATOM
#undef Q8_ATOM
#undef Q8_FOR
#undef SCORES
#undef DOTS
#undef ROWMAX
#undef ROWSUM
#undef TO_BF16
#undef K_ATOM2
#undef K_ATOM
#undef K_SCALE
#undef ROW_OF
#undef RING_ROWS

#undef PV_T_PUT
#undef PV_T_ACC
#undef V_DPAS
  // The epilogue: O[h][m][128 s + 8 mb + r], h = j GQA + lane for the live heads (lane < GQA). An empty list (count 0 -
  // q4_qsa_select never writes one: count >= 2048) ran no tile: O 0, not 0 / 0.
  if (l < 8) Ls[8 * s + l] = comp8(lsum, l);
  barrier(CLK_LOCAL_MEM_FENCE);
  const float L = Ls[l];
  if (l < GQA)
#pragma unroll
    for (uint mb = 0; mb < NMB; ++mb) {
      const float8 w = count != 0u ? o[mb] / L : (float8)(0.0f);
      vstore8(w, 0, O + ((size_t)(j * GQA + l) * rows + m) * HD + 128u * s + 8u * mb);
    }
}
