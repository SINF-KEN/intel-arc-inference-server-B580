// df_select_seqs16.cl - DFlash 2's candidate selector walk of the batched draft over SIXTEEN requests: df_select.cl's
// SEQS walk (V2, the plain selector rows: no FOLD, no SEL_CAP) with sixteen Controls and sixteen readbacks bound where
// that source binds four or eight. Read its header first: the walk, the pick, the readback's words.
//
//   df_select(seqs, ctrl0..15, cand, unary, hid, pred, succ, out0..15)   grid (blocks), WG TOPK x QS (256)
//     seqs  uint [ROWS + 8 x 16]: per row its block, then per block row0, rows, pos, K, anchor, the temperature's
//           bits, seed lo, seed hi (df_prep.cl's table)
//     cand u32 / unary fp32 [ROWS - 1][TOPK]: head row row0 + j is the block's draft row j
//     hid  fp32 [ROWS][RANK]: the selector's projection, row row0 + j + 1 for draft row j
//     pred, succ  bf16 [VROWS][RANK]: the codebooks
//   Work-group z is block z of the table: its drafts into ctrl<z>[CTRL_CUR + 1 + j] and its readback out<z>
//   (DFlashDraftOut's words); a block with rows 0 returns at once.
//
// The walk is df_select.cl's statement by statement - a row's candidates, unary and successor slices read before the
// walk, lane (c, q) summing its RANK / QS slice ascending, lane c the QS slices ascending, the pick on sub-group 0 -
// so a block's drafts, scores and readback words are those of the four- and eight-block builds for the same table
// words and rows. Only the Control and the readback a work-group writes are picked among sixteen.
//
// Registers (128 a thread): a lane's 7 x RANK / QS successor words, 7 candidates and unary; the 32 pointers are read
// once at entry, two stay. Threads: a work-group is 16 sub-groups and 1 KB of SLM; the sixteen work-groups of a launch
// are 256 threads, resident on four Xe-cores at 128 registers.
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
#define WG (TOPK * QS)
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
#if TOPK != 16 || QS != 16
#error "a candidate's QS lanes and the TOPK picking lanes are each one 16-lane sub-group"
#endif
#if !defined(SEQS) || SEQS != 16 || !defined(ROWS) || (ROWS != 32 && ROWS != 64)
#error "df_select_seqs16: SEQS 16 over a table of ROWS 32 or 64"
#endif
#if (defined(V2) && !V2) || defined(FOLD) || defined(SEL_CAP) || defined(DSPINE)
#error "df_select_seqs16: DFlash 2's walk over plain selector rows (no FOLD, SEL_CAP or DSPINE)"
#endif
#if !defined(RANK) || (RANK % QS) != 0 || !defined(VROWS) || !defined(CTRL_CUR)
#error "df_select_seqs16: RANK a multiple of QS, VROWS (the codebooks' rows) and CTRL_CUR"
#endif
#define PER (RANK / QS)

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

#define SQ(z, f) seqs[ROWS + 8 * (z) + (f)]
#define RJ(j) (row0 + (j))
// one of four by the block's low two bits, one of sixteen by all four (uniform in the work-group)
#define PICK4(z, a, b, c, d) ((z) == 0 ? (a) : (z) == 1 ? (b) : (z) == 2 ? (c) : (d))
#define PICK16(z, p)                                                                         \
  ((z) < 8 ? ((z) < 4 ? PICK4(z, p##0, p##1, p##2, p##3) : PICK4((z) - 4, p##4, p##5, p##6, p##7)) \
           : ((z) < 12 ? PICK4((z) - 8, p##8, p##9, p##10, p##11) : PICK4((z) - 12, p##12, p##13, p##14, p##15)))

__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(QS)))
__kernel void df_select(__global const uint* restrict seqs,
                        __global uint* restrict ctrl0, __global uint* restrict ctrl1, __global uint* restrict ctrl2,
                        __global uint* restrict ctrl3, __global uint* restrict ctrl4, __global uint* restrict ctrl5,
                        __global uint* restrict ctrl6, __global uint* restrict ctrl7, __global uint* restrict ctrl8,
                        __global uint* restrict ctrl9, __global uint* restrict ctrl10, __global uint* restrict ctrl11,
                        __global uint* restrict ctrl12, __global uint* restrict ctrl13, __global uint* restrict ctrl14,
                        __global uint* restrict ctrl15,
                        __global const uint* restrict cand, __global const float* restrict unary,
                        __global const float* restrict hid, __global const ushort* restrict pred,
                        __global const ushort* restrict succ,
                        __global uint* restrict out0, __global uint* restrict out1, __global uint* restrict out2,
                        __global uint* restrict out3, __global uint* restrict out4, __global uint* restrict out5,
                        __global uint* restrict out6, __global uint* restrict out7, __global uint* restrict out8,
                        __global uint* restrict out9, __global uint* restrict out10, __global uint* restrict out11,
                        __global uint* restrict out12, __global uint* restrict out13, __global uint* restrict out14,
                        __global uint* restrict out15) {
  __local float part[TOPK * QS];
  __local uint prev_l;
  const uint lid = get_local_id(0);
  const uint z = get_group_id(0), row0 = SQ(z, 0);
  if (SQ(z, 1) == 0) return;   // the slot drafts nothing this step (uniform: the whole group returns)
  __global uint* restrict ctrl = PICK16(z, ctrl);
  __global uint* restrict out = PICK16(z, out);
  const uint p = SQ(z, 2), anchor = SQ(z, 4);
  uint K = SQ(z, 3);
  if (K > ROWS - 1 - row0) K = ROWS - 1 - row0;
  if (K > MAXR - 1) K = MAXR - 1;
  const float T = as_float(SQ(z, 5));
  const uint seed_lo = SQ(z, 6), seed_hi = SQ(z, 7);
  if (lid == 0) {
    prev_l = anchor;
    out[OUT_K] = K;
    out[OUT_ANCHOR] = anchor;
    out[OUT_POS] = p;
  }
  // before the walk: the picking lane's candidate and unary a row; lane (c, q)'s slice of candidate c's successor
  // row a row (0 past the codebooks: the walk's 0.0f), and candidate c's predecessor row prefetched for the row
  // after (its pick's)
  const uint c = lid / QS, q = lid % QS;
  uint pc[MAXR - 1];
  float pu[MAXR - 1];
  ushort sv[MAXR - 1][PER];
#pragma unroll
  for (uint j = 0; j < MAXR - 1; ++j) {
    pc[j] = 0;
    pu[j] = 0.0f;
    if (j < K) {
      if (lid < TOPK) {
        pc[j] = cand[(size_t)RJ(j) * TOPK + lid];
        pu[j] = unary[(size_t)RJ(j) * TOPK + lid];
      }
      const uint id = cand[(size_t)RJ(j) * TOPK + c];
#pragma unroll
      for (uint k = 0; k < PER; ++k) sv[j][k] = id >= VROWS ? (ushort)0 : succ[(size_t)id * RANK + q * PER + k];
      if (j + 1 < K && id < VROWS) prefetch(pred + (size_t)id * RANK + q * PER, PER);
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (uint j = 0; j < MAXR - 1; ++j) {
    if (j >= K) break;   // uniform
    const uint prev = prev_l;
    {
      __global const float* hr = hid + (size_t)(RJ(j) + 1) * RANK;
      float a = 0.0f;
      if (prev < VROWS)   // an engine bug (an id past the codebooks) scores 0, never reads past them
#pragma unroll
        for (uint k = 0; k < PER; ++k) {
          const uint r = q * PER + k;
          const float P = bf16f(pred[(size_t)prev * RANK + r]) * hr[r];
          a = a + P * bf16f(sv[j][k]);
        }
      part[c * QS + q] = a;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (lid < TOPK) {   // sub-group 0, lane lid = candidate lid
      float t = 0.0f;
      for (uint w = 0; w < QS; ++w) t = t + part[lid * QS + w];
      const float sc = pu[j] + t;
      float x = sc;
      if (T != 0.0f) {
        const float u = murmur3_uniform(seed_lo, seed_hi, p + j + SALT, pc[j]);
        x = x / T - log(-log1p(-u));
      }
      // a walk over c ascending that takes the first non-NaN x, then any strictly larger: the lowest c holding the
      // largest non-NaN x; c 0 when every x is NaN
      const float m = sub_group_reduce_max(isnan(x) ? -INFINITY : x);
      const uint low = sub_group_reduce_min(!isnan(x) && x == m ? lid : (uint)TOPK);
      const uint best = low == TOPK ? 0 : low;
      const uint id = sub_group_broadcast(pc[j], best);
      out[OUT_CAND + j * TOPK + lid] = pc[j];
      out[OUT_UNARY + j * TOPK + lid] = as_uint(pu[j]);
      out[OUT_SCORES + j * TOPK + lid] = as_uint(sc);
      if (lid == 0) {
        out[OUT_IDS + j] = id;
        out[OUT_CHOSEN + j] = best;
        ctrl[CTRL_CUR + 1 + j] = id;
        prev_l = id;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}
