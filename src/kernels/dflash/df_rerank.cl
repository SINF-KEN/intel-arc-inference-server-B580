#ifdef DF_MERGE
// `--parallel tp`'s split head over the vocabulary halves: per draft row (R of them) the two cards' df_rerank outputs
// (ID_BASE builds: ids global, best first, values scaled; NO_IDX at the end of a short list) merged into the best 16
// by value, the lower id on a tie - the whole head's order over the union of both halves' candidates.
#define NO_IDX 0x7FFFFFFFu
__kernel void df_rerank_merge(__global const uint* restrict c0, __global const float* restrict u0,
                              __global const uint* restrict c1, __global const float* restrict u1,
                              __global uint* restrict cand, __global float* restrict unary) {
  const uint r = get_global_id(0);
  if (r >= R) return;
  const size_t o = (size_t)r * 16;
  uint a = 0, b = 0;
  for (uint j = 0; j < 16; ++j) {   // a + b = j < 16: neither list runs out
    const uint ia = c0[o + a], ib = c1[o + b];
    const float va = u0[o + a], vb = u1[o + b];
    const int take_a = ib == NO_IDX || (ia != NO_IDX && (va > vb || (va == vb && ia < ib)));
    cand[o + j] = take_a ? ia : ib;
    unary[o + j] = take_a ? va : vb;
    if (take_a) ++a;
    else ++b;
  }
}
#else
// gather the C (64, or 80 for 2-bit head) original int8 head rows and rerank their exact
// dots to the selector's top16, in two launches:
//   df_rerank      grid (C / RR_CANDS, R): a 16-lane sub-group a candidate, RR_CANDS of them a work-group. Lane l sums
//                  k = l, l + 16, ... ascending (one byte of each [16 k][16 n] tile, the sub-group's 16 bytes one
//                  tile's), then the 16 lane sums in lane order; the row's x staged in SLM by each work-group. The
//                  candidate's value (-inf for an id past USED) into score[r][c].
//   df_rerank_top  grid (R), a work-item a candidate: the top 16 by rank - each candidate counts the ones better than
//                  it (larger value, then the lower id, then the earlier place).
// A candidate's 16 bytes a tile span the tile's four 64-byte lines: 7 rows x 64 candidates at K 2048 fetch 14.7 MB.
// A work-group of RR_CANDS candidates spreads the rows' 448 sub-groups over every Xe core. The same sums in the same
// order: bitwise the one-launch form. `score` is the caller's scratch (the candidate select's parts, spent by then). The original head
// stays shared with verify.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF
#ifndef C
#define C 64   /* the candidates a row (80 for the 2-bit head) */
#endif
// GEMV_KMAJOR 1 reads the head's tiles k-major in blocks of GEMV_KMAJOR_B 16-k steps
// ([K/16/B][N/16][B][16 k][16 n], loader::int8_tiled_index at a head width; N the head's rows) - the same bytes in
// the same order.
#ifndef GEMV_KMAJOR
#define GEMV_KMAJOR 0
#endif
#ifndef GEMV_KMAJOR_B
#define GEMV_KMAJOR_B 1
#endif
#define RR_CANDS 8   /* kernels::dflash::kRerankCands */
#define RR_WG (RR_CANDS * 16)
#if C % RR_CANDS != 0
#error "df_rerank: whole work-groups of RR_CANDS candidates"
#endif
#define NO_IDX 0x7FFFFFFFu
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }
// candidate a before b: the larger score, then the lower id, then the earlier place (NaN never: not live)
inline int ahead(float sa, uint ta, uint ia, float sb, uint tb, uint ib) {
  return sa > sb || (sa == sb && (ta < tb || (ta == tb && ia < ib)));
}

__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(RR_WG, 1, 1)))
__kernel void df_rerank(__global const char* restrict w, __global const float* restrict scales,
                         __global const ushort* restrict x, __global const uint* restrict ids,
                         __global float* restrict score) {
  const uint lid = get_local_id(0), r = get_group_id(1), lane = get_sub_group_local_id();
  const uint c = get_group_id(0) * RR_CANDS + get_sub_group_id();
  __local float xs[K];
  for (uint k = lid; k < K; k += RR_WG) xs[k] = bf16f(x[(size_t)r * K + k]);
  barrier(CLK_LOCAL_MEM_FENCE);
#if GEMV_KMAJOR
#define I8_OFF(k16) (((size_t)(k16) / GEMV_KMAJOR_B * (N / 16) * GEMV_KMAJOR_B + (k16) % GEMV_KMAJOR_B) * 256)
#else
#define I8_OFF(k16) ((size_t)(k16) * 256)
#endif
#ifdef IN_BASE   /* a TP card's half: the ids global, its rows from its first */
  const uint id = ids[(size_t)r * C + c] - IN_BASE;
#else
  const uint id = ids[(size_t)r * C + c];
#endif
  float a = 0;
  if (id < USED) {
#if GEMV_KMAJOR
    __global const char* col = w + (size_t)(id / 16) * GEMV_KMAJOR_B * 256 + id % 16 + lane * 16;
#else
    __global const char* col = w + (size_t)(id / 16) * (K / 16) * 256 + id % 16 + lane * 16;
#endif
    __attribute__((opencl_unroll_hint(8)))
    for (uint t = 0; t < K / 16; ++t) a = a + (float)col[I8_OFF(t)] * xs[t * 16 + lane];
  }
  float sum = 0;
  for (uint s = 0; s < 16; ++s) sum = sum + sub_group_broadcast(a, s);
  if (lane == 0) score[(size_t)r * C + c] = id < USED ? sum * scales[id] : -INFINITY;
}

__attribute__((reqd_work_group_size(C, 1, 1)))
__kernel void df_rerank_top(__global const uint* restrict ids, __global const float* restrict score,
                            const float mult, const float cap, __global uint* restrict cand,
                            __global float* restrict unary) {
  const uint lid = get_local_id(0), r = get_group_id(0);
  __local float scores[C];
  __local uint tokens[C];
  {
    const uint token = ids[(size_t)r * C + lid];
    const float v = score[(size_t)r * C + lid];
    tokens[lid] = token < USED && v == v ? token : NO_IDX;
    scores[lid] = v;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint t = tokens[lid];
  const float v = scores[lid];
  uint rank = 0, live = 0;
  for (uint c = 0; c < C; ++c) {
    const uint tc = tokens[c];
    live += tc != NO_IDX;
    rank += tc != NO_IDX && ahead(scores[c], tc, c, v, t, lid);
  }
  if (t != NO_IDX && rank < 16) {
#ifdef ID_BASE   /* a TP card's vocabulary half - its first id */
    cand[(size_t)r * 16 + rank] = t + ID_BASE;
#else
    cand[(size_t)r * 16 + rank] = t;
#endif
    float u = v * mult;
    if (cap > 0) u = tanh(u / cap) * cap;
    unary[(size_t)r * 16 + rank] = u;
  }
  if (lid < 16 && lid >= live) {   // fewer than 16 live candidates: the rest of the list empty
    cand[(size_t)r * 16 + lid] = NO_IDX;
    float u = -INFINITY * mult;
    if (cap > 0) u = tanh(u / cap) * cap;
    unary[(size_t)r * 16 + lid] = u;
  }
}
#endif
