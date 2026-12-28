// tp.cl - tensor-parallel decode kernels (`--parallel tp`): the all-reduce after each row-parallel linear
// and the vocabulary half's argmax. One family per define:
//
//   TP_CROSS   tp_send       right after out_proj / o_proj / down: this card's part of the linear's output into the
//                            PEER's landing buffer (a P2P push), with a trailer stamp and a flag a chunk;
//              tp_res_fold   in place of the next prep_res_fold: waits (bounded) for the peer's chunk in this card's
//                            OWN landing buffer, then folds both cards' parts into the residual exactly as
//                            prep_res_fold folds one card's split-K slices, and reduces the chunk's sum of squares.
//              TP_WIRE_COLS  (with TP_SUM) tp_sum alone, after a linear that sends its own work-groups' chunks
//                            (gemv.cl GEMV_TP_SEND): the same sums, the waits on the sender's chunks.
//   TP_ARGMAX  tp_argmax_stage1 / tp_argmax_stage2   argmax.cl's two stages over this card's vocabulary half
//                            (VOCAB rows, the first VOCAB_USED real), the index offset by ID_BASE (the half's first
//                            id); stage 2 also writes the winner's fp32 bits to ctrl[CTRL_OUTV + m] so the host can
//                            merge the two halves (runtime::TpEngine: larger value, ties to the lower id).
//
// What crosses (model::TpCrossing, FOLDED):
//   FOLDED 0 (slices)  the card's S_LOC raw split-K slices [S_LOC][M][K] (the linear ran at the one-card S / 2 over the
//                      one-card slice boundaries); the fold sums slice 0 .. 2 S_LOC - 1 in one-card order (card 0's
//                      slices first) - prep_res_fold's chain over the one-card S, BITWISE one card.
//   FOLDED 1 (folded)  one fp32 row [M][K]: the card's S_LOC slices summed in slice order (kept in `own` too); the fold
//                      adds card 0's row then card 1's - bitwise between the cards, another order than one card's.
//
//   TP_WIRE_BF16  the wire carries the rows as bf16 pairs packed two a 32-bit word: half the bytes, the
//                 landing's layout unchanged (a slot's data area keeps its fp32 word capacity, only its low half used,
//                 so the trailers and flags sit at the same offsets as the fp32 wire's and a list may mix both forms).
//                 Both parts are rounded to bf16 - the sender's on the wire, the receiver's own in the fold - so both
//                 cards sum the same two bf16 values in the same order (card 0's part first) and hold the same bits;
//                 against the fp32 wire the sums are not bitwise - judged, not bitwise. The slices form rounds each
//                 slice; the folded form its folded row (`own` keeps the fp32 row, the fold rounds it).
//
// The protocol (runtime/tp_protocol.h is the host mirror, line for line; tests/runtime/tp_protocol_test.cc runs it on
// threads). Every
// crossing lands in the READER's own VRAM, written by the peer with plain stores, published by a plain flag store
// after a system-scope release fence; the reader polls its own memory with system-scope acquire loads (the waiting
// lane's acquire fence after them) and reads the data with system-scope loads. Two slots a direction (call n uses
// slot n & 1): a writer at call n + 2 has consumed the reader's call n + 1, which the reader sent after finishing call
// n. Layout of one landing buffer, in 32-bit words:
//
//   [slot 0 data | slot 1 data | trailers [2][J] x 16 words | pad to 4 KiB | flags [2][J] x 16 words | pad to 4 KiB]
//   data = S_MSG x TP_MROWS x K words (capacity at 8 rows; a call at M rows uses [S_MSG][M][K]), J = FOLD_G x TP_MROWS
//
// Every 64-byte line of the landing has one writing work-group, and the stamp goes out as a whole line (16 lanes, n in
// every word), as the data's lines do. Trailers packed 16 to a line, one 4-byte store each (TP_TRAILER_STRIDE 1, kept
// for tp_kernels_test stress), can reach the reader after their flag.
//
// Chunk j = g x TP_MROWS + m: work-group (g, m) of either kernel - the K range [g CHUNK, + CHUNK) of row m, every slice.
// TP_CHUNK_FLAG (the 32-row landing's folded crossings: the 16- and 32-row lists' bf16 wire, and the drafter's fp32
// sums at 16 and 32 rows, TP_SUM): tp_send's work-group g, grid (FOLD_G, 1), sends the K range for all M rows with one
// stamp line and one flag at row 0's j, every row's call counter advanced to the call; tp_res_fold's / tp_sum's (g, m)
// waits on that flag for every m. The same words in the same order, so the same bits; against a stamp line and a flag
// a row, a 16-row crossing's 320 small writes and 320 fences become 20 each.
// Call numbers come from per-chunk counters in device memory advanced by the kernels (send's and fold's own), so a
// replayed list with frozen arguments progresses; work-group (g, 0) also advances the counters of rows M .. 7, so lists
// of different M (the tensor-parallel verify) keep every chunk's count equal. Bounded: lane 0 spins at most `spin_limit` loads; a
// failure (timeout 1, stale trailer 2) is recorded once in `state` (shared memory, read by the host after the fence) and
// every later wait on the card skips its spin - a lost peer costs one bound, not 128. The list finishes on garbage; the
// host throws and the engine stays failed until reset().
//
// state: [0] first failure's status, [1] flag read, [2] trailer read, [3] call expected, [4] chunk, [5] failed chunks,
// [6] a stale trailer's late arrival: 1 + the loads until it read the call after all, ~0u if never (tp_late).
#define WG 256
#ifndef TP_CROSS
#define TP_CROSS 0
#endif
#ifndef TP_ARGMAX
#define TP_ARGMAX 0
#endif
#if TP_CROSS + TP_ARGMAX != 1
#error "tp.cl: define exactly one of TP_CROSS, TP_ARGMAX (src/kernels/CMakeLists.txt)"
#endif

#if TP_CROSS
#if !defined(M) || !defined(K) || !defined(FOLD_G) || !defined(S_LOC) || !defined(FOLDED) || !defined(RANK)
#error "tp.cl TP_CROSS: M, K, FOLD_G, S_LOC, FOLDED and RANK are the variant's"
#endif
#ifndef TP_MROWS
#define TP_MROWS 8
#endif
#ifndef TP_WIRE_BF16
#define TP_WIRE_BF16 0
#endif
#if M > TP_MROWS || RANK > 1
#error "tp.cl: M <= TP_MROWS, RANK 0 or 1"
#endif
#ifndef TP_CHUNK_FLAG
#define TP_CHUNK_FLAG 0
#endif
#if TP_CHUNK_FLAG && (!FOLDED || defined(TP_WIRE_COLS) || defined(TP_MAIL) || K % FOLD_G != 0)
#error "tp.cl TP_CHUNK_FLAG: tp_send with tp_res_fold or tp_sum of the folded form, whole chunks"
#endif
#if TP_WIRE_BF16
#if (defined(TP_WIRE_COLS) && TP_WIRE_COLS) || K % (2 * FOLD_G) != 0
#error "tp.cl TP_WIRE_BF16: tp_send's wire, whole bf16 pairs under every chunk (K a multiple of 2 x FOLD_G)"
#endif
#endif
#if FOLDED
#define S_MSG 1
#else
#define S_MSG S_LOC
#endif
#define CHUNK ((K + FOLD_G - 1) / FOLD_G)
#define DATA_WORDS (S_MSG * TP_MROWS * K)
#ifdef TP_WIRE_COLS
// the sender is a linear with the send folded in (gemv.cl GEMV_TP_SEND): the landing's chunks are its
// work-groups, TP_WIRE_COLS columns of one slice - chunk c = s x WIRE_G + column group, J = WIRE_G x S_MSG x TP_MROWS.
// Only tp_sum is built; its work-group (g, m) waits for the WIRE_WAITS chunks under its K range, then sums as before.
#if !defined(TP_SUM) || FOLDED || K % TP_WIRE_COLS != 0 || CHUNK % TP_WIRE_COLS != 0 || K != FOLD_G * CHUNK
#error "tp.cl TP_WIRE_COLS: tp_sum of the slices form, whole sender chunks under each work-group"
#endif
#define WIRE_G (K / TP_WIRE_COLS)
// the flag and stamp of sender chunk c for row m: gemv.cl's sender (64 columns) publishes one a row, gemm_sm.cl's (32)
// one for all the chunk's rows at row 0's j (the rows' call numbers are level)
#if TP_WIRE_COLS == 32
#define WIRE_J(c, m) ((c) * TP_MROWS)
#else
#define WIRE_J(c, m) ((c) * TP_MROWS + (m))
#endif
#define WIRE_PER_G (CHUNK / TP_WIRE_COLS)
#define WIRE_WAITS (WIRE_PER_G * S_MSG)
#define J_CHUNKS (WIRE_G * S_MSG * TP_MROWS)
#else
#define J_CHUNKS (FOLD_G * TP_MROWS)
#endif
// The wire: the landing layout, the waits' failure record and the per-chunk call numbers (q4_moe.cl's wired MoE
// shares them).
#include "tp_wire.h"

// prep.cl's two roundings, token for token (the fold's arithmetic is prep_res_fold's).
#include "bf16.h"

#if TP_CHUNK_FLAG
// (header, TP_CHUNK_FLAG) work-group g: the chunk's M rows, a lane a packed bf16 pair (the fp32 wire: a lane an
// element, the per-row form's sums), then one stamp line and one flag
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void tp_send(__global const float* restrict partials, __global uint* land, __global uint* ctr,
             __global float* restrict own) {
  const uint g = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint j = g * TP_MROWS;
  __local uint s_n;
  if (lid == 0) {
    const uint n = ctr[j] + 1u;
    for (uint r = 0; r < TP_MROWS; ++r) ctr[j + r] = n;
    s_n = n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint n = s_n;
  const uint slot = n & 1u;
  __global uint* d = land + slot * DATA_WORDS;
  const uint k0 = g * CHUNK;
#if TP_WIRE_BF16
  for (uint t = lid; t < M * (CHUNK / 2); t += WG) {
    const uint m = t / (CHUNK / 2);
    const uint k = k0 + 2 * (t % (CHUNK / 2));
    float a0 = 0.f, a1 = 0.f;
    for (uint s = 0; s < S_LOC; ++s) {
      a0 += partials[((size_t)s * M + m) * K + k];
      a1 += partials[((size_t)s * M + m) * K + k + 1];
    }
    own[(size_t)m * K + k] = a0;
    own[(size_t)m * K + k + 1] = a1;
    d[((size_t)m * K + k) >> 1] = (uint)rne_bf16(a1) << 16 | rne_bf16(a0);
  }
#else
  for (uint t = lid; t < M * CHUNK; t += WG) {
    const uint m = t / CHUNK;
    const uint k = k0 + t % CHUNK;
    float acc = 0.f;
    for (uint s = 0; s < S_LOC; ++s) acc += partials[((size_t)s * M + m) * K + k];
    own[(size_t)m * K + k] = acc;
    d[(size_t)m * K + k] = as_uint(acc);
  }
#endif
  if (lid < TP_TRAILER_STRIDE) land[TRAILER(slot, j) + lid] = n;
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    *(volatile __global uint*)(land + FLAG(slot, j)) = n;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  }
}
#elif !defined(TP_WIRE_COLS)
__kernel __attribute__((reqd_work_group_size(WG, 1, 1)))
void tp_send(__global const float* restrict partials, __global uint* land, __global uint* ctr,
             __global float* restrict own) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint j = g * TP_MROWS + m;
  __local uint s_n;
  if (lid == 0) s_n = tp_next(ctr, g, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint n = s_n;
  const uint slot = n & 1u;
  __global uint* d = land + slot * DATA_WORDS;
  const uint k0 = g * CHUNK;
  uint k1 = k0 + CHUNK;
  if (k1 > K) k1 = K;
#if TP_WIRE_BF16
  for (uint k = k0 + 2 * lid; k + 1 < k1; k += 2 * WG) {   // one lane a packed bf16 pair
#else
  for (uint k = k0 + lid; k < k1; k += WG) {
#endif
#if FOLDED && TP_WIRE_BF16
    float a0 = 0.f, a1 = 0.f;
    for (uint s = 0; s < S_LOC; ++s) {
      a0 += partials[((size_t)s * M + m) * K + k];
      a1 += partials[((size_t)s * M + m) * K + k + 1];
    }
    own[(size_t)m * K + k] = a0;
    own[(size_t)m * K + k + 1] = a1;
    d[((size_t)m * K + k) >> 1] = (uint)rne_bf16(a1) << 16 | rne_bf16(a0);
#elif FOLDED
    float acc = 0.f;
    for (uint s = 0; s < S_LOC; ++s) acc += partials[((size_t)s * M + m) * K + k];
    own[(size_t)m * K + k] = acc;
    d[(size_t)m * K + k] = as_uint(acc);
#else
    for (uint s = 0; s < S_LOC; ++s) {
#if TP_WIRE_BF16
      const size_t e = ((size_t)s * M + m) * K + k;
      d[e >> 1] = (uint)rne_bf16(partials[e + 1]) << 16 | rne_bf16(partials[e]);
#else
      d[((size_t)s * M + m) * K + k] = as_uint(partials[((size_t)s * M + m) * K + k]);
#endif
    }
#endif
  }
  if (lid < TP_TRAILER_STRIDE) land[TRAILER(slot, j) + lid] = n;   // the stamp as a whole line, like the data's
  atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  barrier(CLK_GLOBAL_MEM_FENCE);
  if (lid == 0) {
    *(volatile __global uint*)(land + FLAG(slot, j)) = n;
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_release, memory_scope_all_svm_devices);
  }
}
#endif  // !TP_WIRE_COLS

// One part's contribution to the fold's chain: S slices of [S][M][K], from this card's memory or (remote) the landing
// (REMOTE_SRC(s): the data slot slice s came in - under TP_WIRE_COLS its sender chunk's, else the one chunk's `src`).
#if TP_WIRE_BF16
#define LOCAL_PART(acc)                                                                   \
  for (uint s = 0; s < S_MSG; ++s) acc += bf16f(rne_bf16(mine[((size_t)s * M + m) * K + k]));
#else
#define LOCAL_PART(acc)                                                                   \
  for (uint s = 0; s < S_MSG; ++s) acc += mine[((size_t)s * M + m) * K + k];
#endif
#if TP_WIRE_BF16
#define REMOTE_PART(acc)                                                                  \
  for (uint s = 0; s < S_MSG; ++s) {                                                      \
    const uint w = SYS_LOAD(REMOTE_SRC(s) + ((((size_t)s * M + m) * K + k) >> 1),         \
                            memory_order_relaxed);                                        \
    acc += bf16f((ushort)((k & 1u) ? (w >> 16) : (w & 0xFFFFu)));                         \
  }
#else
#define REMOTE_PART(acc)                                                                  \
  for (uint s = 0; s < S_MSG; ++s)                                                        \
    acc += as_float(SYS_LOAD(REMOTE_SRC(s) + ((size_t)s * M + m) * K + k, memory_order_relaxed));
#endif
#ifdef TP_WIRE_COLS
#define REMOTE_SRC(s) (land + (s_want[(s) * WIRE_PER_G + (k - k0) / TP_WIRE_COLS] & 1u) * DATA_WORDS)
#else
#define REMOTE_SRC(s) src
#endif

#ifndef TP_WIRE_COLS
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void tp_res_fold(__global const float* restrict mine, __global const uint* land, __global ushort* restrict resid,
                          __global float* restrict sumsq, __global uint* ctr, __global uint* state, uint spin_limit) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint j = g * TP_MROWS + (TP_CHUNK_FLAG ? 0u : m);   // the chunk's flag (header, TP_CHUNK_FLAG: row 0's)
  __local float red[WG];
  __local uint s_want;
  if (lid == 0) {
    const uint want = tp_next(ctr, g, m);
    s_want = want;
    const uint slot = want & 1u;
    if (SYS_LOAD(state, memory_order_relaxed) == 0u) {   // after a failure: no spin, the host throws anyway
      uint got = 0u, i = 0u;
      do {
        got = SYS_LOAD(land + FLAG(slot, j), memory_order_acquire);
      } while (got != want && ++i < spin_limit);
      const uint stamp = got == want ? tp_stamp(state, land + TRAILER(slot, j), want, spin_limit)
                                     : SYS_LOAD(land + TRAILER(slot, j), memory_order_acquire);
      const uint status = got != want ? 1u : (stamp != want ? 2u : 0u);
      if (status != 0u) tp_record(state, status, got, stamp, want, j);
      if (status == 2u) tp_late(state, land + TRAILER(slot, j), want, spin_limit);
    }
    // the acquire fence is the waiting lane's alone: the others read the landing with system-scope loads after the
    // barrier. A fence in every lane would double the 16-row crossing (320 work-groups).
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  __global const uint* src = land + (s_want & 1u) * DATA_WORDS;
  __global ushort* rp = resid + (size_t)m * K;
  const uint k0 = g * CHUNK;
  uint k1 = k0 + CHUNK;
  if (k1 > K) k1 = K;
#if TP_WIRE_BF16 && FOLDED && CHUNK == WG && K % (2 * FOLD_G) == 0
  // the folded bf16 wire, one element a lane: a lane a packed pair instead, one system-scope load of the peer's word
  // for both halves (half the loads);
  // each element's square lands in its own lane's slot of the tree, so the sums and squares are the same bits.
  if (2 * lid < k1 - k0) {
    const uint k = k0 + 2 * lid;
    const uint w = SYS_LOAD(src + (((size_t)m * K + k) >> 1), memory_order_relaxed);
    const float l0 = bf16f(rne_bf16(mine[(size_t)m * K + k])), l1 = bf16f(rne_bf16(mine[(size_t)m * K + k + 1]));
    const float p0 = bf16f((ushort)(w & 0xFFFFu)), p1 = bf16f((ushort)(w >> 16));
#if RANK == 0
    const float a0 = (0.f + l0) + p0, a1 = (0.f + l1) + p1;
#else
    const float a0 = (0.f + p0) + l0, a1 = (0.f + p1) + l1;
#endif
    const ushort r0 = rne_bf16(bf16f(rp[k]) + bf16f(rne_bf16(a0)));
    const ushort r1 = rne_bf16(bf16f(rp[k + 1]) + bf16f(rne_bf16(a1)));
    rp[k] = r0;
    rp[k + 1] = r1;
    const float v0 = bf16f(r0), v1 = bf16f(r1);
    red[2 * lid] = fma(v0, v0, 0.f);
    red[2 * lid + 1] = fma(v1, v1, 0.f);
  } else if (lid < WG / 2) {
    red[2 * lid] = 0.f;
    red[2 * lid + 1] = 0.f;
  }
#else
  float acc2 = 0.f;
  for (uint k = k0 + lid; k < k1; k += WG) {
    // prep_res_fold's chain: acc from 0 over the slices in one-card order (card 0's part first), one RNE, the add.
    float acc = 0.f;
#if RANK == 0
    LOCAL_PART(acc)
    REMOTE_PART(acc)
#else
    REMOTE_PART(acc)
    LOCAL_PART(acc)
#endif
    const ushort r_b = rne_bf16(bf16f(rp[k]) + bf16f(rne_bf16(acc)));
    rp[k] = r_b;
    const float v = bf16f(r_b);
    acc2 = fma(v, v, acc2);
  }
  red[lid] = acc2;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = WG / 2; stride > 0; stride >>= 1) {
    if (lid < stride) red[lid] += red[lid + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) sumsq[(size_t)g * M + m] = red[0];
}

#endif  // !TP_WIRE_COLS

#ifdef TP_SUM
#if HC_TAIL
// HC_TAIL (_HCT, with TP_WIRE_COLS at one slice): tp_sum and the next gated residual's combine and norm in one launch -
// tp_sum(mine, land, ctr, state, spin_limit, ctrl, H, inj, norm_w, xn), grid (1, M), WG 1024: lane c < WIRE_G waits for
// the sender's chunk c of row m (tp_sum's waits, its counters), the row's sums in tp_sum's order, y = rne(0 + sum) in
// SLM (q4_hc_combine_norm _S1's fold of that one slice), then q4_hc_tail.h: bitwise tp_sum + _S1.
#if !defined(TP_WIRE_COLS) || S_MSG != 1 || TP_SUM != 1
#error "tp.cl HC_TAIL: tp_sum of one slice over the sender's chunks"
#endif
#define HIDDEN K
#include "qwen4exp/q4_hc_tail.h"
__attribute__((reqd_work_group_size(HCT_WG, 1, 1)))
__kernel void tp_sum(__global const float* restrict mine, __global const uint* land, __global uint* ctr,
                     __global uint* state, uint spin_limit, __global const uint* restrict ctrl, __global ushort* restrict H,
                     __global const float* restrict inj, __global const float* restrict norm_w,
                     __global ushort* restrict xn) {
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint k0 = 0u;   // REMOTE_SRC's: the row's whole K
  __local uint s_want[WIRE_G];
  __local ushort yrow[K];
  __local float red[HCT_WG];
  for (uint c = lid; c < WIRE_G; c += HCT_WG) {
    const uint j = WIRE_J(c, m);
    const uint want = tp_next(ctr, c, m);
    s_want[c] = want;
    const uint slot = want & 1u;
    if (SYS_LOAD(state, memory_order_relaxed) == 0u) {
      uint got = 0u, i = 0u;
      do {
        got = SYS_LOAD(land + FLAG(slot, j), memory_order_acquire);
      } while (got != want && ++i < spin_limit);
      const uint stamp = got == want ? tp_stamp(state, land + TRAILER(slot, j), want, spin_limit)
                                     : SYS_LOAD(land + TRAILER(slot, j), memory_order_acquire);
      const uint status = got != want ? 1u : (stamp != want ? 2u : 0u);
      if (status != 0u) tp_record(state, status, got, stamp, want, j);
      if (status == 2u) tp_late(state, land + TRAILER(slot, j), want, spin_limit);
    }
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
  for (uint k = lid; k < K; k += HCT_WG) {
    float acc = 0.f;
#if RANK == 0
    LOCAL_PART(acc)
    REMOTE_PART(acc)
#else
    REMOTE_PART(acc)
    LOCAL_PART(acc)
#endif
    float ys = 0.0f;
    ys += acc;
    yrow[k] = rne_bf16(ys);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (m < hct_rows(ctrl)) hc_tail(m, lid, yrow, red, H, inj, norm_w, xn);   // uniform
}
#else
// the DFlash drafter's all-reduce - tp_res_fold's wait and its fixed order (card 0's part first), the sum
// written whole in fp32 into `out` slice 0 ([M][K]: the conv's finish side folds it into the drafter's fp32 residual)
// and zeros into slices 1 .. TP_SUM - 1 (a consumer that folds TP_SUM split-K slices then reads the sum, + 0 exactly).
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void tp_sum(__global const float* restrict mine, __global const uint* land, __global float* restrict out,
                     __global uint* ctr, __global uint* state, uint spin_limit) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
#ifdef TP_WIRE_COLS
  // lane i < WIRE_WAITS waits for sender chunk (slice i / WIRE_PER_G, column group g WIRE_PER_G + i % WIRE_PER_G)
  __local uint s_want[WIRE_WAITS];
  if (lid < WIRE_WAITS) {
    const uint c = (lid / WIRE_PER_G) * WIRE_G + g * WIRE_PER_G + lid % WIRE_PER_G;
    const uint j = WIRE_J(c, m);
    const uint want = tp_next(ctr, c, m);
    s_want[lid] = want;
#else
  const uint j = g * TP_MROWS + (TP_CHUNK_FLAG ? 0u : m);   // the chunk's flag (header, TP_CHUNK_FLAG: row 0's)
  __local uint s_want;
  if (lid == 0) {
    const uint want = tp_next(ctr, g, m);
    s_want = want;
#endif
    const uint slot = want & 1u;
    if (SYS_LOAD(state, memory_order_relaxed) == 0u) {
      uint got = 0u, i = 0u;
      do {
        got = SYS_LOAD(land + FLAG(slot, j), memory_order_acquire);
      } while (got != want && ++i < spin_limit);
      const uint stamp = got == want ? tp_stamp(state, land + TRAILER(slot, j), want, spin_limit)
                                     : SYS_LOAD(land + TRAILER(slot, j), memory_order_acquire);
      const uint status = got != want ? 1u : (stamp != want ? 2u : 0u);
      if (status != 0u) tp_record(state, status, got, stamp, want, j);
      if (status == 2u) tp_late(state, land + TRAILER(slot, j), want, spin_limit);
    }
    atomic_work_item_fence(CLK_GLOBAL_MEM_FENCE, memory_order_acquire, memory_scope_all_svm_devices);
  }
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);
#ifndef TP_WIRE_COLS
  __global const uint* src = land + (s_want & 1u) * DATA_WORDS;
#endif
  const uint k0 = g * CHUNK;
  uint k1 = k0 + CHUNK;
  if (k1 > K) k1 = K;
  for (uint k = k0 + lid; k < k1; k += WG) {
    float acc = 0.f;
#if RANK == 0
    LOCAL_PART(acc)
    REMOTE_PART(acc)
#else
    REMOTE_PART(acc)
    LOCAL_PART(acc)
#endif
    out[(size_t)m * K + k] = acc;
    for (uint s = 1; s < TP_SUM; ++s) out[((size_t)s * M + m) * K + k] = 0.f;
  }
}
#endif  // HC_TAIL
#endif  // TP_SUM

#ifdef TP_MAIL
// tp_send and tp_sum in one launch over the mailbox (tp_mail.h; Inkling's all-reduce): work-group (g, m) puts its chunk
// of `mine` into the peer's box, waits for the peer's words in its own, and sums the two in tp_sum's order (card 0's
// part first) into `out` - bitwise tp_sum of the slices form at S_LOC 1, its bf16 wire's roundings included (each part
// rounded to bf16 before the add; the bf16 wire packs a pair a word, as tp_send's). The two boxes are the landing's two
// data slots, by the chunk's call number (its counter, as tp_sum's), so back-to-back crossings never share a box; the
// trailers and flags are unused.
#if S_MSG != 1 || defined(TP_WIRE_COLS)
#error "tp.cl TP_MAIL: one slice a row (S_LOC 1, not folded), its own chunks"
#endif
#include "tp_mail.h"
#if TP_WIRE_BF16
#define TP_MAIL_T float2
#else
#define TP_MAIL_T float
#endif
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void tp_mail(__global const float* restrict mine, __global uint* peer_land, __global uint* land,
                      __global uint* ctr, __global uint* state, uint spin_limit, __global float* restrict out) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  const uint j = g * TP_MROWS + m;
  __local uint s_n;
  if (lid == 0) s_n = tp_next(ctr, g, m);
  barrier(CLK_LOCAL_MEM_FENCE);
  const size_t box = (size_t)(s_n & 1u) * DATA_WORDS, row = box + (size_t)m * K;
  const uint k0 = g * CHUNK;
  uint k1 = k0 + CHUNK;
  if (k1 > K) k1 = K;
#if TP_WIRE_BF16
  // one lane a bf16 pair packed in one word (tp_send's wire): the word's inverse the flag, the one pair whose inverse is
  // 0 (two 0xFFFF NaNs) sent as two canonical NaNs
  for (uint k = k0 + 2 * lid; k + 1 < k1; k += 2 * WG) {
    const uint p = (uint)rne_bf16(mine[(size_t)m * K + k + 1]) << 16 | rne_bf16(mine[(size_t)m * K + k]);
    mail_put(peer_land + box + (((size_t)m * K + k) >> 1), as_float(p == ~0u ? 0x7fc07fc0u : p));
  }
  for (uint k = k0 + 2 * lid; k + 1 < k1; k += 2 * WG) {
    const uint w = as_uint(mail_take(land, box + (((size_t)m * K + k) >> 1), state, spin_limit, j));
    const float2 a = (float2)(bf16f(rne_bf16(mine[(size_t)m * K + k])), bf16f(rne_bf16(mine[(size_t)m * K + k + 1])));
    const float2 b = (float2)(bf16f((ushort)(w & 0xFFFFu)), bf16f((ushort)(w >> 16)));
#else
  for (uint k = k0 + lid; k < k1; k += WG) mail_put(peer_land + row + k, mine[(size_t)m * K + k]);
  for (uint k = k0 + lid; k < k1; k += WG) {
    const float b = mail_take(land, row + k, state, spin_limit, j);
    const float a = mine[(size_t)m * K + k];
#endif
    TP_MAIL_T acc = (TP_MAIL_T)(0.f);   // tp_sum's chain: from 0, card 0's part first
#if RANK == 0
    acc += a;
    acc += b;
#else
    acc += b;
    acc += a;
#endif
#if TP_WIRE_BF16
    out[(size_t)m * K + k] = acc.x;
    out[(size_t)m * K + k + 1] = acc.y;
#else
    out[(size_t)m * K + k] = acc;
#endif
  }
}
#endif  // TP_MAIL
#endif  // TP_CROSS

#if TP_ARGMAX
// argmax.cl over the card's half: its comparator, its two fixed trees, its mask; the index is the GLOBAL id.
#if !defined(VOCAB) || !defined(VOCAB_USED) || !defined(ID_BASE) || !defined(CTRL_OUTV)
#error "tp.cl TP_ARGMAX: VOCAB, VOCAB_USED, ID_BASE and CTRL_OUTV are the variant's"
#endif
#ifndef M
#define M 1
#endif
#define CHUNK_V 1024
#define GROUPS ((VOCAB + CHUNK_V - 1) / CHUNK_V)
#define NO_IDX 0x7FFFFFFFu
#if GROUPS > WG
#error "tp.cl: stage 2 folds at most 256 groups"
#endif

inline int argmax_better(float av, uint ai, float bv, uint bi) { return (av > bv) || (av == bv && ai < bi); }

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void tp_argmax_stage1(__global const float* restrict logits, __global float* restrict part) {
  const uint g = get_group_id(0);
  const uint m = get_group_id(1);
  const uint lid = get_local_id(0);
  __local float sv[WG];
  __local uint si[WG];
  const uint k0 = g * CHUNK_V;
  uint k1 = k0 + CHUNK_V;
  if (k1 > VOCAB) k1 = VOCAB;
  __global const float* restrict row = logits + (size_t)m * VOCAB;
  float bv = -INFINITY;
  uint bi = NO_IDX;
  for (uint k = k0 + lid; k < k1; k += WG) {
    const float v = (k < VOCAB_USED) ? row[k] : -INFINITY;
    if (argmax_better(v, ID_BASE + k, bv, bi)) {
      bv = v;
      bi = ID_BASE + k;
    }
  }
  sv[lid] = bv;
  si[lid] = bi;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = WG / 2; stride > 0; stride >>= 1) {
    if (lid < stride && argmax_better(sv[lid + stride], si[lid + stride], sv[lid], si[lid])) {
      sv[lid] = sv[lid + stride];
      si[lid] = si[lid + stride];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lid == 0) {
    part[((size_t)m * GROUPS + g) * 2 + 0] = sv[0];
    part[((size_t)m * GROUPS + g) * 2 + 1] = (float)si[0];   // exact: ids < 2^24
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void tp_argmax_stage2(__global uint* restrict ctrl, __global const float* restrict part) {
  const uint lid = get_local_id(0);
  __local float sv[WG];
  __local uint si[WG];
  const uint n = ctrl[CTRL_NACT];
  for (uint m = 0; m < n; ++m) {
    float bv = -INFINITY;
    uint bi = NO_IDX;
    if (lid < GROUPS) {
      bv = part[((size_t)m * GROUPS + lid) * 2 + 0];
      bi = (uint)part[((size_t)m * GROUPS + lid) * 2 + 1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    sv[lid] = bv;
    si[lid] = bi;
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = WG / 2; stride > 0; stride >>= 1) {
      if (lid < stride && argmax_better(sv[lid + stride], si[lid + stride], sv[lid], si[lid])) {
        sv[lid] = sv[lid + stride];
        si[lid] = si[lid + stride];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lid == 0) {
      ctrl[CTRL_OUT + m] = si[0];
      ctrl[CTRL_OUTV + m] = as_uint(sv[0]);
    }
  }
  // argmax_stage2's token boundary; the host replaces cur_token / out_token with the merged winner.
  if (lid == 0 && n != 0u) {
    ctrl[CTRL_CUR] = ctrl[CTRL_OUT + n - 1u];
    ctrl[CTRL_POS] += n;
  }
}
#endif  // TP_ARGMAX
