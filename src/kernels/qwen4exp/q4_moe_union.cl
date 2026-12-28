// q4_moe_union.cl - Qwen3.8-Flash-Next's 11-slot MoE block at a verify's M rows
// with each distinct expert read ONCE for every row that chose it, and the shared expert once for all M rows - bitwise
// q4_moe.cl's per-row form at the same M (the same products in the same order per row; only who reads the weights
// differs). The two entry
// points keep q4_moe.cl's names, arguments and grids (the down's work-group is 16 x 11 at any DN_KS:
// kernels::qwen4exp::moe_down_union_wg), so a list binds this binary in place of the per-row one:
//
//   q4_moe_gate_up(route, x, w_gu, w_sh_gu, h)     grid (11 x NT_UP / 4, M), WG 64 x UP_KS
//   q4_moe_down(route, h, w_dn, w_sh_dn, y)        grid (HIDDEN / 16, M), WG 16 x 11 (q4_moe.cl's: x DN_KS)
// (MOE_TP_PART: q4_moe.cl's q4_moe_finish_mail is bound from the per-row binary; this file has no finish.)
// (UNION_COUNT, test-only: both entries take a last argument `cnt` u32 [2][MOE_E + 1] and add one per read of an
// expert's tiles - gate||up cnt[e] once a work-group (the shared expert at cnt[MOE_E]), down cnt[MOE_E + 1 + e] once a
// (work-group, K slice); tests/kernels/qwen4exp_moe_union_test.cc proves each chosen expert is read once a verify.)
//
// **The union schedule** (every sub-group derives it alone, in registers, from the M route rows - no host step, no
// extra launch, no SLM): the M x 10 (row, slot) pairs, pair p = row x 10 + slot, their ids clamped as q4_moe.cl does;
// a pair's owner is the first pair with its id; the distinct experts are ranked in the order of their first pairs; an
// expert's pairs are taken in row order. Set 0 is the shared expert (all M rows), set s >= 1 the expert of rank s - 1.
//   gate||up  work-group (set, blk): set = group y x 11 + group x / (NT_UP / 4) (11 M sets >= 10 M + 1), the sets past
//             the union exit at once; the 4 n-tiles of blk over all of K, each weight tile and scale loaded once a
//             k-group and each pair's own tile_dot chain against its row; h[row][slot] as q4_moe_gate_up writes it.
//   down      work-group (n_tile, 0) does the whole n-tile for every row (the work-groups of rows 1.. exit at once):
//             sub-group s takes the sets s, s + 11, ... over every K slice, each pair's partial into SLM, then each
//             row's K-slice tree and q4_moe_down's epilogue (the combine; under MOE_TP_PART each slot's fp32 partial).
// The weights are found only through Q4_EXPERT_GU / Q4_EXPERT_DN (q4_moe.cl's pair, the _TBL table row form included),
// so an expert in pinned host memory is read once over the link too.
//
// EXP_BITS 3 (the `_X3` binaries, Flash-Next's int3 routed experts under tp; EXP_ROT 1): a routed expert's tiles are
// int3 (q4_exp3.h: the same nibble words, so every dot below is unchanged) and its gate||up reads the rotated x - a
// last argument x_rot of q4_moe_gate_up, the shared expert keeps x and its int4 tiles; the down's h rows of the routed
// slots come rotated (q4_exp_rot.cl q4_rot_h, between the two launches). No CPU route, no UNION_COUNT.
// EXP_BITS 8 (the `_X8` binaries, the W8A16 export under tp): every expert's tiles, the shared one's too, are int8
// (TILE_U32 264: word j of the lane's column holds k 4j .. 4j + 3, code + 128 in byte k % 4, the f16 scales at word 256);
// the scalar chain is q4_moe.cl's int8 tile_dot (4 products a word), the DPAS's B pairs the codes - 128 (exact in bf16).
#pragma OPENCL FP_CONTRACT OFF

#ifndef M
#error "q4_moe_union: M (the verify's rows) must be defined"
#endif
#define SG 16
#define GROUP 64
#if defined(EXP_BITS) && EXP_BITS == 8
#define TILE_U32 264                /* int8 layout 1: 256 u32 of codes + 8 u32 of f16 scales */
#define WPG 16                      /* a tile's words a lane */
#else
#define TILE_U32 136                /* layout 1: 128 u32 of nibbles + 8 u32 of f16 scales */
#define WPG 8
#endif
#define RW 32                       /* route row words (kernels::qwen4exp::route::kWords) */
#define R_IDS 0
#define R_W 16
#define R_SG 26

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define Q4_SG16 __attribute__((intel_reqd_sub_group_size(SG)))

#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
// q4_moe.cl's exp_torch / silu_t, verbatim.
inline float exp_torch(float d) {
  const int q = convert_int_rte(d * 1.442695040888963407359924681001892137426645954152985934135449406931f);
  const float qf = (float)q;
  float s = fma(qf, -0.693145751953125f, d);
  s = fma(qf, -1.428606765330187045e-06f, s);
  float u = 0.000198527617612853646278381f;
  u = fma(u, s, 0.00139304355252534151077271f);
  u = fma(u, s, 0.00833336077630519866943359f);
  u = fma(u, s, 0.0416664853692054748535156f);
  u = fma(u, s, 0.166666671633720397949219f);
  u = fma(u, s, 0.5f);
  const float ss = s * s;
  u = 1.0f + fma(ss, u, s);
  if (d < -104.0f) return 0.0f;
  if (100.0f < d) return INFINITY;
  u = u * as_float((uint)((q >> 1) + 127) << 23);
  return u * as_float((uint)((q - (q >> 1)) + 127) << 23);
}
inline float silu_t(float x) { return x / (1.0f + exp_torch(-x)); }

#if !defined(MOE_E) || !defined(MOE_K) || !defined(HIDDEN) || !defined(INTER) || !defined(UP_KS) || !defined(DN_KS) || \
    !defined(SHARED_BF16)
#error "q4_moe_union: MOE_E, MOE_K, HIDDEN, INTER, UP_KS, DN_KS and SHARED_BF16 must be defined"
#endif
#if SHARED_BF16
#error "q4_moe_union: the shared expert is int4 layout-1 blocks (SHARED_BF16 0); the bf16 one is q4_moe.cl's at M = 1"
#endif
#if MOE_K < 1 || MOE_K > 15 || M < 1 || M > (UNION_PLAN && PL_ROWS ? 64 : 16)
#error "q4_moe_union: MOE_K is 1..15 (the route row's ids), M 1..16 (1..64 the rows list's forms)"
#endif
#define M16 (M < 16 ? M : 16)       /* the rows one DPAS pass holds (the rows list's past 16 rows: 8-row chunks) */
#define SLOTS (MOE_K + 1)
#define SHARED_SLOT MOE_K
#define NPAIR (M * MOE_K)           /* the routed (row, slot) pairs of one verify */
#define G_UP (HIDDEN / GROUP)
#define NT_UP (2 * INTER / SG)
#ifndef EXP_BITS
#define EXP_BITS 4
#endif
#ifndef EXP_ROT
#define EXP_ROT 0
#endif
#if EXP_BITS == 3
#if !EXP_ROT || CPU_ROUTE || defined(UNION_COUNT)
#error "q4_moe_union EXP_BITS 3: the rotated inputs (EXP_ROT 1), no CPU route or count"
#endif
#include "q4_exp3.h"
#define RT_U32 TILE3_U32            /* a routed tile's words */
// a tile walk's form: t3 (uniform) - a routed expert's int3 tile, else an int4 one (the shared expert's)
#define T3_ARG , const bool t3
#define T3_PASS(b) , (b)
#define T_STRIDE (t3 ? TILE3_U32 : TILE_U32)
#define T_SCALE (t3 ? TILE3_SCALES : 128)
#define LOAD_TILE(tile, lane, wv) \
  if (t3) load_tile3(tile, wv);   \
  else load_tile8(tile, lane, wv)
#define XR_ARG , __global const ushort* restrict x_rot
#define X_ROUTED x_rot
#define X_SEL(shared) ((shared) ? x : x_rot)
#else
#if EXP_BITS == 8 && (CPU_ROUTE || EXP_ROT)
#error "q4_moe_union EXP_BITS 8: no CPU route, no rotation"
#endif
#if EXP_BITS != 4 && EXP_BITS != 3 && EXP_BITS != 8
#error "q4_moe_union: EXP_BITS 4, 3 or 8"
#endif
#define RT_U32 TILE_U32
#define T3_ARG
#define T3_PASS(b)
#define T_STRIDE TILE_U32
#if EXP_BITS == 8
#define T_SCALE 256
#define LOAD_TILE(tile, lane, wv) load_tile16(tile, wv)
#else
#define T_SCALE 128
#define LOAD_TILE(tile, lane, wv) load_tile8(tile, lane, wv)
#endif
#define XR_ARG
#define X_ROUTED x
#define X_SEL(shared) x
#endif
#define UP_BLK_U32 ((size_t)NT_UP * G_UP * RT_U32)
#define G_DN (INTER / GROUP)
#define NT_DN (HIDDEN / SG)
#define DN_BLK_U32 ((size_t)NT_DN * G_DN * RT_U32)
#define WG_UP (4 * SG * UP_KS)
#define WG_DN (SG * SLOTS)        /* the down: a sub-group a set, every K slice (one wave on the card) */
#if HIDDEN % GROUP != 0 || INTER % 32 != 0 || INTER % GROUP != 0 || HIDDEN % SG != 0
#error "q4_moe_union: HIDDEN and INTER must be whole k-groups, INTER whole 32-column gate||up pairs"
#endif
#if (UP_KS & (UP_KS - 1)) != 0 || G_UP % UP_KS != 0 || (DN_KS & (DN_KS - 1)) != 0 || G_DN % DN_KS != 0
#error "q4_moe_union: UP_KS / DN_KS must be powers of two dividing the k-groups"
#endif

// ---- the expert address: q4_moe.cl's pair, repeated (no kernel #includes another .cl) ---------------------------
#if Q4_EXPERT_TABLE
#define Q4_EXPERT_GU(base, id) ((__global const uint*)(intptr_t)((__global const ulong*)(base))[(id)])
#define Q4_EXPERT_DN(base, id) ((__global const uint*)(intptr_t)((__global const ulong*)(base))[(id)])
#else
#define Q4_EXPERT_GU(base, id) ((base) + (size_t)(id) * UP_BLK_U32)
#define Q4_EXPERT_DN(base, id) ((base) + (size_t)(id) * DN_BLK_U32)
#endif

#ifdef UNION_COUNT
#define CNT_ARG , __global volatile uint* restrict cnt
#else
#define CNT_ARG
#endif

// q4_moe.cl's load_tile8, verbatim (its dot8 is unrolled into tile_dot_rows below).
inline void load_tile8(const __global uint* restrict tile, uint lane, uint* wv) {
  (void)lane;
  const uint8 b = intel_sub_group_block_read8(tile);
  wv[0] = b.s0; wv[1] = b.s1; wv[2] = b.s2; wv[3] = b.s3;
  wv[4] = b.s4; wv[5] = b.s5; wv[6] = b.s6; wv[7] = b.s7;
}
#if EXP_BITS == 8
// An int8 tile's 16 words of the lane's column: two block reads of 8 rows.
inline void load_tile16(const __global uint* restrict tile, uint* wv) {
  const uint8 b0 = intel_sub_group_block_read8(tile), b1 = intel_sub_group_block_read8(tile + 128);
  wv[0] = b0.s0; wv[1] = b0.s1; wv[2] = b0.s2; wv[3] = b0.s3; wv[4] = b0.s4; wv[5] = b0.s5; wv[6] = b0.s6;
  wv[7] = b0.s7; wv[8] = b1.s0; wv[9] = b1.s1; wv[10] = b1.s2; wv[11] = b1.s3; wv[12] = b1.s4; wv[13] = b1.s5;
  wv[14] = b1.s6; wv[15] = b1.s7;
}
// int8 codes 2p (low k) and 2p + 1 of a word as one bf16 pair of q - 128 (the DPAS B operand's dword).
inline int pair_i8(uint word, uint p) {
  const uint u = word ^ 0x80808080u;
  const int lo = ((int)(u << (24u - 16u * p))) >> 24, hi = ((int)(u << (16u - 16u * p))) >> 24;
  return (int)((as_uint((float)hi) & 0xFFFF0000u) | (as_uint((float)lo) >> 16));
}
#endif
// q4_moe.cl's tile_dot over nr rows at once: the tile and its scale loaded once a k-group and each word's 8 weights
// decoded once, then per row r < nr exactly tile_dot's chain (per word dot8's sum from 0 over the 8 products in order,
// gacc from 0 over the 8 words, acc += gacc x scale). Row r's activations start at x + xo[r]. nr is a constant at each
// call (tile_dot_rows below), so the row loops unroll, the row arrays stay in registers and no row is computed masked.
inline void tile_dot_nr(const __global uint* restrict tile, const __global ushort* restrict x, __private const uint* xo,
                        const uint nr, uint g0, uint g1, uint lane, __private float* acc T3_ARG) {
  for (uint g = g0; g < g1; ++g, tile += T_STRIDE) {
    uint wv[WPG];
    LOAD_TILE(tile, lane, wv);
    const float scale = vload_half(lane, (const __global half*)(tile + T_SCALE));
    // Each row's 64 activations of the k-group in one block read (lane l holds k l, 16 + l, 32 + l, 48 + l), made fp32
    // once; k 8 j + i is component j / 2 of lane 8 (j % 2) + i (sub_group_broadcast at a constant lane) - not a
    // uniform load and a conversion a product. With the fma below, the chain, not its bytes, is the down's cost at
    // 5..16 rows. The same partials bit for bit.
    float4 xf[M];
    #pragma unroll
    for (uint r = 0; r < nr; ++r) {
      const ushort4 xr = intel_sub_group_block_read_us4(x + xo[r] + g * GROUP);
      xf[r] = (float4)(bf16f(xr.s0), bf16f(xr.s1), bf16f(xr.s2), bf16f(xr.s3));
    }
    float gacc[M];
    #pragma unroll
    for (uint r = 0; r < nr; ++r) gacc[r] = 0.f;
#if EXP_BITS == 8
    // q4_moe.cl's int8 dot4 a word: k 4 j + i is component j / 4 of lane 4 (j % 4) + i; f (-128..127) x a bf16 is
    // exact in fp32, so the fma is dot4's product then add
    #pragma unroll
    for (uint j = 0; j < 16; ++j) {
      float f[4];
      const uint u = wv[j] ^ 0x80808080u;
      #pragma unroll
      for (uint k = 0; k < 4; ++k) f[k] = (float)(((int)(u << (24 - 8 * k))) >> 24);
      #pragma unroll
      for (uint r = 0; r < nr; ++r) {
        const float xc = j < 4 ? xf[r].s0 : j < 8 ? xf[r].s1 : j < 12 ? xf[r].s2 : xf[r].s3;
        const uint l0 = (j % 4) * 4;
        float a = 0.f;
        #pragma unroll
        for (uint i = 0; i < 4; ++i) a = fma(f[i], sub_group_broadcast(xc, l0 + i), a);
        gacc[r] += a;
      }
    }
#else
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
#if Q4_VECTOR_UNPACK
      const uchar4 bytes = as_uchar4(wv[j]);
      const float4 lo = convert_float4(convert_int4(bytes & (uchar4)15) - 8);
      const float4 hi = convert_float4(convert_int4(bytes >> 4) - 8);
      const float8 f = (float8)(lo.x, hi.x, lo.y, hi.y, lo.z, hi.z, lo.w, hi.w);
#else
      float f[8];
      const uint u = wv[j] ^ 0x88888888u;   // q4_moe.cl's dot8 decode: signext4(q ^ 8) == q - 8
      #pragma unroll
      for (uint k = 0; k < 8; ++k) f[k] = (float)(((int)(u << (28 - 4 * k))) >> 28);
#endif
      // dot8's a += f x x as one fma: f is an integer of -8..7 and x a bf16 (8 significant bits), so the product is
      // exact in fp32 and fma(f, x, a) rounds the same sum as dot8's product then add - bitwise, at half the
      // instructions
      #pragma unroll
      for (uint r = 0; r < nr; ++r) {
        const float xc = j < 2 ? xf[r].s0 : j < 4 ? xf[r].s1 : j < 6 ? xf[r].s2 : xf[r].s3;
        const uint l0 = (j % 2) * 8;
        float a = 0.f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) a = fma(f[i], sub_group_broadcast(xc, l0 + i), a);
        gacc[r] += a;
      }
    }
#endif
    #pragma unroll
    for (uint r = 0; r < nr; ++r) acc[r] += gacc[r] * scale;
  }
}
#if M > 16 && PL_ROWS && !PL_DPAS
// The rows list's scalar chain past 16 rows: a pass is one chunk of 4 pairs (PL_CH_UP), so only acc[0..3] exist for
// it and n is 1..4 - each row the chain of tile_dot_nr at the same constant counts as the 16-row build's.
inline void tile_dot_rows(const __global uint* restrict tile, const __global ushort* restrict x, __private const uint* xo,
                          uint n, uint g0, uint g1, uint lane, __private float* acc T3_ARG) {
  #pragma unroll
  for (uint r = 0; r < 4; ++r) acc[r] = 0.f;
  if (n == 1) tile_dot_nr(tile, x, xo, 1, g0, g1, lane, acc T3_PASS(t3));
  else if (n == 2) tile_dot_nr(tile, x, xo, 2, g0, g1, lane, acc T3_PASS(t3));
  else if (n == 3) tile_dot_nr(tile, x, xo, 3, g0, g1, lane, acc T3_PASS(t3));
  else tile_dot_nr(tile, x, xo, 4, g0, g1, lane, acc T3_PASS(t3));
}
#else
// n <= M rows (rows past n: acc 0).
inline void tile_dot_rows(const __global uint* restrict tile, const __global ushort* restrict x, __private const uint* xo,
                          uint n, uint g0, uint g1, uint lane, __private float* acc T3_ARG) {
  #pragma unroll
  for (uint r = 0; r < M; ++r) acc[r] = 0.f;
  if (n >= M) tile_dot_nr(tile, x, xo, M, g0, g1, lane, acc T3_PASS(t3));
#if M > 1
  else if (n == 1) tile_dot_nr(tile, x, xo, 1, g0, g1, lane, acc T3_PASS(t3));
#endif
#if M > 2
  else if (n == 2) tile_dot_nr(tile, x, xo, 2, g0, g1, lane, acc T3_PASS(t3));
#endif
#if M > 3
  else if (n == 3) tile_dot_nr(tile, x, xo, 3, g0, g1, lane, acc T3_PASS(t3));
#endif
#if M > 4
  // M 5..16: n 4..8 their own constants; past 8 all M rows (the rows past n repeat the last pair's row: xo, unread) -
  // a row's chain is the same at any nr, and a count known only at run time puts the row arrays in memory
  else if (n == 4) tile_dot_nr(tile, x, xo, 4, g0, g1, lane, acc T3_PASS(t3));
#if M > 5
  else if (n == 5) tile_dot_nr(tile, x, xo, 5, g0, g1, lane, acc T3_PASS(t3));
#endif
#if M > 6
  else if (n == 6) tile_dot_nr(tile, x, xo, 6, g0, g1, lane, acc T3_PASS(t3));
#endif
#if M > 7
  else if (n == 7) tile_dot_nr(tile, x, xo, 7, g0, g1, lane, acc T3_PASS(t3));
#endif
#if M > 8
  else if (n == 8) tile_dot_nr(tile, x, xo, 8, g0, g1, lane, acc T3_PASS(t3));
  else tile_dot_nr(tile, x, xo, M, g0, g1, lane, acc T3_PASS(t3));
#endif
#endif
}
#endif
#define SH_T __global const uint*

// The union schedule in one sub-group's registers (every sub-group derives it alone: no SLM, no barrier): pair
// p = lane + 16 i is held in register i. q4_union_sg: each pair's id and owner (the first pair with its id), whether it
// is a first pair and its rank among them (first-occurrence order); returns the distinct count. q4_union_set: expert of
// rank d - its id, the flag and place of each of its pairs (row order); returns its pair count. q4_pair_at: its k-th pair.
#define PREG ((NPAIR + SG - 1) / SG)
inline uint q4_union_sg(__global const uint* restrict route, uint lane, __private uint* id, __private uint* own,
                        __private uint* fl, __private uint* rk) {
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    const uint p = lane + SG * i;
    id[i] = p < NPAIR ? min(route[(size_t)(p / MOE_K) * RW + R_IDS + p % MOE_K], (uint)(MOE_E - 1)) : 0xFFFFFFFFu;
    own[i] = p;
  }
  #pragma unroll
  for (uint q = 0; q < NPAIR; ++q) {
    const uint idq = sub_group_broadcast(id[q / SG], q % SG);
    #pragma unroll
    for (uint i = 0; i < PREG; ++i) {
      const uint p = lane + SG * i;
      if (q < p && own[i] == p && id[i] == idq) own[i] = q;
    }
  }
  uint carry = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    const uint p = lane + SG * i;
    fl[i] = (p < NPAIR && own[i] == p) ? 1u : 0u;
    rk[i] = carry + sub_group_scan_exclusive_add(fl[i]);
    carry += sub_group_reduce_add(fl[i]);
  }
  return carry;
}
inline uint q4_union_set(uint lane, uint d, __private const uint* id, __private const uint* own,
                         __private const uint* fl, __private const uint* rk, uint* e, __private uint* mf,
                         __private uint* mpos) {
  uint f0 = 0, x = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i)
    if (fl[i] && rk[i] == d) {
      f0 = lane + SG * i;
      x = id[i];
    }
  f0 = sub_group_reduce_max(f0);
  *e = sub_group_reduce_max(x);
  uint carry = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    const uint p = lane + SG * i;
    mf[i] = (p < NPAIR && own[i] == f0) ? 1u : 0u;
    mpos[i] = carry + sub_group_scan_exclusive_add(mf[i]);
    carry += sub_group_reduce_add(mf[i]);
  }
  return carry;
}
inline uint q4_pair_at(uint lane, uint k, __private const uint* mf, __private const uint* mpos) {
  uint pk = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i)
    if (mf[i] && mpos[i] == k) pk = lane + SG * i;
  return sub_group_reduce_max(pk);
}

// CPU_ROUTE (_TBL only; q4_moe.cl's CPU_ROUTE at M >= 2): the distinct experts whose gate||up table
// address lies in the layer's host mirror [mlo, mlo + msz), in first-occurrence order (the union's rank order) - the
// first dec[n] of the n such go to the CPU. gate||up and down skip those sets while the CPU computes in parallel, and
// q4_moe_finish / q4_moe_finish_mail / q4_moe_finish_part wait on ch.done after down and read each CPU pair's fp32
// down sum from cpu_y [M][SLOTS][HIDDEN]. Under MOE_TP_PART (a tp card's half experts) that sum is the pair's partial,
// folded and sent to the peer as the card's own.
#if CPU_ROUTE
#if !Q4_EXPERT_TABLE || defined(UNION_COUNT)
#error "q4_moe_union CPU_ROUTE: the table form"
#endif
#define CPU_ARGS , ulong mlo, ulong msz, __global const uint* restrict dec
inline bool q4_on_host(__global const uint* restrict w_gu, uint e, ulong mlo, ulong msz) {
  return (ulong)(intptr_t)Q4_EXPERT_GU(w_gu, e) - mlo < msz;
}
// Whether the expert of rank d (q4_union_sg's registers) is a CPU expert; uniform across the sub-group.
inline bool q4_union_cpu(uint lane, uint d, __private const uint* id, __private const uint* fl,
                         __private const uint* rk, __global const uint* restrict w_gu, ulong mlo, ulong msz,
                         __global const uint* restrict dec) {
  uint hf[PREG], hr[PREG], carry = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i) {
    hf[i] = (fl[i] && q4_on_host(w_gu, id[i], mlo, msz)) ? 1u : 0u;
    hr[i] = carry + sub_group_scan_exclusive_add(hf[i]);
    carry += sub_group_reduce_add(hf[i]);
  }
  const uint lim = dec[carry];
  uint c = 0;
  #pragma unroll
  for (uint i = 0; i < PREG; ++i)
    if (fl[i] && rk[i] == d) c = (hf[i] && hr[i] < lim) ? 1u : 0u;
  return sub_group_reduce_max(c) != 0u;
}
#else
#define CPU_ARGS
#endif

// The plan form's gate||up on the bf16 matrix engine (DPAS): the tile's int4 values (nibble - 8) are exact in bf16, so
// each k16 step is one DPAS of up to 8 rows (two past 8 rows: the shared expert's 16) against the lane's column, then
// the k-group's scale on the group's sums. Not bitwise tile_dot_nr (the DPAS's own sum order inside a step) - judged
// against the f32 reference; the 4-row lists keep the scalar chain unless U_DPAS (a shape set's 4-row verify: each row's dots the
// DPAS's whatever rows share the launch, so the rows list's PL_DPAS gate||up is the 4-row verify's bitwise). A k-group's tile: word j of the lane's column holds
// k 8j .. 8j + 7 (nibble i at bits 4i); step d (words 2d, 2d + 1) as the B operand is pair i = byte i % 4 of word
// 2d + i / 4 through `lut` (a byte's two values as bf16 bits, the even k low). A: row r's x[16 d + lane].
#if (UNION_PLAN && (!PL_ROWS || PL_DPAS)) || U_DPAS
inline void q4_lut_fill(__local uint* lut) {
  for (uint i = get_local_id(0); i < 256; i += get_local_size(0)) {
    const float lo = (float)((int)(i & 15u) - 8), hi = (float)((int)(i >> 4) - 8);
    lut[i] = (as_uint(lo) >> 16) | (as_uint(hi) & 0xFFFF0000u);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
#if UNION_PLAN && !PL_ROWS && (M < 5 || M > 16)
#error "q4_moe_union UNION_PLAN: the DPAS gate||up takes 5..16 rows (the 8-row and 16-row verify lists)"
#endif
inline void tile_dot_dpas(const __global uint* restrict tile, const __global ushort* restrict x, __private const uint* xo,
                          uint n, uint g0, uint g1, uint lane, __local const uint* restrict lut,
                          __private float* acc T3_ARG) {
  float8 c0 = (float8)(0.f), c1 = (float8)(0.f);
// PL_HOLD 1: 6..8 rows take the hold-all form too (every row's A held over the k-group; bitwise the per-step form)
#ifndef PL_HOLD
#define PL_HOLD 0
#endif
#if M <= 5 || (M > 8 && !PL_ROWS) || PL_HOLD
  for (uint g = g0; g < g1; ++g, tile += T_STRIDE) {
    uint wv[WPG];
    LOAD_TILE(tile, lane, wv);
    const float scale = vload_half(lane, (const __global half*)(tile + T_SCALE));
    short xa[16][4];
    #pragma unroll
    for (uint r = 0; r < 16; ++r) {
      ushort4 v = (ushort4)(0);
      if (r < M && r < n) v = intel_sub_group_block_read_us4(x + xo[r < M ? r : 0] + g * GROUP);
      xa[r][0] = as_short(v.s0); xa[r][1] = as_short(v.s1); xa[r][2] = as_short(v.s2); xa[r][3] = as_short(v.s3);
    }
    float8 s0 = (float8)(0.f), s1 = (float8)(0.f);
    #pragma unroll
    for (uint d = 0; d < 4; ++d) {
      uint p[8];
      #pragma unroll
#if EXP_BITS == 8
      for (uint i = 0; i < 8; ++i) p[i] = (uint)pair_i8(wv[4 * d + i / 2], i % 2);
#else
      for (uint i = 0; i < 8; ++i) p[i] = lut[(wv[2 * d + i / 4] >> (8 * (i % 4))) & 255u];
#endif
      const int8 b = as_int8(vload8(0, p));
      const short8 a = (short8)(xa[0][d], xa[1][d], xa[2][d], xa[3][d], xa[4][d], xa[5][d], xa[6][d], xa[7][d]);
      s0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, s0);
      if (n > 8) {   // uniform across the sub-group
        const short8 a1 =
            (short8)(xa[8][d], xa[9][d], xa[10][d], xa[11][d], xa[12][d], xa[13][d], xa[14][d], xa[15][d]);
        s1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b, s1);
      }
    }
    c0 += s0 * scale;
    c1 += s1 * scale;
  }
#else
  // 6..8 rows (and the rows list's 8-row chunks): each k16 step's rows read where the DPAS takes them (a lane's element
  // d of the 4-wide block read is step d's) - holding all four spills at 128 GRF a thread. At 16 rows this form spills
  // more and is slower.
  for (uint g = g0; g < g1; ++g, tile += T_STRIDE) {
    uint wv[WPG];
    LOAD_TILE(tile, lane, wv);
    const float scale = vload_half(lane, (const __global half*)(tile + T_SCALE));
    float8 s0 = (float8)(0.f), s1 = (float8)(0.f);
    #pragma unroll
    for (uint d = 0; d < 4; ++d) {
      uint p[8];
      #pragma unroll
#if EXP_BITS == 8
      for (uint i = 0; i < 8; ++i) p[i] = (uint)pair_i8(wv[4 * d + i / 2], i % 2);
#else
      for (uint i = 0; i < 8; ++i) p[i] = lut[(wv[2 * d + i / 4] >> (8 * (i % 4))) & 255u];
#endif
      const int8 b = as_int8(vload8(0, p));
      short xa[16];
      #pragma unroll
      for (uint r = 0; r < 16; ++r)
        xa[r] = r < M && r < n ? as_short(intel_sub_group_block_read_us(x + xo[r < M ? r : 0] + g * GROUP + d * SG))
                               : (short)0;
      const short8 a = (short8)(xa[0], xa[1], xa[2], xa[3], xa[4], xa[5], xa[6], xa[7]);
      s0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b, s0);
      if (n > 8) {   // uniform across the sub-group
        const short8 a1 = (short8)(xa[8], xa[9], xa[10], xa[11], xa[12], xa[13], xa[14], xa[15]);
        s1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b, s1);
      }
    }
    c0 += s0 * scale;
    c1 += s1 * scale;
  }
#endif
  float cv[16];
  vstore8(c0, 0, cv);
  vstore8(c1, 1, cv);
  #pragma unroll
  for (uint r = 0; r < M16; ++r) acc[r] = cv[r];
}
#endif

#if !UNION_PLAN
// ---------------------------------------------------------------------------------------------------------------
// gate||up: work-group (set, blk) owns n-tiles 4 blk .. 4 blk + 3 of its set's expert; sub-group (tile_idx, q): one
// 16-column tile, K slice q, merged per pair by q4_moe_gate_up's pairwise tree.
__attribute__((reqd_work_group_size(WG_UP, 1, 1)))
Q4_SG16
__kernel void q4_moe_gate_up(__global const uint* restrict route, __global const ushort* restrict x,
                             __global const uint* restrict w, SH_T restrict w_sh, __global ushort* restrict h CNT_ARG
                             CPU_ARGS XR_ARG) {
  __local float red[M][4 * UP_KS][SG];
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint tile_idx = sg / UP_KS;
  const uint q = sg % UP_KS;
  const uint set = get_group_id(1) * SLOTS + get_group_id(0) / (NT_UP / 4);
  const uint blk = get_group_id(0) % (NT_UP / 4);
  const uint n_tile = blk * 4 + tile_idx;
  __local uint s_nd, s_e, s_n, s_rs[NPAIR > M ? NPAIR : M];   // the set's expert and its pairs' [row][slot] places
#if CPU_ROUTE
  __local uint s_cpu;
#endif
  if (sg == 0) {   // the schedule once a work-group (sub-group 0's registers), shared through SLM
    uint id[PREG], own[PREG], fl[PREG], rk[PREG], mf[PREG], mpos[PREG];
    const uint nd = q4_union_sg(route, lane, id, own, fl, rk);
    uint e = 0, n_all = M;
    if (set == 0) {
      if (lane < M) s_rs[lane] = lane * SLOTS + SHARED_SLOT;
    } else if (set <= nd) {
#if CPU_ROUTE
      const bool cpu = q4_union_cpu(lane, set - 1, id, fl, rk, w, mlo, msz, dec);
      if (lane == 0) s_cpu = cpu ? 1u : 0u;
#endif
      n_all = q4_union_set(lane, set - 1, id, own, fl, rk, &e, mf, mpos);
      #pragma unroll
      for (uint i = 0; i < PREG; ++i) {
        const uint p = lane + SG * i;
        if (mf[i]) s_rs[mpos[i]] = (p / MOE_K) * SLOTS + p % MOE_K;
      }
    }
    if (lane == 0) {
      s_nd = nd;
      s_e = e;
      s_n = n_all;
#if CPU_ROUTE
      if (set == 0 || set > nd) s_cpu = 0u;
#endif
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#if U_DPAS
  __local uint lut[256];
  q4_lut_fill(lut);
#endif
  if (set > s_nd) return;   // uniform: fewer distinct experts than set
#if CPU_ROUTE
  if (s_cpu) return;        // uniform: the CPU computes this expert
#endif
  const bool shared = set == 0;
  const uint e = s_e, n_all = s_n;
#ifdef UNION_COUNT
  if (lid == 0) atomic_inc(cnt + (shared ? MOE_E : e));
#endif
  const uint g0 = q * (G_UP / UP_KS);
  const __global uint* restrict tile = Q4_EXPERT_GU(w, e) + ((size_t)n_tile * G_UP + g0) * RT_U32;
  for (uint base = 0; base < n_all; base += M) {   // more than M pairs only on a row that repeats an id
    const uint n = min((uint)M, n_all - base);
    uint xo[M], rs[M];   // the pair's x row and its [row][slot] place
    #pragma unroll
    for (uint r = 0; r < M; ++r) {
      rs[r] = s_rs[base + min(r, n - 1)];
      xo[r] = (rs[r] / SLOTS) * HIDDEN;
    }
    float acc[M];
#if U_DPAS
    tile_dot_dpas(shared ? w_sh + ((size_t)n_tile * G_UP + g0) * TILE_U32 : tile, X_SEL(shared), xo, n, g0,
                  g0 + G_UP / UP_KS, lane, lut, acc T3_PASS(!shared));
#else
    if (!shared) {
      tile_dot_rows(tile, X_ROUTED, xo, n, g0, g0 + G_UP / UP_KS, lane, acc T3_PASS(true));
    } else {
      tile_dot_rows(w_sh + ((size_t)n_tile * G_UP + g0) * TILE_U32, x, xo, n, g0, g0 + G_UP / UP_KS, lane,
                    acc T3_PASS(false));
    }
#endif
    #pragma unroll
    for (uint r = 0; r < M; ++r) red[r][sg][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = UP_KS / 2; stride > 0; stride >>= 1) {
      if (q < stride)
        #pragma unroll
        for (uint r = 0; r < M; ++r) red[r][sg][lane] += red[r][sg + stride][lane];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (q == 0 && (tile_idx & 1u) == 0) {
      const uint i = blk * 32 + (tile_idx / 2) * SG + lane;
      #pragma unroll
      for (uint r = 0; r < M; ++r)
        if (r < n) {
          const ushort g_b = rne_bf16(red[r][sg][lane]);
          const ushort u_b = rne_bf16(red[r][sg + UP_KS][lane]);
          h[(size_t)rs[r] * INTER + i] = rne_bf16(rf(silu_t(bf16f(g_b))) * bf16f(u_b));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // the next pass reuses red
  }
}

// MOE_TP_PART: q4_moe.cl's tensor-parallel half (DN_KS 1, `_TP_L`) - y fp32 [SLOTS][M][HIDDEN], kept on the card
// (q4_moe.cl's q4_moe_finish_mail crosses each card's combine, or this binary's under CPU_ROUTE).
// Under CPU_ROUTE, both gate||up and down skip CPU sets and down writes fp32 partials (part [M][SLOTS][HIDDEN] on
// one card, slots [SLOTS][M][HIDDEN] under tp) so the GPU overlaps both phases with the CPU; q4_moe_finish /
// q4_moe_finish_mail then merges cpu_y after ch.done.
#if MOE_TP_PART
#if DN_KS != 1
#error "q4_moe_union MOE_TP_PART: DN_KS 1 (a card's 5 groups in one partial)"
#endif
#endif
#if MOE_TP_PART || CPU_ROUTE
#define Y_T __global float* restrict
#else
#define Y_T __global ushort* restrict
#endif
// down + the combine, one 16-column n-tile of the hidden row for every row per work-group.
__attribute__((reqd_work_group_size(WG_DN, 1, 1)))
Q4_SG16
__kernel void q4_moe_down(__global const uint* restrict route, __global const ushort* restrict h,
                          __global const uint* restrict w, SH_T restrict w_sh, Y_T y
                          CNT_ARG
#if CPU_ROUTE
                          CPU_ARGS, __global const uint* restrict w_gu
#endif
                          ) {
#if !MOE_TP_PART && !CPU_ROUTE
  __local float red[M * SLOTS * DN_KS][SG];   // [row][slot][K slice]
#endif
  if (get_group_id(1) != 0) return;   // uniform: work-group (n_tile, 0) does every row
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint n_tile = get_group_id(0);
  uint id[PREG], own[PREG], fl[PREG], rk[PREG], mf[PREG], mpos[PREG];
  const uint nd = q4_union_sg(route, lane, id, own, fl, rk);
  for (uint set = sg; set <= nd; set += SLOTS) {   // uniform across the sub-group
    const bool shared = set == 0;
    uint e = 0;
    const uint n_all = shared ? M : q4_union_set(lane, set - 1, id, own, fl, rk, &e, mf, mpos);
#if CPU_ROUTE
    if (!shared && q4_union_cpu(lane, set - 1, id, fl, rk, w_gu, mlo, msz, dec)) continue;   // CPU computes this expert
#endif
    for (uint base = 0; base < n_all; base += M) {
      const uint n = min((uint)M, n_all - base);
      uint xo[M], rs[M];   // the pair's h row and its [row][slot] place
      #pragma unroll
      for (uint r = 0; r < M; ++r) {
        const uint i = base + min(r, n - 1);
        const uint p = shared ? 0u : q4_pair_at(lane, i, mf, mpos);
        rs[r] = shared ? i * SLOTS + SHARED_SLOT : (p / MOE_K) * SLOTS + p % MOE_K;
        xo[r] = rs[r] * INTER;
      }
#if !MOE_TP_PART && CPU_ROUTE
      float v[DN_KS][M];
#endif
      for (uint q = 0; q < DN_KS; ++q) {   // K slice q: q4_moe_down's sub-group (slot, q) chain
        const uint g0 = q * (G_DN / DN_KS);
#ifdef UNION_COUNT
        if (base == 0 && lane == 0) atomic_inc(cnt + (MOE_E + 1) + (shared ? MOE_E : e));
#endif
        float acc[M];
        if (!shared) {
          tile_dot_rows(Q4_EXPERT_DN(w, e) + ((size_t)n_tile * G_DN + g0) * RT_U32, h, xo, n, g0, g0 + G_DN / DN_KS,
                        lane, acc T3_PASS(true));
        } else {
          tile_dot_rows(w_sh + ((size_t)n_tile * G_DN + g0) * TILE_U32, h, xo, n, g0, g0 + G_DN / DN_KS, lane,
                        acc T3_PASS(false));
        }
#if MOE_TP_PART
        #pragma unroll
        for (uint r = 0; r < M; ++r)   // a constant trip count: acc and rs stay in registers
          if (r < n) {
            const uint m = rs[r] / SLOTS, slot = rs[r] % SLOTS;
            const size_t ey = ((size_t)slot * M + m) * HIDDEN + n_tile * SG + lane;
            y[ey] = acc[r];
          }
#elif CPU_ROUTE
        #pragma unroll
        for (uint r = 0; r < M; ++r) v[q][r] = acc[r];
#else
        #pragma unroll
        for (uint r = 0; r < M; ++r)   // a constant trip count: acc and rs stay in registers
          if (r < n) red[rs[r] * DN_KS + q][lane] = acc[r];
#endif
      }
#if !MOE_TP_PART && CPU_ROUTE
      for (uint stride = DN_KS / 2; stride > 0; stride >>= 1)
        for (uint k = 0; k < stride; ++k)
          #pragma unroll
          for (uint r = 0; r < M; ++r) v[k][r] += v[k + stride][r];
      #pragma unroll
      for (uint r = 0; r < M; ++r)
        if (r < n) y[(size_t)rs[r] * HIDDEN + n_tile * SG + lane] = v[0][r];
#endif
    }
  }
#if !MOE_TP_PART && !CPU_ROUTE
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lid; i < M * SLOTS * SG; i += WG_DN) {   // each (row, slot)'s K-slice tree, q4_moe_down's order
    const uint rs = i / SG, ln = i % SG;
    for (uint stride = DN_KS / 2; stride > 0; stride >>= 1)
      for (uint k = 0; k < stride; ++k) red[rs * DN_KS + k][ln] += red[rs * DN_KS + k + stride][ln];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint i = lid; i < M * SG; i += WG_DN) {
    const uint m = i / SG, ln = i % SG;
    const __global uint* restrict rr = route + (size_t)m * RW;
    float sum = 0.0f;
    for (uint k = 0; k < MOE_K; ++k) {
      const float t = rf(rf(red[(m * SLOTS + k) * DN_KS][ln]) * as_float(rr[R_W + k]));
      sum = sum + t;
    }
    const ushort r_b = rne_bf16(sum);
    const ushort sh_b = rne_bf16(rf(red[(m * SLOTS + SHARED_SLOT) * DN_KS][ln]) * as_float(rr[R_SG]));
    y[(size_t)m * HIDDEN + n_tile * SG + ln] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
  }
#endif
}

#if CPU_ROUTE
#if HIDDEN % 256 != 0
#error "q4_moe_union CPU_ROUTE finish: HIDDEN must be whole 256-column work-groups"
#endif
// Sub-group 0 fills s_own[p] (first-occurrence owner of pair p) and s_own_cpu[p] (1 iff owner p is a CPU expert).
inline void q4_union_cpu_tables(__global const uint* restrict route, __global const uint* restrict w_gu, ulong mlo,
                                ulong msz, __global const uint* restrict dec, __local uint* s_own,
                                __local uint* s_own_cpu) {
  if (get_sub_group_id() == 0) {
    const uint lane = get_sub_group_local_id();
    uint id[PREG], own[PREG], fl[PREG], rk[PREG];
    q4_union_sg(route, lane, id, own, fl, rk);
    uint hf[PREG], hr[PREG], nh = 0;
    #pragma unroll
    for (uint i = 0; i < PREG; ++i) {
      hf[i] = (fl[i] && q4_on_host(w_gu, id[i], mlo, msz)) ? 1u : 0u;
      hr[i] = nh + sub_group_scan_exclusive_add(hf[i]);
      nh += sub_group_reduce_add(hf[i]);
    }
    const uint lim = dec[nh];
    #pragma unroll
    for (uint i = 0; i < PREG; ++i) {
      const uint p = lane + SG * i;
      if (p < NPAIR) {
        s_own[p] = own[i];
        s_own_cpu[p] = (hf[i] && hr[i] < lim) ? 1u : 0u;
      }
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
#if !MOE_TP_PART
__attribute__((reqd_work_group_size(256, 1, 1)))
Q4_SG16
__kernel void q4_moe_finish(__global const uint* restrict route, __global const float* restrict part,
                            __global ushort* restrict y, __global const uint* restrict w_gu, ulong mlo, ulong msz,
                            __global const uint* restrict dec, __global const float* restrict cpu_y) {
  __local uint s_own[NPAIR], s_own_cpu[NPAIR];
  q4_union_cpu_tables(route, w_gu, mlo, msz, dec, s_own, s_own_cpu);
  const uint m = get_group_id(1);
  const size_t col = get_global_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  const size_t base = (size_t)m * SLOTS * HIDDEN + col;
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
    const float pv = s_own_cpu[s_own[m * MOE_K + k]] ? cpu_y[base + (size_t)k * HIDDEN]
                                                     : part[base + (size_t)k * HIDDEN];
    const float t = rf(rf(pv) * as_float(rr[R_W + k]));
    sum = sum + t;
  }
  const ushort r_b = rne_bf16(sum);
  const ushort sh_b = rne_bf16(rf(part[base + (size_t)SHARED_SLOT * HIDDEN]) * as_float(rr[R_SG]));
  y[(size_t)m * HIDDEN + col] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#else
#define TP_MROWS 8
#include "tp_wire.h"
#include "tp_mail.h"
__attribute__((reqd_work_group_size(256, 1, 1)))
Q4_SG16
__kernel void q4_moe_finish_mail(__global const uint* restrict route, __global const float* restrict slots,
                                 __global uint* peer_box, __global uint* box, __global uint* state, uint spin_limit,
                                 uint rank, __global ushort* restrict y, __global const uint* restrict w_gu, ulong mlo,
                                 ulong msz, __global const uint* restrict dec, __global const float* restrict cpu_y) {
  __local uint s_own[NPAIR], s_own_cpu[NPAIR];
  q4_union_cpu_tables(route, w_gu, mlo, msz, dec, s_own, s_own_cpu);
  const uint m = get_group_id(1);
  const size_t col = get_global_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
    const float pv = s_own_cpu[s_own[m * MOE_K + k]] ? cpu_y[(size_t)(m * SLOTS + k) * HIDDEN + col]
                                                     : slots[((size_t)k * M + m) * HIDDEN + col];
    sum = sum + pv * as_float(rr[R_W + k]);
  }
  const float sh = slots[((size_t)SHARED_SLOT * M + m) * HIDDEN + col];
  const size_t at = (size_t)m * 2 * HIDDEN + col;
  mail_put(peer_box + at, sum);
  mail_put(peer_box + at + HIDDEN, sh);
  const float2 peer = mail_take2(box, at, at + HIDDEN, state, spin_limit, (uint)at);
  float r = 0.f, s = 0.f;
  if (rank == 0u) {
    r += sum;
    r += peer.x;
    s += sh;
    s += peer.y;
  } else {
    r += peer.x;
    r += sum;
    s += peer.y;
    s += sh;
  }
  const ushort r_b = rne_bf16(r);
  const ushort sh_b = rne_bf16(rf(s) * as_float(rr[R_SG]));
  y[(size_t)m * HIDDEN + col] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#endif
#endif

#else  // UNION_PLAN
// UNION_PLAN (the 16-row verify list, and the 8-row ones at M 5..8; `_PL`): at 16 rows every work-group (gate||up)
// and sub-group (the down) deriving the union alone costs more than the experts' reads. So one launch
// writes the schedule once a layer and the down is spread over its sets: the same products in the same order per pair,
// bitwise the form above (the gate||up's matrix-engine dots are not).
//   q4_moe_plan(route, plan, cut [, w_gu, mlo, msz, dec])   grid (1), WG 256: plan u32 - [0] the distinct count nd;
//     set d (0 the shared expert, d >= 1 the expert of rank d - 1) at 1 + 4 d: {expert, its first pair, its pairs, on
//     the CPU}; the pairs' [row][slot] places from PL_PAIRS in set order (each set's in row order). cut[0]
//     (Control::cut_rows): bit r set - row r is no request's pending id or kept draft (a verify over several requests,
//     its run's rows past its drafts), so none of its pairs is planned: its experts are not read, its h / part rows
//     not written (its y the finish's of stale partials, read by no kept row). Every planned pair's products and order
//     are the same, so a kept row is bitwise whatever rows are cut. A _CPU build plans every row (the host's own copy
//     of the plan does not see the bits). Past 32 rows the mask is two words: cut[1] holds rows 32..63.
//   q4_moe_gate_up(plan, x, w, w_sh, h)                grid (11 x NT_UP / 4, M), WG 64 x UP_KS - as above, each
//     dot on the bf16 DPAS (tile_dot_dpas, below: not bitwise the form above); PL_ROWS (`_PLR`, the list over several
//     requests' 4-row verifies; Flash-Next's 8- and 16-row lists' _PL) each pair's scalar tile_dot_rows chain instead,
//     so every row's h, part and y are the 4-row _U form's bitwise whatever rows share the list.
//   q4_moe_down(plan, h, w, w_sh, part [, cpu_y])      grid (HIDDEN / 16, ceil((10 M + 1) / 11)), WG 16 x 11: sub-group
//     s of work-group (n_tile, y) the set 11 y + s - each pair's K-slice tree into part fp32 [M][SLOTS][HIDDEN] (a
//     CPU set's: its cpu_y sum, the tree's value with the -0 slices).
//   q4_moe_finish(route, part, y)                      grid (HIDDEN / 256, M), WG 256: q4_moe_down's epilogue.
//   (HC_TAIL, _HCT: the finish alone - q4_moe_finish / q4_moe_finish_mail with the next combine and norm, below.)
//   (MOE_TP_FIN, tp: q4_moe_finish_part / q4_moe_finish_sum, the combine split around the crossing - below.)
#if MOE_TP_PART || defined(UNION_COUNT)
#error "q4_moe_union UNION_PLAN: the one-card form"
#endif
// PL_ROWS: a set's pairs in chunks (the gate||up's 4, 8 under PL_DPAS: one DPAS of 8 rows; the down's 4), each chunk
// its own work-group (gate||up) or sub-group (the down) - the grids' y x PL_UNITS (unit = set x PL_UNITS + chunk) - so
// no work-group carries the shared expert's 16 rows alone. PL_DPAS: the gate||up on the DPAS (tile_dot_dpas), the
// rows list of a shape set whose 4-row _U is U_DPAS. The scalar chain at 17..64 rows keeps the 4-pair chunks: unit ch
// takes a set's pairs 4 ch .. 4 ch + 3 and then 16 + 4 ch .., 32 + 4 ch .., 48 + 4 ch .. (further passes of the same
// work-group or sub-group; the DPAS chunks 8 ch .. and 32 + 8 ch ..), so the rows past 16 are further chunks of the
// same chain and the grids are the 16-row build's but for M.
#if PL_ROWS
#define PL_UNITS 4
#if PL_DPAS
#define PL_CH_UP 8
#else
#define PL_CH_UP 4
#endif
#define PL_CH_DN 4
#define PL_SETUP(u) const uint set = (u) / PL_UNITS, ch = (u) % PL_UNITS
#define PL_FIRST(c) (ch * (c))
#define PL_STEP(c) (PL_UNITS * (c))
#define PL_N(c) (c)
#else
#define PL_CH_UP M
#define PL_CH_DN M
#define PL_SETUP(u) const uint set = (u)
#define PL_FIRST(c) 0u
#define PL_STEP(c) M
#define PL_N(c) M
#endif
#define PL_ND 0
#define PL_SET(d) (1u + 4u * (d))
#define PL_PAIRS (1u + 4u * (NPAIR + 1u))
#define PL_MASK (PL_PAIRS + NPAIR + M)
#if NPAIR >= 512                    /* the 64-row list: 640 pairs at Flash-Next's 10 slots, 512 at 8 */
#define WG_PLAN 1024
#else
#define WG_PLAN (NPAIR < 256 ? 256 : 512)   /* kernels::qwen4exp::wide_moe_plan_wg */
#endif
#if NPAIR >= WG_PLAN
#error "q4_moe_union UNION_PLAN: q4_moe_plan holds a pair a work-item and set 0 .. nd a work-item (NPAIR < 1024)"
#endif
// The work-group's exclusive prefix sum of v in work-item order (sub-group scans, then the sub-groups' totals in SLM);
// *total the sum. Every work-item calls it.
inline uint plan_scan(uint v, __local uint* s_sg, uint* total) {
  const uint sg = get_sub_group_id();
  const uint x = sub_group_scan_exclusive_add(v);
  if (get_sub_group_local_id() == SG - 1) s_sg[sg] = x + v;
  barrier(CLK_LOCAL_MEM_FENCE);
  uint before = 0, all = 0;
  for (uint i = 0; i < WG_PLAN / SG; ++i) {
    const uint t = s_sg[i];
    before += i < sg ? t : 0u;
    all += t;
  }
  barrier(CLK_LOCAL_MEM_FENCE);   // s_sg is reused by the next scan
  *total = all;
  return before + x;
}
#if !HC_TAIL   // an _HCT build holds only the finish (its other entries are the plain build's)
// A pair a work-item (p = the local id): its id, its owner (the first pair with its id) and its place among that set's
// pairs (the earlier pairs with its id), the first pairs ranked by work-group scans; the same plan words as the union
// derived in one sub-group's registers, without every sub-group repeating that derivation. Each set's count comes from
// its first pair's later pairs, not from a local atomic: with one in the module IGC compiles the one-card 16-row
// gate||up to a slower binary.
__attribute__((reqd_work_group_size(WG_PLAN, 1, 1)))
Q4_SG16
__kernel void q4_moe_plan(__global const uint* restrict route, __global uint* restrict plan,
                          __global const uint* restrict cut
#if CPU_ROUTE
                          , __global const uint* restrict w_gu, ulong mlo, ulong msz, __global const uint* restrict dec
#endif
                          ) {
  __local uint s_id[NPAIR], s_rk[NPAIR + 1], s_e[NPAIR + 1], s_cnt[NPAIR + 1], s_cpu[NPAIR + 1], s_sg[WG_PLAN / SG];
#if CPU_ROUTE
  __local uint s_pcpu[NPAIR];
  const uint skip = 0;
#elif M > 32   // two words: cut[1] holds rows 32..63
  const ulong skip = ((ulong)cut[1] << 32 | (ulong)cut[0]) & (M < 64 ? ((ulong)1 << M) - 1 : ~(ulong)0);
#else
  const uint skip = cut[0] & (M < 32 ? (1u << M) - 1u : ~0u);
#endif
  const uint p = get_local_id(0);
  const bool live = p < NPAIR && ((skip >> (p / MOE_K)) & 1u) == 0;
  uint id = 0;
  if (live) id = min(route[(size_t)(p / MOE_K) * RW + R_IDS + p % MOE_K], (uint)(MOE_E - 1));
  if (p < NPAIR) s_id[p] = live ? id : 0xFFFFFFFFu;   // a cut pair matches no expert
  if (p == 0) {   // set 0, the shared expert: every row not cut
    s_cnt[0] = M - popcount(skip);
    s_e[0] = 0;
    s_cpu[0] = 0;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  uint own = p, k = 0, after = 0;   // after: the later pairs with its id
  if (live)
    for (uint q = 0; q < NPAIR; ++q)
      if (s_id[q] == id) {
        own = q < p && k == 0 ? q : own;
        k += q < p ? 1u : 0u;
        after += q > p ? 1u : 0u;
      }
  const uint fl = live && own == p ? 1u : 0u;
  uint nd;
  const uint rk = plan_scan(fl, s_sg, &nd);
#if CPU_ROUTE
  const uint hf = fl && q4_on_host(w_gu, id, mlo, msz) ? 1u : 0u;
  uint nh;
  const uint hr = plan_scan(hf, s_sg, &nh);
#endif
  if (fl) {
    s_rk[p] = rk;
    s_e[rk + 1] = id;
    s_cnt[rk + 1] = 1u + after;
#if CPU_ROUTE
    s_cpu[rk + 1] = hf && hr < dec[nh] ? 1u : 0u;
#else
    s_cpu[rk + 1] = 0;
#endif
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint d = live ? 1u + s_rk[own] : 0u;
#if CPU_ROUTE
  if (p < NPAIR) s_pcpu[p] = live && s_cpu[d] ? (1u << (p % MOE_K)) : 0u;
#endif
  const uint n = p <= nd ? s_cnt[p] : 0u;
  uint all;
  const uint o = plan_scan(n, s_sg, &all);
  if (p <= nd) {
    s_rk[p] = o;   // s_rk now the sets' first places (the ranks were read above)
    plan[PL_SET(p)] = s_e[p];
    plan[PL_SET(p) + 1] = o;
    plan[PL_SET(p) + 2] = n;
    plan[PL_SET(p) + 3] = s_cpu[p];
  }
  if (p == 0) plan[PL_ND] = nd;
  if (p < M && ((skip >> p) & 1u) == 0)   // set 0, the shared expert: every row not cut, in row order
#if M > 32   // the rows below p in a 64-bit mask (a _CPU build's skip is 0)
    plan[PL_PAIRS + p - (uint)popcount((ulong)skip & (((ulong)1 << p) - 1))] = p * SLOTS + SHARED_SLOT;
#else
    plan[PL_PAIRS + p - popcount(skip & ((1u << p) - 1u))] = p * SLOTS + SHARED_SLOT;
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  if (live) plan[PL_PAIRS + s_rk[d] + k] = (p / MOE_K) * SLOTS + p % MOE_K;
#if CPU_ROUTE
  if (p < M) {
    uint mask = 0u;
    for (uint slot = 0; slot < MOE_K; ++slot) mask |= s_pcpu[p * MOE_K + slot];
    plan[PL_MASK + p] = mask;
  }
#endif
}


__attribute__((reqd_work_group_size(WG_UP, 1, 1)))
Q4_SG16
__kernel void q4_moe_gate_up(__global const uint* restrict plan, __global const ushort* restrict x,
                             __global const uint* restrict w, SH_T restrict w_sh, __global ushort* restrict h XR_ARG) {
  __local float red[PL_N(PL_CH_UP)][4 * UP_KS][SG];   // a pass's rows (PL_ROWS: a chunk's)
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint tile_idx = sg / UP_KS;
  const uint q = sg % UP_KS;
  PL_SETUP(get_group_id(1) * SLOTS + get_group_id(0) / (NT_UP / 4));
  const uint blk = get_group_id(0) % (NT_UP / 4);
  const uint n_tile = blk * 4 + tile_idx;
  if (set > plan[PL_ND]) return;          // uniform: fewer distinct experts than set
  if (plan[PL_SET(set) + 3]) return;      // uniform: the CPU computes this expert
#if !PL_ROWS || PL_DPAS
  __local uint lut[256];
  q4_lut_fill(lut);
#endif
  const bool shared = set == 0;
  const uint e = plan[PL_SET(set)], off = plan[PL_SET(set) + 1], n_all = plan[PL_SET(set) + 2];
  const uint g0 = q * (G_UP / UP_KS);
  const __global uint* restrict tile = Q4_EXPERT_GU(w, e) + ((size_t)n_tile * G_UP + g0) * RT_U32;
  // past one chunk only on a row that repeats an id
  for (uint base = PL_FIRST(PL_CH_UP); base < n_all; base += PL_STEP(PL_CH_UP)) {
    const uint n = min((uint)PL_N(PL_CH_UP), n_all - base);
    uint xo[M16], rs[M16];
    #pragma unroll
    for (uint r = 0; r < M16; ++r) {
      rs[r] = plan[PL_PAIRS + off + base + min(r, n - 1)];
      xo[r] = (rs[r] / SLOTS) * HIDDEN;
    }
    float acc[M16];
#if PL_ROWS && !PL_DPAS
    tile_dot_rows(shared ? w_sh + ((size_t)n_tile * G_UP + g0) * TILE_U32 : tile, X_SEL(shared), xo, n, g0,
                  g0 + G_UP / UP_KS, lane, acc T3_PASS(!shared));
#else
    tile_dot_dpas(shared ? w_sh + ((size_t)n_tile * G_UP + g0) * TILE_U32 : tile, X_SEL(shared), xo, n, g0,
                  g0 + G_UP / UP_KS, lane, lut, acc T3_PASS(!shared));
#endif
    #pragma unroll
    for (uint r = 0; r < PL_N(PL_CH_UP); ++r) red[r][sg][lane] = acc[r];
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = UP_KS / 2; stride > 0; stride >>= 1) {
      if (q < stride)
        #pragma unroll
        for (uint r = 0; r < PL_N(PL_CH_UP); ++r) red[r][sg][lane] += red[r][sg + stride][lane];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (q == 0 && (tile_idx & 1u) == 0) {
      const uint i = blk * 32 + (tile_idx / 2) * SG + lane;
      #pragma unroll
      for (uint r = 0; r < PL_N(PL_CH_UP); ++r)
        if (r < n) {
          const ushort g_b = rne_bf16(red[r][sg][lane]);
          const ushort u_b = rne_bf16(red[r][sg + UP_KS][lane]);
          h[(size_t)rs[r] * INTER + i] = rne_bf16(rf(silu_t(bf16f(g_b))) * bf16f(u_b));
        }
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // the next pass reuses red
  }
}

__attribute__((reqd_work_group_size(WG_DN, 1, 1)))
Q4_SG16
__kernel void q4_moe_down(__global const uint* restrict plan, __global const ushort* restrict h,
                          __global const uint* restrict w, SH_T restrict w_sh, __global float* restrict part) {
  const uint lane = get_sub_group_local_id();
  PL_SETUP(get_group_id(1) * SLOTS + get_sub_group_id());
  const uint n_tile = get_group_id(0);
  if (set > plan[PL_ND]) return;   // uniform across the sub-group (no barrier below)
#if CPU_ROUTE
  if (plan[PL_SET(set) + 3]) return;   // computed on the CPU; finish reads cpu_y after down completes
#endif
  const bool shared = set == 0;
  const uint e = plan[PL_SET(set)], off = plan[PL_SET(set) + 1], n_all = plan[PL_SET(set) + 2];
  const size_t col = (size_t)n_tile * SG + lane;
  for (uint base = PL_FIRST(PL_CH_DN); base < n_all; base += PL_STEP(PL_CH_DN)) {
    const uint n = min((uint)PL_N(PL_CH_DN), n_all - base);
    uint xo[PL_N(PL_CH_DN)], rs[PL_N(PL_CH_DN)];   // a pass's rows (PL_ROWS: a chunk's)
    #pragma unroll
    for (uint r = 0; r < PL_N(PL_CH_DN); ++r) {
      rs[r] = plan[PL_PAIRS + off + base + min(r, n - 1)];
      xo[r] = rs[r] * INTER;
    }
    // Three row counts, not tile_dot_rows' nine: its chain keeps v, xo and rs in private memory at 6 rows and more.
    // Rows n.. of the chunk's form repeat the last pair's row and are not stored; a
    // row's chain is the same at any count, so the partials are bitwise. PL_ROWS: the chunk's 4 rows, not M.
    float v[DN_KS][PL_N(PL_CH_DN)];
    for (uint q = 0; q < DN_KS; ++q) {   // K slice q: q4_moe_down's sub-group (slot, q) chain
      const uint g0 = q * (G_DN / DN_KS), g1 = g0 + G_DN / DN_KS;
#if EXP_BITS == 3
      const __global uint* restrict wt =
          shared ? w_sh + ((size_t)n_tile * G_DN + g0) * TILE_U32 : Q4_EXPERT_DN(w, e) + ((size_t)n_tile * G_DN + g0) * RT_U32;
#else
      const __global uint* restrict wt = (shared ? w_sh : Q4_EXPERT_DN(w, e)) + ((size_t)n_tile * G_DN + g0) * TILE_U32;
#endif
      #pragma unroll
      for (uint r = 0; r < PL_N(PL_CH_DN); ++r) v[q][r] = 0.f;
      if (n == 1) tile_dot_nr(wt, h, xo, 1, g0, g1, lane, v[q] T3_PASS(!shared));
      else if (n == 2) tile_dot_nr(wt, h, xo, 2, g0, g1, lane, v[q] T3_PASS(!shared));
      else tile_dot_nr(wt, h, xo, PL_N(PL_CH_DN), g0, g1, lane, v[q] T3_PASS(!shared));
    }
    for (uint stride = DN_KS / 2; stride > 0; stride >>= 1)   // the K-slice tree, the form above's order
      for (uint k = 0; k < stride; ++k)
        #pragma unroll
        for (uint r = 0; r < PL_N(PL_CH_DN); ++r) v[k][r] += v[k + stride][r];
    #pragma unroll
    for (uint r = 0; r < PL_N(PL_CH_DN); ++r)
      if (r < n) part[(size_t)rs[r] * HIDDEN + col] = v[0][r];
  }
}

#endif  // !HC_TAIL

#define WG_FIN 256
#if CPU_ROUTE
#define FIN_CPU_ARGS , __global const uint* restrict plan, __global const float* restrict cpu_y
inline ushort q4_fin_col_cpu(const __global uint* restrict rr, const __global float* restrict pm,
                             const __global float* restrict cm, uint cmask) {
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
    const float pv = ((cmask >> k) & 1u) ? cm[(size_t)k * HIDDEN] : pm[(size_t)k * HIDDEN];
    const float t = rf(rf(pv) * as_float(rr[R_W + k]));
    sum = sum + t;
  }
  const ushort r_b = rne_bf16(sum);
  const ushort sh_b = rne_bf16(rf(pm[(size_t)SHARED_SLOT * HIDDEN]) * as_float(rr[R_SG]));
  return rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#else
#define FIN_CPU_ARGS
#endif
inline ushort q4_fin_col(const __global uint* restrict rr, const __global float* restrict pm) {
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
    const float t = rf(rf(pm[(size_t)k * HIDDEN]) * as_float(rr[R_W + k]));
    sum = sum + t;
  }
  const ushort r_b = rne_bf16(sum);
  const ushort sh_b = rne_bf16(rf(pm[(size_t)SHARED_SLOT * HIDDEN]) * as_float(rr[R_SG]));
  return rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#if HC_TAIL
// HC_TAIL (_HCT): the next gated residual's combine and norm in this launch (q4_hc_tail.h) - grid (1, M), WG 1024,
// q4_moe_finish(route, part, ctrl, H, inj, norm_w, xn): y stays in SLM, H and xn as q4_hc_combine_norm _Y writes them.
#include "qwen4exp/q4_hc_tail.h"
__attribute__((reqd_work_group_size(HCT_WG, 1, 1)))
__kernel void q4_moe_finish(__global const uint* restrict route, __global const float* restrict part,
                            __global const uint* restrict ctrl, __global ushort* restrict H,
                            __global const float* restrict inj, __global const float* restrict norm_w,
                            __global ushort* restrict xn) {
  __local ushort yrow[HIDDEN];
  __local float red[HCT_WG];
  const uint m = get_group_id(1), lid = get_local_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  for (uint col = lid; col < HIDDEN; col += HCT_WG) yrow[col] = q4_fin_col(rr, part + (size_t)m * SLOTS * HIDDEN + col);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (m < hct_rows(ctrl)) hc_tail(m, lid, yrow, red, H, inj, norm_w, xn);   // uniform
}
#else
__attribute__((reqd_work_group_size(WG_FIN, 1, 1)))
__kernel void q4_moe_finish(__global const uint* restrict route, __global const float* restrict part,
                            __global ushort* restrict y FIN_CPU_ARGS) {
  const uint m = get_group_id(1);
  const size_t col = (size_t)get_group_id(0) * WG_FIN + get_local_id(0);
#if CPU_ROUTE
  const size_t off = (size_t)m * SLOTS * HIDDEN + col;
  y[(size_t)m * HIDDEN + col] = q4_fin_col_cpu(route + (size_t)m * RW, part + off, cpu_y + off, plan[PL_MASK + m]);
#else
  y[(size_t)m * HIDDEN + col] = q4_fin_col(route + (size_t)m * RW, part + (size_t)m * SLOTS * HIDDEN + col);
#endif
}
#endif

#if MOE_TP_FIN
// The tp card's half (INTER the card's width): each card combines its own partials before the crossing, so 2 rows of
// HIDDEN cross a row instead of SLOTS. q4_moe_finish_part writes the card's routed sum (each slot's fp32 partial
// times its weight, in slot order) and its shared partial into sums fp32 [M][2][HIDDEN]; tp_send + tp_sum add the two
// cards' (card 0's first) in place; q4_moe_finish_sum then rounds as q4_moe_finish does from its slot sums. Not
// bitwise the per-slot crossing (a slot's two halves are weighted before they are added, its rounding moves after the
// sum) - judged against the f32 reference.
#if !HC_TAIL
__attribute__((reqd_work_group_size(WG_FIN, 1, 1)))
__kernel void q4_moe_finish_part(__global const uint* restrict route, __global const float* restrict part,
                                 __global float* restrict sums FIN_CPU_ARGS) {
  const uint m = get_group_id(1);
  const size_t col = (size_t)get_group_id(0) * WG_FIN + get_local_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  const size_t off = (size_t)m * SLOTS * HIDDEN + col;
  const __global float* restrict pm = part + off;
#if CPU_ROUTE
  const __global float* restrict cm = cpu_y + off;
  const uint cmask = plan[PL_MASK + m];
#endif
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
#if CPU_ROUTE
    const float pv = ((cmask >> k) & 1u) ? cm[(size_t)k * HIDDEN] : pm[(size_t)k * HIDDEN];
#else
    const float pv = pm[(size_t)k * HIDDEN];
#endif
    sum = sum + pv * as_float(rr[R_W + k]);
  }
  sums[(size_t)m * 2 * HIDDEN + col] = sum;
  sums[((size_t)m * 2 + 1) * HIDDEN + col] = pm[(size_t)SHARED_SLOT * HIDDEN];
}

__attribute__((reqd_work_group_size(WG_FIN, 1, 1)))
__kernel void q4_moe_finish_sum(__global const uint* restrict route, __global const float* restrict sums,
                                __global ushort* restrict y) {
  const uint m = get_group_id(1);
  const size_t col = (size_t)get_group_id(0) * WG_FIN + get_local_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  const ushort r_b = rne_bf16(sums[(size_t)m * 2 * HIDDEN + col]);
  const ushort sh_b = rne_bf16(rf(sums[((size_t)m * 2 + 1) * HIDDEN + col]) * as_float(rr[R_SG]));
  y[(size_t)m * HIDDEN + col] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#endif  // !HC_TAIL

// q4_moe_finish_mail(route, part, peer_box, box, state, spin_limit, rank, y) - grid (HIDDEN / 256, M), WG 256: the
// three launches above and the crossing between them as one, bitwise. Each lane forms its column's routed sum and
// shared partial as q4_moe_finish_part does, stores both straight into the peer's box (tp_mail.h: fp32 [M][2][HIDDEN],
// no fence), waits for the peer's two in its own box, adds the two cards' as tp_sum does (card 0's first, from 0) and
// rounds as q4_moe_finish_sum does.
#define TP_MROWS 16   /* tp_wire.h's counters: unused here (tp_mail.h has no call numbers) */
#include "tp_wire.h"
#include "tp_mail.h"
// q4_moe_finish_mail's column: the card's two sums out, the peer's in, the roundings.
inline ushort q4_fin_mail_col(const __global uint* restrict rr, const __global float* restrict pm,
                              __global uint* peer_box, __global uint* box, __global uint* state, uint spin_limit,
                              uint rank, size_t at) {
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) sum = sum + pm[(size_t)k * HIDDEN] * as_float(rr[R_W + k]);
  const float sh = pm[(size_t)SHARED_SLOT * HIDDEN];
  mail_put(peer_box + at, sum);
  mail_put(peer_box + at + HIDDEN, sh);
  const float2 peer = mail_take2(box, at, at + HIDDEN, state, spin_limit, (uint)at);
  float r = 0.f, s = 0.f;
  if (rank == 0u) {
    r += sum;
    r += peer.x;
    s += sh;
    s += peer.y;
  } else {
    r += peer.x;
    r += sum;
    s += peer.y;
    s += sh;
  }
  const ushort r_b = rne_bf16(r);
  const ushort sh_b = rne_bf16(rf(s) * as_float(rr[R_SG]));
  return rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#if CPU_ROUTE
inline ushort q4_fin_mail_col_cpu(const __global uint* restrict rr, const __global float* restrict pm,
                                  const __global float* restrict cm, uint cmask, __global uint* peer_box,
                                  __global uint* box, __global uint* state, uint spin_limit, uint rank, size_t at) {
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
    const float pv = ((cmask >> k) & 1u) ? cm[(size_t)k * HIDDEN] : pm[(size_t)k * HIDDEN];
    sum = sum + pv * as_float(rr[R_W + k]);
  }
  const float sh = pm[(size_t)SHARED_SLOT * HIDDEN];
  mail_put(peer_box + at, sum);
  mail_put(peer_box + at + HIDDEN, sh);
  const float2 peer = mail_take2(box, at, at + HIDDEN, state, spin_limit, (uint)at);
  float r = 0.f, s = 0.f;
  if (rank == 0u) {
    r += sum;
    r += peer.x;
    s += sh;
    s += peer.y;
  } else {
    r += peer.x;
    r += sum;
    s += peer.y;
    s += sh;
  }
  const ushort r_b = rne_bf16(r);
  const ushort sh_b = rne_bf16(rf(s) * as_float(rr[R_SG]));
  return rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#endif
#if HC_TAIL
// _HCT: q4_moe_finish_mail(route, part, peer_box, box, state, spin_limit, rank, ctrl, H, inj, norm_w, xn), grid (1, M),
// WG 1024 - the crossing for every row, then the next gated residual's combine and norm (q4_hc_tail.h).
__attribute__((reqd_work_group_size(HCT_WG, 1, 1)))
__kernel void q4_moe_finish_mail(__global const uint* restrict route, __global const float* restrict part,
                                 __global uint* peer_box, __global uint* box, __global uint* state, uint spin_limit,
                                 uint rank, __global const uint* restrict ctrl, __global ushort* restrict H,
                                 __global const float* restrict inj, __global const float* restrict norm_w,
                                 __global ushort* restrict xn) {
  __local ushort yrow[HIDDEN];
  __local float red[HCT_WG];
  const uint m = get_group_id(1), lid = get_local_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  for (uint col = lid; col < HIDDEN; col += HCT_WG)
    yrow[col] = q4_fin_mail_col(rr, part + (size_t)m * SLOTS * HIDDEN + col, peer_box, box, state, spin_limit, rank,
                                (size_t)m * 2 * HIDDEN + col);
  barrier(CLK_LOCAL_MEM_FENCE);
  if (m < hct_rows(ctrl)) hc_tail(m, lid, yrow, red, H, inj, norm_w, xn);   // uniform
}
#else
__attribute__((reqd_work_group_size(WG_FIN, 1, 1)))
__kernel void q4_moe_finish_mail(__global const uint* restrict route, __global const float* restrict part,
                                 __global uint* peer_box, __global uint* box, __global uint* state, uint spin_limit,
                                 uint rank, __global ushort* restrict y FIN_CPU_ARGS) {
  const uint m = get_group_id(1);
  const size_t col = (size_t)get_group_id(0) * WG_FIN + get_local_id(0);
#if CPU_ROUTE
  const size_t off = (size_t)m * SLOTS * HIDDEN + col;
  y[(size_t)m * HIDDEN + col] =
      q4_fin_mail_col_cpu(route + (size_t)m * RW, part + off, cpu_y + off, plan[PL_MASK + m], peer_box, box, state,
                          spin_limit, rank, (size_t)m * 2 * HIDDEN + col);
#else
  y[(size_t)m * HIDDEN + col] = q4_fin_mail_col(route + (size_t)m * RW, part + (size_t)m * SLOTS * HIDDEN + col,
                                                peer_box, box, state, spin_limit, rank, (size_t)m * 2 * HIDDEN + col);
#endif
}
#endif
#endif  // MOE_TP_FIN
#endif  // UNION_PLAN
