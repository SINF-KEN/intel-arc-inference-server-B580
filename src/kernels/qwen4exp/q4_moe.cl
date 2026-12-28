// q4_moe.cl - Qwen3.8-Flash-Next's MoE block at 512 experts / top-10 / 640 - the
// router's softmax route and the 11-slot block (10 routed + the shared expert). Two families, each compiled only
// when its defines are given (kol_moe.cl's arrangement; moe.cl's semantics - Qwen3.5-MoE's softmax router - at
// widths moe.cl refuses: TOP_K <= 8, EXPERTS <= 256):
//
//   q4_route(logits, route)                        ROUTE_E   grid (1, M),                  WG 256 (2 experts a lane)
//   q4_moe_gate_up(route, x, w_gu, w_sh_gu, h)     MOE_E     grid (11 x NT_UP / 4, M),     WG 64 x UP_KS
//   q4_moe_down(route, h, w_dn, w_sh_dn, y)        MOE_E     grid (HIDDEN / 16, M),        WG 16 x 11 x DN_KS
//
// **The router** (M:961-970, Qwen4ExpTextTopKRouter; the router GEMV's fp32 row [528]: rows 0..511 the router,
// 512 the shared expert's gate, 513..527 zero): l = rne(logit) (F.linear's bf16 output); p = softmax(l) in fp32 -
// mx exact, ex = exp_torch(l - mx), the sum a pairwise tree over the 512 (stride 256 .. 1), p = ex / sum; the top 10
// by RANK = #{j : p_j > p_e or (p_j == p_e and j < e)} - EXACT ties to the lower id (torch's topk does not
// prefer the lower index: finding; those rows are undetermined for the routing gate); renormalised in fp32
// (s10 = sum_{k < 10} p_k, rank order) and rounded: w_k = rne(p_k / s10); the shared gate sg = rne(sigmoid(l_512)).
// The route row (u32 words per (layer, row); host mirror kernels::qwen4exp::route):
//   [R_IDS + k]  the expert of rank k, k < 10 - RANK order: the combine's order (grouped_mm sums the 10 weighted
//                rows in the router's topk slot order)
//   [R_W + k]    w_k (fp32 bits of a bf16 value)    [R_SG] sg (fp32 bits, bf16 value)
//   [R_P10] / [R_P11]   p of rank 9 and of rank 10 (the first not taken): the near-tie diagnostic
// **The block** (integrations/moe.py grouped_mm_experts_forward + M:981-992; tests/kernels/qwen4exp_ref.h):
//   slot k < 10: expert ids[k]'s layout-1 blocks; slot 10: the shared expert - int4 layout-1 blocks (ours, _SH4)
//   or bf16 gemv_bf16 tiles (the MTP head's layer, _SHB: {2560, 1280} gate||up interleave16, {640, 2560})
//   h[m][slot][i] = rne(f32(rne(silu(f32(rne(sum gate))))) x f32(rne(sum up)))
//   y[m][n] = rne(f32(r_b) + f32(sh_b)):  r_b = rne(sum_k f32(rne(f32(rne(down_k)) x w_k))) in fp32, k ascending
//            (rank order, no fma: FP_CONTRACT OFF); sh_b = rne(f32(rne(down_10)) x sg)       NOT folded into H
//            (the next q4_hc_combine_norm folds it, x the block's inject weights)
//
// **The expert address** - the ONE place a routed expert's weights are found from its id:
// Q4_EXPERT_GU / Q4_EXPERT_DN below. tools/probe/mk_offload_kernel.py replaces exactly these two lines with an
// indirection table; the list and everything else here stay the same.
//
// **Portability**: sub-group block reads under cl_intel_subgroups, the plain loads they equal otherwise, every
// cross-lane step through SLM.
#pragma OPENCL FP_CONTRACT OFF

#ifndef M
#define M 1
#endif
#define SG 16
#define GROUP 64
#if defined(EXP_BITS) && EXP_BITS == 8
#define TILE_U32 264                /* int8 layout 1: 256 u32 of codes + 8 u32 of f16 scales */
#else
#define TILE_U32 136                /* layout 1: 128 u32 of nibbles + 8 u32 of f16 scales */
#endif
#define RW 32                       /* route row words (kernels::qwen4exp::route::kWords) */
#define R_IDS 0
#define R_W 16
#define R_SG 26
#define R_P10 27
#define R_P11 28

#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#define Q4_SG16 __attribute__((intel_reqd_sub_group_size(SG)))

#include "bf16.h"
inline float rf(float f) { return bf16f(rne_bf16(f)); }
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
inline float sigmoid_t(float x) { return 1.0f / (1.0f + exp_torch(-x)); }
inline float silu_t(float x) { return x / (1.0f + exp_torch(-x)); }

// ---------------------------------------------------------------------------------------------------------------
#ifdef ROUTE_E
#if !defined(ROUTE_K) || !defined(ROUTE_WG) || !defined(ROUTE_LN)
#error "q4_route: ROUTE_K, ROUTE_WG and ROUTE_LN must be defined"
#endif
// ROUTE_EPL experts a lane - 2 (every Flash-Next binary: the define unset), or 1 where two a
// lane leave fewer than TOP_K + 1 sub-groups for the threshold (256 experts top 8: 256 lanes, 16 sub-groups).
#ifndef ROUTE_EPL
#define ROUTE_EPL 2
#endif
#if ROUTE_K < 1 || ROUTE_K > 15 || ROUTE_E != ROUTE_EPL * ROUTE_WG || ROUTE_LN < ROUTE_E + 1 || (ROUTE_EPL != 1 && ROUTE_EPL != 2)
#error "q4_route: 1 <= TOP_K <= 15 (the route row's ids), one or two experts a lane, the row holds the shared gate"
#endif
// ROUTE_SG 1 (the prefill's q4_route_..._P<pitch> binaries only - moe.cl's ROUTE_SG at 512 experts / top 10;
// tests/kernels/qwen4exp_pf_glue_test.cc compares its every word with decode's binary, the form below): ONE SUB-GROUP
// a token, lane l holding experts 16 j + l (j < ROUTE_E / 16) - no SLM, no barrier, no candidate set. The max is
// exact in any order; the sum tree's strides ROUTE_E / 2 .. 16 are the register pairs j, j + stride / 16 and 8 .. 1
// are shuffles - the same additions in the same order; the slots are taken one at a time, each the best untaken
// expert by (p descending, id ascending), which is the RANK order below.
#ifndef ROUTE_SG
#define ROUTE_SG 0
#endif
#if ROUTE_SG
#if ROUTE_E % SG != 0 || ROUTE_E / SG > 32 || ROUTE_K > 10
#error "q4_route ROUTE_SG: whole sub-groups of experts, 32 a lane at most (one u32 of taken bits), top 10 (the row's words)"
#endif
#define RPL (ROUTE_E / SG)
#define RSLOTS (ROUTE_K + 1)
__attribute__((reqd_work_group_size(SG, 1, 1))) Q4_SG16
__kernel void q4_route(__global const float* restrict logits, __global uint* restrict route) {
  const uint m = get_group_id(1);
  const uint lane = get_sub_group_local_id();
  const __global float* restrict lr = logits + (size_t)m * ROUTE_LN;
  float ex[RPL], red[RPL];
#pragma unroll
  for (uint j = 0; j < RPL; ++j) ex[j] = rf(lr[SG * j + lane]);
  float mx = ex[0];
#pragma unroll
  for (uint j = 1; j < RPL; ++j) mx = fmax(mx, ex[j]);
#pragma unroll
  for (uint st = SG / 2; st > 0; st >>= 1) mx = fmax(mx, intel_sub_group_shuffle_xor(mx, st));
#pragma unroll
  for (uint j = 0; j < RPL; ++j) red[j] = ex[j] = exp_torch(ex[j] - mx);
#pragma unroll
  for (uint js = RPL / 2; js > 0; js >>= 1)
#pragma unroll
    for (uint j = 0; j < js; ++j) red[j] += red[j + js];
  float s = red[0];
#pragma unroll
  for (uint st = SG / 2; st > 0; st >>= 1) s = s + intel_sub_group_shuffle(s, (lane + st) & (SG - 1));
  const float sum = sub_group_broadcast(s, 0);
#pragma unroll
  for (uint j = 0; j < RPL; ++j) ex[j] = ex[j] / sum;   // p

  uint taken = 0u;   // bit j: expert SG j + lane is in a slot
  uint top_id[RSLOTS];
  float top_p[RSLOTS];
#pragma unroll
  for (uint k = 0; k < RSLOTS; ++k) {
    float bp = -1.0f;   // below every p; a NaN p is never taken (the slot keeps the form below's default: id k, p 0)
    uint be = k;
#pragma unroll
    for (uint j = 0; j < RPL; ++j)
      if (!((taken >> j) & 1u) && ex[j] > bp) {   // strict: the lower j (the lower id) keeps a tie
        bp = ex[j];
        be = SG * j + lane;
      }
#pragma unroll
    for (uint st = SG / 2; st > 0; st >>= 1) {
      const float op = intel_sub_group_shuffle_xor(bp, st);
      const uint oe = intel_sub_group_shuffle_xor(be, st);
      if (op > bp || (op == bp && oe < be)) {
        bp = op;
        be = oe;
      }
    }
    top_id[k] = be;
    top_p[k] = bp < 0.0f ? 0.0f : bp;
    if (bp >= 0.0f && be % SG == lane) taken |= 1u << (be / SG);
  }
  float s10 = 0.0f;
#pragma unroll
  for (uint k = 0; k < ROUTE_K; ++k) s10 += top_p[k];
  // lane l writes words l and l + 16 of the row (every other word zero, as the form below)
  uint lo = 0u, hi = 0u;
#pragma unroll
  for (uint k = 0; k < ROUTE_K; ++k) {
    if (lane == R_IDS + k) lo = top_id[k];
    if (lane + 16u == R_W + k) hi = as_uint(rf(top_p[k] / s10));
  }
  if (lane + 16u == R_SG) hi = as_uint(rf(sigmoid_t(rf(lr[ROUTE_E]))));
  if (lane + 16u == R_P10) hi = as_uint(top_p[ROUTE_K - 1]);
  if (lane + 16u == R_P11) hi = as_uint(top_p[ROUTE_K]);
  __global uint* restrict r = route + (size_t)m * RW;
  r[lane] = lo;
  r[lane + 16u] = hi;
}
#else
#define ROUTE_NG (ROUTE_WG / SG)   // sub-groups, each the max of its 32 experts
#if ROUTE_NG < ROUTE_K + 1
#error "q4_route: the threshold needs at least TOP_K + 1 sub-group maxima"
#endif
// The ranking runs over the candidates only: T = the (TOP_K + 1)-th largest of the sub-groups' maxima, so at least
// TOP_K + 1 experts have p >= T and every expert of rank <= TOP_K is among those with p >= T; the rest have p < T,
// below every candidate, so a candidate's RANK over the candidates is its RANK over all 512 (the ids and p unchanged).
// ROUTE_HANDOFF (_HO: the layers whose host-RAM experts the CPU computes, qwen4exp_cpu_experts.h): the hand-off's
// host copies written here - the row's route words into route_host as into route, and x's row (ROUTE_HID bf16) into
// x_host - in place of two list copies after the launch.
#ifndef ROUTE_HANDOFF
#define ROUTE_HANDOFF 0
#endif
__attribute__((reqd_work_group_size(ROUTE_WG, 1, 1))) Q4_SG16
__kernel void q4_route(__global const float* restrict logits, __global uint* restrict route
#if ROUTE_HANDOFF
                       , __global const uint* restrict x, __global uint* restrict x_host,
                       __global uint* restrict route_host
#endif
                       ) {
  const uint m = get_group_id(1);
  const uint lane = get_local_id(0);
#if ROUTE_HANDOFF
  for (uint i = lane; i < ROUTE_HID / 2; i += ROUTE_WG) x_host[(size_t)m * (ROUTE_HID / 2) + i] = x[(size_t)m * (ROUTE_HID / 2) + i];
#endif
  __local float sl[ROUTE_E];     // the bf16-rounded logits, then the probabilities
  __local float red[ROUTE_E];    // the max, then the softmax sum tree
  __local uint top_id[ROUTE_K + 1];
  __local float top_p[ROUTE_K + 1];
  __local float gmax[ROUTE_NG];  // each sub-group's largest p
  __local float thr;             // T (INFINITY: no candidate, NaN rows)
  __local uint n_cand;
  __local uint cand[ROUTE_E];    // the experts with p >= T, in any order
  const __global float* restrict lr = logits + (size_t)m * ROUTE_LN;
  for (uint q = 0; q < ROUTE_EPL; ++q) {
    const uint e = lane + q * ROUTE_WG;
    sl[e] = rf(lr[e]);
    red[e] = sl[e];
  }
  if (lane <= ROUTE_K) {   // a defined row even if NaNs break the ranking
    top_id[lane] = lane;
    top_p[lane] = 0.0f;
  }
  if (lane == 0) {
    thr = INFINITY;
    n_cand = 0u;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = ROUTE_E / 2; stride > 0; stride >>= 1) {   // the max: exact in any order
    for (uint e = lane; e < stride; e += ROUTE_WG) red[e] = fmax(red[e], red[e + stride]);
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float mx = red[0];
  barrier(CLK_LOCAL_MEM_FENCE);
  float ex[ROUTE_EPL];
  for (uint q = 0; q < ROUTE_EPL; ++q) {
    const uint e = lane + q * ROUTE_WG;
    ex[q] = exp_torch(sl[e] - mx);
    red[e] = ex[q];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = ROUTE_E / 2; stride > 0; stride >>= 1) {   // the sum: the pairwise tree, stride 256 .. 1
    for (uint e = lane; e < stride; e += ROUTE_WG) red[e] += red[e + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float sum = red[0];
  float p[ROUTE_EPL];
  for (uint q = 0; q < ROUTE_EPL; ++q) {
    p[q] = ex[q] / sum;
    sl[lane + q * ROUTE_WG] = p[q];
  }
#if ROUTE_EPL == 2
  const float gm = sub_group_reduce_max(fmax(p[0], p[1]));   // exact in any order
#else
  const float gm = sub_group_reduce_max(p[0]);
#endif
  if (lane % SG == 0) gmax[lane / SG] = gm;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane < ROUTE_NG) {   // T: the maximum of RANK TOP_K among the ROUTE_NG maxima
    const float g = gmax[lane];
    uint rank = 0;
    for (uint j = 0; j < ROUTE_NG; ++j) rank += (gmax[j] > g || (gmax[j] == g && j < lane)) ? 1u : 0u;
    if (rank == ROUTE_K) thr = g;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float t = thr;
  for (uint q = 0; q < ROUTE_EPL; ++q)
    if (p[q] >= t) cand[atomic_inc(&n_cand)] = lane + q * ROUTE_WG;
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint nc = n_cand;
  for (uint i = lane; i < nc; i += ROUTE_WG) {
    const uint e = cand[i];
    const float pe = sl[e];
    uint rank = 0;
    for (uint jj = 0; jj < nc; ++jj) {
      const uint j = cand[jj];
      const float pj = sl[j];
      rank += (pj > pe || (pj == pe && j < e)) ? 1u : 0u;
    }
    if (rank <= ROUTE_K) {
      top_id[rank] = e;
      top_p[rank] = pe;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lane == 0) {
    __global uint* restrict r = route + (size_t)m * RW;
    float s10 = 0.0f;
    for (uint k = 0; k < ROUTE_K; ++k) s10 += top_p[k];
    for (uint k = 0; k < RW; ++k) r[k] = 0u;
    for (uint k = 0; k < ROUTE_K; ++k) {
      r[R_IDS + k] = top_id[k];
      r[R_W + k] = as_uint(rf(top_p[k] / s10));
    }
    r[R_SG] = as_uint(rf(sigmoid_t(rf(lr[ROUTE_E]))));
    r[R_P10] = as_uint(top_p[ROUTE_K - 1]);
    r[R_P11] = as_uint(top_p[ROUTE_K]);
#if ROUTE_HANDOFF
    for (uint k = 0; k < RW; ++k) route_host[(size_t)m * RW + k] = r[k];
#endif
  }
}
#endif  // ROUTE_SG
#endif  // ROUTE_E

// ---------------------------------------------------------------------------------------------------------------
#ifdef MOE_E
#if !defined(MOE_K) || !defined(HIDDEN) || !defined(INTER) || !defined(UP_KS) || !defined(DN_KS) || !defined(SHARED_BF16)
#error "q4_moe: MOE_K, HIDDEN, INTER, UP_KS, DN_KS and SHARED_BF16 must be defined"
#endif
#if MOE_K < 1 || MOE_K > 15
#error "q4_moe: MOE_K is 1..15 (the route row's ids)"
#endif
#define SLOTS (MOE_K + 1)
#define SHARED_SLOT MOE_K
#define G_UP (HIDDEN / GROUP)
#define NT_UP (2 * INTER / SG)
#define G_DN (INTER / GROUP)
#define NT_DN (HIDDEN / SG)
// EXP_BITS 3 (the `_X3` binaries, Flash-Next's int3 routed experts): the routed blocks are int3 tiles (TILE3_U32,
// loader/qwen4exp_layout.h); the shared expert stays int4. EXP_ROT 1 with it: the routed slots read x_rot (x times the
// block-diagonal Hadamard-128, q4_exp_rot.cl) - the shared slot x - and the down reads h whose routed slots
// q4_exp_rot.cl rotated in place. Every other binary leaves both unset.
#ifndef EXP_BITS
#define EXP_BITS 4
#endif
#ifndef EXP_ROT
#define EXP_ROT 0
#endif
// EXP_BITS 8 (the `_X8` binaries, the W8A16 export): every expert's tiles, the shared one's too, are int8 (TILE_U32
// 264: word j of the lane's column holds k 4j .. 4j + 3, code + 128 in byte k % 4, the f16 scales at word 256) and
// tile_dot is dot4 a word in k order. No rotation, no CPU route.
#if EXP_BITS != 4 && EXP_BITS != 3 && EXP_BITS != 8
#error "q4_moe: EXP_BITS 4, 3 or 8"
#endif
#if EXP_BITS == 8 && EXP_ROT
#error "q4_moe EXP_BITS 8: the int8 experts are stored unrotated"
#endif
#if EXP_BITS == 3
#if !EXP_ROT
#error "q4_moe EXP_BITS 3: the int3 experts are stored rotated (EXP_ROT 1)"
#endif
#include "q4_exp3.h"
#define UP_BLK_U32 ((size_t)NT_UP * G_UP * TILE3_U32)
#define DN_BLK_U32 ((size_t)NT_DN * G_DN * TILE3_U32)
#else
#define UP_BLK_U32 ((size_t)NT_UP * G_UP * TILE_U32)
#define DN_BLK_U32 ((size_t)NT_DN * G_DN * TILE_U32)
#endif
#define WG_UP (4 * SG * UP_KS)
#define WG_DN (SG * SLOTS * DN_KS)
#define O_UP (HIDDEN / 8)          /* the bf16 shared gate||up tiles' k-octets */
#define O_DN (INTER / 8)
#if HIDDEN % GROUP != 0 || INTER % 32 != 0 || INTER % GROUP != 0 || HIDDEN % SG != 0
#error "q4_moe: HIDDEN and INTER must be whole k-groups, INTER whole 32-column gate||up pairs"
#endif
#if (UP_KS & (UP_KS - 1)) != 0 || G_UP % UP_KS != 0
#error "q4_moe: UP_KS must be a power of two dividing HIDDEN / 64"
#endif
#if (DN_KS & (DN_KS - 1)) != 0 || G_DN % DN_KS != 0
#error "q4_moe: DN_KS must be a power of two dividing INTER / 64"
#endif

// ---- the expert address: the two lines an indirection table replaces -----------------------
// Q4_EXPERT_TABLE (the _TBL binaries): `base` is the layer's table row - u64 addresses, gate||up
// blocks at row[0..511], down blocks at row[512..1023] (the down launch binds row + 512) - each in VRAM or in pinned
// host memory; every existing binary leaves it unset.
#if Q4_EXPERT_TABLE
#define Q4_EXPERT_GU(base, id) ((__global const uint*)(intptr_t)((__global const ulong*)(base))[(id)])
#define Q4_EXPERT_DN(base, id) ((__global const uint*)(intptr_t)((__global const ulong*)(base))[(id)])
#else
#define Q4_EXPERT_GU(base, id) ((base) + (size_t)(id) * UP_BLK_U32)
#define Q4_EXPERT_DN(base, id) ((base) + (size_t)(id) * DN_BLK_U32)
#endif
// --------------------------------------------------------------------------------------------------------------

// CPU_ROUTE (_TBL at M 1 only; runtime/qwen4exp/qwen4exp_cpu_experts.h): the host-RAM experts the
// CPU computes. An expert is in host RAM when its gate||up table address lies in the layer's mirror [mlo, mlo + msz);
// in slot order (the union's first-occurrence order at M 1) the first dec[n] of the n such experts go to the CPU, the
// host thread deciding the same from the same table and route. Both gate||up and down skip those slots so the CPU
// overlaps both GPU phases; the list waits on `done` after down, and q4_moe_finish (or q4_moe_finish_mail under tp)
// combines the GPU partials with the CPU's fp32 down sums from cpu_y [M][SLOTS][HIDDEN] - bitwise GPU-only.
#if CPU_ROUTE
#if !Q4_EXPERT_TABLE || M != 1
#error "q4_moe CPU_ROUTE: the table form at M 1 (q4_moe_union.cl takes M >= 2)"
#endif
#if EXP_BITS != 4
#error "q4_moe CPU_ROUTE: the CPU computes int4 experts only"
#endif
#define CPU_ARGS , ulong mlo, ulong msz, __global const uint* restrict dec
inline bool q4_on_host(__global const uint* restrict w_gu, uint e, ulong mlo, ulong msz) {
  return (ulong)(intptr_t)Q4_EXPERT_GU(w_gu, e) - mlo < msz;
}
// Whether routed slot `slot` of route row rr is a CPU slot.
inline bool q4_cpu_slot(__global const uint* restrict rr, __global const uint* restrict w_gu, uint slot, ulong mlo,
                        ulong msz, __global const uint* restrict dec) {
  uint n = 0, idx = 0;
  bool mine = false;
  for (uint k = 0; k < MOE_K; ++k) {
    const bool h = q4_on_host(w_gu, min(rr[R_IDS + k], (uint)(MOE_E - 1)), mlo, msz);
    if (k == slot) {
      mine = h;
      idx = n;
    }
    n += h ? 1u : 0u;
  }
  return mine && idx < dec[n];
}
// Bitmask of routed slots [0..MOE_K) assigned to the CPU for route row rr.
inline uint q4_cpu_mask(__global const uint* restrict rr, __global const uint* restrict w_gu, ulong mlo, ulong msz,
                        __global const uint* restrict dec) {
  uint n = 0;
  uint hidx[MOE_K];
  uint hflag = 0u;
  for (uint k = 0; k < MOE_K; ++k) {
    const bool h = q4_on_host(w_gu, min(rr[R_IDS + k], (uint)(MOE_E - 1)), mlo, msz);
    hidx[k] = n;
    if (h) {
      hflag |= (1u << k);
      ++n;
    }
  }
  const uint lim = dec[n];
  uint mask = 0u;
  for (uint k = 0; k < MOE_K; ++k) {
    if (((hflag >> k) & 1u) && hidx[k] < lim) mask |= (1u << k);
  }
  return mask;
}
#else
#define CPU_ARGS
#endif

// moe.cl's dot8 / tile_dot, upgraded to subgroup-broadcast activation loads (16x fewer L1
// loads & bf16 conversions), exact fma (int4 * bf16 has <=12 significant bits, so fma(f, x, a)
// is bitwise identical to a += f * x), and software-pipelined double-buffered tile + scale loads.
inline float dot8_xb(uint word, float xc, uint l0) {
  const uint u = word ^ 0x88888888u;
  float a = 0.f;
  a = fma((float)(((int)(u << 28)) >> 28), sub_group_broadcast(xc, l0 + 0u), a);
  a = fma((float)(((int)(u << 24)) >> 28), sub_group_broadcast(xc, l0 + 1u), a);
  a = fma((float)(((int)(u << 20)) >> 28), sub_group_broadcast(xc, l0 + 2u), a);
  a = fma((float)(((int)(u << 16)) >> 28), sub_group_broadcast(xc, l0 + 3u), a);
  a = fma((float)(((int)(u << 12)) >> 28), sub_group_broadcast(xc, l0 + 4u), a);
  a = fma((float)(((int)(u <<  8)) >> 28), sub_group_broadcast(xc, l0 + 5u), a);
  a = fma((float)(((int)(u <<  4)) >> 28), sub_group_broadcast(xc, l0 + 6u), a);
  a = fma((float)(((int)(u      )) >> 28), sub_group_broadcast(xc, l0 + 7u), a);
  return a;
}
inline void load_tile8(const __global uint* restrict tile, uint lane, uint* wv) {
  (void)lane;
  const uint8 b = intel_sub_group_block_read8(tile);
  wv[0] = b.s0; wv[1] = b.s1; wv[2] = b.s2; wv[3] = b.s3;
  wv[4] = b.s4; wv[5] = b.s5; wv[6] = b.s6; wv[7] = b.s7;
}
#if EXP_BITS == 8
// 4 int8 codes of a word times 4 consecutive activations: signext8(q ^ 0x80) == q - 128 for every byte q, the products
// added in k order from 0 (gemv.cl's LAYOUT 4 dot4_i8).
inline float dot4_i8(uint word, ushort4 xv) {
  const uint u = word ^ 0x80808080u;
  float a = 0.f;
  a += (float)(((int)(u << 24)) >> 24) * bf16f(xv.s0);
  a += (float)(((int)(u << 16)) >> 24) * bf16f(xv.s1);
  a += (float)(((int)(u <<  8)) >> 24) * bf16f(xv.s2);
  a += (float)(((int)(u      )) >> 24) * bf16f(xv.s3);
  return a;
}
// tile_dot over int8 tiles: 16 words a k-group (two block reads), dot4_i8 each.
inline float tile_dot(const __global uint* restrict tile, const __global ushort* restrict xr,
                      uint g0, uint g1, uint lane) {
  float acc = 0.f;
  for (uint g = g0; g < g1; ++g, tile += TILE_U32) {
    const uint8 b0 = intel_sub_group_block_read8(tile), b1 = intel_sub_group_block_read8(tile + 128);
    const uint wv[16] = {b0.s0, b0.s1, b0.s2, b0.s3, b0.s4, b0.s5, b0.s6, b0.s7,
                         b1.s0, b1.s1, b1.s2, b1.s3, b1.s4, b1.s5, b1.s6, b1.s7};
    const float scale = vload_half(lane, (const __global half*)(tile + 256));
    float gacc = 0.f;
    for (uint j = 0; j < 16; ++j) gacc += dot4_i8(wv[j], vload4(0, xr + g * GROUP + j * 4));
    acc += gacc * scale;
  }
  return acc;
}
#else
inline float tile_dot(const __global uint* restrict tile, const __global ushort* restrict xr,
                      uint g0, uint g1, uint lane) {
  float acc = 0.f;
  if (g0 >= g1) return acc;
  uint wv_cur[8];
  load_tile8(tile, lane, wv_cur);
  float sc_cur = vload_half(lane, (const __global half*)(tile + 128));
  for (uint g = g0; g < g1; ++g, tile += TILE_U32) {
    uint wv[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) wv[i] = wv_cur[i];
    const float scale = sc_cur;
    if (g + 1 < g1) {
      load_tile8(tile + TILE_U32, lane, wv_cur);
      sc_cur = vload_half(lane, (const __global half*)(tile + TILE_U32 + 128));
    }
    const ushort4 x4 = intel_sub_group_block_read_us4(xr + g * GROUP);
    const float4 xf = (float4)(bf16f(x4.s0), bf16f(x4.s1), bf16f(x4.s2), bf16f(x4.s3));
    float gacc = 0.f;
    gacc += dot8_xb(wv[0], xf.s0, 0u);
    gacc += dot8_xb(wv[1], xf.s0, 8u);
    gacc += dot8_xb(wv[2], xf.s1, 0u);
    gacc += dot8_xb(wv[3], xf.s1, 8u);
    gacc += dot8_xb(wv[4], xf.s2, 0u);
    gacc += dot8_xb(wv[5], xf.s2, 8u);
    gacc += dot8_xb(wv[6], xf.s3, 0u);
    gacc += dot8_xb(wv[7], xf.s3, 8u);
    acc += gacc * scale;
  }
  return acc;
}
#endif
#if EXP_BITS == 3
// tile_dot over int3 tiles: the same nibble words (load_tile3), products and sums as tile_dot's.
inline float tile_dot3(const __global uint* restrict tile, const __global ushort* restrict xr,
                       uint g0, uint g1, uint lane) {
  float acc = 0.f;
  if (g0 >= g1) return acc;
  uint wv_cur[8];
  load_tile3(tile, wv_cur);
  float sc_cur = vload_half(lane, (const __global half*)(tile + TILE3_SCALES));
  for (uint g = g0; g < g1; ++g, tile += TILE3_U32) {
    uint wv[8];
#pragma unroll
    for (uint i = 0; i < 8; ++i) wv[i] = wv_cur[i];
    const float scale = sc_cur;
    if (g + 1 < g1) {
      load_tile3(tile + TILE3_U32, wv_cur);
      sc_cur = vload_half(lane, (const __global half*)(tile + TILE3_U32 + TILE3_SCALES));
    }
    const ushort4 x4 = intel_sub_group_block_read_us4(xr + g * GROUP);
    const float4 xf = (float4)(bf16f(x4.s0), bf16f(x4.s1), bf16f(x4.s2), bf16f(x4.s3));
    float gacc = 0.f;
    gacc += dot8_xb(wv[0], xf.s0, 0u);
    gacc += dot8_xb(wv[1], xf.s0, 8u);
    gacc += dot8_xb(wv[2], xf.s1, 0u);
    gacc += dot8_xb(wv[3], xf.s1, 8u);
    gacc += dot8_xb(wv[4], xf.s2, 0u);
    gacc += dot8_xb(wv[5], xf.s2, 8u);
    gacc += dot8_xb(wv[6], xf.s3, 0u);
    gacc += dot8_xb(wv[7], xf.s3, 8u);
    acc += gacc * scale;
  }
  return acc;
}
#endif
#if SHARED_BF16
// The bf16 shared slot: one gemv_bf16 tile column over k-octets [o0, o1) (kol_moe.cl's bf16_dot).
inline float bf16_dot(const __global ushort* restrict tile, const __global ushort* restrict xr,
                      uint o0, uint o1, uint lane) {
  float a = 0.f;
  for (uint o = o0; o < o1; ++o) {
    (void)lane;
    const ushort8 wv = intel_sub_group_block_read_us8(tile + (size_t)o * 128);
    const ushort8 xv = vload8(0, xr + o * 8);
    a += bf16f(wv.s0) * bf16f(xv.s0); a += bf16f(wv.s1) * bf16f(xv.s1);
    a += bf16f(wv.s2) * bf16f(xv.s2); a += bf16f(wv.s3) * bf16f(xv.s3);
    a += bf16f(wv.s4) * bf16f(xv.s4); a += bf16f(wv.s5) * bf16f(xv.s5);
    a += bf16f(wv.s6) * bf16f(xv.s6); a += bf16f(wv.s7) * bf16f(xv.s7);
  }
  return a;
}
#define SH_T __global const ushort*
#else
#define SH_T __global const uint*
#endif

// gate||up: work-group (slot, blk) owns n-tiles 4 blk .. 4 blk + 3 of its slot (intermediate columns [32 blk,
// 32 blk + 32)); sub-group (tile_idx, q): one 16-column tile, K slice q, merged by the pairwise tree.
__attribute__((reqd_work_group_size(WG_UP, 1, 1)))
Q4_SG16
#if EXP_ROT
#define XROT_ARG , __global const ushort* restrict x_rot
#else
#define XROT_ARG
#endif
__kernel void q4_moe_gate_up(__global const uint* restrict route, __global const ushort* restrict x,
                             __global const uint* restrict w, SH_T restrict w_sh, __global ushort* restrict h CPU_ARGS
                             XROT_ARG) {
  __local float red[4 * UP_KS][SG];
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint tile_idx = sg / UP_KS;
  const uint q = sg % UP_KS;
  const uint slot = get_group_id(0) / (NT_UP / 4);
  const uint blk = get_group_id(0) % (NT_UP / 4);
  const uint m = get_group_id(1);
  const uint n_tile = blk * 4 + tile_idx;
  const __global ushort* restrict xr = x + (size_t)m * HIDDEN;
#if CPU_ROUTE
  if (slot < MOE_K && q4_cpu_slot(route + (size_t)m * RW, w, slot, mlo, msz, dec)) return;   // the work-group's: uniform
#endif
  float acc;
  if (slot < MOE_K) {   // uniform across the work-group
    uint e = route[(size_t)m * RW + R_IDS + slot];
    e = min(e, (uint)(MOE_E - 1));   // never past the allocation, whatever the row holds
    const uint g0 = q * (G_UP / UP_KS);
#if EXP_BITS == 3
    const __global uint* restrict tile = Q4_EXPERT_GU(w, e) + ((size_t)n_tile * G_UP + g0) * TILE3_U32;
    acc = tile_dot3(tile, x_rot + (size_t)m * HIDDEN, g0, g0 + G_UP / UP_KS, lane);
#else
    const __global uint* restrict tile = Q4_EXPERT_GU(w, e) + ((size_t)n_tile * G_UP + g0) * TILE_U32;
    acc = tile_dot(tile, xr, g0, g0 + G_UP / UP_KS, lane);
#endif
  } else {
#if SHARED_BF16
    const uint o0 = q * (O_UP / UP_KS);
    acc = bf16_dot(w_sh + (size_t)n_tile * O_UP * 128, xr, o0, o0 + O_UP / UP_KS, lane);
#else
    const uint g0 = q * (G_UP / UP_KS);
    acc = tile_dot(w_sh + ((size_t)n_tile * G_UP + g0) * TILE_U32, xr, g0, g0 + G_UP / UP_KS, lane);
#endif
  }
  red[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = UP_KS / 2; stride > 0; stride >>= 1) {
    if (q < stride) red[sg][lane] += red[sg + stride][lane];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (q == 0 && (tile_idx & 1u) == 0) {
    const uint i = blk * 32 + (tile_idx / 2) * SG + lane;
    const ushort g_b = rne_bf16(red[sg][lane]);
    const ushort u_b = rne_bf16(red[sg + UP_KS][lane]);
    h[((size_t)m * SLOTS + slot) * INTER + i] = rne_bf16(rf(silu_t(bf16f(g_b))) * bf16f(u_b));
  }
}

// MOE_TP_PART (a tensor-parallel card's half of every expert, DN_KS 1, `_TP_L`): y is fp32 [SLOTS][M][HIDDEN],
// each slot's dot over the card's K half (card 0 groups 0..4, card 1 groups 5..9: one card's two DN_KS 2 partials,
// bit for bit), kept on the card; q4_moe_finish_mail crosses each card's combine of its own slots through the mailbox
// (tp_mail.h) - q4_moe_union.cl's wide-list arithmetic at every row count. Every other binary leaves it unset.
#if MOE_TP_PART
#define TP_MROWS 8   /* tp_wire.h's counters: unused here (tp_mail.h has no call numbers) */
#include "tp_wire.h"
#endif
#if MOE_TP_PART || CPU_ROUTE
#define Y_T __global float* restrict
#else
#define Y_T __global ushort* restrict
#endif
// down + the combine, one 16-column n-tile of the hidden row per work-group; sub-group (slot, q).
// Under CPU_ROUTE, CPU-assigned slots are skipped and non-CPU slots write fp32 partials so the GPU overlaps
// both gate||up and down with the CPU before q4_moe_finish / q4_moe_finish_mail merges cpu_y.
__attribute__((reqd_work_group_size(WG_DN, 1, 1)))
Q4_SG16
__kernel void q4_moe_down(__global const uint* restrict route, __global const ushort* restrict h,
                          __global const uint* restrict w, SH_T restrict w_sh, Y_T y
#if CPU_ROUTE
                          CPU_ARGS, __global const uint* restrict w_gu
#endif
                          ) {
  __local float red[SLOTS * DN_KS][SG];
  const uint lid = get_local_id(0);
  const uint lane = lid % SG;
  const uint sg = lid / SG;
  const uint slot = sg / DN_KS;
  const uint q = sg % DN_KS;
  const uint n_tile = get_group_id(0);
  const uint m = get_group_id(1);
  const __global uint* restrict rr = route + (size_t)m * RW;
  const __global ushort* restrict hr = h + ((size_t)m * SLOTS + slot) * INTER;
  float acc;
#if CPU_ROUTE
  const bool is_cpu = slot < MOE_K && q4_cpu_slot(rr, w_gu, slot, mlo, msz, dec);
  if (is_cpu) {   // uniform across the sub-group
    acc = 0.0f;
  } else
#endif
  if (slot < MOE_K) {   // uniform across the sub-group
    uint e = rr[R_IDS + slot];
    e = min(e, (uint)(MOE_E - 1));
    const uint g0 = q * (G_DN / DN_KS);
#if EXP_BITS == 3
    const __global uint* restrict tile = Q4_EXPERT_DN(w, e) + ((size_t)n_tile * G_DN + g0) * TILE3_U32;
    acc = tile_dot3(tile, hr, g0, g0 + G_DN / DN_KS, lane);
#else
    const __global uint* restrict tile = Q4_EXPERT_DN(w, e) + ((size_t)n_tile * G_DN + g0) * TILE_U32;
    acc = tile_dot(tile, hr, g0, g0 + G_DN / DN_KS, lane);
#endif
  } else {
#if SHARED_BF16
    const uint o0 = q * (O_DN / DN_KS);
    acc = bf16_dot(w_sh + (size_t)n_tile * O_DN * 128, hr, o0, o0 + O_DN / DN_KS, lane);
#else
    const uint g0 = q * (G_DN / DN_KS);
    acc = tile_dot(w_sh + ((size_t)n_tile * G_DN + g0) * TILE_U32, hr, g0, g0 + G_DN / DN_KS, lane);
#endif
  }
  red[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = DN_KS / 2; stride > 0; stride >>= 1) {
    if (q < stride) red[sg][lane] += red[sg + stride][lane];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
#if MOE_TP_PART
#if DN_KS != 1
#error "q4_moe MOE_TP_PART: DN_KS 1 (a card's 5 groups in one partial)"
#endif
#if CPU_ROUTE
  if (!is_cpu)
#endif
    y[((size_t)slot * M + m) * HIDDEN + n_tile * SG + lane] = red[sg][lane];
#elif CPU_ROUTE
  if (q == 0 && !is_cpu) y[(size_t)(m * SLOTS + slot) * HIDDEN + n_tile * SG + lane] = red[sg][lane];
#else
  if (sg == 0) {
    float sum = 0.0f;
    for (uint k = 0; k < MOE_K; ++k) {
      const float t = rf(rf(red[k * DN_KS][lane]) * as_float(rr[R_W + k]));
      sum = sum + t;
    }
    const ushort r_b = rne_bf16(sum);
    const ushort sh_b = rne_bf16(rf(red[SHARED_SLOT * DN_KS][lane]) * as_float(rr[R_SG]));
    y[(size_t)m * HIDDEN + n_tile * SG + lane] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
  }
#endif
}
#if CPU_ROUTE && !MOE_TP_PART
#if HIDDEN % 256 != 0
#error "q4_moe_finish: HIDDEN must be whole 256-column work-groups"
#endif
// Post-down combine under CPU_ROUTE (one card): merges GPU partials [M][SLOTS][HIDDEN] with cpu_y after ch.done.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void q4_moe_finish(__global const uint* restrict route, __global const float* restrict part,
                            __global ushort* restrict y, __global const uint* restrict w_gu, ulong mlo, ulong msz,
                            __global const uint* restrict dec, __global const float* restrict cpu_y) {
  __local uint s_cmask;
  const uint m = get_group_id(1);
  const size_t col = get_global_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
  if (get_local_id(0) == 0) s_cmask = q4_cpu_mask(rr, w_gu, mlo, msz, dec);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cmask = s_cmask;
  const size_t base = (size_t)m * SLOTS * HIDDEN + col;
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
    const float pv = ((cmask >> k) & 1u) ? cpu_y[base + (size_t)k * HIDDEN] : part[base + (size_t)k * HIDDEN];
    const float t = rf(rf(pv) * as_float(rr[R_W + k]));
    sum = sum + t;
  }
  const ushort r_b = rne_bf16(sum);
  const ushort sh_b = rne_bf16(rf(part[base + (size_t)SHARED_SLOT * HIDDEN]) * as_float(rr[R_SG]));
  y[(size_t)m * HIDDEN + col] = rne_bf16(bf16f(r_b) + bf16f(sh_b));
}
#endif
#if MOE_TP_PART
#if HIDDEN % 256 != 0
#error "q4_moe_finish_mail: HIDDEN must be whole 256-column work-groups (its grid is HIDDEN / 256)"
#endif
// q4_moe_finish_mail(route, slots, peer_box, box, state, spin_limit, rank, y [, w_gu, mlo, msz, dec, cpu_y]) -
// grid (HIDDEN / 256, M), WG 256: q4_moe_union.cl's wide-list crossing over the down's slots fp32 [SLOTS][M][HIDDEN].
#include "tp_mail.h"
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void q4_moe_finish_mail(__global const uint* restrict route, __global const float* restrict slots,
                                 __global uint* peer_box, __global uint* box, __global uint* state, uint spin_limit,
                                 uint rank, __global ushort* restrict y
#if CPU_ROUTE
                                 , __global const uint* restrict w_gu, ulong mlo, ulong msz,
                                 __global const uint* restrict dec, __global const float* restrict cpu_y
#endif
                                 ) {
  const uint m = get_group_id(1);
  const size_t col = get_global_id(0);
  const __global uint* restrict rr = route + (size_t)m * RW;
#if CPU_ROUTE
  __local uint s_cmask;
  if (get_local_id(0) == 0) s_cmask = q4_cpu_mask(rr, w_gu, mlo, msz, dec);
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint cmask = s_cmask;
#endif
  float sum = 0.0f;
  for (uint k = 0; k < MOE_K; ++k) {
#if CPU_ROUTE
    const float pv = ((cmask >> k) & 1u) ? cpu_y[(size_t)(m * SLOTS + k) * HIDDEN + col]
                                         : slots[((size_t)k * M + m) * HIDDEN + col];
#else
    const float pv = slots[((size_t)k * M + m) * HIDDEN + col];
#endif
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
#endif  // MOE_E
