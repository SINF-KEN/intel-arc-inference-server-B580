// pf_gdn_scan.cl - `gdn_chunk` part C: the chunk-to-chunk sequential state
// scan. Three entry points share one file: the split-bf16 entry `pf_gdn_scan_dpas_split`, the walk's scan, which reads
// `A2` as the packed hi / lo words `pf_gdn_A2_hilo` writes; `pf_gdn_scan_dpas_split_staged`, which splits `A2` itself
// from `pf_gdn_A2`'s fp32 tile (the bitwise tests' reference); and `pf_gdn_scan`, the fp32 vector kernel (compiled,
// unbound).
// It is the only kernel in the GDN family that touches `gdn_state`.
//
// DPAS takes bf16 operands, and the quantities this kernel contracts are the fp32 recurrent state and the
// intermediates built from it. The split entry carries `S`, `D` and `A2` as bf16 hi/lo pairs (`hi = rne(x)`,
// `lo = rne(x - hi)`) so the DPAS operands retain the residual; one bf16 rounding of any of the three moves the state
// off the fp32 kernel's far enough to flip tokens. `vn` in the `A2*vn` term is the one single-bf16 operand (entry (3)).
//
// ---------------------------------------------------------------------------
// The tile mapping of `pf_gdn_scan`
// ---------------------------------------------------------------------------
// The grid is (48 v-heads, 4 state-column chunks) = 192 work-groups of 256 = 16
// subgroups of 16 lanes. Work-group `(h, c)` owns state columns `[32c, 32c+32)`
// of head `h`, and work-item `(sgid, lane)` owns **16 fp32 of state in
// registers** - k-rows `8*sgid .. 8*sgid+7`, columns `32c+lane` and
// `32c+lane+16`. The state stays k-major, so the 128 v of a row are contiguous
// and a subgroup's 16 lanes read one 64 B line, exactly as decode does.
//
//   * the chunk-START `S` tile is staged **once per sub-chunk** into
//     `Ss[128][32]` fp32 (16 KB SLM), written straight out of the work-items'
//     own state registers - never re-read from global. It is constant through
//     stages 1-2, which both read the chunk-start state.
//   * every work-item gets an **output tile of 8**: 64 positions x 32 columns
//     = 2048 outputs / 256 lanes. Subgroup `sgid` owns positions
//     `i in [4*sgid, 4*sgid+4)`; lane `l` owns columns `l` and `l+16` - the
//     same two columns it already owns in registers.
//   * each of those 8 outputs is a **private ascending-k fp32 `fma`
//     accumulation over all 128 k**: no `red[]`, no tree.
//   * `A2` is read from global at a subgroup-uniform address rather than
//     staged: each of the 64 `A2` rows is read by exactly
//     one subgroup. SLM per work-group: 24.5 KB.
//   * three barriers per sub-chunk.
//
// Stage 3 is per-work-item with no barriers and
// keeps `S` in registers. `Ss` is a read-only copy of the chunk-start tile, so
// nothing is written back to it.
//
// ---------------------------------------------------------------------------
// The algebra, and the ONE reassociation relative to decode
// ---------------------------------------------------------------------------
// Per 64-chunk `t`, with `S` the state as it stands at the chunk's FIRST
// position (transcribed in tests/prefill/gdn_chunk_ref.h, which must be edited
// with this file):
//
//   vn[i][x] = f32(u[i][x]) - SUM_k f32(w[i][k]) * S[k][x]
//   o[i][x]  = ( SUM_k q[i][k] * S[k][x] ) * exp(gc[i]) + SUM_{j<=i} A2[i][j]*vn[j][x]
//   S[k][x] <- S[k][x] * exp(gl) + SUM_i k[i][k] * ( vn[i][x] * exp(gl - gc[i]) )
//
// **`o` reads the CHUNK-START `S`, not the updated one.** Computing `vn` and
// `o` before touching `S` is what removes FLA's `[C/64][48][128][128]` fp32 `h`
// buffer (100,663,296 B at C = 2048, derived) entirely - we never materialise a
// per-chunk state snapshot because the scan is fused.
//
// **The reassociation.** Decode interleaves the decay with the rank-1 update
// per position: `S *= exp(g_i)` then `S += kf_i (x) delta_i`, 64 times
// (gdn_step.cl:318-349). The chunk applies `exp(gl)` ONCE and then adds
// `SUM_i kf_i (x) (vn_i * exp(gl - gc_i))`. Algebraically identical; in fp32 it
// replaces 64 sequential multiplies by one, and `exp(gl - gc_i)` by a product
// of `exp(g_j)`. This is a named source of the state band that
// `tests/prefill/gdn_chunk_test.cc` records, and it is a far smaller term than
// Q1-Q4's four bf16 roundings in `pf_gdn_wu`.
//
// **The SECOND source**: both 128-term contractions above
// run as ONE ascending-k `fma` chain per output instead of
// `gdn_step.cl`'s 16-band tree. Algebraically identical, differently
// rounded. The token gate is the arbiter.
//
// **Nothing here rounds** (gdn_step.cl:317-356, P9) and `gdn_o` is written fp32
// (gdn_step.cl:368-370, P10) - `pf_gated_head`, `gdn_chunk`'s tenth launch,
// does that rounding. P6 (the q-scale in fp32, after the bf16 read) and P7
// (bf16 `k`) are decode's.
//
// SLM: Ss[128][32] (16 KB) + vn[64][32] (8 KB) + gcv[64] / expg[64] (512 B)
//      = 24.5 KB.

// Unset GDN_K_HEADS / GDN_V_HEADS these are
// Qwen3.8's; -DGDN_K_HEADS / -DGDN_V_HEADS give another
// model's (16 / 32), named `_GK<k>V<v>`.
#ifndef GDN_V_HEADS
#define HEADS 48
#define DIM 128
#define CONV_ROWS 10240
#define Q_OFF 0
#define K_OFF 2048
#define V_PER_K 3         /* repeat_interleave(., 48 / 16) */
#else
#ifndef GDN_K_HEADS
#error "pf_gdn_scan: GDN_V_HEADS needs GDN_K_HEADS"
#endif
#define HEADS GDN_V_HEADS
#define DIM 128
#define CONV_ROWS ((2 * GDN_K_HEADS + GDN_V_HEADS) * DIM)
#define Q_OFF 0
#define K_OFF (GDN_K_HEADS * DIM)
#define V_PER_K (GDN_V_HEADS / GDN_K_HEADS)
#if GDN_V_HEADS % GDN_K_HEADS != 0
#error "pf_gdn_scan: v-heads must be a multiple of k-heads"
#endif
#endif
#define CT 64             /* the FLA intra-chunk size (PrefillScratch::kGdnChunk) */
#define SG 16             /* SIMD16: 16 subgroups of 16 lanes */
#define BAND_K 8          /* k-rows per subgroup band: 128 / 16 */
// SCAN_V16 (the split entry's bound form only): 16 state columns a work-group, 8 sub-groups - twice the work-groups a
// chunk (a tensor-parallel card's 24 heads ran 96 on 32 Xe-cores). Stages 1-2 tile 16 columns x 64 positions (2 x 4
// tiles of 8 x 16); the update gives a sub-group 16 k-rows x 16 columns (two 8-row blocks against the same B). Every
// value keeps its DPAS chain (k order and partner unchanged), so it is bitwise the 32-column form.
#ifndef SCAN_V16
#define SCAN_V16 0
#endif
#if SCAN_V16
#define CHUNK_V 16
#define WG_SCAN 128
#else
#define CHUNK_V 32        /* state columns per work-group: 128 / 4 */
#define WG_SCAN 256
#endif
#define VPW 2             /* v columns per work-item: 32 / 16 */
#define PPW 4             /* positions per work-item in stages 1-2: 64 / 16 */
#define Q_SCALE 0.08838834764831845f   /* 1/sqrt(128), applied to q in fp32 */

/* The DPAS entries: the atom and the SLM row strides their fragments are read at. */
#define DM 8              /* the atom's M */
#define DK 16             /* the atom's K */
#define KBLKS (DIM / DK)  /* 8 k-blocks of 16 kdim */
#define PBLKS (CT / DK)   /* 4 position-blocks of 16 */
#if SCAN_V16
#define SB_LD 9           /* 16 columns: 18 ushorts, odd in uints */
#else
#define SB_LD 17          /* SbW / VNbW row stride in UINTS (34 ushorts): odd */
#endif
#define DT_LD 33          /* DtW row stride in UINTS (66 ushorts): odd */
#define A2_BLKS 10        /* the live (nt, kb) blocks of A2^T: kb <= nt */
/* `pf_gdn_A2_hilo`'s packed A2 per (sub-chunk, head), in uints - the hi words of the
   A2_BLKS blocks, then the lo words. pf_gdn_wy.cl and src/runtime/prefill/gdn_a2_pack.h say the same. */
#define A2HL_LO (A2_BLKS * SG * DM)       /* 1,280: the lo words' offset */
#define A2HL_WORDS (2 * A2HL_LO)          /* 2,560 uints = 10,240 B */

#include "bf16.h"

#if GDN_CVT
// The hardware fp32 -> bf16 convert (round to nearest even) in place of bf16.h's add-and-shift: one instruction
// instead of four; the same bf16 word for every finite value.
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)
#endif
#ifndef SCAN_PF
#define SCAN_PF 0
#endif
#ifndef SCAN_OBF16
#define SCAN_OBF16 0
#endif
#ifndef SCAN_DIAG
#define SCAN_DIAG 0
#endif
#ifndef SCAN_QS1
#define SCAN_QS1 0
#endif
#ifndef SCAN_FOLD
#define SCAN_FOLD 0
#endif
#if SCAN_FOLD && !SCAN_QS1
#error "pf_gdn_scan: SCAN_FOLD needs SCAN_QS1 (stage 2 must not read S's words)"
#endif
#if SCAN_V16 && (!SCAN_FOLD || SCAN_QS1 < 2 || SCAN_PF || SCAN_DIAG)
#error "pf_gdn_scan: SCAN_V16 is built for the bound form (SCAN_FOLD, SCAN_QS1 2) only"
#endif
// The two halves of a work-item's state tile, S0 / S1: 32 columns - k-rows 8 sg .. of columns lane and lane + 16;
// SCAN_V16 - k-rows 16 sg .. and 16 sg + 8 .. of column lane. KROW0 the first k-row, S1_ROW / S1_COL S1's offset.
#if SCAN_V16
#define KROW0(sg) ((sg) * 2 * DM)
#define S1_ROW DM
#define S1_COL 0
#else
#define KROW0(sg) ((sg) * DM)
#define S1_ROW 0
#define S1_COL SG
#endif
#if SCAN_PF
enum LSC_LDCC { LSC_LDCC_DEFAULT, LSC_LDCC_L1UC_L3UC, LSC_LDCC_L1UC_L3C, LSC_LDCC_L1C_L3UC, LSC_LDCC_L1C_L3C };
void __builtin_IB_lsc_prefetch_global_uint(const __global uint* base, int off, enum LSC_LDCC c);
#if SCAN_PF == 1
#define SCAN_PF_CC LSC_LDCC_L1C_L3C
#else
#define SCAN_PF_CC LSC_LDCC_L1UC_L3C
#endif
#endif

// ---------------------------------------------------------------------------
// (3) `pf_gdn_scan_dpas_split` - the split-BF16 scan.
//
// `S`, the update `D` and the intra-chunk `A2` each have
// independent hi/lo BF16 DPAS chains, while the master state and every chain
// combination remain fp32.  This is approximate arithmetic, not an
// fp32-equivalence implementation.
//
// **Why `A2` is split and `vn` is not.**  `A2*vn` is a DIRECT additive contributor to
// `o`, and `o` is what every later layer reads. One bf16 `A2` fails the golden gate;
// one bf16 `vn` changes neither the `gdn_state` cosine nor a token. So `A2` gets the limbs and `vn` keeps its single
// BF16.  `A2_hi*vn + A2_lo*vn` is exact
// in each product (bf16 x bf16 -> fp32) and the two chains are combined once,
// in fp32, after the last position block - the treatment `S` and `D` get.
//
// **`A2`'s limbs come from global, packed.**
// `pf_gdn_A2_hilo` writes `hi = rne(x)`, `lo = rne(x - hi)`, two bf16 per uint in the DPAS B-operand
// order (src/runtime/prefill/gdn_a2_pack.h is the layout), and
// stage 2 reads its B operands straight from that buffer: A2HL_WORDS uints per
// (sub-chunk, head), block `blk` of A2_BLKS at `blk * SG * DM`, lane `l`'s
// 8 words at `l * DM`, the lo words at +A2HL_LO.
// `pf_gdn_scan_dpas_split_staged` below stages the same words from the fp32 tile in SLM: bitwise
// (gdn_chunk_test case 7 compares the two).
//
// SLM: SbHi/SbLo 17,408 + VNb 4,352 + DtHi/DtLo 8,448 = 30,208 B.  DPAS per work-item per sub-chunk: 53.0 average
//      (16 + 21 + 16; stage 2's A2 chains are 2(nt+1), i.e. 2..8 by subgroup).
// ---------------------------------------------------------------------------
#if SCAN_FOLD
// S's hi / lo bf16 words into SLM (the loop's split, SCAN_FOLD's two call sites): lane (sg, lane) writes k-rows 8sg..
// of columns lane and lane + 16.
inline void split_s(const float8 S0, const float8 S1, __local ushort* restrict SbHi, __local ushort* restrict SbLo,
                    const uint sg, const uint lane) {
  float f0[DM], f1[DM];
  vstore8(S0, 0, f0);
  vstore8(S1, 0, f1);
  __local ushort* restrict dhi = SbHi + (size_t)KROW0(sg) * (2 * SB_LD) + lane;
  __local ushort* restrict dlo = SbLo + (size_t)KROW0(sg) * (2 * SB_LD) + lane;
  const size_t s1 = (size_t)S1_ROW * (2 * SB_LD) + S1_COL;
#pragma unroll
  for (uint m = 0; m < DM; ++m) {
    const ushort h0 = rne_bf16(f0[m]), h1 = rne_bf16(f1[m]);
    dhi[(size_t)m * (2 * SB_LD)] = h0;
    dhi[(size_t)m * (2 * SB_LD) + s1] = h1;
    dlo[(size_t)m * (2 * SB_LD)] = rne_bf16(f0[m] - bf16f(h0));
    dlo[(size_t)m * (2 * SB_LD) + s1] = rne_bf16(f1[m] - bf16f(h1));
  }
}
#endif

__attribute__((reqd_work_group_size(WG_SCAN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gdn_scan_dpas_split(__global const ushort* restrict xb,
                                     __global const ushort* restrict w,
                                     __global const ushort* restrict u,
                                     __global const uint* restrict A2hl,
                                     __global const float* restrict g_cum,
                                     __global float* restrict state,
                                     __global float* restrict gdn_o, uint c_count) {
  const uint h = get_group_id(0), c = get_group_id(1), lid = get_local_id(0);
  const uint sg = lid / SG, lane = lid % SG, kh = h / V_PER_K;
  const uint mt = sg >> 2, nt = sg & 3u, col0 = mt * DM, pos_l = nt * DK + lane;

  __local uint SbHiW[DIM * SB_LD], SbLoW[DIM * SB_LD];
  __local uint VNbW[CT * SB_LD];
  __local uint DtHiW[CHUNK_V * DT_LD], DtLoW[CHUNK_V * DT_LD];
  __local ushort* const SbHi = (__local ushort*)SbHiW;
  __local ushort* const SbLo = (__local ushort*)SbLoW;
  __local ushort* const DtHi = (__local ushort*)DtHiW;
  __local ushort* const DtLo = (__local ushort*)DtLoW;

  const size_t sbase =
      (size_t)h * DIM * DIM + (size_t)KROW0(sg) * DIM + c * CHUNK_V + lane;
  const size_t s1 = (size_t)S1_ROW * DIM + S1_COL;
  float8 S0, S1;
  {
    float f0[DM], f1[DM];
#pragma unroll
    for (uint m = 0; m < DM; ++m) {
      f0[m] = state[sbase + (size_t)m * DIM];
      f1[m] = state[sbase + (size_t)m * DIM + s1];
    }
    S0 = vload8(0, f0);
    S1 = vload8(0, f1);
  }

  const uint nch = (c_count + CT - 1) / CT;
  for (uint t = 0; t < nch; ++t) {
    const uint base_m = t * CT, L = min((uint)CT, c_count - base_m), ilast = L - 1;
    const uint posc = min(pos_l, ilast);
#if SCAN_PF
    // The next sub-chunk's global operands are fetched into the cache while this one runs: the walk is a chain
    // of sub-chunks whose loads otherwise each wait the full memory latency. No value read changes.
    if (t + 1 < nch) {
      const uint nb = base_m + CT, nl = min((uint)CT, c_count - nb), np = min(pos_l, nl - 1);
      __global const uint* wq = (__global const uint*)(w + ((size_t)(nb + np) * HEADS + h) * DIM);
      __global const uint* qq = (__global const uint*)(xb + (size_t)(nb + np) * CONV_ROWS + Q_OFF + kh * DIM);
#pragma unroll
      for (uint o = 0; o < DIM / 2; o += 16) {
        __builtin_IB_lsc_prefetch_global_uint(wq + o, 0, SCAN_PF_CC);
        __builtin_IB_lsc_prefetch_global_uint(qq + o, 0, SCAN_PF_CC);
      }
      __builtin_IB_lsc_prefetch_global_uint((__global const uint*)(
          u + ((size_t)(nb + np) * HEADS + h) * DIM + c * CHUNK_V + col0), 0, SCAN_PF_CC);
#pragma unroll
      for (uint kb = 0; kb < PBLKS; ++kb)
        __builtin_IB_lsc_prefetch_global_uint((__global const uint*)(
            xb + K_OFF + kh * DIM + sg * DM + (size_t)(nb + min(kb * DK + lane, nl - 1)) * CONV_ROWS), 0, SCAN_PF_CC);
      __global const uint* a2n = A2hl + (size_t)((t + 1) * HEADS + h) * A2HL_WORDS +
                                 (size_t)((nt * (nt + 1)) >> 1) * (SG * DM) + lane * DM;
      for (uint kb = 0; kb <= nt; ++kb) {
        __builtin_IB_lsc_prefetch_global_uint(a2n + kb * (SG * DM), 0, SCAN_PF_CC);
        __builtin_IB_lsc_prefetch_global_uint(a2n + A2HL_LO + kb * (SG * DM), 0, SCAN_PF_CC);
      }
    }
#endif

    // S is split only at the DPAS boundary.  S0/S1 remain the fp32 master.
#if SCAN_FOLD
    // Under SCAN_FOLD the split of S_t+1 runs at the end of step t (below), so only the first step splits here.
    if (t == 0) {
      split_s(S0, S1, SbHi, SbLo, sg, lane);
      barrier(CLK_LOCAL_MEM_FENCE);
    }
#else
    {
      float f0[DM], f1[DM];
      vstore8(S0, 0, f0);
      vstore8(S1, 0, f1);
      __local ushort* restrict dhi = SbHi + (size_t)(sg * DM) * (2 * SB_LD) + lane;
      __local ushort* restrict dlo = SbLo + (size_t)(sg * DM) * (2 * SB_LD) + lane;
#pragma unroll
      for (uint m = 0; m < DM; ++m) {
        const ushort h0 = rne_bf16(f0[m]), h1 = rne_bf16(f1[m]);
        dhi[(size_t)m * (2 * SB_LD)] = h0;
        dhi[(size_t)m * (2 * SB_LD) + SG] = h1;
        dlo[(size_t)m * (2 * SB_LD)] = rne_bf16(f0[m] - bf16f(h0));
        dlo[(size_t)m * (2 * SB_LD) + SG] = rne_bf16(f1[m] - bf16f(h1));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);
#endif

    const float gcp = g_cum[(size_t)(base_m + posc) * HEADS + h];
    const float gl = g_cum[(size_t)(base_m + ilast) * HEADS + h];

#if SCAN_QS1
    // Stage 2's q.S reads only this sub-chunk's S words, so it runs here beside w.S on the same A fragments: four
    // independent DPAS chains a thread instead of two, and the o stage after the barrier keeps only A2.vn. The same
    // products in the same k order, so the same words.
    float8 qhi = (float8)(0.0f), qlo = (float8)(0.0f);
#endif
    // 1. Two separate chains preserve S's BF16 residual until the fp32 sum.
    {
      float8 hi = (float8)(0.0f), lo = (float8)(0.0f);
      __global const uint* restrict wp =
          (__global const uint*)(w + ((size_t)(base_m + posc) * HEADS + h) * DIM);
#if SCAN_QS1
      __global const uint* restrict qp1 = (__global const uint*)(
          xb + (size_t)(base_m + posc) * CONV_ROWS + Q_OFF + kh * DIM);
      for (uint kb = 0; kb < KBLKS; ++kb) {
        const int8 b = as_int8(vload8(0, wp + kb * (DK / 2)));
        const int8 bq = as_int8(vload8(0, qp1 + kb * (DK / 2)));
        const short8 ah = as_short8(vload4(0, SbHiW + (kb * DK + lane) * SB_LD + mt * 4));
        const short8 al = as_short8(vload4(0, SbLoW + (kb * DK + lane) * SB_LD + mt * 4));
        hi = intel_sub_group_bf16_bf16_matrix_mad_k16(ah, b, hi);
        lo = intel_sub_group_bf16_bf16_matrix_mad_k16(al, b, lo);
        qhi = intel_sub_group_bf16_bf16_matrix_mad_k16(ah, bq, qhi);
        qlo = intel_sub_group_bf16_bf16_matrix_mad_k16(al, bq, qlo);
      }
#elif !(SCAN_DIAG & 4)   /* bit 4 drops w.S */
      for (uint kb = 0; kb < KBLKS; ++kb) {
        const int8 b = as_int8(vload8(0, wp + kb * (DK / 2)));
        hi = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbHiW + (kb * DK + lane) * SB_LD + mt * 4)), b, hi);
        lo = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbLoW + (kb * DK + lane) * SB_LD + mt * 4)), b, lo);
      }
#endif
      const uint4 uw = vload4(0, (__global const uint*)(
          u + ((size_t)(base_m + posc) * HEADS + h) * DIM + c * CHUNK_V + col0));
      ushort ua[DM], vb[DM];
      float hf[DM], lf[DM];
      vstore8(as_ushort8(uw), 0, ua);
      vstore8(hi, 0, hf);
      vstore8(lo, 0, lf);
      const bool live = pos_l < L;
      const float sc = exp(gl - gcp);
      __local ushort* restrict dthi = DtHi + (size_t)col0 * (2 * DT_LD) + pos_l;
      __local ushort* restrict dtlo = DtLo + (size_t)col0 * (2 * DT_LD) + pos_l;
#pragma unroll
      for (uint m = 0; m < DM; ++m) {
        const float vnv = live ? (bf16f(ua[m]) - (hf[m] + lf[m])) : 0.0f;
        const float d = vnv * sc;
        const ushort dh = rne_bf16(d);
        vb[m] = rne_bf16(vnv);  // controlled single-bf16 A2*vn operand
        dthi[(size_t)m * (2 * DT_LD)] = dh;
        dtlo[(size_t)m * (2 * DT_LD)] = rne_bf16(d - bf16f(dh));
      }
      vstore4(as_uint4(vload8(0, vb)), 0, VNbW + pos_l * SB_LD + mt * 4);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

#if SCAN_QS1 >= 2
#if !SCAN_OBF16
#error "pf_gdn_scan: SCAN_QS1=2 writes o as bf16 words (SCAN_OBF16)"
#endif
    // 2 + 3 in one loop: A2.vn's two chains step beside the state update's four, each chain in its own k order.
    {
      float8 o = (qhi + qlo) * (Q_SCALE * exp(gcp));
      float8 olo = (float8)(0.0f);
      const uint blk0 = (nt * (nt + 1)) >> 1;
      __global const uint* restrict a2t =
          A2hl + (size_t)(t * HEADS + h) * A2HL_WORDS + (size_t)blk0 * (SG * DM) + lane * DM;
      const float dl = exp(gl);
      float8 lo0 = (float8)(0.0f), lo1 = (float8)(0.0f);
      S0 *= dl;
      S1 *= dl;
      __global const ushort* restrict kp = xb + K_OFF + kh * DIM + KROW0(sg);
      for (uint kb = 0; kb < PBLKS; ++kb) {
        const uint p = min(kb * DK + lane, ilast);
        const short8 a = as_short8(vload4(0, (__global const uint*)(
            kp + (size_t)(base_m + p) * CONV_ROWS)));
        const int8 b0h = as_int8(vload8(0, DtHiW + (size_t)lane * DT_LD + kb * (DK / 2)));
        const int8 b0l = as_int8(vload8(0, DtLoW + (size_t)lane * DT_LD + kb * (DK / 2)));
#if SCAN_V16
        // the next 8 k-rows against the same column block
        const short8 a1 = as_short8(vload4(0, (__global const uint*)(
            kp + DM + (size_t)(base_m + p) * CONV_ROWS)));
        const int8 b1h = b0h, b1l = b0l;
#else
        const short8 a1 = a;
        const int8 b1h = as_int8(vload8(0, DtHiW + (size_t)(SG + lane) * DT_LD + kb * (DK / 2)));
        const int8 b1l = as_int8(vload8(0, DtLoW + (size_t)(SG + lane) * DT_LD + kb * (DK / 2)));
#endif
        S0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0h, S0);
        S1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1h, S1);
        lo0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0l, lo0);
        lo1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a1, b1l, lo1);
        if (kb <= nt) {
          const short8 av = as_short8(vload4(0, VNbW + (kb * DK + lane) * SB_LD + mt * 4));
          const int8 bh = as_int8(vload8(0, a2t + kb * (SG * DM)));
          const int8 bl = as_int8(vload8(0, a2t + A2HL_LO + kb * (SG * DM)));
          o = intel_sub_group_bf16_bf16_matrix_mad_k16(av, bh, o);
          olo = intel_sub_group_bf16_bf16_matrix_mad_k16(av, bl, olo);
        }
      }
      S0 += lo0;
      S1 += lo1;
      o += olo;
      if (pos_l < L) {
        float of[DM];
        ushort ob[DM];
        vstore8(o, 0, of);
#pragma unroll
        for (uint m = 0; m < DM; ++m) ob[m] = rne_bf16(of[m]);
        vstore8(vload8(0, ob), 0, (__global ushort*)gdn_o + ((size_t)(base_m + pos_l) * HEADS + h) * DIM +
                                      c * CHUNK_V + col0);
      }
    }
#else
#if !(SCAN_DIAG & 1)   /* DIAGNOSTIC (probe only): bit 1 drops the o stage */
    // 2. Q.S is a split pair, and so is A2 (the header says why); `vn` stays single
    //    BF16.
    {
#if SCAN_QS1
      float8 o = (qhi + qlo) * (Q_SCALE * exp(gcp));
#else
      float8 hi = (float8)(0.0f), lo = (float8)(0.0f);
      __global const uint* restrict qp = (__global const uint*)(
          xb + (size_t)(base_m + posc) * CONV_ROWS + Q_OFF + kh * DIM);
      for (uint kb = 0; kb < KBLKS; ++kb) {
        const int8 b = as_int8(vload8(0, qp + kb * (DK / 2)));
        hi = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbHiW + (kb * DK + lane) * SB_LD + mt * 4)), b, hi);
        lo = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbLoW + (kb * DK + lane) * SB_LD + mt * 4)), b, lo);
      }
      float8 o = (hi + lo) * (Q_SCALE * exp(gcp));
#endif
      // The high chain accumulates on top of the q.S term; the low chain starts
      // at zero so A2's residual is not swamped by it, and they meet once below.
      float8 olo = (float8)(0.0f);
      const uint blk0 = (nt * (nt + 1)) >> 1;
      __global const uint* restrict a2t =
          A2hl + (size_t)(t * HEADS + h) * A2HL_WORDS + (size_t)blk0 * (SG * DM) + lane * DM;
      for (uint kb = 0; kb <= nt; ++kb) {
        const short8 a = as_short8(vload4(0, VNbW + (kb * DK + lane) * SB_LD + mt * 4));
        const int8 bh = as_int8(vload8(0, a2t + kb * (SG * DM)));
        const int8 bl = as_int8(vload8(0, a2t + A2HL_LO + kb * (SG * DM)));
        o = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bh, o);
        olo = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bl, olo);
      }
      o += olo;
#if SCAN_OBF16
      // o leaves as the bf16 word pf_gated_head's first step rounds it to (o_b), half the bytes each way.
      if (pos_l < L) {
        float of[DM];
        ushort ob[DM];
        vstore8(o, 0, of);
#pragma unroll
        for (uint m = 0; m < DM; ++m) ob[m] = rne_bf16(of[m]);
        vstore8(vload8(0, ob), 0, (__global ushort*)gdn_o + ((size_t)(base_m + pos_l) * HEADS + h) * DIM +
                                      c * CHUNK_V + col0);
      }
#else
      if (pos_l < L)
        vstore8(o, 0, gdn_o + ((size_t)(base_m + pos_l) * HEADS + h) * DIM +
                            c * CHUNK_V + col0);
#endif
    }

#endif
#if !(SCAN_DIAG & 2)   /* bit 2 drops the state update */
    // 3. The high chain begins with decayed fp32 master state; the low chain
    // begins at zero.  Combine exactly once after all position blocks.
    {
      const float dl = exp(gl);
      float8 lo0 = (float8)(0.0f), lo1 = (float8)(0.0f);
      S0 *= dl;
      S1 *= dl;
      __global const ushort* restrict kp = xb + K_OFF + kh * DIM + sg * DM;
      for (uint kb = 0; kb < PBLKS; ++kb) {
        const uint p = min(kb * DK + lane, ilast);
        const short8 a = as_short8(vload4(0, (__global const uint*)(
            kp + (size_t)(base_m + p) * CONV_ROWS)));
        const int8 b0h = as_int8(vload8(0, DtHiW + (size_t)lane * DT_LD + kb * (DK / 2)));
        const int8 b1h = as_int8(vload8(0, DtHiW + (size_t)(SG + lane) * DT_LD + kb * (DK / 2)));
        const int8 b0l = as_int8(vload8(0, DtLoW + (size_t)lane * DT_LD + kb * (DK / 2)));
        const int8 b1l = as_int8(vload8(0, DtLoW + (size_t)(SG + lane) * DT_LD + kb * (DK / 2)));
        S0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0h, S0);
        S1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1h, S1);
        lo0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0l, lo0);
        lo1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1l, lo1);
      }
      S0 += lo0;
      S1 += lo1;
    }
#endif
#endif
#if SCAN_FOLD
    // Nothing reads S_t's words after the stage-1 barrier (q.S runs in stage 1), so S_t+1's split is written
    // now and the step's closing barrier is also the next step's split barrier: two barriers a step, not three.
    if (t + 1 < nch) split_s(S0, S1, SbHi, SbLo, sg, lane);
#endif
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  {
    float f0[DM], f1[DM];
    vstore8(S0, 0, f0);
    vstore8(S1, 0, f1);
#pragma unroll
    for (uint m = 0; m < DM; ++m) {
      state[sbase + (size_t)m * DIM] = f0[m];
      state[sbase + (size_t)m * DIM + s1] = f1[m];
    }
  }
}

#if !SCAN_V16   // the 32-column entries: the staged reference and the vector scan
// ---------------------------------------------------------------------------
// (3b) `pf_gdn_scan_dpas_split` EXACTLY as it stood before the packed-A2 change, kept as
//      the bitwise reference for `tests/prefill/gdn_chunk_test.cc` (case 7) and
//      `gdn_scan_split_test`, and launched by nothing else. It reads `A2` as
//      `pf_gdn_A2`'s fp32 tiles and splits them into hi / lo limbs in its own
//      SLM every sub-chunk (A2bHiW / A2bLoW, 10,240 B: 40,448 B a work-group,
//      3 resident per Xe-core, so the 192 work-groups ran in two waves).
// ---------------------------------------------------------------------------
__attribute__((reqd_work_group_size(WG_SCAN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gdn_scan_dpas_split_staged(__global const ushort* restrict xb,
                                            __global const ushort* restrict w,
                                            __global const ushort* restrict u,
                                            __global const float* restrict A2,
                                            __global const float* restrict g_cum,
                                            __global float* restrict state,
                                            __global float* restrict gdn_o, uint c_count) {
  const uint h = get_group_id(0), c = get_group_id(1), lid = get_local_id(0);
  const uint sg = lid / SG, lane = lid % SG, kh = h / V_PER_K;
  const uint mt = sg >> 2, nt = sg & 3u, col0 = mt * DM, pos_l = nt * DK + lane;

  __local uint SbHiW[DIM * SB_LD], SbLoW[DIM * SB_LD];
  __local uint VNbW[CT * SB_LD];
  __local uint DtHiW[CHUNK_V * DT_LD], DtLoW[CHUNK_V * DT_LD];
  __local uint A2bHiW[A2_BLKS * SG * DM], A2bLoW[A2_BLKS * SG * DM];
  __local ushort* const SbHi = (__local ushort*)SbHiW;
  __local ushort* const SbLo = (__local ushort*)SbLoW;
  __local ushort* const DtHi = (__local ushort*)DtHiW;
  __local ushort* const DtLo = (__local ushort*)DtLoW;

  const size_t sbase =
      (size_t)h * DIM * DIM + (size_t)(sg * DM) * DIM + c * CHUNK_V + lane;
  float8 S0, S1;
  {
    float f0[DM], f1[DM];
#pragma unroll
    for (uint m = 0; m < DM; ++m) {
      f0[m] = state[sbase + (size_t)m * DIM];
      f1[m] = state[sbase + (size_t)m * DIM + SG];
    }
    S0 = vload8(0, f0);
    S1 = vload8(0, f1);
  }

  const uint nch = (c_count + CT - 1) / CT;
  for (uint t = 0; t < nch; ++t) {
    const uint base_m = t * CT, L = min((uint)CT, c_count - base_m), ilast = L - 1;
    const uint posc = min(pos_l, ilast);

    // S is split only at the DPAS boundary.  S0/S1 remain the fp32 master.
    {
      float f0[DM], f1[DM];
      vstore8(S0, 0, f0);
      vstore8(S1, 0, f1);
      __local ushort* restrict dhi = SbHi + (size_t)(sg * DM) * (2 * SB_LD) + lane;
      __local ushort* restrict dlo = SbLo + (size_t)(sg * DM) * (2 * SB_LD) + lane;
#pragma unroll
      for (uint m = 0; m < DM; ++m) {
        const ushort h0 = rne_bf16(f0[m]), h1 = rne_bf16(f1[m]);
        dhi[(size_t)m * (2 * SB_LD)] = h0;
        dhi[(size_t)m * (2 * SB_LD) + SG] = h1;
        dlo[(size_t)m * (2 * SB_LD)] = rne_bf16(f0[m] - bf16f(h0));
        dlo[(size_t)m * (2 * SB_LD) + SG] = rne_bf16(f1[m] - bf16f(h1));
      }
    }
    {
      __global const float* restrict At = A2 + ((size_t)(t * HEADS + h) * CT) * CT;
      for (uint p = lid; p < A2_BLKS * SG * DM; p += WG_SCAN) {
        const uint blk = p / (SG * DM), rest = p - blk * (SG * DM);
        const uint ln = rest / DM, r = rest - ln * DM;
        const uint bnt = blk < 1 ? 0u : (blk < 3 ? 1u : (blk < 6 ? 2u : 3u));
        const uint bkb = blk - ((bnt * (bnt + 1)) >> 1);
        const float2 v = vload2(0, At + (size_t)(bnt * DK + ln) * CT + bkb * DK + 2 * r);
        const ushort h0 = rne_bf16(v.s0), h1 = rne_bf16(v.s1);
        A2bHiW[p] = ((uint)h1 << 16) | (uint)h0;
        A2bLoW[p] = ((uint)rne_bf16(v.s1 - bf16f(h1)) << 16) |
                    (uint)rne_bf16(v.s0 - bf16f(h0));
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    const float gcp = g_cum[(size_t)(base_m + posc) * HEADS + h];
    const float gl = g_cum[(size_t)(base_m + ilast) * HEADS + h];

    // 1. Two separate chains preserve S's BF16 residual until the fp32 sum.
    {
      float8 hi = (float8)(0.0f), lo = (float8)(0.0f);
      __global const uint* restrict wp =
          (__global const uint*)(w + ((size_t)(base_m + posc) * HEADS + h) * DIM);
      for (uint kb = 0; kb < KBLKS; ++kb) {
        const int8 b = as_int8(vload8(0, wp + kb * (DK / 2)));
        hi = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbHiW + (kb * DK + lane) * SB_LD + mt * 4)), b, hi);
        lo = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbLoW + (kb * DK + lane) * SB_LD + mt * 4)), b, lo);
      }
      const uint4 uw = vload4(0, (__global const uint*)(
          u + ((size_t)(base_m + posc) * HEADS + h) * DIM + c * CHUNK_V + col0));
      ushort ua[DM], vb[DM];
      float hf[DM], lf[DM];
      vstore8(as_ushort8(uw), 0, ua);
      vstore8(hi, 0, hf);
      vstore8(lo, 0, lf);
      const bool live = pos_l < L;
      const float sc = exp(gl - gcp);
      __local ushort* restrict dthi = DtHi + (size_t)col0 * (2 * DT_LD) + pos_l;
      __local ushort* restrict dtlo = DtLo + (size_t)col0 * (2 * DT_LD) + pos_l;
#pragma unroll
      for (uint m = 0; m < DM; ++m) {
        const float vnv = live ? (bf16f(ua[m]) - (hf[m] + lf[m])) : 0.0f;
        const float d = vnv * sc;
        const ushort dh = rne_bf16(d);
        vb[m] = rne_bf16(vnv);  // controlled single-bf16 A2*vn operand
        dthi[(size_t)m * (2 * DT_LD)] = dh;
        dtlo[(size_t)m * (2 * DT_LD)] = rne_bf16(d - bf16f(dh));
      }
      vstore4(as_uint4(vload8(0, vb)), 0, VNbW + pos_l * SB_LD + mt * 4);
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // 2. Q.S is a split pair, and so is A2 (the header says why); `vn` stays single
    //    BF16.
    {
      float8 hi = (float8)(0.0f), lo = (float8)(0.0f);
      __global const uint* restrict qp = (__global const uint*)(
          xb + (size_t)(base_m + posc) * CONV_ROWS + Q_OFF + kh * DIM);
      for (uint kb = 0; kb < KBLKS; ++kb) {
        const int8 b = as_int8(vload8(0, qp + kb * (DK / 2)));
        hi = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbHiW + (kb * DK + lane) * SB_LD + mt * 4)), b, hi);
        lo = intel_sub_group_bf16_bf16_matrix_mad_k16(
            as_short8(vload4(0, SbLoW + (kb * DK + lane) * SB_LD + mt * 4)), b, lo);
      }
      float8 o = (hi + lo) * (Q_SCALE * exp(gcp));
      // The high chain accumulates on top of the q.S term; the low chain starts
      // at zero so A2's residual is not swamped by it, and they meet once below.
      float8 olo = (float8)(0.0f);
      const uint blk0 = (nt * (nt + 1)) >> 1;
      for (uint kb = 0; kb <= nt; ++kb) {
        const short8 a = as_short8(vload4(0, VNbW + (kb * DK + lane) * SB_LD + mt * 4));
        const int8 bh = as_int8(vload8(0, A2bHiW + (blk0 + kb) * (SG * DM) + lane * DM));
        const int8 bl = as_int8(vload8(0, A2bLoW + (blk0 + kb) * (SG * DM) + lane * DM));
        o = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bh, o);
        olo = intel_sub_group_bf16_bf16_matrix_mad_k16(a, bl, olo);
      }
      o += olo;
      if (pos_l < L)
        vstore8(o, 0, gdn_o + ((size_t)(base_m + pos_l) * HEADS + h) * DIM +
                            c * CHUNK_V + col0);
    }

    // 3. The high chain begins with decayed fp32 master state; the low chain
    // begins at zero.  Combine exactly once after all position blocks.
    {
      const float dl = exp(gl);
      float8 lo0 = (float8)(0.0f), lo1 = (float8)(0.0f);
      S0 *= dl;
      S1 *= dl;
      __global const ushort* restrict kp = xb + K_OFF + kh * DIM + sg * DM;
      for (uint kb = 0; kb < PBLKS; ++kb) {
        const uint p = min(kb * DK + lane, ilast);
        const short8 a = as_short8(vload4(0, (__global const uint*)(
            kp + (size_t)(base_m + p) * CONV_ROWS)));
        const int8 b0h = as_int8(vload8(0, DtHiW + (size_t)lane * DT_LD + kb * (DK / 2)));
        const int8 b1h = as_int8(vload8(0, DtHiW + (size_t)(SG + lane) * DT_LD + kb * (DK / 2)));
        const int8 b0l = as_int8(vload8(0, DtLoW + (size_t)lane * DT_LD + kb * (DK / 2)));
        const int8 b1l = as_int8(vload8(0, DtLoW + (size_t)(SG + lane) * DT_LD + kb * (DK / 2)));
        S0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0h, S0);
        S1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1h, S1);
        lo0 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b0l, lo0);
        lo1 = intel_sub_group_bf16_bf16_matrix_mad_k16(a, b1l, lo1);
      }
      S0 += lo0;
      S1 += lo1;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  {
    float f0[DM], f1[DM];
    vstore8(S0, 0, f0);
    vstore8(S1, 0, f1);
#pragma unroll
    for (uint m = 0; m < DM; ++m) {
      state[sbase + (size_t)m * DIM] = f0[m];
      state[sbase + (size_t)m * DIM + SG] = f1[m];
    }
  }
}

__attribute__((reqd_work_group_size(WG_SCAN, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gdn_scan(__global const ushort* restrict xb,
                          __global const ushort* restrict w,
                          __global const ushort* restrict u,
                          __global const float* restrict A2,
                          __global const float* restrict g_cum,
                          __global float* restrict state,
                          __global float* restrict gdn_o, uint c_count) {
  const uint h = get_group_id(0);          // v-head
  const uint c = get_group_id(1);          // state-column chunk
  const uint lid = get_local_id(0);
  const uint sgid = lid / SG;              // owns k-rows [8*sgid, 8*sgid+8)
  const uint lane = lid % SG;              // owns columns 32c+lane and 32c+lane+16
  const uint kh = h / V_PER_K;             // repeat_interleave(., V_PER_K)
  const uint col0 = c * CHUNK_V + lane, col1 = col0 + SG;
  const uint i0 = sgid * PPW;              // this subgroup's four positions

  __local float Ss[DIM][CHUNK_V];          // the chunk-START state tile
  __local float vn[CT][CHUNK_V];
  __local float gcv[CT], expg[CT];

  // The work-item's 8x2 state tile into registers (gdn_step.cl:273-278).
  const size_t sbase = (size_t)h * DIM * DIM + (size_t)(sgid * BAND_K) * DIM + col0;
  float S[BAND_K][VPW];
  for (uint kk = 0; kk < BAND_K; ++kk) {
    S[kk][0] = state[sbase + (size_t)kk * DIM];
    S[kk][1] = state[sbase + (size_t)kk * DIM + SG];
  }

  const uint nch = (c_count + CT - 1) / CT;
  for (uint t = 0; t < nch; ++t) {
    const uint base_m = t * CT;
    const uint L = min((uint)CT, c_count - base_m);
    const uint ilast = L - 1;

    // --- stage the gate, and the chunk-START S tile into SLM ------------------
    if (lid < L) {
      const float g = g_cum[(size_t)(base_m + lid) * HEADS + h];
      gcv[lid] = g;
      expg[lid] = exp(g);
    }
#pragma unroll
    for (uint kk = 0; kk < BAND_K; ++kk) {
      Ss[sgid * BAND_K + kk][lane] = S[kk][0];
      Ss[sgid * BAND_K + kk][lane + SG] = S[kk][1];
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    const float gl = gcv[L - 1];

    // --- 1. vn[i][x] = f32(u[i][x]) - SUM_k f32(w[i][k]) * S[k][x] -----------
    // Four positions x two columns per work-item; ascending k, one fma chain
    // per output. The `min(., ilast)` clamp keeps the w reads of a short final
    // sub-chunk in bounds; those lanes' results are simply not stored.
    {
      __global const ushort* restrict wp[PPW];
      float a0[PPW], a1[PPW];
#pragma unroll
      for (uint p = 0; p < PPW; ++p) {
        wp[p] = w + ((size_t)(base_m + min(i0 + p, ilast)) * HEADS + h) * DIM;
        a0[p] = 0.0f;
        a1[p] = 0.0f;
      }
      for (uint k = 0; k < DIM; ++k) {          // ascending k over all 128
        const float s0 = Ss[k][lane], s1 = Ss[k][lane + SG];
#pragma unroll
        for (uint p = 0; p < PPW; ++p) {
          const float wv = bf16f(wp[p][k]);
          a0[p] = fma(s0, wv, a0[p]);
          a1[p] = fma(s1, wv, a1[p]);
        }
      }
#pragma unroll
      for (uint p = 0; p < PPW; ++p) {
        const uint i = i0 + p;
        if (i < L) {
          const size_t ub = ((size_t)(base_m + i) * HEADS + h) * DIM;
          vn[i][lane] = bf16f(u[ub + col0]) - a0[p];
          vn[i][lane + SG] = bf16f(u[ub + col1]) - a1[p];
        }
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // vn is now live for every position

    // --- 2. o[i][x], from the CHUNK-START S ----------------------------------
    {
      __global const float* restrict At = A2 + ((size_t)(t * HEADS + h) * CT) * CT;
      __global const ushort* restrict qp[PPW];
      float a0[PPW], a1[PPW];
#pragma unroll
      for (uint p = 0; p < PPW; ++p) {
        qp[p] = xb + (size_t)(base_m + min(i0 + p, ilast)) * CONV_ROWS + Q_OFF + kh * DIM;
        a0[p] = 0.0f;
        a1[p] = 0.0f;
      }
      for (uint k = 0; k < DIM; ++k) {          // ascending k over all 128
        const float s0 = Ss[k][lane], s1 = Ss[k][lane + SG];
#pragma unroll
        for (uint p = 0; p < PPW; ++p) {
          const float qv = bf16f(qp[p][k]) * Q_SCALE;   // P6
          a0[p] = fma(qv, s0, a0[p]);
          a1[p] = fma(qv, s1, a1[p]);
        }
      }
#pragma unroll
      for (uint p = 0; p < PPW; ++p) {
        const uint i = i0 + p;
        if (i < L) {
          float o0 = a0[p] * expg[i], o1 = a1[p] * expg[i];
          __global const float* restrict Ai = At + (size_t)i * CT;
          for (uint j = 0; j <= i; ++j) {              // j ascending, explicit fma
            const float a = Ai[j];
            o0 = fma(a, vn[j][lane], o0);
            o1 = fma(a, vn[j][lane + SG], o1);
          }
          __global float* restrict op =
              gdn_o + ((size_t)(base_m + i) * HEADS + h) * DIM + c * CHUNK_V;
          op[lane] = o0;                               // P10: fp32
          op[lane + SG] = o1;
        }
      }
    }

    // --- 3. the state update. THIS is the reassociation named in the header --
    // Unchanged from L1-core: already per-work-item, no barriers, S in
    // registers. `k[i][kk]` is subgroup-uniform and `vn[i][.]` is two SLM
    // reads per position for 16 fma.
    const float dl = exp(gl);
    for (uint kk = 0; kk < BAND_K; ++kk) {
      S[kk][0] *= dl;
      S[kk][1] *= dl;
    }
    for (uint i = 0; i < L; ++i) {                    // i ascending
      const float sc = exp(gl - gcv[i]);
      const float d0 = vn[i][lane] * sc, d1 = vn[i][lane + SG] * sc;
      const size_t kbase = (size_t)(base_m + i) * CONV_ROWS + K_OFF + kh * DIM;
      for (uint kk = 0; kk < BAND_K; ++kk) {          // kk ascending
        const float kfv = bf16f(xb[kbase + sgid * BAND_K + kk]);            // P7
        S[kk][0] = fma(kfv, d0, S[kk][0]);
        S[kk][1] = fma(kfv, d1, S[kk][1]);
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);   // the next chunk reuses Ss, gcv, expg, vn
  }

  // The tile goes back once, after every chunk of this call (gdn_step.cl:378-381).
  for (uint kk = 0; kk < BAND_K; ++kk) {
    state[sbase + (size_t)kk * DIM] = S[kk][0];
    state[sbase + (size_t)kk * DIM + SG] = S[kk][1];
  }
}
#endif  // !SCAN_V16
