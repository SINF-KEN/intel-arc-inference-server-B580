// pf_int8 - the int8 prefill linears. One source, built
// per family by a define:
//   PF_QUANT_HAD  (NBLK)       pf_quant_had    bf16 x -> int8 (x R_K), per-token scale
//   PF_REQUANT_ROT (LAYOUT)    pf_requant_rot  int4 g64 -> per-channel int8 of (W R_K)
//                              pf_colmax_rot   max |W R_K| per column (load-time scales)
//   PF_GEMM_I8   (SILU_EPI)    pf_gemm_i8      i8 x i8, scales in the epilogue only
//   PF_GEMM_I8_SKRED           pf_gemm_i8_skred  the plain epilogue on I8_SPLITK's int32 slices
// R_K = D_K blockdiag(H_1024) / 32 over K. D_K comes from
// runtime/prefill/int8_signs.h. PAD_K zero-extends TP down from K=8704 to 9216
// before rotating; weights still use their raw K for addressing. The quantiser holds block element 16 j + lane
// and the requant holds 64 lane + j; both run the canonical Sylvester FWHT on
// the natural index with ascending stages, so they rotate identically
// (pf_int8_test's cross case pins it).
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_split_work_group_barrier : enable

#define SG 16
#include "bf16.h"

#include "prefill/pf_had.h"   // PF_BFLY (FWHT_FMA) and pf_quant_had's rotation and quantisation

#ifdef PF_QUANT_HAD
#ifndef NBLK
#error "pf_quant_had: NBLK (= K / 1024) must be defined"
#endif
// One sub-group per 1024-block, NBLK sub-groups per token row. Lane l's value j
// is element 16 j + l of the block (sub-group block reads), then pf_had.h's
// rotation and quantisation.
// QUANT_F32 1: x is fp32 rows at pitch ldx floats (a producer's values before their bf16 rounding: the SiLU
// epilogue's SILU_F32 rows) - the value times its sign, then the same rotation and quantisation
// (tests/kernels/rotq_ref.h's dense_row).
#ifndef QUANT_F32
#define QUANT_F32 0
#endif
#if QUANT_F32
#define QUANT_X_T float
#else
#define QUANT_X_T ushort
#endif
__attribute__((reqd_work_group_size(16 * NBLK, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_quant_had(__global const QUANT_X_T* restrict x, __global const float* restrict sgn,
                           __global char* restrict xq, __global float* restrict xs, uint ldx) {
  const uint K = NBLK * 1024u;
  const uint m = get_group_id(0);
  const uint b = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  __global const QUANT_X_T* src = x + (size_t)m * ldx + b * 1024u;
  __local float red[NBLK];
  float v[64];
#pragma unroll
  for (uint r = 0; r < 8u; ++r) {
#if QUANT_F32
#ifdef PAD_K
    const float8 u = b * 1024u + r * 128u < ldx
        ? as_float8(intel_sub_group_block_read8((__global const uint*)(src + r * 128u))) : (float8)(0.0f);
#else
    const float8 u = as_float8(intel_sub_group_block_read8((__global const uint*)(src + r * 128u)));
#endif
    const float8 sg = as_float8(intel_sub_group_block_read8(
        (__global const uint*)(sgn + b * 1024u + r * 128u)));
    v[8u * r + 0u] = u.s0 * sg.s0; v[8u * r + 1u] = u.s1 * sg.s1;
    v[8u * r + 2u] = u.s2 * sg.s2; v[8u * r + 3u] = u.s3 * sg.s3;
    v[8u * r + 4u] = u.s4 * sg.s4; v[8u * r + 5u] = u.s5 * sg.s5;
    v[8u * r + 6u] = u.s6 * sg.s6; v[8u * r + 7u] = u.s7 * sg.s7;
  }
#else
#ifdef PAD_K
    const ushort8 u = b * 1024u + r * 128u < ldx ? intel_sub_group_block_read_us8(src + r * 128u)
                                                : (ushort8)(0u);
#else
    const ushort8 u = intel_sub_group_block_read_us8(src + r * 128u);
#endif
    const float8 sg = as_float8(intel_sub_group_block_read8(
        (__global const uint*)(sgn + b * 1024u + r * 128u)));
    v[8u * r + 0u] = bf16f(u.s0) * sg.s0; v[8u * r + 1u] = bf16f(u.s1) * sg.s1;
    v[8u * r + 2u] = bf16f(u.s2) * sg.s2; v[8u * r + 3u] = bf16f(u.s3) * sg.s3;
    v[8u * r + 4u] = bf16f(u.s4) * sg.s4; v[8u * r + 5u] = bf16f(u.s5) * sg.s5;
    v[8u * r + 6u] = bf16f(u.s6) * sg.s6; v[8u * r + 7u] = bf16f(u.s7) * sg.s7;
  }
#endif  // QUANT_F32
  pf_had_quant(v, red, xq + (size_t)m * K, xs + m);
}
#endif  // PF_QUANT_HAD

#ifdef PF_REQUANT_ROT
#ifndef LAYOUT
#error "pf_requant_rot: LAYOUT (0 GPTQ-native, 1 tiled, 4 int8 GPTQ-native) must be defined"
#endif
// LAYOUT 4 (the W8A16 export's dense linears): qweight [K/4][N] u32, code k + 128 in byte k % 4 of word k / 4, layout
// 0's scales; a block's 256 words a column through SLM at pitch 257, each value (q - 128) x scale, then the same
// rotation and requant.
#if LAYOUT == 4
#define TIN_WORDS 16 * 257
#else
#define TIN_WORDS 16 * 129
#endif
// One work-group = 16 columns x one 1024-k block; sub-group c owns column c,
// lane l owns k = 64 l .. 64 l + 63 (one scale group). Stages h = 1..32 are
// register butterflies, h = 64..512 lane shuffles, ascending. The int4 tile
// goes through SLM column-major at pitch 129 (conflict-free); signs arrive as a
// bitmask, applied as a sign-bit xor (bit-identical to multiplying by -1).
inline void pf_rot_load(__global const uint* restrict qw, __global const half* restrict sc,
                        __global const uint* restrict sbits, uint nbase, uint blk, uint Nfull,
                        uint K, __local uint* tin, __local float* tsc, float* v) {
  const uint lid = get_local_id(0);
  const uint c = get_sub_group_id();
  const uint l = get_sub_group_local_id();
#if LAYOUT == 4
#pragma unroll
  for (uint i = 0; i < 16u; ++i) {
    const uint t = lid + 256u * i;
#ifdef PAD_K
    tin[(t % 16u) * 257u + t / 16u] = (blk * 256u + t / 16u) * 4u < K
        ? qw[(size_t)(blk * 256u + t / 16u) * Nfull + nbase + (t % 16u)] : 0x80808080u;
#else
    tin[(t % 16u) * 257u + t / 16u] = qw[(size_t)(blk * 256u + t / 16u) * Nfull + nbase + (t % 16u)];
#endif
  }
#ifdef PAD_K
  tsc[(lid % 16u) * 17u + lid / 16u] = blk * 16u + lid / 16u < K / 64u
      ? vload_half((size_t)(blk * 16u + lid / 16u) * Nfull + nbase + (lid % 16u), sc) : 0.0f;
#else
  tsc[(lid % 16u) * 17u + lid / 16u] =
      vload_half((size_t)(blk * 16u + lid / 16u) * Nfull + nbase + (lid % 16u), sc);
#endif
#elif LAYOUT == 0
#pragma unroll
  for (uint i = 0; i < 8u; ++i) {
    const uint t = lid + 256u * i;
#ifdef PAD_K
    tin[(t % 16u) * 129u + t / 16u] = (blk * 128u + t / 16u) * 8u < K
        ? qw[(size_t)(blk * 128u + t / 16u) * Nfull + nbase + (t % 16u)] : 0x88888888u;
#else
    tin[(t % 16u) * 129u + t / 16u] = qw[(size_t)(blk * 128u + t / 16u) * Nfull + nbase + (t % 16u)];
#endif
  }
#ifdef PAD_K
  tsc[(lid % 16u) * 17u + lid / 16u] = blk * 16u + lid / 16u < K / 64u
      ? vload_half((size_t)(blk * 16u + lid / 16u) * Nfull + nbase + (lid % 16u), sc) : 0.0f;
#else
  tsc[(lid % 16u) * 17u + lid / 16u] =
      vload_half((size_t)(blk * 16u + lid / 16u) * Nfull + nbase + (lid % 16u), sc);
#endif
#else
  // The WG's 16 columns are exactly tile nt = nbase / 16. Tile (nt, group gi)
  // is 136 u32 at (nt G + gi) 136: word j of lane c at j 16 + c, then 16 f16
  // scales (common/repack.h, repack_int4_layout1). Row r of the block is
  // group blk 16 + r / 8, word r % 8.
  const uint G = K / 64u;
  __global const uint* tiles = qw + (size_t)(nbase / 16u) * G * 136u;
#pragma unroll
  for (uint i = 0; i < 8u; ++i) {
    const uint t = lid + 256u * i;
    const uint r = t / 16u, cc = t % 16u;
#ifdef PAD_K
    tin[cc * 129u + r] = blk * 16u + r / 8u < G
        ? tiles[(size_t)(blk * 16u + r / 8u) * 136u + (r % 8u) * 16u + cc] : 0x88888888u;
#else
    tin[cc * 129u + r] = tiles[(size_t)(blk * 16u + r / 8u) * 136u + (r % 8u) * 16u + cc];
#endif
  }
  {
    const uint g = lid / 16u, cc = lid % 16u;
#ifdef PAD_K
    if (blk * 16u + g >= G) {
      tsc[cc * 17u + g] = 0.0f;
    } else
#endif
    {
      const __global ushort* sp =
          (const __global ushort*)(tiles + (size_t)(blk * 16u + g) * 136u + 128u);
      tsc[cc * 17u + g] = (float)as_half(sp[cc]);
    }
  }
#endif
  barrier(CLK_LOCAL_MEM_FENCE);

  const float s = tsc[c * 17u + l];
  const uint2 sb = vload2(0, sbits + blk * 32u + 2u * l);
#if LAYOUT == 4
#pragma unroll
  for (uint i = 0; i < 16u; ++i) {
    const uint word = tin[c * 257u + 16u * l + i];
#pragma unroll
    for (uint b = 0; b < 4u; ++b) {
      const uint j = 4u * i + b;
      const uint bit = ((j < 32u ? sb.x : sb.y) >> (j % 32u)) & 1u;
      v[j] = as_float(as_uint((float)((int)((word >> (8u * b)) & 0xFFu) - 128) * s) ^ (bit << 31));
    }
  }
#else
#pragma unroll
  for (uint i = 0; i < 8u; ++i) {
    const uint word = tin[c * 129u + 8u * l + i];
#pragma unroll
    for (uint b = 0; b < 8u; ++b) {
      const uint j = 8u * i + b;
      const uint bit = ((j < 32u ? sb.x : sb.y) >> (j % 32u)) & 1u;
      v[j] = as_float(as_uint((float)((int)((word >> (4u * b)) & 0xFu) - 8) * s) ^ (bit << 31));
    }
  }
#endif
#pragma unroll
  for (uint h = 1u; h < 64u; h <<= 1) {
#pragma unroll
    for (uint j = 0; j < 64u; ++j) {
      if ((j & h) == 0u) {
        const float a = v[j], e = v[j + h];
        v[j] = a + e;
        v[j + h] = a - e;
      }
    }
  }
#pragma unroll
  for (uint h = 1u; h < 16u; h <<= 1) {
#if FWHT_FMA
    const float sh = (l & h) ? -1.0f : 1.0f;
#endif
#pragma unroll
    for (uint j = 0; j < 64u; ++j) {
      const float o = sub_group_shuffle_xor(v[j], h);
      v[j] = PF_BFLY(v[j], o, l & h, sh);
    }
  }
}

__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_requant_rot(__global const uint* restrict qw, __global const half* restrict sc,
                             __global const uint* restrict sbits, __global const float* restrict inv,
                             __global uint* restrict out, uint n0, uint Nfull, uint K, uint ldo) {
  const uint lid = get_local_id(0);
  const uint c = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  const uint blk = get_group_id(1);
  const uint nc = get_group_id(0) * 16u;
  const uint nbase = n0 + nc;
  __local uint tin[TIN_WORDS];
  __local float tsc[16 * 17];
  __local uint tout[16 * 257];
  float v[64];
  pf_rot_load(qw, sc, sbits, nbase, blk, Nfull, K, tin, tsc, v);
  const float iv = inv[nbase + c];
#pragma unroll
  for (uint d = 0; d < 16u; ++d) {
    uint w = 0u;
#pragma unroll
    for (uint b = 0; b < 4u; ++b)
      w |= ((uint)(uchar)convert_char_sat_rte((v[4u * d + b] * (1.0f / 32.0f)) * iv)) << (8u * b);
    tout[c * 257u + 16u * l + d] = w;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
#pragma unroll
  for (uint i = 0; i < 16u; ++i) {
    const uint t = lid + 256u * i;
    out[(size_t)(blk * 256u + t / 16u) * ldo + nc + (t % 16u)] = tout[(t % 16u) * 257u + t / 16u];
  }
}

// max |(W R_K)[k, n]| over one block, into colmax[n] as float bits (every value
// is >= 0, so unsigned order is float order). The caller zero-fills colmax and
// runs one launch over all blocks; ws and inv are derived on the host.
__attribute__((reqd_work_group_size(256, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_colmax_rot(__global const uint* restrict qw, __global const half* restrict sc,
                            __global const uint* restrict sbits, __global uint* restrict colmax,
                            uint n0, uint Nfull, uint K) {
  const uint c = get_sub_group_id();
  const uint l = get_sub_group_local_id();
  const uint blk = get_group_id(1);
  const uint nbase = n0 + get_group_id(0) * 16u;
  __local uint tin[TIN_WORDS];
  __local float tsc[16 * 17];
  float v[64];
  pf_rot_load(qw, sc, sbits, nbase, blk, Nfull, K, tin, tsc, v);
  float amax = 0.0f;
#pragma unroll
  for (uint j = 0; j < 64u; ++j) amax = fmax(amax, fabs(v[j] * (1.0f / 32.0f)));
  amax = sub_group_reduce_max(amax);
  if (l == 0u) atomic_max((volatile __global uint*)(colmax + nbase + c), as_uint(amax));
}
#endif  // PF_REQUANT_ROT

#ifdef PF_GEMM_I8
#ifndef SILU_EPI
#define SILU_EPI 0
#endif
// I8_CVT 1: the epilogues' bf16 words by the hardware fp32 -> bf16 convert (round to nearest even), one instruction
// in place of bf16.h's add-and-shift; the same word for every finite value (pf_gdn_intra.cl's GDN_CVT).
#ifndef I8_CVT
#define I8_CVT 0
#endif
#if I8_CVT
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)
#endif
// SILU_SIG 1 (with SILU_EPI): the SiLU read from pf_gemm.cl's table (`sig`, one more argument after ldc), bitwise.
#ifndef SILU_SIG
#define SILU_SIG 0
#endif
// SILU_F32 1 (with SILU_EPI): the epilogue stores the product silu(gate) x up as fp32, without its bf16 rounding
// (the gate, up and the SiLU rounded as in the bf16 form) - `C` fp32 rows at pitch ldc floats, pf_quant_had's
// QUANT_F32 rows.
#ifndef SILU_F32
#define SILU_F32 0
#endif
#if SILU_F32 && !SILU_EPI
#error "pf_gemm_i8: SILU_F32 is the SiLU epilogue's"
#endif
#if SILU_F32
#pragma OPENCL FP_CONTRACT OFF
#endif
#if SILU_SIG && !SILU_EPI
#error "pf_gemm_i8: the SiLU table is the SiLU epilogue's"
#endif
// RESID_EPI 1: pf_gemm.cl's residual fold - `C` carries the bf16 residual at pitch `ldc` elements, each
// scaled sum folded in place as pf_res_norm's S_PREV 1 fold would (rne(f32(resid) + f32(rne(0.0f + out)))), and
// `M` is the logical row count so the rows past it stay untouched. I8_WIDE only (pf_gemm's atom pairs).
#ifndef RESID_EPI
#define RESID_EPI 0
#endif
#ifndef RES_AHEAD
#define RES_AHEAD 4
#endif
// B16_EPI (Qwen3.8's and Qwen3.8-Flash-Next's qkv||z past 1024 rows, pf_gemm_T0_B16's contract): the plain epilogue's value, stored
// as rne_bf16 at bf16 pitch ldc.
#ifndef B16_EPI
#define B16_EPI 0
#endif
// I8_GROUP 1 (the kernels test's hyper-connection up-mix bench only): per-group scales in the k loop instead of
// whole-K int32 sums - each 32-k dpas sums into a fresh int32 atom, folded at once into fp32 as
// acc += f32(i32) x (xs[m][k / 64] x ws[k / 32][n]) (activations in groups of 64, the weights' groups of 32); the
// plain epilogue stores acc. xs is [M][K / 64], ws [K / 32][N].
#ifndef I8_GROUP
#define I8_GROUP 0
#endif
#if I8_GROUP && (SILU_EPI || RESID_EPI || B16_EPI)
#error "pf_gemm_i8: the per-group form has the plain epilogue only"
#endif
// I8_SPLITK 1: the K axis split over get_num_groups(2) work-groups, each storing its slice's int32 sums for
// pf_gemm_i8_skred (below), whose plain epilogue on their total is this kernel's bytes (int32 sums are exact in any
// order): a grid of fewer work-groups than cores at few rows.
#ifndef I8_SPLITK
#define I8_SPLITK 0
#endif
#if I8_SPLITK && (SILU_EPI || RESID_EPI || B16_EPI || I8_GROUP || HC8_FIN)
#error "pf_gemm_i8: the split-K slices have the plain epilogue only"
#endif
// pw8_gemm (tools/probe/probe_w8a8.cl), the gsweep tile: WG 256 x 128, 32
// sub-groups 8 (m) x 4 (n), per sub-group 32 m x 32 n, B int8 VNNI-4, int32
// accumulation over the whole K. Mainloop and plain epilogue copied verbatim
// with only the probe's `sig` argument and its store removed. The production
// binaries build it with I8_WIDE and I8_RASTER (below; grid (M / 256, N / 256)).
#ifndef I8_WIDE
#define I8_WIDE 0
#endif
#ifndef I8_RASTER
#define I8_RASTER 0
#endif
#ifndef I8_RASTER_G
#define I8_RASTER_G 1
#endif
#ifndef HC8_FIN
#define HC8_FIN 0
#endif
#if HC8_FIN
#pragma OPENCL FP_CONTRACT OFF
#endif
// FIN_F32 1 (with HC8_FIN): the fin also stores its fp32 value (the 4-stream mean before its bf16 rounding) into `xf`,
// fp32 [M][HC8_FIN], one more argument after nw - the rows pf_quant_had's QUANT_F32 form (the mixer's linears) and
// pf_moe_i8_quant's (the experts) read. x's bf16 rows are written as without it.
// FIN_Q64 1 (with FIN_F32): the fin also quantises that value a row and 64-column group, pf_moe_i8_quant's rule and
// layout from the fp32 value (tests/kernels/rotq_ref.h's quant_g64; no rotation, no signs): a work-group's four column
// sub-groups hold exactly one group of each of its rows, so their maxima meet in local memory behind one barrier.
// Two more arguments after xf: `gq` int8 [M][HC8_FIN] and `gs` fp32 [M][HC8_FIN / 64].
#ifndef FIN_F32
#define FIN_F32 0
#endif
#ifndef FIN_Q64
#define FIN_Q64 0
#endif
#if (FIN_F32 && !HC8_FIN) || (FIN_Q64 && !FIN_F32)
#error "pf_gemm_i8: FIN_F32 is the up-mix fin's (HC8_FIN), FIN_Q64 its fp32 rows' quantiser"
#endif
#if FIN_Q64 && HC8_FIN % 64 != 0
#error "pf_gemm_i8: FIN_Q64 needs whole 64-column groups"
#endif
// I8_WG_M: the work-group's rows (128: 16 sub-groups, two work-groups a core where 256 rows hold one).
#ifndef I8_WG_M
#define I8_WG_M (HC8_FIN ? 128 : 256)
#endif
#define CHUNK 64
#define WG_M I8_WG_M
#define SG_M 32
#define NA 4
#if I8_WIDE
// I8_WIDE: pf_gemm's own tile shape - WG 256 x 256, per sub-group 32 m x 64 n (four
// n-atoms), 32 dpas per 64-k chunk instead of 16 for the same A message. Each
// accumulator still sums the same k32 products in the same order, so its int32
// sums - and with them the fp32 epilogue - are the narrow tile's bytes.
#define WG_N 256
#define SG_N 64
#define NB 4
#else
#define WG_N 128
#define SG_N 32
#define NB 2
#endif
#if SILU_EPI
// pf_gemm.cl's chain, verbatim (the numerics contract with pf_prep.cl).
inline float silu_f32(float x) { return x / (1.0f + exp(-x)); }
#endif

// I8_WIDE's weight prefetch: a sub-group 16 columns x 8 k-rows of a chunk, so NSG / 2 x 16 columns a pass. I8_B_PF_ALL
// 1 walks every column of the work-group's 256 (two passes at 128-row work-groups' 16 sub-groups); 0 one pass.
#define NSG ((WG_M / SG_M) * 4)
#ifndef I8_B_PF_ALL
#define I8_B_PF_ALL 0
#endif
#if I8_B_PF_ALL
#define I8_B_PF (WG_N / (8 * NSG))
#else
#define I8_B_PF 1
#endif

__attribute__((reqd_work_group_size((WG_M / SG_M) * 4 * SG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void pf_gemm_i8(__global const ushort* restrict xq16, __global const float* restrict xs,
                         __global const uint* restrict w8, __global const float* restrict ws,
                         __global float* restrict C, uint M, uint K, uint N, uint ldxq, uint ldb,
                         uint ldc
#if SILU_SIG
                         , __global const ushort* restrict sig
#elif HC8_FIN
                         , __global const ushort* restrict xn, __global const ushort* restrict sig,
                           __global const float* restrict rs, __global const float* restrict nw
#if FIN_F32
                         , __global float* restrict xf
#endif
#if FIN_Q64
                         , __global uchar* restrict gq, __global float* restrict gs
#endif
#endif
                         ) {
#if I8_RASTER
  // pf_gemm's RASTER order: the N axis fastest, so a wave holds fewer row blocks and each A row block is read
  // from memory once per slab rather than once per wave. I8_RASTER_G > 1: the same over groups of I8_RASTER_G row
  // blocks, the M axis fastest inside a group, so a wave of a launch over many columns holds I8_RASTER_G row blocks
  // x (32 / I8_RASTER_G) column blocks and a weight column block is read from memory once per group, not once per
  // row block.
  const uint wid = get_group_id(0) + get_num_groups(0) * get_group_id(1);
  const uint nn = (uint)get_num_groups(1), nm = (uint)get_num_groups(0);
  const uint g0 = wid / (I8_RASTER_G * nn) * I8_RASTER_G;   // the group's first row block
  const uint gm = min((uint)I8_RASTER_G, nm - g0);
  const uint t = wid - g0 * nn;
  const uint m0 = (g0 + t % gm) * WG_M;
  const uint n0 = (t / gm) * WG_N;
#else
  const uint m0 = get_group_id(0) * WG_M;
  const uint n0 = get_group_id(1) * WG_N;
#endif
  const uint s = get_sub_group_id();
  const uint mb = m0 + SG_M * (s >> 2);
  const uint nb = n0 + SG_N * (s & 3u);

  const int x_w = (int)K, x_h = (int)M, x_p = (int)(ldxq * 2u);
  const int b_w = (int)(N * 4u), b_h = (int)(K / 4u), b_p = (int)(ldb * 4u);
  const int c_w = (int)(N * 4u), c_h = (int)M, c_p = (int)(ldc * 4u);
#if I8_SPLITK
  // slice z of get_num_groups(2): the 64-k chunks [CH0, NCH)
  const uint z = get_group_id(2), nz = get_num_groups(2);
  const uint CH0 = K / CHUNK * z / nz, NCH = K / CHUNK * (z + 1u) / nz;
#else
  const uint CH0 = 0, NCH = K / CHUNK;
#endif
#if I8_GROUP
  float8 acc[NA][NB];
  #pragma unroll
  for (int a = 0; a < NA; ++a)
    #pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (float8)(0.0f);
#else
  int8 acc[NA][NB];
  #pragma unroll
  for (int a = 0; a < NA; ++a)
    #pragma unroll
    for (int b = 0; b < NB; ++b) acc[a][b] = (int8)(0);
#endif

  #pragma unroll
  for (int pf = 0; pf < 2; ++pf) {
    const int kpf = (int)(CH0 * CHUNK) + pf * CHUNK;
    intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)xq16, x_w, x_h, x_p,
                                                  (int2)(kpf / 2, (int)(m0 + 8u * s)));
#if I8_WIDE
    #pragma unroll
    for (int q = 0; q < I8_B_PF; ++q)
      intel_sub_group_2d_block_prefetch_32b_8r16x1c(
          (__global void*)w8, b_w, b_h, b_p,
          (int2)((int)(n0 + 16u * (s >> 1) + (uint)(8 * NSG * q)), kpf / 4 + 8 * (int)(s & 1u)));
#else
    intel_sub_group_2d_block_prefetch_32b_4r16x1c(
        (__global void*)w8, b_w, b_h, b_p,
        (int2)((int)(n0 + 16u * (s >> 2)), kpf / 4 + 4 * (int)(s & 3u)));
#endif
  }

  for (uint ch = CH0; ch < NCH; ++ch) {
    const uint k0 = ch * CHUNK;
    intel_work_group_barrier_arrive(CLK_LOCAL_MEM_FENCE);

    ushort afrag[64];
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)xq16, x_w, x_h, x_p,
                                               (int2)((int)(k0 / 2u), (int)mb), afrag);
    uint wv[NB][16];
    #pragma unroll
    for (int b = 0; b < NB; ++b)
      intel_sub_group_2d_block_read_32b_16r16x1c((__global void*)w8, b_w, b_h, b_p,
                                                 (int2)((int)(nb + 16u * (uint)b),
                                                        (int)(k0 / 4u)),
                                                 wv[b]);
    if (ch + 2u < NCH) {
      const int kpf = (int)((ch + 2u) * CHUNK);
      intel_sub_group_2d_block_prefetch_16b_8r16x2c((__global void*)xq16, x_w, x_h, x_p,
                                                    (int2)(kpf / 2, (int)(m0 + 8u * s)));
#if I8_WIDE
      #pragma unroll
      for (int q = 0; q < I8_B_PF; ++q)
        intel_sub_group_2d_block_prefetch_32b_8r16x1c(
            (__global void*)w8, b_w, b_h, b_p,
            (int2)((int)(n0 + 16u * (s >> 1) + (uint)(8 * NSG * q)), kpf / 4 + 8 * (int)(s & 1u)));
#else
      intel_sub_group_2d_block_prefetch_32b_4r16x1c(
          (__global void*)w8, b_w, b_h, b_p,
          (int2)((int)(n0 + 16u * (s >> 2)), kpf / 4 + 4 * (int)(s & 3u)));
#endif
    }

#if RESID_EPI
    // pf_gemm.cl's residual prefetch, RES_AHEAD 64-k chunks before the end.
    if (ch + RES_AHEAD == NCH || (NCH < RES_AHEAD && ch == 0)) {
      #pragma unroll
      for (int p = 0; p < NB / 2; ++p)
        intel_sub_group_2d_block_prefetch_16b_32r16x2c((__global void*)C, (int)(N * 2u), (int)M, (int)(ldc * 2u),
                                                       (int2)((int)(nb + 32u * (uint)p), (int)mb));
    }
#endif
#if I8_GROUP
    float8 xg[NA];
    #pragma unroll
    for (int a = 0; a < NA; ++a)
      #pragma unroll
      for (int r = 0; r < 8; ++r) xg[a][r] = xs[(size_t)(mb + 8u * (uint)a + (uint)r) * NCH + ch];
#endif
    #pragma unroll
    for (int ks = 0; ks < 2; ++ks) {
      short8 af[NA];
      #pragma unroll
      for (int a = 0; a < NA; ++a) af[a] = as_short8(vload8(0, afrag + (uint)(ks * 32 + 8 * a)));
      #pragma unroll
      for (int b = 0; b < NB; ++b) {
        const int8 bv = as_int8(vload8(0, wv[b] + (uint)(8 * ks)));
#if I8_GROUP
        const float wg = as_float(intel_sub_group_block_read(
            (__global const uint*)(ws + (size_t)(2u * ch + (uint)ks) * N + nb + 16u * (uint)b)));
        #pragma unroll
        for (int a = 0; a < NA; ++a)
          acc[a][b] = fma(convert_float8(intel_sub_group_i8_i8_matrix_mad_k32(af[a], bv, (int8)(0))), xg[a] * wg,
                          acc[a][b]);
#else
        #pragma unroll
        for (int a = 0; a < NA; ++a)
          acc[a][b] = intel_sub_group_i8_i8_matrix_mad_k32(af[a], bv, acc[a][b]);
#endif
      }
    }
    intel_work_group_barrier_wait(CLK_LOCAL_MEM_FENCE);
  }

#if SILU_EPI
  // A sub-group's two atoms are nb and nb + 16 with nb a multiple of 32, so
  // atom 0 is a gate block and atom 1 its up block (gate||up's 16-column
  // interleave). The x column of gate column nb + lane is nb / 2 + lane.
  // `C` carries bf16 x and `ldc` carries ldx. The descriptor is o_* because the
  // mainloop above already names the A operand's x_*.
  __global ushort* restrict X = (__global ushort*)C;
  const int o_w = (int)(N * 2u), o_h = (int)M, o_p = (int)(ldc * 2u);
  // I8_WIDE: atoms 2p and 2p + 1 are pair p's gate and up blocks, at gate column nb + 32 p.
#if SILU_SIG
#define PF_SILU(g) sig[g]
#else
#define PF_SILU(g) rne_bf16(silu_f32(bf16f(g)))
#endif
#if SILU_F32
#define PF_SILU_OUT(v) (v)
#define PF_SILU_T float
#else
#define PF_SILU_OUT(v) rne_bf16(v)
#define PF_SILU_T ushort
#endif
#define PF_SILU_ROW_I8(r)                                                     \
  do {                                                                        \
    const float xsr = xs[mb + 8u * (uint)a + r];                              \
    const float g = (float)acc[a][2 * p].s##r * (wg * xsr);                   \
    const float u = (float)acc[a][2 * p + 1].s##r * (wu * xsr);               \
    const ushort g_b = rne_bf16(g), u_b = rne_bf16(u);                        \
    const ushort s_b = PF_SILU(g_b);                                          \
    xv[r] = PF_SILU_OUT(bf16f(s_b) * bf16f(u_b));                             \
  } while (0)
#pragma unroll
  for (int p = 0; p < NB / 2; ++p) {
    const uint ng = nb + 32u * (uint)p;
    const float wg = as_float(intel_sub_group_block_read((__global const uint*)(ws + ng)));
    const float wu = as_float(intel_sub_group_block_read((__global const uint*)(ws + ng + 16u)));
#pragma unroll
    for (int a = 0; a < NA; ++a) {
      PF_SILU_T xv[8];
      PF_SILU_ROW_I8(0); PF_SILU_ROW_I8(1); PF_SILU_ROW_I8(2); PF_SILU_ROW_I8(3);
      PF_SILU_ROW_I8(4); PF_SILU_ROW_I8(5); PF_SILU_ROW_I8(6); PF_SILU_ROW_I8(7);
#if SILU_F32
      // the same tile as fp32: x's N / 2 columns of 4 B, column ng / 2
      intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)C, o_w, o_h, (int)(ldc * 4u),
                                                 (int2)((int)(ng >> 1), (int)(mb + 8u * (uint)a)),
                                                 (__private uint*)xv);
#else
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)X, o_w, o_h, o_p,
                                                 (int2)((int)(ng >> 1), (int)(mb + 8u * (uint)a)), xv);
#endif
    }
  }
#undef PF_SILU_ROW_I8
#undef PF_SILU_OUT
#undef PF_SILU_T
#undef PF_SILU
#elif HC8_FIN
  const uint lane = get_sub_group_local_id(), col = nb / 4u;
  float ws_[4], norm[4];
#pragma unroll
  for (uint b = 0; b < 4; ++b) {
    ws_[b] = ws[nb + 16u * b + lane];
    norm[b] = nw ? nw[b * HC8_FIN + col + lane] : 0.0f;
  }
#if FIN_Q64
  float fq[NA][8];   // the sub-group's 32 rows x 16 columns of the fin's fp32 value
#endif
#pragma unroll
  for (uint a = 0; a < NA; ++a) {
    const uint row = mb + 8u * a;
    ushort xv[4][8], ov[8];
#if FIN_F32
    float fv[8];
#endif
    float r01 = 0.0f, r23 = 0.0f;
    if (nw) {
      const size_t i = (size_t)(row + (lane & 7u)) * 4u + (lane >> 3u);
      r01 = rs[i];
      r23 = rs[i + 2u];
    }
#pragma unroll
    for (uint b = 0; b < 4; ++b) {
      intel_sub_group_2d_block_read_16b_8r16x1c((__global void*)xn, N * 2u, M, N * 2u,
                                               (int2)(b * HC8_FIN + col, row), xv[b]);
      if (nw)
#pragma unroll
        for (uint r = 0; r < 8; ++r)
          xv[b][r] = rne_bf16(bf16f(xv[b][r]) *
                              intel_sub_group_shuffle(b < 2 ? r01 : r23, 8u * (b & 1u) + r) * norm[b]);
    }
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const float xsc = xs[row + r];
      float p[4];
#pragma unroll
      for (uint b = 0; b < 4; ++b) {
        const float u = (float)acc[a][b][r] * (xsc * ws_[b]);
        p[b] = bf16f(rne_bf16(bf16f(sig[rne_bf16(u)]) * bf16f(xv[b][r])));
      }
#if FIN_F32
      fv[r] = (((p[0] + p[1]) + p[2]) + p[3]) * 0.25f;
      ov[r] = rne_bf16(fv[r]);
#else
      ov[r] = rne_bf16((((p[0] + p[1]) + p[2]) + p[3]) * 0.25f);
#endif
    }
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)C, 2 * HC8_FIN, M, 2u * ldc,
                                              (int2)(col, row), ov);
#if FIN_F32
    intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)xf, 4 * HC8_FIN, M, 4 * HC8_FIN, (int2)(col, row),
                                               (__private uint*)fv);
#endif
#if FIN_Q64
#pragma unroll
    for (uint r = 0; r < 8; ++r) fq[a][r] = fv[r];
#endif
  }
#if FIN_Q64
  // each row's max |f| over this sub-group's 16 columns (lanes 0-7 store a block's eight rows), then lane l takes
  // the sub-group's rows l and l + 16: the max over the four column sub-groups of the row's group, 127 / max
  __local float red[4][WG_M];
  const uint mr0 = mb - m0;   // the sub-group's first row in the work-group
#pragma unroll
  for (uint a = 0; a < NA; ++a) {
    float mine = 0.0f;
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const float mr = sub_group_reduce_max(fabs(fq[a][r]));
      mine = lane == r ? mr : mine;
    }
    if (lane < 8u) red[s & 3u][mr0 + 8u * a + lane] = mine;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float inv[2];
#pragma unroll
  for (uint i = 0; i < 2; ++i) {
    const uint rw = mr0 + lane + 16u * i;
    float gm = 0.0f;
#pragma unroll
    for (uint j = 0; j < 4; ++j) gm = fmax(gm, red[j][rw]);
    inv[i] = gm > 0.0f ? 127.0f / gm : 0.0f;
    if ((s & 3u) == 0u && m0 + rw < M) gs[(size_t)(m0 + rw) * (HC8_FIN / 64) + col / 64u] = gm / 127.0f;
  }
#pragma unroll
  for (uint a = 0; a < NA; ++a) {
    uchar qv[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r)
      qv[r] = (uchar)convert_char_sat_rte(fq[a][r] * intel_sub_group_shuffle(inv[(8u * a + r) / SG], (8u * a + r) % SG));
    intel_sub_group_2d_block_write_8b_8r16x1c((__global void*)gq, HC8_FIN, M, HC8_FIN, (int2)(col, mb + 8u * a), qv);
  }
#endif
#elif RESID_EPI
#if !I8_WIDE
#error "pf_gemm_i8: the residual fold is the wide tile's (atom pairs of 32 columns)"
#endif
  // pf_gemm.cl's RESID_EPI epilogue on the scaled sums: one 16-bit 32 x 32 residual read and 4 packed 32-bit
  // stores a pair of atoms.
  __global ushort* restrict R = (__global ushort*)C;
  const int r_w = (int)(N * 2u), r_h = (int)M, r_p = (int)(ldc * 2u);
  const uint lane = get_sub_group_local_id();
#define PF_RES_ROW_I8(r)                                                                                  \
  do {                                                                                                    \
    const float xsr = xs[mb + 8u * (uint)a + r];                                                          \
    const float lo = (float)acc[a][2 * p].s##r * (w0 * xsr), hi = (float)acc[a][2 * p + 1].s##r * (w1 * xsr); \
    const uint v = (uint)rne_bf16(bf16f(rv[8 * a + r]) + bf16f(rne_bf16(0.0f + lo))) |                     \
                   ((uint)rne_bf16(bf16f(rv[32 + 8 * a + r]) + bf16f(rne_bf16(0.0f + hi))) << 16);        \
    const uint y0 = intel_sub_group_shuffle(v, (2u * lane) & 15u);                                        \
    const uint y1 = intel_sub_group_shuffle(v, (2u * lane + 1u) & 15u);                                   \
    cv[r] = lane < 8u ? (y0 & 0xFFFFu) | (y1 << 16) : (y0 >> 16) | (y1 & 0xFFFF0000u);                    \
  } while (0)
#pragma unroll
  for (int p = 0; p < NB / 2; ++p) {
    const uint nc = nb + 32u * (uint)p;
    const float w0 = as_float(intel_sub_group_block_read((__global const uint*)(ws + nc)));
    const float w1 = as_float(intel_sub_group_block_read((__global const uint*)(ws + nc + 16u)));
    ushort rv[64];
    intel_sub_group_2d_block_read_16b_32r16x2c((__global void*)R, r_w, r_h, r_p, (int2)((int)nc, (int)mb), rv);
#pragma unroll
    for (int a = 0; a < NA; ++a) {
      uint cv[8];
      PF_RES_ROW_I8(0); PF_RES_ROW_I8(1); PF_RES_ROW_I8(2); PF_RES_ROW_I8(3);
      PF_RES_ROW_I8(4); PF_RES_ROW_I8(5); PF_RES_ROW_I8(6); PF_RES_ROW_I8(7);
      intel_sub_group_2d_block_write_32b_8r16x1c((__global void*)R, r_w, r_h, r_p,
                                                 (int2)((int)(nc >> 1), (int)(mb + 8u * (uint)a)), cv);
    }
  }
#undef PF_RES_ROW_I8
#elif B16_EPI
  __global ushort* restrict Cb = (__global ushort*)C;
  const int o_w = (int)(N * 2u), o_h = (int)M, o_p = (int)(ldc * 2u);
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float wsc = as_float(intel_sub_group_block_read((__global const uint*)(ws + nb + 16u * (uint)b)));
    #pragma unroll
    for (int a = 0; a < NA; ++a) {
      ushort ov[8];
      #pragma unroll
      for (int r = 0; r < 8; ++r) ov[r] = rne_bf16((float)acc[a][b][r] * (wsc * xs[mb + 8u * (uint)a + (uint)r]));
      intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)Cb, o_w, o_h, o_p,
                                                 (int2)((int)(nb + 16u * (uint)b), (int)(mb + 8u * (uint)a)), ov);
    }
  }
#elif I8_SPLITK
  // the slice's int32 sums: slice z's rows at z M + row of an int32 [nz M][ldc] (pf_gemm_i8_skred adds and scales)
  #pragma unroll
  for (int b = 0; b < NB; ++b)
    #pragma unroll
    for (int a = 0; a < NA; ++a)
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, (int)(nz * M), c_p,
          (int2)((int)(nb + 16u * (uint)b), (int)(z * M + mb + 8u * (uint)a)), (__private uint*)&acc[a][b]);
#elif I8_GROUP
  #pragma unroll
  for (int b = 0; b < NB; ++b)
    #pragma unroll
    for (int a = 0; a < NA; ++a)
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, c_h, c_p,
          (int2)((int)(nb + 16u * (uint)b), (int)(mb + 8u * (uint)a)), (__private uint*)&acc[a][b]);
#else
  // pw8_gemm's epilogue, unchanged.
  // epilogue: out = (float)acc * (ws[n] * xs[m]); the column is the lane
  #pragma unroll
  for (int b = 0; b < NB; ++b) {
    const float wsc = as_float(intel_sub_group_block_read((__global const uint*)(ws + nb + 16u * (uint)b)));
    #pragma unroll
    for (int a = 0; a < NA; ++a) {
      float8 o;
      o.s0 = (float)acc[a][b].s0 * (wsc * xs[mb + 8u * (uint)a + 0u]);
      o.s1 = (float)acc[a][b].s1 * (wsc * xs[mb + 8u * (uint)a + 1u]);
      o.s2 = (float)acc[a][b].s2 * (wsc * xs[mb + 8u * (uint)a + 2u]);
      o.s3 = (float)acc[a][b].s3 * (wsc * xs[mb + 8u * (uint)a + 3u]);
      o.s4 = (float)acc[a][b].s4 * (wsc * xs[mb + 8u * (uint)a + 4u]);
      o.s5 = (float)acc[a][b].s5 * (wsc * xs[mb + 8u * (uint)a + 5u]);
      o.s6 = (float)acc[a][b].s6 * (wsc * xs[mb + 8u * (uint)a + 6u]);
      o.s7 = (float)acc[a][b].s7 * (wsc * xs[mb + 8u * (uint)a + 7u]);
      intel_sub_group_2d_block_write_32b_8r16x1c(
          (__global void*)C, c_w, c_h, c_p,
          (int2)((int)(nb + 16u * (uint)b), (int)(mb + 8u * (uint)a)), (__private uint*)&o);
    }
  }
#endif
}
#endif  // PF_GEMM_I8

#ifdef PF_GEMM_I8_SKRED
// pf_gemm_i8_skred: C[m][n] = f32(sum of the nz slices' P[z][m][n]) x (ws[n] x xs[m]) - pf_gemm_i8's plain epilogue on
// I8_SPLITK's int32 slices ([nz M][N]). grid (N / 256, M), WG 256. B16_EPI: stored as rne_bf16 at bf16 pitch ldc
// (pf_gemm_i8_B16's epilogue).
#ifndef B16_EPI
#define B16_EPI 0
#endif
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void pf_gemm_i8_skred(__global const int* restrict P, __global const float* restrict xs,
#if B16_EPI
                               __global const float* restrict ws, __global ushort* restrict C, uint M, uint N,
#else
                               __global const float* restrict ws, __global float* restrict C, uint M, uint N,
#endif
                               uint ldc, uint nz) {
  const uint n = get_global_id(0), m = get_global_id(1);
  int acc = 0;
  for (uint z = 0; z < nz; ++z) acc += P[((size_t)z * M + m) * N + n];
#if B16_EPI
  C[(size_t)m * ldc + n] = rne_bf16((float)acc * (ws[n] * xs[m]));
#else
  C[(size_t)m * ldc + n] = (float)acc * (ws[n] * xs[m]);
#endif
}
#endif  // PF_GEMM_I8_SKRED
