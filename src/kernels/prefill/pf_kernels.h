#pragma once
#include <string>

#include "kernels/shape_suffix.h"
#include "kernels/xe_cores.h"

// Every prefill variant name. `M` is NEVER in a
// name and never a `-D`: the prefill path takes the row count as a **runtime**
// kernel argument, grids are `ceil(M / tile)` and the tail tile masks itself
// on the device. What stays in a name is
// what the binary bakes as a stride or a grid: `K`, the previous GEMV's
// split-K width `S_PREV`, and the norm's group counts.
//
// **S_PREV is 0 or 1 here and nothing else.** The prefill
// path runs every linear at S = 1 -- decode's split-K exists to buy hardware
// threads at M = 1, and at M = C the M tile axis already saturates the grid -
// so every consumer folds ONE slice.
//
// The kernels that bake a MODEL shape their parameters do not name -
// hidden (pf_embed_gather, pf_ab_proj), the GDN heads (pf_gated_head and the
// pf_gdn_* chain), the FA heads (pf_attn_prep*, pf_attn, pf_flash_attn) - take
// it as arguments and append kernels/shape_suffix.h's suffix, which is empty
// at Qwen3.8's shapes. The
// defaults are those reference shapes; the runtime passes the descriptor's.
namespace kernels {

// One int4 linear expanded into the bf16 [K][N] scratch (P3's kernel).
// `TRANSPOSED` is 0 on the production path: `gemm_bf16` takes B row-major
// [K][N] with ldb = N, the only orientation the walk asks for (T1 is built for the probe).
inline std::string pf_dequant_variant(unsigned K, unsigned N, unsigned layout,
                                      unsigned transposed = 0) {
  return "pf_dequant_tile_K" + std::to_string(K) + "_N" + std::to_string(N) + "_L" +
         std::to_string(layout) + "_T" + std::to_string(transposed);
}

inline std::string pf_embed_gather_variant(unsigned hidden = kRefHidden) {
  return "pf_embed_gather" + hidden_suffix(hidden);
}
inline std::string pf_res_fold_variant(unsigned K, unsigned SP, unsigned G) {
  return "pf_res_fold_K" + std::to_string(K) + "_SP" + std::to_string(SP) + "_G" +
         std::to_string(G);
}
// pf_norm_fused.cl, pf_res_fold + pf_norm_finish (NORM_G = NORM_WGS = G) in one launch.
inline std::string pf_res_norm_variant(unsigned K, unsigned SP, unsigned G) {
  return "pf_res_norm_K" + std::to_string(K) + "_SP" + std::to_string(SP) + "_G" + std::to_string(G);
}
// The same with the int8 prompt pass's rotation and quantisation of x inside (NORM_QUANT, entry pf_res_norm_quant).
inline std::string pf_res_norm_quant_variant(unsigned K, unsigned SP, unsigned G) {
  return "pf_res_norm_quant_K" + std::to_string(K) + "_SP" + std::to_string(SP) + "_G" + std::to_string(G);
}
// pf_norm_finish over a fold's G group sums, ending in the same rotation and quantisation (entry pf_norm_finish_quant).
inline std::string pf_norm_finish_quant_variant(unsigned K, unsigned G) {
  return "pf_norm_finish_quant_K" + std::to_string(K) + "_G" + std::to_string(G);
}
inline std::string pf_norm_finish_variant(unsigned K, unsigned G, unsigned W) {
  return "pf_norm_finish_K" + std::to_string(K) + "_G" + std::to_string(G) + "_W" +
         std::to_string(W);
}
// SILU_N is baked (pf_prep.cl); `_I<intermediate>` for any width but
// Qwen3.8's 17408, exactly as kernels::prep_silu_mul_variant.
inline std::string pf_silu_mul_variant(unsigned I) {
  return std::string("pf_silu_mul") + (I == 17408 ? "" : "_I" + std::to_string(I));
}
// the MTP head's prefill KV fill (src/kernels/prefill/CMakeLists.txt).
inline std::string pf_res_fold_zero_variant(unsigned K, unsigned G) {
  return pf_res_fold_variant(K, 1, G) + "_Z";
}
inline std::string pf_norm_finish_strided_variant(unsigned K, unsigned G, unsigned W, unsigned X) {
  return pf_norm_finish_variant(K, G, W) + "_X" + std::to_string(X);
}
inline std::string pf_bf16_slab_variant(unsigned K) { return "pf_bf16_slab_K" + std::to_string(K); }
// pf_norm_fused.cl: the head's input norm in one launch (ZERO_RESID), and the embedding gather with both
// pre-fc norms in one (MTP_FRONT, entry pf_mtp_front).
inline std::string pf_res_norm_zero_variant(unsigned K, unsigned G) { return pf_res_norm_variant(K, 1, G) + "_Z"; }
inline std::string pf_mtp_front_variant(unsigned K, unsigned G) {
  return "pf_mtp_front_K" + std::to_string(K) + "_G" + std::to_string(G);
}
inline std::string pf_gated_head_variant(unsigned gdn_k = kRefGdnKHeads,
                                         unsigned gdn_v = kRefGdnVHeads) {
  return "pf_gated_head" + gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_attn_prep_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_attn_prep" + fa_suffix(q, kv);
}
// Every prompt-pass writer (pf_attn_prep.cl, kv8.cl PF = 1) runs one sub-group a (head, row): its work-group size,
// grid (q-heads + kv-heads, C) unchanged.
constexpr unsigned kPfPrepWg = 16;
// The kv8 gate (kv8.cl KV8_GATE) likewise: one sub-group a (head, row), grid (q-heads, C) unchanged.
constexpr unsigned kPfGateWg = 16;
// The bf16-`attn_q` build of the SAME source, bound by the composed
// attention path. It writes no `attn_gate`: `pf_attn_gate` reads
// the gate columns straight out of `qkv_partials`.
// `mr` (here and on the int8-KV writers below): the M-RoPE build (`_MR`, -DMROPE_ROWS, mrope.h): a last argument holds
// the chunk's (t, h, w) rotary positions (runtime::prefill::ChunkMedia) - what the target's prompt pass binds; the MTP
// head's kv-only writer keeps index positions.
inline std::string pf_attn_prep_q16_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads, bool mr = false) {
  return "pf_attn_prep_q16" + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
// the same build over the kv heads only (KV_ONLY, grid (kv-heads, C)) - its name after kv_paged's suffix.
inline std::string kv_only(const std::string& variant) { return variant + "_KVO"; }
// The composed path's own two kernels, one binary: `pf_softmax_causal` (the
// causal row softmax between the QK^T and PV GEMMs) and `pf_attn_gate` (the
// output gate that lived in decode's `attn_reduce`).
inline std::string pf_attn_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_attn" + fa_suffix(q, kv);
}
// the fused flash attention (pfa_KT64_R16_H6_Q0), the default prefill
// attention on the L0 backends; the composed path above is the tests' reference.
// It bakes HPW = 6, the GQA group (q-heads per kv-head), so it carries the FA suffix.
inline std::string pf_flash_attn_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn" + fa_suffix(q, kv);
}
// The same source's PAIR form (bitwise the above): two sub-groups share 16 rows of a head, kPfFlashPairHeads heads a
// work-group; built at Qwen3.8's 24 / 4 (the TP card keeps pf_flash_attn); grid
// (ceil(C / kPfFlashPairRows), kv-heads, GQA / kPfFlashPairHeads).
constexpr unsigned kPfFlashPairRows = 16;
constexpr unsigned kPfFlashPairHeads = 2;
inline std::string pf_flash_attn_pair_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_pair" + fa_suffix(q, kv);
}
// `--kv-cache int8`, src/kernels/kv8.cl: the prefill path over the int8 KV
// cache - the writer (pf_attn_prep_q16's chain, then rotate and quantise), the flash
// attention reading int8 + scales, and the gate that un-rotates first. Additive.
inline std::string pf_attn_prep_kv8_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads, bool mr = false) {
  return "pf_attn_prep_kv8" + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
inline std::string pf_flash_attn_kv8_variant(unsigned q = kRefFaQHeads,
                                             unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8" + fa_suffix(q, kv);
}
inline std::string pf_attn_gate_kv8_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_attn_gate_kv8" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_raw_variant(unsigned q = kRefFaQHeads,
                                                 unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_raw" + fa_suffix(q, kv);
}
// ... its pair form (kv8.cl KV8_PAIR, bitwise the above): kPfFlashPairRows rows, kPfFlashPairHeads heads a work-group;
// built at Qwen3.8's 24 / 4 (the TP card keeps the above); grid
// (ceil(C / kPfFlashPairRows), kv-heads, GQA / kPfFlashPairHeads).
inline std::string pf_flash_attn_kv8_raw_pair_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_raw_pair" + fa_suffix(q, kv);
}
// the int8 prompt pass, kv8.cl KV8_I8S: the writer with int8 q and fp32 q scales, and the pair (with its kv8_widen)
// scoring by int8 DPAS; at Qwen3.8's 24 / 4 and the tensor-parallel card's 12 / 2.
inline std::string pf_attn_prep_kv8_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads,
                                                bool mr = false) {
  return "pf_attn_prep_kv8_I8S" + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
inline std::string pf_flash_attn_kv8_raw_pair_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_raw_pair_I8S" + fa_suffix(q, kv);
}
// The split-K forms for short chunks deep in the cache (pf_flash_attn.cl SPLIT,
// kv8.cl KV8_SPLIT) and the merge that folds their spans into pf_o (FLASH_MERGE).
inline std::string pf_flash_attn_split_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_split" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_split_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_split" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_raw_split_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_raw_split" + fa_suffix(q, kv);
}
inline std::string pf_flash_merge_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_merge" + fa_suffix(q, kv);
}
// The span-fold build (prefill/pf_flash_fold.h, -DFOLD=1) of a flash variant above - the r8, pair, split and merge
// forms, paged or not: fixed absolute key spans and one fold, so a row's output is the same in every chunk. Its name
// after every other suffix (kv_paged's too). The walks take `span` after `rows`, the merge `pos, span` after `nsp`.
inline std::string span_fold(const std::string& variant) { return variant + "_FOLD"; }
// The split forms scoring by int8 DPAS as the int8-score pair does (kv8.cl KV8_I8S with KV8_SPLIT; span-fold builds
// only): the short chunk of an int8 prompt pass, in place and over kv8_widen's rows (K kept int8).
inline std::string pf_flash_attn_kv8_split_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_split_I8S" + fa_suffix(q, kv);
}
inline std::string pf_flash_attn_kv8_raw_split_i8s_variant(unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "pf_flash_attn_kv8_raw_split_I8S" + fa_suffix(q, kv);
}
// The a||b projection, mirroring gemv_bf16's {COLS_PER_WG 16, KSPLIT 16}
// tiling so that at M = 1 it is BIT-IDENTICAL to the binary capture.cc binds.
inline std::string pf_ab_proj_variant(unsigned hidden = kRefHidden) {
  return "pf_ab_proj" + hidden_suffix(hidden);
}

// tensor parallel prefill's residual fold of the two cards' halves (pf_tp.cl): pf_res_fold at S_PREV 1
// with its one slice replaced by p0 + p1.
inline std::string pf_tp_res_fold_variant(unsigned K, unsigned G) {
  return "pf_tp_res_fold_K" + std::to_string(K) + "_G" + std::to_string(G);
}

// The two cards' partial sums as int8 rows (pf_tp_i8.cl: pf_tp_pack_i8, pf_tp_sum_i8) at the model's width K: `in_f32`
// the packed rows' source fp32 for bf16, `out_f32` the added rows fp32 for bf16. kPfTpI8Rows rows a work-group.
inline std::string pf_tp_i8_variant(unsigned K, bool in_f32 = false, bool out_f32 = false) {
  return "pf_tp_i8_K" + std::to_string(K) + (in_f32 ? "_IF32" : "") + (out_f32 ? "_OF32" : "");
}
inline constexpr unsigned kPfTpI8Rows = 4;

// --- gdn_chunk's nine kernels, three files --------------
// One variant per .cl file, several entry points each, because they share the
// same literals (CONV_ROWS, HEADS, DIM, Q_OFF/K_OFF/V_OFF, RING) and a reader
// checking `pf_gdn_A`'s `i > j` mask against `pf_gdn_A2`'s `j <= i` should see
// both on one screen. `gdn_chunk`'s tenth launch is `pf_gated_head` above
// (the gated head is the GDN mixer's, not the caller's).
inline std::string pf_gdn_conv_variant(unsigned gdn_k = kRefGdnKHeads,
                                       unsigned gdn_v = kRefGdnVHeads) {
  return "pf_gdn_conv" + gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_gdn_wy_variant(unsigned gdn_k = kRefGdnKHeads,
                                     unsigned gdn_v = kRefGdnVHeads) {
  return "pf_gdn_wy" + gdn_suffix(gdn_k, gdn_v);
}
inline std::string pf_gdn_scan_variant(unsigned gdn_k = kRefGdnKHeads,
                                       unsigned gdn_v = kRefGdnVHeads) {
  return "pf_gdn_scan" + gdn_suffix(gdn_k, gdn_v);
}
// A MoE router and the a||b by the dense GEMM. pf_route.cl's pf_route_slab
// re-lays the tiled bf16 [N][K] weight as pf_gemm's B [K][P], P = N padded to whole 256-column tiles; the two
// consumers read the GEMM's rows at pitch P: moe.cl's moe_route built at ROUTER_N = P (decode's binary keeps 272)
// and pf_gdn_conv.cl's pf_gdn_gate at AB_STRIDE = P.
inline unsigned pf_route_slab_pitch(unsigned N) { return (N + 255) / 256 * 256; }
inline std::string pf_route_slab_variant(unsigned K, unsigned N) {
  return "pf_route_slab_K" + std::to_string(K) + "_N" + std::to_string(N) + "_P" +
         std::to_string(pf_route_slab_pitch(N));
}
inline std::string pf_moe_route_gemm_variant(unsigned experts, unsigned top_k, unsigned hidden, unsigned inter,
                                             unsigned pitch) {
  return "moe_M1_E" + std::to_string(experts) + "_T" + std::to_string(top_k) + "_D" + std::to_string(hidden) +
         "_I" + std::to_string(inter) + "_R" + std::to_string(pitch);
}
inline std::string pf_gdn_gate_gemm_variant(unsigned gdn_k, unsigned gdn_v, unsigned pitch) {
  return pf_gdn_conv_variant(gdn_k, gdn_v) + "_AB" + std::to_string(pitch);
}
// pf_gdn_front.cl, pf_gdn_conv + pf_gdn_l2norm in one launch.
inline std::string pf_gdn_front_variant(unsigned gdn_k = kRefGdnKHeads, unsigned gdn_v = kRefGdnVHeads) {
  return "pf_gdn_front" + gdn_suffix(gdn_k, gdn_v);
}
// pf_gdn_intra.cl, the intra-chunk stages in one launch (replaces pf_gdn_wy's four).
inline std::string pf_gdn_intra_variant(unsigned gdn_k = kRefGdnKHeads,
                                        unsigned gdn_v = kRefGdnVHeads) {
  return "pf_gdn_intra" + gdn_suffix(gdn_k, gdn_v);
}

// The execution-context probe; bound by context_test.cc alone.
inline std::string pf_probe_chain_variant() { return "pf_probe_chain"; }

// the Level Zero prefill GEMM (pf_gemm.cl) and the slab dequant it pairs with.
// `raster`: the work-groups numbered N-fastest (RASTER=1), untransposed only.
inline std::string pf_gemm_variant(bool transB, bool raster = false) {
  return transB ? "pf_gemm_T1" : raster ? "pf_gemm_T0_R" : "pf_gemm_T0";
}
// The same GEMM with pf_silu_mul fused into its epilogue.
// Only gate||up is ever launched with it -- the fusion is a statement about that
// linear's INTERLEAVED gate/up column layout, not about the GEMM.
inline std::string pf_gemm_silu_variant(bool raster = false) {
  return raster ? "pf_gemm_T0_SILU_R" : "pf_gemm_T0_SILU";
}
// The same GEMM storing C as bf16 (rne of each sum): qkv||z partials (pf_gdn_front / pf_gated_head _PB).
inline std::string pf_gemm_bf16c_variant(bool raster = false) {
  return raster ? "pf_gemm_T0_B16_R" : "pf_gemm_T0_B16";
}
// The same GEMM with Qwen3.8-Flash-Next's up-mix fin in the epilogue (HC_FIN): bf16 x out, the sums never stored, the
// gate read from a table (HC_SIG: one more argument after xn, loader::q4_hc_sig_table on the device).
// Its work-group is 128 rows (WG_M 128): the grid's M is rows / kPfGemmHcFinM.
inline constexpr unsigned kPfGemmHcFinM = 128;
inline std::string pf_gemm_hcfin_variant(bool raster = false) {
  return raster ? "pf_gemm_T0_HCFIN_R" : "pf_gemm_T0_HCFIN";
}
// The raster form at 128 rows a work-group (WG_M 128) whose last column block's work-groups also take the 16 columns
// past N in two more sub-groups (TAIL_ATOM 2): a hyper-connection down's 256 columns and its inject columns, the grid
// (pad(M, 128) / 128, N / 256). Bitwise pf_gemm_T0_R's sums.
// The same at 64 rows a work-group (WG_M 64) where the 128-row blocks put fewer work-groups than cores on the card (a
// 2048-row chunk: 16 of 32); the same sums.
inline constexpr unsigned kPfGemmTailM = 128;
inline constexpr unsigned pf_gemm_tail_m(unsigned M) { return M / kPfGemmTailM < kBuiltXeCores ? 64 : kPfGemmTailM; }
inline std::string pf_gemm_tail_variant(unsigned wg_m = kPfGemmTailM) {
  return "pf_gemm_T0_R_M" + std::to_string(wg_m) + "_T2";
}
// The raster form at 64 rows a work-group over every column (Qwen3.8-Flash-Next's 512-column hyper-connection down
// slab where pf_gemm_tail_m picks 64): the same sums.
inline std::string pf_gemm_m64_variant() { return "pf_gemm_T0_R_M64"; }
// pf_gemm for a chunk of few rows (pf_gemm_small.cl) - NA 8-row blocks x NB 16-column
// atoms a sub-group, SN sub-groups a work-group; bit-identical to pf_gemm_T0 / pf_gemm_T0_SILU.
inline std::string pf_gemm_small_variant(unsigned NA, unsigned NB, unsigned SN, bool silu) {
  return "pf_gemm_small_A" + std::to_string(NA) + "_B" + std::to_string(NB) + "_S" + std::to_string(SN) +
         (silu ? "_SILU" : "");
}
// pf_gemm_small reading the int4 weights directly (pf_gemm_q4.cl), one launch per
// linear at the weight's layout; bit-identical to the slab walk (pf_dequant_slab + the above).
inline std::string pf_gemm_q4_variant(unsigned NA, unsigned NB, unsigned SN, unsigned layout, bool silu) {
  return "pf_gemm_q4_A" + std::to_string(NA) + "_B" + std::to_string(NB) + "_S" + std::to_string(SN) + "_L" +
         std::to_string(layout) + (silu ? "_SILU" : "");
}
// Probe controls: NB1 gate/up passes share bf16 X between their launches.
inline std::string pf_gemm_q4_split_variant(unsigned NA, unsigned SN, bool up) {
  return pf_gemm_q4_variant(NA, 1, SN, 0, false) + (up ? "_UP_SILU" : "_GATE");
}
inline std::string pf_gemm_q4_slm_variant(unsigned NA, unsigned SN) {
  return pf_gemm_q4_variant(NA, 1, SN, 0, false) + "_SLM_SILU";
}
inline constexpr unsigned kPfSlabWidth = 1024;   // columns per pf_dequant_slab / slab GEMM
// `block_store`: the same values stored as 2D block messages (BLOCK_STORE=1).
inline std::string pf_dequant_slab_variant(unsigned K, unsigned N, unsigned layout, bool block_store = false) {
  return "pf_dequant_slab_K" + std::to_string(K) + "_N" + std::to_string(N) + "_L" +
         std::to_string(layout) + (block_store ? "_BS" : "");
}

// the int8 prefill linears (pf_int8.cl).
inline std::string pf_quant_had_variant(unsigned K) { return "pf_quant_had_K" + std::to_string(K); }
inline std::string pf_requant_rot_variant(unsigned layout, bool padded = false) {
  return "pf_requant_rot_L" + std::to_string(layout) + (padded ? "_PAD" : "");
}
inline std::string pf_gemm_i8_variant(bool silu, bool resid = false) {
  return silu ? "pf_gemm_i8_SILU" : resid ? "pf_gemm_i8_RES" : "pf_gemm_i8";
}
// The int8 prompt pass's operands from fp32 (runtime/prefill/fp32_operands.h): a producer's or quantiser's binary
// `v` in its fp32 form, `v`_F32 - pf_rotq.h's rotation and quantisation of the producer's fp32 value (pf_res_norm_quant,
// pf_norm_finish_quant, pf_gated_head's and pf_attn's had entries, pf_attn_gate_kv8_had), the SiLU epilogue's fp32 rows
// (pf_gemm_i8[_M128]_SILU_F32) and the quantiser reading them (pf_quant_had_K<K>_F32). The entries keep their names.
inline std::string fp32_form(const std::string& v, bool fp32) { return fp32 ? v + "_F32" : v; }
// pf_res_norm_quant / pf_norm_finish_quant's fp32 form that also writes the bf16 rows x (NORM_X: GDN's a||b reads
// them) - the input norm before qkv||z.
inline std::string fp32_x_form(const std::string& v) { return v + "_F32_X"; }
// pf_gemm_i8's work-group columns (its I8_WIDE tile, 256 x 256): grid (M / 256, N / kPfGemmI8WgN).
inline constexpr unsigned kPfGemmI8WgN = 256;
// The same GEMM in 128-row work-groups with every weight column prefetched (pf_gemm_i8_M128[_B16|_RES|_SILU]: I8_WG_M
// 128, I8_B_PF_ALL; the same int32 sums in the same order, so the 256-row form's bytes): `v` a pf_gemm_i8 binary.
inline std::string pf_gemm_i8_m128_variant(const std::string& v) { return "pf_gemm_i8_M128" + v.substr(10); }
// The 128-row form over groups of 8 row blocks (pf_gemm_i8_M128_RG8[_SILU]: I8_RASTER_G 8; the same sums): a launch
// over more than the 8 column blocks a wave holds in a row block (d1-Omni-2B's one launch over N).
inline std::string pf_gemm_i8_m128_rg8_variant(const std::string& v) { return "pf_gemm_i8_M128_RG8" + v.substr(10); }
// pf_gemm_i8's work-group rows (128: pf_gemm_i8_m128_variant, grid Mp / 128) for a linear of rotated K `Kq` and N
// columns at `Mp` rows (a multiple of 256): 128 at the linears and row counts where tools/probe/probe_i8_tile timed it
// at least 0.5 % under the 256-row form (card 0, 7 interleaved rounds, medians, the walk's slabs and the linear's own
// epilogue, every multiple of 256 rows up to 16384; a shape two linears share: where both were faster), else 256.
// Bit i of a mask is Mp = 256 (i + 1).
inline unsigned pf_gemm_i8_wg_m(unsigned Kq, unsigned N, unsigned Mp) {
  struct Row {
    unsigned K, N;
    unsigned long long rows;
  };
  static constexpr Row kM128[] = {
      // q4 Qwen4-35B-A3B, fn Qwen3.8-Flash-Next, q38 Qwen3.8-27B, ink Inkling, d1 d1-Omni-2B (card 1); tp: a
      // tensor-parallel card's half
      {2048, 12288, 0xfffffefdba48326full},   // q4.qkvz
      {4096, 2048, 0xffffff3efcf80c0full},   // q4.gdn_out / q4.o
      {2048, 9216, 0xfffffffff7dfbeefull},   // q4.qkvg
      {2048, 6144, 0xfffffffa48fc7f6full},   // q4tp.qkvz
      {2048, 2048, 0xfffffdbfe6fc7e0full},   // q4tp.gdn_out / q4tp.o
      {2048, 4608, 0xffffffffffbbfdffull},   // q4tp.qkvg
      {3072, 16384, 0xfffbfff7bffe7fafull},   // fn.qkvz
      {6144, 2560, 0xffffffff7fff7cffull},   // fn.gdn_out / fn.o
      {3072, 13312, 0xabfffffffffffdafull},   // fn.qkvg
      {3072, 8192, 0xfffffffffdff7befull},   // fntp.qkvz
      {3072, 2560, 0xfffffffdbfde76ffull},   // fntp.gdn_out / fntp.o
      {3072, 6656, 0xfffffffffffffeffull},   // fntp.qkvg
      {5120, 16384, 0xffffffffffb3ff5full},   // q38.qkvz
      {6144, 5120, 0xfffffffff37b766full},   // q38.out / q38.o
      {5120, 14336, 0xfffffffffdfeffc3ull},   // q38.qkv
      {5120, 34816, 0xffffbf000004768bull},   // q38.gate_up
      {17408, 5120, 0x001e00017200308full},   // q38.down
      {5120, 8192, 0xffffeeefff7ffe6full},   // q38tp.qkvz
      {3072, 5120, 0xffffffffffffff73ull},   // q38tp.out / q38tp.o
      {5120, 7168, 0xfffffffffffff9efull},   // q38tp.qkv
      {5120, 17408, 0x0101413bff9f736full},   // q38tp.gate_up
      {9216, 5120, 0x7fff290f7f7ffb0full},   // q38tp.down
      {2304, 3072, 0xfffffffffdfea481ull},   // ink.wq / ink.gate
      {2304, 1024, 0xfffffbffa37fcf0full},   // ink.wk / ink.wv
      {3072, 2304, 0xf7f7ef489d058409ull},   // ink.wo
      {2304, 384, 0xbf3b91c7ffff80ffull},   // ink.wr
      {2304, 1536, 0xffffffffcf888483ull},   // inktp.wq / inktp.gate
      {2304, 512, 0xfc3f907fffff00ffull},   // inktp.wk / inktp.wv
      {1536, 2304, 0xfffffffff1d7ac11ull},   // inktp.wo
      {2304, 192, 0xf9ffffffc000ffffull},   // inktp.wr
      {8192, 2048, 0x15fc2bffffff3173ull},   // d1.w2
  };
  if (Mp == 0 || Mp % 256 != 0 || Mp > 256u * 64u) return 256;
  for (const Row& r : kM128)
    if (r.K == Kq && r.N == N) return (r.rows >> (Mp / 256 - 1)) & 1u ? 128 : 256;
  return 256;
}

// --- a mixture-of-experts model's prefill (Qwen4-35B-A3B, Flash-Next, Kolibri-1) ---
// The router || shared-gate GEMV over the chunk: pf_gemv_bf16.cl (entry `pf_ab_proj`) at
// K = hidden, N = MoeDesc::router_n(), the {16, 16} tiling decode's gemv_bf16 binds there,
// so each row is bit-identical to decode's router GEMV (pf_gemv_bf16.cl's header).
inline std::string pf_moe_router_variant(unsigned hidden, unsigned router_n) {
  return "pf_moe_router_K" + std::to_string(hidden) + "_N" + std::to_string(router_n);
}
// pf_moe.cl's five entry points (gather, gather_i8, dequant_gu / _dn, combine), one
// binary per shape, named as moe.cl's decode binary is (kernels::moe_variant).
inline std::string pf_moe_variant(unsigned experts, unsigned top_k, unsigned hidden,
                                  unsigned inter) {
  return "pf_moe_E" + std::to_string(experts) + "_T" + std::to_string(top_k) + "_D" +
         std::to_string(hidden) + "_I" + std::to_string(inter);
}
// pf_moe_sort_mw.cl: the multi-work-group sort, pf_moe_hist / pf_moe_scan /
// pf_moe_scatter, at one (experts, top_k).
inline std::string pf_moe_sort_mw_variant(unsigned experts, unsigned top_k) {
  return "pf_moe_sort_mw_E" + std::to_string(experts) + "_T" + std::to_string(top_k);
}
// pf_moe_q4gemm.cl: the grouped GEMM read straight from the int4 blocks, at one expert
// block's K x N; SiLU epilogue (gate||up) or the plain bf16 one (down). Entry `pf_moe_q4gemm`.
// `table` (Flash-Next's expert tier): W is the layer's u64 table row (_TBL).
inline std::string pf_moe_q4gemm_variant(unsigned K, unsigned N, bool silu, bool table = false) {
  return "pf_moe_q4gemm_K" + std::to_string(K) + "_N" + std::to_string(N) + (silu ? "_SILU" : "") +
         (table ? "_TBL" : "");
}
// pf_moe_gemm.cl at one expert block's K x N: bf16 or int8 (h8), SiLU epilogue (gate||up)
// or the plain bf16 one (down). Entry `pf_moe_gemm`.
inline std::string pf_moe_gemm_variant(unsigned K, unsigned N, bool i8, bool silu) {
  return std::string("pf_moe_gemm") + (i8 ? "_i8" : "") + "_K" + std::to_string(K) + "_N" +
         std::to_string(N) + (silu ? "_SILU" : "");
}
// The host's mirror of pf_moe.cl's constants (its #defines; src/kernels/prefill/CMakeLists.txt
// passes TM). tests/kernels/pf_moe_ref.h reads them by name.
namespace pf_moe {
inline constexpr unsigned kTileM = 32;           // TM: rows per grouped-GEMM tile
inline constexpr unsigned kItemM = 64;           // MI: rows per fused-GEMM work item (pf_moe_sort_mw's items)
inline constexpr unsigned kQ4WgN = 256;          // columns per pf_moe_q4gemm work-group (16 NB WGN)
inline constexpr unsigned kQ4AixWgN = 1024;      // the _AIX gate||up's columns per work-group (WGN 32: all of N 1024)
inline constexpr unsigned kQ4AixMinRows = 2048;  // the _AIX gate||up replaces the gather + _SHX from this chunk up
                                                 // (faster from there, slower on short chunks)
inline constexpr unsigned kNone = 0xFFFFFFFFu;   // a padding tile's block / row's token
inline constexpr unsigned kHdrTiles = 0, kHdrSharedRow = 1, kHdrRows = 2, kHdrC = 3,
                          kHdrCount = 4;         // [kHdrCount + e]: expert e's rows
inline constexpr unsigned kGemmWgN = 256;        // columns per pf_moe_gemm work-group
inline constexpr unsigned kCombineWg = 256;      // pf_moe_combine's columns per work-group
// Header words: H_COUNT + experts + 1 (the shared expert's C), padded to 16.
inline constexpr unsigned hdr_words(unsigned experts) { return (kHdrCount + experts + 1 + 15) / 16 * 16; }
}  // namespace pf_moe

}  // namespace kernels
