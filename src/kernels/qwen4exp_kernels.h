#pragma once
#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <array>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/tp_kernels.h"
#include "model/qwen4exp.h"

// Qwen3.8-Flash-Next's decode binaries by name - the host half of the block in
// src/kernels/CMakeLists.txt, in its own header so kernels.h (shared with every branch in flight) is not
// edited. Every family-only binary is prefixed `q4_` and carries in its name every define its code depends
// on, so a host / device disagreement names a binary that does not exist and throws at capture. The reused
// kernels keep their own names (gemv_variant, gemv_bf16_variant, gemv_i8w_variant, attn_prep_variant,
// gdn_step_variant, embed_gather_variant, argmax_*_variant - kernels.h).
//
// The shapes are a shape set's (Q4Shapes below): Qwen3.8-Flash-Next's (model::qwen4exp(): hidden 2560 in 4
// hyper-connection streams, low rank 320; GDN 16 / 48 heads x 128 (Qwen3.8's gdn_step); QSA 24 q / 2 kv heads x 256
// with a 4 x 128 + 1 x 128 indexer, blocks of 4, the top 512; 512 experts top 10 x 640; PLE 16 heads x 160; vocab
// 248320), or another qwen4_exp model's widths that src/kernels/CMakeLists.txt's add_q4_shape_set builds. A capture
// finds its descriptor's set (shapes_of; runtime/qwen4exp/qwen4exp_capture.cc) - a synthetic checkpoint or --layers N
// differs only in its layer count.
//
// The source files (src/kernels/qwen4exp/):
//   q4_hc.cl              q4_hc_combine_norm, q4_hc_up_mix                    plain OpenCL C (up-mix _B: sub-groups)
//                         q4_hc_down_i8, q4_hc_slab_i8 (int8 form)  sub-groups / plain
//   q4_ple.cl             q4_ple_gather, q4_ple_block, q4_ple_check           plain OpenCL C
//   q4_qsa.cl             q4_qsa_prep, q4_qsa_score, q4_qsa_select            plain OpenCL C
//                         (_I4H: q4_qsa_score on sub-groups, int4 DPAS)
//   q4_qsa_attn.cl        q4_qsa_attn, q4_qsa_reduce (flash, sub-groups)       card only
//   q4_moe.cl             q4_route, q4_moe_gate_up, q4_moe_down               block reads under
//                                                                             cl_intel_subgroups, plain otherwise
// and prep.cl's prep_gated_head at -DGDN_GATE_SIGMOID=1 (the `_SIG` binary; every existing prep.cl binary's
// command line and preprocessed source unchanged - commit 6499948's rule).
//
// Every sigmoid / SiLU in the q4_ kernels (and in prep_gated_head _SIG) is 1 / (1 + exp_torch(-x)) /
// x / (1 + exp_torch(-x)): exp_torch is Sleef's expf u10 step for step (torch's Vectorized<float>::exp,
// tests/kernels/eager_attn_ref.h's), so a kernel and its host twin (tests/kernels/qwen4exp_ref.h) agree bit for bit and
// both sit on torch's own value.
namespace kernels::qwen4exp {

// --- the family's shapes (model::qwen4exp(); the capture checks the descriptor against them) ------------------
inline constexpr unsigned kHidden = 2560, kHc = 4, kHcN = 10240, kHcLow = 320, kHcDownN = 336;
inline constexpr unsigned kQHeads = 24, kKvHeads = 2, kHd = 256, kQkvgN = 13312, kQN = 6144;
inline constexpr unsigned kIdxHeads = 4, kIdxDim = 128, kIdxN = 640, kBlock = 4, kTopBlocks = 512;
inline constexpr unsigned kExperts = 512, kTopK = 10, kInter = 640, kRouterN = 528;
inline constexpr unsigned kPleHeads = 16, kPleDim = 160, kPleKvN = 12800;
inline constexpr unsigned kVocab = 248320, kVocabUsed = 248077, kPleEos = 248044;
inline constexpr unsigned kGdnHeads = 48, kGdnHd = 128, kQkvzN = 16384, kGdnZN = 6144, kAbN = 128;
// partial RoPE over the first 64 dims (q4_qsa.cl and attn.cl ROT_HALF 32); the GDN conv's 4 taps (gdn_step.cl,
// pf_gdn_conv.cl)
inline constexpr unsigned kRopeDims = 64, kConvTaps = 4;

// --- the device-side constants -----------------------------------------------------------------------------
inline constexpr unsigned kTailSlots = 8;     // the open block's raw keys, slot p % 8 (4 would let
                                              // a 4-row launch overwrite a completing row's keys)
inline constexpr unsigned kListMax = 2052;    // 2048 + 3 tail + 1: the positions a row may attend (<= 2051)
inline constexpr unsigned kListRow = 2064;    // u32 words of one row's list: positions [0, count), the count at
                                              // word kCountWord, padding to 64 B (8256 B)
inline constexpr unsigned kCountWord = kListMax;
inline constexpr unsigned kPleRing = 16;      // the PLE id ring and conv ring: slot p % 16 (rows p - 3, p - 6, p - 9)
inline constexpr unsigned kScoreWg = 256, kSelectWg = 1024, kAttnTgt = 32, kRouteLanes = 256;
// kPfHcWg: q4_hc_combine_norm's work-group at M >= 2048 (q4_hc.cl HC_SG: two sub-groups a (stream, row))
inline constexpr unsigned kPfHcWg = 32;
inline constexpr unsigned kHcWg = 256, kUpMixWg = 64, kPrepWg = 128, kPleWg = 160, kPleBlockWg = 256;
// the int8 up-mix's work-group at M rows: at one row 64 lanes (4 streams x 16 columns) x UP_KSL sub-groups splitting
// the low rank's k-groups (up_mix_ksl: 5 of Flash-Next's 10), at the verify rows kUpMixWg (src/kernels/CMakeLists.txt);
// the bf16 _B comparison form kUpMixWg
inline constexpr unsigned kAttnWg = 256, kPleCheckWg = 64;
// q4_moe K splits, Flash-Next's; the CPU expert route (src/cpu/expert_q4.cc) sums in this order, bitwise.
inline constexpr unsigned kUpKs = 4, kDnKs = 2;
inline constexpr unsigned kArgmaxChunk = 1024, kArgmaxWg = 256, kEmbedWg = 256;
inline constexpr unsigned kSlots = kTopK + 1;     // 10 routed + the shared expert (slot 10)
inline constexpr unsigned kAttnPart = kHd + 2;    // {mx, sm, acc[256]} per (q head, slice, row)
inline constexpr unsigned kPleConsts = 3 + 2 * kPleHeads;   // u64: multipliers [3], sizes [16], offsets [16]

// --- the shape sets ------------------------------------------------------------------------------------------------
// A shape set is the values the q4_ binaries bake (src/kernels/qwen4exp/*.cl's #ifndef defaults are Flash-Next's) and
// src/kernels/CMakeLists.txt's add_q4_shape_set builds at; a descriptor runs on the set its config.json's widths are
// (shapes_of). A set's binary names carry the shapes that differ from Flash-Next's, per source (qsa_tag: q4_qsa's
// _H<heads>); Flash-Next's own names carry none.
struct Q4Shapes {
  const char* name;
  unsigned hidden, hc, hc_low, q_heads, kv_heads, head_dim, gdn_k_heads, gdn_v_heads, idx_heads, idx_dim;
  unsigned experts, top_k, inter, ple_heads, ple_dim, vocab;
  unsigned dense = 0;   // a dense model's intermediate_size (experts, top_k, inter 0); 0 on a MoE set
  bool gate_silu = false;   // the GDN output gate: silu (prep_gated_head / pf_gated_head _OB), else sigmoid (_SIG)
  // q4_moe's / q4_moe_union's in-work-group K splits (UP_KS / DN_KS: src/kernels/CMakeLists.txt's add_q4_shape_set)
  unsigned moe_up_ks = kUpKs, moe_dn_ks = kDnKs;
  // The wide lists' row count whose MoE finish (tp: and tp_sum) runs the next normed combine in its own launch
  // (HC_TAIL, qwen4exp/q4_hc_tail.h, the same bits); 0: never. It is faster at q4m's 16 rows only: slower at 5-8 rows
  // on both models, on Flash-Next at 16, and on q4m's 32-row list, so no other tail is built.
  unsigned hc_tail_rows = 0;
  // the target's attention and indexer preps take three rotary positions a token (M-RoPE: mrope.h, a request's images):
  // they bind the _MR twins (mr_tag). Only a set's kMropeSets form, what shapes_of gives a descriptor with a vision
  // tower loaded (model::Qwen4ExpDesc::mrope); the sets below bind the plain binaries.
  bool mrope = false;
  constexpr unsigned idx_n() const { return (idx_heads + 1) * idx_dim; }
  // The derived widths (model::Qwen4ExpDesc's, GDN heads x 128): 10240, 16384, 13312, 6144, 12800 at Flash-Next's.
  constexpr unsigned hc_n() const { return hc * hidden; }
  constexpr unsigned qkvz_n() const { return (2 * gdn_k_heads + gdn_v_heads) * 128 + gdn_v_heads * 128; }
  constexpr unsigned qkvg_n() const { return 2 * q_heads * head_dim + 2 * kv_heads * head_dim; }
  constexpr unsigned z_n() const { return gdn_v_heads * 128; }   // out_proj's K = o_proj's (q heads x head dim)
  constexpr unsigned ple_e() const { return ple_heads * ple_dim; }
  constexpr unsigned ple_kv_n() const { return hc_n() + hidden; }
  constexpr unsigned slots() const { return top_k + 1; }
};
inline constexpr Q4Shapes kFlashNext{"qwen3.8-flash-next", kHidden, kHc, kHcLow, kQHeads, kKvHeads, kHd, 16, kGdnHeads,
                                     kIdxHeads, kIdxDim, kExperts, kTopK, kInter, kPleHeads, kPleDim, kVocab};
// q4d: the dense Qwen4 (model_type qwen4) at Qwen3.8-27B's hidden 5120, attention 24 / 4, GDN 16 / 48, intermediate
// 17408, with the class's 16 x 256 indexer and 4 / 640 hyper-connections, no PLE, the silu output gate
// (tools/testdata/q4d.config.json).
inline constexpr Q4Shapes kQwen4Dense{"q4d", 5120, 4, 640, 24, 4, 256, 16, 48, 16, 256, 0, 0, 0, 0, 0, kVocab, 17408, true};
// q4m: Qwen4-MoE at Qwen4-35B-A3B's widths - hidden 2048, attention 16 / 2, GDN 16 / 32, 256 experts
// top 8 x 512, hyper-connections 4 / 256, PLE 16 x 128, Flash-Next's 4 x 128 indexer, the sigmoid gate
// (tools/testdata/q4m.config.json).
// Its MoE K splits 2 / 1 (bitwise q4ref at each split).
inline constexpr Q4Shapes kQwen4Moe{"q4m", 2048, 4, 256, 16, 2, 256, 16, 32, 4, 128, 256, 8, 512, 16, 128, kVocab, 0, false, 2, 1, 16};
inline constexpr const Q4Shapes* kShapeSets[] = {&kFlashNext, &kQwen4Dense, &kQwen4Moe};
// The sets whose checkpoints ship a vision tower (Flash-Next, q4m) with their M-RoPE twins bound: kShapeSets' order,
// null where a set builds none (q4d).
inline constexpr Q4Shapes with_mrope(Q4Shapes s) {
  s.mrope = true;
  return s;
}
inline constexpr Q4Shapes kFlashNextMr = with_mrope(kFlashNext), kQwen4MoeMr = with_mrope(kQwen4Moe);
inline constexpr const Q4Shapes* kMropeSets[] = {&kFlashNextMr, nullptr, &kQwen4MoeMr};
// `sh` is set `s` in either form (kShapeSets' or kMropeSets'): a set's name is its identity.
inline constexpr bool is_set(const Q4Shapes& sh, const Q4Shapes& s) { return std::string_view(sh.name) == s.name; }
// The HC down||inject rows (the low rank + the 4 inject rows, padded to 16-column tiles): 336 at Flash-Next's, 272 at
// q4m's 256, 656 at q4d's 640.
inline constexpr unsigned hc_down_rows(const Q4Shapes& s) { return (s.hc_low + s.hc + 15) / 16 * 16; }
// UP_KSL: the one-row up-mix's sub-groups over the low rank's 32-k groups - 5 of Flash-Next's 10, 4 of q4m's 8
inline constexpr unsigned up_mix_ksl(const Q4Shapes& s) { return s.hc_low / 32 % 5 == 0 ? 5 : 4; }
// up_mix_kr: the verify rows a work-group of the up-mix at M (_KR<kr>_A: every k-group its own sub-groups, the rows'
// chains side by side, the activations q4_hc_down_i8 _A wrote; grid (hidden / 16, M / kr)), 0: one work-group of
// kUpMixWg a row. Bitwise at every split. The 2..4-row lists take a work-group a row; at 16 rows sixteen a
// work-group (grid (hidden / 16, 1)) with the down's eight (hc_down_i8_mr).
// At 32 and 64 rows (a tp card's list over eight and sixteen requests) the 16-row form two and four times (grid
// (hidden / 16, M / 16)): each row bitwise its 16-row list's.
inline constexpr unsigned up_mix_kr(unsigned M) {
  return M >= 5 && M <= 8 ? 8 : M == 16 || M == 32 || M == 64 ? 16 : 0;
}
// The _KR forms' sub-groups over the low rank's 32-k groups: one a group up to 16 groups (a work-group of 1024, the
// card's largest), else one every two groups - q4d's 20 groups in 10 sub-groups (a work-group of 640; 20 would be
// 1280). Each row's chain is summed in group order whatever the split, so the bits are the one-row form's.
inline constexpr unsigned up_mix_kr_ksl(const Q4Shapes& s) {
  return s.hc_low / 32 <= 16 ? s.hc_low / 32 : s.hc_low / 64;
}
inline constexpr unsigned up_mix_wg(unsigned M, const Q4Shapes& s) {
  return M == 1 ? kUpMixWg * up_mix_ksl(s) : up_mix_kr(M) ? kUpMixWg * up_mix_kr_ksl(s) : kUpMixWg;
}
inline constexpr unsigned up_mix_groups(unsigned M) { return up_mix_kr(M) ? (M + up_mix_kr(M) - 1) / up_mix_kr(M) : M; }
inline constexpr unsigned up_mix_wg(unsigned M) { return up_mix_wg(M, kFlashNext); }
static_assert(hc_down_rows(kFlashNext) == kHcDownN && hc_down_rows(kQwen4Moe) == 272 && up_mix_wg(1) == kUpMixWg * 5 &&
              up_mix_wg(1, kQwen4Moe) == kUpMixWg * 4);
static_assert(hc_down_rows(kQwen4Dense) == 656 && up_mix_wg(1, kQwen4Dense) == kUpMixWg * 5 &&
              up_mix_wg(16, kFlashNext) == kUpMixWg * 10 && up_mix_wg(16, kQwen4Moe) == kUpMixWg * 8 &&
              up_mix_wg(16, kQwen4Dense) == kUpMixWg * 10);
static_assert(kFlashNext.idx_n() == kIdxN);
static_assert(kFlashNext.hc_n() == kHcN && kFlashNext.qkvz_n() == kQkvzN && kFlashNext.qkvg_n() == kQkvgN &&
              kFlashNext.z_n() == kGdnZN && kFlashNext.ple_kv_n() == kPleKvN && kFlashNext.ple_e() == kHidden);
// out_variant names GDN out_proj and QSA o_proj by one K: equal in every set (6144; 4096 at q4m)
static_assert(kQwen4Moe.z_n() == kQwen4Moe.q_heads * kQwen4Moe.head_dim &&
              kQwen4Dense.z_n() == kQwen4Dense.q_heads * kQwen4Dense.head_dim);
// The set whose widths are d's, or nullptr (the config is no built set); with d.mrope (a vision tower loaded) its
// kMropeSets form where it has one.
inline const Q4Shapes* shapes_of(const model::Qwen4ExpDesc& d) {
  for (size_t i = 0; i < std::size(kShapeSets); ++i) {
    const Q4Shapes* s = kShapeSets[i];
    if (d.hidden == s->hidden && d.hc == s->hc && d.hc_low == s->hc_low && d.q_heads == s->q_heads &&
        d.kv_heads == s->kv_heads && d.head_dim == s->head_dim && d.gdn_k_heads == s->gdn_k_heads &&
        d.gdn_v_heads == s->gdn_v_heads && d.idx_heads == s->idx_heads && d.idx_dim == s->idx_dim &&
        d.experts == s->experts && d.top_k == s->top_k && d.moe_inter == s->inter && d.shared_inter == s->inter &&
        d.ple_heads == s->ple_heads && d.ple_dim == s->ple_dim && d.vocab == s->vocab && d.dense_inter == s->dense &&
        d.gate_silu == s->gate_silu)
      return d.mrope && kMropeSets[i] ? kMropeSets[i] : s;
  }
  return nullptr;
}
// As shapes_of, throwing when d is no built set.
inline const Q4Shapes& shapes(const model::Qwen4ExpDesc& d) {
  if (const Q4Shapes* s = shapes_of(d)) return *s;
  throw std::runtime_error(d.name + ": its widths (hidden " + std::to_string(d.hidden) + ", " + std::to_string(d.q_heads) +
                           " / " + std::to_string(d.kv_heads) + " heads, indexer " + std::to_string(d.idx_heads) + " x " +
                           std::to_string(d.idx_dim) + ", " + std::to_string(d.experts) + " experts top " +
                           std::to_string(d.top_k) + " x " + std::to_string(d.moe_inter) +
                           ") are no built shape set; add one with add_q4_shape_set in src/kernels/CMakeLists.txt");
}
// q4_qsa's name tag: "" at Flash-Next's 4 x 128, else "_H<heads>" (+ "D<dim>" off 128).
inline std::string qsa_tag(const Q4Shapes& s) {
  if (s.idx_heads == kIdxHeads && s.idx_dim == kIdxDim) return "";
  return "_H" + std::to_string(s.idx_heads) + (s.idx_dim == kIdxDim ? "" : "D" + std::to_string(s.idx_dim));
}
// "_MR" on a set with M-RoPE: the target's attn_prep, indexer prep and prompt-pass writers (attn.cl / kv8.cl /
// pf_attn_prep.cl / q4_qsa.cl at -DMROPE; the prompt pass's also MROPE_ROWS). The MTP head's own writers (attn_prep _S1,
// the _KVO prompt writer, the indexer's prompt-pass prep) stay at index positions and carry no tag.
inline std::string mr_tag(const Q4Shapes& s) { return s.mrope ? "_MR" : ""; }
// The other sources' tags (src/kernels/CMakeLists.txt's add_q4_shape_set): q4_hc / q4_mtp / the HC fin "_D<hidden>"
// (+ "L<low rank>" off 320), q4_ple / q4_pf_ple "_D<hidden>P<heads>x<dim>", the decode attention "_Q<q>KV<kv>" - each ""
// at Flash-Next's shapes.
inline std::string hc_tag(const Q4Shapes& s) {
  if (s.hidden == kHidden && s.hc_low == kHcLow) return "";
  return "_D" + std::to_string(s.hidden) + (s.hc_low == kHcLow ? "" : "L" + std::to_string(s.hc_low));
}
inline std::string ple_tag(const Q4Shapes& s) {
  return s.hidden == kHidden && s.ple_heads == kPleHeads && s.ple_dim == kPleDim
             ? ""
             : "_D" + std::to_string(s.hidden) + "P" + std::to_string(s.ple_heads) + "x" + std::to_string(s.ple_dim);
}
inline std::string attn_tag(const Q4Shapes& s) {
  return s.q_heads == kQHeads && s.kv_heads == kKvHeads
             ? ""
             : "_Q" + std::to_string(s.q_heads) + "KV" + std::to_string(s.kv_heads);
}
inline constexpr unsigned router_n(const Q4Shapes& s) { return (s.experts + 1 + 15) / 16 * 16; }   // 528, 272
// q4_route's lanes: two experts a lane while that leaves top_k + 1 sub-groups of 16 for the threshold, else one
// (ROUTE_EPL 1: 256 experts top 8 run 256 lanes).
inline constexpr unsigned route_lanes(const Q4Shapes& s) { return s.experts / 2 / 16 > s.top_k ? s.experts / 2 : s.experts; }
static_assert(route_lanes(kFlashNext) == kRouteLanes && route_lanes(kQwen4Moe) == 256 && router_n(kFlashNext) == kRouterN);

// The slots (top_k + 1) and the expert width are the shape set's (Flash-Next's in the comments).
inline constexpr unsigned moe_gate_up_wg(const Q4Shapes& sh = kFlashNext) { return 64 * sh.moe_up_ks; }   // 256
inline constexpr unsigned moe_down_wg(const Q4Shapes& sh = kFlashNext) { return 16 * sh.slots() * sh.moe_dn_ks; }   // 352
inline constexpr unsigned moe_down_union_wg(const Q4Shapes& sh = kFlashNext) { return 16 * sh.slots(); }   // 176: q4_moe_union.cl
inline constexpr unsigned moe_gate_up_groups(const Q4Shapes& sh = kFlashNext) {   // 220
  return sh.slots() * (2 * sh.inter / 16 / 4);
}
static_assert(moe_down_wg() == 16 * kSlots * kDnKs && moe_gate_up_groups() == kSlots * (2 * kInter / 16 / 4));
inline constexpr unsigned argmax_groups() { return (kVocab + kArgmaxChunk - 1) / kArgmaxChunk; }   // 243

// The route row q4_route writes and the MoE kernels read (q4_moe.cl R_*), u32 words per (layer, row).
namespace route {
inline constexpr unsigned kWords = 32;
inline constexpr unsigned kIds = 0;         // 10 ids in RANK order (descending p, ties to the lower id): the
                                            // combine's order (grouped_mm's topk slot order)
inline constexpr unsigned kWeights = 16;    // fp32 bits of the bf16 renormalised weight, slot order
inline constexpr unsigned kSharedGate = 26; // fp32 bits of rne(sigmoid(rne(shared gate logit)))
inline constexpr unsigned kP10 = 27, kP11 = 28;   // diagnostics: p of rank 9 and of rank 10 (the first not taken)
}  // namespace route

// What a q4_hc_combine_norm folds into H before the norm (the pending H = H0 + y (x) inj of
// the block before, vLLM's fusion).
//   Embed   layer 0: H = the embedding row repeated into the 4 streams (nothing pending)
//   Slices  the mixer's GEMV split-K slices: y = rne(sum_s slices[s]) (S 4 int4, S 1 bf16)
//   Y       the MoE block's bf16 output
//   None    nothing pending (H materialised: after the PLE block, or the hand-off's landing)
//   Halves  a tensor-parallel MoE block's two bf16 partials: y = rne(sum_s f32(slices[s])) (S 2)
enum class HcSrc { Embed, Slices, Y, None, Halves };
inline std::string m_(unsigned M) { return "_M" + std::to_string(M); }
// "q4_hc_combine_norm_M1_E" | "_S4" | "_S1" | "_Y" | "_X" | "_B2", + "_NN" without the norm (combine only).
// `t0`: the decode rows' form before the two-barrier sum (q4_hc.cl HC_TREE 0), "_T0" (--bench-hc-norm-tree's).
inline std::string hc_combine_norm_variant(unsigned M, HcSrc src, unsigned S, bool norm, const Q4Shapes& sh = kFlashNext,
                                           bool t0 = false) {
  std::string v = "q4_hc_combine_norm" + m_(M);
  switch (src) {
    case HcSrc::Embed: v += "_E"; break;
    case HcSrc::Slices: v += "_S" + std::to_string(S); break;
    case HcSrc::Y: v += "_Y"; break;
    case HcSrc::None: v += "_X"; break;
    case HcSrc::Halves: v += "_B" + std::to_string(S); break;
  }
  return (norm ? v : v + "_NN") + (t0 ? "_T0" : "") + hc_tag(sh);
}
// "q4_hc_up_mix_M1_I_Q8_B" (a gated residual: 320 + 4 inject rows) | "q4_hc_up_mix_M1_Q8_B" (the final mixer) over the
// int8 up tiles (`hc8` false: "_B" over bf16 tiles, qwen4exp_kernels_test's comparison form). _B
// the weights by sub-group block reads, one work-group a row at every M. Grid (hidden / 16, M).
// At up_mix_kr(M) rows a work-group "_Q8_B_KR8_A" (the int8 form; work-group up_mix_wg, grid (hidden / 16,
// up_mix_groups(M))). `act1`: the one-row form reading the down's activations, "_Q8_B_A" (up_mix_act).
inline std::string hc_up_mix_variant(unsigned M, bool inject, bool hc8 = true, const Q4Shapes& sh = kFlashNext,
                                     bool act1 = false) {
  return "q4_hc_up_mix" + m_(M) + (inject ? "_I" : "") + (hc8 ? "_Q8_B" : "_B") +
         (hc8 && up_mix_kr(M) ? "_KR" + std::to_string(up_mix_kr(M)) + "_A" : hc8 && act1 ? "_A" : "") + hc_tag(sh);
}
// Whether the lists' down writes the up-mix's activations (_A) at M: at up_mix_kr's rows, and at one row on Flash-Next's
// gated residuals (bitwise the raw-sum pair; it takes the up-mix's 320 SiLUs out of its 160 work-groups). The other
// shape sets and the final mixer keep the raw sums at one row.
inline bool up_mix_act(unsigned M, bool inject, const Q4Shapes& sh) {
  return up_mix_kr(M) || (M == 1 && inject && hc_tag(sh).empty());
}
// the int8 down||inject GEMV in gemv_bf16's place (its arguments, grid N / 16): "q4_hc_down_i8_M1_N336_KS32".
// KS: the sub-groups splitting a tile's K (DN_KS; its slice and merge order is
// judged). `act` (_A; the lists' at up_mix_kr's rows): it writes the up-mix's activations (the 320 SiLUs and
// the 4 inject values) in place of the raw sums, sub-group m row m's. The kernel bakes K = 4 x hidden: a shape set's
// carries its _D<hidden>.
inline constexpr unsigned kHcDownI8Ks = 32;
inline constexpr unsigned hc_down_i8_wg() { return 16 * kHcDownI8Ks; }
// `mr` (_R<mr>, 0: none): a work-group mr of the M rows, grid (N / 16, M / mr) - bitwise the one-group build.
// hc_down_i8_mr: the lists' split at M. The one-group build is N / 16 = 16..21 work-groups each looping over every
// row. Two rows a work-group at 4 and 6 rows, four at 8, eight at 16 (the down sums on the DPAS); 5 and 7 rows and
// the other M take the one-group build, faster there.
// At 32 and 64 rows the same eight a work-group (four and eight of them).
inline constexpr unsigned hc_down_i8_mr(unsigned M) {
  return M == 4 || M == 6 ? 2 : M == 8 ? 4 : M == 16 || M == 32 || M == 64 ? 8 : 0;
}
// Every build with at most 8 rows a work-group sums on the bf16 DPAS (q4_hc.cl DN_DPAS), at every row count, so a
// row's bits do not depend on the list. `sc`: the scalar chain's _SC build (qwen4exp_kernels_test --bench-hc-dpas).
inline std::string hc_down_i8_variant(unsigned M, bool inject, bool act = false, const Q4Shapes& sh = kFlashNext,
                                      unsigned mr = 0, bool sc = false) {
  return "q4_hc_down_i8" + m_(M) + "_N" + std::to_string(inject ? hc_down_rows(sh) : sh.hc_low) + "_KS" +
         std::to_string(kHcDownI8Ks) + (act ? "_A" : "") + (mr ? "_R" + std::to_string(mr) : "") + (sc ? "_SC" : "") +
         hc_tag(sh);
}
// q4_ple.cl: the gather by the table's scale dtype (bf16 the default file), the block, the check. `staged`: the q
// rows the host staged (--n-gram-location ssd, _ST; bf16 scales only).
// `pf`: the prefill form (_PF, before the staged tag and the shape tag).
inline std::string ple_gather_variant(unsigned M, bool bf16_scale, bool staged = false, const Q4Shapes& sh = kFlashNext,
                                      bool pf = false) {
  return "q4_ple_gather" + m_(M) + (bf16_scale ? "_BF16" : "_F32") + (pf ? "_PF" : "") + (staged ? "_ST" : "") +
         ple_tag(sh);
}
inline std::string ple_block_variant(unsigned M, const Q4Shapes& sh = kFlashNext) { return "q4_ple_block" + m_(M) + ple_tag(sh); }
// q4_ple_check lives in every q4_ple binary; the engine binds the gather's.
inline std::string ple_check_variant(bool bf16_scale, const Q4Shapes& sh = kFlashNext) {
  return ple_gather_variant(1, bf16_scale, false, sh);
}
// q4_expert_check.cl: the expert tier's load check, one binary; WG 64.
inline std::string expert_check_variant() { return "q4_expert_check"; }
inline constexpr uint32_t kExpertCheckWg = 64;
// The indexer scores in int4 x int4 on DPAS after the 128-point Hadamard (`_I4H`, QSA_I4H=1) in every decode, verify, draft
// and prefill binary. The bf16 form (no suffix) is built for the kernel test's and bench's reference only: `bf16` selects it.
// A block's slot in the indexer cache is the packed key alone - nibbles [64] then two fp32 scales: kI4KeySlot bytes (a
// set at 256 dims: 144, runtime::qwen4exp::idx_key_slot_bytes) - and a query row's packed heads sit in idx_q's fp32 row
// footprint (kI4RowBytes at Flash-Next's 4 heads: idx_heads x 512).
inline constexpr unsigned kI4KeySlot = kIdxDim / 2 + 8, kI4RowBytes = kIdxHeads * kIdxDim * 4;
// q4_qsa.cl's three kernels are one binary per M (prep, score, select: attn.cl's arrangement); a shape set's indexer
// heads tag it before the form ("q4_qsa_M1_T512_W1024_H8_I4H").
inline std::string qsa_variant(unsigned M, bool bf16 = false, const Q4Shapes& s = kFlashNext) {
  return "q4_qsa" + m_(M) + "_T" + std::to_string(kTopBlocks) + "_W" + std::to_string(kSelectWg) + qsa_tag(s) +
         (bf16 ? "" : mr_tag(s) + "_I4H");
}
// The deep select (q4_qsa.cl's q4_qsa_cand + q4_qsa_select_cand, decode and verify rows, and prompt-pass chunks of at
// most kPfSelDeepRows rows): SEL_G slices a row, each slice's top kTopBlocks + 1 kept; a row's candidates kSelCandRow
// u32 words (keys, then blocks) after the score rows; rows that see fewer than kSelDeep blocks keep the plain select.
// Past kPfSelDeepRows rows the plain select is faster.
inline constexpr unsigned kSelG = 16, kSelCandRow = 2 * kSelG * (kTopBlocks + 1), kSelDeep = 2 * kSelG * (kTopBlocks + 1);
inline constexpr unsigned kPfSelDeepRows = 64;
// "q4_qsa_attn_M1_T32" (q4_qsa_attn + q4_qsa_reduce).
inline std::string qsa_attn_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return "q4_qsa_attn" + m_(M) + "_T" + std::to_string(kAttnTgt) + attn_tag(sh);
}
// `handoff` (_HO): the CPU route's layers - the route also writes the hand-off's host copies of x and the route
inline std::string route_variant(unsigned M, const Q4Shapes& sh = kFlashNext, bool handoff = false) {
  return "q4_route" + m_(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_N" +
         std::to_string(router_n(sh)) + "_L" + std::to_string(route_lanes(sh)) + (handoff ? "_HO" : "");
}
// The shared expert's form: int4 layout-1 blocks (_SH4: the model's layers) or bf16 gemv_bf16 tiles (_SHB: the MTP
// head's layer, loader::q4_mtp_desc - built at M = 1, direct only: the draft step).
// `table` (the expert tier): w is the layer's u64 table row (_TBL). `union_read`
// (q4_moe_union.cl: _U): each distinct expert read once for every row that chose it - the same entry points,
// arguments, grids and bits as the per-row binary at M rows.
// cpu (the table form): the host-RAM experts the CPU computes (q4_moe.cl / q4_moe_union.cl CPU_ROUTE).
// Whether one card's one-row lists (the plain step, verify(0)) bind the union read too: a shape set's 2..4-row lists
// take gate||up on the DPAS (q4_moe_union.cl U_DPAS, not the scalar chain's sum order), so its one row does as well
// and a row's bits do not depend on the list (q4m: the plain step's MoE parted a row from the 2..8-row lists' about
// every 30 positions; under tp its 8-row lists' up to 0.09 cosine distance). Not Flash-Next: its host experts' CPU
// route (qwen4exp_cpu_experts.h) is the scalar chain's bits, so on the DPAS a row would depend on which experts the
// CPU took (a timing split; one 4-row list's rows parted from the plain steps' 0.041 cosine distance under tp), and
// its one row is the per-row q4_moe.cl.
inline constexpr bool moe_union_one_row(const Q4Shapes& sh) { return sh.experts != 0 && !is_set(sh, kFlashNext); }
// Whether the 8- and 16-row lists' planned MoE (wide_moe_variant, tp_wide_moe_variant) is the rows form's scalar chain
// (q4_moe_union.cl PL_ROWS without PL_DPAS, its grids' y x kRowsMoeChunks) instead of the DPAS: the shape set whose
// one row and 2..4-row lists keep the scalar chain (Flash-Next, above), so a row's bits do not depend on the list (on
// the DPAS its tp 5..8-row lists' rows parted from the plain steps' up to 0.0169 cosine distance on code, an id moved
// in 64 steps).
inline constexpr bool wide_moe_scalar(const Q4Shapes& sh) { return sh.experts != 0 && !moe_union_one_row(sh); }
inline std::string moe_variant(unsigned M, bool shared_bf16, bool table = false, bool union_read = false,
                               bool cpu = false, const Q4Shapes& sh = kFlashNext) {
  return "q4_moe" + m_(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden) + "_I" + std::to_string(sh.inter) + (shared_bf16 ? "_SHB" : "_SH4") +
         (table ? "_TBL" : "") + (union_read ? "_U" : "") + (cpu ? "_CPU" : "");
}
// the GDN gated head at the set's gate: prep.cl's sigmoid build (_SIG), or Qwen3.8's silu one (+ _GK<k>V<v>
// off 16 / 48)
inline std::string gated_head_q4_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return prep_gated_head_variant(M, sh.gdn_k_heads, sh.gdn_v_heads) + (sh.gate_silu ? "" : "_SIG");
}

// a tensor-parallel card's decode binaries (model::q4_tp_card's shapes; src/kernels/CMakeLists.txt's
// tensor-parallel block, add_q4_shape_set_tp for a shape set): the MoE at the half width (320 at Flash-Next's) with the
// card's fp32 partial (MOE_TP_PART, DN_KS 1), the GDN at half the heads (Qwen3.8's card 8 / 24), QSA at half the q / kv
// heads (12 / 1), tp_sum at the hidden width (FOLD_G hidden / 128; S the local slices) after the send-folded out_proj /
// o_proj gemv. `sh` is the model's set.
inline constexpr unsigned tp_inter(const Q4Shapes& sh = kFlashNext) { return sh.inter / 2; }
inline constexpr unsigned kTpInter = tp_inter();
// The decode and verify lists' MoE on a card (M 1..4): q4_moe_down keeps each slot's partial on the card (MOE_TP_LOCAL,
// fp32 [slots][M][hidden]) and q4_moe_finish_mail (bound from the per-row binary) crosses each card's combine through
// the mailbox (tp_mail.h), as the wide lists do - one binary for both cards (the rank is the mail kernel's argument).
// cpu (under tp, _TBL only): the card's host-RAM half experts computed on the CPU (q4_moe.cl CPU_ROUTE).
// x3: an int3 layer's binary (_X3: EXP_BITS 3 with the rotated inputs, q4_exp_rot.cl; no CPU route).
inline std::string tp_moe_mail_variant(bool table, unsigned M = 1, bool union_read = false, bool cpu = false,
                                       const Q4Shapes& sh = kFlashNext, bool x3 = false) {
  return "q4_moe_M" + std::to_string(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden) + "_I" + std::to_string(tp_inter(sh)) + "_SH4" + (table ? "_TBL" : "") + "_TP_L" +
         (union_read ? "_U" : "") + (cpu ? "_CPU" : "") + (x3 ? "_X3" : "");
}
// The W8A16 export's binary of an int4 name: every expert binary (q4_moe.cl / q4_moe_union.cl, pf_moe_q4gemm.cl,
// pf_moe_i8.cl) built with EXP_BITS 8 is the name + "_X8"; the dense linears' names carry their layout (4) already.
// Applied where an int8 model's lists are made and its kernels bound (desc.forms.int8()); a name that has it keeps it
// (the tp lists' names come _X8 already, and the capture's check passes them through again with the ones it adds).
inline std::string x8_variant(const std::string& n) {
  const bool expert = n.starts_with("q4_moe_M") || n.starts_with("pf_moe_q4gemm_") || n.starts_with("pf_moe_i8gu_") ||
                      n.starts_with("pf_moe_i8dn_");
  return expert && !n.ends_with("_X8") ? n + "_X8" : n;
}
inline std::vector<std::string> x8_variants(std::vector<std::string> v, bool int8) {
  if (int8)
    for (std::string& n : v) n = x8_variant(n);
  return v;
}
// The int3 routed experts' input rotations (q4_exp_rot.cl): x before gate||up ("q4_rot_x_D2560", any rows), the SwiGLU
// rows before the down in place - one card's ("q4_rot_h_M1_I640") or a tp card's half with its block across the cut
// finished through the cards' rotation mailboxes ("q4_rot_h_M1_I320_TP").
// The wide and rows forms' int3 binaries are their names + "_X3" (q4_moe_union.cl EXP_BITS 3).
inline std::string rot_x_variant(const Q4Shapes& sh = kFlashNext) { return "q4_rot_x_D" + std::to_string(sh.hidden); }
inline std::string rot_h_variant(unsigned M, bool tp, const Q4Shapes& sh = kFlashNext) {
  return "q4_rot_h_M" + std::to_string(M) + "_I" + std::to_string(tp ? tp_inter(sh) : sh.inter) + (tp ? "_TP" : "");
}
// The int8 prompt pass's x rotation ending in the 64-k group quantiser, from the fin's fp32 x ("q4_rot_x_quant_D2560",
// q4_exp_rot.cl ROT_Q64; runtime/prefill/fp32_operands.h)
inline std::string rot_x_quant_variant(const Q4Shapes& sh = kFlashNext) {
  return "q4_rot_x_quant_D" + std::to_string(sh.hidden);
}
inline constexpr unsigned kRotBlock = 128;     // q4_exp_rot.cl RB: one sub-group a block
inline constexpr unsigned kRotTpGroups = 3;    // ROT_TP: the card's two whole blocks and its half block a row
// The MoE link's landing chunks (tp_moe_layout; its data words are the M-row lists' mailbox).
inline constexpr unsigned tp_moe_fold_g(const Q4Shapes& sh = kFlashNext) { return sh.hidden / 16; }
inline constexpr unsigned kTpMoeFoldG = tp_moe_fold_g();   // 160
inline constexpr unsigned tp_moe_gate_up_groups(const Q4Shapes& sh = kFlashNext) {   // 110
  return sh.slots() * (2 * tp_inter(sh) / 16 / 4);
}
inline constexpr unsigned tp_moe_gate_up_wg() { return 64 * kUpKs; }   // add_q4_shape_set_tp's UP_KS 4 at every set
inline constexpr unsigned tp_moe_down_wg(const Q4Shapes& sh = kFlashNext) { return 16 * sh.slots() * 1; }   // 176: DN_KS 1
inline std::string tp_gated_head_q4_variant(unsigned M = 1, bool silu = false, const Q4Shapes& sh = kFlashNext) {
  return prep_gated_head_variant(M, sh.gdn_k_heads / 2, sh.gdn_v_heads / 2) + (silu ? "" : "_SIG");
}
inline std::string tp_gdn_variant(const Q4Shapes& sh = kFlashNext) {
  return gdn_step_variant(1, sh.gdn_k_heads / 2, sh.gdn_v_heads / 2);
}
// MTP under tp: the verify's GDN step at the card's heads - DEFERRED build, layer-major as
// gdn_defer_variant (one layer's pending rows at 8 / 24 heads a parity): gdn_step_defer_M<M>_GK8V24_G1
inline std::string tp_gdn_defer_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return "gdn_step_defer_M" + std::to_string(M) + gdn_suffix(sh.gdn_k_heads / 2, sh.gdn_v_heads / 2) + "_G1";
}
static_assert(gdn_pend_layer_bytes(8, 24) == 536576, "src/kernels/CMakeLists.txt's tp PEND_PAR");
inline std::string tp_attn_prep_variant(unsigned M = 1, const Q4Shapes& sh = kFlashNext) {
  return attn_prep_variant(M, sh.q_heads / 2, sh.kv_heads / 2) + mr_tag(sh);
}
inline std::string tp_qsa_attn_variant(unsigned M = 1, const Q4Shapes& sh = kFlashNext) {
  return "q4_qsa_attn_M" + std::to_string(M) + "_T32_Q" + std::to_string(sh.q_heads / 2) + "KV" +
         std::to_string(sh.kv_heads / 2);
}
inline constexpr unsigned kTpWg = 256, kTpOutS = 4, kTpFinishWg = 256;
// tp_sum's work-groups a row: 128 columns each (20 at Flash-Next's 2560)
inline constexpr unsigned tp_fold_g(const Q4Shapes& sh = kFlashNext) { return sh.hidden / 128; }
inline constexpr unsigned kTpFoldG = tp_fold_g();
// out_proj / o_proj's crossing: the card's 4 slices summed in one card's order into one row (one card's S8). `wired`: the
// gemv sends its own work-groups' chunks (tp_out_gemv_variant) and tp_sum waits on those (TP_WIRE_COLS 64).
inline std::string tp_sum_variant(unsigned rank, unsigned M = 1, bool wired = false, const Q4Shapes& sh = kFlashNext) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(sh.hidden) + "_G" + std::to_string(tp_fold_g(sh)) +
         "_S" + std::to_string(kTpOutS) + "_X_R" + std::to_string(rank) + "_sum" + (wired ? "_W64" : "");
}
// out_proj / o_proj's gemv (the card's K rows x hidden, S 4, int4 L0) with tp_send folded in (gemv.cl
// GEMV_TP_SEND): gemv(w, scales, x, out, peer_land, send_ctr); its landing has tp_out_fold_g chunks a row (one a
// work-group).
inline std::string tp_out_gemv_variant(unsigned M, unsigned K, const Q4Shapes& sh = kFlashNext) {
  return kernels::gemv_variant(M, K, sh.hidden, kTpOutS, 0) + "_TP";
}
// A tp card's out_proj / o_proj at every M (the plain step, the verify lists, the 8- and 16-row lists): its gemm_sm row
// (kSmWide16, the in-work-group split-K: one slice) with the send as its tail (gemm_sm.cl GEMV_TP_SEND, TP_MROWS 16: a
// 16-row landing), gemm_sm(w, scales, x, out, peer_land, send_ctr); a chunk is a work-group's 32 columns,
// kTpWideOutChunks a row; tp_wide_sum_variant sums the one slice of each card.
inline std::string tp_wide_out_variant(unsigned K, unsigned M = 16, const Q4Shapes& sh = kFlashNext, unsigned layout = 0) {
  return kernels::gemm_sm_variant(M, *kernels::small_m_tuning(K, sh.hidden, kTpOutS, layout)) + "_tp";
}
inline constexpr unsigned kTpWideOutChunks = kHidden / 32;   // 80
inline std::string tp_wide_sum_variant(unsigned rank, unsigned M = 16, const Q4Shapes& sh = kFlashNext) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(sh.hidden) + "_G" + std::to_string(sh.hidden / 128) +
         "_S1_X_R" + std::to_string(rank) + "_sum_W32";
}
// tp_sum with the next gated residual's combine and norm (tp.cl HC_TAIL): tp_sum(mine, land, ctr, state, spin_limit,
// ctrl, H, inj, norm_w, xn), grid (1, M), WG kHcTailWg - bitwise tp_sum + q4_hc_combine_norm _S1.
inline std::string tp_wide_sum_tail_variant(unsigned rank, unsigned M = 16, const Q4Shapes& sh = kFlashNext) {
  return tp_wide_sum_variant(rank, M, sh) + "_HCT";
}
inline constexpr unsigned tp_out_fold_g(const Q4Shapes& sh = kFlashNext) { return sh.hidden / 64 * kTpOutS; }
inline constexpr unsigned kTpOutFoldG = tp_out_fold_g();   // 160

// The reused kernels at this family's shapes.
inline std::string embed_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {   // embed_gather_M1_D2560
  return embed_gather_variant(M, sh.hidden);
}
// The DFlash 2 drafter's taps (tap_mean.cl): the mean of H's four streams of a list's rows into the drafter's tap rows -
// the verify lists' and the prompt chunks' (the row count and the out row stride are launch arguments). `streams` 1:
// a copy of one hidden row (taps_at_read's x rows).
inline std::string tap_mean_variant(const Q4Shapes& sh = kFlashNext, unsigned streams = 0) {
  return "tap_mean_H" + std::to_string(sh.hidden) + "_HC" + std::to_string(streams ? streams : sh.hc);
}
// Where the drafter's tap of layer l is read. Flash-Next's drafter (incoai/Qwen3.8-Flash-Next-DFlash2) was trained
// on the mean of layer l's output streams. Qwen4-35B-A3B's (RadixArk/Qwen4-35B-A3B-Dflash2) on SGLang's capture: layer
// l + 1's attention read, x after its gated residual mixes the four streams (sglang qwen4_exp.py _prepare_attn_stage
// at target_layer_id + 1). Offline greedy acceptance of that drafter, expected tokens a K = 7 block against the mean:
// code 3.82 / 2.54, prose 2.42 / 1.88, tool calls 5.55 / 2.79 and 4.52 / 2.87.
inline bool taps_at_read(const Q4Shapes& sh) { return is_set(sh, kQwen4Moe); }
inline constexpr unsigned kTapMeanWg = 256;
inline std::string argmax1_variant(unsigned M) { return argmax_stage1_variant(M, kVocabUsed); }   // argmax_stage1_M1
inline std::string argmax2_variant() { return argmax_stage2_variant(); }
// Qwen3.8's gdn_step_M1 at 16 / 48 heads; another set's heads in the name (gdn_step_M1_GK16V32 at 16 / 32).
inline std::string gdn_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return gdn_step_variant(M, sh.gdn_k_heads, sh.gdn_v_heads);
}
// S: the fused q||gate||k||v GEMV's split-K (2 in the int4 arm, 1 in the bf16 arm: gemv_bf16 writes [M][N]).
inline std::string attn_prep_q4_variant(unsigned M, unsigned S, const Q4Shapes& sh = kFlashNext) {
  return S == 1 ? attn_prep_s1_variant(M, sh.q_heads, sh.kv_heads)
                : attn_prep_variant(M, sh.q_heads, sh.kv_heads) + mr_tag(sh);
}
inline std::string bf16_variant(unsigned K, unsigned N) { return gemv_bf16_variant(1, K, N, gemv_bf16_tiling(N)); }
inline std::string hc_down_variant(bool inject, const Q4Shapes& sh = kFlashNext) {
  return hc_down_i8_variant(1, inject, up_mix_act(1, inject, sh), sh);
}
// The indexer's index_qk_proj: 2560 -> 640 at 4 heads, -> 1152 at 8.
inline std::string idx_variant(const Q4Shapes& s = kFlashNext) { return bf16_variant(s.hidden, s.idx_n()); }
inline std::string router_variant(const Q4Shapes& sh = kFlashNext) { return bf16_variant(sh.hidden, router_n(sh)); }
inline std::string ab_variant(const Q4Shapes& sh = kFlashNext) { return bf16_variant(sh.hidden, kAbN); }
inline std::string ple_kv_variant(const Q4Shapes& sh = kFlashNext) { return bf16_variant(sh.ple_e(), sh.ple_kv_n()); }
inline std::string lm_head_variant(bool int8, const Q4Shapes& sh = kFlashNext) {
  return int8 ? gemv_i8w_variant(1, sh.hidden, sh.vocab) : bf16_variant(sh.hidden, sh.vocab);
}
// The dense arms (model::Qwen4ExpDesc's {S, layout}: int4 layout 0 qkv||z S 1, q||gate||k||v S 2 PROVISIONAL, out / o
// S 8; the MTP head's QSA layer: bf16 tiles).
inline std::string qkvg_variant(bool int4, unsigned S = 2, const Q4Shapes& sh = kFlashNext) {
  return int4 ? gemv_variant(1, sh.hidden, sh.qkvg_n(), S, 0) : bf16_variant(sh.hidden, sh.qkvg_n());
}
inline std::string out_variant(bool int4, unsigned S = 8, const Q4Shapes& sh = kFlashNext) {   // out_proj / o_proj: 6144 x 2560
  return int4 ? gemv_variant(1, sh.z_n(), sh.hidden, S, 0) : bf16_variant(sh.z_n(), sh.hidden);
}
// evidence only (qwen4exp_kernels_test --bench-attn): attention v2 at the QSA shape, dense.
inline std::string attn_v2_q4_variant(unsigned M) { return attn_v2_variant(M, kAttnTgt, kQHeads, kKvHeads); }

// --kv-cache int8, Qwen4ExpDesc::kv8: a binary's int8-KV twin - attn_prep_* (kv8.cl's writer at
// these heads), q4_qsa_attn_M* and q4_pf_sparse_attn_* (their KV8 builds): name + "_KV8"; the prompt pass's q16 writer
// (and its _KVO), dense flash and gate: kv8.cl's pf_attn_prep_kv8[_KVO] / pf_flash_attn_kv8 / pf_attn_gate_kv8 at the
inline std::string kv8_variant(const std::string& v) {
  const auto starts = [&](const char* p) { return v.rfind(p, 0) == 0; };
  if (starts("attn_prep_M") || starts("q4_qsa_attn_M") || starts("q4_pf_sparse_attn_Q")) return v + "_KV8";
  if (starts("pf_attn_prep_q16_")) return "pf_attn_prep_kv8" + v.substr(std::string("pf_attn_prep_q16").size());
  if (starts("pf_flash_attn_Q")) return "pf_flash_attn_kv8" + v.substr(std::string("pf_flash_attn").size());
  if (starts("pf_attn_Q")) return "pf_attn_gate_kv8" + v.substr(std::string("pf_attn").size());
  return v;
}
// Qwen4-35B-A3B's sparse attention over int8 KV, one card's heads and a tp card's: the lists bind the dots on the
// bf16 DPAS (q4_qsa_attn.cl QSA_DPAS, the _KV8_DP builds; q and the softmax weights rounded to bf16), at every row
// count. Over bf16 KV and on every other set the fp32 form stays.
inline bool qsa_kv8_dpas(const std::string& v) {
  const auto ends = [&](const std::string& t) {
    return v.size() >= t.size() && v.compare(v.size() - t.size(), t.size(), t) == 0;
  };
  return v.rfind("q4_qsa_attn_M", 0) == 0 &&
         (ends("_T32" + attn_tag(kQwen4Moe)) ||
          ends("_T32_Q" + std::to_string(kQwen4Moe.q_heads / 2) + "KV" + std::to_string(kQwen4Moe.kv_heads / 2)));
}
// The int8-KV binary a list binds: kv8_variant's, the DPAS form where qsa_kv8_dpas.
inline std::string list_kv8_variant(const std::string& v) { return kv8_variant(v) + (qsa_kv8_dpas(v) ? "_DP" : ""); }
// The list over several requests' verifies: a list binary's build over every request's run in one launch (attn_prep /
// attn_prep_kv8, q4_qsa's and q4_qsa_attn's RUNS: the segment table, each run's Control and page table), at the list's
// rows; bound in its paged form (kernels::kv_paged). q4_qsa's is its 4-row decode form at the list's rows
// (qsa_variant(M)): runs of at most 4 rows. `runs`: the list's requests - up to 4 the 4-run build (_RUNS4), up to 8
// the 8-run one (_RUNS8: a tp card's 32-row list, src/kernels/runs_table.h), up to 16 the 16-run one (_RUNS16: its
// 64-row list).
inline constexpr unsigned runs_build(unsigned runs) { return runs > 8 ? 16 : runs > 4 ? 8 : 4; }
inline std::string runs_variant(const std::string& v, unsigned runs = 4) {
  return v + "_RUNS" + std::to_string(runs_build(runs));
}
// A sparse flash also adds its _KV8_I8SQ build (q4_pf_attn.cl KV8_I8S_QIN): the sparse rows' int8 scores on a chunk
// with dense rows.
inline std::vector<std::string> kv8_variants(std::vector<std::string> v, bool kv8) {
  if (!kv8) return v;
  const size_t n = v.size();
  for (size_t i = 0; i < n; ++i) {
    if (v[i].rfind("q4_pf_sparse_attn_Q", 0) == 0) v.push_back(v[i] + "_KV8_I8SQ");
    v[i] = list_kv8_variant(v[i]);
  }
  return v;
}

// Every binary an M = 1 decode list binds, for a head form and
// the PLE scale form. Two-card lists add nothing new (the materialising _Y_NN is in every list: the PLE
// layer's prologue). Capture checks each exists before appending a command;
// tests/kernels/qwen4exp_variant_names_test.cc holds the union to the CMake block's list.
// The split-K slices a mixer GEMV leaves for the combine to sum: the int4 dense form's 8, the bf16 form's 1 (the MTP
// head's layer).
inline constexpr unsigned kHcSlicesInt4 = 8, kHcSlicesBf16 = 1;
// A dense set (sh.dense) lists no router, route or MoE binaries and no _Y combines (dense_variants has its MLP's), a set
// without PLE no PLE binaries.
inline std::vector<std::string> decode_variants(bool int8_head, bool ple_bf16_scale = true, const Q4Shapes& sh = kFlashNext) {
  const unsigned S = kHcSlicesInt4;
  std::vector<std::string> v = {
      embed_variant(1, sh),
      hc_combine_norm_variant(1, HcSrc::Embed, 0, true, sh),
      hc_combine_norm_variant(1, HcSrc::Slices, S, true, sh),
      hc_combine_norm_variant(1, HcSrc::None, 0, true, sh),
      hc_down_variant(true, sh),
      hc_down_variant(false, sh),
      hc_up_mix_variant(1, true, true, sh, up_mix_act(1, true, sh)),
      hc_up_mix_variant(1, false, true, sh),
      int4_linear_variant(LinearKind::SmallM, 1, sh.hidden, sh.qkvz_n(), 1, 0),   // the one-row rule: kSmallMTuning's
      ab_variant(sh),
      gdn_variant(1, sh),
      gated_head_q4_variant(1, sh),
      int4_linear_variant(LinearKind::SmallM, 1, sh.z_n(), sh.hidden, 8, 0),      // row where built at M = 1, else gemv
      int4_linear_variant(LinearKind::SmallM, 1, sh.hidden, sh.qkvg_n(), 2, 0),
      idx_variant(sh),
      attn_prep_q4_variant(1, 2u, sh),
      qsa_variant(1, false, sh),
      qsa_attn_variant(1, sh),
      int8_head ? int8_linear_variant(LinearKind::SmallM, 1, sh.hidden, sh.vocab) : lm_head_variant(false, sh),
      argmax1_variant(1),
      argmax2_variant(),
  };
  if (sh.experts)
    for (const std::string& n : {hc_combine_norm_variant(1, HcSrc::Y, 0, true, sh), hc_combine_norm_variant(1, HcSrc::Y, 0, false, sh),
                                 router_variant(sh), route_variant(1, sh),
                                 moe_variant(1, false, false, moe_union_one_row(sh), false, sh),
                                 moe_variant(1, false, true, moe_union_one_row(sh), false, sh),   // the expert tier's table form
                                 expert_check_variant()})   // its load check (engine construction, not the list)
      v.push_back(n);
  if (sh.ple_heads)
    for (const std::string& n : {ple_gather_variant(1, ple_bf16_scale, false, sh),
                                 ple_gather_variant(1, true, true, sh),   // --n-gram-location ssd: the host-staged rows
                                 ple_block_variant(1, sh), ple_kv_variant(sh)})
      v.push_back(n);
  return v;
}
// A dense model's MLP binaries - Qwen3.8-27B's dense MLP (gemv.cl gate||up and down, int4 layout 0, at the
// descriptor's split-K cells; prep.cl's prep_silu_mul) at the set's width. prep_silu_mul's plain name sums Qwen3.8's 8
// slices; a gate||up written as one slice (S 1, or gemm_sm's 2x8 work-group) binds the _S1 build.
inline std::string dense_silu_variant(unsigned M, unsigned I, unsigned slices) {
  return slices == 8 ? prep_silu_mul_variant(M, I) : prep_silu_mul_s1_variant(M, I);
}
// The rows at M (the main model's, int4): gate||up, the SiLU over the slices it writes, down, and the combines folding
// down's slices - with the norm (the next block, the final mixer) and without (_S<S>_NN: the two-card hand-off). `c` is
// the card's descriptor under tp (its half widths), else the model's; `sh` the model's shape set.
inline std::vector<std::string> dense_variants(const model::Qwen4ExpDesc& c, unsigned M, LinearKind k, const Q4Shapes& sh) {
  const model::GemvShape gu = c.linear(model::Q4LinearId::MlpGateUp).shape, dn = c.linear(model::Q4LinearId::MlpDown).shape;
  const auto row = [&](const model::GemvShape& s) {   // int4_linear_variant's rule
    return k != LinearKind::SmallM ? nullptr : M == 1 ? pool_plain_tuning(s.K, s.N, s.S, 0) : small_m_tuning(s.K, s.N, s.S, 0);
  };
  const SmallMTuning *t = row(gu), *td = row(dn);
  const unsigned S = td ? gemm_sm_out_s(*td) : dn.S;
  return {int4_linear_variant(k, M, gu.K, gu.N, gu.S, 0), dense_silu_variant(M, c.dense_inter, t ? gemm_sm_out_s(*t) : gu.S),
          int4_linear_variant(k, M, dn.K, dn.N, dn.S, 0), hc_combine_norm_variant(M, HcSrc::Slices, S, true, sh),
          hc_combine_norm_variant(M, HcSrc::Slices, S, false, sh)};
}
// The MTP head's dense MLP in a draft step (M = 1, bf16 - loader::q4_mtp_desc): gemv_bf16 gate||up, the SiLU over its
// one slice, gemv_bf16 down.
inline std::vector<std::string> dense_head_variants(const Q4Shapes& sh) {
  return {gemv_bf16_variant(1, sh.hidden, 2 * sh.dense, gemv_bf16_tiling(2 * sh.dense)), dense_silu_variant(1, sh.dense, 1),
          gemv_bf16_variant(1, sh.dense, sh.hidden, gemv_bf16_tiling(sh.hidden))};
}
// The descriptor's forms (int4 dense and shared: loader::q4_forms refuses any other) at its shape set.
inline std::vector<std::string> decode_variants(const model::Qwen4ExpDesc& d, bool int8_head, bool ple_bf16_scale = true) {
  std::vector<std::string> v = decode_variants(int8_head, ple_bf16_scale, shapes(d));
  if (d.dense())
    for (const std::string& n : dense_variants(d, 1, LinearKind::SmallM, shapes(d))) v.push_back(n);
  return kv8_variants(v, d.kv8);
}

// =================================================================================================================
// Qwen3.8-Flash-Next's PREFILL binaries by name - the host half of src/kernels/CMakeLists.txt's
// prefill block. A chunk of at most kPfC positions on the `l0` backend (runtime/qwen4exp/qwen4exp_prefill.h has the walk):
// the linears as slab GEMMs (prefill/pf_gemm.cl's pf_gemm_T0 over int4 dequant slabs or bf16 slabs), HC /
// indexer / PLE-gather sources rebuilt at M = kPfC, Qwen3.8's GDN chain (gdn_chunk_q4) with the sigmoid gated head,
// flash at 24 / 2 heads for the rows with <= 2051 visible positions and q4_pf_sparse_attn over each row's
// own list past them, the MoE through a 512-expert ushort sort and grouped GEMMs. New sources
// (src/kernels/qwen4exp/):
//   q4_pf_moe.cl    q4_pf_sort, q4_pf_gather[_routed], q4_pf_dequant_{gu,dn}, q4_pf_moe_combine
//   q4_pf_attn.cl   q4_pf_sparse_attn (DPAS over a gathered list)                               card only
//   q4_pf_ple.cl    q4_pf_ple_gate, q4_pf_ple_conv, q4_pf_ple_ring                               plain OpenCL C
// and three existing sources take a define each: prefill/pf_gated_head.cl GDN_GATE_SIGMOID (`pf_gated_head_SIG`),
// q4_qsa.cl QSA_PF
// (the M = kPfC prep without the in-launch ring write + q4_qsa_ring; `_PF`), q4_ple.cl PLE_PF (the gather's tokens
// from the chunk's id buffer, no ring write; `_PF`).
// the binaries that bake the chunk's rows (M = C: the HC, the indexer, the PLE gather and block, the head pass,
// tp's fold) are also built at kPfCWide; a variant's `C` is the scratch's chunk rows (runtime::qwen4exp::kPfC or
// kPfCWide), never a chunk's own (the fold's slots are M rows apart). In these sources M only bounds n_active, so a
// row's bits are the same at either build.
inline constexpr unsigned kPfC = 2048, kPfCWide = 4096, kPfCMax = 16384, kPfTm = 32, kPfSlab = 1024;
inline constexpr size_t kPfBatchBytes = size_t(512) << 20;   // gate||up: 513 blocks of 6,553,600 B, 81 a batch, 7
                                                             // batches; down: 3,276,800 B, 163 a batch, 4 (derived)
inline constexpr unsigned kPfSortWg = 256, kPfGatherWg = 64, kPfDequantWg = 16;
// hidden columns a combine work-group - q4_pf_moe_combine and q4_pf_moe_combine_tp 64 lanes x 8
inline constexpr unsigned kPfCombineCols = 512;
inline constexpr unsigned kPfKt = 32, kPfSparseWg = 32;      // q4_pf_sparse_attn: list entries a tile, 2 sub-groups
inline constexpr unsigned kPfPleWg = 256, kPfRingWg = 128;   // q4_pf_ple_*; q4_qsa_ring (= kPrepWg)
inline constexpr unsigned kPfIdxLd = 768;                    // the indexer GEMM's row pitch: pf_ld(640) at Flash-Next's
                                                             // set (the runtime uses pf_ld(d.idx_n()): 1280 at 8 heads)
inline constexpr unsigned kPfHcDownLd = 512;                 // the HC down||inject GEMM's: pf_ld(336)
// A set's down||inject row pitch: pf_ld of its down rows - kPfHcDownLd at Flash-Next's 336 and q4m's 272, 768 at
// q4d's 656 (runtime::qwen4exp sizes it as pf_ld(d.hc_down_rows()))
inline constexpr unsigned pf_hc_down_ld(const Q4Shapes& s) { return (hc_down_rows(s) + 255) / 256 * 256; }
static_assert(pf_hc_down_ld(kFlashNext) == kPfHcDownLd && pf_hc_down_ld(kQwen4Moe) == kPfHcDownLd &&
              pf_hc_down_ld(kQwen4Dense) == 768);
inline constexpr unsigned kPfHcUpRows = 4, kPfHcUpCols = 64;  // the up-mix's rows and columns a work-group (q4_hc.cl _R)
inline constexpr unsigned kPfFlashRpw = 8, kPfFlashHpw = 6;  // pf_flash_attn_Q24KV2: rows a work-group, heads (GQA 12)
// The flash's heads a work-group at a GQA: 6 where it divides (12: Flash-Next and tp's card), else the whole group (8,
// HPW 8).
inline constexpr unsigned pf_flash_hpw(unsigned gqa) { return gqa % kPfFlashHpw == 0 ? kPfFlashHpw : gqa; }
static_assert(pf_flash_hpw(12) == 6 && pf_flash_hpw(8) == 8);
// The sort's header (q4_pf_moe.cl H_*): [0] tiles used, [1] the shared expert's first row, [2] rows used, [3] C,
// [4 + e] expert e's rows, [4 + 512] C; padded to 16 words.
namespace pf_hdr {
inline constexpr unsigned kTiles = 0, kSharedRow = 1, kRows = 2, kC = 3, kCount = 4;
inline constexpr unsigned words() { return (kCount + kExperts + 1 + 15) / 16 * 16; }   // 528
}  // namespace pf_hdr

// The sort's lanes: two experts a lane (kPfSortWg at Flash-Next's 512).
inline std::string pf_moe_variant(const Q4Shapes& sh = kFlashNext) {   // "q4_pf_moe_E512_T10_D2560_I640_L256"
  return "q4_pf_moe_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" + std::to_string(sh.hidden) +
         "_I" + std::to_string(sh.inter) + "_L" + std::to_string(sh.experts / 2);
}
// "q4_pf_sparse_attn_Q24KV2" (its work-group: two sub-groups of 16, kPfSparseWg, at every GQA).
inline std::string pf_sparse_attn_variant(const Q4Shapes& sh = kFlashNext) {
  return std::string("q4_pf_sparse_attn_Q") + std::to_string(sh.q_heads) + "KV" + std::to_string(sh.kv_heads);
}
inline std::string pf_ple_variant(unsigned C = kPfC, const Q4Shapes& sh = kFlashNext) {   // "q4_pf_ple_C2048"
  return "q4_pf_ple_C" + std::to_string(C) + ple_tag(sh);
}
// prefill/slab_bf16.cl's bf16 slab at this family's shapes (its entry point keeps the name kol_pf_bf16_slab).
inline std::string pf_bf16_slab_variant(unsigned K, unsigned N) {
  return "q4_pf_bf16_slab_K" + std::to_string(K) + "_N" + std::to_string(N);
}
// the int8 down||inject slab in the bf16 slab's place (its arguments and grid): "q4_hc_slab_i8_N336".
// (+ the set's _D<hidden>: it bakes K = 4 x hidden)
inline std::string pf_hc_slab_variant(const Q4Shapes& sh = kFlashNext) {
  return "q4_hc_slab_i8_N" + std::to_string(hc_down_rows(sh)) + hc_tag(sh);
}
// The prompt pass's down||inject GEMM over the down columns alone with the inject columns as the tail atom
// (kernels::pf_gemm_tail_variant) in place of the 512-column slab's pf_gemm_T0_R: where the down columns fill whole
// 256-column tiles and the inject columns one atom past them (Qwen4-35B-A3B's 256 + 4). The same sums, bitwise;
// bound past kPfSmallMaxRows rows only (the slab's pf_gemm_small is faster at 1024). Flash-Next's 320 + 4 keep the
// slab; below 4096 rows (kernels::pf_gemm_tail_m) its
// 256-row slab GEMM leaves cores idle and the slab takes 64-row work-groups (kernels::pf_gemm_m64_variant).
inline constexpr bool pf_hc_down_tail(const Q4Shapes& sh) {
  return sh.hc_low % 256 == 0 && hc_down_rows(sh) <= sh.hc_low + 16;
}
static_assert(pf_hc_down_tail(kQwen4Moe) && !pf_hc_down_tail(kFlashNext));
// The hyper-connection's grouped norm folded into the loads of its two GEMMs where the down takes the tail form: the
// combine writes each row's four rstd (q4_hc_combine_norm _RS) in place of xn, and the down GEMM and the up-mix's fin
// normalise H as they read it (prefill/pf_gemm.cl NORM_A) - the same words, bitwise. Flash-Next keeps
// xn: its 512-column down over H costs as much as its combine saves.
inline constexpr bool pf_hc_norm_load(const Q4Shapes& sh) { return pf_hc_down_tail(sh); }
// "pf_gemm_T0_R_M128_T2_NA2048" (the down) | "pf_gemm_T0_HCFIN_R_NA2048" (the up-mix with its fin): NORM_A = hidden
inline std::string pf_hc_na_variant(bool fin, const Q4Shapes& sh) {
  return (fin ? kernels::pf_gemm_hcfin_variant(true) : kernels::pf_gemm_tail_variant()) + "_NA" +
         std::to_string(sh.hidden);
}
// the two GEMMs above and the _RS forms of `combines` (the walk's combines on that path)
inline void push_hc_norm_load(std::vector<std::string>& v, std::initializer_list<std::string> combines,
                              const Q4Shapes& sh) {
  if (!pf_hc_norm_load(sh)) return;
  v.push_back(pf_hc_na_variant(false, sh));
  v.push_back(pf_hc_na_variant(true, sh));
  for (const std::string& c : combines) v.push_back(c + "_RS");
}
// The int4 (layout 0) slabs: whole 1024-column slabs through prefill/pf_dequant_slab.cl (qkv||z, q||gate||k||v), a
// zero-padded tail through prefill/slab_dequant_int4.cl (out_proj / o_proj: 2560 = 1024 + 1024 + 512).
inline bool pf_int4_slab_tail(unsigned N) { return N % kPfSlab != 0; }
// a chunk wider than kPfC rows (`wide`) dequantises the whole slabs with the block-store form (_BS) and runs
// pf_gemm_T0_R (the N-fastest order) - Qwen3.8's wide-chunk pair, both bit-identical to the plain pair.
inline std::string pf_int4_slab_variant(unsigned K, unsigned N, bool wide = false, unsigned layout = 0) {
  return pf_int4_slab_tail(N) ? "pf_int4_slab_K" + std::to_string(K) + "_N" + std::to_string(N) + (layout ? "_L4" : "")
                              : pf_dequant_slab_variant(K, N, layout, wide);
}
// sources at M = kPfC; the up-mix in the _R form (kPfHcUpRows rows of kPfHcUpCols columns a work-group,
// grid (2560 / kPfHcUpCols, C / kPfHcUpRows)) - each row bitwise the one-row form's.
inline std::string pf_hc_combine_norm_variant(HcSrc src, bool norm, unsigned C = kPfC, const Q4Shapes& sh = kFlashNext) {
  return hc_combine_norm_variant(C, src, 1, norm, sh);
}
// "q4_hc_up_mix_M2048_I_D512_R4C64_Q8": UP_DOWN = the GEMM's pitch; "_Q8" over the int8 up tiles (`hc8`
// false: over bf16 tiles, the kernels tests' comparison form)
inline std::string pf_hc_up_mix_variant(unsigned C = kPfC, bool hc8 = true, const Q4Shapes& sh = kFlashNext) {
  return "q4_hc_up_mix" + m_(C) + "_I_D" + std::to_string(pf_hc_down_ld(sh)) + "_R" + std::to_string(kPfHcUpRows) +
         "C" + std::to_string(kPfHcUpCols) + (hc8 ? "_Q8" : "") + hc_tag(sh);
}
// "q4_hc_up_gemm_M2048_D512": the chunk walk's up-mix on the matrix engine (q4_hc.cl UP_GEMM: q4_hc_up_act,
// q4_hc_up_slab_i8, q4_hc_up_fin around pf_gemm); the head's pass keeps pf_hc_up_mix_variant
inline std::string pf_hc_up_gemm_variant(unsigned C = kPfC, const Q4Shapes& sh = kFlashNext) {
  return "q4_hc_up_gemm" + m_(C) + "_D" + std::to_string(pf_hc_down_ld(sh)) + hc_tag(sh);
}
// pf_gemm with the up-mix fin in its epilogue (HC_FIN = the hidden width): Flash-Next's pf_gemm_T0_HCFIN[_R], a shape
// set's + _D<hidden>.
inline std::string pf_hcfin_variant(bool wide, const Q4Shapes& sh = kFlashNext) {
  return kernels::pf_gemm_hcfin_variant(wide) + hc_tag(sh);
}
inline std::string pf_hcfin_i8_variant(unsigned hidden) {
  return "pf_gemm_i8_HCFIN_D" + std::to_string(hidden);
}

// "q4_qsa_M2048_T512_W256_PF_I4H" (bf16: the reference form without the suffix). The prompt pass selects with 256
// lanes a row (decode's one row keeps kSelectWg): the same lists, faster at a prompt chunk's rows.
inline constexpr unsigned kPfSelectWg = 256;
// `head`: the MTP head's prompt pass (index positions: no _MR twin).
inline std::string pf_qsa_variant(unsigned C = kPfC, bool bf16 = false, const Q4Shapes& s = kFlashNext, bool head = false) {
  return "q4_qsa" + m_(C) + "_T" + std::to_string(kTopBlocks) + "_W" + std::to_string(kPfSelectWg) + qsa_tag(s) +
         (bf16 || head ? "" : mr_tag(s)) + "_PF" + (bf16 ? "" : "_I4H");
}
// Its q4_qsa_score: SCORE_R rows a work-group (src/kernels/CMakeLists.txt), grid (ceil(n / kScoreWg), pf_score_groups).
inline constexpr unsigned kPfScoreRows = 4;
// The first count of q4_qsa_score over rows that end at position `end` at most (one past the last row's): the last row
// has end / kBlock complete blocks, kScoreWg a work-group.
inline unsigned score_groups(unsigned end) {
  const unsigned n = (end / kBlock + kScoreWg - 1) / kScoreWg;
  return n ? n : 1;
}
inline unsigned pf_score_groups(unsigned C) { return (C + kPfScoreRows - 1) / kPfScoreRows; }
inline std::string pf_ple_gather_variant(bool bf16_scale, unsigned C = kPfC, bool staged = false,
                                         const Q4Shapes& sh = kFlashNext) {
  return ple_gather_variant(C, bf16_scale, staged, sh, true);
}
// The reused prefill binaries at this family's shapes.
inline std::string pf_embed_variant(const Q4Shapes& sh = kFlashNext) { return pf_embed_gather_variant(sh.hidden); }   // pf_embed_gather_D2560
inline std::string pf_ab_variant(const Q4Shapes& sh = kFlashNext) { return pf_ab_proj_variant(sh.hidden); }        // pf_ab_proj_D2560
inline std::string pf_router_variant(const Q4Shapes& sh = kFlashNext) { return pf_moe_router_variant(sh.hidden, router_n(sh)); }
// MoE-model prefill what the walk binds for the router and a||b now - their weights re-laid as
// pf_gemm_T0's B slabs each chunk, the GEMM's rows at pitch P read by q4_route (ROUTE_LN = P) and pf_gdn_gate
// (AB_STRIDE = P). The two GEMVs above stay for the kernel tests' decode-row references.
inline constexpr unsigned kPfRouterPitch = 768, kPfAbPitch = 256;   // kernels::pf_route_slab_pitch(528 / 128)
inline std::string pf_router_slab_variant(const Q4Shapes& sh = kFlashNext) {
  return kernels::pf_route_slab_variant(sh.hidden, router_n(sh));
}
inline std::string pf_ab_slab_variant(const Q4Shapes& sh = kFlashNext) { return kernels::pf_route_slab_variant(sh.hidden, 128); }
// q4_route at the router GEMM's pitch (pf_route_slab_pitch: 768 at 528 rows, 512 at 272)
inline std::string pf_route_gemm_variant(const Q4Shapes& sh = kFlashNext) {
  return route_variant(1, sh) + "_P" + std::to_string(kernels::pf_route_slab_pitch(router_n(sh)));
}
inline std::string pf_gdn_gate_gemm_variant(const Q4Shapes& sh = kFlashNext) {
  return kernels::pf_gdn_gate_gemm_variant(sh.gdn_k_heads, sh.gdn_v_heads, kPfAbPitch);
}
// The batch walk's grouped GEMMs over dequantised blocks (the kernel tests' reference for pf_moe_q4gemm; no chunk binds them).
inline std::string pf_gemm_gu_variant(const Q4Shapes& sh = kFlashNext) { return pf_moe_gemm_variant(sh.hidden, 2 * sh.inter, false, true); }
inline std::string pf_gemm_dn_variant(const Q4Shapes& sh = kFlashNext) { return pf_moe_gemm_variant(sh.inter, sh.hidden, false, false); }
// the walk's gate||up, the shared expert's rows read from x itself (SH_X: "pf_moe_q4gemm_K2560_N1280_SILU[_TBL]_SHX")
inline std::string pf_moe_gu_variant(bool table, const Q4Shapes& sh = kFlashNext) {
  return pf_moe_q4gemm_variant(sh.hidden, 2 * sh.inter, true, table) + "_SHX";
}
// the walk's gate||up with every row read from x through row_tok (A_IDX, no gather): built at hidden 2048 / 256 experts /
// inter 512, q4m's ("pf_moe_q4gemm_K2048_N1024_SILU[_TBL]_AIX": its work-group spans all of N) and at Flash-Next's
// ("pf_moe_q4gemm_K2560_N1280_SILU[_TBL]_AIX": 256 columns a work-group, WGN 8 - all of 1280 would take 40 sub-groups)
inline bool pf_moe_gu_aix(const Q4Shapes& sh) {
  return (sh.experts == 256 && sh.hidden == 2048 && sh.inter == 512) ||
         (sh.experts == 512 && sh.hidden == 2560 && sh.inter == 640);
}
inline unsigned pf_moe_gu_aix_cols(const Q4Shapes& sh) {
  return sh.experts == 256 ? kernels::pf_moe::kQ4AixWgN : kernels::pf_moe::kQ4WgN;
}
inline std::string pf_moe_gu_aix_variant(bool table, const Q4Shapes& sh) {
  return pf_moe_q4gemm_variant(sh.hidden, 2 * sh.inter, true, table) + "_AIX";
}
// the gated head one sub-group a (position, head) on the scan's bf16 o: sigmoid (pf_gated_head_SIG_OB) or silu (_OB)
inline std::string pf_gated_head_q4_variant(const Q4Shapes& sh = kFlashNext) {
  return pf_gated_head_variant(sh.gdn_k_heads, sh.gdn_v_heads) + (sh.gate_silu ? "_OB" : "_SIG_OB");
}
// `head`: the MTP head's kv-only writer (index positions: no _MR twin).
inline std::string pf_attn_prep_q4_variant(const Q4Shapes& sh = kFlashNext, bool head = false) {
  return pf_attn_prep_q16_variant(sh.q_heads, sh.kv_heads) + (head ? "" : mr_tag(sh));
}
inline std::string pf_flash_q4_variant(const Q4Shapes& sh = kFlashNext) { return pf_flash_attn_variant(sh.q_heads, sh.kv_heads); }
inline std::string pf_gate_q4_variant(const Q4Shapes& sh = kFlashNext) { return pf_attn_variant(sh.q_heads, sh.kv_heads); }

// Every binary a prefill chunk binds (runtime/qwen4exp/qwen4exp_prefill.cc), for an attention form and the PLE scale
// form. The last row's head is decode's binaries (decode_variants: the capture checks them). Two cards add nothing (the
// chunk crosses by copy).
inline std::vector<std::string> prefill_variants(bool ple_bf16_scale = true, unsigned C = kPfC,
                                                const Q4Shapes& sh = kFlashNext) {
  const bool wide = C > kPfC;
  std::vector<std::string> v = {
      pf_embed_variant(sh),
      pf_hc_combine_norm_variant(HcSrc::Embed, true, C, sh),
      pf_hc_combine_norm_variant(HcSrc::Slices, true, C, sh),
      pf_hc_combine_norm_variant(HcSrc::None, true, C, sh),
      pf_hc_slab_variant(sh),
      pf_gemm_variant(false),
      pf_gemm_variant(false, wide),
      pf_hc_up_gemm_variant(C, sh),
      pf_hcfin_variant(wide, sh),
      pf_ab_variant(sh),
      pf_gdn_conv_variant(sh.gdn_k_heads, sh.gdn_v_heads),
      pf_gdn_intra_variant(sh.gdn_k_heads, sh.gdn_v_heads),           // A / solve / W-U / A2 in one launch (Qwen3.8's binary)
      pf_gdn_scan_variant(sh.gdn_k_heads, sh.gdn_v_heads) + "_OB",    // Qwen3.8's one-card scan (o as bf16 words) and front
      pf_gdn_front_variant(sh.gdn_k_heads, sh.gdn_v_heads) + "_PL",   // MoE-model prefill phase 2: conv + l2norm in one launch
      pf_gdn_front_variant(sh.gdn_k_heads, sh.gdn_v_heads) + "_PL_PB",   // a chunk past kPfSmallMaxRows rows: qkv||z as bf16
      kernels::pf_gemm_bf16c_variant(),
      kernels::pf_gemm_bf16c_variant(wide),   // 4096-row chunk: pf_gemm_T0_B16_R
      pf_gated_head_q4_variant(sh) + "_PB",
      pf_ab_slab_variant(sh),         // a||b on the dense GEMM (the router's below)
      pf_gdn_gate_gemm_variant(sh),
      pf_gated_head_q4_variant(sh),
      pf_bf16_slab_variant(sh.hidden, sh.idx_n()),
      pf_attn_prep_q4_variant(sh),
      pf_qsa_variant(C, false, sh),
      pf_flash_q4_variant(sh),
      pf_sparse_attn_variant(sh),
      pf_gate_q4_variant(sh),
      pf_int4_slab_variant(sh.hidden, sh.qkvz_n(), wide),
      pf_int4_slab_variant(sh.hidden, sh.qkvg_n(), wide),
      pf_int4_slab_variant(sh.z_n(), sh.hidden, wide),   // Qwen4-35B-A3B's 2048: whole slabs, a _BS form
      // a chunk of at most kPfSmallMaxRows rows: the dense GEMMs as pf_gemm_small (runtime/prefill/gemm_l0.cc
      // pf_small_tile: up to 896 rows, then up to 1024)
      pf_gemm_small_variant(2, 2, 4, false),
      pf_gemm_small_variant(4, 2, 4, false),
      // a chunk of at most 384 rows: the int4 dense linears read directly (runtime/prefill/gemm_l0.cc pf_q4_tile)
      pf_gemm_q4_variant(4, 1, 1, 0, false),
      pf_gemm_q4_variant(8, 1, 2, 0, false),
  };
  if (sh.experts)
    for (const std::string& n : {
             pf_hc_combine_norm_variant(HcSrc::Y, true, C, sh), pf_hc_combine_norm_variant(HcSrc::Y, false, C, sh),
             pf_router_slab_variant(sh),   // the router on the dense GEMM
             pf_route_gemm_variant(sh), pf_router_variant(sh), route_variant(1, sh), pf_moe_variant(sh),
             pf_moe_sort_mw_variant(sh.experts, sh.top_k),   // the sort and the fused GEMMs
             pf_moe_gu_variant(false, sh),                   // the shared expert's rows from x
             kernels::pf_gemm_silu_variant(),                // pf_silu_table: the gate||up's SiLU table
             pf_moe_q4gemm_variant(sh.inter, sh.hidden, false),
             pf_moe_gu_variant(true, sh),                    // the expert tier's table form
             pf_moe_q4gemm_variant(sh.inter, sh.hidden, false, true)})
      v.push_back(n);
  if (sh.experts)
    v.push_back(pf_hc_combine_norm_variant(HcSrc::Y, true, C, sh) + "_MOE");
  if (pf_hc_down_tail(sh))
    for (unsigned m : {kernels::kPfGemmTailM, 64u}) v.push_back(kernels::pf_gemm_tail_variant(m));
  else
    v.push_back(kernels::pf_gemm_m64_variant());
  push_hc_norm_load(v,
                    {pf_hc_combine_norm_variant(HcSrc::Embed, true, C, sh),
                     pf_hc_combine_norm_variant(HcSrc::Slices, true, C, sh),
                     pf_hc_combine_norm_variant(HcSrc::None, true, C, sh),
                     pf_hc_combine_norm_variant(HcSrc::Y, true, C, sh),
                     pf_hc_combine_norm_variant(HcSrc::Y, true, C, sh) + "_MOE"},
                    sh);
  if (pf_moe_gu_aix(sh))   // from kQ4AixMinRows rows: no gather
    for (bool table : {false, true}) v.push_back(pf_moe_gu_aix_variant(table, sh));
  if (sh.ple_heads)
    for (const std::string& n : {pf_ple_gather_variant(ple_bf16_scale, C, false, sh),
                                 pf_bf16_slab_variant(sh.ple_e(), sh.ple_kv_n()), pf_ple_variant(C, sh)})
      v.push_back(n);
  return v;
}
// A dense model's prefill MLP - gate||up by the int4 slab dequant under pf_gemm_T0's SiLU epilogue (Qwen3.8-27B's
// linear_l0_silu pair), down by the slabs into the partials, the _S1_NN fold (one card's: under tp the crossing's fold
// is tp_pf_fold_variant's, `fold` false). `c` the card's descriptor under tp, `sh` the model's shape set.
inline std::vector<std::string> pf_dense_variants(const model::Qwen4ExpDesc& c, unsigned C, bool fold = true,
                                                  const Q4Shapes& sh = kFlashNext) {
  const bool wide = C > kPfC;
  const model::GemvShape gu = c.linear(model::Q4LinearId::MlpGateUp).shape, dn = c.linear(model::Q4LinearId::MlpDown).shape;
  std::vector<std::string> v = {pf_int4_slab_variant(gu.K, gu.N, wide), kernels::pf_gemm_silu_variant(),
                                kernels::pf_gemm_silu_variant(wide), pf_int4_slab_variant(dn.K, dn.N, wide)};
  if (fold) v.push_back(pf_hc_combine_norm_variant(HcSrc::Slices, false, C, sh));
  return v;
}
inline std::vector<std::string> prefill_variants(const model::Qwen4ExpDesc& d, bool ple_bf16_scale = true,
                                                unsigned C = kPfC) {
  std::vector<std::string> v = prefill_variants(ple_bf16_scale, C, shapes(d));
  if (d.dense())
    for (const std::string& n : pf_dense_variants(d, C, true, shapes(d))) v.push_back(n);
  return v;
}

// The int8 pass's experts on the int8 DPAS (pf_moe_i8.cl, src/kernels/CMakeLists.txt): built at Qwen4-35B-A3B's and
// Flash-Next's widths, one card's and a tp card's half (`card` model::q4_tp_card's). Faster than the bf16 expert GEMMs
// at every chunk from 512 to 8192 rows.
inline bool pf_moe_i8_built(const model::Qwen4ExpDesc& card) {
  return (card.experts == 256 && card.hidden == 2048 && (card.moe_inter == 512 || card.moe_inter == 256)) ||
         (card.experts == 512 && card.hidden == 2560 && (card.moe_inter == 640 || card.moe_inter == 320));
}
inline bool pf_moe_i8(const model::Qwen4ExpDesc& card) { return card.pf_int8 && pf_moe_i8_built(card); }
// One card's int8 experts keep the shared expert's h bf16 (pf_moe_i8_gu's bf16_rows 1) and run its down on the bf16
// GEMM (pf_moe_q4gemm, W null: the shared items only), one launch more a MoE layer: its int8 h in the first layers
// moved two Qwen4-35B-A3B tool calls' first id past the f32 judge's bar (31.0 and 21.5 ulp; the int8 experts on
// layers 0-4 alone moved the logit margin of the f32 top id by +4.9 and +2.5), the bf16 shared h moved it back past
// main's l0-int8 (row 0's margin -6.33 / -2.56 against main's -5.24 / -1.68). A tp card's combine down past 1024 rows
// reads those rows bf16 already.
inline bool pf_moe_i8_shared_bf16(const model::Qwen4ExpDesc& card) {
  return pf_moe_i8(card) && ((card.experts == 256 && card.moe_inter == 512) || (card.experts == 512 && card.moe_inter == 640));
}
// A tp card at q4m's widths (its half expert 256 wide) keeps the shared expert's h bf16 and its down on the bf16 GEMM at
// every row count: past 1024 rows the combine down (tp_pf_moe_cmb) reads those rows, at fewer its own down launch
// (pf_moe_q4gemm, W null: the shared items only) before q4_pf_moe_combine_tp. With the shared expert in the int8 down
// below 1024 rows, a prefix cache restore's 48-row walk from the grid point at 5952 rounded H apart from the same rows
// inside the 1904-row chunk (Qwen4-35B-A3B tp l0-int8, 6000 ids).
inline bool tp_pf_moe_i8_shared_bf16(const model::Qwen4ExpDesc& card) {
  return pf_moe_i8(card) && card.experts == 256 && card.hidden == 2048 && card.moe_inter == 256;
}
// "pf_moe_i8gu_K2048_N1024[_TBL]": pf_moe_i8_quant + pf_moe_i8_gu; up to 20 sub-groups of 32 columns a work-group;
// Flash-Next's 256 (one card) and 128 (a tp card) columns, each 32 columns two sub-groups of 32 rows (WGR 2)
// x3: an int3 layer's (_X3: pf_moe_i8.cl EXP_BITS 3 - the gate||up with the rotated rows' int8 and pf_moe_i8_hquant)
inline std::string pf_moe_i8_gu_variant(const model::Qwen4ExpDesc& card, bool table, bool x3 = false) {
  return "pf_moe_i8gu_K" + std::to_string(card.hidden) + "_N" + std::to_string(2 * card.moe_inter) + (table ? "_TBL" : "") +
         (x3 ? "_X3" : "");
}
inline unsigned pf_moe_i8_gu_cols(unsigned experts, unsigned ng) {
  if (experts == 512) return ng % 256 == 0 ? 256 : 128;   // Flash-Next (src/kernels/CMakeLists.txt)
  return ng == 1024 ? 32 * 16 : ng;   // N 1024: half the columns
}
// "pf_moe_i8dn_K512_N2048[_TBL]": pf_moe_i8_dn
inline std::string pf_moe_i8_dn_variant(const model::Qwen4ExpDesc& card, bool table, bool x3 = false) {
  return "pf_moe_i8dn_K" + std::to_string(card.moe_inter) + "_N" + std::to_string(card.hidden) + (table ? "_TBL" : "") +
         (x3 ? "_X3" : "");
}
// pf_moe_i8_dn pairs two of the sort's work items a work-group (pf_moe_i8.cl's WGM 2, WGN 1, NB 4: 64 columns a
// work-group, each item's rows two sub-groups of 32): the pair's weight tiles cross L2 once, so half the weight
// traffic a row. The items buffer and the scan's ibound are padded to a multiple of kPfMoeI8Wgm.
inline constexpr unsigned kPfMoeI8Wgm = 2;
inline constexpr unsigned kPfMoeI8DnCols = 64;
inline constexpr unsigned kPfMoeI8QuantRows = 4;   // pf_moe_i8_quant's tokens a work-group

// The int8 walk's binaries (desc.pf_int8) for `card`'s four int4 dense linears (one card's descriptor, or a tp
// card's: model::q4_tp_card) - the rotating quantiser at each K, the requant (_PAD where K is not whole 1024 blocks),
// pf_gemm_i8 and its bf16-output form, each also in 128-row work-groups (pf_gemm_i8_wg_m); and the experts' pf_moe_i8
// binaries where they are built.
// `sh`: the model's shape set (a tp card's widths are no set's: its parent's names the prep's _MR tag).
// A MoE set's walk also binds the forms that make its operands from fp32 (runtime/prefill/fp32_operands.h, each on by
// its switch): the fin storing x's fp32 rows (_F32) and the experts' 64-column groups (_F32_Q64) at every chunk width
// and form, the mixer's quantiser from them, the GDN head's, the attention gate's and the experts' SwiGLU's, and an
// int3 layer's rotations.
inline std::string tp_pf_rot_h_quant_variant(const Q4Shapes& sh);   // below, with the tp card's
inline std::vector<std::string> pf_int8_variants(const model::Qwen4ExpDesc& card, const Q4Shapes& sh) {
  std::vector<std::string> v = {pf_gemm_i8_variant(false), "pf_gemm_i8_B16", pf_gemm_i8_m128_variant("pf_gemm_i8"),
                                pf_gemm_i8_m128_variant("pf_gemm_i8_B16"), pf_hcfin_i8_variant(card.hidden)};
  for (model::Q4LinearId id : {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut, model::Q4LinearId::QsaQkvg,
                               model::Q4LinearId::QsaO}) {
    const unsigned K = card.linear(id).shape.K;
    for (const std::string& b : {pf_quant_had_variant(K), pf_requant_rot_variant(card.linear(id).shape.layout, K % 1024 != 0)})
      if (std::find(v.begin(), v.end(), b) == v.end()) v.push_back(b);
  }
  if (!card.dense()) {
    for (const char* q : {"_F32", "_F32_Q64"}) {
      for (unsigned C : {kPfC, kPfCWide, 8192u, kPfCMax}) v.push_back(pf_hc_up_gemm_variant(C, sh) + q);
      for (bool wide : {false, true}) v.push_back(pf_hcfin_variant(wide, sh) + q);
      if (pf_hc_norm_load(sh)) v.push_back(pf_hc_na_variant(true, sh) + q);
      v.push_back(pf_hcfin_i8_variant(card.hidden) + q);
    }
    v.push_back(pf_quant_had_variant(card.hidden) + "_F32");
    for (const char* pb : {"_F32", "_PB_F32"})
      v.push_back(pf_gated_head_variant(card.gdn_k_heads, card.gdn_v_heads) + (card.gate_silu ? "_OB" : "_SIG_OB") +
                  pb);
    const std::string gate = pf_attn_variant(card.q_heads, card.kv_heads);
    v.push_back((card.kv8 ? kv8_variant(gate) : gate) + "_F32");
  }
  if (pf_moe_i8_built(card))
    for (bool table : {false, true}) {
      v.push_back(pf_moe_i8_gu_variant(card, table));
      v.push_back(pf_moe_i8_gu_variant(card, table) + "_F32");
      v.push_back(pf_moe_i8_dn_variant(card, table));
      if (card.forms.any_int3()) {   // an int3 layer's
        v.push_back(pf_moe_i8_gu_variant(card, table, true));
        v.push_back(pf_moe_i8_gu_variant(card, table, true) + "_F32");
        v.push_back(pf_moe_i8_dn_variant(card, table, true));
      }
    }
  if (card.forms.any_int3()) {   // an int3 layer's rotations from fp32 (q4_int3)
    v.push_back(rot_x_quant_variant(sh));
    v.push_back(tp_pf_rot_h_quant_variant(sh));
  }
  if (card.kv8) {   // over the int8 cache: the writer's int8 q and the sparse rows' int8 scores
    const std::string tag = "Q" + std::to_string(card.q_heads) + "KV" + std::to_string(card.kv_heads);
    v.push_back("pf_attn_prep_kv8_" + tag + mr_tag(sh) + "_I8S");
    v.push_back("q4_pf_sparse_attn_" + tag + "_KV8_I8S");
  }
  return x8_variants(std::move(v), card.forms.int8());
}

// a tensor-parallel card's prefill binaries (src/kernels/CMakeLists.txt's tensor-parallel prefill block, a shape set's
// add_q4_shape_set_tp; the walk: runtime/qwen4exp/qwen4exp_prefill.cc, tp). The card's linears, GDN at half the heads
// (8 / 24 at Flash-Next's), the attention at half the q / kv heads (12 / 1), the MoE at the half width (320) with the
// down's bf16 rows and the card's combine, the fold of the two cards' partials. `sh` the model's set.
inline constexpr unsigned kTpGdnK = 8, kTpGdnV = 24, kTpQHeads = 12, kTpKvHeads = 1;
inline constexpr unsigned kTpPfGuWgN = 128;   // pf_moe_q4gemm_K2560_N640_SILU's columns a work-group (WGN 4)
// x3: an int3 layer's ("..._SHX_X3": the routed items' int3 tiles over the rotated rows)
inline std::string tp_pf_moe_gu_variant(bool table, const Q4Shapes& sh = kFlashNext, bool x3 = false) {   // "pf_moe_q4gemm_K2560_N640_SILU[_TBL]_SHX"
  return pf_moe_q4gemm_variant(sh.hidden, 2 * tp_inter(sh), true, table) + "_SHX" + (x3 ? "_X3" : "");
}
// the card's gate||up with every row read from x through row_tok (A_IDX, no gather): built at q4m's widths, all of the
// card's 512 columns a work-group ("pf_moe_q4gemm_K2048_N512_SILU[_TBL]_AIX"); Flash-Next's card keeps the gather
inline bool tp_pf_moe_gu_aix(const Q4Shapes& sh) { return sh.experts == 256 && sh.hidden == 2048 && sh.inter == 512; }
inline unsigned tp_pf_moe_gu_aix_cols(const Q4Shapes& sh) { return 2 * tp_inter(sh); }
inline std::string tp_pf_moe_gu_aix_variant(bool table, const Q4Shapes& sh) {
  return pf_moe_q4gemm_variant(sh.hidden, 2 * tp_inter(sh), true, table) + "_AIX";
}
inline std::string tp_pf_moe_dn_variant(bool table, const Q4Shapes& sh = kFlashNext, bool x3 = false) {   // "pf_moe_q4gemm_K320_N2560[_TBL]"
  return pf_moe_q4gemm_variant(tp_inter(sh), sh.hidden, false, table) + (x3 ? "_X3" : "");
}
// an int3 layer's prompt rotation of the SwiGLU rows on a tp card ("q4_rot_h_I320_TP_P", q4_exp_rot.cl ROT_ROWS 1)
inline std::string tp_pf_rot_h_variant(const Q4Shapes& sh = kFlashNext) {
  return "q4_rot_h_I" + std::to_string(tp_inter(sh)) + "_TP_P";
}
// the same rotation ending in the 64-column group quantiser, from gate||up's fp32 h ("q4_rot_h_quant_I320_TP_P",
// ROT_Q64; runtime/prefill/fp32_operands.h)
inline std::string tp_pf_rot_h_quant_variant(const Q4Shapes& sh = kFlashNext) {
  return "q4_rot_h_quant_I" + std::to_string(tp_inter(sh)) + "_TP_P";
}
inline std::string tp_pf_combine_variant(const Q4Shapes& sh = kFlashNext) {   // "q4_pf_moe_combine_tp_E512_T10_D2560"
  return "q4_pf_moe_combine_tp_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden);
}
// The card's down over the routed rows only, then the shared expert's down with q4_pf_moe_combine_tp as its epilogue
// (pf_moe_q4gemm COMBINE_TP: the shared rows never written nor read back; the same sums, bitwise) in place of the
// down over every row + q4_pf_moe_combine_tp - at q4m's widths ("pf_moe_q4gemm_K256_N2048_CMB") past 1024 rows.
// Slower below 1024 rows (a grid of C / 64 items) and at Flash-Next's widths (ten slots a row).
inline bool tp_pf_moe_cmb(const Q4Shapes& sh, uint32_t C) { return tp_pf_moe_gu_aix(sh) && C > 1024; }
inline std::string tp_pf_moe_cmb_variant(const Q4Shapes& sh) { return tp_pf_moe_dn_variant(false, sh) + "_CMB"; }
// the fold of the two cards' partials: the mixers' fp32 (_S2) or the MoE's bf16 (_B2, `halves`)
inline std::string tp_pf_fold_variant(bool norm, unsigned C = kPfC, bool halves = false, const Q4Shapes& sh = kFlashNext) {
  return hc_combine_norm_variant(C, halves ? HcSrc::Halves : HcSrc::Slices, 2, norm, sh);
}
inline std::string tp_head_fold_variant(const Q4Shapes& sh = kFlashNext) {
  return hc_combine_norm_variant(1, HcSrc::Halves, 2, true, sh);
}
inline std::string tp_pf_sparse_attn_variant(const Q4Shapes& sh = kFlashNext) {   // "q4_pf_sparse_attn_Q12KV1"
  return "q4_pf_sparse_attn_Q" + std::to_string(sh.q_heads / 2) + "KV" + std::to_string(sh.kv_heads / 2);
}
inline std::string tp_pf_attn_prep_variant(const Q4Shapes& sh = kFlashNext) {
  return pf_attn_prep_q16_variant(sh.q_heads / 2, sh.kv_heads / 2) + mr_tag(sh);
}
inline std::string tp_pf_flash_variant(const Q4Shapes& sh = kFlashNext) {
  return pf_flash_attn_variant(sh.q_heads / 2, sh.kv_heads / 2);
}
inline std::string tp_pf_gate_variant(const Q4Shapes& sh = kFlashNext) { return pf_attn_variant(sh.q_heads / 2, sh.kv_heads / 2); }
// the card's GDN scan: 16 state columns a work-group at 24 heads (_OB_V16: 96 work-groups left the card part idle),
// the one-card form below that
inline std::string tp_pf_gdn_scan_variant(const Q4Shapes& sh = kFlashNext) {
  const unsigned k = sh.gdn_k_heads / 2, v = sh.gdn_v_heads / 2;
  return pf_gdn_scan_variant(k, v) + (v == kTpGdnV ? "_OB_V16" : "_OB");
}
inline std::vector<std::string> tp_prefill_variants(const model::Qwen4ExpDesc& one, bool ple_bf16_scale = true,
                                                   unsigned C = kPfC) {
  const model::Qwen4ExpDesc c = model::q4_tp_card(one, 0);
  const bool wide = C > kPfC;
  const Q4Shapes& sh = shapes(one);
  const unsigned gk = sh.gdn_k_heads / 2, gv = sh.gdn_v_heads / 2;
  std::vector<std::string> v = {
      pf_embed_variant(sh), pf_hc_combine_norm_variant(HcSrc::Embed, true, C, sh),
      pf_hc_combine_norm_variant(HcSrc::None, true, C, sh), tp_pf_fold_variant(true, C, false, sh),
      tp_pf_fold_variant(false, C, false, sh), tp_head_fold_variant(sh), pf_hc_slab_variant(sh),
      pf_gemm_variant(false), pf_gemm_variant(false, wide), pf_hc_up_gemm_variant(C, sh), pf_hcfin_variant(wide, sh),
      pf_gdn_conv_variant(gk, gv), pf_gdn_intra_variant(gk, gv), tp_pf_gdn_scan_variant(sh),
      pf_gdn_front_variant(gk, gv) + "_PL", pf_gdn_front_variant(gk, gv) + "_PL_PB",
      kernels::pf_gemm_bf16c_variant(), kernels::pf_gemm_bf16c_variant(wide),
      pf_gated_head_variant(gk, gv) + (one.gate_silu ? "_OB_PB" : "_SIG_OB_PB"),
      pf_ab_slab_variant(sh), kernels::pf_gdn_gate_gemm_variant(gk, gv, kPfAbPitch),
      pf_gated_head_variant(gk, gv) + (one.gate_silu ? "_OB" : "_SIG_OB"),
      pf_bf16_slab_variant(sh.hidden, sh.idx_n()), tp_pf_attn_prep_variant(sh), pf_qsa_variant(C, false, sh),
      tp_pf_flash_variant(sh), tp_pf_sparse_attn_variant(sh), tp_pf_gate_variant(sh),
      pf_gemm_small_variant(2, 2, 4, false), pf_gemm_small_variant(4, 2, 4, false),   // chunks of <= 1024 rows
      pf_gemm_q4_variant(4, 1, 1, 0, false), pf_gemm_q4_variant(8, 1, 2, 0, false)};   // <= 384 rows: int4 read directly
  if (sh.experts)
    for (const std::string& n :
         {tp_pf_fold_variant(true, C, true, sh), tp_pf_fold_variant(false, C, true, sh), pf_router_slab_variant(sh),
          pf_route_gemm_variant(sh), pf_moe_variant(sh), pf_moe_sort_mw_variant(sh.experts, sh.top_k),
          tp_pf_moe_gu_variant(false, sh), tp_pf_moe_dn_variant(false, sh), tp_pf_moe_gu_variant(true, sh),
          tp_pf_moe_dn_variant(true, sh), tp_pf_combine_variant(sh),
          // the partial sums crossing as int8 rows (runtime/prefill/tp_i8_sums.h): the two halves added, their fold
          kernels::pf_tp_i8_variant(sh.hidden), pf_hc_combine_norm_variant(HcSrc::Y, true, C, sh),
          pf_hc_combine_norm_variant(HcSrc::Y, false, C, sh), hc_combine_norm_variant(1, HcSrc::Y, 0, true, sh)})
      v.push_back(n);
  if (sh.experts && one.forms.any_int3()) {   // an int3 layer's GEMMs and rotations
    for (bool table : {false, true}) {
      v.push_back(tp_pf_moe_gu_variant(table, sh, true));
      v.push_back(tp_pf_moe_dn_variant(table, sh, true));
    }
    v.push_back(rot_x_variant(sh));
    v.push_back(tp_pf_rot_h_variant(sh));
  }
  if (tp_pf_moe_gu_aix(sh))   // from kQ4AixMinRows rows: no gather
    for (bool table : {false, true}) v.push_back(tp_pf_moe_gu_aix_variant(table, sh));
  if (tp_pf_moe_gu_aix(sh)) v.push_back(tp_pf_moe_cmb_variant(sh));   // tp_pf_moe_cmb's binary
  if (pf_hc_down_tail(sh))
    for (unsigned m : {kernels::kPfGemmTailM, 64u}) v.push_back(kernels::pf_gemm_tail_variant(m));
  else
    v.push_back(kernels::pf_gemm_m64_variant());
  push_hc_norm_load(v,
                    {pf_hc_combine_norm_variant(HcSrc::Embed, true, C, sh),
                     pf_hc_combine_norm_variant(HcSrc::None, true, C, sh), tp_pf_fold_variant(true, C, false, sh),
                     tp_pf_fold_variant(true, C, true, sh)},
                    sh);
  if (sh.experts && pf_hc_norm_load(sh)) v.push_back(pf_hc_combine_norm_variant(HcSrc::Y, true, C, sh) + "_RS");
  if (sh.ple_heads)
    for (const std::string& n : {pf_ple_gather_variant(ple_bf16_scale, C, false, sh),
                                 pf_bf16_slab_variant(sh.ple_e(), sh.ple_kv_n()), pf_ple_variant(C, sh)})
      v.push_back(n);
  for (const model::Q4LinearId id :
       {model::Q4LinearId::GdnQkvz, model::Q4LinearId::QsaQkvg, model::Q4LinearId::GdnOut}) {
    const model::Q4Linear l = c.linear(id);
    v.push_back(pf_int4_slab_variant(l.shape.K, l.shape.N, wide, l.shape.layout));
  }
  if (one.dense())   // the card's gate||up half; down is out_proj's half, its crossing the mixer's
    for (const std::string& n : pf_dense_variants(c, C, false, sh)) v.push_back(n);
  return x8_variants(std::move(v), one.forms.int8());
}

// =================================================================================================================
// Qwen3.8-Flash-Next's MTP head and verify lists by name - the host half of src/kernels/
// CMakeLists.txt's block (B70_Q4EXP and B70_MTP). What the lists bind (runtime/qwen4exp/qwen4exp_capture.cc):
//   verify at M = k + 1 (1..4), every device: decode list at M rows - every kernel rebuilt at M = 2..4 (the
//     q4_ sources, attn_prep _Q24KV2 / _S1, prep_gated_head _SIG, embed_gather D2560, the GEMVs at this family's
//     shapes) - with the GDN step `gdn_step_defer_M<M>_G1` (verify-cost-m8's DEFERRED build, no per-row state,
//     the committed rows replayed by the next launch; PEND_PAR = ONE layer's pending rows: the engine lays a layer's
//     two parities side by side, layer-major, so it does not bake a layer count - Qwen3.8's `gdn_step_defer_M<M>`
//     bakes 48 layers a parity) and, on the PLE layer at M > 1, q4_pf_ple (three-launch
//     cut of q4_ple_block, which is M = 1 only) at C = 4; argmax_stage1_M<M> is Qwen3.8's (vocab 248077 used);
//   the head's KV pass in every verify list (last device): q4_mtp (norm, fuse) at M, fc_embedding gemv_bf16 {2560,
//     2560} at M and fc_hidden at M = 4 a row, the attn side's gated residual (_X: H materialised by the fuse), the
//     head's bf16 q||gate||k||v and indexer at M, attn_prep _Q24KV2_S1 and q4_qsa at M;
//   a draft step (M = 1): q4_mtp_M1, the fc's, the head's QSA layer (bf16 dense, int4 experts, bf16 shared: _SHB) and
//     its final mixer, lm_head, argmax - every M = 1 decode binary but q4_mtp and the fc's;
//   the prefill's head pass (M = kPfC): q4_mtp _PF (the chunk's ids), the fc's as bf16 slabs {2560, 2560}, then the prefill's
//     binaries (combine _X / _Y_NN, the HC down slab, up_mix, the k||v slab of q||gate||k||v, the indexer slab,
//     pf_attn_prep_q16, q4_qsa _PF).
// The norm form of pre_fc_norm_hidden is a binary: `_SINGLE` (one RMS over the row's 10240, vLLM's) or
inline constexpr unsigned kMtpVerifyRows = 4;   // = runtime::qwen4exp::kVerifyRows
inline constexpr unsigned kMtpWg = 256;
// "q4_mtp_M1_SINGLE", + "_PF" at M = kPfC (the prefill's head pass: tokens from the chunk's ids).
inline std::string mtp_variant(unsigned M, bool pf = false, const Q4Shapes& sh = kFlashNext) {
  return "q4_mtp" + m_(M) + "_SINGLE" + (pf ? "_PF" : "") + hc_tag(sh);
}
// The DEFERRED builds' column work-groups a head: GDN_COLS 64 (src/kernels/CMakeLists.txt), a work-item a state column
inline constexpr unsigned kGdnDeferChunks = kGdnHd / 64;
inline std::string gdn_defer_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {   // + _GK<k>V<v> off 16 / 48, as tp's
  return "gdn_step_defer_M" + std::to_string(M) + gdn_suffix(sh.gdn_k_heads, sh.gdn_v_heads) + "_G1";
}
// The list over several requests' verifies: every request's DEFERRED step in one launch (_RUNS4 / _RUNS8, grid z a request, each
// at its run's rows from the segment table; gdn_step.cl's RUNS) - M kMtpVerifyRows when every run is 4 rows, kDfRows
// when one is 8 (beside the drafter). Columns a work-group (GDN_COLS): 128 for two requests at 8 rows (grid (heads, 1,
// 2): qwen4exp_kernels_test --bench-gdn-runs, us a layer at 64 / 128 columns, q4m 31.6 / 29.3, its tp card 18.7 /
// 17.8, Flash-Next 43.4 / 40.5), else 64 (8 + 4 + 4 rows 35.6 / 36.9, 21.7 / 23.3, 48.8 / 50.6; 4-row runs level or
// slower at 128).
inline constexpr unsigned gdn_runs_cols(unsigned M, unsigned runs) { return M == 8 && runs == 2 ? 128 : 64; }   // kDfRows
inline std::string gdn_defer_runs_variant(unsigned M, unsigned runs, const Q4Shapes& sh = kFlashNext) {
  return runs_variant(gdn_defer_variant(M, sh), runs) + (gdn_runs_cols(M, runs) == 128 ? "_C128" : "");
}
// the tp card's list over several requests' verifies (the drafter's runs): their DEFERRED steps in one launch
inline std::string tp_gdn_defer_runs_variant(unsigned M, unsigned runs, const Q4Shapes& sh = kFlashNext) {
  return runs_variant(tp_gdn_defer_variant(M, sh), runs) + (gdn_runs_cols(M, runs) == 128 ? "_C128" : "");
}
static_assert(gdn_pend_layer_bytes(16, kGdnHeads) == 1073152, "src/kernels/CMakeLists.txt's PEND_PAR (_G1)");
inline std::string pf_ple_verify_variant(const Q4Shapes& sh = kFlashNext) { return pf_ple_variant(kMtpVerifyRows, sh); }   // q4_pf_ple_C4
// The 16-row lists (kWideRows) bind their bf16 GEMVs as ROWG groups on gemv_bf16.cl's scalar chain (every row bitwise
// the 16-row build's), G rows a group so a launch holds about 64 work-groups: Qwen4-35B-A3B a||b 2 rows a group, the
// router 4, the indexer and q||k||v 8; Flash-Next a||b 2, the router and the indexer 8. src/kernels/CMakeLists.txt's
// add_gemv_bf16_rowg holds the rule too.
// `_RGS`: ROWG on the scalar chain (kernels::gemv_bf16_variant's `_RG` builds are Qwen3.8's, on the DPAS).
inline constexpr unsigned bf16_rowg_rows(unsigned N) {
  const unsigned wgs = N / gemv_bf16_tiling(N).cols;
  return wgs <= 8 ? 2 : wgs <= 20 ? 4 : 8;
}
// A tp card's 32- and 64-row lists run the same groups (grid (M / G, N / cols)).
inline std::string bf16_m_variant(unsigned M, unsigned K, unsigned N) {
  return M == 16 || M == 32 || M == 64 ? gemv_bf16_variant(bf16_rowg_rows(N), K, N, gemv_bf16_tiling(N)) + "_RGS"
                 : gemv_bf16_variant(M, K, N, gemv_bf16_tiling(N));
}
// a||b at M rows: one card's even lists from 4 rows run it as the 16-row lists' row groups (the _RGS build at
// bf16_rowg_rows(kAbN) rows, grid (M / rows, column tiles)) - more sub-groups on the same per-row chains, every row
// bitwise the M-row build's; tp's 2..8-row lists keep the M-row build.
inline bool ab_rowg(unsigned M) { return M >= 4 && M % bf16_rowg_rows(kAbN) == 0; }
inline std::string ab_m_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return bf16_m_variant(ab_rowg(M) ? 16 : M, sh.hidden, kAbN);
}
inline std::string fc_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {   // gemv_bf16_M<M>_K2560_N2560
  return bf16_m_variant(M, sh.hidden, sh.hidden);
}
// The dense / head linears at M rows (M = 1 helpers above are these at M = 1). The int4 / int8 forms
// by `k` - gemv_kind(M) in the lists (gemv / gemv_i8w at M = 1, gemm_sm at M >= 2, kSmallMTuning's Flash-Next rows),
// Gemv under the tests' override (runtime::CaptureOptions::force_linear) and by default here.
inline std::string qkvz_m_variant(unsigned M, LinearKind k = LinearKind::Gemv, const Q4Shapes& sh = kFlashNext) {
  return int4_linear_variant(k, M, sh.hidden, sh.qkvz_n(), 1, 0);
}
inline std::string qkvg_m_variant(unsigned M, bool int4, LinearKind k = LinearKind::Gemv, const Q4Shapes& sh = kFlashNext) {
  return int4 ? int4_linear_variant(k, M, sh.hidden, sh.qkvg_n(), 2, 0) : bf16_m_variant(M, sh.hidden, sh.qkvg_n());
}
inline std::string out_m_variant(unsigned M, LinearKind k = LinearKind::Gemv, const Q4Shapes& sh = kFlashNext) {
  return int4_linear_variant(k, M, sh.z_n(), sh.hidden, 8, 0);
}
inline std::string lm_head_m_variant(unsigned M, bool int8, LinearKind k = LinearKind::Gemv, const Q4Shapes& sh = kFlashNext) {
  return int8 ? int8_linear_variant(k, M, sh.hidden, sh.vocab) : bf16_m_variant(M, sh.hidden, sh.vocab);
}

// Every binary a verify list at M binds (one device or the last of two: the union), for the head form, the PLE
// scale form. Two cards add nothing new (the materialising _Y_NN is every list's).
inline std::vector<std::string> verify_variants(unsigned M, bool int8_head, bool ple_bf16_scale,
                                                LinearKind k, const Q4Shapes& sh = kFlashNext) {
  const unsigned S = kHcSlicesInt4;
  std::vector<std::string> v = {
      embed_variant(M, sh),
      hc_combine_norm_variant(M, HcSrc::Embed, 0, true, sh),
      hc_combine_norm_variant(M, HcSrc::Slices, S, true, sh),
      hc_combine_norm_variant(M, HcSrc::None, 0, true, sh),
      hc_down_i8_variant(M, true, up_mix_act(M, true, sh), sh, hc_down_i8_mr(M)),
      hc_down_i8_variant(M, false, up_mix_act(M, false, sh), sh, hc_down_i8_mr(M)),
      hc_up_mix_variant(M, true, true, sh, up_mix_act(M, true, sh)),
      hc_up_mix_variant(M, false, true, sh),
      qkvz_m_variant(M, k, sh),
      ab_m_variant(M, sh),
      gdn_defer_variant(M, sh),
      gated_head_q4_variant(M, sh),
      out_m_variant(M, k, sh),
      qkvg_m_variant(M, true, k, sh),
      bf16_m_variant(M, sh.hidden, sh.idx_n()),
      attn_prep_q4_variant(M, 2u, sh),
      qsa_variant(M, false, sh),
      qsa_attn_variant(M, sh),
      lm_head_m_variant(M, int8_head, k, sh),
      argmax1_variant(M),
      argmax2_variant(),
      // the head's KV pass
      mtp_variant(M, false, sh),
      fc_variant(M, sh),
      fc_variant(kMtpVerifyRows, sh),
      qkvg_m_variant(M, false, LinearKind::Gemv, sh),
      attn_prep_q4_variant(M, 1u, sh),
  };
  if (sh.experts)
    for (const std::string& n : {hc_combine_norm_variant(M, HcSrc::Y, 0, true, sh), hc_combine_norm_variant(M, HcSrc::Y, 0, false, sh),
                                 bf16_m_variant(M, sh.hidden, router_n(sh)), route_variant(M, sh),
                                 moe_variant(M, false, false, M > 1 || moe_union_one_row(sh), false, sh),   // the union read
                                 moe_variant(M, false, true, M > 1 || moe_union_one_row(sh), false, sh)})
      v.push_back(n);
  if (sh.ple_heads)
    for (const std::string& n : {ple_gather_variant(M, ple_bf16_scale, false, sh),
                                 ple_gather_variant(M, true, true, sh),   // --n-gram-location ssd
                                 bf16_m_variant(M, sh.ple_e(), sh.ple_kv_n()),
                                 M == 1 ? ple_block_variant(1, sh) : pf_ple_verify_variant(sh)})
      v.push_back(n);
  return v;
}
// Without `k`: the lists' rule, gemm_sm (at M = 1 where the shape's row is built there, kernels::int4_linear_variant).
inline std::vector<std::string> verify_variants(unsigned M, bool int8_head, bool ple_bf16_scale) {
  return verify_variants(M, int8_head, ple_bf16_scale, LinearKind::SmallM);
}
inline std::vector<std::string> verify_variants(const model::Qwen4ExpDesc& d, unsigned M, bool int8_head,
                                                bool ple_bf16_scale, LinearKind k) {
  std::vector<std::string> v = verify_variants(M, int8_head, ple_bf16_scale, k, shapes(d));
  if (d.dense())
    for (const std::string& n : dense_variants(d, M, k, shapes(d))) v.push_back(n);
  return kv8_variants(v, d.kv8);
}
inline std::vector<std::string> verify_variants(const model::Qwen4ExpDesc& d, unsigned M, bool int8_head,
                                                bool ple_bf16_scale) {
  return verify_variants(d, M, int8_head, ple_bf16_scale, LinearKind::SmallM);
}
// The 16-row verify list (prompt lookup's long runs; src/kernels/CMakeLists.txt's 16-row block, runtime::qwen4exp::
// kWideRows): the verify list's walk at 16 rows, its ids in Control::wide_cur / wide_out. Where a rejected row would
// overwrite a ring slot the next step reads, the list writes none and the commit list writes the accepted rows':
// the indexer prep is q4_qsa.cl's prefill form at the GEMV's pitch (wide_qsa_variant: q4_qsa_ring is its commit
// launch), the PLE gather its prefill form (ids from wide_cur) and the PLE block q4_pf_ple at C = 16 (its ring launch
// at the commit). The CPU route's MoE build (q4_moe_M16_..._TBL_U_CPU) is bound where the engine has the route.
// The 8-row verify lists (the DFlash drafter's up to 7 drafts; the 8-row block, runtime::qwen4exp::kDfRows) are the
// same form at M = 5..8 rows: a 5..8-row launch would overwrite tail-ring slots of the open block, so their ring
// writes move to the commit list as well. Their ids are Control::cur_token / out_token (8 slots: the narrow lists'
// embed_gather and argmax_stage2), the engine copying them to wide_cur for the PLE gather and the commit's ring.
inline constexpr unsigned kWideRows = 16;
inline constexpr unsigned kDfRows = 8;
// A tp card's list over five to eight requests beside the drafter (q4m): every request its kMtpVerifyRows rows at
// slot x 4, one list a card whichever of them step (runtime::qwen4exp::kTpRows); over nine to sixteen requests the
// same list at 64 rows (kTpRows64).
inline constexpr unsigned kTpRows = 32;
inline constexpr unsigned kTpRows64 = 64;
// whether M is one of those lists' rows
inline constexpr bool tp_deep_rows(unsigned M) { return M == kTpRows || M == kTpRows64; }
// q4_qsa_M16_T512_W1024_PF_I4H_LD640 (decode's select width; the GEMV's pitch: the set's idx_n)
inline std::string wide_qsa_variant(unsigned M = kWideRows, const Q4Shapes& sh = kFlashNext) {
  return qsa_variant(M, true, sh) + mr_tag(sh) + "_PF_I4H_LD" + std::to_string(sh.idx_n());
}
inline std::string wide_ple_variant(unsigned M = kWideRows, const Q4Shapes& sh = kFlashNext) {   // q4_pf_ple_C16
  return pf_ple_variant(M, sh);
}
// The MoE at 16 (or 5..8) rows: the union read with its schedule written once a layer (q4_moe_union.cl UNION_PLAN:
// q4_moe_plan, gate||up, the down over its sets into fp32 [M][11][2560] partials, q4_moe_finish); _CPU with the CPU
// route. Its gate||up the DPAS, or where wide_moe_scalar the rows form's scalar chain (PL_ROWS: grids' y x
// kRowsMoeChunks).
inline std::string wide_moe_variant(unsigned M, bool table, bool cpu = false, const Q4Shapes& sh = kFlashNext) {
  return moe_variant(M, false, table, true, false, sh) + "_PL" + (cpu ? "_CPU" : "");
}
// The list over several requests' 4-row verifies: the same schedule, each pair's gate||up the 4-row _U's scalar chain
// (q4_moe_union.cl PL_ROWS), so each row is its own verify's bitwise.
// Each set's pairs in chunks (q4_moe_union.cl PL_UNITS): its gate||up and down grids' y x kRowsMoeChunks.
inline std::string rows_moe_variant(unsigned M, bool table, const Q4Shapes& sh = kFlashNext, bool cpu = false) {
  return moe_variant(M, false, table, true, false, sh) + "_PLR" + (cpu ? "_CPU" : "");
}
inline constexpr unsigned kRowsMoeChunks = 4;
// The wide lists' MoE finish with the next gated residual's combine and norm (q4_moe_union.cl HC_TAIL,
// qwen4exp/q4_hc_tail.h): q4_moe_finish(route, part, ctrl, H, inj, norm_w, xn), one work-group of kHcTailWg a row,
// grid (1, M) - bitwise q4_moe_finish + q4_hc_combine_norm _Y. Its build holds the finish alone.
inline constexpr unsigned kHcTailWg = 1024;
inline std::string wide_moe_tail_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return wide_moe_variant(M, false, false, sh) + "_HCT";
}
inline constexpr unsigned kWideMoeFinishWg = 256;
// q4_moe_plan's work-group: a routed pair a work-item (q4_moe_union.cl WG_PLAN), so 512 past 255 pairs (a 32-row list)
// and 1024 past 511 (a 64-row list)
inline constexpr unsigned wide_moe_plan_wg(unsigned M = kWideRows, unsigned top_k = kTopK) {
  return M * top_k < 256 ? 256 : M * top_k < 512 ? 512 : 1024;
}
inline constexpr unsigned wide_moe_plan_words(unsigned M = kWideRows, unsigned top_k = kTopK) {
  return 1 + 4 * (M * top_k + 1) + M * (top_k + 1) + M;
}
// `head`: the MTP head's KV pass in the list (the drafter's lists have none).
inline std::vector<std::string> wide_variants(const model::Qwen4ExpDesc& d, bool int8_head, bool ple_bf16_scale,
                                              unsigned M = kWideRows, bool head = true) {
  const unsigned S = kHcSlicesInt4;
  const LinearKind k = LinearKind::SmallM;
  const Q4Shapes& sh = shapes(d);
  std::vector<std::string> v = {
      embed_variant(M, sh),
      hc_combine_norm_variant(M, HcSrc::Embed, 0, true, sh),
      hc_combine_norm_variant(M, HcSrc::Slices, S, true, sh),
      hc_combine_norm_variant(M, HcSrc::None, 0, true, sh),
      hc_down_i8_variant(M, true, up_mix_act(M, true, sh), sh, hc_down_i8_mr(M)),
      hc_down_i8_variant(M, false, up_mix_act(M, false, sh), sh, hc_down_i8_mr(M)),
      hc_up_mix_variant(M, true, true, sh, up_mix_act(M, true, sh)),
      hc_up_mix_variant(M, false, true, sh),
      qkvz_m_variant(M, k, sh),
      ab_m_variant(M, sh),
      gdn_defer_variant(M, sh),
      gated_head_q4_variant(M, sh),
      out_m_variant(M, k, sh),
      qkvg_m_variant(M, true, k, sh),
      bf16_m_variant(M, sh.hidden, sh.idx_n()),
      attn_prep_q4_variant(M, 2u, sh),
      wide_qsa_variant(M, sh),
      qsa_attn_variant(M, sh),
      lm_head_m_variant(M, int8_head, k, sh),
      argmax1_variant(M),
      argmax_stage2_variant(M),
  };
  if (sh.experts)
    for (const std::string& n : {hc_combine_norm_variant(M, HcSrc::Y, 0, true, sh), hc_combine_norm_variant(M, HcSrc::Y, 0, false, sh),
                                 bf16_m_variant(M, sh.hidden, router_n(sh)), route_variant(M, sh),
                                 wide_moe_variant(M, false, false, sh), wide_moe_variant(M, true, false, sh),
                                 wide_moe_tail_variant(M, sh)})
      v.push_back(n);
  if (sh.ple_heads)
    for (const std::string& n : {pf_ple_gather_variant(ple_bf16_scale, M, false, sh),
                                 pf_ple_gather_variant(true, M, true, sh),   // --n-gram-location ssd
                                 bf16_m_variant(M, sh.ple_e(), sh.ple_kv_n()), wide_ple_variant(M, sh)})
      v.push_back(n);
  if (d.dense())
    for (const std::string& n : dense_variants(d, M, k, sh)) v.push_back(n);
  if (head)   // the head's KV pass
    for (const std::string& h : {mtp_variant(M, false, sh), fc_variant(M, sh), fc_variant(kMtpVerifyRows, sh),
                                 qkvg_m_variant(M, false, LinearKind::Gemv, sh), attn_prep_q4_variant(M, 1u, sh)})
      v.push_back(h);
  return kv8_variants(v, d.kv8);
}

// The 16-row list under tp (src/kernels/CMakeLists.txt's tp 16-row block): a card's binaries at its shapes beyond the
// one-card 16-row list's replicated ones. The MoE: the union read with its schedule at the half width (q4_moe_plan,
// gate||up, the down into the card's fp32 partials [16][11][2560]), the card's own combine (q4_moe_finish_part: the
// routed sum and the shared partial [16][2][2560]), the two cards' summed by tp_send + tp_sum over them as one
// [16][2 x 2560] row block (kTpWideMoeFoldG chunks a row), then q4_moe_finish_sum into y.
// cpu (_TBL only): the card's host-RAM half experts computed on the CPU.
// The 8-row lists under tp (the DFlash drafter's up to 7 drafts; the tp 8-row block) are the same form at M = 5..8
// rows, over the same 16-row landings (TP_MROWS 16: lists of fewer rows advance the counters of the rows they skip).
// Its gate||up as wide_moe_variant's (wide_moe_scalar: the rows form's scalar chain).
inline std::string tp_wide_moe_variant(unsigned M, bool table, bool cpu = false, const Q4Shapes& sh = kFlashNext) {
  return "q4_moe_M" + std::to_string(M) + "_E" + std::to_string(sh.experts) + "_T" + std::to_string(sh.top_k) + "_D" +
         std::to_string(sh.hidden) + "_I" + std::to_string(tp_inter(sh)) + "_SH4" + std::string(table ? "_TBL" : "") +
         "_U_PL" + (cpu ? "_CPU" : "");
}
// the tp card's list over several requests in one 32-row list: the rows form (q4_moe_union.cl PL_ROWS PL_DPAS) with the
// tp finish, grids' y x kRowsMoeChunks
inline std::string tp_rows_moe_variant(unsigned M, bool table, const Q4Shapes& sh = kFlashNext, bool cpu = false) {
  return tp_wide_moe_variant(M, table, false, sh) + "R" + (cpu ? "_CPU" : "");
}
// q4_moe_finish_mail with the next combine and norm (HC_TAIL): (route, part, peer_box, box, state, spin_limit, rank,
// ctrl, H, inj, norm_w, xn), grid (1, M), WG kHcTailWg
inline std::string tp_wide_moe_tail_variant(unsigned M, const Q4Shapes& sh = kFlashNext) {
  return tp_wide_moe_variant(M, false, false, sh) + "_HCT";
}
// the [16][2 x hidden] row block's fold groups (128 columns each): 40 at Flash-Next's hidden 2560
inline constexpr unsigned tp_wide_moe_fold_g(const Q4Shapes& sh = kFlashNext) { return 2 * sh.hidden / 128; }
inline constexpr unsigned kTpWideMoeFoldG = tp_wide_moe_fold_g();
// (the engine's marker for the block: a set's name, so only a set with the block builds its wide lists)
inline std::string tp_wide_moe_cross_variant(unsigned rank, unsigned M = kWideRows, const Q4Shapes& sh = kFlashNext) {
  return "tp_cross_M" + std::to_string(M) + "_K" + std::to_string(2 * sh.hidden) + "_G" +
         std::to_string(2 * sh.hidden / 128) + "_S1_X_R" + std::to_string(rank) + "_sum";
}
// A tp card's int8 head half at M rows: gemm_sm_i8w at every M (kSmallMTuning's row; the plain step's too, so its
// logits rows are the verify lists').
inline std::string tp_head_variant(unsigned M, unsigned hidden, unsigned vocab) {
  return kernels::gemm_sm_variant(M, *kernels::small_m_tuning(hidden, vocab, 1, 2));
}
// (bf16 KV names: kv8_variants gives the int8 KV twins.)
// `sh`: the model's shape set (the card's widths are half its heads, expert width and vocabulary).
// At kTpRows (q4m's and Flash-Next's list over five to eight requests) the shared rows' binaries: gemm_sm_wide's row chunk (out_proj /
// o_proj with the send to the 32-row landing), the crossing's sum, the GDN step over up to 8 runs (_RUNS8), the rows
// form's MoE (tp_rows_moe_variant), no HC tails (Q4Shapes::hc_tail_rows is 16); tp_rows_variants the replicated ones.
// At kTpRows64 (nine to sixteen requests) the same at 64 rows over up to 16 runs (_RUNS16).
inline std::vector<std::string> tp_wide_variants(const model::Qwen4ExpDesc& card, unsigned rank, bool table,
                                                 unsigned M = kWideRows, const Q4Shapes& sh = kFlashNext) {
  const unsigned L = card.linear(model::Q4LinearId::GdnQkvz).shape.layout;   // 4 on the W8A16 export
  if (tp_deep_rows(M)) {
    std::vector<std::string> v = {
        kernels::gemm_sm_variant(M, *kernels::small_m_tuning(sh.hidden, card.qkvz_n(), 1, L)),
        kernels::gemm_sm_variant(M, *kernels::small_m_tuning(sh.hidden, card.qkvg_n(), 2, L)),
        tp_wide_out_variant(card.q_n(), M, sh, L),
        tp_wide_sum_variant(rank, M, sh),
        tp_gdn_defer_runs_variant(kMtpVerifyRows, M / kMtpVerifyRows, sh),
        tp_gated_head_q4_variant(M, card.gate_silu, sh),
        tp_attn_prep_variant(M, sh),
        tp_qsa_attn_variant(M, sh),
        tp_rows_moe_variant(M, table, sh),
        tp_head_variant(M, sh.hidden, card.vocab),
        kernels::tp_argmax_variant(M, card.vocab, card.vocab_used, rank * card.vocab),
        kernels::tp_argmax_variant(kDfRows, card.vocab, card.vocab_used, rank * card.vocab),   // each run's stage 2
    };
    if (card.gdn_z_n() != card.q_n()) v.push_back(tp_wide_out_variant(card.gdn_z_n(), M, sh, L));
    if (card.forms.any_int3())
      for (const std::string& n : {tp_rows_moe_variant(M, table, sh) + "_X3", rot_x_variant(sh), rot_h_variant(M, true, sh)})
        v.push_back(n);
    return x8_variants(std::move(v), card.forms.int8());
  }
  std::vector<std::string> v = {
      kernels::gemm_sm_variant(M, *kernels::small_m_tuning(sh.hidden, card.qkvz_n(), 1, L)),
      kernels::gemm_sm_variant(M, *kernels::small_m_tuning(sh.hidden, card.qkvg_n(), 2, L)),
      tp_wide_out_variant(card.q_n(), M, sh, L),
      tp_wide_sum_variant(rank, M, sh),
      tp_gdn_defer_variant(M, sh),
      tp_gated_head_q4_variant(M, card.gate_silu, sh),
      tp_attn_prep_variant(M, sh),
      tp_qsa_attn_variant(M, sh),
      tp_wide_moe_variant(M, table, false, sh),
      tp_wide_moe_tail_variant(M, sh),
      tp_wide_sum_tail_variant(rank, M, sh),
      tp_wide_moe_cross_variant(rank, M, sh),
      tp_head_variant(M, sh.hidden, card.vocab),
      kernels::tp_argmax_variant(M, card.vocab, card.vocab_used, rank * card.vocab),
  };
  if (card.gdn_z_n() != card.q_n()) v.push_back(tp_wide_out_variant(card.gdn_z_n(), M, sh, L));   // out_proj's K
  if (card.forms.any_int3())
    for (const std::string& n : {tp_wide_moe_variant(M, table, false, sh) + "_X3", rot_x_variant(sh), rot_h_variant(M, true, sh)})
      v.push_back(n);
  return x8_variants(std::move(v), card.forms.int8());
}
// The replicated rows' one-card binaries a tp card's kTpRows (or kTpRows64) list binds: the embedding from
// Control::deep_cur, the combines and norms, the HC down / up-mix pairs, the route (its bf16 GEMVs are the 16-row
// list's row groups).
inline std::vector<std::string> tp_rows_variants(const Q4Shapes& sh, unsigned M = kTpRows) {
  std::vector<std::string> v = {embed_variant(M, sh), route_variant(M, sh)};
  for (HcSrc src : {HcSrc::Embed, HcSrc::Slices, HcSrc::Y}) v.push_back(hc_combine_norm_variant(M, src, 1, true, sh));
  for (bool inject : {true, false}) {
    v.push_back(hc_up_mix_variant(M, inject, true, sh));
    v.push_back(hc_down_i8_variant(M, inject, up_mix_act(M, inject, sh), sh, hc_down_i8_mr(M)));
  }
  if (sh.ple_heads) {   // the PLE prologue's _Y_NN, the next combine's _X
    v.push_back(hc_combine_norm_variant(M, HcSrc::Y, 1, false, sh));
    v.push_back(hc_combine_norm_variant(M, HcSrc::None, 1, true, sh));
  }
  return v;
}

// Every binary a tensor-parallel card's decode (M = 1) or verify (M = 1..4) list binds at rank `rank` (the card's halves
// and the replicated one-card rows; the MoE's union read unless `per_row`), bf16 KV - runtime/qwen4exp/
// qwen4exp_capture.cc's check_tp, and tests/kernels/qwen4exp_variant_names_test.cc against a set's tp block. The
// linears and the head's half are the wide lists' gemm_sm rows at every M (out_proj / o_proj's with the send, tp_sum
// over its one slice), so a row's bits do not depend on the list that computes it.
inline std::vector<std::string> tp_decode_variants(const model::Qwen4ExpDesc& one, unsigned rank, bool table, unsigned M,
                                                   bool verify, bool per_row = false) {
  const Q4Shapes& sh = shapes(one);
  const model::Qwen4ExpDesc c = model::q4_tp_card(one, rank);
  const unsigned L = c.linear(model::Q4LinearId::GdnQkvz).shape.layout;   // 4 on the W8A16 export
  std::vector<std::string> v = {
      embed_variant(M, sh), verify ? tp_gdn_defer_variant(M, sh) : tp_gdn_variant(sh),
      tp_gated_head_q4_variant(M, one.gate_silu, sh), tp_attn_prep_variant(M, sh), tp_qsa_attn_variant(M, sh),
      tp_wide_sum_variant(rank, M, sh), hc_combine_norm_variant(M, HcSrc::Slices, 1, true, sh),
      qsa_variant(M, false, sh), kernels::gemm_sm_variant(M, *kernels::small_m_tuning(one.hidden, c.qkvz_n(), 1, L)),
      kernels::gemm_sm_variant(M, *kernels::small_m_tuning(one.hidden, c.qkvg_n(), 2, L)),
      tp_wide_out_variant(c.q_n(), M, sh, L), tp_head_variant(M, one.hidden, c.vocab),
      kernels::tp_argmax_variant(M, c.vocab, c.vocab_used, rank * c.vocab)};
  if (c.gdn_z_n() != c.q_n()) v.push_back(tp_wide_out_variant(c.gdn_z_n(), M, sh, L));   // out_proj's K beside o_proj's
  if (verify && M > 1 && sh.ple_heads) v.push_back(pf_ple_verify_variant(sh));
  if (one.dense()) {   // the card's gate||up half and its SiLU, the PLE prologue's fold of tp_sum's row
    const model::GemvShape gu = c.linear(model::Q4LinearId::MlpGateUp).shape;
    v.push_back(kernels::gemv_variant(M, gu.K, gu.N, gu.S, 0));
    v.push_back(dense_silu_variant(M, c.dense_inter, gu.S));
    v.push_back(hc_combine_norm_variant(M, HcSrc::Slices, 1, false, sh));
  } else {
    v.push_back(tp_moe_mail_variant(table, M, false, false, sh));   // q4_moe_finish_mail (and the per-row MoE)
    v.push_back(tp_moe_mail_variant(table, M, (M > 1 || moe_union_one_row(sh)) && !per_row, false, sh));
    v.push_back(route_variant(M, sh));
    if (one.forms.any_int3()) {   // an int3 layer's MoE (the per-row and union binaries) and its rotations
      v.push_back(tp_moe_mail_variant(table, M, false, false, sh, true));
      v.push_back(tp_moe_mail_variant(table, M, M > 1 && !per_row, false, sh, true));
      v.push_back(rot_x_variant(sh));
      v.push_back(rot_h_variant(M, true, sh));
    }
  }
  return x8_variants(std::move(v), one.forms.int8());
}

// Every binary a draft step binds (the last device, M = 1): the head's layer is bf16 dense and bf16 shared
// (loader::q4_mtp_desc) with int4 experts, whatever the main model's form.
// A dense set's head runs its dense MLP (bf16, dense_head_variants; the final mixer folds its one slice) in place of
// the router, the route and the MoE.
inline std::vector<std::string> draft_variants(bool int8_head, const Q4Shapes& sh = kFlashNext) {
  std::vector<std::string> v = {
      mtp_variant(1, false, sh),
      fc_variant(1, sh),
      fc_variant(kMtpVerifyRows, sh),
      hc_combine_norm_variant(1, HcSrc::None, 0, true, sh),
      hc_combine_norm_variant(1, HcSrc::Slices, 1, true, sh),
      hc_down_variant(true, sh),
      hc_down_variant(false, sh),
      hc_up_mix_variant(1, true, true, sh, up_mix_act(1, true, sh)),
      hc_up_mix_variant(1, false, true, sh),
      qkvg_variant(false, 2, sh),
      idx_variant(sh),
      attn_prep_q4_variant(1, 1u, sh),
      qsa_variant(1, false, sh),
      qsa_attn_variant(1, sh),
      out_variant(false, 8, sh),
      lm_head_variant(int8_head, sh),
      argmax1_variant(1),
      argmax2_variant(),
      draft_prob_variant(kVocab, kVocabUsed)};   // the head's probability for the step-K choice
  if (sh.dense)
    for (const std::string& n : dense_head_variants(sh)) v.push_back(n);
  else
    for (const std::string& n : {hc_combine_norm_variant(1, HcSrc::Y, 0, true, sh), router_variant(sh), route_variant(1, sh),
                                 moe_variant(1, true, false, false, false, sh)})
      v.push_back(n);
  return v;
}
// Every binary a draft step over several requests binds at M rows (Qwen4ExpCapture::draft_rows_step, M = 2..
// kMtpVerifyRows): the head layer's walk at M rows - the verify list's linears, hyper-connection sources and head at
// M, the head's bf16 o projection and its bf16-shared MoE - and each request's attention alone at M = 1.
inline std::vector<std::string> draft_rows_variants(unsigned M, bool int8_head, LinearKind k, const Q4Shapes& sh = kFlashNext) {
  std::vector<std::string> v = draft_variants(int8_head, sh);
  for (const std::string& n : verify_variants(M, int8_head, true, k, sh)) v.push_back(n);
  for (const std::string& n : {bf16_m_variant(M, sh.z_n(), sh.hidden), hc_combine_norm_variant(M, HcSrc::Slices, 1, true, sh),
                               moe_variant(M, true, false, false, false, sh)})
    v.push_back(n);
  return v;
}
// Every binary the prefill's head pass binds (the last device, a chunk).
inline std::vector<std::string> mtp_prefill_variants(unsigned C = kPfC, const Q4Shapes& sh = kFlashNext) {
  return {mtp_variant(C, true, sh),
          pf_bf16_slab_variant(sh.hidden, sh.hidden),
          pf_gemm_variant(false),
          pf_gemm_variant(false, C > kPfC),
          pf_hc_combine_norm_variant(HcSrc::None, true, C, sh),
          // the chunk's rows of R materialised: the MoE's _Y_NN, or a dense model's down slices
          pf_hc_combine_norm_variant(sh.dense ? HcSrc::Slices : HcSrc::Y, false, C, sh),
          pf_hc_slab_variant(sh),
          pf_hc_up_mix_variant(C, true, sh),
          pf_bf16_slab_variant(sh.hidden, sh.qkvg_n()),
          pf_bf16_slab_variant(sh.hidden, sh.idx_n()),
          kernels::kv_only(pf_attn_prep_q4_variant(sh, true)),   // the kv heads only
          pf_qsa_variant(C, false, sh, true),
          hc_combine_norm_variant(1, HcSrc::None, 0, true, sh)};   // prefill_head's final mixer over R (H materialised)
}

// The KV page pool (`--max-num-seqs`, runtime::qwen4exp's pool form): every binary a pool-form list binds that
// reads or writes the QSA layers' K / V, their int8 scales or the indexer's compressed keys (the MTP head's too) is the
// paged twin of the contiguous one, kernels::kv_paged's `_PG<page>` - src/kernels/CMakeLists.txt's pool block builds
// each at its command line plus -DKV_PAGED, the request's page table a last argument. Flash-Next's set: the decode /
// verify rows 1 (and 2..4 with `mtp`, 5..8 and 16 with `m8`), the prompt pass's indexer at every chunk width, its
// writers, dense flash and sparse flash, `kv8`'s int8 forms, `tp` a card's 12 / 1 heads (and its 32-row list's 8 runs
// with `m8`). Another set (`sh`): the same
// at its heads, its 16-row list, and the 8-row ones only where it has a drafter (q4m; its tp card lists 1..4 and 16 rows).
// tests/kernels/
// qwen4exp_pool_names_test.cc holds it equal to the block's list (B70_Q4EXP_POOL_KERNELS, B70_Q4EXP_POOL_KERNELS_<set>).
inline std::vector<std::string> pool_variants(bool kv8, bool tp, bool mtp, bool m8, const Q4Shapes& sh = kFlashNext) {
  std::vector<std::string> v;
  const auto add = [&](const std::string& n) { v.push_back(kernels::kv_paged(n)); };
  std::vector<unsigned> rows{1};
  if (mtp) rows.insert(rows.end(), {2u, 3u, 4u});
  if (mtp && m8 && (is_set(sh, kFlashNext) || is_set(sh, kQwen4Moe))) rows.insert(rows.end(), {5u, 6u, 7u, 8u});
  if (mtp && m8) rows.push_back(kWideRows);
  for (const unsigned M : rows) {
    const std::vector<std::string> one = {attn_prep_q4_variant(M, 2, sh), attn_prep_q4_variant(M, 1, sh),
                                          qsa_attn_variant(M, sh)};
    for (const std::string& n : one) {
      add(n);
      if (kv8) add(list_kv8_variant(n));
    }
    add(M <= kMtpVerifyRows ? qsa_variant(M, false, sh) : wide_qsa_variant(M, sh));
    // a set's card lists: 1..4 and 16 rows, and Qwen4-35B-A3B's drafter lists 5..8 (two tp requests at K <= 7)
    if (tp && (is_set(sh, kFlashNext) || is_set(sh, kQwen4Moe) || M <= kMtpVerifyRows || M == kWideRows))
      for (const std::string& n : {tp_attn_prep_variant(M, sh), tp_qsa_attn_variant(M, sh)}) {
        add(n);
        if (kv8) add(list_kv8_variant(n));
      }
    // a MoE set's lists over several requests' verifies - 16 rows, and the drafter sets' 8 for two requests at 4 rows
    // beside the drafter: the K / V write, the indexer and selection and the attention over every run in one launch
    // (runs_variant), one card and the tp card; the MTP head's K / V write over the 16 rows' runs too (its
    // q||gate||k||v bf16, S 1)
    const bool drafter_set = is_set(sh, kQwen4Moe) || is_set(sh, kFlashNext);
    if (!sh.dense && mtp && m8 && (M == kWideRows || (M == 8 && drafter_set))) {
      std::vector<std::string> r{attn_prep_q4_variant(M, 2, sh), qsa_attn_variant(M, sh)};
      if (M == kWideRows) r.push_back(attn_prep_q4_variant(M, 1, sh));
      if (tp && drafter_set) r.insert(r.end(), {tp_attn_prep_variant(M, sh), tp_qsa_attn_variant(M, sh)});
      for (const std::string& n : r) {
        add(runs_variant(n));
        if (kv8) add(runs_variant(list_kv8_variant(n)));
      }
      add(runs_variant(qsa_variant(M, false, sh)));
    }
  }
  if (mtp && m8 && is_set(sh, kQwen4Moe)) {   // its one-card kTpRows list over five to eight requests (8 runs)
    for (const std::string& n : {attn_prep_q4_variant(kTpRows, 2, sh), qsa_attn_variant(kTpRows, sh)}) {
      add(runs_variant(n, 8));
      if (kv8) add(runs_variant(list_kv8_variant(n), 8));
    }
    if (!tp) add(runs_variant(qsa_variant(kTpRows, false, sh), 8));   // the indexer's: the tp card's name, below
  }
  // the tp card's kTpRows list over five to eight requests (8 runs) and its kTpRows64 one over nine to sixteen (16)
  if (tp && mtp && m8 && (is_set(sh, kQwen4Moe) || is_set(sh, kFlashNext)))
    for (const unsigned R : {kTpRows, kTpRows64}) {
      for (const std::string& n : {tp_attn_prep_variant(R, sh), tp_qsa_attn_variant(R, sh)}) {
        add(runs_variant(n, R / kMtpVerifyRows));
        if (kv8) add(runs_variant(list_kv8_variant(n), R / kMtpVerifyRows));
      }
      add(runs_variant(qsa_variant(R, false, sh), R / kMtpVerifyRows));
    }
  // the narrow lists beside those (every request at 1 or 2 rows): one card's 8 and 16 rows over up to 8 runs
  // (Qwen4-35B-A3B), the tp card's 8 and 16 over up to 8, 16 and 32 over up to 16; the indexer's one name for both
  if (mtp && m8 && (is_set(sh, kQwen4Moe) || is_set(sh, kFlashNext))) {
    std::vector<std::pair<unsigned, unsigned>> qsa;   // (rows, runs)
    if (is_set(sh, kQwen4Moe))
      for (const unsigned M : {8u, kWideRows}) {
        for (const std::string& n : {attn_prep_q4_variant(M, 2, sh), qsa_attn_variant(M, sh)}) {
          add(runs_variant(n, 8));
          if (kv8) add(runs_variant(list_kv8_variant(n), 8));
        }
        qsa.emplace_back(M, 8u);
      }
    if (tp)
      for (const auto& [M, R] : std::array<std::pair<unsigned, unsigned>, 4>{{{8, 8}, {kWideRows, 8}, {kWideRows, 16},
                                                                               {kTpRows, 16}}}) {
        for (const std::string& n : {tp_attn_prep_variant(M, sh), tp_qsa_attn_variant(M, sh)}) {
          add(runs_variant(n, R));
          if (kv8) add(runs_variant(list_kv8_variant(n), R));
        }
        if (std::ranges::find(qsa, std::pair{M, R}) == qsa.end()) qsa.emplace_back(M, R);
      }
    for (const auto& [M, R] : qsa) add(runs_variant(qsa_variant(M, false, sh), R));
  }
  for (const unsigned C : {kPfC, kPfCWide, 8192u, kPfCMax}) {   // a set's walks: 2048 to 16384 rows
    add(pf_qsa_variant(C, false, sh));
    if (mtp && sh.mrope) add(pf_qsa_variant(C, false, sh, true));   // the head's prompt pass, index positions
  }
  using Three = std::array<std::string, 3>;   // a head form's writer, dense flash and sparse flash
  std::vector<Three> pf{Three{pf_attn_prep_q4_variant(sh), pf_flash_q4_variant(sh), pf_sparse_attn_variant(sh)}};
  if (tp) pf.push_back(Three{tp_pf_attn_prep_variant(sh), tp_pf_flash_variant(sh), tp_pf_sparse_attn_variant(sh)});
  for (const auto& f : pf) {
    for (const std::string& n : f) add(n);
    if (kv8) {
      for (const std::string& n : f) add(kv8_variant(n));
      add(kv8_variant(f[0]) + "_I8S");
      add(kv8_variant(f[2]) + "_I8S");
      add(kv8_variant(f[2]) + "_I8SQ");
    }
  }
  if (mtp) {
    add(kernels::kv_only(pf_attn_prep_q4_variant(sh, true)));
    if (kv8) add(kv8_variant(kernels::kv_only(pf_attn_prep_q4_variant(sh, true))));
  }
  return v;
}

// Of the binaries `v` (a list's contiguous names), the paged twins a pool-form list binds in their place - what a
// capture or prepare_prefill checks are built before it appends a command.
inline std::vector<std::string> paged_twins(const std::vector<std::string>& v, const Q4Shapes& sh = kFlashNext) {
  const std::vector<std::string> all = pool_variants(true, true, true, true, sh);
  std::vector<std::string> out;
  for (const std::string& n : v)
    if (std::find(all.begin(), all.end(), kernels::kv_paged(n)) != all.end()) out.push_back(kernels::kv_paged(n));
  return out;
}

}  // namespace kernels::qwen4exp
