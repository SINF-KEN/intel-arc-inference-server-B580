#pragma once
#include <string>
#include <vector>

#include "kernels/dflash_dims.h"
#include "kernels/dflash_variants.h"
#include "kernels/kernels.h"

// The drafter's own binaries come from the generated DFlash kernel table. Its shared linears keep the names
// from kernels.h.
// The shapes built are z-lab/Qwen3.8-27B-DFlash2's beside Qwen3.8 (hidden 5120, 32 / 8 heads x 128, intermediate
// 17408, the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256, top 16, block 8; the
// target's 248320-row head of which 248077 are tokens). runtime/dflash/dflash_capture.cc checks the drafter's
// descriptor against them before it names a binary.
namespace kernels::dflash {

// kM, kR, kTopK, kQs, kWg, kAttnPb, kAttnWg, kTopkChunk and the control block's indices: kernels/dflash_dims.h.

// `M` the lists' rows (the block), `pb` df_attn's ring offsets a work-group, `win` df_attn's WIN define (its window
// rule is |q - k| <= WIN - 1), `ntaps` the target taps fc concatenates (its K is ntaps H; Inkling has four),
// `causal` the block rows' attention to each other (df_attn's CAUSAL: row r sees block rows 0..r; else every row).
struct Shape {
  unsigned H = 5120, I = 17408, NH = 32, NKV = 8, HD = 128, ring = 2048, win = 2048, group = 16, ctaps = 2;
  unsigned rank = 256, vocab = 248320, used = 248077;
  unsigned M = kM, pb = kAttnPb;
  unsigned ntaps = 5;
  bool causal = false;
  constexpr unsigned R() const { return M - 1; }
};
inline constexpr Shape kQwen38{};
// one TP card's half of that drafter (runtime::dflash::TpDFlashDrafter) - 16 q / 4 kv heads, the MLP's
// 8704; everything on the hidden size, the ring's slots and the selector is the whole drafter's.
inline constexpr Shape kQwen38Tp{5120, 8704, 16, 4};
inline constexpr unsigned kTpVocabHalf = 124160;   // a card's rows of the 248320-row head (card 1's real: 123917)
// tencent/Qwen3.8-27B-DSpine-b16 (model::check_qwen38_dspine): Qwen3.8's drafter body at its hidden, heads and MLP with
// no convolutions (ctaps 0), every layer sliding 8192 over an 8192-slot ring and causal, a block of kSpineM rows; `rank`
// is the code bridge's (the serial table's width, 512). The head is the target's 248320 rows, its top kTopK a row.
inline constexpr Shape kQwen38Spine{5120, 17408, 32, 8, 128, 8192, 8192, 16, 0, 512, 248320, 248077, kSpineM, kAttnPb, 5,
                                    true};
// one TP card's half of it (16 q / 4 kv heads, the MLP's 8704); the bridge, the ring's slots and the table are whole.
inline constexpr Shape kQwen38SpineTp{5120, 8704, 16, 4, 128, 8192, 8192, 16, 0, 512, 248320, 248077, kSpineM, kAttnPb, 5,
                                      true};

inline std::string name(std::string_view role, std::array<unsigned, 4> key = {}) {
  return std::string(variant(kVariants, role, key));
}
// DSpine's code bridge (ds_bridge.cl) at its hidden, rank and block rows.
inline std::string bridge_variant(const Shape& s = kQwen38Spine) { return name("bridge", {s.H, s.rank, s.M}); }
// DSpine's serial refinement walk (df_select.cl's DSPINE build) over the head's top kTopK a row.
inline std::string select_dspine_variant(const Shape& s = kQwen38Spine) {
  return name("select_dspine", {s.vocab, s.rank, s.M});
}
inline std::string prep_variant(const Shape& s = kQwen38, bool split = false) {
  return name("prep", {s.H, s.NH, s.M, split});
}
// A causal drafter's (kQwen4Moe) by its q and kv heads: no other drafter has its heads or its causal reduce.
inline std::string attn_variant(const Shape& s = kQwen38, unsigned heads = 0, unsigned rows = 0) {
  if (s.causal) return name("attn_causal", {s.NH, s.NKV, heads, rows});
  return name("attn", {s.M, s.NH, heads, rows});
}
// df_attn_part on DPAS (df_attn_dpas.cl), one sub-group a q head; its reduce is attn_variant(s, 1, 4)'s.
// ks > 1: the occupancy form, a head's block keys split ks ways (df_attn_dpas.cl's KS).
// the one-card KS 4 part is the 256-GRF build (_g256: the same arithmetic, bitwise, faster).
// the one-card KS 2 part is the 256-GRF build with K / V by 2D block reads (_k2_g256_blk, df_attn_dpas.cl
// BLK2D: bitwise the per-lane loads).
// The third key: the kv heads where a kv head serves other than 4 q heads (kQwen4Moe's 16 / 2); the fourth: the rows
// of a block other than kM (DSpine's 16: grid z the row block, its reduce the tiled attn_variant(s, 4, 4)'s).
inline std::string attn_dpas_variant(const Shape& s = kQwen38, unsigned ks = 1) {
  return name("attn_dpas", {s.NH, ks, s.NH == 4 * s.NKV ? 0u : s.NKV, s.M == kM ? 0u : s.M});
}
// DSpine's DPAS part with both 8-row blocks of a kv head in one work-group (df_attn_dpas.cl RB2: grid (NKV, TGT), WG
// 2 x 16 G), bitwise the grid-z part. spine_attn_rb2: the shapes that bind it - one card's (a tp card keeps the
// grid-z part; its RB2 twin is dflash_head_kernels_test --bench-spine-rb2's).
inline std::string attn_dpas_rb2_variant(const Shape& s) { return name("attn_dpas_rb2", {s.NH, s.NKV}); }
inline constexpr bool spine_attn_rb2(const Shape& s) { return s.NH == kQwen38Spine.NH && s.M == kQwen38Spine.M; }
// DSpine's DPAS part's reduce: the H1 / B4 build at kSpineAttnPb ring keys a block.
inline std::string attn_dpas_reduce_variant(const Shape& s = kQwen38Spine) {
  return name("attn_dpas_reduce", {s.NH, s.NKV});
}
// the batched draft's row-table part (df_attn_dpas.cl SEQS, KS 1, 256 GRF) and its reduce.
// A TP card's half (16 q heads) is keyed by its heads, the whole drafter's by none; a drafter whose kv head serves
// other than 4 q heads (kQwen4Moe's 16 / 2, its reduce causal) by its kv heads too.
// `blocks`: the rings it binds - four, eight (implied at kSeqsRowsWide rows; a key of its own below it) or sixteen
// (df_attn_seqs16.cl at 128 GRF, a key of its own)
inline constexpr unsigned seqs_blocks_key(unsigned M, unsigned blocks) {
  return blocks == kSeqsMost || (blocks == kSeqsWide && M != kSeqsRowsWide) ? blocks : 0u;
}
inline std::string attn_seqs_part_variant(const Shape& s = kQwen38, unsigned blocks = kSeqs) {
  return name("attn_seqs_part", {s.M, s.NH == kQwen38.NH ? 0u : s.NH, s.NH == 4 * s.NKV ? 0u : s.NKV,
                                 seqs_blocks_key(s.M, blocks)});
}
inline std::string attn_seqs_reduce_variant(const Shape& s = kQwen38) {
  return name("attn_seqs_reduce", {s.M, s.NH == kQwen38.NH ? 0u : s.NH, s.NH == 4 * s.NKV ? 0u : s.NKV});
}
// The context projection at prefill width (df_proj_wide.cl; runtime::dflash::DFlashDrafter::project_wide).
// The third key: a ring of other than 2048 slots (DSpine's 8192: the store's slot pos % RING).
inline std::string proj_wide_variant(const Shape& s = kQwen38) {
  return name("proj_wide", {s.H, s.NKV, s.ring == 2048 ? 0u : s.ring});
}
// N: the head's rows; used: indices below it are candidates.
inline std::string topk_variant(unsigned N, unsigned used) { return name("topk", {N, used}); }
inline std::string candidate_topk_variant(unsigned c = 64) {
  return name("candidate", {kQwen38.vocab, kQwen38.used, c});
}
// `H` the head's K (the drafter's hidden: Qwen3.8's 5120, Flash-Next's 2560).
inline std::string rerank_variant(unsigned c = 64, unsigned H = kQwen38.H) { return name("rerank", {H, kQwen38.used, c, 0}); }
// a TP card's vocabulary half - its top C of `used` real rows, the rerank's ids offset by the half's first.
inline std::string candidate_half_variant(unsigned used, unsigned c) {
  return name("candidate", {kTpVocabHalf, used, c});
}
inline std::string rerank_half_variant(unsigned used, unsigned base, unsigned c, unsigned H = kQwen38.H) {
  return name("rerank", {H, used, c, base});
}
// the two halves' top 16 a draft row merged into one list (df_rerank.cl DF_MERGE; DFlashDrafter's split head over the
// vocabulary halves)
inline std::string rerank_merge_variant() { return name("rerank_merge", {kR}); }
// tp.cl's send and sum at the drafter's 8 rows over a crossing of `s` slices (1: gemm_sm_i8w; 4: the int4 split-K).
// `M` 16 (DSpine's block) and 32 (the batched draft's), on the target's 32-row landing with a flag a chunk
// (TP_CHUNK_FLAG: tp_send at grid (FOLD_G, 1)).
inline std::string tp_sum_variant(unsigned s, unsigned rank, unsigned M = kM) {
  return name("tp_sum", {s, rank, M == kM ? 0u : M});
}
// cap: the selector's softcap after the correction (df_select.cl SEL_CAP), 0 = none.
inline std::string select_variant(bool v2, const Shape& s = kQwen38, bool split = false, unsigned M = kM,
                                  unsigned cap = 0) {
  return v2 ? name("select", {s.vocab, split, cap, M}) : name("select_v1");
}
// `heads` a TP card's half's q heads (16), 0 the whole drafter's; `H` a drafter of another hidden size (kQwen4Moe's
// 2048, with its heads), 0 Qwen3.8's.
inline std::string prep_seqs_variant(unsigned M, bool split, unsigned heads = 0, unsigned H = 0) {
  return name("prep_seqs", {M, split, heads, H});
}
// df_prep's SEQS build whose df_ctx_store binds eight sessions' rings (the rows projection past kSeqs requests); its
// other kernels are prep_seqs_variant's.
inline std::string prep_seqs_wide_variant(unsigned M, bool split, unsigned heads = 0, unsigned H = 0) {
  return name("prep_seqs8", {M, split, heads, H});
}
// (`blocks`: the Controls it binds, attn_seqs_part_variant's)
inline std::string select_seqs_variant(unsigned M, bool split, unsigned blocks = kSeqs) {
  return name("select_seqs", {M, split, seqs_blocks_key(M, blocks)});
}
// the batched draft's block-aware binaries at `M` rows (kM, kSeqsRowsHalf, kSeqsRows or kSeqsRowsWide; `split` the
// int4 drafter's FOLD forms) over `blocks` blocks - the prep, the DPAS part and its reduce, the selector walk - at the
// drafter's shapes `s` (Qwen3.8's, or kQwen4Moe's). The prep and the reduce read only the row table: one form for any
// number of blocks.
inline std::vector<std::string> seqs_variants(unsigned M, bool split, const Shape& s = kQwen38,
                                              unsigned blocks = kSeqs) {
  Shape w = s;
  w.M = M;
  const bool other = s.H != kQwen38.H;
  return {prep_seqs_variant(M, split, other ? s.NH : 0, other ? s.H : 0), attn_seqs_part_variant(w, blocks),
          attn_seqs_reduce_variant(w), select_seqs_variant(M, split, blocks)};
}

// The drafter's linears at the block's M rows, in their form (`int8`: gemm_sm_i8w at kSmallMTuning's row of the shape
// - gemv_i8w under `k` Gemv, the test / probe override runtime::CaptureOptions::force_linear; else
// gemv_bf16 at the tiling kernels::gemv_bf16_tiling gives N). The target's int8 head at the 7 draft rows: the same.
inline std::string linear_variant(unsigned fmt, unsigned M, unsigned K, unsigned N, LinearKind k = LinearKind::SmallM) {
  if (fmt == 2) return int4_linear_variant(k, M, K, N, int4_slices(K, N), 1);
  return fmt == 1 ? int8_linear_variant(k, M, K, N) : gemv_bf16_variant(M, K, N, gemv_bf16_tiling(N));
}

// Whether the int4 drafter's consumers fold its linears' split-K slices (df_prep / df_select's FOLD builds): where the
// shape set's int4 rows write several slices (Qwen3.8's, its TP half's), not where they write one (Flash-Next's: the
// in-work-group split, kSmallMTuning's rows at kernels::dflash::int4_slices' S 1).
inline constexpr bool int4_folds(const Shape& s) { return int4_slices(s.H, s.NH * s.HD + 2 * s.NKV * s.HD) > 1; }

// Every binary the draft list and the projection list bind for Qwen3.8's drafter: `v2` (DFlash 2 or v1), `int8`
// (the drafter's linears), `int8_head` (the target's lm_head int8, else bf16).
// Capture checks each exists; tests/kernels/dflash_variant_names_test.cc holds the union to the CMake block.
// `s`: the drafter's shape set (kQwen38, or Flash-Next's kFlashNext - the same walk at its hidden and MLP).
inline std::vector<std::string> draft_variants(bool v2, unsigned fmt, bool int8_head,
                                               LinearKind k, LinearKind head, unsigned attn_heads = 1, unsigned attn_rows = 4,
                                               bool candidate_head = false,
                                               bool attn_dpas = false, unsigned attn_ks = 1,
                                               unsigned candidate_bits = 2, unsigned candidates = 80,
                                               const Shape& s = kQwen38) {
  const bool fold = fmt == 2 && int4_folds(s);
  std::vector<std::string> v = {prep_variant(s, fold), attn_variant(s, attn_heads, attn_rows), select_variant(v2, s, fold)};
  if (attn_dpas) v.push_back(attn_dpas_variant(s, attn_ks));   // its part; the reduce stays attn_variant's
  for (auto [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
                      {s.NH * s.HD, s.H},                                                    // o
                      {s.H, 2 * s.I},                                                        // gate||up
                      {s.I, s.H},                                                            // down
                      {s.ntaps * s.H, s.H},                                                  // fc
                      {s.H, 2 * s.NKV * s.HD}})                                              // the context's k||v
    v.push_back(linear_variant(fmt, kM, K, N, k));
  if (v2) {
    v.push_back(linear_variant(fmt, kM, s.H, 2 * s.ctaps * (s.H / s.group), k));   // the conv kernel projections
    v.push_back(linear_variant(fmt, kM, s.H, s.rank, k));                          // the selector's projection
  }
  if (candidate_head) {   // the 2-bit head (gemm_sm's layout 3) with 80 candidates by default
    if (candidate_bits == 2)
      v.push_back(gemm_sm_variant(kR, *small_m_tuning(s.H, s.vocab, 1, 3)));
    else
      v.push_back(linear_variant(2u, kR, s.H, s.vocab, head));
    v.push_back(candidate_topk_variant(candidates));
    v.push_back(rerank_variant(candidates, s.H));
  } else {
    v.push_back(linear_variant(int8_head, kR, s.H, s.vocab, head));
    v.push_back(topk_variant(s.vocab, s.used));
  }
  return v;
}
inline std::vector<std::string> draft_variants(bool v2, unsigned fmt, bool int8_head,
                                               LinearKind k = LinearKind::SmallM) {
  return draft_variants(v2, fmt, int8_head, k, k);
}

// DSpine's code bridge at its block's 16 rows binds its bf16 linears as ROWG groups (gemv_bf16.cl ROWG, the scalar
// chain: every row bitwise the 16-row build's) of the fastest row count for each shape: 512 -> 5120 in groups of 4,
// 5120 -> 1024 of 8; 1024 -> 1536 stays the 16-row build.
inline unsigned spine_bridge_rows(unsigned K, unsigned N) {
  return K == 512 && N == 5120 ? 4 : K == 5120 && N == 1024 ? 8 : 16;
}
inline std::string spine_bridge_variant(unsigned K, unsigned N) {
  const unsigned rows = spine_bridge_rows(K, N);
  return gemv_bf16_variant(rows, K, N, gemv_bf16_tiling(N)) + (rows < kQwen38Spine.M ? "_RGS" : "");
}

// Every binary DSpine's one-card draft and projection lists bind (runtime/dflash/dflash_capture.cc spine_draft): the
// int4 export's linears at the 16-row block on gemm_sm (the projection's fc and k || v too), the 2-bit candidate head at
// its 15 rows with `candidates` a row rescored exactly, df_rerank at C 16 for the base logits, the bridge's bf16 linears
// (gemv_bf16), df_prep / the causal attention (the DPAS part in its RB2 form and its reduce) / the bridge / the
// serial walk at kQwen38Spine.
inline std::vector<std::string> spine_draft_variants(unsigned candidates = 80) {
  const Shape& s = kQwen38Spine;
  std::vector<std::string> v = {prep_variant(s, true), attn_dpas_rb2_variant(s), attn_dpas_reduce_variant(s),
                                bridge_variant(s), proj_wide_variant(s),
                                select_dspine_variant(s), candidate_topk_variant(candidates),
                                rerank_variant(candidates, s.H), rerank_variant(kTopK, s.H),
                                gemm_sm_variant(s.R(), *small_m_tuning(s.H, s.vocab, 1, 3))};
  for (auto [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
                      {s.NH * s.HD, s.H},                                                    // o
                      {s.H, 2 * s.I},                                                        // gate||up
                      {s.I, s.H},                                                            // down
                      {s.ntaps * s.H, s.H},                                                  // fc
                      {s.H, 2 * s.NKV * s.HD}})                                              // the context's k||v
    v.push_back(linear_variant(2, s.M, K, N));
  for (auto [K, N] : {std::pair<unsigned, unsigned>{s.H, 1024}, {1024, 3 * s.rank}, {s.rank, s.H}})   // the bridge's
    v.push_back(spine_bridge_variant(K, N));
  return v;
}

// every binary a TP card's DSpine draft, tail and projection lists bind (TpDFlashDrafter over the DSpine int4 export,
// card `rank`): spine_draft_variants' walk at the half's heads and MLP (kQwen38SpineTp: df_prep, the causal DPAS part
// in its grid-z form and its reduce, the int4 linears at 16 rows), the crossing after o and down at 16 rows on the
// 32-row landing, the 2-bit candidate pass over the card's vocabulary half at 15 rows with its exact rerank, the base
// logits of the half's 16 picks (df_rerank at C 16 on the half, IN_BASE) - the bridge, the serial walk and its table
// whole on both cards.
inline std::vector<std::string> tp_spine_draft_variants(unsigned rank, unsigned candidates = 80) {
  const Shape& s = kQwen38SpineTp;
  const unsigned used = rank == 0 ? kTpVocabHalf : kQwen38.used - kTpVocabHalf;
  std::vector<std::string> v = {prep_variant(s, true), attn_dpas_variant(s, kSpineAttnKs), attn_dpas_reduce_variant(s),
                                bridge_variant(s), proj_wide_variant(s), select_dspine_variant(s),
                                tp_sum_variant(4, rank, s.M),
                                candidate_half_variant(used, candidates),
                                rerank_half_variant(used, rank * kTpVocabHalf, candidates),
                                rerank_half_variant(used, rank * kTpVocabHalf, kTopK),
                                gemm_sm_variant(s.R(), *small_m_tuning(s.H, kTpVocabHalf, 1, 3))};
  for (auto [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
                      {s.NH * s.HD, s.H},                                                    // o
                      {s.H, 2 * s.I},                                                        // gate||up
                      {s.I, s.H},                                                            // down
                      {s.ntaps * s.H, s.H},                                                  // fc (replicated)
                      {s.H, 2 * s.NKV * s.HD}})                                              // the context's k||v
    v.push_back(linear_variant(2, s.M, K, N));
  for (auto [K, N] : {std::pair<unsigned, unsigned>{s.H, 1024}, {1024, 3 * s.rank}, {s.rank, s.H}})   // the bridge's
    v.push_back(spine_bridge_variant(K, N));
  return v;
}

// every binary a TP card's draft, tail and projection lists bind (runtime::dflash::TpDFlashDrafter) - the
// candidate head's path only (the production head), `fmt` 1 int8 or 2 int4 g64; `rank` the card.
inline std::vector<std::string> tp_draft_variants(unsigned fmt, unsigned rank, unsigned candidate_bits = 2,
                                                  unsigned candidates = 80, unsigned attn_ks = 4) {
  const Shape& s = kQwen38Tp;
  const unsigned used = rank == 0 ? kTpVocabHalf : kQwen38.used - kTpVocabHalf;
  std::vector<std::string> v = {prep_variant(s, fmt == 2), proj_wide_variant(s), attn_variant(s, 1, 4),
                                attn_dpas_variant(s, attn_ks), select_variant(true, kQwen38, fmt == 2),
                                tp_sum_variant(fmt == 2 ? 4 : 1, rank)};
  for (auto [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
                      {s.NH * s.HD, s.H},                                                    // o
                      {s.H, 2 * s.I},                                                        // gate||up
                      {s.I, s.H},                                                            // down
                      {s.ntaps * s.H, s.H},                                                  // fc (replicated)
                      {s.H, 2 * s.NKV * s.HD},                                               // the context's k||v
                      {s.H, 2 * s.ctaps * (s.H / s.group)},                                  // conv kernel projections
                      {s.H, s.rank}})                                                        // the selector's
    v.push_back(linear_variant(fmt, kM, K, N));
  v.push_back(candidate_bits == 2 ? gemm_sm_variant(kR, *small_m_tuning(s.H, kTpVocabHalf, 1, 3))
                                  : linear_variant(2u, kR, s.H, kTpVocabHalf));
  v.push_back(candidate_half_variant(used, candidates));
  v.push_back(rerank_half_variant(used, rank * kTpVocabHalf, candidates));
  return v;
}

// the batched draft under tp (runtime::dflash::TpDFlashDrafter beside several slots, the int4 drafter): the half's SEQS
// forms at `M` rows (kSeqsRowsHalf or kSeqsRows: up to four blocks), its 2-bit candidate head at M - 1 rows, the
// crossing at M rows on card `rank`.
inline std::vector<std::string> tp_seqs_variants(unsigned rank, unsigned M = kSeqsRows) {
  Shape w = kQwen38Tp;
  w.M = M;
  return {prep_seqs_variant(M, true, kQwen38Tp.NH), attn_seqs_part_variant(w), attn_seqs_reduce_variant(w),
          gemm_sm_variant(M - 1, *small_m_tuning(kQwen38Tp.H, kTpVocabHalf, 1, 3)), tp_sum_variant(4, rank, M)};
}

// A TP card's half's DPAS part over eight requests' rings at kSeqsRows rows (the pass over both session groups): the
// four-ring build's name and an 8. A drafter takes that pass where the build holds this file (kernels::path) and a pass
// a group where not.
inline std::string tp_attn_seqs8_variant() {
  Shape w = kQwen38Tp;
  w.M = kSeqsRows;
  return attn_seqs_part_variant(w) + "8";
}
// The same over sixteen requests' rings (df_attn_seqs16.cl at the half's heads): the pass over more than eight
// requests, taken where the build holds this file.
inline std::string tp_attn_seqs16_variant() {
  Shape w = kQwen38Tp;
  w.M = kSeqsRows;
  return attn_seqs_part_variant(w) + "16";
}

// ==== Kolibri DSpark: the DSpark drafter (intuit/Kolibri-1-dspark beside Kolibri-1) ====
// kDSpark: hidden 2560, 20 / 4 heads x 128, FF 6144, the 2048 window (|q - k| <= 2047) over a 2048-slot ring, the 8-row
// block, the Markov rank 256, Kolibri's 128000-row head of which 127998 are tokens (the drafts never name 127998 - the mask
// row - or 127999). df_prep is reused at these defines (the conv defines unused: no convolution is bound), df_attn with
// CAUSAL=1 (the name's `_C`), df_topk over the head's rows 0..6 (anchor-first: block row r predicts p + r + 1), df_select's
// V2 walk with the Markov head as its codebooks and a hidden of ones (model/dflash.h). The linears bf16 at M 8 (gemv_bf16),
// the target's head at the 7 rows (gemv_i8w / gemv_bf16).
// The Markov bias is applied over the full vocabulary (vLLM's default).
inline constexpr Shape kDSpark{2560, 6144, 20, 4, 128, 2048, 2048, 16, 2, 256, 128000, 127998, kM, kAttnPb};
inline std::string dspark_attn_variant() { return name("dspark_attn"); }
inline std::string dspark_topk_variant() { return topk_variant(kDSpark.vocab, kDSpark.used); }
// Every binary the DSpark draft and projection lists bind for the target's head form (bf16 drafter linears).
// tests/kernels/dspark_names_test.cc holds the union to the CMake Kolibri DSpark block.
inline std::vector<std::string> dspark_draft_variants(bool int8_head) {
  const Shape& s = kDSpark;
  std::vector<std::string> v = {prep_variant(s), dspark_attn_variant(), dspark_topk_variant(), select_variant(true, s)};
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
                      {s.NH * s.HD, s.H},                                                    // o
                      {s.H, 2 * s.I},                                                        // gate||up
                      {s.I, s.H},                                                            // down
                      {s.ntaps * s.H, s.H},                                                  // fc
                      {s.H, 2 * s.NKV * s.HD}})                                              // the context's k||v
    v.push_back(gemv_bf16_variant(kM, K, N, gemv_bf16_tiling(N)));
  v.push_back(int8_head ? gemv_i8w_variant(kR, s.H, s.vocab) : gemv_bf16_variant(kR, s.H, s.vocab, gemv_bf16_tiling(s.vocab)));
  return v;
}

// ==== Qwen3.8-Flash-Next's DFlash 2 drafter (incoai/Qwen3.8-Flash-Next-DFlash2) ====
// kFlashNext: hidden 2560, 32 / 8 heads x 128 (Qwen3.8's drafter's attention: df_attn's binaries are shared), FF 7680,
// the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256, top 16, block 8; the target's
// 248320-row head of which 248077 are tokens. New binaries only where the hidden or the MLP is baked (df_prep,
// df_proj_wide, df_rerank) and the linears at its K / N; df_attn, df_topk, df_candidate and df_select are Qwen3.8's
// (the same defines). A check verifies at most 3 drafts (the 4-row lists).
inline constexpr Shape kFlashNext{kFlashNextHidden, 7680, 32, 8, 128, 2048, 2048, 16, 2, 256, 248320, 248077, kM, kAttnPb};
// the drafter's served form - the packed int4 export (layout 1, each linear one slice: gemm_sm's in-work-group split,
// so df_prep / df_select read plain rows) with the target's head as the 2-bit candidate pass, its 64 candidates a row
// rescored on the int8 head
inline constexpr unsigned kFlashNextCandidates = 64;
// Every binary its draft and projection lists bind (one card; the attention in its production form: the H1 / B4 reduce
// and the DPAS part - KS 4 in the bf16 form's list, the capture's default KS 2 in the int4 one): the bf16 / int8-head form (`int4` false, the release tiled at load) or the served int4 form.
// tests/kernels/flash_next_dflash_names_test.cc holds the union to the CMake block.
inline std::vector<std::string> flash_next_draft_variants(bool int8_head, bool int4 = false) {
  const Shape& s = kFlashNext;
  if (int4) {
    std::vector<std::string> v = draft_variants(true, 2u, true, LinearKind::SmallM, LinearKind::SmallM, 1, 4, true, true,
                                                2, 2, kFlashNextCandidates, s);
    v.push_back(proj_wide_variant(s));
    return v;
  }
  std::vector<std::string> v = {prep_variant(s), proj_wide_variant(s), attn_variant(s, 1, 4), attn_dpas_variant(s, 4),
                                select_variant(true, s), topk_variant(s.vocab, s.used)};
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
                             {s.NH * s.HD, s.H},                                                    // o
                             {s.H, 2 * s.I},                                                        // gate||up
                             {s.I, s.H},                                                            // down
                             {s.ntaps * s.H, s.H},                                                  // fc
                             {s.H, 2 * s.NKV * s.HD},                                               // context k||v
                             {s.H, 2 * s.ctaps * (s.H / s.group)},                                  // conv kernels
                             {s.H, s.rank}})                                                        // selector
    v.push_back(gemv_bf16_variant(kM, K, N, gemv_bf16_tiling(N)));
  v.push_back(int8_head ? gemv_i8w_variant(kR, s.H, s.vocab)
                        : gemv_bf16_variant(kR, s.H, s.vocab, gemv_bf16_tiling(s.vocab)));
  return v;
}

// ==== Inkling 2 Mini's DFlash 2 drafter (incoai/Inkling-2-Mini-DFlash2) ====
// kInkling: hidden 2304 (the target's), 32 / 8 heads x 128 (Qwen3.8's drafter's attention: df_attn's binaries are shared),
// FF 6912, the 2048 window over a 2048-slot ring, conv group 16 x 2 taps, selector rank 256 / top 16 with the softcap 30
// after the correction (df_select's SEL_CAP), block 8, four taps (fc K 9216), the codebooks' 201024 rows; the candidates
// over the target's head (its 200064 stored rows, 200058 live: the 2-bit copy's candidates, df_rerank at those). New
// binaries where the hidden, the MLP, the taps or the cap is baked (df_prep, df_proj_wide, df_select) and the linears
// at its K / N.
inline constexpr Shape kInkling{2304, 6912, 32, 8, 128, 2048, 2048, 16, 2, 256, 201024, 200058, kM, kAttnPb, 4};
inline constexpr unsigned kInklingHeadRows = 200064, kInklingCap = 30;
inline std::string inkling_select_variant(bool split = false) {
  return select_variant(true, kInkling, split, kM, kInklingCap);
}
// Several requests' batched draft (the packed int4 drafter): four blocks of kM rows (kSeqsRows) - df_prep and the
// selector walk in their SEQS forms at Inkling's shapes; the attention's are Qwen3.8's (attn_seqs_part / _reduce).
inline std::string inkling_prep_seqs_variant() { return name("prep_seqs_inkling", {kSeqsRows}); }
inline std::string inkling_select_seqs_variant() { return name("select_seqs_inkling", {kSeqsRows}); }
// One card: the exact int8 rescore of the 2-bit head's 64 candidates a row (kernels::inkling2::kHeadCandidates),
// the head's k-major tiles.
inline std::string inkling_rerank_variant() { return name("rerank", {kInkling.H, kInkling.used, 64, 0}); }
// `--parallel tp`: one card's candidates on a card's half of the head's rows (card 1's live ones end at 200058) - the
// 2-bit pass's 64 a row and their exact rescore on the half's k-major tiles, ids the half's (ink_df_topk_merge joins
// the two cards' lists).
inline unsigned inkling_tp_used(unsigned rank) {
  constexpr unsigned half = kInklingHeadRows / 2;
  return rank ? kInkling.used - half : half;
}
inline std::string inkling_tp_candidate_variant(unsigned rank) {
  return name("candidate", {kInklingHeadRows / 2, inkling_tp_used(rank), 64});
}
inline std::string inkling_tp_rerank_variant(unsigned rank) {
  return name("rerank", {kInkling.H, inkling_tp_used(rank), 64, 0});
}
// The drafter's linears at the block's 8 rows (int8 at load, one scale a row; L1) - q || k || v and gate ||
// up concatenated (loader::Inkling2Checkpoint) - and the context projection's at its 1..8 committed rows: fc over the
// four taps, then each layer's k || v rows of its q || k || v weight in place.
inline std::vector<std::pair<unsigned, unsigned>> inkling_linear_shapes() {
  const Shape& s = kInkling;
  return {{s.H, s.NH * s.HD + 2 * s.NKV * s.HD},   // q||k||v
          {s.NH * s.HD, s.H},                      // o
          {s.H, 2 * s.I},                          // gate||up
          {s.I, s.H},                              // down
          {s.H, 2 * s.ctaps * (s.H / s.group)},    // the conv kernel projections
          {s.H, s.rank}};                          // the selector's
}
inline std::pair<unsigned, unsigned> inkling_fc_shape() { return {kInkling.ntaps * kInkling.H, kInkling.H}; }
inline std::pair<unsigned, unsigned> inkling_context_kv_shape() { return {kInkling.H, 2 * kInkling.NKV * kInkling.HD}; }
// Every binary the one-card draft and context lists bind besides the engine's own linears (the int8 head at the 7 draft
// rows is the DSpark drafter's): df_prep, df_proj_wide, the attention (the H1 / B4 reduce and the KS 4 DPAS part),
// df_select's capped walk, the 2-bit head's candidates reranked exactly. tests/kernels/inkling2_dflash_names_test.cc holds the union to the
// CMake block.
inline std::vector<std::string> inkling_dflash2_variants(bool int4 = false) {
  const Shape& s = kInkling;
  std::vector<std::string> v = {prep_variant(s, int4), proj_wide_variant(s), attn_variant(s, 1, 4),
                                attn_dpas_variant(s, 2), inkling_select_variant(int4), inkling_rerank_variant()};
  if (int4) {
    for (const auto& [K, N] : inkling_linear_shapes()) v.push_back(linear_variant(2, kM, K, N));
    for (unsigned m = 1; m <= kM; ++m)
      for (const auto& [K, N] : {inkling_fc_shape(), inkling_context_kv_shape()})
        v.push_back(linear_variant(2, m, K, N, gemv_kind(m)));
  }
  return v;
}

// ==== Qwen4-35B-A3B's DFlash 2 drafter (RadixArk/Qwen4-35B-A3B-Dflash2) ====
// kQwen4Moe: hidden 2048 (the target's), 16 / 2 heads x 128, FF 6144, the 2048 window over a 2048-slot ring, causal
// inside the block (its config's is_causal), conv group 16 x 2 taps, selector rank 256 / top 16, block 8, five taps
// (fc K 10240); the target's 248320-row head of which 248077 are tokens. New binaries where the hidden, the MLP, the heads
// or the causal reduce are baked (df_prep, df_proj_wide, df_attn_rows / df_attn_dpas, df_rerank) and the int8 linears at
// its K / N; df_select, df_candidate are Qwen3.8's (the same vocabulary). One card only: the bf16 release loads as int8
// (the in-work-group gemm_sm_i8w rows at the block's 8 rows), the target head's 2-bit candidates rescored on its int8 head.
inline constexpr Shape kQwen4Moe{2048, 6144, 16, 2, 128, 2048, 2048, 16, 2, 256, 248320, 248077, kM, kAttnPb, 5, true};
inline constexpr unsigned kQwen4MoeCandidates = 64;
// the DPAS part's key split (df_attn_dpas.cl KS 2 with the 2D reads: the one-card production form)
inline constexpr unsigned kQwen4MoeAttnKs = 2;
// Every binary its one-card draft and projection lists bind (the int8 linears, or `int4` the packed int4 g64 export's;
// the 2-bit candidate head). tests/kernels/qwen4_moe_dflash_names_test.cc holds them to the CMake block.
inline std::vector<std::string> qwen4_moe_draft_variants(bool int4 = false) {
  const Shape& s = kQwen4Moe;
  std::vector<std::string> v = draft_variants(true, int4 ? 2u : 1u, true, LinearKind::SmallM, LinearKind::SmallM, 1, 4, true, true,
                                              kQwen4MoeAttnKs, 2, kQwen4MoeCandidates, s);
  v.push_back(proj_wide_variant(s));
  return v;
}
// Several requests' batched draft (the blocks packed into 8 rows, or the packed int4 drafter's four blocks of kM rows,
// kSeqsRows): its SEQS forms at `M` rows.
inline std::vector<std::string> qwen4_moe_seqs_variants(unsigned M = kM) { return seqs_variants(M, false, kQwen4Moe); }

// Several requests' batched draft (the packed int4 drafter): its SEQS forms, Qwen3.8's attention SEQS part and reduce
// at 32 rows, the int4 linears at 32 rows (the head's 2-bit pass at 31 is kernels::gemm_sm_variant's name).
inline std::vector<std::string> inkling_dflash2_seqs_variants() {
  Shape w = kQwen38;
  w.M = kSeqsRows;
  std::vector<std::string> v = {inkling_prep_seqs_variant(), inkling_select_seqs_variant(), attn_seqs_part_variant(w),
                                attn_seqs_reduce_variant(w)};
  for (const auto& [K, N] : inkling_linear_shapes()) v.push_back(linear_variant(2, kSeqsRows, K, N));
  return v;
}

}  // namespace kernels::dflash
