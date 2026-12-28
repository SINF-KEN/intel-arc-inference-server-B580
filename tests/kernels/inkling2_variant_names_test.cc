// Every row of Inkling's kernel tables (kernels::inkling2::kVariants, kPrefillVariants: the b70_variant rows of
// src/kernels/CMakeLists.txt) is a binary the engine binds, and every name it binds is a row. Host only.
#include <set>
#include <span>
#include <string>
#include <utility>
#include "check.h"
#include "kernels/inkling2_kernels.h"
#include "kernels/prefill/pf_kernels.h"

namespace {

bool same(const char* what, const std::set<std::string>& want, std::span<const kernels::Variant> table) {
  std::set<std::string> built;
  for (const auto& v : table) built.emplace(v.name);
  for (const auto& n : want)
    if (!built.contains(n)) std::fprintf(stderr, "Missing Inkling %s kernel %s\n", what, n.c_str());
  for (const auto& n : built)
    if (!want.contains(n)) std::fprintf(stderr, "Unexpected Inkling %s kernel %s\n", what, n.c_str());
  std::printf("Inkling %s kernel names: %zu variants\n", what, want.size());
  return want == built;
}

}  // namespace

int main() {
  namespace ink = kernels::inkling2;
  std::set<std::string> want;
  for (unsigned m = 1; m <= 8; ++m) {
    for (const auto& [k, n] : ink::kInt8Linears) want.insert(ink::int8(m, k, n));
    for (const auto& [k, n] : ink::kBf16Linears) want.insert(kernels::gemv_bf16_variant(m, k, n, {64, 1}));
    want.insert(ink::qkv(m));
    want.insert(ink::controller(m, true));
    want.insert(ink::controller(m, false));
    want.insert(ink::embed(m));
    want.insert(ink::argmax(m));
    want.insert(ink::moe(m, common::ExpertFpFormat::Nvfp4));
    want.insert(ink::moe(m, common::ExpertFpFormat::Mxfp8));
    want.insert(ink::attn(m, true));
    want.insert(ink::attn(m, false));
    want.insert(ink::attn(m, false) + "_KV8");
    // several requests: a request's own lists (its pages), a row step's (the rows of several requests)
    want.insert(ink::attn(m, false) + "_PAGED");
    want.insert(ink::attn(m, false) + "_KV8_PAGED");
    if (m > 1) {
      for (const std::string& v : {ink::moe_rows(m, common::ExpertFpFormat::Nvfp4),
                                   ink::moe_rows(m, common::ExpertFpFormat::Mxfp8)})
        want.insert(v);
    }
    want.insert(ink::bf16_linear(m, ink::D::hidden, ink::D::kv_n));   // the drafter's context k / v
    want.insert(kernels::gemm_sm_variant(m, *kernels::small_m_tuning(ink::D::hidden, ink::D::head_rows, 1, 3)));
    want.insert(ink::int8(m, ink::D::hidden, 512));                     // the candidate head's rescore
    want.insert(kernels::gemv_i8w_variant(m, ink::D::hidden, ink::kTapColumns));
    if (m == 1) want.insert(kernels::gemv_i8w_variant(m, ink::D::hidden, ink::kTapColumns) + "_KS");
    if (m >= ink::kOneCardAttnRowSplitFrom)   // one card's decode rows over two work-groups, own lists and pages
      for (const std::string& v : {ink::attn(m, true), ink::attn(m, false), ink::attn(m, false) + "_KV8"}) {
        want.insert(v + "_RS2");
        if (v != ink::attn(m, true)) want.insert(v + "_RS2_PAGED");
      }
    // `--parallel tp`
    want.insert(ink::tp_qkv(m));
    want.insert(ink::tp_o_proj(m));
    want.insert(ink::tp_moe(m, common::ExpertFpFormat::Nvfp4));
    want.insert(ink::tp_moe(m, common::ExpertFpFormat::Mxfp8));
    want.insert(ink::tp_attn(m, true));
    want.insert(ink::tp_attn(m, false));
    want.insert(ink::tp_attn(m, false) + "_KV8");
    if (m > 1)   // the decode's rows over two work-groups (kTpAttnRowSplit)
      for (const std::string& v : {ink::tp_attn(m, true), ink::tp_attn(m, false), ink::tp_attn(m, false) + "_KV8"})
        want.insert(v + "_RS2");
    for (unsigned rank = 0; rank < 2; ++rank) want.insert(ink::tp_cross(m, rank));
    // several requests under tp: a request's own lists (its pages; the row split at 2..8 rows), a row step's
    for (const std::string& v : {ink::tp_attn(m, false), ink::tp_attn(m, false) + "_KV8"}) {
      want.insert(v + "_PAGED");
      if (m > 1) want.insert(v + "_RS2_PAGED");
    }
    want.insert(ink::bf16_linear(m, ink::D::hidden, ink::D::kv_n / 2));   // the drafter's context k / v under tp
  }
  // the row steps of 9..16 rows (one card and tp): their linears, controllers, ids' glue and argmax, the row forms, the
  // crossings on their 16-row landing
  for (unsigned m = 9; m <= 16; ++m) {
    for (const auto& [k, n] : {std::pair{ink::D::q_n, ink::D::hidden}, std::pair{ink::D::hidden, ink::D::head_rows}})
      want.insert(ink::int8(m, k, n));
    want.insert(kernels::gemv_i8w_variant(m, ink::D::hidden, ink::kTapColumns));
    for (const std::string& v : {ink::qkv(m), ink::controller(m, true), ink::controller(m, false), ink::argmax(m),
                                 ink::moe_rows(m, common::ExpertFpFormat::Nvfp4),
                                 ink::moe_rows(m, common::ExpertFpFormat::Mxfp8), ink::tp_qkv(m), ink::tp_o_proj(m),
                                 ink::tp_moe(m, common::ExpertFpFormat::Nvfp4), ink::tp_moe(m, common::ExpertFpFormat::Mxfp8),
                                 ink::tp_cross(m, 0), ink::tp_cross(m, 1)})
      want.insert(v);
  }
  // a row step's forms with a row's one-request bits (one card and tp): the decode attention over the row table, o_proj
  // with its convolution, the crossing on the fp32 wire
  for (unsigned m = 2; m <= 16; ++m) {
    for (const auto& [local, kv8] : {std::pair{true, false}, std::pair{false, false}, std::pair{false, true}}) {
      want.insert(ink::attn_rows(m, local, kv8));
      want.insert(ink::tp_attn_rows(m, local, kv8));
    }
    want.insert(ink::attn_post_rows(m));
    for (unsigned rank = 0; rank < 2; ++rank) want.insert(ink::tp_cross_f32(m, rank));
  }
  want.emplace(ink::kWideGlue);
  want.emplace(ink::kTpPrep);
  want.insert(std::string(ink::kTpPrep) + "_KV8");
  for (const char* form : {"_PAGED", "_KV8_PAGED", "_ROWS", "_KV8_ROWS"}) want.insert(std::string(ink::kTpPrep) + form);
  want.insert(std::string(ink::kTpGlue) + "_ROWS");
  want.emplace(ink::kTpGlue);   // the prompt pass's tp builds are outside this list
  for (const auto& [k, n] : ink::kTpDraftBf16Linears) want.insert(ink::bf16_linear(8, k, n));
  for (auto n : {ink::kTpDraftPrep, ink::kTpDraftWindow, ink::kTpDraftGlobal, ink::kTpDraftGlobalDpas, ink::kTpDraftHead,
                 ink::kTpDraftFold})
    want.emplace(n);
  for (unsigned rank = 0; rank < 2; ++rank) {
    want.insert(ink::tp_draft_recurrent(rank));
    want.insert(ink::tp_draft_recurrent_seqs(rank));   // the batched draft's 31-row candidate merge
  }
  want.insert(ink::attn_post());
  want.emplace(ink::kHeadCandidates);
  want.insert(ink::head_candidates());
  for (const auto format : {common::ExpertFpFormat::Nvfp4, common::ExpertFpFormat::Mxfp8})
    want.insert(ink::moe(1, format) + "_POST");
  want.emplace(ink::kControllerGlue);
  want.emplace(ink::kSplitGlue);   // the decode glue a row over several work-groups
  want.emplace(std::string(ink::kPrep) + "_FUSED");
  want.emplace(std::string(ink::kPrep) + "_FUSED_KV8");
  for (const char* form : {"_FUSED_PAGED", "_FUSED_KV8_PAGED", "_FUSED_ROWS", "_FUSED_KV8_ROWS"})
    want.insert(std::string(ink::kPrep) + form);
  want.insert(std::string(ink::kGlue) + "_ROWS");
  want.insert(ink::route());
  want.insert(ink::route() + "_M1_FUSED");
  want.insert(ink::route_select());
  want.insert(ink::markov_linear());
  for (const auto& [k, n] : ink::kDraftBf16Linears) want.insert(ink::bf16_linear(8, k, n));
  want.insert(ink::int8(1, 256, ink::D::head_rows));
  for (auto n : {ink::kDraftPrep, ink::kDraftWindow, ink::kGlue, ink::kPrep, ink::kDraftGlobal, ink::kDraftGlobalDpas, ink::kDraftRecurrent}) want.emplace(n);
  want.insert(std::string(ink::kDraftRecurrent) + "_SEQS");   // several requests' batched draft
  for (const char* form : {"_PAIR_VERIFY", "_KV8_PAIR_VERIFY", "_PAIR_VERIFY_PAGED", "_KV8_PAIR_VERIFY_PAGED"})
    want.insert(ink::prefill_attn(false) + form);   // deep verify
  for (const bool local : {true, false})   // a row step's attention, one card and tp
    for (const char* form : {"_PAIR_ROWS", "_KV8_PAIR_ROWS"}) {
      if (local && form[1] == 'K') continue;   // the rings stay bf16
      want.insert(ink::prefill_attn(local) + form);
      want.insert(ink::tp_prefill_attn(local) + form);
    }
  CHECK(same("decode", want, ink::kVariants));

  // The prompt pass, one card and tp.
  std::set<std::string> prompt;
  for (const auto format : {common::ExpertFpFormat::Nvfp4, common::ExpertFpFormat::Mxfp8})
    for (bool gate_up : {false, true}) {
      prompt.insert(ink::prefill_expert(format, gate_up));
      prompt.insert(ink::tp_prefill_expert(format, gate_up));
    }
  for (const std::string_view n :
       {ink::kPrefillGlue, ink::kTpPrefillGlue, ink::kPrefillMoe, ink::kTpPrefillMoe, ink::kTpPrefillSumsI8})
    prompt.emplace(n);
  for (const std::string_view prep : {ink::kPrefillPrep, ink::kTpPrefillPrep}) {
    prompt.emplace(prep);
    prompt.insert(std::string(prep) + "_KV8");
  }
  for (const char* form : {"_PAGED", "_KV8_PAGED"}) {
    prompt.insert(std::string(ink::kPrefillPrep) + form);
    prompt.insert(std::string(ink::kTpPrefillPrep) + form);
  }
  for (const char* form : {"_PAIR_PAGED", "_KV8_PAIR_PAGED", "_KV8_I8S_PAIR_PAGED"})
    prompt.insert(ink::tp_prefill_attn(false) + form);
  for (const char* form : {"_PAIR_PAGED", "_KV8_PAIR_PAGED", "_KV8_I8S_PAIR_PAGED"})
    prompt.insert(ink::prefill_attn(false) + form);   // several requests: a prompt into a request's pages
  for (bool local : {false, true}) {
    prompt.insert(ink::prefill_attn(local));   // the 8-row form: inkling2_pf_attn_test's yardstick for the pair
    prompt.insert(ink::prefill_attn(local) + "_PAIR");
    prompt.insert(ink::tp_prefill_attn(local) + "_PAIR");
  }
  for (const char* form : {"_KV8", "_KV8_PAIR", "_KV8_I8S_PAIR"})
    prompt.insert(ink::prefill_attn(false) + form);
  for (const char* form : {"_KV8_PAIR", "_KV8_I8S_PAIR"}) prompt.insert(ink::tp_prefill_attn(false) + form);
  prompt.emplace(ink::kPrefillSort);
  prompt.emplace(ink::kDraftContextPrefill);
  prompt.emplace(ink::kTpDraftContextPrefill);
  for (unsigned k : {ink::D::hidden, 3072u, 1536u}) prompt.insert("ink_int8_K" + std::to_string(k));   // the int8 pass
  for (unsigned n : {ink::D::inter, 2 * ink::D::inter}) prompt.insert(ink::prefill_expert_s4(n));   // two cards' s4 experts
  prompt.emplace(ink::kTpPrefillExpertI8);   // `tp`'s int8 gate||up, the fused form
  CHECK_EQ(std::string(ink::kTpPrefillExpertI8), std::string("pf_moe_i8gu_K2304_N1152_INK_S4"));
  for (unsigned sn : {2u, 4u}) {
    prompt.insert(kernels::pf_gemm_small_variant(2, 2, sn, false) + (sn == 2 ? "_INK" : ""));
    prompt.insert(kernels::pf_gemm_small_variant(2, 2, sn, false) + (sn == 2 ? "_INK_CS" : "_CS"));   // int8 scales
  }
  for (const std::string& n : {kernels::pf_gemm_variant(false), std::string("pf_gemm_T0_CS"), std::string("pf_ink_slab"),
                               kernels::pf_gemm_i8_variant(false),
                               kernels::pf_gemm_i8_m128_variant(kernels::pf_gemm_i8_variant(false))})
    prompt.insert(n);
  CHECK(same("prompt", prompt, ink::kPrefillVariants));
  // A controller as one launch: its name, and the cards it is for - an Xe-core a (row, stream), at 20 and 32 cores.
  CHECK_EQ(ink::controller_one(8, 3), std::string(ink::kSplitGlue) + "_ONE_M8_S3");
  for (const unsigned m : {7u, 8u, 9u, 10u}) {
    CHECK(ink::controller_one_fits(m, 3, 32));
    CHECK(!ink::controller_one_fits(m, 3, 20));
  }
  CHECK(ink::controller_one_fits(6, 3, 20));
  CHECK(!ink::controller_one_fits(11, 3, 32));
  CHECK(ink::controller_one_fits(16, 1, 20));
  CHECK(!ink::controller_one_fits(16, 3, 32));
}
