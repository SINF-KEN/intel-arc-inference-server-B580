// host: every binary Qwen4-35B-A3B's DFlash 2 drafter lists bind (kernels::dflash::qwen4_moe_draft_variants: the bf16
// release loaded as int8, the 2-bit candidate head) is a compiled file in the build's kernel directory - its CMake block
// plus the df_select / df_candidate binaries Qwen3.8's drafter block builds (the same 248320-row head and selector) and
// the hidden-2048 x 512 int8 row and 2-bit head at 7 rows; the target's taps kernel at hidden 2048. And the names carry
// what their code bakes: df_prep at hidden 2048 / FF 6144 / 16 / 2 heads, the causal reduce, the fc at K 10240. The
// batched draft's SEQS forms (kernels::dflash::qwen4_moe_seqs_variants) too, at 8 rows and at four blocks with the
// int4 rows at 32 and the 2-bit head at 31. No device.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/dflash_kernels.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"

int main() {
  namespace kd = kernels::dflash;
  size_t n = 0;
  auto built = [&](const std::string& v) {
    if (!kernel_declared(v)) {
      std::fprintf(stderr, "not declared by CMake: %s\n", v.c_str());
      std::exit(1);
    }
    ++n;
  };
  const std::vector<std::string> v = kd::qwen4_moe_draft_variants();
  for (const std::string& s : v) built(s);
  for (const std::string& s : kd::qwen4_moe_draft_variants(true)) built(s);   // the packed int4 export
  CHECK(kd::linear_variant(2, kd::kM, 10240, 2048) == "gemm_sm_M8_K10240_N2048_S1_L1_wg_mg_pf");
  built(kernels::qwen4exp::tap_mean_variant(kernels::qwen4exp::kQwen4Moe));
  built(kernels::qwen4exp::tap_mean_variant(kernels::qwen4exp::kQwen4Moe, 1));
  CHECK(kd::prep_variant(kd::kQwen4Moe) == "df_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320");
  CHECK(kd::proj_wide_variant(kd::kQwen4Moe) == "df_proj_wide_H2048_KV2_D128_R2048");
  CHECK(kd::attn_variant(kd::kQwen4Moe, 1, 4) == "df_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C");
  CHECK(kd::attn_dpas_variant(kd::kQwen4Moe, kd::kQwen4MoeAttnKs) ==
        "df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_k2_g256_blk");
  CHECK(kd::select_variant(true, kd::kQwen4Moe) == "df_select_M8_K16_Q16_RK256_V248320");
  // several requests' batched draft (one card): the SEQS forms at its shapes, the selector walk Qwen3.8's
  for (const std::string& x : kd::qwen4_moe_seqs_variants()) built(x);
  CHECK(kd::qwen4_moe_seqs_variants() ==
        std::vector<std::string>({"df_prep_M8_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS",
                                  "df_attn_M8_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS",
                                  "df_attn_M8_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS",
                                  "df_select_M8_K16_Q16_RK256_V248320_SEQS"}));
  // the packed int4 drafter's batched pass at 16 rows (kSeqsRowsHalf: up to four blocks in two 8-row blocks): the SEQS
  // forms, the draft list's int4 rows at 16 and the 2-bit head at 15
  for (const std::string& x : kd::qwen4_moe_seqs_variants(kd::kSeqsRowsHalf)) built(x);
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{2048, 2560}, {2048, 2048}, {2048, 12288}, {6144, 2048},
                             {2048, 256}, {2048, 512}})
    built(kd::linear_variant(2, kd::kSeqsRowsHalf, K, N));
  built(kernels::gemm_sm_variant(kd::kSeqsRowsHalf - 1, *kernels::small_m_tuning(2048, 248320, 1, 3)));
  // at four blocks (kSeqsRows): the SEQS forms, the draft list's int4 rows at 32 and the 2-bit head at 31; and eight
  // blocks in those 32 rows (a tp card's up to eight requests in one pass)
  for (const std::string& x : kd::qwen4_moe_seqs_variants(kd::kSeqsRows)) built(x);
  for (const std::string& x : kd::seqs_variants(kd::kSeqsRows, false, kd::kQwen4Moe, kd::kSeqsWide)) built(x);
  CHECK(kd::attn_seqs_part_variant([] {
          kd::Shape w = kd::kQwen4Moe;
          w.M = kd::kSeqsRows;
          return w;
        }(), kd::kSeqsWide) == "df_attn_M32_Q16KV2_D128_R2048_W2048_P64_dpas_g256_SEQS8");
  // the rows projection over eight requests' rings, at the 8-row and the 32-row list
  for (const unsigned M : {kd::kM, kd::kSeqsRows})
    built(kd::prep_seqs_wide_variant(M, false, kd::kQwen4Moe.NH, kd::kQwen4Moe.H));
  CHECK(kd::prep_seqs_wide_variant(kd::kSeqsRows, false, kd::kQwen4Moe.NH, kd::kQwen4Moe.H) ==
        "df_prep_M32_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS8");
  // and at eight blocks (kSeqsRowsWide): a tp card's eight requests in one pass, its linears at 64 and its head at 63
  for (const std::string& x : kd::qwen4_moe_seqs_variants(kd::kSeqsRowsWide)) built(x);
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{2048, 2560}, {2048, 2048}, {2048, 12288}, {6144, 2048},
                             {2048, 256}, {2048, 512}})
    built(kd::linear_variant(2, kd::kSeqsRowsWide, K, N));
  CHECK(kd::linear_variant(2, kd::kSeqsRowsWide, 2048, 12288) == "gemm_sm_wide_M64_K2048_N12288_S1_L1_wg_mg_rc32_pf1_g256");
  built(kernels::gemm_sm_variant(kd::kSeqsRowsWide - 1, *kernels::small_m_tuning(2048, 248320, 1, 3)));
  // and those 64 rows over sixteen blocks (kSeqsMost): nine to sixteen requests in one pass, the prep and the reduce the
  // eight blocks' binaries
  for (const std::string& x : kd::seqs_variants(kd::kSeqsRowsWide, false, kd::kQwen4Moe, kd::kSeqsMost)) built(x);
  CHECK(kd::seqs_variants(kd::kSeqsRowsWide, false, kd::kQwen4Moe, kd::kSeqsMost) ==
        std::vector<std::string>({"df_prep_M64_H2048_I6144_Q16KV2_D128_G16T2_R2048_V248320_SEQS",
                                  "df_attn_M64_Q16KV2_D128_R2048_W2048_P64_dpas_SEQS16",
                                  "df_attn_M64_Q16KV2_D128_R2048_W2048_P64_H1_B4_C_SEQS",
                                  "df_select_M64_K16_Q16_RK256_V248320_SEQS16"}));
  for (const auto& [K, N] : {std::pair<unsigned, unsigned>{2048, 2560}, {2048, 2048}, {2048, 12288}, {6144, 2048},
                             {2048, 256}, {2048, 512}})
    built(kd::linear_variant(2, kd::kSeqsRows, K, N));
  CHECK(kd::linear_variant(2, kd::kSeqsRows, 2048, 12288) == "gemm_sm_wide_M32_K2048_N12288_S1_L1_wg_mg_rc32_pf1_g256");
  built(kernels::gemm_sm_variant(kd::kSeqsRows - 1, *kernels::small_m_tuning(2048, 248320, 1, 3)));
  for (const char* want : {"gemm_sm_i8w_M8_K10240_N2048_wg", "gemm_sm_i8w_M8_K2048_N12288_wg",
                           "gemm_sm_i8w_M8_K2048_N512", "gemm_sm_M7_K2048_N248320_S1_L3_mg_xa",
                           "df_candidate_R7_N248320_U248077_K64", "df_rerank_R7_K2048_U248077_C64_Q4"}) {
    bool found = false;
    for (const std::string& s : v) found = found || s == want;
    if (!found) std::fprintf(stderr, "not bound: %s\n", want);
    CHECK(found);
  }
  std::printf("qwen4_moe_dflash_names_test: %zu bindings, every binary compiled: OK\n", n);
  return 0;
}
