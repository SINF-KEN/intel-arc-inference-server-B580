// host: every binary Flash-Next's DFlash 2 drafter lists bind (kernels::dflash::
// flash_next_draft_variants: the bf16 drafter with both head forms, and the served int4 one with the 2-bit candidate
// head) is a compiled file in the build's kernel directory - the CMake block
// plus the df_attn / df_topk / df_select binaries block builds for Qwen3.8's drafter (the same 32 / 8 x 128
// attention, the same 248320-row head and selector). And the names carry what their code bakes: df_prep and
// df_proj_wide at hidden 2560 / FF 7680, the fc at K 12800 (5 taps x 2560), the conv kernel projections at N 640, the
// selector's at N 256. No device.
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>

#include "check.h"
#include "kernel_manifest.h"
#include "kernels/dflash_kernels.h"
#include "kernels/kernels.h"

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
  for (bool int8 : {false, true})
    for (const std::string& v : kd::flash_next_draft_variants(int8)) built(v);
  for (const std::string& v : kd::flash_next_draft_variants(true, true)) built(v);
  CHECK(kd::prep_variant(kd::kFlashNext) == "df_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320");
  CHECK(kd::proj_wide_variant(kd::kFlashNext) == "df_proj_wide_H2560_KV8_D128_R2048");
  CHECK(kd::attn_variant(kd::kFlashNext, 1, 4) == kd::attn_variant(kd::kQwen38, 1, 4));
  CHECK(kd::attn_dpas_variant(kd::kFlashNext, 4) == "df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4_g256");
  CHECK(kd::select_variant(true, kd::kFlashNext) == "df_select_M8_K16_Q16_RK256_V248320");
  const std::vector<std::string> v = kd::flash_next_draft_variants(true);
  for (const char* want : {"gemv_bf16_M8_K12800_N2560", "gemv_bf16_M8_K2560_N640_C16_S16", "gemv_bf16_M8_K2560_N256_C16_S16",
                           "gemv_bf16_M8_K2560_N15360", "gemv_i8w_M7_K2560_N248320"}) {
    bool found = false;
    for (const std::string& s : v) found = found || s == want;
    CHECK(found);
  }
  // the int4 form: one slice a linear (the plain df_prep / df_select), the 2-bit head's pass and the rescore at K 2560
  const std::vector<std::string> q = kd::flash_next_draft_variants(true, true);
  for (const char* want : {"df_prep_M8_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320", "df_select_M8_K16_Q16_RK256_V248320",
                           "gemm_sm_M8_K12800_N2560_S1_L1_wg_mg", "gemm_sm_M8_K2560_N640_S1_L1_wg_mg_xa",
                           "gemm_sm_M7_K2560_N248320_S1_L3_mg_xa", "df_candidate_R7_N248320_U248077_K64",
                           "df_rerank_R7_K2560_U248077_C64_Q4"}) {
    bool found = false;
    for (const std::string& s : q) found = found || s == want;
    CHECK(found);
  }
  // nine to sixteen requests in one pass of 64 rows: the attention part over sixteen rings, the walk over sixteen
  // Controls
  for (const std::string& x : kd::seqs_variants(kd::kSeqsRowsWide, false, kd::kFlashNext, kd::kSeqsMost)) built(x);
  CHECK(kd::seqs_variants(kd::kSeqsRowsWide, false, kd::kFlashNext, kd::kSeqsMost) ==
        std::vector<std::string>({"df_prep_M64_H2560_I7680_Q32KV8_D128_G16T2_R2048_V248320_SEQS",
                                  "df_attn_M64_Q32KV8_D128_R2048_W2048_P64_dpas_SEQS16",
                                  "df_attn_M64_Q32KV8_D128_R2048_W2048_P64_H1_B4_SEQS",
                                  "df_select_M64_K16_Q16_RK256_V248320_SEQS16"}));
  std::printf("flash_next_dflash_names_test: %zu bindings, every binary compiled: OK\n", n);
  return 0;
}
