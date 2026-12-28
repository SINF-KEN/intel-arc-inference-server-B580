// the binaries a Qwen3.8-Flash-Next prefill chunk binds (kernels::qwen4exp::prefill_variants - the
// names runtime/qwen4exp/qwen4exp_prefill.cc forms) for both attention forms and both PLE scale forms, against the ones the build makes for it (passed as arguments: tests/CMakeLists.txt's
// B70_Q4EXP_PREFILL_KERNELS, `kernel_<name>` - src/kernels/CMakeLists.txt's block, plus the reused names other
// blocks build: pf_gemm_T0, Qwen3.8's pf_gdn_*, q4_route_M1, Kolibri's 6144 x 2560 slab). Host only: a
// name the walk would ask for that no CMake line builds fails here on the host, not at prepare_prefill on the GPU
// machine; and
// nothing listed is dead. Also pins the prefill constants the walk and the planner share with the kernels' names.
#include <cstdio>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/qwen4exp_kernels.h"

int main(int argc, char** argv) {
  namespace kq = kernels::qwen4exp;
  std::set<std::string> built;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    CHECK(a.rfind("kernel_", 0) == 0);
    built.insert(a.substr(7));
  }
  CHECK(!built.empty());
  CHECK_EQ(kq::kPfC, 2048u);
  CHECK_EQ(kq::kPfCWide, 4096u);
  CHECK_EQ(kq::pf_hdr::words(), 528u);
  CHECK_EQ(kq::kPfTm, kernels::pf_moe::kTileM);
  CHECK_EQ(kq::kPfSlab, kernels::kPfSlabWidth);
  CHECK(kq::kPfIdxLd >= kq::kIdxN && kq::kPfIdxLd % 256 == 0 && kq::kPfHcDownLd >= kq::kHcDownN && kq::kPfHcDownLd % 256 == 0);
  CHECK((kq::kQHeads / kq::kKvHeads) % kq::kPfFlashHpw == 0);   // HPW divides GQA 12 (pf_flash_attn's #error)
  // the weight batches (derived): gate||up 81 blocks a batch, 7 batches; down 163, 4 - of 513 blocks (the shared last)
  const size_t gu = size_t(kq::kHidden) * 2 * kq::kInter * 2, dn = size_t(kq::kInter) * kq::kHidden * 2;
  CHECK(gu == 6553600 && dn == 3276800);
  CHECK(kq::kPfBatchBytes / gu == 81 && (kq::kExperts + 1 + 80) / 81 == 7);
  CHECK(kq::kPfBatchBytes / dn == 163 && (kq::kExperts + 1 + 162) / 163 == 4);
  CHECK_EQ(kq::pf_moe_variant(), std::string("q4_pf_moe_E512_T10_D2560_I640_L256"));
  CHECK_EQ(kq::pf_sparse_attn_variant(), std::string("q4_pf_sparse_attn_Q24KV2"));
  CHECK_EQ(kq::pf_ple_variant(), std::string("q4_pf_ple_C2048"));
  CHECK_EQ(kq::pf_bf16_slab_variant(10240, 336), std::string("q4_pf_bf16_slab_K10240_N336"));
  CHECK_EQ(kq::pf_int4_slab_variant(2560, 16384), std::string("pf_dequant_slab_K2560_N16384_L0"));
  CHECK_EQ(kq::pf_int4_slab_variant(6144, 2560), std::string("pf_int4_slab_K6144_N2560"));
  CHECK_EQ(kq::pf_int4_slab_variant(2560, 16384, true), std::string("pf_dequant_slab_K2560_N16384_L0_BS"));
  CHECK_EQ(kq::pf_int4_slab_variant(6144, 2560, true), std::string("pf_int4_slab_K6144_N2560"));   // a tail: no _BS form
  CHECK_EQ(kq::pf_qsa_variant(kq::kPfCWide), std::string("q4_qsa_M4096_T512_W256_PF_I4H"));
  CHECK_EQ(kq::pf_qsa_variant(), std::string("q4_qsa_M2048_T512_W256_PF_I4H"));
  // loaded with the vision tower (kFlashNextMr): the target's M-RoPE twin, the head's plain
  CHECK_EQ(kq::pf_qsa_variant(kq::kPfC, false, kq::kFlashNextMr), std::string("q4_qsa_M2048_T512_W256_MR_PF_I4H"));
  CHECK_EQ(kq::pf_qsa_variant(kq::kPfC, false, kq::kFlashNextMr, true), std::string("q4_qsa_M2048_T512_W256_PF_I4H"));
  CHECK_EQ(kq::pf_qsa_variant(kq::kPfC, true), std::string("q4_qsa_M2048_T512_W256_PF"));
  CHECK_EQ(kq::pf_ple_gather_variant(true), std::string("q4_ple_gather_M2048_BF16_PF"));
  CHECK_EQ(kq::pf_hc_up_mix_variant(), std::string("q4_hc_up_mix_M2048_I_D512_R4C64_Q8"));
  CHECK_EQ(kq::pf_hc_up_mix_variant(kq::kPfC, false), std::string("q4_hc_up_mix_M2048_I_D512_R4C64"));
  CHECK_EQ(kq::pf_hc_up_gemm_variant(), std::string("q4_hc_up_gemm_M2048_D512"));
  CHECK_EQ(kq::pf_hc_slab_variant(), std::string("q4_hc_slab_i8_N336"));
  // q4d's down||inject pitch: its 656 rows past 512 (the runtime's down_f32 at pf_ld(hc_down_rows()))
  CHECK_EQ(kq::pf_hc_up_mix_variant(kq::kPfC, true, kq::kQwen4Dense),
           std::string("q4_hc_up_mix_M2048_I_D768_R4C64_Q8_D5120L640"));
  CHECK_EQ(kq::pf_hc_up_gemm_variant(kq::kPfC, kq::kQwen4Moe), std::string("q4_hc_up_gemm_M2048_D512_D2048L256"));
  CHECK_EQ(kq::pf_hc_slab_variant(kq::kQwen4Dense), std::string("q4_hc_slab_i8_N656_D5120L640"));
  CHECK_EQ(kq::pf_hc_combine_norm_variant(kq::HcSrc::Slices, true), std::string("q4_hc_combine_norm_M2048_S1"));
  CHECK_EQ(kq::pf_embed_variant(), std::string("pf_embed_gather_D2560"));
  CHECK_EQ(kq::pf_ab_variant(), std::string("pf_ab_proj_D2560"));
  CHECK_EQ(kq::pf_router_variant(), std::string("pf_moe_router_K2560_N528"));
  CHECK_EQ(kq::pf_gemm_gu_variant(), std::string("pf_moe_gemm_K2560_N1280_SILU"));
  CHECK_EQ(kq::pf_gemm_dn_variant(), std::string("pf_moe_gemm_K640_N2560"));
  CHECK_EQ(kq::pf_gated_head_q4_variant(), std::string("pf_gated_head_SIG_OB"));
  CHECK_EQ(kq::pf_flash_q4_variant(), std::string("pf_flash_attn_Q24KV2"));
  CHECK_EQ(kq::pf_attn_prep_q4_variant(), std::string("pf_attn_prep_q16_Q24KV2"));
  CHECK_EQ(kq::pf_attn_prep_q4_variant(kq::kFlashNextMr), std::string("pf_attn_prep_q16_Q24KV2_MR"));
  CHECK_EQ(kq::pf_attn_prep_q4_variant(kq::kFlashNextMr, true), std::string("pf_attn_prep_q16_Q24KV2"));   // the head's
  CHECK_EQ(kq::pf_gate_q4_variant(), std::string("pf_attn_Q24KV2"));
  std::set<std::string> bound;
  for (bool ple_bf16 : {false, true})
    for (unsigned C : {kq::kPfC, kq::kPfCWide})   // the 2048- and the 4096-row chunk's scratch
      for (const std::string& v : kq::prefill_variants(ple_bf16, C)) bound.insert(v);
  for (const std::string& v : bound)
    if (!built.count(v)) {
      std::fprintf(stderr, "the Qwen3.8-Flash-Next prefill walk binds %s, which B70_Q4EXP_PREFILL_KERNELS does not list\n",
                   v.c_str());
      return 1;
    }
  for (const std::string& b : built)
    if (!bound.count(b)) {
      std::fprintf(stderr, "%s is listed (B70_Q4EXP_PREFILL_KERNELS) but the prefill walk binds nothing of it\n",
                   b.c_str());
      return 1;
    }
  std::printf("qwen4exp_pf_variant_names_test OK: %zu bound names, %zu binaries\n", bound.size(), built.size());
  return 0;
}
