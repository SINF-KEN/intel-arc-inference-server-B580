// the kernel variant names the runtime builds from a model descriptor.
// Host-only, no device and no compiled kernels: at Qwen3.8's shapes
// every name is exactly the one main built before (so no binary is
// renamed - the kernel command-line diff covers the build side), and other
// shapes add the suffixes of kernels/shape_suffix.h.
#include <cstdio>
#include <string>
#include "check.h"
#include "kernels/batch_kernels.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "model/model_desc.h"

namespace {

using model::ModelDesc;

// Every name the runtime builds that depends on a model shape (capture.cc, prefill/*.cc),
// formed exactly as the runtime forms it.
struct Names {
  std::string embed, gdn, gdn_slots, gated, attn_prep, attn_prep_s1, attn_dec, attn_red, attn_v2;
  std::string pf_embed, pf_ab, pf_gated, pf_conv, pf_wy, pf_scan, pf_prep_q16, pf_attn, pf_flash;
  std::string silu, res_fold, norm_finish, gemv_qkvz, gemv_ab, argmax;
  // a||b's int4 form, bound when the checkpoint quantised in_proj_a / in_proj_b
  // (capture.cc gdn_layer picks by the loaded weight's kind).
  std::string gemv_ab_int4;
};

Names names(const ModelDesc& d) {
  const unsigned k = d.gdn_k_heads, v = d.gdn_v_heads, q = d.fa_q_heads, kv = d.fa_kv_heads;
  const model::GemvShape& qz = d.shape(model::LinearId::QkvZ);
  const model::GemvShape& ab = d.shape(model::LinearId::AB);
  const model::GemvShape& ab4 = d.ab(model::WeightKind::Int4).shape;
  return {kernels::embed_gather_variant(1, d.hidden),
          kernels::gdn_step_variant(1, k, v),
          kernels::gdn_step_slots_variant(2, d.gdn_layers, k, v),
          kernels::prep_gated_head_variant(1, k, v),
          kernels::attn_prep_variant(1, q, kv),
          kernels::attn_prep_s1_variant(3, q, kv),
          kernels::attn_decode_variant(1, 16384, 64, q, kv),
          kernels::attn_reduce_variant(1, 16384, 64, q, kv),
          kernels::attn_v2_variant(1, 32, q, kv),
          kernels::pf_embed_gather_variant(d.hidden),
          kernels::pf_ab_proj_variant(d.hidden),
          kernels::pf_gated_head_variant(k, v),
          kernels::pf_gdn_conv_variant(k, v),
          kernels::pf_gdn_wy_variant(k, v),
          kernels::pf_gdn_scan_variant(k, v),
          kernels::pf_attn_prep_q16_variant(q, kv),
          kernels::pf_attn_variant(q, kv),
          kernels::pf_flash_attn_variant(q, kv),
          kernels::prep_silu_mul_variant(1, d.intermediate),
          kernels::prep_res_fold_variant(1, d.hidden, 4, 20),
          kernels::prep_norm_finish_variant(1, d.hidden, 20, 20),
          kernels::gemv_variant(1, qz.K, qz.N, qz.S, qz.layout),
          kernels::gemv_bf16_variant(1, ab.K, ab.N, kernels::gemv_bf16_tiling(ab.N)),
          kernels::argmax_stage1_variant(1, d.vocab_used),
          kernels::gemv_variant(1, ab4.K, ab4.N, ab4.S, ab4.layout)};
}

// main's names (0024bd1), spelled out: the Qwen3.8 binaries every list binds.
void check_main_names(const Names& n) {
  CHECK_EQ(n.embed, std::string("embed_gather_M1"));
  CHECK_EQ(n.gdn, std::string("gdn_step_M1"));
  CHECK_EQ(n.gated, std::string("prep_gated_head_M1"));
  CHECK_EQ(n.attn_prep, std::string("attn_prep_M1"));
  // the M-RoPE builds: `_MR` after the shape suffix, before the KV form and the row build
  CHECK_EQ(kernels::attn_prep_variant(1, 24, 4, true), std::string("attn_prep_M1_MR"));
  CHECK_EQ(kernels::attn_prep_kv8_variant(2, 16, 2, true), std::string("attn_prep_M2_Q16KV2_MR_KV8"));
  CHECK_EQ(kernels::kv_paged(kernels::attn_prep_rows_variant(5, false, true, 12, 2, true)),
           std::string("attn_prep_M5_Q12KV2_MR_KV8_ROWS_PG2048"));
  CHECK_EQ(kernels::pf_attn_prep_q16_variant(24, 4, true), std::string("pf_attn_prep_q16_MR"));
  CHECK_EQ(kernels::pf_attn_prep_kv8_variant(16, 2, true), std::string("pf_attn_prep_kv8_Q16KV2_MR"));
  CHECK_EQ(kernels::pf_attn_prep_kv8_i8s_variant(12, 2, true), std::string("pf_attn_prep_kv8_I8S_Q12KV2_MR"));
  CHECK_EQ(n.attn_prep_s1, std::string("attn_prep_M3_S1"));
  CHECK_EQ(n.attn_dec, std::string("attn_decode_M1_L16384_B64"));
  CHECK_EQ(n.attn_red, std::string("attn_reduce_M1_L16384_B64"));
  CHECK_EQ(n.attn_v2, std::string("attn_v2_M1_T32"));
  CHECK_EQ(n.pf_embed, std::string("pf_embed_gather"));
  CHECK_EQ(n.pf_ab, std::string("pf_ab_proj"));
  CHECK_EQ(n.pf_gated, std::string("pf_gated_head"));
  CHECK_EQ(n.pf_conv, std::string("pf_gdn_conv"));
  CHECK_EQ(n.pf_wy, std::string("pf_gdn_wy"));
  CHECK_EQ(n.pf_scan, std::string("pf_gdn_scan"));
  CHECK_EQ(n.pf_prep_q16, std::string("pf_attn_prep_q16"));
  CHECK_EQ(n.pf_attn, std::string("pf_attn"));
  CHECK_EQ(n.pf_flash, std::string("pf_flash_attn"));
  CHECK_EQ(n.res_fold, std::string("prep_res_fold_M1_K5120_SP4_G20"));
  CHECK_EQ(n.norm_finish, std::string("prep_norm_finish_M1_K5120_G20_W20"));
  CHECK_EQ(n.gemv_qkvz, std::string("gemv_M1_K5120_N16384_S1_L1"));
  CHECK_EQ(n.gemv_ab, std::string("gemv_bf16_M1_K5120_N128_C16_S16"));
}

}  // namespace

int main() {
  const Names q = names(model::qwen38());
  check_main_names(q);
  CHECK_EQ(q.gdn_slots, std::string("gdn_step_slots_M2"));
  CHECK_EQ(q.silu, std::string("prep_silu_mul_M1"));
  CHECK_EQ(q.argmax, std::string("argmax_stage1_M1"));
  // the DPAS verify attention (src/kernels/CMakeLists.txt's B70_VERIFY_DPAS block), at
  // Qwen3.8's heads with no suffix; the runtime forms it from the descriptor's heads.
  const model::ModelDesc& qd = model::qwen38();
  CHECK_EQ(kernels::attn_verify_dpas_variant(2, 32, false, qd.fa_q_heads, qd.fa_kv_heads),
           std::string("attn_verify_dpas_M2_T32"));
  CHECK_EQ(kernels::attn_verify_dpas_variant(8, 32, false, qd.fa_q_heads, qd.fa_kv_heads),
           std::string("attn_verify_dpas_M8_T32"));
  CHECK_EQ(kernels::attn_verify_dpas_variant(4, 32, true, qd.fa_q_heads, qd.fa_kv_heads),
           std::string("attn_verify_dpas_M4_T32_KV8"));
  CHECK_EQ(kernels::attn_verify_dpas_variant(4, 32, true), std::string("attn_verify_dpas_M4_T32_KV8"));

  // Qwen3.8's checkpoints ship a||b bf16: their int4 row exists in the descriptor
  // (the same contract at K 5120) but no binary is built for it - a capture would name it.
  CHECK_EQ(q.gemv_ab_int4, std::string("gemv_M1_K5120_N128_S1_L1"));
  // other widths carry their suffixes (the hidden-2048 binaries the q4m shape set reuses).
  CHECK_EQ(kernels::gemv_variant(1, 4096, 2048, 4, 0), std::string("gemv_M1_K4096_N2048_S4_L0"));
  CHECK_EQ(kernels::prep_res_fold_variant(1, 2048, 0, 20), std::string("prep_res_fold_M1_K2048_SP0_G20"));
  CHECK_EQ(kernels::gdn_step_variant(1, 16, 32), std::string("gdn_step_M1_GK16V32"));
  CHECK_EQ(kernels::pf_flash_attn_variant(16, 2), std::string("pf_flash_attn_Q16KV2"));

  std::puts("variant_names_test OK");
  return 0;
}
