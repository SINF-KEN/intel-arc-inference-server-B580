#pragma once
#include <array>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen3_prefill_variants.h"
#include "kernels/qwen3_variants.h"
#include "model/qwen3.h"

// Qwen3-8B device binary names and launch geometry (host mirror of src/kernels/CMakeLists.txt).
namespace kernels::qwen3 {

inline constexpr unsigned kHidden = 4096, kInter = 12288, kQHeads = 32, kKvHeads = 8, kHd = 128;
inline constexpr unsigned kQkvN = 6144, kGateUpN = 24576, kVocab = 151936;

inline constexpr unsigned kNormG = 16, kNormW = 16, kNormWg = 256;
inline constexpr unsigned kSiluChunk = 256, kPfSiluChunk = 4096;
inline constexpr unsigned kAttnTgt = 32, kAttnWg = 128, kAttnPart = 130;
inline constexpr unsigned kPrepWg = 128;
inline constexpr unsigned kArgmaxChunk = 1024, kArgmaxWg = 256, kEmbedWg = 256;
inline constexpr unsigned kPfC = 2048, kPfSlab = kPfSlabWidth;   // 1024
inline constexpr unsigned kPfFlashRpw = 8, kPfFlashHpw = 4;

inline constexpr unsigned silu_groups() { return (kInter + kSiluChunk - 1) / kSiluChunk; }         // 48
inline constexpr unsigned pf_silu_groups() { return (kInter + kPfSiluChunk - 1) / kPfSiluChunk; } // 3
inline constexpr unsigned argmax_groups() { return (kVocab + kArgmaxChunk - 1) / kArgmaxChunk; }  // 149

inline constexpr unsigned kMaxBatchM = 8;

inline std::string name(std::string_view role, std::array<unsigned, 4> key) {
  const std::span<const Variant> table =
      key[0] == kPfC ? std::span<const Variant>(kPrefillVariants) : std::span<const Variant>(kDecodeVariants);
  return std::string(variant(table, role, key));
}

inline std::string embed_variant(unsigned M) { return name("embed", {M}); }
inline std::string fold_variant(unsigned M, unsigned SP) { return prep_res_fold_variant(M, kHidden, SP, kNormG); }
inline std::string norm_variant(unsigned M) { return name("norm", {M}); }
inline std::string attn_prep_variant(unsigned M, unsigned S) { return name("attn_prep", {M, S}); }
inline std::string attn_prep_batch_variant(unsigned M, unsigned S) { return name("attn_prep_batch", {M, S}); }
inline std::string attn_variant(unsigned M) { return name("attn", {M, kAttnTgt}); }
inline std::string attn_batch_variant() { return std::string(variant(kDecodeVariants, "attn_batch")); }
inline std::string silu_variant(unsigned M, unsigned S) { return name("silu", {M, S}); }
inline std::string argmax1_variant(unsigned M) { return name("argmax1", {M}); }
inline std::string argmax2_variant() { return std::string(variant(kDecodeVariants, "argmax2")); }

inline std::string qkv_variant(unsigned S = 2, unsigned M = 1) { return gemv_variant(M, kHidden, kQkvN, S, 1); }
inline std::string oproj_variant(unsigned S = 4, unsigned M = 1) { return gemv_variant(M, kHidden, kHidden, S, 1); }
inline std::string gate_up_variant(unsigned S = 2, unsigned M = 1) { return gemv_variant(M, kHidden, kGateUpN, S, 1); }
inline std::string down_variant(unsigned S = 8, unsigned M = 1) { return gemv_variant(M, kInter, kHidden, S, 1); }
inline std::string lm_head_variant(model::WeightKind kind, unsigned M = 1) {
  switch (kind) {
    case model::WeightKind::Int4:
      return gemv_variant(M, kHidden, kVocab, 1, 1);
    case model::WeightKind::Int8:
      return gemv_i8w_variant(M, kHidden, kVocab);
    case model::WeightKind::Bf16:
      return gemv_bf16_variant(M, kHidden, kVocab, gemv_bf16_tiling(kVocab));
  }
  return gemv_bf16_variant(M, kHidden, kVocab, gemv_bf16_tiling(kVocab));
}

inline std::vector<std::string> decode_variants(model::WeightKind lm_kind) {
  return {
      embed_variant(1),
      fold_variant(1, 0),
      fold_variant(1, 4),
      fold_variant(1, 8),
      norm_variant(1),
      qkv_variant(),
      attn_prep_variant(1, 2),
      attn_variant(1),
      oproj_variant(),
      gate_up_variant(),
      silu_variant(1, 2),
      down_variant(),
      lm_head_variant(lm_kind),
      argmax1_variant(1),
      argmax2_variant(),
  };
}

inline std::vector<std::string> batch_decode_variants(unsigned M, model::WeightKind lm_kind) {
  return {
      embed_variant(M),
      fold_variant(M, 0),
      fold_variant(M, 4),
      fold_variant(M, 8),
      norm_variant(M),
      qkv_variant(2, M),
      attn_prep_batch_variant(M, 2),
      attn_batch_variant(),
      oproj_variant(4, M),
      gate_up_variant(2, M),
      silu_variant(M, 2),
      down_variant(8, M),
      lm_head_variant(lm_kind, M),
      argmax1_variant(M),
  };
}

// Prefill variant names.
inline std::string pf_embed_variant() { return std::string(variant(kPrefillVariants, "embed")); }
inline std::string pf_fold_variant(unsigned SP) { return pf_res_fold_variant(kHidden, SP, kNormG); }
inline std::string pf_norm_variant() { return name("norm", {kPfC}); }
inline std::string pf_attn_prep_variant() { return name("attn_prep", {kPfC, 1}); }
inline std::string pf_flash_variant() { return std::string(variant(kPrefillVariants, "flash")); }
inline std::string pf_silu_variant() { return std::string(variant(kPrefillVariants, "silu")); }
inline std::string pf_int4_slab_variant(unsigned K, unsigned N) {
  return std::string(variant(kPrefillVariants, "dequant_slab", {K, N}));
}
inline std::string pf_gemm_variant() { return "pf_gemm_T0"; }

inline std::vector<std::string> prefill_variants() {
  return {
      pf_embed_variant(),
      pf_fold_variant(0),
      pf_fold_variant(1),
      pf_norm_variant(),
      pf_attn_prep_variant(),
      pf_flash_variant(),
      pf_silu_variant(),
      pf_int4_slab_variant(kHidden, kQkvN),
      pf_int4_slab_variant(kHidden, kHidden),
      pf_int4_slab_variant(kHidden, kGateUpN),
      pf_int4_slab_variant(kInter, kHidden),
      pf_gemm_variant(),
      pf_gemm_silu_variant(),
      pf_gemm_small_variant(2, 2, 4, true),
      pf_gemm_small_variant(4, 2, 4, true),
      pf_gemm_q4_variant(4, 1, 1, 1, false),
      pf_gemm_q4_variant(8, 1, 2, 1, false),
  };
}

}  // namespace kernels::qwen3
