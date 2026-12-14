#pragma once
#include <cstddef>
#include <cstdint>

#include "loader/int4_layout.h"
#include "model/qwen3.h"

// Pure byte counts for Qwen3-8B's device weight allocations (no Level Zero).
namespace loader {

inline size_t qwen3_int4_bytes(uint32_t K, uint32_t N) {
  return size_t(K / 8) * N * 4 + size_t(K / 64) * N * 2;
}

inline size_t qwen3_layer_weight_bytes(const model::Qwen3Desc& d) {
  return qwen3_int4_bytes(d.hidden, d.qkv_n()) +
         qwen3_int4_bytes(d.q_n(), d.hidden) +
         qwen3_int4_bytes(d.hidden, d.gate_up_n()) +
         qwen3_int4_bytes(d.intermediate, d.hidden) +
         size_t(d.norm_floats()) * 4;
}

inline size_t qwen3_embed_bytes(const model::Qwen3Desc& d) { return size_t(d.vocab) * d.hidden * 2; }
inline size_t qwen3_final_norm_bytes(const model::Qwen3Desc& d) { return size_t(d.hidden) * 4; }

inline size_t qwen3_lm_head_bytes(const model::Qwen3Desc& d, model::WeightKind kind) {
  switch (kind) {
    case model::WeightKind::Int4:
      return qwen3_int4_bytes(d.hidden, d.vocab);
    case model::WeightKind::Int8:
      return size_t(d.vocab) * d.hidden + size_t(d.vocab) * 4;
    case model::WeightKind::Bf16:
      return size_t(d.vocab) * d.hidden * 2;
  }
  return size_t(d.vocab) * d.hidden * 2;
}

inline size_t qwen3_weight_bytes(const model::Qwen3Desc& d, model::WeightKind lm_kind) {
  return qwen3_embed_bytes(d) +
         size_t(d.layers) * qwen3_layer_weight_bytes(d) +
         qwen3_final_norm_bytes(d) +
         qwen3_lm_head_bytes(d, lm_kind);
}

inline size_t qwen3_read_per_token(const model::Qwen3Desc& d, model::WeightKind lm_kind) {
  return size_t(d.layers) * qwen3_layer_weight_bytes(d) +
         qwen3_final_norm_bytes(d) +
         qwen3_lm_head_bytes(d, lm_kind);
}

}  // namespace loader
