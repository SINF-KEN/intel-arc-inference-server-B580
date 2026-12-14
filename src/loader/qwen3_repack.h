#pragma once
#include <cstddef>
#include <cstdint>
#include <set>
#include <string>
#include <vector>

#include "loader/quant.h"
#include "loader/safetensors.h"
#include "model/qwen3.h"

// Host half of the Qwen3-8B loader (no Level Zero).
namespace loader {

// Determines whether lm_head in the checkpoint is Int4 GPTQ or Bf16.
model::WeightKind qwen3_lm_head_kind(const SafetensorsSet& st);

// Expected checkpoint tensor names for Qwen3-8B.
std::vector<std::string> qwen3_expected_names(const model::Qwen3Desc& d, model::WeightKind lm_kind);

// RoPE table fp32 [max_len][2][head_dim / 2], cos then sin, each rounded to bf16 value.
std::vector<float> qwen3_rope_table(const model::Qwen3Desc& d, uint32_t max_len);

struct Qwen3HostLayer {
  std::vector<uint32_t> qkv_tiles, oproj_tiles, gate_up_tiles, down_tiles;
  std::vector<float> norms;   // input_layernorm | post_attention_layernorm | q_norm | k_norm
  size_t src_int4_bytes = 0, src_bf16_bytes = 0;
};

class Qwen3Checkpoint {
 public:
  Qwen3Checkpoint(const model::Qwen3Desc& d, const SafetensorsSet& set);

  void check_names() const;
  void repack_layer(uint32_t layer, Qwen3HostLayer& out);
  const uint16_t* embed();               // bf16 [vocab][hidden]
  std::vector<float> final_norm();       // fp32 [hidden]
  const uint16_t* lm_head_bf16();        // bf16 [vocab][hidden] (when lm_head_kind == Bf16)
  LinearSrc lm_head_int4() { return int4("lm_head", d_.hidden, d_.vocab); }
  size_t skip_layers_from(uint32_t from);
  size_t unconsumed(std::string* names = nullptr) const;
  const model::Qwen3Desc& desc() const { return d_; }

 private:
  LinearSrc int4(const std::string& prefix, uint32_t K, uint32_t N);
  TensorInfo take(const std::string& name, uint64_t elems);
  void widen(const TensorInfo& t, float* dst) const;

  model::Qwen3Desc d_;
  const SafetensorsSet& set_;
  std::set<std::string> consumed_;
};

}  // namespace loader
