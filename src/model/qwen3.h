#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"
#include "model/qwen35.h"   // GemvShape, WeightKind, Fuse

// Qwen3-8B (`Qwen3ForCausalLM`, config.json model_type `qwen3`) - standard dense GQA
// transformer (e.g. Goedel-LM/Goedel-Prover-V2-8B):
//
//   layers      36, all identical full causal attention + dense SwiGLU MLP
//   hidden      4096, intermediate 12288, RMSNorm eps 1e-6, plain w (`w * x_hat`)
//   attention   32 Q / 8 KV heads x 128 (GQA 4), per-head q_norm & k_norm,
//               full 128-dim NeoX RoPE (theta 1e6), no attention bias, no output gate
//   vocab       151936, untied embed_tokens / lm_head, EOS {151645, 151643}
//   context     trained_max_len 40960
namespace model {

enum class Qwen3LinearId { Qkv, OProj, GateUp, Down, LmHead, kCount };

struct Qwen3Linear {
  Qwen3LinearId id;
  GemvShape shape;
  WeightKind kind;
  Fuse fuse;
  std::vector<std::string> parts;   // layer-relative checkpoint prefixes, in column order
};

struct Qwen3Desc {
  std::string name, architecture, model_type;   // "qwen3-8b", "Qwen3ForCausalLM", "qwen3"
  uint32_t layers = 0;                          // 36; synthetic or --layers: 1..36
  uint32_t hidden = 0, intermediate = 0;        // 4096, 12288
  uint32_t q_heads = 0, kv_heads = 0, head_dim = 0;   // 32, 8, 128
  uint32_t vocab = 0, vocab_used = 0;           // 151936, 151936
  uint32_t trained_max_len = 0;                 // 40960
  std::vector<uint32_t> eos;                    // {151645, 151643}
  double rope_theta = 0;                        // 1000000.0
  float rms_eps = 0;                            // 1e-6f
  WeightKind lm_head_kind = WeightKind::Bf16;   // checkpoint's lm_head kind (Bf16 or Int4)

  // Int4 GEMV split-K widths (layout 0, g64 symmetric).
  uint32_t qkv_s = 0, oproj_s = 0, gate_up_s = 0, down_s = 0;

  uint32_t q_n() const { return q_heads * head_dim; }         // 4096
  uint32_t kv_n() const { return kv_heads * head_dim; }       // 1024
  uint32_t qkv_n() const { return q_n() + 2 * kv_n(); }       // 6144: q | k | v
  uint32_t gate_up_n() const { return 2 * intermediate; }     // 24576: gate || up interleaved-16
  uint32_t gqa() const { return q_heads / kv_heads; }         // 4

  Qwen3Linear linear(Qwen3LinearId id) const;
  Qwen3Linear lm_head(WeightKind kind) const;
  std::vector<Qwen3LinearId> layer_linears() const;           // {Qkv, OProj, GateUp, Down}
  static std::string layer_prefix(uint32_t l);                // "model.layers.<l>."

  // fp32 [max_len][2][head_dim / 2] (cos then sin, bf16 values).
  size_t rope_table_bytes(uint32_t max_len) const { return size_t(max_len) * 2 * (head_dim / 2) * 4; }

  // Per-layer fp32 norm block: input_layernorm [hidden] | post_attention_layernorm [hidden] |
  // q_norm [head_dim] | k_norm [head_dim]. Offsets in floats.
  uint32_t norm_off_input() const { return 0; }
  uint32_t norm_off_post_attn() const { return hidden; }
  uint32_t norm_off_q() const { return 2 * hidden; }
  uint32_t norm_off_k() const { return 2 * hidden + head_dim; }
  uint32_t norm_floats() const { return 2 * hidden + 2 * head_dim; }
};

const Qwen3Desc& qwen3_8b();
Qwen3Desc qwen3_desc(const common::json::Value& config, WeightKind lm_head_kind = WeightKind::Bf16);
void check_qwen3_config(const Qwen3Desc& d, const common::json::Value& config);
bool is_qwen3_model_type(const std::string& model_type);   // "qwen3"

}  // namespace model
