#include "model/qwen3.h"

#include <cmath>
#include <stdexcept>

namespace model {
namespace {

uint32_t req_u32(const common::json::Value& c, const char* key) {
  const common::json::Value* v = c.find(key);
  if (!v || !v->is_number())
    throw std::runtime_error(std::string("qwen3 config.json: missing numeric '") + key + "'");
  const double d = v->num();
  if (d < 0 || d != std::floor(d) || d > double(UINT32_MAX))
    throw std::runtime_error(std::string("qwen3 config.json: '") + key + "' is not a uint32");
  return uint32_t(d);
}

void expect_u32(const common::json::Value& c, const char* key, uint32_t want) {
  const uint32_t got = req_u32(c, key);
  if (got != want)
    throw std::runtime_error(std::string("qwen3 config.json: '") + key + "' is " + std::to_string(got) +
                             ", expected " + std::to_string(want));
}

void expect_num(const common::json::Value& c, const char* key, double want, double tol) {
  const common::json::Value* v = c.find(key);
  if (!v || !v->is_number())
    throw std::runtime_error(std::string("qwen3 config.json: missing numeric '") + key + "'");
  const double got = v->num();
  if (std::fabs(got - want) > tol)
    throw std::runtime_error(std::string("qwen3 config.json: '") + key + "' is " + std::to_string(got) +
                             ", expected " + std::to_string(want));
}

void expect_bool_or_absent(const common::json::Value& c, const char* key, bool want) {
  const common::json::Value* v = c.find(key);
  if (!v) return;
  if (!v->is_bool() || v->boolean() != want)
    throw std::runtime_error(std::string("qwen3 config.json: '") + key + "' must be " + (want ? "true" : "false"));
}

void expect_str(const common::json::Value& c, const char* key, const char* want) {
  const common::json::Value* v = c.find(key);
  if (!v || !v->is_string() || v->str() != want)
    throw std::runtime_error(std::string("qwen3 config.json: '") + key + "' must be '" + want + "'");
}

Qwen3Desc make_qwen3_8b() {
  Qwen3Desc d;
  d.name = "qwen3-8b";
  d.architecture = "Qwen3ForCausalLM";
  d.model_type = "qwen3";
  d.layers = 36;
  d.hidden = 4096;
  d.intermediate = 12288;
  d.q_heads = 32;
  d.kv_heads = 8;
  d.head_dim = 128;
  d.vocab = 151936;
  d.vocab_used = 151936;
  d.trained_max_len = 40960;
  d.eos = {151645, 151643};
  d.rope_theta = 1000000.0;
  d.rms_eps = 1e-6f;
  d.lm_head_kind = WeightKind::Bf16;
  d.qkv_s = 2;
  d.oproj_s = 4;
  d.gate_up_s = 2;
  d.down_s = 8;
  return d;
}

}  // namespace

const Qwen3Desc& qwen3_8b() {
  static const Qwen3Desc k = make_qwen3_8b();
  return k;
}

std::string Qwen3Desc::layer_prefix(uint32_t l) { return "model.layers." + std::to_string(l) + "."; }

std::vector<Qwen3LinearId> Qwen3Desc::layer_linears() const {
  return {Qwen3LinearId::Qkv, Qwen3LinearId::OProj, Qwen3LinearId::GateUp, Qwen3LinearId::Down};
}

Qwen3Linear Qwen3Desc::linear(Qwen3LinearId id) const {
  switch (id) {
    case Qwen3LinearId::Qkv:
      return {id,
              {hidden, qkv_n(), qkv_s, 1},
              WeightKind::Int4,
              Fuse::Concat,
              {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}};
    case Qwen3LinearId::OProj:
      return {id, {q_n(), hidden, oproj_s, 1}, WeightKind::Int4, Fuse::Single, {"self_attn.o_proj"}};
    case Qwen3LinearId::GateUp:
      return {id,
              {hidden, gate_up_n(), gate_up_s, 1},
              WeightKind::Int4,
              Fuse::Interleave16,
              {"mlp.gate_proj", "mlp.up_proj"}};
    case Qwen3LinearId::Down:
      return {id, {intermediate, hidden, down_s, 1}, WeightKind::Int4, Fuse::Single, {"mlp.down_proj"}};
    case Qwen3LinearId::LmHead:
      return lm_head(lm_head_kind);
    case Qwen3LinearId::kCount:
      break;
  }
  throw std::out_of_range("Qwen3Desc::linear: invalid Qwen3LinearId");
}

Qwen3Linear Qwen3Desc::lm_head(WeightKind kind) const {
  if (kind != WeightKind::Bf16 && kind != WeightKind::Int4 && kind != WeightKind::Int8)
    throw std::invalid_argument("Qwen3Desc::lm_head: unsupported WeightKind");
  return {Qwen3LinearId::LmHead, {hidden, vocab, 1, kind == WeightKind::Int4 ? 1u : 0u}, kind, Fuse::Single, {"lm_head"}};
}

bool is_qwen3_model_type(const std::string& model_type) { return model_type == "qwen3"; }

void check_qwen3_config(const Qwen3Desc& d, const common::json::Value& config) {
  expect_str(config, "model_type", "qwen3");
  if (const common::json::Value* arch = config.find("architectures"); arch && arch->is_array() && !arch->arr().empty()) {
    const auto& a0 = arch->arr()[0];
    if (!a0.is_string() || a0.str() != "Qwen3ForCausalLM")
      throw std::runtime_error("qwen3 config.json: architectures[0] must be 'Qwen3ForCausalLM'");
  }
  expect_u32(config, "num_hidden_layers", d.layers);
  expect_u32(config, "hidden_size", d.hidden);
  expect_u32(config, "intermediate_size", d.intermediate);
  expect_u32(config, "num_attention_heads", d.q_heads);
  expect_u32(config, "num_key_value_heads", d.kv_heads);
  expect_u32(config, "head_dim", d.head_dim);
  expect_u32(config, "vocab_size", d.vocab);
  expect_str(config, "hidden_act", "silu");
  expect_num(config, "rms_norm_eps", double(d.rms_eps), 1e-8);
  expect_num(config, "rope_theta", d.rope_theta, 1e-3);
  expect_bool_or_absent(config, "attention_bias", false);
  expect_bool_or_absent(config, "tie_word_embeddings", false);
  expect_bool_or_absent(config, "use_sliding_window", false);
  if (const common::json::Value* rs = config.find("rope_scaling"); rs && !rs->is_null())
    throw std::runtime_error("qwen3 config.json: rope_scaling is not supported");
}

Qwen3Desc qwen3_desc(const common::json::Value& config, WeightKind lm_head_kind) {
  Qwen3Desc d = qwen3_8b();
  d.layers = req_u32(config, "num_hidden_layers");
  if (d.layers == 0 || d.layers > qwen3_8b().layers)
    throw std::runtime_error("qwen3 config.json: num_hidden_layers " + std::to_string(d.layers) +
                             " outside 1.." + std::to_string(qwen3_8b().layers));
  if (const common::json::Value* mpe = config.find("max_position_embeddings"); mpe && mpe->is_number()) {
    const uint32_t v = req_u32(config, "max_position_embeddings");
    if (v > 0) d.trained_max_len = v;
  }
  d.lm_head_kind = lm_head_kind;
  check_qwen3_config(d, config);
  return d;
}

}  // namespace model
