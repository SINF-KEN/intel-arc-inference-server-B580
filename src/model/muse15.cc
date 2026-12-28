#include "model/muse15.h"

#include <cmath>
#include <stdexcept>

#include "common/json_reflect.h"

namespace model {
namespace {

Muse15Desc make_muse15() {
  Muse15Desc d;
  d.name = "muse-glimmer-1.5";
  d.architecture = "MuseGlimmerForConditionalGeneration";
  d.model_type = "muse_glimmer";
  d.layers = 52;
  d.hidden = 6656;
  d.q_heads = 32;
  d.kv_heads = 2;
  d.head_dim = 128;
  d.inter = 19968;
  d.vocab = 202048;
  d.window = 2048;
  d.global_every = 4;
  d.group = 256;
  d.kv_group = 32;
  d.trained_max_len = 1048576;
  d.bos = 200000;
  d.eos = {200001, 200008};
  d.rope_theta = 500000.0;
  d.rms_eps = 1e-5;
  d.post_eps = 1e-8;
  d.qk_scale = 3.87;
  d.output_multiplier = 0.19611613513818404;
  d.softcap = 20.0;
  return d;
}

[[noreturn]] void bad(const Muse15Desc& d, const std::string& what) {
  throw std::runtime_error("config.json: " + what + " - " + d.name + " (model/muse15.h) is not written for it");
}

// config.json's keys held to the descriptor by common::json::expect: a member without an initializer is required, the
// rest may be absent (their initializer is the class default the engine is written for).
struct RopeKeys {
  std::string rope_type = "default";
  double rope_theta;
};
struct TextKeys {
  std::string model_type;
  uint32_t num_hidden_layers, hidden_size, num_attention_heads, num_key_value_heads, head_dim, intermediate_size,
      vocab_size, sliding_window, max_position_embeddings, bos_token_id, eos_token_id;
  double rms_norm_eps, post_norm_eps, qk_scale_factor, output_multiplier, final_logit_softcapping;
  RopeKeys rope_parameters;
  bool tie_word_embeddings = false, attention_bias = false;
  std::string hidden_activation = "silu";
};
struct QuantKeys {
  std::string quant_method, format;
  uint32_t bits, group_size;
};
struct MuseKeys {
  std::string model_type;
  TextKeys text_config;
  QuantKeys quantization_config;
};

const common::json::Value& need(const Muse15Desc& d, const common::json::Value& o, const char* key) {
  const common::json::Value* v = o.find(key);
  if (!v) bad(d, std::string("'") + key + "' is missing");
  return *v;
}

// layer_types and layer_rope_theta: `layers` entries each, the real pattern's prefix (global, NoPE, exactly at
// l % 4 == 3; theta 0 there and rope_theta elsewhere).
void check_pattern(const Muse15Desc& d, const common::json::Value& t, uint32_t layers) {
  const common::json::Value& lt = need(d, t, "layer_types");
  const common::json::Value& th = need(d, t, "layer_rope_theta");
  if (!lt.is_array() || lt.arr().size() != layers || !th.is_array() || th.arr().size() != layers)
    bad(d, "'layer_types' or 'layer_rope_theta' is not a list of num_hidden_layers (" + std::to_string(layers) +
               ") entries");
  for (uint32_t l = 0; l < layers; ++l) {
    const common::json::Value& v = lt.arr()[l];
    const char* want = d.is_sliding(l) ? "sliding_attention" : "full_attention";
    if (!v.is_string() || v.str() != want)
      bad(d, "'layer_types'[" + std::to_string(l) + "] is " + common::json::show(v) +
                 ", the real pattern (global at 3, 7, ..., 51) has '" + want + "'");
    const common::json::Value& r = th.arr()[l];
    const double theta = d.is_sliding(l) ? d.rope_theta : 0.0;
    if (!r.is_number() || r.num() != theta)
      bad(d, "'layer_rope_theta'[" + std::to_string(l) + "] is " + common::json::show(r) + ", the real pattern has " +
                 std::to_string(theta) + " (RoPE on the sliding layers, NoPE on the global ones)");
  }
}

}  // namespace

MuseLinear Muse15Desc::linear(MuseLinearId id) const {
  switch (id) {
    case MuseLinearId::QkvG:
      return {id, hidden, qkvg_n(),
              {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.gate_proj"}};
    case MuseLinearId::OProj:
      return {id, q_n(), hidden, {"self_attn.o_proj"}};
    case MuseLinearId::GateUp:
      return {id, hidden, 2 * inter, {"mlp.gate_proj", "mlp.up_proj"}};
    case MuseLinearId::Down:
      return {id, inter, hidden, {"mlp.down_proj"}};
    case MuseLinearId::LmHead:
      return {id, hidden, vocab, {"lm_head"}};
    case MuseLinearId::kCount:
      break;
  }
  throw std::out_of_range("Muse15Desc::linear: no row for ordinal " + std::to_string(static_cast<int>(id)));
}

std::vector<MuseLinearId> Muse15Desc::layer_linears() const {
  return {MuseLinearId::QkvG, MuseLinearId::OProj, MuseLinearId::GateUp, MuseLinearId::Down};
}

std::string Muse15Desc::layer_prefix(uint32_t l) { return "model.language_model.layers." + std::to_string(l) + "."; }

size_t Muse15Desc::text_weight_bytes() const {
  size_t per_layer = 0;
  for (MuseLinearId id : layer_linears()) {
    const MuseLinear w = linear(id);
    per_layer += fq4_bytes(w.K, w.N);
  }
  return per_layer * layers + 2 * fq4_bytes(hidden, vocab);   // + the embedding and lm_head, [vocab][hidden] each
}

const Muse15Desc& muse15() {
  static const Muse15Desc d = make_muse15();
  return d;
}

bool is_muse15_model_type(const std::string& t) { return t == "muse_glimmer"; }

void check_muse15_config(const Muse15Desc& d, const common::json::Value& c) {
  if (!c.is_object()) bad(d, "not a JSON object");
  common::json::expect(
      c,
      MuseKeys{.model_type = d.model_type,
               .text_config = {.model_type = "muse_glimmer_text", .num_hidden_layers = d.layers,
                               .hidden_size = d.hidden, .num_attention_heads = d.q_heads,
                               .num_key_value_heads = d.kv_heads, .head_dim = d.head_dim, .intermediate_size = d.inter,
                               .vocab_size = d.vocab, .sliding_window = d.window,
                               .max_position_embeddings = d.trained_max_len, .bos_token_id = d.bos,
                               .eos_token_id = d.eos[0], .rms_norm_eps = d.rms_eps, .post_norm_eps = d.post_eps,
                               .qk_scale_factor = d.qk_scale, .output_multiplier = d.output_multiplier,
                               .final_logit_softcapping = d.softcap, .rope_parameters = {.rope_theta = d.rope_theta}},
               .quantization_config = {.quant_method = "fractional_q4", .format = "packed", .bits = 4,
                                       .group_size = d.group}},
      [&](const std::string& what) { bad(d, what); });
  const common::json::Value* archs = c.find("architectures");
  if (!archs || !archs->is_array() || archs->arr().empty() || !archs->arr()[0].is_string() ||
      archs->arr()[0].str() != d.architecture)
    bad(d, "architectures[0] is not '" + d.architecture + "'");
  check_pattern(d, c.at("text_config"), d.layers);
}

void check_muse15_qat_spec(const Muse15Desc& d, const common::json::Value& s) {
  auto fail = [&](const std::string& what) {
    throw std::runtime_error("qat_quantization_spec.json: " + what + " - " + d.name + " (model/muse15.h) is not "
                             "written for it");
  };
  if (!s.is_object()) fail("not a JSON object");
  struct Weights {
    std::string format;
    uint32_t bits, group_size;
  };
  struct Acts {
    std::string format, granularity, symmetry;
  };
  struct Kv {
    std::string format;
    uint32_t bits, group_size;
  };
  struct Spec {
    Weights weights;
    Acts activations;
    Kv kv_cache;
  };
  common::json::expect(s,
                       Spec{.weights = {.format = "fractional_q4", .bits = 4, .group_size = d.group},
                            .activations = {.format = "int8", .granularity = "dynamic_per_token",
                                            .symmetry = "symmetric"},
                            .kv_cache = {.format = "fractional_q4", .bits = 4, .group_size = d.kv_group}},
                       fail);
  // the release's layer_scope is a sentence: "global_nope_only (13 layers: 3,7,11,...,51; ...)"
  const common::json::Value* scope = s.at("kv_cache").find("layer_scope");
  if (!scope || !scope->is_string() || !scope->str().starts_with("global_nope_only"))
    fail("'kv_cache.layer_scope' is not 'global_nope_only ...' (4-bit K/V on the global layers only)");
  const common::json::Value* li = s.at("kv_cache").find("layer_indices");
  if (!li || !li->is_array()) fail("'kv_cache.layer_indices' is missing or not a list");
  std::vector<uint32_t> want;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (!d.is_sliding(l)) want.push_back(l);
  bool same = li->arr().size() == want.size();
  for (size_t i = 0; same && i < want.size(); ++i)
    same = li->arr()[i].is_number() && li->arr()[i].num() == double(want[i]);
  if (!same) fail("'kv_cache.layer_indices' is not the global layers (3, 7, ..., 51 of the 52)");
}

Muse15Desc muse15_desc(const common::json::Value& config) {
  Muse15Desc d = muse15();
  if (!config.is_object()) bad(d, "not a JSON object");
  const common::json::Value& t = need(d, config, "text_config");
  const common::json::Value& n = need(d, t, "num_hidden_layers");
  if (!n.is_number() || n.num() < 1 || n.num() > d.layers || n.num() != std::floor(n.num()))
    bad(d, "'num_hidden_layers' is " + common::json::show(n) + ": a Muse Glimmer 1.5 checkpoint has 1.." +
               std::to_string(d.layers) + " layers (the real 52, or a synthetic prefix)");
  d.layers = uint32_t(n.num());
  check_muse15_config(d, config);
  return d;
}

}  // namespace model
