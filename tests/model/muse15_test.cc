// model::Muse15Desc against the release's own facts. Host only. argv[1] = tests/model/muse15/ (config.json and
// qat_quantization_spec.json of meta-models/Muse-Glimmer-1.5-30B-INT4, and prefix4.json: that config cut to its first
// 4 layers, the form of a synthetic checkpoint).
#include <cstdio>
#include <fstream>
#include <sstream>
#include <stdexcept>
#include <string>

#include "check.h"
#include "common/json.h"
#include "model/muse15.h"

namespace {

using model::Muse15Desc;
using model::MuseLinearId;

std::string slurp(const std::string& p) {
  std::ifstream f(p);
  CHECK(f.good());
  std::stringstream s;
  s << f.rdbuf();
  return s.str();
}

std::string replaced(const std::string& cfg, const std::string& from, const std::string& to) {
  const size_t at = cfg.find(from);
  if (at == std::string::npos) {
    std::fprintf(stderr, "fixture has no '%s'\n", from.c_str());
    std::exit(1);
  }
  std::string bad = cfg;
  bad.replace(at, from.size(), to);
  return bad;
}

// `fn(json)` must throw a runtime_error whose message names `key`.
template <class F>
void refused_by(const std::string& text, const char* key, F fn) {
  bool threw = false;
  try {
    fn(common::json::parse(text));
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find(key) != std::string::npos;
    if (!threw) std::fprintf(stderr, "refusal of %s named something else: %s\n", key, e.what());
  }
  if (!threw) std::fprintf(stderr, "not refused: %s\n", key);
  CHECK(threw);
}
void refused(const std::string& cfg, const std::string& from, const std::string& to, const char* key) {
  refused_by(replaced(cfg, from, to), key, [](const common::json::Value& c) { model::muse15_desc(c); });
}
void spec_refused(const std::string& spec, const std::string& from, const std::string& to, const char* key) {
  refused_by(replaced(spec, from, to), key,
             [](const common::json::Value& s) { model::check_muse15_qat_spec(model::muse15(), s); });
}

}  // namespace

int main(int argc, char** argv) {
  CHECK(argc > 1);
  const std::string dir = argv[1];
  const Muse15Desc& d = model::muse15();

  // --- the model ---------------------------------------------------------------
  CHECK(d.model_type == "muse_glimmer" && d.architecture == "MuseGlimmerForConditionalGeneration");
  CHECK(model::is_muse15_model_type("muse_glimmer") && !model::is_muse15_model_type("muse_glimmer_text"));
  CHECK_EQ(d.layers, 52u);
  CHECK_EQ(d.hidden, 6656u);
  CHECK(d.q_heads == 32 && d.kv_heads == 2 && d.head_dim == 128);
  CHECK_EQ(d.gqa(), 16u);
  CHECK_EQ(d.q_n(), 4096u);
  CHECK_EQ(d.kv_n(), 256u);
  CHECK_EQ(d.qkvg_n(), 8704u);
  CHECK(d.inter == 19968 && d.vocab == 202048 && d.window == 2048);
  CHECK(d.bos == 200000 && d.eos.size() == 2 && d.eos[0] == 200001 && d.eos[1] == 200008);

  // the pattern: global (NoPE) at 3, 7, ..., 51 - 13 of the 52
  uint32_t globals = 0;
  for (uint32_t l = 0; l < d.layers; ++l) globals += !d.is_sliding(l);
  CHECK_EQ(globals, 13u);
  CHECK(!d.is_sliding(3) && !d.is_sliding(51) && d.is_sliding(0) && d.is_sliding(50));
  CHECK(d.global_before(4) == 1 && d.sliding_before(4) == 3 && d.global_before(52) == 13);

  // the linears: K, N and the checkpoint parts in row order
  const model::MuseLinear qkvg = d.linear(MuseLinearId::QkvG);
  CHECK(qkvg.K == 6656 && qkvg.N == 8704 && qkvg.parts.size() == 4 && qkvg.parts[3] == "self_attn.gate_proj");
  const model::MuseLinear gu = d.linear(MuseLinearId::GateUp);
  CHECK(gu.K == 6656 && gu.N == 39936 && gu.parts[0] == "mlp.gate_proj" && gu.parts[1] == "mlp.up_proj");
  CHECK(d.linear(MuseLinearId::OProj).K == 4096 && d.linear(MuseLinearId::OProj).N == 6656);
  CHECK(d.linear(MuseLinearId::Down).K == 19968 && d.linear(MuseLinearId::Down).N == 6656);
  CHECK(d.linear(MuseLinearId::LmHead).N == 202048);
  bool threw = false;
  try {
    d.linear(MuseLinearId::kCount);
  } catch (const std::out_of_range&) {
    threw = true;
  }
  CHECK(threw);
  CHECK(Muse15Desc::layer_prefix(7) == "model.language_model.layers.7.");

  // bytes: the shard headers' packed text tensors (codes + scales + offsets) sum to this
  CHECK_EQ(d.fq4_bytes(256, 1), 132u);
  CHECK_EQ(d.text_weight_bytes(), size_t(14361904128ull));
  CHECK_EQ(d.sliding_kv_bytes(), 1024u);
  CHECK_EQ(d.global_kv_bytes(), 320u);

  // --- config.json -------------------------------------------------------------
  const std::string cfg = slurp(dir + "/config.json");
  const Muse15Desc r = model::muse15_desc(common::json::parse(cfg));
  CHECK_EQ(r.layers, 52u);
  const Muse15Desc p = model::muse15_desc(common::json::parse(slurp(dir + "/prefix4.json")));
  CHECK_EQ(p.layers, 4u);
  CHECK_EQ(p.global_before(p.layers), 1u);

  refused(cfg, "\"MuseGlimmerForConditionalGeneration\"", "\"MuseGlimmerForCausalLM\"", "architectures");
  refused(cfg, "\"model_type\": \"muse_glimmer\"", "\"model_type\": \"muse\"", "model_type");
  refused(cfg, "\"num_hidden_layers\": 52", "\"num_hidden_layers\": 53", "num_hidden_layers");
  refused(cfg, "\"num_hidden_layers\": 52", "\"num_hidden_layers\": 8", "layer_types");   // 52 entries for 8 layers
  refused(cfg, "\"hidden_size\": 6656", "\"hidden_size\": 6144", "hidden_size");
  refused(cfg, "\"num_key_value_heads\": 2", "\"num_key_value_heads\": 4", "num_key_value_heads");
  refused(cfg, "\"sliding_window\": 2048", "\"sliding_window\": 4096", "sliding_window");
  refused(cfg, "\"qk_scale_factor\": 3.87", "\"qk_scale_factor\": 1.0", "qk_scale_factor");
  refused(cfg, "\"post_norm_eps\": 1e-08", "\"post_norm_eps\": 1e-06", "post_norm_eps");
  refused(cfg, "\"final_logit_softcapping\": 20.0", "\"final_logit_softcapping\": 30.0", "final_logit_softcapping");
  refused(cfg, "\"rope_type\": \"default\"", "\"rope_type\": \"yarn\"", "rope_type");
  refused(cfg, "\"tie_word_embeddings\": false", "\"tie_word_embeddings\": true", "tie_word_embeddings");
  refused(cfg, "\"hidden_activation\": \"silu\"", "\"hidden_activation\": \"gelu\"", "hidden_activation");
  refused(cfg, "\"full_attention\"", "\"sliding_attention\"", "'layer_types'[3]");
  refused(cfg, "      0,\n", "      10000.0,\n", "'layer_rope_theta'[3]");
  refused(cfg, "\"quant_method\": \"fractional_q4\"", "\"quant_method\": \"compressed-tensors\"", "quant_method");
  refused(cfg, "\"group_size\": 256", "\"group_size\": 128", "group_size");

  // --- qat_quantization_spec.json -------------------------------------------------
  const std::string spec = slurp(dir + "/qat_quantization_spec.json");
  model::check_muse15_qat_spec(d, common::json::parse(spec));
  spec_refused(spec, "\"granularity\": \"dynamic_per_token\"", "\"granularity\": \"per_tensor\"", "granularity");
  spec_refused(spec, "\"group_size\": 32", "\"group_size\": 64", "group_size");
  spec_refused(spec, "\"layer_scope\": \"global_nope_only", "\"layer_scope\": \"all", "layer_scope");
  spec_refused(spec, "\"layer_indices\": [\n      3,", "\"layer_indices\": [\n      2,", "layer_indices");

  std::printf("muse15_test OK\n");
  return 0;
}
