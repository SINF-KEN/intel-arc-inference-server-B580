// model::Qwen4ExpDesc against the checkpoint's own facts.
// Host only, no argument.
//
// The original's config.json is NOT vendored (fallback): the checkpoint's licence is
// `qwen-community-1.0` (its card's front matter), whose text this repository has not read, so the test
// builds the same JSON in code - every structural key of Qwen/Qwen3.8-Flash-Next's config.json with its
// value, and make_synth.py's 4-layer synthetic (layers 4, ngram_vocab_size_base 1000, a
// quantization_config) the same way.
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "model/qwen4exp.h"

namespace {

using model::Q4Form;
using model::Q4Forms;
using model::Q4LinearId;
using model::Q4Placement;
using model::Qwen4ExpDesc;

// The original's config.json (its keys and values; vision_config elided - the engine
// skips the tower and holds none of it), at `layers` layers of the real pattern.
std::string real_config(uint32_t layers = 48, uint32_t base = 20000000, const std::string& quant = "") {
  std::string lt;
  for (uint32_t l = 0; l < layers; ++l)
    lt += std::string(l ? ", " : "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
  return std::string(R"({"architectures": ["Qwen4ExpForConditionalGeneration"], "image_token_id": 248056,)") +
         R"( "language_model_only": false, "model_type": "qwen4_exp", "text_config": {"attention_bias": false,)" +
         R"( "attention_dropout": 0.0, "bos_token_id": 248044, "dtype": "bfloat16", "eos_token_id": 248044,)" +
         R"( "full_attention_interval": 4, "hc_count": 4, "hc_lowrank": 320, "head_dim": 256, "heads_per_ngram": 8,)" +
         R"( "hidden_act": "silu", "hidden_size": 2560, "indexer_budget": 2048, "indexer_compress_ratio": 4,)" +
         R"( "indexer_head_dim": 128, "indexer_kv_heads": 1, "indexer_n_heads": 4, "initializer_range": 0.02,)" +
         " \"layer_types\": [" + lt + "]," +
         R"( "linear_conv_kernel_dim": 4, "linear_key_head_dim": 128, "linear_num_key_heads": 16,)" +
         R"( "linear_num_value_heads": 48, "linear_value_head_dim": 128, "make_ngram_vocab_size_divisible_by": 128,)" +
         R"( "mamba_ssm_dtype": "float32", "max_position_embeddings": 262144, "model_type": "qwen4_exp_text",)" +
         R"( "moe_intermediate_size": 640, "mtp": {"hybrid": true, "layer_types": ["full_attention"],)" +
         R"( "mtp_use_hidden_state_from_layer": null, "num_hidden_layers": 1, "rope_theta": 10000000},)" +
         R"( "mtp_num_hidden_layers": 1, "mtp_use_dedicated_embeddings": false, "ngram_size": 3,)" +
         " \"ngram_vocab_size_base\": " + std::to_string(base) + "," +
         R"( "num_attention_heads": 24, "num_experts": 512, "num_experts_per_tok": 10,)" +
         " \"num_hidden_layers\": " + std::to_string(layers) + "," +
         R"( "num_key_value_heads": 2, "output_gate_type": "sigmoid", "output_router_logits": false,)" +
         R"( "pad_token_id": null, "partial_rotary_factor": 0.25, "ple_conv_kernel_size": 4, "ple_embed_dim": 2560,)" +
         R"( "ple_layer_ids": [2], "rms_norm_eps": 1e-06, "rope_parameters": {"mrope_interleaved": true,)" +
         R"( "mrope_section": [11, 11, 10], "partial_rotary_factor": 0.25, "rope_theta": 10000000,)" +
         R"( "rope_type": "default"}, "router_aux_loss_coef": 0.001, "shared_expert_intermediate_size": 640,)" +
         R"( "split_ngram_parts": 128, "tie_word_embeddings": false, "use_cache": true, "vocab_size": 248320},)" +
         R"( "tie_word_embeddings": false, "transformers_version": "5.8.0.dev0", "video_token_id": 248057,)" +
         R"( "vision_end_token_id": 248054, "vision_start_token_id": 248053)" + quant + "}";
}
// make_synth.py --layers 4 --form ours's config: the same keys at 4 layers and the reduced PLE base.
std::string synth4_config() {
  return real_config(4, 1000,
                     R"(, "quantization_config": {"quant_method": "auto-round", "packing_format": "auto_round:auto_gptq",)"
                     R"( "bits": 4, "group_size": 64, "sym": true, "data_type": "int", "iters": 0,)"
                     R"( "block_name_to_quantize": "model.language_model.layers", "autoround_version": "0.17.0",)"
                     R"( "extra_config": {".*mlp\\.gate.*": {"bits": 16, "data_type": "float"}}})");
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

// `fn(config)` must throw a runtime_error whose message names `key`.
template <class F>
void refused_by(const std::string& cfg, const char* key, F fn) {
  bool threw = false;
  try {
    fn(common::json::parse(cfg));
  } catch (const std::runtime_error& e) {
    threw = std::string(e.what()).find(key) != std::string::npos;
    if (!threw) std::fprintf(stderr, "refusal of %s named something else: %s\n", key, e.what());
  }
  if (!threw) std::fprintf(stderr, "not refused: %s\n", key);
  CHECK(threw);
}
void refused(const std::string& cfg, const std::string& from, const std::string& to, const char* key) {
  refused_by(replaced(cfg, from, to), key,
             [](const common::json::Value& c) { model::check_qwen4exp_config(model::qwen4exp(), c); });
}

// tools/testdata/<name>.config.json: the shape configs transformers' Qwen4Config / Qwen4MoeConfig wrote.
constexpr char kQ4dConfig[] = {
#embed "../../tools/testdata/q4d.config.json" suffix(, 0)
};
constexpr char kQ4mConfig[] = {
#embed "../../tools/testdata/q4m.config.json" suffix(, 0)
};

template <class F>
bool throws_invalid(F f) {
  try {
    f();
  } catch (const std::invalid_argument&) {
    return true;
  }
  return false;
}

}  // namespace

int main() {
  const Qwen4ExpDesc& d = model::qwen4exp();
  // --- the published model's numbers and the derived widths -------------------------------------------
  CHECK_EQ(d.layers, 48u);
  CHECK_EQ(d.hidden, 2560u);
  CHECK_EQ(d.hc_n(), 10240u);
  CHECK_EQ(d.hc_down_n(), 324u);
  CHECK_EQ(d.hc_down_rows(), 336u);
  CHECK_EQ(d.conv_rows(), 10240u);
  CHECK_EQ(d.qkvz_n(), 16384u);
  CHECK_EQ(d.ab_n(), 96u);
  CHECK_EQ(d.q_n(), 6144u);
  CHECK_EQ(d.kv_n(), 512u);
  CHECK_EQ(d.qkvg_n(), 13312u);
  CHECK_EQ(d.idx_n(), 640u);
  CHECK_EQ(d.gqa(), 12u);
  CHECK_EQ(d.block_topk(), 512u);
  CHECK_EQ(d.max_visible(), 2051u);
  CHECK_EQ(d.router_n(), 528u);
  CHECK_EQ(d.ple_e(), 2560u);
  CHECK_EQ(d.ple_kv_n(), 12800u);
  CHECK_EQ(d.ple_ring(), 9u);
  CHECK_EQ(d.vocab, 248320u);
  CHECK_EQ(d.vocab_used, 248077u);
  CHECK_EQ(d.ple_layer, 1u);
  CHECK(!d.is_qsa(d.ple_layer));
  CHECK_EQ(d.ple_base, uint64_t(20000000));
  CHECK_EQ(d.ple_seed, uint64_t(1234));
  CHECK(d.eos.size() == 2 && d.eos[0] == 248046u && d.eos[1] == 248044u);
  CHECK_EQ(d.rope_table_bytes(1), size_t(256));
  CHECK_EQ(Qwen4ExpDesc::layer_prefix(7), std::string("model.language_model.layers.7."));
  for (uint32_t l = 0; l < 48; ++l) CHECK(d.is_qsa(l) == (l == 3 || (l > 3 && (l - 3) % 4 == 0)));
  CHECK_EQ(d.qsa_before(48), 12u);
  CHECK_EQ(d.gdn_before(48), 36u);
  CHECK_EQ(d.qsa_before(4), 1u);
  CHECK_EQ(d.gdn_before(3), 3u);

  // --- the linear table: the model's (int4 dense) and the MTP head's layer (bf16 dense, loader::q4_mtp_desc) ---
  {
    const model::Q4Linear qkvz = d.linear(Q4LinearId::GdnQkvz);
    CHECK(qkvz.shape.K == 2560 && qkvz.shape.N == 16384 && qkvz.shape.S == 1 && qkvz.kind == model::WeightKind::Int4);
    CHECK(qkvz.parts.size() == 2 && qkvz.parts[0] == "linear_attn.in_proj_qkv" && qkvz.parts[1] == "linear_attn.in_proj_z");
    const model::Q4Linear qkvg = d.linear(Q4LinearId::QsaQkvg);
    CHECK(qkvg.shape.N == 13312 && qkvg.parts.size() == 3 && qkvg.parts[0] == "self_attn.q_proj");
    CHECK(d.linear(Q4LinearId::GdnOut).shape.K == 6144 && d.linear(Q4LinearId::QsaO).shape.K == 6144);
    CHECK(d.linear(Q4LinearId::GdnAb).shape.N == 128 && d.linear(Q4LinearId::GdnAb).kind == model::WeightKind::Bf16);
    CHECK(d.linear(Q4LinearId::QsaIdx).shape.N == 640 && d.linear(Q4LinearId::QsaIdx).kind == model::WeightKind::Bf16);
    CHECK(d.linear(Q4LinearId::Router).shape.N == 528 && d.linear(Q4LinearId::Router).parts[1] == "mlp.shared_expert_gate");
    CHECK(d.linear(Q4LinearId::PleKv).shape.K == 2560 && d.linear(Q4LinearId::PleKv).shape.N == 12800);
    CHECK(d.linear(Q4LinearId::LmHead).shape.N == 248320);
    Qwen4ExpDesc head = d;
    head.forms.dense = head.forms.shared = Q4Form::Bf16;
    CHECK(head.linear(Q4LinearId::QsaQkvg).kind == model::WeightKind::Bf16);
    CHECK(head.linear(Q4LinearId::QsaO).kind == model::WeightKind::Bf16 && head.linear(Q4LinearId::QsaO).shape.S == 1);
    bool threw = false;
    try {
      d.linear(Q4LinearId::kCount);
    } catch (const std::out_of_range&) {
      threw = true;
    }
    CHECK(threw);
  }

  // --- the real config passes, and every structural key is held, the refusal naming it ---------------
  const std::string real = real_config();
  model::check_qwen4exp_config(d, common::json::parse(real));
  refused(real, "\"num_experts\": 512", "\"num_experts\": 256", "num_experts");
  refused(real, "\"num_experts_per_tok\": 10", "\"num_experts_per_tok\": 8", "num_experts_per_tok");
  refused(real, "\"moe_intermediate_size\": 640", "\"norm_topk_prob\": false, \"moe_intermediate_size\": 640",
          "norm_topk_prob");
  refused(real, "\"output_gate_type\": \"sigmoid\"", "\"output_gate_type\": \"silu\"", "output_gate_type");
  refused(real, "\"output_gate_type\": \"sigmoid\"", "\"output_gate_type\": \"gelu\"", "output_gate_type");
  refused(real, "\"hc_count\": 4", "\"hc_count\": 2", "hc_count");
  refused(real, "\"indexer_budget\": 2048", "\"indexer_budget\": 1024", "indexer_budget");
  refused(real, "\"indexer_kv_heads\": 1", "\"indexer_kv_heads\": 2", "indexer_kv_heads");
  refused(real, "\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [3]", "ple_layer_ids");
  refused(real, "\"linear_attention\", \"full_attention\"", "\"linear_attention\", \"linear_attention\"", "layer_types");
  refused(real, "\"partial_rotary_factor\": 0.25, \"ple_conv", "\"partial_rotary_factor\": 0.5, \"ple_conv",
          "partial_rotary_factor");
  refused(real, "\"rope_theta\": 10000000, \"rope_type\"", "\"rope_theta\": 1000000, \"rope_type\"", "rope_theta");
  refused(real, "\"split_ngram_parts\": 128, \"tie_word_embeddings\": false",
          "\"split_ngram_parts\": 128, \"tie_word_embeddings\": true", "tie_word_embeddings");
  refused(real, "\"transformers_version\"", "\"tie_word_embeddings\": true, \"transformers_version\"",
          "tie_word_embeddings");
  refused(real, "\"head_dim\": 256", "\"head_dim\": 128", "head_dim");
  refused(real, "\"num_hidden_layers\": 48", "\"num_hidden_layers\": 49", "num_hidden_layers");
  refused(real, "\"linear_num_value_heads\": 48", "\"linear_num_value_heads\": 32", "linear_num_value_heads");
  refused(real, "\"split_ngram_parts\"", "\"seed\": 99, \"split_ngram_parts\"", "seed");   // the descriptor's 1234

  // --- the descriptor from a config: layers and the PLE base read, the rest held -----------------------
  {
    const Qwen4ExpDesc s4 = model::qwen4exp_desc(common::json::parse(synth4_config()), Q4Forms{});
    CHECK_EQ(s4.layers, 4u);
    CHECK_EQ(s4.ple_base, uint64_t(1000));
    CHECK_EQ(s4.qsa_before(4), 1u);
    CHECK(s4.forms.dense == Q4Form::Int4);
    const Qwen4ExpDesc r = model::qwen4exp_desc(common::json::parse(real), Q4Forms{});
    CHECK(r.layers == 48 && r.ple_base == 20000000);
    // A seed in the config is read (and held by the check); a synthetic with N = 1 drops the PLE layer.
    const Qwen4ExpDesc sd = model::qwen4exp_desc(
        common::json::parse(replaced(synth4_config(), "\"split_ngram_parts\"", "\"seed\": 99, \"split_ngram_parts\"")),
        Q4Forms{});
    CHECK_EQ(sd.ple_seed, uint64_t(99));
    refused_by(real_config(1, 1000), "num_hidden_layers",
               [](const common::json::Value& c) { model::qwen4exp_desc(c, Q4Forms{}); });
    refused_by(replaced(real, "\"model_type\": \"qwen4_exp\"", "\"model_type\": \"qwen3_5_moe\""), "model_type",
               [](const common::json::Value& c) { model::qwen4exp_desc(c, Q4Forms{}); });
    // Every width read. An 8-head indexer: index_qk_proj 1152.
    const auto desc = [](const std::string& c) { return model::qwen4exp_desc(common::json::parse(c), Q4Forms{}); };
    const Qwen4ExpDesc h8 = desc(replaced(synth4_config(), "\"indexer_n_heads\": 4", "\"indexer_n_heads\": 8"));
    CHECK(h8.idx_heads == 8 && h8.idx_n() == 1152 && h8.linear(Q4LinearId::QsaIdx).shape.N == 1152 && h8.hidden == 2560);
    CHECK(h8.name == "qwen4_exp" && s4.name == d.name);
    // A qwen4_exp at hidden 2048, 16 / 2 heads, GDN 16 / 32, 256 x 512 top 8, PLE 16 x 128, 40 layers.
    std::string g2 = real_config(40, 1000);
    for (const auto& [from, to] : std::vector<std::pair<std::string, std::string>>{
             {"\"hidden_size\": 2560", "\"hidden_size\": 2048"}, {"\"num_attention_heads\": 24", "\"num_attention_heads\": 16"},
             {"\"linear_num_value_heads\": 48", "\"linear_num_value_heads\": 32"}, {"\"num_experts\": 512", "\"num_experts\": 256"},
             {"\"num_experts_per_tok\": 10", "\"num_experts_per_tok\": 8"},
             {"\"moe_intermediate_size\": 640", "\"moe_intermediate_size\": 512"},
             {"\"shared_expert_intermediate_size\": 640", "\"shared_expert_intermediate_size\": 512"},
             {"\"ple_embed_dim\": 2560", "\"ple_embed_dim\": 2048"}, {"\"indexer_n_heads\": 4", "\"indexer_n_heads\": 8"}})
      g2 = replaced(g2, from, to);
    const Qwen4ExpDesc s2 = desc(g2);
    CHECK(s2.layers == 40 && s2.hidden == 2048 && s2.hc_n() == 8192 && s2.q_heads == 16 && s2.gqa() == 8);
    CHECK(s2.gdn_v_heads == 32 && s2.conv_rows() == 8192 && s2.experts == 256 && s2.top_k == 8 && s2.moe_inter == 512);
    CHECK(s2.router_n() == 272 && s2.ple_heads == 16 && s2.ple_dim == 128 && s2.ple_kv_n() == 8192 + 2048);
    CHECK(s2.qsa_before(40) == 10 && s2.is_qsa(39) && !s2.is_qsa(38));
    // layer_types read as given: QSA every fifth layer.
    std::string lt5 = real_config(10, 1000);
    lt5 = replaced(lt5, "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\", "
                        "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"full_attention\", "
                        "\"linear_attention\", \"linear_attention\"",
                   "\"linear_attention\", \"linear_attention\", \"linear_attention\", \"linear_attention\", "
                   "\"full_attention\", \"linear_attention\", \"linear_attention\", \"linear_attention\", "
                   "\"linear_attention\", \"full_attention\"");
    const Qwen4ExpDesc s5 = desc(lt5);
    CHECK(s5.is_qsa(4) && s5.is_qsa(9) && !s5.is_qsa(3) && s5.qsa_before(9) == 1 && s5.gdn_before(10) == 8);
    // The family's invariants, by key.
    const auto refused_desc = [&](const std::string& from, const std::string& to, const char* key) {
      refused_by(replaced(synth4_config(), from, to), key, [](const common::json::Value& c) { model::qwen4exp_desc(c, Q4Forms{}); });
    };
    // a MoE family has experts (the dense family is model_type qwen4)
    refused_desc("\"num_experts\": 512", "\"num_experts\": 0", "num_experts");
    refused_desc("\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [4]", "ple_layer_ids");   // layer 3: QSA
    refused_desc("\"ple_layer_ids\": [2]", "\"ple_layer_ids\": [2, 3]", "ple_layer_ids");
    // ple_layer_ids [] (or absent): a model without the per-layer embedding, its PLE keys not read
    const Qwen4ExpDesc np = desc(replaced(synth4_config(), "\"ple_layer_ids\": [2]", "\"ple_layer_ids\": []"));
    CHECK(!np.has_ple() && np.ple_heads == 0 && np.ple_layer == Qwen4ExpDesc::kNoPle && np.name == "qwen4_exp");
    CHECK(d.has_ple() && !d.gate_silu && s4.has_ple());
    refused_desc("\"indexer_budget\": 2048", "\"indexer_budget\": 2050", "indexer_budget");
    refused_desc("\"hc_count\": 4", "\"hc_count\": 1", "hc_count");
    refused_desc("\"indexer_budget\": 2048, \"indexer_compress_ratio\": 4",
                 "\"indexer_budget\": 2048, \"indexer_compress_ratio\": 2", "indexer_compress_ratio");
    // two MTP layers: the loader reads mtp.layers.0 only, so every draft step would run the first
    refused_desc("\"mtp_num_hidden_layers\": 1", "\"mtp_num_hidden_layers\": 2", "mtp_num_hidden_layers");
    // index_share_for_mtp_iteration only changes a draft step's selection (the verify selects afresh): read, not refused
    CHECK(desc(replaced(synth4_config(), "\"split_ngram_parts\"", "\"index_share_for_mtp_iteration\": true, \"split_ngram_parts\""))
              .layers == 4);
    CHECK(model::is_qwen4exp_model_type("qwen4_exp") && model::is_qwen4exp_model_type("qwen4_exp_text") &&
          !model::is_qwen4exp_model_type("qwen3_5_moe"));
    // transformers' Qwen4-MoE (Qwen4-Exp's classes): its wrapper type, architecture and text type read as one member
    CHECK(model::is_qwen4exp_model_type("qwen4_moe") && model::is_qwen4exp_model_type("qwen4_moe_text") &&
          model::is_qwen4exp_model_type("qwen4") && model::is_qwen4exp_model_type("qwen4_text") &&
          !model::is_qwen4exp_model_type("qwen4_moe_exp"));
    std::string moe = replaced(real, "\"model_type\": \"qwen4_exp\"", "\"model_type\": \"qwen4_moe\"");
    moe = replaced(moe, "\"model_type\": \"qwen4_exp_text\"", "\"model_type\": \"qwen4_moe_text\"");
    const Qwen4ExpDesc m = desc(replaced(moe, "Qwen4ExpForConditionalGeneration", "Qwen4MoeForConditionalGeneration"));
    CHECK(m.model_type == "qwen4_moe" && m.architecture == "Qwen4MoeForConditionalGeneration" &&
          m.name == "qwen4-35b-a3b" && model::q4_model_name(m) == "Qwen4-35B-A3B");
    CHECK(model::q4_model_name(d) == "Qwen3.8-Flash-Next" && model::q4_model_name(s4) == "Qwen3.8-Flash-Next");
    CHECK(m.hidden == d.hidden && m.layers == d.layers);
    refused_by(moe, "architectures", [](const common::json::Value& c) { model::qwen4exp_desc(c, Q4Forms{}); });
  }

  // --- the two Qwen4 shape configs (transformers' own classes wrote them) ---------------------------------
  {
    const auto desc = [](const std::string& c) { return model::qwen4exp_desc(common::json::parse(c), Q4Forms{}); };
    const auto refused_cfg = [&](const std::string& cfg, const std::string& from, const std::string& to, const char* key) {
      refused_by(replaced(cfg, from, to), key, [](const common::json::Value& c) { model::qwen4exp_desc(c, Q4Forms{}); });
    };
    // q4d: the dense Qwen4 (the 27B guess) - no experts, no PLE, the silu gate, the class's 16 x 256 indexer
    const std::string q4d = kQ4dConfig;
    const Qwen4ExpDesc dn = desc(q4d);
    CHECK(dn.model_type == "qwen4" && dn.name == "qwen4-27b" && model::q4_model_name(dn) == "Qwen4-27B");
    CHECK(dn.dense() && !dn.has_ple() && dn.gate_silu && dn.layers == 64 && dn.hidden == 5120 && dn.hc_low == 640);
    CHECK(dn.hc_down_rows() == 656 && dn.trained_max_len == 1048576u);
    CHECK(dn.dense_inter == 17408 && dn.experts == 0 && dn.top_k == 0 && dn.moe_inter == 0 && dn.ple_heads == 0);
    CHECK(dn.q_heads == 24 && dn.kv_heads == 4 && dn.gqa() == 6 && dn.gdn_k_heads == 16 && dn.gdn_v_heads == 48);
    CHECK(dn.idx_heads == 16 && dn.idx_dim == 256 && dn.idx_n() == 4352 && dn.rope_dims == 64 && dn.qsa_before(64) == 16);
    const model::Q4Linear gu = dn.linear(Q4LinearId::MlpGateUp), dw = dn.linear(Q4LinearId::MlpDown);
    CHECK(gu.shape.K == 5120 && gu.shape.N == 34816 && gu.shape.S == 8 && gu.kind == model::WeightKind::Int4);
    CHECK(gu.fuse == model::Fuse::Interleave16 && gu.parts.size() == 2 && gu.parts[0] == "mlp.gate_proj" &&
          gu.parts[1] == "mlp.up_proj");
    CHECK(dw.shape.K == 17408 && dw.shape.N == 5120 && dw.shape.S == 4 && dw.parts[0] == "mlp.down_proj");
    const Qwen4ExpDesc c1 = model::q4_tp_card(dn, 1);
    CHECK(c1.dense_inter == 8704 && c1.dense_dn_s == 2 && c1.q_heads == 12 && c1.kv_heads == 2 && c1.gdn_v_heads == 24);
    // a dense config with an expert or PLE key, a gate outside sigmoid / silu, no or a ragged intermediate_size
    refused_cfg(q4d, "\"intermediate_size\": 17408", "\"intermediate_size\": 17408, \"ple_layer_ids\": [2]", "ple_layer_ids");
    refused_cfg(q4d, "\"intermediate_size\": 17408", "\"intermediate_size\": 17408, \"num_experts\": 8", "num_experts");
    refused_cfg(q4d, "\"output_gate_type\": null", "\"output_gate_type\": \"gelu\"", "output_gate_type");
    refused_cfg(q4d, "\"intermediate_size\": 17408,", "", "intermediate_size");
    refused_cfg(q4d, "\"intermediate_size\": 17408", "\"intermediate_size\": 17400", "intermediate_size");
    CHECK(!desc(replaced(q4d, "\"output_gate_type\": null", "\"output_gate_type\": \"sigmoid\"")).gate_silu);
    // q4m: Qwen/Qwen4-35B-A3B's own config.json (snapshot c06f0c19, Apache-2.0) - 256 experts top 8, HC low rank 256,
    // PLE 16 x 128 on layer 1, the n-gram table at base 10,000,000 padded to 512; its `mtp` block,
    // mtp_use_dedicated_embeddings and mamba_ssm_dtype are not the engine's keys, and norm_topk_prob,
    // number_of_conv_states and seed are absent (transformers' defaults: true, 3 with a PLE layer, 1234)
    const std::string q4m = kQ4mConfig;
    const Qwen4ExpDesc mo = desc(q4m);
    CHECK(mo.model_type == "qwen4_moe" && mo.name == "qwen4-35b-a3b" && !mo.dense() && mo.has_ple() && !mo.gate_silu);
    CHECK(mo.layers == 40 && mo.hidden == 2048 && mo.hc_low == 256 && mo.hc_down_rows() == 272 && mo.q_heads == 16);
    CHECK(mo.kv_heads == 2 && mo.gdn_v_heads == 32 && mo.experts == 256 && mo.top_k == 8 && mo.moe_inter == 512);
    CHECK(mo.shared_inter == 512 && mo.router_n() == 272 && mo.idx_heads == 4 && mo.idx_dim == 128);
    CHECK(mo.ple_layer == 1 && mo.ple_heads == 16 && mo.ple_dim == 128 && mo.trained_max_len == 1048576);
    CHECK(mo.ple_base == 10000000 && mo.ple_pad == 512 && mo.ple_seed == 1234 && mo.ngram == 3 && mo.ple_conv_taps == 4);
    CHECK(mo.ple_eos == 248044 && mo.mtp_layers == 1 && mo.rope_theta == 1e7 && mo.rope_dims == 64);
    CHECK(mo.vocab == 248320 && mo.qsa_before(40) == 10 && mo.is_qsa(3) && !mo.is_qsa(2));
    refused_cfg(q4m, "\"ple_layer_ids\": [\n      2\n    ]", "\"ple_layer_ids\": [2, 6]", "ple_layer_ids");
    CHECK(!desc(replaced(q4m, "\"ple_layer_ids\": [\n      2\n    ]", "\"ple_layer_ids\": []")).has_ple());
  }

  // --- placements: one card, or tp on two (each holding every layer) ----------------------------------------
  {
    const Q4Placement one = Q4Placement::one(d), tp = Q4Placement::tp2(d, model::Q4TpEnds::Split);
    model::validate(one, d);
    model::validate(tp, d);
    CHECK(one.devices == 1 && one.layers == 48 && !one.tp && tp.devices == 2 && tp.layers == 48 && tp.tp);
    CHECK(throws_invalid([&] { model::validate(Q4Placement{2, 48}, d); }));         // two devices without tp
    CHECK(throws_invalid([&] { model::validate(Q4Placement{1, 48, true}, d); }));   // tp on one device
    CHECK(throws_invalid([&] { model::validate(Q4Placement{3, 48}, d); }));
    Qwen4ExpDesc s4 = d;
    s4.layers = 4;
    CHECK(throws_invalid([&] { model::validate(one, s4); }));   // placed 48, the descriptor has 4
  }
  std::printf("qwen4exp_test OK: 48 layers (36 GDN / 12 QSA), hidden 2560 x 4 HC streams, 512 experts top-10, "
              "router 528, PLE 16 x 160 at layer 1, every structural key refused by name\n");
  return 0;
}
