#include "model/qwen4exp.h"

#include <cmath>
#include <stdexcept>

#include "common/json_reflect.h"

namespace model {
namespace {

Qwen4ExpDesc make_qwen4exp() {
  Qwen4ExpDesc d;
  d.name = "qwen3.8-flash-next";
  d.architecture = "Qwen4ExpForConditionalGeneration";
  d.model_type = "qwen4_exp";
  d.prefix = "model.language_model.";
  d.layers = 48;
  d.hidden = 2560;
  d.hc = 4;
  d.hc_low = 320;
  d.vocab = 248320;
  d.vocab_used = 248077;   // the original's tokenizer.json: 248044 + 33 added ids (facts sheet)
  d.trained_max_len = 262144;
  d.gdn_k_heads = 16;
  d.gdn_v_heads = 48;
  d.gdn_head = 128;
  d.conv_taps = 4;
  d.q_heads = 24;
  d.kv_heads = 2;
  d.head_dim = 256;
  d.rope_dims = 64;        // partial_rotary_factor 0.25 x 256
  d.rope_theta = 1e7;
  d.idx_heads = 4;
  d.idx_dim = 128;
  d.idx_budget = 2048;
  d.idx_compress = 4;
  d.experts = 512;
  d.top_k = 10;
  d.moe_inter = 640;
  d.shared_inter = 640;
  d.ple_layer = 1;         // ple_layer_ids [2], one-indexed (M:1260)
  d.ngram = 3;
  d.ple_heads = 16;        // (ngram_size - 1) x heads_per_ngram 8
  d.ple_dim = 160;         // ple_embed_dim 2560 / 16
  d.ple_conv_taps = 4;
  d.ple_dilation = 3;
  d.ple_base = 20000000;
  d.ple_seed = 1234;       // `seed` absent from the config: the class default (C:155)
  d.ple_eos = 248044;
  d.ple_pad = 128;
  d.mtp_layers = 1;
  d.eos = {248046, 248044};
  d.rms_eps = 1e-6f;
  d.forms = {};
  d.gdn_out_s = 8;         // (header)
  d.qkvg_s = 2;
  d.o_s = 8;
  for (uint32_t l = 0; l < d.layers; ++l) d.qsa_layer.push_back(l % 4 == 3);
  return d;
}

[[noreturn]] void bad(const Qwen4ExpDesc& d, const std::string& what) {
  throw std::runtime_error("config.json: " + what + " - " + d.name + " (model/qwen4exp.h) is not written for it");
}

const common::json::Value* num_of(const common::json::Value& c, const char* key) {
  const common::json::Value* v = c.find(key);
  return v && v->is_number() ? v : nullptr;
}

uint32_t need_u32(const Qwen4ExpDesc& d, const common::json::Value& c, const char* key) {
  const common::json::Value* v = c.find(key);
  if (!v || !v->is_number() || v->num() < 0 || v->num() != std::floor(v->num()) || v->num() > 4294967295.0)
    bad(d, std::string("'") + key + "' is missing or not a non-negative integer");
  return uint32_t(v->num());
}

// config.json's keys held to the descriptor by common::json::expect, in the order the checks run: a member without an
// initializer is required, the rest may be absent (their initializer is the class default the engine is written for).
struct WrapperKeys {   // the ConditionalGeneration wrapper around the text model
  std::string model_type;
  bool tie_word_embeddings = false;
};
struct TextType {
  std::string model_type;
};
struct TextKeys {
  uint32_t num_hidden_layers, full_attention_interval = 4, hidden_size, hc_count, hc_lowrank, vocab_size,
      max_position_embeddings, linear_num_key_heads, linear_num_value_heads, linear_key_head_dim,
      linear_value_head_dim, linear_conv_kernel_dim;
  uint32_t num_attention_heads, num_key_value_heads, head_dim, indexer_n_heads, indexer_head_dim, indexer_kv_heads,
      indexer_budget, indexer_compress_ratio;
  bool tie_word_embeddings = false, attention_bias = false;
  std::string hidden_act = "silu";
  uint32_t mtp_num_hidden_layers = 1;
};
// A model with a PLE layer: the n-gram table's keys.
struct PleKeys {
  uint32_t ngram_size, heads_per_ngram, ple_embed_dim, ple_conv_kernel_size, make_ngram_vocab_size_divisible_by,
      ngram_vocab_size_base;
};
// The keys transformers' dense Qwen4TextConfig deletes from Qwen4-Exp's (the experts and the PLE): one of them set is a
// config the dense family does not read.
constexpr const char* kDenseAbsent[] = {"num_experts", "num_experts_per_tok", "moe_intermediate_size",
                                        "shared_expert_intermediate_size", "norm_topk_prob", "mlp_only_layers",
                                        "ple_layer_ids", "ple_embed_dim", "ple_conv_kernel_size", "ngram_size",
                                        "heads_per_ngram", "ngram_vocab_size_base",
                                        "make_ngram_vocab_size_divisible_by", "seed", "split_ngram_parts",
                                        "number_of_conv_states"};
// The MLP's keys by kind - a MoE model's experts, or a dense model's one width.
struct MoeKeys {
  uint32_t num_experts, num_experts_per_tok, moe_intermediate_size, shared_expert_intermediate_size;
  bool norm_topk_prob = true;   // C:162
};
struct DenseKeys {
  uint32_t intermediate_size;
};

// The text config: `text_config` (the checkpoints) or the top level (a text-only export).
const common::json::Value& text_of(const Qwen4ExpDesc& d, const common::json::Value& c) {
  if (!c.is_object()) bad(d, "not a JSON object");
  const common::json::Value* t = c.find("text_config");
  if (t) {
    if (!t->is_object()) bad(d, "'text_config' is not an object");
    return *t;
  }
  return c;
}

bool is_qsa_type(const std::string& s) {
  return s == "full_attention" || s == "qwen_sparse_attention" || s == "indexed_attention";
}

// layer_types: `layers` entries, each 'linear_attention' or a QSA spelling; the kinds (1: QSA) in order.
std::vector<uint8_t> layer_kinds(const Qwen4ExpDesc& d, const common::json::Value& t, uint32_t layers) {
  const common::json::Value* lt = t.find("layer_types");
  if (!lt || !lt->is_array() || lt->arr().size() != layers)
    bad(d, "'layer_types' is not a list of num_hidden_layers (" + std::to_string(layers) + ") entries");
  std::vector<uint8_t> k;
  for (uint32_t l = 0; l < layers; ++l) {
    const common::json::Value& v = lt->arr()[l];
    if (!v.is_string() || (!is_qsa_type(v.str()) && v.str() != "linear_attention"))
      bad(d, "'layer_types'[" + std::to_string(l) + "] is " + (v.is_string() ? "'" + v.str() + "'" : "not a string") +
                 ", not 'linear_attention' or 'full_attention'");
    k.push_back(is_qsa_type(v.str()));
  }
  return k;
}
// layer_types: the descriptor's kinds, entry for entry.
void check_layer_types(const Qwen4ExpDesc& d, const common::json::Value& t, uint32_t layers) {
  const std::vector<uint8_t> k = layer_kinds(d, t, layers);
  for (uint32_t l = 0; l < layers; ++l)
    if (k[l] != d.qsa_layer[l])
      bad(d, "'layer_types'[" + std::to_string(l) + "] is " + (k[l] ? "a QSA layer" : "'linear_attention'") +
                 ", the descriptor's layer " + std::to_string(l) + " is " + (d.is_qsa(l) ? "QSA" : "GDN"));
}

// ple_layer_ids: absent or [] (no PLE layer) or one entry, one-indexed; returns it zero-indexed, or kNoPle.
uint32_t ple_layer_of(const Qwen4ExpDesc& d, const common::json::Value& t) {
  const common::json::Value* v = t.find("ple_layer_ids");
  if (!v || v->is_null() || (v->is_array() && v->arr().empty())) return Qwen4ExpDesc::kNoPle;
  if (!v->is_array() || v->arr().size() > 1)
    bad(d, "'ple_layer_ids' lists " + (v->is_array() ? std::to_string(v->arr().size()) : std::string("no")) +
               " layers; this engine runs one per-layer embedding layer at most");
  const common::json::Value& x = v->arr()[0];
  if (!x.is_number() || x.num() < 1 || x.num() != std::floor(x.num()))
    bad(d, "'ple_layer_ids'[0] is not a one-indexed layer");
  return uint32_t(x.num()) - 1;
}

void check_ple_ids(const Qwen4ExpDesc& d, const common::json::Value& t) {
  const uint32_t l = ple_layer_of(d, t);
  if (l != d.ple_layer)
    bad(d, d.has_ple() ? "'ple_layer_ids' is not [" + std::to_string(d.ple_layer + 1) +
                             "] (one PLE layer, one-indexed: layer_idx " + std::to_string(d.ple_layer) + ")"
                       : std::string("'ple_layer_ids' names a layer; the descriptor has no PLE layer"));
}

double rope_theta_of(const common::json::Value& t, double* partial) {
  double theta = 0;
  *partial = -1;
  if (const common::json::Value* rp = t.find("rope_parameters"); rp && rp->is_object()) {
    if (const common::json::Value* v = num_of(*rp, "rope_theta")) theta = v->num();
    if (const common::json::Value* v = num_of(*rp, "partial_rotary_factor")) *partial = v->num();
  }
  if (theta == 0)
    if (const common::json::Value* v = num_of(t, "rope_theta")) theta = v->num();
  if (const common::json::Value* v = num_of(t, "partial_rotary_factor")) *partial = v->num();
  return theta;
}

// The GDN gated norm's activation: output_gate_type, else hidden_act (transformers' Qwen4 family); sigmoid or silu.
bool gate_silu_of(const Qwen4ExpDesc& d, const common::json::Value& t) {
  std::string g = "silu";
  if (const common::json::Value* h = t.find("hidden_act"); h && h->is_string()) g = h->str();
  if (const common::json::Value* v = t.find("output_gate_type"); v && !v->is_null()) {
    if (!v->is_string()) bad(d, "'output_gate_type' is not a string");
    g = v->str();
  }
  if (g != "sigmoid" && g != "silu")
    bad(d, "'output_gate_type' (else 'hidden_act') is '" + g + "': the output gate is sigmoid or silu");
  return g == "silu";
}

uint32_t eos_of(const Qwen4ExpDesc& d, const common::json::Value& t) {
  const common::json::Value* v = t.find("eos_token_id");
  if (v && v->is_array() && !v->arr().empty() && v->arr()[0].is_number()) return uint32_t(v->arr()[0].num());
  if (v && v->is_number()) return uint32_t(v->num());
  bad(d, "'eos_token_id' is missing (the PLE's EOS, M:1086)");
}

}  // namespace

const char* q4_form_name(Q4Form f) { return f == Q4Form::Bf16 ? "bf16" : "int4"; }

Q4Placement Q4Placement::one(const Qwen4ExpDesc& d) { return {1, d.layers}; }
Q4Placement Q4Placement::tp2(const Qwen4ExpDesc& d, Q4TpEnds ends) { return {2, d.layers, true, ends}; }

const char* q4_tp_ends_name(Q4TpEnds e) { return e == Q4TpEnds::Both ? "both" : "split"; }

Qwen4ExpDesc q4_tp_card(const Qwen4ExpDesc& one, uint32_t rank) {
  if (rank >= kQ4TpCards) throw std::invalid_argument("model::q4_tp_card: rank " + std::to_string(rank));
  const auto half = [&](uint32_t v, const char* what) {
    if (v % kQ4TpCards != 0)
      throw std::invalid_argument("model::q4_tp_card: " + one.name + "'s " + what + " " + std::to_string(v) +
                                  " does not halve");
    return v / kQ4TpCards;
  };
  Qwen4ExpDesc c = one;
  c.q_heads = half(one.q_heads, "q heads");
  c.kv_heads = half(one.kv_heads, "kv heads");
  c.gdn_k_heads = half(one.gdn_k_heads, "GDN k heads");
  c.gdn_v_heads = half(one.gdn_v_heads, "GDN v heads");
  c.moe_inter = half(one.moe_inter, "expert width");
  c.shared_inter = half(one.shared_inter, "shared expert width");
  if (c.moe_inter % 64 != 0 || c.shared_inter % 64 != 0)
    throw std::invalid_argument("model::q4_tp_card: a half expert is not whole groups of 64");
  if (one.dense()) {   // gate||up column-parallel, down row-parallel at half the split-K (as out_proj)
    c.dense_inter = half(one.dense_inter, "dense MLP width");
    c.dense_dn_s = half(one.dense_dn_s, "down split-K");
    if (c.dense_inter % (64 * c.dense_dn_s) != 0)
      throw std::invalid_argument("model::q4_tp_card: the half dense MLP is not whole groups of 64 a down slice");
  }
  // out_proj / o_proj at half the split-K over half the K: each slice is one card's slice (2r, 2r + 1)
  c.gdn_out_s = half(one.gdn_out_s, "out_proj split-K");
  c.o_s = half(one.o_s, "o_proj split-K");
  c.vocab = half(one.vocab, "vocabulary");
  const uint32_t lo = rank * c.vocab;
  c.vocab_used = one.vocab_used > lo ? std::min(c.vocab, one.vocab_used - lo) : 0;
  return c;
}

void validate(const Q4Placement& p, const Qwen4ExpDesc& d) {
  if (p.layers != d.layers)
    throw std::invalid_argument("Q4Placement: placed " + std::to_string(p.layers) + " layers, " + d.name + " has " +
                                std::to_string(d.layers));
  if (p.tp ? p.devices != kQ4TpCards : p.devices != 1)
    throw std::invalid_argument("Q4Placement: " + std::to_string(p.devices) + " devices - one card, or tensor parallel "
                                "on two (each holding every layer)");
}

uint32_t Qwen4ExpDesc::qsa_before(uint32_t l) const {
  uint32_t n = 0;
  for (uint32_t i = 0; i < l; ++i) n += qsa_layer.at(i);
  return n;
}
uint32_t Qwen4ExpDesc::gdn_before(uint32_t l) const { return l - qsa_before(l); }
uint32_t Qwen4ExpDesc::conv_rows() const { return (2 * gdn_k_heads + gdn_v_heads) * gdn_head; }
uint32_t Qwen4ExpDesc::qkvz_n() const { return conv_rows() + gdn_z_n(); }
uint32_t Qwen4ExpDesc::router_n() const { return (experts + 1 + 15) / 16 * 16; }

Q4Linear Qwen4ExpDesc::linear(Q4LinearId id) const {
  const bool di4 = forms.dense == Q4Form::Int4;
  const WeightKind dk = di4 ? WeightKind::Int4 : WeightKind::Bf16;
  // the GPTQ layout: 0 (int4 [K/8][N]) or, on the int8 export, 4 (int8 [K/4][N]; gemv.cl / gemm_sm.cl LAYOUT 4)
  const uint32_t dl = di4 && forms.int8() ? 4u : 0u;
  switch (id) {
    case Q4LinearId::GdnQkvz:
      return {id, {hidden, qkvz_n(), 1, dl}, dk, Fuse::Concat, {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z"}};
    case Q4LinearId::GdnAb:
      return {id, {hidden, kAbPaddedN, 1, 0}, WeightKind::Bf16, Fuse::Concat,
              {"linear_attn.in_proj_a", "linear_attn.in_proj_b"}};
    case Q4LinearId::GdnOut:
      return {id, {gdn_z_n(), hidden, di4 ? gdn_out_s : 1u, dl}, dk, Fuse::Single, {"linear_attn.out_proj"}};
    case Q4LinearId::QsaQkvg:
      return {id, {hidden, qkvg_n(), di4 ? qkvg_s : 1u, dl}, dk, Fuse::Concat,
              {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj"}};
    case Q4LinearId::QsaIdx:
      return {id, {hidden, idx_n(), 1, 0}, WeightKind::Bf16, Fuse::Single, {"self_attn.indexer.index_qk_proj"}};
    case Q4LinearId::QsaO:
      return {id, {q_n(), hidden, di4 ? o_s : 1u, dl}, dk, Fuse::Single, {"self_attn.o_proj"}};
    case Q4LinearId::Router:
      return {id, {hidden, router_n(), 1, 0}, WeightKind::Bf16, Fuse::Concat, {"mlp.gate", "mlp.shared_expert_gate"}};
    case Q4LinearId::PleKv:
      return {id, {ple_e(), ple_kv_n(), 1, 0}, WeightKind::Bf16, Fuse::Concat, {"ple.key_proj", "ple.value_proj"}};
    case Q4LinearId::LmHead:
      return {id, {hidden, vocab, 1, 0}, WeightKind::Bf16, Fuse::Single, {"lm_head"}};
    case Q4LinearId::MlpGateUp:
      return {id, {hidden, 2 * dense_inter, di4 ? dense_gu_s : 1u, dl}, dk, Fuse::Interleave16,
              {"mlp.gate_proj", "mlp.up_proj"}};
    case Q4LinearId::MlpDown:
      return {id, {dense_inter, hidden, di4 ? dense_dn_s : 1u, dl}, dk, Fuse::Single, {"mlp.down_proj"}};
    case Q4LinearId::kCount:
      break;
  }
  throw std::out_of_range("Qwen4ExpDesc::linear: no row for ordinal " + std::to_string(static_cast<int>(id)));
}

std::string Qwen4ExpDesc::layer_prefix(uint32_t l) { return "model.language_model.layers." + std::to_string(l) + "."; }

const Qwen4ExpDesc& qwen4exp() {
  static const Qwen4ExpDesc d = make_qwen4exp();
  return d;
}

// Qwen4-MoE subclasses Qwen4-Exp's classes unchanged and Qwen4 replaces the MLP with a dense one and drops the PLE
// (transformers' qwen4_moe / qwen4): one family, its wrapper type, the architecture and the text type paired here.
namespace {
struct Q4Type {
  const char* wrapper;
  const char* architecture;
};
constexpr Q4Type kQ4Types[] = {{"qwen4_exp", "Qwen4ExpForConditionalGeneration"},
                               {"qwen4_moe", "Qwen4MoeForConditionalGeneration"},
                               {"qwen4", "Qwen4ForConditionalGeneration"}};
const Q4Type* q4_type_of(const std::string& t) {
  for (const Q4Type& q : kQ4Types)
    if (t == q.wrapper || t == std::string(q.wrapper) + "_text") return &q;
  return nullptr;
}
}  // namespace

bool is_qwen4exp_model_type(const std::string& t) { return q4_type_of(t) != nullptr; }

std::string q4_model_name(const Qwen4ExpDesc& d) {
  if (d.name == qwen4exp().name) return "Qwen3.8-Flash-Next";
  if (d.model_type == "qwen4") return "Qwen4-27B";
  if (d.model_type == "qwen4_moe") return "Qwen4-35B-A3B";
  return d.name;
}

void check_qwen4exp_config(const Qwen4ExpDesc& d, const common::json::Value& c) {
  const common::json::Value& t = text_of(d, c);
  const auto fail = [&](const std::string& what) { bad(d, what); };
  if (&t != &c) {   // the checkpoints: a ConditionalGeneration wrapper around the text model
    common::json::expect(c, WrapperKeys{.model_type = d.model_type}, fail);
    const common::json::Value* archs = c.find("architectures");
    if (!archs || !archs->is_array() || archs->arr().empty() || !archs->arr()[0].is_string() ||
        archs->arr()[0].str() != d.architecture)
      bad(d, "architectures[0] is not '" + d.architecture + "'");
  }
  if (&t == &c || t.find("model_type")) common::json::expect(t, TextType{d.model_type + "_text"}, fail);
  common::json::expect(
      t,
      TextKeys{.num_hidden_layers = d.layers, .hidden_size = d.hidden, .hc_count = d.hc, .hc_lowrank = d.hc_low,
               .vocab_size = d.vocab, .max_position_embeddings = d.trained_max_len,
               .linear_num_key_heads = d.gdn_k_heads, .linear_num_value_heads = d.gdn_v_heads,
               .linear_key_head_dim = d.gdn_head, .linear_value_head_dim = d.gdn_head,
               .linear_conv_kernel_dim = d.conv_taps, .num_attention_heads = d.q_heads,
               .num_key_value_heads = d.kv_heads, .head_dim = d.head_dim, .indexer_n_heads = d.idx_heads,
               .indexer_head_dim = d.idx_dim, .indexer_kv_heads = 1, .indexer_budget = d.idx_budget,
               .indexer_compress_ratio = d.idx_compress, .mtp_num_hidden_layers = d.mtp_layers},
      fail);
  if (gate_silu_of(d, t) != d.gate_silu)
    bad(d, std::string("'output_gate_type' (else 'hidden_act') gives the ") + (d.gate_silu ? "sigmoid" : "silu") +
               " output gate, the descriptor's is " + (d.gate_silu ? "silu" : "sigmoid"));
  if (d.model_type == "qwen4") {   // the dense family: none of the experts' or the PLE's keys
    for (const char* k : kDenseAbsent)
      if (const common::json::Value* v = t.find(k); v && !v->is_null())
        bad(d, std::string("'") + k + "' is set: the dense Qwen4 has no experts and no per-layer embedding");
    if (!d.dense()) bad(d, "a qwen4 config describes a dense model; the descriptor has experts");
    common::json::expect(t, DenseKeys{.intermediate_size = d.dense_inter}, fail);
  } else {
    if (d.dense()) bad(d, "a " + d.model_type + " config describes a MoE model; the descriptor is dense");
    common::json::expect(t,
                         MoeKeys{.num_experts = d.experts, .num_experts_per_tok = d.top_k,
                                 .moe_intermediate_size = d.moe_inter, .shared_expert_intermediate_size = d.shared_inter},
                         fail);
    if (d.experts == 0 || d.top_k == 0 || d.top_k > d.experts)
      bad(d, "'num_experts' is 0 or below 'num_experts_per_tok'");
    check_ple_ids(d, t);
  }
  check_layer_types(d, t, d.layers);
  // The family's invariants (the Qwen4 configuration classes' and the engine's), each by its key.
  if (d.idx_budget % d.idx_compress != 0) bad(d, "'indexer_budget' is not a multiple of 'indexer_compress_ratio'");
  if (d.rope_dims > d.idx_dim) bad(d, "the RoPE dims exceed 'indexer_head_dim'");
  if (d.hc < 2) bad(d, "'hc_count' is below 2 (the hyper-connections need two streams or more)");
  if (d.mtp_layers > 0 && d.idx_compress < 4)
    bad(d, "'indexer_compress_ratio' is below the MTP's 4 verify rows (a verify list's rows stay within one block)");
  // index_share_for_mtp_iteration is accepted either way: it changes only which blocks a draft step attends; the verify
  // pass selects afresh, so the output is the same.
  if (d.has_ple()) {
    common::json::expect(t,
                         PleKeys{.ngram_size = d.ngram, .heads_per_ngram = d.ple_heads / (d.ngram - 1),
                                 .ple_embed_dim = d.ple_e(), .ple_conv_kernel_size = d.ple_conv_taps,
                                 .make_ngram_vocab_size_divisible_by = d.ple_pad,
                                 .ngram_vocab_size_base = uint32_t(d.ple_base)},
                         fail);
    if (d.ple_layer >= d.layers || d.is_qsa(d.ple_layer))
      bad(d, "'ple_layer_ids' names a QSA layer or none of the model's; the PLE runs on a linear-attention layer");
    if (const common::json::Value* s = t.find("seed"); s && (!s->is_number() || uint64_t(s->num()) != d.ple_seed))
      bad(d, "'seed' is not " + std::to_string(d.ple_seed) + " (the PLE hash's)");
    else if (!s && d.ple_seed != 1234)
      bad(d, "'seed' is absent (the class default 1234), the descriptor says " + std::to_string(d.ple_seed));
    if (eos_of(d, t) != d.ple_eos) bad(d, "'eos_token_id' is not " + std::to_string(d.ple_eos) + " (the PLE's EOS)");
  }
  const common::json::Value* eps = t.find("rms_norm_eps");
  if (!eps || !eps->is_number() || float(eps->num()) != d.rms_eps) bad(d, "'rms_norm_eps' is not 1e-6");
  if (const common::json::Value* rp = t.find("rope_parameters"); rp && rp->is_object())
    if (const common::json::Value* ty = rp->find("rope_type"); ty && (!ty->is_string() || ty->str() != "default"))
      bad(d, "'rope_parameters.rope_type' is " + (ty->is_string() ? "'" + ty->str() + "'" : std::string("not a string")) +
                 ", only 'default' is implemented");
  double partial = -1;
  const double theta = rope_theta_of(t, &partial);
  if (theta != d.rope_theta) bad(d, "'rope_theta' is " + std::to_string(theta) + ", not " + std::to_string(d.rope_theta));
  if (partial != double(d.rope_dims) / double(d.head_dim))
    bad(d, "'partial_rotary_factor' is " + std::to_string(partial) + ", the descriptor's RoPE covers " +
               std::to_string(d.rope_dims) + " of " + std::to_string(d.head_dim) + " dims (0.25)");
}

Qwen4ExpDesc qwen4exp_desc(const common::json::Value& config, const Q4Forms& forms) {
  const Qwen4ExpDesc& fn = qwen4exp();
  Qwen4ExpDesc d = fn;
  const common::json::Value& t = text_of(d, config);
  {   // the family member: the wrapper's model_type, or the text-only export's without its "_text"
    const common::json::Value* mt = (&t != &config ? config : t).find("model_type");
    const Q4Type* q = mt && mt->is_string() ? q4_type_of(mt->str()) : nullptr;
    if (!q) bad(d, "'model_type' is not qwen4_exp, qwen4_moe or qwen4 (or their _text forms)");
    d.model_type = q->wrapper;
    d.architecture = q->architecture;
    // The name in messages and in the shape set: the family's one published model (Qwen4-27B, Qwen4-35B-A3B), or
    // Flash-Next's at its widths (qwen4_exp at other widths: the family's type, below).
    if (d.model_type == "qwen4") d.name = "qwen4-27b";
    if (d.model_type == "qwen4_moe") {
      d.name = "qwen4-35b-a3b";
      d.gdn_intra_i8 = true;
    }
  }
  // Every width from the config (Flash-Next's descriptor supplies the keys a config may leave out and the
  // engine's choices: the split-K cells, the PLE dilation = ngram).
  d.hidden = need_u32(d, t, "hidden_size");
  d.hc = need_u32(d, t, "hc_count");
  d.hc_low = need_u32(d, t, "hc_lowrank");
  d.vocab = need_u32(d, t, "vocab_size");
  if (d.vocab != fn.vocab) d.vocab_used = d.vocab;   // the tokenizer's count is Flash-Next's only at its vocabulary
  d.trained_max_len = need_u32(d, t, "max_position_embeddings");
  d.gdn_k_heads = need_u32(d, t, "linear_num_key_heads");
  d.gdn_v_heads = need_u32(d, t, "linear_num_value_heads");
  d.gdn_head = need_u32(d, t, "linear_key_head_dim");
  d.conv_taps = need_u32(d, t, "linear_conv_kernel_dim");
  d.q_heads = need_u32(d, t, "num_attention_heads");
  d.kv_heads = need_u32(d, t, "num_key_value_heads");
  d.head_dim = need_u32(d, t, "head_dim");
  double partial = -1;
  if (const double theta = rope_theta_of(t, &partial); theta > 0) d.rope_theta = theta;   // absent: the check refuses
  if (partial > 0) d.rope_dims = uint32_t(std::lround(partial * d.head_dim));
  d.idx_heads = need_u32(d, t, "indexer_n_heads");
  d.idx_dim = need_u32(d, t, "indexer_head_dim");
  d.idx_budget = need_u32(d, t, "indexer_budget");
  d.idx_compress = need_u32(d, t, "indexer_compress_ratio");
  d.gate_silu = gate_silu_of(d, t);
  if (d.model_type == "qwen4") {   // the dense family: every layer's MLP at intermediate_size, no PLE
    d.dense_inter = need_u32(d, t, "intermediate_size");
    if (d.dense_inter == 0 || d.dense_inter % 256 != 0)
      bad(d, "'intermediate_size' is " + std::to_string(d.dense_inter) + ", not a positive multiple of 256 (int4 "
                 "groups of 64 over the down projection's 4 split-K slices)");
    d.experts = d.top_k = d.moe_inter = d.shared_inter = 0;
    const bool qwen38_cells = d.hidden == 5120 && d.dense_inter == 17408;   // Qwen3.8-27B's gate||up / down
    d.dense_gu_s = qwen38_cells ? 8 : 1;
    d.dense_dn_s = qwen38_cells ? 4 : 8;   // down at out_proj's S8 (its tp half S4, the crossing's kTpOutS)
    d.ple_layer = Qwen4ExpDesc::kNoPle;
  } else {
    d.dense_inter = 0;
    d.experts = need_u32(d, t, "num_experts");
    d.top_k = need_u32(d, t, "num_experts_per_tok");
    d.moe_inter = need_u32(d, t, "moe_intermediate_size");
    d.shared_inter = need_u32(d, t, "shared_expert_intermediate_size");
    d.ple_layer = ple_layer_of(d, t);
  }
  if (d.has_ple()) {
    d.ngram = need_u32(d, t, "ngram_size");
    d.ple_dilation = d.ngram;
    d.ple_heads = (d.ngram - 1) * need_u32(d, t, "heads_per_ngram");
    if (d.ple_heads == 0 || need_u32(d, t, "ple_embed_dim") % d.ple_heads != 0)
      bad(d, "'ple_embed_dim' is not a whole number of dims for each of the (ngram_size - 1) x heads_per_ngram heads");
    d.ple_dim = need_u32(d, t, "ple_embed_dim") / d.ple_heads;
    d.ple_conv_taps = need_u32(d, t, "ple_conv_kernel_size");
    d.ple_pad = need_u32(d, t, "make_ngram_vocab_size_divisible_by");
    d.ple_eos = eos_of(d, t);
    d.ple_base = need_u32(d, t, "ngram_vocab_size_base");
    if (const common::json::Value* s = t.find("seed"); s && s->is_number()) d.ple_seed = uint64_t(s->num());
  } else {
    d.ngram = d.ple_dilation = d.ple_heads = d.ple_dim = d.ple_conv_taps = d.ple_pad = d.ple_eos = 0;
    d.ple_base = d.ple_seed = 0;
  }
  if (t.find("mtp_num_hidden_layers")) d.mtp_layers = need_u32(d, t, "mtp_num_hidden_layers");
  // the loader reads mtp.layers.0 only: a second head layer would leave every draft step on the first
  if (d.mtp_layers > 1) bad(d, "'mtp_num_hidden_layers' is above 1 (the engine runs one MTP layer)");
  const uint32_t n = need_u32(d, t, "num_hidden_layers");
  if (d.has_ple() && n < d.ple_layer + 1)
    bad(d, "'num_hidden_layers' is " + std::to_string(n) + ": a checkpoint (or a synthetic prefix) keeps the PLE layer " +
               std::to_string(d.ple_layer));
  d.layers = n;
  d.qsa_layer = layer_kinds(d, t, n);
  if (d.model_type == fn.model_type &&
      (d.hidden != fn.hidden || d.idx_heads != fn.idx_heads || d.experts != fn.experts || d.q_heads != fn.q_heads ||
       d.layers > fn.layers || !d.has_ple() || d.gate_silu))
    d.name = d.model_type;   // a qwen4_exp at other widths: the capture names its shape set
  d.forms = forms;
  check_qwen4exp_config(d, config);
  return d;
}

}  // namespace model
