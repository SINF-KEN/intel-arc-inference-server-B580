#include "model/dflash.h"

#include <optional>
#include <stdexcept>
#include <string>

#include "common/json_reflect.h"

// dflash.cc - the drafter's config.json read as tools/oracle/dflash_ref.py's `config_from_dict` reads it (the port's
// line references are to vLLM's qwen3_dflash.py / qwen3_dflash2.py at 96b0efe6b0), with the refusals model/dflash.h
// lists. Every throw names the key.
namespace model {
namespace {

using common::json::Value;

[[noreturn]] void refuse(const std::string& what) { throw std::runtime_error("DFlash drafter config: " + what); }

const Value* opt(const Value& o, const char* key) {
  if (!o.is_object()) return nullptr;
  const Value* v = o.find(key);
  return v && !v->is_null() ? v : nullptr;
}
uint32_t u32(const Value& o, const char* key) {
  const Value* v = opt(o, key);
  if (!v || !v->is_number() || v->num() < 0 || v->num() != double(uint32_t(v->num())))
    refuse(std::string(key) + " missing or not a non-negative integer");
  return uint32_t(v->num());
}
double num_or(const Value& o, const char* key, double dflt) {
  const Value* v = opt(o, key);
  if (!v) return dflt;
  if (!v->is_number()) refuse(std::string(key) + " is not a number");
  return v->num();
}
bool bool_or(const Value& o, const char* key, bool dflt) {
  const Value* v = opt(o, key);
  if (!v) return dflt;
  if (!v->is_bool()) refuse(std::string(key) + " is not a boolean");
  return v->boolean();
}

constexpr const char* kSliding = "sliding_attention";

// The keys config_from_dict holds to one value (common::json::expect): each may be absent, the default it is held to.
struct FixedKeys {
  std::string hidden_act = "silu";
  bool attention_bias = false;
};
struct RopeKeys {   // rope_parameters
  std::string rope_type = "default";
  double partial_rotary_factor = 1.0;
};
// The widths config_from_dict reads into the descriptor, in its order (common::json::read): a member without an
// initializer is required, the rest keep their default when absent or null.
struct WidthKeys {
  uint32_t num_hidden_layers, hidden_size, num_attention_heads, num_key_value_heads;
  std::optional<uint32_t> head_dim;   // absent: hidden_size / num_attention_heads
  uint32_t intermediate_size, vocab_size;
  std::optional<uint32_t> draft_vocab_size;   // held to vocab_size
  double rms_norm_eps = 1e-6;
  bool is_neox_style = true;
  uint32_t num_target_layers = 0;   // 0: not stated
};
// dflash_config's DFlash 2 keys.
struct Dflash2Keys {
  uint32_t conv_group_size, conv_kernel_size, selector_rank, selector_top_k;
  double input_embedding_scale = 1.0, output_multiplier = 1.0, final_logit_softcapping = 0.0;
};

}  // namespace

bool is_dflash_architecture(const std::string& a) {
  return a == "DFlashDraftModel" || a == "DFlash2DraftModel" || a == kDSparkArchitecture || a == kDSpineArchitecture;
}

bool DFlashDesc::all_sliding() const {
  for (uint32_t w : window)
    if (w == 0) return false;
  return !window.empty();
}
uint32_t DFlashDesc::max_window() const {
  uint32_t m = 0;
  for (uint32_t w : window) m = w > m ? w : m;
  return m;
}

namespace {
// The vLLM forms' body (config_from_dict): DFlash / DFlash 2.
DFlashDesc vllm_desc_from_config(const Value& c, const std::string& architecture);
DFlashDesc dspark_desc_from_config(const Value& c);
DFlashDesc dspine_desc_from_config(const Value& c);
}  // namespace

DFlashDesc dflash_desc_from_config(const Value& c) {
  if (!c.is_object()) refuse("config.json is not an object");
  const Value* arch = opt(c, "architectures");
  if (!arch || !arch->is_array() || arch->arr().empty() || !arch->arr()[0].is_string() ||
      !is_dflash_architecture(arch->arr()[0].str()))
    refuse("architectures[0] must be DFlashDraftModel, DFlash2DraftModel, DSparkDraftModel or DSpineDraftModel");
  if (arch->arr()[0].str() == kDSparkArchitecture) return dspark_desc_from_config(c);
  if (arch->arr()[0].str() == kDSpineArchitecture) return dspine_desc_from_config(c);
  return vllm_desc_from_config(c, arch->arr()[0].str());
}

namespace {
DFlashDesc vllm_desc_from_config(const Value& c, const std::string& architecture) {
  DFlashDesc d;
  d.architecture = architecture;
  // Accepted quantised drafters: AutoRound/GPTQ int4 (DFlashCheckpoint) or Muse's fractional_q4 g256.
  if (const Value* qc = opt(c, "quantization_config")) {
    const Value* m = qc->is_object() ? opt(*qc, "quant_method") : nullptr;
    if (!m || !m->is_string() ||
        (m->str() != "auto-round" && m->str() != "gptq" && m->str() != "fractional_q4"))
      refuse("quantization_config: a quantised drafter is one of our formats only as an AutoRound int4 export "
             "(quant_method auto-round or gptq) or fractional_q4 - else load the bf16 drafter (it is quantised to "
             "int8 at load)");
    if (m->str() == "fractional_q4") {
      if (u32(*qc, "bits") != 4 || u32(*qc, "group_size") != 256)
        refuse("quantization_config: fractional_q4 drafter requires bits=4 and group_size=256");
    }
  }
  // dc = eagle_config, overlaid by dflash_config (config_from_dict).
  Value::Object dco;
  for (const char* k : {"eagle_config", "dflash_config"})
    if (const Value* v = opt(c, k)) {
      if (!v->is_object()) refuse(std::string(k) + " is not an object");
      for (const auto& [kk, vv] : v->obj()) dco[kk] = vv;
    }
  const Value dc = Value::make_obj(dco);
  d.version = (d.architecture.find("DFlash2") != std::string::npos || dc.find("selector_rank") ||
               dc.find("conv_kernel_size"))
                  ? 2
                  : 1;
  const auto fail = [](const std::string& what) { refuse(what); };
  common::json::expect(c, FixedKeys{}, fail);
  if (const Value* rp = opt(c, "rope_parameters")) {
    if (rp->is_object()) common::json::expect(*rp, RopeKeys{}, fail);
    d.theta = num_or(*rp, "rope_theta", num_or(c, "rope_theta", 1e6));
  } else {
    d.theta = num_or(c, "rope_theta", 1e6);
  }
  if (bool_or(dc, "sample_from_anchor", false)) refuse("sample_from_anchor=true is not DFlash");
  if (!bool_or(dc, "use_aux_hidden_state", bool_or(c, "use_aux_hidden_state", true)))
    refuse("use_aux_hidden_state=false (no fc) is not supported");
  if (opt(dc, "attention_value_scale")) refuse("attention_value_scale is not supported");
  if (bool_or(dc, "attention_sink_bias", bool_or(c, "add_swa_attention_sink_bias", false)))
    refuse("attention_sink_bias is not supported");
  // Ripple-65B's DFlash2 drafter lists its last (full) layer here; the DFlash kernels rotate every layer.
  if (const Value* nr = opt(c, "no_rope_layers")) {
    if (!nr->is_array()) refuse("no_rope_layers is not a list");
    if (!nr->arr().empty()) refuse("no_rope_layers: a drafter layer without RoPE is not supported");
  }

  const WidthKeys widths = common::json::read<WidthKeys>(c, fail);
  d.layers = widths.num_hidden_layers;
  d.hidden = widths.hidden_size;
  d.q_heads = widths.num_attention_heads;
  d.kv_heads = widths.num_key_value_heads;
  d.head_dim = widths.head_dim ? *widths.head_dim : (d.q_heads ? d.hidden / d.q_heads : 0);
  d.inter = widths.intermediate_size;
  d.vocab = widths.vocab_size;
  if (widths.draft_vocab_size && *widths.draft_vocab_size != d.vocab)
    refuse("draft_vocab_size != vocab_size: a drafter vocabulary of its own (d2t) is not supported");
  if (d.layers == 0 || d.hidden == 0 || d.q_heads == 0 || d.kv_heads == 0 || d.head_dim == 0 || d.inter == 0 ||
      d.vocab == 0)
    refuse("a zero width (num_hidden_layers / hidden_size / heads / head_dim / intermediate_size / vocab_size)");
  if (d.q_heads % d.kv_heads) refuse("num_attention_heads must be a multiple of num_key_value_heads");
  if (d.head_dim % 2) refuse("head_dim must be even (RoPE pairs)");
  d.eps = float(widths.rms_norm_eps);
  d.neox = widths.is_neox_style;
  d.num_target_layers = widths.num_target_layers;

  d.block = u32(dc, "block_size");
  if (d.block < 2) refuse("block_size must be at least 2 (an anchor and a mask row)");
  if (opt(dc, "mask_token_id"))
    d.mask_id = u32(dc, "mask_token_id");
  else
    d.mask_id = u32(c, "mask_token_id");
  const Value* ids = opt(dc, "target_layer_ids");
  if (!ids || !ids->is_array() || ids->arr().empty()) refuse("dflash_config.target_layer_ids missing");
  for (const Value& v : ids->arr()) {
    if (!v.is_number() || v.num() < 0) refuse("target_layer_ids holds a non-integer");
    const uint32_t i = uint32_t(v.num());
    if (!d.taps.empty() && i <= d.taps.back())
      refuse("target_layer_ids must be strictly increasing (the aux capture order)");
    d.taps.push_back(i);
  }

  // resolve_layer_attention (qwen3_dflash.py:119) and _dflash_layer_causal (:85), per layer.
  const Value* lt = opt(c, "layer_types");
  if (lt && (!lt->is_array() || lt->arr().size() != d.layers)) refuse("layer_types must list every layer");
  const bool use_swa = bool_or(dc, "use_swa", false);
  bool any_sliding = false;
  if (lt)
    for (const Value& t : lt->arr()) any_sliding |= t.is_string() && t.str() == kSliding;
  for (uint32_t i = 0; i < d.layers; ++i) {
    const bool is_sl = lt && lt->arr()[i].is_string() && lt->arr()[i].str() == kSliding;
    const bool sliding = (!lt || (use_swa && !any_sliding)) ? use_swa : is_sl;
    uint32_t w = 0;
    if (sliding) {
      if (opt(dc, "swa_window_size"))
        w = u32(dc, "swa_window_size");
      else if (opt(c, "sliding_window"))
        w = u32(c, "sliding_window");
      else
        refuse("a sliding layer needs dflash_config.swa_window_size or sliding_window");
      if (w == 0) refuse("sliding_window must be positive");
    }
    d.window.push_back(w);
    bool causal;
    if (const Value* ic = opt(c, "is_causal")) {
      if (!ic->is_bool()) refuse("is_causal is not a boolean");
      causal = ic->boolean();
    } else if (const Value* dcc = opt(dc, "causal")) {
      if (!dcc->is_bool()) refuse("dflash_config.causal is not a boolean");
      causal = dcc->boolean();
    } else {
      causal = lt ? is_sl : false;
    }
    d.causal.push_back(causal);
  }

  if (d.v2()) {
    const Dflash2Keys k = common::json::read<Dflash2Keys>(dc, fail);
    d.conv_group = k.conv_group_size;
    d.conv_taps = k.conv_kernel_size;
    d.sel_rank = k.selector_rank;
    d.sel_top_k = k.selector_top_k;
    if (d.conv_group == 0 || d.hidden % d.conv_group) refuse("conv_group_size must divide hidden_size");
    if (d.conv_taps == 0) refuse("conv_kernel_size must be positive");
    if (d.sel_rank == 0 || d.sel_top_k == 0) refuse("selector_rank / selector_top_k must be positive");
    d.in_scale = float(k.input_embedding_scale);
    d.out_mult = float(k.output_multiplier);
    d.softcap = float(k.final_logit_softcapping);
    if (const Value* m = opt(dc, "selector_softcap_mode")) {
      if (!m->is_string() || (m->str() != "before_correction" && m->str() != "after_correction"))
        refuse("selector_softcap_mode must be before_correction or after_correction");
      d.softcap_after = m->str() == "after_correction";
    }
  } else {
    d.out_mult = float(num_or(c, "logit_scale", 1.0));
  }
  if (!(d.out_mult > 0.0f)) refuse("output_multiplier / logit_scale must be positive (the top-k order)");
  if (d.softcap < 0.0f) refuse("final_logit_softcapping must not be negative");
  return d;
}

// Kolibri DSpark: the speculators form (algos.py update_dspark) - the layer config flattened to the top level and the
// DSpark keys mapped into the dflash_config vllm_desc_from_config reads (taps = aux ids - 1), then the DSpark fields.
DFlashDesc dspark_desc_from_config(const Value& c) {
  const Value* tl = opt(c, "transformer_layer_config");
  if (!tl || !tl->is_object()) refuse("transformer_layer_config missing: a DSpark drafter is a speculators checkpoint");
  if (opt(c, "quantization_config") || opt(*tl, "quantization_config"))
    refuse("quantization_config: the DSpark drafter runs in bf16 (an int8 / int4 drafter is a later step)");
  const Value* sfa = opt(c, "sample_from_anchor");
  if (!sfa || !sfa->is_bool() || !sfa->boolean())
    refuse("sample_from_anchor must be true (anchor-as-first-prediction; the fill-in form is not built)");
  if (const Value* t = opt(c, "markov_head_type"); t && (!t->is_string() || t->str() != "vanilla"))
    refuse("markov_head_type must be vanilla (the first-order Markov bias)");
  if (bool_or(c, "sliding_window_non_causal", false))
    refuse("sliding_window_non_causal=true: the DSpark kernels attend causally inside the block");
  if (bool_or(c, "tie_word_embeddings", false) || bool_or(*tl, "tie_word_embeddings", false))
    refuse("tie_word_embeddings: the drafter shares the target's untied embedding and lm_head");
  const uint32_t rank = u32(c, "markov_rank");
  if (rank == 0) refuse("markov_rank 0 (no Markov head) is DFlash, not DSpark");
  Value::Object o = tl->obj();
  if (const Value* dv = opt(c, "draft_vocab_size")) o["draft_vocab_size"] = *dv;
  Value::Object dc;
  dc["block_size"] = Value::make_num(u32(c, "block_size"));
  dc["mask_token_id"] = Value::make_num(u32(c, "mask_token_id"));
  const Value* aux = opt(c, "aux_hidden_state_layer_ids");
  if (!aux || !aux->is_array() || aux->arr().empty()) refuse("aux_hidden_state_layer_ids missing");
  // update_dspark's `aux - 1`: the input of target layer `aux` is the output of layer aux - 1. It assumes the
  // aleph-alpha plugin captures Kolibri's aux states as vLLM's own models do.
  Value::Array taps;
  for (const Value& v : aux->arr()) {
    if (!v.is_number() || v.num() < 1 || v.num() != double(uint32_t(v.num())))
      refuse("aux_hidden_state_layer_ids holds a value below 1 (each is the input of a target layer: tap = id - 1)");
    taps.push_back(Value::make_num(v.num() - 1));
  }
  dc["target_layer_ids"] = Value::make_arr(std::move(taps));
  o["dflash_config"] = Value::make_obj(std::move(dc));
  DFlashDesc d = vllm_desc_from_config(Value::make_obj(std::move(o)), kDSparkArchitecture);
  if (const Value* th = opt(c, "target_hidden_size"); th && u32(c, "target_hidden_size") != d.hidden)
    refuse("target_hidden_size is not hidden_size: the drafter shares the target's embedding and head");
  d.form = DFlashForm::DSpark;
  d.sel_rank = rank;
  d.sel_top_k = 16;   // the Markov walk's candidates: the head's top 16 a row (vLLM's dspark_draft_topk at 16)
  if (bool_or(c, "enable_confidence_head", false))
    d.conf_in = d.hidden + (bool_or(c, "confidence_head_with_markov", false) ? rank : 0);
  return d;
}

// DSpine: config.py's checks (DraftConfig.from_dict), then block_size, the mask id and the taps mapped into the
// dflash_config vllm_desc_from_config reads (the DFlash v1 body), then the bridge's widths.
std::string str_or(const Value& o, const char* key, const std::string& dflt) {
  const Value* v = opt(o, key);
  if (!v) return dflt;
  if (!v->is_string()) refuse(std::string(key) + " is not a string");
  return v->str();
}
DFlashDesc dspine_desc_from_config(const Value& c) {
  const Value* dcp = opt(c, "dflash_config");
  if (!dcp || !dcp->is_object()) refuse("dflash_config missing: a DSpine drafter names its bridge there");
  const Value& dc = *dcp;
  if (!bool_or(dc, "draft_block_causal", false))
    refuse("dflash_config.draft_block_causal must be true (the block rows attend causally)");
  if (str_or(dc, "selected_prefix_decode_mode", "") != "serial")
    refuse("dflash_config.selected_prefix_decode_mode must be serial");
  if (bool_or(dc, "selected_prefix_terminal", false))
    refuse("dflash_config.selected_prefix_terminal must be false (the terminal write is disabled)");
  if (str_or(dc, "selected_prefix_feature_write_mode", "") != "independent")
    refuse("dflash_config.selected_prefix_feature_write_mode must be independent");
  if (!bool_or(dc, "selected_prefix_feature_writes", false))
    refuse("dflash_config.selected_prefix_feature_writes must be true (a write after every layer)");
  const uint32_t layers = u32(c, "num_hidden_layers");
  const Value* fl = opt(dc, "selected_prefix_feature_layers");
  if (!fl || !fl->is_array() || fl->arr().size() != layers)
    refuse("dflash_config.selected_prefix_feature_layers must list every layer");
  for (uint32_t i = 0; i < layers; ++i)
    if (!fl->arr()[i].is_number() || fl->arr()[i].num() != double(i + 1))
      refuse("dflash_config.selected_prefix_feature_layers must be 1 .. num_hidden_layers in order");
  const Value* br = opt(dc, "selected_prefix_code_bridge");
  if (!br || !br->is_object()) refuse("dflash_config.selected_prefix_code_bridge missing");
  const uint32_t code_size = u32(*br, "code_size"), rank = u32(*br, "rank");
  if (code_size == 0 || rank == 0) refuse("selected_prefix_code_bridge.code_size / rank must be positive");
  if (num_or(*br, "eps", 1e-6) != 1e-6)
    refuse("selected_prefix_code_bridge.eps is not 1e-6 (the bridge kernels bake it)");
  // The refinement's width: the last-write refine's and the second pass's head_topk, at least one named, all equal.
  uint32_t top_k = 0;
  const auto width = [&](uint32_t k, const char* where) {
    if (k == 0) refuse(std::string(where) + ".head_topk must be positive");
    if (top_k && k != top_k) refuse("the refinement widths (head_topk) disagree");
    top_k = k;
  };
  if (const Value* rf = opt(dc, "selected_prefix_last_write_refine")) {
    if (str_or(*rf, "kind", "") != "exact_sender" || u32(*rf, "version") != 1)
      refuse("selected_prefix_last_write_refine must be kind exact_sender, version 1");
    width(u32(*rf, "head_topk"), "selected_prefix_last_write_refine");
  }
  if (const Value* sp = opt(c, "code_bridge_second_pass")) {
    if (str_or(*sp, "mode", "") != "serial_table") refuse("code_bridge_second_pass.mode must be serial_table");
    if (u32(*sp, "first_exact") + 1 != layers)
      refuse("code_bridge_second_pass.first_exact must be the last layer (the table redoes its write only)");
    width(u32(*sp, "head_topk"), "code_bridge_second_pass");
  }
  if (top_k == 0) refuse("no refinement width: selected_prefix_last_write_refine or code_bridge_second_pass missing");

  Value::Object o = c.obj();
  Value::Object vdc;
  vdc["block_size"] = Value::make_num(u32(c, "block_size"));
  vdc["mask_token_id"] = Value::make_num(u32(dc, "mask_token_id"));
  const Value* ids = opt(dc, "target_layer_ids");
  if (!ids) refuse("dflash_config.target_layer_ids missing");
  vdc["target_layer_ids"] = *ids;
  o["dflash_config"] = Value::make_obj(std::move(vdc));
  DFlashDesc d = vllm_desc_from_config(Value::make_obj(std::move(o)), kDSpineArchitecture);
  d.form = DFlashForm::DSpine;
  d.code_size = code_size;
  d.sel_rank = rank;
  d.sel_top_k = top_k;
  return d;
}
}  // namespace

void check_dflash_target(const DFlashDesc& d, const ModelDesc& t, uint32_t target_vocab_rows) {
  check_dflash_target(d, DFlashTargetShape{t.name, t.layers, t.hidden, target_vocab_rows});
}

void check_dflash_target(const DFlashDesc& d, const DFlashTargetShape& t) {
  const uint32_t target_vocab_rows = t.vocab_rows;
  auto bad = [&](const std::string& what) {
    throw std::runtime_error("DFlash drafter does not fit the target " + t.name + ": " + what);
  };
  if (d.hidden != t.hidden)
    bad("hidden_size " + std::to_string(d.hidden) + " != the target's " + std::to_string(t.hidden) +
        " (the drafter shares its embedding and lm_head)");
  if (d.vocab != target_vocab_rows)
    bad("vocab_size " + std::to_string(d.vocab) + " != the target's lm_head rows " +
        std::to_string(target_vocab_rows));
  for (uint32_t i : d.taps)
    if (i >= t.layers)
      bad("target_layer_ids holds " + std::to_string(i) + ", the target has " + std::to_string(t.layers) +
          " layers");
  if (d.num_target_layers && d.num_target_layers != t.layers)
    bad("num_target_layers " + std::to_string(d.num_target_layers) + " != the target's " +
        std::to_string(t.layers));
  // A row of the shared embedding - not necessarily a token the tokenizer defines (a padded row past the
  // tokenizer's ids is legal).
  if (d.mask_id >= target_vocab_rows)
    bad("mask_token_id " + std::to_string(d.mask_id) + " is not a row of the target's embedding (< " +
        std::to_string(target_vocab_rows) + ")");
}

void check_dspark(const DFlashDesc& d) {
  auto bad = [](const std::string& what) {
    throw std::runtime_error("DSpark drafter: " + what + " - the drafter's kernels are built for intuit/Kolibri-1-dspark's "
                             "shapes (kernels::dflash::kDSpark)");
  };
  if (!d.dspark()) bad("architectures[0] is " + d.architecture + ", not DSparkDraftModel");
  if (d.hidden != 2560) bad("hidden_size " + std::to_string(d.hidden) + " is not 2560");
  if (d.q_heads != 20 || d.kv_heads != 4 || d.head_dim != 128)
    bad("heads " + std::to_string(d.q_heads) + " / " + std::to_string(d.kv_heads) + " x " + std::to_string(d.head_dim) +
        " are not 20 / 4 x 128");
  if (d.inter != 6144) bad("intermediate_size " + std::to_string(d.inter) + " is not 6144");
  if (d.taps.size() != 5) bad("aux_hidden_state_layer_ids holds " + std::to_string(d.taps.size()) + " layers, not 5");
  if (d.block != 8) bad("block_size " + std::to_string(d.block) + " is not 8");
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.window[l] != 2048)
      bad("layer " + std::to_string(l) + "'s sliding_window " + std::to_string(d.window[l]) + " is not 2048");
    if (!d.causal[l]) bad("layer " + std::to_string(l) + " is not causal");
  }
  if (d.sel_rank != 256) bad("markov_rank " + std::to_string(d.sel_rank) + " is not 256");
  if (d.eps != 1e-6f) bad("rms_norm_eps is not 1e-6 (df_prep bakes it)");
  if (d.vocab != 128000) bad("vocab_size " + std::to_string(d.vocab) + " is not 128000");
}

void check_flash_next_dflash(const DFlashDesc& d) {
  auto bad = [](const std::string& what) {
    throw std::runtime_error("Flash-Next DFlash drafter: " + what + " - the drafter's kernels are built for "
                             "incoai/Qwen3.8-Flash-Next-DFlash2's shapes (kernels::dflash::kFlashNext)");
  };
  if (d.dspark() || !d.v2()) bad("architectures[0] is " + d.architecture + ", not DFlash2DraftModel");
  if (d.hidden != 2560) bad("hidden_size " + std::to_string(d.hidden) + " is not 2560");
  if (d.q_heads != 32 || d.kv_heads != 8 || d.head_dim != 128)
    bad("heads " + std::to_string(d.q_heads) + " / " + std::to_string(d.kv_heads) + " x " + std::to_string(d.head_dim) +
        " are not 32 / 8 x 128");
  if (d.inter != 7680) bad("intermediate_size " + std::to_string(d.inter) + " is not 7680");
  if (d.taps != kFlashNextDflashTaps)
    bad("target_layer_ids are not 5, 15, 25, 35, 45 (the engine taps those layers)");
  if (d.block != 8) bad("block_size " + std::to_string(d.block) + " is not 8");
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.window[l] != 2048)
      bad("layer " + std::to_string(l) + "'s sliding_window " + std::to_string(d.window[l]) + " is not 2048");
    if (d.causal[l]) bad("layer " + std::to_string(l) + " is causal");
  }
  if (d.conv_group != 16 || d.conv_taps != 2) bad("the convolutions are not 16-wide groups of 2 taps");
  if (d.sel_rank != 256 || d.sel_top_k != 16) bad("the selector is not rank 256, top 16");
  if (d.eps != 1e-6f) bad("rms_norm_eps is not 1e-6 (df_prep bakes it)");
  if (d.vocab != 248320) bad("vocab_size " + std::to_string(d.vocab) + " is not 248320");
  if (d.mask_id != 248077) bad("mask_token_id " + std::to_string(d.mask_id) + " is not 248077");
}

void check_qwen4_moe_dflash(const DFlashDesc& d) {
  auto bad = [](const std::string& what) {
    throw std::runtime_error("Qwen4-35B-A3B DFlash drafter: " + what + " - the drafter's kernels are built for "
                             "RadixArk/Qwen4-35B-A3B-Dflash2's shapes (kernels::dflash::kQwen4Moe)");
  };
  if (d.dspark() || !d.v2()) bad("architectures[0] is " + d.architecture + ", not DFlash2DraftModel");
  if (d.hidden != 2048) bad("hidden_size " + std::to_string(d.hidden) + " is not 2048");
  if (d.q_heads != 16 || d.kv_heads != 2 || d.head_dim != 128)
    bad("heads " + std::to_string(d.q_heads) + " / " + std::to_string(d.kv_heads) + " x " + std::to_string(d.head_dim) +
        " are not 16 / 2 x 128");
  if (d.inter != 6144) bad("intermediate_size " + std::to_string(d.inter) + " is not 6144");
  if (d.taps != kQwen4MoeDflashTaps)
    bad("target_layer_ids are not 19, 23, 27, 31, 35 (the engine taps those layers)");
  if (d.block != 8) bad("block_size " + std::to_string(d.block) + " is not 8");
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.window[l] != 2048)
      bad("layer " + std::to_string(l) + "'s sliding_window " + std::to_string(d.window[l]) + " is not 2048");
    if (!d.causal[l]) bad("layer " + std::to_string(l) + " is not causal (is_causal true)");
  }
  if (d.conv_group != 16 || d.conv_taps != 2) bad("the convolutions are not 16-wide groups of 2 taps");
  if (d.sel_rank != 256 || d.sel_top_k != 16) bad("the selector is not rank 256, top 16");
  if (d.eps != 1e-6f) bad("rms_norm_eps is not 1e-6 (df_prep bakes it)");
  if (d.vocab != 248320) bad("vocab_size " + std::to_string(d.vocab) + " is not 248320");
  if (d.mask_id != 248077) bad("mask_token_id " + std::to_string(d.mask_id) + " is not 248077");
}

void check_inkling_dflash2(const DFlashDesc& d) {
  auto bad = [](const std::string& what) {
    throw std::runtime_error("Inkling DFlash 2 drafter: " + what + " - the drafter's kernels are built for "
                             "incoai/Inkling-2-Mini-DFlash2's shapes");
  };
  if (d.form != DFlashForm::Vllm || !d.v2()) bad("architectures[0] is " + d.architecture + ", not DFlash2DraftModel");
  if (d.hidden != 2304) bad("hidden_size " + std::to_string(d.hidden) + " is not Inkling's 2304");
  if (d.q_heads != 32 || d.kv_heads != 8 || d.head_dim != 128)
    bad("heads " + std::to_string(d.q_heads) + " / " + std::to_string(d.kv_heads) + " x " + std::to_string(d.head_dim) +
        " are not 32 / 8 x 128");
  if (d.inter != 6912) bad("intermediate_size " + std::to_string(d.inter) + " is not 6912");
  if (d.taps != std::vector<uint32_t>{5, 23, 41, 48})
    bad("target_layer_ids are not 5, 23, 41, 48 (the engine's four tap slots over Inkling's 48 layer visits)");
  if (d.num_target_layers && d.num_target_layers != 48)
    bad("num_target_layers " + std::to_string(d.num_target_layers) + " is not Inkling's 48 layer visits");
  if (!d.softcap_after || d.softcap != 30.0f)
    bad("the selector must apply final_logit_softcapping 30 after the correction (selector_softcap_mode "
        "after_correction)");
  if (d.block != 8) bad("block_size " + std::to_string(d.block) + " is not 8");
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.window[l] == 0 || d.window[l] > 2048)
      bad("layer " + std::to_string(l) + " is not sliding at most 2048 positions");
    if (d.causal[l]) bad("layer " + std::to_string(l) + " is causal");
  }
  if (d.conv_group != 16 || d.conv_taps != 2) bad("the convolutions are not 16-wide groups of 2 taps");
  if (d.sel_rank != 256 || d.sel_top_k != 16) bad("the selector is not rank 256, top 16");
  if (d.in_scale != 1.0f || d.out_mult != 1.0f) bad("input_embedding_scale and output_multiplier must be 1");
  if (d.eps != 1e-6f) bad("rms_norm_eps is not 1e-6 (the kernels bake it)");
  if (d.vocab != 201024) bad("vocab_size " + std::to_string(d.vocab) + " is not Inkling's 201024 embedding rows");
  if (d.mask_id >= 200058) bad("mask_token_id " + std::to_string(d.mask_id) + " is not a live token (below 200058)");
}

void check_muse_dflash2(const DFlashDesc& d) {
  auto bad = [](const std::string& what) {
    throw std::runtime_error("Muse Glimmer 1.5 DFlash 2 drafter: " + what +
                             " - the drafter's kernels are built for meta-models/Muse-Glimmer-1.5-30B-INT4-assistant");
  };
  if (d.form != DFlashForm::Vllm || !d.v2()) bad("architectures[0] is " + d.architecture + ", not DFlash2DraftModel");
  if (d.layers != 5) bad("num_hidden_layers " + std::to_string(d.layers) + " is not 5");
  if (d.hidden != 6656) bad("hidden_size " + std::to_string(d.hidden) + " is not Muse's 6656");
  if (d.q_heads != 32 || d.kv_heads != 8 || d.head_dim != 128)
    bad("heads " + std::to_string(d.q_heads) + " / " + std::to_string(d.kv_heads) + " x " +
        std::to_string(d.head_dim) + " are not 32 / 8 x 128");
  if (d.inter != 19968) bad("intermediate_size " + std::to_string(d.inter) + " is not 19968");
  if (d.taps != kMuseDflashTaps)
    bad("target_layer_ids are not 1, 13, 25, 37, 49 (the engine's five tap slots over Muse's 52 layers)");
  if (d.num_target_layers && d.num_target_layers != 52)
    bad("num_target_layers " + std::to_string(d.num_target_layers) + " is not Muse's 52 layers");
  if (d.block != 16) bad("block_size " + std::to_string(d.block) + " is not 16");
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.window[l] != 2048)
      bad("layer " + std::to_string(l) + "'s sliding_window " + std::to_string(d.window[l]) + " is not 2048");
    if (d.causal[l]) bad("layer " + std::to_string(l) + " is causal");
  }
  if (d.conv_group != 16 || d.conv_taps != 2) bad("the convolutions are not 16-wide groups of 2 taps");
  if (d.sel_rank != 256 || d.sel_top_k != 16) bad("the selector is not rank 256, top 16");
  if (d.in_scale != 1.0f || d.out_mult != 1.0f || d.softcap != 0.0f)
    bad("input_embedding_scale and output_multiplier must be 1 with no softcapping");
  if (d.eps != 1e-5f) bad("rms_norm_eps is not 1e-5 (the kernels bake it)");
  if (d.theta != 500000.0) bad("rope_theta is not 500000");
  if (d.vocab != 202048) bad("vocab_size " + std::to_string(d.vocab) + " is not Muse's 202048");
  if (d.mask_id != 201818) bad("mask_token_id " + std::to_string(d.mask_id) + " is not 201818");
}

void check_qwen38_dspine(const DFlashDesc& d) {
  auto bad = [](const std::string& what) {
    throw std::runtime_error("Qwen3.8-27B DSpine drafter: " + what + " - the drafter's kernels are built for "
                             "tencent/Qwen3.8-27B-DSpine-b16's shapes (kernels::dflash::kQwen38Spine)");
  };
  if (!d.dspine()) bad("architectures[0] is " + d.architecture + ", not DSpineDraftModel");
  if (d.layers != 5) bad("num_hidden_layers " + std::to_string(d.layers) + " is not 5");
  if (d.hidden != 5120) bad("hidden_size " + std::to_string(d.hidden) + " is not 5120");
  if (d.q_heads != 32 || d.kv_heads != 8 || d.head_dim != 128)
    bad("heads " + std::to_string(d.q_heads) + " / " + std::to_string(d.kv_heads) + " x " + std::to_string(d.head_dim) +
        " are not 32 / 8 x 128");
  if (d.inter != 17408) bad("intermediate_size " + std::to_string(d.inter) + " is not 17408");
  if (d.taps != kQwen38DSpineTaps) bad("target_layer_ids are not 1, 16, 31, 46, 61 (the engine taps those layers)");
  if (d.block != 16) bad("block_size " + std::to_string(d.block) + " is not 16");
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.window[l] != 8192)
      bad("layer " + std::to_string(l) + "'s sliding_window " + std::to_string(d.window[l]) + " is not 8192");
    if (!d.causal[l]) bad("layer " + std::to_string(l) + " is not causal (is_causal true)");
  }
  if (d.code_size != 1024 || d.sel_rank != 512) bad("the bridge is not code 1024, rank 512");
  if (d.sel_top_k != 16) bad("the refinement is not over the head's top 16");
  if (d.eps != 1e-6f) bad("rms_norm_eps is not 1e-6 (df_prep bakes it)");
  if (d.vocab != 248320) bad("vocab_size " + std::to_string(d.vocab) + " is not 248320");
  if (d.mask_id != 248070) bad("mask_token_id " + std::to_string(d.mask_id) + " is not 248070");
}

DFlashDesc dflash_tp_card_desc(const DFlashDesc& d) {
  if (d.q_heads % 2 || d.kv_heads % 2 || d.inter % 32 || (d.q_heads / 2 * d.head_dim) % 64 ||
      (d.kv_heads / 2 * d.head_dim) % 16)
    throw std::invalid_argument("model::dflash_tp_card_desc: " + std::to_string(d.q_heads) + " q / " +
                                std::to_string(d.kv_heads) + " kv heads and intermediate " + std::to_string(d.inter) +
                                " do not halve into whole tiles");
  DFlashDesc c = d;
  c.q_heads /= 2;
  c.kv_heads /= 2;
  c.inter /= 2;
  return c;
}

}  // namespace model
