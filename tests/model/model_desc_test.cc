// the model descriptor, and a real Qwen3.8 export's config.json held to it (tests/loader/ct/). Host-only (no device, no
// checkpoint).
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>
#include "check.h"
#include "common/json.h"
#include "loader/small_layout.h"
#include "model/model_desc.h"

namespace {

using model::LayerKind;
using model::LinearId;
using model::ModelDesc;

// Layer-kind counts and the FA pattern, from the descriptor's own layer list.
void check_layers(const ModelDesc& d) {
  const auto layers = d.layer_descs();
  CHECK_EQ(layers.size(), size_t(d.layers));
  CHECK_EQ(d.gdn_layers + d.fa_layers, d.layers);
  uint32_t gdn = 0, fa = 0;
  for (uint32_t i = 0; i < layers.size(); ++i) {
    CHECK_EQ(layers[i].index, i);
    const bool is_fa = i % 4 == 3;
    CHECK(layers[i].kind == (is_fa ? LayerKind::FA : LayerKind::GDN));
    CHECK_EQ(ModelDesc::is_fa(i), is_fa);
    (is_fa ? fa : gdn)++;
    CHECK_EQ(layers[i].linears.size(), size_t(is_fa ? 4 : 5));
    CHECK(layers[i].linears[layers[i].linears.size() - 2].id == LinearId::GateUp);
    CHECK(layers[i].linears.back().id == LinearId::Down);
  }
  CHECK_EQ(gdn, d.gdn_layers);
  CHECK_EQ(fa, d.fa_layers);
  // The MLP rows follow the intermediate size: gate||up is 2 x I wide, down reads I.
  CHECK_EQ(d.shape(LinearId::GateUp).N, 2 * d.intermediate);
  CHECK_EQ(d.shape(LinearId::Down).K, d.intermediate);
  // every other row follows the descriptor's shapes.
  CHECK_EQ(d.gdn_conv_dim(), (2 * d.gdn_k_heads + d.gdn_v_heads) * 128u);
  CHECK_EQ(d.gdn_value_dim(), d.gdn_v_heads * 128u);
  CHECK_EQ(d.gdn_qkvz_n(), d.gdn_conv_dim() + d.gdn_value_dim());
  CHECK_EQ(d.gdn_ab_n(), 2 * d.gdn_v_heads);
  CHECK_EQ(d.fa_q_proj_n(), 2 * d.fa_q_heads * 256u);   // q || the output gate, per head
  CHECK_EQ(d.fa_kv_n(), d.fa_kv_heads * 256u);
  CHECK_EQ(d.fa_qkv_n(), d.fa_q_proj_n() + 2 * d.fa_kv_n());
  CHECK_EQ(d.fa_value_dim(), d.fa_q_heads * 256u);
  CHECK_EQ(d.fa_gqa() * d.fa_kv_heads, d.fa_q_heads);
  CHECK_EQ(d.shape(LinearId::QkvZ).K, d.hidden);
  CHECK_EQ(d.shape(LinearId::QkvZ).N, d.gdn_qkvz_n());
  CHECK_EQ(d.shape(LinearId::AB).K, d.hidden);
  CHECK_EQ(d.linear(LinearId::AB).pad_n, d.gdn_ab_n());
  CHECK(d.shape(LinearId::AB).N >= d.gdn_ab_n());
  // a||b in the checkpoint's form. Bf16 is the table row itself (nothing about
  // a bf16 a||b moved); the int4 row keeps its contract - K hidden, the same two parts, the
  // same padded N (ab_out / AB_STRIDE) - as an S 1 GEMV writing ab_out directly.
  CHECK(&d.ab(model::WeightKind::Bf16) == &d.linear(LinearId::AB));
  CHECK(d.linear(LinearId::AB).kind == model::WeightKind::Bf16);
  const model::FusedLinear& ab4 = d.ab(model::WeightKind::Int4);
  CHECK(ab4.id == LinearId::AB && ab4.kind == model::WeightKind::Int4 &&
        ab4.fuse == model::Fuse::Concat);
  CHECK(ab4.parts == d.linear(LinearId::AB).parts);
  CHECK_EQ(ab4.pad_n, d.gdn_ab_n());
  CHECK_EQ(ab4.shape.K, d.hidden);
  CHECK_EQ(ab4.shape.N, d.shape(LinearId::AB).N);
  CHECK_EQ(ab4.shape.S, uint32_t(1));
  CHECK_EQ(ab4.shape.layout, uint32_t(1));
  bool int8_refused = false;
  try {
    (void)d.ab(model::WeightKind::Int8);
  } catch (const std::invalid_argument&) {
    int8_refused = true;
  }
  CHECK(int8_refused);
  CHECK_EQ(d.shape(LinearId::OutProj).K, d.gdn_value_dim());
  CHECK_EQ(d.shape(LinearId::OutProj).N, d.hidden);
  CHECK_EQ(d.shape(LinearId::GateUp).K, d.hidden);
  CHECK_EQ(d.shape(LinearId::Down).N, d.hidden);
  CHECK_EQ(d.shape(LinearId::Qkv).K, d.hidden);
  CHECK_EQ(d.shape(LinearId::Qkv).N, d.fa_qkv_n());
  CHECK_EQ(d.shape(LinearId::OProj).K, d.fa_value_dim());
  CHECK_EQ(d.shape(LinearId::OProj).N, d.hidden);
  CHECK_EQ(d.shape(LinearId::LmHead).K, d.hidden);
  CHECK_EQ(d.shape(LinearId::LmHead).N, model::Qwen35::kVocab);
  for (model::WeightKind k :
       {model::WeightKind::Bf16, model::WeightKind::Int4, model::WeightKind::Int8})
    CHECK_EQ(d.lm_head(k).shape.K, d.hidden);
  // The small-tensor tables follow the shapes and tile the descriptor's blocks.
  const loader::SmallLayout sl = d.small_layout();
  CHECK_EQ(sl.norms_off_post, size_t(d.hidden) * 4);
  CHECK_EQ(sl.gdn_off_nega, size_t(d.gdn_conv_dim()) * 4 * 4);
  CHECK_EQ(sl.final_norm_bytes, size_t(d.hidden) * 4);
  for (const model::LayerDesc& ld : {layers[0], layers[3]}) {
    size_t norms_b = 0, kind_b = 0;
    for (const auto& t : ld.small_tensors)
      (t.block == model::SmallBlock::Norms ? norms_b : kind_b) +=
          size_t(t.elems) * (t.bake == model::SmallBake::PlainBf16 ? 2 : 4);
    CHECK_EQ(norms_b, sl.norms_block_bytes);
    CHECK_EQ(kind_b, ld.kind == LayerKind::FA ? loader::kFaBlockBytes : sl.gdn_block_bytes);
  }
  CHECK_EQ(layers[0].small_tensors[0].elems, d.hidden);
  CHECK_EQ(layers[0].small_tensors[1].offset, uint32_t(sl.norms_off_post));
  CHECK_EQ(layers[0].small_tensors[2].elems, d.gdn_conv_dim() * 4u);   // conv1d [C][1][4]
  CHECK_EQ(layers[0].small_tensors[3].elems, d.gdn_v_heads);            // A_log
  CHECK_EQ(layers[0].small_tensors[3].offset, uint32_t(sl.gdn_off_nega));
  CHECK_EQ(layers[0].small_tensors[4].elems, d.gdn_v_heads);            // dt_bias
  CHECK_EQ(layers[0].small_tensors[4].offset, uint32_t(sl.gdn_off_dtbias));
  CHECK_EQ(layers[0].small_tensors[5].offset, uint32_t(sl.gdn_off_gated_norm));
  CHECK_EQ(layers[3].small_tensors[0].elems, d.hidden);
  // Every shape is kernel-legal: N%64, K%64, S | K/64; and the
  // 1024-column slab / 1024-blocked Hadamard alignment holds.
  for (size_t i = 0; i < model::kLinearCount; ++i) {
    const auto& s = d.shape(static_cast<LinearId>(i));
    CHECK_EQ(s.N % 64, uint32_t(0));
    CHECK_EQ(s.K % 64, uint32_t(0));
    CHECK_EQ((s.K / 64) % s.S, uint32_t(0));
  }
  // The prefill slab / 1024-blocked Hadamard alignment.
  CHECK_EQ(d.intermediate % 1024, uint32_t(0));
}

// Qwen3.8's shapes (unchanged).
void check_qwen38_shapes(const ModelDesc& d) {
  CHECK_EQ(d.hidden, uint32_t(5120));
  CHECK_EQ(d.fa_q_heads, uint32_t(24));
  CHECK_EQ(d.fa_kv_heads, uint32_t(4));
  CHECK_EQ(d.gdn_k_heads, uint32_t(16));
  CHECK_EQ(d.gdn_v_heads, uint32_t(48));
  CHECK_EQ(d.gdn_conv_dim(), uint32_t(10240));
  CHECK_EQ(d.gdn_value_dim(), uint32_t(6144));
  CHECK_EQ(d.gdn_qkvz_n(), uint32_t(16384));
  CHECK_EQ(d.gdn_ab_n(), uint32_t(96));
  CHECK_EQ(d.fa_q_proj_n(), uint32_t(12288));
  CHECK_EQ(d.fa_qkv_n(), uint32_t(14336));
  CHECK_EQ(d.fa_value_dim(), uint32_t(6144));
  CHECK_EQ(d.fa_gqa(), uint32_t(6));
  CHECK(!d.tied_embeddings);
  CHECK_EQ(d.mtp_intermediate, uint32_t(17408));
  CHECK_EQ(d.mtp_checkpoint_bytes(), size_t(849398784));    // docs/03-models.md: 0.849 GB
  CHECK_EQ(d.mtp_checkpoint_tensors(), size_t(15));
  const loader::SmallLayout sl = d.small_layout();
  const loader::SmallLayout& q = loader::kQwen38Small;
  CHECK_EQ(sl.norms_off_post, q.norms_off_post);
  CHECK_EQ(sl.norms_block_bytes, q.norms_block_bytes);
  CHECK_EQ(sl.gdn_off_nega, q.gdn_off_nega);
  CHECK_EQ(sl.gdn_off_dtbias, q.gdn_off_dtbias);
  CHECK_EQ(sl.gdn_off_gated_norm, q.gdn_off_gated_norm);
  CHECK_EQ(sl.gdn_block_bytes, q.gdn_block_bytes);
  CHECK_EQ(sl.final_norm_bytes, q.final_norm_bytes);
  // The kernel-name suffixes are empty: every Qwen3.8 binary keeps its name.
  CHECK_EQ(d.hidden_suffix(), std::string());
  CHECK_EQ(d.gdn_suffix(), std::string());
  CHECK_EQ(d.fa_suffix(), std::string());
}

}  // namespace

int main() {
  const ModelDesc& q = model::qwen38();
  CHECK_EQ(q.architecture, std::string("Qwen3_5ForConditionalGeneration"));
  CHECK_EQ(q.layers, uint32_t(64));
  CHECK_EQ(q.gdn_layers, uint32_t(48));
  CHECK_EQ(q.fa_layers, uint32_t(16));
  CHECK_EQ(q.intermediate, uint32_t(17408));
  CHECK_EQ(q.intermediate_suffix(), std::string());
  check_layers(q);
  check_qwen38_shapes(q);
  // Qwen3.8's MLP rows are exactly the production map.
  CHECK_EQ(q.shape(LinearId::GateUp).N, uint32_t(34816));
  CHECK_EQ(q.shape(LinearId::GateUp).S, uint32_t(8));
  CHECK_EQ(q.shape(LinearId::Down).K, uint32_t(17408));
  CHECK_EQ(q.shape(LinearId::Down).S, uint32_t(4));
  CHECK(&model::desc_for_architecture("Qwen3_5ForConditionalGeneration") == &q);

  CHECK_EQ(q.doc_w, 15.519e9);
  CHECK_EQ(q.vocab_used, model::Qwen35::kVocabUsed);

  // The FFN's partials for the next residual fold: the dense down's S.
  CHECK_EQ(q.ffn_fold_s(), uint32_t(4));
  model::require_loadable(q);
  // Ornith 1.5 35B-A3B (the Qwen3.5 MoE) is refused by name, with the one line b70-serve / b70-decode print.
  bool moe_refused = false;
  try {
    model::desc_for_architecture("Qwen3_5MoeForConditionalGeneration");
  } catch (const std::runtime_error& e) {
    moe_refused = std::string(e.what()) == model::kQwen35MoeRefusal;
  }
  CHECK(moe_refused);

  // An unknown architecture throws, naming it and the supported one.
  bool threw = false;
  try {
    model::desc_for_architecture("LlamaForCausalLM");
  } catch (const std::runtime_error& e) {
    const std::string w = e.what();
    threw = w.find("LlamaForCausalLM") != std::string::npos &&
            w.find("Qwen3_5ForConditionalGeneration") != std::string::npos;
  }
  CHECK(threw);
  // Agnes 3.0 Flash's architecture is refused by name.
  bool agnes_refused = false;
  try {
    model::desc_for_architecture("AgnesForConditionalGeneration");
  } catch (const std::runtime_error& e) {
    const std::string w = e.what();
    agnes_refused = w.find("Agnes 3.0 Flash") != std::string::npos && w.find("not supported") != std::string::npos;
  }
  CHECK(agnes_refused);

  // config.json: a real export passes; one GDN width off is refused naming the key and both values.
  static constexpr char kConfig[] = {
#embed "../loader/ct/redhatai-qwen3.8-27b-int4.config.json" suffix(, 0)
  };
  std::string config = kConfig;
  model::check_qwen38_config(q, common::json::parse(config));
  const std::string heads = "\"linear_num_value_heads\": 48";
  const size_t at = config.find(heads);
  CHECK(at != std::string::npos);
  config.replace(at, heads.size(), "\"linear_num_value_heads\": 32");
  bool width_refused = false;
  try {
    model::check_qwen38_config(q, common::json::parse(config));
  } catch (const std::runtime_error& e) {
    width_refused =
        std::string(e.what()).find("'linear_num_value_heads' is 32, the descriptor says 48") != std::string::npos;
  }
  CHECK(width_refused);

  std::puts("model_desc_test OK");
  return 0;
}
