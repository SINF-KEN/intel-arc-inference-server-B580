#pragma once
#include <array>
#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>
#include "common/json.h"
#include "loader/small_layout.h"
#include "model/qwen35.h"

// the per-model shape as data. What the supported
// checkpoints share - head dims, vocab, rotary, the per-layer linear order and
// the small tensors' names - stays `constexpr` in `model::Qwen35`. What differs
// is here, chosen by the loader from `config.json`'s `architectures[0]`:
//
//                     Qwen3.8-27B
//   architecture      Qwen3_5ForConditionalGeneration
//   layers            64 = 48 GDN + 16 FA
//   FA layers         l % 4 == 3
//   hidden            5120
//   FA q / kv heads   24 / 4 (GQA 6)
//   GDN k / v heads   16 / 48 (conv 10240)
//   FFN               dense 17408
//   tensor names      linear_attn. / self_attn.
//   max_len           any multiple of 256 up to config.json's max_position_embeddings
//                     (262144) that the memory plan fits on the card
//
// (desc_for_architecture refuses any other architecture, some with a message of their own.)
//
// Descriptors are process-lifetime singletons: hold them by reference/pointer.
namespace model {

bool is_inkling2_model_type(std::string_view type);

struct ModelDesc {
  std::string name;           // a short label for logs: "qwen3.8"
  std::string architecture;   // config.json's architectures[0]
  uint32_t layers = 0, gdn_layers = 0, fa_layers = 0;
  // the per-model widths (config.json hidden_size, num_attention_heads,
  // num_key_value_heads, linear_num_key_heads, linear_num_value_heads). The head
  // dims (256 FA, 128 GDN) are shared: model::Qwen35.
  uint32_t hidden = 0;
  uint32_t fa_q_heads = 0, fa_kv_heads = 0;
  uint32_t gdn_k_heads = 0, gdn_v_heads = 0;
  bool tied_embeddings = false;       // lm_head shares embed_tokens (none supported does)
  // The MTP head's MLP width: 17408 on Qwen3.8. 0 = no MTP head (a tensor-parallel card's descriptor).
  uint32_t mtp_intermediate = 0;
  // The MLP width the engine runs.
  uint32_t intermediate = 0;
  std::array<FusedLinear, kLinearCount> table{};   // indexed by LinearId ordinal
  // lm_head's int4 and int8 rows (the bf16 one is table[LmHead]); `lm_head(kind)`
  // picks. Per descriptor because K is the model's hidden size.
  FusedLinear lm_int4{}, lm_int8{};
  // The GDN a||b projection's int4 row (the bf16 one is table[AB]); `ab(kind)` picks.
  // Like lm_head, a||b's kind is a property of the CHECKPOINT, not of the model: Qwen3.8's
  // exports keep in_proj_a / in_proj_b bf16; a checkpoint may quantise them (int4 g64 sym). The loader classifies by
  // content (loader/ab.h) and the capture binds by the loaded weight's kind: gemv_bf16 for
  // the bf16 row, gemv.cl at S 1 for this one - both write fp32 [M][128] at ab_out, the
  // real 2 x v-heads columns zero-padded to 128 (gdn_step's AB_STRIDE). A separate member,
  // not a ninth table entry, for lm_int4's reason: LinearId::AB stays one ordinal and every
  // table walk (buffer sizes, the h8 scales, the variant names) sees the bf16 row.
  FusedLinear ab_int4{};
  // `W` with a bf16 lm_head: the bytes a decode step streams (int4 qweight +
  // scales + bf16 per-layer tensors + lm_head), the loader's 2% cross-check
  // (docs/13-loader.md). Qwen3.8: 15.519 GB (docs/03-models.md).
  double doc_w = 0;
  // The ids the tokenizer defines - the greedy argmax masks every lm_head row at or
  // above it (argmax.cl's VOCAB_USED). Qwen3.8: 248077 (Qwen35::kVocabUsed).
  uint32_t vocab_used = 0;
  // The per-layer non-GEMV tensors of each layer kind, in engine names - the
  // loader's single source of truth. Element counts and offsets follow
  // this descriptor's shapes (`small_layout()`); built with the descriptor.
  std::vector<SmallTensor> small_gdn, small_fa;
  // The int8 prompt pass launches its own binary of the GDN's intra-chunk stages, where one is built
  // (runtime::prefill::gdn_intra_variant). That binary rounds more than the bf16 pass's, so a model takes it only where
  // its loss is judged against fp32 references.
  bool gdn_intra_i8 = false;

  // the split-K width of the partials the FFN leaves for the next
  // residual fold (the next layer's input norm, or the final norm): the
  // down GEMV's S.
  uint32_t ffn_fold_s() const;
  // [GDN, GDN, GDN, FA] repeating - every supported model (`full_attention_interval`
  // / `global_attention_interval` 4).
  static bool is_fa(uint32_t layer) { return layer % 4 == 3; }

  // --- derived widths -------------------------------
  // GDN conv channels: q and k (k-heads each) plus v (v-heads), x 128. The z half
  // of the qkv||z GEMV does not go through the conv. Qwen3.8 10240.
  uint32_t gdn_conv_dim() const { return (2 * gdn_k_heads + gdn_v_heads) * Qwen35::kGdnHeadDim; }
  // v-heads x 128: z's width, out_proj's K, one token's gdn_o row. Qwen3.8 6144.
  uint32_t gdn_value_dim() const { return gdn_v_heads * Qwen35::kGdnHeadDim; }
  uint32_t gdn_qkvz_n() const { return gdn_conv_dim() + gdn_value_dim(); }   // 16384
  // a || b before the kernel's zero-pad: one decay and one beta per v-head. 96.
  uint32_t gdn_ab_n() const { return 2 * gdn_v_heads; }
  // q_proj with the output gate: q || gate per head, 2 x q-heads x 256. 12288.
  uint32_t fa_q_proj_n() const { return 2 * fa_q_heads * Qwen35::kFaHeadDim; }
  uint32_t fa_kv_n() const { return fa_kv_heads * Qwen35::kFaHeadDim; }      // k (or v): 1024
  uint32_t fa_qkv_n() const { return fa_q_proj_n() + 2 * fa_kv_n(); }       // 14336
  // q-heads x 256: o_proj's K, attn_out's row. Qwen3.8 6144.
  uint32_t fa_value_dim() const { return fa_q_heads * Qwen35::kFaHeadDim; }
  uint32_t fa_gqa() const { return fa_q_heads / fa_kv_heads; }   // q-heads per kv-head: 6
  // The per-layer small blocks' byte layout (loader/small_layout.h).
  loader::SmallLayout small_layout() const {
    return loader::make_small_layout(hidden, gdn_conv_dim(), gdn_v_heads);
  }
  const std::vector<SmallTensor>& small_tensors(LayerKind kind) const {
    return kind == LayerKind::FA ? small_fa : small_gdn;
  }
  // The MTP head's bf16 checkpoint bytes, from the shapes: fc [hidden][2 hidden],
  // q/k/v/o, the MLP at mtp_intermediate, five hidden-wide norms and q_norm / k_norm
  // (Qwen3.8: 15 tensors, 849,398,784 B, docs/03-models.md). The loader checks this figure only
  // when every head tensor is bf16.
  size_t mtp_checkpoint_bytes() const;
  // The head's checkpoint tensor count when every tensor is bf16: 15 (0 without a head).
  size_t mtp_checkpoint_tensors() const;

  // The table row. Throws std::out_of_range on kCount or a bad cast.
  // `linear(LmHead)` is the bf16 row (see Qwen35's history note); callers that
  // must honour the checkpoint use `lm_head(kind)`.
  const FusedLinear& linear(LinearId id) const;
  const GemvShape& shape(LinearId id) const { return linear(id).shape; }
  const FusedLinear& lm_head(WeightKind kind) const;
  // a||b's row for a checkpoint that ships in_proj_a / in_proj_b in `kind`: Bf16 is
  // table[AB] (the same object as linear(AB)), Int4 is ab_int4. Int8 throws.
  const FusedLinear& ab(WeightKind kind) const;
  // All `layers` layer descriptors, fully populated, in index order.
  std::vector<LayerDesc> layer_descs() const;

  // The suffix that kernels baking the intermediate size carry in their variant
  // names: "" at Qwen3.8's 17408 (so every Qwen3.8 binary keeps its name and its
  // command line), "_I<intermediate>" otherwise.
  std::string intermediate_suffix() const;
  // the suffixes of kernels that bake a model shape their name does not
  // otherwise carry (kernels.h, kernels::hidden_suffix / gdn_suffix / fa_suffix).
  // "" at Qwen3.8's shapes, so no existing binary is renamed.
  std::string hidden_suffix() const;   // "_D<hidden>"
  std::string gdn_suffix() const;      // "_GK<k-heads>V<v-heads>"
  std::string fa_suffix() const;       // "_Q<q-heads>KV<kv-heads>"
};

const ModelDesc& qwen38();
// tensor parallel over two cards (`--parallel tp`). How the two cards add their halves of a row-parallel
// linear (out_proj, o_proj, down) into the residual:
//   Slices  each card runs the linear at the one-card S / 2 over the one-card slice boundaries (card 0 slices
//           0 .. S/2 - 1, card 1 the rest) and sends its raw slices; both cards fold all S in one-card order, so
//           every output is BITWISE one card's;
//   Folded  each card runs the one-card S over its K half and sends one folded fp32 row (form); both
//           cards add card 0's row then card 1's - bitwise between the cards, judged against one card.
enum class TpCrossing { Slices, Folded };
constexpr uint32_t kTpSize = 2;   // two cards are built and gated
const char* tp_crossing_name(TpCrossing c);
// The per-card descriptor of `one` under TP (both ranks share it; the rank only decides which slice the loader
// takes): half the GDN and FA heads, half the MLP width, the head's vocabulary half (124160 rows), the row-parallel
// rows' S per `c`. doc_w 0 (the loader's W check is per model; tests sum the two cards instead), no MTP head.
// Qwen3.8 only; anything else throws naming the model.
const ModelDesc& tp_card_desc(const ModelDesc& one, TpCrossing c);
// The descriptor for config.json's `architectures[0]`; throws std::runtime_error
// naming the architecture and the supported ones (an unsupported model with a message of its own - Agnes 3.0 Flash's
// AgnesForConditionalGeneration, the Qwen3.5 MoE's Qwen3_5MoeForConditionalGeneration - by name).
// kQwen35MoeRefusal is the one line that refusal carries (b70-serve / b70-decode print it at startup).
extern const char* const kQwen35MoeRefusal;
const ModelDesc& desc_for_architecture(const std::string& architecture);
// Throws std::runtime_error when the engine cannot run this descriptor: tied
// embeddings. The loader calls it right after desc_for_architecture.
void require_loadable(const ModelDesc& desc);
// config.json (`text_config`, or the top level of a text-only export) held to Qwen3.8's descriptor before a byte is
// read: the widths, heads and head dims, the GDN dims and conv taps, the vocabulary, the layer pattern and the RoPE the
// table and the kernels are built for. Throws std::runtime_error naming the key and both values. The loader calls it
// after require_loadable.
void check_qwen38_config(const ModelDesc& desc, const common::json::Value& config);

}  // namespace model
