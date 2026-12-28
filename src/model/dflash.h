#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"
#include "model/model_desc.h"

// a DFlash / DFlash 2 drafter as data - the checkpoint's config.json held to the semantics
// tools/oracle/dflash_ref.py ports from vLLM (`config_from_dict`, `resolve_layer_attention`), and the drafter held
// to the target it drafts for. Host only (no device, no file I/O beyond what the caller parsed).
//
// One descriptor covers both versions, switched by the checkpoint's config: DFlash 2
// (`DFlash2DraftModel`, or a dflash_config naming `selector_rank` / `conv_kernel_size`) adds the two grouped
// convolutions per layer and the candidate selector; DFlash (v1, `DFlashDraftModel`) has neither and drafts each
// mask row from its own logits.
//
// **Refused by name** (each throw names the key): a quantization_config other than an AutoRound int4 export's
// (quant_method auto-round or gptq; its arithmetic held by loader::DFlashCheckpoint), an activation other than silu,
// a rope_type other than default or partial rotary, `sample_from_anchor` (not DFlash), `use_aux_hidden_state` false (no fc), target_layer_ids not strictly increasing,
// a draft vocabulary of the drafter's own (`draft_vocab_size` != vocab_size: d2t, which DFlash 2 does not define),
// attention biases, an attention value scale or sink bias (no checkpoint we serve has one), a conv
// group that does not divide the hidden size, a block below 2 rows.
namespace model {

// Whose semantics a drafter follows. Vllm: (DFlash / DFlash 2 from vLLM's qwen3_dflash*.py - every field
// below).
//
// Kolibri DSpark: DSpark (`DSparkDraftModel`, a vllm-project/speculators 0.8 checkpoint - intuit/Kolibri-1-dspark beside
// Kolibri-1; vLLM's qwen3_dspark.py + spec_decode/dspark/speculator.py, its config through transformers_utils/configs/
// speculators/algos.py update_dspark): the DFlash v1 backbone (no convolutions) with three differences -
//   * anchor-as-first-prediction (`sample_from_anchor`): block row r at p + r predicts position p + r + 1, so K drafts are
//     rows 0 .. K - 1 (DFlash's mask rows sit AT the position they predict, rows 1 .. K);
//   * causal attention inside the block (its sliding layers, vLLM's _dflash_layer_causal with no dflash_config.causal);
//   * the Markov head: row r's logits + markov_w2[c] . markov_w1[prev] (prev the anchor, then row r - 1's pick), drafted
//     left to right - DFlash 2's selector with the hidden projection taken as ones (pred = markov_w1, succ = markov_w2,
//     sel_rank = markov_rank), over the head's top 16 per row (vLLM's dspark_draft_topk form at 16).
// The config is the speculators form: the layer config under `transformer_layer_config`, the taps as
// aux_hidden_state_layer_ids (each the INPUT of that target layer: taps = ids - 1, update_dspark's rule), block_size,
// mask_token_id and the DSpark keys at the top level. Its confidence head (a per-position acceptance estimate) is read
// for its shape only: the engine's AdaptiveK picks K from the observed acceptance.
//
// DSpine (`DSpineDraftModel`, tencent/Qwen3.8-27B-DSpine-b16; Tencent/DSpine's dspine_mlx model.py / bridge.py /
// propose.py, which port sglang_dspine's forward): the DFlash v1 backbone (no convolutions, no selector) with
//   * causal attention inside the block (is_causal), mask rows at the position they predict (DFlash's rule, rows 1 .. K);
//   * the code bridge after every layer: the layer's output row read down to a code (code_size), each row's code gated
//     into the next row's features (rank), written back to the hidden size;
//   * the serial refinement over the head's top head_topk a row: the pairwise table of the last write's gate between the
//     predecessor's pick and each candidate, walked left to right - DFlash 2's selector walk with a gated edge
//     (sel_rank = the bridge's rank, sel_top_k = head_topk).
// block_size sits at the top level of its config, the rest under dflash_config.
enum class DFlashForm : uint32_t { Vllm = 0, DSpark = 3, InklingDSpark = 4, DSpine = 5 };

struct DFlashDesc {
  DFlashForm form = DFlashForm::Vllm;
  uint32_t version = 2;                 // 1 = DFlash, 2 = DFlash 2
  uint32_t layers = 0, hidden = 0, q_heads = 0, kv_heads = 0, head_dim = 0, inter = 0;
  uint32_t vocab = 0;                   // config.json vocab_size: the target's embedding / head rows
  uint32_t block = 0;                   // dflash_config.block_size: 1 anchor + (block - 1) mask rows
  uint32_t mask_id = 0;                 // dflash_config.mask_token_id
  uint32_t num_target_layers = 0;       // config.json num_target_layers (0 = not declared)
  std::vector<uint32_t> taps;           // dflash_config.target_layer_ids: the residual AFTER each target layer
  std::vector<uint32_t> window;         // per layer: the sliding window, 0 = full attention
  std::vector<bool> causal;             // per layer (`is_causal`, then dflash_config.causal, then layer types)
  float eps = 1e-6f;
  double theta = 1e6;                   // rope_parameters.rope_theta (default rope, full rotary)
  bool neox = true;
  // DFlash 2 only (0 / 1.0 / 0 on v1):
  uint32_t conv_group = 0, conv_taps = 0, sel_rank = 0, sel_top_k = 0;
  float in_scale = 1.0f;                // input_embedding_scale
  float out_mult = 1.0f;                // v2: output_multiplier; v1: logit_scale (the head's scale)
  float softcap = 0.0f;                 // v2: final_logit_softcapping (0 = none)
  // v2: selector_softcap_mode "after_correction" - the unary logits stay raw and the softcap is applied to the edge
  // score (cap tanh((unary + edge) / cap), Inkling 2 Mini's drafter); vLLM's default "before_correction" caps the unary.
  bool softcap_after = false;
  std::string architecture;
  // Kolibri DSpark only: the confidence head's input width (hidden, + markov_rank with confidence_head_with_markov); 0 =
  // none shipped. The Markov head's rank is sel_rank (the codebooks pred / succ are markov_w1 / markov_w2).
  uint32_t conf_in = 0;
  // DSpine only: the bridge's code width (selected_prefix_code_bridge.code_size); its rank is sel_rank, the refinement's
  // candidates a row sel_top_k.
  uint32_t code_size = 0;

  uint32_t q_n() const { return q_heads * head_dim; }
  uint32_t kv_n() const { return kv_heads * head_dim; }
  uint32_t qkv_n() const { return q_n() + 2 * kv_n(); }      // q || k || v, the block's projection
  uint32_t gate_up_n() const { return 2 * inter; }           // gate || up, concatenated
  uint32_t groups() const { return conv_group ? hidden / conv_group : 0; }
  // kernel_projection's rows: [2 sides (prepare, finish)][conv_taps][groups].
  uint32_t kproj_n() const { return 2 * conv_taps * groups(); }
  uint32_t max_k() const { return block - 1; }
  uint32_t fc_k(uint32_t target_hidden) const { return uint32_t(taps.size()) * target_hidden; }
  bool v2() const { return version == 2; }
  bool all_sliding() const;             // every layer has a window (a ring suffices)
  uint32_t max_window() const;          // the largest window (0 when none is sliding)
  bool dspark() const { return form == DFlashForm::DSpark; }
  bool dspine() const { return form == DFlashForm::DSpine; }
  // The context positions a block row reads back from the anchor: window - 1 (the vLLM rule |q - k| <= window - 1).
  uint32_t context_reach(uint32_t layer) const { return window.at(layer) - 1; }
};

// The target a drafter is held to, by its parts (Kolibri DSpark: Kolibri1Desc is not a ModelDesc).
struct DFlashTargetShape {
  std::string name;
  uint32_t layers = 0, hidden = 0;
  uint32_t vocab_rows = 0;              // its lm_head's (and embedding's) rows
};

// config.json -> the descriptor (refusals above). `architectures[0]` must be DFlashDraftModel or DFlash2DraftModel
// - or DSparkDraftModel, or DSpineDraftModel.
// DSpine: DSpineDraftModel, refused by name besides DFlash's rules (config.py's checks): draft_block_causal false, a
// decode mode other than serial, a terminal write, a feature write mode other than independent, feature writes off,
// feature layers other than every layer, a code bridge without code_size / rank, a refinement other than
// exact_sender version 1, a second pass other than serial_table redoing the last layer, and refinement widths that
// disagree.
// Kolibri DSpark: DSparkDraftModel (the speculators form above), refused by name besides DFlash's rules: no
// transformer_layer_config, sample_from_anchor not true (absent is refused too: speculators' default is true, vLLM's
// update_dspark reads false), a markov_head_type other than vanilla, markov_rank 0, a quantization_config (bf16 first),
// sliding_window_non_causal true, tie_word_embeddings, aux_hidden_state_layer_ids holding 0, and a target_hidden_size that
// is not the drafter's hidden size.
DFlashDesc dflash_desc_from_config(const common::json::Value& config_json);
// True for those four architectures (a CLI's dispatch reads only this).
bool is_dflash_architecture(const std::string& architecture);
inline constexpr const char* kDSparkArchitecture = "DSparkDraftModel";
inline constexpr const char* kDSpineArchitecture = "DSpineDraftModel";

// The drafter held to its target: it shares the target's embedding and lm_head, so
// its hidden size must be the target's and its vocab_size the target's head rows (`target_vocab_rows`); every tap
// layer must exist (target_layer_ids[i] < target.layers - the residual after the last layer is the pre-final-norm
// hidden, a legal tap); a declared num_target_layers must equal target.layers; the mask id must be a row of the shared
// embedding (< target_vocab_rows; a padded row is legal). Throws naming the key.
void check_dflash_target(const DFlashDesc& d, const ModelDesc& target, uint32_t target_vocab_rows);
// The same rules against a target given by its parts (Kolibri DSpark: Kolibri-1).
void check_dflash_target(const DFlashDesc& d, const DFlashTargetShape& target);
// Kolibri DSpark: the drafter is the one the DSpark kernels are built for (kernels::dflash::kDSpark) - before the device,
// each refusal naming the key: the DSpark form, hidden 2560, 20 / 4 heads x 128, intermediate 6144, every layer sliding
// at 2048 (|q - k| <= 2047) and causal, block 8, 5 taps, Markov rank 256, rms_norm_eps 1e-6, vocabulary 128000.
void check_dspark(const DFlashDesc& d);
// Qwen3.8-Flash-Next's drafter (incoai/Qwen3.8-Flash-Next-DFlash2) is the one its kernels
// are built for (kernels::dflash::kFlashNext) - before the device, each refusal naming the key: DFlash 2 (vLLM form),
// hidden 2560, 32 / 8 heads x 128, intermediate 7680, every layer sliding at 2048 and non-causal, block 8, the taps
// 5 / 15 / 25 / 35 / 45 (each the mean of the target's four hyper-connection streams after that layer: the authors' capture),
// convolutions 16 x 2 taps, selector rank 256 / top 16, rms_norm_eps 1e-6, vocabulary 248320, mask 248077.
void check_flash_next_dflash(const DFlashDesc& d);
inline const std::vector<uint32_t> kFlashNextDflashTaps = {5, 15, 25, 35, 45};
// Qwen4-35B-A3B's drafter (RadixArk/Qwen4-35B-A3B-Dflash2) is the one its kernels are built for
// (kernels::dflash::kQwen4Moe) - before the device, each refusal naming the key: DFlash 2, hidden 2048, 16 / 2 heads x
// 128, intermediate 6144, every layer sliding at 2048 and causal, block 8, the taps 19 / 23 / 27 / 31 / 35 (each read at
// the next layer's attention input), convolutions 16 x 2 taps, selector rank 256 / top 16, rms_norm_eps 1e-6, vocabulary
// 248320, mask 248077.
void check_qwen4_moe_dflash(const DFlashDesc& d);
inline const std::vector<uint32_t> kQwen4MoeDflashTaps = {19, 23, 27, 31, 35};
// Inkling 2 Mini's DFlash 2 drafter (incoai/Inkling-2-Mini-DFlash2) is the one its kernels are built for
// (kernels::dflash::kInkling) - before the device, each refusal naming the key in plain words: DFlash 2, hidden 2304
// (the target's), 32 / 8 heads x 128, intermediate 6912, every layer sliding at most 2048 and non-causal, block 8,
// target_layer_ids exactly 5, 23, 41, 48 against Inkling's 48 layer visits (the engine's four tap slots),
// selector_softcap_mode after_correction, convolutions 16 x 2 taps, selector rank 256 / top 16, rms_norm_eps 1e-6,
// vocabulary 201024 (the target's embedding rows), the mask id a live token (below 200058).
void check_inkling_dflash2(const DFlashDesc& d);
// Muse Glimmer 1.5's DFlash 2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant): DFlash 2, 5 layers,
// hidden 6656, 32 / 8 heads x 128, intermediate 19968, every layer sliding at 2048 and non-causal, block 16
// (anchor + up to 15 drafts), taps 1 / 13 / 25 / 37 / 49 against Muse's 52 layers, convolutions 16 x 2 taps,
// selector rank 256 / top 16, output_multiplier 1, no softcap, rms_norm_eps 1e-5, vocabulary 202048, mask 201818.
void check_muse_dflash2(const DFlashDesc& d);
inline const std::vector<uint32_t> kMuseDflashTaps = {1, 13, 25, 37, 49};
// Qwen3.8-27B's DSpine drafter (tencent/Qwen3.8-27B-DSpine-b16) is the one its kernels are built for
// (kernels::dflash::kQwen38Spine) - before the device, each refusal naming the key: DSpine, hidden 5120, 32 / 8 heads x
// 128, intermediate 17408, every layer sliding at 8192 and causal, block 16, the taps 1 / 16 / 31 / 46 / 61, the bridge's
// code 1024 and rank 512, the head's top 16, rms_norm_eps 1e-6, vocabulary 248320, mask 248070.
void check_qwen38_dspine(const DFlashDesc& d);
inline const std::vector<uint32_t> kQwen38DSpineTaps = {1, 16, 31, 46, 61};
// one `--parallel tp` card's half of a drafter (runtime::dflash::TpDFlashDrafter) - half the q and kv heads
// and half the MLP; every other field the whole drafter's (its hidden, layers, taps, window, convolutions, selector,
// vocabulary). Throws unless the heads and the MLP halve into whole 16-row tiles.
DFlashDesc dflash_tp_card_desc(const DFlashDesc& d);

}  // namespace model
