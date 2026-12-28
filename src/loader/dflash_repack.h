#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "loader/dflash_layout.h"
#include "loader/safetensors.h"
#include "model/dflash.h"
#include "model/qwen35.h"

// the host half of the DFlash drafter loader - the checkpoint opened and held to its config and
// its names, and every device-form piece built on demand, with NO Level Zero (tests/loader/dflash_loader_test.cc
// runs it on any host). loader::load_drafter (dflash_loader.h) uploads each piece as it is built, so the host holds
// one linear at a time beside the mmapped shards.
//
// **Names both ways.** The checkpoint's tensors (after dflash_ref.py's `_canon`: a leading `model.`, `midlayer.` ->
// `layers.0.`, `encoder.output_norm_enc.` -> `hidden_norm.`, `encoder.fc.` -> `fc.`) must be exactly
// dflash_expected_names(desc): a missing one and an unknown one both throw naming it. Refused by name besides:
// `embed_tokens.weight` / `lm_head.weight` (the drafter never owns a copy - it shares the target's),
// `d2t` / `t2d` (a draft vocabulary of its own), `mask_hidden`, and every tensor that is not bf16 or has another
// shape than the descriptor gives it.
//
// **The mask embedding**: the target's embedding row `mask_id` (the device loader copies it), or -
// when the checkpoint ships one - `mask_embedding.safetensors` (one tensor `embedding`, [hidden] or [1, hidden], bf16
// or fp32; optional metadata `mask_token_id`, which must equal the config's): it replaces the row. vLLM's
// `mask_embedding.pt` is a torch pickle and is refused naming the converter (tools/oracle/dflash_mask_embedding.py).
//
// **The packed drafter** (urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound): a config.json quantization_config - held
// to what the target's loader accepts (loader::QuantConfig::parse, assert_quant_invariants, check_quant_scan: int4
// symmetric, g64 or g128, qzeros 0x77777777, no activation order) - and a linear shipped as GPTQ `.qweight` /
// `.qzeros` / `.scales` (`.g_idx` the identity) stands for its `.weight` (I32 [K/8][N]); every other tensor stays bf16.
// Such a checkpoint loads as DraftFormat::Int4G64 only: its packed words and f16 scales go into layout 1 unchanged
// (a linear it left in bf16 is quantised by rtn.h as at load).
namespace loader {

// Every tensor name of a drafter of `d` (canonical spelling), sorted.
std::vector<std::string> dflash_expected_names(const model::DFlashDesc& d);
// dflash_ref.py's `_canon`.
std::string dflash_canon(const std::string& name);

// One linear in its device form: Bf16 - gemv_bf16's tiles [N/16][K/8][8][16] as uint16; Int8 - gemv_i8w's tiles
// [N/16][K/16][16][16] as int8 + fp32 row scales [N]; Int4 (DraftFormat::Int4G64) -
// GPTQ words and f16 scales (the packed checkpoint's own, else rtn's) repacked into gemv.cl's layout-1 tiles
// [N/16][K/64][136] u32.
struct DFlashHostLinear {
  model::WeightKind kind = model::WeightKind::Bf16;
  uint32_t K = 0, N = 0, slices = 1;
  std::vector<uint16_t> bf16;   // Bf16
  std::vector<int8_t> i8;       // Int8
  std::vector<float> scales;    // Int8
  std::vector<uint32_t> int4;   // Int4: layout-1 tiles
  size_t bytes() const {
    return bf16.size() * 2 + i8.size() + scales.size() * 4 + int4.size() * 4;
  }
  model::GemvShape shape() const { return {K, N, slices, kind == model::WeightKind::Int4 ? 1u : 0u}; }
};

// an int4 candidate copy of the loaded int8 head. Quantise its effective fp32 weights directly;
// the original int8 rows remain the exact rerank source. K%64=0, N%16=0, as for every target head.
DFlashHostLinear dflash_candidate_head(const int8_t* tiled, const float* row_scales, uint32_t K, uint32_t N);
// the same head as 2-bit codes - per column and 64-k group, scale = amax / 1.5 (f16), code c =
// round(v / scale + 1.5) clamped to 0..3, value (c - 1.5) x scale - in gemm_sm.cl's LAYOUT 3 tiles (72 u32 a
// 16-column tile and group: 16 lanes x 4 words, word d = k 16 d .. 16 d + 15 two bits each, then 16 f16 scales).
DFlashHostLinear dflash_candidate_head2(const int8_t* tiled, const float* row_scales, uint32_t K, uint32_t N);

enum class DFlashLinear { Qkv, O, GateUp, Down, AttnKproj, MlpKproj };
// DSpine's code bridge linears (bf16 in every format): a layer's read projection (hidden -> code_size) and feature write
// (sel_rank -> hidden), and the one packed gate || predecessor_gate || prev (code_size -> 3 sel_rank)
enum class BridgeLinear { Read, Write, Packed };
inline constexpr const char* kDSpineBridge = "selected_prefix_bridge.";
// DSpine's serial refinement tables, mapped from serial_tables.safetensors beside the checkpoint (the quantizer
// repo's tools/quantize/dflash/finalize.py builds them from the target's bf16 lm_head and the bridge): TG bf16 [vocab][sel_rank] = bf16((head x
// norm_w) x feature_write_weights[last]), TSV bf16 [vocab][2 sel_rank] = bf16((sqrt(code_size) codebook) x
// [predecessor_gate; prev]^T)
struct DSpineTables {
  MappedFile file;
  const uint16_t* tg = nullptr;
  const uint16_t* tsv = nullptr;
};

class DFlashCheckpoint {
 public:
  // `snapshot_or_repo`: resolve_snapshot's rules (an HF cache repo id or a directory). Reads config.json
  // (model::dflash_desc_from_config), opens the shards (a single model.safetensors is accepted: every published
  // drafter is one file), checks names / dtypes / shapes against the descriptor (fc's K is the checkpoint's, a
  // multiple of the tap count: the target's hidden is checked by check_target).
  explicit DFlashCheckpoint(const std::string& snapshot_or_repo);
  // A descriptor already read by the caller. With require_packed_g64, a quantised folder must contain every
  // linear in symmetric GPTQ g64 form (Inkling's export).
  DFlashCheckpoint(const model::DFlashDesc& d, const std::string& snapshot_dir, bool require_packed_g64 = false);

  const model::DFlashDesc& desc() const { return d_; }
  const std::string& dir() const { return dir_; }
  uint32_t fc_k() const { return fc_k_; }                     // taps x the target's hidden, as shipped
  uint32_t target_hidden() const { return fc_k_ / uint32_t(d_.taps.size()); }
  size_t tensors() const { return set_->tensors().size(); }
  // The checkpoint ships packed int4 linears (config.json's quantization_config): it loads as DraftFormat::Int4G64.
  bool packed() const { return packed_; }
  // Fingerprint of the config and tensor bytes for a cache containing this drafter's projected context.
  uint64_t content_key() const;

  // model::check_dflash_target, plus fc's K = taps x target.hidden.
  void check_target(const model::ModelDesc& target, uint32_t target_vocab_rows) const;
  void check_target(const model::DFlashTargetShape& target) const;   // Kolibri DSpark: a target by its parts

  // The device-form pieces (each built from the mmapped bf16 tensors when called). `threads` = 0: all cores; the
  // result does not depend on it.
  DFlashHostLinear fc(DraftFormat f, unsigned threads = 0) const;
  DFlashHostLinear layer_linear(uint32_t layer, DFlashLinear which, DraftFormat f, unsigned threads = 0) const;
  DFlashHostLinear selector_projection(DraftFormat f, unsigned threads = 0) const;   // v2
  DFlashHostLinear bridge_linear(BridgeLinear which, uint32_t layer) const;           // DSpine (Packed: any layer)
  std::vector<float> bridge_bias() const;                                             // DSpine: gate.bias widened
  DSpineTables serial_tables() const;                                                 // DSpine
  std::vector<float> hidden_norm() const;
  std::vector<float> final_norm() const;
  std::vector<float> layer_norms(uint32_t layer) const;      // [input_layernorm | post_attention_layernorm]
  std::vector<float> qk_norms() const;                       // [layers][q_norm | k_norm][head_dim]
  std::vector<float> conv_bases() const;                     // v2: [layers][attn, mlp][side][tap][hidden]
  // v2: the codebook's bf16 rows [vocab][sel_rank], straight from the mmapped shard. Kolibri DSpark: the Markov head's
  // markov_w1 (`successor` false: the previous token's row) and markov_w2 (true: the candidate's row), the same shape.
  const uint16_t* codebook(bool successor) const;
  // The shipped mask embedding (fp32 [hidden]), empty when none ships.
  std::vector<float> mask_embedding() const;
  bool ships_mask_embedding() const { return !mask_path_.empty(); }

 private:
  void open_and_check(bool require_packed_g64 = false);
  const uint16_t* bf16(const std::string& canonical) const;
  DFlashHostLinear make_linear(const std::vector<std::string>& parts, uint32_t K, DraftFormat f,
                               unsigned threads) const;
  DFlashHostLinear bf16_linear(const uint16_t* rows, uint32_t K, uint32_t N, const std::string& what) const;

  model::DFlashDesc d_;
  std::string dir_;
  std::unique_ptr<SafetensorsSet> set_;
  std::vector<std::pair<std::string, std::string>> canon_;   // canonical -> the checkpoint's name (sorted)
  uint32_t fc_k_ = 0;
  std::string mask_path_;
  bool packed_ = false;
};

}  // namespace loader
