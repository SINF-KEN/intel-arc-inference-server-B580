#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"

// Meta's Muse Glimmer 1.5 (`MuseGlimmerForConditionalGeneration`, config.json model_type `muse_glimmer`, the text
// model `muse_glimmer_text`) as data. Every number of `muse15()` is the INT4 release's
// (meta-models/Muse-Glimmer-1.5-30B-INT4: config.json, qat_quantization_spec.json, the shard headers):
//
//   layers 52: [sliding, sliding, sliding, global] repeated; the 39 sliding layers RoPE (rotate_half, theta 5e5, all
//          128 dims) over a 2048-key window INCLUDING the query, the 13 global ones (3, 7, ..., 51) NoPE over every key
//   hidden 6656, sandwich norms with zero-centred gains (1 + w): eps 1e-5 before attention and MLP, 1e-8 after
//   attention 32 q / 2 kv heads x 128 (GQA 16); q, k, v and an output gate g [4096] from one normed input; q and k
//          RMS-normed per head WITHOUT a gain, q times 3.87; o = o_proj(attn * sigmoid(g)), g per element
//   MLP    SwiGLU 19968
//   head   the embedding normed without a gain; the final norm a PLAIN gain; logits 20 * tanh(head(x) * 0.196 / 20);
//          vocab 202048, untied; BOS 200000, EOS 200001 (and 200008, generation_config.json); trained context 1048576
//   weights every linear, the embedding and lm_head packed fractional_q4 g256 (common/fq4.h): asymmetric int4, an
//          fp16 scale and fractional zero point per 256 weights - 4.125 bits a weight; the norms bf16
//   trained recipe: per-token int8 activations into every linear and the head; the global layers' K and V
//          round-trip 4-bit groups of 32 (K's in the interleaved head_dim order, common/fq4.h); sliding K/V bf16
//
// The vision tower (shard 4, 1.66 GB) is not described here. tools/oracle/muse_ref.py is the reference.
namespace model {

enum class MuseLinearId { QkvG, OProj, GateUp, Down, LmHead, kCount };
struct MuseLinear {
  MuseLinearId id;
  uint32_t K = 0, N = 0;            // y[N] = W[N][K] x[K]
  std::vector<std::string> parts;   // checkpoint prefixes (layer-relative for the layer linears), in row order
};

struct Muse15Desc {
  std::string name, architecture, model_type;     // "muse-glimmer-1.5", "MuseGlimmerForConditionalGeneration", ...
  uint32_t layers = 0;                             // 52; a synthetic checkpoint: a prefix of the pattern
  uint32_t hidden = 0, q_heads = 0, kv_heads = 0, head_dim = 0, inter = 0, vocab = 0;
  uint32_t window = 0, global_every = 0;           // 2048, 4
  uint32_t group = 0, kv_group = 0;                // 256 (weights), 32 (the global layers' K/V)
  uint32_t trained_max_len = 0;                    // 1048576
  uint32_t bos = 0;
  std::vector<uint32_t> eos;                       // {200001, 200008}
  double rope_theta = 0, rms_eps = 0, post_eps = 0, qk_scale = 0, output_multiplier = 0, softcap = 0;

  bool is_sliding(uint32_t l) const { return l % global_every != global_every - 1; }
  uint32_t global_before(uint32_t l) const { return l / global_every; }   // global layers in [0, l)
  uint32_t sliding_before(uint32_t l) const { return l - global_before(l); }
  uint32_t q_n() const { return q_heads * head_dim; }                      // 4096, also the gate's width
  uint32_t kv_n() const { return kv_heads * head_dim; }                    // 256
  uint32_t qkvg_n() const { return 2 * q_n() + 2 * kv_n(); }               // 8704: q | k | v | g
  uint32_t gqa() const { return q_heads / kv_heads; }                      // 16
  MuseLinear linear(MuseLinearId id) const;        // throws on kCount
  std::vector<MuseLinearId> layer_linears() const; // {QkvG, OProj, GateUp, Down}
  static std::string layer_prefix(uint32_t l);     // "model.language_model.layers.<l>."
  // The packed bytes of a [N][K] linear: N * K / 2 codes + an fp16 scale and offset per `group` weights.
  size_t fq4_bytes(uint32_t K, uint32_t N) const { return size_t(N) * K / 2 + size_t(N) * (K / group) * 4; }
  // Every packed text tensor: the layers' linears, the embedding and lm_head (14,361,904,128 for the release).
  size_t text_weight_bytes() const;
  // One position's K/V bytes in each kind of layer: a sliding layer bf16, a global layer 4-bit codes + the fp16
  // scale and offset of each group of kv_group.
  size_t sliding_kv_bytes() const { return size_t(2) * kv_n() * 2; }                                  // 1024
  size_t global_kv_bytes() const { return size_t(2) * (kv_n() / 2 + kv_n() / kv_group * 4); }       // 320
};

// The published model. A process-lifetime singleton.
const Muse15Desc& muse15();
// config.json -> the descriptor: num_hidden_layers and layer_types read (a prefix of the real pattern), everything
// else held to muse15() (check_muse15_config). Throws naming the key.
Muse15Desc muse15_desc(const common::json::Value& config);
// Throws std::runtime_error naming the key when config.json describes a Muse Glimmer the engine is not written for:
// the architecture, the packed fractional_q4 g256 quantization_config, and every structural key of text_config
// (widths, heads, the window, layer_types and layer_rope_theta = the real pattern's prefix, rope default and theta,
// the eps values, the query scale, the head's multiplier and cap, silu, untied, no attention bias). Host only.
void check_muse15_config(const Muse15Desc& d, const common::json::Value& config);
// qat_quantization_spec.json: int8 per-token symmetric activations, fractional_q4 weights in groups of `group` and
// K/V in groups of `kv_group` on exactly the global layers. Throws naming the key.
void check_muse15_qat_spec(const Muse15Desc& d, const common::json::Value& spec);
bool is_muse15_model_type(const std::string& model_type);   // "muse_glimmer"

}  // namespace model
