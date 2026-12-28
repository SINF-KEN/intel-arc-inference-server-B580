#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"
#include "model/qwen35.h"   // GemvShape, WeightKind, Fuse - the shared vocabulary, nothing else

// Qwen3.8-Flash-Next (`Qwen4ExpForConditionalGeneration`, config.json model_type `qwen4_exp`)
// as data - a fourth model BESIDE qwen3_5 and Kolibri-1 (its own table, loader,
// kernels and engine; their files untouched). Every number of `qwen4exp()` is the checkpoint's
// (config.json text_config, the index and every shard header):
//
//   layers 48: GDN (`linear_attention`) at l % 4 != 3 (36), QSA sparse attention at l % 4 == 3 (12) -
//          the checkpoint spells it `full_attention`, the tiny model `qwen_sparse_attention`
//   hidden 2560; the residual is 4 hyper-connection streams (hc 4, low rank 320): per layer an attention-
//          side and an MLP-side gated residual, after the last layer the final mixer; NO input /
//          post-attention / final norm - the HC norm replaces them. Every RMSNorm (1 + w) in fp32, eps 1e-6,
//          but the GDN gated norm (plain w)
//   GDN    16 k / 48 v heads x 128, conv 4 over 10240 channels; v head h reads k head h // 3; output gate
//          sigmoid(z) (`output_gate_type: sigmoid` - Qwen3.8 has silu)
//   QSA    24 q / 2 kv heads x 256 (GQA 12); q_proj gives [q 256 | gate 256] per head; partial NEOX RoPE on
//          the first 64 dims, theta 1e7; the indexer: 4 query heads + 1 raw key of 128 (index_qk_proj 640),
//          blocks of 4 positions, the top 512 blocks (2048 positions) + the open block's tail: <= 2051
//   MoE    every layer: 512 routed SwiGLU experts (640), top-10, softmax renormalised (norm_topk_prob
//          true), no bias; + sigmoid(shared_expert_gate x) x the shared expert (640)
//   PLE    one per-layer embedding at ple_layer_ids [2] - ONE-indexed: layer_idx 1, a GDN layer; 16 n-gram
//          heads (8 bigram + 8 trigram) x 160 over a hashed table of distinct primes just above
//          ngram_vocab_size_base (20,000,000), padded to a multiple of 128; key / value projections
//          2560 -> 10240 / 2560, a dilated (3) depthwise conv of 4 taps over a 9-row history
//   MTP    one head (`mtp.*`): its own QSA layer and 512 experts, both HCs, a final mixer, fc_embedding /
//          fc_hidden, pre_fc_norm_embedding [2560], pre_fc_norm_hidden [10240]
//   vocab  248320 rows (248077 ids in the original's tokenizer.json); untied embed_tokens / lm_head;
//          generation EOS {248046, 248044}; the PLE's EOS 248044; trained context 262144
//
// A plain struct so a test can build a small one (8 experts, tests/loader/qwen4exp_repack_test.cc); every
// width the loader, the planner and the kernels use is DERIVED here. A synthetic checkpoint
// (the quantizer repo's tools/quantize/qwen4exp/make_synth.py) or `--layers N` holds the first N layers of the
// real pattern (N >= 2: the PLE layer is layer 1).
namespace model {

// A tensor group's form, read from the tensor names (`.qweight` / `.scales` / `.qzeros`: Int4, `.weight`:
// Bf16), all-or-nothing per group (loader::q4_forms).
enum class Q4Form { Int4, Bf16 };
const char* q4_form_name(Q4Form f);
// A descriptor's forms: (a) the dense projections (GDN in_proj_qkv / in_proj_z / out_proj, QSA
// q / k / v / o_proj), (b) the shared experts, (c) the MTP head's routed experts. The main model's routed
// experts are int4 g64, or a layer at a time int3 g64 (routed_bits).
//   the model (ours)      {Int4, Int4, per-expert .weight} - loader::q4_forms refuses any other dense / shared form
//   the MTP head's layer  {Bf16, Bf16, -}           - loader::q4_mtp_desc
struct Q4Forms {
  Q4Form dense = Q4Form::Int4, shared = Q4Form::Int4, mtp_experts = Q4Form::Int4;
  // The GPTQ linears' bit width (every Int4-form group above and the routed experts): 4 (W4A16), or 8 - the W8A16
  // export (urakozz/Qwen4-35B-A3B-W8A16-g64-AutoRound-GPTQ), every linear the int4 export quantises int8 g64 symmetric
  // (qweight [K/4][N], zero point 128): the dense projections on layout 4 (gemv.cl / gemm_sm.cl), the routed, shared
  // and MTP head's experts in 264-u32 tiles (loader/qwen4exp_layout.h kQ4Tile8U32). Read from the qweight rows and
  // held to the config's bits (loader::q4_forms, check_qwen4exp_checkpoint_config); one width for the whole export.
  uint8_t bits = 4;
  bool int8() const { return bits == 8; }
  // The main model's routed experts a layer, from each layer's qweight shape (loader::q4_forms): 4 - int4 g64 - or 3 -
  // int3 g64, GPTQ, each matrix's input rotated by a block-diagonal orthonormal Hadamard-128 (the export's
  // quantization_config.expert_rotation; the card rotates the inputs, loader/qwen4exp_layout.h's int3 tiles). Empty:
  // every layer int4. An int3 export still being quantised holds both (the layers done int3, the rest int4). The MTP
  // head's experts are never int3 (int4, or int8 in the W8A16 export).
  std::vector<uint8_t> routed_bits;
  bool int3(uint32_t layer) const { return layer < routed_bits.size() && routed_bits[layer] == 3; }
  bool any_int3() const {
    for (uint8_t b : routed_bits)
      if (b == 3) return true;
    return false;
  }
};

// The family's GEMV rows that are not routed experts (the routed experts are the loader's blocks).
//   GdnQkvz  in_proj_qkv || in_proj_z (Fuse::Concat, Qwen3.8's qkv||z)     2560 x 16384
//   GdnAb    in_proj_a || in_proj_b, bf16 always, padded to 128            2560 x 128 (96 used)
//   GdnOut   out_proj                                                       6144 x 2560
//   QsaQkvg  q_proj (q||gate per head) || k_proj || v_proj                  2560 x 13312
//   QsaIdx   indexer.index_qk_proj, bf16 always                             2560 x 640
//   QsaO     o_proj                                                         6144 x 2560
//   Router   mlp.gate (512 rows) || shared_expert_gate (row 512), zero to 528, bf16 always
//   PleKv    ple.key_proj || ple.value_proj, bf16 always                    2560 x 12800
//   LmHead   lm_head, bf16 (the loader builds int8 head from it)   2560 x 248320
// A dense model (Qwen4ExpDesc::dense()): every layer's MLP in place of the router and the experts -
//   MlpGateUp  mlp.gate_proj || mlp.up_proj (Fuse::Interleave16, Qwen3.8-27B's gate||up)   2560 x 2I
//   MlpDown    mlp.down_proj                                                                I x 2560
enum class Q4LinearId { GdnQkvz, GdnAb, GdnOut, QsaQkvg, QsaIdx, QsaO, Router, PleKv, LmHead, MlpGateUp, MlpDown, kCount };
struct Q4Linear {
  Q4LinearId id;
  GemvShape shape;
  WeightKind kind;
  Fuse fuse;
  std::vector<std::string> parts;   // layer-relative checkpoint prefixes, in column order
};

struct Qwen4ExpDesc;

// where the tensor-parallel form keeps the MTP head (read once a draft step, not a layer). Both: whole on each card
// (Qwen3.8's TP). Split: on card 1 (it drafts there; both cards hold the same residual). The embedding (one row a
// token) is in host RAM in every placement (loader::q4_device_weight_bytes): its 1.27 GB of device 0's VRAM hold
// experts instead (under tp card 0 missed 67.6 expert halves a token to host memory against card 1's 52.5 at 4k).
enum class Q4TpEnds { Split, Both };
const char* q4_tp_ends_name(Q4TpEnds e);

// Every device holds every layer: one card, or the tensor-parallel form (`tp`) - two devices, each holding its half
// of EVERY layer (q4_tp_card's shapes), the final mixer and its vocabulary half of lm_head on both, the embedding and
// the head as `ends` places them.
struct Q4Placement {
  uint32_t devices = 1, layers = 0;
  bool tp = false;
  Q4TpEnds ends = Q4TpEnds::Split;
  bool holds_mtp(uint32_t dev) const { return dev + 1 == devices || (tp && ends == Q4TpEnds::Both); }
  static Q4Placement one(const Qwen4ExpDesc& d);
  static Q4Placement tp2(const Qwen4ExpDesc& d, Q4TpEnds ends);
};
// Throws std::invalid_argument unless the placement holds the descriptor's layers on one device or, tp, on two.
void validate(const Q4Placement& p, const Qwen4ExpDesc& d);

// card `rank`'s descriptor under tp (Qwen3.8's model::tp_card_desc rule): half the QSA q / kv heads (12 /
// 1), half the GDN k / v heads (8 / 24), half of every expert's and the shared expert's width (320) - a dense model: of
// the MLP's width and its down's split-K (row-parallel, as out_proj) -, half the
// vocabulary (124160 rows; vocab_used the rank's real ids), half out_proj's and o_proj's split-K (4: its slices are
// one card's slices 4r .. 4r + 3). Every width derived from these is the card's (qkv||z 8192,
// q||gate||k||v 6656, out_proj / o_proj K 3072, the conv 5120, the KV and GDN state halves); the hyper-connections,
// the router, the indexer, the PLE and the RoPE table keep one card's. The kernels bake one card's shapes; their
// card builds name these.
inline constexpr uint32_t kQ4TpCards = 2;
Qwen4ExpDesc q4_tp_card(const Qwen4ExpDesc& one, uint32_t rank);

struct Qwen4ExpDesc {
  std::string name, architecture, model_type, prefix;   // "qwen3.8-flash-next", "Qwen4ExpForConditionalGeneration",
                                                        // "qwen4_exp", "model.language_model."
  uint32_t layers = 0, hidden = 0, hc = 0, hc_low = 0;  // 48, 2560, 4, 320
  uint32_t vocab = 0, vocab_used = 0, trained_max_len = 0;   // 248320, 248077, 262144
  uint32_t gdn_k_heads = 0, gdn_v_heads = 0, gdn_head = 0, conv_taps = 0;   // 16, 48, 128, 4
  uint32_t q_heads = 0, kv_heads = 0, head_dim = 0, rope_dims = 0;          // 24, 2, 256, 64
  double rope_theta = 0;                                                    // 1e7
  uint32_t idx_heads = 0, idx_dim = 0, idx_budget = 0, idx_compress = 0;    // 4, 128, 2048, 4
  uint32_t experts = 0, top_k = 0, moe_inter = 0, shared_inter = 0;         // 512, 10, 640, 640
  // The PLE (one layer, ple_layer zero-indexed); a model without one (the dense Qwen4, a Qwen4-MoE config listing no
  // ple_layer_ids) has ple_layer kNoPle and every other PLE field 0.
  uint32_t ple_layer = 0, ngram = 0, ple_heads = 0, ple_dim = 0, ple_conv_taps = 0;   // 1 (zero-indexed), 3, 16, 160, 4
  static constexpr uint32_t kNoPle = 0xffffffffu;
  uint32_t ple_dilation = 0;                            // 3 (= ngram: M:1208-1225's dilated conv)
  uint64_t ple_base = 0, ple_seed = 0;                  // 20,000,000 (a synthetic: config's value), 1234
  uint32_t ple_eos = 0, ple_pad = 0;                    // 248044, 128 (make_ngram_vocab_size_divisible_by)
  uint32_t mtp_layers = 0;                              // 1
  // A dense model (the dense Qwen4, model_type qwen4) - each layer's MLP is gate||up / SiLU / down at
  // intermediate_size (experts, top_k, moe_inter, shared_inter are 0); 0 on a MoE model. Its split-K cells:
  // Qwen3.8-27B's S8 / S4 at its
  // shape, else the nearest Flash-Next cell (gate||up S1 as qkv||z, down S8 as out_proj; under tp its half
  // is out_proj's send-folded S4 cell). The MTP head's MLP is the
  // model's kind (config.json gives a dense model no expert widths for a MoE head): loader::q4_mtp_desc keeps it.
  uint32_t dense_inter = 0, dense_gu_s = 0, dense_dn_s = 0;
  // The GDN gated norm's output gate: output_gate_type, else hidden_act (transformers' Qwen4 family) - sigmoid
  // (Flash-Next) or silu (Qwen3.8's form; the dense Qwen4's class default).
  bool gate_silu = false;
  std::vector<uint32_t> eos;                            // {248046, 248044} (generation_config.json)
  float rms_eps = 0;
  Q4Forms forms;
  // Not the checkpoint's: the QSA layers' KV form, chosen at load (`--kv-cache int8`): false = bf16
  // rows; true = kv8_scheme.h's rotated int8 codes with one fp16 scale a position and kv head (the MTP head's too).
  bool kv8 = false;
  bool kv4 = false;   // Qwen4 MoE: pack the rotated cache into signed nibbles (requires kv8 scales).
  // Not the checkpoint's either: the requests whose state each device holds (`--max-num-seqs`; runtime::qwen4exp::plan
  // counts each one's state, scratch and hand-off; above 1 their KV is one page pool a device, runtime::qwen4exp's
  // pool_sizes) and the pool's pages (0: one request's context, shared - runtime::qwen4exp::pool_pages).
  uint32_t seqs = 1;
  uint32_t pool_pages = 0;
  // Not the checkpoint's either: the pool's growth into the expert cache (runtime::qwen4exp::elastic_plan) - the
  // pages of one segment it borrows (the pool's pages a whole number of them; 0: the pool never grows) and the
  // segments it may borrow (the expert cache down to its floor, at most every request's KV at the cap).
  uint32_t pool_seg = 0;
  uint32_t pool_borrow = 0;
  // Not the checkpoint's either: the prompt pass's backend (`--prefill-backend l0-int8`): true = the four int4 dense
  // linears on the rotated int8 walk (runtime::qwen4exp::pf_int8_bytes), everything else as l0.
  bool pf_int8 = false;
  // The int8 pass launches its own binary of the GDN's intra-chunk stages, where one is built (ModelDesc::gdn_intra_i8):
  // Qwen4-35B-A3B. Not Flash-Next, where its loss is not judged; a tensor-parallel card of it has Qwen3.8's 8 / 24
  // heads and so the same binaries.
  bool gdn_intra_i8 = false;
  // Not the checkpoint's either: a vision tower is loaded (`--vision`), so the target's attention and indexer preps
  // bind their M-RoPE twins (kernels::qwen4exp::shapes_of gives the set's kMropeSets form) and every prompt chunk
  // stages its rotary positions; false binds the plain binaries at index positions.
  bool mrope = false;
  // int4 split-K (gemv.cl S, layout 0): Qwen3.8's map at the nearest shapes
  // (q||k||v S2); out_proj / o_proj S8 (a tp card's half at S4 launches 640 sub-groups
  // instead of 320, and a tp slice stays one card's). qkv||z is S 1, fixed: gdn_step and prep_gated_head read S 1
  // (prep.cl:118-123).
  uint32_t gdn_out_s = 0, qkvg_s = 0, o_s = 0;
  // Layer l's kind from config.json's layer_types (1: QSA, 0: GDN) - Flash-Next's QSA at l % 4 == 3, any
  // other list a config gives. At least `layers` entries (a --layers N prefix keeps the full list).
  std::vector<uint8_t> qsa_layer;

  bool is_qsa(uint32_t l) const { return qsa_layer.at(l) != 0; }
  bool dense() const { return dense_inter != 0; }
  bool has_ple() const { return ple_layer != kNoPle; }
  uint32_t qsa_before(uint32_t l) const;               // QSA layers in [0, l)
  uint32_t gdn_before(uint32_t l) const;               // GDN layers in [0, l)
  uint32_t hc_n() const { return hc * hidden; }                        // 10240
  uint32_t hc_down_n() const { return hc_low + hc; }                   // 324 (down's 320 + block_inject's 4)
  uint32_t hc_down_rows() const { return (hc_down_n() + 15) / 16 * 16; }   // 336: gemv_bf16's 16-column tiles
  uint32_t conv_rows() const;                                          // 10240 = (16 + 16 + 48) x 128
  uint32_t gdn_z_n() const { return gdn_v_heads * gdn_head; }          // 6144
  uint32_t qkvz_n() const;                                             // 16384: qkv 10240 | z 6144
  uint32_t ab_n() const { return 2 * gdn_v_heads; }                    // 96, padded to 128 on the device
  static constexpr uint32_t kAbPaddedN = 128;
  uint32_t q_n() const { return q_heads * head_dim; }                  // 6144
  uint32_t kv_n() const { return kv_heads * head_dim; }                // 512
  uint32_t qkvg_n() const { return 2 * q_n() + 2 * kv_n(); }           // 13312: q||gate per head | k | v
  uint32_t idx_n() const { return (idx_heads + 1) * idx_dim; }         // 640: 4 query heads + 1 raw key
  uint32_t gqa() const { return q_heads / kv_heads; }                  // 12
  uint32_t block_topk() const { return idx_budget / idx_compress; }    // 512
  uint32_t max_visible() const { return idx_budget + idx_compress - 1; }   // 2051
  uint32_t router_n() const;                                           // 528: 512 + the shared gate's row, to 16
  static constexpr uint32_t kRouteLanes = 256;
  uint32_t ple_e() const { return ple_heads * ple_dim; }               // 2560
  uint32_t ple_kv_n() const { return hc_n() + hidden; }                // 12800: key 10240 | value 2560
  uint32_t ple_ring() const { return (ple_conv_taps - 1) * ple_dilation; }   // 9
  static std::string layer_prefix(uint32_t l);                         // "model.language_model.layers.<l>."
  Q4Linear linear(Q4LinearId id) const;                                // throws on kCount
  // fp32 [max_len][2][rope_dims / 2] (loader::q4_rope_table, attn.cl's form): 256 B a position.
  size_t rope_table_bytes(uint32_t max_len) const { return size_t(max_len) * 2 * (rope_dims / 2) * 4; }
};

// The published model, forms = ours (int4 g64 everywhere AutoRound quantises). A process-lifetime singleton.
const Qwen4ExpDesc& qwen4exp();
// config.json -> the descriptor (config-driven), by family: qwen4_exp (Qwen3.8-Flash-Next) and qwen4_moe (Qwen4-Exp's
// classes) read every width (layers and layer_types, hidden, the hyper-connections, GDN and attention heads, the
// indexer, the experts, the PLE and its layer when ple_layer_ids names one, vocab, RoPE), ngram_vocab_size_base and
// seed; qwen4 (the dense Qwen4) has no experts and no PLE keys, its MLP intermediate_size. The output gate, the forms
// the loader found in the tensor names; the family's invariants and the forms this engine implements held by
// check_qwen4exp_config. Whether the kernels are built for those widths is the capture's question
// (kernels::qwen4exp::shapes_of). The text config is `text_config`, or the top level of a text-only export
// (model_type <family>_text). Throws naming the key.
Qwen4ExpDesc qwen4exp_desc(const common::json::Value& config, const Q4Forms& forms);
// Throws std::runtime_error naming the key when config.json does not describe `d` or describes a qwen4_exp the
// engine is not written for: every structural key held to `d` (layers, layer_types, widths, heads, the indexer, the
// experts, the PLE, HC, RoPE, the output gate), and the family's invariants (indexer_kv_heads 1, indexer_budget a
// multiple of indexer_compress_ratio, the RoPE dims within the indexer's head, hc_count > 1, num_experts > 0 and top-k
// within them on a MoE model, no expert or PLE key on the dense one, at most one PLE layer and on a linear-attention
// layer, the MTP's 4 verify rows <= indexer_compress_ratio) and forms (the output gate sigmoid or silu, the default
// RoPE, norm_topk_prob, untied, no bias). Host only.
void check_qwen4exp_config(const Qwen4ExpDesc& d, const common::json::Value& config);
// "qwen4_exp" (the checkpoints) or "qwen4_exp_text" (a text-only export: the tiny model's spelling), and transformers'
// Qwen4-MoE ("qwen4_moe", the same classes) and Qwen4 ("qwen4": a dense MLP, no PLE) with their "_text" forms.
bool is_qwen4exp_model_type(const std::string& model_type);
// The model's name in user-facing text: "Qwen3.8-Flash-Next", "Qwen4-27B" (qwen4), "Qwen4-35B-A3B" (qwen4_moe), else
// d.name.
std::string q4_model_name(const Qwen4ExpDesc& d);

}  // namespace model
