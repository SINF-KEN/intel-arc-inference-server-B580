#include "model/mistral5.h"

#include <algorithm>
#include <cstdlib>
#include <stdexcept>

namespace model {
namespace {

uint32_t req_u32(const common::json::Value& obj, const char* key) {
  const auto* v = obj.find(key);
  if (!v || !v->is_number()) throw std::runtime_error(std::string("params.json missing numeric field: ") + key);
  return uint32_t(v->num());
}

float opt_f32(const common::json::Value& obj, const char* key, float def) {
  const auto* v = obj.find(key);
  return (v && v->is_number()) ? float(v->num()) : def;
}

uint32_t opt_u32(const common::json::Value& obj, const char* key, uint32_t def) {
  const auto* v = obj.find(key);
  return (v && v->is_number()) ? uint32_t(v->num()) : def;
}

size_t linear_bytes(uint32_t K, uint32_t N, M5DenseWeights w) {
  if (w == M5DenseWeights::Int8) {
    return size_t(K) * N + size_t(N) * sizeof(float);
  }
  // INT4 g64 layout 0/1: 4 bits/weight + 16-bit scale per 64 weights
  return (size_t(K) * N) / 2 + (size_t(K) / 64) * N * 2;
}

}  // namespace

const char* m5_dense_weights_name(M5DenseWeights w) {
  return w == M5DenseWeights::Int4 ? "int4" : "int8";
}

size_t mistral5_vram_reserve() {
  constexpr size_t kDefaultMiB = 256;
  if (const char* env = std::getenv("B70_M5_VRAM_RESERVE_MIB"); env && *env) {
    char* end = nullptr;
    const unsigned long long mib = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0' && mib >= 128 && mib <= 4096) return size_t(mib) << 20;
  }
  return kDefaultMiB << 20;
}

bool mistral5_dynamic_vram_enabled(bool opt_default) {
  if (const char* env = std::getenv("B70_M5_DYNAMIC_VRAM"); env && *env) {
    if (env[0] == '0' && env[1] == '\0') return false;
    if (env[0] == '1' && env[1] == '\0') return true;
  }
  return opt_default;
}

uint32_t mistral5_draft_vram_slots(bool has_drafts, bool dynamic_vram) {
  if (!has_drafts || !dynamic_vram) return 0;
  constexpr uint32_t kDefaultDraftSlots = 48;
  if (const char* env = std::getenv("B70_M5_DRAFT_VRAM_SLOTS"); env && *env) {
    char* end = nullptr;
    const unsigned long long n = std::strtoull(env, &end, 10);
    if (end != env && *end == '\0' && n <= 512) return uint32_t(n);
  }
  return kDefaultDraftSlots;
}

Mistral5Desc parse_mistral5_params(const common::json::Value& params, uint32_t blocks_limit) {
  if (!params.is_object()) throw std::runtime_error("params.json is not an object");
  Mistral5Desc d;
  d.dim = req_u32(params, "dim");
  d.n_sublayers = req_u32(params, "n_layers");
  d.hidden_dim = req_u32(params, "hidden_dim");
  d.vocab = req_u32(params, "vocab_size");
  d.trained_max_len = opt_u32(params, "max_position_embeddings", 1048576);
  d.norm_eps = opt_f32(params, "norm_eps", 1e-5f);
  d.clamp_scale = opt_f32(params, "squared_relu_tanh_clamp_scale", 16.0f);

  const auto* pat_v = params.find("hybrid_layer_pattern");
  if (!pat_v || !pat_v->is_string()) throw std::runtime_error("params.json missing hybrid_layer_pattern");
  d.hybrid_pattern = pat_v->str();
  if (d.hybrid_pattern.size() != d.n_sublayers) {
    throw std::runtime_error("hybrid_layer_pattern length does not match n_layers");
  }

  // Wide residual
  if (const auto* res = params.find("residual"); res && res->is_object()) {
    if (const auto* wr = res->find("wide_residual"); wr && wr->is_object()) {
      d.num_residuals = opt_u32(*wr, "num_residuals", 3);
      if (const auto* ret = wr->find("retention"); ret && ret->is_object()) {
        d.max_forget = opt_f32(*ret, "max_forget", 0.1f);
      }
    }
  }

  // GDP
  const auto* gdp = params.find("gdp");
  if (!gdp || !gdp->is_object()) throw std::runtime_error("params.json missing gdp section");
  d.gdp_k_heads = req_u32(*gdp, "n_qk_heads");
  d.gdp_v_heads = req_u32(*gdp, "n_v_heads");
  d.gdp_k_dim = req_u32(*gdp, "qk_head_dim");
  d.gdp_v_dim = req_u32(*gdp, "v_head_dim");
  d.gdp_conv_k = opt_u32(*gdp, "conv_kernel_size", 4);
  d.gdp_householder = opt_u32(*gdp, "num_householder", 3);

  // DSA
  d.dsa_q_heads = req_u32(params, "n_heads");
  d.dsa_kv_heads = req_u32(params, "n_kv_heads");
  d.dsa_head_dim = req_u32(params, "head_dim");
  if (const auto* dsa = params.find("dsa"); dsa && dsa->is_object()) {
    d.idx_topk = opt_u32(*dsa, "topk", 2048);
    d.idx_heads = opt_u32(*dsa, "n_heads", 4);
    d.idx_dim = opt_u32(*dsa, "head_dim", 128);
    d.idx_norm_eps = opt_f32(*dsa, "norm_eps", 1e-6f);
  }

  // MoE
  const auto* moe = params.find("moe");
  if (!moe || !moe->is_object()) throw std::runtime_error("params.json missing moe section");
  d.num_experts = req_u32(*moe, "num_experts");
  d.top_k = req_u32(*moe, "num_experts_per_tok");
  d.expert_inter = req_u32(*moe, "expert_hidden_dim");
  d.expert_latent = req_u32(*moe, "expert_latent_dim");
  d.num_shared = opt_u32(*moe, "num_shared_experts", 1);
  d.routed_scale = opt_f32(*moe, "routed_scale", 3.16f);
  if (const auto* bs = moe->find("router_bias_space"); bs && bs->is_string()) {
    d.router_bias_score_space = (bs->str() == "score");
  }
  if (const auto* sc = moe->find("shortcut_moe_pos1"); sc && sc->is_bool()) {
    d.shortcut_moe = sc->boolean();
  }

  // MTP
  if (const auto* mtp = params.find("mtp"); mtp && mtp->is_object()) {
    d.mtp_layers = opt_u32(*mtp, "n_layers", 1);
    d.mtp_depth = opt_u32(*mtp, "depth", 3);
    if (const auto* im = mtp->find("is_moe"); im && im->is_bool()) d.mtp_is_moe = im->boolean();
    if (const auto* sm = mtp->find("shortcut_moe"); sm && sm->is_bool()) d.mtp_shortcut_moe = sm->boolean();
  }

  // Group sublayers into blocks: each mixer ('M' or '*') starts a block;
  // an immediately following '-' (dense) or 'E' (MoE) attaches to that block.
  for (uint32_t i = 0; i < d.n_sublayers; ++i) {
    const char sym = d.hybrid_pattern[i];
    if (sym == 'M' || sym == '*') {
      M5BlockSpec b;
      b.block_idx = uint32_t(d.blocks.size());
      b.mixer_sublayer = i;
      b.ffn_sublayer = i;
      b.mixer = (sym == 'M') ? M5MixerKind::Gdp : M5MixerKind::Dsa;
      b.has_indexer = (sym == '*');
      if (b.mixer == M5MixerKind::Gdp) {
        b.gdp_idx = d.gdp_layers++;
      } else {
        b.dsa_idx = d.dsa_layers++;
      }
      d.blocks.push_back(b);
    } else if ((sym == '-' || sym == 'E') && !d.blocks.empty() && d.blocks.back().ffn == M5FfnKind::None) {
      M5BlockSpec& b = d.blocks.back();
      if (sym == '-') {
        b.ffn = M5FfnKind::Dense;
        b.ffn_sublayer = i;
        b.dense_idx = d.dense_layers++;
      } else {
        b.ffn = M5FfnKind::Moe;
        // In Mistral 5 consolidated checkpoints, MoE tensors sit under the mixer's sublayer index.
        b.ffn_sublayer = b.mixer_sublayer;
        b.moe_idx = d.moe_layers++;
      }
    } else {
      throw std::runtime_error("invalid hybrid_layer_pattern at index " + std::to_string(i));
    }
  }

  if (blocks_limit > 0 && blocks_limit < d.blocks.size()) {
    d.blocks.resize(blocks_limit);
    d.gdp_layers = d.dsa_layers = d.moe_layers = d.dense_layers = 0;
    for (auto& b : d.blocks) {
      if (b.mixer == M5MixerKind::Gdp) b.gdp_idx = d.gdp_layers++;
      else b.dsa_idx = d.dsa_layers++;
      if (b.ffn == M5FfnKind::Dense) b.dense_idx = d.dense_layers++;
      else if (b.ffn == M5FfnKind::Moe) b.moe_idx = d.moe_layers++;
    }
  }

  return d;
}

Mistral5Plan plan_mistral5(const Mistral5Desc& d, uint32_t max_len, size_t vram_total, size_t vram_reserve,
                           size_t host_ram_budget, M5DenseWeights dense_weights, M5Options options) {
  Mistral5Plan p;
  if (options.chunk < 1 || options.chunk > 64) throw std::invalid_argument("Mistral 5 needs a chunk of 1..64 rows");
  if (options.int4_head && options.funnel_head)
    throw std::invalid_argument("Mistral 5 cannot combine --m5-int4-head and --m5-funnel-head");
  if (options.funnel_head && (d.dim % 256 != 0 || d.vocab % 16 != 0))
    throw std::invalid_argument("Mistral 5 --m5-funnel-head requires dim % 256 == 0 and vocab % 16 == 0");
  if (options.drafts && (d.mtp_layers != 1 || !d.mtp_is_moe || !d.mtp_shortcut_moe ||
                         options.drafts > std::min(3u, d.mtp_depth)))
    throw std::invalid_argument("Mistral 5 needs a shortcut MoE prediction head and 1..3 drafts");
  p.options = options;
  p.max_len = max_len;
  p.dense_weights = dense_weights;
  p.vram_budget = vram_total > vram_reserve ? (vram_total - vram_reserve) : 0;
  // Keep the draft experts resident. They have no target routing profile.
  p.ram_draft = options.drafts ? d.num_experts * d.mxfp4_expert_bytes() : 0;
  // Funnel head stores exact row-major INT8 weights in host RAM for CPU Stage-2 rescore.
  p.ram_funnel_head = options.funnel_head ? linear_bytes(d.dim, d.vocab, M5DenseWeights::Int8) : 0;
  const size_t ram_promote_stage = (options.dynamic_vram && d.moe_layers > 0) ? (12u * d.mxfp4_expert_bytes()) : 0;
  const size_t ram_fixed = options.prefix_bytes + p.ram_draft + p.ram_funnel_head + ram_promote_stage;
  if (ram_fixed > host_ram_budget) return p;
  p.ram_budget = host_ram_budget - ram_fixed;

  if (options.funnel_head) {
    // 2-bit Lloyd-Max weights (K/4 bytes/row) + fp32 scale/row
    p.vram_lm_head = size_t(d.vocab) * (d.dim / 4) + size_t(d.vocab) * sizeof(float);
  } else {
    p.vram_lm_head = linear_bytes(d.dim, d.vocab, options.int4_head ? M5DenseWeights::Int4 : M5DenseWeights::Int8);
  }

  // Dense linears in VRAM (INT8 or INT4)
  size_t dense = 0;
  // GDP: wqkv_gate [dim -> 18432], wo [1536 -> dim]
  dense += size_t(d.gdp_layers) *
           (linear_bytes(d.dim, d.gdp_qkvg_dim(), dense_weights) +
            linear_bytes(d.gdp_out_dim(), d.dim, dense_weights));
  // DSA: wqkv [dim -> 4608], wo [4096 -> dim]
  const uint32_t ndsa = d.dsa_layers + (options.drafts != 0);
  const uint32_t nmoe = d.moe_layers + (options.drafts != 0);
  if (options.drafts) dense += linear_bytes(2 * d.dim, d.dim, M5DenseWeights::Int8);
  dense += size_t(ndsa) *
           (linear_bytes(d.dim, d.dsa_qkv_dim(), dense_weights) +
            linear_bytes(d.dsa_q_dim(), d.dim, dense_weights));
  // Dense FFN: w1 [dim -> 12288], w2 [12288 -> dim]
  dense += size_t(d.dense_layers) *
           (linear_bytes(d.dim, d.hidden_dim, dense_weights) +
            linear_bytes(d.hidden_dim, d.dim, dense_weights));
  // MoE shared experts + latent down/up projections
  const uint32_t sh_inter = d.expert_inter * d.num_shared;
  dense += size_t(nmoe) *
           (linear_bytes(d.dim, sh_inter, dense_weights) +
            linear_bytes(sh_inter, d.dim, dense_weights) +
            linear_bytes(d.dim, d.expert_latent, dense_weights) +
            linear_bytes(d.expert_latent, d.dim, dense_weights));
  p.vram_dense = dense;

  // Small BF16/FP32 tensors kept unquantized in VRAM:
  //   GDP: w_decay_beta (96 x 3072 bf16), conv1d (16896 x 4 bf16), o_norm, A_log, dt_bias
  //   DSA: indexer (wq_b 512x3072, wk 128x3072, weights_proj 4x3072, norms)
  //   MoE: gate (512 x 3072 bf16), router_biases (512 f32), norms
  size_t small = 0;
  small += size_t(d.gdp_layers) *
           (size_t(d.gdp_decay_beta_dim()) * d.dim * 2 + size_t(d.gdp_conv_dim()) * d.gdp_conv_k * 2 + 16384);
  small += size_t(ndsa) *
           (size_t(d.idx_heads * d.idx_dim + d.idx_dim + d.idx_heads) * d.dim * 2 + 32768);
  const size_t gate = options.int8_gate ? linear_bytes(d.dim, d.num_experts, M5DenseWeights::Int8)
                                        : size_t(d.num_experts) * d.dim * 2;
  small += size_t(nmoe) * (gate + 32768);
  small += size_t(d.blocks.size()) * 32768 + 65536;
  p.vram_small = small;

  // Persistent state:
  //   DSA KV cache (BF16 K + V: 2 * 256 * 2 = 1024 B/tok/layer)
  //   DSA indexer K cache (BF16 128 * 2 = 256 B/tok/layer)
  //   GDP recurrent state (BF16: 24 * 64 * 128 * 2 = 393,216 B/layer)
  //   GDP conv ring (BF16: 3 * 16896 * 2 = 101,376 B/layer)
  const size_t dsa_kv = size_t(ndsa) * max_len * (size_t(d.dsa_kv_dim()) * 4 + size_t(d.idx_dim) * 2);
  const size_t gdp_state =
      size_t(d.gdp_layers) * (size_t(d.gdp_v_heads) * d.gdp_v_dim * d.gdp_k_dim * sizeof(uint16_t) +
                              size_t(d.gdp_conv_k - 1) * d.gdp_conv_dim() * 2);
  p.vram_kv_state = dsa_kv + gdp_state;

  // Exact engine scratch budget matching Mistral5Engine::alloc_state() + 10 MiB alignment margin,
  // plus saved intermediate GDP states for zero-replay speculative rewind and dynamic promotion staging.
  const uint32_t verify = options.drafts + 1;
  const uint32_t cap = std::max(verify, options.chunk);
  const size_t per_row_bytes =
      size_t(d.dim) * (2u + 2u * d.num_residuals + 20u + (options.drafts ? 10u : 0u)) +
      size_t(std::max(d.gdp_qkvg_dim(), d.hidden_dim)) * 4u + size_t(d.gdp_conv_dim()) * 2u +
      size_t(d.gdp_decay_beta_dim()) * 4u + size_t(std::max(d.gdp_out_dim(), d.dsa_q_dim())) * 2u +
      size_t(d.idx_heads * d.idx_dim + d.idx_dim + d.idx_heads) * 4u + size_t(d.idx_topk) * 4u +
      size_t(d.hidden_dim) * 6u + size_t(d.num_experts) * 4u +
      size_t(d.top_k) * (8u + size_t(d.expert_inter) * 2u) + size_t(d.expert_latent) * 16u;
  const uint32_t idx_cap =
      std::max(1u, std::min(cap, uint32_t((16ULL << 20) / (size_t(max_len) * sizeof(float)))));
  const size_t idx_scores_bytes = size_t(idx_cap) * max_len * sizeof(float);
  const size_t logits_bytes = size_t(verify) * d.vocab * sizeof(float);
  const size_t promote_stage = (options.dynamic_vram && d.moe_layers > 0) ? (12u * d.mxfp4_expert_bytes()) : 0;
  p.vram_scratch = (10ULL << 20) + size_t(cap) * per_row_bytes + idx_scores_bytes + logits_bytes +
                   options.drafts * gdp_state + promote_stage;

  p.vram_fixed = p.vram_lm_head + p.vram_dense + p.vram_small + p.vram_kv_state + p.vram_scratch;
  if (p.vram_fixed > p.vram_budget) {
    p.fits = false;
    return p;
  }
  // Reserve a 2-bit Q2 scout in VRAM for speculative draft steps when the target head is INT8.
  // Target verification still uses the full INT8 lm_head; Stage-2 rescoring reads it directly in VRAM.
  if (options.drafts && !options.funnel_head && !options.int4_head && d.dim == 3072 && d.vocab == 262144) {
    const size_t q2_bytes = size_t(d.vocab) * (d.dim / 4) + size_t(d.vocab) * sizeof(float);
    const size_t min_exp = d.moe_layers ? size_t(d.moe_layers) * d.mxfp4_expert_bytes() : 0;
    if (p.vram_fixed + q2_bytes + min_exp <= p.vram_budget) {
      p.vram_draft_head = q2_bytes;
      p.vram_fixed += q2_bytes;
    }
  }
  // Reserve dynamic VRAM hot-expert slots for the MTP draft layer when dynamic caching is active.
  if (const uint32_t draft_slots = mistral5_draft_vram_slots(options.drafts != 0, options.dynamic_vram);
      draft_slots > 0 && d.moe_layers > 0 && d.mxfp4_expert_bytes() > 0) {
    const size_t draft_bytes = size_t(draft_slots) * d.mxfp4_expert_bytes();
    const size_t min_exp = size_t(d.moe_layers) * d.mxfp4_expert_bytes();
    if (p.vram_fixed + draft_bytes + min_exp <= p.vram_budget) {
      p.vram_draft_experts = draft_slots;
      p.vram_fixed += draft_bytes;
    }
  }
  p.fits = true;

  const size_t exp_bytes = d.mxfp4_expert_bytes();
  if (d.moe_layers > 0 && exp_bytes > 0) {
    // A target expert must stay on the same processor with speculation on or off.
    // Leave room for the largest draft pass when sizing the target pool in either mode.
    size_t fixed = p.vram_fixed;
    if (d.mtp_layers && d.mtp_depth == 3 && d.mtp_shortcut_moe && d.mtp_is_moe && options.drafts != 3) {
      auto full = options;
      full.drafts = 3;
      const auto draft = plan_mistral5(d, max_len, vram_total, vram_reserve, host_ram_budget, dense_weights, full);
      if (draft.fits) fixed = draft.vram_fixed;
    }
    const size_t vram_left = p.vram_budget - fixed;
    const uint32_t total_routed = uint32_t(d.total_routed_experts());
    p.vram_experts_total = uint32_t(std::min<size_t>(total_routed, vram_left / exp_bytes));
    p.vram_experts_per_layer = p.vram_experts_total / d.moe_layers;
    p.vram_experts = size_t(p.vram_experts_total) * exp_bytes;

    const uint32_t rem_per_layer = (total_routed - p.vram_experts_total) / d.moe_layers;
    const uint32_t max_ram_per_layer =
        uint32_t(std::min<size_t>(rem_per_layer, p.ram_budget / (size_t(d.moe_layers) * exp_bytes)));
    p.ram_experts_per_layer = max_ram_per_layer;
    p.ram_experts_total = max_ram_per_layer * d.moe_layers;
    p.ram_experts = size_t(p.ram_experts_total) * exp_bytes;

    p.nvme_experts_total = uint32_t(d.total_routed_experts()) - p.vram_experts_total - p.ram_experts_total;
  }
  return p;
}

}  // namespace model
