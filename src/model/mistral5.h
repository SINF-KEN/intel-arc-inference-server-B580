#pragma once
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>

#include "common/json.h"

// Mistral 5 (NemoChonk) architecture descriptor and memory planner.
//
// Mistral 5 Nano (`NemoChonk-Nano-95B-A7B-Preview`) has 72 sublayers grouped
// into 40 decoder blocks by `hybrid_layer_pattern` (each mixer M or * paired
// with its immediately following FFN - or E, if present):
//   - 32 GDP (Gated DeltaProduct) linear-attention mixers: 24 k/v heads,
//     d_k=128, d_v=64, conv_kernel=4, num_householder=3, mamba2 SiLU gated
//     RMSNorm (gate-before-norm)
//   - 8 DSA (Sparse MQA) attention mixers: 16 q heads, 1 kv head, head_dim=256,
//     NoPE, FP8 lightning indexer (4 heads x 128, topk=2048)
//   - 4 dense clamped squared-ReLU FFNs (hidden_dim=12288, clamp=16.0)
//   - 28 shortcut latent MoE layers (512 routed MXFP4 experts, top-10,
//     latent_dim=768, inter=4096, scale=3.16, score-space router bias,
//     1 shared expert inter=4096)
//   - 3-stream wide residual (max_forget=0.1)
//   - 1 sequential MTP layer (SparseMQA + latent shortcut MoE, depth=3)
namespace model {

enum class M5MixerKind : uint8_t { Gdp, Dsa };
enum class M5FfnKind : uint8_t { None, Dense, Moe };
enum class M5DenseWeights : uint8_t { Int8, Int4 };

const char* m5_dense_weights_name(M5DenseWeights w);

// Default VRAM safety reserve on top of Level Zero's reported device memory (which already excludes
// Xe GuC/firmware overhead). Overridable via B70_M5_VRAM_RESERVE_MIB.
size_t mistral5_vram_reserve();

// Whether online dynamic VRAM hot-expert caching is enabled (overridable via B70_M5_DYNAMIC_VRAM=0|1).
bool mistral5_dynamic_vram_enabled(bool opt_default);

// Dynamic VRAM expert slot budget for the MTP draft MoE layer (overridable via B70_M5_DRAFT_VRAM_SLOTS).
uint32_t mistral5_draft_vram_slots(bool has_drafts, bool dynamic_vram);

struct M5BlockSpec {
  uint32_t block_idx = 0;
  uint32_t mixer_sublayer = 0;   // `layers.<mixer_sublayer>.*` holds mixer (and MoE when ffn == Moe)
  uint32_t ffn_sublayer = 0;     // `layers.<ffn_sublayer>.*` holds dense FFN when ffn == Dense
  M5MixerKind mixer = M5MixerKind::Gdp;
  M5FfnKind ffn = M5FfnKind::None;
  bool has_indexer = false;
  uint32_t gdp_idx = 0;          // index in 0..gdp_layers-1 when mixer == Gdp
  uint32_t dsa_idx = 0;          // index in 0..dsa_layers-1 when mixer == Dsa
  uint32_t moe_idx = 0;          // index in 0..moe_layers-1 when ffn == Moe
  uint32_t dense_idx = 0;        // index in 0..dense_layers-1 when ffn == Dense
};

struct Mistral5Desc {
  std::string name = "mistral5-nano";
  std::string hybrid_pattern;

  uint32_t dim = 3072;
  uint32_t n_sublayers = 72;
  uint32_t hidden_dim = 12288;
  uint32_t vocab = 262144;
  uint32_t trained_max_len = 1048576;
  float norm_eps = 1e-5f;
  float clamp_scale = 16.0f;

  // Wide residual
  uint32_t num_residuals = 3;
  float max_forget = 0.1f;

  // GDP (Gated DeltaProduct)
  uint32_t gdp_k_heads = 24;
  uint32_t gdp_v_heads = 24;
  uint32_t gdp_k_dim = 128;
  uint32_t gdp_v_dim = 64;
  uint32_t gdp_conv_k = 4;
  uint32_t gdp_householder = 3;

  // DSA (Sparse MQA + Lightning Indexer)
  uint32_t dsa_q_heads = 16;
  uint32_t dsa_kv_heads = 1;
  uint32_t dsa_head_dim = 256;
  uint32_t idx_heads = 4;
  uint32_t idx_dim = 128;
  uint32_t idx_topk = 2048;
  float idx_norm_eps = 1e-6f;

  // MoE
  uint32_t num_experts = 512;
  uint32_t top_k = 10;
  uint32_t expert_inter = 4096;
  uint32_t expert_latent = 768;
  uint32_t num_shared = 1;
  float routed_scale = 3.16f;
  bool router_bias_score_space = true;   // true = "score", false = "logit"
  bool shortcut_moe = true;

  // MTP
  uint32_t mtp_layers = 0;
  uint32_t mtp_depth = 3;
  bool mtp_is_moe = true;
  bool mtp_shortcut_moe = true;

  // Derived block table
  std::vector<M5BlockSpec> blocks;
  uint32_t gdp_layers = 0;
  uint32_t dsa_layers = 0;
  uint32_t moe_layers = 0;
  uint32_t dense_layers = 0;

  // Derived GDP widths
  uint32_t gdp_q_dim() const { return gdp_k_heads * gdp_k_dim; }
  uint32_t gdp_k_dim_total() const { return gdp_k_heads * gdp_householder * gdp_k_dim; }
  uint32_t gdp_v_dim_total() const { return gdp_v_heads * gdp_householder * gdp_v_dim; }
  uint32_t gdp_conv_dim() const { return gdp_q_dim() + gdp_k_dim_total() + gdp_v_dim_total(); }
  uint32_t gdp_out_dim() const { return gdp_v_heads * gdp_v_dim; }
  uint32_t gdp_qkvg_dim() const { return gdp_conv_dim() + gdp_out_dim(); }
  uint32_t gdp_decay_beta_dim() const { return gdp_v_heads * (1 + gdp_householder); }

  // Derived DSA widths
  uint32_t dsa_q_dim() const { return dsa_q_heads * dsa_head_dim; }
  uint32_t dsa_kv_dim() const { return dsa_kv_heads * dsa_head_dim; }
  uint32_t dsa_qkv_dim() const { return dsa_q_dim() + 2 * dsa_kv_dim(); }

  // MXFP4 bytes of one routed expert: w1_q + w1_s + w2_q + w2_s
  size_t mxfp4_w1_q_bytes() const { return size_t(expert_inter) * (expert_latent / 2); }
  size_t mxfp4_w1_s_bytes() const { return size_t(expert_inter) * (expert_latent / 32); }
  size_t mxfp4_w2_q_bytes() const { return size_t(expert_latent) * (expert_inter / 2); }
  size_t mxfp4_w2_s_bytes() const { return size_t(expert_latent) * (expert_inter / 32); }
  size_t mxfp4_expert_bytes() const {
    return mxfp4_w1_q_bytes() + mxfp4_w1_s_bytes() + mxfp4_w2_q_bytes() + mxfp4_w2_s_bytes();
  }
  size_t total_routed_experts() const { return size_t(moe_layers) * num_experts; }
};

Mistral5Desc parse_mistral5_params(const common::json::Value& params, uint32_t blocks_limit = 0);

struct M5Options {
  uint32_t chunk = 32;
  uint32_t drafts = 0;
  bool dpas = false;
  bool int8_gate = false;
  bool int4_head = false;
  uint32_t cpu_threads = 0;
  size_t prefix_bytes = 0;
  bool funnel_head = false;
  bool dynamic_vram = true;
};

struct Mistral5Plan {
  M5Options options;
  size_t ram_draft = 0;
  size_t ram_funnel_head = 0;
  bool fits = false;
  uint32_t max_len = 0;
  M5DenseWeights dense_weights = M5DenseWeights::Int8;

  // VRAM breakdown (bytes)
  size_t vram_budget = 0;
  size_t vram_lm_head = 0;
  size_t vram_draft_head = 0;
  size_t vram_dense = 0;
  size_t vram_small = 0;
  size_t vram_kv_state = 0;
  size_t vram_scratch = 0;
  size_t vram_fixed = 0;
  size_t vram_experts = 0;
  uint32_t vram_experts_per_layer = 0;
  uint32_t vram_experts_total = 0;
  uint32_t vram_draft_experts = 0;

  // Host RAM breakdown (bytes)
  size_t ram_budget = 0;
  size_t ram_experts = 0;
  uint32_t ram_experts_per_layer = 0;
  uint32_t ram_experts_total = 0;

  // NVMe tier (experts backed directly by safetensors shards on disk)
  uint32_t nvme_experts_total = 0;
};

Mistral5Plan plan_mistral5(const Mistral5Desc& d, uint32_t max_len, size_t vram_total, size_t vram_reserve,
                           size_t host_ram_budget, M5DenseWeights dense_weights = M5DenseWeights::Int8,
                           M5Options options = {});

}  // namespace model
