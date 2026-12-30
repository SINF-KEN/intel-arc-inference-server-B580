#pragma once
#include <cstdint>
#include <functional>
#include <span>
#include <memory>
#include <string>
#include <vector>

#include "cpu/expert_int4.h"
#include "cpu/expert_mxfp4.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/gpu_trace.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/sync_event.h"
#include "loader/mistral5_loader.h"

namespace runtime::mistral5 {

struct M5Stats {
  uint64_t vram_expert_hits = 0;
  uint64_t host_expert_evals = 0;
  uint64_t ram_hits = 0;
  uint64_t nvme_misses = 0;
  uint64_t vram_promotions = 0;
  uint64_t steps = 0;
  uint64_t drafted = 0, accepted = 0;
  double total_gen_ms = 0.0;
  double tok_per_s = 0.0;
  // Per-step average breakdown (ms)
  double stepA_sync_ms = 0.0;
  double cpu_fetch_ms = 0.0;
  double cpu_compute_ms = 0.0;
  double tail_sync_ms = 0.0;
};

// Single-card Mistral 5 Nano runtime engine on Level Zero + Zen 4 AVX-512 CPU hybrid MoE.
//
// Exploits Mistral 5's `shortcut_moe_pos1` architecture:
//   At the start of every MoE block, the GPU computes both the mixer input and the
//   shortcut MoE input from the pre-mixer 3-stream wide residual, runs the router +
//   768-dim latent down-projection, and hands off just 1.6 KB (768 bf16 + 10 route ids)
//   to the CPU AVX-512 worker pool. While the CPU evaluates all non-VRAM routed experts
//   at ~55 GB/s DDR5, the GPU concurrently runs the entire GDP/DSA mixer, wide-residual
//   write, shared expert, and VRAM-resident hot experts.
class Mistral5Engine {
 public:
  Mistral5Engine(l0::Context& ctx, loader::Mistral5LoadedModel model, uint32_t max_len);
  ~Mistral5Engine();
  Mistral5Engine(const Mistral5Engine&) = delete;
  Mistral5Engine& operator=(const Mistral5Engine&) = delete;

  void reset();
  using BlockHook = std::function<void(uint32_t, bool)>;
  uint32_t ingest(const std::vector<uint32_t>& ids, const BlockHook& hook = {});
  static constexpr uint32_t kBlock = 2048;
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t rows) const;
  size_t head_bytes() const { return vocab() * sizeof(float) + sizeof(uint32_t); }
  void save_state(void* host);
  void load_state(const void* host, uint32_t pos);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t begin, uint32_t end, const void* host);
  void save_head(void* host);
  void load_head(const void* host);
  uint32_t max_drafts() const { return model_.plan.options.drafts; }
  uint32_t drafted() const { return last_drafts_; }
  // For sampled requests the caller draws from the current logits with the
  // same position and history on both the draft and the verification row.
  using Sample = std::function<uint32_t(std::span<const uint32_t>)>;
  std::vector<uint32_t> step_many(uint32_t k) { return step_many(k, pending_, {}); }
  std::vector<uint32_t> step_many(uint32_t k, uint32_t anchor, const Sample& sample, bool fixed_k = false,
                                  float sample_temp = 0.0f);
  // Verify externally proposed drafts (e.g. prompt lookup) without running MTP draft passes.
  std::vector<uint32_t> step_verify(uint32_t anchor, std::span<const uint32_t> drafts, const Sample& sample = {},
                                    float sample_temp = 0.0f);
  void truncate_to(uint32_t pos);
  // Step one token id and return greedy argmax next token id.
  uint32_t step(uint32_t token_id, bool prefetch_sample = false, float sample_temp = 0.0f);
  // Generate `n` greedy tokens starting from `pending_` (set by ingest or previous step).
  std::vector<uint32_t> generate(uint32_t n, const std::function<void(uint32_t)>& on_token = {});

  // Read full vocab fp32 logits [vocab] from the last step.
  void read_logits_into(float* dst);
  // Current row's full vocab fp32 logits in pinned host USM (valid until next logits/read_logits call).
  const float* read_logits();
  // When the current row is a Q2+INT8-rescored draft step, unpack its rescored (id, logit)
  // candidates (at most kDraftRescoreCands) and return the count, or 0 if full-vocab logits apply.
  static constexpr uint32_t kFunnelBuckets = 256;
  static constexpr uint32_t kDraftPerBucket = 2;
  static constexpr uint32_t kDraftRescoreCands = kFunnelBuckets * kDraftPerBucket;
  static constexpr uint32_t kTopLogits = 64;
  uint32_t read_draft_candidates(uint32_t* ids, float* vals) const;
  bool top_logits_ready(uint32_t& row_idx) const {
    if (!top_logits_valid_) return false;
    row_idx = logit_row_;
    return true;
  }
  const uint32_t* top_cand_ids() const { return h_cand_ids_usm_.as<uint32_t>(); }
  const float* top_cand_vals() const { return h_cand_vals_usm_.as<float>(); }
  double top_softmax_sum(uint32_t row_idx, float temp) const {
    if (!top_sum_valid_ || temp <= 0.0f || top_sum_temp_ != temp) return 0.0;
    const float* p = h_cand_sum_usm_.as<float>() + size_t(row_idx) * 64u;
    double sum = 0.0;
    for (uint32_t c = 0; c < 64u; ++c) sum += double(p[c]);
    return sum;
  }

  uint32_t pos() const { return pos_; }
  uint32_t max_len() const { return max_len_; }
  uint32_t pending() const { return pending_; }
  uint32_t vocab() const { return model_.desc.vocab; }
  const model::Mistral5Desc& desc() const { return model_.desc; }
  const loader::Mistral5LoadedModel& model() const { return model_; }
  M5Stats stats() const;
  void load_profile_counts(const std::string& path);
  void save_profile(const std::string& path) const;
  void reset_stats();

 private:
  // m5_funnel_topk writes four ids per bucket. The draft head rescores
  // the first two in each bucket, the full head rescores the global top 512.
  static constexpr uint32_t kFunnelPerBucket = 4;
  static constexpr uint32_t kStage1Top = kFunnelBuckets * kFunnelPerBucket;
  static constexpr uint32_t kRescoreTop = 512;
  static constexpr uint32_t kArgmaxGroups = 256;

  void load_kernels();
  void alloc_state();
  void init_dynamic_vram();
  int32_t pick_vram_victim(uint32_t layer_idx, uint32_t cand_exp, bool for_commit) const;
  void poll_vram_promotions(int32_t skip_layer, bool allow_swizzle, uint32_t max_commits, bool force_wait,
                            bool only_draft = false);
  void record_vram_candidates(uint32_t layer_idx, uint32_t block_idx, bool is_draft,
                              std::span<const uint32_t> miss_ids);
  void pump_vram_promotions(uint32_t max_copies, double budget_ms = 0.0, bool prioritize_empty = false);
  void trace_launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, const char* cat, const char* name,
                    uint32_t rows = 1, uint64_t flow_in = 0, uint64_t flow_out = 0);
  void trace_copy(void* dst, const void* src, size_t bytes, const char* name, uint64_t flow_in = 0,
                  uint64_t flow_out = 0);
  void trace_fill(void* dst, uint32_t pattern, size_t bytes, const char* name, uint64_t flow_out = 0);
  void trace_drain();
  void linear(const loader::M5Linear& lin, const void* x, void* out, uint32_t rows, bool split,
              const char* label = "m5_linear", float clamp_scale = 0.0f);
  void bf16_linear(const loader::M5Bf16Linear& lin, const void* x, void* out, uint32_t rows,
                   const char* label = "m5_gemv_bf16");
  void read_norm(const l0::Mem& read, const l0::Mem& norm, void* dst, uint32_t rows,
                 const char* label = "m5_wide_read_norm");
  void wide_write(const loader::M5WideConn& conn, const l0::Mem& update, bool extra, uint32_t rows,
                  const char* label = "m5_wide_write");
  void run_mixer(const loader::M5BlockWeights& bw, uint32_t pos, uint32_t rows, bool kv_only = false);
  void run_block(const loader::M5BlockWeights& bw, uint32_t pos, uint32_t rows);
  void project_draft(const uint16_t* embedding, const uint16_t* hidden, uint32_t rows);
  // For a single draft row, return the winning score's estimated share.
  double logits(const void* hidden, uint32_t rows, bool check_draft = false, bool is_draft = false,
                bool prefetch_sample = false, float sample_temp = 0.0f);
  void forward(std::span<const uint32_t> ids, bool prompt, bool head, bool prefetch_sample = false,
               float sample_temp = 0.0f);
  std::vector<uint32_t> verify_burst(std::vector<uint32_t>& ids, const Sample& sample, double step_t0,
                                     uint64_t nvme0, uint64_t vram0, uint64_t host0, float sample_temp = 0.0f);
  void transfer_state(void* host, bool load);
  void transfer_kv(uint32_t begin, uint32_t end, void* host, bool load);

  l0::Context& ctx_;
  loader::Mistral5LoadedModel model_;
  uint32_t max_len_ = 0;
  uint32_t pos_ = 0;
  uint32_t pending_ = 0;
  uint32_t capacity_ = 0, idx_batch_cap_ = 1, verify_start_ = 0, logit_row_ = 0, last_drafts_ = 0;
  uint32_t gdp_slot_ = 0, verify_gdp_slot_ = 0, gdp_slots_ = 1;
  bool dpas_ = false, verifying_ = false;
  size_t conv_bytes_ = 0, rec_bytes_ = 0;
  uint64_t drafted_ = 0, accepted_ = 0;

  l0::CmdList imm_;   // immediate command list for low-overhead per-block async overlap
  l0::CmdList copy_cl_;   // dedicated copy-engine immediate list for async VRAM expert promotion
  std::unique_ptr<l0::GpuTraceRing> gpu_trace_;
  int32_t trace_block_ = -1;

  // Compiled GPU modules & kernels
  std::unique_ptr<l0::Module> mod_wide_, mod_gdp_, mod_dsa_, mod_moe_, mod_lin_, mod_cand_;
  std::unique_ptr<l0::Module> mod_funnel_q2_[4];
  std::unique_ptr<l0::Kernel> k_wide_init_, k_wide_read_, k_wide_write_, k_wide_write_read_, k_gate_down_,
      k_up_wide_write_, k_rmsnorm_add_, k_clamped_relu2_, k_f32_to_bf16_;
  std::unique_ptr<l0::Kernel> k_gdp_conv_, k_gdp_step_;
  std::unique_ptr<l0::Kernel> k_dsa_ln_, k_dsa_idx_k_, k_dsa_kv_store_, k_dsa_idx_score_, k_dsa_attn_;
  std::unique_ptr<l0::Kernel> k_route_, k_vram_union_, k_exp_w1_, k_exp_w2_, k_exp_w2_combine_,
      k_swizzle_expert_, k_unswizzle_expert_;
  std::unique_ptr<l0::Kernel> k_linear_, k_dpas_, k_mtp_input_, k_gemv_bf16_, k_gemv_bf16_ksplit_, k_argmax_s1_,
      k_argmax_s2_, k_funnel_topk_, k_rescore_i8_, k_draft_select_, k_softmax_sum_, k_cand_s1_, k_cand_s2_;
  std::unique_ptr<l0::Kernel> k_funnel_q2_[4];

  // Persistent model state (GDP conv + recurrent state, DSA KV + indexer K cache)
  std::vector<l0::Mem> gdp_conv_state_;   // [32]: bf16 [3][16896]
  std::vector<l0::Mem> gdp_rec_state_;    // [32]: fp32 [24][128][64]
  std::vector<l0::Mem> dsa_kv_cache_;     // [8]: bf16 [max_len][512]
  std::vector<l0::Mem> dsa_idx_k_cache_;  // [8]: bf16 [max_len][128]

  // Row-major scratch. Dimensions below describe one row.
  l0::Mem d_hidden_;          // previous committed row followed by target rows
  l0::Mem d_mtp_input_, d_mtp_hidden_, d_mtp_proj_;
  l0::Mem d_embed_;            // bf16 [3072]
  l0::Mem d_streams_;          // bf16 [3][3072]
  l0::Mem d_h_attn_;           // bf16 [3072]
  l0::Mem d_h_shortcut_;       // bf16 [3072]
  l0::Mem d_h_ffn_;            // bf16 [3072]
  l0::Mem d_qkvg_f32_;         // fp32 [18432] (shared for GDP qkvg / DSA qkv / dense w1)
  l0::Mem d_qkv_conv_bf16_;    // bf16 [16896]
  l0::Mem d_decay_beta_f32_;   // fp32 [96]
  l0::Mem d_mixer_o_bf16_;     // bf16 [4096] (GDP 1536 or DSA 4096)
  l0::Mem d_mixer_out_f32_;    // fp32 [3072]
  l0::Mem d_idx_q_in_;         // bf16 [3072]
  l0::Mem d_idx_q_f32_;        // fp32 [512]
  l0::Mem d_idx_k_f32_;        // fp32 [128]
  l0::Mem d_idx_w_f32_;        // fp32 [4]
  l0::Mem d_idx_scores_f32_;   // fp32 [max_len]
  l0::Mem d_topk_idx_;         // int32 [2048]
  l0::Mem d_ffn_h_bf16_;       // bf16 [12288]
  l0::Mem d_ffn_out_f32_;      // fp32 [3072]
  l0::Mem d_route_logits_;     // fp32 [512]
  l0::Mem d_stepA_pack_;       // [top_k u32 | top_k f32 | expert_latent f32]
  l0::Mem d_vram_union_meta_;  // [nb | bvslot | bcnt | brs] (~16 KiB)
  l0::Mem d_latent_bf16_;      // bf16 [768]
  l0::Mem d_exp_h_bf16_;       // bf16 [10][4096]
  l0::Mem d_gpu_y_f32_;        // fp32 [768]
  l0::Mem d_cpu_y_f32_;        // fp32 [768]
  l0::Mem d_routed_norm_bf16_; // bf16 [768]
  l0::Mem d_routed_out_f32_;   // fp32 [3072]
  l0::Mem d_logits_f32_;       // fp32 [vocab]
  l0::Mem d_arg_ids_;          // u32 [256]
  l0::Mem d_arg_vals_;         // fp32 [256]
  l0::Mem d_arg_out_;          // u32 [1]
  l0::Mem d_funnel_ids_;       // u32 [verify * 1024]
  l0::Mem d_funnel_vals_;      // fp32 [verify * 1024]
  l0::Mem d_cand_part_;        // fp32 [verify * 64 * 64 * 2]
  l0::Mem d_cand_ids_;         // u32 [verify * 64]
  l0::Mem d_cand_vals_;        // fp32 [verify * 64]
  l0::Mem d_cand_sum_;         // fp32 [verify * 64] (per-chunk softmax exp sums)

  // Host buffers + CPU AVX-512 pool for cold experts
  l0::Mem h_embed_usm_;   // Pinned Host USM: bf16 [3072]
  l0::Mem h_stepA_usm_;   // Pinned Host USM: [top_k u32 | top_k f32 | expert_latent f32]
  l0::Mem h_pf_usm_[2];   // Ping-pong Pinned Host USM: [top_k u32] + seq stamp for speculative L->L+1 prefetch
  l0::Mem h_cpu_y_usm_;   // Pinned Host USM: fp32 [moe_layers][768] (zero-race per-layer handoff)
  l0::Mem h_next_id_usm_; // Pinned Host USM: u32 [1]
  l0::Mem h_logits_usm_[2];    // Pinned Host USM ping-pong: fp32 [vocab] each for zero-bounce D2H
  l0::Mem h_cand_ids_usm_;     // Pinned Host USM: u32 [verify * 64]
  l0::Mem h_cand_vals_usm_;    // Pinned Host USM: fp32 [verify * 64]
  l0::Mem h_cand_sum_usm_;     // Pinned Host USM: fp32 [verify * 64]
  int32_t prefetched_row_ = -1;
  uint32_t prefetched_slot_ = 0;
  bool draft_cands_valid_ = false;
  bool top_logits_valid_ = false;
  bool top_sum_valid_ = false;
  float top_sum_temp_ = 0.0f;
  l0::Mem h_funnel_x_usm_;     // Pinned Host USM: bf16 [verify * dim]
  l0::Mem h_funnel_ids_usm_;   // Pinned Host USM: u32 [verify * 1024]
  l0::Mem h_funnel_vals_usm_;  // Pinned Host USM: fp32 [verify * 1024]
  std::vector<uint32_t> funnel_cand_ids_;
  std::vector<uint32_t> funnel_row_cands_;
  std::vector<float> funnel_exact_scores_;
  bool funnel_scores_valid_ = false;
  std::vector<float> h_cpu_scratch_;
  std::vector<cpu::Mxfp4Row> cpu_rows_;
  std::vector<float> h_idx_scores_;
  std::vector<int32_t> h_topk_idx_;
  std::unique_ptr<cpu::Pool> cpu_pool_;
  cpu::Isa cpu_isa_ = cpu::Isa::Avx2;

  // Online dynamic VRAM hot-expert cache: decoupled pinned Host USM H2D/D2H queues
  // (8 H2D + 4 D2H = 12 staging slots, zero extra host RAM vs coupled 6+6 ring) feeding a
  // 6-slot VRAM staging ring so copy_cl_ streams promotions continuously across all 28 MoE blocks.
  static constexpr uint32_t kPromoteRing = 6;
  static constexpr uint32_t kHostProm = 8;
  static constexpr uint32_t kHostEvict = 4;
  bool prefetch_enabled_ = true;
  bool block2_shadow_enabled_ = true;
  uint32_t pf_seq_ = 0;
  bool dynamic_vram_ = false;
  bool evict_w1_paired_ = false;
  uint32_t promo_thresh_cold_ = 1;
  uint32_t promo_margin_ = 2;
  uint32_t promo_copies_lm_ = 8;
  uint32_t promo_copies_draft_ = 2;
  l0::Mem d_promote_stage_;
  l0::Mem d_evict_stage_;
  l0::Mem h_promote_stage_;   // Pinned Host USM: [kHostProm][exp_bytes]
  l0::Mem h_evict_stage_;     // Pinned Host USM: [kHostEvict][exp_bytes]
  std::unique_ptr<l0::SyncEventPool> promote_events_;
  struct PromoteSlot {
    enum class State : uint8_t { Free, CopyingH2D, CopiedH2D, Swizzling, CopyingD2H };
    State state = State::Free;
    bool is_draft = false;
    uint32_t layer_idx = 0;
    uint32_t block_idx = 0;
    uint32_t exp_id = 0;
    int32_t evicted_exp = -1;
    uint32_t ram_slot = UINT32_MAX;
    uint32_t layout_flags = 0;
    int32_t host_idx = -1;
  };
  struct HostPromoteSlot {
    enum class State : uint8_t { Free, Staged, InFlightH2D };
    State state = State::Free;
    bool is_draft = false;
    uint32_t layer_idx = 0;
    uint32_t block_idx = 0;
    uint32_t exp_id = 0;
    uint32_t ram_slot = UINT32_MAX;
    uint32_t layout_flags = 0;
  };
  struct HostEvictSlot {
    enum class State : uint8_t { Free, InFlightD2H, ReadyForRam };
    State state = State::Free;
    uint32_t layer_idx = 0;
    uint32_t exp_id = 0;
    int32_t evicted_exp = -1;
    uint32_t ram_slot = UINT32_MAX;
  };
  PromoteSlot promote_ring_[kPromoteRing]{};
  HostPromoteSlot host_prom_q_[kHostProm]{};
  HostEvictSlot host_evict_q_[kHostEvict]{};
  struct PendingPromo {
    uint32_t layer_idx = 0;
    uint32_t block_idx = 0;
    uint32_t exp_id = 0;
    bool is_draft = false;
  };
  std::vector<PendingPromo> pending_promos_;
  struct VramLayerCache {
    uint32_t block_idx = 0;
    bool is_draft = false;
    bool is_dsa = false;
    uint32_t capacity = 0;
    uint32_t empty_slots = 0;
    std::vector<int32_t> slot_owner;
    std::vector<uint32_t> slot_promo_ep;
    std::vector<uint32_t> heat;
    std::vector<uint32_t> last_ep;
    std::vector<uint8_t> inflight;
    uint32_t epoch = 0;
    uint32_t decay_accum = 0;
  };
  std::vector<VramLayerCache> vram_cache_;
  std::vector<uint32_t> promo_miss_ids_;
  std::vector<uint8_t> promo_miss_seen_;
  uint64_t vram_promotions_ = 0;

  uint64_t vram_hits_ = 0;
  uint64_t host_evals_ = 0;
  uint64_t steps_ = 0;
  double acc_stepA_ms_ = 0.0;
  double acc_fetch_ms_ = 0.0;
  double acc_cpu_ms_ = 0.0;
  double acc_tail_ms_ = 0.0;
  double last_gen_ms_ = 0.0;
  double last_tok_per_s_ = 0.0;
  std::vector<uint32_t> route_counts_;   // [moe_layers * num_experts]
};

}  // namespace runtime::mistral5
