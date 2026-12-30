#pragma once
#include <cstdint>
#include <list>
#include <memory>
#include <mutex>
#include <string>
#include <unordered_map>
#include <vector>

#include "cpu/expert_mxfp4.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/nvme_uring.h"
#include "loader/safetensors.h"
#include "model/mistral5.h"

namespace loader {

// True when `snapshot_dir` contains a Mistral 5 (NemoChonk) params.json
// with `hybrid_layer_pattern`, `gdp`, and `wide_residual`.
bool is_mistral5_checkpoint(const std::string& snapshot_dir);

model::Mistral5Desc mistral5_checkpoint_desc(const std::string& snapshot_dir, uint32_t blocks_limit = 0);

// A quantized dense linear on device (INT8 tiled or INT4 g64 tiled).
struct M5Linear {
  uint32_t K = 0, N = 0;
  model::M5DenseWeights kind = model::M5DenseWeights::Int8;
  l0::Mem weight;   // INT8: [N/16][K/16][256B] or [K/64][N/16][1KiB]; INT4: 512B-aligned tiles ([K/256][N/16][4][512B] for wide N>=3072, else [N/16][K/64][512B])
  l0::Mem scales;   // INT8: fp32 [N]; INT4: coalesced fp16 [tile][16] matching weight tile order
};

// Small BF16 row-major linear on device (e.g. gate, w_decay_beta, indexer projections).
struct M5Bf16Linear {
  uint32_t K = 0, N = 0;
  l0::Mem weight;   // bf16 [N][K]
};

struct M5WideConn {
  l0::Mem read_logit;   // fp32 [3]
  l0::Mem write_logit;  // fp32 [3]
  l0::Mem ret_logit;    // fp32 [3]
};

struct M5GdpWeights {
  M5Linear wqkv_gate;         // [3072 -> 18432] (q=3072 | k=9216 | v=4608 | gate=1536)
  M5Linear wo;                // [1536 -> 3072]
  M5Bf16Linear w_decay_beta;  // [3072 -> 96] (decay=24 | beta=72)
  l0::Mem conv_w;             // bf16 [16896][4] (q_conv | k_conv | v_conv)
  l0::Mem A_log;              // fp32 [24]
  l0::Mem dt_bias;            // fp32 [24]
  l0::Mem o_norm_w;           // bf16 [1536]
};

struct M5DsaWeights {
  M5Linear wqkv;              // [3072 -> 4608] (q=4096 | k=256 | v=256)
  M5Linear wo;                // [4096 -> 3072]
  // Lightning indexer
  l0::Mem idx_q_norm_w;       // bf16 [3072]
  l0::Mem idx_q_norm_b;       // bf16 [3072]
  M5Bf16Linear idx_wq_b;      // [3072 -> 512]
  M5Bf16Linear idx_wk;        // [3072 -> 128]
  M5Bf16Linear idx_wproj;     // [3072 -> 4]
  l0::Mem idx_k_norm_w;       // bf16 [128]
  l0::Mem idx_k_norm_b;       // bf16 [128]
};

struct M5DenseFfnWeights {
  M5Linear w1;                // [3072 -> 12288]
  M5Linear w2;                // [12288 -> 3072]
};

struct M5MoeWeights {
  l0::Mem shortcut_read_logit;  // fp32 [3]
  l0::Mem shortcut_norm_w;      // bf16 [3072]
  M5Linear gate_i8;
  M5Bf16Linear gate;            // [3072 -> 512]
  l0::Mem router_biases;        // fp32 [512]
  M5Linear down_proj;           // [3072 -> 768]
  l0::Mem latent_norm_w;        // bf16 [768]
  M5Linear up_proj;             // [768 -> 3072]
  M5Linear shared_w1;           // [3072 -> 4096]
  M5Linear shared_w2;           // [4096 -> 3072]
  // VRAM residency map for this MoE layer: int32 [512], >= 0 = slot in layer's VRAM pool, -1 = host/NVMe
  l0::Mem vram_slot_map;
  std::vector<int32_t> host_vram_slot_map;
  // VRAM pool for hot experts of this layer: [vram_slots][3,342,336 B]
  l0::Mem vram_pool;
  uint32_t vram_slots = 0;
};

struct M5BlockWeights {
  model::M5BlockSpec spec;
  M5WideConn attn_conn;
  l0::Mem attn_norm_w;        // bf16 [3072]
  M5GdpWeights gdp;
  M5DsaWeights dsa;

  M5WideConn ffn_conn;
  l0::Mem ffn_norm_w;         // bf16 [3072]
  M5DenseFfnWeights dense;
  M5MoeWeights moe;
};

// On-disk location of one native MXFP4 expert (zero extra disk copy).
struct M5DiskExpert {
  int fd = -1;
  uint32_t file_idx = 0;
  bool contiguous = false;
  uint64_t w1_q_off = 0;
  uint64_t w1_s_off = 0;
  uint64_t w2_q_off = 0;
  uint64_t w2_s_off = 0;
};

// A probationary queue for first touches and a protected queue for reused
// experts. Only promoted and preloaded experts have transposed w2.
// Cold reads stream directly into 4096-byte aligned slots via Linux io_uring + O_DIRECT
// so cold NVMe misses never pollute the page cache or force warm slots into swap.
class M5HostExpertStore {
 public:
  M5HostExpertStore() = default;
  ~M5HostExpertStore();
  M5HostExpertStore(M5HostExpertStore&& o) noexcept;
  M5HostExpertStore& operator=(M5HostExpertStore&& o) noexcept;
  M5HostExpertStore(const M5HostExpertStore&) = delete;
  M5HostExpertStore& operator=(const M5HostExpertStore&) = delete;

  void init(uint32_t moe_layers, uint32_t num_experts, uint32_t latent, uint32_t inter, size_t w1_q_bytes,
            size_t w1_s_bytes, size_t w2_q_bytes, size_t w2_s_bytes, uint32_t ram_slots,
            std::vector<std::string> shard_paths);

  void register_disk(uint32_t moe_layer, uint32_t exp_id, uint32_t file_idx,
                     uint64_t w1_q_off, uint64_t w1_s_off, uint64_t w2_q_off, uint64_t w2_s_off);

  // Pre-populates one RAM slot during model load (transposing w2 into K-outer sparse layout).
  void preload_ram(uint32_t moe_layer, uint32_t exp_id, const uint8_t* w1_q, const uint8_t* w1_s,
                   const uint8_t* w2_q, const uint8_t* w2_s);

  // Batch-preloads `exp_ids` for one layer directly into RAM slots using parallel O_DIRECT io_uring
  // reads and parallel W1/W2 packing (preserving initial LRU order).
  struct PreloadEntry {
    uint32_t exp_id = 0;
    uint32_t file_idx = 0;
    uint64_t w1_q_off = 0;
    uint64_t w1_s_off = 0;
    uint64_t w2_q_off = 0;
    uint64_t w2_s_off = 0;
    bool contiguous = false;
  };
  void preload_ram_batch(uint32_t moe_layer, const std::vector<PreloadEntry>& entries,
                         NvmeUringReader& reader, const SafetensorsSet& set,
                         const std::vector<const TensorInfo*>& t_w1q, const std::vector<const TensorInfo*>& t_w1s,
                         const std::vector<const TensorInfo*>& t_w2q, const std::vector<const TensorInfo*>& t_w2s);

  void rank_preloads(std::span<const uint32_t> counts);

  // Input rows carry checkpoint expert IDs. Resolve each distinct ID once and
  // evaluate all its rows while loading the cold part of the batch asynchronously.
  double evaluate(uint32_t layer, std::span<cpu::Mxfp4Row> rows, float clamp, std::vector<float>& scratch,
                  cpu::Pool& pool, bool has_tick = false, std::function_ref<void()> on_tick = [] {});
  // Non-blocking speculative NVMe prefetch for `next_layer`'s predicted cold experts into dedicated
  // prefetch slots (zero LRU eviction on mispredictions, zero memcpy O(1) slot adoption on hits).
  bool try_prefetch(uint32_t next_layer, std::span<const uint32_t> pred_ids, uint32_t rows, uint32_t top_k,
                    std::span<const int32_t> next_vram_map);
  void drain_prefetch() noexcept;
  // Promote deferred warm experts (transpose W2 + pair W1) during GPU-bound windows like lm_head.
  void drain_promotions(cpu::Pool& pool);

  // Pin a RAM-resident expert against LRU eviction and in-place layout mutation while the GPU
  // copy engine asynchronously DMAs it into VRAM staging.
  struct PinnedExpert {
    const uint8_t* ptr = nullptr;
    uint32_t slot = UINT32_MAX;
    uint32_t layout_flags = 0;   // bit 0: w1_paired, bit 1: w2_transposed
  };
  PinnedExpert pin_slot(uint32_t moe_layer, uint32_t exp_id);
  void unpin_slot(uint32_t slot);
  // Detach a pinned RAM slot after its expert is promoted to VRAM, returning its 4 KiB-aligned
  // raw buffer pointer so the evicted VRAM expert can DMA directly into it (zero RAM duplication).
  uint8_t* detach_pinned_slot(uint32_t slot, uint32_t moe_layer, uint32_t exp_id);
  // Publish a detached RAM slot holding a demoted VRAM expert (already in TransposedW2 or
  // PairedW1TransposedW2 layout) into the protected LRU queue.
  void attach_detached_slot(uint32_t slot, uint32_t moe_layer, uint32_t exp_id, bool w1_paired);
  void release_detached_slot(uint32_t slot);

  void reset_stats() { ram_hits_ = nvme_misses_ = pf_submitted_ = pf_hits_ = pf_ready_hits_ = 0; }

  uint64_t ram_hits() const { return ram_hits_; }
  uint64_t nvme_misses() const { return nvme_misses_; }
  uint64_t pf_submitted() const { return pf_submitted_; }
  uint64_t pf_hits() const { return pf_hits_; }
  uint64_t pf_ready_hits() const { return pf_ready_hits_; }
  uint32_t layer_preloaded(uint32_t ml) const { return ml < layer_preloaded_.size() ? layer_preloaded_[ml] : 0u; }
  uint32_t layer_ram_count(uint32_t ml) const { return ml < layer_ram_count_.size() ? layer_ram_count_[ml] : 0u; }
  uint32_t ram_capacity() const { return ram_slots_; }
  uint32_t ram_used() const { return uint32_t(cache_map_.size()); }

 private:
  static constexpr uint32_t kPfRings = 2;
  static constexpr uint32_t kPfSlotsPerRing = 2;
  static constexpr uint32_t kPfSlots = kPfRings * kPfSlotsPerRing;
  uint64_t key_of(uint32_t ml, uint32_t e) const { return (uint64_t(ml) << 32) | e; }
  uint8_t* slot_raw(uint32_t slot) { return slab_ + size_t(slot) * slot_stride_; }
  uint8_t* slot_ptr(uint32_t slot) { return slab_ + size_t(slot) * slot_stride_ + slot_lead_[slot]; }
  const uint8_t* slot_ptr(uint32_t slot) const { return slab_ + size_t(slot) * slot_stride_ + slot_lead_[slot]; }
  cpu::Mxfp4ExpertView make_view(uint32_t slot, float weight) const;
  void read_from_disk_fallback(const M5DiskExpert& d, uint8_t* dst) const;

  uint32_t moe_layers_ = 0, num_experts_ = 0, latent_ = 0, inter_ = 0;
  size_t w1_q_bytes_ = 0, w1_s_bytes_ = 0, w2_q_bytes_ = 0, w2_s_bytes_ = 0, exp_bytes_ = 0;
  size_t slot_stride_ = 0;
  uint32_t ram_slots_ = 0;
  uint8_t* slab_ = nullptr;
  std::vector<uint16_t> slot_lead_;
  std::vector<int> fds_;
  std::unique_ptr<NvmeUringReader> uring_;
  std::vector<M5DiskExpert> disk_;   // [moe_layers * num_experts]

  // Ping-pong speculative cross-layer NVMe prefetch rings (outside LRU/probation),
  // indexed by (layer & 1) so an in-flight read or misprediction in layer L never blocks L+1.
  struct PfEntry {
    uint32_t exp_id = UINT32_MAX;
    uint32_t slab_slot = UINT32_MAX;
    uint16_t w1_left = 0;
    uint16_t w2_left = 0;
  };
  struct PfRing {
    std::unique_ptr<NvmeUringReader> uring;
    uint32_t slab_slots[kPfSlotsPerRing]{};
    uint32_t layer = UINT32_MAX;
    bool busy_in_eval = false;
    std::vector<PfEntry> entries;
    std::vector<NvmeReadReq> reqs;
    std::vector<uint8_t> req_entry_idx;
    std::vector<uint8_t> req_stage;
  };
  PfRing pf_rings_[kPfRings];
  std::vector<uint32_t> layer_preloaded_;
  std::vector<uint32_t> layer_ram_count_;
  std::vector<std::pair<uint32_t, uint32_t>> eval_pf_ready_;
  std::vector<std::pair<uint32_t, uint32_t>> eval_pf_inflight_;
  std::vector<std::pair<uint32_t, uint32_t>> eval_pf_adopted_;

  std::vector<uint32_t> free_slots_;
  enum class Layout : uint8_t { Raw, RawWarm, TransposedW2, PairedW1TransposedW2 };
  std::vector<Layout> layout_;
  std::vector<uint8_t> pin_count_;
  std::list<std::pair<uint64_t, uint32_t>> probation_;
  std::list<std::pair<uint64_t, uint32_t>> lru_;
  std::unordered_map<uint64_t, std::list<std::pair<uint64_t, uint32_t>>::iterator> cache_map_;

  // Reusable per-evaluate scratch to avoid heap allocations on every MoE layer.
  std::vector<int32_t> eval_index_;
  std::vector<uint32_t> eval_cold_;
  std::vector<cpu::Mxfp4ExpertView> eval_views_;
  std::vector<uint32_t> eval_slots_;
  std::vector<NvmeReadReq> eval_reqs_;
  std::vector<uint32_t> eval_req_cold_idx_;
  std::vector<uint8_t> eval_req_stage_;
  std::vector<uint32_t> eval_cold_view_idx_;
  std::vector<uint16_t> eval_cold_w1_left_;
  std::vector<uint16_t> eval_cold_w2_left_;
  std::vector<uint32_t> eval_fallback_;
  struct PromoteItem {
    uint32_t slot = 0;
    std::list<std::pair<uint64_t, uint32_t>>::iterator it;
  };
  std::vector<PromoteItem> eval_promote_;
  std::vector<std::pair<uint64_t, uint32_t>> bg_promote_;
  std::vector<uint8_t> promote_tmp_;

  uint64_t ram_hits_ = 0;
  uint64_t nvme_misses_ = 0;
  uint64_t pf_submitted_ = 0;
  uint64_t pf_hits_ = 0;
  uint64_t pf_ready_hits_ = 0;
};

// Lazy embedding table reader backed by safetensors shard pread() + small LRU cache
// (saves 1.61 GB of host RAM for ~480 extra warm MoE experts).
class M5EmbedReader {
 public:
  M5EmbedReader() = default;
  ~M5EmbedReader();
  M5EmbedReader(M5EmbedReader&& o) noexcept;
  M5EmbedReader& operator=(M5EmbedReader&& o) noexcept;
  M5EmbedReader(const M5EmbedReader&) = delete;
  M5EmbedReader& operator=(const M5EmbedReader&) = delete;

  void init(const std::string& shard_path, uint64_t base_offset, uint32_t vocab, uint32_t dim);
  void read_row(uint32_t token_id, uint16_t* dst_bf16);

 private:
  int fd_ = -1;
  uint64_t base_off_ = 0;
  uint32_t vocab_ = 0, dim_ = 0, hot_count_ = 0;
  std::vector<uint16_t> hot_table_;
  std::vector<uint16_t> cache_arena_;
  std::unordered_map<uint32_t, uint32_t> cache_;
};

// Two-stage Lloyd-Max 2-bit funnel lm_head: 2-bit weights on GPU (Stage 1),
// exact row-major symmetric INT8 weights in host RAM for AVX-512/AVX2 Stage-2 rescore.
struct M5FunnelHead {
  uint32_t K = 0, N = 0;
  l0::Mem q2_weight;
  l0::Mem q2_scales;
  std::vector<int8_t> i8_weight;
  std::vector<float> i8_scales;
};

// VRAM-only 2-bit scout used exclusively for speculative draft steps (Stage-2 exact INT8 rescore
// reads directly from `lm_head` in VRAM, requiring zero extra host RAM).
struct M5DraftQ2Head {
  l0::Mem q2_weight;
  l0::Mem q2_scales;
};

struct Mistral5LoadedModel {
  model::Mistral5Desc desc;
  model::Mistral5Plan plan;
  std::vector<M5BlockWeights> blocks;

  l0::Mem final_read_logit;   // fp32 [3]
  l0::Mem final_norm_w;       // bf16 [3072]
  M5Linear lm_head;
  M5FunnelHead funnel_head;
  M5DraftQ2Head draft_head;
  M5Linear mtp_linear;
  l0::Mem mtp_norm_e, mtp_norm_h, mtp_norm;
  M5BlockWeights draft;
  M5HostExpertStore draft_experts;

  M5EmbedReader embed;
  M5HostExpertStore host_experts;
};

Mistral5LoadedModel load_mistral5(l0::Context& ctx, const std::string& snapshot_dir, uint32_t max_len,
                                  model::M5DenseWeights dense_weights = model::M5DenseWeights::Int8,
                                  size_t host_ram_budget = 0, uint32_t blocks_limit = 0,
                                  const std::string& profile_path = "", model::M5Options options = {});

}  // namespace loader
