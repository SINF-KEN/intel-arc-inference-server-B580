#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "loader/loader.h"
#include "loader/safetensors.h"
#include "runtime/buffers.h"
#include "runtime/control.h"
#include "runtime/prefill/bf16_packed3.h"
#include "runtime/prefill/bf16_stream.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"

namespace runtime::prefill {

// Self-contained BF16 Multi-Token Prediction (MTP) drafter for Bf16Engine.
// Loads Qwen3.8-27B's official 15 mtp.* BF16 tensors from the same checkpoint:
//   - 8 linear projections packed losslessly in Bf16Packed3 (~595 MB RAM, 0 MB VRAM)
//   - 5 RMSNorms + q_norm/k_norm (104 KB VRAM)
//   - 1-layer BF16 KV cache (~67 MB VRAM at 16k context)
// Drafts K tokens on CPU AVX-512 (~10 ms weights) + GPU attention/lm_head (~6 ms) = ~16 ms/draft.
class Bf16Mtp {
 public:
  // Returns true if the checkpoint contains all 15 mtp.* tensors.
  static bool available(const loader::SafetensorsSet& set);

  Bf16Mtp(l0::Context& ctx, const loader::SafetensorsSet& set, const model::ModelDesc& d,
          uint32_t max_len, CpuPool& pool);

  void reset(l0::CmdList& imm);

  // Fill MTP KV cache for pairs (ids[r], hid[r]) over r in [r0, rows), where
  // hid[0] is the previous chunk/step's last post-final_norm hidden state and
  // hid[1..rows] are the current chunk/step's post-final_norm hidden states.
  // Also updates prev_hid_ = hid[rows].
  void fill_kv(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m,
               Bf16Stream& stream, std::span<const uint32_t> ids, uint32_t pos, const uint16_t* hid_dev);

  // Chain `k` greedy drafts starting from (pending_id, prev_hid_) at main model position `pos`
  // (MTP positions pos - 1 .. pos - 1 + k - 1). Writes drafted ids into `out_ids`.
  // Does NOT permanently advance prev_hid_; KV slots >= pos - 1 are overwritten on the next fill_kv.
  void draft(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m,
             Bf16Stream& stream, uint32_t pending_id, uint32_t pos, uint32_t k,
             std::vector<uint32_t>& out_ids);

  // Prefix cache snapshot helpers (10 KB prev_hid_ + 1 KV layer).
  size_t state_bytes() const { return prev_hid_.size(); }
  size_t kv_bytes(uint32_t n) const { return 2 * size_t(n) * kv_row_bytes_; }
  void save_state(l0::CmdList& imm, void* dst);
  void load_state(l0::CmdList& imm, const void* src);
  void save_kv(Context& cx, uint32_t begin, uint32_t end, void* dst);
  void load_kv(Context& cx, uint32_t begin, uint32_t end, const void* src);

  // Copy main model's post-final_norm hidden state for row `row` (0-based in hid_dev[1..]) into prev_hid_.
  void set_prev_hid(Context& cx, const uint16_t* hid_row_dev);

 private:
  struct PackedWeight {
    std::vector<uint8_t> blob;
    uint32_t N = 0;
    uint32_t K = 0;
  };
  void run_linear(Context& cx, KernelCache& kc, Bf16Stream& stream, const PackedWeight& w,
                  const uint16_t* x_dev, uint32_t rows, float* out_dev, uint32_t pitch, uint32_t col_off);
  void run_front_norm(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m,
                      std::span<const uint32_t> ids, const uint16_t* hid_dev, uint32_t rows);

  const loader::SafetensorsSet& set_;
  const model::ModelDesc& desc_;
  uint32_t max_len_;
  size_t kv_row_bytes_;

  PackedWeight fc_, q_proj_, k_proj_, v_proj_, o_proj_, gate_proj_, up_proj_, down_proj_;
  l0::Mem norms_;     // 5 fp32 (1+w) norms at loader::mtp_norm_off offsets
  l0::Mem fa_norms_;  // q_norm, k_norm (loader::kFaBlockBytes)
  l0::Mem kv_k_;      // [max_len][kv_heads * 256] bf16
  l0::Mem kv_v_;      // [max_len][kv_heads * 256] bf16
  l0::Mem hctl_;      // Control struct for MTP head
  l0::Mem prev_hid_;  // [hidden] bf16: last committed post-final_norm hidden state
  l0::Mem dh_;        // [hidden] bf16: working chained hidden state during draft()
};

}  // namespace runtime::prefill
