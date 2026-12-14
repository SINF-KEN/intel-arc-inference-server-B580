#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>

#include "loader/qwen3_layout.h"
#include "model/qwen3.h"
#include "runtime/memory_plan.h"

// Device-free byte sizes and VRAM planner for Qwen3-8B (no Level Zero).
namespace runtime::qwen3 {

inline constexpr uint32_t kM = 1;
inline constexpr uint32_t kMaxBatchM = 8;
inline constexpr uint32_t kNormG = 16;

inline constexpr uint32_t batch_bucket(uint32_t n) {
  return n <= 1 ? 1u : (n <= 2 ? 2u : (n <= 4 ? 4u : 8u));
}
inline constexpr uint32_t kAttnTgt = 32;
inline constexpr uint32_t kAttnPart = 130;
inline constexpr uint32_t kArgmaxChunk = 1024;
inline constexpr uint32_t kPfC = 2048;
inline constexpr uint32_t kPfSlab = 1024;

struct PersistentSizes {
  size_t control = 0;      // runtime::Control (shared)
  size_t slot_table = 0;   // uint32_t[2 * kMaxBatchM] (shared)
  size_t kv_k = 0;         // bf16 [layers][slots][max_len][kv_heads][head_dim]
  size_t kv_v = 0;         // bf16 [layers][slots][max_len][kv_heads][head_dim]
  size_t total() const { return control + slot_table + kv_k + kv_v; }
};

struct ScratchSizes {
  size_t resid = 0;       // bf16 [M][hidden]
  size_t x = 0;           // bf16 [M][hidden]
  size_t mlp_h = 0;       // bf16 [M][intermediate]
  size_t partials = 0;    // fp32 max(qkv_s * qkv_n, oproj_s * hidden, gate_up_s * gate_up_n, down_s * hidden) * M
  size_t sumsq = 0;       // fp32 [kNormG][M]
  size_t attn_q = 0;      // fp32 [M][q_heads][head_dim]
  size_t attn_part = 0;   // fp32 [q_heads][kAttnTgt][M][kAttnPart]
  size_t attn_out = 0;    // bf16 [M][q_heads * head_dim]
  size_t logits = 0;      // fp32 [M][vocab]
  size_t argmax_part = 0; // 2 * u32 per argmax group * M
  size_t total() const {
    return resid + x + mlp_h + partials + sumsq + attn_q + attn_part + attn_out + logits + argmax_part;
  }
};

struct PrefillSizes {
  size_t ids = 0;       // u32 [kPfC]
  size_t resid = 0;     // bf16 [kPfC][hidden]
  size_t x = 0;         // bf16 [kPfC][hidden]
  size_t mlp_h = 0;     // bf16 [kPfC][intermediate]
  size_t partials = 0;  // fp32: all QKV rows or a direct int4 gate/up chunk
  size_t sumsq = 0;     // fp32 [kNormG][kPfC]
  size_t attn_q = 0;    // fp32 [kPfC][q_heads][head_dim]
  size_t attn_out = 0;  // bf16 [kPfC][q_heads * head_dim]
  size_t silu = 65536 * sizeof(uint16_t);  // shared KernelCache table for slab GEMMs
  size_t slab = 0;      // bf16 [max(hidden, intermediate)][kPfSlab]
  size_t total() const { return ids + resid + x + mlp_h + partials + sumsq + attn_q + attn_out + silu + slab; }
};

struct PlanResult {
  uint32_t max_len = 0;
  size_t weights = 0;
  size_t rope = 0;
  size_t persistent = 0;
  size_t scratch = 0;
  size_t prefill = 0;
  size_t total = 0;
  size_t budget = 0;
  bool fits = false;
};

PersistentSizes persistent_sizes(const model::Qwen3Desc& d, uint32_t max_len, uint32_t slots = 1);
ScratchSizes scratch_sizes(const model::Qwen3Desc& d, uint32_t M = kM);
PrefillSizes prefill_sizes(const model::Qwen3Desc& d);

// KV cache bytes per token across all layers (K + V, bf16).
size_t kv_bytes_per_token(const model::Qwen3Desc& d);

// Check whether `max_len` (per slot) fits within `vram_bytes` (minus headroom).
PlanResult plan_qwen3(const model::Qwen3Desc& d, model::WeightKind lm_kind, uint32_t max_len, size_t vram_bytes,
                      bool include_prefill = true, size_t headroom = size_t(runtime::kDefaultReserveGb * 1e9),
                      uint32_t slots = 1);

// Largest multiple of 256 in [256, cap] per slot that fits in `vram_bytes`, or 0 if even 256 does not fit.
uint32_t fit_max_len(const model::Qwen3Desc& d, model::WeightKind lm_kind, size_t vram_bytes,
                     uint32_t cap = 0, bool include_prefill = true,
                     size_t headroom = size_t(runtime::kDefaultReserveGb * 1e9), uint32_t slots = 1);

// Exact kernel launch count for decode (M=1 and batched M) and prefill chunk.
size_t decode_launches(const model::Qwen3Desc& d);
size_t batch_decode_launches(const model::Qwen3Desc& d);
size_t prefill_launches(const model::Qwen3Desc& d, bool direct = false);

}  // namespace runtime::qwen3
