#pragma once
#include <cstdint>

#include "l0/context.h"
#include "l0/memory.h"
#include "model/qwen3.h"
#include "runtime/qwen3/qwen3_sizes.h"

namespace runtime::qwen3 {

struct Qwen3Buffers {
  Qwen3Buffers(l0::Context& ctx, const model::Qwen3Desc& d, uint32_t max_len, uint32_t slots = 1);

  // Persistent
  l0::Mem control;
  l0::Mem slot_table;   // uint32_t[2 * kMaxBatchM]: {slot_id, pos} per active row
  l0::Mem kv_k, kv_v;
  // Decode scratch (sized for max_m rows)
  l0::Mem resid, x, mlp_h, partials, sumsq, attn_q, attn_part, attn_out, logits, argmax_part;

  model::Qwen3Desc desc;
  uint32_t max_len = 0;
  uint32_t slots = 1;
  uint32_t max_m = 1;

  void* k_layer(uint32_t layer, uint32_t slot = 0) const;
  void* v_layer(uint32_t layer, uint32_t slot = 0) const;
  void reset_control();
};

struct Qwen3PrefillScratch {
  Qwen3PrefillScratch(l0::Context& ctx, const model::Qwen3Desc& d);

  l0::Mem ids, resid, x, mlp_h, partials, sumsq, attn_q, attn_out, slab;
  model::Qwen3Desc desc;
};

}  // namespace runtime::qwen3
