#include "runtime/qwen3/qwen3_sizes.h"

#include <algorithm>

#include "runtime/control.h"
#include "runtime/prefill/gemm.h"

namespace runtime::qwen3 {

PersistentSizes persistent_sizes(const model::Qwen3Desc& d, uint32_t max_len, uint32_t slots) {
  PersistentSizes p;
  p.control = sizeof(Control);
  p.slot_table = size_t(2 * kMaxBatchM) * 4;
  const size_t kv = size_t(d.layers) * slots * max_len * d.kv_heads * d.head_dim * 2;
  p.kv_k = kv;
  p.kv_v = kv;
  return p;
}

ScratchSizes scratch_sizes(const model::Qwen3Desc& d, uint32_t M) {
  ScratchSizes s;
  s.resid = size_t(M) * d.hidden * 2;
  s.x = size_t(M) * d.hidden * 2;
  s.mlp_h = size_t(M) * d.intermediate * 2;
  const size_t max_p = std::max({size_t(d.qkv_s) * d.qkv_n(),
                                 size_t(d.oproj_s) * d.hidden,
                                 size_t(d.gate_up_s) * d.gate_up_n(),
                                 size_t(d.down_s) * d.hidden});
  s.partials = max_p * M * 4;
  s.sumsq = size_t(kNormG) * M * 4;
  s.attn_q = size_t(M) * d.q_heads * d.head_dim * 4;
  s.attn_part = size_t(d.q_heads) * kAttnTgt * M * kAttnPart * 4;
  s.attn_out = size_t(M) * d.q_n() * 2;
  s.logits = size_t(M) * d.vocab * 4;
  const size_t ag = (d.vocab + kArgmaxChunk - 1) / kArgmaxChunk;
  s.argmax_part = ag * M * 8;   // {float val, uint32 idx}
  return s;
}

PrefillSizes prefill_sizes(const model::Qwen3Desc& d) {
  PrefillSizes p;
  p.ids = size_t(kPfC) * 4;
  p.resid = size_t(kPfC) * d.hidden * 2;
  p.x = size_t(kPfC) * d.hidden * 2;
  p.mlp_h = size_t(kPfC) * d.intermediate * 2;
  // Slab gate/up writes bf16 mlp_h directly. Only the direct int4 path needs its fp32 partials.
  p.partials = std::max(size_t(kPfC) * d.qkv_n(), size_t(prefill::kPfQ4MaxRows) * d.gate_up_n()) * 4;
  p.sumsq = size_t(kNormG) * kPfC * 4;
  p.attn_q = size_t(kPfC) * d.q_heads * d.head_dim * 4;
  p.attn_out = size_t(kPfC) * d.q_n() * 2;
  const size_t max_k = std::max(size_t(d.hidden), size_t(d.intermediate));
  p.slab = max_k * kPfSlab * 2;
  return p;
}

size_t kv_bytes_per_token(const model::Qwen3Desc& d) {
  return size_t(d.layers) * 2 * d.kv_heads * d.head_dim * 2;
}

PlanResult plan_qwen3(const model::Qwen3Desc& d, model::WeightKind lm_kind, uint32_t max_len, size_t vram_bytes,
                      bool include_prefill, size_t headroom, uint32_t slots) {
  PlanResult r;
  r.max_len = max_len;
  r.weights = loader::qwen3_weight_bytes(d, lm_kind);
  r.rope = d.rope_table_bytes(max_len);
  r.persistent = persistent_sizes(d, max_len, slots).total();
  r.scratch = scratch_sizes(d, slots > 1 ? batch_bucket(slots) : kM).total();
  r.prefill = include_prefill ? prefill_sizes(d).total() : 0;
  r.total = r.weights + r.rope + r.persistent + r.scratch + r.prefill;
  r.budget = vram_bytes > headroom ? vram_bytes - headroom : 0;
  r.fits = r.total <= r.budget;
  return r;
}

uint32_t fit_max_len(const model::Qwen3Desc& d, model::WeightKind lm_kind, size_t vram_bytes, uint32_t cap,
                     bool include_prefill, size_t headroom, uint32_t slots) {
  const uint32_t limit = (cap > 0 && cap < d.trained_max_len) ? cap : d.trained_max_len;
  const size_t budget = vram_bytes > headroom ? vram_bytes - headroom : 0;
  const uint32_t max_m = slots > 1 ? batch_bucket(slots) : kM;
  const size_t fixed = loader::qwen3_weight_bytes(d, lm_kind) + sizeof(Control) + size_t(2 * kMaxBatchM) * 4 +
                       scratch_sizes(d, max_m).total() + (include_prefill ? prefill_sizes(d).total() : 0);
  if (fixed >= budget) return 0;
  const size_t per_tok = size_t(slots) * kv_bytes_per_token(d) + d.rope_table_bytes(1);
  const size_t raw = (budget - fixed) / per_tok;
  const uint32_t rounded = uint32_t((std::min(raw, size_t(limit)) / 256) * 256);
  return rounded;
}

size_t decode_launches(const model::Qwen3Desc& d) {
  // embed + fold + layers * (norm, qkv, attn_prep, attn_decode, attn_reduce, oproj, fold,
  //                          norm, gate_up, silu, down, fold) + final_norm + lm_head + argmax1 + argmax2
  return 2 + size_t(d.layers) * 12 + 4;
}

size_t batch_decode_launches(const model::Qwen3Desc& d) {
  // Same as decode_launches without argmax2 (host folds 149 groups per row from argmax1)
  return 2 + size_t(d.layers) * 12 + 3;
}

size_t prefill_launches(const model::Qwen3Desc& d, bool direct) {
  if (direct) return 2 + size_t(d.layers) * 11;   // four int4 GEMMs without separate slab launches
  // embed + fold + layers * (norm + 2*qkv_slabs + attn_prep + flash + 2*oproj_slabs + fold +
  //                          norm + 2*gate_up_slabs + 2*down_slabs + fold)
  const auto slabs = [](uint32_t N) { return (N + kPfSlab - 1) / kPfSlab; };
  const size_t per_layer = 1 + 2 * slabs(d.qkv_n()) + 1 + 1 + 2 * slabs(d.hidden) + 1 +
                           1 + 2 * slabs(d.gate_up_n()) + 2 * slabs(d.hidden) + 1;
  return 2 + size_t(d.layers) * per_layer;
}

}  // namespace runtime::qwen3
