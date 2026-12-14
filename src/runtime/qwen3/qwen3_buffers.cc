#include "runtime/qwen3/qwen3_buffers.h"

#include <cstring>
#include <stdexcept>

#include "runtime/control.h"

namespace runtime::qwen3 {

Qwen3Buffers::Qwen3Buffers(l0::Context& ctx, const model::Qwen3Desc& d, uint32_t max_len_in, uint32_t slots_in)
    : control(ctx, l0::MemKind::Shared, persistent_sizes(d, max_len_in, slots_in).control),
      slot_table(ctx, l0::MemKind::Shared, persistent_sizes(d, max_len_in, slots_in).slot_table),
      kv_k(ctx, l0::MemKind::Device, persistent_sizes(d, max_len_in, slots_in).kv_k),
      kv_v(ctx, l0::MemKind::Device, persistent_sizes(d, max_len_in, slots_in).kv_v),
      resid(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).resid),
      x(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).x),
      mlp_h(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).mlp_h),
      partials(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).partials),
      sumsq(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).sumsq),
      attn_q(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).attn_q),
      attn_part(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).attn_part),
      attn_out(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).attn_out),
      logits(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).logits),
      argmax_part(ctx, l0::MemKind::Device, scratch_sizes(d, slots_in > 1 ? batch_bucket(slots_in) : kM).argmax_part),
      desc(d),
      max_len(max_len_in),
      slots(slots_in),
      max_m(slots_in > 1 ? batch_bucket(slots_in) : kM) {}

void* Qwen3Buffers::k_layer(uint32_t layer, uint32_t slot) const {
  if (layer >= desc.layers || slot >= slots)
    throw std::out_of_range("Qwen3Buffers::k_layer: layer or slot out of range");
  const size_t slot_stride = size_t(max_len) * desc.kv_heads * desc.head_dim * 2;
  return static_cast<uint8_t*>(kv_k.ptr()) + (size_t(layer) * slots + slot) * slot_stride;
}

void* Qwen3Buffers::v_layer(uint32_t layer, uint32_t slot) const {
  if (layer >= desc.layers || slot >= slots)
    throw std::out_of_range("Qwen3Buffers::v_layer: layer or slot out of range");
  const size_t slot_stride = size_t(max_len) * desc.kv_heads * desc.head_dim * 2;
  return static_cast<uint8_t*>(kv_v.ptr()) + (size_t(layer) * slots + slot) * slot_stride;
}

// Attention reads through the current position only. Each row is overwritten
// before it becomes visible, so resetting a slot never needs to clear its KV.
void Qwen3Buffers::reset_control() {
  std::memset(control.ptr(), 0, control.size());
  std::memset(slot_table.ptr(), 0, slot_table.size());
  control.as<Control>()->n_active = 1;
}

Qwen3PrefillScratch::Qwen3PrefillScratch(l0::Context& ctx, const model::Qwen3Desc& d)
    : ids(ctx, l0::MemKind::Device, prefill_sizes(d).ids),
      resid(ctx, l0::MemKind::Device, prefill_sizes(d).resid),
      x(ctx, l0::MemKind::Device, prefill_sizes(d).x),
      mlp_h(ctx, l0::MemKind::Device, prefill_sizes(d).mlp_h),
      partials(ctx, l0::MemKind::Device, prefill_sizes(d).partials),
      sumsq(ctx, l0::MemKind::Device, prefill_sizes(d).sumsq),
      attn_q(ctx, l0::MemKind::Device, prefill_sizes(d).attn_q),
      attn_out(ctx, l0::MemKind::Device, prefill_sizes(d).attn_out),
      slab(ctx, l0::MemKind::Device, prefill_sizes(d).slab),
      desc(d) {}

}  // namespace runtime::qwen3
