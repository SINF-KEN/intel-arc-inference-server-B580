#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>

#include "runtime/buffer_sizes.h"

namespace runtime::prefill {

struct Bf16Plan {
  uint32_t max_len;
  size_t fixed, gpu_budget, host_budget;
};

inline constexpr size_t bf16_comp_slot_bytes(size_t largest) {
  constexpr size_t kAlign = 4096;
  const size_t raw = size_t(double(largest) * 0.75) + (1u << 20);
  return (raw + kAlign - 1) & ~(kAlign - 1);
}

inline Bf16Plan bf16_plan(uint32_t length, uint32_t trained, size_t device, size_t available,
                          bool with_spec = false, bool overlap = false) {
  constexpr size_t gib = size_t(1) << 30;
  const auto& d = model::qwen38();
  const auto small = d.small_layout();
  // Leave room for the desktop, driver and modules, and for host staging and the OS.
  // With MADV_NOHUGEPAGE + FS_NOCOW_FL O_DIRECT + drop_page_cache() keeping Swap=0 and page cache
  // bounded, 3.5 GiB host reserve (+ 650 MiB with MTP) and 1.0 GiB VRAM reserve keep comfortable
  // headroom while placing ~2.6 GB more BF16 weights into VRAM and RAM (shrinking NVMe overflow).
  const size_t host_reserve = 3 * gib + (512u << 20) + (with_spec ? (650u << 20) : 0);
  const size_t budget = device > gib ? device - gib : 0;
  const size_t host = available > host_reserve ? available - host_reserve : 0;
  const size_t lm_raw = size_t(d.hidden) * model::Qwen35::kVocab * 2;
  // In overlap mode, lm_head is stored losslessly in Bf16Packed3 inside Bf16Stream's gpu_budget
  // (~1.78 GB vs 2.54 GB raw), reclaiming ~0.76 GB VRAM for body weights.
  const size_t base = (overlap ? 0 : lm_raw) + d.layers * small.norms_block_bytes +
                      d.gdn_layers * (small.gdn_block_bytes + size_t(d.hidden) * d.shape(model::LinearId::AB).N * 2) +
                      d.fa_layers * loader::kFaBlockBytes + small.final_norm_bytes + route_slab_bytes(d, 0, d.layers);
  // Reserve the double-buffered compressed transfer slots + unpacked BF16 scratch (+ packed lm_head in overlap) on GPU.
  const size_t largest = size_t(d.hidden) * d.intermediate * 2;
  const size_t comp_slot = bf16_comp_slot_bytes(largest);
  const size_t stage = overlap ? (largest + 2 * comp_slot + size_t(double(lm_raw) * 0.72)) : (3 * largest);
  const auto spec_vram = [&](uint32_t n) -> size_t {
    if (!with_spec) return 0;
    const size_t gdn_bak = size_t(d.gdn_layers) * (size_t(d.gdn_v_heads) * model::Qwen35::kGdnHeadDim *
                                                       model::Qwen35::kGdnHeadDim * 4 +
                                                   size_t(PersistentDims::kConvRing) * d.gdn_conv_dim() * 2);
    const size_t gdn_rec = size_t(d.gdn_layers) * 16 * (size_t(d.shape(model::LinearId::QkvZ).N) * 4 + 256 * 4);
    const size_t mtp_kv = 2 * size_t(n) * d.fa_kv_heads * model::Qwen35::kFaHeadDim * 2;
    const size_t hid_buf = size_t(PrefillScratchDims::kCDefault + 1) * d.hidden * 2;
    return gdn_bak + gdn_rec + mtp_kv + hid_buf + (1u << 20);
  };
  const auto fixed = [&](uint32_t n) {
    return base + model::Qwen35::rope_table_bytes(n) + PersistentDims::sizes(n, d, KvCache::Bf16).total() +
           PrefillScratchDims::sizes(n, d, PrefillScratchDims::kCDefault).eager() + spec_vram(n);
  };
  if (!length) {
    // Limit automatic KV growth so it does not push hot weights out to disk.
    length = std::min(trained, 16384u) / 256 * 256;
    while (length && fixed(length) + stage > budget) length -= 256;
  }
  if (!length || length % 256 || length > trained || fixed(length) + stage > budget)
    throw std::runtime_error("BF16 streaming needs a context fitting the card, in multiples of 256 up to the trained length");
  const size_t used = fixed(length);
  return {length, used, budget - used, host};
}

}  // namespace runtime::prefill
