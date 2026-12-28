#include "runtime/kept_paths.h"

#include <utility>
#include <vector>

#include "kernels/kernels.h"
#include "model/qwen35.h"
#include "runtime/draft_tree.h"

namespace runtime {

KeptPaths::Rows KeptPaths::rows_of(const model::ModelDesc& d, size_t pend_each, size_t ring_bytes, size_t tap_row,
                                   const KvLayout& kv) {
  constexpr size_t kHead = model::Qwen35::kGdnHeadDim * 2;   // bf16
  return {.pend_layer = kernels::gdn_pend_layer_bytes(d.gdn_k_heads, d.gdn_v_heads),
          .parity = kernels::gdn_pend_parity_bytes(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads),
          .pend_each = pend_each,
          .kf = d.gdn_k_heads * kHead,
          .v = d.gdn_v_heads * kHead,
          .s = size_t(d.gdn_v_heads) * 2 * 4,   // fp32
          .ring_row = size_t(d.gdn_conv_dim()) * 2,
          .ring_bytes = ring_bytes,
          .tap_row = tap_row,
          .kv_row = kv.row_bytes(),
          .kv_scales = kv.scale_row_bytes()};
}

uint64_t KeptPaths::place(const Rows& r, Part part, uint32_t slot, uint32_t i, uint32_t pos, uint32_t row0,
                          uint32_t parity, uint32_t kv_row) {
  const uint64_t pend = slot * r.pend_each + parity * r.parity;
  const uint64_t ring = (pos + i) % PersistentDims::kConvRing * r.ring_row;
  switch (part) {
    case kPendK: return pend + i * r.kf;
    case kPendV: return pend + i * r.v;
    case kPendS: return pend + i * r.s;
    case kRing: return ring;
    case kRings: return (slot - 1) * r.ring_bytes + ring;
    case kTaps: return (row0 + i) * r.tap_row;
    case kKv: return kv_row * r.kv_row;
    case kKvScales: return kv_row * r.kv_scales;
  }
  std::unreachable();
}

KeptPaths::KeptPaths(l0::Context& ctx, const model::ModelDesc& d, const Buffers& b)
    : moves_(ctx), rows_(rows_of(d, b.pend_each, b.ring_bytes, b.tap_row, b.kv)) {
  constexpr size_t kStep = 64;   // every row but the int8 scales' is whole 64 bytes
  // the same part of every delta-net layer
  const auto layers = [&](uint8_t* base, size_t stride) {
    std::vector<void*> p;
    for (uint32_t g = 0; g < d.gdn_layers; ++g) p.push_back(base + g * stride);
    return p;
  };
  const auto kind = [&](Part part, std::vector<void*> buffers, size_t row, size_t step) {
    kinds_.emplace_back(part, moves_.kind(std::move(buffers), row, step));
  };
  kind(kPendK, layers(b.pend, rows_.pend_layer), rows_.kf, kStep);
  kind(kPendV, layers(b.pend + rows_.pend_v(), rows_.pend_layer), rows_.v, kStep);
  kind(kPendS, layers(b.pend + rows_.pend_s(), rows_.pend_layer), rows_.s, kStep);
  const size_t ring_layer = b.ring_bytes / d.gdn_layers;
  kind(kRing, layers(b.ring, ring_layer), rows_.ring_row, kStep);
  if (b.rings) kind(kRings, layers(b.rings, ring_layer), rows_.ring_row, kStep);
  if (b.taps) kind(kTaps, {b.taps}, rows_.tap_row, kStep);
  std::vector<void*> rows, scales;
  for (uint32_t l = 0; l < b.kv.layers; ++l) {
    const KvLayer x = b.kv.layer(b.kv_k, b.kv_v, l);
    rows.insert(rows.end(), {x.k, x.v});
    if (x.int8()) scales.insert(scales.end(), {x.ks, x.vs});
  }
  kind(kKv, std::move(rows), rows_.kv_row, kStep);
  if (!scales.empty()) kind(kKvScales, std::move(scales), rows_.kv_scales, rows_.kv_scales);
  moves_.record();
}

void KeptPaths::add(uint32_t slot, std::span<const uint8_t> path, uint32_t pos, uint32_t row0, uint32_t parity,
                    const std::function<uint32_t(uint32_t)>& kv_row) {
  path_moves(path, [&](uint32_t i, uint32_t d) {
    const uint32_t from = kv_row(pos + i), to = kv_row(pos + d);
    for (const auto& [part, kind] : kinds_)
      if (part != (slot == 0 ? kRings : kRing))
        moves_.add(slot, kind, place(rows_, part, slot, i, pos, row0, parity, from),
                   place(rows_, part, slot, d, pos, row0, parity, to));
  });
}

}  // namespace runtime
