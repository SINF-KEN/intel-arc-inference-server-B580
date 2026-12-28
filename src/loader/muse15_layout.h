#pragma once
#include <cstddef>
#include <cstdint>

#include "model/muse15.h"

// Muse Glimmer 1.5 on the card as device-free arithmetic: every weight allocation's size, header-only so a planner
// and the loader share it.
//
// The release packs every linear fractional_q4 g256 (common/fq4.h): unsigned codes q, w = (q + o) * s per group of
// 256 k. On the card a linear is
//
//   codes   u32 [K/8][N], nibble i of word (r, n) = q at k = 8r + i (gemv.cl's layout-0 order); one row's word is
//           the release's 4 bytes [n][4r..4r+3] as they are (column 2j in the low nibble)
//   scale, offset   the release's f16 s and o, each [K/256][N]
//
// and gemv.cl's GEMV_FQ4 makes each weight bf16((q + o) * s) in registers, the trained bf16 weight exactly
// (Fq4Packed::bf16_at): 4.125 bits a weight, the release's own size. Two other forms were measured and dropped:
// a bf16 table of each group's 16 weights (the same values; the per-nibble lookup held it to 155 GB/s, one token's
// linears 108.1 ms against 32.7), and the s4 codes with an fp32 (o + 8) * s bias a group (int8 x s4 DPAS-ready,
// 24.7 ms, but it multiplies by the unrounded (q + o) * s: on the prose prompt its 4th greedy id left the f32 judge's
// top two, which are 0.38 apart there).
//
// The embedding stays in the release's row form (codes [vocab][hidden/2] u8, f16 scale and offset [vocab][hidden/256])
// for the gather; lm_head is a linear like the others. The norms are fp32: a layer's four zero-centred gains
// fp32(bf16(1 + w)) [4][hidden] (input, post-attention, pre-MLP, post-MLP); the final norm's plain w [hidden].
namespace loader {

inline constexpr size_t muse_linear_bytes(uint32_t K, uint32_t N) {
  return size_t(K) * N / 2 + size_t(K / 256) * N * (2 + 2);
}
inline size_t muse_linear_bytes(const model::Muse15Desc& d, model::MuseLinearId id) {
  const model::MuseLinear w = d.linear(id);
  return muse_linear_bytes(w.K, w.N);
}
inline size_t muse_norm_bytes(const model::Muse15Desc& d) { return size_t(4) * d.hidden * 4; }
inline size_t muse_layer_bytes(const model::Muse15Desc& d) {
  size_t b = muse_norm_bytes(d);
  for (model::MuseLinearId id : d.layer_linears()) b += muse_linear_bytes(d, id);
  return b;
}
// The release's own bytes: the embedding is gathered from them as they are.
inline size_t muse_embed_bytes(const model::Muse15Desc& d) { return d.fq4_bytes(d.hidden, d.vocab); }
inline size_t muse_final_norm_bytes(const model::Muse15Desc& d) { return size_t(d.hidden) * 4; }
// Every weight on the card: the layers, the embedding, the final norm and lm_head.
inline size_t muse_weight_bytes(const model::Muse15Desc& d) {
  return size_t(d.layers) * muse_layer_bytes(d) + muse_embed_bytes(d) + muse_final_norm_bytes(d) +
         muse_linear_bytes(d, model::MuseLinearId::LmHead);
}
// Per-card layer / total weight bytes under tensor parallel (`tp_world` = 1 or 2): layer linears and lm_head split
// evenly across cards, while embed_tokens and norms are replicated.
inline size_t muse_layer_tp_bytes(const model::Muse15Desc& d, uint32_t tp_world) {
  if (tp_world <= 1) return muse_layer_bytes(d);
  const uint32_t q_n = d.q_n() / tp_world, kv_n = d.kv_n() / tp_world, inter = d.inter / tp_world;
  return muse_norm_bytes(d) + muse_linear_bytes(d.hidden, 2 * q_n + 2 * kv_n) + muse_linear_bytes(q_n, d.hidden) +
         muse_linear_bytes(d.hidden, 2 * inter) + muse_linear_bytes(inter, d.hidden);
}
inline size_t muse_weight_tp_bytes(const model::Muse15Desc& d, uint32_t tp_world) {
  if (tp_world <= 1) return muse_weight_bytes(d);
  return size_t(d.layers) * muse_layer_tp_bytes(d, tp_world) + muse_embed_bytes(d) + muse_final_norm_bytes(d) +
         muse_linear_bytes(d.hidden, d.vocab / tp_world);
}

}  // namespace loader
