#pragma once
// DFlash 2's selector scores on the host for any sender. The draft list's walk (df_select.cl) scores a row's 16
// candidates after one sender only, the id it chose in the row before; a draft tree (runtime/draft_tree.h) also needs
// them after the candidates it did not choose:
//   S[c] = unary[j][c] + sum over r of pred[sender][r] * hid[j + 1][r] * succ[cand[j][c]][r]
// or, for a drafter with a cap (df_select.cl's SEL_CAP), cap * tanh(S[c] / cap).
// The sum runs in another order than the kernel's, so for the walk's own sender a score equals the kernel's up to
// fp32 rounding. The scores only choose which drafts are verified, never an id.
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>

#include "common/noise.h"
#include "runtime/dflash/dflash_control.h"

namespace runtime::dflash {

struct PairView {
  static constexpr uint32_t kMaxRank = 1024;
  const uint16_t *pred = nullptr, *succ = nullptr;   // the selector's codebooks, bf16 [vrows][rank]
  const float* hid = nullptr;   // the selector's projection of the block's rows, fp32 [rows][rank]: draft row j's at j + 1
  uint32_t vrows = 0, rank = 0;
  float cap = 0.0f;   // 0: none
};

// draft row j's candidates scored after the id `sender` (row 0: the anchor)
inline void pair_row(const PairView& v, const DFlashDraftOut& o, uint32_t j, uint32_t sender, float* out /*[16]*/) {
  constexpr uint32_t kLanes = 16;   // the rank is a multiple of it (df_select.cl)
  const uint32_t* cand = o.cand_row(j);
  const float* unary = o.unary_row(j);
  const auto bf16 = [](uint16_t h) { return std::bit_cast<float>(uint32_t(h) << 16); };
  std::array<float, PairView::kMaxRank> sent;   // the sender's part of every candidate's sum
  if (sender < v.vrows) {
    const uint16_t* p = v.pred + size_t(sender) * v.rank;
    const float* h = v.hid + size_t(j + 1) * v.rank;
    for (uint32_t r = 0; r < v.rank; ++r) sent[r] = bf16(p[r]) * h[r];
  }
  for (uint32_t c = 0; c < DFlashDraftOut::kTopK; ++c) {
    float lane[kLanes] = {};
    if (sender < v.vrows && cand[c] < v.vrows) {
      const uint16_t* s = v.succ + size_t(cand[c]) * v.rank;
      for (uint32_t r = 0; r < v.rank; r += kLanes)
        for (uint32_t q = 0; q < kLanes; ++q) lane[q] += sent[r + q] * bf16(s[r + q]);
    }
    float sum = 0.0f;
    for (float x : lane) sum += x;
    out[c] = unary[c] + sum;
    if (v.cap > 0.0f) out[c] = v.cap * std::tanh(out[c] / v.cap);
  }
}

// df_select.cl's walk on the host, for a pass whose candidates come together here (a drafter over two cards): each of the
// block's k draft rows takes the candidate with the largest score after the id the row before took (row 0: the anchor),
// with a sampled request's noise at its temperature, and `o` is the readback the kernel writes. `cand` / `unary`: the
// block's first draft row, 16 a row.
inline void walk_rows(const PairView& v, const uint32_t* cand, const float* unary, uint32_t k, uint32_t pos,
                      uint32_t anchor, float T, uint64_t seed, DFlashDraftOut& o) {
  constexpr uint32_t C = DFlashDraftOut::kTopK, kSalt = 1u << 30;
  o.k = k = std::min(k, DFlashDraftOut::kRows - 1);
  o.anchor = anchor;
  o.pos = pos;
  std::copy_n(cand, size_t(k) * C, o.cand[0]);
  std::copy_n(unary, size_t(k) * C, o.unary[0]);
  for (uint32_t j = 0, from = anchor; j < k; ++j) {
    pair_row(v, o, j, from, o.scores[j]);
    uint32_t best = 0;
    float most = NAN;   // the first score that is a number, then any larger
    for (uint32_t c = 0; c < C; ++c) {
      float x = o.scores[j][c];
      if (T != 0.0f) x = x / T - std::log(-std::log1p(-common::murmur3_uniform(seed, pos + j + kSalt, cand[j * C + c])));
      if (!(x > most) && !(std::isnan(most) && !std::isnan(x))) continue;
      most = x;
      best = c;
    }
    o.chosen[j] = best;
    o.ids[j] = from = cand[j * C + best];
  }
}

}  // namespace runtime::dflash
