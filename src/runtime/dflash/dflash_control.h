#pragma once
#include <cstddef>
#include <cstdint>

#include "kernels/dflash_dims.h"

// the DFlash lists' two host-visible blocks (shared memory), beside runtime::Control - which the draft list
// reads for the anchor (pos, cur_token[0]) and writes the drafts into (cur_token[1..K], what the verify list reads) and
// which nothing here changes.
//
//   DFlashCtl        what varies per draft or per projection and is not Control's: K (the drafts this replay makes,
//                    1..7 - one list captured for every K: rows past K are masked), the walk's
//                    temperature and 64-bit seed (Gumbel-argmax at the request's temperature), and the
//                    projection's first position and row count (DFlash's commit list: the committed rows j + 1).
//                    The host writes it before a replay under the drain rule (docs/04-architecture.md: a host write to
//                    a block the
//                    list reads is preceded by a drain).
//   DFlashDraftOut   the draft list's readback: per draft row j < K the chosen id and its index among the row's 16
//                    candidates, the candidates (real ids), their head logits (unary) and the
//                    selector's realized scores (the draft distribution q for sampled acceptance is their softmax at
//                    the temperature). Written by df_select (src/kernels/dflash/df_select.cl's OUT_* words). A 16-row
//                    block's rows 8.. (DSpine's walk, up to 15 drafts) are in the extension after them (OUT_X*): the
//                    row accessors read either. DSpine's walk also writes its scores for every sender (OUT_PAIR).
namespace runtime::dflash {

struct DFlashCtl {
  uint32_t k = 0;            // DCTL_K: drafts this replay (1 .. the block's rows - 1: 7, DSpine's 15)
  uint32_t proj_pos = 0;     // DCTL_PPOS: the projection's first position
  uint32_t proj_n = 0;       // DCTL_PN: the projection's rows (<= kernels::dflash::kM)
  float temperature = 0.0f;  // DCTL_TEMP: 0 = greedy (argmax)
  uint32_t seed_lo = 0, seed_hi = 0;   // DCTL_SEED_LO / _HI
  uint32_t pad[10] = {};
};
static_assert(sizeof(DFlashCtl) == 64, "the DFlash control block is one cache line");
static_assert(offsetof(DFlashCtl, k) == kernels::dflash::kDctlK * 4 &&
                  offsetof(DFlashCtl, proj_pos) == kernels::dflash::kDctlProjPos * 4 &&
                  offsetof(DFlashCtl, proj_n) == kernels::dflash::kDctlProjN * 4 &&
                  offsetof(DFlashCtl, temperature) == kernels::dflash::kDctlTemp * 4 &&
                  offsetof(DFlashCtl, seed_lo) == kernels::dflash::kDctlSeedLo * 4 &&
                  offsetof(DFlashCtl, seed_hi) == kernels::dflash::kDctlSeedHi * 4,
              "DFlashCtl and the CMake block's DCTL_DEFINES disagree");

struct DFlashDraftOut {
  static constexpr uint32_t kRows = kernels::dflash::kM, kTopK = kernels::dflash::kTopK;
  static constexpr uint32_t kWideRows = kernels::dflash::kSpineM;
  uint32_t k;                       // OUT_K: the K this replay drafted
  uint32_t anchor;                  // OUT_ANCHOR: ctrl.cur_token[0] when it ran
  uint32_t pos;                     // OUT_POS: ctrl.pos (the anchor's position)
  uint32_t pad0;
  uint32_t ids[kRows];              // OUT_IDS: draft j's id (j < k)
  uint32_t chosen[kRows];           // OUT_CHOSEN: its index in cand[j]
  uint32_t cand[kRows][kTopK];      // OUT_CAND: row j's 16 candidates, best unary first (ties: lower id)
  float unary[kRows][kTopK];        // OUT_UNARY: their head logits (x out_mult, softcapped)
  float scores[kRows][kTopK];       // OUT_SCORES: the selector's realized scores (v1: = unary)
  // OUT_X*: rows kRows .. kWideRows - 1 of a 16-row block, the same fields
  uint32_t x_ids[kWideRows - kRows], x_chosen[kWideRows - kRows];
  uint32_t x_cand[kWideRows - kRows][kTopK];
  float x_unary[kWideRows - kRows][kTopK], x_scores[kWideRows - kRows][kTopK];
  // OUT_PAIR (DSpine, df_select.cl's ds_table): pair[j][s][c] row j's candidate c scored with row j - 1's candidate s
  // as the sender (row 0: the anchor, every s) - the walk's scores for every sender, a draft tree's table
  float pair[kWideRows - 1][kTopK][kTopK];
  // OUT_PAIR_RMS: row j's raw-row rms - pair[j]'s units: the logits of its normalised row are about pair[j] / pair_rms[j]
  float pair_rms[kWideRows - 1];

  // draft row j's fields, j < kWideRows (rows below kRows are the arrays above)
  uint32_t id(uint32_t j) const { return j < kRows ? ids[j] : x_ids[j - kRows]; }
  uint32_t chosen_at(uint32_t j) const { return j < kRows ? chosen[j] : x_chosen[j - kRows]; }
  const uint32_t* cand_row(uint32_t j) const { return j < kRows ? cand[j] : x_cand[j - kRows]; }
  const float* unary_row(uint32_t j) const { return j < kRows ? unary[j] : x_unary[j - kRows]; }
  const float* scores_row(uint32_t j) const { return j < kRows ? scores[j] : x_scores[j - kRows]; }
};
static_assert(offsetof(DFlashDraftOut, ids) == 4 * 4 && offsetof(DFlashDraftOut, chosen) == 12 * 4 &&
                  offsetof(DFlashDraftOut, cand) == 20 * 4 && offsetof(DFlashDraftOut, unary) == (20 + 128) * 4 &&
                  offsetof(DFlashDraftOut, scores) == (20 + 256) * 4 && offsetof(DFlashDraftOut, x_ids) == 404 * 4 &&
                  offsetof(DFlashDraftOut, x_cand) == 420 * 4 && offsetof(DFlashDraftOut, x_unary) == (420 + 128) * 4 &&
                  offsetof(DFlashDraftOut, x_scores) == (420 + 256) * 4 && offsetof(DFlashDraftOut, pair) == 804 * 4 &&
                  offsetof(DFlashDraftOut, pair_rms) == (804 + 15 * 256) * 4 &&
                  sizeof(DFlashDraftOut) == (804 + 15 * 256 + 15) * 4,
              "DFlashDraftOut and df_select.cl's OUT_* words disagree");
// the readback of an 8-row list (its rows 0..7, df_select's base OUT_* words): what those lists copy back a round
inline constexpr size_t kDraftOutRows8 = offsetof(DFlashDraftOut, x_ids);

}  // namespace runtime::dflash
