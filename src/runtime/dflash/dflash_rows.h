#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <vector>

#include "kernels/dflash_dims.h"
#include "runtime/draft_pass.h"

// The batched draft's rows and the rows projection's table as host arithmetic: where each request's block goes in a
// pass of several requests, which of the drafter's batched lists takes the pass, and the row tables the SEQS kernels
// read (df_prep.cl, df_attn_dpas.cl, df_attn_rows.cl, df_select.cl; df_ctx_store's SEQS form for the projection).
// runtime::dflash::DFlashDrafter and TpDFlashDrafter write their tables through these; host only
// (tests/runtime/dflash_rows_test.cc).
//
// A request's block is its anchor and its k drafts: k + 1 rows, the rows a round verifies. The blocks go into the
// list's 8-row DPAS row blocks, each into the first with room: a block never crosses an 8-row edge, because the DPAS
// attention part reads a block's rows from the 8-row block that holds its first row. Four requests at K 3 then take
// 16 rows (two DPAS blocks), not four 8-row blocks of 32; every kernel of the list is row-wise apart from the
// block-aware ones, which read a block's rows from its first row, so a block's rows are the same bits wherever it
// sits (property R).
namespace runtime::dflash {

// A batched list a drafter has: its rows (8, 16, 32, 64) and the blocks it binds (its requests' rings, Controls and
// readbacks: 4, 8 for the lists over five to eight requests, 16 for the 64-row list over nine to sixteen).
struct SeqsList {
  uint32_t rows = 0, slots = 0;
};

// A pass: the rows of the list that takes it (0: none of the lists given) and each block's first row, in run order.
struct RowsPack {
  uint32_t rows = 0;
  std::vector<uint32_t> row0;
  uint32_t used = 0;   // the rows the 8-row blocks in use span (a multiple of 8, or the rows used when one block)
};

// The rows of the batched lists over every one of `sessions` requests (the pass both session groups' runs share),
// ascending, on a draft scratch of `draft_rows` rows: 32, and 64 where the scratch holds them; past kSeqsWide requests
// the 64-row list alone (the one built over sixteen rings). Each binds kernels::dflash::seqs_blocks(sessions) blocks.
constexpr std::vector<uint32_t> every_list_rows(uint32_t sessions, uint32_t draft_rows) {
  namespace kd = kernels::dflash;
  std::vector<uint32_t> v;
  if (draft_rows >= kd::kSeqsRows && sessions <= kd::kSeqsWide) v.push_back(kd::kSeqsRows);
  if (draft_rows >= kd::kSeqsRowsWide) v.push_back(kd::kSeqsRowsWide);
  return v;
}

// The most requests one pass over both session groups drafts, by the drafter's hidden size. Past it each group has a
// pass and the two overlap on the cards: Flash-Next's drafter (2560) past eight - at sixteen requests its one pass of 64
// rows takes 6.50 ms against 6.41; at two, four and eight requests over both groups 3.55 against 3.78, 4.01 against 4.11
// and 4.75 against 4.81.
constexpr uint32_t one_pass_requests(uint32_t hidden) {
  return hidden == kernels::dflash::kFlashNextHidden ? kernels::dflash::kSeqsWide : kernels::dflash::kSeqsMost;
}

// Packs blocks of `need[i]` rows (each 1..8) into 8-row blocks first fit, in run order, and picks the first list of
// `lists` (ascending by rows) whose rows hold the blocks used and whose slots hold the runs: one pass of
// runtime::draft_passes over lists of one range.
RowsPack pack_rows(std::span<const uint32_t> need, std::span<const SeqsList> lists);

// How a DFlash drafter lies on the cards: whole on one (DFlashDrafter), its layers on one card and its head on the
// other (DFlashDrafter's split draft), or a half of every layer on each of two (TpDFlashDrafter).
enum class DraftSplit : uint8_t { Whole, LayersHead, Halves };

// The table (runtime/draft_pass.h) of a DFlash drafter's batched lists over `sessions` requests, on a draft scratch of
// `draft_rows` rows, at the drafter's hidden size. Up to kSeqs requests are one group; more are two groups of
// (sessions + 1) / 2 and the rest. A group's lists: one of 8 rows on a scratch of 8 rows, else 8, 16 and 32 rows (a
// group past kSeqs requests the 32-row list alone; the halves 16 and 32). Two groups of a whole or layers-and-head
// drafter also have the lists over every request (every_list_rows), which hold one_pass_requests of them; the halves
// have them where the build holds their kernels (`every`: 32 rows over eight requests' blocks). The halves past kSeqsWide
// requests have no groups: their lists are recorded for the requests of a pass (runtime/request_sets.h) and so bind any
// of them, four at 16 rows and eight at 32 (four without `every`), and where the build holds the part over sixteen rings
// (`most`) up to sixteen at 32: a block each of nine to sixteen requests in one pass.
// Throws std::invalid_argument for a number of cards the split is not built over: Whole is one card, the others two.
constexpr DraftTable draft_table(DraftSplit split, uint32_t cards, uint32_t sessions, uint32_t draft_rows,
                                 uint32_t hidden, bool every = false, bool most = false) {
  namespace kd = kernels::dflash;
  const uint32_t built = split == DraftSplit::Whole ? 1 : 2;
  if (cards != built)
    throw std::invalid_argument("runtime::dflash rows: the drafter's batched lists are built over " +
                                std::to_string(built) + (built == 1 ? " card" : " cards") +
                                " in this form, not over " + std::to_string(cards));
  DraftTable t{.cards = cards, .edge = kd::kM, .deepest = kd::kM, .lists = {}};
  if (split == DraftSplit::Halves && sessions > kd::kSeqsWide) {
    t.lists = {{kd::kSeqsRowsHalf, 0, sessions, kd::kSeqs}, {kd::kSeqsRows, 0, sessions, every ? kd::kSeqsWide : kd::kSeqs}};
    if (every && most) t.lists.push_back({kd::kSeqsRows, 0, sessions, std::min(sessions, kd::kSeqsMost)});
    return t;
  }
  const uint32_t group1 = sessions > kd::kSeqs ? (sessions + 1) / 2 : 0;
  const auto group = [&](uint32_t first, uint32_t span) {
    std::vector<uint32_t> rows;
    if (split == DraftSplit::Halves) rows = {kd::kSeqsRowsHalf, kd::kSeqsRows};
    else if (draft_rows == kd::kM) rows = {kd::kM};
    else if (span > kd::kSeqs) rows = {kd::kSeqsRows};
    else rows = {kd::kM, kd::kSeqsRowsHalf, kd::kSeqsRows};
    for (const uint32_t r : rows) t.lists.push_back({r, first, span, span});
  };
  group(0, group1 ? group1 : sessions);
  if (group1 == 0) return t;
  group(group1, sessions - group1);
  const uint32_t holds = std::min(sessions, one_pass_requests(hidden));
  if (split == DraftSplit::Halves) {
    if (every) t.lists.push_back({kd::kSeqsRows, 0, sessions, holds});
    return t;
  }
  for (const uint32_t r : every_list_rows(sessions, draft_rows)) t.lists.push_back({r, 0, sessions, holds});
  return t;
}

// One block of a batched draft's row table: the list's block z (its request among the list's), its first row, its
// rows (k + 1), its anchor's position, K, the anchor, and the walk's temperature and seed (set_draft_params' rules
// and encoding).
struct SeqsBlock {
  uint32_t z = 0, row0 = 0, rows = 0, pos = 0, k = 0, anchor = 0;
  float temperature = 0.0f;
  uint32_t seed_lo = 0, seed_hi = 0;
};
// the table's words at a list of M rows and `slots` blocks: per row its block, then 8 words a block
inline constexpr size_t seqs_table_words(uint32_t M, uint32_t slots) { return size_t(M) + 8 * size_t(slots); }
// Writes the table at `t` (seqs_table_words(M, slots) words): per row its block z or 0xFFFFFFFF, then per block row0,
// rows, pos, K, anchor, the temperature's bits, seed lo, seed hi (a block with no run: zeros, which the kernels read as
// "no rows this pass"). Throws std::invalid_argument on a block outside the list, a block twice, two blocks on one
// row, or a block across an 8-row edge.
void fill_seqs_table(uint32_t* t, uint32_t M, uint32_t slots, std::span<const SeqsBlock> blocks);

// One request's committed rows in the rows projection (DFlashBuffers::proj_seqs, df_ctx_store's SEQS form): block z
// (its request among the list's), its first row in the row lists' taps, the rows committed and their first position.
struct ProjBlock {
  uint32_t z = 0, row0 = 0, n = 0, pos = 0;
};
// The rows projection's table at `t` (seqs_table_words(M, slots) words): per row its block or 0xFFFFFFFF, then per
// block row0, n, pos and five zeros. The same checks as fill_seqs_table.
void fill_proj_table(uint32_t* t, uint32_t M, uint32_t slots, std::span<const ProjBlock> blocks);

// the rows projection's blocks over `slots` sessions: four, or past kSeqs eight (df_ctx_store's eight-ring build)
inline constexpr uint32_t proj_blocks(uint32_t slots) {
  return slots > kernels::dflash::kSeqs ? kernels::dflash::kSeqsWide : kernels::dflash::kSeqs;
}

}  // namespace runtime::dflash
