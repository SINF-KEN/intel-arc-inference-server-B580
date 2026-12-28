#include "runtime/dflash/dflash_rows.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>

namespace runtime::dflash {

namespace kd = kernels::dflash;

namespace {
void require(bool ok, const std::string& what) {
  if (!ok) throw std::invalid_argument("runtime::dflash rows: " + what);
}
constexpr uint32_t kNone = 0xFFFFFFFFu;

// the rows of every block in `t`'s first M words, checked: each block z < slots once, its rows inside the list and on
// no other block's
template <class B>
void mark_rows(uint32_t* t, uint32_t M, uint32_t slots, std::span<const B> blocks, uint32_t B::* rows) {
  std::fill(t, t + seqs_table_words(M, slots), 0u);
  std::fill(t, t + M, kNone);
  std::vector<bool> seen(slots, false);
  for (const B& b : blocks) {
    require(b.z < slots && !seen[b.z], "block " + std::to_string(b.z) + " is outside the list's " +
                                           std::to_string(slots) + " or given twice");
    seen[b.z] = true;
    require(b.*rows >= 1 && b.row0 + b.*rows <= M, "block " + std::to_string(b.z) + "'s rows " +
                                                       std::to_string(b.row0) + " + " + std::to_string(b.*rows) +
                                                       " are outside the list's " + std::to_string(M));
    for (uint32_t r = b.row0; r < b.row0 + b.*rows; ++r) {
      require(t[r] == kNone, "row " + std::to_string(r) + " is in two blocks");
      t[r] = b.z;
    }
  }
}
}  // namespace

RowsPack pack_rows(std::span<const uint32_t> need, std::span<const SeqsList> lists) {
  RowsPack p;
  std::vector<DraftAsk> asks;
  std::vector<uint32_t> of;
  for (const uint32_t n : need) {
    require(n >= 1 && n <= kd::kM, "a block of " + std::to_string(n) + " rows (1.." + std::to_string(kd::kM) + ")");
    of.push_back(uint32_t(asks.size()));
    asks.push_back({uint32_t(asks.size()), n});
  }
  std::vector<DraftBlock> blocks;
  p.used = draft_pass_detail::pack(DraftTable{.edge = kd::kM, .deepest = kd::kM}, asks, of, &blocks);
  for (const DraftBlock& b : blocks) p.row0.push_back(b.row0);
  for (const SeqsList& l : lists)
    if (p.used <= l.rows && need.size() <= l.slots) {
      p.rows = l.rows;
      break;
    }
  return p;
}

void fill_seqs_table(uint32_t* t, uint32_t M, uint32_t slots, std::span<const SeqsBlock> blocks) {
  mark_rows(t, M, slots, blocks, &SeqsBlock::rows);
  for (const SeqsBlock& b : blocks) {
    require(b.k + 1 == b.rows, "block " + std::to_string(b.z) + ": K " + std::to_string(b.k) + " in " +
                                   std::to_string(b.rows) + " rows");
    // the DPAS attention part reads a block from the 8-row block that holds its first row (df_attn_dpas.cl RB)
    require(b.row0 / kd::kM == (b.row0 + b.rows - 1) / kd::kM,
            "block " + std::to_string(b.z) + "'s rows " + std::to_string(b.row0) + " + " + std::to_string(b.rows) +
                " cross an 8-row edge");
    uint32_t* f = t + M + 8 * b.z;
    f[0] = b.row0;
    f[1] = b.rows;
    f[2] = b.pos;
    f[3] = b.k;
    f[4] = b.anchor;
    std::memcpy(&f[5], &b.temperature, 4);
    f[6] = b.seed_lo;
    f[7] = b.seed_hi;
  }
}

void fill_proj_table(uint32_t* t, uint32_t M, uint32_t slots, std::span<const ProjBlock> blocks) {
  mark_rows(t, M, slots, blocks, &ProjBlock::n);
  for (const ProjBlock& b : blocks) {
    uint32_t* f = t + M + 8 * b.z;
    f[0] = b.row0;
    f[1] = b.n;
    f[2] = b.pos;
  }
}

}  // namespace runtime::dflash
