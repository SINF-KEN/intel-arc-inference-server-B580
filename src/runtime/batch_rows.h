#pragma once
// the row table - a decode step's rows as (slot, position, GDN state index) - and the host
// arithmetic around it: the rules a table must keep, the slots' KV bases, and the memory of a layout.
// Device-free and header-only. probe (tools/probe/probe_batch_step) and
// runtime::Engine's sequence slots (Engine::verify_rows, runtime::build_rows) use it; the planner's own arithmetic
// for the engine's sequences is runtime::plan_pool (memory_plan.h) - batch_memory below is the layout method,
// which tests/runtime/pool_plan_test reconciles it with byte for byte.
//
// **The device layout.** BatchRowTable is 1 KB of shared memory (32 rows) the host writes before a replay; the kernels'
// BATCH_ROWS builds (gdn_step.cl, attn.cl, attn_v2.cl, kv8.cl) read row m's words at m * kBatchRowWords with the
// indices of src/kernels/CMakeLists.txt's BROW_DEFINES (kernels::batch_row, src/kernels/batch_kernels.h - the host
// mirror, static_asserted against this struct there). The row count is the list's Control::n_active, as for every
// kernel of the list.
//
//   pos      the row's position in its sequence (RoPE, the causal bound, the conv ring's slot)
//   kv_base  the slot's first position in the KV allocation: the row's K / V row is kv_base + pos (
//            with the page table, that position's page in the table - the paged builds look the row up there)
//   src      the GDN state index read at the slot's FIRST row (index 0 = PersistentBuffers::gdn_state, i >= 1 the
//            pool's slot i - 1); later rows of the slot carry the state in registers
//   dst      the GDN state index the state after THIS row is written to
//   slot     the slot (its conv ring; rows of one slot are contiguous - a run)
//   pend     the DEFERRED row build: the slot's Control::gdn_pend before the step (its committed rows the
//            run replays first, and their parity); dst is then unused - no per-row state is written
//   In a list of draft trees (runtime/draft_tree.h: one table row a list row beside this one) pos is the row's logical
//   position, its anchor's + its depth, and kv_base the slot's + its place among its request's rows less its depth, so that
//   kv_base + pos is where its K and V are stored. After the acceptance src holds, on a run's first row, the place of the
//   last row kept (mark_kept): a commit list that reads the kept path from the tree's table starts there.
//   shift    the M-RoPE builds' (the _MR binaries) rotary position offset: the row is roped at pos + shift - the slot's
//            request's runtime::PromptMedia::shift, the same for every row of a run (0: every other build ignores it)
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <inplace_vector>
#include <span>
#include <stdckdint.h>
#include <stdexcept>
#include <vector>

#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/draft_tree.h"
#include "runtime/memory_plan.h"

namespace runtime {

struct BatchRow {
  uint32_t pos = 0, kv_base = 0, src = 0, dst = 0, slot = 0;
  uint32_t pend = 0;   // the slot's pending delta-net rows, count | parity << 8 (the deferred row build)
  uint32_t pad[1] = {0};
  int32_t shift = 0;   // the row's rotary position is pos + shift on every axis (BROW_SHIFT; 0 for text)
};
inline constexpr uint32_t kBatchRowWords = 8;
static_assert(sizeof(BatchRow) == kBatchRowWords * 4, "a row is eight words");
struct BatchRowTable {
  BatchRow row[DecodeScratchDims::kWideRowsM];
};
static_assert(sizeof(BatchRowTable) == 1024, "the table is 32 rows of 32 B");
// A step's rows on the host (make_rows): at most the table's.
using RowTable = std::inplace_vector<BatchRow, DecodeScratchDims::kWideRowsM>;

// One slot of a layout: its positions and whether it carries the MTP head's state (the engine's MTP
// setting holds for every slot of a served layout; the planner's arithmetic below takes it per slot).
struct SlotSpec {
  uint32_t max_len = 0;
  bool mtp = true;
};

// The slots' KV ranges: slot s at the positions after slots 0..s-1 - with several slots each range whole KV pages
//: the engine's regions of the pool's page table, and batch_memory's layouts.
struct BatchLayout {
  std::vector<SlotSpec> slots;
  uint32_t kv_len(uint32_t slot) const {   // the positions slot `slot`'s range takes
    return slots.size() > 1 ? kv_pages(slots[slot].max_len) * kKvPage : slots[slot].max_len;
  }
  uint32_t total() const {
    uint32_t t = 0;
    for (uint32_t s = 0; s < slots.size(); ++s)
      if (ckd_add(&t, t, kv_len(s))) throw std::invalid_argument("BatchLayout: the slots' positions overflow 32 bits");
    return t;
  }
  uint32_t kv_base(uint32_t slot) const
    pre(slot < slots.size()) {
    uint32_t b = 0;
    for (uint32_t s = 0; s < slot; ++s) b += kv_len(s);
    return b;
  }
};

// One slot's rows in a step: `rows` consecutive positions from `pos`, the state read from `src` at the first and
// the state after row j written to dst[j].
struct RowRun {
  uint32_t slot = 0, pos = 0, rows = 1, src = 0;
  std::inplace_vector<uint32_t, DecodeScratchDims::kWideM> dst;
  uint32_t pend = 0;   // the slot's pending rows word (BatchRow::pend), the deferred row build
  int32_t shift = 0;   // its request's rotary shift (BatchRow::shift)
  std::span<const TreeRow> tree{};   // a list of draft trees: its rows' table, a chain's too
};
using RowRuns = std::inplace_vector<RowRun, DecodeScratchDims::kWideRowsM>;   // a step's runs: one row each at least

// The rules a table keeps - the kernels assume them and check none; a table that breaks one is its builder's bug (a
// contract violation):
//   1..kWideRowsM rows, a run at most kM; a slot < the layout's, a row's position < its slot's max_len,
//   kv_base the slot's;
//   a slot's rows contiguous (one run per slot), at consecutive positions, with one src;
//   every dst distinct, and no dst another run's src (every work-group walks the runs in order, so a later run would
//   read a state an earlier run of the same step had overwritten; its OWN src it may write - the tile is read first).
//   `deferred` (the DEFERRED row build): no row writes a dst - every dst is its run's src, unchecked.
//   `tree`: a list of draft trees - its rows' positions are their depths', a run at most kWideM.
inline void check_rows(std::span<const BatchRow> rows, const BatchLayout& lay, bool deferred = false, bool tree = false)
  pre(!rows.empty() && rows.size() <= DecodeScratchDims::kWideRowsM) {
  std::inplace_vector<uint32_t, DecodeScratchDims::kWideRowsM> seen, srcs;   // per run: its slot, its src
  uint32_t run = 0;
  for (size_t m = 0; m < rows.size(); ++m) {
    const BatchRow& r = rows[m];
    contract_assert(r.slot < lay.slots.size());
    contract_assert(r.pos < lay.slots[r.slot].max_len);
    const bool first = m == 0 || rows[m - 1].slot != r.slot;
    run = first ? 1 : run + 1;
    // a tree's row is stored at its place in the run, at or past its position
    contract_assert(tree ? r.kv_base + r.pos == lay.kv_base(r.slot) + rows[m + 1 - run].pos + run - 1 && r.kv_base >= lay.kv_base(r.slot)
                         : r.kv_base == lay.kv_base(r.slot));
    contract_assert(run <= (tree ? DecodeScratchDims::kWideM : DecodeScratchDims::kM));   // the wide lists' delta-net chunks hold whole runs (gdn_step.cl)
    if (first) {
      contract_assert(!std::ranges::contains(seen, r.slot));   // a slot is one run
      seen.push_back(r.slot);
      srcs.push_back(r.src);
    } else {
      contract_assert(tree ? r.pos > rows[m + 1 - run].pos : r.pos == rows[m - 1].pos + 1);
      contract_assert(r.src == rows[m - 1].src);
    }
  }
  // GCC 16.2 drops a contract_assert that is a loop's whole body: the pairwise rules are folded into flags first.
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  bool one_src = true, one_dst = true, own_src = true;
  for (size_t i = 0; i < srcs.size(); ++i)
    for (size_t j = i + 1; j < srcs.size(); ++j) one_src = one_src && srcs[i] != srcs[j];
  for (size_t m = 0; m < rows.size() && !deferred; ++m) {
    for (size_t n = m + 1; n < rows.size(); ++n) one_dst = one_dst && rows[m].dst != rows[n].dst;
    for (size_t n = 0; n < rows.size(); ++n)
      own_src = own_src && (rows[n].slot == rows[m].slot || rows[m].dst != rows[n].src);
  }
  contract_assert(one_src);   // no two runs read one src
  contract_assert(one_dst);   // no two rows write one dst
  contract_assert(own_src);   // no row writes another run's src
}

// The runs as a table, checked (check_rows).
inline RowTable make_rows(const BatchLayout& lay, const RowRuns& runs, bool deferred = false) {
  RowTable t;
  bool tree = false;
  for (const RowRun& run : runs) {
    tree = tree || !run.tree.empty();
    contract_assert(run.rows != 0 && run.dst.size() == run.rows);
    for (uint32_t j = 0; j < run.rows; ++j) {
      contract_assert(t.size() < t.capacity());   // a step carries 1..kWideRowsM rows
      BatchRow r;
      const uint32_t depth = run.tree.empty() ? j : run.tree[j].depth;
      r.pos = run.pos + depth;
      r.kv_base = (run.slot < lay.slots.size() ? lay.kv_base(run.slot) : 0) + j - depth;
      r.src = run.src;
      r.dst = run.dst[j];
      r.slot = run.slot;
      r.pend = run.pend;
      r.shift = run.shift;
      t.push_back(r);
    }
  }
  check_rows(t, lay, deferred, tree);
  return t;
}

// After the acceptance of a list of trees: the kept path of the run that starts at row `row0`, for a commit list.
inline void mark_kept(BatchRowTable& t, uint32_t row0, std::span<const uint8_t> path) pre(!path.empty()) {
  t.row[row0].src = path.back();
}

// The table's shape: the run lengths in row order (what a captured list's per-run copies depend on).
inline std::vector<uint32_t> run_lengths(std::span<const BatchRow> rows) {
  std::vector<uint32_t> n;
  for (size_t m = 0; m < rows.size(); ++m)
    if (m == 0 || rows[m - 1].slot != rows[m].slot)
      n.push_back(1);
    else
      ++n.back();
  return n;
}

// --- the memory of a layout --------------------------------------------------------------
//
// The code's own formulas (buffer_sizes.h, memory_plan.h) per slot and shared:
//   kv       per slot, K and V at the slot's max_len over the FA layers + the MTP head's layer when the slot has MTP
//   state    per slot, the GDN states (MtpDims::kSlots with MTP off the pending rows' shapes, else 1) and one conv ring
//   weights  the loaded weights in the serving form (the int8 head), the MTP head's when any slot has MTP, the RoPE
//            table at the longest slot
//   scratch  runtime::plan's decode state without the persistent state and the head's KV / spec states, + its prefill
//            scratch + int8 (the default backend's: l0, so none) - shared by the slots, one prefill at a time (the MTP
//            head's snapshot staging too)
// `weights` excludes the MTP head and the RoPE table: memory_plan_test's kQwenInt8Weights.
struct BatchMemory {
  size_t kv = 0, state = 0, weights = 0, scratch = 0;
  size_t total() const { return kv + state + weights + scratch; }
};
inline BatchMemory batch_memory(const model::ModelDesc& d, const std::vector<SlotSpec>& slots, KvCache kv,
                                size_t weights, size_t mtp_head) {
  BatchMemory m;
  uint32_t longest = 0;
  bool any_mtp = false;
  const bool pending = EngineDims::deferred(d);
  for (const SlotSpec& s : slots) {
    const PersistentSizes ps = PersistentDims::sizes(s.max_len, d, kv);
    m.kv += ps.kv_k + ps.kv_v;
    m.state += ps.gdn_state * (s.mtp && !pending ? MtpDims::kSlots : 1) + ps.conv_ring;
    if (s.mtp) {
      const MtpSizes ms = MtpDims::sizes(s.max_len, d, kv);
      m.kv += ms.kv_k + ms.kv_v;
    }
    longest = s.max_len > longest ? s.max_len : longest;
    any_mtp = any_mtp || s.mtp;
  }
  m.weights = weights + (any_mtp ? mtp_head : 0) + model::Qwen35::rope_table_bytes(longest);
  const MemoryPlan p = plan(d, longest, any_mtp, 0, PrefillPath{}, kv);
  const PersistentSizes ps = PersistentDims::sizes(longest, d, kv);
  m.scratch = p.decode_state - ps.gdn_state - ps.conv_ring + p.prefill_scratch + p.int8;
  if (any_mtp) {
    const MtpSizes ms = MtpDims::sizes(longest, d, kv, MtpDims::kSlots, 1, pending);
    m.scratch -= ms.gdn_spec + ms.kv_k + ms.kv_v;
  }
  return m;
}

// One long slot and `n - 1` short ones, every slot's MTP as given (layouts).
inline std::vector<SlotSpec> main_and_short(uint32_t n, uint32_t main_len, uint32_t short_len, bool mtp) {
  std::vector<SlotSpec> v{{main_len, mtp}};
  for (uint32_t i = 1; i < n; ++i) v.push_back({short_len, mtp});
  return v;
}

// The largest n <= max_n whose main_and_short layout fits `budget` bytes (the device less the reserve); 0 if none
// (the number the refusal names).
inline uint32_t largest_batch(const model::ModelDesc& d, uint32_t max_n, uint32_t main_len, uint32_t short_len,
                              bool mtp, KvCache kv, size_t weights, size_t mtp_head, size_t budget) {
  for (uint32_t n = max_n; n >= 1; --n)
    if (batch_memory(d, main_and_short(n, main_len, short_len, mtp), kv, weights, mtp_head).total() <= budget)
      return n;
  return 0;
}

}  // namespace runtime
