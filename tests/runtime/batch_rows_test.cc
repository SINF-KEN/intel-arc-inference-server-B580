// runtime/batch_rows.h on the host - the row table's device layout, the rules a
// table keeps, the slots' KV bases, and the memory of layouts by the code's own formulas.
// No device. The weights are memory_plan_test's derived byte counts (the int8 head; the MTP head apart).
//
// Pinned: the per-slot rows (KV a position with the head's layer, the state a slot) exactly, and every layout
// total quoted to their printed precision (0.01 GB; "~" ones to 0.1 GB); the largest batch that
// fits Qwen3.8 with MTP.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>
#include "check.h"
#include "contract_death.h"
#include "kernels/batch_kernels.h"
#include "model/model_desc.h"
#include "runtime/batch_rows.h"
#include "runtime/draft_tree.h"
#include "runtime/memory_plan.h"

namespace {
using runtime::BatchLayout;
using runtime::BatchRow;
using runtime::RowRun;
using runtime::SlotSpec;

// memory_plan_test.cc's derived weights: the int8 head, without the MTP head and the RoPE table.
constexpr size_t kLmBf16 = 2542796800ull, kLmInt8 = 1271398400ull + 993280ull;
constexpr size_t kQwenInt8Weights = 18086971392ull - 4194304ull - kLmBf16 + kLmInt8;   // 16,812,371,968
constexpr size_t kMtpWeights = 424673280ull * 2 + 5ull * 5120 * 4 + 2048;               // 849,451,008
// 32.53 GB less the default reserve.
constexpr size_t kBudget = 32530000000ull - size_t(runtime::kDefaultReserveGb * 1e9);
constexpr double kGB = 1e9;

void check_device_layout() {
  // The kernels' BROW_* words (src/kernels/CMakeLists.txt) mirror BatchRow's fields: capture.cc (B70_BATCH_PROBE)
  // static_asserts the pair; the values are repeated here so a moved field fails a host test too.
  CHECK_EQ(runtime::kBatchRowWords, 8u);
  CHECK_EQ(kernels::batch_row::kWords, runtime::kBatchRowWords);
  CHECK_EQ(kernels::batch_row::kPos, 0u);
  CHECK_EQ(kernels::batch_row::kKvBase, 1u);
  CHECK_EQ(kernels::batch_row::kSrc, 2u);
  CHECK_EQ(kernels::batch_row::kDst, 3u);
  CHECK_EQ(kernels::batch_row::kSlot, 4u);
  CHECK_EQ(kernels::batch_row::kShift, 7u);
  CHECK_EQ(sizeof(runtime::BatchRowTable), size_t{1024});   // 32 rows
}

void check_rules() {
  const BatchLayout lay{{{36864, true}, {8192, true}, {8192, true}, {8192, true}}};
  CHECK_EQ(lay.total(), 61440u);
  CHECK_EQ(lay.kv_base(0), 0u);
  CHECK_EQ(lay.kv_base(1), 36864u);
  CHECK_EQ(lay.kv_base(3), 36864u + 2 * 8192);
  // 2 slots x 4 rows (an MTP-shaped step): every row's base, src, dst, position.
  const runtime::RowTable t = runtime::make_rows(lay, {{0, 32768, 4, 0, {4, 5, 6, 7}}, {2, 4096, 4, 2, {8, 9, 10, 11}}});
  CHECK_EQ(t.size(), size_t{8});
  CHECK_EQ(t[3].pos, 32771u);
  CHECK_EQ(t[4].kv_base, 36864u + 8192);
  CHECK_EQ(t[5].src, 2u);
  CHECK_EQ(t[7].dst, 11u);
  CHECK(runtime::run_lengths(t) == (std::vector<uint32_t>{4, 4}));
  // each run's rotary shift (its request's images) is every one of its rows': the _MR builds read it from the table
  RowRun shifted0{0, 100, 2, 0, {4, 5}}, shifted1{2, 50, 3, 2, {8, 9, 10}};
  shifted0.shift = -37;
  const runtime::RowTable ts = runtime::make_rows(lay, {shifted0, shifted1});
  CHECK(ts[0].shift == -37 && ts[1].shift == -37 && ts[2].shift == 0 && ts[4].shift == 0);
  CHECK_EQ(t[0].shift, 0);
  // A run may write its own src (the tile is read before the first write: in-place row 0).
  CHECK(!dies([&] { runtime::make_rows(lay, {{1, 10, 2, 1, {1, 5}}, {3, 10, 1, 3, {3}}}); }));
  // The rules.
  CHECK(dies([&] { runtime::make_rows(lay, {}); }));                                            // no row
  // 9 rows in two runs is a step (the 16-row list's); a run of 9 rows is not.
  CHECK(!dies([&] { runtime::make_rows(lay, {{0, 0, 5, 0, {4, 5, 6, 7, 8}}, {1, 0, 4, 1, {9, 10, 11, 12}}}); }));
  {
    std::vector<runtime::BatchRow> r9(9);
    for (uint32_t m = 0; m < 9; ++m) r9[m].pos = m;   // slot 0, kv_base 0, one src
    CHECK(dies([&] { runtime::check_rows(r9, lay, true); }));
    r9.resize(8);
    CHECK(!dies([&] { runtime::check_rows(r9, lay, true); }));
  }
  CHECK(dies([&] { runtime::make_rows(lay, {{4, 0, 1, 4, {5}}}); }));                             // no slot 4
  CHECK(dies([&] { runtime::make_rows(lay, {{1, 8191, 2, 1, {5, 6}}}); }));                       // past the slot
  CHECK(dies([&] { runtime::make_rows(lay, {{1, 10, 1, 1, {5}}, {2, 10, 1, 2, {6}}, {1, 11, 1, 1, {7}}}); }));  // split
  CHECK(dies([&] { runtime::make_rows(lay, {{1, 10, 2, 1, {5, 5}}}); }));                         // one dst twice
  CHECK(dies([&] { runtime::make_rows(lay, {{1, 10, 1, 1, {2}}, {2, 10, 1, 2, {6}}}); }));          // another run's src
  CHECK(dies([&] { runtime::make_rows(lay, {{1, 10, 1, 3, {5}}, {2, 10, 1, 3, {6}}}); }));          // one src, two runs
  CHECK(dies([&] { runtime::make_rows(lay, {{1, 10, 2, 1, {5}}}); }));                            // dsts != rows
  // Rows built by hand: a position gap and a src change inside a run, a wrong base.
  runtime::RowTable r = runtime::make_rows(lay, {{1, 10, 3, 1, {5, 6, 7}}});
  r[2].pos = 13;
  CHECK(dies([&] { runtime::check_rows(r, lay); }));
  r[2].pos = 12;
  r[1].src = 2;
  CHECK(dies([&] { runtime::check_rows(r, lay); }));
  r[1].src = 1;
  r[0].kv_base = 0;
  CHECK(dies([&] { runtime::check_rows(r, lay); }));
}

// a KV page pool's sequences - every one at the per-request cap. A row's base is its sequence's region of
// the page table (kv_pages(cap) entries a sequence, whole pages); a row may sit anywhere below the cap, never at it.
void check_pool_layout() {
  const uint32_t cap = 36864 + 1000;   // 19 pages
  BatchLayout lay;
  for (int q = 0; q < 4; ++q) lay.slots.push_back({cap, true});
  CHECK_EQ(lay.kv_base(1), 19u * runtime::kKvPage);
  CHECK_EQ(lay.kv_base(3), 3u * 19 * runtime::kKvPage);
  CHECK_EQ(lay.total(), 4u * 19 * runtime::kKvPage);   // the table's entries x kKvPage
  const runtime::RowTable t = runtime::make_rows(lay, {{0, cap - 4, 4, 0, {4, 5, 6, 7}}, {3, 40, 4, 12, {12, 13, 14, 15}}});
  CHECK_EQ(t[4].kv_base, 3u * 19 * runtime::kKvPage);
  CHECK(dies([&] { runtime::make_rows(lay, {{2, cap - 1, 2, 8, {8, 9}}}); }));   // a row at the cap
  std::printf("pool layout: 4 sequences of %u, bases a table region of 19 pages each\n", cap);
}

double gb(size_t b) { return double(b) / kGB; }

void print(const char* name, const runtime::BatchMemory& m) {
  const double spare = (double(kBudget) - double(m.total())) / kGB;
  std::printf("| %-56s | %6.2f | %5.2f | %6.2f | %5.2f | %6.2f | %+6.2f |\n", name, gb(m.kv), gb(m.state), gb(m.weights),
              gb(m.scratch), gb(m.total()), spare);
}

void check_memory() {
  const model::ModelDesc& q = model::qwen38();
  using runtime::KvCache;
  // The per-slot rows, exactly: KV a position with the head's layer (int8), the state of an MTP slot.
  const runtime::BatchMemory q1 = runtime::batch_memory(q, {{1, true}}, KvCache::Int8, 0, 0);
  const runtime::BatchMemory q0 = runtime::batch_memory(q, {{0, true}}, KvCache::Int8, 0, 0);
  CHECK_EQ(q1.kv - q0.kv, size_t{35088});
  // 0.182 GB (the conv ring 32 deep): one GDN state an MTP slot too - its lists keep the rows pending
  CHECK_EQ(q0.state, size_t{150994944} + 31457280);
  // Without MTP: no head layer, one GDN state.
  CHECK_EQ(runtime::batch_memory(q, {{1, false}}, KvCache::Int8, 0, 0).kv -
               runtime::batch_memory(q, {{0, false}}, KvCache::Int8, 0, 0).kv,
           size_t{33024});
  CHECK_EQ(runtime::batch_memory(q, {{0, false}}, KvCache::Int8, 0, 0).state, size_t{150994944} + 31457280);

  std::printf("| %-56s | KV GB | state | weights | scratch | total | spare |\n", "layout (int8 KV unless said; DERIVED)");
  const auto mk = runtime::main_and_short;
  const runtime::BatchMemory qd = runtime::batch_memory(q, mk(4, 131072, 32768, true), KvCache::Int8, kQwenInt8Weights, kMtpWeights);
  print("Qwen3.8 1 x 131072 + 3 x 32768, MTP (decided)", qd);
  // The prefill default is l0: the shared scratch holds the slab and no Int8State.
  // The int8 prefill sizing holds one layer's unscaled bf16 K/V temporary at the longest slot's capacity.
  // MTP buffers on one sequence (MtpDims::sizes: gdn_pend_'s two parities, 2 x 51.5 MB, and hh at 65
  // rows, +0.5 MB) and the a||b dense GEMM's B slabs (route_slab_bytes: 48 x 5120 x 256 bf16, 125.8 MB) with its
  // pitch-256 output rows (+1 MB) add 0.230 GB to 0.808.
  // An MTP slot holds one GDN state (its lists keep the rows pending: 12 states less than 4 a slot at 4 slots),
  // and the shared scratch one snapshot staging (EngineSizes::snap_stage, 0.182 GB).
  const double raw128 = gb(size_t{131072} * 4 * 256 * 2 * 2);
  const double states12 = gb(size_t{12} * 150994944);
  const double stage = gb(runtime::EngineDims::sizes(q, KvCache::Int8, 1, true, false).snap_stage);
  // The split flash's partials at the longest slot (PrefillScratchSizes::pf_split): every 2048-key span of the slot,
  // 24 q-heads x 128 rows x 258 floats each - 0.203 GB at 131072, 0.101 GB at 65536.
  const auto split = [](uint32_t len) { return gb(size_t{(len - 1) / 2048 + 1} * 24 * 128 * 258 * 4); };
  CHECK_NEAR(gb(qd.weights), 17.70, 0.015);
  CHECK_NEAR(gb(qd.scratch), 1.038 + stage + raw128 + split(131072), 0.015);   // the decode scratch at 16 rows
  CHECK_NEAR(gb(qd.total()), 29.323 - states12 + stage + raw128 + split(131072), 0.015);
  // The spare rows: what the layouts leave of the card, less the reserve.
  CHECK_NEAR((double(kBudget) - double(qd.total())) / kGB,
             3.207 - runtime::kDefaultReserveGb + states12 - stage - raw128 - split(131072), 0.015);
  const runtime::BatchMemory q4 = runtime::batch_memory(q, mk(4, 65536, 65536, true), KvCache::Int8, kQwenInt8Weights, kMtpWeights);
  print("Qwen3.8 4 x 65536, MTP", q4);
  CHECK_NEAR((double(kBudget) - double(q4.total())) / kGB,
             2.074 - runtime::kDefaultReserveGb + states12 - stage - gb(size_t{65536} * 4 * 256 * 2 * 2) -
                 split(65536), 0.015);
  print("Qwen3.8 1 x 131072 + 3 x 32768, MTP, bf16 KV",
        runtime::batch_memory(q, mk(4, 131072, 32768, true), KvCache::Bf16, kQwenInt8Weights, kMtpWeights));
  print("Qwen3.8 1 x 131072 (today's engine), MTP",
        runtime::batch_memory(q, mk(1, 131072, 0, true), KvCache::Int8, kQwenInt8Weights, kMtpWeights));

  // The refusal rule: the largest batch that fits.
  CHECK_EQ(runtime::largest_batch(q, 4, 131072, 32768, true, KvCache::Int8, kQwenInt8Weights, kMtpWeights, kBudget), 4u);
  std::printf("largest batch (1 x 131072 + short 32768, int8 KV, one card): Qwen3.8 MTP 4\n");
}
// A list of draft trees, for every model: a row's position is its depth's and its place in the caches its index's; rows
// past the list's last one are valid anchors (depth and index 0: a kernel may read all of them); and the commit list finds
// the kept path's last row in its request's first one.
void check_trees() {
  BatchLayout lay;
  lay.slots = {{8192}, {8192}, {8192}};
  const std::vector<std::vector<uint8_t>> parents = {
      {0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, {0}, {0, 0, 1}};   // a tree beside a request without drafts and a chain
  const uint32_t pos[] = {2040, 7, 300};
  std::array<runtime::TreeRow, 32> trees;
  std::memset(trees.data(), 0xAA, sizeof(trees));
  runtime::RowRuns runs;
  uint32_t M = 0;
  for (uint32_t s = 0; s < parents.size(); ++s) {
    runtime::tree_rows(parents[s], &trees[M]);
    RowRun r;
    r.slot = r.src = s;
    r.pos = pos[s];
    r.rows = uint32_t(parents[s].size());
    r.dst.assign(r.rows, s);
    r.tree = {&trees[M], r.rows};
    runs.push_back(r);
    M += r.rows;
  }
  runtime::tree_pad(trees.data(), M, uint32_t(trees.size()));
  for (uint32_t r = M; r < trees.size(); ++r) CHECK(trees[r].depth == 0 && trees[r].index == 0 && trees[r].path[0] == 0);
  const runtime::RowTable t = runtime::make_rows(lay, runs, /*deferred=*/true);
  CHECK_EQ(t.size(), size_t(M));
  runtime::BatchRowTable table{};
  uint32_t row = 0;
  for (uint32_t s = 0; s < parents.size(); ++s) {
    const uint32_t row0 = row;
    std::vector<uint32_t> depth(parents[s].size(), 0);
    for (uint32_t i = 0; i < depth.size(); ++i, ++row) {
      if (i > 0) depth[i] = depth[parents[s][i]] + 1;
      CHECK_EQ(t[row].pos, pos[s] + depth[i]);
      CHECK_EQ(t[row].kv_base + t[row].pos, lay.kv_base(s) + pos[s] + i);
      table.row[row] = t[row];
    }
    for (uint32_t kept = 0; kept < depth.size(); ++kept) {   // the path that ends at each row
      std::vector<uint8_t> path{uint8_t(kept)};
      while (path.front() != 0) path.insert(path.begin(), parents[s][path.front()]);
      CHECK_EQ(uint32_t(path.size()), depth[kept] + 1);
      runtime::mark_kept(table, row0, path);
      CHECK_EQ(table.row[row0].src, kept);
      for (uint32_t i = 1; i < depth.size(); ++i) CHECK_EQ(table.row[row0 + i].src, s);
    }
  }
}
}  // namespace

int main() {
  check_device_layout();
  check_trees();
  check_rules();
  check_pool_layout();
  check_memory();
  std::printf("batch_rows_test OK\n");
  return 0;
}
