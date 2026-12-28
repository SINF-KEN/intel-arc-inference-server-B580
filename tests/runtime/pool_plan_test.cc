// the planner's sequences of one card on the host - runtime::plan_pool and runtime::pool_that_fits
// (--max-num-seqs N: N requests sharing a KV page pool). No device: the sizes are runtime/buffer_sizes.h's functions,
// the weights memory_plan_test's derived byte counts.
//
// Pinned:
//   1. SlotDims and MtpDims at one sequence add nothing to plan();
//   2. four sequences over 229376 positions (int8 KV, MTP; 131072 + 3 x 32768) reconcile byte for byte
//      with method (runtime::batch_memory) - plan_pool also counts the RoPE table at the pool's
//      positions (the engine loads one table at max_len; batch_memory's at the longest slot), the further sequences'
//      hh rows and the row lists' (MtpDims::hh_rows), SlotDims' control blocks and the page table - and its total to
//      the printed precision. Int8 prefill's raw widening scratch is at the cap in both (3j: one sequence prefills
//      at a time, so the engine sizes it at PrefillScratch::kv8_len; 3e had it at the pool's positions);
//   3. the pool (plan_pool, pool_that_fits): check_pool's comment.
//   4. every combination with the MTP head starts: check_mtp_combinations' comment - and plans the split flash's
//      partials at its depth (check_split_planned).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <string>
#include <vector>
#include "check.h"
#include "contract_death.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/batch_rows.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill_backend.h"

namespace {
using runtime::KvCache;

// memory_plan_test.cc's derived weights (the int8 head, the MTP head apart, no RoPE table).
constexpr size_t kLmBf16 = 2542796800ull, kLmInt8 = 1271398400ull + 993280ull;
constexpr size_t kQwenInt8Weights = 18086971392ull - 4194304ull - kLmBf16 + kLmInt8;   // 16,812,371,968
constexpr size_t kMtpWeights = 424673280ull * 2 + 5ull * 5120 * 4 + 2048;               // 849,451,008
constexpr size_t kDevice = 32530000000ull;
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr double kGB = 1e9;

// The split flash's partials planned at one sequence's depth `len` (PrefillScratchDims::sizes' pf_split, beside the slab,
// the a||b slabs and int8 KV's widening): every span of its deepest chunk of kSplitMaxRows rows, so the split never
// turns off for room at any depth the plan reaches.
void check_split_planned(const runtime::MemoryPlan& p, const model::ModelDesc& d, uint32_t len, uint32_t chunk_cap,
                         runtime::KvCache kv) {
  using D = runtime::PrefillScratchDims;
  const runtime::PrefillScratchSizes s = D::sizes(len, d, chunk_cap);
  CHECK(s.pf_split >= size_t{(len - 1) / D::kFoldSpan + 1} * d.fa_q_heads * D::kSplitMaxRows * (256 + 2) * 4);
  CHECK_EQ(p.prefill_lazy, s.slab + runtime::route_slab_bytes(d, 0, d.layers) +
                               (kv == runtime::KvCache::Int8 ? s.kv8_raw : 0) + s.pf_split);
}

void check_one_sequence() {
  const model::ModelDesc& q = model::qwen38();
  // SlotDims and MtpDims at one sequence: nothing more.
  CHECK_EQ(runtime::SlotDims::sizes(q, 1, true).total(), size_t{0});
  CHECK_EQ(runtime::MtpDims::hh_rows(1), runtime::DecodeScratchDims::kDeepM + 1);
  CHECK_EQ(runtime::MtpDims::sizes(16384, q, KvCache::Bf16, 4, 1).total(),
           runtime::MtpDims::sizes(16384, q).total());
}

void check_decided_layout() {
  const model::ModelDesc& q = model::qwen38();
  const runtime::PoolShape s{4, 112, 131072};   // 229376 positions, a request up to 131072
  const runtime::MemoryPlan p = runtime::plan_pool(q, s, true, kQwenInt8Weights + kMtpWeights, {}, KvCache::Int8);
  CHECK_EQ(p.max_len, 229376u);
  CHECK(p.slot_lens == std::vector<uint32_t>(4, 131072));
  const runtime::BatchMemory b = runtime::batch_memory(q, runtime::main_and_short(4, 131072, 32768, true),
                                                       KvCache::Int8, kQwenInt8Weights, kMtpWeights);
  // The engine sizes RoPE at the summed positions; its raw-widening buffer at the longest slot, as batch_memory (3j).
  const size_t rope = model::Qwen35::rope_table_bytes(229376) - model::Qwen35::rope_table_bytes(131072);
  // one sequence's hh rows (65) now outnumber four slots' (60)
  const int64_t hh = (int64_t(runtime::MtpDims::hh_rows(4)) - runtime::MtpDims::hh_rows(1)) * q.hidden * 2;
  const size_t ctl = runtime::SlotDims::sizes(q, 4, true).controls;
  // 10 Controls of 832 B, 4 tables of 32 rows x 32 B: the main rows', their draft trees', the head's and the row draft's
  CHECK_EQ(ctl, size_t{10} * 832 + 4 * 1024);
  // the decode scratch at the 32-row lists' rows, not the 16 one sequence's int8 plan has
  const size_t wide = runtime::DecodeScratchDims::sizes(229376, q, 32).total() - runtime::DecodeScratchDims::sizes(229376, q).total();
  const size_t pages = size_t(runtime::pool_table_pages(s)) * 4;   // the page table, 4 x 64 entries
  CHECK_EQ(runtime::SlotDims::sizes(q, 4, true, 256).pages, pages);
  // one sequence carries the deferred GDN rows (EngineSizes::gdn_pend); with MTP several
  // carry their own each
  const size_t deep = runtime::EngineDims::sizes(q, KvCache::Int8, 1, true, false).gdn_pend;
  const size_t deep4 = runtime::EngineDims::sizes(q, KvCache::Int8, 4, true, false).gdn_pend;
  CHECK_EQ(deep4, 4 * deep);
  CHECK_EQ(p.total(), size_t(int64_t(b.total() + rope + ctl + pages - deep + deep4 + wide) + hh));
  // 3e sized the widening scratch at the pool's positions: 384 MiB (98304 positions x 4 KiB) more than the cap needs;
  // the split flash's partials are at the cap too (48 spans fewer than the pool's 112).
  const size_t split_extra = size_t{48} * 24 * 128 * 258 * 4;
  CHECK_EQ(runtime::plan(q, 229376, true, kQwenInt8Weights + kMtpWeights, {}, KvCache::Int8).prefill_lazy -
               p.prefill_lazy,
           size_t{402653184} + split_extra);
  CHECK_EQ(p.kv, b.kv - (runtime::MtpDims::sizes(229376, q, KvCache::Int8).kv_k * 2));   // the head's KV is MTP's
  // The further slots' state: 3 x (a GDN state + a ring) + the hh rows + the controls - one state a sequence, as
  // without MTP: its lists keep the rows pending (the deferred rows are plan()'s `deep`, not the slots' state).
  CHECK_EQ(p.slot_state, size_t(int64_t(size_t{3} * (size_t{150994944} + 31457280) + ctl + pages) + hh));
  CHECK_EQ(p.deep, deep4);
  // "total 29.10 GB, 1.93 GB spare" (l0-int8); on the l0 default 0.087 GB less (batch_rows_test's 29.01).
  // + the a||b's dense GEMM slabs (0.126 GB), less the 12 GDN states no list reads (3 a sequence) for the one
  // snapshot staging.
  const size_t stage = runtime::EngineDims::sizes(q, KvCache::Int8, 4, true, false).snap_stage;
  const size_t raw128 = size_t{131072} * 4 * 256 * 2 * 2;
  // the split flash's partials at the cap: 64 spans x 24 q-heads x 128 rows x 258 floats
  const size_t split128 = runtime::PrefillScratchDims::sizes(131072, q, runtime::PrefillScratchDims::kCDefault).pf_split;
  CHECK_EQ(split128, size_t{64} * 24 * 128 * 258 * 4);
  CHECK_NEAR(p.total() / kGB,
             29.119 + double(raw128 + split128 + runtime::route_slab_bytes(q, 0, q.layers) + deep4 + wide + stage) / kGB -
                 double(size_t{12} * 150994944) / kGB,
             0.01);   // + the four sequences' deferred GDN rows
  std::printf("plan_pool 4 up to 131072 in 229376 positions, int8 KV, MTP: %.3f GB (batch_memory %.3f + RoPE %.3f + hh %.6f + "
              "controls %zu B + page table %zu B), spare %.3f GB\n",
              p.total() / kGB, b.total() / kGB, rope / kGB, hh / kGB, ctl, pages,
              (double(kDevice - kReserve) - p.total()) / kGB);
  // Without MTP: one GDN state a further sequence (SlotDims' states), no head KV, no hh rows.
  const runtime::MemoryPlan n = runtime::plan_pool(q, s, false, kQwenInt8Weights, {}, KvCache::Int8);
  CHECK_EQ(n.slot_state, size_t{3} * (size_t{150994944} + 31457280) + ctl + pages);
  // ... less the widening scratch's further 98304 positions (3j: at the cap, not the pool's positions) and the split's
  // further spans.
  CHECK_EQ(n.total() - n.slot_state,
           runtime::plan(q, 229376, false, kQwenInt8Weights, {}, KvCache::Int8).total() - size_t{402653184} -
               split_extra);
  // bf16 KV widens nothing: plan() at the sum less the split's further spans.
  const runtime::MemoryPlan nb = runtime::plan_pool(q, s, false, kQwenInt8Weights, {}, KvCache::Bf16);
  CHECK_EQ(nb.total() - nb.slot_state,
           runtime::plan(q, 229376, false, kQwenInt8Weights, {}, KvCache::Bf16).total() - split_extra);
}

// the KV page pool. Its KV is plan()'s at the pool's positions; the pool that fits is the
// most pages that fit; the sizes at 2 .. 8 requests, bf16 and int8, are printed (the startup lines' numbers).
void check_pool() {
  const model::ModelDesc& q = model::qwen38();
  const size_t w = kQwenInt8Weights + kMtpWeights;
  constexpr uint32_t kTrained = 262144, P = runtime::kKvPage;
  for (KvCache kv : {KvCache::Bf16, KvCache::Int8}) {
    const runtime::PoolShape s{4, 112, 131072};
    CHECK_EQ(runtime::pool_table_pages(s), 4u * 64);
    const runtime::MemoryPlan pool = runtime::plan_pool(q, s, true, w, {}, kv);
    CHECK_EQ(pool.max_len, 229376u);
    CHECK_EQ(pool.kv, runtime::plan(q, 229376, true, w, {}, kv).kv);
    CHECK_EQ(pool.pool_pages, 112u);
    CHECK(pool.slot_lens == (std::vector<uint32_t>(4, 131072)));
  }
  std::printf("| --max-num-seqs | KV | pool (MTP, --max-len auto) | one request up to | total GB | spare GB |\n");
  for (KvCache kv : {KvCache::Bf16, KvCache::Int8})
    for (uint32_t seqs = 2; seqs <= runtime::SlotDims::kMaxSeqs; ++seqs) {
      const runtime::PoolShape s = runtime::pool_that_fits(q, seqs, true, w, kDevice, kReserve, kTrained, {}, kv);
      CHECK(s.seqs == seqs && s.pages != 0);
      CHECK_EQ(s.cap, std::min<uint32_t>(s.pages * P, kTrained));
      const runtime::MemoryPlan p = runtime::plan_pool(q, s, true, w, {}, kv);
      CHECK(p.total() + kReserve <= kDevice);
      if (s.pages < seqs * (kTrained / P)) {   // one page more does not fit
        const runtime::PoolShape more{seqs, s.pages + 1, std::min<uint32_t>((s.pages + 1) * P, kTrained)};
        CHECK(runtime::plan_pool(q, more, true, w, {}, kv).total() + kReserve > kDevice);
      }
      const double t = p.total() / kGB;
      std::printf("| %u | %s | %u pages of %u = %llu positions | %u | %.3f | %.3f |\n", seqs, runtime::kv_cache_name(kv),
                  s.pages, P, static_cast<unsigned long long>(s.positions()), s.cap, t, double(kDevice - kReserve) / kGB - t);
    }
  // The startup breakdown names the pool.
  const std::string line = runtime::describe(runtime::plan_pool(q, {4, 70, 143360}, true, w, {}, KvCache::Bf16), kDevice,
                                             kReserve);
  CHECK(line.find("4 requests sharing a KV pool of 70 pages of 2048, one up to 143360") != std::string::npos);
  // Caller bugs: one sequence (plan() itself), one past a card's slots, a cap off the grid or past the pool. Refused: a
  // limit below one quantum.
  const auto throws = [](auto f) {
    try {
      f();
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  CHECK(dies([&] { runtime::plan_pool(q, {1, 64, 131072}, true, w); }));
  CHECK(dies([&] { runtime::plan_pool(q, {runtime::SlotDims::kMaxSeqs + 1, 64, 131072}, true, w); }));
  CHECK(dies([&] { runtime::plan_pool(q, {4, 64, 131000}, true, w); }));
  CHECK(dies([&] { runtime::plan_pool(q, {4, 64, 131072 + 256}, true, w); }));
  CHECK(throws([&] { runtime::pool_that_fits(q, 4, true, w, kDevice, kReserve, 255); }));
  // An explicit --max-len caps a request: the pool stops at seqs requests of it.
  const runtime::PoolShape capped = runtime::pool_that_fits(q, 2, true, w, kDevice, kReserve, 32768, {}, KvCache::Int8);
  CHECK_EQ(capped.cap, 32768u);
  CHECK_EQ(capped.pages, 2u * 16);
}

// Every combination one card can be asked with the MTP head - --prefill-backend l0 / l0-int8 x --kv-cache bf16 / int8
// x 1..kMaxSeqs requests x --max-len auto (the trained 262144) / explicit 32768 - on the 32.530 GB card: every one
// starts (one request at 2048-row chunks, the cap the CLI falls back to; several a pool of at least one request's
// pages). The lists keep every sequence's delta-net rows pending, so a sequence holds its one GDN state and the engine
// one snapshot staging (EngineSizes::snap_stage) where the head's buffers held 3 more states a sequence; the gain over
// those 3 states is printed: --max-len auto for one request, the pool's pages for several.
void check_mtp_combinations() {
  const model::ModelDesc& q = model::qwen38();
  const size_t w = kQwenInt8Weights + kMtpWeights;
  const size_t state = runtime::PersistentDims::sizes(0, q).gdn_state;
  constexpr uint32_t kTrained = 262144;
  int combos = 0;
  for (const runtime::PrefillBackend backend : {runtime::PrefillBackend::L0, runtime::PrefillBackend::L0Int8})
    for (const KvCache kv : {KvCache::Bf16, KvCache::Int8})
      for (const uint32_t limit : {kTrained, 32768u})
        for (uint32_t n = 1; n <= runtime::SlotDims::kMaxSeqs; ++n) {
          const runtime::PrefillPath path{true, backend, runtime::PrefillScratchDims::kCDefault};
          const char* be = runtime::prefill_backend_name(backend);
          ++combos;
          const size_t stage = runtime::EngineDims::sizes(q, kv, n, true, false).snap_stage;
          CHECK(stage != 0);
          // the 3 states a sequence the head's buffers held beyond the staging - none grows with the length or the
          // pages, so the plan with them is this one at a reserve larger by them
          const size_t freed = size_t{3} * n * state - stage;
          if (n > 1) {
            const runtime::PoolShape s = runtime::pool_that_fits(q, n, true, w, kDevice, kReserve, limit, path, kv);
            if (s.pages == 0)
              std::fprintf(stderr, "no pool fits: MTP %s %s limit %u N %u\n", be, runtime::kv_cache_name(kv), limit, n);
            CHECK(s.pages != 0);
            if (s.pages == 0) continue;
            const runtime::MemoryPlan pp = runtime::plan_pool(q, s, true, w, path, kv);
            CHECK(pp.total() + kReserve <= kDevice);
            check_split_planned(pp, q, s.cap, path.chunk_cap, kv);   // at the per-request cap
            // the head's buffers hold no GDN slot; every further sequence's state is SlotBuffers' one
            CHECK_EQ(pp.mtp_buffers,
                     runtime::MtpDims::sizes(pp.max_len, q, kv, runtime::MtpDims::kSlots, n, true).total());
            CHECK_EQ(runtime::SlotDims::sizes(q, n, false).states, size_t(n - 1) * state);
            if (limit == 32768) {   // the explicit default: n requests of it, or the pool that fits (8 on bf16 KV: 71
              CHECK_EQ(s.cap, 32768u);                                          // pages, the requests share them)
              CHECK(s.pages >= 32768 / runtime::kKvPage && s.pages <= n * (32768 / runtime::kKvPage));
              if (s.pages < n * (32768 / runtime::kKvPage))
                CHECK(s.pages >= runtime::pool_that_fits(q, n, true, w, kDevice, kReserve, kTrained, path, kv).pages);
              continue;
            }
            const runtime::PoolShape old =
                runtime::pool_that_fits(q, n, true, w, kDevice, kReserve + freed, limit, path, kv);
            CHECK(s.pages >= old.pages);
            std::printf("one card MTP %-7s %-4s %u requests --max-len auto: pool %3u pages (3 more states a sequence "
                        "%3u, +%u), a request up to %6u; staging %.3f GB for %.3f GB\n",
                        be, runtime::kv_cache_name(kv), n, s.pages, old.pages, s.pages - old.pages, s.cap, stage / kGB,
                        (stage + freed) / kGB);
            continue;
          }
          CHECK_EQ(runtime::plan(q, 65536, true, w, path, kv).mtp_buffers,
                   runtime::MtpDims::sizes(65536, q, kv, runtime::MtpDims::kSlots, 1, true).total());
          const uint32_t L2 = runtime::max_len_that_fits(q, true, w, kDevice, kReserve, limit, path, kv);
          if (L2 == 0) std::fprintf(stderr, "refused: MTP %s %s limit %u\n", be, runtime::kv_cache_name(kv), limit);
          CHECK(L2 >= std::min(runtime::kMinAutoMaxLen, limit));
          if (limit == 32768) CHECK_EQ(L2, 32768u);   // the explicit default fits
          check_split_planned(runtime::plan(q, L2, true, w, path, kv), q, L2, path.chunk_cap, kv);
          if (limit != kTrained) continue;
          const uint32_t old2 = runtime::max_len_that_fits(q, true, w, kDevice, kReserve + freed, limit, path, kv);
          runtime::PrefillPath wide = path;
          wide.chunk_cap = runtime::PrefillScratchDims::kCMax;
          const uint32_t L4 = runtime::max_len_that_fits(q, true, w, kDevice, kReserve, limit, wide, kv);
          const uint32_t old4 = runtime::max_len_that_fits(q, true, w, kDevice, kReserve + freed, limit, wide, kv);
          CHECK(L2 >= old2 && L4 >= old4);
          std::printf("one card MTP %-7s %-4s 1 request  --max-len auto at 4096 %6u (3 more states %6u, +%u), at 2048 "
                      "%6u (3 more states %6u, +%u); staging %.3f GB for %.3f GB\n",
                      be, runtime::kv_cache_name(kv), L4, old4, L4 - old4, L2, old2, L2 - old2, stage / kGB,
                      (stage + freed) / kGB);
        }
  std::printf("one card with the MTP head: %d combinations start\n", combos);
}
}  // namespace

int main() {
  check_one_sequence();
  check_decided_layout();
  check_pool();
  check_mtp_combinations();
  std::printf("pool_plan_test OK\n");
  return 0;
}
