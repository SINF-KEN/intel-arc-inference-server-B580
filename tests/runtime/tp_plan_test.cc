// The --parallel tp pool planner (runtime::tp_plan_pool / tp_pool_that_fits): several requests on one KV page pool
// split over both cards. Host arithmetic only.
//
// Every combination the CLI can ask - --prefill-backend l0 / l0-int8 x --kv-cache bf16 / int8 x MTP / DFlash 2 / DSpine
// (its int4 export, a block of 16: one sequence's 16-row tap list on the 32-row landing at bf16 KV) / no proposer x N 1..8 x --max-len auto (the trained 262144) / explicit 32768 - on two 32.5 GB cards holding a card's
// weights (10.56 GB) and the serve reserve:
//   N = 1      the one-sequence tp plan: tp_plan_pool refuses one sequence (tp_card_plan / tp_max_len_that_fits plan
//   it);
//              b70-serve plans its prefill at 4096 rows a card: --max-len auto sized at 4096 fits both cards, and the
//              limit asked explicitly (where 2048-row chunks reach it) plans at tp_chunk_cap_that_fits' cap and fits;
//   N >= 2     a pool that fits both cards (each card's plan + the reserve), one request reaching at least
//              min(4096, the limit), the cap on the quantum grid and at most the limit, and the pool maximal (a page
//              more does not fit, or N requests at the cap could not use it);
//   DFlash     N above 4 refused by name (--spec mtp);
//   GDN slots  with a proposer no sequence holds a state past its state 0 (every list keeps the rows pending): one
//              request's --max-len auto gain over a card's 7 (a drafter) or 3 (MTP) printed, and a pool's pages over
//              slot 0's 7 and every further sequence's 8 (MTP: 3 and 4) - a state a further sequence, SlotBuffers';
//   a proposer the 16- and 32-row lists' terms (tp_wide_rows_bytes) in the sequences' state;
// four cards (--parallel replica-tp): N in {1, 2, 4, 8, 16} requests as two pairs, each planned for ceil(N / 2) as
// above, the same combinations, and 17 refused;
// every plan holds the split flash's partials at its depth (check_split_planned);
// and the pool beats replica's: at N = 4 (MTP, bf16 KV, l0, auto) the tp pool holds more positions than two one-card
// pools of the same request count would at the cards' whole KV share (each card holds half of every position).
#include <array>
#include <cstdio>
#include <stdexcept>
#include <string>

#include "check.h"
#include "fp32_operands_env.h"
#include "contract_death.h"
#include "cli/pipeline_args.h"
#include "common/json.h"
#include "model/dflash.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/prefill_backend.h"
#include "runtime/tp_plan.h"

namespace {
constexpr std::array<size_t, 2> kWeights{size_t(10.56e9), size_t(10.56e9)}, kDevice{size_t(32.53e9), size_t(32.53e9)};
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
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
}  // namespace

int main() {
  fp32_operands_from_env();   // the *_fp32_operands twin: the fp32 forms' plans
  const model::ModelDesc& card = model::tp_card_desc(model::qwen38(), model::TpCrossing::Folded);
  const model::TpCrossing c = model::TpCrossing::Folded;
  // the halves as int8 rows and scales, a chunk cap's: in the place of its fp32 rows (this card's) and of its bf16
  // landing rows (the peer's); their fp32 sum in the prompt pass's partials
  for (const uint32_t cap : {64u, 1024u, 2048u, 4096u}) {
    const size_t i8 = size_t(cap) * card.hidden + size_t(cap) * (card.hidden / runtime::prefill::kTpI8Group) * 4;
    const runtime::TpPfDeviceSizes z = runtime::tp_pf_device_sizes(card, cap, false);
    CHECK(z.own / runtime::kTpPrefillChunks >= i8);
    CHECK(z.land / (runtime::kTpPrefillChunks * runtime::kTpPrefillLandSlots) >= i8);
  }
  // a pool whose K tensor is past the 2D copies' reach (bf16: from 262,144 positions a card on) plans the memory a
  // restore's rows pass through there
  {
    const auto far = [&](uint32_t positions) {
      const size_t k = runtime::PersistentDims::sizes(positions, card, runtime::KvCache::Bf16).kv_k;
      return runtime::tp_card_sizes(card, runtime::tp::layout(card, c), true, false, 0, 0, k).far_rows;
    };
    CHECK_EQ(far(262144), size_t(0));
    CHECK_EQ(far(262144 + runtime::kKvPage), runtime::kFarRowsBytes);
    const auto fixed = [&](uint32_t positions) {
      return runtime::tp_card_plan(card, c, positions, 0, runtime::KvCache::Bf16).decode_state;
    };
    CHECK(fixed(262144 + runtime::kKvPage) >= fixed(262144) + runtime::kFarRowsBytes);
  }
  static constexpr char kDFlash2Config[] = {
#embed "../model/dflash/qwen38_dflash2_config.json" suffix(, 0)
  };
  static constexpr char kDSpineConfig[] = {
#embed "../model/qwen38_dspine/config.json" suffix(, 0)
  };
  const auto read_half = [](const char* config) {
    return model::dflash_tp_card_desc(model::dflash_desc_from_config(common::json::parse(config)));
  };
  const model::DFlashDesc dd = read_half(kDFlash2Config);
  const model::DFlashDesc ds = read_half(kDSpineConfig);
  const runtime::DrafterPlan dflash =
      runtime::dflash::drafter_plan(dd, card.hidden, card.lm_int8.shape.N, loader::DraftFormat::Int8, true);
  const runtime::DrafterPlan dspine =
      runtime::dflash::drafter_plan(ds, card.hidden, card.lm_int8.shape.N, loader::DraftFormat::Int4G64, true);
  CHECK(dspine.wide_block && !dflash.wide_block);
  int combos = 0;
  const size_t state = runtime::PersistentDims::sizes(0, card).gdn_state;   // one GDN state of a card
  const auto name = [](int proposer) {
    return proposer == 0 ? "-" : proposer == 1 ? "MTP" : proposer == 2 ? "DFlash" : "DSpine";
  };
  // One tp pair's plan for n requests: the same on every pair of four cards (each pair its own two cards). `show`:
  // print the gains (the two-card walk; four cards' pairs repeat its plans).
  const auto plan_pair = [&](runtime::PrefillBackend backend, runtime::KvCache kv, int proposer, uint32_t limit,
                             uint32_t n, bool show) {
    const bool mtp = proposer == 1;
    const runtime::DrafterPlan drafter = proposer == 2 ? dflash : proposer == 3 ? dspine : runtime::DrafterPlan{};
    runtime::PrefillPath path;
    path.backend = backend;
    ++combos;
    if (n == 1) {   // one sequence: tp_card_plan's; the pool planner's caller bug
      CHECK(dies([&] { runtime::tp_plan_pool(card, c, {1, 16, 32768}, kWeights[0], kv, path, mtp, drafter); }));
      const uint32_t L2 =
          runtime::tp_max_len_that_fits(card, c, kWeights, kDevice, kReserve, limit, kv, path, mtp, drafter);
      CHECK(L2 >= std::min(runtime::kMinAutoMaxLen, limit));
      runtime::PrefillPath wide = path;
      wide.chunk_cap = runtime::PrefillScratchDims::kCMax;
      const uint32_t L4 =
          runtime::tp_max_len_that_fits(card, c, kWeights, kDevice, kReserve, limit, kv, wide, mtp, drafter);
      CHECK(L4 >= std::min(runtime::kMinAutoMaxLen, limit) && L4 <= L2);
      for (uint32_t r = 0; r < 2; ++r)
        CHECK(runtime::tp_card_plan(card, c, L4, kWeights[r], kv, wide, mtp, drafter).total() + kReserve <=
              kDevice[r]);
      check_split_planned(runtime::tp_card_plan(card, c, L4, kWeights[0], kv, wide, mtp, drafter), card, L4,
                          wide.chunk_cap, kv);
      // one sequence with a proposer holds no GDN slot (its lists keep the rows pending): --max-len auto's gain over
      // a card's 7 slots (a drafter) or 3 (MTP), planned as a larger reserve
      CHECK_EQ(runtime::tp_card_plan(card, c, L4, kWeights[0], kv, wide, mtp, drafter).drafter_slots, size_t(0));
      CHECK_EQ(runtime::MtpDims::tp_sizes(L4, card, model::qwen38(), kv).gdn_spec, size_t(0));
      if (proposer >= 1 && limit == 262144) {
        const size_t slots = (proposer == 1 ? 3 : 7) * state;
        const uint32_t old4 = runtime::tp_max_len_that_fits(card, c, kWeights, kDevice, kReserve + slots, limit, kv,
                                                            wide, mtp, drafter);
        const uint32_t old2 = runtime::tp_max_len_that_fits(card, c, kWeights, kDevice, kReserve + slots, limit, kv,
                                                            path, mtp, drafter);
        CHECK(L4 >= old4 && L2 >= old2);
        if (show)
          std::printf("tp one request %-7s %-4s %-7s %u slots freed (%.3f GB a card): auto at 4096 +%u, at 2048 +%u\n",
                      runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), name(proposer),
                      proposer == 1 ? 3u : 7u, slots / 1e9, L4 - old4, L2 - old2);
      }
      // the 16-row lists' landing: a block of 16 plans it at bf16 KV (its tap list), a block of 8 at both (its draft
      // trees' list, whose Control, tables and page table it plans too)
      if (proposer >= 2) {
        const runtime::tp::Layout L = runtime::tp::layout(card, c);
        const size_t landing = runtime::tp_card_sizes(card, L, true, false, 1, 1).total() -
                               runtime::tp_card_sizes(card, L, true, false, 0, 1).total();
        CHECK_EQ(landing, size_t(1971200));   // 32 rows in place of 8
        const size_t lists = runtime::SlotDims::sizes(card, 1, false, runtime::kv_pages(L4)).total();
        CHECK_EQ(lists, size_t(4 * 832 + 4 * 1024) + size_t(runtime::kv_pages(L4)) * 4);
        runtime::DrafterPlan other = drafter;
        other.wide_block = !drafter.wide_block;
        const size_t mine = runtime::tp_card_plan(card, c, L4, kWeights[0], kv, wide, mtp, drafter).total();
        const size_t its = runtime::tp_card_plan(card, c, L4, kWeights[0], kv, wide, mtp, other).total();
        const size_t block8 = proposer == 2 ? mine : its, block16 = proposer == 2 ? its : mine;
        CHECK_EQ(block8, block16 + lists + (kv == runtime::KvCache::Bf16 ? 0 : landing));
      }
      uint32_t cap = 0;
      if (L2 == limit) {
        cap = runtime::tp_chunk_cap_that_fits(card, c, limit, kWeights, kDevice, kReserve, kv, path, mtp,
                                              drafter);
        runtime::PrefillPath at = path;
        at.chunk_cap = cap;
        for (uint32_t r = 0; r < 2; ++r)
          CHECK(runtime::tp_card_plan(card, c, limit, kWeights[r], kv, at, mtp, drafter).total() + kReserve <=
                kDevice[r]);
        // the wide caps are the int8 pass's, and keep kWideSlabRoom free on both cards
        if (backend != runtime::PrefillBackend::L0Int8) CHECK(cap <= runtime::PrefillScratchDims::kCMax);
        if (cap > runtime::PrefillScratchDims::kCMax)
          for (uint32_t r = 0; r < 2; ++r)
            CHECK(runtime::tp_card_plan(card, c, limit, kWeights[r], kv, at, mtp, drafter).total() + kReserve +
                      runtime::kWideSlabRoom <= kDevice[r]);
      }
      if (limit == 262144 && show)
        std::printf("tp one request %-7s %-4s %-7s auto at 4096 %6u (at 2048 %6u); --max-len %u at chunk %u\n",
                    runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv),
                    name(proposer), L4, L2, limit, cap);
      return;
    }
    const runtime::PoolShape s =
        runtime::tp_pool_that_fits(card, c, n, kWeights, kDevice, kReserve, limit, kv, path, mtp, drafter);
    if (s.pages == 0) {
      std::fprintf(stderr, "no pool fits: %s %s proposer %d limit %u N %u\n",
                   runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), proposer, limit, n);
      CHECK(false);
    }
    CHECK(s.cap >= std::min(runtime::kMinAutoMaxLen, limit) && s.cap <= limit &&
          s.cap % runtime::kMaxLenQuantum == 0 && s.cap <= s.positions());
    for (uint32_t r = 0; r < 2; ++r)
      CHECK(runtime::tp_plan_pool(card, c, s, kWeights[r], kv, path, mtp, drafter).total() + kReserve <=
            kDevice[r]);
    check_split_planned(runtime::tp_plan_pool(card, c, s, kWeights[0], kv, path, mtp, drafter), card, s.cap,
                        path.chunk_cap, kv);   // at the per-request cap
    // several sequences: one GDN state a further sequence with a proposer too, SlotBuffers' (the lists keep the rows
    // pending); the pool's gain over slot 0's 7 and every further sequence's 8 (MTP: 3 and 4), planned as a larger
    // reserve
    CHECK_EQ(runtime::tp_plan_pool(card, c, s, kWeights[0], kv, path, mtp, drafter).drafter_slots, size_t(0));
    CHECK_EQ(runtime::MtpDims::tp_sizes(uint32_t(s.positions()), card, model::qwen38(), kv, n).gdn_spec, size_t(0));
    CHECK_EQ(runtime::SlotDims::sizes(card, n, false).states, size_t(n - 1) * state);
    if (proposer >= 1) {
      const size_t freed = size_t(proposer == 1 ? 3 : 7) * n * state;
      const runtime::PoolShape old = runtime::tp_pool_that_fits(card, c, n, kWeights, kDevice, kReserve + freed,
                                                                limit, kv, path, mtp, drafter);
      CHECK(s.pages >= old.pages && s.cap >= old.cap);
      if (show)
        std::printf("tp pool %-7s %-4s %-7s N %u limit %6u: %5.3f GB a card freed, %4u -> %4u pages (+%u positions), "
                    "a request up to %6u -> %6u%s\n",
                    runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), name(proposer), n, limit,
                    freed / 1e9, old.pages, s.pages, (s.pages - old.pages) * runtime::kKvPage, old.cap, s.cap,
                    old.pages >= n * runtime::kv_pages(old.cap) ? " (every request at the cap before: headroom)" : "");
    }
    // with the MTP head the 16- and 32-row lists' terms (their landing, pending rows, scratch) are planned
    CHECK(proposer == 0 || runtime::tp_plan_pool(card, c, s, kWeights[0], kv, path, mtp, drafter).slot_state >=
                               runtime::tp_wide_rows_bytes(card, c, n));
    const runtime::PoolShape more{n, s.pages + 1, std::min<uint32_t>((s.pages + 1) * runtime::kKvPage,
                                                                       limit / runtime::kMaxLenQuantum *
                                                                           runtime::kMaxLenQuantum)};
    CHECK(s.pages >= n * runtime::kv_pages(s.cap) ||
          runtime::tp_plan_pool(card, c, more, kWeights[0], kv, path, mtp, drafter).total() + kReserve >
              kDevice[0]);
  };
  for (const runtime::PrefillBackend backend : {runtime::PrefillBackend::L0, runtime::PrefillBackend::L0Int8})
    for (const runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
      for (const int proposer : {0, 1, 2, 3})   // none, MTP, DFlash 2, DSpine
        for (const uint32_t limit : {262144u, 32768u})
          for (uint32_t n = 1; n <= runtime::SlotDims::kMaxTpSeqs; ++n)
            plan_pair(backend, kv, proposer, limit, n, true);
  // Four cards, --parallel replica-tp (auto with several requests): N requests split over two pairs, each pair planned
  // for ceil(N / 2) as above (N = 1 keeps the second pair idle); the most are 2 x kMaxTpSeqs.
  for (const uint32_t total : {1u, 2u, 4u, 8u, 2 * runtime::SlotDims::kMaxTpSeqs}) {
    cli::PipelineArgs args;
    cli::parse_parallel("replica-tp", args);
    CHECK_EQ(cli::check_max_num_seqs(args, total, true), total);
    const uint32_t pairs = cli::pair_count(4), per_pair = cli::per_pair_requests(total, pairs);
    CHECK_EQ(pairs, 2u);
    CHECK(total == 1 ? per_pair == 1 : per_pair == (total + 1) / 2);
    for (const runtime::PrefillBackend backend : {runtime::PrefillBackend::L0, runtime::PrefillBackend::L0Int8})
      for (const runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
        for (const int proposer : {0, 1, 2, 3})
          for (const uint32_t limit : {262144u, 32768u}) plan_pair(backend, kv, proposer, limit, per_pair, false);
  }
  {
    cli::PipelineArgs args;
    cli::parse_parallel("replica-tp", args);
    bool refused = false;
    try {
      cli::check_max_num_seqs(args, 2 * runtime::SlotDims::kMaxTpSeqs + 1, true);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused);
  }

  // the pool's reach against replica's: a one-card engine holds the whole KV of its positions.
  {
    runtime::PrefillPath path;
    const runtime::PoolShape tp = runtime::tp_pool_that_fits(card, c, 4, kWeights, kDevice, kReserve, 262144,
                                                              runtime::KvCache::Bf16, path, true);
    const runtime::PoolShape one = runtime::pool_that_fits(model::qwen38(), 4, true, size_t(19.95e9), kDevice[0],
                                                           kReserve, 262144, path, runtime::KvCache::Bf16);
    std::printf("tp pool at N = 4 (MTP, bf16 KV): %u pages (%llu positions, a request up to %u); one card's: %u pages\n",
                tp.pages, static_cast<unsigned long long>(tp.positions()), tp.cap, one.pages);
    CHECK(tp.positions() > 2 * one.positions());
  }
  std::printf("tp_plan_test OK: %d combinations\n", combos);
  return 0;
}
