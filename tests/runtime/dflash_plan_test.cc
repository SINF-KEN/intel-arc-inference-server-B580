// host: the DFlash drafter's buffers through the planner (`--max-len auto` must count the
// drafter's weights, ring and taps - Global Constraints).
//
//   1. runtime::dflash::sizes for z-lab/Qwen3.8-27B-DFlash2 beside Qwen3.8: derived numbers - the
//      ring 5 layers x 2048 positions x 20 KB = 41,943,040 B (K and V), the taps 16 x 25,600 bf16 = 819,200 B - and
//      every other buffer from its stated layout.
//   2. drafter_plan: weights = loader::dflash_weight_bytes; the per-position term is the RoPE rows (128 fp32 = 512 B)
//      and fixed + per-position x L = sizes(L).total() at several L.
//   3. runtime::plan / max_len_that_fits: MemoryComponents::drafter = the drafter's bytes at the plan's length; the
//      memory line gains "drafter X GB," only with a drafter (byte-identical without); auto with the drafter is the
//      largest length whose plan + reserve fits, and never above auto without it.
//   4. rope_table == the host twin's (bitwise) at positions 0..300 and 131000..131071; the lists' launch formulas
//      (87 for DFlash 2, 66 for v1, 8 for the projection).
//   DSpine's block of 16 on one card: its sizes at 16 rows, its drafter term and --max-len auto at bf16 / int8 KV.
//   Every one-card combination with a drafter starts (l0 / l0-int8, bf16 / int8 KV, DFlash 2 / DSpine, 1..8 requests,
//   auto / 32768), one request planning a snapshot's staging in place of 7 GDN slots; auto's gain printed.
//   5. The KV page pool with the drafter (--spec dflash, MTP off) on the 32.53 GB card -
//      every further sequence's drafter session at the per-request cap instead of a short slot's 32768; printed
//      against the fixed slots at 2 .. 8 requests, bf16 and int8.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "common/json.h"
#include "kernels/dflash_ref.h"
#include "loader/dflash_layout.h"
#include "model/dflash.h"
#include "model/model_desc.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill_backend.h"

namespace {

constexpr char kDFlash2Config[] = {
#embed "../model/dflash/qwen38_dflash2_config.json" suffix(, 0)
};
constexpr char kDSpineConfig[] = {
#embed "../model/qwen38_dspine/config.json" suffix(, 0)
};

model::DFlashDesc read_desc(const char* config) {
  return model::dflash_desc_from_config(common::json::parse(config));
}

}  // namespace

int main() {
  const model::DFlashDesc d = read_desc(kDFlash2Config);
  namespace rd = runtime::dflash;
  const uint32_t V = 248320;

  // 1. the buffers
  const rd::DFlashSizes s = rd::sizes(d, 5120, V, 16384);
  CHECK_EQ(s.ring_k + s.ring_v, size_t(41943040));          // 5 x 2048 x (8 x 128 x 2 B) x 2
  CHECK_EQ(s.taps, size_t(819200));                          // 16 x 25600 x 2 B: a 16-row list of draft trees writes them
  CHECK_EQ(s.rope, size_t(16384 + 8) * 128 * 4);
  CHECK_EQ(s.resid, size_t(8) * 5120 * 4);
  CHECK_EQ(s.xa, size_t(8) * 17408 * 2);
  CHECK_EQ(s.gout, size_t(8) * 34816 * 4);
  CHECK_EQ(s.co, size_t(8) * 1280 * 4);
  CHECK_EQ(s.part, size_t(32) * 32 * 8 * 130 * 4);
  CHECK_EQ(s.kv, size_t(5) * 8 * 2048 * 4);
  CHECK_EQ(s.logits, size_t(7) * V * 4);
  CHECK_EQ(s.tpart, size_t(7) * 61 * 16 * 8);
  CHECK_EQ(s.hid, size_t(8) * 256 * 4);
  CHECK_EQ(s.out, size_t(3216 + 15 * 256 * 4 + 15 * 4));   // rows 8..15 too (a block of 16), the tree table, its rows' rms
  const auto s4 = rd::sizes(d, 5120, V, 16384, loader::DraftFormat::Int4G64);
  CHECK_EQ(s4.gout, 8 * s.gout);
  CHECK_EQ(s4.co, 16 * s.co);
  CHECK_EQ(s4.kv, 8 * s.kv);
  CHECK_EQ(s4.hid, 16 * s.hid);
  CHECK_EQ(s4.ring_k, s.ring_k);
  CHECK_EQ(s4.ring_v, s.ring_v);
  const auto hc = rd::sizes(d, 5120, V, 16384, loader::DraftFormat::Int8, true);
  CHECK_EQ(hc.tpart, 5 * s.tpart);                  // room for 80 candidates a row
  CHECK_EQ(hc.candidate, size_t(7) * 80 * 4);
  CHECK_EQ(hc.logits, s.logits);
  CHECK_EQ(hc.ring_k + hc.ring_v, s.ring_k + s.ring_v);
  const auto hp = rd::drafter_plan(d, 5120, V, loader::DraftFormat::Int8, true);
  CHECK_EQ(hp.weights, loader::dflash_weight_bytes(d, 5120, loader::DraftFormat::Int8).total() +
                          size_t(V / 16) * (5120 / 64) * 72 * 4);   // the 2-bit candidate head
  CHECK_EQ(hp.fixed + hp.per_position * 16384, hc.total());
  CHECK_EQ(rd::draft_launches(d, true), 89u);   // the rerank's two launches
  std::printf("buffers at max_len 16384: %zu B (ring %zu, taps %zu, rope %zu, logits %zu)\n",
              s.total(), s.ring_k + s.ring_v, s.taps, s.rope, s.logits);

  // 2. the planner's term
  for (loader::DraftFormat f : {loader::DraftFormat::Int8, loader::DraftFormat::Bf16, loader::DraftFormat::Int4G64}) {
    const runtime::DrafterPlan p = rd::drafter_plan(d, 5120, V, f);
    CHECK_EQ(p.weights, loader::dflash_weight_bytes(d, 5120, f).total());
    CHECK_EQ(p.per_position, size_t(512));
    for (uint32_t L : {4096u, 16384u, 131072u, 262144u})
      CHECK_EQ(p.fixed + p.per_position * L, rd::sizes(d, 5120, V, L, f).total());
    std::printf("drafter %s: weights %zu B + buffers %zu B + 512 B / position = %.3f GB at 131072\n",
                loader::draft_format_name(f), p.weights, p.fixed, p.bytes(131072) / 1e9);
  }

  // 3. the plan
  const model::ModelDesc& q = model::qwen38();
  const size_t model_bytes = size_t(17'000'000'000ull);   // a stand-in for the loaded target's bytes
  const runtime::DrafterPlan dr = rd::drafter_plan(d, 5120, V, loader::DraftFormat::Int8);
  const runtime::MemoryPlan off = runtime::plan(q, 32768, false, model_bytes);
  const runtime::MemoryPlan on =
      runtime::plan(q, 32768, false, model_bytes, {}, runtime::default_kv_cache(), dr);
  CHECK_EQ(off.drafter, size_t(0));
  CHECK_EQ(on.drafter, dr.bytes(32768));
  // and the engine's side - on Qwen3.8's pending rows no GDN slot, a snapshot's staging (the state, the conv ring and
  // the drafter's ring: 224,395,264 B for 7 slots' 1,056,964,608) in decode state - and, prefilling, the tap staging.
  CHECK_EQ(dr.n_taps, 5u);
  CHECK_EQ(dr.ring(32768), size_t(41943040));
  CHECK_EQ(on.drafter_slots, size_t(150994944) + size_t(48) * 32 * 10240 * 2 + dr.ring(32768));
  CHECK_EQ(on.drafter_slots, size_t(224395264));
  CHECK_EQ(on.drafter_taps, runtime::TapVerifyDims::prefill_taps_bytes(q, 5, runtime::PrefillScratchDims::kCDefault));
  // and one sequence's deferred GDN rows (Engine's gdn_pend: two parities at Qwen3.8's shapes), planned with
  // a drafter since the engine makes them with either proposer.
  CHECK_EQ(on.deep, size_t{103022592});
  // + the verify lists' head choice word (64 B, EngineSizes::head_gate)
  // + the draft trees' row lists of one sequence: 4 Controls of 832 B, 4 row tables of 1,024 B, 4 B a page of 2,048
  CHECK_EQ(on.slot_state, size_t(4 * 832 + 4 * 1024 + 16 * 4));
  CHECK_EQ(on.total(),
           off.total() + dr.bytes(32768) + on.drafter_slots + on.drafter_taps + on.deep + 64 + on.slot_state);
  const std::string loff = runtime::format_memory("x", off, 32'000'000'000ull),
                    lon = runtime::format_memory("x", on, 32'000'000'000ull);
  CHECK(loff.find("drafter") == std::string::npos && lon.find(" drafter ") != std::string::npos);
  std::printf("%s\n", lon.c_str());
  const size_t device = 32'000'000'000ull, reserve = 1'500'000'000ull;
  const uint32_t a_off = runtime::max_len_that_fits(q, false, model_bytes, device, reserve, 262144);
  const uint32_t a_on = runtime::max_len_that_fits(q, false, model_bytes, device, reserve, 262144, {},
                                                   runtime::default_kv_cache(), dr);
  CHECK(a_on <= a_off && a_on > 0);
  CHECK(runtime::plan(q, a_on, false, model_bytes, {}, runtime::default_kv_cache(), dr).total() + reserve <= device);
  if (a_on + runtime::kMaxLenQuantum <= 262144)
    CHECK(runtime::plan(q, a_on + runtime::kMaxLenQuantum, false, model_bytes, {}, runtime::default_kv_cache(), dr)
                  .total() + reserve > device);
  std::printf("max_len auto on 32 GB with a 17 GB target: %u without the drafter, %u with it (int8)\n", a_off, a_on);

  // the loaded target with its int8 head (memory_plan_test's derived weights), candidate64 head,
  // unchanged drafter and eight GDN slots. Only the target's KV and its prefill widening change form.
  {
    constexpr size_t target = 16'812'371'968ull, card = 32'530'000'000ull;
    const auto bf = runtime::plan(q, 32768, false, target, {}, runtime::KvCache::Bf16, hp);
    const auto i8 = runtime::plan(q, 32768, false, target, {}, runtime::KvCache::Int8, hp);
    CHECK_EQ(i8.drafter, bf.drafter);
    CHECK_EQ(i8.drafter_slots, bf.drafter_slots);
    CHECK_EQ(i8.drafter_taps, bf.drafter_taps);
    const auto persistent = runtime::PersistentDims::sizes(32768, q, runtime::KvCache::Int8);
    CHECK_EQ(i8.kv, persistent.kv_k + persistent.kv_v);   // each int8 allocation includes its scales
    CHECK(i8.kv < bf.kv);
    const uint32_t len = runtime::max_len_that_fits(q, false, target, card, reserve, 262144, {},
                                                  runtime::KvCache::Int8, hp);
    CHECK(len >= 200000);
    CHECK(runtime::plan(q, len, false, target, {}, runtime::KvCache::Int8, hp).total() + reserve <= card);
    CHECK(len == 262144 || runtime::plan(q, len + runtime::kMaxLenQuantum, false, target, {},
                                       runtime::KvCache::Int8, hp).total() + reserve > card);
    std::printf("DFlash int8 KV + candidate64 --max-len auto on 32.530 GB: %u (target %zu B, reserve %zu B)\n",
                len, target, reserve);
    // The packed int4 drafter (the default): 0.84 GB fewer drafter bytes, so as long or longer.
    const auto hp4 = rd::drafter_plan(d, 5120, V, loader::DraftFormat::Int4G64, true);
    for (runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8}) {
      const uint32_t l4 = runtime::max_len_that_fits(q, false, target, card, reserve, 262144, {}, kv, hp4),
                     l8 = runtime::max_len_that_fits(q, false, target, card, reserve, 262144, {}, kv, hp);
      CHECK(l4 >= l8);
      std::printf("DFlash %s KV --max-len auto on 32.530 GB: packed int4 drafter %u, int8 drafter %u\n",
                  kv == runtime::KvCache::Int8 ? "int8" : "bf16", l4, l8);
    }
  }

  // several sequences with the drafter (pool): every further sequence adds its drafter
  // session (ring, taps, control, readback) and its GDN state; --max-len auto at 2, 4 and 8 sequences.
  {
    constexpr size_t target = 16'812'371'968ull, card = 32'530'000'000ull;
    const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
    const auto hp4 = rd::drafter_plan(d, 5120, V, loader::DraftFormat::Int4G64, true);
    const rd::DFlashSizes s4 = rd::sizes(d, 5120, V, 4096, loader::DraftFormat::Int4G64, true);
    CHECK_EQ(hp4.session_per_position, size_t(0));   // no full-attention layer: a session does not grow
    CHECK_EQ(hp4.session(32768), s4.ring_k + s4.ring_v + s4.taps + s4.dctl + s4.out);
    CHECK_EQ(s4.ring_k + s4.ring_v, rd::ring_snapshot_bytes(d, 4096));
    for (runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8}) {
      const auto one = runtime::plan(q, 65536, false, target, {}, kv, hp4);
      const runtime::PoolShape ps{3, 64, 65536};   // 131072 positions, a request up to 65536
      const auto three = runtime::plan_pool(q, ps, false, target, {}, kv, hp4);
      // every sequence of several one GDN state, its committed rows pending (EngineSizes::gdn_pend).
      const size_t states = size_t(2) * runtime::PersistentDims::sizes(0, q).gdn_state;
      CHECK_EQ(three.slot_state, runtime::SlotDims::sizes(q, 3, false, runtime::pool_table_pages(ps)).total() +
                                     2 * hp4.session(65536) + hp4.rows);
      // the row tables (two of [32 + 8 x 4] u32) and the row lists' taps, once beside
      // several slots - the allocations DFlashBuffers::add_sessions makes, unplanned before; the taps
      // of 32 rows; the draft scratch grown from 8 to the batched pass's 32 rows.
      const rd::DFlashSizes w4 = rd::sizes(d, 5120, V, 4096, loader::DraftFormat::Int4G64, true, 32);
      CHECK_EQ(rd::seqs_rows(loader::DraftFormat::Int4G64, true), 32u);
      CHECK_EQ(rd::seqs_rows(loader::DraftFormat::Int8, false), 8u);
      CHECK_EQ(w4.taps, s4.taps);
      CHECK_EQ(w4.logits, s4.logits / 7 * 31);
      CHECK_EQ(hp4.rows, size_t{2} * (32 + 8 * 4) * 4 + s4.taps * 2 + (w4.total() - s4.total()));
      // past four sequences both tables at eight blocks ([64 + 8 x 8] u32)
      CHECK_EQ(hp4.rows_eight, size_t{2} * ((64 + 8 * 8) - (32 + 8 * 4)) * 4);
      // past eight (tp's 9 to 16 requests) the draft's table at sixteen blocks ([64 + 8 x 16] u32), the rows projection's
      // two at eight each, the taps of 64 rows; nothing else moves
      for (const uint32_t n : {8u, 9u, 16u}) {
        const rd::RowsSizes r = rd::rows_sizes(s4, n);
        CHECK_EQ(r.seqs, size_t(n > 8 ? 768 : 512));
        CHECK_EQ(r.proj_seqs, size_t(n > 8 ? 1024 : 512));
        CHECK_EQ(r.rows_taps, s4.taps * (n > 8 ? 4 : 2));   // 64 or 32 rows, a session's own taps 16
      }
      const runtime::PoolShape p8{8, 64, 65536};
      CHECK_EQ(runtime::plan_pool(q, p8, false, target, {}, kv, hp4).slot_state,
               runtime::SlotDims::sizes(q, 8, false, runtime::pool_table_pages(p8)).total() +
                   7 * hp4.session(65536) + hp4.rows + hp4.rows_eight);
      std::printf("the batched pass's scratch at 32 rows: %.1f MB more than the block's 8\n",
                  double(w4.total() - s4.total()) / 1e6);
      CHECK_EQ(runtime::SlotDims::sizes(q, 3, false, 0).states, states);
      CHECK_EQ(three.drafter, hp4.bytes(65536));   // the first sequence's drafter at the cap
      CHECK_EQ(three.drafter_slots, size_t(0));   // no verify slots beside several sequences
      CHECK_EQ(three.deep, runtime::EngineDims::sizes(q, kv, 3, false, true).gdn_pend);   // three sequences' rows
      CHECK_EQ(one.drafter_slots, runtime::PersistentDims::sizes(0, q).gdn_state +
                                      runtime::PersistentDims::sizes(0, q).conv_ring + hp4.ring(65536));   // staging
      for (uint32_t seqs : {2u, 4u, 8u}) {
        const runtime::PoolShape s0 = runtime::pool_that_fits(q, seqs, false, target, card, reserve, 262144, {}, kv, hp4);
        const runtime::PoolShape m0 = runtime::pool_that_fits(q, seqs, false, target, card, reserve, 262144, {}, kv);
        CHECK(s0.pages <= m0.pages);
        std::printf("DFlash --max-num-seqs %u --max-len auto on 32.530 GB, %s KV, packed int4 drafter: %u pages, one "
                    "request up to %u (without the drafter %u pages)\n", seqs,
                    kv == runtime::KvCache::Int8 ? "int8" : "bf16", s0.pages, s0.cap, m0.pages);
      }
    }
  }

  // DSpine (tencent/Qwen3.8-27B-DSpine-b16, its int4 export) on one card: the block of 16 - the ring 5 layers x 8192
  // slots, the taps and scratch at 16 rows, the readback's rows 8..15, the bridge's scratch - its drafter term (the
  // bridge's bf16 linears and the serial tables in the weights), and --max-len auto at bf16 and int8 KV.
  {
    const model::DFlashDesc ds = read_desc(kDSpineConfig);
    constexpr auto I4 = loader::DraftFormat::Int4G64;
    const rd::DFlashSizes z = rd::sizes(ds, 5120, V, 16384, I4, true, ds.block);
    CHECK_EQ(z.ring_k + z.ring_v, size_t(5) * 8192 * (8 * 128 * 2) * 2);   // 167,772,160
    CHECK_EQ(z.taps, size_t(16) * 25600 * 2);
    CHECK_EQ(z.rope, size_t(16384 + 16) * 128 * 4);
    CHECK_EQ(z.out, sizeof(rd::DFlashDraftOut));
    CHECK_EQ(z.logits, size_t(15) * V * 4);
    CHECK_EQ(z.ds_raw, size_t(16) * 5120 * 2);
    CHECK_EQ(z.ds_packed, size_t(16) * 1536 * 4);
    CHECK_EQ(z.ds_base, size_t(15) * 16 * 4);
    CHECK_EQ(z.ds_tree, size_t(3) * 48 * 128 * 128 * 4);   // the target's tree list's saved GDN states
    CHECK_EQ(rd::draft_launches(ds, true), size_t(101));
    CHECK_EQ(loader::dflash_weight_bytes(ds, 5120, I4).codebooks, size_t(3) * V * 512 * 2);   // TG and TSV
    const runtime::DrafterPlan p = rd::drafter_plan(ds, 5120, V, I4, true);
    CHECK_EQ(p.fixed + p.per_position * 16384, z.total());
    constexpr size_t target = 16'812'371'968ull, card = 32'530'000'000ull;
    const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
    for (runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8}) {
      const uint32_t len = runtime::max_len_that_fits(q, false, target, card, reserve, 262144, {}, kv, p);
      CHECK(len >= 65536);
      CHECK(runtime::plan(q, len, false, target, {}, kv, p).total() + reserve <= card);
      std::printf("DSpine %s KV --max-len auto on 32.530 GB: %u (drafter %.3f GB at it)\n",
                  kv == runtime::KvCache::Int8 ? "int8" : "bf16", len, p.bytes(len) / 1e9);
    }
  }

  // Every combination one card can be asked with a drafter - --prefill-backend l0 / l0-int8 x --kv-cache bf16 / int8
  // x DFlash 2 (its packed int4 export) / DSpine (its int4 export; a draft tree plans as its chain: the tree's saved
  // states are the drafter's own ds_tree) x 1..kMaxSeqs requests x --max-len auto (the trained 262144) / explicit
  // 32768 - on the 32.530 GB card: every one starts (one request at 2048-row chunks, the cap the CLI falls back to;
  // several a pool of at least one request). One request holds a snapshot's staging, not 7 GDN slots (its lists
  // keep the committed rows pending); --max-len auto's gain over the 7 slots is printed.
  {
    const model::DFlashDesc ds = read_desc(kDSpineConfig);
    constexpr size_t target = 16'812'371'968ull, card = 32'530'000'000ull;
    const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
    const runtime::DrafterPlan dflash2 = rd::drafter_plan(d, 5120, V, loader::DraftFormat::Int4G64, true);
    const runtime::DrafterPlan dspine = rd::drafter_plan(ds, 5120, V, loader::DraftFormat::Int4G64, true);
    const runtime::PersistentSizes ps = runtime::PersistentDims::sizes(0, q);
    int combos = 0;
    for (const runtime::PrefillBackend backend : {runtime::PrefillBackend::L0, runtime::PrefillBackend::L0Int8})
      for (const runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
        for (const bool spine : {false, true})
          for (const uint32_t limit : {262144u, 32768u})
            for (uint32_t n = 1; n <= runtime::SlotDims::kMaxSeqs; ++n) {
              const runtime::DrafterPlan& dr = spine ? dspine : dflash2;
              const char* name = spine ? "DSpine" : "DFlash 2";
              runtime::PrefillPath path{true, backend, runtime::PrefillScratchDims::kCDefault};
              ++combos;
              if (n > 1) {
                const runtime::PoolShape s = runtime::pool_that_fits(q, n, false, target, card, reserve, limit, path,
                                                                     kv, dr);
                if (s.pages == 0)
                  std::fprintf(stderr, "no pool fits: %s %s %s limit %u N %u\n", runtime::prefill_backend_name(backend),
                               runtime::kv_cache_name(kv), name, limit, n);
                CHECK(s.pages != 0);
                if (s.pages == 0) continue;
                const runtime::MemoryPlan pp = runtime::plan_pool(q, s, false, target, path, kv, dr);
                CHECK(pp.total() + reserve <= card);
                CHECK_EQ(pp.drafter_slots, size_t(0));   // every sequence of several one state, its rows pending
                continue;
              }
              const runtime::MemoryPlan at = runtime::plan(q, 65536, false, target, path, kv, dr);
              CHECK_EQ(at.drafter_slots, ps.gdn_state + ps.conv_ring + dr.ring(65536));
              const uint32_t L2 = runtime::max_len_that_fits(q, false, target, card, reserve, limit, path, kv, dr);
              if (L2 == 0)
                std::fprintf(stderr, "refused: %s %s %s limit %u\n", runtime::prefill_backend_name(backend),
                             runtime::kv_cache_name(kv), name, limit);
              CHECK(L2 >= std::min(runtime::kMinAutoMaxLen, limit));
              if (limit == 32768) CHECK_EQ(L2, 32768u);   // the explicit default fits
              if (limit != 262144) continue;
              // the 7 slots' plan: this one plus what they held beyond the staging (all sliding: the same at every
              // length), as a larger reserve
              const size_t freed = runtime::TapVerifyDims::gdn_spec_bytes(q) - at.drafter_slots;
              const uint32_t old2 =
                  runtime::max_len_that_fits(q, false, target, card, reserve + freed, limit, path, kv, dr);
              runtime::PrefillPath wide = path;
              wide.chunk_cap = runtime::PrefillScratchDims::kCMax;
              const uint32_t L4 = runtime::max_len_that_fits(q, false, target, card, reserve, limit, wide, kv, dr);
              const uint32_t old4 =
                  runtime::max_len_that_fits(q, false, target, card, reserve + freed, limit, wide, kv, dr);
              CHECK(L2 >= old2 && L4 >= old4);
              std::printf("one card %-7s %-4s %-8s --max-len auto at 4096 %6u (7 slots %6u, +%u), at 2048 %6u (7 slots "
                          "%6u, +%u); staging %.3f GB for 7 slots' %.3f GB\n",
                          runtime::prefill_backend_name(backend), runtime::kv_cache_name(kv), name, L4, old4,
                          L4 - old4, L2, old2, L2 - old2, at.drafter_slots / 1e9,
                          runtime::TapVerifyDims::gdn_spec_bytes(q) / 1e9);
            }
    std::printf("one card with a drafter: %d combinations start\n", combos);
  }

  // 4. the table and the launches
  const std::vector<float> t = rd::rope_table(1e7, 128, 131072);
  const std::vector<float> tw = dfref::rope_table(1e7, 128, 131072);
  CHECK(std::memcmp(t.data(), tw.data(), 301 * 128 * 4) == 0);
  CHECK(std::memcmp(t.data() + size_t(131000) * 128, tw.data() + size_t(131000) * 128, 72 * 128 * 4) == 0);
  CHECK_EQ(rd::draft_launches(d), size_t(87));
  CHECK_EQ(rd::project_launches(d), size_t(8));
  model::DFlashDesc v1 = d;
  v1.version = 1;
  CHECK_EQ(rd::draft_launches(v1), size_t(66));

  // 5. the draft's parameters (the only way the host sets K / T / seed): K 1..7; DFlash v1 drafts greedily only (its
  //    sampled q is a full-vocabulary softmax the 16-candidate readback cannot carry) - T != 0 refused by name.
  {
    runtime::dflash::DFlashCtl c{};
    rd::set_draft_params(c, d, 7, 0.8f, 0x0123456789ABCDEFull);
    CHECK(c.k == 7 && c.temperature == 0.8f && c.seed_lo == 0x89ABCDEFu && c.seed_hi == 0x01234567u);
    bool threw = false;
    try {
      rd::set_draft_params(c, d, 8, 0.0f, 0);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    threw = false;
    try {
      rd::set_draft_params(c, v1, 3, 0.7f, 1);
    } catch (const std::invalid_argument& e) {
      threw = std::string(e.what()).find("v1") != std::string::npos;
    }
    CHECK(threw);
    rd::set_draft_params(c, v1, 3, 0.0f, 1);   // greedy v1 is fine
    CHECK(c.k == 3 && c.temperature == 0.0f);
  }
  // 6. a snapshot carries the whole ring - sizes()' ring_k + ring_v at any max_len (every
  //    layer slides) - and the store's key names the drafter: its shapes, its format and its norm weights.
  for (uint32_t L : {4096u, 16384u, 131072u})
    CHECK_EQ(rd::ring_snapshot_bytes(d, L), rd::sizes(d, 5120, V, L).ring_k + rd::sizes(d, 5120, V, L).ring_v);
  CHECK_EQ(rd::ring_snapshot_bytes(d, 16384), size_t(41943040));
  {
    std::vector<float> norms(2 * 5120, 1.0f);
    const uint64_t k8 = rd::drafter_key(d, loader::DraftFormat::Int8, norms.data(), norms.size() * 4);
    const uint64_t k16 = rd::drafter_key(d, loader::DraftFormat::Bf16, norms.data(), norms.size() * 4);
    const uint64_t k4 = rd::drafter_key(d, loader::DraftFormat::Int4G64, norms.data(), norms.size() * 4);
    CHECK(k4 != 0 && k4 != k8 && k4 != k16);
    // the packed int4 drafter and int4 quantised at load never share a key
    const uint64_t k4p = rd::drafter_key(d, loader::DraftFormat::Int4G64, norms.data(), norms.size() * 4, true);
    CHECK(k4p != 0 && k4p != k4 && k4p != k8 && k4p != k16);
    norms[17] = 1.0078125f;   // one norm weight another checkpoint has
    const uint64_t k8b = rd::drafter_key(d, loader::DraftFormat::Int8, norms.data(), norms.size() * 4);
    model::DFlashDesc other = d;
    other.taps.back() = 60;
    const uint64_t kt = rd::drafter_key(other, loader::DraftFormat::Int8, norms.data(), norms.size() * 4);
    CHECK(k8 != 0 && k16 != 0 && k8b != 0 && kt != 0);
    CHECK(k8 != k16 && k8 != k8b && k8b != kt);
    CHECK_EQ(k8, rd::drafter_key(d, loader::DraftFormat::Int8, std::vector<float>(2 * 5120, 1.0f).data(),
                                 2 * 5120 * 4));
    std::printf("snapshot ring %zu B; the drafter's key moves with its format, a norm weight and a tap\n",
                rd::ring_snapshot_bytes(d, 16384));
  }
  // 5. The page pool with the drafter
  {
    const size_t w = size_t{16812371968};   // Qwen3.8 int8 weights, int8 lm_head (pool_plan_test's kQwenInt8Weights)
    const size_t device = 32530000000ull, reserve = size_t(runtime::kDefaultReserveGb * 1e9);
    const runtime::DrafterPlan dp = rd::drafter_plan(d, 5120, V, loader::DraftFormat::Int8);
    std::printf("drafter session: %zu B + %zu B a position\n", dp.session_fixed, dp.session_per_position);
    std::printf("| --max-num-seqs | KV | pool (DFlash, MTP off) | one request up to | sessions at the cap GB |\n");
    for (runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
      for (uint32_t seqs = 2; seqs <= runtime::SlotDims::kMaxSeqs; ++seqs) {
        const runtime::PoolShape ps = runtime::pool_that_fits(q, seqs, false, w, device, reserve, 262144, {}, kv, dp);
        CHECK(ps.pages != 0);
        const runtime::MemoryPlan pp = runtime::plan_pool(q, ps, false, w, {}, kv, dp);
        CHECK(pp.total() + reserve <= device);
        CHECK_EQ(pp.drafter, dp.bytes(ps.cap));   // the first sequence's drafter at the cap
        std::printf("| %u | %s | %u pages = %llu positions | %u | %.3f |\n", seqs, runtime::kv_cache_name(kv), ps.pages,
                    static_cast<unsigned long long>(ps.positions()), ps.cap, (seqs - 1) * dp.session(ps.cap) / 1e9);
      }
  }
  std::printf("dflash_plan_test: PASS\n");
  return 0;
}
