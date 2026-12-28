#include "runtime/tp_plan.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "kernels/dflash_dims.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/tp_kernels.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill_chunks.h"
#include "runtime/tp_protocol.h"

namespace runtime {

std::vector<std::array<uint32_t, 2>> tp_prefill_chunks(uint32_t pos, size_t n, uint32_t chunk, uint32_t block,
                                                       uint32_t tail, bool grid) {
  std::vector<std::array<uint32_t, 2>> out;
  size_t off = 0;
  while (off < n) {
    // A pair takes up to two chunks' rows; split evenly on the 64-grid so both halves of the wavefront have work,
    // A never shorter than B. Never past the next snapshot point (prefill_snapshot_point at
    // the pair's stride).
    const uint32_t p = pos + uint32_t(off);
    size_t r = std::min<size_t>(n - off, size_t(kTpPrefillChunks) * chunk);
    if (block != 0)   // Qwen3.8's pass: block ends, the grid point only with `grid` (runtime/prefill_chunks.h)
      r = std::min<uint64_t>(r, prefill_snapshot_point(p, uint64_t(pos) + n,
                                                       prefill_hook_stride(kTpPrefillChunks * chunk, block, true),
                                                       block, tail, grid) - p);
    uint32_t a = uint32_t(r);
    if (r > 64) a = uint32_t(std::min<size_t>(chunk, (r / 2 + 63) / 64 * 64));
    out.push_back({pos + uint32_t(off), a});
    if (r > a) out.push_back({pos + uint32_t(off) + a, uint32_t(r - a)});
    off += r;
  }
  return out;
}

TpPfDeviceSizes tp_pf_device_sizes(const model::ModelDesc& card, uint32_t chunk_cap, bool mtp, uint32_t n_taps,
                                   uint32_t window) {
  TpPfDeviceSizes s;
  const size_t row = size_t(chunk_cap) * card.hidden;
  s.resid_b = row * 2;                                                  // chunk B's residual, bf16
  s.own = size_t(kTpPrefillChunks) * row * 4;                           // the chunks' own halves, fp32
  s.own_b = size_t(kTpPrefillChunks) * row * 2;                         // the same rounded to bf16: what crosses
  s.land = size_t(kTpPrefillChunks) * kTpPrefillLandSlots * row * 2;    // their landing slots, bf16
  s.head_rows = size_t(kMaxPassRuns) * card.hidden * 2;   // counted by plan() (EnginePrefillSizes::head_rows)
  if (mtp) {
    // a pass's parts each start a region with its own h_{pos-1} (prefill_runs)
    s.hid = (size_t(chunk_cap) + kMaxPassParts) * card.hidden * 2;
    s.hslab = size_t(2) * card.hidden * kernels::kPfSlabWidth * 2;      // fc's K: [2 x hidden][1024]
  }
  // the window's rows, those behind a snapshot point near the call's end, and 255 more: a wide projection
  // (TpTapDrafter::project_wide) reads its rows padded to 256 (a window, not a chunk cap: DSpine's is 8192)
  if (n_taps) s.df_taps = (size_t(window) + kRestoreGrid + kGridMargin + 255) * n_taps * card.hidden * 2;
  return s;
}

size_t tp_prefill_extra_bytes(const model::ModelDesc& card, uint32_t chunk_cap) {
  const TpPfDeviceSizes s = tp_pf_device_sizes(card, chunk_cap, false);
  return s.resid_b + s.own + s.own_b + s.land;
}

TpCardSizes tp_card_sizes(const model::ModelDesc& card, const tp::Layout& L, bool folded, bool tap,
                          uint32_t wide_seqs, uint32_t pend_seqs, size_t kv_tensor) {
  TpCardSizes s;
  s.land = L.total_bytes();
  s.send_ctr = s.fold_ctr = L.counter_bytes();
  if (folded) s.send_ctr += size_t(L.fold_g) * 4;   // the folded tp_send tail's arrival counters
  s.state = tp::kStateWords * 4;
  if (folded) s.own = size_t(tp::kMRows) * card.hidden * 4;
  if (tap) s.tap = size_t(card.layers) * card.hidden * 2;
  if (wide_seqs) {
    tp::Layout W = L;
    W.mrows = kernels::kTpWideMRows;
    s.land_w = W.total_bytes();
    s.send_ctr_w = s.fold_ctr_w = W.counter_bytes();
    s.own = size_t(W.mrows) * card.hidden * 4;
  }
  s.gdn_pend = size_t(pend_seqs) * 2 * kernels::gdn_pend_parity_bytes(card.gdn_layers, card.gdn_k_heads, card.gdn_v_heads);
  if (kv_tensor > kCopyRowsReach) s.far_rows = kFarRowsBytes;
  return s;
}

size_t tp_wide_rows_bytes(const model::ModelDesc& card, model::TpCrossing c, uint32_t seqs) {
  const tp::Layout L = tp::layout(card, c);
  const bool folded = c == model::TpCrossing::Folded;
  return tp_card_sizes(card, L, folded, false, seqs, seqs).total() -
         tp_card_sizes(card, L, folded, false, 0, 1).total() +
         DecodeScratchDims::sizes(0, card, DecodeScratchDims::kDeepM).total() -
         DecodeScratchDims::sizes(0, card, DecodeScratchDims::kWideM).total();
}

size_t tp_crossing_bytes(const model::ModelDesc& card, model::TpCrossing c) {
  return tp_card_sizes(card, tp::layout(card, c), c == model::TpCrossing::Folded, false).total();
}

size_t tp_prefill_mtp_bytes(const model::ModelDesc& card, uint32_t chunk_cap) {
  const TpPfDeviceSizes s = tp_pf_device_sizes(card, chunk_cap, true);
  return s.hid + s.hslab;
}

MemoryPlan tp_card_plan(const model::ModelDesc& card, model::TpCrossing c, uint32_t max_len, size_t model_bytes,
                        KvCache kv, const PrefillPath& path, bool mtp, const DrafterPlan& drafter) {
  MemoryPlan p = plan(card, max_len, /*mtp=*/false, model_bytes, path, kv, drafter);
  p.decode_state += tp_crossing_bytes(card, c);
  p.decode_state += tp_card_sizes(card, tp::layout(card, c), c == model::TpCrossing::Folded, false, 0, 0,
                                  PersistentDims::sizes(max_len, card, kv).kv_k).far_rows;
  // no GDN slot beside a drafter: the lists keep the rows pending and a snapshot copies from the cards straight to the
  // host (TpEngine::save_state)
  p.decode_state -= p.drafter_slots;
  p.drafter_slots = 0;
  // with a proposer the sequence's pending delta-net rows (its verify lists' DEFERRED build)
  if (mtp || drafter.on()) {
    const size_t pend =
        tp_card_sizes(card, tp::layout(card, c), c == model::TpCrossing::Folded, false, 0, 1).gdn_pend;
    p.deep += pend;
    p.decode_state += pend;
  }
  // a block of 16 on one sequence: its 16-row tap list's landing and counters laid out for 32 rows, the folded row's
  if (drafter.wide_block && kv == KvCache::Bf16) {
    const tp::Layout L = tp::layout(card, c);
    const bool folded = c == model::TpCrossing::Folded;
    p.decode_state += tp_card_sizes(card, L, folded, false, 1, 1).total() -
                      tp_card_sizes(card, L, folded, false, 0, 1).total();
  }
  // a block of 8 on one sequence: its row lists' Control and tables, and the landing of the 16-row list of draft trees
  if (drafter.on() && !drafter.wide_block) {
    const tp::Layout L = tp::layout(card, c);
    const bool folded = c == model::TpCrossing::Folded;
    p.slot_state = SlotDims::sizes(card, 1, false, kv_pages(max_len)).total() +
                   tp_card_sizes(card, L, folded, false, 1, 1).total() - tp_card_sizes(card, L, folded, false, 0, 1).total();
    p.decode_state += p.slot_state;
  }
  if (path.prefill) p.prefill_scratch += tp_prefill_extra_bytes(card, path.chunk_cap);
  // a drafter's tap staging is the prompt's last window here (TpPfCard::df_taps), not plan()'s chunk.
  if (path.prefill && drafter.on() && drafter.window) {
    const size_t taps = tp_pf_device_sizes(card, path.chunk_cap, false, drafter.n_taps,
                                           tp_staging_rows(drafter.window, 1, path.chunk_cap)).df_taps;
    p.prefill_scratch = p.prefill_scratch - p.drafter_taps + taps;
    p.drafter_taps = taps;
  }
  if (mtp) {
    p.mtp = true;
    p.mtp_buffers = MtpDims::tp_sizes(max_len, card, model::qwen38(), kv).total();
    p.mtp_hidden = path.prefill ? tp_prefill_mtp_bytes(card, path.chunk_cap) : 0;
    p.decode_state += p.mtp_buffers + p.mtp_hidden;
  }
  return p;
}

MemoryPlan tp_plan_pool(const model::ModelDesc& card, model::TpCrossing c, const PoolShape& s, size_t model_bytes,
                        KvCache kv, const PrefillPath& path, bool mtp, const DrafterPlan& drafter) {
  const uint32_t positions = static_cast<uint32_t>(s.positions());
  MemoryPlan p = tp_card_plan(card, c, positions, model_bytes, kv, path, mtp, drafter);
  // the drafter reaches one request's cap; the int8 prefill widens one sequence's rows (TpEngine sizes it at the cap)
  if (drafter.on()) p.drafter = drafter.bytes(s.cap);
  if (path.prefill && drafter.on() && drafter.window) {
    const size_t taps = tp_pf_device_sizes(card, path.chunk_cap, false, drafter.n_taps,
                                           tp_staging_rows(drafter.window, 2, path.chunk_cap)).df_taps;
    p.prefill_scratch = p.prefill_scratch - p.drafter_taps + taps;
    p.drafter_taps = taps;
  }
  if (path.prefill) {   // and the split flash's partials, one sequence's depth (the cap) too
    const PrefillScratchSizes all = PrefillScratchDims::sizes(positions, card, path.chunk_cap),
                              one = PrefillScratchDims::sizes(s.cap, card, path.chunk_cap);
    const size_t extra = (kv == KvCache::Int8 ? all.kv8_raw - one.kv8_raw : 0) + all.pf_split - one.pf_split;
    p.prefill_lazy -= extra;
    p.prefill_scratch -= extra;
  }
  // every further sequence's one GDN state with either proposer too (TpEngine's pool: the lists read state 0 alone)
  p.decode_state -= p.slot_state;   // one sequence's
  p.slot_state = SlotDims::sizes(card, s.seqs, false, pool_table_pages(s)).total();
  // the 16- and 32-row lists; beside a drafter its row tables, row taps and batched scratch too
  if (mtp || drafter.on()) p.slot_state += tp_wide_rows_bytes(card, c, s.seqs);
  if (drafter.on()) p.slot_state += drafter.rows;
  if (drafter.on() && s.seqs > kernels::dflash::kSeqs) p.slot_state += drafter.rows_eight;   // two groups' tables
  if (drafter.on() && s.seqs > kernels::dflash::kSeqsWide) p.slot_state += drafter.rows_sixteen;
  if (mtp) {   // every further sequence's hidden rows (may be negative: one sequence's 65 hh rows)
    const int64_t more = int64_t(MtpDims::tp_sizes(positions, card, model::qwen38(), kv, s.seqs).total()) -
                         int64_t(MtpDims::tp_sizes(positions, card, model::qwen38(), kv).total());
    p.slot_state = size_t(int64_t(p.slot_state) + more);
    p.mtp_buffers = size_t(int64_t(p.mtp_buffers) + more);
  }
  if (drafter.on()) p.slot_state += size_t(s.seqs - 1) * drafter.session(s.cap);   // every further sequence's session
  p.decode_state += p.slot_state;   // tp_card_plan counted MtpBuffers at one sequence
  p.slot_lens.assign(s.seqs, s.cap);
  p.pool_pages = s.pages;
  return p;
}

PoolShape tp_pool_that_fits(const model::ModelDesc& card, model::TpCrossing c, uint32_t seqs,
                            const std::array<size_t, 2>& model_bytes, const std::array<size_t, 2>& device_bytes,
                            size_t reserve_bytes, uint32_t limit, KvCache kv, const PrefillPath& path, bool mtp,
                            const DrafterPlan& drafter) {
  const uint32_t top = limit / kMaxLenQuantum * kMaxLenQuantum;
  if (top == 0)
    throw std::invalid_argument("tp_pool_that_fits: the cap " + std::to_string(limit) + " is below one " +
                                std::to_string(kMaxLenQuantum) + "-position quantum");
  const auto shape = [&](uint32_t pages) { return PoolShape{seqs, pages, std::min(pages * kKvPage, top)}; };
  const auto fits = [&](uint32_t pages) {
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      if (tp_plan_pool(card, c, shape(pages), model_bytes[r], kv, path, mtp, drafter).total() + reserve_bytes >
          device_bytes[r])
        return false;
    return true;
  };
  uint32_t lo = kv_pages(std::min(kMinAutoMaxLen, top)), hi = seqs * kv_pages(top);   // every term grows with pages
  if (!fits(lo)) return {seqs, 0, 0};
  while (lo < hi) {   // invariant: lo fits
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid))
      lo = mid;
    else
      hi = mid - 1;
  }
  return shape(lo);
}

uint32_t tp_max_len_that_fits(const model::ModelDesc& card, model::TpCrossing c,
                              const std::array<size_t, 2>& model_bytes, const std::array<size_t, 2>& device_bytes,
                              size_t reserve_bytes, uint32_t cap, KvCache kv, const PrefillPath& path, bool mtp,
                              const DrafterPlan& drafter) {
  // The crossings (and prefill buffers beside the one-card scratch plan() counts) do not grow with
  // max_len; head buffers do (its KV layer), so the search holds the whole card plan to each device.
  const auto fits = [&](uint32_t len) {
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      if (tp_card_plan(card, c, len, model_bytes[r], kv, path, mtp, drafter).total() + reserve_bytes > device_bytes[r])
        return false;
    return true;
  };
  if (!mtp) {
    uint32_t best = cap;
    const size_t fixed = tp_crossing_bytes(card, c) + (path.prefill ? tp_prefill_extra_bytes(card, path.chunk_cap) : 0);
    for (uint32_t r = 0; r < model::kTpSize; ++r) {
      if (device_bytes[r] < fixed) return 0;
      best = std::min(best, max_len_that_fits(card, false, model_bytes[r], device_bytes[r] - fixed, reserve_bytes,
                                              cap, path, kv, drafter));
    }
    return best;
  }
  // max_len_that_fits' search over the whole card plan: the largest multiple of kMaxLenQuantum at most `cap`, 0 when
  // not even min(kMinAutoMaxLen, cap) fits (every term is non-decreasing in max_len).
  uint32_t lo = std::min(kMinAutoMaxLen, cap) / kMaxLenQuantum, hi = cap / kMaxLenQuantum;
  if (!fits(lo * kMaxLenQuantum)) return 0;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid * kMaxLenQuantum))
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo * kMaxLenQuantum;
}

uint32_t tp_chunk_cap_that_fits(const model::ModelDesc& card, model::TpCrossing c, uint32_t max_len,
                                const std::array<size_t, 2>& model_bytes, const std::array<size_t, 2>& device_bytes,
                                size_t reserve_bytes, KvCache kv, const PrefillPath& path, bool mtp,
                                const DrafterPlan& drafter) {
  PrefillPath wide = path;
  const auto holds = [&](uint32_t cap, size_t room) {
    wide.chunk_cap = cap;
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      if (tp_card_plan(card, c, max_len, model_bytes[r], kv, wide, mtp, drafter).total() + reserve_bytes + room >
          device_bytes[r])
        return false;
    return true;
  };
  // The int8 pass requantises its weights once a chunk, so its wider chunks are faster. One is taken while
  // kWideSlabRoom stays free on both cards; the bf16 pass keeps 4096.
  if (path.backend == PrefillBackend::L0Int8)
    for (const uint32_t cap : {PrefillScratchDims::kCHuge, PrefillScratchDims::kCLong})
      if (holds(cap, kWideSlabRoom)) return cap;
  return holds(PrefillScratchDims::kCMax, 0) ? PrefillScratchDims::kCMax : PrefillScratchDims::kCDefault;
}

}  // namespace runtime
