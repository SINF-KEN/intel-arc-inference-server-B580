#pragma once
// a tensor-parallel card's memory plan (`--parallel tp`) - runtime::plan over the card's descriptor
// (model::tp_card_desc: half the heads' KV and GDN state, the scratch at the card's shapes; the loaded weights are the
// card's, loader::load_tp's report) plus the crossing's buffers (runtime/tp_protocol.h: the landing buffer, the two
// counter arrays, the state words, the folded row) in decode_state. Host arithmetic only (tests/runtime/tp_plan_test.cc).
// with the MTP head (`mtp`) its buffers (MtpDims::tp_sizes - the head's KV layer at its own heads) and its
// prefill rows. With `path.prefill` the card's prefill too - the one-card scratch at the card's shapes
// (plan()'s PrefillPath term) and TpEngine's prefill buffers beside it (tp_prefill_extra_bytes); without it a
// decode-only engine, plan.
#include <array>
#include <vector>
#include <cstddef>
#include <cstdint>

#include "model/model_desc.h"
#include "runtime/memory_plan.h"
#include "runtime/tp_protocol.h"   // tp::Layout (header-only)

namespace runtime {

// the chunks a TP prefill has in flight (the wavefront's pair), and where it cuts a prompt of `n` ids from
// absolute position `pos`: {position, rows} per chunk, in order, every two a pair - a pair takes up to 2 x `chunk`
// rows and splits them on the 64-grid (the first chunk min(chunk, half rounded up to 64), never shorter than the
// second), so a 2048-id prompt is two 1024-row chunks whose crossings hide behind each other's compute. `chunk` a
// positive multiple of 64 (TpEngine::prefill refuses others first). Host arithmetic (tp_plan_test).
// `block` non-zero (a block hook is set) - a pair never crosses a snapshot point (runtime/prefill_chunks.h's
// prefill_snapshot_point) at the pair's stride: its rows (2 x chunk) rounded up to whole `block`s, 4096
// at the default 2048-row cap (rule (A): the blocks between are stored as KV by the hook's store call), and
// `block` over the prompt's last `tail` positions (runtime::prefill_chunk_rows' `tail`), where a pair is two half-block chunks and the hook
// fires at every block end. `n` is the call's whole rest of the prompt. `grid`: also never past the prompt's grid
// point (prefill_grid_point; Qwen3.8 where prefill::prefill_grid holds).
inline constexpr uint32_t kTpPrefillChunks = 2;
std::vector<std::array<uint32_t, 2>> tp_prefill_chunks(uint32_t pos, size_t n, uint32_t chunk, uint32_t block = 0,
                                                       uint32_t tail = 0, bool grid = false)
  pre(chunk != 0 && chunk % 64 == 0 && block % 64 == 0);
// The device bytes TpEngine's prefill holds on a card beside its PrefillScratch: the second chunk's residual, each
// chunk's own half of the row-parallel output and its two landing slots.
size_t tp_prefill_extra_bytes(const model::ModelDesc& card, uint32_t chunk_cap);
inline constexpr uint32_t kTpPrefillLandSlots = 2;   // a chunk's landing slots (the units' parity)
// TpEngine's prefill card's own allocations beside its PrefillScratch (TpPfCard, prefill/tp_prefill.cc), one
// of each name - in device memory: chunk B's residual rows, both chunks' own halves and landing slots (tp_prefill_extra_
// bytes), the MTP head's hidden rows and slab (tp_prefill_mtp_bytes), a drafter's tap rows of the prompt's last window;
// in host memory (outside the device plan): the pair's Controls and ids, the head's Controls. Every one is written for a
// chunk before it is read.
struct TpPfDeviceSizes {
  [[=gs::scratch]] size_t resid_b = 0;
  [[=gs::scratch]] size_t own = 0;
  [[=gs::scratch]] size_t own_b = 0;
  [[=gs::scratch]] size_t land = 0;
  [[=gs::scratch]] size_t hid = 0;
  [[=gs::scratch]] size_t hslab = 0;
  [[=gs::scratch]] size_t df_taps = 0;
  [[=gs::scratch]] size_t head_rows = 0;   // a pass's ending runs' normed head rows (prefill_runs, the MTP head)
  size_t total() const { return gs::bytes(*this); }
};
struct TpPfHostSizes {
  [[=gs::scratch]] size_t ctl = 0;
  [[=gs::scratch]] size_t ids = 0;
  [[=gs::scratch]] size_t hctl = 0;
};
static_assert(gs::sizes_problem<TpPfDeviceSizes, EngineSnap>().empty(), gs::sizes_problem<TpPfDeviceSizes, EngineSnap>());
static_assert(gs::sizes_problem<TpPfHostSizes, EngineSnap>().empty(), gs::sizes_problem<TpPfHostSizes, EngineSnap>());
// `n_taps` / `window` a drafter's taps and its window (0: none) - TpEngine stages the window's rows, not a chunk's.
TpPfDeviceSizes tp_pf_device_sizes(const model::ModelDesc& card, uint32_t chunk_cap, bool mtp, uint32_t n_taps = 0,
                                   uint32_t window = 0);
// The rows a call stages (tp_pf_device_sizes' `window`): one request's window, its calls end at their snapshot points;
// several requests' runs in one call (TpEngine::prefill_runs) both passes' rows.
constexpr uint32_t tp_staging_rows(uint32_t window, uint32_t seqs, uint32_t chunk_cap) {
  return seqs == 1 ? window : std::max(window, kTpPrefillChunks * chunk_cap);
}

// TpEngine::Card's own allocations beside its PersistentBuffers / DecodeScratch / MtpBuffers (one of each
// name, runtime/tp_engine_card.h): the crossing - the landing buffer (the other card's tp_send writes it), the two call
// counter arrays, the shared state words (a step's first failure), the folded row - and the debug tap; with the 16- and
// 32-row lists across requests (several sequences with the MTP
// head) their own landing laid out for 32 rows and its counters (`_w`) and the folded row at 32 rows; with a proposer
// every sequence's pending delta-net rows (two parities of the card's 48 layers at 8 / 24 heads, sequence q at q x
// two); with a KV tensor past kCopyRowsReach the memory its rows pass through to and from the host (`far_rows`).
struct TpCardSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]]
  size_t land = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]]
  size_t send_ctr = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]]
  size_t fold_ctr = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a step's first failure, read after its fence")]]
  size_t state = 0;
  [[=gs::scratch]] size_t own = 0;
  [[=gs::scratch]] size_t tap = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]]
  size_t land_w = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]]
  size_t send_ctr_w = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]]
  size_t fold_ctr_w = 0;
  [[=gs::state, =gs::KeptOnReset("read only after a commit set Control::gdn_pend, which reset clears"),
    =gs::NotSnapshotted("save_state replays them into the state first; load_state clears Control::gdn_pend")]]
  size_t gdn_pend = 0;
  [[=gs::scratch]] size_t far_rows = 0;
  size_t total() const { return gs::bytes(*this); }
};
// The driver's 2D copies read and write the right bytes only below 4 GiB into a device allocation: past it every row is
// wrong (tools/probe/probe_copy_region: at 4 and 5 GiB, none below).
inline constexpr size_t kCopyRowsReach = size_t(1) << 32;
inline constexpr size_t kFarRowsBytes = size_t(8) << 20;
static_assert(gs::sizes_problem<TpCardSizes, EngineSnap>().empty(), gs::sizes_problem<TpCardSizes, EngineSnap>());
// `wide_seqs` - the sequences of an engine with the 16- and 32-row lists (0: none); `pend_seqs` - the sequences whose
// pending delta-net rows it holds (with a proposer every sequence, 0: none); `kv_tensor` - the bytes of its K (or V).
TpCardSizes tp_card_sizes(const model::ModelDesc& card, const tp::Layout& L, bool folded, bool tap,
                          uint32_t wide_seqs = 0, uint32_t pend_seqs = 0, size_t kv_tensor = 0);
// What the 16- and 32-row lists add on a card beside tp_card_plan's - tp_card_sizes' `wide_seqs` terms, the further
// sequences' pending rows (tp_card_plan holds one sequence's) and the decode scratch at DecodeScratchDims::kDeepM rows
// (the MTP head's rows at 32: its 24 q heads are two cards' 12) for its kWideM.
size_t tp_wide_rows_bytes(const model::ModelDesc& card, model::TpCrossing c, uint32_t seqs);
// The crossing's device bytes on one card (TpCardSizes without the tap).
size_t tp_crossing_bytes(const model::ModelDesc& card, model::TpCrossing c);

// One card's plan at max_len; `model_bytes` the card's loaded weights without the RoPE table.
// `drafter` - a card's half of the DFlash drafter (runtime::dflash::drafter_plan at the half's shapes),
// with the prefill's tap staging at the card's shapes (runtime::plan's drafter term). No GDN slot with either proposer
// (the lists keep the rows pending).
MemoryPlan tp_card_plan(const model::ModelDesc& card, model::TpCrossing c, uint32_t max_len, size_t model_bytes,
                        KvCache kv = default_kv_cache(), const PrefillPath& path = PrefillPath{false},
                        bool mtp = false, const DrafterPlan& drafter = {});
// the prefill buffers a card adds with the MTP head beside tp_prefill_extra_bytes - its hidden rows
// ([cap + 1][hidden]) and its bf16 slab ([2 x hidden][1024]: fc's K).
size_t tp_prefill_mtp_bytes(const model::ModelDesc& card, uint32_t chunk_cap);

// `--max-len auto` under TP: the largest multiple of kMaxLenQuantum, at most `cap`, that fits BOTH cards (each card's
// plan + `reserve_bytes` <= its device). 0 when not even min(kMinAutoMaxLen, cap) fits.
uint32_t tp_max_len_that_fits(const model::ModelDesc& card, model::TpCrossing c,
                              const std::array<size_t, 2>& model_bytes, const std::array<size_t, 2>& device_bytes,
                              size_t reserve_bytes, uint32_t cap, KvCache kv = default_kv_cache(),
                              const PrefillPath& path = PrefillPath{false}, bool mtp = false,
                              const DrafterPlan& drafter = {});
// The prefill chunk a card for one request at an explicit max_len: on the int8 pass 16384 or 8192 rows when both
// cards' plans hold the scratch beside max_len with kWideSlabRoom to spare; else 4096 rows (PrefillScratchDims::kCMax)
// when both hold its scratch beside max_len, else 2048 (kCDefault); `path.chunk_cap` is not read. --max-len auto
// plans its context at 4096 instead (b70-serve's serve_tp), as one card's auto does.
uint32_t tp_chunk_cap_that_fits(const model::ModelDesc& card, model::TpCrossing c, uint32_t max_len,
                                const std::array<size_t, 2>& model_bytes, const std::array<size_t, 2>& device_bytes,
                                size_t reserve_bytes, KvCache kv, const PrefillPath& path, bool mtp,
                                const DrafterPlan& drafter = {});

// --- several requests on --parallel tp: one KV page pool split over both cards (runtime::TpEngine's slots) -----
//
// tp_plan_pool: one card's plan for `s` - tp_card_plan at the pool's positions (the main cache's and the head's KV at
// the card's kv heads, the RoPE table: the engine's max_len), with the int8 prefill's widening scratch at one request's
// cap, and the further sequences' state (MemoryPlan::slot_state): SlotDims' rings, Controls and the page table at
// pool_table_pages and every further sequence's one GDN state (with a proposer too: the lists keep the rows pending), with
// a proposer the 16- and 32-row lists' terms (tp_wide_rows_bytes), with MTP every sequence's hidden rows
// (MtpDims::tp_sizes' `seqs`), with a drafter every further sequence's drafter session (DrafterPlan::session at the
// cap) and the batched draft's rows (DrafterPlan::rows, past four sequences rows_eight, past eight rows_sixteen too). The crossing's
// buffers and the prefill extras do not grow with the pool. 2..SlotDims::kMaxTpSeqs sequences and a cap on the grid
// within the pool, as plan_pool's.
MemoryPlan tp_plan_pool(const model::ModelDesc& card, model::TpCrossing c, const PoolShape& s, size_t model_bytes,
                        KvCache kv = default_kv_cache(), const PrefillPath& path = PrefillPath{false},
                        bool mtp = false, const DrafterPlan& drafter = {})
  pre(s.seqs >= 2 && s.seqs <= SlotDims::kMaxTpSeqs)
  pre(s.cap != 0 && s.cap % kMaxLenQuantum == 0 && uint64_t(s.cap) <= s.positions());
// The largest pool both cards hold (each card's tp_plan_pool + `reserve_bytes` <= its device): pool_that_fits' search
// (the cap min(pages x kKvPage, `limit` on the quantum grid), no more pages than `seqs` requests at the cap use).
// pages 0 when not even a pool of kv_pages(min(kMinAutoMaxLen, limit)) fits.
PoolShape tp_pool_that_fits(const model::ModelDesc& card, model::TpCrossing c, uint32_t seqs,
                            const std::array<size_t, 2>& model_bytes, const std::array<size_t, 2>& device_bytes,
                            size_t reserve_bytes, uint32_t limit, KvCache kv = default_kv_cache(),
                            const PrefillPath& path = PrefillPath{false}, bool mtp = false,
                            const DrafterPlan& drafter = {});

}  // namespace runtime
