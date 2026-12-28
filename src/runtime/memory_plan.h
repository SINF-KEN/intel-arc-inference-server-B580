#pragma once
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <vector>
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill_backend.h"

// max_len auto: the device memory an engine will hold at a max_len,
// computed before a byte of it is allocated, and the largest max_len that fits.
//
// Pure host arithmetic over runtime/buffer_sizes.h - the functions the allocations
// themselves are sized by - plus the loaded weights' byte count, which only the
// loader knows. Nothing here reads a device; the device total and the weights come
// in as numbers, so tests/runtime/memory_plan_test.cc runs on any host and
// tests/runtime/memory_plan_box_test.cc asserts on the card that every planned
// component equals what the engine allocated.
namespace runtime {

// The five figures Engine::memory_line() prints, in its order. `model` is the
// loader's total (the RoPE table included); `kv` the main model's K and V caches;
// `decode_state` everything else the decode lists use (the rest of
// PersistentBuffers, DecodeScratch, and with MTP the head's buffers and the prefill
// hidden rows); `prefill_scratch` PrefillScratch, eager and lazy; `int8` the h8
// path's Int8State.
//
// `drafter` (DFlash's `--spec dflash`): a DFlash drafter's weights and buffers (DrafterPlan below). 0 when off.
struct MemoryComponents {
  size_t model = 0, kv = 0, decode_state = 0, prefill_scratch = 0, int8 = 0;
  size_t drafter = 0;
  size_t total() const { return model + kv + decode_state + prefill_scratch + int8 + drafter; }
};

// a DFlash drafter beside the model - its weights (loader::dflash_weight_bytes) and its buffers
// (runtime/dflash/dflash_sizes.h: the ring, the taps, the RoPE rows, the draft list's scratch), as
// runtime::dflash::drafter_plan builds it. The buffers' part that grows with max_len (the drafter's RoPE rows) is
// per_position; the rest does not move with max_len. All zero = no drafter.
struct DrafterPlan {
  size_t weights = 0, fixed = 0, per_position = 0;
  // the target layers the drafter taps (its target_layer_ids' count). With a drafter the plan also counts
  // the ENGINE's side of it (runtime/tap_drafter.h): EngineSizes::df_slots (in decode_state: Qwen3.8's one
  // sequence a snapshot's staging, elsewhere TapVerifyDims' 7 more GDN state slots for the verify lists at M <= 8)
  // and, when the engine prefills, the tap staging (in prefill_scratch, lazy).
  uint32_t n_taps = 0;
  // its ring (TapDrafter::ring_bytes, a snapshot's tail) inside `fixed` / `per_position`: the staging's last part.
  size_t ring_fixed = 0, ring_per_position = 0;
  // its window when every layer slides (0 otherwise): TpEngine's prefill stages the taps of the prompt's last
  // window, not of a chunk.
  uint32_t window = 0;
  // one sequence's session inside `fixed` / `per_position` - its context ring, tap buffer, control block
  // and readback (runtime/dflash/dflash_buffers.h); every further sequence slot holds its own.
  size_t session_fixed = 0, session_per_position = 0;
  // beside several sequence slots, the batched draft's row tables and the row lists' taps (once); past
  // kernels::dflash::kSeqs slots the tables at eight blocks add rows_eight, past kSeqsWide those at sixteen and the
  // second rows projection's rows_sixteen.
  size_t rows = 0, rows_eight = 0, rows_sixteen = 0;
  // a block of 16 (DSpine): one sequence's 16-row tap list at bf16 KV - on a tp card its 32-row landing
  bool wide_block = false;
  bool on() const { return weights != 0; }
  size_t bytes(uint32_t max_len) const { return weights + fixed + per_position * size_t(max_len); }
  size_t session(uint32_t len) const { return session_fixed + session_per_position * size_t(len); }
  size_t ring(uint32_t len) const { return ring_fixed + ring_per_position * size_t(len); }
};

// "<label>: model 18.116 GB, kv 8.590 GB, decode state 0.590 GB, prefill scratch
// 0.700 GB, int8 0.085 GB, total 28.081 GB of 32.530 GB" - memory_line()'s format
// (GB = 1e9 B), one formatter for the allocated line and the planned one.
std::string format_memory(const char* label, const MemoryComponents& c, size_t device_bytes);

// What a session's prefill allocates, which is a property of the backend and the
// attention path (PrefillScratch's lazy accessors, Engine::prepare_prefill):
//
//   l0 (default)        allowance for the slab ([intermediate][1024] bf16); fully fused short
//                       linears leave it unallocated until a later slab-backed call.
//   l0-int8             Int8State (xq, xs, w8, every int4 linear's column scales); the L0
//                       slab (short chunks, MTP's bf16 linears).
//   (the flash attention builds no pf_s / pf_p: those are the composed attention's, a test-only
//   reference, and no engine plans them)
//
// `prefill = false` is a decode-only engine (b70-decode without --prefill-length / --prefill):
// every prefill allocation is lazy, so it plans none of them.
//
// `chunk_cap`: the session's prefill chunk cap, 2048 or 4096 - every per-chunk
// buffer (PrefillScratch, Int8State's xq / xs, MTP's prefill hidden rows, a drafter's tap
// staging) has that many rows. 4096 costs ~0.70 GB more scratch on Qwen3.8 (~0.76 GB with
// MTP on l0-int8), which comes out of what auto can give the KV cache; the CLIs choose it
// by prefill_chunk_cap_that_fits (context first).
struct PrefillPath {
  bool prefill = true;
  PrefillBackend backend = PrefillBackend::L0;
  uint32_t chunk_cap = PrefillScratchDims::kCDefault;
};

struct MemoryPlan : MemoryComponents {
  uint32_t max_len = 0;
  bool mtp = false;
  KvCache kv_cache = KvCache::Bf16;   // the form `kv` (and the MTP head's KV) is in
  uint32_t chunk_cap = PrefillScratchDims::kCDefault;   // the prefill chunk cap planned
  // The finer split, each already counted in one of the five above.
  size_t rope = 0;           // in model: Qwen35::rope_table_bytes(max_len)
  size_t mtp_buffers = 0;    // in decode_state: MtpBuffers
  size_t mtp_hidden = 0;     // in decode_state: Engine::prefill's MTP hidden rows
  // In decode_state: deferred GDN rows and deep chain scratch (EngineSizes' gdn_pend, gdn_x, conv_x) - one
  // sequence with the MTP head or a drafter. 0 elsewhere.
  size_t deep = 0;
  size_t prefill_lazy = 0;   // in prefill_scratch: the lazy buffers `path` builds
  // a drafter: the engine's verify slots or, on the deferred build's shapes, its snapshot staging (in decode_state:
  // EngineSizes::df_slots) and the prefill's tap staging (in prefill_scratch, counted with prefill only). 0 without
  // a drafter.
  size_t drafter_slots = 0;
  size_t drafter_taps = 0;
  // several sequences sharing a KV page pool (plan_pool): its pages (max_len = pool_pages x kKvPage: the KV,
  // the RoPE table and the head's KV are at it), every sequence's reach (the per-request cap), and the further
  // sequences' state, inside decode_state - SlotDims (rings, control blocks, the page table, the GDN states without
  // MTP or on the pending rows) and with MTP their hh rows (off the pending rows their GDN states) in MtpBuffers.
  // One sequence (plan() itself): no slot_lens, and in slot_state only what its row lists read beside a drafter. The MTP head's snapshot staging (EngineSizes::snap_stage) is one for
  // every sequence, in decode_state.
  std::vector<uint32_t> slot_lens;
  size_t slot_state = 0;
  uint32_t pool_pages = 0;
};

// `kv` (`--kv-cache`): the KV cache's form - its term follows it (bf16: 64 KiB
// per position on Qwen3.8; int8: 32 KiB of rows + 256 B of fp16 scales), and so does the
// MTP head's own layer. The default is runtime::default_kv_cache(), what the engine
// allocates when nobody passes one, so a plan and an allocation in one process agree.
//
// `model_bytes`: everything loader::load() allocated EXCEPT the RoPE table -
// `report.total() - report.rope_bytes` - i.e. the weights, which do not depend on
// max_len. The MTP head's weights are in it when the model was loaded with the head
// (`mtp`); its buffers are planned here. `plan.model` adds the table back at
// `max_len`, so it equals memory_line()'s `model` once the table has that length.
// `drafter`: a DFlash drafter's bytes at this max_len go to MemoryComponents::drafter.
MemoryPlan plan(const model::ModelDesc& desc, uint32_t max_len, bool mtp, size_t model_bytes,
                const PrefillPath& path = {},
                KvCache kv = default_kv_cache(), const DrafterPlan& drafter = {});

// The max_len grid: the L0 prefill backends need max_len % 256 == 0 (
// prefill/attn.cc), which is also a whole number of decode attention blocks (64).
constexpr uint32_t kMaxLenQuantum = 256;
// Below this, auto gives up instead of serving a context nobody asked for.
constexpr uint32_t kMinAutoMaxLen = 4096;
// The device memory the plan leaves free: device memory the plan does not count - the driver's
// own allocations, the kernel modules and command lists (decode, MTP draft / verify,
// prefill), the int8 sign tables, Int8State's per-weight colmax temporaries, the
// prompt chunks' rotary positions with a vision tower (12 B a chunk row), the
// allocator's slack. An estimate.
constexpr double kDefaultReserveGb = 1.25;

// The largest multiple of kMaxLenQuantum, at most `cap` (the trained context),
// whose plan total + `reserve_bytes` <= `device_bytes`. 0 when not even
// min(kMinAutoMaxLen, cap) fits. Throws std::invalid_argument when `cap` is below
// one quantum.
uint32_t max_len_that_fits(const model::ModelDesc& desc, bool mtp, size_t model_bytes,
                           size_t device_bytes, size_t reserve_bytes, uint32_t cap,
                           const PrefillPath& path = {},
                           KvCache kv = default_kv_cache(), const DrafterPlan& drafter = {});

// Context first: the chunk cap a session at
// `max_len` runs - PrefillScratchDims::kCMax when the model allows it
// (check_prefill_chunk_cap) and the plan at max_len with that cap still fits with the
// reserve, else kCDefault; on the int8 prompt pass the 16384 and 8192 caps first, while kWideSlabRoom stays free for
// its resident slabs. `path.chunk_cap` is ignored (all are tried). Under
// --max-len auto, max_len is planned at kCDefault first, so 4096 comes only from memory that
// is there anyway: an explicit --max-len below the auto value, or a model / KV form whose
// auto value is the trained context with room to spare.
// What a wide chunk cap leaves free beside its plan (the int8 pass's resident slabs).
inline constexpr size_t kWideSlabRoom = 4'000'000'000;
uint32_t prefill_chunk_cap_that_fits(const model::ModelDesc& desc, bool mtp, size_t model_bytes,
                                     size_t device_bytes, size_t reserve_bytes, uint32_t max_len,
                                     const PrefillPath& path = {},
                                     KvCache kv = default_kv_cache(), const DrafterPlan& drafter = {});

// One line for the startup log: the plan's five components, the finer split where it
// is non-zero, the reserve and the device total.
std::string describe(const MemoryPlan& p, size_t device_bytes, size_t reserve_bytes);

// --- a KV page pool shared by the sequences of one card ---------------------------------------------------
//
// `seqs` sequences share `pages` KV pages of kKvPage positions; one request grows up to `cap` positions (a multiple
// of kMaxLenQuantum, at most the pool). Every sequence is alike: its fixed state, and a page table as long as the cap.
struct PoolShape {
  uint32_t seqs = 0, pages = 0, cap = 0;
  uint64_t positions() const { return uint64_t(pages) * kKvPage; }
};
// The page table's entries: kv_pages(cap) a sequence.
uint32_t pool_table_pages(const PoolShape& s);
// plan() at the pool's positions (the main cache's and the head's KV, the RoPE table: the engine's max_len), with what
// one request reaches at the cap - int8 prefill's widening scratch, slot 0's drafter and every further sequence's
// drafter session -
// plus the further sequences' state (MemoryPlan::slot_state), the page table at pool_table_pages. With a drafter (MTP
// off), plan() counts slot 0's drafter and the tap staging; every further sequence adds its drafter session
// (DrafterPlan::session) and its GDN state, its committed rows pending. 2..SlotDims::kMaxSeqs sequences (one is
// plan()) and a cap on the grid within the pool: the CLI bounds --max-num-seqs and pool_that_fits makes the shape.
MemoryPlan plan_pool(const model::ModelDesc& desc, const PoolShape& s, bool mtp, size_t model_bytes,
                     const PrefillPath& path = {}, KvCache kv = default_kv_cache(), const DrafterPlan& drafter = {})
  pre(s.seqs >= 2 && s.seqs <= SlotDims::kMaxSeqs)
  pre(s.cap != 0 && s.cap % kMaxLenQuantum == 0 && uint64_t(s.cap) <= s.positions());
// The largest pool whose plan_pool total + `reserve_bytes` <= `device_bytes`: the most pages - no more than `seqs`
// requests at the cap can use - with the cap min(pages x kKvPage, `limit` on the quantum grid). `limit` is the trained
// context under --max-len auto, or the explicit --max-len. pages 0 when not even a pool of
// kv_pages(min(kMinAutoMaxLen, limit)) fits. Throws std::invalid_argument when `limit` is below one quantum.
PoolShape pool_that_fits(const model::ModelDesc& desc, uint32_t seqs, bool mtp, size_t model_bytes, size_t device_bytes,
                         size_t reserve_bytes, uint32_t limit, const PrefillPath& path = {},
                         KvCache kv = default_kv_cache(), const DrafterPlan& drafter = {});

// The capacities of two cards to plan against when card 0 also runs the vision tower (--vision): its weights and
// scratch, `vision_bytes`, come off card 0 (the embedding's) before anything else is placed, and the KV, the prompt
// scratch and (Qwen3.8-Flash-Next, Qwen4-35B-A3B) the expert cache share what is left. Qwen3.8-27B's tp plan and the
// qwen4exp planner (wherever it takes device_bytes: every pass, KV form and mode) take it. Only card 0 runs the tower;
// the qwen4exp models' replica copy and further tp pairs load the plan made with it, so they leave the same bytes free.
inline std::array<size_t, 2> less_vision(std::array<size_t, 2> device_bytes, size_t vision_bytes) {
  device_bytes[0] -= std::min(device_bytes[0], vision_bytes);
  return device_bytes;
}

}  // namespace runtime
