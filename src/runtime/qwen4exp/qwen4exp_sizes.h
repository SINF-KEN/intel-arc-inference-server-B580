#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <functional>
#include <limits>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "common/enum_reflect.h"
#include "common/expert_cost.h"
#include "kernels/dflash_dims.h"      // kM
#include "loader/dflash_layout.h"     // DraftFormat
#include "loader/qwen4exp_ple_hash.h"   // Q4PleScale (header-only)
#include "model/dflash.h"             // DFlashDesc
#include "model/qwen4exp.h"
#include "runtime/buffer_sizes.h"     // kKvPage, kv_pages
#include "runtime/memory_plan.h"
#include "runtime/prefill_chunks.h"   // kRestoreGrid, kGridMargin
#include "runtime/tap_staging.h"
#include "runtime/gpu_state.h"

// Qwen3.8-Flash-Next's device memory as device-free arithmetic - the weights (the loader's
// one formula, loader/qwen4exp_layout.h) and the persistent state, the planner over them (`--layers auto`,
// `--max-len auto`). Host only (tests/runtime/qwen4exp_plan_test.cc). The decode scratch and the launch counts are
// here too, the prefill scratch behind a `prefill` flag, the MTP buffers (Kolibri's arrangement); a plan is the
// weights, the persistent state and the decode scratch.
//
// **Routed experts that do not all fit** (a long context, or int4 experts: 64.17 GB at g64 against ~62 GB usable on two
// B70s) go to pinned host memory, the expert-offload tier; `require_fits` refuses a plan by bytes, naming the parts.
// The development mode `--layers N` (the first N layers, then the final mixer and the head) is planned per
// card by `layers_that_fit`.
namespace runtime::tp {
struct Layout;   // runtime/tp_protocol.h
}  // namespace runtime::tp

namespace runtime::qwen4exp {
namespace gs = runtime::gpu_state;

// snapshot runs' tensors (the snapshot section below): each is claimed by exactly one sizes member's
// gpu_state::Snapshot annotation, which is how the engines find a run's allocation.
enum class SnapTensor : uint32_t {
  Kv [[=common::Name("kv")]],
  IdxKeys [[=common::Name("idx_keys")]],
  IdxTail [[=common::Name("idx_tail")]],
  GdnState [[=common::Name("gdn_state")]],
  ConvRing [[=common::Name("conv_ring")]],
  PleIds [[=common::Name("ple_ids")]],
  PleRing [[=common::Name("ple_ring")]],
  MtpKv [[=common::Name("mtp_kv")]],
  MtpIdxKeys [[=common::Name("mtp_idx_keys")]],
  MtpIdxTail [[=common::Name("mtp_idx_tail")]],
  MtpHidden [[=common::Name("mtp_hidden")]],
  KvScale [[=common::Name("kv_scale")]],
  MtpKvScale [[=common::Name("mtp_kv_scale")]]
};
using Snap = gs::Snapshot<SnapTensor>;

// One device's persistent state at max_len (zeroed by reset):
//   kv          bf16 [its QSA layers][max_len][2 kv heads][256], K and V    2048 B a position a layer
//               (d.kv8: the rotated int8 codes [its QSA layers][K | V][max_len][2][256], 1024 B)
//   kv_scale    d.kv8 only: fp16 [its QSA layers][K | V][max_len][2 kv heads], the codes' scales  8 B a position a
//               layer (kv8_scheme.h; one 64-byte line with a bf16 cache)
//   idx_keys    packed int4 [its QSA layers][max_len / 4][72 B]            the compressed indexer keys, 18 B a
//                                                                          position a layer
//   idx_tail    bf16 [its QSA layers][8][128]                              the raw keys of the open block, slot
//                                                                          p % 8 (8, not 4)
//   gdn_state   fp32 [its GDN layers][48][128][128]                        3,145,728 B a layer
//   conv_ring   bf16 [its GDN layers][16][10240]                           Qwen3.8's ring (gdn_step reads it)
//   ple         u32 [16] id ring + bf16 [16][10240] conv ring              with the PLE layer: slot
//                                                                          p % 16 (the history is 2 ids and 9
//                                                                          rows; 16-slot rings are q4_ple.cl's
//                                                                          addressing, planned [2] + [9])
// An empty group (no QSA / no GDN layer, no PLE layer) still allocates one 64-byte line.
inline constexpr uint32_t kConvRing = 32;   // = PersistentDims::kConvRing (Qwen3.8's gdn_step ring)
inline constexpr uint32_t kIdxTail = 8;     // the open block's raw keys (kernels::qwen4exp::kTailSlots)
inline constexpr uint32_t kPleRing = 16;    // the PLE id and conv rings (kernels::qwen4exp::kPleRing)
// the members' annotations are the plan's groups, reset's zeroing and the snapshot's allocations
// (runtime/gpu_state.h); Qwen4ExpBuffers holds one allocation of each name.
struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset,
    =gs::NotSnapshotted("load_state writes pos, n_active and gdn_pend; the prefill after a restore the pending id")]]
  size_t control = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::Kv}]] size_t kv = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::KvScale}]] size_t kv_scale = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::IdxKeys}]] size_t idx_keys = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::IdxTail}]] size_t idx_tail = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::GdnState}]] size_t gdn_state = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::ConvRing}]] size_t conv_ring = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::PleIds}, =Snap{SnapTensor::PleRing}]] size_t ple = 0;
  size_t kv_total() const { return gs::bytes(*this, gs::Group::Kv); }
  size_t state() const { return gs::bytes(*this, gs::Group::State); }
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PersistentSizes, SnapTensor>().empty(), gs::sizes_problem<PersistentSizes, SnapTensor>());
PersistentSizes persistent_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len);
// The KV and compressed keys of one position over the descriptor's QSA layers: 12 x (2048 + 18) = 24,792 B (int8
// KV, d.kv8: 12 x (1024 + 8 + 18) = 12,600 B).
size_t kv_bytes_per_pos(const model::Qwen4ExpDesc& d);
// One position's K (or V) row over the kv heads - bf16 1024 B, int8 512 B - and its scales (int8: 4 B; bf16: 0).
size_t kv_row_bytes(const model::Qwen4ExpDesc& d);
size_t kv_scale_row_bytes(const model::Qwen4ExpDesc& d);
// A compressed key's slot in the indexer cache: the packed int4 key alone (nibbles, then two fp32 scales: 72 B).
size_t idx_key_slot_bytes(const model::Qwen4ExpDesc& d);
size_t gdn_state_bytes_per_layer(const model::Qwen4ExpDesc& d);   // 3,145,728
size_t conv_ring_bytes_per_layer(const model::Qwen4ExpDesc& d);   // 327,680
size_t ple_state_bytes(const model::Qwen4ExpDesc& d);             // 16 x 4 + 16 x 10240 x 2
// The PLE state's layout inside its allocation: the id ring at 0, the conv ring at ple_conv_off (64-aligned).
inline constexpr size_t kPleConvOff = 64;
// The host table (16 ranges of int8 rows + scales): 51.84 GB with bf16 scales (derived).
size_t host_ple_bytes(const model::Qwen4ExpDesc& d, loader::Q4PleScale s);

// --- the decode list ----------------------------------------------------------------------------
inline constexpr uint32_t kM = 1;   // decode builds M = 1 (verify adds M = 2..4)
// The QSA selection row (kernels::qwen4exp: kListMax / kListRow / kCountWord; a row's blocks alone, kListPacked: the
// tp prompt pass's crossing of it), the route row, the slices.
inline constexpr uint32_t kListMax = 2052, kListRow = 2064, kCountWord = 2052, kListPacked = 512;
inline constexpr uint32_t kRouteWords = 32, kAttnTgt = 32, kAttnPart = 258, kPleConsts = 35;
// One device's decode scratch, sized for kM rows and the whole descriptor (every device holds the whole set:
// the lists are per device and scratch is per list; the per-layer rows - routes, selections, diagnostics - are
// indexed by absolute layer / QSA index):
//   H, xn        bf16 [M][10240]        the 4-stream residual (materialised by the combines), the HC norm's output
//   x            bf16 [M][2560]         a block's input (up_mix's), the embedding row (embed_gather's)
//   partials     fp32 [max S x N][M]    the dense GEMVs' output (q||gate||k||v S2 x 13312 at most), the mixers'
//                                       split-K slices the next combine folds
//   down_f32     fp32 [M][336]          the HC down||inject GEMV (and the final mixer's 320)
//   inj          fp32 [M][4]            the pending inject weights (up_mix writes, the next combine reads)
//   ab, gdn_o    fp32 [M][128], fp32 [M][48][128]    a||b, gdn_step's output
//   idx_f32, idx_q   fp32 [M][640], fp32 [M][4][128] the indexer GEMV, the roped query heads
//   scores       fp32 [M][max_len / 4]  a row's block scores (the term that scales: 1 MiB at 262144), then u32
//                [M][kSelCandRow]      the deep select's candidates (q4_qsa_cand, 65.7 KB a row)
//   list         u32 [qsa layers][M][kListRow]  every QSA layer's selection (positions, count) - the gate S rows
//   diag         fp32 [qsa layers][M][2]        the 512th / 513th scores
//   attn_q, attn_gate  fp32 [M][24][256]  attn_prep's
//   attn_part    fp32 [24][kAttnTgt][M][258]  flash's slices
//   attn_out     bf16 [M][6144]         the mixer's output into out_proj / o_proj (GDN: prep_gated_head's)
//   logits_r     fp32 [M][528]          the router GEMV (+ the shared gate)
//   routes       u32 [layers][M][32]    every layer's route row (the routing diagnostic)
//   moe_h, y     bf16 [M][11][640] (a dense model: the MLP's h [M][I]), bf16 [M][2560]; with int3 experts moe_h
//                then holds x_rot bf16 [M][2560] (the routed slots' rotated gate||up input) at x_rot_offset
//   ple_e, ple_kv, ple_ids   bf16 [M][2560], fp32 [M][12800], u64 [M][16]   the PLE gather / projections / ids
//   ple_consts   u64 [35]               the hash constants (multipliers, sizes, offsets)
//   logits, argmax_part   fp32 [M][248320], fp32 [M][243][2]
struct ScratchSizes {
  [[=gs::scratch]] size_t H = 0;
  [[=gs::scratch]] size_t xn = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t down_f32 = 0;
  [[=gs::scratch]] size_t inj = 0;
  [[=gs::scratch]] size_t ab = 0;
  [[=gs::scratch]] size_t gdn_o = 0;
  [[=gs::scratch]] size_t idx_f32 = 0;
  [[=gs::scratch]] size_t idx_q = 0;
  [[=gs::scratch]] size_t scores = 0;
  [[=gs::scratch]] size_t list = 0;
  [[=gs::scratch]] size_t diag = 0;
  [[=gs::scratch]] size_t attn_q = 0;
  [[=gs::scratch]] size_t attn_gate = 0;
  [[=gs::scratch]] size_t attn_part = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t logits_r = 0;
  [[=gs::scratch]] size_t routes = 0;
  [[=gs::scratch]] size_t moe_h = 0;
  [[=gs::scratch]] size_t y = 0;
  [[=gs::scratch]] size_t ple_e = 0;
  [[=gs::scratch]] size_t ple_kv = 0;
  [[=gs::scratch]] size_t ple_ids = 0;
  [[=gs::constant]] size_t ple_consts = 0;   // the hash constants, written once at construction
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<ScratchSizes, SnapTensor>().empty(), gs::sizes_problem<ScratchSizes, SnapTensor>());
// x_rot's bytes into moe_h (int3 experts): after the [rows][11][moe_inter] SwiGLU rows of `card`'s width.
inline size_t x_rot_offset(const model::Qwen4ExpDesc& card, uint32_t rows) {
  return size_t(rows) * (card.top_k + 1) * card.moe_inter * 2;
}
// `rows`: kM (1) without the MTP head, kVerifyRows (4) with it - every M-strided term x rows.
ScratchSizes scratch_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kM);
size_t partials_floats(const model::Qwen4ExpDesc& d, uint32_t rows = kM);
inline size_t route_at(uint32_t layer) { return size_t(layer) * kM * kRouteWords * 4; }
inline size_t list_at(uint32_t qsa_index) { return size_t(qsa_index) * kM * kListRow * 4; }
// The residual tap (debug): bf16 [layers][M][10240] on every device (its layers' rows written), then each MoE layer's
// router GEMV output fp32 [layers][M][router_n] (before q4_route's bf16 rounding; at tap_router_at).
inline size_t tap_router_at(const model::Qwen4ExpDesc& d) { return size_t(d.layers) * kM * d.hc_n() * 2; }
inline size_t tap_dflash_at(const model::Qwen4ExpDesc& d) {
  return tap_router_at(d) + (d.dense() ? 0 : size_t(d.layers) * kM * d.router_n() * 4);
}
inline size_t tap_bytes(const model::Qwen4ExpDesc& d) {
  // Qwen4-35B-A3B's drafter reads the next layer's attention input.
  return tap_dflash_at(d) + (d.model_type == "qwen4_moe" ? model::kQwen4MoeDflashTaps.size() * d.hidden * 2 : 0);
}
// The injected selection (debug input): host USM [qsa layers][M][kListRow] u32 per device.
inline size_t injected_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.qsa_before(d.layers)) * kM * kListRow * 4; }

// The decode list's launches on one device, and their sum:
//   device 0     embed_gather
//   a GDN layer  15: combine_norm, hc down, up_mix, qkv||z GEMV, a||b, gdn_step, prep_gated_head _SIG, out_proj
//                GEMV, combine_norm, hc down, up_mix, router GEMV, q4_route, q4_moe_gate_up, q4_moe_down
//   a QSA layer  20: combine_norm, hc down, up_mix, q||gate||k||v GEMV, indexer GEMV, attn_prep,
//                q4_qsa_prep / _score / _cand / _select_cand, q4_qsa_attn + _reduce, o_proj GEMV, the
//                MLP side's 8 as a GDN layer's
//   the PLE layer +4: combine_norm _Y_NN (materialise H), q4_ple_gather, key||value GEMV, q4_ple_block
//   last device  the final mixer's combine_norm, its down GEMV, up_mix, lm_head, argmax x 2
// 791 at 48 layers on one card (1 + 36 x 15 + 12 x 20 + 4 + 6). `injected` (run with the reference's selections fed
// in): every QSA layer without q4_qsa_score / _cand / _select_cand, 3 fewer. A dense model: the MLP side's router, q4_route and the two MoE launches are
// gate||up, prep_silu_mul and down (3 for 4; the combines that materialise H fold down's slices, _S8_NN).
size_t device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, bool injected = false)
  pre(dev < p.devices);
size_t decode_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, bool injected = false);

// --- the prefill chunk ------------------------------------------------------------------------------
// One chunk of at most kPfC positions (= kernels::qwen4exp::kPfC, checked in qwen4exp_prefill.cc): every allocation
// Qwen4ExpPrefillScratch makes on a device, as device-free arithmetic.
// or of at most kPfCWide - the scratch's chunk rows (`rows` below: kPfC or kPfCWide) are the planner's choice
// (pf_chunk_choice), and every [kPfC] term below is [rows]. A 4096-row chunk reads each missed expert once a chunk, not
// twice, and its slab GEMMs run the N-fastest order (each activation block read once a slab, not once a wave).
inline constexpr uint32_t kPfC = 2048, kPfCWide = 4096;
inline constexpr uint32_t kPfCShort = 256;   // short-prompt row cutoff whose row-major scratch tails stay lent
// The widest scratch a planner may take (8192 or 16384 rows, kPfCMax): pf_wide_rows rounds an asked chunk past kPfC up to
// the scratch widths the kernels that bake M are built at (4096, 8192, 16384).
inline constexpr uint32_t kPfCMax = 16384;
inline uint32_t pf_wide_rows(uint32_t C) { return C <= kPfC ? kPfC : C <= kPfCWide ? kPfCWide : C <= 8192 ? 8192 : kPfCMax; }
// Every per-chunk input the host writes (the ids, the Controls, the injected rows) has kPfDepth slots, chunk j's at
// slot j % kPfDepth (qwen4exp_prefill_engine.cc).
inline constexpr uint32_t kPfDepth = 2;
// The host-memory experts read ahead (qwen4exp_prefill.h, Q4PfRing): each of its two device buffers holds one layer's
// misses whole - the blocks of every expert the tier left in host memory, the same count a layer (pf_ring_buffer) - so
// no staged chunk reads an expert in place. The planner takes both buffers from the expert cache with the tier
// (ExpertBudget::ring, apply_tier). Fixed 256 MiB buffers held 102 full experts' or 205 halves' misses: tp beside the
// DFlash drafter left card 1 223 halves a layer (278 MiB), and a cold 65,545-id prompt's routed GEMMs read the rest in
// place, 4.56 s against card 0's 2.50.
size_t pf_ring_buffer(const model::Qwen4ExpDesc& card, uint32_t resident);
// A lend fill's batch (Q4LendState): ~8 ms on the link, what a prompt arriving during a fill waits for at most.
inline constexpr size_t kLendBatchBytes = size_t(96) << 20;
// A chunk with fewer rows reads its missed experts in place: its rows route to only part of a layer's experts
// (512 x (1 - (1 - 10/512)^C): 57 % at 43 rows) where the ring copies the whole mirror.
// Under tp only a pair's two chunks use the ring (they share each copy), and only as pf_ring_staged says: a chunk alone
// reads in place at every length.
inline constexpr uint32_t kPfRingMinRows = 1280;
// a pair uses the ring when its two chunks' rows together reach kPfRingMinRows (a chunk alone: C1 = 0) - the copy is
// paid once for both.
inline bool pf_ring_staged(uint32_t C0, uint32_t C1) { return C0 + C1 >= kPfRingMinRows; }
inline constexpr uint32_t kPfTm = 32;                          // the grouped GEMM's tile rows (pf_moe_gemm TM)
inline constexpr uint32_t kPfSlab = 1024;                      // a whole slab of a dense linear
inline constexpr size_t kPfBatchBytes = size_t(512) << 20;     // one weight batch of bf16 expert blocks
inline constexpr uint32_t kPfDenseLast = 2050;                 // the last position with <= 2051 visible (dense flash)
// The dense linears' slab walk over N columns: slabs of kPfSlab and one tail of pad256(N - n0) (pf_int4_slab_dequant /
// kol_pf_bf16_slab zero-fill its padding); the output row pitch pad256(N).
inline uint32_t pf_pad256(uint32_t n) { return (n + 255) / 256 * 256; }
inline uint32_t pf_slabs(uint32_t N) { return (N + kPfSlab - 1) / kPfSlab; }
inline uint32_t pf_slab_width(uint32_t N, uint32_t n0) { return N - n0 >= kPfSlab ? kPfSlab : pf_pad256(N - n0); }
inline uint32_t pf_ld(uint32_t N) { return pf_pad256(N); }
// The rows of a chunk at `pos` with at most 2051 visible positions (p <= 2050): QSA is exactly causal attention there
// so rows [0, dense) run flash and rows [dense, C) the sparse flash over their own lists.
inline uint32_t pf_dense_rows(uint32_t pos, uint32_t C) {
  return pos > kPfDenseLast ? 0u : (C < kPfDenseLast + 1 - pos ? C : kPfDenseLast + 1 - pos);
}
// A chunk whose select is the deep one (q4_qsa_cand + q4_qsa_select_cand): a short chunk whose last row sees at
// least kSelDeep blocks.
bool pf_select_deep(uint32_t pos, uint32_t C);
// gdn_chunk_q4 (qwen4exp_prefill_gdn.h): its launches and the scratch bytes of one GDN chunk of C rows -
//   xb bf16 [C][10240], seed bf16 [3][10240], g / beta fp32 [C][48], A / A2 fp32 [C/64][48][64][64],
//   w / u bf16 [C][48][128], o fp32 [C][48][128]   (PrefillScratch's gdn_* fields at this family's - Qwen3.8's - shape)
inline constexpr size_t kGdnChunkLaunches = 10;
// conv + l2norm in one launch (pf_gdn_front) - 9; the intra-chunk stages in one (pf_gdn_intra) - 6.
size_t gdn_chunk_q4_launches();
// The prompt pass's GDN walk (qwen4exp_prefill.cc gdn_rows) calls gdn_chunk_q4 on at most this many rows at a time, each
// call its rows' qkv||z, a||b and y at its position, the scratch reused (bitwise in any call size). By the card's v
// heads: 48 (Flash-Next, one card) 256 rows; 32 (Qwen4-35B-A3B, one card) 512; 16 (Qwen4-35B-A3B, a tp card) 1024;
// 24 (Flash-Next, a tp card) one call.
uint32_t gdn_call_rows(uint32_t v_heads);
// gdn_rows' launches over C rows: gdn_chunk_q4_launches() a call
size_t gdn_rows_launches(uint32_t v_heads, uint32_t C);
inline constexpr uint32_t kGdnChunk = 64;   // the WY sub-chunk (PrefillScratchDims::kGdnChunk)
struct GdnScratchSizes {
  size_t xb = 0, seed = 0, g = 0, beta = 0, A = 0, A2 = 0, w = 0, u = 0, o = 0;
  size_t total() const { return xb + seed + g + beta + A + A2 + w + u + o; }
};
GdnScratchSizes gdn_scratch_sizes(uint32_t C);
// Right-sized GDN scratch for a device descriptor and chunk row cap: uses the descriptor's own head / conv counts,
// caps rows at gdn_call_rows(d.gdn_v_heads) (the maximum rows gdn_rows() passes to one gdn_chunk_q4() call), and
// omits the unused A matrix (pf_gdn_intra builds T and A2 directly).
GdnScratchSizes gdn_scratch_sizes(const model::Qwen4ExpDesc& d, uint32_t rows);
// The grouped GEMMs' padded tile count of a C-row chunk (q4_pf_moe.cl's header has the bound): 1200 at C = 2048.
uint32_t pf_tiles(const model::Qwen4ExpDesc& d, uint32_t C);
// The multi-work-group sort's work-item bound (MI = kernels::pf_moe::kItemM rows an item) -
// the fused GEMMs' grid; 856 at C = 2048.
uint32_t pf_items(const model::Qwen4ExpDesc& d, uint32_t C);
// pf_items padded to a multiple of the int8 down's WGM (its item pairs; see pf_items_padded's comment there)
uint32_t pf_items_padded(const model::Qwen4ExpDesc& d, uint32_t C);
// The expert weight batches: blocks of [K][N] bf16 (513 a layer: 512 routed + the shared) in kPfBatchBytes regions -
// gate||up 6,553,600 B a block, 81 a batch, 7 batches; down 3,276,800 B, 163, 4 (derived).
size_t pf_block_gu_bytes(const model::Qwen4ExpDesc& d);
size_t pf_block_dn_bytes(const model::Qwen4ExpDesc& d);
uint32_t pf_batch_blocks_gu(const model::Qwen4ExpDesc& d);
uint32_t pf_batch_blocks_dn(const model::Qwen4ExpDesc& d);
uint32_t pf_batches_gu(const model::Qwen4ExpDesc& d);
uint32_t pf_batches_dn(const model::Qwen4ExpDesc& d);
// Qwen4ExpPrefillScratch's allocations on one device (kPfC rows each; every device holds the whole set - the walk is
// per device, the per-layer rows are indexed by absolute layer / QSA index):
//   ids        u32  [max(kPfDepth, kTpPfChunks)][kPfC]  host memory: the chunks' ids (the embedding, the PLE gather and ring)
//   H, xn      bf16 [kPfC][10240]                the 4-stream residual (materialised by the combines), the HC norm
//   x          bf16 [kPfC][2560]                 a block's input (up_mix's), the embedding rows, the PLE's e rows;
//                                                under the fp32 operands its fp32 rows and int8 operands after (PfXRows)
//   down_f32   fp32 [kPfC][512]                  the HC down||inject GEMM (pitch pf_ld(336))
//   inj        fp32 [kPfC][4]                    the pending inject weights
//   partials   fp32 [kPfC][16384]                the slab GEMMs' output (qkv||z, q||gate||k||v, out / o, the PLE kv)
//   slab       bf16 [6144][1024]                 one slab of the widest K x 1024 (the HC down's 10240 x 512 fits)
//   idx_f32    fp32 [kPfC][768]                  the indexer GEMM (pitch pf_ld(idx_n): 768 at 4 heads, 1280 at 8)
//   idx_q      fp32 [kPfC][4][128]               the roped indexer queries
//   scores     fp32 [kPfC][max_len / 4]          every row's block scores - the term that scales (268 MB at 131072)
//   lists      u32  [qsa layers][kPfC][2064]     every QSA layer's selection rows of the LAST chunk (16.9 MB a layer)
//   diag       fp32 [qsa layers][kPfC][2]        their 512th / 513th scores
//   q16        bf16 [kPfC][24][256]              pf_attn_prep_q16's q
//   o          fp32 [24][kPfC][256]              the flash / sparse attention output (pf_o's layout)
//   attn_out   bf16 [kPfC][6144]                 the gated mixer output (GDN's gated head, QSA's pf_attn_gate)
//   ab         fp32 [kPfC][128]                  a||b
//   gdn        gdn_chunk_q4's scratch (qwen4exp_prefill_gdn.h)
//   logits     fp32 [kPfC][528]                  the router GEMV
//   routes     u32  [layers][kPfC][32]           every layer's route rows of the LAST chunk
//   hdr, tiles, row_tok, pair_row                the sort's header, tile table [tmax][2], row tokens [tmax x 32],
//                                                pair rows [kPfC][10]
//   xg         bf16 [tmax x 32][2560]            the gathered A, then the down GEMM's y (also the PLE gate's gated /
//                                                gn rows: 2 x [kPfC][10240] fit)
//   h          bf16 [tmax x 32][640]             the gate||up GEMM's SiLU output
//   y          bf16 [kPfC][2560]                 the MoE block's output (the next combine folds it)
//   w          bf16 one gate||up block           no chunk writes it (the experts and the shared expert are read in
//                                                place): lent memory (lend_regions), kept so the plan's bytes stay
//   cnt, items u32 [kPfC / 64][512], [items][4]  pf_moe_sort_mw's block counts and work items
//   ple_ids    u64  [kPfC][16]                   the PLE row ids of the chunk's rows
// Qwen4ExpPrefillScratch holds one allocation of each name; every one is written for a chunk before it is read.
struct PrefillSizes {
  [[=gs::scratch]] size_t ids = 0;
  [[=gs::scratch]] size_t H = 0;
  [[=gs::scratch]] size_t xn = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t down_f32 = 0;
  [[=gs::scratch]] size_t inj = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t slab = 0;
  [[=gs::scratch]] size_t idx_f32 = 0;
  [[=gs::scratch]] size_t idx_q = 0;
  [[=gs::scratch]] size_t scores = 0;
  [[=gs::scratch]] size_t lists = 0;
  [[=gs::scratch]] size_t diag = 0;
  [[=gs::scratch]] size_t q16 = 0;
  [[=gs::scratch]] size_t o = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t ab = 0;
  [[=gs::scratch]] size_t gdn = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t routes = 0;
  [[=gs::scratch]] size_t hdr = 0;
  [[=gs::scratch]] size_t tiles = 0;
  [[=gs::scratch]] size_t row_tok = 0;
  [[=gs::scratch]] size_t pair_row = 0;
  [[=gs::scratch]] size_t xg = 0;
  [[=gs::scratch]] size_t h = 0;
  [[=gs::scratch]] size_t y = 0;
  [[=gs::scratch]] size_t w = 0;
  [[=gs::scratch]] size_t ple_ids = 0;
  [[=gs::scratch]] size_t cnt = 0;
  [[=gs::scratch]] size_t items = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PrefillSizes, SnapTensor>().empty(), gs::sizes_problem<PrefillSizes, SnapTensor>());
PrefillSizes prefill_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kPfC);
// The int8 prompt pass's operands from the producers' fp32 values (runtime/prefill/fp32_operands.h): `op` on for this
// model - an l0-int8 MoE model; q4_int3 also with int3 layers. By default every operand is on (served f32 judge, rejected
// ids against the bf16 rows': Qwen4-35B-A3B one card 29 / 35, Flash-Next int4 tp 9 / 9, int3 tp 8 / 9), but
// Qwen4-35B-A3B's head, gate and expert_h under tp (`tp`: 38 / 35, rows 42.2 and 31.0 bf16 ulp below the f32 top; its
// mixer_x and expert_x alone 32 / 32).
bool pf_fp32(const model::Qwen4ExpDesc& d, uint32_t op, bool tp = false);
// A chunk's x rows (the scratch's x, a tp chunk's Q4TpPrefill::x) at `rows` rows: x bf16 [rows][hidden], then under
// the fin's fp32 operands, byte offsets from x: its fp32 rows xf [rows][hidden]; the int8 operand q [rows][max(Kq,
// hidden)] with its scales s [rows][hidden / 64] fp32 - the mixer's (rotated, Kq = the hidden in whole 1024 blocks,
// one scale a row: pf_quant_had _F32) or the experts' (a scale a 64-column group: the fin's FIN_Q64), one after the
// other; an int3 layer's rotated rows qr [rows][hidden] and their scales sr [rows][hidden / 64] (q4_rot_x_quant). Under
// tp's row split each card writes its rows of q, s, qr and sr and sends them with x's (they cross; xf does not: the
// peer's rows of it hold a GDN layer's a||b rows, tp_ab_at).
struct PfXRows {
  size_t xf = 0, q = 0, s = 0, qr = 0, sr = 0, bytes = 0;
};
PfXRows pf_x_rows(const model::Qwen4ExpDesc& d, uint32_t rows);
// a device's prefill allocations beside its scratch (qwen4exp_prefill_engine.cc's Qwen4ExpPrefillState::Dev) -
// in device memory the MTP head pass's R rows (the device with the head, mtp_prefill_R_bytes); in host memory (outside
// the plan) the injected selection rows of both chunks in flight (pf_injected_bytes each, lazy), the chunks' Controls
// and the head's. The read ahead's buffers (Q4PfRingState: its two stages and the staged rows) are RingSizes'.
struct PfDevDeviceSizes {
  [[=gs::scratch]] size_t mtp_R = 0;
};
struct PfDevHostSizes {
  [[=gs::scratch]] size_t inj = 0;
  [[=gs::scratch]] size_t ctl = 0;
  [[=gs::scratch]] size_t hctl = 0;
};
struct RingSizes {
  [[=gs::scratch]] size_t stage = 0;
  [[=gs::scratch]] size_t rows = 0;
};
static_assert(gs::sizes_problem<PfDevDeviceSizes, SnapTensor>().empty(), gs::sizes_problem<PfDevDeviceSizes, SnapTensor>());
static_assert(gs::sizes_problem<PfDevHostSizes, SnapTensor>().empty(), gs::sizes_problem<PfDevHostSizes, SnapTensor>());
static_assert(gs::sizes_problem<RingSizes, SnapTensor>().empty(), gs::sizes_problem<RingSizes, SnapTensor>());
// `head`: the device with the MTP head.
PfDevDeviceSizes pf_dev_sizes(const model::Qwen4ExpDesc& d, uint32_t rows, bool head);
inline size_t pf_route_at(uint32_t layer, uint32_t rows = kPfC) { return size_t(layer) * rows * kRouteWords * 4; }
inline size_t pf_list_at(uint32_t qsa_index, uint32_t rows = kPfC) { return size_t(qsa_index) * rows * kListRow * 4; }
inline size_t pf_diag_at(uint32_t qsa_index, uint32_t rows = kPfC) { return size_t(qsa_index) * rows * 2 * 4; }
// The injected selection on prefill (debug input): host USM [qsa layers][kPfC][kListRow] u32 per device,
// filled by the caller's injector before each chunk (Qwen4ExpEngine::set_prefill_injector).
inline size_t pf_injected_bytes(const model::Qwen4ExpDesc& d, uint32_t rows = kPfC) {
  return size_t(d.qsa_before(d.layers)) * rows * kListRow * 4;
}
// The prefill walk's launches on one device for the chunk at `pos` of C rows: they depend on the chunk's dense / sparse
// rows (pf_dense_rows):
//   device 0     pf_embed_gather                                                                              1
//   a gated residual  combine_norm, the HC down slab + pf_gemm, up_mix                                         4
//   a GDN layer  2 HC + qkv||z 16 slabs x 2, a||b (slab + GEMM), gdn_chunk_q4's 6, out_proj 3 slabs x 2 + the MoE's 27       80
//   a QSA layer  2 HC + q||gate||k||v 13 x 2, the indexer 1 x 2, pf_attn_prep_q16, q4_qsa_prep, q4_qsa_ring,
//                pf_attn_gate, o_proj 3 x 2 + the MoE's 27                                                    73
//                + q4_qsa_score / _select when the chunk has sparse rows (not injected)                       + 2
//                + pf_flash_attn when it has dense rows, + q4_pf_sparse_attn when it has sparse ones        + 1 / + 1
//   the MoE      router (slab + GEMM), q4_route, sort, gather, gate||up 7 batches x 2, down 4 x 2, combine            27
//   the PLE layer + combine_norm _Y_NN, the gather, key||value 13 slabs x 2, q4_pf_ple_gate / _conv / _ring       31
// The last chunk's head on the last device: kPrefillHeadLaunches (decode's final mixer, lm_head, argmax x 2).
// C in (0, kPfCMax]. Pass fold_moe=false for TP.
// Whether the bf16 prompt pass runs linear `id` over a chunk of C rows as one pf_gemm_q4 launch reading its int4 words
// (layout 0, at most kPfShortRows rows, N whole tiles: prefill::pf_q4_tile) in place of its resident slabs' walk -
// the same bits, faster up to kPfShortRows rows.
inline constexpr uint32_t kPfShortRows = 192;
bool pf_q4_direct(const model::Qwen4ExpDesc& d, model::Q4LinearId id, uint32_t C);
size_t prefill_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t pos,
                               uint32_t C, bool injected = false, bool mtp = false, bool fold_moe = true)
  pre(dev < p.devices && C != 0 && C <= kPfCMax);
// Only a walk with its own MoE scratch can defer the combine to the next layer.
inline bool pf_fold_moe(const model::Qwen4ExpDesc& d, uint32_t l, uint32_t end) {
  return !d.dense() && l + 1 < end && l + 1 != d.ple_layer;
}
// The MoE block's gate||up reads its rows from x through row_tok (pf_moe_q4gemm _AIX), no gather: both prompt passes at
// hidden 2048 (Qwen4-35B-A3B) and Flash-Next's 2560, from kQ4AixMinRows rows; `d` one card's descriptor, or a
// tensor-parallel card's (model::q4_tp_card) - Qwen4-35B-A3B's half (inter 256)
// too. Flash-Next's half (inter 320, 640 columns) keeps the gather, faster there.
// Under the int8 pass (pf_moe_i8: kernels::qwen4exp::pf_moe_i8_built's widths) the experts run on the int8 DPAS instead
// and the _AIX gate||up does not.
bool pf_moe_aix(const model::Qwen4ExpDesc& d, uint32_t C);
size_t prefill_chunk_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t pos, uint32_t C,
                              bool injected = false, bool mtp = false, bool fold_moe = true);
inline constexpr size_t kPrefillHeadLaunches = 6;
// `--prefill-backend l0-int8` (desc.pf_int8): the four int4 dense linears (GDN qkv||z and out_proj,
// QSA q||gate||k||v and o_proj) on the rotated int8 walk. pf_int8_max_k: the widest rotated K among them (a tp card's
// at the card's shapes) - prefill::Int8State's max_k. pf_int8_bytes: what a prefilling device holds for it at `rows` chunk
// rows - Int8State's int8 rows, row scales and rotated weight slab, the signs at each rotated K and every layer's
// per-column scales (ws and its inverse, fp32; all of the descriptor's layers); 0
// without desc.pf_int8. The walk's launches a linear: one quantiser, then a requant + pf_gemm_i8 a 1024-column slab.
uint32_t pf_int8_max_k(const model::Qwen4ExpDesc& d);
size_t pf_int8_bytes(const model::Qwen4ExpDesc& d, uint32_t rows);
// A device's prefill scratch + the int8 walk's (pf_int8_bytes): what `prefill` plans into DevicePlan::prefill_scratch.
size_t prefill_state(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kPfC);
// The read ahead's two buffers of `buffer` bytes each and its staged rows (every layer's at most) on a prefilling device
// (Q4PfRingState); prefill_state plans the rows, apply_tier the buffers.
size_t pf_ring_bytes(const model::Qwen4ExpDesc& d, size_t buffer);

// --- the MTP head, the verify and draft lists ------------------------------------------------------
// machinery (runtime/engine.h's draft / verify / commit contracts) on this family. With the head loaded:
//   - every device's decode scratch holds kVerifyRows rows (the verify lists run at M = k + 1 <= 4): the M-strided
//     terms of scratch_sizes x 4, the per-layer rows (routes, selections, diagnostics) strided by 4 rows;
//   - every device holds gdn_pend (Qwen3.8's deferred GDN commit; three state slots a layer, 340 MB at 36
//     GDN layers, before it): the verify's rows' recurrence inputs, LAYER-major ([its GDN layers][2 parities][one
//     layer's pending rows], gdn_pend_layer_bytes) - gdn_step_defer_M<M>_G1 bakes ONE layer's rows as PEND_PAR, so no
//     layer count is baked. A verify writes no per-row state; commit(j) leaves rows 0..j for the next launch to replay
//     into the state (Control::gdn_pend), and the engine replays them first (its flush list) wherever the state is
//     read: a snapshot, a prefill;
//   - the PLE layer's device holds the verify's PLE rows (gated, gn bf16 [4][10240]: q4_ple_block is M = 1 only, so
//     a verify at M > 1 runs q4_pf_ple's gate / conv / ring at C = 4 - cut of the same chain);
//   - the last device holds the head's buffers (MtpSizes): its Control (the head runs one position behind the main
//     model: draft step i at pos - 1 + i), its KV [K | V][max_len][512] bf16, compressed keys, 8-slot tail ring, its
//     selection row (draft step 0's, which later steps reuse), the R rows hh [1 + 4][10240] bf16 (row 0
//     R_{pos-1}, rows 1 .. M the last verify's pre-mixer H), the fusion's rows (xe [4][2560], xh [4][10240] bf16; fe
//     [4][2560], fh [16][2560] fp32) and the draft logits rows [3][vocab] fp32.
// The plan carries all of it (plan(..., mtp)).
inline constexpr uint32_t kMaxDraft = 3;                  // drafts an iteration: verify at M <= 4
inline constexpr uint32_t kVerifyRows = kMaxDraft + 1;    // the verify lists' rows (the drafter's scratch rows)
// The 16-row verify list (prompt lookup's long runs, one card): with the head loaded the decode scratch, the
// head's R and fusion rows and the PLE rows hold kWideRows rows; the list checks kWideK drafts.
inline constexpr uint32_t kWideRows = 16;
inline constexpr uint32_t kWideK = kWideRows - 1;
// The DFlash drafter's verify rows: up to kDfRows - 1 = 7 drafts a round - the 4-row lists, then the 8-row lists at
// M = 5..8 (the 16-row list's form: their ring writes in the commit list). With the drafter the decode scratch, the PLE
// rows and the indexer rows hold kDfRows rows.
inline constexpr uint32_t kDfRows = 8;
// A verify over several requests beside the drafter (one 16-row list): each run's rows by its drafts `ks` (call order)
// - two requests with a draft past kMaxDraft 8 rows each (`two8`: their list built), three the one past it 8 and the
// others 4 (`one8`: those lists built), else 4 each; empty when the runs do not fit (a draft past kMaxDraft in two of
// three, in any of four, or a list not built).
inline std::vector<uint32_t> verify_row_widths(const std::vector<uint32_t>& ks, bool two8, bool one8) {
  const size_t wide = size_t(std::count_if(ks.begin(), ks.end(), [](uint32_t k) { return k > kMaxDraft; }));
  if (wide == 0) return std::vector<uint32_t>(ks.size(), kVerifyRows);
  if (ks.size() == 2 && two8) return std::vector<uint32_t>(2, kDfRows);
  if (ks.size() == 3 && wide == 1 && one8) {
    std::vector<uint32_t> w;
    for (uint32_t k : ks) w.push_back(k > kMaxDraft ? kDfRows : kVerifyRows);
    return w;
  }
  return {};
}
// The static depth by requests: the drafts a run verifies at most in a row group of `n` requests beside the drafter -
// the group's kWideRows rows split by its requests (16 / n - 1, within the lists' 4- and 8-row runs): alone its own
// lists' deepest (`eight`: the 8-row lists built, K 7), two 8 rows each (`two8`: their list built), three one at 8 rows
// and two at 4 (`one8`: those lists built; which one is rows_group_price's deal), four 4 rows each.
inline uint32_t group_max_k(uint32_t n, bool two8, bool one8, bool eight) {
  if (n == 1) return eight ? kDfRows - 1 : kMaxDraft;
  return (n == 2 && two8) || (n == 3 && one8) ? kDfRows - 1 : kMaxDraft;
}
// tp's row groups over `seqs` requests: up to kWideRows / kVerifyRows requests one group, past that two, requests
// rows_group1(seqs).. the second's (0: one group). A step verifies each group's runs on their own list, one group after
// the other.
inline uint32_t rows_group1(uint32_t seqs) { return seqs * kVerifyRows > kWideRows ? (seqs + 1) / 2 : 0; }
// Past 4 requests a step whose requests are in both groups is one kTpRows-row list a card over every request instead
// (request r's kVerifyRows rows at r x 4, the requests that do not step idle in it): its own row card.
inline constexpr uint32_t kTpRows = 32;   // kernels::qwen4exp::kTpRows
// Past 8 requests (tp) every step of several requests is one kTpRows64-row list a card over every request (no group
// lists): request r's rows at r x 4, as the 32-row list's.
inline constexpr uint32_t kTpRows64 = 64;   // kernels::qwen4exp::kTpRows64
// What a step over several requests' rows beside the drafter costs, ms at 4k (int8 KV, Qwen4-35B-A3B; the scheduler's
// deal reads only their ratios, and a server prices each list and pass at its figure here times what its own steps take
// over it, cli::SlotsEngineT::served_price): a row group's drafting runs in the drafter's batched passes (a pass takes runs while
// their blocks fit the drafter's rows, TapDrafter::draft_rows_max - 8, or the int4 drafter's 32: up to four blocks of
// 8 rows), then the verify list its runs
// take. The commits are left out (each request commits its kept rows whatever the list). Qwen4's 32- and 64-row lists
// over five requests or more on tp, and its passes, are b70-serve's own rounds: sampled requests of a few hundred ids, a
// list with all the round but the draft pass. Its fields:
//   - list16: the 16-row list of two requests at 8 rows each, three at 4, four at 4; list84: three with one at 8 rows;
//   - list8: two requests at 4 rows each in their 8-row list;
//   - pass / pass16 / pass32: one batched draft pass whose blocks pack into one 8-row block (runtime::dflash::pack_rows),
//     two, or more: the draft medians of the steps of one such pass;
//   - own: a group's lone run, its own verify of k drafts at k + 1 rows (own[k]);
//   - list32: the 32-row list (five to eight requests loaded, a step over both groups) over requests 0 .. n - 1 at K 3,
//     n five .. eight; two .. four (a step of few requests with one in the second group runs more rows than
//     these: n_active reaches its last request's) at the same ms a request, one card's its 16-row list of four
//     times tp's list32[n] / list16 of four;
//   - list64: tp's 64-row list (nine to sixteen requests loaded) over requests 0 .. n - 1 at K 3, n nine .. sixteen,
//     extended down at the same ms a request; a step whose requests all sit in 0..7 takes the 32-row list on the
//     same cards (list32);
//   - list32x1 / list32x2: beside the 32-row list the narrow ones over the same requests at 1 or 2 rows a request
//     (narrow_stride; 8 and 16 rows), n five .. eight, two .. four extended down at 0.65 / 0.94 ms a request
//     (tp 0.32 / 0.38, Flash-Next 0.62 / 1.00);
//   - list64x1 / list64x2: the same beside the 64-row list (16 and 32 rows), nine .. sixteen, two .. eight
//     extended down at 0.31 / 0.35 ms a request (Flash-Next 0.55 / 0.59).
// The narrow lists cost less than the 4-row ones at the same K, every id equal. Flash-Next's are qwen4_dflash_rounds' at 4k;
// its lists at 2 rows a request for eight and more are scaled from those of five to seven.
struct RowsPrice {
  std::array<double, 3> list16;   // two, three, four requests
  double list84, list8, pass;
  std::array<double, kDfRows> own;
  std::array<double, kTpRows / kVerifyRows - 1> list32{};   // two .. eight requests (tp)
  double pass32 = 0, pass16 = 0;
  std::array<double, kTpRows64 / kVerifyRows - 1> list64{};   // tp's 64-row list: two .. sixteen requests
  std::array<double, kTpRows / kVerifyRows - 1> list32x1{}, list32x2{};
  std::array<double, kTpRows64 / kVerifyRows - 1> list64x1{}, list64x2{};
  double drafting = 0;   // once a step that drafts, whatever its passes (they run back to back); 0: in each pass
  // measured for the deal: these prices alone say how many drafts a request verifies (BatchEngineIface::prices_alone)
  bool deals_alone = false;
};
inline constexpr RowsPrice kRowsPriceOneCard{{16.03, 16.19, 16.31}, 16.57, 11.68, 1.09,
                                             {6.73, 7.63, 8.61, 9.01, 9.37, 10.01, 10.63, 10.93},
                                             {17.18, 18.32, 18.91, 21.56, 23.01, 23.99, 24.56}, 1.92, 1.35, {},
                                             {11.38, 12.03, 12.68, 13.33, 14.16, 15.01, 14.98},
                                             {13.20, 14.14, 15.08, 16.02, 17.18, 18.18, 18.27}};
inline constexpr RowsPrice kRowsPriceTp{
    {13.64, 13.53, 13.83}, 13.99, 9.39, 0.85, {5.23, 6.03, 6.80, 7.33, 7.82, 8.26, 8.59, 8.96},
    {15.93, 16.99, 17.53, 17.77, 18.50, 19.27, 20.21}, 1.30, 1.00,
    {24.21, 25.05, 25.60, 26.97, 27.61, 28.39, 28.76, 29.30, 29.76, 30.40, 31.10, 31.60, 32.00, 32.60, 33.30},
    {9.00, 9.20, 9.40, 9.60, 9.95, 10.60, 11.10},
    {12.84, 13.00, 13.20, 13.36, 13.70, 14.10, 14.86},
    {12.84, 13.15, 13.46, 13.77, 14.08, 14.39, 14.60, 14.90, 15.10, 15.50, 16.00, 16.60, 17.30, 18.00, 18.60},
    {16.97, 17.32, 17.67, 18.02, 18.37, 18.72, 19.07, 19.45, 19.60, 19.90, 20.10, 20.30, 21.10, 21.70, 22.20}, 0.70, true};
inline constexpr RowsPrice kRowsPriceFlashNextTp{
    {22.20, 22.36, 22.81}, 22.81, 15.69, 2.17, {8.76, 10.08, 11.10, 12.21, 12.90, 13.66, 14.41, 15.04},
    {29.86, 30.93, 32.00, 33.07, 34.05, 35.39, 36.29}, 3.15, 2.51,
    {49.84, 50.73, 51.63, 52.52, 53.42, 54.31, 55.21, 56.10, 57.13, 58.10, 58.72, 59.78, 60.70, 61.56, 62.36},
    {14.74, 15.36, 15.98, 16.60, 17.49, 18.35, 18.46},
    {19.08, 20.08, 21.08, 22.08, 22.94, 24.09, 24.48},
    {19.89, 20.44, 20.99, 21.54, 22.09, 22.64, 23.19, 23.74, 24.58, 25.12, 25.53, 26.08, 26.77, 27.39, 27.47},
    {30.70, 31.29, 31.88, 32.47, 33.06, 33.65, 34.24, 34.83, 35.44, 36.21, 36.73, 37.41, 38.01, 38.76, 38.94}, 0, true};
// a tp engine's table: the model's own where there is one
inline const RowsPrice& rows_price_tp(const model::Qwen4ExpDesc& d) {
  return d.name == "qwen3.8-flash-next" ? kRowsPriceFlashNextTp : kRowsPriceTp;
}

// Adjust a VRAM-resident RowsPrice table for a card that holds `host_fraction` (0..1) of routed experts in host RAM.
// When all experts fit in VRAM (host_fraction <= 0), returns `base` unchanged. Otherwise adds the per-width PCIe
// expert-read cost proportional to expected distinct experts per layer; drafter passes stay in VRAM unchanged.
inline RowsPrice rows_price_for_tier(const RowsPrice& base, double host_fraction, uint32_t experts, uint32_t top_k) {
  if (!(host_fraction > 0.0) || experts == 0 || top_k == 0) return base;
  const double pcie1 = base.own[0] * common::host_expert_share(host_fraction);
  const auto add = [&](double ms, uint32_t rows) {
    return ms + pcie1 * common::expected_distinct_expert_scale(rows, experts, top_k);
  };
  RowsPrice p = base;
  for (uint32_t i = 0; i < kDfRows; ++i) p.own[i] = add(base.own[i], i + 1);
  p.list8 = add(base.list8, 8);
  p.list16[0] = add(base.list16[0], 16);
  p.list16[1] = add(base.list16[1], 12);
  p.list16[2] = add(base.list16[2], 16);
  p.list84 = add(base.list84, 16);
  for (uint32_t i = 0; i < p.list32.size(); ++i) p.list32[i] = add(base.list32[i], (i + 2) * kVerifyRows);
  return p;
}
// the drafter's batched passes over the runs that draft, packed in call order while their rows fit `cap` (as
// draft_tap_rows packs them), each priced by the 8-row blocks its runs' blocks pack into (first fit, as
// runtime::dflash::pack_rows packs them: one block the 8-row pass, two pass16, more pass32)
inline double rows_passes_price(const RowsPrice& p, const std::vector<uint32_t>& ks, uint32_t cap) {
  std::vector<uint32_t> room;   // the open pass's 8-row blocks' free rows
  const auto pass = [&] { return room.size() <= 1 ? p.pass : room.size() == 2 ? p.pass16 : p.pass32; };
  double ms = 0;
  uint32_t rows = 0;   // the open pass's
  for (uint32_t k : ks) {
    if (k == 0) continue;
    if (rows + k + 1 > cap) {
      ms += pass();
      rows = 0;
      room.clear();
    }
    rows += k + 1;
    const auto b = std::ranges::find_if(room, [&](uint32_t r) { return r >= k + 1; });
    if (b == room.end())
      room.push_back(kDfRows - (k + 1));
    else
      *b -= k + 1;
  }
  return rows > 0 ? ms + pass() + p.drafting : ms;
}
// One row group's step over runs of these drafts (call order): a lone run its own verify and draft pass; else the list
// verify_row_widths gives them (two at 4 rows each their 8-row list where `two8`) and the drafter's passes. Infinity
// where no list takes them. `made`, here and below: the drafts the passes made, where a step verifies fewer of them (a
// pass that has run costs the same whatever is verified; 0 for a run it left out). Empty: `ks`.
inline double rows_group_price(const RowsPrice& p, const std::vector<uint32_t>& ks, bool two8, bool one8,
                               uint32_t cap, const std::vector<uint32_t>& made = {}) {
  constexpr double none = std::numeric_limits<double>::infinity();
  if (ks.size() == 1) return ks[0] < kDfRows ? p.own[ks[0]] + ((made.empty() ? ks : made)[0] > 0 ? p.pass + p.drafting : 0.0) : none;
  const std::vector<uint32_t> w = verify_row_widths(ks, two8, one8);
  if (w.empty()) return none;
  const bool wide = std::ranges::any_of(w, [](uint32_t x) { return x > kVerifyRows; });
  return (ks.size() == 2 && two8 && !wide ? p.list8
          : ks.size() == 3 && wide         ? p.list84
                                           : p.list16[ks.size() - 2]) +
         rows_passes_price(p, made.empty() ? ks : made, cap);
}
// The rows a request a spanning step takes (the 32- or 64-row list's, or beside it a narrow one over the same
// requests): 1 where no request drafts, 2 where none drafts more than one, else kVerifyRows - the narrowest list that
// holds the step's deepest K, where the narrow lists are built (`narrow`). verify_rows takes the list it names.
inline uint32_t narrow_stride(const std::vector<uint32_t>& ks, bool narrow) {
  const uint32_t deepest = ks.empty() ? 0 : std::ranges::max(ks);
  return !narrow ? kVerifyRows : deepest == 0 ? 1 : deepest == 1 ? 2 : kVerifyRows;
}
// The positions a list over several requests is captured to reach (ListSpec::reach): kRowsReach, doubled up to the
// context until it covers `end`.
inline constexpr uint32_t kRowsReach = 16384;
inline uint32_t rows_reach(uint32_t least, uint32_t end, uint32_t max_len) {
  while (least < end) least *= 2;
  return std::min(least, max_len);
}
// The reach a step whose rows end at `end` captures its list again to (20-30 ms), 0 to run it as it is: past its reach,
// or after kShallowSteps steps in a row that needed a quarter of it at most (the long request has ended).
inline constexpr uint32_t kShallowSteps = 256;
template <class List>
uint32_t list_reach(List& list, uint32_t least, uint32_t end, uint32_t max_len) {
  const uint32_t want = rows_reach(least, end, max_len);
  list.shallow = list.reach / 4 >= want ? list.shallow + 1 : 0;
  return end > list.reach || list.shallow >= kShallowSteps ? want : 0;
}
// the rows of the narrow list over `n` requests at `stride` rows each: 8, 16 or 32
inline constexpr uint32_t narrow_width(uint32_t n, uint32_t stride) {
  return n * stride <= kDfRows ? kDfRows : n * stride <= kWideRows ? kWideRows : kTpRows;
}
// tp's 32-row list's step (a step over both groups): the list at the count stepping (every run at most kMaxDraft
// drafts; at `stride` rows a request the narrow list's) and the drafter's passes; infinity past them.
inline double rows_list32_price(const RowsPrice& p, const std::vector<uint32_t>& ks, uint32_t cap,
                                uint32_t stride = kVerifyRows, const std::vector<uint32_t>& made = {}) {
  if (ks.size() < 2 || ks.size() > p.list32.size() + 1 ||
      std::ranges::any_of(ks, [](uint32_t k) { return k > kMaxDraft; }))
    return std::numeric_limits<double>::infinity();
  const auto& l = stride == 1 ? p.list32x1 : stride == 2 ? p.list32x2 : p.list32;
  return l[ks.size() - 2] + rows_passes_price(p, made.empty() ? ks : made, cap);
}
// the same over tp's 64-row list (past 8 requests)
inline double rows_list64_price(const RowsPrice& p, const std::vector<uint32_t>& ks, uint32_t cap,
                                uint32_t stride = kVerifyRows, const std::vector<uint32_t>& made = {}) {
  if (ks.size() < 2 || ks.size() > p.list64.size() + 1 ||
      std::ranges::any_of(ks, [](uint32_t k) { return k > kMaxDraft; }))
    return std::numeric_limits<double>::infinity();
  const auto& l = stride == 1 ? p.list64x1 : stride == 2 ? p.list64x2 : p.list64;
  return l[ks.size() - 2] + rows_passes_price(p, made.empty() ? ks : made, cap);
}
// A step over runs in row groups (run i in group[i]; each group's built lists in `two8` / `one8`): each group's price,
// the groups one after the other.
inline double rows_step_price(const RowsPrice& p, const std::vector<uint32_t>& group, const std::vector<uint32_t>& ks,
                              const std::array<bool, 2>& two8, const std::array<bool, 2>& one8, uint32_t cap,
                              const std::vector<uint32_t>& made = {}) {
  std::array<std::vector<uint32_t>, 2> part, drafted;
  for (size_t i = 0; i < ks.size(); ++i) {
    part[group[i]].push_back(ks[i]);
    if (!made.empty()) drafted[group[i]].push_back(made[i]);
  }
  double ms = 0;
  for (uint32_t g = 0; g < 2; ++g)
    if (!part[g].empty()) ms += rows_group_price(p, part[g], two8[g], one8[g], cap, drafted[g]);
  return ms;
}
// tp's row lists beside the drafter as a step's routing sees them (Qwen4ExpTpEngine::build_rows): up to 4 requests one
// group's 16-row lists; past 4 two groups (requests group1.. the second's) and, built (all_rows kTpRows), the 32-row
// list over every request for a step over both groups; past 8 the 64-row list (all_rows kTpRows64; `low32`: the 32-row
// list beside it for steps of up to 8 requests) and, `few`, one 16-row row card for the steps of 2..4 requests whose
// lists are a group's on the 8-request server. two8 / one8: each group's lists of two requests at 8 rows each and of
// three with one at 8 rows built (`few`: wherever the 8-row lists are, `eight`).
// narrow: beside the 32- and 64-row lists the narrow ones over the same requests (narrow_stride).
struct TpRowsRoute {
  uint32_t group1 = 0, all_rows = 0;
  bool low32 = false, few = false, eight = false;
  std::array<bool, 2> two8{}, one8{};
  bool narrow = false;
  // the row group request `slot`'s drafts batch in (the drafter's session groups), and the one its steps of 2..4
  // requests verify in (`few`: every request's the 16-row row card's)
  uint32_t group_of(uint32_t slot) const { return group1 != 0 && slot >= group1 ? 1 : 0; }
  uint32_t verify_of(uint32_t slot) const { return few ? 0 : group_of(slot); }
  // whether a step over `slots` takes the 32-row list (built, and its requests in both groups), or past 8 requests the
  // 64-row list's card (two requests or more - five or more where the 16-row row card is built)
  bool spans(const std::vector<uint32_t>& slots) const {
    if (all_rows == kTpRows64) return slots.size() >= (few ? kWideRows / kVerifyRows + 1 : 2);
    return all_rows != 0 && std::ranges::any_of(slots, [&](uint32_t s) { return group_of(s) != group_of(slots[0]); });
  }
  // the rows of the list over every request a spanning step takes: past 8 requests the 32-row one for up to 8
  uint32_t all_width(const std::vector<uint32_t>& slots) const {
    return low32 && slots.size() <= kTpRows / kVerifyRows ? kTpRows : all_rows;
  }
  // the rows a request a spanning step at drafts `ks` takes (narrow_stride), and whether its narrow list is the one
  // over every request past 8 (rows_list64_price's: a request past slot 7 steps) or the one over eight requests
  // (rows_list32_price's: every request up to 8, past 8 requests 0..7)
  uint32_t stride(const std::vector<uint32_t>& ks) const { return narrow_stride(ks, narrow); }
  bool narrow_deep(const std::vector<uint32_t>& slots) const {
    return all_rows == kTpRows64 && std::ranges::any_of(slots, [](uint32_t s) { return s >= kTpRows / kVerifyRows; });
  }
  // the drafts a run of row group g's list over `n` of its requests takes at most (group_max_k); run_max_k: request
  // `slot`'s in a step over `slots` - 4 rows each on the 32- or 64-row list, else its group's count of them
  uint32_t rows_max_k(uint32_t n, uint32_t g) const { return group_max_k(n, two8[g], one8[g], eight); }
  uint32_t run_max_k(const std::vector<uint32_t>& slots, uint32_t slot) const {
    if (spans(slots)) return kMaxDraft;
    const uint32_t g = verify_of(slot);
    return rows_max_k(uint32_t(std::ranges::count_if(slots, [&](uint32_t s) { return verify_of(s) == g; })), g);
  }
  // a step over `slots` at drafts `ks` (call order): rows_list64_price / rows_list32_price on a spanning list, else each
  // row group's passes and list one after the other (rows_step_price); the drafter's passes at most `cap` rows
  double price(const RowsPrice& p, const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
               uint32_t cap, const std::vector<uint32_t>& made = {}) const {
    if (spans(slots)) {
      if (const uint32_t s = stride(ks); s < kVerifyRows)
        return narrow_deep(slots) ? rows_list64_price(p, ks, cap, s, made)
                                  : rows_list32_price(p, ks, cap, s, made);
      return all_width(slots) == kTpRows64 ? rows_list64_price(p, ks, cap, kVerifyRows, made)
                                            : rows_list32_price(p, ks, cap, kVerifyRows, made);
    }
    std::vector<uint32_t> group;
    for (uint32_t s : slots) group.push_back(verify_of(s));
    return rows_step_price(p, group, ks, two8, one8, cap, made);
  }
};
// `pre_fc_norm_hidden`: vLLM's single RMS over the 4 x 2560 values (the only form).
// draft attention: draft steps 1.. REUSE draft step 0's selection (vLLM's opt-in
// index_share_for_mtp_iteration - it is not vLLM's default).

// Qwen4ExpMtpBuffers holds one allocation of each name.
struct MtpSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("draft() writes pos, n_active and the token before each chain")]]
  size_t hctl = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpKv}]] size_t kv = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpKvScale}]] size_t kv_scale = 0;   // d.kv8: its scales
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpIdxKeys}]] size_t idx_keys = 0;
  [[=gs::kv, =gs::zero_on_reset, =Snap{SnapTensor::MtpIdxTail}]] size_t idx_tail = 0;
  [[=gs::scratch]] size_t list = 0;
  [[=gs::scratch]] size_t diag = 0;
  [[=gs::state, =gs::zero_on_reset, =Snap{SnapTensor::MtpHidden}]] size_t hh = 0;   // the snapshot holds row 0
  [[=gs::scratch]] size_t xe = 0;
  [[=gs::scratch]] size_t xh = 0;
  [[=gs::scratch]] size_t fe = 0;
  [[=gs::scratch]] size_t fh = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t routes = 0;
  size_t persistent() const { return gs::per_sequence_bytes(*this); }   // zeroed by reset
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<MtpSizes, SnapTensor>().empty(), gs::sizes_problem<MtpSizes, SnapTensor>());
// `rows`: the verify rows the head's R and fusion rows hold (kWideRows with the 16-row list).
MtpSizes mtp_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows = kVerifyRows);
// one GDN layer's pending rows at d's heads, gdn_step.cl's DEFERRED PR = 64 rows: kf bf16 [64][k heads][128],
// v bf16 [64][v heads][128], {decay, beta} fp32 [64][v heads] - 1,073,152 B at 16 / 48 heads, 536,576 at the tp card's
// 8 / 24 (kernels::gdn_pend_layer_bytes; qwen4exp_capture.cc holds them equal).
size_t gdn_pend_layer_bytes(const model::Qwen4ExpDesc& d);
// gdn_pend on a device: its GDN layers x 2 parities x gdn_pend_layer_bytes (a 64-byte line when it has none).
size_t gdn_pend_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p);
// The verify's PLE rows with the PLE layer: gated, gn bf16 [rows][10240] each (0 without it).
size_t ple_verify_bytes(const model::Qwen4ExpDesc& d, uint32_t rows = kVerifyRows);
// With the MTP head, a device's verify state (Qwen4ExpBuffers' gdn_pend, ple_gated, ple_gn): the pending GDN
// rows and the PLE rows, read only after the verify that wrote them (save_state refuses a pending verify).
struct VerifySizes {
  [[=gs::state, =gs::KeptOnReset("read only after a verify wrote them; Control::gdn_pend is 0 after reset"),
    =gs::NotSnapshotted("save_state replays them into gdn_state first; load_state sets Control::gdn_pend to 0")]]
  size_t gdn_pend = 0;
  [[=gs::state, =gs::KeptOnReset("read only after the verify that wrote them"),
    =gs::NotSnapshotted("save_state refuses a pending verify")]]
  size_t ple_gated = 0;
  [[=gs::state, =gs::KeptOnReset("read only after the verify that wrote them"),
    =gs::NotSnapshotted("save_state refuses a pending verify")]]
  size_t ple_gn = 0;
  // The 16-row list's indexer rows, fp32 [its QSA layers][kWideRows][640]: the commit list writes the accepted rows'
  // raw keys into each layer's tail ring from them (0 without the list).
  [[=gs::state, =gs::KeptOnReset("read only after the verify that wrote them"),
    =gs::NotSnapshotted("save_state refuses a pending verify")]]
  size_t wide_idx = 0;
};
static_assert(gs::sizes_problem<VerifySizes, SnapTensor>().empty(), gs::sizes_problem<VerifySizes, SnapTensor>());
static_assert(gs::snapshot_problem<SnapTensor, PersistentSizes, ScratchSizes, MtpSizes, VerifySizes>().empty(),
              gs::snapshot_problem<SnapTensor, PersistentSizes, ScratchSizes, MtpSizes, VerifySizes>());
VerifySizes verify_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t rows = kVerifyRows);

// --- several requests on the KV page pool (`--max-num-seqs` 2..kMaxSeqs) ------------------------------------------
// With d.seqs > 1 the requests share ONE KV page pool a device (runtime/kv_pool.h: pages of kKvPage positions, the
// same page numbers on every device of the placement - one host pool and one page table a request drive them all):
// the device's QSA layers' K / V (int8: their scales) and compressed indexer keys, and on the MTP head's device the
// head's, at pool_pages x kKvPage rows each - a page holds kKvPage / 4 = 512 blocks of keys. A request keeps every
// other part of the state its own (its Control, the open block's tails, the GDN states and conv rings, the PLE
// rings, the head's Control, tail and R rows, its verify rows), its decode scratch and lists; its lists read
// the pool through its page table (the paged binaries, kernels::qwen4exp::pool_variants). persistent_sizes and
// mtp_sizes then size a request's own K / V and keys as one 64-byte line. One request (seqs 1) keeps a
// contiguous KV, allocation for allocation.
// The pool's pages: d.pool_pages, or one request's context, kv_pages(max_len), shared by the requests - any one may
// grow into every free page, and one that finds none finishes with "length" (b70-serve's scheduler takes the pages
// before each call). Each pool byte is an expert cache byte. The page table: u32 [seqs][kv_pages(max_len)]
// (a request's entry i is the page of its positions [i kKvPage, (i + 1) kKvPage)).
// 8 requests a card: one card 8, tp 16 - each engine's cap (replica: an engine a card, 8 each).
inline constexpr uint32_t kMaxSeqsCard = 8;
inline constexpr uint32_t kMaxSeqs = 2 * kMaxSeqsCard;
inline uint32_t max_seqs(uint32_t devices) { return devices == 1 ? kMaxSeqsCard : kMaxSeqs; }
inline bool pooled(const model::Qwen4ExpDesc& d) { return d.seqs > 1; }
// 0 with one request. The pages the pool starts with: d.pool_pages, else one request's context - with d.pool_seg a
// whole number of segments (rounded up).
uint32_t pool_pages(const model::Qwen4ExpDesc& d, uint32_t max_len);
// The most the pool grows to: pool_pages and every segment it may borrow (d.pool_borrow of d.pool_seg pages).
inline uint32_t pool_ceiling(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  return pool_pages(d, max_len) + d.pool_seg * d.pool_borrow;
}
// The pool's allocations on a device (Qwen4ExpPool holds one of each name): its QSA layers' (`kv`, `kv_scale`,
// `idx_keys`), the head's (`mtp_*`, its device only) and the page table; zeroed page by page when a request gives
// pages back (its rows below its written bound), never by a reset of the whole engine.
struct PoolSizes {
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t kv = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t kv_scale = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t idx_keys = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t mtp_kv = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t mtp_kv_scale = 0;
  [[=gs::kv, =gs::KeptOnReset("a request's reset zeroes the rows it wrote on the pages it gives back"),
    =gs::NotSnapshotted("save_kv / load_kv copy a request's positions through its page table")]]
  size_t mtp_idx_keys = 0;
  [[=gs::state, =gs::KeptOnReset("the host pool writes a request's entries before a step reads them"),
    =gs::NotSnapshotted("the host page pool rewrites the table")]]
  size_t page_table = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PoolSizes, SnapTensor>().empty(), gs::sizes_problem<PoolSizes, SnapTensor>());
// d.seqs > 1: the card's pool at pool_pages(d, max_len) (`pages`: at that many instead); `head` the MTP head's
// descriptor where the card holds it (its KV is one card's whole even on a tp card), null elsewhere. Every member one
// 64-byte line it does not use. Throws std::invalid_argument above kMaxSeqs requests.
PoolSizes pool_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                     const model::Qwen4ExpDesc* head = nullptr, uint32_t pages = 0)
  pre(pooled(d));
// The pool's rows of a layer (pool_ceiling x kKvPage: the layout leaves room for every page it may borrow) - its K, V
// and scales' row count; its keys' blocks a quarter.
inline uint32_t pool_rows(const model::Qwen4ExpDesc& d, uint32_t max_len) { return pool_ceiling(d, max_len) * kKvPage; }

// --- the pool's growth into the expert cache ---------------------------------------------------------------------
// The pool's tensors are reserved address ranges at its ceiling (runtime/kv_elastic.h): each is slices a page fills
// pool_page_bytes of - per QSA layer of the device its K and V, with --kv-cache int8 their scales, its indexer keys;
// then the head's (`head` as pool_sizes) - in that order (Qwen4ExpPool's slices).
std::vector<size_t> pool_page_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                    const model::Qwen4ExpDesc* head = nullptr);
// The driver's virtual memory page for an object of `bytes` - 64 KiB below 2 MiB, 2 MiB from there, as the B70's
// driver gives them; the planner's figure (the engine asks the driver, and refuses to start when it differs).
inline size_t vm_page(size_t bytes) { return bytes >= (size_t(2) << 20) ? size_t(2) << 20 : size_t(64) << 10; }
// A run's segment: its pages (runtime::seg_pages at vm_page over every device's slices - one card, or both tp cards
// with the head's on card 1; 0: none up to 64 pages) and its bytes on each device.
struct PoolSeg {
  uint32_t pages = 0;
  std::array<size_t, model::kQ4TpCards> bytes{};
};
PoolSeg pool_seg(const model::Qwen4ExpDesc& d, bool tp, bool mtp);
// The segments the pool may borrow from the expert cache of budget `b` (its cache already less the read-ahead ring),
// each `seg_bytes[r]` on device r: on every device the cache keeps its floor - the read-ahead ring's two buffers of
// one layer's every expert (the least a prompt chunk streams its experts through; one buffer without a prefill), or
// every expert where they all fit beside the rest of the plan (the segments then take only what is left over) - and
// no more than `want` segments (every request's KV at the cap). Each segment taken comes out of the cache before the
// ring (with_elastic).
struct ExpertBudget;
struct ElasticPlan {
  uint32_t segments = 0;
  std::array<size_t, model::kQ4TpCards> floor{};   // per device: the cache kept
  std::array<size_t, model::kQ4TpCards> bytes{};   // per device: the cache the segments take
};
ElasticPlan elastic_plan(const ExpertBudget& b, const std::array<size_t, model::kQ4TpCards>& seg_bytes, uint32_t want);
// `b` with `segments` of seg_bytes each out of every device's cache before its read-ahead ring is planned (the ring
// then streams the experts the smaller tier leaves on the host).
ExpertBudget with_elastic(ExpertBudget b, const std::array<size_t, model::kQ4TpCards>& seg_bytes, uint32_t segments);
// The scratch's per-layer row offsets at `rows` rows a layer (1 without the head, kVerifyRows with it).
inline size_t route_at_r(uint32_t layer, uint32_t rows) { return size_t(layer) * rows * kRouteWords * 4; }
inline size_t list_at_r(uint32_t qsa_index, uint32_t rows) { return size_t(qsa_index) * rows * kListRow * 4; }
inline size_t diag_at_r(uint32_t qsa_index, uint32_t rows) { return size_t(qsa_index) * rows * 2 * 4; }

// The lists' launches (the copies excluded, as device_launches):
//   verify at M on a device: device_launches' list at M rows - the GDN step is gdn_step_defer, and on the PLE layer
//     at M > 1 q4_ple_block's one launch is q4_pf_ple's three (+ 2) - and, on the last device, the head's KV pass over
//     the M rows (positions pos - 1 .. pos + M - 2: the head on (R_q, t_{q+1})): q4_mtp_norm, fc_embedding, fc_hidden
//     (one M = 4 GEMV a row: a row's 4 streams), q4_mtp_fuse, the attn side's gated residual (3), q||gate||k||v,
//     the indexer, attn_prep (the head's K / V), q4_qsa_prep (its tail ring and compressed keys) - 10 + M
//   draft step (the last device, M = 1): q4_mtp_norm, fc_embedding, fc_hidden, q4_mtp_fuse, the head's QSA layer
//     (q4_qsa_score / _select on step 0 and, under `fresh`, on every step) and MoE, its own final mixer, lm_head,
//     argmax x 2, the draft's probability x 2 (draft_prob.cl): 29 + (select ? 2 : 0); a dense head one fewer
//     (gate||up, prep_silu_mul, down for the MoE's 4)
//   the prefill's head pass on the last device a chunk: combine _Y_NN (the chunk's rows of R), then
//     over the head's rows (pos - 1 .. pos + C - 2; C - 1 rows from pos 0): q4_mtp_norm _PF, fc_embedding and
//     fc_hidden as bf16 slabs + pf_gemm (3 slabs each), q4_mtp_fuse, the attn side's gated residual (4), the k||v slab
//     of q||gate||k||v (one slab + pf_gemm), the indexer (2), pf_attn_prep_q16, q4_qsa_prep _PF, q4_qsa_ring: 1 + 25 at
//     Flash-Next's widths (the fc's, k||v and indexer slabs by the descriptor's widths - the 8-head indexer's 1152
//     columns are 2 slabs)
size_t verify_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t M)
  pre(M != 0 && M <= kVerifyRows);
size_t verify_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t M);
// The 16-row list (and an 8-row one, M = 5..8) on a device: the verify list's walk at M rows with two more MoE
// launches a layer (the schedule and the combine), with the head (`head`) its KV pass 10 + M on the last device; the
// QSA layers' and the PLE layer's ring writes move to the commit list: commit_device_launches - one q4_qsa_ring a
// QSA layer, q4_pf_ple_ring on the PLE layer's device, the head's q4_qsa_ring on the last. These counts are the walk's
// before its HC tails: a combine that runs in its source's launch (q4_hc_tail.h) is one fewer in the list.
size_t wide_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev,
                            uint32_t M = kWideRows, bool head = true)
  pre(M == kWideRows || (M > kVerifyRows && M <= kDfRows));
size_t commit_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev,
                              bool head = true);
size_t draft_launches(bool select, bool dense_head = false);
inline uint32_t mtp_prefill_rows(uint32_t pos, uint32_t C) { return pos == 0 ? C - 1 : C; }
size_t mtp_prefill_launches(const model::Qwen4ExpDesc& d, uint32_t pos, uint32_t C);
// The prefill's R rows for the head pass on the last device: bf16 [kPfC + 1][10240] (row 0 R_{pos-1}).
inline size_t mtp_prefill_R_bytes(const model::Qwen4ExpDesc& d, uint32_t rows = kPfC) {
  return size_t(rows + 1) * d.hc_n() * 2;
}

// --- prefix-cache snapshots --------------------------------------------------------------
// The STATE at position p is everything the next token reads that is not a per-position block:
// every GDN layer's recurrent state and its conv ring's rows of p - 3 .. p - 1 (gdn_step's window), the
// PLE layer's id history p - 1, p - 2 (q4_ple_gather's) and its conv rows p - 9 .. p - 1 (q4_ple_block's dilated
// taps read p - 9, p - 6, p - 3), and per QSA layer the open block's raw keys (positions 4 floor(p / 4) .. p - 1,
// at most 3: the tail ring's slots p % 8). The BLOCKS are per position: the QSA layers' K / V rows and the
// compressed keys of the complete blocks [begin / 4, floor(end / 4)). With the MTP head the state
// adds the head's open-block raw keys - the head runs one position behind (its KV at position q is the head on
// (R_q, t_{q+1}), so at main position p it holds positions [0, p - 1): its tail is 4 floor((p - 1) / 4) .. p - 2 -
// and R_{p-1}, the main model's pre-mixer 4-stream H of position p - 1 (the next draft step's and the next head
// pass's input: Qwen3.8's `hh` row, Engine::state_bytes); the blocks add the head's K / V and keys, last.
//
// The HOST layouts (every layer in layer order; the head last):
//   state  [GDN layers: fp32 state 3,145,728 B][GDN layers: conv rows p-3, p-2, p-1, 3 x 20,480 B]
//          [PLE ids p-1, p-2: u32 x 2 (EOS 248044 before 0)][PLE conv rows p-9 .. p-1: 9 x 20,480 B]
//          [QSA layers: raw keys 4 floor(p/4) .. p-1, padded to 3 rows of 256 B]
//          (mtp) [the head's raw keys 4 floor((p-1)/4) .. p-2, padded to 3 rows][R_{p-1}: 20,480 B]
//   kv     [QSA layers: K rows [begin, end) then V rows, 1024 B a row each][QSA layers: keys of blocks
//          [begin/4, floor(end/4)), 72 B each] (mtp) [the head's K, V, then its keys - last]
// 115,651,592 B of state at the real 48 layers (derived: 36 x 3,145,728 + 36 x 61,440 + 8 + 184,320 + 12 x 768;
// + 21,248 with the head) and 24,792 B a position of blocks (12 x (2048 + 18); + 2,066 with the head).
//
// A run is one contiguous range of one device allocation (`tensor`, `offset` into it), in host order:
//   Kv / IdxKeys / IdxTail / GdnState / ConvRing   the device's kv, idx_keys, idx_tail, gdn_state, conv_ring (offset
//                                                  from the allocation's start: the layer's slice + the row)
//   PleIds / PleRing   the device's `ple` allocation (the id ring at 0, the conv ring at kPleConvOff)
//   MtpKv / MtpIdxKeys / MtpIdxTail / MtpHidden   the head's (the last device): [K | V][max_len][512] bf16,
//                                                  [max_len / 4][128], [8][128], R_{p-1} [10240] bf16
//   GdnState with the MTP head: the engine replays the rows the last commit left into the state before save_state
//   reads it (flush); load_state clears them (Control::gdn_pend).
// `zero` runs are positions before 0: save_state writes the cold run's history to the host (zeros; the PLE ids as
// EOS 248044 - q4_ple_gather reads a missing predecessor as EOS), load_state copies the host's bytes back into
// those slots (the kernels never read them: every read of a position before 0 is masked by p >= q). `pad` runs are
// host-only filler (the tails' rows past the open block): zeros on save, nothing written on load.
// (SnapTensor, the runs' tensors, is declared before PersistentSizes: each sizes member names the tensors it holds.)
const char* snap_tensor_name(SnapTensor t);
struct SnapRun {
  SnapTensor tensor = SnapTensor::Kv;
  size_t offset = 0, bytes = 0;   // within the device allocation
  bool zero = false;              // positions before 0: the cold history on the host
  bool pad = false;               // host-only filler: no device range
};
inline constexpr uint32_t kSnapTailRows = 3;   // the open block's raw keys (idx_compress - 1)
size_t state_snapshot_bytes(const model::Qwen4ExpDesc& d, bool mtp);
// `begin` a multiple of 4 (the prefix cache's begin is a multiple of kBlock 2048): KV rows of [begin, end) and the
// keys of the complete blocks [begin / 4, floor(end / 4)).
size_t kv_snapshot_bytes(const model::Qwen4ExpDesc& d, uint32_t begin, uint32_t end, bool mtp)
  pre(begin <= end && begin % d.idx_compress == 0);
// kv_runs: begin <= end <= max_len, `begin` a multiple of 4.
std::vector<SnapRun> state_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t pos, bool mtp);
std::vector<SnapRun> kv_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                             uint32_t begin, uint32_t end, bool mtp);
// Several requests on the KV page pool: kv_runs' runs through a request's page table - the host layout of [begin, end)
// as kv_runs gives it over the pool's allocations (`rows` = pool_rows), each run cut where a page ends and placed at its
// page's rows (a page: kKvPage rows of K / V and scales, kKvPage / 4 blocks of keys). The MTP head's runs address the
// pool's mtp_* allocations. `pages`: the request's table, covering `end`; `rows` whole pages.
std::vector<SnapRun> paged_kv_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t rows,
                                   uint32_t begin, uint32_t end, bool mtp, const std::vector<uint32_t>& pages);
// The bytes of one device allocation a run addresses (the host test's simulated devices; the engine checks its
// own buffers against it): persistent_sizes' groups, the PLE state, and the head's (mtp_sizes).
size_t snap_tensor_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len, SnapTensor t);

// --- the DFlash drafter's rows (`--spec dflash`) -------------------------------------------
// Under `--spec dflash` the MTP head is not loaded: on the last device (beside the output head)
// the drafter's weights (loader::dflash_weight_bytes at its load format) and its buffers - the ring, the taps' rows,
// the RoPE table and the draft list's scratch, the whole of runtime::dflash::sizes - go into DevicePlan::drafter in
// place of the head's weights and MtpSizes. The verify rows (the scratch, gdn_pend, the PLE and indexer rows) are
// kDfRows: the 4-row verify lists and the 8-row ones. The drafter's bytes lower the expert budget's cache on its card.
// `dflash` is the drafter's descriptor (the loader arm holds it to kernels::dflash::kFlashNext); null = no drafter.
// The served form: the drafter's weights, the 2-bit copy of the int8 head its draft list scans (runtime::dflash::
// drafter_plan's candidate term), its buffers with the candidate rows, and the prompt's tap staging (df_staging_bytes).
size_t dflash_plan_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows, uint32_t max_len,
                         loader::DraftFormat f,
                         uint32_t rows = kernels::dflash::kM);   // its weights + buffers, the scratch at `rows`
// Whether several requests' steps draft in the drafter's batched pass: Qwen4-35B-A3B's drafter and Qwen3.8-Flash-Next's.
// Up to 16 requests (tp's 64-row list; one card holds at most kMaxSeqsCard).
inline bool rows_drafter(const model::Qwen4ExpDesc& d) {
  return (d.name == "qwen4-35b-a3b" || d.name == "qwen3.8-flash-next") && d.seqs <= kTpRows64 / kVerifyRows;
}
// The draft scratch's rows: beside several requests of the batched pass its widest list (runtime::dflash::seqs_rows -
// the int4 drafter's four blocks of 8, 32; eight blocks, 64, beside more than four requests), else the block's 8.
uint32_t df_draft_rows(const model::Qwen4ExpDesc& d, loader::DraftFormat f);
// Beside several requests (desc.seqs > 1) the drafter's further sessions: a session a further request (its ring, taps,
// control and readback: runtime::DrafterPlan::session at max_len) and the buffers' row tables and row taps
// (runtime::dflash::rows_sizes) - what TapDrafter::add_turn_sessions allocates. 0 with one request. plan() /
// tp_plan() add it to the drafter's term (under tp on card 0, beside the drafter's layers); the batched pass's wider
// draft scratch is dflash_plan_bytes' at df_draft_rows.
size_t dflash_seqs_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows, uint32_t max_len,
                         loader::DraftFormat f, uint32_t seqs);
// the prefill's tap staging on the drafter's device: the drafter's window of rows of [taps][hidden] bf16, and 256 rows
// past it that the projection at prefill width reads (its GEMM's rows up to n padded to 256: the last chunk's)
inline size_t df_staging_bytes(uint32_t hidden, uint32_t taps, uint32_t window) {
  return (size_t(window) + 256) * taps * hidden * 2;
}
// the staging's rows (df_staging_bytes' `window`) for a call of up to `seqs` requests: the grid point lies less than
// kRestoreGrid + kGridMargin rows before a prompt's end (`call_rows`: one card a pass, tp kTpPfChunks)
inline uint32_t df_staging_rows(uint32_t window, uint32_t seqs, uint32_t call_rows) {
  return std::max(window, most_staged_taps(window, seqs, kRestoreGrid + kGridMargin, call_rows));
}

// --- the planner ---------------------------------------------------------------------------------------
// One device's plan in memory_line()'s components: model = weights + RoPE; kv = KV + indexer keys + tails;
// decode_state = control + GDN state + conv ring + PLE state + the decode scratch (+ the tap with
// debug_tap) + the crossing under tp.
struct DevicePlan : MemoryComponents {
  uint32_t device = 0, first = 0, end = 0;   // its layers [first, end)
  size_t weights = 0, rope = 0, state = 0, scratch = 0, link = 0;
  bool mtp = false;                          // the MTP head's weights are in `weights` (the last device)
  bool dflash = false;                       // the DFlash drafter's weights and buffers are in `drafter` (the last device)
  bool whole = false;                        // the descriptor is the published 48 layers (not --layers N)
  // apply_tier: its layers' routed experts in VRAM / all of them, and the non-resident ones'
  // bytes (in pinned host memory, not in `weights`)
  uint32_t vram_experts = 0, routed_experts = 0;
  size_t host_experts = 0;
};
// `prefill`: each device's prefill scratch (prefill_state) in prefill_scratch, at
// `pf_rows` chunk rows.
std::vector<DevicePlan> plan(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                             bool int8_head, bool mtp, bool debug_tap = false, bool prefill = false,
                             uint32_t pf_rows = kPfC, const model::DFlashDesc* dflash = nullptr,
                             loader::DraftFormat df_format = loader::DraftFormat::Int8);
struct MixerSlabPlan {
  size_t bytes = 0, launches = 0;
};
// The four int4 mixer linears' slabs made at load, layers [first, end) of a device (Q4DevicePart::mixer_weights): bf16,
// or under the int8 pass the rotated int8 columns pf_requant_rot writes; `launches` the slab launches they save in a
// chunk of C rows (none for a linear pf_q4_direct runs: it reads the int4 words, not the slabs).
MixerSlabPlan mixer_slab_plan(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end, uint32_t C = 0);
std::array<size_t, model::kQ4TpCards> reserve_mixer_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                 std::vector<DevicePlan>& plan,
                                                 const std::array<size_t, model::kQ4TpCards>& capacity, size_t reserve);
// The hyper-connection slabs made at load, layers [first, end) of a device (the loader's Q4DevicePart::hc_slabs): each
// layer block's down slab and up hi||lo slab in bf16; `launches` the slab launches they save in a chunk walked past
// prefill::kPfSmallMaxRows rows (or row-split). Without them every such chunk unpacks both from the
// int8 form again. Reserved after the mixer slabs. The int8 pass can keep the up linear's column-scaled weights beside
// them.
MixerSlabPlan hc_slab_plan(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end, bool requant = true);
// The launches the resident hyper-connection slabs take out of a chunk's plan (prefill_device_launches): past
// prefill::kPfSmallMaxRows rows or row-split (`wide`) hc_slab_plan's; at fewer rows, with the up linear's int8 weights
// resident (`int8`), each block's down slab launches and the up's slab + pf_gemm pairs and fin, which q4_hc_up_act_i8
// and one pf_gemm_i8_HCFIN replace. The int8 pass takes that up-mix at every row count, so a row rounds alike in a
// chunk of any length (a prefix cache restore's short walk from a grid point against the same rows inside a longer
// chunk); with the bf16 slabs at most kPfShortRows rows (`short_rows`) the down slab launches and the up's slab +
// pf_gemm pairs, which one pf_gemm_small over the up's whole resident slab replaces.
size_t hc_resident_launches(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end, bool wide, bool int8,
                            bool short_rows = false);
std::array<size_t, model::kQ4TpCards> reserve_hc_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                              std::vector<DevicePlan>& plan,
                                              const std::array<size_t, model::kQ4TpCards>& capacity, size_t reserve);
// Each device's mixer and hyper-connection slab bytes in `plan` (those with a prefill scratch): what reserve_mixer_slabs
// and reserve_hc_slabs take where the room is there (the int8 pass's hyper-connection slabs with the up linear's int8
// copy). The planner takes them off the cards before the experts when it keeps the slabs resident.
std::array<size_t, model::kQ4TpCards> resident_slab_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                          const std::vector<DevicePlan>& plan);
// Whether every device's plan + reserve fits its capacity.
bool fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve);
// `--layers auto`: the largest N in [min_layers(d), d.layers] whose truncated model (layers [0, N), the final
// mixer, lm_head, with mtp the head) fits one card of `device_bytes` at max_len; 0 when not even N = min_layers(d)
// does.
uint32_t layers_that_fit(const model::Qwen4ExpDesc& d, uint32_t max_len, bool int8_head, bool mtp,
                         size_t device_bytes, size_t reserve, bool prefill = false,
                         const model::DFlashDesc* dflash = nullptr,
                         loader::DraftFormat df_format = loader::DraftFormat::Int8);
// The fewest layers a --layers N model runs: through the PLE layer (ple_layer + 1), or 1 without one.
uint32_t min_layers(const model::Qwen4ExpDesc& d);
// The truncated descriptor and the placement layers_that_fit plans: N layers on one card (`devices` 1; anything else
// throws).
model::Qwen4ExpDesc truncated(const model::Qwen4ExpDesc& d, uint32_t layers);
model::Q4Placement placement_for(const model::Qwen4ExpDesc& truncated, uint32_t devices);
// The largest multiple of kMaxLenQuantum, at most min(cap, 262144), whose plan + reserve fits every device
// (`--max-len auto`); 0 when not even min(kMinAutoMaxLen, cap) does.
uint32_t max_len_that_fits(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, bool int8_head, bool mtp,
                           const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve, uint32_t cap = 0,
                           bool prefill = false, const model::DFlashDesc* dflash = nullptr,
                           loader::DraftFormat df_format = loader::DraftFormat::Int8);
// Throws std::runtime_error naming the bytes, each device's capacity when the placement does not
// fit - the full model's refusal ("Qwen3.8-Flash-Next holds ~69 GB of weights at int4 g64 and two B70s
// ~62 GB: it runs whole only with expert-offload tier; use --layers N").
void require_fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve);
// "plan at max_len N (one card, layers [0, L)):" + one memory_line()-style line per device.
std::string describe(const std::vector<DevicePlan>& p, const model::Q4Placement& pl, uint32_t max_len,
                     const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve);

// --- the routed-expert budget ---------------------------------------------------------------------
// derived: what each device has left for ROUTED experts once everything else of the plan - the
// non-routed weights, RoPE, KV + indexer keys, state, decode (and with `prefill` the prefill) scratch, the crossing -
// and the reserve are placed. The MTP head's experts count as non-routed (proposal: resident).
// non_routed[dev] = plan(...)[dev].total() minus its layers' gate_up + down blocks (loader::q4_layer_bytes'
// experts()); cache[dev] = max(0, capacity - reserve - non_routed), and with `prefill` less the read ahead's two
// buffers (ring[dev]: pf_ring_buffer at the count a layer - the largest that leaves room for both). Devices past
// p.devices stay 0. The expert cache sizes from this function; offload_curve.py's projection reads budget_json's lines (qwen4exp_plan_test
// --budget-json FILE).
struct ExpertBudget {
  uint32_t max_len = 0, devices = 0;
  uint32_t pf_rows = kPfC;                       // the prefill scratch's chunk rows planned
  bool mtp = false, prefill = false, int8_head = false;
  model::Q4Forms forms;                          // the descriptor's
  std::array<size_t, model::kQ4TpCards> capacity{};     // the device_bytes it was given
  size_t reserve = 0;
  std::array<size_t, model::kQ4TpCards> non_routed{};   // per device: plan(...) minus its layers' gate_up + down blocks
  std::array<size_t, model::kQ4TpCards> cache{};        // max(0, capacity - reserve - non_routed - 2 x ring)
  std::array<size_t, model::kQ4TpCards> ring{};         // with `prefill`: each read ahead buffer (one layer's misses)
  std::array<size_t, model::kQ4TpCards> elastic{};      // the KV pool's segments out of the cache (with_elastic)
  std::array<uint32_t, model::kQ4TpCards> first{}, end{};
  uint32_t layers = 0, experts = 0, top_k = 0;
  size_t expert_bytes = 0;                       // one expert: gate_up + down blocks (2,611,200 B at int4 g64; the
                                                 // largest of any layer's - an int3 layer's are 1,996,800 B)
  size_t routed_total = 0;                       // layers x 512 x (1,740,800 + 870,400) at int4
  // a device's one expert in every one of its layers (layers x expert_bytes when every layer has one form): the
  // budget's count a layer is cache / this
  std::array<size_t, model::kQ4TpCards> per_count{};
  // per_count's int3 layers alone: fill_tier keeps those layers whole first (the CPU route computes int4 only)
  std::array<size_t, model::kQ4TpCards> per_count3{};
  // byte model per decode token (derived from loader::q4_layer_read_per_token - the projection reads
  // these, never a second formula): R = layers x top_k x expert_bytes; D = every layer's other reads + the final
  // mixer + lm_head (KV / indexer reads excluded: they scale with the context); an MTP draft step's read of the
  // resident head (its layer at top_k experts, fc, final mixer, lm_head).
  size_t read_routed = 0, read_non_routed = 0, read_mtp_step = 0;
  double f() const;                              // min(1, sum(cache) / routed_total): the resident fraction
};
ExpertBudget expert_budget(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                           bool int8_head, bool mtp, bool prefill,
                           const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve, uint32_t pf_rows = kPfC,
                           const model::DFlashDesc* dflash = nullptr,
                           loader::DraftFormat df_format = loader::DraftFormat::Int8);
// One line: {"max_len":..,"devices":..,"mtp":..,"prefill":..,"int8_head":..,"dense":"int4"|"bf16",..,"cache":[..],
// "f":..}.
std::string budget_json(const ExpertBudget& b);

// --- the expert tier ---------------------------------------------------------------------------
// Which routed experts of each layer live in VRAM (the layer's arena of whole experts, slots in id order) and which in
// pinned host memory (the layer's mirror, read in place by the expert kernels through the layer's table row). The MTP
// head's experts are always resident (they are not in the map).
struct ExpertTier {
  uint32_t layers = 0, experts = 0;
  std::vector<uint8_t> vram;                 // [layer][expert]: 1 = in the layer's VRAM arena
  std::string source;                        // how the residents were chosen (printed at startup)
  std::vector<uint16_t> rank;                // [layer][i]: the fill's order (the profile's, ties to the lower id); empty
                                             // for a test placement (B70_Q4_RESIDENT)
  std::vector<uint32_t> lend_counts;         // when set, rank the remaining experts across the device's layers
  std::vector<uint32_t> lend_order(uint32_t first, uint32_t n, const std::vector<uint8_t>& placed) const;
  bool resident(uint32_t l, uint32_t e) const { return vram[size_t(l) * experts + e] != 0; }
  uint32_t n_vram(uint32_t l) const;
  double host_fraction() const {
    return vram.empty() ? 0.0 : double(std::ranges::count(vram, 0)) / double(vram.size());
  }
  bool all() const;                          // every expert resident: today's layout
  size_t host_bytes(const model::Qwen4ExpDesc& d) const;   // the pinned mirror: the non-resident experts' blocks
};
ExpertTier all_resident(const model::Qwen4ExpDesc& d);
// The static fill. Each device's cache bytes (b.cache) over its layers, the same count a layer. With int3 layers (a
// partial int3 export) those take every expert first where the cache holds them all, and
// the int4 layers share the rest the same count a layer. In each layer the top n by `counts` ([>= d.layers][d.experts], the routing profile; ties to the lower id),
// by id when `counts` is null. `forced` (the test hook B70_Q4_RESIDENT; empty = the fill): "all", "none",
// "random:<f>:<seed>" (round(f x experts) a layer, seeded per layer), "adversarial" (the budget's count a layer, the
// profile's LEAST routed resident: its most routed read from the host) - throws on anything else.
ExpertTier fill_tier(const model::Qwen4ExpDesc& d, const ExpertBudget& b, const std::vector<uint32_t>* counts,
                     const std::string& forced = "");
// The plan with a tier: each device's weights (and model) less its layers' non-resident experts' blocks; a device
// that prefills (prefill_scratch) adds the read ahead's two buffers, each its layers' most misses (pf_ring_buffer).
void apply_tier(std::vector<DevicePlan>& p, const model::Qwen4ExpDesc& d, const ExpertTier& t);
// The decode projection (derived; the whole model's --max-len auto and chunk rule): a token reads the
// non-routed bytes and h of the routed ones from VRAM at kTierVramGbps and the rest from host memory at kTierHostGbps,
// one after the other (a kernel's host reads add to its VRAM time); h is the share of the
// profile's routes `t` keeps resident (without a profile: the resident fraction). Milliseconds a token. `cpu` (one card
// with --host-experts auto / cpu): the CPU computes a share of a step's misses while the card reads the
// rest, so the misses go at the two rates' sum. Not under tp: a card's half expert at one row costs the
// CPU more than PCIe there, so plain steps read every miss over the link.
inline constexpr double kTierVramGbps = 457.8;   // 77.6 % of the B70's 590 GB/s (Qwen3.8's decode)
inline constexpr double kTierHostGbps = 11.2;    // one expert read in place from pinned host memory (PCIe 3.0 x16)
inline constexpr double kTierCpuGbps = 32.6;     // an expert's bytes over the CPU's time for one row
double tier_decode_ms(const ExpertBudget& b, const ExpertTier& t, const std::vector<uint32_t>& prof, bool cpu = false);

// --- tensor parallel (`--parallel tp`) -----------------------------------------------------------------
// The crossings' device bytes on a card (Qwen3.8's runtime::tp::Layout at hidden 2560): for each of the two crossings -
// out_proj / o_proj's one slice (tp_out_layout), the MoE's 11 slots - its landing buffer (the peer writes it) and its
// send's and sum's counters; the state words; the MoE's slots fp32 [11][2560].
inline constexpr uint32_t kTpOutSlices = 4;   // kernels::qwen4exp::kTpOutS
// Qwen4ExpTpEngine::Card's own allocations beside its Qwen4ExpBuffers, one of each name (qwen4exp_tp_card.h) -
// the two crossings' landings and counters, the MoE's slots fp32 [11][rows][2560] (rows: kVerifyRows with the MTP head;
// the plan counted one row before), the state words, and on the card without the head its draft winner's Control.
// With the MTP head also the 16-row list's own two crossings (`_w`: landings laid out at 16 rows, their counters - both
// cards run the same lists in order, so the separate counters stay level): out_proj / o_proj's as the narrow one's, the
// MoE's the cards' fp32 partials [16][11][2560] as one row block of 11 x 2560 words.
struct TpCardSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]] size_t land_o = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]] size_t land_m = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_so = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_fo = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_sm = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_fm = 0;
  [[=gs::scratch]] size_t slots = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a step's first failure, read after its fence")]] size_t state = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each draft step writes its winner")]] size_t dctl = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]] size_t land_ow = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("a landing slot is read only in the step that filled it")]] size_t land_mw = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_sow = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_fow = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_smw = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("both cards' counters advance together; a restore keeps them")]] size_t ctr_fmw = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each take zeroes its word in the step that filled it")]] size_t rot_box = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<TpCardSizes, SnapTensor>().empty(), gs::sizes_problem<TpCardSizes, SnapTensor>());
// `rows`: the wide-form crossings' landing rows (kTpRows on the row card of the 32-row list)
TpCardSizes tp_card_sizes(const model::Qwen4ExpDesc& one, bool mtp, bool draft_ctl, uint32_t rows = kWideRows);
size_t tp_crossing_bytes(const model::Qwen4ExpDesc& one, bool mtp = false, bool draft_ctl = false,
                         uint32_t rows = kWideRows);
// out_proj / o_proj's landing layout: the send-folded gemm_sm's one slice, a chunk a work-group's 32 columns, at 16 rows
// (its _tp builds' TP_MROWS) - the plain step's and the verify lists' link, laid out as the wide lists' own.
tp::Layout tp_out_layout(const model::Qwen4ExpDesc& one);
// The MoE link's landing layout: the 11 slots' partials (q4_moe_down's chunks), or on a dense model its down's slices
// in out_proj's layout (the send-folded gemv's chunks: the MLP's crossing keeps its own link, as the MoE's).
tp::Layout tp_moe_layout(const model::Qwen4ExpDesc& one);
// a card's prefill beyond its scratch (prefill_sizes at the card's shapes): the two fold slots, fp32
// [2][2][kPfC][hidden] (a slot's slice r is card r's partial of a row-parallel unit), and the down GEMM's fp32 rows
// [tmax x 32][hidden] (qwen4exp_prefill.h, Q4TpPrefill). kTpPfChunks chunks in flight
// (prefill_pair_tp), each its fold slots, every chunk past the first its residual rows bf16 [kPfC][10240] and inject
// weights fp32 [kPfC][4]; and its selection rows of one QSA layer, u32 [kPfC][kListRow] (the indexer split by rows,
// below). Four, not two: the read ahead copies a layer's host experts once for all the chunks in flight, and the one
// copy engine carries those copies and every crossing; each copy serves 8192 rows. ~130 MB a chunk a card.
inline constexpr uint32_t kTpPfChunks = 4;
// the runs of those walks, a Control each: the last walk's second is the prompt's grid tail (Qwen4ExpTpEngine::prefill)
inline constexpr uint32_t kTpPfRuns = kTpPfChunks + 1;
// The passes of several requests' prompt runs in one call (Qwen4ExpTpEngine::prefill_runs): the runs in order, each
// pass up to `cap` rows. A run that does not fit the pass it starts in splits at the last multiple of kGdnChunk
// positions that does, its rest leading the next pass - the gated delta rule's sub-chunks count from a part's first
// position, so a part that starts off that grid rounds its rows apart from the same prompt prefilled alone; a run
// with a snapshot point (`snap`, 0: none) also splits there. A part ends off the grid only where its run ends, and a
// pass falls short of `cap` by less than kGdnChunk rows a run it hands on (the scheduler leaves that room). Empty: the
// runs do not fit `passes` passes.
struct TpPassRun {
  uint32_t pos, n, snap = 0;
  std::array<uint32_t, 4> snaps{};
  uint32_t n_snaps = 0;
};
struct TpPassPart {
  uint32_t k, pos, rows, row0;   // its run, its first position, its rows, its first row in the pass
};
inline std::vector<std::vector<TpPassPart>> tp_pass_parts(std::span<const TpPassRun> runs, uint32_t cap,
                                                          uint32_t passes) {
  std::vector<std::vector<TpPassPart>> parts(1);
  uint32_t fill = 0;
  for (uint32_t k = 0; k < runs.size(); ++k)
    for (uint32_t pos = runs[k].pos, end = runs[k].pos + runs[k].n; pos < end;) {
      uint32_t to = std::min(end, pos + (cap - fill));
      uint32_t next_snap = 0;
      if (runs[k].n_snaps > 0) {
        for (uint32_t s = 0; s < runs[k].n_snaps; ++s)
          if (runs[k].snaps[s] > pos && runs[k].snaps[s] < to) {
            next_snap = runs[k].snaps[s];
            break;
          }
      } else if (runs[k].snap > pos && runs[k].snap < to) {
        next_snap = runs[k].snap;
      }
      if (next_snap != 0)
        to = next_snap;
      else if (to < end)
        to = to / kGdnChunk * kGdnChunk;
      if (to <= pos) {   // no grid point inside the pass's room: the run leads the next pass
        if (parts.size() == passes) return {};
        parts.emplace_back();
        fill = 0;
        continue;
      }
      parts.back().push_back({k, pos, to - pos, fill});
      fill += to - pos;
      pos = to;
    }
  return parts;
}
size_t tp_prefill_bytes(const model::Qwen4ExpDesc& one, uint32_t rows = kPfC);
// The most routed rows the sort leaves for a chunk of C rows (hdr[1]'s bound: pf_tiles less the shared expert's rows).
inline uint32_t pf_routed_rows(const model::Qwen4ExpDesc& d, uint32_t C) {
  return (pf_tiles(d, C) - (C + kPfTm - 1) / kPfTm) * kPfTm;
}
// An int3 layer's MoE block in two parts on a tp card (prefill_pair_tp): what stays between them, byte offsets into the
// scratch's xg at a walk of `rows` rows, past the [rows][hc_n] fp32 rows the other chunks' gated residuals and the PLE
// block write there in between (they write h too). T = pf_tiles x 32 sorted rows: `h` the SwiGLU rows [T][moe_inter]
// (fp32 under q4_int3, else bf16); `hq` their int8 rows [T][moe_inter] then the scales [T][moe_inter / 64] (l0-int8);
// `send` the card's words of the rotation block that lies across the cut, u32 [T][64]. `end`: at most prefill_sizes'
// xg at the same rows.
struct PfRotKeep {
  size_t h = 0, hq = 0, send = 0, end = 0;
};
PfRotKeep pf_rot_keep(const model::Qwen4ExpDesc& card, uint32_t rows);
// The model has int3 layers and the two parts' rows fit the walk's xg (up to 8192 rows)
bool pf_rot_two_parts(const model::Qwen4ExpDesc& card, uint32_t rows);
// a tp card's prefill allocations beside its scratch (qwen4exp_tp_prefill.cc's Q4TpPrefillState::Dev), one of
// each name - in device memory both chunks' fold slots, the down GEMM's fp32 rows, the pair's second chunk's residual
// rows, inject weights and selection rows (tp_prefill_bytes), and on the head's card its pass's R rows and own rows at
// one card's widths (tp_plan's MTP prefill terms); in host memory (outside the plan) the chunks' Controls, row Controls,
// PLE Controls and the head's. Every one is written for a chunk before it is read.
struct TpPfDevSizes {
  [[=gs::scratch]] size_t fold = 0;
  [[=gs::scratch]] size_t yf = 0;
  [[=gs::scratch]] size_t H1 = 0;
  [[=gs::scratch]] size_t inj1 = 0;
  [[=gs::scratch]] size_t lists1 = 0;
  [[=gs::scratch]] size_t packed = 0;
  [[=gs::scratch]] size_t x1 = 0;
  [[=gs::scratch]] size_t route_rows = 0;
  [[=gs::scratch]] size_t ple_ring = 0;
  [[=gs::scratch]] size_t rot_box = 0;
  [[=gs::scratch]] size_t mtp_R = 0;
  [[=gs::scratch]] size_t mtp_part = 0;
  [[=gs::scratch]] size_t mtp_q16 = 0;
};
struct TpPfHostSizes {
  [[=gs::scratch]] size_t ctl = 0;
  [[=gs::scratch]] size_t rctl = 0;
  [[=gs::scratch]] size_t pctl = 0;
  [[=gs::scratch]] size_t hctl = 0;
};
static_assert(gs::sizes_problem<TpPfDevSizes, SnapTensor>().empty(), gs::sizes_problem<TpPfDevSizes, SnapTensor>());
static_assert(gs::sizes_problem<TpPfHostSizes, SnapTensor>().empty(), gs::sizes_problem<TpPfHostSizes, SnapTensor>());
// `head`: the card that holds the MTP head.
TpPfDevSizes tp_pf_dev_sizes(const model::Qwen4ExpDesc& one, uint32_t rows, bool head);
// The chunk's partial sums cross as int8 rows (runtime/prefill/tp_i8_sums.h): on `l0-int8` every chunk of
// Qwen4-35B-A3B. With B70_TP_I8_SUMS=1 on `l0` the chunks past 1024 rows (a shorter one's halves are fp32).
bool tp_i8_sums(const model::Qwen4ExpDesc& d, uint32_t C);
// a card's launches for them a chunk: each layer's two halves packed, and the two cards' added
inline size_t tp_i8_sum_launches(const model::Qwen4ExpDesc& d, uint32_t C) {
  return tp_i8_sums(d, C) ? size_t(4) * d.layers : 0;
}
// A fold slot under it, byte offsets of [rows][hidden] rows, `rows` the walk's: card r's half bf16 (a card holds its own
// there and, in the other's place, the two halves added), its int8 rows and their scales (fp32 [rows][hidden / 64]).
// 6.125 of the slot's 8 bytes a value and row.
struct TpI8Slot {
  size_t half[2], q[2], s[2];
};
TpI8Slot tp_i8_slot(const model::Qwen4ExpDesc& d, uint32_t rows);
// The indexer split by rows (qwen4exp_prefill.h, Q4TpPrefill::rctl): on a chunk with sparse rows and at least
// kTpSplitMin rows, card 0 scores and selects rows [0, tp_rows_cut(C)), card 1 the rest, and each sends its selection
// rows to the peer as their blocks alone (q4_qsa_pack / q4_qsa_unpack: 2 KB a row of the list's 8 KB; with no copy
// engine the whole rows) - the same kernels on fewer rows, so the lists are bitwise the replicated walk's. On a chunk
// from kTpSplitFrom positions on, or past kPfCWide rows. Narrower chunks take it from kTpSplitFrom on only: below it
// the split gains nothing, and with host experts its copies would compete for the copy engine.
inline constexpr uint32_t kTpSplitMin = 64, kTpSplitFrom = 32768;
inline bool tp_split_rows(uint32_t pos, uint32_t C) {
  return C >= kTpSplitMin && pf_dense_rows(pos, C) < C && (pos >= kTpSplitFrom || C > kPfCWide);
}
// A set of chunks in flight (prefill_pair_tp) whose walk takes the kernels' second binaries for "short" sets
// (kernels::variant_for): a walk of `rows` kPfC whose first chunk, C rows at position `pos`, holds fewer than
// kPfShortSetRows or starts at kPfShortSetPos or later - the few new ids behind a cached prompt. A wider walk takes each
// variant's own binary.
inline constexpr uint32_t kPfShortSetRows = 1024, kPfShortSetPos = 16384;
inline bool tp_short_set(uint32_t rows, uint32_t pos, uint32_t C) {
  return rows <= kPfC && (C < kPfShortSetRows || pos >= kPfShortSetPos);
}
// The most rows a card selects of a chunk of at most `rows` (tp_rows_cut's either side): the packed rows' pitch a chunk
inline uint32_t tp_packed_rows(uint32_t rows) { return rows / 2 + 128; }
// Past 1024 rows the cut is the multiple of 256 nearest C / 2 (the gated residuals' row split, tp_rsplit_rows: card
// 0's up-mix GEMM pads its M to whole 256-row tiles, so its rows must fill them; card 1's padding lands past C)
inline uint32_t tp_rows_cut(uint32_t C) { return C < 1024 ? C / 2 : (C + 256) / 512 * 256; }
// The rows of a split chunk whose selection card `rank` made: [first, second)
inline std::pair<uint32_t, uint32_t> tp_selected_rows(uint32_t C, uint32_t rank) {
  return rank == 1 ? std::pair{tp_rows_cut(C), C} : std::pair{0u, tp_rows_cut(C)};
}
// A tp card's launches beside the unsplit walk's each QSA layer of a split chunk (the crossing on the copy engine):
// q4_qsa_pack, q4_qsa_unpack and, where both cards' rows hold sparse ones, the attention's second launch (its own
// selection's rows before the wait for the peer's, the peer's after).
inline size_t tp_packed_launches(const model::Qwen4ExpDesc& d, uint32_t pos, uint32_t C) {
  size_t n = 0;
  const size_t each = pf_dense_rows(pos, C) < tp_rows_cut(C) ? 3 : 2;
  for (uint32_t l = 0; tp_split_rows(pos, C) && l < d.layers; ++l) n += d.is_qsa(l) ? each : 0;
  return n;
}
// Both cards hold the whole a||b, its columns card 0's a and b then card 1's (loader::q4_tp_layer): a card's first column
inline size_t tp_ab_col(const model::Qwen4ExpDesc& card, uint32_t rank) { return size_t(rank) * 2 * card.gdn_v_heads; }
// Where chunk x of C rows (at `rows` rows: pf_x_rows) holds card `rank`'s a||b rows of a GDN layer under l0-int8's row
// split, fp32 [C][kPfAbPitch]: the peer's rows of xf, which no fin writes. Byte offset from x
inline size_t tp_ab_at(const model::Qwen4ExpDesc& d, uint32_t rows, uint32_t C, uint32_t rank) {
  return pf_x_rows(d, rows).xf + (rank == 0 ? size_t(tp_rows_cut(C)) * d.hidden * 4 : 0);
}
// The PLE block under the row split (Q4TpPrefill::pctl): card 0 over its rows, card 1 over its rows and the
// kTpPleHalo before them - its first rows' conv reads the gated rows 3, 6 and 9 back, whose gather reads the ids 1 and 2
// back; the rows' H from card 0
inline constexpr uint32_t kTpPleHalo = 11;
inline uint32_t tp_ple_first(uint32_t C) { return tp_rows_cut(C) - kTpPleHalo; }
// A card's plan under `p.tp` (one DevicePlan per card): plan() over model::q4_tp_card(one, rank) at one card's
// placement - its halves of every layer, its halves of the KV (1 kv head) and of the GDN state (24 heads), the indexer
// keys and the PLE state whole, the decode (and prefill) scratch at the card's shapes - the embedding in host RAM, the final mixer and lm_head's vocabulary half on both, and with `mtp` the verify rows and GDN pending
// rows on both and the head whole where p.holds_mtp (its buffers, and the decode scratch at one card's widths there: the
// head's layer runs at one card's shapes); `link` the crossing. With `dflash` (the drafter in place of the head) the
// verify rows on both cards as with the head, and the drafter split in `drafter`: card 0 its layers, ring and buffers
// (dflash_plan_bytes less the head side and the staging), card 1 the full-vocabulary int8 head its rerank reads
// (tp_drafter_head_bytes), the head side (tp_drafter_split_head_bytes), the vocabulary halves' rows
// (tp_drafter_halves_bytes) and the prompt tap staging.
std::vector<DevicePlan> tp_plan(const model::Qwen4ExpDesc& one, const model::Q4Placement& p, uint32_t max_len,
                                bool int8_head, bool mtp, bool debug_tap = false, bool prefill = false,
                                uint32_t pf_rows = kPfC, const model::DFlashDesc* dflash = nullptr,
                                loader::DraftFormat df_format = loader::DraftFormat::Int8)
  pre(p.tp);
// a split drafter's head side on card 1 (dflash::DFlashDrafter::attach_split): the selector's codebooks and projection
// moved there and the head card's rows (x, candidates, cand / unary, hid) - its layers' card holds the rest of
// dflash_plan_bytes less these and the prompt tap staging (card 1's). Beside several requests the head card's rows are
// every session's (dflash_seqs_bytes is card 0's), at the batched pass's rows (df_draft_rows) on both cards.
size_t tp_drafter_split_head_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows,
                                   uint32_t max_len, loader::DraftFormat f);
// The drafter's target head under tp on card 1: the whole int8 head (both cards' vocabulary halves, rows and scales).
size_t tp_drafter_head_bytes(const model::Qwen4ExpDesc& one);
// The split draft's vocabulary halves on card 1 (dflash::DFlashHeadSide::halves): card 1's rows of the 2-bit candidate
// copy, its half's logits and tpart, and both halves' top 16 a row - at the draft scratch's `rows` (df_draft_rows).
size_t tp_drafter_halves_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows,
                               uint32_t max_len, loader::DraftFormat f, uint32_t rows = kernels::dflash::kM);
// The routed-expert budget under tp: expert_budget's fields with each card's cache over every layer, expert_bytes a
// half expert (1,305,600 B), routed_total both cards' halves of every expert (f() their mean), and the reads a card's
// (read_routed R / 2, read_non_routed its D: the hyper-connections, router, indexer and PLE whole, the rest halved).
ExpertBudget tp_expert_budget(const model::Qwen4ExpDesc& one, const model::Q4Placement& p, uint32_t max_len,
                              bool int8_head, bool mtp, bool prefill,
                              const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve,
                              uint32_t pf_rows = kPfC, const model::DFlashDesc* dflash = nullptr,
                              loader::DraftFormat df_format = loader::DraftFormat::Int8);
// Card `rank`'s resident experts: fill_tier over that card's cache alone - the same profile and rank order on both
// cards, so the smaller card's set is a prefix of the other's in every layer.
ExpertTier tp_fill_tier(const model::Qwen4ExpDesc& one, const ExpertBudget& b, uint32_t rank,
                        const std::vector<uint32_t>* counts, const std::string& forced = "")
  pre(b.devices == model::kQ4TpCards && rank < b.devices);
// A card's tp decode list (flash attention): one card's list (device_launches at Q4Placement::one) with tp_sum after
// out_proj / o_proj and q4_moe_finish after the down (both crossings' sends are wired into the linear before them:
// out_proj / o_proj's gemv, and the MoE's down): + 2 a layer. 875 at 48 layers (779 + 96). An int3 layer adds its
// two rotations (q4_rot_x, q4_rot_h): + 2.
size_t tp_device_launches(const model::Qwen4ExpDesc& one);
// a card's verify list at M rows - the decode list's with the PLE layer's q4_pf_ple at M > 1 (+2) and,
// on the head's card, the head's KV pass (10 + M), as one card's verify_device_launches adds them.
size_t tp_verify_launches(const model::Qwen4ExpDesc& one, uint32_t M, bool head)
  pre(M != 0 && M <= kVerifyRows);
// a card's 16-row list (and an 8-row one, M = 5..8): the decode list's walk plus, a layer, the MoE's plan (+1; the
// crossing is q4_moe_finish_mail in place of q4_moe_finish), the PLE block's gate and conv in place of the block (+1, no
// ring launch), and the head's KV pass at M rows on its card - before the HC tails, as wide_device_launches.
size_t tp_wide_launches(const model::Qwen4ExpDesc& one, uint32_t M, bool head)
  pre(M == kWideRows || (M > kVerifyRows && M <= kDfRows));
// The card without the head's half of a draft step's lm_head: the wait, the peer's x copied in, gemv_i8w, tp_argmax x 2,
// its half's draft_prob x 2.
inline constexpr size_t kTpDraftHeadLaunches = 5;
// Card `rank`'s resident fraction: the budget's count a layer over the layer's experts (min 1).
double tp_card_f(const ExpertBudget& b, uint32_t rank);

// --- the prompt pass's chunk rows --------------------------------------------------------------------------
// The spare VRAM is the expert cache, so the 4096-row chunk's larger scratch is experts out of VRAM: 1.0-1.2 GB a card
// at 32768 on one card (390-450 of 8,200-9,900 cached experts), 1.35-1.5 GB under tp. Most of it is lent back to the
// tier between prefills (Q4LendState: the working rows, the read ahead's
// buffers, tp's fold slots and down rows - pf_lend_bytes), so DECODE loses only the rest: the score, selection, route
// and diagnostic rows, H, the ids and the head pass's R rows - 0.38-0.52 GB a card at 32768 (145-197 experts),
// 0.40-0.57 under tp, more with the context (the score rows). The rule (no flag): under tp the wide chunk whenever the wide plan leaves every card an
// expert cache; on one card
// the wide chunk when the projected decode (tier_decode_ms over the
// residents decode sees - the budget's cache plus the lent bytes, filled in the profile's rank) is at most
// kPfWideDecodeBar slower than at kPfC, and the wide plan leaves every card an expert cache; else kPfC. Every expert
// resident at both: the wide chunk costs decode nothing. With uniform routes (no profile) it takes 4096 on one card;
// the routing profile beside the checkpoint decides at load.
inline constexpr double kPfWideDecodeBar = 0.01;
// The bytes of a device's prefill the tier borrows between prefills at `rows` (lend_regions, + the read ahead's two
// buffers of `ring` bytes; under tp, `tp_one` = the whole descriptor: + the pair's fold slots and down rows; past
// kPfC rows not under tp, + the prompt-only rows' tails - qwen4exp_prefill_engine.cc's lent regions).
size_t pf_lend_bytes(const model::Qwen4ExpDesc& c, uint32_t max_len, uint32_t rows, const model::Qwen4ExpDesc* tp_one,
                     size_t ring);
// tp's long scratch: 8192 rows (a host-expert copy serves 4 x 8192 ids), taken when host memory holds the experts it
// moves off the cards, else kPfCWide. One card's bf16 pass gains nothing from it and keeps kPfCWide; the
// int8 pass takes it on one card (one_card_chunk_choice).
inline constexpr uint32_t kPfCLong = 8192;
// up to this context: past it the 8192-row scratch (its score grid grows with max_len) takes more from the expert
// cache than the wider chunk returns
inline constexpr uint32_t kPfCLongMaxLen = 98304;
// the prompts (the uncached suffix) that walk the long scratch (tp's, or a --prefill-chunk past kPfCWide); shorter ones
// walk the rows they walk on a kPfCWide scratch, with its residents (the far tails' experts stay lent)
inline constexpr uint32_t kPfLongFrom = 32768;
// The chunk rows of a prompt of n ids from kPfLongFrom on: a quarter of n rounded up to whole kPfC, at least kPfCWide
// and at most the scratch's `rows`; under it at most kPfCWide.
inline uint32_t pf_long_chunk(size_t n, uint32_t rows) {
  if (n < kPfLongFrom || rows <= kPfCWide) return rows < kPfCWide ? rows : kPfCWide;
  const size_t q = (n + 3) / 4, c = (q + kPfC - 1) / kPfC * kPfC;
  return uint32_t(c < kPfCWide ? kPfCWide : c > rows ? rows : c);
}
struct PfChunkChoice {
  uint32_t rows = kPfC;
  uint32_t wide = kPfCWide;                      // the wide budget's rows
  uint32_t narrow = kPfC;                        // the narrow budget's rows
  double ms_narrow = 0, ms_wide = 0;             // the decode projection at kPfC / the wide rows (ms a token)
  std::array<size_t, model::kQ4TpCards> grow{};         // per card: the plan's bytes the wide chunk adds (the prompt pass's cost)
  std::array<size_t, model::kQ4TpCards> held{};         // per card: of those, what decode keeps out of the experts' reach
};
// `narrow` / `wide`: the budgets at kPfC (or a wide scratch's rows, to weigh the next one against it) / a wider scratch's rows (4096, 8192 or 16384: pf_wide_rows; expert_budget or tp_expert_budget - `tp_one` set - at the same
// length and placement form); `counts` the routing profile or null (id order, every expert alike).
PfChunkChoice pf_chunk_choice(const model::Qwen4ExpDesc& d, const ExpertBudget& narrow, const ExpertBudget& wide,
                              const std::vector<uint32_t>* counts, bool tp, bool cpu = false)
  pre(narrow.pf_rows >= kPfC && pf_wide_rows(narrow.pf_rows) == narrow.pf_rows && wide.pf_rows > narrow.pf_rows)
  pre(pf_wide_rows(wide.pf_rows) == wide.pf_rows && narrow.devices == wide.devices && narrow.max_len == wide.max_len);
// The widest prompt-pass scratch (kPfC, kPfCWide, 8192, kPfCMax) whose binaries `built` reports, every narrower one's
// too (kPfC always: prepare_prefill names a missing one). A shape set is built at fewer widths than Flash-Next
// (src/kernels/CMakeLists.txt's add_q4_shape_set), and the planner picks no wider.
// `tp`: a tensor-parallel card's list; `ple_bf16_scale`: the n-gram table's scale form (bf16: its staged gather too).
uint32_t pf_widest_built(const model::Qwen4ExpDesc& d, bool tp, bool ple_bf16_scale,
                         std::function_ref<bool(const std::string&)> built);
// The scratch rows an asked --prefill-chunk C past kPfC plans (pf_wide_rows), refused past `widest`.
uint32_t pf_asked_rows(uint32_t C, uint32_t widest);
// Budget `b` (its pf_rows) keeps every routed expert on the cards: fill_tier / tp_fill_tier leave none in host memory
// (no pinned mirror, no host expert route). `tp`: b is tp_expert_budget's.
bool all_resident(const model::Qwen4ExpDesc& d, const ExpertBudget& b, bool tp);
// --max-len auto's residency bound: the longest of floor, 2 floor, ... up to cap whose budget `at(len, rows)` keeps every
// routed expert on the cards (all_resident) at the prompt chunk the plan prefers, `rows` - a host expert is read over PCIe
// 3.0, far past the planner's 1 % slack. One request: the floor when only the kPfC-row chunk's scratch leaves them there (the
// chunk choice then takes kPfC rows); several share the pool, which grows into the expert cache instead. 0 otherwise.
uint32_t auto_resident_len(const model::Qwen4ExpDesc& d, uint32_t floor, uint32_t cap, uint32_t rows,
                           std::function_ref<ExpertBudget(uint32_t len, uint32_t rows)> at, bool tp);
// One card's chunk rows: kPfCWide as pf_chunk_choice picks it against kPfC; then, when `long_ok` and `widest`
// (pf_widest_built) reaches kPfCLong, kPfCLong when pf_chunk_choice takes it against kPfCWide's budget (decode within
// kPfWideDecodeBar of the 4096-row plan's, an expert cache left, no routed expert pushed off the cards). Prompts of
// kPfLongFrom ids or more walk it (pf_long_chunk), and no resident mixer / hyper-connection slab is given up for it:
// `slab_bytes(rows)` the bytes of both the plan at those rows keeps (the slabs take the VRAM the scratch leaves).
// `at(rows)`: the budget at the startup's length (expert_budget).
PfChunkChoice one_card_chunk_choice(const model::Qwen4ExpDesc& d, std::function_ref<ExpertBudget(uint32_t rows)> at,
                                    const std::vector<uint32_t>* counts, bool cpu, uint32_t widest, bool long_ok,
                                    std::function_ref<size_t(uint32_t rows)> slab_bytes);
// tp's chunk rows: kPfCMax (16384) when `widest` (pf_widest_built) reaches it, every routed expert stays on the cards
// at it (all_resident) and host memory holds what its tier leaves there, the projected decode is within kPfWideDecodeBar
// of the 8192-row scratch's and `slab_bytes(rows)` (the bytes of the resident mixer and hyper-connection slabs the plan
// keeps; null: not checked) does not fall; else pf_chunk_choice against kPfCLong's budget up to kPfCLongMaxLen when
// `host_fits` it and `widest` reaches it, else against kPfCWide's. A tp prompt of 65536 ids walks four 16384-row chunks
// (pf_long_chunk's quarter); a 32768-id prompt keeps its 8192-row walk, so two chunks overlap. `at(rows)`: the
// budget at the startup's length and placement form (tp_expert_budget).
PfChunkChoice tp_chunk_choice(const model::Qwen4ExpDesc& d, uint32_t max_len,
                              std::function_ref<ExpertBudget(uint32_t rows)> at,
                              std::function_ref<bool(const ExpertBudget&)> host_fits,
                              const std::vector<uint32_t>* counts, uint32_t widest = kPfCMax,
                              std::optional<std::function_ref<size_t(uint32_t rows)>> slab_bytes = {});

// Optional layer-sliced prefill stride (B70_PREFILL_LAYER_SLICE, default 0 = off).
// Parsed once at engine load: 0 (or empty/unset) disables slicing; 1..255 yields to decode every N layers.
inline uint32_t prefill_layer_slice() {
  const char* v = std::getenv("B70_PREFILL_LAYER_SLICE");
  if (!v || !*v) return 0;
  char* endp = nullptr;
  const unsigned long x = std::strtoul(v, &endp, 10);
  if (endp == v || *endp != '\0' || x >= 256)
    throw std::invalid_argument("B70_PREFILL_LAYER_SLICE must be an integer in 0..255, got '" + std::string(v) + "'");
  return uint32_t(x);
}

}  // namespace runtime::qwen4exp
