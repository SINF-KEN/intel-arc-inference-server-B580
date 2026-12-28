#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include "model/model_desc.h"
#include "runtime/gpu_state.h"

// The byte size of every runtime allocation that a model and a max_len decide, as
// device-free arithmetic (the max_len auto amendment). There is ONE
// source for each size: the buffer constructors in buffers.cc and int8.cc allocate
// exactly what these functions return, and runtime/memory_plan.h adds them up before
// anything is allocated. The planner keeps no copy of the formulas: a copy that differed
// would plan a context that does not fit.
//
// The constants the sizes are built from live here for the same reason: the buffer
// classes in buffers.h inherit them from the `*Dims` bases below, so
// `DecodeScratch::kAttnBlock` and `DecodeScratch::sizes()` are still spelled the way
// every call site has always spelled them, and this header needs no Level Zero.
namespace runtime {
namespace gs = gpu_state;

// the allocations runtime::Engine's snapshot (save_state / save_kv, the prefix cache's) reads. Each is claimed
// by exactly one sizes member's gpu_state::Snapshot annotation below; the live GDN state is whichever slot gdn_live
// names - PersistentBuffers::gdn_state, a state of MtpBuffers::gdn_spec, SlotBuffers::states or the drafter's slots.
enum class EngineSnap : uint32_t {
  KvK, KvV, GdnState, ConvRing, GdnSpec, HeadKvK, HeadKvV, HeadHidden, SlotStates, SlotRings, DrafterSlots
};
using EngSnap = gs::Snapshot<EngineSnap>;

// --- the KV cache's form --------------------------------------------------

// `--kv-cache bf16|int8`. bf16 stores the rows as computed. int8 is the
// `rotkv` scheme (src/common/kv8.h, src/kernels/kv8.cl): every K and V row
// rotated by the same 256-point Hadamard and stored as int8 with one fp16 scale per
// (position, kv head). `B70_KV_CACHE=bf16|int8` sets the default (read at each call,
// so a test can set it between engines; unset or empty is bf16; anything else throws), which is how the gate tests run the same binaries
// over the int8 cache; the CLIs pass their flag explicitly.
enum class KvCache { Bf16, Int8, Int4 };
inline constexpr KvCache kDefaultKvCache = KvCache::Bf16;   // until gates pass
KvCache default_kv_cache();
KvCache parse_kv_cache(const char* v);   // "bf16" | "int8"; throws std::runtime_error
const char* kv_cache_name(KvCache kv);

// One FA layer's cache, either form: the K and V rows, and at int8 their scales (null at
// bf16). Pointers only - device-free.
struct KvLayer {
  void* k = nullptr;
  void* v = nullptr;
  void* ks = nullptr;   // int8: fp16 bits [max_len][kv-heads]
  void* vs = nullptr;
  bool int8() const { return ks != nullptr; }
};

// The layout of ONE K (or V) allocation of `layers` FA layers - the main cache
// (PersistentBuffers::kv_k, fa_layers) or the MTP head's (MtpBuffers::kv_k, 1):
//
//   rows    [layers][max_len][kv_heads][256]   bf16 (2 B) or int8 (1 B)
//   scales  [layers][max_len][kv_heads]        fp16, int8 only, after EVERY layer's rows
//
// At bf16 the scale region is empty. At int8 a position of one layer is
// kv_heads x (256 + 2) B: 1032 B on Qwen3.8 against 2048.
struct KvLayout {
  KvCache form = KvCache::Bf16;
  uint32_t max_len = 0, kv_heads = 0, head_dim = 0, layers = 0;

  size_t row_bytes() const {   // one position of one layer's K (or V) rows
    return size_t(kv_heads) * head_dim * (form == KvCache::Int8 ? 1 : 2);
  }
  size_t scale_row_bytes() const { return form == KvCache::Int8 ? size_t(kv_heads) * 2 : 0; }
  size_t pos_bytes() const { return row_bytes() + scale_row_bytes(); }
  size_t layer_rows() const { return size_t(max_len) * row_bytes(); }
  size_t layer_scales() const { return size_t(max_len) * scale_row_bytes(); }
  size_t rows_offset(uint32_t layer) const { return size_t(layer) * layer_rows(); }
  size_t scales_offset(uint32_t layer) const {
    return size_t(layers) * layer_rows() + size_t(layer) * layer_scales();
  }
  size_t bytes() const { return size_t(layers) * (layer_rows() + layer_scales()); }
  // Layer `layer`'s pointers inside the K and V allocations at `k_base` / `v_base`.
  KvLayer layer(void* k_base, void* v_base, uint32_t layer) const;
  // a layer's pointers moved to position `base` - the rows by base rows, the scales by base scale rows - so
  // a kernel that indexes positions from the pointers it is given reads and writes [base, base + n) (a sequence
  // slot's KV range). base 0 is `l` itself.
  KvLayer at_base(KvLayer l, uint32_t base) const;
};
KvLayout kv_layout(uint32_t max_len, const model::ModelDesc& desc, uint32_t layers, KvCache kv);

// --- PersistentBuffers ---------------------------------------------------------------

// PersistentBuffers holds one allocation of each name; the annotations are its plan group, reset and snapshot.
struct PersistentSizes {
  [[=gs::state, =gs::zero_on_reset,
    =gs::NotSnapshotted("load_state writes gdn_live, gdn_pend, pos and n_active; the prefill after it the pending id")]]
  size_t control = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::GdnState}]] size_t gdn_state = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::ConvRing}]] size_t conv_ring = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::KvK}]] size_t kv_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::KvV}]] size_t kv_v = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<PersistentSizes, EngineSnap>().empty(), gs::sizes_problem<PersistentSizes, EngineSnap>());

struct PersistentDims {
  static constexpr uint32_t kConvRing = 32;   // ring depth >= M + 3 (the 16-row verify)
  // kv_k / kv_v are kv_layout(max_len, desc, fa_layers, kv).bytes() each.
  static PersistentSizes sizes(uint32_t max_len, const model::ModelDesc& desc,
                               KvCache kv = default_kv_cache());
};

// --- DecodeScratch -------------------------------------------------------------------

// DecodeScratch holds one allocation of each name.
struct DecodeScratchSizes {
  [[=gs::scratch]] size_t resid = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t ab_out = 0;
  [[=gs::scratch]] size_t norm_sumsq = 0;
  [[=gs::scratch]] size_t gdn_o = 0;
  [[=gs::scratch]] size_t attn_q = 0;
  [[=gs::scratch]] size_t attn_gate = 0;
  [[=gs::scratch]] size_t attn_part = 0;
  [[=gs::scratch]] size_t attn_out = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<DecodeScratchSizes, EngineSnap>().empty(),
              gs::sizes_problem<DecodeScratchSizes, EngineSnap>());

struct DecodeScratchDims {
  static constexpr uint32_t kM = 8;
  // the one-card wide verify list's rows (long prompt-lookup runs) - the row dimension the decode
  // scratch and one sequence's hh rows are sized for. Every other list (rows, TP, taps, drafts) stays at kM.
  static constexpr uint32_t kWideM = 16;
  // the one-card deep verify lists' rows (32 and 64): what one sequence's hh rows are sized for, and the
  // decode scratch on an engine that can build those lists (rows()); every other engine's scratch keeps kWideM.
  static constexpr uint32_t kDeepM = 64;
  // the row lists across sequences reach 32 rows (16 and 32 beside 2..8) on Qwen3.8 with a
  // proposer - the decode scratch of such an engine (rows()), its row tables, the rows' hh and tap rows.
  static constexpr uint32_t kWideRowsM = 32;
  // KV positions per `attn_decode` work-group. Decode attention v1
  // (attn.cl's attn_decode / attn_reduce) is the
  // test-only reference attn_v2_test grades v2 against (and attn_test grades it), at
  // max_len 4096 / 131072, and this is its block size. It is the ONE home for the number on the host: `attn_part`
  // below is strided by `max_len / kAttnBlock` blocks, capture.cc launches
  // `attn_decode` with exactly that many, and it is the `_B64` half of both
  // compiled variant names (`kernels::attn_decode_variant`), so a value here
  // that no compiled binary matches throws at capture instead of striding
  // `attn_part` at one size while the kernel writes it at another.
  //
  // **One home on the host, three in the tree - and the only thing binding them
  // needs a GPU.** The same 64 also lives in `src/kernels/CMakeLists.txt`
  // (`ATTN_BLOCK`, which compiles it into the kernel and into the binary's
  // name) and in `tests/kernels/attn_ref.h` (`attn_ref::kBlock`, which the
  // reference walks blocks with). Nothing checks the three against each other
  // at compile time: the guard is the missing-binary throw described above, and
  // that throw fires at CAPTURE - it needs a device, a loaded model and a
  // built kernel set, so a CPU-only build or a host-side review sees a
  // disagreement not at all. `kNormGroups` below has exactly the same shape
  // (here, CMake's `FOLD_G`/`NORM_G`, and `prep.cl`'s own `#define FOLD_G 20`
  // fallback).
  //
  // 64: a smaller block costs `attn_reduce` more than it saves in `attn_decode`, and doubles `attn_part`.
  static constexpr uint32_t kAttnBlock = 64;
  // decode attention v2's work-groups per kv head, TGT in
  // src/kernels/attn_v2.cl and `_T32` in its variant name. v2 walks a row of L keys in
  // blocks of max(64, roundup64(ceil(L / 32))) positions, so no row has more than 32
  // partials: v2 needs [24][32][M][258] floats whatever max_len is, which is how
  // `attn_part` is sized.
  static constexpr uint32_t kAttnV2Blocks = 32;
  // **prep_res_norm's two-stage grid**. Stage A
  // (`prep_res_fold`) runs this many work-groups over the hidden row and writes
  // one fp32 sum-of-squares each; stage B (`prep_norm_finish`) folds exactly
  // these, in ascending index order, into the rms. It is the ONE home for the
  // number: `norm_sumsq` below is sized from it, src/runtime/capture.cc
  // launches both grids from it AND puts it in both variant names
  // (`kernels::prep_res_fold_variant`), so a change here that no compiled
  // binary matches throws at capture instead of reducing the wrong count.
  //
  // 20 at kHidden = 5120 is one element per lane in a 256-lane work-group:
  // 320 subgroups against the single-work-group kernel's 16, which is the axis
  // a norm launch scales on.
  static constexpr uint32_t kNormGroups = 20;

  // the decode scratch's rows - kDeepM where the deep verify lists can be built (one sequence, the MTP head
  // bf16 KV, Qwen3.8's attention and delta-net shapes; the engine
  // also needs the int8 head), kWideM elsewhere. kWideRowsM for several Qwen3.8 sequences with a
  // proposer (`mtp`: the MTP head or a drafter), whose row lists reach 32 rows.
  static uint32_t rows(const model::ModelDesc& desc, bool mtp, KvCache kv, uint32_t seqs);
  static DecodeScratchSizes sizes(uint32_t max_len, const model::ModelDesc& desc, uint32_t rows = kWideM);
};

// --- PrefillScratch ------------------------------------------------------------------

// The eager members (what `PrefillScratch::bytes()` sums) and the four lazy ones, each
// at the size its accessor allocates on first use. Which lazy ones a session builds is
// a property of the backend and the attention path, not of this struct: see
// `prefill_lazy_bytes` in runtime/memory_plan.h.
// the lazy ones (the base) and the eager ones, PrefillScratch's allocations of these names. Every one is
// scratch: no prefill kernel reads what it has not written in that chunk.
struct PrefillLazySizes {
  [[=gs::scratch]] size_t slab = 0;
  [[=gs::scratch]] size_t pf_s = 0;
  [[=gs::scratch]] size_t pf_p = 0;
  [[=gs::scratch]] size_t kv8_raw = 0;   // exact, unscaled bf16 K/V for one layer
  [[=gs::scratch]] size_t pf_split = 0;  // the split flash's span partials for one sequence's deepest short chunk
};
struct PrefillScratchSizes : PrefillLazySizes {
  [[=gs::scratch]] size_t ids = 0;
  [[=gs::scratch]] size_t resid = 0;
  [[=gs::scratch]] size_t x = 0;
  [[=gs::scratch]] size_t partials = 0;
  [[=gs::scratch]] size_t ab_out = 0;
  [[=gs::scratch]] size_t norm_sumsq = 0;
  [[=gs::scratch]] size_t gdn_o = 0;
  [[=gs::scratch]] size_t mixer_out = 0;
  [[=gs::scratch]] size_t logits = 0;
  [[=gs::scratch]] size_t argmax_part = 0;
  [[=gs::scratch]] size_t gdn_xb = 0;
  [[=gs::scratch]] size_t gdn_seed = 0;
  [[=gs::scratch]] size_t gdn_g = 0;
  [[=gs::scratch]] size_t gdn_beta = 0;
  [[=gs::scratch]] size_t gdn_A = 0;
  [[=gs::scratch]] size_t gdn_A2 = 0;
  [[=gs::scratch]] size_t gdn_w = 0;
  [[=gs::scratch]] size_t gdn_u = 0;
  [[=gs::scratch]] size_t pf_q = 0;
  [[=gs::scratch]] size_t pf_attn = 0;
  [[=gs::scratch]] size_t pf_o = 0;
  [[=gs::scratch]] size_t pf_rowsum = 0;
  size_t eager() const { return gs::bytes(*this); }   // this struct's own members, not the lazy base's
};
static_assert(gs::sizes_problem<PrefillLazySizes, EngineSnap>().empty(),
              gs::sizes_problem<PrefillLazySizes, EngineSnap>());
static_assert(gs::sizes_problem<PrefillScratchSizes, EngineSnap>().empty(),
              gs::sizes_problem<PrefillScratchSizes, EngineSnap>());

// Qwen3.8's GDN heads: 16 / 48 on one card, 8 / 24 on a tensor-parallel one. Both run the prompt pass's bundled GDN
// forms (prefill::gdn_chunk).
bool prefill_gdn_bundle(const model::ModelDesc& desc);
// The prompt pass's GDN a||b on the dense GEMM (prefill::ab_on_gemm): Qwen3.8 at those heads.
bool prefill_ab_on_gemm(const model::ModelDesc& desc);
// the persistent pf_gemm B slabs of layers [first, last) - every GDN layer's a||b, bf16
// [hidden][pf_route_slab_pitch(N)] (PrefillScratch::gemm_slab; Qwen3.8 48 x 2.5 MiB). 0 when prefill_ab_on_gemm
// is false.
size_t route_slab_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last);

struct PrefillScratchDims {
  // the chunk's row count is a SESSION value, the chunk cap - kCDefault (2048
  // by default), kCMax (4096), kCLong (8192) or kCHuge (16384) - and every per-chunk buffer is sized by it. A site that
  // bounds a chunk asks the scratch it writes (PrefillScratch::chunk_cap(), Int8State::chunk_cap()).
  static constexpr uint32_t kCDefault = 2048;
  static constexpr uint32_t kCMax = 4096;
  static constexpr uint32_t kCLong = 8192, kCHuge = 16384;   // the wider caps (--prefill-chunk 8k, 16k)
  static constexpr uint32_t kGdnChunk = 64;          // the FLA intra-chunk size
  static constexpr uint32_t kNormGroups = DecodeScratchDims::kNormGroups;
  // The prompt flash attention's one span (prefill/attn.h kFoldSpan) and the most rows a split chunk has: the split's
  // partials (pf_split) hold every span of [0, max_len) for a chunk of kSplitMaxRows rows.
  static constexpr uint32_t kFoldSpan = 2048, kSplitMaxRows = 128;
  static_assert(kCDefault % kGdnChunk == 0 && kCMax % kGdnChunk == 0,
                "a chunk cap must be a whole number of 64-position GDN chunks");

  // Throws std::invalid_argument for a cap check_prefill_chunk_cap refuses.
  static PrefillScratchSizes sizes(uint32_t max_len, const model::ModelDesc& desc, uint32_t chunk_cap);
};

// the chunk caps a model may run. Throws std::invalid_argument unless `chunk_cap`
// is kCDefault, kCMax, kCLong or kCHuge.
void check_prefill_chunk_cap(const model::ModelDesc& desc, uint32_t chunk_cap);
// The cap a `--prefill-chunk C` width needs: 0 for C = 0 (nothing asked), kCDefault for
// C <= 2048, kCMax for C <= 4096, kCLong for C <= 8192, kCHuge for C <= 16384; above that, or a cap the model
// refuses, throws std::invalid_argument with the reason.
uint32_t prefill_chunk_cap_for(uint32_t chunk, const model::ModelDesc& desc);
// The cap an engine uses when nobody set one (Engine::set_prefill_chunk_cap):
// kCDefault. Only a test moves it, for its whole process (testing:: below, through the
// `--chunk-cap N` argument of tests/chunk_cap_arg.h) - how the gate tests run the same
// binaries at 4096. No CLI flag, server option or environment variable reaches it: the CLIs choose the cap
// themselves (cli/max_len.h).
uint32_t default_prefill_chunk_cap();
namespace testing {
// Test-only seam: kCDefault or kCMax, else std::invalid_argument. Never called by src/.
void set_default_prefill_chunk_cap(uint32_t cap);
}  // namespace testing

// --- MtpBuffers -------------------------------------------------------------

// MtpBuffers holds one allocation of each name. (deferred GDN rows and deep chain scratch were a
// `deep` term here with no MtpBuffers member: they are Engine's, EngineSizes below.)
struct MtpSizes {
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("draft() writes the head's pos, n_active and token")]]
  size_t hctl = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::GdnSpec}]] size_t gdn_spec = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::HeadKvK}]] size_t kv_k = 0;
  [[=gs::kv, =gs::zero_on_reset, =EngSnap{EngineSnap::HeadKvV}]] size_t kv_v = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::HeadHidden}]] size_t hh = 0;   // the snapshot holds row 0
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each draft chain writes it before reading it")]]
  size_t dh = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("each draft writes its row's entries before they are read")]]
  size_t logits = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<MtpSizes, EngineSnap>().empty(), gs::sizes_problem<MtpSizes, EngineSnap>());

struct MtpDims {
  static constexpr uint32_t kSlots = 4;   // M <= 4: K <= 3 drafts + the pending token
  static constexpr uint32_t kMaxK = kSlots - 1;
  // kernels::kGdnPendParityBytes and kGdnConvXLayerBytes (kernels/kernels.h; engine.cc holds them equal).
  static constexpr size_t kGdnPendParity = size_t{48} * (64 * (16 + 48) * 128 * 2 + 64 * 48 * 2 * 4);
  static constexpr size_t kGdnConvXLayer = size_t{48} * 10240 * 2;
  // the most GDN state slots a buffer may carry - a verify
  // list at M rows needs M slots, and DecodeScratchDims::kM = 8 bounds M.
  static constexpr uint32_t kMaxSlots = 8;
  // `kv`: the head's KV follows the main cache's form, one layer.
  // `slots`: the GDN state slots, kSlots for every engine; only
  // tools/probe/probe_mtp_steps' M = 5..8 lists ask for more (gdn_spec grows by one
  // gdn_state per slot). Must be in [kSlots, kMaxSlots].
  // `seqs`: the engine's sequence slots (SlotDims below; 1 = one request).
  // Each further sequence adds its kSlots GDN states to gdn_spec (after the
  // first sequence's kSlots - 1: sequence q's state k is GDN index q x kSlots + k, index 0 being
  // PersistentBuffers::gdn_state and index i > 0 gdn_spec's state i - 1 - the row lists' GDN
  // index) and its hh rows (hh_rows).
  // `pending`: every list keeps the sequences' delta-net rows pending (runtime::Engine on EngineDims::deferred's
  // shapes, a tensor-parallel card): no state past each sequence's state 0 is read, so no gdn_spec - the further
  // sequences' state 0 is SlotBuffers::states (SlotDims' `mtp` false) and a snapshot stages in
  // EngineSizes::snap_stage.
  static MtpSizes sizes(uint32_t max_len, const model::ModelDesc& desc, KvCache kv = default_kv_cache(),
                        uint32_t slots = kSlots, uint32_t seqs = 1, bool pending = false)
    pre(slots >= kSlots && slots <= kMaxSlots)
    pre(seqs >= 1 && (seqs == 1 || slots == kSlots));   // the body asserts seqs <= SlotDims::kMaxTpSeqs (below)
  // a tensor-parallel card's - no GDN state slots (`pending`: TpEngine reads each sequence's state 0 alone), the
  // head's KV layer at the head's own (`head`: the one-card descriptor - the MTP head is whole on each card); `seqs`
  // as sizes' (a TpEngine's sequence slots).
  static MtpSizes tp_sizes(uint32_t max_len, const model::ModelDesc& card, const model::ModelDesc& head, KvCache kv,
                           uint32_t seqs = 1);
  // MtpBuffers::hh's rows. One sequence: kM + 1 (row 0 = h_{pos-1}, rows 1..M the
  // verify rows' hidden). `seqs` > 1: each sequence's kM + 1 rows (sequence q's from row
  // q x (kM + 1)), then the row lists' saved hidden rows (kWideRowsM since the rows'
  // post-final-norm `x`), the head's input rows (kWideRowsM, gathered from the two regions before by
  // embed_gather) and the row draft list's chain rows (kM: runtime::build_draft_rows' dh).
  static uint32_t hh_rows(uint32_t seqs);
};

// --- the sequence slots of one card ----------------------------------------------
//
// An engine with `seqs` > 1 sequence slots (the memory an asked --max-len leaves
// becomes 32768-position slots) holds ONE KV allocation at the slots' summed positions (slot q is
// a position range of it, from its KV base), and per slot beyond the first a GDN state group, a
// conv ring and control blocks. What PersistentBuffers / MtpBuffers do not already hold,
// SlotBuffers (buffers.h) allocates, sized here:
//
//   states    without MTP: the fp32 GDN states of slots 1..seqs-1, one whole-model state each
//             (with MTP they are MtpBuffers::gdn_spec's: MtpDims::sizes' `seqs`; on the pending rows - one card's
//             Qwen3.8, a tp card - they are here with either proposer, `mtp` false: the lists read each slot's state
//             0 alone)
//   rings     the bf16 conv rings of slots 1..seqs-1, one whole-model ring each
//   controls  shared memory: slots 1..seqs-1's Control (and with MTP their head's), the row
//             lists' Control, head Control and gather Control, the row draft list's head Control,
//             and their three row tables
//   pages     the page table (below): one u32 a KV page of every slot, device memory
//
// The slots' KV in pages (pool): every slot's full-attention KV - the main cache's layers
// and the MTP head's - is pages of kKvPage positions. Slot q's region of the table is kv_pages(cap) entries from its
// base (a multiple of kKvPage), and the table maps them to the pool's pages: position p of slot q is row
// table[base_q / kKvPage + p / kKvPage] x kKvPage + p % kKvPage of every FA layer (KvLayout's rows and scales). The
// kernels look a page up once per kKvPage keys. 2048 is the prefill chunk and the prefix cache's snapshot stride. One
// slot has no table.
inline constexpr uint32_t kKvPage = 2048;
inline constexpr uint32_t kv_pages(uint32_t len) { return uint32_t((uint64_t(len) + kKvPage - 1) / kKvPage); }
// SlotBuffers holds one allocation of each name.
struct SlotSizes {
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::SlotStates}]] size_t states = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::SlotRings}]] size_t rings = 0;
  [[=gs::state, =gs::zero_on_reset, =gs::NotSnapshotted("load_state writes the slot's Control fields")]]
  size_t controls = 0;
  [[=gs::state, =gs::KeptOnReset("the engine writes the page table and the page pool keeps it"),
    =gs::NotSnapshotted("the pool's table, not a session's state")]]
  size_t pages = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<SlotSizes, EngineSnap>().empty(), gs::sizes_problem<SlotSizes, EngineSnap>());
struct SlotDims {
  static constexpr uint32_t kMaxSeqs = 8;         // the sequences of one card
  // the sequences of a tensor-parallel pair (runtime::TpEngine): the 16-row list holds a row of each, and each card
  // holds half of every sequence's KV
  static constexpr uint32_t kMaxTpSeqs = 16;
  // At seqs = 1 the row lists' Control and tables beside a page table of `kv_pages` entries, or without one nothing. `seqs` in [1, kMaxTpSeqs] (one card's engine holds kMaxSeqs). `kv_pages`: the page table's entries -
  // every sequence's table as long as the per-request cap, runtime::pool_table_pages. Without MTP a further slot holds one GDN state (
  // beside a drafter too - its committed rows stay pending, EngineSizes::gdn_pend).
  static SlotSizes sizes(const model::ModelDesc& desc, uint32_t seqs, bool mtp, uint32_t kv_pages = 0)
    pre(seqs >= 1 && seqs <= kMaxTpSeqs);
  // Byte offsets inside SlotBuffers::controls (a Control is 128 B, a row table 256 B).
  static size_t control_at(uint32_t seqs, uint32_t seq)        // slot seq's Control
    pre(seq >= 1 && seq < seqs);
  static size_t head_control_at(uint32_t seqs, uint32_t seq)   // its head's Control (MTP)
    pre(seq >= 1 && seq < seqs);
  static size_t rows_control_at(uint32_t seqs);       // the row lists' Control
  static size_t rows_head_control_at(uint32_t seqs);  // the row lists' head Control (MTP)
  static size_t gather_control_at(uint32_t seqs);     // the head's input gather (MTP)
  static size_t draft_control_at(uint32_t seqs);      // the row draft list's head Control (MTP)
  static size_t rows_table_at(uint32_t seqs);         // runtime::BatchRowTable, the main rows
  // the main rows' TreeRow of a list of draft trees, in the allocation the card already takes over for the row table
  static size_t tree_table_at(uint32_t seqs);
  static size_t head_table_at(uint32_t seqs);         // the head's rows (MTP)
  static size_t draft_table_at(uint32_t seqs);        // the row draft list's head rows (MTP)
};
// --- a tap drafter's verify state (DFlash) --------------------------------------
//
// With a drafter (runtime/tap_drafter.h) the Engine's verify lists run up to M = 8 rows (K <= 7 drafts + the
// pending id), so the GDN state needs 8 slots: slot 0 is PersistentBuffers::gdn_state, gdn_spec_bytes() the
// other 7 (one gdn_state each, slot-major - MtpBuffers::gdn_spec's layout at 8 slots). Prefill stages the taps
// of a chunk's rows inside the drafter's window: bf16 [chunk_cap][taps][hidden] (prefill_taps_bytes), allocated on
// the first prefill of an engine with a drafter.
struct TapVerifyDims {
  static constexpr uint32_t kSlots = 8;
  static size_t gdn_spec_bytes(const model::ModelDesc& desc);
  static size_t prefill_taps_bytes(const model::ModelDesc& desc, uint32_t n_taps, uint32_t chunk_cap);
};

// --- Engine's own allocations -----------------------------------------------
//
// runtime::Engine's buffers outside the groups above (EngineBuffers, buffers.h), sized here so the planner and the
// engine read one formula (an allocation is made exactly when its size is not 0):
//   tap       debug_resid's residual copy, bf16 [layers][1][hidden] (capture.cc's kCapM = 1)
//   df_slots  one sequence beside a drafter: on the shapes gdn_step's DEFERRED build exists for (deferred(), Qwen3.8)
//             its verify lists, the 16-row list and the draft tree's (TapDrafter::tree_scratch) read no GDN slot, so
//             only a mid-prompt snapshot's staging - the GDN state, the conv ring and the drafter's ring
//             (Engine::state_bytes; `drafter_ring` its TapDrafter::ring_bytes); elsewhere its 7 more GDN states
//             (TapVerifyDims::gdn_spec_bytes). None with several sequences
//   snap_stage  the MTP head on deferred()'s shapes (Qwen3.8), one for every sequence: its lists read no GDN slot
//             (MtpDims::sizes' `pending`), so a mid-prompt snapshot stages here - the GDN state, the conv ring and hh
//             row 0 (Engine::state_bytes), then the head's KV row, K and V (Engine::save_kv). One prefill runs at a
//             time and waits for the last hook's copies before the next hook (Engine::snap_wait), so no two
//             snapshots share it at once
//   gdn_pend  a sequence with a proposer (the MTP head or a drafter; each of several, sequence s at s x
//             gdn_pend / sequences) on a shape gdn_step's DEFERRED build exists for
//             (kernels::gdn_defer_built: Qwen3.8's): the pending GDN rows, two parities of
//             kernels::gdn_pend_parity_bytes (verify-cost-m8)
//   gdn_x, conv_x  the deep verify lists' chain scratch - one sequence with the MTP head on Qwen3.8's GDN
//             shapes over the bf16 cache (DecodeScratchDims::rows'
//             kDeepM); a GDN state and the conv rows 16.. (kernels::gdn_conv_x_layer_bytes at the model's conv
//             channels a layer). The engine makes them on its first capture of those lists (the int8 head's:
//             Engine::capture_wide); the plan counts them where they can be.
struct EngineSizes {
  [[=gs::scratch]] size_t tap = 0;
  [[=gs::state, =gs::zero_on_reset, =EngSnap{EngineSnap::DrafterSlots}]] size_t df_slots = 0;
  [[=gs::scratch]] size_t snap_stage = 0;
  [[=gs::state, =gs::KeptOnReset("read only after a commit set Control::gdn_pend, which reset clears"),
    =gs::NotSnapshotted("save_state replays them into the state first; load_state clears Control::gdn_pend")]]
  size_t gdn_pend = 0;
  [[=gs::scratch]] size_t gdn_x = 0;
  [[=gs::scratch]] size_t conv_x = 0;
  // the word the verify lists' gated head kernels read (head_gate.h), shared, written by Engine::verify
  // before every replay - Qwen3.8 with a proposer, 64 B (one cache line), whatever the slots.
  [[=gs::scratch]] size_t head_gate = 0;
  size_t total() const { return gs::bytes(*this); }
};
static_assert(gs::sizes_problem<EngineSizes, EngineSnap>().empty(), gs::sizes_problem<EngineSizes, EngineSnap>());
static_assert(gs::snapshot_problem<EngineSnap, PersistentSizes, DecodeScratchSizes, MtpSizes, SlotSizes, EngineSizes>()
                  .empty(),
              gs::snapshot_problem<EngineSnap, PersistentSizes, DecodeScratchSizes, MtpSizes, SlotSizes, EngineSizes>());
struct EngineDims {
  // `seqs` the engine's sequence slots; `mtp` / `drafter` its proposer; `debug_tap` Engine's debug_resid;
  // `drafter_ring` the drafter's ring (a snapshot's tail, df_slots above).
  static EngineSizes sizes(const model::ModelDesc& desc, KvCache kv, uint32_t seqs, bool mtp,
                           bool drafter, bool debug_tap = false, size_t drafter_ring = 0);
  // the GDN shapes gdn_step's DEFERRED build exists for at one card (kernels::gdn_defer_built names): Qwen3.8's.
  static bool deferred(const model::ModelDesc& desc);
};

// Where the verify list copies each tap: for every site s in [0, layers] the indices t into `layers` whose
// tapped layer is s - 1 - copied after the input fold of layer s (layer s - 1's output), or for s == layers
// after the final norm's fold (the last layer's output). Throws std::invalid_argument unless `layers` is
// non-empty, strictly ascending and every entry < desc.layers. Host only (tests/runtime/dflash_engine_host_test).
std::vector<std::vector<uint32_t>> tap_sites(const model::ModelDesc& desc, const std::vector<uint32_t>& layers);

// The most runs one prompt pass carries (Engine::prefill_runs): every request of the largest server.
inline constexpr uint32_t kMaxPassRuns = SlotDims::kMaxTpSeqs;
// ... and its parts: a run with a snapshot point inside is two, its state copied between them.
inline constexpr uint32_t kMaxPassParts = 2 * kMaxPassRuns;
// `Engine::prefill`'s MTP hidden rows, bf16 [chunk_cap + 1][hidden],
// allocated on the first prefill of an engine that carries the head.
size_t mtp_prefill_hidden_bytes(const model::ModelDesc& desc, uint32_t chunk_cap);
// Engine's own prefill allocations (EnginePrefillBuffers, buffers.h), made on the first prefill that needs
// each: the MTP head's hidden rows (mtp_prefill_hidden_bytes; row 0 carries the last chunk's row into the next - a
// restore's prefill starts again from the head's hh row 0) and a drafter's tap staging (TapVerifyDims::
// prefill_taps_bytes; written for the chunk's rows before they are projected).
// A prompt pass of several runs (Engine::prefill_runs) holds one more MTP hidden row a part (each part's row 0 is its
// own h_{pos-1}), and without the head one normed head row a run (head_rows).
struct EnginePrefillSizes {
  [[=gs::scratch]] size_t mtp_hid = 0;
  [[=gs::scratch]] size_t df_taps = 0;
  [[=gs::scratch]] size_t head_rows = 0;
};
static_assert(gs::sizes_problem<EnginePrefillSizes, EngineSnap>().empty(),
              gs::sizes_problem<EnginePrefillSizes, EngineSnap>());
EnginePrefillSizes engine_prefill_sizes(const model::ModelDesc& desc, uint32_t chunk_cap, bool mtp, uint32_t n_taps);

// --- prefill::Int8State (the h8 path) ----------------------------------------

// The three scratch buffers Int8State's constructor allocates for its `max_k` (the
// MLP intermediate: down's K), and - separately, because they are built per weight
// on first use - the rotated column scales: ws and 1/ws, fp32 [N] each, for every
// h8 linear of every layer (lm_head excluded: it is never an h8 linear). Both are
// what `Int8State::bytes()` counts. The per-K sign tables (`signs_f32`, `sign_bits`:
// K x 4 + K / 8 bytes for each of the 3-4 distinct K, ~0.1 MB) are NOT in bytes() and
// so are not here either; they are inside the reserve (memory_plan.h).
//
struct Int8ScratchSizes {
  size_t xq, xs, w8;
  size_t total() const { return xq + xs + w8; }
};
Int8ScratchSizes int8_scratch_sizes(uint32_t max_k, uint32_t chunk_cap);   // xq / xs: chunk_cap rows (2048 to 16384)
size_t int8_scale_bytes(const model::ModelDesc& desc);
// the same for layers [first, last) only - one pipeline stage's linears, which is
// what that device's Int8State holds (int8_scale_bytes(desc) is the whole range).
size_t int8_scale_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last);
// The `max_k` Engine::prepare_prefill builds Int8State with: the widest int4 K the h8
// walk runs - the MLP intermediate (down's K).
uint32_t prefill_int8_max_k(const model::ModelDesc& desc);
inline uint32_t int8_padded_k(uint32_t K) { return (K + 1023) / 1024 * 1024; }

}  // namespace runtime
