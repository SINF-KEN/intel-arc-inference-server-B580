#pragma once
#include <cstdint>
#include <map>
#include <memory>
#include <vector>
#include "l0/context.h"
#include "l0/memory.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"

namespace l0 {
class CmdList;
}

namespace runtime {

// The decode step's allocations, split three ways
// **without moving one byte of decode's**:
//
//   PersistentBuffers - everything that survives a token boundary and is SHARED
//                       between the captured decode list and the prefill path.
//   DecodeScratch     - decode's per-step scratch, sized by kM = 8.
//   PrefillScratch    - the prefill path's per-chunk scratch, sized by its chunk cap.
//
// `DecodeBuffers` is a **view** over the first two: `capture.cc`'s 129 `res_norm`
// sites and its 17 buffer bindings read its public fields. Its `(ctx, max_len)`
// constructor OWNS both groups.
//
// **`PrefillScratch` is allocated lazily**, on the first
// `Engine::prefill()`: a decode-only Engine holds none of it.
//
// **The sizes come from runtime/buffer_sizes.h** (max_len auto): each
// struct inherits its constants and a static `sizes(max_len, desc)` from a `*Dims`
// base there, and its constructor allocates exactly what `sizes()` returns - the one
// formula the memory planner (runtime/memory_plan.h) adds up before allocating.

// Everything that survives a token boundary. Layouts are decode's, unchanged.
// kConvRing = 32 (ring depth >= M + 3; 32 now): PersistentDims.
struct PersistentBuffers : PersistentDims {
  // per-layer state is sized from the model descriptor (gdn_layers,
  // fa_layers); there is no default - a caller has to say which model.
  // `kv` is the KV cache's form (`--kv-cache`); kv_k / kv_v are laid out by
  // `kv_lay` (runtime/buffer_sizes.h KvLayout).
  // `control_kind`: the Control's memory (shared; tensor parallel: device memory with a host copy, TpEngine::Card)
  PersistentBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                    KvCache kv = default_kv_cache(), l0::MemKind control_kind = l0::MemKind::Shared);

  l0::Mem control;        // shared (tp: device), sizeof(Control)
  // the widths are the descriptor's; the brackets give Qwen3.8's.
  l0::Mem gdn_state;      // fp32 [gdn_layers][v-heads 48][128 k][128 v] = 150.99 MB (Qwen3.8: 48)
  l0::Mem conv_ring;      // bf16 [gdn_layers][16][conv dim 10240]       = 15.73 MB (Qwen3.8)
  l0::Mem kv_k, kv_v;     // bf16 [fa_layers][max_len][kv-heads 4][256] each = 536.87 MB each @16384 (Qwen3.8: 16)
                          // int8: [fa_layers][max_len][4][256] int8 + [fa_layers][max_len][4] fp16
  uint32_t max_len;
  KvLayout kv_lay;        // the form and the layout of kv_k / kv_v (fa_layers layers)

  size_t bytes() const;
  // The five fills Engine::reset() does, in the order the constructor does
  // them. It is one place, so "reset writes exactly what construction wrote"
  // is a property of the code rather than of two lists agreeing.
  // the KV only at positions [0, kv_end) of every layer (and at int8 their
  // scales) - Engine::reset passes the positions written since the last zero; the
  // rest is still zero, so the bytes match a whole fill.
  void zero(l0::CmdList& imm, uint32_t kv_end = UINT32_MAX);

 private:
  // The public constructor delegates here with sizes(max_len, desc, kv).
  PersistentBuffers(l0::Context& ctx, uint32_t max_len, const PersistentSizes& s,
                    const KvLayout& kv, l0::MemKind control_kind = l0::MemKind::Shared);
};

// Decode's per-step scratch. Field names, sizes and allocation order unchanged.
struct DecodeScratch : DecodeScratchDims {
  // kM, kAttnBlock, kAttnV2Blocks and kNormGroups - each with the measurement that
  // chose it - are DecodeScratchDims's (runtime/buffer_sizes.h).
  DecodeScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t rows = kWideM);

  // hidden, head counts and widths are the descriptor's (Qwen3.8 in brackets).
  l0::Mem resid;          // bf16 [M][hidden 5120]
  l0::Mem x;              // bf16 [M][max(intermediate, 2 x hidden)]  (prep output; Qwen3.8 17408)
  l0::Mem partials;       // fp32 [max S][M][max N] (Qwen3.8 [8][M][34816]) = 8.91 MB
  l0::Mem ab_out;         // fp32 [M][128]    (a||b GEMV output, S=1)
  l0::Mem norm_sumsq;     // fp32 [kNormGroups][M] (prep_res_fold -> prep_norm_finish)
  l0::Mem gdn_o;          // fp32 [M][48][128] (gdn_step output, pre gated-norm)
  l0::Mem attn_q;         // fp32 [M][24][256] (post norm+rope)
  l0::Mem attn_gate;      // fp32 [M][24][256]
  l0::Mem attn_part;      // fp32 [24][max_len/kAttnBlock][M][258] (m, l, acc[256]) = 50.72 MB @16384
  l0::Mem attn_out;       // bf16 [M][6144]
  l0::Mem logits;         // fp32 [M][248320] = 7.95 MB
  l0::Mem argmax_part;    // fp32+idx pairs, stage-1 output: [M][243][2]

  size_t bytes() const;

 private:
  DecodeScratch(l0::Context& ctx, const DecodeScratchSizes& s);   // the delegate
};

// The prefill path's per-chunk scratch. Every size is derived from
// `model::Qwen35`, the model descriptor, the chunk cap and `max_len`; the totals are
// pinned by tests/runtime/buffers_test.cc with the arithmetic spelled out there.
//
// **the chunk cap (`kC` below, `chunk_cap()`) is a session value, 2048 or 4096**
// (PrefillScratchDims::kCDefault / kCMax), chosen by the memory planner
// (runtime::prefill_chunk_cap_that_fits, context first). 2048 is the engine's default; the CLIs take 4096 when the
// plan has room (cli/max_len.h settle_chunk_cap; Qwen3.8).
//
// The composed attention path (QKᵀ GEMM + causal softmax + PV GEMM) has six fields: `pf_q`, `pf_attn`,
// `pf_s`, `pf_p`, `pf_o`, `pf_rowsum`.
struct PrefillScratch : PrefillScratchDims {
  // kCDefault = 2048, kCMax = 4096, kGdnChunk = 64 and kNormGroups:
  // PrefillScratchDims. `kC` in the comments below is this scratch's chunk_cap().

  // Throws std::invalid_argument for a cap check_prefill_chunk_cap refuses. `kv8_len`: the most positions one
  // sequence holds - the pool's per-request cap; 0 = max_len (one sequence, and the two-card pipeline).
  PrefillScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t chunk_cap,
                 uint32_t kv8_len = 0);

  l0::Mem ids;          // uint32 [kC], Host  - pf_embed_gather's input
  l0::Mem resid;        // bf16 [kC][5120]
  l0::Mem x;            // bf16 [kC][max(intermediate, 2 x hidden)]  (Qwen3.8 17408)
  l0::Mem partials;     // fp32 [kC][max int4 N]    (R1: one S = 1 rectangle; Qwen3.8 34816)
  l0::Mem ab_out;       // fp32 [kC][128]
  l0::Mem norm_sumsq;   // fp32 [kNormGroups][kC]
  l0::Mem gdn_o;        // fp32 [kC][48][128]
  l0::Mem mixer_out;    // bf16 [kC][6144]    (out_proj / o_proj input, R2)
  l0::Mem logits;       // fp32 [1][248320]   (last position only)
  l0::Mem argmax_part;  // fp32 [1][243][2]
  // gdn_chunk's own scratch
  l0::Mem gdn_xb;       // bf16 [kC][10240]  conv+SiLU, then l2normed in place
  l0::Mem gdn_seed;     // bf16 [3][10240]   the ring's last 3 positions
  l0::Mem gdn_g;        // fp32 [kC][48]     the intra-chunk cumulative gate
  l0::Mem gdn_beta;     // fp32 [kC][48]
  l0::Mem gdn_A;        // fp32 [kC/kGdnChunk][48][64][64]  A, then T in place
  l0::Mem gdn_A2;       // fp32 [kC/kGdnChunk][48][64][64] in size; holds the packed hi / lo
                        // bf16 words (2,560 uints per tile, runtime/prefill/gdn_a2_pack.h)
  l0::Mem gdn_w, gdn_u; // bf16 [kC][48][128] each
  // composed attention (fields, allocated here)
  l0::Mem pf_q;         // bf16 [kC][24][256]  RoPE'd queries
  l0::Mem pf_attn;      // bf16 [kC][24][256]  attn_chunk's output, pre-gate
  // pf_s / pf_p (the composed path's S and P, [s_heads()][kC][max_len]) are lazy since
  // pf_s_buffer() / pf_p_buffer() below.
  l0::Mem pf_o;         // fp32 [24][kC][256]           O = PV, all heads
  l0::Mem pf_rowsum;    // fp32 [24][kC]
  uint32_t max_len;
  // The positions kv8_raw_buffer() holds, K's then V's at k + kv8_len x kv-heads x 256, and the depth pf_split_buffer()
  // holds the spans of. One sequence prefills at a time and its rows are slot-relative (kv_base apart), so with several
  // sequences it is the per-request cap, not max_len (the pool's positions) - runtime::plan_pool counts both the same
  // way.
  uint32_t kv8_len;

  // The most rows a chunk may have in this scratch: every per-chunk buffer above
  // has this many. Every site that bounds a chunk asks it.
  uint32_t chunk_cap() const { return chunk_cap_; }
  size_t bytes() const;
  // The model this scratch was sized for (its widths are the descriptor's).
  const model::ModelDesc& desc() const { return *desc_; }
  // Heads that share one QKᵀ / softmax launch on the composed attention path:
  // one GQA group (6 on Qwen3.8: ModelDesc::fa_gqa). A tile spanning
  // a group boundary would need two B pointers in one batched launch, which is
  // why it is the group and not A14's illustrative 4 ("The
  // head tile Lh").
  uint32_t s_heads() const { return desc_->fa_gqa(); }
  // What `attn_chunk` divides by to pick its head tile at the actual depth
  // One accessor, so the rule reads the
  // allocation instead of a second copy of the constant.
  // 0 until the composed path has run.
  size_t pf_s_bytes() const { return pf_s ? pf_s->size() : 0; }

  // the l0 backend's expansion, allocated on first use (pattern one
  // level down) so a session pays only for the backend it runs.
  l0::Mem& slab_buffer();      // L0: bf16 [widest int4 K][1024] (Qwen3.8 35,651,584 B = 17408*1024*2)
  // the composed attention's score scratch, allocated on the first
  // composed `attn_chunk` (the tests' reference, set_attn_mode_for_test). The
  // flash path never touches them; int8 flash uses its smaller kv8_raw_buffer instead.
  l0::Mem& pf_s_buffer();      // fp32 [s_heads()][kC][max_len]  S = QK^T
  l0::Mem& pf_p_buffer();      // bf16 [s_heads()][kC][max_len]  P = softmax(S)
  l0::Mem& kv8_raw_buffer();   // bf16 [2][kv8_len][4][256], exact int8 values, scales applied by flash
                               // (a tp card's l0-int8 split chunk, its own rows as their rotated bf16)
  // the split flash's span partials (prefill/attn.cc split_area): every span of a chunk of at most kSplitMaxRows rows
  // at most kv8_len deep, so the split never turns off for room.
  l0::Mem& pf_split_buffer();
  // weight `w`'s pf_gemm B slab, `bytes` long, allocated on the first call (`fresh` true:
  // the caller fills it - prefill::tiled_slab) and kept for the session; runtime::route_slab_bytes counts them.
  l0::Mem& gemm_slab(const void* w, size_t bytes, bool& fresh);
  size_t lazy_bytes() const;
  // weight `w`'s bf16 slabs held for the session in the device memory the plan leaves free (linear_l0's walk,
  // [N / 1024][K][1024]: it reads them in place of each chunk's dequant), null when none was made.
  // make_resident_slabs allocates them (prefill::make_resident_l0 fills them).
  const l0::Mem* resident_slabs(const void* w) const;
  l0::Mem& make_resident_slabs(const void* w, size_t bytes);
  size_t resident_bytes() const;
  // The lazy allocations (PrefillLazySizes' names), null until their accessor above makes them. Public so the
  // reflected walks reach them; the accessors are the way in.
  std::unique_ptr<l0::Mem> slab, pf_s, pf_p, kv8_raw, pf_split;

 private:
  PrefillScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t chunk_cap,
                 uint32_t kv8_len, const PrefillScratchSizes& s);   // the delegate
  l0::Context* ctx_;
  const model::ModelDesc* desc_;
  uint32_t chunk_cap_;
  [[=gs::Outside("one slab per weight, made on first use: route_slab_bytes counts them")]]
  std::map<const void*, l0::Mem> gemm_slabs_;
  [[=gs::Outside("the plan's spare memory, made by the engine after the plan: resident_bytes counts them")]]
  std::map<const void*, l0::Mem> resident_;
};

// the MTP head's state, allocated ONLY when the model carries the
// head (`loader::load(..., mtp = true)`); an Engine without it allocates none of this.
//
//   hctl       the head's own `Control` block (shared): its embed_gather, attention and
//              argmax kernels read pos / n_active / cur_token from here, so the head runs
//              at its own position (t for the pair (h_t, x[t+1])) and its argmax chains
//              the drafts (cur_token <- draft, pos += 1) with the main kernels unchanged.
//   gdn_spec   GDN state slots 1..kSlots-1 (slot 0 is PersistentBuffers::gdn_state), each
//              [48][48][128][128] fp32 like gdn_state. The verify list's row m writes slot
//              (live + m) % kSlots; `Control::gdn_live` names the live one (P0's commit
//              mechanism: an index, not a 151 MB copy). None where the lists keep the rows pending (MtpDims::sizes'
//              `pending`: a tensor-parallel card, runtime::Engine on Qwen3.8's shapes).
//   kv_k/kv_v  the head's own KV cache, bf16 [max_len][4][256] each (the 17th KV layer).
//   hh         bf16 [kM + 1][5120]: row 0 = h_{pos-1}, the main model's post-final-norm
//              hidden at the last consumed position; rows 1..M = the verify rows' hidden.
//   dh         bf16 [5120]: the draft chain's hidden (the head's own post-mtp.norm output).
//   logits     fp32 [kMaxK][kVocab]: draft i's logits (q_i for the host sampler).
struct MtpBuffers : MtpDims {
  // kSlots = 4 (M <= 4: K <= 3 drafts + the pending token), kMaxK = 3: MtpDims.
  // `kv`: the head's KV is in the main cache's form - one layer of KvLayout.
  // `slots`: the GDN state slots, kSlots (4) for every engine
  // and pipeline stage; tools/probe/probe_mtp_steps alone builds a second set at 8 for its
  // verify lists at M = 5..8 (build_verify binds `gdn_step_slots_M<M>_N8` over them).
  // `seqs`: the engine's sequence slots - gdn_spec and hh hold every further sequence's too (MtpDims::sizes).
  // `pending`: no gdn_spec (MtpDims::sizes').
  MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
             KvCache kv = default_kv_cache(), uint32_t slots = kSlots, uint32_t seqs = 1, bool pending = false);
  // a tensor-parallel card's (MtpDims::tp_sizes): no GDN slots, the head's KV layer at the whole head's; `seqs` as
  // above (a TpEngine's sequence slots).
  MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& card, const model::ModelDesc& head,
             KvCache kv, uint32_t seqs = 1);

  l0::Mem hctl;
  std::unique_ptr<l0::Mem> gdn_spec;   // null on the pending rows (a tensor-parallel card, one card's Qwen3.8)
  l0::Mem kv_k, kv_v;
  l0::Mem hh;
  l0::Mem dh;
  l0::Mem logits;
  uint32_t max_len;
  KvLayout kv_lay;   // the head's kv_k / kv_v: one layer, the engine's form
  // GDN state slots: slot 0 is gdn_state, gdn_spec holds slots - 1 more. A verify list
  // at M rows needs M <= slots; row m writes slot (live + m) % slots.
  uint32_t slots = kSlots;
  uint32_t seqs = 1;   // the sequence slots gdn_spec / hh are sized for

  size_t bytes() const;
  // What Engine::reset() zeroes when MTP is on (all of it: the head's KV rows are
  // only ever read after being written, but a reset session must not depend on it).
  // kv_end as PersistentBuffers::zero's.
  void zero(l0::CmdList& imm, uint32_t kv_end = UINT32_MAX);

 private:
  MtpBuffers(l0::Context& ctx, uint32_t max_len, const MtpSizes& s,
             const KvLayout& kv, uint32_t slots, uint32_t seqs);   // the delegate
};

// an engine's further sequence slots - what PersistentBuffers (slot 0's state, the KV at
// every slot's positions) and MtpBuffers (with MTP: every slot's GDN states and hh rows, MtpDims' `seqs`) do not hold.
// Allocated only with seqs > 1; sizes SlotDims::sizes (runtime/buffer_sizes.h):
//
//   states    without MTP: slots 1..seqs-1's GDN state, one whole-model state each, slot-major (null with MTP but on
//             the pending rows - a tensor-parallel card, one card's Qwen3.8: `mtp` false there)
//   rings     slots 1..seqs-1's conv ring, one whole-model ring each, slot-major
//   controls  shared: their Control blocks, their head Control blocks, the row lists' Control / head Control /
//             gather Control and the two row tables, at SlotDims' offsets
//   pages     device: the KV page table, `kv_pages` u32 - the engine writes it; zero() keeps it
struct SlotBuffers : SlotDims {
  SlotBuffers(l0::Context& ctx, const model::ModelDesc& desc, uint32_t seqs, bool mtp, uint32_t kv_pages);
  std::unique_ptr<l0::Mem> states, rings;   // null: none
  l0::Mem controls;
  l0::Mem pages;
  uint32_t seqs;

  size_t bytes() const;
  void zero(l0::CmdList& imm);   // every byte (Engine::reset)
  uint8_t* control_block(size_t off) const { return controls.as<uint8_t>() + off; }
};

// Engine's own prefill allocations (EnginePrefillSizes), each null until the first prefill that needs it.
struct EnginePrefillBuffers {
  std::unique_ptr<l0::Mem> mtp_hid, df_taps, head_rows;
};

// runtime::Engine's own allocations (EngineSizes, runtime/buffer_sizes.h: what each is and when it is made),
// each null until the engine makes it from its EngineSizes member.
struct EngineBuffers {
  std::unique_ptr<l0::Mem> tap, df_slots, snap_stage, gdn_pend, gdn_x, conv_x, head_gate;
  size_t bytes() const;
  void zero(l0::CmdList& imm);   // the zero_on_reset ones: the drafter's slots
};

// each group holds exactly one allocation of each of its sizes struct's members (by name), so bytes() and
// zero() walk the annotations (runtime/gpu_state.h) and a buffer outside the plan does not compile.
static_assert(gs::buffers_problem<l0::Mem, PersistentBuffers, PersistentSizes>().empty(),
              gs::buffers_problem<l0::Mem, PersistentBuffers, PersistentSizes>());
static_assert(gs::buffers_problem<l0::Mem, DecodeScratch, DecodeScratchSizes>().empty(),
              gs::buffers_problem<l0::Mem, DecodeScratch, DecodeScratchSizes>());
static_assert(gs::buffers_problem<l0::Mem, MtpBuffers, MtpSizes>().empty(),
              gs::buffers_problem<l0::Mem, MtpBuffers, MtpSizes>());
static_assert(gs::buffers_problem<l0::Mem, SlotBuffers, SlotSizes>().empty(),
              gs::buffers_problem<l0::Mem, SlotBuffers, SlotSizes>());
static_assert(gs::buffers_problem<l0::Mem, EngineBuffers, EngineSizes>().empty(),
              gs::buffers_problem<l0::Mem, EngineBuffers, EngineSizes>());
static_assert(gs::buffers_problem<l0::Mem, PrefillScratch, PrefillLazySizes, PrefillScratchSizes>().empty(),
              gs::buffers_problem<l0::Mem, PrefillScratch, PrefillLazySizes, PrefillScratchSizes>());
static_assert(gs::buffers_problem<l0::Mem, EnginePrefillBuffers, EnginePrefillSizes>().empty(),
              gs::buffers_problem<l0::Mem, EnginePrefillBuffers, EnginePrefillSizes>());

// The VIEW. Every public name capture.cc uses;
// the l0::Mem members are references into the two groups. The
// (ctx, max_len) constructor OWNS both groups.
struct DecodeBuffers {
 private:
  // Declared first: the reference members below bind to these.
  std::unique_ptr<PersistentBuffers> own_p_;
  std::unique_ptr<DecodeScratch> own_s_;

 public:
  static constexpr uint32_t kM = DecodeScratch::kM;
  static constexpr uint32_t kConvRing = PersistentBuffers::kConvRing;
  static constexpr uint32_t kAttnBlock = DecodeScratch::kAttnBlock;
  static constexpr uint32_t kAttnV2Blocks = DecodeScratch::kAttnV2Blocks;
  static constexpr uint32_t kNormGroups = DecodeScratch::kNormGroups;

  DecodeBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                KvCache kv = default_kv_cache());                         // owning
  DecodeBuffers(PersistentBuffers& p, DecodeScratch& s);    // view (Engine's)

  // --- persistent state (survives across tokens) ---
  l0::Mem &control, &gdn_state, &conv_ring, &kv_k, &kv_v;
  // --- per-step scratch (overwritten every token) ---
  l0::Mem &resid, &x, &partials, &ab_out, &norm_sumsq, &gdn_o, &attn_q, &attn_gate,
      &attn_part, &attn_out, &logits, &argmax_part;
  uint32_t max_len;
  KvLayout kv_lay;   // kv_k / kv_v's form and layout (PersistentBuffers::kv_lay)

  size_t persistent_bytes() const;   // printed at startup, asserted by the test
  size_t scratch_bytes() const;
};
}  // namespace runtime
