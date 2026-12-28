#include "runtime/capture.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/dflash_kernels.h"
#include "kernels/kernels.h"
#include "kernels/tp_kernels.h"
#include "loader/loader.h"
#include "loader/small_layout.h"
#include "model/qwen35.h"
#include "runtime/control.h"
#include "runtime/gemv_kind.h"
#include "runtime/tp_names.h"
#include "runtime/tp_protocol.h"
#include "runtime/verify_attn.h"
#include "kernels/batch_kernels.h"
#include "runtime/batch_rows.h"

// capture.cc - the 774-kernel decode step, bound once.
//
// This is the file where every kernel meets every buffer
// and every weight, in one fixed order. It is a
// straight walk with no conditionals on runtime state: what varies per token
// lives in `runtime::Control` (shared memory, read at execution) and nowhere
// else, which is what makes a captured list replayable at all
// (docs/04-architecture.md).
//
// **Every binding site names the kernel source it is honouring.** The argument
// order of a `__kernel` is not checked by anything at compile time - a swapped
// pair is a silently wrong token 64 layers later - so the rule here is that a
// reader can put this file and the `.cl` side by side and check a launch in
// isolation. The grids and work-group sizes are the same: they come from the
// kernel's own contract, cited, never from arithmetic invented here.
//
// **The dataflow, in one paragraph.** `resid` (bf16 [M][5120]) is the residual
// stream and only the `prep_res_fold` / `prep_norm_finish` pair advances it:
// stage A folds the previous GEMV's split-K `partials` into it, stage B writes
// the normalised row to the shared bf16 scratch `x`. Every int4 GEMV reads `x`
// (or, for o_proj, `attn_out`) and writes `partials`; every prep reads
// `partials` and writes `x`. So a layer is
// a chain of alternating writes to two buffers, serialised by the list's
// in-order flag - no aliasing hazard needs an event, and no scratch value is
// read in a step before that step has written it. The persistent state
// (`gdn_state`, `conv_ring`, `kv_k`, `kv_v`, `control`) is what survives the
// token boundary, and each layer gets its own slice of it.
namespace runtime {
namespace {

using model::LinearId;
using model::Qwen35;

// The control block as the six ctrl-reading kernels index it - a flat `uint`
// array. `kernels::ctrl_index` is the host mirror of the CTRL_DEFINES line in
// src/kernels/CMakeLists.txt; `runtime::Control` is the struct. This unit binds
// `b.control` into embed_gather, gdn_step, attn_prep, attn_decode, attn_reduce
// and argmax_stage2, so it pins the two together one more time (argmax_test
// asserts the same pair from the test side). A mismatch here is a silently
// wrong token, not a crash.
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4, "CTRL_POS moved");
static_assert(offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4, "CTRL_NACT moved");
static_assert(offsetof(Control, cur_token) == 8 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4,
              "CTRL_CUR moved");
static_assert(offsetof(Control, out_token) == 40 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4,
              "CTRL_OUT moved");
static_assert(offsetof(Control, debug_flag) == kernels::ctrl_index::kDebugFlag * 4,
              "CTRL_DEBUG moved");
// CTRL_LIVE=19 in src/kernels/CMakeLists.txt's GDN_SLOT_DEFINES.
static_assert(offsetof(Control, gdn_live) == kernels::ctrl_index::kGdnLive * 4, "CTRL_LIVE moved");
// verify-cost-m8: CTRL_PEND=30 in src/kernels/CMakeLists.txt's gdn_step_defer_M<M> block.
static_assert(offsetof(Control, gdn_pend) == kernels::ctrl_index::kGdnPend * 4, "CTRL_PEND moved");
// CTRL_DSTAT=28 in src/kernels/CMakeLists.txt's draft_prob lines.
static_assert(offsetof(Control, draft_stat) == kernels::ctrl_index::kDraftStat * 4, "CTRL_DSTAT moved");
// The row table as the BATCH_ROWS builds index it (BROW_DEFINES, src/kernels/CMakeLists.txt) - the
// host mirror kernels::batch_row against runtime::BatchRow.
static_assert(kBatchRowWords == kernels::batch_row::kWords, "BROW_WORDS moved");
static_assert(offsetof(BatchRow, pos) == kernels::batch_row::kPos * 4, "BROW_POS moved");
static_assert(offsetof(BatchRow, kv_base) == kernels::batch_row::kKvBase * 4, "BROW_KVB moved");
static_assert(offsetof(BatchRow, src) == kernels::batch_row::kSrc * 4, "BROW_SRC moved");
static_assert(offsetof(BatchRow, dst) == kernels::batch_row::kDst * 4, "BROW_DST moved");
static_assert(offsetof(BatchRow, slot) == kernels::batch_row::kSlot * 4, "BROW_SLOT moved");
static_assert(offsetof(BatchRow, pend) == kernels::batch_row::kPend * 4, "BROW_PEND moved");
static_assert(offsetof(BatchRow, shift) == kernels::batch_row::kShift * 4, "BROW_SHIFT moved");
// the KV page the _PG builds bake (KV_PAGE, src/kernels/CMakeLists.txt).
static_assert(kKvPage == kernels::kKvPage, "the KV page: runtime/buffer_sizes.h and kernels/kernels.h (KV_PAGE)");

// The captured list's M is `build`'s `M` argument (default 1, what ships). The
// default build compiles M = 1 only (the M loop exists in every
// kernel, M = 1 is what ships), while `DecodeBuffers::kM` = 8 is the
// *allocation* capacity. Every kernel indexes its buffers with its own compiled
// M, so the argument and the variant names below move together. M = 2..4 at
// max_len 16384 exist under the CMake option B70_MTP (on by default); any other M names a binary that does not exist and throws at
// capture. The caller sets `Control::n_active` = M and `cur_token[0..M)`.

constexpr size_t kBf16 = 2, kFp32 = 4;
constexpr const char* kTreeForm = "_TREE";   // what a list of draft trees' kernels add to the chain list's names

// --- work-group sizes, one per kernel, from each kernel's own contract -------
constexpr uint32_t kWgEmbed = 256;    // embed_gather.cl WG_EMBED
constexpr uint32_t kWgGemv = 64;      // gemv.cl WG_N = 16x4; gemv_bf16.cl's
                                      // WG_N is its COLS_PER_WG, per shape (see gemv_bf16 below)
// prep.cl's WG_RES (the single-work-group `prep_res_norm`) has no constant
// here: the lists bind the split pair below,
// and that kernel is compiled and tested but never captured.
constexpr uint32_t kWgResFold = 256;  // prep.cl WG_FOLD
constexpr uint32_t kWgNormFinish = 256;  // prep.cl WG_NORM
constexpr uint32_t kWgSilu = 256;     // prep.cl WG_SILU
constexpr uint32_t kWgGated = 128;    // prep.cl WG_GATED
constexpr uint32_t kWgGdn = 256;      // gdn_step.cl WG_GDN
constexpr uint32_t kWgAttn = 256;     // attn.cl WG_PREP/WG_DEC/WG_RED
constexpr uint32_t kWgArgmax = 256;   // argmax.cl WG_ARGMAX

// --- grid divisors that are a kernel's constant, not a model dimension ------
// gemv: a work-group is 4 subgroups of 16 lanes, one column each. (gemv_bf16's
// grid is per shape and comes from kernels::gemv_bf16_tiling - see the binding
// below.)
constexpr uint32_t kGemvColsPerWg = 64;
// prep_silu_mul: SILU_CHUNK outputs per work-group (prep.cl).
constexpr uint32_t kSiluChunk = 256;
// argmax_stage1: CHUNK logits per work-group (argmax.cl).
constexpr uint32_t kArgmaxChunk = 1024;
// gdn_step: CHUNK_V = 32 state columns per work-group, so 128/32 chunks of a
// head (gdn_step.cl, "Grid and the tile mapping").
constexpr uint32_t kGdnStateChunks = Qwen35::kGdnHeadDim / 32;
// the verify lists' DEFERRED build (gdn_step_defer_M<M>) and the row lists' (gdn_step_rows_defer_M<M>, _M8_W32): a
// work-item a state column, kernels::gdn_defer_cols columns a work-group (128 at one card's heads, 64 at a tp card's)
constexpr uint32_t gdn_defer_chunks(uint32_t v_heads) {
  return Qwen35::kGdnHeadDim / kernels::gdn_defer_cols(v_heads);
}

// --- per-layer slices of the persistent state -------------------------------
// The strides that runtime/buffers.cc sized these allocations with are
// re-derived per walk (Capture::gdn_state_stride / conv_ring_stride, kv_stride_)
// from the same descriptor rather than shared, and `check_sizes()` below asserts
// stride x layers == allocation size - so a divergence is a throw at capture,
// not a wrong KV slot at token 300. The layer COUNTS are the model descriptor's
// (48 / 16 on Qwen3.8); so are the widths.

uint8_t* at(const l0::Mem& m, size_t byte_off) {
  return static_cast<uint8_t*>(m.ptr()) + byte_off;
}

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::build: " + what);
}

// The walk itself. One instance per `build` call; it owns the CapturedStep
// under construction and hands it back closed.
// What a walk captures. `Plain` is the decode list, unchanged.
// `Verify` is the same list at M rows with the per-row GDN slot variant, followed by
// the MTP head's KV fill of those M rows. `Draft` is the MTP head alone at M = 1.
// `VerifyTaps` is a tap drafter's verify list (capture.h, build_verify_taps) - the decode
// list at M rows with the per-row GDN slots over the drafter's slots, and the taps copied after the
// input fold of every tapped layer's successor; no MTP head anywhere.
// `Rows` is build_rows' list (capture.h) - the plain walk with the per-sequence sites bound to their
// row builds, and the MTP head's KV fill over the rows when it has the head.
// `DraftRows` is build_draft_rows' list - the draft walk at M rows of different sequences.
// `Tp` is build_tp's list (capture.h) - the plain walk at a TP card's shapes with the crossings.
// `TpVerify` is build_tp_verify's - the TP walk at M rows with the per-row GDN slots, then the MTP head's KV
// fill at the head's own (one-card) shapes; `TpDraft` is build_tp_draft's - the head at M = 1 whose lm_head is the
// card's vocabulary half and whose argmax is tp.cl's (the host merges the two cards' winners).
// `TpVerifyTaps` is build_tp_verify_taps' - the TP walk at M rows over a tap drafter's GDN slots, the taps
// copied from the card's own (folded) residual, no MTP head.
// `TpRows` is build_tp_rows' - Rows' list on a TP card (the TP walk with the per-sequence sites bound to their row
// builds, the head's KV fill at its own shapes); `TpDraftRows` is build_tp_draft_rows' - DraftRows' walk with
// TpDraft's tail (the card's vocabulary half, tp.cl's argmax).
enum class Mode { Plain, Verify, Draft, VerifyTaps, Rows, DraftRows, Tp, TpVerify, TpDraft, TpVerifyTaps, GdnFlush,
                  TpRows, TpDraftRows };

class Capture {
 public:
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, l0::Mem* tap,
          ProfileEvents* prof, uint32_t cap_m, const MtpBuffers* mtp = nullptr,
          Mode mode = Mode::Plain, uint32_t draft_i = 0)
      : ctx_(ctx), m_(m), b_(b), tap_(tap), prof_(prof), kCapM(cap_m), mtp_(mtp), mode_(mode),
        draft_i_(draft_i),
        step_{grouped(mode, cap_m) ? l0::CmdList::regular_grouped(ctx) : l0::CmdList::regular(ctx), 0, {}, {}, {}} {}

  // The plain step (one card's and a tp card's) and the verify lists of 2 rows and more (a drafter's taps, several
  // requests' rows) run independent launches side by side (l0::CmdList::group). The one-row verify lists, the drafts
  // and the GDN flush stay in-order lists.
  static bool grouped(Mode mode, uint32_t m) {
    if (mode == Mode::Plain || mode == Mode::Tp) return true;
    return m >= 2 && (mode == Mode::Verify || mode == Mode::VerifyTaps || mode == Mode::Rows || mode == Mode::TpVerify ||
                      mode == Mode::TpVerifyTaps || mode == Mode::TpRows);
  }

  // a tap drafter's verify list at M rows.
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const TapVerify& tv,
          uint32_t cap_m)
      : Capture(ctx, m, b, nullptr, nullptr, cap_m, nullptr, Mode::VerifyTaps) {
    tv_ = &tv;
  }
  // build_rows' list at M rows (the head's buffers from the binding, or none). Its Control and head
  // Control are the binding's: the slot binding below, with every state pointer slot 0's (index 0, ring 0).
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const BatchRowsBind& br, uint32_t cap_m,
          ProfileEvents* prof = nullptr)
      : Capture(ctx, m, b, nullptr, prof, cap_m, br.mtp, Mode::Rows) {
    br_ = &br;
    sb_.control = br.control;
    sb_.hctl = br.hctl;
    sb_.pages = br.pages;
  }
  // one TP card's decode list (M = 1).
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, l0::Mem* tap, const TpLink& link)
      : Capture(ctx, m, b, tap, nullptr, 1, nullptr, Mode::Tp) {
    tp_ = &link;
  }
  // one TP card's verify list at M rows (TpVerify) or its draft list `draft_i` (TpDraft, M = 1).
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const MtpBuffers& mtp,
          const TpLink& link, uint32_t cap_m, Mode mode, uint32_t draft_i)
      : Capture(ctx, m, b, nullptr, nullptr, cap_m, &mtp, mode, draft_i) {
    tp_ = &link;
  }
  // one TP card's tap verify list at M rows.
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const TapVerify& tv, const TpLink& link,
          uint32_t cap_m)
      : Capture(ctx, m, b, nullptr, nullptr, cap_m, nullptr, Mode::TpVerifyTaps) {
    tv_ = &tv;
    tp_ = &link;
  }
  // build_draft_rows' list at M rows.
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const MtpBuffers& mtp,
          const DraftRowsBind& dr, uint32_t cap_m)
      : Capture(ctx, m, b, nullptr, nullptr, cap_m, &mtp, Mode::DraftRows) {
    dr_ = &dr;
    sb_.hctl = dr.hctl;
    sb_.pages = dr.pages;
  }
  // one TP card's row list at M rows (the binding's head buffers, or none).
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const BatchRowsBind& br, const TpLink& link,
          uint32_t cap_m, ProfileEvents* prof = nullptr)
      : Capture(ctx, m, b, nullptr, prof, cap_m, br.mtp, Mode::TpRows) {
    br_ = &br;
    tp_ = &link;
    sb_.control = br.control;
    sb_.hctl = br.hctl;
    sb_.pages = br.pages;
  }
  // one TP card's row draft list at M rows.
  Capture(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const MtpBuffers& mtp,
          const DraftRowsBind& dr, const TpLink& link, uint32_t cap_m)
      : Capture(ctx, m, b, nullptr, nullptr, cap_m, &mtp, Mode::TpDraftRows) {
    dr_ = &dr;
    tp_ = &link;
    sb_.hctl = dr.hctl;
    sb_.pages = dr.pages;
  }

  // the test / probe override of runtime::gemv_kind (runtime/gemv_kind.h).
  // the test / probe override of the verify-attention rule (runtime/verify_attn.h).
  Capture& options(const CaptureOptions& o) {
    opt_ = o;
    if ((mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerifyTaps) && kCapM == o.profile_m) prof_ = o.profile;
    return *this;
  }
  // the sequence slot the list binds (capture.h, SlotBind).
  Capture& slot(const SlotBind& sb) {
    sb_ = sb;
    return *this;
  }
  // a draft list followed by its probability's two launches (draft_prob).
  Capture& prob(bool on) {
    prob_ = on;
    return *this;
  }

  CapturedStep run() {
    // One layer's K (or V) rows; at int8 the scales follow every layer's rows
    // in the same allocation (KvLayout), and `kv8_` selects kv8.cl's binaries throughout.
    kv_stride_ = size_t(b_.max_len) * d_.fa_kv_heads * Qwen35::kFaHeadDim *
                 (kv8_ ? 1 : kBf16);
    check_sizes();
    if (mode_ == Mode::VerifyTaps)
      check_taps();
    else if (mode_ == Mode::Rows)
      check_rows();
    else if (mode_ == Mode::TpRows) {
      check_tp();
      check_rows();
      if (mtp_) check_tp_head();
    } else if (mode_ == Mode::Tp)
      check_tp();
    else if (mode_ == Mode::TpVerify || mode_ == Mode::TpDraft || mode_ == Mode::TpDraftRows) {
      check_tp();
      check_mtp();
      check_tp_head();
    } else if (mode_ == Mode::TpVerifyTaps) {
      check_tp();
      check_taps();
    } else if (mode_ != Mode::Plain && mode_ != Mode::GdnFlush)
      check_mtp();
    if (mode_ == Mode::Draft || draft_rows() || mode_ == Mode::TpDraft) {
      layer_ = head_layer();
      draft();
      if (prob_) draft_prob();
      // 21 launches (draft_launches). The head's own
      // descriptor under TP (tp.cl's two argmax stages replace argmax.cl's one for one). 2 more with
      // the probability.
      const size_t want = draft_launches(hd()) + (prob_ ? 2 : 0);
      require(step_.kernel_count == want, "the draft list has " + std::to_string(step_.kernel_count) +
                                              " launches, not the " + std::to_string(want) + " draft_launches() gives " +
                                              hd().name);
      require(step_.kernels.size() == step_.kernel_count, "a Kernel was created but never launched");
      require(step_.labels.size() == step_.kernel_count, "a launch went unlabelled");
      step_.list.close();
      return std::move(step_);
    }
    // A ProfileEvents handed to a second build must describe that build, not
    // both. (The profiler's own test builds twice against one set of buffers.)
    //
    // **The hazard that creates, named so it is not rediscovered.** This clear
    // destroys the `l0::Event` objects, and `launch()` below has already copied
    // their handles into an EARLIER profiled list's commands - a captured list
    // holds handles, not the vector, and has no way to learn they are gone. So
    // one `ProfileEvents` may back exactly ONE live profiled list: reusing one
    // across two profiled builds leaves the first list signalling destroyed
    // handles on its next replay. Both callers that build twice against one set
    // of buffers (src/cli/b70_decode.cc's --profile and
    // tests/runtime/profile_capture_test.cc) build the PLAIN list first and the
    // profiled one second, so neither hits it; that ordering is the pattern to
    // copy, not an accident of how they were written.
    if (prof_) prof_->events.clear();

    if (mode_ == Mode::GdnFlush) {   // build_gdn_flush: the DEFERRED gdn_step of every GDN layer at n_active 0
      uint32_t g = 0;
      for (const model::LayerDesc& layer : d_.layer_descs())
        if (layer.kind == model::LayerKind::GDN) {
          layer_ = static_cast<int>(layer.index);
          gdn_step(layer.index, g++);
        }
      require(step_.kernel_count == d_.gdn_layers, "the GDN flush list has one launch a GDN layer");
      step_.list.close();
      return std::move(step_);
    }

    // `layer_` is what the labels' "L<n>" prefix reads; the six launches
    // outside the layer loop belong to the token boundary and get "--".
    embed_gather();
    uint32_t gdn = 0, fa = 0;   // the two per-kind index maps: GDN 0..47, FA 0..15
    for (const model::LayerDesc& layer : d_.layer_descs()) {
      layer_ = static_cast<int>(layer.index);
      if (layer.kind == model::LayerKind::GDN)
        gdn_layer(layer.index, gdn++);
      else
        fa_layer(layer.index, fa++);
      tap(layer.index);
    }
    layer_ = kBoundary;
    head();
    if (mode_ == Mode::Verify || mode_ == Mode::TpVerify) {   // TP's tail is the same, at the head's shapes
      // The verify rows' post-final-norm hidden (`x`, what lm_head read) into hh rows
      // 1..M; row 0 is h_{pos-1}, left by the previous commit or prefill. Then the
      // head's KV fill over hh rows 0..M-1 (MtpBuffers).
      const size_t row = size_t(d_.hidden) * kBf16;
      step_.list.copy(hh() + row, b_.x.ptr(), row * kCapM);
      layer_ = head_layer();
      head_kv_fill(hh());
    }
    if (rows() && mtp_) {
      // the rows' hidden saved (each slot's commit takes its row's from there), then every row's head input
      // gathered - its slot's h_{pos-1} at a run's first row, the saved row before it otherwise (capture.h,
      // build_rows) - and the head's KV fill over them.
      step_.list.copy(br_->saved, b_.x.ptr(), size_t(d_.hidden) * kBf16 * kCapM);
      layer_ = head_layer();
      {
        // embed_gather(gctl, table, hin) - embed_gather.cl over the table of hidden rows, grid (1, M), WG 256.
        l0::Kernel& k = kernel(kernels::embed_gather_variant(kCapM, d_.hidden), "embed_gather", kWgEmbed);
        k.arg_ptr(0, br_->gctl);
        k.arg_ptr(1, br_->table);
        k.arg_ptr(2, br_->hin);
        launch(k, 1, kCapM);
      }
      head_kv_fill(br_->hin);
    }
    // the walk's launches: those it made and those the norm folds left out (CapturedStep::folded_launches)
    const size_t walked = step_.kernel_count + step_.folded_launches;
    // require() builds its message before it tests, so the TP count is read only where a TpLink is bound.
    // under --deterministic the lists of up to 8 rows send with their own tp_send too (2 a layer)
    const size_t det_sends = tp_ && tp_->deterministic && kCapM <= DecodeBuffers::kM ? 2 * size_t(d_.layers) : 0;
    const size_t tp_want = tp_ ? tp_launches(d_, tp_->folded) + det_sends : 0;
    require(mode_ != Mode::Tp || walked == tp_want,
            "the TP list has " + std::to_string(walked) + " launches, not tp_launches()'s " +
                std::to_string(tp_want));
    // past 8 rows each row-parallel linear's own tp_send (2 a layer), as the row lists'; at 8 rows the split attention's
    // merge (slice_merge, one a FA layer)
    const size_t tp_taps_want = tp_want + (kCapM > DecodeBuffers::kM ? 2 * size_t(d_.layers) : 0) + split_launches_;
    require(mode_ != Mode::TpVerifyTaps || walked == tp_taps_want,
            "the TP tap verify list has " + std::to_string(walked) + " launches, not tp_launches()'s " +
                std::to_string(tp_taps_want));
    require(mode_ != Mode::TpVerify || walked == tp_verify_launches(d_) + det_sends,
            "the TP verify list has " + std::to_string(walked) + " launches, not tp_verify_launches()'s " +
                std::to_string(tp_verify_launches(d_)) + " (+ " + std::to_string(det_sends) + ")");
    require(mode_ != Mode::TpRows ||
                walked == tp_rows_launches(d_, mtp_ != nullptr, kCapM) + split_launches_ + det_sends,
            "the TP row list has " + std::to_string(walked) + " launches, not tp_rows_launches()'s " +
                std::to_string(tp_rows_launches(d_, mtp_ != nullptr, kCapM)) + " (+ " +
                std::to_string(split_launches_) + " for the attention's 8-row groups, + " + std::to_string(det_sends) +
                " sends)");
    require(mode_ != Mode::Rows || walked == rows_launches(d_, mtp_ != nullptr, kCapM) + split_launches_,
            "the row list has " + std::to_string(walked) + " launches, not rows_launches()'s " +
                std::to_string(rows_launches(d_, mtp_ != nullptr, kCapM)) + " (+ " + std::to_string(split_launches_) +
                " for the attention's halves)");

    require(gdn == d_.gdn_layers && fa == d_.fa_layers,
            "layer kind counts are not the descriptor's " + std::to_string(d_.gdn_layers) +
                " GDN / " + std::to_string(d_.fa_layers) + " FA");
    // The plain list's length is a property of the model (decode_launches): 774 on
    // Qwen3.8. A walk that grew or lost a launch throws here.
    require(mode_ != Mode::Plain || walked == decode_launches(d_),
            "the decode list has " + std::to_string(walked) + " launches, not the " +
                std::to_string(decode_launches(d_)) + " decode_launches() gives " + d_.name);
    // the verify list is the decode list at M rows plus the head's KV fill
    // (verify_launches): Qwen3.8 782, at every M.
    // a deep list's delta-net step is kCapM / 16 links a layer; its bf16 GEMVs run in row chunks.
    const size_t links = (deep() ? (kCapM / 16 - 1) * size_t(d_.gdn_layers) : 0) + split_launches_ + cand_launches_;
    require(mode_ != Mode::Verify || walked == verify_launches(d_) + links,
            "the verify list has " + std::to_string(walked) + " launches, not the " +
                std::to_string(verify_launches(d_) + links) + " verify_launches() gives " + d_.name);
    // a tap drafter's verify list launches exactly the decode list's kernels at M rows
    // (the taps are copies, which no count includes).
    require(mode_ != Mode::VerifyTaps || walked == decode_launches(d_) + cand_launches_ + split_launches_,
            "the tap verify list has " + std::to_string(walked) + " launches, not the " +
                std::to_string(decode_launches(d_) + cand_launches_ + split_launches_) + " decode_launches() gives " +
                d_.name);
    // Every Kernel this walk made was launched exactly once, so kernels[i] is
    // what launch i ran - which is the property that makes the vector a usable
    // record of the list rather than a lifetime bag.
    require(step_.kernels.size() == step_.kernel_count, "a Kernel was created but never launched");
    // The same property for the two index-parallel records the profile reads:
    // labels[i] names launch i, and (profiled) events[i] times it.
    require(step_.labels.size() == step_.kernel_count, "a launch went unlabelled");
    require(!prof_ || prof_->events.size() == step_.kernel_count,
            "a launch got no profiling event");
    step_.list.close();
    return std::move(step_);
  }

 private:
  // Preconditions this file can check before a single command is appended.
  void check_sizes() {
    // The grid comes from b.max_len and the RoPE table from the loader's: one number, or the
    // KV cache is read at the wrong stride.
    require(m_.max_len == b_.max_len, "model max_len " + std::to_string(m_.max_len) +
                                          " != buffers max_len " + std::to_string(b_.max_len));
    // decode attention v2 bakes no MAXLEN (one binary per M, `_T<kAttnV2Blocks>`); the
    // int8 cache is read by its kv8 twin.
    // (a draft tree's list binds only the one form's TREE pair, below)
    std::vector<std::string> attn_bins =
        tree() ? std::vector<std::string>{}
        : kv8_ ? std::vector<std::string>{pg(kernels::attn_v2_kv8_variant(kCapM, DecodeBuffers::kAttnV2Blocks, d_.fa_q_heads, d_.fa_kv_heads))}
               : std::vector<std::string>{pg(kernels::attn_v2_variant(kCapM, DecodeBuffers::kAttnV2Blocks, d_.fa_q_heads, d_.fa_kv_heads))};
    // a row list binds the `_ROWS` pair (attn_pair_rows), not the production one - which at M = 5..8 over
    // int8 KV nothing builds (B70_KV8's decode block stops at M = 4).
    if (rows())
      attn_bins = {pg(kernels::attn_v2_rows_variant(attn_rows_group(d_), rows_blocks(), kv8_, d_.fa_q_heads,
                                                    d_.fa_kv_heads))};
    // the 16- and 32-row lists' attention on DPAS (attn_pair_rows), partials for 32 rows and paged.
    if (rows_dpas()) {
      attn_bins.push_back(kernels::kv_paged(kernels::attn_verify_dpas_rows_variant(rows_blocks(), kv8_, d_.fa_q_heads,
                                                                                   d_.fa_kv_heads)));
      attn_bins.push_back(pg(kernels::attn_v2_rows_variant(DecodeScratchDims::kM, rows_blocks(), kv8_, d_.fa_q_heads,
                                                         d_.fa_kv_heads)));
      // its partials: ROWS_W (32) rows at the list's key blocks, the padding rows' too
      require(sb_.pages != nullptr && br_->seqs > 0 &&
                  b_.attn_part.size() >= size_t(d_.fa_q_heads) * rows_blocks() * DecodeScratchDims::kWideRowsM *
                                             (Qwen35::kFaHeadDim + 2) * kFp32,
              "a row list on DPAS needs the paged KV, its sequence count and the partials of 32 rows");
    }
    // attn_part is sized by DecodeScratchDims::sizes: v2's fixed 32 blocks per row (64 rows only on an engine
    // that builds the deep lists).
    require(b_.attn_part.size() >= size_t(d_.fa_q_heads) * DecodeBuffers::kAttnV2Blocks *
                                       std::max(kCapM, DecodeScratchDims::kWideM) * (Qwen35::kFaHeadDim + 2) * kFp32,
            std::string("attn_part (") + std::to_string(b_.attn_part.size()) + " B) is smaller than decode attention "
                "v2's partials");
    // an M >= 2 list of v2 binds attn_verify_dpas + the v2 binary's reduce where the measured rule
    // (runtime/verify_attn.h) says so; M = 1 and the row builds never switch. A slot's own target lists of a
    // several-request server (paged: the pool's) bind the pool's one form at every M (pool_attn).
    {
      const bool target = mode_ == Mode::Plain || mode_ == Mode::Verify || mode_ == Mode::VerifyTaps ||
                          mode_ == Mode::Tp || mode_ == Mode::TpVerify || mode_ == Mode::TpVerifyTaps;
      // one sequence on one card: the plain step and every verify list the same form (verify_attn.h, one_form_attn),
      // a draft tree's list too (its TREE twin)
      const bool one_card = (mode_ == Mode::Plain || mode_ == Mode::Verify || mode_ == Mode::VerifyTaps) &&
                            !sb_.pages &&
                            one_form_attn(kCapM, kv8_, d_.fa_q_heads, d_.fa_kv_heads);
      // a tp card's 16-row tap list: the one form's attention at the card's heads (its only 16-row build)
      const bool tp16 = mode_ == Mode::TpVerifyTaps && kCapM == DecodeScratchDims::kWideM;
      // --deterministic: one sequence's tp lists in the pool's form too, as a slot's (pool_attn's 1..8 rows)
      const bool pages = sb_.pages || (tp_ && tp_->deterministic);
      pool_attn_ = target && opt_.force_attn == VerifyAttnForce::Auto &&
                   ((pages && pool_attn(kCapM, d_.fa_q_heads, d_.fa_kv_heads)) || one_card || tp16);
      require(!tree() || pool_attn_, "a draft tree's list binds the one form's attention (no forced kind)");
      vattn_ = pool_attn_ ? VerifyAttn::Dpas
               : !rows()  ? verify_attn_kind(kCapM, vattn_keys_, kv8_, d_.fa_q_heads, d_.fa_kv_heads, opt_.force_attn)
                          : VerifyAttn::V2;
      if (vattn_ == VerifyAttn::Dpas) {
        attn_bins.push_back(pg(kernels::attn_verify_dpas_variant(kCapM, attn_tgt(), kv8_, d_.fa_q_heads, d_.fa_kv_heads)));
        // its reduce at its key blocks (8 at M = 8)
        attn_bins.push_back(pg(kv8_ ? kernels::attn_v2_kv8_variant(kCapM, attn_tgt(), d_.fa_q_heads, d_.fa_kv_heads)
                                    : kernels::attn_v2_variant(kCapM, attn_tgt(), d_.fa_q_heads, d_.fa_kv_heads)));
      }
    }
    for (const std::string& v : attn_bins)
      require(std::ifstream(kernels::path(v)).good(),
              "no decode attention is compiled: " + v + " is missing (" + kernels::path(v) + ")");

    const std::string gdn_n = std::to_string(d_.gdn_layers), fa_n = std::to_string(d_.fa_layers);
    require(b_.gdn_state.size() == gdn_state_stride() * d_.gdn_layers,
            "gdn_state is not " + gdn_n + " slices");
    require(b_.conv_ring.size() == conv_ring_stride() * d_.gdn_layers,
            "conv_ring is not " + gdn_n + " slices");
    // The layout the buffers were allocated with must be this walk's: its rows stride, its
    // layer count, and the scales after them at int8.
    const KvLayout& kl = b_.kv_lay;
    require(kl.max_len == b_.max_len && kl.kv_heads == d_.fa_kv_heads &&
                kl.head_dim == Qwen35::kFaHeadDim && kl.layers == d_.fa_layers &&
                kl.layer_rows() == kv_stride_,
            "the KV layout (" + std::string(kv_cache_name(kl.form)) + ", " +
                std::to_string(kl.layers) + " layers) is not this model's " + fa_n + " FA layers");
    require(b_.kv_k.size() == kl.bytes(), "kv_k is not " + fa_n + " slices");
    require(b_.kv_v.size() == kl.bytes(), "kv_v is not " + fa_n + " slices");
    if (tap_)
      require(tap_->size() >= size_t(d_.layers) * kCapM * d_.hidden * kBf16,
              "debug_resid is smaller than [layers][M][hidden] bf16");
    // The profiling precondition that IS knowable before the walk. The other
    // one - that the walk fits the pool - is not: `kernel_count` is 0 here and
    // only the walk itself produces it, so that bound is checked per launch in
    // `launch()`, which throws on the launch that would overrun the pool.
    if (prof_)
      require(prof_->pool.capacity() >= ProfileEvents::kProfileCapacity,
              "profile event pool capacity " + std::to_string(prof_->pool.capacity()) +
                  " is below ProfileEvents::kProfileCapacity " +
                  std::to_string(ProfileEvents::kProfileCapacity));

    // Four `.cl` constants mirror three of the model table's split-K counts,
    // and nothing else connects the two. A GEMV's `partials` are fp32
    // `[S][M][N]`; at S = 1 that collapses to `[M][N]` and a token's row base is
    // `m·N`, which is what `gdn_step`, `attn_prep` and `prep_gated_head` assume.
    // `prep_silu_mul` is the other side of the same coin: it *does* loop the
    // slices, and it loops exactly SILU_S = 8 of them. `attn_prep` likewise
    // folds QKV_S = 2 before applying the linear's bf16 rounding.
    //
    // Retuning a row in `model/qwen35.cc` changes which GEMV variant is bound
    // but not the baked constant, and the mismatch is silent - the consumer
    // reads slice 0 of N (or sums four slices of a two-slice tensor) and the
    // token is wrong 64 layers later with no error anywhere. The kernels
    // `#error` on their own constants; only this side can see the table. So the
    // pairing is asserted here, at capture, before a single command is
    // appended. If one of these fires, the fix is the kernel (loop `s`), not
    // the guard.
    require(d_.shape(LinearId::QkvZ).S == 1,
            "qkv||z is no longer S=1, but gdn_step.cl (QKVZ_S) and prep.cl "
            "(GATED_S) bake S=1 into their partials indexing");
    require(d_.shape(LinearId::GateUp).S == 8,
            "gate||up is no longer S=8, but prep.cl (SILU_S) bakes an 8-slice sum");
    require(d_.shape(LinearId::Qkv).S == 2,
            "qkv is no longer S=2, but attn.cl (QKV_S) bakes a 2-slice sum into every "
            "partials load");
  }

  // what the MTP walks need of the head and its buffers.
  void check_mtp() {
    require(mtp_ != nullptr && m_.mtp != nullptr, "an MTP list needs the loaded head and MtpBuffers");
    // the head's FFN: its two bf16 linears.
    require(m_.mtp->gate_up != nullptr && m_.mtp->down != nullptr, "the loaded MTP head has no dense MLP");
    require(mtp_->max_len == b_.max_len, "MtpBuffers max_len != buffers max_len");
    // a buffer with more slots (probe_mtp_steps' M = 5..8 lists) takes up to
    // `slots` rows; every engine's buffers have kSlots.
    // the one-card wide list (DecodeScratchDims::kWideM rows) needs no slot a row - it binds the
    // DEFERRED GDN build, which keeps the state once whatever M.
    // the deep lists (32 / 64 rows) too, with the chain's scratch.
    // a row draft list's rows are sequences, not GDN states (up to kM: a card's, a TP pair's up to kTpDraftRows).
    require(kCapM <= mtp_->slots || mode_ == Mode::TpDraftRows ||
                (mode_ == Mode::DraftRows && kCapM <= DecodeScratchDims::kM) ||
                ((kCapM == DecodeScratchDims::kWideM || (deep() && sb_.gdn_x && sb_.conv_x)) && mode_ == Mode::Verify &&
                 sb_.gdn_pend),
            "an MTP verify list has at most MtpBuffers::slots rows (the wide and deep lists: the deferred GDN build)");
    require(kCapM <= DecodeScratchDims::kM || !kv8_, "the wide verify list is built for the bf16 KV cache");
    require(mtp_->slots == MtpBuffers::kSlots || mode_ == Mode::Verify,
            "only a single-card verify list binds a GDN slot count other than kSlots");
    require(mode_ != Mode::Draft ||
                (kCapM == 1 && draft_i_ < MtpBuffers::kMaxK),
            "a draft list is M = 1 with draft index < kMaxK");
    // a row draft list - its table, Control, rows and logits; the main cache's form.
    require(!draft_rows() ||
                (dr_ != nullptr && dr_->hctl && dr_->head_rows && dr_->dh && dr_->logits),
            "a row draft list needs its head Control, row table, hidden rows and logits rows (one card or a TP card)");
    // an engine with sequence slots holds every further sequence's kSlots states after them (a tp card none).
    require(!mtp_->gdn_spec ||
                mtp_->gdn_spec->size() ==
                    gdn_state_stride() * d_.gdn_layers * ((mtp_->slots - 1) + size_t(mtp_->slots) * (mtp_->seqs - 1)),
            "gdn_spec is not (slots - 1) x " + std::to_string(d_.gdn_layers) + " slices (+ slots per further sequence)");
    require(mtp_->kv_lay.form == b_.kv_lay.form && mtp_->kv_lay.layers == 1 &&
                mtp_->kv_lay.layer_rows() == head_kv_stride() && mtp_->kv_k.size() == mtp_->kv_lay.bytes() &&
                mtp_->kv_v.size() == mtp_->kv_lay.bytes(),
            "the head's KV is not one [max_len][kv-heads][256] layer in the main cache's form");
    require(mtp_->hh.size() >= size_t(kCapM + 1) * d_.hidden * kBf16, "hh is too small");
  }

  // One launch site: load (or reuse) the variant's device binary, make a fresh
  // Kernel for it and set its group size. A Kernel per site is not required -
  // arguments are captured at append, so one object could serve many launches -
  // but it keeps the list auditable (kernels[i] is what launch i ran) for the
  // cost of 774 handles.
  // Decode attention over one KV cache: attn_v2.cl's pair (kv8.cl's twin
  // over an int8 cache). `ctrl` is the list's
  // control block (the head's `hctl` in the draft list); both read q from attn_q, write
  // partials into attn_part and the gated bf16 rows into attn_out.
  void attn_pair(void* ctrl, const KvLayer& kv) { attn_pair(ctrl, kv, d_); }
  // `ad`: the descriptor whose heads the cache holds - the walk's, or the MTP head's own under TP.
  void attn_pair(void* ctrl, const KvLayer& kv, const model::ModelDesc& ad) {
    // the main layers' pair over the row table (a row list's head runs none); a row draft list's
    // head over its own table.
    if (rows() || draft_rows()) {
      attn_pair_rows(ctrl, kv, ad);
      return;
    }
    require(&ad == &d_ || vattn_ == VerifyAttn::V2, "the head's attention runs v2 (its lists are M = 1)");
    void* kk = kv.k;
    void* vv = kv.v;
    if (kv8_) {
      // kv8.cl's attn_decode_v2_kv8 / attn_reduce_v2_kv8 - v2's grid, partials and
      // stride, reading int8 K / V and their fp16 scales; the reduce un-rotates each head's
      // output before the gate.
      const uint32_t T = attn_tgt();
      const std::string v = pg(kernels::attn_v2_kv8_variant(kCapM, T, ad.fa_q_heads, ad.fa_kv_heads));
      {
        // attn_verify_dpas_kv8 takes attn_decode_v2_kv8's arguments and writes its partials.
        l0::Kernel& k = vattn_ == VerifyAttn::Dpas ? dpas_kernel() : kernel(v, "attn_decode_v2_kv8", kWgAttn);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, b_.attn_q.ptr());
        k.arg_ptr(2, kv.k);
        k.arg_ptr(3, kv.ks);
        k.arg_ptr(4, kv.v);
        k.arg_ptr(5, kv.vs);
        k.arg_ptr(6, b_.attn_part.ptr());
        if (sb_.pages) k.arg_ptr(7, sb_.pages);
        launch(k, ad.fa_kv_heads, T, slice_wgs());
      }
      slice_merge(ctrl, T);
      {
        l0::Kernel& k = kernel(v, "attn_reduce_v2_kv8", kWgAttn);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, b_.attn_part.ptr());
        k.arg_ptr(2, b_.attn_gate.ptr());
        k.arg_ptr(3, b_.attn_out.ptr());
        launch(k, ad.fa_q_heads, kCapM);
      }
      return;
    }
    // attn_v2.cl: grid (4 kv-heads, kAttnV2Blocks), WG 256; the stride is derived per
    // row from Control::pos on the device, so one list serves every depth.
    const uint32_t T = attn_tgt();
    const std::string v = pg(kernels::attn_v2_variant(kCapM, T, ad.fa_q_heads, ad.fa_kv_heads));
    {
      // attn_verify_dpas takes attn_decode_v2's arguments and writes its partials.
      l0::Kernel& k = vattn_ == VerifyAttn::Dpas ? dpas_kernel() : kernel(v, "attn_decode_v2", kWgAttn);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, b_.attn_q.ptr());
      k.arg_ptr(2, kk);
      k.arg_ptr(3, vv);
      k.arg_ptr(4, b_.attn_part.ptr());
      if (sb_.pages) k.arg_ptr(5, sb_.pages);
      if (tree()) k.arg_ptr(5, tv_->tree_scratch->ptr());
      // the deep lists' row chunks of 16 (the one form's of 8), a block's chunks side by side (grid dimension 0)
      const uint32_t chunk = pool_attn_ ? DecodeScratchDims::kM : kernels::attn_verify_chunk_rows(ad.fa_q_heads, ad.fa_kv_heads);
      if (vattn_ == VerifyAttn::Dpas && kCapM > chunk)
        launch(k, kCapM / chunk, ad.fa_kv_heads, T);
      else
        launch(k, ad.fa_kv_heads, T, slice_wgs());
    }
    slice_merge(ctrl, T);
    // a draft tree's rows off the top-1 chain: their P V over V in their path's order (attn_verify_tree_pv)
    if (tree()) {
      l0::Kernel& k = kernel(kernels::attn_verify_dpas_tree_variant(), "attn_verify_tree_pv", 256);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, vv);
      k.arg_ptr(2, tv_->tree_scratch->ptr());
      k.arg_ptr(3, b_.attn_part.ptr());
      launch(k, 2 * kCapM, ad.fa_q_heads);
      ++split_launches_;   // one more a FA layer than the decode list
    }
    // attn_reduce_v2(ctrl, attn_part, attn_gate, attn_out), grid (24 q-heads, M).
    {
      l0::Kernel& k = kernel(v, "attn_reduce_v2", kWgAttn);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, b_.attn_part.ptr());
      k.arg_ptr(2, b_.attn_gate.ptr());
      k.arg_ptr(3, b_.attn_out.ptr());
      launch(k, ad.fa_q_heads, kCapM);
    }
  }

  // --- the row builds (build_rows, capture.h) ---------------------------------------------------------
  //
  // Every site below is its production twin's binding with the `_ROWS` binary (kernels/batch_kernels.h) and the row
  // table as the last argument; gdn_step also takes the two pools (the layer's slice of each, at the whole-model
  // strides the binary bakes - its SPEC_SLOT_STRIDE / RING_SLOT_STRIDE).

  // What a row list needs, before a command is appended (the pools' sizes are the caller's: the table names the
  // indices, and runtime::check_rows / the engine hold them to the slots it has).
  void check_rows() {
    require(br_ != nullptr && br_->rows != nullptr && br_->control != nullptr,
            "a row list needs its row table (runtime::BatchRowTable) and its Control");
    require(tap_ == nullptr, "a row list is single-card, with no residual tap");
    if (br_->taps) {   // the drafter's taps of every row
      sites_ = tap_sites(d_, br_->tap_layers);
      require(br_->taps->size() >= size_t(kCapM) * br_->tap_layers.size() * d_.hidden * kBf16,
              "the rows' tap buffer is smaller than [M][taps][hidden] bf16");
    }
    // the 16- and 32-row lists - the deferred delta-net rows (gdn_step.cl WIDE_ROWS), Qwen3.8's shapes.
    require(kCapM <= DecodeScratchDims::kM ||
                (br_->pend && kernels::gdn_defer_built(d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads)),
            "a row list past " + std::to_string(DecodeScratchDims::kM) +
                " rows needs the deferred delta-net rows (Qwen3.8's shapes)");
    if (br_->tree)
      require(rows_dpas() && br_->pend && !mtp_ && br_->tree_x && rows_trees_built(d_, kv8_) &&
                  (kCapM == DecodeScratchDims::kM || kCapM == DecodeScratchDims::kWideM ||
                   kCapM == DecodeScratchDims::kWideRowsM),
              "a list of draft trees: 8, 16 or 32 rows on DPAS with the pending rows, no MTP head, and its kernels");
    if (!mtp_) return;
    // The head's KV fill: its buffers in the main cache's form and length, its table and Control, the gather.
    require(m_.mtp != nullptr, "a row list with the head needs the loaded MTP head");
    require(mtp_->max_len == b_.max_len && mtp_->kv_lay.form == b_.kv_lay.form && mtp_->kv_lay.layers == 1 &&
                mtp_->kv_lay.layer_rows() == head_kv_stride(),
            "the head's KV is not one layer of the main cache's form and length");
    require(br_->head_rows != nullptr && br_->hctl != nullptr && br_->gctl != nullptr && br_->table != nullptr &&
                br_->saved != nullptr && br_->hin != nullptr,
            "a row list with the head needs the head's row table and Control, and the gather's Control, table, saved "
            "rows and input rows");
  }

  // gdn_step's row build: (ctrl, partials, ab_out, gdn_small, conv_ring, state, gdn_o, state_pool, ring_pool, rows).
  // gdn_step(ctrl, qkvz_partials, ab_out, gdn_small, conv_ring, state, gdn_o)
  // - src/kernels/gdn_step.cl, grid (48 v-heads, 4 state-column
  // chunks), WG 256. `conv_ring` and `state` are this GDN layer's slices;
  // `gdn_small` is the layer's GDN block base as a `const float*` (the
  // kernel finds conv/negA/dt_bias inside it at loader/small_layout.h's
  // offsets, passed to ocloc as NEGA_OFF/DTBIAS_OFF).
  void gdn_step(uint32_t layer, uint32_t g) {
    // a verify list (one card's or a tp card's) or the flush list handed the engine's pending rows binds the DEFERRED
    // build, whose eighth argument is this layer's slice of them (gdn_step.cl, DEFERRED).
    const bool taps = mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerifyTaps;
    void* pend = mode_ == Mode::Verify || mode_ == Mode::TpVerify || mode_ == Mode::GdnFlush ? sb_.gdn_pend
                 : taps && sb_.gdn_pend                                                     ? sb_.gdn_pend   // a slot's own
                 : mode_ == Mode::VerifyTaps && tv_->gdn_pend                               ? tv_->gdn_pend->ptr()
                                                                                            : nullptr;
    if (pend) {
      require(kernels::gdn_defer_built(d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads),
              "gdn_step_defer_M<M> is built at Qwen3.8's GDN shapes only");
      const size_t pend_layer = kernels::gdn_pend_layer_bytes(d_.gdn_k_heads, d_.gdn_v_heads);
      if (deep()) {
        // gdn_step.cl, ROW0: kCapM / 16 links of the 16-row build, link r0 bound at the list's row r0 of the
        // partials, a||b and gdn_o; the chain's scratch state and conv rows are this layer's slices.
        for (uint32_t r0 = 0; r0 < kCapM; r0 += 16) {
          l0::Kernel& k = kernel(kernels::gdn_step_chain_variant(r0, d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads),
                                 "gdn_step", kWgGdn);
          k.arg_ptr(0, ctrl());
          k.arg_ptr(1, static_cast<uint8_t*>(b_.partials.ptr()) + size_t(r0) * d_.shape(LinearId::QkvZ).N * kFp32);
          k.arg_ptr(2, static_cast<uint8_t*>(b_.ab_out.ptr()) + size_t(r0) * d_.shape(LinearId::AB).N * kFp32);
          k.arg_ptr(3, small_of(layer).gdn.ptr());
          k.arg_ptr(4, ring0() + size_t(g) * conv_ring_stride());
          k.arg_ptr(5, state0() + size_t(g) * gdn_state_stride());
          k.arg_ptr(6, static_cast<uint8_t*>(b_.gdn_o.ptr()) + size_t(r0) * d_.gdn_value_dim() * kFp32);
          k.arg_ptr(7, static_cast<uint8_t*>(pend) + size_t(g) * pend_layer);
          k.arg_ptr(8, static_cast<uint8_t*>(sb_.gdn_x) + size_t(g) * gdn_state_stride());
          k.arg_ptr(9, static_cast<uint8_t*>(sb_.conv_x) +
                           size_t(g) * kernels::gdn_conv_x_layer_bytes(d_.gdn_conv_dim()));
          launch(k, d_.gdn_v_heads, kGdnStateChunks);
        }
        return;
      }
      l0::Kernel& k = kernel(tree() ? kernels::gdn_step_tree_variant(kCapM, d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads)
                                    : kernels::gdn_step_defer_variant(kCapM, d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads),
                             "gdn_step", kWgGdn);
      k.arg_ptr(0, ctrl());
      k.arg_ptr(1, b_.partials.ptr());
      k.arg_ptr(2, b_.ab_out.ptr());
      k.arg_ptr(3, small_of(layer).gdn.ptr());
      k.arg_ptr(4, ring0() + size_t(g) * conv_ring_stride());
      k.arg_ptr(5, state0() + size_t(g) * gdn_state_stride());
      k.arg_ptr(6, b_.gdn_o.ptr());
      k.arg_ptr(7, static_cast<uint8_t*>(pend) + size_t(g) * pend_layer);
      if (tree()) k.arg_ptr(8, tv_->tree_scratch->ptr());   // every layer's saved states in turn
      launch(k, d_.gdn_v_heads, gdn_defer_chunks(d_.gdn_v_heads));
      return;
    }
    // the verify list binds the SPEC_SLOTS build, whose eighth argument is
    // this layer's slice of slot 1 (MtpBuffers::gdn_spec is slot-major, so slot s
    // is that plus (s - 1) whole slots - gdn_step.cl, SPEC_SLOTS).
    const bool slots = mode_ == Mode::Verify || mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerify ||   // TP's too
                       mode_ == Mode::TpVerifyTaps;
    // the slot count is the buffers' (kSlots on every engine); a tap drafter's verify list binds its own
    // TapVerifyDims::kSlots (8).
    const uint32_t n_slots = mode_ == Mode::Verify || mode_ == Mode::TpVerify ? mtp_->slots
                             : mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerifyTaps ? tv_->slots
                                                                                        : MtpBuffers::kSlots;
    const bool one_store = opt_.probe_gdn_one_store && mode_ == Mode::VerifyTaps;
    l0::Kernel& k = kernel(slots ? kernels::gdn_step_slots_variant(kCapM, d_.gdn_layers, d_.gdn_k_heads,
                                                                   d_.gdn_v_heads, n_slots) +
                                       (one_store ? "_P1" : "")
                                 : kernels::gdn_step_variant(kCapM, d_.gdn_k_heads, d_.gdn_v_heads),
                           "gdn_step", kWgGdn);
    k.arg_ptr(0, ctrl());
    k.arg_ptr(1, b_.partials.ptr());
    k.arg_ptr(2, b_.ab_out.ptr());
    k.arg_ptr(3, small_of(layer).gdn.ptr());
    k.arg_ptr(4, ring0() + size_t(g) * conv_ring_stride());
    k.arg_ptr(5, state0() + size_t(g) * gdn_state_stride());
    k.arg_ptr(6, b_.gdn_o.ptr());
    if (slots) k.arg_ptr(7, spec0() + size_t(g) * gdn_state_stride());
    launch(k, d_.gdn_v_heads, kGdnStateChunks);
  }

  // with the sequences' pending rows (BatchRowsBind::pend) the DEFERRED row build, its eleventh
  // argument this layer's slice of sequence 0's pending rows (the kernel steps PEND_SEQ a sequence).
  // the 16- and 32-row lists bind the M 8 build over chunks of whole runs (gdn_step.cl, WIDE_ROWS): a
  // chunk a sequence at most (grid dimension 2; a chunk past the table's returns).
  void gdn_step_rows(uint32_t layer, uint32_t g) {
    const bool wide = kCapM > DecodeScratchDims::kM;
    if (wide) {   // the 16- and 32-row build's prep launch first (gdn_step.cl, GDN_PREP), its words after the qkv rows
      l0::Kernel& p = kernel(kernels::gdn_rows_prep_variant(d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads) + rows_form(),
                             "gdn_rows_prep", kWgGdn);
      p.arg_ptr(0, ctrl());
      p.arg_ptr(1, b_.partials.ptr());
      p.arg_ptr(2, b_.ab_out.ptr());
      p.arg_ptr(3, small_of(layer).gdn.ptr());
      p.arg_ptr(4, ring0() + size_t(g) * conv_ring_stride());
      p.arg_ptr(5, (br_->ring_pool ? static_cast<const uint8_t*>(br_->ring_pool) : ring0()) +
                       size_t(g) * conv_ring_stride());
      p.arg_ptr(6, br_->rows);
      p.arg_ptr(7, gdn_prep());
      if (br_->tree) p.arg_ptr(8, br_->tree);
      launch(p, d_.gdn_k_heads, DecodeScratchDims::kWideRowsM);
    }
    const std::string v = kernels::gdn_step_rows_variant(kCapM, d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads);
    l0::Kernel& k = kernel((wide ? kernels::gdn_step_rows_wide_variant(d_.gdn_layers, d_.gdn_k_heads, d_.gdn_v_heads)
                            : br_->pend ? kernels::gdn_step_rows_defer_variant(kCapM, d_.gdn_layers, d_.gdn_k_heads,
                                                                               d_.gdn_v_heads)
                                        : v) + rows_form(),
                           "gdn_step", kWgGdn);
    k.arg_ptr(0, ctrl());
    k.arg_ptr(1, b_.partials.ptr());
    k.arg_ptr(2, b_.ab_out.ptr());
    k.arg_ptr(3, small_of(layer).gdn.ptr());
    k.arg_ptr(4, ring0() + size_t(g) * conv_ring_stride());
    k.arg_ptr(5, state0() + size_t(g) * gdn_state_stride());
    k.arg_ptr(6, b_.gdn_o.ptr());
    // A pool that is not there is never indexed (the table names index 0 / slot 0 only): bind slot 0's slice.
    k.arg_ptr(7, (br_->state_pool ? static_cast<const uint8_t*>(br_->state_pool) : state0()) +
                     size_t(g) * gdn_state_stride());
    k.arg_ptr(8, (br_->ring_pool ? static_cast<const uint8_t*>(br_->ring_pool) : ring0()) +
                     size_t(g) * conv_ring_stride());
    k.arg_ptr(9, br_->rows);
    if (br_->pend)
      k.arg_ptr(10, static_cast<uint8_t*>(br_->pend) +
                        size_t(g) * kernels::gdn_pend_layer_bytes(d_.gdn_k_heads, d_.gdn_v_heads));
    if (wide) k.arg_ptr(11, gdn_prep());   // the prep launch's words (above)
    if (br_->tree) {
      k.arg_ptr(wide ? 12 : 11, br_->tree_x);
      k.arg_ptr(wide ? 13 : 12, br_->tree);
    }
    launch(k, d_.gdn_v_heads, wide || br_->pend ? gdn_defer_chunks(d_.gdn_v_heads) : kGdnStateChunks,
           wide ? br_->seqs : 1);
  }
  // the wide row step's prep words (gdn_step.cl GDN_PREP: qf, kf, the head scalars, v) in `partials` past the qkv||z
  // rows it reads - free until out_proj writes there after the step.
  uint8_t* gdn_prep() {
    const size_t qkvz = size_t(DecodeScratchDims::kWideRowsM) * d_.shape(LinearId::QkvZ).N * kFp32;
    const size_t words = size_t(DecodeScratchDims::kWideRowsM) *
                         (2 * size_t(d_.gdn_k_heads) * Qwen35::kGdnHeadDim + 2 * d_.gdn_v_heads) +
                         size_t(DecodeScratchDims::kWideRowsM) * d_.gdn_v_heads * Qwen35::kGdnHeadDim / 2;
    require(b_.partials.size() >= qkvz + words * kFp32, "the wide row step's GDN prep words do not fit in partials");
    return static_cast<uint8_t*>(b_.partials.ptr()) + qkvz;
  }

  // attn_prep's (or attn_prep_kv8's) row build over one KV layer; `s1` the MTP head's QKV_S 1 build. `ad`: the
  // descriptor whose heads the cache holds (the walk's, or the MTP head's own under TP). With a vision tower loaded
  // (LoadedModel::mrope) the walk's is the M-RoPE build (each row roped at its position + its row table's shift); the
  // head's keeps index positions.
  void attn_prep_rows(void* ctrl, const void* fa_small, const KvLayer& kv, bool s1, void* rows,
                      const model::ModelDesc& ad) {
    l0::Kernel& k = kernel(pg(kernels::attn_prep_rows_variant(kCapM, s1, kv8_, ad.fa_q_heads, ad.fa_kv_heads,
                                                              !s1 && m_.mrope)),
                           kv8_ ? "attn_prep_kv8" : "attn_prep", kWgAttn);
    k.arg_ptr(0, ctrl);
    k.arg_ptr(1, b_.partials.ptr());
    k.arg_ptr(2, fa_small);
    k.arg_ptr(3, m_.rope.ptr());
    k.arg_ptr(4, b_.attn_q.ptr());
    k.arg_ptr(5, b_.attn_gate.ptr());
    k.arg_ptr(6, kv.k);
    k.arg_ptr(7, kv.v);
    uint32_t i = 8;
    if (kv8_) {
      k.arg_ptr(i++, kv.ks);
      k.arg_ptr(i++, kv.vs);
    }
    k.arg_ptr(i++, rows);
    if (sb_.pages) k.arg_ptr(i, sb_.pages);
    launch(k, ad.fa_q_heads + ad.fa_kv_heads, kCapM);
  }

  // Decode attention v2's row build (bf16 or its kv8 twin): the layer's whole cache, each group at its slot's base.
  // where a work-group's SLM at the list's rows - attn_v2.cl's qpack [M x GQA][256] fp32 and sc_x
  // [2][M x GQA][16] fp32 - passes 64 KB, two work-groups no longer share an Xe core's 128 KB and the launch runs in
  // two waves (8 rows at a GQA group of 8: 72 KB): the rows go as two launches of half
  // the rows each, the row table, q, gate and output at the half's first row and its partials after the first half's.
  // A row's walk does not depend on the rows beside it (header, BATCH_ROWS), so every row keeps its bits.
  // the 16- and 32-row lists in groups of 8 rows for the reduce, their attention one launch of
  // attn_verify_dpas's row build (rows_dpas): a run of up to 8 rows a work-group, grid (kv heads, blocks, sequences) -
  // each run bitwise the one-sequence DPAS verify of its rows - writing the groups' partials, the padding rows' too
  // (attn_verify_dpas.cl, BATCH_ROWS).
  std::string rows_form() const { return br_->tree ? kTreeForm : ""; }
  bool rows_dpas() const { return rows() && (kCapM > DecodeScratchDims::kM || br_->dpas); }
  // the row lists' key blocks a run (BatchRowsBind::attn_blocks); every other list kAttnV2Blocks.
  uint32_t rows_blocks() const {
    return rows() && br_->attn_blocks ? br_->attn_blocks : DecodeBuffers::kAttnV2Blocks;
  }
  uint32_t attn_rows_group(const model::ModelDesc& ad) const {
    if (rows_dpas()) return DecodeScratchDims::kM;   // the DPAS launch's groups (its reduce needs no q SLM)
    const size_t gqa = ad.fa_q_heads / ad.fa_kv_heads, wave = 16;
    uint32_t mh = kCapM;
    while (mode_ == Mode::Rows && mh % 2 == 0 && mh * gqa * (Qwen35::kFaHeadDim + 2 * wave) * kFp32 > 65536) mh /= 2;
    return mh;
  }
  void attn_pair_rows(void* ctrl, const KvLayer& kv, const model::ModelDesc& ad) {
    const uint32_t mh = attn_rows_group(ad);
    const uint32_t T = rows_blocks();
    const std::string v = pg(kernels::attn_v2_rows_variant(mh, T, kv8_, ad.fa_q_heads, ad.fa_kv_heads));
    const size_t q_row = size_t(ad.fa_q_heads) * Qwen35::kFaHeadDim;
    if (rows_dpas()) {
      require(mh == DecodeScratchDims::kM, "the row lists' DPAS attention writes groups of 8 rows");
      l0::Kernel& k = kernel(kernels::kv_paged(kernels::attn_verify_dpas_rows_variant(T, kv8_, d_.fa_q_heads,
                                                                                      d_.fa_kv_heads)) + rows_form(),
                             kv8_ ? "attn_verify_dpas_kv8" : "attn_verify_dpas", 0);
      ze_kernel_properties_t p{};
      p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      require(zeKernelGetProperties(k.handle(), &p) == ZE_RESULT_SUCCESS && p.requiredGroupSizeX >= 16,
              "attn_verify_dpas: no reqd_work_group_size in the binary");
      k.group_size(p.requiredGroupSizeX);
      uint32_t i = 0;
      k.arg_ptr(i++, ctrl);
      k.arg_ptr(i++, b_.attn_q.ptr());
      k.arg_ptr(i++, kv.k);
      if (kv8_) k.arg_ptr(i++, kv.ks);
      k.arg_ptr(i++, kv.v);
      if (kv8_) k.arg_ptr(i++, kv.vs);
      k.arg_ptr(i++, b_.attn_part.ptr());
      k.arg_ptr(i++, rows_table());
      k.arg_ptr(i++, sb_.pages);
      if (br_->tree) k.arg_ptr(i, br_->tree);
      // a request of more than 8 rows, which only a tree has, is two runs
      const uint32_t runs = br_->tree ? std::min(kCapM, br_->seqs + kCapM / DecodeScratchDims::kM - 1) : br_->seqs;
      launch(k, d_.fa_kv_heads, T, runs);
    }
    const auto table = [&](uint32_t r0) { return static_cast<uint8_t*>(rows_table()) + size_t(r0) * kBatchRowWords * 4; };
    const auto part = [&](uint32_t r0) {
      return static_cast<uint8_t*>(b_.attn_part.ptr()) +
             (r0 / mh) * size_t(ad.fa_q_heads) * T * mh * (Qwen35::kFaHeadDim + 2) * kFp32;
    };
    if (!rows_dpas())
      step_.list.group([&] {   // each row group's walk reads its own q rows and writes its own partials
        for (uint32_t r0 = 0; r0 < kCapM; r0 += mh) {
          split_launches_ += r0 > 0;
          l0::Kernel& k = kernel(v, kv8_ ? "attn_decode_v2_kv8" : "attn_decode_v2", kWgAttn);
          uint32_t i = 0;
          k.arg_ptr(i++, ctrl);
          k.arg_ptr(i++, static_cast<uint8_t*>(b_.attn_q.ptr()) + r0 * q_row * kFp32);
          k.arg_ptr(i++, kv.k);
          if (kv8_) k.arg_ptr(i++, kv.ks);
          k.arg_ptr(i++, kv.v);
          if (kv8_) k.arg_ptr(i++, kv.vs);
          k.arg_ptr(i++, part(r0));
          k.arg_ptr(i++, table(r0));
          if (sb_.pages) k.arg_ptr(i, sb_.pages);
          launch(k, ad.fa_kv_heads, DecodeBuffers::kAttnV2Blocks);
        }
      });
    step_.list.group([&] {   // each row group's reduce reads its own partials and gate rows, writes its own output rows
      for (uint32_t r0 = 0; r0 < kCapM; r0 += mh) {
        split_launches_ += r0 > 0;
        l0::Kernel& k = kernel(v, kv8_ ? "attn_reduce_v2_kv8" : "attn_reduce_v2", kWgAttn);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, part(r0));
        k.arg_ptr(2, static_cast<uint8_t*>(b_.attn_gate.ptr()) + r0 * q_row * kFp32);
        k.arg_ptr(3, static_cast<uint8_t*>(b_.attn_out.ptr()) + r0 * q_row * kBf16);
        k.arg_ptr(4, table(r0));
        launch(k, ad.fa_q_heads, mh);
      }
    });
  }

  // the DPAS verify attention's decode kernel. Its work-group is the binary's own
  // reqd_work_group_size (src/kernels/CMakeLists.txt sets it: 16 x row blocks x dim halves x key slices).
  // CaptureOptions::probe_attn_tgt overrides its key blocks a row; v2 keeps kAttnV2Blocks.
  // `deep`: a one-card deep verify list (32 or 64 rows: the attention in row chunks, the delta-net step a chain).
  bool deep() const { return mode_ == Mode::Verify && kCapM > DecodeScratchDims::kWideM; }
  // The wide and deep lists (16 / 32 / 64 rows, Qwen3.8 one card) bind their bf16 GEMVs' ROWG builds, kRowG
  // rows a group.
  static constexpr uint32_t kRowG = 8;
  // the 16- and 32-row lists across sequences too (one card's and a TP card's).
  bool wide_rowg() const {
    return (mode_ == Mode::Verify || mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerifyTaps || rows()) &&
           kCapM >= DecodeScratchDims::kWideM;
  }
  // a DPAS list's blocks by M (verify_attn_blocks: 8 at M = 8), the probe's count over it.
  uint32_t attn_tgt() const {
    if (vattn_ != VerifyAttn::Dpas) return DecodeBuffers::kAttnV2Blocks;
    if (pool_attn_) return kPoolAttnBlocks;
    return !sb_.pages && opt_.probe_attn_tgt ? opt_.probe_attn_tgt : verify_attn_blocks(kCapM);
  }
  // the work-groups a block's slices of the DPAS walk run over (kernels::attn_verify_slice_wgs; 1 for v2)
  uint32_t slice_wgs() const {
    return vattn_ == VerifyAttn::Dpas ? kernels::attn_verify_slice_wgs(kCapM, attn_tgt(), d_.fa_q_heads, d_.fa_kv_heads)
                                      : 1u;
  }
  // after a split walk, its binary's attn_verify_slice_merge: the second work-group's slices into the partials, which
  // it keeps after the list's own in attn_part (one more launch a FA layer than the decode list)
  void slice_merge(void* ctrl, uint32_t T) {
    if (slice_wgs() == 1) return;
    // the partials and the second work-group's two slices (KS 4) after them
    require(b_.attn_part.size() >= size_t(3) * d_.fa_q_heads * T * kCapM * (Qwen35::kFaHeadDim + 2) * kFp32,
            "attn_part holds the split walk's slices after the partials");
    l0::Kernel& k = kernel(pg(kernels::attn_verify_dpas_variant(kCapM, T, kv8_, d_.fa_q_heads, d_.fa_kv_heads)),
                           "attn_verify_slice_merge", Qwen35::kFaHeadDim);
    k.arg_ptr(0, ctrl);
    k.arg_ptr(1, b_.attn_part.ptr());
    launch(k, d_.fa_q_heads, T);
    ++split_launches_;
  }
  l0::Kernel& dpas_kernel() {
    l0::Kernel& k = kernel(pg(kernels::attn_verify_dpas_variant(kCapM, attn_tgt(), kv8_,
                                                                d_.fa_q_heads, d_.fa_kv_heads)),
                           kv8_ ? "attn_verify_dpas_kv8" : "attn_verify_dpas", 0);
    ze_kernel_properties_t p{};
    p.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    require(zeKernelGetProperties(k.handle(), &p) == ZE_RESULT_SUCCESS && p.requiredGroupSizeX >= 16,
            "attn_verify_dpas: no reqd_work_group_size in the binary");
    k.group_size(p.requiredGroupSizeX);
    return k;
  }

  l0::Kernel& kernel(const std::string& variant, const char* entry, uint32_t wg) {
    // A TP card's lists bind only the names runtime::tp_decode_names lists (qwen38_tp_names_test holds them built).
    if (tp_ && !tp_decode_names(m_.mrope).contains(variant))
      require(false, "the TP list binds " + variant + ", which runtime::tp_decode_names does not list");
    auto it = step_.modules.find(variant);
    if (it == step_.modules.end())
      it = step_.modules
               .emplace(variant, ctx_.module(kernels::path(variant)))
               .first;
    step_.kernels.push_back(std::make_unique<l0::Kernel>(*it->second, entry));
    l0::Kernel& k = *step_.kernels.back();
    if (wg != 0) k.group_size(wg);   // 0 (dpas_kernel): the caller sets the binary's reqd size
    // The two halves of the launch's label. Held here rather than passed to
    // `launch()` because this is where they are already known and it keeps
    // every binding site's `launch(k, grid…)` line unchanged. `launch()`
    // consumes both and clears **`pending_entry_` only** - that one field is
    // the whole interlock, and its emptiness is what the `require` at the top
    // of `launch()` tests, so an unpaired kernel()/launch() throws instead of
    // silently repeating the previous site's name. `pending_variant_` keeps its
    // last value on purpose-of-omission rather than by design: it is never read
    // without `pending_entry_` having just been set beside it.
    pending_entry_ = entry;
    pending_variant_ = variant;
    return k;
  }

  // THE launch site. Every binding function above funnels through here, so the
  // three index-parallel records - the list's commands, `labels`, and (when
  // profiling) `events` - are appended together or not at all. Tap copies do
  // not come through here: they are commands, not kernels, and get neither a
  // label nor an event, exactly as they are excluded from `kernel_count`.
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    require(!pending_entry_.empty(), "launch() without a preceding kernel()");
    l0::Event* signal = nullptr;
    if (prof_) {
      // Checked before the event is made, so the throw names the launch that
      // would have overrun the pool rather than coming out of zeEventCreate.
      require(step_.kernel_count < ProfileEvents::kProfileCapacity,
              "the decode walk has more than " +
                  std::to_string(ProfileEvents::kProfileCapacity) +
                  " launches: raise ProfileEvents::kProfileCapacity");
      prof_->events.emplace_back(prof_->pool, static_cast<uint32_t>(step_.kernel_count));
      // The vector reserved kProfileCapacity, so this reference stays valid -
      // and it would not matter if it did not: `launch` copies the handle into
      // the command list here and never looks at the Event object again.
      signal = &prof_->events.back();
    }
    step_.list.launch(k, gx, gy, gz, signal);
    step_.labels.push_back((layer_ == kBoundary ? std::string("--")
                                                : "L" + std::to_string(layer_)) +
                           " " + pending_entry_ + " " + pending_variant_);
    pending_entry_.clear();
    ++step_.kernel_count;
  }

  // The per-layer residual tap (capture.h). A device-to-device copy on the
  // regular list - `l0::CmdList::copy` is `zeCommandListAppendMemoryCopy`, an
  // append on either list flavour - so it costs a command, not a kernel.
  void tap(uint32_t layer) {
    if (!tap_) return;
    const size_t bytes = size_t(kCapM) * d_.hidden * kBf16;
    step_.list.copy(at(*tap_, size_t(layer) * bytes), b_.resid.ptr(), bytes);
  }

  // CaptureOptions::attn_dump (tests / probes only): FA layer f's attention inputs and output, copied after its pair.
  void attn_dump(uint32_t f) {
    if (opt_.attn_dump == nullptr) return;
    require(size_t(d_.fa_q_heads) * Qwen35::kFaHeadDim == kAttnDumpRow && kCapM <= 8,
            "CaptureOptions::attn_dump: Qwen3.8's 24 x 256 q heads at M <= 8 only");
    uint8_t* base = static_cast<uint8_t*>(opt_.attn_dump) + size_t(f) * kAttnDumpLayerBytes;
    const size_t f32 = size_t(kCapM) * kAttnDumpRow * 4;
    step_.list.copy(base, b_.attn_q.ptr(), f32);
    step_.list.copy(base + 8 * kAttnDumpRow * 4, b_.attn_gate.ptr(), f32);
    step_.list.copy(base + 8 * kAttnDumpRow * 8, b_.attn_out.ptr(), size_t(kCapM) * kAttnDumpRow * 2);
  }

  // --- the kernels ----------------------------------------------------------

  // embed_gather(ctrl, embed, resid) - src/kernels/embed_gather.cl,
  // grid (1, M), WG 256. Reads the id from `ctrl` at execution time, which is
  // the whole reason the list can be captured once.
  void embed_gather() {
    l0::Kernel& k = kernel(kernels::embed_gather_variant(kCapM, d_.hidden), "embed_gather", kWgEmbed);
    k.arg_ptr(0, ctrl());
    k.arg_ptr(1, m_.embed.ptr());
    k.arg_ptr(2, b_.resid.ptr());
    launch(k, 1, kCapM);
  }

  // The residual add + RMSNorm site - **TWO launches**, src/kernels/prep.cl:
  //
  //   prep_res_fold(partials, resid, sumsq)        grid (kNormGroups, M), WG 256
  //   prep_norm_finish(sumsq, resid, norm_w, x)    grid (kNormGroups, M), WG 256
  //
  // `s_prev` is the split-K width of the GEMV whose partials stage A folds into
  // the residual stream; the SP0 variant folds nothing and does not read
  // `partials` at all (layer 0, whose residual stream is embed_gather's
  // output). `norm_w` is fp32 `1 + w` (loader/small_layout.h - the RMSNorm
  // family is fp32 on device) and only stage B reads it.
  //
  // **This is the one binding site in the file that appends two commands**: 129 sites, 258 of the
  // walk's **774** launches (the constant
  // pinned by tests/runtime/replay_determinism_test.cc and
  // tests/runtime/profile_capture_test.cc; `ProfileEvents::kProfileCapacity` is 1024).
  //
  // Why two: RMSNorm's mean is over the whole row, so ONE kernel's reduction
  // domain would be one work-group - 16 subgroups on one Xe-core. The split makes it
  // 320 subgroups on both passes at the cost of a launch.
  //
  // `resid` is the per-element fold chain's result; the global Σx² tree's order decides `x`'s last bf16 ulp
  // (prep.cl states the tree, docs/12-kernels.md the rounding rules).
  //
  // `b_.norm_sumsq` is a single 640-byte allocation shared by all 129 sites:
  // the list is in-order, so a site's stage B has consumed its own stage A's
  // sums before the next site's stage A overwrites them.
  //
  // `defer` (norm_x_row: the next linear has a gemm_sm.cl NORM_X build at this M): the finish is left out and that
  // linear, the next gemv(), loads x from `resid`, the sums and `norm_w` as the finish would have written it.
  void res_norm(uint32_t s_prev, const void* norm_w, bool defer = false) {
    const uint32_t g = DecodeBuffers::kNormGroups;
    if (tp_main() && s_prev != 0) {
      tp_fold(s_prev);   // both cards' parts of the row-parallel linear, after the peer's arrives
    } else {
      l0::Kernel& k =
          kernel(kernels::prep_res_fold_variant(kCapM, d_.hidden, s_prev, g),
                 "prep_res_fold", kWgResFold);
      k.arg_ptr(0, b_.partials.ptr());
      k.arg_ptr(1, b_.resid.ptr());
      k.arg_ptr(2, b_.norm_sumsq.ptr());
      launch(k, g, kCapM);
    }
    if (defer) {
      norm_x_ = norm_w;
      ++step_.folded_launches;
      return;
    }
    {
      l0::Kernel& k =
          kernel(kernels::prep_norm_finish_variant(kCapM, d_.hidden, g, g),
                 "prep_norm_finish", kWgNormFinish);
      k.arg_ptr(0, b_.norm_sumsq.ptr());
      k.arg_ptr(1, b_.resid.ptr());
      k.arg_ptr(2, norm_w);
      k.arg_ptr(3, b_.x.ptr());
      launch(k, g, kCapM);
    }
  }

  // gemv(w, scales, x, out) - src/kernels/gemv.cl, grid (N/64, S),
  // WG 64. Layout 0 reads GPTQ-native qweight and f16 scales from two distinct
  // allocations owned by DeviceWeight. Layout 1 carries scales inline and does
  // not dereference the scales argument, so w.mem is bound
  // there. The requires below make either ownership mistake loud.
  //
  // **The shape and the kind come from the LOADED weight, not from the model
  // table**. For seven of the eight rows the two are the same
  // object - `loader::load_linear` copies the table row's `GemvShape` and
  // `WeightKind` into the `DeviceWeight` it returns. The eighth is `lm_head`,
  // whose kind is a property of the checkpoint (model/qwen35.h): the loader
  // classifies it by content and stores the row it actually packed, so reading
  // the shape from the device weight is what makes one capture serve both
  // checkpoints without a conditional anywhere in the walk.
  //
  // `out` is `partials` for every per-layer GEMV - its consumer is a `prep`
  // that folds the S slices. `lm_head` passes `logits` instead; see `head()`.
  // Returns the split-K slices it wrote (gemv's S; 1 for gemm_sm's 2x8 work-group on gate||up, 0 when that wrote the
  // SiLU's x).
  uint32_t gemv(uint32_t layer, LinearId id, const void* x, const l0::Mem& out) {
    const loader::DeviceWeight& w = m_.linears.at({layer, id});
    const model::GemvShape& s = w.shape;
    require(w.kind == model::WeightKind::Int4, "gemv bound to a bf16 weight");
    require(s.N % kGemvColsPerWg == 0, "gemv N is not a multiple of 64");
    require((s.layout == 0) == bool(w.scales),
            s.layout == 0 ? "layout-0 GEMV has no independent scales allocation"
                          : "layout-1 GEMV unexpectedly owns a separate scales allocation");
    // at M >= 2 (runtime::gemv_kind) a tuned shape binds gemm_sm (gemm_sm.cl) - gemv's four
    // arguments in gemv's order, gemv's [S][M][N] output at the shape's S (the consumer's fold unchanged),
    // except gate||up under the 2x8 work-group: one slice, and mlp() binds the SiLU's _S1 build. Only the
    // variant, the entry, the work-group and the grid differ. Past 16 rows the int4 rows bind gemm_sm_wide (the
    // same arguments, output and grid; its own work-group).
    const kernels::SmallMTuning* t = linear_row(id, s);
    // a deferred norm (res_norm): the row's NORM_X build reads `resid`, the sums and the weight; qkv||z's also writes
    // x for a||b, one card's gate||up writes silu(g) x u into x in place of its slice (returning 0: mlp() then binds no
    // SiLU).
    const void* const norm_w = norm_x_;
    norm_x_ = nullptr;
    require(!norm_w || (t && kernels::gemm_sm_norm_x(kCapM, *t)), "a deferred norm before a linear without a NORM_X build");
    const bool silu = norm_w && kernels::gemm_sm_silu_out(kCapM, *t);
    const l0::Mem& dst = silu ? b_.x : out;
    // `gemv.cl` writes `out[(s*M + m)*N + n]`, so the output allocation must
    // hold S*M*N floats. Nothing else checks this: `partials` is sized as the
    // max-S x max-N rectangle over the table's int4 rows (buffers.cc), which
    // stops covering a GEMV the moment one is bound to a different allocation.
    require(silu ? dst.size() >= size_t(kCapM) * (s.N / 2) * kBf16 : dst.size() >= size_t(s.S) * kCapM * s.N * sizeof(float),
            "the GEMV's output allocation is smaller than its [S][M][N] fp32 result (the SiLU's [M][N / 2] bf16)");
    if (t)
      require(kernels::gemm_sm_out_s(*t) == s.S || id == LinearId::GateUp,
              "gemm_sm writes another split-K S than the consumer folds (only gate||up's SiLU has an S 1 build)");
    // a row-parallel linear's crossing. The folded form's tp_send is the linear's tail (gemv /
    // gemm_sm TP_FOLD_SEND, kernels::tp_fold_send_variant); the slices form keeps tp_send after it.
    const bool cross = tp_main() && layer != loader::kTopLevel && loader::tp_row_parallel(id);
    // the 16- and 32-row lists send with tp_send after the linear (their landing's 32 rows; the linears at 32 rows
    // are gemm_sm_wide, which has no send tail); so does every list under --deterministic (the bf16 wire's tp_send).
    const bool fold_send = cross && tp_->folded && !tp_->deterministic && kCapM <= kernels::kTpMRows;
    if (fold_send)
      require(s.S == tp_s_ && (!t || !t->wg), "the folded tp_send tail is grid split-K at the crossing's " +
                                                   std::to_string(tp_s_) + " slices");
    std::string v = t ? kernels::gemm_sm_variant(kCapM, *t) : kernels::gemv_variant(kCapM, s.K, s.N, s.S, s.layout);
    if (fold_send) v = kernels::tp_fold_send_variant(v, t != nullptr);
    if (norm_w) v = kernels::gemm_sm_norm_x_variant(kCapM, *t, DecodeBuffers::kNormGroups);
    l0::Kernel& k = t ? kernel(v, kernels::gemm_sm_entry(kCapM, *t), kernels::gemm_sm_wg_size(kCapM, *t))
                      : kernel(v, "gemv", kernels::gemv_wg_size(s.K, s.N, s.S, s.layout));
    k.arg_ptr(0, w.mem.ptr());
    k.arg_ptr(1, s.layout == 0 ? w.scales->ptr() : w.mem.ptr());
    k.arg_ptr(2, norm_w ? b_.resid.ptr() : x);
    k.arg_ptr(3, dst.ptr());
    if (fold_send) {
      k.arg_ptr(4, tp_->peer_land);
      k.arg_ptr(5, tp_->send_ctr);
      k.arg_ptr(6, tp_->own);
    }
    if (norm_w) {
      k.arg_ptr(4, b_.norm_sumsq.ptr());
      k.arg_ptr(5, norm_w);
      if (kernels::gemm_sm_norm_x_out(*t)) k.arg_ptr(6, x);
    }
    if (t)
      launch(k, s.N / kernels::gemm_sm_cols(*t), kernels::gemm_sm_grid_y(*t));
    else
      launch(k, s.N / kGemvColsPerWg, s.S);
    if (cross && !fold_send) tp_send(t ? kernels::gemm_sm_out_s(*t) : s.S);
    if (silu) ++step_.folded_launches;
    return silu ? 0 : t ? kernels::gemm_sm_out_s(*t) : s.S;
  }
  // The gemm_sm row a linear binds at this list's M, or null (gemv): a tp card's gate||up by its split
  // (kernels::tp_gate_up_s; the shape's S at every M under --deterministic).
  const kernels::SmallMTuning* linear_row(LinearId id, const model::GemvShape& s) const {
    const uint32_t key_s =
        tp_main() && id == LinearId::GateUp ? kernels::tp_gate_up_s(kCapM, s.S, tp_->deterministic) : s.S;
    return small_m(s.K, s.N, key_s, s.layout);
  }
  // Whether the residual norm before `layer`'s linear `id` folds into it (gemm_sm.cl NORM_X; res_norm's `defer`).
  bool norm_x_row(uint32_t layer, LinearId id) const {
    const loader::DeviceWeight& w = m_.linears.at({layer, id});
    const kernels::SmallMTuning* t = w.kind == model::WeightKind::Int4 ? linear_row(id, w.shape) : nullptr;
    return t && kernels::gemm_sm_norm_x(kCapM, *t);
  }

  // --- the TP crossings (capture.h, build_tp; src/kernels/tp.cl) ----------------------------------------
  // tp_send(partials, peer_land, send_ctr, own) after a row-parallel linear of `s` slices, grid (kNormGroups, M); on the
  // 32-row landing (kNormGroups, 1): a work-group a chunk for all the rows (tp.cl TP_CHUNK_FLAG).
  void tp_send(uint32_t s) {
    require(s == tp_s_, "a row-parallel linear writes " + std::to_string(s) + " slices, the crossing sends " +
                            std::to_string(tp_s_));
    l0::Kernel& k = kernel(tp_cross(), "tp_send", kWgResFold);
    k.arg_ptr(0, b_.partials.ptr());
    k.arg_ptr(1, tp_->peer_land);
    k.arg_ptr(2, tp_->send_ctr);
    k.arg_ptr(3, tp_->folded ? tp_->own : b_.partials.ptr());
    launch(k, DecodeBuffers::kNormGroups, kCapM > kernels::kTpMRows && tp_->folded ? 1u : kCapM);
  }
  // tp_res_fold(mine, land, resid, sumsq, fold_ctr, state, spin_limit) in place of prep_res_fold.
  void tp_fold(uint32_t s_prev) {
    require(s_prev == tp_s_, "a TP fold of " + std::to_string(s_prev) + " slices, the crossing's are " +
                                 std::to_string(tp_s_));
    l0::Kernel& k = kernel(tp_cross(), "tp_res_fold", kWgResFold);
    k.arg_ptr(0, tp_->folded ? tp_->own : b_.partials.ptr());
    k.arg_ptr(1, tp_->land);
    k.arg_ptr(2, b_.resid.ptr());
    k.arg_ptr(3, b_.norm_sumsq.ptr());
    k.arg_ptr(4, tp_->fold_ctr);
    k.arg_ptr(5, tp_->state);
    k.arg(6, tp::spin_rounds(tp::flag_wait(kCapM), tp_->spin_limit));
    launch(k, DecodeBuffers::kNormGroups, kCapM);
  }
  // a list past the 8-row landing crosses on the 32-row one (TpLink's landing and counters are then those), its wire
  // in bf16, half the bytes a crossing: at 32 rows the link is a large part of the step. Under
  // --deterministic the 8-row landing's wire is bf16 too, so a row's sums are the same at every row count.
  std::string tp_cross() const {
    const bool wide = kCapM > kernels::kTpMRows;
    return kernels::tp_cross_variant(kCapM, d_.hidden, DecodeBuffers::kNormGroups, tp_s_, tp_->folded, tp_->rank,
                                     wide ? kernels::kTpWideMRows : kernels::kTpMRows,
                                     tp_->folded && (wide || tp_->deterministic));
  }
  void check_tp() {
    require(tp_ != nullptr && tp_->peer_land && tp_->land && tp_->send_ctr && tp_->fold_ctr && tp_->state &&
                (!tp_->folded || tp_->own) && tp_->rank < model::kTpSize,
            "a TP list needs both landing buffers, the counters, the state words, the spin bound (and the folded "
            "row for the folded form)");
    // a tap verify list and a row list take per-launch events (the crossings' share).
    require(mode_ == Mode::TpVerifyTaps || mode_ == Mode::TpRows || prof_ == nullptr,
            "a TP list other than a tap verify or row list has no profiling events");
    require(mode_ == Mode::TpVerify       ? kCapM <= MtpBuffers::kSlots
            : mode_ == Mode::TpVerifyTaps ? kCapM <= DecodeBuffers::kM || kCapM == DecodeScratchDims::kWideM
            : mode_ == Mode::TpRows       ? kCapM <= DecodeBuffers::kM || kCapM == 16 ||
                                          kCapM == DecodeScratchDims::kWideRowsM
            : mode_ == Mode::TpDraftRows  ? kCapM <= kTpDraftRows
                                          : kCapM == 1,
            "a TP list is M = 1 (an MTP verify list M <= 4, a tap verify list M <= 8 or 16, a row list M <= 8, 16 or "
            "32, a "
            "row draft list M <= " + std::to_string(kTpDraftRows) + ")");
    tp_s_ = d_.shape(LinearId::Down).S;
    require(d_.shape(LinearId::OutProj).S == tp_s_ && d_.shape(LinearId::OProj).S == tp_s_,
            "the row-parallel linears of a TP card share one S");
    require(d_.ffn_fold_s() == tp_s_, "the FFN's fold is not the crossing's");
  }
  // the MTP head runs at its own (one-card) shapes in a TP card's decode scratch, which is sized for kM rows
  // at the card's - so it holds the head's rows at M <= 4 (its 24 q heads are two cards' 12) and its draft's
  // intermediate at M = 1. Checked, not assumed; the head's lm_head is the card's int8 vocabulary half.
  void check_tp_head() {
    const model::ModelDesc& h = hd();
    require(tp_->head != nullptr && h.hidden == d_.hidden,
            "a TP card's head lists need the head's descriptor at the card's hidden (a dense head, no draft "
            "vocabulary)");
    const size_t M = kCapM, qv = size_t(h.fa_value_dim());
    require(b_.attn_q.size() >= M * qv * kFp32 && b_.attn_gate.size() >= M * qv * kFp32 &&
                b_.attn_out.size() >= M * qv * kBf16 &&
                b_.attn_part.size() >= size_t(h.fa_q_heads) * DecodeBuffers::kAttnV2Blocks * M * 258 * kFp32 &&
                b_.x.size() >= M * 2 * h.hidden * kBf16 &&
                b_.partials.size() >= M * size_t(m_.mtp->qkv.shape.N) * kFp32,
            "the card's decode scratch does not hold the MTP head's " + std::to_string(kCapM) + " rows");
    if (mode_ == Mode::TpDraft || mode_ == Mode::TpDraftRows)
      require(b_.x.size() >= M * m_.mtp->down->shape.K * kBf16 && b_.partials.size() >= M * m_.mtp->gate_up->shape.N * kFp32,
              "the card's decode scratch does not hold the MTP head's intermediate at " + std::to_string(kCapM) + " rows");
    require(m_.linears.at({loader::kTopLevel, LinearId::LmHead}).kind == model::WeightKind::Int8,
            "a TP card's draft head is the int8 vocabulary half (loader::load_tp, LmHeadForm::Int8)");
  }
  // The MTP head's descriptor: the model's own, or under TP the one-card descriptor the head was loaded
  // at (TpLink::head) - the card's is half the heads.
  const model::ModelDesc& hd() const { return tp_ && tp_->head ? *tp_->head : d_; }
  size_t head_kv_stride() const {
    return size_t(b_.max_len) * hd().fa_kv_heads * Qwen35::kFaHeadDim * (kv8_ ? 1 : kBf16);
  }
  bool tp_main() const {
    return mode_ == Mode::Tp || mode_ == Mode::TpVerify || mode_ == Mode::TpVerifyTaps || mode_ == Mode::TpRows;
  }
  // a row list (one card's or a TP card's) and a row draft list (the same).
  bool rows() const { return mode_ == Mode::Rows || mode_ == Mode::TpRows; }
  bool draft_rows() const { return mode_ == Mode::DraftRows || mode_ == Mode::TpDraftRows; }
  uint32_t gemv(uint32_t layer, LinearId id, const void* x) { return gemv(layer, id, x, b_.partials); }

  // the gemm_sm row this list binds for a shape, or null (gemv / gemv_i8w): the rule
  // runtime::linear_kind(M, options) - Gemv at M = 1 unless forced - and the shape's kSmallMTuning row.
  // The one-row target lists (one card's or a tp card's, one sequence or a several-request server's: the plain step
  // and verify(0)) bind the row lists' gemm_sm wherever the shape is built at M = 1 (kernels::pool_plain_tuning).
  const kernels::SmallMTuning* small_m(uint32_t K, uint32_t N, uint32_t S, uint32_t layout) const {
    const bool target = mode_ == Mode::Plain || mode_ == Mode::Verify || mode_ == Mode::VerifyTaps ||
                        mode_ == Mode::Tp || mode_ == Mode::TpVerify || mode_ == Mode::TpVerifyTaps;
    if (kCapM == 1 && target && opt_.force_linear == LinearForce::Auto)
      return kernels::pool_plain_tuning(K, N, S, layout);
    return linear_kind(kCapM, opt_) == kernels::LinearKind::SmallM ? kernels::small_m_tuning(K, N, S, layout)
                                                                    : nullptr;
  }

  // gemv_bf16(w, x, out) - src/kernels/gemv_bf16.cl, grid
  // (N/COLS_PER_WG), WG COLS_PER_WG. No split-K: it writes its fp32 output
  // directly, not into `partials`.
  //
  // **The tiling is the kernel's, and it is per shape.** Unlike every other
  // binding in this file the grid divisor is not a constant: it comes from
  // `kernels::gemv_bf16_tiling(N)`, the same function
  // tests/kernels/kernel_table_test.cc uses to name the binary that must exist.
  // `lm_head` (N = 248320) takes `{64, 1}`: 3880 work-groups. `a‖b` (N = 128) takes `{16, 16}`: 8
  // work-groups of 16 K-slice subgroups, 128 hardware threads against 8. One launch per site either way;
  // the split reorders the summation (gemv_bf16.cl names the tree).
  void gemv_bf16(uint32_t layer, LinearId id, const void* x, const l0::Mem& out) {
    const loader::DeviceWeight& w = m_.linears.at({layer, id});
    const model::GemvShape& s = w.shape;
    require(w.kind == model::WeightKind::Bf16, "gemv_bf16 bound to an int4 weight");
    kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(s.N);
    // CaptureOptions::probe_ab_ksplit overrides a||b's K split at M >= 2 (probes only).
    if (id == LinearId::AB && kCapM >= 2 && s.K == 5120 && s.N == 128 && opt_.probe_ab_ksplit)
      t.ksplit = opt_.probe_ab_ksplit;
    require(s.N % t.cols == 0, "gemv_bf16 N is not a multiple of its work-group width");
    require(out.size() >= size_t(kCapM) * s.N * sizeof(float),
            "the bf16 GEMV's output allocation is smaller than its [M][N] fp32 result");
    // The work-group is one lane per column per K slice - the kernel's
    // reqd_work_group_size(COLS_PER_WG / 16 * KSPLIT subgroups of 16).
    // The wide and deep lists' a||b in one launch, rows in groups of 8 on grid dimension 0 (gemv_bf16.cl,
    // ROWG): 8 work-groups a launch had left the card mostly idle; every row keeps its bits.
    if (id == LinearId::AB && wide_rowg()) {
      l0::Kernel& k = kernel(kernels::gemv_bf16_variant(kRowG, s.K, s.N, t, true), "gemv_bf16", t.cols * t.ksplit);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, x);
      k.arg_ptr(2, out.ptr());
      launch(k, kCapM / kRowG, s.N / t.cols);
      return;
    }
    // a||b at 64 rows runs as two 32-row launches - the 64-row build is slower; a
    // row's arithmetic does not depend on M, so every row keeps its bits.
    const uint32_t mr = kCapM == 64 && id == LinearId::AB ? 32 : kCapM;
    for (uint32_t r0 = 0; r0 < kCapM; r0 += mr) {
      split_launches_ += r0 > 0;
      l0::Kernel& k = kernel(kernels::gemv_bf16_variant(mr, s.K, s.N, t), "gemv_bf16", t.cols * t.ksplit);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, static_cast<const uint8_t*>(x) + size_t(r0) * s.K * 2);
      k.arg_ptr(2, static_cast<uint8_t*>(out.ptr()) + size_t(r0) * s.N * sizeof(float));
      launch(k, s.N / t.cols);
    }
  }

  // gemv_i8w(w, scales, x, out) - src/kernels/gemv_i8w.cl, grid N/64, WG 64.
  // The int8 `lm_head` only: int8 rows tiled in `w.mem` (loader::int8_tiled_index, k-major at a head width) and one
  // fp32 scale per row in `w.scales`. Writes the fp32 [M][N] result straight at `out`.
  // the head choice's word when this list carries both heads - a one-card verify list (a tap drafter's
  // too) at 2..8 rows over the int8 head, with its 2-bit copy loaded (LoadedModel::cand_head); null otherwise.
  const void* cand_gate() const {
    const loader::DeviceWeight& lm = m_.linears.at({loader::kTopLevel, LinearId::LmHead});
    const bool on = sb_.head_gate && m_.cand_head && (mode_ == Mode::Verify || mode_ == Mode::VerifyTaps) &&
                    kCapM >= 2 && kCapM <= 8 && lm.kind == model::WeightKind::Int8 &&
                    kernels::small_m_tuning(lm.shape.K, lm.shape.N, 1, 3) &&
                    kernels::small_m_tuning(lm.shape.K, kernels::kHeadCandNc, 1, 2);
    return on ? sb_.head_gate : nullptr;
  }
  // the head on a greedy step (head_gate.h GATE 2; the full head ran its GATE 1 build above, argmax_stage1
  // read its logits): the 2-bit head over the rows into `logits`, df_candidate's top 64 a row, those columns of the
  // int8 head gathered (head_cand.cl) and rescored by gemm_sm_i8w at N 512 with the full head's knobs - so each score
  // is bitwise the full head's - then their argmax into argmax_part for argmax_stage2. The scratch is `partials`,
  // dead since the final norm folded it.
  void head_candidates(const loader::DeviceWeight& lm, const void* gate) {
    namespace kd = kernels::dflash;
    const uint32_t K = lm.shape.K, N = lm.shape.N, C = kernels::kHeadCandC, NC = kernels::kHeadCandNc;
    const kernels::SmallMTuning& t2 = *kernels::small_m_tuning(K, N, 1, 3);
    const kernels::SmallMTuning& tx = *kernels::small_m_tuning(K, NC, 1, 2);
    const size_t chunks = (N + kd::kTopkChunk - 1) / kd::kTopkChunk;
    uint8_t* const part = static_cast<uint8_t*>(b_.partials.ptr());   // fp32 [8][chunks][C][2]
    uint8_t* const cand = part + size_t(8) * chunks * C * 8;            // u32 [8][C]
    uint8_t* const cw = cand + size_t(8) * C * 4;                       // int8 [NC/16][K/16][16][16]
    uint8_t* const cs = cw + size_t(NC) * K;                            // fp32 [NC]
    uint8_t* const score = cs + size_t(NC) * 4;                         // fp32 [8][NC]
    require(score + size_t(8) * NC * 4 <= part + b_.partials.size(), "partials is smaller than the candidate scratch");
    {
      l0::Kernel& k = kernel(kernels::gated_variant(kernels::gemm_sm_variant(kCapM, t2), 2),
                             kernels::gemm_sm_entry(kCapM, t2), kernels::gemm_sm_wg_size(kCapM, t2));
      k.arg_ptr(0, m_.cand_head->mem.ptr());
      k.arg_ptr(1, m_.cand_head->mem.ptr());
      k.arg_ptr(2, b_.x.ptr());
      k.arg_ptr(3, b_.logits.ptr());
      k.arg_ptr(4, gate);
      launch(k, N / kernels::gemm_sm_cols(t2), kernels::gemm_sm_grid_y(t2));
    }
    const std::string cv = kernels::gated_variant(kd::candidate_topk_variant(C), 2);
    {
      l0::Kernel& k = kernel(cv, "df_candidate_select1", kd::kWg);
      k.arg_ptr(0, b_.logits.ptr());
      k.arg_ptr(1, part);
      k.arg_ptr(2, gate);
      launch(k, uint32_t(chunks), kCapM);
    }
    {
      l0::Kernel& k = kernel(cv, "df_candidate_stage2", kd::kWg);
      k.arg_ptr(0, part);
      k.arg_ptr(1, cand);
      k.arg_ptr(2, gate);
      launch(k, kCapM);
    }
    {
      l0::Kernel& k = kernel(kernels::head_cand_variant(K), "head_cand_gather", 256);
      k.arg_ptr(0, lm.mem.ptr());
      k.arg_ptr(1, lm.scales->ptr());
      k.arg_ptr(2, cand);
      k.arg_ptr(3, cw);
      k.arg_ptr(4, cs);
      k.arg_ptr(5, gate);
      launch(k, kCapM * C * (K / 16) / 256);
    }
    {
      l0::Kernel& k = kernel(kernels::gated_variant(kernels::gemm_sm_variant(kCapM, tx), 2),
                             kernels::gemm_sm_entry(kCapM, tx), kernels::gemm_sm_wg_size(kCapM, tx));
      k.arg_ptr(0, cw);
      k.arg_ptr(1, cs);
      k.arg_ptr(2, b_.x.ptr());
      k.arg_ptr(3, score);
      k.arg_ptr(4, gate);
      launch(k, NC / kernels::gemm_sm_cols(tx), kernels::gemm_sm_grid_y(tx));
    }
    {
      l0::Kernel& k = kernel(kernels::head_cand_variant(K), "head_cand_argmax", 256);
      k.arg_ptr(0, score);
      k.arg_ptr(1, cand);
      k.arg_ptr(2, b_.argmax_part.ptr());
      k.arg_ptr(3, gate);
      launch(k, kCapM);
    }
    cand_launches_ += 6;
  }
  // `gate` set (cand_gate), the build that skips itself on a greedy step (head_gate.h GATE 1).
  void gemv_i8w(const loader::DeviceWeight& w, const void* x, const void* out, const void* gate = nullptr) {
    const model::GemvShape& s = w.shape;
    require(w.kind == model::WeightKind::Int8, "gemv_i8w bound to a non-int8 weight");
    require(bool(w.scales), "the int8 lm_head has no fp32 row-scale allocation");
    require(s.N % kernels::kGemvI8wCols == 0, "gemv_i8w N is not a multiple of 64");
    // at M >= 2 a tuned shape binds gemm_sm_i8w - gemv_i8w's arguments and [M][N] output.
    const kernels::SmallMTuning* t = small_m(s.K, s.N, 1, 2);
    require(!gate || t, "a gated int8 head without a gemm_sm_i8w row");
    l0::Kernel& k = t ? kernel(gate ? kernels::gated_variant(kernels::gemm_sm_variant(kCapM, *t), 1)
                                    : kernels::gemm_sm_variant(kCapM, *t),
                               kernels::gemm_sm_entry(kCapM, *t), kernels::gemm_sm_wg_size(kCapM, *t))
                      : kernel(kernels::gemv_i8w_variant(kCapM, s.K, s.N), "gemv_i8w", kernels::kGemvI8wCols);
    k.arg_ptr(0, w.mem.ptr());
    k.arg_ptr(1, w.scales->ptr());
    k.arg_ptr(2, x);
    k.arg_ptr(3, out);
    if (gate) k.arg_ptr(4, gate);
    if (t)
      launch(k, s.N / kernels::gemm_sm_cols(*t), kernels::gemm_sm_grid_y(*t));
    else
      launch(k, s.N / kernels::kGemvI8wCols);
  }

  // The MLP half, identical in both layer kinds: post-norm folding the mixer's
  // partials, gate‖up, SiLU·mul, down. `mixer_s` is the split-K width of the
  // GEMV that produced those partials (out_proj / o_proj, both S = 4).
  void mlp(uint32_t layer, uint32_t mixer_s) {
    const bool nx = norm_x_row(layer, LinearId::GateUp);
    res_norm(mixer_s, at(small_of(layer).norms, sl_.norms_off_post), nx);
    // 0 slices: the norm folded, one card's gate||up wrote silu(g) x u into x itself
    const uint32_t gu_s = gemv(layer, LinearId::GateUp, b_.x.ptr());
    // prep_silu_mul(partials, x_out) - prep.cl, grid (I/256, M) = (68, M)
    // at I = 17408 (one output a lane), WG 256.
    // SILU_S is baked - gate||up's S, or the _S1 build after gemm_sm's 2x8 work-group.
    if (gu_s != 0) {
      l0::Kernel& k = kernel(kernels::gemm_sm_silu_variant(kCapM, d_.intermediate, gu_s,
                                                           d_.shape(LinearId::GateUp).S),
                             "prep_silu_mul", kWgSilu);
      k.arg_ptr(0, b_.partials.ptr());
      k.arg_ptr(1, b_.x.ptr());
      launch(k, (d_.intermediate + kSiluChunk - 1) / kSiluChunk, kCapM);
    }
    gemv(layer, LinearId::Down, b_.x.ptr());
  }

  // A gated-delta-net layer (48 of 64 on Qwen3.8): 12 launches.
  void gdn_layer(uint32_t layer, uint32_t g) {
    // Layer 0 leads the whole step, so there are no previous partials to fold
    // and `resid` is exactly embed_gather's output: the SP0 variant. Every
    // other layer folds the previous layer's `down` (S = 4).
    const bool nx = norm_x_row(layer, LinearId::QkvZ);
    res_norm(layer == 0 ? 0u : d_.ffn_fold_s(), at(small_of(layer).norms, sl_.norms_off_input), nx);
    tap_copy(layer);   // layer - 1's output, when a drafter taps it
    // a||b in the checkpoint's form (ModelDesc::ab): bf16 through gemv_bf16
    // ({16, 16}), or - when the checkpoint quantised in_proj_a / in_proj_b - int4 g64 through gemv.cl at S 1. Either writes fp32 [M][128]
    // straight at ab_out (gemv.cl's out[(s*M + m)*N + n] at s = 0), the layout gdn_step
    // reads at AB_STRIDE; one launch either way, so every launch count is unchanged.
    const auto qkvz_ab = [&] {
      gemv(layer, LinearId::QkvZ, b_.x.ptr());
      if (m_.linears.at({layer, LinearId::AB}).kind == model::WeightKind::Int4) {
        require(m_.linears.at({layer, LinearId::AB}).shape.S == 1,
                "an int4 a||b must be an S = 1 GEMV: gdn_step reads ab_out, not partials");
        gemv(layer, LinearId::AB, b_.x.ptr(), b_.ab_out);
      } else {
        gemv_bf16(layer, LinearId::AB, b_.x.ptr(), b_.ab_out);
      }
    };
    // side by side: qkv||z into partials, a||b into ab_out, both from x - unless qkv||z's NORM_X build writes the x
    // a||b reads
    if (nx)
      qkvz_ab();
    else
      step_.list.group(qkvz_ab);
    if (rows()) gdn_step_rows(layer, g); else gdn_step(layer, g);   // the BATCH_ROWS build
    // prep_gated_head(qkvz_partials, gdn_o, gated_w, x_out) - prep.cl,
    // grid (48 v-heads, M), WG 128. `gated_w` is the GDN block's RMSNormGated
    // weight: plain `w`, and bf16 - the kernel takes it as `const ushort*`, so
    // this is the one small-tensor binding that is not fp32.
    {
      l0::Kernel& k = kernel(kernels::prep_gated_head_variant(kCapM, d_.gdn_k_heads, d_.gdn_v_heads), "prep_gated_head", kWgGated);
      k.arg_ptr(0, b_.partials.ptr());
      k.arg_ptr(1, b_.gdn_o.ptr());
      k.arg_ptr(2, at(small_of(layer).gdn, sl_.gdn_off_gated_norm));
      k.arg_ptr(3, b_.x.ptr());
      launch(k, d_.gdn_v_heads, kCapM);
    }
    gemv(layer, LinearId::OutProj, b_.x.ptr());
    mlp(layer, d_.shape(LinearId::OutProj).S);
  }

  // A full-attention layer (16 of 64 on Qwen3.8): 12 launches.
  void fa_layer(uint32_t layer, uint32_t f) {
    res_norm(d_.ffn_fold_s(), at(small_of(layer).norms, sl_.norms_off_input), norm_x_row(layer, LinearId::Qkv));
    tap_copy(layer);   // layer - 1's output, when a drafter taps it
    gemv(layer, LinearId::Qkv, b_.x.ptr());
    // This FA layer's KV cache slices - bf16 [max_len][4][256] each, indexed by
    // absolute position inside the kernels; at int8 the int8 rows and their
    // fp16 scales [max_len][4] (KvLayout).
    // at the bound slot's KV base (0: the allocation's first position). Paged, the
    // layer's whole cache (the kernels find the slot's rows through its page table).
    const KvLayer kv = b_.kv_lay.at_base(b_.kv_lay.layer(b_.kv_k.ptr(), b_.kv_v.ptr(), f), kv_base());
    void* kk = kv.k;
    void* vv = kv.v;
    // attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v)
    // - src/kernels/attn.cl, grid (24 q-heads + 4 kv-heads, M), WG 256.
    // With a vision tower loaded (LoadedModel::mrope) the _MR build (kernels/mrope.h) ropes the token at pos +
    // Control::rope_shift: a request's images (0: no shift, the plain binary's arithmetic bit for bit); the row build
    // reads each row's own shift from its row table. Without one the plain build.
    // `fa_small` is the layer's FA block (q_norm ‖ k_norm, fp32 1+w) - the same
    // `SmallTensors::gdn` allocation the GDN layers use for their own block.
    if (rows())   // the row build over the main rows
      attn_prep_rows(ctrl(), small_of(layer).gdn.ptr(), kv, false, br_->rows, d_);
    else if (kv8_) {
      // kv8.cl's attn_prep_kv8 - attn_prep's chain, then q rotated (attn_q stays
      // fp32) and K, V rotated and quantised into the int8 rows + scales. Two more args.
      l0::Kernel& k = kernel(pg(kernels::attn_prep_kv8_variant(kCapM, d_.fa_q_heads, d_.fa_kv_heads, m_.mrope)),
                             "attn_prep_kv8", kWgAttn);
      k.arg_ptr(0, ctrl());
      k.arg_ptr(1, b_.partials.ptr());
      k.arg_ptr(2, small_of(layer).gdn.ptr());
      k.arg_ptr(3, m_.rope.ptr());
      k.arg_ptr(4, b_.attn_q.ptr());
      k.arg_ptr(5, b_.attn_gate.ptr());
      k.arg_ptr(6, kv.k);
      k.arg_ptr(7, kv.v);
      k.arg_ptr(8, kv.ks);
      k.arg_ptr(9, kv.vs);
      if (sb_.pages) k.arg_ptr(10, sb_.pages);
      launch(k, d_.fa_q_heads + d_.fa_kv_heads, kCapM);
    } else {
      l0::Kernel& k = kernel(pg(kernels::attn_prep_variant(kCapM, d_.fa_q_heads, d_.fa_kv_heads, m_.mrope)),
                             "attn_prep", kWgAttn);
      k.arg_ptr(0, ctrl());
      k.arg_ptr(1, b_.partials.ptr());
      k.arg_ptr(2, small_of(layer).gdn.ptr());
      k.arg_ptr(3, m_.rope.ptr());
      k.arg_ptr(4, b_.attn_q.ptr());
      k.arg_ptr(5, b_.attn_gate.ptr());
      k.arg_ptr(6, kk);
      k.arg_ptr(7, vv);
      if (sb_.pages) k.arg_ptr(8, sb_.pages);
      launch(k, d_.fa_q_heads + d_.fa_kv_heads, kCapM);
    }
    // Decode attention (attn_pair): v2's fixed grid of (4 kv-heads, kAttnV2Blocks) work-groups, the
    // stride derived per row from Control::pos on the device.
    attn_pair(ctrl(), kv);
    attn_dump(f);
    // o_proj is the one GEMV whose activations are not the shared `x` scratch:
    // attn_reduce writes bf16 [M][6144] into `attn_out`, which is exactly this
    // GEMV's K.
    gemv(layer, LinearId::OProj, b_.attn_out.ptr());
    mlp(layer, d_.shape(LinearId::OProj).S);
  }

  // The token boundary: fold layer 63's MLP into the residual stream under the
  // final norm, project to logits, sample.
  // **`lm_head` is the one launch in the walk whose kernel depends on the
  // checkpoint**. The published checkpoint ships it bf16 and it
  // is a `gemv_bf16`; a checkpoint quantised with `--quant_lm_head` ships it
  // int4 g64 and it is a `gemv`. The loader has already decided which
  // (`Qwen35::lm_head`, by content), so this reads the decision off the loaded
  // weight rather than re-deriving it.
  //
  // **Both write straight into `logits`, and the int4 path needs no kernel
  // change to do it.** `gemv_bf16` has always written its fp32 output
  // directly. `gemv` writes `out[(s*M + m)*N + n]` - at `S = 1` that is exactly
  // `[M][N]`, the layout `argmax_stage1` reads, so binding `logits` as the
  // `out` argument makes the split-K accumulator's degenerate case *be* the
  // logits row. No `partials` slice is involved, no rebinding of `argmax`, no
  // direct-out variant of `gemv.cl`: the S = 1 that the shape needs for
  // occupancy reasons is the same S = 1 that makes this legal.
  //
  // **The sizes, exactly.** At `kCapM = 1` the launch
  // writes `S*kCapM*N*4` = 1*1*248320*4 = **993 280 B**. `logits` is allocated
  // for `DecodeBuffers::kM = 8` tokens in flight - 8*248320*4 = **7 946 240 B**
  // - so there is **8x headroom, not an exact fit**. The `require` in `gemv()`
  // checks the figure the launch actually writes against the allocation, which
  // is a real bound (it would catch a genuinely undersized output) and not a
  // tight one. When M > 1 is turned on the two converge: at `kCapM = kM` the
  // launch fills the allocation exactly, and `logits`' [M][N] layout is
  // already what `out[(s*M + m)*N + n]` produces at S = 1 for every m.
  //
  // The launch COUNT is identical either way (one launch, 774 total). The
  // MODULE count is too, though not trivially: `gemv_bf16_M1_K5120_N248320`
  // stops being opened and `gemv_M1_K5120_N248320_S1_L1` starts, one for one,
  // so `CapturedStep::modules.size()` is 19 on both checkpoints.
  void head() {
    res_norm(d_.ffn_fold_s(), m_.final_norm.ptr());
    tap_copy(d_.layers);   // the last layer's output, when a drafter taps it
    // or an int8 head quantised at load (`--lm-head int8`), a `gemv_i8w`.
    const loader::DeviceWeight& lm = m_.linears.at({loader::kTopLevel, LinearId::LmHead});
    if (lm.kind == model::WeightKind::Int4) {
      gemv(loader::kTopLevel, LinearId::LmHead, b_.x.ptr(), b_.logits);
    } else if (lm.kind == model::WeightKind::Int8) {
      require(b_.logits.size() >= size_t(kCapM) * lm.shape.N * sizeof(float),
              "logits is smaller than the int8 head's [M][N] fp32 result");
      gemv_i8w(lm, b_.x.ptr(), b_.logits.ptr(), cand_gate());
    } else {
      gemv_bf16(loader::kTopLevel, LinearId::LmHead, b_.x.ptr(), b_.logits);
    }
    // argmax_stage1(logits, part) - src/kernels/argmax.cl, grid
    // (kVocab/1024 = 243, M), WG 256.
    if (tp_main()) {   // the card's vocabulary half, the global id and its value into Control (M rows)
      const uint32_t rows = lm.shape.N;
      const std::string v = kernels::tp_argmax_variant(kCapM, rows, tp_->vocab_used, tp_->rank * rows);
      {
        l0::Kernel& k = kernel(v, "tp_argmax_stage1", kWgArgmax);
        k.arg_ptr(0, b_.logits.ptr());
        k.arg_ptr(1, b_.argmax_part.ptr());
        launch(k, (rows + kArgmaxChunk - 1) / kArgmaxChunk, kCapM);
      }
      {
        l0::Kernel& k = kernel(v, "tp_argmax_stage2", kWgArgmax);
        k.arg_ptr(0, ctrl());
        k.arg_ptr(1, b_.argmax_part.ptr());
        launch(k, 1, 1);
      }
      return;
    }
    {
      l0::Kernel& k = kernel(kernels::argmax_stage1_variant(kCapM, d_.vocab_used), "argmax_stage1",
                             kWgArgmax);
      k.arg_ptr(0, b_.logits.ptr());
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, (Qwen35::kVocab + kArgmaxChunk - 1) / kArgmaxChunk, kCapM);
    }
    if (const void* gate = cand_gate()) head_candidates(lm, gate);
    // argmax_stage2(ctrl, part) - argmax.cl, grid (1, 1), WG 256. The
    // only writer of `pos` and `cur_token` inside the list, and therefore the
    // last kernel of the step.
    {
      l0::Kernel& k = kernel(kernels::argmax_stage2_variant(kCapM), "argmax_stage2", kWgArgmax);
      k.arg_ptr(0, ctrl());
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, 1, 1);
    }
  }

  const l0::Mem& spec_mem() const {
    if (tv_) return *tv_->gdn_spec;   // the drafter's verify slots
    require(mtp_->gdn_spec != nullptr, "the slot build needs MtpBuffers::gdn_spec (a tp card's lists keep the rows "
                                       "pending and hold none)");
    return *mtp_->gdn_spec;
  }
  // the bound slot's persistent state (capture.h, SlotBind) - each the buffers' own when not bound.
  void* ctrl() const { return sb_.control ? sb_.control : b_.control.ptr(); }
  uint8_t* state0() const { return static_cast<uint8_t*>(sb_.gdn_state ? sb_.gdn_state : b_.gdn_state.ptr()); }
  uint8_t* ring0() const { return static_cast<uint8_t*>(sb_.conv_ring ? sb_.conv_ring : b_.conv_ring.ptr()); }
  // a slot's tap verify list binds its own states too, one card's and a tp card's.
  uint8_t* spec0() const {
    return static_cast<uint8_t*>(
        sb_.gdn_spec && (!tv_ || mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerifyTaps)
            ? sb_.gdn_spec
            : spec_mem().ptr());
  }
  void* hctl() const { return sb_.hctl ? sb_.hctl : mtp_->hctl.ptr(); }
  // The row table decode attention's row build reads: a row list's main rows, a row draft list's head rows.
  void* rows_table() const { return draft_rows() ? dr_->head_rows : br_->rows; }
  uint8_t* hh() const { return static_cast<uint8_t*>(sb_.hh ? sb_.hh : mtp_->hh.ptr()); }

  // what a tap drafter's verify list needs - its slots (one whole gdn_state each, slot 0
  // being gdn_state itself), the tap buffer at [kM][taps][hidden] and the tapped layers.
  // with pending rows (the DEFERRED build) no slot is read or written - only the tap buffer is needed.
  void check_taps() {
    require(tv_ != nullptr && tv_->taps != nullptr, "a tap verify list needs its tap buffer");
    require(tap_ == nullptr, "a tap verify list is single-card, with no residual tap");
    // one card's lists on the pending rows, and a tp card's (its 16-row list a block of 16)
    if ((mode_ == Mode::VerifyTaps || mode_ == Mode::TpVerifyTaps) && (sb_.gdn_pend || tv_->gdn_pend)) {
      sites_ = tap_sites(d_, tv_->layers);
      require(tv_->taps->size() >= size_t(std::max(kCapM, DecodeBuffers::kM)) * tv_->layers.size() * d_.hidden * kBf16,
              "the tap buffer is smaller than [list rows][taps][hidden] bf16");
      require(kCapM <= DecodeBuffers::kM || !kv8_, "the 16-row tap verify list is built for the bf16 KV cache");
      require(!tv_->tree_scratch || (kCapM == DecodeScratchDims::kWideM && !sb_.pages),
              "a draft tree's list is the one-slot 16-row tap list");
      // the attention's tfix shares the GDN layers' saved states (free between GDN layers: the list runs in order)
      require(!tv_->tree_scratch || tv_->tree_scratch->size() >= kernels::attn_tree_fix_bytes(),
              "the draft tree's scratch is smaller than the tree attention's");
      return;
    }
    require(tv_->gdn_spec != nullptr || sb_.gdn_spec != nullptr, "a tap verify list needs its GDN slots");
    require(tv_->slots == TapVerifyDims::kSlots || (sb_.gdn_spec && tv_->slots == MtpBuffers::kSlots),
            "a tap verify list binds gdn_step_slots_M<M>_N" + std::to_string(TapVerifyDims::kSlots) +
                " (a slot's own states also _N" + std::to_string(MtpBuffers::kSlots) + "): " +
                std::to_string(tv_->slots) + " slots are not built");
    require(kCapM <= tv_->slots, "a tap verify list has at most its slot count of rows");
    require(sb_.gdn_spec || tv_->gdn_spec->size() == gdn_state_stride() * d_.gdn_layers * (tv_->slots - 1),
            "the tap verify slots are not (slots - 1) x " + std::to_string(d_.gdn_layers) +
                " GDN slices");
    sites_ = tap_sites(d_, tv_->layers);   // throws on an empty, unordered or out-of-range list
    require(tv_->taps->size() >= size_t(DecodeBuffers::kM) * tv_->layers.size() * d_.hidden * kBf16,
            "the tap buffer is smaller than [kM][taps][hidden] bf16");
  }

  // after the input fold of layer `site` (or, at site == layers, the final norm's fold),
  // `resid` holds the output of layer site - 1; the taps of that layer go to every row's slot of the
  // tap buffer, one device copy per row (5 x M <= 40 on Qwen3.8's drafter; copies are commands, not
  // launches, exactly as the residual tap above).
  void tap_copy(uint32_t site) {
    const bool rows = this->rows() && br_->taps;   // a row list beside a drafter
    if (mode_ != Mode::VerifyTaps && mode_ != Mode::TpVerifyTaps && !rows) return;
    l0::Mem& taps = rows ? *br_->taps : *tv_->taps;
    const size_t row = size_t(d_.hidden) * kBf16, n = rows ? br_->tap_layers.size() : tv_->layers.size();
    step_.list.group([&] {   // each copy reads `resid` and writes its own (row, tap) slot
      for (uint32_t t : sites_.at(site))
        for (uint32_t m = 0; m < kCapM; ++m)
          step_.list.copy(at(taps, (size_t(m) * n + t) * row), at(b_.resid, size_t(m) * row), row);
    });
  }

  // A layer's small blocks: m_.layer_small is indexed by layer.
  const loader::SmallTensors& small_of(uint32_t layer) const {
    return m_.layer_small[layer];
  }

  // --- the MTP head ---------------------------------------
  //
  // The head is one full-attention layer over fc(cat(pre_fc_norm_embedding(embed(x)),
  // pre_fc_norm_hidden(h))). It runs on its OWN
  // control block `hctl` (MtpBuffers): embed_gather reads the input ids from
  // hctl.cur_token, the attention trio reads the head's position from hctl.pos, and in
  // the draft list argmax_stage2 writes the draft into hctl.cur_token and advances
  // hctl.pos - the chain, with every main-model kernel unchanged.
  //
  // Every head linear is bf16 and writes its [M][N] fp32 output straight into
  // `partials` (gemv_bf16 has no split-K), so every consumer is an S = 1 build: the
  // `_S1` attn_prep and prep_silu_mul, and the SP1 folds.

  // A fold + norm pair on explicit buffers (res_norm() is the main walk's, on b_).
  void fold_norm(const std::string& fold_v, const std::string& finish_v, const void* partials,
                 void* resid, const void* norm_w, void* x_out) {
    const uint32_t g = DecodeBuffers::kNormGroups;
    {
      l0::Kernel& k = kernel(fold_v, "prep_res_fold", kWgResFold);
      k.arg_ptr(0, partials);
      k.arg_ptr(1, resid);
      k.arg_ptr(2, b_.norm_sumsq.ptr());
      launch(k, g, kCapM);
    }
    {
      l0::Kernel& k = kernel(finish_v, "prep_norm_finish", kWgNormFinish);
      k.arg_ptr(0, b_.norm_sumsq.ptr());
      k.arg_ptr(1, resid);
      k.arg_ptr(2, norm_w);
      k.arg_ptr(3, x_out);
      launch(k, g, kCapM);
    }
  }

  void head_gemv(const loader::DeviceWeight& w, const void* x, void* out) {
    const model::GemvShape& s = w.shape;
    require(w.kind == model::WeightKind::Bf16, "the MTP head's linears are bf16");
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(s.N);
    if (wide_rowg()) {   // one launch, rows in groups of 8 (as gemv_bf16 above)
      l0::Kernel& k = kernel(kernels::gemv_bf16_variant(kRowG, s.K, s.N, t, true), "gemv_bf16", t.cols * t.ksplit);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, x);
      k.arg_ptr(2, out);
      launch(k, kCapM / kRowG, s.N / t.cols);
      return;
    }
    // in a deep list, 16-row launches - the 32- and 64-row builds are slower; a
    // row's arithmetic does not depend on M, so every row keeps its bits.
    const uint32_t mr = deep() ? DecodeScratchDims::kWideM : kCapM;
    step_.list.group([&] {   // each row chunk reads its own rows of `x` and writes its own rows of `out`
      for (uint32_t r0 = 0; r0 < kCapM; r0 += mr) {
        split_launches_ += r0 > 0;
        l0::Kernel& k = kernel(kernels::gemv_bf16_variant(mr, s.K, s.N, t), "gemv_bf16", t.cols * t.ksplit);
        k.arg_ptr(0, w.mem.ptr());
        k.arg_ptr(1, static_cast<const uint8_t*>(x) + size_t(r0) * s.K * 2);
        k.arg_ptr(2, static_cast<uint8_t*>(out) + size_t(r0) * s.N * sizeof(float));
        launch(k, s.N / t.cols);
      }
    });
  }

  // The head from its input to its K/V at M rows: embed(hctl.cur_token[m]) and hidden
  // row m of `hidden` ([M][5120] bf16) -> the two pre-fc norms into one [M][10240] row
  // of `x` -> fc -> the residual stream (ZERO_RESID fold) -> input_layernorm -> q||k||v
  // -> attn_prep, which writes K/V at hctl.pos + m of the head's own cache. Leaves the
  // queries in attn_q / attn_gate and the head's residual in `resid`.
  void head_front(const void* hidden) {
    const loader::MtpHead& h = *m_.mtp;
    const model::ModelDesc& hd_ = hd();   // the head's own shapes under TP
    const uint32_t G = DecodeBuffers::kNormGroups, H = hd_.hidden;
    {
      l0::Kernel& k = kernel(kernels::embed_gather_variant(kCapM, hd_.hidden), "embed_gather", kWgEmbed);
      k.arg_ptr(0, hctl());
      k.arg_ptr(1, m_.embed.ptr());
      k.arg_ptr(2, b_.resid.ptr());
      launch(k, 1, kCapM);
    }
    // both pre-fc norms in one fold (grid 2G: the embedding's chunks, then the hidden's) and one finish
    // (grid 2G: x[0:H], then x[H:2H]); each half is the one-source pair's arithmetic, bit for bit. Their 2G x M
    // sums-of-squares go in `partials` (norm_sumsq holds G x M; fc overwrites partials after the finish).
    {
      l0::Kernel& k = kernel(kernels::prep_res_fold_pair_variant(kCapM, H, G), "prep_res_fold", kWgResFold);
      k.arg_ptr(0, b_.norm_sumsq.ptr());   // unread (S_PREV = 0)
      k.arg_ptr(1, b_.resid.ptr());
      k.arg_ptr(2, b_.partials.ptr());
      k.arg_ptr(3, hidden);
      launch(k, 2 * G, kCapM);
    }
    {
      l0::Kernel& k = kernel(kernels::prep_norm_finish_pair_variant(kCapM, H, G, G), "prep_norm_finish", kWgNormFinish);
      k.arg_ptr(0, b_.partials.ptr());
      k.arg_ptr(1, b_.resid.ptr());
      k.arg_ptr(2, at(h.norms, loader::mtp_norm_off(hd_, loader::kMtpNormPreE)));
      k.arg_ptr(3, b_.x.ptr());
      k.arg_ptr(4, hidden);
      k.arg_ptr(5, at(h.norms, loader::mtp_norm_off(hd_, loader::kMtpNormPreH)));
      launch(k, 2 * G, kCapM);
    }
    head_gemv(h.fc, b_.x.ptr(), b_.partials.ptr());
    fold_norm(kernels::prep_res_fold_zero_variant(kCapM, H, G),
              kernels::prep_norm_finish_variant(kCapM, H, G, G), b_.partials.ptr(),
              b_.resid.ptr(), at(h.norms, loader::mtp_norm_off(hd_, loader::kMtpNormInput)), b_.x.ptr());
    head_gemv(h.qkv, b_.x.ptr(), b_.partials.ptr());
    const KvLayer kv = head_kv();
    if (rows() || draft_rows())   // the head's rows over its own table
      attn_prep_rows(hctl(), h.fa.ptr(), kv, true, rows() ? br_->head_rows : dr_->head_rows, hd_);
    else if (kv8_) {   // the head's KV in the main cache's form
      l0::Kernel& k = kernel(pg(kernels::attn_prep_s1_kv8_variant(kCapM, hd_.fa_q_heads, hd_.fa_kv_heads)),
                             "attn_prep_kv8", kWgAttn);
      k.arg_ptr(0, hctl());
      k.arg_ptr(1, b_.partials.ptr());
      k.arg_ptr(2, h.fa.ptr());
      k.arg_ptr(3, m_.rope.ptr());
      k.arg_ptr(4, b_.attn_q.ptr());
      k.arg_ptr(5, b_.attn_gate.ptr());
      k.arg_ptr(6, kv.k);
      k.arg_ptr(7, kv.v);
      k.arg_ptr(8, kv.ks);
      k.arg_ptr(9, kv.vs);
      if (sb_.pages) k.arg_ptr(10, sb_.pages);   // the head's layer has the slot's pages too
      launch(k, hd_.fa_q_heads + hd_.fa_kv_heads, kCapM);
    } else {
      l0::Kernel& k =
          kernel(pg(kernels::attn_prep_s1_variant(kCapM, hd_.fa_q_heads, hd_.fa_kv_heads)), "attn_prep", kWgAttn);
      k.arg_ptr(0, hctl());
      k.arg_ptr(1, b_.partials.ptr());
      k.arg_ptr(2, h.fa.ptr());
      k.arg_ptr(3, m_.rope.ptr());
      k.arg_ptr(4, b_.attn_q.ptr());
      k.arg_ptr(5, b_.attn_gate.ptr());
      k.arg_ptr(6, kv.k);   // layer 0 of the head's cache (at the bound slot's base)
      k.arg_ptr(7, kv.v);
      if (sb_.pages) k.arg_ptr(8, sb_.pages);   // the head's layer has the slot's pages too
      launch(k, hd_.fa_q_heads + hd_.fa_kv_heads, kCapM);
    }
  }

  // The MTP head's one KV layer (MtpBuffers::kv_lay), either form.
  KvLayer head_kv() const {
    return mtp_->kv_lay.at_base(mtp_->kv_lay.layer(mtp_->kv_k.ptr(), mtp_->kv_v.ptr(), 0), kv_base());
  }
  // the bound slot's KV base as a pointer offset - 0 when it is paged (capture.h, SlotBind).
  uint32_t kv_base() const { return sb_.pages ? 0 : sb_.kv_base; }
  // The binary a KV site binds: its paged twin when the slot is paged.
  // a draft tree's list (TapVerify::tree_scratch) binds every attention build's TREE twin: RoPE at the row's depth,
  // the keys of the row's ancestors (src/kernels/tree_desc.h)
  std::string pg(const std::string& v) const { return (sb_.pages ? kernels::kv_paged(v) : v) + (tree() ? "_TREE" : ""); }
  bool tree() const { return mode_ == Mode::VerifyTaps && tv_ && tv_->tree_scratch; }

  // The verify list's tail: only the head's K/V of the M rows are needed (the next
  // drafts attend over them); its output hidden and logits are not, so the walk stops
  // at attn_prep. 8 launches.
  void head_kv_fill(const void* hidden) { head_front(hidden); }

  // The draft list: the whole head at M = 1 on (hctl.cur_token[0], dh) at hctl.pos,
  // its post-mtp.norm hidden back into dh (the chain's next `h`), its logits into
  // MtpBuffers::logits row draft_i_, the argmax into hctl. 21 launches and one copy.
  void draft() {
    const loader::MtpHead& h = *m_.mtp;
    const model::ModelDesc& hd_ = hd();   // the head's own shapes under TP
    const uint32_t G = DecodeBuffers::kNormGroups, H = hd_.hidden;
    void* const dh = draft_rows() ? dr_->dh : mtp_->dh.ptr();   // the rows' chain hidden
    head_front(dh);
    attn_pair(hctl(), head_kv(), hd_);
    head_gemv(h.o, b_.attn_out.ptr(), b_.partials.ptr());
    const std::string fold1 = kernels::prep_res_fold_variant(kCapM, H, 1, G);
    const std::string fin = kernels::prep_norm_finish_variant(kCapM, H, G, G);
    fold_norm(fold1, fin, b_.partials.ptr(), b_.resid.ptr(), at(h.norms, loader::mtp_norm_off(hd_, loader::kMtpNormPost)),
              b_.x.ptr());
    head_gemv(*h.gate_up, b_.x.ptr(), b_.partials.ptr());
    {
      // The HEAD's intermediate (its down linear's K): 17408 on Qwen3.8.
      const uint32_t head_i = h.down->shape.K;
      l0::Kernel& k =
          kernel(kernels::prep_silu_mul_s1_variant(kCapM, head_i), "prep_silu_mul", kWgSilu);
      k.arg_ptr(0, b_.partials.ptr());
      k.arg_ptr(1, b_.x.ptr());
      launch(k, (head_i + kSiluChunk - 1) / kSiluChunk, kCapM);
    }
    head_gemv(*h.down, b_.x.ptr(), b_.partials.ptr());
    fold_norm(fold1, fin, b_.partials.ptr(), b_.resid.ptr(), at(h.norms, loader::mtp_norm_off(hd_, loader::kMtpNormFinal)),
              b_.x.ptr());
    step_.list.copy(dh, b_.x.ptr(), size_t(H) * kBf16 * kCapM);
    float* logits = draft_rows() ? static_cast<float*>(dr_->logits)
                                             : mtp_->logits.as<float>() + size_t(draft_i_) * Qwen35::kVocab;
    const loader::DeviceWeight& lm = m_.linears.at({loader::kTopLevel, LinearId::LmHead});
    if (mode_ == Mode::TpDraft || mode_ == Mode::TpDraftRows) {
      // the card's int8 vocabulary half and tp.cl's argmax over it into hctl (out_token, out_value,
      // cur_token, pos + 1) - the host merges the two cards' winners before the next draft list (TpEngine::draft;
      // a row draft list's M rows, TpEngine::draft_rows).
      gemv_i8w(lm, b_.x.ptr(), logits);
      const uint32_t rows = lm.shape.N;
      const std::string v = kernels::tp_argmax_variant(kCapM, rows, tp_->vocab_used, tp_->rank * rows);
      {
        l0::Kernel& k = kernel(v, "tp_argmax_stage1", kWgArgmax);
        k.arg_ptr(0, logits);
        k.arg_ptr(1, b_.argmax_part.ptr());
        launch(k, (rows + kArgmaxChunk - 1) / kArgmaxChunk, kCapM);
      }
      {
        l0::Kernel& k = kernel(v, "tp_argmax_stage2", kWgArgmax);
        k.arg_ptr(0, hctl());
        k.arg_ptr(1, b_.argmax_part.ptr());
        launch(k, 1, 1);
      }
      return;
    }
    if (lm.kind == model::WeightKind::Int4) {
      const model::GemvShape& s = lm.shape;
      l0::Kernel& k =
          kernel(kernels::gemv_variant(kCapM, s.K, s.N, s.S, s.layout), "gemv", kWgGemv);
      k.arg_ptr(0, lm.mem.ptr());
      k.arg_ptr(1, s.layout == 0 ? lm.scales->ptr() : lm.mem.ptr());
      k.arg_ptr(2, b_.x.ptr());
      k.arg_ptr(3, logits);
      launch(k, s.N / kGemvColsPerWg, s.S);
    } else if (lm.kind == model::WeightKind::Int8) {
      gemv_i8w(lm, b_.x.ptr(), logits);   // the draft reads the same int8 head
    } else {
      head_gemv(lm, b_.x.ptr(), logits);
    }
    {
      l0::Kernel& k = kernel(kernels::argmax_stage1_variant(kCapM, d_.vocab_used), "argmax_stage1",
                             kWgArgmax);
      k.arg_ptr(0, logits);
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, (Qwen35::kVocab + kArgmaxChunk - 1) / kArgmaxChunk, kCapM);
    }
    {
      l0::Kernel& k = kernel(kernels::argmax_stage2_variant(), "argmax_stage2", kWgArgmax);
      k.arg_ptr(0, hctl());
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, 1, 1);
    }
  }

  // the draft's probability, after the draft list's argmax - draft_prob.cl over the logits row this
  // list wrote (a TP card's vocabulary half, or the whole row), its softmax
  // max and normaliser into hctl.draft_stat. argmax_part is free again once the argmax's stage 2 has read it.
  void draft_prob() {
    require(mode_ == Mode::Draft || mode_ == Mode::TpDraft, "the draft probability is a draft list's (one card or TP)");
    float* logits = mtp_->logits.as<float>() + size_t(draft_i_) * Qwen35::kVocab;
    const bool tp = mode_ == Mode::TpDraft;
    const uint32_t rows = tp ? m_.linears.at({loader::kTopLevel, LinearId::LmHead}).shape.N : Qwen35::kVocab;
    const std::string v = kernels::draft_prob_variant(rows, tp ? tp_->vocab_used : d_.vocab_used);
    {
      l0::Kernel& k = kernel(v, "draft_prob_stage1", kWgArgmax);
      k.arg_ptr(0, logits);
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, (rows + kArgmaxChunk - 1) / kArgmaxChunk, 1);
    }
    {
      l0::Kernel& k = kernel(v, "draft_prob_stage2", kWgArgmax);
      k.arg_ptr(0, hctl());
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, 1, 1);
    }
  }

  // The layer a launch belongs to, for its label. `kBoundary` is the six
  // launches outside the layer loop (embed_gather, the final norm's
  // prep_res_fold + prep_norm_finish, lm_head and the two argmax stages).
  static constexpr int kBoundary = -1;
  // the MTP head's launches are labelled "L<layers>" - the layer after the
  // last ("L64" on Qwen3.8).
  int head_layer() const { return static_cast<int>(d_.layers); }
  // One GDN layer's recurrent state, fp32 [v-heads][128][128] (Qwen3.8: 48 heads,
  // 3,145,728 B), and its conv ring, bf16 [kConvRing][conv dim] (Qwen3.8 10240).
  size_t gdn_state_stride() const {
    return size_t(d_.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * kFp32;
  }
  size_t conv_ring_stride() const {
    return size_t(DecodeBuffers::kConvRing) * d_.gdn_conv_dim() * kBf16;
  }

  l0::Context& ctx_;
  const loader::LoadedModel& m_;
  // the model this list is for (layer counts, intermediate, GEMV rows).
  const model::ModelDesc& d_ = *m_.desc;
  const loader::SmallLayout sl_ = d_.small_layout();   // the small blocks' offsets
  DecodeBuffers& b_;
  l0::Mem* tap_;
  ProfileEvents* prof_;
  // The list's M (rows in flight). Named like the constant it replaced so the
  // binding sites read unchanged; set once, before the walk.
  const uint32_t kCapM;
  size_t split_launches_ = 0;
  size_t cand_launches_ = 0;    // the greedy head's six launches (head_candidates)   // the further launches of a deep list's row-chunked bf16 GEMVs
  const void* norm_x_ = nullptr;   // a deferred norm's weight, for the next gemv() (res_norm)
  const MtpBuffers* mtp_;
  const Mode mode_;
  const uint32_t draft_i_;
  // the buffers' KV form decides every KV writer and reader this walk binds.
  const bool kv8_ = b_.kv_lay.form == KvCache::Int8;
  // which linear kernel the walk binds at kCapM (runtime/gemv_kind.h); Auto unless a test forces it.
  // `opt_.force_attn` likewise for the verify attention (runtime/verify_attn.h); the attention this walk
  // binds is decided in check_sizes by the rule at row 0's capture-time key count `vattn_keys_`.
  CaptureOptions opt_{};
  uint32_t vattn_keys_ = 1;
  VerifyAttn vattn_ = VerifyAttn::V2;
  bool pool_attn_ = false;   // vattn_ is the several-request server's one form (kPoolAttnBlocks)
  CapturedStep step_;
  size_t kv_stride_ = 0;
  int layer_ = kBoundary;
  std::string pending_entry_, pending_variant_;
  // a tap drafter's verify list - its slots, taps and copy sites (null / empty otherwise).
  const TapVerify* tv_ = nullptr;
  const TpLink* tp_ = nullptr;
  uint32_t tp_s_ = 0;            // the crossing's slices (the row-parallel linears' S)
  std::vector<std::vector<uint32_t>> sites_;
  const BatchRowsBind* br_ = nullptr;   // build_rows' table, pools and head bindings
  SlotBind sb_{};                        // the bound slot (capture.h; all null: the buffers' own)
  const DraftRowsBind* dr_ = nullptr;    // build_draft_rows' table, Control, rows and logits
  bool prob_ = false;                    // the draft list ends with draft_prob
};

}  // namespace

size_t tp_launches(const model::ModelDesc& d, bool folded) {
  return decode_launches(d) + (folded ? 0 : 2 * size_t(d.layers));
}
size_t tp_verify_launches(const model::ModelDesc& d) { return tp_launches(d, true) + 8; }
size_t tp_rows_launches(const model::ModelDesc& d, bool head, uint32_t M) {
  // past 8 rows: each row-parallel linear's own tp_send (2 a layer) and the delta-net step's prep launch
  return tp_launches(d, true) + (M > DecodeBuffers::kM ? 2 * size_t(d.layers) + d.gdn_layers : 0) + (head ? 9 : 0);
}

CapturedStep build_tp_rows(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const BatchRowsBind& br,
                           const TpLink& link, uint32_t M, ProfileEvents* prof) {
  if (M < 2 || (M > DecodeBuffers::kM && M != 16 && M != DecodeScratchDims::kWideRowsM))
    throw std::runtime_error("runtime::build_tp_rows: M " + std::to_string(M) + " is outside [2, " +
                             std::to_string(DecodeBuffers::kM) + "] and not 16 or 32");
  return Capture(ctx, m, b, br, link, M, prof).run();
}

CapturedStep build_tp_draft_rows(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b,
                                 const MtpBuffers& mtp, const DraftRowsBind& dr, const TpLink& link, uint32_t M) {
  if (M < 2 || M > kTpDraftRows)
    throw std::runtime_error("runtime::build_tp_draft_rows: M " + std::to_string(M) + " is outside [2, " +
                             std::to_string(kTpDraftRows) + "]");
  return Capture(ctx, m, b, mtp, dr, link, M).run();
}

CapturedStep build_tp(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const TpLink& link,
                      l0::Mem* debug_resid, const SlotBind& slot) {
  return Capture(ctx, m, b, debug_resid, link).slot(slot).run();
}

CapturedStep build_tp_verify(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const MtpBuffers& mtp,
                             const TpLink& link, uint32_t M, const CaptureOptions& opt, const SlotBind& slot) {
  if (M == 0 || M > mtp.slots || M > MtpBuffers::kSlots)
    throw std::runtime_error("runtime::build_tp_verify: M " + std::to_string(M) + " is outside [1, " +
                             std::to_string(MtpBuffers::kSlots) + "]");
  return Capture(ctx, m, b, mtp, link, M, Mode::TpVerify, 0).options(opt).slot(slot).run();
}

CapturedStep build_tp_draft(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const MtpBuffers& mtp,
                            const TpLink& link, uint32_t i, bool prob, const SlotBind& slot) {
  if (i >= MtpBuffers::kMaxK)
    throw std::runtime_error("runtime::build_tp_draft: draft index " + std::to_string(i) + " is outside [0, " +
                             std::to_string(MtpBuffers::kMaxK) + ")");
  return Capture(ctx, m, b, mtp, link, 1, Mode::TpDraft, i).prob(prob).slot(slot).run();
}

size_t decode_launches(const model::ModelDesc& d) {
  return 1 + size_t(d.layers) * 12 + 5;
}

// the head's KV fill (head_front: embed, the pre-fc norms' fold and finish (both norms in one
// pair), fc, the zero-residual fold pair, q||k||v, attn_prep) after the decode list at M rows.
size_t verify_launches(const model::ModelDesc& d) { return decode_launches(d) + 8; }

// the row list - the decode list, and with the head its KV fill plus the gather (capture.h, build_rows).
std::vector<std::string> rows_tree_names(const model::ModelDesc& d, bool kv8) {
  std::vector<std::string> names = {
      kernels::kv_paged(kernels::attn_verify_dpas_rows_variant(kPoolAttnBlocks, kv8, d.fa_q_heads, d.fa_kv_heads)),
      kernels::gdn_rows_prep_variant(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads),
      kernels::gdn_step_rows_wide_variant(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads),
      kernels::gdn_step_rows_defer_variant(DecodeScratchDims::kM, d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads)};
  for (std::string& n : names) n += kTreeForm;
  return names;
}

bool rows_trees_built(const model::ModelDesc& d, bool kv8) {
  return kernels::gdn_defer_built(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads) &&
         std::ranges::all_of(rows_tree_names(d, kv8),
                             [](const std::string& n) { return std::filesystem::exists(kernels::path(n)); });
}

// A request of n rows keeps at most n / 3 states at once, those of a request whose first row is m0 from slot m0 / 3 on.
size_t tree_states_bytes(const model::ModelDesc& d, uint32_t M) {
  constexpr size_t kD = Qwen35::kGdnHeadDim;
  return size_t(M / 3) * d.gdn_v_heads * kD * kD * kFp32;
}

size_t rows_launches(const model::ModelDesc& d, bool head, uint32_t M) {
  // past 8 rows the delta-net step's prep launch a layer
  return (head ? verify_launches(d) + 1 : decode_launches(d)) + (M > DecodeScratchDims::kM ? d.gdn_layers : 0);
}

// head_front 8, the attention pair 2, o 1, the post norm pair 2, the FFN (gate||up,
// SiLU, down: 3), the final norm pair 2,
// lm_head and the two argmax stages 3.
size_t draft_launches(const model::ModelDesc&) {
  return 8 + 2 + 1 + 2 + 3 + 2 + 3;
}

ProfileEvents::ProfileEvents(l0::Context& ctx) : pool(ctx, kProfileCapacity) {
  // Reserve rather than let `build` grow it: 1024 events is 24 KB of host
  // vector and the reservation keeps every reference `build` hands to the
  // command list stable for the whole walk.
  events.reserve(kProfileCapacity);
}

CapturedStep build(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b,
                   l0::Mem* debug_resid, ProfileEvents* prof, uint32_t M, const CaptureOptions& opt,
                   const SlotBind& slot) {
  if (M == 0 || M > DecodeBuffers::kM)
    throw std::runtime_error("runtime::build: M " + std::to_string(M) + " is outside [1, " +
                             std::to_string(DecodeBuffers::kM) + "]");
  return Capture(ctx, m, b, debug_resid, prof, M).options(opt).slot(slot).run();
}

CapturedStep build_verify(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b,
                          const MtpBuffers& mtp, uint32_t M, ProfileEvents* prof, const CaptureOptions& opt,
                          const SlotBind& slot) {
  // up to the buffers' slot count (kSlots = 4 on every engine; 8 for
  // probe_mtp_steps' M = 5..8 lists), never past DecodeBuffers::kM.
  // or the one-card wide list at DecodeScratchDims::kWideM rows (the deferred GDN build: SlotBind's
  // gdn_pend).
  // or a deep list at 32 / 64 rows (the chain's scratch too).
  const bool wide = slot.gdn_pend != nullptr &&
                    (M == DecodeScratchDims::kWideM || ((M == 32 || M == 64) && slot.gdn_x && slot.conv_x));
  if (M == 0 || (!wide && (M > mtp.slots || M > DecodeBuffers::kM)))
    throw std::runtime_error("runtime::build_verify: M " + std::to_string(M) +
                             " is outside [1, " + std::to_string(mtp.slots) +
                             "] (MtpBuffers::slots)");
  return Capture(ctx, m, b, nullptr, prof, M, &mtp, Mode::Verify).options(opt).slot(slot).run();
}

CapturedStep build_verify_taps(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b,
                               const TapVerify& tv, uint32_t M, const CaptureOptions& opt, const SlotBind& slot) {
  // with pending rows (the DEFERRED build) the rows need no slot each - only the list's rows bound M; one card's
  // pending rows also take the 16-row list (DecodeScratchDims::kWideM: a drafter's block of 16).
  const bool deferred = slot.gdn_pend || tv.gdn_pend;
  const uint32_t most = deferred ? DecodeBuffers::kM : std::min(tv.slots, DecodeBuffers::kM);
  if (M == 0 || (M > most && !(deferred && M == DecodeScratchDims::kWideM)))
    throw std::runtime_error("runtime::build_verify_taps: M " + std::to_string(M) + " is outside [1, " +
                             std::to_string(most) + "] (TapVerify::slots, or the list's rows with pending rows: "
                             "also " + std::to_string(DecodeScratchDims::kWideM) + ")");
  return Capture(ctx, m, b, tv, M).options(opt).slot(slot).run();
}

CapturedStep build_tp_verify_taps(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const TapVerify& tv,
                                  const TpLink& link, uint32_t M, const CaptureOptions& opt, const SlotBind& slot) {
  // with pending rows also the 16-row list (a drafter's block of 16), as one card's
  const bool wide = (slot.gdn_pend || tv.gdn_pend) && M == DecodeScratchDims::kWideM;
  if (M == 0 || ((M > tv.slots || M > DecodeBuffers::kM) && !wide))
    throw std::runtime_error("runtime::build_tp_verify_taps: M " + std::to_string(M) + " is outside [1, " +
                             std::to_string(tv.slots) + "] (TapVerify::slots; with pending rows also " +
                             std::to_string(DecodeScratchDims::kWideM) + ")");
  return Capture(ctx, m, b, tv, link, M).options(opt).slot(slot).run();
}

CapturedStep build_gdn_flush(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const SlotBind& slot) {
  return Capture(ctx, m, b, nullptr, nullptr, 1, nullptr, Mode::GdnFlush).slot(slot).run();
}

CapturedStep build_draft(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b,
                         const MtpBuffers& mtp, uint32_t i, const SlotBind& slot, bool prob) {
  return Capture(ctx, m, b, nullptr, nullptr, 1, &mtp, Mode::Draft, i).slot(slot).prob(prob).run();
}

CapturedStep build_draft_rows(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const MtpBuffers& mtp,
                              const DraftRowsBind& dr, uint32_t M) {
  if (M < 2 || M > DecodeBuffers::kM)
    throw std::runtime_error("runtime::build_draft_rows: M " + std::to_string(M) + " is outside [2, " +
                             std::to_string(DecodeBuffers::kM) + "] (one row is build_draft's list)");
  return Capture(ctx, m, b, mtp, dr, M).run();
}

CapturedStep build_rows(l0::Context& ctx, const loader::LoadedModel& m, DecodeBuffers& b, const BatchRowsBind& br,
                        uint32_t M, ProfileEvents* prof) {
  if (M == 0 || (M > DecodeBuffers::kM && M != 16 && M != DecodeScratchDims::kWideRowsM))   // 16, 32
    throw std::runtime_error("runtime::build_rows: M " + std::to_string(M) + " is outside [1, " +
                             std::to_string(DecodeBuffers::kM) + "] and not 16 or 32");
  return Capture(ctx, m, b, br, M, prof).run();
}

}  // namespace runtime
