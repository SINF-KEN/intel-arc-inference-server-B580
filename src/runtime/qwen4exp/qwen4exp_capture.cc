#include "runtime/qwen4exp/qwen4exp_capture.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "kernels/tp_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "loader/qwen4exp_layout.h"
#include "runtime/control.h"
#include "runtime/tp_protocol.h"

// qwen4exp_capture.cc - one device's Qwen3.8-Flash-Next decode list (qwen4exp_capture.h has the walk in one
// table) and, verify and draft lists. Every binding site names the kernel it honours; argument
// orders are each __kernel's, in src/kernels/qwen4exp/*.cl and the reused sources.
namespace runtime::qwen4exp {
namespace {

namespace kq = kernels::qwen4exp;
using kq::HcSrc;

static_assert(kRouteWords == kq::route::kWords, "the route row's width moved");
static_assert(kListMax == kq::kListMax && kListRow == kq::kListRow && kCountWord == kq::kCountWord,
              "the selection row moved (runtime/qwen4exp/qwen4exp_sizes.h vs kernels/qwen4exp_kernels.h)");
static_assert(kAttnTgt == kq::kAttnTgt && kAttnPart == kq::kAttnPart && kIdxTail == kq::kTailSlots &&
                  kPleRing == kq::kPleRing && kPleConsts == kq::kPleConsts,
              "the attention slices / tail ring / PLE rings moved");
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4,
              "runtime::Control and CTRL_DEFINES disagree");
static_assert(kM == 1, "the Qwen3.8-Flash-Next decode binaries are M = 1 only");
static_assert(kVerifyRows == kq::kMtpVerifyRows, "the verify rows moved (sizes vs kernels)");
static_assert(offsetof(Control, gdn_pend) == 30 * 4, "gdn_step's CTRL_PEND (30) is not Control::gdn_pend");

constexpr uint32_t kWgGdn = 256, kGdnChunks = 4, kWgGated = 128, kWgAttnPrep = 256;
constexpr uint32_t kWgSilu = 256;   // prep.cl WG_SILU = SILU_CHUNK: one output a lane

uint8_t* at(const l0::Mem& m, size_t off) { return static_cast<uint8_t*>(m.ptr()) + off; }

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::build: " + what);
}

class Walk {
 public:
  Walk(l0::Context& ctx, const loader::Q4LoadedModel& m, const loader::Q4DevicePart& part, Qwen4ExpBuffers& b,
       l0::Mem* tap, const l0::Mem* injected, const ListSpec& spec, const MtpBinding* mtp, const Q4TpBinding* tp)
      : ctx_(ctx), m_(m), part_(part), d_(m.desc), c_(tp ? *tp->card : m.desc), b_(&b), tap_(tap),
        injected_(injected), spec_(spec), mtp_(mtp), tp_(tp), M_(spec.M), ctrl_(b.control.ptr()),
        step_{grouped(spec.kind) ? l0::CmdList::regular_grouped(ctx) : l0::CmdList::regular(ctx), 0, {}, {}, {}} {}

  // The plain step, the verify lists (every row count, several requests' rows) and their commit run independent
  // launches side by side (side_by_side).
  // The head's draft steps and the GDN flush stay in-order lists.
  static bool grouped(ListKind k) {
    return k == ListKind::Decode || k == ListKind::Verify || k == ListKind::Wide || k == ListKind::WideCommit;
  }

  CapturedStep run() {
    if (spec_.kind == ListKind::WideCommit) return wide_commit();   // its launches read its host Controls only
    if (b_->control_host) step_.list.copy(b_->control.ptr(), b_->control_host, sizeof(Control));   // the host's in
    if (spec_.kind == ListKind::GdnFlush) return gdn_flush();
    if (rows()) {
      check_rows();
      if (tp_) check_tp();   // the shared rows: the card's 16-row list's binaries
      each_run([&](Qwen4ExpBuffers&, uint32_t) {
        if (tp_)
          check_tp();
        else
          check();
        if (b_->control_host) step_.list.copy(b_->control.ptr(), b_->control_host, sizeof(Control));
      });
    } else if (tp_) {
      check_tp();
    } else {
      check();
    }
    const uint32_t dev = part_.device;
    const bool last = tp_ || dev + 1 == b_->placement.devices;
    if (spec_.kind == ListKind::Draft) {
      if (rows())
        draft_rows_step();
      else if (tp_ && !part_.mtp)
        draft_head_half();
      else
        draft_step();
    } else {
      if (dev == 0 || tp_) {
        embed();
        src_ = HcSrc::Embed;
      }
      for (uint32_t l = part_.first; l < part_.end; ++l) {
        layer_ = int(l);
        layer(l);
      }
      layer_ = -1;
      if (last) head();
      if (rows() && spec_.runs.front().mtp)
        head_kv_rows();
      else if (last && verifying() && mtp_ && (!tp_ || part_.mtp))
        head_kv_pass();
    }
    if (rows()) {   // the runs' launches are their own lists', the shared ones the list's rows'
      flush_tail();
      require(step_.kernels.size() == step_.kernel_count && step_.labels.size() == step_.kernel_count,
              "a Kernel was created but never launched, or a launch went unlabelled");
      each_run([&](Qwen4ExpBuffers&, uint32_t) {
        if (b_->control_host) step_.list.copy(b_->control_host, b_->control.ptr(), sizeof(Control));
      });
      close_list();
      return std::move(step_);
    }
    size_t want = 0;
    switch (spec_.kind) {
      case ListKind::Decode:
        want = tp_ ? tp_device_launches(d_) : device_launches(d_, b_->placement, dev, injected_ != nullptr);
        want += cpu_moe_finishes_;
        break;
      case ListKind::Verify:
        want = tp_ ? tp_verify_launches(d_, M_, part_.mtp != nullptr)
                   : verify_device_launches(d_, b_->placement, dev, M_);
        if (spec_.df_taps && last && !tp_) want -= 10 + M_;   // no head's KV pass beside the drafter
        want += df_taps_here();
        want += cpu_moe_finishes_;
        break;
      case ListKind::Wide:
        want = tp_ ? tp_wide_launches(d_, M_, part_.mtp != nullptr)
                   : wide_device_launches(d_, b_->placement, dev, M_, mtp_ != nullptr);
        want += df_taps_here();
        want -= folds_;   // the combines the HC tails took into their sources' launches
        break;
      case ListKind::Draft:
        want = tp_ && !part_.mtp ? kTpDraftHeadLaunches : draft_launches(spec_.select, d_.dense());
        break;
      case ListKind::GdnFlush:
      case ListKind::WideCommit: break;
    }
    require(step_.kernel_count == want, "device " + std::to_string(dev) + "'s " + kind_name() + " list has " +
                                            std::to_string(step_.kernel_count) + " launches, not the " +
                                            std::to_string(want) + " runtime::qwen4exp gives" +
                                            (injected_ ? " (injected)" : "") + ")");
    require(step_.kernels.size() == step_.kernel_count, "a Kernel was created but never launched");
    require(step_.labels.size() == step_.kernel_count, "a launch went unlabelled");
    close_list();
    return std::move(step_);
  }

  // the list's last command: the Control back to the host's copy (one card), then close
  void close_list() {
    flush_tail();
    if (b_->control_host) step_.list.copy(b_->control_host, b_->control.ptr(), sizeof(Control));
    step_.list.close();
  }

 private:
  std::string kind_name() const {
    switch (spec_.kind) {
      case ListKind::Decode: return "decode";
      case ListKind::Verify: return "verify (M = " + std::to_string(M_) + ")";
      case ListKind::Draft: return "draft step " + std::to_string(spec_.draft);
      case ListKind::GdnFlush: return "GDN flush";
      case ListKind::Wide: return std::to_string(M_) + "-row verify";
      case ListKind::WideCommit: return std::to_string(b_->rows) + "-row commit";
    }
    return "?";
  }
  // The verify lists' arm of the walk (the deferred GDN step, the head's KV pass): the narrow lists and the wide-form
  // ones (16 rows, 5..8 rows).
  bool verifying() const { return spec_.kind == ListKind::Verify || spec_.kind == ListKind::Wide; }
  // (under tp the shared rows of a verify over several requests are the 16-row list's form)
  bool wide() const { return spec_.kind == ListKind::Wide || run_wide_ || (tp_ && rows() && !in_run_); }
  // a verify over several requests (ListSpec::runs)
  bool rows() const { return !spec_.runs.empty() && !alone_; }
  // each run in turn as its own verify list: its buffers, Control and head at kVerifyRows rows; fn(the list's
  // shared rows, the run's first row among them)
  template <class F>
  void each_run(F fn) {
    Qwen4ExpBuffers* const shared = b_;
    const MtpBinding* const head = mtp_;
    const uint32_t M = M_;
    void* const ctl = ctrl_;
    const bool draft = spec_.kind == ListKind::Draft;   // a draft run is one row, its step its own (alone_)
    uint32_t r0 = 0;
    for (size_t i = 0; i < spec_.runs.size(); ++i) {
      const uint32_t n = draft ? 1 : spec_.runs[i].rows;
      b_ = spec_.runs[i].b;
      mtp_ = spec_.runs[i].mtp;
      M_ = n;
      ctrl_ = draft ? mtp_->bufs->hctl.ptr() : b_->control.ptr();
      alone_ = draft;
      run_wide_ = n > kVerifyRows;
      in_run_ = true;
      fn(*shared, r0);
      r0 += n;
    }
    alone_ = false;
    run_wide_ = false;
    in_run_ = false;
    b_ = shared;
    mtp_ = head;
    M_ = M;
    ctrl_ = ctl;
  }
  void check_rows() {
    if (spec_.kind == ListKind::Draft) {
      require(!tp_ && !tap_ && !injected_ && b_->placement.devices == 1 && M_ >= 2 && M_ <= kVerifyRows &&
                  spec_.runs.size() == M_ && M_ <= b_->rows && spec_.draft < kMaxDraft && part_.mtp && part_.mtp_mixer,
              "a draft over several requests is one card's, one row a request, 2..kVerifyRows, with the head");
      for (const RowRun& r : spec_.runs) require(r.b && r.mtp && r.b != b_, "a run's own buffers and head");
      require(std::ifstream(kernels::path(part_.lm_head->kind == model::WeightKind::Int8
                                              ? kernels::gemv_i8w_variant(M_, d_.hidden, d_.vocab)
                                              : kernels::gemv_bf16_variant(M_, d_.hidden, d_.vocab,
                                                                           kernels::gemv_bf16_tiling(d_.vocab))))
                  .good(),
              "the head GEMV at the draft rows is not compiled");
      return;
    }
    require(spec_.kind == ListKind::Verify && !tap_ && !injected_,
            "a verify over several requests is one card's (with the MTP head or the drafter's taps) or a tp card's "
            "(the drafter's, its 16-row crossings), no debug tap or injection");
    uint32_t rows = 0;
    for (const RowRun& r : spec_.runs) rows += r.rows;
    // the 32-row list over up to 8 requests' 4 rows: a tp card's, or one card's beside the drafter; a tp card's 64-row
    // one over up to 16
    const bool all32 = (((tp_ || spec_.df_taps) && M_ == kq::kTpRows) || (tp_ && M_ == kq::kTpRows64)) &&
                       spec_.runs.size() <= M_ / kVerifyRows &&
                       std::ranges::all_of(spec_.runs, [](const RowRun& r) { return r.rows == kVerifyRows; });
    // beside the drafter a narrow list: up to 16 requests at 1 or 2 rows each, at narrow_width's rows
    const uint32_t stride = spec_.runs.empty() ? 0 : spec_.runs[0].rows;
    const bool narrow = (tp_ || spec_.df_taps) && (stride == 1 || stride == 2) && spec_.runs.size() <= 16 &&
                        M_ == narrow_width(uint32_t(spec_.runs.size()), stride) &&
                        std::ranges::all_of(spec_.runs, [&](const RowRun& r) { return r.rows == stride; });
    require((M_ == kWideRows || all32 || narrow || (M_ == kDfRows && spec_.runs.size() == 2 && (spec_.df_taps || tp_))) &&
                rows <= M_ && M_ <= b_->rows,
            "a verify over several requests is a 16-row list of its runs' rows (the rows past them idle), beside the "
            "drafter an 8-row one of two requests' 4, or a 32-row one of up to 8 requests' 4 (a tp card's, or one "
            "card's beside the drafter), or a tp card's 64-row one of up to 16, or a narrow one of up to 16 requests' "
            "1 or 2");
    // beside the drafter (df_taps: every row's taps, row r at row r; under tp card 0's) no run has a head; its runs
    // kVerifyRows or kDfRows (a narrow list's 1 or 2)
    const bool df = spec_.df_taps || tp_;
    for (const RowRun& r : spec_.runs)
      require(r.b && (r.mtp != nullptr) != df && r.b != b_ && r.b->rows >= r.rows &&
                  (r.rows == kVerifyRows || (r.rows == kDfRows && df) || narrow),
              "a run's own buffers, and its head (MTP) or none (the drafter); kVerifyRows rows, or kDfRows beside the "
              "drafter");
  }

  // The descriptor's shape set: the q4_ and reused binaries' names (check() refuses a descriptor of none).
  const kq::Q4Shapes& sh() const { return kq::shapes(d_); }

  void check() {
    // The kernels' shapes are the descriptor's shape set's (kernels::qwen4exp::shapes_of matched its widths); what
    // every set's binaries bake besides: the hyper-connections' 4 streams and low rank, 256-dim attention and 128-dim
    // GDN heads, blocks of 4 and the top 512, the vocabulary, the PLE's EOS and conv, the 64 RoPE dims, the GDN conv's
    // 4 taps.
    require(kq::shapes_of(d_) != nullptr, d_.name + "'s widths are no built shape set (kernels::qwen4exp::kShapeSets)");
    require(d_.hc == kq::kHc && d_.head_dim == kq::kHd &&
                d_.idx_compress == kq::kBlock && d_.block_topk() == kq::kTopBlocks && d_.shared_inter == d_.moe_inter &&
                d_.vocab == kq::kVocab && d_.vocab_used == kq::kVocabUsed && d_.gdn_head == kq::kGdnHd &&
                (!d_.has_ple() || (d_.ple_eos == kq::kPleEos && d_.ple_dilation == 3 && d_.ple_conv_taps == 4)) &&
                d_.rope_dims == kq::kRopeDims && d_.conv_taps == kq::kConvTaps,
            "the descriptor is not its shape set's (" + d_.name + "); the kernels bake it");
    require(&b_->desc == &d_ || b_->desc.layers == d_.layers, "the buffers were sized for another descriptor");
    require(part_.device == b_->device, "the part is device " + std::to_string(part_.device) + ", the buffers device " +
                                           std::to_string(b_->device));
    require(part_.first == 0 && part_.end == b_->placement.layers && part_.layers.size() == part_.end - part_.first,
            "the loaded part's layers are not the placement's");
    const bool last = part_.device + 1 == b_->placement.devices;
    if (part_.device == 0) require(bool(part_.embed), "device 0 holds no embedding");
    if (last) require(part_.final_mixer && part_.lm_head, "the last device holds no final mixer / head");
    if (loader::q4_device_has_qsa(d_, b_->placement, part_.device, false))
      require(part_.rope && part_.rope->size() >= d_.rope_table_bytes(b_->max_len), "the RoPE table is shorter than max_len");
    if (b_->holds_ple())
      require(m_.ple_device == part_.device && m_.ple.ptrs && m_.ple.s.size() == d_.ple_heads &&
                  (m_.ple.q.size() == d_.ple_heads || b_->ple_stage),
              "the PLE layer's device holds no PLE pointer table (or, its q rows on the drive, no staging rows)");
    require(pooled(b_->desc) == (b_->pool != nullptr && b_->pages != nullptr),
            "several requests read their KV from the device's pool through a page table, one request its own");
    const PersistentSizes ps = persistent_sizes(d_, b_->placement, b_->max_len);
    require(b_->kv.size() == ps.kv && b_->idx_keys.size() == ps.idx_keys && b_->idx_tail.size() == ps.idx_tail &&
                b_->gdn_state.size() == ps.gdn_state && b_->ple.size() == ps.ple,
            "the persistent groups are not persistent_sizes'");
    const ScratchSizes ss = scratch_sizes(d_, b_->max_len, b_->rows);
    require(b_->partials.size() == ss.partials && b_->routes.size() == ss.routes && b_->list.size() == ss.list &&
                b_->scores.size() == ss.scores && b_->attn_part.size() == ss.attn_part && b_->logits.size() == ss.logits,
            "the decode scratch is not runtime::qwen4exp::scratch_sizes'");
    require(M_ >= 1 && M_ <= b_->rows, "a " + kind_name() + " list of " + std::to_string(M_) + " rows over buffers of " +
                                          std::to_string(b_->rows));
    if (tap_) require(spec_.kind == ListKind::Decode && tap_->size() >= tap_bytes(d_), "the tap is a decode list's, [layers][M][10240]");
    if (injected_)
      require(spec_.kind == ListKind::Decode && injected_->size() >= injected_bytes(d_), "the injected rows are a decode list's");
    require(d_.linear(model::Q4LinearId::GdnQkvz).shape.S == 1 && d_.qkvg_s == 2 && d_.gdn_out_s == 8 && d_.o_s == 8,
            "the int4 cells moved from S1 / S2 / S8 / S8 (the names spell them)");
    const bool int8 = part_.lm_head ? part_.lm_head->kind == model::WeightKind::Int8 : false;
    const bool bf16s = m_.ple.scale == loader::Q4PleScale::Bf16;
    std::vector<std::string> need;
    const bool df = spec_.df_taps != nullptr;
    if (df)
      require((spec_.kind == ListKind::Verify || wide()) && spec_.df_layers && !mtp_,
              "the drafter's taps are a verify list's, without the MTP head's binding");
    if (spec_.kind != ListKind::Decode) {
      require(df || (mtp_ && mtp_->bufs && mtp_->embed), "a " + kind_name() + " list without the MTP head's binding");
      require(b_->rows >= kVerifyRows && b_->gdn_pend, "the MTP lists need the buffers' verify rows and GDN pending "
                                                     "rows");
      if (wide())
        require((M_ == kWideRows || (M_ > kVerifyRows && M_ <= kDfRows)) && M_ <= b_->rows && !tp_ &&
                    (count_qsa_here() == 0 ||
                     (b_->wide_idx && b_->wide_idx->size() >= count_qsa_here() * size_t(b_->rows) * d_.idx_n() * 4)),
                "the wide-form list is M = 16 or 5..8 on one card, over the buffers' indexer rows");
      if (b_->holds_ple()) require(b_->ple_gated && b_->ple_gn, "the PLE layer's device holds no verify PLE rows");
      if (last && !df) {
        require(part_.mtp && part_.mtp_fc && part_.mtp_mixer, "the last device holds no MTP head (load with mtp)");
        const loader::Q4Layer& H = *part_.mtp;
        require(H.hc_attn && H.hc_mlp && H.qsa_qkvg && H.qsa_idx && H.qsa_o && H.qsa_small &&
                    (d_.dense() ? H.mlp_gate_up && H.mlp_down : H.router && H.gate_up && H.down && H.shared),
                "the MTP head's layer is not fully loaded");
        require(H.qsa_qkvg->kind == model::WeightKind::Bf16 && H.qsa_o->kind == model::WeightKind::Bf16,
                "the MTP head's dense projections are not bf16 (loader::q4_mtp_desc)");
        require(part_.rope && part_.rope->size() >= d_.rope_table_bytes(b_->max_len), "the head's RoPE table is short");
        require(mtp_->bufs->kv.size() == mtp_sizes(d_, b_->max_len).kv && mtp_->bufs->max_len == b_->max_len,
                "the head's buffers are not mtp_sizes' at this max_len");
        require((mtp_->bufs->pool != nullptr) == (b_->pool != nullptr) && (!mtp_->bufs->pool || mtp_->bufs->pool->head),
                "the head's KV is the device's pool's with several requests");
      }
    }
    if (spec_.kind == ListKind::Decode)
      need = kq::decode_variants(d_, int8, bf16s);
    else if (wide())
      need = kq::wide_variants(d_, int8, bf16s, M_, mtp_ != nullptr);
    else if (spec_.kind == ListKind::Verify)
      need = kq::verify_variants(d_, M_, int8, bf16s, lkind());
    else
      need = kq::kv8_variants(kq::draft_variants(int8, sh()), d_.kv8);
    if (df) need.push_back(kq::tap_mean_variant(sh(), kq::taps_at_read(sh()) ? 1 : 0));
    if (b_->pool)   // several requests: the paged twin of every binary that reads or writes the KV
      for (const std::string& v : kq::paged_twins(need, sh())) need.push_back(v);
    for (const std::string& v : kq::x8_variants(need, d_.forms.int8()))   // a missing binary is named before a command is appended
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON" +
                  (spec_.kind == ListKind::Decode ? "" : " and B70_MTP=ON"));
    if (spec_.kind == ListKind::Draft) require(last, "a draft list off the last device");
  }

  // a tensor-parallel card's list - the card's buffers, the decode kind only, every binary present.
  void check_tp() {
    require(tp_->link && tp_->moe && tp_->card && tp_->embed && tp_->slots,
            "a tensor-parallel list without its crossings, card, embedding or slots");
    const model::Qwen4ExpDesc& c = *tp_->card;
    require(d_.forms.dense == model::Q4Form::Int4 && d_.forms.shared == model::Q4Form::Int4 && !d_.dense(),
            "tensor parallel runs a MoE int4 export (" + d_.name + "; a dense model's card down is split-K " +
                std::to_string(c.dense_dn_s) + " where the crossing folds " + std::to_string(kq::kTpOutS) + ")");
    require((d_.dense() ? c.dense_inter * 2 == d_.dense_inter : c.moe_inter == kq::tp_inter(sh())) &&
                c.q_heads * 2 == d_.q_heads && c.gdn_v_heads * 2 == d_.gdn_v_heads,
            "the card descriptor is not model::q4_tp_card's");
    require(!d_.dense() || !wide(), "a dense model's tensor-parallel lists are the narrow ones (no 16- or 8-row list)");
    require(!injected_ && !tap_, "a tensor-parallel list runs with no injection or tap");
    const bool eight = wide() && M_ > kVerifyRows && M_ <= kDfRows;   // an 8-row list (the drafter's)
    const bool all32 = wide() && rows() && kq::tp_deep_rows(M_);   // the list over five to eight (sixteen) requests
    require(spec_.kind == ListKind::Verify ? M_ >= 1 && M_ <= b_->rows
            : wide()                       ? M_ == kWideRows || eight
                                           : M_ == 1,
            "a tensor-parallel " + kind_name() + " list over buffers of " + std::to_string(b_->rows) + " rows");
    const bool df = spec_.df_taps != nullptr;
    if (df)
      require((spec_.kind == ListKind::Verify || eight) && spec_.df_layers && !mtp_,
              "the drafter's taps are a tensor-parallel verify list's, without the MTP head's binding");
    if (spec_.kind != ListKind::Decode) {
      // beside the drafter (no head) only the verify lists and the 8-row ones; the 32-row list also on the 64-row
      // list's card (past 8 requests, over requests 0..7)
      require((b_->rows == kWideRows || (all32 && b_->rows >= M_)) && b_->gdn_pend &&
                  (!b_->holds_ple() || (b_->ple_gated && b_->ple_gn)),
              "a tensor-parallel " + kind_name() + " list needs the verify rows and the GDN pending rows");
      require(mtp_ || spec_.kind == ListKind::Verify || eight,
              "a tensor-parallel " + kind_name() + " list without the MTP head's binding");
      if (wide())
        require(b_->wide_idx && b_->wide_idx->size() >= count_qsa_here() * size_t(M_) * d_.idx_n() * 4,
                "the wide-form list's indexer rows are not allocated");
      if (part_.mtp)
        require(part_.mtp_fc && part_.mtp_mixer && mtp_->bufs && mtp_->embed &&
                    b_->partials.size() >= scratch_sizes(d_, b_->max_len, kVerifyRows).partials,
                "the head's card holds the head, its buffers and one card's scratch");
      if (spec_.kind == ListKind::Draft)
        require(tp_->draft_ready && (part_.mtp || (tp_->peer_x && tp_->draft_ctl)),
                "a tensor-parallel draft step without its event, the peer's row or the draft Control");
    }
    // (a run of the row cards' list: its request's card, of the same descriptor as the row card's)
    require((&b_->desc == &c || in_run_) && b_->placement.devices == 1 && b_->device == 0,
            "the buffers are not the card's");
    require(part_.first == 0 && part_.end == d_.layers && part_.layers.size() == d_.layers && part_.final_mixer &&
                part_.lm_head && part_.lm_head->kind == model::WeightKind::Int8 && part_.rope,
            "the card's part is not every layer's half with the final mixer and the int8 head");
    require(part_.lm_head->shape.N == c.vocab, "lm_head is not the card's vocabulary half");
    const bool tbl = part_.layers[0].expert_row != nullptr;
    const unsigned rank = tp_->link->rank;
    std::vector<std::string> need = wide() ? kq::tp_wide_variants(c, rank, tbl, M_, sh())
                                           : kq::tp_decode_variants(d_, rank, tbl, M_, spec_.kind == ListKind::Verify,
                                                                    spec_.opt.force_per_row_moe);
    if (all32)   // the replicated rows' one-card forms at 32 rows
      for (const std::string& v : kq::tp_rows_variants(sh(), M_)) need.push_back(v);
    else if (wide())   // the one-card wide-form binaries of the replicated rows (16 or 5..8 rows)
      for (const std::string& v : {kq::embed_variant(M_, sh()), kq::wide_qsa_variant(M_, sh()), kq::route_variant(M_, sh()),
                                   kq::hc_combine_norm_variant(M_, HcSrc::Slices, 1, true, sh())})
        need.push_back(v);
    if (wide() && !all32 && sh().ple_heads) need.push_back(kq::wide_ple_variant(M_, sh()));
    if (spec_.kind == ListKind::Draft) need.push_back(kernels::draft_prob_variant(c.vocab, c.vocab_used));
    if (df) need.push_back(kq::tap_mean_variant(sh(), kq::taps_at_read(sh()) ? 1 : 0));
    if (spec_.kind != ListKind::Decode && part_.mtp)
      for (const std::string& v : spec_.kind == ListKind::Draft
                                      ? kq::draft_variants(true, sh())
                                      : std::vector<std::string>{kq::mtp_variant(M_, false, sh())})
        need.push_back(v);
    for (const std::string& v : kq::x8_variants(kq::kv8_variants(need, d_.kv8), d_.forms.int8()))
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON and B70_TP=ON");
  }

  // out_proj / o_proj's all-reduce over `buf` (in place), each card's one slice. The send is folded into the linear
  // (linear(..., send): each gemm_sm work-group pushes its chunk into the peer's landing), so here only tp_sum(buf,
  // land, buf, sum_ctr, state, spin_limit) - it waits for the peer's chunks and sums the two slices, card 0's first,
  // into one row (the next combine folds it as one slice). The MoE's is wired into its down and finish (moe()).
  // `via`: the link it crosses on (a dense model's MLP: the MoE's link, as the MoE's crossing).
  // The wide lists at the shape set's hc_tail_rows hold it back for the next combine (combine(): with its norm weights the _HCT form, tp_sum(buf, land,
  // sum_ctr, state, spin_limit, ctrl, H, inj, norm_w, xn), grid (1, M), which folds the sum into H and writes xn as
  // q4_hc_combine_norm _S1 does instead of writing the sum).
  void cross(void* buf, const TpLink* via = nullptr) {
    const TpLink* t = via ? via : tp_->link;
    slices_ = 1;
    const auto sum = [this, buf, t](const float* w) {
      const bool hct = w != nullptr;
      l0::Kernel& k = kernel(hct ? kq::tp_wide_sum_tail_variant(t->rank, M_, sh())
                                 : kq::tp_wide_sum_variant(t->rank, M_, sh()),
                             "tp_sum", hct ? kq::kHcTailWg : kq::kTpWg);
      k.arg_ptr(0, buf);
      k.arg_ptr(1, t->land);
      uint32_t a = 2;
      if (!hct) k.arg_ptr(a++, buf);
      k.arg_ptr(a, t->fold_ctr);
      k.arg_ptr(a + 1, t->state);
      k.arg<uint32_t>(a + 2, tp::spin_rounds(hct ? tp::tail_wait(kq::tp_fold_g(sh())) : tp::flag_wait(M_), t->spin_limit));
      if (hct) {
        tail_args(k, a + 3, w);
        launch(k, 1, M_);
      } else {
        launch(k, kq::tp_fold_g(sh()), M_);
      }
    };
    if (wide() && M_ == sh().hc_tail_rows) {
      tail_ = sum;
      tail_layer_ = layer_;
    } else {
      sum(nullptr);
    }
  }

  // launches that read nothing the others write and write nothing the others touch: side by side on the card (one
  // group of the list, l0::CmdList::group); a held-back source launch goes in before them
  template <class F>
  void side_by_side(F fn) {
    flush_tail();
    step_.list.group(fn);
  }
  // a held-back source launch goes into the list before anything else does
  void flush_tail() {
    if (tail_) run_tail(nullptr);
  }
  // the held-back launch, `w` its HC tail's norm weights or null; labelled with the layer that made it
  void run_tail(const float* w) {
    std::function<void(const float*)> t = std::move(tail_);
    tail_ = nullptr;
    const int now = layer_;
    layer_ = tail_layer_;
    t(w);
    layer_ = now;
  }
  // (the W8A16 export: its expert binaries are the int4 names' _X8 builds, kernels::qwen4exp::x8_variant)
  l0::Kernel& kernel(const std::string& name, const char* entry, uint32_t wg) {
    const std::string variant = d_.forms.int8() ? kq::x8_variant(name) : name;
    flush_tail();
    auto it = step_.modules.find(variant);
    if (it == step_.modules.end())
      it = step_.modules.emplace(variant, ctx_.module(kernels::path(variant))).first;
    step_.kernels.push_back(std::make_unique<l0::Kernel>(*it->second, entry));
    l0::Kernel& k = *step_.kernels.back();
    k.group_size(wg);
    pending_entry_ = entry;
    pending_variant_ = variant;
    return k;
  }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    require(!pending_entry_.empty(), "launch() without a preceding kernel()");
    l0::Event* signal = nullptr;
    if (spec_.prof) {
      require(step_.kernel_count < ProfileEvents::kProfileCapacity, "more launches than ProfileEvents::kProfileCapacity");
      spec_.prof->events.emplace_back(spec_.prof->pool, static_cast<uint32_t>(step_.kernel_count));
      signal = &spec_.prof->events.back();
    }
    step_.list.launch(k, gx, gy, gz, signal);
    const std::string where = layer_ == -2 ? std::string("MTP") : layer_ < 0 ? std::string("--") : "L" + std::to_string(layer_);
    step_.labels.push_back(where + " " + pending_entry_ + " " + pending_variant_);
    pending_entry_.clear();
    ++step_.kernel_count;
  }

  // embed_gather(ctrl, embed, x) - embed_gather.cl at hidden 2560, vocab 248320, grid (1, M).
  void embed() {
    l0::Kernel& k = kernel(kq::embed_variant(M_, sh()), "embed_gather", kq::kEmbedWg);
    k.arg_ptr(0, ctrl_);
    k.arg_ptr(1, tp_ ? tp_->embed : part_.embed->ptr());
    k.arg_ptr(2, b_->x.ptr());
    launch(k, 1, M_);
  }

  // q4_hc_combine_norm(ctrl, H, src, inj, norm_w, xn), grid (4, M): folds what is pending (src_), then (norm)
  // the grouped norm with `w`. The tap of the layer whose output this materialises follows it.
  // Where what is pending comes from a wide list's MoE finish or tp_sum (tail_), a normed combine is that launch's tail
  // (q4_hc_tail.h: one launch fewer, the same bits); otherwise the source's own launch goes first.
  void combine(HcSrc src, bool norm, const float* w) {
    if (tail_) {
      const bool fold = norm && w;
      run_tail(fold ? w : nullptr);
      if (fold) {
        ++folds_;
        return tapped(src);
      }
    }
    const void* sp = b_->H.ptr();   // _X reads nothing
    if (src == HcSrc::Embed) sp = b_->x.ptr();
    if (src == HcSrc::Slices) sp = b_->partials.ptr();
    if (src == HcSrc::Y) sp = b_->y.ptr();
    l0::Kernel& k = kernel(kq::hc_combine_norm_variant(M_, src, slices_, norm, sh()), "q4_hc_combine_norm", kq::kHcWg);
    k.arg_ptr(0, ctrl_);
    k.arg_ptr(1, b_->H.ptr());
    k.arg_ptr(2, sp);
    k.arg_ptr(3, b_->inj.ptr());
    k.arg_ptr(4, w ? static_cast<const void*>(w) : b_->partials.ptr());   // _NN reads no weight
    k.arg_ptr(5, b_->xn.ptr());
    launch(k, d_.hc, M_);
    if (spec_.h_tap && h_taps_ < kHTapCombines)
      step_.list.copy(static_cast<uint8_t*>(spec_.h_tap) + size_t(h_taps_++) * M_ * d_.hc_n() * 2, b_->H.ptr(),
                      size_t(M_) * d_.hc_n() * 2);
    tapped(src);
  }
  // after a combine: the tap of the layer whose output it materialised
  void tapped(HcSrc src) {
    if ((src == HcSrc::Y || (src == HcSrc::Slices && d_.dense())) && pending_layer_ >= 0) {   // layer pending_layer_'s output is H now
      if (tap_)
        step_.list.copy(at(*tap_, size_t(pending_layer_) * kM * d_.hc_n() * 2), b_->H.ptr(), size_t(kM) * d_.hc_n() * 2);
      if (spec_.df_taps && !kq::taps_at_read(sh())) df_tap(uint32_t(pending_layer_));
      pending_layer_ = -1;
    }
  }
  // The drafter's tap of layer l (when it is one of df_layers): tap_mean(H, out, rows, out_stride) - grid (hidden, M),
  // the M rows' mean of the four streams into tap slot t of each row; where the taps are read at the next layer's
  // attention input (kq::taps_at_read), layer l + 1's x rows copied (_HC1).
  void df_tap(uint32_t l) {
    const std::vector<uint32_t>& t = *spec_.df_layers;
    const auto it = std::find(t.begin(), t.end(), l);
    if (it == t.end()) return;
    const bool read = kq::taps_at_read(sh());
    l0::Kernel& k = kernel(kq::tap_mean_variant(sh(), read ? 1 : 0), "tap_mean", kq::kTapMeanWg);
    k.arg_ptr(0, read ? b_->x.ptr() : b_->H.ptr());
    k.arg_ptr(1, static_cast<uint8_t*>(spec_.df_taps) + size_t(it - t.begin()) * d_.hidden * 2);
    k.arg<uint32_t>(2, M_);
    k.arg<uint32_t>(3, uint32_t(t.size()) * d_.hidden);
    launch(k, d_.hidden / kq::kTapMeanWg, M_);
  }
  // the drafter's tap layers whose output this device's list materialises (its layers, the last one's only off the
  // last device: the final mixer's combine is not tapped); read at the next layer's attention input, those whose next
  // layer it holds
  size_t df_taps_here() const {
    if (!spec_.df_taps) return 0;
    const bool read = kq::taps_at_read(sh());
    size_t n = 0;
    for (uint32_t l : *spec_.df_layers)
      n += read ? l + 1 >= part_.first && l + 1 < part_.end : l >= part_.first && l < part_.end && l + 1 < d_.layers;
    return n;
  }
  // A gated residual: combine_norm (what is pending) -> xn; the down||inject GEMV -> down_f32; q4_hc_up_mix -> x
  // (the block input) and, with inject, inj.
  void hc(const l0::Mem& block, bool inject) {
    const loader::Q4HcOffsets o = loader::q4_hc_offsets(d_, inject);
    combine(src_, true, reinterpret_cast<const float*>(at(block, o.norm)));
    src_ = HcSrc::None;
    hc_down(block, o);
    l0::Kernel& k = kernel(kq::hc_up_mix_variant(M_, inject, true, sh(), kq::up_mix_act(M_, inject, sh())),
                           "q4_hc_up_mix", kq::up_mix_wg(M_, sh()));
    k.arg_ptr(0, ctrl_);
    k.arg_ptr(1, b_->down_f32.ptr());
    k.arg_ptr(2, at(block, o.up));
    k.arg_ptr(3, b_->xn.ptr());
    k.arg_ptr(4, b_->x.ptr());
    k.arg_ptr(5, b_->inj.ptr());
    launch(k, d_.hidden / 16, kq::up_mix_groups(M_));
  }

  // A hyper-connection block's down||inject GEMV over xn -> down_f32: q4_hc_down_i8 over the int8 form -
  // gemv_bf16's arguments and output, grid N / 16.
  void hc_down(const l0::Mem& block, const loader::Q4HcOffsets& o) {
    require(b_->down_f32.size() >= size_t(M_) * o.down_n * 4, "down_f32 is smaller than [M][N]");
    const uint32_t mr = kq::hc_down_i8_mr(M_);
    // at up_mix_act's rows the down writes the up-mix's activations (_A)
    const bool inject = o.down_n == d_.hc_down_rows();
    l0::Kernel& k = kernel(kq::hc_down_i8_variant(M_, inject, kq::up_mix_act(M_, inject, sh()), sh(), mr),
                           "q4_hc_down_i8", kq::hc_down_i8_wg());
    k.arg_ptr(0, at(block, o.down));
    k.arg_ptr(1, b_->xn.ptr());
    k.arg_ptr(2, b_->down_f32.ptr());
    launch(k, o.down_n / 16, mr ? M_ / mr : 1);
  }
  // gemv_bf16(w, x, out) over {K, N} tiles at `w`, M rows (`rows`: M_ unless given), grid N / cols - at 16 rows (and a
  // tp card's 32) the ROWG build, grid (M / G row groups, N / cols) (kernels::qwen4exp::bf16_m_variant).
  void bf16_linear(const void* w, uint32_t K, uint32_t N, const void* x, void* out, size_t out_bytes, uint32_t rows = 0) {
    const uint32_t R = rows ? rows : M_;
    require(out_bytes >= size_t(R) * N * 4, "a bf16 GEMV's output is smaller than [M][N]");
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(N);
    l0::Kernel& k = kernel(kq::bf16_m_variant(R, K, N), "gemv_bf16", t.cols * t.ksplit);
    k.arg_ptr(0, w);
    k.arg_ptr(1, x);
    k.arg_ptr(2, out);
    if (R == kWideRows || kq::tp_deep_rows(R))
      launch(k, R / kq::bf16_rowg_rows(N), N / t.cols);
    else
      launch(k, N / t.cols);
  }
  // which kernel the int4 / int8 linears bind (runtime/gemv_kind.h): gemm_sm at M >= 2 unless forced.
  // Tensor parallel binds gemv (the MTP head's layer, the draft lists) - but the card's shapes their gemm_sm rows at
  // every M (small_m), so a row's bits do not depend on the list (gemv's sum order at the plain step and the 2..4-row
  // lists parted their rows from the 8-row lists', up to 0.013 cosine distance on Qwen4-35B-A3B's prose). One card's
  // plain step and verify(0) bind the row lists' gemm_sm wherever the shape is built at M = 1
  // (kernels::pool_plain_tuning), gemv elsewhere: a row's bits do not depend on the list that computes it
  // (gemv_i8w's head at one row parted every logits row of the plain step from the 2..8-row lists').
  kernels::LinearKind lkind() const {
    if (wide() && !tp_) return kernels::LinearKind::SmallM;   // one card's 16-row list has no gemv rows
    if (spec_.kind == ListKind::Draft) return kernels::LinearKind::Gemv;   // a draft row is the M = 1 GEMV's
    if (tp_) return kernels::LinearKind::Gemv;
    return M_ == 1 && spec_.opt.force_linear == LinearForce::Auto ? kernels::LinearKind::SmallM
                                                                   : linear_kind(M_, spec_.opt);
  }
  uint32_t count_qsa_here() const {
    uint32_t n = 0;
    for (uint32_t l = part_.first; l < part_.end; ++l) n += d_.is_qsa(l) ? 1 : 0;
    return n;
  }
  // The card's shapes (c_) for a main layer under tp; the MTP head's layer (layer_ -2) runs at one card's (d_).
  bool card() const { return tp_ && layer_ != -2; }
  // The gemm_sm row of a shape this list binds, or null (gemv / gemv_i8w).
  const kernels::SmallMTuning* small_m(uint32_t K, uint32_t N, uint32_t S, uint32_t layout) const {
    if (card() && spec_.kind != ListKind::Draft)   // qkv||z, q||gate||k||v, out, the head's half (kSmWide16 / its pool)
      return kernels::small_m_tuning(K, N, S, layout);
    if (lkind() != kernels::LinearKind::SmallM) return nullptr;
    return M_ == 1 ? kernels::pool_plain_tuning(K, N, S, layout) : kernels::small_m_tuning(K, N, S, layout);
  }
  // A dense linear into `out`: gemv(w, scales, x, out) grid (N / 64, S) for int4 layout 0 - at M >= 2 gemm_sm (spec
  // gemv's arguments and [S][M][N] output at the shape's S, the consumer's fold unchanged) -, gemv_bf16
  // otherwise. Returns the slices it wrote (S, 1 for bf16). `send` (tp's out_proj / o_proj): the card's gemm_sm row
  // with tp_send folded in, its chunks into send->peer_land (cross() then sums its one slice). `any_s`: the consumer
  // binds its build at the slices returned (gate||up's prep_silu_mul: gemm_sm's 2x8 work-group writes one).
  uint32_t linear(const loader::DeviceWeight& w, const void* x, const l0::Mem& out, const TpLink* send = nullptr,
                  bool any_s = false) {
    const model::GemvShape& s = w.shape;
    if (w.kind == model::WeightKind::Int4) {
      require((s.layout == 0 || (s.layout == 4 && d_.forms.int8())) && w.scales,
              "a Qwen3.8-Flash-Next int4 linear is GPTQ layout 0 (the W8A16 export's int8 layout 4) with its own scales");
      require(out.size() >= size_t(s.S) * M_ * s.N * 4, "the GEMV's output is smaller than [S][M][N]");
      const kernels::SmallMTuning* t = small_m(s.K, s.N, s.S, s.layout);
      require(lkind() == kernels::LinearKind::Gemv || M_ == 1 || t,
              "no gemm_sm row for the int4 linear " + std::to_string(s.K) + " x " + std::to_string(s.N) +
                  " (kernels::kSmallMTuning)");
      // (the 16-row list's send-folded one slice: its tp_sum reads that)
      if (t && !send && !any_s)
        require(kernels::gemm_sm_out_s(*t) == s.S, "gemm_sm writes another split-K S than the consumer folds");
      if (send)
        require(t && s.N == d_.hidden && s.S == kq::kTpOutS,
                "the send-folded linear is out_proj / o_proj's: N hidden, S 4, the card's gemm_sm row "
                "(kernels::qwen4exp::tp_wide_out_variant)");
      l0::Kernel& k = t ? kernel(send ? kq::tp_wide_out_variant(s.K, M_, sh(), s.layout) : kernels::gemm_sm_variant(M_, *t),
                                 kernels::gemm_sm_entry(M_, *t), kernels::gemm_sm_wg_size(M_, *t))
                        : kernel(kernels::gemv_variant(M_, s.K, s.N, s.S, s.layout), "gemv",
                                 kernels::gemv_wg_size(s.K, s.N, s.S, s.layout, M_));
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, w.scales->ptr());
      k.arg_ptr(2, x);
      k.arg_ptr(3, out.ptr());
      if (send) {
        k.arg_ptr(4, send->peer_land);
        k.arg_ptr(5, send->send_ctr);
      }
      if (t)
        launch(k, s.N / kernels::gemm_sm_cols(M_, *t), kernels::gemm_sm_grid_y(*t));
      else
        launch(k, s.N / 64, s.S);
      return t && !send ? kernels::gemm_sm_out_s(*t) : s.S;
    }
    require(w.kind == model::WeightKind::Bf16, "gemv_bf16 bound to a non-bf16 weight");
    bf16_linear(w.mem.ptr(), s.K, s.N, x, out.ptr(), out.size());
    return 1;
  }

  void layer(uint32_t l) {
    const loader::Q4Layer& L = part_.layer(l);
    require(L.hc_attn && L.hc_mlp &&
                (d_.dense() ? L.mlp_gate_up && L.mlp_down : L.router && ((L.gate_up && L.down) || L.expert_row) && L.shared),
            "layer " + std::to_string(l) + " is not fully loaded");
    if (l == d_.ple_layer) {
      if (rows())
        ple_rows(L);
      else
        ple(L);
    }
    hc(*L.hc_attn, true);
    if (kq::taps_at_read(sh()) && l > 0) {   // layer l - 1's tap: this read
      if (spec_.df_taps) df_tap(l - 1);
      if (tap_) {
        const auto& layers = model::kQwen4MoeDflashTaps;
        const auto it = std::find(layers.begin(), layers.end(), l - 1);
        if (it != layers.end()) {
          const size_t bytes = size_t(d_.hidden) * 2;
          step_.list.copy(at(*tap_, tap_dflash_at(d_) + size_t(it - layers.begin()) * bytes), b_->x.ptr(), bytes);
        }
      }
    }
    if (d_.is_qsa(l))
      qsa(l, L);
    else
      gdn(l, L);
    hc(*L.hc_mlp, true);
    if (d_.dense())
      mlp(L);
    else
      moe(L, at(b_->routes, b_->route_off(l)), false);   // the int4 shared expert (_SH4)
    pending_layer_ = int(l);
  }

  // A dense layer's MLP - Qwen3.8-27B's (runtime/capture.cc mlp()): gate||up into the partials, prep_silu_mul(partials,
  // h) over the slices it wrote (grid (I / 256, M), WG 256), down into the partials; the next combine folds down's
  // slices (_S<S>: rne of their sum, the reference's F.linear output). The MTP head's are bf16 (one slice each). Under
  // tp the card's halves: down is the send-folded gemv, its crossing on the MoE's link (the two links alternate within
  // a layer as the MoE's do).
  void mlp(const loader::Q4Layer& L) {
    const loader::DeviceWeight& gu = *L.mlp_gate_up;
    const uint32_t I = gu.shape.N / 2;
    const bool tpm = card();
    const uint32_t gs = linear(gu, b_->x.ptr(), b_->partials, nullptr, true);
    {
      l0::Kernel& k = kernel(kq::dense_silu_variant(M_, I, gs), "prep_silu_mul", kWgSilu);
      k.arg_ptr(0, b_->partials.ptr());
      k.arg_ptr(1, b_->moe_h.ptr());
      launch(k, (I + kWgSilu - 1) / kWgSilu, M_);
    }
    slices_ = linear(*L.mlp_down, b_->moe_h.ptr(), b_->partials, tpm ? tp_->moe : nullptr);
    src_ = HcSrc::Slices;
    if (tpm) cross(b_->partials.ptr(), tp_->moe);
  }

  // The PLE layer's prologue (`H = H + ple(H)` before the attn side): materialise H (unless a verify over several
  // requests already did, ple_rows), the gather from host USM, the key||value projections, the block (M = 1) or - a
  // verify at M > 1 - q4_pf_ple's gate / conv / ring at C = 4 (q4_ple_block is M = 1 only: a row's p - 3 may be this launch's).
  void ple(const loader::Q4Layer& L) {
    require(bool(L.ple), "the PLE layer holds no PLE block");
    if (src_ != HcSrc::None) {
      require(src_ == (d_.dense() ? HcSrc::Slices : HcSrc::Y), "the PLE prologue follows an MLP block");
      combine(src_, false, nullptr);   // _Y_NN (a dense model: _S<S>_NN)
    }
    ple_gather(b_->ple_e.ptr());
    const loader::Q4PleOffsets o = loader::q4_ple_offsets(d_);
    bf16_linear(at(*L.ple, o.kv), d_.ple_e(), d_.ple_kv_n(), b_->ple_e.ptr(), b_->ple_kv.ptr(), b_->ple_kv.size());
    ple_mix(L, b_->ple_kv.ptr(), b_->H.ptr());
    src_ = HcSrc::None;
  }
  // the rows' embeddings into `e`
  void ple_gather(void* e) {
    const bool bf16s = m_.ple.scale == loader::Q4PleScale::Bf16, staged = b_->ple_stage != nullptr;
    {
      // q4_ple_gather(ctrl, ids_ring, ptrs, consts, e, ids_out), grid (16 heads, M); the 16-row list's is the prefill
      // form (+ ids: Control::wide_cur; no id-ring write - the commit list writes the accepted rows'). --n-gram-location ssd:
      // the staged form (+ the rows the engine staged before the submit)
      l0::Kernel& k = kernel(wide() ? kq::pf_ple_gather_variant(bf16s, M_, staged, sh())
                                    : kq::ple_gather_variant(M_, bf16s, staged, sh()),
                             "q4_ple_gather", d_.ple_dim);   // WG = DIM
      k.indirect_host();   // the PLE table's host-USM ranges are reached through m_.ple.ptrs
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, b_->ple_ids_ring());
      k.arg_ptr(2, tp_ && tp_->link->rank == 1 ? m_.ple_ptrs1->ptr() : m_.ple.ptrs->ptr());
      k.arg_ptr(3, b_->ple_consts.ptr());
      k.arg_ptr(4, e);
      k.arg_ptr(5, b_->ple_ids.ptr());
      if (wide()) k.arg_ptr(6, at(b_->control, offsetof(Control, wide_cur)));
      if (staged) k.arg_ptr(wide() ? 7 : 6, b_->ple_stage);
      if (staged && b_->ple_ready) step_.list.wait_event(b_->ple_ready);   // the step's rows have landed
      launch(k, d_.ple_heads, M_);
    }
  }
  // the block over the rows' key||value projections `kv` and their H rows `H` (in place); `stage` 0 / 1 / 2 appends only
  // that launch of the M > 1 block (gate, conv, ring; the M = 1 block is stage 0), -1 all
  void ple_mix(const loader::Q4Layer& L, const void* kv, void* H, int stage = -1) {
    const loader::Q4PleOffsets o = loader::q4_ple_offsets(d_);
    require(o.norm_query == o.norm_key + size_t(d_.hc_n()) * 4 && o.norm_conv == o.norm_query + size_t(d_.hc_n()) * 4 &&
                o.conv == o.norm_conv + size_t(d_.hc_n()) * 4,
            "the PLE block's norms / taps are not contiguous after norm_key (q4_ple.cl / q4_pf_ple.cl index them so)");
    const void* pw = at(*L.ple, o.norm_key);
    const auto at_stage = [&](int s) { return stage < 0 || stage == s; };
    if (M_ == 1) {
      if (!at_stage(0)) return;
      // q4_ple_block(ctrl, H, kv, pw, conv_ring), grid (4 streams, M)
      l0::Kernel& k = kernel(kq::ple_block_variant(1, sh()), "q4_ple_block", kq::kPleBlockWg);
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, H);
      k.arg_ptr(2, kv);
      k.arg_ptr(3, pw);
      k.arg_ptr(4, b_->ple_conv_ring());
      launch(k, d_.hc, 1);
    } else {
      require(b_->ple_gated && b_->ple_gn, "the verify's PLE rows are not allocated");
      const std::string v = wide() ? kq::wide_ple_variant(M_, sh()) : kq::pf_ple_verify_variant(sh());
      // q4_pf_ple_gate(ctrl, kv, H, pw, gated, gn), grid (4 streams, M) - the kv rows at 12800, gemv_bf16's [M][N]
      if (at_stage(0)) {
        l0::Kernel& k = kernel(v, "q4_pf_ple_gate", kq::kPfPleWg);
        k.arg_ptr(0, ctrl_);
        k.arg_ptr(1, kv);
        k.arg_ptr(2, H);
        k.arg_ptr(3, pw);
        k.arg_ptr(4, b_->ple_gated->ptr());
        k.arg_ptr(5, b_->ple_gn->ptr());
        launch(k, d_.hc, M_);
      }
      // q4_pf_ple_conv(ctrl, gated, gn, ring, pw, H), grid (10240 / 256, M)
      if (at_stage(1)) {
        l0::Kernel& k = kernel(v, "q4_pf_ple_conv", kq::kPfPleWg);
        k.arg_ptr(0, ctrl_);
        k.arg_ptr(1, b_->ple_gated->ptr());
        k.arg_ptr(2, b_->ple_gn->ptr());
        k.arg_ptr(3, b_->ple_conv_ring());
        k.arg_ptr(4, pw);
        k.arg_ptr(5, H);
        launch(k, d_.hc_n() / kq::kPfPleWg, M_);
      }
      // q4_pf_ple_ring(ctrl, gn, ids, ring, id_ring), grid (10240 / 256, 16): the rows' gn into the conv ring and their
      // ids - Control's cur_token[0..M) (the gather wrote the same ids already). The 16-row list's: its commit list.
      if (!wide() && at_stage(2)) {
        l0::Kernel& k = kernel(v, "q4_pf_ple_ring", kq::kPfPleWg);
        k.arg_ptr(0, ctrl_);
        k.arg_ptr(1, b_->ple_gn->ptr());
        k.arg_ptr(2, at(b_->control, offsetof(Control, cur_token)));
        k.arg_ptr(3, b_->ple_conv_ring());
        k.arg_ptr(4, b_->ple_ids_ring());
        launch(k, d_.hc_n() / kq::kPfPleWg, kPleRing);
      }
    }
  }

  // A verify over several requests: H materialised over every row, each run's gather (its ids, its staged rows) into
  // its rows of the list's embeddings, the key||value projections once over the list's rows, then each run's block on
  // its own rows of them and of H (its rings).
  void ple_rows(const loader::Q4Layer& L) {
    require(bool(L.ple), "the PLE layer holds no PLE block");
    if (src_ != HcSrc::None) {
      require(src_ == (d_.dense() ? HcSrc::Slices : HcSrc::Y), "the PLE prologue follows an MLP block");
      combine(src_, false, nullptr);
      src_ = HcSrc::None;
    }
    const size_t er = size_t(d_.ple_e()) * 2, kr = size_t(d_.ple_kv_n()) * 4, hr = size_t(d_.hc_n()) * 2;
    side_by_side([&] { each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) { ple_gather(at(sh.ple_e, r0 * er)); }); });
    const loader::Q4PleOffsets o = loader::q4_ple_offsets(d_);
    bf16_linear(at(*L.ple, o.kv), d_.ple_e(), d_.ple_kv_n(), b_->ple_e.ptr(), b_->ple_kv.ptr(), b_->ple_kv.size());
    for (int stage = 0; stage < 3; ++stage)   // each stage of every run's block side by side (the runs' rows and rings)
      side_by_side([&] {
        each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) { ple_mix(L, at(sh.ple_kv, r0 * kr), at(sh.H, r0 * hr), stage); });
      });
  }

  void gdn(uint32_t l, const loader::Q4Layer& L) {
    require(L.gdn_qkvz && L.gdn_ab && L.gdn_out && L.gdn_small, "GDN layer " + std::to_string(l) + " is not loaded");
    require(L.gdn_qkvz->shape.N == c_.qkvz_n() && L.gdn_qkvz->shape.S == 1, "qkv||z is not the card's at S 1");
    side_by_side([&] {   // qkv||z into partials, a||b into ab, both from x
      linear(*L.gdn_qkvz, b_->x.ptr(), b_->partials);
      ab_linear(*L.gdn_ab);
    });
    if (rows()) {   // each run's step over its rows of qkv||z (S 1) and a||b, its gdn_o rows: one launch for all
      require(tp_ || L.gdn_ab->shape.N == kq::kAbN, "a||b is not the kernel's padded row");
      gdn_runs(l, L);
    } else {
      gdn_step(l, L, verifying());
    }
    {
      // prep_gated_head(qkvz_partials, gdn_o, gated_w, x_out) - the model's gate (sigmoid _SIG, or silu), grid (48, M)
      l0::Kernel& k = kernel(tp_ ? kq::tp_gated_head_q4_variant(M_, d_.gate_silu, sh()) : kq::gated_head_q4_variant(M_, sh()),
                             "prep_gated_head", kWgGated);
      k.arg_ptr(0, b_->partials.ptr());
      k.arg_ptr(1, b_->gdn_o.ptr());
      k.arg_ptr(2, at(*L.gdn_small, loader::q4_gdn_small(c_).gdn_off_gated_norm));
      k.arg_ptr(3, b_->attn_out.ptr());
      launch(k, c_.gdn_v_heads, M_);
    }
    slices_ = linear(*L.gdn_out, b_->attn_out.ptr(), b_->partials, tp_ ? tp_->link : nullptr);
    src_ = HcSrc::Slices;
    if (tp_) cross(b_->partials.ptr());
  }

  // a||b: gemv_bf16 into `ab` (one slice). Only the first 2 x the model's v-heads columns of the padded row are real (tp:
  // both cards' heads, gdn_step reads the card's: ab_cols), so the launch covers their 16-column tiles alone (the other
  // work-groups computed the padding's zeros); one card's even 4..8-row lists and every 16-row list run the rows as row
  // groups (kernels::qwen4exp::ab_m_variant) - every value the M-row build's.
  void ab_linear(const loader::DeviceWeight& w) {
    const model::GemvShape& s = w.shape;
    require(w.kind == model::WeightKind::Bf16 && b_->ab.size() >= size_t(M_) * s.N * 4,
            "a||b is a bf16 GEMV whose [M][N] output fits the a||b buffer");
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(s.N);
    const uint32_t tiles = (2 * d_.gdn_v_heads + t.cols - 1) / t.cols;
    require(tiles * t.cols <= s.N, "a||b's a and b columns are past its padded row");
    const bool rg = M_ == kWideRows || kq::tp_deep_rows(M_) || (!tp_ && s.N == kq::kAbN && kq::ab_rowg(M_));
    l0::Kernel& k = kernel(kq::bf16_m_variant(rg ? kWideRows : M_, s.K, s.N), "gemv_bf16", t.cols * t.ksplit);
    k.arg_ptr(0, w.mem.ptr());
    k.arg_ptr(1, b_->x.ptr());
    k.arg_ptr(2, b_->ab.ptr());
    if (rg)
      launch(k, M_ / kq::bf16_rowg_rows(s.N), tiles);
    else
      launch(k, tiles);
  }
  // `ab` from the card's own a and b columns on
  float* ab_cols() const { return b_->ab.as<float>() + (tp_ ? tp_ab_col(c_, tp_->link->rank) : 0); }

  // gdn_step(ctrl, qkvz_partials, ab_out, gdn_small, conv_ring, state, gdn_o [, pend]), grid (48 heads, 4 chunks).
  // `defer` (the verify and flush lists): the DEFERRED build - it first replays the rows the last commit left
  // in the layer's pending rows (Control::gdn_pend) into the state, then runs its own rows and writes their recurrence
  // inputs to the other parity, no per-row state; a work-item a state column, grid (heads, kGdnDeferChunks).
  void gdn_step(uint32_t l, const loader::Q4Layer& L, bool defer) {
    l0::Kernel& k = kernel(tp_ ? (defer ? kq::tp_gdn_defer_variant(M_, sh()) : kq::tp_gdn_variant(sh()))
                               : defer ? kq::gdn_defer_variant(M_, sh()) : kq::gdn_variant(M_, sh()),
                           "gdn_step", kWgGdn);
    k.arg_ptr(0, ctrl_);
    k.arg_ptr(1, b_->partials.ptr());
    k.arg_ptr(2, ab_cols());
    k.arg_ptr(3, L.gdn_small->ptr());
    k.arg_ptr(4, b_->conv_ring_layer(l));
    k.arg_ptr(5, b_->gdn_state_layer(l));
    k.arg_ptr(6, b_->gdn_o.ptr());
    if (defer) k.arg_ptr(7, b_->gdn_pend_layer(l));
    launch(k, c_.gdn_v_heads, defer ? kq::kGdnDeferChunks : kGdnChunks);
  }

  // The list over several requests: every request's DEFERRED step in one launch (gdn_step's RUNS build, grid z a
  // request) - the segment table gives request i its first row in the list and its rows (byte i of the two words), its
  // rows of qkv||z, a||b and gdn_o are those of the list's, its Control, conv ring, state and pending rows its own
  // buffers'; the unused requests' arguments repeat request 0's (no work-group reads them). The build's rows are the
  // widest run's (4, or beside the drafter 8; a narrow list's 1 or 2 the 4), and a work-group reads its run's rows of
  // qkv||z only. Past 4 requests (the 32-row list, a tp card's or one card's) the 8-run build: pointers for requests
  // 1..7, the table's words 64-bit (past 8 the 16-run build).
  void gdn_runs(uint32_t l, const loader::Q4Layer& L) {
    struct Own {
      void *ctrl, *ring, *state, *pend;
    };
    std::vector<Own> own;
    std::array<uint64_t, 2> run_r0{}, run_n{};   // byte z of run z: word z / 8
    uint32_t M = 0, end = 0;
    each_run([&](Qwen4ExpBuffers&, uint32_t r0) {
      run_r0[own.size() / 8] |= uint64_t(r0) << (8 * (own.size() % 8));
      run_n[own.size() / 8] |= uint64_t(M_) << (8 * (own.size() % 8));
      M = std::max(M, M_);
      end = r0 + M_;
      own.push_back({ctrl_, b_->conv_ring_layer(l), b_->gdn_state_layer(l), b_->gdn_pend_layer(l)});
    });
    // a narrow list's runs of 1 or 2 rows take the 4-row build (a work-group steps its run's rows only: gdn_step.cl
    // clamps them to the run's)
    M = std::max(M, kVerifyRows);
    require(own.size() >= 2 &&
                (own.size() <= 4 || (own.size() <= 16 && M == kVerifyRows && end <= M_)) &&
                (M == kVerifyRows || M == kDfRows),
            "the GDN step over several requests takes 2..4, at 4 rows each or one at 8 (a 32-row list's: up to 8 at 4, "
            "a 64-row or narrow list's up to 16 of at most 4)");
    require(b_->partials.size() >= size_t(end) * c_.qkvz_n() * 4,
            "the GDN step over several requests reads its runs' rows of qkv||z");
    const uint32_t n = uint32_t(own.size());
    l0::Kernel& k = kernel(tp_ ? kq::tp_gdn_defer_runs_variant(M, n, sh()) : kq::gdn_defer_runs_variant(M, n, sh()),
                           "gdn_step", kWgGdn);
    k.arg_ptr(0, own[0].ctrl);
    k.arg_ptr(1, b_->partials.ptr());
    k.arg_ptr(2, ab_cols());
    k.arg_ptr(3, L.gdn_small->ptr());
    k.arg_ptr(4, own[0].ring);
    k.arg_ptr(5, own[0].state);
    k.arg_ptr(6, b_->gdn_o.ptr());
    k.arg_ptr(7, own[0].pend);
    const uint32_t R = kq::runs_build(n);
    for (uint32_t z = 1; z < R; ++z) {
      const Own& o = own[z < own.size() ? z : 0];
      k.arg_ptr(4 + 4 * z, o.ctrl);
      k.arg_ptr(5 + 4 * z, o.ring);
      k.arg_ptr(6 + 4 * z, o.state);
      k.arg_ptr(7 + 4 * z, o.pend);
    }
    runs_table(k, 4 + 4 * R, R, run_r0, run_n);
    launch(k, c_.gdn_v_heads, kq::kGdnHd / kq::gdn_runs_cols(M, n), n);
  }

  // the flush list - every GDN layer's DEFERRED step at M = 1, replayed at n_active 0: it applies the rows the
  // last commit left (Control::gdn_pend) to the state and stores it, nothing more (gdn_step.cl, DEFERRED). The engine
  // runs it before anything reads the state directly (a snapshot, a prefill).
  CapturedStep gdn_flush() {
    require(M_ == 1 && b_->gdn_pend && !tap_ && !injected_,
            "the GDN flush list is M = 1 over the buffers' pending rows (the MTP head)");
    require(gdn_pend_layer_bytes(c_) == kernels::gdn_pend_layer_bytes(c_.gdn_k_heads, c_.gdn_v_heads),
            "runtime::qwen4exp::gdn_pend_layer_bytes is not the kernels' (the DEFERRED build's PEND_PAR)");
    const std::string v = tp_ ? kq::tp_gdn_defer_variant(1, sh()) : kq::gdn_defer_variant(1, sh());
    require(std::ifstream(kernels::path(v)).good(),
            v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON and B70_MTP=ON");
    size_t n = 0;
    for (uint32_t l = part_.first; l < part_.end; ++l)
      if (!d_.is_qsa(l)) {
        layer_ = int(l);
        const loader::Q4Layer& L = part_.layer(l);
        require(L.gdn_small != nullptr, "GDN layer " + std::to_string(l) + " is not loaded");
        gdn_step(l, L, true);
        ++n;
      }
    layer_ = -1;
    require(step_.kernel_count == n && step_.labels.size() == n, "the GDN flush list has one launch a GDN layer");
    close_list();
    return std::move(step_);
  }

  // The 16-row list's commit: the accepted rows' ring writes (q4_qsa_ring a QSA layer from its wide_idx rows,
  // q4_pf_ple_ring on the PLE layer's device, the head's q4_qsa_ring from the head pass's indexer rows on the last
  // device), each under the host Control the engine sets to {the verify's pos, j + 1} (the head's: pos - 1).
  CapturedStep wide_commit() {
    require(spec_.commit_ctl && !tap_ && !injected_ && b_->rows > kVerifyRows,
            "the wide-form commit list needs its Control and the buffers' wide rows");
    // under tp both cards hold every QSA layer's indexer rows and the PLE rows; the head's ring is its card's (none
    // beside the drafter). The ring binaries at the buffers' rows (they read the accepted rows' count from the Control).
    const bool head = mtp_ != nullptr && (tp_ ? part_.mtp != nullptr : part_.device + 1 == b_->placement.devices);
    const std::string qv = kq::wide_qsa_variant(b_->rows, sh()), pv = kq::wide_ple_variant(b_->rows, sh());
    for (const std::string& v : {qv, pv})
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
    const auto ring = [&](void* ctl, const void* idx, void* tail) {
      // q4_qsa_ring(ctrl, idx_f32, tail), grid (1, 8): the last min(8, j + 1) accepted rows' raw keys
      l0::Kernel& k = kernel(qv, "q4_qsa_ring", d_.idx_dim);   // a lane a dim (kPfRingWg at 128)
      k.arg_ptr(0, ctl);
      k.arg_ptr(1, idx);
      k.arg_ptr(2, tail);
      launch(k, 1, kq::kTailSlots);
    };
    side_by_side([&] {   // each launch writes its own layer's ring (the head's its own)
      for (uint32_t l = part_.first; l < part_.end; ++l) {
        layer_ = int(l);
        if (d_.is_qsa(l)) ring(spec_.commit_ctl, b_->wide_idx_layer(l), b_->tail_layer(l));
        if (l == d_.ple_layer) {
          // q4_pf_ple_ring(ctrl, gn, ids, ring, id_ring), grid (10240 / 256, 16): the accepted rows' gn and ids
          l0::Kernel& k = kernel(pv, "q4_pf_ple_ring", kq::kPfPleWg);
          k.arg_ptr(0, spec_.commit_ctl);
          k.arg_ptr(1, b_->ple_gn->ptr());
          k.arg_ptr(2, static_cast<uint8_t*>(spec_.commit_ctl) + offsetof(Control, wide_cur));
          k.arg_ptr(3, b_->ple_conv_ring());
          k.arg_ptr(4, b_->ple_ids_ring());
          launch(k, d_.hc_n() / kq::kPfPleWg, kPleRing);
        }
      }
      if (head) {
        require(mtp_->bufs && spec_.commit_hctl, "the head's commit needs its buffers and Control");
        layer_ = -2;
        ring(spec_.commit_hctl, b_->idx_f32.ptr(), mtp_->bufs->idx_tail.ptr());
      }
    });
    layer_ = -1;
    const size_t want = tp_ ? count_qsa_here() + 1 + (head ? 1 : 0)   // every QSA layer, the PLE layer, the head
                            : commit_device_launches(d_, b_->placement, part_.device, mtp_ != nullptr);
    require(step_.kernel_count == want && step_.labels.size() == want,
            "the " + kind_name() + " list has " + std::to_string(step_.kernel_count) + " launches, not " +
                std::to_string(want));
    step_.list.close();   // no Control copies: the device's Control is not read, so the list may run before any other
    return std::move(step_);
  }

  // --- a QSA layer's pieces (the main layers' and the MTP head's) --------------------------------------------------
  struct QsaTarget {   // where a QSA layer's state lives
    void* k;
    void* v;
    void* tail;
    void* keys;
    void* ks = nullptr;   // d.kv8: the K / V rows' scales
    void* vs = nullptr;
    // several requests: the request's page table - k, v, the scales and the keys are the pool's whole rows, read and
    // written through it by the paged binaries (kernels::kv_paged), the table their last argument; null: one request
    const uint32_t* pages = nullptr;
  };
  // The binary a QSA launch over `t` binds: the paged twin with a page table.
  static std::string pg(const QsaTarget& t, const std::string& v) { return t.pages ? kernels::kv_paged(v) : v; }
  // q||gate||k||v and the indexer GEMVs (the indexer's rows into `idx`: b.idx_f32, or a main layer's wide_idx rows in
  // the 16-row list); returns q||gate||k||v's split-K.
  uint32_t qsa_proj(const loader::Q4Layer& L, void* idx) {
    require(L.qsa_qkvg->shape.N == (layer_ == -2 ? d_ : c_).qkvg_n() && L.qsa_idx->shape.N == d_.idx_n(),
            "a QSA layer's projections");
    require(L.qsa_idx->kind == model::WeightKind::Bf16, "the indexer projection is bf16");
    uint32_t S = 0;
    side_by_side([&] {   // q||gate||k||v into partials, the indexer into idx, both from x
      S = linear(*L.qsa_qkvg, b_->x.ptr(), b_->partials);
      bf16_linear(L.qsa_idx->mem.ptr(), L.qsa_idx->shape.K, L.qsa_idx->shape.N, b_->x.ptr(), idx,
                  size_t(M_) * d_.idx_n() * 4);
    });
    return S;
  }
  // attn_prep (q / k norms, partial RoPE, the KV write, the gate) and q4_qsa_prep (the indexer's query heads, the raw
  // key into the tail ring, a completing block's compressed key).
  // The 16-row list's prep is q4_qsa.cl's prefill form at the GEMV's pitch: no tail write (wide_commit's ring).
  std::string qsa_bin() const { return wide() ? kq::wide_qsa_variant(M_, sh()) : kq::qsa_variant(M_, false, sh()); }
  // A list over several requests: one launch over every run's rows (the RUNS builds at the list's rows, kq::runs_variant)
  // - run z's Control and page table its own (run 0's the plain arguments, 1.. three more each after them - seven past
  // 4 runs -, the unused ones repeating run 0's), then the segment table: byte z of `r0` its first row in the list, of
  // `n` its rows (64-bit words past 4 runs).
  // (16-byte words past 8 runs: runs_table.h's ulong2, byte z of run z in word z / 8)
  struct Runs {
    void* ctrl[16];
    const uint32_t* pages[16];
    void* tail[16];   // the indexer's tail rings (q4_qsa_prep)
    std::array<uint64_t, 2> r0{}, n{};
    uint32_t rows = 0, count = 0;
  };
  // the segment table's two arguments at i (runs_table.h: u32 at 4 runs, u64 at 8, ulong2 at 16)
  static void runs_table(l0::Kernel& k, uint32_t i, uint32_t R, const std::array<uint64_t, 2>& r0,
                         const std::array<uint64_t, 2>& n) {
    if (R == 16) {
      k.arg(i, r0);
      k.arg(i + 1, n);
    } else if (R == 8) {
      k.arg<uint64_t>(i, r0[0]);
      k.arg<uint64_t>(i + 1, n[0]);
    } else {
      k.arg(i, uint32_t(r0[0]));
      k.arg(i + 1, uint32_t(n[0]));
    }
  }
  // the runs' arguments after argument i - 1: ctrl1.., (`tails`) tail1.., (`pages`) pages1.., r0, n
  static void bind_runs(l0::Kernel& k, uint32_t i, const Runs& r, bool pages, bool tails = false) {
    const uint32_t R = kq::runs_build(r.count);
    for (uint32_t z = 1; z < R; ++z) k.arg_ptr(i++, r.ctrl[z]);
    if (tails)
      for (uint32_t z = 1; z < R; ++z) k.arg_ptr(i++, r.tail[z]);
    if (pages)
      for (uint32_t z = 1; z < R; ++z) k.arg_ptr(i++, r.pages[z]);
    runs_table(k, i, R, r.r0, r.n);
  }
  // side by side: attn_prep reads partials and writes q, the gate and K / V; q4_qsa_prep reads the indexer rows and
  // writes its query heads, tail ring and keys
  void qsa_prep(const loader::Q4Layer& L, uint32_t S, const QsaTarget& t, const void* idx) {
    side_by_side([&] {
      attn_prep(L, S, t);
      idx_prep(L, t, idx);
    });
  }
  // attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v), grid (24 + 2, M)
  // d.kv8: kv8.cl's attn_prep_kv8 (q rotated; K, V rotated int8 + their scales, two more arguments); `r`: every run's
  // rows of the list in one launch (each at its request's position, its K / V through its page table)
  void attn_prep(const loader::Q4Layer& L, uint32_t S, const QsaTarget& t, const Runs* r = nullptr) {
    const std::string pv = card() ? kq::tp_attn_prep_variant(M_, sh()) : kq::attn_prep_q4_variant(M_, S, sh());
    const auto bin = [&](const std::string& v) { return pg(t, r ? kq::runs_variant(v, r->count) : v); };
    l0::Kernel& k = d_.kv8 ? kernel(bin(kq::kv8_variant(pv)) + (d_.kv4 ? "_INT4" : ""), "attn_prep_kv8", kWgAttnPrep)
                           : kernel(bin(pv), "attn_prep", kWgAttnPrep);
    k.arg_ptr(0, r ? r->ctrl[0] : ctrl_);
    k.arg_ptr(1, b_->partials.ptr());
    k.arg_ptr(2, L.qsa_small->ptr());
    k.arg_ptr(3, part_.rope->ptr());
    k.arg_ptr(4, b_->attn_q.ptr());
    k.arg_ptr(5, b_->attn_gate.ptr());
    k.arg_ptr(6, t.k);
    k.arg_ptr(7, t.v);
    if (d_.kv8) {
      k.arg_ptr(8, t.ks);
      k.arg_ptr(9, t.vs);
    }
    const uint32_t pa = d_.kv8 ? 10 : 8;
    if (t.pages) k.arg_ptr(pa, r ? r->pages[0] : t.pages);
    if (r) bind_runs(k, pa + 1, *r, true);
    launch(k, card() ? c_.q_heads + c_.kv_heads : d_.q_heads + d_.kv_heads, r ? r->rows : M_);
  }
  // q4_qsa_prep(ctrl, idx_f32, small, rope, idx_q, tail, idx_keys), grid (5, M); over several requests' runs of at most
  // 4 rows (`r`) the 4-row form's RUNS build at the list's rows
  void idx_prep(const loader::Q4Layer& L, const QsaTarget& t, const void* idx, const Runs* r = nullptr) {
    l0::Kernel& k = kernel(pg(t, r ? kq::runs_variant(kq::qsa_variant(M_, false, sh()), r->count) : qsa_bin()), "q4_qsa_prep",
                           d_.idx_dim);   // a lane a dim (kPrepWg at 128)
    k.arg_ptr(0, r ? r->ctrl[0] : ctrl_);
    k.arg_ptr(1, idx);
    k.arg_ptr(2, L.qsa_small->ptr());
    k.arg_ptr(3, part_.rope->ptr());
    k.arg_ptr(4, b_->idx_q.ptr());
    k.arg_ptr(5, r ? r->tail[0] : t.tail);
    k.arg_ptr(6, t.keys);
    if (t.pages) k.arg_ptr(7, r ? r->pages[0] : t.pages);
    if (r) bind_runs(k, 8, *r, true, true);
    launch(k, d_.idx_heads + 1, r ? r->rows : M_);
  }
  // q4_qsa_score + q4_qsa_select: every row's own selection into `listp` / `diagp`.
  // Over several requests' runs of at most 4 rows (`r`): the RUNS build at the list's rows, each run's rows of the
  // list's scores, candidates, lists and diagnostics.
  void qsa_select(const QsaTarget& t, void* listp, void* diagp, const Runs* r = nullptr) {
    const uint32_t stride = b_->max_len / d_.idx_compress;
    // q4_qsa_select reads no KV: the paged binary's is the same kernel
    const std::string qv = pg(t, r ? kq::runs_variant(kq::qsa_variant(M_, false, sh()), r->count) : qsa_bin());
    void* const ctl = r ? r->ctrl[0] : ctrl_;
    const uint32_t rows = r ? r->rows : M_;
    {
      // q4_qsa_score(ctrl, idx_q, idx_keys, scores, stride), grid (ceil(max_len / 4 / 256), M), a list over several
      // requests up to its reach; work-groups past the row's complete blocks exit on their first instruction
      l0::Kernel& k = kernel(qv, "q4_qsa_score", kq::kScoreWg);
      k.arg_ptr(0, ctl);
      k.arg_ptr(1, b_->idx_q.ptr());
      k.arg_ptr(2, t.keys);
      k.arg_ptr(3, b_->scores.ptr());
      k.arg<uint32_t>(4, stride);
      if (t.pages) k.arg_ptr(5, r ? r->pages[0] : t.pages);
      if (r) bind_runs(k, 6, *r, true);
      // the prefill form: kPfScoreRows rows a work-group
      const bool cut = this->rows() && spec_.reach != 0 && spec_.reach < b_->max_len;
      step_.reach = cut ? spec_.reach : b_->max_len;
      launch(k, cut ? kq::score_groups(spec_.reach) : (stride + kq::kScoreWg - 1) / kq::kScoreWg, wide() && !r ? kq::pf_score_groups(M_) : rows);
    }
    // the deep select's candidates after the scratch's score rows (scratch_sizes)
    void* const cand = static_cast<uint8_t*>(b_->scores.ptr()) + size_t(b_->rows) * stride * 4;
    {
      // q4_qsa_cand(ctrl, scores, stride, cand), grid (kSelG, M): from 2 x kSelG x 513 blocks each slice's top 513;
      // below that its work-groups exit on their first instructions
      l0::Kernel& k = kernel(qv, "q4_qsa_cand", kq::kSelectWg);
      k.arg_ptr(0, ctl);
      k.arg_ptr(1, b_->scores.ptr());
      k.arg<uint32_t>(2, stride);
      k.arg_ptr(3, cand);
      if (r) bind_runs(k, 4, *r, false);
      launch(k, kq::kSelG, rows);
    }
    {
      // q4_qsa_select_cand(ctrl, scores, stride, cand, list, diag), grid (1, M): q4_qsa_select's lists, over the
      // candidates deep in the cache
      l0::Kernel& k = kernel(qv, "q4_qsa_select_cand", kq::kSelectWg);
      k.arg_ptr(0, ctl);
      k.arg_ptr(1, b_->scores.ptr());
      k.arg<uint32_t>(2, stride);
      k.arg_ptr(3, cand);
      k.arg_ptr(4, listp);
      k.arg_ptr(5, diagp);
      if (r) bind_runs(k, 6, *r, false);
      launch(k, 1, rows);
    }
  }
  // The attention over each row's list (q4_qsa_attn + q4_qsa_reduce) -> attn_out; `r`: every run's rows of the list in
  // one launch each (each its request's n_active, its K / V through its page table).
  void qsa_attend(const QsaTarget& t, const void* listp, const Runs* r = nullptr) {
    const std::string av0 = card() ? kq::tp_qsa_attn_variant(M_, sh()) : kq::qsa_attn_variant(M_, sh());
    const std::string av1 = d_.kv8 ? kq::list_kv8_variant(av0) : av0;
    const std::string av = pg(t, r ? kq::runs_variant(av1, r->count) : av1) + (d_.kv4 ? "_INT4" : "");   // q4_qsa_reduce reads no KV
    const uint32_t rows = r ? r->rows : M_;
    {
      // q4_qsa_attn(ctrl, attn_q, kv_k, kv_v, list, part[, k_scale, v_scale]), grid (2 kv heads, TGT, M)
      l0::Kernel& k = kernel(av, "q4_qsa_attn", kq::kAttnWg);
      k.arg_ptr(0, r ? r->ctrl[0] : ctrl_);
      k.arg_ptr(1, b_->attn_q.ptr());
      k.arg_ptr(2, t.k);
      k.arg_ptr(3, t.v);
      k.arg_ptr(4, listp);
      k.arg_ptr(5, b_->attn_part.ptr());
      if (d_.kv8) {
        k.arg_ptr(6, t.ks);
        k.arg_ptr(7, t.vs);
      }
      const uint32_t pa = d_.kv8 ? 8 : 6;
      if (t.pages) k.arg_ptr(pa, r ? r->pages[0] : t.pages);
      if (r) bind_runs(k, pa + 1, *r, true);
      launch(k, card() ? c_.kv_heads : d_.kv_heads, kq::kAttnTgt, rows);
    }
    {
      // q4_qsa_reduce(ctrl, part, attn_gate, list, attn_out), grid (24, M)
      l0::Kernel& k = kernel(av, "q4_qsa_reduce", kq::kAttnWg);
      k.arg_ptr(0, r ? r->ctrl[0] : ctrl_);
      k.arg_ptr(1, b_->attn_part.ptr());
      k.arg_ptr(2, b_->attn_gate.ptr());
      k.arg_ptr(3, listp);
      k.arg_ptr(4, b_->attn_out.ptr());
      if (r) bind_runs(k, 5, *r, false);
      launch(k, card() ? c_.q_heads : d_.q_heads, rows);
    }
  }

  void qsa(uint32_t l, const loader::Q4Layer& L) {
    require(L.qsa_qkvg && L.qsa_idx && L.qsa_o && L.qsa_small, "QSA layer " + std::to_string(l) + " is not loaded");
    const uint32_t qi = d_.qsa_before(l);
    void* idx = wide() && !rows() ? b_->wide_idx_layer(l) : b_->idx_f32.ptr();
    const uint32_t S = qsa_proj(L, idx);
    const auto attend = [&](void* ix) {
      const QsaTarget t{b_->k_layer(l), b_->v_layer(l), b_->tail_layer(l), b_->idx_keys_layer(l), b_->k_scale_layer(l),
                        b_->v_scale_layer(l), b_->pages};
      qsa_prep(L, S, t, ix);
      void* listp = injected_ ? at(*injected_, list_at(qi)) : at(b_->list, b_->list_off(qi));
      if (!injected_) qsa_select(t, listp, at(b_->diag, b_->diag_off(qi)));
      qsa_attend(t, listp);
    };
    if (rows()) {   // the K / V write and the attention one launch over every run's rows of the list (Runs); the
                    // indexer and selection too when every run has at most 4 rows, else each run's on its own rows
      const size_t ir = size_t(d_.idx_n()) * 4;
      Runs r{};
      std::vector<QsaTarget> ts;
      bool narrow = true;
      each_run([&](Qwen4ExpBuffers&, uint32_t r0) {
        const uint32_t z = uint32_t(ts.size());
        ts.push_back({b_->k_layer(l), b_->v_layer(l), b_->tail_layer(l), b_->idx_keys_layer(l), b_->k_scale_layer(l),
                      b_->v_scale_layer(l), b_->pages});
        r.ctrl[z] = ctrl_;
        r.pages[z] = b_->pages;
        r.tail[z] = ts.back().tail;
        r.r0[z / 8] |= uint64_t(r0) << (8 * (z % 8));
        r.n[z / 8] |= uint64_t(M_) << (8 * (z % 8));
        r.rows = r0 + M_;
        r.count = z + 1;
        narrow = narrow && !wide();
      });
      require(ts.size() >= 2 && (ts.size() <= 4 || (ts.size() <= 16 && r.rows <= M_ && narrow)),
              "the attention over several requests takes 2..4 (a 32-row list's: up to 8 at 4 rows each, a 64-row "
              "list's or a narrow list's up to 16 of at most 4)");
      for (const QsaTarget& t : ts)
        require(t.pages && t.k == ts[0].k && t.v == ts[0].v && t.ks == ts[0].ks && t.vs == ts[0].vs &&
                    t.keys == ts[0].keys,
                "the attention over several requests reads one KV page pool, each run through its page table");
      for (size_t z = ts.size(); z < 16; ++z) r.ctrl[z] = r.ctrl[0], r.pages[z] = r.pages[0], r.tail[z] = r.tail[0];
      if (narrow) {
        side_by_side([&] {   // as qsa_prep
          attn_prep(L, S, ts[0], &r);
          idx_prep(L, ts[0], b_->idx_f32.ptr(), &r);
        });
        qsa_select(ts[0], at(b_->list, b_->list_off(qi)), at(b_->diag, b_->diag_off(qi)), &r);
      } else {
        attn_prep(L, S, ts[0], &r);
        size_t z = 0;
        each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) {
          const QsaTarget& t = ts[z++];
          if (wide()) {   // an 8-row run: its indexer rows where its commit list reads them
            step_.list.copy(b_->wide_idx_layer(l), at(sh.idx_f32, r0 * ir), M_ * ir);
            idx_prep(L, t, b_->wide_idx_layer(l));
          } else {
            idx_prep(L, t, at(sh.idx_f32, r0 * ir));
          }
          qsa_select(t, at(sh.list, sh.list_off(qi) + size_t(r0) * kListRow * 4),
                     at(sh.diag, sh.diag_off(qi) + size_t(r0) * 2 * 4));
        });
      }
      qsa_attend(ts[0], at(b_->list, b_->list_off(qi)), &r);
    } else {
      attend(idx);
    }
    slices_ = linear(*L.qsa_o, b_->attn_out.ptr(), b_->partials, tp_ ? tp_->link : nullptr);
    src_ = HcSrc::Slices;
    if (tp_) cross(b_->partials.ptr());
  }

  // The 11-slot MoE over route row `rt`: the router GEMV (+ the shared gate), q4_route, gate||up, down -> y.
  void moe(const loader::Q4Layer& L, void* rt, bool shb) {
    require(L.router->shape.N == d_.router_n() && L.router->shape.K == d_.hidden, "the router is not [528][2560]");
    linear(*L.router, b_->x.ptr(), b_->logits_r);
    if (tap_ && layer_ >= 0)   // the debug tap: this layer's router logits (the golden test's routing diagnostic)
      step_.list.copy(at(*tap_, tap_router_at(d_) + size_t(layer_) * kM * d_.router_n() * 4), b_->logits_r.ptr(),
                      size_t(kM) * d_.router_n() * 4);
    // The expert tier: with a table row the _TBL binaries read each routed expert's blocks from
    // its address (VRAM or pinned host memory) - gate||up the row, down the row + 512 entries; the arithmetic is the
    // direct form's.
    const bool tbl = L.expert_row != nullptr;
    const bool tpm = card();   // the head's MoE (draft steps) is one card's, whole
    // a verify (M >= 2) reads each distinct expert once for every row that chose it (q4_moe_union.cl, bitwise the
    // per-row form); q4_moe_finish is the per-row binary's. The one row too where the lists' gate||up is on the DPAS
    // (kq::moe_union_one_row; a tp card's as one card's).
    // an int3 layer (tp only; loader::check refuses one card): the binaries' _X3 forms (no CPU route), their inputs
    // rotated (q4_exp_rot.cl) - x into x_rot before gate||up, the SwiGLU rows in place before the down
    const bool x3 = tpm && layer_ >= 0 && d_.forms.int3(uint32_t(layer_));
    const bool un = (M_ > 1 || kq::moe_union_one_row(sh())) && !shb &&
                    !spec_.opt.force_per_row_moe;   // the bf16 shared expert: q4_moe.cl's rows
    // this layer's host-RAM experts to the CPU (qwen4exp_cpu_experts.h) - x and the route out (the route's _HO binary
    // writes both host copies), `ready`; gate||up and down run without the CPU's experts while the CPU computes in
    // parallel; the wait on `done` sits after down, before q4_moe_finish / q4_moe_finish_mail reads the CPU's sums
    // (tp: the card's half experts, the CPU's sums its partials, sent to the peer as its own)
    const bool in_part = !part_.layers.empty() && std::less_equal<>()(&part_.layers.front(), &L) &&
                         std::less_equal<>()(&L, &part_.layers.back());   // not the head's layer
    const uint32_t li = in_part ? uint32_t(&L - part_.layers.data()) : 0;
    const bool cpu = !x3 && spec_.cpu && tbl && in_part && spec_.cpu->has(spec_.card, li) && (M_ == 1 || un);
    CpuExperts::Channel ch;
    if (cpu) {
      ch = spec_.cpu->channel(spec_.card, M_, li);
      step_.list.reset_event(ch.done);
    }
    {
      l0::Kernel& k = kernel(kq::route_variant(M_, sh(), cpu), "q4_route", kq::route_lanes(sh()));
      k.arg_ptr(0, b_->logits_r.ptr());
      k.arg_ptr(1, rt);
      if (cpu) {
        k.arg_ptr(2, b_->x.ptr());
        k.arg_ptr(3, ch.x);
        k.arg_ptr(4, ch.route);
      }
      launch(k, 1, M_);
    }
    if (cpu) step_.list.barrier_signal(ch.ready);
    void* const x_rot = static_cast<uint8_t*>(b_->moe_h.ptr()) + x_rot_offset(b_->desc, b_->rows);   // the card's width: d_ is the whole model's
    if (x3) {
      // q4_rot_x(x, x_rot), grid (2560 / 128 sub-groups, M)
      l0::Kernel& k = kernel(kq::rot_x_variant(sh()), "q4_rot_x", 16);
      k.arg_ptr(0, b_->x.ptr());
      k.arg_ptr(1, x_rot);
      launch(k, d_.hidden / kq::kRotBlock, M_);
    }
    if (wide() || (rows() && spec_.kind != ListKind::Draft)) return moe_wide(L, rt, tbl, cpu, ch, x3 ? x_rot : nullptr);
    const std::string mv =
        tpm ? kq::tp_moe_mail_variant(tbl, M_, un, cpu, sh(), x3) : kq::moe_variant(M_, shb, tbl, un, cpu, sh());
    {
      // q4_moe_gate_up(route, x, w_gu, w_sh_gu, h), grid (11 x 20, M) - tp: the card's half, 11 x 10
      l0::Kernel& k = kernel(mv, "q4_moe_gate_up", tpm ? kq::tp_moe_gate_up_wg() : kq::moe_gate_up_wg(sh()));
      if (tbl) k.indirect_host();   // the host-memory experts are reached through the table row
      k.arg_ptr(0, rt);
      k.arg_ptr(1, b_->x.ptr());
      k.arg_ptr(2, tbl ? L.expert_row : L.gate_up->ptr());
      k.arg_ptr(3, L.shared->ptr());
      k.arg_ptr(4, b_->moe_h.ptr());
      if (cpu) {
        k.arg<uint64_t>(5, ch.mlo);
        k.arg<uint64_t>(6, ch.msz);
        k.arg_ptr(7, ch.dec);
      }
      if (x3) k.arg_ptr(5, x_rot);
      launch(k, tpm ? kq::tp_moe_gate_up_groups(sh()) : kq::moe_gate_up_groups(sh()), M_);
    }
    if (x3) rot_h();
    {
      // q4_moe_down(route, h, w_dn, w_sh_dn, y|part|slots), grid (HIDDEN / 16, M). Under CPU_ROUTE, CPU slots are
      // skipped and GPU slots write fp32 partials (logits on one card, tp_->slots under tp) so the GPU overlaps both
      // gate||up and down with the CPU before waiting on ch.done.
      if (cpu && !tpm)
        require(b_->logits.size() >= size_t(M_) * (d_.top_k + 1) * d_.hidden * 4,
                "post-down CPU partials do not fit logits");
      l0::Kernel& k =
          kernel(mv, "q4_moe_down", un ? kq::moe_down_union_wg(sh()) : tpm ? kq::tp_moe_down_wg(sh()) : kq::moe_down_wg(sh()));
      if (tbl) k.indirect_host();
      k.arg_ptr(0, rt);
      k.arg_ptr(1, b_->moe_h.ptr());
      k.arg_ptr(2, tbl ? static_cast<uint8_t*>(L.expert_row) + size_t(d_.experts) * 8 : L.down->ptr());
      k.arg_ptr(3, at(*L.shared, L.shared_down_offset));
      k.arg_ptr(4, tpm ? tp_->slots : cpu ? b_->logits.ptr() : b_->y.ptr());
      if (cpu) {
        const uint32_t a = 5;
        k.arg<uint64_t>(a, ch.mlo);
        k.arg<uint64_t>(a + 1, ch.msz);
        k.arg_ptr(a + 2, ch.dec);
        k.arg_ptr(a + 3, L.expert_row);
      }
      launch(k, d_.hidden / 16, M_);
    }
    if (cpu) step_.list.wait_event(ch.done);
    if (tpm) {
      // q4_moe_finish_mail(route, slots, peer_box, box, state, spin_limit, rank, y [, w_gu, mlo, msz, dec, cpu_y]),
      // grid (HIDDEN / 256, M): merges GPU partials and CPU down sums (under cpu) and crosses via the mailbox.
      const TpLink& t = *tp_->moe;
      l0::Kernel& k =
          kernel(cpu ? mv : kq::tp_moe_mail_variant(tbl, M_, false, false, sh()), "q4_moe_finish_mail", kq::kTpFinishWg);
      if (cpu) k.indirect_host();
      k.arg_ptr(0, rt);
      k.arg_ptr(1, tp_->slots);
      k.arg_ptr(2, t.peer_land);
      k.arg_ptr(3, t.land);
      k.arg_ptr(4, t.state);
      k.arg<uint32_t>(5, tp::spin_rounds(tp::Wait::Pair, t.spin_limit));
      k.arg<uint32_t>(6, t.rank);
      k.arg_ptr(7, b_->y.ptr());
      if (cpu) {
        k.arg_ptr(8, L.expert_row);
        k.arg<uint64_t>(9, ch.mlo);
        k.arg<uint64_t>(10, ch.msz);
        k.arg_ptr(11, ch.dec);
        k.arg_ptr(12, ch.cpu_y);
      }
      launch(k, d_.hidden / kq::kTpFinishWg, M_);
    } else if (cpu) {
      // q4_moe_finish(route, part, y, w_gu, mlo, msz, dec, cpu_y), grid (HIDDEN / 256, M): merges GPU partials with cpu_y.
      l0::Kernel& k = kernel(mv, "q4_moe_finish", kq::kWideMoeFinishWg);
      k.indirect_host();
      k.arg_ptr(0, rt);
      k.arg_ptr(1, b_->logits.ptr());
      k.arg_ptr(2, b_->y.ptr());
      k.arg_ptr(3, L.expert_row);
      k.arg<uint64_t>(4, ch.mlo);
      k.arg<uint64_t>(5, ch.msz);
      k.arg_ptr(6, ch.dec);
      k.arg_ptr(7, ch.cpu_y);
      launch(k, d_.hidden / kq::kWideMoeFinishWg, M_);
      ++cpu_moe_finishes_;
    }
    src_ = HcSrc::Y;
  }

  // The 16-row list's MoE after the route (and the CPU's hand-off): q4_moe_plan writes the union's schedule once
  // (plan: argmax_part, free until the head's argmax), gate||up, the down over the sets into fp32 partials (part: the
  // logits rows, free until the head), q4_moe_finish the combine into y. Under tp the card's halves (the plan is the
  // same: both cards route on the same bits): q4_moe_finish_mail - each card's combine of its own partials (the routed
  // sum and the shared partial) stored into the peer's box, the two cards' summed card 0's first, the roundings into y.
  // An int3 layer's SwiGLU rows rotated in place before the down: q4_rot_h(h, peer_box, box, state, spin_limit, rank,
  // 0), grid (3 sub-groups, 10 slots, M) - the routed slots' rows, the block across the cut finished through the cards'
  // rotation mailboxes
  void rot_h() {
    require(tp_->rot_box && tp_->peer_rot_box && M_ <= kq::kTpRows64, "an int3 layer without the rotation mailboxes");
    const TpLink& t = *tp_->moe;
    l0::Kernel& k = kernel(kq::rot_h_variant(M_, true, sh()), "q4_rot_h", 16);
    k.arg_ptr(0, b_->moe_h.ptr());
    k.arg_ptr(1, tp_->peer_rot_box);
    k.arg_ptr(2, tp_->rot_box);
    k.arg_ptr(3, t.state);
    k.arg<uint32_t>(4, tp::spin_rounds(tp::Wait::Rotation, t.spin_limit));
    k.arg<uint32_t>(5, t.rank);
    k.arg<uint32_t>(6, 0u);
    launch(k, kq::kRotTpGroups, d_.top_k, M_);
  }

  // x_rot: an int3 layer's rotated x (tp; the _X3 binaries, the rotation of the SwiGLU rows between)
  void moe_wide(const loader::Q4Layer& L, void* rt, bool tbl, bool cpu, const CpuExperts::Channel& ch, void* x_rot) {
    void* plan = b_->argmax_part.ptr();
    void* part = b_->logits.ptr();
    const bool tpm = card();
    require(b_->argmax_part.size() >= size_t(kq::wide_moe_plan_words(M_, d_.top_k)) * 4 &&
                b_->logits.size() >= size_t(M_) * (d_.top_k + 1) * d_.hidden * 4,
            "the 16-row MoE's schedule / partial rows do not fit argmax_part / logits");
    const bool rows32 = tpm && kq::tp_deep_rows(M_);   // a tp card's 32- or 64-row list: the rows form, the tp finish
    const bool x3 = x_rot != nullptr;
    const std::string mv4 = rows32 ? kq::tp_rows_moe_variant(M_, tbl, sh(), cpu)
                           : tpm  ? kq::tp_wide_moe_variant(M_, tbl, cpu, sh())
                           : rows() ? kq::rows_moe_variant(M_, tbl, sh(), cpu)
                                    : kq::wide_moe_variant(M_, tbl, cpu, sh());
    const std::string mv = x3 ? mv4 + "_X3" : mv4;
    // the rows form's pairs in chunks: its grids' y (a shape set's every planned form where wide_moe_scalar)
    const uint32_t ch_y = (rows() && (!tpm || rows32)) || kq::wide_moe_scalar(sh()) ? kq::kRowsMoeChunks : 1;
    {
      // q4_moe_plan(route, plan, cut [, w_gu, mlo, msz, dec]), grid (1); cut: the list's Control::cut_rows (the rows
      // a verify over several requests does not verify; 0 in every other list), cut_rows_hi after it past 32 rows
      l0::Kernel& k = kernel(mv, "q4_moe_plan", kq::wide_moe_plan_wg(M_, sh().top_k));
      if (tbl) k.indirect_host();
      k.arg_ptr(0, rt);
      k.arg_ptr(1, plan);
      k.arg_ptr(2, static_cast<uint8_t*>(ctrl_) + offsetof(Control, cut_rows));
      if (cpu) {
        k.arg_ptr(3, L.expert_row);
        k.arg<uint64_t>(4, ch.mlo);
        k.arg<uint64_t>(5, ch.msz);
        k.arg_ptr(6, ch.dec);
      }
      launch(k, 1);
    }
    {
      // q4_moe_gate_up(plan, x, w_gu, w_sh_gu, h), grid (11 x 20, M)
      l0::Kernel& k = kernel(mv, "q4_moe_gate_up", tpm ? kq::tp_moe_gate_up_wg() : kq::moe_gate_up_wg(sh()));
      if (tbl) k.indirect_host();
      k.arg_ptr(0, plan);
      k.arg_ptr(1, b_->x.ptr());
      k.arg_ptr(2, tbl ? L.expert_row : L.gate_up->ptr());
      k.arg_ptr(3, L.shared->ptr());
      k.arg_ptr(4, b_->moe_h.ptr());
      if (x3) k.arg_ptr(5, x_rot);
      launch(k, tpm ? kq::tp_moe_gate_up_groups(sh()) : kq::moe_gate_up_groups(sh()), M_ * ch_y);
    }
    if (x3) rot_h();
    {
      // q4_moe_down(plan, h, w_dn, w_sh_dn, part), grid (HIDDEN / 16, ceil((top_k * M + 1) / (top_k + 1)) * ch_y)
      // Under CPU_ROUTE, CPU-assigned sets return immediately so the CPU overlaps both gate||up and down.
      l0::Kernel& k = kernel(mv, "q4_moe_down", kq::moe_down_union_wg(sh()));
      if (tbl) k.indirect_host();
      k.arg_ptr(0, plan);
      k.arg_ptr(1, b_->moe_h.ptr());
      k.arg_ptr(2, tbl ? static_cast<uint8_t*>(L.expert_row) + size_t(d_.experts) * 8 : L.down->ptr());
      k.arg_ptr(3, at(*L.shared, L.shared_down_offset));
      k.arg_ptr(4, part);
      launch(k, d_.hidden / 16, (M_ * d_.top_k + 1 + d_.top_k) / (d_.top_k + 1) * ch_y);
    }
    if (cpu) step_.list.wait_event(ch.done);
    // the finish, held back at the shape set's hc_tail_rows for the next combine (combine(): with its norm weights `w` the _HCT form, which writes H
    // and xn as q4_hc_combine_norm _Y does instead of y); under CPU_ROUTE, q4_moe_finish reads cpu_y directly for CPU slots (flushed here)
    void* y = b_->y.ptr();
    const float* const cpu_y = ch.cpu_y;
    if (tpm) {
      // q4_moe_finish_mail(route, part, peer_box, box, state, spin_limit, rank, y [, plan, cpu_y]), grid (HIDDEN / 256, M): the card's
      // combine into the peer's box, the peer's out of its own (the wide lists' MoE landing), the sum and the roundings;
      // _HCT: (..., rank, ctrl, H, inj, norm_w, xn), grid (1, M)
      const TpLink* t = tp_->moe;
      tail_ = [this, mv, rt, part, t, y, cpu, plan, cpu_y](const float* w) {
        l0::Kernel& k = w ? kernel(kq::tp_wide_moe_tail_variant(M_, sh()), "q4_moe_finish_mail", kq::kHcTailWg)
                          : kernel(mv, "q4_moe_finish_mail", kq::kWideMoeFinishWg);
        k.arg_ptr(0, rt);
        k.arg_ptr(1, part);
        k.arg_ptr(2, t->peer_land);
        k.arg_ptr(3, t->land);
        k.arg_ptr(4, t->state);
        k.arg<uint32_t>(5, tp::spin_rounds(tp::Wait::Pair, t->spin_limit));
        k.arg<uint32_t>(6, t->rank);
        if (w) {
          tail_args(k, 7, w);
          launch(k, 1, M_);
        } else {
          k.arg_ptr(7, y);
          if (cpu) {
            k.arg_ptr(8, plan);
            k.arg_ptr(9, cpu_y);
          }
          launch(k, d_.hidden / kq::kWideMoeFinishWg, M_);
        }
      };
    } else {
      // q4_moe_finish(route, part, y [, plan, cpu_y]), grid (HIDDEN / 256, M); _HCT: (route, part, ctrl, H, inj, norm_w, xn), grid (1, M)
      tail_ = [this, mv, rt, part, y, cpu, plan, cpu_y](const float* w) {
        l0::Kernel& k = w ? kernel(kq::wide_moe_tail_variant(M_, sh()), "q4_moe_finish", kq::kHcTailWg)
                          : kernel(mv, "q4_moe_finish", kq::kWideMoeFinishWg);
        k.arg_ptr(0, rt);
        k.arg_ptr(1, part);
        if (w) {
          tail_args(k, 2, w);
          launch(k, 1, M_);
        } else {
          k.arg_ptr(2, y);
          if (cpu) {
            k.arg_ptr(3, plan);
            k.arg_ptr(4, cpu_y);
          }
          launch(k, d_.hidden / kq::kWideMoeFinishWg, M_);
        }
      };
    }
    tail_layer_ = layer_;
    if (cpu || M_ != sh().hc_tail_rows) flush_tail();   // the HC tail only at the rows it measured faster at (Q4Shapes), without CPU_ROUTE
    src_ = HcSrc::Y;
  }
  // an HC tail's arguments from `a` on: ctrl, H, inj, norm_w, xn (q4_hc_tail.h)
  void tail_args(l0::Kernel& k, uint32_t a, const float* w) {
    k.arg_ptr(a, ctrl_);
    k.arg_ptr(a + 1, b_->H.ptr());
    k.arg_ptr(a + 2, b_->inj.ptr());
    k.arg_ptr(a + 3, w);
    k.arg_ptr(a + 4, b_->xn.ptr());
  }

  // A final mixer (the main model's or the head's: no inject) over what is pending (_Y), then the head GEMV into
  // `logits` and the two argmax stages (into ctrl_).
  void mixer_and_head(const l0::Mem& mixer, void* logits, bool lm = true) {
    const loader::Q4HcOffsets o = loader::q4_hc_offsets(d_, false);
    require(src_ == (d_.dense() ? HcSrc::Slices : HcSrc::Y), "the final mixer follows an MLP block");
    combine(src_, true, reinterpret_cast<const float*>(at(mixer, o.norm)));
    hc_down(mixer, o);
    {
      l0::Kernel& k = kernel(kq::hc_up_mix_variant(M_, false, true, sh()), "q4_hc_up_mix", kq::up_mix_wg(M_, sh()));
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, b_->down_f32.ptr());
      k.arg_ptr(2, at(mixer, o.up));
      k.arg_ptr(3, b_->xn.ptr());
      k.arg_ptr(4, b_->x.ptr());
      k.arg_ptr(5, b_->inj.ptr());
      launch(k, d_.hidden / 16, kq::up_mix_groups(M_));
    }
    // tp's draft step: x is the step's normed row - the other card's half of the head reads it from here
    if (tp_ && spec_.kind == ListKind::Draft) step_.list.barrier_signal(tp_->draft_ready);
    if (lm) head_half(logits);
  }

  // The head GEMV over x into `logits` and the two argmax stages (into ctrl_): under tp the card's vocabulary half.
  void head_half(void* logits) {
    head_linear(logits);
    head_pick(logits);
  }
  void head_linear(void* logits) {
    const loader::DeviceWeight& lm = *part_.lm_head;
    require(lm.shape.N == c_.vocab && lm.shape.K == d_.hidden, "lm_head is not [vocab][hidden]");
    if (lm.kind == model::WeightKind::Int8) {
      require(bool(lm.scales), "the int8 lm_head has no row scales");
      // gemm_sm_i8w at M >= 2 (gemv_i8w's arguments and [M][N] output); a tp card's vocabulary half at every M
      // (kq::tp_head_variant)
      const kernels::SmallMTuning* t = tp_ && spec_.kind != ListKind::Draft
                                           ? kernels::small_m_tuning(lm.shape.K, lm.shape.N, 1, 2)
                                           : small_m(lm.shape.K, lm.shape.N, 1, 2);
      require(lkind() == kernels::LinearKind::Gemv || M_ == 1 || t, "no gemm_sm_i8w row for the int8 lm_head");
      l0::Kernel& k = t ? kernel(kernels::gemm_sm_variant(M_, *t), kernels::gemm_sm_entry(*t), kernels::gemm_sm_wg_size(*t))
                        : kernel(kernels::gemv_i8w_variant(M_, lm.shape.K, lm.shape.N), "gemv_i8w", kernels::kGemvI8wCols);
      k.arg_ptr(0, lm.mem.ptr());
      k.arg_ptr(1, lm.scales->ptr());
      k.arg_ptr(2, b_->x.ptr());
      k.arg_ptr(3, logits);
      if (t)
        launch(k, lm.shape.N / kernels::gemm_sm_cols(*t), kernels::gemm_sm_grid_y(*t));
      else
        launch(k, lm.shape.N / kernels::kGemvI8wCols);
    } else {
      require(lm.kind == model::WeightKind::Bf16, "lm_head is int8 or bf16");
      bf16_linear(lm.mem.ptr(), lm.shape.K, lm.shape.N, b_->x.ptr(), logits, size_t(M_) * lm.shape.N * 4);
    }
  }
  // the two argmax stages over `logits` (into ctrl_), and a draft step's probability
  void head_pick(void* logits) {
    require(kq::argmax_groups() <= kq::kArgmaxWg, "argmax_stage2 folds at most 256 groups");
    if (tp_) {   // the card's vocabulary half: the global id and its value into Control (the host merges)
      const unsigned rank = tp_->link->rank;
      const std::string v = kernels::tp_argmax_variant(M_, c_.vocab, c_.vocab_used, rank * c_.vocab);
      {
        l0::Kernel& k = kernel(v, "tp_argmax_stage1", kq::kArgmaxWg);
        k.arg_ptr(0, logits);
        k.arg_ptr(1, b_->argmax_part.ptr());
        launch(k, (c_.vocab + kq::kArgmaxChunk - 1) / kq::kArgmaxChunk, M_);
      }
      if (rows()) {   // each run's rows: its own stage 2 into its Control's out / outv (the 8-row build: the 16-row
                      // one writes the wide fields); the host merges each run's two halves
        const size_t pr = size_t((c_.vocab + kq::kArgmaxChunk - 1) / kq::kArgmaxChunk) * 8;
        side_by_side([&] {
          each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) {
            l0::Kernel& k = kernel(kernels::tp_argmax_variant(kDfRows, c_.vocab, c_.vocab_used, rank * c_.vocab),
                                   "tp_argmax_stage2", kq::kArgmaxWg);
            k.arg_ptr(0, ctrl_);
            k.arg_ptr(1, at(sh.argmax_part, r0 * pr));
            launch(k, 1, 1);
          });
        });
        return;
      }
      {
        l0::Kernel& k = kernel(v, "tp_argmax_stage2", kq::kArgmaxWg);
        k.arg_ptr(0, ctrl_);
        k.arg_ptr(1, b_->argmax_part.ptr());
        launch(k, 1, 1);
      }
      if (spec_.kind == ListKind::Draft) draft_prob(logits);
      return;
    }
    {
      l0::Kernel& k = kernel(kq::argmax1_variant(M_), "argmax_stage1", kq::kArgmaxWg);
      k.arg_ptr(0, logits);
      k.arg_ptr(1, b_->argmax_part.ptr());
      launch(k, kq::argmax_groups(), M_);
    }
    if (rows()) {   // each run's rows into its own Control
      const size_t pr = b_->argmax_part.size() / b_->rows;
      side_by_side([&] {
        each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) {
          l0::Kernel& k = kernel(wide() ? kernels::argmax_stage2_variant(M_) : kq::argmax2_variant(), "argmax_stage2",
                                 kq::kArgmaxWg);
          k.arg_ptr(0, ctrl_);
          k.arg_ptr(1, at(sh.argmax_part, r0 * pr));
          launch(k, 1, 1);
        });
      });
    } else {
      // the 16-row list's writes Control::wide_out (argmax_stage2_W16, Qwen3.8's binary: the vocabulary is one)
      l0::Kernel& k = kernel(wide() ? kernels::argmax_stage2_variant(M_) : kq::argmax2_variant(), "argmax_stage2",
                             kq::kArgmaxWg);
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, b_->argmax_part.ptr());
      launch(k, 1, 1);
    }
    if (spec_.kind == ListKind::Draft) draft_prob(logits);
  }

  // a draft step's probability, after its argmax - draft_prob.cl (Qwen3.8's) over the logits row the step
  // wrote (under tp the card's vocabulary half), its softmax max and normaliser into ctrl_'s draft_stat; the host
  // merges tp's two. argmax_part is free again once the argmax's stage 2 has read it.
  void draft_prob(void* logits) {
    const std::string v = kernels::draft_prob_variant(c_.vocab, c_.vocab_used);
    {
      l0::Kernel& k = kernel(v, "draft_prob_stage1", kq::kArgmaxWg);
      k.arg_ptr(0, logits);
      k.arg_ptr(1, b_->argmax_part.ptr());
      launch(k, (c_.vocab + kq::kArgmaxChunk - 1) / kq::kArgmaxChunk, 1);
    }
    {
      l0::Kernel& k = kernel(v, "draft_prob_stage2", kq::kArgmaxWg);
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, b_->argmax_part.ptr());
      launch(k, 1, 1);
    }
  }

  void head() { mixer_and_head(*part_.final_mixer, b_->logits.ptr()); }

  // --- the MTP head ------------------------------------------------------------------------------------
  // The fusion over M_ rows of R (`R`: [M][10240] bf16) and the head Control's tokens: q4_mtp_norm, fc_embedding at
  // M, fc_hidden at M = 4 a row, q4_mtp_fuse -> b.H (the head layer's input, materialised). `rows` (the 16-row list
  // over several requests: its runs' rows, a multiple of 4): fc_hidden at 16 rows a launch over 4 rows' streams (the
  // ROWG build, every row bitwise the 4-row build's).
  void mtp_fuse(const void* R, uint32_t rows = 0) {
    const Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
    const loader::Q4MtpFcOffsets o = loader::q4_mtp_fc_offsets(d_);
    const l0::Mem& fc = *part_.mtp_fc;
    const std::string v = kq::mtp_variant(M_, false, sh());
    {
      // q4_mtp_norm(ctrl, R, embed, w_e, w_h, xe, xh), grid (1 + 4, M)
      l0::Kernel& k = kernel(v, "q4_mtp_norm", kq::kMtpWg);
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, R);
      k.arg_ptr(2, mtp_->embed);
      k.arg_ptr(3, at(fc, o.norm_embedding));
      k.arg_ptr(4, at(fc, o.norm_hidden));
      k.arg_ptr(5, mb.xe.ptr());
      k.arg_ptr(6, mb.xh.ptr());
      launch(k, 1 + d_.hc, M_);
    }
    bf16_linear(at(fc, o.fc_embedding), d_.hidden, d_.hidden, mb.xe.ptr(), mb.fe.ptr(), mb.fe.size());
    const uint32_t per = rows ? kWideRows / d_.hc : 1;   // the rows a fc_hidden launch takes
    require(rows % per == 0 && rows <= M_, "the fusion's rows over several requests are whole groups of 4");
    for (uint32_t r = 0; r < (rows ? rows : M_); r += per)   // a row's 4 streams: one GEMV at M = 4 (16 at `rows`)
      bf16_linear(at(fc, o.fc_hidden), d_.hidden, d_.hidden, at(mb.xh, size_t(r) * d_.hc_n() * 2),
                  at(mb.fh, size_t(r) * d_.hc * d_.hidden * 4), size_t(per) * d_.hc * d_.hidden * 4, per * d_.hc);
    {
      // q4_mtp_fuse(ctrl, fe, fh, H), grid (10240 / 256, M)
      l0::Kernel& k = kernel(v, "q4_mtp_fuse", kq::kMtpWg);
      k.arg_ptr(0, ctrl_);
      k.arg_ptr(1, mb.fe.ptr());
      k.arg_ptr(2, mb.fh.ptr());
      k.arg_ptr(3, b_->H.ptr());
      launch(k, d_.hc_n() / kq::kMtpWg, M_);
    }
    src_ = HcSrc::None;   // H is materialised: the head layer's first combine is _X
  }

  // The verify list's head pass (last device): the M rows' pre-mixer H into hh rows 1..M, then the head on (hh[r],
  // the head Control's cur_token[r]) at positions pos - 1 + r - the attn side up to its K / V and indexer keys only.
  void head_kv_pass() {
    Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
    step_.list.copy(mb.hh_row(1), b_->H.ptr(), size_t(M_) * d_.hc_n() * 2);   // R_{pos .. pos + M - 1}
    layer_ = -2;
    ctrl_ = mb.hctl.ptr();
    const loader::Q4Layer& L = *part_.mtp;
    mtp_fuse(mb.hh_row(0));
    hc(*L.hc_attn, true);
    const uint32_t S = qsa_proj(L, b_->idx_f32.ptr());
    require(S == 1, "the head's q||gate||k||v is bf16 (S 1)");
    qsa_prep(L, S, QsaTarget{mb.k(), mb.v(), mb.idx_tail.ptr(), mb.keys(), mb.k_scale(), mb.v_scale(), b_->pages},
             b_->idx_f32.ptr());
    ctrl_ = b_->control.ptr();
    layer_ = -1;
  }

  // The head pass over several requests' runs (ListSpec::runs, kVerifyRows rows each): each run's pre-mixer H into its
  // hh rows 1..n (its next step's R) and its R rows (hh 0..n - 1) into the list's H rows; then the fusion (the first
  // request's head buffers its scratch rows), the hyper-connections and the projections once over the list's rows (its
  // Control: each run's ids at its rows), and the K / V write and the indexer's keys one launch over every run (each at
  // its head Control's position, through its page table, into its own tail ring). Every row bitwise its request's own
  // pass (kernels test --bench-head-rows; qwen4exp_pool_test rows).
  void head_kv_rows() {
    const size_t hb = size_t(d_.hc_n()) * 2;
    const MtpBinding* const head = mtp_;
    each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) {
      step_.list.copy(mtp_->bufs->hh_row(1), at(sh.H, r0 * hb), M_ * hb);   // R_{pos .. pos + n - 1}
    });
    uint32_t rows = 0;
    each_run([&](Qwen4ExpBuffers& sh, uint32_t r0) {
      step_.list.copy(at(sh.H, r0 * hb), mtp_->bufs->hh_row(0), M_ * hb);
      rows = r0 + M_;
    });
    layer_ = -2;
    mtp_ = spec_.runs[0].mtp;
    const loader::Q4Layer& L = *part_.mtp;
    mtp_fuse(b_->H.ptr(), rows);
    hc(*L.hc_attn, true);
    const uint32_t S = qsa_proj(L, b_->idx_f32.ptr());
    require(S == 1, "the head's q||gate||k||v is bf16 (S 1)");
    Runs r{};
    std::vector<QsaTarget> ts;
    each_run([&](Qwen4ExpBuffers&, uint32_t r0) {
      Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
      const uint32_t z = uint32_t(ts.size());
      ts.push_back({mb.k(), mb.v(), mb.idx_tail.ptr(), mb.keys(), mb.k_scale(), mb.v_scale(), b_->pages});
      r.ctrl[z] = mb.hctl.ptr();
      r.pages[z] = b_->pages;
      r.tail[z] = ts.back().tail;
      r.r0[0] |= uint64_t(r0) << (8 * z);
      r.n[0] |= uint64_t(M_) << (8 * z);
      r.rows = r0 + M_;
      r.count = z + 1;
    });
    for (const QsaTarget& t : ts)
      require(t.pages && t.k == ts[0].k && t.v == ts[0].v && t.ks == ts[0].ks && t.vs == ts[0].vs &&
                  t.keys == ts[0].keys,
              "the head's K / V over several requests is one page pool's, each run through its page table");
    for (size_t z = ts.size(); z < 4; ++z) r.ctrl[z] = r.ctrl[0], r.pages[z] = r.pages[0], r.tail[z] = r.tail[0];
    attn_prep(L, S, ts[0], &r);
    idx_prep(L, ts[0], b_->idx_f32.ptr(), &r);
    mtp_ = head;
    layer_ = -1;
  }

  // A draft step (last device, M = 1, the head Control).
  void draft_step() {
    draft_body(true);
    ctrl_ = b_->control.ptr();
    layer_ = -1;
  }
  // A draft step over several requests (ListSpec::runs, one row a request; M_ the requests): the head layer once over
  // the rows - the fusion, the hyper-connections, the projections, o, the router and the MoE (q4_moe.cl's per-row form
  // with the bf16 shared expert) and the head's mixer at M_, the head GEMV over the rows - and each request's attention
  // alone at M = 1 on its own head KV, Control and selection (its row of q||gate||k||v and the indexer into its
  // buffers, its attention row back). Each request's R row comes from its own buffers (hh row 0 at step 0, its H after
  // the previous step's layer, copied back below), so a request may leave the list between steps. Lossless, not bitwise
  // the request's own draft list (the shared kernels' M-row forms); its logits row back into its own, its argmax and
  // probability into its head Control.
  void draft_rows_step() {
    const size_t hb = size_t(d_.hc_n()) * 2, lb = size_t(d_.vocab) * 4;
    const loader::Q4Layer& L = *part_.mtp;
    layer_ = -2;
    mtp_ = spec_.runs[0].mtp;   // the fusion's scratch rows and the embedding: the first request's head buffers
    each_run([&](Qwen4ExpBuffers& sh, uint32_t r) {
      step_.list.copy(at(sh.H, r * hb), spec_.draft == 0 ? mtp_->bufs->hh_row(0) : b_->H.ptr(), hb);
    });
    mtp_fuse(b_->H.ptr());
    hc(*L.hc_attn, true);
    const uint32_t S = qsa_proj(L, b_->idx_f32.ptr());
    require(S == 1, "the head's q||gate||k||v is bf16 (S 1)");
    const uint32_t N = L.qsa_qkvg->shape.N;
    const size_t ir = size_t(d_.idx_n()) * 4, orow = size_t(d_.q_n()) * 2;
    each_run([&](Qwen4ExpBuffers& sh, uint32_t r) {
      Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
      step_.list.copy(b_->partials.ptr(), at(sh.partials, size_t(r) * N * 4), size_t(N) * 4);
      step_.list.copy(b_->idx_f32.ptr(), at(sh.idx_f32, r * ir), ir);
      const QsaTarget t{mb.k(), mb.v(), mb.idx_tail.ptr(), mb.keys(), mb.k_scale(), mb.v_scale(), b_->pages};
      qsa_prep(L, S, t, b_->idx_f32.ptr());
      if (spec_.select) qsa_select(t, mb.list.ptr(), mb.diag.ptr());
      qsa_attend(t, mb.list.ptr());   // steps after a selecting one attend its list as it is
      step_.list.copy(at(sh.attn_out, r * orow), b_->attn_out.ptr(), orow);
    });
    slices_ = linear(*L.qsa_o, b_->attn_out.ptr(), b_->partials);
    src_ = HcSrc::Slices;
    hc(*L.hc_mlp, true);
    if (d_.dense())
      mlp(L);   // the head's bf16 dense MLP
    else
      moe(L, b_->routes.ptr(), true);   // bf16 shared (q4_mtp_desc)
    mixer_and_head(*part_.mtp_mixer, nullptr, false);   // its combine folds the MoE into H
    each_run([&](Qwen4ExpBuffers& sh, uint32_t r) {   // each request's H after the layer: its next step's R
      step_.list.copy(b_->H.ptr(), at(sh.H, r * hb), hb);
    });
    head_linear(b_->logits.ptr());
    each_run([&](Qwen4ExpBuffers& sh, uint32_t r) {
      void* own = at(mtp_->bufs->logits, size_t(spec_.draft) * lb);
      step_.list.copy(own, at(sh.logits, r * lb), lb);
      head_pick(own);
    });
    mtp_ = nullptr;
    layer_ = -1;
  }
  void draft_body(bool lm) {
    Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
    require(M_ == 1 && spec_.draft < kMaxDraft, "a draft step is M = 1, index < kMaxDraft");
    layer_ = -2;
    ctrl_ = mb.hctl.ptr();
    const loader::Q4Layer& L = *part_.mtp;
    mtp_fuse(spec_.draft == 0 ? mb.hh_row(0) : b_->H.ptr());
    hc(*L.hc_attn, true);
    const uint32_t S = qsa_proj(L, b_->idx_f32.ptr());
    require(S == 1, "the head's q||gate||k||v is bf16 (S 1)");
    const QsaTarget t{mb.k(), mb.v(), mb.idx_tail.ptr(), mb.keys(), mb.k_scale(), mb.v_scale(), b_->pages};
    qsa_prep(L, S, t, b_->idx_f32.ptr());
    if (spec_.select) qsa_select(t, mb.list.ptr(), mb.diag.ptr());
    qsa_attend(t, mb.list.ptr());   // steps after a selecting one attend its list as it is
    slices_ = linear(*L.qsa_o, b_->attn_out.ptr(), b_->partials);
    src_ = HcSrc::Slices;
    hc(*L.hc_mlp, true);
    if (d_.dense())
      mlp(L);   // the head's bf16 dense MLP
    else
      moe(L, at(mb.routes, size_t(spec_.draft) * kRouteWords * 4), true);   // bf16 shared (q4_mtp_desc)
    mixer_and_head(*part_.mtp_mixer, at(mb.logits, size_t(spec_.draft) * d_.vocab * 4), lm);
  }

  // a draft step on the card without the head - its vocabulary half of the head over the head card's x.
  void draft_head_half() {
    require(M_ == 1 && spec_.draft < kMaxDraft, "a draft step is M = 1, index < kMaxDraft");
    step_.list.wait_event(tp_->draft_ready);
    step_.list.copy(b_->x.ptr(), tp_->peer_x, size_t(d_.hidden) * 2);
    layer_ = -2;
    ctrl_ = tp_->draft_ctl;
    head_half(at(b_->logits, size_t(spec_.draft) * c_.vocab * 4));
    ctrl_ = b_->control.ptr();
    layer_ = -1;
  }

  l0::Context& ctx_;
  const loader::Q4LoadedModel& m_;
  const loader::Q4DevicePart& part_;
  const model::Qwen4ExpDesc& d_;
  const model::Qwen4ExpDesc& c_;   // the card's descriptor under tp (q4_tp_card), else d_
  Qwen4ExpBuffers* b_;
  l0::Mem* tap_;
  uint32_t h_taps_ = 0;   // ListSpec::h_tap's combines so far
  const l0::Mem* injected_;
  const ListSpec spec_;
  const MtpBinding* mtp_;
  const Q4TpBinding* tp_;
  uint32_t M_;
  void* ctrl_;                 // the Control the kernels read: the device's, or the head's for its launches
  CapturedStep step_;
  HcSrc src_ = HcSrc::None;    // what the next combine folds
  // the launch that makes what is pending, held back for the next combine (a wide list's MoE finish or tp_sum): called
  // with that combine's norm weights it binds its HC tail form, with null its plain form
  std::function<void(const float*)> tail_;
  int tail_layer_ = -1;
  size_t folds_ = 0;           // the combines taken into a tail
  size_t cpu_moe_finishes_ = 0;   // post-down CPU_ROUTE q4_moe_finish launches (one card, non-wide)
  uint32_t slices_ = 1;        // the pending mixer GEMV's split-K (HcSrc::Slices)
  int layer_ = -1, pending_layer_ = -1;
  bool alone_ = false;         // inside a draft run: the request's own step (rows() false)
  bool run_wide_ = false;      // inside an 8-row run of a verify over several requests: its parts the wide forms
  bool in_run_ = false;        // inside any run of a verify over several requests
  std::string pending_entry_, pending_variant_;
};

}  // namespace

CapturedStep build(l0::Context& ctx, const loader::Q4LoadedModel& m, const loader::Q4DevicePart& part,
                   Qwen4ExpBuffers& b, l0::Mem* tap, const l0::Mem* injected, const ListSpec& spec,
                   const MtpBinding* mtp, const Q4TpBinding* tp) {
  return Walk(ctx, m, part, b, tap, injected, spec, mtp, tp).run();
}

uint32_t step_misses(l0::CmdList& imm, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& d,
                     const std::vector<uint32_t>& routes) {
  if (!part.expert_table) return 0;
  std::vector<uint64_t> table(part.expert_table->size() / 8);
  imm.copy(table.data(), part.expert_table->ptr(), table.size() * 8);
  uint32_t n = 0;
  for (uint32_t l = part.first; l < part.end; ++l) {
    const loader::Q4Layer& L = part.layer(l);
    if (!L.mirror) continue;
    const uint64_t lo = reinterpret_cast<uint64_t>(L.mirror->ptr()), hi = lo + L.mirror->size();
    for (uint32_t k = 0; k < d.top_k; ++k) {
      const uint64_t a = table[size_t(l - part.first) * 2 * d.experts +
                               routes[size_t(l) * kRouteWords + kernels::qwen4exp::route::kIds + k]];
      n += a >= lo && a < hi;
    }
  }
  return n;
}

std::vector<uint64_t> read_expert_samples(l0::Context& ctx, l0::CmdList& imm, const loader::Q4DevicePart& part) {
  // The B580 timed out fetching 51,200 scattered samples in one dispatch. Keep each
  // synchronous launch bounded, including the last partial group, and still check every word.
  constexpr uint32_t batch = 2048, wg = kernels::qwen4exp::kExpertCheckWg;
  const uint32_t n = uint32_t(part.check_words.size());
  const uint32_t cap = std::min(batch, n);
  l0::Mem idx(ctx, l0::MemKind::Device, cap * 4), off(ctx, l0::MemKind::Device, cap * 4),
      out(ctx, l0::MemKind::Device, cap * 8);
  l0::Module mod(ctx, kernels::path(kernels::qwen4exp::expert_check_variant()));
  l0::Kernel k = mod.kernel("q4_expert_check");
  k.group_size(wg);
  k.indirect_host();
  k.arg_ptr(0, part.expert_table->ptr());
  k.arg_ptr(1, idx.ptr());
  k.arg_ptr(2, off.ptr());
  k.arg_ptr(3, out.ptr());
  std::vector<uint64_t> got(n);
  for (uint32_t base = 0; base < n; base += batch) {
    const uint32_t count = std::min(batch, n - base);
    imm.copy(idx.ptr(), part.check_idx.data() + base, count * 4);
    imm.copy(off.ptr(), part.check_off.data() + base, count * 4);
    k.arg(4, count);
    imm.launch(k, (count + wg - 1) / wg);
    imm.copy(got.data() + base, out.ptr(), count * 8);
  }
  return got;
}

}  // namespace runtime::qwen4exp
