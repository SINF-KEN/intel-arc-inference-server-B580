#include "runtime/dflash/dflash_capture.h"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/dflash_kernels.h"
#include "kernels/kernels.h"
#include "loader/dflash_layout.h"
#include "runtime/buffers.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/tp_protocol.h"

// dflash_capture.cc - the DFlash drafter's draft and projection lists (dflash_capture.h has both walks in order). Every
// binding site names the kernel it honours; argument orders are each __kernel's in src/kernels/dflash/df_*.cl and the
// reused gemm_sm.cl (gemm_sm_i8w; gemv_i8w.cl under the test override) / gemv_bf16.cl.
namespace runtime::dflash {
namespace {

namespace kd = kernels::dflash;

static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4,
              "runtime::Control and CTRL_DEFINES disagree");

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::dflash capture: " + what);
}
const uint8_t* at(const void* p, size_t off) { return static_cast<const uint8_t*>(p) + off; }

class Walk {
 public:
  Walk(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b, const CaptureOptions& opt,
       const TpLink* tp = nullptr, uint32_t session = 0, const DFlashHeadSide* hs = nullptr)
      : ctx_(ctx), w_(w), d_(w.desc), b_(b), s_(b.session(session)), opt_(opt), tp_(tp), hs_(hs),
        step_{l0::CmdList::regular(ctx), 0, {}, {}, {}} {
    if (opt_.profile) opt_.profile->events.clear();
  }

  // the selector's tail of a TP card's half (build_dflash_tail) - over the merged candidates in cand /
  // unary and the final norm's rows the card's draft list left in x.
  CapturedStep tail(const void* control, size_t control_bytes) {
    check_common();
    require(tp_ == nullptr && control_bytes >= sizeof(Control), "the tail is captured without a crossing");
    candidates_copy(false);
    if (d_.dspine()) {   // the serial walk and its table over the merged picks and their base logits
      M_ = kd::kSpineM;
      spine_walk(control);
      return finish(tail_launches(d_), "DSpine tail");
    }
    if (d_.v2() && !walks_rows()) gemv(*w_.sel_proj, b_.x.ptr(), b_.hid->ptr());
    select(control);
    return finish(tail_launches(d_) - walks_rows(), "tail");
  }
  // the batched draft's tail on a TP card (build_dflash_tail_seqs): the selector over the merged candidates of every
  // block's rows, each block's drafts into its slot's Control and its session's readback.
  CapturedStep tail_seqs(const std::vector<const void*>& ctrls, uint32_t rows) {
    check_common();
    require(ctrls.size() >= 2 && ctrls.size() <= (rows == kd::kSeqsRows ? kd::kSeqsWide : kd::kSeqs) && b_.seqs &&
                group_fits(ctrls.size()) && d_.v2() && int4() && b_.draft_rows >= rows &&
                (rows == kd::kSeqsRowsHalf || rows == kd::kSeqsRows),
            "the batched tail is built for 2..4 slots (every session, or a group past four) of the int4 DFlash 2 "
            "drafter at 16 or 32 rows, and for up to eight at 32");
    ctrls_ = &ctrls;
    M_ = rows;
    candidates_copy(false);
    const bool projected = first_of_two() || walks_rows();
    if (!projected) gemv(*w_.sel_proj, b_.x.ptr(), b_.hid->ptr());
    select(ctrls[0]);
    return finish(tail_launches(d_) - projected, "batched tail");
  }

  // the head side of a split draft (build_dflash_draft_head): the exact rerank of the candidates the layers' list
  // copied over, the selector's projection and the walk - on the head's card, over its copies of the rows
  CapturedStep head(const DFlashTarget& t, const void* control, size_t control_bytes) {
    check_common();
    require(hs_ && w_.candidate_head && t.head && t.head->kind == model::WeightKind::Int8 && !tp_ &&
                t.head->shape.N == d_.vocab && control_bytes >= sizeof(Control),
            "the split head is the candidate head's path over a full int8 target head");
    for (const std::string& v : {kd::rerank_variant(w_.candidates, d_.hidden),
                                 ctrls_ ? kd::select_seqs_variant(M_, fold(), blocks()) : kd::select_variant(d_.v2(), sh_, fold())})
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
    if (hs_->halves() && !ctrls_) {   // card 1's half once x is here, then both halves' 16 merged
      step_.list.wait_event(hs_->x_ready);
      half_head(t, 1, hs_->rows1->ptr(), hs_->x->ptr(), hs_->logits->ptr(), hs_->tpart->ptr(), hs_->candidate->ptr(),
                hs_->cand1->ptr(), hs_->unary1->ptr());
      step_.list.wait_event(hs_->c_ready);
      {   // df_rerank_merge(c0, u0, c1, u1, cand, unary), a work-item a draft row
        l0::Kernel& k = kernel(kd::rerank_merge_variant(), "df_rerank_merge", kd::kM);
        k.arg_ptr(0, hs_->cand0->ptr());
        k.arg_ptr(1, hs_->unary0->ptr());
        k.arg_ptr(2, hs_->cand1->ptr());
        k.arg_ptr(3, hs_->unary1->ptr());
        k.arg_ptr(4, hs_->cand->ptr());
        k.arg_ptr(5, hs_->unary->ptr());
        launch(k, 1);
      }
      if (d_.v2()) gemv(*w_.sel_proj, hs_->x->ptr(), hs_->hid->ptr());
      select(control, hs_->cand->ptr(), hs_->unary->ptr(), d_.v2() ? hs_->hid->ptr() : hs_->unary->ptr());
      return finish(head_launches(d_) + 4, "split head over the vocabulary halves");
    }
    copy_in();
    if (ctrls_) step_.list.wait_event(hs_->rows_ready);   // the layers' rows, from the list submitted beside this one
    rerank(t, hs_->x->ptr(), hs_->candidate->ptr(), hs_->tpart->ptr(), hs_->cand->ptr(), hs_->unary->ptr());
    if (d_.v2()) gemv(*w_.sel_proj, hs_->x->ptr(), hs_->hid->ptr());
    select(control, hs_->cand->ptr(), hs_->unary->ptr(), d_.v2() ? hs_->hid->ptr() : hs_->unary->ptr());
    return finish(head_launches(d_), "split head");
  }
  // the batched draft's head side (build_dflash_draft_head_seqs): head()'s over the row table, each block's drafts
  // into its slot's Control ctrls[z] and its session's readback
  // at `rows` rows: kM, or past it for the int4 drafter (its layers' list at the same rows)
  CapturedStep head_seqs(const DFlashTarget& t, const std::vector<const void*>& ctrls, uint32_t rows) {
    require(seqs_shape(rows, ctrls.size(), true) && b_.seqs && group_fits(ctrls.size()),
            "the batched split head is built for 2..4 slots (8 at 32 rows, 16 at 64), a Control a session");
    require(rows == kd::kM || (b_.draft_rows >= rows && int4()),
            "the batched split head at " + std::to_string(rows) + " rows: kM, or past it for the int4 drafter");
    require(hs_ && hs_->rows_ready, "the batched split head without the layers' event");
    ctrls_ = &ctrls;
    head_list_ = true;
    M_ = rows;
    return head(t, ctrls[0], sizeof(Control));
  }

  CapturedStep draft(const DFlashTarget& t, const l0::Mem& control) { return draft(t, control.ptr(), control.size()); }
  // the batched draft - the same walk over the row table (DFlashBuffers::seqs), block z the engine's slot
  // session_of(z): its Control ctrls[z], its session's ring and readback. Only the block-aware launches change binary.
  // On a TP card (`tp_`) the half's walk up to its candidates (draft()'s TP form), up to four blocks in 16 or 32 rows:
  // the all-reduces at the list's rows on the link's landing (the target's 32-row one).
  CapturedStep draft_seqs(const DFlashTarget& t, const std::vector<const void*>& ctrls, uint32_t rows) {
    // (a TP card's half: up to eight blocks at 32 rows too, the pass over both session groups, and up to sixteen)
    require((seqs_shape(rows, ctrls.size(), tp_ == nullptr) ||
             (tp_ && rows == kd::kSeqsRows && ctrls.size() <= kd::kSeqsMost)) &&
                b_.seqs && group_fits(ctrls.size()) &&
                opt_.dflash_attn_dpas && d_.v2() &&
                (tp_ ? sh_.NH == kd::kQwen38Tp.NH && (rows == kd::kSeqsRowsHalf || rows == kd::kSeqsRows)
                     : &sh_ == &kd::kQwen38 || &sh_ == &kd::kQwen4Moe || &sh_ == &kd::kFlashNext),
            "the batched draft is built for 2..4 slots (off a TP card's half 8, 16 at 64 rows), one card's shapes "
            "(Qwen3.8's, Qwen4-35B-A3B's or Qwen3.8-Flash-Next's drafter) or a TP card's half at 16 or 32 rows, DFlash 2 "
            "with the DPAS attention");
    // past kM rows the int4 drafter with the 2-bit candidate head (its binaries).
    require(rows == kd::kM || (b_.draft_rows >= rows && int4() && w_.candidate_head && w_.candidate_bits == 2),
            "the batched draft at " + std::to_string(rows) + " rows: kM, or past it for the int4 drafter with the "
            "2-bit candidate head and its scratch");
    require(!hs_ || hs_->rows_ready, "the split batched draft's layers without their event");
    ctrls_ = &ctrls;
    M_ = rows;
    return draft(t, ctrls[0], sizeof(Control));
  }
  // a further slot's Control lives in the engine's slot block, not an allocation of its own.
  CapturedStep draft(const DFlashTarget& t, const void* ctrl, size_t ctrl_bytes) {
    if (d_.dspine()) return spine_draft(t, ctrl, ctrl_bytes);
    check_common();
    require(t.embed && t.head, "the target's embedding and head are not given");
    require(t.head->kind == model::WeightKind::Int8 || t.head->kind == model::WeightKind::Bf16,
            "the target's head is int4 (--quant_lm_head): no draft binaries for it - load the head int8 or bf16");
    require(t.head->shape.K == d_.hidden, "the target's head is not [rows][hidden]");
    require(t.vocab_rows == d_.vocab && t.embed->size() >= size_t(t.vocab_rows) * d_.hidden * 2,
            "the target's embedding / vocabulary is not the drafter's (vocab_size " + std::to_string(d_.vocab) + ")");
    require(!w_.candidate_head || t.head->kind == model::WeightKind::Int8,
            "the int4 candidate head requires a full int8 target head for exact rerank");
    const uint32_t N = t.head->shape.N;
    // a TP card's head is its vocabulary half.
    require(N == (tp_ ? kd::kTpVocabHalf : d_.vocab),
            "the full head has " + std::to_string(N) + " rows, not vocab_size (a TP card's: its half)");
    require(b_.head_rows == N, "the buffers were sized for a head of " + std::to_string(b_.head_rows) + " rows, not " +
                                   std::to_string(N));
    require(ctrl_bytes >= sizeof(Control), "the control block is smaller than runtime::Control");
    const unsigned fmt = w_.format == loader::DraftFormat::Int4G64 ? 2u : w_.format == loader::DraftFormat::Int8 ? 1u : 0u;
    // a TP card's half - the candidate head's path at its vocabulary half, the DPAS attention.
    require(!tp_ || (w_.candidate_head && fmt != 0 && opt_.dflash_attn_dpas &&
                     lkind() == kernels::LinearKind::SmallM && d_.v2()),
            "a TP card's draft list is built for DFlash 2 with the candidate head, int8 or int4 linears on gemm_sm and "
            "the DPAS attention");
    const std::vector<std::string> variants =
        tp_ ? kd::tp_draft_variants(fmt, tp_->rank, w_.candidate_bits, w_.candidates, attn_ks())
            : kd::draft_variants(d_.v2(), fmt, t.head->kind == model::WeightKind::Int8, lkind(),
                                 hkind(), opt_.dflash_attn_heads, opt_.dflash_attn_rows, bool(w_.candidate_head),
                                 opt_.dflash_attn_dpas, attn_ks(),
                                 w_.candidate_bits, w_.candidates, sh_);
    std::vector<std::string> need = variants;
    if (ctrls_)   // (a TP card's half over eight rings: the four-ring names here, its part's own name below)
      for (const std::string& v : kd::seqs_variants(M_, fold(), sh_, tp_ ? std::min(blocks(), kd::kSeqs) : blocks()))
        need.push_back(v);
    if (M_ != kd::kM && !tp_) {   // the wide forms (the linears' are gemm_sm's names at M_)
      need = kd::seqs_variants(M_, fold(), sh_, blocks());
      need.push_back(kernels::gemm_sm_variant(M_ - 1, *kernels::small_m_tuning(d_.hidden, N, 1, 3)));
      need.push_back(kd::candidate_topk_variant(w_.candidates));
      need.push_back(kd::rerank_variant(w_.candidates, d_.hidden));
    }
    if (M_ != kd::kM && tp_) {   // a TP card's: the half's SEQS forms, its head's rows, the crossing at the list's rows
      need = kd::tp_seqs_variants(tp_->rank, M_);
      if (blocks() == kd::kSeqsWide) need.push_back(kd::tp_attn_seqs8_variant());
      if (blocks() == kd::kSeqsMost) need.push_back(kd::tp_attn_seqs16_variant());
    }
    for (const std::string& v : need)
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_DFLASH=ON");
    require(!hs_ || (w_.candidate_head && !tp_ && (M_ == kd::kM || ctrls_)),
            "the split draft is the 8 rows of the candidate head's path on one card's shapes (the batched one also "
            "its four blocks)");
    const uint32_t M = M_, H = d_.hidden;

    layer_ = -1;
    {   // df_embed(ctrl, embed, mask_row, in_scale, resid), grid (1, M)
      l0::Kernel& k = kernel(seqs_prep(), "df_embed", kd::kWg);
      k.arg_ptr(0, ctrls_ ? table() : ctrl);
      k.arg_ptr(1, t.embed->ptr());
      k.arg_ptr(2, w_.mask_row->ptr());
      k.arg(3, d_.in_scale);
      k.arg_ptr(4, b_.resid.ptr());
      launch(k, 1, M);
    }
    const size_t ring_layer = size_t(d_.window[0]) * d_.kv_n() * 2;
    for (uint32_t l = 0; l < d_.layers; ++l) {
      layer_ = int(l);
      const loader::DFlashLayerWeights& L = w_.layers[l];
      const float* norms = L.norms.as<float>();
      const void* attn_base = d_.v2() ? at(w_.conv_base->ptr(), loader::dflash_conv_base_off(d_, l, 0, 0) * 4) : nullptr;
      const void* mlp_base = d_.v2() ? at(w_.conv_base->ptr(), loader::dflash_conv_base_off(d_, l, 1, 0) * 4) : nullptr;
      // attention sub-block
      norm(b_.resid.ptr(), norms);
      const void* qkv_in = b_.x.ptr();
      if (d_.v2()) {
        gemv(*L.attn_kproj, b_.x.ptr(), b_.co->ptr());
        conv(true, b_.h.ptr(), attn_base, b_.xa.ptr());
        qkv_in = b_.xa.ptr();
      }
      gemv(L.qkv, qkv_in, b_.gout.ptr());
      {   // df_qkv_prep(ctrl, qkv, qn_kn, rope, q, kb, vb), grid (NH + 2 NKV, M), WG HD
        l0::Kernel& k = kernel(seqs_prep(), "df_qkv_prep", d_.head_dim);
        k.arg_ptr(0, ctrls_ ? table() : ctrl);
        k.arg_ptr(1, b_.gout.ptr());
        k.arg_ptr(2, at(w_.qk_norm->ptr(), loader::dflash_qk_norm_off(d_, l, 0) * 4));
        k.arg_ptr(3, b_.rope.ptr());
        k.arg_ptr(4, b_.q.ptr());
        k.arg_ptr(5, b_.kb.ptr());
        k.arg_ptr(6, b_.vb.ptr());
        launch(k, d_.q_heads + 2 * d_.kv_heads, M);
      }
      if (ctrls_) {   // df_attn_part(seqs, q, ring_k0..S-1, ring_v0..S-1, scale, part), grid (NKV, TGT, slots)
        const uint32_t S = blocks();
        l0::Kernel& k = kernel(tp_ && S == kd::kSeqsMost   ? kd::tp_attn_seqs16_variant()
                               : tp_ && S == kd::kSeqsWide ? kd::tp_attn_seqs8_variant()
                                                           : kd::attn_seqs_part_variant(wsh(), S),
                               "df_attn_part", 16 * (d_.q_heads / d_.kv_heads));
        k.arg_ptr(0, table());
        k.arg_ptr(1, b_.q.ptr());
        for (uint32_t z = 0; z < S; ++z) {
          const DFlashBuffers::Session x = b_.session(session_of(z < ctrls_->size() ? z : 0));
          k.arg_ptr(2 + z, at(x.ring_k->ptr(), l * ring_layer));
          k.arg_ptr(2 + S + z, at(x.ring_v->ptr(), l * ring_layer));
        }
        k.arg(2 + 2 * S, scale_);
        k.arg_ptr(3 + 2 * S, b_.part.ptr());
        launch(k, d_.kv_heads, d_.window[l] / kd::kAttnPb, uint32_t(ctrls_->size()));
      } else {   // df_attn_part(ctrl, dctl, q, ring_k, ring_v, scale, part), grid (NKV, ring / PB), WG 128 (DPAS: 16 a q head)
        l0::Kernel& k = opt_.dflash_attn_dpas
                            ? kernel(kd::attn_dpas_variant(sh_, attn_ks()), "df_attn_part",
                                     16 * (d_.q_heads / d_.kv_heads) * attn_ks())
                            : kernel(kd::attn_variant(sh_, opt_.dflash_attn_heads, opt_.dflash_attn_rows), "df_attn_part", kd::kAttnWg);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, s_.dctl->ptr());
        k.arg_ptr(2, b_.q.ptr());
        k.arg_ptr(3, at(s_.ring_k->ptr(), l * ring_layer));
        k.arg_ptr(4, at(s_.ring_v->ptr(), l * ring_layer));
        k.arg(5, scale_);
        k.arg_ptr(6, b_.part.ptr());
        if (opt_.dflash_attn_dpas)
          launch(k, d_.kv_heads, d_.window[l] / kd::kAttnPb, 1);
        else
          launch(k, opt_.dflash_attn_heads ? d_.q_heads / opt_.dflash_attn_heads : d_.kv_heads,
                 d_.window[l] / kd::kAttnPb, opt_.dflash_attn_rows ? kd::kM / opt_.dflash_attn_rows : 1);
      }
      if (ctrls_) {   // df_attn_reduce(seqs, part, q, kb, vb, scale, out), grid (NH, M), WG HD
        l0::Kernel& k = kernel(kd::attn_seqs_reduce_variant(wsh()), "df_attn_reduce", d_.head_dim);
        k.arg_ptr(0, table());
        k.arg_ptr(1, b_.part.ptr());
        k.arg_ptr(2, b_.q.ptr());
        k.arg_ptr(3, b_.kb.ptr());
        k.arg_ptr(4, b_.vb.ptr());
        k.arg(5, scale_);
        k.arg_ptr(6, b_.xa.ptr());
        launch(k, d_.q_heads, M);
      } else {   // df_attn_reduce(ctrl, dctl, part, q, kb, vb, scale, out), grid (NH, M), WG HD
        l0::Kernel& k = kernel(kd::attn_variant(sh_, opt_.dflash_attn_heads, opt_.dflash_attn_rows), "df_attn_reduce", d_.head_dim);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, s_.dctl->ptr());
        k.arg_ptr(2, b_.part.ptr());
        k.arg_ptr(3, b_.q.ptr());
        k.arg_ptr(4, b_.kb.ptr());
        k.arg_ptr(5, b_.vb.ptr());
        k.arg(6, scale_);
        k.arg_ptr(7, b_.xa.ptr());
        launch(k, d_.q_heads, M);
      }
      gemv(L.o, b_.xa.ptr(), b_.gout.ptr());
      cross(L.o);   // the two cards' partial sums, whole on both
      fold(b_.gout.ptr(), attn_base);
      // MLP sub-block
      norm(b_.resid.ptr(), norms + H);
      const void* mlp_in = b_.x.ptr();
      if (d_.v2()) {
        gemv(*L.mlp_kproj, b_.x.ptr(), b_.co->ptr());
        conv(true, b_.h.ptr(), mlp_base, b_.xa.ptr());
        mlp_in = b_.xa.ptr();
      }
      gemv(L.gate_up, mlp_in, b_.gout.ptr());
      {   // df_silu_mul(gu, a), grid (ceil(I / 256), M)
        l0::Kernel& k = kernel(prep(), "df_silu_mul", kd::kWg);
        k.arg_ptr(0, b_.gout.ptr());
        k.arg_ptr(1, b_.xa.ptr());
        launch(k, (d_.inter + kd::kWg - 1) / kd::kWg, M);
      }
      gemv(L.down, b_.xa.ptr(), b_.gout.ptr());
      cross(L.down);
      fold(b_.gout.ptr(), mlp_base);
    }
    layer_ = -1;
    norm(b_.resid.ptr(), w_.final_norm->as<float>());
    if (hs_ && hs_->halves() && !ctrls_) {   // tp's vocabulary halves: x to card 1, then card 0's half beside card 1's
      step_.list.copy(hs_->x->ptr(), b_.x.ptr(), hs_->x->size());
      step_.list.barrier_signal(hs_->x_ready);
      half_head(t, 0, w_.candidate_head->mem.ptr(), b_.x.ptr(), b_.logits.ptr(), b_.tpart.ptr(), b_.candidate->ptr(),
                hs_->cand0->ptr(), hs_->unary0->ptr());
      step_.list.barrier_signal(hs_->c_ready);
      // the session's blocks go back to the host after the head's list alone (it writes the readback)
      return finish(draft_launches(d_, true) - head_launches(d_) + 2, "split draft's layers over the vocabulary halves",
                    false);
    }
    if (w_.candidate_head) {
      i4_linear(M_ - 1, H, N, w_.candidate_head->mem.ptr(), at(b_.x.ptr(), size_t(H) * 2), b_.logits.ptr(),
                w_.candidate_bits == 2 ? 3u : 1u);
      // a TP card's vocabulary half - its real rows, its ids offset by its first.
      const uint32_t used = tp_ ? (tp_->rank == 0 ? kd::kTpVocabHalf : kd::kQwen38.used - kd::kTpVocabHalf) : 0;
      {
        auto& k = kernel(tp_ ? kd::candidate_half_variant(used, w_.candidates) : kd::candidate_topk_variant(w_.candidates),
                         "df_candidate_select1", kd::kWg);
        k.arg_ptr(0, b_.logits.ptr());
        k.arg_ptr(1, b_.tpart.ptr());
        launch(k, (N + kd::kTopkChunk - 1) / kd::kTopkChunk, M_ - 1);   // row-wise: its R is the grid's
      }
      {
        auto& k = kernel(tp_ ? kd::candidate_half_variant(used, w_.candidates) : kd::candidate_topk_variant(w_.candidates),
                         "df_candidate_select2", kd::kWg);   // df_rerank does not read the order
        k.arg_ptr(0, b_.tpart.ptr());
        k.arg_ptr(1, b_.candidate->ptr());
        launch(k, M_ - 1);
      }
      if (hs_) {   // the split draft's layers: the final norm's rows and the candidates to the head's card
        step_.list.copy(hs_->x->ptr(), b_.x.ptr(), size_t(M_) * H * 2);
        step_.list.copy(hs_->candidate->ptr(), b_.candidate->ptr(), hs_->candidate->size());
        if (ctrls_) step_.list.barrier_signal(hs_->rows_ready);
        // the batched pair runs together: the sessions' blocks go back to the host after the head's list alone
        return finish(draft_launches(d_, true) - head_launches(d_), "split draft's layers", !ctrls_);
      }
      if (tp_)
        rerank(kd::rerank_half_variant(used, tp_->rank * kd::kTpVocabHalf, w_.candidates), t, b_.x.ptr(),
               b_.candidate->ptr(), b_.tpart.ptr(), b_.cand.ptr(), b_.unary.ptr());
      else
        rerank(t, b_.x.ptr(), b_.candidate->ptr(), b_.tpart.ptr(), b_.cand.ptr(), b_.unary.ptr());
    } else {
      // the target's head over rows 1..7 (the mask rows), at M 7
      {
        const loader::DeviceWeight& hw = *t.head;
        if (hw.kind == model::WeightKind::Int8) {
          i8_linear(kd::kR, H, N, hw.mem.ptr(), hw.scales->ptr(), at(b_.x.ptr(), size_t(H) * 2), b_.logits.ptr());
        } else {
          const kernels::GemvBf16Tiling tl = kernels::gemv_bf16_tiling(N);
          l0::Kernel& k = kernel(kernels::gemv_bf16_variant(kd::kR, H, N, tl), "gemv_bf16", tl.cols * tl.ksplit);
          k.arg_ptr(0, hw.mem.ptr());
          k.arg_ptr(1, at(b_.x.ptr(), size_t(H) * 2));
          k.arg_ptr(2, b_.logits.ptr());
          launch(k, N / tl.cols);
        }
      }
      const std::string tv = kd::topk_variant(N, t.vocab_used);
      {   // df_topk_stage1(logits, part), grid (chunks, R)
        l0::Kernel& k = kernel(tv, "df_topk_stage1", kd::kWg);
        k.arg_ptr(0, b_.logits.ptr());
        k.arg_ptr(1, b_.tpart.ptr());
        launch(k, (N + kd::kTopkChunk - 1) / kd::kTopkChunk, kd::kR);
      }
      {   // df_topk_stage2(part, out_mult, softcap, cand, unary), grid (R)
        l0::Kernel& k = kernel(tv, "df_topk_stage2", kd::kWg);
        k.arg_ptr(0, b_.tpart.ptr());
        k.arg(1, d_.out_mult);
        k.arg(2, d_.softcap);
        k.arg_ptr(3, b_.cand.ptr());
        k.arg_ptr(4, b_.unary.ptr());
        launch(k, kd::kR);
      }
    }
    if (tp_) {   // the selector is the tail's or the host's, but its projection for the host and for the first of two groups
      const bool projected = first_of_two() || walks_rows();
      if (projected) gemv(*w_.sel_proj, b_.x.ptr(), b_.hid->ptr());
      if (walks_rows()) pairs_out(b_.hid->ptr());
      return finish(tp_draft_launches(d_) + projected, "TP draft", true, /*drafts_back=*/false);   // the tail's or the host's
    }
    if (d_.v2()) gemv(*w_.sel_proj, b_.x.ptr(), b_.hid->ptr());
    select(ctrl);
    return finish(draft_launches(d_, bool(w_.candidate_head)), "draft");
  }

  // DSpine's draft list (tencent/Qwen3.8-27B-DSpine-b16 at kQwen38Spine, one card): the 16-row block (row 0 the anchor
  // in Control::wide_cur[0], rows 1..15 the mask row), DFlash v1's layers with causal attention over the 8192-slot
  // ring, the code bridge after every layer (ds_bridge.cl: in, the read projection, codes, the packed gate ||
  // predecessor_gate || prev, message, the feature write, out with the next layer's input norm or the final norm),
  // the candidate head over rows 1..15 (the 2-bit pass, its top C rescored on the int8 head: the head's top 16 a row),
  // the base logits (df_rerank of the 16 picks on bf16(raw x norm_w), raw the last layer's rows before its write) and
  // the serial walk (df_select's DSPINE build) into wide_cur[1..K] and the readback.
  CapturedStep spine_draft(const DFlashTarget& t, const void* ctrl, size_t ctrl_bytes) {
    M_ = kd::kSpineM;
    check_common();
    require(!hs_ && !ctrls_ && w_.bridge && w_.candidate_head && w_.candidate_bits == 2 &&
                w_.format == loader::DraftFormat::Int4G64 && t.head && t.head->kind == model::WeightKind::Int8 &&
                t.head->shape.N == (tp_ ? kd::kTpVocabHalf : d_.vocab) && t.embed && ctrl_bytes >= sizeof(Control),
            "DSpine's draft list is built for one card or a tp card's half: the int4 export with its bridge and serial "
            "tables, the 2-bit candidate head over the target's int8 head (a tp card's: its vocabulary half)");
    for (const std::string& v : tp_ ? kd::tp_spine_draft_variants(tp_->rank, w_.candidates)
                                    : kd::spine_draft_variants(w_.candidates))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
    const loader::DSpineBridgeWeights& br = *w_.bridge;
    const uint32_t M = M_, H = d_.hidden, R = d_.sel_rank, last = d_.layers - 1;
    const std::string bv = kd::bridge_variant(sh_);
    layer_ = -1;
    {   // df_embed(ctrl, embed, mask_row, in_scale, resid), grid (1, M) - the anchor from wide_cur[0]
      l0::Kernel& k = kernel(prep(), "df_embed", kd::kWg);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, t.embed->ptr());
      k.arg_ptr(2, w_.mask_row->ptr());
      k.arg(3, d_.in_scale);
      k.arg_ptr(4, b_.resid.ptr());
      launch(k, 1, M);
    }
    const size_t ring_layer = size_t(d_.window[0]) * d_.kv_n() * 2;
    for (uint32_t l = 0; l < d_.layers; ++l) {
      layer_ = int(l);
      const loader::DFlashLayerWeights& L = w_.layers[l];
      const float* norms = L.norms.as<float>();
      if (l == 0) norm(b_.resid.ptr(), norms);   // later layers' input norm is the bridge's ds_bridge_out
      gemv(L.qkv, b_.x.ptr(), b_.gout.ptr());
      {   // df_qkv_prep(ctrl, qkv, qn_kn, rope, q, kb, vb), grid (NH + 2 NKV, M), WG HD
        l0::Kernel& k = kernel(prep(), "df_qkv_prep", d_.head_dim);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, b_.gout.ptr());
        k.arg_ptr(2, at(w_.qk_norm->ptr(), loader::dflash_qk_norm_off(d_, l, 0) * 4));
        k.arg_ptr(3, b_.rope.ptr());
        k.arg_ptr(4, b_.q.ptr());
        k.arg_ptr(5, b_.kb.ptr());
        k.arg_ptr(6, b_.vb.ptr());
        launch(k, d_.q_heads + 2 * d_.kv_heads, M);
      }
      {   // df_attn_part(ctrl, dctl, q, ring_k, ring_v, scale, part), grid (NKV, ring / PB, M / 8), WG 16 G KS (DPAS);
          // one card's RB2 form: both row blocks a work-group, grid (NKV, ring / PB), WG 2 x 16 G
        const bool rb2 = kd::spine_attn_rb2(sh_);
        const uint32_t wg = 16 * (d_.q_heads / d_.kv_heads) * kd::kSpineAttnKs;
        l0::Kernel& k = rb2 ? kernel(kd::attn_dpas_rb2_variant(sh_), "df_attn_part", 2 * wg)
                            : kernel(kd::attn_dpas_variant(sh_, kd::kSpineAttnKs), "df_attn_part", wg);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, s_.dctl->ptr());
        k.arg_ptr(2, b_.q.ptr());
        k.arg_ptr(3, at(s_.ring_k->ptr(), l * ring_layer));
        k.arg_ptr(4, at(s_.ring_v->ptr(), l * ring_layer));
        k.arg(5, scale_);
        k.arg_ptr(6, b_.part.ptr());
        launch(k, d_.kv_heads, d_.window[l] / kd::kSpineAttnPb, rb2 ? 1u : M / 8);
      }
      {   // df_attn_reduce(ctrl, dctl, part, q, kb, vb, scale, out), grid (NH, M), WG HD
        l0::Kernel& k = kernel(kd::attn_dpas_reduce_variant(sh_), "df_attn_reduce", d_.head_dim);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, s_.dctl->ptr());
        k.arg_ptr(2, b_.part.ptr());
        k.arg_ptr(3, b_.q.ptr());
        k.arg_ptr(4, b_.kb.ptr());
        k.arg_ptr(5, b_.vb.ptr());
        k.arg(6, scale_);
        k.arg_ptr(7, b_.xa.ptr());
        launch(k, d_.q_heads, M);
      }
      gemv(L.o, b_.xa.ptr(), b_.gout.ptr());
      cross(L.o);   // a tp card's: the two cards' partial sums, whole on both
      fold(b_.gout.ptr(), nullptr);
      norm(b_.resid.ptr(), norms + H);
      gemv(L.gate_up, b_.x.ptr(), b_.gout.ptr());
      {   // df_silu_mul(gu, a), grid (ceil(I / 256), M)
        l0::Kernel& k = kernel(prep(), "df_silu_mul", kd::kWg);
        k.arg_ptr(0, b_.gout.ptr());
        k.arg_ptr(1, b_.xa.ptr());
        launch(k, (d_.inter + kd::kWg - 1) / kd::kWg, M);
      }
      gemv(L.down, b_.xa.ptr(), b_.gout.ptr());
      cross(L.down);
      fold(b_.gout.ptr(), nullptr);
      // the bridge write after the layer: resid's rows are its raw rows
      {   // ds_bridge_in(resid, xn, rms), grid (1, M)
        l0::Kernel& k = kernel(bv, "ds_bridge_in", kd::kWg);
        k.arg_ptr(0, b_.resid.ptr());
        k.arg_ptr(1, b_.x.ptr());
        k.arg_ptr(2, b_.ds_rms->ptr());
        launch(k, 1, M);
      }
      if (l == last) {   // ds_base(resid, norm_w, xb), grid (ceil(H / 256), M): the base logits' rows
        l0::Kernel& k = kernel(bv, "ds_base", kd::kWg);
        k.arg_ptr(0, b_.resid.ptr());
        k.arg_ptr(1, w_.final_norm->ptr());
        k.arg_ptr(2, b_.ds_raw->ptr());
        launch(k, (H + kd::kWg - 1) / kd::kWg, M);
      }
      gemv(br.read[l], b_.x.ptr(), b_.gout.ptr());
      {   // ds_codes(proj, codes), grid (1, M)
        l0::Kernel& k = kernel(bv, "ds_codes", kd::kWg);
        k.arg_ptr(0, b_.gout.ptr());
        k.arg_ptr(1, b_.xa.ptr());
        launch(k, 1, M);
      }
      gemv(*br.packed, b_.xa.ptr(), b_.ds_packed->ptr());
      {   // ds_message(ctrl, packed, tsv, bias, msg), grid (ceil(RANK / 256), M)
        l0::Kernel& k = kernel(bv, "ds_message", kd::kWg);
        k.arg_ptr(0, ctrl);
        k.arg_ptr(1, b_.ds_packed->ptr());
        k.arg_ptr(2, br.tsv->ptr());
        k.arg_ptr(3, br.bias->ptr());
        k.arg_ptr(4, b_.xa.ptr());
        launch(k, (R + kd::kWg - 1) / kd::kWg, M);
      }
      gemv(br.write[l], b_.xa.ptr(), b_.gout.ptr());
      {   // ds_bridge_out(resid, delta, rms, w, h, x), grid (1, M) - w the next layer's input norm or the final norm
        l0::Kernel& k = kernel(bv, "ds_bridge_out", kd::kWg);
        k.arg_ptr(0, b_.resid.ptr());
        k.arg_ptr(1, b_.gout.ptr());
        k.arg_ptr(2, b_.ds_rms->ptr());
        k.arg_ptr(3, l == last ? w_.final_norm->ptr() : w_.layers[l + 1].norms.ptr());
        k.arg_ptr(4, b_.h.ptr());
        k.arg_ptr(5, b_.x.ptr());
        launch(k, 1, M);
      }
    }
    layer_ = -1;
    // the head's top 16 a row over rows 1..15: the 2-bit pass, its top C, their exact int8 rescore (a tp card's: over its
    // vocabulary half, its ids global - the host merges both halves' 16 with their base logits before the tail)
    const uint32_t N = t.head->shape.N;
    const uint32_t used = tp_ ? (tp_->rank == 0 ? kd::kTpVocabHalf : kd::kQwen38.used - kd::kTpVocabHalf) : 0;
    const uint32_t first = tp_ ? tp_->rank * kd::kTpVocabHalf : 0;
    const std::string cv = tp_ ? kd::candidate_half_variant(used, w_.candidates) : kd::candidate_topk_variant(w_.candidates);
    i4_linear(M - 1, H, N, w_.candidate_head->mem.ptr(), at(b_.x.ptr(), size_t(H) * 2), b_.logits.ptr(), 3);
    {
      auto& k = kernel(cv, "df_candidate_select1", kd::kWg);
      k.arg_ptr(0, b_.logits.ptr());
      k.arg_ptr(1, b_.tpart.ptr());
      launch(k, (N + kd::kTopkChunk - 1) / kd::kTopkChunk, M - 1);
    }
    {
      auto& k = kernel(cv, "df_candidate_select2", kd::kWg);
      k.arg_ptr(0, b_.tpart.ptr());
      k.arg_ptr(1, b_.candidate->ptr());
      launch(k, M - 1);
    }
    if (tp_)
      rerank(kd::rerank_half_variant(used, first, w_.candidates), t, b_.x.ptr(), b_.candidate->ptr(), b_.tpart.ptr(),
             b_.cand.ptr(), b_.unary.ptr());
    else
      rerank(t, b_.x.ptr(), b_.candidate->ptr(), b_.tpart.ptr(), b_.cand.ptr(), b_.unary.ptr());
    {   // df_rerank(head, scales, raw rows 1.., cand, base), grid (16 / kRerankCands, R): the walk's base logits
      auto& k = kernel(tp_ ? kd::rerank_half_variant(used, first, kd::kTopK) : kd::rerank_variant(kd::kTopK, H),
                       "df_rerank", kd::kRerankCands * 16);
      k.arg_ptr(0, t.head->mem.ptr());
      k.arg_ptr(1, t.head->scales->ptr());
      k.arg_ptr(2, at(b_.ds_raw->ptr(), size_t(H) * 2));
      k.arg_ptr(3, b_.cand.ptr());
      k.arg_ptr(4, b_.ds_base->ptr());
      launch(k, kd::kTopK / kd::kRerankCands, M - 1);
    }
    if (tp_) return finish(tp_draft_launches(d_), "TP DSpine draft");   // the walk is the tail's
    spine_walk(ctrl);
    return finish(draft_launches(d_, true), "DSpine draft");
  }

  // DSpine's serial walk over the 16 picks a row and their base logits (a tp card's: both halves' merged): df_select's
  // DSPINE build into wide_cur[1..K] and the readback, then ds_table - a tree's pairwise table.
  void spine_walk(const void* ctrl) {
    const loader::DSpineBridgeWeights& br = *w_.bridge;
    {   // df_select(ctrl, dctl, cand, base, packed, rms, tsv, tg, bias, out), grid (1), WG 256
      l0::Kernel& k = kernel(kd::select_dspine_variant(sh_), "df_select", kd::kWg);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, s_.dctl->ptr());
      k.arg_ptr(2, b_.cand.ptr());
      k.arg_ptr(3, b_.ds_base->ptr());
      k.arg_ptr(4, b_.ds_packed->ptr());
      k.arg_ptr(5, b_.ds_rms->ptr());
      k.arg_ptr(6, br.tsv->ptr());
      k.arg_ptr(7, br.tg->ptr());
      k.arg_ptr(8, br.bias->ptr());
      k.arg_ptr(9, s_.out->ptr());
      launch(k, 1);
    }
    {   // ds_table(ctrl, cand, base, packed, rms, tsv, tg, bias, out), grid (15 rows, 16 senders), WG 256: a tree's table
      l0::Kernel& k = kernel(kd::select_dspine_variant(sh_), "ds_table", kd::kWg);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, b_.cand.ptr());
      k.arg_ptr(2, b_.ds_base->ptr());
      k.arg_ptr(3, b_.ds_packed->ptr());
      k.arg_ptr(4, b_.ds_rms->ptr());
      k.arg_ptr(5, br.tsv->ptr());
      k.arg_ptr(6, br.tg->ptr());
      k.arg_ptr(7, br.bias->ptr());
      k.arg_ptr(8, s_.out->ptr());
      launch(k, M_ - 1, kd::kTopK);
    }
  }

  // the candidates rescored exactly against the int8 head (the whole head's form; `x` the final norm's rows, `score`
  // the select's spent parts)
  void rerank(const DFlashTarget& t, const void* x, const void* candidate, const void* score, const void* cand,
              const void* unary) {
    rerank(kd::rerank_variant(w_.candidates, d_.hidden), t, x, candidate, score, cand, unary);
  }
  // card r's vocabulary half of the split head (DFlashHeadSide::halves): the 2-bit pass over its rows `rows` (x's
  // draft rows 1..), its 64 candidates a row and their rescore on its int8 half - its top 16 a row, ids global, into
  // cand / unary
  void half_head(const DFlashTarget& t, uint32_t r, const void* rows, const void* x, const void* logits,
                 const void* tpart, const void* candidate, const void* cand, const void* unary) {
    constexpr uint32_t N = kd::kTpVocabHalf;
    const uint32_t H = d_.hidden, used = r == 0 ? N : t.vocab_used - N;
    const std::string cv = kd::candidate_half_variant(used, w_.candidates),
                      rv = kd::rerank_half_variant(used, r * N, w_.candidates, H);
    for (const std::string& v : {cv, rv, kd::rerank_merge_variant()})
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
    require(w_.candidate_head && w_.candidate_bits == 2 && hs_->heads[r]->kind == model::WeightKind::Int8 &&
                hs_->heads[r]->shape.N == N && hs_->heads[r]->shape.K == H,
            "the split head's halves are the 2-bit candidate pass over a card's int8 vocabulary half");
    i4_linear(M_ - 1, H, N, rows, at(x, size_t(H) * 2), logits, 3);
    {
      auto& k = kernel(cv, "df_candidate_select1", kd::kWg);
      k.arg_ptr(0, logits);
      k.arg_ptr(1, tpart);
      launch(k, (N + kd::kTopkChunk - 1) / kd::kTopkChunk, M_ - 1);
    }
    {
      auto& k = kernel(cv, "df_candidate_select2", kd::kWg);
      k.arg_ptr(0, tpart);
      k.arg_ptr(1, candidate);
      launch(k, M_ - 1);
    }
    DFlashTarget th = t;
    th.head = hs_->heads[r];
    rerank(rv, th, x, candidate, tpart, cand, unary);
  }
  // build `v`'s df_rerank(head, scales, x rows 1.., candidate, score), grid (C / kRerankCands, R), then
  // df_rerank_top(candidate, score, out_mult, softcap, cand, unary), grid (R)
  void rerank(const std::string& v, const DFlashTarget& t, const void* x, const void* candidate, const void* score,
              const void* cand, const void* unary) {
    {
      auto& k = kernel(v, "df_rerank", kd::kRerankCands * 16);
      k.arg_ptr(0, t.head->mem.ptr());
      k.arg_ptr(1, t.head->scales->ptr());
      k.arg_ptr(2, at(x, size_t(d_.hidden) * 2));
      k.arg_ptr(3, candidate);
      k.arg_ptr(4, score);
      launch(k, w_.candidates / kd::kRerankCands, M_ - 1);
    }
    auto& k = kernel(v, "df_rerank_top", w_.candidates);
    k.arg_ptr(0, candidate);
    k.arg_ptr(1, score);
    k.arg(2, d_.out_mult);
    k.arg(3, d_.softcap);
    k.arg_ptr(4, cand);
    k.arg_ptr(5, unary);
    launch(k, M_ - 1);
  }

  // a TP half whose draft list brings the host the projection too: the host walks the rows (walk_rows)
  bool walks_rows() const { return b_.cand_host && b_.pairs.on(); }
  // the walk's projection to the host (PairHost), the second group's rows to its second image
  void pairs_out(const void* hid) {
    if (!b_.pairs.on() || hs_) return;
    step_.list.copy(b_.pairs.image(ctrls_ && image_ != 0), hid, size_t(M_) * d_.sel_rank * 4 * b_.hid_slices());
  }
  // df_select(ctrl, dctl, cand, unary, hid, pred, succ, out), grid (1), WG 256
  void select(const void* ctrl) {
    select(ctrl, b_.cand.ptr(), b_.unary.ptr(), d_.v2() ? b_.hid->ptr() : b_.unary.ptr());
  }
  void select(const void* ctrl, const void* cand, const void* unary, const void* hid) {
    if (ctrls_) {   // df_select(seqs, ctrl0..S-1, cand, unary, hid, pred, succ, out0..S-1), grid (slots)
      const uint32_t S = blocks();
      l0::Kernel& k = kernel(kd::select_seqs_variant(M_, fold(), S), "df_select", kd::kWg);
      k.arg_ptr(0, (hs_ && hs_->seqs ? hs_->seqs : b_.seqs.get())->ptr());   // the split head: its card's copy
      for (uint32_t z = 0; z < S; ++z) {
        k.arg_ptr(1 + z, (*ctrls_)[z < ctrls_->size() ? z : 0]);
        k.arg_ptr(6 + S + z, b_.session(session_of(z < ctrls_->size() ? z : 0)).out->ptr());
      }
      k.arg_ptr(1 + S, cand);
      k.arg_ptr(2 + S, unary);
      k.arg_ptr(3 + S, hid);
      k.arg_ptr(4 + S, w_.pred->ptr());
      k.arg_ptr(5 + S, w_.succ->ptr());
      launch(k, uint32_t(ctrls_->size()));
      if (!walks_rows()) pairs_out(hid);
      return;
    }
    {
      l0::Kernel& k = kernel(kd::select_variant(d_.v2(), sh_, fold()), "df_select", kd::kWg);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, s_.dctl->ptr());
      k.arg_ptr(2, cand);
      k.arg_ptr(3, unary);
      // v1's build reads none of the selector's buffers: any valid pointer
      k.arg_ptr(4, hid);
      k.arg_ptr(5, d_.v2() ? w_.pred->ptr() : unary);
      k.arg_ptr(6, d_.v2() ? w_.succ->ptr() : unary);
      k.arg_ptr(7, s_.out->ptr());
      launch(k, 1);
      if (!walks_rows()) pairs_out(hid);
    }
  }

  // the rows projection - project()'s walk over the row lists' taps, the store in its SEQS form (each
  // committed row into its own slot's ring at its position): over every session, past kSeqs the store's eight-ring
  // build (a row's arithmetic the four-ring one's), its table at DFlashBuffers::proj_seqs. Past kSeqsWide sessions (a
  // tp card's 64-row list) two halves: `half` h binds sessions 8 h .. and reads the row taps from row kSeqsRows h, its
  // table the second of proj_seqs' two.
  // Over a set of sessions (over()) past kSeqsWide of them: the row taps from row 0, the table the image's of the two.
  CapturedStep project_rows(uint32_t slots, uint32_t rows, uint32_t half) {
    const uint32_t all = uint32_t(b_.sessions.size()) + 1;
    const bool set = !of_.empty();
    require(b_.rows_taps && half <= 1 && slots >= 1 && slots <= kd::kSeqsWide &&
                (set                    ? all > kd::kSeqsWide && half == image_ && group_fits(slots)
                 : all <= kd::kSeqsWide ? half == 0 && slots >= 2 && slots == all
                                        : slots == (half ? all - kd::kSeqsWide : kd::kSeqsWide)),
            "the rows projection is built beside 2..8 slots, every session, or past 8 in two halves of up to 8 or over "
            "a set of up to 8");
    require(rows == kd::kM || (rows == kd::kSeqsRows && b_.draft_rows >= rows && int4()),
            "the rows projection at " + std::to_string(rows) + " rows: kM, or kSeqsRows for the int4 drafter");
    require(seqs_table_words(rows, proj_blocks(slots)) * 4 <= b_.proj_seqs->size() / (all > kd::kSeqsWide ? 2 : 1),
            "the rows projection's table is past DFlashBuffers::proj_seqs");
    rows_ = slots;
    z0_ = half * kd::kSeqsWide;
    proj_at_ = half * (b_.proj_seqs->size() / 2);
    proj_bytes_ = seqs_table_words(rows, proj_blocks(slots)) * 4;
    proj_table_ = static_cast<uint8_t*>(b_.proj_seqs->ptr()) + proj_at_;
    rows_taps_ = static_cast<uint8_t*>(b_.rows_taps->ptr()) +
                 (set ? 0 : size_t(half) * kd::kSeqsRows * (b_.sz.taps / kTapRows));
    M_ = rows;
    return project();
  }
  CapturedStep project() {
    if (d_.dspine()) M_ = kd::kSpineM;
    check_common();
    const unsigned fmt = w_.format == loader::DraftFormat::Int4G64 ? 2u : w_.format == loader::DraftFormat::Int8 ? 1u : 0u;
    for (const std::string& v : {prep(), kd::linear_variant(fmt, M_, d_.fc_k(w_.target_hidden), d_.hidden, lkind()),
                                 kd::linear_variant(fmt, M_, d_.hidden, 2 * d_.kv_n(), lkind())})
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_DFLASH=ON");
    layer_ = -1;
    gemv(*w_.fc, rows_ ? rows_taps_ : s_.taps->ptr(), b_.gout.ptr());
    {   // df_norm(src, w, h, x) with hidden_norm
      l0::Kernel& k = kernel(prep(), fold() ? "df_norm_fc" : "df_norm", kd::kWg);
      k.arg_ptr(0, b_.gout.ptr());
      k.arg_ptr(1, w_.hidden_norm->ptr());
      k.arg_ptr(2, b_.h.ptr());
      k.arg_ptr(3, b_.x.ptr());
      launch(k, 1, M_);
    }
    // per layer the k||v rows [q_n, qkv_n) of q||k||v: n-tile-major layouts, so they are the weight from row q_n on
    for (uint32_t l = 0; l < d_.layers; ++l) {
      layer_ = int(l);
      const loader::DeviceWeight& qkv = w_.layers[l].qkv;
      const size_t K = d_.hidden, rows = d_.q_n(), n = 2 * d_.kv_n();
      const unsigned S = w_.format == loader::DraftFormat::Int4G64 ? kd::int4_slices(uint32_t(K), uint32_t(n)) : 1;
      void* out = const_cast<uint8_t*>(at(b_.kv.ptr(), size_t(l) * S * M_ * n * 4));
      if (qkv.kind == model::WeightKind::Int4) {
        i4_linear(M_, uint32_t(K), uint32_t(n),
                  at(qkv.mem.ptr(), loader::dflash_linear_bytes(uint32_t(K), uint32_t(rows), w_.format)), b_.x.ptr(), out);
      } else if (qkv.kind == model::WeightKind::Int8) {
        // the int8 tiles are [N/16][K/16][16][16]: row q_n (a multiple of 16) starts tile q_n / 16
        i8_linear(kd::kM, uint32_t(K), uint32_t(n), at(qkv.mem.ptr(), rows * K), at(qkv.scales->ptr(), rows * 4),
                  b_.x.ptr(), out);
      } else {
        const kernels::GemvBf16Tiling tl = kernels::gemv_bf16_tiling(uint32_t(n));
        l0::Kernel& k = kernel(kernels::gemv_bf16_variant(kd::kM, uint32_t(K), uint32_t(n), tl), "gemv_bf16",
                               tl.cols * tl.ksplit);
        k.arg_ptr(0, at(qkv.mem.ptr(), rows * K * 2));
        k.arg_ptr(1, b_.x.ptr());
        k.arg_ptr(2, out);
        launch(k, uint32_t(n) / tl.cols);
      }
    }
    layer_ = -1;
    if (rows_) {   // df_ctx_store(proj_seqs, kv, qk_norm, rope, ring_k0..S-1, ring_v0..S-1), S 4 or 8
      const uint32_t S = proj_blocks(rows_);
      const bool other = &sh_ == &kd::kQwen4Moe || &sh_ == &kd::kFlashNext;
      l0::Kernel& k = kernel(S == kd::kSeqs ? prep_seqs()
                                            : kd::prep_seqs_wide_variant(M_, fold(), other || &sh_ == &kd::kQwen38Tp
                                                                                         ? sh_.NH : 0,
                                                                         other ? sh_.H : 0),
                             "df_ctx_store", d_.head_dim);
      k.arg_ptr(0, proj_table_);
      k.arg_ptr(1, b_.kv.ptr());
      k.arg_ptr(2, w_.qk_norm->ptr());
      k.arg_ptr(3, b_.rope.ptr());
      for (uint32_t z = 0; z < S; ++z) {
        const DFlashBuffers::Session x = b_.session(session_of(z < rows_ ? z : 0));
        k.arg_ptr(4 + z, x.ring_k->ptr());
        k.arg_ptr(4 + S + z, x.ring_v->ptr());
      }
      launch(k, d_.layers * 2 * d_.kv_heads, M_);
    } else {   // df_ctx_store(dctl, kv, qk_norm, rope, ring_k, ring_v), grid (L x 2 NKV, M), WG HD
      l0::Kernel& k = kernel(kd::prep_variant(sh_, fold()), "df_ctx_store", d_.head_dim);
      k.arg_ptr(0, s_.dctl->ptr());
      k.arg_ptr(1, b_.kv.ptr());
      k.arg_ptr(2, w_.qk_norm->ptr());
      k.arg_ptr(3, b_.rope.ptr());
      k.arg_ptr(4, s_.ring_k->ptr());
      k.arg_ptr(5, s_.ring_v->ptr());
      launch(k, d_.layers * 2 * d_.kv_heads, M_);
    }
    return finish(project_launches(d_), "projection");
  }

 private:
  // The kernels' shapes are z-lab/Qwen3.8-27B-DFlash2's beside Qwen3.8 (kernels::dflash::kQwen38),
  // incoai/Qwen3.8-Flash-Next-DFlash2's beside Flash-Next (kFlashNext) or RadixArk/Qwen4-35B-A3B-Dflash2's beside
  // Qwen4-35B-A3B (kQwen4Moe, causal inside the block); another drafter's config is refused here by
  // name before a command is appended.
  void check_common() {
    const kd::Shape& s = sh_;
    require(d_.hidden == s.H && d_.inter == s.I && d_.q_heads == s.NH && d_.kv_heads == s.NKV && d_.head_dim == s.HD &&
                d_.layers == 5 && d_.taps.size() == 5 && w_.target_hidden == s.H,
            "the drafter's shapes are not z-lab/Qwen3.8-27B-DFlash2's, incoai/Qwen3.8-Flash-Next-DFlash2's or "
            "RadixArk/Qwen4-35B-A3B-Dflash2's (the kernels bake them)");
    require(d_.block == s.M, "the drafter's block is " + std::to_string(d_.block) + " rows; the lists are " +
                                 std::to_string(s.M));
    require(d_.dspine() == (s.M == kd::kSpineM), "a 16-row block is DSpine's (kernels::dflash::kQwen38Spine)");
    for (uint32_t l = 0; l < d_.layers; ++l) {
      require(d_.window[l] == s.win, "layer " + std::to_string(l) + " is not a " + std::to_string(s.win) +
                                     "-window sliding layer (a full layer needs every position's context - its "
                                     "stage, not this list)");
      require(d_.causal[l] == s.causal, "layer " + std::to_string(l) + (d_.causal[l] ? " is" : " is not") +
                                            " causal: the lists' attention is built " +
                                            (s.causal ? "causal" : "non-causal") + " inside the block at these shapes");
    }
    require(d_.eps == 1e-6f, "rms_norm_eps is not 1e-6 (df_prep bakes it)");
    if (d_.v2())
      require(d_.conv_group == s.group && d_.conv_taps == s.ctaps && d_.sel_rank == s.rank &&
                  d_.sel_top_k == kd::kTopK && d_.vocab == s.vocab,
              "the convolutions / selector are not the published drafter's (group 16, 2 taps, rank 256, top 16)");
    if (d_.dspine())
      require(d_.code_size == 1024 && d_.sel_rank == s.rank && d_.sel_top_k == kd::kTopK && d_.vocab == s.vocab,
              "the code bridge is not tencent/Qwen3.8-27B-DSpine-b16's (code 1024, rank 512, top 16)");
    require(b_.desc.layers == d_.layers && b_.target_hidden == w_.target_hidden && b_.ring_k.size() == b_.sz.ring_k,
            "the buffers were sized for another drafter");
    require(b_.max_len >= 1, "the buffers' max_len is 0");
  }

  // after a row-parallel linear of a TP card's half - tp_send (its gout slices summed into the link's
  // `own` and pushed into the peer's landing buffer) and tp_sum (the wait, then card 0's part + card 1's in fp32 into
  // gout's slice 0, zeros in the rest): both cards then fold the same whole output. Nothing on one card. Past the
  // block's 8 rows (DSpine's 16, the batched draft's 32: the 32-row landing) tp_send's work-group g sends its chunk for
  // every row under one flag (tp.cl TP_CHUNK_FLAG), grid (FOLD_G, 1).
  void cross(const loader::DeviceWeight& w) {
    if (!tp_) return;
    const uint32_t s = w.kind == model::WeightKind::Int4 ? w.shape.S : 1u;
    const std::string v = kd::tp_sum_variant(s, tp_->rank, M_);
    {   // tp_send(partials, peer_land, ctr, own), grid (FOLD_G, M)
      l0::Kernel& k = kernel(v, "tp_send", kd::kWg);
      k.arg_ptr(0, b_.gout.ptr());
      k.arg_ptr(1, tp_->peer_land);
      k.arg_ptr(2, tp_->send_ctr);
      k.arg_ptr(3, tp_->own);
      launch(k, DecodeBuffers::kNormGroups, M_ > kd::kM ? 1u : M_);
    }
    {   // tp_sum(mine, land, out, ctr, state, spin_limit), grid (FOLD_G, M)
      l0::Kernel& k = kernel(v, "tp_sum", kd::kWg);
      k.arg_ptr(0, tp_->own);
      k.arg_ptr(1, tp_->land);
      k.arg_ptr(2, b_.gout.ptr());
      k.arg_ptr(3, tp_->fold_ctr);
      k.arg_ptr(4, tp_->state);
      k.arg(5, tp::spin_rounds(tp::flag_wait(M_), tp_->spin_limit));
      launch(k, DecodeBuffers::kNormGroups, M_);
    }
  }

  void norm(const void* src, const float* w) {   // df_norm(src, w, h, x), grid (1, M)
    l0::Kernel& k = kernel(prep(), "df_norm", kd::kWg);
    k.arg_ptr(0, src);
    k.arg_ptr(1, w);
    k.arg_ptr(2, b_.h.ptr());
    k.arg_ptr(3, b_.x.ptr());
    launch(k, 1, M_);
  }
  // df_conv_prep(src, co, base, out) (prepare: out bf16) - only the prepare side goes through here.
  void conv(bool prep, const void* src, const void* base, const void* out) {
    l0::Kernel& k = kernel(seqs_prep(), prep ? "df_conv_prep" : "df_conv_add", kd::kWg);
    const uint32_t a = ctrls_ ? 1 : 0;   // the SEQS form takes the row table first
    if (ctrls_) k.arg_ptr(0, table());
    k.arg_ptr(a + 0, src);
    k.arg_ptr(a + 1, b_.co->ptr());
    k.arg_ptr(a + 2, base);
    k.arg_ptr(a + 3, out);
    launch(k, (d_.hidden + kd::kWg - 1) / kd::kWg, M_);
  }
  // The sub-block's output into the residual: df_conv_add with the finish side (v2) or df_add (v1).
  void fold(const void* src, const void* base) {
    if (d_.v2()) {
      conv(false, src, base, b_.resid.ptr());
      return;
    }
    l0::Kernel& k = kernel(kd::prep_variant(sh_, fold()), "df_add", kd::kWg);
    k.arg_ptr(0, src);
    k.arg_ptr(1, b_.resid.ptr());
    launch(k, (d_.hidden + kd::kWg - 1) / kd::kWg, M_);
  }
  bool int4() const { return w_.format == loader::DraftFormat::Int4G64; }
  // the int4 linears' split-K slices folded by their consumers (kernels::dflash::int4_folds: not at Flash-Next's shapes)
  bool fold() const { return int4() && kd::int4_folds(sh_); }
  // a TP card's half: KS 4 (its one build); Qwen4-35B-A3B's drafter: its one build's (kQwen4MoeAttnKs)
  uint32_t attn_ks() const {
    return tp_ ? 4u : &sh_ == &kd::kQwen4Moe ? kd::kQwen4MoeAttnKs : opt_.dflash_attn_ks;
  }
  // The block-aware prep kernels' binary: the SEQS form in the batched draft.
  // A TP card's half: its heads' build (kernels::dflash::prep_seqs_variant's `heads`).
  std::string seqs_prep() const { return ctrls_ ? prep_seqs() : kd::prep_variant(sh_, fold()); }
  // the SEQS prep at the list's rows: a TP card's half by its heads, kQwen4Moe's and kFlashNext's drafters by their heads
  // and hidden; its FOLD build only where the int4 rows write several slices (fold(): Qwen3.8's, not the one-slice int4
  // rows) (a TP card's half also where no crossing is bound: its rows projection)
  std::string prep_seqs() const {
    const bool other = &sh_ == &kd::kQwen4Moe || &sh_ == &kd::kFlashNext;
    return kd::prep_seqs_variant(M_, fold(), tp_ || other || &sh_ == &kd::kQwen38Tp ? sh_.NH : 0, other ? sh_.H : 0);
  }
  // The row-wise prep kernels' binary: the block's, or the wide list's SEQS build - FOLD's strides
  // are its M.
  std::string prep() const {
    return M_ == sh_.M ? kd::prep_variant(sh_, fold()) : prep_seqs();
  }
  kd::Shape wsh() const {   // the attention's shape at the list's rows
    kd::Shape w = sh_;
    w.M = M_;
    return w;
  }
  // The int8 linears' kernel (runtime/gemv_kind.h): the lists are M >= 2, so SmallM unless a test forces gemv.
  kernels::LinearKind lkind() const { return linear_kind(kd::kM, opt_); }
  kernels::LinearKind hkind() const {
    CaptureOptions head = opt_;
    if (head.force_dflash_head != LinearForce::Auto) head.force_linear = head.force_dflash_head;
    return linear_kind(kd::kR, head);
  }
  // An int8 linear at M rows: gemm_sm_i8w(w, scales, x, out) at the shape's kSmallMTuning row - the
  // in-work-group split-K, grid N / 32, WG 256 - or, forced, gemv_i8w(w, scales, x, out), grid N / 64, WG 64. The same
  // arguments, the same [M][N] fp32 output, scaled.
  void i8_linear(uint32_t M, uint32_t K, uint32_t N, const void* w, const void* scales, const void* x, const void* out) {
    const auto kind = M == M_ - 1 ? hkind() : lkind();
    const kernels::SmallMTuning* t =
        kind == kernels::LinearKind::SmallM ? kernels::small_m_tuning(K, N, 1, 2) : nullptr;
    require(kind == kernels::LinearKind::Gemv || t, "no gemm_sm_i8w row for the int8 linear " + std::to_string(K) +
                                                           " x " + std::to_string(N) + " (kernels::kSmallMTuning)");
    l0::Kernel& k = t ? kernel(kernels::gemm_sm_variant(M, *t), kernels::gemm_sm_entry(*t), kernels::gemm_sm_wg_size(*t))
                      : kernel(kernels::gemv_i8w_variant(M, K, N), "gemv_i8w", kernels::kGemvI8wCols);
    k.arg_ptr(0, w);
    k.arg_ptr(1, scales);
    k.arg_ptr(2, x);
    k.arg_ptr(3, out);
    if (t)
      launch(k, N / kernels::gemm_sm_cols(*t), kernels::gemm_sm_grid_y(*t));
    else
      launch(k, N / kernels::kGemvI8wCols);
  }
  // Int4 g64 layout 1, grid split-K, at the block's M rows; scales travel inside the weight tiles.
  // layout 3: 2-bit candidate head (gemm_sm only, one slice).
  void i4_linear(uint32_t M, uint32_t K, uint32_t N, const void* w, const void* x, const void* out, unsigned layout = 1) {
    const unsigned S = layout == 3 ? 1 : kd::int4_slices(K, N);
    const auto kind = M == M_ - 1 ? hkind() : lkind();
    const kernels::SmallMTuning* t =
        kind == kernels::LinearKind::SmallM || layout == 3 ? kernels::small_m_tuning(K, N, S, layout) : nullptr;
    require(kind == kernels::LinearKind::Gemv || t, "no gemm_sm row for the int4 linear " + std::to_string(K) +
                                                       " x " + std::to_string(N) + " (kernels::kSmallMTuning)");
    // the 2-bit head past 8 rows: its rows' sums for every column first (the binary's gemm_sm_rowsum), the table in
    // the scales argument (layout 3 reads its scales from the tiles)
    const bool rowsum = t && kernels::gemm_sm_rowsum(M, *t);
    if (rowsum) {
      require(b_.rowsum && b_.rowsum->size() >= size_t(K / 64) * ((M + 7) / 8 * 8) * 4,
              "the 2-bit head's row sums table is not sized for " + std::to_string(M) + " rows of hidden " +
                  std::to_string(K) + " (DFlashSizes::rowsum)");
      l0::Kernel& r = kernel(kernels::gemm_sm_variant(M, *t), "gemm_sm_rowsum", 16);
      r.arg_ptr(0, x);
      r.arg_ptr(1, b_.rowsum->ptr());
      launch(r, K / 64, (M + 7) / 8);
      ++rowsum_launches_;
    }
    // gemm_sm_wide's entry and work-group where the row binds it at M
    l0::Kernel& k = t ? kernel(kernels::gemm_sm_variant(M, *t), kernels::gemm_sm_entry(M, *t), kernels::gemm_sm_wg_size(M, *t))
                      : kernel(kernels::gemv_variant(M, K, N, S, 1), "gemv", 64);
    k.arg_ptr(0, w);
    k.arg_ptr(1, rowsum ? b_.rowsum->ptr() : w);
    k.arg_ptr(2, x);
    k.arg_ptr(3, out);
    if (t)
      launch(k, N / kernels::gemm_sm_cols(M, *t), kernels::gemm_sm_grid_y(*t));
    else
      launch(k, N / 64, S);
  }
  // A drafter linear at the block's M rows: a quantised linear above or gemv_bf16(w, x, out).
  void gemv(const loader::DeviceWeight& w, const void* x, const void* out) {
    const model::GemvShape& s = w.shape;
    if (w.kind == model::WeightKind::Int4) {
      i4_linear(M_, s.K, s.N, w.mem.ptr(), x, out);
    } else if (w.kind == model::WeightKind::Int8) {
      i8_linear(M_, s.K, s.N, w.mem.ptr(), w.scales->ptr(), x, out);
    } else {
      require(w.kind == model::WeightKind::Bf16, "a drafter linear is not int4, int8 or bf16");
      const kernels::GemvBf16Tiling tl = kernels::gemv_bf16_tiling(s.N);
      // DSpine's bridge at its 16 rows: row groups on grid dimension 0 where they are faster (spine_bridge_rows)
      const uint32_t rows = d_.dspine() && M_ == kd::kSpineM ? kd::spine_bridge_rows(s.K, s.N) : M_;
      l0::Kernel& k = kernel(rows < M_ ? kd::spine_bridge_variant(s.K, s.N) : kernels::gemv_bf16_variant(M_, s.K, s.N, tl),
                             "gemv_bf16", tl.cols * tl.ksplit);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, x);
      k.arg_ptr(2, out);
      if (rows < M_)
        launch(k, M_ / rows, s.N / tl.cols);
      else
        launch(k, s.N / tl.cols);
    }
  }

  l0::Kernel& kernel(const std::string& variant, const char* entry, uint32_t wg) {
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
  // the host's control blocks and the batched lists' row table in, before the list's first launch
  void copy_in() {
    if (std::exchange(copied_in_, true)) return;
    for (const DFlashBuffers::Session& x : list_sessions())
      if (x.dctl_host) step_.list.copy(x.dctl->ptr(), x.dctl_host->ptr(), x.dctl->size());
    if (proj_table_)
      step_.list.copy(proj_table_, static_cast<const uint8_t*>(b_.proj_seqs_host->ptr()) + proj_at_, proj_bytes_);
    if (ctrls_ && head_list_ && hs_->seqs)
      step_.list.copy(hs_->seqs->ptr(), hs_->seqs_host->ptr(), hs_->seqs->size());
    else if (ctrls_)
      step_.list.copy(table(), (hs_ && hs_->layers_seqs ? *hs_->layers_seqs_host
                                : second_of_two()       ? *b_.seqs_host1
                                                        : *b_.seqs_host).ptr(), b_.seqs->size());
  }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    require(!pending_entry_.empty(), "launch() without a preceding kernel()");
    copy_in();
    l0::Event* event = nullptr;
    if (opt_.profile) {
      require(step_.kernel_count < opt_.profile->pool.capacity(), "the profile event pool is full");
      opt_.profile->events.emplace_back(opt_.profile->pool, uint32_t(step_.kernel_count));
      event = &opt_.profile->events.back();
    }
    step_.list.launch(k, gx, gy, gz, event);
    step_.labels.push_back((layer_ < 0 ? std::string("--") : "D" + std::to_string(layer_)) + " " + pending_entry_ +
                           " " + pending_variant_);
    pending_entry_.clear();
    ++step_.kernel_count;
  }
  // a TP half's candidates (DFlashBuffers::cand_host ...): to the host after its draft list's last launch, back before
  // its tail's first
  void candidates_copy(bool to_host) {
    if (!b_.cand_host) return;
    const auto copy = [&](l0::Mem& dev, l0::Mem& host) {
      if (to_host)
        step_.list.copy(host.ptr(), dev.ptr(), dev.size());
      else
        step_.list.copy(dev.ptr(), host.ptr(), dev.size());
    };
    copy(b_.cand, second_of_two() ? *b_.cand_host1 : *b_.cand_host);
    copy(b_.unary, second_of_two() ? *b_.unary_host1 : *b_.unary_host);
    if (b_.ds_base_host) copy(*b_.ds_base, *b_.ds_base_host);
  }
  // `blocks_back` false: the session's control block and readback stay on the device (another list copies them).
  // `drafts_back` false: the readback alone stays, as this list makes no drafts: a list binds sessions its pass does not
  // draft, and theirs on the host may hold drafts the host made or a tail brought.
  CapturedStep finish(size_t want, const char* what, bool blocks_back = true, bool drafts_back = true) {
    want += rowsum_launches_;   // the 2-bit head's row sums past 8 rows (i4_linear)
    require(step_.kernel_count == want, std::string("the ") + what + " list has " +
                                            std::to_string(step_.kernel_count) + " launches, not the " +
                                            std::to_string(want) + " runtime::dflash's formula gives");
    require(step_.kernels.size() == step_.kernel_count && step_.labels.size() == step_.kernel_count,
            "a kernel went unlaunched or unlabelled");
    if (tp_) candidates_copy(true);   // a TP half's draft list: its candidates to the host's merge
    for (const DFlashBuffers::Session& x : list_sessions())   // and the blocks back, after its last
      if (x.dctl_host && blocks_back) {
        step_.list.copy(x.dctl_host->ptr(), x.dctl->ptr(), x.dctl->size());
        if (drafts_back) step_.list.copy(x.out_host->ptr(), x.out->ptr(), d_.dspine() ? x.out->size() : kDraftOutRows8);
      }
    step_.list.close();
    return std::move(step_);
  }

  // the batched draft's row table on the list's card (a split draft's head reads its own card's, select())
  void* table() const { return (hs_ && hs_->layers_seqs ? *hs_->layers_seqs : *b_.seqs).ptr(); }
  // the blocks a batched list binds: by its sessions (kernels::dflash::seqs_blocks), at kSeqsRowsWide rows at least
  // eight
  uint32_t blocks() const {
    const uint32_t n = kd::seqs_blocks(ctrls_ ? uint32_t(ctrls_->size()) : 0);
    return M_ == kd::kSeqsRowsWide ? std::max(n, kd::kSeqsWide) : n;
  }
  // a batched list's rows and sessions: kM, kSeqsRowsHalf or kSeqsRows over 2..4 sessions, and where a list binds
  // more than four blocks (`wide`: one card's draft or the split draft, not a TP card's half) kSeqsRows over up to
  // eight and kSeqsRowsWide over up to sixteen
  static bool seqs_shape(uint32_t rows, size_t n, bool wide) {
    const bool four = rows == kd::kM || rows == kd::kSeqsRowsHalf || rows == kd::kSeqsRows;
    return n >= 2 && ((four && n <= kd::kSeqs) || (wide && ((rows == kd::kSeqsRows && n <= kd::kSeqsWide) ||
                                                            (rows == kd::kSeqsRowsWide && n <= kd::kSeqsMost))));
  }
  // a batched list of a TP half's two groups (DFlashBuffers::seqs_host1): the first group's, the second's
  bool first_of_two() const { return ctrls_ && b_.seqs_host1 && image_ == 0; }
  bool second_of_two() const { return ctrls_ && b_.seqs_host1 && image_ != 0; }
  // the batched forms over sessions z0_ .. z0_ + n - 1: every session of the buffers, or past kSeqs sessions a group of
  // them (DFlashDrafter's two groups)
  bool group_fits(size_t n) const {
    const size_t all = b_.sessions.size() + 1;
    if (!of_.empty())
      return of_.size() == n && std::ranges::all_of(of_, [&](uint32_t s) { return s < all; });
    return z0_ + n <= all && (all > kd::kSeqs || n == all);
  }

 public:
  Walk& group(uint32_t z0) {
    z0_ = z0;
    image_ = z0 != 0;
    return *this;
  }
  // the batched forms over any sessions: block z is session of[z], the row table and the host's rows the image's
  Walk& over(std::span<const uint32_t> of, uint32_t image) {
    of_.assign(of.begin(), of.end());
    image_ = image;
    return *this;
  }

 private:
  uint32_t session_of(uint32_t z) const { return of_.empty() ? z0_ + z : of_[z]; }   // block z's session
  // the sessions whose control block and readback the list reads or writes: the batched lists' slots, else its own
  std::vector<DFlashBuffers::Session> list_sessions() const {
    const uint32_t n = ctrls_ ? uint32_t(ctrls_->size()) : rows_;
    if (n == 0) return {s_};
    std::vector<DFlashBuffers::Session> v;
    for (uint32_t z = 0; z < n; ++z) v.push_back(b_.session(session_of(z)));
    return v;
  }

  l0::Context& ctx_;
  const loader::DFlashWeights& w_;
  const model::DFlashDesc& d_;
  DFlashBuffers& b_;
  const DFlashBuffers::Session s_;   // the session the list binds (0: the buffers' own)
  const std::vector<const void*>* ctrls_ = nullptr;   // the batched draft's slot Controls
  uint32_t z0_ = 0;   // the batched draft's first session: block z is session z0_ + z (a group of kSeqs sessions)
  std::vector<uint32_t> of_;   // ... or, not empty, block z's session of_[z] (over)
  uint32_t image_ = 0;         // which of two batched lists of one round it is (DFlashBuffers::seqs_host / seqs_host1)
  uint32_t rows_ = 0;                                  // the rows projection's slots (0: one session's)
  void* proj_table_ = nullptr;                         // ... its table (DFlashBuffers::proj_seqs, a half's)
  size_t proj_at_ = 0, proj_bytes_ = 0;                // ... its place in both images and its bytes
  bool head_list_ = false;                             // the batched split draft's head list
  const void* rows_taps_ = nullptr;                    // ... and its first row of the row taps
  uint32_t M_ = kd::kM;                                // the list's rows (kSeqsRows: four blocks)
  const CaptureOptions opt_;
  const TpLink* tp_;
  const DFlashHeadSide* hs_;   // a split draft's head side (the layers' list copies into it, the head's list reads it)
  // The kernels' shapes: the whole drafter's, a TP card's half by its descriptor, or Flash-Next's drafter's.
  const kd::Shape& sh_ = d_.dspine() ? (d_.q_heads == kd::kQwen38SpineTp.NH ? kd::kQwen38SpineTp : kd::kQwen38Spine)
                         : d_.q_heads == kd::kQwen38Tp.NH && d_.inter == kd::kQwen38Tp.I ? kd::kQwen38Tp
                         : d_.hidden == kd::kFlashNext.H && d_.inter == kd::kFlashNext.I ? kd::kFlashNext
                         : d_.hidden == kd::kQwen4Moe.H && d_.inter == kd::kQwen4Moe.I ? kd::kQwen4Moe
                                                                                         : kd::kQwen38;
  CapturedStep step_;
  const float scale_ = float(1.0 / std::sqrt(double(d_.head_dim)));
  int layer_ = -1;
  std::string pending_entry_, pending_variant_;
  size_t rowsum_launches_ = 0;   // the 2-bit head's row sums launched (past 8 rows), beyond the launch formulas
  bool copied_in_ = false;
};

}  // namespace

DFlashTarget dflash_target(const loader::LoadedModel& m) {
  DFlashTarget t;
  t.embed = &m.embed;
  const loader::DeviceWeight& head = m.linears.at({loader::kTopLevel, model::LinearId::LmHead});
  t.vocab_rows = head.shape.N;
  t.vocab_used = m.desc ? m.desc->vocab_used : head.shape.N;
  t.head = &head;
  return t;
}

CapturedStep build_dflash_draft(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                DFlashBuffers& b, const l0::Mem& control, const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt).draft(t, control);
}

CapturedStep build_dflash_draft(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                DFlashBuffers& b, const void* control, uint32_t session, const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt, nullptr, session).draft(t, control, sizeof(Control));
}

CapturedStep build_dflash_draft_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                     DFlashBuffers& b, const std::vector<const void*>& controls,
                                     const CaptureOptions& opt, uint32_t rows, uint32_t z0) {
  return Walk(ctx, w, b, opt).group(z0).draft_seqs(t, controls, rows);
}

CapturedStep build_dflash_project_rows(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                       uint32_t slots, const CaptureOptions& opt, uint32_t rows, uint32_t half) {
  return Walk(ctx, w, b, opt).project_rows(slots, rows, half);
}

CapturedStep build_dflash_project_rows_of(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                          std::span<const uint32_t> sessions, uint32_t image, const CaptureOptions& opt,
                                          uint32_t rows) {
  return Walk(ctx, w, b, opt).over(sessions, image).project_rows(uint32_t(sessions.size()), rows, image);
}

CapturedStep build_dflash_project(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                  const CaptureOptions& opt, uint32_t session) {
  return Walk(ctx, w, b, opt, nullptr, session).project();
}

CapturedStep build_dflash_draft_layers(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                       DFlashBuffers& b, const l0::Mem& control, const DFlashHeadSide& hs,
                                       uint32_t session, const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt, nullptr, session, &hs).draft(t, control);
}

CapturedStep build_dflash_draft_head(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                     DFlashBuffers& b, const l0::Mem& control, const DFlashHeadSide& hs,
                                     uint32_t session, const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt, nullptr, session, &hs).head(t, control.ptr(), control.size());
}

CapturedStep build_dflash_draft_layers_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                            DFlashBuffers& b, const std::vector<const void*>& controls,
                                            const DFlashHeadSide& hs, const CaptureOptions& opt, uint32_t z0,
                                            uint32_t rows) {
  return Walk(ctx, w, b, opt, nullptr, 0, &hs).group(z0).draft_seqs(t, controls, rows);
}

CapturedStep build_dflash_draft_head_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                          DFlashBuffers& b, const std::vector<const void*>& controls,
                                          const DFlashHeadSide& hs, const CaptureOptions& opt, uint32_t z0,
                                          uint32_t rows) {
  return Walk(ctx, w, b, opt, nullptr, 0, &hs).group(z0).head_seqs(t, controls, rows);
}

CapturedStep build_dflash_draft_tp(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                   DFlashBuffers& b, const l0::Mem& control, const TpLink& link,
                                   const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt, &link).draft(t, control);
}

CapturedStep build_dflash_draft_tp(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                   DFlashBuffers& b, const void* control, uint32_t session, const TpLink& link,
                                   const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt, &link, session).draft(t, control, sizeof(Control));
}

CapturedStep build_dflash_tail(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                               const l0::Mem& control, const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt).tail(control.ptr(), control.size());
}

CapturedStep build_dflash_tail(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                               const void* control, uint32_t session, const CaptureOptions& opt) {
  return Walk(ctx, w, b, opt, nullptr, session).tail(control, sizeof(Control));
}

CapturedStep build_dflash_draft_tp_seqs(l0::Context& ctx, const loader::DFlashWeights& w, const DFlashTarget& t,
                                        DFlashBuffers& b, const std::vector<const void*>& controls, const TpLink& link,
                                        const CaptureOptions& opt, uint32_t rows, std::span<const uint32_t> sessions,
                                        uint32_t image) {
  return Walk(ctx, w, b, opt, &link).over(sessions, image).draft_seqs(t, controls, rows);
}

CapturedStep build_dflash_tail_seqs(l0::Context& ctx, const loader::DFlashWeights& w, DFlashBuffers& b,
                                    const std::vector<const void*>& controls, const CaptureOptions& opt,
                                    uint32_t rows, std::span<const uint32_t> sessions, uint32_t image) {
  return Walk(ctx, w, b, opt).over(sessions, image).tail_seqs(controls, rows);
}

// project_wide: the projection list's walk (Walk::project above) with every GEMM on pf_gemm - per
// linear, slabs of its columns as bf16 B (df_w_slab_*; int4 as two slabs whose sum is the exact weight, a GEMM against
// each, df_w_add), then the rows against each. A slab is as wide as fits (1024 columns at most): in partials past the
// projection's rows (Qwen3.8 at a 2048-row chunk: 184 MB, fc's int4 hi||lo at 1024 columns 105 MB) with int4's two
// GEMM outputs in the scratch's slab, else in the slab ([17408][1024] on Qwen3.8) with them after it. fc's
// int4 slabs were 256 columns, so its GEMMs ran 8 work-groups of 2048 rows; wider slabs and the hi and lo GEMMs as
// one batched launch fill the card. The same DPAS chain per output and the same hi + lo sum: bitwise.
bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const loader::DFlashWeights& w,
                  DFlashBuffers& b, const void* taps, uint32_t pos, uint32_t n, uint32_t session) {
  // partials [0, cap x H) holds the chunk's last linear, which step_head folds: fc's rows go after it, k||v's after.
  const size_t skip = size_t(s.chunk_cap()) * w.desc.hidden * 4;
  require(s.partials.size() >= skip, "the prefill scratch is smaller than the wide projection's rows (not Qwen3.8's)");
  l0::Mem& slab = s.slab_buffer();
  return project_wide(cx, kc,
                      TapDrafter::WideScratch{s.partials.as<uint8_t>() + skip, s.partials.size() - skip, s.x.ptr(),
                                              s.x.size(), slab.ptr(), slab.size(), s.chunk_cap()},
                      w, b, taps, pos, n, session);
}

bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, const TapDrafter::WideScratch& s,
                  const loader::DFlashWeights& w, DFlashBuffers& b, const void* taps, uint32_t pos, uint32_t n,
                  uint32_t session) {
  const DFlashBuffers::Session ss = b.session(session);
  using prefill::PtrArg, prefill::arg_val;
  const model::DFlashDesc& d = w.desc;
  const uint32_t H = d.hidden, KV = 2 * d.kv_n(), cap = s.cap, scaled = w.format == loader::DraftFormat::Int8;
  const bool q4 = w.format == loader::DraftFormat::Int4G64;
  const std::string v = kernels::dflash::proj_wide_variant(
      d.dspine() ? (d.kv_heads == kernels::dflash::kQwen38SpineTp.NKV ? kernels::dflash::kQwen38SpineTp
                                                                       : kernels::dflash::kQwen38Spine)   // its 8192 ring
      : H == kernels::dflash::kFlashNext.H            ? kernels::dflash::kFlashNext
      : H == kernels::dflash::kQwen4Moe.H             ? kernels::dflash::kQwen4Moe
      : d.kv_heads == kernels::dflash::kQwen38Tp.NKV ? kernels::dflash::kQwen38Tp   // a TP card's half
                                                     : kernels::dflash::kQwen38);
  if (!std::ifstream(kernels::path(v)).good()) return false;
  require(n >= 1 && n <= cap && cap % 256 == 0,
          "a wide projection takes 1.." + std::to_string(cap) + " rows, not " + std::to_string(n));
  require(size_t(pos) + n <= b.max_len, "positions " + std::to_string(pos) + " + " + std::to_string(n) +
                                             " are past the RoPE table");
  float* const out = static_cast<float*>(s.partials);
  float* const kv = out + size_t(cap) * H;
  require(s.partials_bytes >= (size_t(cap) * (H + KV)) * 4 && s.x_bytes >= size_t(cap) * H * 2,
          "the prefill scratch is smaller than the wide projection's rows");
  uint8_t* const tail = reinterpret_cast<uint8_t*>(kv + size_t(cap) * KV);
  const size_t tail_bytes = s.partials_bytes - size_t(cap) * (H + KV) * 4;
  uint16_t* const x = static_cast<uint16_t*>(s.x);
  l0::Kernel& un = kc(v, scaled ? "df_w_slab_i8" : q4 ? "df_w_slab_q4" : "df_w_slab_bf16");
  // C [n][N] (pitch N) = A [n][K] x the N columns of `wt` (their first tile), ns columns a slab. int4: the hi and lo
  // slabs' GEMMs into t [2][pad256(n)][ns], then C = t[0] + t[1].
  const auto linear = [&](const void* wt, const uint16_t* A, uint32_t K, uint32_t N, float* C) {
    const size_t b_col = (q4 ? 2 : 1) * size_t(K) * 2, t_col = q4 ? 2 * size_t(prefill::pad256(n)) * 4 : 0;
    const auto widest = [&](const auto& fits) {
      for (uint32_t ns = 1024; ns >= 256; ns /= 2)
        if (N % ns == 0 && fits(size_t(ns))) return ns;
      return 0u;
    };
    uint16_t* hi = reinterpret_cast<uint16_t*>(tail);
    float* t = static_cast<float*>(s.slab);
    uint32_t ns = widest([&](size_t c) { return c * b_col <= tail_bytes && c * t_col <= s.slab_bytes; });
    if (!ns) {   // B and t share the slab
      ns = widest([&](size_t c) { return c * (b_col + t_col) <= s.slab_bytes; });
      hi = static_cast<uint16_t*>(s.slab);
      t = reinterpret_cast<float*>(hi + b_col / 2 * ns);
    }
    require(ns != 0, "the prefill scratch holds no 256-column slab of a " + std::to_string(K) + "-row linear");
    const size_t T = size_t(prefill::pad256(n)) * ns;
    for (uint32_t n0 = 0; n0 < N; n0 += ns) {
      cx.launch(un, ns / 256, K / (scaled ? 16 : q4 ? 64 : 8), 1,
                {PtrArg(wt), PtrArg(hi), arg_val(n0), arg_val(K), arg_val(ns)});
      if (!q4) {
        prefill::gemm_l0(cx, kc, prefill::GemmBatch{n, K, ns, 1, K, ns, N, 0, 0, 0}, A, hi, C + n0, /*transB=*/false);
        continue;
      }
      if (n > prefill::kPfSmallMaxRows) {   // both slabs one launch; pf_small_tile's rows run each on its own
        prefill::gemm_l0(cx, kc, prefill::GemmBatch{n, K, ns, 2, K, ns, ns, 0, size_t(K) * ns, T}, A, hi, t,
                         /*transB=*/false);
      } else {
        for (uint32_t i = 0; i < 2; ++i)
          prefill::gemm_l0(cx, kc, prefill::GemmBatch{n, K, ns, 1, K, ns, ns, 0, 0, 0}, A, hi + i * size_t(K) * ns,
                           t + i * T, /*transB=*/false);
      }
      cx.launch(kc(v, "df_w_add"), ns / 256, n, 1, {PtrArg(t), PtrArg(C + n0), arg_val(ns), arg_val(N), arg_val(T)});
    }
  };
  linear(w.fc->mem.ptr(), static_cast<const uint16_t*>(taps), w.fc->shape.K, H, out);
  const void* const fc_scales = scaled ? w.fc->scales->ptr() : out;   // unscaled: never read
  cx.launch(kc(v, "df_w_norm"), 1, n, 1,
            {PtrArg(out), PtrArg(fc_scales), PtrArg(w.hidden_norm->ptr()), PtrArg(x), arg_val(scaled)});
  const size_t ring_layer = size_t(d.window[0]) * d.kv_n() * 2, q_n = d.q_n();
  for (uint32_t l = 0; l < d.layers; ++l) {
    // the k||v rows [q_n, qkv_n) of q||k||v: n-tile-major layouts, so they are the weight from row q_n on
    const loader::DeviceWeight& qkv = w.layers[l].qkv;
    const auto* wm = static_cast<const uint8_t*>(qkv.mem.ptr()) +
                     (q4 ? q_n / 16 * (H / 64) * 136 * 4 : q_n * H * (scaled ? 1 : 2));
    linear(wm, x, H, KV, kv);
    const void* const scales = scaled ? static_cast<const void*>(qkv.scales->as<float>() + q_n) : kv;
    cx.launch(kc(v, "df_w_ctx_store"), 2 * d.kv_heads, n, 1,
              {PtrArg(kv), PtrArg(scales), PtrArg(w.qk_norm->as<float>() + (size_t(l) * 2 + 1) * d.head_dim),
               PtrArg(b.rope.ptr()), PtrArg(static_cast<uint8_t*>(ss.ring_k->ptr()) + l * ring_layer),
               PtrArg(static_cast<uint8_t*>(ss.ring_v->ptr()) + l * ring_layer), arg_val(pos), arg_val(scaled)});
  }
  return true;
}

}  // namespace runtime::dflash
