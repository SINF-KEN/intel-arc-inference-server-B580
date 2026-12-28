#include "runtime/kolibri/kolibri_capture.h"

#include <algorithm>
#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "kernels/kolibri_kernels.h"
#include "loader/kolibri1_layout.h"
#include "runtime/control.h"
#include "runtime/kolibri/kolibri_walk.h"

// kolibri_capture.cc - Kolibri-1's decode list (kolibri_capture.h has the walk in one
// table). Every binding site names the kernel it honours; argument orders are each __kernel's, in
// src/kernels/kolibri/*.cl and the reused sources.
namespace runtime::kolibri {
namespace {

namespace kk = kernels::kolibri;

static_assert(kRouteWords == kk::route::kWords, "the Kolibri route row's width moved");
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4,
              "runtime::Control and CTRL_DEFINES disagree");
static_assert(kM == 1, "the Kolibri binaries are M = 1 only");

using walk::at;
using walk::fat;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::kolibri::build: " + what);
}

// The scratch a list binds: KolibriBuffers' decode scratch (M = 1) or, Kolibri DSpark's verify lists, KolibriVerifyBuffers'
// at kVerifyRows rows - the same names.
struct Scratch {
  const l0::Mem *resid, *x, *a, *mo, *partials, *sumsq_a, *sumsq_r, *attn_q, *attn_part, *attn_out, *logits_r, *routes,
      *moe_h, *logits, *argmax_part;
};
template <class B>
Scratch scratch_of(const B& b) {
  return {&b.resid,     &b.x,        &b.a,        &b.mo,     &b.partials, &b.sumsq_a, &b.sumsq_r,     &b.attn_q,
          &b.attn_part, &b.attn_out, &b.logits_r, &b.routes, &b.moe_h,    &b.logits,  &b.argmax_part};
}

class Walk {
 public:
  Walk(l0::Context& ctx, const loader::KolDevicePart& part, const model::Kolibri1Desc& d, KolibriBuffers& b,
       l0::Mem* tap, TapAt tap_at, const VerifyBind* v = nullptr)
      : ctx_(ctx), part_(part), d_(d), b_(b), tap_(tap), tap_at_(tap_at), v_(v),
        s_(v ? scratch_of(*v->vb) : scratch_of(b)), M_(v ? v->M : kM), step_{l0::CmdList::regular(ctx), 0, {}, {}, {}} {}

  CapturedStep run() {
    check();
    embed();
    fold(nullptr, *s_.resid, *s_.sumsq_r, kk::fold_variant(M_));
    for (uint32_t l = 0; l < d_.layers; ++l) {
      layer_ = int(l);
      layer(l);
      if (tap_ && tap_at_ == TapAt::LayerOut) tap_row(l);
      if (v_ && v_->taps) drafter_taps(l);
    }
    layer_ = -1;
    head();
    const size_t want = v_ ? verify_list_launches(d_, M_) : decode_launches(d_);
    require(step_.kernel_count == want, std::string("the ") + (v_ ? "verify" : "decode") + " list at M " +
                                            std::to_string(M_) + " has " + std::to_string(step_.kernel_count) +
                                            " launches, not the " + std::to_string(want) +
                                            " runtime::kolibri::decode_launches / verify_list_launches give");
    require(step_.kernels.size() == step_.kernel_count, "a Kernel was created but never launched");
    require(step_.labels.size() == step_.kernel_count, "a launch went unlabelled");
    step_.list.close();
    return std::move(step_);
  }

 private:
  void check() {
    // The kernels' shapes are Kolibri-1's (kernels::kolibri); a descriptor may differ only in layers.
    require(walk::kernels_shape(d_) && d_.vocab == kk::kVocab,
            "the descriptor is not Kolibri-1's shape (" + d_.name + "); the kernels bake it");
    require(&b_.desc == &d_ || b_.desc.layers == d_.layers, "the buffers were sized for another descriptor");
    require(part_.layers.size() == d_.layers, "the loaded part's layers are not the descriptor's");
    require(part_.embed && part_.final_norm && part_.lm_head, "the loaded part holds no embedding or no head");
    if (loader::kol_has_sliding(d_))
      require(part_.rope && part_.rope->size() >= d_.rope_table_bytes(b_.max_len), "the RoPE table is shorter than max_len");
    const PersistentSizes ps = persistent_sizes(d_, b_.max_len);
    require(b_.full_k.size() == ps.full_k && b_.ring_k.size() == ps.ring_k, "the KV groups are not persistent_sizes'");
    const uint32_t rows = v_ ? kVerifyRows : kM;
    const ScratchSizes ss = scratch_sizes(d_, rows);
    require(s_.partials->size() == ss.partials && s_.routes->size() == ss.routes && s_.attn_part->size() == ss.attn_part,
            "the scratch is not runtime::kolibri::scratch_sizes'");
    require(ss.sumsq_r == size_t(kk::kNormG) * rows * 4, "sumsq is not kNormG floats a row");
    require(ss.attn_part == size_t(d_.q_heads) * kk::kAttnTgt * std::min(rows, kAttnRowsMax) * kk::kAttnPart * 4,
            "attn_part's geometry moved");
    require(kAttnRowsMax == kk::kAttnMaxM && kVerifyRows == kk::kVerifyRows, "the verify rows' bounds moved");
    if (tap_) require(!v_ && tap_->size() >= tap_bytes(d_), "the tap is smaller than [layers][M][hidden] bf16 (a verify "
                                                            "list takes none)");
    if (v_) {
      require(M_ >= 1 && M_ <= kVerifyRows, "a verify list holds 1..8 rows, not " + std::to_string(M_));
      if (v_->taps) {
        require(v_->tap_layers && !v_->tap_layers->empty(), "the drafter's taps without tap layers");
        for (uint32_t t : *v_->tap_layers)
          require(t < d_.layers, "the drafter taps layer " + std::to_string(t) + " of a " + std::to_string(d_.layers) +
                                     "-layer target");
        require(v_->taps->size() >= size_t(kVerifyRows) * v_->tap_layers->size() * d_.hidden * 2,
                "the drafter's tap buffer is smaller than [8][taps][hidden] bf16");
      }
    }
    // The int4 arm's {S, layout} are the names' (decode_variants spells S2 / S4).
    if (d_.attn == model::KolAttnForm::Int4) require(d_.qkv_s == 2 && d_.oproj_s == 4, "the int4 cells moved from S2 / S4");
    const bool int8 = part_.lm_head ? part_.lm_head->kind == model::WeightKind::Int8 : false;
    const std::vector<std::string> need = M_ > 1 ? kk::verify_variants(d_.attn, int8, M_)
                                                 : kk::decode_variants(d_.attn, int8);
    for (const std::string& v : need)   // a missing binary is named before a command is appended
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_KOLIBRI=ON");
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
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy = 1) {
    require(!pending_entry_.empty(), "launch() without a preceding kernel()");
    step_.list.launch(k, gx, gy, 1, nullptr);
    step_.labels.push_back((layer_ < 0 ? std::string("--") : "L" + std::to_string(layer_)) + " " + pending_entry_ +
                           " " + pending_variant_);
    pending_entry_.clear();
    ++step_.kernel_count;
  }

  // embed_gather(ctrl, embed, resid) - embed_gather.cl at Kolibri's hidden and vocabulary.
  void embed() {
    l0::Kernel& k = kernel(kk::embed_variant(M_), "embed_gather", kk::kEmbedWg);
    k.arg_ptr(0, b_.control.ptr());
    k.arg_ptr(1, part_.embed->ptr());
    k.arg_ptr(2, s_.resid->ptr());
    launch(k, 1, M_);
  }

  // prep_res_fold(partials, row, sumsq) - prep.cl stage A, grid (G, M): SP0 re-reads `row` and reduces
  // its Σ²; the _Z builds write rne(Σ partials) into `row` first.
  void fold(const void* partials, const l0::Mem& row, const l0::Mem& sumsq, const std::string& variant) {
    l0::Kernel& k = kernel(variant, "prep_res_fold", kk::kNormWg);
    k.arg_ptr(0, partials ? partials : s_.partials->ptr());
    k.arg_ptr(1, row.ptr());
    k.arg_ptr(2, sumsq.ptr());
    launch(k, kk::kNormG, M_);
  }
  // kol_norm_finish(sumsq, resid, w, x), grid (kNormW, M).
  void norm(const float* w) {
    l0::Kernel& k = kernel(kk::norm_variant(M_), "kol_norm_finish", kk::kNormWg);
    k.arg_ptr(0, s_.sumsq_r->ptr());
    k.arg_ptr(1, s_.resid->ptr());
    k.arg_ptr(2, w);
    k.arg_ptr(3, s_.x->ptr());
    launch(k, kk::kNormW, M_);
  }
  // kol_post_add(sumsq_a, a, w, resid, sumsq_out), grid (kNormG, M).
  void post_add(const l0::Mem& a, const float* w) {
    l0::Kernel& k = kernel(kk::post_add_variant(M_), "kol_post_add", kk::kNormWg);
    k.arg_ptr(0, s_.sumsq_a->ptr());
    k.arg_ptr(1, a.ptr());
    k.arg_ptr(2, w);
    k.arg_ptr(3, s_.resid->ptr());
    k.arg_ptr(4, s_.sumsq_r->ptr());
    launch(k, kk::kNormG, M_);
  }
  // A dense linear into `out`: gemv(w, scales, x, out) grid (N / 64, S) for int4 layout 0,
  // gemv_bf16(w, x, out) grid (N / cols) for bf16.
  void linear(const loader::DeviceWeight& w, const void* x, const l0::Mem& out) {
    const model::GemvShape& s = w.shape;
    if (w.kind == model::WeightKind::Int4) {
      require(s.layout == 0 && w.scales, "a Kolibri int4 linear is GPTQ layout 0 with its own scales");
      require(out.size() >= size_t(s.S) * M_ * s.N * 4, "the GEMV's output is smaller than [S][M][N]");
      l0::Kernel& k = kernel(kernels::gemv_variant(M_, s.K, s.N, s.S, s.layout), "gemv", 64);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, w.scales->ptr());
      k.arg_ptr(2, x);
      k.arg_ptr(3, out.ptr());
      launch(k, s.N / 64, s.S);
      return;
    }
    require(w.kind == model::WeightKind::Bf16, "gemv_bf16 bound to a non-bf16 weight");
    require(out.size() >= size_t(M_) * s.N * 4, "the bf16 GEMV's output is smaller than [M][N]");
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(s.N);
    l0::Kernel& k = kernel(kernels::gemv_bf16_variant(M_, s.K, s.N, t), "gemv_bf16", t.cols * t.ksplit);
    k.arg_ptr(0, w.mem.ptr());
    k.arg_ptr(1, x);
    k.arg_ptr(2, out.ptr());
    launch(k, s.N / t.cols);
  }

  void layer(uint32_t l) {
    const loader::KolLayer& L = part_.layer(l);
    const bool sliding = d_.is_sliding(l);
    const l0::Mem& nw = *L.norms;
    require(L.qkv && L.oproj && L.norms && L.router && L.bias && L.gate_up && L.down && L.shared_gate_up && L.shared_down,
            "layer " + std::to_string(l) + " is not fully loaded");
    require(L.qkv->shape.N == d_.qkv_n() && L.oproj->shape.N == d_.hidden, "layer " + std::to_string(l) + "'s attention rows");
    // --- attention ---------------------------------------------------------------------------------
    norm(fat(nw, d_.norm_off_input()));
    linear(*L.qkv, s_.x->ptr(), *s_.partials);
    void* kv_k = b_.k_layer(l);
    void* kv_v = b_.v_layer(l);
    {
      // kol_attn_prep(ctrl, partials, qkn, rope, attn_q, kv_k, kv_v), grid (q + 2 kv heads, M)
      l0::Kernel& k = kernel(kk::attn_prep_variant(M_, L.qkv->shape.S, sliding), "kol_attn_prep", kk::kPrepWg);
      k.arg_ptr(0, b_.control.ptr());
      k.arg_ptr(1, s_.partials->ptr());
      k.arg_ptr(2, fat(nw, d_.norm_off_q()));
      k.arg_ptr(3, part_.rope ? part_.rope->ptr() : s_.partials->ptr());   // read only when sliding
      k.arg_ptr(4, s_.attn_q->ptr());
      k.arg_ptr(5, kv_k);
      k.arg_ptr(6, kv_v);
      launch(k, d_.q_heads + 2 * d_.kv_heads, M_);
    }
    attention_flash(sliding, kv_k, kv_v, 0);
    if (kk::verify_attn_rows(M_, 1) != 0) attention_flash(sliding, kv_k, kv_v, 1);   // rows 4..M-1 at pos + 4
    linear(*L.oproj, s_.attn_out->ptr(), *s_.partials);
    fold(s_.partials->ptr(), *s_.a, *s_.sumsq_a, kk::fold_zero_variant(M_, L.oproj->shape.S));
    post_add(*s_.a, fat(nw, d_.norm_off_post_attn()));
    if (tap_ && tap_at_ == TapAt::AfterAttn) tap_row(l);
    // --- the MoE block -------------------------------------------------------------------------------
    norm(fat(nw, d_.norm_off_post_attention()));
    require(L.router->shape.N == d_.router_n() && L.router->shape.K == d_.hidden, "the router is not [router_n][hidden]");
    linear(*L.router, s_.x->ptr(), *s_.logits_r);
    void* rt = at(*s_.routes, route_at_rows(l, M_));
    {
      // kol_route: decode's M = 1 binary on grid (1, M) - row m's logits at m x router_n, its route row at m x 32
      l0::Kernel& k = kernel(kk::route_variant(kM), "kol_route", kk::kRouteWg);
      k.arg_ptr(0, s_.logits_r->ptr());
      k.arg_ptr(1, L.bias->ptr());
      k.arg_ptr(2, rt);
      launch(k, 1, M_);
    }
    // The M-row MoE reads each row's 6 experts (the bitwise reference).
    const std::string mv = kk::moe_variant(M_);
    {
      l0::Kernel& k = kernel(mv, "kol_moe_gate_up", kk::moe_gate_up_wg());
      k.arg_ptr(0, rt);
      k.arg_ptr(1, s_.x->ptr());
      k.arg_ptr(2, L.gate_up->ptr());
      k.arg_ptr(3, L.shared_gate_up->ptr());
      k.arg_ptr(4, s_.moe_h->ptr());
      launch(k, kk::moe_gate_up_groups(), M_);
    }
    {
      l0::Kernel& k = kernel(mv, "kol_moe_down", kk::moe_down_wg());
      k.arg_ptr(0, rt);
      k.arg_ptr(1, s_.moe_h->ptr());
      k.arg_ptr(2, L.down->ptr());
      k.arg_ptr(3, L.shared_down->ptr());
      k.arg_ptr(4, s_.mo->ptr());
      launch(k, d_.hidden / 16, M_);
    }
    fold(nullptr, *s_.mo, *s_.sumsq_a, kk::fold_variant(M_));
    post_add(*s_.mo, fat(nw, d_.norm_off_post_ffn()));
  }

  // kol_attn_decode(ctrl, attn_q, kv_k, kv_v, attn_part)   grid (kv heads, TGT)
  // kol_attn_reduce(ctrl, attn_part, attn_out)             grid (q heads, M)
  // Kolibri DSpark: `half` 1 is a verify's rows 4..M-1 - the M - 4 build over the second Control block (pos + 4, M - 4 rows,
  // KolibriEngine::verify writes it), attn_q / attn_out from row 4 on; the parts are reused after half 0's reduce.
  void attention_flash(bool sliding, void* kv_k, void* kv_v, uint32_t half) {
    const uint32_t rows = kk::verify_attn_rows(M_, half);
    const std::string v = kk::attn_variant(rows, sliding);
    const void* ctrl = half ? v_->vb->control_hi.ptr() : b_.control.ptr();
    const size_t row0 = half ? kAttnRowsMax : 0;
    {
      l0::Kernel& k = kernel(v, "kol_attn_decode", kk::kAttnWg);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, at(*s_.attn_q, row0 * d_.q_n() * 4));
      k.arg_ptr(2, kv_k);
      k.arg_ptr(3, kv_v);
      k.arg_ptr(4, s_.attn_part->ptr());
      launch(k, d_.kv_heads, kk::kAttnTgt);
    }
    {
      l0::Kernel& k = kernel(v, "kol_attn_reduce", kk::kAttnWg);
      k.arg_ptr(0, ctrl);
      k.arg_ptr(1, s_.attn_part->ptr());
      k.arg_ptr(2, at(*s_.attn_out, row0 * d_.q_n() * 2));
      launch(k, d_.q_heads, rows);
    }
  }

  void head() {
    norm(static_cast<const float*>(part_.final_norm->ptr()));
    const loader::DeviceWeight& lm = *part_.lm_head;
    require(lm.shape.N == d_.vocab && lm.shape.K == d_.hidden, "lm_head is not [vocab][hidden]");
    if (lm.kind == model::WeightKind::Int8) {
      require(bool(lm.scales), "the int8 lm_head has no row scales");
      l0::Kernel& k = kernel(kernels::gemv_i8w_variant(M_, lm.shape.K, lm.shape.N), "gemv_i8w", kernels::kGemvI8wCols);
      k.arg_ptr(0, lm.mem.ptr());
      k.arg_ptr(1, lm.scales->ptr());
      k.arg_ptr(2, s_.x->ptr());
      k.arg_ptr(3, s_.logits->ptr());
      launch(k, lm.shape.N / kernels::kGemvI8wCols);
    } else {
      linear(lm, s_.x->ptr(), *s_.logits);
    }
    {
      l0::Kernel& k = kernel(kk::argmax1_variant(M_), "argmax_stage1", kk::kArgmaxWg);
      k.arg_ptr(0, s_.logits->ptr());
      k.arg_ptr(1, s_.argmax_part->ptr());
      launch(k, kk::argmax_groups(), M_);
    }
    {
      l0::Kernel& k = kernel(kk::argmax2_variant(), "argmax_stage2", kk::kArgmaxWg);
      k.arg_ptr(0, b_.control.ptr());
      k.arg_ptr(1, s_.argmax_part->ptr());
      launch(k, 1, 1);
    }
    require(kk::argmax_groups() <= kk::kArgmaxWg, "argmax_stage2 folds at most 256 groups");
  }

  // The debug tap: `resid` into tap row l.
  void tap_row(uint32_t l) {
    step_.list.copy(at(*tap_, size_t(l) * kM * d_.hidden * 2), s_.resid->ptr(), size_t(kM) * d_.hidden * 2);
  }

  // Kolibri DSpark: after layer l's last kol_post_add (its output in resid), every row into the drafter's taps
  // [row][tap][hidden] when l is a tap layer - one copy a row.
  void drafter_taps(uint32_t l) {
    const std::vector<uint32_t>& tl = *v_->tap_layers;
    const auto it = std::find(tl.begin(), tl.end(), l);
    if (it == tl.end()) return;
    const size_t row = size_t(d_.hidden) * 2, t = size_t(it - tl.begin());
    for (uint32_t r = 0; r < M_; ++r)
      step_.list.copy(at(*v_->taps, (size_t(r) * tl.size() + t) * row), at(*s_.resid, size_t(r) * row), row);
  }

  l0::Context& ctx_;
  const loader::KolDevicePart& part_;
  const model::Kolibri1Desc& d_;
  KolibriBuffers& b_;
  l0::Mem* tap_;
  const TapAt tap_at_;
  const VerifyBind* v_;   // Kolibri DSpark: null for the decode list
  const Scratch s_;
  const uint32_t M_;
  CapturedStep step_;
  int layer_ = -1;
  std::string pending_entry_, pending_variant_;
};

}  // namespace

CapturedStep build(l0::Context& ctx, const loader::KolDevicePart& part, const model::Kolibri1Desc& d,
                   KolibriBuffers& b, l0::Mem* tap, TapAt tap_at) {
  return Walk(ctx, part, d, b, tap, tap_at).run();
}

CapturedStep build_verify(l0::Context& ctx, const loader::KolDevicePart& part, const model::Kolibri1Desc& d,
                          KolibriBuffers& b, const VerifyBind& v) {
  if (!v.vb) throw std::invalid_argument("runtime::kolibri::build_verify: no verify buffers");
  return Walk(ctx, part, d, b, nullptr, TapAt::LayerOut, &v).run();
}

}  // namespace runtime::kolibri
