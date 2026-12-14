#include "runtime/qwen3/qwen3_prefill.h"

#include <algorithm>
#include <stdexcept>
#include <string>

#include "kernels/qwen3_kernels.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"

namespace runtime::qwen3 {
namespace {

namespace kq = kernels::qwen3;
using prefill::arg_val;
using prefill::PtrArg;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen3::prefill_chunk: " + what);
}

const float* fat(const l0::Mem& m, size_t float_off) { return m.as<float>() + float_off; }

class Walk {
 public:
  Walk(prefill::Context& cx, prefill::KernelCache& kc, Qwen3PrefillScratch& s, const loader::Qwen3LoadedModel& m,
       Qwen3Buffers& b, uint32_t pos, uint32_t C, uint32_t slot)
      : cx_(cx), kc_(kc), s_(s), m_(m), d_(m.desc), b_(b), pos_(pos), C_(C), slot_(slot) {}

  void run() {
    require(C_ > 0 && C_ <= kPfC, "C outside (0, kPfC]");
    require(size_t(pos_) + C_ <= b_.max_len, "pos + C exceeds max_len");

    launch(kc_(kq::pf_embed_variant(), "pf_embed_gather"), 1, C_, 1,
           {PtrArg(s_.ids.ptr()), PtrArg(m_.embed->ptr()), PtrArg(s_.resid.ptr()), arg_val(C_)});
    fold(nullptr, kq::pf_fold_variant(0));

    for (uint32_t l = 0; l < d_.layers; ++l) layer(l);

    const size_t want = prefill_launches(d_, tile_ != nullptr);
    require(n_ == want, "prefill chunk appended " + std::to_string(n_) + " launches, expected " + std::to_string(want));
  }

 private:
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<prefill::KernelArg> args) {
    cx_.launch(k, gx, gy, gz, args);
    ++n_;
  }

  void fold(const void* partials, const std::string& variant) {
    launch(kc_(variant, "pf_res_fold"), kq::kNormG, C_, 1,
           {PtrArg(partials ? partials : s_.partials.ptr()), PtrArg(s_.resid.ptr()), PtrArg(s_.sumsq.ptr()),
            arg_val(kPfC)});
  }

  void norm(const float* w) {
    launch(kc_(kq::pf_norm_variant(), "kol_norm_finish"), kq::kNormW, C_, 1,
           {PtrArg(s_.sumsq.ptr()), PtrArg(s_.resid.ptr()), PtrArg(w), PtrArg(s_.x.ptr())});
  }

  void linear(const loader::DeviceWeight& w, const void* x, bool silu = false) {
    const model::GemvShape& sh = w.shape;
    require(w.kind == model::WeightKind::Int4 && sh.layout == 1, "prefill linear must be int4 layout 1");
    if (tile_) {
      prefill::gemm_q4(cx_, kc_, *tile_, sh.layout, false, C_, sh.K, sh.N, static_cast<const uint16_t*>(x), sh.K,
                       w.mem.ptr(), nullptr, s_.partials.ptr(), sh.N);
      ++n_;
      return;
    }
    const uint32_t ld = sh.N;   // all Qwen3-8B N are multiples of 1024
    l0::Kernel& sk = kc_(kq::pf_int4_slab_variant(sh.K, sh.N), "pf_dequant_slab");
    for (uint32_t n0 = 0; n0 < sh.N; n0 += kPfSlab) {
      const uint32_t ns = std::min(kPfSlab, sh.N - n0);
      launch(sk, ns / 16, sh.K / 64, 1,
             {PtrArg(w.mem.ptr()), PtrArg(nullptr), PtrArg(s_.slab.ptr()), arg_val(n0)});
      const prefill::GemmBatch gb{C_, sh.K, ns, 1, sh.K, ns, ld, 0, 0, 0};
      if (silu) {
        // Gate and up alternate in groups of 16. Write the bf16 product directly to down's input.
        prefill::gemm_l0_silu(cx_, kc_, gb, static_cast<const uint16_t*>(x), s_.slab.as<uint16_t>(),
                              s_.mlp_h.as<uint16_t>() + n0 / 2, sh.N / 2);
      } else {
        prefill::gemm_l0(cx_, kc_, gb, static_cast<const uint16_t*>(x), s_.slab.as<uint16_t>(),
                         s_.partials.as<float>() + n0, false);
      }
      ++n_;
    }
  }

  void layer(uint32_t l) {
    const loader::Qwen3Layer& L = m_.layers[l];
    const l0::Mem& nw = *L.norms;
    void* kvk = b_.k_layer(l, slot_);
    void* kvv = b_.v_layer(l, slot_);

    // --- Attention ---
    norm(fat(nw, d_.norm_off_input()));
    linear(*L.qkv, s_.x.ptr());
    launch(kc_(kq::pf_attn_prep_variant(), "kol_attn_prep"), d_.q_heads + 2 * d_.kv_heads, C_, 1,
           {PtrArg(b_.control.ptr()), PtrArg(s_.partials.ptr()), PtrArg(fat(nw, d_.norm_off_q())),
            PtrArg(m_.rope->ptr()), PtrArg(s_.attn_q.ptr()), PtrArg(kvk), PtrArg(kvv)});
    launch(kc_(kq::pf_flash_variant(), "kol_pf_flash_attn"), (C_ + kq::kPfFlashRpw - 1) / kq::kPfFlashRpw,
           d_.kv_heads, d_.gqa() / kq::kPfFlashHpw,
           {PtrArg(s_.attn_q.ptr()), PtrArg(kvk), PtrArg(kvv), PtrArg(s_.attn_out.ptr()), arg_val(pos_), arg_val(C_)});
    linear(*L.oproj, s_.attn_out.ptr());
    fold(s_.partials.ptr(), kq::pf_fold_variant(1));

    // --- Dense SwiGLU MLP ---
    norm(fat(nw, d_.norm_off_post_attn()));
    linear(*L.gate_up, s_.x.ptr(), /*silu=*/!tile_);
    if (tile_)
      launch(kc_(kq::pf_silu_variant(), "pf_silu_mul"), kq::pf_silu_groups(), C_, 1,
             {PtrArg(s_.partials.ptr()), PtrArg(s_.mlp_h.ptr()), arg_val(C_)});
    linear(*L.down, s_.mlp_h.ptr());
    fold(s_.partials.ptr(), kq::pf_fold_variant(1));
  }

  prefill::Context& cx_;
  prefill::KernelCache& kc_;
  Qwen3PrefillScratch& s_;
  const loader::Qwen3LoadedModel& m_;
  const model::Qwen3Desc& d_;
  Qwen3Buffers& b_;
  uint32_t pos_, C_, slot_;
  const prefill::PfSmallTile* tile_ = prefill::pf_q4_tile(C_, false);
  size_t n_ = 0;
};

}  // namespace

void prefill_chunk(prefill::Context& cx, prefill::KernelCache& kc, Qwen3PrefillScratch& scratch,
                   const loader::Qwen3LoadedModel& model, Qwen3Buffers& buffers, uint32_t pos, uint32_t C,
                   uint32_t slot) {
  Walk(cx, kc, scratch, model, buffers, pos, C, slot).run();
}

}  // namespace runtime::qwen3
