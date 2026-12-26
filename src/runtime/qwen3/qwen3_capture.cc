#include "runtime/qwen3/qwen3_capture.h"

#include <cstddef>
#include <fstream>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "kernels/qwen3_kernels.h"
#include "runtime/control.h"

namespace runtime::qwen3 {
namespace {

namespace kq = kernels::qwen3;

static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4 &&
                  offsetof(Control, cur_token) == kernels::ctrl_index::kCurToken * 4 &&
                  offsetof(Control, out_token) == kernels::ctrl_index::kOutToken * 4,
              "runtime::Control and CTRL_DEFINES disagree");

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen3::build_decode: " + what);
}

const float* fat(const l0::Mem& m, size_t float_off) { return m.as<float>() + float_off; }

class Walk {
 public:
  Walk(l0::Context& ctx, const loader::Qwen3LoadedModel& m, Qwen3Buffers& b, uint32_t M, bool batched,
       ProfileEvents* profile)
      : ctx_(ctx), m_(m), d_(m.desc), b_(b), M_(M), batched_(batched), profile_(profile),
        step_{l0::CmdList::regular(ctx), 0, {}, {}, {}} {}

  CapturedStep run() {
    check();
    embed();
    fold(nullptr, kq::fold_variant(M_, 0));
    for (uint32_t l = 0; l < d_.layers; ++l) {
      layer_ = int(l);
      layer(l);
    }
    layer_ = -1;
    head();
    const size_t want = batched_ ? batch_decode_launches(d_) : decode_launches(d_);
    require(step_.kernel_count == want, "decode list has " + std::to_string(step_.kernel_count) +
                                            " launches, expected " + std::to_string(want));
    step_.list.close();
    return std::move(step_);
  }

 private:
  void check() {
    require(d_.hidden == kq::kHidden && d_.intermediate == kq::kInter && d_.q_heads == kq::kQHeads &&
                d_.kv_heads == kq::kKvHeads && d_.head_dim == kq::kHd && d_.vocab == kq::kVocab,
            "descriptor does not match compiled Qwen3-8B kernel shapes");
    require(m_.layers.size() == d_.layers, "loaded layer count mismatch");
    require(bool(m_.embed) && bool(m_.final_norm) && bool(m_.lm_head) && bool(m_.rope),
            "model missing embed, final_norm, lm_head, or rope");
    require(m_.rope->size() >= d_.rope_table_bytes(b_.max_len), "RoPE table shorter than max_len");
    require(M_ <= b_.max_m, "capture M exceeds buffers.max_m");
    const auto vars = batched_ ? kq::batch_decode_variants(M_, m_.lm_head->kind) : kq::decode_variants(m_.lm_head->kind);
    for (const std::string& v : vars) {
      std::ifstream f(kernels::path(v));
      require(bool(f), v + " is not compiled (" + kernels::path(v) + "): build with B70_QWEN3=ON");
    }
  }

  l0::Kernel& kernel(const std::string& variant, const std::string& entry, uint32_t wg) {
    auto it = step_.modules.find(variant);
    if (it == step_.modules.end()) {
      it = step_.modules.emplace(variant, std::make_unique<l0::Module>(ctx_, kernels::path(variant))).first;
    }
    step_.kernels.push_back(std::make_unique<l0::Kernel>(*it->second, entry.c_str()));
    l0::Kernel& k = *step_.kernels.back();
    k.group_size(wg);
    pending_entry_ = entry;
    pending_variant_ = variant;
    return k;
  }

  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    l0::Event* signal = nullptr;
    if (profile_) {
      // Single and batch lists replay serially, so they can reuse the same events by launch index.
      if (profile_->events.size() == step_.kernel_count)
        profile_->events.emplace_back(profile_->pool, uint32_t(step_.kernel_count));
      signal = &profile_->events[step_.kernel_count];
    }
    step_.list.launch(k, gx, gy, gz, signal);
    step_.labels.push_back((layer_ < 0 ? std::string("--") : "L" + std::to_string(layer_)) + " " + pending_entry_ +
                           " " + pending_variant_);
    pending_entry_.clear();
    ++step_.kernel_count;
  }

  void embed() {
    l0::Kernel& k = kernel(kq::embed_variant(M_), "embed_gather", kq::kEmbedWg);
    k.arg_ptr(0, b_.control.ptr());
    k.arg_ptr(1, m_.embed->ptr());
    k.arg_ptr(2, b_.resid.ptr());
    launch(k, 1, M_);
  }

  void fold(const void* partials, const std::string& variant) {
    l0::Kernel& k = kernel(variant, "prep_res_fold", kq::kNormWg);
    k.arg_ptr(0, partials ? partials : b_.partials.ptr());
    k.arg_ptr(1, b_.resid.ptr());
    k.arg_ptr(2, b_.sumsq.ptr());
    launch(k, kq::kNormG, M_);
  }

  void norm(const float* w) {
    l0::Kernel& k = kernel(kq::norm_variant(M_), "kol_norm_finish", kq::kNormWg);
    k.arg_ptr(0, b_.sumsq.ptr());
    k.arg_ptr(1, b_.resid.ptr());
    k.arg_ptr(2, w);
    k.arg_ptr(3, b_.x.ptr());
    launch(k, kq::kNormW, M_);
  }

  void linear(const loader::DeviceWeight& w, const void* x, const l0::Mem& out) {
    const model::GemvShape& s = w.shape;
    if (w.kind == model::WeightKind::Int4) {
      require(s.layout == 1, "int4 linear must be layout 1");
      require(out.size() >= size_t(s.S) * M_ * s.N * 4, "GEMV output buffer too small");
      l0::Kernel& k = kernel(kernels::gemv_variant(M_, s.K, s.N, s.S, s.layout), "gemv", 64);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, nullptr);
      k.arg_ptr(2, x);
      k.arg_ptr(3, out.ptr());
      launch(k, s.N / 64, s.S);
      return;
    }
    if (w.kind == model::WeightKind::Int8) {
      require(bool(w.scales), "int8 lm_head missing row scales");
      l0::Kernel& k = kernel(kernels::gemv_i8w_variant(M_, s.K, s.N), "gemv_i8w", kernels::kGemvI8wCols);
      k.arg_ptr(0, w.mem.ptr());
      k.arg_ptr(1, w.scales->ptr());
      k.arg_ptr(2, x);
      k.arg_ptr(3, out.ptr());
      launch(k, s.N / kernels::kGemvI8wCols);
      return;
    }
    require(w.kind == model::WeightKind::Bf16, "unexpected WeightKind");
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(s.N);
    l0::Kernel& k = kernel(kernels::gemv_bf16_variant(M_, s.K, s.N, t), "gemv_bf16", t.cols * t.ksplit);
    k.arg_ptr(0, w.mem.ptr());
    k.arg_ptr(1, x);
    k.arg_ptr(2, out.ptr());
    launch(k, s.N / t.cols);
  }

  void layer(uint32_t l) {
    const loader::Qwen3Layer& L = m_.layers[l];
    const l0::Mem& nw = *L.norms;
    void* kv_k = b_.k_layer(l, 0);
    void* kv_v = b_.v_layer(l, 0);

    // --- Attention ---
    norm(fat(nw, d_.norm_off_input()));
    linear(*L.qkv, b_.x.ptr(), b_.partials);
    if (batched_) {
      const uint64_t kv_pos_stride = uint64_t(b_.max_len);
      const uint64_t kv_elem_stride = uint64_t(b_.max_len) * d_.kv_heads * d_.head_dim;
      {
        l0::Kernel& k = kernel(kq::attn_prep_batch_variant(M_, L.qkv->shape.S), "kol_attn_prep", kq::kPrepWg);
        k.arg_ptr(0, b_.control.ptr());
        k.arg_ptr(1, b_.partials.ptr());
        k.arg_ptr(2, fat(nw, d_.norm_off_q()));
        k.arg_ptr(3, m_.rope->ptr());
        k.arg_ptr(4, b_.attn_q.ptr());
        k.arg_ptr(5, kv_k);
        k.arg_ptr(6, kv_v);
        k.arg_ptr(7, b_.slot_table.ptr());
        k.arg(8, kv_pos_stride);
        launch(k, d_.q_heads + 2 * d_.kv_heads, M_);
      }
      {
        const std::string av = kq::attn_batch_variant();
        l0::Kernel& kd = kernel(av, "kol_attn_decode", kq::kAttnWg);
        kd.arg_ptr(0, b_.control.ptr());
        kd.arg_ptr(1, b_.attn_q.ptr());
        kd.arg_ptr(2, kv_k);
        kd.arg_ptr(3, kv_v);
        kd.arg_ptr(4, b_.attn_part.ptr());
        kd.arg_ptr(5, b_.slot_table.ptr());
        kd.arg(6, kv_elem_stride);
        launch(kd, d_.kv_heads, kq::kAttnTgt, M_);

        l0::Kernel& kr = kernel(av, "kol_attn_reduce", kq::kAttnWg);
        kr.arg_ptr(0, b_.control.ptr());
        kr.arg_ptr(1, b_.attn_part.ptr());
        kr.arg_ptr(2, b_.attn_out.ptr());
        kr.arg_ptr(3, b_.slot_table.ptr());
        launch(kr, d_.q_heads, M_);
      }
    } else {
      {
        l0::Kernel& k = kernel(kq::attn_prep_variant(kM, L.qkv->shape.S), "kol_attn_prep", kq::kPrepWg);
        k.arg_ptr(0, b_.control.ptr());
        k.arg_ptr(1, b_.partials.ptr());
        k.arg_ptr(2, fat(nw, d_.norm_off_q()));
        k.arg_ptr(3, m_.rope->ptr());
        k.arg_ptr(4, b_.attn_q.ptr());
        k.arg_ptr(5, kv_k);
        k.arg_ptr(6, kv_v);
        launch(k, d_.q_heads + 2 * d_.kv_heads, kM);
      }
      {
        const std::string av = kq::attn_variant(kM);
        l0::Kernel& kd = kernel(av, "kol_attn_decode", kq::kAttnWg);
        kd.arg_ptr(0, b_.control.ptr());
        kd.arg_ptr(1, b_.attn_q.ptr());
        kd.arg_ptr(2, kv_k);
        kd.arg_ptr(3, kv_v);
        kd.arg_ptr(4, b_.attn_part.ptr());
        launch(kd, d_.kv_heads, kq::kAttnTgt);

        l0::Kernel& kr = kernel(av, "kol_attn_reduce", kq::kAttnWg);
        kr.arg_ptr(0, b_.control.ptr());
        kr.arg_ptr(1, b_.attn_part.ptr());
        kr.arg_ptr(2, b_.attn_out.ptr());
        launch(kr, d_.q_heads, kM);
      }
    }
    linear(*L.oproj, b_.attn_out.ptr(), b_.partials);
    fold(b_.partials.ptr(), kq::fold_variant(M_, L.oproj->shape.S));

    // --- Dense SwiGLU MLP ---
    norm(fat(nw, d_.norm_off_post_attn()));
    linear(*L.gate_up, b_.x.ptr(), b_.partials);
    {
      l0::Kernel& k = kernel(kq::silu_variant(M_, L.gate_up->shape.S), "prep_silu_mul", kq::kNormWg);
      k.arg_ptr(0, b_.partials.ptr());
      k.arg_ptr(1, b_.mlp_h.ptr());
      launch(k, kq::silu_groups(), M_);
    }
    linear(*L.down, b_.mlp_h.ptr(), b_.partials);
    fold(b_.partials.ptr(), kq::fold_variant(M_, L.down->shape.S));
  }

  void head() {
    norm(m_.final_norm->as<float>());
    linear(*m_.lm_head, b_.x.ptr(), b_.logits);
    {
      l0::Kernel& k = kernel(kq::argmax1_variant(M_), "argmax_stage1", kq::kArgmaxWg);
      k.arg_ptr(0, b_.logits.ptr());
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, kq::argmax_groups(), M_);
    }
    if (!batched_) {
      l0::Kernel& k = kernel(kq::argmax2_variant(), "argmax_stage2", kq::kArgmaxWg);
      k.arg_ptr(0, b_.control.ptr());
      k.arg_ptr(1, b_.argmax_part.ptr());
      launch(k, 1, 1);
    }
  }

  l0::Context& ctx_;
  const loader::Qwen3LoadedModel& m_;
  const model::Qwen3Desc& d_;
  Qwen3Buffers& b_;
  uint32_t M_ = 1;
  bool batched_ = false;
  ProfileEvents* profile_;
  CapturedStep step_;
  std::string pending_entry_, pending_variant_;
  int layer_ = -1;
};

}  // namespace

CapturedStep build_decode(l0::Context& ctx, const loader::Qwen3LoadedModel& model, Qwen3Buffers& buffers,
                          ProfileEvents* profile) {
  return Walk(ctx, model, buffers, kM, false, profile).run();
}

CapturedStep build_batch_decode(l0::Context& ctx, const loader::Qwen3LoadedModel& model, Qwen3Buffers& buffers,
                                uint32_t M, ProfileEvents* profile) {
  return Walk(ctx, model, buffers, M, true, profile).run();
}

}  // namespace runtime::qwen3
