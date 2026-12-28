#include "runtime/vision/muse_tower.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include "common/json.h"
#include "kernels/vision/vision_kernels.h"
#include "l0/cmdlist.h"
#include "l0/memory.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"

namespace runtime::vision {
namespace {

namespace kv = kernels::vision;
using prefill::arg_val;
using prefill::PtrArg;

constexpr uint32_t kChunk = 2048;
constexpr size_t kAlign = 256;
// vis_flash_attn_hd96 is compiled with RB=1, NSG=4 -> 8 * 1 * 4 = 32 query rows per work-group.
constexpr uint32_t kMuseFlashQueries = 32;

size_t up(size_t v) { return (v + kAlign - 1) / kAlign * kAlign; }
uint32_t pad32(uint32_t v) { return (v + 31) / 32 * 32; }

std::string with_slash(const std::string& dir) { return !dir.empty() && dir.back() != '/' ? dir + "/" : dir; }
bool is_muse_vision_tensor(const std::string& name) {
  return name.rfind("model.vision_tower.", 0) == 0 || name.rfind("model.vision_adapter.", 0) == 0 ||
         name.rfind("model.vision_projection.", 0) == 0;
}

struct Dims {
  uint32_t H, qkv, mlp, mw, proj, out, pd, pdk;
  explicit Dims(const MuseDesc& d)
      : H(d.hidden), qkv(3 * d.hidden), mlp(d.mlp), mw(d.out_hidden), proj(d.proj_hidden), out(d.text_hidden),
        pd(d.patch_dim()), pdk(pad32(d.patch_dim())) {}
};

struct Cut {
  size_t off = 0;
  size_t take(size_t bytes) {
    const size_t o = off;
    off += up(bytes);
    return o;
  }
};

struct Q4Off {
  size_t packed, scale, wmin;
};
struct I8Off {
  size_t weight, scale;
};
struct LayerOff {
  size_t ln1w, ln1b, ln2w, ln2b;
  Q4Off q, k, proj, fc1;
  I8Off v, fc2;
  size_t qkvb, projb, fc1b, fc2b;
};
struct WeightLayout {
  size_t embed_w, pos, inv_freq, zero, ln_pre_w, ln_pre_b, ln_post_w, ln_post_b;
  size_t ad_fc1, ad_fc2, proj_w, total;
  std::vector<LayerOff> layers;
};

WeightLayout weight_layout(const MuseDesc& d) {
  const Dims s(d);
  Cut c;
  WeightLayout w;
  w.embed_w = c.take(size_t(s.pdk) * s.H * 2);
  w.pos = c.take(size_t(d.pos_side) * d.pos_side * s.H * 2);
  w.inv_freq = c.take(size_t(d.head_dim / 4) * 4);
  w.zero = c.take(size_t(std::max({s.H, s.proj, s.out})) * 2);
  w.ln_pre_w = c.take(size_t(s.H) * 2);
  w.ln_pre_b = c.take(size_t(s.H) * 2);
  w.ln_post_w = c.take(size_t(s.H) * 2);
  w.ln_post_b = c.take(size_t(s.H) * 2);

  auto take_q4 = [&](uint32_t N, uint32_t K) -> Q4Off {
    return {c.take(size_t(N) * (K / 2)), c.take(size_t(N) * (K / 32) * 2), c.take(size_t(N) * (K / 32) * 2)};
  };
  auto take_i8 = [&](uint32_t N, uint32_t K) -> I8Off {
    return {c.take(size_t(N) * K), c.take(size_t(N) * (K / 32) * 2)};
  };

  for (uint32_t l = 0; l < d.depth; ++l) {
    LayerOff b{};
    b.ln1w = c.take(size_t(s.H) * 2);
    b.ln1b = c.take(size_t(s.H) * 2);
    b.ln2w = c.take(size_t(s.H) * 2);
    b.ln2b = c.take(size_t(s.H) * 2);
    b.q = take_q4(s.H, s.H);
    b.k = take_q4(s.H, s.H);
    b.v = take_i8(s.H, s.H);
    b.qkvb = c.take(size_t(s.qkv) * 2);
    b.proj = take_q4(s.H, s.H);
    b.projb = c.take(size_t(s.H) * 2);
    b.fc1 = take_q4(s.mlp, s.H);
    b.fc1b = c.take(size_t(s.mlp) * 2);
    b.fc2 = take_i8(s.H, s.mlp);
    b.fc2b = c.take(size_t(s.H) * 2);
    w.layers.push_back(b);
  }
  w.ad_fc1 = c.take(size_t(s.mw) * s.proj * 2);
  w.ad_fc2 = c.take(size_t(s.proj) * s.proj * 2);
  w.proj_w = c.take(size_t(s.proj) * s.out * 2);
  w.total = c.off;
  return w;
}

struct ScratchLayout {
  size_t x, xn, qkv, wslab, c, act, out, pin, interp_idx, interp_wt, win_idx, rev_idx, pos_wh, total;
  uint32_t rows_cap, chunk;
};

ScratchLayout scratch_layout(const MuseDesc& d, uint32_t max_patches) {
  const Dims s(d);
  ScratchLayout l{};
  l.rows_cap = prefill::pad256(max_patches);
  l.chunk = std::min(l.rows_cap, kChunk);
  const size_t merged_cap = prefill::pad256(max_patches / (d.merge * d.merge));
  Cut c;
  l.x = c.take(std::max(size_t(l.rows_cap) * s.H, merged_cap * s.mw) * 2);
  l.xn = c.take(size_t(l.rows_cap) * s.H * 2);
  l.qkv = c.take(size_t(3) * d.heads * l.rows_cap * d.head_dim * 2);
  l.wslab = c.take(std::max(size_t(s.H) * s.mlp, size_t(s.H) * s.qkv) * 2);
  l.c = c.take(size_t(l.chunk) * std::max({s.qkv, s.mlp, s.proj, s.out}) * 4);
  l.act = c.take(size_t(l.chunk) * std::max(s.mlp, s.proj) * 2);
  l.out = c.take(size_t(l.chunk) * s.out * 2);
  l.pin = c.take(size_t(l.chunk) * s.pdk * 2);
  l.interp_idx = c.take(size_t(max_patches) * 4 * 4);
  l.interp_wt = c.take(size_t(max_patches) * 4 * 4);
  l.win_idx = c.take(size_t(max_patches) * 4);
  l.rev_idx = c.take(size_t(max_patches) * 4);
  l.pos_wh = c.take(size_t(max_patches) * 2 * 4);
  l.total = c.off;
  return l;
}

}  // namespace

MuseDesc muse_vision_desc(const std::string& snapshot_dir) {
  const std::string path = with_slash(snapshot_dir) + "config.json";
  const common::json::Value cfg = loader::read_json(path);
  const common::json::Value* vc = cfg.is_object() ? cfg.find("vision_config") : nullptr;
  if (!vc || !vc->is_object())
    throw std::runtime_error(path + " has no vision_config: this checkpoint has no vision tower");
  const MuseDesc built;
  auto expect_num = [&](const common::json::Value& obj, const char* key, double want) {
    const auto* v = obj.find(key);
    if (!v) return;
    if (!v->is_number() || v->num() != want)
      throw std::runtime_error(path + ": " + key + " is unsupported for Muse vision kernels (expected " +
                               std::to_string(want) + ")");
  };
  if (const auto* t = vc->find("model_type"); !t || !t->is_string() || t->str() != "muse_glimmer_vision")
    throw std::runtime_error(path + ": vision_config.model_type is not muse_glimmer_vision");
  expect_num(*vc, "num_hidden_layers", built.depth);
  expect_num(*vc, "hidden_size", built.hidden);
  expect_num(*vc, "num_attention_heads", built.heads);
  expect_num(*vc, "intermediate_size", built.mlp);
  expect_num(*vc, "patch_size", built.patch);
  expect_num(*vc, "patch_temporal", built.patch_temporal);
  expect_num(*vc, "merge_size", built.merge);
  expect_num(*vc, "pos_emb_height", built.pos_side);
  expect_num(*vc, "pos_emb_width", built.pos_side);
  expect_num(cfg, "out_hidden_size", built.out_hidden);
  expect_num(cfg, "projector_hidden_size", built.proj_hidden);
  if (const auto* tc = cfg.find("text_config"); tc && tc->is_object()) {
    expect_num(*tc, "hidden_size", built.text_hidden);
  }
  // What the kernels hold as constants: the layer norm's eps (vis_ln_1536 is built with it), the exact GELU of the
  // blocks and of the adapter, and the rotary form.
  if (const auto* eps = vc->find("layer_norm_eps"); eps && (!eps->is_number() || float(eps->num()) != built.eps))
    throw std::runtime_error(path + ": vision_config.layer_norm_eps is " +
                             (eps->is_number() ? std::to_string(eps->num()) : "not a number") +
                             ", the Muse vision kernels are built for 1e-5");
  auto expect_str = [&](const common::json::Value& obj, const char* key, const char* name, const char* want) {
    const auto* v = obj.find(key);
    if (!v) return;
    if (!v->is_string() || v->str() != want)
      throw std::runtime_error(path + ": " + name + " is " + (v->is_string() ? "\"" + v->str() + "\"" : "not a string") +
                               ", the Muse vision kernels are built for \"" + want + "\"");
  };
  expect_str(*vc, "hidden_act", "vision_config.hidden_act", "gelu");
  expect_str(cfg, "projector_hidden_act", "projector_hidden_act", "gelu");
  if (const auto* rp = vc->find("rope_parameters"); rp && rp->is_object())
    expect_str(*rp, "rope_type", "vision_config.rope_parameters.rope_type", "default");
  MuseDesc d = built;
  if (const auto* tc = cfg.find("text_config"); tc && tc->is_object()) {
    if (const auto* r = tc->find("rms_norm_eps"); r && r->is_number()) d.text_rms_eps = float(r->num());
  }
  if (const auto* rp = vc->find("rope_parameters"); rp && rp->is_object()) {
    if (const auto* rt = rp->find("rope_theta"); rt && rt->is_number()) d.rope_theta = float(rt->num());
  }
  d.full_attn.assign(d.depth, false);
  const auto* lt = vc->find("layer_types");
  if (!lt || !lt->is_array() || lt->arr().size() != d.depth)
    throw std::runtime_error(path + ": vision_config.layer_types missing or wrong length");
  for (uint32_t i = 0; i < d.depth; ++i) {
    if (!lt->arr()[i].is_string()) throw std::runtime_error(path + ": vision_config.layer_types must be strings");
    const std::string& s = lt->arr()[i].str();
    if (s == "full_attention") d.full_attn[i] = true;
    else if (s == "window_attention") d.full_attn[i] = false;
    else throw std::runtime_error(path + ": unknown vision layer_type \"" + s + "\"");
  }
  return d;
}

bool has_muse_vision(const std::string& snapshot_dir) {
  const std::string dir = with_slash(snapshot_dir);
  const common::json::Value cfg = loader::read_json(dir + "config.json");
  const common::json::Value* vc = cfg.is_object() ? cfg.find("vision_config") : nullptr;
  const common::json::Value* type = vc && vc->is_object() ? vc->find("model_type") : nullptr;
  if (!type || !type->is_string() || type->str() != "muse_glimmer_vision") return false;
  if (std::ifstream(dir + "model.safetensors.index.json").good()) {
    const common::json::Value index = loader::read_json(dir + "model.safetensors.index.json");
    const common::json::Value* wm = index.is_object() ? index.find("weight_map") : nullptr;
    if (!wm || !wm->is_object()) return false;
    return std::any_of(wm->obj().begin(), wm->obj().end(),
                       [](const auto& e) { return e.first.rfind("model.vision_tower.", 0) == 0; });
  }
  const loader::SafetensorsSet set(dir, true);
  return set.tensors().count("model.vision_tower.patch_embedder.patch_embedding.weight") != 0;
}

void check_muse_vision_layout(const std::string& snapshot_dir) {
  const std::string dir = with_slash(snapshot_dir);
  const std::function<bool(const std::string&)> skip = [](const std::string& n) { return !is_muse_vision_tensor(n); };
  const loader::SafetensorsSet set(dir, skip);
  const MuseDesc d;
  const std::string block = "model.vision_tower.layers.0.";
  const auto expect = [&](const std::string& name, const char* dtype, std::vector<uint64_t> shape) {
    const auto it = set.tensors().find(block + name);
    if (it == set.tensors().end() || it->second.dtype != dtype || it->second.shape != shape)
      throw std::runtime_error(dir + ": " + block + name + " is " +
                               (it == set.tensors().end() ? "missing" : "stored as " + it->second.dtype) +
                               "; the vision tower loads the INT4 release's packed linears (4-bit affine and int8 "
                               "symmetric in groups of 32)");
  };
  expect("attn.q_proj.weight_packed", "U8", {d.hidden, d.hidden / 2});
  expect("attn.v_proj.weight", "I8", {d.hidden, d.hidden});
  expect("mlp.fc1.weight_packed", "U8", {d.mlp, d.hidden / 2});
  expect("mlp.fc2.weight", "I8", {d.hidden, d.mlp});
}

size_t weight_bytes(const MuseDesc& d) { return weight_layout(d).total; }
size_t scratch_bytes(const MuseDesc& d, uint32_t max_patches) { return scratch_layout(d, max_patches).total; }

struct MuseTower::Device {
  Device(l0::Context& ctx_, const MuseDesc& d_, uint32_t max_patches)
      : ctx(ctx_), d(d_), s(d_), wl(weight_layout(d_)), sl(scratch_layout(d_, max_patches)), cx(ctx_), kc(ctx_),
        w(ctx_, l0::MemKind::Device, wl.total), sc(ctx_, l0::MemKind::Device, sl.total),
        io(l0::CmdList::immediate(ctx_)) {}

  l0::Context& ctx;
  MuseDesc d;
  Dims s;
  WeightLayout wl;
  ScratchLayout sl;
  prefill::Context cx;
  prefill::KernelCache kc;
  l0::Mem w, sc;
  l0::CmdList io;
  std::vector<uint16_t> stage;
  MuseTower::Stages* stages = nullptr;

  uint8_t* wb(size_t off) const { return static_cast<uint8_t*>(w.ptr()) + off; }
  uint16_t* wt(size_t off) const { return reinterpret_cast<uint16_t*>(wb(off)); }
  uint8_t* sb(size_t off) const { return static_cast<uint8_t*>(sc.ptr()) + off; }
  uint16_t* sp(size_t off) const { return reinterpret_cast<uint16_t*>(sb(off)); }
  float* cbuf() const { return reinterpret_cast<float*>(sb(sl.c)); }

  void load(const std::string& dir) {
    const std::string snap = with_slash(dir);
    const std::function<bool(const std::string&)> skip = [](const std::string& n) { return !is_muse_vision_tensor(n); };
    const loader::SafetensorsSet set(snap, skip);

    auto find_raw = [&](const std::string& name, const char* dtype, std::vector<uint64_t> shape) -> const void* {
      const auto it = set.tensors().find(name);
      if (it == set.tensors().end()) throw std::runtime_error("muse vision tower: missing tensor " + name);
      if (it->second.dtype != dtype || it->second.shape != shape)
        throw std::runtime_error("muse vision tower: wrong dtype/shape for " + name);
      return set.data(it->second);
    };

    auto copy_raw = [&](const std::string& name, const char* dtype, std::vector<uint64_t> shape, size_t off,
                        size_t bytes) { io.copy(wb(off), find_raw(name, dtype, shape), bytes); };

    std::vector<uint16_t> buf;
    auto copy_bf16_transposed = [&](const std::string& name, uint32_t N, uint32_t K, uint32_t Kp, size_t off) {
      const uint16_t* src = static_cast<const uint16_t*>(find_raw(name, "BF16", {N, K}));
      buf.assign(size_t(Kp) * N, 0);
      for (uint32_t n0 = 0; n0 < N; n0 += 64)
        for (uint32_t k0 = 0; k0 < K; k0 += 64)
          for (uint32_t n = n0; n < std::min(n0 + 64, N); ++n)
            for (uint32_t k = k0; k < std::min(k0 + 64, K); ++k)
              buf[size_t(k) * N + n] = src[size_t(n) * K + k];
      io.copy(wt(off), buf.data(), buf.size() * 2);
    };

    auto load_q4 = [&](const std::string& prefix, uint32_t N, uint32_t K, const Q4Off& o) {
      copy_raw(prefix + ".weight_packed", "U8", {N, K / 2}, o.packed, size_t(N) * (K / 2));
      copy_raw(prefix + ".weight_scale", "F16", {N, K / 32}, o.scale, size_t(N) * (K / 32) * 2);
      copy_raw(prefix + ".weight_min", "F16", {N, K / 32}, o.wmin, size_t(N) * (K / 32) * 2);
    };
    auto load_i8 = [&](const std::string& prefix, uint32_t N, uint32_t K, const I8Off& o) {
      copy_raw(prefix + ".weight", "I8", {N, K}, o.weight, size_t(N) * K);
      copy_raw(prefix + ".weight_scale", "F16", {N, K / 32}, o.scale, size_t(N) * (K / 32) * 2);
    };

    copy_bf16_transposed("model.vision_tower.patch_embedder.patch_embedding.weight", s.H, s.pd, s.pdk, wl.embed_w);
    copy_raw("model.vision_tower.patch_embedder.position_embedding_table.weight", "BF16",
             {uint64_t(d.pos_side) * d.pos_side, s.H}, wl.pos, size_t(d.pos_side) * d.pos_side * s.H * 2);

    std::vector<float> inv(d.head_dim / 4);
    for (uint32_t i = 0; i < inv.size(); ++i)
      inv[i] = 1.0f / std::pow(d.rope_theta, float(2 * i) / float(d.head_dim / 2));
    io.copy(wb(wl.inv_freq), inv.data(), inv.size() * 4);

    buf.assign(std::max({s.H, s.proj, s.out}), 0);
    io.copy(wt(wl.zero), buf.data(), buf.size() * 2);

    copy_raw("model.vision_tower.ln_pre.weight", "BF16", {s.H}, wl.ln_pre_w, size_t(s.H) * 2);
    copy_raw("model.vision_tower.ln_pre.bias", "BF16", {s.H}, wl.ln_pre_b, size_t(s.H) * 2);
    copy_raw("model.vision_tower.ln_post.weight", "BF16", {s.H}, wl.ln_post_w, size_t(s.H) * 2);
    copy_raw("model.vision_tower.ln_post.bias", "BF16", {s.H}, wl.ln_post_b, size_t(s.H) * 2);

    for (uint32_t l = 0; l < d.depth; ++l) {
      const std::string p = "model.vision_tower.layers." + std::to_string(l) + ".";
      const LayerOff& b = wl.layers[l];
      copy_raw(p + "norm1.weight", "BF16", {s.H}, b.ln1w, size_t(s.H) * 2);
      copy_raw(p + "norm1.bias", "BF16", {s.H}, b.ln1b, size_t(s.H) * 2);
      copy_raw(p + "norm2.weight", "BF16", {s.H}, b.ln2w, size_t(s.H) * 2);
      copy_raw(p + "norm2.bias", "BF16", {s.H}, b.ln2b, size_t(s.H) * 2);
      load_q4(p + "attn.q_proj", s.H, s.H, b.q);
      load_q4(p + "attn.k_proj", s.H, s.H, b.k);
      load_i8(p + "attn.v_proj", s.H, s.H, b.v);
      buf.resize(s.qkv);
      std::memcpy(buf.data() + 0 * s.H, find_raw(p + "attn.q_proj.bias", "BF16", {s.H}), size_t(s.H) * 2);
      std::memcpy(buf.data() + 1 * s.H, find_raw(p + "attn.k_proj.bias", "BF16", {s.H}), size_t(s.H) * 2);
      std::memcpy(buf.data() + 2 * s.H, find_raw(p + "attn.v_proj.bias", "BF16", {s.H}), size_t(s.H) * 2);
      io.copy(wt(b.qkvb), buf.data(), size_t(s.qkv) * 2);
      load_q4(p + "attn.proj", s.H, s.H, b.proj);
      copy_raw(p + "attn.proj.bias", "BF16", {s.H}, b.projb, size_t(s.H) * 2);
      load_q4(p + "mlp.fc1", s.mlp, s.H, b.fc1);
      copy_raw(p + "mlp.fc1.bias", "BF16", {s.mlp}, b.fc1b, size_t(s.mlp) * 2);
      load_i8(p + "mlp.fc2", s.H, s.mlp, b.fc2);
      copy_raw(p + "mlp.fc2.bias", "BF16", {s.H}, b.fc2b, size_t(s.H) * 2);
    }

    copy_bf16_transposed("model.vision_adapter.fc1.weight", s.proj, s.mw, s.mw, wl.ad_fc1);
    copy_bf16_transposed("model.vision_adapter.fc2.weight", s.proj, s.proj, s.proj, wl.ad_fc2);
    copy_bf16_transposed("model.vision_projection.weight", s.out, s.proj, s.proj, wl.proj_w);
  }

  void dequant_q4(const Q4Off& o, uint32_t N, uint32_t K, uint32_t n_off, uint32_t ld_n) {
    cx.launch(kc("vis_muse", "muse_vis_dequant_q4"), N / 32, K / 32, 1,
              {PtrArg(wb(o.packed)), PtrArg(wb(o.scale)), PtrArg(wb(o.wmin)), PtrArg(sp(sl.wslab)), arg_val(N),
               arg_val(K), arg_val(n_off), arg_val(ld_n)});
  }
  void dequant_i8(const I8Off& o, uint32_t N, uint32_t K, uint32_t n_off, uint32_t ld_n) {
    cx.launch(kc("vis_muse", "muse_vis_dequant_i8"), N / 32, K / 32, 1,
              {PtrArg(wb(o.weight)), PtrArg(wb(o.scale)), PtrArg(sp(sl.wslab)), arg_val(N), arg_val(K), arg_val(n_off),
               arg_val(ld_n)});
  }
  void gemm(const uint16_t* A, uint32_t lda, uint32_t rows, uint32_t K, const uint16_t* W, uint32_t N) {
    prefill::gemm_l0(cx, kc, prefill::GemmBatch{rows, K, N, 1, lda, N, N, 0, 0, 0}, A, W, cbuf(), /*transB=*/false);
  }
  void epi(kv::Epi e, uint32_t rows, uint32_t ldc, const uint16_t* bias, uint16_t* y, uint32_t ldy, uint32_t ncols) {
    cx.launch(kc(kv::epi_variant(e), "vis_epi"), rows, 1, 1,
              {PtrArg(cbuf()), arg_val(ldc), PtrArg(bias), PtrArg(y), arg_val(ldy), arg_val(ncols)});
  }
  void norm(const uint16_t* x, uint16_t* y, size_t w_off, size_t b_off, uint32_t rows) {
    cx.launch(kc("vis_ln_1536", "vis_ln"), rows, 1, 1, {PtrArg(x), PtrArg(wt(w_off)), PtrArg(wt(b_off)), PtrArg(y)});
  }

  void run(const uint16_t* patches, uint32_t grid_h, uint32_t grid_w, uint16_t* out) {
    const uint32_t n = grid_h * grid_w;
    const uint32_t H = s.H, ch = sl.chunk;
    uint16_t* x = sp(sl.x);
    uint16_t* xn = sp(sl.xn);
    uint16_t* qkv = sp(sl.qkv);
    uint16_t* wslab = sp(sl.wslab);
    uint16_t* act = sp(sl.act);
    uint16_t* feat = sp(sl.out);
    uint16_t* pin = sp(sl.pin);

    // 1. Precompute position-embedding bilinear interpolation taps (grid_thw[:, [0, 2, 1]], align_corners=False,
    // padding="zeros"), 32x32 window reorder indices, and 2D RoPE (w+1, h+1) coords in window order.
    std::vector<uint32_t> interp_idx(size_t(n) * 4);
    std::vector<float> interp_wt(size_t(n) * 4);
    const int32_t side = int32_t(d.pos_side);
    for (uint32_t within = 0; within < n; ++within) {
      const uint32_t row = within / grid_h;
      const uint32_t col = within % grid_h;
      const float src_h = (float(row) + 0.5f) * float(side) / float(grid_w) - 0.5f;
      const float src_w = (float(col) + 0.5f) * float(side) / float(grid_h) - 0.5f;
      const int32_t fl_h = int32_t(std::floor(src_h));
      const int32_t fl_w = int32_t(std::floor(src_w));
      uint32_t th[2], tw[2];
      float wh[2], ww[2];
      for (int o = 0; o < 2; ++o) {
        const int32_t rh = fl_h + o;
        const int32_t rw = fl_w + o;
        th[o] = uint32_t(std::clamp(rh, 0, side - 1));
        tw[o] = uint32_t(std::clamp(rw, 0, side - 1));
        wh[o] = (rh >= 0 && rh < side) ? std::max(0.0f, 1.0f - std::abs(src_h - float(rh))) : 0.0f;
        ww[o] = (rw >= 0 && rw < side) ? std::max(0.0f, 1.0f - std::abs(src_w - float(rw))) : 0.0f;
      }
      for (int a = 0; a < 2; ++a)
        for (int b = 0; b < 2; ++b) {
          interp_idx[size_t(within) * 4 + a * 2 + b] = th[a] * uint32_t(side) + tw[b];
          interp_wt[size_t(within) * 4 + a * 2 + b] = wh[a] * ww[b];
        }
    }

    const uint32_t win = d.pos_side;  // 32 patches per window side
    const uint32_t nwh = (grid_h + win - 1) / win;
    const uint32_t nww = (grid_w + win - 1) / win;
    std::vector<uint32_t> win_idx;
    win_idx.reserve(n);
    std::vector<uint32_t> rev_idx(n);
    std::vector<uint32_t> cu_win = {0};
    for (uint32_t wy = 0; wy < nwh; ++wy) {
      for (uint32_t wx = 0; wx < nww; ++wx) {
        uint32_t cnt = 0;
        for (uint32_t dy = 0; dy < win; ++dy) {
          const uint32_t h = wy * win + dy;
          if (h >= grid_h) break;
          for (uint32_t dx = 0; dx < win; ++dx) {
            const uint32_t w_i = wx * win + dx;
            if (w_i >= grid_w) break;
            const uint32_t orig = h * grid_w + w_i;
            rev_idx[orig] = uint32_t(win_idx.size());
            win_idx.push_back(orig);
            ++cnt;
          }
        }
        if (cnt > 0) cu_win.push_back(cu_win.back() + cnt);
      }
    }
    std::vector<uint32_t> pos_wh(size_t(n) * 2);
    for (uint32_t p = 0; p < n; ++p) {
      const uint32_t orig = win_idx[p];
      pos_wh[size_t(p) * 2 + 0] = (orig % grid_w) + 1;
      pos_wh[size_t(p) * 2 + 1] = (orig / grid_w) + 1;
    }

    // a stage's rows off the card; `window`: they are in window order, kept in raster order
    const auto keep = [&](std::vector<uint16_t>& to, const uint16_t* from, size_t rows, size_t width, bool window) {
      std::vector<uint16_t> v(rows * width);
      cx.wait();
      io.copy(v.data(), from, v.size() * 2);
      if (!window) {
        to = std::move(v);
        return;
      }
      to.resize(v.size());
      for (size_t p = 0; p < rows; ++p) std::memcpy(&to[size_t(win_idx[p]) * width], &v[p * width], width * 2);
    };

    cx.wait();
    io.copy(sb(sl.interp_idx), interp_idx.data(), interp_idx.size() * 4);
    io.copy(sb(sl.interp_wt), interp_wt.data(), interp_wt.size() * 4);
    io.copy(sb(sl.win_idx), win_idx.data(), win_idx.size() * 4);
    io.copy(sb(sl.rev_idx), rev_idx.data(), rev_idx.size() * 4);
    io.copy(sb(sl.pos_wh), pos_wh.data(), pos_wh.size() * 4);

    // 2. Patch embedding + interpolated position embedding -> x (raster order).
    stage.resize(size_t(std::min(ch, n)) * s.pdk);
    for (uint32_t r0 = 0; r0 < n; r0 += ch) {
      const uint32_t r = std::min(ch, n - r0);
      for (uint32_t i = 0; i < r; ++i) {
        uint16_t* row = &stage[size_t(i) * s.pdk];
        std::memcpy(row, patches + size_t(r0 + i) * s.pd, size_t(s.pd) * 2);
        std::memset(row + s.pd, 0, size_t(s.pdk - s.pd) * 2);
      }
      cx.wait();
      io.copy(pin, stage.data(), size_t(r) * s.pdk * 2);
      gemm(pin, s.pdk, r, s.pdk, wt(wl.embed_w), H);
      cx.launch(kc("vis_muse", "muse_vis_pos_embed"), r, 1, 1,
                {PtrArg(cbuf()), arg_val(H), PtrArg(wt(wl.pos)), PtrArg(sb(sl.interp_idx)), PtrArg(sb(sl.interp_wt)),
                 PtrArg(x), arg_val(r0)});
    }

    // 3. ln_pre (x -> xn) then gather into window order (xn -> x).
    norm(x, xn, wl.ln_pre_w, wl.ln_pre_b, n);
    if (stages) keep(stages->embed, xn, n, H, false);
    cx.launch(kc("vis_muse", "muse_vis_gather"), n, 1, 1, {PtrArg(xn), PtrArg(sb(sl.win_idx)), PtrArg(x)});

    // 4. 50 Vision Encoder layers in window order.
    const float scale_log2 = float(1.0 / std::sqrt(double(d.head_dim)) * 1.4426950408889634);
    for (uint32_t l = 0; l < d.depth; ++l) {
      const LayerOff& b = wl.layers[l];
      norm(x, xn, b.ln1w, b.ln1b, n);

      // Dequantize q, k (int4_affine) and v (int8_symmetric) into fused [1536, 4608] wslab.
      dequant_q4(b.q, H, H, 0, s.qkv);
      dequant_q4(b.k, H, H, H, s.qkv);
      dequant_i8(b.v, H, H, 2 * H, s.qkv);
      for (uint32_t r0 = 0; r0 < n; r0 += ch) {
        const uint32_t r = std::min(ch, n - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wslab, s.qkv);
        cx.launch(kc("vis_muse", "muse_vis_qkv_rope"), r, 1, 1,
                  {PtrArg(cbuf()), arg_val(s.qkv), PtrArg(wt(b.qkvb)), PtrArg(wb(wl.inv_freq)), PtrArg(sb(sl.pos_wh)),
                   PtrArg(qkv), arg_val(r0), arg_val(sl.rows_cap)});
      }

      // Bidirectional flash attention: one segment [0, n) on full layers, cu_win segments on window layers.
      l0::Kernel& fa = kc("vis_flash_attn_hd96", "vis_flash_attn");
      if (d.full_attn[l]) {
        cx.launch(fa, (n + kMuseFlashQueries - 1) / kMuseFlashQueries, d.heads, 1,
                  {PtrArg(qkv), PtrArg(xn), arg_val(0u), arg_val(n), arg_val(sl.rows_cap), arg_val(scale_log2)});
      } else {
        for (size_t seg = 0; seg + 1 < cu_win.size(); ++seg) {
          const uint32_t seg0 = cu_win[seg];
          const uint32_t seglen = cu_win[seg + 1] - seg0;
          cx.launch(fa, (seglen + kMuseFlashQueries - 1) / kMuseFlashQueries, d.heads, 1,
                    {PtrArg(qkv), PtrArg(xn), arg_val(seg0), arg_val(seglen), arg_val(sl.rows_cap),
                     arg_val(scale_log2)});
        }
      }

      // Attention output projection + residual add.
      dequant_q4(b.proj, H, H, 0, H);
      for (uint32_t r0 = 0; r0 < n; r0 += ch) {
        const uint32_t r = std::min(ch, n - r0);
        gemm(xn + size_t(r0) * H, H, r, H, wslab, H);
        epi(kv::Epi::Resid, r, H, wt(b.projb), x + size_t(r0) * H, H, H);
      }

      // MLP: norm2 -> fc1 (int4) + GELU -> fc2 (int8) + residual add.
      norm(x, xn, b.ln2w, b.ln2b, n);
      dequant_q4(b.fc1, s.mlp, H, 0, s.mlp);
      if (n <= ch) {
        // Single-chunk fast path: keep fc1/fc2 dequant once without looping.
        gemm(xn, H, n, H, wslab, s.mlp);
        epi(kv::Epi::GeluErf, n, s.mlp, wt(b.fc1b), act, s.mlp, s.mlp);
        dequant_i8(b.fc2, H, s.mlp, 0, H);
        gemm(act, s.mlp, n, s.mlp, wslab, H);
        epi(kv::Epi::Resid, n, H, wt(b.fc2b), x, H, H);
      } else {
        // Multi-chunk: dequant fc1 and fc2 per chunk (27.5 MB dequant is ~0.06 ms, negligible vs GEMMs).
        for (uint32_t r0 = 0; r0 < n; r0 += ch) {
          const uint32_t r = std::min(ch, n - r0);
          if (r0 > 0) dequant_q4(b.fc1, s.mlp, H, 0, s.mlp);
          gemm(xn + size_t(r0) * H, H, r, H, wslab, s.mlp);
          epi(kv::Epi::GeluErf, r, s.mlp, wt(b.fc1b), act, s.mlp, s.mlp);
          dequant_i8(b.fc2, H, s.mlp, 0, H);
          gemm(act, s.mlp, r, s.mlp, wslab, H);
          epi(kv::Epi::Resid, r, H, wt(b.fc2b), x + size_t(r0) * H, H, H);
        }
      }
      if (stages && l == 0) keep(stages->block0, x, n, H, true);
      for (uint32_t i = 0; stages && i < 4; ++i)
        if (l == MuseTower::Stages::kMid[i]) keep(stages->mid[i], x, n, H, true);
      if (stages && l + 1 == d.depth) keep(stages->last, x, n, H, true);
    }

    // 5. Reverse window gather (x -> xn), ln_post (xn -> qkv), pixel_shuffle (qkv -> x, which is sized for
    // pad256(tokens) * 6144 bf16).
    cx.launch(kc("vis_muse", "muse_vis_gather"), n, 1, 1, {PtrArg(x), PtrArg(sb(sl.rev_idx)), PtrArg(xn)});
    norm(xn, qkv, wl.ln_post_w, wl.ln_post_b, n);
    const uint32_t tokens = n / (d.merge * d.merge);
    cx.launch(kc("vis_muse", "muse_vis_pixel_shuffle"), tokens, 1, 1, {PtrArg(qkv), PtrArg(x), arg_val(grid_w)});
    if (stages) keep(stages->tower, x, tokens, s.mw, false);

    // 6. vision_adapter (fc1 + GELU -> fc2 + GELU) -> vision_projection -> perception_emb_norm (RMSNorm eps 1e-5).
    for (uint32_t m0 = 0; m0 < tokens; m0 += ch) {
      const uint32_t r = std::min(ch, tokens - m0);
      gemm(x + size_t(m0) * s.mw, s.mw, r, s.mw, wt(wl.ad_fc1), s.proj);
      epi(kv::Epi::GeluErf, r, s.proj, wt(wl.zero), act, s.proj, s.proj);
      gemm(act, s.proj, r, s.proj, wt(wl.ad_fc2), s.proj);
      epi(kv::Epi::GeluErf, r, s.proj, wt(wl.zero), act, s.proj, s.proj);
      gemm(act, s.proj, r, s.proj, wt(wl.proj_w), s.out);
      cx.launch(kc("vis_muse", "muse_vis_rms_norm"), r, 1, 1,
                {PtrArg(cbuf()), arg_val(s.out), PtrArg(feat), arg_val(s.out), arg_val(d.text_rms_eps)});
      cx.wait();
      io.copy(out + size_t(m0) * s.out, feat, size_t(r) * s.out * 2);
    }
  }
};

MuseTower::MuseTower(l0::Context& ctx, const std::string& snapshot_dir, const MuseDesc& d,
                                 uint32_t max_patches)
    : max_patches_(max_patches) {
  if (max_patches == 0 || max_patches % (d.merge * d.merge) != 0)
    throw std::runtime_error("muse vision tower: max_patches must be a positive multiple of 4");
  dev_ = std::make_unique<Device>(ctx, d, max_patches);
  dev_->load(snapshot_dir);
}

MuseTower::~MuseTower() = default;

void MuseTower::capture(Stages* stages) { dev_->stages = stages; }

void MuseTower::encode(const uint16_t* patches, uint32_t grid_t, uint32_t grid_h, uint32_t grid_w,
                             uint16_t* out) {
  if (grid_t != 1) throw std::runtime_error("muse vision tower: expected grid_t == 1, got " + std::to_string(grid_t));
  if (grid_h == 0 || grid_w == 0 || (grid_h % dev_->d.merge) != 0 || (grid_w % dev_->d.merge) != 0)
    throw std::runtime_error("muse vision tower: grid_h and grid_w must be positive multiples of merge_size");
  const uint64_t n = uint64_t(grid_h) * grid_w;
  if (n > max_patches_)
    throw std::runtime_error("muse vision tower: image has " + std::to_string(n) + " patches, max_patches is " +
                             std::to_string(max_patches_));
  const auto t0 = std::chrono::steady_clock::now();
  dev_->run(patches, grid_h, grid_w, out);
  last_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

size_t MuseTower::device_bytes() const { return dev_->w.size() + dev_->sc.size(); }

}  // namespace runtime::vision
