#include "loader/qwen3_repack.h"

#include <cmath>
#include <cstring>
#include <stdexcept>

#include "common/bf16.h"
#include "common/repack.h"
#include "loader/qwen3_layout.h"

namespace loader {
namespace {

using model::Qwen3Desc;
using model::WeightKind;

const char* const kAttnParts[] = {"q_proj", "k_proj", "v_proj", "o_proj"};
const char* const kMlpParts[] = {"gate_proj", "up_proj", "down_proj"};

void add_int4(std::vector<std::string>& v, const std::string& base) {
  v.push_back(base + ".qweight");
  v.push_back(base + ".scales");
  v.push_back(base + ".qzeros");
}

}  // namespace

WeightKind qwen3_lm_head_kind(const SafetensorsSet& st) {
  const auto& ts = st.tensors();
  if (ts.contains("lm_head.qweight")) return WeightKind::Int4;
  if (ts.contains("lm_head.weight")) return WeightKind::Bf16;
  throw std::runtime_error("load_qwen3: checkpoint has neither lm_head.qweight nor lm_head.weight");
}

std::vector<std::string> qwen3_expected_names(const Qwen3Desc& d, WeightKind lm_kind) {
  std::vector<std::string> v = {"model.embed_tokens.weight", "model.norm.weight"};
  if (lm_kind == WeightKind::Int4)
    add_int4(v, "lm_head");
  else
    v.push_back("lm_head.weight");
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string p = Qwen3Desc::layer_prefix(l);
    v.push_back(p + "input_layernorm.weight");
    v.push_back(p + "post_attention_layernorm.weight");
    for (const char* n : kAttnParts) add_int4(v, p + "self_attn." + n);
    v.push_back(p + "self_attn.q_norm.weight");
    v.push_back(p + "self_attn.k_norm.weight");
    for (const char* n : kMlpParts) add_int4(v, p + "mlp." + n);
  }
  return v;
}

std::vector<float> qwen3_rope_table(const Qwen3Desc& d, uint32_t max_len) {
  const uint32_t half = d.head_dim / 2;
  std::vector<float> inv(half);
  for (uint32_t i = 0; i < half; ++i)
    inv[i] = 1.0f / std::pow(float(d.rope_theta), float(2 * i) / float(d.head_dim));
  std::vector<float> out(size_t(max_len) * 2 * half);
  for (uint32_t p = 0; p < max_len; ++p) {
    float* dst = out.data() + size_t(p) * 2 * half;
    for (uint32_t i = 0; i < half; ++i) {
      const float ang = float(p) * inv[i];
      dst[i] = common::bf16_to_f32(common::f32_to_bf16(std::cos(ang)));
      dst[half + i] = common::bf16_to_f32(common::f32_to_bf16(std::sin(ang)));
    }
  }
  return out;
}

Qwen3Checkpoint::Qwen3Checkpoint(const Qwen3Desc& d, const SafetensorsSet& set) : d_(d), set_(set) {}

void Qwen3Checkpoint::check_names() const {
  const std::vector<std::string> exp = qwen3_expected_names(d_, d_.lm_head_kind);
  const std::set<std::string> all(exp.begin(), exp.end());
  std::string bad;
  size_t n_bad = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (all.contains(name)) continue;
    if (name.ends_with(".g_idx") && all.contains(name.substr(0, name.size() - 6) + ".qweight")) continue;
    if (n_bad++ < 5) bad += (bad.empty() ? "" : ", ") + name;
  }
  if (n_bad != 0)
    throw std::runtime_error("load_qwen3: checkpoint has " + std::to_string(n_bad) + " unexpected tensor(s): " +
                             bad + (n_bad > 5 ? ", ..." : ""));
  for (const std::string& name : exp) {
    if (name.ends_with(".qzeros")) continue;
    if (!set_.tensors().contains(name))
      throw std::runtime_error("load_qwen3: checkpoint is missing tensor '" + name + "'");
  }
}

LinearSrc Qwen3Checkpoint::int4(const std::string& prefix, uint32_t K, uint32_t N) {
  LinearSrc s = LinearSrc::classify(set_, prefix);
  if (s.kind != WKind::Int4 || s.packing != Int4Packing::Gptq)
    throw std::runtime_error("load_qwen3: '" + prefix + "' is not an int4 GPTQ linear (auto_round:auto_gptq)");
  if (s.K != K || s.N != N)
    throw std::runtime_error("load_qwen3: '" + prefix + "' is K=" + std::to_string(s.K) + " N=" +
                             std::to_string(s.N) + ", expected K=" + std::to_string(K) + " N=" + std::to_string(N));
  for (const std::string& suffix : s.suffixes()) consumed_.insert(prefix + suffix);
  return s;
}

TensorInfo Qwen3Checkpoint::take(const std::string& name, uint64_t elems) {
  auto it = set_.tensors().find(name);
  if (it == set_.tensors().end()) throw std::runtime_error("load_qwen3: missing tensor '" + name + "'");
  const TensorInfo t = it->second;
  if (t.dtype != "BF16")
    throw std::runtime_error("load_qwen3: '" + name + "' is " + t.dtype + ", expected BF16");
  uint64_t n = 1;
  for (uint64_t x : t.shape) {
    if (x != 0 && n > elems / x)
      throw std::runtime_error("load_qwen3: '" + name + "' shape overflows expected element count " +
                               std::to_string(elems));
    n *= x;
  }
  if (n != elems)
    throw std::runtime_error("load_qwen3: '" + name + "' has " + std::to_string(n) + " elements, expected " +
                             std::to_string(elems));
  if (set_.bytes(t) != elems * 2)
    throw std::runtime_error("load_qwen3: '" + name + "' has " + std::to_string(set_.bytes(t)) +
                             " bytes, expected " + std::to_string(elems * 2));
  consumed_.insert(name);
  return t;
}

void Qwen3Checkpoint::widen(const TensorInfo& t, float* dst) const {
  const uint8_t* p = set_.data(t);
  check_align(p, 2, "a bf16 tensor");
  const auto* w = reinterpret_cast<const uint16_t*>(p);
  const size_t n = set_.bytes(t) / 2;
  for (size_t i = 0; i < n; ++i) dst[i] = common::bf16_to_f32(w[i]);
}

void Qwen3Checkpoint::repack_layer(uint32_t layer, Qwen3HostLayer& out) {
  if (layer >= d_.layers)
    throw std::out_of_range("load_qwen3: layer " + std::to_string(layer) + " of " + std::to_string(d_.layers));
  const std::string lp = Qwen3Desc::layer_prefix(layer);
  const uint32_t H = d_.hidden, I = d_.intermediate;
  out.src_int4_bytes = out.src_bf16_bytes = 0;

  // q || k || v (Concat, Layout 1)
  {
    const LinearSrc q = int4(lp + "self_attn.q_proj", H, d_.q_n());
    const LinearSrc k = int4(lp + "self_attn.k_proj", H, d_.kv_n());
    const LinearSrc v = int4(lp + "self_attn.v_proj", H, d_.kv_n());
    out.src_int4_bytes += int4_src_bytes(q) + int4_src_bytes(k) + int4_src_bytes(v);
    std::vector<common::Part> parts = {{q.qweight, q.scales, q.N},
                                       {k.qweight, k.scales, k.N},
                                       {v.qweight, v.scales, v.N}};
    out.qkv_tiles.resize(size_t(d_.qkv_n() / 16) * (H / 64) * 136);
    common::repack_int4_layout1_cols(H, d_.qkv_n(), common::cols_concat(parts), out.qkv_tiles.data());
  }
  // o_proj (Single, Layout 1)
  {
    const LinearSrc o = int4(lp + "self_attn.o_proj", d_.q_n(), H);
    out.src_int4_bytes += int4_src_bytes(o);
    out.oproj_tiles.resize(size_t(H / 16) * (d_.q_n() / 64) * 136);
    common::repack_int4_layout1(o.qweight, o.scales, d_.q_n(), H, out.oproj_tiles.data());
  }
  // gate || up (Interleave16, Layout 1)
  {
    const LinearSrc g = int4(lp + "mlp.gate_proj", H, I);
    const LinearSrc u = int4(lp + "mlp.up_proj", H, I);
    out.src_int4_bytes += int4_src_bytes(g) + int4_src_bytes(u);
    out.gate_up_tiles.resize(size_t(d_.gate_up_n() / 16) * (H / 64) * 136);
    common::repack_int4_layout1_cols(H, d_.gate_up_n(),
                                     common::cols_interleave16({g.qweight, g.scales, g.N}, {u.qweight, u.scales, u.N}),
                                     out.gate_up_tiles.data());
  }
  // down_proj (Single, Layout 1)
  {
    const LinearSrc dn = int4(lp + "mlp.down_proj", I, H);
    out.src_int4_bytes += int4_src_bytes(dn);
    out.down_tiles.resize(size_t(H / 16) * (I / 64) * 136);
    common::repack_int4_layout1(dn.qweight, dn.scales, I, H, out.down_tiles.data());
  }
  // Norms (plain w)
  out.norms.assign(d_.norm_floats(), 0.0f);
  widen(take(lp + "input_layernorm.weight", H), out.norms.data() + d_.norm_off_input());
  widen(take(lp + "post_attention_layernorm.weight", H), out.norms.data() + d_.norm_off_post_attn());
  widen(take(lp + "self_attn.q_norm.weight", d_.head_dim), out.norms.data() + d_.norm_off_q());
  widen(take(lp + "self_attn.k_norm.weight", d_.head_dim), out.norms.data() + d_.norm_off_k());
  out.src_bf16_bytes += size_t(d_.norm_floats()) * 2;
}

const uint16_t* Qwen3Checkpoint::embed() {
  const TensorInfo t = take("model.embed_tokens.weight", uint64_t(d_.vocab) * d_.hidden);
  const uint8_t* p = set_.data(t);
  check_align(p, 2, "model.embed_tokens.weight");
  return reinterpret_cast<const uint16_t*>(p);
}

std::vector<float> Qwen3Checkpoint::final_norm() {
  std::vector<float> out(d_.hidden);
  widen(take("model.norm.weight", d_.hidden), out.data());
  return out;
}

const uint16_t* Qwen3Checkpoint::lm_head_bf16() {
  const TensorInfo t = take("lm_head.weight", uint64_t(d_.vocab) * d_.hidden);
  const uint8_t* p = set_.data(t);
  check_align(p, 2, "lm_head.weight");
  return reinterpret_cast<const uint16_t*>(p);
}

size_t Qwen3Checkpoint::skip_layers_from(uint32_t from) {
  size_t n = 0;
  for (uint32_t l = from; l < d_.layers; ++l) {
    const std::string p = Qwen3Desc::layer_prefix(l);
    for (const auto& [name, _] : set_.tensors()) {
      if (name.starts_with(p) && consumed_.insert(name).second) ++n;
    }
  }
  return n;
}

size_t Qwen3Checkpoint::unconsumed(std::string* names) const {
  size_t n = 0;
  for (const auto& [name, _] : set_.tensors()) {
    if (consumed_.contains(name)) continue;
    if (name.ends_with(".qzeros") || name.ends_with(".g_idx")) continue;
    if (names && n < 5) *names += (names->empty() ? "" : ", ") + name;
    ++n;
  }
  return n;
}

}  // namespace loader
