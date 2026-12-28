#include "loader/muse15_repack.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "loader/quant.h"

namespace loader {
namespace {

using model::Muse15Desc;
using model::MuseLinear;
using model::MuseLinearId;

const char* const kText = "model.language_model.";
const char* const kNorms[] = {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                              "post_feedforward_layernorm"};
const char* const kPacked[] = {".weight_packed", ".weight_scale", ".weight_offset"};

void add_packed(std::vector<std::string>& v, const std::string& base) {
  for (const char* s : kPacked) v.push_back(base + s);
}

}  // namespace

std::vector<std::string> muse_expected_names(const Muse15Desc& d) {
  std::vector<std::string> v;
  add_packed(v, std::string(kText) + "embed_tokens");
  add_packed(v, "lm_head");
  v.push_back(std::string(kText) + "norm.weight");
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string p = Muse15Desc::layer_prefix(l);
    for (MuseLinearId id : d.layer_linears())
      for (const std::string& part : d.linear(id).parts) add_packed(v, p + part);
    for (const char* n : kNorms) v.push_back(p + n + ".weight");
  }
  return v;
}

bool muse_is_vision_name(const std::string& name) { return name.starts_with("model.vision_"); }

std::vector<float> muse_rope_table(const Muse15Desc& d, uint32_t max_len) {
  const uint32_t half = d.head_dim / 2;
  std::vector<float> inv(half), t(size_t(max_len) * 2 * half);
  for (uint32_t i = 0; i < half; ++i)
    inv[i] = 1.0f / std::pow(float(d.rope_theta), float(2 * i) / float(d.head_dim));
  auto fill = [&](uint32_t p0, uint32_t p1) {
    for (uint32_t p = p0; p < p1; ++p)
      for (uint32_t i = 0; i < half; ++i) {
        const float ang = float(p) * inv[i];
        t[(size_t(p) * 2 + 0) * half + i] = float(std::cos(double(ang)));
        t[(size_t(p) * 2 + 1) * half + i] = float(std::sin(double(ang)));
      }
  };
  const unsigned nt = max_len >= 16384u ? std::min(8u, std::max(1u, std::thread::hardware_concurrency())) : 1u;
  if (nt == 1u) {
    fill(0, max_len);
    return t;
  }
  const uint32_t step = (max_len + nt - 1u) / nt;
  std::vector<std::thread> pool;
  pool.reserve(nt - 1u);
  for (unsigned k = 1; k < nt; ++k) {
    const uint32_t lo = k * step, hi = std::min(max_len, lo + step);
    if (lo < hi) pool.emplace_back(fill, lo, hi);
  }
  fill(0, std::min(max_len, step));
  for (std::thread& th : pool) th.join();
  return t;
}

MuseCheckpoint::MuseCheckpoint(const Muse15Desc& d, const SafetensorsSet& set) : d_(d), set_(set) {}

void MuseCheckpoint::check_names() const {
  const std::vector<std::string> exp = muse_expected_names(d_);
  const std::set<std::string> all(exp.begin(), exp.end());
  std::string bad;
  size_t n_bad = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (all.contains(name) || muse_is_vision_name(name)) continue;
    if (n_bad++ < 5) bad += (bad.empty() ? "" : ", ") + name;
  }
  if (n_bad != 0)
    throw std::runtime_error("load_muse15: the checkpoint has " + std::to_string(n_bad) + " text tensor(s) " +
                             d_.name + " (model/muse15.h) does not describe: " + bad + (n_bad > 5 ? ", ..." : "") +
                             " - the loader reads the packed fractional_q4 release only");
  for (const std::string& name : exp)
    if (!set_.tensors().contains(name))
      throw std::runtime_error("load_muse15: the checkpoint has no tensor '" + name + "', which " + d_.name +
                               " needs");
}

MuseCheckpoint::Packed MuseCheckpoint::packed(const std::string& base, uint32_t K, uint32_t N) {
  const std::vector<uint64_t> want[] = {{N, K / 2}, {N, K / d_.group}, {N, K / d_.group}};
  const char* const dtype[] = {"U8", "F16", "F16"};
  const void* p[3];
  for (int i = 0; i < 3; ++i) {
    const std::string name = base + kPacked[i];
    auto it = set_.tensors().find(name);
    if (it == set_.tensors().end()) throw std::runtime_error("load_muse15: no tensor '" + name + "'");
    const TensorInfo t = it->second;   // a copy (loader.cc's -Wdangling-reference note)
    if (t.dtype != dtype[i] || t.shape != want[i])
      throw std::runtime_error("load_muse15: '" + name + "' is " + t.dtype + " [" + std::to_string(t.shape.at(0)) +
                               "][" + std::to_string(t.shape.size() > 1 ? t.shape[1] : 0) + "], expected " +
                               dtype[i] + " [" + std::to_string(want[i][0]) + "][" + std::to_string(want[i][1]) +
                               "]");
    p[i] = set_.data(t);
    if (i) check_align(p[i], 2, "an f16 tensor");
    consumed_.insert(name);
  }
  return {static_cast<const uint8_t*>(p[0]), static_cast<const uint16_t*>(p[1]),
          static_cast<const uint16_t*>(p[2])};
}

const uint16_t* MuseCheckpoint::bf16(const std::string& name, uint64_t elems) {
  auto it = set_.tensors().find(name);
  if (it == set_.tensors().end()) throw std::runtime_error("load_muse15: no tensor '" + name + "'");
  const TensorInfo t = it->second;
  uint64_t n = 1;
  for (uint64_t x : t.shape) n *= x;
  if (t.dtype != "BF16" || n != elems)
    throw std::runtime_error("load_muse15: '" + name + "' is " + t.dtype + " of " + std::to_string(n) +
                             " elements, expected BF16 of " + std::to_string(elems));
  const uint8_t* p = set_.data(t);
  check_align(p, 2, "a bf16 tensor");
  consumed_.insert(name);
  return reinterpret_cast<const uint16_t*>(p);
}

void muse_linear_init(uint32_t K, uint32_t N, MuseHostLinear& out) {
  const size_t G = K / 256;
  out.codes.resize(size_t(K / 8) * N);
  out.scale.resize(G * N);
  out.offset.resize(G * N);
}

void muse_repack_slice_into(const common::Fq4Packed& part, uint32_t src_n0, uint32_t src_n_cnt, uint32_t dst_N,
                            uint32_t dst_n0, uint32_t r0, uint32_t r1, uint32_t g0, uint32_t g1, uint32_t* dst_codes,
                            uint16_t* dst_scale, uint16_t* dst_offset) {
  const uint32_t K = part.K, G = K / 256;
  auto chunk = [&](uint32_t nb0, uint32_t nb1) {
    uint32_t ctile[32][32];
    uint16_t stile[32][32], otile[32][32];
    for (uint32_t nb = nb0; nb < nb1; nb += 32) {
      const uint32_t nlen = std::min(32u, nb1 - nb);
      if (dst_codes) {
        for (uint32_t rb = r0; rb < r1; rb += 32) {
          const uint32_t rlen = std::min(32u, r1 - rb);
          for (uint32_t n = 0; n < nlen; ++n) {
            const uint8_t* src = part.codes + size_t(src_n0 + nb + n) * (K / 2) + size_t(rb) * 4;
            for (uint32_t r = 0; r < rlen; ++r) {
              uint32_t v;
              std::memcpy(&v, src + size_t(r) * 4, 4);
              // Pre-flip nibble sign bits (u4 -> s4) so W4A8 i8_i4_k32 DPAS consumes codes with zero inner-loop xors.
              ctile[r][n] = v ^ 0x88888888u;
            }
          }
          for (uint32_t r = 0; r < rlen; ++r)
            std::memcpy(&dst_codes[size_t(rb - r0 + r) * dst_N + dst_n0 + nb], ctile[r], size_t(nlen) * 4);
        }
      }
      if (dst_scale && dst_offset) {
        for (uint32_t gb = g0; gb < g1; gb += 32) {
          const uint32_t glen = std::min(32u, g1 - gb);
          for (uint32_t n = 0; n < nlen; ++n) {
            const size_t base = size_t(src_n0 + nb + n) * G + gb;
            for (uint32_t g = 0; g < glen; ++g) {
              stile[g][n] = part.scale[base + g];
              otile[g][n] = part.offset[base + g];
            }
          }
          for (uint32_t g = 0; g < glen; ++g) {
            const size_t dst = size_t(gb - g0 + g) * dst_N + dst_n0 + nb;
            std::memcpy(&dst_scale[dst], stile[g], size_t(nlen) * 2);
            std::memcpy(&dst_offset[dst], otile[g], size_t(nlen) * 2);
          }
        }
      }
    }
  };
  const unsigned hw = std::min(12u, std::max(1u, std::thread::hardware_concurrency()));
  const size_t work = dst_codes ? size_t(src_n_cnt) * (r1 - r0) : size_t(src_n_cnt) * (g1 - g0);
  const unsigned nt = (work >= (1u << 20) && src_n_cnt >= 64) ? hw : 1u;
  if (nt == 1u) {
    chunk(0, src_n_cnt);
    return;
  }
  const uint32_t step = (((src_n_cnt + nt - 1) / nt) + 31u) & ~31u;
  std::vector<std::thread> pool;
  pool.reserve(nt - 1);
  for (unsigned t = 1; t < nt; ++t) {
    const uint32_t lo = t * step, hi = std::min(src_n_cnt, lo + step);
    if (lo < hi) pool.emplace_back(chunk, lo, hi);
  }
  chunk(0, std::min(src_n_cnt, step));
  for (std::thread& th : pool) th.join();
}

void muse_repack_rows_into(const common::Fq4Packed& part, uint32_t N, uint32_t n0, uint32_t r0, uint32_t r1,
                           uint32_t* dst_codes, uint16_t* dst_scale, uint16_t* dst_offset) {
  muse_repack_slice_into(part, 0, part.N, N, n0, r0, r1, 0, part.K / 256, dst_codes, dst_scale, dst_offset);
}

void muse_repack_rows(const common::Fq4Packed& part, uint32_t N, uint32_t n0, MuseHostLinear& out) {
  muse_repack_rows_into(part, N, n0, 0, part.K / 8, out.codes.data(), out.scale.data(), out.offset.data());
}

// The parts' rows stacked in MuseLinear::parts order (q | k | v | g, gate | up), each part's N its share of w.N:
// q and g q_n, k and v kv_n; a single-part linear all of it.
void MuseCheckpoint::linear(const std::string& prefix, const MuseLinear& w, MuseHostLinear& out) {
  const uint32_t K = w.K, N = w.N;
  muse_linear_init(K, N, out);
  uint32_t n0 = 0;
  for (size_t i = 0; i < w.parts.size(); ++i) {
    uint32_t pn = N;
    if (w.id == MuseLinearId::QkvG) pn = (i == 1 || i == 2) ? d_.kv_n() : d_.q_n();
    if (w.id == MuseLinearId::GateUp) pn = d_.inter;
    const Packed p = packed(prefix + w.parts[i], K, pn);
    muse_repack_rows(common::Fq4Packed{K, pn, p.codes, p.scale, p.offset}, N, n0, out);
    n0 += pn;
  }
  if (n0 != N)
    throw std::logic_error("load_muse15: '" + prefix + w.parts[0] + "...' parts hold " + std::to_string(n0) +
                           " rows, the linear " + std::to_string(N));
}

void MuseCheckpoint::repack_layer_tp_into(uint32_t layer, uint32_t rank, uint32_t world, uint32_t* codes[4],
                                          uint16_t* scale[4], uint16_t* offset[4], float* norms) {
  if (layer >= d_.layers)
    throw std::out_of_range("load_muse15: layer " + std::to_string(layer) + " of " + std::to_string(d_.layers));
  if ((world != 1u && world != 2u) || rank >= world)
    throw std::invalid_argument("load_muse15: invalid TP rank/world");
  const std::string lp = Muse15Desc::layer_prefix(layer);
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  for (size_t i = 0; i < ids.size(); ++i) {
    const MuseLinear w = d_.linear(ids[i]);
    const bool col_split = (w.id == MuseLinearId::QkvG || w.id == MuseLinearId::GateUp);
    const bool row_split = (w.id == MuseLinearId::OProj || w.id == MuseLinearId::Down);
    const uint32_t dst_N = col_split ? w.N / world : w.N;
    const uint32_t k_loc = row_split ? w.K / world : w.K;
    if (row_split && (k_loc % d_.group != 0u))
      throw std::logic_error("load_muse15: K=" + std::to_string(w.K) + " cannot split into " + std::to_string(world) +
                             " whole groups of " + std::to_string(d_.group));
    const uint32_t r0 = row_split ? rank * (k_loc / 8u) : 0u;
    const uint32_t r1 = r0 + k_loc / 8u;
    const uint32_t g0 = row_split ? rank * (k_loc / d_.group) : 0u;
    const uint32_t g1 = g0 + k_loc / d_.group;
    uint32_t dst_n0 = 0;
    for (size_t pi = 0; pi < w.parts.size(); ++pi) {
      uint32_t pn = w.N;
      if (w.id == MuseLinearId::QkvG) pn = (pi == 1 || pi == 2) ? d_.kv_n() : d_.q_n();
      if (w.id == MuseLinearId::GateUp) pn = d_.inter;
      const Packed p = packed(lp + w.parts[pi], w.K, pn);
      const uint32_t src_n_cnt = col_split ? pn / world : pn;
      const uint32_t src_n0 = col_split ? rank * src_n_cnt : 0u;
      muse_repack_slice_into(common::Fq4Packed{w.K, pn, p.codes, p.scale, p.offset}, src_n0, src_n_cnt, dst_N, dst_n0,
                             r0, r1, g0, g1, codes[i], scale[i], offset[i]);
      dst_n0 += src_n_cnt;
    }
    if (dst_n0 != dst_N)
      throw std::logic_error("load_muse15: '" + lp + w.parts[0] + "...' parts hold " + std::to_string(dst_n0) +
                             " rows, expected " + std::to_string(dst_N));
  }
  for (int j = 0; j < 4; ++j) {
    const uint16_t* w = bf16(lp + kNorms[j] + ".weight", d_.hidden);
    for (uint32_t i = 0; i < d_.hidden; ++i)
      norms[size_t(j) * d_.hidden + i] = common::bf16_to_f32(common::f32_to_bf16(common::bf16_to_f32(w[i]) + 1.0f));
  }
}

void MuseCheckpoint::repack_layer_into(uint32_t layer, uint32_t* codes[4], uint16_t* scale[4],
                                       uint16_t* offset[4], float* norms) {
  repack_layer_tp_into(layer, 0, 1, codes, scale, offset, norms);
}

void MuseCheckpoint::repack_layer(uint32_t layer, MuseHostLayer& out) {
  const std::vector<MuseLinearId> ids = d_.layer_linears();
  uint32_t* codes[4];
  uint16_t *scale[4], *offset[4];
  for (size_t i = 0; i < ids.size(); ++i) {
    const MuseLinear w = d_.linear(ids[i]);
    muse_linear_init(w.K, w.N, out.lin[i]);
    codes[i] = out.lin[i].codes.data();
    scale[i] = out.lin[i].scale.data();
    offset[i] = out.lin[i].offset.data();
  }
  out.norms.resize(size_t(4) * d_.hidden);
  repack_layer_into(layer, codes, scale, offset, out.norms.data());
}

MuseEmbedSrc MuseCheckpoint::embed() {
  const Packed p = packed(std::string(kText) + "embed_tokens", d_.hidden, d_.vocab);
  return {p.codes, p.scale, p.offset};
}

std::vector<float> MuseCheckpoint::final_norm() {
  const uint16_t* w = bf16(std::string(kText) + "norm.weight", d_.hidden);
  std::vector<float> out(d_.hidden);
  for (uint32_t i = 0; i < d_.hidden; ++i) out[i] = common::bf16_to_f32(w[i]);
  return out;
}

void MuseCheckpoint::lm_head(MuseHostLinear& out) { linear("", d_.linear(MuseLinearId::LmHead), out); }

common::Fq4Packed MuseCheckpoint::lm_head_packed() {
  const MuseLinear w = d_.linear(MuseLinearId::LmHead);
  const Packed p = packed(w.parts[0], w.K, w.N);
  return {w.K, w.N, p.codes, p.scale, p.offset};
}

size_t MuseCheckpoint::unconsumed(std::string* names) const {
  size_t n = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (consumed_.contains(name) || muse_is_vision_name(name)) continue;
    if (names && n < 5) *names += (names->empty() ? "" : ", ") + name;
    ++n;
  }
  return n;
}

}  // namespace loader
