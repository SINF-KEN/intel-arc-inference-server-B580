// The Muse Glimmer 1.5 loader's host half (loader/muse15_repack.h) on a synthetic checkpoint in the release's naming,
// host only.
//
// The test WRITES its fixture: a two-layer checkpoint at small widths (a test copy of the descriptor: hidden 512,
// 4 / 2 heads of 64, SwiGLU 768, vocabulary 300), every text linear, the embedding and lm_head packed fractional_q4
// g256 as the release packs them (random codes, scales down to the f16 subnormals, fractional offsets), bf16 norms and
// one vision tensor, into a temporary directory, read back through loader::SafetensorsSet:
//
//   1. muse_expected_names == the file's text names; check_names passes, refuses a missing and an extra text tensor
//      by name, and leaves the vision tensor alone;
//   2. every linear's codes against its part's (row order q | k | v | g, gate | up) and the release's scale and
//      offset words, bit for bit;
//   3. the zero-centred gains bf16(1 + w), the final norm's plain w, the embedding's pointers into the release;
//   4. nothing unconsumed after a full walk;
//   5. the real model's bytes on the card.
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <cstdio>
#include <filesystem>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/fq4.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"
#include "loader/safetensors.h"
#include "loader/safetensors_writer.h"

namespace {

namespace fs = std::filesystem;
namespace sw = safetensors_writer;
using model::Muse15Desc;
using model::MuseLinearId;

Muse15Desc tiny() {
  Muse15Desc d = model::muse15();
  d.layers = 2;
  d.hidden = 512;
  d.q_heads = 4;
  d.kv_heads = 2;
  d.head_dim = 64;
  d.inter = 768;
  d.vocab = 300;
  return d;
}

std::mt19937 rng(15);

template <class T>
std::vector<uint8_t> bytes_of(const std::vector<T>& v) {
  std::vector<uint8_t> b(v.size() * sizeof(T));
  std::memcpy(b.data(), v.data(), b.size());
  return b;
}

// One packed linear [N][K]: random codes, an f16 scale per group (every eighth one a subnormal), an f16 offset in
// (-15, 0].
void add_packed(sw::Tensors& ts, const std::string& base, uint32_t K, uint32_t N) {
  std::vector<uint8_t> codes(size_t(N) * K / 2);
  for (auto& c : codes) c = uint8_t(rng());
  std::vector<uint16_t> scale(size_t(N) * K / 256), offset(scale.size());
  std::uniform_real_distribution<float> s(1e-4f, 2e-2f), o(-15.0f, 0.0f);
  for (size_t i = 0; i < scale.size(); ++i) {
    scale[i] = common::f32_to_f16_rne(i % 8 == 3 ? 0x1p-20f * float(1 + i % 5) : s(rng));
    offset[i] = common::f32_to_f16_rne(o(rng));
  }
  ts[base + ".weight_packed"] = {"U8", {N, K / 2}, codes};
  ts[base + ".weight_scale"] = {"F16", {N, K / 256}, bytes_of(scale)};
  ts[base + ".weight_offset"] = {"F16", {N, K / 256}, bytes_of(offset)};
}

void add_bf16(sw::Tensors& ts, const std::string& name, uint32_t n) {
  std::vector<uint16_t> w(n);
  std::uniform_real_distribution<float> u(-0.5f, 0.5f);
  for (auto& x : w) x = common::f32_to_bf16(u(rng));
  ts[name] = {"BF16", {n}, bytes_of(w)};
}

sw::Tensors checkpoint(const Muse15Desc& d) {
  sw::Tensors ts;
  add_packed(ts, "model.language_model.embed_tokens", d.hidden, d.vocab);
  add_packed(ts, "lm_head", d.hidden, d.vocab);
  add_bf16(ts, "model.language_model.norm.weight", d.hidden);
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string p = Muse15Desc::layer_prefix(l);
    add_packed(ts, p + "self_attn.q_proj", d.hidden, d.q_n());
    add_packed(ts, p + "self_attn.k_proj", d.hidden, d.kv_n());
    add_packed(ts, p + "self_attn.v_proj", d.hidden, d.kv_n());
    add_packed(ts, p + "self_attn.gate_proj", d.hidden, d.q_n());
    add_packed(ts, p + "self_attn.o_proj", d.q_n(), d.hidden);
    add_packed(ts, p + "mlp.gate_proj", d.hidden, d.inter);
    add_packed(ts, p + "mlp.up_proj", d.hidden, d.inter);
    add_packed(ts, p + "mlp.down_proj", d.inter, d.hidden);
    for (const char* n : {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                          "post_feedforward_layernorm"})
      add_bf16(ts, p + n + ".weight", d.hidden);
  }
  add_bf16(ts, "model.vision_tower.patch_embed.weight", 64);
  return ts;
}

common::Fq4Packed src(const loader::SafetensorsSet& set, const std::string& base) {
  const auto& t = set.tensors();
  common::Fq4Packed w;
  const loader::TensorInfo& c = t.at(base + ".weight_packed");
  w.N = uint32_t(c.shape[0]);
  w.K = uint32_t(c.shape[1] * 2);
  w.codes = set.data(c);
  w.scale = reinterpret_cast<const uint16_t*>(set.data(t.at(base + ".weight_scale")));
  w.offset = reinterpret_cast<const uint16_t*>(set.data(t.at(base + ".weight_offset")));
  return w;
}

size_t mismatches = 0;
void same(uint32_t ours, uint32_t theirs, const std::string& what, size_t n, size_t k) {
  if (ours == theirs) return;
  if (mismatches++ < 10)
    std::fprintf(stderr, "%s [n %zu][k %zu]: repacked 0x%X, the release 0x%X\n", what.c_str(), n, k, ours, theirs);
}

// Linear `out` (N rows) against its parts' sources, part i at rows n0_i.
void check_linear(const loader::SafetensorsSet& set, const std::string& prefix, const model::MuseLinear& w,
                  const loader::MuseHostLinear& out) {
  const uint32_t K = w.K, N = w.N, G = K / 256;
  CHECK_EQ(out.bytes(), loader::muse_linear_bytes(K, N));
  uint32_t n0 = 0;
  for (const std::string& part : w.parts) {
    const common::Fq4Packed s = src(set, prefix + part);
    CHECK_EQ(s.K, K);
    for (uint32_t n = 0; n < s.N; ++n)
      for (uint32_t k = 0; k < K; ++k) {
        const uint32_t q = ((out.codes[size_t(k / 8) * N + n0 + n] >> (4 * (k % 8))) & 0xFu) ^ 8u;
        same(q, s.code(n, k), prefix + part + " code", n, k);
      }
    for (uint32_t n = 0; n < s.N; ++n)
      for (uint32_t g = 0; g < G; ++g) {
        const uint16_t sw = s.scale[size_t(n) * G + g], ow = s.offset[size_t(n) * G + g];
        const size_t at = size_t(g) * N + n0 + n;
        same(out.scale[at], sw, prefix + part + " scale", n, g * 256);
        same(out.offset[at], ow, prefix + part + " offset", n, g * 256);
      }
    n0 += s.N;
  }
  CHECK_EQ(n0, N);
}

template <class F>
bool throws_naming(F&& f, const std::string& name) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    if (std::string(e.what()).find(name) != std::string::npos) return true;
    std::fprintf(stderr, "threw without naming %s: %s\n", name.c_str(), e.what());
    return false;
  }
  return false;
}

}  // namespace

int main() {
  const Muse15Desc d = tiny();
  const fs::path dir = fs::temp_directory_path() / ("muse15_repack_test." + std::to_string(getpid()));
  sw::Tensors ts = checkpoint(d);
  sw::write_checkpoint(dir / "good", ts);

  // 1. names
  {
    const loader::SafetensorsSet set((dir / "good").string() + "/");
    std::vector<std::string> exp = loader::muse_expected_names(d);
    std::vector<std::string> text;
    for (const auto& [n, t] : set.tensors())
      if (!loader::muse_is_vision_name(n)) text.push_back(n);
    std::sort(exp.begin(), exp.end());
    CHECK(exp == text);
    loader::MuseCheckpoint(d, set).check_names();
  }
  {
    sw::Tensors missing = ts;
    missing.erase("model.language_model.layers.1.mlp.up_proj.weight_offset");
    sw::write_checkpoint(dir / "missing", missing);
    const loader::SafetensorsSet set((dir / "missing").string() + "/");
    CHECK(throws_naming([&] { loader::MuseCheckpoint(d, set).check_names(); },
                        "model.language_model.layers.1.mlp.up_proj.weight_offset"));
    sw::Tensors extra = ts;
    extra["model.language_model.layers.0.self_attn.q_norm.weight"] = ts.at("model.language_model.norm.weight");
    sw::write_checkpoint(dir / "extra", extra);
    const loader::SafetensorsSet set2((dir / "extra").string() + "/");
    CHECK(throws_naming([&] { loader::MuseCheckpoint(d, set2).check_names(); },
                        "model.language_model.layers.0.self_attn.q_norm.weight"));
  }

  // 2-4. every layer
  {
    const loader::SafetensorsSet set((dir / "good").string() + "/");
    loader::MuseCheckpoint ck(d, set);
    const std::vector<MuseLinearId> ids = d.layer_linears();
    for (uint32_t l = 0; l < d.layers; ++l) {
      loader::MuseHostLayer layer;
      ck.repack_layer(l, layer);
      const std::string p = Muse15Desc::layer_prefix(l);
      size_t bytes = layer.norms.size() * 4;
      for (size_t i = 0; i < ids.size(); ++i) {
        check_linear(set, p, d.linear(ids[i]), layer.lin[i]);
        bytes += layer.lin[i].bytes();
      }
      CHECK_EQ(bytes, loader::muse_layer_bytes(d));
      const char* norms[] = {"input_layernorm", "post_attention_layernorm", "pre_feedforward_layernorm",
                             "post_feedforward_layernorm"};
      for (int j = 0; j < 4; ++j) {
        const uint16_t* w =
            reinterpret_cast<const uint16_t*>(set.data(set.tensors().at(p + norms[j] + ".weight")));
        for (uint32_t i = 0; i < d.hidden; ++i) {
          const float want = common::bf16_to_f32(common::f32_to_bf16(common::bf16_to_f32(w[i]) + 1.0f));
          CHECK_EQ(layer.norms[size_t(j) * d.hidden + i], want);
        }
      }
    }
    loader::MuseHostLinear head;
    ck.lm_head(head);
    check_linear(set, "", d.linear(MuseLinearId::LmHead), head);
    const std::vector<float> fn = ck.final_norm();
    const uint16_t* w = reinterpret_cast<const uint16_t*>(set.data(set.tensors().at("model.language_model.norm.weight")));
    for (uint32_t i = 0; i < d.hidden; ++i) CHECK_EQ(fn[i], common::bf16_to_f32(w[i]));
    const loader::MuseEmbedSrc e = ck.embed();
    const common::Fq4Packed es = src(set, "model.language_model.embed_tokens");
    CHECK(e.codes == es.codes && e.scale == es.scale && e.offset == es.offset);
    std::string left;
    CHECK_EQ(ck.unconsumed(&left), size_t(0));
  }
  CHECK_EQ(mismatches, size_t(0));

  // 5. the real model on the card (1-card and TP=2)
  const Muse15Desc& real = model::muse15();
  CHECK_EQ(loader::muse_layer_bytes(real), size_t(249626624));
  CHECK_EQ(loader::muse_weight_bytes(real), size_t(14367468544));
  CHECK_EQ(loader::muse_layer_tp_bytes(real, 2), size_t(124866560));
  CHECK_EQ(loader::muse_weight_tp_bytes(real, 2), size_t(7533230848));

  // 6. TP=2 layer + lm_head split: rank 0 and rank 1 slices reconstruct every code, scale and offset of the 1-card
  //    weights bit for bit.
  {
    Muse15Desc dt = d;
    dt.q_heads = 8;
    dt.kv_heads = 2;
    dt.head_dim = 64;   // q_n = 512 -> 256/card (whole group), kv_n = 128 -> 64/card
    dt.inter = 1024;    // 512/card (2 whole groups)
    dt.vocab = 300;     // 150/card
    sw::Tensors ts_tp = checkpoint(dt);
    sw::write_checkpoint(dir / "tp", ts_tp);
    const loader::SafetensorsSet set((dir / "tp").string() + "/");
    loader::MuseCheckpoint ck_full(dt, set), ck0(dt, set), ck1(dt, set);
    const std::vector<MuseLinearId> ids = dt.layer_linears();
    for (uint32_t l = 0; l < dt.layers; ++l) {
      loader::MuseHostLayer full;
      ck_full.repack_layer(l, full);
      loader::MuseHostLayer half[2];
      for (uint32_t r = 0; r < 2; ++r) {
        uint32_t* cp[4];
        uint16_t *sp[4], *op[4];
        for (size_t i = 0; i < ids.size(); ++i) {
          const model::MuseLinear w = dt.linear(ids[i]);
          const bool col = (w.id == MuseLinearId::QkvG || w.id == MuseLinearId::GateUp);
          const uint32_t kl = col ? w.K : w.K / 2, nl = col ? w.N / 2 : w.N;
          loader::muse_linear_init(kl, nl, half[r].lin[i]);
          cp[i] = half[r].lin[i].codes.data();
          sp[i] = half[r].lin[i].scale.data();
          op[i] = half[r].lin[i].offset.data();
        }
        half[r].norms.resize(size_t(4) * dt.hidden);
        (r == 0 ? ck0 : ck1).repack_layer_tp_into(l, r, 2, cp, sp, op, half[r].norms.data());
        CHECK(half[r].norms == full.norms);
      }
      // Verify QkvG (per-part column split: q|k|v|g) and GateUp (gate|up)
      for (size_t idx : {size_t(0), size_t(2)}) {
        const model::MuseLinear w = dt.linear(ids[idx]);
        const uint32_t rows = w.K / 8, G = w.K / 256, n_full = w.N, n_half = w.N / 2;
        std::vector<uint32_t> part_ns = (idx == 0)
                                            ? std::vector<uint32_t>{dt.q_n(), dt.kv_n(), dt.kv_n(), dt.q_n()}
                                            : std::vector<uint32_t>{dt.inter, dt.inter};
        uint32_t off_full = 0, off_half = 0;
        for (uint32_t pn : part_ns) {
          const uint32_t ph = pn / 2;
          for (uint32_t r = 0; r < 2; ++r) {
            for (uint32_t kr = 0; kr < rows; ++kr)
              for (uint32_t c = 0; c < ph; ++c)
                CHECK_EQ(half[r].lin[idx].codes[size_t(kr) * n_half + off_half + c],
                         full.lin[idx].codes[size_t(kr) * n_full + off_full + r * ph + c]);
            for (uint32_t g = 0; g < G; ++g)
              for (uint32_t c = 0; c < ph; ++c) {
                CHECK_EQ(half[r].lin[idx].scale[size_t(g) * n_half + off_half + c],
                         full.lin[idx].scale[size_t(g) * n_full + off_full + r * ph + c]);
                CHECK_EQ(half[r].lin[idx].offset[size_t(g) * n_half + off_half + c],
                         full.lin[idx].offset[size_t(g) * n_full + off_full + r * ph + c]);
              }
          }
          off_full += pn;
          off_half += ph;
        }
      }
      // Verify OProj and Down (row-parallel K-split)
      for (size_t idx : {size_t(1), size_t(3)}) {
        const model::MuseLinear w = dt.linear(ids[idx]);
        const uint32_t r_half = (w.K / 2) / 8, g_half = (w.K / 2) / 256, N = w.N;
        for (uint32_t r = 0; r < 2; ++r) {
          for (uint32_t kr = 0; kr < r_half; ++kr)
            for (uint32_t c = 0; c < N; ++c)
              CHECK_EQ(half[r].lin[idx].codes[size_t(kr) * N + c],
                       full.lin[idx].codes[size_t(r * r_half + kr) * N + c]);
          for (uint32_t g = 0; g < g_half; ++g)
            for (uint32_t c = 0; c < N; ++c) {
              CHECK_EQ(half[r].lin[idx].scale[size_t(g) * N + c],
                       full.lin[idx].scale[size_t(r * g_half + g) * N + c]);
              CHECK_EQ(half[r].lin[idx].offset[size_t(g) * N + c],
                       full.lin[idx].offset[size_t(r * g_half + g) * N + c]);
            }
        }
      }
    }
    // Verify lm_head vocab shard slice
    loader::MuseHostLinear hfull;
    ck_full.lm_head(hfull);
    const common::Fq4Packed hp = ck0.lm_head_packed();
    const uint32_t vh = dt.vocab / 2, rows = dt.hidden / 8, G = dt.hidden / 256;
    for (uint32_t r = 0; r < 2; ++r) {
      loader::MuseHostLinear hh;
      loader::muse_linear_init(dt.hidden, vh, hh);
      loader::muse_repack_slice_into(hp, r * vh, vh, vh, 0, 0, rows, 0, G, hh.codes.data(), hh.scale.data(),
                                     hh.offset.data());
      for (uint32_t kr = 0; kr < rows; ++kr)
        for (uint32_t c = 0; c < vh; ++c)
          CHECK_EQ(hh.codes[size_t(kr) * vh + c], hfull.codes[size_t(kr) * dt.vocab + r * vh + c]);
      for (uint32_t g = 0; g < G; ++g)
        for (uint32_t c = 0; c < vh; ++c) {
          CHECK_EQ(hh.scale[size_t(g) * vh + c], hfull.scale[size_t(g) * dt.vocab + r * vh + c]);
          CHECK_EQ(hh.offset[size_t(g) * vh + c], hfull.offset[size_t(g) * dt.vocab + r * vh + c]);
        }
    }
  }

  fs::remove_all(dir);
  std::printf("muse15_repack_test: ok (%u layers + TP=2 split, bit for bit)\n", d.layers);
  return 0;
}
