#include "loader/qwen4exp_repack.h"

#include <array>
#include <cmath>
#include <cstring>
#include <ranges>
#include <stdexcept>

#include "common/bf16.h"
#include "common/exp_torch.h"
#include "common/parallel_for.h"
#include "common/repack.h"
#include "loader/lm_head_int8.h"
#include "loader/rope_table.h"
#include "loader/rtn.h"

namespace loader {
namespace {

using model::Q4Form;
using model::Q4LinearId;
using model::Qwen4ExpDesc;

bool ends_with(const std::string& s, const char* suf) {
  const size_t n = std::strlen(suf);
  return s.size() >= n && s.compare(s.size() - n, n, suf) == 0;
}
bool starts_with(const std::string& s, const std::string& p) { return s.compare(0, p.size(), p) == 0; }

const char* const kGdnDense[] = {"linear_attn.in_proj_qkv", "linear_attn.in_proj_z", "linear_attn.out_proj"};
const char* const kQsaDense[] = {"self_attn.q_proj", "self_attn.k_proj", "self_attn.v_proj", "self_attn.o_proj"};
const char* const kMlp[] = {"gate_proj", "up_proj", "down_proj"};
const char* const kPleShards = "ple.ple_embedding.ngram_embedding.";

void lin(std::vector<std::string>& v, const std::string& base, bool int4) {
  if (int4) {
    v.push_back(base + ".qweight");
    v.push_back(base + ".qzeros");
    v.push_back(base + ".scales");
  } else {
    v.push_back(base + ".weight");
  }
}
void hc_names(std::vector<std::string>& v, const std::string& base, bool inject) {
  v.push_back(base + ".hc_norm.weight");
  v.push_back(base + ".input_mix_weight_down.weight");
  v.push_back(base + ".input_mix_weight_up.weight");
  if (inject) v.push_back(base + ".block_inject_weight.weight");
}
void moe_names(std::vector<std::string>& v, const Qwen4ExpDesc& d, const std::string& b, bool experts_int4,
               bool shared_int4) {
  v.push_back(b + "mlp.gate.weight");
  v.push_back(b + "mlp.shared_expert_gate.weight");
  for (const char* m : kMlp) lin(v, b + "mlp.shared_expert." + m, shared_int4);
  for (uint32_t e = 0; e < d.experts; ++e)
    for (const char* m : kMlp) lin(v, b + "mlp.experts." + std::to_string(e) + "." + m, experts_int4);
}
void qsa_names(std::vector<std::string>& v, const std::string& b, bool dense_int4) {
  for (const char* n : {"self_attn.q_norm.weight", "self_attn.k_norm.weight", "self_attn.indexer.index_qk_proj.weight",
                        "self_attn.indexer.q_layernorm.weight", "self_attn.indexer.k_layernorm.weight"})
    v.push_back(b + n);
  for (const char* n : kQsaDense) lin(v, b + n, dense_int4);
}

// gate||up interleaved in 16-row blocks of an [N][K] row-major pair (cols_interleave16's column order, as
// rows), then gemv_bf16's tiles (kolibri1_repack.cc's helper).
void tiled_interleave16(const uint16_t* gate, const uint16_t* up, uint32_t I, uint32_t K, uint16_t* out) {
  std::vector<uint16_t> rows(size_t(2) * I * K);
  for (uint32_t r = 0; r < 2 * I; ++r) {
    const uint32_t src = (r / 32) * 16 + r % 16;
    const uint16_t* w = (r % 32 < 16 ? gate : up) + size_t(src) * K;
    std::memcpy(rows.data() + size_t(r) * K, w, size_t(K) * 2);
  }
  common::repack_bf16_tiled(rows.data(), K, 2 * I, out);
}

// The q4_forms check of one name group: `base` + the chosen form's suffix must not coexist with the other.
void agree(const SafetensorsSet& st, const std::string& base, Q4Form f, const char* group, const char* first) {
  const auto& ts = st.tensors();
  const std::string other = base + (f == Q4Form::Int4 ? ".weight" : ".qweight");
  const std::string mine = base + (f == Q4Form::Int4 ? ".qweight" : ".weight");
  if (ts.contains(other) && !ts.contains(mine))
    throw std::runtime_error("load_qwen4exp: '" + other + "' mixes the " + group + " forms - " + first + " is " +
                             model::q4_form_name(f) + ", and every member of the group in every layer must agree "
                             "(one checkpoint, one form per group)");
}

}  // namespace

model::Q4Forms q4_forms(const SafetensorsSet& st, const Qwen4ExpDesc& d) {
  const auto& ts = st.tensors();
  const auto form_of = [&](const std::string& base, const char* what) {
    if (ts.contains(base + ".qweight")) return Q4Form::Int4;
    if (ts.contains(base + ".weight")) return Q4Form::Bf16;
    throw std::runtime_error("load_qwen4exp: the checkpoint has neither " + base + ".qweight nor " + base +
                             ".weight - no " + what + " to read");
  };
  model::Q4Forms f;
  const std::string d0 = Qwen4ExpDesc::layer_prefix(0) + "linear_attn.in_proj_qkv";
  const std::string s0 = Qwen4ExpDesc::layer_prefix(0) + "mlp.shared_expert.gate_proj";
  f.dense = form_of(d0, "dense projection");
  f.shared = d.dense() ? f.dense : form_of(s0, "shared expert");
  // The model's dense projections and shared experts are int4 g64 (AutoRound's block); only the MTP head's layer is
  // bf16 (q4_mtp_desc).
  const auto int4_only = [](Q4Form form, const std::string& name, const char* what) {
    if (form != Q4Form::Int4)
      throw std::runtime_error("load_qwen4exp: '" + name + ".weight' is bf16 - this engine serves the export whose " +
                               what + " are int4 g64 (AutoRound W4A16 g64: urakozz/Qwen3.8-Flash-Next-int3-experts-g64-"
                               "GPTQ or urakozz/Qwen3.8-Flash-Next-W4A16-g64-AutoRound-GPTQ)");
  };
  int4_only(f.dense, d0, "dense projections");
  if (!d.dense()) int4_only(f.shared, s0, "shared experts");
  // The export's width from the first dense projection's qweight rows: K / 8 int4 (W4A16), K / 4 int8 (W8A16); every
  // other quantised linear is held to it (here the routed experts, at load each linear's K through LinearSrc::classify).
  {
    const auto qw = ts.find(d0 + ".qweight");
    const uint64_t rows = qw != ts.end() && qw->second.shape.size() == 2 ? qw->second.shape[0] : 0;
    if (rows * 4 == d.hidden)
      f.bits = 8;
    else if (rows * 8 != d.hidden)
      throw std::runtime_error("load_qwen4exp: '" + d0 + ".qweight' has " + std::to_string(rows) + " rows for K = " +
                               std::to_string(d.hidden) + " - neither int4 (" + std::to_string(d.hidden / 8) +
                               ") nor int8 (" + std::to_string(d.hidden / 4) + ")");
  }
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string lp = Qwen4ExpDesc::layer_prefix(l);
    if (d.is_qsa(l))
      for (const char* n : kQsaDense) agree(st, lp + n, f.dense, "dense projection", d0.c_str());
    else
      for (const char* n : kGdnDense) agree(st, lp + n, f.dense, "dense projection", d0.c_str());
    for (const char* m : kMlp)
      if (d.dense())   // a dense model: the MLP rows read with the dense projections
        agree(st, lp + "mlp." + m, f.dense, "dense projection", d0.c_str());
      else
        agree(st, lp + "mlp.shared_expert." + m, f.shared, "shared expert", s0.c_str());
  }
  // The main model's routed experts: int4 g64, or int3 g64 a whole layer at a time - the bits from the qweight's
  // rows (K / 8 int4, K x 3 / 32 int3), every expert and matrix of a layer the same.
  f.routed_bits.assign(d.dense() ? 0 : d.layers, 4);
  for (uint32_t l = 0; l < d.layers && !d.dense(); ++l) {
    const std::string lp = Qwen4ExpDesc::layer_prefix(l);
    if (ts.contains(lp + "mlp.experts.gate_up_proj"))
      throw std::runtime_error("load_qwen4exp: '" + lp + "mlp.experts.gate_up_proj' is the bf16 original's fused "
                               "experts - the original is the reference's input, never the engine's (one format: "
                               "AutoRound int4 g64)");
    for (uint32_t e = 0; e < d.experts; ++e)
      for (const char* m : kMlp) {
        const std::string b = lp + "mlp.experts." + std::to_string(e) + "." + m;
        if (ts.contains(b + ".weight"))
          throw std::runtime_error("load_qwen4exp: '" + b + ".weight' is a bf16 routed expert - the main model's "
                                   "routed experts are int4 g64; a bf16 one is the reference's input, never the "
                                   "engine's");
        const auto qw = ts.find(b + ".qweight");
        const auto sc = ts.find(b + ".scales");
        if (qw == ts.end() || sc == ts.end() || qw->second.shape.size() != 2 || sc->second.shape.empty()) continue;
        const uint64_t want_k = std::strcmp(m, "down_proj") == 0 ? d.moe_inter : d.hidden;
        const uint64_t qrows = qw->second.shape[0];
        const uint8_t bits = qrows * 8 == want_k ? 4 : qrows * 32 == want_k * 3 ? 3 : qrows * 4 == want_k ? 8 : 0;
        if (bits == 0)
          throw std::runtime_error("load_qwen4exp: '" + b + ".qweight' has " + std::to_string(qrows) + " rows for K = " +
                                   std::to_string(want_k) + " - neither int4 (" + std::to_string(want_k / 8) +
                                   "), int3 (" + std::to_string(want_k * 3 / 32) + ") nor int8 (" +
                                   std::to_string(want_k / 4) + ")");
        if ((bits == 8) != f.int8())
          throw std::runtime_error("load_qwen4exp: '" + b + ".qweight' is int" + std::to_string(bits) + " where " + d0 +
                                   " is int" + std::to_string(f.bits) + " - the int8 export quantises every linear "
                                   "int8, the int4 one its routed experts int4 or int3");
        if (e == 0 && std::strcmp(m, "gate_proj") == 0)
          f.routed_bits[l] = bits;
        else if (bits != f.routed_bits[l])
          throw std::runtime_error("load_qwen4exp: '" + b + ".qweight' is int" + std::to_string(bits) + " where " + lp +
                                   "mlp.experts.0.gate_proj is int" + std::to_string(f.routed_bits[l]) +
                                   " - a layer's routed experts share one form");
        const uint64_t rows = sc->second.shape[0];
        if (rows == 0 || want_k % rows != 0 || want_k / rows != 64)
          throw std::runtime_error("load_qwen4exp: '" + b + ".scales' has " + std::to_string(rows) + " rows for K = " +
                                   std::to_string(want_k) + " - the routed experts are g64 (" +
                                   std::to_string(want_k / 64) + " rows)");
      }
  }
  if (!f.any_int3()) f.routed_bits.clear();   // int4 or int8 everywhere: the export's width (bits) says it
  // The MTP head's experts (Bf16 when the checkpoint has no head).
  const std::string m0 = "mtp.layers.0.mlp.experts.0.gate_proj";
  f.mtp_experts = ts.contains(m0 + ".qweight") ? Q4Form::Int4 : Q4Form::Bf16;
  if (ts.contains(m0 + ".qweight") || ts.contains(m0 + ".weight"))
    for (uint32_t e = 0; e < d.experts; ++e)
      for (const char* m : kMlp)
        agree(st, "mtp.layers.0.mlp.experts." + std::to_string(e) + "." + m, f.mtp_experts, "MTP expert", m0.c_str());
  if (f.int8() && ts.contains(m0 + ".weight"))
    throw std::runtime_error("load_qwen4exp: '" + m0 + ".weight' is a bf16 MTP expert in the int8 export - its head's "
                             "experts are shipped int8 g64 (the load-time RTN makes int4 g64 only)");
  return f;
}

std::vector<std::string> q4_expected_names(const Qwen4ExpDesc& d, const model::Q4Forms& f, bool mtp) {
  const std::string P = d.prefix;
  std::vector<std::string> v = {P + "embed_tokens.weight", "lm_head.weight"};
  hc_names(v, P + "hyper_connection_mixer", false);
  const bool dq = f.dense == Q4Form::Int4, sq = f.shared == Q4Form::Int4;
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string b = Qwen4ExpDesc::layer_prefix(l);
    hc_names(v, b + "attn_hyper_connection", true);
    hc_names(v, b + "mlp_hyper_connection", true);
    if (d.dense())
      for (const char* m : kMlp) lin(v, b + "mlp." + m, dq);
    else
      moe_names(v, d, b, true, sq);
    if (!d.is_qsa(l)) {
      for (const char* n : {"linear_attn.A_log", "linear_attn.dt_bias", "linear_attn.conv1d.weight",
                            "linear_attn.norm.weight", "linear_attn.in_proj_a.weight", "linear_attn.in_proj_b.weight"})
        v.push_back(b + n);
      for (const char* n : kGdnDense) lin(v, b + n, dq);
    } else {
      qsa_names(v, b, dq);
    }
    if (l == d.ple_layer) {
      const std::string p = b + "ple.";
      for (const char* n : {"conv1d.weight", "key_proj.weight", "value_proj.weight", "norm_conv.weight",
                            "norm_key.weight", "norm_query.weight", "ple_embedding.layer_multipliers",
                            "ple_embedding.ngram_heads_vocab_sizes", "ple_embedding.ngram_heads_offsets"})
        v.push_back(p + n);
    }
  }
  if (mtp) {
    const std::string b = "mtp.layers.0.";
    for (const char* n : {"mtp.fc_embedding.weight", "mtp.fc_hidden.weight", "mtp.pre_fc_norm_embedding.weight",
                          "mtp.pre_fc_norm_hidden.weight"})
      v.push_back(n);
    hc_names(v, "mtp.hyper_connection_mixer", false);
    hc_names(v, b + "attn_hyper_connection", true);
    hc_names(v, b + "mlp_hyper_connection", true);
    if (d.dense())   // the head's MLP is the model's kind, bf16 (q4_mtp_desc)
      for (const char* m : kMlp) lin(v, b + "mlp." + m, false);
    else
      moe_names(v, d, b, f.mtp_experts == Q4Form::Int4, false);
    qsa_names(v, b, false);
  }
  return v;
}

std::vector<float> q4_rope_table(const Qwen4ExpDesc& d, uint32_t max_len) {
  return bf16_rope_table(d.rope_dims, float(d.rope_theta), max_len);   // 1e7 is exact in fp32
}

std::vector<uint16_t> q4_hc_sig_table() {
  std::vector<uint16_t> t(65536);
  for (uint32_t h = 0; h < t.size(); ++h)
    t[h] = common::f32_to_bf16(1.0f / (1.0f + common::exp_torch(-common::bf16_to_f32(uint16_t(h)))));
  return t;
}

Q4LayerBytes Q4HostLayer::bytes() const {
  Q4LayerBytes b;
  b.hc_attn = hc_attn.size();
  b.hc_mlp = hc_mlp.size();
  b.gdn_qkvz = gdn_qkvz.bytes();
  b.gdn_ab = gdn_ab.bytes();
  b.gdn_out = gdn_out.bytes();
  b.gdn_small = gdn_small.size();
  b.qsa_qkvg = qsa_qkvg.bytes();
  b.qsa_idx = qsa_idx.bytes();
  b.qsa_o = qsa_o.bytes();
  b.qsa_small = qsa_small.size();
  b.router = router.bytes();
  b.gate_up = gate_up.size() * 4;
  b.down = down.size() * 4;
  b.shared_gate_up = shared_gate_up;   // one allocation, split where q4_shared_gate_up_bytes says
  b.shared_down = shared.size() - shared_gate_up;
  b.mlp_gate_up = mlp_gate_up.bytes();
  b.mlp_down = mlp_down.bytes();
  b.ple = ple.size();
  return b;
}

bool q4_ple_shard(const Qwen4ExpDesc& d, const std::string& name) {
  return starts_with(name, Qwen4ExpDesc::layer_prefix(d.ple_layer) + kPleShards);
}

Q4Checkpoint::Q4Checkpoint(const Qwen4ExpDesc& d, const SafetensorsSet& set) : d_(d), set_(set) {}

void Q4Checkpoint::check_names(bool mtp) const {
  const std::vector<std::string> exp = q4_expected_names(d_, d_.forms, mtp);
  const std::set<std::string> all(exp.begin(), exp.end());
  const std::string shards = Qwen4ExpDesc::layer_prefix(d_.ple_layer) + kPleShards;
  std::string bad;
  size_t n_bad = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (all.contains(name)) continue;
    if (starts_with(name, "model.visual.") || starts_with(name, shards) || (!mtp && starts_with(name, "mtp."))) continue;
    if (ends_with(name, ".g_idx") && all.contains(name.substr(0, name.size() - 6) + ".qweight")) continue;
    if (n_bad++ < 5) bad += (bad.empty() ? "" : ", ") + name;
  }
  if (n_bad != 0)
    throw std::runtime_error("load_qwen4exp: the checkpoint has " + std::to_string(n_bad) + " tensor(s) " + d_.name +
                             " (model/qwen4exp.h; dense " + model::q4_form_name(d_.forms.dense) + ", shared " +
                             model::q4_form_name(d_.forms.shared) + ", experts g64) does not describe: " + bad +
                             (n_bad > 5 ? ", ..." : "") +
                             " - refusing to guess what they are (a quantised router or HC, an extra expert or layer, "
                             "another packing are all outside the one supported format)");
  for (const std::string& name : exp) {
    if (ends_with(name, ".qzeros")) continue;   // never read; assert_quant_invariants checks it when shipped
    if (!set_.tensors().contains(name))
      throw std::runtime_error("load_qwen4exp: the checkpoint has no tensor '" + name + "', which " + d_.name + " needs" +
                               (starts_with(name, "mtp.") ? " for its MTP head (load without --spec mtp)" : ""));
  }
}

LinearSrc Q4Checkpoint::int4(const std::string& prefix, uint32_t K, uint32_t N) {
  const uint32_t bits = d_.forms.bits;   // the export's width (q4_forms): GPTQ int4, or int8 on the W8A16 export
  LinearSrc s = LinearSrc::classify(set_, prefix, bits);
  if (s.kind != WKind::Int4 || s.packing != Int4Packing::Gptq)
    throw std::runtime_error("load_qwen4exp: '" + prefix + "' is not an int" + std::to_string(bits) + " GPTQ linear; " +
                             d_.name + " reads it as int" + std::to_string(bits) + " (auto_round:auto_gptq)");
  if (s.K != K || s.N != N)
    throw std::runtime_error("load_qwen4exp: '" + prefix + "' is K=" + std::to_string(s.K) + " N=" + std::to_string(s.N) +
                             ", the descriptor says K=" + std::to_string(K) + " N=" + std::to_string(N));
  if (s.group != 64)
    throw std::runtime_error("load_qwen4exp: '" + prefix + ".scales' is g" + std::to_string(s.group) +
                             ", expected g64 (the export is int" + std::to_string(bits) + " g64 everywhere)");
  for (const std::string& suffix : s.suffixes()) consumed_.insert(prefix + suffix);
  return s;
}

LinearSrc Q4Checkpoint::bf16(const std::string& prefix, uint32_t K, uint32_t N) {
  LinearSrc s = LinearSrc::classify(set_, prefix);
  if (s.kind != WKind::Bf16)
    throw std::runtime_error("load_qwen4exp: '" + prefix + "' is int4; " + d_.name + " keeps it bf16");
  if (s.K != K || s.N != N)
    throw std::runtime_error("load_qwen4exp: '" + prefix + ".weight' is [" + std::to_string(s.N) + "][" +
                             std::to_string(s.K) + "], the descriptor says [" + std::to_string(N) + "][" +
                             std::to_string(K) + "]");
  consumed_.insert(prefix + ".weight");
  return s;
}

TensorInfo Q4Checkpoint::take(const std::string& name, uint64_t elems, const char* dtype) {
  auto it = set_.tensors().find(name);
  if (it == set_.tensors().end()) throw std::runtime_error("load_qwen4exp: no tensor '" + name + "'");
  const TensorInfo t = it->second;   // a copy (loader.cc's -Wdangling-reference note)
  if (t.dtype != dtype)
    throw std::runtime_error("load_qwen4exp: '" + name + "' is " + t.dtype + ", expected " + dtype);
  uint64_t n = 1;
  for (uint64_t x : t.shape) n *= x;
  if (n != elems)
    throw std::runtime_error("load_qwen4exp: '" + name + "' has " + std::to_string(n) + " elements, expected " +
                             std::to_string(elems));
  consumed_.insert(name);
  return t;
}

void Q4Checkpoint::widen(const TensorInfo& t, float* dst) const {
  const uint8_t* p = set_.data(t);
  check_align(p, 2, "a bf16 tensor");
  const uint16_t* w = reinterpret_cast<const uint16_t*>(p);
  const size_t n = set_.bytes(t) / 2;
  for (size_t i = 0; i < n; ++i) dst[i] = common::bf16_to_f32(w[i]);
}

// Qwen's (1 + w) RMSNorm weight baked to fp32 at load: float(1) + float(w), stored fp32 - the reference
// computes the whole product in fp32 (loader.cc's SmallBake::OnePlusWFp32).
void Q4Checkpoint::one_plus_w(const std::string& name, uint32_t n, uint8_t* dst) {
  const TensorInfo t = take(name, n);
  const uint8_t* p = set_.data(t);
  check_align(p, 2, name);
  const uint16_t* w = reinterpret_cast<const uint16_t*>(p);
  float* f = reinterpret_cast<float*>(dst);
  for (uint32_t i = 0; i < n; ++i) f[i] = 1.0f + common::bf16_to_f32(w[i]);
}

void Q4Checkpoint::dense(const Qwen4ExpDesc& d, const std::string& lp, Q4LinearId id, Q4HostWeight& out,
                         Q4HostLayer& L) {
  const model::Q4Linear fl = d.linear(id);
  const model::GemvShape& sh = fl.shape;
  // Each part's N: the descriptor's columns split as the checkpoint ships them.
  std::vector<uint32_t> part_n;
  switch (id) {
    case Q4LinearId::GdnQkvz: part_n = {d.conv_rows(), d.gdn_z_n()}; break;
    case Q4LinearId::GdnAb: part_n = {d.gdn_v_heads, d.gdn_v_heads}; break;
    case Q4LinearId::QsaQkvg: part_n = {2 * d.q_n(), d.kv_n(), d.kv_n()}; break;
    case Q4LinearId::GdnOut:
    case Q4LinearId::QsaO: part_n = {d.hidden}; break;
    case Q4LinearId::QsaIdx: part_n = {d.idx_n()}; break;
    case Q4LinearId::MlpGateUp: part_n = {d.dense_inter, d.dense_inter}; break;
    case Q4LinearId::MlpDown: part_n = {d.hidden}; break;
    default: throw std::logic_error("Q4Checkpoint::dense: not a per-layer dense row");
  }
  out.clear();
  out.shape = sh;
  out.kind = fl.kind;
  if (fl.kind == model::WeightKind::Int4) {
    std::vector<LinearSrc> srcs;
    std::vector<common::Part> parts;
    srcs.reserve(fl.parts.size());
    for (const auto& [part, n] : std::views::zip(fl.parts, part_n)) {
      srcs.push_back(int4(lp + part, sh.K, n));
      parts.push_back({srcs.back().qweight, srcs.back().scales, srcs.back().N});
      L.src_int4_bytes += int4_src_bytes(srcs.back());
    }
    const bool i8 = sh.layout == 4;   // the int8 export's layout 4: [K/4][N] words
    out.words.resize(size_t(sh.K / (i8 ? 4 : 8)) * sh.N);
    out.scales.resize(size_t(sh.K / 64) * sh.N);
    // gate||up: Qwen3.8-27B's 16-column interleave (prep_silu_mul's gflat / uflat), the rest in column order
    const std::vector<common::ColSource> cols = fl.fuse == model::Fuse::Interleave16
                                                    ? common::cols_interleave16(parts[0], parts[1])
                                                    : common::cols_concat(parts);
    if (i8)
      common::repack_int8_layout0_cols(sh.K, sh.N, cols, out.words.data(), out.scales.data());
    else
      common::repack_int4_layout0_cols(sh.K, sh.N, cols, out.words.data(), out.scales.data());
    return;
  }
  if (fl.fuse == model::Fuse::Interleave16) {   // the MTP head's bf16 gate||up
    const LinearSrc g = bf16(lp + fl.parts[0], sh.K, part_n[0]), u = bf16(lp + fl.parts[1], sh.K, part_n[1]);
    out.tiles.resize(size_t(sh.N) * sh.K);
    tiled_interleave16(g.weight, u.weight, part_n[0], sh.K, out.tiles.data());
    L.src_bf16_bytes += size_t(sh.N) * sh.K * 2;
    return;
  }
  // bf16: the parts' [N_i][K] rows stacked in column order, zero rows to the padded N (a||b), then tiles.
  std::vector<uint16_t> rows(size_t(sh.N) * sh.K, 0);
  size_t at = 0;
  for (const auto& [part, n] : std::views::zip(fl.parts, part_n)) {
    const LinearSrc s = bf16(lp + part, sh.K, n);
    std::memcpy(rows.data() + at, s.weight, size_t(s.N) * s.K * 2);
    at += size_t(s.N) * s.K;
    L.src_bf16_bytes += size_t(s.N) * s.K * 2;
  }
  out.tiles.resize(rows.size());
  common::repack_bf16_tiled(rows.data(), sh.K, sh.N, out.tiles.data());
}

void Q4Checkpoint::hc(const std::string& base, bool inject, std::vector<uint8_t>& out, Q4HostLayer& L) {
  const Q4HcOffsets o = q4_hc_offsets(d_, inject);
  const uint32_t HC = d_.hc_n();
  out.assign(o.total, 0);
  std::vector<uint16_t> rows(size_t(o.down_n) * HC, 0);
  const LinearSrc dn = bf16(base + ".input_mix_weight_down", HC, d_.hc_low);
  std::memcpy(rows.data(), dn.weight, size_t(d_.hc_low) * HC * 2);
  L.src_bf16_bytes += size_t(d_.hc_low) * HC * 2;
  if (inject) {
    const LinearSrc inj = bf16(base + ".block_inject_weight", HC, d_.hc);
    std::memcpy(rows.data() + size_t(d_.hc_low) * HC, inj.weight, size_t(d_.hc) * HC * 2);
    L.src_bf16_bytes += size_t(d_.hc) * HC * 2;
  }
  const LinearSrc up = bf16(base + ".input_mix_weight_up", d_.hc_low, HC);
  // int8 tiles, their fp16 scales right after them (q4_hc.cl reads them there)
  quantise_int8_g32_tiled(rows.data(), HC, o.down_n, reinterpret_cast<int8_t*>(out.data() + o.down),
                          reinterpret_cast<uint16_t*>(out.data() + o.down + size_t(HC) * o.down_n));
  quantise_int8_g32_tiled(up.weight, d_.hc_low, HC, reinterpret_cast<int8_t*>(out.data() + o.up),
                          reinterpret_cast<uint16_t*>(out.data() + o.up + size_t(d_.hc_low) * HC));
  L.src_bf16_bytes += size_t(d_.hc_low) * HC * 2;
  one_plus_w(base + ".hc_norm.weight", HC, out.data() + o.norm);
  L.src_bf16_bytes += size_t(HC) * 2;
}

void Q4Checkpoint::moe(const Qwen4ExpDesc& d, uint32_t layer, const std::string& lp, bool mtp, Q4HostLayer& L) {
  const uint32_t H = d.hidden, I = d.moe_inter, SI = d.shared_inter, E = d.experts, RN = d.router_n();
  // The router: rows 0..E-1 mlp.gate, row E shared_expert_gate, zero rows to router_n; bf16 tiles.
  {
    const LinearSrc r = bf16(lp + "mlp.gate", H, E);
    const LinearSrc g = bf16(lp + "mlp.shared_expert_gate", H, 1);
    std::vector<uint16_t> rows(size_t(RN) * H, 0);
    std::memcpy(rows.data(), r.weight, size_t(E) * H * 2);
    std::memcpy(rows.data() + size_t(E) * H, g.weight, size_t(H) * 2);
    L.router.clear();
    L.router.shape = {H, RN, 1, 0};
    L.router.kind = model::WeightKind::Bf16;
    L.router.tiles.resize(rows.size());
    common::repack_bf16_tiled(rows.data(), H, RN, L.router.tiles.data());
    L.src_bf16_bytes += size_t(E + 1) * H * 2;
  }
  // The shared expert: one allocation, gate||up then down.
  {
    const std::string sp = lp + "mlp.shared_expert.";
    const size_t gu = q4_shared_gate_up_bytes(d), dnb = q4_shared_down_bytes(d);
    L.shared.assign(gu + dnb, 0);
    L.shared_gate_up = gu;
    if (d.forms.shared == Q4Form::Int4) {
      const LinearSrc g = int4(sp + "gate_proj", H, SI), u = int4(sp + "up_proj", H, SI);
      const LinearSrc dn = int4(sp + "down_proj", SI, H);
      const auto l1 = d.forms.int8() ? common::repack_int8_layout1_cols : common::repack_int4_layout1_cols;
      l1(H, 2 * SI, common::cols_interleave16({g.qweight, g.scales, g.N}, {u.qweight, u.scales, u.N}),
         reinterpret_cast<uint32_t*>(L.shared.data()));
      l1(SI, H, common::cols_concat({{dn.qweight, dn.scales, dn.N}}), reinterpret_cast<uint32_t*>(L.shared.data() + gu));
      L.src_int4_bytes += int4_src_bytes(g) + int4_src_bytes(u) + int4_src_bytes(dn);
    } else {
      const LinearSrc g = bf16(sp + "gate_proj", H, SI), u = bf16(sp + "up_proj", H, SI);
      const LinearSrc dn = bf16(sp + "down_proj", SI, H);
      tiled_interleave16(g.weight, u.weight, SI, H, reinterpret_cast<uint16_t*>(L.shared.data()));
      common::repack_bf16_tiled(dn.weight, SI, H, reinterpret_cast<uint16_t*>(L.shared.data() + gu));
      L.src_bf16_bytes += size_t(3) * SI * H * 2;
    }
  }
  // The routed experts: layout-1 blocks, block e at e x block (gate||up interleave16). The MTP head's bf16
  // experts are RTN-quantised to int4 g64 first (rule). An int3 layer: its 104-u32 tiles from GPTQ's 3-bit stream,
  // the codes and scales copied, the stored (rotated) basis kept.
  const size_t gu_words = q4_gate_up_block_bytes(d, layer) / 4, dn_words = q4_down_block_bytes(d, layer) / 4;
  L.gate_up.assign(gu_words * E, 0);
  L.down.assign(dn_words * E, 0);
  if (!mtp && d.forms.int3(layer)) {
    struct Src3 {
      const uint32_t* qweight;
      const uint16_t* scales;
      uint32_t N;
    };
    const auto int3 = [&](const std::string& p, uint32_t K, uint32_t N) {
      const TensorInfo q = take(p + ".qweight", uint64_t(K) * 3 / 32 * N, "I32");
      const TensorInfo sc = take(p + ".scales", uint64_t(K / 64) * N, "F16");
      if (q.shape.size() != 2 || q.shape[0] != K * 3 / 32 || q.shape[1] != N)
        throw std::runtime_error("load_qwen4exp: '" + p + ".qweight' is not int3 [" + std::to_string(K * 3 / 32) + "][" +
                                 std::to_string(N) + "]");
      check_align(set_.data(q), 4, p + ".qweight");
      check_align(set_.data(sc), 2, p + ".scales");
      L.src_int4_bytes += size_t(K * 3 / 32) * N * 4 + size_t(K / 64) * N * 2;
      return Src3{reinterpret_cast<const uint32_t*>(set_.data(q)), reinterpret_cast<const uint16_t*>(set_.data(sc)), N};
    };
    std::vector<std::array<Src3, 3>> src;
    src.reserve(E);
    for (uint32_t e = 0; e < E; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      src.push_back({int3(ep + "gate_proj", H, I), int3(ep + "up_proj", H, I), int3(ep + "down_proj", I, H)});
    }
    common::parallel_for(E, 0, [&](size_t e) {
      const auto& [g, u, dn] = src[e];
      common::repack_int3_layout1_cols(H, 2 * I,
                                       common::cols_interleave16({g.qweight, g.scales, g.N}, {u.qweight, u.scales, u.N}),
                                       L.gate_up.data() + e * gu_words);
      common::repack_int3_layout1_cols(I, H, common::cols_concat({{dn.qweight, dn.scales, dn.N}}),
                                       L.down.data() + e * dn_words);
    });
    return;
  }
  const bool rtn = mtp && d.forms.mtp_experts == Q4Form::Bf16;
  std::vector<uint32_t> qg, qu, qd;
  std::vector<uint16_t> sg, su, sd;
  if (rtn) {
    qg.resize(size_t(H / 8) * I);
    qu.resize(qg.size());
    sg.resize(size_t(H / 64) * I);
    su.resize(sg.size());
    qd.resize(size_t(I / 8) * H);
    sd.resize(size_t(I / 64) * H);
  }
  if (!rtn) {
    // The names are looked up (and marked consumed) in order, then the experts repacked on the cores: each writes its
    // own blocks, so the bytes are the one-thread loop's.
    std::vector<std::array<LinearSrc, 3>> src;
    src.reserve(E);
    for (uint32_t e = 0; e < E; ++e) {
      const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
      src.push_back({int4(ep + "gate_proj", H, I), int4(ep + "up_proj", H, I), int4(ep + "down_proj", I, H)});
      for (const LinearSrc& x : src.back()) L.src_int4_bytes += int4_src_bytes(x);
    }
    // the int8 export's blocks (the MTP head's too) in its 264-u32 tiles
    const auto l1 = d.forms.int8() ? common::repack_int8_layout1_cols : common::repack_int4_layout1_cols;
    common::parallel_for(E, 0, [&](size_t e) {
      const auto& [g, u, dn] = src[e];
      l1(H, 2 * I, common::cols_interleave16({g.qweight, g.scales, g.N}, {u.qweight, u.scales, u.N}),
         L.gate_up.data() + e * gu_words);
      l1(I, H, common::cols_concat({{dn.qweight, dn.scales, dn.N}}), L.down.data() + e * dn_words);
    });
    return;
  }
  for (uint32_t e = 0; e < E; ++e) {   // the MTP head's bf16 experts, RTN first
    const std::string ep = lp + "mlp.experts." + std::to_string(e) + ".";
    const LinearSrc g = bf16(ep + "gate_proj", H, I), u = bf16(ep + "up_proj", H, I);
    const LinearSrc dn = bf16(ep + "down_proj", I, H);
    rtn_int4_g64(g.weight, H, I, qg.data(), sg.data());
    rtn_int4_g64(u.weight, H, I, qu.data(), su.data());
    rtn_int4_g64(dn.weight, I, H, qd.data(), sd.data());
    const common::Part pg{qg.data(), sg.data(), I}, pu{qu.data(), su.data(), I}, pd{qd.data(), sd.data(), H};
    L.src_bf16_bytes += size_t(3) * I * H * 2;
    common::repack_int4_layout1_cols(H, 2 * I, common::cols_interleave16(pg, pu), L.gate_up.data() + size_t(e) * gu_words);
    common::repack_int4_layout1_cols(I, H, common::cols_concat({pd}), L.down.data() + size_t(e) * dn_words);
  }
}

void Q4Checkpoint::ffn(const Qwen4ExpDesc& d, uint32_t layer, const std::string& lp, bool mtp, Q4HostLayer& L) {
  if (!d.dense()) return moe(d, layer, lp, mtp, L);
  dense(d, lp, Q4LinearId::MlpGateUp, L.mlp_gate_up, L);
  dense(d, lp, Q4LinearId::MlpDown, L.mlp_down, L);
}

void Q4Checkpoint::qsa(const Qwen4ExpDesc& d, const std::string& lp, Q4HostLayer& L) {
  dense(d, lp, Q4LinearId::QsaQkvg, L.qsa_qkvg, L);
  dense(d, lp, Q4LinearId::QsaIdx, L.qsa_idx, L);
  dense(d, lp, Q4LinearId::QsaO, L.qsa_o, L);
  const Q4QsaSmall s = q4_qsa_small(d);
  L.qsa_small.assign(s.total, 0);
  one_plus_w(lp + "self_attn.q_norm.weight", d.head_dim, L.qsa_small.data() + s.q_norm);
  one_plus_w(lp + "self_attn.k_norm.weight", d.head_dim, L.qsa_small.data() + s.k_norm);
  one_plus_w(lp + "self_attn.indexer.q_layernorm.weight", d.idx_dim, L.qsa_small.data() + s.idx_q_norm);
  one_plus_w(lp + "self_attn.indexer.k_layernorm.weight", d.idx_dim, L.qsa_small.data() + s.idx_k_norm);
  L.src_bf16_bytes += size_t(2 * d.head_dim + 2 * d.idx_dim) * 2;
}

void Q4Checkpoint::repack_layer(uint32_t layer, Q4HostLayer& out) {
  if (layer >= d_.layers)
    throw std::out_of_range("load_qwen4exp: layer " + std::to_string(layer) + " of " + std::to_string(d_.layers));
  const std::string lp = Qwen4ExpDesc::layer_prefix(layer);
  out = Q4HostLayer{};
  hc(lp + "attn_hyper_connection", true, out.hc_attn, out);
  hc(lp + "mlp_hyper_connection", true, out.hc_mlp, out);
  if (d_.is_qsa(layer)) {
    qsa(d_, lp, out);
  } else {
    dense(d_, lp, Q4LinearId::GdnQkvz, out.gdn_qkvz, out);
    dense(d_, lp, Q4LinearId::GdnAb, out.gdn_ab, out);
    dense(d_, lp, Q4LinearId::GdnOut, out.gdn_out, out);
    // The GDN small block (Qwen3.8's make_small_layout at this family's widths): conv taps widened, the decay
    // -exp(A_log) hoisted, dt_bias widened, the gated norm's plain w verbatim (bf16).
    const SmallLayout sl = q4_gdn_small(d_);
    out.gdn_small.assign(sl.gdn_block_bytes, 0);
    widen(take(lp + "linear_attn.conv1d.weight", uint64_t(d_.conv_rows()) * d_.conv_taps),
          reinterpret_cast<float*>(out.gdn_small.data() + sl.gdn_off_conv));
    {
      const TensorInfo a = take(lp + "linear_attn.A_log", d_.gdn_v_heads);
      std::vector<float> f(d_.gdn_v_heads);
      widen(a, f.data());
      float* dst = reinterpret_cast<float*>(out.gdn_small.data() + sl.gdn_off_nega);
      for (uint32_t i = 0; i < d_.gdn_v_heads; ++i) dst[i] = -std::exp(f[i]);
    }
    widen(take(lp + "linear_attn.dt_bias", d_.gdn_v_heads),
          reinterpret_cast<float*>(out.gdn_small.data() + sl.gdn_off_dtbias));
    {
      const TensorInfo n = take(lp + "linear_attn.norm.weight", d_.gdn_head);
      std::memcpy(out.gdn_small.data() + sl.gdn_off_gated_norm, set_.data(n), size_t(d_.gdn_head) * 2);
    }
    out.src_bf16_bytes += (size_t(d_.conv_rows()) * d_.conv_taps + 2 * d_.gdn_v_heads + d_.gdn_head) * 2;
  }
  ffn(d_, layer, lp, false, out);
  if (layer == d_.ple_layer) {
    const std::string pp = lp + "ple.";
    const Q4PleOffsets o = q4_ple_offsets(d_);
    out.ple.assign(o.total, 0);
    {
      std::vector<uint16_t> rows(size_t(d_.ple_kv_n()) * d_.ple_e());
      const LinearSrc k = bf16(pp + "key_proj", d_.ple_e(), d_.hc_n());
      const LinearSrc v = bf16(pp + "value_proj", d_.ple_e(), d_.hidden);
      std::memcpy(rows.data(), k.weight, size_t(d_.hc_n()) * d_.ple_e() * 2);
      std::memcpy(rows.data() + size_t(d_.hc_n()) * d_.ple_e(), v.weight, size_t(d_.hidden) * d_.ple_e() * 2);
      common::repack_bf16_tiled(rows.data(), d_.ple_e(), d_.ple_kv_n(), reinterpret_cast<uint16_t*>(out.ple.data() + o.kv));
      out.src_bf16_bytes += rows.size() * 2;
    }
    one_plus_w(pp + "norm_key.weight", d_.hc_n(), out.ple.data() + o.norm_key);
    one_plus_w(pp + "norm_query.weight", d_.hc_n(), out.ple.data() + o.norm_query);
    one_plus_w(pp + "norm_conv.weight", d_.hc_n(), out.ple.data() + o.norm_conv);
    widen(take(pp + "conv1d.weight", uint64_t(d_.hc_n()) * d_.ple_conv_taps),
          reinterpret_cast<float*>(out.ple.data() + o.conv));
    out.src_bf16_bytes += size_t(d_.hc_n()) * (3 + d_.ple_conv_taps) * 2;
  }
}

void Q4Checkpoint::repack_mtp(Q4HostLayer& out) {
  const Qwen4ExpDesc m = q4_mtp_desc(d_);
  const std::string lp = "mtp.layers.0.";
  out = Q4HostLayer{};
  hc(lp + "attn_hyper_connection", true, out.hc_attn, out);
  hc(lp + "mlp_hyper_connection", true, out.hc_mlp, out);
  qsa(m, lp, out);
  ffn(m, kQ4MtpLayer, lp, true, out);
}

const uint16_t* Q4Checkpoint::embed() {
  const TensorInfo t = take(d_.prefix + "embed_tokens.weight", uint64_t(d_.vocab) * d_.hidden);
  check_align(set_.data(t), 2, "embed_tokens");
  return reinterpret_cast<const uint16_t*>(set_.data(t));
}

const uint16_t* Q4Checkpoint::lm_head() { return bf16("lm_head", d_.hidden, d_.vocab).weight; }

std::vector<uint8_t> Q4Checkpoint::final_mixer() {
  std::vector<uint8_t> out;
  Q4HostLayer scratch;
  hc(d_.prefix + "hyper_connection_mixer", false, out, scratch);
  return out;
}

std::vector<uint8_t> Q4Checkpoint::mtp_mixer() {
  std::vector<uint8_t> out;
  Q4HostLayer scratch;
  hc("mtp.hyper_connection_mixer", false, out, scratch);
  return out;
}

std::vector<uint8_t> Q4Checkpoint::mtp_fc() {
  const Q4MtpFcOffsets o = q4_mtp_fc_offsets(d_);
  std::vector<uint8_t> out(o.total, 0);
  const LinearSrc e = bf16("mtp.fc_embedding", d_.hidden, d_.hidden);
  const LinearSrc h = bf16("mtp.fc_hidden", d_.hidden, d_.hidden);
  common::repack_bf16_tiled(e.weight, d_.hidden, d_.hidden, reinterpret_cast<uint16_t*>(out.data() + o.fc_embedding));
  common::repack_bf16_tiled(h.weight, d_.hidden, d_.hidden, reinterpret_cast<uint16_t*>(out.data() + o.fc_hidden));
  one_plus_w("mtp.pre_fc_norm_embedding.weight", d_.hidden, out.data() + o.norm_embedding);
  one_plus_w("mtp.pre_fc_norm_hidden.weight", d_.hc_n(), out.data() + o.norm_hidden);
  return out;
}

Q4PleConstants Q4Checkpoint::ple_constants() {
  const std::string p = Qwen4ExpDesc::layer_prefix(d_.ple_layer) + "ple.ple_embedding.";
  const auto i64 = [&](const char* n, uint64_t elems) {
    const TensorInfo t = take(p + n, elems, "I64");
    check_align(set_.data(t), 8, p + n);
    const int64_t* v = reinterpret_cast<const int64_t*>(set_.data(t));
    std::vector<uint64_t> out(elems);
    for (uint64_t i = 0; i < elems; ++i) {
      if (v[i] < 0) throw std::runtime_error("load_qwen4exp: '" + p + n + "'[" + std::to_string(i) + "] is negative");
      out[i] = uint64_t(v[i]);
    }
    return out;
  };
  Q4PleConstants c;
  const std::vector<uint64_t> m = i64("layer_multipliers", d_.ngram);
  for (uint32_t i = 0; i < 3 && i < d_.ngram; ++i) c.multipliers[i] = m[i];
  c.sizes = i64("ngram_heads_vocab_sizes", d_.ple_heads);
  c.offsets = i64("ngram_heads_offsets", d_.ple_heads);
  return c;
}

size_t Q4Checkpoint::skip_layers_from(uint32_t from) {
  size_t n = 0;
  const std::string p = d_.prefix + "layers.";
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (!starts_with(name, p)) continue;
    const uint32_t l = uint32_t(std::stoul(name.substr(p.size())));
    if (l >= from && consumed_.insert(name).second) ++n;
  }
  return n;
}

void Q4Checkpoint::cached_layers(uint32_t end) {
  const std::string p = d_.prefix + "layers.";
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (starts_with(name, p) && uint32_t(std::stoul(name.substr(p.size()))) < end) consumed_.insert(name);
  }
}

size_t Q4Checkpoint::skip_prefix(const std::string& pre) {
  size_t n = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (starts_with(name, pre) && consumed_.insert(name).second) ++n;
  }
  return n;
}

size_t Q4Checkpoint::skip_ple_shards() { return skip_prefix(Qwen4ExpDesc::layer_prefix(d_.ple_layer) + kPleShards); }

size_t Q4Checkpoint::unconsumed(std::string* names) const {
  size_t n = 0;
  for (const auto& [name, info] : set_.tensors()) {
    (void)info;
    if (consumed_.contains(name) || ends_with(name, ".qzeros") || ends_with(name, ".g_idx")) continue;
    if (names && n < 5) *names += (names->empty() ? "" : ", ") + name;
    ++n;
  }
  return n;
}

// The W8A16 export (quantization_config bits 8, the quantizer repo's tools/quantize/quantize_qwen4.sh BITS=8): group
// 64, sym, no int3 rule or rotation, every extra_config entry bits 16 (left bf16) or bits 8 at g64 sym; read as
// parse's int4 form with the bits 8 entries taken out, then bits 8.
namespace {
QuantConfig check_int8_config(const common::json::Value& config) {
  using common::json::Value;
  const Value& qcv = config.at("quantization_config");
  const Value* gs = qcv.find("group_size");
  const Value* sy = qcv.find("sym");
  if (!gs || !gs->is_number() || gs->num() != 64 || !sy || !sy->is_bool() || !sy->boolean())
    throw std::runtime_error("quantization_config is bits 8 but not group_size 64 sym - this engine reads the int8 "
                             "export at g64, symmetric (the quantizer repo's tools/quantize/quantize_qwen4.sh BITS=8)");
  if (qcv.find("expert_rotation"))
    throw std::runtime_error("quantization_config.expert_rotation on a bits 8 export - the rotation belongs to the int3 "
                             "routed experts only");
  Value::Object rules;
  size_t int8 = 0;
  if (const Value* ec = qcv.find("extra_config"); ec && ec->is_object())
    for (const auto& [key, rule] : ec->obj()) {
      const Value* b = rule.is_object() ? rule.find("bits") : nullptr;
      const double mb = b && b->is_number() ? b->num() : 8;
      if (mb == 16) {
        rules.emplace(key, rule);
        continue;
      }
      const Value* rg = rule.is_object() ? rule.find("group_size") : nullptr;
      const Value* rs = rule.is_object() ? rule.find("sym") : nullptr;
      if (mb != 8 || (rg && (!rg->is_number() || rg->num() != 64)) || (rs && (!rs->is_bool() || !rs->boolean())))
        throw std::runtime_error("quantization_config.extra_config['" + key + "'] is not bits 16 nor int8 g64 sym - "
                                 "the int8 export quantises every module it packs at int8 g64 symmetric");
      ++int8;
    }
  Value::Object q = qcv.obj();
  q["bits"] = Value::make_num(4);
  q["extra_config"] = Value::make_obj(std::move(rules));
  Value::Object c = config.obj();
  c["quantization_config"] = Value::make_obj(std::move(q));
  QuantConfig out = QuantConfig::parse(Value::make_obj(std::move(c)));
  out.bits = 8;
  out.extra_int8 = int8;
  return out;
}
}  // namespace

QuantConfig check_qwen4exp_checkpoint_config(const common::json::Value& config) {
  using common::json::Value;
  const Value* qcv = config.find("quantization_config");
  if (qcv && qcv->is_object())
    if (const Value* b = qcv->find("bits"); b && b->is_number() && b->num() == 8) return check_int8_config(config);
  const Value* ec = qcv && qcv->is_object() ? qcv->find("extra_config") : nullptr;
  if (!ec || !ec->is_object()) {
    if (qcv && qcv->is_object() && qcv->find("expert_rotation"))
      throw std::runtime_error("quantization_config.expert_rotation without an int3 experts rule in extra_config - the "
                               "rotation belongs to the int3 routed experts only");
    return QuantConfig::parse(config);
  }
  // The int3 rule: taken out of extra_config before parse (which implements 4 and 16), checked here.
  Value::Object rules = ec->obj();
  size_t int3 = 0;
  for (auto it = rules.begin(); it != rules.end();) {
    const Value* b = it->second.is_object() ? it->second.find("bits") : nullptr;
    if (!b || !b->is_number() || b->num() != 3) {
      ++it;
      continue;
    }
    const std::string& key = it->first;
    const Value* gs = it->second.find("group_size");
    const Value* sy = it->second.find("sym");
    if (!ends_with(key, "layers.*.mlp.experts.*"))
      throw std::runtime_error("quantization_config.extra_config['" + key + "'] has bits=3 - this engine reads int3 for "
                               "the routed experts only ('<prefix>layers.*.mlp.experts.*')");
    if (!gs || !gs->is_number() || gs->num() != 64 || !sy || !sy->is_bool() || !sy->boolean())
      throw std::runtime_error("quantization_config.extra_config['" + key + "'] is int3 but not g64 sym - this engine "
                               "reads the int3 experts at group_size 64, symmetric");
    ++int3;
    it = rules.erase(it);
  }
  const Value* rot = qcv->find("expert_rotation");
  uint32_t block = 0;
  if (rot) {
    const auto field = [&](const char* k) -> std::string {
      const Value* v = rot->is_object() ? rot->find(k) : nullptr;
      if (!v) return "";
      return v->is_string() ? v->str() : v->is_number() ? std::to_string(int64_t(v->num())) : "?";
    };
    if (field("type") != "hadamard" || field("block") != "128" || field("dims") != "input" ||
        field("norm") != "orthonormal")
      throw std::runtime_error("quantization_config.expert_rotation is type '" + field("type") + "' block '" +
                               field("block") + "' dims '" + field("dims") + "' norm '" + field("norm") +
                               "' - this engine rotates by an orthonormal Hadamard-128 on the input only");
    block = 128;
  }
  if (int3 != 0 && block == 0)
    throw std::runtime_error("quantization_config.extra_config has int3 routed experts but no expert_rotation - this "
                             "engine reads int3 experts only with their Hadamard-128 input rotation");
  if (int3 == 0 && block != 0)
    throw std::runtime_error("quantization_config.expert_rotation without an int3 experts rule in extra_config - the "
                             "rotation belongs to the int3 routed experts only");
  Value::Object q = qcv->obj();
  q["extra_config"] = Value::make_obj(std::move(rules));
  Value::Object c = config.obj();
  c["quantization_config"] = Value::make_obj(std::move(q));
  QuantConfig out = QuantConfig::parse(Value::make_obj(std::move(c)));
  out.extra_int3 = int3;
  out.expert_rot_block = block;
  return out;
}

}  // namespace loader
