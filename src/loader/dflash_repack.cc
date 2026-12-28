#include "loader/dflash_repack.h"

#include <algorithm>
#include <cstring>
#include <fstream>
#include <map>
#include <numeric>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <thread>

#include "common/bf16.h"
#include "common/json.h"
#include "common/repack.h"
#include "kernels/dflash_dims.h"
#include "loader/lm_head_int8.h"
#include "loader/quant.h"
#include "loader/rtn.h"
#include "loader/snapshot.h"

// dflash_repack.cc - the host half of the DFlash drafter loader (dflash_repack.h has the contract).
namespace loader {
namespace {

[[noreturn]] void refuse(const std::string& dir, const std::string& what) {
  throw std::runtime_error("DFlash drafter " + dir + ": " + what);
}

std::string with_slash(std::string p) {
  if (!p.empty() && p.back() != '/') p += '/';
  return p;
}

bool exists(const std::string& p) { return bool(std::ifstream(p)); }

}  // namespace

const char* draft_format_name(DraftFormat f) {
  return f == DraftFormat::Int8 ? "int8" : f == DraftFormat::Int4G64 ? "int4" : "bf16";
}
bool parse_draft_format(const std::string& s, DraftFormat& out) {
  if (s == "bf16") return out = DraftFormat::Bf16, true;
  if (s == "int8") return out = DraftFormat::Int8, true;
  return false;
}

std::string dflash_canon(const std::string& name) {
  std::string n = name;
  if (n.rfind("model.", 0) == 0) n = n.substr(6);
  for (const auto& [a, b] : {std::pair<const char*, const char*>{"midlayer.", "layers.0."},
                             {"encoder.output_norm_enc.", "hidden_norm."},
                             {"encoder.fc.", "fc."}}) {
    for (size_t at = n.find(a); at != std::string::npos; at = n.find(a, at + std::strlen(b)))
      n.replace(at, std::strlen(a), b);
  }
  return n;
}

std::vector<std::string> dflash_expected_names(const model::DFlashDesc& d) {
  std::vector<std::string> v = {"fc.weight", "hidden_norm.weight", "norm.weight"};
  for (uint32_t l = 0; l < d.layers; ++l) {
    const std::string L = "layers." + std::to_string(l) + ".";
    for (const char* n : {"input_layernorm.weight", "post_attention_layernorm.weight", "self_attn.q_proj.weight",
                          "self_attn.k_proj.weight", "self_attn.v_proj.weight", "self_attn.o_proj.weight",
                          "self_attn.q_norm.weight", "self_attn.k_norm.weight", "mlp.gate_proj.weight",
                          "mlp.up_proj.weight", "mlp.down_proj.weight"})
      v.push_back(L + n);
    if (d.v2())
      for (const char* n : {"attention_conv.base_kernel", "attention_conv.kernel_projection.weight",
                            "mlp_conv.base_kernel", "mlp_conv.kernel_projection.weight"})
        v.push_back(L + n);
  }
  if (d.v2())
    for (const char* n : {"candidate_selector.hidden_projection.weight", "candidate_selector.predecessor_codebook",
                          "candidate_selector.successor_codebook"})
      v.push_back(n);
  if (d.dspine())   // the code bridge our export ships (its codebook, zero terminal projection and version scalars not)
    for (const char* n : {"early_read_weights", "read_weight", "feature_write_weights", "gate.weight", "gate.bias",
                          "predecessor_gate.weight", "prev.weight"})
      v.push_back(std::string(kDSpineBridge) + n);
  if (d.dspark()) {   // Kolibri DSpark: the Markov head, and the confidence head when it ships (read for its shape only)
    v.push_back("markov_head.markov_w1.weight");
    v.push_back("markov_head.markov_w2.weight");
    if (d.conf_in) {
      v.push_back("confidence_head.proj.weight");
      v.push_back("confidence_head.proj.bias");
    }
  }
  std::sort(v.begin(), v.end());
  return v;
}

DFlashCheckpoint::DFlashCheckpoint(const std::string& snapshot_or_repo)
    : dir_(with_slash(resolve_snapshot(snapshot_or_repo))) {
  d_ = model::dflash_desc_from_config(read_json(dir_ + "config.json"));
  open_and_check();
}

DFlashCheckpoint::DFlashCheckpoint(const model::DFlashDesc& d, const std::string& snapshot_dir,
                                   bool require_packed_g64)
    : d_(d), dir_(with_slash(snapshot_dir)) {
  open_and_check(require_packed_g64);
}

void DFlashCheckpoint::open_and_check(bool require_packed_g64) {
  if (exists(dir_ + "mask_embedding.pt"))
    refuse(dir_, "ships mask_embedding.pt (a torch pickle, not read here): convert it with "
                 "tools/oracle/dflash_mask_embedding.py to mask_embedding.safetensors");
  set_ = std::make_unique<SafetensorsSet>(dir_, true);
  // The packed form (dflash_repack.h): the config's quantization_config, by the target loader's rules.
  std::optional<QuantConfig> qc;
  if (exists(dir_ + "config.json")) {
    const common::json::Value cfg = read_json(dir_ + "config.json");
    if (cfg.find("quantization_config")) qc = QuantConfig::parse(cfg);
  }
  packed_ = qc.has_value();
  const bool strict_g64 = packed_ && require_packed_g64;
  if (strict_g64 && (qc->compressed_tensors || qc->group_size != 64))
    refuse(dir_, "quantization_config must describe symmetric 4-bit GPTQ with group_size 64");
  // Canonical names, refusing what a drafter must not ship.
  std::map<std::string, std::string> canon;
  for (const auto& [name, t] : set_->tensors()) {
    (void)t;
    std::string c = dflash_canon(name);
    if (packed_) {
      // `.qweight` stands for the linear's `.weight`; its `.qzeros` / `.scales` / `.g_idx` are held by the quant scan
      // (below) and LinearSrc::classify (make_linear).
      const size_t dot = c.rfind('.');
      const std::string suffix = dot == std::string::npos ? c : c.substr(dot + 1);
      if (suffix == "qzeros" || suffix == "scales" || suffix == "g_idx") {
        if (!set_->tensors().contains(name.substr(0, name.rfind('.')) + ".qweight")) refuse(dir_, "unknown tensor " + name);
        continue;
      }
      if (suffix == "qweight") c = c.substr(0, dot) + ".weight";
    }
    for (const char* own : {"embed_tokens.weight", "lm_head.weight"})
      if (c == own)
        refuse(dir_, "ships " + name + ": a DFlash drafter shares the target's embedding and head and must not own "
                     "a copy");
    if (c == "d2t" || c == "t2d" || c.find(".d2t") != std::string::npos || c.find(".t2d") != std::string::npos)
      refuse(dir_, "ships " + name + ": a drafter vocabulary of its own (d2t / t2d) is not supported");
    if (c.find("mask_hidden") != std::string::npos)
      refuse(dir_, "ships " + name + ": DFlash ships no mask_hidden (qwen3_dflash.py:872)");
    if (!canon.emplace(c, name).second) refuse(dir_, "two tensors canonicalise to " + c);
  }
  const std::vector<std::string> want = dflash_expected_names(d_);
  for (const std::string& n : want)
    if (!canon.contains(n)) refuse(dir_, "missing tensor " + n);
  for (const auto& [c, name] : canon)
    if (!std::binary_search(want.begin(), want.end(), c)) refuse(dir_, "unknown tensor " + name);
  canon_.assign(canon.begin(), canon.end());

  // dtypes and shapes.
  const uint32_t H = d_.hidden;
  const std::string& fcn = canon.at("fc.weight");
  std::vector<uint64_t> fcs = set_->tensors().at(fcn).shape;
  if (fcn.size() > 8 && fcn.compare(fcn.size() - 8, 8, ".qweight") == 0 && fcs.size() == 2)
    fcs = {fcs[1], fcs[0] * 8};   // GPTQ's [K/8][N] words
  if (fcs.size() != 2 || fcs[0] != H || fcs[1] == 0 || fcs[1] % d_.taps.size())
    refuse(dir_, "fc.weight must be [hidden, taps x target hidden]");
  fc_k_ = uint32_t(fcs[1]);
  std::map<std::string, std::vector<uint64_t>> shape = {{"fc.weight", {H, fc_k_}},
                                                        {"hidden_norm.weight", {H}},
                                                        {"norm.weight", {H}}};
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const std::string L = "layers." + std::to_string(l) + ".";
    shape[L + "input_layernorm.weight"] = {H};
    shape[L + "post_attention_layernorm.weight"] = {H};
    shape[L + "self_attn.q_proj.weight"] = {d_.q_n(), H};
    shape[L + "self_attn.k_proj.weight"] = {d_.kv_n(), H};
    shape[L + "self_attn.v_proj.weight"] = {d_.kv_n(), H};
    shape[L + "self_attn.o_proj.weight"] = {H, d_.q_n()};
    shape[L + "self_attn.q_norm.weight"] = {d_.head_dim};
    shape[L + "self_attn.k_norm.weight"] = {d_.head_dim};
    shape[L + "mlp.gate_proj.weight"] = {d_.inter, H};
    shape[L + "mlp.up_proj.weight"] = {d_.inter, H};
    shape[L + "mlp.down_proj.weight"] = {H, d_.inter};
    if (d_.v2())
      for (const char* cv : {"attention_conv.", "mlp_conv."}) {
        shape[L + cv + "base_kernel"] = {2, d_.conv_taps, H};
        shape[L + cv + "kernel_projection.weight"] = {d_.kproj_n(), H};
      }
  }
  if (d_.v2()) {
    shape["candidate_selector.hidden_projection.weight"] = {d_.sel_rank, H};
    shape["candidate_selector.predecessor_codebook"] = {d_.vocab, d_.sel_rank};
    shape["candidate_selector.successor_codebook"] = {d_.vocab, d_.sel_rank};
  }
  if (d_.dspine()) {
    const std::string b = kDSpineBridge;
    const uint64_t C = d_.code_size, R = d_.sel_rank;
    shape[b + "early_read_weights"] = {d_.layers - 1, C, H};
    shape[b + "read_weight"] = {C, H};
    shape[b + "feature_write_weights"] = {d_.layers, H, R};
    shape[b + "gate.weight"] = shape[b + "predecessor_gate.weight"] = shape[b + "prev.weight"] = {R, C};
    shape[b + "gate.bias"] = {R};
  }
  if (d_.dspark()) {
    shape["markov_head.markov_w1.weight"] = {d_.vocab, d_.sel_rank};
    shape["markov_head.markov_w2.weight"] = {d_.vocab, d_.sel_rank};
    shape["confidence_head.proj.weight"] = {1, d_.conf_in};
    shape["confidence_head.proj.bias"] = {1};
  }
  const auto elements = [](const std::vector<uint64_t>& dims) {
    return std::accumulate(dims.begin(), dims.end(), size_t(1), std::multiplies<>{});
  };
  for (const auto& [c, name] : canon) {
    const TensorInfo& t = set_->tensors().at(name);
    std::vector<uint64_t> want = shape.at(c);
    const bool q = name.size() > 8 && name.compare(name.size() - 8, 8, ".qweight") == 0;
    if (strict_g64) {
      const bool linear = want.size() == 2 && c.ends_with(".weight");
      if (linear && !q) refuse(dir_, c + " must ship as a packed GPTQ linear");
      if (q && linear) {
        const uint64_t K = want[1], N = want[0];
        if (K % 64 || N % 16) refuse(dir_, name + " does not fit the int4 g64 tiles");
        const std::string base = name.substr(0, name.size() - 8);
        const auto check = [&](const char* suffix, const char* dtype, std::vector<uint64_t> dims,
                               size_t item_bytes, bool optional = false) {
          const std::string key = base + suffix;
          const auto it = set_->tensors().find(key);
          if (optional && it == set_->tensors().end()) return;
          if (it == set_->tensors().end() || it->second.dtype != dtype || it->second.shape != dims ||
              set_->bytes(it->second) != elements(dims) * item_bytes)
            refuse(dir_, key + " must have the " + dtype + " dtype and GPTQ g64 shape with matching data bytes");
        };
        check(".scales", "F16", {K / 64, N}, 2);
        check(".qzeros", "I32", {K / 64, N / 8}, 4);
        check(".g_idx", "I32", {K}, 4, true);
      }
    }
    if (q) {   // GPTQ's [K/8][N] words for the linear's [N][K]
      if (want.size() != 2 || want[1] % 8 || (strict_g64 && !c.ends_with(".weight")))
        refuse(dir_, name + " is packed, but " + c + " is not a linear");
      want = {want[1] / 8, want[0]};
    }
    if (t.dtype != (q ? "I32" : "BF16"))
      refuse(dir_, name + " is " + t.dtype + ", not " + (q ? "I32" : "BF16") +
                       " (our formats: the bf16 drafter, or its AutoRound int4 export)");
    if (t.shape != want) {
      std::string got;
      for (uint64_t s : t.shape) got += (got.empty() ? "" : ", ") + std::to_string(s);
      refuse(dir_, name + " has shape [" + got + "], not the config's");
    }
    if (set_->bytes(t) != elements(want) * (q ? 4 : 2))
      refuse(dir_, name + " has data bytes that do not match its shape and dtype");
  }
  if (packed_) {
    const QuantScan scan = assert_quant_invariants(*set_);
    if (!strict_g64 && !qc->desc_act_declared && scan.g_idx_tensors != 0)
      refuse(dir_, "config.json declares no desc_act but the checkpoint ships " + std::to_string(scan.g_idx_tensors) +
                       " g_idx tensors");
    check_quant_scan(*qc, scan);
  }

  // The mask embedding.
  if (exists(dir_ + "mask_embedding.safetensors")) {
    mask_path_ = dir_ + "mask_embedding.safetensors";
    MappedFile f(mask_path_);
    uint64_t hlen = 0;
    if (f.size() < 8) refuse(dir_, "mask_embedding.safetensors is truncated");
    std::memcpy(&hlen, f.data(), 8);
    if (hlen > f.size() - 8) refuse(dir_, "mask_embedding.safetensors: header length exceeds the file");
    const common::json::Value h =
        common::json::parse(std::string_view(reinterpret_cast<const char*>(f.data()) + 8, hlen));
    if (const common::json::Value* m = h.find("__metadata__"))
      if (const common::json::Value* id = m->find("mask_token_id"))
        if (!id->is_string() || id->str() != std::to_string(d_.mask_id))
          refuse(dir_, "mask_embedding.safetensors' mask_token_id does not match dflash_config.mask_token_id " +
                           std::to_string(d_.mask_id));
    const auto entries = SafetensorsSet::parse_header(f.data(), f.size());
    if (entries.size() != 1 || entries[0].first != "embedding")
      refuse(dir_, "mask_embedding.safetensors must hold exactly one tensor, `embedding`");
    const TensorInfo& t = entries[0].second;
    uint64_t n = 1;
    for (uint64_t s : t.shape) n *= s;
    if (n != H || (t.dtype != "BF16" && t.dtype != "F32"))
      refuse(dir_, "mask_embedding.safetensors' embedding must be [hidden] (or [1, hidden]) in BF16 or F32");
    if (t.end - t.begin != n * (t.dtype == "F32" ? 4 : 2) || 8 + hlen + t.end > f.size())
      refuse(dir_, "mask_embedding.safetensors' embedding has inconsistent data_offsets");
  }
}

uint64_t DFlashCheckpoint::content_key() const {
  uint64_t hash = 0xcbf29ce484222325ull;
  const auto mix = [&](uint8_t v) { hash = (hash ^ v) * 0x100000001b3ull; };
  std::ifstream config(dir_ + "config.json", std::ios::binary);
  for (char c; config.get(c);) mix(uint8_t(c));
  for (const auto& [name, tensor] : set_->tensors()) {
    for (char c : name) mix(uint8_t(c));
    const auto* data = set_->data(tensor);
    for (size_t i = 0; i < set_->bytes(tensor); ++i) mix(data[i]);
  }
  return hash ? hash : 1;
}

void DFlashCheckpoint::check_target(const model::ModelDesc& target, uint32_t target_vocab_rows) const {
  check_target(model::DFlashTargetShape{target.name, target.layers, target.hidden, target_vocab_rows});
}

void DFlashCheckpoint::check_target(const model::DFlashTargetShape& target) const {
  model::check_dflash_target(d_, target);
  if (fc_k_ != d_.fc_k(target.hidden))
    refuse(dir_, "fc.weight's K " + std::to_string(fc_k_) + " is not " + std::to_string(d_.taps.size()) +
                     " taps x the target's hidden " + std::to_string(target.hidden));
}

const uint16_t* DFlashCheckpoint::bf16(const std::string& c) const {
  auto it = std::lower_bound(canon_.begin(), canon_.end(), std::make_pair(c, std::string()));
  if (it == canon_.end() || it->first != c) refuse(dir_, "no tensor " + c);
  const TensorInfo& t = set_->tensors().at(it->second);
  return reinterpret_cast<const uint16_t*>(set_->data(t));
}

DFlashHostLinear dflash_candidate_head(const int8_t* tiled, const float* row_scales, uint32_t K, uint32_t N) {
  DFlashHostLinear h;
  h.K = K;
  h.N = N;
  h.kind = model::WeightKind::Int4;
  std::vector<uint32_t> q(size_t(K / 8) * N);
  std::vector<uint16_t> scales(size_t(K / 64) * N);
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t g = 0; g < K / 64; ++g) {
      auto at = [&](uint32_t k) { return tiled[int8_tiled_index(K, N, g * 64 + k, n)]; };   // the loader's order
      float amax = 0;
      for (uint32_t k = 0; k < 64; ++k) amax = std::fmax(amax, std::fabs(float(at(k)) * row_scales[n]));
      const uint16_t sh = common::kv8::f32_to_f16_rne(2.0f * amax / 15.0f);
      scales[size_t(g) * N + n] = sh;
      const float scale = common::f16_to_f32(sh);
      for (uint32_t j = 0; j < 8; ++j) {
        uint32_t word = 0;
        for (uint32_t t = 0; t < 8; ++t) {
          const uint32_t k = j * 8 + t;
          const float v = float(at(k)) * row_scales[n];
          const float code = scale > 0 ? std::rint(v / scale) + 8.0f : 8.0f;
          word |= uint32_t(std::fmin(std::fmax(code, 0.0f), 15.0f)) << (4 * t);
        }
        q[size_t(g * 8 + j) * N + n] = word;
      }
    }
  h.int4.resize(size_t(N / 16) * (K / 64) * 136);
  common::repack_int4_layout1(q.data(), scales.data(), K, N, h.int4.data());
  return h;
}

DFlashHostLinear dflash_candidate_head2(const int8_t* tiled, const float* row_scales, uint32_t K, uint32_t N) {
  DFlashHostLinear h;
  h.K = K;
  h.N = N;
  h.kind = model::WeightKind::Int4;   // a packed-integer head: the int4 vector carries the 2-bit tiles
  const uint32_t G = K / 64;
  h.int4.assign(size_t(N / 16) * G * 72, 0u);
  // Row blocks of 16 (one tile column each) split over the host's threads (it runs at every MTP load too);
  // every row is quantised as before, so the bytes do not depend on the split.
  const uint32_t blocks = N / 16, threads = std::max(1u, std::min(32u, std::thread::hardware_concurrency()));
  std::vector<std::thread> pool;
  for (uint32_t t = 0; t < threads; ++t)
    pool.emplace_back([&, t] {
  for (uint32_t n = blocks * t / threads * 16; n < blocks * (t + 1) / threads * 16; ++n)
    for (uint32_t g = 0; g < G; ++g) {
      auto value = [&](uint32_t k) {   // the loader's order (k-major at a head width)
        return float(tiled[int8_tiled_index(K, N, g * 64 + k, n)]) * row_scales[n];
      };
      float amax = 0;
      for (uint32_t k = 0; k < 64; ++k) amax = std::fmax(amax, std::fabs(value(k)));
      const uint16_t sh = common::kv8::f32_to_f16_rne(amax / 1.5f);
      const float scale = common::f16_to_f32(sh);
      uint32_t* tile = h.int4.data() + (size_t(n / 16) * G + g) * 72;
      for (uint32_t d = 0; d < 4; ++d) {
        uint32_t word = 0;
        for (uint32_t t = 0; t < 16; ++t) {
          const float c = scale > 0 ? std::rint(value(16 * d + t) / scale + 1.5f) : 1.0f;
          word |= uint32_t(std::fmin(std::fmax(c, 0.0f), 3.0f)) << (2 * t);
        }
        tile[d * 16 + n % 16] = word;
      }
      reinterpret_cast<uint16_t*>(tile + 64)[n % 16] = sh;
    }
    });
  for (std::thread& th : pool) th.join();
  return h;
}

DFlashHostLinear DFlashCheckpoint::make_linear(const std::vector<std::string>& parts, uint32_t K, DraftFormat f,
                                               unsigned threads) const {
  if (packed_ && f != DraftFormat::Int4G64)
    refuse(dir_, std::string("an AutoRound int4 drafter loads as int4 (its own packed linears), not ") +
                     draft_format_name(f));
  auto name_of = [&](const std::string& p) {
    return std::lower_bound(canon_.begin(), canon_.end(), std::make_pair(p, std::string()))->second;
  };
  DFlashHostLinear h;
  h.K = K;
  if (f == DraftFormat::Int4G64) {
    // Each part as GPTQ words [K/8][N_i] and f16 scales [K/64][N_i] - the checkpoint's own (packed), else rtn's of
    // its bf16 rows (per column, so the same as quantising the concatenated rows) - side by side in layout 1.
    if (K % 64) refuse(dir_, "an int4 g64 linear's K is not a multiple of 64: " + parts[0]);
    std::vector<LinearSrc> src;
    std::vector<std::vector<uint32_t>> rtn_q;
    std::vector<std::vector<uint16_t>> rtn_s;
    src.reserve(parts.size());
    rtn_q.reserve(parts.size());
    rtn_s.reserve(parts.size());
    std::vector<common::Part> cols;
    for (const std::string& p : parts) {
      const std::string name = name_of(p);
      src.push_back(LinearSrc::classify(*set_, name.substr(0, name.rfind('.'))));
      const LinearSrc& s = src.back();
      if (s.K != K) refuse(dir_, p + ": K " + std::to_string(s.K) + ", not " + std::to_string(K));
      if (s.kind == WKind::Bf16) {
        rtn_q.emplace_back(size_t(K / 8) * s.N);
        rtn_s.emplace_back(size_t(K / 64) * s.N);
        rtn_int4_g64(s.weight, K, s.N, rtn_q.back().data(), rtn_s.back().data());
        cols.push_back({rtn_q.back().data(), rtn_s.back().data(), s.N});
      } else {
        cols.push_back({s.qweight, s.scales, s.N});
      }
      h.N += s.N;
    }
    if (h.N % 16) refuse(dir_, "a linear's N is not a multiple of 16 (the GEMV tiles): " + parts[0]);
    h.kind = model::WeightKind::Int4;
    h.slices = kernels::dflash::int4_slices(K, h.N);
    h.int4.resize(size_t(h.N / 16) * (K / 64) * 136);
    common::repack_int4_layout1_cols(K, h.N, common::cols_concat(cols), h.int4.data());
    return h;
  }
  // Concatenate the parts' rows ([N_i][K] each, row-major) into one [N][K], then the device form.
  std::vector<uint16_t> rows;
  for (const std::string& p : parts) {
    const TensorInfo& t = set_->tensors().at(name_of(p));
    const uint16_t* src = bf16(p);
    rows.insert(rows.end(), src, src + (t.end - t.begin) / 2);
  }
  if (f == DraftFormat::Bf16) return bf16_linear(rows.data(), K, uint32_t(rows.size() / K), parts[0]);
  h.N = uint32_t(rows.size() / K);
  if (h.N % 16 || K % 16) refuse(dir_, "a linear's N or K is not a multiple of 16 (the GEMV tiles): " + parts[0]);
  h.kind = model::WeightKind::Int8;
  h.i8.resize(rows.size());
  h.scales.resize(h.N);
  quantise_int8_tiled(rows.data(), K, h.N, h.i8.data(), h.scales.data(), threads);
  return h;
}

DFlashHostLinear DFlashCheckpoint::bf16_linear(const uint16_t* rows, uint32_t K, uint32_t N,
                                               const std::string& what) const {
  if (N % 16 || K % 16) refuse(dir_, "a linear's N or K is not a multiple of 16 (the GEMV tiles): " + what);
  DFlashHostLinear h;
  h.K = K;
  h.N = N;
  h.kind = model::WeightKind::Bf16;
  h.bf16.resize(size_t(K) * N);
  common::repack_bf16_tiled(rows, K, N, h.bf16.data());
  return h;
}

DFlashHostLinear DFlashCheckpoint::bridge_linear(BridgeLinear which, uint32_t l) const {
  if (!d_.dspine()) refuse(dir_, "the code bridge is DSpine's");
  if (l >= d_.layers) refuse(dir_, "no layer " + std::to_string(l));
  const std::string b = kDSpineBridge;
  const uint32_t H = d_.hidden, C = d_.code_size, R = d_.sel_rank;
  switch (which) {
    case BridgeLinear::Read:   // early_read_weights[l] before the last layer, read_weight after it
      return l + 1 < d_.layers ? bf16_linear(bf16(b + "early_read_weights") + size_t(l) * C * H, H, C, "read")
                               : bf16_linear(bf16(b + "read_weight"), H, C, "read");
    case BridgeLinear::Write:
      return bf16_linear(bf16(b + "feature_write_weights") + size_t(l) * H * R, R, H, "feature_write");
    case BridgeLinear::Packed: {   // q | s | v: gate, predecessor_gate, prev
      std::vector<uint16_t> rows;
      for (const char* n : {"gate.weight", "predecessor_gate.weight", "prev.weight"})
        rows.insert(rows.end(), bf16(b + n), bf16(b + n) + size_t(R) * C);
      return bf16_linear(rows.data(), C, 3 * R, "gate || predecessor_gate || prev");
    }
  }
  refuse(dir_, "unknown bridge linear");
}

DFlashHostLinear DFlashCheckpoint::fc(DraftFormat f, unsigned threads) const {
  return make_linear({"fc.weight"}, fc_k_, f, threads);
}

DFlashHostLinear DFlashCheckpoint::layer_linear(uint32_t l, DFlashLinear w, DraftFormat f, unsigned threads) const {
  if (l >= d_.layers) refuse(dir_, "no layer " + std::to_string(l));
  const std::string L = "layers." + std::to_string(l) + ".";
  switch (w) {
    case DFlashLinear::Qkv:
      return make_linear({L + "self_attn.q_proj.weight", L + "self_attn.k_proj.weight",
                          L + "self_attn.v_proj.weight"},
                         d_.hidden, f, threads);
    case DFlashLinear::O:
      return make_linear({L + "self_attn.o_proj.weight"}, d_.q_n(), f, threads);
    case DFlashLinear::GateUp:
      return make_linear({L + "mlp.gate_proj.weight", L + "mlp.up_proj.weight"}, d_.hidden, f, threads);
    case DFlashLinear::Down:
      return make_linear({L + "mlp.down_proj.weight"}, d_.inter, f, threads);
    case DFlashLinear::AttnKproj:
    case DFlashLinear::MlpKproj:
      if (!d_.v2()) refuse(dir_, "the conv kernel projections are DFlash 2's");
      return make_linear({L + (w == DFlashLinear::AttnKproj ? "attention_conv" : "mlp_conv") +
                          ".kernel_projection.weight"},
                         d_.hidden, f, threads);
  }
  refuse(dir_, "unknown linear");
}

DFlashHostLinear DFlashCheckpoint::selector_projection(DraftFormat f, unsigned threads) const {
  if (!d_.v2()) refuse(dir_, "the candidate selector is DFlash 2's");
  return make_linear({"candidate_selector.hidden_projection.weight"}, d_.hidden, f, threads);
}

namespace {
void widen_into(const uint16_t* src, size_t n, std::vector<float>& out) {
  for (size_t i = 0; i < n; ++i) out.push_back(common::bf16_to_f32(src[i]));
}
}  // namespace

std::vector<float> DFlashCheckpoint::hidden_norm() const {
  std::vector<float> v;
  widen_into(bf16("hidden_norm.weight"), d_.hidden, v);
  return v;
}
std::vector<float> DFlashCheckpoint::final_norm() const {
  std::vector<float> v;
  widen_into(bf16("norm.weight"), d_.hidden, v);
  return v;
}
DSpineTables DFlashCheckpoint::serial_tables() const {
  if (!d_.dspine()) refuse(dir_, "the serial tables are DSpine's");
  const std::string path = dir_ + "serial_tables.safetensors";
  if (!exists(path))
    refuse(dir_, "has no serial_tables.safetensors (TG / TSV: the quantizer repo's tools/quantize/dflash/finalize.py "
                 "--serial-tables builds them beside the export, "
                 "https://github.com/urakozz/intel-arc-inference-server-quantizer)");
  DSpineTables t{MappedFile(path)};
  uint64_t hlen = 0;
  if (t.file.size() < 8) refuse(dir_, "serial_tables.safetensors is truncated");
  std::memcpy(&hlen, t.file.data(), 8);
  if (hlen > t.file.size() - 8) refuse(dir_, "serial_tables.safetensors: header length exceeds the file");
  const auto entries = SafetensorsSet::parse_header(t.file.data(), t.file.size());
  for (const auto& [name, info] : entries) {
    const bool tg = name == "tg";
    if (!tg && name != "tsv") refuse(dir_, "serial_tables.safetensors holds " + name + ": only tg and tsv");
    const std::vector<uint64_t> want = {d_.vocab, uint64_t(tg ? 1 : 2) * d_.sel_rank};
    if (info.dtype != "BF16" || info.shape != want || info.end - info.begin != want[0] * want[1] * 2 ||
        8 + hlen + info.end > t.file.size())
      refuse(dir_, "serial_tables.safetensors' " + name + " is not bf16 [vocab][" + std::to_string(want[1]) + "]");
    (tg ? t.tg : t.tsv) = reinterpret_cast<const uint16_t*>(t.file.data() + 8 + hlen + info.begin);
  }
  if (!t.tg || !t.tsv) refuse(dir_, "serial_tables.safetensors lacks tg or tsv");
  return t;
}

std::vector<float> DFlashCheckpoint::bridge_bias() const {
  if (!d_.dspine()) refuse(dir_, "the code bridge is DSpine's");
  std::vector<float> v;
  widen_into(bf16(std::string(kDSpineBridge) + "gate.bias"), d_.sel_rank, v);
  return v;
}

std::vector<float> DFlashCheckpoint::layer_norms(uint32_t l) const {
  const std::string L = "layers." + std::to_string(l) + ".";
  std::vector<float> v;
  widen_into(bf16(L + "input_layernorm.weight"), d_.hidden, v);
  widen_into(bf16(L + "post_attention_layernorm.weight"), d_.hidden, v);
  return v;
}
std::vector<float> DFlashCheckpoint::qk_norms() const {
  std::vector<float> v;
  for (uint32_t l = 0; l < d_.layers; ++l) {
    const std::string L = "layers." + std::to_string(l) + ".self_attn.";
    widen_into(bf16(L + "q_norm.weight"), d_.head_dim, v);
    widen_into(bf16(L + "k_norm.weight"), d_.head_dim, v);
  }
  return v;
}
std::vector<float> DFlashCheckpoint::conv_bases() const {
  std::vector<float> v;
  if (!d_.v2()) return v;
  for (uint32_t l = 0; l < d_.layers; ++l)
    for (const char* cv : {"attention_conv", "mlp_conv"})
      widen_into(bf16("layers." + std::to_string(l) + "." + cv + ".base_kernel"), size_t(2) * d_.conv_taps * d_.hidden,
                 v);   // [side][tap][hidden], as stored
  return v;
}
const uint16_t* DFlashCheckpoint::codebook(bool successor) const {
  if (d_.dspark()) return bf16(successor ? "markov_head.markov_w2.weight" : "markov_head.markov_w1.weight");
  if (!d_.v2()) refuse(dir_, "the codebooks are DFlash 2's (or DSpark's Markov head)");
  return bf16(successor ? "candidate_selector.successor_codebook" : "candidate_selector.predecessor_codebook");
}
std::vector<float> DFlashCheckpoint::mask_embedding() const {
  std::vector<float> v;
  if (mask_path_.empty()) return v;
  MappedFile f(mask_path_);
  uint64_t hlen = 0;
  std::memcpy(&hlen, f.data(), 8);
  const auto entries = SafetensorsSet::parse_header(f.data(), f.size());
  const TensorInfo& t = entries[0].second;
  const uint8_t* p = f.data() + 8 + hlen + t.begin;
  v.resize(d_.hidden);
  if (t.dtype == "F32") {
    std::memcpy(v.data(), p, size_t(d_.hidden) * 4);
  } else {
    for (uint32_t i = 0; i < d_.hidden; ++i) {
      uint16_t h;
      std::memcpy(&h, p + 2 * i, 2);
      v[i] = common::bf16_to_f32(h);
    }
  }
  return v;
}

}  // namespace loader
