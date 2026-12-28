#include "runtime/lfm3/audio_encoder.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <stdexcept>

#include "common/json.h"
#include "kernels/vision/vision_kernels.h"
#include "l0/cmdlist.h"
#include "loader/lfm3_loader.h"
#include "loader/safetensors.h"
#include "loader/snapshot.h"
#include "model/lfm3.h"
#include "runtime/control.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"

namespace runtime::lfm3 {

namespace ka = kernels::lfm3::audio;
namespace kv = kernels::vision;
using prefill::arg_val;
using prefill::GemmBatch;
using prefill::PtrArg;

namespace {
constexpr uint32_t H = ka::kHidden, CH = ka::kConvCh, MEL = ka::kMel, I = AudioEncoder::kInter,
                   OUT = AudioEncoder::kOutHidden, HD = ka::kHd;
constexpr uint32_t kLinOutK = MEL / 8 * CH;   // lin_out's input: 16 mel bins x 256 channels a row
uint32_t pad256(uint32_t n) { return (n + 255) / 256 * 256; }

// The downsampler's chunk of c output rows: conv_in's rows (4c + 3 at most with the halo) and conv_mid's (2c + 1)
size_t map1_bytes(uint32_t c) { return size_t(4 * c + 3) * (MEL / 2) * CH * 2; }
size_t map2_bytes(uint32_t c) { return std::max(size_t(pad256((2 * c + 1) * (MEL / 4))) * CH, size_t(pad256(c)) * kLinOutK) * 2; }
size_t map3_bytes(uint32_t c) { return size_t(pad256(c * (MEL / 8))) * CH * 2; }
size_t sums_bytes(uint32_t c) {
  return std::max({size_t(pad256((2 * c + 1) * (MEL / 4))) * CH, size_t(pad256(c * (MEL / 8))) * CH,
                   size_t(pad256(c)) * H}) * 4;
}

const common::json::Value* field(const common::json::Value& o, const std::string& key, const std::string& where) {
  const common::json::Value* v = o.is_object() ? o.find(key) : nullptr;
  if (v == nullptr) throw std::runtime_error("d1 audio encoder: config.json has no " + where + key);
  return v;
}

// audio_encoder_config held to the shapes the kernels are built for; the attention layers' places
std::vector<bool> encoder_layers(const std::string& dir) {
  const common::json::Value cfg = loader::read_json(dir + "config.json");
  const common::json::Value& a = *field(cfg, "audio_encoder_config", "");
  const common::json::Value& t = *field(a, "text_config", "audio_encoder_config.");
  auto num = [](const common::json::Value& o, const std::string& key, const std::string& where, double want) {
    const common::json::Value& v = *field(o, key, where);
    if (!v.is_number() || v.num() != want)
      throw std::runtime_error("d1 audio encoder: " + where + key + " is not " + std::to_string(want) +
                               ", the value the encoder's kernels are built for");
  };
  const std::string ae = "audio_encoder_config.", tc = ae + "text_config.";
  num(a, "conv_channels", ae, CH);
  num(a, "hidden_size", ae, H);
  num(a, "num_mel_bins", ae, MEL);
  num(a, "sliding_window", ae, ka::kWindow);
  num(t, "num_hidden_layers", tc, AudioEncoder::kLayers);
  num(t, "hidden_size", tc, H);
  num(t, "num_attention_heads", tc, ka::kQHeads);
  num(t, "num_key_value_heads", tc, ka::kKvHeads);
  num(t, "conv_L_cache", tc, ka::kTaps);
  num(t, "norm_eps", tc, 1e-5);
  num(*field(t, "rope_parameters", tc), "rope_theta", tc + "rope_parameters.", 1e6);
  const common::json::Value& types = *field(t, "layer_types", tc);
  if (!types.is_array() || types.arr().size() != AudioEncoder::kLayers)
    throw std::runtime_error("d1 audio encoder: " + tc + "layer_types is not 17 layer types");
  std::vector<bool> attn;
  for (const common::json::Value& k : types.arr()) {
    if (!k.is_string() || (k.str() != "conv" && k.str() != "full_attention"))
      throw std::runtime_error("d1 audio encoder: " + tc + "layer_types holds a kind other than conv and "
                               "full_attention");
    attn.push_back(k.str() == "full_attention");
  }
  if (uint32_t(std::count(attn.begin(), attn.end(), true)) != AudioEncoder::kAttnLayers)
    throw std::runtime_error("d1 audio encoder: " + tc + "layer_types does not hold 7 attention layers");
  return attn;
}
}  // namespace

bool has_audio(const std::string& snapshot) {
  const std::string dir = loader::resolve_snapshot(snapshot);
  const common::json::Value cfg = loader::read_json(dir + "config.json");
  if (!cfg.is_object() || cfg.find("audio_encoder_config") == nullptr) return false;
  const loader::SafetensorsSet set(dir, /*single_file_ok=*/true);
  return set.tensors().contains("model.audio_encoder.downsample.conv_in.weight") &&
         set.tensors().contains("model.audio_projector.linear_2.weight");
}

// a linear on the card: bf16 [K][ld] (ld = pad256(N)), the shape-free pf_gemm's B
struct AudioEncoder::Lin {
  uint32_t K = 0, N = 0, ld = 0;
  const l0::Mem* w = nullptr;
};

struct AudioEncoder::Layer {
  bool attn = false;
  Lin mix_in, mix_out, w13, w2;
  const l0::Mem *taps = nullptr, *qk_norm = nullptr, *norm_op = nullptr, *norm_ffn = nullptr;
};

l0::Mem& AudioEncoder::up(const void* p, size_t bytes) {
  weights_.push_back(std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes));
  l0::CmdList::immediate(ctx_).copy(weights_.back()->ptr(), p, bytes);
  weight_bytes_ += bytes;
  return *weights_.back();
}

AudioEncoder::AudioEncoder(l0::Context& ctx, const std::string& snapshot) : ctx_(ctx), cx_(ctx), kc_(ctx) {
  const std::string dir = loader::resolve_snapshot(snapshot);
  const std::vector<bool> attn = encoder_layers(dir);
  const loader::Lfm3Checkpoint ck(dir, "model.");
  const std::string ds = "audio_encoder.downsample.", lfm = "audio_encoder.lfm.", pr = "audio_projector.";
  auto lin = [&](const std::vector<uint16_t>& t, uint32_t N, uint32_t K) {
    Lin L;
    L.K = K;
    L.N = N;
    L.ld = uint32_t(t.size() / K);
    L.w = &up(t.data(), t.size() * 2);
    return L;
  };
  auto plain = [&](const std::string& n, uint32_t N, uint32_t K, std::vector<uint64_t> shape) {
    return lin(loader::lfm3_transpose(ck.bf16(n, std::move(shape)), N, K), N, K);
  };
  auto vec = [&](const std::string& n, uint64_t count) -> const l0::Mem* {
    const std::vector<float> v = ck.f32(n, count);
    return &up(v.data(), v.size() * 4);
  };
  auto raw = [&](const std::string& n, uint32_t count) -> const l0::Mem* {   // bf16 as it is (vis_epi's bias, vis_ln)
    return &up(ck.bf16(n, {count}), size_t(count) * 2);
  };
  // the 3x3 convolutions: taps tap-major fp32 [9][256] (tap 3 i + j: mel tap i, time tap j), bias fp32
  const char* convs[3] = {"conv_in", "conv_mid", "conv_end"};
  for (int c = 0; c < 3; ++c) {
    const std::string n = ds + convs[c];
    (void)ck.bf16(n + ".weight", {CH, 1, 3, 3});
    const std::vector<float> w = ck.f32(n + ".weight", uint64_t(CH) * 9);
    std::vector<float> tm(w.size());
    for (uint32_t ch = 0; ch < CH; ++ch)
      for (uint32_t t = 0; t < 9; ++t) tm[size_t(t) * CH + ch] = w[size_t(ch) * 9 + t];
    conv_taps_[c] = &up(tm.data(), tm.size() * 4);
    conv_bias_[c] = vec(n + ".bias", CH);
  }
  lin_mid_ = std::make_unique<Lin>(plain(ds + "lin_mid.weight", CH, CH, {CH, CH, 1, 1}));
  lin_bias_[0] = raw(ds + "lin_mid.bias", CH);
  lin_end_ = std::make_unique<Lin>(plain(ds + "lin_end.weight", CH, CH, {CH, CH, 1, 1}));
  lin_bias_[1] = raw(ds + "lin_end.bias", CH);
  {   // lin_out's columns from the checkpoint's channel-major c x 16 + f to the maps' f x 256 + c
    const uint16_t* w = ck.bf16(ds + "lin_out.weight", {H, kLinOutK, 1});
    std::vector<uint16_t> p(size_t(H) * kLinOutK);
    for (uint32_t o = 0; o < H; ++o)
      for (uint32_t c = 0; c < CH; ++c)
        for (uint32_t f = 0; f < MEL / 8; ++f)
          p[size_t(o) * kLinOutK + f * CH + c] = w[size_t(o) * kLinOutK + c * (MEL / 8) + f];
    lin_out_ = std::make_unique<Lin>(lin(loader::lfm3_transpose(p.data(), H, kLinOutK), H, kLinOutK));
  }
  lin_bias_[2] = raw(ds + "lin_out.bias", H);
  for (uint32_t l = 0; l < kLayers; ++l) {
    const std::string p = lfm + "layers." + std::to_string(l) + ".";
    Layer L;
    L.attn = attn[l];
    if (!L.attn) {
      L.mix_in = plain(p + "conv.in_proj.weight", 3 * H, H, {3 * H, H});
      (void)ck.bf16(p + "conv.conv.weight", {H, 1, ka::kTaps});
      const std::vector<float> t = ck.f32(p + "conv.conv.weight", uint64_t(H) * ka::kTaps);
      std::vector<float> tm(t.size());   // tap-major [3][768] (lfm3_conv.cl)
      for (uint32_t c = 0; c < H; ++c)
        for (uint32_t k = 0; k < ka::kTaps; ++k) tm[size_t(k) * H + c] = t[size_t(c) * ka::kTaps + k];
      L.taps = &up(tm.data(), tm.size() * 4);
      L.mix_out = plain(p + "conv.out_proj.weight", H, H, {H, H});
    } else {
      const std::string a = p + "self_attn.";
      const uint32_t qn = ka::kQHeads * HD, kvn = ka::kKvHeads * HD;
      std::vector<uint16_t> qkv(size_t(ka::kQkvN) * H);
      size_t at = 0;
      for (auto [n, rows] : {std::pair{"q_proj", qn}, {"k_proj", kvn}, {"v_proj", kvn}}) {
        std::memcpy(qkv.data() + at, ck.bf16(a + n + ".weight", {rows, H}), size_t(rows) * H * 2);
        at += size_t(rows) * H;
      }
      L.mix_in = lin(loader::lfm3_transpose(qkv.data(), ka::kQkvN, H), ka::kQkvN, H);
      std::vector<float> qk = ck.f32(a + "q_layernorm.weight", HD), kn = ck.f32(a + "k_layernorm.weight", HD);
      qk.insert(qk.end(), kn.begin(), kn.end());
      L.qk_norm = &up(qk.data(), qk.size() * 4);
      L.mix_out = plain(a + "out_proj.weight", H, qn, {H, qn});
    }
    const std::string f = p + "feed_forward.";
    L.w13 = lin(loader::lfm3_interleave16(ck.bf16(f + "w1.weight", {I, H}), ck.bf16(f + "w3.weight", {I, H}), I, H),
                2 * I, H);
    L.w2 = plain(f + "w2.weight", H, I, {H, I});
    L.norm_op = vec(p + "operator_norm.weight", H);
    L.norm_ffn = vec(p + "ffn_norm.weight", H);
    layers_.push_back(std::move(L));
  }
  final_norm_ = vec(lfm + "embedding_norm.weight", H);
  ln_w_ = raw(pr + "layer_norm.weight", H);
  ln_b_ = raw(pr + "layer_norm.bias", H);
  proj1_ = std::make_unique<Lin>(plain(pr + "linear_1.weight", OUT, H, {OUT, H}));
  proj_bias_[0] = raw(pr + "linear_1.bias", OUT);
  proj2_ = std::make_unique<Lin>(plain(pr + "linear_2.weight", OUT, OUT, {OUT, OUT}));
  proj_bias_[1] = raw(pr + "linear_2.bias", OUT);
  {   // RoPE over the whole head of 96 at theta 1e6, [kMaxRows][2][48], cos / sin rounded to bf16
    model::Lfm3Desc d;
    d.head_dim = HD;
    d.sliding_theta = 1e6;
    const std::vector<float> rope = model::lfm3_rope_table(d, true, kMaxRows);
    rope_ = &up(rope.data(), rope.size() * 4);
  }
  ctrl_ = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Shared, sizeof(runtime::Control));
  std::memset(ctrl_->ptr(), 0, ctrl_->size());
}

AudioEncoder::~AudioEncoder() = default;

size_t AudioEncoder::weights_bytes() {
  size_t b = 3 * (size_t(9) * CH * 4 + CH * 4);                              // the 3x3 convolutions
  b += 2 * (size_t(CH) * CH * 2 + CH * 2) + size_t(kLinOutK) * H * 2 + H * 2;   // lin_mid, lin_end, lin_out
  for (uint32_t l = 0; l < kLayers; ++l) b += size_t(H) * 2 * I * 2 + size_t(I) * H * 2 + 2 * H * 4;   // MLP, norms
  const size_t conv = size_t(H) * 3 * H * 2 + size_t(ka::kTaps) * H * 4 + size_t(H) * H * 2,
               attn = size_t(H) * ka::kQkvN * 2 + 2 * HD * 4 + size_t(H) * H * 2;
  b += (kLayers - kAttnLayers) * conv + kAttnLayers * attn;
  b += H * 4 + 2 * H * 2 + size_t(H) * OUT * 2 + OUT * 2 + size_t(OUT) * OUT * 2 + OUT * 2;   // final norm, projector
  return b + size_t(kMaxRows) * HD * 4;                                                       // RoPE
}

size_t AudioEncoder::scratch_bytes(uint32_t rows, uint32_t chunk_rows) {
  const size_t R = pad256(rows), c = chunk_rows;
  const size_t chunk = map1_bytes(uint32_t(c)) + map2_bytes(uint32_t(c)) + map3_bytes(uint32_t(c)) +
                       sums_bytes(uint32_t(c));
  // the features (8 frames a row), resid, x, y, the fp32 sums (in_proj's 2304 the widest), h, q, k, v, the projector's
  const size_t per_row = size_t(8) * MEL * 2 + 3 * H * 2 + 3 * H * 4 + I * 2 + ka::kQkvN * 2 + OUT * 2;
  return chunk + R * per_row + size_t(ka::kG) * kMaxRows * 4;
}

void AudioEncoder::reserve(uint32_t rows, uint32_t chunk_rows) {
  auto dev = [&](size_t bytes) { return std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, bytes); };
  if (chunk_rows > chunk_cap_) {
    map1_ = dev(map1_bytes(chunk_rows));
    map2_ = dev(map2_bytes(chunk_rows));
    map3_ = dev(map3_bytes(chunk_rows));
    sums_ = dev(sums_bytes(chunk_rows));
    chunk_cap_ = chunk_rows;
  }
  const uint32_t R = pad256(rows);
  if (R > cap_) {
    feat_ = dev(size_t(R) * 8 * MEL * 2);
    resid_ = dev(size_t(R) * H * 2);
    x_ = dev(size_t(R) * H * 2);
    y_ = dev(size_t(R) * H * 2);
    part_ = dev(size_t(R) * 3 * H * 4);
    h_ = dev(size_t(R) * I * 2);
    aq_ = dev(size_t(R) * H * 2);
    k_ = dev(size_t(R) * ka::kKvHeads * HD * 2);
    v_ = dev(size_t(R) * ka::kKvHeads * HD * 2);
    p1_ = dev(size_t(R) * OUT * 2);
    cap_ = R;
  }
  if (!sumsq_) sumsq_ = dev(size_t(ka::kG) * kMaxRows * 4);
}

// out = x W: bf16 x [C][K] -> fp32 [C][w.ld] (pf_gemm_small up to 2^20 outputs, pf_gemm past it, as the pass's linears)
void AudioEncoder::linear(const Lin& w, const void* x, uint32_t C, void* out) {
  const GemmBatch gb{C, w.K, w.ld, 1, w.K, w.ld, w.ld, 0, 0, 0};
  prefill::gemm_l0(cx_, kc_, gb, static_cast<const uint16_t*>(x), w.w->as<uint16_t>(), static_cast<float*>(out),
                   false, false, false, std::min(prefill::kPfSmallMaxRows, (1u << 20) / w.ld));
}

AudioEncoder::Encoded AudioEncoder::encode(std::span<const uint16_t> features, uint32_t chunk_rows,
                                           std::vector<std::vector<uint16_t>>* taps) {
  if (features.empty() || features.size() % MEL != 0)
    throw std::invalid_argument("d1 audio encoder: features are [frames][128] bf16, at least one frame");
  if (chunk_rows == 0) throw std::invalid_argument("d1 audio encoder: a chunk of no rows");
  const uint32_t T = uint32_t(features.size() / MEL), T1 = (T + 1) / 2, T2 = (T1 + 1) / 2, n = (T2 + 1) / 2;
  if (n > kMaxRows)
    throw std::invalid_argument("d1 audio encoder: " + std::to_string(n) + " rows, past the " +
                                std::to_string(kMaxRows) + " a clip holds");
  reserve(n, chunk_rows);
  auto* ctrl = ctrl_->as<runtime::Control>();
  ctrl->pos = 0;
  ctrl->n_active = n;

  (void)cx_.take_launch_metrics();   // B70_PREFILL_PROFILE: this encode's launches only
  const size_t first = cx_.launches();
  std::vector<std::pair<size_t, const char*>> stages;
  auto stage = [&](const char* name) { stages.emplace_back(cx_.launches() - first, name); };
  auto go = [&](const std::string& v, const char* e, uint32_t gx, uint32_t gy, uint32_t gz,
                std::initializer_list<prefill::KernelArg> args) { cx_.launch(kc_(v, e), gx, gy, gz, args); };
  auto epi = [&](kv::Epi form, const l0::Mem& sums, uint32_t ldc, const l0::Mem& bias, void* y, uint32_t N,
                 uint32_t rows) {
    go(kv::epi_variant(form), "vis_epi", rows, 1, 1,
       {PtrArg(sums.ptr()), arg_val(ldc), PtrArg(bias.ptr()), PtrArg(y), arg_val(N), arg_val(N)});
  };
  const auto t0 = std::chrono::steady_clock::now();
  cx_.copy(feat_->ptr(), features.data(), features.size_bytes());

  // the downsampler, chunk by chunk: conv_end's rows [a3, e3) read conv_mid's [a2, e2), which read conv_in's [a1, e1)
  for (uint32_t a3 = 0; a3 < n; a3 += chunk_rows) {
    const uint32_t e3 = std::min(n, a3 + chunk_rows), a2 = a3 ? 2 * a3 - 1 : 0, e2 = std::min(T2, 2 * e3),
                   a1 = a2 ? 2 * a2 - 1 : 0, e1 = std::min(T1, 2 * e2);
    const uint32_t r1 = e1 - a1, r2 = e2 - a2, r3 = e3 - a3;
    stage("ds_conv");
    go(ka::conv_variant(false), "lfm3_audio_conv", MEL / 2, r1, 1,
       {PtrArg(feat_->ptr()), PtrArg(conv_taps_[0]->ptr()), PtrArg(conv_bias_[0]->ptr()), PtrArg(map1_->ptr()),
        arg_val(a1), arg_val(0u), arg_val(T), arg_val(MEL)});
    go(ka::conv_variant(true), "lfm3_audio_conv", MEL / 4, r2, 1,
       {PtrArg(map1_->ptr()), PtrArg(conv_taps_[1]->ptr()), PtrArg(conv_bias_[1]->ptr()), PtrArg(map2_->ptr()),
        arg_val(a2), arg_val(a1), arg_val(T1), arg_val(MEL / 2)});
    stage("ds_lin");   // lin_mid over conv_mid's map; its SiLU rows into map1 (conv_in's map is read)
    linear(*lin_mid_, map2_->ptr(), r2 * (MEL / 4), sums_->ptr());
    epi(kv::Epi::BiasSilu, *sums_, CH, *lin_bias_[0], map1_->ptr(), CH, r2 * (MEL / 4));
    stage("ds_conv");
    go(ka::conv_variant(true), "lfm3_audio_conv", MEL / 8, r3, 1,
       {PtrArg(map1_->ptr()), PtrArg(conv_taps_[2]->ptr()), PtrArg(conv_bias_[2]->ptr()), PtrArg(map3_->ptr()),
        arg_val(a3), arg_val(a2), arg_val(T2), arg_val(MEL / 4)});
    stage("ds_lin");   // lin_end into map2 ([r3][16 x 256]: lin_out's rows), lin_out into the residual at row a3
    linear(*lin_end_, map3_->ptr(), r3 * (MEL / 8), sums_->ptr());
    epi(kv::Epi::BiasSilu, *sums_, CH, *lin_bias_[1], map2_->ptr(), CH, r3 * (MEL / 8));
    linear(*lin_out_, map2_->ptr(), r3, sums_->ptr());
    epi(kv::Epi::Bias, *sums_, H, *lin_bias_[2], resid_->as<uint16_t>() + size_t(a3) * H, H, r3);
  }
  auto tap = [&](const l0::Mem& m) {
    if (!taps) return;
    cx_.wait();
    taps->emplace_back(size_t(n) * H);
    l0::CmdList::immediate(ctx_).copy(taps->back().data(), m.ptr(), size_t(n) * H * 2);
  };
  tap(*resid_);

  // the LFM2: x = norm(resid) before each mixer and MLP, the residual folded in by pf_res_fold
  auto fold_norm = [&](bool fold, const l0::Mem& w) {
    stage("fold");
    go(ka::fold_variant(fold), "pf_res_fold", ka::kG, n, 1,
       {PtrArg(part_->ptr()), PtrArg(resid_->ptr()), PtrArg(sumsq_->ptr()), arg_val(kMaxRows)});
    go(ka::norm_variant(), "kol_norm_finish", ka::kG, n, 1,
       {PtrArg(sumsq_->ptr()), PtrArg(resid_->ptr()), PtrArg(w.ptr()), PtrArg(x_->ptr())});
  };
  fold_norm(false, *layers_[0].norm_op);
  for (size_t l = 0; l < layers_.size(); ++l) {
    const Layer& L = layers_[l];
    if (!L.attn) {
      stage("conv_in");
      linear(L.mix_in, x_->ptr(), n, part_->ptr());
      stage("conv");
      go(ka::short_conv_variant(), "lfm3_short_conv", H / kernels::lfm3::kConvWg, n, 1,
         {PtrArg(part_->ptr()), PtrArg(L.taps->ptr()), PtrArg(y_->ptr()), arg_val(n)});
    } else {
      stage("qkv");
      linear(L.mix_in, x_->ptr(), n, part_->ptr());
      stage("attn_prep");
      go(ka::attn_prep_variant(), "kol_attn_prep", 1, n, 1,
         {PtrArg(ctrl_->ptr()), PtrArg(part_->ptr()), PtrArg(L.qk_norm->ptr()), PtrArg(rope_->ptr()),
          PtrArg(aq_->ptr()), PtrArg(k_->ptr()), PtrArg(v_->ptr())});
      stage("flash");
      go(ka::flash_variant(), "kol_pf_flash_attn", (n + ka::kRpw - 1) / ka::kRpw, ka::kKvHeads,
         ka::kQHeads / ka::kKvHeads / ka::kHpw,
         {PtrArg(aq_->ptr()), PtrArg(k_->ptr()), PtrArg(v_->ptr()), PtrArg(y_->ptr()), arg_val(0u), arg_val(n)});
    }
    stage(L.attn ? "o_proj" : "conv_out");
    linear(L.mix_out, y_->ptr(), n, part_->ptr());
    fold_norm(true, *L.norm_ffn);
    stage("w13");
    prefill::gemm_l0_silu(cx_, kc_, GemmBatch{n, H, L.w13.ld, 1, H, L.w13.ld, 0, 0, 0, 0}, x_->as<uint16_t>(),
                          L.w13.w->as<uint16_t>(), h_->as<uint16_t>(), I, false,
                          std::min(prefill::kPfSmallMaxRows, (1u << 20) / L.w13.ld));
    stage("w2");
    linear(L.w2, h_->ptr(), n, part_->ptr());
    fold_norm(true, l + 1 == layers_.size() ? *final_norm_ : *layers_[l + 1].norm_op);
    tap(*resid_);
  }
  tap(*x_);

  // the projector: LayerNorm into y, linear_1 + GELU into p1, linear_2 + bias into the clip's own buffer
  Encoded out;
  out.n = n;
  out.rows = std::make_shared<const l0::Mem>(ctx_, l0::MemKind::Device, size_t(n) * OUT * 2);
  stage("proj");
  go(ka::ln_variant(), "vis_ln", n, 1, 1,
     {PtrArg(x_->ptr()), PtrArg(ln_w_->ptr()), PtrArg(ln_b_->ptr()), PtrArg(y_->ptr())});
  linear(*proj1_, y_->ptr(), n, part_->ptr());
  epi(kv::Epi::GeluErf, *part_, OUT, *proj_bias_[0], p1_->ptr(), OUT, n);
  linear(*proj2_, p1_->ptr(), n, part_->ptr());
  epi(kv::Epi::Bias, *part_, OUT, *proj_bias_[1], out.rows->ptr(), OUT, n);
  cx_.wait();
  out.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const auto metrics = cx_.take_launch_metrics();
  for (size_t i = 0, st = 0; i < metrics.each.size(); ++i) {
    while (st + 1 < stages.size() && stages[st + 1].first <= i) ++st;
    auto& e = out.profile[{stages[st].second, metrics.each[i].first}];
    ++e.first;
    e.second += metrics.each[i].second;
  }
  return out;
}

}  // namespace runtime::lfm3
