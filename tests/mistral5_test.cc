#include <cmath>
#include <cstdint>
#include <print>
#include <random>
#include <stdexcept>
#include <vector>

#include "common/bf16.h"
#include "common/json.h"
#include "cpu/expert_mxfp4.h"
#include "model/mistral5.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

void test_params_and_plan() {
  const char* sample = R"({
    "dim": 3072, "n_layers": 72, "head_dim": 256, "hidden_dim": 12288,
    "n_heads": 16, "n_kv_heads": 1, "norm_eps": 1e-5, "vocab_size": 262144,
    "max_position_embeddings": 1048576, "squared_relu_tanh_clamp_scale": 16.0,
    "hybrid_layer_pattern": "M-M-M*EMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEMEM*EMEMEM*EMEM-M-",
    "residual": { "wide_residual": { "num_residuals": 3, "retention": { "max_forget": 0.1 } } },
    "gdp": { "n_qk_heads": 24, "n_v_heads": 24, "qk_head_dim": 128, "v_head_dim": 64, "conv_kernel_size": 4, "num_householder": 3 },
    "dsa": { "topk": 2048, "n_heads": 4, "head_dim": 128, "norm_eps": 1e-6 },
    "moe": { "num_experts": 512, "num_experts_per_tok": 10, "routed_scale": 3.16, "expert_hidden_dim": 4096,
             "num_shared_experts": 1, "expert_latent_dim": 768, "shortcut_moe_pos1": true, "router_bias_space": "score" },
    "mtp": { "n_layers": 1, "depth": 3, "is_moe": true, "shortcut_moe": true }
  })";
  const auto desc = model::parse_mistral5_params(common::json::parse(sample));
  check(desc.blocks.size() == 40, "expected 40 blocks");
  check(desc.gdp_layers == 32, "expected 32 GDP layers");
  check(desc.dsa_layers == 8, "expected 8 DSA layers");
  check(desc.moe_layers == 28, "expected 28 MoE layers");
  check(desc.dense_layers == 4, "expected 4 dense FFN layers");
  check(desc.mxfp4_expert_bytes() == 3342336, "expected 3,342,336 bytes per MXFP4 expert");
  // Check sublayer ownership: block 3 is *E -> both mixer & MoE on sublayer 5
  check(desc.blocks[3].mixer == model::M5MixerKind::Dsa, "block 3 is DSA");
  check(desc.blocks[3].ffn == model::M5FfnKind::Moe, "block 3 has MoE");
  check(desc.blocks[3].mixer_sublayer == 5 && desc.blocks[3].ffn_sublayer == 5, "block 3 owns sublayer 5");
  // Block 0 is M- -> mixer on 0, dense FFN on 1
  check(desc.blocks[0].mixer_sublayer == 0 && desc.blocks[0].ffn_sublayer == 1, "block 0 owns 0 and 1");

  // Plan on B580 (12.55 GB VRAM, 24 GB host RAM budget)
  const auto p8 = model::plan_mistral5(desc, 32768, 12553216000ULL, 1500ULL << 20, 24ULL << 30, model::M5DenseWeights::Int8);
  check(p8.fits, "int8 dense must fit on B580");
  check(p8.vram_experts_per_layer > 50, "int8 leaves >50 hot experts/layer in B580 VRAM");
  const auto p4 = model::plan_mistral5(desc, 32768, 12553216000ULL, 1500ULL << 20, 24ULL << 30, model::M5DenseWeights::Int4);
  check(p4.fits, "int4 dense must fit on B580");
  check(p4.vram_experts_per_layer > p8.vram_experts_per_layer, "int4 leaves more VRAM for experts than int8");
  for (auto dense : {model::M5DenseWeights::Int8, model::M5DenseWeights::Int4}) {
    for (auto len : {8192u, 32768u, desc.trained_max_len}) {
      for (bool dpas : {false, true}) {
        for (bool quant : {false, true}) {
          const size_t vram = len == desc.trained_max_len ? (32ULL << 30) : 12553216000ULL;
          model::M5Options opt{64, 0, dpas, quant, quant, 0, 1ULL << 30};
          auto plain = model::plan_mistral5(desc, len, vram, 1500ULL << 20, 24ULL << 30, dense, opt);
          opt.drafts = 3;
          auto spec = model::plan_mistral5(desc, len, vram, 1500ULL << 20, 24ULL << 30, dense, opt);
          check(plain.fits && spec.fits, "Mistral 5 chunk or verify scratch exceeds budget");
          check(plain.vram_experts_total == spec.vram_experts_total, "MTP moved target experts");
          check(spec.vram_lm_head == (quant ? 427819008u : 806354944u), "output projection budget");
          check(spec.vram_fixed + spec.vram_experts <= spec.vram_budget, "VRAM overcommit");
          check(spec.ram_experts + spec.ram_draft + opt.prefix_bytes <= (24ULL << 30), "RAM overcommit");
        }
        // Also cover the two-stage 2-bit funnel lm_head across all dense/context/dpas/draft modes.
        {
          const size_t vram = len == desc.trained_max_len ? (32ULL << 30) : 12553216000ULL;
          model::M5Options fopt{64, 0, dpas, false, false, 0, 1ULL << 30, true};
          auto fplain = model::plan_mistral5(desc, len, vram, 1500ULL << 20, 24ULL << 30, dense, fopt);
          fopt.drafts = 3;
          auto fspec = model::plan_mistral5(desc, len, vram, 1500ULL << 20, 24ULL << 30, dense, fopt);
          check(fplain.fits && fspec.fits, "Mistral 5 funnel head plan must fit");
          check(fplain.vram_experts_total == fspec.vram_experts_total, "MTP moved target experts under funnel head");
          check(fspec.vram_lm_head == 202375168u, "funnel output projection VRAM budget");
          check(fspec.ram_funnel_head == 806354944u, "funnel output projection RAM budget");
          check(fspec.vram_fixed + fspec.vram_experts <= fspec.vram_budget, "funnel VRAM overcommit");
          check(fspec.ram_experts + fspec.ram_draft + fspec.ram_funnel_head + fopt.prefix_bytes <= (24ULL << 30),
                "funnel RAM overcommit");
        }
      }
    }
  }
  std::print("PASS test_params_and_plan (int8 VRAM {}/L, int4 VRAM {}/L)\n",
             p8.vram_experts_per_layer, p4.vram_experts_per_layer);
}

void test_mxfp4_cpu_kernel() {
  constexpr uint32_t kLat = 128;
  constexpr uint32_t kInter = 256;
  constexpr uint32_t kCount = 4;
  constexpr float kClamp = 16.0f;

  std::mt19937 rng(42);
  std::uniform_int_distribution<int> byte_dist(0, 255);
  std::uniform_int_distribution<int> scale_dist(120, 130);  // 2^-7 .. 2^3
  std::uniform_real_distribution<float> x_dist(-1.5f, 1.5f);

  std::vector<float> x(kLat);
  for (float& v : x) v = common::bf16_to_f32(common::f32_to_bf16(x_dist(rng)));

  std::vector<std::vector<uint8_t>> w1q(kCount), w1s(kCount), w2q(kCount), w2s(kCount);
  std::vector<cpu::Mxfp4ExpertView> views(kCount);
  for (uint32_t e = 0; e < kCount; ++e) {
    w1q[e].resize(kInter * (kLat / 2));
    w1s[e].resize(kInter * (kLat / 32));
    w2q[e].resize(kLat * (kInter / 2));
    w2s[e].resize(kLat * (kInter / 32));
    for (auto& b : w1q[e]) b = uint8_t(byte_dist(rng));
    for (auto& b : w1s[e]) b = uint8_t(scale_dist(rng));
    for (auto& b : w2q[e]) b = uint8_t(byte_dist(rng));
    for (auto& b : w2s[e]) b = uint8_t(scale_dist(rng));
    views[e] = {w1q[e].data(), w1s[e].data(), w2q[e].data(), w2s[e].data(), 0.2f * (e + 1)};
  }

  std::vector<float> ref(kLat, 0.0f);
  for (uint32_t e = 0; e < kCount; ++e) {
    cpu::mxfp4_latent_expert_ref(views[e], x.data(), kLat, kInter, kClamp, ref.data());
  }

  std::vector<float> scratch;
  std::vector<float> got_avx2(kLat, 0.0f);
  cpu::Pool pool(4);
  cpu::mxfp4_latent_experts_add(views.data(), kCount, x.data(), kLat, kInter, kClamp, got_avx2.data(), scratch,
                                &pool, cpu::Isa::Avx2);
  float max_err2 = 0.0f;
  for (uint32_t i = 0; i < kLat; ++i) {
    const float rel = std::fabs(got_avx2[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
    max_err2 = std::max(max_err2, rel);
  }
  check(max_err2 < 1e-4f, "AVX2 MXFP4 expert mismatch vs scalar ref");

  // Also verify transposed K-outer sparse w2 path (used by M5HostExpertStore)
  std::vector<std::vector<uint8_t>> w2q_t(kCount), w2s_t(kCount);
  std::vector<cpu::Mxfp4ExpertView> views_t(kCount);
  for (uint32_t e = 0; e < kCount; ++e) {
    w2q_t[e].resize(w2q[e].size());
    w2s_t[e].resize(w2s[e].size());
    cpu::transpose_w2_mxfp4(w2q[e].data(), w2s[e].data(), w2q_t[e].data(), w2s_t[e].data(), kLat, kInter);
    views_t[e] = {w1q[e].data(), w1s[e].data(), w2q_t[e].data(), w2s_t[e].data(), views[e].route_weight, true};
  }
  std::vector<float> got_t_avx2(kLat, 0.0f);
  cpu::mxfp4_latent_experts_add(views_t.data(), kCount, x.data(), kLat, kInter, kClamp, got_t_avx2.data(), scratch,
                                &pool, cpu::Isa::Avx2);
  float max_err2_t = 0.0f;
  for (uint32_t i = 0; i < kLat; ++i) {
    const float rel = std::fabs(got_t_avx2[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
    max_err2_t = std::max(max_err2_t, rel);
  }
  check(max_err2_t < 1e-4f, "AVX2 transposed MXFP4 expert mismatch vs scalar ref");

  if (cpu::cpu_has_avx512()) {
    std::vector<float> got_avx512(kLat, 0.0f);
    cpu::mxfp4_latent_experts_add(views.data(), kCount, x.data(), kLat, kInter, kClamp, got_avx512.data(), scratch,
                                  &pool, cpu::Isa::Avx512);
    float max_err512 = 0.0f;
    for (uint32_t i = 0; i < kLat; ++i) {
      const float rel = std::fabs(got_avx512[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
      max_err512 = std::max(max_err512, rel);
    }
    check(max_err512 < 1e-4f, "AVX-512 MXFP4 expert mismatch vs scalar ref");

    std::vector<float> got_t_avx512(kLat, 0.0f);
    cpu::mxfp4_latent_experts_add(views_t.data(), kCount, x.data(), kLat, kInter, kClamp, got_t_avx512.data(), scratch,
                                  &pool, cpu::Isa::Avx512);
    float max_err512_t = 0.0f;
    for (uint32_t i = 0; i < kLat; ++i) {
      const float rel = std::fabs(got_t_avx512[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
      max_err512_t = std::max(max_err512_t, rel);
    }
    check(max_err512_t < 1e-4f, "AVX-512 transposed MXFP4 expert mismatch vs scalar ref");
    std::vector<float> first(kLat), warm(kLat);
    cpu::Mxfp4Row rows[2] = {{x.data(), first.data(), kCount, {}, {}},
                             {x.data(), warm.data(), kCount, {}, {}}};
    auto mixed = views_t;
    mixed.back() = views.back();
    for (auto& row : rows) {
      for (uint32_t j = 0; j < kCount; ++j) {
        row.index[j] = j;
        row.weight[j] = views[j].route_weight;
      }
    }
    unsigned reads = 0;
    auto read = [&](uint32_t i) {
      check(i == kCount - 1, "read the wrong expert");
      ++reads;
    };
    cpu::mxfp4_rows(rows, mixed, kCount - 1, read, kLat, kInter, kClamp, scratch, pool, cpu::Isa::Avx512);
    check(reads == 1, "shared expert must be fetched once");
    check(first == got_t_avx512 && warm == first, "first touch and promoted expert results must match");
    std::print("PASS test_mxfp4_cpu_kernel (AVX2={:.2e}/{:.2e}, AVX-512={:.2e}/{:.2e})\n",
               max_err2, max_err2_t, max_err512, max_err512_t);
  } else {
    std::print("PASS test_mxfp4_cpu_kernel (AVX2={:.2e}/{:.2e})\n", max_err2, max_err2_t);
  }
}

}  // namespace

int main() {
  test_params_and_plan();
  test_mxfp4_cpu_kernel();
  return 0;
}
