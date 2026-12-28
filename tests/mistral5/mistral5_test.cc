#include <sched.h>

#include <cmath>
#include <cstring>
#include <cstdint>
#include <print>
#include <random>
#include <stdexcept>
#include <thread>
#include <vector>

#include "common/bf16.h"
#include "common/json.h"
#include "cpu/expert_mxfp4.h"
#include "loader/mistral5_loader.h"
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
          check(spec.vram_draft_experts == model::mistral5_draft_vram_slots(true, opt.dynamic_vram),
                "MTP draft VRAM slot reservation mismatch");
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
  auto nop_promote = [](unsigned, unsigned) {};
  auto nop_some = [](uint32_t*, uint32_t) -> uint32_t { return 0; };
  auto nop_wait = []() {};
  auto eval_single = [&](const std::vector<cpu::Mxfp4ExpertView>& vs, const float* xin, uint32_t lat, uint32_t inter,
                         float clamp, float* yout, cpu::Isa isa) {
    cpu::Mxfp4Row row{xin, yout, uint32_t(vs.size()), {}, {}};
    for (uint32_t e = 0; e < vs.size(); ++e) {
      row.index[e] = e;
      row.weight[e] = vs[e].route_weight;
    }
    cpu::mxfp4_rows_async_pipelined(std::span<const cpu::Mxfp4Row>(&row, 1), vs, uint32_t(vs.size()), false,
                                    nop_promote, false, nop_some, nop_wait, lat, inter, clamp, scratch, pool, isa);
  };
  eval_single(views, x.data(), kLat, kInter, kClamp, got_avx2.data(), cpu::Isa::Avx2);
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
  eval_single(views_t, x.data(), kLat, kInter, kClamp, got_t_avx2.data(), cpu::Isa::Avx2);
  float max_err2_t = 0.0f;
  for (uint32_t i = 0; i < kLat; ++i) {
    const float rel = std::fabs(got_t_avx2[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
    max_err2_t = std::max(max_err2_t, rel);
  }
  check(max_err2_t < 1e-4f, "AVX2 transposed MXFP4 expert mismatch vs scalar ref");

  if (cpu::cpu_has_avx512()) {
    std::vector<float> got_avx512(kLat, 0.0f);
    eval_single(views, x.data(), kLat, kInter, kClamp, got_avx512.data(), cpu::Isa::Avx512);
    float max_err512 = 0.0f;
    for (uint32_t i = 0; i < kLat; ++i) {
      const float rel = std::fabs(got_avx512[i] - ref[i]) / std::max(1.0f, std::fabs(ref[i]));
      max_err512 = std::max(max_err512, rel);
    }
    check(max_err512 < 1e-4f, "AVX-512 MXFP4 expert mismatch vs scalar ref");

    std::vector<float> got_t_avx512(kLat, 0.0f);
    eval_single(views_t, x.data(), kLat, kInter, kClamp, got_t_avx512.data(), cpu::Isa::Avx512);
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
    unsigned waits = 0;
    auto wait_one = [&]() { ++waits; };
    cpu::mxfp4_rows_async_pipelined(rows, mixed, kCount - 1, false, nop_promote, false, nop_some, wait_one,
                                    kLat, kInter, kClamp, scratch, pool, cpu::Isa::Avx512);
    check(waits == 1, "shared cold expert wait must run once");
    check(first == got_t_avx512 && warm == first, "first touch and promoted expert results must match");
    std::print("PASS test_mxfp4_cpu_kernel (AVX2={:.2e}/{:.2e}, AVX-512={:.2e}/{:.2e})\n",
               max_err2, max_err2_t, max_err512, max_err512_t);
  } else {
    std::print("PASS test_mxfp4_cpu_kernel (AVX2={:.2e}/{:.2e})\n", max_err2, max_err2_t);
  }

  // Production latent=768 (nb == 8 AVX-512 branch), non-BF16 clamp parity, and injected incremental I/O error.
  {
    constexpr uint32_t kProdLat = 768;
    constexpr uint32_t kProdInter = 128;
    constexpr float kOddClamp = 16.0626f;
    std::vector<float> px(kProdLat);
    for (float& v : px) v = common::bf16_to_f32(common::f32_to_bf16(x_dist(rng) * 20.0f));
    std::vector<uint8_t> pw1q(kProdInter * (kProdLat / 2)), pw1s(kProdInter * (kProdLat / 32));
    std::vector<uint8_t> pw2q(kProdLat * (kProdInter / 2)), pw2s(kProdLat * (kProdInter / 32));
    for (auto& b : pw1q) b = uint8_t(byte_dist(rng));
    for (auto& b : pw1s) b = uint8_t(scale_dist(rng));
    for (auto& b : pw2q) b = uint8_t(byte_dist(rng));
    for (auto& b : pw2s) b = uint8_t(scale_dist(rng));
    std::vector<uint8_t> pw2q_t(pw2q.size()), pw2s_t(pw2s.size());
    cpu::transpose_w2_mxfp4(pw2q.data(), pw2s.data(), pw2q_t.data(), pw2s_t.data(), kProdLat, kProdInter);
    cpu::Mxfp4ExpertView pv{pw1q.data(), pw1s.data(), pw2q.data(), pw2s.data(), 0.75f, false};
    cpu::Mxfp4ExpertView pvt{pw1q.data(), pw1s.data(), pw2q_t.data(), pw2s_t.data(), 0.75f, true};
    std::vector<float> pref(kProdLat, 0.0f), pgot(kProdLat, 0.0f), pgott(kProdLat, 0.0f);
    cpu::mxfp4_latent_expert_ref(pv, px.data(), kProdLat, kProdInter, kOddClamp, pref.data());
    const cpu::Isa best = cpu::best_isa();
    eval_single({pv}, px.data(), kProdLat, kProdInter, kOddClamp, pgot.data(), best);
    eval_single({pvt}, px.data(), kProdLat, kProdInter, kOddClamp, pgott.data(), best);
    float max_p = 0.0f, max_pt = 0.0f;
    for (uint32_t i = 0; i < kProdLat; ++i) {
      max_p = std::max(max_p, std::fabs(pgot[i] - pref[i]) / std::max(1.0f, std::fabs(pref[i])));
      max_pt = std::max(max_pt, std::fabs(pgott[i] - pref[i]) / std::max(1.0f, std::fabs(pref[i])));
    }
    check(max_p < 1e-4f && max_pt < 1e-4f, "latent=768 / non-BF16 clamp MXFP4 mismatch vs scalar ref");

    // Injected incremental I/O failure must propagate cleanly without deadlocking workers or touching null buffers.
    std::vector<cpu::Mxfp4ExpertView> bad_views = {pvt, {}, {}};
    std::vector<float> out_err(kProdLat, 0.0f);
    cpu::Mxfp4Row erow{px.data(), out_err.data(), 3, {0, 1, 2}, {0.5f, 0.25f, 0.25f}};
    bool caught = false;
    try {
      auto nop_promote = [](unsigned, unsigned) {};
      auto fail_some = [](uint32_t*, uint32_t) -> uint32_t { throw std::runtime_error("injected nvme error"); };
      auto fail_wait = []() {};
      cpu::mxfp4_rows_async_pipelined(std::span<const cpu::Mxfp4Row>(&erow, 1), bad_views, 1, false, nop_promote, true,
                                      fail_some, fail_wait, kProdLat, kProdInter, kClamp, scratch, pool, best);
    } catch (const std::runtime_error& e) {
      caught = std::string(e.what()).find("injected nvme error") != std::string::npos;
    }
    check(caught, "injected incremental I/O failure must propagate cleanly");

    // Multi-row union-batched fused W1+W2 bitwise parity across MR=1..4 and raw vs transposed w2
    // at production latent=768 (covers kJbStep=8/4/2 and incremental CQE reaping).
    if (cpu::cpu_has_avx512()) {
      constexpr uint32_t kNumExp = 6;
      constexpr uint32_t kUInter = 512;
      std::vector<std::vector<uint8_t>> w1q(kNumExp), w1s(kNumExp), w2q(kNumExp), w2s(kNumExp), w2qt(kNumExp), w2st(kNumExp);
      std::vector<cpu::Mxfp4ExpertView> uv_trans(kNumExp), uv_mix(kNumExp);
      std::vector<std::vector<uint8_t>> paired(4);
      std::vector<uint8_t> tmp(2 * kProdLat);
      for (uint32_t e = 0; e < kNumExp; ++e) {
        w1q[e].resize(kUInter * (kProdLat / 2));
        w1s[e].resize(kUInter * (kProdLat / 32));
        w2q[e].resize(kProdLat * (kUInter / 2));
        w2s[e].resize(kProdLat * (kUInter / 32));
        for (auto& b : w1q[e]) b = uint8_t(byte_dist(rng));
        for (auto& b : w1s[e]) b = uint8_t(scale_dist(rng));
        for (auto& b : w2q[e]) b = uint8_t(byte_dist(rng));
        for (auto& b : w2s[e]) b = uint8_t(scale_dist(rng));
        w2qt[e].resize(w2q[e].size());
        w2st[e].resize(w2s[e].size());
        cpu::transpose_w2_mxfp4(w2q[e].data(), w2s[e].data(), w2qt[e].data(), w2st[e].data(), kProdLat, kUInter);
        uv_trans[e] = {w1q[e].data(), w1s[e].data(), w2qt[e].data(), w2st[e].data(), 1.0f, true};
        // Mix transposed (0..3) and raw first-touch (4..5) views, including 4-way, 3-way, 2-way, 1-way sharing.
        uv_mix[e] = (e < 4) ? uv_trans[e]
                            : cpu::Mxfp4ExpertView{w1q[e].data(), w1s[e].data(), w2q[e].data(), w2s[e].data(), 1.0f, false};
        if (e < 4 && cpu::mxfp4_bf16(cpu::best_isa())) {
          paired[e] = w1q[e];
          cpu::pair_w1_mxfp4(paired[e].data(), tmp.data(), kProdLat, kUInter);
          uv_mix[e].w1_q = paired[e].data();
          uv_mix[e].w1_paired = true;
        }
      }
      std::vector<std::vector<float>> xs(4, std::vector<float>(kProdLat));
      for (auto& xv : xs)
        for (float& v : xv) v = common::bf16_to_f32(common::f32_to_bf16(x_dist(rng) * 1.5f));

      // Row routing: e0 shared by 4 rows, e1 by 3 rows, e2 by 2 rows, e3 by 1 row,
      // e4 (raw cold) shared by 4 rows, e5 (raw cold) shared by 2 rows.
      const uint32_t r_cnt[4] = {5, 4, 4, 3};
      const uint32_t r_idx[4][5] = {
          {0, 1, 2, 3, 4},
          {0, 1, 2, 4, 0},
          {0, 1, 4, 5, 0},
          {0, 4, 5, 0, 0},
      };
      const float r_wt[4][5] = {
          {0.31f, 0.22f, 0.19f, 0.11f, 0.17f},
          {0.40f, 0.25f, 0.15f, 0.20f, 0.0f},
          {0.28f, 0.33f, 0.21f, 0.18f, 0.0f},
          {0.50f, 0.30f, 0.20f, 0.0f, 0.0f},
      };

      std::vector<std::vector<float>> y_single(4, std::vector<float>(kProdLat, 0.0f));
      std::vector<std::vector<float>> y_batch(16, std::vector<float>(kProdLat, 0.0f));
      cpu::Mxfp4Row batch_rows[16];
      for (uint32_t r = 0; r < 4; ++r) {
        cpu::Mxfp4Row sr{xs[r].data(), y_single[r].data(), r_cnt[r], {}, {}};
        batch_rows[r] = {xs[r].data(), y_batch[r].data(), r_cnt[r], {}, {}};
        for (uint32_t s = 0; s < r_cnt[r]; ++s) {
          sr.index[s] = r_idx[r][s];
          sr.weight[s] = r_wt[r][s];
          batch_rows[r].index[s] = r_idx[r][s];
          batch_rows[r].weight[s] = r_wt[r][s];
        }
        cpu::mxfp4_rows_async_pipelined(std::span<const cpu::Mxfp4Row>(&sr, 1), uv_trans, kNumExp, false,
                                        nop_promote, false, nop_some, nop_wait,
                                        kProdLat, kUInter, kClamp, scratch, pool, cpu::Isa::Avx512);
      }

      uint32_t next_cqe;
      auto nop_promote = [](unsigned, unsigned) {};
      auto wait_some = [&](uint32_t* out_idx, uint32_t cap) -> uint32_t {
        if (next_cqe >= kNumExp || cap == 0) return 0;
        out_idx[0] = next_cqe++;
        return 1;
      };
      auto wait_all = []() {};
      for (uint32_t r = 4; r < 16; ++r) {
        batch_rows[r] = batch_rows[r % 4];
        batch_rows[r].y = y_batch[r].data();
      }
      for (uint32_t n : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
        next_cqe = 4;
        cpu::mxfp4_rows_async_pipelined({batch_rows, n}, uv_mix, 4, false, nop_promote, true, wait_some, wait_all,
                                        kProdLat, kUInter, kClamp, scratch, pool, cpu::Isa::Avx512);
        for (uint32_t r = 0; r < n; ++r)
          check(std::memcmp(y_batch[r].data(), y_single[r % 4].data(), kProdLat * sizeof(float)) == 0,
                "mixed raw/transposed union batch must be bitwise identical to M=1");
      }
    }
    std::print("PASS test_mxfp4_prod768_and_error (raw={:.2e}, trans={:.2e})\n", max_p, max_pt);
  }
}

void test_worker_placement() {
  cpu_set_t before{}, after{};
  check(sched_getaffinity(0, sizeof before, &before) == 0, "read caller affinity");
  std::vector<int> cpus;
  for (int i = 0; i < CPU_SETSIZE && cpus.size() < 2; ++i)
    if (CPU_ISSET(i, &before)) cpus.push_back(i);
  if (cpus.size() < 2) return;

  cpu::Pool pool(2, cpus, false);
  struct Worker {
    std::thread::id id;
    int cpu;
  } workers[2]{};
  pool.run([](void* ctx, unsigned tid, unsigned) {
    static_cast<Worker*>(ctx)[tid] = {std::this_thread::get_id(), sched_getcpu()};
  }, workers);
  check(sched_getaffinity(0, sizeof after, &after) == 0 && CPU_EQUAL(&before, &after), "caller affinity changed");
  for (unsigned i = 0; i < 2; ++i)
    check(workers[i].id != std::this_thread::get_id() && workers[i].cpu == cpus[i], "worker placement");
}

void test_pending_promotion() {
  // At ten first touches the probation queue fills its quarter of a 40-slot
  // store. Its oldest entry is also a hit in the next batch of reads.
  constexpr uint32_t dim = 128, q = dim * dim / 2, s = dim * dim / 32;
  loader::M5HostExpertStore store;
  store.init(1, 42, dim, dim, q, s, q, s, 40, {"/dev/zero"});
  std::vector<uint8_t> zeros(q);
  for (uint32_t e = 0; e < 30; ++e)
    store.preload_ram(0, e, zeros.data(), zeros.data(), zeros.data(), zeros.data());
  for (uint32_t e = 30; e < 42; ++e) store.register_disk(0, e, 0, 0, 0, 0, 0);
  cpu::Pool pool(2);
  float x[dim]{}, y[dim];
  std::vector<float> scratch;
  cpu::Mxfp4Row first{x, y, 10, {30, 31, 32, 33, 34, 35, 36, 37, 38, 39}, {}};
  store.evaluate(0, {&first, 1}, 1.0f, scratch, pool);
  cpu::Mxfp4Row next{x, y, 3, {40, 30, 41}, {}};
  auto replay = next;
  store.evaluate(0, {&next, 1}, 1.0f, scratch, pool);
  store.evaluate(0, {&replay, 1}, 1.0f, scratch, pool);
  check(store.ram_used() == 40 && store.nvme_misses() == 12 && store.ram_hits() == 4,
        "an eviction displaced a pending promotion");

  // Verify pin_slot prevents eviction and detach_pinned_slot + attach_detached_slot swaps cleanly.
  const auto pin = store.pin_slot(0, 30);
  check(pin.ptr != nullptr && pin.slot != UINT32_MAX, "pin_slot must find warm expert 30");
  // Evict many entries while expert 30 is pinned; expert 30 must remain resident.
  cpu::Mxfp4Row churn{x, y, 2, {40, 41}, {}};
  for (int i = 0; i < 4; ++i) {
    auto r = churn;
    store.evaluate(0, {&r, 1}, 1.0f, scratch, pool);
  }
  uint8_t* raw = store.detach_pinned_slot(pin.slot, 0, 30);
  check(raw != nullptr, "detach_pinned_slot must succeed while expert 30 is pinned");
  store.attach_detached_slot(pin.slot, 0, 41, false);
  check(store.ram_used() <= 40, "attach_detached_slot must preserve RAM capacity");
}

}  // namespace

int main() {
  test_params_and_plan();
  test_mxfp4_cpu_kernel();
  test_worker_placement();
  test_pending_promotion();
  return 0;
}
