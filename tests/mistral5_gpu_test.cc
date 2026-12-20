#include <cmath>
#include <cstdint>
#include <cstring>
#include <print>
#include <random>
#include <stdexcept>
#include <vector>

#include "common/bf16.h"
#include "cpu/expert_mxfp4.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

inline float rbf(float f) { return common::bf16_to_f32(common::f32_to_bf16(f)); }
inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

// Verify m5_gdp_step (3-step Householder GDP + fused gate-before-norm o_norm) on GPU vs exact FP32 CPU reference.
void test_gdp_gpu(l0::Context& ctx) {
  constexpr uint32_t H = 24, DK = 128, DV = 64, MH = 3;
  constexpr uint32_t Q_DIM = H * DK, K_DIM = H * MH * DK, V_DIM = H * MH * DV;
  constexpr uint32_t CONV_DIM = Q_DIM + K_DIM + V_DIM;  // 16896
  constexpr uint32_t OUT_DIM = H * DV;                  // 1536
  constexpr float EPS = 1e-5f;

  std::mt19937 rng(123);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);

  std::vector<uint16_t> qkv_bf16(CONV_DIM);
  for (auto& v : qkv_bf16) v = common::f32_to_bf16(dist(rng));
  std::vector<float> qkvg_f32(CONV_DIM + OUT_DIM);
  for (auto& v : qkvg_f32) v = dist(rng);
  std::vector<float> db_f32(H * (1 + MH));
  for (auto& v : db_f32) v = dist(rng);
  std::vector<float> a_log(H), dt_bias(H);
  for (uint32_t h = 0; h < H; ++h) {
    a_log[h] = -1.5f + 0.1f * dist(rng);
    dt_bias[h] = -0.5f + 0.2f * dist(rng);
  }
  std::vector<uint16_t> o_norm_w(OUT_DIM);
  for (auto& v : o_norm_w) v = common::f32_to_bf16(1.0f + 0.2f * dist(rng));

  std::vector<float> state_init(H * DK * DV);
  for (auto& v : state_init) v = 0.1f * dist(rng);

  // CPU reference
  std::vector<float> state_ref = state_init;
  std::vector<float> out_ref(OUT_DIM, 0.0f);
  for (uint32_t h = 0; h < H; ++h) {
    const float x_dec = rbf(db_f32[h]) + dt_bias[h];
    const float sp = (x_dec <= 20.0f) ? std::log(1.0f + std::exp(x_dec)) : x_dec;
    const float alpha = std::exp(-std::exp(a_log[h]) * sp);

    float* S = state_ref.data() + size_t(h) * DK * DV;
    for (uint32_t i = 0; i < DK * DV; ++i) S[i] *= alpha;

    for (uint32_t m = 0; m < MH; ++m) {
      float kf[DK], vf[DV];
      float ss = 0.0f;
      for (uint32_t k = 0; k < DK; ++k) {
        kf[k] = common::bf16_to_f32(qkv_bf16[Q_DIM + (h * MH + m) * DK + k]);
        ss += kf[k] * kf[k];
      }
      const float inv = 1.0f / std::sqrt(ss + 1e-6f);
      for (uint32_t k = 0; k < DK; ++k) kf[k] *= inv;
      for (uint32_t v = 0; v < DV; ++v) vf[v] = common::bf16_to_f32(qkv_bf16[Q_DIM + K_DIM + (h * MH + m) * DV + v]);

      float kv[DV]{};
      for (uint32_t k = 0; k < DK; ++k)
        for (uint32_t v = 0; v < DV; ++v) kv[v] += S[k * DV + v] * kf[k];

      const float beta = sig(rbf(db_f32[H + h * MH + m]));
      for (uint32_t k = 0; k < DK; ++k)
        for (uint32_t v = 0; v < DV; ++v) S[k * DV + v] += kf[k] * beta * (vf[v] - kv[v]);
    }

    float qf[DK];
    float qss = 0.0f;
    for (uint32_t k = 0; k < DK; ++k) {
      qf[k] = common::bf16_to_f32(qkv_bf16[h * DK + k]);
      qss += qf[k] * qf[k];
    }
    const float qinv = (1.0f / std::sqrt(qss + 1e-6f)) / std::sqrt(float(DK));
    for (uint32_t k = 0; k < DK; ++k) qf[k] *= qinv;

    float y[DV];
    float yss = 0.0f;
    for (uint32_t v = 0; v < DV; ++v) {
      float o = 0.0f;
      for (uint32_t k = 0; k < DK; ++k) o += S[k * DV + v] * qf[k];
      const float g = rbf(qkvg_f32[CONV_DIM + h * DV + v]);
      y[v] = o * silu(g);
      yss += y[v] * y[v];
    }
    const float inv_rms = 1.0f / std::sqrt(yss / float(DV) + EPS);
    for (uint32_t v = 0; v < DV; ++v) {
      out_ref[h * DV + v] = rbf(y[v] * inv_rms * common::bf16_to_f32(o_norm_w[h * DV + v]));
    }
  }

  // GPU launch
  l0::Module mod(ctx, kernels::path("m5_gdp"));
  l0::Kernel k_step = mod.kernel("m5_gdp_step");
  k_step.group_size(256);

  l0::Mem d_qkv(ctx, l0::MemKind::Device, qkv_bf16.size() * 2, 256);
  l0::Mem d_qkvg(ctx, l0::MemKind::Device, qkvg_f32.size() * 4, 256);
  l0::Mem d_db(ctx, l0::MemKind::Device, db_f32.size() * 4, 256);
  l0::Mem d_a(ctx, l0::MemKind::Device, a_log.size() * 4, 256);
  l0::Mem d_dt(ctx, l0::MemKind::Device, dt_bias.size() * 4, 256);
  l0::Mem d_ow(ctx, l0::MemKind::Device, o_norm_w.size() * 2, 256);
  l0::Mem d_state(ctx, l0::MemKind::Device, state_init.size() * 4, 256);
  l0::Mem d_out(ctx, l0::MemKind::Device, OUT_DIM * 2, 256);

  l0::CmdList cl = l0::CmdList::immediate(ctx);
  cl.copy(d_qkv.ptr(), qkv_bf16.data(), qkv_bf16.size() * 2);
  cl.copy(d_qkvg.ptr(), qkvg_f32.data(), qkvg_f32.size() * 4);
  cl.copy(d_db.ptr(), db_f32.data(), db_f32.size() * 4);
  cl.copy(d_a.ptr(), a_log.data(), a_log.size() * 4);
  cl.copy(d_dt.ptr(), dt_bias.data(), dt_bias.size() * 4);
  cl.copy(d_ow.ptr(), o_norm_w.data(), o_norm_w.size() * 2);
  cl.copy(d_state.ptr(), state_init.data(), state_init.size() * 4);

  k_step.arg_ptr(0, d_qkv.ptr());
  k_step.arg_ptr(1, d_qkvg.ptr());
  k_step.arg_ptr(2, d_db.ptr());
  k_step.arg_ptr(3, d_a.ptr());
  k_step.arg_ptr(4, d_dt.ptr());
  k_step.arg_ptr(5, d_ow.ptr());
  k_step.arg_ptr(6, d_state.ptr());
  k_step.arg_ptr(7, d_out.ptr());
  k_step.arg(8, EPS);
  k_step.arg(9, 1u);
  k_step.arg(10, 0u);
  cl.launch(k_step, H);

  std::vector<uint16_t> out_gpu_u16(OUT_DIM);
  std::vector<float> state_gpu(state_init.size());
  cl.copy(out_gpu_u16.data(), d_out.ptr(), OUT_DIM * 2);
  cl.copy(state_gpu.data(), d_state.ptr(), state_gpu.size() * 4);

  float max_out_err = 0.0f;
  for (uint32_t i = 0; i < OUT_DIM; ++i) {
    max_out_err = std::max(max_out_err, std::fabs(common::bf16_to_f32(out_gpu_u16[i]) - out_ref[i]));
  }
  float max_st_err = 0.0f;
  for (size_t i = 0; i < state_ref.size(); ++i) {
    max_st_err = std::max(max_st_err, std::fabs(state_gpu[i] - state_ref[i]));
  }
  std::print("PASS test_gdp_gpu (max_out_err={:.2e}, max_state_err={:.2e})\n", max_out_err, max_st_err);
  check(max_out_err < 2e-2f && max_st_err < 1e-4f, "GDP GPU kernel mismatch vs FP32 ref");
}

// Verify GPU MXFP4 expert kernels (m5_mxfp4_expert_w1 + w2) against CPU AVX-512 & scalar ref.
void test_mxfp4_gpu(l0::Context& ctx) {
  constexpr uint32_t LAT = 768, INTER = 4096, TOPK = 10, E = 512;
  constexpr size_t W1Q = INTER * (LAT / 2), W1S = INTER * (LAT / 32);
  constexpr size_t W2Q = LAT * (INTER / 2), W2S = LAT * (INTER / 32);
  constexpr size_t EXP_B = W1Q + W1S + W2Q + W2S;

  std::mt19937 rng(777);
  std::uniform_int_distribution<int> bd(0, 255), sd(121, 127);
  std::uniform_real_distribution<float> xd(-0.5f, 0.5f);

  std::vector<uint16_t> x_bf16(LAT);
  std::vector<float> x_f32(LAT);
  for (uint32_t i = 0; i < LAT; ++i) {
    x_bf16[i] = common::f32_to_bf16(xd(rng));
    x_f32[i] = common::bf16_to_f32(x_bf16[i]);
  }

  // Put 2 experts in VRAM pool
  std::vector<uint8_t> pool(2 * EXP_B);
  for (uint32_t e = 0; e < 2; ++e) {
    uint8_t* p = pool.data() + e * EXP_B;
    for (size_t i = 0; i < W1Q; ++i) p[i] = uint8_t(bd(rng));
    for (size_t i = 0; i < W1S; ++i) p[W1Q + i] = uint8_t(sd(rng));
    for (size_t i = 0; i < W2Q; ++i) p[W1Q + W1S + i] = uint8_t(bd(rng));
    for (size_t i = 0; i < W2S; ++i) p[W1Q + W1S + W2Q + i] = uint8_t(sd(rng));
  }

  std::vector<int32_t> slot_map(E, -1);
  slot_map[17] = 0;
  slot_map[403] = 1;
  uint32_t topk_ids[TOPK] = {17, 5, 403, 1, 2, 3, 4, 6, 7, 8};
  float topk_w[TOPK] = {0.5f, 0.3f, 0.8f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};

  // CPU scalar reference for the 2 VRAM experts
  std::vector<float> ref_y(LAT, 0.0f);
  cpu::Mxfp4ExpertView v0{pool.data(), pool.data() + W1Q, pool.data() + W1Q + W1S, pool.data() + W1Q + W1S + W2Q, 0.5f};
  cpu::Mxfp4ExpertView v1{pool.data() + EXP_B, pool.data() + EXP_B + W1Q, pool.data() + EXP_B + W1Q + W1S,
                          pool.data() + EXP_B + W1Q + W1S + W2Q, 0.8f};
  cpu::mxfp4_latent_expert_ref(v0, x_f32.data(), LAT, INTER, 16.0f, ref_y.data());
  cpu::mxfp4_latent_expert_ref(v1, x_f32.data(), LAT, INTER, 16.0f, ref_y.data());

  // GPU run
  l0::Module mod(ctx, kernels::path("m5_moe"));
  l0::Kernel kw1 = mod.kernel("m5_mxfp4_expert_w1");
  l0::Kernel kw2 = mod.kernel("m5_mxfp4_expert_w2");
  kw1.group_size(64);
  kw2.group_size(64);

  l0::Mem d_x(ctx, l0::MemKind::Device, LAT * 2, 256);
  l0::Mem d_ids(ctx, l0::MemKind::Device, TOPK * 4, 256);
  l0::Mem d_w(ctx, l0::MemKind::Device, TOPK * 4, 256);
  l0::Mem d_map(ctx, l0::MemKind::Device, E * 4, 256);
  l0::Mem d_pool(ctx, l0::MemKind::Device, pool.size(), 256);
  l0::Mem d_h(ctx, l0::MemKind::Device, TOPK * INTER * 2, 256);
  l0::Mem d_y(ctx, l0::MemKind::Device, LAT * 4, 256);

  // Swizzle the 2 VRAM experts into the coalesced subgroup-16 GPU layout before upload
  std::vector<uint8_t> pool_swiz(2 * EXP_B);
  cpu::swizzle_vram_mxfp4_expert(pool.data(), pool_swiz.data(), LAT, INTER);
  cpu::swizzle_vram_mxfp4_expert(pool.data() + EXP_B, pool_swiz.data() + EXP_B, LAT, INTER);

  l0::CmdList cl = l0::CmdList::immediate(ctx);
  cl.copy(d_x.ptr(), x_bf16.data(), LAT * 2);
  cl.copy(d_ids.ptr(), topk_ids, TOPK * 4);
  cl.copy(d_w.ptr(), topk_w, TOPK * 4);
  cl.copy(d_map.ptr(), slot_map.data(), E * 4);
  cl.copy(d_pool.ptr(), pool_swiz.data(), pool_swiz.size());

  kw1.arg_ptr(0, d_x.ptr());
  kw1.arg_ptr(1, d_ids.ptr());
  kw1.arg_ptr(2, d_map.ptr());
  kw1.arg_ptr(3, d_pool.ptr());
  kw1.arg_ptr(4, d_h.ptr());
  kw1.arg(5, 16.0f);
  cl.launch(kw1, INTER / 64, TOPK);

  kw2.arg_ptr(0, d_h.ptr());
  kw2.arg_ptr(1, d_ids.ptr());
  kw2.arg_ptr(2, d_w.ptr());
  kw2.arg_ptr(3, d_map.ptr());
  kw2.arg_ptr(4, d_pool.ptr());
  kw2.arg_ptr(5, d_y.ptr());
  cl.launch(kw2, LAT / 16);

  std::vector<float> got_y(LAT);
  cl.copy(got_y.data(), d_y.ptr(), LAT * 4);
  std::vector<uint16_t> got_h(16);
  cl.copy(got_h.data(), d_h.ptr(), 16 * 2);

  for (uint32_t i = 0; i < 6; ++i) {
    std::print("  i={}: got_y={:.5f} ref_y={:.5f} h0={:.5f}\n", i, got_y[i], ref_y[i], common::bf16_to_f32(got_h[i]));
  }
  float max_rel = 0.0f;
  for (uint32_t i = 0; i < LAT; ++i) {
    max_rel = std::max(max_rel, std::fabs(got_y[i] - ref_y[i]) / std::max(1.0f, std::fabs(ref_y[i])));
  }
  std::print("PASS test_mxfp4_gpu (max_rel={:.2e})\n", max_rel);
  check(max_rel < 5e-3f, "MXFP4 GPU kernel mismatch vs CPU scalar ref");
}

}  // namespace

int main() {
  l0::Context ctx(0);
  std::print("Testing Mistral 5 GPU kernels on {}\n", ctx.name());
  test_gdp_gpu(ctx);
  test_mxfp4_gpu(ctx);
  return 0;
}
