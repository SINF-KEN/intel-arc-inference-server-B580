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
#include "l0/sync_event.h"

namespace {

void check(bool cond, const char* msg) {
  if (!cond) throw std::runtime_error(std::string("FAIL: ") + msg);
}

inline float rbf(float f) { return common::bf16_to_f32(common::f32_to_bf16(f)); }
inline float sig(float x) { return 1.0f / (1.0f + std::exp(-x)); }
inline float silu(float x) { return x / (1.0f + std::exp(-x)); }

// Integer inputs keep all partial sums exact, including the DPAS prompt path.
void test_int8(l0::Context& ctx, bool split) {
  const uint32_t K = split ? 3072 : 192, N = split ? 4096 : 18432;
  constexpr uint32_t M = 16;
  std::mt19937 rng(19);
  std::vector<int8_t> w(N * K);
  std::vector<float> scale(N), ref(M * N), out(M * N);
  std::vector<uint16_t> x(M * K);
  for (auto& v : x) v = common::f32_to_bf16(float(int(rng() % 63) - 31));
  for (uint32_t n = 0; n < N; ++n) {
    scale[n] = float(n % 7 + 1) / 16;
    for (uint32_t k = 0; k < K; ++k) {
      const int8_t q = int(rng() % 255) - 127;
      const uint32_t tile = (N >= 4096 && K % 64 == 0) ? (k / 64) * (N / 16) + n / 16 : (n / 16) * (K / 64) + k / 64;
      w[tile * 1024 + (k % 64) * 16 + n % 16] = q;
      for (uint32_t m = 0; m < M; ++m) ref[m * N + n] += q * common::bf16_to_f32(x[m * K + k]);
    }
    for (uint32_t m = 0; m < M; ++m) ref[m * N + n] *= scale[n];
  }
  l0::Module mod(ctx, kernels::path("m5_linear"));
  auto cl = l0::CmdList::immediate(ctx);
  l0::Mem dw(ctx, l0::MemKind::Device, w.size()), ds(ctx, l0::MemKind::Device, N * 4);
  l0::Mem dx(ctx, l0::MemKind::Device, M * K * 2), dy(ctx, l0::MemKind::Device, M * N * 4);
  cl.copy(dw.ptr(), w.data(), w.size());
  cl.copy(ds.ptr(), scale.data(), N * 4);
  cl.copy(dx.ptr(), x.data(), M * K * 2);
  for (bool dpas : {false, true}) {
    auto kernel = mod.kernel(dpas ? "m5_dpas" : "m5_linear");
    kernel.group_size(64);
    kernel.arg_ptr(0, dw.ptr());
    kernel.arg_ptr(1, ds.ptr());
    kernel.arg_ptr(2, dx.ptr());
    kernel.arg_ptr(3, dy.ptr());
    kernel.arg(4, K);
    kernel.arg(5, N);
    kernel.arg(7, 0u);
    if (!dpas) { kernel.arg(8, uint32_t(split)); kernel.arg(9, 0.0f); } else { kernel.arg(8, 0.0f); }
    const uint32_t batch = dpas ? 8 : 4;
    for (uint32_t rows : {1u, 2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
      kernel.arg(6, rows);
      cl.launch(kernel, N / (split && !dpas ? 16 : 64), (rows + batch - 1) / batch);
      cl.copy(out.data(), dy.ptr(), rows * N * 4);
      check(std::memcmp(out.data(), ref.data(), rows * N * 4) == 0, "INT8 output differs from reference");
    }
  }
  std::print("PASS INT8 projections (K={}, N={}, M=1..8,16, linear and DPAS)\n", K, N);

  if (!split) {
    // Verify m5_lm_head_rescore_i8 + m5_draft_select against full m5_linear INT8 (row 0).
    constexpr uint32_t kBuckets = 256;
    constexpr uint32_t kPerBucket = 2;
    constexpr uint32_t kCands = kBuckets * kPerBucket;
    std::vector<uint32_t> cids(kBuckets * 4, N);
    for (uint32_t b = 0; b < kBuckets; ++b) {
      cids[b * 4 + 0] = (b * 17u) % N;
      cids[b * 4 + 1] = (b * 17u + 5u) % N;
    }
    l0::Mem d_cids(ctx, l0::MemKind::Device, cids.size() * 4, 256);
    l0::Mem d_cvals(ctx, l0::MemKind::Device, kCands * 4, 256);
    l0::Mem d_out_id(ctx, l0::MemKind::Device, 16, 256);
    l0::Mem d_out_sh(ctx, l0::MemKind::Device, 16, 256);
    cl.copy(d_cids.ptr(), cids.data(), cids.size() * 4);
    auto k_res = mod.kernel("m5_lm_head_rescore_i8");
    k_res.group_size(64);
    k_res.arg_ptr(0, dw.ptr());
    k_res.arg_ptr(1, ds.ptr());
    k_res.arg_ptr(2, dx.ptr());
    k_res.arg_ptr(3, d_cids.ptr());
    k_res.arg_ptr(4, d_cvals.ptr());
    k_res.arg_ptr(5, dy.ptr());
    k_res.arg(6, K);
    k_res.arg(7, N);
    k_res.arg(8, kPerBucket);
    cl.launch(k_res, kCands);
    auto k_sel = mod.kernel("m5_draft_select");
    k_sel.group_size(256);
    k_sel.arg_ptr(0, d_cids.ptr());
    k_sel.arg_ptr(1, d_cvals.ptr());
    k_sel.arg_ptr(2, d_out_id.ptr());
    k_sel.arg_ptr(3, d_out_sh.ptr());
    k_sel.arg(4, kCands);
    k_sel.arg(5, kPerBucket);
    k_sel.arg(6, N);
    cl.launch(k_sel, 1);
    std::vector<float> got_cv(kCands);
    uint32_t got_id = N;
    float got_sh = 0.0f;
    cl.copy(got_cv.data(), d_cvals.ptr(), kCands * 4);
    cl.copy(&got_id, d_out_id.ptr(), 4);
    cl.copy(&got_sh, d_out_sh.ptr(), 4);
    float best_v = -INFINITY;
    uint32_t best_id = N;
    for (uint32_t ci = 0; ci < kCands; ++ci) {
      const uint32_t id = cids[(ci / kPerBucket) * 4 + (ci % kPerBucket)];
      check(got_cv[ci] == ref[id], "m5_lm_head_rescore_i8 mismatch vs reference");
      if (got_cv[ci] > best_v || (got_cv[ci] == best_v && id < best_id)) {
        best_v = got_cv[ci];
        best_id = id;
      }
    }
    check(got_id == best_id && got_sh > 0.0f && got_sh <= 1.0f, "m5_draft_select argmax/share mismatch");
    std::print("PASS m5_lm_head_rescore_i8 + m5_draft_select ({} cands, exact match)\n", kCands);
  }
}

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

  std::vector<uint16_t> state_init_bf16(H * DK * DV);
  std::vector<float> state_init(H * DK * DV);
  for (size_t i = 0; i < state_init.size(); ++i) {
    state_init_bf16[i] = common::f32_to_bf16(0.1f * dist(rng));
    state_init[i] = common::bf16_to_f32(state_init_bf16[i]);
  }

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
  l0::Mem d_state(ctx, l0::MemKind::Device, state_init_bf16.size() * 2, 256);
  l0::Mem d_out(ctx, l0::MemKind::Device, OUT_DIM * 2, 256);

  l0::CmdList cl = l0::CmdList::immediate(ctx);
  cl.copy(d_qkv.ptr(), qkv_bf16.data(), qkv_bf16.size() * 2);
  cl.copy(d_qkvg.ptr(), qkvg_f32.data(), qkvg_f32.size() * 4);
  cl.copy(d_db.ptr(), db_f32.data(), db_f32.size() * 4);
  cl.copy(d_a.ptr(), a_log.data(), a_log.size() * 4);
  cl.copy(d_dt.ptr(), dt_bias.data(), dt_bias.size() * 4);
  cl.copy(d_ow.ptr(), o_norm_w.data(), o_norm_w.size() * 2);
  cl.copy(d_state.ptr(), state_init_bf16.data(), state_init_bf16.size() * 2);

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
  k_step.arg(11, 0u);
  k_step.arg(12, 1u);
  cl.launch(k_step, H);

  std::vector<uint16_t> out_gpu_u16(OUT_DIM);
  std::vector<uint16_t> state_gpu_bf16(state_init_bf16.size());
  cl.copy(out_gpu_u16.data(), d_out.ptr(), OUT_DIM * 2);
  cl.copy(state_gpu_bf16.data(), d_state.ptr(), state_gpu_bf16.size() * 2);

  float max_out_err = 0.0f;
  for (uint32_t i = 0; i < OUT_DIM; ++i) {
    max_out_err = std::max(max_out_err, std::fabs(common::bf16_to_f32(out_gpu_u16[i]) - out_ref[i]));
  }
  float max_st_err = 0.0f;
  for (size_t i = 0; i < state_ref.size(); ++i) {
    max_st_err = std::max(max_st_err, std::fabs(common::bf16_to_f32(state_gpu_bf16[i]) - rbf(state_ref[i])));
  }
  std::print("PASS test_gdp_gpu (max_out_err={:.2e}, max_state_err={:.2e})\n", max_out_err, max_st_err);
  check(max_out_err < 2e-2f && max_st_err < 2e-4f, "GDP GPU kernel mismatch vs BF16-stored FP32 ref");

  // Also verify O(1) GDP state ring wraparound (4-slot ring: 0 -> 1 -> 2 -> 3 -> 0 -> 1) and rewind.
  constexpr uint32_t kRingSlots = 4;
  const size_t state_elems = state_init_bf16.size();
  l0::Mem d_ring(ctx, l0::MemKind::Device, kRingSlots * state_elems * 2, 256);
  cl.copy(d_ring.ptr(), state_init_bf16.data(), state_elems * 2);
  for (uint32_t step = 0; step < 5; ++step) {
    const uint32_t src_slot = step % kRingSlots;
    k_step.arg_ptr(6, d_ring.ptr());
    k_step.arg(9, 1u);
    k_step.arg(10, 1u);   // save = 1 writes post-step state into (src_slot + 1) % n_slots
    k_step.arg(11, src_slot);
    k_step.arg(12, kRingSlots);
    cl.launch(k_step, H);
  }
  // Compare ring slot 1 (step 5) and rewound ring slot 3 (step 3) against linear single-slot replay.
  l0::Mem d_lin(ctx, l0::MemKind::Device, state_elems * 2, 256);
  cl.copy(d_lin.ptr(), state_init_bf16.data(), state_elems * 2);
  std::vector<uint16_t> lin_s3(state_elems), lin_s5(state_elems);
  for (uint32_t step = 0; step < 5; ++step) {
    k_step.arg_ptr(6, d_lin.ptr());
    k_step.arg(9, 1u);
    k_step.arg(10, 0u);
    k_step.arg(11, 0u);
    k_step.arg(12, 1u);
    cl.launch(k_step, H);
    if (step == 2) cl.copy(lin_s3.data(), d_lin.ptr(), state_elems * 2);
  }
  cl.copy(lin_s5.data(), d_lin.ptr(), state_elems * 2);
  std::vector<uint16_t> ring_s1(state_elems), ring_s3(state_elems);
  cl.copy(ring_s1.data(), static_cast<const uint8_t*>(d_ring.ptr()) + size_t(1) * state_elems * 2, state_elems * 2);
  cl.copy(ring_s3.data(), static_cast<const uint8_t*>(d_ring.ptr()) + size_t(3) * state_elems * 2, state_elems * 2);
  check(std::memcmp(ring_s1.data(), lin_s5.data(), state_elems * 2) == 0,
        "GDP ring wraparound step-5 state differs from single-slot replay");
  check(std::memcmp(ring_s3.data(), lin_s3.data(), state_elems * 2) == 0,
        "GDP ring rewind step-3 slot differs from single-slot replay");
  std::print("PASS test_gdp_gpu_ring_wraparound (bitwise 5-step 4-slot ring + rewind)\n");
}

// Verify GPU MXFP4 expert kernels (m5_mxfp4_expert_w1 + w2) against CPU AVX-512 & scalar ref.
void test_route(l0::Context& ctx) {
  // Equal scores across subgroups, both halves of one lane and an entire row.
  constexpr uint32_t experts = 512, top = 10;
  constexpr uint32_t expected[top] = {0, 1, 16, 31, 64, 255, 256, 257, 272, 511};
  float logits[2 * experts]{}, bias[experts]{};
  for (auto e : expected) logits[e] = 1.0f;
  uint32_t ids[2 * top];
  float weights[2 * top];
  l0::Module mod(ctx, kernels::path("m5_moe"));
  auto cl = l0::CmdList::immediate(ctx);
  l0::Mem x(ctx, l0::MemKind::Device, sizeof logits), b(ctx, l0::MemKind::Device, sizeof bias);
  l0::Mem i(ctx, l0::MemKind::Device, sizeof ids), w(ctx, l0::MemKind::Device, sizeof weights);
  cl.copy(x.ptr(), logits, sizeof logits);
  cl.copy(b.ptr(), bias, sizeof bias);
  auto route = mod.kernel("m5_route");
  route.group_size(256);
  route.arg_ptr(0, x.ptr());
  route.arg_ptr(1, b.ptr());
  route.arg_ptr(2, i.ptr());
  route.arg_ptr(3, w.ptr());
  route.arg(4, 10.0f);
  route.arg_ptr(6, i.ptr());
  route.arg_ptr(7, i.ptr());
  route.arg_ptr(8, i.ptr());
  route.arg_ptr(9, i.ptr());
  route.arg_ptr(10, i.ptr());
  route.arg(11, 0u);
  for (uint32_t space : {0u, 1u}) {
    route.arg(5, space);
    cl.launch(route, 1, 2);
    cl.copy(ids, i.ptr(), sizeof ids);
    cl.copy(weights, w.ptr(), sizeof weights);
    for (uint32_t k = 0; k < top; ++k) {
      check(ids[k] == expected[k] && ids[top + k] == k, "router tie order");
      check(weights[k] == weights[0] && weights[top + k] == 1.0f, "router weights");
    }
  }
  // Verify fused M=1 m5_route_union metadata emission (emit_union=1).
  std::vector<int32_t> smap(experts, -1);
  smap[expected[1]] = 7;
  smap[expected[4]] = 2;
  smap[expected[7]] = 19;
  smap[expected[9]] = 0;
  l0::Mem d_smap(ctx, l0::MemKind::Device, smap.size() * sizeof(int32_t));
  l0::Mem d_nb(ctx, l0::MemKind::Device, 64 * sizeof(uint32_t));
  l0::Mem d_bvslot(ctx, l0::MemKind::Device, 64 * sizeof(uint32_t));
  l0::Mem d_bcnt(ctx, l0::MemKind::Device, 64 * sizeof(uint32_t));
  l0::Mem d_brs(ctx, l0::MemKind::Device, 256 * sizeof(uint32_t));
  cl.copy(d_smap.ptr(), smap.data(), smap.size() * sizeof(int32_t));
  route.arg(5, 1u);
  route.arg_ptr(6, d_smap.ptr());
  route.arg_ptr(7, d_nb.ptr());
  route.arg_ptr(8, d_bvslot.ptr());
  route.arg_ptr(9, d_bcnt.ptr());
  route.arg_ptr(10, d_brs.ptr());
  route.arg(11, 1u);
  cl.launch(route, 1, 1);
  uint32_t nb = 0, bvslot[top]{}, bcnt[top]{}, brs[top * 4]{};
  cl.copy(&nb, d_nb.ptr(), sizeof nb);
  cl.copy(bvslot, d_bvslot.ptr(), sizeof bvslot);
  cl.copy(bcnt, d_bcnt.ptr(), sizeof bcnt);
  cl.copy(brs, d_brs.ptr(), sizeof brs);
  check(nb == 4u, "fused m5_route_union num_batches mismatch");
  constexpr uint32_t exp_vslot[4] = {7u, 2u, 19u, 0u};
  constexpr uint32_t exp_rs[4] = {1u, 4u, 7u, 9u};
  for (uint32_t b_i = 0; b_i < 4u; ++b_i) {
    check(bvslot[b_i] == exp_vslot[b_i], "fused m5_route_union vslot mismatch");
    check(bcnt[b_i] == 1u, "fused m5_route_union cnt mismatch");
    check(brs[b_i * 4u] == exp_rs[b_i], "fused m5_route_union rs mismatch");
  }
  std::print("PASS router ties in logit and score space + fused m5_route_union\n");
}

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
  float topk_w[TOPK] = {0.5f, 0.3f, 0.8f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f, 0.1f};

  // CPU scalar reference for the 2 VRAM experts
  std::vector<float> ref_y(LAT, 0.0f);
  cpu::Mxfp4ExpertView v0{pool.data(), pool.data() + W1Q, pool.data() + W1Q + W1S, pool.data() + W1Q + W1S + W2Q, 0.5f};
  cpu::Mxfp4ExpertView v1{pool.data() + EXP_B, pool.data() + EXP_B + W1Q, pool.data() + EXP_B + W1Q + W1S,
                          pool.data() + EXP_B + W1Q + W1S + W2Q, 0.8f};
  cpu::mxfp4_latent_expert_ref(v0, x_f32.data(), LAT, INTER, 16.0f, ref_y.data());
  cpu::mxfp4_latent_expert_ref(v1, x_f32.data(), LAT, INTER, 16.0f, ref_y.data());

  // GPU run: verify union-batched VRAM kernels (m5_vram_union + w1_union + w2_union + w2_combine)
  // against CPU scalar reference and bitwise M=1 == M=4 parity across mixed 1/2/3/4-user sharing.
  l0::Module mod(ctx, kernels::path("m5_moe"));
  l0::Mem d_map(ctx, l0::MemKind::Device, E * 4, 256);
  l0::Mem d_pool(ctx, l0::MemKind::Device, pool.size(), 256);

  // Swizzle the 2 VRAM experts into the coalesced subgroup-16 GPU layout before upload
  std::vector<uint8_t> pool_swiz(2 * EXP_B);
  cpu::swizzle_vram_mxfp4_expert(pool.data(), pool_swiz.data(), LAT, INTER);
  cpu::swizzle_vram_mxfp4_expert(pool.data() + EXP_B, pool_swiz.data() + EXP_B, LAT, INTER);

  l0::CmdList cl = l0::CmdList::immediate(ctx);
  cl.copy(d_pool.ptr(), pool_swiz.data(), pool_swiz.size());

  l0::Kernel kunion = mod.kernel("m5_vram_union");
  l0::Kernel kw1u = mod.kernel("m5_mxfp4_expert_w1_union");
  l0::Kernel kw2u = mod.kernel("m5_mxfp4_expert_w2_union");
  l0::Kernel kw2c = mod.kernel("m5_mxfp4_expert_w2_combine");
  kunion.group_size(256);
  kw1u.group_size(64);
  kw2u.group_size(64);
  kw2c.group_size(64);

  constexpr uint32_t R = 4;
  std::vector<uint16_t> x4_bf16(R * LAT);
  for (uint32_t r = 0; r < R; ++r) {
    if (r == 0) std::memcpy(x4_bf16.data(), x_bf16.data(), LAT * 2);
    else for (uint32_t i = 0; i < LAT; ++i) x4_bf16[r * LAT + i] = common::f32_to_bf16(xd(rng));
  }
  // Mixed expert sharing: exp 17 (4 users), exp 403 (3 users), plus 2-user and 1-user VRAM experts
  // mapped into the 2-slot pool so row 0 has exact {17 (0.5), 403 (0.8)} matching ref_y while testing
  // 1/2/3/4-user union batching across all 4 rows.
  slot_map[42] = 0;
  slot_map[100] = 1;
  cl.copy(d_map.ptr(), slot_map.data(), E * 4);
  const uint32_t mix_ids[R][TOPK] = {
      {17, 5, 403, 1, 2, 3, 4, 6, 7, 8},
      {17, 403, 42, 100, 8, 9, 10, 11, 12, 13},
      {17, 403, 42, 202, 14, 15, 16, 18, 19, 20},
      {17, 203, 204, 205, 21, 22, 23, 24, 25, 26},
  };
  std::vector<uint32_t> ids4(R * TOPK);
  std::vector<float> w4(R * TOPK);
  for (uint32_t r = 0; r < R; ++r) {
    for (uint32_t s = 0; s < TOPK; ++s) {
      ids4[r * TOPK + s] = mix_ids[r][s];
      w4[r * TOPK + s] = (r == 0) ? topk_w[s] : (0.1f + 0.03f * float((r + s) % 7));
    }
  }
  l0::Mem d_x4(ctx, l0::MemKind::Device, R * LAT * 2, 256);
  l0::Mem d_ids4(ctx, l0::MemKind::Device, R * TOPK * 4, 256);
  l0::Mem d_w4(ctx, l0::MemKind::Device, R * TOPK * 4, 256);
  l0::Mem d_h4(ctx, l0::MemKind::Device, R * TOPK * INTER * 2, 256);
  l0::Mem d_yp4(ctx, l0::MemKind::Device, R * TOPK * LAT * 4, 256);
  l0::Mem d_y4(ctx, l0::MemKind::Device, R * LAT * 4, 256);
  l0::Mem d_nb(ctx, l0::MemKind::Device, 256, 256);
  l0::Mem d_bv(ctx, l0::MemKind::Device, R * TOPK * 4, 256);
  l0::Mem d_bc(ctx, l0::MemKind::Device, R * TOPK * 4, 256);
  l0::Mem d_brs(ctx, l0::MemKind::Device, R * TOPK * 4 * 4, 256);
  l0::Mem d_bnz(ctx, l0::MemKind::Device, R * TOPK * 128 * 2, 256);

  auto run_union = [&](uint32_t rows, const uint16_t* xp, const uint32_t* idp, const float* wp,
                       std::vector<float>& out) {
    cl.copy(d_x4.ptr(), xp, rows * LAT * 2);
    cl.copy(d_ids4.ptr(), idp, rows * TOPK * 4);
    cl.copy(d_w4.ptr(), wp, rows * TOPK * 4);

    kunion.arg_ptr(0, d_ids4.ptr());
    kunion.arg_ptr(1, d_map.ptr());
    kunion.arg(2, rows);
    kunion.arg_ptr(3, d_nb.ptr());
    kunion.arg_ptr(4, d_bv.ptr());
    kunion.arg_ptr(5, d_bc.ptr());
    kunion.arg_ptr(6, d_brs.ptr());
    cl.launch(kunion, 1);

    kw1u.arg_ptr(0, d_x4.ptr());
    kw1u.arg_ptr(1, d_nb.ptr());
    kw1u.arg_ptr(2, d_bv.ptr());
    kw1u.arg_ptr(3, d_bc.ptr());
    kw1u.arg_ptr(4, d_brs.ptr());
    kw1u.arg_ptr(5, d_pool.ptr());
    kw1u.arg_ptr(6, d_h4.ptr());
    kw1u.arg(7, 16.0f);
    kw1u.arg_ptr(8, d_bnz.ptr());
    cl.launch(kw1u, INTER / 64, rows * TOPK);

    kw2u.arg_ptr(0, d_h4.ptr());
    kw2u.arg_ptr(1, d_nb.ptr());
    kw2u.arg_ptr(2, d_bv.ptr());
    kw2u.arg_ptr(3, d_bc.ptr());
    kw2u.arg_ptr(4, d_brs.ptr());
    kw2u.arg_ptr(5, d_pool.ptr());
    kw2u.arg_ptr(6, d_yp4.ptr());
    kw2u.arg_ptr(7, d_bnz.ptr());
    cl.launch(kw2u, LAT / 16, rows * TOPK);

    kw2c.arg_ptr(0, d_yp4.ptr());
    kw2c.arg_ptr(1, d_ids4.ptr());
    kw2c.arg_ptr(2, d_w4.ptr());
    kw2c.arg_ptr(3, d_map.ptr());
    kw2c.arg_ptr(4, d_y4.ptr());
    cl.launch(kw2c, LAT / 64, rows);

    out.resize(rows * LAT);
    cl.copy(out.data(), d_y4.ptr(), rows * LAT * 4);
  };

  std::vector<float> y_u4;
  run_union(R, x4_bf16.data(), ids4.data(), w4.data(), y_u4);
  float max_rel_u = 0.0f;
  for (uint32_t r = 0; r < R; ++r) {
    std::vector<float> y_u1;
    run_union(1, x4_bf16.data() + r * LAT, ids4.data() + r * TOPK, w4.data() + r * TOPK, y_u1);
    check(std::memcmp(y_u1.data(), y_u4.data() + r * LAT, LAT * sizeof(float)) == 0,
          "MXFP4 union GPU kernel row differs between M=1 and M=4 mixed sharing");
    if (r == 0) {
      for (uint32_t i = 0; i < LAT; ++i) {
        max_rel_u = std::max(max_rel_u, std::fabs(y_u1[i] - ref_y[i]) / std::max(1.0f, std::fabs(ref_y[i])));
      }
    }
  }
  std::print("PASS test_mxfp4_gpu_union (M1==M4 bitwise all 4 rows mixed 1/2/3/4-user sharing, max_rel={:.2e})\n",
             max_rel_u);
  check(max_rel_u < 5e-3f, "MXFP4 union GPU kernel mismatch vs CPU scalar ref");

  // Verify m5_swizzle_expert_gpu over async copy_cl_ -> SyncEventPool -> imm_ matches
  // cpu::swizzle_vram_mxfp4_expert byte-for-byte for all 3 CPU host-store layouts:
  //   0: Raw, 2: TransposedW2, 3: PairedW1TransposedW2.
  l0::Kernel kswiz = mod.kernel("m5_swizzle_expert_gpu");
  kswiz.group_size(64);
  l0::Mem d_stage(ctx, l0::MemKind::Device, EXP_B, 256);
  l0::Mem d_swiz_out(ctx, l0::MemKind::Device, EXP_B, 256);
  l0::CmdList copy_cl = l0::CmdList::immediate_copy(ctx);
  l0::CmdList imm_cl = l0::CmdList::immediate_async(ctx);
  l0::SyncEventPool evs(ctx, {&ctx}, 2);
  std::vector<uint8_t> got_swiz(EXP_B);
  std::vector<uint8_t> tmp_buf(W2Q + W2S);
  for (uint32_t flags : {0u, 2u, 3u}) {
    std::vector<uint8_t> host_exp(pool.begin(), pool.begin() + EXP_B);
    if (flags & 2u) {
      std::memcpy(tmp_buf.data(), host_exp.data() + W1Q + W1S, W2Q + W2S);
      cpu::transpose_w2_mxfp4(tmp_buf.data(), tmp_buf.data() + W2Q,
                              host_exp.data() + W1Q + W1S, host_exp.data() + W1Q + W1S + W2Q, LAT, INTER);
    }
    if (flags & 1u) {
      cpu::pair_w1_mxfp4(host_exp.data(), tmp_buf.data(), LAT, INTER);
    }
    evs.host_reset(0);
    evs.host_reset(1);
    copy_cl.copy(d_stage.ptr(), host_exp.data(), EXP_B, evs.handle(0));
    check(evs.host_wait(0, 5'000'000'000ULL), "async copy_cl_ expert transfer timed out");
    kswiz.arg_ptr(0, d_stage.ptr());
    kswiz.arg_ptr(1, d_swiz_out.ptr());
    kswiz.arg(2, flags);
    imm_cl.launch_ev(kswiz, 2304u, 1, 1, evs.handle(1));
    check(evs.host_wait(1, 5'000'000'000ULL), "m5_swizzle_expert_gpu timed out");
    cl.copy(got_swiz.data(), d_swiz_out.ptr(), EXP_B);
    check(std::memcmp(got_swiz.data(), pool_swiz.data(), EXP_B) == 0,
          "m5_swizzle_expert_gpu mismatch vs cpu::swizzle_vram_mxfp4_expert");
  }
  std::print("PASS test_m5_swizzle_expert_gpu (byte-exact vs CPU across Raw, TransposedW2, PairedW1TransposedW2 over async copy_cl_)\n");

  // Verify m5_unswizzle_expert_gpu (VRAM -> CPU TransposedW2 & PairedW1TransposedW2) byte-for-byte
  // and over async D2H copy_cl_ -> SyncEventPool.
  l0::Kernel kunswiz = mod.kernel("m5_unswizzle_expert_gpu");
  kunswiz.group_size(64);
  for (uint32_t paired_out : {0u, 1u}) {
    std::vector<uint8_t> ref_cpu(pool.begin(), pool.begin() + EXP_B);
    std::memcpy(tmp_buf.data(), ref_cpu.data() + W1Q + W1S, W2Q + W2S);
    cpu::transpose_w2_mxfp4(tmp_buf.data(), tmp_buf.data() + W2Q,
                            ref_cpu.data() + W1Q + W1S, ref_cpu.data() + W1Q + W1S + W2Q, LAT, INTER);
    if (paired_out) cpu::pair_w1_mxfp4(ref_cpu.data(), tmp_buf.data(), LAT, INTER);
    evs.host_reset(0);
    evs.host_reset(1);
    kunswiz.arg_ptr(0, d_pool.ptr());
    kunswiz.arg_ptr(1, d_stage.ptr());
    kunswiz.arg(2, paired_out);
    imm_cl.launch_ev(kunswiz, 2304u, 1, 1, evs.handle(0));
    check(evs.host_wait(0, 5'000'000'000ULL), "m5_unswizzle_expert_gpu timed out");
    copy_cl.copy(got_swiz.data(), d_stage.ptr(), EXP_B, evs.handle(1));
    check(evs.host_wait(1, 5'000'000'000ULL), "async copy_cl_ D2H expert transfer timed out");
    check(std::memcmp(got_swiz.data(), ref_cpu.data(), EXP_B) == 0,
          "m5_unswizzle_expert_gpu mismatch vs CPU TransposedW2 / PairedW1TransposedW2");
  }
  std::print("PASS test_m5_unswizzle_expert_gpu (byte-exact vs CPU TransposedW2 & PairedW1TransposedW2 over async D2H)\n");
}

void test_int4(l0::Context& ctx, bool split) {
  const uint32_t K = 256, N = split ? 256 : 3072;
  constexpr uint32_t M = 16;
  const uint32_t ng = K / 64, nt = N / 16;
  const bool kmajor = (N >= 3072) && ((ng & 3u) == 0u);
  std::mt19937 rng(37);
  std::vector<uint32_t> packed(size_t(nt) * ng * 128, 0);
  std::vector<uint16_t> scales(size_t(nt) * ng * 16, 0);
  std::vector<uint16_t> x(M * K);
  for (auto& v : x) v = common::f32_to_bf16(float(int(rng() % 31) - 15) * 0.25f);
  for (uint32_t t = 0; t < nt; ++t) {
    for (uint32_t g = 0; g < ng; ++g) {
      const size_t tidx = kmajor ? ((size_t(g >> 2) * nt + t) * 4u + (g & 3u)) : (size_t(t) * ng + g);
      uint32_t* blk = packed.data() + tidx * 128;
      uint16_t* sc = scales.data() + tidx * 16;
      for (uint32_t lane = 0; lane < 16; ++lane) {
        sc[lane] = 0x3C00u;  // 1.0 in fp16
        for (uint32_t w8 = 0; w8 < 8; ++w8) blk[w8 * 16 + lane] = rng();
      }
    }
  }
  l0::Module mod(ctx, kernels::path("m5_linear"));
  auto cl = l0::CmdList::immediate(ctx);
  l0::Mem dw(ctx, l0::MemKind::Device, packed.size() * 4), ds(ctx, l0::MemKind::Device, scales.size() * 2);
  l0::Mem dx(ctx, l0::MemKind::Device, M * K * 2);
  l0::Mem dy(ctx, l0::MemKind::Device, M * N * 4);
  cl.copy(dw.ptr(), packed.data(), packed.size() * 4);
  cl.copy(ds.ptr(), scales.data(), scales.size() * 2);
  cl.copy(dx.ptr(), x.data(), M * K * 2);
  auto kernel = mod.kernel("m5_linear");
  kernel.group_size(64);
  kernel.arg_ptr(0, dw.ptr());
  kernel.arg_ptr(1, ds.ptr());
  kernel.arg_ptr(3, dy.ptr());
  kernel.arg(4, K);
  kernel.arg(5, N);
  kernel.arg(7, 1u);
  kernel.arg(8, uint32_t(split));
  kernel.arg(9, 0.0f);
  std::vector<float> ref(M * N), out(M * N);
  for (uint32_t r = 0; r < M; ++r) {
    kernel.arg_ptr(2, dx.as<uint16_t>() + r * K);
    kernel.arg(6, 1u);
    cl.launch(kernel, N / (split ? 16 : 64), 1);
    cl.copy(ref.data() + r * N, dy.ptr(), N * 4);
  }
  kernel.arg_ptr(2, dx.ptr());
  for (uint32_t rows : {2u, 3u, 4u, 5u, 6u, 7u, 8u, 16u}) {
    kernel.arg(6, rows);
    cl.launch(kernel, N / (split ? 16 : 64), (rows + 3) / 4);
    cl.copy(out.data(), dy.ptr(), rows * N * 4);
    check(std::memcmp(out.data(), ref.data(), rows * N * 4) == 0, "INT4 row output differs from M=1");
  }
  std::print("PASS INT4 projections bitwise M=1..8,16 (K={}, N={}, split={})\n", K, N, int(split));
}

void test_shortcut_fused(l0::Context& ctx) {
  // Verify m5_shortcut_gate_down (BF16 gate + INT4 down_proj + fused latent_bf16) and m5_shortcut_up
  // match separate m5_wide_read_norm + m5_gemv_bf16 + m5_linear + m5_rmsnorm_f32_add + m5_wide_write_f32 bitwise.
  constexpr uint32_t R = 4, D = 3072, E = 512, LAT = 768;
  std::mt19937 rng(911);
  std::uniform_real_distribution<float> dist(-0.5f, 0.5f);
  std::vector<uint16_t> streams(R * 3 * D), norm_d(D), norm_l(LAT), w_gate(E * D);
  for (auto& v : streams) v = common::f32_to_bf16(dist(rng));
  for (auto& v : norm_d) v = common::f32_to_bf16(1.0f + 0.2f * dist(rng));
  for (auto& v : norm_l) v = common::f32_to_bf16(1.0f + 0.2f * dist(rng));
  for (auto& v : w_gate) v = common::f32_to_bf16(dist(rng));
  auto make_i4 = [&](uint32_t kdim, uint32_t ndim) {
    const uint32_t nt = ndim / 16, ng = kdim / 64;
    const bool kmajor = (ndim >= 3072) && ((ng & 3u) == 0u);
    std::vector<uint32_t> p(size_t(nt) * ng * 128, 0);
    std::vector<uint16_t> s(size_t(nt) * ng * 16, 0);
    for (uint32_t t = 0; t < nt; ++t)
      for (uint32_t g = 0; g < ng; ++g) {
        const size_t tidx = kmajor ? ((size_t(g >> 2) * nt + t) * 4u + (g & 3u)) : (size_t(t) * ng + g);
        uint32_t* blk = p.data() + tidx * 128;
        uint16_t* sc = s.data() + tidx * 16;
        for (uint32_t l = 0; l < 16; ++l) {
          sc[l] = 0x3800u;  // 0.5 in fp16
          for (uint32_t w8 = 0; w8 < 8; ++w8) blk[w8 * 16 + l] = rng();
        }
      }
    return std::pair{std::move(p), std::move(s)};
  };
  auto [w_down, s_down] = make_i4(D, LAT);
  auto [w_up, s_up] = make_i4(LAT, D);
  float read_l[3] = {0.1f, -0.2f, 0.3f}, write_l[3] = {0.2f, 0.0f, -0.1f}, ret_l[3] = {1.0f, 0.5f, -0.5f};
  std::vector<float> gpu_y(R * LAT), cpu_y(R * LAT), sh_out(R * D);
  for (auto& v : gpu_y) v = dist(rng);
  for (auto& v : cpu_y) v = dist(rng);
  for (auto& v : sh_out) v = dist(rng);

  l0::Module mod_w(ctx, kernels::path("m5_wide_res"));
  l0::Module mod_lin(ctx, kernels::path("m5_linear"));
  auto cl = l0::CmdList::immediate(ctx);
  l0::Mem d_st(ctx, l0::MemKind::Device, streams.size() * 2), d_st_ref(ctx, l0::MemKind::Device, streams.size() * 2);
  l0::Mem d_rd(ctx, l0::MemKind::Device, 12), d_wr(ctx, l0::MemKind::Device, 12), d_rt(ctx, l0::MemKind::Device, 12);
  l0::Mem d_nd(ctx, l0::MemKind::Device, D * 2), d_nl(ctx, l0::MemKind::Device, LAT * 2);
  l0::Mem d_wg(ctx, l0::MemKind::Device, w_gate.size() * 2), d_wd(ctx, l0::MemKind::Device, w_down.size() * 4);
  l0::Mem d_sd(ctx, l0::MemKind::Device, s_down.size() * 2);
  l0::Mem d_wu(ctx, l0::MemKind::Device, w_up.size() * 4), d_su(ctx, l0::MemKind::Device, s_up.size() * 2);
  l0::Mem d_h(ctx, l0::MemKind::Device, R * D * 2), d_hn(ctx, l0::MemKind::Device, R * LAT * 2);
  l0::Mem d_log(ctx, l0::MemKind::Device, R * E * 4), d_log_ref(ctx, l0::MemKind::Device, R * E * 4);
  l0::Mem d_lat(ctx, l0::MemKind::Device, R * LAT * 4), d_lat_ref(ctx, l0::MemKind::Device, R * LAT * 4);
  l0::Mem d_lat16(ctx, l0::MemKind::Device, R * LAT * 2), d_lat16_ref(ctx, l0::MemKind::Device, R * LAT * 2);
  l0::Mem d_up_ref(ctx, l0::MemKind::Device, R * D * 4);
  l0::Mem d_gy(ctx, l0::MemKind::Device, gpu_y.size() * 4), d_cy(ctx, l0::MemKind::Device, cpu_y.size() * 4);
  l0::Mem d_sh(ctx, l0::MemKind::Device, sh_out.size() * 4);
  cl.copy(d_st.ptr(), streams.data(), streams.size() * 2);
  cl.copy(d_st_ref.ptr(), streams.data(), streams.size() * 2);
  cl.copy(d_rd.ptr(), read_l, 12);
  cl.copy(d_wr.ptr(), write_l, 12);
  cl.copy(d_rt.ptr(), ret_l, 12);
  cl.copy(d_nd.ptr(), norm_d.data(), D * 2);
  cl.copy(d_nl.ptr(), norm_l.data(), LAT * 2);
  cl.copy(d_wg.ptr(), w_gate.data(), w_gate.size() * 2);
  cl.copy(d_wd.ptr(), w_down.data(), w_down.size() * 4);
  cl.copy(d_sd.ptr(), s_down.data(), s_down.size() * 2);
  cl.copy(d_wu.ptr(), w_up.data(), w_up.size() * 4);
  cl.copy(d_su.ptr(), s_up.data(), s_up.size() * 2);
  cl.copy(d_gy.ptr(), gpu_y.data(), gpu_y.size() * 4);
  cl.copy(d_cy.ptr(), cpu_y.data(), cpu_y.size() * 4);
  cl.copy(d_sh.ptr(), sh_out.data(), sh_out.size() * 4);

  // Reference path: m5_wide_read_norm -> m5_gemv_bf16 + m5_linear(split=1) + m5_f32_to_bf16
  auto krn = mod_w.kernel("m5_wide_read_norm");
  krn.group_size(256);
  krn.arg_ptr(0, d_st.ptr()); krn.arg_ptr(1, d_rd.ptr()); krn.arg_ptr(2, d_nd.ptr());
  krn.arg_ptr(3, d_h.ptr()); krn.arg(4, D); krn.arg(5, 1e-5f);
  cl.launch(krn, 1, R);

  auto kg = mod_lin.kernel("m5_gemv_bf16");
  kg.group_size(64);
  kg.arg_ptr(0, d_wg.ptr()); kg.arg_ptr(1, d_h.ptr()); kg.arg_ptr(2, d_log_ref.ptr());
  kg.arg(3, D); kg.arg(4, E);
  cl.launch(kg, E / 4, R);

  auto kl = mod_lin.kernel("m5_linear");
  kl.group_size(64);
  kl.arg_ptr(0, d_wd.ptr()); kl.arg_ptr(1, d_sd.ptr()); kl.arg_ptr(2, d_h.ptr()); kl.arg_ptr(3, d_lat_ref.ptr());
  kl.arg(4, D); kl.arg(5, LAT); kl.arg(6, R); kl.arg(7, 1u); kl.arg(8, 1u); kl.arg(9, 0.0f);
  cl.launch(kl, LAT / 16, (R + 3) / 4);

  auto kf = mod_w.kernel("m5_f32_to_bf16");
  kf.group_size(256);
  kf.arg_ptr(0, d_lat_ref.ptr()); kf.arg_ptr(1, d_lat16_ref.ptr()); kf.arg(2, R * LAT);
  cl.launch(kf, (R * LAT + 255) / 256);

  // Zero-SLM fused m5_gate_down (WG=64, 176 WGs reading d_h from L1/L2)
  auto kgd = mod_w.kernel("m5_gate_down");
  kgd.group_size(64);
  kgd.arg_ptr(0, d_h.ptr()); kgd.arg_ptr(1, d_wg.ptr()); kgd.arg_ptr(2, d_rd.ptr());
  kgd.arg_ptr(3, d_wd.ptr()); kgd.arg_ptr(4, d_sd.ptr()); kgd.arg_ptr(5, d_log.ptr());
  kgd.arg_ptr(6, d_lat.ptr()); kgd.arg_ptr(7, d_lat16.ptr()); kgd.arg(8, R);
  kgd.arg(9, 16u); kgd.arg(10, 4u);
  cl.launch(kgd, 128 + 48, (R + 3) / 4);

  std::vector<float> ref_log(R * E), out_log(R * E), ref_lat(R * LAT), out_lat(R * LAT);
  std::vector<uint16_t> ref_lat16(R * LAT), out_lat16(R * LAT);
  cl.copy(ref_log.data(), d_log_ref.ptr(), R * E * 4);
  cl.copy(out_log.data(), d_log.ptr(), R * E * 4);
  cl.copy(ref_lat.data(), d_lat_ref.ptr(), R * LAT * 4);
  cl.copy(out_lat.data(), d_lat.ptr(), R * LAT * 4);
  cl.copy(ref_lat16.data(), d_lat16_ref.ptr(), R * LAT * 2);
  cl.copy(out_lat16.data(), d_lat16.ptr(), R * LAT * 2);
  check(std::memcmp(out_log.data(), ref_log.data(), R * E * 4) == 0, "m5_shortcut_gate_down logits mismatch vs ref");
  check(std::memcmp(out_lat.data(), ref_lat.data(), R * LAT * 4) == 0, "m5_shortcut_gate_down latent mismatch vs ref");
  check(std::memcmp(out_lat16.data(), ref_lat16.data(), R * LAT * 2) == 0, "m5_shortcut_gate_down latent_bf16 mismatch");

  // Reference up path: m5_rmsnorm_f32_add -> m5_linear(split=1) -> m5_wide_write_f32
  auto kna = mod_w.kernel("m5_rmsnorm_f32_add");
  kna.group_size(256);
  kna.arg_ptr(0, d_gy.ptr()); kna.arg_ptr(1, d_cy.ptr()); kna.arg(2, 1u);
  kna.arg_ptr(3, d_nl.ptr()); kna.arg_ptr(4, d_hn.ptr()); kna.arg(5, LAT); kna.arg(6, 1e-5f);
  cl.launch(kna, 1, R);

  kl.arg_ptr(0, d_wu.ptr()); kl.arg_ptr(1, d_su.ptr()); kl.arg_ptr(2, d_hn.ptr()); kl.arg_ptr(3, d_up_ref.ptr());
  kl.arg(4, LAT); kl.arg(5, D); kl.arg(6, R); kl.arg(7, 1u); kl.arg(8, 1u); kl.arg(9, 0.0f);
  cl.launch(kl, D / 16, (R + 3) / 4);

  auto kw = mod_w.kernel("m5_wide_write_f32");
  kw.group_size(256);
  kw.arg_ptr(0, d_st_ref.ptr()); kw.arg_ptr(1, d_up_ref.ptr()); kw.arg_ptr(2, d_sh.ptr());
  kw.arg(3, 1u); kw.arg_ptr(4, d_wr.ptr()); kw.arg_ptr(5, d_rt.ptr()); kw.arg(6, D); kw.arg(7, 0.5f);
  cl.launch(kw, D / 256, R);

  // Zero-SLM m5_up_wide_write (WG=64, 192 WGs reading d_hn from L1/L2)
  auto kup = mod_w.kernel("m5_up_wide_write");
  kup.group_size(64);
  kup.arg_ptr(0, d_st.ptr()); kup.arg_ptr(1, d_hn.ptr()); kup.arg_ptr(2, d_wu.ptr());
  kup.arg_ptr(3, d_su.ptr()); kup.arg_ptr(4, d_sh.ptr()); kup.arg_ptr(5, d_wr.ptr());
  kup.arg_ptr(6, d_rt.ptr()); kup.arg(7, 0.5f); kup.arg(8, R); kup.arg(9, 4u);
  cl.launch(kup, D / 16, (R + 3) / 4);

  std::vector<uint16_t> ref_st(R * 3 * D), out_st(R * 3 * D);
  cl.copy(ref_st.data(), d_st_ref.ptr(), ref_st.size() * 2);
  cl.copy(out_st.data(), d_st.ptr(), out_st.size() * 2);
  check(std::memcmp(out_st.data(), ref_st.data(), out_st.size() * 2) == 0, "m5_up_wide_write streams mismatch vs ref");
  std::print("PASS test_shortcut_fused (gate+down+bf16 and up_wide_write bitwise vs separate reference, R={})\n", R);
}

void test_df_candidate_select2_values(l0::Context& ctx) {
  constexpr uint32_t N = 262144, C = 64, CHUNKS = N / 4096, R = 4;
  std::mt19937 rng(777);
  std::uniform_real_distribution<float> dist(-10.0f, 25.0f);
  std::vector<float> logits(size_t(R) * N);
  // Row 0: random realistic logits
  for (uint32_t i = 0; i < N; ++i) logits[i] = dist(rng);
  // Row 1: heavy value ties (quantized to 0.5 steps) to stress tie-breaking by lower token id
  for (uint32_t i = 0; i < N; ++i) logits[size_t(1) * N + i] = std::floor(dist(rng) * 2.0f) * 0.5f;
  // Row 2: all-equal logits (triggers S > SCAP exact fallback)
  std::fill(logits.begin() + size_t(2) * N, logits.begin() + size_t(3) * N, 3.25f);
  // Row 3: sparse valid entries (< C live, rest NaN; triggers T == 0 fallback)
  const float qnan = std::numeric_limits<float>::quiet_NaN();
  std::fill(logits.begin() + size_t(3) * N, logits.begin() + size_t(4) * N, qnan);
  for (uint32_t i = 0; i < 19; ++i) logits[size_t(3) * N + i * 10007u] = float(i) - 5.0f;

  l0::Module mod(ctx, kernels::path("m5_candidate_262144_K64"));
  auto k_s1 = mod.kernel("df_candidate_select1");
  auto k_ref = mod.kernel("df_candidate_values");
  auto k_fast = mod.kernel("df_candidate_select2_values");
  k_s1.group_size(256);
  k_ref.group_size(256);
  k_fast.group_size(256);

  auto cl = l0::CmdList::immediate(ctx);
  l0::Mem d_log(ctx, l0::MemKind::Device, logits.size() * 4);
  l0::Mem d_part(ctx, l0::MemKind::Device, size_t(R) * CHUNKS * C * 2 * 4);
  l0::Mem d_ids_ref(ctx, l0::MemKind::Device, size_t(R) * C * 4);
  l0::Mem d_vals_ref(ctx, l0::MemKind::Device, size_t(R) * C * 4);
  l0::Mem d_ids_fast(ctx, l0::MemKind::Device, size_t(R) * C * 4);
  l0::Mem d_vals_fast(ctx, l0::MemKind::Device, size_t(R) * C * 4);
  cl.copy(d_log.ptr(), logits.data(), logits.size() * 4);
  // Pre-fill d_part with +INF so chunks with <C valid entries in Row 3 have fi >= USED (no stale VRAM garbage).
  cl.fill(d_part.ptr(), 0x7F800000u, size_t(R) * CHUNKS * C * 2 * 4);

  k_s1.arg_ptr(0, d_log.ptr());
  k_s1.arg_ptr(1, d_part.ptr());
  cl.launch(k_s1, CHUNKS, R);

  k_ref.arg_ptr(0, d_part.ptr());
  k_ref.arg_ptr(1, d_ids_ref.ptr());
  k_ref.arg_ptr(2, d_vals_ref.ptr());
  cl.launch(k_ref, R, 1);

  k_fast.arg_ptr(0, d_part.ptr());
  k_fast.arg_ptr(1, d_ids_fast.ptr());
  k_fast.arg_ptr(2, d_vals_fast.ptr());
  cl.launch(k_fast, R, 1);

  std::vector<uint32_t> ref_ids(R * C), fast_ids(R * C);
  std::vector<float> ref_vals(R * C), fast_vals(R * C);
  cl.copy(ref_ids.data(), d_ids_ref.ptr(), ref_ids.size() * 4);
  cl.copy(ref_vals.data(), d_vals_ref.ptr(), ref_vals.size() * 4);
  cl.copy(fast_ids.data(), d_ids_fast.ptr(), fast_ids.size() * 4);
  cl.copy(fast_vals.data(), d_vals_fast.ptr(), fast_vals.size() * 4);

  check(std::memcmp(ref_ids.data(), fast_ids.data(), ref_ids.size() * 4) == 0,
        "df_candidate_select2_values ids mismatch vs df_candidate_values");
  check(std::memcmp(ref_vals.data(), fast_vals.data(), ref_vals.size() * 4) == 0,
        "df_candidate_select2_values vals mismatch vs df_candidate_values");
  std::print("PASS test_df_candidate_select2_values (bitwise match across random, ties, all-equal, and <C NaN rows)\n");
}

}  // namespace

int main() {
  l0::Context ctx(0);
  std::print("Testing Mistral 5 GPU kernels on {}\n", ctx.name());
  test_int8(ctx, false);
  test_int8(ctx, true);
  test_gdp_gpu(ctx);
  test_route(ctx);
  test_mxfp4_gpu(ctx);
  test_int4(ctx, false);
  test_int4(ctx, true);
  test_shortcut_fused(ctx);
  test_df_candidate_select2_values(ctx);
  return 0;
}
