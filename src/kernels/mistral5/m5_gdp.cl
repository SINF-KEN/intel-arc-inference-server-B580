// m5_gdp.cl - Mistral 5 Gated DeltaProduct (GDP) linear-attention kernels:
//   1) m5_gdp_conv1d: width-4 causal depthwise conv1d + SiLU over [q | k | v]
//      (16,896 channels for Nano: 3072 q + 9216 k + 4608 v).
//   2) m5_gdp_step: 3-step Householder Gated DeltaProduct recurrence per head
//      (H=24, d_k=128, d_v=64, M=3) + fused gate-before-norm RMSNormGated
//      (`norm_before_gate=False`, `activation="silu"`).
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "bf16.h"

#define GDP_H 24
#define GDP_DK 128
#define GDP_DV 64
#define GDP_MH 3
#define GDP_Q_DIM (GDP_H * GDP_DK)                /* 3072 */
#define GDP_K_DIM (GDP_H * GDP_MH * GDP_DK)       /* 9216 */
#define GDP_V_DIM (GDP_H * GDP_MH * GDP_DV)       /* 4608 */
#define GDP_CONV_DIM (GDP_Q_DIM + GDP_K_DIM + GDP_V_DIM)  /* 16896 */

inline float silu_f32(float x) {
  return x / (1.0f + exp(-x));
}

// Width-4 causal depthwise conv1d + SiLU on mixed_qkv = [q_raw | k_raw | v_raw].
// conv_state layout: [3][CONV_DIM] bf16 (oldest s0 at [0], s1 at [1], s2 at [2]).
// conv_w layout: [CONV_DIM][4] bf16.
// qkvg_in: [CONV_DIM + GDP_OUT_DIM] fp32 (first CONV_DIM channels convolved; gate untouched).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_gdp_conv1d(__global const float* restrict qkvg_in,
                            __global const ushort* restrict conv_w,
                            __global ushort* restrict conv_state,
                            __global ushort* restrict qkv_out,
                            uint conv_dim, uint rows, uint save, uint src_slot, uint n_slots) {
  const uint c = get_global_id(0);
  if (c >= conv_dim) return;

  __global ushort* st0 = conv_state + (size_t)src_slot * 3 * conv_dim;
  ushort s0_u = st0[c];
  ushort s1_u = st0[conv_dim + c];
  ushort s2_u = st0[2 * conv_dim + c];

  const float w0 = bf16f(conv_w[c * 4 + 0]);
  const float w1 = bf16f(conv_w[c * 4 + 1]);
  const float w2 = bf16f(conv_w[c * 4 + 2]);
  const float w3 = bf16f(conv_w[c * 4 + 3]);

  for (uint r = 0; r < rows; ++r) {
    const ushort xv_u = rne_bf16(qkvg_in[c]);
    float acc = 0.0f;
    acc += bf16f(s0_u) * w0;
    acc += bf16f(s1_u) * w1;
    acc += bf16f(s2_u) * w2;
    acc += bf16f(xv_u) * w3;

    s0_u = s1_u;
    s1_u = s2_u;
    s2_u = xv_u;

    qkv_out[c] = rne_bf16(silu_f32(acc));
    if (save) {
      const uint dst_slot = (src_slot + r + 1) % n_slots;
      __global ushort* dst = conv_state + (size_t)dst_slot * 3 * conv_dim;
      dst[c] = s0_u;
      dst[conv_dim + c] = s1_u;
      dst[2 * conv_dim + c] = s2_u;
    }
    qkvg_in += GDP_CONV_DIM + GDP_H * GDP_DV;
    qkv_out += conv_dim;
  }
  if (!save) {
    st0[c] = s0_u;
    st0[conv_dim + c] = s1_u;
    st0[2 * conv_dim + c] = s2_u;
  }
}

// One Gated DeltaProduct step (num_householder = 3) + fused gate-before-norm o_norm.
// Grid: (24, 1, 1) — one work-group per head h in 0..23.
// WG: (256, 1, 1) — 16 subgroups x 16 lanes.
// Thread (sgid, lane) owns:
//   k-rows: 8*sgid .. 8*sgid+7  (8 rows)
//   v-cols: lane, lane+16, lane+32, lane+48  (4 cols)
// Total state in registers per thread: 8 x 4 = 32 floats.
// State global layout: [H=24][DK=128][DV=64] fp32 (contiguous along DV for coalesced reads!).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_gdp_step(__global const ushort* restrict qkv,
                          __global const float* restrict qkvg_in,
                          __global const float* restrict decay_beta,
                          __global const float* restrict A_log,
                          __global const float* restrict dt_bias,
                          __global const ushort* restrict o_norm_w,
                          __global float* restrict state,
                          __global ushort* restrict out,
                          float eps, uint rows, uint save, uint src_slot, uint n_slots) {
  const uint h = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;   // 0..15 (k band)
  const uint lane = lid & 15;   // 0..15 (v lane)

  __local float sm_k[GDP_DK];
  __local float sm_v[GDP_DV];
  __local float sm_red[16][GDP_DV];
  __local float sm_norm[16];

  const size_t slot_elems = (size_t)GDP_H * GDP_DK * GDP_DV;
  // Load 8 x 4 state tile for head h from src_slot: state[src_slot][h][k][v]
  __global float* restrict sh_base = state + (size_t)h * GDP_DK * GDP_DV;
  __global float* restrict sh = sh_base + (size_t)src_slot * slot_elems;
  float S[8][4];
#pragma unroll
  for (uint kk = 0; kk < 8; ++kk) {
    const uint k = sgid * 8 + kk;
    __global const float* row = sh + k * GDP_DV;
    S[kk][0] = row[lane];
    S[kk][1] = row[lane + 16];
    S[kk][2] = row[lane + 32];
    S[kk][3] = row[lane + 48];
  }

  for (uint r = 0; r < rows; ++r) {
    // Compute log-decay g = -exp(A_log[h]) * softplus(decay[h] + dt_bias[h])
    const float x_dec = bf16f(rne_bf16(decay_beta[h])) + dt_bias[h];
    const float sp = (x_dec <= 20.0f) ? log(1.0f + exp(x_dec)) : x_dec;
    const float g = -exp(A_log[h]) * sp;
    const float alpha = exp(g);

    // Decay state once before the 3 Householder steps (steps 1 and 2 have log-decay = 0)
  #pragma unroll
    for (uint kk = 0; kk < 8; ++kk) {
      S[kk][0] *= alpha;
      S[kk][1] *= alpha;
      S[kk][2] *= alpha;
      S[kk][3] *= alpha;
    }

    // 3 sequential Householder delta-rule updates: m = 0, 1, 2
    const uint k_base_h = GDP_Q_DIM + h * GDP_MH * GDP_DK;
    const uint v_base_h = GDP_Q_DIM + GDP_K_DIM + h * GDP_MH * GDP_DV;
    const uint beta_base_h = GDP_H + h * GDP_MH;

    for (uint m = 0; m < GDP_MH; ++m) {
      // Load k[h, m, 0..127] and L2-normalize (eps=1e-6)
      float kv_val = 0.0f;
      if (lid < GDP_DK) {
        kv_val = bf16f(qkv[k_base_h + m * GDP_DK + lid]);
        sm_k[lid] = kv_val;
      }
      if (lid < GDP_DV) {
        sm_v[lid] = bf16f(qkv[v_base_h + m * GDP_DV + lid]);
      }
      float k_ss = (lid < GDP_DK) ? (kv_val * kv_val) : 0.0f;
      k_ss = sub_group_reduce_add(k_ss);
      if (lane == 0) sm_norm[sgid] = k_ss;
      barrier(CLK_LOCAL_MEM_FENCE);
      const float inv_kn = rsqrt(sub_group_reduce_add(sm_norm[lane]) + 1e-6f);

      float kf[8];
  #pragma unroll
      for (uint kk = 0; kk < 8; ++kk) kf[kk] = sm_k[sgid * 8 + kk] * inv_kn;

      // kv[v] = sum_k S[k][v] * kf[k]
      float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
  #pragma unroll
      for (uint kk = 0; kk < 8; ++kk) {
        const float k_val = kf[kk];
        acc0 = fma(S[kk][0], k_val, acc0);
        acc1 = fma(S[kk][1], k_val, acc1);
        acc2 = fma(S[kk][2], k_val, acc2);
        acc3 = fma(S[kk][3], k_val, acc3);
      }
      sm_red[sgid][lane] = acc0;
      sm_red[sgid][lane + 16] = acc1;
      sm_red[sgid][lane + 32] = acc2;
      sm_red[sgid][lane + 48] = acc3;
      barrier(CLK_LOCAL_MEM_FENCE);

      // Exact pairwise reduction across the 16 k-bands in registers (1 barrier instead of 4).
      // Subgroup `sgid` owns 4 disjoint v-columns [4*sgid .. 4*sgid+3]; lane l loads band l.
      {
        const uint v0 = sgid * 4;
  #pragma unroll
        for (uint c = 0; c < 4; ++c) {
          float rv = sm_red[lane][v0 + c];
          rv += intel_sub_group_shuffle_xor(rv, 8);
          rv += intel_sub_group_shuffle_xor(rv, 4);
          rv += intel_sub_group_shuffle_xor(rv, 2);
          rv += intel_sub_group_shuffle_xor(rv, 1);
          if (lane == 0) sm_red[0][v0 + c] = rv;
        }
      }
      barrier(CLK_LOCAL_MEM_FENCE);

      // beta = sigmoid(beta_logit) in FP32
      const float beta_logit = bf16f(rne_bf16(decay_beta[beta_base_h + m]));
      const float beta = 1.0f / (1.0f + exp(-beta_logit));

      const float d0 = beta * (sm_v[lane] - sm_red[0][lane]);
      const float d1 = beta * (sm_v[lane + 16] - sm_red[0][lane + 16]);
      const float d2 = beta * (sm_v[lane + 32] - sm_red[0][lane + 32]);
      const float d3 = beta * (sm_v[lane + 48] - sm_red[0][lane + 48]);

  #pragma unroll
      for (uint kk = 0; kk < 8; ++kk) {
        const float k_val = kf[kk];
        S[kk][0] = fma(k_val, d0, S[kk][0]);
        S[kk][1] = fma(k_val, d1, S[kk][1]);
        S[kk][2] = fma(k_val, d2, S[kk][2]);
        S[kk][3] = fma(k_val, d3, S[kk][3]);
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }

    // Store updated FP32 state back to global memory
    if (save || r + 1 == rows) {
      const uint dst_slot = save ? ((src_slot + r + 1) % n_slots) : src_slot;
      __global float* restrict dst_sh = sh_base + (size_t)dst_slot * slot_elems;
  #pragma unroll
      for (uint kk = 0; kk < 8; ++kk) {
        const uint k = sgid * 8 + kk;
        __global float* row = dst_sh + k * GDP_DV;
        row[lane] = S[kk][0];
        row[lane + 16] = S[kk][1];
        row[lane + 32] = S[kk][2];
        row[lane + 48] = S[kk][3];
      }
    }

    // Load q[h, 0..127], L2-normalize (eps=1e-6), scale by 1/sqrt(128)
    float qv_val = 0.0f;
    if (lid < GDP_DK) {
      qv_val = bf16f(qkv[h * GDP_DK + lid]);
      sm_k[lid] = qv_val;
    }
    float q_ss = (lid < GDP_DK) ? (qv_val * qv_val) : 0.0f;
    q_ss = sub_group_reduce_add(q_ss);
    if (lane == 0) sm_norm[sgid] = q_ss;
    barrier(CLK_LOCAL_MEM_FENCE);
    const float inv_qn = rsqrt(sub_group_reduce_add(sm_norm[lane]) + 1e-6f) * 0.08838834764831845f;

    // o[v] = sum_k S[k][v] * q_scaled[k]
    float o0 = 0.0f, o1 = 0.0f, o2 = 0.0f, o3 = 0.0f;
  #pragma unroll
    for (uint kk = 0; kk < 8; ++kk) {
      const float q_val = sm_k[sgid * 8 + kk] * inv_qn;
      o0 = fma(S[kk][0], q_val, o0);
      o1 = fma(S[kk][1], q_val, o1);
      o2 = fma(S[kk][2], q_val, o2);
      o3 = fma(S[kk][3], q_val, o3);
    }
    sm_red[sgid][lane] = o0;
    sm_red[sgid][lane + 16] = o1;
    sm_red[sgid][lane + 32] = o2;
    sm_red[sgid][lane + 48] = o3;
    barrier(CLK_LOCAL_MEM_FENCE);

    {
      const uint v0 = sgid * 4;
  #pragma unroll
      for (uint c = 0; c < 4; ++c) {
        float rv = sm_red[lane][v0 + c];
        rv += intel_sub_group_shuffle_xor(rv, 8);
        rv += intel_sub_group_shuffle_xor(rv, 4);
        rv += intel_sub_group_shuffle_xor(rv, 2);
        rv += intel_sub_group_shuffle_xor(rv, 1);
        if (lane == 0) sm_red[0][v0 + c] = rv;
      }
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    // Fused RMSNormGated with norm_before_gate=False, activation="silu":
    //   y[v] = o[v] * silu(gate[h*64 + v])
    //   out[h*64 + v] = bf16(y[v] * rsqrt(mean(y^2) + eps) * o_norm_w[h*64 + v])
    if (lid < GDP_DV) {
      const uint g_off = h * GDP_DV + lid;
      const float o_val = sm_red[0][lid];
      const float gate_val = bf16f(rne_bf16(qkvg_in[GDP_CONV_DIM + g_off]));
      const float y = o_val * silu_f32(gate_val);
      sm_v[lid] = y;
      float y_ss = sub_group_reduce_add(y * y);
      if (lane == 0) sm_norm[sgid] = y_ss;
    }
    barrier(CLK_LOCAL_MEM_FENCE);

    if (lid < GDP_DV) {
      const float tot_ss = sm_norm[0] + sm_norm[1] + sm_norm[2] + sm_norm[3];
      const float inv_rms = rsqrt(tot_ss * (1.0f / 64.0f) + eps);
      const uint g_off = h * GDP_DV + lid;
      out[g_off] = rne_bf16(sm_v[lid] * inv_rms * bf16f(o_norm_w[g_off]));
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    qkv += GDP_CONV_DIM;
    qkvg_in += GDP_CONV_DIM + GDP_H * GDP_DV;
    decay_beta += GDP_H * (GDP_MH + 1);
    out += GDP_H * GDP_DV;
  }
}
