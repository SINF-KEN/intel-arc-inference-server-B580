// m5_moe.cl - Mistral 5 Latent MoE kernels on GPU:
//   - m5_route: FP32 sigmoid + score/logit bias top-10 router (512 experts, ties to lower id)
//   - m5_mxfp4_expert_w1: coalesced subgroup-16 native OCP MXFP4 (E2M1 + UE8M0) 768 -> 4096
//     + clamped_relu2(16.0) for all VRAM-resident routed experts
//   - m5_mxfp4_expert_w2: coalesced subgroup-16 native OCP MXFP4 4096 -> 768 weighted
//     combine with uniform subgroup sparsity skipping on clamped_relu2 zeros
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "bf16.h"

#define M5_EXPERTS 512
#define M5_TOPK 10
#define M5_LATENT 768
#define M5_INTER 4096
#define M5_W1_Q_BYTES (M5_INTER * (M5_LATENT / 2))     /* 1,572,864 */
#define M5_W1_S_BYTES (M5_INTER * (M5_LATENT / 32))    /* 98,304 */
#define M5_W2_Q_BYTES (M5_LATENT * (M5_INTER / 2))     /* 1,572,864 */
#define M5_W2_S_BYTES (M5_LATENT * (M5_INTER / 32))    /* 98,304 */
#define M5_EXP_BYTES (M5_W1_Q_BYTES + M5_W1_S_BYTES + M5_W2_Q_BYTES + M5_W2_S_BYTES)  /* 3,342,336 */

__constant float kE2m1Lut[16] = {
    0.0f,  0.5f,  1.0f,  1.5f,  2.0f,  3.0f,  4.0f,  6.0f,
   -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f
};

inline float ue8m0_f32(uchar s) {
  return as_float(((uint)s) << 23);
}

// Top-10 sigmoid + bias router (512 experts, 1 WG of 256 threads = 2 experts/thread).
// score_space != 0: key = sigmoid(logit) + bias  (Mistral 5 Nano params.json: "score")
// score_space == 0: key = logit + bias
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_route(__global const float* restrict logits,
                       __global const float* restrict bias,
                       __global uint* restrict topk_ids,
                       __global float* restrict topk_w,
                       float routed_scale,
                       uint score_space) {
  logits += get_group_id(1) * M5_EXPERTS;
  topk_ids += get_group_id(1) * M5_TOPK;
  topk_w += get_group_id(1) * M5_TOPK;
  const uint lid = get_local_id(0);
  __local float sm_key[M5_EXPERTS];
  __local float sm_sig[M5_EXPERTS];
  __local uint sm_ids[M5_TOPK];
  __local float sm_w[M5_TOPK];

  for (uint e = lid; e < M5_EXPERTS; e += 256) {
    const float l = logits[e];
    const float s = 1.0f / (1.0f + exp(-l));
    sm_sig[e] = s;
    sm_key[e] = (score_space ? s : l) + bias[e];
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid < 16) {
    const uint lane = lid;
    uint taken_mask = 0u;
    float w_sum = 0.0f;

    for (uint k = 0; k < M5_TOPK; ++k) {
      float best_v = -INFINITY;
      uint best_e = M5_EXPERTS;
      for (uint j = 0; j < 32; ++j) {
        if ((taken_mask >> j) & 1u) continue;
        const uint e = j * 16 + lane;
        const float v = sm_key[e];
        if (v > best_v || (v == best_v && e < best_e)) {
          best_v = v;
          best_e = e;
        }
      }
      for (uint st = 8; st > 0; st >>= 1) {
        const float ov = intel_sub_group_shuffle_xor(best_v, st);
        const uint oe = intel_sub_group_shuffle_xor(best_e, st);
        if (ov > best_v || (ov == best_v && oe < best_e)) {
          best_v = ov;
          best_e = oe;
        }
      }
      if ((best_e & 15u) == lane) {
        taken_mask |= (1u << (best_e >> 4));
      }
      if (lane == 0) {
        sm_ids[k] = best_e;
        const float s = sm_sig[best_e];
        sm_w[k] = s;
        w_sum += s;
      }
    }

    if (lane == 0) {
      const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
      for (uint k = 0; k < M5_TOPK; ++k) {
        topk_ids[k] = sm_ids[k];
        topk_w[k] = sm_w[k] * inv;
      }
    }
  }
}

// Coalesced GPU MXFP4 W1 + clamped_relu2(16.0): [768] -> [4096] for VRAM-resident experts.
// Swizzled VRAM layout:
//   w1_q: [256 n_tiles][24 k_blocks][16 k_bytes][16 lanes]
//   w1_s: [256 n_tiles][24 k_blocks][16 lanes]
// Grid: (4096 / 64 = 64, 10, 1), WG: (64, 1, 1) — 4 subgroups x 16 lanes = 64 output rows.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_mxfp4_expert_w1(__global const ushort* restrict x_lat,
                                 __global const uint* restrict topk_ids,
                                 __global const int* restrict slot_map,
                                 __global const uchar* restrict vram_pool,
                                 __global ushort* restrict h_buf,
                                 float clamp_scale) {
  x_lat += get_group_id(2) * M5_LATENT;
  topk_ids += get_group_id(2) * M5_TOPK;
  h_buf += get_group_id(2) * M5_TOPK * M5_INTER;
  const uint slot = get_group_id(1);
  const uint exp_id = topk_ids[slot];
  const int vslot = slot_map[exp_id];
  if (vslot < 0) return;

  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  const uint nt = get_group_id(0) * 4 + sgid;
  const uint n = nt * 16 + lane;

  __local float sm_x[M5_LATENT];
  for (uint i = lid; i < M5_LATENT; i += 64) sm_x[i] = bf16f(x_lat[i]);
  barrier(CLK_LOCAL_MEM_FENCE);

  __global const uchar* base = vram_pool + (size_t)vslot * M5_EXP_BYTES;
  __global const uchar* q_tile = base + (size_t)nt * 24 * 256;
  __global const uchar* s_tile = base + M5_W1_Q_BYTES + (size_t)nt * 24 * 16;

  const float lut_val = kE2m1Lut[lane];
  float sum = 0.0f;
  for (uint b = 0; b < 24; ++b) {
    const uchar16 q = intel_sub_group_block_read_uc16(q_tile + (size_t)b * 256);
    const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
    const float xe = sm_x[b * 32 + 2 * lane];
    const float xo = sm_x[b * 32 + 2 * lane + 1];

    float blk = 0.0f;
#define M5_W1_STEP(BY, J)                                                                           \
  blk = fma(intel_sub_group_shuffle(lut_val, (BY) & 0x0Fu), sub_group_broadcast(xe, J), blk);       \
  blk = fma(intel_sub_group_shuffle(lut_val, (BY) >> 4), sub_group_broadcast(xo, J), blk)
    M5_W1_STEP(q.s0, 0);
    M5_W1_STEP(q.s1, 1);
    M5_W1_STEP(q.s2, 2);
    M5_W1_STEP(q.s3, 3);
    M5_W1_STEP(q.s4, 4);
    M5_W1_STEP(q.s5, 5);
    M5_W1_STEP(q.s6, 6);
    M5_W1_STEP(q.s7, 7);
    M5_W1_STEP(q.s8, 8);
    M5_W1_STEP(q.s9, 9);
    M5_W1_STEP(q.sa, 10);
    M5_W1_STEP(q.sb, 11);
    M5_W1_STEP(q.sc, 12);
    M5_W1_STEP(q.sd, 13);
    M5_W1_STEP(q.se, 14);
    M5_W1_STEP(q.sf, 15);
#undef M5_W1_STEP
    sum = fma(blk, sc, sum);
  }

  ushort out_h = (ushort)0;
  if (sum > 0.0f) {
    const float c = bf16f(rne_bf16(clamp_scale * tanh(sum / clamp_scale)));
    if (c > 0.0f) out_h = rne_bf16(c * c);
  }
  h_buf[(size_t)slot * M5_INTER + n] = out_h;
}

// Coalesced GPU MXFP4 W2 + uniform subgroup sparsity skip + weighted combine: [4096] -> [768] fp32.
// Swizzled VRAM layout:
//   w2_q: [48 n_tiles][128 k_blocks][16 k_bytes][16 lanes]
//   w2_s: [48 n_tiles][128 k_blocks][16 lanes]
// Grid: (768 / 16 = 48, 1, 1), WG: (64, 1, 1) — 4 subgroups split K=4096 (32 blocks each).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_mxfp4_expert_w2(__global const ushort* restrict h_buf,
                                 __global const uint* restrict topk_ids,
                                 __global const float* restrict topk_w,
                                 __global const int* restrict slot_map,
                                 __global const uchar* restrict vram_pool,
                                 __global float* restrict gpu_y) {
  h_buf += get_group_id(1) * M5_TOPK * M5_INTER;
  topk_ids += get_group_id(1) * M5_TOPK;
  topk_w += get_group_id(1) * M5_TOPK;
  gpu_y += get_group_id(1) * M5_LATENT;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;   // 0..3 (32 blocks = 1024 k-elements each)
  const uint lane = lid & 15;   // 0..15 (output row within 16-row tile)
  const uint nt = get_group_id(0);
  const uint n = nt * 16 + lane;

  const uint b_start = sgid * 32;
  const uint b_end = b_start + 32;
  const size_t w2_q_off = (size_t)M5_W1_Q_BYTES + M5_W1_S_BYTES;
  const size_t w2_s_off = w2_q_off + M5_W2_Q_BYTES;

  const float lut_val = kE2m1Lut[lane];
  float total = 0.0f;
  for (uint slot = 0; slot < M5_TOPK; ++slot) {
    const uint exp_id = topk_ids[slot];
    const int vslot = slot_map[exp_id];
    if (vslot < 0) continue;

    __global const uchar* base = vram_pool + (size_t)vslot * M5_EXP_BYTES;
    __global const uchar* q_tile = base + w2_q_off + (size_t)nt * 128 * 256;
    __global const uchar* s_tile = base + w2_s_off + (size_t)nt * 128 * 16;
    __global const ushort* h = h_buf + (size_t)slot * M5_INTER;

    float part = 0.0f;
    for (uint b = b_start; b < b_end; ++b) {
      const float he = bf16f(h[b * 32 + 2 * lane]);
      const float ho = bf16f(h[b * 32 + 2 * lane + 1]);
      if (!sub_group_any(he != 0.0f || ho != 0.0f)) continue;

      __global const uchar* qb = q_tile + (size_t)b * 256;
      const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
      float blk = 0.0f;
#pragma unroll
      for (uint j = 0; j < 16; ++j) {
        const float h0 = sub_group_broadcast(he, j);
        const float h1 = sub_group_broadcast(ho, j);
        if (h0 != 0.0f || h1 != 0.0f) {
          // Uniform branch across all 16 lanes -> skips ~65-80% of w2 DRAM reads with zero divergence!
          const uchar byte = qb[j * 16 + lane];
          blk = fma(intel_sub_group_shuffle(lut_val, byte & 0x0Fu), h0, blk);
          blk = fma(intel_sub_group_shuffle(lut_val, byte >> 4), h1, blk);
        }
      }
      part = fma(blk, sc, part);
    }
    total = fma(topk_w[slot], part, total);
  }

  __local float sm_part[4][16];
  sm_part[sgid][lane] = total;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    gpu_y[n] = sm_part[0][lane] + sm_part[1][lane] + sm_part[2][lane] + sm_part[3][lane];
  }
}
