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

inline float ue8m0_f32(uchar s) {
  return as_float(((uint)s) << 23);
}

// Branchless bit-exact 2 * E2M1 decode: maps nibble 0..15 to
// {+0, +1, +2, +3, +4, +6, +8, +12, -0, -1, -2, -3, -4, -6, -8, -12}.
// Combined with 0.5f pre-scaled BF16 inputs, (2*w)*(0.5*x) == w*x bit-for-bit
// for all finite BF16 inputs while eliminating slow dynamic subgroup shuffles.
inline float e2m1_x2_f32(uint nib) {
  const uint x2 = (0xC8643210u >> ((nib & 7u) << 2)) & 0xFu;
  return as_float(as_uint((float)x2) | ((nib & 8u) << 28));
}

inline uint ctz16(uint m) {
  return 31u - clz(m & (0u - m));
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
  const uint lane = lid & 15;
  const uint sg = lid >> 4;
  __local float sm_sig[M5_EXPERTS];
  __local float sm_key[16];
  __local uint sm_id[16];
  __local uint winners[M5_TOPK];

  // Each lane retains two scores. Reduce the 16 subgroup winners instead
  // of rescanning all 512 scores for each rank. Retire IDs as well as keys
  // so a selected expert cannot win again even when all keys are -infinity.
  uint e0 = lid, e1 = lid + 256;
  const float l0 = logits[e0], l1 = logits[e1];
  const float s0 = 1.0f / (1.0f + exp(-l0));
  const float s1 = 1.0f / (1.0f + exp(-l1));
  sm_sig[e0] = s0;
  sm_sig[e1] = s1;
  float k0 = (score_space ? s0 : l0) + bias[e0];
  float k1 = (score_space ? s1 : l1) + bias[e1];

  for (uint k = 0; k < M5_TOPK; ++k) {
    const float best = sub_group_reduce_max(fmax(k0, k1));
    const uint id = sub_group_reduce_min(min(k0 == best ? e0 : M5_EXPERTS, k1 == best ? e1 : M5_EXPERTS));
    if (!lane) {
      sm_key[sg] = best;
      sm_id[sg] = id;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (!sg) {
      const float key = sm_key[lane];
      const float top = sub_group_reduce_max(key);
      const uint win = sub_group_reduce_min(key == top ? sm_id[lane] : M5_EXPERTS);
      if (!lane) winners[k] = win;
    }
    barrier(CLK_LOCAL_MEM_FENCE);
    if (e0 == winners[k]) { k0 = -INFINITY; e0 = M5_EXPERTS; }
    if (e1 == winners[k]) { k1 = -INFINITY; e1 = M5_EXPERTS; }
  }

  if (!lid) {
    float w_sum = 0.0f;
    for (uint k = 0; k < M5_TOPK; ++k) w_sum += sm_sig[winners[k]];
    const float inv = (w_sum > 0.0f) ? (routed_scale / w_sum) : 0.0f;
    for (uint k = 0; k < M5_TOPK; ++k) {
      topk_ids[k] = winners[k];
      topk_w[k] = sm_sig[winners[k]] * inv;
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
  for (uint i = lid; i < M5_LATENT; i += 64) sm_x[i] = 0.5f * bf16f(x_lat[i]);
  barrier(CLK_LOCAL_MEM_FENCE);

  __global const uchar* base = vram_pool + (size_t)vslot * M5_EXP_BYTES;
  __global const uchar* q_tile = base + (size_t)nt * 24 * 256;
  __global const uchar* s_tile = base + M5_W1_Q_BYTES + (size_t)nt * 24 * 16;

  float sum = 0.0f;
  uchar16 q_cur = intel_sub_group_block_read_uc16(q_tile);
  float sc_cur = ue8m0_f32(s_tile[lane]);
  for (uint b = 0; b < 24; ++b) {
    const uchar16 q = q_cur;
    const float sc = sc_cur;
    if (b + 1 < 24) {
      q_cur = intel_sub_group_block_read_uc16(q_tile + (size_t)(b + 1) * 256);
      sc_cur = ue8m0_f32(s_tile[(b + 1) * 16 + lane]);
    }
    const float xe = sm_x[b * 32 + 2 * lane];
    const float xo = sm_x[b * 32 + 2 * lane + 1];

    float blk = 0.0f;
#define M5_W1_STEP(BY, J)                                                               \
  blk = fma(e2m1_x2_f32((BY) & 0x0Fu), sub_group_broadcast(xe, J), blk);                \
  blk = fma(e2m1_x2_f32((BY) >> 4), sub_group_broadcast(xo, J), blk)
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
      const float he = 0.5f * bf16f(h[b * 32 + 2 * lane]);
      const float ho = 0.5f * bf16f(h[b * 32 + 2 * lane + 1]);
      uint mask = sub_group_reduce_add((he != 0.0f || ho != 0.0f) ? (1u << lane) : 0u);
      if (mask == 0u) continue;

      __global const uchar* qb = q_tile + (size_t)b * 256;
      const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
      float blk = 0.0f;
      while (mask) {
        const uint j = ctz16(mask);
        mask &= mask - 1u;
        const float h0 = sub_group_broadcast(he, j);
        const float h1 = sub_group_broadcast(ho, j);
        const uchar byte = qb[j * 16 + lane];
        blk = fma(e2m1_x2_f32(byte & 0x0Fu), h0, blk);
        blk = fma(e2m1_x2_f32(byte >> 4), h1, blk);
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

// Packs all VRAM-resident (row, slot) expert occurrences into deduplicated batches of up to 4
// users sharing the same VRAM expert. Deterministic O(rows * 10) single WG pass, zero host sync.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_vram_union(__global const uint* restrict topk_ids,
                            __global const int* restrict slot_map,
                            uint rows,
                            __global uint* restrict num_batches,
                            __global uint* restrict batch_vslot,
                            __global uint* restrict batch_cnt,
                            __global uint* restrict batch_rs) {
  const uint lid = get_local_id(0);
  __local uint sm_ecnt[M5_EXPERTS];
  __local uint sm_ebatch[M5_EXPERTS];
  // Gather the slot map in parallel before the ordered pass over at most 64 rows.
  __local uint sm_eid[64 * M5_TOPK];
  __local int sm_vslot[64 * M5_TOPK];
  const uint total = rows * M5_TOPK;
  for (uint i = lid; i < total; i += 256) {
    const uint e = topk_ids[i];
    sm_eid[i] = e;
    sm_vslot[i] = slot_map[e];
  }
  sm_ecnt[lid] = 0u;
  sm_ecnt[lid + 256] = 0u;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (lid == 0) {
    uint nb = 0u;
    for (uint i = 0; i < total; ++i) {
      const uint e = sm_eid[i];
      const int vslot = sm_vslot[i];
      if (vslot < 0) continue;
      const uint r = i / M5_TOPK;
      const uint s = i - r * M5_TOPK;
      const uint rs = (r << 4) | s;
      const uint c = sm_ecnt[e];
      if ((c & 3u) == 0u) {
        const uint bi = nb++;
        sm_ebatch[e] = bi;
        batch_vslot[bi] = (uint)vslot;
        batch_cnt[bi] = 1u;
        batch_rs[bi * 4u] = rs;
      } else {
        const uint bi = sm_ebatch[e];
        const uint k = c & 3u;
        batch_cnt[bi] = k + 1u;
        batch_rs[bi * 4u + k] = rs;
      }
      sm_ecnt[e] = c + 1u;
    }
    num_batches[0] = nb;
  }
}

// Batched VRAM MXFP4 W1 + clamped_relu2: loads each active expert's W1 weights once for up to
// 4 rows routed to that expert, preserving exact per-row FMA order across all row counts.
// Grid: (4096 / 64 = 64, rows * 10, 1), WG: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_mxfp4_expert_w1_union(__global const ushort* restrict x_lat,
                                       __global const uint* restrict num_batches,
                                       __global const uint* restrict batch_vslot,
                                       __global const uint* restrict batch_cnt,
                                       __global const uint* restrict batch_rs,
                                       __global const uchar* restrict vram_pool,
                                       __global ushort* restrict h_buf,
                                       float clamp_scale) {
  const uint bi = get_group_id(1);
  if (bi >= num_batches[0]) return;

  const uint vslot = batch_vslot[bi];
  const uint cnt = batch_cnt[bi];
  const uint rs0 = batch_rs[bi * 4u + 0u];
  const uint rs1 = (cnt > 1u) ? batch_rs[bi * 4u + 1u] : 0u;
  const uint rs2 = (cnt > 2u) ? batch_rs[bi * 4u + 2u] : 0u;
  const uint rs3 = (cnt > 3u) ? batch_rs[bi * 4u + 3u] : 0u;

  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  const uint nt = get_group_id(0) * 4u + sgid;
  const uint n = nt * 16u + lane;

  // Adjacent lanes read adjacent BF16 pairs. Avoid staging four full
  // activations per workgroup when most experts have only one user.
  __global const ushort* xr0 = x_lat + (size_t)(rs0 >> 4) * M5_LATENT;
  __global const ushort* xr1 = x_lat + (size_t)(rs1 >> 4) * M5_LATENT;
  __global const ushort* xr2 = x_lat + (size_t)(rs2 >> 4) * M5_LATENT;
  __global const ushort* xr3 = x_lat + (size_t)(rs3 >> 4) * M5_LATENT;

  __global const uchar* base = vram_pool + (size_t)vslot * M5_EXP_BYTES;
  __global const uchar* q_tile = base + (size_t)nt * 24 * 256;
  __global const uchar* s_tile = base + M5_W1_Q_BYTES + (size_t)nt * 24 * 16;

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  uchar16 q_cur = intel_sub_group_block_read_uc16(q_tile);
  float sc_cur = ue8m0_f32(s_tile[lane]);

  if (cnt == 1u) {
    for (uint b = 0; b < 24; ++b) {
      const uchar16 q = q_cur;
      const float sc = sc_cur;
      if (b + 1 < 24) {
        q_cur = intel_sub_group_block_read_uc16(q_tile + (size_t)(b + 1) * 256);
        sc_cur = ue8m0_f32(s_tile[(b + 1) * 16 + lane]);
      }
      const ushort2 x0 = vload2(b * 16 + lane, xr0);
      const float xe0 = 0.5f * bf16f(x0.s0), xo0 = 0.5f * bf16f(x0.s1);
      float blk0 = 0.0f;
#define M5_U1_STEP(BY, J)                                                               \
  blk0 = fma(e2m1_x2_f32((BY) & 0x0Fu), sub_group_broadcast(xe0, J), blk0);             \
  blk0 = fma(e2m1_x2_f32((BY) >> 4), sub_group_broadcast(xo0, J), blk0)
      M5_U1_STEP(q.s0, 0);  M5_U1_STEP(q.s1, 1);  M5_U1_STEP(q.s2, 2);  M5_U1_STEP(q.s3, 3);
      M5_U1_STEP(q.s4, 4);  M5_U1_STEP(q.s5, 5);  M5_U1_STEP(q.s6, 6);  M5_U1_STEP(q.s7, 7);
      M5_U1_STEP(q.s8, 8);  M5_U1_STEP(q.s9, 9);  M5_U1_STEP(q.sa, 10); M5_U1_STEP(q.sb, 11);
      M5_U1_STEP(q.sc, 12); M5_U1_STEP(q.sd, 13); M5_U1_STEP(q.se, 14); M5_U1_STEP(q.sf, 15);
#undef M5_U1_STEP
      s0 = fma(blk0, sc, s0);
    }
  } else if (cnt == 2u) {
    for (uint b = 0; b < 24; ++b) {
      const uchar16 q = q_cur;
      const float sc = sc_cur;
      if (b + 1 < 24) {
        q_cur = intel_sub_group_block_read_uc16(q_tile + (size_t)(b + 1) * 256);
        sc_cur = ue8m0_f32(s_tile[(b + 1) * 16 + lane]);
      }
      const ushort2 x0 = vload2(b * 16 + lane, xr0);
      const float xe0 = 0.5f * bf16f(x0.s0), xo0 = 0.5f * bf16f(x0.s1);
      const ushort2 x1 = vload2(b * 16 + lane, xr1);
      const float xe1 = 0.5f * bf16f(x1.s0), xo1 = 0.5f * bf16f(x1.s1);
      float blk0 = 0.0f, blk1 = 0.0f;
#define M5_U2_STEP(BY, J)                                                               \
  {                                                                                     \
    const float we = e2m1_x2_f32((BY) & 0x0Fu);                                         \
    const float wo = e2m1_x2_f32((BY) >> 4);                                            \
    blk0 = fma(we, sub_group_broadcast(xe0, J), blk0);                                  \
    blk0 = fma(wo, sub_group_broadcast(xo0, J), blk0);                                  \
    blk1 = fma(we, sub_group_broadcast(xe1, J), blk1);                                  \
    blk1 = fma(wo, sub_group_broadcast(xo1, J), blk1);                                  \
  }
      M5_U2_STEP(q.s0, 0);  M5_U2_STEP(q.s1, 1);  M5_U2_STEP(q.s2, 2);  M5_U2_STEP(q.s3, 3);
      M5_U2_STEP(q.s4, 4);  M5_U2_STEP(q.s5, 5);  M5_U2_STEP(q.s6, 6);  M5_U2_STEP(q.s7, 7);
      M5_U2_STEP(q.s8, 8);  M5_U2_STEP(q.s9, 9);  M5_U2_STEP(q.sa, 10); M5_U2_STEP(q.sb, 11);
      M5_U2_STEP(q.sc, 12); M5_U2_STEP(q.sd, 13); M5_U2_STEP(q.se, 14); M5_U2_STEP(q.sf, 15);
#undef M5_U2_STEP
      s0 = fma(blk0, sc, s0);
      s1 = fma(blk1, sc, s1);
    }
  } else if (cnt == 3u) {
    for (uint b = 0; b < 24; ++b) {
      const uchar16 q = q_cur;
      const float sc = sc_cur;
      if (b + 1 < 24) {
        q_cur = intel_sub_group_block_read_uc16(q_tile + (size_t)(b + 1) * 256);
        sc_cur = ue8m0_f32(s_tile[(b + 1) * 16 + lane]);
      }
      const ushort2 x0 = vload2(b * 16 + lane, xr0);
      const float xe0 = 0.5f * bf16f(x0.s0), xo0 = 0.5f * bf16f(x0.s1);
      const ushort2 x1 = vload2(b * 16 + lane, xr1);
      const float xe1 = 0.5f * bf16f(x1.s0), xo1 = 0.5f * bf16f(x1.s1);
      const ushort2 x2 = vload2(b * 16 + lane, xr2);
      const float xe2 = 0.5f * bf16f(x2.s0), xo2 = 0.5f * bf16f(x2.s1);
      float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f;
#define M5_U3_STEP(BY, J)                                                               \
  {                                                                                     \
    const float we = e2m1_x2_f32((BY) & 0x0Fu);                                         \
    const float wo = e2m1_x2_f32((BY) >> 4);                                            \
    blk0 = fma(we, sub_group_broadcast(xe0, J), blk0);                                  \
    blk0 = fma(wo, sub_group_broadcast(xo0, J), blk0);                                  \
    blk1 = fma(we, sub_group_broadcast(xe1, J), blk1);                                  \
    blk1 = fma(wo, sub_group_broadcast(xo1, J), blk1);                                  \
    blk2 = fma(we, sub_group_broadcast(xe2, J), blk2);                                  \
    blk2 = fma(wo, sub_group_broadcast(xo2, J), blk2);                                  \
  }
      M5_U3_STEP(q.s0, 0);  M5_U3_STEP(q.s1, 1);  M5_U3_STEP(q.s2, 2);  M5_U3_STEP(q.s3, 3);
      M5_U3_STEP(q.s4, 4);  M5_U3_STEP(q.s5, 5);  M5_U3_STEP(q.s6, 6);  M5_U3_STEP(q.s7, 7);
      M5_U3_STEP(q.s8, 8);  M5_U3_STEP(q.s9, 9);  M5_U3_STEP(q.sa, 10); M5_U3_STEP(q.sb, 11);
      M5_U3_STEP(q.sc, 12); M5_U3_STEP(q.sd, 13); M5_U3_STEP(q.se, 14); M5_U3_STEP(q.sf, 15);
#undef M5_U3_STEP
      s0 = fma(blk0, sc, s0);
      s1 = fma(blk1, sc, s1);
      s2 = fma(blk2, sc, s2);
    }
  } else {
    for (uint b = 0; b < 24; ++b) {
      const uchar16 q = q_cur;
      const float sc = sc_cur;
      if (b + 1 < 24) {
        q_cur = intel_sub_group_block_read_uc16(q_tile + (size_t)(b + 1) * 256);
        sc_cur = ue8m0_f32(s_tile[(b + 1) * 16 + lane]);
      }
      const ushort2 x0 = vload2(b * 16 + lane, xr0);
      const float xe0 = 0.5f * bf16f(x0.s0), xo0 = 0.5f * bf16f(x0.s1);
      const ushort2 x1 = vload2(b * 16 + lane, xr1);
      const float xe1 = 0.5f * bf16f(x1.s0), xo1 = 0.5f * bf16f(x1.s1);
      const ushort2 x2 = vload2(b * 16 + lane, xr2);
      const float xe2 = 0.5f * bf16f(x2.s0), xo2 = 0.5f * bf16f(x2.s1);
      const ushort2 x3 = vload2(b * 16 + lane, xr3);
      const float xe3 = 0.5f * bf16f(x3.s0), xo3 = 0.5f * bf16f(x3.s1);
      float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f, blk3 = 0.0f;
#define M5_U4_STEP(BY, J)                                                               \
  {                                                                                     \
    const float we = e2m1_x2_f32((BY) & 0x0Fu);                                         \
    const float wo = e2m1_x2_f32((BY) >> 4);                                            \
    blk0 = fma(we, sub_group_broadcast(xe0, J), blk0);                                  \
    blk0 = fma(wo, sub_group_broadcast(xo0, J), blk0);                                  \
    blk1 = fma(we, sub_group_broadcast(xe1, J), blk1);                                  \
    blk1 = fma(wo, sub_group_broadcast(xo1, J), blk1);                                  \
    blk2 = fma(we, sub_group_broadcast(xe2, J), blk2);                                  \
    blk2 = fma(wo, sub_group_broadcast(xo2, J), blk2);                                  \
    blk3 = fma(we, sub_group_broadcast(xe3, J), blk3);                                  \
    blk3 = fma(wo, sub_group_broadcast(xo3, J), blk3);                                  \
  }
      M5_U4_STEP(q.s0, 0);  M5_U4_STEP(q.s1, 1);  M5_U4_STEP(q.s2, 2);  M5_U4_STEP(q.s3, 3);
      M5_U4_STEP(q.s4, 4);  M5_U4_STEP(q.s5, 5);  M5_U4_STEP(q.s6, 6);  M5_U4_STEP(q.s7, 7);
      M5_U4_STEP(q.s8, 8);  M5_U4_STEP(q.s9, 9);  M5_U4_STEP(q.sa, 10); M5_U4_STEP(q.sb, 11);
      M5_U4_STEP(q.sc, 12); M5_U4_STEP(q.sd, 13); M5_U4_STEP(q.se, 14); M5_U4_STEP(q.sf, 15);
#undef M5_U4_STEP
      s0 = fma(blk0, sc, s0);
      s1 = fma(blk1, sc, s1);
      s2 = fma(blk2, sc, s2);
      s3 = fma(blk3, sc, s3);
    }
  }

#define M5_STORE_ACT(SUM, RS)                                                                     \
  do {                                                                                            \
    ushort out_h = (ushort)0;                                                                     \
    if ((SUM) > 0.0f) {                                                                           \
      const float c = bf16f(rne_bf16(clamp_scale * tanh((SUM) / clamp_scale)));                   \
      if (c > 0.0f) out_h = rne_bf16(c * c);                                                      \
    }                                                                                             \
    const uint r = (RS) >> 4;                                                                     \
    const uint sl = (RS) & 15u;                                                                   \
    h_buf[((size_t)r * M5_TOPK + sl) * M5_INTER + n] = out_h;                                     \
  } while (0)

  M5_STORE_ACT(s0, rs0);
  if (cnt > 1u) M5_STORE_ACT(s1, rs1);
  if (cnt > 2u) M5_STORE_ACT(s2, rs2);
  if (cnt > 3u) M5_STORE_ACT(s3, rs3);
#undef M5_STORE_ACT
}

// Parallel batched VRAM MXFP4 W2: launches (48, rows * 10, 1) so every active VRAM expert runs
// across 48 WGs in parallel (6-10x higher GPU occupancy than serial slot looping) while sharing
// W2 weights across up to 4 rows hitting the same expert. Emits per-(row, slot) partial [768]
// outputs into y_part for exact slot-ordered combine in m5_mxfp4_expert_w2_combine.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_mxfp4_expert_w2_union(__global const ushort* restrict h_buf,
                                       __global const uint* restrict num_batches,
                                       __global const uint* restrict batch_vslot,
                                       __global const uint* restrict batch_cnt,
                                       __global const uint* restrict batch_rs,
                                       __global const uchar* restrict vram_pool,
                                       __global float* restrict y_part) {
  const uint bi = get_group_id(1);
  if (bi >= num_batches[0]) return;

  const uint vslot = batch_vslot[bi];
  const uint cnt = batch_cnt[bi];
  const uint rs0 = batch_rs[bi * 4u + 0u];
  const uint rs1 = (cnt > 1u) ? batch_rs[bi * 4u + 1u] : 0u;
  const uint rs2 = (cnt > 2u) ? batch_rs[bi * 4u + 2u] : 0u;
  const uint rs3 = (cnt > 3u) ? batch_rs[bi * 4u + 3u] : 0u;

  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  const uint nt = get_group_id(0);
  const uint n = nt * 16u + lane;

  const uint b_start = sgid * 32u;
  const uint b_end = b_start + 32u;
  const size_t w2_q_off = (size_t)M5_W1_Q_BYTES + M5_W1_S_BYTES;
  const size_t w2_s_off = w2_q_off + M5_W2_Q_BYTES;

  __global const uchar* base = vram_pool + (size_t)vslot * M5_EXP_BYTES;
  __global const uchar* q_tile = base + w2_q_off + (size_t)nt * 128 * 256;
  __global const uchar* s_tile = base + w2_s_off + (size_t)nt * 128 * 16;

  const size_t idx0 = (size_t)(rs0 >> 4) * M5_TOPK + (rs0 & 15u);
  const size_t idx1 = (size_t)(rs1 >> 4) * M5_TOPK + (rs1 & 15u);
  const size_t idx2 = (size_t)(rs2 >> 4) * M5_TOPK + (rs2 & 15u);
  const size_t idx3 = (size_t)(rs3 >> 4) * M5_TOPK + (rs3 & 15u);

  __global const ushort* h0p = h_buf + idx0 * M5_INTER;
  __global const ushort* h1p = h_buf + idx1 * M5_INTER;
  __global const ushort* h2p = h_buf + idx2 * M5_INTER;
  __global const ushort* h3p = h_buf + idx3 * M5_INTER;

  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

  if (cnt == 1u) {
    __global const uint* h0u = (__global const uint*)h0p;
    for (uint b = b_start; b < b_end; ++b) {
      const uint hp0 = h0u[b * 16u + lane];
      const float he0 = 0.5f * bf16f((ushort)(hp0 & 0xFFFFu));
      const float ho0 = 0.5f * bf16f((ushort)(hp0 >> 16));
      uint mask = sub_group_reduce_add((he0 != 0.0f || ho0 != 0.0f) ? (1u << lane) : 0u);
      if (mask == 0u) continue;
      __global const uchar* qb = q_tile + (size_t)b * 256;
      const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
      float blk0 = 0.0f;
      if (popcount(mask) >= 6u) {
        const uchar16 qv = intel_sub_group_block_read_uc16(qb);
#define M5_W2U1_B(BY, J)                                                                \
  if ((mask >> (J)) & 1u) {                                                             \
    blk0 = fma(e2m1_x2_f32((BY) & 0x0Fu), sub_group_broadcast(he0, J), blk0);           \
    blk0 = fma(e2m1_x2_f32((BY) >> 4), sub_group_broadcast(ho0, J), blk0);              \
  }
        M5_W2U1_B(qv.s0, 0);  M5_W2U1_B(qv.s1, 1);  M5_W2U1_B(qv.s2, 2);  M5_W2U1_B(qv.s3, 3);
        M5_W2U1_B(qv.s4, 4);  M5_W2U1_B(qv.s5, 5);  M5_W2U1_B(qv.s6, 6);  M5_W2U1_B(qv.s7, 7);
        M5_W2U1_B(qv.s8, 8);  M5_W2U1_B(qv.s9, 9);  M5_W2U1_B(qv.sa, 10); M5_W2U1_B(qv.sb, 11);
        M5_W2U1_B(qv.sc, 12); M5_W2U1_B(qv.sd, 13); M5_W2U1_B(qv.se, 14); M5_W2U1_B(qv.sf, 15);
#undef M5_W2U1_B
      } else {
        while (mask) {
          const uint j = ctz16(mask);
          mask &= mask - 1u;
          const uchar byte = qb[j * 16 + lane];
          blk0 = fma(e2m1_x2_f32(byte & 0x0Fu), sub_group_broadcast(he0, j), blk0);
          blk0 = fma(e2m1_x2_f32(byte >> 4), sub_group_broadcast(ho0, j), blk0);
        }
      }
      p0 = fma(blk0, sc, p0);
    }
  } else if (cnt == 2u) {
    __global const uint* h0u = (__global const uint*)h0p;
    __global const uint* h1u = (__global const uint*)h1p;
    for (uint b = b_start; b < b_end; ++b) {
      const uint hp0 = h0u[b * 16u + lane], hp1 = h1u[b * 16u + lane];
      const float he0 = 0.5f * bf16f((ushort)(hp0 & 0xFFFFu)), ho0 = 0.5f * bf16f((ushort)(hp0 >> 16));
      const float he1 = 0.5f * bf16f((ushort)(hp1 & 0xFFFFu)), ho1 = 0.5f * bf16f((ushort)(hp1 >> 16));
      const bool nz0 = (he0 != 0.0f || ho0 != 0.0f);
      const bool nz1 = (he1 != 0.0f || ho1 != 0.0f);
      uint mask = sub_group_reduce_add((nz0 || nz1) ? (1u << lane) : 0u);
      if (mask == 0u) continue;
      __global const uchar* qb = q_tile + (size_t)b * 256;
      const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
      float blk0 = 0.0f, blk1 = 0.0f;
#define M5_W2U2_APPLY(BYTE, J)                                                          \
  {                                                                                     \
    const float we = e2m1_x2_f32((BYTE) & 0x0Fu);                                       \
    const float wo = e2m1_x2_f32((BYTE) >> 4);                                          \
    const float a0 = sub_group_broadcast(he0, J), b0 = sub_group_broadcast(ho0, J);     \
    if (a0 != 0.0f || b0 != 0.0f) { blk0 = fma(we, a0, blk0); blk0 = fma(wo, b0, blk0); } \
    const float a1 = sub_group_broadcast(he1, J), b1 = sub_group_broadcast(ho1, J);     \
    if (a1 != 0.0f || b1 != 0.0f) { blk1 = fma(we, a1, blk1); blk1 = fma(wo, b1, blk1); } \
  }
      if (popcount(mask) >= 6u) {
        const uchar16 qv = intel_sub_group_block_read_uc16(qb);
#define M5_W2U2_B(BY, J) if ((mask >> (J)) & 1u) M5_W2U2_APPLY(BY, J)
        M5_W2U2_B(qv.s0, 0);  M5_W2U2_B(qv.s1, 1);  M5_W2U2_B(qv.s2, 2);  M5_W2U2_B(qv.s3, 3);
        M5_W2U2_B(qv.s4, 4);  M5_W2U2_B(qv.s5, 5);  M5_W2U2_B(qv.s6, 6);  M5_W2U2_B(qv.s7, 7);
        M5_W2U2_B(qv.s8, 8);  M5_W2U2_B(qv.s9, 9);  M5_W2U2_B(qv.sa, 10); M5_W2U2_B(qv.sb, 11);
        M5_W2U2_B(qv.sc, 12); M5_W2U2_B(qv.sd, 13); M5_W2U2_B(qv.se, 14); M5_W2U2_B(qv.sf, 15);
#undef M5_W2U2_B
      } else {
        while (mask) {
          const uint j = ctz16(mask);
          mask &= mask - 1u;
          const uchar byte = qb[j * 16 + lane];
          M5_W2U2_APPLY(byte, j);
        }
      }
#undef M5_W2U2_APPLY
      p0 = fma(blk0, sc, p0);
      p1 = fma(blk1, sc, p1);
    }
  } else if (cnt == 3u) {
    __global const uint* h0u = (__global const uint*)h0p;
    __global const uint* h1u = (__global const uint*)h1p;
    __global const uint* h2u = (__global const uint*)h2p;
    for (uint b = b_start; b < b_end; ++b) {
      const uint hp0 = h0u[b * 16u + lane], hp1 = h1u[b * 16u + lane], hp2 = h2u[b * 16u + lane];
      const float he0 = 0.5f * bf16f((ushort)(hp0 & 0xFFFFu)), ho0 = 0.5f * bf16f((ushort)(hp0 >> 16));
      const float he1 = 0.5f * bf16f((ushort)(hp1 & 0xFFFFu)), ho1 = 0.5f * bf16f((ushort)(hp1 >> 16));
      const float he2 = 0.5f * bf16f((ushort)(hp2 & 0xFFFFu)), ho2 = 0.5f * bf16f((ushort)(hp2 >> 16));
      const bool any = (he0 != 0.0f || ho0 != 0.0f || he1 != 0.0f || ho1 != 0.0f || he2 != 0.0f || ho2 != 0.0f);
      uint mask = sub_group_reduce_add(any ? (1u << lane) : 0u);
      if (mask == 0u) continue;
      __global const uchar* qb = q_tile + (size_t)b * 256;
      const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
      float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f;
#define M5_W2U3_APPLY(BYTE, J)                                                          \
  {                                                                                     \
    const float we = e2m1_x2_f32((BYTE) & 0x0Fu);                                       \
    const float wo = e2m1_x2_f32((BYTE) >> 4);                                          \
    const float a0 = sub_group_broadcast(he0, J), b0 = sub_group_broadcast(ho0, J);     \
    if (a0 != 0.0f || b0 != 0.0f) { blk0 = fma(we, a0, blk0); blk0 = fma(wo, b0, blk0); } \
    const float a1 = sub_group_broadcast(he1, J), b1 = sub_group_broadcast(ho1, J);     \
    if (a1 != 0.0f || b1 != 0.0f) { blk1 = fma(we, a1, blk1); blk1 = fma(wo, b1, blk1); } \
    const float a2 = sub_group_broadcast(he2, J), b2 = sub_group_broadcast(ho2, J);     \
    if (a2 != 0.0f || b2 != 0.0f) { blk2 = fma(we, a2, blk2); blk2 = fma(wo, b2, blk2); } \
  }
      if (popcount(mask) >= 6u) {
        const uchar16 qv = intel_sub_group_block_read_uc16(qb);
#define M5_W2U3_B(BY, J) if ((mask >> (J)) & 1u) M5_W2U3_APPLY(BY, J)
        M5_W2U3_B(qv.s0, 0);  M5_W2U3_B(qv.s1, 1);  M5_W2U3_B(qv.s2, 2);  M5_W2U3_B(qv.s3, 3);
        M5_W2U3_B(qv.s4, 4);  M5_W2U3_B(qv.s5, 5);  M5_W2U3_B(qv.s6, 6);  M5_W2U3_B(qv.s7, 7);
        M5_W2U3_B(qv.s8, 8);  M5_W2U3_B(qv.s9, 9);  M5_W2U3_B(qv.sa, 10); M5_W2U3_B(qv.sb, 11);
        M5_W2U3_B(qv.sc, 12); M5_W2U3_B(qv.sd, 13); M5_W2U3_B(qv.se, 14); M5_W2U3_B(qv.sf, 15);
#undef M5_W2U3_B
      } else {
        while (mask) {
          const uint j = ctz16(mask);
          mask &= mask - 1u;
          const uchar byte = qb[j * 16 + lane];
          M5_W2U3_APPLY(byte, j);
        }
      }
#undef M5_W2U3_APPLY
      p0 = fma(blk0, sc, p0);
      p1 = fma(blk1, sc, p1);
      p2 = fma(blk2, sc, p2);
    }
  } else {
    __global const uint* h0u = (__global const uint*)h0p;
    __global const uint* h1u = (__global const uint*)h1p;
    __global const uint* h2u = (__global const uint*)h2p;
    __global const uint* h3u = (__global const uint*)h3p;
    for (uint b = b_start; b < b_end; ++b) {
      const uint hp0 = h0u[b * 16u + lane], hp1 = h1u[b * 16u + lane];
      const uint hp2 = h2u[b * 16u + lane], hp3 = h3u[b * 16u + lane];
      const float he0 = 0.5f * bf16f((ushort)(hp0 & 0xFFFFu)), ho0 = 0.5f * bf16f((ushort)(hp0 >> 16));
      const float he1 = 0.5f * bf16f((ushort)(hp1 & 0xFFFFu)), ho1 = 0.5f * bf16f((ushort)(hp1 >> 16));
      const float he2 = 0.5f * bf16f((ushort)(hp2 & 0xFFFFu)), ho2 = 0.5f * bf16f((ushort)(hp2 >> 16));
      const float he3 = 0.5f * bf16f((ushort)(hp3 & 0xFFFFu)), ho3 = 0.5f * bf16f((ushort)(hp3 >> 16));
      const bool any = (he0 != 0.0f || ho0 != 0.0f || he1 != 0.0f || ho1 != 0.0f ||
                        he2 != 0.0f || ho2 != 0.0f || he3 != 0.0f || ho3 != 0.0f);
      uint mask = sub_group_reduce_add(any ? (1u << lane) : 0u);
      if (mask == 0u) continue;
      __global const uchar* qb = q_tile + (size_t)b * 256;
      const float sc = ue8m0_f32(s_tile[b * 16 + lane]);
      float blk0 = 0.0f, blk1 = 0.0f, blk2 = 0.0f, blk3 = 0.0f;
#define M5_W2U4_APPLY(BYTE, J)                                                          \
  {                                                                                     \
    const float we = e2m1_x2_f32((BYTE) & 0x0Fu);                                       \
    const float wo = e2m1_x2_f32((BYTE) >> 4);                                          \
    const float a0 = sub_group_broadcast(he0, J), b0 = sub_group_broadcast(ho0, J);     \
    if (a0 != 0.0f || b0 != 0.0f) { blk0 = fma(we, a0, blk0); blk0 = fma(wo, b0, blk0); } \
    const float a1 = sub_group_broadcast(he1, J), b1 = sub_group_broadcast(ho1, J);     \
    if (a1 != 0.0f || b1 != 0.0f) { blk1 = fma(we, a1, blk1); blk1 = fma(wo, b1, blk1); } \
    const float a2 = sub_group_broadcast(he2, J), b2 = sub_group_broadcast(ho2, J);     \
    if (a2 != 0.0f || b2 != 0.0f) { blk2 = fma(we, a2, blk2); blk2 = fma(wo, b2, blk2); } \
    const float a3 = sub_group_broadcast(he3, J), b3 = sub_group_broadcast(ho3, J);     \
    if (a3 != 0.0f || b3 != 0.0f) { blk3 = fma(we, a3, blk3); blk3 = fma(wo, b3, blk3); } \
  }
      if (popcount(mask) >= 6u) {
        const uchar16 qv = intel_sub_group_block_read_uc16(qb);
#define M5_W2U4_B(BY, J) if ((mask >> (J)) & 1u) M5_W2U4_APPLY(BY, J)
        M5_W2U4_B(qv.s0, 0);  M5_W2U4_B(qv.s1, 1);  M5_W2U4_B(qv.s2, 2);  M5_W2U4_B(qv.s3, 3);
        M5_W2U4_B(qv.s4, 4);  M5_W2U4_B(qv.s5, 5);  M5_W2U4_B(qv.s6, 6);  M5_W2U4_B(qv.s7, 7);
        M5_W2U4_B(qv.s8, 8);  M5_W2U4_B(qv.s9, 9);  M5_W2U4_B(qv.sa, 10); M5_W2U4_B(qv.sb, 11);
        M5_W2U4_B(qv.sc, 12); M5_W2U4_B(qv.sd, 13); M5_W2U4_B(qv.se, 14); M5_W2U4_B(qv.sf, 15);
#undef M5_W2U4_B
      } else {
        while (mask) {
          const uint j = ctz16(mask);
          mask &= mask - 1u;
          const uchar byte = qb[j * 16 + lane];
          M5_W2U4_APPLY(byte, j);
        }
      }
#undef M5_W2U4_APPLY
      p0 = fma(blk0, sc, p0);
      p1 = fma(blk1, sc, p1);
      p2 = fma(blk2, sc, p2);
      p3 = fma(blk3, sc, p3);
    }
  }

  __local float sm_part[4][4][16];
  sm_part[0][sgid][lane] = p0;
  if (cnt > 1u) sm_part[1][sgid][lane] = p1;
  if (cnt > 2u) sm_part[2][sgid][lane] = p2;
  if (cnt > 3u) sm_part[3][sgid][lane] = p3;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    y_part[idx0 * M5_LATENT + n] = sm_part[0][0][lane] + sm_part[0][1][lane] + sm_part[0][2][lane] + sm_part[0][3][lane];
    if (cnt > 1u)
      y_part[idx1 * M5_LATENT + n] = sm_part[1][0][lane] + sm_part[1][1][lane] + sm_part[1][2][lane] + sm_part[1][3][lane];
    if (cnt > 2u)
      y_part[idx2 * M5_LATENT + n] = sm_part[2][0][lane] + sm_part[2][1][lane] + sm_part[2][2][lane] + sm_part[2][3][lane];
    if (cnt > 3u)
      y_part[idx3 * M5_LATENT + n] = sm_part[3][0][lane] + sm_part[3][1][lane] + sm_part[3][2][lane] + sm_part[3][3][lane];
  }
}

// Slot-ordered weighted combine of y_part[row][0..9][n] -> gpu_y[row][n].
// Always writes gpu_y (emitting 0.0f when no expert is VRAM-resident).
// Grid: (768 / 64 = 12, rows, 1), WG: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_mxfp4_expert_w2_combine(__global const float* restrict y_part,
                                         __global const uint* restrict topk_ids,
                                         __global const float* restrict topk_w,
                                         __global const int* restrict slot_map,
                                         __global float* restrict gpu_y) {
  const uint r = get_group_id(1);
  const uint n = get_group_id(0) * 64u + get_local_id(0);
  topk_ids += (size_t)r * M5_TOPK;
  topk_w += (size_t)r * M5_TOPK;
  y_part += (size_t)r * M5_TOPK * M5_LATENT;
  gpu_y += (size_t)r * M5_LATENT;

  float total = 0.0f;
#pragma unroll
  for (uint slot = 0; slot < M5_TOPK; ++slot) {
    if (slot_map[topk_ids[slot]] >= 0) {
      total = fma(topk_w[slot], y_part[(size_t)slot * M5_LATENT + n], total);
    }
  }
  gpu_y[n] = total;
}
