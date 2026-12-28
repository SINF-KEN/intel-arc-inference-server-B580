// m5_moe.cl - Mistral 5 Latent MoE kernels on GPU:
//   - m5_route: FP32 sigmoid + score/logit bias top-10 router (512 experts, ties to lower id)
//   - m5_vram_union: deduplicates VRAM-resident (row, slot) pairs into <=4-user batches
//   - m5_mxfp4_expert_w1_union: coalesced subgroup-16 native OCP MXFP4 (E2M1 + UE8M0) 768 -> 4096
//     + clamped_relu2(16.0) for VRAM-resident routed experts
//   - m5_mxfp4_expert_w2_union + combine: coalesced subgroup-16 native OCP MXFP4 4096 -> 768
//     weighted combine with uniform subgroup sparsity skipping on clamped_relu2 zeros
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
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

// Bit-exact 2^-14 * E2M1 decode via native FP16 conversion (4 ALU ops, zero U2F/variable shift):
// Every E2M1 value (including 0, subnormal 0.5 -> 0x0200, normals 1..6 -> 0x0400..0x0E00, and signs)
// equals 2^14 * as_half(((nib & 8) << 12) | ((nib & 7) << 9)). Combined with 16384.0f pre-scaled
// BF16 inputs, (2^-14 * w) * (2^14 * x) == w * x bit-for-bit for all normal BF16 activations.
inline float e2m1_lo_h14(uchar byte) {
  const uint u = (uint)byte;
  return (float)as_half((ushort)(((u & 8u) << 12) | ((u & 7u) << 9)));
}

inline float e2m1_hi_h14(uchar byte) {
  const uint u = (uint)byte;
  return (float)as_half((ushort)(((u & 0x80u) << 8) | ((u & 0x70u) << 5)));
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
  const uchar16 w1_sc_lo = intel_sub_group_block_read_uc16(s_tile);
  const uchar8 w1_sc_hi = intel_sub_group_block_read_uc8(s_tile + 256u);
  const uchar w1_scs[24] = {
    w1_sc_lo.s0, w1_sc_lo.s1, w1_sc_lo.s2, w1_sc_lo.s3,
    w1_sc_lo.s4, w1_sc_lo.s5, w1_sc_lo.s6, w1_sc_lo.s7,
    w1_sc_lo.s8, w1_sc_lo.s9, w1_sc_lo.sa, w1_sc_lo.sb,
    w1_sc_lo.sc, w1_sc_lo.sd, w1_sc_lo.se, w1_sc_lo.sf,
    w1_sc_hi.s0, w1_sc_hi.s1, w1_sc_hi.s2, w1_sc_hi.s3,
    w1_sc_hi.s4, w1_sc_hi.s5, w1_sc_hi.s6, w1_sc_hi.s7
  };
  uchar16 q_cur = intel_sub_group_block_read_uc16(q_tile);

#define M5_W1_LOAD_X(R)                                                                 \
  const ushort2 x##R = vload2(b * 16 + lane, xr##R);                                    \
  const float xe##R = 16384.0f * bf16f(x##R.s0), xo##R = 16384.0f * bf16f(x##R.s1);
#define M5_W1_ACC(R, J)                                                                 \
  blk##R = fma(we, sub_group_broadcast(xe##R, J), blk##R);                              \
  blk##R = fma(wo, sub_group_broadcast(xo##R, J), blk##R);
#define M5_W1_STEP(BY, J, BODY)                                                         \
  {                                                                                     \
    const float we = e2m1_lo_h14(BY);                                                   \
    const float wo = e2m1_hi_h14(BY);                                                   \
    BODY(J)                                                                             \
  }
#define M5_W1_LOOP(LOAD_X, DECL_BLK, BODY, ACC_S)                                       \
  for (uint b = 0; b < 24; ++b) {                                                       \
    const uchar16 q = q_cur;                                                            \
    const float sc = ue8m0_f32(w1_scs[b]);                                              \
    if (b + 1 < 24) {                                                                   \
      q_cur = intel_sub_group_block_read_uc16(q_tile + (size_t)(b + 1) * 256);          \
    }                                                                                   \
    LOAD_X                                                                              \
    DECL_BLK                                                                            \
    M5_W1_STEP(q.s0, 0, BODY)  M5_W1_STEP(q.s1, 1, BODY)                                \
    M5_W1_STEP(q.s2, 2, BODY)  M5_W1_STEP(q.s3, 3, BODY)                                \
    M5_W1_STEP(q.s4, 4, BODY)  M5_W1_STEP(q.s5, 5, BODY)                                \
    M5_W1_STEP(q.s6, 6, BODY)  M5_W1_STEP(q.s7, 7, BODY)                                \
    M5_W1_STEP(q.s8, 8, BODY)  M5_W1_STEP(q.s9, 9, BODY)                                \
    M5_W1_STEP(q.sa, 10, BODY) M5_W1_STEP(q.sb, 11, BODY)                               \
    M5_W1_STEP(q.sc, 12, BODY) M5_W1_STEP(q.sd, 13, BODY)                               \
    M5_W1_STEP(q.se, 14, BODY) M5_W1_STEP(q.sf, 15, BODY)                               \
    ACC_S                                                                               \
  }
#define M5_W1_B1(J) M5_W1_ACC(0, J)
#define M5_W1_B2(J) M5_W1_B1(J) M5_W1_ACC(1, J)
#define M5_W1_B3(J) M5_W1_B2(J) M5_W1_ACC(2, J)
#define M5_W1_B4(J) M5_W1_B3(J) M5_W1_ACC(3, J)

  if (cnt == 1u) {
    M5_W1_LOOP(M5_W1_LOAD_X(0), float blk0 = 0.0f;, M5_W1_B1, s0 = fma(blk0, sc, s0);)
  } else if (cnt == 2u) {
    M5_W1_LOOP(M5_W1_LOAD_X(0) M5_W1_LOAD_X(1), float blk0 = 0.0f; float blk1 = 0.0f;, M5_W1_B2,
               s0 = fma(blk0, sc, s0); s1 = fma(blk1, sc, s1);)
  } else if (cnt == 3u) {
    M5_W1_LOOP(M5_W1_LOAD_X(0) M5_W1_LOAD_X(1) M5_W1_LOAD_X(2),
               float blk0 = 0.0f; float blk1 = 0.0f; float blk2 = 0.0f;, M5_W1_B3,
               s0 = fma(blk0, sc, s0); s1 = fma(blk1, sc, s1); s2 = fma(blk2, sc, s2);)
  } else {
    M5_W1_LOOP(M5_W1_LOAD_X(0) M5_W1_LOAD_X(1) M5_W1_LOAD_X(2) M5_W1_LOAD_X(3),
               float blk0 = 0.0f; float blk1 = 0.0f; float blk2 = 0.0f; float blk3 = 0.0f;, M5_W1_B4,
               s0 = fma(blk0, sc, s0); s1 = fma(blk1, sc, s1); s2 = fma(blk2, sc, s2); s3 = fma(blk3, sc, s3);)
  }
#undef M5_W1_B4
#undef M5_W1_B3
#undef M5_W1_B2
#undef M5_W1_B1
#undef M5_W1_LOOP
#undef M5_W1_STEP
#undef M5_W1_ACC
#undef M5_W1_LOAD_X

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

  const uchar16 sc_lo = intel_sub_group_block_read_uc16(s_tile + (size_t)b_start * 16u);
  const uchar16 sc_hi = intel_sub_group_block_read_uc16(s_tile + (size_t)(b_start + 16u) * 16u);
  const uchar sc_arr[32] = {
    sc_lo.s0, sc_lo.s1, sc_lo.s2, sc_lo.s3, sc_lo.s4, sc_lo.s5, sc_lo.s6, sc_lo.s7,
    sc_lo.s8, sc_lo.s9, sc_lo.sa, sc_lo.sb, sc_lo.sc, sc_lo.sd, sc_lo.se, sc_lo.sf,
    sc_hi.s0, sc_hi.s1, sc_hi.s2, sc_hi.s3, sc_hi.s4, sc_hi.s5, sc_hi.s6, sc_hi.s7,
    sc_hi.s8, sc_hi.s9, sc_hi.sa, sc_hi.sb, sc_hi.sc, sc_hi.sd, sc_hi.se, sc_hi.sf,
  };
  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

#define M5_W2_LOAD_RAW(R) const uint hp##R = h##R##u[b * 16u + lane];
#define M5_W2_UNPACK_H(R)                                                               \
  const float he##R = 16384.0f * bf16f((ushort)(hp##R & 0xFFFFu));                      \
  const float ho##R = 16384.0f * bf16f((ushort)(hp##R >> 16));
#define M5_W2_ACC_ROW(R, J)                                                             \
  blk##R = fma(we, sub_group_broadcast(he##R, J), blk##R);                              \
  blk##R = fma(wo, sub_group_broadcast(ho##R, J), blk##R);
#define M5_W2_APPLY(BYTE, J, BODY)                                                      \
  {                                                                                     \
    const float we = e2m1_lo_h14(BYTE);                                                 \
    const float wo = e2m1_hi_h14(BYTE);                                                 \
    BODY(J)                                                                             \
  }
#define M5_W2_B(BY, J, BODY) if ((mask >> (J)) & 1u) M5_W2_APPLY(BY, J, BODY)
#define M5_W2_LOOP(DECL_U, LOAD_RAW, NZ_EXPR, UNPACK_H, DECL_BLK, BODY, ACC_P)          \
  {                                                                                     \
    DECL_U                                                                              \
    for (uint b = b_start; b < b_end; ++b) {                                            \
      LOAD_RAW                                                                          \
      uint mask = sub_group_reduce_add(((NZ_EXPR) & 0x7FFF7FFFu) ? (1u << lane) : 0u);  \
      if (mask == 0u) continue;                                                         \
      UNPACK_H                                                                          \
      __global const uchar* qb = q_tile + (size_t)b * 256;                              \
      const float sc = ue8m0_f32(sc_arr[b - b_start]);                                  \
      DECL_BLK                                                                          \
      if (popcount(mask) >= 4u) {                                                       \
        const uchar16 qv = intel_sub_group_block_read_uc16(qb);                         \
        M5_W2_B(qv.s0, 0, BODY)  M5_W2_B(qv.s1, 1, BODY)                                \
        M5_W2_B(qv.s2, 2, BODY)  M5_W2_B(qv.s3, 3, BODY)                                \
        M5_W2_B(qv.s4, 4, BODY)  M5_W2_B(qv.s5, 5, BODY)                                \
        M5_W2_B(qv.s6, 6, BODY)  M5_W2_B(qv.s7, 7, BODY)                                \
        M5_W2_B(qv.s8, 8, BODY)  M5_W2_B(qv.s9, 9, BODY)                                \
        M5_W2_B(qv.sa, 10, BODY) M5_W2_B(qv.sb, 11, BODY)                               \
        M5_W2_B(qv.sc, 12, BODY) M5_W2_B(qv.sd, 13, BODY)                               \
        M5_W2_B(qv.se, 14, BODY) M5_W2_B(qv.sf, 15, BODY)                               \
      } else {                                                                          \
        while (mask) {                                                                  \
          const uint j = ctz16(mask);                                                   \
          mask &= mask - 1u;                                                            \
          const uchar byte = qb[j * 16 + lane];                                         \
          M5_W2_APPLY(byte, j, BODY)                                                    \
        }                                                                               \
      }                                                                                 \
      ACC_P                                                                             \
    }                                                                                   \
  }
#define M5_W2_B1(J) M5_W2_ACC_ROW(0, J)
#define M5_W2_B2(J) M5_W2_B1(J) M5_W2_ACC_ROW(1, J)
#define M5_W2_B3(J) M5_W2_B2(J) M5_W2_ACC_ROW(2, J)
#define M5_W2_B4(J) M5_W2_B3(J) M5_W2_ACC_ROW(3, J)

  if (cnt == 1u) {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;,
               M5_W2_LOAD_RAW(0), hp0, M5_W2_UNPACK_H(0),
               float blk0 = 0.0f;, M5_W2_B1,
               p0 = fma(blk0, sc, p0);)
  } else if (cnt == 2u) {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;
               __global const uint* h1u = (__global const uint*)h1p;,
               M5_W2_LOAD_RAW(0) M5_W2_LOAD_RAW(1), hp0 | hp1,
               M5_W2_UNPACK_H(0) M5_W2_UNPACK_H(1),
               float blk0 = 0.0f; float blk1 = 0.0f;, M5_W2_B2,
               p0 = fma(blk0, sc, p0); p1 = fma(blk1, sc, p1);)
  } else if (cnt == 3u) {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;
               __global const uint* h1u = (__global const uint*)h1p;
               __global const uint* h2u = (__global const uint*)h2p;,
               M5_W2_LOAD_RAW(0) M5_W2_LOAD_RAW(1) M5_W2_LOAD_RAW(2), hp0 | hp1 | hp2,
               M5_W2_UNPACK_H(0) M5_W2_UNPACK_H(1) M5_W2_UNPACK_H(2),
               float blk0 = 0.0f; float blk1 = 0.0f; float blk2 = 0.0f;, M5_W2_B3,
               p0 = fma(blk0, sc, p0); p1 = fma(blk1, sc, p1); p2 = fma(blk2, sc, p2);)
  } else {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;
               __global const uint* h1u = (__global const uint*)h1p;
               __global const uint* h2u = (__global const uint*)h2p;
               __global const uint* h3u = (__global const uint*)h3p;,
               M5_W2_LOAD_RAW(0) M5_W2_LOAD_RAW(1) M5_W2_LOAD_RAW(2) M5_W2_LOAD_RAW(3),
               hp0 | hp1 | hp2 | hp3,
               M5_W2_UNPACK_H(0) M5_W2_UNPACK_H(1) M5_W2_UNPACK_H(2) M5_W2_UNPACK_H(3),
               float blk0 = 0.0f; float blk1 = 0.0f; float blk2 = 0.0f; float blk3 = 0.0f;, M5_W2_B4,
               p0 = fma(blk0, sc, p0); p1 = fma(blk1, sc, p1); p2 = fma(blk2, sc, p2); p3 = fma(blk3, sc, p3);)
  }
#undef M5_W2_B4
#undef M5_W2_B3
#undef M5_W2_B2
#undef M5_W2_B1
#undef M5_W2_LOOP
#undef M5_W2_B
#undef M5_W2_APPLY
#undef M5_W2_ACC_ROW
#undef M5_W2_UNPACK_H
#undef M5_W2_LOAD_RAW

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
