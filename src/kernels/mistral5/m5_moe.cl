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

inline uint ctz32(uint m) {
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
                       uint score_space,
                       __global const int* restrict slot_map,
                       __global uint* restrict num_batches,
                       __global uint* restrict batch_vslot,
                       __global uint* restrict batch_cnt,
                       __global uint* restrict batch_rs,
                       uint emit_union) {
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
    uint nb = 0u;
    for (uint k = 0; k < M5_TOPK; ++k) {
      const uint wid = winners[k];
      topk_ids[k] = wid;
      topk_w[k] = sm_sig[wid] * inv;
      if (emit_union) {
        const int vslot = slot_map[wid];
        if (vslot >= 0) {
          batch_vslot[nb] = (uint)vslot;
          batch_cnt[nb] = 1u;
          batch_rs[nb * 4u] = k;
          ++nb;
        }
      }
    }
    if (emit_union) num_batches[0] = nb;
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
// Also emits compact per-block 16-bit non-zero pair masks `batch_nz_mask[bi][128]` (zero atomics!)
// so W2 skips empty 32-neuron blocks without touching h_buf.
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
                                       float clamp_scale,
                                       __global ushort* restrict batch_nz_mask) {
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
  __global const uchar* s_base = base + M5_W1_Q_BYTES;
  const uint w1_nt_stride = M5_INTER >> 4;
#define M5_W1_TIDX(B) ((((B) >> 2) * w1_nt_stride + nt) * 4u + ((B) & 3u))

  float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
  uchar16 q_cur = intel_sub_group_block_read_uc16(base + (size_t)M5_W1_TIDX(0u) * 256u);
  uchar sc_cur = s_base[(size_t)M5_W1_TIDX(0u) * 16u + lane];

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
    const float sc = ue8m0_f32(sc_cur);                                                 \
    if (b + 1 < 24) {                                                                   \
      const size_t ntidx = (size_t)M5_W1_TIDX(b + 1);                                   \
      q_cur = intel_sub_group_block_read_uc16(base + ntidx * 256u);                     \
      sc_cur = s_base[ntidx * 16u + lane];                                              \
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
#undef M5_W1_TIDX

  const float clamp_bf16 = bf16f(rne_bf16(clamp_scale));
  const ushort clamp_sq_h = rne_bf16(clamp_bf16 * clamp_bf16);
  const float inv_clamp = 1.0f / clamp_scale;
#define M5_STORE_ACT(SUM, RS, OUT_VAR)                                                            \
  do {                                                                                            \
    ushort out_h = (ushort)0;                                                                     \
    if ((SUM) > 0.0f) {                                                                           \
      const float sc_v = (SUM) * inv_clamp;                                                       \
      if (sc_v >= 5.5f && clamp_scale == clamp_bf16) {                                            \
        out_h = clamp_sq_h;                                                                       \
      } else {                                                                                    \
        const float c = bf16f(rne_bf16(clamp_scale * tanh(sc_v)));                                \
        if (c > 0.0f) out_h = rne_bf16(c * c);                                                    \
      }                                                                                           \
    }                                                                                             \
    (OUT_VAR) = out_h;                                                                            \
    const uint r = (RS) >> 4;                                                                     \
    const uint sl = (RS) & 15u;                                                                   \
    h_buf[((size_t)r * M5_TOPK + sl) * M5_INTER + n] = out_h;                                     \
  } while (0)

  ushort oh0 = (ushort)0, oh1 = (ushort)0, oh2 = (ushort)0, oh3 = (ushort)0;
  M5_STORE_ACT(s0, rs0, oh0);
  if (cnt > 1u) M5_STORE_ACT(s1, rs1, oh1);
  if (cnt > 2u) M5_STORE_ACT(s2, rs2, oh2);
  if (cnt > 3u) M5_STORE_ACT(s3, rs3, oh3);
#undef M5_STORE_ACT

  // Pack 16-bit non-zero pair masks for the two 32-neuron W2 blocks owned by this WG (zero atomics).
  const uint nz = ((uint)(oh0 | oh1 | oh2 | oh3) & 0x7FFFu) != 0u ? 1u : 0u;
  const uint pair_nz = nz | intel_sub_group_shuffle_xor(nz, 1u);
  const uint half_mask = sub_group_reduce_add(((lane & 1u) == 0u && pair_nz != 0u) ? (1u << (lane >> 1)) : 0u);
  __local uint sm_mask[4];
  if (lane == 0u) sm_mask[sgid] = half_mask;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid == 0u) batch_nz_mask[(size_t)bi * 128u + 2u * get_group_id(0)] = (ushort)(sm_mask[0] | (sm_mask[1] << 8));
  if (lid == 1u) batch_nz_mask[(size_t)bi * 128u + 2u * get_group_id(0) + 1u] = (ushort)(sm_mask[2] | (sm_mask[3] << 8));
}

// Parallel batched VRAM MXFP4 W2: consumes compact batch_nz_mask from W1 to skip all empty
// 32-neuron blocks without touching h_buf, reading N-major W2 tiles ([nt][b]) with 256B coalesced
// hardware block I/O.
// Grid: (48, rows * 10, 1), WG: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_mxfp4_expert_w2_union(__global const ushort* restrict h_buf,
                                       __global const uint* restrict num_batches,
                                       __global const uint* restrict batch_vslot,
                                       __global const uint* restrict batch_cnt,
                                       __global const uint* restrict batch_rs,
                                       __global const uchar* restrict vram_pool,
                                       __global float* restrict y_part,
                                       __global const ushort* restrict batch_nz_mask) {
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
  const uint lane = lid & 15u;
  const uint nt = get_group_id(0);
  const uint n = nt * 16u + lane;

  const uint b_start = sgid * 32u;
  const ushort2 m2 = intel_sub_group_block_read_us2(batch_nz_mask + (size_t)bi * 128u + b_start);
  uint act = sub_group_reduce_add((m2.s0 ? (1u << lane) : 0u) | (m2.s1 ? (1u << (16u + lane)) : 0u));

  const size_t w2_q_off = (size_t)M5_W1_Q_BYTES + M5_W1_S_BYTES;
  const size_t w2_s_off = w2_q_off + M5_W2_Q_BYTES;
  __global const uchar* base = vram_pool + (size_t)vslot * M5_EXP_BYTES;
  __global const uchar* q_tile = base + w2_q_off + (size_t)nt * 128u * 256u;
  __global const uchar* s_tile = base + w2_s_off + (size_t)nt * 128u * 16u;

  const size_t idx0 = (size_t)(rs0 >> 4) * M5_TOPK + (rs0 & 15u);
  const size_t idx1 = (size_t)(rs1 >> 4) * M5_TOPK + (rs1 & 15u);
  const size_t idx2 = (size_t)(rs2 >> 4) * M5_TOPK + (rs2 & 15u);
  const size_t idx3 = (size_t)(rs3 >> 4) * M5_TOPK + (rs3 & 15u);

  __global const ushort* h0p = h_buf + idx0 * M5_INTER;
  __global const ushort* h1p = h_buf + idx1 * M5_INTER;
  __global const ushort* h2p = h_buf + idx2 * M5_INTER;
  __global const ushort* h3p = h_buf + idx3 * M5_INTER;

  float p0 = 0.0f, p1 = 0.0f, p2 = 0.0f, p3 = 0.0f;

#define M5_W2_LOAD_RAW(R) const uint hp##R = intel_sub_group_block_read(h##R##u + b * 16u);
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
#define M5_W2_LOOP(DECL_U, LOAD_RAW, UNPACK_H, DECL_BLK, BODY, ACC_P)                   \
  DECL_U                                                                                \
  while (act != 0u) {                                                                   \
    const uint rel = ctz32(act);                                                        \
    act &= act - 1u;                                                                    \
    const uint b = b_start + rel;                                                       \
    const uint mask =                                                                   \
        (rel < 16u) ? (uint)sub_group_broadcast(m2.s0, rel) : (uint)sub_group_broadcast(m2.s1, rel - 16u); \
    LOAD_RAW                                                                            \
    const uchar16 qv = intel_sub_group_block_read_uc16(q_tile + (size_t)b * 256u);      \
    const float sc = ue8m0_f32(intel_sub_group_block_read_uc(s_tile + (size_t)b * 16u)); \
    UNPACK_H                                                                            \
    DECL_BLK                                                                            \
    M5_W2_B(qv.s0, 0, BODY)  M5_W2_B(qv.s1, 1, BODY)                                    \
    M5_W2_B(qv.s2, 2, BODY)  M5_W2_B(qv.s3, 3, BODY)                                    \
    M5_W2_B(qv.s4, 4, BODY)  M5_W2_B(qv.s5, 5, BODY)                                    \
    M5_W2_B(qv.s6, 6, BODY)  M5_W2_B(qv.s7, 7, BODY)                                    \
    M5_W2_B(qv.s8, 8, BODY)  M5_W2_B(qv.s9, 9, BODY)                                    \
    M5_W2_B(qv.sa, 10, BODY) M5_W2_B(qv.sb, 11, BODY)                                   \
    M5_W2_B(qv.sc, 12, BODY) M5_W2_B(qv.sd, 13, BODY)                                   \
    M5_W2_B(qv.se, 14, BODY) M5_W2_B(qv.sf, 15, BODY)                                   \
    ACC_P                                                                               \
  }
#define M5_W2_B1(J) M5_W2_ACC_ROW(0, J)
#define M5_W2_B2(J) M5_W2_B1(J) M5_W2_ACC_ROW(1, J)
#define M5_W2_B3(J) M5_W2_B2(J) M5_W2_ACC_ROW(2, J)
#define M5_W2_B4(J) M5_W2_B3(J) M5_W2_ACC_ROW(3, J)

  if (cnt == 1u) {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;,
               M5_W2_LOAD_RAW(0), M5_W2_UNPACK_H(0),
               float blk0 = 0.0f;, M5_W2_B1,
               p0 = fma(blk0, sc, p0);)
  } else if (cnt == 2u) {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;
               __global const uint* h1u = (__global const uint*)h1p;,
               M5_W2_LOAD_RAW(0) M5_W2_LOAD_RAW(1), M5_W2_UNPACK_H(0) M5_W2_UNPACK_H(1),
               float blk0 = 0.0f; float blk1 = 0.0f;, M5_W2_B2,
               p0 = fma(blk0, sc, p0); p1 = fma(blk1, sc, p1);)
  } else if (cnt == 3u) {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;
               __global const uint* h1u = (__global const uint*)h1p;
               __global const uint* h2u = (__global const uint*)h2p;,
               M5_W2_LOAD_RAW(0) M5_W2_LOAD_RAW(1) M5_W2_LOAD_RAW(2),
               M5_W2_UNPACK_H(0) M5_W2_UNPACK_H(1) M5_W2_UNPACK_H(2),
               float blk0 = 0.0f; float blk1 = 0.0f; float blk2 = 0.0f;, M5_W2_B3,
               p0 = fma(blk0, sc, p0); p1 = fma(blk1, sc, p1); p2 = fma(blk2, sc, p2);)
  } else {
    M5_W2_LOOP(__global const uint* h0u = (__global const uint*)h0p;
               __global const uint* h1u = (__global const uint*)h1p;
               __global const uint* h2u = (__global const uint*)h2p;
               __global const uint* h3u = (__global const uint*)h3p;,
               M5_W2_LOAD_RAW(0) M5_W2_LOAD_RAW(1) M5_W2_LOAD_RAW(2) M5_W2_LOAD_RAW(3),
               M5_W2_UNPACK_H(0) M5_W2_UNPACK_H(1) M5_W2_UNPACK_H(2) M5_W2_UNPACK_H(3),
               float blk0 = 0.0f; float blk1 = 0.0f; float blk2 = 0.0f; float blk3 = 0.0f;, M5_W2_B4,
               p0 = fma(blk0, sc, p0); p1 = fma(blk1, sc, p1); p2 = fma(blk2, sc, p2); p3 = fma(blk3, sc, p3);)
  }
#undef M5_W2_B4
#undef M5_W2_B3
#undef M5_W2_B2
#undef M5_W2_B1
#undef M5_W2_LOOP
#undef M5_W2_MASK_OF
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

// Swizzles one native MXFP4 expert (3,342,336 B) on GPU from any CPU M5HostExpertStore layout
// into the coalesced subgroup-16 VRAM pool layout (bitwise identical to cpu::swizzle_vram_mxfp4_expert):
//   layout_flags bit 0: w1_paired (CPU pair_w1_mxfp4 4-row paired layout)
//   layout_flags bit 1: w2_transposed (CPU transpose_w2_mxfp4 K-outer sparse layout)
// Grid: (2304, 1, 1), WG: (64, 1, 1) -> 9,216 subgroups (6,144 W1 tiles + 3,072 W2 tile pairs).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_swizzle_expert_gpu(__global const uchar* restrict src,
                                    __global uchar* restrict dst,
                                    uint layout_flags) {
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15u;
  const uint sg_global = get_group_id(0) * 4u + sgid;
  __local uchar sm[4][16][17];

  if (sg_global < 6144u) {
    const uint nt = sg_global / 24u;
    const uint b = sg_global - nt * 24u;
    const size_t tidx = ((size_t)(b >> 2) * 256u + nt) * 4u + (b & 3u);
    __global const uchar* w1_q_src = src;
    __global const uchar* w1_s_src = src + M5_W1_Q_BYTES;
    __global uchar* w1_q_dst = dst;
    __global uchar* w1_s_dst = dst + M5_W1_Q_BYTES;

    w1_s_dst[tidx * 16u + lane] = w1_s_src[(size_t)(nt * 16u + lane) * 24u + b];

    if (layout_flags & 1u) {
      for (uint g = 0; g < 4u; ++g) {
        __global const uchar* p = w1_q_src + (size_t)(nt * 4u + g) * 1536u + (size_t)b * 64u;
        const uchar2 eo0 = vload2(lane, p);
        sm[sgid][lane][g * 4u + 0u] = (uchar)((eo0.s0 & 0x0Fu) | ((eo0.s1 & 0x0Fu) << 4));
        sm[sgid][lane][g * 4u + 1u] = (uchar)((eo0.s0 >> 4) | (eo0.s1 & 0xF0u));
        const uchar2 eo1 = vload2(lane, p + 32u);
        sm[sgid][lane][g * 4u + 2u] = (uchar)((eo1.s0 & 0x0Fu) | ((eo1.s1 & 0x0Fu) << 4));
        sm[sgid][lane][g * 4u + 3u] = (uchar)((eo1.s0 >> 4) | (eo1.s1 & 0xF0u));
      }
    } else {
      for (uint r = 0; r < 16u; ++r) {
        sm[sgid][lane][r] = w1_q_src[(size_t)(nt * 16u + r) * 384u + (size_t)b * 16u + lane];
      }
    }
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);
    const uchar16 qout = (uchar16)(
        sm[sgid][0][lane],  sm[sgid][1][lane],  sm[sgid][2][lane],  sm[sgid][3][lane],
        sm[sgid][4][lane],  sm[sgid][5][lane],  sm[sgid][6][lane],  sm[sgid][7][lane],
        sm[sgid][8][lane],  sm[sgid][9][lane],  sm[sgid][10][lane], sm[sgid][11][lane],
        sm[sgid][12][lane], sm[sgid][13][lane], sm[sgid][14][lane], sm[sgid][15][lane]);
    intel_sub_group_block_write_uc16(w1_q_dst + tidx * 256u, qout);
  } else {
    // 24 tile pairs (jb in 0..23) x 128 K-blocks (b in 0..127) = 3,072 subgroups.
    // Reading each transposed W2 byte once for both (2*jb, 2*jb+1) halves W2 read traffic.
    const uint w2p = sg_global - 6144u;
    const uint jb = w2p / 128u;
    const uint b = w2p - jb * 128u;
    const uint nt_lo = 2u * jb;
    const uint nt_hi = nt_lo + 1u;
    const size_t tidx_lo = (size_t)nt_lo * 128u + b;
    const size_t tidx_hi = (size_t)nt_hi * 128u + b;
    const size_t w2_q_off = (size_t)M5_W1_Q_BYTES + M5_W1_S_BYTES;
    const size_t w2_s_off = w2_q_off + M5_W2_Q_BYTES;
    __global const uchar* w2_q_src = src + w2_q_off;
    __global const uchar* w2_s_src = src + w2_s_off;
    __global uchar* w2_q_dst = dst + w2_q_off;
    __global uchar* w2_s_dst = dst + w2_s_off;

    if (layout_flags & 2u) {
      w2_s_dst[tidx_lo * 16u + lane] = w2_s_src[(size_t)b * 768u + nt_lo * 16u + lane];
      w2_s_dst[tidx_hi * 16u + lane] = w2_s_src[(size_t)b * 768u + nt_hi * 16u + lane];
      uchar16 qlo, qhi;
      __global const uchar* sp = w2_q_src + (size_t)(b * 32u) * 384u + jb * 16u;
#define M5_SWIZ_W2_PAIR(KB, S)                                                                    \
      {                                                                                           \
        const uchar ev = intel_sub_group_block_read_uc(sp + (size_t)(2u * (KB)) * 384u);          \
        const uchar od = intel_sub_group_block_read_uc(sp + (size_t)(2u * (KB) + 1u) * 384u);     \
        qlo.S = (uchar)((ev & 0x0Fu) | ((od & 0x0Fu) << 4));                                      \
        qhi.S = (uchar)((ev >> 4) | (od & 0xF0u));                                                \
      }
      M5_SWIZ_W2_PAIR(0, s0)  M5_SWIZ_W2_PAIR(1, s1)  M5_SWIZ_W2_PAIR(2, s2)  M5_SWIZ_W2_PAIR(3, s3)
      M5_SWIZ_W2_PAIR(4, s4)  M5_SWIZ_W2_PAIR(5, s5)  M5_SWIZ_W2_PAIR(6, s6)  M5_SWIZ_W2_PAIR(7, s7)
      M5_SWIZ_W2_PAIR(8, s8)  M5_SWIZ_W2_PAIR(9, s9)  M5_SWIZ_W2_PAIR(10, sa) M5_SWIZ_W2_PAIR(11, sb)
      M5_SWIZ_W2_PAIR(12, sc) M5_SWIZ_W2_PAIR(13, sd) M5_SWIZ_W2_PAIR(14, se) M5_SWIZ_W2_PAIR(15, sf)
#undef M5_SWIZ_W2_PAIR
      intel_sub_group_block_write_uc16(w2_q_dst + tidx_lo * 256u, qlo);
      intel_sub_group_block_write_uc16(w2_q_dst + tidx_hi * 256u, qhi);
    } else {
      for (uint hi = 0; hi < 2u; ++hi) {
        const uint nt = nt_lo + hi;
        const size_t tidx = (size_t)nt * 128u + b;
        w2_s_dst[tidx * 16u + lane] = w2_s_src[(size_t)(nt * 16u + lane) * 128u + b];
        for (uint r = 0; r < 16u; ++r) {
          sm[sgid][lane][r] = w2_q_src[(size_t)(nt * 16u + r) * 2048u + (size_t)b * 16u + lane];
        }
        sub_group_barrier(CLK_LOCAL_MEM_FENCE);
        const uchar16 qout = (uchar16)(
            sm[sgid][0][lane],  sm[sgid][1][lane],  sm[sgid][2][lane],  sm[sgid][3][lane],
            sm[sgid][4][lane],  sm[sgid][5][lane],  sm[sgid][6][lane],  sm[sgid][7][lane],
            sm[sgid][8][lane],  sm[sgid][9][lane],  sm[sgid][10][lane], sm[sgid][11][lane],
            sm[sgid][12][lane], sm[sgid][13][lane], sm[sgid][14][lane], sm[sgid][15][lane]);
        intel_sub_group_block_write_uc16(w2_q_dst + tidx * 256u, qout);
        if (hi == 0u) sub_group_barrier(CLK_LOCAL_MEM_FENCE);
      }
    }
  }
}

// Inverse of m5_swizzle_expert_gpu: converts one GPU-swizzled VRAM expert (3,342,336 B) directly
// into CPU M5HostExpertStore TransposedW2 (w1_paired_out=0) or PairedW1TransposedW2 (w1_paired_out=1)
// layout so evicted VRAM experts demote cleanly back into Host RAM with zero CPU transpose/packing.
// Grid: (2304, 1, 1), WG: (64, 1, 1) -> 9,216 subgroups (6,144 W1 tiles + 3,072 W2 tile pairs).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_unswizzle_expert_gpu(__global const uchar* restrict src,
                                      __global uchar* restrict dst,
                                      uint w1_paired_out) {
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15u;
  const uint sg_global = get_group_id(0) * 4u + sgid;
  __local uchar sm[4][16][17];

  if (sg_global < 6144u) {
    // W1: N = 4096 (256 tiles), K = 768 (24 blocks)
    const uint nt = sg_global / 24u;
    const uint b = sg_global - nt * 24u;
    const size_t tidx = ((size_t)(b >> 2) * 256u + nt) * 4u + (b & 3u);
    __global const uchar* w1_q_src = src + tidx * 256u;
    __global const uchar* w1_s_src = src + M5_W1_Q_BYTES;
    __global uchar* w1_q_dst = dst;
    __global uchar* w1_s_dst = dst + M5_W1_Q_BYTES;

    w1_s_dst[(size_t)(nt * 16u + lane) * 24u + b] = w1_s_src[tidx * 16u + lane];

    // Load 16x16 tile via single 256B coalesced hardware block read: sm[sgid][lane][j] = raw W1(nt*16+lane, b*16+j)
    const uchar16 qv = intel_sub_group_block_read_uc16(w1_q_src);
    sm[sgid][lane][0]  = qv.s0; sm[sgid][lane][1]  = qv.s1; sm[sgid][lane][2]  = qv.s2; sm[sgid][lane][3]  = qv.s3;
    sm[sgid][lane][4]  = qv.s4; sm[sgid][lane][5]  = qv.s5; sm[sgid][lane][6]  = qv.s6; sm[sgid][lane][7]  = qv.s7;
    sm[sgid][lane][8]  = qv.s8; sm[sgid][lane][9]  = qv.s9; sm[sgid][lane][10] = qv.sa; sm[sgid][lane][11] = qv.sb;
    sm[sgid][lane][12] = qv.sc; sm[sgid][lane][13] = qv.sd; sm[sgid][lane][14] = qv.se; sm[sgid][lane][15] = qv.sf;
    sub_group_barrier(CLK_LOCAL_MEM_FENCE);

    if (w1_paired_out) {
      // Emit CPU pair_w1_mxfp4 layout: 4-row groups (stride 1536), 64 B per (r4, b) block
      for (uint g = 0; g < 4u; ++g) {
        __global uchar* p = w1_q_dst + (size_t)(nt * 4u + g) * 1536u + (size_t)b * 64u;
        const uchar a0 = sm[sgid][g * 4u + 0u][lane];
        const uchar c0 = sm[sgid][g * 4u + 1u][lane];
        const uchar2 eo0 = (uchar2)((uchar)((a0 & 0x0Fu) | ((c0 & 0x0Fu) << 4)),
                                    (uchar)((a0 >> 4) | (c0 & 0xF0u)));
        vstore2(eo0, lane, p);
        const uchar a1 = sm[sgid][g * 4u + 2u][lane];
        const uchar c1 = sm[sgid][g * 4u + 3u][lane];
        const uchar2 eo1 = (uchar2)((uchar)((a1 & 0x0Fu) | ((c1 & 0x0Fu) << 4)),
                                    (uchar)((a1 >> 4) | (c1 & 0xF0u)));
        vstore2(eo1, lane, p + 32u);
      }
    } else {
      // Emit raw row-major W1_Q: [4096][384]
      for (uint r = 0; r < 16u; ++r) {
        w1_q_dst[(size_t)(nt * 16u + r) * 384u + (size_t)b * 16u + lane] = sm[sgid][r][lane];
      }
    }
  } else {
    // W2: 24 tile pairs (jb in 0..23) x 128 K-blocks (b in 0..127) = 3,072 subgroups
    // Directly emits CPU transpose_w2_mxfp4 layout: w2_s_t [128][768], w2_q_t [4096][384].
    const uint w2p = sg_global - 6144u;
    const uint jb = w2p / 128u;
    const uint b = w2p - jb * 128u;
    const size_t tidx_lo = (size_t)(2u * jb) * 128u + b;
    const size_t tidx_hi = (size_t)(2u * jb + 1u) * 128u + b;
    const size_t w2_q_off = (size_t)M5_W1_Q_BYTES + M5_W1_S_BYTES;
    const size_t w2_s_off = w2_q_off + M5_W2_Q_BYTES;
    __global const uchar* q_lo = src + w2_q_off + tidx_lo * 256u;
    __global const uchar* q_hi = src + w2_q_off + tidx_hi * 256u;
    __global const uchar* s_src = src + w2_s_off;
    __global uchar* q_dst = dst + w2_q_off;
    __global uchar* s_dst = dst + w2_s_off;

    s_dst[(size_t)b * 768u + (2u * jb) * 16u + lane] = s_src[tidx_lo * 16u + lane];
    s_dst[(size_t)b * 768u + (2u * jb + 1u) * 16u + lane] = s_src[tidx_hi * 16u + lane];

    const uchar16 qv_lo = intel_sub_group_block_read_uc16(q_lo);
    const uchar16 qv_hi = intel_sub_group_block_read_uc16(q_hi);
    __global uchar* dp = q_dst + (size_t)(b * 32u) * 384u + jb * 16u;
#define M5_UNSWIZ_W2_PAIR(KB, S)                                                                  \
    {                                                                                             \
      const uchar a = qv_lo.S;                                                                    \
      const uchar c = qv_hi.S;                                                                    \
      intel_sub_group_block_write_uc(dp + (size_t)(2u * (KB)) * 384u,                             \
                                     (uchar)((a & 0x0Fu) | ((c & 0x0Fu) << 4)));                  \
      intel_sub_group_block_write_uc(dp + (size_t)(2u * (KB) + 1u) * 384u,                        \
                                     (uchar)((a >> 4) | (c & 0xF0u)));                            \
    }
    M5_UNSWIZ_W2_PAIR(0, s0)  M5_UNSWIZ_W2_PAIR(1, s1)  M5_UNSWIZ_W2_PAIR(2, s2)  M5_UNSWIZ_W2_PAIR(3, s3)
    M5_UNSWIZ_W2_PAIR(4, s4)  M5_UNSWIZ_W2_PAIR(5, s5)  M5_UNSWIZ_W2_PAIR(6, s6)  M5_UNSWIZ_W2_PAIR(7, s7)
    M5_UNSWIZ_W2_PAIR(8, s8)  M5_UNSWIZ_W2_PAIR(9, s9)  M5_UNSWIZ_W2_PAIR(10, sa) M5_UNSWIZ_W2_PAIR(11, sb)
    M5_UNSWIZ_W2_PAIR(12, sc) M5_UNSWIZ_W2_PAIR(13, sd) M5_UNSWIZ_W2_PAIR(14, se) M5_UNSWIZ_W2_PAIR(15, sf)
#undef M5_UNSWIZ_W2_PAIR
  }
}
