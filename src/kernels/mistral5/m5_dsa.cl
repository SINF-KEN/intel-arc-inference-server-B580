// m5_dsa.cl - Mistral 5 DSA Sparse MQA attention + Lightning Indexer kernels:
//   - m5_dsa_layernorm: standard mean-subtracted LayerNorm (q_input_norm D=3072)
//   - m5_dsa_idx_k_store: LayerNorm(128) + append indexer K into k_cache[pos]
//   - m5_dsa_kv_store: append MQA K & V (256 each) into kv_cache[pos]
//   - m5_dsa_idx_score: compute causal indexer scores for pos >= 2048
//   - m5_dsa_attn: MQA (16 Q heads, 1 KV head, head_dim=256, NoPE, scale=1/16),
//     dense over 0..seq_len-1 when seq_len <= 2048, sparse over topk_ids otherwise.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#include "bf16.h"

#define DSA_Q_HEADS 16
#define DSA_HEAD_DIM 256
#define DSA_IDX_HEADS 4
#define DSA_IDX_DIM 128

// Standard mean-subtracted LayerNorm: (x - mean) / sqrt(var + eps) * w + b.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_dsa_layernorm(__global const ushort* restrict x_in,
                               __global const ushort* restrict w,
                               __global const ushort* restrict b,
                               __global ushort* restrict out,
                               uint D,
                               float eps) {
  x_in += get_group_id(1) * D;
  out += get_group_id(1) * D;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  __local float sg_s[16];
  __local float sg_s2[16];

  float s = 0.0f;
  for (uint i = lid; i < D; i += 256) s += bf16f(x_in[i]);
  s = sub_group_reduce_add(s);
  if (lane == 0) sg_s[sgid] = s;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    float tot = sub_group_reduce_add(sg_s[lane]);
    if (lane == 0) sg_s[0] = tot / (float)D;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float mean = sg_s[0];

  float ss = 0.0f;
  for (uint i = lid; i < D; i += 256) {
    float d = bf16f(x_in[i]) - mean;
    ss += d * d;
  }
  ss = sub_group_reduce_add(ss);
  if (lane == 0) sg_s2[sgid] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    float tot = sub_group_reduce_add(sg_s2[lane]);
    if (lane == 0) sg_s2[0] = rsqrt(tot / (float)D + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv_std = sg_s2[0];

  for (uint i = lid; i < D; i += 256) {
    float y = (bf16f(x_in[i]) - mean) * inv_std * bf16f(w[i]) + bf16f(b[i]);
    out[i] = rne_bf16(y);
  }
}

// LayerNorm(128, eps=1e-6) on raw fp32 indexer k [128] -> write bf16 into k_cache[pos].
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(128, 1, 1)))
__kernel void m5_dsa_idx_k_store(__global const float* restrict k_raw,
                                 __global const ushort* restrict w,
                                 __global const ushort* restrict b,
                                 __global ushort* restrict k_cache,
                                 uint pos,
                                 float eps) {
  pos += get_group_id(1);
  k_raw += get_group_id(1) * DSA_IDX_DIM;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  __local float sg_s[8];

  const float v = bf16f(rne_bf16(k_raw[lid]));
  float s = sub_group_reduce_add(v);
  if (lane == 0) sg_s[sgid] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float mean = (sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3] + sg_s[4] + sg_s[5] + sg_s[6] + sg_s[7]) * (1.0f / 128.0f);

  barrier(CLK_LOCAL_MEM_FENCE);
  const float d = v - mean;
  float ss = sub_group_reduce_add(d * d);
  if (lane == 0) sg_s[sgid] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float var = (sg_s[0] + sg_s[1] + sg_s[2] + sg_s[3] + sg_s[4] + sg_s[5] + sg_s[6] + sg_s[7]) * (1.0f / 128.0f);
  const float inv_std = rsqrt(var + eps);

  const float y = d * inv_std * bf16f(w[lid]) + bf16f(b[lid]);
  k_cache[(size_t)pos * DSA_IDX_DIM + lid] = rne_bf16(y);
}

// Store MQA K (qkv[4096..4352)) and V (qkv[4352..4608)) into kv_cache[pos][0..512).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_dsa_kv_store(__global const float* restrict qkv,
                              __global ushort* restrict kv_cache,
                              uint pos) {
  pos += get_group_id(1);
  qkv += get_group_id(1) * 4608;
  const uint i = get_local_id(0);
  __global ushort* dst = kv_cache + (size_t)pos * 512;
  dst[i] = rne_bf16(qkv[4096 + i]);
  dst[256 + i] = rne_bf16(qkv[4352 + i]);
}

// Compute indexer scores for all causal positions s in [0, seq_len + row):
//   score[s] = sum_{h=0..3} (w_idx[h] * weights_scale) * max(0, dot(q_idx[h], k_cache[s]))
// Grid: (ceil((seq_len + rows - 1) / 16), rows, 1), WG: (256, 1, 1) -> 16 subgroups, 1 position per subgroup!
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_dsa_idx_score(__global const float* restrict q_idx,
                               __global const float* restrict w_idx,
                               __global const ushort* restrict k_cache,
                               __global float* restrict scores,
                               uint seq_len,
                               uint score_stride) {
  const uint row = get_group_id(1);
  const uint row_len = seq_len + row;
  q_idx += (size_t)row * (DSA_IDX_HEADS * DSA_IDX_DIM);
  w_idx += (size_t)row * DSA_IDX_HEADS;
  scores += (size_t)row * score_stride;
  const uint sgid = get_local_id(0) >> 4;
  const uint lane = get_local_id(0) & 15;
  const uint pos = get_group_id(0) * 16 + sgid;
  if (pos >= row_len) return;

  // weights_scale = 128^-0.5 * 4^-0.5 = 1 / sqrt(512)
  const float wscale = 0.04419417382415922f;
  __global const ushort* kr = k_cache + (size_t)pos * DSA_IDX_DIM;

  float k_reg[8];
#pragma unroll
  for (uint j = 0; j < 8; ++j) k_reg[j] = bf16f(kr[j * 16 + lane]);

  float total = 0.0f;
  for (uint h = 0; h < DSA_IDX_HEADS; ++h) {
    __global const float* qr = q_idx + h * DSA_IDX_DIM;
    float dot = 0.0f;
#pragma unroll
    for (uint j = 0; j < 8; ++j) {
      dot = fma(bf16f(rne_bf16(qr[j * 16 + lane])), k_reg[j], dot);
    }
    dot = sub_group_reduce_add(dot);
    const float w = bf16f(rne_bf16(w_idx[h])) * wscale;
    if (dot > 0.0f) total += w * dot;
  }
  if (lane == 0) scores[pos] = total;
}

// Sparse / Dense MQA Attention (16 Q heads, 1 KV head, head_dim=256, NoPE, scale=1/16).
// Grid: (16, 1, 1) — one work-group per Q head h in 0..15.
// WG: (256, 1, 1) — 16 subgroups x 16 lanes.
// Subgroup sgid strides positions t = sgid, sgid+16, ...
// Lane l holds dims 16*j + l for j = 0..15 (256 dims total per subgroup).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_dsa_attn(__global const float* restrict qkv,
                          __global const ushort* restrict kv_cache,
                          __global const int* restrict topk_ids,
                          __global ushort* restrict out,
                          uint count,
                          uint use_sparse) {
  qkv += get_group_id(1) * 4608;
  out += get_group_id(1) * 4096;
  if (use_sparse) topk_ids += (size_t)get_group_id(1) * count;
  else count += get_group_id(1);
  const uint h = get_group_id(0);
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  const float scale = 0.0625f;   // 1 / sqrt(256)

  __global const float* qr = qkv + h * DSA_HEAD_DIM;
  float q[16];
  float o[16];
#pragma unroll
  for (uint j = 0; j < 16; ++j) {
    q[j] = bf16f(rne_bf16(qr[j * 16 + lane])) * scale;
    o[j] = 0.0f;
  }

  float m_cur = -INFINITY;
  float l_cur = 0.0f;

  for (uint idx = sgid; idx < count; idx += 16) {
    const int s = use_sparse ? topk_ids[idx] : (int)idx;
    if (s < 0) continue;
    __global const ushort* row = kv_cache + (size_t)s * 512;

    float dot = 0.0f;
#pragma unroll
    for (uint j = 0; j < 16; ++j) {
      dot = fma(q[j], bf16f(row[j * 16 + lane]), dot);
    }
    dot = sub_group_reduce_add(dot);

    const float m_new = fmax(m_cur, dot);
    const float alpha = (m_cur == -INFINITY) ? 0.0f : exp(m_cur - m_new);
    const float p = exp(dot - m_new);
    l_cur = l_cur * alpha + p;
    m_cur = m_new;

    __global const ushort* vrow = row + 256;
#pragma unroll
    for (uint j = 0; j < 16; ++j) {
      o[j] = fma(p, bf16f(vrow[j * 16 + lane]), o[j] * alpha);
    }
  }

  // Merge the 16 subgroups' online softmax states in SLM
  __local float sm_m[16];
  __local float sm_l[16];
  __local float sm_o[16][256];

  if (lane == 0) {
    sm_m[sgid] = m_cur;
    sm_l[sgid] = l_cur;
  }
#pragma unroll
  for (uint j = 0; j < 16; ++j) sm_o[sgid][j * 16 + lane] = o[j];
  barrier(CLK_LOCAL_MEM_FENCE);

  // Thread lid owns output dim lid (0..255)
  float m_all = -INFINITY;
  for (uint s = 0; s < 16; ++s) m_all = fmax(m_all, sm_m[s]);

  float l_all = 0.0f;
  float o_all = 0.0f;
  for (uint s = 0; s < 16; ++s) {
    if (sm_l[s] > 0.0f) {
      const float w = exp(sm_m[s] - m_all);
      l_all += sm_l[s] * w;
      o_all += sm_o[s][lid] * w;
    }
  }
  out[h * DSA_HEAD_DIM + lid] = rne_bf16(l_all > 0.0f ? (o_all / l_all) : 0.0f);
}
