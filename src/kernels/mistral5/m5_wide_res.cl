// m5_wide_res.cl - Mistral 5 wide-residual streams (3 streams), RMSNorm,
// clamped squared-ReLU activation, and small glue helpers.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable

#include "bf16.h"

inline float sigmoid_f32(float x) {
  return 1.0f / (1.0f + exp(-x));
}

// Tile embedding x_in [D] across S=3 wide residual streams [3][D].
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_wide_init(__global const ushort* restrict x_in,
                           __global ushort* restrict streams,
                           uint D) {
  x_in += get_group_id(1) * D;
  streams += get_group_id(1) * 3 * D;
  const uint i = get_global_id(0);
  if (i >= D) return;
  const ushort v = x_in[i];
  streams[i] = v;
  streams[D + i] = v;
  streams[2 * D + i] = v;
}

// Read 3 wide residual streams with sigmoid(read_logit[s]), round mix to bf16,
// then apply RMSNorm(eps) with weight `norm_w`.
// Uses SG32 + 256B hardware block I/O (us4) for D == 3072 (matching m5_wide_write_read_norm).
// Grid: (1, rows, 1), WG: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_wide_read_norm(__global const ushort* restrict streams,
                                __global const float* restrict read_logit,
                                __global const ushort* restrict norm_w,
                                __global ushort* restrict out,
                                uint D,
                                float eps) {
  streams += get_group_id(1) * 3u * D;
  out += get_group_id(1) * D;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 5;
  const uint lane = lid & 31u;

  const float r0 = bf16f(rne_bf16(sigmoid_f32(read_logit[0])));
  const float r1 = bf16f(rne_bf16(sigmoid_f32(read_logit[1])));
  const float r2 = bf16f(rne_bf16(sigmoid_f32(read_logit[2])));

  __local float sg_sums[8];
  float4 xc[3];
  float local_ss = 0.0f;
  const uint sg_base = sgid * 384u;
  if (D == 3072u) {
#pragma unroll
    for (uint c = 0; c < 3u; ++c) {
      const uint base = sg_base + c * 128u;
      const ushort4 s0 = intel_sub_group_block_read_us4(streams + base);
      const ushort4 s1 = intel_sub_group_block_read_us4(streams + D + base);
      const ushort4 s2 = intel_sub_group_block_read_us4(streams + 2u * D + base);
      float4 xv;
      xv.s0 = bf16f(rne_bf16(r0 * bf16f(s0.s0) + r1 * bf16f(s1.s0) + r2 * bf16f(s2.s0)));
      xv.s1 = bf16f(rne_bf16(r0 * bf16f(s0.s1) + r1 * bf16f(s1.s1) + r2 * bf16f(s2.s1)));
      xv.s2 = bf16f(rne_bf16(r0 * bf16f(s0.s2) + r1 * bf16f(s1.s2) + r2 * bf16f(s2.s2)));
      xv.s3 = bf16f(rne_bf16(r0 * bf16f(s0.s3) + r1 * bf16f(s1.s3) + r2 * bf16f(s2.s3)));
      local_ss += xv.s0 * xv.s0 + xv.s1 * xv.s1 + xv.s2 * xv.s2 + xv.s3 * xv.s3;
      xc[c] = xv;
    }
  } else {
    for (uint i = lid; i < D; i += 256u) {
      const float x = bf16f(rne_bf16(r0 * bf16f(streams[i]) + r1 * bf16f(streams[D + i]) +
                                     r2 * bf16f(streams[2u * D + i])));
      local_ss += x * x;
    }
  }
  local_ss = sub_group_reduce_add(local_ss);
  if (lane == 0u) sg_sums[sgid] = local_ss;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0u) {
    const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
    const float total_ss = sub_group_reduce_add(v);
    if (lane == 0u) sg_sums[0] = rsqrt(total_ss / (float)D + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv_rms = sg_sums[0];

  if (D == 3072u) {
#pragma unroll
    for (uint c = 0; c < 3u; ++c) {
      const uint base = sg_base + c * 128u;
      const ushort4 nw = intel_sub_group_block_read_us4(norm_w + base);
      ushort4 ov;
      ov.s0 = rne_bf16(xc[c].s0 * inv_rms * bf16f(nw.s0));
      ov.s1 = rne_bf16(xc[c].s1 * inv_rms * bf16f(nw.s1));
      ov.s2 = rne_bf16(xc[c].s2 * inv_rms * bf16f(nw.s2));
      ov.s3 = rne_bf16(xc[c].s3 * inv_rms * bf16f(nw.s3));
      intel_sub_group_block_write_us4(out + base, ov);
    }
  } else {
    for (uint i = lid; i < D; i += 256u) {
      const float x = bf16f(rne_bf16(r0 * bf16f(streams[i]) + r1 * bf16f(streams[D + i]) +
                                     r2 * bf16f(streams[2u * D + i])));
      out[i] = rne_bf16(x * inv_rms * bf16f(norm_w[i]));
    }
  }
}

// Write update (+ optional extra_update) into all 3 wide residual streams:
//   w_s   = 2 * sigmoid(write_logit[s])
//   ret_s = 1 - max_forget * sigmoid(-ret_logit[s])
//   stream[s] = bf16(stream[s] * ret_s + u * w_s)
// `update` and `extra_update` are fp32 GEMV outputs.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_wide_write_f32(__global ushort* restrict streams,
                                __global const float* restrict update,
                                __global const float* restrict extra_update,
                                uint has_extra,
                                __global const float* restrict write_logit,
                                __global const float* restrict ret_logit,
                                uint D,
                                float max_forget) {
  streams += get_group_id(1) * 3 * D;
  update += get_group_id(1) * D;
  extra_update += get_group_id(1) * D;
  const uint i = get_global_id(0);
  if (i >= D) return;
  float u = bf16f(rne_bf16(update[i]));
  if (has_extra) u += bf16f(rne_bf16(extra_update[i]));

  for (uint s = 0; s < 3; ++s) {
    const float w = 2.0f * sigmoid_f32(write_logit[s]);
    const float ret = 1.0f - max_forget * sigmoid_f32(-ret_logit[s]);
    const float cur = bf16f(streams[s * D + i]);
    streams[s * D + i] = rne_bf16(cur * ret + u * w);
  }
}


// Fused attn_wide_write + ffn_read_norm: updates all 3 wide residual streams in registers,
// stores them back, and immediately computes the FFN stream mix + RMSNorm without re-reading
// streams from global memory. Row-independent (bitwise identical across batch sizes M=1..16).
// Grid: (1, rows, 1), WG: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(32)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_wide_write_read_norm(__global ushort* restrict streams,
                                      __global const float* restrict update,
                                      __global const float* restrict write_logit,
                                      __global const float* restrict ret_logit,
                                      __global const float* restrict read_logit,
                                      __global const ushort* restrict norm_w,
                                      __global ushort* restrict out,
                                      uint D,
                                      float max_forget,
                                      float eps) {
  streams += get_group_id(1) * 3 * D;
  update += get_group_id(1) * D;
  out += get_group_id(1) * D;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 5;
  const uint lane = lid & 31;

  const float w0 = 2.0f * sigmoid_f32(write_logit[0]);
  const float w1 = 2.0f * sigmoid_f32(write_logit[1]);
  const float w2 = 2.0f * sigmoid_f32(write_logit[2]);
  const float ret0 = 1.0f - max_forget * sigmoid_f32(-ret_logit[0]);
  const float ret1 = 1.0f - max_forget * sigmoid_f32(-ret_logit[1]);
  const float ret2 = 1.0f - max_forget * sigmoid_f32(-ret_logit[2]);
  const float r0 = bf16f(rne_bf16(sigmoid_f32(read_logit[0])));
  const float r1 = bf16f(rne_bf16(sigmoid_f32(read_logit[1])));
  const float r2 = bf16f(rne_bf16(sigmoid_f32(read_logit[2])));

  __local float sg_sums[8];
  float4 xc[3];
  float local_ss = 0.0f;
  // D = 3072 = 8 subgroups x 3 chunks x 128 elements (256B bf16 / 512B fp32 hardware block I/O).
  const uint sg_base = sgid * 384u;
  if (D == 3072u) {
#pragma unroll
    for (uint c = 0; c < 3; ++c) {
      const uint base = sg_base + c * 128u;
      const float4 uf = as_float4(intel_sub_group_block_read4((__global const uint*)(update + base)));
      const ushort4 s0v = intel_sub_group_block_read_us4(streams + base);
      const ushort4 s1v = intel_sub_group_block_read_us4(streams + D + base);
      const ushort4 s2v = intel_sub_group_block_read_us4(streams + 2u * D + base);
      ushort4 o0, o1, o2;
      float4 xv;
#define M5_WWRN_LANE(F)                                                                  \
      {                                                                                  \
        const float u = bf16f(rne_bf16(uf.F));                                           \
        const ushort b0 = rne_bf16(bf16f(s0v.F) * ret0 + u * w0);                        \
        const ushort b1 = rne_bf16(bf16f(s1v.F) * ret1 + u * w1);                        \
        const ushort b2 = rne_bf16(bf16f(s2v.F) * ret2 + u * w2);                        \
        o0.F = b0; o1.F = b1; o2.F = b2;                                                 \
        const float x = bf16f(rne_bf16(r0 * bf16f(b0) + r1 * bf16f(b1) + r2 * bf16f(b2))); \
        xv.F = x;                                                                        \
        local_ss += x * x;                                                               \
      }
      M5_WWRN_LANE(s0) M5_WWRN_LANE(s1) M5_WWRN_LANE(s2) M5_WWRN_LANE(s3)
#undef M5_WWRN_LANE
      intel_sub_group_block_write_us4(streams + base, o0);
      intel_sub_group_block_write_us4(streams + D + base, o1);
      intel_sub_group_block_write_us4(streams + 2u * D + base, o2);
      xc[c] = xv;
    }
  } else {
    for (uint i = lid; i < D; i += 256u) {
      const float u = bf16f(rne_bf16(update[i]));
      const ushort b0 = rne_bf16(bf16f(streams[i]) * ret0 + u * w0);
      const ushort b1 = rne_bf16(bf16f(streams[D + i]) * ret1 + u * w1);
      const ushort b2 = rne_bf16(bf16f(streams[2u * D + i]) * ret2 + u * w2);
      streams[i] = b0;
      streams[D + i] = b1;
      streams[2u * D + i] = b2;
      const float x = bf16f(rne_bf16(r0 * bf16f(b0) + r1 * bf16f(b1) + r2 * bf16f(b2)));
      local_ss += x * x;
    }
  }
  local_ss = sub_group_reduce_add(local_ss);
  if (lane == 0) sg_sums[sgid] = local_ss;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    const float v = (lane < 8u) ? sg_sums[lane] : 0.0f;
    const float total_ss = sub_group_reduce_add(v);
    if (lane == 0) sg_sums[0] = rsqrt(total_ss / (float)D + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv_rms = sg_sums[0];

  if (D == 3072u) {
#pragma unroll
    for (uint c = 0; c < 3; ++c) {
      const uint base = sg_base + c * 128u;
      const ushort4 nw = intel_sub_group_block_read_us4(norm_w + base);
      ushort4 ov;
      ov.s0 = rne_bf16(xc[c].s0 * inv_rms * bf16f(nw.s0));
      ov.s1 = rne_bf16(xc[c].s1 * inv_rms * bf16f(nw.s1));
      ov.s2 = rne_bf16(xc[c].s2 * inv_rms * bf16f(nw.s2));
      ov.s3 = rne_bf16(xc[c].s3 * inv_rms * bf16f(nw.s3));
      intel_sub_group_block_write_us4(out + base, ov);
    }
  } else {
    for (uint i = lid; i < D; i += 256u) {
      const float x = bf16f(rne_bf16(r0 * bf16f(streams[i]) + r1 * bf16f(streams[D + i]) +
                                     r2 * bf16f(streams[2u * D + i])));
      out[i] = rne_bf16(x * inv_rms * bf16f(norm_w[i]));
    }
  }
}

// Plain RMSNorm taking fp32 input (or sum of two fp32 inputs when has_extra != 0)
// and writing bf16 output. Used for routed_expert_norm (D=768) and MTP norms.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_rmsnorm_f32_add(__global const float* restrict a,
                                 __global const float* restrict b,
                                 uint has_b,
                                 __global const ushort* restrict norm_w,
                                 __global ushort* restrict out,
                                 uint D,
                                 float eps) {
  a += get_group_id(1) * D;
  b += get_group_id(1) * D;
  out += get_group_id(1) * D;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;
  __local float sg_sums[16];

  float ss = 0.0f;
  float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f;
  if (D == 768u) {
    c0 = bf16f(rne_bf16(a[lid] + (has_b ? b[lid] : 0.0f)));
    c1 = bf16f(rne_bf16(a[lid + 256u] + (has_b ? b[lid + 256u] : 0.0f)));
    c2 = bf16f(rne_bf16(a[lid + 512u] + (has_b ? b[lid + 512u] : 0.0f)));
    ss = c0 * c0 + c1 * c1 + c2 * c2;
  } else {
    for (uint i = lid; i < D; i += 256) {
      float v = a[i] + (has_b ? b[i] : 0.0f);
      v = bf16f(rne_bf16(v));
      ss += v * v;
    }
  }
  ss = sub_group_reduce_add(ss);
  if (lane == 0) sg_sums[sgid] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);

  if (sgid == 0) {
    float tot = sub_group_reduce_add(sg_sums[lane]);
    if (lane == 0) sg_sums[0] = rsqrt(tot / (float)D + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv_rms = sg_sums[0];

  if (D == 768u) {
    out[lid] = rne_bf16(c0 * inv_rms * bf16f(norm_w[lid]));
    out[lid + 256u] = rne_bf16(c1 * inv_rms * bf16f(norm_w[lid + 256u]));
    out[lid + 512u] = rne_bf16(c2 * inv_rms * bf16f(norm_w[lid + 512u]));
  } else {
    for (uint i = lid; i < D; i += 256) {
      float v = a[i] + (has_b ? b[i] : 0.0f);
      v = bf16f(rne_bf16(v));
      out[i] = rne_bf16(v * inv_rms * bf16f(norm_w[i]));
    }
  }
}

// Clamped squared-ReLU activation:
//   clamped = bf16(clamp_scale * tanh(x / clamp_scale))
//   out = bf16(max(0, clamped)^2)
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_clamped_relu2(__global const float* restrict x_in,
                               __global ushort* restrict out,
                               uint N,
                               float clamp_scale) {
  const uint i = get_global_id(0);
  if (i >= N) return;
  const float xv = x_in[i];
  ushort res = (ushort)0;
  if (xv > 0.0f) {
    const float sc = xv / clamp_scale;
    const float cb = bf16f(rne_bf16(clamp_scale));
    if (sc >= 5.5f && clamp_scale == cb) {
      res = rne_bf16(cb * cb);
    } else {
      const float c = bf16f(rne_bf16(clamp_scale * tanh(sc)));
      if (c > 0.0f) res = rne_bf16(c * c);
    }
  }
  out[i] = res;
}

// Convert fp32 vector to bf16.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_f32_to_bf16(__global const float* restrict x_in,
                             __global ushort* restrict out,
                             uint N) {
  const uint i = get_global_id(0);
  if (i >= N) return;
  out[i] = rne_bf16(x_in[i]);
}

// Normalize the next embedding and the previous hidden row independently,
// then concatenate them in the prediction projection's input order.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_mtp_input(__global const ushort* embedding, __global const ushort* hidden,
                           __global const ushort* norm_e, __global const ushort* norm_h,
                           __global ushort* out, uint D, float eps) {
  const uint row = get_group_id(1);
  const uint part = get_group_id(0);
  const uint lid = get_local_id(0);
  __global const ushort* x = (part ? hidden : embedding) + row * D;
  __global const ushort* w = part ? norm_h : norm_e;
  __local float sums[16];
  float ss = 0.0f;
  for (uint j = lid; j < D; j += 256) {
    float v = bf16f(x[j]);
    ss += v * v;
  }
  ss = sub_group_reduce_add(ss);
  if (!(lid & 15)) sums[lid >> 4] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt(sub_group_reduce_add(sums[lid & 15]) / (float)D + eps);
  for (uint j = lid; j < D; j += 256)
    out[(2 * row + part) * D + j] = rne_bf16(bf16f(x[j]) * inv * bf16f(w[j]));
}

// Bit-exact signed 4-bit decode (nib in 0..15 -> -8.0f..+7.0f) via magic float 2^23.
inline float i4_sym_f32(uint nib) {
  return as_float(0x4B000000u | nib) - 8388616.0f;
}

inline uint m5_sc_i4_tile(uint nt, uint g, uint ng, uint N) {
  return (N >= 3072u && (ng & 3u) == 0u) ? (((g >> 2) * (N >> 4) + nt) * 4u + (g & 3u)) : (nt * ng + g);
}

// Tiled projection helper over BF16 SLM activations x[R_MAX][K_DIM]
// with 4-way K-split across subgroups (part = sg % 4), 512B-aligned INT4 + separate coalesced
// FP16 scales + 1-block prefetching, subgroup-coalesced SLM loads + sub_group_broadcast,
// and exact FMA reduction order matching m5_linear(..., split=1).
#define M5_SC_I4_LOOP(W_PTR, SC_PTR, K_DIM, N_DIM, NT, DECL_A, DECL_S, LOAD_X16, BODY_J, UPD_A, STORE_OUT) \
  do {                                                                                   \
    const uint ng_dim = (K_DIM) / 64u;                                                   \
    const uint g0 = part * (width / 64u);                                                \
    const uint g1 = (part + 1u) * (width / 64u);                                         \
    __global const uint* w_u32 = (__global const uint*)(W_PTR);                          \
    __global const ushort* sc_u16 = (__global const ushort*)(SC_PTR);                    \
    const size_t t0 = (size_t)m5_sc_i4_tile((NT), g0, ng_dim, (N_DIM));                  \
    uint8 q8_cur = intel_sub_group_block_read8(w_u32 + t0 * 128u);                       \
    float sc_cur = (float)as_half(intel_sub_group_block_read_us(sc_u16 + t0 * 16u));     \
    DECL_A                                                                               \
    for (uint g = g0; g < g1; ++g) {                                                     \
      const uint8 q8 = q8_cur;                                                           \
      const float sc = sc_cur;                                                           \
      if (g + 1u < g1) {                                                                 \
        const size_t nt_idx = (size_t)m5_sc_i4_tile((NT), g + 1u, ng_dim, (N_DIM));      \
        q8_cur = intel_sub_group_block_read8(w_u32 + nt_idx * 128u);                     \
        sc_cur = (float)as_half(intel_sub_group_block_read_us(sc_u16 + nt_idx * 16u));   \
      }                                                                                  \
      const uint qs[8] = {q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7};      \
      DECL_S                                                                             \
      _Pragma("unroll")                                                                  \
      for (uint t = 0u; t < 4u; ++t) {                                                   \
        const uint xoff = g * 64u + t * 16u + lane;                                      \
        LOAD_X16                                                                         \
        _Pragma("unroll")                                                                \
        for (uint i = 0u; i < 2u; ++i) {                                                 \
          const uint q = qs[t * 2u + i];                                                 \
          _Pragma("unroll")                                                              \
          for (uint j = 0u; j < 8u; ++j) {                                               \
            const uint bj = 8u * i + j;                                                  \
            const float wv = i4_sym_f32((q >> (4u * j)) & 15u);                          \
            BODY_J                                                                       \
          }                                                                              \
        }                                                                                \
      }                                                                                  \
      UPD_A                                                                              \
    }                                                                                    \
    STORE_OUT                                                                            \
  } while (0);

#define M5_SC_I8_LOOP(W_PTR, K_DIM, NT, DECL_A, LOAD_X16, BODY_I, STORE_OUT)             \
  do {                                                                                   \
    DECL_A                                                                               \
    for (uint k = part * width; k < (part + 1u) * width; k += 16u) {                     \
      const char16 q = as_char16(intel_sub_group_block_read_uc16((W_PTR) + ((NT) * (K_DIM) + k) * 16u)); \
      const uint xoff = k + lane;                                                        \
      LOAD_X16                                                                           \
      _Pragma("unroll")                                                                  \
      for (uint i = 0u; i < 16u; ++i) {                                                  \
        const float wv = (float)q[i];                                                    \
        BODY_I                                                                           \
      }                                                                                  \
    }                                                                                    \
    STORE_OUT                                                                            \
  } while (0);

// Fused 4-row Step-A shortcut: normalizes up to 4 rows of the 3-stream wide residual
// into BF16 SLM (24 KiB = 4 WGs/Xe-core on Xe2), then runs BOTH router gate (groups
// 0..gate_groups-1) AND latent down_proj (groups gate_groups..gate_groups+23) in one
// parallel wave with WG=128 (88 WGs = 2x Xe2 occupancy), reading w_gate and w_down only
// once across all 1..4 decode/verify rows while matching m5_wide_read_norm + m5_gemv_bf16
// + m5_linear bitwise.
// Grid: (gate_groups + 12, ceil(rows / 4), 1), WG: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_shortcut_gate_down(__global const ushort* restrict streams,
                                    __global const float* restrict read,
                                    __global const ushort* restrict norm,
                                    __global const uchar* restrict w_gate,
                                    __global const float* restrict sc_gate,
                                    __global const uchar* restrict w_down,
                                    __global const float* restrict sc_down,
                                    __global float* restrict logits,
                                    __global float* restrict latent,
                                    __global ushort* restrict latent_bf16,
                                    float eps,
                                    uint rows,
                                    uint gate_bits,
                                    uint down_bits) {
  const uint lid = get_local_id(0);
  const uint lane = lid & 15u;
  const uint sg = lid >> 4;   // 0..15
  const uint group = get_group_id(0);
  const uint r0 = get_group_id(1) * 4u;
  const uint rc = min(4u, rows - r0);
  const uint gate_groups = (gate_bits == 16u) ? 32u : 8u;

  __local ushort x[4][3072];
  __local float sums[4][16];
  __local float4 partial[16][16];

  const float m0 = bf16f(rne_bf16(sigmoid_f32(read[0])));
  const float m1 = bf16f(rne_bf16(sigmoid_f32(read[1])));
  const float m2 = bf16f(rne_bf16(sigmoid_f32(read[2])));

  for (uint r = 0; r < rc; ++r) {
    __global const ushort* st = streams + (size_t)(r0 + r) * 3u * 3072u;
    float ss = 0.0f;
    for (uint j = lid; j < 3072u; j += 256u) {
      const float v = m0 * bf16f(st[j]) + m1 * bf16f(st[3072u + j]) + m2 * bf16f(st[6144u + j]);
      const ushort ah = rne_bf16(v);
      const float a = bf16f(ah);
      x[r][j] = ah;
      ss += a * a;
    }
    ss = sub_group_reduce_add(ss);
    if (!lane) sums[r][sg] = ss;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float inv[4];
  for (uint r = 0; r < rc; ++r)
    inv[r] = rsqrt(sub_group_reduce_add(sums[r][lane]) / 3072.0f + eps);

  for (uint j = lid; j < 3072u; j += 256u) {
    const float nw = bf16f(norm[j]);
    for (uint r = 0; r < rc; ++r) x[r][j] = rne_bf16(bf16f(x[r][j]) * inv[r] * nw);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (group < gate_groups) {
    if (gate_bits == 16u) {
      const uint n = group * 16u + sg;
      __global const ushort* row = (__global const ushort*)w_gate + (size_t)n * 3072u;
      ushort8 w8_cur = intel_sub_group_block_read_us8(row);
      if (rc == 1u) {
        float4 a0 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          a0.s0 = fma(bf16f(w8.s0), bf16f(x[0][j + lane + 0u]), a0.s0);
          a0.s1 = fma(bf16f(w8.s1), bf16f(x[0][j + lane + 16u]), a0.s1);
          a0.s2 = fma(bf16f(w8.s2), bf16f(x[0][j + lane + 32u]), a0.s2);
          a0.s3 = fma(bf16f(w8.s3), bf16f(x[0][j + lane + 48u]), a0.s3);
          a0.s0 = fma(bf16f(w8.s4), bf16f(x[0][j + lane + 64u]), a0.s0);
          a0.s1 = fma(bf16f(w8.s5), bf16f(x[0][j + lane + 80u]), a0.s1);
          a0.s2 = fma(bf16f(w8.s6), bf16f(x[0][j + lane + 96u]), a0.s2);
          a0.s3 = fma(bf16f(w8.s7), bf16f(x[0][j + lane + 112u]), a0.s3);
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        if (!lane) logits[(size_t)r0 * 512u + n] = y0;
      } else if (rc == 2u) {
        float4 a0 = (float4)0.0f, a1 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
          const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
          a0.s0 = fma(w0, bf16f(x[0][j + lane + 0u]), a0.s0);   a1.s0 = fma(w0, bf16f(x[1][j + lane + 0u]), a1.s0);
          a0.s1 = fma(w1, bf16f(x[0][j + lane + 16u]), a0.s1);  a1.s1 = fma(w1, bf16f(x[1][j + lane + 16u]), a1.s1);
          a0.s2 = fma(w2, bf16f(x[0][j + lane + 32u]), a0.s2);  a1.s2 = fma(w2, bf16f(x[1][j + lane + 32u]), a1.s2);
          a0.s3 = fma(w3, bf16f(x[0][j + lane + 48u]), a0.s3);  a1.s3 = fma(w3, bf16f(x[1][j + lane + 48u]), a1.s3);
          a0.s0 = fma(w4, bf16f(x[0][j + lane + 64u]), a0.s0);  a1.s0 = fma(w4, bf16f(x[1][j + lane + 64u]), a1.s0);
          a0.s1 = fma(w5, bf16f(x[0][j + lane + 80u]), a0.s1);  a1.s1 = fma(w5, bf16f(x[1][j + lane + 80u]), a1.s1);
          a0.s2 = fma(w6, bf16f(x[0][j + lane + 96u]), a0.s2);  a1.s2 = fma(w6, bf16f(x[1][j + lane + 96u]), a1.s2);
          a0.s3 = fma(w7, bf16f(x[0][j + lane + 112u]), a0.s3); a1.s3 = fma(w7, bf16f(x[1][j + lane + 112u]), a1.s3);
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        const float y1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
        if (!lane) {
          logits[(size_t)r0 * 512u + n] = y0;
          logits[(size_t)(r0 + 1u) * 512u + n] = y1;
        }
      } else if (rc == 3u) {
        float4 a0 = (float4)0.0f, a1 = (float4)0.0f, a2 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
          const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
          a0.s0 = fma(w0, bf16f(x[0][j + lane + 0u]), a0.s0);   a1.s0 = fma(w0, bf16f(x[1][j + lane + 0u]), a1.s0);   a2.s0 = fma(w0, bf16f(x[2][j + lane + 0u]), a2.s0);
          a0.s1 = fma(w1, bf16f(x[0][j + lane + 16u]), a0.s1);  a1.s1 = fma(w1, bf16f(x[1][j + lane + 16u]), a1.s1);  a2.s1 = fma(w1, bf16f(x[2][j + lane + 16u]), a2.s1);
          a0.s2 = fma(w2, bf16f(x[0][j + lane + 32u]), a0.s2);  a1.s2 = fma(w2, bf16f(x[1][j + lane + 32u]), a1.s2);  a2.s2 = fma(w2, bf16f(x[2][j + lane + 32u]), a2.s2);
          a0.s3 = fma(w3, bf16f(x[0][j + lane + 48u]), a0.s3);  a1.s3 = fma(w3, bf16f(x[1][j + lane + 48u]), a1.s3);  a2.s3 = fma(w3, bf16f(x[2][j + lane + 48u]), a2.s3);
          a0.s0 = fma(w4, bf16f(x[0][j + lane + 64u]), a0.s0);  a1.s0 = fma(w4, bf16f(x[1][j + lane + 64u]), a1.s0);  a2.s0 = fma(w4, bf16f(x[2][j + lane + 64u]), a2.s0);
          a0.s1 = fma(w5, bf16f(x[0][j + lane + 80u]), a0.s1);  a1.s1 = fma(w5, bf16f(x[1][j + lane + 80u]), a1.s1);  a2.s1 = fma(w5, bf16f(x[2][j + lane + 80u]), a2.s1);
          a0.s2 = fma(w6, bf16f(x[0][j + lane + 96u]), a0.s2);  a1.s2 = fma(w6, bf16f(x[1][j + lane + 96u]), a1.s2);  a2.s2 = fma(w6, bf16f(x[2][j + lane + 96u]), a2.s2);
          a0.s3 = fma(w7, bf16f(x[0][j + lane + 112u]), a0.s3); a1.s3 = fma(w7, bf16f(x[1][j + lane + 112u]), a1.s3); a2.s3 = fma(w7, bf16f(x[2][j + lane + 112u]), a2.s3);
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        const float y1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
        const float y2 = sub_group_reduce_add((a2.s0 + a2.s1) + (a2.s2 + a2.s3));
        if (!lane) {
          logits[(size_t)r0 * 512u + n] = y0;
          logits[(size_t)(r0 + 1u) * 512u + n] = y1;
          logits[(size_t)(r0 + 2u) * 512u + n] = y2;
        }
      } else {
        float4 a0 = (float4)0.0f, a1 = (float4)0.0f, a2 = (float4)0.0f, a3 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
          const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
#define M5_GD_STEP(W, OFF, COMP)                                                               \
          a0.COMP = fma((W), bf16f(x[0][j + lane + (OFF)]), a0.COMP);                          \
          a1.COMP = fma((W), bf16f(x[1][j + lane + (OFF)]), a1.COMP);                          \
          a2.COMP = fma((W), bf16f(x[2][j + lane + (OFF)]), a2.COMP);                          \
          a3.COMP = fma((W), bf16f(x[3][j + lane + (OFF)]), a3.COMP);
          M5_GD_STEP(w0,   0u, s0) M5_GD_STEP(w1,  16u, s1) M5_GD_STEP(w2,  32u, s2) M5_GD_STEP(w3,  48u, s3)
          M5_GD_STEP(w4,  64u, s0) M5_GD_STEP(w5,  80u, s1) M5_GD_STEP(w6,  96u, s2) M5_GD_STEP(w7, 112u, s3)
#undef M5_GD_STEP
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        const float y1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
        const float y2 = sub_group_reduce_add((a2.s0 + a2.s1) + (a2.s2 + a2.s3));
        const float y3 = sub_group_reduce_add((a3.s0 + a3.s1) + (a3.s2 + a3.s3));
        if (!lane) {
          logits[(size_t)r0 * 512u + n] = y0;
          logits[(size_t)(r0 + 1u) * 512u + n] = y1;
          logits[(size_t)(r0 + 2u) * 512u + n] = y2;
          logits[(size_t)(r0 + 3u) * 512u + n] = y3;
        }
      }
      return;
    }

    const uint nt = group * 4u + (sg >> 2);
    const uint n = nt * 16u + lane;
    const uint part = sg & 3u;
    const uint width = 3072u / 4u;
    float4 acc = (float4)0.0f;
    if (gate_bits == 4u) {
      if (rc == 1u) {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float a0 = 0.0f;, float s0 = 0.0f;,
                      const float v0 = bf16f(x[0][xoff]);,
                      s0 = fma(wv, sub_group_broadcast(v0, bj), s0);, a0 = fma(s0, sc, a0);, acc.s0 = a0;)
      } else if (rc == 2u) {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                      float s0 = 0.0f; float s1 = 0.0f;,
                      const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);,
                      s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);,
                      a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1);,
                      acc.s0 = a0; acc.s1 = a1;)
      } else if (rc == 3u) {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                      float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f;,
                      const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]); const float v2 = bf16f(x[2][xoff]);,
                      s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);
                      s2 = fma(wv, sub_group_broadcast(v2, bj), s2);,
                      a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1); a2 = fma(s2, sc, a2);,
                      acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
      } else {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float4 a = (float4)0.0f;, float4 s = (float4)0.0f;,
                      const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);
                      const float v2 = bf16f(x[2][xoff]); const float v3 = bf16f(x[3][xoff]);,
                      s.s0 = fma(wv, sub_group_broadcast(v0, bj), s.s0); s.s1 = fma(wv, sub_group_broadcast(v1, bj), s.s1);
                      s.s2 = fma(wv, sub_group_broadcast(v2, bj), s.s2); s.s3 = fma(wv, sub_group_broadcast(v3, bj), s.s3);,
                      a = fma(s, (float4)sc, a);, acc = a;)
      }
    } else {
      if (rc == 1u) {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float a0 = 0.0f;,
                      const float v0 = bf16f(x[0][xoff]);,
                      a0 = fma(wv, sub_group_broadcast(v0, i), a0);, acc.s0 = a0;)
      } else if (rc == 2u) {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                      const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);,
                      a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);,
                      acc.s0 = a0; acc.s1 = a1;)
      } else if (rc == 3u) {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                      const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]); const float v2 = bf16f(x[2][xoff]);,
                      a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);
                      a2 = fma(wv, sub_group_broadcast(v2, i), a2);,
                      acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
      } else {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float4 a = (float4)0.0f;,
                      const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);
                      const float v2 = bf16f(x[2][xoff]); const float v3 = bf16f(x[3][xoff]);,
                      a.s0 = fma(wv, sub_group_broadcast(v0, i), a.s0); a.s1 = fma(wv, sub_group_broadcast(v1, i), a.s1);
                      a.s2 = fma(wv, sub_group_broadcast(v2, i), a.s2); a.s3 = fma(wv, sub_group_broadcast(v3, i), a.s3);,
                      acc = a;)
      }
    }
    partial[sg][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if ((sg & 3u) != 0u) return;
    float4 y = partial[sg][lane] + partial[sg + 1u][lane] + partial[sg + 2u][lane] + partial[sg + 3u][lane];
    if (gate_bits == 8u) y *= sc_gate[n];
    for (uint r = 0; r < rc; ++r) logits[(size_t)(r0 + r) * 512u + n] = y[r];
    return;
  }

  // Latent down_proj [3072 -> 768]: 12 groups * 4 nt/group * 16 lanes = 768 cols.
  const uint dg = group - gate_groups;
  const uint nt = dg * 4u + (sg >> 2);
  const uint n = nt * 16u + lane;
  const uint part = sg & 3u;
  const uint width = 3072u / 4u;
  float4 acc = (float4)0.0f;
  if (down_bits == 4u) {
    if (rc == 1u) {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float a0 = 0.0f;, float s0 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]);,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0);, a0 = fma(s0, sc, a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]); const float v2 = bf16f(x[2][xoff]);,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);
                    s2 = fma(wv, sub_group_broadcast(v2, bj), s2);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1); a2 = fma(s2, sc, a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float4 a = (float4)0.0f;, float4 s = (float4)0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);
                    const float v2 = bf16f(x[2][xoff]); const float v3 = bf16f(x[3][xoff]);,
                    s.s0 = fma(wv, sub_group_broadcast(v0, bj), s.s0); s.s1 = fma(wv, sub_group_broadcast(v1, bj), s.s1);
                    s.s2 = fma(wv, sub_group_broadcast(v2, bj), s.s2); s.s3 = fma(wv, sub_group_broadcast(v3, bj), s.s3);,
                    a = fma(s, (float4)sc, a);, acc = a;)
    }
  } else {
    if (rc == 1u) {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float a0 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]);,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]); const float v2 = bf16f(x[2][xoff]);,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);
                    a2 = fma(wv, sub_group_broadcast(v2, i), a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float4 a = (float4)0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);
                    const float v2 = bf16f(x[2][xoff]); const float v3 = bf16f(x[3][xoff]);,
                    a.s0 = fma(wv, sub_group_broadcast(v0, i), a.s0); a.s1 = fma(wv, sub_group_broadcast(v1, i), a.s1);
                    a.s2 = fma(wv, sub_group_broadcast(v2, i), a.s2); a.s3 = fma(wv, sub_group_broadcast(v3, i), a.s3);,
                    acc = a;)
    }
  }
  partial[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if ((sg & 3u) != 0u) return;
  float4 y = partial[sg][lane] + partial[sg + 1u][lane] + partial[sg + 2u][lane] + partial[sg + 3u][lane];
  if (down_bits == 8u) y *= sc_down[n];
  for (uint r = 0; r < rc; ++r) {
    const size_t o = (size_t)(r0 + r) * 768u + n;
    latent[o] = y[r];
    latent_bf16[o] = rne_bf16(y[r]);
  }
}

// Zero-SLM high-occupancy fused router gate + latent down_proj reading normalized BF16 x[rows][3072]
// straight from L1/L2 cache (produced by SG32 m5_wide_read_norm). Eliminates the 24 KiB SLM bottleneck
// and 44x redundant stream reads of m5_shortcut_gate_down, launching 176 WGs (WG=64) = 8.8 WGs/Xe-core.
// Grid: (gate_groups + 48, ceil(rows / 4), 1), WG: (64, 1, 1).
//   gate_bits==16: gate_groups = 128 (4 rows/WG), gate_bits==8|4: gate_groups = 32 (1 nt/WG, 4-way K-split).
//   down_proj: 48 groups (1 nt/WG, 4-way K-split).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_gate_down(__global const ushort* restrict x_in,
                           __global const uchar* restrict w_gate,
                           __global const float* restrict sc_gate,
                           __global const uchar* restrict w_down,
                           __global const float* restrict sc_down,
                           __global float* restrict logits,
                           __global float* restrict latent,
                           __global ushort* restrict latent_bf16,
                           uint rows,
                           uint gate_bits,
                           uint down_bits) {
  const uint lid = get_local_id(0);
  const uint lane = lid & 15u;
  const uint sg = lid >> 4;   // 0..3
  const uint group = get_group_id(0);
  const uint r0 = get_group_id(1) * 4u;
  const uint rc = min(4u, rows - r0);
  const uint gate_groups = (gate_bits == 16u) ? 128u : 32u;
  __global const ushort* xr = x_in + (size_t)r0 * 3072u;
  __local float4 partial[4][16];

  if (group < gate_groups) {
    if (gate_bits == 16u) {
      const uint n = group * 4u + sg;
      __global const ushort* row = (__global const ushort*)w_gate + (size_t)n * 3072u;
      ushort8 w8_cur = intel_sub_group_block_read_us8(row);
      if (rc == 1u) {
        float4 a0 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const ushort8 x0 = intel_sub_group_block_read_us8(xr + j);
          a0.s0 = fma(bf16f(w8.s0), bf16f(x0.s0), a0.s0);
          a0.s1 = fma(bf16f(w8.s1), bf16f(x0.s1), a0.s1);
          a0.s2 = fma(bf16f(w8.s2), bf16f(x0.s2), a0.s2);
          a0.s3 = fma(bf16f(w8.s3), bf16f(x0.s3), a0.s3);
          a0.s0 = fma(bf16f(w8.s4), bf16f(x0.s4), a0.s0);
          a0.s1 = fma(bf16f(w8.s5), bf16f(x0.s5), a0.s1);
          a0.s2 = fma(bf16f(w8.s6), bf16f(x0.s6), a0.s2);
          a0.s3 = fma(bf16f(w8.s7), bf16f(x0.s7), a0.s3);
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        if (!lane) logits[(size_t)r0 * 512u + n] = y0;
      } else if (rc == 2u) {
        float4 a0 = (float4)0.0f, a1 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const ushort8 x0 = intel_sub_group_block_read_us8(xr + j);
          const ushort8 x1 = intel_sub_group_block_read_us8(xr + 3072u + j);
          const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
          const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
          a0.s0 = fma(w0, bf16f(x0.s0), a0.s0); a1.s0 = fma(w0, bf16f(x1.s0), a1.s0);
          a0.s1 = fma(w1, bf16f(x0.s1), a0.s1); a1.s1 = fma(w1, bf16f(x1.s1), a1.s1);
          a0.s2 = fma(w2, bf16f(x0.s2), a0.s2); a1.s2 = fma(w2, bf16f(x1.s2), a1.s2);
          a0.s3 = fma(w3, bf16f(x0.s3), a0.s3); a1.s3 = fma(w3, bf16f(x1.s3), a1.s3);
          a0.s0 = fma(w4, bf16f(x0.s4), a0.s0); a1.s0 = fma(w4, bf16f(x1.s4), a1.s0);
          a0.s1 = fma(w5, bf16f(x0.s5), a0.s1); a1.s1 = fma(w5, bf16f(x1.s5), a1.s1);
          a0.s2 = fma(w6, bf16f(x0.s6), a0.s2); a1.s2 = fma(w6, bf16f(x1.s6), a1.s2);
          a0.s3 = fma(w7, bf16f(x0.s7), a0.s3); a1.s3 = fma(w7, bf16f(x1.s7), a1.s3);
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        const float y1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
        if (!lane) {
          logits[(size_t)r0 * 512u + n] = y0;
          logits[(size_t)(r0 + 1u) * 512u + n] = y1;
        }
      } else if (rc == 3u) {
        float4 a0 = (float4)0.0f, a1 = (float4)0.0f, a2 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const ushort8 x0 = intel_sub_group_block_read_us8(xr + j);
          const ushort8 x1 = intel_sub_group_block_read_us8(xr + 3072u + j);
          const ushort8 x2 = intel_sub_group_block_read_us8(xr + 6144u + j);
          const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
          const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
          a0.s0 = fma(w0, bf16f(x0.s0), a0.s0); a1.s0 = fma(w0, bf16f(x1.s0), a1.s0); a2.s0 = fma(w0, bf16f(x2.s0), a2.s0);
          a0.s1 = fma(w1, bf16f(x0.s1), a0.s1); a1.s1 = fma(w1, bf16f(x1.s1), a1.s1); a2.s1 = fma(w1, bf16f(x2.s1), a2.s1);
          a0.s2 = fma(w2, bf16f(x0.s2), a0.s2); a1.s2 = fma(w2, bf16f(x1.s2), a1.s2); a2.s2 = fma(w2, bf16f(x2.s2), a2.s2);
          a0.s3 = fma(w3, bf16f(x0.s3), a0.s3); a1.s3 = fma(w3, bf16f(x1.s3), a1.s3); a2.s3 = fma(w3, bf16f(x2.s3), a2.s3);
          a0.s0 = fma(w4, bf16f(x0.s4), a0.s0); a1.s0 = fma(w4, bf16f(x1.s4), a1.s0); a2.s0 = fma(w4, bf16f(x2.s4), a2.s0);
          a0.s1 = fma(w5, bf16f(x0.s5), a0.s1); a1.s1 = fma(w5, bf16f(x1.s5), a1.s1); a2.s1 = fma(w5, bf16f(x2.s5), a2.s1);
          a0.s2 = fma(w6, bf16f(x0.s6), a0.s2); a1.s2 = fma(w6, bf16f(x1.s6), a1.s2); a2.s2 = fma(w6, bf16f(x2.s6), a2.s2);
          a0.s3 = fma(w7, bf16f(x0.s7), a0.s3); a1.s3 = fma(w7, bf16f(x1.s7), a1.s3); a2.s3 = fma(w7, bf16f(x2.s7), a2.s3);
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        const float y1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
        const float y2 = sub_group_reduce_add((a2.s0 + a2.s1) + (a2.s2 + a2.s3));
        if (!lane) {
          logits[(size_t)r0 * 512u + n] = y0;
          logits[(size_t)(r0 + 1u) * 512u + n] = y1;
          logits[(size_t)(r0 + 2u) * 512u + n] = y2;
        }
      } else {
        float4 a0 = (float4)0.0f, a1 = (float4)0.0f, a2 = (float4)0.0f, a3 = (float4)0.0f;
        for (uint j = 0u; j < 3072u; j += 128u) {
          const ushort8 w8 = w8_cur;
          if (j + 128u < 3072u) w8_cur = intel_sub_group_block_read_us8(row + j + 128u);
          const ushort8 x0 = intel_sub_group_block_read_us8(xr + j);
          const ushort8 x1 = intel_sub_group_block_read_us8(xr + 3072u + j);
          const ushort8 x2 = intel_sub_group_block_read_us8(xr + 6144u + j);
          const ushort8 x3 = intel_sub_group_block_read_us8(xr + 9216u + j);
          const float w0 = bf16f(w8.s0), w1 = bf16f(w8.s1), w2 = bf16f(w8.s2), w3 = bf16f(w8.s3);
          const float w4 = bf16f(w8.s4), w5 = bf16f(w8.s5), w6 = bf16f(w8.s6), w7 = bf16f(w8.s7);
#define M5_GDZ_STEP(W, C, S)                                                                   \
          a0.C = fma((W), bf16f(x0.S), a0.C); a1.C = fma((W), bf16f(x1.S), a1.C);              \
          a2.C = fma((W), bf16f(x2.S), a2.C); a3.C = fma((W), bf16f(x3.S), a3.C);
          M5_GDZ_STEP(w0, s0, s0) M5_GDZ_STEP(w1, s1, s1) M5_GDZ_STEP(w2, s2, s2) M5_GDZ_STEP(w3, s3, s3)
          M5_GDZ_STEP(w4, s0, s4) M5_GDZ_STEP(w5, s1, s5) M5_GDZ_STEP(w6, s2, s6) M5_GDZ_STEP(w7, s3, s7)
#undef M5_GDZ_STEP
        }
        const float y0 = sub_group_reduce_add((a0.s0 + a0.s1) + (a0.s2 + a0.s3));
        const float y1 = sub_group_reduce_add((a1.s0 + a1.s1) + (a1.s2 + a1.s3));
        const float y2 = sub_group_reduce_add((a2.s0 + a2.s1) + (a2.s2 + a2.s3));
        const float y3 = sub_group_reduce_add((a3.s0 + a3.s1) + (a3.s2 + a3.s3));
        if (!lane) {
          logits[(size_t)r0 * 512u + n] = y0;
          logits[(size_t)(r0 + 1u) * 512u + n] = y1;
          logits[(size_t)(r0 + 2u) * 512u + n] = y2;
          logits[(size_t)(r0 + 3u) * 512u + n] = y3;
        }
      }
      return;
    }

    const uint nt = group;
    const uint n = nt * 16u + lane;
    const uint part = sg;
    const uint width = 3072u / 4u;
    float4 acc = (float4)0.0f;
    if (gate_bits == 4u) {
      if (rc == 1u) {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float a0 = 0.0f;, float s0 = 0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));,
                      s0 = fma(wv, sub_group_broadcast(v0, bj), s0);, a0 = fma(s0, sc, a0);, acc.s0 = a0;)
      } else if (rc == 2u) {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                      float s0 = 0.0f; float s1 = 0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                      const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));,
                      s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);,
                      a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1);,
                      acc.s0 = a0; acc.s1 = a1;)
      } else if (rc == 3u) {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                      float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                      const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                      const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));,
                      s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);
                      s2 = fma(wv, sub_group_broadcast(v2, bj), s2);,
                      a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1); a2 = fma(s2, sc, a2);,
                      acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
      } else {
        M5_SC_I4_LOOP(w_gate, sc_gate, 3072u, 512u, nt, float4 a = (float4)0.0f;, float4 s = (float4)0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                      const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                      const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));
                      const float v3 = bf16f(intel_sub_group_block_read_us(xr + 9216u + xoff - lane));,
                      s.s0 = fma(wv, sub_group_broadcast(v0, bj), s.s0); s.s1 = fma(wv, sub_group_broadcast(v1, bj), s.s1);
                      s.s2 = fma(wv, sub_group_broadcast(v2, bj), s.s2); s.s3 = fma(wv, sub_group_broadcast(v3, bj), s.s3);,
                      a = fma(s, (float4)sc, a);, acc = a;)
      }
    } else {
      if (rc == 1u) {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float a0 = 0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));,
                      a0 = fma(wv, sub_group_broadcast(v0, i), a0);, acc.s0 = a0;)
      } else if (rc == 2u) {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                      const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));,
                      a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);,
                      acc.s0 = a0; acc.s1 = a1;)
      } else if (rc == 3u) {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                      const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                      const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));,
                      a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);
                      a2 = fma(wv, sub_group_broadcast(v2, i), a2);,
                      acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
      } else {
        M5_SC_I8_LOOP(w_gate, 3072u, nt, float4 a = (float4)0.0f;,
                      const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                      const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                      const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));
                      const float v3 = bf16f(intel_sub_group_block_read_us(xr + 9216u + xoff - lane));,
                      a.s0 = fma(wv, sub_group_broadcast(v0, i), a.s0); a.s1 = fma(wv, sub_group_broadcast(v1, i), a.s1);
                      a.s2 = fma(wv, sub_group_broadcast(v2, i), a.s2); a.s3 = fma(wv, sub_group_broadcast(v3, i), a.s3);,
                      acc = a;)
      }
    }
    partial[sg][lane] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);
    if (sg != 0u) return;
    float4 y = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
    if (gate_bits == 8u) y *= sc_gate[n];
    for (uint r = 0; r < rc; ++r) logits[(size_t)(r0 + r) * 512u + n] = y[r];
    return;
  }

  // Latent down_proj [3072 -> 768]: 48 groups * 16 lanes = 768 cols, 4-way K-split across 4 SGs.
  const uint nt = group - gate_groups;
  const uint n = nt * 16u + lane;
  const uint part = sg;
  const uint width = 3072u / 4u;
  float4 acc = (float4)0.0f;
  if (down_bits == 4u) {
    if (rc == 1u) {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float a0 = 0.0f;, float s0 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0);, a0 = fma(s0, sc, a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);
                    s2 = fma(wv, sub_group_broadcast(v2, bj), s2);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1); a2 = fma(s2, sc, a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I4_LOOP(w_down, sc_down, 3072u, 768u, nt, float4 a = (float4)0.0f;, float4 s = (float4)0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));
                    const float v3 = bf16f(intel_sub_group_block_read_us(xr + 9216u + xoff - lane));,
                    s.s0 = fma(wv, sub_group_broadcast(v0, bj), s.s0); s.s1 = fma(wv, sub_group_broadcast(v1, bj), s.s1);
                    s.s2 = fma(wv, sub_group_broadcast(v2, bj), s.s2); s.s3 = fma(wv, sub_group_broadcast(v3, bj), s.s3);,
                    a = fma(s, (float4)sc, a);, acc = a;)
    }
  } else {
    if (rc == 1u) {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float a0 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);
                    a2 = fma(wv, sub_group_broadcast(v2, i), a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I8_LOOP(w_down, 3072u, nt, float4 a = (float4)0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 3072u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 6144u + xoff - lane));
                    const float v3 = bf16f(intel_sub_group_block_read_us(xr + 9216u + xoff - lane));,
                    a.s0 = fma(wv, sub_group_broadcast(v0, i), a.s0); a.s1 = fma(wv, sub_group_broadcast(v1, i), a.s1);
                    a.s2 = fma(wv, sub_group_broadcast(v2, i), a.s2); a.s3 = fma(wv, sub_group_broadcast(v3, i), a.s3);,
                    acc = a;)
    }
  }
  partial[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg != 0u) return;
  float4 y = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
  if (down_bits == 8u) y *= sc_down[n];
  for (uint r = 0; r < rc; ++r) {
    const size_t o = (size_t)(r0 + r) * 768u + n;
    latent[o] = y[r];
    latent_bf16[o] = rne_bf16(y[r]);
  }
}

// Multi-row routed MoE tail: RMSNorm(gpu + cpu) [768] in BF16 SLM (6 KB for 4 rows),
// up_proj [768 -> 3072] sharing weights across up to 4 rows with 1-block INT4 prefetching
// and subgroup-coalesced SLM broadcast, + shared_out + 3-stream wide residual write.
// Grid: (48, ceil(rows / 4), 1), WG: (256, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_shortcut_up(__global ushort* restrict streams,
                             __global const ushort* restrict norm,
                             __global const uchar* restrict w_up,
                             __global const float* restrict sc_up,
                             __global const float* restrict gpu,
                             __global const float* restrict cpu,
                             __global const float* restrict shared,
                             __global const float* restrict write,
                             __global const float* restrict retain,
                             float eps,
                             float forget,
                             uint rows,
                             uint has_cpu,
                             uint bits) {
  const uint lid = get_local_id(0);
  const uint lane = lid & 15u;
  const uint sg = lid >> 4;
  const uint group = get_group_id(0);
  const uint r0 = get_group_id(1) * 4u;
  const uint rc = min(4u, rows - r0);

  __local ushort x[4][768];
  __local float sums[4][16];
  __local float4 partial[16][16];

  for (uint r = 0; r < rc; ++r) {
    const size_t base = (size_t)(r0 + r) * 768u;
    float ss = 0.0f;
    for (uint j = lid; j < 768u; j += 256u) {
      const float v = gpu[base + j] + (has_cpu ? cpu[base + j] : 0.0f);
      const ushort ah = rne_bf16(v);
      const float a = bf16f(ah);
      x[r][j] = ah;
      ss += a * a;
    }
    ss = sub_group_reduce_add(ss);
    if (!lane) sums[r][sg] = ss;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  float inv[4];
  for (uint r = 0; r < rc; ++r)
    inv[r] = rsqrt(sub_group_reduce_add(sums[r][lane]) / 768.0f + eps);

  for (uint j = lid; j < 768u; j += 256u) {
    const float nw = bf16f(norm[j]);
    for (uint r = 0; r < rc; ++r) x[r][j] = rne_bf16(bf16f(x[r][j]) * inv[r] * nw);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  const uint nt = group * 4u + (sg >> 2);
  const uint n = nt * 16u + lane;
  const uint part = sg & 3u;
  const uint width = 768u / 4u;
  float4 acc = (float4)0.0f;
  if (bits == 4u) {
    if (rc == 1u) {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float a0 = 0.0f;, float s0 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]);,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0);, a0 = fma(s0, sc, a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]); const float v2 = bf16f(x[2][xoff]);,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);
                    s2 = fma(wv, sub_group_broadcast(v2, bj), s2);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1); a2 = fma(s2, sc, a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float4 a = (float4)0.0f;, float4 s = (float4)0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);
                    const float v2 = bf16f(x[2][xoff]); const float v3 = bf16f(x[3][xoff]);,
                    s.s0 = fma(wv, sub_group_broadcast(v0, bj), s.s0); s.s1 = fma(wv, sub_group_broadcast(v1, bj), s.s1);
                    s.s2 = fma(wv, sub_group_broadcast(v2, bj), s.s2); s.s3 = fma(wv, sub_group_broadcast(v3, bj), s.s3);,
                    a = fma(s, (float4)sc, a);, acc = a;)
    }
  } else {
    if (rc == 1u) {
      M5_SC_I8_LOOP(w_up, 768u, nt, float a0 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]);,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I8_LOOP(w_up, 768u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I8_LOOP(w_up, 768u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]); const float v2 = bf16f(x[2][xoff]);,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);
                    a2 = fma(wv, sub_group_broadcast(v2, i), a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I8_LOOP(w_up, 768u, nt, float4 a = (float4)0.0f;,
                    const float v0 = bf16f(x[0][xoff]); const float v1 = bf16f(x[1][xoff]);
                    const float v2 = bf16f(x[2][xoff]); const float v3 = bf16f(x[3][xoff]);,
                    a.s0 = fma(wv, sub_group_broadcast(v0, i), a.s0); a.s1 = fma(wv, sub_group_broadcast(v1, i), a.s1);
                    a.s2 = fma(wv, sub_group_broadcast(v2, i), a.s2); a.s3 = fma(wv, sub_group_broadcast(v3, i), a.s3);,
                    acc = a;)
    }
  }
  partial[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if ((sg & 3u) != 0u) return;

  float4 y = partial[sg][lane] + partial[sg + 1u][lane] + partial[sg + 2u][lane] + partial[sg + 3u][lane];
  if (bits == 8u) y *= sc_up[n];

  const float g0 = 2.0f * sigmoid_f32(write[0]), k0 = 1.0f - forget * sigmoid_f32(-retain[0]);
  const float g1 = 2.0f * sigmoid_f32(write[1]), k1 = 1.0f - forget * sigmoid_f32(-retain[1]);
  const float g2 = 2.0f * sigmoid_f32(write[2]), k2 = 1.0f - forget * sigmoid_f32(-retain[2]);
  for (uint r = 0; r < rc; ++r) {
    const size_t row = (size_t)(r0 + r);
    const float u = bf16f(rne_bf16(y[r])) + bf16f(rne_bf16(shared[row * 3072u + n]));
    __global ushort* st = streams + row * 3u * 3072u + n;
    st[0] = rne_bf16(bf16f(st[0]) * k0 + u * g0);
    st[3072u] = rne_bf16(bf16f(st[3072u]) * k1 + u * g1);
    st[6144u] = rne_bf16(bf16f(st[6144u]) * k2 + u * g2);
  }
}

// Zero-SLM high-occupancy fused up_proj [768 -> 3072] + shared_out + 3-stream wide residual write,
// reading normalized BF16 x_in[rows][768] straight from L1/L2 cache (produced by m5_rmsnorm_f32_add).
// Eliminates the 6 KiB SLM and 48x redundant RMSNorm of m5_shortcut_up, launching 192 WGs (WG=64) = 9.6 WGs/Xe-core.
// Grid: (192, ceil(rows / 4), 1), WG: (64, 1, 1).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void m5_up_wide_write(__global ushort* restrict streams,
                               __global const ushort* restrict x_in,
                               __global const uchar* restrict w_up,
                               __global const float* restrict sc_up,
                               __global const float* restrict shared,
                               __global const float* restrict write,
                               __global const float* restrict retain,
                               float forget,
                               uint rows,
                               uint bits) {
  const uint lid = get_local_id(0);
  const uint lane = lid & 15u;
  const uint sg = lid >> 4;
  const uint nt = get_group_id(0);
  const uint n = nt * 16u + lane;
  const uint r0 = get_group_id(1) * 4u;
  const uint rc = min(4u, rows - r0);
  __global const ushort* xr = x_in + (size_t)r0 * 768u;
  __local float4 partial[4][16];

  const uint part = sg;
  const uint width = 768u / 4u;
  float4 acc = (float4)0.0f;
  if (bits == 4u) {
    if (rc == 1u) {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float a0 = 0.0f;, float s0 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0);, a0 = fma(s0, sc, a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 768u + xoff - lane));,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    float s0 = 0.0f; float s1 = 0.0f; float s2 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 768u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 1536u + xoff - lane));,
                    s0 = fma(wv, sub_group_broadcast(v0, bj), s0); s1 = fma(wv, sub_group_broadcast(v1, bj), s1);
                    s2 = fma(wv, sub_group_broadcast(v2, bj), s2);,
                    a0 = fma(s0, sc, a0); a1 = fma(s1, sc, a1); a2 = fma(s2, sc, a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I4_LOOP(w_up, sc_up, 768u, 3072u, nt, float4 a = (float4)0.0f;, float4 s = (float4)0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 768u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 1536u + xoff - lane));
                    const float v3 = bf16f(intel_sub_group_block_read_us(xr + 2304u + xoff - lane));,
                    s.s0 = fma(wv, sub_group_broadcast(v0, bj), s.s0); s.s1 = fma(wv, sub_group_broadcast(v1, bj), s.s1);
                    s.s2 = fma(wv, sub_group_broadcast(v2, bj), s.s2); s.s3 = fma(wv, sub_group_broadcast(v3, bj), s.s3);,
                    a = fma(s, (float4)sc, a);, acc = a;)
    }
  } else {
    if (rc == 1u) {
      M5_SC_I8_LOOP(w_up, 768u, nt, float a0 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0);, acc.s0 = a0;)
    } else if (rc == 2u) {
      M5_SC_I8_LOOP(w_up, 768u, nt, float a0 = 0.0f; float a1 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 768u + xoff - lane));,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);,
                    acc.s0 = a0; acc.s1 = a1;)
    } else if (rc == 3u) {
      M5_SC_I8_LOOP(w_up, 768u, nt, float a0 = 0.0f; float a1 = 0.0f; float a2 = 0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 768u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 1536u + xoff - lane));,
                    a0 = fma(wv, sub_group_broadcast(v0, i), a0); a1 = fma(wv, sub_group_broadcast(v1, i), a1);
                    a2 = fma(wv, sub_group_broadcast(v2, i), a2);,
                    acc.s0 = a0; acc.s1 = a1; acc.s2 = a2;)
    } else {
      M5_SC_I8_LOOP(w_up, 768u, nt, float4 a = (float4)0.0f;,
                    const float v0 = bf16f(intel_sub_group_block_read_us(xr + xoff - lane));
                    const float v1 = bf16f(intel_sub_group_block_read_us(xr + 768u + xoff - lane));
                    const float v2 = bf16f(intel_sub_group_block_read_us(xr + 1536u + xoff - lane));
                    const float v3 = bf16f(intel_sub_group_block_read_us(xr + 2304u + xoff - lane));,
                    a.s0 = fma(wv, sub_group_broadcast(v0, i), a.s0); a.s1 = fma(wv, sub_group_broadcast(v1, i), a.s1);
                    a.s2 = fma(wv, sub_group_broadcast(v2, i), a.s2); a.s3 = fma(wv, sub_group_broadcast(v3, i), a.s3);,
                    acc = a;)
    }
  }
  partial[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (sg != 0u) return;

  float4 y = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
  if (bits == 8u) y *= sc_up[n];

  const float g0 = 2.0f * sigmoid_f32(write[0]), k0 = 1.0f - forget * sigmoid_f32(-retain[0]);
  const float g1 = 2.0f * sigmoid_f32(write[1]), k1 = 1.0f - forget * sigmoid_f32(-retain[1]);
  const float g2 = 2.0f * sigmoid_f32(write[2]), k2 = 1.0f - forget * sigmoid_f32(-retain[2]);
  for (uint r = 0; r < rc; ++r) {
    const size_t row = (size_t)(r0 + r);
    const float u = bf16f(rne_bf16(y[r])) + bf16f(rne_bf16(shared[row * 3072u + n]));
    __global ushort* st = streams + row * 3u * 3072u + n;
    st[0] = rne_bf16(bf16f(st[0]) * k0 + u * g0);
    st[3072u] = rne_bf16(bf16f(st[3072u]) * k1 + u * g1);
    st[6144u] = rne_bf16(bf16f(st[6144u]) * k2 + u * g2);
  }
}
#undef M5_SC_I8_LOOP
#undef M5_SC_I4_LOOP
