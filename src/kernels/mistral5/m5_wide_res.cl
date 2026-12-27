// m5_wide_res.cl - Mistral 5 wide-residual streams (3 streams), RMSNorm,
// clamped squared-ReLU activation, and small glue helpers.
#pragma OPENCL FP_CONTRACT OFF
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
// Grid: (1, 1, 1), WG: (256, 1, 1) (16 subgroups of 16 lanes; D <= 4096).
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_wide_read_norm(__global const ushort* restrict streams,
                                __global const float* restrict read_logit,
                                __global const ushort* restrict norm_w,
                                __global ushort* restrict out,
                                uint D,
                                float eps) {
  streams += get_group_id(1) * 3 * D;
  out += get_group_id(1) * D;
  const uint lid = get_local_id(0);
  const uint sgid = lid >> 4;
  const uint lane = lid & 15;

  const float r0 = bf16f(rne_bf16(sigmoid_f32(read_logit[0])));
  const float r1 = bf16f(rne_bf16(sigmoid_f32(read_logit[1])));
  const float r2 = bf16f(rne_bf16(sigmoid_f32(read_logit[2])));

  __local float sg_sums[16];
  float x_cache[16];
  float local_ss = 0.0f;
  uint idx = 0;
  for (uint i = lid; i < D; i += 256, ++idx) {
    float mix = r0 * bf16f(streams[i]) + r1 * bf16f(streams[D + i]) + r2 * bf16f(streams[2 * D + i]);
    float x = bf16f(rne_bf16(mix));
    x_cache[idx] = x;
    local_ss += x * x;
  }
  local_ss = sub_group_reduce_add(local_ss);
  if (lane == 0) sg_sums[sgid] = local_ss;
  barrier(CLK_LOCAL_MEM_FENCE);

  float total_ss = 0.0f;
  if (sgid == 0) {
    total_ss = sub_group_reduce_add(sg_sums[lane]);
    if (lane == 0) sg_sums[0] = rsqrt(total_ss / (float)D + eps);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv_rms = sg_sums[0];

  idx = 0;
  for (uint i = lid; i < D; i += 256, ++idx) {
    float y = x_cache[idx] * inv_rms * bf16f(norm_w[i]);
    out[i] = rne_bf16(y);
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
  for (uint i = lid; i < D; i += 256) {
    float v = a[i] + (has_b ? b[i] : 0.0f);
    v = bf16f(rne_bf16(v));
    ss += v * v;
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

  for (uint i = lid; i < D; i += 256) {
    float v = a[i] + (has_b ? b[i] : 0.0f);
    v = bf16f(rne_bf16(v));
    out[i] = rne_bf16(v * inv_rms * bf16f(norm_w[i]));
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
  const float c = bf16f(rne_bf16(clamp_scale * tanh(x_in[i] / clamp_scale)));
  const float r = c > 0.0f ? c : 0.0f;
  out[i] = rne_bf16(r * r);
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

// Short serial projections. Each group normalizes the same input in local
// memory, then owns 16 BF16 gate rows or 64 tiled output columns. The
// reduction tree is the same as the separate normalization and linear.
__attribute__((intel_reqd_sub_group_size(16)))
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void m5_shortcut(__global ushort* streams, __global const float* read,
                          __global const ushort* norm, __global const uchar* w,
                          __global const float* scales, __global const float* gpu,
                          __global const float* cpu, __global const float* shared,
                          __global const float* write, __global const float* retain,
                          __global ushort* shortcut, __global float* logits,
                          float eps, float forget, uint up, uint has_cpu, uint bits) {
  const uint lid = get_local_id(0);
  const uint lane = lid & 15;
  const uint sg = lid / 16;
  const uint group = get_group_id(0);
  const uint r = get_group_id(1);
  const uint K = up ? 768 : 3072;
  streams += r * 3 * 3072;
  __local float x[3072];
  __local float sums[16];
  float ss = 0.0f;
  float3 mix = 0;
  if (!up) {
    mix.s0 = bf16f(rne_bf16(sigmoid_f32(read[0])));
    mix.s1 = bf16f(rne_bf16(sigmoid_f32(read[1])));
    mix.s2 = bf16f(rne_bf16(sigmoid_f32(read[2])));
  }
  for (uint j = lid; j < K; j += 256) {
    const uint off = r * 768 + j;
    const float v = up ? gpu[off] + (has_cpu ? cpu[off] : 0.0f)
                       : mix.s0 * bf16f(streams[j]) + mix.s1 * bf16f(streams[3072 + j])
                         + mix.s2 * bf16f(streams[6144 + j]);
    const float a = bf16f(rne_bf16(v));
    x[j] = a;
    ss += a * a;
  }
  ss = sub_group_reduce_add(ss);
  if (!lane) sums[sg] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  const float inv = rsqrt(sub_group_reduce_add(sums[lane]) / (float)K + eps);
  for (uint j = lid; j < K; j += 256) {
    const ushort a = rne_bf16(x[j] * inv * bf16f(norm[j]));
    x[j] = bf16f(a);
    if (!up && !group) shortcut[r * K + j] = a;
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  if (bits == 16) {
    const uint n = group * 16 + sg;
    __global const ushort* row = (__global const ushort*)w + n * K;
    float4 a = 0;
    for (uint j = lane; j < K; j += 64) {
#pragma unroll
      for (uint i = 0; i < 4; ++i) a[i] = fma(bf16f(row[j + 16 * i]), x[j + 16 * i], a[i]);
    }
    const float y = sub_group_reduce_add((a.s0 + a.s1) + (a.s2 + a.s3));
    if (!lane) logits[r * 512 + n] = y;
    return;
  }

  const uint nt = group * 4 + sg / 4;
  const uint n = nt * 16 + lane;
  const uint part = sg % 4;
  const uint width = K / 4;
  float acc = 0;
  if (bits == 4) {
    for (uint g = part * (width / 64); g < (part + 1) * (width / 64); ++g) {
      __global const uint* tile = (__global const uint*)w + (nt * (K / 64) + g) * 136;
      const uint8 q8 = intel_sub_group_block_read8(tile);
      const uint qs[8] = {q8.s0, q8.s1, q8.s2, q8.s3, q8.s4, q8.s5, q8.s6, q8.s7};
      float sum = 0;
#pragma unroll
      for (uint i = 0; i < 8; ++i) {
        const uint q = qs[i];
#pragma unroll
        for (uint j = 0; j < 8; ++j)
          sum = fma(i4_sym_f32((q >> (4 * j)) & 15u), x[g * 64 + i * 8 + j], sum);
      }
      acc = fma(sum, vload_half(lane, (__global const half*)(tile + 128)), acc);
    }
  } else {
    for (uint k = part * width; k < (part + 1) * width; k += 16) {
      const char16 q = as_char16(intel_sub_group_block_read_uc16(w + (nt * K + k) * 16));
#pragma unroll
      for (uint i = 0; i < 16; ++i) acc = fma((float)q[i], x[k + i], acc);
    }
  }
  __local float partial[16][16];
  partial[sg][lane] = acc;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (part != 0) return;
  float y = partial[sg][lane] + partial[sg + 1][lane] + partial[sg + 2][lane] + partial[sg + 3][lane];
  if (bits == 8) y *= scales[n];
  if (!up) {
    logits[r * 512 + n] = y;
    return;
  }
  const float u = bf16f(rne_bf16(y)) + bf16f(rne_bf16(shared[r * 3072 + n]));
  for (uint s = 0; s < 3; ++s) {
    const float gain = 2.0f * sigmoid_f32(write[s]);
    const float keep = 1.0f - forget * sigmoid_f32(-retain[s]);
    const uint j = s * 3072 + n;
    streams[j] = rne_bf16(bf16f(streams[j]) * keep + u * gain);
  }
}
