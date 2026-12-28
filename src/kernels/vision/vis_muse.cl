// Helper kernels for Muse Glimmer 1.5's vision tower (hidden 1536, 16 heads of 96, 50 layers, int4_affine gs=32 and
// int8_symmetric gs=32 weights, 32x32 windowing, 2x2 channel-interleaved pixel shuffle, and weightless RMSNorm on the
// projected 6656-wide output).
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#include "bf16.h"

#define VIS_H 1536
#define VIS_HEADS 16
#define VIS_HD 96
#define VIS_HALF 48

// Dequantize int4_affine (group_size = 32) from row-major [N, K/2] uint8 packed + [N, K/32] f16 scale/min into
// transposed bf16 [K, ld_n] at columns [n_off, n_off + N).
// Grid: (N / 32, K / 32, 1) work-groups of (16, 16, 1).
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void muse_vis_dequant_q4(__global const uchar* restrict packed, __global const half* restrict scale,
                                  __global const half* restrict wmin, __global ushort* restrict out, uint N, uint K,
                                  uint n_off, uint ld_n) {
  __local ushort tile[32][33];
  const uint lx = get_local_id(0);   // 0..15 -> k pair (2*lx, 2*lx+1)
  const uint ly = get_local_id(1);   // 0..15 -> n0 = ly, n1 = ly + 16
  const uint bn = get_group_id(0) * 32;
  const uint bk = get_group_id(1) * 32;
  const uint g = get_group_id(1);
  const uint ng = K >> 5;
  const uint kh = K >> 1;

  for (uint r = 0; r < 2; ++r) {
    const uint nl = ly + r * 16;
    const uint n = bn + nl;
    const float s = (float)scale[(size_t)n * ng + g];
    const float m = (float)wmin[(size_t)n * ng + g];
    const uchar b = packed[(size_t)n * kh + (bk >> 1) + lx];
    const float q0 = (float)(b & 0x0Fu);
    const float q1 = (float)(b >> 4);
    tile[2 * lx][nl] = rne_bf16(q0 * s + m);
    tile[2 * lx + 1][nl] = rne_bf16(q1 * s + m);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // Coalesced write: lx walks n_local, ly walks k_local.
  for (uint r = 0; r < 2; ++r) {
    const uint kl = ly + r * 16;
    const size_t row = (size_t)(bk + kl) * ld_n + n_off + bn;
    out[row + lx] = tile[kl][lx];
    out[row + lx + 16] = tile[kl][lx + 16];
  }
}

// Dequantize int8_symmetric (group_size = 32) from row-major [N, K] int8 + [N, K/32] f16 scale into transposed bf16
// [K, ld_n] at columns [n_off, n_off + N).
// Grid: (N / 32, K / 32, 1) work-groups of (16, 16, 1).
__attribute__((reqd_work_group_size(16, 16, 1)))
__kernel void muse_vis_dequant_i8(__global const char* restrict weight, __global const half* restrict scale,
                                  __global ushort* restrict out, uint N, uint K, uint n_off, uint ld_n) {
  __local ushort tile[32][33];
  const uint lx = get_local_id(0);
  const uint ly = get_local_id(1);
  const uint bn = get_group_id(0) * 32;
  const uint bk = get_group_id(1) * 32;
  const uint g = get_group_id(1);
  const uint ng = K >> 5;

  for (uint r = 0; r < 2; ++r) {
    const uint nl = ly + r * 16;
    const uint n = bn + nl;
    const float s = (float)scale[(size_t)n * ng + g];
    const size_t base = (size_t)n * K + bk;
    tile[2 * lx][nl] = rne_bf16((float)weight[base + 2 * lx] * s);
    tile[2 * lx + 1][nl] = rne_bf16((float)weight[base + 2 * lx + 1] * s);
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  for (uint r = 0; r < 2; ++r) {
    const uint kl = ly + r * 16;
    const size_t row = (size_t)(bk + kl) * ld_n + n_off + bn;
    out[row + lx] = tile[kl][lx];
    out[row + lx + 16] = tile[kl][lx + 16];
  }
}

// Patch embedding epilogue + bilinear 4-tap position embedding sum.
// C is fp32 [rows_chunk][ldc] from pf_gemm of patch_embedding; pos_table is bf16 [1024][1536];
// interp_idx is uint[N_total * 4], interp_wt is float[N_total * 4]; out is bf16 [N_total][1536].
// Grid: (rows_chunk, 1, 1) work-groups of 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_vis_pos_embed(__global const float* restrict C, uint ldc,
                                 __global const ushort* restrict pos_table, __global const uint* restrict interp_idx,
                                 __global const float* restrict interp_wt, __global ushort* restrict out, uint first) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint p = first + r;
  const uint i0 = interp_idx[4 * p + 0];
  const uint i1 = interp_idx[4 * p + 1];
  const uint i2 = interp_idx[4 * p + 2];
  const uint i3 = interp_idx[4 * p + 3];
  const float w0 = interp_wt[4 * p + 0];
  const float w1 = interp_wt[4 * p + 1];
  const float w2 = interp_wt[4 * p + 2];
  const float w3 = interp_wt[4 * p + 3];
  __global const float* crow = C + (size_t)r * ldc;
  __global ushort* orow = out + (size_t)p * VIS_H;

  for (uint c = lid; c < VIS_H; c += 256) {
    const float emb = bf16f(rne_bf16(crow[c]));
    const float pe = bf16f(pos_table[(size_t)i0 * VIS_H + c]) * w0 + bf16f(pos_table[(size_t)i1 * VIS_H + c]) * w1 +
                     bf16f(pos_table[(size_t)i2 * VIS_H + c]) * w2 + bf16f(pos_table[(size_t)i3 * VIS_H + c]) * w3;
    orow[c] = rne_bf16(emb + bf16f(rne_bf16(pe)));
  }
}

// Row gather: dst[r, 0..VIS_H-1] = src[idx[r], 0..VIS_H-1]. Used for window_index and reverse_indices.
// Grid: (N, 1, 1) work-groups of 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_vis_gather(__global const ushort* restrict src, __global const uint* restrict idx,
                              __global ushort* restrict dst) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint s = idx[r];
  __global const ushort* srow = src + (size_t)s * VIS_H;
  __global ushort* drow = dst + (size_t)r * VIS_H;
  for (uint c = lid; c < VIS_H; c += 256) drow[c] = srow[c];
}

// QKV epilogue: add bias, apply half-split 2D axial RoPE to Q and K (pos_wh holds {w+1, h+1} in window order;
// d in 0..23 uses w+1, d in 24..47 uses h+1), write head-major qkv bf16 [3][16][rows_total][96].
// Grid: (rows_chunk, 1, 1) work-groups of 192 (48 pairs x 4 head phases).
__attribute__((reqd_work_group_size(192, 1, 1)))
__kernel void muse_vis_qkv_rope(__global const float* restrict C, uint ldc, __global const ushort* restrict bias,
                                __global const float* restrict inv_freq, __global const uint* restrict pos_wh,
                                __global ushort* restrict qkv, uint first, uint rows_total) {
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  const uint p = first + r;
  const uint j = lid % VIS_HALF;
  const uint phase = lid / VIS_HALF;
  const uint pos_w = pos_wh[2 * p + 0];
  const uint pos_h = pos_wh[2 * p + 1];
  const float angle = (j < 24) ? (float)pos_w * inv_freq[j] : (float)pos_h * inv_freq[j - 24];
  const float cs = cos(angle), sn = sin(angle);
  __global const float* crow = C + (size_t)r * ldc;

  for (uint h = phase; h < VIS_HEADS; h += 4) {
    for (uint which = 0; which < 2; ++which) {
      const uint c1 = which * VIS_H + h * VIS_HD + j;
      const uint c2 = c1 + VIS_HALF;
      const size_t o = (((size_t)which * VIS_HEADS + h) * rows_total + p) * VIS_HD + j;
      const float a = bf16f(rne_bf16(crow[c1] + bf16f(bias[c1])));
      const float b = bf16f(rne_bf16(crow[c2] + bf16f(bias[c2])));
      qkv[o] = rne_bf16(a * cs + (-b) * sn);
      qkv[o + VIS_HALF] = rne_bf16(b * cs + a * sn);
    }
  }
  for (uint c = lid; c < VIS_H; c += 192) {
    const uint h = c / VIS_HD, d = c % VIS_HD;
    qkv[(((size_t)2 * VIS_HEADS + h) * rows_total + p) * VIS_HD + d] =
        rne_bf16(crow[2 * VIS_H + c] + bf16f(bias[2 * VIS_H + c]));
  }
}

// 2x2 pixel shuffle: groups each 2x2 spatial block in raster order, then channel-interleaves
// (.view(-1, 4, 1536).permute(0, 2, 1).reshape(-1, 6144)).
// Grid: ((grid_h / 2) * (grid_w / 2), 1, 1) work-groups of 256.
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_vis_pixel_shuffle(__global const ushort* restrict src, __global ushort* restrict dst, uint grid_w) {
  const uint lid = get_local_id(0);
  const uint tok = get_group_id(0);
  const uint bw_n = grid_w >> 1;
  const uint bh = tok / bw_n;
  const uint bw = tok % bw_n;
  const size_t p0 = ((size_t)(2 * bh) * grid_w + (2 * bw)) * VIS_H;
  const size_t p1 = p0 + VIS_H;
  const size_t p2 = p0 + (size_t)grid_w * VIS_H;
  const size_t p3 = p2 + VIS_H;
  __global ushort* drow = dst + (size_t)tok * (VIS_H * 4);
  for (uint d = lid; d < VIS_H; d += 256) {
    drow[4 * d + 0] = src[p0 + d];
    drow[4 * d + 1] = src[p1 + d];
    drow[4 * d + 2] = src[p2 + d];
    drow[4 * d + 3] = src[p3 + d];
  }
}

// Weightless RMSNorm on fp32 GEMM output C (rounded to bf16 first to match vision_projection -> perception_emb_norm).
// Grid: (rows_chunk, 1, 1) work-groups of 256. ncols = 6656 (26 elements/thread).
__attribute__((reqd_work_group_size(256, 1, 1)))
__kernel void muse_vis_rms_norm(__global const float* restrict C, uint ldc, __global ushort* restrict out, uint ncols,
                                float eps) {
  __local float red[256];
  const uint lid = get_local_id(0);
  const uint r = get_group_id(0);
  __global const float* crow = C + (size_t)r * ldc;
  __global ushort* orow = out + (size_t)r * ncols;

  float s = 0.0f;
  for (uint c = lid; c < ncols; c += 256) {
    const float v = bf16f(rne_bf16(crow[c]));
    s += v * v;
  }
  red[lid] = s;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint o = 128; o > 0; o >>= 1) {
    if (lid < o) red[lid] += red[lid + o];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float inv = 1.0f / sqrt(red[0] / (float)ncols + eps);
  for (uint c = lid; c < ncols; c += 256) {
    const float v = bf16f(rne_bf16(crow[c]));
    orow[c] = rne_bf16(v * inv);
  }
}
