// pf_dequant_slab - one NS = 1024-column bf16 slab of an int4 linear (layout 0 or 1).
// It is src/kernels/prefill/dequant.cl at
// TRANSPOSED 0 with two differences: the source column is n0 + n_local (n0 a runtime argument),
// and the output pitch is NS, so the destination is a packed [K][NS] slab. The dequant
// arithmetic is that kernel's, statement for statement (same xor, same
// sign-extension shift, same single RNE), which is what makes the bitwise test a test.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable

#if INK_PREFILL
// The two decode tile layouts into a BF16 GEMM slab. Int8 values widen
// exactly. Their channel scales are applied once after the FP32 dot (the GEMMs' COL_SCALE epilogues).
__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void pf_ink_slab(__global const uchar* restrict raw, __global ushort* restrict slab,
                          uint K, uint n0, uint width, uint scaled) {
  const uint j = get_global_id(0), n = n0 + j, k0 = get_group_id(1) * 8;
  const size_t tile = (size_t)(n / 16) * K * 16 + n % 16;
  for (uint i = 0; i < 8; ++i) {
    const uint k = k0 + i;
    const size_t src = tile + k * 16;
    const ushort v = scaled ? (ushort)(as_uint((float)((__global const char*)raw)[src]) >> 16)
                            : ((__global const ushort*)raw)[src];
    slab[(size_t)k * width + j] = v;
  }
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__kernel void pf_ink_tail(__global const float* restrict src, __global float* restrict dest,
                          uint width, uint pitch) {
  const uint n = get_global_id(0), row = get_group_id(1);
  dest[(size_t)row * pitch + n] = src[(size_t)row * width + n];
}
#else
#ifndef K
#error "pf_dequant_slab: K must be defined"
#endif
#ifndef N
#error "pf_dequant_slab: N must be defined"
#endif
#ifndef LAYOUT
#error "pf_dequant_slab: LAYOUT must be defined (0 GPTQ-native, 1 tiled, 4 int8 GPTQ-native)"
#endif
// LAYOUT 4 (the W8A16 export's dense linears): qweight [K/4][N] u32, code k + 128 in byte k % 4 of word k / 4, and
// layout 0's scales; each value (q - 128) x scale with the same single RNE.
#if LAYOUT == 4
#define WPG 16
#else
#define WPG 8
#endif
#ifndef BLOCK_STORE
#define BLOCK_STORE 0
#endif
#define NS 1024
#define SG 16
#define GROUP 64
#define G (K / GROUP)
#define TILE_U32 136
#if N % NS != 0
#error "pf_dequant_slab: N must be a whole number of 1024-column slabs"
#endif

#define BF16_SHIFT 1   // the hardware convert
#include "bf16.h"

__attribute__((intel_reqd_sub_group_size(SG)))
__attribute__((reqd_work_group_size(SG, 1, 1)))
__kernel void pf_dequant_slab(__global const uint* restrict w,
                              __global const half* restrict scales,
                              __global ushort* restrict out,
                              const uint n0) {
  const uint lane = get_sub_group_local_id();
  const uint n_tile = get_group_id(0);          // 0 .. NS/16 - 1, within the slab
  const uint g = get_group_id(1);               // k-group
  const uint n_local = n_tile * SG + lane;
  const uint n = n0 + n_local;                  // column within the [K][N] source
  uint wv[WPG];
  float scale;
#if LAYOUT == 4
  __global const uint* wp = w + (size_t)(g * 16) * N + n;
  for (int j = 0; j < 16; ++j) wv[j] = wp[(size_t)j * N];
  scale = (float)scales[(size_t)g * N + n];
#elif LAYOUT == 0
  __global const uint* wp = w + (size_t)(g * 8) * N + n;
  for (int j = 0; j < 8; ++j) wv[j] = wp[(size_t)j * N];
  scale = (float)scales[(size_t)g * N + n];
#else
  const uint nt = n0 / SG + n_tile;             // the source's global 16-column tile
  __global const uint* tile = w + ((size_t)nt * G + g) * TILE_U32;
  const uint8 block = intel_sub_group_block_read8(tile);
  wv[0] = block.s0; wv[1] = block.s1; wv[2] = block.s2; wv[3] = block.s3;
  wv[4] = block.s4; wv[5] = block.s5; wv[6] = block.s6; wv[7] = block.s7;
  const ushort scale_bits = intel_sub_group_block_read_us((__global const ushort*)(tile + 128));
  scale = (float)as_half(scale_bits);
#endif
#if LAYOUT == 4 && BLOCK_STORE
  // two words (8 k) a 2D block message
  for (int p = 0; p < 8; ++p) {
    ushort v[8];
    for (int i = 0; i < 8; ++i) {
      const int q = ((int)((wv[2 * p + i / 4] ^ 0x80808080u) << (24 - 8 * (i % 4)))) >> 24;
      v[i] = rne_bf16((float)q * scale);
    }
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)out, NS * 2, K, NS * 2,
                                               (int2)((int)(n_tile * SG), (int)(g * GROUP + (uint)p * 8u)), v);
  }
#elif LAYOUT == 4
  for (int j = 0; j < 16; ++j) {
    const uint u = wv[j] ^ 0x80808080u;
    for (int i = 0; i < 4; ++i) {
      const int q = ((int)(u << (24 - 8 * i))) >> 24;
      const uint k = g * GROUP + (uint)j * 4u + (uint)i;
      out[(size_t)k * NS + n_local] = rne_bf16((float)q * scale);
    }
  }
#elif BLOCK_STORE
  // The same values, stored as one 2D block message per word (8 rows x 16 columns, lane =
  // column) instead of eight 32-byte row messages.
  for (int j = 0; j < 8; ++j) {
    const uint u = wv[j] ^ 0x88888888u;
    ushort v[8];
    for (int i = 0; i < 8; ++i) {
      const int qm8 = ((int)(u << (28 - 4 * i))) >> 28;
      v[i] = rne_bf16((float)qm8 * scale);
    }
    intel_sub_group_2d_block_write_16b_8r16x1c((__global void*)out, NS * 2, K, NS * 2,
                                               (int2)((int)(n_tile * SG), (int)(g * GROUP + (uint)j * 8u)), v);
  }
#else
  for (int j = 0; j < 8; ++j) {
    const uint u = wv[j] ^ 0x88888888u;
    for (int i = 0; i < 8; ++i) {
      const int qm8 = ((int)(u << (28 - 4 * i))) >> 28;
      const uint k = g * GROUP + (uint)j * 8u + (uint)i;
      out[(size_t)k * NS + n_local] = rne_bf16((float)qm8 * scale);
    }
  }
#endif
}
#endif
