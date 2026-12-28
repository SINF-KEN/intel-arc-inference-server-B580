// muse_df_embed.cl - Muse Glimmer 1.5 DFlash 2 glue kernels:
//   muse_df_embed    grid (1, M), WG 256: row 0 dequantizes ctrl[CTRL_CUR] directly from Muse's fractional_q4
//                    embed_tokens (raw bf16((q + o) * s), no embed_norm) into fp32 resid[0]; rows 1..M-1 copy
//                    mask_row (fp32 [H]) into resid[r].
//   muse_df_tap_copy grid (H / 256, n_rows), WG 256: copies bf16 residual [n_rows][H] into tap slot `tap_idx` of
//                    [n_rows][n_taps][H] (used by both decode/verify and prefill tap capture).
//   muse_df_bf16_to_f32 grid (N / 256, n_rows), WG 256: widens bf16 [n_rows][N] to fp32 [n_rows][N] for prefill
//                    context projection (df_w_norm / df_w_ctx_store take fp32 inputs).
// When TP_WORLD == 2, also defines:
//   muse_df_mail_sum      grid (H / 256, 16), WG 128: parallel bf16-packed P2P mailbox all-reduce of o_proj /
//                    down_proj in place across all 16 rows before df_conv_add.
//   muse_df_topk_send     grid (15, 1), WG 16: Card 1 pushes its 15 x 16 (cand, unary) pairs into Card 0's box.
//   muse_df_topk_merge    grid (15, 1), WG 16: Card 0 receives Card 1's 15 x 16 pairs and merges into top-16 in place.
#pragma OPENCL EXTENSION cl_khr_fp16 : enable
#pragma OPENCL FP_CONTRACT OFF
#include "bf16.h"

#ifndef H
#define H 6656
#endif
#ifndef CTRL_CUR
#define CTRL_CUR 32
#endif
#ifndef TP_WORLD
#define TP_WORLD 1
#endif
#define WG 256
#define rne_bf16(x) intel_convert_bfloat16_as_ushort(x)

#if TP_WORLD == 2
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define M 16
#define TP_MROWS 16u
#define DATA_WORDS (16u * (H / 2))
#define J_CHUNKS ((H / 256) * 16)
#define DF_NO_IDX 0x7FFFFFFFu
#include "tp_wire.h"

// Raw 32-bit mailbox put/take (no float bitcast -> immune to subnormal flushing on low token ids).
inline void mail_put_u32(__global uint* p, uint v) {
  uint w = ~v;
  if (w == 0u) w = ~0x7fc07fc0u;
  *p = w;
}

inline uint mail_take_u32(__global uint* box, size_t a, __global uint* state, uint spin_limit, uint j) {
  uint w = 0u;
  if (SYS_LOAD(state, memory_order_relaxed) == 0u) {
    uint i = 0u;
    do {
      w = SYS_LOAD(box + a, memory_order_relaxed);
    } while (w == 0u && ++i < spin_limit);
    if (w == 0u) tp_record(state, 1u, 0u, 0u, 0u, j);
  }
  box[a] = 0u;
  return w != 0u ? ~w : 0u;
}

inline int df_better(float av, uint ai, float bv, uint bi) {
  if (isnan(av)) return 0;
  if (isnan(bv)) return 1;
  return (av > bv) || (av == bv && ai < bi);
}
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_df_embed(__global const uint* restrict ctrl, __global const uchar* restrict emb_codes,
                            __global const half* restrict emb_scale, __global const half* restrict emb_offset,
                            __global const float* restrict mask_row, __global float* restrict resid) {
  const uint r = get_group_id(1), lid = get_local_id(0);
  const uint anchor = ctrl[CTRL_CUR];
  __global float* out = resid + (size_t)r * H;
  if (r == 0u) {
    __global const uchar* cr = emb_codes + (size_t)anchor * (H / 2);
    __global const half* sr = emb_scale + (size_t)anchor * (H / 256);
    __global const half* or_ = emb_offset + (size_t)anchor * (H / 256);
    for (uint i = lid; i < H; i += WG) {
      const uchar b = cr[i >> 1];
      const float q = (float)((i & 1u) ? (b >> 4) : (b & 0xFu));
      const uint g = i >> 8;
      const float v = (q + (float)or_[g]) * (float)sr[g];
      out[i] = bf16f(rne_bf16(v));
    }
  } else {
    for (uint i = lid; i < H; i += WG) out[i] = mask_row[i];
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_df_tap_copy(__global const ushort* restrict src, __global ushort* restrict dst,
                               const uint tap_idx, const uint n_taps, const uint dst_row0) {
  const uint r = get_group_id(1);
  const uint i = get_group_id(0) * WG + get_local_id(0);
  if (i < H) {
    dst[((size_t)(dst_row0 + r) * n_taps + tap_idx) * H + i] = src[(size_t)r * H + i];
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void muse_df_bf16_to_f32(__global const ushort* restrict src, __global float* restrict dst,
                                  const uint N, const uint n_off, const uint ld_src) {
  const uint r = get_group_id(1);
  const uint i = get_group_id(0) * WG + get_local_id(0);
  if (i < N) {
    dst[(size_t)r * N + i] = bf16f(src[(size_t)r * ld_src + n_off + i]);
  }
}

#if TP_WORLD == 2
// Parallel TP=2 DFlash 2 bf16-packed P2P mailbox all-reduce in place across all 16 rows before df_conv_add.
// Grid (H / 256, 16), WG 128 (8 SGs of 16 -> 416 WGs saturating PCIe P2P writes/reads like muse_post_a_tp).
// Both cards sum in fixed card-0 + card-1 order so part[16][H] stays bit-identical across ranks.
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_df_mail_sum(__global float* restrict part, __global uint* peer_land, __global uint* land,
                               __global uint* ctr, __global uint* state, uint spin_limit, uint rank) {
  __local uint s_n;
  const uint g = get_group_id(0), r = get_group_id(1), lid = get_local_id(0);
  const uint k0 = g * 256u + 2u * lid;
  const uint j = g * 16u + r;
  if (lid == 0u) {
    const uint n = ctr[j] + 1u;
    ctr[j] = n;
    s_n = n;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const size_t slot_off = (size_t)(s_n & 1u) * (size_t)DATA_WORDS + (size_t)r * (H / 2u);
  const size_t off = (size_t)r * H + k0;
  const ushort b0 = rne_bf16(part[off]);
  const ushort b1 = rne_bf16(part[off + 1u]);
  const uint raw = (uint)b0 | ((uint)b1 << 16);
  const uint p = (raw == ~0u) ? 0x7fc07fc0u : raw;
  mail_put_u32(peer_land + slot_off + (k0 >> 1), p);
  const uint w = mail_take_u32(land, slot_off + (k0 >> 1), state, spin_limit, j);
  const float a0 = bf16f((ushort)(p & 0xFFFFu)), a1 = bf16f((ushort)(p >> 16));
  const float r0 = bf16f((ushort)(w & 0xFFFFu)), r1 = bf16f((ushort)(w >> 16));
  part[off] = (rank == 0u) ? ((0.0f + a0) + r0) : ((0.0f + r0) + a0);
  part[off + 1u] = (rank == 0u) ? ((0.0f + a1) + r1) : ((0.0f + r1) + a1);
}

// Card 1 pushes its 15 x 16 (cand, unary) pairs (1,920 B) directly into Card 0's 2-slot box.
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_df_topk_send(__global const uint* restrict cand, __global const float* restrict unary,
                                __global uint* peer_box, __global uint* ctr) {
  const uint j = get_group_id(0), t = get_local_id(0);
  uint n = 0u;
  if (t == 0u) {
    n = ctr[j] + 1u;
    ctr[j] = n;
  }
  n = sub_group_broadcast(n, 0u);
  const size_t base = (size_t)(n & 1u) * (15u * 32u) + (size_t)j * 32u;
  mail_put_u32(peer_box + base + t, cand[(size_t)j * 16u + t]);
  mail_put_u32(peer_box + base + 16u + t, as_uint(unary[(size_t)j * 16u + t]));
}

// Card 0 receives Card 1's 15 x 16 pairs and merges sorted 16+16 -> top-16 in place before df_select runs in the same
// command list (exact df_topk.cl comparator: larger unary wins, ties to lower global token id).
__attribute__((reqd_work_group_size(16, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void muse_df_topk_merge(__global uint* restrict cand, __global float* restrict unary,
                                 __global uint* box, __global uint* ctr, __global uint* state, uint spin_limit) {
  __local uint lc0[16], lc1[16];
  __local float lu0[16], lu1[16];
  const uint j = get_group_id(0), t = get_local_id(0);
  uint n = 0u;
  if (t == 0u) {
    n = ctr[j] + 1u;
    ctr[j] = n;
  }
  n = sub_group_broadcast(n, 0u);
  const size_t base = (size_t)(n & 1u) * (15u * 32u) + (size_t)j * 32u;
  const uint bc = mail_take_u32(box, base + t, state, spin_limit, 1000u + j);
  const float bu = as_float(mail_take_u32(box, base + 16u + t, state, spin_limit, 1000u + j));
  lc0[t] = cand[(size_t)j * 16u + t];
  lu0[t] = unary[(size_t)j * 16u + t];
  lc1[t] = bc;
  lu1[t] = bu;
  barrier(CLK_LOCAL_MEM_FENCE);
  if (t == 0u) {
    uint ia = 0u, ib = 0u;
    for (uint k = 0u; k < 16u; ++k) {
      const bool a_ok = ia < 16u && lc0[ia] != DF_NO_IDX;
      const bool b_ok = ib < 16u && lc1[ib] != DF_NO_IDX;
      if (a_ok && (!b_ok || df_better(lu0[ia], lc0[ia], lu1[ib], lc1[ib]))) {
        cand[(size_t)j * 16u + k] = lc0[ia];
        unary[(size_t)j * 16u + k] = lu0[ia];
        ++ia;
      } else if (b_ok) {
        cand[(size_t)j * 16u + k] = lc1[ib];
        unary[(size_t)j * 16u + k] = lu1[ib];
        ++ib;
      } else {
        cand[(size_t)j * 16u + k] = DF_NO_IDX;
        unary[(size_t)j * 16u + k] = -INFINITY;
      }
    }
  }
}
#endif
