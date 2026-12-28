// Inkling's FP32 residual, depth-wise mix and loop-controller glue.
#include "bf16.h"

#ifndef H
#define H 2304
#endif
#define WG 128
#define BANK 5
// INK_TP: a `--parallel tp` card's build - its 512 k / v channels in the convolution histories (INK_KV_N, every kv
// head's 1024 otherwise) and the prompt pass's all-reduce sum (ink_tp_sum).
#if INK_TP
#define INK_KV_N 512
#else
#define INK_KV_N 1024
#endif
#pragma OPENCL FP_CONTRACT OFF
// The (row, stream) work-groups of the multi-stream mixes. A prompt chunk numbers the streams of one row next to
// each other, so that row's depth states come from memory once and from the cache for its other streams.
// The prompt pass's row kernels take the launch's first row (`row0`; the rows' stride stays the chunk's): under
// `--parallel tp` each card runs the glue of its own rows of the chunk (card 1's from its first), one card from 0.
#if INK_PREFILL
#define PF_ROW0_ARG , uint row0
#define PF_ROW0 row0
#define MIX_ROW (get_group_id(1) + row0)
#define MIX_STREAM get_group_id(0)
#else
#define PF_ROW0_ARG
#define PF_ROW0 0u
#define MIX_ROW get_group_id(0)
#define MIX_STREAM get_group_id(1)
#endif
// The prompt pass (INK_PREFILL) keeps the rows passed between glue kernels - the cross-pass messages and the
// controllers' mixed rows - as bf16 (one rounding at the store); every sum stays fp32. Decode keeps them fp32.
// Decode runs one work-group a row, so each lane's strided loop over the row is unrolled (H / WG steps) and its loads
// are in flight together: the same sums in the same order. The prompt pass has the rows to hide the latency.
#if H % WG != 0
#error "ink_glue: a row is whole work-group steps"
#endif
// INK_QUANT 1 (the prompt glue's `_Q` builds: the int8 prompt pass's operands from fp32): the norms whose rows feed
// int8 linears - ink_depth_mix_norm, ink_norm without a message, ink_post_mix_norm, ink_prefill_controller - also
// rotate (D_K, H_256 / 16: ink_int8.cl's R_K) and quantise each row from its fp32 value, with no bf16 rounding before
// the rotation (prefill/pf_rotq.h; tests/kernels/rotq_ref.h is the reference). Two more arguments, last: xq int8 and
// xs, indexed by the row as the kernel's bf16 output is; one scale a row (ink_quant_rot's rule), or with INK_G64 1
// (`_Q64`) one a 64-k group (xs [row][H / 64]: pf_moe_i8.cl INK_S4's rows). The bf16 rows are still written.
// The row kernels run 144 lanes (WG_Q, nine sub-groups of 16): the first 128 are the bf16 form's kernel, lane for
// lane - every sum and tree over those 128 - and leave the row's fp32 values in local memory; the last 16 walk no
// columns and write no partial. Then sub-group b rotates and quantises the row's 256-block b.
// ink_prefill_controller keeps its 128 lanes: `mixed` is fp32 in these builds (the mix_cat kernels write x's bf16
// value there as fp32; the controller's x goes back unrounded), and after the rows' scales sub-group r rotates and
// quantises row r0 + r, block after block from `mixed` (two passes with one scale a row: the maximum, then the words).
// RQ_DUMP 1 (test builds only): one more argument, last, `dump` fp32, indexed as xq: the fp32 row the rotation starts
// from.
#ifndef INK_QUANT
#define INK_QUANT 0
#endif
#ifndef INK_G64
#define INK_G64 0
#endif
#if (INK_QUANT && (!INK_PREFILL || !INK_CONTROLLER_FUSION || H != 2304)) || (INK_G64 && !INK_QUANT)
#error "ink_glue: INK_QUANT is the prompt glue's (INK_PREFILL, INK_CONTROLLER_FUSION) at nine 256-blocks a row; INK_G64 its 64-k group scales"
#endif
#if INK_QUANT
#define ROW_LOOP(i) for (uint i = lane < WG ? lane : H; i < H; i += WG)
#define ROW_PUT(dst, v) if (lane < WG) dst = v
#elif INK_PREFILL
#define ROW_LOOP(i) for (uint i = lane; i < H; i += WG)
#define ROW_PUT(dst, v) dst = v
#else
#define ROW_LOOP(i) \
  __attribute__((opencl_unroll_hint)) for (uint i##_step = 0, i = lane; i##_step < H / WG; ++i##_step, i += WG)
#define ROW_PUT(dst, v) dst = v
#endif
#if !INK_PREFILL
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#define GLUE_SG __attribute__((intel_reqd_sub_group_size(16)))
// The work-group's tree (stride WG / 2 .. 1, lane l + stride into lane l) behind one barrier: each sub-group reads
// the WG / 16 partials of its lanes' column and adds them in the tree's order, then finishes by shuffles - the same
// additions, so bitwise the loop form; every lane gets each total. n sums at once in n rows of WG in `scratch`; the
// caller's next write to `scratch` needs a barrier first.
inline void ink_tree_sums(float* x, uint n, uint lane, __local float* scratch) {
  for (uint j = 0; j < n; ++j) scratch[j * WG + lane] = x[j];
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint l = lane % 16;
  for (uint j = 0; j < n; ++j) {
    const __local float* v = scratch + j * WG + l;
    float w = ((v[0] + v[64]) + (v[32] + v[96])) + ((v[16] + v[80]) + (v[48] + v[112]));
    for (uint s = 8; s; s >>= 1) w += intel_sub_group_shuffle_down(w, w, s);
    x[j] = sub_group_broadcast(w, 0);
  }
}
#if WG != 128
#error "ink_tree_sums: the tree's first three strides read 8 partials a lane"
#endif
#else
#define GLUE_SG
#endif
#if INK_PREFILL
#define GLUE_T ushort
#define GLUE_LOAD(x) bf16f(x)
#define GLUE_STORE(x) rne_bf16(x)
#else
#define GLUE_T float
#define GLUE_LOAD(x) (x)
#define GLUE_STORE(x) (x)
#endif
// The controllers' mixed rows: GLUE_T, or fp32 under INK_QUANT - MIX_IN the mix's x as the bf16 form passes it on.
#if INK_QUANT
#define MIX_T float
#define MIX_LOAD(x) (x)
#define MIX_STORE(x) (x)
#define MIX_IN(x) bf16f(rne_bf16(x))
#else
#define MIX_T GLUE_T
#define MIX_LOAD(x) GLUE_LOAD(x)
#define MIX_STORE(x) GLUE_STORE(x)
#define MIX_IN(x) GLUE_STORE(x)
#endif

#if INK_QUANT
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_char : enable
#include "prefill/pf_rotq.h"
#define WG_Q 144
#define GLUE_SG_Q __attribute__((intel_reqd_sub_group_size(16)))
#define QS_ROW (INK_G64 ? H / 64 : 1)   /* xs words a row */
#ifdef RQ_DUMP
#define QUANT_ARGS , __global uchar* restrict xq, __global float* restrict xs, __global float* restrict dump
#define DUMP_PARAM , __global float* dump
#define DUMP_ROW(at) , dump + (at)
#else
#define QUANT_ARGS , __global uchar* restrict xq, __global float* restrict xs
#define DUMP_PARAM
#define DUMP_ROW(at)
#endif
// ink_int8.cl's D_K: a fixed pseudo-random sign a k (bit 15 of a Knuth multiplicative hash).
inline float ink_sign(uint k) { return ((k * 2654435761u) >> 15) & 1u ? -1.0f : 1.0f; }
// The sub-group's 256 values v (lane l's v[j] = element 16 j + l of block b, the fp32 value x its sign) rotated and
// scaled: ink_int8.cl's ink_fwht256, the same butterflies in the same order.
__attribute__((always_inline)) inline void ink_rot256(__private float* v) {
  rq_fwht(v, 16u);
  rq_scale(v, 16u, RQ_SCALE_256);
}
// A row kernel's second phase, every lane of its nine sub-groups: sub-group b takes block b of the row's fp32 values
// y (local memory, behind the caller's barrier), rotates it and writes its int8 words; `red` meets the sub-groups'
// maxima for the row's one scale.
__attribute__((always_inline)) inline void ink_rotq_row(__local const float* y, __local float* red,
                                                        __global uchar* xq, __global float* xs DUMP_PARAM) {
  const uint b = get_sub_group_id(), l = get_sub_group_local_id();
  float v[16];
#pragma unroll
  for (uint j = 0; j < 16u; ++j) {
    const uint k = 256u * b + 16u * j + l;
#ifdef RQ_DUMP
    dump[k] = y[k];
#endif
    v[j] = y[k] * ink_sign(k);
  }
  ink_rot256(v);
#if INK_G64
  rq_store_g64(v, 16u, xq + 256u * b, xs + 4u * b, 1u);
#else
  float amax = rq_amax(v, 16u);
  if (l == 0u) red[b] = amax;
  barrier(CLK_LOCAL_MEM_FENCE);
  amax = 0.0f;
  for (uint i = 0; i < H / 256; ++i) amax = fmax(amax, red[i]);
  const float scale = amax / 127.0f;
  const float iv = scale == 0.0f ? 0.0f : 1.0f / scale;
  if (b == 0u && l == 0u) *xs = scale;
  rq_store_row(v, 16u, iv, xq + 256u * b);
#endif
}
#else
#define WG_Q WG
#define GLUE_SG_Q
#define QUANT_ARGS
#endif

// Finished states stay in the bank. An optional final state is the working
// residual, so the caller can mix it in place without copying it to the bank.
inline const __global float* ink_depth_row(__global const float* states, __global const float* last,
                                           uint s, uint count, uint rows, uint row) {
  return last && s + 1 == count ? last + (size_t)row * H : states + ((size_t)s * rows + row) * H;
}

#if INK_PREFILL
#define SCALE_ROWS 1
inline void ink_depth_scales(__global const float* states, __global const float* last,
                             __global const float* query, uint count, uint rows,
                             uint r, uint q, uint lane, float eps, __local float* dots, __local float* squares,
                             __local float* scale, __local float* score) {
  for (uint s = 0; s < count; ++s) {
    const __global float* h = ink_depth_row(states, last, s, count, rows, r);
    float sum = 0.0f, dot = 0.0f;
    ROW_LOOP(i) {
      sum += h[i] * h[i];
      dot += query[(size_t)q * H + i] * h[i];
    }
    ROW_PUT(squares[lane], sum);
    ROW_PUT(dots[lane], dot);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint stride = WG / 2; stride; stride >>= 1) {
      if (lane < stride) {
        squares[lane] += squares[lane + stride];
        dots[lane] += dots[lane + stride];
      }
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    if (lane == 0) {
      scale[s] = 1.0f / sqrt(squares[0] / H + eps);
      score[s] = dots[0] * scale[s] / sqrt((float)H);
    }
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane == 0) {
    float high = score[0], total = 0.0f;
    for (uint s = 1; s < count; ++s) high = fmax(high, score[s]);
    for (uint s = 0; s < count; ++s) {
      score[s] = exp(score[s] - high);
      total += score[s];
    }
    for (uint s = 0; s < count; ++s) scale[s] *= score[s] / total;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
#else
// Decode: every state's two sums in one pass and one tree - each state's own sums in its own order, so bitwise the
// state-at-a-time form above; dots and squares hold BANK rows of WG. The caller writes them again after a barrier.
#define SCALE_ROWS BANK
inline void ink_depth_scales(__global const float* states, __global const float* last,
                             __global const float* query, uint count, uint rows,
                             uint r, uint q, uint lane, float eps, __local float* dots, __local float* squares,
                             __local float* scale, __local float* score) {
  float sum[BANK], dot[BANK];
  __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s) sum[s] = dot[s] = 0.0f;
  ROW_LOOP(i) {
    const float w = query[(size_t)q * H + i];
    __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s)
      if (s < count) {
        const float h = ink_depth_row(states, last, s, count, rows, r)[i];
        sum[s] += h * h;
        dot[s] += w * h;
      }
  }
  ink_tree_sums(sum, count, lane, squares);
  ink_tree_sums(dot, count, lane, dots);
  if (lane == 0) {
    for (uint s = 0; s < count; ++s) {
      scale[s] = 1.0f / sqrt(sum[s] / H + eps);
      score[s] = dot[s] * scale[s] / sqrt((float)H);
    }
    float high = score[0], total = 0.0f;
    for (uint s = 1; s < count; ++s) high = fmax(high, score[s]);
    for (uint s = 0; s < count; ++s) {
      score[s] = exp(score[s] - high);
      total += score[s];
    }
    for (uint s = 0; s < count; ++s) scale[s] *= score[s] / total;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}
#endif

inline float ink_depth_value(__global const float* states, __global const float* last, const __local float* scale,
                             uint count, uint rows, uint row, uint i) {
  float sum = 0.0f;
  for (uint s = 0; s < count; ++s) sum += scale[s] * ink_depth_row(states, last, s, count, rows, row)[i];
  return sum;
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
GLUE_SG
__kernel void ink_depth_mix(__global const float* states, __global const float* query,
                            __global float* output, uint count, uint rows, float eps, __global const float* last) {
  const uint r = get_group_id(0), q = get_group_id(1), lane = get_local_id(0);
  __local float dots[SCALE_ROWS * WG], squares[SCALE_ROWS * WG], scale[BANK], score[BANK];
  ink_depth_scales(states, last, query, count, rows, r, q, lane, eps, dots, squares, scale, score);
  ROW_LOOP(i)
    output[((size_t)q * rows + r) * H + i] = ink_depth_value(states, last, scale, count, rows, r, i);
}

// Fuse the mixed residual with the projection's weighted RMS and BF16 pack.
__attribute__((reqd_work_group_size(WG_Q, 1, 1)))
GLUE_SG GLUE_SG_Q
__kernel void ink_depth_mix_norm(__global const float* states, __global const float* query,
                                 __global ushort* output, uint count, uint rows, float eps,
                                 __global const float* gamma0, __global const float* gamma1,
                                 __global const float* gamma2, __global const float* last PF_ROW0_ARG QUANT_ARGS) {
  const uint r = MIX_ROW, q = MIX_STREAM, lane = get_local_id(0);
  __local float dots[SCALE_ROWS * WG], squares[SCALE_ROWS * WG], scale[BANK], score[BANK], mixed[H];
#if INK_QUANT
  __local float red[H / 256];
#endif
  ink_depth_scales(states, last, query, count, rows, r, q, lane, 1e-6f, dots, squares, scale, score);
  float sum = 0.f;
  ROW_LOOP(i) {
    const float value = ink_depth_value(states, last, scale, count, rows, r, i);
    mixed[i] = value;
    sum += value * value;
  }
#if INK_PREFILL
  ROW_PUT(squares[lane], sum);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = WG / 2; s; s >>= 1) {
    if (lane < s) squares[lane] += squares[lane + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float inv = 1.f / sqrt(squares[0] / H + eps);
#else
  ink_tree_sums(&sum, 1, lane, squares);
  const float inv = 1.f / sqrt(sum / H + eps);
#endif
  const __global float* gamma = q == 0 ? gamma0 : q == 1 ? gamma1 : gamma2;
#if INK_QUANT
  const size_t qrow = (size_t)q * rows + r;
  ROW_LOOP(i) {   // the normed fp32 value over mixed[i] (each word one lane's), and its bf16 row
    const float y = (mixed[i] * inv) * gamma[i];
    output[qrow * H + i] = rne_bf16(y);
    mixed[i] = y;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  ink_rotq_row(mixed, red, xq + qrow * H, xs + qrow * QS_ROW DUMP_ROW(qrow * H));
#else
  ROW_LOOP(i)
    output[((size_t)q * rows + r) * H + i] = rne_bf16((mixed[i] * inv) * gamma[i]);
#endif
}

// One work-group per row. A null message produces an ordinary weighted
// norm. With a message, each arm gets unweighted RMS into one controller A row.
__attribute__((reqd_work_group_size(WG_Q, 1, 1)))
GLUE_SG_Q
__kernel void ink_norm(__global const float* input, __global const float* message,
                       __global const float* gamma, __global ushort* out, float eps QUANT_ARGS) {
  const uint row = get_group_id(0), lane = get_local_id(0);
  const uint arms = message ? 2 : 1;
  __local float sums[WG];
#if INK_QUANT
  __local float normed[H], red[H / 256];
#endif
  for (uint a = 0; a < arms; ++a) {
    const __global float* x = (a ? message : input) + (size_t)row * H;
    float local_sum = 0.f;
    ROW_LOOP(i) local_sum += x[i] * x[i];
    ROW_PUT(sums[lane], local_sum);
    barrier(CLK_LOCAL_MEM_FENCE);
    for (uint s = WG / 2; s; s >>= 1) {
      if (lane < s) sums[lane] += sums[lane + s];
      barrier(CLK_LOCAL_MEM_FENCE);
    }
    const float inv = 1.f / sqrt(sums[0] / H + eps);
#if INK_QUANT
    if (!message) {   // uniform: the plain weighted norm's row is a linear's int8 operand too
      ROW_LOOP(i) {
        const float y = (x[i] * inv) * (gamma ? gamma[i] : 1.f);
        out[(size_t)row * H + i] = rne_bf16(y);
        normed[i] = y;
      }
      barrier(CLK_LOCAL_MEM_FENCE);
      ink_rotq_row(normed, red, xq + (size_t)row * H, xs + (size_t)row * QS_ROW DUMP_ROW((size_t)row * H));
    } else
#endif
    ROW_LOOP(i)
      out[((size_t)row * arms + a) * H + i] = rne_bf16((x[i] * inv) * (gamma ? gamma[i] : 1.f));
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// The controller's down, gain and forget projections use the shared bf16 GEMV.
__kernel void ink_controller_blend(__global const float* input, __global const float* message,
                                   __global const float* forget, __global const float* gain,
                                   __global float* out) {
  const size_t i = get_global_id(0);
  out[i] = (1.f - tanh(forget[i])) * input[i] + tanh(gain[i]) * message[i];
}

// BATCH_ROWS (the decode build of Inkling's row steps; undefined elsewhere): rows of several requests - the row table
// `rows` (runtime::BatchRowTable, BROW_* words; a request's rows one run) and the requests' history stride after the
// arguments. ink_post_conv's row reads its run's earlier rows, then its request's history (history + request x
// hist_stride); ink_commit_conv commits each run (grid z: a row, the run's first acts) - its accepted rows the table's
// BROW_ACC word, the step's rows Control::n_active - into its request's histories (k / v + request x kv_stride, attn /
// mlp + request x h_stride). A run's values are the one-request kernels'.
#if defined(BATCH_ROWS) && (INK_PREFILL || !defined(BROW_WORDS) || !defined(BROW_ACC))
#error "ink_glue BATCH_ROWS: the decode build, with the row table's BROW_* words"
#endif
#ifdef BATCH_ROWS
// How many rows of row r's run come before it, up to the convolution's 3.
inline uint run_back(__global const uint* rows, uint r) {
  const uint req = rows[r * BROW_WORDS + BROW_SLOT];
  uint back = 0;
  while (back < min(r, 3u) && rows[(r - back - 1u) * BROW_WORDS + BROW_SLOT] == req) ++back;
  return back;
}
#endif

// A static post-sublayer convolution over current rows and three committed
// rows. Weights are chronological [channel][4], the newest tap last.
__kernel void ink_post_conv(__global const float* input, __global const float* history,
                            __global const float* taps, __global const float* residual,
                            __global float* out, __global ushort* draft_tap PF_ROW0_ARG
#ifdef BATCH_ROWS
                            , __global const uint* rows, uint hist_stride
#endif
                            ) {
  const uint i = get_global_id(0), r = get_global_id(1) + PF_ROW0;
  float sum = 0.f;
#ifdef BATCH_ROWS
  const uint back = run_back(rows, r);
  history += (size_t)rows[r * BROW_WORDS + BROW_SLOT] * hist_stride;
  for (uint tap = 0; tap < 4; ++tap) {
    const int lag = (int)tap - 3, t = (int)back + lag;
    const float x = t < 0 ? history[(t + 3) * H + i] : input[((int)r + lag) * H + i];
    sum += taps[i * 4 + tap] * x;
  }
#else
  for (uint tap = 0; tap < 4; ++tap) {
    const int t = (int)r + (int)tap - 3;
    const float x = t < 0 ? history[(t + 3) * H + i] : input[t * H + i];
    sum += taps[i * 4 + tap] * x;
  }
#endif
  const size_t at = (size_t)r * H + i;
  const float value = (input[at] + sum) / sqrt(5.f) + (residual ? residual[at] : 0.f);
  out[at] = value;
  if (draft_tap) draft_tap[(size_t)r * 4 * H + i] = rne_bf16(value);
}

// One launch shifts all four three-row histories at every visit. Each
// work-item owns a channel, so the accepted prefix can be applied in place. A non-null `accepted` holds the
// accepted rows on the device (a drafted round's ink_accept) in place of `committed`.
#ifdef BATCH_ROWS
__kernel void ink_commit_conv(__global const float* pending, __global float* k, __global float* v,
                              __global float* attn, __global float* mlp, __global const uint* ctrl,
                              __global const uint* table, uint kv_stride, uint h_stride) {
  const uint r = get_group_id(2), rows = ctrl[CTRL_NACT];
  if (r >= rows) return;
  const uint req = table[r * BROW_WORDS + BROW_SLOT];
  if (r > 0 && table[(r - 1) * BROW_WORDS + BROW_SLOT] == req) return;   // not its run's first row
  const uint committed = table[r * BROW_WORDS + BROW_ACC];
  const uint visit = get_group_id(1), i = get_global_id(0);
  const uint kv = INK_KV_N;
  const uint width = i < 2 * kv ? kv : H;
  const uint offset = i < kv ? 0 : i < 2 * kv ? kv : i < 2 * kv + H ? 2 * kv : 2 * kv + H;
  const uint d = i - offset;
  __global float* history = i < kv ? k + (size_t)req * kv_stride : i < 2 * kv ? v + (size_t)req * kv_stride
                          : i < 2 * kv + H ? attn + (size_t)req * h_stride : mlp + (size_t)req * h_stride;
  history += (size_t)visit * 3 * width;
  pending += (size_t)rows * (visit * 2 * (kv + H) + offset) + (size_t)r * width;   // the run's rows
#else
__kernel void ink_commit_conv(__global const float* pending, __global float* k, __global float* v,
                              __global float* attn, __global float* mlp, uint rows, uint committed,
                              __global const uint* accepted) {
  if (accepted) committed = *accepted;
  const uint visit = get_group_id(1), i = get_global_id(0);
  const uint kv = INK_KV_N;
  const uint width = i < 2 * kv ? kv : H;
  const uint offset = i < kv ? 0 : i < 2 * kv ? kv : i < 2 * kv + H ? 2 * kv : 2 * kv + H;
  const uint d = i - offset;
  __global float* history = i < kv ? k : i < 2 * kv ? v : i < 2 * kv + H ? attn : mlp;
  history += (size_t)visit * 3 * width;
  pending += (size_t)rows * (visit * 2 * (kv + H) + offset);
#endif
  float next[3];
  for (uint t = 0; t < 3; ++t) {
    const uint row = t + committed;
    next[t] = row < 3 ? history[(size_t)row * width + d] : pending[(size_t)(row - 3) * width + d];
  }
  for (uint t = 0; t < 3; ++t) history[(size_t)t * width + d] = next[t];
}

#if INK_PREFILL
// `rows` the request's rows, from row `row0` of the chunk's raw rows (their stride `pitch`): a prompt pass of several
// requests commits each one's histories from its own last rows.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ink_prefill_commit_conv(__global const float* pending, __global float* k, __global float* v,
                                     __global float* attn, __global float* mlp, uint rows, uint pitch, uint row0) {
  const uint i = get_global_id(0), kv = INK_KV_N;
  const uint width = i < 2 * kv ? kv : H;
  const uint offset = i < kv ? 0 : i < 2 * kv ? kv : i < 2 * kv + H ? 2 * kv : 2 * kv + H;
  const uint d = i - offset;
  __global float* history = i < kv ? k : i < 2 * kv ? v : i < 2 * kv + H ? attn : mlp;
  pending += (size_t)pitch * offset + (size_t)row0 * width;
  float next[3];
  for (uint t = 0; t < 3; ++t) {
    const uint row = t + rows;
    next[t] = row < 3 ? history[(size_t)row * width + d] : pending[(size_t)(row - 3) * width + d];
  }
  for (uint t = 0; t < 3; ++t) history[(size_t)t * width + d] = next[t];
}
#endif

#if INK_TP
// The prompt pass's all-reduce: both cards' rows rounded to bf16 (ink_pack: the crossing carries 2 bytes a value),
// summed in fp32, card 0's first (both cards add the same bits), into `out`.
__kernel void ink_tp_sum(__global const ushort* first, __global const ushort* second, __global float* out) {
  const size_t i = (size_t)get_global_id(1) * H + get_global_id(0);
  out[i] = bf16f(first[i]) + bf16f(second[i]);
}
#endif

// Token embedding followed by the release's weighted RMS norm. The residual
// walk retains the result in FP32 and each projection packs to BF16.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ink_embed_norm(__global const uint* ctrl, __global const ushort* table,
                              __global const float* gamma, __global float* x, float eps) {
  const uint row = get_group_id(0), lane = get_local_id(0);
#if INK_PREFILL
  const __global ushort* e = table + (size_t)ctrl[row] * H;
#else
  const __global ushort* e = table + (size_t)ctrl[CTRL_CUR + row] * H;
#endif
  __local float squares[WG];
  float ss = 0.f;
  ROW_LOOP(i) {
    const float v = bf16f(e[i]);
    ss += v * v;
  }
  squares[lane] = ss;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = WG / 2; s; s >>= 1) {
    if (lane < s) squares[lane] += squares[lane + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float inv = 1.f / sqrt(squares[0] / H + eps);
  ROW_LOOP(i)
    x[(size_t)row * H + i] = (bf16f(e[i]) * inv) * gamma[i];
}

__kernel void ink_pack(__global const float* x, __global ushort* a) {
  const uint i = get_global_id(0);
  a[i] = rne_bf16(x[i]);
}

__kernel void ink_tap(__global const float* x, __global const ushort* a, __global ushort* tap, uint slot PF_ROW0_ARG) {
  const uint i = get_global_id(0), row = get_global_id(1) + PF_ROW0;
  const size_t at = (size_t)row * H + i;
  tap[((size_t)row * 4 + slot) * H + i] = x ? rne_bf16(x[at]) : a[at];
}

#if INK_CONTROLLER_FUSION
inline float ink_rms_inverse(float sum, uint lane, float eps, __local float* squares) {
#if INK_PREFILL
  ROW_PUT(squares[lane], sum);
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = WG / 2; s; s >>= 1) {
    if (lane < s) squares[lane] += squares[lane + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float inv = 1.f / sqrt(squares[0] / H + eps);
#else
  ink_tree_sums(&sum, 1, lane, squares);
  const float inv = 1.f / sqrt(sum / H + eps);
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  return inv;
}

// Each work-group produces its own row and reads only columns of that row
// in the following depth mix. Other rows are read from the raw projection. In decode each lane reads back only the
// columns it wrote (ROW_LOOP's mapping), so no fence is needed there.
inline void ink_attention_residual(__global float* out, __global const float* raw,
                                   __global const float* history, __global const float* taps,
                                   __global const float* residual, uint row, uint lane) {
  ROW_LOOP(i) {
    float sum = 0.f;
    for (uint tap = 0; tap < 4; ++tap) {
      const int t = (int)row + (int)tap - 3;
      const float x = t < 0 ? history[(t + 3) * H + i] : raw[t * H + i];
      sum += taps[i * 4 + tap] * x;
    }
    const size_t at = (size_t)row * H + i;
    out[at] = (raw[at] + sum) / sqrt(5.f) + (residual ? residual[at] : 0.f);
  }
#if INK_PREFILL
  barrier(CLK_GLOBAL_MEM_FENCE);
#endif
}

__attribute__((reqd_work_group_size(WG_Q, 1, 1)))
GLUE_SG GLUE_SG_Q
__kernel void ink_post_mix_norm(__global const float* bank, __global float* last,
                                 __global const float* query, __global ushort* out,
                                 __global const float* gamma, uint states, uint rows, float eps,
                                 __global const float* raw, __global const float* history,
                                 __global const float* taps, __global const float* residual PF_ROW0_ARG QUANT_ARGS) {
  const uint r = get_group_id(0) + PF_ROW0, lane = get_local_id(0);
  __local float dots[SCALE_ROWS * WG], squares[SCALE_ROWS * WG], scale[BANK], score[BANK], temp[H];
#if INK_QUANT
  __local float red[H / 256];
#endif
#if INK_PREFILL
  ink_attention_residual(last, raw, history, taps, residual, r, lane);
#else
  if (raw) ink_attention_residual(last, raw, history, taps, residual, r, lane);   // else o_proj's epilogue did
#endif
  ink_depth_scales(bank, last, query, states, rows, r, 0, lane, 1e-6f, dots, squares, scale, score);
  float ss = 0.f;
  ROW_LOOP(i) {
    const float x = ink_depth_value(bank, last, scale, states, rows, r, i);
    temp[i] = x;
    ss += x * x;
  }
  const float inv = ink_rms_inverse(ss, lane, eps, squares);
#if INK_QUANT
  ROW_LOOP(i) {   // the normed fp32 value over temp[i] (each word one lane's), and its bf16 row
    const float y = (temp[i] * inv) * gamma[i];
    out[(size_t)r * H + i] = rne_bf16(y);
    temp[i] = y;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  ink_rotq_row(temp, red, xq + (size_t)r * H, xs + (size_t)r * QS_ROW DUMP_ROW((size_t)r * H));
#else
  ROW_LOOP(i)
    out[(size_t)r * H + i] = rne_bf16((temp[i] * inv) * gamma[i]);
#endif
}

// All four message streams for the next pass share its saved midpoint and output.
__attribute__((reqd_work_group_size(WG, 1, 1)))
GLUE_SG
__kernel void ink_cross_mix(__global const float* states, __global const float* q,
                            __global const float* kv, __global float* out, uint rows) {
  const uint r = get_group_id(0), i = get_group_id(1), lane = get_local_id(0);
  const uint stream = i % 4, layer = i / 4;
  const __global float* query = stream == 0 || stream == 3 ? q : kv;
  const uint which = 2 * layer + (stream >= 2);
  __local float dots[SCALE_ROWS * WG], squares[SCALE_ROWS * WG], scale[BANK], score[BANK];
  ink_depth_scales(states, 0, query, 2, rows, r, which, lane, 1e-6f, dots, squares, scale, score);
  ROW_LOOP(c)
    out[((size_t)i * rows + r) * H + c] = ink_depth_value(states, 0, scale, 2, rows, r, c);
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
GLUE_SG
__kernel void ink_mix_cat(__global const float* bank, __global float* last,
                          __global const float* query, __global const GLUE_T* messages,
                          __global MIX_T* mixed, __global ushort* cat,
                          uint states, uint rows, uint shared_mix, float eps,
                          __global const float* raw, __global const float* history,
                          __global const float* taps, __global const float* residual PF_ROW0_ARG) {
  const uint r = MIX_ROW, stream = MIX_STREAM, lane = get_local_id(0);
  const size_t start = ((size_t)stream * rows + r) * H;
  __local float dots[SCALE_ROWS * WG], squares[SCALE_ROWS * WG], scale[BANK], score[BANK], temp[H];
  if (raw) ink_attention_residual(last, raw, history, taps, residual, r, lane);
  ink_depth_scales(bank, last, query, states, rows, r, shared_mix ? 0 : stream, lane, 1e-6f,
                   dots, squares, scale, score);
  float sx = 0.f, sm = 0.f;
  ROW_LOOP(i) {
    const float x = ink_depth_value(bank, last, scale, states, rows, r, i);
    const float msg = GLUE_LOAD(messages[start + i]);
    temp[i] = x;
    mixed[start + i] = MIX_IN(x);
    sx += x * x;
    sm += msg * msg;
  }
  const float rx = ink_rms_inverse(sx, lane, eps, squares);
  const float rm = ink_rms_inverse(sm, lane, eps, squares);
  ROW_LOOP(i) {
    cat[2 * start + i] = rne_bf16(temp[i] * rx);
    cat[2 * start + H + i] = rne_bf16(GLUE_LOAD(messages[start + i]) * rm);
  }
}

__attribute__((reqd_work_group_size(WG, 1, 1)))
GLUE_SG
__kernel void ink_controller_norm(__global const float* mixed, __global const float* messages,
                                  __global const float* fg, __global ushort* out,
                                  __global const float* q_norm, __global const float* k_norm,
                                  __global const float* v_norm, uint rows, float eps) {
  const uint r = get_group_id(0), stream = get_group_id(1), lane = get_local_id(0);
  const size_t start = ((size_t)stream * rows + r) * H;
  const size_t gain = (size_t)get_num_groups(1) * rows * H;
  const __global float* gamma = stream == 0 ? q_norm : stream == 1 ? k_norm : v_norm;
  __local float temp[H], squares[WG];
  float sum = 0.f;
  ROW_LOOP(i) {
    const size_t j = start + i;
    const float x = (1.f - tanh(fg[j])) * mixed[j] + tanh(fg[gain + j]) * messages[j];
    temp[i] = x;
    sum += x * x;
  }
  const float inv = ink_rms_inverse(sum, lane, eps, squares);
  ROW_LOOP(i)
    out[start + i] = rne_bf16((temp[i] * inv) * gamma[i]);
}
#endif

#if INK_PREFILL
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
// ink_prefill_controller - a prompt chunk's controller gates and norm in one pass, for 8 rows of one stream:
// f = rank . forget^T and g = rank . gain^T (K = 64) by DPAS in pf_gemm's chain (k16 steps ascending from zero,
// the same bf16 operands, so the sums are its fp32 words), x = (1 - tanh f) mixed + tanh g message (ink_controller_norm's
// expression), and each row's RMS in ink_controller_norm's order: sub-group s takes the atoms s, s + 8, ..., so lane
// l of it sums columns 16 s + l + 128 k in ascending k exactly as that kernel's lane 16 s + l, then the same tree.
// The f / g rows never reach memory; x waits in `mixed` (each word read, then written, by one lane) for the scale.
// Weights are the release's bf16 tiles [N / 16][K][16].
#define CR 64
#define CTRL_ATOMS (H / 16)
__attribute__((reqd_work_group_size(WG, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void ink_prefill_controller(__global const ushort* rank, __global MIX_T* mixed,
                                     __global const GLUE_T* messages, __global ushort* out,
                                     __global const ushort* f0, __global const ushort* f1,
                                     __global const ushort* f2, __global const ushort* g0,
                                     __global const ushort* g1, __global const ushort* g2,
                                     __global const float* q_norm, __global const float* k_norm,
                                     __global const float* v_norm, uint rows, float eps, uint row0 QUANT_ARGS) {
  const uint r0 = row0 + get_group_id(0) * 8, stream = get_group_id(1);
  const uint sg = get_sub_group_id(), l = get_sub_group_local_id(), lane = get_local_id(0);
  __global const ushort* fw = stream == 0 ? f0 : stream == 1 ? f1 : f2;
  __global const ushort* gw = stream == 0 ? g0 : stream == 1 ? g1 : g2;
  const __global float* gamma = stream == 0 ? q_norm : stream == 1 ? k_norm : v_norm;
  __local float squares[8][WG];
  __local float inv[8];
  short8 a[CR / 16];   // lane = k within the k16 step, component = row
#pragma unroll
  for (uint kk = 0; kk < CR / 16; ++kk) {
    ushort t[8];
#pragma unroll
    for (uint r = 0; r < 8; ++r)
      t[r] = rank[((size_t)stream * rows + min(r0 + r, rows - 1)) * CR + 16 * kk + l];
    a[kk] = as_short8(vload8(0, t));
  }
  float sum[8];
#pragma unroll
  for (uint r = 0; r < 8; ++r) sum[r] = 0.f;
  for (uint atom = sg; atom < CTRL_ATOMS; atom += WG / 16) {
    float8 f = (float8)(0.0f), gv = (float8)(0.0f);
#pragma unroll
    for (uint kk = 0; kk < CR / 16; ++kk) {
      const size_t at = (size_t)atom * CR * 16 + kk * 256;
      const ushort8 flo = intel_sub_group_block_read_us8(fw + at), fhi = intel_sub_group_block_read_us8(fw + at + 128);
      const ushort8 glo = intel_sub_group_block_read_us8(gw + at), ghi = intel_sub_group_block_read_us8(gw + at + 128);
      const int8 fb = as_int8((uint8)((uint)flo.s0 | (uint)flo.s1 << 16, (uint)flo.s2 | (uint)flo.s3 << 16,
                                      (uint)flo.s4 | (uint)flo.s5 << 16, (uint)flo.s6 | (uint)flo.s7 << 16,
                                      (uint)fhi.s0 | (uint)fhi.s1 << 16, (uint)fhi.s2 | (uint)fhi.s3 << 16,
                                      (uint)fhi.s4 | (uint)fhi.s5 << 16, (uint)fhi.s6 | (uint)fhi.s7 << 16));
      const int8 gb = as_int8((uint8)((uint)glo.s0 | (uint)glo.s1 << 16, (uint)glo.s2 | (uint)glo.s3 << 16,
                                      (uint)glo.s4 | (uint)glo.s5 << 16, (uint)glo.s6 | (uint)glo.s7 << 16,
                                      (uint)ghi.s0 | (uint)ghi.s1 << 16, (uint)ghi.s2 | (uint)ghi.s3 << 16,
                                      (uint)ghi.s4 | (uint)ghi.s5 << 16, (uint)ghi.s6 | (uint)ghi.s7 << 16));
      f = intel_sub_group_bf16_bf16_matrix_mad_k16(a[kk], fb, f);
      gv = intel_sub_group_bf16_bf16_matrix_mad_k16(a[kk], gb, gv);
    }
    float fr[8], gr[8];
    vstore8(f, 0, fr);
    vstore8(gv, 0, gr);
    const uint col = atom * 16 + l;
#pragma unroll
    for (uint r = 0; r < 8; ++r) {
      const size_t j = ((size_t)stream * rows + min(r0 + r, rows - 1)) * H + col;
      const float x = (1.f - tanh(fr[r])) * MIX_LOAD(mixed[j]) + tanh(gr[r]) * GLUE_LOAD(messages[j]);
      sum[r] += x * x;
      if (r0 + r < rows) mixed[j] = MIX_STORE(x);
    }
  }
#pragma unroll
  for (uint r = 0; r < 8; ++r) squares[r][lane] = sum[r];
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint st = WG / 2; st; st >>= 1) {
    if (lane < st)
#pragma unroll
      for (uint r = 0; r < 8; ++r) squares[r][lane] += squares[r][lane + st];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  if (lane < 8) inv[lane] = 1.f / sqrt(squares[lane][0] / H + eps);
#if INK_QUANT
  barrier(CLK_LOCAL_MEM_FENCE | CLK_GLOBAL_MEM_FENCE);   // a row's sub-group reads every lane's words of `mixed`
#else
  barrier(CLK_LOCAL_MEM_FENCE);
#endif
#if INK_QUANT
  // sub-group sg owns row r0 + sg: its 16 lanes take the row's nine 256-blocks in turn (lane l's v[j] = element
  // 16 j + l of the block), the normed fp32 value from `mixed` - its bf16 row, then its sign, rotation and int8 words.
  // No barrier from here: nothing below is shared between sub-groups.
  if (r0 + sg >= rows) return;   // uniform in the sub-group: past the chunk's rows
  const size_t base = ((size_t)stream * rows + r0 + sg) * H;
  const float ir = inv[sg];
#if INK_G64
#define CTRL_PASSES 1u
#else
#define CTRL_PASSES 2u
#endif
  float iv = 0.0f, amax = 0.0f;
  for (uint pass = 0; pass < CTRL_PASSES; ++pass) {
    for (uint b = 0; b < H / 256; ++b) {
      float v[16];
#pragma unroll
      for (uint j = 0; j < 16u; ++j) {
        const uint k = 256u * b + 16u * j + l;
        const float y = (mixed[base + k] * ir) * gamma[k];
        if (pass == 0u) {
          out[base + k] = rne_bf16(y);
#ifdef RQ_DUMP
          dump[base + k] = y;
#endif
        }
        v[j] = y * ink_sign(k);
      }
      ink_rot256(v);
#if INK_G64
      rq_store_g64(v, 16u, xq + base + 256u * b, xs + (base / H) * QS_ROW + 4u * b, 1u);
#else
      if (pass == 0u)
        amax = fmax(amax, rq_amax(v, 16u));
      else
        rq_store_row(v, 16u, iv, xq + base + 256u * b);
#endif
    }
#if !INK_G64
    const float scale = amax / 127.0f;   // the row's maximum after the first pass
    iv = scale == 0.0f ? 0.0f : 1.0f / scale;
    if (pass == 0u && l == 0u) xs[base / H] = scale;
#endif
  }
#undef CTRL_PASSES
#else
  for (uint r = 0; r < 8 && r0 + r < rows; ++r)
    for (uint i = lane; i < H; i += WG) {
      const size_t j = ((size_t)stream * rows + r0 + r) * H + i;
      out[j] = rne_bf16((GLUE_LOAD(mixed[j]) * inv[r]) * gamma[i]);
    }
#endif
}

// The prompt pass's row kernels for a window controller's shared mix and the cross-pass messages: one work-group a
// row makes every stream of it, so each depth state's squares are summed once for all of the row's queries (a shared
// mix's x once). The arithmetic is ink_depth_scales / ink_depth_value / ink_rms_inverse's term for term: each
// state's squares and each query's dots in the same lane order, every total by the same stride tree (the row's
// totals side by side, one barrier a stride), the scales' softmax in the same steps - so bitwise the
// stream-a-work-group kernels above.
#define QMAX 4
#define TREE_ROWS (BANK * (1 + QMAX))

// The stride tree over rows j < n of scratch (WG partials each); the totals land in scratch[j * WG]. The caller wrote
// the partials; the totals are read before scratch is written again (a barrier between).
inline void ink_pf_tree(__local float* scratch, uint n, uint lane) {
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint stride = WG / 2; stride; stride >>= 1) {
    if (lane < stride)
      for (uint j = 0; j < TREE_ROWS; ++j)
        if (j < n) scratch[j * WG + lane] += scratch[j * WG + lane + stride];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
}

// The depth mix's scales of nq queries (q[j]: query j's row) over count states of row r, each state read once for
// them all. scratch: count * (1 + nq) rows of WG.
inline void ink_pf_scales(__global const float* states, __global const float* last,
                          __global const float* const* q, uint nq, uint count, uint rows, uint r, uint lane,
                          __local float* scratch, float scale[QMAX][BANK]) {
  float sq[BANK], dot[QMAX][BANK];
  for (uint s = 0; s < BANK; ++s) {
    sq[s] = 0.0f;
    for (uint j = 0; j < QMAX; ++j) dot[j][s] = 0.0f;
  }
  for (uint i = lane; i < H; i += WG) {
    float w[QMAX];
    for (uint j = 0; j < QMAX; ++j)
      if (j < nq) w[j] = q[j][i];
    for (uint s = 0; s < BANK; ++s)
      if (s < count) {
        const float h = ink_depth_row(states, last, s, count, rows, r)[i];
        sq[s] += h * h;
        for (uint j = 0; j < QMAX; ++j)
          if (j < nq) dot[j][s] += w[j] * h;
      }
  }
  const uint stride = 1 + nq;
  for (uint s = 0; s < BANK; ++s)
    if (s < count) {
      scratch[s * stride * WG + lane] = sq[s];
      for (uint j = 0; j < QMAX; ++j)
        if (j < nq) scratch[(s * stride + 1 + j) * WG + lane] = dot[j][s];
    }
  ink_pf_tree(scratch, count * stride, lane);
  for (uint j = 0; j < QMAX; ++j)
    if (j < nq) {
      float score[BANK];
      for (uint s = 0; s < BANK; ++s)
        if (s < count) {
          scale[j][s] = 1.0f / sqrt(scratch[s * stride * WG] / H + 1e-6f);
          score[s] = scratch[(s * stride + 1 + j) * WG] * scale[j][s] / sqrt((float)H);
        }
      float high = score[0], total = 0.0f;
      for (uint s = 1; s < BANK; ++s)
        if (s < count) high = fmax(high, score[s]);
      for (uint s = 0; s < BANK; ++s)
        if (s < count) {
          score[s] = exp(score[s] - high);
          total += score[s];
        }
      for (uint s = 0; s < BANK; ++s)
        if (s < count) scale[j][s] *= score[s] / total;
    }
}

inline float ink_pf_value(__global const float* states, __global const float* last, const float* scale,
                          uint count, uint rows, uint r, uint i) {
  float sum = 0.0f;
  for (uint s = 0; s < BANK; ++s)
    if (s < count) sum += scale[s] * ink_depth_row(states, last, s, count, rows, r)[i];
  return sum;
}

// ink_mix_cat of a window visit's attention controller a row: a shared mix, so one x serves its three streams.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ink_prefill_mix_cat(__global const float* bank, __global const float* last,
                                  __global const float* query, __global const GLUE_T* messages,
                                  __global MIX_T* mixed, __global ushort* cat, uint count, uint rows, float eps,
                                  uint row0) {
  const uint r = row0 + get_group_id(0), lane = get_local_id(0);
  __local float scratch[BANK * 2 * WG], temp[H];
  __global const float* q[QMAX] = {query};
  float scale[QMAX][BANK];
  ink_pf_scales(bank, last, q, 1, count, rows, r, lane, scratch, scale);
  float sx = 0.f, sm[3] = {0.f, 0.f, 0.f};
  for (uint i = lane; i < H; i += WG) {
    const float x = ink_pf_value(bank, last, scale[0], count, rows, r, i);
    temp[i] = x;
    sx += x * x;
    for (uint st = 0; st < 3; ++st) {
      const size_t at = ((size_t)st * rows + r) * H + i;
      const float msg = GLUE_LOAD(messages[at]);
      mixed[at] = MIX_IN(x);
      sm[st] += msg * msg;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);   // the scales' totals read; scratch again
  scratch[lane] = sx;
  for (uint st = 0; st < 3; ++st) scratch[(1 + st) * WG + lane] = sm[st];
  ink_pf_tree(scratch, 4, lane);
  const float rx = 1.f / sqrt(scratch[0] / H + eps);
  for (uint st = 0; st < 3; ++st) {
    const float rm = 1.f / sqrt(scratch[(1 + st) * WG] / H + eps);
    const size_t start = ((size_t)st * rows + r) * H;
    for (uint i = lane; i < H; i += WG) {
      cat[2 * start + i] = rne_bf16(temp[i] * rx);
      cat[2 * start + H + i] = rne_bf16(GLUE_LOAD(messages[start + i]) * rm);
    }
  }
}

// ink_cross_mix a row: the four message streams over the saved midpoint and the previous pass's output.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ink_prefill_cross_mix(__global const float* states, __global const float* qs,
                                    __global const float* kv, __global GLUE_T* out, uint rows,
                                    __global const float* last, uint layer, uint row0) {
  const uint r = row0 + get_group_id(0), lane = get_local_id(0);
  __local float scratch[2 * 5 * WG];
  __global const float* q[QMAX] = {qs + (size_t)(2 * layer) * H, kv + (size_t)(2 * layer) * H,
                                   kv + (size_t)(2 * layer + 1) * H, qs + (size_t)(2 * layer + 1) * H};
  float scale[QMAX][BANK];
  ink_pf_scales(states, last, q, 4, 2, rows, r, lane, scratch, scale);
  for (uint i = lane; i < H; i += WG)
    for (uint j = 0; j < 4; ++j)
      out[((size_t)j * rows + r) * H + i] = GLUE_STORE(ink_pf_value(states, last, scale[j], 2, rows, r, i));
}
#endif

#if INK_GLUE_SPLIT
#if INK_PREFILL || !INK_CONTROLLER_FUSION
#error "INK_GLUE_SPLIT: the decode build with the controller kernels"
#endif
// Decode's one-row mixes and norms with their row spread over SPLIT_PARTS work-groups of one sub-group each (one
// work-group a row sat on one Xe core, waiting on its loads). Global lane L = 16 part + l keeps ROW_LOOP's mapping
// (columns L + WG k), so each lane's sums are the one-work-group kernels' lane sums, and every reduction is
// ink_tree_sums' tree over those WG partials read back from `parts`: the same additions in the same order, bitwise
// ink_depth_mix_norm, ink_post_mix_norm, ink_mix_cat and ink_controller_norm. A dependent reduction is a new launch.
// Grid (SPLIT_PARTS, rows, streams); `parts` holds a (stream, row)'s partial rows of WG, `out_parts` the next phase's.
// The loads are unguarded (a state past `count` reads state 0 and its sums are dropped by a select) and the pointers
// restrict, so a lane's reads are in flight together rather than one after another.
#define SPLIT_PARTS (WG / 16)
#define SPLIT_ROW get_group_id(1)
#define SPLIT_STREAM get_group_id(2)
#define SPLIT_LANE (get_group_id(0) * 16 + get_local_id(0))
#define SPLIT_SCALE_SUMS (2 * BANK)

// ink_tree_sums' total of one row of WG partials: sub-group lane l adds column l in the tree's first three strides,
// then the shuffles.
inline float ink_split_tree(__global const float* v) {
  v += get_sub_group_local_id();
  float w = ((v[0] + v[64]) + (v[32] + v[96])) + ((v[16] + v[80]) + (v[48] + v[112]));
  for (uint s = 8; s; s >>= 1) w += intel_sub_group_shuffle_down(w, w, s);
  return sub_group_broadcast(w, 0);
}

// ink_depth_scales' scales from its partial sums (squares first, then dots), in every lane.
inline void ink_split_scales(__global const float* parts, uint count, float eps, float* scale) {
  float score[BANK];
  for (uint s = 0; s < count; ++s) {
    const float sum = ink_split_tree(parts + s * WG), dot = ink_split_tree(parts + (BANK + s) * WG);
    scale[s] = 1.0f / sqrt(sum / H + eps);
    score[s] = dot * scale[s] / sqrt((float)H);
  }
  float high = score[0], total = 0.0f;
  for (uint s = 1; s < count; ++s) high = fmax(high, score[s]);
  for (uint s = 0; s < count; ++s) {
    score[s] = exp(score[s] - high);
    total += score[s];
  }
  for (uint s = 0; s < count; ++s) scale[s] *= score[s] / total;
}

// The states' rows; past `count`, state 0's (read, never used).
#define SPLIT_ROWS(rowp, states, last, count, rows, r)                                              \
  const __global float* restrict rowp[BANK];                                                       \
  __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s)                              \
    rowp[s] = ink_depth_row(states, last, s < count ? s : 0, count, rows, r);

// ink_depth_value's sum: the same terms in the same order, the ones past `count` not added.
inline float ink_split_value(const __global float* restrict* rowp, const float* scale, uint count, uint i) {
  float h[BANK];
  __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s) h[s] = rowp[s][i];
  float sum = 0.0f;
  __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s) {
    const float t = scale[s] * h[s];
    sum = s < count ? sum + t : sum;
  }
  return sum;
}

// Phase 1 of every mix: each state's squares and dots with the stream's query (`shared`: query 0 for all streams).
__attribute__((reqd_work_group_size(16, 1, 1)))
GLUE_SG
__kernel void ink_split_sums(__global const float* restrict states, __global const float* restrict last,
                             __global const float* restrict query, __global float* restrict parts, uint count,
                             uint rows, uint shared) {
  const uint r = SPLIT_ROW, stream = SPLIT_STREAM, lane = SPLIT_LANE, q = shared ? 0 : stream;
  SPLIT_ROWS(rowp, states, last, count, rows, r)
  const __global float* restrict w = query + (size_t)q * H;
  float sum[BANK], dot[BANK];
  __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s) sum[s] = dot[s] = 0.0f;
  ROW_LOOP(i) {
    const float wi = w[i];
    __attribute__((opencl_unroll_hint)) for (uint s = 0; s < BANK; ++s) {
      const float h = rowp[s][i];
      sum[s] += h * h;
      dot[s] += wi * h;
    }
  }
  parts += ((size_t)stream * rows + r) * SPLIT_SCALE_SUMS * WG + lane;
  for (uint s = 0; s < count; ++s) {
    parts[s * WG] = sum[s];
    parts[(BANK + s) * WG] = dot[s];
  }
}

// Phase 2 of ink_depth_mix_norm / ink_post_mix_norm: the mixed row into `mixed` (fp32), a work-item a value over
// the row (grid (H / WG, rows, streams); each sub-group its own copy of the scales); its squares are
// ink_split_squares' launch. Bitwise the split lanes' values and sums.
__attribute__((reqd_work_group_size(WG, 1, 1)))
GLUE_SG
__kernel void ink_split_mix(__global const float* restrict states, __global const float* restrict last,
                            __global const float* restrict parts, __global float* restrict mixed, uint count,
                            uint rows) {
  const uint r = get_group_id(1), stream = get_group_id(2);
  const size_t row = (size_t)stream * rows + r;
  SPLIT_ROWS(rowp, states, last, count, rows, r)
  float scale[BANK];
  ink_split_scales(parts + row * SPLIT_SCALE_SUMS * WG, count, 1e-6f, scale);
  const uint i = get_global_id(0);
  mixed[row * H + i] = ink_split_value(rowp, scale, count, i);
}

// Phase 3: the weighted norm and bf16 pack (gamma by stream, as ink_depth_mix_norm).
__attribute__((reqd_work_group_size(16, 1, 1)))
GLUE_SG
__kernel void ink_split_norm(__global const float* restrict mixed, __global const float* restrict parts,
                             __global ushort* restrict output,
                             uint rows, float eps, __global const float* gamma0, __global const float* gamma1,
                             __global const float* gamma2) {
  const uint r = SPLIT_ROW, q = SPLIT_STREAM, lane = SPLIT_LANE;
  const size_t row = (size_t)q * rows + r;
  const float inv = 1.f / sqrt(ink_split_tree(parts + row * WG) / H + eps);
  const __global float* gamma = q == 0 ? gamma0 : q == 1 ? gamma1 : gamma2;
  ROW_LOOP(i)
    output[row * H + i] = rne_bf16((mixed[row * H + i] * inv) * gamma[i]);
}

// Phase 2 of ink_mix_cat: the mixed row into `mixed`, a work-item a value as ink_split_mix; then each lane's squares
// of it and of the message (ink_split_cat_squares).
__attribute__((reqd_work_group_size(WG, 1, 1)))
GLUE_SG
__kernel void ink_split_mix_cat(__global const float* restrict bank, __global const float* restrict last,
                                __global const float* restrict parts, __global float* restrict mixed, uint states,
                                uint rows) {
  const uint r = get_group_id(1), stream = get_group_id(2);
  const size_t row = (size_t)stream * rows + r;
  SPLIT_ROWS(rowp, bank, last, states, rows, r)
  float scale[BANK];
  ink_split_scales(parts + row * SPLIT_SCALE_SUMS * WG, states, 1e-6f, scale);
  const uint i = get_global_id(0);
  mixed[row * H + i] = ink_split_value(rowp, scale, states, i);
}

__attribute__((reqd_work_group_size(16, 1, 1)))
GLUE_SG
__kernel void ink_split_cat_squares(__global const float* restrict mixed, __global const float* restrict messages,
                                    __global float* restrict out_parts, uint rows) {
  const uint r = SPLIT_ROW, stream = SPLIT_STREAM, lane = SPLIT_LANE;
  const size_t row = (size_t)stream * rows + r, start = row * H;
  float x[H / WG], msg[H / WG];
  ROW_LOOP(i) {
    x[i_step] = mixed[start + i];
    msg[i_step] = messages[start + i];
  }
  float sx = 0.f, sm = 0.f;
  ROW_LOOP(i) {
    sx += x[i_step] * x[i_step];
    sm += msg[i_step] * msg[i_step];
  }
  out_parts[(2 * row) * WG + lane] = sx;
  out_parts[(2 * row + 1) * WG + lane] = sm;
}

// Phase 3 of ink_mix_cat: both unweighted norms into the controller's A row.
__attribute__((reqd_work_group_size(16, 1, 1)))
GLUE_SG
__kernel void ink_split_cat(__global const float* restrict mixed, __global const float* restrict messages,
                            __global const float* restrict parts, __global ushort* restrict cat, uint rows, float eps) {
  const uint r = SPLIT_ROW, stream = SPLIT_STREAM, lane = SPLIT_LANE;
  const size_t row = (size_t)stream * rows + r, start = row * H;
  const float rx = 1.f / sqrt(ink_split_tree(parts + (2 * row) * WG) / H + eps);
  const float rm = 1.f / sqrt(ink_split_tree(parts + (2 * row + 1) * WG) / H + eps);
  ROW_LOOP(i) {
    cat[2 * start + i] = rne_bf16(mixed[start + i] * rx);
    cat[2 * start + H + i] = rne_bf16(messages[start + i] * rm);
  }
}

// ink_controller_norm in three phases: the blend written back over `mixed`, a work-item a value over the whole row;
// then each lane's squares in ROW_LOOP's order; then the weighted norm. Bitwise the split lanes' values and sums.
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void ink_split_blend(__global float* restrict mixed, __global const float* restrict messages,
                              __global const float* restrict fg, uint rows, uint streams) {
  const size_t j = ((size_t)get_group_id(2) * rows + get_group_id(1)) * H + get_global_id(0);
  const size_t gain = (size_t)streams * rows * H;
  mixed[j] = (1.f - tanh(fg[j])) * mixed[j] + tanh(fg[gain + j]) * messages[j];
}

__attribute__((reqd_work_group_size(16, 1, 1)))
GLUE_SG
__kernel void ink_split_squares(__global const float* restrict mixed, __global float* restrict out_parts, uint rows) {
  const uint r = SPLIT_ROW, stream = SPLIT_STREAM, lane = SPLIT_LANE;
  const size_t row = (size_t)stream * rows + r, start = row * H;
  float x[H / WG];
  ROW_LOOP(i) x[i_step] = mixed[start + i];
  float sum = 0.f;
  ROW_LOOP(i) sum += x[i_step] * x[i_step];
  out_parts[row * WG + lane] = sum;
}

// The split chains as one launch each: a work-group of FUSED_WG a (row, stream), grid (1, rows, streams). Its first WG
// work-items are the split kernels' lanes (lane L the same columns L + WG k in the same order) and take each lane sum;
// the partials go through SLM instead of `parts` (ink_fused_tree: ink_split_tree's additions), and every work-item takes
// FUSED_WG / H of the row's values (the split kernels' a work-item a value) into SLM between the sums. The same values,
// sums and trees, so bitwise each split chain, with two barriers in place of each launch boundary:
//   ink_fused_mix_norm    ink_split_sums, _mix, _squares, _norm
//   ink_fused_mix_cat     ink_split_sums, _mix_cat, _cat_squares, _cat (and the mixed row into `mixed`)
//   ink_fused_blend_norm  ink_split_blend, _squares, _norm (`mixed` read, not written back)
#define FUSED_WG 768
#if H % FUSED_WG != 0 || FUSED_WG < BANK * WG
#error "ink_glue FUSED_WG: whole work-group steps over a row, a state's WG lanes each inside"
#endif
#define FUSED_LOOP(i)                                                                                     \
  __attribute__((opencl_unroll_hint)) for (uint i##_step = 0, i = get_local_id(0); i##_step < H / FUSED_WG; \
                                           ++i##_step, i += FUSED_WG)
#define FUSED_ROW get_group_id(1)
#define FUSED_STREAM get_group_id(2)

inline float ink_fused_tree(const __local float* v) {
  v += get_sub_group_local_id();
  float w = ((v[0] + v[64]) + (v[32] + v[96])) + ((v[16] + v[80]) + (v[48] + v[112]));
  for (uint s = 8; s; s >>= 1) w += intel_sub_group_shuffle_down(w, w, s);
  return sub_group_broadcast(w, 0);
}

// ink_split_scales over the partials in SLM.
inline void ink_fused_scales(const __local float* parts, uint count, float eps, float* scale) {
  float score[BANK];
  for (uint s = 0; s < count; ++s) {
    const float sum = ink_fused_tree(parts + s * WG), dot = ink_fused_tree(parts + (BANK + s) * WG);
    scale[s] = 1.0f / sqrt(sum / H + eps);
    score[s] = dot * scale[s] / sqrt((float)H);
  }
  float high = score[0], total = 0.0f;
  for (uint s = 1; s < count; ++s) high = fmax(high, score[s]);
  for (uint s = 0; s < count; ++s) {
    score[s] = exp(score[s] - high);
    total += score[s];
  }
  for (uint s = 0; s < count; ++s) scale[s] *= score[s] / total;
}

// ink_split_sums' lane sums into `parts` - state s's of lane L by work-item s WG + L, the same chains - then the mixed
// row into `mx` (and `mixed` when not null).
inline void ink_fused_mix(__global const float* restrict states, __global const float* restrict last,
                          __global const float* restrict query, uint count, uint rows, uint r, uint q,
                          __local float* parts, __local float* mx, __global float* restrict mixed) {
  SPLIT_ROWS(rowp, states, last, count, rows, r)
  const uint st = get_local_id(0) / WG, lane = get_local_id(0) % WG;
  if (st < count) {
    const __global float* restrict w = query + (size_t)q * H;
    const __global float* restrict h = rowp[st];
    float sum = 0.0f, dot = 0.0f;
    ROW_LOOP(i) {
      const float wi = w[i], hi = h[i];
      sum += hi * hi;
      dot += wi * hi;
    }
    parts[st * WG + lane] = sum;
    parts[(BANK + st) * WG + lane] = dot;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float scale[BANK];
  ink_fused_scales(parts, count, 1e-6f, scale);
  FUSED_LOOP(i) {
    const float x = ink_split_value(rowp, scale, count, i);
    mx[i] = x;
    if (mixed) mixed[i] = x;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

// ink_split_squares' lane sum of `mx` into `parts` (lane < WG).
inline void ink_fused_squares(const __local float* mx, __local float* parts) {
  const uint lane = get_local_id(0);
  if (lane < WG) {
    float x[H / WG];
    ROW_LOOP(i) x[i_step] = mx[i];
    float sum = 0.f;
    ROW_LOOP(i) sum += x[i_step] * x[i_step];
    parts[lane] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
}

__attribute__((reqd_work_group_size(FUSED_WG, 1, 1)))
GLUE_SG
__kernel void ink_fused_mix_norm(__global const float* restrict states, __global const float* restrict last,
                                 __global const float* restrict query, __global ushort* restrict output, uint count,
                                 uint rows, float eps, __global const float* gamma0, __global const float* gamma1,
                                 __global const float* gamma2) {
  const uint r = FUSED_ROW, q = FUSED_STREAM;
  const size_t row = (size_t)q * rows + r;
  __local float parts[SPLIT_SCALE_SUMS * WG], mx[H];
  ink_fused_mix(states, last, query, count, rows, r, q, parts, mx, NULL);
  ink_fused_squares(mx, parts);
  const float inv = 1.f / sqrt(ink_fused_tree(parts) / H + eps);
  const __global float* gamma = q == 0 ? gamma0 : q == 1 ? gamma1 : gamma2;
  FUSED_LOOP(i) output[row * H + i] = rne_bf16((mx[i] * inv) * gamma[i]);
}

__attribute__((reqd_work_group_size(FUSED_WG, 1, 1)))
GLUE_SG
__kernel void ink_fused_mix_cat(__global const float* restrict bank, __global const float* restrict last,
                                __global const float* restrict query, __global const float* restrict messages,
                                __global float* restrict mixed, __global ushort* restrict cat, uint states, uint rows,
                                uint shared, float eps) {
  const uint r = FUSED_ROW, stream = FUSED_STREAM, lane = get_local_id(0);
  const size_t row = (size_t)stream * rows + r, start = row * H;
  __local float parts[SPLIT_SCALE_SUMS * WG], mx[H];
  ink_fused_mix(bank, last, query, states, rows, r, shared ? 0 : stream, parts, mx, mixed + start);
  if (lane < 2 * WG) {   // ink_split_cat_squares: the mixed row's lane sums by work-items 0..WG - 1, the message's after
    const uint l = lane % WG;
    float x[H / WG];
    if (lane < WG) {
      for (uint k = 0; k < H / WG; ++k) x[k] = mx[l + k * WG];
    } else {
      __attribute__((opencl_unroll_hint)) for (uint k = 0; k < H / WG; ++k) x[k] = messages[start + l + k * WG];
    }
    float sum = 0.f;
    __attribute__((opencl_unroll_hint)) for (uint k = 0; k < H / WG; ++k) sum += x[k] * x[k];
    parts[lane] = sum;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const float rx = 1.f / sqrt(ink_fused_tree(parts) / H + eps);
  const float rm = 1.f / sqrt(ink_fused_tree(parts + WG) / H + eps);
  FUSED_LOOP(i) {
    cat[2 * start + i] = rne_bf16(mx[i] * rx);
    cat[2 * start + H + i] = rne_bf16(messages[start + i] * rm);
  }
}

__attribute__((reqd_work_group_size(FUSED_WG, 1, 1)))
GLUE_SG
__kernel void ink_fused_blend_norm(__global const float* restrict mixed, __global const float* restrict messages,
                                   __global const float* restrict fg, __global ushort* restrict output, uint rows,
                                   uint streams, float eps, __global const float* gamma0, __global const float* gamma1,
                                   __global const float* gamma2) {
  const uint r = FUSED_ROW, q = FUSED_STREAM;
  const size_t row = (size_t)q * rows + r, start = row * H, gain = (size_t)streams * rows * H;
  __local float parts[WG], mx[H];
  FUSED_LOOP(i) {
    const size_t j = start + i;
    mx[i] = (1.f - tanh(fg[j])) * mixed[j] + tanh(fg[gain + j]) * messages[j];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  ink_fused_squares(mx, parts);
  const float inv = 1.f / sqrt(ink_fused_tree(parts) / H + eps);
  const __global float* gamma = q == 0 ? gamma0 : q == 1 ? gamma1 : gamma2;
  FUSED_LOOP(i) output[start + i] = rne_bf16((mx[i] * inv) * gamma[i]);
}
#endif
