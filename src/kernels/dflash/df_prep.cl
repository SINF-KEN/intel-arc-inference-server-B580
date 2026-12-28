// df_prep.cl - the DFlash drafter's between-GEMV kernels. Every op chain has a
// host twin in tests/kernels/dflash_ref.h (same order, FP_CONTRACT off); the semantics are tools/oracle/dflash_ref.py's.
//
// The block is M rows (the drafter's block, 8 for Qwen3.8's): row 0 the anchor, rows 1..K mask rows. Rows past K are
// computed like the others and never read by a valid row (the convolutions look back, attention masks them), so one
// captured list serves every K <= M - 1 (DFlashCtl.k).
//
//   df_embed       grid (1, M), WG 256: resid[r] = (r == 0 ? embed[ctrl.cur_token[0]] : mask_row) * in_scale (fp32)
//   df_norm        grid (1, rows), WG 256: h = (x · rstd) · w, rstd = 1 / sqrt(Σx² / H + eps); writes fp32 h and its
//                  bf16 copy x (the next GEMV's input). Σx²: lane l over i = l, l + 256, ... then a pairwise tree
//                  (tree_sum: one barrier); the row's values read once, kept in registers for the output
//   df_conv_prep   grid (ceil(H / 256), M): the grouped two-tap convolution's prepare side (side 0) - out =
//                  bf16(conv(h))
//   df_conv_add    grid (ceil(H / 256), M): its finish side (side 1) folded into the residual - resid += conv(src)
//   df_add         grid (ceil(H / 256), M): resid += src (DFlash v1: no convolution)
//   df_silu_mul    grid (ceil(I / 256), M): a = bf16(g / (1 + exp(-g)) · u), gate || up concatenated
//   df_qkv_prep    grid (NH + 2 NKV, M), WG HD: q heads (q_norm, RoPE at pos + r), the block's k heads (k_norm,
//                  RoPE) and v heads - fp32, the block's own K / V never touch the ring; after q's fp32 rows the
//                  same q split for the DPAS attention part (df_attn_dpas.cl's ring forms read it): bf16 hi, mid, lo
//                  [M / 8][NH][HD / 16][3][8][16] (a row block, head, dim atom and term: 8 rows x 16 dims, the
//                  part's A operand by one block read), written once here where every ring block's work-group of a
//                  head split the same rows again
//   df_ctx_store   grid (L · 2 NKV, M), WG HD: the context projection's last step - per layer k (k_norm, RoPE at
//                  proj_pos + r) and v of rows r < proj_n into ring slot (proj_pos + r) % RING, bf16 (
//                  the commit list projects the committed rows)
//
// The conv (dflash_ref.grouped_conv, vLLM qwen3_dflash2.py:144): kernel_projection's row r is [side][tap][group]
// (KPN = 2 · CTAPS · G floats); side 0 is the prepare, side 1 the finish; base is [side][tap][H]. Tap t reaches row
// r - t only when r >= t - one row of look-back for the published drafters.
#pragma OPENCL FP_CONTRACT OFF
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

#ifndef H
#error "H (the drafter's hidden size) must be defined"
#endif
#ifndef M
#define M 8
#endif
#ifndef WG
#define WG 256
#endif
#ifndef EPS
#define EPS 1e-06f
#endif
// SEQS (the batched draft): the M rows are blocks of several slots, read from the row table `seqs` -
// uint [M + 8 SEQS]: per row its block (SEQ_NONE: unused), then per block row0, rows, pos, K, anchor, temperature,
// seed lo, seed hi. Block-aware here: df_embed (each block's anchor row), the convolutions (a tap reaches back only
// inside its block) and df_qkv_prep (RoPE at the block's pos + the row's index in it). Every other kernel is row-wise.
// They read only the table, so one build serves any number of blocks; df_ctx_store binds the slots' rings: four, or
// eight at SEQS 8.
#ifdef SEQS
#if SEQS != 4 && SEQS != 8
#error "df_prep: SEQS binds four rings or eight (df_ctx_store)"
#endif
#define SEQ_NONE 0xFFFFFFFFu
#define SQ(z, f) seqs[M + 8 * (z) + (f)]
#endif

inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }
inline ushort f2bf(float f) {
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;   // NaN
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}

#ifndef FOLD_GATE
#define FOLD_GATE 8
#endif
#ifndef FOLD_CO
#define FOLD_CO 16
#endif
#ifndef FOLD_KV
#define FOLD_KV 8
#endif
// Inkling's committed rows are projected at their actual width.
#ifdef CTX_DYNAMIC_ROWS
#define CTX_ROWS get_num_groups(1)
#else
#define CTX_ROWS M
#endif

// FOLD (the int4 drafter's split-K consumers): the producers leave S partial slices and each consumer sums
// them as it reads; without FOLD a read is the plain element.
#ifdef FOLD
// Producers write [S][M][N]; folding is ascending and stays inside the consumer's launch.
inline float fold_at(__global const float* src, size_t stride, size_t i, uint slices) {
  float a = 0.0f;
  for (uint s = 0; s < slices; ++s) a = a + src[(size_t)s * stride + i];
  return a;
}
#define FOLD_AT(p, stride, i, n) fold_at(p, stride, i, n)
#define CONV_SLICES_P , uint slices
#define CONV_SLICES(n) , n
#else
#define FOLD_AT(p, stride, i, n) p[i]
#define CONV_SLICES_P
#define CONV_SLICES(n)
#endif

// The fixed Σ of N lanes' values (N a power of two, TSG <= N <= WG): the pairwise tree, strides N / 2 .. 1 (prep.cl's
// tree), behind one barrier instead of one a stride. Every sub-group reads all N values from `red` and folds them in
// the tree's order - the strides of TSG and up across the sub-groups in registers (lane j holds the values j, j + TSG,
// ...), the strides under TSG across the lanes by xor shuffles (a pair's sum is the same whichever lane adds it) - so
// every lane returns the tree's root. The kernel's sub-group is TSG; `red` (N floats) is not written again before
// another barrier.
#define TSG 16
inline float tree_sum(float v, __local float* red, const uint N) {
  const uint lane = get_sub_group_local_id();
  red[get_local_id(0)] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
  float a[WG / TSG];
  for (uint g = 0; g < N / TSG; ++g) a[g] = red[g * TSG + lane];
  for (uint s = N / TSG / 2; s > 0; s >>= 1)
    for (uint g = 0; g < s; ++g) a[g] = a[g] + a[g + s];
  float t = a[0];
  for (uint s = TSG / 2; s > 0; s >>= 1) t = t + intel_sub_group_shuffle_xor(t, s);
  return t;
}
#define NPER ((H + WG - 1) / WG)   /* a lane's values of a row: i = lid, lid + WG, ... */

#ifdef VOCAB
__attribute__((reqd_work_group_size(WG, 1, 1)))
#ifdef SEQS
__kernel void df_embed(__global const uint* restrict seqs, __global const ushort* restrict embed,
                       __global const float* restrict mask_row, const float in_scale, __global float* restrict resid) {
  const uint r = get_group_id(1), lid = get_local_id(0), z = seqs[r];
  const bool anchor_row = z != SEQ_NONE && r == SQ(z, 0);
  uint id = anchor_row ? SQ(z, 4) : 0;
#else
__kernel void df_embed(__global const uint* restrict ctrl, __global const ushort* restrict embed,
                       __global const float* restrict mask_row, const float in_scale, __global float* restrict resid) {
  const uint r = get_group_id(1), lid = get_local_id(0);
  const bool anchor_row = r == 0;
  uint id = ctrl[CTRL_CUR];
#endif
  if (id >= (uint)VOCAB) id = 0;   // an engine bug, not a token: never read past the table
  __global const ushort* e = embed + (size_t)id * H;
  for (uint i = lid; i < H; i += WG) resid[(size_t)r * H + i] = (anchor_row ? bf16f(e[i]) : mask_row[i]) * in_scale;
}
#endif

__attribute__((intel_reqd_sub_group_size(TSG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_norm(__global const float* restrict src, __global const float* restrict w, __global float* restrict h,
                      __global ushort* restrict x) {
  __local float red[WG];
  const uint r = get_group_id(1), lid = get_local_id(0);
  __global const float* s = src + (size_t)r * H;
  float sv[NPER];
  float a = 0.0f;
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    sv[k] = i < H ? s[i] : 0.0f;
    if (i < H) a = a + sv[k] * sv[k];
  }
  const float ss = tree_sum(a, red, WG);
  const float rstd = 1.0f / sqrt(ss / (float)H + EPS);
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    if (i >= H) break;
    const float v = (sv[k] * rstd) * w[i];
    h[(size_t)r * H + i] = v;
    x[(size_t)r * H + i] = f2bf(v);
  }
}
#ifdef FOLD
__attribute__((intel_reqd_sub_group_size(TSG)))
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_norm_fc(__global const float* restrict src, __global const float* restrict w, __global float* restrict h,
                      __global ushort* restrict x) {
  __local float red[WG];
  const uint r = get_group_id(1), lid = get_local_id(0);
  float sv[NPER];
  float a = 0.0f;
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    sv[k] = i < H ? fold_at(src, (size_t)CTX_ROWS * H, (size_t)r * H + i, 8) : 0.0f;
    if (i < H) a = a + sv[k] * sv[k];
  }
  const float ss = tree_sum(a, red, WG);
  const float rstd = 1.0f / sqrt(ss / (float)H + EPS);
  for (uint k = 0; k < NPER; ++k) {
    const uint i = lid + k * WG;
    if (i >= H) break;
    const float v = (sv[k] * rstd) * w[i];
    h[(size_t)r * H + i] = v;
    x[(size_t)r * H + i] = f2bf(v);
  }
}
#endif

#ifdef CTAPS
#define G (H / GROUP)
#define KPN (2 * CTAPS * G)
// co: kernel_projection's output [M][KPN]; base: this convolution's [side][tap][H]; side 0 prepare, 1 finish.
#ifdef SEQS   // the block's first row: a tap reaches row r - t only inside the block
#define CONV_LO , uint lo
#define TAP_OK(r, t) ((r) >= lo + (t))
#define CONV_ROW0 , (seqs[r] == SEQ_NONE ? r : SQ(seqs[r], 0))
#define CONV_SEQS __global const uint* restrict seqs,
#else
#define CONV_LO
#define TAP_OK(r, t) ((r) >= (t))
#define CONV_ROW0
#define CONV_SEQS
#endif
inline float conv_at(__global const float* src, __global const float* co, __global const float* base, uint side,
                     uint r, uint i CONV_SLICES_P CONV_LO) {
  const uint g = i / GROUP;
  __global const float* cs = co + (size_t)r * KPN + side * CTAPS * G;
  __global const float* bs = base + (size_t)side * CTAPS * H;
  float o = (bs[i] + FOLD_AT(cs, (size_t)M * KPN, g, FOLD_CO)) * FOLD_AT(src, (size_t)M * H, (size_t)r * H + i, slices);
  for (uint t = 1; t < CTAPS; ++t)
    if (TAP_OK(r, t)) o = o + (bs[(size_t)t * H + i] + FOLD_AT(cs, (size_t)M * KPN, t * G + g, FOLD_CO)) *
                       FOLD_AT(src, (size_t)M * H, (size_t)(r - t) * H + i, slices);
  return o;
}
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_conv_prep(CONV_SEQS __global const float* restrict src, __global const float* restrict co,
                           __global const float* restrict base, __global ushort* restrict out) {
  const uint r = get_group_id(1), i = get_group_id(0) * WG + get_local_id(0);
  if (i < H) out[(size_t)r * H + i] = f2bf(conv_at(src, co, base, 0, r, i CONV_SLICES(1) CONV_ROW0));
}
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_conv_add(CONV_SEQS __global const float* restrict src, __global const float* restrict co,
                          __global const float* restrict base, __global float* restrict resid) {
  const uint r = get_group_id(1), i = get_group_id(0) * WG + get_local_id(0);
  if (i < H) resid[(size_t)r * H + i] = resid[(size_t)r * H + i] + conv_at(src, co, base, 1, r, i CONV_SLICES(4) CONV_ROW0);
}
#endif

__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_add(__global const float* restrict src, __global float* restrict resid) {
  const uint r = get_group_id(1), i = get_group_id(0) * WG + get_local_id(0);
  if (i < H) resid[(size_t)r * H + i] = resid[(size_t)r * H + i] + FOLD_AT(src, (size_t)M * H, (size_t)r * H + i, 4);
}

#ifdef INTER
__attribute__((reqd_work_group_size(WG, 1, 1)))
__kernel void df_silu_mul(__global const float* restrict gu, __global ushort* restrict a) {
  const uint r = get_group_id(1), i = get_group_id(0) * WG + get_local_id(0);
  if (i >= INTER) return;
  const float g = FOLD_AT(gu, (size_t)M * 2 * INTER, (size_t)r * 2 * INTER + i, FOLD_GATE),
              u = FOLD_AT(gu, (size_t)M * 2 * INTER, (size_t)r * 2 * INTER + INTER + i, FOLD_GATE);
  a[(size_t)r * INTER + i] = f2bf(g / (1.0f + exp(-g)) * u);
}
#endif

#ifdef HD
#define HALF (HD / 2)
#define QN (NH * HD)
#define KVN (NKV * HD)
#define QKVN (QN + 2 * KVN)
// x = hi + mid + lo in bf16 (each the rne of what the previous left): df_attn_dpas.cl's split3, the same chain.
inline void split3(float x, ushort* hi, ushort* mid, ushort* lo) {
  *hi = f2bf(x);
  const float r1 = x - bf16f(*hi);
  *mid = f2bf(r1);
  *lo = f2bf(r1 - bf16f(*mid));
}

// One head's RMSNorm over HD lanes (Σ² by the pairwise tree, tree_sum) and neox RoPE from the table
// [pos][cos HALF | sin HALF] (ROPE_INV: from inv_freq [HALF], the angle computed).
// `y` is HD floats of local scratch; returns this lane's output. The kernel's sub-group is TSG.
#if defined(HD) && HD > WG
#error "head_norm_rope's tree takes at most WG lanes"
#endif
// 32 q heads and up: an SLM tree a stride at the compiler's sub-group width; below, tree_sum's forced 16 lanes, which
// is faster at 16 q / 4 kv heads and slower at 32 / 8. The same sum either way. HNR_SG: the kernels' sub-group.
#if defined(NH) && NH >= 32
#define HNR_SLM 1
#define HNR_SG
#else
#define HNR_SLM 0
#define HNR_SG __attribute__((intel_reqd_sub_group_size(TSG)))
#endif
inline float head_norm_rope(float x, __global const float* restrict w, __global const float* restrict rope, uint pos,
                            __local float* y) {
  const uint i = get_local_id(0);
#if HNR_SLM
  y[i] = x * x;
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint s = HD / 2; s > 0; s >>= 1) {
    if (i < s) y[i] = y[i] + y[i + s];
    barrier(CLK_LOCAL_MEM_FENCE);
  }
  const float rstd = 1.0f / sqrt(y[0] / (float)HD + EPS);
#else
  const float rstd = 1.0f / sqrt(tree_sum(x * x, y, HD) / (float)HD + EPS);
#endif
  barrier(CLK_LOCAL_MEM_FENCE);   // every sub-group has read y
  const float v = (x * rstd) * w[i];
  y[i] = v;
  barrier(CLK_LOCAL_MEM_FENCE);
#if ROPE_INV   /* the angles on the card: fp32 pos x inv_freq (the reference's product), `rope` its [HALF] */
  const uint j = i % HALF;
  const float a = (float)pos * rope[j], cj = cos(a), sj = sin(a);
  const float o = i < HALF ? v * cj - y[i + HALF] * sj : v * cj + y[i - HALF] * sj;
#else
  __global const float* c = rope + (size_t)pos * HD;
  const uint j = i % HALF;
  const float o = i < HALF ? v * c[j] - y[i + HALF] * c[HALF + j] : v * c[j] + y[i - HALF] * c[HALF + j];
#endif
  barrier(CLK_LOCAL_MEM_FENCE);
  return o;
}

// qn_kn: this layer's [q_norm | k_norm][HD] (loader/dflash_layout.h).
HNR_SG
__attribute__((reqd_work_group_size(HD, 1, 1)))
#ifdef SEQS
__kernel void df_qkv_prep(__global const uint* restrict seqs, __global const float* restrict qkv,
#else
__kernel void df_qkv_prep(__global const uint* restrict ctrl, __global const float* restrict qkv,
#endif
                          __global const float* restrict qn_kn, __global const float* restrict rope,
                          __global float* restrict q, __global float* restrict kb, __global float* restrict vb) {
  __local float y[HD];
  const uint s = get_group_id(0), r = get_group_id(1), i = get_local_id(0);
  const float x = FOLD_AT(qkv, (size_t)M * QKVN, (size_t)r * QKVN + (size_t)s * HD + i, 4);
#ifdef SEQS
  const uint z = seqs[r];
  const uint pos = z == SEQ_NONE ? 0 : SQ(z, 2) + (r - SQ(z, 0));
#else
  const uint pos = ctrl[CTRL_POS] + r;
#endif
  if (s < NH) {
    const float v = head_norm_rope(x, qn_kn, rope, pos, y);
    q[((size_t)r * NH + s) * HD + i] = v;
    __global ushort* qs = (__global ushort*)(q + (size_t)M * QN) +
                          ((((size_t)(r / 8) * NH + s) * (HD / 16) + i / 16) * 3 * 8 + r % 8) * 16 + i % 16;
    ushort hi, mid, lo;
    split3(v, &hi, &mid, &lo);
    qs[0] = hi;
    qs[8 * 16] = mid;
    qs[2 * 8 * 16] = lo;
  } else if (s < NH + NKV) {
    kb[((size_t)r * NKV + (s - NH)) * HD + i] = head_norm_rope(x, qn_kn + HD, rope, pos, y);
  } else {
    vb[((size_t)r * NKV + (s - NH - NKV)) * HD + i] = x;
  }
}

#if INK_CONTEXT
HNR_SG
__attribute__((reqd_work_group_size(HD, 1, 1)))
__kernel void df_ink_qkv(__global const uint* ctrl, __global const float* q_raw,
                         __global const float* k_raw, __global const float* v_raw,
                         __global const float* q_norm, __global const float* k_norm,
                         __global const float* rope, __global float* q,
                         __global float* k, __global float* v) {
  const uint h = get_group_id(0), r = get_group_id(1), i = get_local_id(0);
  const uint pos = ctrl[CTRL_POS] + r;
  __local float scratch[HD];
  if (h < NH) {
    const size_t at = ((size_t)r * NH + h) * HD + i;
    q[at] = head_norm_rope(q_raw[at], q_norm, rope, pos, scratch);
  } else if (h < NH + NKV) {
    const size_t at = ((size_t)r * NKV + h - NH) * HD + i;
    k[at] = head_norm_rope(k_raw[at], k_norm, rope, pos, scratch);
  } else {
    const size_t at = ((size_t)r * NKV + h - NH - NKV) * HD + i;
    v[at] = v_raw[at];
  }
}
#endif

#if INK_CONTEXT
// Inkling's context K/V are projected independently from their layer's
// target tap mix. A zero ring uses the full cache at the absolute position.
HNR_SG
__attribute__((reqd_work_group_size(HD, 1, 1)))
#if INK_PREFILL
__kernel void df_ink_context(uint pos0,
#else
__kernel void df_ink_context(__global const uint* restrict dctl,
#endif
                             __global const float* restrict k, __global const float* restrict v,
                             __global const float* restrict norm, __global const float* restrict rope,
                             __global ushort* restrict cache_k, __global ushort* restrict cache_v,
                             uint ring) {
  const uint head = get_group_id(0), row = get_group_id(1), lane = get_local_id(0);
#if INK_PREFILL
  const uint pos = pos0 + row;
#else
  if (row >= dctl[DCTL_PN]) return;
  const uint pos = dctl[DCTL_PPOS] + row;
#endif
  const uint slot = ring ? pos % ring : pos;
  const size_t src = ((size_t)row * NKV + head) * HD + lane;
  const size_t dst = ((size_t)slot * NKV + head) * HD + lane;
  __local float temp[HD];
  cache_k[dst] = f2bf(head_norm_rope(k[src], norm, rope, pos, temp));
  cache_v[dst] = f2bf(v[src]);
}
#endif

#ifdef RING
// kv: the projection GEMVs' outputs [L][M][2 KVN] (layer l's k || v rows of q||k||v); qk_norm [L][q | k][HD];
// ring_k / ring_v [L][RING][NKV][HD] bf16.
HNR_SG
__attribute__((reqd_work_group_size(HD, 1, 1)))
#ifdef SEQS
// The rows projection: row r of the row table's slot z - committed while r - row0 < rows - into slot z's
// ring (ring_k<z> / ring_v<z>) at its position pos + (r - row0). SEQS 8: eight slots' rings (the table's [M + 64]
// words), a row's arithmetic the four-ring build's - only the ring it lands in is picked among eight.
__kernel void df_ctx_store(__global const uint* restrict seqs, __global const float* restrict kv,
                           __global const float* restrict qk_norm, __global const float* restrict rope,
                           __global ushort* restrict ring_k0, __global ushort* restrict ring_k1,
                           __global ushort* restrict ring_k2, __global ushort* restrict ring_k3,
#if SEQS == 8
                           __global ushort* restrict ring_k4, __global ushort* restrict ring_k5,
                           __global ushort* restrict ring_k6, __global ushort* restrict ring_k7,
#endif
                           __global ushort* restrict ring_v0, __global ushort* restrict ring_v1,
                           __global ushort* restrict ring_v2, __global ushort* restrict ring_v3
#if SEQS == 8
                           , __global ushort* restrict ring_v4, __global ushort* restrict ring_v5,
                           __global ushort* restrict ring_v6, __global ushort* restrict ring_v7
#endif
                           ) {
  __local float y[HD];
  const uint grp = get_group_id(0), r = get_group_id(1), i = get_local_id(0), z = seqs[r];
  if (z == SEQ_NONE || r - SQ(z, 0) >= SQ(z, 1)) return;   // uniform over the work-group
#if SEQS == 8
  __global ushort* restrict ring_k = z < 4 ? (z == 0 ? ring_k0 : z == 1 ? ring_k1 : z == 2 ? ring_k2 : ring_k3)
                                           : (z == 4 ? ring_k4 : z == 5 ? ring_k5 : z == 6 ? ring_k6 : ring_k7);
  __global ushort* restrict ring_v = z < 4 ? (z == 0 ? ring_v0 : z == 1 ? ring_v1 : z == 2 ? ring_v2 : ring_v3)
                                           : (z == 4 ? ring_v4 : z == 5 ? ring_v5 : z == 6 ? ring_v6 : ring_v7);
#else
  __global ushort* restrict ring_k = z == 0 ? ring_k0 : z == 1 ? ring_k1 : z == 2 ? ring_k2 : ring_k3;
  __global ushort* restrict ring_v = z == 0 ? ring_v0 : z == 1 ? ring_v1 : z == 2 ? ring_v2 : ring_v3;
#endif
  const uint l = grp / (2 * NKV), rem = grp % (2 * NKV), head = rem % NKV;
  const bool is_v = rem >= NKV;
  const uint pos = SQ(z, 2) + (r - SQ(z, 0)), slot = pos % RING;
#else
__kernel void df_ctx_store(__global const uint* restrict dctl, __global const float* restrict kv,
                           __global const float* restrict qk_norm, __global const float* restrict rope,
                           __global ushort* restrict ring_k, __global ushort* restrict ring_v) {
  __local float y[HD];
  const uint grp = get_group_id(0), r = get_group_id(1), i = get_local_id(0);
  if (r >= dctl[DCTL_PN]) return;   // uniform over the work-group: the whole group returns
  const uint l = grp / (2 * NKV), rem = grp % (2 * NKV), head = rem % NKV;
  const bool is_v = rem >= NKV;
  const uint pos = dctl[DCTL_PPOS] + r, slot = pos % RING;
#endif
#ifdef FOLD
  const float x = fold_at(kv + (size_t)l * FOLD_KV * CTX_ROWS * 2 * KVN, (size_t)CTX_ROWS * 2 * KVN,
                          (size_t)r * 2 * KVN + (is_v ? KVN : 0) + (size_t)head * HD + i, FOLD_KV);
#else
  const float x = kv[((size_t)l * M + r) * 2 * KVN + (is_v ? KVN : 0) + (size_t)head * HD + i];
#endif
  const size_t at = (((size_t)l * RING + slot) * NKV + head) * HD + i;
  if (is_v) {
    ring_v[at] = f2bf(x);
  } else {
    ring_k[at] = f2bf(head_norm_rope(x, qk_norm + ((size_t)l * 2 + 1) * HD, rope, pos, y));
  }
}
#endif
#endif
