// fewer block rows per workgroup; every query keeps the original arithmetic order.
// df_attn.cl - the DFlash drafter's attention: the M block rows' queries over the
// context ring (target-derived K / V of committed positions) plus the block's own K / V, non-causal inside the block.
// Twin: tests/kernels/dflash_ref.h attention() (same order; FP_CONTRACT off; the same exp, df_exp = attn_exp): bitwise.
//
// **The window** (tools/oracle/dflash_ref.py, vLLM's non-causal sliding layer): a query at position q sees a key at
// position k iff |q - k| <= WIN - 1. Block row r sits at p + r (p = ctrl.pos, the anchor's position), the context is
// positions < p, so row r sees context positions max(0, p + r - (WIN - 1)) .. p - 1, and every block row 0..K.
//
// **The ring** holds position pos at slot pos % RING (RING >= WIN; the commit side, df_ctx_store, writes it). Context
// block b of TGT = RING / PB covers ring offsets t = b·PB .. b·PB + PB - 1: offset t is position p - RING + t at slot
// (p + t) % RING - the RING positions before p, oldest first. A position below 0 or below the row's bound is masked.
//
//   df_attn_part    grid (NKV, TGT), WG WGA: one kv head's PB context keys against its G = NH / NKV q heads x M rows
//                   (P = G·M pairs): scores (q · k, ascending d) · scale, then per pair m = max, e = exp(s - m),
//                   l = Σ e (ascending t), acc[d] = Σ e · v[d] (ascending t) -> part[q head][b][r] = (m, l, acc[HD])
//   df_attn_reduce  grid (NH, M), WG HD: row r > K writes zeros; else the block keys' scores (rows 0..K, ascending
//                   d), m over the blocks then the keys, l and acc merged blocks-ascending then keys-ascending,
//                   out = bf16(acc / l) at attn_out[r][h·HD + d]
//
// The block's K / V (df_qkv_prep's kb / vb, fp32) are read here and never written to the ring.
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL FP_CONTRACT OFF

#if !defined(NH) || !defined(NKV) || !defined(HD) || !defined(RING) || !defined(WIN) || !defined(PB)
#error "NH, NKV, HD, RING, WIN and PB must be defined"
#endif
#ifndef M
#define M 8
#endif
#ifndef WGA
#define WGA 128
#endif
#ifndef CAUSAL
#define CAUSAL 0
#endif
#define G (NH / NKV)
#define P (HPW * RPW)
#if RPW < 1 || (M % RPW) != 0
#error "RPW must divide the block rows"
#endif
#if HPW < 1 || (G % HPW) != 0
#error "HPW must divide the query heads per KV head"
#endif
#define TGT (RING / PB)
#define PART (HD + 2)
#define SG 16                     // df_attn_reduce's sub-group
#define NBL ((TGT + SG - 1) / SG)  // the blocks a lane of its sub-group 0 weighs
#define NKL ((M + SG - 1) / SG)    // the block keys a lane weighs
#if (RING % PB) != 0 || RING < WIN
#error "RING must be a multiple of PB and at least WIN"
#endif
#if HD < M || (HD & (HD - 1)) != 0
#error "df_attn_reduce's lanes are the head dim: HD must be a power of two and at least M"
#endif

inline ushort f2bf(float f) {
  if ((as_uint(f) & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;
  return intel_convert_bfloat16_as_ushort(f);
}
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

// The softmax's exp - NOT the device's `exp`, which is not libm's (it differs from the host's expf by 1-2 fp32 ulps on
// many softmax arguments, and an output cancelling toward 0 turns that into tens of bf16 ulps against the twin). Cephes' expf from + - x, rint and an exponent-field scale: bitwise the twin's
// dfref::attn_exp, within 2 fp32 ulps of exp. Domain x <= 0 (larger x handled to 88); below -86 it is 0, so the
// result is always a normal float; NaN passes through.
inline float df_exp(float x) {
  if (x != x) return x;
  if (x < -86.0f) return 0.0f;
  if (x > 88.0f) return INFINITY;
  const float n = rint(x * 1.44269504088896341f);
  const float r = (x - n * 0.693359375f) - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = p * (r * r) + r + 1.0f;
  return y * as_float((uint)((int)n + 127) << 23);
}

#if TILE
// TILE: the same part, bitwise, a work-group over one block's PB keys and all P = HPW · RPW pairs (HPW the kv head's
// G q heads): every score is the scalar build's (q · k over d ascending, then · scale), every pair's m, e and l are
// its walk's (the max is exact in any order; l summed over t ascending), every acc[d] is the sum over t ascending of
// the nonzero e · v. Lane t of each of the WGA / PB lane groups scores key t against its share of the pairs (q from
// SLM as uniform reads), the exps side by side, then lane d sums the block's keys for every pair. A block no pair sees
// (before position 0, before the first row's window, or rows past K) writes the scalar build's (-inf, 0, zeros) and
// stops.
#define KSPL (WGA / PB)   // the lane groups a key's pairs are split over
#define PP (P / KSPL)
#if (WGA % PB) != 0 || (HD % WGA) != 0 || (PB % SG) != 0 || (P % (4 * KSPL)) != 0 || P > WGA
#error "TILE: WGA a multiple of PB dividing HD, PB of the sub-group, P a multiple of 4 KSPL"
#endif
__attribute__((reqd_work_group_size(WGA, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void df_attn_part(__global const uint* restrict ctrl, __global const uint* restrict dctl,
                           __global const float* restrict q, __global const ushort* restrict ring_k,
                           __global const ushort* restrict ring_v, const float scale, __global float* restrict part) {
  __local float qs[P * HD];          // pair pr = gh · RPW + (r - row0)
  __local float es[PB * P];          // e = exp(s - m), [t][pr]
  __local float mx[(PB / SG) * P];   // each sub-group's maxima
  const uint group = get_group_id(0), kvh = group / (G / HPW), first = (group % (G / HPW)) * HPW;
  const uint b = get_group_id(1), row0 = get_group_id(2) * RPW, lid = get_local_id(0);
  const uint p = ctrl[CTRL_POS], K = dctl[DCTL_K];
  const long last = (long)p - (long)RING + (long)(b * PB + PB - 1);
  if (row0 > K || last < 0 || last < (long)p + (long)row0 - (long)(WIN - 1)) {
    for (uint e = lid; e < P * PART; e += WGA) {
      const uint pr = e / PART, i = e % PART, gh = pr / RPW, r = row0 + pr % RPW;
      part[(((size_t)(kvh * G + first + gh) * TGT + b) * M + r) * PART + i] = i == 0 ? -INFINITY : 0.0f;
    }
    return;
  }
  for (uint e = lid; e < P * HD; e += WGA) {
    const uint pr = e / HD, d = e % HD, gh = pr / RPW, r = row0 + pr % RPW;
    qs[e] = q[((size_t)r * NH + kvh * G + first + gh) * HD + d];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  const uint t = lid % PB, p0 = (lid / PB) * PP;   // key t, pairs p0 .. p0 + PP - 1
  const uint off = b * PB + t;
  const long pos = (long)p - (long)RING + (long)off;
  __global const ushort* k = ring_k + ((size_t)(((ulong)p + off) % RING) * NKV + kvh) * HD;
  float a[PP];
  for (uint j = 0; j < PP; ++j) a[j] = 0.0f;
  for (uint d0 = 0; d0 < HD; d0 += 8) {
    const ushort8 kv = vload8(0, k + d0);
    const float k0 = bf16f(kv.s0), k1 = bf16f(kv.s1), k2 = bf16f(kv.s2), k3 = bf16f(kv.s3), k4 = bf16f(kv.s4),
                k5 = bf16f(kv.s5), k6 = bf16f(kv.s6), k7 = bf16f(kv.s7);
    for (uint j = 0; j < PP; ++j) {
      const float8 qv = vload8(0, qs + (p0 + j) * HD + d0);
      float x = a[j];
      x = x + qv.s0 * k0;
      x = x + qv.s1 * k1;
      x = x + qv.s2 * k2;
      x = x + qv.s3 * k3;
      x = x + qv.s4 * k4;
      x = x + qv.s5 * k5;
      x = x + qv.s6 * k6;
      x = x + qv.s7 * k7;
      a[j] = x;
    }
  }
  for (uint j = 0; j < PP; ++j) {
    const uint r = row0 + (p0 + j) % RPW;
    const long lo = (long)p + (long)r - (long)(WIN - 1);
    a[j] = pos >= 0 && pos >= lo && r <= K ? a[j] * scale : -INFINITY;
    const float m = sub_group_reduce_max(a[j]);
    if (t % SG == 0) mx[(t / SG) * P + p0 + j] = m;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint j = 0; j < PP; ++j) {
    float m = -INFINITY;
    for (uint w = 0; w < PB / SG; ++w) m = fmax(m, mx[w * P + p0 + j]);
    es[t * P + p0 + j] = (m == -INFINITY || a[j] == -INFINITY) ? 0.0f : df_exp(a[j] - m);
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  if (lid < P) {
    const uint gh = lid / RPW, r = row0 + lid % RPW;
    float m = -INFINITY, l = 0.0f;
    for (uint w = 0; w < PB / SG; ++w) m = fmax(m, mx[w * P + lid]);
    for (uint u = 0; u < PB; ++u) l = l + es[u * P + lid];
    __global float* o = part + (((size_t)(kvh * G + first + gh) * TGT + b) * M + r) * PART;
    o[0] = m;
    o[1] = l;
  }
  float acc[HD / WGA][P];   // lane lid's channels lid, lid + WGA, ...
  for (uint i = 0; i < HD / WGA; ++i)
    for (uint pr = 0; pr < P; ++pr) acc[i][pr] = 0.0f;
  for (uint u = 0; u < PB; ++u) {
    __global const ushort* vr = ring_v + ((size_t)(((ulong)p + b * PB + u) % RING) * NKV + kvh) * HD + lid;
    float e[P];
    for (uint pr = 0; pr < P; pr += 4) {
      const float4 x = vload4(0, es + u * P + pr);
      e[pr] = x.s0;
      e[pr + 1] = x.s1;
      e[pr + 2] = x.s2;
      e[pr + 3] = x.s3;
    }
    for (uint i = 0; i < HD / WGA; ++i) {
      const float v = bf16f(vr[i * WGA]);
      for (uint pr = 0; pr < P; ++pr)
        if (e[pr] != 0.0f) acc[i][pr] = acc[i][pr] + e[pr] * v;
    }
  }
  for (uint i = 0; i < HD / WGA; ++i)
    for (uint pr = 0; pr < P; ++pr) {
      const uint gh = pr / RPW, r = row0 + pr % RPW;
      part[(((size_t)(kvh * G + first + gh) * TGT + b) * M + r) * PART + 2 + lid + i * WGA] = acc[i][pr];
    }
}
#else
__attribute__((reqd_work_group_size(WGA, 1, 1)))
__kernel void df_attn_part(__global const uint* restrict ctrl, __global const uint* restrict dctl,
                           __global const float* restrict q, __global const ushort* restrict ring_k,
                           __global const ushort* restrict ring_v, const float scale, __global float* restrict part) {
  __local float qs[P * HD];   // the G heads' M rows of q: pair pr = gh · M + r
  __local float s[P * PB];    // scores, then e = exp(s - m)
  __local float ml[2 * P];
  const uint group = get_group_id(0), kvh = group / (G / HPW), first = (group % (G / HPW)) * HPW;
  const uint b = get_group_id(1), row0 = get_group_id(2) * RPW, lid = get_local_id(0);
  const uint p = ctrl[CTRL_POS], K = dctl[DCTL_K];
  for (uint e = lid; e < P * HD; e += WGA) {
    const uint pr = e / HD, d = e % HD, gh = pr / RPW, r = row0 + pr % RPW;
    qs[e] = q[((size_t)r * NH + kvh * G + first + gh) * HD + d];
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint t = lid; t < PB; t += WGA) {
    const uint off = b * PB + t;
    const long pos = (long)p - (long)RING + (long)off;
    const uint slot = (uint)(((ulong)p + off) % RING);
    __global const ushort* k = ring_k + ((size_t)slot * NKV + kvh) * HD;
    for (uint pr = 0; pr < P; ++pr) {
      const uint r = row0 + pr % RPW;
      const long lo = (long)p + (long)r - (long)(WIN - 1);
      float sc = -INFINITY;
      if (pos >= 0 && pos >= lo && r <= K) {
        float a = 0.0f;
        for (uint d = 0; d < HD; ++d) a = a + qs[pr * HD + d] * bf16f(k[d]);
        sc = a * scale;
      }
      s[pr * PB + t] = sc;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint pr = lid; pr < P; pr += WGA) {
    float m = -INFINITY;
    for (uint t = 0; t < PB; ++t) m = fmax(m, s[pr * PB + t]);
    float l = 0.0f;
    for (uint t = 0; t < PB; ++t) {
      const float sc = s[pr * PB + t];
      const float e = (m == -INFINITY || sc == -INFINITY) ? 0.0f : df_exp(sc - m);
      s[pr * PB + t] = e;
      l = l + e;
    }
    ml[2 * pr] = m;
    ml[2 * pr + 1] = l;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  for (uint d = lid; d < HD; d += WGA) {
    float acc[P];
    for (uint pr = 0; pr < P; ++pr) acc[pr] = 0.0f;
    for (uint t = 0; t < PB; ++t) {
      const uint slot = (uint)(((ulong)p + b * PB + t) % RING);
      const float v = bf16f(ring_v[((size_t)slot * NKV + kvh) * HD + d]);
      for (uint pr = 0; pr < P; ++pr) {
        const float e = s[pr * PB + t];
        if (e != 0.0f) acc[pr] = acc[pr] + e * v;
      }
    }
    for (uint pr = 0; pr < P; ++pr) {
      const uint gh = pr / RPW, r = row0 + pr % RPW;
      __global float* o = part + (((size_t)(kvh * G + first + gh) * TGT + b) * M + r) * PART;
      o[2 + d] = acc[pr];
      if (d == 0) {
        o[0] = ml[2 * pr];
        o[1] = ml[2 * pr + 1];
      }
    }
  }
}
#endif

// SEQS (df_attn_dpas.cl's header): the rows are blocks from the row table `seqs` (no ctrl / dctl); row r
// of block z sees only its own block's keys row0 .. row0 + K, and a row past its block's K (or in no block) writes zeros.
// The skipped keys weigh exactly 0, so a block is bitwise the same block alone at rows 0..
__attribute__((reqd_work_group_size(HD, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
#ifdef SEQS
__kernel void df_attn_reduce(__global const uint* restrict seqs,
                             __global const float* restrict part, __global const float* restrict q,
                             __global const float* restrict kb, __global const float* restrict vb, const float scale,
                             __global ushort* restrict out) {
#else
__kernel void df_attn_reduce(__global const uint* restrict ctrl, __global const uint* restrict dctl,
                             __global const float* restrict part, __global const float* restrict q,
                             __global const float* restrict kb, __global const float* restrict vb, const float scale,
                             __global ushort* restrict out) {
#endif
  __local float sb[M];
  __local float wts[TGT + M];
  __local float mlsum[2];
  const uint h = get_group_id(0), r = get_group_id(1), d = get_local_id(0);
#ifdef SEQS
  const uint z = seqs[r];
  const uint row0 = z == 0xFFFFFFFFu ? 0 : seqs[M + 8 * z], K = z == 0xFFFFFFFFu ? 0 : seqs[M + 8 * z + 3];
  const uint kvh = h / G;
  __global ushort* o = out + (size_t)r * NH * HD + (size_t)h * HD;
  if (z == 0xFFFFFFFFu || r - row0 > K) {
    o[d] = 0;
    return;
  }
#else
  const uint K = dctl[DCTL_K], kvh = h / G;
  __global ushort* o = out + (size_t)r * NH * HD + (size_t)h * HD;
  if (r > K) {
    o[d] = 0;
    return;
  }
#endif
  __global const float* qr = q + ((size_t)r * NH + h) * HD;
  if (d < M) {
    float sc = -INFINITY;
#ifdef SEQS
    if (d >= row0 && d - row0 <= K && (!CAUSAL || d <= r)) {
#else
    if (d <= K && (!CAUSAL || d <= r)) {
#endif
      __global const float* k = kb + ((size_t)d * NKV + kvh) * HD;
      float a = 0.0f;
      for (uint i = 0; i < HD; ++i) a = a + qr[i] * k[i];
      sc = a * scale;
    }
    sb[d] = sc;
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  __global const float* pb = part + ((size_t)h * TGT * M + r) * PART;   // block b at pb + b · M · PART
  // The weights on sub-group 0, a lane per block (blocks lane, lane + 16, ...) and per block key: every block's m and
  // l read at once and the exps side by side, where one lane walked the blocks twice. The max is exact in any order and
  // l is summed in the walk's order (blocks ascending, then the keys) by broadcasts: the walk's weights and l, bitwise.
  if (d < SG) {
    float mb[NBL], lb[NBL], wk[NKL];
    float m = -INFINITY;
    for (uint k = 0; k < NBL; ++k) {
      const uint b = d + SG * k;
      mb[k] = b < TGT ? pb[(size_t)b * M * PART] : -INFINITY;
      lb[k] = b < TGT ? pb[(size_t)b * M * PART + 1] : 0.0f;
      m = fmax(m, mb[k]);
    }
    for (uint k = 0; k < NKL; ++k) {
      wk[k] = d + SG * k < M ? sb[d + SG * k] : -INFINITY;
      m = fmax(m, wk[k]);
    }
    m = sub_group_reduce_max(m);
    for (uint k = 0; k < NBL; ++k) {
      const float w = mb[k] == -INFINITY ? 0.0f : df_exp(mb[k] - m);
      if (d + SG * k < TGT) wts[d + SG * k] = w;
      lb[k] = lb[k] * w;
    }
    for (uint k = 0; k < NKL; ++k) {
      wk[k] = wk[k] == -INFINITY ? 0.0f : df_exp(wk[k] - m);
      if (d + SG * k < M) wts[TGT + d + SG * k] = wk[k];
    }
    float l = 0.0f;
    for (uint k = 0; k < NBL; ++k)
      for (uint t = 0; t < SG && SG * k + t < TGT; ++t) l = l + sub_group_broadcast(lb[k], t);
    for (uint k = 0; k < NKL; ++k)
      for (uint t = 0; t < SG && SG * k + t < M; ++t) l = l + sub_group_broadcast(wk[k], t);
    if (d == 0) {
      mlsum[0] = m;
      mlsum[1] = l;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);
  float acc = 0.0f;
  for (uint b = 0; b < TGT; ++b) acc = acc + pb[(size_t)b * M * PART + 2 + d] * wts[b];
  for (uint j = 0; j < M; ++j) {
    const float w = wts[TGT + j];
    if (w != 0.0f) acc = acc + w * vb[((size_t)j * NKV + kvh) * HD + d];
  }
  o[d] = f2bf(acc / mlsum[1]);
}
