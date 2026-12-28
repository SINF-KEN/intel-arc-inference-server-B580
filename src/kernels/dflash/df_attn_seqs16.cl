// df_attn_seqs16.cl - df_attn_part of the batched draft over SIXTEEN rings: df_attn_dpas.cl's SEQS path (KS 1, a
// block's DPAS rows the 8-row block that holds its row0) with sixteen requests' rings bound where that source binds
// four or eight. Read its header first: the ring, the window, the row table, the partial layout. The reduce is
// df_attn_rows.cl's df_attn_reduce at the list's rows (it reads only the row table).
//
//   df_attn_part(seqs, q, ring_k0..15, ring_v0..15, scale, part)   grid (NKV, TGT, blocks), WG 16 G
//     seqs  uint [M + 8 x 16]: per row its block (0xFFFFFFFF: unused), then per block row0, rows, pos, K, ..
//           (df_prep.cl's table; a block with rows 0 returns at once)
//     q     df_qkv_prep's rows and their hi / mid / lo split
//     part  fp32 [NH][TGT][M][HD + 2], df_attn_dpas.cl's partials
//   Work-group z is block z: its ring (ring_k<z> / ring_v<z>), its rows at pos + (i - row0), live while i - row0 <= K.
//
// The arithmetic is df_attn_dpas.cl's SEQS path statement by statement - S by key atoms with the dim atoms inside and
// q's hi, mid, lo in that order, the scores through SLM behind the work-group's one barrier, the row max,
// p = df_exp(s - m) split3, P V by key atoms - so a block's partial words are those of the four- and eight-ring builds
// for the same table row and ring (a DPAS output row is its A row's: property R). Only the ring a work-group reads is
// picked among sixteen. BLK2D 1 (default): a key atom's K and V by 2D block reads (bitwise the per-lane loads; an atom
// whose 16 slots wrap the ring keeps them). BLK2D 0: the per-lane loads.
// f2bf rounds in software with one NaN word, as df_attn_dpas.cl's.
//
// Registers (128 a thread): q's three terms of the HD / 16 dim atoms are 96 in S, the output accumulators 64 in P V.
// The 32 ring pointers are read once at entry, two stay. Threads: a work-group is G sub-groups (one a q head) and
// [G][8][PB] fp32 of SLM - 8 threads and 16 KB at 16 / 2 heads, 4 threads and 8 KB at 32 / 8: eight and sixteen
// work-groups an Xe-core by its 128 KB of SLM, 64 threads either way, all resident at 128 registers (half of them at
// 256).
#pragma OPENCL EXTENSION cl_intel_subgroups : enable
#pragma OPENCL EXTENSION cl_intel_subgroups_short : enable
#pragma OPENCL FP_CONTRACT OFF

#if !defined(NH) || !defined(NKV) || !defined(HD) || !defined(RING) || !defined(WIN) || !defined(PB) || !defined(M)
#error "M, NH, NKV, HD, RING, WIN and PB must be defined"
#endif
#if !defined(SEQS) || SEQS != 16 || (M != 32 && M != 64)
#error "df_attn_seqs16: SEQS 16 at M 32 or 64 (sixteen blocks in four or eight 8-row DPAS row blocks)"
#endif
#if defined(KS) && KS != 1
#error "df_attn_seqs16: KS 1 (one sub-group a q head)"
#endif
#if FULL_TARGETS || SLMKV || RB2
#error "df_attn_seqs16: the ring form's SEQS path only"
#endif
#define G (NH / NKV)
#define TGT (RING / PB)
#define PART (HD + 2)
#define SG 16
#define DA (HD / 16)   // dim atoms
#define KA (PB / 16)   // key atoms
#if (HD % 16) != 0 || (PB % 16) != 0 || (RING % PB) != 0 || RING < WIN
#error "df_attn_seqs16: HD and PB multiples of 16, RING a multiple of PB and >= WIN"
#endif
#ifndef BLK2D
#define BLK2D 1
#endif
#if BLK2D
#pragma OPENCL EXTENSION cl_intel_subgroup_2d_block_io : enable
#define RING_ROW_BYTES (NKV * HD * 2)
#endif

inline ushort f2bf(float f) {
  const uint u = as_uint(f);
  if ((u & 0x7FFFFFFFu) > 0x7F800000u) return (ushort)0x7FC0;
  return (ushort)((u + 0x7FFFu + ((u >> 16) & 1u)) >> 16);
}
inline float bf16f(ushort h) { return as_float(((uint)h) << 16); }

// df_attn.cl's exp (bitwise dfref::attn_exp), not the device's.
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

// x = hi + mid + lo in bf16 (each the rne of what the previous left): ~24 significant bits, an fp32 value's.
inline void split3(float x, ushort* hi, ushort* mid, ushort* lo) {
  *hi = f2bf(x);
  const float r1 = x - bf16f(*hi);
  *mid = f2bf(r1);
  *lo = f2bf(r1 - bf16f(*mid));
}
// q's rows rb 8 .. rb 8 + 7 of head h as the A operand, hi, mid and lo: df_qkv_prep's split (df_prep.cl) after the
// fp32 rows - row i of dim atom a at lane = the atom's dim, bitwise split3 of the fp32 row.
inline void q_split_rows(__global const float* q, uint rb, uint h, short8* qh, short8* qm, short8* ql) {
  __global const ushort* qs = (__global const ushort*)(q + (size_t)M * NH * HD) + (size_t)(rb * NH + h) * DA * 3 * 8 * SG;
  for (uint a = 0; a < DA; ++a) {
    qh[a] = as_short8(intel_sub_group_block_read_us8(qs + (a * 3 + 0) * 8 * SG));
    qm[a] = as_short8(intel_sub_group_block_read_us8(qs + (a * 3 + 1) * 8 * SG));
    ql[a] = as_short8(intel_sub_group_block_read_us8(qs + (a * 3 + 2) * 8 * SG));
  }
}

inline void set8(short8* v, int i, ushort x) {
  switch (i) {
    case 0: v->s0 = x; break; case 1: v->s1 = x; break; case 2: v->s2 = x; break; case 3: v->s3 = x; break;
    case 4: v->s4 = x; break; case 5: v->s5 = x; break; case 6: v->s6 = x; break; default: v->s7 = x; break;
  }
}

inline float f8(float8 v, int i) {
  switch (i) {
    case 0: return v.s0; case 1: return v.s1; case 2: return v.s2; case 3: return v.s3;
    case 4: return v.s4; case 5: return v.s5; case 6: return v.s6; default: return v.s7;
  }
}

// one of four by the block's low two bits, one of sixteen by all four (uniform in the work-group)
#define PICK4(z, a, b, c, d) ((z) == 0 ? (a) : (z) == 1 ? (b) : (z) == 2 ? (c) : (d))
#define PICK16(z, p)                                                                         \
  ((z) < 8 ? ((z) < 4 ? PICK4(z, p##0, p##1, p##2, p##3) : PICK4((z) - 4, p##4, p##5, p##6, p##7)) \
           : ((z) < 12 ? PICK4((z) - 8, p##8, p##9, p##10, p##11) : PICK4((z) - 12, p##12, p##13, p##14, p##15)))

__attribute__((reqd_work_group_size(SG * G, 1, 1)))
__attribute__((intel_reqd_sub_group_size(SG)))
__kernel void df_attn_part(__global const uint* restrict seqs, __global const float* restrict q,
                           __global const ushort* restrict ring_k0, __global const ushort* restrict ring_k1,
                           __global const ushort* restrict ring_k2, __global const ushort* restrict ring_k3,
                           __global const ushort* restrict ring_k4, __global const ushort* restrict ring_k5,
                           __global const ushort* restrict ring_k6, __global const ushort* restrict ring_k7,
                           __global const ushort* restrict ring_k8, __global const ushort* restrict ring_k9,
                           __global const ushort* restrict ring_k10, __global const ushort* restrict ring_k11,
                           __global const ushort* restrict ring_k12, __global const ushort* restrict ring_k13,
                           __global const ushort* restrict ring_k14, __global const ushort* restrict ring_k15,
                           __global const ushort* restrict ring_v0, __global const ushort* restrict ring_v1,
                           __global const ushort* restrict ring_v2, __global const ushort* restrict ring_v3,
                           __global const ushort* restrict ring_v4, __global const ushort* restrict ring_v5,
                           __global const ushort* restrict ring_v6, __global const ushort* restrict ring_v7,
                           __global const ushort* restrict ring_v8, __global const ushort* restrict ring_v9,
                           __global const ushort* restrict ring_v10, __global const ushort* restrict ring_v11,
                           __global const ushort* restrict ring_v12, __global const ushort* restrict ring_v13,
                           __global const ushort* restrict ring_v14, __global const ushort* restrict ring_v15,
                           const float scale, __global float* restrict part) {
  __local float s_all[G][8][PB];   // the scores, then read back by row for the max
  const uint kvh = get_group_id(0), b = get_group_id(1);
  const uint g = get_sub_group_id();
  const uint lane = get_sub_group_local_id(), h = kvh * G + g;
  const uint z = get_group_id(2);
  const uint row0 = seqs[M + 8 * z], rows = seqs[M + 8 * z + 1], p = seqs[M + 8 * z + 2], K = seqs[M + 8 * z + 3];
  __global const ushort* restrict ring_k = PICK16(z, ring_k);
  __global const ushort* restrict ring_v = PICK16(z, ring_v);
  if (rows == 0) return;   // a slot with no rows this step (uniform: the whole group returns before any barrier)
  const uint i0 = row0 & ~7u;   // the DPAS row block's first table row: the 8-row block that holds row0

  // ---- q as the A operand, hi, mid and lo ----------------------------------------------------------------------------
  short8 qh[DA], qm[DA], ql[DA];
  q_split_rows(q, i0 / 8, h, qh, qm, ql);   // the block's rows at rows row0 - i0 .. of the 8

  // ---- S: per key atom, the HD / 16 dim atoms, q hi, mid, lo -------------------------------------------------------
  for (uint ka = 0; ka < KA; ++ka) {
    const uint off = b * PB + ka * 16 + lane;   // this lane's key: ring offset
    const long pos = (long)p - (long)RING + (long)off;
    const uint slot = (uint)(((ulong)p + off) % RING);
    __global const uint* krow = (__global const uint*)(ring_k + ((size_t)slot * NKV + kvh) * HD);
    float8 acc = (float8)0.0f;
#if BLK2D
    const uint slot0 = (uint)(((ulong)p + b * PB + ka * 16) % RING);   // the atom's first slot (uniform)
    if (slot0 + 16 <= RING) {
      for (uint a = 0; a < DA; ++a) {
        uint kw[8];
        intel_sub_group_2d_block_read_transpose_32b_16r8x1c((__global void*)ring_k, RING_ROW_BYTES, RING, RING_ROW_BYTES,
                                                            (int2)((int)((kvh * HD + a * 16) / 2), (int)slot0), kw);
        const int8 kb = as_int8(vload8(0, kw));
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qh[a], kb, acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qm[a], kb, acc);
        acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[a], kb, acc);
      }
    } else
#endif
    for (uint a = 0; a < DA; ++a) {
      const int8 kb = as_int8(vload8(0, krow + a * 8));
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qh[a], kb, acc);
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(qm[a], kb, acc);
      acc = intel_sub_group_bf16_bf16_matrix_mad_k16(ql[a], kb, acc);
    }
    for (int i = 0; i < 8; ++i) {
      const uint ri = i0 + (uint)i - row0;   // the row's index in its block (huge below row0)
      const long lo = (long)p + (long)ri - (long)(WIN - 1);
      const bool live = i0 + (uint)i >= row0 && ri < rows && pos >= 0 && pos >= lo && ri <= K;
      s_all[g][i][ka * 16 + lane] = live ? f8(acc, i) * scale : -INFINITY;
    }
  }
  barrier(CLK_LOCAL_MEM_FENCE);

  // ---- each row's max over the block ----------------------------------------------------------------------------
  float mrow[8];
  for (int i = 0; i < 8; ++i) {
    float m = -INFINITY;
    for (uint t = lane; t < PB; t += SG) m = fmax(m, s_all[g][i][t]);
    mrow[i] = sub_group_reduce_max(m);
  }

  // ---- P V: per key atom, p in S's layout (lane = key), V's key pairs per lane (lane = dim) ------------------------
  float8 o[DA];
  for (uint a = 0; a < DA; ++a) o[a] = (float8)0.0f;
  float lsum[8];
  for (int i = 0; i < 8; ++i) lsum[i] = 0.0f;
  for (uint ka = 0; ka < KA; ++ka) {
    short8 ph, pm, pl;
    for (int i = 0; i < 8; ++i) {
      // another block's row or one past K (uniform in the sub-group): p = 0 without the exp - the same zeros
      if (i0 + (uint)i < row0 || i0 + (uint)i - row0 > K || i0 + (uint)i - row0 >= rows) {
        set8(&ph, i, 0);
        set8(&pm, i, 0);
        set8(&pl, i, 0);
        continue;
      }
      const float sc = s_all[g][i][ka * 16 + lane];
      const float e = (mrow[i] == -INFINITY || sc == -INFINITY) ? 0.0f : df_exp(sc - mrow[i]);
      lsum[i] += e;
      ushort hi, mid, lo;
      split3(e, &hi, &mid, &lo);
      set8(&ph, i, hi);
      set8(&pm, i, mid);
      set8(&pl, i, lo);
    }
#if BLK2D
    const uint vs0 = (uint)(((ulong)p + b * PB + ka * 16) % RING);
    if (vs0 + 16 <= RING) {
      for (uint a = 0; a < DA; ++a) {
        uint vw[8];
        intel_sub_group_2d_block_read_transform_16b_16r16x1c((__global void*)ring_v, RING_ROW_BYTES, RING, RING_ROW_BYTES,
                                                             (int2)((int)(kvh * HD + a * 16), (int)vs0), vw);
        const int8 vb = as_int8(vload8(0, vw));
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(ph, vb, o[a]);
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, o[a]);
        o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vb, o[a]);
      }
      continue;
    }
#endif
    uint vslot[16];
    for (int t = 0; t < 16; ++t) vslot[t] = (uint)(((ulong)p + b * PB + ka * 16 + t) % RING);
    for (uint a = 0; a < DA; ++a) {
      int8 vb;
      for (int j = 0; j < 8; ++j) {
        const ushort v0 = ring_v[((size_t)vslot[2 * j] * NKV + kvh) * HD + a * 16 + lane];
        const ushort v1 = ring_v[((size_t)vslot[2 * j + 1] * NKV + kvh) * HD + a * 16 + lane];
        const int w = (int)((uint)v0 | ((uint)v1 << 16));
        switch (j) {
          case 0: vb.s0 = w; break; case 1: vb.s1 = w; break; case 2: vb.s2 = w; break; case 3: vb.s3 = w; break;
          case 4: vb.s4 = w; break; case 5: vb.s5 = w; break; case 6: vb.s6 = w; break; default: vb.s7 = w; break;
        }
      }
      o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(ph, vb, o[a]);
      o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pm, vb, o[a]);
      o[a] = intel_sub_group_bf16_bf16_matrix_mad_k16(pl, vb, o[a]);
    }
  }

  // ---- the partials ----------------------------------------------------------------------------------------------
  for (int i = 0; i < 8; ++i) {
    if (i0 + (uint)i < row0 || i0 + (uint)i - row0 >= rows) continue;   // another block's row
    __global float* dst = part + (((size_t)h * TGT + b) * M + i0 + i) * PART;
    const float l = sub_group_reduce_add(lsum[i]);
    if (lane == 0) {
      dst[0] = mrow[i];
      dst[1] = l;
    }
    for (uint a = 0; a < DA; ++a) dst[2 + a * 16 + lane] = f8(o[a], i);
  }
}
