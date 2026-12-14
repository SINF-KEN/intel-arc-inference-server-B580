// pf_unpack_bf16_3bit: losslessly unpack a Bf16Packed3 AoS blob back into
// its bit-exact [N][K] row-major BF16 matrix.
//
// Format (64-byte aligned sections inside the flat blob):
//   header[64B]: lut[8], N, K, exc_count, pad, off_row_exc, off_blocks, off_exc, reserved, total_bytes
//   row_exc_off[N + 1] (uint): starting byte index in exc for each row
//   blocks[N * (K / 64)] (88 bytes each): 64 bytes sm + 3 ulong bitplanes (b0, b1, b2)
//   exc[exc_count + 64] (uchar): exact 8-bit exponents for lanes with code == 7
#pragma OPENCL EXTENSION cl_intel_subgroups : enable

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_unpack_bf16_3bit(__global const uchar* restrict blob,
                                  __global ushort* restrict dst,
                                  uint N, uint K) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * 4u + sg;
  if (row >= N) return;

  const ulong lut64 = *(__global const ulong*)blob;
  const ulong off_row_exc = *(__global const ulong*)(blob + 24);
  const ulong off_blocks  = *(__global const ulong*)(blob + 32);
  const ulong off_exc     = *(__global const ulong*)(blob + 40);

  __global const uint*  row_exc_off = (__global const uint*)(blob + off_row_exc);
  const uint blocks = K >> 6;
  __global const uchar* blk_row     = blob + off_blocks + (size_t)row * blocks * 88u;
  __global const uchar* exc         = blob + off_exc;
  __global ushort*      out_row     = dst + (size_t)row * K;

  uint ep = row_exc_off[row];
  const uint shift = lane * 4u;

  for (uint b = 0; b < blocks; ++b) {
    __global const uchar* blk = blk_row + (size_t)b * 88u;
    __global const ulong* pl = (__global const ulong*)(blk + 64u);
    const ulong b0 = pl[0];
    const ulong b1 = pl[1];
    const ulong b2 = pl[2];
    const ulong esc_all = b0 & b1 & b2;

    const uint m0 = (uint)(b0 >> shift) & 0xFu;
    const uint m1 = (uint)(b1 >> shift) & 0xFu;
    const uint m2 = (uint)(b2 >> shift) & 0xFu;
    const uint mesc = m0 & m1 & m2;

    uint my_off = ep + sub_group_scan_exclusive_add(popcount(mesc));
    ep += (uint)popcount(esc_all);

    const uint sm4 = ((__global const uint*)blk)[lane];
    ushort4 w4;
    {
      const uint c = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((uint)(lut64 >> (c * 8u)) & 0xFFu);
      const uint s = sm4 & 0xFFu;
      w4.s0 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    {
      const uint c = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((uint)(lut64 >> (c * 8u)) & 0xFFu);
      const uint s = (sm4 >> 8) & 0xFFu;
      w4.s1 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    {
      const uint c = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((uint)(lut64 >> (c * 8u)) & 0xFFu);
      const uint s = (sm4 >> 16) & 0xFFu;
      w4.s2 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    {
      const uint c = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((uint)(lut64 >> (c * 8u)) & 0xFFu);
      const uint s = (sm4 >> 24) & 0xFFu;
      w4.s3 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    ((__global ushort4*)(out_row + b * 64u))[lane] = w4;
  }
}

// Fused lossless Bf16Packed3 GEMV for M=1: reads compressed weights directly in subgroup registers
// using 4-way SWAR bitselect LUT + uniform escape popcount (no subgroup scan, 1 coalesced bitplane load).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gemv_bf16_3bit_m1(__global const uchar* restrict blob,
                                   __global const ushort* restrict x,
                                   __global float* restrict out,
                                   uint N, uint K) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * 8u + sg;
  if (row >= N) return;

  const uint lut_lo = ((__global const uint*)blob)[0];
  const uint lut_hi = ((__global const uint*)blob)[1];
  const uint L0 = (lut_lo & 0xFFu) * 0x01010101u;
  const uint L1 = ((lut_lo >> 8) & 0xFFu) * 0x01010101u;
  const uint L2 = ((lut_lo >> 16) & 0xFFu) * 0x01010101u;
  const uint L3 = ((lut_lo >> 24) & 0xFFu) * 0x01010101u;
  const uint L4 = (lut_hi & 0xFFu) * 0x01010101u;
  const uint L5 = ((lut_hi >> 8) & 0xFFu) * 0x01010101u;
  const uint L6 = ((lut_hi >> 16) & 0xFFu) * 0x01010101u;

  const ulong off_row_exc = *(__global const ulong*)(blob + 24);
  const ulong off_blocks  = *(__global const ulong*)(blob + 32);
  const ulong off_exc     = *(__global const ulong*)(blob + 40);

  __global const uint*  row_exc_off = (__global const uint*)(blob + off_row_exc);
  const uint blocks = K >> 6;
  __global const uchar* blk_row     = blob + off_blocks + (size_t)row * blocks * 88u;
  __global const uchar* exc         = blob + off_exc;

  uint ep = row_exc_off[row];
  const uint hi_half = lane >> 3;
  const uint shift32 = (lane & 7u) * 4u;
  const uint pre_mask = (1u << shift32) - 1u;
  float acc0 = 0.0f;
  float acc1 = 0.0f;

  uint b = 0;
  for (; b + 1u < blocks; b += 2u) {
    // Issue memory loads for 2 blocks (176 bytes) up front to maximize GDDR6 MLP on Xe2.
    __global const uint* blk0 = (__global const uint*)(blk_row + (size_t)b * 88u);
    __global const uint* blk1 = (__global const uint*)(blk_row + (size_t)(b + 1u) * 88u);
    const uint sm4_0 = blk0[lane];
    const uint pl_0  = (lane < 6u) ? blk0[16u + lane] : 0u;
    const ushort4 x4_0 = ((__global const ushort4*)(x + b * 64u))[lane];
    const uint sm4_1 = blk1[lane];
    const uint pl_1  = (lane < 6u) ? blk1[16u + lane] : 0u;
    const ushort4 x4_1 = ((__global const ushort4*)(x + (b + 1u) * 64u))[lane];

    // --- Block 0 ---
    {
      const uint b0_lo = sub_group_broadcast(pl_0, 0);
      const uint b0_hi = sub_group_broadcast(pl_0, 1);
      const uint b1_lo = sub_group_broadcast(pl_0, 2);
      const uint b1_hi = sub_group_broadcast(pl_0, 3);
      const uint b2_lo = sub_group_broadcast(pl_0, 4);
      const uint b2_hi = sub_group_broadcast(pl_0, 5);

      const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
      const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;
      const uint m2 = ((hi_half ? b2_hi : b2_lo) >> shift32) & 0xFu;
      const uint mesc = m0 & m1 & m2;

      const uint t0 = (m0 * 0x00204081u) & 0x01010101u;
      const uint t1 = (m1 * 0x00204081u) & 0x01010101u;
      const uint t2 = (m2 * 0x00204081u) & 0x01010101u;
      const uint M0 = (t0 << 8) - t0;
      const uint M1 = (t1 << 8) - t1;
      const uint M2 = (t2 << 8) - t2;

      uint exp4 = bitselect(bitselect(bitselect(L0, L1, M0), bitselect(L2, L3, M0), M1),
                            bitselect(bitselect(L4, L5, M0), L6, M1), M2);

      const uint esc_lo = b0_lo & b1_lo & b2_lo;
      const uint esc_hi = b0_hi & b1_hi & b2_hi;
      const uint esc_lo_cnt = popcount(esc_lo);
      if (mesc) {
        uint my_off = ep + (hi_half ? (esc_lo_cnt + popcount(esc_hi & pre_mask)) : popcount(esc_lo & pre_mask));
        if (mesc & 1u) exp4 = (exp4 & 0xFFFFFF00u) | (uint)exc[my_off++];
        if (mesc & 2u) exp4 = (exp4 & 0xFFFF00FFu) | ((uint)exc[my_off++] << 8);
        if (mesc & 4u) exp4 = (exp4 & 0xFF00FFFFu) | ((uint)exc[my_off++] << 16);
        if (mesc & 8u) exp4 = (exp4 & 0x00FFFFFFu) | ((uint)exc[my_off++] << 24);
      }
      ep += esc_lo_cnt + popcount(esc_hi);

      const uchar4 lo4 = as_uchar4((sm4_0 & 0x7F7F7F7Fu) | ((exp4 & 0x01010101u) << 7));
      const uchar4 hi4 = as_uchar4((sm4_0 & 0x80808080u) | ((exp4 >> 1) & 0x7F7F7F7Fu));
      acc0 = fma(as_float(((uint)hi4.s0 << 24) | ((uint)lo4.s0 << 16)), as_float((uint)x4_0.s0 << 16), acc0);
      acc1 = fma(as_float(((uint)hi4.s1 << 24) | ((uint)lo4.s1 << 16)), as_float((uint)x4_0.s1 << 16), acc1);
      acc0 = fma(as_float(((uint)hi4.s2 << 24) | ((uint)lo4.s2 << 16)), as_float((uint)x4_0.s2 << 16), acc0);
      acc1 = fma(as_float(((uint)hi4.s3 << 24) | ((uint)lo4.s3 << 16)), as_float((uint)x4_0.s3 << 16), acc1);
    }

    // --- Block 1 ---
    {
      const uint b0_lo = sub_group_broadcast(pl_1, 0);
      const uint b0_hi = sub_group_broadcast(pl_1, 1);
      const uint b1_lo = sub_group_broadcast(pl_1, 2);
      const uint b1_hi = sub_group_broadcast(pl_1, 3);
      const uint b2_lo = sub_group_broadcast(pl_1, 4);
      const uint b2_hi = sub_group_broadcast(pl_1, 5);

      const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
      const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;
      const uint m2 = ((hi_half ? b2_hi : b2_lo) >> shift32) & 0xFu;
      const uint mesc = m0 & m1 & m2;

      const uint t0 = (m0 * 0x00204081u) & 0x01010101u;
      const uint t1 = (m1 * 0x00204081u) & 0x01010101u;
      const uint t2 = (m2 * 0x00204081u) & 0x01010101u;
      const uint M0 = (t0 << 8) - t0;
      const uint M1 = (t1 << 8) - t1;
      const uint M2 = (t2 << 8) - t2;

      uint exp4 = bitselect(bitselect(bitselect(L0, L1, M0), bitselect(L2, L3, M0), M1),
                            bitselect(bitselect(L4, L5, M0), L6, M1), M2);

      const uint esc_lo = b0_lo & b1_lo & b2_lo;
      const uint esc_hi = b0_hi & b1_hi & b2_hi;
      const uint esc_lo_cnt = popcount(esc_lo);
      if (mesc) {
        uint my_off = ep + (hi_half ? (esc_lo_cnt + popcount(esc_hi & pre_mask)) : popcount(esc_lo & pre_mask));
        if (mesc & 1u) exp4 = (exp4 & 0xFFFFFF00u) | (uint)exc[my_off++];
        if (mesc & 2u) exp4 = (exp4 & 0xFFFF00FFu) | ((uint)exc[my_off++] << 8);
        if (mesc & 4u) exp4 = (exp4 & 0xFF00FFFFu) | ((uint)exc[my_off++] << 16);
        if (mesc & 8u) exp4 = (exp4 & 0x00FFFFFFu) | ((uint)exc[my_off++] << 24);
      }
      ep += esc_lo_cnt + popcount(esc_hi);

      const uchar4 lo4 = as_uchar4((sm4_1 & 0x7F7F7F7Fu) | ((exp4 & 0x01010101u) << 7));
      const uchar4 hi4 = as_uchar4((sm4_1 & 0x80808080u) | ((exp4 >> 1) & 0x7F7F7F7Fu));
      acc0 = fma(as_float(((uint)hi4.s0 << 24) | ((uint)lo4.s0 << 16)), as_float((uint)x4_1.s0 << 16), acc0);
      acc1 = fma(as_float(((uint)hi4.s1 << 24) | ((uint)lo4.s1 << 16)), as_float((uint)x4_1.s1 << 16), acc1);
      acc0 = fma(as_float(((uint)hi4.s2 << 24) | ((uint)lo4.s2 << 16)), as_float((uint)x4_1.s2 << 16), acc0);
      acc1 = fma(as_float(((uint)hi4.s3 << 24) | ((uint)lo4.s3 << 16)), as_float((uint)x4_1.s3 << 16), acc1);
    }
  }
  if (b < blocks) {
    __global const uint* blk0 = (__global const uint*)(blk_row + (size_t)b * 88u);
    const uint sm4_0 = blk0[lane];
    const uint pl_0  = (lane < 6u) ? blk0[16u + lane] : 0u;
    const ushort4 x4_0 = ((__global const ushort4*)(x + b * 64u))[lane];
    const uint b0_lo = sub_group_broadcast(pl_0, 0);
    const uint b0_hi = sub_group_broadcast(pl_0, 1);
    const uint b1_lo = sub_group_broadcast(pl_0, 2);
    const uint b1_hi = sub_group_broadcast(pl_0, 3);
    const uint b2_lo = sub_group_broadcast(pl_0, 4);
    const uint b2_hi = sub_group_broadcast(pl_0, 5);
    const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
    const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;
    const uint m2 = ((hi_half ? b2_hi : b2_lo) >> shift32) & 0xFu;
    const uint mesc = m0 & m1 & m2;
    const uint t0 = (m0 * 0x00204081u) & 0x01010101u;
    const uint t1 = (m1 * 0x00204081u) & 0x01010101u;
    const uint t2 = (m2 * 0x00204081u) & 0x01010101u;
    const uint M0 = (t0 << 8) - t0;
    const uint M1 = (t1 << 8) - t1;
    const uint M2 = (t2 << 8) - t2;
    uint exp4 = bitselect(bitselect(bitselect(L0, L1, M0), bitselect(L2, L3, M0), M1),
                          bitselect(bitselect(L4, L5, M0), L6, M1), M2);
    const uint esc_lo = b0_lo & b1_lo & b2_lo;
    const uint esc_hi = b0_hi & b1_hi & b2_hi;
    const uint esc_lo_cnt = popcount(esc_lo);
    if (mesc) {
      uint my_off = ep + (hi_half ? (esc_lo_cnt + popcount(esc_hi & pre_mask)) : popcount(esc_lo & pre_mask));
      if (mesc & 1u) exp4 = (exp4 & 0xFFFFFF00u) | (uint)exc[my_off++];
      if (mesc & 2u) exp4 = (exp4 & 0xFFFF00FFu) | ((uint)exc[my_off++] << 8);
      if (mesc & 4u) exp4 = (exp4 & 0xFF00FFFFu) | ((uint)exc[my_off++] << 16);
      if (mesc & 8u) exp4 = (exp4 & 0x00FFFFFFu) | ((uint)exc[my_off++] << 24);
    }
    const uchar4 lo4 = as_uchar4((sm4_0 & 0x7F7F7F7Fu) | ((exp4 & 0x01010101u) << 7));
    const uchar4 hi4 = as_uchar4((sm4_0 & 0x80808080u) | ((exp4 >> 1) & 0x7F7F7F7Fu));
    acc0 = fma(as_float(((uint)hi4.s0 << 24) | ((uint)lo4.s0 << 16)), as_float((uint)x4_0.s0 << 16), acc0);
    acc1 = fma(as_float(((uint)hi4.s1 << 24) | ((uint)lo4.s1 << 16)), as_float((uint)x4_0.s1 << 16), acc1);
    acc0 = fma(as_float(((uint)hi4.s2 << 24) | ((uint)lo4.s2 << 16)), as_float((uint)x4_0.s2 << 16), acc0);
    acc1 = fma(as_float(((uint)hi4.s3 << 24) | ((uint)lo4.s3 << 16)), as_float((uint)x4_0.s3 << 16), acc1);
  }
  const float sum = sub_group_reduce_add(acc0 + acc1);
  if (lane == 0u) out[row] = sum;
}

// Fused lossless Bf16Packed3 small-batch GEMM for 1 <= rows <= 8 (decode / MTP verify).
__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gemv_bf16_3bit_m8(__global const uchar* restrict blob,
                                   __global const ushort* restrict x,
                                   __global float* restrict out,
                                   uint rows, uint N, uint K, uint pitch) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * 8u + sg;
  if (row >= N) return;

  const uint lut_lo = ((__global const uint*)blob)[0];
  const uint lut_hi = ((__global const uint*)blob)[1];
  const ulong off_row_exc = *(__global const ulong*)(blob + 24);
  const ulong off_blocks  = *(__global const ulong*)(blob + 32);
  const ulong off_exc     = *(__global const ulong*)(blob + 40);

  __global const uint*  row_exc_off = (__global const uint*)(blob + off_row_exc);
  const uint blocks = K >> 6;
  __global const uchar* blk_row     = blob + off_blocks + (size_t)row * blocks * 88u;
  __global const uchar* exc         = blob + off_exc;

  uint ep = row_exc_off[row];
  const uint hi_half = lane >> 3;
  const uint shift32 = (lane & 7u) * 4u;
  float acc[8];
  for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;

  for (uint b = 0; b < blocks; ++b) {
    __global const uchar* blk = blk_row + (size_t)b * 88u;
    __global const uint* pl = (__global const uint*)(blk + 64u);
    const uint b0_lo = pl[0], b0_hi = pl[1];
    const uint b1_lo = pl[2], b1_hi = pl[3];
    const uint b2_lo = pl[4], b2_hi = pl[5];

    const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
    const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;
    const uint m2 = ((hi_half ? b2_hi : b2_lo) >> shift32) & 0xFu;
    const uint mesc = m0 & m1 & m2;

    uint my_off = ep + sub_group_scan_exclusive_add(popcount(mesc));
    ep += popcount(b0_lo & b1_lo & b2_lo) + popcount(b0_hi & b1_hi & b2_hi);

    const uint sm4 = ((__global const uint*)blk)[lane];
    float w0, w1, w2, w3;
    {
      const uint c = (m0 & 1u) | ((m1 & 1u) << 1) | ((m2 & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((((c & 4u) ? lut_hi : lut_lo) >> ((c & 3u) * 8u)) & 0xFFu);
      const uint s = sm4 & 0xFFu;
      w0 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    {
      const uint c = ((m0 >> 1) & 1u) | (((m1 >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((((c & 4u) ? lut_hi : lut_lo) >> ((c & 3u) * 8u)) & 0xFFu);
      const uint s = (sm4 >> 8) & 0xFFu;
      w1 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    {
      const uint c = ((m0 >> 2) & 1u) | (((m1 >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((((c & 4u) ? lut_hi : lut_lo) >> ((c & 3u) * 8u)) & 0xFFu);
      const uint s = (sm4 >> 16) & 0xFFu;
      w2 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    {
      const uint c = ((m0 >> 3) & 1u) | (((m1 >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2);
      const uint e = (c == 7u) ? (uint)exc[my_off++] : ((((c & 4u) ? lut_hi : lut_lo) >> ((c & 3u) * 8u)) & 0xFFu);
      const uint s = (sm4 >> 24) & 0xFFu;
      w3 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    for (uint m = 0; m < rows; ++m) {
      const ushort4 x4 = ((__global const ushort4*)(x + (size_t)m * K + b * 64u))[lane];
      float a = acc[m];
      a = fma(w0, as_float((uint)x4.s0 << 16), a);
      a = fma(w1, as_float((uint)x4.s1 << 16), a);
      a = fma(w2, as_float((uint)x4.s2 << 16), a);
      a = fma(w3, as_float((uint)x4.s3 << 16), a);
      acc[m] = a;
    }
  }
  for (uint m = 0; m < rows; ++m) {
    const float sum = sub_group_reduce_add(acc[m]);
    if (lane == 0u) out[(size_t)m * pitch + row] = sum;
  }
}

// --- Bf16PackedPdep (3-PDEP 10-symbol lossless prefix coding, ~67.0% of BF16) ---

inline uint pdep4_gpu(uint raw, uint ml) {
  const uint r0 = raw & 1u;
  const uint r1 = (raw >> (ml & 1u)) & 1u;
  const uint r2 = (raw >> popcount(ml & 3u)) & 1u;
  const uint r3 = (raw >> popcount(ml & 7u)) & 1u;
  return (r0 | (r1 << 1) | (r2 << 2) | (r3 << 3)) & ml;
}

inline uint pull_bits_lane(__global const uchar* bs, uint my_bp, uint ml) {
  if (!ml) return 0u;
  const uint bi = my_bp >> 3;
  const uint raw = ((uint)bs[bi] | ((uint)bs[bi + 1u] << 8)) >> (my_bp & 7u);
  return pdep4_gpu(raw, ml);
}

inline uint lut16_get(uint lut0, uint lut1, uint lut2, uint lut3, uint idx) {
  const uint w = (idx & 8u) ? ((idx & 4u) ? lut3 : lut2) : ((idx & 4u) ? lut1 : lut0);
  return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

__attribute__((reqd_work_group_size(64, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_unpack_bf16_pdep(__global const uchar* restrict blob,
                                  __global ushort* restrict dst,
                                  uint N, uint K) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * 4u + sg;
  if (row >= N) return;

  __global const uint* hdr_u = (__global const uint*)blob;
  const uint lut0 = hdr_u[0], lut1 = hdr_u[1], lut2 = hdr_u[2], lut3 = hdr_u[3];
  const ulong off_blocks = *(__global const ulong*)(blob + 32);
  const ulong off_bits   = *(__global const ulong*)(blob + 40);
  const ulong off_exc    = *(__global const ulong*)(blob + 48);

  const uint2 meta = ((__global const uint2*)(blob + 64))[row];
  const uint blocks = K >> 6;
  __global const uchar* blk_row = blob + off_blocks + (size_t)row * blocks * 80u;
  __global const uchar* bs      = blob + off_bits + meta.x;
  __global const uchar* exc     = blob + off_exc;
  __global ushort* out_row      = dst + (size_t)row * K;

  uint bp = 0u;
  uint ep = meta.y;
  const uint hi_half = lane >> 3;
  const uint shift32 = (lane & 7u) * 4u;
  const uint pre_mask = (1u << shift32) - 1u;

  for (uint b = 0; b < blocks; ++b) {
    __global const uint* blk_u = (__global const uint*)(blk_row + (size_t)b * 80u);
    const uint sm4 = blk_u[lane];
    const uint pl = (lane < 4u) ? blk_u[16u + lane] : 0u;
    const uint b0_lo = sub_group_broadcast(pl, 0);
    const uint b0_hi = sub_group_broadcast(pl, 1);
    const uint b1_lo = sub_group_broadcast(pl, 2);
    const uint b1_hi = sub_group_broadcast(pl, 3);

    const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
    const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;

    const uint n2_lo_cnt = popcount(b1_lo);
    const uint pre2 = hi_half ? (n2_lo_cnt + popcount(b1_hi & pre_mask)) : popcount(b1_lo & pre_mask);
    const uint m2 = pull_bits_lane(bs, bp + pre2, m1);
    bp += n2_lo_cnt + popcount(b1_hi);

    const uint n3_lo = b1_lo & b0_lo;
    const uint n3_hi = b1_hi & b0_hi;
    const uint n3_lo_cnt = popcount(n3_lo);
    const uint pre3 = hi_half ? (n3_lo_cnt + popcount(n3_hi & pre_mask)) : popcount(n3_lo & pre_mask);
    const uint n3 = m1 & m0;
    const uint m3 = pull_bits_lane(bs, bp + pre3, n3);
    bp += n3_lo_cnt + popcount(n3_hi);

    const uint n4 = n3 & m2;
    uint m4 = 0u;
    if (sub_group_any(n4 != 0u)) {
      const uint c4 = popcount(n4);
      const uint pre4 = sub_group_scan_exclusive_add(c4);
      m4 = pull_bits_lane(bs, bp + pre4, n4);
      bp += sub_group_reduce_add(c4);
    }

    const uint mesc = n4 & m3 & m4;
    uint my_ep = ep;
    if (sub_group_any(mesc != 0u)) {
      const uint ce = popcount(mesc);
      my_ep = ep + sub_group_scan_exclusive_add(ce);
      ep += sub_group_reduce_add(ce);
    }

    const uint m1x = m1 & ~m4;
    ushort4 w4;
    {
      const uint idx = (m0 & 1u) | ((m1x & 1u) << 1) | ((m2 & 1u) << 2) | ((m3 & 1u) << 3);
      const uint e = (mesc & 1u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = sm4 & 0xFFu;
      w4.s0 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    {
      const uint idx = ((m0 >> 1) & 1u) | (((m1x >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2) | (((m3 >> 1) & 1u) << 3);
      const uint e = (mesc & 2u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = (sm4 >> 8) & 0xFFu;
      w4.s1 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    {
      const uint idx = ((m0 >> 2) & 1u) | (((m1x >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2) | (((m3 >> 2) & 1u) << 3);
      const uint e = (mesc & 4u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = (sm4 >> 16) & 0xFFu;
      w4.s2 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    {
      const uint idx = ((m0 >> 3) & 1u) | (((m1x >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2) | (((m3 >> 3) & 1u) << 3);
      const uint e = (mesc & 8u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = (sm4 >> 24) & 0xFFu;
      w4.s3 = (ushort)(((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu));
    }
    ((__global ushort4*)(out_row + b * 64u))[lane] = w4;
  }
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gemv_bf16_pdep_m1(__global const uchar* restrict blob,
                                   __global const ushort* restrict x,
                                   __global float* restrict out,
                                   uint N, uint K) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * 8u + sg;
  if (row >= N) return;

  __global const uint* hdr_u = (__global const uint*)blob;
  const uint lut0 = hdr_u[0], lut1 = hdr_u[1], lut2 = hdr_u[2], lut3 = hdr_u[3];
  const ulong off_blocks = *(__global const ulong*)(blob + 32);
  const ulong off_bits   = *(__global const ulong*)(blob + 40);
  const ulong off_exc    = *(__global const ulong*)(blob + 48);

  const uint2 meta = ((__global const uint2*)(blob + 64))[row];
  const uint blocks = K >> 6;
  __global const uchar* blk_row = blob + off_blocks + (size_t)row * blocks * 80u;
  __global const uchar* bs      = blob + off_bits + meta.x;
  __global const uchar* exc     = blob + off_exc;

  uint bp = 0u;
  uint ep = meta.y;
  const uint hi_half = lane >> 3;
  const uint shift32 = (lane & 7u) * 4u;
  const uint pre_mask = (1u << shift32) - 1u;
  float acc0 = 0.0f, acc1 = 0.0f;

  for (uint b = 0; b < blocks; ++b) {
    __global const uint* blk_u = (__global const uint*)(blk_row + (size_t)b * 80u);
    const uint sm4 = blk_u[lane];
    const uint pl = (lane < 4u) ? blk_u[16u + lane] : 0u;
    const ushort4 x4 = ((__global const ushort4*)(x + b * 64u))[lane];

    const uint b0_lo = sub_group_broadcast(pl, 0);
    const uint b0_hi = sub_group_broadcast(pl, 1);
    const uint b1_lo = sub_group_broadcast(pl, 2);
    const uint b1_hi = sub_group_broadcast(pl, 3);

    const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
    const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;

    const uint n2_lo_cnt = popcount(b1_lo);
    const uint pre2 = hi_half ? (n2_lo_cnt + popcount(b1_hi & pre_mask)) : popcount(b1_lo & pre_mask);
    const uint m2 = pull_bits_lane(bs, bp + pre2, m1);
    bp += n2_lo_cnt + popcount(b1_hi);

    const uint n3_lo = b1_lo & b0_lo;
    const uint n3_hi = b1_hi & b0_hi;
    const uint n3_lo_cnt = popcount(n3_lo);
    const uint pre3 = hi_half ? (n3_lo_cnt + popcount(n3_hi & pre_mask)) : popcount(n3_lo & pre_mask);
    const uint n3 = m1 & m0;
    const uint m3 = pull_bits_lane(bs, bp + pre3, n3);
    bp += n3_lo_cnt + popcount(n3_hi);

    const uint n4 = n3 & m2;
    uint m4 = 0u;
    if (sub_group_any(n4 != 0u)) {
      const uint c4 = popcount(n4);
      const uint pre4 = sub_group_scan_exclusive_add(c4);
      m4 = pull_bits_lane(bs, bp + pre4, n4);
      bp += sub_group_reduce_add(c4);
    }

    const uint mesc = n4 & m3 & m4;
    const uint m1x = m1 & ~m4;

    uint exp4;
    {
      const uint idx0 = (m0 & 1u) | ((m1x & 1u) << 1) | ((m2 & 1u) << 2) | ((m3 & 1u) << 3);
      const uint idx1 = ((m0 >> 1) & 1u) | (((m1x >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2) | (((m3 >> 1) & 1u) << 3);
      const uint idx2 = ((m0 >> 2) & 1u) | (((m1x >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2) | (((m3 >> 2) & 1u) << 3);
      const uint idx3 = ((m0 >> 3) & 1u) | (((m1x >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2) | (((m3 >> 3) & 1u) << 3);
      exp4 = lut16_get(lut0, lut1, lut2, lut3, idx0) |
             (lut16_get(lut0, lut1, lut2, lut3, idx1) << 8) |
             (lut16_get(lut0, lut1, lut2, lut3, idx2) << 16) |
             (lut16_get(lut0, lut1, lut2, lut3, idx3) << 24);
    }
    if (sub_group_any(mesc != 0u)) {
      const uint ce = popcount(mesc);
      uint my_ep = ep + sub_group_scan_exclusive_add(ce);
      ep += sub_group_reduce_add(ce);
      if (mesc & 1u) exp4 = (exp4 & 0xFFFFFF00u) | (uint)exc[my_ep++];
      if (mesc & 2u) exp4 = (exp4 & 0xFFFF00FFu) | ((uint)exc[my_ep++] << 8);
      if (mesc & 4u) exp4 = (exp4 & 0xFF00FFFFu) | ((uint)exc[my_ep++] << 16);
      if (mesc & 8u) exp4 = (exp4 & 0x00FFFFFFu) | ((uint)exc[my_ep++] << 24);
    }

    const uchar4 lo4 = as_uchar4((sm4 & 0x7F7F7F7Fu) | ((exp4 & 0x01010101u) << 7));
    const uchar4 hi4 = as_uchar4((sm4 & 0x80808080u) | ((exp4 >> 1) & 0x7F7F7F7Fu));
    acc0 = fma(as_float(((uint)hi4.s0 << 24) | ((uint)lo4.s0 << 16)), as_float((uint)x4.s0 << 16), acc0);
    acc1 = fma(as_float(((uint)hi4.s1 << 24) | ((uint)lo4.s1 << 16)), as_float((uint)x4.s1 << 16), acc1);
    acc0 = fma(as_float(((uint)hi4.s2 << 24) | ((uint)lo4.s2 << 16)), as_float((uint)x4.s2 << 16), acc0);
    acc1 = fma(as_float(((uint)hi4.s3 << 24) | ((uint)lo4.s3 << 16)), as_float((uint)x4.s3 << 16), acc1);
  }
  const float sum = sub_group_reduce_add(acc0 + acc1);
  if (lane == 0u) out[row] = sum;
}

__attribute__((reqd_work_group_size(128, 1, 1)))
__attribute__((intel_reqd_sub_group_size(16)))
__kernel void pf_gemv_bf16_pdep_m8(__global const uchar* restrict blob,
                                   __global const ushort* restrict x,
                                   __global float* restrict out,
                                   uint rows, uint N, uint K, uint pitch) {
  const uint sg = get_sub_group_id();
  const uint lane = get_sub_group_local_id();
  const uint row = get_group_id(0) * 8u + sg;
  if (row >= N) return;

  __global const uint* hdr_u = (__global const uint*)blob;
  const uint lut0 = hdr_u[0], lut1 = hdr_u[1], lut2 = hdr_u[2], lut3 = hdr_u[3];
  const ulong off_blocks = *(__global const ulong*)(blob + 32);
  const ulong off_bits   = *(__global const ulong*)(blob + 40);
  const ulong off_exc    = *(__global const ulong*)(blob + 48);

  const uint2 meta = ((__global const uint2*)(blob + 64))[row];
  const uint blocks = K >> 6;
  __global const uchar* blk_row = blob + off_blocks + (size_t)row * blocks * 80u;
  __global const uchar* bs      = blob + off_bits + meta.x;
  __global const uchar* exc     = blob + off_exc;

  uint bp = 0u;
  uint ep = meta.y;
  const uint hi_half = lane >> 3;
  const uint shift32 = (lane & 7u) * 4u;
  const uint pre_mask = (1u << shift32) - 1u;
  float acc[8];
  for (uint m = 0; m < 8u; ++m) acc[m] = 0.0f;

  for (uint b = 0; b < blocks; ++b) {
    __global const uint* blk_u = (__global const uint*)(blk_row + (size_t)b * 80u);
    const uint sm4 = blk_u[lane];
    const uint pl = (lane < 4u) ? blk_u[16u + lane] : 0u;
    const uint b0_lo = sub_group_broadcast(pl, 0);
    const uint b0_hi = sub_group_broadcast(pl, 1);
    const uint b1_lo = sub_group_broadcast(pl, 2);
    const uint b1_hi = sub_group_broadcast(pl, 3);

    const uint m0 = ((hi_half ? b0_hi : b0_lo) >> shift32) & 0xFu;
    const uint m1 = ((hi_half ? b1_hi : b1_lo) >> shift32) & 0xFu;

    const uint n2_lo_cnt = popcount(b1_lo);
    const uint pre2 = hi_half ? (n2_lo_cnt + popcount(b1_hi & pre_mask)) : popcount(b1_lo & pre_mask);
    const uint m2 = pull_bits_lane(bs, bp + pre2, m1);
    bp += n2_lo_cnt + popcount(b1_hi);

    const uint n3_lo = b1_lo & b0_lo;
    const uint n3_hi = b1_hi & b0_hi;
    const uint n3_lo_cnt = popcount(n3_lo);
    const uint pre3 = hi_half ? (n3_lo_cnt + popcount(n3_hi & pre_mask)) : popcount(n3_lo & pre_mask);
    const uint n3 = m1 & m0;
    const uint m3 = pull_bits_lane(bs, bp + pre3, n3);
    bp += n3_lo_cnt + popcount(n3_hi);

    const uint n4 = n3 & m2;
    uint m4 = 0u;
    if (sub_group_any(n4 != 0u)) {
      const uint c4 = popcount(n4);
      const uint pre4 = sub_group_scan_exclusive_add(c4);
      m4 = pull_bits_lane(bs, bp + pre4, n4);
      bp += sub_group_reduce_add(c4);
    }

    const uint mesc = n4 & m3 & m4;
    uint my_ep = ep;
    if (sub_group_any(mesc != 0u)) {
      const uint ce = popcount(mesc);
      my_ep = ep + sub_group_scan_exclusive_add(ce);
      ep += sub_group_reduce_add(ce);
    }

    const uint m1x = m1 & ~m4;
    float w0, w1, w2, w3;
    {
      const uint idx = (m0 & 1u) | ((m1x & 1u) << 1) | ((m2 & 1u) << 2) | ((m3 & 1u) << 3);
      const uint e = (mesc & 1u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = sm4 & 0xFFu;
      w0 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    {
      const uint idx = ((m0 >> 1) & 1u) | (((m1x >> 1) & 1u) << 1) | (((m2 >> 1) & 1u) << 2) | (((m3 >> 1) & 1u) << 3);
      const uint e = (mesc & 2u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = (sm4 >> 8) & 0xFFu;
      w1 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    {
      const uint idx = ((m0 >> 2) & 1u) | (((m1x >> 2) & 1u) << 1) | (((m2 >> 2) & 1u) << 2) | (((m3 >> 2) & 1u) << 3);
      const uint e = (mesc & 4u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = (sm4 >> 16) & 0xFFu;
      w2 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    {
      const uint idx = ((m0 >> 3) & 1u) | (((m1x >> 3) & 1u) << 1) | (((m2 >> 3) & 1u) << 2) | (((m3 >> 3) & 1u) << 3);
      const uint e = (mesc & 8u) ? (uint)exc[my_ep++] : lut16_get(lut0, lut1, lut2, lut3, idx);
      const uint s = (sm4 >> 24) & 0xFFu;
      w3 = as_float((((s & 0x80u) << 8) | (e << 7) | (s & 0x7Fu)) << 16);
    }
    for (uint m = 0; m < rows; ++m) {
      const ushort4 x4 = ((__global const ushort4*)(x + (size_t)m * K + b * 64u))[lane];
      float a = acc[m];
      a = fma(w0, as_float((uint)x4.s0 << 16), a);
      a = fma(w1, as_float((uint)x4.s1 << 16), a);
      a = fma(w2, as_float((uint)x4.s2 << 16), a);
      a = fma(w3, as_float((uint)x4.s3 << 16), a);
      acc[m] = a;
    }
  }
  for (uint m = 0; m < rows; ++m) {
    const float sum = sub_group_reduce_add(acc[m]);
    if (lane == 0u) out[(size_t)m * pitch + row] = sum;
  }
}
