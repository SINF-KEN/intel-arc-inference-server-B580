#include "runtime/prefill/bf16_packed3.h"

#if defined(__x86_64__)
#include <immintrin.h>
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstring>
#include <stdexcept>

namespace runtime::prefill {

namespace {

constexpr size_t align64(size_t n) { return (n + 63u) & ~size_t(63); }

inline Bf16Packed3Header read_packed3_header(const uint8_t* blob) {
  Bf16Packed3Header hdr{};
  std::memcpy(&hdr, blob, sizeof(hdr));
  return hdr;
}

inline float bf16_to_f32(uint16_t w) {
  uint32_t u = uint32_t(w) << 16;
  float f;
  std::memcpy(&f, &u, sizeof f);
  return f;
}

// Pack X into block-interleaved [K/64][M][64] layout with each 64-element block permuted for
// AVX-512 unpacklo/unpackhi weight order. Contiguous [M][64] blocks eliminate L1D 4K-set aliasing
// on K=6144 (12 KB = 3*4KB) and K=5120 when M=9..16.
void permute_x_for_avx512(const uint16_t* X, uint32_t M, uint32_t K, std::vector<uint16_t>& Xp) {
  Xp.resize(size_t(M) * K);
  const size_t blocks = K / 64;
  for (size_t b = 0; b < blocks; ++b) {
    for (uint32_t m = 0; m < M; ++m) {
      const uint16_t* sb = X + size_t(m) * K + b * 64;
      uint16_t* db = Xp.data() + (b * M + m) * 64;
      for (int lane = 0; lane < 4; ++lane) {
        std::memcpy(db + lane * 8, sb + lane * 16, 16);
        std::memcpy(db + 32 + lane * 8, sb + lane * 16 + 8, 16);
      }
    }
  }
}

void interleave_x_raw(const uint16_t* X, uint32_t M, uint32_t K, std::vector<uint16_t>& Xr) {
  Xr.resize(size_t(M) * K);
  const size_t blocks = K / 64;
  for (size_t b = 0; b < blocks; ++b) {
    for (uint32_t m = 0; m < M; ++m) {
      std::memcpy(Xr.data() + (b * M + m) * 64, X + size_t(m) * K + b * 64, 64 * sizeof(uint16_t));
    }
  }
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2")))
void pack_rows_avx512(const uint16_t* src, uint32_t r0, uint32_t r1, uint32_t K,
                      const uint8_t lut[8], Block3Bit* blocks_all,
                      std::vector<std::vector<uint8_t>>& row_excs) {
  const size_t blocks = K / 64;
  __m512i v_e[7];
  for (int i = 0; i < 7; ++i) v_e[i] = _mm512_set1_epi8(char(lut[i]));
  uint8_t p_lo[64], p_hi[64];
  for (int i = 0; i < 64; ++i) {
    p_lo[i] = uint8_t(2 * i);
    p_hi[i] = uint8_t(2 * i + 1);
  }
  const __m512i v_plo = _mm512_loadu_si512(p_lo);
  const __m512i v_phi = _mm512_loadu_si512(p_hi);
  const __m512i v_7f = _mm512_set1_epi8(0x7f);
  const __m512i v_80 = _mm512_set1_epi8(char(0x80));
  const __m512i v_01 = _mm512_set1_epi8(1);

  for (uint32_t r = r0; r < r1; ++r) {
    auto& ex = row_excs[r];
    ex.reserve(K / 16);
    const uint16_t* row = src + size_t(r) * K;
    Block3Bit* dst_row = blocks_all + size_t(r) * blocks;
    for (size_t b = 0; b < blocks; ++b) {
      const __m512i w0 = _mm512_loadu_si512(row + b * 64);
      const __m512i w1 = _mm512_loadu_si512(row + b * 64 + 32);
      const __m512i lo = _mm512_permutex2var_epi8(w0, v_plo, w1);
      const __m512i hi = _mm512_permutex2var_epi8(w0, v_phi, w1);
      const __m512i sm = _mm512_or_si512(_mm512_and_si512(hi, v_80), _mm512_and_si512(lo, v_7f));
      _mm512_storeu_si512(dst_row[b].sm, sm);
      const __m512i hi_sh = _mm512_slli_epi16(_mm512_and_si512(hi, v_7f), 1);
      const __m512i lo_sh = _mm512_and_si512(_mm512_srli_epi16(lo, 7), v_01);
      const __m512i exp = _mm512_or_si512(hi_sh, lo_sh);

      const __mmask64 k0 = _mm512_cmpeq_epi8_mask(exp, v_e[0]);
      const __mmask64 k1 = _mm512_cmpeq_epi8_mask(exp, v_e[1]);
      const __mmask64 k2 = _mm512_cmpeq_epi8_mask(exp, v_e[2]);
      const __mmask64 k3 = _mm512_cmpeq_epi8_mask(exp, v_e[3]);
      const __mmask64 k4 = _mm512_cmpeq_epi8_mask(exp, v_e[4]);
      const __mmask64 k5 = _mm512_cmpeq_epi8_mask(exp, v_e[5]);
      const __mmask64 k6 = _mm512_cmpeq_epi8_mask(exp, v_e[6]);
      const __mmask64 esc = ~(k0 | k1 | k2 | k3 | k4 | k5 | k6);
      dst_row[b].b0 = uint64_t(k1 | k3 | k5 | esc);
      dst_row[b].b1 = uint64_t(k2 | k3 | k6 | esc);
      dst_row[b].b2 = uint64_t(k4 | k5 | k6 | esc);
      if (esc) {
        const size_t old_sz = ex.size();
        const size_t cnt = size_t(__builtin_popcountll(esc));
        ex.resize(old_sz + cnt);
        _mm512_mask_compressstoreu_epi8(ex.data() + old_sz, esc, exp);
      }
    }
  }
}

template <uint32_t M_CONST>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16")))
void gemm_packed3_rows_avx512_fixed(const uint8_t* blob, const uint16_t* Xp, uint32_t r0, uint32_t r1,
                                    float* out, uint32_t ldc) {
  const Bf16Packed3Header hdr = read_packed3_header(blob);
  const uint32_t K = hdr.K;
  const size_t blocks = K / 64;
  const auto* row_exc = reinterpret_cast<const uint32_t*>(blob + hdr.off_row_exc);
  const auto* blk_base = reinterpret_cast<const Block3Bit*>(blob + hdr.off_blocks);
  const uint8_t* exc_base = blob + hdr.off_exc;

  alignas(16) uint8_t lut16[16] = {};
  std::memcpy(lut16, hdr.lut, 8);
  const __m512i v_lut = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lut16)));
  const __m512i v_01 = _mm512_set1_epi8(1);
  const __m512i v_02 = _mm512_set1_epi8(2);
  const __m512i v_04 = _mm512_set1_epi8(4);
  const __m512i v_7f = _mm512_set1_epi8(0x7f);
  const __m512i v_80 = _mm512_set1_epi8(char(0x80));

  for (uint32_t r = r0; r < r1; ++r) {
    const uint8_t* ep = exc_base + row_exc[r];
    const Block3Bit* row_b = blk_base + size_t(r) * blocks;
    __m512 acc0[M_CONST], acc1[M_CONST];
    for (uint32_t m = 0; m < M_CONST; ++m) {
      acc0[m] = _mm512_setzero_ps();
      acc1[m] = _mm512_setzero_ps();
    }
    for (size_t b = 0; b < blocks; ++b) {
      const Block3Bit& blk = row_b[b];
      const __mmask64 m0 = blk.b0;
      const __mmask64 m1 = blk.b1;
      const __mmask64 m2 = blk.b2;
      __m512i idx = _mm512_maskz_mov_epi8(m0, v_01);
      idx = _mm512_mask_add_epi8(idx, m1, idx, v_02);
      idx = _mm512_mask_add_epi8(idx, m2, idx, v_04);
      __m512i exp = _mm512_shuffle_epi8(v_lut, idx);
      const __mmask64 esc = m0 & m1 & m2;
      // Unconditional branchless expand: real Qwen3.8 weights have ~2.2% exceptions (~76% of
      // 64-weight blocks have >=1 escape), so an if(esc) branch mispredicts ~24% of blocks.
      // Every blob includes +64B zero tail padding after exc so masked loads with esc==0 are safe.
      exp = _mm512_mask_expandloadu_epi8(exp, esc, ep);
      ep += __builtin_popcountll(esc);
      const __m512i sm = _mm512_loadu_si512(blk.sm);
      const __m512i lo = _mm512_or_si512(_mm512_slli_epi16(_mm512_and_si512(exp, v_01), 7),
                                         _mm512_and_si512(sm, v_7f));
      const __m512i hi = _mm512_or_si512(_mm512_and_si512(sm, v_80),
                                         _mm512_and_si512(_mm512_srli_epi16(exp, 1), v_7f));
      const __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi8(lo, hi));
      const __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi8(lo, hi));
      const uint16_t* xb = Xp + b * (size_t(M_CONST) * 64);
      for (uint32_t m = 0; m < M_CONST; ++m) {
        const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64));
        const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64 + 32));
        acc0[m] = _mm512_dpbf16_ps(acc0[m], a0, w0);
        acc1[m] = _mm512_dpbf16_ps(acc1[m], a1, w1);
      }
    }
    for (uint32_t m = 0; m < M_CONST; ++m)
      out[size_t(m) * ldc + r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[m], acc1[m]));
  }
}

template <uint32_t M_CONST>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16")))
void gemm_packed3_rows_avx512_1acc(const uint8_t* blob, const uint16_t* Xp, uint32_t r0, uint32_t r1,
                                   float* out, uint32_t ldc) {
  const Bf16Packed3Header hdr = read_packed3_header(blob);
  const uint32_t K = hdr.K;
  const size_t blocks = K / 64;
  const auto* row_exc = reinterpret_cast<const uint32_t*>(blob + hdr.off_row_exc);
  const auto* blk_base = reinterpret_cast<const Block3Bit*>(blob + hdr.off_blocks);
  const uint8_t* exc_base = blob + hdr.off_exc;

  alignas(16) uint8_t lut16[16] = {};
  std::memcpy(lut16, hdr.lut, 8);
  const __m512i v_lut = _mm512_broadcast_i32x4(_mm_load_si128(reinterpret_cast<const __m128i*>(lut16)));
  // Keep loop-invariant constants to 3 ZMMs (v_lut, v_01, v_7f) so all M_CONST <= 16 accumulators
  // stay live in registers across the entire K-loop with zero stack spills.
  const __m512i v_01 = _mm512_set1_epi8(1);
  const __m512i v_7f = _mm512_set1_epi8(0x7f);

  for (uint32_t r = r0; r < r1; ++r) {
    const uint8_t* ep = exc_base + row_exc[r];
    const Block3Bit* row_b = blk_base + size_t(r) * blocks;
    // Split into two <=512B arrays so GCC SRA scalarizes all M_CONST <= 16 accumulators into ZMMs
    // without emitting shadow stack stores inside the K-loop (GCC's default SRA cap is 512 bytes).
    static_assert(M_CONST > 8 && M_CONST <= 16);
    constexpr uint32_t M_HI = M_CONST - 8;
    __m512 acc_lo[8];
    __m512 acc_hi[M_HI];
    for (uint32_t m = 0; m < 8; ++m) acc_lo[m] = _mm512_setzero_ps();
    for (uint32_t m = 0; m < M_HI; ++m) acc_hi[m] = _mm512_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
      const Block3Bit& blk = row_b[b];
      const __mmask64 m0 = blk.b0;
      const __mmask64 m1 = blk.b1;
      const __mmask64 m2 = blk.b2;
      __m512i idx = _mm512_maskz_mov_epi8(m2, v_01);
      idx = _mm512_add_epi8(idx, idx);
      idx = _mm512_mask_add_epi8(idx, m1, idx, v_01);
      idx = _mm512_add_epi8(idx, idx);
      idx = _mm512_mask_add_epi8(idx, m0, idx, v_01);
      __m512i exp = _mm512_shuffle_epi8(v_lut, idx);
      const __mmask64 esc = m0 & m1 & m2;
      exp = _mm512_mask_expandloadu_epi8(exp, esc, ep);
      ep += __builtin_popcountll(esc);
      const __m512i sm = _mm512_loadu_si512(blk.sm);
      const __m512i lo = _mm512_or_si512(_mm512_slli_epi16(_mm512_and_si512(exp, v_01), 7),
                                         _mm512_and_si512(sm, v_7f));
      const __m512i hi = _mm512_or_si512(_mm512_andnot_si512(v_7f, sm),
                                         _mm512_and_si512(_mm512_srli_epi16(exp, 1), v_7f));
      const uint16_t* xb = Xp + b * (size_t(M_CONST) * 64);
      {
        const __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi8(lo, hi));
        for (uint32_t m = 0; m < 8; ++m) {
          const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64));
          acc_lo[m] = _mm512_dpbf16_ps(acc_lo[m], a0, w0);
        }
        for (uint32_t m = 0; m < M_HI; ++m) {
          const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m + 8) * 64));
          acc_hi[m] = _mm512_dpbf16_ps(acc_hi[m], a0, w0);
        }
      }
      {
        const __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi8(lo, hi));
        for (uint32_t m = 0; m < 8; ++m) {
          const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64 + 32));
          acc_lo[m] = _mm512_dpbf16_ps(acc_lo[m], a1, w1);
        }
        for (uint32_t m = 0; m < M_HI; ++m) {
          const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m + 8) * 64 + 32));
          acc_hi[m] = _mm512_dpbf16_ps(acc_hi[m], a1, w1);
        }
      }
    }
    for (uint32_t m = 0; m < 8; ++m) out[size_t(m) * ldc + r] = _mm512_reduce_add_ps(acc_lo[m]);
    for (uint32_t m = 0; m < M_HI; ++m) out[size_t(m + 8) * ldc + r] = _mm512_reduce_add_ps(acc_hi[m]);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16")))
void gemm_packed3_rows_avx512(const uint8_t* blob, const uint16_t* Xp, uint32_t M,
                              uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  switch (M) {
    case 1:  gemm_packed3_rows_avx512_fixed<1>(blob, Xp, r0, r1, out, ldc); return;
    case 2:  gemm_packed3_rows_avx512_fixed<2>(blob, Xp, r0, r1, out, ldc); return;
    case 3:  gemm_packed3_rows_avx512_fixed<3>(blob, Xp, r0, r1, out, ldc); return;
    case 4:  gemm_packed3_rows_avx512_fixed<4>(blob, Xp, r0, r1, out, ldc); return;
    case 5:  gemm_packed3_rows_avx512_fixed<5>(blob, Xp, r0, r1, out, ldc); return;
    case 6:  gemm_packed3_rows_avx512_fixed<6>(blob, Xp, r0, r1, out, ldc); return;
    case 7:  gemm_packed3_rows_avx512_fixed<7>(blob, Xp, r0, r1, out, ldc); return;
    case 8:  gemm_packed3_rows_avx512_fixed<8>(blob, Xp, r0, r1, out, ldc); return;
    case 9:  gemm_packed3_rows_avx512_1acc<9>(blob, Xp, r0, r1, out, ldc); return;
    case 10: gemm_packed3_rows_avx512_1acc<10>(blob, Xp, r0, r1, out, ldc); return;
    case 11: gemm_packed3_rows_avx512_1acc<11>(blob, Xp, r0, r1, out, ldc); return;
    case 12: gemm_packed3_rows_avx512_1acc<12>(blob, Xp, r0, r1, out, ldc); return;
    case 13: gemm_packed3_rows_avx512_1acc<13>(blob, Xp, r0, r1, out, ldc); return;
    case 14: gemm_packed3_rows_avx512_1acc<14>(blob, Xp, r0, r1, out, ldc); return;
    case 15: gemm_packed3_rows_avx512_1acc<15>(blob, Xp, r0, r1, out, ldc); return;
    case 16: gemm_packed3_rows_avx512_1acc<16>(blob, Xp, r0, r1, out, ldc); return;
    default: break;
  }
  const uint32_t K = read_packed3_header(blob).K;
  for (uint32_t m0 = 0; m0 < M; m0 += 16) {
    const uint32_t mb = std::min(16u, M - m0);
    gemm_packed3_rows_avx512(blob, Xp + size_t(m0) * K, mb, r0, r1, out + size_t(m0) * ldc, ldc);
  }
}

template <uint32_t M_CONST>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void gemm_raw_rows_avx512_fixed(const uint16_t* W, uint32_t K, const uint16_t* X,
                                uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  for (uint32_t r = r0; r < r1; ++r) {
    const uint16_t* w = W + size_t(r) * K;
    __m512 acc0[M_CONST], acc1[M_CONST];
    for (uint32_t m = 0; m < M_CONST; ++m) {
      acc0[m] = _mm512_setzero_ps();
      acc1[m] = _mm512_setzero_ps();
    }
    for (uint32_t k = 0; k < K; k += 64) {
      const __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(w + k));
      const __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(w + k + 32));
      const uint16_t* xb = X + size_t(k / 64) * (size_t(M_CONST) * 64);
      for (uint32_t m = 0; m < M_CONST; ++m) {
        const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64));
        const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64 + 32));
        acc0[m] = _mm512_dpbf16_ps(acc0[m], a0, b0);
        acc1[m] = _mm512_dpbf16_ps(acc1[m], a1, b1);
      }
    }
    for (uint32_t m = 0; m < M_CONST; ++m)
      out[size_t(m) * ldc + r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[m], acc1[m]));
  }
}

template <uint32_t M_CONST>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void gemm_raw_rows_avx512_1acc(const uint16_t* W, uint32_t K, const uint16_t* X,
                               uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  static_assert(M_CONST > 8 && M_CONST <= 16);
  constexpr uint32_t M_HI = M_CONST - 8;
  for (uint32_t r = r0; r < r1; ++r) {
    const uint16_t* w = W + size_t(r) * K;
    __m512 acc_lo[8];
    __m512 acc_hi[M_HI];
    for (uint32_t m = 0; m < 8; ++m) acc_lo[m] = _mm512_setzero_ps();
    for (uint32_t m = 0; m < M_HI; ++m) acc_hi[m] = _mm512_setzero_ps();
    for (uint32_t k = 0; k < K; k += 64) {
      const uint16_t* xb = X + size_t(k / 64) * (size_t(M_CONST) * 64);
      const __m512bh b0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(w + k));
      for (uint32_t m = 0; m < 8; ++m) {
        const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64));
        acc_lo[m] = _mm512_dpbf16_ps(acc_lo[m], a0, b0);
      }
      for (uint32_t m = 0; m < M_HI; ++m) {
        const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m + 8) * 64));
        acc_hi[m] = _mm512_dpbf16_ps(acc_hi[m], a0, b0);
      }
      const __m512bh b1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(w + k + 32));
      for (uint32_t m = 0; m < 8; ++m) {
        const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64 + 32));
        acc_lo[m] = _mm512_dpbf16_ps(acc_lo[m], a1, b1);
      }
      for (uint32_t m = 0; m < M_HI; ++m) {
        const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m + 8) * 64 + 32));
        acc_hi[m] = _mm512_dpbf16_ps(acc_hi[m], a1, b1);
      }
    }
    for (uint32_t m = 0; m < 8; ++m) out[size_t(m) * ldc + r] = _mm512_reduce_add_ps(acc_lo[m]);
    for (uint32_t m = 0; m < M_HI; ++m) out[size_t(m + 8) * ldc + r] = _mm512_reduce_add_ps(acc_hi[m]);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512bf16")))
void gemm_raw_rows_avx512(const uint16_t* W, uint32_t K, const uint16_t* X, uint32_t M,
                          uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  switch (M) {
    case 1:  gemm_raw_rows_avx512_fixed<1>(W, K, X, r0, r1, out, ldc); return;
    case 2:  gemm_raw_rows_avx512_fixed<2>(W, K, X, r0, r1, out, ldc); return;
    case 3:  gemm_raw_rows_avx512_fixed<3>(W, K, X, r0, r1, out, ldc); return;
    case 4:  gemm_raw_rows_avx512_fixed<4>(W, K, X, r0, r1, out, ldc); return;
    case 5:  gemm_raw_rows_avx512_fixed<5>(W, K, X, r0, r1, out, ldc); return;
    case 6:  gemm_raw_rows_avx512_fixed<6>(W, K, X, r0, r1, out, ldc); return;
    case 7:  gemm_raw_rows_avx512_fixed<7>(W, K, X, r0, r1, out, ldc); return;
    case 8:  gemm_raw_rows_avx512_fixed<8>(W, K, X, r0, r1, out, ldc); return;
    case 9:  gemm_raw_rows_avx512_1acc<9>(W, K, X, r0, r1, out, ldc); return;
    case 10: gemm_raw_rows_avx512_1acc<10>(W, K, X, r0, r1, out, ldc); return;
    case 11: gemm_raw_rows_avx512_1acc<11>(W, K, X, r0, r1, out, ldc); return;
    case 12: gemm_raw_rows_avx512_1acc<12>(W, K, X, r0, r1, out, ldc); return;
    case 13: gemm_raw_rows_avx512_1acc<13>(W, K, X, r0, r1, out, ldc); return;
    case 14: gemm_raw_rows_avx512_1acc<14>(W, K, X, r0, r1, out, ldc); return;
    case 15: gemm_raw_rows_avx512_1acc<15>(W, K, X, r0, r1, out, ldc); return;
    case 16: gemm_raw_rows_avx512_1acc<16>(W, K, X, r0, r1, out, ldc); return;
    default: break;
  }
  for (uint32_t m0 = 0; m0 < M; m0 += 16) {
    const uint32_t mb = std::min(16u, M - m0);
    gemm_raw_rows_avx512(W, K, X + size_t(m0) * K, mb, r0, r1, out + size_t(m0) * ldc, ldc);
  }
}
#endif

void pack_rows_scalar(const uint16_t* src, uint32_t r0, uint32_t r1, uint32_t K,
                      const uint8_t inv[256], Block3Bit* blocks_all,
                      std::vector<std::vector<uint8_t>>& row_excs) {
  const size_t blocks = K / 64;
  for (uint32_t r = r0; r < r1; ++r) {
    auto& ex = row_excs[r];
    ex.reserve(K / 16);
    const uint16_t* row = src + size_t(r) * K;
    Block3Bit* dst_row = blocks_all + size_t(r) * blocks;
    for (size_t b = 0; b < blocks; ++b) {
      uint64_t m0 = 0, m1 = 0, m2 = 0;
      const uint16_t* p = row + b * 64;
      for (int j = 0; j < 64; ++j) {
        const uint16_t w = p[j];
        dst_row[b].sm[j] = uint8_t(((w >> 8) & 0x80) | (w & 0x7f));
        const uint8_t e = uint8_t((w >> 7) & 0xff);
        const uint8_t c = inv[e];
        if (c & 1) m0 |= (uint64_t(1) << j);
        if (c & 2) m1 |= (uint64_t(1) << j);
        if (c & 4) m2 |= (uint64_t(1) << j);
        if (c == 7) ex.push_back(e);
      }
      dst_row[b].b0 = m0;
      dst_row[b].b1 = m1;
      dst_row[b].b2 = m2;
    }
  }
}

void gemm_packed3_rows_scalar(const uint8_t* blob, const uint16_t* X, uint32_t M,
                              uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  const Bf16Packed3Header hdr = read_packed3_header(blob);
  const uint32_t K = hdr.K;
  const size_t blocks = K / 64;
  const auto* row_exc = reinterpret_cast<const uint32_t*>(blob + hdr.off_row_exc);
  const auto* blk_base = reinterpret_cast<const Block3Bit*>(blob + hdr.off_blocks);
  const uint8_t* exc_base = blob + hdr.off_exc;

  std::vector<float> acc(M);
  for (uint32_t r = r0; r < r1; ++r) {
    std::fill(acc.begin(), acc.end(), 0.0f);
    const uint8_t* ep = exc_base + row_exc[r];
    const Block3Bit* row_b = blk_base + size_t(r) * blocks;
    for (size_t b = 0; b < blocks; ++b) {
      const Block3Bit& blk = row_b[b];
      for (int j = 0; j < 64; ++j) {
        const uint8_t c = uint8_t(((blk.b0 >> j) & 1u) | (((blk.b1 >> j) & 1u) << 1) | (((blk.b2 >> j) & 1u) << 2));
        const uint8_t e = (c == 7) ? *ep++ : hdr.lut[c];
        const uint8_t sm = blk.sm[j];
        const uint16_t w = uint16_t(((uint16_t(sm) & 0x80u) << 8) | (uint16_t(e) << 7) | (sm & 0x7fu));
        const float wf = bf16_to_f32(w);
        const size_t k = b * 64 + size_t(j);
        for (uint32_t m = 0; m < M; ++m) acc[m] += bf16_to_f32(X[size_t(m) * K + k]) * wf;
      }
    }
    for (uint32_t m = 0; m < M; ++m) out[size_t(m) * ldc + r] = acc[m];
  }
}

void gemm_raw_rows_scalar(const uint16_t* W, uint32_t K, const uint16_t* X, uint32_t M,
                          uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  std::vector<float> acc(M);
  for (uint32_t r = r0; r < r1; ++r) {
    std::fill(acc.begin(), acc.end(), 0.0f);
    const uint16_t* w = W + size_t(r) * K;
    for (uint32_t k = 0; k < K; ++k) {
      const float wf = bf16_to_f32(w[k]);
      for (uint32_t m = 0; m < M; ++m) acc[m] += bf16_to_f32(X[size_t(m) * K + k]) * wf;
    }
    for (uint32_t m = 0; m < M; ++m) out[size_t(m) * ldc + r] = acc[m];
  }
}

}  // namespace

CpuPool::CpuPool(unsigned threads, bool spin) : spin_(spin) {
  nthreads_ = threads ? threads : std::max(1u, std::thread::hardware_concurrency());
  workers_.reserve(nthreads_ - 1);
  for (unsigned t = 1; t < nthreads_; ++t) {
    workers_.emplace_back([this, t] {
      uint64_t seen = 0;
      for (;;) {
        uint64_t cur = gen_.load(std::memory_order_acquire);
        if (cur == seen) {
          if (spin_) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::microseconds(250);
            for (int i = 0;; ++i) {
              if (stop_.load(std::memory_order_acquire)) return;
              cur = gen_.load(std::memory_order_acquire);
              if (cur != seen) break;
#if defined(__x86_64__)
              _mm_pause();
#endif
              if ((i & 255) == 255 && std::chrono::steady_clock::now() >= deadline) {
                std::unique_lock lock(mu_);
                sleeping_.fetch_add(1, std::memory_order_seq_cst);
                cv_.wait(lock, [&] {
                  return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != seen;
                });
                sleeping_.fetch_sub(1, std::memory_order_seq_cst);
                if (stop_.load(std::memory_order_acquire)) return;
                cur = gen_.load(std::memory_order_acquire);
                break;
              }
            }
          } else {
            std::unique_lock lock(mu_);
            sleeping_.fetch_add(1, std::memory_order_seq_cst);
            cv_.wait(lock, [&] {
              return stop_.load(std::memory_order_acquire) || gen_.load(std::memory_order_seq_cst) != seen;
            });
            sleeping_.fetch_sub(1, std::memory_order_seq_cst);
            if (stop_.load(std::memory_order_acquire)) return;
            cur = gen_.load(std::memory_order_acquire);
          }
        }
        if (stop_.load(std::memory_order_acquire)) return;
        seen = cur;
        (*task_)(t, nthreads_);
        done_.fetch_add(1, std::memory_order_release);
      }
    });
  }
}

CpuPool::~CpuPool() {
  stop_.store(true, std::memory_order_release);
  {
    std::lock_guard lock(mu_);
  }
  cv_.notify_all();
  for (auto& w : workers_) w.join();
}

void CpuPool::run(const std::function<void(unsigned, unsigned)>& fn) {
  if (nthreads_ == 1) {
    fn(0, 1);
    return;
  }
  done_.store(0, std::memory_order_relaxed);
  task_ = &fn;
  const uint64_t next_gen = gen_.load(std::memory_order_relaxed) + 1;
  gen_.store(next_gen, std::memory_order_seq_cst);
  if (!spin_ || sleeping_.load(std::memory_order_seq_cst) > 0) {
    std::lock_guard lock(mu_);
    cv_.notify_all();
  }
  fn(0, nthreads_);
  const unsigned need = nthreads_ - 1;
  while (done_.load(std::memory_order_acquire) < need) {
    if (spin_) {
#if defined(__x86_64__)
      _mm_pause();
#endif
    } else {
      std::this_thread::yield();
    }
  }
}

bool cpu_has_avx512_bf16() {
#if defined(__x86_64__)
  static const bool yes = __builtin_cpu_supports("avx512f") && __builtin_cpu_supports("avx512bw") &&
                          __builtin_cpu_supports("avx512vl") && __builtin_cpu_supports("avx512vbmi") &&
                          __builtin_cpu_supports("avx512vbmi2") && __builtin_cpu_supports("avx512bf16") &&
                          __builtin_cpu_supports("bmi2");
  return yes;
#else
  return false;
#endif
}

size_t pack_bf16_3bit(CpuPool& pool, const uint16_t* src, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
  if (!N || !K || K % 64 != 0)
    throw std::invalid_argument("pack_bf16_3bit: requires N > 0 and K a positive multiple of 64");
  const size_t nweights = size_t(N) * K;
  const size_t blocks = K / 64;

  uint64_t hist[256] = {};
  const size_t step = nweights > 65536 ? 16 : 1;
  for (size_t i = 0; i < nweights; i += step) ++hist[(src[i] >> 7) & 0xffu];
  std::array<int, 256> order;
  for (int i = 0; i < 256; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });

  uint8_t lut[8] = {};
  uint8_t inv[256];
  std::memset(inv, 7, sizeof inv);
  for (int i = 0; i < 7; ++i) {
    lut[i] = uint8_t(order[i]);
    inv[order[i]] = uint8_t(i);
  }

  const uint64_t off_row_exc = sizeof(Bf16Packed3Header);
  const uint64_t off_blocks = align64(off_row_exc + size_t(N + 1) * sizeof(uint32_t));
  const uint64_t off_exc = align64(off_blocks + size_t(N) * blocks * sizeof(Block3Bit));

  out.resize(off_exc);
  std::vector<std::vector<uint8_t>> row_excs(N);
  const bool use_avx512 = cpu_has_avx512_bf16();
  auto* blocks_all = reinterpret_cast<Block3Bit*>(out.data() + off_blocks);

  pool.run([&](unsigned tid, unsigned nth) {
    const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
    const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
#if defined(__x86_64__)
    if (use_avx512) {
      pack_rows_avx512(src, r0, r1, K, lut, blocks_all, row_excs);
      return;
    }
#endif
    (void)use_avx512;
    pack_rows_scalar(src, r0, r1, K, inv, blocks_all, row_excs);
  });

  uint64_t exc_total = 0;
  for (uint32_t r = 0; r < N; ++r) exc_total += row_excs[r].size();
  const uint64_t total_bytes = align64(off_exc + exc_total + 64);
  out.resize(total_bytes);

  Bf16Packed3Header hdr{};
  std::memcpy(hdr.lut, lut, 8);
  hdr.N = N;
  hdr.K = K;
  hdr.exc_count = uint32_t(exc_total);
  hdr.off_row_exc = off_row_exc;
  hdr.off_blocks = off_blocks;
  hdr.off_exc = off_exc;
  hdr.total_bytes = total_bytes;
  std::memcpy(out.data(), &hdr, sizeof(hdr));

  auto* row_exc_off = reinterpret_cast<uint32_t*>(out.data() + off_row_exc);
  uint32_t cur = 0;
  for (uint32_t r = 0; r < N; ++r) {
    row_exc_off[r] = cur;
    cur += uint32_t(row_excs[r].size());
  }
  row_exc_off[N] = cur;

  uint8_t* exc_dst = out.data() + off_exc;
  pool.run([&](unsigned tid, unsigned nth) {
    const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
    const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
    for (uint32_t r = r0; r < r1; ++r)
      if (!row_excs[r].empty())
        std::memcpy(exc_dst + row_exc_off[r], row_excs[r].data(), row_excs[r].size());
  });
  std::memset(exc_dst + exc_total, 0, total_bytes - (off_exc + exc_total));
  return total_bytes;
}

void unpack_bf16_3bit_cpu(const uint8_t* blob, uint16_t* dst) {
  const Bf16Packed3Header hdr = read_packed3_header(blob);
  const uint32_t N = hdr.N, K = hdr.K;
  const size_t blocks = K / 64;
  const auto* row_exc = reinterpret_cast<const uint32_t*>(blob + hdr.off_row_exc);
  const auto* blk_base = reinterpret_cast<const Block3Bit*>(blob + hdr.off_blocks);
  const uint8_t* exc_base = blob + hdr.off_exc;

  for (uint32_t r = 0; r < N; ++r) {
    const uint8_t* ep = exc_base + row_exc[r];
    const Block3Bit* row_b = blk_base + size_t(r) * blocks;
    uint16_t* out = dst + size_t(r) * K;
    for (size_t b = 0; b < blocks; ++b) {
      const Block3Bit& blk = row_b[b];
      for (int j = 0; j < 64; ++j) {
        const uint8_t c = uint8_t(((blk.b0 >> j) & 1u) | (((blk.b1 >> j) & 1u) << 1) | (((blk.b2 >> j) & 1u) << 2));
        const uint8_t e = (c == 7) ? *ep++ : hdr.lut[c];
        const uint8_t sm = blk.sm[j];
        out[b * 64 + size_t(j)] = uint16_t(((uint16_t(sm) & 0x80u) << 8) | (uint16_t(e) << 7) | (sm & 0x7fu));
      }
    }
  }
}

void gemm_packed3_cpu(CpuPool& pool, const uint8_t* blob, const uint16_t* X, uint32_t M,
                      float* out, uint32_t ldc) {
  const Packed3Slice s{blob, 0};
  gemm_packed3_batch_cpu(pool, &s, 1, X, M, out, ldc);
}

void gemm_packed3_batch_cpu(CpuPool& pool, const Packed3Slice* slices, size_t count,
                            const uint16_t* X, uint32_t M, float* out, uint32_t ldc) {
  if (count == 0) return;
  const uint32_t K = read_packed3_header(slices[0].blob).K;
  const bool use_avx512 = cpu_has_avx512_bf16();
  thread_local std::vector<uint16_t> Xp;
  for (uint32_t m0 = 0; m0 < M; m0 += 16) {
    const uint32_t mb = std::min(16u, M - m0);
    const uint16_t* x_slice = X + size_t(m0) * K;
    float* out_slice = out + size_t(m0) * ldc;
    if (use_avx512) permute_x_for_avx512(x_slice, mb, K, Xp);
    const uint16_t* xp_ptr = Xp.data();

    pool.run([&](unsigned tid, unsigned nth) {
      for (size_t s = 0; s < count; ++s) {
        const uint32_t N = read_packed3_header(slices[s].blob).N;
        const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
        const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
        float* dst = out_slice + slices[s].col_off;
#if defined(__x86_64__)
        if (use_avx512) {
          gemm_packed3_rows_avx512(slices[s].blob, xp_ptr, mb, r0, r1, dst, ldc);
          continue;
        }
#endif
        (void)xp_ptr;
        gemm_packed3_rows_scalar(slices[s].blob, x_slice, mb, r0, r1, dst, ldc);
      }
    });
  }
}

void gemm_raw_bf16_cpu(CpuPool& pool, const uint16_t* W, uint32_t N, uint32_t K,
                       const uint16_t* X, uint32_t M, float* out, uint32_t ldc) {
  const bool use_avx512 = cpu_has_avx512_bf16();
  thread_local std::vector<uint16_t> Xr;
  for (uint32_t m0 = 0; m0 < M; m0 += 16) {
    const uint32_t mb = std::min(16u, M - m0);
    const uint16_t* x_slice = X + size_t(m0) * K;
    float* out_slice = out + size_t(m0) * ldc;
    const uint16_t* xr_ptr = x_slice;
    if (use_avx512 && mb > 1) {
      interleave_x_raw(x_slice, mb, K, Xr);
      xr_ptr = Xr.data();
    }
    pool.run([&](unsigned tid, unsigned nth) {
      const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
      const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
#if defined(__x86_64__)
      if (use_avx512) {
        gemm_raw_rows_avx512(W, K, xr_ptr, mb, r0, r1, out_slice, ldc);
        return;
      }
#endif
      (void)xr_ptr;
      gemm_raw_rows_scalar(W, K, x_slice, mb, r0, r1, out_slice, ldc);
    });
  }
}

namespace {

// Bitstream helper for variable-width 3-PDEP bitplanes (b2, b3, b4).
struct PdepBitWriter {
  std::vector<uint8_t> buf;
  uint64_t cur = 0;
  uint32_t nbits = 0;
  void put(uint64_t val, uint32_t cnt) {
    if (!cnt) return;
    while (cnt) {
      const uint32_t room = 64u - nbits;
      const uint32_t take = std::min(cnt, room);
      const uint64_t mask = (take == 64u) ? ~uint64_t(0) : ((uint64_t(1) << take) - 1u);
      cur |= (val & mask) << nbits;
      nbits += take;
      val = (take == 64u) ? 0 : (val >> take);
      cnt -= take;
      if (nbits == 64u) {
        const size_t o = buf.size();
        buf.resize(o + 8);
        std::memcpy(buf.data() + o, &cur, 8);
        cur = 0;
        nbits = 0;
      }
    }
  }
  void flush() {
    while (nbits > 0) {
      buf.push_back(uint8_t(cur & 0xFFu));
      cur >>= 8;
      nbits = nbits >= 8u ? nbits - 8u : 0u;
    }
  }
};

inline uint64_t pext64_scalar(uint64_t src, uint64_t mask) {
  uint64_t out = 0, bit = 1;
  while (mask) {
    const uint64_t lsb = mask & (~mask + 1u);
    if (src & lsb) out |= bit;
    bit <<= 1;
    mask ^= lsb;
  }
  return out;
}

inline uint64_t pdep64_scalar(uint64_t src, uint64_t mask) {
  uint64_t out = 0;
  while (mask) {
    const uint64_t lsb = mask & (~mask + 1u);
    if (src & 1u) out |= lsb;
    src >>= 1;
    mask ^= lsb;
  }
  return out;
}

inline uint64_t pull_bits_scalar(const uint8_t* bs, uint32_t& bp, uint64_t mask) {
  const uint8_t* p = bs + (bp >> 3);
  uint64_t lo, hi;
  std::memcpy(&lo, p, 8);
  std::memcpy(&hi, p + 8, 8);
  const uint32_t sh = bp & 7u;
  const uint64_t raw = sh ? ((lo >> sh) | (hi << (64u - sh))) : lo;
  bp += uint32_t(__builtin_popcountll(mask));
  return pdep64_scalar(raw, mask);
}

#if defined(__x86_64__)
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,bmi2")))
void pack_pdep_rows_avx512(const uint16_t* src, uint32_t r0, uint32_t r1, uint32_t K, const uint8_t top[9],
                           Block2Bit* blk_vec, std::vector<PdepBitWriter>& row_bits,
                           std::vector<std::vector<uint8_t>>& row_excs) {
  const size_t blocks = K / 64;
  __m512i v_e[9];
  for (int i = 0; i < 9; ++i) v_e[i] = _mm512_set1_epi8(char(top[i]));
  uint8_t p_lo[64], p_hi[64];
  for (int i = 0; i < 64; ++i) {
    p_lo[i] = uint8_t(2 * i);
    p_hi[i] = uint8_t(2 * i + 1);
  }
  const __m512i v_plo = _mm512_loadu_si512(p_lo);
  const __m512i v_phi = _mm512_loadu_si512(p_hi);
  const __m512i v_7f = _mm512_set1_epi8(0x7f);
  const __m512i v_80 = _mm512_set1_epi8(char(0x80));
  const __m512i v_01 = _mm512_set1_epi8(1);

  for (uint32_t r = r0; r < r1; ++r) {
    auto& bw = row_bits[r];
    bw.buf.reserve(blocks * 6);
    auto& ex = row_excs[r];
    ex.reserve(K / 64);
    const uint16_t* row = src + size_t(r) * K;
    Block2Bit* dst_row = blk_vec + size_t(r) * blocks;
    for (size_t b = 0; b < blocks; ++b) {
      const __m512i w0 = _mm512_loadu_si512(row + b * 64);
      const __m512i w1 = _mm512_loadu_si512(row + b * 64 + 32);
      const __m512i lo = _mm512_permutex2var_epi8(w0, v_plo, w1);
      const __m512i hi = _mm512_permutex2var_epi8(w0, v_phi, w1);
      const __m512i sm = _mm512_or_si512(_mm512_and_si512(hi, v_80), _mm512_and_si512(lo, v_7f));
      _mm512_storeu_si512(dst_row[b].sm, sm);
      const __m512i exp = _mm512_or_si512(_mm512_slli_epi16(_mm512_and_si512(hi, v_7f), 1),
                                          _mm512_and_si512(_mm512_srli_epi16(lo, 7), v_01));
      uint64_t k[9];
      for (int i = 0; i < 9; ++i) k[i] = uint64_t(_mm512_cmpeq_epi8_mask(exp, v_e[i]));
      const uint64_t esc = ~(k[0] | k[1] | k[2] | k[3] | k[4] | k[5] | k[6] | k[7] | k[8]);
      const uint64_t b0 = k[1] | k[4] | k[5] | k[6] | k[7] | k[8] | esc;
      const uint64_t b1 = k[2] | k[3] | k[4] | k[5] | k[6] | k[7] | k[8] | esc;
      dst_row[b].b0 = b0;
      dst_row[b].b1 = b1;
      const uint64_t need2 = b1;
      const uint64_t b2_full = k[3] | k[6] | k[7] | k[8] | esc;
      bw.put(_pext_u64(b2_full, need2), uint32_t(__builtin_popcountll(need2)));
      const uint64_t need3 = b1 & b0;
      const uint64_t b3_full = k[5] | k[7] | esc;
      bw.put(_pext_u64(b3_full, need3), uint32_t(__builtin_popcountll(need3)));
      const uint64_t need4 = need3 & b2_full;
      const uint64_t b4_full = k[8] | esc;
      bw.put(_pext_u64(b4_full, need4), uint32_t(__builtin_popcountll(need4)));
      if (esc) {
        const size_t o = ex.size();
        ex.resize(o + size_t(__builtin_popcountll(esc)));
        _mm512_mask_compressstoreu_epi8(ex.data() + o, esc, exp);
      }
    }
    bw.flush();
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16,bmi2")))
inline uint64_t pull_bits_bmi2(const uint8_t* bs, uint32_t& bp, uint64_t mask) {
  const uint8_t* p = bs + (bp >> 3);
  uint64_t lo, hi;
  std::memcpy(&lo, p, 8);
  std::memcpy(&hi, p + 8, 8);
  const uint32_t sh = bp & 7u;
  const uint64_t raw = sh ? ((lo >> sh) | (hi << (64u - sh))) : lo;
  bp += uint32_t(__builtin_popcountll(mask));
  return _pdep_u64(raw, mask);
}

template <uint32_t M_CONST>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16,bmi2")))
void gemm_pdep_rows_avx512_fixed(const uint8_t* blob, const uint16_t* Xp, uint32_t r0, uint32_t r1,
                                 float* out, uint32_t ldc) {
  Bf16PackedPdepHeader hdr;
  std::memcpy(&hdr, blob, sizeof(hdr));
  const size_t blocks = hdr.K / 64;
  const auto* meta = reinterpret_cast<const RowMetaPdep*>(blob + sizeof(Bf16PackedPdepHeader));
  const auto* blk_base = reinterpret_cast<const Block2Bit*>(blob + hdr.off_blocks);
  const uint8_t* bits_base = blob + hdr.off_bits;
  const uint8_t* exc_base = blob + hdr.off_exc;

  const __m512i v_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr.lut16)));
  const __m512i v_01 = _mm512_set1_epi8(1);
  const __m512i v_02 = _mm512_set1_epi8(2);
  const __m512i v_04 = _mm512_set1_epi8(4);
  const __m512i v_08 = _mm512_set1_epi8(8);
  const __m512i v_7f = _mm512_set1_epi8(0x7f);

  for (uint32_t r = r0; r < r1; ++r) {
    const uint8_t* bs = bits_base + meta[r].bit_off;
    uint32_t bp = 0;
    const uint8_t* ep = exc_base + meta[r].exc_off;
    const Block2Bit* row_b = blk_base + size_t(r) * blocks;
    __m512 acc0[M_CONST], acc1[M_CONST];
    for (uint32_t m = 0; m < M_CONST; ++m) {
      acc0[m] = _mm512_setzero_ps();
      acc1[m] = _mm512_setzero_ps();
    }
    for (size_t b = 0; b < blocks; ++b) {
      const Block2Bit& blk = row_b[b];
      const uint64_t m0 = blk.b0;
      const uint64_t m1 = blk.b1;
      const uint64_t need3 = m1 & m0;
      const uint64_t m2 = pull_bits_bmi2(bs, bp, m1);
      const uint64_t m3 = pull_bits_bmi2(bs, bp, need3);
      const uint64_t need4 = need3 & m2;
      const uint64_t m4 = pull_bits_bmi2(bs, bp, need4);

      __m512i idx = _mm512_maskz_mov_epi8(m0, v_01);
      idx = _mm512_mask_add_epi8(idx, m1, idx, v_02);
      idx = _mm512_mask_add_epi8(idx, m2, idx, v_04);
      idx = _mm512_mask_add_epi8(idx, m3, idx, v_08);
      idx = _mm512_mask_sub_epi8(idx, m4, idx, v_02);
      __m512i exp = _mm512_shuffle_epi8(v_lut, idx);
      const __mmask64 esc = need4 & m3 & m4;
      if (esc) {
        exp = _mm512_mask_expandloadu_epi8(exp, esc, ep);
        ep += __builtin_popcountll(esc);
      }
      const __m512i sm = _mm512_loadu_si512(blk.sm);
      const __m512i lo = _mm512_ternarylogic_epi32(sm, _mm512_slli_epi16(exp, 7), v_7f, 0xE4);
      const __m512i hi = _mm512_ternarylogic_epi32(_mm512_srli_epi16(exp, 1), sm, v_7f, 0xE4);
      const __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi8(lo, hi));
      const __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi8(lo, hi));
      const uint16_t* xb = Xp + b * (size_t(M_CONST) * 64);
      for (uint32_t m = 0; m < M_CONST; ++m) {
        const __m512bh a0 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64));
        const __m512bh a1 = reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64 + 32));
        acc0[m] = _mm512_dpbf16_ps(acc0[m], a0, w0);
        acc1[m] = _mm512_dpbf16_ps(acc1[m], a1, w1);
      }
    }
    for (uint32_t m = 0; m < M_CONST; ++m)
      out[size_t(m) * ldc + r] = _mm512_reduce_add_ps(_mm512_add_ps(acc0[m], acc1[m]));
  }
}

template <uint32_t M_CONST>
__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16,bmi2")))
void gemm_pdep_rows_avx512_1acc(const uint8_t* blob, const uint16_t* Xp, uint32_t r0, uint32_t r1,
                                float* out, uint32_t ldc) {
  static_assert(M_CONST > 8 && M_CONST <= 16);
  constexpr uint32_t M_HI = M_CONST - 8;
  Bf16PackedPdepHeader hdr;
  std::memcpy(&hdr, blob, sizeof(hdr));
  const size_t blocks = hdr.K / 64;
  const auto* meta = reinterpret_cast<const RowMetaPdep*>(blob + sizeof(Bf16PackedPdepHeader));
  const auto* blk_base = reinterpret_cast<const Block2Bit*>(blob + hdr.off_blocks);
  const uint8_t* bits_base = blob + hdr.off_bits;
  const uint8_t* exc_base = blob + hdr.off_exc;

  const __m512i v_lut = _mm512_broadcast_i32x4(_mm_loadu_si128(reinterpret_cast<const __m128i*>(hdr.lut16)));
  const __m512i v_01 = _mm512_set1_epi8(1);
  const __m512i v_7f = _mm512_set1_epi8(0x7f);

  for (uint32_t r = r0; r < r1; ++r) {
    const uint8_t* bs = bits_base + meta[r].bit_off;
    uint32_t bp = 0;
    const uint8_t* ep = exc_base + meta[r].exc_off;
    const Block2Bit* row_b = blk_base + size_t(r) * blocks;
    __m512 acc_lo[8];
    __m512 acc_hi[M_HI];
    for (uint32_t m = 0; m < 8; ++m) acc_lo[m] = _mm512_setzero_ps();
    for (uint32_t m = 0; m < M_HI; ++m) acc_hi[m] = _mm512_setzero_ps();
    for (size_t b = 0; b < blocks; ++b) {
      const Block2Bit& blk = row_b[b];
      const uint64_t m0 = blk.b0;
      const uint64_t m1 = blk.b1;
      const uint64_t need3 = m1 & m0;
      const uint64_t m2 = pull_bits_bmi2(bs, bp, m1);
      const uint64_t m3 = pull_bits_bmi2(bs, bp, need3);
      const uint64_t need4 = need3 & m2;
      const uint64_t m4 = pull_bits_bmi2(bs, bp, need4);

      __m512i idx = _mm512_maskz_mov_epi8(m3, v_01);
      idx = _mm512_add_epi8(idx, idx);
      idx = _mm512_mask_add_epi8(idx, m2, idx, v_01);
      idx = _mm512_add_epi8(idx, idx);
      idx = _mm512_mask_add_epi8(idx, m1 & ~m4, idx, v_01);
      idx = _mm512_add_epi8(idx, idx);
      idx = _mm512_mask_add_epi8(idx, m0, idx, v_01);
      __m512i exp = _mm512_shuffle_epi8(v_lut, idx);
      const __mmask64 esc = need4 & m3 & m4;
      if (esc) {
        exp = _mm512_mask_expandloadu_epi8(exp, esc, ep);
        ep += __builtin_popcountll(esc);
      }
      const __m512i sm = _mm512_loadu_si512(blk.sm);
      const __m512i lo = _mm512_ternarylogic_epi32(sm, _mm512_slli_epi16(exp, 7), v_7f, 0xE4);
      const __m512i hi = _mm512_ternarylogic_epi32(_mm512_srli_epi16(exp, 1), sm, v_7f, 0xE4);
      const uint16_t* xb = Xp + b * (size_t(M_CONST) * 64);
      {
        const __m512bh w0 = reinterpret_cast<__m512bh>(_mm512_unpacklo_epi8(lo, hi));
        for (uint32_t m = 0; m < 8; ++m)
          acc_lo[m] = _mm512_dpbf16_ps(acc_lo[m], reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64)), w0);
        for (uint32_t m = 0; m < M_HI; ++m)
          acc_hi[m] = _mm512_dpbf16_ps(acc_hi[m], reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m + 8) * 64)), w0);
      }
      {
        const __m512bh w1 = reinterpret_cast<__m512bh>(_mm512_unpackhi_epi8(lo, hi));
        for (uint32_t m = 0; m < 8; ++m)
          acc_lo[m] = _mm512_dpbf16_ps(acc_lo[m], reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m) * 64 + 32)), w1);
        for (uint32_t m = 0; m < M_HI; ++m)
          acc_hi[m] = _mm512_dpbf16_ps(acc_hi[m], reinterpret_cast<__m512bh>(_mm512_loadu_si512(xb + size_t(m + 8) * 64 + 32)), w1);
      }
    }
    for (uint32_t m = 0; m < 8; ++m) out[size_t(m) * ldc + r] = _mm512_reduce_add_ps(acc_lo[m]);
    for (uint32_t m = 0; m < M_HI; ++m) out[size_t(m + 8) * ldc + r] = _mm512_reduce_add_ps(acc_hi[m]);
  }
}

__attribute__((target("avx512f,avx512bw,avx512vl,avx512vbmi,avx512vbmi2,avx512bf16,bmi2")))
void gemm_pdep_rows_avx512(const uint8_t* blob, const uint16_t* Xp, uint32_t M,
                           uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  switch (M) {
    case 1:  gemm_pdep_rows_avx512_fixed<1>(blob, Xp, r0, r1, out, ldc); return;
    case 2:  gemm_pdep_rows_avx512_fixed<2>(blob, Xp, r0, r1, out, ldc); return;
    case 3:  gemm_pdep_rows_avx512_fixed<3>(blob, Xp, r0, r1, out, ldc); return;
    case 4:  gemm_pdep_rows_avx512_fixed<4>(blob, Xp, r0, r1, out, ldc); return;
    case 5:  gemm_pdep_rows_avx512_fixed<5>(blob, Xp, r0, r1, out, ldc); return;
    case 6:  gemm_pdep_rows_avx512_fixed<6>(blob, Xp, r0, r1, out, ldc); return;
    case 7:  gemm_pdep_rows_avx512_fixed<7>(blob, Xp, r0, r1, out, ldc); return;
    case 8:  gemm_pdep_rows_avx512_fixed<8>(blob, Xp, r0, r1, out, ldc); return;
    case 9:  gemm_pdep_rows_avx512_1acc<9>(blob, Xp, r0, r1, out, ldc); return;
    case 10: gemm_pdep_rows_avx512_1acc<10>(blob, Xp, r0, r1, out, ldc); return;
    case 11: gemm_pdep_rows_avx512_1acc<11>(blob, Xp, r0, r1, out, ldc); return;
    case 12: gemm_pdep_rows_avx512_1acc<12>(blob, Xp, r0, r1, out, ldc); return;
    case 13: gemm_pdep_rows_avx512_1acc<13>(blob, Xp, r0, r1, out, ldc); return;
    case 14: gemm_pdep_rows_avx512_1acc<14>(blob, Xp, r0, r1, out, ldc); return;
    case 15: gemm_pdep_rows_avx512_1acc<15>(blob, Xp, r0, r1, out, ldc); return;
    case 16: gemm_pdep_rows_avx512_1acc<16>(blob, Xp, r0, r1, out, ldc); return;
    default: break;
  }
}
#endif

void pack_pdep_rows_scalar(const uint16_t* src, uint32_t r0, uint32_t r1, uint32_t K, const uint8_t inv[256],
                           Block2Bit* blk_vec, std::vector<PdepBitWriter>& row_bits,
                           std::vector<std::vector<uint8_t>>& row_excs) {
  const size_t blocks = K / 64;
  for (uint32_t r = r0; r < r1; ++r) {
    auto& bw = row_bits[r];
    bw.buf.reserve(blocks * 6);
    auto& ex = row_excs[r];
    ex.reserve(K / 64);
    const uint16_t* row = src + size_t(r) * K;
    Block2Bit* dst_row = blk_vec + size_t(r) * blocks;
    for (size_t b = 0; b < blocks; ++b) {
      uint64_t b0 = 0, b1 = 0, b2 = 0, b3 = 0, b4 = 0;
      const uint16_t* p = row + b * 64;
      for (int j = 0; j < 64; ++j) {
        const uint16_t w = p[j];
        dst_row[b].sm[j] = uint8_t(((w >> 8) & 0x80) | (w & 0x7f));
        const uint8_t e = uint8_t((w >> 7) & 0xff);
        const uint8_t sym = inv[e];
        const uint64_t bit = uint64_t(1) << j;
        if (sym == 1 || sym >= 4) b0 |= bit;
        if (sym >= 2) b1 |= bit;
        if (sym == 3 || sym >= 6) b2 |= bit;
        if (sym == 5 || sym == 7 || sym == 9) b3 |= bit;
        if (sym == 8 || sym == 9) b4 |= bit;
        if (sym == 9) ex.push_back(e);
      }
      dst_row[b].b0 = b0;
      dst_row[b].b1 = b1;
      const uint64_t need2 = b1;
      bw.put(pext64_scalar(b2, need2), uint32_t(__builtin_popcountll(need2)));
      const uint64_t need3 = b1 & b0;
      bw.put(pext64_scalar(b3, need3), uint32_t(__builtin_popcountll(need3)));
      const uint64_t need4 = need3 & b2;
      bw.put(pext64_scalar(b4, need4), uint32_t(__builtin_popcountll(need4)));
    }
    bw.flush();
  }
}

void gemm_pdep_rows_scalar(const uint8_t* blob, const uint16_t* X, uint32_t M,
                           uint32_t r0, uint32_t r1, float* out, uint32_t ldc) {
  Bf16PackedPdepHeader hdr;
  std::memcpy(&hdr, blob, sizeof(hdr));
  const uint32_t K = hdr.K;
  const size_t blocks = K / 64;
  const auto* meta = reinterpret_cast<const RowMetaPdep*>(blob + sizeof(Bf16PackedPdepHeader));
  const auto* blk_base = reinterpret_cast<const Block2Bit*>(blob + hdr.off_blocks);
  const uint8_t* bits_base = blob + hdr.off_bits;
  const uint8_t* exc_base = blob + hdr.off_exc;

  std::vector<float> acc(M);
  for (uint32_t r = r0; r < r1; ++r) {
    std::fill(acc.begin(), acc.end(), 0.0f);
    const uint8_t* bs = bits_base + meta[r].bit_off;
    uint32_t bp = 0;
    const uint8_t* ep = exc_base + meta[r].exc_off;
    const Block2Bit* row_b = blk_base + size_t(r) * blocks;
    for (size_t b = 0; b < blocks; ++b) {
      const Block2Bit& blk = row_b[b];
      const uint64_t m0 = blk.b0, m1 = blk.b1;
      const uint64_t m2 = pull_bits_scalar(bs, bp, m1);
      const uint64_t need3 = m1 & m0;
      const uint64_t m3 = pull_bits_scalar(bs, bp, need3);
      const uint64_t need4 = need3 & m2;
      const uint64_t m4 = pull_bits_scalar(bs, bp, need4);
      const uint64_t esc = need4 & m3 & m4;
      for (int j = 0; j < 64; ++j) {
        const uint8_t idx = uint8_t(((m0 >> j) & 1u) | ((((m1 & ~m4) >> j) & 1u) << 1) |
                                    (((m2 >> j) & 1u) << 2) | (((m3 >> j) & 1u) << 3));
        const uint8_t e = ((esc >> j) & 1u) ? *ep++ : hdr.lut16[idx];
        const uint8_t sm = blk.sm[j];
        const uint16_t w = uint16_t(((uint16_t(sm) & 0x80u) << 8) | (uint16_t(e) << 7) | (sm & 0x7fu));
        const float wf = bf16_to_f32(w);
        const size_t k = b * 64 + size_t(j);
        for (uint32_t m = 0; m < M; ++m) acc[m] += bf16_to_f32(X[size_t(m) * K + k]) * wf;
      }
    }
    for (uint32_t m = 0; m < M; ++m) out[size_t(m) * ldc + r] = acc[m];
  }
}

}  // namespace

size_t pack_bf16_pdep(CpuPool& pool, const uint16_t* src, uint32_t N, uint32_t K, std::vector<uint8_t>& out) {
  if (!N || !K || K % 64 != 0)
    throw std::invalid_argument("pack_bf16_pdep: requires N > 0 and K a positive multiple of 64");
  const size_t nweights = size_t(N) * K;
  const size_t blocks = K / 64;

  uint64_t hist[256] = {};
  const size_t step = nweights > 65536 ? 16 : 1;
  for (size_t i = 0; i < nweights; i += step) ++hist[(src[i] >> 7) & 0xffu];
  std::array<int, 256> order;
  for (int i = 0; i < 256; ++i) order[i] = i;
  std::sort(order.begin(), order.end(), [&](int a, int b) { return hist[a] > hist[b]; });

  uint8_t top[9];
  uint8_t inv[256];
  std::memset(inv, 9, sizeof inv);
  for (int i = 0; i < 9; ++i) {
    top[i] = uint8_t(order[i]);
    inv[order[i]] = uint8_t(i);
  }
  uint8_t lut16[16] = {};
  lut16[0] = top[0];
  lut16[1] = top[1];
  lut16[2] = top[2];
  lut16[6] = top[3];
  lut16[3] = top[4];
  lut16[11] = top[5];
  lut16[7] = top[6];
  lut16[15] = top[7];
  lut16[5] = top[8];

  const uint64_t off_blocks = align64(sizeof(Bf16PackedPdepHeader) + size_t(N + 1) * sizeof(RowMetaPdep));
  std::vector<Block2Bit> blk_vec(size_t(N) * blocks);
  std::vector<PdepBitWriter> row_bits(N);
  std::vector<std::vector<uint8_t>> row_excs(N);
  const bool use_avx512 = cpu_has_avx512_bf16();

  pool.run([&](unsigned tid, unsigned nth) {
    const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
    const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
#if defined(__x86_64__)
    if (use_avx512) {
      pack_pdep_rows_avx512(src, r0, r1, K, top, blk_vec.data(), row_bits, row_excs);
      return;
    }
#endif
    (void)use_avx512;
    pack_pdep_rows_scalar(src, r0, r1, K, inv, blk_vec.data(), row_bits, row_excs);
  });

  uint64_t bits_bytes = 0, exc_total = 0;
  std::vector<RowMetaPdep> meta(N + 1);
  for (uint32_t r = 0; r < N; ++r) {
    meta[r] = {uint32_t(bits_bytes), uint32_t(exc_total)};
    // 4-byte align each row's bitstream so GPU kernels can issue coalesced uint loads.
    bits_bytes += (row_bits[r].buf.size() + 3u) & ~size_t(3u);
    exc_total += row_excs[r].size();
  }
  meta[N] = {uint32_t(bits_bytes), uint32_t(exc_total)};

  const uint64_t off_bits = align64(off_blocks + blk_vec.size() * sizeof(Block2Bit));
  const uint64_t off_exc = align64(off_bits + bits_bytes + 32);
  const uint64_t total_bytes = align64(off_exc + exc_total + 64);
  out.resize(total_bytes);

  Bf16PackedPdepHeader hdr{};
  std::memcpy(hdr.lut16, lut16, 16);
  hdr.N = N;
  hdr.K = K;
  hdr.exc_count = uint32_t(exc_total);
  hdr.magic = 0x50444550u;
  hdr.off_blocks = off_blocks;
  hdr.off_bits = off_bits;
  hdr.off_exc = off_exc;
  hdr.total_bytes = total_bytes;
  std::memcpy(out.data(), &hdr, sizeof(hdr));

  std::memcpy(out.data() + sizeof(Bf16PackedPdepHeader), meta.data(), meta.size() * sizeof(RowMetaPdep));
  std::memcpy(out.data() + off_blocks, blk_vec.data(), blk_vec.size() * sizeof(Block2Bit));
  uint8_t* bits_dst = out.data() + off_bits;
  uint8_t* exc_dst = out.data() + off_exc;
  pool.run([&](unsigned tid, unsigned nth) {
    const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
    const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
    for (uint32_t r = r0; r < r1; ++r) {
      if (!row_bits[r].buf.empty()) {
        const size_t sz = row_bits[r].buf.size();
        const size_t padded = (sz + 3u) & ~size_t(3u);
        std::memcpy(bits_dst + meta[r].bit_off, row_bits[r].buf.data(), sz);
        if (padded > sz) std::memset(bits_dst + meta[r].bit_off + sz, 0, padded - sz);
      }
      if (!row_excs[r].empty())
        std::memcpy(exc_dst + meta[r].exc_off, row_excs[r].data(), row_excs[r].size());
    }
  });
  std::memset(bits_dst + bits_bytes, 0, off_exc - (off_bits + bits_bytes));
  std::memset(exc_dst + exc_total, 0, total_bytes - (off_exc + exc_total));
  return total_bytes;
}

void unpack_bf16_pdep_cpu(const uint8_t* blob, uint16_t* dst) {
  Bf16PackedPdepHeader hdr;
  std::memcpy(&hdr, blob, sizeof(hdr));
  const uint32_t N = hdr.N, K = hdr.K;
  const size_t blocks = K / 64;
  const auto* meta = reinterpret_cast<const RowMetaPdep*>(blob + sizeof(Bf16PackedPdepHeader));
  const auto* blk_base = reinterpret_cast<const Block2Bit*>(blob + hdr.off_blocks);
  const uint8_t* bits_base = blob + hdr.off_bits;
  const uint8_t* exc_base = blob + hdr.off_exc;

  for (uint32_t r = 0; r < N; ++r) {
    const uint8_t* bs = bits_base + meta[r].bit_off;
    uint32_t bp = 0;
    const uint8_t* ep = exc_base + meta[r].exc_off;
    const Block2Bit* row_b = blk_base + size_t(r) * blocks;
    uint16_t* out = dst + size_t(r) * K;
    for (size_t b = 0; b < blocks; ++b) {
      const Block2Bit& blk = row_b[b];
      const uint64_t m0 = blk.b0, m1 = blk.b1;
      const uint64_t m2 = pull_bits_scalar(bs, bp, m1);
      const uint64_t need3 = m1 & m0;
      const uint64_t m3 = pull_bits_scalar(bs, bp, need3);
      const uint64_t need4 = need3 & m2;
      const uint64_t m4 = pull_bits_scalar(bs, bp, need4);
      const uint64_t esc = need4 & m3 & m4;
      for (int j = 0; j < 64; ++j) {
        const uint8_t idx = uint8_t(((m0 >> j) & 1u) | ((((m1 & ~m4) >> j) & 1u) << 1) |
                                    (((m2 >> j) & 1u) << 2) | (((m3 >> j) & 1u) << 3));
        const uint8_t e = ((esc >> j) & 1u) ? *ep++ : hdr.lut16[idx];
        const uint8_t sm = blk.sm[j];
        out[b * 64 + size_t(j)] = uint16_t(((uint16_t(sm) & 0x80u) << 8) | (uint16_t(e) << 7) | (sm & 0x7fu));
      }
    }
  }
}

void gemm_pdep_cpu(CpuPool& pool, const uint8_t* blob, const uint16_t* X, uint32_t M,
                   float* out, uint32_t ldc) {
  const Packed3Slice s{blob, 0};
  gemm_pdep_batch_cpu(pool, &s, 1, X, M, out, ldc);
}

void gemm_pdep_batch_cpu(CpuPool& pool, const Packed3Slice* slices, size_t count,
                         const uint16_t* X, uint32_t M, float* out, uint32_t ldc) {
  if (count == 0) return;
  Bf16PackedPdepHeader hdr0;
  std::memcpy(&hdr0, slices[0].blob, sizeof(hdr0));
  const uint32_t K = hdr0.K;
  const bool use_avx512 = cpu_has_avx512_bf16();
  thread_local std::vector<uint16_t> Xp;
  for (uint32_t m0 = 0; m0 < M; m0 += 16) {
    const uint32_t mb = std::min(16u, M - m0);
    const uint16_t* x_slice = X + size_t(m0) * K;
    float* out_slice = out + size_t(m0) * ldc;
    if (use_avx512) permute_x_for_avx512(x_slice, mb, K, Xp);
    const uint16_t* xp_ptr = Xp.data();

    pool.run([&](unsigned tid, unsigned nth) {
      for (size_t s = 0; s < count; ++s) {
        Bf16PackedPdepHeader hdr;
        std::memcpy(&hdr, slices[s].blob, sizeof(hdr));
        const uint32_t N = hdr.N;
        const uint32_t r0 = uint32_t(size_t(N) * tid / nth);
        const uint32_t r1 = uint32_t(size_t(N) * (tid + 1) / nth);
        float* dst = out_slice + slices[s].col_off;
#if defined(__x86_64__)
        if (use_avx512) {
          gemm_pdep_rows_avx512(slices[s].blob, xp_ptr, mb, r0, r1, dst, ldc);
          continue;
        }
#endif
        (void)xp_ptr;
        gemm_pdep_rows_scalar(slices[s].blob, x_slice, mb, r0, r1, dst, ldc);
      }
    });
  }
}

}  // namespace runtime::prefill
