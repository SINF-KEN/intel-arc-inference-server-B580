#pragma once
// The canonical on-device layouts as free functions - the single source of
// truth shared by the test helpers (Int4Gptq::tiled, Bf16Tiled) and the
// loader, which repacks per-linear straight from the mmapped checkpoint.
// Layout definitions: docs/02-formats.md.
#include <cstdint>
#include <cstring>
#include <vector>

namespace common {

// int4 layout 1: per (n_tile of 16, k_group of 64) one 136-u32 tile:
// 128 u32 nibbles [k_octet j][lane l] = qweight word (g*8+j, n_tile*16+l),
// then 16 f16 scales packed two per u32 (even lane in the low half).
// Tiles are ordered g-inner, n_tile-outer, so one subgroup streams contiguous
// memory along K. For a slice, advance both inputs to its first column and keep N as the source stride.
inline void repack_int4_layout1(const uint32_t* qweight, const uint16_t* scales, uint32_t K,
                                uint32_t N, uint32_t* out, uint32_t columns = 0) {
  const uint32_t G = K / 64, NT = (columns ? columns : N) / 16;
  for (uint32_t nt = 0; nt < NT; ++nt)
    for (uint32_t g = 0; g < G; ++g) {
      uint32_t* tile = out + (size_t(nt) * G + g) * 136;
      for (uint32_t j = 0; j < 8; ++j)
        for (uint32_t l = 0; l < 16; ++l)
          tile[j * 16 + l] = qweight[size_t(g * 8 + j) * N + nt * 16 + l];
      for (uint32_t l = 0; l < 16; l += 2)
        tile[128 + l / 2] = uint32_t(scales[size_t(g) * N + nt * 16 + l]) |
                            (uint32_t(scales[size_t(g) * N + nt * 16 + l + 1]) << 16);
    }
}

// a gemv's tiles from the [n_tile][k] order above (k inner: one sub-group's slab of K contiguous) to
// [k][n_tile] (GEMV_KMAJOR), so a launch's sub-groups read neighbouring tiles at each k step. tile_bytes is 544
// for int4 layout 1 (k = 64-K group), 256 for gemv_i8w (k = 16-K step) and gemv_bf16 (k = 8-K step).
// `block` B > 1 (K-blocked form, the kernels' GEMV_KMAJOR_B): B consecutive k steps of a tile kept
// together, the B-step blocks in k-major order - (k, nt) at ((k / B) n_tiles + nt) B + k % B; 1 is plain k-major.
inline void tiles_k_major(const void* src, size_t n_tiles, size_t k_steps, size_t tile_bytes, void* dst,
                          size_t block = 1) {
  const auto* s = static_cast<const uint8_t*>(src);
  auto* d = static_cast<uint8_t*>(dst);
  for (size_t nt = 0; nt < n_tiles; ++nt)
    for (size_t k = 0; k < k_steps; ++k)
      std::memcpy(d + ((k / block * n_tiles + nt) * block + k % block) * tile_bytes,
                  s + (nt * k_steps + k) * tile_bytes, tile_bytes);
}

// A fused linear's output column n sourced from one part's column.
struct ColSource {
  const uint32_t* qweight;  // the part's [K/8][N_part] words
  const uint16_t* scales;   // the part's [K/64][N_part] f16
  uint32_t n;               // column within the part
  uint32_t n_part = 0;      // the part's N (stride for row indexing)
};

struct Part {
  const uint32_t* qweight;
  const uint16_t* scales;
  uint32_t N;
};

inline std::vector<ColSource> cols_concat(const std::vector<Part>& parts) {
  std::vector<ColSource> cols;
  for (const Part& p : parts)
    for (uint32_t n = 0; n < p.N; ++n) cols.push_back({p.qweight, p.scales, n, p.N});
  return cols;
}

// gate||up interleaved in 16-column blocks: a[0:16] b[0:16] a[16:32] b[16:32]...
// so the lane holding gate[n] finds up[n] a fixed +16 output columns away.
inline std::vector<ColSource> cols_interleave16(const Part& a, const Part& b) {
  std::vector<ColSource> cols;
  for (uint32_t base = 0; base < a.N; base += 16) {
    for (uint32_t l = 0; l < 16; ++l) cols.push_back({a.qweight, a.scales, base + l, a.N});
    for (uint32_t l = 0; l < 16; ++l) cols.push_back({b.qweight, b.scales, base + l, b.N});
  }
  return cols;
}

// int4 layout 0: GPTQ-native qweight [K/8][N_total] plus a separate scales
// [K/64][N_total] allocation. The checkpoint already has this geometry for a
// Single part; the column map is still applied so Concat and Interleave16 use
// the exact same fused-N contract as layout 1.
inline void repack_int4_layout0_cols(uint32_t K, uint32_t N_total,
                                     const std::vector<ColSource>& cols,
                                     uint32_t* qweight_out, uint16_t* scales_out) {
  for (uint32_t r = 0; r < K / 8; ++r)
    for (uint32_t n = 0; n < N_total; ++n) {
      const ColSource& c = cols[n];
      qweight_out[size_t(r) * N_total + n] = c.qweight[size_t(r) * c.n_part + c.n];
    }
  for (uint32_t g = 0; g < K / 64; ++g)
    for (uint32_t n = 0; n < N_total; ++n) {
      const ColSource& c = cols[n];
      scales_out[size_t(g) * N_total + n] = c.scales[size_t(g) * c.n_part + c.n];
    }
}

// Same tiles as repack_int4_layout1, but output column n reads cols[n] - the
// fused case, where one linear's columns come from several checkpoint tensors.
// cols.size() must be N_total; every part must share K.
inline void repack_int4_layout1_cols(uint32_t K, uint32_t N_total,
                                     const std::vector<ColSource>& cols, uint32_t* out) {
  const uint32_t G = K / 64, NT = N_total / 16;
  for (uint32_t nt = 0; nt < NT; ++nt)
    for (uint32_t g = 0; g < G; ++g) {
      uint32_t* tile = out + (size_t(nt) * G + g) * 136;
      for (uint32_t j = 0; j < 8; ++j)
        for (uint32_t l = 0; l < 16; ++l) {
          const ColSource& c = cols[nt * 16 + l];
          tile[j * 16 + l] = c.qweight[size_t(g * 8 + j) * c.n_part + c.n];
        }
      for (uint32_t l = 0; l < 16; l += 2) {
        const ColSource& c0 = cols[nt * 16 + l];
        const ColSource& c1 = cols[nt * 16 + l + 1];
        tile[128 + l / 2] = uint32_t(c0.scales[size_t(g) * c0.n_part + c0.n]) |
                            (uint32_t(c1.scales[size_t(g) * c1.n_part + c1.n]) << 16);
      }
    }
}

// int3 layout 1 (loader/qwen4exp_layout.h kQ4Tile3U32: Qwen3.8-Flash-Next's int3 routed experts): per (n_tile of 16,
// k_group of 64) one 104-u32 tile, ordered as layout 1's. A part's qweight is GPTQ's 3-bit stream along K: code k of a
// column at bits 3k .. 3k + 2 of its words [K * 3 / 32] (crossing a word where it falls so). Lane l's (column
// 16 n_tile + l's) 64 codes of the group as a 2-bit plane, words [w][l] w < 4 - code 16 w + 8 s + i's low two bits at
// bits 4 i + 2 s - and a 1-bit plane, words [4 + v][l] v < 2 - code 32 v + 8 t + i's bit 2 at bit 4 i + t; then the 16
// f16 scales two a word, as layout 1's. Layout 1's nibble word j (codes 8 j .. 8 j + 7) is then
//   ((P[j / 2] >> 2 (j % 2)) & 0x33333333) + 0x44444444 + (((Q[j / 4] >> (j % 4)) & 0x11111111) << 2)
// (P the 2-bit plane's words, Q the 1-bit plane's: int3_layout1_word), each nibble code + 4 - so the int4 decode's
// q - 8 is the int3 level code - 4, and the weight (code - 4) x scale.
inline uint32_t int3_code(const uint32_t* qweight, uint32_t n_part, uint32_t n, uint32_t k) {
  const uint32_t b = 3 * k, w = b / 32, o = b % 32;
  uint64_t v = uint64_t(qweight[size_t(w) * n_part + n]) >> o;
  if (o > 29) v |= uint64_t(qweight[size_t(w + 1) * n_part + n]) << (32 - o);
  return uint32_t(v) & 7u;
}
inline void repack_int3_layout1_cols(uint32_t K, uint32_t N_total, const std::vector<ColSource>& cols, uint32_t* out) {
  const uint32_t G = K / 64, NT = N_total / 16;
  for (uint32_t nt = 0; nt < NT; ++nt)
    for (uint32_t g = 0; g < G; ++g) {
      uint32_t* tile = out + (size_t(nt) * G + g) * 104;
      std::memset(tile, 0, 96 * 4);
      for (uint32_t l = 0; l < 16; ++l) {
        const ColSource& c = cols[nt * 16 + l];
        for (uint32_t kl = 0; kl < 64; ++kl) {
          const uint32_t code = int3_code(c.qweight, c.n_part, c.n, g * 64 + kl);
          tile[(kl / 16) * 16 + l] |= (code & 3u) << (4 * (kl % 8) + 2 * ((kl % 16) / 8));
          tile[(4 + kl / 32) * 16 + l] |= (code >> 2) << (4 * (kl % 8) + (kl % 32) / 8);
        }
      }
      for (uint32_t l = 0; l < 16; l += 2) {
        const ColSource& c0 = cols[nt * 16 + l];
        const ColSource& c1 = cols[nt * 16 + l + 1];
        tile[96 + l / 2] = uint32_t(c0.scales[size_t(g) * c0.n_part + c0.n]) |
                           (uint32_t(c1.scales[size_t(g) * c1.n_part + c1.n]) << 16);
      }
    }
}
// Layout 1's nibble word j (0..7) of lane l of an int3 tile (the kernels' synthesis, on the host).
inline uint32_t int3_layout1_word(const uint32_t* tile, uint32_t lane, uint32_t j) {
  const uint32_t p = tile[(j / 2) * 16 + lane], q = tile[(4 + j / 4) * 16 + lane];
  return ((p >> (2 * (j % 2))) & 0x33333333u) + 0x44444444u + (((q >> (j % 4)) & 0x11111111u) << 2);
}

// int8 (the W8A16 g64 export): GPTQ's 8-bit qweight [K/4][N] - code k of a column in byte k % 4 of word k / 4, stored
// as q + 128 (the symmetric zero point 128: the weight is (code - 128) x scale), f16 scales [K/64][N] as int4's.
// Layout 0 (the dense linears, gemv.cl / gemm_sm.cl LAYOUT 4): the qweight [K/4][N_total] and the scales
// [K/64][N_total] through the column map, as repack_int4_layout0_cols - 16 words a k-group instead of 8.
inline void repack_int8_layout0_cols(uint32_t K, uint32_t N_total, const std::vector<ColSource>& cols,
                                     uint32_t* qweight_out, uint16_t* scales_out) {
  for (uint32_t r = 0; r < K / 4; ++r)
    for (uint32_t n = 0; n < N_total; ++n) {
      const ColSource& c = cols[n];
      qweight_out[size_t(r) * N_total + n] = c.qweight[size_t(r) * c.n_part + c.n];
    }
  for (uint32_t g = 0; g < K / 64; ++g)
    for (uint32_t n = 0; n < N_total; ++n) {
      const ColSource& c = cols[n];
      scales_out[size_t(g) * N_total + n] = c.scales[size_t(g) * c.n_part + c.n];
    }
}
// Layout 1 (the experts, loader/qwen4exp_layout.h kQ4Tile8U32): per (n_tile of 16, k_group of 64) one 264-u32 tile,
// ordered as layout 1's - 256 u32 codes [word j][lane l] = qweight word 16 g + j of column 16 n_tile + l (its k
// 64 g + 4 j .. 64 g + 4 j + 3, low byte first), then the 16 f16 scales two a word (even lane in the low half).
inline constexpr uint32_t kInt8TileU32 = 264;
inline void repack_int8_layout1_cols(uint32_t K, uint32_t N_total, const std::vector<ColSource>& cols, uint32_t* out) {
  const uint32_t G = K / 64, NT = N_total / 16;
  for (uint32_t nt = 0; nt < NT; ++nt)
    for (uint32_t g = 0; g < G; ++g) {
      uint32_t* tile = out + (size_t(nt) * G + g) * kInt8TileU32;
      for (uint32_t j = 0; j < 16; ++j)
        for (uint32_t l = 0; l < 16; ++l) {
          const ColSource& c = cols[nt * 16 + l];
          tile[j * 16 + l] = c.qweight[size_t(g * 16 + j) * c.n_part + c.n];
        }
      for (uint32_t l = 0; l < 16; l += 2) {
        const ColSource& c0 = cols[nt * 16 + l];
        const ColSource& c1 = cols[nt * 16 + l + 1];
        tile[256 + l / 2] = uint32_t(c0.scales[size_t(g) * c0.n_part + c0.n]) |
                            (uint32_t(c1.scales[size_t(g) * c1.n_part + c1.n]) << 16);
      }
    }
}

// bf16 tiles [n_tile][k_octet][8 k][16 n] from HF row-major [N][K].
inline void repack_bf16_tiled(const uint16_t* w, uint32_t K, uint32_t N, uint16_t* out) {
  const uint32_t K8 = K / 8;
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t k = 0; k < K; ++k)
      out[((size_t(n / 16) * K8 + k / 8) * 8 + k % 8) * 16 + n % 16] = w[size_t(n) * K + k];
}

}  // namespace common
