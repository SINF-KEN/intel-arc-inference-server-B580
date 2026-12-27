#pragma once
// Two-stage Lloyd-Max 2-bit funnel lm_head:
//   Stage 1 (VRAM): 2-bit Lloyd-Max quantized weights ({-1.5, -0.5, +0.5, +1.5} * scale[n])
//     in 256-byte [4 uint][16 n] k-major blocked tiles for gemv_q2_funnel.cl (128.1 MB at 248320 x 2048).
//   Stage 2 (host RAM): exact row-major symmetric per-row int8 weights rescored on the CPU
//     with AVX-512 / AVX2 over only the top-K candidate vocabulary IDs (zero H2D weight transfer).
#include <cstddef>
#include <cstdint>

namespace cpu {
class Pool;
enum class Isa;
}  // namespace cpu

namespace loader {

inline constexpr uint32_t kFunnelQ2KBlock = 4;

inline size_t funnel_q2_weight_u32(uint32_t K, uint32_t N) { return size_t(N) * (K / 16); }
inline size_t funnel_q2_vram_bytes(uint32_t K, uint32_t N) {
  return funnel_q2_weight_u32(K, N) * 4 + size_t(N) * 4;
}

// Tile index for (k64, n_tile) matching gemv_q2_funnel.cl's Q2_AT.
inline size_t funnel_q2_tile_index(uint32_t K, uint32_t N, uint32_t k64, uint32_t n_tile, bool kmajor = true) {
  if (!kmajor) return size_t(n_tile) * (K / 64) + k64;
  const size_t B = kFunnelQ2KBlock;
  return (size_t(k64 / B) * (N / 16) + n_tile) * B + (k64 % B);
}

// Quantise row-major bf16 [N][K] into exact row-major int8 [N][K] + fp32 scales [N],
// plus 2-step Lloyd-Max 2-bit tiled weights [N * K / 16] u32 + fp32 scales [N] for Stage 1.
// K must be a multiple of 64 (or 256 when kmajor is true), N a multiple of 16.
void quantise_funnel_lm_head(const uint16_t* w_bf16, uint32_t K, uint32_t N,
                             int8_t* out_i8, float* out_s8,
                             uint32_t* out_q2_tiled, float* out_s2,
                             bool kmajor = true, unsigned threads = 0);

// Build Stage-1 2-bit tiled weights directly from an already-quantised row-major int8 [N][K] + scales [N].
void quantise_funnel_q2_from_int8(const int8_t* w_i8, const float* s8, uint32_t K, uint32_t N,
                                  uint32_t* out_q2_tiled, float* out_s2,
                                  bool kmajor = true, unsigned threads = 0);

// Build Stage-1 2-bit tiled weights directly from row-major bf16 [N][K] without retaining an int8 copy in RAM.
void quantise_funnel_q2_from_bf16(const uint16_t* w_bf16, uint32_t K, uint32_t N,
                                  uint32_t* out_q2_tiled, float* out_s2,
                                  bool kmajor = true, unsigned threads = 0);

// Stage-2 exact W8A16 CPU rescore of `n_cand` unique vocabulary IDs `cand_ids[0..n_cand)`
// against `M` bf16 hidden rows `x_bf16[M][K]`, writing fp32 `out_scores[m * n_cand + u]`.
// Runs in parallel across `pool` when non-null.
void rescore_funnel_int8(const int8_t* w_i8, const float* s8, uint32_t K,
                         const uint16_t* x_bf16, uint32_t M,
                         const uint32_t* cand_ids, uint32_t n_cand,
                         float* out_scores, cpu::Pool* pool, cpu::Isa isa);

}  // namespace loader
