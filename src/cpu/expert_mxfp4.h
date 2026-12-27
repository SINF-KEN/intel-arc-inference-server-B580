#pragma once
#include <cstddef>
#include <cstdint>
#include <vector>
#include <functional>
#include <span>

#include "cpu/expert_int4.h"   // cpu::Pool, cpu::Isa

// Native OCP MXFP4 (E2M1 + UE8M0 per 32 weights) latent MoE expert kernel on CPU:
//   h[i] = clamped_relu2(dot(x, w1[i]), clamp_scale)   for i in 0..inter-1  (latent -> inter)
//   y[j] += weight * dot(h, w2[j])                      for j in 0..latent-1 (inter -> latent)
//
// Checkpoint layout for first touches:
//   w1_q: uint8 [inter][latent / 2]   (low nibble = even k, high nibble = odd k)
//   w1_s: uint8 [inter][latent / 32]  (UE8M0 exponent: scale = bitcast_f32(u32(s) << 23))
//   w2_q: uint8 [latent][inter / 2]
//   w2_s: uint8 [latent][inter / 32]
namespace cpu {

struct Mxfp4ExpertView {
  const uint8_t* w1_q = nullptr;
  const uint8_t* w1_s = nullptr;
  const uint8_t* w2_q = nullptr;
  const uint8_t* w2_s = nullptr;
  float route_weight = 1.0f;
  // When true, w2_q is stored K-outer [inter][latent/2] (byte p in each 16B chunk of 32 cols
  // packs col jb*32+p in low nibble and jb*32+16+p in high nibble) and w2_s is [inter/32][latent],
  // enabling lossless zero-skipping on clamped_relu2 sparsity in a single fused w1+w2 pass.
  bool w2_transposed = false;
  // BF16 preloads pair adjacent W1 outputs. Each 32-input block of four
  // rows is one cache line, with rows 0/1 and 2/3 in its two halves.
  bool w1_paired = false;
};

inline bool mxfp4_bf16(Isa isa) {
  return isa == Isa::Avx512 && __builtin_cpu_supports("avx512bf16");
}

// In-place, using 2 * latent bytes of scratch. The scales stay row-major.
void pair_w1_mxfp4(uint8_t* q, uint8_t* tmp, uint32_t latent, uint32_t inter);

// Repacks row-major w2_q [latent][inter/2] and w2_s [latent][inter/32] into the K-outer
// sparse-friendly layout (exact same byte sizes). Requires latent % 32 == 0, inter % 32 == 0.
void transpose_w2_mxfp4(const uint8_t* w2_q, const uint8_t* w2_s, uint8_t* w2_q_t, uint8_t* w2_s_t,
                        uint32_t latent, uint32_t inter);
// Worker-slice variant: transposes k-blocks [b0, b1) of w2 (b0, b1 in 0..inter/32) in parallel.
void transpose_w2_mxfp4_slice(const uint8_t* w2_q, const uint8_t* w2_s, uint8_t* w2_q_t, uint8_t* w2_s_t,
                              uint32_t latent, uint32_t inter, uint32_t b0, uint32_t b1);

// Swizzles one native MXFP4 expert [w1_q | w1_s | w2_q | w2_s] into the subgroup-16 coalesced
// GPU VRAM layout (exact same 3,342,336 bytes for latent=768, inter=4096):
//   w1_q: [inter/16][latent/32][16 k_bytes][16 lanes]
//   w1_s: [inter/16][latent/32][16 lanes]
//   w2_q: [latent/16][inter/32][16 k_bytes][16 lanes]
//   w2_s: [latent/16][inter/32][16 lanes]
void swizzle_vram_mxfp4_expert(const uint8_t* src_expert, uint8_t* dst_expert, uint32_t latent, uint32_t inter);

// Evaluates a batch of `count` MXFP4 latent experts for one activation vector
// `x_f32` [latent], accumulating `sum_k weight_k * expert_k(x)` into `y_out`
// [latent] (zeroed by this call). Uses AVX-512 (Zen 4) when available, else AVX2.
void mxfp4_latent_experts_add(const Mxfp4ExpertView* experts, uint32_t count, const float* x_f32,
                              uint32_t latent, uint32_t inter, float clamp_scale, float* y_out,
                              std::vector<float>& scratch_h, Pool* pool, Isa isa);

// All rows in one layer. Each view belongs to one unique expert. A row indexes
// those views in router order, independent of the order in which reads finish.
struct Mxfp4Row {
  const float* x;
  float* y;
  uint32_t count = 0;
  uint32_t index[10];
  float weight[10];
};

double mxfp4_rows(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                  uint32_t ready, std::function_ref<void(uint32_t)> fetch, uint32_t latent, uint32_t inter,
                  float clamp, std::vector<float>& scratch, Pool& pool, Isa isa);

// Async-batch variant: caller has already submitted async I/O for views[ready..views.size()).
// All worker threads compute RAM hits while I/O runs in the background, then one thread reaps
// completions via `wait_io()` and all workers evaluate the cold misses in the same pool dispatch.
double mxfp4_rows_async(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                        uint32_t ready, std::function_ref<void()> wait_io, uint32_t latent, uint32_t inter,
                        float clamp, std::vector<float>& scratch, Pool& pool, Isa isa);

// Extended async variant supporting:
//  - `promote_slice(tid, nthreads)`: optional parallel work (e.g., probation w2 transpose) executed by
//    all workers at the start of the dispatch while NVMe DMA is already in flight.
//  - `wait_some_io(out_view_indices, max_out)`: optional incremental CQE reaper returning newly ready
//    cold view indices in [ready, views.size()) so workers compute finished cold experts while the
//    remaining NVMe transfers are still in flight.
double mxfp4_rows_async_pipelined(std::span<const Mxfp4Row> rows, std::span<const Mxfp4ExpertView> views,
                                  uint32_t ready, bool has_promote,
                                  std::function_ref<void(unsigned, unsigned)> promote_slice, bool has_wait_some,
                                  std::function_ref<uint32_t(uint32_t*, uint32_t)> wait_some_io,
                                  std::function_ref<void()> wait_all_io, uint32_t latent, uint32_t inter,
                                  float clamp, std::vector<float>& scratch, Pool& pool, Isa isa);

// Scalar reference for unit testing against AVX-512 / AVX2 / GPU kernels.
void mxfp4_latent_expert_ref(const Mxfp4ExpertView& e, const float* x_f32, uint32_t latent, uint32_t inter,
                             float clamp_scale, float* y_accum);

}  // namespace cpu
