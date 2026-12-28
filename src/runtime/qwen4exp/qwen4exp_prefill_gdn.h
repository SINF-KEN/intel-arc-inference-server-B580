#pragma once
#include <cstddef>
#include <cstdint>
#include <span>
#include <string>

#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"   // kGdnChunkLaunches, kGdnChunk, gdn_scratch_sizes

// gdn_chunk_q4 - the WY-chunked gated delta rule for ONE Qwen3.8-Flash-Next GDN layer over `C` new
// positions: runtime::prefill::gdn_chunk's ten launches (src/runtime/prefill/gdn.cc), in its order and with its
// binaries, over this family's own buffers - the last launch is pf_gated_head_SIG_OB (the sigmoid output gate,
// `output_gate_type: sigmoid`) where gdn_chunk binds pf_gated_head's silu form by name.
//
// Why a sibling and not gdn_chunk itself: gdn_chunk takes a runtime::PrefillScratch sized by
// a model::ModelDesc (Qwen3.8's ~GB of scratch, its descriptor's GDN shape) and binds pf_gated_head by name.
// gdn.cc is not edited. The GDN shape is Qwen3.8's (16 k / 48 v heads x 128, 10240 conv channels; the small block's
// conv / negA / dt_bias at Qwen3.8's offsets: loader::make_small_layout(2560, 10240, 48) == kQwen38Small's GDN part),
// so Qwen3.8's pf_gdn_conv / pf_gdn_intra / pf_gdn_scan_OB / pf_gdn_front_PL binaries apply as built; the scan entry is gdn.cc's
// (gdn_scan_entry_name()). Launches 5-8 are one (pf_gdn_intra, as a MoE model's gdn_chunk on l0) - six in all.
//
// It reads and writes the SAME gdn_state and conv_ring decode's gdn_step uses, in decode's layouts, so decode
// continues from pos + C with no translation; the gated head's output `y` is the out_proj input.
namespace runtime::qwen4exp {

// Every buffer gdn_chunk_q4 reads or writes (PrefillScratch's gdn_* fields, explicit):
//   qkvz      fp32 [C][16384]   the qkv||z linear at S = 1 (rounded to bf16 inside, gdn_step's single point), or
//             bf16 [C][16384]   those rounded words (qkvz_bf16: pf_gemm_T0_B16's C, read by the front / head _PB)
//   ab        fp32 [C][128]     a at [0, 48), b at [48, 96)
//   state     fp32 [48][128][128]  the layer's decode state (in place)
//   ring      bf16 [32][10240]  the layer's decode conv ring (in place; kConvRing slots)
//   small     the layer's GDN small block (conv weights, negA, dt_bias, the gated norm at gated_norm_off)
//   y         bf16 [C][6144]    the gated head's output (out_proj's A)
//   the chain's scratch at gdn_scratch_sizes(C) (qwen4exp_sizes.h)
struct GdnChunkBuffers {
  uint32_t k_heads = 16, v_heads = 48;   // a tensor-parallel card's 8 / 24 (its 5120 conv channels)
  bool gate_silu = false;                // the head's silu output gate (pf_gated_head _OB), else sigmoid (_SIG_OB)
  std::string intra;                     // the intra-chunk launch's binary (prefill::gdn_intra_variant); empty: pf_gdn_intra
  const void* qkvz = nullptr;
  bool qkvz_bf16 = false;
  const float* ab = nullptr;
  uint32_t ab_pitch = 128;   // a||b's row pitch: 128 (the GEMV's), or 256 (the dense GEMM's rows)
  float* state = nullptr;
  uint16_t* ring = nullptr;
  const void* small = nullptr;
  size_t gated_norm_off = 0;
  uint16_t* y = nullptr;
  // the int8 prompt pass: the head's rows go straight to out_proj's int8 activations (pf_gated_head_had, the words and
  // scales pf_quant_had makes of y) - xq / xs at the call's first row, the rotation's signs over the v heads x 128;
  // y is not written
  const float* had_sgn = nullptr;
  void* xq = nullptr;
  float* xs = nullptr;
  bool had_f32 = false;   // the rotation from the head's fp32 product (the _F32 binary; runtime/prefill/fp32_operands.h)
  void *xb = nullptr, *seed = nullptr, *g = nullptr, *beta = nullptr, *A = nullptr, *A2 = nullptr, *w = nullptr,
       *u = nullptr, *o = nullptr;
};

// gdn_chunk_q4_launches() (6) launches on cx, in order; C in (0, kPfCMax]; throws otherwise or on a missing buffer.
void gdn_chunk_q4(prefill::Context& cx, prefill::KernelCache& kc, const GdnChunkBuffers& b, uint32_t pos, uint32_t C);

// gdn_chunk_q4 over consecutive rows of one layer, call after call with one scratch, state and ring (each call its own
// rows of qkvz, ab and y or xq / xs): the same launches and bits, those that do not depend on each other side by side.
struct GdnCall {
  GdnChunkBuffers b;
  uint32_t pos = 0, C = 0;
};
void gdn_calls_q4(prefill::Context& cx, prefill::KernelCache& kc, std::span<const GdnCall> calls);

}  // namespace runtime::qwen4exp
