#pragma once
#include <cstddef>
#include <cstdint>

// The int8 prompt pass's (`--prefill-backend l0-int8`) operands from the producers' fp32 values: each int8 row is the
// rotation and quantisation of the value the producer computed in fp32 (a norm, the attention output, the GDN head,
// the SwiGLU, Inkling's mixes), with no bf16 rounding of that value before the rotation. A producer that writes the
// row as a whole work-group does it in its own epilogue (kernels/prefill/pf_rotq.h); one whose row spans work-groups
// (a GEMM's SwiGLU epilogue, the flash attention, the hyper-connection fin inside its GEMM, Inkling's controller)
// writes the fp32 row and a standalone quantiser reads it.
//
// Which operands take the fp32 form:
//   - fp32_fused_operands(): Qwen3.8's input norm writes qkv||z's / q||k||v's int8 rows from fp32 (one launch less a
//     layer). On in every build; the host tests' seam turns it off for the bf16-row plans.
//   - fp32_operands(): the rest, behind the build's B70_FP32_OPERANDS (CMake option, OFF) - Qwen3.8's post-attention
//     norm, GDN head and attention gate, its down (gate||up writes fp32 SwiGLU rows, a standalone quantiser reads
//     them); the down also has its own switch, q38_down (fp32_down()), on by default.
//   - fp32_op(op, by_default): the Qwen4 family's (Qwen4-35B-A3B, Qwen3.8-Flash-Next) and Inkling's operands, each its
//     own switch (the Fp32Op bits below). By default each model and mode has its own set (the caller's `by_default`:
//     on where the served f32 judge was no worse than the bf16 rows', a slower prompt pass accepted); all of them under
//     B70_FP32_OPERANDS; the environment's B70_FP32_OPS (a comma list of the names below, "all" or "none") replaces the
//     set for a run, every model and mode alike.
// Off, every launch, scratch and binding is the bf16-row form's.
#ifndef B70_FP32_OPERANDS
#define B70_FP32_OPERANDS 0
#endif
#include <algorithm>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <utility>
namespace runtime::prefill {

enum Fp32Op : uint32_t {
  kQ4MixerX = 1u << 0,    // q4_mixer_x: the hyper-connection fin's fp32 x -> qkv||z / q||gate||k||v (pf_quant_had _F32)
  kQ4ExpertX = 1u << 1,   // q4_expert_x: the fin's 64-column groups -> the experts' gate||up (FIN_Q64)
  kQ4Head = 1u << 2,      // q4_head: the GDN gated head -> out_proj (pf_gated_head_had _F32)
  kQ4Gate = 1u << 3,      // q4_gate: the attention gate -> o_proj (pf_attn_gate[_kv8]_had _F32)
  kQ4ExpertH = 1u << 4,   // q4_expert_h: the experts' SwiGLU -> their down (pf_moe_i8_gu H_F32)
  kQ4Int3 = 1u << 5,      // q4_int3: an int3 layer's rotations from fp32 (q4_rot_x_quant, gate||up _X3 H_F32, q4_rot_h_quant)
  kInkMix = 1u << 6,      // ink_mix: Inkling's norms (depth mix, layer 0, tp's post mix) -> their linears (glue _Q)
  kInkCtrl = 1u << 7,     // ink_ctrl: Inkling's controller -> the attention inputs (glue _Q)
  kInkWo = 1u << 8,       // ink_wo: Inkling's flash -> wo (OUT_F32, ink_quant_rot _F32)
  kQ38Down = 1u << 9,     // q38_down: Qwen3.8's SwiGLU -> down (pf_gemm_i8 SILU_F32, pf_quant_had _F32)
};
inline constexpr uint32_t kFp32OpsAll = (1u << 10) - 1;
inline constexpr uint32_t kFp32OpsDefaults = ~0u;   // no B70_FP32_OPS: each model's and mode's own set
inline uint32_t fp32_ops_parse(const char* s) {
  static constexpr std::pair<const char*, uint32_t> kNames[] = {
      {"q4_mixer_x", kQ4MixerX}, {"q4_expert_x", kQ4ExpertX}, {"q4_head", kQ4Head},   {"q4_gate", kQ4Gate},
      {"q4_expert_h", kQ4ExpertH}, {"q4_int3", kQ4Int3},     {"ink_mix", kInkMix},   {"ink_ctrl", kInkCtrl},
      {"ink_wo", kInkWo},          {"q38_down", kQ38Down},   {"all", kFp32OpsAll},   {"none", 0}};
  uint32_t ops = 0;
  const std::string v = s;
  for (size_t at = 0; at <= v.size();) {
    const size_t end = std::min(v.find(',', at), v.size());
    const std::string name = v.substr(at, end - at);
    bool known = false;
    for (const auto& [n, bits] : kNames)
      if (name == n) {
        ops |= bits;
        known = true;
      }
    if (!known && !name.empty()) throw std::runtime_error("B70_FP32_OPS: no operand named '" + name + "'");
    at = end + 1;
  }
  return ops;
}
inline uint32_t& fp32_ops_flags() {
  static uint32_t ops = [] {
    const char* e = std::getenv("B70_FP32_OPS");
    return e ? fp32_ops_parse(e) : B70_FP32_OPERANDS != 0 ? kFp32OpsAll : kFp32OpsDefaults;
  }();
  return ops;
}
inline bool fp32_op(Fp32Op op, bool by_default) {
  const uint32_t ops = fp32_ops_flags();
  return ops == kFp32OpsDefaults ? by_default : (ops & op) != 0;
}

inline bool& fp32_fused_operands_flag() {
  static bool on = true;
  return on;
}
inline bool fp32_fused_operands() { return fp32_fused_operands_flag(); }

inline bool& fp32_operands_flag() {
  static bool on = B70_FP32_OPERANDS != 0;
  return on;
}
inline bool fp32_operands() { return fp32_operands_flag(); }
// Qwen3.8's down from the SwiGLU's fp32 rows: on by default (q38_down), and with the rest of fp32_operands()
inline bool fp32_down() { return fp32_operands() || fp32_op(kQ38Down, true); }

// Qwen3.8's fp32 SwiGLU rows for down's quantiser: fp32 [chunk_cap][max_k] beside Int8State's xq / xs (the gate||up
// GEMM writes them in place of its bf16 rows; their row spans the GEMM's work-groups).
inline size_t int8_f32_rows_bytes(uint32_t max_k, uint32_t chunk_cap) {
  return fp32_down() ? size_t(chunk_cap) * max_k * 4 : 0;
}

namespace testing {
// The host plan tests' seams: the planner's terms and launch counts of either form in one build.
inline void set_fp32_operands(bool on) { fp32_operands_flag() = on; }
inline void set_fp32_fused_operands(bool on) { fp32_fused_operands_flag() = on; }
inline void set_fp32_ops(uint32_t ops) { fp32_ops_flags() = ops; }
}  // namespace testing

}  // namespace runtime::prefill
