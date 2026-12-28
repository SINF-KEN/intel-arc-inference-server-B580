#pragma once
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

// `--parallel tp`: the form in which a layer's two partial sums (a card's half of the attention or state step, and of
// the experts or the MLP) cross between the cards in the prompt pass: as bf16 rows, or as int8 rows with one fp32 scale
// a row and 64 columns, 1.06 bytes a value. `l0` is lossless and crosses bf16 rows; on `--prefill-backend l0-int8` each
// model takes the form that is faster there and keeps its answers:
//   Qwen4-35B-A3B   int8 rows
//   Inkling 2 Mini  int8 rows
//   Qwen3.8-27B     bf16 rows: the pack and the sum of its 5,120-wide rows take longer than the shorter copy saves
//   Flash-Next      bf16 rows
//
// Both halves are quantised, the card's own too, and each card adds the same four operands (kernels/prefill/pf_tp_i8.cl
// pf_tp_sum_i8, card 0's half first): the residual rows are the same bits on both cards, and a row's bits do not depend
// on which card adds it or on the chunk it is in.
//
// B70_TP_I8_SUMS replaces the model's own form for a run: 0 bf16 rows, 1 int8 rows, on either pass.
namespace runtime::prefill {
inline constexpr uint32_t kTpI8Group = 64;   // the columns under one scale
inline int& tp_i8_sums_flag() {              // -1: the model's own
  static int flag = [] {
    const char* e = std::getenv("B70_TP_I8_SUMS");
    if (!e) return -1;
    const std::string v = e;
    if (v != "0" && v != "1") throw std::runtime_error("B70_TP_I8_SUMS: 0 or 1, not '" + v + "'");
    return v == "1" ? 1 : 0;
  }();
  return flag;
}
inline bool tp_i8_sums(bool by_default) { return tp_i8_sums_flag() < 0 ? by_default : tp_i8_sums_flag() == 1; }

namespace testing {
inline void set_tp_i8_sums(int flag) { tp_i8_sums_flag() = flag; }   // the host plan tests' seam
}  // namespace testing
}  // namespace runtime::prefill
