#pragma once
// gemm_sm_levers.h - alternate builds of the six Qwen3.8 rows of kernels::kSmallMTuning, held to N2 / N3 at every M
// (tests/kernels/gemm_sm_test --levers) and timed by tools/probe/probe_small_m prod. tools/probe/CMakeLists.txt builds
// exactly these at M = 2..8 and 16 (GEMM_SM_LEVERS there - same order).
#include <vector>

#include "kernels/kernels.h"

namespace gemm_sm {

//                                 K      N      S  L  wg     magic  g256   blk2d
inline const std::vector<kernels::SmallMTuning>& lever_rows() {
  static const std::vector<kernels::SmallMTuning> v = {
      {5120, 16384, 1, 1, false, false, false, false},   // qkv||z  base (shift dequant, 128 GRF)
      {5120, 16384, 1, 1, false, true, true, false},     // qkv||z  magic + 256 GRF
      {6144, 5120, 4, 0, false, false, false, true},     // out_proj / o_proj  base
      {5120, 14336, 2, 0, false, false, false, true},    // q||k||v  base
      {5120, 34816, 8, 0, false, false, false, false},   // gate||up  base (grid S 8)
      {5120, 34816, 8, 0, false, true, false, false},    // gate||up  grid S 8 + magic
      {17408, 5120, 4, 0, false, false, false, true},    // down  base
      {5120, 248320, 1, 2, false, false, false, false},  // the int8 head  base (grid, 4 x 16 columns)
      // around the production rows of two shapes
      {6144, 5120, 4, 0, false, true, true, true},       // out_proj / o_proj  production + 256 GRF
      {6144, 5120, 4, 0, false, true, false, false},     // out_proj / o_proj  production without the 2D read
      {5120, 34816, 8, 0, true, true, true, false},      // gate||up  production (2x8) + 256 GRF
      {5120, 34816, 8, 0, true, true, false, false},     // gate||up  2x8 without the 2D read
  };
  return v;
}

// The DFlash drafters' int4 layout-1 linears at the block's 8 rows (kernels::kSmallMTuning's rows the captures bind, at
// kernels::dflash::int4_slices' S) with alternate thread shapes and load paths (gemm_sm.cl COLS_SG, NT, WPF,
// XA2D). Each arm keeps every column's chain and order, so its output is bitwise the row's plain form (those knobs
// off). tools/probe/CMakeLists.txt builds the plain form and every arm
// (GEMM_SM_DRAFTER there - the same rows and arms); probe_gemv --sm-arms times them against the plain form, gemm_sm_test
// holds a table row carrying any of them bitwise to its plain form.
struct DrafterRow {
  const char* model;
  unsigned K, N, S;
  unsigned count;   // launches of the shape a round: the draft's, and the projection list's (fc, the context's k||v)
};
inline const std::vector<DrafterRow>& drafter_rows() {
  static const std::vector<DrafterRow> v = {
      {"Qwen4-35B-A3B", 2048, 2560, 1, 5},   {"Qwen4-35B-A3B", 2048, 2048, 1, 5},  {"Qwen4-35B-A3B", 2048, 12288, 1, 5},
      {"Qwen4-35B-A3B", 6144, 2048, 1, 5},   {"Qwen4-35B-A3B", 2048, 512, 1, 15},  {"Qwen4-35B-A3B", 2048, 256, 1, 1},
      {"Qwen4-35B-A3B", 10240, 2048, 1, 1},
      {"Flash-Next", 2560, 6144, 1, 5},      {"Flash-Next", 4096, 2560, 1, 5},     {"Flash-Next", 2560, 15360, 1, 5},
      {"Flash-Next", 7680, 2560, 1, 5},      {"Flash-Next", 2560, 640, 1, 10},     {"Flash-Next", 2560, 256, 1, 1},
      {"Flash-Next", 12800, 2560, 1, 1},     {"Flash-Next", 2560, 2048, 1, 5},
      {"Qwen3.8-27B", 5120, 6144, 4, 5},     {"Qwen3.8-27B", 4096, 5120, 4, 5},    {"Qwen3.8-27B", 5120, 34816, 8, 5},
      {"Qwen3.8-27B", 17408, 5120, 4, 5},    {"Qwen3.8-27B", 5120, 1280, 16, 10},  {"Qwen3.8-27B", 5120, 256, 16, 1},
      {"Qwen3.8-27B", 25600, 5120, 8, 1},    {"Qwen3.8-27B", 5120, 2048, 8, 5},
      {"Qwen3.8-27B tp card", 5120, 3072, 4, 5},   {"Qwen3.8-27B tp card", 2048, 5120, 4, 5},
      {"Qwen3.8-27B tp card", 5120, 17408, 8, 5},  {"Qwen3.8-27B tp card", 8704, 5120, 4, 5},
      {"Qwen3.8-27B tp card", 5120, 1024, 8, 5},
      {"Inkling", 2304, 6144, 4, 3},         {"Inkling", 4096, 2304, 4, 3},        {"Inkling", 2304, 13824, 4, 3},
      {"Inkling", 6912, 2304, 4, 3},         {"Inkling", 2304, 576, 12, 6},        {"Inkling", 2304, 256, 12, 1},
  };
  return v;
}
// half: the form's column sub-groups halved (the in-work-group split's 2 -> 1, the grid split's 4 -> 2)
struct DrafterArm {
  const char* tag;
  bool half;
  unsigned char nt;
  bool wpf, xa2d;
};
inline const std::vector<DrafterArm>& drafter_arms() {
  static const std::vector<DrafterArm> v = {
      {"plain", false, 1, false, false}, {"xa", false, 1, false, true},         {"pf", false, 1, true, false},
      {"xa pf", false, 1, true, true},   {"xa pf half", true, 1, true, true},   {"xa pf t2 half", true, 2, true, true},
      {"xa pf t2", false, 2, true, true},
  };
  return v;
}
// the row's plain form: the knobs the arms set, off
inline kernels::SmallMTuning drafter_plain(const kernels::SmallMTuning& t) {
  kernels::SmallMTuning p = t;
  p.cols_sg = 0;
  p.nt = 1;
  p.wpf = p.xa2d = false;
  return p;
}
inline kernels::SmallMTuning drafter_arm(const kernels::SmallMTuning& t, const DrafterArm& a) {
  kernels::SmallMTuning p = drafter_plain(t);
  p.cols_sg = a.half ? (t.wg ? 1 : 2) : 0;
  p.nt = a.nt;
  p.wpf = a.wpf;
  p.xa2d = a.xa2d;
  return p;
}

}  // namespace gemm_sm
