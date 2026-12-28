// gemm_sm_names_test - kernels::kSmallMTuning (src/kernels/kernels.h) and the CMake block that
// builds gemm_sm (src/kernels/CMakeLists.txt) name the same binaries. Host only, no device.
//
// usage: gemm_sm_names_test <every kernel_gemm_sm_* target the block made> -- <the consumer builds it made>
//                            -- <its builds with a residual norm in the activation load>
// Every (row, M) of the table at kernels::gemm_sm_built_m must be built, and the block builds nothing else -
// a row whose knobs the block spells differently is a failure here on the host, not a missing file at
// capture on the GPU machine. The consumers: gate||up's one-slice row needs prep_silu_mul's _S1 build at M 2..8
// (kernels::gemm_sm_silu_variant), and nothing else. gemm_sm_wide's rows at 32 / 64 are in the same list. The norm
// builds: every (row, M) kernels::gemm_sm_norm_x names, and nothing else.
#include <cstdio>
#include <set>
#include <string>

#include "check.h"
#include "kernels/kernels.h"

int main(int argc, char** argv) {
  std::set<std::string> built, consumers, norm_x;
  int part = 0;
  for (int i = 1; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--") {
      ++part;
      continue;
    }
    CHECK(a.rfind("kernel_", 0) == 0);
    (part == 0 ? built : part == 1 ? consumers : norm_x).insert(a.substr(7));
  }
  std::set<std::string> want_nx;
  for (const kernels::SmallMTuning& t : kernels::kSmallMTuning)
    for (unsigned M : kernels::gemm_sm_built_m(t))
      if (kernels::gemm_sm_norm_x(M, t)) want_nx.insert(kernels::gemm_sm_norm_x_variant(M, t, 20));
  for (const std::string& n : want_nx)
    if (!norm_x.count(n)) std::fprintf(stderr, "kernels::gemm_sm_norm_x names %s, which the CMake block does not build\n", n.c_str());
  for (const std::string& n : norm_x)
    if (!want_nx.count(n)) std::fprintf(stderr, "the CMake block builds %s, which kernels::gemm_sm_norm_x does not name\n", n.c_str());
  CHECK(want_nx == norm_x);
  // one card's q||k||v at one row
  CHECK_EQ(want_nx.size(), size_t(1));
  // The consumer builds a one-slice row of another S needs: gate||up's SiLU (I = N / 2) at the lists' M (
  // 16, the one-card wide list's, on Qwen3.8's row). A tp card's out_proj / o_proj (kSmWide16, kSmWide16W64) has none:
  // its crossing sums the one slice.
  std::set<std::string> want_c;
  for (const kernels::SmallMTuning& t : kernels::kSmallMTuning)
    if (t.layout != 2 && kernels::gemm_sm_out_s(t) != t.S && t.mset != kernels::kSmWide16 && t.mset != kernels::kSmWide16W64)
      for (unsigned M : kernels::gemm_sm_built_m(t))
        if (M <= 8 || (M >= 16 && t.N == 34816)) want_c.insert(kernels::gemm_sm_silu_variant(M, t.N / 2, kernels::gemm_sm_out_s(t), t.S));
  CHECK(want_c == consumers);
  std::set<std::string> want;
  for (const kernels::SmallMTuning& t : kernels::kSmallMTuning)
    for (unsigned M : kernels::gemm_sm_built_m(t)) want.insert(kernels::gemm_sm_variant(M, t));
  // the head's gated builds (head_gate.h) at the verify lists' M 2..8 - the full int8 head (gate 1), the 2-bit
  // candidate pass and the exact rescore of its candidates (gate 2) - beside the plain builds above.
  for (unsigned K : {5120u, 2048u})   // Qwen3.8's and Qwen4-35B-A3B's heads
  for (unsigned M = 2; M <= 8; ++M) {
    const kernels::SmallMTuning* full = kernels::small_m_tuning(K, 248320, 1, 2);
    const kernels::SmallMTuning* cand = kernels::small_m_tuning(K, 248320, 1, 3);
    const kernels::SmallMTuning* resc = kernels::small_m_tuning(K, 512, 1, 2);
    CHECK(full != nullptr && cand != nullptr && resc != nullptr);
    want.insert(kernels::gated_variant(kernels::gemm_sm_variant(M, *full), 1));
    want.insert(kernels::gated_variant(kernels::gemm_sm_variant(M, *cand), 2));
    want.insert(kernels::gated_variant(kernels::gemm_sm_variant(M, *resc), 2));
  }
  // keys are unique: one row per (K, N, S, layout)
  size_t rows = 0;
  for (const kernels::SmallMTuning& t : kernels::kSmallMTuning) {
    ++rows;
    CHECK(kernels::small_m_tuning(t.K, t.N, t.S, t.layout) == &t);
  }
  int bad = 0;
  for (const std::string& n : want)
    if (!built.count(n)) {
      std::fprintf(stderr, "kSmallMTuning names %s, which the CMake block does not build\n", n.c_str());
      ++bad;
    }
  for (const std::string& n : built)
    if (!want.count(n)) {
      std::fprintf(stderr, "the CMake block builds %s, which no kSmallMTuning row names\n", n.c_str());
      ++bad;
    }
  CHECK_EQ(bad, 0);
  // The naming rule, spelled out.
  const kernels::SmallMTuning* gu = kernels::small_m_tuning(5120, 34816, 8, 0);
  CHECK(gu != nullptr);
  CHECK_EQ(kernels::gemm_sm_variant(8, *gu), std::string("gemm_sm_M8_K5120_N34816_S1_L0_wg_mg_b2d"));
  CHECK(!kernels::gemm_sm_norm_x(1, *gu));
  CHECK_EQ(kernels::gemm_sm_silu_variant(8, 17408, kernels::gemm_sm_out_s(*gu), 8), std::string("prep_silu_mul_M8_S1"));
  CHECK_EQ(kernels::gemm_sm_silu_variant(8, 17408, 8, 8), std::string("prep_silu_mul_M8"));
  const kernels::SmallMTuning* qz = kernels::small_m_tuning(5120, 16384, 1, 1);
  CHECK(qz != nullptr);
  CHECK_EQ(kernels::gemm_sm_variant(4, *qz), std::string("gemm_sm_M4_K5120_N16384_S1_L1_mg"));
  const kernels::SmallMTuning* qkv = kernels::small_m_tuning(5120, 14336, 2, 0);
  CHECK(qkv != nullptr);
  CHECK_EQ(kernels::gemm_sm_norm_x_variant(1, *qkv, 20), std::string("gemm_sm_M1_K5120_N14336_S2_L0_mg_b2d_nx20"));
  CHECK(!kernels::gemm_sm_norm_x(8, *qkv));
  const kernels::SmallMTuning* hd = kernels::small_m_tuning(5120, 248320, 1, 2);
  CHECK(hd != nullptr);
  CHECK_EQ(kernels::gemm_sm_variant(7, *hd), std::string("gemm_sm_i8w_M7_K5120_N248320_wg"));
  CHECK_EQ(std::string(kernels::gemm_sm_entry(*hd)), std::string("gemm_sm_i8w"));
  CHECK_EQ(kernels::gemm_sm_wg_size(*hd), 256u);
  CHECK_EQ(kernels::gemm_sm_cols(*hd), 32u);
  CHECK_EQ(kernels::gemm_sm_out_s(*gu), 1u);
  CHECK_EQ(kernels::gemm_sm_grid_y(*gu), 1u);
  const kernels::SmallMTuning* dn = kernels::small_m_tuning(17408, 5120, 4, 0);
  CHECK(dn != nullptr);
  CHECK_EQ(kernels::gemm_sm_out_s(*dn), 4u);
  CHECK_EQ(kernels::gemm_sm_variant(8, *dn), std::string("gemm_sm_M8_K17408_N5120_S4_L0_mg_b2d"));   // every knob named
  CHECK_EQ(kernels::gemm_sm_grid_y(*dn), 4u);
  // past 16 rows the int4 rows are gemm_sm_wide (its shape named, its work-group), the int8 head gemm_sm_i8w.
  CHECK_EQ(kernels::gemm_sm_variant(64, *gu), std::string("gemm_sm_wide_M64_K5120_N34816_S1_L0_wg_mg_b2d_rc32_ah_u2_sb_pf1"));
  CHECK_EQ(std::string(kernels::gemm_sm_entry(64, *gu)), std::string("gemm_sm_wide"));
  CHECK_EQ(kernels::gemm_sm_wg_size(64, *gu), 512u);
  CHECK_EQ(kernels::gemm_sm_wg_size(32, *gu), 256u);
  CHECK_EQ(kernels::gemm_sm_wg_size(16, *gu), 256u);
  CHECK_EQ(std::string(kernels::gemm_sm_entry(16, *gu)), std::string("gemm_sm"));
  const kernels::SmallMTuning* op = kernels::small_m_tuning(6144, 5120, 4, 0);
  CHECK(op != nullptr);
  CHECK_EQ(kernels::gemm_sm_variant(32, *op), std::string("gemm_sm_wide_M32_K6144_N5120_S4_L0_mg_b2d_sw_pf2"));
  CHECK_EQ(kernels::gemm_sm_wg_size(32, *op), 64u);
  CHECK_EQ(kernels::gemm_sm_wg_size(64, *op), 128u);
  CHECK_EQ(kernels::gemm_sm_variant(64, *op), std::string("gemm_sm_wide_M64_K6144_N5120_S4_L0_mg_b2d_rc32_u2_sb_pf1_g256"));
  CHECK_EQ(kernels::gemm_sm_variant(64, *hd), std::string("gemm_sm_i8w_M64_K5120_N248320_wg_g256"));
  CHECK_EQ(std::string(kernels::gemm_sm_entry(64, *hd)), std::string("gemm_sm_i8w"));
  // The routing helpers: Gemv names the gemv binaries; SmallM a tuned shape's gemm_sm, an untuned one's gemv.
  CHECK_EQ(kernels::int4_linear_variant(kernels::LinearKind::Gemv, 4, 5120, 34816, 8, 0),
           kernels::gemv_variant(4, 5120, 34816, 8, 0));
  CHECK_EQ(kernels::int4_linear_variant(kernels::LinearKind::SmallM, 4, 5120, 34816, 8, 0),
           std::string("gemm_sm_M4_K5120_N34816_S1_L0_wg_mg_b2d"));
  CHECK_EQ(kernels::int8_linear_variant(kernels::LinearKind::SmallM, 2, 2048, 248320),
           std::string("gemm_sm_i8w_M2_K2048_N248320"));      // Qwen4-35B-A3B's head
  // the same head at the 16 / 32-row verify lists
  CHECK_EQ(kernels::int8_linear_variant(kernels::LinearKind::SmallM, 16, 2048, 248320),
           std::string("gemm_sm_i8w_M16_K2048_N248320"));
  CHECK_EQ(kernels::int8_linear_variant(kernels::LinearKind::SmallM, 32, 2048, 248320),
           std::string("gemm_sm_i8w_M32_K2048_N248320_g256"));
  CHECK_EQ(kernels::int4_linear_variant(kernels::LinearKind::SmallM, 4, 3072, 1024, 2, 0),
           kernels::gemv_variant(4, 3072, 1024, 2, 0));        // an untuned shape
  CHECK_EQ(kernels::int8_linear_variant(kernels::LinearKind::Gemv, 8, 5120, 248320),
           kernels::gemv_i8w_variant(8, 5120, 248320));
  std::printf("gemm_sm_names_test OK: %zu rows, %zu binaries and %zu consumer builds, the block builds exactly these\n",
              rows, want.size(), want_c.size());
  return 0;
}
