// Every binary the DFlash lists bind (kernels::dflash::draft_variants, every drafter form x head form x both drafter
// versions) is compiled, and every row of the DFlash kernel table (kernels::dflash::kVariants) is bound by a drafter's
// lists. Also: kernels::dflash::kQwen38 - the shapes the names spell - is z-lab/Qwen3.8-27B-DFlash2's config beside
// Qwen3.8. Host only (names, no device).
//
//   dflash_variant_names_test <config.json>
#include <algorithm>
#include <array>
#include <cstdio>
#include <fstream>
#include <set>
#include <sstream>
#include <string>
#include <vector>

#include "check.h"
#include "kernel_manifest.h"
#include "common/json.h"
#include "kernels/dflash_kernels.h"
#include "model/dflash.h"
#include "model/model_desc.h"
#include "runtime/gemv_kind.h"

int main(int argc, char** argv) {
  namespace kd = kernels::dflash;
  const runtime::CaptureOptions defaults;
  CHECK_EQ(defaults.dflash_attn_heads, 1u);
  CHECK_EQ(defaults.dflash_attn_rows, 4u);
  CHECK(defaults.dflash_attn_dpas);
  CHECK_EQ(defaults.dflash_attn_ks, 2u);
  const auto default_names = kd::draft_variants(true, 1u, true, kernels::LinearKind::SmallM, kernels::LinearKind::SmallM);
  CHECK(std::find(default_names.begin(), default_names.end(), kd::attn_variant(kd::kQwen38, 1, 4)) != default_names.end());
  CHECK(argc == 2);
  std::ifstream f(argv[1]);
  std::stringstream ss;
  ss << f.rdbuf();
  const model::DFlashDesc d = model::dflash_desc_from_config(common::json::parse(ss.str()));
  const kd::Shape& s = kd::kQwen38;
  CHECK(d.hidden == s.H && d.inter == s.I && d.q_heads == s.NH && d.kv_heads == s.NKV && d.head_dim == s.HD);
  CHECK(d.max_window() == s.win && s.ring == s.win && d.conv_group == s.group && d.conv_taps == s.ctaps);
  CHECK(d.sel_rank == s.rank && d.vocab == s.vocab && model::qwen38().vocab_used == s.used);
  CHECK(d.sel_top_k == kd::kTopK && d.block == kd::kM && d.taps.size() == 5);
  CHECK(s.ring % kd::kAttnPb == 0 && kd::kTopK * kd::kQs == kd::kWg && s.rank % kd::kQs == 0);

  std::set<std::string> bound;
  for (const auto& shape : {std::array<unsigned, 3>{5120, 6144, 4}, {4096, 5120, 4}, {5120, 34816, 8},
                            {17408, 5120, 4}, {25600, 5120, 8}, {5120, 2048, 8}, {5120, 1280, 16}, {5120, 256, 16}}) {
    const auto [K, N, S] = shape;
    CHECK_EQ(kd::int4_slices(K, N), S);
    const auto* t = kernels::small_m_tuning(K, N, S, 1);
    CHECK(t && kernels::gemm_sm_out_s(*t) == S);
    // the batched passes' 16 and 32 (DSpine's block of 16 shares the 16)
    CHECK((kernels::gemm_sm_built_m(*t) == std::vector<unsigned>{8, 16, 32}));
    CHECK_EQ(kd::linear_variant(2u, 8, K, N), kernels::gemm_sm_variant(8, *t));
  }
  for (const auto& [K, N, S] : {std::array<unsigned, 3>{2304, 6144, 4}, {4096, 2304, 4}, {2304, 13824, 4},
                               {6912, 2304, 4}, {2304, 576, 12}, {2304, 256, 12}, {9216, 2304, 8}, {2304, 2048, 4}}) {
    CHECK_EQ(kd::int4_slices(K, N), S);
    CHECK_EQ(K % (64 * S), 0u);
  }
  for (bool v2 : {true, false})
    for (unsigned fmt : {0u, 1u, 2u})
      for (bool int8_head : {true, false})
        for (kernels::LinearKind k : {kernels::LinearKind::SmallM, kernels::LinearKind::Gemv})   // the override
          for (const auto& [heads, rows] : {std::pair<unsigned, unsigned>{0, 0}, {1, 1}, {1, 2}, {1, 4}})
            for (const auto& v : kd::draft_variants(v2, fmt, int8_head, k, k, heads, rows))
              bound.insert(v);
  const auto* candidate = kernels::small_m_tuning(5120, 248320, 1, 1);
  CHECK(candidate && kernels::gemm_sm_built_m(*candidate) == std::vector<unsigned>{7});
  for (bool v2 : {false, true})
    for (unsigned fmt : {0u, 1u, 2u})
      for (auto k : {kernels::LinearKind::SmallM, kernels::LinearKind::Gemv})
        for (auto [bits, c] : {std::pair<unsigned, unsigned>{4, 64}, {2, 80}}) {   // 2 / 80 the default
          const auto names = kd::draft_variants(v2, fmt, true, k, k, 0, 0, true, false, 1, bits, c);
          CHECK(std::find(names.begin(), names.end(), kd::candidate_topk_variant(c)) != names.end());
          CHECK(std::find(names.begin(), names.end(), kd::rerank_variant(c)) != names.end());
          CHECK(std::find(names.begin(), names.end(), kd::topk_variant(248320, 248077)) == names.end());
          bound.insert(names.begin(), names.end());
        }
  bound.insert(kd::proj_wide_variant());   // DFlashDrafter::project_wide
  {   // the DPAS part beside the H1 / B4 reduce
    for (unsigned ks : {1u, 2u, 4u}) {
      const auto names = kd::draft_variants(true, 1u, true, kernels::LinearKind::SmallM, kernels::LinearKind::SmallM,
                                            1, 4, true, true, ks);
      CHECK(std::find(names.begin(), names.end(), kd::attn_dpas_variant(kd::kQwen38, ks)) != names.end());
      bound.insert(names.begin(), names.end());
    }
  }
  for (bool split : {false, true}) {
    const auto names = kd::seqs_variants(kd::kM, split);
    bound.insert(names.begin(), names.end());
  }
  for (unsigned M : {kd::kSeqsRowsHalf, kd::kSeqsRows}) {   // the int4 drafter's packed lists
    const auto wide = kd::seqs_variants(M, true);
    bound.insert(wide.begin(), wide.end());
  }
  {   // past four requests on one card: the pass over eight blocks in 32 rows, the rows projection over eight rings
    const auto eight = kd::seqs_variants(kd::kSeqsRows, true, kd::kQwen38, kd::kSeqsWide);
    bound.insert(eight.begin(), eight.end());
    bound.insert(kd::prep_seqs_wide_variant(kd::kM, false));
    bound.insert(kd::prep_seqs_wide_variant(kd::kM, true));
    bound.insert(kd::prep_seqs_wide_variant(kd::kSeqsRows, true));
  }
  const auto spine = kd::spine_draft_variants();   // DSpine's 16-row draft and projection lists
  bound.insert(spine.begin(), spine.end());
  int bad = 0;
  for (const std::string& v : bound)
    if (!kernel_declared(v)) {
      std::fprintf(stderr, "the DFlash lists bind %s, which no CMake line declares\n", v.c_str());
      ++bad;
    }
  // The table's rows against every drafter's lists: Qwen3.8's above, its tp halves, Flash-Next's, Qwen4-35B-A3B's,
  // Inkling's and DSpark's; the two part builds tools/probe/probe_df_attn_seqs.cc compares against are bound by name there.
  std::set<std::string> all = bound;
  for (unsigned fmt : {1u, 2u})
    for (unsigned rank : {0u, 1u})
      for (unsigned c : {64u, 80u})
        for (const auto& v : kd::tp_draft_variants(fmt, rank, 2, c)) all.insert(v);
  for (unsigned rank : {0u, 1u})   // the batched draft under tp, at 16 and 32 rows
    for (unsigned M : {kd::kSeqsRowsHalf, kd::kSeqsRows})
      for (const auto& v : kd::tp_seqs_variants(rank, M)) all.insert(v);
  all.insert(kd::prep_seqs_wide_variant(kd::kSeqsRows, true, kd::kQwen38Tp.NH));   // and past four requests its projection
  for (unsigned rank : {0u, 1u})   // DSpine's halves under tp
    for (const auto& v : kd::tp_spine_draft_variants(rank)) all.insert(v);
  for (bool int8 : {false, true})
    for (const auto& v : kd::flash_next_draft_variants(int8)) all.insert(v);
  for (const auto& v : kd::flash_next_draft_variants(true, true)) all.insert(v);
  for (const auto& v : kd::qwen4_moe_draft_variants()) all.insert(v);
  // its batched draft (several requests): the blocks packed into 8, 16 or 32 rows, or eight blocks in 32 or 64 rows
  // (DFlashCapture::draft_seqs beside the split head)
  for (unsigned M : {kd::kM, kd::kSeqsRowsHalf, kd::kSeqsRows, kd::kSeqsRowsWide})
    for (const auto& v : kd::qwen4_moe_seqs_variants(M)) all.insert(v);
  for (const auto& v : kd::seqs_variants(kd::kSeqsRows, false, kd::kQwen4Moe, kd::kSeqsWide)) all.insert(v);
  for (unsigned M : {kd::kM, kd::kSeqsRows})   // its rows projection over eight requests' rings
    all.insert(kd::prep_seqs_wide_variant(M, false, kd::kQwen4Moe.NH, kd::kQwen4Moe.H));
  // Flash-Next's batched draft under tp (its layers on card 0): the same rows and the rows projection
  for (unsigned M : {kd::kM, kd::kSeqsRowsHalf, kd::kSeqsRows, kd::kSeqsRowsWide})
    for (const auto& v : kd::seqs_variants(M, false, kd::kFlashNext)) all.insert(v);
  for (const auto& v : kd::seqs_variants(kd::kSeqsRows, false, kd::kFlashNext, kd::kSeqsWide)) all.insert(v);
  for (unsigned M : {kd::kM, kd::kSeqsRows})
    all.insert(kd::prep_seqs_wide_variant(M, false, kd::kFlashNext.NH, kd::kFlashNext.H));
  // both drafters' pass over nine to sixteen requests in 64 rows
  for (const kd::Shape* s : {&kd::kQwen4Moe, &kd::kFlashNext})
    for (const auto& v : kd::seqs_variants(kd::kSeqsRowsWide, false, *s, kd::kSeqsMost)) all.insert(v);
  // the head split by the cards' vocabulary halves under tp (Flash-Next's and Qwen4-35B-A3B's drafters): each half's
  // rerank and the merge of the two halves' lists
  for (unsigned H : {kd::kFlashNext.H, kd::kQwen4Moe.H})
    for (unsigned rank : {0u, 1u})
      all.insert(kd::rerank_half_variant(rank ? kd::kFlashNext.used - kd::kTpVocabHalf : kd::kTpVocabHalf,
                                         rank * kd::kTpVocabHalf, kd::kQwen4MoeCandidates, H));
  all.insert(kd::rerank_merge_variant());
  for (bool int4 : {false, true})
    for (const auto& v : kd::inkling_dflash2_variants(int4)) all.insert(v);
  for (const auto& v : kd::inkling_dflash2_seqs_variants()) all.insert(v);
  for (unsigned rank : {0u, 1u}) {
    all.insert(kd::inkling_tp_candidate_variant(rank));
    all.insert(kd::inkling_tp_rerank_variant(rank));
  }
  for (bool int8 : {false, true})
    for (const auto& v : kd::dspark_draft_variants(int8)) all.insert(v);
  for (const char* probe : {"df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_k4", "df_attn_M8_Q32KV8_D128_R2048_W2048_P64_dpas_g256"})
    all.insert(probe);
  // DSpine's scalar and tiled attention: the DPAS part's twins in tests/kernels/dflash_head_kernels_test.cc
  for (unsigned heads : {1u, 4u}) all.insert(kd::attn_variant(kd::kQwen38Spine, heads, 4));
  // DSpine's DPAS part in the other row-block form a shape does not bind: dflash_head_kernels_test --bench-spine-rb2's
  // sides (one card's grid-z part, a tp card's RB2 twin)
  all.insert(kd::attn_dpas_variant(kd::kQwen38Spine, kd::kSpineAttnKs));
  all.insert("df_attn_M16_Q16KV4_D128_R8192_W8192_P128_dpas_k1_g256_blk_rb2");
  for (const auto& v : kd::kVariants)
    if (!all.count(std::string(v.name))) {
      std::fprintf(stderr, "%.*s is a row of the DFlash kernel table but no drafter's list binds it\n", int(v.name.size()),
                   v.name.data());
      ++bad;
    }
  CHECK_EQ(bad, 0);
  std::printf("dflash_variant_names_test OK: %zu bound names, %zu table rows\n", bound.size(), std::size(kd::kVariants));
  return 0;
}
