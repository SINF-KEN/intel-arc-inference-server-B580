#pragma once
#include <cstddef>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/linear_kind.h"
#include "kernels/xe_cores.h"
#include "kernels/shape_suffix.h"
#include "kernels/table_text.h"

namespace kernels {
// Absolute path of the build's compiled device binaries, as compiled in; defined in the build's generated
// kernel_dir.cc, which b70_target_kernel_dir in CMake links.
const char* compiled_kernel_dir();
// The directory kernels are read from: the compiled-in path when it exists (the Docker image, a build tree),
// else <the executable's directory>/../kernels (an extracted release tarball, found through /proc/self/exe).
// resolve_kernel_dir is the lookup itself, pure apart from the two paths, so a host test drives it; kernel_dir()
// applies it to this process and throws one plain sentence naming both places when neither exists.
std::string resolve_kernel_dir(const std::string& compiled, const std::string& exe_path);
const std::string& kernel_dir();
// <dir>/<variant>.bin, or <dir>/extra_<variant>.bin where the build holds one (the end of src/kernels/CMakeLists.txt):
// the same entries and arguments, the same output bytes. B70_EXTRA_KERNELS=0 always loads <variant>.bin.
std::string variant_path(const std::string& dir, const std::string& variant);
// Absolute path of a compiled device binary by variant name: variant_path in kernel_dir().
std::string path(const std::string& variant);
// The variant to load for one use of `variant`: "<use>_<variant>" where the build holds <dir>/<use>_<variant>.bin - a
// second binary with the same entries and arguments, the same output bytes - else `variant` itself, as with
// B70_EXTRA_KERNELS=0.
std::string variant_for(const std::string& dir, const std::string& use, const std::string& variant);
std::string variant_for(const std::string& use, const std::string& variant);   // in kernel_dir()
// gemv.cl's in-work-group K split (GEMV_KSL) of a shape, at every M. A tensor parallel card's qkv||z (Qwen3.8
// 5120 x 8192 L1, Qwen3.8-Flash-Next 2560 x 8192 L0, both S 1 - gdn_step and the gated head read one slice) launches
// N / 16 = 512 sub-groups, a quarter of what the card holds; four K-slice sub-groups a column tile
// make 2,048 on the same grid. The name carries _KS<n> and the work-group is 64 x n (gemv_wg_size), so a binary built
// at another split is a missing file, not a wrong launch. add_gemv_variant (src/kernels/CMakeLists.txt) holds the same
// rule.
// Qwen4-35B-A3B's qkv||z (2048 x N L0 S1) splits K the same way in the unsplit chain's order (GEMV_KSL_ORDER,
// bitwise): _KO<n>. At one row the tp card's N 6144 (384 sub-groups) splits over 4, one card's N 12288 over 2. Up to
// 4 rows: the groups' terms take G x 4 x M x 64 B of SLM.
inline constexpr bool gemv_ksl_ordered(unsigned K, unsigned N, unsigned S, unsigned L, unsigned M) {
  return K == 2048 && (N == 6144 || N == 12288) && S == 1 && L == 0 && M <= 4;
}
inline constexpr unsigned gemv_ksl(unsigned K, unsigned N, unsigned S, unsigned L, unsigned M = 1) {
  if (gemv_ksl_ordered(K, N, S, L, M)) return N == 6144 ? 4 : 2;
  return N == 8192 && S == 1 && ((K == 5120 && L == 1) || (K == 2560 && L == 0)) ? 4 : 1;
}
inline constexpr unsigned gemv_wg_size(unsigned K, unsigned N, unsigned S, unsigned L, unsigned M = 1) {
  return 64 * gemv_ksl(K, N, S, L, M);
}
inline std::string gemv_variant(unsigned M, unsigned K, unsigned N, unsigned S, unsigned L) {
  const unsigned ksl = gemv_ksl(K, N, S, L, M);
  return "gemv_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
         "_S" + std::to_string(S) + "_L" + std::to_string(L) +
         (ksl > 1 ? (gemv_ksl_ordered(K, N, S, L, M) ? "_KO" : "_KS") + std::to_string(ksl) : "");
}
// **`gemv_bf16`'s tiling - two compile-time knobs, chosen per shape.** They are
// the kernel's `COLS_PER_WG` and `KSPLIT` (src/kernels/gemv_bf16.cl); together
// they fix the compiled variant's name, the work-group size
// (`cols * ksplit` lanes) and the grid (`N / cols` work-groups).
//
// **The choice is a function of `N` and lives here** so that the two callers
// that must agree - the runtime (src/runtime/capture.cc) and the table check
// (tests/kernels/kernel_table_test.cc) - cannot drift apart. It is not a
// project-wide invariant: tools/probe/probe_gemv.cc builds its own tiling and
// bypasses this function. That is harmless because the probe times `lm_head`
// only, at the default `{64, 1}`, which is what this function would hand it -
// but a probe row for any other shape must be routed through here first.
//
// `lm_head` (N = 248320) takes `{64, 1}`: 3880 work-groups fill the card.
//
// `a‖b` (N = 128) takes `{16, 16}` - 8 work-groups of 16 K-slice subgroups, so
// 128 hardware threads over the launch, and both halves of the
// pair earn their place: the `ksplit` is what creates the threads and the
// `cols` is what spreads them over eight Xe-cores rather than one.
//
// **`ksplit > 1` changes the summation order** (the K slices are merged by a
// fixed SLM tree - gemv_bf16.cl states the order), so a variant with it is held
// to the reference tolerance and to the golden gate, not to bit-identity.
inline constexpr unsigned kGemvBf16Cols = 64;      // 4 subgroups per work-group
inline constexpr unsigned kGemvBf16TinyCols = 16;  // 1 column tile per work-group
// kBuiltXeCores (kernels/xe_cores.h): a shape whose default grid already puts at least
// one work-group on every core is not the tiny-N case.
struct GemvBf16Tiling {
  unsigned cols;    // COLS_PER_WG: output columns per work-group
  unsigned ksplit;  // KSPLIT: subgroups splitting one tile's K, merged in SLM
};
inline constexpr GemvBf16Tiling gemv_bf16_tiling(unsigned N) {
  return N / kGemvBf16Cols >= kBuiltXeCores ? GemvBf16Tiling{kGemvBf16Cols, 1}
                                             : GemvBf16Tiling{kGemvBf16TinyCols, 16};
}
// Both suffixes are empty at the default tiling, so `{64, 1}` names the
// plain binaries. `_S` is `gemv.cl`'s letter for a
// split-K width and means the same thing here, one level down (in a work-group
// rather than across them).
// `_RG`: the ROWG build - groups of M rows on grid dimension 0, the column work-groups on dimension 1.
inline std::string gemv_bf16_variant(unsigned M, unsigned K, unsigned N, GemvBf16Tiling t, bool rowg = false) {
  return "gemv_bf16_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N) +
         (t.cols == kGemvBf16Cols ? "" : "_C" + std::to_string(t.cols)) +
         (t.ksplit == 1 ? "" : "_S" + std::to_string(t.ksplit)) + (rowg ? "_RG" : "");
}

// the int8 `lm_head` GEMV (src/kernels/gemv_i8w.cl). One tiling, gemv_bf16's
// lm_head one: 64 columns (four 16-lane subgroups) per work-group, no K split, grid
// N / 64. Its binaries exist for the lm_head shape only, at M = 1 (decode, prefill's
// step_head, the MTP draft) and M = 2..4 (the MTP verify lists).
inline constexpr unsigned kGemvI8wCols = 64;
inline std::string gemv_i8w_variant(unsigned M, unsigned K, unsigned N) {
  return "gemv_i8w_M" + std::to_string(M) + "_K" + std::to_string(K) + "_N" + std::to_string(N);
}

// ---- the small-M GEMM (src/kernels/gemm_sm.cl) ------------------------------------
//
// Which kernel a linear at M rows binds is `runtime::gemv_kind(M)` (runtime/gemv_kind.h): `Gemv`
// at M = 1 - the gemv / gemv_i8w binaries -, `SmallM` at M >= 2. `SmallM` binds
// gemm_sm / gemm_sm_i8w when the shape has a row in `kSmallMTuning` and gemv / gemv_i8w otherwise
// (the models the small-M tuning does not cover keep their M-row GEMVs). The
// DFlash drafter's int8 linears (block of 8) and its draft heads (7 rows), and Qwen3.8-Flash-Next's own capture
// (its verify lists' M = 2..4) bind gemm_sm too.
// LinearKind and the rule kernels::gemv_kind(M) are in kernels/linear_kind.h (no kernel-directory dependency).

// One row per weight shape: THE source of truth for its gemm_sm variant at every M (
// property R needs the same row block, group order, S and work-group shape at every M >= 2 - the
// table has no M column, so it cannot vary by M). `layout` 0 / 1 int4 (gemv's S and layout, the
// key), 2 int8 (gemv_i8w's: S 1). The knobs are gemm_sm.cl's:
//   wg      the in-work-group split-K (2 column x 8 K-slice sub-groups, SLM reduction). It writes
//           ONE slice (gemm_sm_out_s): where gemv's S is already 1 no consumer changes; gate||up's
//           consumer (prep_silu_mul, SILU_S baked) is bound at its _S1 build instead (capture.cc mlp(),
//           kernels::gemm_sm_silu_variant) - "another S with the consumer variant it needs". No other consumer may
//           change S.
//   magic   the magic-exponent dequant (bit-identical output to the shift form; speed only). Layout 3:
//           the codes as 1 + c / 4 and the offset after the DPAS - another rounding, f32-judged.
//   grf256  the variant's ocloc line carries -cl-intel-256-GRF-per-thread.
//   blk2d   layout 0: the 2D block weight read, copied from gemv's production cell of the shape.
//   ordered the in-work-group split-K in the grid split's order (gemm_sm.cl SPLITK 2: wg's 2 x wg_ksl sub-groups,
//           each group's DPAS sum stored and added in group order): bitwise the grid form at its S, for a narrow
//           shape's few work-groups (a tp card's halves).
// src/kernels/CMakeLists.txt builds exactly these rows
// (gemm_sm_names_test holds the two together).
// The M a row is built at (`mset`): the CMake block builds exactly these (gemm_sm_built_m).
enum : unsigned char { kSmAll = 0, kSmVerify4 = 1, kSmDraft8 = 2, kSmDraft7 = 3, kSmVerify8 = 4, kSmDraft8W = 5,
                       kSmDraft7W = 6, kSmVerify16 = 7, kSmWide16 = 8, kSmRows16 = 9, kSmVerify8D31 = 10,
                       kSmTpRows = 11, kSmTpWide32 = 12, kSmPool = 13,
                       kSmTpPool = 14, kSmVerify16Pool = 15, kSmDraft8W16 = 16, kSmDraft7W15 = 17,
                       kSmRows16Pool = 18, kSmVerify8Pool = 19, kSmWide16W64 = 20, kSmDraft8W64 = 21, kSmVerify8D63 = 22,
                       kSmVerify16PoolW32 = 23, kSmDraft7W63 = 24, kSmVerify16PoolW64 = 25,
                       kSmTpPoolW64 = 26 };
// an int4 row's gemm_sm_wide shape past 16 rows (src/kernels/gemm_sm_wide.cl):
// kWideRc32 - row chunks of 32 a sub-group, a weight prefetch one group ahead, 256 GRF; kWideSwap - one sub-group for
// every row, the prefetch two groups ahead, 128 GRF. The 64-row list: kWideRc32U - kWideRc32 with the K walk unrolled
// by 2 and the scale row by a block read; kWideRc32H - that at 128 GRF with half the A operands held at a time (eight
// threads a vector engine; it loses on the N = 5120 shapes, whose 2,560 sub-groups then run as 1.25 waves).
enum : unsigned char { kWideNone = 0, kWideRc32 = 1, kWideSwap = 2, kWideRc32U = 3, kWideRc32H = 4 };
struct SmallMTuning {
  unsigned K, N, S, layout;
  bool wg, magic, grf256, blk2d;
  // kSmAll: M 2..8 and 16; kSmVerify4: 2..4; kSmDraft8: 8 (the DFlash drafter's block); kSmDraft7: 7 (its draft head);
  // kSmVerify8: 2..8 (a TP card's verify rows with a DFlash drafter). kSmAll also 32 and 64.
  // kSmVerify16: 2..8 and 16 (Qwen3.8-Flash-Next's verify lists, its 8-row DFlash verify lists and its 16-row lookup
  // verify). kSmWide16: 1..8 and 16 (a qwen4_exp tp card's every list: the plain step, the verify lists, the 8-row
  // DFlash verify lists and its 16-row lookup verify, so a row's bits do not depend on the list that computes it).
  // kSmWide16W64: kSmWide16's, 32 and 64 (Flash-Next's and q4m's card: also its 32- and 64-row lists over eight and
  // sixteen requests).
  // kSmDraft8W / kSmDraft7W: the drafter's 8 / 7 and its batched pass of four blocks, 32 / 31; kSmDraft8W16 /
  // kSmDraft7W15: also DSpine's 16-row block and the batched pass's 16 rows / their candidate head's 15 (Qwen3.8-27B's
  // drafter rows).
  // kSmRows16: 2..16 (Inkling's verify rows and its row steps of several requests).
  // kSmVerify8D31: 2..8 and 31 (Inkling's and q4m's 2-bit candidate head: the verify rows and the batched draft's four
  // heads). kSmDraft8W64 / kSmVerify8D63: q4m's drafter rows at 8, 16, 32 and 64 and its candidate head at 2..8, 15, 31
  // and 63 (the batched passes of up to four blocks in 16 rows and of eight blocks across a tp card's eight requests).
  // kSmDraft7W63: 7, 15, 31 and 63 (Flash-Next's 2-bit candidate head: the draft rows and the batched passes' heads).
  // kSmTpRows: 2..8, 16 and 32 (a tp card's verify rows and its row steps of 16 and 32 rows across requests).
  // kSmTpWide32: 32 (a tp card's 32-row step alone, kernels::tp_gate_up_s).
  // kSmPool: kSmAll's and 1 (Qwen3.8's linears and head: a several-request server's plain step binds the row lists'
  // form, so a row's bits do not depend on the list that computes it); kSmTpPool: kSmTpRows' and 1 (the same on a
  // tp card); kSmVerify16Pool: kSmVerify16's and 1 (the qwen4_exp shape sets' one-card plain step, the same);
  // kSmVerify16PoolW32: kSmVerify16Pool's and 32 (q4m's one-card 32-row list over five to eight requests, Flash-Next's
  // tp card's head half at its 32-row list); kSmVerify16PoolW64 / kSmTpPoolW64: kSmVerify16PoolW32's / kSmTpPool's and
  // 64 (Flash-Next's / q4m's tp card's head half at its 64-row list);
  // kSmRows16Pool / kSmVerify8Pool: kSmRows16's / kSmVerify8's and 1 (Inkling's one-card plain step, the same).
  unsigned char mset = kSmAll;
  // from this M on the variant carries 256 GRF (0: never; grf256 already means every M). GRF changes who
  // holds a value, not the value, so it is the one knob that may vary with M (property R).
  unsigned g256_from = 0;
  // the gemm_sm_wide shape at 32 and at 64 rows (kWideNone: gemm_sm, which spills there). Same arguments,
  // output, grid and per-row arithmetic as gemm_sm, so every row is bitwise gemm_sm's at 16 rows (property R).
  unsigned char wide_32 = kWideNone, wide_64 = kWideNone;
  // wg's K-slice sub-groups a work-group (gemm_sm.cl WG_KSL; 8 the default, any other in the name: _wg<n>).
  unsigned char wg_ksl = 8;
  bool ordered = false;   // _ko[<n>]: SPLITK 2 at wg_ksl K sub-groups
  // ordered and the 2D read up to this M alone (0: at every M); past it the grid form with the plain read. Both walk
  // each column's k-groups in one chain, so the rows are bitwise either way (property R), but the work-group and grid
  // then depend on M (gemm_sm_cols(M, t))
  unsigned char ordered_to = 0;
  // gemm_sm's thread shape and load path at M <= 16 (gemm_sm.cl COLS_SG, NT, WPF, XA2D; gemm_sm_wide past 16 keeps its
  // own): cols_sg the column sub-groups a work-group (0: the form's 4 / 2), nt the 16-column tiles a sub-group, wpf the
  // next group's tiles read one iteration ahead, xa2d the rows by 2D block reads. Each keeps every column's chain and
  // order, so a row with them is bitwise the row without (tools/probe/probe_gemv --sm-arms). _c<n>, _t<n>, _pf, _xa
  unsigned char cols_sg = 0, nt = 1;
  bool wpf = false, xa2d = false;
};
inline constexpr SmallMTuning kSmallMTuning[] = {
    // Inkling's row-scale int8 projections. Its K=2304 does not divide the
    // eight-way in-work-group split, so these use the unsplit variant.
    {2304, 3072, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 1024, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 384, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 64, 1, 2, false, false, false, false, kSmVerify8},
    {2304, 200064, 1, 2, false, false, false, false, kSmRows16Pool},   // the head (9..16: several requests' rows)
    {3072, 2304, 1, 2, true, false, false, false, kSmRows16Pool},    // o_proj
    {2304, 200064, 1, 3, false, true, false, false, kSmVerify8D31, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // the head's 2-bit candidate pass
                                                                   // (magic: 1 + c / 4 dequant); the batched draft's
                                                                   // 31 rows at 256 GRF
    {2304, 100032, 1, 3, false, true, false, false, kSmDraft7W, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // its half rows on a `--parallel tp` card (draft,
                                                                       // and the batched draft's 31)
    {2304, 512, 1, 2, false, false, false, false, kSmVerify8Pool},   // and the exact rescore (the full head's knobs)
    {1536, 2304, 1, 2, true, false, false, false, kSmRows16},    // o_proj on a `--parallel tp` card (its 12 heads)
    // Inkling's DFlash 2 drafter's int8 linears - the block's q||k||v, o, gate||up, down, the conv
    // kernel projections and the selector's at 8 rows (kSmDraft8), the context's fc and k||v at 2..16 (a
    // several-request step's rows; kSmRows16); the
    // in-work-group K split at each shape's slice count (the K sum in other order, f32-judged)
    {2304, 6144, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {4096, 2304, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 4},
    {2304, 13824, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {6912, 2304, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {2304, 576, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {2304, 256, 1, 2, true, false, false, false, kSmDraft8, 0, kWideNone, kWideNone, 12},
    {9216, 2304, 1, 2, true, false, false, false, kSmRows16, 0, kWideNone, kWideNone, 16},
    {2304, 2048, 1, 2, true, false, false, false, kSmRows16, 0, kWideNone, kWideNone, 12},
    // The DFlash drafters' int4 rows at 8 rows take, a shape, the fastest bitwise form
    // (2D-read rows xa2d, the tiles a group ahead wpf, cols_sg, nt), or the plain row.
    // the packed int4 g64 drafter (layout 1) at the same sites, each at kernels::dflash::int4_slices' S (the
    // split prep / selector folds); magic dequant (bit-identical to the shift form); also at the batched draft's 32 rows
    // by gemm_sm_wide's row chunk (gemm_sm spills there at 128 GRF)
    {2304, 6144, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {4096, 2304, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {2304, 13824, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32},
    {6912, 2304, 4, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {2304, 576, 12, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {2304, 256, 12, 1, false, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {9216, 2304, 8, 1, false, true, false, false, kSmRows16},
    {2304, 2048, 4, 1, false, true, false, false, kSmRows16},
    // Qwen3.8-Flash-Next's DFlash 2 drafter, the packed int4 g64 form (layout 1) at its block's 8 rows - q||k||v, o,
    // gate||up, down, the conv kernel projections, the selector's, fc over the five taps and the context's k||v - each
    // the in-work-group split-K writing one slice (df_prep / df_select then read plain rows: no FOLD build at these
    // shapes), magic dequant; the target head's 2-bit candidate pass at the 7 draft rows. Beside several requests the
    // draft list's rows also at the batched passes' 16, 32 and 64 rows (32 and 64 by gemm_sm_wide's row chunk, as
    // Qwen4-35B-A3B's drafter rows), fc at the rows projection's 32, the candidate head at 15, 31 and 63
    {2560, 6144, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {4096, 2560, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, true, true},
    {2560, 15360, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {7680, 2560, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2560, 640, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {2560, 256, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {12800, 2560, 1, 1, true, true, false, false, kSmDraft8W, 0, kWideRc32},
    {2560, 2048, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2560, 248320, 1, 3, false, true, false, false, kSmDraft7W63, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},
    {2560, 124160, 1, 3, false, true, false, false, kSmDraft7, 0, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},     // its half on a `--parallel tp` card
    // Qwen4-35B-A3B's DFlash 2 drafter loaded as int8 (its bf16 release quantised at load) at its block's 8 rows -
    // q||k||v, o, gate||up, down, fc over the five taps and the selector's; the in-work-group split-K, as z-lab's
    // drafter's int8 rows (its conv kernel projections and the context's k||v are 2048 x 512: the K 2048 rescore row below)
    {2048, 2560, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 12288, 1, 2, true, false, false, false, kSmDraft8},
    {6144, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {10240, 2048, 1, 2, true, false, false, false, kSmDraft8},
    {2048, 256, 1, 2, true, false, false, false, kSmDraft8},
    // its packed int4 g64 export (urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound, layout 1) at the same 8 rows - the
    // same sites plus the conv kernel projections' and the context's 2048 x 512 - each the in-work-group split-K writing
    // one slice (the plain df_prep / df_select read them), magic dequant: Flash-Next's int4 drafter rows' form; the
    // draft list's also at the batched pass's 32 rows (four requests' blocks) by gemm_sm_wide's row chunk
    {2048, 2560, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2048, 2048, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    {2048, 12288, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 0, 1, false, true},
    {6144, 2048, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32},
    // fc also at the rows projection's 32 rows (several requests' commits in one list)
    {10240, 2048, 1, 1, true, true, false, false, kSmDraft8W, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, true, false},
    {2048, 256, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 1, 1, true, true},
    {2048, 512, 1, 1, true, true, false, false, kSmDraft8W64, 0, kWideRc32, kWideRc32, 8, false, 0, 1, 1, true, true},
    // Qwen3.8
    // (g256_from 32: at 32 rows gemm_sm spills at 128 GRF; the int4
    // rows take gemm_sm_wide at 32 and 64 rows instead)
    {5120, 16384, 1, 1, false, true, false, false, kSmPool, 0, kWideRc32, kWideRc32H},  // qkv||z      48 layers
    {6144, 5120, 4, 0, false, true, false, true, kSmPool, 0, kWideSwap, kWideRc32U},    // out_proj, o_proj
    {5120, 14336, 2, 0, false, true, false, true, kSmPool, 0, kWideRc32, kWideRc32H},   // q||k||v
    {5120, 34816, 8, 0, true, true, false, true, kSmPool, 0, kWideRc32, kWideRc32H},    // gate||up (2x8 work-group: one
                                                                                   // slice, SiLU at S 1; the 2D read)
    {17408, 5120, 4, 0, false, true, false, true, kSmPool, 0, kWideRc32, kWideRc32U},   // down
    {5120, 248320, 1, 2, true, false, false, false, kSmPool, 32},  // the int8 lm_head (gemm_sm_i8w at 32 and 64 too)
    // hidden 2048 (Qwen4-35B-A3B, q4m): its q||gate||k||v and heads at its verify lists' M - gemv's S / layout,
    // magic dequant; at 32 / 64 rows the int4 row takes gemm_sm_wide with the arms of Qwen3.8's row
    // of the same form, the head 256 GRF from 32 rows; also at M = 1 (kSmPool: the one-card plain step's)
    {2048, 9216, 2, 0, false, true, false, false, kSmPool, 0, kWideRc32, kWideRc32H},   // q||gate||k||v
    {2048, 248320, 1, 2, false, false, false, false, kSmPool, 32},                      // the int8 lm_head
    // the head's 2-bit candidate pass, magic dequant; the batched
    // draft's 31 rows at 256 GRF
    {2048, 248320, 1, 3, false, true, false, false, kSmVerify8D63, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},
    {2048, 124160, 1, 3, false, true, false, false, kSmDraft7, 0, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},    // its half on a `--parallel tp` card (the draft)
    {2048, 512, 1, 2, false, false, false, false, kSmVerify8},      // and the exact rescore (the full head's knobs)
    // z-lab/Qwen3.8-27B-DFlash2's int8 linears at its block's M = 8 (the draft and projection lists,
    // runtime/dflash/dflash_capture.cc) (the full head is Qwen3.8's row above, built at 7). All in-work-group split-K: the int8 form has no grid split-K, and without it a column's
    // K walk is one sub-group's (K up to 25600) - the int8-head measurement chose wg too.
    {5120, 6144, 1, 2, true, false, false, false, kSmDraft8},        // q||k||v
    {4096, 5120, 1, 2, true, false, false, false, kSmDraft8},        // o_proj
    {5120, 34816, 1, 2, true, false, false, false, kSmDraft8},       // gate||up
    {17408, 5120, 1, 2, true, false, false, false, kSmDraft8},       // down
    {25600, 5120, 1, 2, true, false, false, false, kSmDraft8},       // fc (5 taps)
    {5120, 2048, 1, 2, true, false, false, false, kSmDraft8},        // the context's k||v (the projection list)
    {5120, 1280, 1, 2, true, false, false, false, kSmDraft8},        // the conv kernel projections (DFlash 2)
    {5120, 256, 1, 2, true, false, false, false, kSmDraft8},         // the selector's projection (DFlash 2)
    // the RTN int4 g64 drafter, layout 1 and one output slice. Only the block's M 8; other lists keep
    // their existing rows. Groups stay ascending as in gemv; magic dequant is exact. Device cost gates still apply.
    {5120, 6144, 1, 1, false, true, false, false, kSmDraft8},
    {4096, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 34816, 1, 1, false, true, false, false, kSmDraft8},
    {17408, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {25600, 5120, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 2048, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 1280, 1, 1, false, true, false, false, kSmDraft8},
    {5120, 256, 1, 1, false, true, false, false, kSmDraft8},
    // grid split-K; the DF consumers fold the partials without another launch. Also at
    // the batched pass's 32 rows (four blocks), by gemm_sm_wide's row-chunk shape - every row gemm_sm's (property R).
    {5120, 6144, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 2, true, true},
    {4096, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {5120, 34816, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {17408, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 2, true, true},
    {25600, 5120, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 2, true, true},
    {5120, 2048, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {5120, 1280, 16, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {5120, 256, 16, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    // full int4 candidate head, followed by exact int8-row reranking.
    {5120, 248320, 1, 1, false, true, false, false, kSmDraft7},
    // the 2-bit candidate head (gated at the verify lists' 2..8); and
    // the batched pass's 31 head rows, 256 GRF
    {5120, 248320, 1, 3, false, true, false, false, kSmDraft7W15, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // magic
    {5120, 512, 1, 2, true, false, false, false, kSmVerify8},      // the exact rescore of the main head's
                                                                   // candidates (gated builds; the full head's knobs)
    // Qwen3.8-Flash-Next's dense int4 projections (GPTQ layout 0, model::qwen4exp's S) and its int8 head at
    // its verify lists' M = 2..4, 5..8 (the 8-row lists) and 16 (runtime/qwen4exp/qwen4exp_capture.cc) - magic dequant (bit-identical to the shift
    // form); the head the in-work-group form. Its bf16 linears (a||b, the
    // indexer, the router, the HC and the MTP head's) stay gemv_bf16. 256 GRF on qkv||z
    // (every M); q||gate||k||v and out_proj are faster at 128.
    {2560, 16384, 1, 0, false, true, true, false, kSmVerify16},      // GDN qkv||z
    {2560, 13312, 2, 0, false, true, false, false, kSmVerify16},     // QSA q||gate||k||v
    {6144, 2560, 8, 0, false, true, false, false, kSmVerify16},      // GDN out_proj, QSA o_proj (S8)
    // the qwen4_exp shape sets' (kernels::qwen4exp::kShapeSets) int4 linears that no other model's row covers, at
    // Flash-Next's lists' M and its knobs: q4d's qkv||z and out_proj / o_proj (Qwen3.8-27B's rows are layout 1 / S4),
    // q4m's (layout 0 / S1, S8); their q||gate||k||v, dense MLP and heads are Qwen3.8-27B's and the hidden-2048 rows
    {5120, 16384, 1, 0, false, true, false, false, kSmVerify16Pool},   // q4d GDN qkv||z
    {6144, 5120, 8, 0, false, true, false, false, kSmVerify16Pool},    // q4d GDN out_proj, QSA o_proj (S8)
    // q4m at 256 GRF: out_proj / o_proj at every M, qkv||z from 16 rows; q||gate||k||v (S2) is faster at 128;
    // both also at M = 1 (the one-card plain step's)
    // q4m GDN qkv||z (2D read); GDN out_proj and QSA o_proj (S8). At 32 rows (the one-card
    // list over five to eight requests) gemm_sm_wide's row chunk, as q||gate||k||v there
    {2048, 12288, 1, 0, false, true, false, true, kSmVerify16PoolW32, 16, kWideRc32},
    {4096, 2048, 8, 0, false, true, true, false, kSmVerify16PoolW32, 0, kWideRc32},
    {2560, 248320, 1, 2, true, false, false, false, kSmVerify16},    // the int8 lm_head
    // the int8 head's vocabulary half on a tp card (Flash-Next's, q4m's) at the verify lists' 2..8 and 16 rows: the
    // one-card head's knobs, and at one row (the plain step's: gemv_i8w's sum order would part every verify list's
    // logits rows from the plain step's)
    {2560, 124160, 1, 2, true, false, false, false, kSmVerify16PoolW64, 32},   // Flash-Next's also at its 32- and
                                                                             // 64-row lists, 256 GRF
    {2048, 124160, 1, 2, false, false, false, false, kSmTpPoolW64, 32},   // q4m's also at its 32- and 64-row lists
    // its tp card's halves at every row count (kSmWide16: one sum order from the plain step to the 8-row lists):
    // the one-card rows' knobs, 256 GRF on both; qkv||z at 5..8 rows the ordered split over 8 K sub-groups and the 2D
    // read at 128 GRF
    // At its 32- and 64-row lists over five to sixteen requests gemm_sm_wide's row chunk, as q4m's below.
    {2560, 8192, 1, 0, false, true, false, true, kSmWide16W64, 16, kWideRc32, kWideRc32, 8, true, 8},   // GDN qkv||z
    {2560, 6656, 2, 0, false, true, true, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // QSA q||gate||k||v
    {3072, 2560, 4, 0, true, true, false, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // GDN out_proj, QSA o_proj
    // q4m's card (Qwen4-35B-A3B under tp), its 16-row list and its drafter's 8-row lists: the 2D read and the
    // ordered in-work-group split; 256 GRF: qkv||z at every M, q||gate||k||v from 16 rows
    // At its 32- and 64-row lists the row chunk of gemm_sm_wide (property R: each row bitwise the 16-row list's; the
    // grid split at S 1 / S 2 is the ordered split's sum order), out_proj / o_proj with its send (_tp, TP_MROWS 32 /
    // 64).
    {2048, 6144, 1, 0, false, true, true, true, kSmWide16W64, 0, kWideRc32, kWideRc32, 8, true},    // q4m GDN qkv||z
    {2048, 4608, 2, 0, false, true, false, true, kSmWide16W64, 16, kWideRc32, kWideRc32, 8, true},  // q4m QSA q||gate||k||v
    {2048, 2048, 4, 0, true, true, false, true, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m GDN out_proj, QSA o_proj
    // the same lists over the W8A16 export's card (layout 4: int8 g64 GPTQ): the grid and in-work-group forms with the
    // plain read and decode (no magic dequant, 2D read or ordered split at layout 4), 256 GRF for the 16 words a
    // k-group; at 32 and 64 rows gemm_sm_wide's row chunk.
    {2048, 6144, 1, 4, false, false, true, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m int8 GDN qkv||z
    {2048, 4608, 2, 4, false, false, true, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m int8 QSA q||gate||k||v
    {2048, 2048, 4, 4, true, false, false, false, kSmWide16W64, 0, kWideRc32, kWideRc32},   // q4m int8 out_proj, o_proj (_tp)
    // a tensor-parallel card's shapes (model::tp_card_desc, the folded crossing) at its verify lists'
    // M = 2..4 - each the one-card row's knobs for the per-card cell (gemv's S / layout, magic dequant, the 2D read
    // where the one-card cell has it); gate||up at gemv's grid S 8 (its SiLU the S 8 build), the int8 head's
    // vocabulary half in the in-work-group form, as the one-card head's. Built at M = 2..8 (kSmVerify8) -
    // a DFlash drafter's verify rows.
    // Also at the row steps' 16 and 32 rows (kSmTpRows): the int4 rows by gemm_sm_wide at 32 (the form of the one-card
    // row), the head 256 GRF from 32 rows.
    {5120, 8192, 1, 1, true, true, false, false, kSmTpPool, 0, kWideRc32},   // qkv||z, a card's heads (the 2x8
                                                                     // work-group, 4,096 sub-groups for gemv's 512)
    {5120, 7168, 2, 0, false, true, false, true, kSmTpPool, 0, kWideRc32},   // q||k||v
    {5120, 17408, 8, 0, false, true, false, false, kSmTpPool, 0, kWideRc32},   // gate||up, the card's half
    // its 32-row step's gate||up in the 2x8 work-group (one slice, the SiLU's _S1 build): the grid S 8's slices are
    // 8 x 32 x 17408 fp32 a layer, written and read again
    {5120, 17408, 1, 0, true, true, false, false, kSmTpWide32, 0, kWideRc32},
    {3072, 5120, 4, 0, false, true, false, true, kSmTpPool, 0, kWideSwap},   // out_proj, o_proj: the card's K rows
    {8704, 5120, 4, 0, false, true, false, true, kSmTpPool, 0, kWideRc32},   // down
    {5120, 124160, 1, 2, true, false, false, false, kSmTpPool, 32},  // the int8 head's vocabulary half
    // the DFlash drafter's half on a TP card (kernels::dflash::kQwen38Tp) at its block's M = 8 - each the
    // one-card drafter row's knobs at the half shape (int8: the in-work-group form; int4 g64 layout 1: the grid
    // split-K the split prep folds); the candidate heads' vocabulary half at its 7 draft rows.
    {5120, 3072, 1, 2, true, false, false, false, kSmDraft8},        // q||k||v (16 q / 4 kv heads)
    {2048, 5120, 1, 2, true, false, false, false, kSmDraft8},        // o (its K rows)
    {5120, 17408, 1, 2, true, false, false, false, kSmDraft8},       // gate||up (the MLP's half)
    {8704, 5120, 1, 2, true, false, false, false, kSmDraft8},        // down (its K rows)
    {5120, 1024, 1, 2, true, false, false, false, kSmDraft8},        // the context's k||v (4 kv heads)
    // the int4 rows also at the batched pass's 32 rows (four blocks under tp), by gemm_sm_wide's row chunk, and the 2-bit
    // candidate head's half at its 31 rows at 256 GRF - the one-card batched pass's forms at the half's shapes; also at
    // DSpine's block of 16 and its candidate head's 15 rows (its halves under tp).
    {5120, 3072, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, true, true},
    {2048, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {5120, 17408, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, false, true},
    {8704, 5120, 4, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 0, 1, true, true},
    {5120, 1024, 8, 1, false, true, false, false, kSmDraft8W16, 0, kWideRc32, kWideNone, 8, false, 0, 2, 1, true, true},
    {5120, 124160, 1, 1, false, true, false, false, kSmDraft7},      // the int4 candidate head's half
    {5120, 124160, 1, 3, false, true, false, false, kSmDraft7W15, 31, kWideNone, kWideNone, 8, false, 0, 0, 1, false, true},   // the 2-bit candidate head's half
};
// The row of a shape, or null (that shape keeps gemv / gemv_i8w at every M). int8: layout 2, S 1.
inline constexpr const SmallMTuning* small_m_tuning(unsigned K, unsigned N, unsigned S, unsigned layout) {
  for (const SmallMTuning& t : kSmallMTuning)
    if (t.K == K && t.N == N && t.S == S && t.layout == layout) return &t;
  return nullptr;
}
// Every one-row target list (the plain step and verify(0), one card's or a tp card's, one sequence or a several-request
// server's slot): the shape's row where it is built at M = 1 (kSmPool, kSmTpPool), else null (gemv / gemv_i8w) - the
// row lists' form, so a row's bits do not depend on the list that computes it, and a plain greedy run's text is a
// speculative one's (gemv's out_proj / o_proj and down at one row parted a row from the 2..8-row lists' every ~10
// positions; probe_small_m m1 has them 1.017 / 1.010 a launch against gemv).
inline constexpr const SmallMTuning* pool_plain_tuning(unsigned K, unsigned N, unsigned S, unsigned layout) {
  const SmallMTuning* t = small_m_tuning(K, N, S, layout);
  return t && (t->mset == kSmPool || t->mset == kSmTpPool || t->mset == kSmVerify16Pool || t->mset == kSmRows16Pool ||
               t->mset == kSmVerify8Pool || t->mset == kSmVerify16PoolW32 || t->mset == kSmVerify16PoolW64 ||
               t->mset == kSmTpPoolW64)
             ? t
             : nullptr;
}
// The output's split-K slices (what the consumer folds): gemv's S, or 1 under wg.
inline constexpr unsigned gemm_sm_out_s(const SmallMTuning& t) { return t.wg ? 1 : t.S; }
// Work-group size and grid (N / cols, S): grid split-K 4 x 16 columns, wg and ordered 2 x 16 columns x wg_ksl (8)
// slices (ordered: grid y the S slices); cols_sg column sub-groups instead of 4 / 2, nt x 16 columns each.
// the column sub-groups a work-group of gemm_sm (not gemm_sm_wide): cols_sg, else the form's
inline constexpr unsigned gemm_sm_col_sgs(const SmallMTuning& t) {
  return t.cols_sg ? t.cols_sg : t.wg || t.ordered ? 2 : 4;
}
inline constexpr unsigned gemm_sm_wg_size(const SmallMTuning& t) {
  return 16u * gemm_sm_col_sgs(t) * (t.wg || t.ordered ? t.wg_ksl : 1u);
}
inline constexpr unsigned gemm_sm_cols(const SmallMTuning& t) { return 16u * gemm_sm_col_sgs(t) * t.nt; }
inline constexpr unsigned gemm_sm_grid_y(const SmallMTuning& t) { return t.wg ? 1 : t.S; }
// whether the row runs the ordered split / the 2D read at M (ordered_to)
inline constexpr bool gemm_sm_ordered(unsigned M, const SmallMTuning& t) {
  return t.ordered && (!t.ordered_to || M <= t.ordered_to);
}
inline constexpr bool gemm_sm_blk2d(unsigned M, const SmallMTuning& t) {
  return t.blk2d && (!t.ordered_to || M <= t.ordered_to);
}
inline constexpr unsigned char gemm_sm_wide_arm(unsigned M, const SmallMTuning& t);
// gemm_sm_wide's columns a work-group are the form's (16 x 2 or 4); gemm_sm's take cols_sg and nt
inline constexpr unsigned gemm_sm_cols(unsigned M, const SmallMTuning& t) {
  if (gemm_sm_wide_arm(M, t)) return t.wg ? 32 : 64;   // gemm_sm_wide has no ordered split (its grid split is bitwise it)
  return t.wg || gemm_sm_ordered(M, t) ? gemm_sm_cols(t) : 16u * (t.cols_sg ? t.cols_sg : 4u) * t.nt;
}
// Every row keeps the rules below or the build stops, the error naming the row (its index, K, N, S, layout) and the rule.
inline constexpr bool small_m_table_ok() {
  for (size_t i = 0; i < std::size(kSmallMTuning); ++i) {
    const SmallMTuning& t = kSmallMTuning[i];
    const auto bad = [&](const char* rule) {
      throw std::logic_error("kSmallMTuning[" + decimal(i) + "] (K " + decimal(t.K) + ", N " + decimal(t.N) + ", S " +
                             decimal(t.S) + ", layout " + decimal(t.layout) + "): " + rule);
    };
    // wg writes one slice: only where gemv's S is 1, Qwen3.8's gate||up (the SiLU has an _S1 build) or a
    // tp card's 16-row out_proj / o_proj (Flash-Next's, q4m's: its crossing sums the one slice)
    if (t.wg && t.S != 1 && !(t.layout == 0 && t.K == 5120 && t.N == 2 * 17408) &&
        !((t.layout == 0 || t.layout == 4) && (t.mset == kSmWide16 || t.mset == kSmWide16W64)))
      bad("wg writes one slice: S 1, Qwen3.8's gate||up or a tp card's 16-row out_proj / o_proj only");
    if (t.layout == 2 && (t.S != 1 || t.magic || t.blk2d)) bad("layout 2 takes S 1, no magic and no 2D read");
    if (t.blk2d && t.layout != 0) bad("the 2D read is layout 0's");
    if (t.K % 64 != 0 || (t.K / 64) % t.S != 0 || (t.wg && (t.K / 64) % t.wg_ksl != 0))
      bad("K's 64-blocks do not split evenly over S (with wg, over wg_ksl)");
    if (t.wg_ksl != 8 && (!(t.wg || t.ordered) || t.wg_ksl == 0 || 32u * t.wg_ksl > 1024))
      bad("a wg_ksl other than 8 needs wg or ordered and is 1..32");
    if (t.ordered && (t.wg || t.layout > 1 || (t.K / 64 / t.S) % t.wg_ksl != 0))
      bad("ordered is not wg, is layout 0 / 1, and splits a slice's 64-blocks evenly over wg_ksl");
    if (t.ordered_to && (!t.ordered || t.S != 1))   // the grid form past it: S 1, the same grid y
      bad("ordered_to needs ordered at S 1");
    if (t.N % gemm_sm_cols(t) != 0) bad("N is not whole work-groups of columns");
    if ((t.wide_32 || t.wide_64) && t.layout > 1 && t.layout != 4) bad("gemm_sm_wide is int4 layouts 0 / 1 and the int8 layout 4");
    if (t.layout == 4 && t.magic) bad("layout 4 has no magic dequant (DEQ)");
    // gemm_sm.cl's guards: cols_sg / nt the int4 grid and in-work-group forms, wpf layout 1; a whole work-group a WG
    if ((t.cols_sg || t.nt != 1) && ((t.layout > 1 && t.layout != 4) || t.ordered))
      bad("cols_sg / nt are the int4 grid and in-work-group forms' and layout 4's");
    if (t.wpf && (t.layout != 1 || t.ordered)) bad("wpf is layout 1's, not ordered");
    if (t.nt == 0 || gemm_sm_wg_size(t) > 1024) bad("nt is 0 or the work-group is over 1024");
  }
  return true;
}
static_assert(small_m_table_ok(), "kSmallMTuning: a row breaks gemm_sm.cl's #error guards or changes a consumer's S");
// gemm_sm_M<M>_K<K>_N<N>_S<S>_L<L>[_wg|_ko][_mg][_g256][_b2d][_c<n>][_t<n>][_pf][_xa] (int4; S the OUTPUT's slices,
// the binary's S define) / gemm_sm_i8w_M<M>_K<K>_N<N>[_wg[<ksl>]][_xa] (int8): every knob is in the name, so a table row CMake does not build is a
// missing file at capture.
// gemm_sm_wide_M<M>_K<K>_N<N>_S<S>_L<L>[_wg][_mg][_b2d]_rc32_pf1_g256 | _sw_pf2 | _rc32_u2_sb_pf1_g256 |
// _rc32_ah_u2_sb_pf1 where a row binds the wide form at M.
inline constexpr unsigned char gemm_sm_wide_arm(unsigned M, const SmallMTuning& t) {
  return M == 64 ? t.wide_64 : M == 32 ? t.wide_32 : (unsigned char)kWideNone;
}
// The 2-bit candidate head (layout 3, magic dequant) past 8 rows: its rows' DPAS(a, ones) sums - the same for every
// column - run once by the binary's gemm_sm_rowsum entry into a [K / 64][rows] table the column tiles read (gemm_sm.cl
// ROWSUM, _rs; bitwise).
inline constexpr bool gemm_sm_rowsum(unsigned M, const SmallMTuning& t) { return t.layout == 3 && t.magic && M > 8; }
inline std::string gemm_sm_variant(unsigned M, const SmallMTuning& t) {
  const std::string mk = "_M" + std::to_string(M) + "_K" + std::to_string(t.K) + "_N" + std::to_string(t.N);
  if (const unsigned char a = gemm_sm_wide_arm(M, t))
    return "gemm_sm_wide" + mk + "_S" + std::to_string(gemm_sm_out_s(t)) + "_L" + std::to_string(t.layout) +
           (t.wg ? "_wg" : "") + (t.magic ? "_mg" : "") + (t.blk2d ? "_b2d" : "") +
           (a == kWideRc32    ? "_rc32_pf1_g256"
            : a == kWideRc32U ? "_rc32_u2_sb_pf1_g256"
            : a == kWideRc32H ? "_rc32_ah_u2_sb_pf1"
                              : "_sw_pf2");
  const bool ko = gemm_sm_ordered(M, t);
  const std::string knobs = std::string(t.wg ? "_wg" : "") + (ko ? "_ko" : "") +
                            ((t.wg || ko) && t.wg_ksl != 8 ? std::to_string(t.wg_ksl) : "") +
                            (t.magic ? "_mg" : "") + (t.grf256 || (t.g256_from && M >= t.g256_from) ? "_g256" : "") +
                            (gemm_sm_blk2d(M, t) ? "_b2d" : "") +
                            (t.cols_sg ? "_c" + std::to_string(t.cols_sg) : "") +
                            (t.nt != 1 ? "_t" + std::to_string(t.nt) : "") + (t.wpf ? "_pf" : "") +
                            (t.xa2d ? "_xa" : "") + (gemm_sm_rowsum(M, t) ? "_rs" : "");
  if (t.layout == 2) return "gemm_sm_i8w" + mk + knobs;
  return "gemm_sm" + mk + "_S" + std::to_string(gemm_sm_out_s(t)) + "_L" + std::to_string(t.layout) + knobs;
}
// The M each row is built at (src/kernels/CMakeLists.txt's block; gemm_sm_names_test holds the two
// together): 2..8 and 16 for Qwen3.8's linears and head; the hidden-2048 rows at 2..8,
// Flash-Next's at its verify lists' 2..8 and 16; the DFlash drafter's linears at its block's 8 and its draft heads at 7
inline std::vector<unsigned> gemm_sm_built_m(const SmallMTuning& t) {
  switch (t.mset) {
    case kSmVerify4: return {2, 3, 4};
    case kSmVerify16: return {2, 3, 4, 5, 6, 7, 8, 16};
    case kSmVerify16Pool: return {1, 2, 3, 4, 5, 6, 7, 8, 16};
    case kSmVerify16PoolW32: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32};
    case kSmWide16: return {1, 2, 3, 4, 5, 6, 7, 8, 16};
    case kSmWide16W64: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmVerify16PoolW64: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmTpPoolW64: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmVerify8: return {2, 3, 4, 5, 6, 7, 8};
    case kSmRows16: return {2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    case kSmRows16Pool: return {1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16};
    case kSmVerify8Pool: return {1, 2, 3, 4, 5, 6, 7, 8};
    case kSmDraft8: return {8};
    case kSmDraft7: return {7};
    case kSmDraft8W: return {8, 32};
    case kSmDraft7W: return {7, 31};
    case kSmDraft8W16: return {8, 16, 32};
    case kSmDraft7W15: return {7, 15, 31};
    case kSmVerify8D31: return {2, 3, 4, 5, 6, 7, 8, 31};
    case kSmVerify8D63: return {2, 3, 4, 5, 6, 7, 8, 15, 31, 63};
    case kSmDraft8W64: return {8, 16, 32, 64};
    case kSmDraft7W63: return {7, 15, 31, 63};
    case kSmTpRows: return {2, 3, 4, 5, 6, 7, 8, 16, 32};
    case kSmTpWide32: return {32};
    case kSmPool: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
    case kSmTpPool: return {1, 2, 3, 4, 5, 6, 7, 8, 16, 32};
    default: return {2, 3, 4, 5, 6, 7, 8, 16, 32, 64};   // 32 / 64: deep verify lists
  }
}
// a build with head_gate.h's extra argument - gate 1 the full head, 2 the candidate pass's kernels.
inline std::string gated_variant(const std::string& v, unsigned gate) { return v + "_gate" + std::to_string(gate); }
inline std::string head_cand_variant(unsigned K) { return "head_cand_K" + std::to_string(K) + "_C64_NC512"; }
inline constexpr unsigned kHeadCandC = 64, kHeadCandNc = 512;   // head_cand.cl's C and NC: 8 rows x 64
inline constexpr const char* gemm_sm_entry(const SmallMTuning& t) { return t.layout == 2 ? "gemm_sm_i8w" : "gemm_sm"; }
// The entry and work-group size of the variant at M rows: gemm_sm's, or gemm_sm_wide's (the row-chunk shape's work-group
// holds M / 32 chunks of gemm_sm's); the grid is gemm_sm's at every M (gemm_sm_cols, gemm_sm_grid_y).
inline constexpr const char* gemm_sm_entry(unsigned M, const SmallMTuning& t) {
  return gemm_sm_wide_arm(M, t) ? "gemm_sm_wide" : gemm_sm_entry(t);
}
inline constexpr unsigned gemm_sm_wg_size(unsigned M, const SmallMTuning& t) {
  const unsigned char a = gemm_sm_wide_arm(M, t);
  if (a)
    return (t.wg ? 32u * t.wg_ksl : 64) *
           (a == kWideRc32 || a == kWideRc32U || a == kWideRc32H ? M / 32 : 1);
  return t.wg || gemm_sm_ordered(M, t) ? gemm_sm_wg_size(t) : 16u * (t.cols_sg ? t.cols_sg : 4u);
}
// The int4 / int8 linear a capture binds at M rows of kind `k` - the one naming rule the captures and
// the names tests share. SmallM at M = 1: the row where it is built at M = 1 (pool_plain_tuning), else gemv.
inline std::string int4_linear_variant(LinearKind k, unsigned M, unsigned K, unsigned N, unsigned S, unsigned L) {
  const SmallMTuning* t = k != LinearKind::SmallM ? nullptr : M == 1 ? pool_plain_tuning(K, N, S, L) : small_m_tuning(K, N, S, L);
  return t ? gemm_sm_variant(M, *t) : gemv_variant(M, K, N, S, L);
}
// gemm_sm's build with the residual norm's finish in the activation load (gemm_sm.cl NORM_X): one card's q||k||v at
// one row, the one site where it beats the finish + linear pair: the build normalizes x again in each work-group, an
// ALU cost that grows with the rows. The site then leaves its prep_norm_finish out: the x is bitwise
// the finish's, so a list may bind this or the pair at any M.
inline constexpr bool gemm_sm_norm_x(unsigned M, const SmallMTuning& t) {
  return M == 1 && t.K == 5120 && t.layout == 0 && t.mset == kSmPool && t.N == 14336;
}
// qkv||z's build also writes the normed x, which a||b reads next (NORM_X_OUT, _xo); one card's gate||up (the 2x8
// work-group) writes silu(g) x u in place of its slice, so the list leaves prep_silu_mul out too (SILU_OUT, _silu).
inline constexpr bool gemm_sm_norm_x_out(const SmallMTuning& t) { return t.N == 16384 || t.N == 8192; }
inline constexpr bool gemm_sm_silu_out(unsigned M, const SmallMTuning& t) {
  return gemm_sm_norm_x(M, t) && t.wg && t.N == 2 * 17408;
}
// <the row's name>_nx<G>[_xo][_silu]: G the fold's sums of squares a row (prep_res_fold's G, DecodeBuffers::kNormGroups)
inline std::string gemm_sm_norm_x_variant(unsigned M, const SmallMTuning& t, unsigned G) {
  return gemm_sm_variant(M, t) + "_nx" + std::to_string(G) + (gemm_sm_norm_x_out(t) ? "_xo" : "") +
         (gemm_sm_silu_out(M, t) ? "_silu" : "");
}
inline std::string int8_linear_variant(LinearKind k, unsigned M, unsigned K, unsigned N) {
  const SmallMTuning* t = k != LinearKind::SmallM ? nullptr : M == 1 ? pool_plain_tuning(K, N, 1, 2) : small_m_tuning(K, N, 1, 2);
  return t ? gemm_sm_variant(M, *t) : gemv_i8w_variant(M, K, N);
}

// The between-GEMV kernels (src/kernels/prep.cl). Only `prep_res_norm` varies
// in shape: `prep_silu_mul` and `prep_gated_head` have the model's dimensions
// (17408 / gate||up S=4, 48x128 / qkv||z S=1) baked into the source, so `M` is
// their whole variant space.
inline std::string prep_res_norm_variant(unsigned M, unsigned K, unsigned S_PREV) {
  return "prep_res_norm_M" + std::to_string(M) + "_K" + std::to_string(K) + "_SP" +
         std::to_string(S_PREV);
}
// **The two-stage split of `prep_res_norm`**. The runtime
// binds this pair at every one of the 129 sites; `prep_res_norm_variant` above
// still names the single-work-group kernel, which stays compiled and stays run
// by tests/kernels/prep_test.cc as the pair's reference.
//
// `G` is stage A's work-group count and therefore the number of fp32 partial
// sums-of-squares it writes; stage B's `G` is how many it folds, and the two
// MUST be the same number - the grid `runtime::DecodeBuffers::kNormGroups`
// launches, and the size `norm_sumsq` is allocated at. It is in both names for
// that reason: pairing mismatched grids names a binary that does not exist and
// throws at capture rather than reducing the wrong number of slices.
//
// `W` is stage B's own work-group count. W = G spreads the rescale pass over
// the same grid the fold uses; W = 1 is the plan's literal single-work-group
// finish and is compiled as the measurement control (src/kernels/CMakeLists.txt).
inline std::string prep_res_fold_variant(unsigned M, unsigned K, unsigned S_PREV, unsigned G) {
  return "prep_res_fold_M" + std::to_string(M) + "_K" + std::to_string(K) + "_SP" +
         std::to_string(S_PREV) + "_G" + std::to_string(G);
}
inline std::string prep_norm_finish_variant(unsigned M, unsigned K, unsigned G, unsigned W) {
  return "prep_norm_finish_M" + std::to_string(M) + "_K" + std::to_string(K) + "_G" +
         std::to_string(G) + "_W" + std::to_string(W);
}
// the MLP intermediate size is baked into prep_silu_mul (prep.cl's
// SILU_N). Qwen3.8's 17408 carries no suffix; any other
// width is a separate binary named `_I<intermediate>` (model::ModelDesc::
// intermediate_suffix() - the same rule), built with -DINTERMEDIATE=<I>.
inline std::string intermediate_suffix(unsigned I) {
  return I == 17408 ? std::string() : "_I" + std::to_string(I);
}
inline std::string prep_silu_mul_variant(unsigned M, unsigned I) {
  return "prep_silu_mul_M" + std::to_string(M) + intermediate_suffix(I);
}
// the kernels below that bake a MODEL shape their other parameters do
// not name take it as trailing arguments - hidden for embed_gather, the GDN heads
// for prep_gated_head / gdn_step*, the FA heads for the attention kernels - and
// append kernels/shape_suffix.h's suffix: empty at Qwen3.8's shapes, so no
// existing binary is renamed. The defaults are those
// reference shapes, for the kernel tests that bind Qwen3.8's binaries; the
// runtime always passes the model descriptor's.
inline std::string prep_gated_head_variant(unsigned M, unsigned gdn_k = kRefGdnKHeads,
                                           unsigned gdn_v = kRefGdnVHeads) {
  return "prep_gated_head_M" + std::to_string(M) + gdn_suffix(gdn_k, gdn_v);
}

// The GDN decode step (src/kernels/gdn_step.cl). Grid (48 heads, 4 state-column
// chunks), work-group 256; `M` is its whole variant space, every other
// dimension being the model's and baked into the source.
inline std::string gdn_step_variant(unsigned M, unsigned gdn_k = kRefGdnKHeads,
                                    unsigned gdn_v = kRefGdnVHeads) {
  return "gdn_step_M" + std::to_string(M) + gdn_suffix(gdn_k, gdn_v);
}

// The decode-attention trio (src/kernels/attn.cl), the 16 full-attention
// layers. `attn_prep` runs a grid of (28, M) - 24 q-heads then 4 kv-heads - and
// indexes the KV caches by absolute position, so `M` is its whole variant
// space. `attn_decode` (grid (4 kv-heads, max_len/BLOCK blocks)) and
// `attn_reduce` (grid (24, M)) additionally bake `MAXLEN` **and** `BLOCK`,
// because `attn_part` is strided `[24][MAXLEN/BLOCK][M][258]` and the stride
// has to be a compile-time constant; the grid itself is set at capture from
// `buffers.max_len`, which must therefore equal the `MAXLEN` of the variant
// bound to it.
//
// `BLOCK` is in the name - `attn_decode_M1_L16384_B64` - for the reason
// `prep_res_fold`'s `G` is: it is the ONE number the host and the device must
// agree on that neither can check against the other. The host's copy is
// `runtime::DecodeBuffers::kAttnBlock`, and it sizes `attn_part` and sets the
// grid; the device's is `-DATTN_BLOCK` in src/kernels/CMakeLists.txt. Putting
// it in the name turns a disagreement into "no such binary" at capture instead
// of a buffer strided one way and written another. The block cut from 256 to 64 moved
// it from 256 to 64 and is why it is a parameter at all.
// `mr`: the M-RoPE build (`_MR`, -DMROPE, mrope.h): the target's attention writer, roped at p + Control::rope_shift
// (the row table's shift with the `_ROWS` builds) - the Qwen family's images. Every binary a model with a tower binds
// for the target's layers is this one; the MTP head's (`_S1`) and the plain name are index positions.
inline std::string attn_prep_variant(unsigned M, unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads,
                                     bool mr = false) {
  return "attn_prep_M" + std::to_string(M) + fa_suffix(q, kv) + (mr ? "_MR" : "");
}
inline std::string attn_decode_variant(unsigned M, unsigned MAXLEN, unsigned BLOCK,
                                       unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attn_decode_M" + std::to_string(M) + "_L" + std::to_string(MAXLEN) + "_B" +
         std::to_string(BLOCK) + fa_suffix(q, kv);
}
inline std::string attn_reduce_variant(unsigned M, unsigned MAXLEN, unsigned BLOCK,
                                       unsigned q = kRefFaQHeads, unsigned kv = kRefFaKvHeads) {
  return "attn_reduce_M" + std::to_string(M) + "_L" + std::to_string(MAXLEN) + "_B" +
         std::to_string(BLOCK) + fa_suffix(q, kv);
}

// decode attention v2 (src/kernels/attn_v2.cl) - `attn_decode_v2`
// and `attn_reduce_v2` in ONE binary per M. No MAXLEN: the grid is (4, T) and
// `attn_part` is strided [24][T][M][258] whatever max_len is. `T` (work-groups per kv
// head, the stride target) is in the name for the reason `B` is above: the host's copy
// is `runtime::DecodeScratch::kAttnV2Blocks`, the device's `-DTGT`.
inline std::string attn_v2_variant(unsigned M, unsigned T, unsigned q = kRefFaQHeads,
                                   unsigned kv = kRefFaKvHeads) {
  return "attn_v2_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv);
}

// the MTP lists' variants (src/kernels/CMakeLists.txt, B70_MTP).
// `_Z`: prep_res_fold with ZERO_RESID (the residual starts at the fold's partials);
// `_X<stride>`: prep_norm_finish writing rows at that pitch; `_S1`: the kernel's baked
// split-K of its producer is 1 (the MTP head's bf16 linears write [M][N] directly).
inline std::string prep_res_fold_zero_variant(unsigned M, unsigned K, unsigned G) {
  return prep_res_fold_variant(M, K, 1, G) + "_Z";
}
inline std::string prep_norm_finish_strided_variant(unsigned M, unsigned K, unsigned G,
                                                    unsigned W, unsigned X) {
  return prep_norm_finish_variant(M, K, G, W) + "_X" + std::to_string(X);
}
// `_P2` (PRE_FC_PAIR) - the head's two pre-fc norms, one fold over both sources (grid 2G) and one finish
// writing both halves of the [M][2K] row (grid 2W).
inline std::string prep_res_fold_pair_variant(unsigned M, unsigned K, unsigned G) {
  return prep_res_fold_variant(M, K, 0, G) + "_P2";
}
inline std::string prep_norm_finish_pair_variant(unsigned M, unsigned K, unsigned G, unsigned W) {
  return prep_norm_finish_strided_variant(M, K, G, W, 2 * K) + "_P2";
}
// The MTP head's bf16 gate||up (SILU_S = 1), at the head's own intermediate (17408 on
// Qwen3.8).
inline std::string prep_silu_mul_s1_variant(unsigned M, unsigned I) {
  return prep_silu_mul_variant(M, I) + "_S1";
}
// the SiLU a decode list binds after gate||up, by the slices gate||up wrote - gemv's S (SILU_S baked,
// the plain build) or 1 (gemm_sm's 2x8 work-group, the _S1 build; built at M 2..8 for I 17408).
inline std::string gemm_sm_silu_variant(unsigned M, unsigned I, unsigned gate_up_s, unsigned gemv_s) {
  return gate_up_s == gemv_s ? prep_silu_mul_variant(M, I) : prep_silu_mul_s1_variant(M, I);
}
inline std::string attn_prep_s1_variant(unsigned M, unsigned q = kRefFaQHeads,
                                        unsigned kv = kRefFaKvHeads) {
  return attn_prep_variant(M, q, kv) + "_S1";
}

// `--kv-cache int8`, src/kernels/kv8.cl: the int8 KV cache's writer and
// decode reader, each the `_KV8` twin of the bf16 binary it replaces - same grid, two
// more arguments (the K and V scales). Additive: no existing binary's name or command
// line moves, and a bf16 engine binds none of these.
inline std::string attn_prep_kv8_variant(unsigned M, unsigned q = kRefFaQHeads,
                                         unsigned kv = kRefFaKvHeads, bool mr = false) {
  return attn_prep_variant(M, q, kv, mr) + "_KV8";
}
inline std::string attn_prep_s1_kv8_variant(unsigned M, unsigned q = kRefFaQHeads,
                                            unsigned kv = kRefFaKvHeads) {
  return attn_prep_s1_variant(M, q, kv) + "_KV8";
}
inline std::string attn_v2_kv8_variant(unsigned M, unsigned T, unsigned q = kRefFaQHeads,
                                       unsigned kv = kRefFaKvHeads) {
  return attn_v2_variant(M, T, q, kv) + "_KV8";
}
// src/kernels/attn_verify_dpas.cl: the verify attention on DPAS - entry
// `attn_verify_dpas` (`attn_verify_dpas_kv8` in the `_KV8` binary) - writing v2's partials, so
// the reduce stays attn_v2_variant(M, T)'s (or attn_v2_kv8_variant's) attn_reduce_v2[_kv8].
// Built at Qwen3.8's heads only (fa_suffix is empty there); M = 2..8 bf16 and int8, and M = 1 at the pool's key
// blocks (runtime/verify_attn.h, kPoolAttnBlocks: a several-request server's plain step).
// The work-groups a block's key slices run over (attn_verify_dpas.cl SLICE_WG): 2 for a tp card's 8-row line at 8
// key blocks, whose 2 kv heads x 8 blocks are 16 work-groups for the card's 32 Xe cores; the binary's second entry
// attn_verify_slice_merge(ctrl, attn_part), grid (q heads, blocks), adds the second work-group's slices to the
// partials before the reduce, so the partials are the one-work-group build's bit for bit. 1 everywhere else (one
// card's 4 kv heads x 8 blocks fill its cores).
inline constexpr unsigned attn_verify_slice_wgs(unsigned M, unsigned T, unsigned q, unsigned kv) {
  return M == 8 && T == 8 && q == 12 && kv == 2 ? 2 : 1;
}
inline std::string attn_verify_dpas_variant(unsigned M, unsigned T, bool kv8, unsigned q = kRefFaQHeads,
                                            unsigned kv = kRefFaKvHeads) {
  const unsigned sw = attn_verify_slice_wgs(M, T, q, kv);
  return "attn_verify_dpas_M" + std::to_string(M) + "_T" + std::to_string(T) + fa_suffix(q, kv) +
         (kv8 ? "_KV8" : "") + (sw > 1 ? "_SW" + std::to_string(sw) : "");
}
// A draft tree in the one-card 16-row tap list (src/kernels/tree_desc.h): the attention's and attn_prep's TREE builds,
// the same arguments as the one form's attn_verify_dpas_variant(16, 8, false) (the 8-row line in row chunks of 8, at
// runtime::kPoolAttnBlocks) / attn_prep_variant(16), which they equal on a chain. Unpaged: one sequence. The attention
// takes a sixth argument, `tfix` (attn_tree_fix_bytes), and its binary a second entry, attn_verify_tree_pv(ctrl, kv_v,
// tfix, attn_part), grid (32, 24) - the rows off the top-1 chain - launched between it and the reduce.
inline std::string attn_verify_dpas_tree_variant() { return attn_verify_dpas_variant(16, 8, false) + "_TREE"; }
// tfix at up to 8 key slices: per (24 q heads, 16 rows, 2 block slots, slice) a row's O and maximum (fp32), per (q head,
// 2 chunks, 2 row groups, 2 block slots, slice) the list tile's P (bf16 [4][8][16])
inline constexpr size_t attn_tree_fix_bytes() { return size_t(24) * 16 * 2 * 8 * (256 + 1) * 4 + size_t(24) * 8 * 8 * 1024; }
inline std::string attn_prep_tree_variant() { return attn_prep_variant(16) + "_TREE"; }
// the tree list's reduce: attn_v2_variant(16, 8)'s attn_reduce_v2 alone (no attn_decode_v2 in it)
inline std::string attn_v2_tree_variant() { return attn_v2_variant(16, 8) + "_TREE"; }
// The rows of one work-group's chunk where a list's DPAS attention runs in row chunks (attn_verify_dpas.cl, RCHUNK):
// 16 at groups of 6 heads (Qwen3.8's deep lists).
inline constexpr unsigned attn_verify_chunk_rows(unsigned, unsigned) { return 16; }
// SPEC_SLOT_STRIDE (one slot of MtpBuffers::gdn_spec, gdn_layers x 48 x 128 x 128
// floats) is baked, so a model with another GDN layer count is another binary:
// Qwen3.8's 48 carries no suffix, any other count is `_G<gdn_layers>`; the
// v-head count (in the stride too) and the k-heads follow as the GDN suffix.
// `slots` is the kernel's N_SLOTS (the ring of states row m writes into, (live + m) %
// slots): 4 carries no suffix; the 8-slot build is `_N8` (runtime::MtpBuffers::slots).
// gdn_step.cl's DEFERRED build at M rows (M = 1..8), Qwen3.8's 48 GDN layers and heads only - the
// pending rows' parity stride is baked: kGdnPendParityBytes = 48 layers x kGdnPendLayerBytes.
inline constexpr size_t gdn_pend_layer_bytes(unsigned gdn_k, unsigned gdn_v) {
  return size_t{64} * (gdn_k + gdn_v) * 128 * 2 + size_t{64} * gdn_v * 2 * 4;   // PR = 64 rows
}
inline constexpr size_t gdn_pend_parity_bytes(unsigned gdn_layers, unsigned gdn_k, unsigned gdn_v) {
  return gdn_layers * gdn_pend_layer_bytes(gdn_k, gdn_v);
}
inline constexpr size_t kGdnPendLayerBytes = gdn_pend_layer_bytes(16, 48);
inline constexpr size_t kGdnPendParityBytes = gdn_pend_parity_bytes(48, 16, 48);
static_assert(kGdnPendParityBytes == 51511296, "src/kernels/CMakeLists.txt's PEND_PAR");
static_assert(gdn_pend_parity_bytes(48, 8, 24) == 25755648, "src/kernels/CMakeLists.txt's tp card PEND_PAR");
// The shapes a DEFERRED build exists for: Qwen3.8's and a Qwen3.8 tp card's (the row steps' wide build and the flush).
inline constexpr bool gdn_defer_built(unsigned gdn_layers, unsigned gdn_k, unsigned gdn_v) {
  return (gdn_layers == 48 && gdn_k == 16 && gdn_v == 48) || (gdn_layers == 48 && gdn_k == 8 && gdn_v == 24);
}
// Those builds' state columns a work-group (gdn_step.cl GDN_COLS; grid (v-heads, 128 / columns)): 128 where 64
// columns' grid passes one wave of the 256-register file (two 256-lane work-groups an Xe core), else 64. One card's 48
// heads at 64 columns are 96 work-groups, 1.5 waves; at 128 columns they are 48, one wave. A tp
// card's 24 heads at 64 columns are 48 work-groups already.
inline constexpr unsigned gdn_defer_cols(unsigned gdn_v) { return gdn_v * 2 > 2 * kBuiltXeCores ? 128 : 64; }
static_assert(gdn_defer_cols(48) == 128 && gdn_defer_cols(24) == 64, "src/kernels/CMakeLists.txt's GDN_COLS");
inline std::string gdn_step_defer_variant(unsigned M, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads) {
  return "gdn_step_defer_M" + std::to_string(M) + (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}
// the 16-row DEFERRED build over a draft tree (gdn_step.cl, TREE): its arguments are the DEFERRED build's eight, then
// the saved states, fp32 [kTreeSlots][v-heads][128][128] (gdn_tree_scratch_bytes; every layer reuses it).
inline std::string gdn_step_tree_variant(unsigned M, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                         unsigned gdn_v = kRefGdnVHeads) {
  return gdn_step_defer_variant(M, gdn_layers, gdn_k, gdn_v) + "_TREE";
}
inline constexpr size_t gdn_tree_scratch_bytes(unsigned gdn_v) { return size_t(3) * gdn_v * 128 * 128 * 4; }
// a link of the 32- / 64-row lists' chain (gdn_step.cl, ROW0) and its scratch: the conv rows 16.. of a list,
// [48 GDN layers][48 rows][10240] bf16; the ring copy (gdn_ring_commit.cl) moves the committed ones into the ring.
// A link is the 16-row DEFERRED build's name with `_R<row0>`.
inline std::string gdn_step_chain_variant(unsigned row0, unsigned gdn_layers = 48, unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads) {
  return gdn_step_defer_variant(16, gdn_layers, gdn_k, gdn_v) + "_R" + std::to_string(row0);
}
inline constexpr size_t kGdnConvXRows = 48;
inline constexpr size_t gdn_conv_x_layer_bytes(unsigned conv_rows) { return kGdnConvXRows * conv_rows * 2; }
inline constexpr size_t kGdnConvXLayerBytes = gdn_conv_x_layer_bytes(10240);
inline std::string gdn_ring_commit_variant(unsigned conv_rows) {
  return conv_rows == 10240 ? std::string("gdn_ring_commit") : "gdn_ring_commit_C" + std::to_string(conv_rows);
}
inline std::string gdn_step_slots_variant(unsigned M, unsigned gdn_layers,
                                          unsigned gdn_k = kRefGdnKHeads,
                                          unsigned gdn_v = kRefGdnVHeads, unsigned slots = 4) {
  return "gdn_step_slots_M" + std::to_string(M) +
         (slots == 4 ? std::string() : "_N" + std::to_string(slots)) +
         (gdn_layers == 48 ? std::string() : "_G" + std::to_string(gdn_layers)) +
         gdn_suffix(gdn_k, gdn_v);
}

// The control block as the kernels see it: `runtime::Control`
// (src/runtime/control.h) indexed as a flat `uint` array. The device side gets
// these numbers from ONE place - the `CTRL_DEFINES` line in
// src/kernels/CMakeLists.txt - and this is the host mirror, checked against
// `offsetof(runtime::Control, …)` by tests/kernels/argmax_test.cc (and by the
// capture unit). Keep the three in step; a mismatch is a silently wrong token.
namespace ctrl_index {
inline constexpr unsigned kPos = 0;         // Control::pos
inline constexpr unsigned kNActive = 1;     // Control::n_active
inline constexpr unsigned kCurToken = 2;    // Control::cur_token[8]
inline constexpr unsigned kOutToken = 10;   // Control::out_token[8]
inline constexpr unsigned kDebugFlag = 18;  // Control::debug_flag
inline constexpr unsigned kGdnLive = 19;    // Control::gdn_live (SPEC_SLOTS only)
inline constexpr unsigned kGdnPend = 30;    // Control::gdn_pend (gdn_step.cl's DEFERRED build, CTRL_PEND)
inline constexpr unsigned kDraftStat = 28;  // Control::draft_stat[2] (draft_prob.cl's CTRL_DSTAT)
inline constexpr unsigned kWideCur = 32;    // Control::wide_cur[16] (the 16-row builds' CTRL_CUR)
inline constexpr unsigned kWideOut = 48;    // Control::wide_out[16] (their CTRL_OUT)
inline constexpr unsigned kDeepCur = 64;    // Control::deep_cur[64] (the 32- / 64-row builds' CTRL_CUR)
inline constexpr unsigned kDeepOut = 128;   // Control::deep_out[64] (their CTRL_OUT)
inline constexpr unsigned kTree = 64;       // Control::tree over deep_cur (the TREE builds' CTRL_TREE, tree_desc.h)
inline constexpr unsigned kRingCommit = 31; // Control::ring_commit (gdn_ring_commit.cl's CTRL_RC)
}  // namespace ctrl_index

// The token-boundary kernels (src/kernels/embed_gather.cl, argmax.cl). `M` is
// the launch grid's y extent, i.e. the tokens in flight; it appears in the name
// because the runtime asks for kernels by (kernel, M), even though these two
// generate M-independent code (M only bounds a compile-time assert).
inline std::string embed_gather_variant(unsigned M, unsigned hidden = kRefHidden) {
  return "embed_gather_M" + std::to_string(M) + hidden_suffix(hidden);
}
// VOCAB_USED (the ids the tokenizer defines) is baked: Qwen3.8's 248077 carries no
// suffix, any other count is `_V<vocab_used>`.
inline std::string argmax_stage1_variant(unsigned M, unsigned vocab_used) {
  return "argmax_stage1_M" + std::to_string(M) +
         (vocab_used == 248077 ? std::string() : "_V" + std::to_string(vocab_used));
}
// Stage 2 is a single work-group that loops m < ctrl.n_active internally: no
// variants at all, so the binary is named after the entry point.
// the 16-row list's stage 2 writes Control::wide_out and wide_cur[0] (CTRL_OUT 48, CTRL_CUR 32).
inline std::string argmax_stage2_variant(unsigned M = 1) {
  return M > 16 ? "argmax_stage2_W" + std::to_string(M) : M > 8 ? "argmax_stage2_W16" : "argmax_stage2";   // W32 / W64
}
// the draft's probability over a logits row of `rows` entries, `used` of them real ids
// (src/kernels/draft_prob.cl: draft_prob_stage1 / _stage2 in one binary, WG 256, 1024 logits per stage-1 group).
inline std::string draft_prob_variant(unsigned rows, unsigned used) {
  return "draft_prob_N" + std::to_string(rows) + "_U" + std::to_string(used);
}

// the mixture-of-experts block's three kernels (src/kernels/moe.cl) -
// moe_route, moe_gate_up, moe_down - in ONE binary per (M, shape), as prep.cl's entry
// points share theirs: `moe_M<M>_E<experts>_T<top_k>_D<hidden>_I<expert intermediate>`.
// Before them the decode list runs gemv_bf16 over the router || shared-gate rows at
// N = MoeDesc::router_n() (kernels::gemv_bf16_tiling: {16, 16} at 272).
inline std::string moe_variant(unsigned M, unsigned experts, unsigned top_k, unsigned hidden,
                               unsigned inter) {
  return "moe_M" + std::to_string(M) + "_E" + std::to_string(experts) + "_T" +
         std::to_string(top_k) + "_D" + std::to_string(hidden) + "_I" + std::to_string(inter);
}
// The two in-work-group K splits moe.cl is compiled with (its UP_KS / DN_KS, passed by
// src/kernels/CMakeLists.txt's MOE_DEFINES - the device side's one home). They fix the
// work-groups the capture sets: moe_gate_up 64 x UP_KS lanes, moe_down 16 x (top_k + 1)
// x DN_KS lanes; moe_route is one lane per expert. A host/device disagreement is a
// group-size error at capture, not a wrong sum.
inline constexpr unsigned kMoeUpKs = 4, kMoeDnKs = 2;
inline constexpr unsigned moe_gate_up_wg() { return 64 * kMoeUpKs; }
inline constexpr unsigned moe_down_wg(unsigned top_k) { return 16 * (top_k + 1) * kMoeDnKs; }
// moe_gate_up's grid x: (top_k + 1) slots x (2 I / 16 n-tiles / 4 per work-group).
inline constexpr unsigned moe_gate_up_groups(unsigned top_k, unsigned inter) {
  return (top_k + 1) * (2 * inter / 16 / 4);
}
// The route row moe_route writes and the two expert kernels read: u32 words per
// (layer, token), moe.cl's R_* defines. tests/kernels/moe_test.cc reads each by name.
namespace moe_route {
inline constexpr unsigned kWords = 32;
inline constexpr unsigned kIds = 0;          // u32 expert id of slot k, k < top_k
inline constexpr unsigned kWeights = 8;      // fp32 bits: w_k, a bf16 value
inline constexpr unsigned kSharedGate = 16;  // fp32 bits: s_b, a bf16 value
inline constexpr unsigned kProbs = 17;       // fp32 bits: p_k before renormalisation
inline constexpr unsigned kProb9 = 25;       // fp32 bits: p of rank top_k (first not taken)
}  // namespace moe_route

}  // namespace kernels
