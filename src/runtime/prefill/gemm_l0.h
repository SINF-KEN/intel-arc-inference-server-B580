#pragma once
#include <cstdint>

#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm.h"     // GemmBatch
#include "runtime/prefill/kernels.h"

namespace runtime {
struct PrefillScratch;
}

namespace runtime::prefill {

inline constexpr uint32_t kPfGemmTile = 256;
inline uint32_t pad256(uint32_t v) { return (v + kPfGemmTile - 1) / kPfGemmTile * kPfGemmTile; }
// The most rows a GEMM runs as pf_gemm_small (pf_small_tile).
inline constexpr uint32_t kPfSmallMaxRows = 1024;

// The pf_gemm_small tile (src/kernels/prefill/pf_gemm_small.cl) an untransposed,
// unbatched GEMM of M rows binds - NA 8-row blocks x NB 16-column atoms a sub-group, SN sub-groups
// a work-group - or null: pf_gemm's 256 x 256 tile. pf_gemm gives a 1024-column slab 4 to 16
// work-groups up to 1024 rows, each walking a whole tile, so a short chunk paid a full chunk's
// GEMM time; the small tiles spread the rows that exist over every core. Bit-identical output
// (the same DPAS chain per accumulator), so the choice is speed only - tools/probe/
// probe_small_chunk.cc's measurement on Qwen3.8's linears. `max_rows` lowers the cut for a caller whose
// pf_gemm wins sooner (LFM3's bf16 linears over their whole N).
struct PfSmallTile {
  uint32_t na, nb, sn;
  uint32_t rows() const { return 8 * na; }         // the rows a sub-group (and a work-group) owns
  uint32_t cols() const { return 16 * nb * sn; }   // the columns a work-group owns
};
const PfSmallTile* pf_small_tile(uint32_t M, uint32_t max_rows = kPfSmallMaxRows)
  pre(max_rows <= kPfSmallMaxRows);

// The pf_gemm_q4 tile (src/kernels/prefill/pf_gemm_q4.cl) an int4 linear of M rows
// runs as - pf_gemm_small reading the int4 words and converting them in registers, one launch over
// the weight's whole N, no bf16 slab - or null: the slab walk (pf_dequant_slab, then gemm_l0, per
// 1024 columns). `silu`: gate||up's fused epilogue (paired atoms, NB even, or paired NB1
// sub-groups exchanging gate bf16 through SLM at 193-320 rows). The slab's dequant costs the same
// whatever the rows; the fused kernel converts each weight once per row tile,
// so it wins for few rows only. Bit-identical to the slab walk (the same conversion, the same
// DPAS chain per accumulator), so the choice is speed only - tools/probe/probe_fused_small.cc.
inline const PfSmallTile* pf_q4_tile(uint32_t M, bool silu) {
  // The plain linears take A4_B1_S1 to 32 rows and A8_B1_S2 to 384 (a 64-row
  // tile a sub-group: the conversion repeats once per 64 rows),
  // gate||up's SiLU form A1_B2_S4 to 8 rows and A4_B2_S1 to 192.
  static constexpr PfSmallTile kPlainTo32{4, 1, 1}, kPlain{8, 1, 2}, kSiluTo8{1, 2, 4}, kSilu{4, 2, 1};
  // 193-320 rows: paired A8_B1_S4 sub-groups exchange gate bf16 in
  // SLM, then up folds SiLU into the output, all in one launch, bitwise.
  static constexpr PfSmallTile kSiluSlm{8, 1, 4};
  if (M == 0) return nullptr;
  if (silu) {
    if (M > kPfQ4SiluMaxRows) return nullptr;
    if (M > 192) return &kSiluSlm;
    return M <= 8 ? &kSiluTo8 : &kSilu;
  }
  if (M > kPfQ4MaxRows) return nullptr;
  return M <= 32 ? &kPlainTo32 : &kPlain;
}

// One int4 linear through pf_gemm_q4 at tile `t`: C [pad(M, 8 NA)][N] (fp32 at pitch ldc, or
// with `silu` bf16 x [..][N / 2] at pitch ldc = ldx) = A [M][K] (pitch lda) x the weight
// (`qw` / `scales` in loader layout `layout`: 0 GPTQ-native with its f16 scales, 1 tiled with
// them inside). Rows [M, pad(M, 8 NA)) are computed and never read - the caller's buffers hold
// them. With SiLU and NB1, adjacent gate/up sub-groups exchange gate bf16 through SLM in one
// launch (A8, S2/S4, layout 0), then up writes the same final bf16 x as the paired epilogue.
// N % t.cols(), K % 64 and the 2D block-IO rules are its contract: callers pass shapes from the model's descriptor
// and buffers from the scratch planner, so a violation is a bug, not an input.
void gemm_q4(Context& cx, KernelCache& kc, const PfSmallTile& t, uint32_t layout, bool silu, uint32_t M,
             uint32_t K, uint32_t N, const uint16_t* A, uint32_t lda, const void* qw, const void* scales,
             void* C, uint32_t ldc)
  pre(M > 0 && N > 0)
  pre(layout == 0 || layout == 1)
  pre(layout == 1 || scales != nullptr)   // a layout-0 weight carries its scales
  pre(K % 64 == 0)
  pre(N % t.cols() == 0)
  pre(lda >= K && ldc >= (silu ? N / 2 : N))
  pre((lda * 2) % 16 == 0 && (size_t(ldc) * (silu ? 2 : 4)) % 16 == 0 && (N * 4) % 16 == 0);   // 16-byte pitches

// A contiguous BF16 checkpoint matrix [N][K] into a slice of a fused
// output. The caller has space for pad256(rows) rows on both sides.
void gemm_bf16_rows(Context& cx, KernelCache& kc, uint32_t rows, uint32_t k, uint32_t n,
                     const uint16_t* x, const uint16_t* w, float* out, uint32_t pitch)
  pre(rows > 0 && k > 0 && n > 0 && k % 32 == 0 && n % 256 == 0 && pitch >= n && pitch % 4 == 0);

// Launch pf_gemm (src/kernels/prefill/pf_gemm.cl) on cx's list for the LOGICAL problem `b`.
// M is padded to 256 here; so is N when transB (the untransposed shapes, a 1024-column slab
// and P·V's N = 256, are already multiples). The padded rows and columns are computed and
// never read -- the CALLER guarantees they lie inside its buffers.
// Its contract is every 2D block-IO rule the kernel header states: K % 32, 64-byte bases (per batch),
// 16-byte pitches, leading dimensions that cover the matrix. An untransposed L = 1 problem whose
// M has a pf_small_tile runs pf_gemm_small instead, over pad(M, 8 NA) rows only.
// `raster` (untransposed only): pf_gemm_T0_R, the work-groups numbered N-fastest -
// the same tiles, bit-identical; linear_l0's walk takes it for chunks wider than 2048 rows.
// `bf16_c`: C holds bf16 (rne of each fp32 sum; `ldc` in bf16 elements) - pf_gemm_T0_B16, an untransposed
// L = 1 problem of more than kPfSmallMaxRows rows only (Qwen3.8's qkv||z, linear_l0's `bf16_out`).
// `small_max`: pf_small_tile's `max_rows`.
void gemm_l0(Context& cx, KernelCache& kc, const GemmBatch& b, const uint16_t* A,
             const uint16_t* B, float* C, bool transB, bool raster = false, bool bf16_c = false,
             uint32_t small_max = kPfSmallMaxRows)
  pre(b.M > 0 && b.N > 0 && b.L > 0)
  pre(!bf16_c || (!transB && b.L == 1 && b.M > kPfSmallMaxRows))
  pre(!(raster && transB))   // the N-fastest order is built untransposed only
  pre(b.K >= 32 && b.K % 32 == 0)
  pre(b.lda >= b.K)
  pre((b.lda * 2) % 16 == 0 && (b.ldb * 2) % 16 == 0 && (b.ldc * (bf16_c ? 2 : 4)) % 16 == 0);   // 16-byte pitches

// The same GEMM with `pf_silu_mul`'s chain fused into the
// epilogue. `b` describes ONE 1024-column slab of gate||up (L = 1, B is [K][N]),
// `X` is the x row base for that slab -- x + n0/2, since a 32-column gate||up
// block becomes 16 x columns -- and `ldx` is the whole x row pitch (17408), NOT
// the slab's. `b.ldc` is ignored: no fp32 C exists. The slab's GLOBAL column
// base must be a multiple of 32 or the gate/up parity the kernel assumes flips;
// `linear_l0_silu` walks 1024-column slabs; LFM3 passes gate||up's whole N in one. `raster` and `small_max` as
// gemm_l0's.
void gemm_l0_silu(Context& cx, KernelCache& kc, const GemmBatch& b, const uint16_t* A,
                  const uint16_t* B, uint16_t* X, uint32_t ldx, bool raster = false,
                  uint32_t small_max = kPfSmallMaxRows)
  pre(b.M > 0 && b.N > 0)
  pre(b.L == 1)   // one gate||up slab
  pre(b.K >= 32 && b.K % 32 == 0)
  pre(b.N % kPfGemmTile == 0)
  pre(b.lda >= b.K && b.ldb >= b.N)
  // Two columns of C collapse into one of x, so the slab covers N/2 x columns
  // and the row pitch must reach past them; the caller passes the WHOLE row.
  pre(ldx >= b.N / 2)
  pre((b.lda * 2) % 16 == 0 && (b.ldb * 2) % 16 == 0 && (size_t(ldx) * 2) % 16 == 0);   // 16-byte pitches

// a bf16 GEMV weight in gemv_bf16's tiled layout, N rows of K (a MoE router, the
// GDN a||b), as a dense GEMM. route_slab launches pf_route_slab: the weight re-laid into `slab`, bf16 [K][P],
// P = kernels::pf_route_slab_pitch(N), columns past N zero. tiled_slab is that slab per weight, made on the first
// call (on cx's list, no host wait) and kept in the scratch for the session (runtime::route_slab_bytes counts it;
// Engine::prepare_prefill makes every one before the first chunk). tiled_gemm runs C rows of A [C][K] against a
// slab into out fp32 [rows][P] at pitch P - rows pad256(C), or the short-chunk tile's: the caller's buffers hold
// them; rows >= C and columns >= N are computed and never read.
void route_slab(Context& cx, KernelCache& kc, const void* w, uint32_t N, uint32_t K, uint16_t* slab)
  pre(K % 8 == 0);   // whole 8-k groups
const uint16_t* tiled_slab(Context& cx, KernelCache& kc, PrefillScratch& s, const void* w, uint32_t N, uint32_t K);
void tiled_gemm(Context& cx, KernelCache& kc, const uint16_t* slab, uint32_t N, uint32_t K, const uint16_t* A,
                uint32_t C, float* out);

}  // namespace runtime::prefill
