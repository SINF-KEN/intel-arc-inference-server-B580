#include "runtime/prefill/attn.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <stdckdint.h>
#include <stdexcept>
#include <span>
#include <string>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill/fp32_operands.h"

namespace runtime::prefill {
namespace {

using attn::kHeadDim;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::prefill::attn_chunk: " + what);
}


std::atomic<int> g_mode{int(AttnMode::Flash)};   // the flash attention unless a test sets Composed
std::atomic<int> g_split{int(FlashSplit::Auto)};  // the rule unless a test sets Off / On
std::atomic<bool> g_row_invariant{false};   // set_prefill_row_invariant

// The split-K rule. The one-pass grid is ceil(C / 8)
// x kv-heads work-groups, each walking every key; the card keeps ~5 of these 96-lane 256-GRF work-groups per Xe core
// resident (32 cores), so a short chunk deep in the cache leaves most of the card idle. The split runs a work-group a
// span of kFoldSpan keys over [0, pos + C) - the walk's own spans (attn.h), so the split changes no bit of a row - and
// pf_flash_merge folds them. It is taken for C <= kSplitMaxRows (attn.h) at pos >= kSplitMinPos (shallower the split
// is slower), its partials in PrefillScratch::pf_split_buffer at any depth; larger chunks take the one-pass walk.
constexpr uint32_t kSplitMinPos = 1024;
// int8 KV: up to this many rows the split reads the int8 rows in place (no kv8_widen of pos + C rows); above it,
// kv8_widen + the raw split (its tiles convert nothing).
constexpr uint32_t kSplitInPlaceMaxRows = 64;

// Where a split chunk's spans go - PrefillScratch::pf_split_buffer: the unnormalised O [n][q-heads][c8][256], then m
// and l [n][q-heads][c8] each.
struct SplitArea {
  uint32_t n;
  float* part;
  float* ml;
};
SplitArea split_area(PrefillScratch& s, uint32_t pos, uint32_t C, uint32_t span) {
  const uint32_t q_heads = s.desc().fa_q_heads, c8 = (C + 7u) & ~7u;
  l0::Mem& m = s.pf_split_buffer();
  SplitArea a{flash_split_count(pos, C, span), m.as<float>(), nullptr};
  a.ml = a.part + size_t(a.n) * q_heads * c8 * kHeadDim;
  // the split's partials fit their scratch (planned for one sequence's deepest chunk of kSplitMaxRows rows)
  contract_assert(size_t(a.ml - a.part) + size_t(2) * a.n * q_heads * c8 <= m.size() / sizeof(float));
  return a;
}
// The merge: the spans folded into pf_o's [q-heads][rows][256] in ascending order as the walk folds them (the span-fold
// build: a row folds the spans that hold one of its keys, from its position `pos` + r and the span), grid (C, q-heads).
void launch_merge(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C, uint32_t rows,
                  const SplitArea& a) {
  const uint32_t q_heads = s.desc().fa_q_heads;
  cx.launch(kc(kernels::span_fold(kernels::pf_flash_merge_variant(q_heads, s.desc().fa_kv_heads)), "pf_flash_merge"),
            C, q_heads, 1,
            {PtrArg(a.part), PtrArg(a.ml), PtrArg(s.pf_o.ptr()), arg_val(C), arg_val(rows), arg_val(a.n), arg_val(pos),
             arg_val(kFoldSpan)});
}

// kv8.cl KV8_I8S's q scales, fp32 [C][q-heads], in pf_q past its int8 rows at the chunk cap (pf_q is
// bf16 [kC][q-heads][256], so its second half is free once q is int8).
float* kv8_q_scales(PrefillScratch& s) {
  return reinterpret_cast<float*>(s.pf_q.as<int8_t>() + size_t(s.chunk_cap()) * s.desc().fa_q_heads * kHeadDim);
}

}  // namespace

uint32_t attn_wave_from(const model::ModelDesc& d, KvCache kv, uint32_t C) {
  if (d.fa_q_heads != 24 || d.fa_kv_heads != 4) return attn_wave_from(false, C);   // Qwen3.8's walk on one card
  const auto built = [&](const std::string& walk) {
    const std::string v = kernels::span_fold(kernels::kv_paged(walk));
    return kernels::variant_for("wave", v) != v;
  };
  static const bool bf16 = built(kernels::pf_flash_attn_variant(d.fa_q_heads, d.fa_kv_heads)),
                    int8 = built(kernels::pf_flash_attn_kv8_raw_variant(d.fa_q_heads, d.fa_kv_heads));
  return attn_wave_from(kv == KvCache::Int8 ? int8 : bf16, C);
}

bool kv8_int8_scores(const model::ModelDesc& d, PrefillBackend b, uint32_t, uint32_t) {
  return b == PrefillBackend::L0Int8 && flash_fold_heads(d);
}

bool kv8_split_in_place(const model::ModelDesc& d, uint32_t pos, uint32_t C) {
  return C <= kSplitInPlaceMaxRows && flash_split_span(d, pos, C) != 0;
}

FlashSplit flash_split_mode() { return FlashSplit(g_split.load(std::memory_order_relaxed)); }

void set_flash_split_for_test(FlashSplit m) { g_split.store(int(m)); }

void set_prefill_row_invariant(bool on) { g_row_invariant.store(on); }
bool prefill_row_invariant() { return g_row_invariant.load(std::memory_order_relaxed); }

uint32_t flash_split_span(const model::ModelDesc& d, uint32_t pos, uint32_t C) {
  const FlashSplit mode = flash_split_mode();
  if (mode == FlashSplit::Off || !flash_fold_heads(d) || C > kSplitMaxRows) return 0;
  if (mode == FlashSplit::Auto && pos < kSplitMinPos) return 0;
  return kFoldSpan;   // the spans' partials have their own scratch, planned for any depth (split_area)
}

AttnMode attn_mode() { return AttnMode(g_mode.load(std::memory_order_relaxed)); }

void set_attn_mode_for_test(AttnMode m) { g_mode.store(int(m)); }

const char* attn_mode_name(AttnMode m) { return m == AttnMode::Flash ? "flash" : "composed"; }

namespace {
// One prompt-pass writer's launch: `args`, then - the _MR binary's last argument - the chunk's rotary positions when
// `rpos` is set (ChunkMedia::pos3); without it the plain binary's own arguments.
void launch_writer(Context& cx, l0::Kernel& k, uint32_t gx, uint32_t C, std::initializer_list<KernelArg> args,
                   const uint32_t* rpos) {
  std::array<KernelArg, 16> a;
  size_t n = 0;
  for (const KernelArg& x : args) a[n++] = x;
  const void* const positions = rpos;   // the argument is this pointer's address
  if (rpos) a[n++] = KernelArg{&positions, sizeof positions};
  cx.launch(k, gx, C, 1, std::span<const KernelArg>(a.data(), n));
}
}  // namespace

void attn_prep_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C, void* ctrl,
                     const float* qkv_partials, const float* fa_small, const float* rope,
                     uint16_t* kv_k, uint16_t* kv_v, const void* pages, bool kv_only, const uint32_t* rpos) {
  // grid (q-heads + kv-heads, C) - 28 work-groups per row on Qwen3.8; kv_only kv-heads.
  const uint32_t q_heads = s.desc().fa_q_heads, kv_heads = s.desc().fa_kv_heads;
  const uint32_t gx = kv_only ? kv_heads : q_heads + kv_heads;
  require(!(kv_only && rpos), "attn_prep_chunk: the head's kv-only writer keeps index positions (no rotary positions)");
  const bool mr = rpos != nullptr;   // the M-RoPE build
  auto name = [&](std::string v) { return kv_only ? kernels::kv_only(v) : v; };
  // Argument 5 is `attn_gate`, which the Q_BF16 build does not write (the gate
  // is read from `qkv_partials` by `pf_attn_gate`). Null rather than a spare
  // buffer, so a build that DID write it would fault at once instead of
  // silently filling scratch nobody reads.
  if (pages) {   // a slot's paged KV
    launch_writer(cx, kc(name(kernels::kv_paged(kernels::pf_attn_prep_q16_variant(q_heads, kv_heads, mr))),
                         "pf_attn_prep"),
                  gx, C,
                  {PtrArg(ctrl), PtrArg(qkv_partials), PtrArg(fa_small), PtrArg(rope), PtrArg(s.pf_q.ptr()),
                   PtrArg(nullptr), PtrArg(kv_k), PtrArg(kv_v), PtrArg(pages)},
                  rpos);
    return;
  }
  launch_writer(cx, kc(name(kernels::pf_attn_prep_q16_variant(q_heads, kv_heads, mr)), "pf_attn_prep"), gx, C,
                {PtrArg(ctrl), PtrArg(qkv_partials), PtrArg(fa_small), PtrArg(rope), PtrArg(s.pf_q.ptr()),
                 PtrArg(nullptr), PtrArg(kv_k), PtrArg(kv_v)},
                rpos);
}

void attn_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
                const uint16_t* q, const uint16_t* kv_k, const uint16_t* kv_v,
                PrefillBackend backend, const void* pages) {
  require(C > 0 && C <= s.chunk_cap(), "C = " + std::to_string(C) + " is outside (0, " + std::to_string(s.chunk_cap()) + "], the scratch's chunk cap");
  // the head counts are the descriptor's (Qwen3.8: 24 q-heads, 4 kv-heads,
  // groups of 6). Row pitches, named so a GemmBatch field says which buffer it
  // belongs to: pf_q [C][q-heads][256] (6144) and the cache [pos][kv-heads][256] (1024).
  const uint32_t q_heads = s.desc().fa_q_heads, kv_heads = s.desc().fa_kv_heads;
  const uint32_t group = s.s_heads();
  const size_t q_row = size_t(q_heads) * kHeadDim, kv_row = size_t(kv_heads) * kHeadDim;
  const uint32_t depth = pos + C;
  require(depth <= s.max_len, "pos + C = " + std::to_string(depth) + " exceeds max_len " +
                                  std::to_string(s.max_len));
  require(s.max_len % 8 == 0, "max_len " + std::to_string(s.max_len) +
                                  " is not a multiple of 8; it is both GEMMs' row pitch");
  // The depth pads to pf_gemm's 256 tile; the rounded-up width is what both GEMMs use.
  // `pf_softmax_causal` writes an exact +0.0 in columns [depth, npad) so the PV contraction
  // over them contributes nothing, and it never READS a score there, so whatever the QK^T
  // GEMM computed out of unwritten cache rows cannot reach a number.
  if (attn_mode() == AttnMode::Flash) {
    // one launch for all four kv groups, no score scratch. pf_o's layout is the
    // composed path's ([24][rows][256], stride rows * 256, rows = pad256(C)), so
    // pf_attn_gate is unchanged. The kernel reads the cache rows [0, pos + C) only and masks
    // past `depth` itself, so neither max_len's padding nor stale cache rows can reach it.
    // RPW 8, grid (ceil(C / 8), 4, 1).
    // The WG size comes from the kernel's reqd_work_group_size (Context::launch).
    const uint32_t rows = attn_rows(C, backend);
    contract_assert(s.pf_o.size() >= size_t(q_heads) * rows * kHeadDim * sizeof(float));
    // Qwen3.8's heads and a tp card's bind the span-fold builds (attn.h flash_split_span): the walks take kFoldSpan
    // after `rows`, so a row's output is the same in any chunk. Any other model keeps its one plain launch.
    const bool fold = flash_fold_heads(s.desc());
    if (const uint32_t span = flash_split_span(s.desc(), pos, C)) {   // a short chunk deep in the cache
      const SplitArea a = split_area(s, pos, C, span);
      if (pages)   // a slot's paged KV
        cx.launch(kc(kernels::span_fold(kernels::kv_paged(kernels::pf_flash_attn_split_variant(q_heads, kv_heads))),
                     "pf_flash_attn"),
                  (C + 7u) / 8u, kv_heads, a.n,
                  {PtrArg(q), PtrArg(kv_k), PtrArg(kv_v), PtrArg(a.part), arg_val(pos), arg_val(C), arg_val(rows),
                   PtrArg(a.ml), arg_val(span), PtrArg(pages)});
      else
        cx.launch(kc(kernels::span_fold(kernels::pf_flash_attn_split_variant(q_heads, kv_heads)), "pf_flash_attn"),
                  (C + 7u) / 8u, kv_heads, a.n,
                  {PtrArg(q), PtrArg(kv_k), PtrArg(kv_v), PtrArg(a.part), arg_val(pos), arg_val(C), arg_val(rows),
                   PtrArg(a.ml), arg_val(span)});
      launch_merge(cx, kc, s, pos, C, rows, a);
      profile_wait(cx, Phase::kAttnFlash);
      return;
    }
    // The pair form (two sub-groups share 16 rows of a head, kPfFlashPairHeads heads a work-group) on Qwen3.8's 24 / 4
    // heads - bitwise the RPW 8 binary, which a paged KV and the TP card's 12 / 2 keep.
    const bool pair = !pages && q_heads == 24 && kv_heads == 4;
    if (pages) {   // a slot's paged KV
      require(fold, "a paged KV (sequence slots) is Qwen3.8's or a tp card's of it: no other paged flash is built");
      const std::string v = kernels::span_fold(kernels::kv_paged(kernels::pf_flash_attn_variant(q_heads, kv_heads)));
      const std::string wave = kernels::variant_for("wave", v);
      const uint32_t wave_from = attn_wave_from(s.desc(), KvCache::Bf16, C);
      for (uint32_t r = 0, c; r < C; r += c) {
        c = attn_launch_rows(s.desc(), pos + r, C - r, KvCache::Bf16, false, true, wave_from);
        cx.launch(kc(pos + r >= wave_from ? wave : v, "pf_flash_attn"), (c + 7u) / 8u, kv_heads, 1,
                  {PtrArg(q + r * q_row), PtrArg(kv_k), PtrArg(kv_v), PtrArg(s.pf_o.as<float>() + size_t(r) * kHeadDim),
                   arg_val(pos + r), arg_val(c), arg_val(rows), arg_val(kFoldSpan), PtrArg(pages)});
      }
      profile_wait(cx, Phase::kAttnFlash);
      return;
    }
    if (!pair) {
      if (fold)   // the tp card's 12 / 2
        cx.launch(kc(kernels::span_fold(kernels::pf_flash_attn_variant(q_heads, kv_heads)), "pf_flash_attn"),
                  (C + 7u) / 8u, kv_heads, 1,
                  {PtrArg(q), PtrArg(kv_k), PtrArg(kv_v), PtrArg(s.pf_o.ptr()), arg_val(pos), arg_val(C),
                   arg_val(rows), arg_val(kFoldSpan)});
      else
        cx.launch(kc(kernels::pf_flash_attn_variant(q_heads, kv_heads), "pf_flash_attn"), (C + 7u) / 8u, kv_heads, 1,
                  {PtrArg(q), PtrArg(kv_k), PtrArg(kv_v), PtrArg(s.pf_o.ptr()), arg_val(pos), arg_val(C),
                   arg_val(rows)});
      profile_wait(cx, Phase::kAttnFlash);
      return;
    }
    const uint32_t gz = q_heads / kv_heads / kernels::kPfFlashPairHeads;
    for (uint32_t r = 0, c; r < C; r += c) {
      c = attn_launch_rows(s.desc(), pos + r, C - r, KvCache::Bf16, false, false);
      const uint32_t gx = (c + kernels::kPfFlashPairRows - 1u) / kernels::kPfFlashPairRows;
      float* const o = s.pf_o.as<float>() + size_t(r) * kHeadDim;
      cx.launch(kc(kernels::span_fold(kernels::pf_flash_attn_pair_variant(q_heads, kv_heads)), "pf_flash_attn"), gx,
                kv_heads, gz,
                {PtrArg(q + r * q_row), PtrArg(kv_k), PtrArg(kv_v), PtrArg(o), arg_val(pos + r), arg_val(c),
                 arg_val(rows), arg_val(kFoldSpan)});
    }
    profile_wait(cx, Phase::kAttnFlash);
    return;
  }
  require(!pages, "a paged KV (sequence slots) prefills through the flash attention only");
  // the depth pads to 256 -- pf_gemm's tile -- and every per-head slot is
  // strided by the 256-padded row count.
  const uint32_t rows = attn_rows(C, backend);
  const uint32_t npad = pad256(depth);
  require(npad <= s.max_len, "the padding of depth " + std::to_string(depth) + " exceeds max_len " +
                                 std::to_string(s.max_len));
  require(s.max_len % 256 == 0, "the L0 backend needs max_len % 256 == 0");
  const uint32_t ld = s.max_len;                       // pf_s / pf_p row pitch
  const size_t stride_l = size_t(rows) * ld;           // one head slot of pf_s / pf_p
  // pf_softmax_causal takes the head-slot stride as a uint32 argument (below): a chunk of
  // `rows` rows at this max_len must keep it under 2^32 elements, or the softmax would
  // index a wrapped stride. The composed path is diagnostic only; refuse, don't wrap.
  uint32_t stride_arg = 0;
  require(!ckd_mul(&stride_arg, rows, ld), "the pf_s / pf_p head stride rows x max_len = " + std::to_string(rows) +
                                      " x " + std::to_string(ld) + " = " + std::to_string(stride_l) +
                                      " exceeds the softmax's uint32 argument; use a smaller chunk or max_len");
  const size_t stride_h = size_t(rows) * kHeadDim;     // one q-head of pf_o
  // the score scratch is lazy -- allocated here, on the first composed call.
  l0::Mem& pf_s = s.pf_s_buffer();
  l0::Mem& pf_p = s.pf_p_buffer();
  contract_assert(pf_s.size() >= size_t(group) * stride_l * sizeof(float));
  contract_assert(pf_p.size() >= size_t(group) * stride_l * sizeof(uint16_t));
  contract_assert(s.pf_o.size() >= size_t(q_heads) * stride_h * sizeof(float));
  float* S = pf_s.as<float>();
  uint16_t* P = pf_p.as<uint16_t>();
  float* O = s.pf_o.as<float>();

  // Row `m`
  // is the query at absolute position `pos + m`, so the causal bound puts every
  // score it can use in columns [0, pos + m]. One GEMM of N = `npad` therefore
  // computes, on the second chunk, roughly half its columns for the mask to
  // discard. The rows are issued in blocks of `kPfGemmTile` instead, block b
  // covering [r0, r1) with `N_b = pad256(pos + r1)` -- the causal limit of its
  // LAST row, rounded up to the tile pf_gemm already works in.
  //
  // **QK^T only; P·V stays whole.** P·V's N axis is ONE
  // 256-wide tile (`kHeadDim`), so its whole grid is (M/256, 1, 6) = 48
  // workgroups; blocking M to 256 would leave (1, 1, 6) = 6 workgroups per launch and
  // most of the card idle.
  // QK^T's N axis is `npad`/256 = 8..16 tiles, so a blocked launch still carries
  // 48-96 workgroups.
  //
  // **Bitwise identity, and where it comes from.** Each QK^T output column is an
  // independent dot product, so dropping columns changes no surviving one, and
  // the dropped ones are never READ: `pf_softmax_causal`'s pass 1 (max) and pass
  // 2 (sum) both scan `j < nvalid = pos + m + 1` and nothing past it, and its
  // pass 3 stores an exact +0.0 in [nvalid, npad) without reading `s` there.
  // Every row of block b has `nvalid <= pos + r1 <= N_b`, so the columns the
  // block does not compute are exactly the columns no pass touches -- they
  // hold a stale `pf_s` value, which is not reachable. `p` is still written over all of [0, npad),
  // so P·V below contracts the same operands as an unblocked walk.
  const uint32_t blocks = attn_row_blocks(C, backend);
  for (uint32_t j = 0; j < kv_heads; ++j) {
    // S[l][m][n] = q_l[m] . k[n], the `group` q-heads of kv group j against its K cache rows,
    // read in place (transB). N is the padded causal depth; the softmax reads only [0, pos+m].
    const uint16_t* qj = q + size_t(j) * group * kHeadDim;
    const uint16_t* kj = kv_k + size_t(j) * kHeadDim;
    for (uint32_t b = 0; b < blocks; ++b) {
      const uint32_t r0 = b * kPfGemmTile, r1 = std::min(r0 + kPfGemmTile, C);
      GemmBatch qk{};
      qk.M = r1 - r0;  qk.K = kHeadDim;  qk.N = std::min(npad, pad256(pos + r1));
      qk.L = group;
      qk.lda = q_row;  qk.ldb = kv_row;  qk.ldc = ld;
      qk.strideA = kHeadDim;  qk.strideB = 0;  qk.strideC = stride_l;
      gemm_l0(cx, kc, qk, qj + size_t(r0) * q_row, kj, S + size_t(r0) * ld, /*transB=*/true);
    }
    // Diagnostic only; the timed path has no wait here. One wait for the whole
    // block loop, so the phase keeps its meaning and gains no perturbation:
    // `take_launch_metrics` drains every block's GPU time into this row.
    profile_wait(cx, Phase::kAttnQk);

    // Unchanged, and deliberately so: the softmax sees the whole chunk at once,
    // reads only the causal prefix of each row, and zero-fills to `npad`.
    cx.launch(kc(kernels::pf_attn_variant(q_heads, kv_heads), "pf_softmax_causal"), C, group, 1,
              {PtrArg(S), PtrArg(P), arg_val(pos), arg_val(npad), arg_val(ld),
               arg_val(stride_arg)});
    profile_wait(cx, Phase::kAttnSm);

    // O[l][m][d] = sum_n P[l][m][n] . v[n][j][d]; K is the padded depth, whose extra P columns
    // the softmax wrote as exact +0.0 (invariant on the KV rows they multiply).
    // ONE launch -- see the occupancy measurement above.
    GemmBatch pv{};
    pv.M = C;  pv.K = npad;  pv.N = kHeadDim;  pv.L = group;
    pv.lda = ld;  pv.ldb = kv_row;  pv.ldc = kHeadDim;
    pv.strideA = stride_l;  pv.strideB = 0;  pv.strideC = stride_h;
    const uint16_t* vj = kv_v + size_t(j) * kHeadDim;
    float* oj = O + size_t(j) * group * stride_h;
    gemm_l0(cx, kc, pv, P, vj, oj, /*transB=*/false);
    profile_wait(cx, Phase::kAttnPv);
  }
}

void attn_gate_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C, uint32_t rows,
                     const float* qkv_partials, uint16_t* out, const float* sgn, void* xq, float* xs) {
  const uint32_t stride_h = uint32_t(size_t(rows) * kHeadDim);   // pf_o's head slot
  const uint32_t q_heads = s.desc().fa_q_heads;                    // grid (q-heads, C)
  const std::string v = kernels::pf_attn_variant(q_heads, s.desc().fa_kv_heads);
  if (xq)
    cx.launch(kc(kernels::fp32_form(v, fp32_operands()), "pf_attn_gate_had"), 1, C, 1,
              {PtrArg(s.pf_o.ptr()), PtrArg(qkv_partials), PtrArg(sgn), PtrArg(xq), PtrArg(xs), arg_val(stride_h)});
  else
    cx.launch(kc(v, "pf_attn_gate"), q_heads, C, 1,
              {PtrArg(s.pf_o.ptr()), PtrArg(qkv_partials), PtrArg(out), arg_val(stride_h)});
}

// --- the int8 KV cache -------------------------------------------------------

void require_kv8_path(PrefillBackend) {
  if (attn_mode() != AttnMode::Flash)
    throw std::runtime_error(
        "runtime::prefill: --kv-cache int8 prefills through the flash attention only: the composed "
        "attention (a test's set_attn_mode_for_test) is the bf16-KV reference");
}

void attn_prep_chunk_kv8(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C, void* ctrl,
                         const float* qkv_partials, const float* fa_small, const float* rope,
                         const KvLayer& kv, const void* pages, bool int8_q, const uint32_t* rpos) {
  require(kv.int8(), "attn_prep_chunk_kv8 needs the int8 cache's scales");
  const uint32_t q_heads = s.desc().fa_q_heads, kv_heads = s.desc().fa_kv_heads;
  const bool mr = rpos != nullptr;   // the M-RoPE build: the chunk's rotary positions are the last argument
  if (int8_q && pages) {   // the same launch with q as int8 and its scales (KV8_I8S)
    launch_writer(cx, kc(kernels::kv_paged(kernels::pf_attn_prep_kv8_i8s_variant(q_heads, kv_heads, mr)),
                         "attn_prep_kv8"),
                  q_heads + kv_heads, C,
                  {PtrArg(ctrl), PtrArg(qkv_partials), PtrArg(fa_small), PtrArg(rope), PtrArg(s.pf_q.ptr()),
                   PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(kv.ks), PtrArg(kv.vs), PtrArg(kv8_q_scales(s)),
                   PtrArg(pages)},
                  rpos);
    return;
  }
  if (int8_q) {
    launch_writer(cx, kc(kernels::pf_attn_prep_kv8_i8s_variant(q_heads, kv_heads, mr), "attn_prep_kv8"),
                  q_heads + kv_heads, C,
                  {PtrArg(ctrl), PtrArg(qkv_partials), PtrArg(fa_small), PtrArg(rope), PtrArg(s.pf_q.ptr()),
                   PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(kv.ks), PtrArg(kv.vs), PtrArg(kv8_q_scales(s))},
                  rpos);
    return;
  }
  // kv8.cl's attn_prep_kv8 at PF = 1: grid (q-heads + kv-heads, C), no gate (null, as for
  // pf_attn_prep_q16), bf16 rotated q into pf_q, the int8 rows and scales.
  if (pages) {   // a slot's paged KV
    launch_writer(cx, kc(kernels::kv_paged(kernels::pf_attn_prep_kv8_variant(q_heads, kv_heads, mr)),
                         "attn_prep_kv8"),
                  q_heads + kv_heads, C,
                  {PtrArg(ctrl), PtrArg(qkv_partials), PtrArg(fa_small), PtrArg(rope), PtrArg(s.pf_q.ptr()),
                   PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(kv.ks), PtrArg(kv.vs), PtrArg(pages)},
                  rpos);
    return;
  }
  launch_writer(cx, kc(kernels::pf_attn_prep_kv8_variant(q_heads, kv_heads, mr), "attn_prep_kv8"),
                q_heads + kv_heads, C,
                {PtrArg(ctrl), PtrArg(qkv_partials), PtrArg(fa_small), PtrArg(rope), PtrArg(s.pf_q.ptr()),
                 PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(kv.ks), PtrArg(kv.vs)},
                rpos);
}

void attn_chunk_kv8(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
                    const uint16_t* q, const KvLayer& kv, PrefillBackend backend, const void* pages) {
  require(C > 0 && C <= s.chunk_cap(), "C = " + std::to_string(C) + " is outside (0, " + std::to_string(s.chunk_cap()) + "], the scratch's chunk cap");
  require(kv.int8(), "attn_chunk_kv8 needs the int8 cache's scales");
  require_kv8_path(backend);
  const uint32_t q_heads = s.desc().fa_q_heads, kv_heads = s.desc().fa_kv_heads;
  require(pos + C <= s.max_len, "pos + C = " + std::to_string(pos + C) + " exceeds max_len " +
                                    std::to_string(s.max_len));
  // pf_flash_attn's launch shapes: grid (ceil(C / 8), kv-heads, 1), or the pair form's on Qwen3.8's heads; pf_o's
  // [q-heads][rows][256] at rows = pad256(C). Widen raw integers once for all query tiles;
  // flash still applies K's scale to scores and V's scale to probabilities, bit for bit.
  const uint32_t rows = attn_rows(C, backend);
  contract_assert(s.pf_o.size() >= size_t(q_heads) * rows * kHeadDim * sizeof(float));
  // pos is slot-relative (the layer's K / V are at the slot's kv_base), so the widened rows fit one sequence's
  // positions - kv8_len, the longest slot - and V starts there.
  require(pos + C <= s.kv8_len, "pos + C = " + std::to_string(pos + C) + " exceeds the widening scratch's " +
                                    std::to_string(s.kv8_len) + " positions");
  auto& raw = s.kv8_raw_buffer();
  auto* k = raw.as<uint16_t>();
  auto* v = k + size_t(s.kv8_len) * kv_heads * kHeadDim;
  const uint32_t count = (pos + C) * kv_heads * kHeadDim;
  const uint32_t span = flash_split_span(s.desc(), pos, C);
  // a slot's paged KV binds every launch below in its paged twin (the merge and the widened rows
  // are the sequence's own, unpaged). Qwen3.8's heads and a tp card's bind the span-fold builds (attn_chunk): the walks
  // take kFoldSpan after `rows`; any other model keeps its one plain raw launch.
  const auto pg = [&](const std::string& v) { return pages ? kernels::kv_paged(v) : v; };
  const bool fold = flash_fold_heads(s.desc());
  // Every launch below that reads widened rows widens [0, pos + C) first, from its own binary.
  const auto widen = [&](l0::Kernel& kw) {
    if (pages)
      cx.launch(kw, (count + 4095u) / 4096u, 1, 1,
                {PtrArg(kv.k), PtrArg(kv.v), PtrArg(k), PtrArg(v), arg_val(count), PtrArg(pages)});
    else
      cx.launch(kw, (count + 4095u) / 4096u, 1, 1, {PtrArg(kv.k), PtrArg(kv.v), PtrArg(k), PtrArg(v), arg_val(count)});
  };
  if (kv8_int8_scores(s.desc(), backend, pos, C)) {   // scores by int8 DPAS, q int8 with its fp32 scales
    const auto* q8 = reinterpret_cast<const int8_t*>(q);
    const float* qs = kv8_q_scales(s);
    if (span) {   // a short chunk deep in the cache: the int8-score split, then the merge
      const SplitArea a = split_area(s, pos, C, span);
      const bool in_place = kv8_split_in_place(s.desc(), pos, C);
      // in place: the int8 rows read where they are; else over kv8_widen's rows, K kept int8 as the pair's
      const std::string sv = kernels::span_fold(pg(in_place ? kernels::pf_flash_attn_kv8_split_i8s_variant(q_heads, kv_heads)
                                                            : kernels::pf_flash_attn_kv8_raw_split_i8s_variant(q_heads, kv_heads)));
      if (!in_place) widen(kc(sv, "kv8_widen"));
      const void* const kr = in_place ? kv.k : static_cast<const void*>(k);
      const void* const vr = in_place ? kv.v : static_cast<const void*>(v);
      l0::Kernel& kk = kc(sv, "pf_flash_attn_kv8");
      if (pages)
        cx.launch(kk, (C + 7u) / 8u, kv_heads, a.n,
                  {PtrArg(q8), PtrArg(qs), PtrArg(kr), PtrArg(kv.ks), PtrArg(vr), PtrArg(kv.vs), PtrArg(a.part),
                   arg_val(pos), arg_val(C), arg_val(rows), PtrArg(a.ml), arg_val(span), PtrArg(pages)});
      else
        cx.launch(kk, (C + 7u) / 8u, kv_heads, a.n,
                  {PtrArg(q8), PtrArg(qs), PtrArg(kr), PtrArg(kv.ks), PtrArg(vr), PtrArg(kv.vs), PtrArg(a.part),
                   arg_val(pos), arg_val(C), arg_val(rows), PtrArg(a.ml), arg_val(span)});
      launch_merge(cx, kc, s, pos, C, rows, a);
      profile_wait(cx, Phase::kAttnFlash);
      return;
    }
    // a whole chunk: kv8_widen keeping K int8, then the int8-score pair
    const auto i8s = kernels::span_fold(pg(kernels::pf_flash_attn_kv8_raw_pair_i8s_variant(q_heads, kv_heads)));
    widen(kc(i8s, "kv8_widen"));
    for (uint32_t r = 0, c; r < C; r += c) {
      const uint32_t pr = pos + r;
      c = attn_launch_rows(s.desc(), pr, C - r, KvCache::Int8, true, pages != nullptr);
      const uint32_t gx = (c + kernels::kPfFlashPairRows - 1u) / kernels::kPfFlashPairRows,
                     gz = q_heads / kv_heads / kernels::kPfFlashPairHeads;
      if (pages)
        cx.launch(kc(i8s, "pf_flash_attn_kv8"), gx, kv_heads, gz,
                  {PtrArg(q8 + size_t(r) * q_heads * kHeadDim), PtrArg(qs + size_t(r) * q_heads), PtrArg(k),
                   PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs), PtrArg(s.pf_o.as<float>() + size_t(r) * kHeadDim),
                   arg_val(pr), arg_val(c), arg_val(rows), arg_val(kFoldSpan), PtrArg(pages)});
      else
        cx.launch(kc(i8s, "pf_flash_attn_kv8"), gx, kv_heads, gz,
                  {PtrArg(q8 + size_t(r) * q_heads * kHeadDim), PtrArg(qs + size_t(r) * q_heads), PtrArg(k),
                   PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs), PtrArg(s.pf_o.as<float>() + size_t(r) * kHeadDim),
                   arg_val(pr), arg_val(c), arg_val(rows), arg_val(kFoldSpan)});
    }
    profile_wait(cx, Phase::kAttnFlash);
    return;
  }
  if (span && kv8_split_in_place(s.desc(), pos, C)) {   // a short chunk deep in the cache, read in place
    const SplitArea a = split_area(s, pos, C, span);
    l0::Kernel& kk =
        kc(kernels::span_fold(pg(kernels::pf_flash_attn_kv8_split_variant(q_heads, kv_heads))), "pf_flash_attn_kv8");
    if (pages)
      cx.launch(kk, (C + 7u) / 8u, kv_heads, a.n,
                {PtrArg(q), PtrArg(kv.k), PtrArg(kv.ks), PtrArg(kv.v), PtrArg(kv.vs), PtrArg(a.part), arg_val(pos),
                 arg_val(C), arg_val(rows), PtrArg(a.ml), arg_val(span), PtrArg(pages)});
    else
      cx.launch(kk, (C + 7u) / 8u, kv_heads, a.n,
                {PtrArg(q), PtrArg(kv.k), PtrArg(kv.ks), PtrArg(kv.v), PtrArg(kv.vs), PtrArg(a.part), arg_val(pos),
                 arg_val(C), arg_val(rows), PtrArg(a.ml), arg_val(span)});
    launch_merge(cx, kc, s, pos, C, rows, a);
    profile_wait(cx, Phase::kAttnFlash);
    return;
  }
  if (span) {   // a short chunk deep in the cache, over the widened rows
    const SplitArea a = split_area(s, pos, C, span);
    const auto sv = kernels::span_fold(pg(kernels::pf_flash_attn_kv8_raw_split_variant(q_heads, kv_heads)));
    widen(kc(sv, "kv8_widen"));
    l0::Kernel& kk = kc(sv, "pf_flash_attn_kv8");
    if (pages)
      cx.launch(kk, (C + 7u) / 8u, kv_heads, a.n,
                {PtrArg(q), PtrArg(k), PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs), PtrArg(a.part), arg_val(pos),
                 arg_val(C), arg_val(rows), PtrArg(a.ml), arg_val(span), PtrArg(pages)});
    else
      cx.launch(kk, (C + 7u) / 8u, kv_heads, a.n,
                {PtrArg(q), PtrArg(k), PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs), PtrArg(a.part), arg_val(pos),
                 arg_val(C), arg_val(rows), PtrArg(a.ml), arg_val(span)});
    launch_merge(cx, kc, s, pos, C, rows, a);
    profile_wait(cx, Phase::kAttnFlash);
    return;
  }
  const auto variant = pg(kernels::pf_flash_attn_kv8_raw_variant(q_heads, kv_heads));
  const auto fvariant = kernels::span_fold(variant);
  // Qwen3.8's slots keep the 8-row raw form.
  if (pages) {
    require(fold, "a paged int8 KV (sequence slots) is Qwen3.8's or a tp card's of it: no other paged flash is built");
    widen(kc(fvariant, "kv8_widen"));
    const std::string wave = kernels::variant_for("wave", fvariant);
    const uint32_t wave_from = attn_wave_from(s.desc(), KvCache::Int8, C);
    for (uint32_t r = 0, c; r < C; r += c) {
      c = attn_launch_rows(s.desc(), pos + r, C - r, KvCache::Int8, false, true, wave_from);
      cx.launch(kc(pos + r >= wave_from ? wave : fvariant, "pf_flash_attn_kv8"), (c + 7u) / 8u, kv_heads, 1,
                {PtrArg(q + size_t(r) * q_heads * kHeadDim), PtrArg(k), PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs),
                 PtrArg(s.pf_o.as<float>() + size_t(r) * kHeadDim), arg_val(pos + r), arg_val(c), arg_val(rows),
                 arg_val(kFoldSpan), PtrArg(pages)});
    }
  } else if (q_heads == 24 && kv_heads == 4) {   // the pair form (bitwise the raw binary), as attn_chunk's
    const auto pv = kernels::span_fold(kernels::pf_flash_attn_kv8_raw_pair_variant(q_heads, kv_heads));
    widen(kc(pv, "kv8_widen"));
    for (uint32_t r = 0, c; r < C; r += c) {   // whole chunks, launched as it
      c = attn_launch_rows(s.desc(), pos + r, C - r, KvCache::Int8, false, false);
      const uint32_t gx = (c + kernels::kPfFlashPairRows - 1u) / kernels::kPfFlashPairRows,
                     gz = q_heads / kv_heads / kernels::kPfFlashPairHeads;
      cx.launch(kc(pv, "pf_flash_attn_kv8"), gx, kv_heads, gz,
                {PtrArg(q + size_t(r) * q_heads * kHeadDim), PtrArg(k), PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs),
                 PtrArg(s.pf_o.as<float>() + size_t(r) * kHeadDim), arg_val(pos + r), arg_val(c), arg_val(rows),
                 arg_val(kFoldSpan)});
    }
  } else if (fold) {   // the tp card's 12 / 2
    widen(kc(fvariant, "kv8_widen"));
    cx.launch(kc(fvariant, "pf_flash_attn_kv8"), (C + 7u) / 8u, kv_heads, 1,
              {PtrArg(q), PtrArg(k), PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs), PtrArg(s.pf_o.ptr()), arg_val(pos),
               arg_val(C), arg_val(rows), arg_val(kFoldSpan)});
  } else {
    widen(kc(variant, "kv8_widen"));
    cx.launch(kc(variant, "pf_flash_attn_kv8"), (C + 7u) / 8u, kv_heads, 1,
              {PtrArg(q), PtrArg(k), PtrArg(kv.ks), PtrArg(v), PtrArg(kv.vs), PtrArg(s.pf_o.ptr()), arg_val(pos),
               arg_val(C), arg_val(rows)});
  }
  profile_wait(cx, Phase::kAttnFlash);
}

void attn_gate_chunk_kv8(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C,
                         uint32_t rows, const float* qkv_partials, uint16_t* out, const float* sgn, void* xq,
                         float* xs) {
  const uint32_t stride_h = uint32_t(size_t(rows) * kHeadDim);
  const uint32_t q_heads = s.desc().fa_q_heads;
  const std::string v = kernels::pf_attn_gate_kv8_variant(q_heads, s.desc().fa_kv_heads);
  if (xq)
    cx.launch(kc(kernels::fp32_form(v, fp32_operands()), "pf_attn_gate_kv8_had"), 1, C, 1,
              {PtrArg(s.pf_o.ptr()), PtrArg(qkv_partials), PtrArg(sgn), PtrArg(xq), PtrArg(xs), arg_val(stride_h)});
  else
    cx.launch(kc(v, "pf_attn_gate_kv8"), q_heads, C, 1,
              {PtrArg(s.pf_o.ptr()), PtrArg(qkv_partials), PtrArg(out), arg_val(stride_h)});
}

}  // namespace runtime::prefill
