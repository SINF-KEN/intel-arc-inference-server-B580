#pragma once
#include <cstddef>
#include <cstdint>

#include "runtime/buffers.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill_backend.h"

namespace runtime::prefill {

// The COMPOSED prefill attention, at L1: two GEMMs and one
// bandwidth-bound softmax, per kv group.
//
//   S = Q K^T   gemm_l0(L = 6, transB, strideB = 0)
//   P = softmax(S)                                pf_softmax_causal
//   O = P V     gemm_l0(L = 6, strideB = 0)
//   out = O . sigmoid(gate)                       pf_attn_gate
//
// This file has no head tiling beyond one kv group (`Lh` = 6),
// no depth-adaptive `Lh`, no fusion of the
// softmax's three passes, no reuse of `S` between the two GEMMs.
//
// **GQA is a kv-head loop with the six sharing q-heads folded into the batch**
// (A15). One kv group per batched GEMM, `strideB = 0` so the one
// kv-head's cache rows are read by all six without a copy, `transB` for QK^T so
// the `[pos][4][256]` cache IS the operand at `ldb = 1024`.
//
// **They do not synchronise**: both GEMMs are `pf_gemm` on
// the same in-order immediate list as the softmax, so the whole group is
// `blocks + 2` launches (parity-program S3 blocks QK^T by rows) with no host
// wait between them and none after the loop. The timed
// path pays zero waits per FA layer; `profile_wait` still inserts the
// diagnostic ones when B70_PREFILL_PROFILE=1.
// the head counts are the model descriptor's (PrefillScratch::desc()):
// q-heads (24 on Qwen3.8), kv-heads (4), and one GQA group - the q-heads that
// share kv-head j, `Lh` - is PrefillScratch::s_heads() (6). The
// head dim is shared.
namespace attn {
inline constexpr uint32_t kHeadDim = model::Qwen35::kFaHeadDim;   // 256
}  // namespace attn

// every attention buffer's per-head slot is strided by the 256-padded row
// count, never by C -- a batched pf_gemm launch computes every head's padded rows at once,
// and a C-row stride would let head l's padding overwrite head l+1's rows. The same on both
// backends (the argument is kept for the call sites that name it).
inline uint32_t attn_rows(uint32_t C, PrefillBackend) { return pad256(C); }

// Spec S3: each kv
// group's QK^T is issued in row blocks of `kPfGemmTile`, so block b computes only the columns
// causality can reach (`pad256(pos + r1)`) instead of the whole padded depth. P·V is NOT
// blocked -- attn.cc says why.
inline uint32_t attn_row_blocks(uint32_t C, PrefillBackend b) { return attn_rows(C, b) / kPfGemmTile; }

// which prefill attention `attn_chunk` runs.
//   Flash    - `pf_flash_attn` (pfa_KT64_R8_H6 + exp2), ONE launch per FA layer for
//              all four kv groups, no score scratch. The default.
//   Composed - the QK^T / softmax / PV path below, kept as the correctness
//              reference the tests grade flash against (attn_chunk_test, flash_long_test,
//              prefill_smoke_test, probe_flash_attn). `pf_s` / `pf_p` exist only once it has
//              run (PrefillScratch::pf_s_buffer()). Only set_attn_mode_for_test reaches it.
enum class AttnMode { Flash, Composed };
// The process-wide mode: Flash, unless a test has set it.
AttnMode attn_mode();
// Test-only override (one engine prefills in both modes). A replay recording
// is keyed by the mode it was captured in (engine_prefill.cc), so switching is safe.
void set_attn_mode_for_test(AttnMode m);
const char* attn_mode_name(AttnMode m);

// The split-K flash for a short chunk deep in the cache. `flash_split_span` is the rule: 0 runs the one-pass walk;
// otherwise the keys [0, pos + C) are cut into flash_split_count(pos, C, span) spans of `span` keys, one work-group
// each per 8 rows and kv head, folded by pf_flash_merge (attn.cc has the rule's reasons). Built at Qwen3.8's heads
// (24 / 4) and a tensor-parallel card's (12 / 2); any other model keeps its one launch. Auto is the engine's; Off / On
// are a test seam (the timing pairs and the f32 judge's two runs): On splits from pos 0. The spans' partials live in
// their own scratch (PrefillScratch::pf_split_buffer), planned for every span of the deepest chunk of kSplitMaxRows
// rows, so the split never turns off for room.
//
// At those heads every flash launch is the span-fold build (kernels::span_fold, prefill/pf_flash_fold.h): a row's keys
// fall in fixed absolute spans of kFoldSpan keys, each span's softmax from fresh accumulators, folded in ascending
// order, in the walks (which fold at every span boundary they cross) and in the split (whose spans the merge folds) -
// so a row's attention is the same bits in a whole chunk, in a short split chunk and at any chunk start. That is what
// lets a prefix cache hit's tail from the 64-grid round as the same rows of a cold run (prefill_grid).
enum class FlashSplit { Auto, Off, On };
FlashSplit flash_split_mode();
void set_flash_split_for_test(FlashSplit m);
// The one span of every span-fold launch of the engine, walks and splits alike: never a function of the chunk, so a
// row folds the same spans in every chunk. Whole 64-key tiles.
inline constexpr uint32_t kFoldSpan = PrefillScratchDims::kFoldSpan;
// The most rows a split chunk has; larger chunks walk (attn.cc has the rule).
inline constexpr uint32_t kSplitMaxRows = PrefillScratchDims::kSplitMaxRows;
static_assert(kFoldSpan > 0 && kFoldSpan % 64 == 0, "a fold span is whole 64-key tiles");
// The span-fold flash forms exist at these heads (Qwen3.8 one card, a tp card): the split and its count apply here only.
inline bool flash_fold_heads(const model::ModelDesc& d) {
  return (d.fa_q_heads == 24 && d.fa_kv_heads == 4) || (d.fa_q_heads == 12 && d.fa_kv_heads == 2);
}
// `b70-serve --deterministic`: every row-invariance the default prompt pass does not keep - on `l0-int8`, the int8
// linears at every chunk size (step.h dense_mlp_backend), so its passes also cut at the grid point (prefill_grid).
void set_prefill_row_invariant(bool on);
bool prefill_row_invariant();
// Whether a prompt pass on backend `b` cuts at the prompt's grid point (runtime/prefill_chunks.h) and the adapters
// restore on the 64-grid: wherever a hit's tail from the grid rounds as the same rows of a cold run. `l0` always (the
// span fold keeps a row's attention alike in any chunk, the bf16 linears are per row); `l0-int8` under
// prefill_row_invariant only (by default a short chunk's MLP is bf16 math, a long one's int8). One card and tp alike.
inline bool prefill_grid(PrefillBackend b) { return b == PrefillBackend::L0 || prefill_row_invariant(); }
uint32_t flash_split_span(const model::ModelDesc& d, uint32_t pos, uint32_t C);
// The spans of a split chunk of C rows at `pos`: every span that holds one of its keys [0, pos + C).
inline uint32_t flash_split_count(uint32_t pos, uint32_t C, uint32_t span) {
  return span ? (pos + C - 1) / span + 1 : 1;
}
// int8 KV: a split chunk of few rows reads the int8 rows in place (no kv8_widen launch); a larger one
// widens and runs the raw split.
bool kv8_split_in_place(const model::ModelDesc& d, uint32_t pos, uint32_t C);

// (1) q/k RMSNorm, partial RoPE, and the chunk's K/V written into the cache at
//     absolute positions [pos, pos + C). Reads `pos` and `n_active` out of the
//     shared `Control` block, which the caller has already set (and waited for).
//     Writes `s.pf_q` -- bf16 [C][24][256] -- and the two caches.
//     ONE launch (`pf_attn_prep_q16`, grid (28, C)).
//     `pages` (a sequence slot's KV page table, its first entry - runtime/buffer_sizes.h) set,
//     kv_k / kv_v are the layer's whole cache and the paged twin writes the slot's rows through the table; the same
//     for every call below that takes it (Qwen3.8's flash forms only).
//     `kv_only` launches the kv heads' work-groups only (grid (4, C), the KV_ONLY build): the K / V
//     written as above, `s.pf_q` not at all - for a caller that never reads it (the MTP head's prompt pass).
//     `rpos` (ChunkMedia::pos3, the walk's chunk): the M-RoPE build (`_MR`), which ropes each row at its (t, h, w) from
//     device memory u32 [pos % 4 + C][3] from token pos - pos % 4 instead of at pos + m; null is the plain build above.
//     Not with `kv_only`: the MTP head keeps index positions. The same for attn_prep_chunk_kv8.
void attn_prep_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C, void* ctrl,
                     const float* qkv_partials, const float* fa_small, const float* rope,
                     uint16_t* kv_k, uint16_t* kv_v, const void* pages = nullptr, bool kv_only = false,
                     const uint32_t* rpos = nullptr);

// (2) Causal attention of the C queries over the cache rows [0, pos + C).
//     Writes `s.pf_o` -- fp32 [24][rows][256], per-head stride `rows * 256`
//     with `rows = attn_rows(C, backend)`, which is what `attn_gate_chunk` and
//     the tests read it at. In Flash mode (the default): ONE
//     `pf_flash_attn` launch, grid (ceil(C / 8), 4, 1), writing the same pf_o
//     layout, so `attn_gate_chunk` is unchanged. Otherwise the composed path, per kv group: one
//     pf_gemm per QK^T ROW BLOCK (spec S3), one softmax, one P·V, and no wait --
//     `attn_chunk_launches(C, backend)` below, the one term of the prefill
//     launch arithmetic that depends on C.
void attn_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
                const uint16_t* q, const uint16_t* kv_k, const uint16_t* kv_v,
                PrefillBackend backend, const void* pages = nullptr);

// (3) The output gate: `out[m][h*256+d] =
//     rne_bf16(f32(rne_bf16(o)) . sigmoid(f32(rne_bf16(gate))))`, with the gate
//     read straight out of `qkv_partials`. ONE launch, grid (24, C). `rows` is
//     `pf_o`'s per-head slot stride in rows -- `attn_rows(C, backend)`, the same
//     value `attn_chunk` laid the buffer out with.
//     `xq` (the int8 pass): grid (1, C), the rows rotated and quantised - o_proj's int8 activations, the words and
//     scales pf_quant_had makes of `out` - at xq / xs (`sgn` the rotation's signs over q-heads x 256), not `out`
//     (pf_attn_gate_had).
void attn_gate_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C, uint32_t rows,
                     const float* qkv_partials, uint16_t* out, const float* sgn = nullptr, void* xq = nullptr,
                     float* xs = nullptr);

// `--kv-cache int8`: the same three steps over the int8 KV cache, one launch
// each, from src/kernels/kv8.cl. `kv` is one FA layer's int8 rows and fp16 scales
// (KvLayout::layer). The writer is pf_attn_prep_q16's chain then rotkv's rotation and
// quantiser (pf_q holds the ROTATED q); the attention is pf_flash_attn's over int8 + scales
// (its output still rotated, in pf_o); the gate un-rotates each head first. There is no
// int8 form of the composed path: `require_kv8_path` refuses it, so an int8 cache is never
// read as bf16.
void require_kv8_path(PrefillBackend backend);
// l0-int8 over the int8 cache: whether the chunk at `pos` scores by int8 DPAS (kv8.cl KV8_I8S) - every chunk on
// Qwen3.8's heads or a tensor-parallel card's 12 / 2: a whole chunk by the int8-score pair, a split chunk by the
// int8-score split (in place, or over kv8_widen's rows with K kept int8), so a row scores alike in any chunk. The
// writer then stores q as int8 with its fp32 scales (kv8_q_scales) and attn_chunk_kv8 reads them: both ask this with
// the same backend, pos and C.
bool kv8_int8_scores(const model::ModelDesc& d, PrefillBackend b, uint32_t pos, uint32_t C);
// `int8_q` (kv8_int8_scores): q into pf_q as int8 [C][q-heads][256], its fp32 scales after the chunk cap's rows.
void attn_prep_chunk_kv8(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C, void* ctrl,
                         const float* qkv_partials, const float* fa_small, const float* rope,
                         const KvLayer& kv, const void* pages = nullptr, bool int8_q = false,
                         const uint32_t* rpos = nullptr);
void attn_chunk_kv8(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
                    const uint16_t* q, const KvLayer& kv, PrefillBackend backend, const void* pages = nullptr);
void attn_gate_chunk_kv8(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t C,
                         uint32_t rows, const float* qkv_partials, uint16_t* out, const float* sgn = nullptr,
                         void* xq = nullptr, float* xs = nullptr);

// The L0 launches each appends. launch arithmetic reads these.
inline constexpr size_t kAttnPrepLaunches = 1;
inline constexpr size_t kAttnGateLaunches = 1;

// What `attn_chunk` appends to the L0 list: per kv group one pf_gemm per
// QK^T row block, one softmax and one P·V -- so this, and only this, makes the chunk's
// launch count a function of C. At C <= 256 there is one block.
//
// in Flash mode the whole thing is one `pf_flash_attn` launch for every
// attn_launch_rows rows. `attn_chunk_launches_composed` is the composed count
// whatever the mode, for the arithmetic that states the difference.
inline size_t attn_chunk_launches_composed(const model::ModelDesc& d, uint32_t C,
                                           PrefillBackend b) {
  return size_t(d.fa_kv_heads) * (2 + size_t(attn_row_blocks(C, b)));
}
// The rows of the next flash launch of a whole chunk: `left` of its rows are not launched yet and the first of them is
// at position `pos`. A chunk runs as launches of its rows (rows r.. as their own chunk at pos + r, q and the outputs
// offset by r: every row's walk, value and order is the one launch's, bitwise), so the size is speed alone. Fewer
// launches keep the card full between them; over a long causal walk the many work-groups of a large launch drift
// apart and share fewer of the cache's rows. Device time of a 4096-row chunk against 2048-row launches:
//   one card's pairs   one launch 0.94-0.98 up to 32k; from 64k 1024-row launches 0.91-0.99 with bf16 scores. With
//                      int8 scores (an 8192-row chunk against 2048-row launches) 4096 rows 0.98-0.99 at 41k-57k,
//                      1024 rows 0.98 at 90k and 0.94 at 123k
//   the 8-row walks    one launch: 0.92-0.98 over one card's paged cache, 0.86-0.93 on a tp card. Over one card's paged
//                      int8 cache a 4096-row launch at 128k now and then takes two to three times as long, 2048-row
//                      launches never: 2048 rows from kPagedInt8Pos
//   int8-score pairs   2048 rows on a tp card and over one card's paged cache: one launch 1.1-1.2 from 32k. Over the
//                      paged cache 1024 rows 0.96 at 29k, 0.95 at 61k, 0.91 at 127k (1.07 at 0)
inline constexpr uint32_t kDeepLaunchPos = 36864, kPagedInt8Pos = 81920;
inline constexpr uint32_t kDeepInt8Pos = 90112, kPagedPairPos = 24576;   // 1024 rows from here on, with int8 scores
// Launches of one wave (kWaveRows: the work-groups the card holds at once, 40 a kv head) of the 8-row walk over one
// card's paged cache, by the walk's second binary for the use "wave" (kernels::variant_for): the position they start at,
// kWavePos, or kPagedInt8Pos for a chunk under 4096 rows, whose last wave is short; none (~0) where the build holds no
// such binary.
inline constexpr uint32_t kWaveRows = 320, kWavePos = 32768;
inline uint32_t attn_wave_from(bool built, uint32_t C) { return !built ? ~0u : C < 4096 ? kPagedInt8Pos : kWavePos; }
uint32_t attn_wave_from(const model::ModelDesc& d, KvCache kv, uint32_t C);
inline uint32_t attn_launch_rows(const model::ModelDesc& d, uint32_t pos, uint32_t left, KvCache kv, bool int8_scores,
                                 bool paged, uint32_t wave_from = ~0u) {
  const bool one = d.fa_q_heads == 24 && d.fa_kv_heads == 4, tp = d.fa_q_heads == 12 && d.fa_kv_heads == 2;
  uint32_t rows = left;   // a tp card's 8-row walks, any other model's one launch
  if (one && int8_scores && paged && pos >= kPagedPairPos) rows = 1024;
  else if ((one || tp) && int8_scores && (tp || paged)) rows = 2048;
  else if (one && paged && pos >= wave_from) rows = kWaveRows;
  else if (one && paged) rows = kv == KvCache::Int8 && pos >= kPagedInt8Pos ? 2048 : 4096;
  else if (one) rows = pos < kDeepLaunchPos ? 8192 : int8_scores && pos < kDeepInt8Pos ? 4096 : 1024;
  return rows < left ? rows : left;
}
// A split chunk (flash_split_span at `pos`) adds the merge; a whole chunk is attn_launch_rows' launches. `paged`: a
// sequence slot's cache.
inline size_t attn_chunk_launches(const model::ModelDesc& d, uint32_t C, PrefillBackend b,
                                  AttnMode mode, uint32_t pos = 0, KvCache kv = KvCache::Bf16, bool paged = false) {
  if (mode != AttnMode::Flash) return attn_chunk_launches_composed(d, C, b);
  if (flash_split_span(d, pos, C)) return 2;
  const bool int8_scores = kv == KvCache::Int8 && kv8_int8_scores(d, b, pos, C);
  const uint32_t wave_from = paged && !int8_scores ? attn_wave_from(d, kv, C) : ~0u;
  size_t n = 0;
  for (uint32_t r = 0; r < C; r += attn_launch_rows(d, pos + r, C - r, kv, int8_scores, paged, wave_from)) ++n;
  return n;
}
inline size_t attn_chunk_launches(const model::ModelDesc& d, uint32_t C, PrefillBackend b, uint32_t pos = 0,
                                  KvCache kv = KvCache::Bf16, bool paged = false) {
  return attn_chunk_launches(d, C, b, attn_mode(), pos, kv, paged);
}

}  // namespace runtime::prefill
