#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <string>

// Where a prefill cuts a prompt into chunks - Engine::prefill's rule, header-only and
// dependency-free so every engine's planner cuts a prompt with the SAME function one card does. The chunk boundaries
// are part of what a prefill computes - the gated delta rule cuts its 64-position chunks relative to a chunk's first
// id - so an engine that cut elsewhere could not be bitwise one card.
namespace runtime {

// The prompt pass's gated delta rule runs in 64-position sub-chunks counted from each chunk's first id, so a pass that
// starts at a multiple of 64 continues exactly as a pass from 0 does there. A hooked prefill therefore also ends a
// chunk at the prompt's grid point (prefill_grid_point) and the hook stores a snapshot there: a later prompt that
// shares the prefix restores it and recomputes at most 63 + kGridMargin positions, and its output is a cold run's.
// Qwen3.8's prompt passes cut at the grid point where prefill::prefill_grid holds - `--prefill-backend l0` always,
// `l0-int8` under `--deterministic` - and the adapters restore on it; elsewhere (`grid` false) they cut nowhere off
// the blocks. Their attention folds a row's keys in fixed absolute spans whatever the chunk (prefill::flash_split_span,
// the span-fold builds), so a short chunk at the grid point rounds its rows as the same rows inside a longer chunk;
// l0-int8's short chunks run their MLP in bf16 by default (prefill/step.h dense_mlp_backend), so there a cut would make
// a cached server's cold run part from an uncached one's.
inline constexpr uint32_t kRestoreGrid = 64;
inline constexpr uint32_t kMaxRunSnaps = 4;
// A chat prompt ends in its format's generation prompt, which the next turn's prompt does not repeat: it shares the
// prompt up to the last message's end only. Qwen's thinking-off "<|im_start|>assistant\n<think>\n\n</think>\n\n" is 7
// ids, Qwen4's "<|im_start|>assistant\n<think></think>" 5, Inkling's open answer 2. The grid point is therefore the
// last multiple of the grid at least kGridMargin ids before the prompt's end: at the last multiple of 64 inside the
// prompt, 3 of 8 chat prompts (960, 1026 and 2816 ids, Qwen3.8-Flash-Next) put it inside those 7 ids and their
// follow-up turn restored nothing.
inline constexpr uint32_t kGridMargin = 8;
// The snapshot point of a prompt pass that ends at `end` on a restore grid of `grid` positions (EngineIface::
// restore_grid): the last multiple of it at least kGridMargin before the end (0: none); the end itself without a grid.
inline uint64_t restore_grid_point(uint64_t end, uint32_t grid) {
  if (grid <= 1) return end;
  return end > kGridMargin ? (end - kGridMargin) / grid * grid : 0;
}
inline uint64_t prefill_grid_point(uint64_t end) { return restore_grid_point(end, kRestoreGrid); }
// The end of a chat's system prompt and tools (`system` ids; 0: none) as a restore point: rounded down to the restore
// grid, or to a block where the engine has none (Qwen3.8's l0-int8 pass, whose passes are cut on blocks only).
inline uint32_t system_end_point(uint32_t system, uint32_t block, uint32_t grid)
  pre(block != 0 && grid != 0) {
  const uint32_t step = grid > 1 ? grid : block;
  return system / step * step;
}
// The snapshot point a prompt pass from `restart` to `end` takes at `at` (system_end_point), 0: none. A new chat with
// the same system prompt and tools then restores there (server::PrefixCache::used says whether it is worth taking:
// an earlier chat had them). It costs this pass one more call and a snapshot, about 55 ms on Qwen4-35B-A3B, once, and
// saves every later chat the ids up to it, about 0.1 ms each: it needs a quarter of a block (512 ids) of the system
// prompt still to read, what one later chat pays back. Without a grid it also needs a block after it: a pass of 640
// rows or fewer takes other arithmetic there (prefill/step.h dense_mlp_backend), and the cut must not leave one.
inline uint32_t system_point(uint32_t at, uint32_t restart, uint64_t end, uint32_t block, uint32_t grid) {
  return at >= uint64_t(restart) + block / 4 && end >= uint64_t(at) + (grid > 1 ? 1 : block) ? at : 0;
}
// Whether a hooked prefill's chunk that ends at `at`, inside a call that ends at `end`, ends at a snapshot point: a
// block end or the call's grid point.
inline constexpr uint32_t kSubBlockFromEnv = UINT32_MAX;
// Optional sub-block snapshot stride inside the final partial block (B70_PREFIX_SUB_BLOCK, default 0 = off).
// Must be 0 or a multiple of kRestoreGrid; applies where it is a multiple of `grid` and strictly divides `block`.
inline uint32_t prefix_sub_block(uint32_t block, uint32_t grid = kRestoreGrid) {
  const char* v = std::getenv("B70_PREFIX_SUB_BLOCK");
  if (!v || !*v) return 0;
  char* endp = nullptr;
  const unsigned long n = std::strtoul(v, &endp, 10);
  if (endp == v || *endp != '\0' || (n != 0 && (n < kRestoreGrid || n % kRestoreGrid != 0 || n > UINT32_MAX)))
    throw std::invalid_argument("B70_PREFIX_SUB_BLOCK must be 0 or a positive multiple of " +
                                std::to_string(kRestoreGrid) + ", got '" + std::string(v) + "'");
  if (n == 0 || grid <= 1 || block < 2 * grid) return 0;
  const uint32_t sb = uint32_t(n);
  return (sb >= grid && sb % grid == 0 && sb < block && block % sb == 0) ? sb : 0;
}
inline uint32_t resolve_sub_block(uint32_t block, uint32_t grid, uint32_t sb) {
  return sb == kSubBlockFromEnv ? prefix_sub_block(block, grid) : sb;
}
inline bool is_tail_sub_block(uint64_t at, uint64_t end, uint32_t block, uint32_t grid = kRestoreGrid,
                              uint32_t sb_cached = kSubBlockFromEnv) {
  const uint32_t sb = resolve_sub_block(block, grid, sb_cached);
  if (sb == 0 || at == 0 || at >= end) return false;
  const uint64_t last_block = (end / block) * block;
  return at > last_block && at % sb == 0 && at < restore_grid_point(end, grid);
}
inline bool prefill_hook_point(uint64_t at, uint64_t end, uint32_t block, bool grid = true, bool sub_blocks = false,
                               uint32_t sb_cached = kSubBlockFromEnv) {
  return at % block == 0 || (grid && at == prefill_grid_point(end)) ||
         (grid && sub_blocks && is_tail_sub_block(at, end, block, kRestoreGrid, sb_cached));
}

// The hook's stride for a prefill unit of `rows` (one chunk, or a TP pair of two): the block - the rule of every
// engine - unless `wide_stride`: then `rows` rounded up to whole blocks when it is wider than one. Only Qwen3.8's
// prefills (Engine::prefill and tp_prefill_chunks) pass it: a 4096-row unit over 2048-position blocks hooks every 4096, the blocks between stored as KV by the hook's store
// call without a state snapshot of their own; up to 2048 rows the stride is the block. The other
// engines (Kolibri, Flash-Next) and their mocks, whose chunks may span several small blocks, keep a hook at every
// block end.
inline uint32_t prefill_hook_stride(uint32_t rows, const uint32_t block, bool wide_stride)
  pre(block != 0)
  post(r: r % block == 0 && r >= block) {
  return wide_stride && rows > block ? (rows + block - 1) / block * block : block;
}

// the one rule for where a hooked prefill stores a snapshot - the next snapshot point after `pos` of a
// prompt that ends at `end`: the next multiple of `stride` (prefill_hook_stride), the prompt's grid point
// (prefill_grid_point, unless `grid` is false), or `end`. Every cutter (one card,
// replica and slots through prefill_chunk_rows, TP's tp_prefill_chunks) fills the
// space between two points with its own unit (a chunk, a pair) and never crosses one.
// `tail`: under a wide stride, the positions from (end - tail) rounded down to a block go back to the
// block stride - the hook then fires at every block end there, so a follow-up turn that leaves the prompt within its
// last `tail` positions restarts at most a block back (30,720 after a 32k turn, not 28,672); that point itself is a
// snapshot point. `end` must be the prompt's end: a call that holds one unit of a longer prompt passes tail 0. A tail of
// up to a block has one point, the last block end below the prompt's end: a turn that leaves the prompt between it and
// the grid point restarts there.
// The point is past `pos` unless `pos` is at the end already, and never past the end.
inline uint64_t prefill_snapshot_point(const uint32_t pos, const uint64_t end, uint32_t stride, uint32_t block,
                                       uint32_t tail, bool grid = true, bool sub_blocks = false,
                                       uint32_t sb_cached = kSubBlockFromEnv)
  pre(block != 0 && stride != 0 && stride % block == 0)
  post(r: r <= end && (r > pos || r == end)) {
  uint64_t next = std::min<uint64_t>(end, (uint64_t(pos) / stride + 1) * stride);
  if (stride > block && tail != 0) {
    const uint64_t from = end > tail ? (end - tail) / block * block : 0;
    if (pos >= from) next = std::min<uint64_t>(end, (uint64_t(pos) / block + 1) * block);
    else next = std::min(next, from);
  }
  if (grid) {
    const uint64_t g = prefill_grid_point(end);
    if (pos < g) next = std::min(next, g);
    if (sub_blocks) {
      if (const uint32_t sb = resolve_sub_block(block, kRestoreGrid, sb_cached); sb != 0) {
        const uint64_t last_block = (end / block) * block;
        if (pos < last_block) {
          if (last_block < g) next = std::min(next, last_block);
        } else {
          const uint64_t sub_next = (uint64_t(pos) / sb + 1) * sb;
          if (sub_next < g) next = std::min(next, sub_next);
        }
      }
    }
  }
  return next;
}

// The rows of the chunk that starts at absolute position `pos` with `remaining` ids left: at most `chunk`, and with a
// block hook never past the next snapshot point (prefill_snapshot_point at the chunk's
// prefill_hook_stride), so every chunk ends at a snapshot point, a block end, or at the prompt end. The caller must
// pass the prompt's whole rest as `remaining` when it passes a `tail`. A chunk is never empty while ids remain.
inline uint32_t prefill_chunk_rows(uint32_t pos, const size_t remaining, const uint32_t chunk, bool hooked,
                                   uint32_t block, bool wide_stride = false, uint32_t tail = 0, bool grid = true,
                                   bool sub_blocks = false, uint32_t sb_cached = kSubBlockFromEnv)
  pre(chunk != 0)
  post(r: r <= chunk && r <= remaining && (r != 0 || remaining == 0)) {
  uint32_t c = uint32_t(std::min<size_t>(chunk, remaining));
  if (hooked) {
    const uint64_t at = prefill_snapshot_point(pos, uint64_t(pos) + remaining,
                                               prefill_hook_stride(chunk, block, wide_stride), block, tail, grid,
                                               sub_blocks, sb_cached);
    c = uint32_t(std::min<uint64_t>(c, at - pos));
  }
  return c;
}

// Qwen3.8-Flash-Next's tail - a hooked prefill's last chunk start at or below 6144 positions before the
// end gets a snapshot point. A follow-up turn usually leaves the previous prompt a few ids before its end (the
// template's "<think>\n" becomes "<think>\n\n</think>"); 6144 also keeps a near restart when a client rewrites up
// to ~6k ids at the end (the last tool result or user message). Qwen3.8 runs its wide chunks to the
// prompt's end (tail 0) on both prompt passes, so on one card a follow-up turn restarts at most one chunk back (4095
// rows at 4096-row chunks, 16383 at 16384; TP's tp_prefill_chunks passes tail 1, a point at the
// last block end below the prompt's end):
// at 2048 rows a 4k prompt pays the bf16 pass's per-chunk costs and the int8 pass's requant twice.
inline constexpr uint32_t kPrefillTail = 6144;

}  // namespace runtime
