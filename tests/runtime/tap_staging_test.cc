// The rows a DFlash 2 drafter reads of a prompt call fit the staging each model's plan sizes for them
// (runtime/tap_staging.h): Qwen4-35B-A3B and Qwen3.8-Flash-Next, Qwen3.8-27B, Muse Glimmer 1.5 and Inkling 2 Mini, one card
// and two, a server of one request and of several, every scratch width a prompt pass may take, at short prompts and at
// the end of the default and the largest context. The prompt passes l0 and l0-int8 cut a prompt alike.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

#include "check.h"
#include "runtime/buffer_sizes.h"
#include "runtime/inkling2/inkling2_prefill.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prefill_chunks.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/tap_staging.h"
#include "runtime/tp_plan.h"

namespace {
constexpr uint32_t kWindow = 2048;

// Every last call of a prompt: `n` rows up to `end`, with its grid point inside the call where the engine takes one
// there (`rides`), else the call's end is its snapshot point.
void calls(uint32_t most, bool rides, const std::function<void(uint32_t base, uint32_t n, uint32_t snap)>& f) {
  for (const uint32_t ctx : {4096u, 6577u, 65536u, 262144u, 1u << 20})
    for (uint32_t end = ctx - runtime::kRestoreGrid; end <= ctx; ++end)
      for (uint32_t n : {1u, 9u, 49u, 71u, 72u, 640u, 2047u, 2048u, 2097u, 2119u, 2120u, 2481u, 4096u, 8192u, 16384u, 65536u}) {
        n = std::min({n, most, end});
        const uint32_t grid = uint32_t(runtime::prefill_grid_point(end));
        f(end - n, n, rides && grid > end - n ? grid : 0);
      }
}

// The staged rows of a call of `seqs` such requests that share its rows, staged one after the other.
void packed(const char* what, uint32_t seqs, uint32_t call_rows, bool rides, uint32_t staging) {
  uint32_t most = 0;
  calls(call_rows / seqs, rides, [&](uint32_t base, uint32_t n, uint32_t snap) {
    const runtime::StagedTaps t = runtime::staged_taps(base, n, snap, base + n, kWindow);
    CHECK_EQ(t.from + t.rows, base + n);
    const uint32_t to = snap ? snap : base + n;
    CHECK(t.from == base || t.from + kWindow == to);   // the point's whole window, or every row of the call
    most = std::max(most, seqs * t.rows);
  });
  if (most > staging)
    std::printf("%s, %u requests, a call of %u rows: %u rows staged, room for %u\n", what, seqs, call_rows, most, staging);
  CHECK(most <= staging);
}
}  // namespace

int main() {
  namespace rq = runtime::qwen4exp;
  namespace rm = runtime::muse;
  namespace ri = runtime::inkling2;
  size_t cells = 0;
  // Qwen4-35B-A3B and Flash-Next: the grid point inside a pass
  for (const uint32_t rows : {rq::kPfC, rq::kPfCWide, 8192u, rq::kPfCMax})
    for (const uint32_t cards : {1u, 2u})
      for (uint32_t seqs = 1; seqs <= (cards == 1 ? rq::kMaxSeqsCard : rq::kMaxSeqs); seqs *= 2, ++cells) {
        const uint32_t call = (cards == 1 ? 1 : rq::kTpPfChunks) * rows;
        packed(cards == 1 ? "Qwen4, one card" : "Qwen4, tp", seqs, call, true, rq::df_staging_rows(kWindow, seqs, call));
      }
  // Qwen3.8-27B: a call ends at its snapshot point. One card stages at the pass's own rows, two run after run
  for (const uint32_t cap : {runtime::PrefillScratchDims::kCDefault, runtime::PrefillScratchDims::kCMax, 8192u, 16384u})
    for (uint32_t seqs = 1; seqs <= 8; seqs *= 2, cells += 2) {
      packed("Qwen3.8, one card", seqs, cap, false, cap);
      packed("Qwen3.8, tp", seqs, runtime::kTpPrefillChunks * cap, false, runtime::tp_staging_rows(kWindow, seqs, cap));
    }
  // Muse Glimmer 1.5: the grid point inside a pass; a chunk's rows, one request's window and those behind its point at most; on two cards a chunk of a shared pass holds half of it
  // and a run that is not cut
  for (const uint32_t cards : {1u, 2u})
    for (uint32_t seqs = 1; seqs <= rm::max_seqs(cards); seqs *= 2, ++cells)
      calls(rm::kPrefillChunk / seqs, true, [&](uint32_t base, uint32_t n, uint32_t snap) {
        const uint32_t tapped = rm::prefill_tap_rows(base, n, snap ? snap : base + n, false).rows;
        CHECK_EQ(tapped, runtime::staged_taps(base, n, snap, base + n, rm::kDflashRing).rows);
        const uint32_t together = seqs * tapped, chunk = cards == 1 ? together : std::min(together, rm::shared_half(seqs * n) + 448u);
        CHECK((seqs == 1 ? tapped : chunk) <= rm::pass_tap_rows(seqs, cards));
      });
  // Inkling 2 Mini: every row of a chunk has its place, whatever the drafter reads of it
  for (const uint32_t rows : {ri::kPrefillRows, ri::kPrefillRowsMax}) {
    const size_t bytes = ri::prefill_sizes(65536, rows, true, {}, true).draft_taps;
    CHECK_EQ(bytes, size_t(rows) * 4 * model::Inkling2Desc::hidden * 2);
    ++cells;
  }
  std::printf("tap_staging_test OK: %zu cells\n", cells);
  return 0;
}
