// flash_split_rule_test - the prompt pass's split rule on the host (runtime/prefill/attn.h): the span count, the span
// the rule takes at Qwen3.8's heads and a tp card's, the int8 forms it picks, and where the passes cut at the grid.
//
// A split chunk of C rows at `pos` runs one work-group a span of kFoldSpan keys over [0, pos + C), its partials in
// their own scratch (PrefillScratch::pf_split_buffer), planned for every span of the deepest chunk of kSplitMaxRows
// rows: PrefillScratchDims::sizes' pf_split holds them at the default and the trained context, one card and a tp card.
// The rule splits every chunk of at most kSplitMaxRows rows from kSplitMinPos at those heads, and never at any other.
// Also a pass's parts (step.h, pass_parts): a call's runs with snapshot points inside, on an engine of one sequence and of
// several, are a pass that step_pass takes; the same slot twice without the point between is none.
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <span>
#include <vector>

#include "check.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/step.h"

using runtime::PrefillBackend;
using runtime::prefill::FlashSplit;
using runtime::prefill::kFoldSpan;

namespace {
void check_parts() {
  namespace pf = runtime::prefill;
  struct Run {
    uint32_t n, snap;
  };
  const std::function<void(uint32_t)> copy = [](uint32_t) {};
  std::array<int, 16> ctl{};   // a Control a part
  const auto pass_of = [&](std::span<const Run> runs, std::span<const uint32_t> base, std::span<const pf::PrefillSlot> slots,
                           bool points) {
    std::vector<pf::PassRun> pass;
    for (const pf::PassPart& t : pf::pass_parts(runs, base))
      pass.push_back({t.row0, t.rows, t.pos, &ctl[pass.size()], slots.empty() ? nullptr : &slots[t.k], nullptr, nullptr,
                      t.to_snap && points ? &copy : nullptr});
    return pass;
  };
  constexpr uint32_t kLen = 65536, kLayers = 64;
  const std::array<pf::PrefillSlot, 3> slots{};
  const std::vector<Run> three{{304, 256}, {65, 0}, {421, 4096 + 384}};
  const std::vector<uint32_t> base{0, 700, 4096};
  for (const size_t n : {size_t(1), size_t(3)}) {   // one run without slots of its own, and three with
    const std::span<const Run> runs(three.data(), n);
    const std::span<const pf::PrefillSlot> of(slots.data(), n == 1 ? 0 : n);
    const std::vector<pf::PassRun> pass = pass_of(runs, base, of, true);
    CHECK_EQ(pass.size(), n == 1 ? size_t(2) : size_t(5));
    CHECK(pf::pass_error(pass, kLen, kLayers) == nullptr);
    CHECK(pass[0].rows == 256 && pass[1].pos == 256 && pass[1].row0 == 256 && pass[1].rows == 48);
    CHECK(pf::pass_error(pass_of(runs, base, of, false), kLen, kLayers) != nullptr);   // no copy of the state between
    CHECK(pf::pass_error(pass, 300, kLayers) != nullptr);
    std::vector<pf::PassRun> gap = pass;
    gap[1].pos += 64;
    CHECK(pf::pass_error(gap, kLen, kLayers) != nullptr);
  }
}
}  // namespace

int main() {
  check_parts();
  setenv("B70_EXTRA_KERNELS", "0", 1);   // the launches of every variant's own binary, whatever the build holds beside it
  static_assert(kFoldSpan > 0 && kFoldSpan % 64 == 0);
  namespace pf = runtime::prefill;
  CHECK_EQ(pf::flash_split_count(0, 1, kFoldSpan), 1u);
  CHECK_EQ(pf::flash_split_count(kFoldSpan - 16, 16, kFoldSpan), 1u);   // the last key is span 0's last
  CHECK_EQ(pf::flash_split_count(kFoldSpan - 16, 17, kFoldSpan), 2u);
  CHECK_EQ(pf::flash_split_count(32768, 16, 2048), 17u);
  CHECK_EQ(pf::flash_split_count(32768, 16, 0), 1u);

  const model::ModelDesc& one = model::qwen38();
  const model::ModelDesc& tp = model::tp_card_desc(one, model::TpCrossing::Folded);
  model::ModelDesc other = one;   // heads no span-fold build is made for
  other.fa_q_heads = 16;
  other.fa_kv_heads = 2;
  CHECK(pf::flash_fold_heads(one) && pf::flash_fold_heads(tp) && !pf::flash_fold_heads(other));

  // {pos, C, the span the rule takes}: every chunk of at most kSplitMaxRows rows from 1024 keys, at any depth.
  struct Case {
    uint32_t pos, C, span;
  };
  const Case cases[] = {{4096, 16, kFoldSpan},   {4096, 64, kFoldSpan},   {4096, 128, kFoldSpan},
                        {32768, 16, kFoldSpan},  {32768, 64, kFoldSpan},  {32768, 128, kFoldSpan},
                        {131072, 16, kFoldSpan}, {131072, 64, kFoldSpan}, {131072, 128, kFoldSpan},
                        {262016, 128, kFoldSpan},
                        {1023, 16, 0},           {1024, 16, kFoldSpan},   {32768, 129, 0}};
  pf::set_flash_split_for_test(FlashSplit::Auto);
  for (const model::ModelDesc* d : {&one, &tp})
    for (const Case& c : cases) {
      const uint32_t span = pf::flash_split_span(*d, c.pos, c.C);
      std::printf("%u / %u heads, pos %6u, %3u rows: span %u (%u spans)\n", d->fa_q_heads, d->fa_kv_heads, c.pos, c.C,
                  span, pf::flash_split_count(c.pos, c.C, span));
      CHECK_EQ(span, c.span);
      // int8 KV: up to 64 rows the split reads the int8 rows in place; l0-int8 scores by int8 split or whole
      CHECK_EQ(pf::kv8_split_in_place(*d, c.pos, c.C), span != 0 && c.C <= 64);
      CHECK(pf::kv8_int8_scores(*d, PrefillBackend::L0Int8, c.pos, c.C));
      CHECK(!pf::kv8_int8_scores(*d, PrefillBackend::L0, c.pos, c.C));
      CHECK_EQ(pf::flash_split_span(other, c.pos, c.C), 0u);
      CHECK(!pf::kv8_int8_scores(other, PrefillBackend::L0Int8, c.pos, c.C));
    }
  // The planned partials hold the deepest split chunk's spans: the unnormalised O, m and l of every span of
  // [0, len) at kSplitMaxRows rows (attn.cc split_area), at 2048 and 4096-row caps, the default and trained context.
  for (const model::ModelDesc* d : {&one, &tp})
    for (const uint32_t len : {32768u, 65536u, 262144u})
      for (const uint32_t cap : {runtime::PrefillScratchDims::kCDefault, runtime::PrefillScratchDims::kCMax}) {
        const uint32_t C = pf::kSplitMaxRows, pos = len - C;
        const size_t n = pf::flash_split_count(pos, C, pf::flash_split_span(*d, pos, C));
        CHECK_EQ(n, size_t(len / kFoldSpan));
        CHECK(runtime::PrefillScratchDims::sizes(len, *d, cap).pf_split >= n * d->fa_q_heads * C * (256 + 2) * 4);
      }
  CHECK_EQ(runtime::PrefillScratchDims::sizes(65536, other, 2048).pf_split, size_t(0));
  // On: from pos 0 (one span), at most kSplitMaxRows rows; Off: never.
  pf::set_flash_split_for_test(FlashSplit::On);
  CHECK_EQ(pf::flash_split_span(one, 0, 16), kFoldSpan);
  CHECK_EQ(pf::flash_split_span(one, 32768, 128), kFoldSpan);
  CHECK_EQ(pf::flash_split_span(one, 32768, 129), 0u);
  pf::set_flash_split_for_test(FlashSplit::Off);
  CHECK_EQ(pf::flash_split_span(one, 32768, 16), 0u);
  pf::set_flash_split_for_test(FlashSplit::Auto);

  // The launches of a whole chunk: {heads, pos, C, backend, cache, paged, launches}.
  struct Launches {
    const model::ModelDesc* d;
    uint32_t pos, C;
    PrefillBackend b;
    runtime::KvCache kv;
    bool paged;
    size_t n;
  };
  using enum PrefillBackend;
  using enum runtime::KvCache;
  const uint32_t deep = pf::kDeepLaunchPos;
  for (const Launches& c : {
           Launches{&one, 0, 4096, L0, Bf16, false, 1}, {&one, deep - 4096, 4096, L0, Bf16, false, 1},
           {&one, deep, 4096, L0, Bf16, false, 4}, {&one, deep, 4096, L0, Int8, false, 4},
           {&one, deep, 1100, L0, Bf16, false, 2},
           {&one, 0, 16384, L0Int8, Int8, false, 2}, {&one, 32768, 16384, L0Int8, Int8, false, 3},   // 8192, 2 x 4096
           {&one, 65536, 16384, L0Int8, Int8, false, 4}, {&one, pf::kDeepInt8Pos, 8192, L0Int8, Int8, false, 8},
           {&one, 65536, 4096, L0, Bf16, true, 1}, {&one, 65536, 4096, L0, Int8, true, 1},   // paged: the 8-row walk
           {&one, 131072, 4096, L0, Bf16, true, 1}, {&one, pf::kPagedInt8Pos, 4096, L0, Int8, true, 2},
           {&tp, 131072, 4096, L0, Int8, true, 1},
           {&one, 0, 4096, L0Int8, Int8, true, 2}, {&one, pf::kPagedPairPos, 4096, L0Int8, Int8, true, 4},
           {&tp, 65536, 4096, L0, Bf16, false, 1}, {&tp, 65536, 4096, L0, Int8, true, 1},
           {&tp, 0, 16384, L0Int8, Int8, false, 8}, {&tp, 0, 4096, L0Int8, Int8, true, 2},
           {&other, 65536, 4096, L0, Bf16, false, 1}}) {
    const size_t n = pf::attn_chunk_launches(*c.d, c.C, c.b, pf::AttnMode::Flash, c.pos, c.kv, c.paged);
    std::printf("%u / %u heads, pos %6u, %5u rows%s: %zu launches\n", c.d->fa_q_heads, c.d->fa_kv_heads, c.pos, c.C,
                c.paged ? ", paged" : "", n);
    CHECK_EQ(n, c.n);
  }

  // Launches of one wave, in a build that holds the walk's second binary for them: from their position on, a chunk's
  // last launch its rest; none without it, and none on int8 scores.
  const auto wave_rows = [&](uint32_t pos, uint32_t left, uint32_t C, bool built, bool int8_scores) {
    return pf::attn_launch_rows(one, pos, left, Bf16, int8_scores, true, pf::attn_wave_from(built, C));
  };
  CHECK_EQ(wave_rows(pf::kWavePos, 4096, 4096, true, false), pf::kWaveRows);
  CHECK_EQ(wave_rows(pf::kWavePos + 3840, 256, 4096, true, false), 256u);
  CHECK_EQ(wave_rows(pf::kWavePos - 4096, 4096, 4096, true, false), 4096u);
  CHECK_EQ(wave_rows(pf::kWavePos, 2048, 2048, true, false), 2048u);
  CHECK_EQ(wave_rows(pf::kPagedInt8Pos, 2048, 2048, true, false), pf::kWaveRows);
  CHECK_EQ(wave_rows(131072, 4096, 4096, false, false), 4096u);
  CHECK_EQ(wave_rows(131072, 4096, 4096, true, true), 1024u);

  // The grid: l0 always, l0-int8 under --deterministic only; the flag leaves the split rule as it is.
  CHECK(pf::prefill_grid(PrefillBackend::L0) && !pf::prefill_grid(PrefillBackend::L0Int8));
  // The stall budget's floor: l0-int8's passes stay past the bf16 switch (704 rows, on the grid), none elsewhere.
  CHECK_EQ(pf::dense_pass_floor(PrefillBackend::L0Int8), 704u);
  CHECK_EQ(pf::dense_pass_floor(PrefillBackend::L0), 0u);
  CHECK(pf::dense_mlp_backend(PrefillBackend::L0Int8, 704) == PrefillBackend::L0Int8);
  pf::set_prefill_row_invariant(true);
  CHECK(pf::prefill_grid(PrefillBackend::L0) && pf::prefill_grid(PrefillBackend::L0Int8));
  CHECK_EQ(pf::flash_split_span(one, 32768, 16), kFoldSpan);
  CHECK_EQ(pf::dense_pass_floor(PrefillBackend::L0Int8), 0u);
  pf::set_prefill_row_invariant(false);
  std::puts("flash_split_rule_test OK");
  return 0;
}
