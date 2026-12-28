// `Engine::prefill` - the chunk walk, the `Control` handoff, and the
// rejections.
//
// This is the plumbing test: it proves that a prefill runs at all, that it
// leaves the engine in a state decode continues from, that the walk is the
// shape the launch arithmetic says it is, and that every precondition throws by
// name rather than striding a buffer. **What it does NOT do is grade the
// numbers** - `prefill_gate_test`, `prefill_consistency_test` and
// `prefill_determinism_test` are the three gates.
//
// argv[1] is the snapshot, per the `B70_TEST_SNAPSHOT` convention (see
// tests/CMakeLists.txt's comment on why every checkpoint test takes it
// explicitly rather than depending on `refs/main`).
#include <cstdint>
#include "chunk_cap_arg.h"
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "model/model_desc.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/buffers.h"
#include "runtime/control.h"
#include "l0/cmdlist.h"
#include "runtime/engine.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/fp32_operands.h"
#include "runtime/prefill/step.h"

namespace {
using model::Qwen35;

constexpr uint32_t kMaxLen = 16384;

// `b70_decode.cc`'s `kBenchPrompt`, cycled - the 42 ids of the committed
// golden prompt `tests/golden/prompts/prose.ids`. Copied rather than included
// because this test must not depend on the CLI's translation unit; using the
// same ids means the smoke test and `--bench --prefill-length` drive the same tokens.
constexpr uint32_t kSeed[] = {
    760,   72103,  506,  37119, 557,   11012, 3213,  310,  6512, 279, 61789, 272, 1072, 2272,
    279,   197616, 2271, 13,    469,   68042, 29123, 7247, 383,  279, 1387,  12615, 1345, 279,
    49813, 78911,  1141, 20459, 13,    3113,  7840,  279,  2981, 1000, 381,  16850, 1495, 13};
constexpr size_t kSeedLen = sizeof(kSeed) / sizeof(kSeed[0]);

std::vector<uint32_t> ids(size_t n) {
  std::vector<uint32_t> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = kSeed[i % kSeedLen];
  return v;
}

// Every rejection is asserted to throw AND to name the thing it is about, so a
// future change that throws for a different reason does not pass silently.
template <class F>
void throws_naming(F&& f, const char* needle, const char* what) {
  try {
    f();
  } catch (const std::exception& e) {
    const std::string msg = e.what();
    if (msg.find(needle) == std::string::npos) {
      std::fprintf(stderr, "%s: threw, but the message does not contain '%s': %s\n", what,
                   needle, msg.c_str());
      CHECK(false);
    }
    std::printf("  rejects %-28s -> %s\n", what, msg.substr(0, 96).c_str());
    return;
  }
  std::fprintf(stderr, "%s: did NOT throw\n", what);
  CHECK(false);
}

// What one prefill leaves behind, for bitwise comparison.
struct State {
  std::vector<uint8_t> logits, gdn, control;
  bool operator==(const State& o) const {
    return logits == o.logits && gdn == o.gdn && control == o.control;
  }
};
State grab(runtime::Engine& e, l0::Context& ctx) {
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  State st;
  auto one = [&](std::vector<uint8_t>& v, const l0::Mem& m) {
    v.resize(m.size());
    imm.copy(v.data(), m.ptr(), m.size());
  };
  one(st.logits, e.prefill_scratch()->logits);
  one(st.gdn, e.buffers().gdn_state);
  one(st.control, e.buffers().control);
  return st;
}

}  // namespace

int main(int argc, char** argv) {
  b70test::take_chunk_cap_arg(argc, argv);   // --chunk-cap 4096 (the test seam)
  const std::string snap =
      argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";

  using runtime::prefill::AttnMode;
  // The process's mode (flash); the
  // sections below that set the composed reference put it back.
  const AttnMode env_mode = runtime::prefill::attn_mode();
  std::printf("attention mode: %s\n", runtime::prefill::attn_mode_name(env_mode));

  // The engines' KV form (B70_KV_CACHE, the Engine's default) goes into every LIVE launch count, as the
  // production counts take it (step_chunk_launches' `kv`): int8 widens each FA layer's raw K/V first, one launch a
  // layer (+16 on Qwen3.8).
  const runtime::KvCache kv = runtime::default_kv_cache();
  const size_t widen = kv == runtime::KvCache::Int8 ? model::qwen38().fa_layers : 0;
  std::printf("KV cache: %s (+%zu launches a chunk)\n", runtime::kv_cache_name(kv), widen);

  l0::Context ctx(0);
  {
  loader::LoadedModel model = loader::load(ctx, snap, kMaxLen);
  runtime::Engine eng(ctx, std::move(model), kMaxLen);
  CHECK(eng.kv_cache() == kv);

  // ---- 1. Nothing prefill-shaped is allocated yet ---------------
  CHECK(eng.prefill_scratch() == nullptr);
  CHECK_EQ(eng.prefill_launches(), size_t(0));
  // int8 KV: 32 KiB of rows + 256 B of scales a position instead of 64 KiB (PersistentDims::sizes). The layout's own
  // sum; buffers_test pins its bytes.
  CHECK_EQ(eng.buffers().persistent_bytes(), runtime::PersistentDims::sizes(kMaxLen, model::qwen38(), kv).total());
  CHECK_EQ(eng.step().kernel_count + eng.step().folded_launches, size_t(774));
  std::printf("R7: persistent %zu B, decode list %zu launches / %zu modules, PrefillScratch"
              " not allocated\n",
              eng.buffers().persistent_bytes(), eng.step().kernel_count,
              eng.step().modules.size());

  // ---- 2. one chunk ------------------------------------------------------
  const uint32_t kShort = 64;
  eng.set_prefill_backend(runtime::PrefillBackend::L0);
  eng.reset();
  eng.prefill(ids(kShort));
  CHECK_EQ(eng.pos(), kShort);
  CHECK(eng.prefill_scratch() != nullptr);

  // The launch arithmetic, pinned. `step_chunk_launches(model::qwen38(), )` is derived from the
  // walk itself (src/runtime/prefill/step.cc's closing block); one chunk from a fresh engine
  // advances the counter by it + 5 for the head (769 + 5 in Flash mode, 945 + 5 composed, at
  // this C: each int4 linear of a chunk this short as ONE pf_gemm_q4 launch), and by the
  // a||b GEMM's B slabs the first prepare_prefill builds (make_route_slabs: one pf_route_slab a GDN layer, 48), and
  // by the SiLU table it writes (one pf_silu_table).
  // If this ever differs, print both and re-derive the arithmetic from the walk.
  const size_t per_chunk =
      runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, kShort, kv);
  const size_t head = runtime::prefill::kStepHeadLaunches;
  const size_t ab_slabs = model::qwen38().gdn_layers;
  CHECK_EQ(per_chunk, size_t(env_mode == AttnMode::Flash ? 769 : 945) + widen);
  CHECK_EQ(head, size_t(5));
  CHECK_EQ(eng.prefill_launches(), per_chunk + head + ab_slabs + 1);
  std::printf("launch arithmetic: %zu L0 per chunk + %zu head + %zu a||b slabs + 1 SiLU table = %zu for one chunk\n",
              per_chunk, head, ab_slabs, eng.prefill_launches());
  // S3: the L0 backend's linears are the slab walk (2 x N/1024 launches each) and its
  // attention's two GEMMs per kv group are pf_gemm launches -- a chunk waits on the host
  // nowhere.
  //
  // The composed attention splits the QK^T GEMM into ROW BLOCKS of 256, so the count is
  // a function of C for the first time; S2a then fuses `pf_silu_mul` into the gate||up slab
  // GEMM's epilogue and every layer loses one launch. 8753 at the C = 2048 the bench and the server run
  // (1 + 48 x 129 + 16 x (120 + 4 x 10), derived from src/runtime/prefill/step.cc's closing
  // block). At C <= 192 every int4 linear is one launch (1 + 48 x 13 + 16 x 20 =
  // 945 composed at this C). The SLM gate/up epilogue keeps one launch through
  // 320 rows; above that, through 384 rows, every linear but gate||up remains fused.
  // the one-card walk runs each GDN layer's A / solve / w, u / A2 as one pf_gdn_intra launch (48 x 3
  // fewer a chunk, both backends; a pipeline stage and the tp card keep the four). Each norm of the walk is the one
  // fused pf_res_norm launch (two a layer).
  // Each GDN layer's rows go to gdn_chunk in 256-row calls (gdn_call_rows), six launches a call: past 256 rows
  // 48 x 6 a further call (gdn_calls below).
  const auto gdn_calls = [](uint32_t C) { return size_t(48) * 6 * ((C + 255) / 256 - 1); };
  runtime::prefill::set_attn_mode_for_test(AttnMode::Composed);
  CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, kShort),
           size_t(945));
  CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 2048),
           size_t(8753) + gdn_calls(2048));
  // in Flash mode attention is ONE launch per FA layer, so a chunk drops by
  // 16 x (attn_chunk_launches_composed(C) - 1): 8129 on L0 at C = 1000 (drop 368) and 2048 (drop 624),
  // 1 + 48 x 129 + 16 x 121 (derived); at C = 64 (drop 176) L0 is 769 (1 + 48 x 13 + 16 x 9, one
  // pf_gemm_q4 launch a linear). The SLM epilogue keeps L0 at 769 through C = 320 (the SLM gate/up epilogue is one
  // launch); at C = 321 it is 5057 (gate||up's 68 slab launches: 1 + 48 x 80 + 16 x 76). through
  // C = kInt8Bf16MlpMaxRows l0-int8 runs every linear on the l0 walk, so it counts as L0 there, and above 3937: each
  // linear is an h8 walk (the quantiser, then as many 1024-column slabs a launch pair as the w8 slab holds,
  // linear_i8_launches) - gate||up 1 + 2 x 12 and down 1 + 2 x 5 against l0's 68 + 10, and qkv||z
  // 1 + 2 x 6, q||k||v 1 + 2 x 5, out_proj / o_proj 1 + 2 x 3 against 32, 28 and 10:
  // 8129 - 64 x 42 - 48 x 22 - 16 x 20 - 128, the 128 the quantisers no layer launches: gate||up's (the
  // post-attention norm writes its int8 rows), out_proj's (the GDN head writes them) and o_proj's (the gate does);
  // with the operands from fp32 (fp32_fused_operands()) the input norm writes qkv||z's / q||k||v's int8 rows, one
  // quantiser less a layer: 3873.
  for (runtime::PrefillBackend b : {runtime::PrefillBackend::L0, runtime::PrefillBackend::L0Int8})
    for (uint32_t C : {kShort, 250u, 300u, 320u, 321u, 1000u, 2048u}) {
      runtime::prefill::set_attn_mode_for_test(AttnMode::Composed);
      const size_t composed = runtime::prefill::step_chunk_launches(model::qwen38(), b, C);
      runtime::prefill::set_attn_mode_for_test(AttnMode::Flash);
      const size_t flash = runtime::prefill::step_chunk_launches(model::qwen38(), b, C);
      const size_t drop =
          16 * (runtime::prefill::attn_chunk_launches_composed(model::qwen38(), C, b) - 1);
      std::printf("  %s C = %4u: composed %zu, flash %zu (drop %zu)\n",
                  runtime::prefill_backend_name(b), C, composed, flash, drop);
      CHECK_EQ(composed - flash, drop);
      const bool l0 = b == runtime::PrefillBackend::L0;
      const bool l0_walk = l0 || C <= runtime::prefill::kInt8Bf16MlpMaxRows;
      const size_t h8 = runtime::prefill::fp32_fused_operands() ? 3873 : 3937;
      CHECK_EQ(flash, size_t(!l0_walk ? h8 : C <= 320u ? 769 : C == 321u ? 5057 : 8129) + gdn_calls(C));
      CHECK_EQ(drop, size_t(C <= 256u ? 176 : C <= 321u ? 240 : C == 1000u ? 368 : 624));
    }
  runtime::prefill::set_attn_mode_for_test(env_mode);
  // A short chunk deep in the cache splits its attention at any depth (its partials have their own scratch) - one
  // merge launch more a FA layer, and with int8 KV up to 64 rows read in place (no kv8_widen); 128 rows widen and
  // merge. Live: a 64-row chunk at pos 1024 (kSplitMinPos) after a 1024-id prefill advances the counter by the count
  // at that pos.
  if (env_mode == AttnMode::Flash) {
    using runtime::KvCache;
    CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, kShort,
                                                   KvCache::Bf16, 32768), size_t(769 + 16));
    CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, kShort,
                                                   KvCache::Int8, 32768), size_t(769 + 16));
    CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 128,
                                                   KvCache::Int8, 32768), size_t(769 + 32));
    CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 128,
                                                   KvCache::Bf16, 131072), size_t(769 + 16));
    CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 2048, kv, 32768),
             runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 2048, kv));
    eng.reset();
    eng.prefill(ids(1024));
    const size_t before = eng.prefill_launches();
    eng.prefill(ids(kShort), kShort);
    CHECK_EQ(eng.prefill_launches() - before,
             runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, kShort, kv, 1024) +
                 head);
    std::printf("split attention: a %u-row chunk at pos 1024 splits: %zu launches (+16 merges%s)\n", kShort,
                eng.prefill_launches() - before, kv == KvCache::Int8 ? ", no widening" : "");
    // --deterministic (prefill_row_invariant): the split is the same (the span fold keeps a row's bits in a split chunk),
    // and l0-int8 keeps the h8 walk at every chunk size.
    runtime::prefill::set_prefill_row_invariant(true);
    for (const uint32_t C : {kShort, 128u, 2048u}) {
      for (const KvCache f : {KvCache::Bf16, KvCache::Int8}) {
        const size_t inv = runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, C, f, 32768);
        runtime::prefill::set_prefill_row_invariant(false);
        CHECK_EQ(inv, runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, C, f, 32768));
        runtime::prefill::set_prefill_row_invariant(true);
      }
      CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0Int8, C),
               size_t(runtime::prefill::fp32_fused_operands() ? 3873 : 3937) + gdn_calls(C));
    }
    runtime::prefill::set_prefill_row_invariant(false);
    eng.reset();
    eng.prefill(ids(kShort));   // section 2's state again, for the handoff below
  }
  // l0-int8 is L0 but for the int4 linears - every one - which are the h8
  // walk: the activation quantiser, then as many 1024-column slabs a launch pair as the w8 slab holds - 42 fewer a
  // layer in the MLP, 22 in a GDN layer's mixer and 20 in an FA layer's, and the 64 gate||up and 64 out_proj / o_proj
  // quantisers whose rows the norm, GDN head and gate write: -4192 a chunk, -4256 with the operands from fp32 (the
  // input norm writes qkv's int8 rows too) - above kInt8Bf16MlpMaxRows (at or below, every linear is the l0 walk's
  // and the chunk is L0's).
  {
    runtime::PrefillBackend b{};
    CHECK(runtime::parse_prefill_backend("l0-int8", b) && b == runtime::PrefillBackend::L0Int8);
    CHECK(std::string(runtime::prefill_backend_name(runtime::PrefillBackend::L0Int8)) ==
          "l0-int8");
    CHECK(!runtime::parse_prefill_backend("sycl-tla", b));
    const size_t h8_less = runtime::prefill::fp32_fused_operands() ? 4256 : 4192;
    for (uint32_t C : {640u, 641u, 1000u, 2048u})
      CHECK_EQ(runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0Int8, C) +
                   (C > runtime::prefill::kInt8Bf16MlpMaxRows ? h8_less : 0),
               runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, C));
    std::printf("l0-int8 backend: %zu launches at C = %u and %zu at C = 2048 (L0 - %zu)\n",
                runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0Int8, kShort),
                kShort, runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0Int8, 2048),
                h8_less);
  }
  std::printf("L0 backend: %zu launches at C = %u and %zu at C = 2048 (8 QK^T row blocks)\n",
              runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, kShort), kShort,
              runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 2048));

  // ---- 3. the Control handoff, exactly as argmax_stage2 leaves it ---------
  const runtime::Control* c = eng.buffers().control.as<runtime::Control>();
  CHECK(c->cur_token[0] < Qwen35::kVocabUsed);
  CHECK_EQ(c->out_token[0], c->cur_token[0]);
  std::printf("handoff: pos %u, cur_token %u == out_token %u (< kVocabUsed %u)\n", eng.pos(),
              c->cur_token[0], c->out_token[0], Qwen35::kVocabUsed);

  // ---- 4. decode continues from prefill's state --------------------------
  const std::vector<uint32_t> gen = eng.generate(8);
  CHECK_EQ(gen.size(), size_t(8));
  for (uint32_t id : gen) CHECK(id < Qwen35::kVocabUsed);
  CHECK_EQ(eng.pos(), kShort + 8);
  std::printf("generate(8) after prefill:");
  for (uint32_t id : gen) std::printf(" %u", id);
  std::printf("   (pos %u)\n", eng.pos());

  // ---- 5. multi-chunk with a ragged tail ---------------------------------
  eng.reset();
  eng.prefill(ids(200), /*chunk=*/64);           // 64 + 64 + 64 + 8
  CHECK_EQ(eng.pos(), uint32_t(200));
  std::printf("multi-chunk: 200 ids at chunk 64 (3 full + a ragged 8) -> pos %u,"
              " cumulative launches %zu\n", eng.pos(), eng.prefill_launches());

  // ---- 6. incremental prefill: two calls extend one session --------------
  eng.reset();
  eng.prefill(ids(32));
  CHECK_EQ(eng.pos(), uint32_t(32));
  eng.prefill(ids(16));
  CHECK_EQ(eng.pos(), uint32_t(48));
  std::printf("incremental: prefill(32) then prefill(16) -> pos %u\n", eng.pos());

  // ---- 7. the rejections -------------------------------------------------
  throws_naming([&] { eng.prefill({}); }, "no ids", "empty ids");
  throws_naming([&] { eng.prefill(ids(8), 5000); }, "chunk cap", "chunk > the chunk cap");
  // the cap is 2048, 4096, 8192 or 16384, and sized once - after the scratch exists another cap
  // is refused, the same one accepted.
  throws_naming([&] { eng.set_prefill_chunk_cap(3072); }, "is not 2048", "chunk cap 3072");
  if (eng.prefill_chunk_cap() == 2048u) {
    throws_naming([&] { eng.set_prefill_chunk_cap(4096); }, "before prepare_prefill", "cap after the scratch");
    eng.set_prefill_chunk_cap(2048);
    throws_naming([&] { eng.prefill(ids(8), 4096); }, "chunk cap 2048", "chunk 4096 at cap 2048");
  }
  throws_naming([&] { eng.prefill({Qwen35::kVocab}); }, "vocabulary", "id == kVocab");
  eng.reset();
  throws_naming([&] { eng.prefill(ids(size_t(kMaxLen) + 1)); }, "max_len",
                "more ids than max_len");

  // ---- 8. the L0 backend's launch arithmetic, MEASURED --------
  // Section 2 measures one chunk from a fresh engine; this one measures it again after
  // sections 3-7 have used the engine. One chunk on L0 from a reset must advance the SAME
  // counter by `step_chunk_launches(model::qwen38(), L0, C) + kStepHeadLaunches` (769 + 5 = 774
  // at this C in Flash mode, 945 + 5 composed, derived from src/runtime/prefill/step.cc's closing block). The delta
  // is taken rather than the absolute, because `prefill_launches()` is cumulative
  // over the engine's whole life and sections 2-7 already spent some of it.
  for (uint32_t C : {kShort, 250u, 300u}) {
    const size_t l0_before = eng.prefill_launches();
    eng.set_prefill_backend(runtime::PrefillBackend::L0);
    eng.reset();
    eng.prefill(ids(C));
    CHECK_EQ(eng.pos(), C);
    const size_t l0_delta = eng.prefill_launches() - l0_before;
    const size_t l0_want =
        runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, C, kv) +
        runtime::prefill::kStepHeadLaunches;
    // Print the prediction and live count before asserting so a wrong launch count is visible.
    std::printf("L0 live: one chunk of %u ids advanced the L0 counter by %zu launches;"
                " the arithmetic says %zu (%zu per chunk + %zu head)\n",
                C, l0_delta, l0_want,
                runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, C, kv),
                runtime::prefill::kStepHeadLaunches);
    CHECK_EQ(l0_delta, l0_want);
    const size_t flash_count = 774 + widen + gdn_calls(C);
    CHECK_EQ(l0_want, env_mode == AttnMode::Flash ? flash_count : flash_count + (C <= 256u ? 176 : 240));
  }

  // The shape that S3 actually changed: C = 2048 is eight QK^T row blocks, so the
  // same counter must advance by 8129 + 5 (composed: 8753 + 5). One chunk, so the ragged-tail arithmetic is
  // not in the way -- exactly the C = 64 measurement above at the bench's width.
  const size_t wide_before = eng.prefill_launches();
  eng.reset();
  eng.prefill(ids(2048), /*chunk=*/2048);
  CHECK_EQ(eng.pos(), uint32_t(2048));
  const size_t wide_delta = eng.prefill_launches() - wide_before;
  const size_t wide_want =
      runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 2048, kv) +
      runtime::prefill::kStepHeadLaunches;
  std::printf("L0 live: one chunk of 2048 ids advanced the L0 counter by %zu launches;"
              " the arithmetic says %zu (%zu per chunk + %zu head)\n",
              wide_delta, wide_want,
              runtime::prefill::step_chunk_launches(model::qwen38(), runtime::PrefillBackend::L0, 2048, kv),
              runtime::prefill::kStepHeadLaunches);
  CHECK_EQ(wide_delta, wide_want);
  CHECK_EQ(wide_want, size_t(env_mode == AttnMode::Flash ? 8134 : 8758) + widen + gdn_calls(2048));
  }   // the first engine is gone: the check below needs fresh ones

  // ---- 9. a composed session after a flash session ----
  // The lazy pf_s / pf_p must be built on first composed use, not assumed. Engine 1, fresh:
  // flash, then reset() and composed. Engine 2, fresh: composed, then reset() and flash.
  // Each mode's two outputs (last logits, GDN state, Control) must be bitwise equal: the
  // first-in-a-fresh-engine run against the run that follows the other mode.
  // Int8 KV prefills through the flash attention only (attn.cc, require_kv8_path) - the composed
  // attention is the bf16-KV reference, so this section is bf16's.
  if (kv == runtime::KvCache::Int8) {
    std::printf("review focus: skipped at int8 KV (the composed attention is the bf16-KV reference)\n");
  } else {
    const std::vector<uint32_t> prose(kSeed, kSeed + kSeedLen);
    State flash1, comp1, comp2, flash2;
    {
      runtime::Engine e(ctx, loader::load(ctx, snap, kMaxLen), kMaxLen);
      runtime::prefill::set_attn_mode_for_test(AttnMode::Flash);
      e.reset();
      e.prefill(prose);
      CHECK_EQ(e.prefill_scratch()->pf_s_bytes(), size_t(0));
      flash1 = grab(e, ctx);
      runtime::prefill::set_attn_mode_for_test(AttnMode::Composed);
      e.reset();
      e.prefill(prose);
      CHECK(e.prefill_scratch()->pf_s_bytes() > 0);
      comp1 = grab(e, ctx);
      std::printf("review focus, engine 1 (%s): flash then composed; pf_s built on first"
                  " composed use (%zu B)\n", runtime::prefill_backend_name(e.prefill_backend()),
                  e.prefill_scratch()->pf_s_bytes());
    }
    {
      runtime::Engine e(ctx, loader::load(ctx, snap, kMaxLen), kMaxLen);
      runtime::prefill::set_attn_mode_for_test(AttnMode::Composed);
      e.reset();
      e.prefill(prose);
      comp2 = grab(e, ctx);
      runtime::prefill::set_attn_mode_for_test(AttnMode::Flash);
      e.reset();
      e.prefill(prose);
      flash2 = grab(e, ctx);
    }
    runtime::prefill::set_attn_mode_for_test(env_mode);
    const bool fl = flash1 == flash2, co = comp1 == comp2;
    std::printf("review focus: flash fresh == flash after composed: %s; composed fresh =="
                " composed after flash: %s; flash != composed logits: %s\n",
                fl ? "bitwise" : "DIFFER", co ? "bitwise" : "DIFFER",
                flash1.logits != comp1.logits ? "yes (two paths)" : "no");
    CHECK(fl);
    CHECK(co);
  }

  std::puts("prefill_smoke_test OK");
  return 0;
}
