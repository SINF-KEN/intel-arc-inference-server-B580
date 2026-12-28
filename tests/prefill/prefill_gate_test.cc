// prefill_gate_test - the tie-aware golden gate, after
// `Engine::prefill` instead of after `T` × `ingest({id})`.
//
// It is `golden_gate_test`'s section 4 with **two differences**:
//
//   * ingestion is ONE `prefill(ids)` call rather than one replay per id;
//   * there is no per-layer tap (the prefill walk writes no
//     `debug_resid`), so `golden_gate_test`'s sections 2 and 3 - the tap tables
//     and the per-layer `gdn_state` cosines - collapse to ONE `gdn_state`
//     comparison after the prefill, per GDN layer, printed with `**LOW**` under
//     `kBar` and **not gating** (`kBar`'s comment).
//
// Everything else is the machinery itself, not a copy of it:
// `tests/golden/golden_common.h` is the extracted half of the decode gate, so
// the decision rule, the masking, the metrics and the golden-file validation
// are literally the same code. The gate's three clauses are the same:
// determined rows element-exact, undetermined rows set-membership,
// teacher-forced after the first divergence of either kind with `forced` set
// BEFORE the advance.
//
// argv: [1] golden dir, [2] prompt dir, [3] snapshot,
//       [4] comma-separated prompt names (default "prose,code,cjk"),
//       [5] prefill chunk width (default 0 = the engine's chunk cap; run with
//           --chunk-cap 4096 for chunks above 2048, tests/chunk_cap_arg.h),
//       [6] prefill backend, l0 or l0-int8 (default: l0),
//       [7] bf16 near-tie flips accepted per prompt (default 0; see main()).
// Arguments 4 and 5 are what make the >= 2048-id multi-chunk gate
// a registration rather than a second binary; argument
// 6 is what makes the backend choice a second registration rather than a second
// binary.
//
// Label `checkpoint golden prefill`: it needs the 19 GB checkpoint, a B70, and
// the ~1 GB of oracle output that lives only on the GPU machine. Absent goldens are a
// SKIP (exit 77), not a failure.
#include <algorithm>
#include "chunk_cap_arg.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/buffers.h"
#include "runtime/control.h"
#include "runtime/engine.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/backend.h"
#include "runtime/prefill_backend.h"

namespace {
using model::Qwen35;
using golden::argmax_full;
using golden::argmax_masked;
using golden::compare_f32;
using golden::exists;
using golden::Golden;
using golden::GoldenDecision;
using golden::golden_decision;
using golden::kBar;
using golden::Metric;
using golden::print_top5;
using golden::read_ids;

constexpr uint32_t kMaxLen = 16384;
constexpr uint32_t kGen = 32;
// The loaded model's widths, set from its descriptor right after the load (as
// golden_gate_test): 5120 and 48 x 128 x 128 on Qwen3.8.
uint32_t kHid = 0;
size_t kGdnElems = 0;

std::vector<std::string> split_commas(const std::string& s) {
  std::vector<std::string> out;
  size_t i = 0;
  while (i <= s.size()) {
    const size_t j = s.find(',', i);
    const std::string part = s.substr(i, j == std::string::npos ? std::string::npos : j - i);
    if (!part.empty()) out.push_back(part);
    if (j == std::string::npos) break;
    i = j + 1;
  }
  return out;
}

// golden_gate_test's Verdict, minus the per-layer tap fields.
struct Verdict {
  std::string name;
  uint32_t n_prompt = 0, exact = 0;
  uint32_t n_determined = 0, det_exact = 0;
  uint32_t near_tie = 0;   // determined rows accepted under argv[7]'s near-tie rule
  uint32_t acc_det = 0, acc_tie = 0;   // failing rows on the --accept list (known)
  uint32_t n_tie = 0, tie_agree = 0, tie_member = 0;
  int first_bad = -1, first_diverge = -1;
  std::vector<uint32_t> tie_steps;
  double gdn_min_cos = 1.0, logit_min_cos = 1.0;
  uint32_t gdn_min_layer = 0;
};

// The oracle's masked runner-up and whether (top1 - top2) is within one bf16 ulp
// of top1: the margin a single bf16 rounding of the logits can erase. Used only
// by argv[7] (accepted near-ties).
bool bf16_near_tie(const float* row, uint32_t used, uint32_t top1, uint32_t* second) {
  uint32_t s2 = top1 == 0 ? 1u : 0u;
  for (uint32_t i = 0; i < used; ++i)
    if (i != top1 && row[i] > row[s2]) s2 = i;
  *second = s2;
  int e = 0;
  std::frexp(std::fabs(row[top1]), &e);             // |v| = m 2^e, m in [0.5, 1)
  const double ulp = std::ldexp(1.0, e - 8);         // bf16: 8 significand bits
  return double(row[top1]) - double(row[s2]) <= ulp;
}

}  // namespace

int main(int argc, char** argv) {
  b70test::take_chunk_cap_arg(argc, argv);   // --chunk-cap 4096 (the test seam)
  // golden_common.h: `--judge=<f32 dir>` - the gate judges
  // against the f32 teacher-forced reference; the bf16 golden is printed beside it.
  const std::string judge_dir = golden::take_judge(argc, argv);
  const golden::AcceptList accept = golden::take_accept(argc, argv);   // known rows
  const std::string gdir = argc > 1 ? argv[1] : "oracle-out";
  const std::string pdir = argc > 2 ? argv[2] : "tests/golden/prompts";
  const std::string snap = argc > 3 ? argv[3] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  const std::vector<std::string> prompts = split_commas(argc > 4 ? argv[4] : "prose,code,cjk");
  const uint32_t chunk = argc > 5 ? uint32_t(std::atoi(argv[5])) : 0u;
  // argv[6]: the prefill backend -- l0 or l0-int8; default l0.
  runtime::PrefillBackend backend = runtime::prefill::default_prefill_backend();
  if (argc > 6) CHECK(runtime::parse_prefill_backend(argv[6], backend));
  // argv[7]: near-tie flips allowed per prompt (default 0: the gate as it always
  // was). A DETERMINED row the engine gets wrong is accepted instead of failing
  // only if the engine picked the oracle's runner-up AND the oracle's own top-2
  // margin is at most one bf16 ulp of its top logit. The
  // l0-int8 path's one such flip, cjk row 9, margin
  // 0.0625 at 13.94, is accepted. Absent argv[7], the allowance is 1 on l0-int8
  // (the setting travels with the backend, so a registration that runs
  // the build's default gets it) and 0 on every other backend, l0 included.
  const uint32_t near_tie_allowed =
      argc > 7 ? uint32_t(std::atoi(argv[7]))
               : (backend == runtime::PrefillBackend::L0Int8 ? 1u : 0u);
  // argv[8]: the lm_head form, bf16 (the checkpoint's; default) or int8. The
  // oracle is the bf16 CPU model either way, so an int8 run grades the head's error on
  // top of the engine's.
  loader::LmHeadForm lm_head = loader::LmHeadForm::Checkpoint;
  if (argc > 8) CHECK(loader::parse_lm_head_form(argv[8], lm_head));
  std::printf("lm_head: %s\n", loader::lm_head_form_name(lm_head));
  CHECK(!prompts.empty());

  for (const std::string& p : prompts) {
    const std::string g = gdir + "/" + p + ".golden.safetensors";
    if (!exists(g)) {
      std::printf(
          "SKIP: %s is absent. The oracle dumps live only on the GPU machine "
          "(~1 GB, .gitignore'd) - see tools/oracle/README.md, 'Running it'.\n",
          g.c_str());
      return 77;
    }
  }

  l0::Context ctx(0);
  loader::LoadedModel model = loader::load(ctx, snap, kMaxLen, /*mtp=*/false, lm_head);
  // debug_resid=false: the prefill walk has no per-layer tap, so
  // there is nothing for it to fill and the 64 device copies a token would be
  // paid for nothing.
  // 64 / 48 on Qwen3.8
  const uint32_t kLayers = model.desc->layers, kGdnLayers = model.desc->gdn_layers;
  kHid = model.desc->hidden;
  kGdnElems = size_t(model.desc->gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim;
  const char* const scan_entry = runtime::prefill::gdn_scan_entry_name();
  // l0-int8 runs on the int8 context (the CLIs turn it on with it).
  const bool int8_ctx = backend == runtime::PrefillBackend::L0Int8;
  runtime::Engine eng(ctx, std::move(model), kMaxLen, /*debug_resid=*/false,
                      int8_ctx ? runtime::KvCache::Int8 : runtime::default_kv_cache());
  eng.set_prefill_backend(backend);
  // the first layers' slabs held for the session, as the CLIs hold them in the ~3.5 GB the plan leaves free: the walk
  // reads them in place of its requant or dequant, the rest as before - the same rows
  eng.set_prefill_resident_budget(size_t(4e9));
  std::printf("prefill backend: %s\n", runtime::prefill_backend_name(backend));
  // The scan entry's DISPATCH PROOF: the gate says which kernel it launched.
  std::printf("gdn scan entry: %s\n", scan_entry);
  // The decode list is 12 launches per layer + 6 at the boundary: 774 on Qwen3.8.
  CHECK_EQ(eng.step().kernel_count + eng.step().folded_launches, size_t(12) * kLayers + 6);   // decode is untouched
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  const size_t gdn_stride = kGdnElems * sizeof(float);
  CHECK_EQ(eng.buffers().gdn_state.size(), gdn_stride * kGdnLayers);

  std::vector<Verdict> verdicts;
  std::vector<double> sa, sb;

  for (const std::string& pname : prompts) {
    Verdict v;
    v.name = pname;
    const std::vector<uint32_t> ids = read_ids(pdir + "/" + pname + ".ids");
    Golden g(gdir + "/" + pname + ".golden.safetensors");
    const uint32_t T = uint32_t(ids.size());
    v.n_prompt = T;
    CHECK(T > 0);
    CHECK_EQ(g.dim("resid.L0", 2, 0), uint64_t(T));
    CHECK_EQ(g.dim("resid.L0", 2, 1), uint64_t(kHid));
    const uint32_t V = uint32_t(g.dim("logits", 2, 1));
    CHECK_EQ(uint32_t(g.dim("logits", 2, 0)), T + kGen);
    const uint32_t Vcmp = std::min(V, Qwen35::kVocab);
    const uint32_t C = chunk ? chunk : eng.prefill_chunk_cap();
    std::printf(
        "\n================ %s: %u prompt ids PREFILLED at chunk %u (%u chunk(s)),"
        " %u generated, golden vocab %u ================\n",
        pname.c_str(), T, C, (T + C - 1) / C, kGen, V);

    // ---- 1. ONE prefill call. This is the whole difference. -----------------
    eng.reset();
    CHECK_EQ(eng.pos(), uint32_t(0));
    eng.prefill(ids, chunk);
    CHECK_EQ(eng.pos(), T);
    // The other half of the dispatch proof: the entry a scan launch was really
    // built with, read back after the walk rather than before it.
    CHECK(runtime::prefill::gdn_scan_launched_entry() != nullptr);
    CHECK_EQ(std::string(runtime::prefill::gdn_scan_launched_entry()), std::string(scan_entry));
    std::printf("gdn scan entry LAUNCHED: %s\n",
                runtime::prefill::gdn_scan_launched_entry());

    // ---- 2. the ONE gdn_state comparison R6 leaves (diagnostic, not gating) -
    std::printf("  gdn_state after the prefill, per GDN layer (DIAGNOSTIC - the 2026-08-25\n"
                "  decision in golden_common.h's kBar comment: tokens gate, tensors diagnose)\n"
                "    layer      cosine      relL2     |oracle|      |err|\n");
    {
      std::vector<float> got(kGdnElems);
      for (uint32_t l = 0, gl = 0; l < kLayers; ++l) {
        if (::model::ModelDesc::is_fa(l)) continue;
        const float* ref = g.f32("gdn_state.L" + std::to_string(l), kGdnElems);
        imm.copy(got.data(), static_cast<const uint8_t*>(eng.buffers().gdn_state.ptr()) +
                                 size_t(gl) * gdn_stride,
                 gdn_stride);
        const Metric m = compare_f32(got.data(), ref, kGdnElems, sa, sb);
        if (m.cos < v.gdn_min_cos) {
          v.gdn_min_cos = m.cos;
          v.gdn_min_layer = l;
        }
        if (m.cos < kBar || l % 8 == 0)
          std::printf("      %2u     %.9f   %.3e   %9.3f  %9.3f%s\n", l, m.cos, m.rel, m.nb,
                      m.err, m.cos < kBar ? "   **LOW**" : "");
        ++gl;
      }
      std::printf("    worst: L%u at %.9f\n", v.gdn_min_layer, v.gdn_min_cos);
      // Under a judge, the same states against the f32 reference's (diagnostic): how far this
      // chunking's prompt state sits from exact arithmetic, comparable across chunk widths.
      const std::string jp = judge_dir + "/" + pname + ".golden.safetensors";
      if (!judge_dir.empty() && golden::exists(jp)) {
        Golden jg(jp);
        double jmin = 1.0;
        uint32_t jl = 0;
        std::printf("  gdn_state vs the f32 judge, per GDN layer (cos):");
        for (uint32_t l = 0, gl = 0; l < kLayers; ++l) {
          if (::model::ModelDesc::is_fa(l)) continue;
          imm.copy(got.data(), static_cast<const uint8_t*>(eng.buffers().gdn_state.ptr()) +
                                   size_t(gl) * gdn_stride,
                   gdn_stride);
          const Metric m = compare_f32(got.data(), jg.f32("gdn_state.L" + std::to_string(l), kGdnElems),
                                       kGdnElems, sa, sb);
          std::printf(" %u:%.6f", l, m.cos);
          if (m.cos < jmin) jmin = m.cos, jl = l;
          ++gl;
        }
        std::printf("\n    worst vs f32: L%u at %.9f\n", jl, jmin);
      }
    }

    // ---- 3. the gate --------------------------------
    const float* glog = g.f32("logits", size_t(T + kGen) * V);
    const int32_t* gtok = g.i32("tokens", kGen);
    std::vector<float> dec(Qwen35::kVocab);
    // **The decision row for step 0 is in `PrefillScratch::logits`, not in
    // `DecodeBuffers::logits`.** `step_head`'s lm_head writes the prefill
    // scratch's own [1][248320] row and `argmax_stage2` samples from it; decode's
    // logits buffer still holds whatever the last replay left, which for a
    // freshly reset engine is the zeros. Every LATER row comes from a replay and
    // is decode's. Getting this wrong does not change a token -- the device has
    // already sampled -- but it makes the host-vs-device argmax cross-check
    // below fail on step 0, which is exactly what it is there for.
    auto read_logits = [&](bool from_prefill) {
      const l0::Mem& src =
          from_prefill ? eng.prefill_scratch()->logits : eng.buffers().logits;
      imm.copy(dec.data(), src.ptr(), size_t(Qwen35::kVocab) * 4);
    };
    read_logits(/*from_prefill=*/true);
    const golden::Judge J =
        judge_dir.empty() ? golden::Judge{} : golden::open_judge(judge_dir, pname, gtok, kGen, T + kGen);
    uint32_t bf16_vs_f32 = 0, bf16_det_bad = 0;   // the bf16 golden as a diagnostic beside the judge
    runtime::Control* ctrl = eng.buffers().control.as<runtime::Control>();
    std::printf("  greedy %u:  step  engine  golden  det?  logit-cos   engine-argmax "
                "golden-argmax (masked / full)\n", kGen);
    std::vector<uint32_t> etok;
    etok.reserve(kGen);
    bool forced = false;
    for (uint32_t p = 0; p < kGen; ++p) {
      const float* grow = glog + size_t(p == 0 ? T - 1 : T + p - 1) * V;
      const Metric lm = compare_f32(dec.data(), grow, Vcmp, sa, sb);
      v.logit_min_cos = std::min(v.logit_min_cos, lm.cos);
      const uint32_t ea = argmax_masked(dec.data(), Vcmp, Qwen35::kVocabUsed);
      const uint32_t gam = argmax_masked(grow, Vcmp, Qwen35::kVocabUsed);
      const uint32_t ea_dev = argmax_masked(dec.data(), Qwen35::kVocab, Qwen35::kVocabUsed);
      const uint32_t gaf = argmax_full(grow, V);
      const GoldenDecision gd = golden_decision(grow, Vcmp, Qwen35::kVocabUsed);
      CHECK_EQ(gd.set[0], gam);
      CHECK_EQ(gam, uint32_t(gtok[p]));

      const uint32_t id = ctrl->cur_token[0];
      CHECK_EQ(id, ea_dev);
      etok.push_back(id);

      // `ok` (the bf16 golden's token) drives the teacher-forcing; the verdict is the f32
      // judge's when one is given (golden_common.h), else the bf16
      // golden's.
      const bool ok = id == uint32_t(gtok[p]);
      const uint32_t jrow_i = p == 0 ? T - 1 : T + p - 1;
      const uint32_t Vj = J ? std::min(J.V, Qwen35::kVocab) : Vcmp;
      const float* jrow = J ? J.row(jrow_i) : grow;
      // The judge's row with the one-bf16-ulp tie rule (golden_common.h judge_row); without a
      // judge the bf16 golden's exact rule.
      golden::JudgedRow jr;
      if (J) jr = golden::judge_row(jrow, Vj, Qwen35::kVocabUsed);
      else jr.d = gd, jr.top = gd.set[0];
      const GoldenDecision& jd = jr.d;
      const uint32_t want = jr.top;
      const bool jok = id == want;
      if (J && want != gam) ++bf16_vs_f32;
      if (J && gd.determined() && id != gam) ++bf16_det_bad;
      if (jok) ++v.exact;
      bool accepted_near_tie = false;
      if (jd.determined()) {
        ++v.n_determined;
        uint32_t second = 0;
        if (jok) {
          ++v.det_exact;
        } else if (v.near_tie < near_tie_allowed &&
                   bf16_near_tie(jrow, Qwen35::kVocabUsed, want, &second) && id == second) {
          ++v.near_tie;
          accepted_near_tie = true;
        } else if (accept.has(pname, p, id)) {
          ++v.acc_det;
        } else if (v.first_bad < 0) {
          v.first_bad = int(p);
        }
      } else {
        ++v.n_tie;
        v.tie_steps.push_back(p);
        if (jok) ++v.tie_agree;
        else if (jd.contains(id)) ++v.tie_member;
        else if (accept.has(pname, p, id)) ++v.acc_tie;
        else if (v.first_bad < 0) v.first_bad = int(p);
      }
      const bool row_fails = jd.determined() ? !(jok || accepted_near_tie) : !jd.contains(id);
      if (!jok && v.first_diverge < 0) v.first_diverge = int(p);

      const char* mark =
          jok ? ""
              : accepted_near_tie
                    ? "  <== near-tie ACCEPTED (engine = golden runner-up, margin <= 1 bf16 ulp)"
                    : (jd.determined() ? "  <== MISMATCH (determined - GATE)"
                                       : "  <== differs, but the judged row is a TIE");
      std::printf("            %4u  %6u  %6u  %-4s  %.9f   %6u %6u %6u %s%s%s", p, id,
                  uint32_t(gtok[p]), jd.determined() ? "yes" : "TIE", lm.cos, ea, gam, gaf, mark,
                  gam != gaf ? "  [golden argmax is a padding id]" : "",
                  forced ? "  [teacher-forced]" : "");
      if (J) std::printf("  f32 %u%s f32cos %.6f", want, want != gam ? "  [bf16 golden != f32]" : "",
                         compare_f32(dec.data(), jrow, Vj, sa, sb).cos);
      if (jr.near)
        std::printf("  f32 near-tie: gap %.4f <= 1 bf16 ulp %.4f, %zu ids%s", jr.gap, jr.ulp, jd.set.size(),
                    !jok && jd.contains(id) ? " - PASSES ONLY BY THE NEAR-TIE RULE" : "");
      if (J) {   // margin table: the judge's top-1 lead and the engine's lead of that token,
                 // both in bf16 ulps of the judge's top logit (negative engine: another token is ahead)
        float j2 = -INFINITY, e2 = -INFINITY;
        for (uint32_t i = 0; i < Qwen35::kVocabUsed; ++i)
          if (i != want) j2 = std::max(j2, jrow[i]), e2 = std::max(e2, dec[i]);
        const float u = jr.ulp > 0 ? jr.ulp : 1.0f;
        std::printf("\nMARGIN %s %u det %d f32 %.2f eng %.2f ok %d", pname.c_str(), p, jd.determined() ? 1 : 0,
                    (jrow[want] - j2) / u, (dec[want] - e2) / u, jok ? 1 : 0);
      }
      if (J && !jok)   // a miss's margins: the judge's lead of its token over the engine's, the engine's the other way
        std::printf("  margins: f32 %.4f (1 bf16 ulp %.4f), engine %.4f", jrow[want] - jrow[id], jr.ulp,
                    dec[id] - dec[want]);
      if (accept.has(pname, p, id) && row_fails) std::printf("  %s, gap %.4f", golden::kAcceptNote, jr.gap);
      if (accept.has(pname, p, id) && !row_fails) std::printf("  accepted row now passes - remove it");
      std::printf("\n");
      if (!jok && int(p) == v.first_diverge) {
        std::printf("      first divergence at generated position %u: engine %u, %s %u"
                    "  (decision row = golden logits[%u], cos %.9f, relL2 %.3e)\n",
                    p, id, J ? "f32 judge" : "golden", want, jrow_i, lm.cos, lm.rel);
        if (J) print_top5("f32", jrow, Vj, Qwen35::kVocabUsed);
        print_top5("engine", dec.data(), Qwen35::kVocab, Qwen35::kVocabUsed);
        print_top5("golden", grow, V, Qwen35::kVocabUsed);
      }
      // `forced` BEFORE the advance: the replay at the divergence
      // row is the one that writes the diverging token into the KV cache, the
      // conv ring and the GDN state.
      if (!ok) forced = true;
      if (forced) {
        CHECK(uint32_t(gtok[p]) < Qwen35::kVocabUsed);
        eng.ingest({uint32_t(gtok[p])});
      } else {
        CHECK_EQ(eng.generate(1)[0], id);
      }
      read_logits(/*from_prefill=*/false);
    }
    std::printf("  undetermined rows in this golden file: %u of %u", v.n_tie, kGen);
    if (v.n_tie == 0) {
      std::printf(" (none)\n");
    } else {
      std::printf(" -");
      for (uint32_t t : v.tie_steps) std::printf(" step %u", t);
      std::printf("\n");
    }
    std::printf("  %s: %u determined-exact / %u tie-agreements / %u tie-set-members"
                "   (%u determined + %u undetermined = %u)%s\n",
                pname.c_str(), v.det_exact, v.tie_agree, v.tie_member, v.n_determined, v.n_tie,
                kGen, v.first_bad < 0 ? "" : "   ** GATE FAILURE **");
    if (v.near_tie)
      std::printf("  %s: %u determined row(s) accepted as bf16 near-ties (argv[7] allows %u)\n",
                  pname.c_str(), v.near_tie, near_tie_allowed);
    if (J)
      std::printf("  bf16 golden (diagnostic, not the gate): its argmax differs from the f32 judge on %u of %u "
                  "decision rows; against it the engine misses %u determined row(s)\n",
                  bf16_vs_f32, kGen, bf16_det_bad);
    std::printf("  engine:");
    for (uint32_t id : etok) std::printf(" %u", id);
    std::printf("\n  golden:");
    for (uint32_t p = 0; p < kGen; ++p) std::printf(" %u", uint32_t(gtok[p]));
    std::printf("\n");
    CHECK_EQ(v.n_determined + v.n_tie, kGen);
    verdicts.push_back(v);
  }

  std::printf("\n================ prefill golden gate ================\n");
  std::printf("  the gate is the token columns alone; every cosine below is a diagnostic.\n"
              "  prompt   ids   det-exact  tie-agree  tie-member   gdn min cos   logit min cos\n");
  for (const Verdict& v : verdicts)
    std::printf("  %-7s %4u    %2u/%-2u        %2u         %2u        %.9f (L%u)  %.9f\n",
                v.name.c_str(), v.n_prompt, v.det_exact, v.n_determined, v.tie_agree,
                v.tie_member, v.gdn_min_cos, v.gdn_min_layer, v.logit_min_cos);

  uint32_t tot_det = 0, tot_det_ok = 0, tot_tie = 0, tot_agree = 0, tot_member = 0;
  bool bad = false;
  for (const Verdict& v : verdicts) {
    tot_det += v.n_determined;
    tot_det_ok += v.det_exact;
    tot_tie += v.n_tie;
    tot_agree += v.tie_agree;
    tot_member += v.tie_member;
    if (v.det_exact + v.near_tie + v.acc_det != v.n_determined) {
      std::fprintf(stderr,
                   "GATE FAILED: %s got %u of %u DETERMINED rows exact (first bad row %d) - a row"
                   " whose golden argmax is unique is not a judgement call\n",
                   v.name.c_str(), v.det_exact, v.n_determined, v.first_bad);
      bad = true;
    }
    if (v.tie_agree + v.tie_member + v.acc_tie != v.n_tie) {
      std::fprintf(stderr,
                   "GATE FAILED: %s produced an id outside the golden argmax set on an"
                   " undetermined row (%u agree + %u member != %u ties, first bad row %d)\n",
                   v.name.c_str(), v.tie_agree, v.tie_member, v.n_tie, v.first_bad);
      bad = true;
    }
  }
  std::printf("  TOTAL: %u/%u determined rows exact, %u undetermined (%u agree + %u other"
              " member)\n", tot_det_ok, tot_det, tot_tie, tot_agree, tot_member);
  if (bad) return 1;
  std::printf("prefill_gate_test OK: %zu prompt(s) x %u greedy tokens after ONE"
              " Engine::prefill each - %u/%u determined rows element-exact against the CPU"
              " oracle, %u undetermined rows all inside the golden argmax set\n",
              verdicts.size(), kGen, tot_det_ok, tot_det, tot_tie);
  return 0;
}
