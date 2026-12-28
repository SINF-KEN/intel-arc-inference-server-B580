// cached against cold on the card. The request path
// (server::Scheduler over PrefixSlots over EngineAdapter over the real runtime::Engine, no HTTP) runs a
// multi-turn sequence; its last turn's first 32 greedy tokens and their logits rows are
// judged against a cold run of the same final prompt (reset() + one full prefill), under
// the golden gate's tie-aware rule with the COLD run as the reference: a row whose
// reference top-1 is unique must match exactly, except for the l0-int8 near-tie allowance
// (the reference's runner-up with a top-2 margin <= 1 bf16 ulp, `prefill_gate_test`'s
// argv[7] rule, 1 on l0-int8). The cold run is teacher-forced to the cached run's tokens,
// so every row is conditioned on the same history. Not bitwise: the tail's chunks begin at
// the restart point, not at 0.
//
// Sequences (L = long32k.ids, C = the golden code prompt's ids repeated):
//   a  turn 2 = turn 1's prompt L[0:3000] + its 64 generated ids + L[3000:3700]: continue
//   b  turn 2 = L[0:3000] + C[0:700] (turn 1's generated ids dropped): restore at 2999,
//      the prompt-end snapshot (with the split a prompt's last id goes through one decode replay,
//      so the snapshot sits at len - 1)
//   c  turn 1 L[0:6000]; turn 2 = L[0:5000] + C[0:700]: mid-block, restore at 4096
//   d  turn 1 L[0:6000]; turn 2 = L[0:4096] + C[0:700]: on the block boundary, 4096
//   e  turn 1 L[0:5000] + 64 generated, a 300-id side request L[20000:20300], turn 2 =
//      turn 1 + generated + L[5000:5700]: restore at 5064 with every KV block from the host
//   f  turn 1 L[0:3500], a side request, turn 2 = turn 1's prompt again: restore at 3499
//      and one id fed -- the same path as turn 1's own, so its 32 tokens
//      must be turn 1's, bitwise. Without the split the prompt-end snapshot keeps
//      the head image: the whole prompt is restored from the host at 3500, nothing prefilled.
//   h  the exact repeat: turn 1 L[0:3500], then the same prompt at once - restored
//      whole from the resident session (no KV copied, no row read; with the split, as f), its
//      32 tokens turn 1's, bitwise.
//   g  the control for b, no cache: b's final prompt through b's cached path without the
//      cache (prefill [0,2999), prefill [2999,3699), the last id by a replay), against the
//      one full prefill -- what the split alone costs.
// argv: [1] snapshot, [2] prompts dir, [3] backend l0 | l0-int8 (default: the build's),
//       [4] near-tie flips allowed per sequence (default 1 on l0-int8, else 0),
//       [5] split: 1 = --prefix-split-last (the plans above), 0 = the default
//           (b restores at 3000 on l0-int8 and at 2944 on l0, whose prompt pass is continued only from
//           the prompt's grid point, the last multiple of 64 at least 8 positions before turn 1's end; f and h
//           whole at 3500; g splits the prefill where b restores, with no replay).
//       [6] K: 0 (default) = no MTP head; K > 0 loads the head (`loader::load(..., true)`)
//           and builds EngineAdapter with --mtp K (C2 with MTP on). The turns
//           still decode by step(), so the rows compared are the same; what changes is
//           the engine: prefill fills the head's KV and the snapshots carry it.
//       --chunk-cap 4096 anywhere (tests/chunk_cap_arg.h): the same sequences at 4096-row chunks,
// a snapshot point every 4096 positions.
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "chunk_cap_arg.h"
#include "cli/serve_adapters.h"
#include "engine_slots.h"
#include "forced_judge.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "request_path.h"
#include "runtime/engine.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/backend.h"
#include "runtime/prefill_chunks.h"
#include "server/prefix_cache.h"

namespace {
using model::Qwen35;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kMaxLen = 16384;
constexpr uint32_t kGen = 32;
bool g_split = false;   // argv[5]

// Where b restores of turn 1's 3000 ids (argv[5]'s two modes).
uint32_t b_restore(runtime::PrefillBackend b) {
  if (g_split) return 2999;
  return runtime::prefill::prefill_grid(b) ? uint32_t(runtime::prefill_grid_point(3000)) : 3000;
}

Ids slice(const Ids& v, size_t a, size_t b) { return Ids(v.begin() + a, v.begin() + b); }
Ids cat(Ids a, const Ids& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}
Ids repeat_to(const Ids& src, size_t n) {
  Ids out;
  while (out.size() < n) out.insert(out.end(), src.begin(), src.end());
  out.resize(n);
  return out;
}

// prefill_gate_test's argv[7] rule, verbatim.
bool bf16_near_tie(const float* row, uint32_t used, uint32_t top1, uint32_t* second) {
  uint32_t s2 = top1 == 0 ? 1u : 0u;
  for (uint32_t i = 0; i < used; ++i)
    if (i != top1 && row[i] > row[s2]) s2 = i;
  *second = s2;
  int e = 0;
  std::frexp(std::fabs(row[top1]), &e);
  const double ulp = std::ldexp(1.0, e - 8);
  return double(row[top1]) - double(row[s2]) <= ulp;
}

double cosine(const std::vector<float>& a, const std::vector<float>& b, uint32_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (uint32_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / std::sqrt(aa * bb);
}

struct Rig {
  runtime::Engine& eng;
  EngineAdapter& ad;
  PinnedAlloc& alloc;
  l0::CmdList imm;
  std::vector<float> row(bool from_prefill) {
    std::vector<float> r(Qwen35::kVocab);
    const l0::Mem& src = from_prefill ? eng.prefill_scratch()->logits : eng.buffers().logits;
    imm.copy(r.data(), src.ptr(), size_t(Qwen35::kVocab) * 4);
    return r;
  }
};

// One request through the cache; `before` as RequestPath::turn's.
Ids turn(RequestPath& s, const Ids& prompt, uint32_t n, server::PrefixReport* rep = nullptr,
         const std::function<void(size_t)>& before = {}) {
  const RequestPath::Turn t = s.turn(prompt, n, before, g_split);
  const server::PrefixReport& r = t.report;
  if (rep) *rep = r;
  std::printf("    turn of %zu ids: %s at %u, kv %.1f MB, restore %.1f ms, prefill %.1f ms,"
              " store %.1f ms\n", prompt.size(), server::plan_kind_name(r.kind), r.restart,
              r.kv_bytes / 1e6, r.restore_ms, r.prefill_ms, r.store_ms);
  return t.ids;
}

struct Seq {
  std::string name;
  server::PrefixCache::Plan::Kind kind;
  uint32_t restart;
};



bool run_seq(Rig& rig, const Seq& want, const Ids& L, const Ids& C, uint32_t allowed) {
  std::printf("\n== sequence %s ==\n", want.name.c_str());
  rig.eng.reset();
  Ids final_prompt, cand_tok, turn1_gen;
  std::vector<std::vector<float>> cand_rows;
  server::PrefixReport rep;
  if (want.name[0] == 'g') {
    // The control for b: no cache, the same final prompt prefilled as two calls split at
    // b's restore point -- the chunking difference alone, judged the same way.
    final_prompt = cat(slice(L, 0, 3000), slice(C, 0, 700));
    const uint32_t b_at = b_restore(rig.eng.prefill_backend());
    if (g_split) {
      rig.eng.prefill(slice(final_prompt, 0, b_at));
      rig.eng.prefill(slice(final_prompt, b_at, final_prompt.size() - 1));
      rig.eng.ingest({final_prompt.back()});
    } else {
      rig.eng.prefill(slice(final_prompt, 0, b_at));
      rig.eng.prefill(slice(final_prompt, b_at, final_prompt.size()));
    }
    rep.kind = want.kind;
    rep.restart = want.restart;
    server::Sampling greedy;
    for (uint32_t p = 0; p < kGen; ++p) {
      cand_rows.push_back(rig.row(p == 0 && !g_split));
      cand_tok.push_back(rig.ad.step(greedy));
    }
  } else {
    EngineSlots slots(rig.ad);
    slots.chunk_cap = rig.eng.prefill_chunk_cap();
    RequestPath s(slots, rig.alloc.size(), &rig.alloc);
    const char n = want.name[0];
    if (n == 'a' || n == 'b') {
      const Ids t1 = slice(L, 0, 3000);
      const Ids g1 = turn(s, t1, 64);
      final_prompt = n == 'a' ? cat(cat(t1, g1), slice(L, 3000, 3700)) : cat(t1, slice(C, 0, 700));
    } else if (n == 'c' || n == 'd') {
      (void)turn(s, slice(L, 0, 6000), 32);
      final_prompt = cat(slice(L, 0, n == 'c' ? 5000 : 4096), slice(C, 0, 700));
    } else if (n == 'e') {
      const Ids t1 = slice(L, 0, 5000);
      const Ids g1 = turn(s, t1, 64);
      (void)turn(s, slice(L, 20000, 20300), 16);
      final_prompt = cat(cat(t1, g1), slice(L, 5000, 5700));
    } else {
      const Ids t1 = slice(L, 0, 3500);
      turn1_gen = turn(s, t1, kGen);
      if (n == 'f') (void)turn(s, slice(L, 20000, 20300), 8);
      final_prompt = t1;
    }
    // With the split the last prompt id was a decode replay; without it row 0 is the
    // prefill's.
    cand_tok = turn(s, final_prompt, kGen, &rep, [&](size_t p) { cand_rows.push_back(rig.row(p == 0 && !g_split)); });
  }
  bool ok = rep.kind == want.kind && rep.restart == want.restart;
  if (!ok)
    std::printf("  ** plan %s at %u, expected %s at %u **\n", server::plan_kind_name(rep.kind),
                rep.restart, server::plan_kind_name(want.kind), want.restart);

  if (want.name[0] == 'f' || want.name[0] == 'h') {
    uint32_t same = 0;
    for (uint32_t p = 0; p < kGen; ++p) same += cand_tok[p] == turn1_gen[p];
    // h without the split: the resident session's KV is the prompt's, so nothing is copied either.
    const bool none_copied = want.name[0] != 'h' || g_split || rep.kv_bytes == 0;
    std::printf("  %s: %u/%u tokens bitwise equal to turn 1's own, %zu prompt ids, %zu prefilled, kv %zu B%s\n",
                want.name.c_str(), same, kGen, final_prompt.size(), final_prompt.size() - rep.restart -
                (g_split ? 1 : 0), rep.kv_bytes, same == kGen && none_copied ? "" : "  ** FAIL **");
    return ok && same == kGen && none_copied;
  }
  if (cand_rows.empty()) return false;

  // The cold reference, teacher-forced to the cached run's tokens.
  // With B70_FORCED_JUDGE (tests/golden/forced_judge.h) the rows are judged by the f32
  // reference of this very context (final prompt, the cached run's ids), and the cached run passes when the judge
  // rejects no more of its ids than of the cold run's own argmax - no further from f32 than the reference.
  const golden::ForcedJudge fj;
  const std::string jkey = golden::ForcedJudge::key("prefix_" + want.name.substr(0, 1), final_prompt, cand_tok);
  fj.dump(jkey, final_prompt, cand_tok);
  const std::unique_ptr<golden::Golden> judge = fj.open(jkey, kGen, Qwen35::kVocab);
  const uint32_t turn = uint32_t(golden::turn_end(cand_tok.data(), kGen));   // judged to the end of turn
  uint32_t judge_cached = 0, judge_cold = 0;
  golden::CosRows cos_cached, cos_cold, cos_twin;   // each path's rows against the judge's
  rig.eng.reset();
  rig.eng.prefill(final_prompt);
  uint32_t det_exact = 0, near = 0, bad = 0, first_diff = kGen, worst = 0;
  double min_cos = 1.0;
  for (uint32_t p = 0; p < kGen; ++p) {
    const std::vector<float> ref = rig.row(p == 0);
    const double c = cosine(cand_rows[p], ref, Qwen35::kVocabUsed);
    if (c < min_cos) {
      min_cos = c;
      worst = p;
    }
    const golden::GoldenDecision gd =
        golden::golden_decision(ref.data(), Qwen35::kVocab, Qwen35::kVocabUsed);
    const uint32_t id = cand_tok[p];
    if (judge && p >= turn) {
      const float* jl = judge->f32("logits", size_t(judge->dim("logits", 2, 0)) * Qwen35::kVocab);
      const std::string past = golden::past_turn(jl + size_t(p) * Qwen35::kVocab, p, id, Qwen35::kVocab,
                                                 Qwen35::kVocabUsed, "cached run's");
      if (!past.empty()) std::printf("    %s\n", past.c_str());
    } else if (judge) {
      const bool cached_ok = golden::judge_accepts(*judge, p, id, Qwen35::kVocab, Qwen35::kVocabUsed);
      const bool cold_ok = golden::judge_accepts(*judge, p, gd.set[0], Qwen35::kVocab, Qwen35::kVocabUsed);
      judge_cached += !cached_ok;
      judge_cold += !cold_ok;
      if (!cached_ok) golden::judge_explain(*judge, p, id, Qwen35::kVocab, Qwen35::kVocabUsed, "cached run's");
      if (!cold_ok) golden::judge_explain(*judge, p, gd.set[0], Qwen35::kVocab, Qwen35::kVocabUsed, "cold run's");
      cos_cached.c.push_back(golden::judge_cos(*judge, p, cand_rows[p].data(), Qwen35::kVocab, Qwen35::kVocabUsed));
      cos_cold.c.push_back(golden::judge_cos(*judge, p, ref.data(), Qwen35::kVocab, Qwen35::kVocabUsed));
    }
    if (id != gd.set[0] && first_diff == kGen) first_diff = p;
    if (gd.determined()) {
      uint32_t second = 0;
      if (id == gd.set[0]) {
        ++det_exact;
      } else if (near < allowed && bf16_near_tie(ref.data(), Qwen35::kVocabUsed, gd.set[0],
                                                   &second) && id == second) {
        ++near;
      } else {
        ++bad;
      }
    } else if (!gd.contains(id)) {
      ++bad;
    }
    if (id != gd.set[0] || p == 0) {
      // The cold row's top-2 margin in bf16 ulps of its top logit (the near-tie rule's unit).
      uint32_t s2 = 0;
      (void)bf16_near_tie(ref.data(), Qwen35::kVocabUsed, gd.set[0], &s2);
      int ex = 0;
      std::frexp(std::fabs(ref[gd.set[0]]), &ex);
      const double ulps = (double(ref[gd.set[0]]) - double(ref[s2])) / std::ldexp(1.0, ex - 8);
      std::printf("    row %2u: cached %6u cold %6u (runner-up %u, margin %.3f bf16 ulp) %s cos"
                  " %.9f%s\n", p, id, gd.set[0], s2, ulps, gd.determined() ? "det" : "TIE", c,
                  id == gd.set[0] ? "" : "  <== differs");
    }
    rig.eng.ingest({id});
  }
  // with the judge's bf16 twin the bar is the twin's own count of rejected ids, not
  // the cold run's (an engine path like the cached one, with its own bf16-sized misses).
  const std::unique_ptr<golden::Golden> twin = judge ? fj.open_twin(jkey, kGen, Qwen35::kVocab) : nullptr;
  const uint32_t judge_twin = twin ? golden::twin_misses(*judge, *twin, turn, Qwen35::kVocab, Qwen35::kVocabUsed) : 0;
  const uint32_t judge_bar = twin ? judge_twin : judge_cold;
  // Round 2: more misses than the twin pass by the near-miss rule (forced_judge.h NearMiss).
  golden::NearMiss nm;
  if (twin) {
    const float* tl = twin->f32("logits", size_t(twin->dim("logits", 2, 0)) * Qwen35::kVocab);
    const float* jl = judge->f32("logits", size_t(judge->dim("logits", 2, 0)) * Qwen35::kVocab);
    for (uint32_t p = 0; p < turn; ++p) {
      cos_twin.c.push_back(golden::judge_cos(*judge, p, tl + size_t(p) * Qwen35::kVocab, Qwen35::kVocab, Qwen35::kVocabUsed));
      nm.add(p, jl + size_t(p) * Qwen35::kVocab, cand_tok[p], cand_rows[p].data(), tl + size_t(p) * Qwen35::kVocab,
             Qwen35::kVocab, Qwen35::kVocabUsed, "cached run's", true);
    }
  }
  const bool judge_ok = twin ? nm.verdict(want.name, "cached run's") : judge_cached <= judge_bar;
  if (judge)
    std::printf("  %s logits rows against the f32 judge, cosine min / median: cached %s, cold %s, bf16 reference %s\n",
                want.name.c_str(), cos_cached.str().c_str(), cos_cold.str().c_str(), cos_twin.str().c_str());
  std::printf("  %s: %s at %u of %zu | %u/%u exact, %u near-tie (allowed %u), %u bad, first"
              " differing row %s, logits min cos %.9f (row %u)%s\n", want.name.c_str(),
              server::plan_kind_name(rep.kind), rep.restart, final_prompt.size(), det_exact, kGen,
              near, allowed, bad, first_diff == kGen ? "none" : std::to_string(first_diff).c_str(),
              min_cos, worst, (judge ? judge_ok : bad == 0) && ok ? "" : "  ** FAIL **");
  if (judge) {
    std::printf("  %s judged by the f32 reference: it rejects %u of the cached run's ids, %u of"
                " the cold run's%s%s\n", want.name.c_str(), judge_cached, judge_cold,
                twin ? (", " + std::to_string(judge_twin) + " of the bf16 reference's (the bar, 2026-10-31)").c_str()
                     : "",
                judge_ok ? "" : "  ** FAIL **");
    return ok && judge_ok;
  }
  return ok && bad == 0;
}

}  // namespace

int main(int argc, char** argv) {
  // At 4096-row chunks the snapshot points are 4096 positions apart; f's and h's prompt-end snapshot is there all the same.
  b70test::take_chunk_cap_arg(argc, argv);
  const std::string snap = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  golden::load_end_of_turn(snap);
  const std::string pdir = argc > 2 ? argv[2] : "tests/golden/prompts";
  runtime::PrefillBackend backend = runtime::prefill::default_prefill_backend();
  if (argc > 3) CHECK(runtime::parse_prefill_backend(argv[3], backend));
  const uint32_t allowed = argc > 4 ? uint32_t(std::atoi(argv[4]))
                                    : (backend == runtime::PrefillBackend::L0Int8 ? 1u : 0u);
  g_split = argc > 5 && std::atoi(argv[5]) != 0;
  const uint32_t mtp_k = argc > 6 ? uint32_t(std::atoi(argv[6])) : 0u;
  const Ids L = golden::read_ids(pdir + "/long32k.ids");
  const Ids C = repeat_to(golden::read_ids(pdir + "/code.ids"), 700);
  CHECK(L.size() >= 20300);

  l0::Context ctx(0);
  runtime::Engine eng(ctx, loader::load(ctx, snap, kMaxLen, mtp_k > 0), kMaxLen);
  eng.set_prefill_backend(backend);
  eng.prepare_prefill();
  std::printf("prefix_gpu_test: backend %s, near-tie allowance %u, split_last %d, mtp K %u\n",
              runtime::prefill_backend_name(eng.prefill_backend()), allowed, int(g_split), mtp_k);
  EngineAdapter ad(eng, Qwen35::kVocabUsed, mtp_k);
  PinnedAlloc alloc(ctx, size_t(6) << 30);
  Rig rig{eng, ad, alloc, l0::CmdList::immediate(ctx)};

  using K = server::PrefixCache::Plan;
  const std::vector<Seq> seqs = {{"a continue", K::Continue, 3064},
                                 {"b prompt end", K::Restore, b_restore(backend)},
                                 {"c mid-block", K::Restore, 4096},
                                 {"d block boundary", K::Restore, 4096},
                                 {"e side request", K::Restore, 5064},
                                 {"f same prompt", K::Restore, g_split ? 3499u : 3500u},
                                 {"h exact repeat", K::Restore, g_split ? 3499u : 3500u},
                                 {"g control for b: its split, no cache", K::Cold, 0}};
  bool all = true;
  for (const Seq& s : seqs) all = run_seq(rig, s, L, C, allowed) && all;
  if (!all) {
    std::fprintf(stderr, "prefix_gpu_test FAILED\n");
    return 1;
  }
  std::printf("\nprefix_gpu_test OK: sequences a-h, cached against cold under the tie-aware"
              " rule, same-prompt and exact repeat bitwise\n");
  return 0;
}
