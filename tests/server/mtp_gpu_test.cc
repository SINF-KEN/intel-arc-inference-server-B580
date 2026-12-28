// MTP on the card, and the bench: the
// real engine through EngineAdapter - exactly what b70-serve's loop calls - with no HTTP.
//
// Gate mode:   mtp_gpu_test <snapshot> <backend>            (cwd = the source tree)
//   M3  greedy, 256 ids, K = 1, 2, 3 against the plain step() loop of the same engine,
//       on the three golden prompts and the 36 A4 tool-call prompts: the verify rows run gemm_sm and are not
//       bitwise M = 1, so a run passes when it is identical, or - from its first divergence -
//       the f32 judge rejects no more of its ids than of the plain run's
//       (tests/server/spec_judge.h; the contexts are dumped under B70_DUMP_FORCED and judged
//       under B70_FORCED_JUDGE, forced_judge.h). Without a judge for a context the golden tie
//       rule decides (tests/server/greedy_tie.h). The tie census and each divergence's rank
//       and gap stay printed.
//   RF1 on the card: a run truncated inside an accepted burst (truncate_to) and then
//       continued equals the plain run.
//   M5  the same greedy K = 3 run twice: ids and the final logits row bitwise.
//   M4  a seeded sampled K = 3 run twice, from fresh adapters: ids bitwise.
//
// Bench mode:  mtp_gpu_test <snapshot> <backend> --bench K [--sampled] [--depth D]
//   One arm of the bench: K = 0 loads NO head, K > 0 loads it. Prints one
//   line per prompt: generated ids, generation ms (prefill excluded), tokens/s, acceptance.
//   Golden prompts are placed at depth D (default 4096) behind a prefix of long32k.ids;
//   the four P0 tool-call scenarios run at their own depth. A driver interleaves arms.
//
// Both modes accept --lm-head bf16|int8 (default bf16, the checkpoint's head).
//
// A3 mode (form):  mtp_gpu_test <snapshot> <backend> --a3 [--max-len 65536] [--vattn ..]
//   tests/golden/prompts/long32k.ids prefilled, 256 greedy ids with K = 3 and with the plain loop; prints both streams
//   ("A3 k3 ids:" / "A3 plain ids:") and their first difference with the plain row's margin there. A driver runs it
//   with --vattn rule and --vattn v2 and compares the K = 3 streams (identical except near-ties).
//
// [--max-len L] (both modes; default 16384, the registrations' and every recorded row's
// length): the engine's KV / RoPE capacity. The 16384-only MTP lists are lifted, so
// mtp_gpu_{32k,128k}_test run the gate at 32768 / 131072 and a bench at
// --depth past long32k.ids repeats that file as its filler.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "greedy_tie.h"
#include "spec_judge.h"
#include "cli/serve_adapters.h"
#include "golden_common.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "runtime/engine.h"
#include "runtime/verify_attn.h"
#include "spec_plain_row.h"

namespace {
using model::Qwen35;
using golden::read_ids;

constexpr uint32_t kDefaultMaxLen = 16384;
uint32_t kMaxLen = kDefaultMaxLen;   // --max-len
// --vattn v2|dpas|rule (test-only): the verify lists' attention forced (Engine::recapture_verify) or the
// capture's rule (the default).
runtime::VerifyAttnForce kVattn = runtime::VerifyAttnForce::Auto;
constexpr uint32_t kGen = 256;

struct Prompt {
  std::string name;
  std::vector<uint32_t> ids;
};

std::vector<Prompt> golden_prompts(const std::string& src) {
  std::vector<Prompt> out;
  for (const char* n : {"code", "prose", "cjk"})
    out.push_back({n, read_ids(src + "/tests/golden/prompts/" + n + ".ids")});
  return out;
}

std::vector<Prompt> toolcall_prompts(const std::string& src, bool p0_only) {
  std::ifstream f(src + "/tests/golden/toolcall/manifest.json");
  CHECK(f.good());
  nlohmann::json manifest;
  f >> manifest;
  std::vector<Prompt> out;
  for (const auto& e : manifest) {
    const std::string n = e.at("name").get<std::string>();
    if (p0_only && n != "t3_rename-openai" && n != "t4_comment-loader" && n != "t5_test-step" &&
        n != "t4_comment-box")
      continue;
    out.push_back({n, read_ids(src + "/tests/golden/toolcall/" + n + ".ids")});
  }
  return out;
}

struct Gen {
  std::vector<uint32_t> ids;
  double ms = 0;
  uint64_t iters = 0, drafted = 0, accepted = 0;
};

// What server.cc's loop does, minus the text: prefill, then step() or step_many() until
// n ids, truncating the last burst to exactly n.
// `steps` (the plain run only): after every step() the row that decided the NEXT id (greedy_tie::ref_step) -
// steps[i] belongs to ids[i]; steps[0] (the prefill's id) is a never-matching placeholder.
Gen generate(EngineAdapter& a, const std::vector<uint32_t>& prompt, uint32_t n,
             const server::Sampling& s, std::vector<greedy_tie::RefStep>* steps = nullptr,
             runtime::Engine* eng = nullptr) {
  a.reset();
  a.prefill(prompt);
  Gen g;
  if (steps) {
    steps->clear();
    steps->push_back({UINT32_MAX, UINT32_MAX, 1e30});
  }
  std::vector<float> row(steps ? Qwen35::kVocab : 0);
  const auto t0 = std::chrono::steady_clock::now();
  while (g.ids.size() < n) {
    if (a.mtp_k() == 0) {
      g.ids.push_back(a.step(s));
      if (steps) {
        l0::CmdList imm = l0::CmdList::immediate(eng->context());
        imm.copy(row.data(), eng->buffers().logits.ptr(), row.size() * sizeof(float));
        steps->push_back(greedy_tie::ref_step(row.data(), Qwen35::kVocabUsed));
      }
      continue;
    }
    const std::vector<uint32_t> burst = a.step_many(s, a.mtp_k());
    const size_t keep = std::min<size_t>(burst.size(), n - g.ids.size());
    g.ids.insert(g.ids.end(), burst.begin(), burst.begin() + keep);
    if (keep < burst.size()) a.truncate_to(a.pos() - uint32_t(burst.size() - keep));
  }
  a.flush_commit();
  g.ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  g.iters = a.mtp_iters;
  g.drafted = a.mtp_drafted;
  g.accepted = a.mtp_accepted;
  return g;
}

uint64_t fnv(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const auto* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}

struct Loaded {
  l0::Context ctx;
  runtime::Engine eng;
  Loaded(const std::string& snap, runtime::PrefillBackend b, bool mtp, loader::LmHeadForm h)
      : ctx(0u),
        eng(ctx,
            loader::load(ctx, snap, kMaxLen, mtp, h),
            kMaxLen) {
    eng.set_prefill_backend(b);
    eng.prepare_prefill();
    std::printf("%s\n", eng.memory_line().c_str());
  }
};

int gate(const std::string& snap, runtime::PrefillBackend backend, loader::LmHeadForm head) {
  golden::load_end_of_turn(snap);
  Loaded L(snap, backend, true, head);
  if (kVattn != runtime::VerifyAttnForce::Auto) L.eng.recapture_verify(runtime::attn_forced(kVattn));
  std::printf("verify attention: %s (--vattn), %u deep verify lists (%.0f ms to capture)\n",
              runtime::verify_attn_force_name(kVattn), L.eng.verify_deep_lists(), L.eng.verify_deep_capture_ms());
  int launch_fail = 0;
  for (uint32_t i = 0; i < runtime::Engine::kMaxDraft; ++i)
    if (L.eng.draft_step(i).kernel_count != 21) ++launch_fail;
  std::printf("draft lists: %zu launches each (want 21), lm_head %s\n",
              L.eng.draft_step(0).kernel_count, loader::lm_head_form_name(head));
  const std::string src = ".";
  std::vector<Prompt> prompts = golden_prompts(src);
  for (Prompt& p : toolcall_prompts(src, false)) prompts.push_back(std::move(p));
  const server::Sampling greedy;   // greedy = true
  EngineAdapter plain(L.eng, Qwen35::kVocabUsed, 0);
  EngineAdapter spec[3] = {EngineAdapter(L.eng, Qwen35::kVocabUsed, 1),
                           EngineAdapter(L.eng, Qwen35::kVocabUsed, 2),
                           EngineAdapter(L.eng, Qwen35::kVocabUsed, 3)};
  int divergences = 0;
  uint64_t tot_d[3] = {0, 0, 0}, tot_a[3] = {0, 0, 0}, tot_i[3] = {0, 0, 0};
  if (kMaxLen != kDefaultMaxLen) std::printf("max_len %u (--max-len)\n", kMaxLen);
  std::printf("M3 (%s): greedy %u ids, --mtp K vs --mtp 0; bar: identical, else the f32 judge\n",
              runtime::prefill_backend_name(backend), kGen);
  std::printf("%-24s %6s | %-22s | %-22s | %-22s\n", "prompt", "ids", "K=1 same acc tok/it",
              "K=2 same acc tok/it", "K=3 same acc tok/it");
  int ties = 0, beyond = 0, judged = 0;
  const golden::ForcedJudge fj;
  for (const Prompt& p : prompts) {
    std::vector<greedy_tie::RefStep> steps;
    const Gen ref = generate(plain, p.ids, kGen, greedy, &steps, &L.eng);
    std::printf("%-24s %6zu", p.name.c_str(), p.ids.size());
    for (int k = 0; k < 3; ++k) {
      const Gen g = generate(spec[k], p.ids, kGen, greedy);
      const spec_judge::StreamVerdict sv =
          spec_judge::streams(fj, std::string("mtp_gpu_") + loader::lm_head_form_name(head) + "_" + p.name,
                              p.ids, ref.ids, steps, g.ids, uint32_t(Qwen35::kVocab), uint32_t(Qwen35::kVocabUsed),
                              spec_judge::engine_plain_row(L.eng, p.ids, uint32_t(Qwen35::kVocab)));
      const greedy_tie::Result& tr = sv.tie;
      const size_t d = tr.at;
      if (!sv.pass) ++divergences;
      if (tr.v == greedy_tie::Verdict::Tie) ++ties;
      if (tr.v == greedy_tie::Verdict::Diverged) ++beyond;
      judged += sv.judged;
      tot_d[k] += g.drafted;
      tot_a[k] += g.accepted;
      tot_i[k] += g.iters;
      char same[32];
      if (d == SIZE_MAX) std::snprintf(same, sizeof(same), "yes");
      else if (tr.v == greedy_tie::Verdict::Tie) std::snprintf(same, sizeof(same), "tie@%zu", d);
      else std::snprintf(same, sizeof(same), "NO@%zu", d);
      if (d != SIZE_MAX)   // the divergence's numbers, one line each (the table cell stays short)
        std::printf("\n    K=%d %s", k + 1, sv.line().c_str());
      std::printf(" | %-6s %5.3f %5.2f    ", same, g.drafted ? double(g.accepted) / g.drafted : 0.0,
                  g.iters ? double(kGen) / g.iters : 0.0);
    }
    std::printf("\n");
    std::fflush(stdout);
  }
  for (int k = 0; k < 3; ++k)
    std::printf("M3 pooled K=%d: acceptance %.4f (%llu/%llu), %.3f ids per iteration\n", k + 1,
                double(tot_a[k]) / tot_d[k], (unsigned long long)tot_a[k],
                (unsigned long long)tot_d[k], double(kGen * prompts.size()) / tot_i[k]);
  std::printf("M3: %d failing runs (the f32 judge, else the tie rule); the tie census: %d near-ties, %d "
              "beyond the 1-ulp rule; %d divergent runs judged by f32 - over %zu prompts x 3 K\n",
              divergences, ties, beyond, judged, prompts.size());

  // RF1 on the card: keep only 1 id of the first burst with >= 3, then continue.
  int rf1_fail = 0;
  for (size_t pi = 0; pi < 3; ++pi) {
    const Prompt& p = prompts[pi];
    std::vector<greedy_tie::RefStep> steps;
    const Gen ref = generate(plain, p.ids, 96, greedy, &steps, &L.eng);
    EngineAdapter& a = spec[2];
    a.reset();
    a.prefill(p.ids);
    std::vector<uint32_t> ids;
    bool cut = false;
    while (ids.size() < 96) {
      std::vector<uint32_t> burst = a.step_many(greedy, a.mtp_k());
      if (!cut && burst.size() >= 3) {
        a.truncate_to(a.pos() - uint32_t(burst.size() - 1));
        burst.resize(1);
        cut = true;
      }
      for (uint32_t id : burst)
        if (ids.size() < 96) ids.push_back(id);
    }
    a.flush_commit();
    const spec_judge::StreamVerdict sv = spec_judge::streams(
        golden::ForcedJudge{}, std::string("mtp_gpu_rf1_") + loader::lm_head_form_name(head) + "_" + p.name,
        p.ids, ref.ids, steps, ids, uint32_t(Qwen35::kVocab), uint32_t(Qwen35::kVocabUsed));
    const bool ok = cut && sv.pass;
    std::printf("RF1 %s: truncated inside a burst %s, 96 ids against plain: %s\n", p.name.c_str(), cut ? "yes" : "NO",
                sv.line().c_str());
    if (!ok) ++rf1_fail;
  }

  // M5: the same greedy K = 3 run twice, ids and the final logits row.
  int m5_fail = 0;
  for (size_t pi = 0; pi < 3; ++pi) {
    uint64_t h[2];
    std::vector<uint32_t> ids[2];
    for (int r = 0; r < 2; ++r) {
      ids[r] = generate(spec[2], prompts[pi].ids, kGen, greedy).ids;
      std::vector<float> row(Qwen35::kVocab);
      l0::CmdList imm = l0::CmdList::immediate(L.ctx);
      imm.copy(row.data(), L.eng.buffers().logits.ptr(), row.size() * sizeof(float));
      h[r] = fnv(row.data(), row.size() * sizeof(float), fnv(ids[r].data(), ids[r].size() * 4));
    }
    const bool ok = h[0] == h[1] && ids[0] == ids[1];
    std::printf("M5 %s: run 1 %016llx run 2 %016llx %s\n", prompts[pi].name.c_str(),
                (unsigned long long)h[0], (unsigned long long)h[1], ok ? "bitwise" : "DIFFER");
    if (!ok) ++m5_fail;
  }

  // M4 end to end: seeded sampled K = 3, twice from fresh adapters (fresh RNGs).
  int m4_fail = 0;
  server::Sampling sampled;
  sampled.greedy = false;
  sampled.temperature = 1.0f;
  sampled.top_p = 0.95f;
  sampled.top_k = 20;
  sampled.has_seed = true;
  sampled.seed = 8;
  for (size_t pi = 0; pi < 3; ++pi) {
    std::vector<uint32_t> ids[2];
    double acc = 0;
    for (int r = 0; r < 2; ++r) {
      EngineAdapter a(L.eng, Qwen35::kVocabUsed, 3);
      const Gen g = generate(a, prompts[pi].ids, kGen, sampled);
      ids[r] = g.ids;
      acc = g.drafted ? double(g.accepted) / g.drafted : 0;
    }
    const bool ok = ids[0] == ids[1];
    std::printf("M4 seeded sampled %s: acceptance %.3f, two runs %s\n", prompts[pi].name.c_str(),
                acc, ok ? "bitwise" : "DIFFER");
    if (!ok) ++m4_fail;
  }
  const bool pass =
      divergences == 0 && rf1_fail == 0 && m5_fail == 0 && m4_fail == 0 && launch_fail == 0;
  std::printf("mtp_gpu_test (%s): %s\n", runtime::prefill_backend_name(backend),
              pass ? "PASS" : "FAIL");
  return spec_judge::exit_code(pass, "mtp_gpu_test");
}

int a3(const std::string& snap, runtime::PrefillBackend backend, loader::LmHeadForm head) {
  Loaded L(snap, backend, true, head);
  if (kVattn != runtime::VerifyAttnForce::Auto) L.eng.recapture_verify(runtime::attn_forced(kVattn));
  std::printf("A3: verify attention %s, %u deep verify lists (%.0f ms to capture)\n",
              runtime::verify_attn_force_name(kVattn), L.eng.verify_deep_lists(), L.eng.verify_deep_capture_ms());
  const std::vector<uint32_t> prompt = read_ids("./tests/golden/prompts/long32k.ids");
  CHECK(prompt.size() + kGen + 8 <= kMaxLen);
  const server::Sampling greedy;
  EngineAdapter plain(L.eng, Qwen35::kVocabUsed, 0), k3(L.eng, Qwen35::kVocabUsed, 3);
  const Gen gs = generate(k3, prompt, kGen, greedy);
  const Gen gp = generate(plain, prompt, kGen, greedy);
  auto line = [](const char* what, const std::vector<uint32_t>& v) {
    std::printf("%s", what);
    for (uint32_t x : v) std::printf(" %u", x);
    std::printf("\n");
  };
  line("A3 k3 ids:", gs.ids);
  line("A3 plain ids:", gp.ids);
  size_t d = SIZE_MAX;   // the first position the two streams differ
  for (size_t i = 0; i < std::min(gp.ids.size(), gs.ids.size()) && d == SIZE_MAX; ++i)
    if (gp.ids[i] != gs.ids[i]) d = i;
  if (d == SIZE_MAX) {
    std::printf("A3: K = 3 identical to the plain loop over %u ids (acceptance %.4f)\n", kGen,
                gs.drafted ? double(gs.accepted) / gs.drafted : 0.0);
    return 0;
  }
  // The plain row that decides id d (the adapter computes one step ahead: replay d ids), the margin in bf16 ulps.
  generate(plain, prompt, uint32_t(d), greedy);
  std::vector<float> lg(Qwen35::kVocab);
  l0::CmdList::immediate(L.ctx).copy(lg.data(), L.eng.buffers().logits.ptr(), lg.size() * 4);
  uint32_t top = 0;
  for (uint32_t i = 1; i < Qwen35::kVocabUsed; ++i)
    if (lg[i] > lg[top]) top = i;
  uint32_t bits;
  std::memcpy(&bits, &lg[top], 4);
  const float ulp = std::ldexp(1.0f, int((bits >> 23) & 0xFF) - 127 - 7);
  const uint32_t got = gs.ids[d];
  std::printf("A3: K = 3 differs from the plain loop at %zu: plain %u, K = 3 %u, %.3f bf16 ulp below the plain top\n",
              d, top, got, got < Qwen35::kVocabUsed ? (lg[top] - lg[got]) / ulp : -1.0);
  return 0;
}

int bench(const std::string& snap, runtime::PrefillBackend backend, uint32_t k, bool sampled,
          uint32_t depth, loader::LmHeadForm head) {
  Loaded L(snap, backend, k > 0, head);
  if (k > 0 && kVattn != runtime::VerifyAttnForce::Auto) L.eng.recapture_verify(runtime::attn_forced(kVattn));
  const std::string src = ".";
  std::vector<uint32_t> filler = read_ids(src + "/tests/golden/prompts/long32k.ids");
  // Past long32k.ids (--depth 65536 at --max-len 131072) the file repeats; below it the
  // filler is the file's prefix, as before.
  const std::vector<uint32_t> file = filler;
  while (filler.size() < depth)
    filler.insert(filler.end(), file.begin(),
                  file.begin() + std::min(file.size(), depth - filler.size()));
  std::vector<Prompt> prompts;
  for (Prompt p : golden_prompts(src)) {
    CHECK(depth > p.ids.size() && depth - p.ids.size() <= filler.size());
    CHECK(depth + kGen + runtime::Engine::kMaxDraft + 1 <= kMaxLen);
    std::vector<uint32_t> ids(filler.begin(), filler.begin() + (depth - p.ids.size()));
    ids.insert(ids.end(), p.ids.begin(), p.ids.end());
    prompts.push_back({"golden/" + p.name + "@" + std::to_string(depth), ids});
  }
  for (Prompt& p : toolcall_prompts(src, true)) prompts.push_back({"toolcall/" + p.name, p.ids});
  server::Sampling s;
  if (sampled) {
    s.greedy = false;
    s.temperature = 1.0f;
    s.top_p = 0.95f;
    s.top_k = 20;
    s.has_seed = true;
    s.seed = 1234;
  }
  EngineAdapter a(L.eng, Qwen35::kVocabUsed, k);
  (void)generate(a, prompts[0].ids, 32, s);   // warm-up
  for (const Prompt& p : prompts) {
    const Gen g = generate(a, p.ids, kGen, s);
    std::printf("BENCH k=%u mode=%s head=%s prompt=%s depth=%zu ids=%zu ms=%.1f tps=%.3f "
                "acc=%.4f per_iter=%.3f vattn=%s\n",
                k, sampled ? "sampled" : "greedy", loader::lm_head_form_name(head),
                p.name.c_str(), p.ids.size(), g.ids.size(),
                g.ms, 1000.0 * g.ids.size() / g.ms,
                g.drafted ? double(g.accepted) / g.drafted : 0.0,
                g.iters ? double(g.ids.size()) / g.iters : 1.0, runtime::verify_attn_force_name(kVattn));
    std::fflush(stdout);
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr,
                 "usage: mtp_gpu_test <snapshot> <backend> [--bench K [--sampled] [--depth D]]\n"
                 "                    [--lm-head bf16|int8] [--max-len L] [--vattn v2|dpas|rule] [--a3]\n");
    return 2;
  }
  runtime::PrefillBackend backend{};
  CHECK(runtime::parse_prefill_backend(argv[2], backend));
  int bench_k = -1;
  bool sampled = false;
  uint32_t depth = 4096;
  loader::LmHeadForm head = loader::LmHeadForm::Checkpoint;
  bool a3_mode = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--bench" && i + 1 < argc) bench_k = std::atoi(argv[++i]);
    else if (a == "--a3") a3_mode = true;
    else if (a == "--sampled") sampled = true;
    else if (a == "--depth" && i + 1 < argc) depth = uint32_t(std::atoi(argv[++i]));
    else if (a == "--lm-head" && i + 1 < argc) CHECK(loader::parse_lm_head_form(argv[++i], head));
    else if (a == "--vattn" && i + 1 < argc) {
      const std::string v = argv[++i];
      CHECK(v == "v2" || v == "dpas" || v == "rule");
      kVattn = v == "v2" ? runtime::VerifyAttnForce::V2
               : v == "dpas" ? runtime::VerifyAttnForce::Dpas
                             : runtime::VerifyAttnForce::Auto;
    } else if (a == "--max-len" && i + 1 < argc) {
      kMaxLen = uint32_t(std::atoi(argv[++i]));
      CHECK(kMaxLen >= kDefaultMaxLen && kMaxLen % 256 == 0);
    } else {
      std::fprintf(stderr, "unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  try {
    if (a3_mode) return a3(argv[1], backend, head);
    if (bench_k >= 0) return bench(argv[1], backend, uint32_t(bench_k), sampled, depth, head);
    return gate(argv[1], backend, head);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "mtp_gpu_test: %s\n", e.what());
    return 1;
  }
}
