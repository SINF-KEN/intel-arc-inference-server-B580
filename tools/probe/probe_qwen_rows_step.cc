// Qwen3.8-27B one card, the KV page pool of 4 requests with the DFlash 2 drafter: what a step of several requests costs
// against one request's round, and where it goes.
//   probe_qwen_rows_step SNAPSHOT DRAFTER [--depth 4096] [--rounds 48] [--profile N] [--arms 2x8,4x4,8x4] [--launches]
// Every request is prefilled with `depth` ids of tests/golden/prompts/long32k.ids from its own offset (the file read
// as a ring). Then, greedy,
// `rounds` rounds of each arm, each round's wall split into its submissions as the server makes them:
//   lone s<q> K 7   request q alone, the served lone path (EngineAdapter::step_dflash): the draft list with the verify
//                   riding inside it (one submission), the acceptance, the commit with its projection deferred
//   n x r rows      n requests as a row step (SlotsEngine::batched_dflash): the rows projection of the last round's
//                   commits, the batched draft pass (draft_rows), the row verify (verify_rows), the acceptance and the
//                   deferred commits
// Printed per arm: the round's wall and each part, the ids a request keeps a round, t/s a request and in all.
// --profile N: then each row list (8 / 16 / 32 rows, as the last arm at that width staged it) built again with
// per-launch events, N replays: ms a step per kernel family (events add a flush each: shares, not times); the 8-row
// list twice, its attention as the engine binds it and on attn_v2's row build.
// --arms n x rows,...: these arms only (up to 8 requests, the same pool shared), each profiled after its rounds under a
// "== rows profile" line; --launches prints every profiled launch in tools/probe/step_budget.py's line form
// ("launch <rows>-row <us> us d0 <layer> <entry> <variant>") and the replays' mean wall ("<rows>-row list: ...").
// --time depth x requests,...: only the lists' costs, by requests, rows and depth in one load (rows_time.h), the prompts
// read with the int8 pass; B70_KV_CACHE names the KV cache.
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "l0/fence.h"
#include "l0/queue.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "runtime/capture.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/engine.h"
#include "rows_time.h"

namespace {
using Clock = std::chrono::steady_clock;
using runtime::Engine;
double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::vector<uint32_t> read_ids(const char* path) {
  std::vector<uint32_t> v;
  FILE* f = std::fopen(path, "r");
  if (!f) return v;
  unsigned x;
  while (std::fscanf(f, "%u", &x) == 1) v.push_back(x);
  std::fclose(f);
  return v;
}

struct Parts {
  double wall = 0, proj = 0, draft = 0, verify = 0, commit = 0;
  uint64_t kept = 0;
};
void report(const std::string& name, const Parts& p, uint32_t rounds, uint32_t n) {
  const double r = rounds;
  std::printf("%-16s round %6.2f ms (projection %5.2f, draft %5.2f, verify %6.2f, commit %5.2f, rest %5.2f), "
              "ids a request a round %.2f, %6.1f t/s a request, %6.1f t/s in all\n",
              name.c_str(), p.wall / r, p.proj / r, p.draft / r, p.verify / r, p.commit / r,
              (p.wall - p.proj - p.draft - p.verify - p.commit) / r, p.kept / r / n, p.kept / r / n * 1e3 / (p.wall / r),
              p.kept * 1e3 / p.wall);
}

// The lone served round on slot q: draft list + verify in one submission, commit deferred.
void lone(Engine& e, runtime::dflash::DFlashDrafter& d, uint32_t q, uint32_t k, uint32_t rounds) {
  e.select(q);
  Parts p;
  for (uint32_t it = 0; it < rounds + 4; ++it) {
    const auto t0 = Clock::now();
    const uint32_t kk = std::min(k, e.max_verify_k());
    const auto& o = d.draft_with([&](l0::CmdList& list) { e.verify(kk, &list); }, kk, 0.0f, 0);
    const double tv = ms_since(t0);
    uint32_t j = 0;
    while (j < kk && o.ids[j] == e.verify_ids()[j]) ++j;
    const auto tc = Clock::now();
    e.commit(j, e.verify_ids()[j], /*defer_projection=*/true);
    const double c = ms_since(tc);
    if (it < 4) continue;
    p.verify += tv;
    p.commit += c;
    p.wall += ms_since(t0);
    p.kept += j + 1;
  }
  report("lone s" + std::to_string(q) + " K " + std::to_string(k), p, rounds, 1);
}

// n requests (slots 0..n-1) at K k as one row step.
void rows(Engine& e, runtime::dflash::DFlashDrafter& d, uint32_t n, uint32_t k, uint32_t rounds) {
  Parts p;
  for (uint32_t it = 0; it < rounds + 4; ++it) {
    const auto t0 = Clock::now();
    e.flush_projection();
    const double tp = ms_since(t0);
    std::vector<runtime::TapDrafter::DraftRun> dr;
    std::vector<Engine::Run> runs;
    for (uint32_t s = 0; s < n; ++s) {
      dr.push_back({s, k, 0.0f, 0});
      runs.push_back({s, k});
    }
    const auto t1 = Clock::now();
    d.draft_rows(e, dr);
    const double td = ms_since(t1);
    std::vector<std::vector<uint32_t>> drafts(n);
    for (uint32_t s = 0; s < n; ++s) {
      const auto& o = d.readback(s);
      drafts[s].assign(o.ids, o.ids + k);
    }
    const auto t2 = Clock::now();
    e.verify_rows(runs);
    const double tv = ms_since(t2);
    const auto t3 = Clock::now();
    const uint32_t* out = e.rows_ids();
    uint32_t r0 = 0;
    uint64_t ids = 0;
    for (uint32_t s = 0; s < n; ++s) {
      uint32_t j = 0;
      while (j < k && drafts[s][j] == out[r0 + j]) ++j;
      e.select(s);
      e.commit(j, out[r0 + j], /*defer_projection=*/true);
      ids += j + 1;
      r0 += k + 1;
    }
    const double tc = ms_since(t3);
    if (it < 4) continue;
    p.proj += tp;
    p.draft += td;
    p.verify += tv;
    p.commit += tc;
    p.wall += ms_since(t0);
    p.kept += ids;
  }
  report(std::to_string(n) + " x " + std::to_string(k + 1) + " rows", p, rounds, n);
}

// --time: one round of an arm (one request on its own lists, several as a row step).
rows_time::Ms timed(Engine& e, runtime::dflash::DFlashDrafter& d, const rows_time::Arm& a) {
  const uint32_t n = uint32_t(a.k.size());
  rows_time::Ms ms;
  const auto t0 = Clock::now();
  if (n == 1) {
    e.select(0);
    const uint32_t k = a.k[0];
    const runtime::dflash::DFlashDraftOut* o;
    auto t1 = t0;
    if (a.joined) {
      o = &d.draft_with([&](l0::CmdList& list) { e.verify(k, &list); }, a.drafted, 0.0f, 0);
    } else {
      o = &d.draft(e, a.drafted, 0.0f, 0);
      ms.draft = ms_since(t0);
      t1 = Clock::now();
      e.verify(k);
    }
    ms.verify = ms_since(t1);
    uint32_t j = 0;
    while (j < k && o->ids[j] == e.verify_ids()[j]) ++j;
    e.commit(j, e.verify_ids()[j], /*defer_projection=*/true);
    ms.round = ms_since(t0);
    return ms;
  }
  e.flush_projection();
  std::vector<runtime::TapDrafter::DraftRun> dr;
  std::vector<Engine::Run> runs;
  for (uint32_t s = 0; s < n; ++s) {
    dr.push_back({s, a.drafted, 0.0f, 0});
    runs.push_back({s, a.k[s]});
  }
  d.draft_rows(e, dr);
  ms.draft = ms_since(t0);
  std::vector<std::vector<uint32_t>> drafts(n);
  for (uint32_t s = 0; s < n; ++s) drafts[s].assign(d.readback(s).ids, d.readback(s).ids + a.k[s]);
  const auto t1 = Clock::now();
  e.verify_rows(runs);
  ms.verify = ms_since(t1);
  const uint32_t* out = e.rows_ids();
  uint32_t r0 = 0;
  for (uint32_t s = 0; s < n; ++s) {
    uint32_t j = 0;
    while (j < a.k[s] && drafts[s][j] == out[r0 + j]) ++j;
    e.select(s);
    e.commit(j, out[r0 + j], /*defer_projection=*/true);
    r0 += a.k[s] + 1;
  }
  ms.round = ms_since(t0);
  return ms;
}

bool g_launches = false;   // --launches

// The row list at `rows` rows over the table the last verify_rows staged, built with per-launch events.
// `dpas`: an 8-row list's attention on the DPAS row build (the engine's beside the wide lists) or attn_v2's; the
// column is keyed rows + 1 for the attn_v2 form.
void profile(l0::Context& ctx, Engine& e, uint32_t rows, uint32_t reps, bool dpas,
             std::map<std::string, std::map<uint32_t, double>>& fam, std::map<uint32_t, double>& tot) {
  l0::Queue pq(ctx);
  l0::Fence pf(pq);
  const std::regex m_part("_M[0-9]+|_W[0-9]+");
  runtime::ProfileEvents prof(ctx);
  runtime::BatchRowsBind rb = e.rows_bind();
  if (rows > Engine::kMaxRows || dpas) rb.attn_blocks = Engine::kRowsAttnBlocks;
  rb.dpas = dpas;
  if (rows <= Engine::kMaxRows && !dpas) ++rows;   // the column's key
  runtime::CapturedStep l =
      runtime::build_rows(ctx, e.model(), e.buffers(), rb, rows <= Engine::kMaxRows + 1 ? Engine::kMaxRows : rows, &prof);
  std::vector<double> acc(l.kernel_count, 0.0);
  double wall = 0;
  for (uint32_t i = 0; i < reps + 4; ++i) {
    for (l0::Event& ev : prof.events) ev.reset();
    const auto t0 = Clock::now();
    pq.execute(l.list, &pf);
    pf.wait();
    if (i >= 4) wall += ms_since(t0);
    if (i >= 4)
      for (size_t j = 0; j < l.kernel_count; ++j) acc[j] += prof.events[j].duration_us();
  }
  if (g_launches) std::printf("%u-row list: %.3f ms wall (profiled)\n", rows, wall / reps);
  for (size_t j = 0; j < l.kernel_count; ++j) {
    const std::string& lb = l.labels[j];
    if (g_launches) std::printf("launch %u-row %9.3f us  d0 %s\n", rows, acc[j] / reps, lb.c_str());
    const std::string key = std::regex_replace(lb.substr(lb.find(' ') + 1), m_part, "");
    fam[key][rows] += acc[j] / reps / 1e3;
    tot[rows] += acc[j] / reps / 1e3;
  }
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: probe_qwen_rows_step SNAPSHOT DRAFTER [--depth N] [--rounds N] [--profile N] [--arms NxR,..] [--launches] "
                         "[--time DxN,..]\n");
    return 2;
  }
  uint32_t depth = 4096, rounds = 48, prof_reps = 0;
  std::vector<std::pair<uint32_t, uint32_t>> arms;   // --arms: requests, rows a request
  std::vector<rows_time::Stage> stages;              // --time
  for (int i = 3; i < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--launches") {
      g_launches = true;
      --i;
      continue;
    }
    if (i + 1 >= argc) break;
    if (a == "--arms") {
      std::istringstream in(argv[i + 1]);
      for (std::string p; std::getline(in, p, ',');)
        arms.emplace_back(std::stoul(p), std::stoul(p.substr(p.find('x') + 1)));
      continue;
    }
    if (a == "--time") {
      stages = rows_time::stages(argv[i + 1]);
      continue;
    }
    const uint32_t v = uint32_t(std::atoi(argv[i + 1]));
    if (a == "--depth") depth = v;
    else if (a == "--rounds") rounds = v;
    else if (a == "--profile") prof_reps = v;
  }
  const std::vector<uint32_t> file = read_ids("tests/golden/prompts/long32k.ids");
  if (file.empty()) {
    std::fprintf(stderr, "tests/golden/prompts/long32k.ids not found (run from the source tree)\n");
    return 77;
  }
  uint32_t kSeqs = 4;
  for (const auto& [n, m] : arms) kSeqs = std::max(kSeqs, n);
  for (const rows_time::Stage& st : stages) kSeqs = std::max(kSeqs, st.requests);
  const uint32_t max_len = 4 * 32768, pages = max_len / runtime::kKvPage;
  const uint32_t kCap = stages.empty() ? max_len / kSeqs : max_len;
  l0::Context ctx(0);
  loader::LoadedModel model = loader::load(ctx, argv[1], max_len, /*mtp=*/false, loader::LmHeadForm::Int8);
  const bool packed = loader::DFlashCheckpoint(argv[2]).packed();
  loader::DFlashWeights w = loader::load_drafter(
      ctx, argv[2], model, packed ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8, 0, packed);
  const uint32_t head_rows = model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  runtime::dflash::DFlashDrafter d(ctx, std::move(w), head_rows, max_len, 7, kSeqs);
  Engine e(ctx, std::move(model), max_len, false, runtime::default_kv_cache(), &d,
           std::vector<uint32_t>(kSeqs, kCap), pages);
  d.attach(e);
  std::printf("pool: %u pages, %u requests up to %u, depth %u, max_rows %u, draft rows %u; %s\n", pages, kSeqs, kCap,
              depth, e.max_rows(), d.draft_rows_max(), e.memory_line().c_str());
  if (!stages.empty()) {
    e.set_prefill_backend(runtime::PrefillBackend::L0Int8);
    for (const rows_time::Stage& st : stages) {
      for (uint32_t s = st.requests; s < kSeqs; ++s) {   // their pages first: the others may need them
        e.select(s);
        e.reset();
      }
      for (uint32_t s = 0; s < st.requests; ++s) {
        e.select(s);
        std::vector<uint32_t> ids(st.depth - e.pos());
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = file[(size_t(s) * depth + e.pos() + i) % file.size()];
        e.prefill(ids);
      }
      rows_time::run(st, rounds, /*joined=*/true, [&](const rows_time::Arm& a) { return timed(e, d, a); });
    }
    return 0;
  }
  for (uint32_t s = 0; s < kSeqs; ++s) {
    e.select(s);
    std::vector<uint32_t> ids(depth);   // each request from its own offset, the file read as a ring
    for (uint32_t i = 0; i < depth; ++i) ids[i] = file[(size_t(s) * depth + i) % file.size()];
    e.prefill(ids);
  }
  if (!arms.empty()) {
    std::map<std::string, std::map<uint32_t, double>> fam;
    std::map<uint32_t, double> tot;
    for (const auto& [n, m] : arms) {
      rows(e, d, n, m - 1, rounds);
      std::printf("== rows profile: %u requests at K %u\n", n, m - 1);
      profile(ctx, e, n * m, prof_reps ? prof_reps : 8, true, fam, tot);
    }
    return 0;
  }
  lone(e, d, 0, 7, rounds);
  lone(e, d, 1, 7, rounds);
  std::map<std::string, std::map<uint32_t, double>> fam;
  std::map<uint32_t, double> tot;
  std::vector<uint32_t> widths;
  const auto arm = [&](uint32_t n, uint32_t k) {
    rows(e, d, n, k, rounds);
    const uint32_t r = n * (k + 1), w = r <= 8 ? 8 : r <= 16 ? 16 : 32;
    if (prof_reps && std::find(widths.begin(), widths.end(), w) == widths.end() && r == w) {
      widths.push_back(w);
      profile(ctx, e, w, prof_reps, w > Engine::kMaxRows || e.max_rows() > Engine::kMaxRows, fam, tot);
      if (w == Engine::kMaxRows) {   // the 8-row list's attention both ways
        widths.push_back(w + 1);
        profile(ctx, e, w, prof_reps, false, fam, tot);
      }
    }
  };
  arm(2, 3);
  arm(4, 1);
  arm(2, 7);
  arm(4, 3);
  arm(4, 7);
  lone(e, d, 0, 7, rounds);
  if (prof_reps) {
    std::printf("\nprofiled row lists (ms a step, events add a flush each):\n| kernel |");
    for (const uint32_t w : widths) std::printf(w == Engine::kMaxRows + 1 ? " 8 rows (attn_v2) |" : " %u rows |", w);
    std::printf("\n|---|");
    for (size_t i = 0; i < widths.size(); ++i) std::printf("---|");
    std::printf("\n");
    for (auto& [name, v] : fam) {
      std::printf("| %s |", name.c_str());
      for (const uint32_t w : widths) std::printf(" %.3f |", v[w]);
      std::printf("\n");
    }
    std::printf("| sum |");
    for (const uint32_t w : widths) std::printf(" %.3f |", tot[w]);
    std::printf("\n");
  }
  return 0;
}
