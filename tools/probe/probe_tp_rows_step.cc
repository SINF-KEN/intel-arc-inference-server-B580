// Qwen3.8-27B on --parallel tp (both cards), the KV page pool of several requests: what a row step of several
// requests costs against one request's round, and where its wall goes.
//   probe_tp_rows_step SNAPSHOT dflash DRAFTER [--depth 4096] [--rounds 32] [--profile N]   4 requests, DFlash
//   probe_tp_rows_step SNAPSHOT mtp [--depth 4096] [--rounds 32] [--profile N]              8 requests, MTP
// Every request is prefilled with `depth` ids of tests/golden/prompts/long32k.ids from its own offset (the file read
// cyclically). Then, greedy, `rounds` rounds of each arm, each round's wall split into its parts:
//   lone K k        request 0 alone, its own lists: the draft (draft_tap / draft), verify(k), the commit
//   n x r rows      n requests as a row step: the drafts (draft_tap_rows, or the head's draft_rows), verify_rows, the
//                   acceptance and the deferred commits
// Printed per arm: the round's wall and each part, the ids a request keeps a round, t/s a request and in all, and an
// FNV-1a hash of every row's verdict and kept ids (the warm-up rounds' too); at the end each request's state
// (save_state: its delta-net state after any pending rows, its conv ring) hashed - two builds' runs compare bitwise.
// --profile N: after the first arm at 8, 16 and 32 rows its row list built again on both cards with per-launch events
// (TpEngine::profile_rows), N replays: ms a step per kernel family on each card (a crossing's wait is in its launch;
// events add a flush each: shares, not times). --launches also prints every profiled launch with its mean device time in
// tools/probe/step_budget.py's line form ("launch <rows>-row <us> us d<card> <layer> <entry> <variant>").
// --arms n x rows,...: these row arms only (up to 8 requests), each profiled after its rounds under a "== rows profile"
// line.
// --time depth x requests,...: only the lists' costs with DFlash, by requests, rows and depth in one load (rows_time.h),
// the prompts read with the int8 pass. B70_KV_CACHE names the KV cache.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <regex>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include "l0/context.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "runtime/tp_engine.h"
#include "rows_time.h"

namespace {
using Clock = std::chrono::steady_clock;
using runtime::TpEngine;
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
  double wall = 0, draft = 0, verify = 0, commit = 0;
  uint64_t kept = 0;
  uint64_t ids = 1469598103934665603ull;   // FNV-1a over every row's accepted count and kept ids
  void hash(uint32_t v) {
    for (int b = 0; b < 4; ++b) ids = (ids ^ ((v >> (8 * b)) & 0xFFu)) * 1099511628211ull;
  }
};
uint64_t fnv(const uint8_t* p, size_t n) {
  uint64_t h = 1469598103934665603ull;
  for (size_t i = 0; i < n; ++i) h = (h ^ p[i]) * 1099511628211ull;
  return h;
}
void report(const std::string& name, const Parts& p, uint32_t rounds, uint32_t n) {
  const double r = rounds;
  std::printf("%-14s round %6.2f ms (draft %5.2f, verify %6.2f, commit %5.2f, rest %5.2f), ids a request a round "
              "%.2f, %6.1f t/s a request, %6.1f t/s in all, ids %016llx\n",
              name.c_str(), p.wall / r, p.draft / r, p.verify / r, p.commit / r,
              (p.wall - p.draft - p.verify - p.commit) / r, p.kept / r / n, p.kept / r / n * 1e3 / (p.wall / r),
              p.kept * 1e3 / p.wall, static_cast<unsigned long long>(p.ids));
}

// --time: one round of an arm (one request on its own lists, several as a row step).
rows_time::Ms timed(TpEngine& e, const rows_time::Arm& a) {
  const uint32_t n = uint32_t(a.k.size());
  rows_time::Ms ms;
  const auto t0 = Clock::now();
  std::vector<TpEngine::Run> runs;
  std::vector<TpEngine::DraftRun> dr;
  for (uint32_t s = 0; s < n; ++s) {
    runs.push_back({s, a.k[s]});
    dr.push_back({s, a.drafted, 0.0f, 0});
  }
  e.select(0);
  if (n == 1) (void)e.draft_tap(a.drafted, 0.0f, 0);
  else e.draft_tap_rows(dr);
  ms.draft = ms_since(t0);
  const auto t1 = Clock::now();
  if (n == 1) e.verify(a.k[0]);   // the drafter's tails run at its front: the drafts are in the Controls after it
  else e.verify_rows(runs);
  ms.verify = ms_since(t1);
  const uint32_t* out = n == 1 ? e.verify_ids() : e.rows_ids();
  uint32_t r0 = 0;
  for (uint32_t s = 0; s < n; ++s) {
    e.select(s);
    const uint32_t* const d = e.slot_control(0)->cur_token + 1;
    uint32_t j = 0;
    while (j < a.k[s] && d[j] == out[r0 + j]) ++j;
    e.commit(j, out[r0 + j], /*defer_projection=*/true);
    r0 += a.k[s] + 1;
  }
  ms.round = ms_since(t0);
  return ms;
}

void lone(TpEngine& e, bool dflash, uint32_t k, uint32_t rounds) {
  e.select(0);
  Parts p;
  for (uint32_t it = 0; it < rounds + 4; ++it) {
    const auto t0 = Clock::now();
    const uint32_t kk = std::min(k, e.max_verify_k());
    std::vector<uint32_t> d;
    if (dflash) {
      (void)e.draft_tap(kk, 0.0f, 0);
    } else {
      e.draft(kk);
      d = e.draft_ids();
    }
    const double td = ms_since(t0);
    const auto t1 = Clock::now();
    e.verify(kk);
    const double tv = ms_since(t1);
    if (dflash) d.assign(e.slot_control(0)->cur_token + 1, e.slot_control(0)->cur_token + 1 + kk);   // the merged drafts
    uint32_t j = 0;
    while (j < kk && d[j] == e.verify_ids()[j]) ++j;
    p.hash(j);
    for (uint32_t i = 0; i <= j; ++i) p.hash(e.verify_ids()[i]);
    const auto t2 = Clock::now();
    e.commit(j, e.verify_ids()[j], /*defer_projection=*/true);
    const double tc = ms_since(t2);
    if (it < 4) continue;
    p.draft += td;
    p.verify += tv;
    p.commit += tc;
    p.wall += ms_since(t0);
    p.kept += j + 1;
  }
  report("lone K " + std::to_string(k), p, rounds, 1);
}

std::map<std::string, std::map<uint32_t, double>> g_fam[2];
std::map<uint32_t, double> g_tot[2];
std::vector<uint32_t> g_widths;
uint32_t g_prof = 0;
bool g_launches = false;   // --launches
bool g_arms = false;       // --arms: main profiles each arm

void profile(TpEngine& e, uint32_t rows) {
  const std::regex m_part("_M[0-9]+|_W[0-9]+");
  const auto out = e.profile_rows(rows, g_prof);
  for (uint32_t r = 0; r < 2; ++r)
    for (const auto& [lb, us] : out[r]) {
      if (g_launches) std::printf("launch %u-row %.3f us d%u %s\n", rows, us, r, lb.c_str());
      const std::string key = std::regex_replace(lb.substr(lb.find(' ') + 1), m_part, "");
      g_fam[r][key][rows] += us / 1e3;
      g_tot[r][rows] += us / 1e3;
    }
  g_widths.push_back(rows);
}

void rows(TpEngine& e, bool dflash, uint32_t n, uint32_t k, uint32_t rounds) {
  Parts p;
  for (uint32_t it = 0; it < rounds + 4; ++it) {
    const auto t0 = Clock::now();
    std::vector<TpEngine::Run> runs;
    for (uint32_t s = 0; s < n; ++s) runs.push_back({s, k});
    std::vector<std::vector<uint32_t>> d(n);
    if (dflash) {
      std::vector<TpEngine::DraftRun> dr;
      for (uint32_t s = 0; s < n; ++s) dr.push_back({s, k, 0.0f, 0});
      e.draft_tap_rows(dr);
      for (uint32_t s = 0; s < n; ++s) {
        e.select(s);
        d[s].assign(e.slot_control(0)->cur_token + 1, e.slot_control(0)->cur_token + 1 + k);
      }
    } else {
      e.draft_rows(runs);
      for (uint32_t s = 0; s < n; ++s) {
        e.select(s);
        d[s] = e.draft_ids();
      }
    }
    const double td = ms_since(t0);
    const auto t1 = Clock::now();
    e.verify_rows(runs);
    const double tv = ms_since(t1);
    const auto t2 = Clock::now();
    const uint32_t* out = e.rows_ids();
    uint32_t r0 = 0;
    uint64_t ids = 0;
    for (uint32_t s = 0; s < n; ++s) {
      uint32_t j = 0;
      while (j < k && d[s][j] == out[r0 + j]) ++j;
      p.hash(j);
      for (uint32_t i = 0; i <= j; ++i) p.hash(out[r0 + i]);
      e.select(s);
      e.commit(j, out[r0 + j], /*defer_projection=*/true);
      ids += j + 1;
      r0 += k + 1;
    }
    const double tc = ms_since(t2);
    if (it < 4) continue;
    p.draft += td;
    p.verify += tv;
    p.commit += tc;
    p.wall += ms_since(t0);
    p.kept += ids;
  }
  report(std::to_string(n) + " x " + std::to_string(k + 1) + " rows", p, rounds, n);
  const uint32_t r = n * (k + 1);
  if (g_prof && !g_arms && (r == 8 || r == 16 || r == 32) &&
      std::find(g_widths.begin(), g_widths.end(), r) == g_widths.end())
    profile(e, r);
}
}  // namespace

int run(int argc, char** argv) {
  if (argc < 3 || (std::string(argv[2]) == "dflash" && argc < 4)) {
    std::fprintf(stderr, "usage: probe_tp_rows_step SNAPSHOT dflash DRAFTER | mtp [--depth N] [--rounds N] [--profile N] [--launches] [--arms NxR,..] [--no-deterministic] [--time DxN,..]\n");
    return 2;
  }
  const bool dflash = std::string(argv[2]) == "dflash";
  uint32_t depth = 4096, rounds = 32;
  runtime::TpOptions opt;   // the lists b70-serve runs; --no-deterministic: each in its fastest form, to price them
  std::vector<std::pair<uint32_t, uint32_t>> arms;   // --arms: requests, rows a request
  std::vector<rows_time::Stage> stages;              // --time
  for (int i = dflash ? 4 : 3; i < argc; i += 2) {
    const std::string a = argv[i];
    if (a == "--launches") {
      g_launches = true;
      --i;
      continue;
    }
    if (a == "--deterministic" || a == "--no-deterministic") {
      opt.deterministic = a == "--deterministic";   // the default
      --i;
      continue;
    }
    if (i + 1 >= argc) break;
    if (a == "--arms") {
      std::istringstream in(argv[i + 1]);
      for (std::string p; std::getline(in, p, ',');)
        arms.emplace_back(std::stoul(p), std::stoul(p.substr(p.find('x') + 1)));
      g_arms = true;
      continue;
    }
    if (a == "--time") {
      stages = rows_time::stages(argv[i + 1]);
      continue;
    }
    const uint32_t v = uint32_t(std::atoi(argv[i + 1]));
    if (a == "--depth") depth = v;
    else if (a == "--rounds") rounds = v;
    else if (a == "--profile") g_prof = v;
  }
  const std::vector<uint32_t> file = read_ids("tests/golden/prompts/long32k.ids");
  if (file.empty()) {
    std::fprintf(stderr, "tests/golden/prompts/long32k.ids not found (run from the source tree)\n");
    return 77;
  }
  uint32_t seqs = dflash ? 4 : 8;
  for (const auto& [n, m] : arms) seqs = std::max(seqs, n);
  for (const rows_time::Stage& st : stages) seqs = std::max(seqs, st.requests);
  const uint32_t max_len = seqs * 32768, pages = max_len / runtime::kKvPage;
  const uint32_t cap = stages.empty() ? 32768 : max_len;
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  const model::TpCrossing c = runtime::kTpDefaultCrossing;
  constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;
  std::array<loader::LoadedModel, 2> cards{loader::load_tp(d0, argv[1], {0, c}, max_len, kHead, !dflash),
                                           loader::load_tp(d1, argv[1], {1, c}, max_len, kHead, !dflash)};
  std::unique_ptr<runtime::dflash::TpDFlashDrafter> drafter;
  if (dflash) {
    const loader::DraftFormat f =
        loader::DFlashCheckpoint(argv[3]).packed() ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8;
    std::array<loader::DFlashWeights, 2> halves{loader::load_drafter(d0, argv[3], cards[0], f, 0, true, 2, 80, 0),
                                                loader::load_drafter(d1, argv[3], cards[1], f, 0, true, 2, 80, 1)};
    drafter = std::make_unique<runtime::dflash::TpDFlashDrafter>(std::array<l0::Context*, 2>{&d0, &d1},
                                                                  std::move(halves), max_len, 7,
                                                                  runtime::CaptureOptions{}, seqs);
  }
  TpEngine e(d0, d1, std::move(cards), max_len, opt, runtime::default_kv_cache(), drafter.get(),
             std::vector<uint32_t>(seqs, cap), pages);
  if (drafter) drafter->attach(e);
  std::printf("tp pool: %u pages, %u requests up to %u, depth %u, max_rows %u, %s\n", pages, seqs, cap, depth,
              e.max_rows(), dflash ? "DFlash" : "MTP");
  if (!stages.empty()) {
    e.set_prefill_backend(runtime::PrefillBackend::L0Int8);
    for (const rows_time::Stage& st : stages) {
      for (uint32_t s = st.requests; s < seqs; ++s) {   // their pages first: the others may need them
        e.select(s);
        e.reset();
      }
      for (uint32_t s = 0; s < st.requests; ++s) {
        e.select(s);
        std::vector<uint32_t> ids(st.depth - e.pos());
        for (uint32_t i = 0; i < ids.size(); ++i) ids[i] = file[(size_t(s) * depth + e.pos() + i) % file.size()];
        e.prefill(ids);
      }
      rows_time::run(st, rounds, /*joined=*/false, [&](const rows_time::Arm& a) { return timed(e, a); });
    }
    return 0;
  }
  for (uint32_t s = 0; s < seqs; ++s) {
    std::vector<uint32_t> ids(depth);
    for (uint32_t i = 0; i < depth; ++i) ids[i] = file[(size_t(s) * depth + i) % file.size()];
    e.select(s);
    e.prefill(ids);
  }
  if (!arms.empty()) {
    if (!g_prof) g_prof = 16;
    for (const auto& [n, m] : arms) {
      rows(e, dflash, n, m - 1, rounds);
      std::printf("== rows profile: %u requests at K %u\n", n, m - 1);
      g_widths.clear();
      profile(e, n * m);
    }
    return 0;
  }
  if (dflash) {
    lone(e, true, 7, rounds);
    rows(e, true, 2, 3, rounds);
    rows(e, true, 4, 1, rounds);
    rows(e, true, 2, 7, rounds);
    rows(e, true, 4, 3, rounds);
    rows(e, true, 4, 7, rounds);
    lone(e, true, 7, rounds);
  } else {
    lone(e, false, 3, rounds);
    rows(e, false, 4, 1, rounds);
    rows(e, false, 4, 3, rounds);
    rows(e, false, 8, 1, rounds);
    rows(e, false, 8, 2, rounds);
    rows(e, false, 8, 3, rounds);
    lone(e, false, 3, rounds);
  }
  std::vector<uint8_t> state(e.state_bytes());
  for (uint32_t s = 0; s < seqs; ++s) {
    e.select(s);
    e.save_state(state.data());
    std::printf("request %u state %016llx\n", s, static_cast<unsigned long long>(fnv(state.data(), state.size())));
  }
  if (g_prof) {
    std::sort(g_widths.begin(), g_widths.end());
    for (uint32_t c = 0; c < 2; ++c) {
      std::printf("\nprofiled row lists, card %u (ms a step, events add a flush each):\n| kernel |", c);
      for (const uint32_t w : g_widths) std::printf(" %u rows |", w);
      std::printf("\n|---|");
      for (size_t i = 0; i < g_widths.size(); ++i) std::printf("---|");
      std::printf("\n");
      for (auto& [name, v] : g_fam[c]) {
        std::printf("| %s |", name.c_str());
        for (const uint32_t w : g_widths) std::printf(" %.3f |", v[w]);
        std::printf("\n");
      }
      std::printf("| sum |");
      for (const uint32_t w : g_widths) std::printf(" %.3f |", g_tot[c][w]);
      std::printf("\n");
    }
  }
  return 0;
}

int main(int argc, char** argv) {
  try {
    return run(argc, argv);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "probe_tp_rows_step: %s\n", e.what());
    return 1;
  }
}
