// Inkling one card, the KV page pool of 4 requests with the DFlash 2 drafter: what a step of several requests costs
// against one request's round, and where it goes.
//   probe_ink_rows_step SNAPSHOT DRAFTER IDS0 IDS1 IDS2 IDS3 [rounds=48]
// Each request is prefilled with its own ids (a served request's prompt and answer: the drafts then follow real
// text). Then, greedy, `rounds` rounds of each arm, the round's wall split into the draft pass (draft_rows, or the
// lone request's propose) and the verify (verify_rows, or step_drafted whole), with the ids each request keeps a round:
//   lone K 7        request 0 alone: step_drafted at K 7 (the served lone path, its own 8-row lists)
//   1 x 8 rows      request 0 as a row step: drafts K 7, 8 rows
//   2 x 8 rows      requests 0-1, K 7 each: 16 rows
//   4 x 4 rows      requests 0-3, K 3 each: 16 rows (the 16-row budget dealt evenly)
//   4 x 2 rows      requests 0-3, K 1 each: 8 rows
// After each row arm: the experts its last verify read (each full visit's union of its rows' top-8, each expert once)
// and the per-kernel profile of that verify's walk.
//   probe_ink_rows_step SNAPSHOT DRAFTER IDS --arms 4x4,8x2 [--depth 4096] [--rounds 32] [--tp]
// These arms only (requests x rows a request, up to 8 requests and 16 rows), each request prefilled with its own
// `depth` ids of the one file IDS (read cyclically); --tp on both cards, the profiles card 0's launches with card 1's
// walk beside them.
#include <algorithm>
#include <bitset>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <memory>
#include <span>
#include <sstream>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/expert_fp.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_sizes.h"
#include "runtime/inkling2/inkling2_tp_engine.h"

namespace runtime::inkling2 {
struct RowsProbeAccess {
  using D = model::Inkling2Desc;
  // The last row step's experts: per visit the union of its `m` rows' choices; printed by expert format.
  static void experts(Engine& e, uint32_t m) {
    std::vector<uint32_t> words(size_t(D::visit_count) * m * 32);
    {
      auto list = l0::CmdList::immediate(e.ctx_);
      list.copy(words.data(), e.buffers_.scratch.routes->ptr(), words.size() * sizeof(uint32_t));
    }
    std::array<uint64_t, 2> visits{}, experts{}, bytes{};
    for (uint32_t v = 0; v < D::visit_count; ++v) {
      std::bitset<D::experts> chosen;
      for (uint32_t r = 0; r < m; ++r)
        for (uint32_t j = 0; j < D::top_k; ++j) chosen.set(words[(size_t(v) * m + r) * 32 + j]);
      const auto format = e.desc_.expert_format[e.desc_.visits[v].layer];
      const uint32_t i = format == common::ExpertFpFormat::Nvfp4 ? 0 : 1;
      const uint64_t tiles = 2 * D::inter / 16 * (D::hidden / 64) + D::hidden / 16 * (D::inter / 64);
      ++visits[i];
      experts[i] += chosen.count();
      bytes[i] += chosen.count() * (tiles * common::expert_fp_tile_words(format) * sizeof(uint32_t) + (1 - i) * 8);
    }
    for (uint32_t i = 0; i < 2; ++i)
      if (visits[i])
        std::printf("  %u-row step experts %s: %llu visits, %.2f experts a visit (of %u), %.1f MB read\n", m,
                    i ? "fp8" : "fp4", (unsigned long long)visits[i], double(experts[i]) / visits[i], D::experts,
                    bytes[i] / 1e6);
  }
  // The last row step's walk again, every launch timed (its rows and positions as set; the KV rows rewritten alike).
  static void profile(Engine& e, uint32_t m, const std::string& what, Engine* peer = nullptr) {
    beside(peer, [m](Engine& c, l0::CmdList& list) { as_rows(c, [&] { c.record_rows_target(list, m); }); },
           [&] { as_rows(e, [&] { e.profile_list(what, [&](l0::CmdList& list) { e.record_rows_target(list, m); }); }); });
  }
  static void as_rows(Engine& e, const std::function<void()>& body) {
    const auto own = e.view_;
    Control* const ctrl = e.ctrl_;
    e.bind(0);
    e.ctrl_ = e.view_.ctrl = e.rows_ctrl_;
    e.view_.io = e.rows_io_;
    e.recording_rows_ = true;
    body();
    e.recording_rows_ = false;
    e.view_ = own;
    e.ctrl_ = ctrl;
  }
  // `body` (a profiled walk) with the other tp card's same walk submitted beside it: their all-reduces meet.
  static void beside(Engine* peer, const std::function<void(Engine&, l0::CmdList&)>& walk,
                     const std::function<void()>& body) {
    if (!peer) return body();
    auto list = l0::CmdList::regular(peer->ctx_);
    walk(*peer, list);
    list.close();
    l0::Fence done(peer->queue_);
    peer->queue_.execute(list, &done);
    body();
    done.wait();
  }
  static uint32_t groups(const Engine& e, uint32_t n) { return n > e.draft_lists_.lists[0].span ? 2 : 1; }
  // Every pass (a group of requests) of the last batched draft, every launch timed.
  static void profile_draft(Engine& e, uint32_t n, Engine* peer = nullptr) {
    for (uint32_t g = 0; g < groups(e, n); ++g)
      beside(peer, [g](Engine& c, l0::CmdList& list) { c.record_dflash_draft_seqs(list, g, c.group_of(g)); }, [&] {
        e.profile_list("batched draft profile, pass " + std::to_string(g),
                       [&](l0::CmdList& list) { e.record_dflash_draft_seqs(list, g, e.group_of(g)); });
      });
  }
  // The previous row step's deferred commit alone (draft_rows runs it first).
  static void flush(Engine& e) { e.flush_rows(); }
  // The batched draft's walk and the commit list's walk, every launch timed. The commit runs with every run's
  // accepted rows 0 (the histories' shift a no-op, nothing stored), so the pending step's real commit still follows.
  static void profile_draft_commit(Engine& e, uint32_t m) {
    e.profile_list("batched draft profile", [&](l0::CmdList& list) { e.record_dflash_draft_seqs(list, 0, e.group_of(0)); });
    auto* image = e.commit_image_->as<Engine::CommitImage>();
    image->io = *e.rows_io_;
    for (uint32_t r = 0; r < kStepRows; ++r) {
      image->rows[r] = e.rows_host_[r];
      image->rows[r].pad[0] = 0;
    }
    if (e.draft_table_)
      for (uint32_t g = 0; g < kDraftGroups; ++g)
        for (uint32_t z = 0; z < kDraftSeqs; ++z)
          e.draft_table_[Engine::table_at(g, true) / sizeof(uint32_t) + kDraftSeqsRows + 8 * z + 1] = 0;
    e.profile_list("rows commit profile: " + std::to_string(m) + " rows",
                   [&](l0::CmdList& list) { e.record_rows_commit(list), e.record_rows_context(list, m, e.context_to().of); });
  }
};
}  // namespace runtime::inkling2

namespace {
namespace ri = runtime::inkling2;
using A = ri::RowsProbeAccess;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

std::vector<uint32_t> read_ids(const char* path) {
  std::ifstream file(path);
  std::vector<uint32_t> ids;
  for (uint32_t id; file >> id;) ids.push_back(id);
  return ids;
}

// `n` requests, K `k` each, as a row step: draft_rows, verify_rows, the greedy acceptance, the commits. `depth` > 0
// (--arms): the profiles under one line naming the requests and their depth. On tp the previous step's commit runs in
// the draft.
template <class E>
void rows_arm(E& e, std::vector<uint32_t>& next, uint32_t n, uint32_t k, uint32_t rounds, uint32_t depth = 0) {
  constexpr bool kTp = std::is_same_v<E, ri::TpEngine>;
  double commit = 0, draft = 0, verify = 0, wall = 0;
  uint64_t kept = 0;
  for (uint32_t it = 0; it < rounds + 4; ++it) {
    const auto t0 = Clock::now();
    if constexpr (!kTp) A::flush(e);
    const double tc = ms_since(t0);
    const auto tq = Clock::now();
    std::vector<ri::Engine::DraftRun> d;
    for (uint32_t s = 0; s < n; ++s) d.push_back({s, next[s]});
    e.draft_rows(d);
    const double td = ms_since(tq);
    std::vector<ri::Engine::RowRun> runs;
    for (uint32_t s = 0; s < n; ++s) {
      e.select(s);
      ri::Engine::RowRun r{s, {next[s]}};
      std::span<const uint32_t> drafts;
      if constexpr (kTp) drafts = e.card(0).draft_ids(k);
      else drafts = e.draft_ids(k);
      for (const uint32_t x : drafts) r.ids.push_back(x);
      runs.push_back(r);
    }
    const auto t1 = Clock::now();
    const std::span<const uint32_t> out = e.verify_rows(runs);
    const double tv = ms_since(t1);
    uint32_t r0 = 0;
    uint64_t ids = 0;
    for (uint32_t s = 0; s < n; ++s) {
      uint32_t j = 0;   // drafts accepted: each equal to the target's prediction before it
      while (j < k && runs[s].ids[j + 1] == out[r0 + j]) ++j;
      next[s] = out[r0 + j];
      e.select(s);
      e.commit(j + 1);
      ids += j + 1;
      r0 += k + 1;
    }
    if (it < 4) continue;   // warm-up rounds: the lists recorded
    commit += tc;
    draft += td;
    verify += tv;
    wall += ms_since(t0);
    kept += ids;
  }
  const double r = rounds;
  std::printf("%u x %u rows: round %.2f ms (commit %.2f, draft %.2f, verify %.2f), ids a request a round %.2f, "
              "%.1f t/s a request, %.1f t/s in all\n",
              n, k + 1, wall / r, commit / r, draft / r, verify / r, kept / r / n, kept / r / n * 1e3 / (wall / r),
              kept * 1e3 / wall);
  std::fflush(stdout);
  if (depth) {
    ri::Engine* lead;
    ri::Engine* peer = nullptr;
    if constexpr (kTp) lead = &e.card(0), peer = &e.card(1);
    else lead = &e;
    A::experts(*lead, n * (k + 1));
    std::fflush(stdout);
    A::profile(*lead, n * (k + 1), "row step profile: " + std::to_string(n) + " requests, " +
               std::to_string(n * (k + 1)) + "-row target at " + std::to_string(depth), peer);
    A::profile_draft(*lead, n, peer);
    return;
  }
  if constexpr (!kTp) {
    A::experts(e, n * (k + 1));
    A::profile(e, n * (k + 1), "row step profile: " + std::to_string(n * (k + 1)) + " rows");
    A::profile_draft_commit(e, n * (k + 1));
  }
  // the profiled walk left the rows' state as the verify did; commit nothing more - the next arm's step flushes
}

// --arms: each request its own `depth` ids of `file`, then the arms in turn.
template <class E>
void run_arms(E& e, const std::vector<uint32_t>& file, const std::vector<std::pair<uint32_t, uint32_t>>& arms,
              uint32_t seqs, uint32_t depth, uint32_t rounds) {
  std::vector<uint32_t> next(seqs);
  for (uint32_t s = 0; s < seqs; ++s) {
    std::vector<uint32_t> ids(depth);
    for (uint32_t i = 0; i < depth; ++i) ids[i] = file[(size_t(s) * depth + i) % file.size()];
    e.select(s);
    next[s] = e.prefill(ids, ri::kPrefillRows);
  }
  for (const auto& [n, m] : arms) rows_arm(e, next, n, m - 1, rounds, depth);
}

int arms_main(int argc, char** argv) {
  std::vector<std::pair<uint32_t, uint32_t>> arms;
  uint32_t depth = 4096, rounds = 32, seqs = 2;
  bool tp = false;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--tp") {
      tp = true;
      continue;
    }
    if (i + 1 >= argc) break;
    const std::string v = argv[++i];
    if (a == "--depth") depth = uint32_t(std::stoul(v));
    else if (a == "--rounds") rounds = uint32_t(std::stoul(v));
    else if (a == "--arms") {
      std::istringstream in(v);
      for (std::string p; std::getline(in, p, ',');) {
        arms.emplace_back(std::stoul(p), std::stoul(p.substr(p.find('x') + 1)));
        seqs = std::max(seqs, arms.back().first);
      }
    }
  }
  const std::vector<uint32_t> file = read_ids(argv[3]);
  if (arms.empty() || file.empty()) {
    std::fprintf(stderr, "probe_ink_rows_step: no --arms, or %s is empty\n", argv[3]);
    return 2;
  }
  const loader::Inkling2Checkpoint checkpoint(argv[1], argv[2]);
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  constexpr uint32_t kLimit = 16384;   // a request's context: room for the prompt and every arm's rounds
  l0::Context ctx(0u);
  if (tp) {
    l0::Context ctx1(ctx, 1u);
    const auto pool = ri::tp_pool_that_fits(checkpoint.desc(), checkpoint.layout(), seqs, ctx.memory_bytes(), reserve,
                                            kLimit, true, ri::kPrefillRows, false, false);
    ri::TpEngine e(ctx, ctx1, checkpoint, pool, true, ri::kPrefillRows, false);
    run_arms(e, file, arms, seqs, depth, rounds);
  } else {
    const auto pool = ri::pool_that_fits(checkpoint.desc(), checkpoint.layout(), seqs, ctx.memory_bytes(), reserve,
                                         kLimit, true, ri::kPrefillRows, false, false);
    ri::Engine e(ctx, checkpoint, pool, true, ri::kPrefillRows, false);
    run_arms(e, file, arms, seqs, depth, rounds);
  }
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 4 && std::string(argv[4]).starts_with("--")) return arms_main(argc, argv);
  if (argc < 7) {
    std::fprintf(stderr, "usage: probe_ink_rows_step SNAPSHOT DRAFTER IDS0 IDS1 IDS2 IDS3 [rounds]\n");
    return 2;
  }
  const uint32_t rounds = argc > 7 ? uint32_t(std::atoi(argv[7])) : 48;
  const loader::Inkling2Checkpoint checkpoint(argv[1], argv[2]);
  l0::Context ctx(0);
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  const auto pool = ri::pool_that_fits(checkpoint.desc(), checkpoint.layout(), 4, ctx.memory_bytes(), reserve,
                                       model::Inkling2Desc::trained_max_len, true, ri::kPrefillRows, false, false);
  ri::Engine e(ctx, checkpoint, pool, true, ri::kPrefillRows, false);
  std::printf("pool: %u pages, one request up to %u\n", pool.pages, pool.cap);
  std::vector<uint32_t> next(4);
  for (uint32_t s = 0; s < 4; ++s) {
    const auto ids = read_ids(argv[3 + s]);
    e.select(s);
    next[s] = e.prefill(ids, ri::kPrefillRows);
    std::printf("request %u: %zu ids\n", s, ids.size());
  }
  {   // the lone request's served path
    e.select(0);
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < 4; ++i) next[0] = e.step_drafted(next[0], 7, out);
    out.clear();
    const auto t = Clock::now();
    for (uint32_t i = 0; i < rounds; ++i) next[0] = e.step_drafted(next[0], 7, out);
    const double w = ms_since(t) / rounds;
    std::printf("lone K 7: round %.2f ms, ids a round %.2f, %.1f t/s\n", w, double(out.size()) / rounds,
                out.size() * 1e3 / (w * rounds));
    e.profile_target(std::vector<uint32_t>(8, next[0]));   // its 8-row verify's kernels and experts
    e.profile_draft(next[0]);
  }
  rows_arm(e, next, 1, 7, rounds);
  rows_arm(e, next, 2, 7, rounds);
  rows_arm(e, next, 4, 3, rounds);
  rows_arm(e, next, 4, 1, rounds);
  return 0;
}
