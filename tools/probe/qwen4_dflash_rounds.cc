// Qwen4-35B-A3B's DFlash 2 rounds on one card or tp, timed by part, and the verify list's launches on the device:
// the model and the drafter planned and loaded as b70-serve does (cli::qwen4exp::settle with the drafter, the int8
// head, the n-gram table on the drive), the prompt prefilled, then
//   - 64 plain greedy ids (generate): the plain step's t/s;
//   - 16 warm-up rounds and `rounds` greedy rounds at the deepest K (draft, verify, the accepted prefix, commit - the
//     adapter's order): each part's median ms, the ids a round and ids / s over the rounds, and an FNV-1a hash of
//     the committed ids (two builds' rounds the same text);
//   - the 8-row verify list's launches timed on the device (8 replays), summed by kernel entry and device, then the
//     linears' and crossings' (gemm_sm, gemv, tp_send, tp_sum) by binary; each card's span (its first launch's start
//     to its last one's end) against its launches' sum: the time between launches on the device;
//   - tp: the split draft's lists built again with a timestamp a launch (a projection of 3 committed rows and the
//     layers' list on card 0, the head's on card 1), 16 replays through the drafter: each list's wall and launches.
// With `stop` the rounds at the deepest K also count each draft's selector probability (softmax of its 16 scores at
// T 1) against its acceptance, by position and DraftCalib bin, and then the same rounds run again from the prompt
// with b70-serve's stop (server::dflash_stop over the verify's price at each row count, timed here as b70-serve's
// load does, and the model's drafter's calibration seed, as PipelineEngineAdapterT): the verified count's histogram,
// ids a round, ids / s and the ids hash (the target's greedy ids: the same as the deepest K's where a verify row is
// bitwise whatever the list's rows). The plain step and the profiles are not run then, but under tp the 4-row list
// and the 5-row one (the 8-row lists' form) are profiled as the 8-row one is.
// With `rows` (eight requests' room, one card and tp) requests whose prompts are cuts of the prompt step together as
// b70-serve's several requests do: one batched draft of their blocks, one verify over their rows, each request's
// accepted prefix and deferred commit - two requests at K 7 (8 rows each), two at K 3, three at K 3 and at K 7 / 3 / 3
// (one at 8 rows), then three to eight at K 3 (past four the 32-row list where it is built, else the two row groups in turn;
// with --seqs 16 on tp three to sixteen: three and four on the 16-row row card, five to eight on the 32-row list, nine
// to sixteen on the 64-row list), then where the narrow lists are built (a step's deepest K 0 or 1: every request at 1 or
// 2 rows) five to `--seqs` at K 0 and at K 1, each count on the narrow lists then on the 4-row ones under a "-- narrow
// lists" / "-- 4-row lists" line (each pair's ids hash the same), then the uneven counts a confidence cut
// leaves (two at K 3 / 1, four at K 1 / 3 / 1 / 2, eight and sixteen at K 1 / 3 / 1 / 2 repeated: each run's rows past its
// drafts are verified by no one), each 16
// warm-up steps and `rounds` timed: each part's median ms, ids a step and ids / s of all, the ids hash; the two
// requests' K 7 list and the four requests' K 3 list are profiled by kernel (both cards on tp), and at six and eight
// requests the 32-row list (one card: where it is built), each under a "== rows profile" line; one card with --launches also the batched
// draft's list by kernel at two requests (8 rows), four (16) and eight (the one pass over every session, 32). On tp
// the one request's verify prices at 1-8 rows and its draft pass come first (b70-serve's load-time measure).
// `prompt.ids` may name several files, comma-separated: each runs in turn on the one load (the drafter's acceptance on
// several texts without a load each).
// With `list` (tools/probe/dflash_list.h) the third argument names a list of prompts ("<category> <ids file> <max ids>" a line, the files beside
// the list): after `rounds` warm-up rounds on the first, each prompt is generated greedily to its end (an EOS id,
// generation_config.json's 248046 / 248044, or its max ids) three times - at the deepest K, then with b70-serve's stop
// over Qwen3.8-Flash-Next's calibration seed, then over Qwen4-35B-A3B's - each stop arm with its own calibration and
// round costs kept across the list, as one server's are (the costs seeded from the first prompt's price, then timed
// as the rounds run). Per prompt and arm: ids, rounds, ms, ids a round, ids / s, the verified counts, the ids; per
// deepest-K round its drafts' selector probabilities and how many the target kept (the seed's input,
// tools/oracle/gen_dflash2_seed.py --model qwen4).
// `--kv-cache int8` (anywhere on the line) runs over the int8 cache as b70-serve's flag does; `--max-len N` the
// session's length (default 16384; a 32k prompt needs more). `--seqs N` the rows' requests (default 8; tp takes 16,
// the 64-row list). `--launches` also prints every profiled launch in list
// order with its mean device time (the verify lists' and the draft's), and on one card profiles the draft's
// lists (the projection of 3 committed rows and the draft list on the drafter's card) as tp's are; it also times the
// plain list's launches (profile_decode, each printed as "launch 1-row ...") and, where it is built, the 16-row list's.
// `--counts 2,4,8,16x2` with `rows`: only these request counts (NxR: R rows a request; past the first row group R 1 and
// 2 run the narrow list), each timed (two at K 7 and at K 3, the others at K 3) and its
// list profiled. `--slots 3,12` with `rows`: only one request on each of these slots (ascending), at K 3: requests of
// different session groups, as others leave. `--times` with `rows`: the steps' times alone, no list profiled, and on one
// card the one request's verify prices first, as on tp. `--mix` with `rows`: request r's prompt is the r-th file of `prompt.ids` (as many as --seqs) in place of
// a cut of one prompt: texts of different kinds route to more distinct experts a step.
//   qwen4_dflash_rounds <checkpoint> <drafter> <prompt.ids>[,...]|<prompts.list> one|tp <rounds>
//                       [weights-cache-dir|-] [stop|rows|list] [--kv-cache bf16|int8] [--max-len N] [--seqs N] [--counts N,..] [--slots N,..] [--mix] [--times] [--launches]
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <map>
#include <memory>
#include <numeric>
#include <optional>
#include <set>
#include <sstream>
#include <string>
#include <type_traits>
#include <vector>

#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "cli/stdout_to_stderr.h"
#include "l0/queue.h"
#include "loader/flash_next_dflash.h"
#include "server/adaptive_k.h"
#include "dflash_list.h"
#include "server/flash_next_dflash2_calib_seed.h"
#include "server/qwen4_dflash2_calib_seed.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace {

namespace cq = cli::qwen4exp;
namespace rq = runtime::qwen4exp;
using namespace probe_dflash;

bool g_launches = false;   // --launches
bool g_times = false;      // --times
std::vector<Ids> g_mix;    // --mix: each request's prompt
std::vector<std::pair<uint32_t, uint32_t>> g_counts;   // --counts: requests, rows a request (0: the default K)
std::vector<uint32_t> g_slots;   // --slots: the slots of the only step timed

// `rounds` greedy rounds from the prompt after 16 warm-up rounds: at the deepest K, or with `live` the count
// server::dflash_stop chooses (calibrated by `calib`, which observes the verified drafts up to the first rejection, and
// each round's draft and verify timed into `live`, as PipelineEngineAdapterT::step_dflash). At the deepest K with
// `seen` each draft's tested / accepted count by position and bin (a draft is tested when the ones before it were
// accepted), and each round into `rec`.
// the distinct routed experts a layer over the last verify's rows (`k` + 1), averaged over the layers
template <class E>
double distinct_experts(E& e, uint32_t k) {
  const auto& d = e.model().desc;
  const std::vector<uint32_t> w = e.read_verify_routes();
  size_t n = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    std::set<uint32_t> s;
    for (uint32_t r = 0; r <= k; ++r) {
      const uint32_t* ids = w.data() + (size_t(l) * (k + 1) + r) * rq::kRouteWords;
      s.insert(ids, ids + d.top_k);
    }
    n += s.size();
  }
  return double(n) / d.layers;
}

template <class E>
void rounds_from(E& e, const Ids& prompt, uint32_t rounds, server::LiveCost* live, server::DraftCalib* calib,
                 std::array<std::array<std::pair<uint32_t, uint32_t>, server::DraftCalib::kBins>,
                            server::DraftCalib::kPositions>* seen,
                 std::vector<Round>* rec = nullptr) {
  e.reset();
  e.prefill(prompt);
  std::vector<double> draft, verify, commit;
  double all = 0;
  uint32_t ids = 0;
  uint64_t hash = 1469598103934665603ull;
  std::vector<uint32_t> hist(e.max_draft() + 1, 0), at_k(e.max_draft() + 1, 0);
  Ids out;
  double experts = 0;   // --launches: over the warm-up rounds, which no time counts
  for (uint32_t r = 0; r < 16 + rounds; ++r) {
    uint32_t k = std::min(e.max_draft(), e.max_verify_k());
    const uint32_t n = e.pos();
    const auto t0 = Clock::now();
    const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
    const double t_draft = since(t0);
    float p[server::DraftCalib::kPositions] = {};
    for (uint32_t j = 0; (live || seen) && j < k; ++j) p[j] = selector_p(o, j);
    if (live) {
      live->draft(n, k, t_draft);
      k = server::dflash_stop(*calib, live->at(n), p, k);
    }
    const auto t1 = Clock::now();
    e.verify(k);
    const uint32_t* v = e.verify_ids();
    const double t_verify = since(t1);
    if (live) live->verify(n, k + 1, t_verify);
    if (g_launches && r < 16) experts += distinct_experts(e, k) / 16;
    uint32_t j = 0;
    while (j < k && o.ids[j] == v[j]) ++j;
    for (uint32_t i = 0; live && i < k && i <= j; ++i) calib->observe(i, p[i], i < j);
    for (uint32_t i = 0; seen && r >= 16 && i < k && i <= j; ++i) {
      auto& c = (*seen)[i][server::DraftCalib::bin(p[i])];
      ++c.first;
      c.second += i < j;
    }
    if (rec && r >= 16) rec->push_back({std::to_array(p), j});
    for (uint32_t i = 0; i <= j; ++i) hash = (hash ^ v[i]) * 1099511628211ull;
    out.insert(out.end(), v, v + j + 1);
    const auto t2 = Clock::now();
    e.commit(j, v[j], true);
    const double t_commit = since(t2);
    if (r < 16) continue;
    draft.push_back(t_draft);
    verify.push_back(t_verify);
    commit.push_back(t_commit);
    all += since(t0);
    ids += j + 1;
    ++hist[j];
    ++at_k[k];
  }
  std::printf("rounds%s: %u at K %u, pos %u at the end; draft %.3f ms, verify %.3f ms, commit %.3f ms (medians); "
              "%.2f ids a round, %.2f ids/s over the rounds\n", live ? " (the stop)" : "", rounds, e.max_draft(),
              e.pos(), median(draft), median(verify), median(commit), double(ids) / rounds, ids * 1000.0 / all);
  std::printf("ids hash %016llx (every round's committed ids)\n", static_cast<unsigned long long>(hash));
  if (g_launches) std::printf("distinct routed experts a layer over a round's rows: %.1f\n", experts);
  std::printf("accepted drafts a round:");
  for (uint32_t j = 0; j < hist.size(); ++j) std::printf(" %u:%u", j, hist[j]);
  std::printf("\n");
  if (live) {
    std::printf("drafts verified a round:");
    for (uint32_t j = 0; j < at_k.size(); ++j) std::printf(" %u:%u", j, at_k[j]);
    std::printf("\n");
  }
  std::printf("ids (the warm-up's too):");
  for (uint32_t id : out) std::printf(" %u", id);
  std::printf("\n");
}

// server::dflash_stop replayed over the deepest K's rounds `rec` (one text whatever count a round verifies; under tp a
// narrow list's argmax can part from the 8-row list's at a near tie): each round's count from the stop on the verify
// price `ms` (by rows) and the draft pass, its ids min(kept, count) + 1 at the price of count + 1 rows and the pass, the
// calibration observing as in the rounds. `chosen_by`: the table the stop prices by, when not `ms`. Returns ids / s.
double replay(const std::vector<Round>& rec, const server::DraftCalib::SeedTable& seed,
              const std::array<double, server::LiveCost::kRows>& ms, double draft_ms,
              std::vector<uint32_t>* hist, const std::array<double, server::LiveCost::kRows>* chosen_by = nullptr) {
  const std::array<double, server::LiveCost::kRows>& price = chosen_by ? *chosen_by : ms;
  server::LiveCost live({{server::LiveCost::kFirstDepth, server::MtpCost::flash_next_dflash().padded()}});
  live.seed(server::LiveCost::kFirstDepth, price, draft_ms);
  const server::MtpCost c = live.at(server::LiveCost::kFirstDepth);
  server::DraftCalib calib{seed, 100.0};
  const uint32_t K = server::DraftCalib::kPositions;
  double ids = 0, t = 0;
  for (const Round& r : rec) {
    const uint32_t k = server::dflash_stop(calib, c, r.p.data(), K);
    const uint32_t j = std::min(r.kept, k);
    for (uint32_t i = 0; i < k && i <= j; ++i) calib.observe(i, r.p[i], i < j);
    ids += j + 1;
    t += ms[k] + draft_ms;
    ++(*hist)[k];
  }
  return ids * 1000.0 / t;
}

// a profiled list's launches (profile_wide: "d<dev> <where> <entry> <variant>" -> us) summed by kernel entry and device,
// then the linears' and crossings' (gemm_sm, gemv, tp_send, tp_sum) by binary
void by_kernel(const std::vector<std::pair<std::string, double>>& prof, uint32_t M) {
  std::map<std::string, std::pair<double, int>> by;   // "d<dev> <entry>" -> us, launches
  std::map<std::string, std::pair<double, int>> bin;  // "d<dev> <variant>" of the linears and crossings
  std::map<std::string, std::pair<double, int>> dev_sum;   // "d<dev>" -> us, launches
  double total = 0;
  for (const auto& [label, us] : prof) {
    if (label == "host wall ms") {
      std::printf("%u-row list: %.3f ms wall (profiled)\n", M, us / 1000);
      continue;
    }
    if (label.ends_with(" span")) {   // after the launches: the card's first start to its last end
      const std::string d = label.substr(0, label.find(' '));
      std::printf("%u-row list %s: %.3f ms span on the device, %.3f ms of %d launches, %.3f ms between them\n", M,
                  d.c_str(), us / 1000, dev_sum[d].first / 1000, dev_sum[d].second, (us - dev_sum[d].first) / 1000);
      continue;
    }
    if (g_launches) std::printf("launch %u-row %9.3f us  %s\n", M, us, label.c_str());
    std::istringstream in(label);
    std::string dev, where, entry, variant;
    in >> dev >> where >> entry >> variant;
    auto& b = by[dev + " " + entry];
    b.first += us;
    ++b.second;
    dev_sum[dev].first += us;
    ++dev_sum[dev].second;
    total += us;
    if (entry == "gemm_sm" || entry == "gemv" || entry == "tp_send" || entry == "tp_sum") {
      auto& v = bin[dev + " " + variant];
      v.first += us;
      ++v.second;
    }
  }
  std::vector<std::pair<double, std::string>> rows;
  for (const auto& [k, v] : by) rows.emplace_back(v.first, k + " x" + std::to_string(v.second));
  std::sort(rows.rbegin(), rows.rend());
  std::printf("%u-row list on the devices: %.3f ms of launches (sum), by kernel:\n", M, total / 1000);
  for (const auto& [us, name] : rows) std::printf("  %8.3f ms  %s\n", us / 1000, name.c_str());
  std::printf("the linears and crossings by binary:\n");
  for (const auto& [k, v] : bin)
    std::printf("  %8.3f ms  %s x%d (%.1f us a launch)\n", v.first / 1000, k.c_str(), v.second, v.first / v.second);
  std::fflush(stdout);
}

template <class E>
void run(E& e, const Ids& prompt, uint32_t rounds, bool stop, const server::DraftCalib::SeedTable& seed) {
  if (stop) {
    // timed from right after the prompt (b70-serve's measure before it waited for the lent experts), then settled
    const auto [early, early_draft] = price(e, prompt, false);
    const auto [ms, draft_ms] = price(e, prompt);
    for (const bool settled : {false, true}) {
      const auto& t = settled ? ms : early;
      std::printf("verify by rows at pos %zu, %s (ms, the median of 8):", prompt.size(),
                  settled ? "the lent experts in place" : "from right after the prompt");
      for (uint32_t m = 1; m <= server::LiveCost::kRows; ++m) std::printf(" %u: %.3f", m, t[m - 1]);
      std::printf("; the draft pass %.3f ms\n", settled ? draft_ms : early_draft);
    }
    // tp: the last narrow list (every row the plain step's arithmetic) and the first of the 8-row lists' form
    if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>)
      for (uint32_t M : {rq::kVerifyRows, rq::kVerifyRows + 1}) by_kernel(e.profile_wide(8, M), M);
    std::array<std::array<std::pair<uint32_t, uint32_t>, server::DraftCalib::kBins>, server::DraftCalib::kPositions>
        seen{};
    std::vector<Round> rec;
    rounds_from(e, prompt, rounds, nullptr, nullptr, &seen, &rec);
    // each round at the settled price; the stop choosing by the price from right after the prompt or the settled one
    for (const bool settled : {false, true}) {
      std::vector<uint32_t> hist(server::DraftCalib::kPositions + 1, 0);
      const double r = replay(rec, seed, ms, draft_ms, &hist, settled ? nullptr : &early);
      std::printf("the stop replayed over these rounds, priced %s: %.2f ids/s, drafts verified a round:",
                  settled ? "with the lent experts in place" : "from right after the prompt", r);
      for (uint32_t j = 0; j < hist.size(); ++j) std::printf(" %u:%u", j, hist[j]);
      std::printf("\n");
    }
    std::printf("tested / accepted by position (rows) and selector probability bin (columns, DraftCalib's):\n");
    for (uint32_t i = 0; i < server::DraftCalib::kPositions; ++i) {
      std::printf("  %u:", i);
      for (const auto& [n, ok] : seen[i]) std::printf(" %u/%u", n, ok);
      std::printf("\n");
    }
    server::LiveCost live({{server::LiveCost::kFirstDepth, server::MtpCost::flash_next_dflash().padded()}});
    live.seed(server::LiveCost::kFirstDepth, ms, draft_ms);
    server::DraftCalib calib{seed, 100.0};
    rounds_from(e, prompt, rounds, &live, &calib, nullptr);
    return;
  }
  e.reset();
  e.prefill(prompt);
  e.generate(64);
  std::printf("plain: 64 ids, %.2f t/s, %.3f ms a step\n", e.last_tok_per_s(), 1000.0 / e.last_tok_per_s());
  if (g_launches) {   // the plain list's launches on the device (8 replays), against the step's wall above
    const auto sum = [](const std::vector<double>& us) { return std::accumulate(us.begin(), us.end(), 0.0) / 1000; };
    // each launch in step_budget.py's line form, as the verify lists' ("launch 1-row <us> us d<card> <label>")
    const auto lines = [](const std::vector<double>& us, const std::vector<std::string>& labels, uint32_t card) {
      for (size_t i = 0; i < us.size(); ++i) std::printf("launch 1-row %9.3f us  d%u %s\n", us[i], card, labels[i].c_str());
    };
    if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) {
      const std::vector<double> a = e.profile_decode(0, 8), b = e.profile_decode(1, 8);
      std::printf("plain list on the devices: card 0 %.3f ms of %zu launches, card 1 %.3f ms of %zu\n", sum(a), a.size(),
                  sum(b), b.size());
      lines(a, e.step(0).labels, 0);
      lines(b, e.step(1).labels, 1);
    } else {
      const std::vector<double> a = e.profile_decode(8);
      std::printf("plain list on the device: %.3f ms of %zu launches\n", sum(a), a.size());
      lines(a, e.step().labels, 0);
    }
  }
  rounds_from(e, prompt, rounds, nullptr, nullptr, nullptr);
  by_kernel(e.profile_wide(8, rq::kDfRows), rq::kDfRows);
  if (g_launches && e.wide_built()) by_kernel(e.profile_wide(8, rq::kWideRows), rq::kWideRows);
  std::fflush(stdout);
}

// `rows`: several requests' steps on the rows' lists (the header): each step of `ks` (one entry a request, its drafts)
template <class E>
void rows_steps(E& e, const std::vector<uint32_t>& ks, uint32_t rounds, uint32_t base = 0,
                const std::vector<uint32_t>& slots = {}) {   // the requests' slots: base .., or `slots` (ascending)
  const uint32_t n = uint32_t(ks.size());
  const auto slot = [&](uint32_t r) { return slots.empty() ? base + r : slots[r]; };
  std::vector<double> draft, verify, commit;
  double all = 0;
  uint32_t ids = 0;
  uint64_t hash = 1469598103934665603ull;
  for (uint32_t s = 0; s < 16 + rounds; ++s) {
    const auto t0 = Clock::now();
    std::vector<typename E::DraftRun> dr;
    for (uint32_t r = 0; r < n; ++r)
      if (ks[r] > 0) dr.push_back({slot(r), ks[r], 0.0f, 0});
    if (!dr.empty()) e.draft_tap_rows(dr);
    std::vector<Ids> d(n);
    for (uint32_t r = 0; r < n; ++r)
      if (ks[r] > 0) d[r].assign(e.tap_readback(slot(r)).ids, e.tap_readback(slot(r)).ids + ks[r]);
    const auto t1 = Clock::now();
    std::vector<typename E::Run> runs;
    for (uint32_t r = 0; r < n; ++r) runs.push_back({slot(r), ks[r]});
    e.verify_rows(runs);
    const uint32_t* v = e.rows_ids();
    const auto t2 = Clock::now();
    uint32_t got = 0, at = 0;
    for (uint32_t r = 0; r < n; ++r) {
      const uint32_t* x = v + at;
      uint32_t j = 0;
      while (j < ks[r] && d[r][j] == x[j]) ++j;
      for (uint32_t i = 0; i <= j; ++i) hash = (hash ^ x[i]) * 1099511628211ull;
      got += j + 1;
      at += ks[r] + 1;
      e.select(slot(r));
      e.commit(j, x[j], true);
    }
    if (s < 16) continue;
    draft.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
    verify.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
    commit.push_back(since(t2));
    all += since(t0);
    ids += got;
  }
  std::string label;
  for (uint32_t k : ks) label += (label.empty() ? "" : "/") + std::to_string(k);
  if (base != 0) label += " on slots " + std::to_string(base) + ".." + std::to_string(base + n - 1);
  if (!slots.empty()) label += " on slots";
  for (uint32_t x : slots) label += " " + std::to_string(x);
  std::printf("%u requests' steps at K %s: %u; draft %.3f ms, verify %.3f ms, commit %.3f ms (medians), %.3f ms a "
              "step in all; %.2f ids a step, %.2f ids/s over the steps; ids hash %016llx\n", n, label.c_str(), rounds,
              median(draft), median(verify), median(commit), all / rounds, double(ids) / rounds, ids * 1000.0 / all,
              static_cast<unsigned long long>(hash));
  std::fflush(stdout);
}

// each request's prompt a cut of the one prompt (the whole, then 1/2, 3/4, 5/8, 7/8, 3/8, 13/16, 11/16 of it)
std::array<size_t, 16> rows_cuts(size_t n) {
  return {n,          n / 2,           n * 3 / 4,       n * 5 / 8,       n * 7 / 8,       n * 3 / 8,
          n * 13 / 16, n * 11 / 16,    n * 9 / 16,      n * 15 / 16,     n * 17 / 32,     n * 19 / 32,
          n * 21 / 32, n * 23 / 32,    n * 25 / 32,     n * 27 / 32};
}

// The KV pages the requests hold at once: each its cut and 16 + `rounds` steps of up to kDfRows rows. The
// engine's default pool, one request's context shared, is too small for them (16384: 8 pages; a 4096-id prompt's
// four requests take 9 by the four-request steps).
uint32_t rows_pool_pages(const std::vector<std::pair<std::string, Ids>>& prompts, uint32_t rounds, uint32_t max_len,
                         uint32_t seqs) {
  uint32_t most = 0;
  for (const auto& [path, prompt] : prompts) {
    const std::array<size_t, 16> cut = rows_cuts(prompt.size());
    uint32_t n = 0;
    for (uint32_t r = 0; r < seqs; ++r)
      n += runtime::kv_pages(uint32_t(std::min<size_t>(cut[r] + size_t(16 + rounds) * rq::kDfRows, max_len)));
    most = std::max(most, n);
  }
  return most;
}

// a row list's launches profiled (8 replays) under a marker line naming the requests and their K
template <class E>
void profile_set(E& e, const std::vector<typename E::Run>& runs) {
  if (g_times) return;
  std::string label;
  for (const auto& r : runs) label += (label.empty() ? "" : "/") + std::to_string(r.k);
  std::printf("== rows profile: %zu requests at K %s\n", runs.size(), label.c_str());
  uint32_t rows = 0;
  for (const auto& r : runs) rows += r.k + 1;
  by_kernel(e.profile_rows(runs, 8), rows);
}

// each request's prompt a cut (rows_cuts), prefilled; then the steps
template <class E>
void run_rows(E& e, const Ids& prompt, uint32_t rounds, uint32_t seqs) {
  const std::array<size_t, 16> cut = rows_cuts(prompt.size());
  const auto fill = [&](uint32_t n, uint32_t base = 0) {
    for (uint32_t r = 0; r < n; ++r) {
      e.select(base + r);
      e.reset();
      e.prefill(g_mix.empty() ? Ids(prompt.begin(), prompt.begin() + cut[r]) : g_mix.at(r));
    }
  };
  if (!g_slots.empty()) {
    for (size_t r = 0; r < g_slots.size(); ++r) {
      e.select(g_slots[r]);
      e.reset();
      e.prefill(Ids(prompt.begin(), prompt.begin() + cut[r]));
    }
    rows_steps(e, std::vector<uint32_t>(g_slots.size(), rq::kMaxDraft), rounds, 0, g_slots);
    return;
  }
  const uint32_t K = e.rows_max_k(2);
  for (const auto& [n, row] : g_counts) {
    std::vector<typename E::Run> runs;
    for (uint32_t i = 0; i < n; ++i) runs.push_back({i, row > 0 ? row - 1 : n == 2 ? K : rq::kMaxDraft});
    fill(n);
    rows_steps(e, std::vector<uint32_t>(n, runs[0].k), rounds);
    if (n == 2 && row == 0) {
      fill(n);
      rows_steps(e, {rq::kMaxDraft, rq::kMaxDraft}, rounds);
    }
    fill(n);
    profile_set(e, runs);
  }
  if (!g_counts.empty()) return;
  fill(2);
  rows_steps(e, {K, K}, rounds);
  fill(2);
  rows_steps(e, {rq::kMaxDraft, rq::kMaxDraft}, rounds);
  fill(2);
  profile_set(e, {{0, K}, {1, K}});
  for (uint32_t n = 3; n <= seqs; ++n) {
    fill(n);
    rows_steps(e, std::vector<uint32_t>(n, rq::kMaxDraft), rounds);
    std::vector<uint32_t> slots(n);
    std::iota(slots.begin(), slots.end(), 0u);
    // n requests' list at 4 rows each (past four the 32-row list, where it is built; past eight the 64-row one)
    if ((n == 4 || n == 6 || n == 8 || n == 16) && (n <= 4 || e.spans(slots))) {
      fill(n);
      std::vector<typename E::Run> runs;
      for (uint32_t r = 0; r < n; ++r) runs.push_back({r, rq::kMaxDraft});
      profile_set(e, runs);
    }
    if (n == 3 && e.rows_max_k(3) > rq::kMaxDraft) {   // the request on the whole prompt at 8 rows
      fill(n);
      rows_steps(e, {e.rows_max_k(3), rq::kMaxDraft, rq::kMaxDraft}, rounds);
    }
  }
  // the same steps on the requests at the top of the slots (past 8 requests a step of up to 8 not all in 0..7 takes a
  // 32-row list over its own requests): the same prompts and K, so each ids hash equals the one above at that count
  for (uint32_t n : {2u, 3u, 4u, 8u}) {
    if (seqs < 8 + n) continue;
    fill(n, seqs - n);
    rows_steps(e, std::vector<uint32_t>(n, rq::kMaxDraft), rounds, seqs - n);
  }
  // the same counts at K 0 and at K 1 past four requests: on the narrow lists, then on the 32- or 64-row lists
  if (e.narrow_built()) {
    for (uint32_t k : {0u, 1u})
      for (uint32_t n = 5; n <= seqs; ++n)
        for (bool on : {true, false}) {
          e.use_narrow(on);
          std::printf("-- %s lists\n", on ? "narrow" : "4-row");
          fill(n);
          rows_steps(e, std::vector<uint32_t>(n, k), rounds);
        }
    e.use_narrow(true);
  }
  // the uneven counts a confidence cut leaves
  fill(2);
  rows_steps(e, {rq::kMaxDraft, 1}, rounds);
  for (uint32_t n = 4; n <= seqs; n *= 2) {
    fill(n);
    std::vector<uint32_t> ks;
    for (uint32_t r = 0; r < n; ++r) ks.push_back(std::array<uint32_t, 4>{1, rq::kMaxDraft, 1, 2}[r % 4]);
    rows_steps(e, ks, rounds);
  }
}

// a draft list built again with a timestamp event a launch: its host wall (submit to done) and its launches by entry
// and in order, summed over the replays
struct DraftPart {
  const char* name;
  runtime::CapturedStep* step;
  runtime::ProfileEvents* prof;
  double wall = 0;
  std::map<std::string, std::pair<double, int>> by{};
  std::vector<double> us = std::vector<double>(step->kernel_count, 0.0);

  void timed(l0::Queue& q) {
    for (l0::Event& ev : prof->events) ev.reset();
    const auto t0 = Clock::now();
    q.execute(step->list);
    q.synchronize();
    wall += since(t0);
  }
  void add() {
    for (size_t k = 0; k < step->kernel_count; ++k) {
      std::istringstream in(step->labels[k]);
      std::string where, entry;
      in >> where >> entry;
      auto& b = by[entry];
      b.first += prof->events[k].duration_us();
      ++b.second;
      us[k] += prof->events[k].duration_us();
    }
  }
  void print(uint32_t replays) const {
    double sum = 0;
    for (const auto& [k, v] : by) sum += v.first;
    for (size_t k = 0; g_launches && k < step->kernel_count; ++k)
      std::printf("launch draft %s %9.3f us  %s\n", name, us[k] / replays, step->labels[k].c_str());
    std::printf("draft %s: %.3f ms wall, %.3f ms of %zu launches (profiled, %u replays)\n", name, wall / replays,
                sum / 1000 / replays, step->kernel_count, replays);
    std::vector<std::pair<double, std::string>> rows;
    for (const auto& [k, v] : by) rows.emplace_back(v.first, k + " x" + std::to_string(v.second / replays));
    std::sort(rows.rbegin(), rows.rend());
    for (const auto& [t, n] : rows) std::printf("  %8.3f ms  %s\n", t / 1000 / replays, n.c_str());
  }
};

// tp: the split draft's three lists (the deferred projection at 3 rows, the layers' on card 0, the head's on card 1)
// built again with a timestamp event a launch, replayed `replays` times - the layers' and head's through the drafter's
// split draft (its Control set as a round's): each list's host wall (submit to done) and its launches by entry.
void profile_draft(rq::Qwen4ExpTpEngine& e, cq::Q4Drafter& dr, l0::Context& c0, l0::Context& c1, uint32_t replays) {
  namespace rd = runtime::dflash;
  rd::DFlashDrafter& d = dr.d;
  const rd::DFlashTarget t = dr.target(e.model());
  runtime::ProfileEvents pp(c0), pl(c0), ph(c1);
  runtime::CaptureOptions op, ol, oh;
  op.profile = &pp;
  ol.profile = &pl;
  oh.profile = &ph;
  runtime::CapturedStep proj = rd::build_dflash_project(c0, d.weights(), d.buffers(), op);
  runtime::CapturedStep lay =
      rd::build_dflash_draft_layers(c0, d.weights(), t, d.buffers(), e.control_block(0), d.head_side(), 0, ol);
  runtime::CapturedStep head =
      rd::build_dflash_draft_head(c1, d.weights(), t, d.buffers(), e.control_block(1), d.head_side(), 0, oh);
  l0::Queue q0(c0), q1(c1);
  DraftPart parts[3] = {{"projection (3 rows)", &proj, &pp}, {"layers (card 0)", &lay, &pl},
                        {"head (card 1)", &head, &ph}};
  for (uint32_t i = 0; i < replays; ++i) {
    d.projection(e.pos() - 3, 3);
    parts[0].timed(q0);
    d.draft_with([&](l0::CmdList&) { parts[1].timed(q0); }, [&](l0::CmdList&) { parts[2].timed(q1); },
                 e.max_draft(), 0.0f, 0);
    for (DraftPart& p : parts) p.add();
  }
  for (const DraftPart& p : parts) p.print(replays);
  std::fflush(stdout);
}

// one card: the draft's two lists - the deferred projection at 3 rows and the draft list over the card's Control - built again with a timestamp event a launch, replayed `replays`
// times through the drafter's draft (its Control set as a round's).
void profile_draft(rq::Qwen4ExpEngine& e, cq::Q4Drafter& dr, l0::Context& c, uint32_t replays) {
  namespace rd = runtime::dflash;
  rd::DFlashDrafter& d = dr.d;
  runtime::ProfileEvents pp(c), pd(c);
  runtime::CaptureOptions op, od;
  op.profile = &pp;
  od.profile = &pd;
  runtime::CapturedStep proj = rd::build_dflash_project(c, d.weights(), d.buffers(), op);
  runtime::CapturedStep draft =
      rd::build_dflash_draft(c, d.weights(), dr.target(e.model()), d.buffers(), e.control_block(), od);
  l0::Queue q(c);
  DraftPart parts[2] = {{"projection (3 rows)", &proj, &pp}, {"draft list", &draft, &pd}};
  for (uint32_t i = 0; i < replays; ++i) {
    d.projection(e.pos() - 3, 3);
    parts[0].timed(q);
    d.draft_with([&](l0::CmdList&) { parts[1].timed(q); }, e.max_draft(), 0.0f, 0);
    for (DraftPart& p : parts) p.add();
  }
  for (const DraftPart& p : parts) p.print(replays);
  std::fflush(stdout);
}

// one card: the batched draft's list over two requests at K 3 (their blocks packed in 8 rows), over four (16 rows, the
// first session group's) and over eight (the list over every session, 32 rows), built again with a timestamp event a
// launch, replayed `replays` times through the drafter's batched draft (the requests where run_rows left them)
void profile_draft_rows(rq::Qwen4ExpEngine& e, cq::Q4Drafter& dr, l0::Context& c, uint32_t replays) {
  namespace rd = runtime::dflash;
  namespace kd = kernels::dflash;
  rd::DFlashDrafter& d = dr.d;
  std::vector<const void*> ctrls;
  for (uint32_t r = 0; r < e.seqs(); ++r) {
    e.select(r);
    ctrls.push_back(e.control_block().ptr());
  }
  const auto at = [&](uint32_t slot) {
    e.select(slot);
    return runtime::TapDrafter::SlotAt{e.pos(), e.max_len(), e.pending()};
  };
  l0::Queue q(c);
  for (const uint32_t n : {2u, 4u, 8u}) {
    // the smallest list the drafter packs n blocks of 4 rows into (its 8, 16 and 32 rows)
    const uint32_t rows = n * 4 <= kd::kM ? kd::kM : n * 4 <= kd::kSeqsRowsHalf ? kd::kSeqsRowsHalf : kd::kSeqsRows;
    runtime::ProfileEvents pd(c);
    runtime::CaptureOptions od;
    od.profile = &pd;
    // past kSeqs sessions the drafter's lists are a group's (the first group's Controls for 2 and 4 requests) and the
    // one over every session (8)
    const size_t on = ctrls.size() > kd::kSeqs && n <= kd::kSeqs ? kd::kSeqs : ctrls.size();
    runtime::CapturedStep draft = rd::build_dflash_draft_seqs(
        c, d.weights(), dr.target(e.model()), d.buffers(),
        std::vector<const void*>(ctrls.begin(), ctrls.begin() + on), od, rows);
    std::vector<runtime::TapDrafter::DraftRun> runs;
    for (uint32_t r = 0; r < n; ++r) runs.push_back({r, 3, 0.0f, 0});
    const std::string name = std::to_string(n) + " requests at K 3 (" + std::to_string(rows) + "-row list)";
    DraftPart p{name.c_str(), &draft, &pd};
    for (uint32_t i = 0; i < replays; ++i) {
      d.draft_rows_with(runs, at, [&](l0::CmdList&) { p.timed(q); });
      p.add();
    }
    p.print(replays);
  }
  e.select(0);
  std::fflush(stdout);
}

}  // namespace

int main(int argc_in, char** argv_in) {
  bool kv8 = false, mix = false;
  uint32_t max_len = 16384, seqs = 8;
  std::vector<char*> args;
  for (int i = 0; i < argc_in; ++i) {
    const std::string w = argv_in[i];
    if (w == "--launches") {
      g_launches = true;
    } else if (w == "--times") {
      g_times = true;
    } else if (w == "--mix") {
      mix = true;
    } else if ((w == "--kv-cache" || w == "--max-len" || w == "--seqs" || w == "--counts" || w == "--slots") &&
               i + 1 < argc_in) {
      const std::string v = argv_in[++i];
      if (w == "--max-len") max_len = uint32_t(std::stoul(v));
      else if (w == "--seqs") seqs = uint32_t(std::stoul(v));
      else if (w == "--slots") {
        std::istringstream in(v);
        for (std::string n; std::getline(in, n, ',');) g_slots.push_back(uint32_t(std::stoul(n)));
      } else if (w == "--counts") {
        std::istringstream in(v);
        for (std::string n; std::getline(in, n, ',');) {
          const size_t x = n.find('x');
          g_counts.emplace_back(uint32_t(std::stoul(n)), x == n.npos ? 0 : uint32_t(std::stoul(n.substr(x + 1))));
        }
      }
      else if (v == "int8" || v == "bf16") kv8 = v == "int8";
      else return 2;
    } else {
      args.push_back(argv_in[i]);
    }
  }
  const int argc = int(args.size());
  char** argv = args.data();
  const std::string last = argc == 8 ? argv[7] : "";
  if (argc < 6 || argc > 8 || (argc == 8 && last != "stop" && last != "rows" && last != "list")) {
    std::fprintf(stderr, "usage: qwen4_dflash_rounds <checkpoint> <drafter> <prompt.ids>[,...]|<prompts.list> "
                 "one|tp <rounds> [weights-cache-dir|-] [stop|rows|list] [--kv-cache bf16|int8] [--max-len N] [--seqs N] [--counts N,..] [--slots N,..] [--mix] [--times] [--launches]\n");
    return 2;
  }
  const bool stop = last == "stop", rows = last == "rows", list = last == "list";
  const std::string mode = argv[4];
  if (mode != "one" && mode != "tp") return 2;
  const uint32_t rounds = uint32_t(std::stoul(argv[5]));
  cq::DecodeArgs a;
  a.path = loader::resolve_snapshot(argv[1]);
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : cli::Parallel::One;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.max_len = cli::MaxLenArg{false, max_len};
  a.kv8 = kv8;
  if (rows) {
    a.seqs = seqs;
    a.host_experts = rq::CpuExperts::Mode::Off;   // the rows' lists are built without the CPU experts route
  }
  if (argc >= 7 && std::string(argv[6]) != "-") a.weights_cache = argv[6];
  loader::DraftFormat f{};
  const loader::DFlashCheckpoint ck = loader::flash_next::open(argv[2], f);
  model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  loader::flash_next::check(ck, shape);
  a.dflash = ck.desc();
  a.df_format = f;
  std::vector<std::pair<std::string, Ids>> prompts;
  for (std::istringstream in(list ? std::string() : argv[3]); std::getline(in, prompts.emplace_back().first, ',');)
    prompts.back().second = cq::read_ids(prompts.back().first, full.vocab, model::q4_model_name(full));
  prompts.pop_back();
  if (mix) {
    if (!rows || prompts.size() < a.seqs) throw std::runtime_error("--mix goes with rows and a prompt file a request");
    for (const auto& [path, ids] : prompts) g_mix.push_back(ids);
    // the pool holds the longest prompt's cuts (rows_pool_pages): the one prompt the steps are named by
    std::ranges::sort(prompts, [](const auto& x, const auto& y) { return x.second.size() > y.second.size(); });
    prompts.resize(1);
  }
  if (rows) full.pool_pages = rows_pool_pages(prompts, rounds, max_len, a.seqs);   // planned with the rest of the card
  const loader::Q4PleHost ple(loader::q4_ple_dir(a.path));
  a.cards = mode == "one" ? 1 : 2;
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = [&] {
    cli::StdoutToStderr redirect;
    return loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
                                 s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(),
                                 a.weights_cache);
  }();
  model.desc.seqs = s.desc.seqs;
  model.desc.pool_pages = s.desc.pool_pages;
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck.desc().max_k());
  std::printf("qwen4_dflash_rounds: %s, max_len %u, the drafter %s (%s)\n", mode.c_str(), s.max_len, argv[2],
              loader::draft_format_name(f));
  const auto& seed =
      model::q4_model_name(full) == "Qwen4-35B-A3B" ? server::kQwen4Dflash2CalibSeed : server::kFlashNextDflash2CalibSeed;
  // `list`: the stop arms over Qwen3.8-Flash-Next's seed and Qwen4-35B-A3B's
  const auto read = [&](const std::string& path) { return cq::read_ids(path, full.vocab, model::q4_model_name(full)); };
  const std::vector<SeedArm> arms = {{"fn", &server::kFlashNextDflash2CalibSeed}, {"q4", &server::kQwen4Dflash2CalibSeed}};
  const auto each = [&](auto&& body) {
    for (const auto& [path, prompt] : prompts) {
      std::printf("prompt %s, %zu ids\n", path.c_str(), prompt.size());
      body(prompt);
    }
  };
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    e.prepare_prefill();
    if (rows) e.build_rows();
    if (list)
      run_list(e, argv[3], read, rounds, arms, server::MtpCost::flash_next_dflash());
    else
      each([&](const Ids& prompt) {
        if (rows) {   // one request's prices first (b70-serve's load-time measure), then the requests' row steps
          e.select(0);
          const auto [ms, draft_ms] = price(e, prompt);
          std::printf("verify by rows at pos %zu, one request (ms, the median of 8):", prompt.size());
          for (uint32_t m = 1; m <= server::LiveCost::kRows; ++m) std::printf(" %u: %.3f", m, ms[m - 1]);
          std::printf("; the draft pass %.3f ms\n", draft_ms);
          run_rows(e, prompt, rounds, seqs);
          return;
        }
        run(e, prompt, rounds, stop, seed);
        if (!stop) profile_draft(e, drafter, *c0, *c1, 16);
      });
    return 0;
  }
  rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, runtime::PipelineOptions{}, {}, a.host_experts,
                       &drafter.d);
  drafter.attach(e, ctx, s.max_len);
  if (rows) e.build_rows();
  e.prepare_prefill();
  if (list)
    run_list(e, argv[3], read, rounds, arms, server::MtpCost::flash_next_dflash());
  else
    each([&](const Ids& prompt) {
      if (rows) {
        if (g_times) {   // one request's prices first (b70-serve's load-time measure)
          e.select(0);
          const auto [ms, draft_ms] = price(e, prompt);
          std::printf("verify by rows at pos %zu, one request (ms, the median of 8):", prompt.size());
          for (uint32_t m = 1; m <= server::LiveCost::kRows; ++m) std::printf(" %u: %.3f", m, ms[m - 1]);
          std::printf("; the draft pass %.3f ms\n", draft_ms);
        }
        run_rows(e, prompt, rounds, seqs);
        if (g_launches) profile_draft_rows(e, drafter, *ctx.back(), 16);
      } else {
        run(e, prompt, rounds, stop, seed);
        if (!stop && g_launches) profile_draft(e, drafter, *ctx.back(), 16);
      }
    });
  return 0;
}
