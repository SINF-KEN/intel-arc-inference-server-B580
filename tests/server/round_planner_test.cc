// server/round_planner.h with server/draft_odds.h and draft_round.h, host only: the measured odds rise with the stated
// ones and follow what the target keeps; a row's likeliest candidate is the id the walk picks, greedy and under a sampled
// request's noise; a DFlash 2 tree's nodes carry the scores after their own sender; a step's cost holds where half of its
// steps ran beside other work; and a plan is the best of every way to fill its lists.
//
//   round_planner_test --replay [--steps <file>] <recording>...
// serves the recorded answers (muse_dflash_test --record) with the planner, 1 to 8 requests at once: ids a second as chains
// and with trees, each step taking its figure. The figures are Muse Glimmer 1.5's on one card and two, or those of a file
// with a line a measured step, "<mode> depth D requests R draft K: X ms" and "<mode> depth D requests R rows M: X ms".
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <numeric>
#include <print>
#include <random>
#include <ranges>
#include <regex>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/muse_serve.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "server/adaptive_k.h"
#include "server/draft_round.h"

namespace {

using runtime::dflash::DFlashDraftOut;
constexpr uint32_t kVocab = 512, kRank = 32, kRows = 15;

uint16_t to_bf16(float f) { return uint16_t(std::bit_cast<uint32_t>(f) >> 16); }

struct Drafter {
  std::vector<uint16_t> pred, succ;
  std::vector<float> hid;
  runtime::dflash::PairView view() const { return {pred.data(), succ.data(), hid.data(), kVocab, kRank}; }
};

// a draft as the walk leaves it: random candidates, the scores after each picked sender, the picks at T with the noise
DFlashDraftOut draft(std::mt19937& g, Drafter& d, float T, server::Noise n) {
  std::normal_distribution<float> x(0.0f, 0.5f);
  d.pred.resize(size_t(kVocab) * kRank);
  d.succ.resize(d.pred.size());
  d.hid.resize(size_t(kRows + 1) * kRank);
  for (auto* v : {&d.pred, &d.succ})
    for (uint16_t& h : *v) h = to_bf16(x(g));
  for (float& h : d.hid) h = x(g);
  DFlashDraftOut o{};
  o.anchor = g() % kVocab;
  uint32_t sender = o.anchor;
  std::vector<uint32_t> ids(kVocab);
  for (uint32_t i = 0; i < kVocab; ++i) ids[i] = i;
  for (uint32_t j = 0; j < kRows; ++j) {
    std::shuffle(ids.begin(), ids.end(), g);
    uint32_t* cand = j < 8 ? o.cand[j] : o.x_cand[j - 8];
    float* unary = j < 8 ? o.unary[j] : o.x_unary[j - 8];
    float* scores = j < 8 ? o.scores[j] : o.x_scores[j - 8];
    for (uint32_t c = 0; c < 16; ++c) {
      cand[c] = ids[c];
      unary[c] = 4.0f * x(g);
    }
    runtime::dflash::pair_row(d.view(), o, j, sender, scores);
    double best = -INFINITY;
    uint32_t pick = 0;
    for (uint32_t c = 0; c < 16; ++c) {
      double v = scores[c];
      if (T > 0.0f)
        v = v / T - std::log(-std::log1p(-double(server::noise_uniform(n.key, n.pos + j + server::kNoiseSalt, cand[c]))));
      if (v > best) {
        best = v;
        pick = c;
      }
    }
    (j < 8 ? o.chosen[j] : o.x_chosen[j - 8]) = pick;
    (j < 8 ? o.ids[j] : o.x_ids[j - 8]) = sender = cand[pick];
  }
  return o;
}

void test_odds() {
  server::DraftOdds m;
  CHECK_EQ(m.measured(0.0), 0.0);
  CHECK_NEAR(m.measured(1.0), 1.0, 2e-4);
  const auto rises = [&] {
    for (int i = 1; i <= 1000; ++i) CHECK(m.measured(i / 1000.0) > m.measured((i - 1) / 1000.0));
  };
  rises();
  // a target that keeps nine of ten candidates stated as even chances: the odds go there, those far from it stay
  const double before = m.measured(0.05);
  std::mt19937 g(3);
  for (int i = 0; i < 4000; ++i) m.observe(m.measured(0.6), g() % 10 != 0);
  CHECK(m.measured(0.6) > 0.75 && m.measured(0.6) < 0.9);   // the start keeps its weight
  CHECK_NEAR(m.measured(0.05), before, 1e-6);
  rises();
}

void test_tree() {
  std::mt19937 g(5);
  for (int i = 0; i < 400; ++i) {
    const float T = i % 2 ? 0.8f : 0.0f;
    const uint32_t depth = i % 3 ? 15 : 3;
    const server::Noise n{g(), uint32_t(g() % 100000)};
    Drafter d;
    const DFlashDraftOut o = draft(g, d, T, n);
    const server::DraftOdds odds;
    const server::RowOdds row{odds, o, T, n};
    double lp[16];
    for (uint32_t j = 0; j < kRows; ++j) {   // the likeliest candidate is the walk's pick
      row(j, o.scores_row(j), lp);
      CHECK_EQ(uint32_t(std::max_element(lp, lp + 16) - lp), o.chosen_at(j));
      for (double v : lp) CHECK(v <= 0.0);
    }
    const std::vector<double> chain = server::chain_odds(row, kRows);
    CHECK(std::ranges::is_sorted(chain, std::greater<>()));
    const runtime::TreeOrder order = server::odds_tree(row, 15, depth, [&](uint32_t j, uint32_t, uint32_t sender, float* out) {
      runtime::dflash::pair_row(d.view(), o, j, sender, out);
    });
    const runtime::DraftTree t = runtime::tree_of(o, order, 15);
    CHECK_EQ(t.rows, 16u);
    double sum = 0.0, best = 0.0;
    for (uint32_t r = 1; r < t.rows; ++r) {   // each node's odds after its own parent
      const uint32_t j = t.depth[r] - 1;
      CHECK(t.depth[r] <= depth);
      float s[16];
      runtime::dflash::pair_row(d.view(), o, j, t.id[t.parent[r]], s);
      row(j, s, lp);
      CHECK_NEAR(t.logp[r], t.logp[t.parent[r]] + lp[t.cand[r]], 1e-9);
      sum += std::exp(t.logp[r]);
    }
    for (uint32_t j = 0; j < depth; ++j) best += chain[j];
    CHECK(sum >= best - 1e-9);   // no chain of as many nodes promises more
  }
}

server::StepFigures figures() { return cli::muse::step_figures(/*tp=*/true); }
uint32_t muse_list(uint32_t rows, bool trees) {
  if (rows > 32) return 0;
  return trees ? std::max(8u, std::bit_ceil(rows)) : std::bit_ceil(rows);
}

void test_costs() {
  using server::Step;
  server::StepCosts c(figures(), /*learns=*/true);
  CHECK_NEAR(c.ms(Step::Chain, 16, 1, 4096), 21.6, 1e-9);
  CHECK_NEAR(c.ms(Step::Tree, 16, 1, 4096), 21.85, 1e-9);
  CHECK_NEAR(c.ms(Step::Chain, 16, 1, (4096 + 32768) / 2), 22.3, 1e-9);
  CHECK(c.unknown(Step::Chain, 16, 1, 4096));
  // this server's 16-row list takes 18 ms; every second step runs beside a prompt's chunk
  for (int i = 0; i < 40; ++i) c.timed(Step::Chain, 16, 1, 4096, i % 2 ? 18.0 + 0.01 * (i % 5) : 60.0 + i);
  CHECK_NEAR(c.ms(Step::Chain, 16, 1, 4096), 18.0, 0.1);
  CHECK(!c.unknown(Step::Chain, 16, 1, 4096));
  CHECK_NEAR(c.ms(Step::Chain, 8, 1, 4096), 18.3 * 18.0 / 21.6, 0.1);   // the other lists as much faster
  CHECK_NEAR(c.ms(Step::Draft, 1, 1, 4096), 3.56, 1e-9);                // another step
  for (int i = 0; i < 16; ++i) c.timed(Step::Chain, 16, 1, 4096, 25.0);   // it takes longer now
  CHECK_NEAR(c.ms(Step::Chain, 16, 1, 4096), 25.0, 1e-3);
  server::StepCosts fixed(figures(), /*learns=*/false);
  for (int i = 0; i < 16; ++i) fixed.timed(Step::Chain, 16, 1, 4096, 5.0);
  CHECK_NEAR(fixed.ms(Step::Chain, 16, 1, 4096), 21.6, 1e-9);
}

void test_plan() {
  using Drafts = server::RoundPlanner::Drafts;
  std::mt19937 g(11);
  std::uniform_real_distribution<double> u(0.05, 1.0);
  const auto falling = [&](uint32_t n) {
    std::vector<double> x;
    for (double p = 1.0; x.size() < n;) x.push_back(p *= u(g));
    return x;
  };
  server::RoundPlanner planner(figures(), muse_list, /*learns=*/false);
  uint32_t trees = 0;
  for (int i = 0; i < 300; ++i) {
    const uint32_t requests = 1 + g() % 3, most = requests == 1 ? 15 : 5, budget = requests == 3 ? 16 : 32;
    std::vector<Drafts> d(requests);
    for (Drafts& x : d) {
      x.chain = falling(g() % 5 ? most : 0);
      if (i % 2 && !x.chain.empty()) {
        x.tree = falling(most);
        for (uint32_t j = 0; j < most; ++j) x.tree[j] = std::max(x.tree[j], x.chain[j]);
      }
    }
    const double spent = 4.0;
    const server::RoundPlanner::Plan p = planner.plan(d, budget, 4096, spent);
    double best = 0.0;
    for (const bool tree : {false, true}) {   // every count of every request
      std::vector<uint32_t> n(requests, 0);
      for (bool more = true; more;) {
        double ids = requests;
        uint32_t rows = requests;
        for (uint32_t r = 0; r < requests; ++r) {
          const auto& k = tree ? d[r].tree : d[r].chain;
          rows += n[r];
          for (uint32_t j = 0; j < n[r]; ++j) ids += k[j];
        }
        if (rows <= budget)
          best = std::max(best, ids / (spent + planner.costs.rest() +
                                       planner.costs.ms(tree ? server::Step::Tree : server::Step::Chain,
                                                        muse_list(rows, tree), requests, 4096)));
        more = false;
        for (uint32_t r = 0; r < requests && !more; ++r) {
          more = n[r] < (tree ? d[r].tree : d[r].chain).size();
          n[r] = more ? n[r] + 1 : 0;
        }
      }
    }
    CHECK_NEAR(p.ids / p.ms, best, 1e-9);
    uint32_t rows = requests;
    for (uint32_t r = 0; r < requests; ++r) {
      CHECK(p.n[r] <= (p.trees ? d[r].tree : d[r].chain).size());
      rows += p.n[r];
    }
    CHECK(rows <= p.rows && rows <= budget);
    trees += p.trees;
  }
  CHECK(trees > 0);
  // a server that measures tries a list its figures put near the best, until it knows what the list takes
  server::RoundPlanner learns(figures(), muse_list, /*learns=*/true);
  const std::vector<Drafts> d{{falling(15), {}}};
  uint32_t last = 0;
  for (int i = 0; i < 40; ++i) {
    last = learns.plan(d, 32, 4096, 3.56).rows;
    learns.costs.timed(server::Step::Chain, last, 1, 4096, figures().ms(server::Step::Chain, last, 4096));
  }
  CHECK_EQ(last, planner.plan(d, 32, 4096, 3.56).rows);
  // rounds that draft in vain stop, and are tried again now and then
  for (int i = 0; i < 20; ++i) learns.wrote(8, 4096, 8, 60.0);
  uint32_t drafted = 0;
  for (int i = 0; i < 640; ++i) drafted += learns.drafts(8, 4096);
  CHECK_EQ(drafted, 10u);
  // and the round that tries again verifies a draft, however unlikely
  const std::vector<Drafts> poor(8, Drafts{{1e-6, 1e-7}, {}});
  CHECK(std::ranges::any_of(learns.plan(poor, 32, 4096, 7.0).n, [](uint32_t n) { return n > 0; }));
  CHECK(std::ranges::all_of(planner.plan(poor, 32, 4096, 7.0).n, [](uint32_t n) { return n == 0; }));
  CHECK_EQ(learns.plan(poor, 8, 4096, 7.0).rows, 8u);   // no room for one
  CHECK(learns.drafts(1, 4096));
}

// What a model's steps of `requests` requests take, and its lists.
struct Prices {
  std::string name;
  uint32_t requests, budget;
  server::StepFigures figures;
  server::RoundPlanner::List list;
};
std::vector<Prices> every_model() {
  namespace rq = runtime::qwen4exp;
  std::vector<Prices> v;
  for (const bool tp : {false, true})
    for (uint32_t n : {1u, 2u, 4u, 5u, 8u, 10u, 16u})
      v.push_back({tp ? "Muse, two cards" : "Muse, one card", n, 32, cli::muse::step_figures(tp), muse_list});
  // lists as wide as the deepest request's rows, for every request: 1, 2 or 4 (two requests: 8) rows each
  const auto lists = [&](const char* name, const rq::RowsPrice& p, uint32_t most) {
    for (uint32_t n : {1u, 2u, 4u, 5u, 8u, 10u, 16u}) {
      if (n > most) break;
      const rq::TpRowsRoute r = n <= 8 ? rq::TpRowsRoute{rq::rows_group1(8), rq::kTpRows, false, false, true, {true, true},
                                                         {true, true}, true}
                                       : rq::TpRowsRoute{rq::rows_group1(16), rq::kTpRows64, true, true, true,
                                                         {true, true}, {true, true}, true};
      std::vector<uint32_t> slots(n);
      std::iota(slots.begin(), slots.end(), 0);
      server::StepFigures f;
      f.at = {{4096, {}, 0, {}}};
      server::StepFigures::At& a = f.at[0];
      uint32_t widest = 0;
      for (uint32_t each : {1u, 2u, 4u, 8u}) {
        const std::vector<uint32_t> ks(n, each - 1);
        const double ms = n == 1 ? p.own[each - 1] : r.price(p, slots, ks, 32) - rq::rows_passes_price(p, ks, 32);
        if (!std::isfinite(ms)) break;
        widest = std::bit_ceil(n * each);
        a.verify[std::bit_width(widest) - 1] = ms;
      }
      a.draft = p.pass;
      a.shared.fill(rq::rows_passes_price(p, std::vector<uint32_t>(n, std::min(3u, widest / n - 1)), 32));
      v.push_back({name, n, widest, f, [widest](uint32_t rows, bool trees) {
                     return trees || rows > widest ? 0u : std::bit_ceil(rows);
                   }});
    }
  };
  lists("Qwen4, one card", rq::kRowsPriceOneCard, 8);
  lists("Qwen4, two cards", rq::kRowsPriceTp, 16);
  lists("Flash-Next, two cards", rq::kRowsPriceFlashNextTp, 16);
  const auto by_rows = [&](const char* name, uint32_t widest) {
    const server::RowCost c{true};
    server::StepFigures f;
    f.at = {{4096, {}, 16.0 * c.dflash8, {}}};
    for (uint32_t i = 0; 1u << i <= widest; ++i) f.at[0].verify[i] = 16.0 * c.verify(1u << i);
    f.at[0].shared.fill(16.0 * c.dflash32);
    for (uint32_t n : {1u, 2u, 4u, 5u, 8u, 16u})
      if (2 * n <= widest)
        v.push_back({name, n, widest, f, [widest](uint32_t rows, bool) { return rows > widest ? 0u : std::bit_ceil(rows); }});
  };
  by_rows("Qwen3.8", 32);
  by_rows("lists of up to 16 rows", 16);
  // a list set by the deepest request, whose first draft costs half a step
  server::StepFigures steep;
  steep.at = {{4096, {0, 0, 0, 0, 16.0, 24.0, 35.0}, 0.0, {}}};
  v.push_back({"a steep first draft", 10, 40, steep, [](uint32_t rows, bool trees) {
                 return trees || rows > 40 ? 0u : rows <= 10 ? 16u : rows <= 20 ? 32u : 64u;
               }});
  return v;
}

// Every request drafts in every round the planner drafts in. The drafts of the first `bad` requests are rejected for 60
// rounds, stated at `stated`, and kept from then on, stated at `later` (0: rejected for good); the others' are kept
// throughout, more of them than the lists take. A draft that was made and not verified teaches nothing. The share of the
// rounds past 124, where every retry must have come round, in which a request of the bad ones had a draft verified: the
// least of them and the most.
struct Verified {
  double least = 1.0, most = 0.0;
};
Verified drafts_turn(const Prices& m, uint32_t bad, double stated, double later) {
  constexpr uint32_t kBad = 60, kBack = kBad + 64, kRounds = kBack + 16 * 64;
  const uint32_t drafts = std::min(m.requests == 1 ? kRows : 7u, m.budget - m.requests);
  server::RoundPlanner planner(m.figures, m.list, /*learns=*/true);
  std::vector<uint32_t> verified(bad, 0);
  for (uint32_t i = 0; i < kRounds; ++i) {
    if (!planner.drafts(m.requests, 4096)) continue;
    std::vector<server::RoundPlanner::Drafts> d;
    std::vector<double> odds;
    const auto fails = [&](uint32_t r) { return r < bad && (i < kBad || later == 0.0); };
    for (uint32_t r = 0; r < m.requests; ++r) {
      odds.push_back(planner.odds.measured(fails(r) ? stated : r < bad ? later : 0.95));
      std::vector<double> chain;
      for (double all = odds[r]; chain.size() < drafts; all *= odds[r]) chain.push_back(all);
      d.push_back({chain, {}, r});
    }
    const double pass = m.requests == 1 ? m.figures.ms(server::Step::Draft, 1, 4096)
                                        : m.figures.ms(server::Step::SharedDraft, 32, 4096);
    const server::RoundPlanner::Plan plan = planner.plan(d, m.budget, 4096, pass);
    uint32_t wrote = 0;
    for (uint32_t r = 0; r < m.requests; ++r) {
      for (uint32_t j = 0; j < (fails(r) ? std::min(plan.n[r], 1u) : plan.n[r]); ++j) planner.odds.observe(odds[r], !fails(r));
      if (plan.n[r] > 0) planner.checked(r, !fails(r));
      wrote += 1 + (fails(r) ? 0 : plan.n[r]);
      if (r < bad && i >= kBack) verified[r] += plan.n[r] > 0;
    }
    planner.wrote(m.requests, 4096, wrote, plan.ms - planner.costs.rest());
  }
  const double rounds = kRounds - kBack;
  return {*std::ranges::min_element(verified) / rounds, *std::ranges::max_element(verified) / rounds};
}

uint32_t test_drafts_again() {
  uint32_t cases = 0;
  double least = 1.0, most = 0.0;
  for (const Prices& m : every_model())
    for (const uint32_t bad : {m.requests, 1u, m.requests - 1})
      for (const double stated : {0.02, 0.3, 0.9}) {
        if (bad == 0 || (bad < m.requests && m.requests == 1)) continue;
        const Verified back = drafts_turn(m, bad, stated, 0.95), never = drafts_turn(m, bad, stated, 0.0);
        const Verified same = drafts_turn(m, bad, stated, stated);
        // rejected for good: every request still has its retry within 16 x 64 rounds, and where no kept draft pays for a list it is a rare one
        if (back.least <= 0.5 || never.least == 0.0 || (bad == m.requests && never.most > 0.1) || same.least <= 0.5)
          std::println("{}, {} requests, {} with rejected drafts stated at {}: once kept verified in {:.2f} of the rounds, "
                       "the odds stated as before {:.2f}, never kept in {:.3f} to {:.3f}", m.name, m.requests, bad, stated,
                       back.least, same.least, never.least, never.most);
        least = std::min({least, back.least, same.least});
        CHECK(never.least > 0.0);
        if (bad == m.requests) most = std::max(most, never.most);
        ++cases;
      }
  std::println("drafts again: {} cases of prices, requests and odds; once kept, in {:.2f} of the rounds or more; never "
               "kept, in {:.3f} at most", cases, least, most);
  CHECK(least > 0.5);
  CHECK(most <= 0.1);
  return cases;
}

struct Recorded {
  std::vector<uint32_t> ids, chain, cand;   // prompt and answer; [positions][rows], [positions][rows][16]
  std::vector<float> table;                 // [positions][rows][16][16]
  float T = 0.0f;
  uint64_t key = 0;
  uint32_t n_prompt = 0, at = 0, rows = 0;  // at: the positions drafted at; rows: the drafts at each
};

std::vector<Recorded> read_recording(const std::string& path) {
  std::ifstream f(path, std::ios::binary);
  if (!f) throw std::runtime_error("cannot read " + path);
  uint64_t n = 0;
  f.read(reinterpret_cast<char*>(&n), 8);
  std::string head(n, '\0');
  f.read(head.data(), std::streamsize(n));
  const nlohmann::json h = nlohmann::json::parse(head);
  const auto get = [&](const std::string& name, auto& out) {
    const auto& o = h.at(name).at("data_offsets");
    const uint64_t begin = o.at(0), end = o.at(1);
    out.resize((end - begin) / 4);
    f.seekg(std::streamoff(8 + n + begin));
    f.read(reinterpret_cast<char*>(out.data()), std::streamsize(end - begin));
  };
  std::vector<Recorded> all;
  for (const auto& [key, about] : h.at("__metadata__").items()) {
    if (!h.contains(key + ".ids")) continue;
    const nlohmann::json m = nlohmann::json::parse(about.get<std::string>());
    Recorded r;
    r.n_prompt = m.at("n_prompt");
    r.T = m.value("temperature", 0.0f);   // none: a greedy walk's drafts, whatever drew the text
    server::Sampling s;
    s.greedy = false;
    s.has_seed = true;
    s.seed = m.value("seed", uint64_t(0));
    r.key = server::noise_key(s);
    get(key + ".ids", r.ids);
    get(key + ".chain", r.chain);
    get(key + ".cand", r.cand);
    get(key + ".table", r.table);
    r.at = h.at(key + ".chain").at("shape").at(0);
    r.rows = h.at(key + ".chain").at("shape").at(1);
    all.push_back(std::move(r));
  }
  return all;
}

DFlashDraftOut readback(const Recorded& r, uint32_t p) {
  DFlashDraftOut o{};
  o.anchor = r.ids[r.n_prompt + p];
  uint32_t from = 0;
  for (uint32_t j = 0; j < r.rows; ++j) {
    const uint32_t* cand = &r.cand[(size_t(p) * r.rows + j) * 16];
    const uint32_t id = r.chain[size_t(p) * r.rows + j], pick = uint32_t(std::find(cand, cand + 16, id) - cand);
    CHECK(pick < 16);
    std::copy_n(cand, 16, j < 8 ? o.cand[j] : o.x_cand[j - 8]);
    std::copy_n(&r.table[((size_t(p) * r.rows + j) * 16 + from) * 16], 16, j < 8 ? o.scores[j] : o.x_scores[j - 8]);
    (j < 8 ? o.ids[j] : o.x_ids[j - 8]) = id;
    (j < 8 ? o.chosen[j] : o.x_chosen[j - 8]) = from = pick;
  }
  return o;
}

// What a mode's steps take: figures by list, or a file's by requests and rows.
struct Steps {
  std::string mode;
  server::StepFigures figures;
  std::vector<uint32_t> depths;
  std::map<std::array<uint32_t, 3>, double> draft, rows;   // {depth, requests, drafts or rows}; empty: the figures

  // the most rows a step of these requests was timed with
  uint32_t most(uint32_t depth, uint32_t requests) const {
    uint32_t m = rows.empty() ? 32 : 0;
    for (const auto& [key, ms] : rows)
      if (key[0] == depth && key[1] >= requests) m = std::max(m, key[2]);
    return m;
  }
  bool serves(uint32_t depth, uint32_t requests) const {
    if (rows.empty()) return true;
    const auto it = draft.lower_bound({depth, requests, 0});
    return it != draft.end() && it->first[0] == depth && it->first[1] == requests && most(depth, requests) > requests;
  }
  double pass(uint32_t requests, uint32_t k, uint32_t depth) const {
    if (!draft.empty()) {   // the narrowest timed pass that makes k drafts, or the widest there is
      auto it = draft.lower_bound({depth, requests, k});
      if (it == draft.end() || it->first[0] != depth || it->first[1] != requests) --it;
      return it->second;
    }
    return requests == 1 ? figures.ms(server::Step::Draft, 1, depth)
                         : figures.ms(server::Step::SharedDraft, requests == 8 ? 32 : 16, depth);
  }
  // n rows of `requests`, `list` the list that takes them; a count between two measured ones takes the wider's time, and
  // a list never timed with so few requests what it adds to the widest that was, as with the next more
  double verify(uint32_t requests, uint32_t n, uint32_t list, bool tree, uint32_t depth) const {
    if (rows.empty()) return figures.ms(tree ? server::Step::Tree : server::Step::Chain, list, depth);
    // TREE_LIST: a list of trees takes its whole width's time, however many nodes it holds
    return measured(requests, tree && std::getenv("TREE_LIST") ? list : n, depth) + (tree ? figures.tree : 0.0);
  }
  // whether a list's time goes with the rows in it and not with its width (a line "<mode> rows priced each"): experts
  bool each = false;
  uint32_t list(uint32_t n, bool tree) const {
    if (rows.empty()) return muse_list(n, tree);
    return n <= 8 && (!tree || each) ? n : muse_list(n, tree);
  }

 private:
  double measured(uint32_t requests, uint32_t n, uint32_t depth) const {
    const auto it = rows.lower_bound({depth, requests, n});
    if (it != rows.end() && it->first[0] == depth && it->first[1] == requests) return it->second;
    CHECK(it != rows.end() && it != rows.begin() && it->first[0] == depth);
    const auto& [key, widest] = *std::prev(it);
    CHECK(key[0] == depth && key[1] == requests);
    return widest + measured(it->first[1], n, depth) - measured(it->first[1], key[2], depth);
  }
};

std::vector<Steps> read_steps(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  const std::regex line(R"(^(\S+) depth (\d+) requests (\d+) (draft|rows) (\d+): ([\d.]+) ms.*)");
  std::vector<Steps> all;
  std::smatch m;
  for (std::string l; std::getline(f, l);) {
    if (!all.empty() && l == all.back().mode + " rows priced each") all.back().each = true;
    if (!all.empty() && l.starts_with(all.back().mode + " tree: "))
      all.back().figures.tree = std::stod(l.substr(all.back().mode.size() + 7));
    if (!std::regex_match(l, m, line)) continue;
    if (all.empty() || all.back().mode != m[1]) all.push_back({.mode = m[1], .figures = {}, .depths = {}, .draft = {}, .rows = {}});
    Steps& s = all.back();
    const uint32_t depth = uint32_t(std::stoul(m[2]));
    if (s.depths.empty() || s.depths.back() != depth) s.depths.push_back(depth);
    (m[4] == "draft" ? s.draft : s.rows)[{depth, uint32_t(std::stoul(m[3])), uint32_t(std::stoul(m[5]))}] = std::stod(m[6]);
  }
  for (Steps& s : all) {   // what a server starts from: a figure a list, that of its fewest requests
    std::erase_if(s.depths, [&](uint32_t d) { return !s.serves(d, 1) && !s.serves(d, 2); });
    for (const uint32_t d : s.depths) {
      server::StepFigures::At at{d, {}, s.serves(d, 1) ? s.pass(1, 7, d) : 0.0, {}};
      for (uint32_t i = 0; i < 6; ++i)
        for (uint32_t r = 8; r >= 1; --r)
          if (const auto it = s.rows.find({d, r, 1u << i}); it != s.rows.end()) at.verify[i] = it->second;
      if (s.serves(d, 2)) at.shared[4] = s.pass(2, 7, d);
      if (s.serves(d, 8)) at.shared[5] = s.pass(8, 3, d);
      s.figures.at.push_back(at);
    }
  }
  return all;
}

// The recorded answers served by `requests` at once, each step taking its figure: ids a second.
struct Served {
  double ms = 0.0;
  uint64_t ids = 0, rounds = 0, plain = 0;
};
Served serve(const std::vector<Recorded>& all, const Steps& steps, uint32_t depth, uint32_t requests, bool trees) {
  struct Place {
    const Recorded* r = nullptr;
    uint32_t p = 0;
  };
  using server::Step;
  const server::StepFigures& real = steps.figures;
  const bool deep8 = requests == 8 && std::getenv("DEEP8");
  const uint32_t k = std::min(all.at(0).rows, requests == 1 ? kRows : requests <= 4 || deep8 ? 7 : 3);   // the draft pass's
  const double pass = deep8 ? 2 * steps.pass(4, k, depth) : steps.pass(requests, k, depth);
  // ONLY=chains8: chains of up to 8 rows and nothing else; ONLY=trees16: 16-row lists of trees, or the pending id alone
  const std::string only = std::getenv("ONLY") ? std::getenv("ONLY") : "";
  const auto list = [&](uint32_t rows, bool t) {
    if (only == "chains8") return t || rows > 8 ? 0u : steps.list(rows, false);
    if (only == "trees16") return t ? (rows <= 16 ? 16u : 0u) : (rows == 1 ? 1u : 0u);
    return t && !trees ? 0u : steps.list(rows, t);
  };
  server::RoundPlanner planner(real, list,
                               /*learns=*/true);
  Served s;
  uint32_t next = 0;
  const auto deal = [&](Place& x) {   // the next answer, each taken from its first eight positions on
    while (next < all.size() * 8) {
      x = {&all[next % all.size()], next / uint32_t(all.size())};
      ++next;
      if (x.p < x.r->at) return true;
    }
    return false;
  };
  std::vector<Place> at(requests);
  std::vector<uint32_t> slots(requests);
  std::iota(slots.begin(), slots.end(), 0);
  bool more = true;
  for (Place& x : at) more = more && deal(x);
  while (more) {
    std::vector<uint32_t> kept(requests, 0);
    if (!planner.drafts(requests, depth)) {
      s.ms += steps.verify(requests, requests, requests, false, depth) + real.rest;
      ++s.plain;
    } else {
      server::DraftRound round(planner, slots);
      for (uint32_t i = 0; i < requests; ++i) {
        const auto& [r, p] = at[i];
        round.drafted(i, readback(*r, p), k, kRows, r->T, {r->key, r->n_prompt + p},
                      [&](uint32_t j, uint32_t from, uint32_t, float* out) {
                        std::copy_n(&r->table[((size_t(p) * r->rows + j) * 16 + from) * 16], 16, out);
                      });
      }
      round.plan(steps.most(depth, requests), depth, pass);
      uint32_t n = 0;
      for (uint32_t i = 0; i < requests; ++i) n += round.rows(i);
      const double verify = steps.verify(requests, n, round.list(), round.trees(), depth);
      planner.costs.timed(round.step(), round.list(), requests, depth, verify);
      s.ms += pass + verify + real.rest;
      uint32_t wrote = 0;
      for (uint32_t i = 0; i < requests; ++i) {
        const runtime::DraftTree& t = round.tree(i);
        const uint32_t* text = &at[i].r->ids[at[i].r->n_prompt + at[i].p];
        const size_t left = at[i].r->ids.size() - at[i].r->n_prompt - at[i].p;
        std::vector<uint8_t> path{0};
        for (uint32_t c = 1; c < t.rows; ++c)   // a parent's index is below its children's
          if (t.parent[c] == path.back() && path.size() < left && t.id[c] == text[path.size()]) path.push_back(uint8_t(c));
        kept[i] = uint32_t(round.kept(i, path).size());
        wrote += kept[i] + 1;
      }
      planner.wrote(requests, depth, wrote, pass + verify);
    }
    ++s.rounds;
    for (uint32_t i = 0; i < requests; ++i) {
      at[i].p += kept[i] + 1;
      s.ids += kept[i] + 1;
      if (at[i].p >= at[i].r->at) more = deal(at[i]) && more;
    }
  }
  return s;
}

int replay(std::vector<std::string> paths) {
  std::vector<Steps> modes;
  if (paths[0] == "--steps") {
    CHECK(paths.size() > 2);
    modes = read_steps(paths[1]);
    paths.erase(paths.begin(), paths.begin() + 2);
  } else {
    std::vector<uint32_t> depths{4096, 32768};
    if (const char* d = std::getenv("DEPTHS")) {   // DEPTHS=4096,16384,..: Muse's figures at these depths
      depths.clear();
      for (const auto part : std::views::split(std::string_view(d), ','))
        depths.push_back(uint32_t(std::stoul(std::string(part.begin(), part.end()))));
    }
    modes = {{.mode = "one card ", .figures = cli::muse::step_figures(false), .depths = depths, .draft = {}, .rows = {}},
             {.mode = "two cards", .figures = cli::muse::step_figures(true), .depths = depths, .draft = {}, .rows = {}}};
  }
  for (const std::string& path : paths) {
    const std::vector<Recorded> all = read_recording(path);
    std::println("{}: {} answers", path, all.size());
    for (const Steps& m : modes)
      for (const uint32_t depth : m.depths)
        for (const uint32_t requests : {1u, 2u, 4u, 8u}) {
          if (!m.serves(depth, requests)) continue;
          std::string line;
          for (const bool trees : {false, true}) {
            const Served s = serve(all, m, depth, requests, trees);
            line += std::format("  {} {:6.1f} t/s, {:.2f} ids a round, {:.0f} % plain", trees ? "trees" : "chains",
                                double(s.ids) * 1000.0 / s.ms, double(s.ids) / double(s.rounds) / requests,
                                100.0 * double(s.plain) / double(s.rounds));
          }
          std::println("{} {:2}k, {} at once:{}", m.mode, depth / 1024, requests, line);
        }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--replay") return replay({argv + 2, argv + argc});
  test_odds();
  test_tree();
  test_costs();
  test_plan();
  test_drafts_again();
  std::println("round_planner_test: OK (odds, 400 drafts' trees, greedy and sampled, step costs, 300 plans against every other)");
  return 0;
}
