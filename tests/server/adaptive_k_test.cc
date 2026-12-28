// the --mtp auto policy (server::AdaptiveK) on synthetic acceptance sequences,
// host only: the cost model, the cost table's parser, K up on high acceptance, down to
// 0 / 1 on low, the K = 0 probe, hysteresis against flapping, determinism.
#include <algorithm>
#include <cstdio>
#include <limits>
#include <print>
#include <ranges>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "runtime/inkling2/inkling2_window.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "server/adaptive_k.h"
#include "server/step_k.h"

namespace {

using server::AdaptiveK;
using server::AdaptiveKOptions;
using server::DraftCalib;
using server::LiveCost;
using server::MtpCost;
using server::RowCost;
using server::StepK;
using server::StepKOptions;

// Drives a policy for `n` iterations; `accept(k)` says how many of k drafts were kept.
// Records the K run, the policy's K after each observation, and ids / cost in the model.
struct Trace {
  std::vector<uint32_t> ks, policy;
  double ids = 0, cost = 0;
  double efficiency() const { return ids / cost; }
};
template <class Accept>
Trace drive_trace(AdaptiveK& p, size_t n, Accept accept, const MtpCost& cost = MtpCost{}) {
  Trace t;
  for (size_t i = 0; i < n; ++i) {
    const uint32_t k = p.next();
    CHECK(k <= p.max_k());
    const uint32_t j = accept(k);
    t.ks.push_back(k);
    t.ids += j + 1;
    t.cost += cost.cost(k);
    p.observe(k, j);
    t.policy.push_back(p.current());
  }
  return t;
}
template <class Accept>
std::vector<uint32_t> drive(AdaptiveK& p, size_t n, Accept accept) {
  return drive_trace(p, n, accept).ks;
}

// Per-draft Bernoulli(alpha), drafts tried in order until the first rejection.
struct Geometric {
  std::mt19937_64 rng;
  double alpha;
  Geometric(uint64_t seed, double a) : rng(seed), alpha(a) {}
  uint32_t operator()(uint32_t k) {
    std::uniform_real_distribution<double> u(0.0, 1.0);
    uint32_t j = 0;
    while (j < k && u(rng) < alpha) ++j;
    return j;
  }
};

size_t switches(const std::vector<uint32_t>& ks, size_t from) {
  size_t n = 0;
  for (size_t i = from + 1; i < ks.size(); ++i) n += ks[i] != ks[i - 1];
  return n;
}

void test_model() {
  CHECK_NEAR(AdaptiveK::expected_ids(0.5, 1), 1.5, 1e-12);
  CHECK_NEAR(AdaptiveK::expected_ids(0.5, 3), 1.875, 1e-12);
  CHECK_NEAR(AdaptiveK::expected_ids(1.0, 3), 4.0, 1e-12);
  CHECK_NEAR(AdaptiveK::expected_ids(0.0, 3), 1.0, 1e-12);
  AdaptiveKOptions o;
  o.cost = MtpCost::bf16_head();
  const AdaptiveK bf(o);
  CHECK_NEAR(bf.rate(0.8, 0), 1.0, 1e-12);
  CHECK_NEAR(bf.rate(0.8, 1), 1.8 / (1.04 + 0.19), 1e-12);
  CHECK_NEAR(bf.rate(0.97, 3), AdaptiveK::expected_ids(0.97, 3) / (1.13 + 0.55), 1e-12);
  // The boundaries on the bf16 verify rows (flat: 1.04 / 1.09 / 1.13): 0 | 0.231 | 1 | 0.536 | 2 | 0.689 | 3.
  CHECK_EQ(bf.best(0.20), 0U);
  CHECK_EQ(bf.best(0.24), 1U);
  CHECK_EQ(bf.best(0.44), 1U);   // prose
  CHECK_EQ(bf.best(0.53), 1U);
  CHECK_EQ(bf.best(0.55), 2U);
  CHECK_EQ(bf.best(0.68), 2U);
  CHECK_EQ(bf.best(0.70), 3U);
  CHECK_EQ(bf.best(0.97), 3U);   // tool-call output
  o.cost = MtpCost::int8_head();
  // int8 rows (1.04 / 1.07 / 1.10): 0 | 0.170 | 1 | 0.445 | 2 | 0.607 | 3
  const AdaptiveK i8(o);
  CHECK_EQ(i8.best(0.16), 0U);
  CHECK_EQ(i8.best(0.18), 1U);
  CHECK_EQ(i8.best(0.43), 1U);
  CHECK_EQ(i8.best(0.46), 2U);
  CHECK_EQ(i8.best(0.60), 2U);
  CHECK_EQ(i8.best(0.62), 3U);
  CHECK_EQ(i8.best(0.97), 3U);
  std::print("model: E(K), rates and the K boundaries per table\n");
}

void test_dflash_measured_cost() {
  const MtpCost c = MtpCost::dflash(true, true);
  const double verify[] = {1.000091, 1.048509, 1.102680, 1.123232, 1.170806, 1.199997, 1.228823, 1.246703};
  CHECK(c.verify.size() == 8 && c.draft.size() == 7);
  for (size_t i = 0; i < 8; ++i) CHECK_NEAR(c.verify[i], verify[i], 1e-12);
  for (double d : c.draft) CHECK_NEAR(d, 0.298136, 1e-12);
  const auto candidate = MtpCost::dflash(true, 1u, true);
  const double verify_candidate[] = {1.000, 0.997, 1.010, 1.021, 1.036, 1.048, 1.067, 1.080};
  for (size_t i = 0; i < 8; ++i) CHECK_NEAR(candidate.verify[i], verify_candidate[i], 1e-12);
  for (double d : candidate.draft) CHECK_NEAR(d, 0.217462, 1e-12);
  AdaptiveKOptions o;
  o.cost = c;
  o.max_k = 7;
  const AdaptiveK p(o);
  CHECK(p.best(0.5) == 3);
  CHECK(p.best(0.8) == 7);
  CHECK(p.best(0.95) == 7);
  std::print("DFlash measured costs: K 3 / 7 / 7 at alpha 0.5 / 0.8 / 0.95\n");
}

void test_flash_next_cost() {
  AdaptiveKOptions o;
  o.cost = MtpCost::flash_next();
  const AdaptiveK p(o);
  CHECK_EQ(p.max_k(), 3U);
  CHECK_EQ(p.best(0.66), 0U);   // a short story's acceptance: plain steps
  CHECK_EQ(p.best(0.88), 3U);   // code
  CHECK_EQ(p.best(0.97), 3U);   // tool calls
  std::print("Flash-Next costs: K 0 / 3 / 3 at alpha 0.66 / 0.88 / 0.97\n");
  o.cost = MtpCost::tp_flash_next();   // tp: cheaper verify rows - MTP pays from lower acceptance
  const AdaptiveK t(o);
  std::print("Flash-Next tp costs: K {} / {} / {} at alpha 0.5 / 0.66 / 0.88\n", t.best(0.5), t.best(0.66), t.best(0.88));
  CHECK(t.best(0.66) >= p.best(0.66));
  CHECK_EQ(t.best(0.88), 3U);
}

// Inkling's served policy (b70-serve's options) at its cost table - an untimed request's rejected
// probes spread out toward the cap at low acceptance, and high acceptance still takes K up.
void test_inkling_policy() {
  AdaptiveKOptions o;
  o.cost = MtpCost::inkling_dspark();
  o.max_k = 7;
  o.probe_max = 128;
  o.probe_backoff = true;
  AdaptiveK low(o);
  Geometric g(11, 0.16);
  size_t probes = 0;
  for (int i = 0; i < 256; ++i) {
    const uint32_t k = low.next();
    low.observe(k, g(k));
    probes += i >= 2 && k > 0;
  }
  CHECK_EQ(low.current(), 0U);
  CHECK(probes <= 14);   // a rejected probe doubles the gap (4 .. 128), a kept one resets it; 50 without the backoff
  AdaptiveK high(o);
  Geometric h(13, 0.9);
  for (int i = 0; i < 128; ++i) {
    const uint32_t k = high.next();
    high.observe(k, h(k));
  }
  CHECK(high.current() >= 3U);   // at 0.9 the table's best is K 7 (2.51 ids a plain step)
  std::print("Inkling: acceptance 0.16 plain with {} probes in 254 iterations; at 0.9 K {}\n", probes, high.current());
}

// b70-serve's Inkling table and b70-decode's draft window read the same costs (written in both places).
void test_inkling_tables_equal() {
  // DSpark's and the DFlash 2 drafter's
  for (const auto& [c, w] : {std::pair{MtpCost::inkling_dspark(), runtime::inkling2::kOneCardCost},
                             std::pair{MtpCost::inkling_dflash2(), runtime::inkling2::kOneCardDflashCost},
                             std::pair{MtpCost::inkling_dflash2_tp(), runtime::inkling2::kTpDflashCost}}) {
    CHECK_EQ(c.verify.size(), w.verify.size());
    for (size_t i = 0; i < w.verify.size(); ++i) CHECK_EQ(c.verify[i], w.verify[i]);
    CHECK_EQ(c.draft.size(), size_t(runtime::inkling2::DraftWindow::kMaxDrafts));
    for (const double d : c.draft) CHECK_EQ(d, w.draft);
  }
}

// Costs by depth: the draft window's table interpolated between its depths (the ends held), and AdaptiveK's K from the
// table at the iteration's position - drafting where drafts are cheap, plain where the drafter's pass costs 5 steps.
void test_depth_costs() {
  namespace ink = runtime::inkling2;
  const auto& t = ink::kOneCardCosts;
  CHECK_EQ(ink::cost_at(t, 0).draft, t.front().cost.draft);
  CHECK_EQ(ink::cost_at(t, 1u << 30).draft, t.back().cost.draft);
  const uint32_t mid = (t[0].depth + t[1].depth) / 2;
  CHECK_NEAR(ink::cost_at(t, mid).draft, (t[0].cost.draft + t[1].cost.draft) / 2, 1e-12);
  CHECK_NEAR(ink::cost_at(t, mid).verify[7], (t[0].cost.verify[7] + t[1].cost.verify[7]) / 2, 1e-12);

  AdaptiveKOptions o;
  o.max_k = 3;
  o.warmup = 0;
  o.probe_every = 0;
  MtpCost cheap, dear;
  cheap.verify = dear.verify = {1.0, 1.1, 1.2, 1.3};
  cheap.draft = {0.1, 0.1, 0.1};
  dear.draft = {5.0, 5.0, 5.0};
  o.cost = cheap;
  o.by_depth = {{1000, cheap}, {100000, dear}};
  AdaptiveK k(o);
  (void)k.next(200000);
  k.observe(3, 3);
  CHECK_EQ(k.current(), 0u);
  CHECK_EQ(k.next(500), 0u);
  k.observe(0, 0);
  CHECK(k.current() > 0);
}

void test_cost_table() {
  MtpCost c;
  c.verify = {1, 1.2, 1.5, 1.8};
  c.draft = {0.1, 0.2, 0.3};
  CHECK_NEAR(c.cost(0), 1.0, 1e-12);
  CHECK_NEAR(c.cost(2), 1.5 + 0.2, 1e-12);
  CHECK_EQ(c.max_k(), 3U);
  MtpCost d = MtpCost::bf16_head();
  d.draft = {0.12, 0.25};   // a shorter draft row bounds K
  CHECK_NEAR(d.verify[1], 1.04, 1e-12);
  CHECK_EQ(d.max_k(), 2U);
  AdaptiveKOptions o;
  o.cost = d;
  CHECK_EQ(AdaptiveK(o).max_k(), 2U);   // bounded by the table
  o.max_k = 1;
  CHECK_EQ(AdaptiveK(o).max_k(), 1U);
  bool threw = false;
  try {
    AdaptiveK p{AdaptiveKOptions{}};
    p.observe(2, 3);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  std::print("cost table: parse, partial override, max K bounded by the table\n");
}

void test_up_on_high_acceptance() {
  AdaptiveK p{AdaptiveKOptions{}};
  const auto ks = drive(p, 60, [](uint32_t k) { return k; });   // every draft kept
  for (uint32_t k : ks) CHECK_EQ(k, 3U);
  CHECK(p.alpha() > 0.99);
  // Tool-call-like output, alpha 0.97 per draft: K = 3 after the warm-up, every iteration.
  AdaptiveK q{AdaptiveKOptions{}};
  Geometric g(1, 0.97);
  const auto kq = drive(q, 300, g);
  size_t at3 = 0;
  for (uint32_t k : kq) at3 += k == 3;
  CHECK(at3 >= 295);
  std::print("high acceptance: K = 3 throughout (alpha 0.97: {:d}/300 at K = 3)\n", at3);
}

void test_down_on_low_acceptance() {
  AdaptiveK p{AdaptiveKOptions{}};
  const auto ks = drive(p, 120, [](uint32_t) { return 0U; });   // every first draft rejected
  CHECK_EQ(ks[0], 3U);
  CHECK_EQ(ks[1], 3U);   // the warm-up
  size_t first0 = ks.size();
  for (size_t i = 0; i < ks.size(); ++i) {
    if (ks[i] == 0) {
      first0 = i;
      break;
    }
  }
  CHECK(first0 <= 12);
  // At K = 0: one K = 1 probe after every 4 plain iterations, nothing deeper.
  for (size_t i = first0; i < ks.size(); ++i) CHECK(ks[i] <= 1);
  for (size_t i = first0; i + 4 < ks.size(); ++i) {
    if (ks[i] != 1) continue;
    CHECK(ks[i + 1] == 0 && ks[i + 2] == 0 && ks[i + 3] == 0 && ks[i + 4] == 0);
  }
  // Prose-like output, alpha 0.44 (K = 1 is the best from 0.231 to 0.536 on flat bf16 rows, K = 2 within
  // 5 % of it): never K = 3 once settled, and ids per cost within 5 % of the best fixed K's.
  AdaptiveKOptions o;
  for (uint64_t seed = 1; seed <= 5; ++seed) {
    AdaptiveK q{o};
    Geometric g(seed, 0.44);
    const Trace t = drive_trace(q, 400, g);
    for (size_t i = 20; i < t.ks.size(); ++i) CHECK(t.ks[i] <= 2);
    CHECK(t.efficiency() >= 0.95 * q.rate(0.44, 1));
  }
  std::print("low acceptance: K = 0 by iteration {:d} with a K = 1 probe every 5th; "
             "alpha 0.44: K in {{0, 1, 2}}, within 5 % of the best rate\n", first0);
}

void test_recovers() {
  AdaptiveK p{AdaptiveKOptions{}};
  drive(p, 40, [](uint32_t) { return 0U; });
  CHECK_EQ(p.current(), 0U);
  const auto ks = drive(p, 60, [](uint32_t k) { return k; });   // acceptance comes back
  size_t back = ks.size();
  for (size_t i = 0; i < ks.size(); ++i) {
    if (ks[i] == 3) {
      back = i;
      break;
    }
  }
  CHECK(back < 40);
  for (size_t i = back; i < ks.size(); ++i) CHECK_EQ(ks[i], 3U);
  std::print("recovery: from K = 0 back to K = 3 in {:d} iterations once drafts are kept\n", back);
}

void test_hysteresis() {
  // alpha at the K = 2 / 3 boundary (0.689 on bf16 rows; 0.83, K = 1 / 3, before): the default policy
  // must not flap.
  AdaptiveKOptions jumpy;
  jumpy.hysteresis = 0;
  jumpy.decay = 0.3;
  size_t calm_total = 0, jumpy_total = 0;
  for (uint64_t seed = 1; seed <= 5; ++seed) {
    AdaptiveK calm{AdaptiveKOptions{}}, flappy{jumpy};
    Geometric g1(seed, 0.689), g2(seed, 0.689);
    const Trace a = drive_trace(calm, 400, g1);
    const Trace b = drive_trace(flappy, 400, g2);
    calm_total += switches(a.policy, 2);
    jumpy_total += switches(b.policy, 2);
    CHECK(switches(a.policy, 2) <= 40);   // at most one switch per 10 iterations
    CHECK(a.efficiency() >= 0.97 * calm.rate(0.689, calm.best(0.689)));
  }
  std::print("hysteresis at alpha 0.689: {:d} switches in 5 x 400 iterations "
             "(no hysteresis, short window: {:d})\n", calm_total, jumpy_total);
  CHECK(calm_total * 3 <= jumpy_total);
}

void test_deterministic() {
  AdaptiveK a{AdaptiveKOptions{}}, b{AdaptiveKOptions{}};
  Geometric g1(9, 0.7), g2(9, 0.7);
  CHECK(drive(a, 500, g1) == drive(b, 500, g2));
  std::print("determinism: the same history gives the same K sequence\n");
}

void test_default_calib_unchanged() {
  // A default-constructed server::DraftCalib (the MTP StepK users') keeps the stated-probability
  // prior: the same rates step_k_test.cc's test_seed pins on the seeded one.
  DraftCalib c;
  CHECK_NEAR(c.rate(0, 0.6f), 0.6, 1e-6);
  c.observe(0, 0.6f, true);
  CHECK_NEAR(c.rate(0, 0.6f), 7.0 / 11.0, 1e-6);
}

}  // namespace

// the scheduler's deal over the row-step costs (server::deal_by_cost, server::RowCost).
void test_deal_by_cost() {
  const server::RowCost df{true}, mtp{false};
  const auto cost = [](const server::RowCost& c) { return [&c](const std::vector<uint32_t>& k) { return c.step(k); }; };
  const auto rows = [](const std::vector<uint32_t>& k) {
    uint32_t n = 0;
    for (uint32_t x : k) n += x + 1;
    return n;
  };
  // four requests at high acceptance, K 7 asked: the 32-row step, K 7 each
  CHECK((server::deal_by_cost({0.85, 0.85, 0.85, 0.85}, {7, 7, 7, 7}, 32, cost(df)) == std::vector<uint32_t>{7, 7, 7, 7}));
  // one at high acceptance keeps 7 while three at low get fewer - a 16-row step; every row low: plain rows
  {   // each split priced once: no drafts, then one draft more a time
    size_t calls = 0;
    const auto counted = [&](const std::vector<uint32_t>& k) {
      ++calls;
      return df.step(k);
    };
    (void)server::deal_by_cost({0.85, 0.85, 0.85, 0.85}, {7, 7, 7, 7}, 32, counted);
    CHECK_EQ(calls, size_t(1 + 4 * 7));
  }
  const std::vector<uint32_t> low = server::deal_by_cost({0.85, 0.2, 0.2, 0.2}, {7, 7, 7, 7}, 32, cost(df));
  CHECK(low[0] == 7 && low[1] < 7 && low[2] < 7 && low[3] < 7 && rows(low) <= 16);
  CHECK((server::deal_by_cost({0.3, 0.3, 0.3, 0.3}, {7, 7, 7, 7}, 32, cost(df)) == std::vector<uint32_t>{0, 0, 0, 0}));
  // three at K 7: 24 rows (the 32-row list) where their acceptance pays for it, else at most the 16-row list's
  CHECK((server::deal_by_cost({0.85, 0.85, 0.85}, {7, 7, 7}, 32, cost(df)) == std::vector<uint32_t>{7, 7, 7}));
  const std::vector<uint32_t> mid = server::deal_by_cost({0.6, 0.6, 0.6}, {7, 7, 7}, 32, cost(df));
  CHECK(rows(mid) <= 16 && rows(mid) > 8);
  // the 8-row budget: the drafts stay inside it
  CHECK(rows(server::deal_by_cost({0.85, 0.85, 0.85, 0.85}, {7, 7, 7, 7}, 8, cost(df))) <= 8);
  // MTP (a draft index a head step): four at 0.8 asking K 3 - the 16-row list, K 3 each
  CHECK((server::deal_by_cost({0.8, 0.8, 0.8, 0.8}, {3, 3, 3, 3}, 32, cost(mtp)) == std::vector<uint32_t>{3, 3, 3, 3}));
  // nothing asked: plain rows
  CHECK((server::deal_by_cost({0.9, 0.9}, {0, 0}, 32, cost(df)) == std::vector<uint32_t>{0, 0}));
  // Qwen4's 16-row lists beside the drafter (every split one price, runtime::qwen4exp::verify_row_widths): three
  // requests take one at 8 rows - the likeliest to keep its drafts, whatever their order - four 4 rows each
  const auto lists = [](const std::vector<uint32_t>& k) {
    return runtime::qwen4exp::verify_row_widths(k, true, true).empty() ? std::numeric_limits<double>::infinity() : 1.0;
  };
  CHECK((server::deal_by_cost({0.6, 0.85, 0.7}, {7, 7, 7}, 16, lists) == std::vector<uint32_t>{3, 7, 3}));
  CHECK((server::deal_by_cost({0.8, 0.8, 0.8, 0.8}, {7, 7, 7, 7}, 16, lists) == std::vector<uint32_t>{3, 3, 3, 3}));
  CHECK((server::deal_by_cost({0.9, 0.5, 0.5, 0.5}, {7, 7, 7, 7}, 16, lists) == std::vector<uint32_t>{3, 3, 3, 3}));
  CHECK((server::deal_by_cost({0.8, 0.8}, {7, 7}, 16, lists) == std::vector<uint32_t>{7, 7}));
  // two requests at 4 rows each in their 8-row list and one draft pass against the 16-row list and two passes, at their
  // measured ms (runtime::qwen4exp::rows_group_price, one card): low acceptance keeps the 8-row list, high pays for the
  // 16
  const auto priced = [](const std::vector<uint32_t>& k) {
    namespace rq = runtime::qwen4exp;
    return rq::rows_group_price(rq::kRowsPriceOneCard, k, true, true, rq::kDfRows);
  };
  CHECK((server::deal_by_cost({0.5, 0.5}, {7, 7}, 16, priced) == std::vector<uint32_t>{3, 3}));
  CHECK((server::deal_by_cost({0.95, 0.95}, {7, 7}, 16, priced) == std::vector<uint32_t>{7, 7}));
  // after the draft pass, each row's own odds (the running product of its drafts' calibrated selector probabilities):
  // two sure rows keep the 16-row list, two whose drafts fade past the third take the 8-row list
  using Odds = std::vector<std::vector<double>>;
  const std::vector<double> sure{0.99, 0.98, 0.97, 0.96, 0.95, 0.94, 0.93}, fading{0.9, 0.8, 0.7, 0.1, 0.05, 0.02, 0.01};
  CHECK((server::deal_by_cost(Odds{sure, sure}, {7, 7}, 16, priced) == std::vector<uint32_t>{7, 7}));
  CHECK((server::deal_by_cost(Odds{fading, fading}, {7, 7}, 16, priced) == std::vector<uint32_t>{3, 3}));
  // the drafts a row has before the deal stay, however unlikely, and count in the budget
  const std::vector<double> poor(7, 0.01);
  CHECK((server::deal_by_cost(Odds{poor, poor}, {1, 1}, 4, cost(df)) == std::vector<uint32_t>{0, 0}));
  CHECK((server::deal_by_cost(Odds{poor, poor}, {1, 1}, 4, cost(df), {1, 0}) == std::vector<uint32_t>{1, 0}));
  CHECK((server::deal_by_cost(Odds{sure, sure}, {7, 7}, 4, cost(df), {1, 1}) == std::vector<uint32_t>{1, 1}));
  // the drafts verified after the draft pass: the pass is paid whatever is verified
  CHECK(df.step({0, 3}, {7, 7}) == df.verify(5) + df.dflash32 && df.step({0, 0}, {7, 7}) == df.verify(2) + df.dflash32);
  CHECK(df.step({7, 7}, {7, 7}) == df.step({7, 7}));
  // a request past the second costs its own part; two rows have their own price where the table names it
  for (const bool tp : {false, true}) {
    const server::RowCost q38 = server::RowCost::qwen38_dflash(tp);
    CHECK_NEAR(q38.step({0, 0}), q38.v2, 1e-12);
    CHECK_NEAR(q38.step({3, 1, 0, 0}) - q38.step({3, 3}), 2 * q38.request, 1e-12);   // 8 rows each
    // Qwen3.8's rows with its drafter: two requests whose drafts are sure keep the 16-row list, two that fade past the
    // third the 8-row one
    const auto after = [&](const std::vector<uint32_t>& k) { return q38.step(k, {7, 7}); };
    CHECK((server::deal_by_cost(Odds{sure, sure}, {7, 7}, 16, after) == std::vector<uint32_t>{7, 7}));
    CHECK(rows(server::deal_by_cost(Odds{fading, fading}, {7, 7}, 16, after)) == 8);
  }
  std::printf("deal_by_cost: K 7 x 4 at 0.85 (32 rows), three low-acceptance rows cut to %u rows, three at 0.6 in %u rows OK\n",
              rows(low), rows(mid));
}

// Qwen4's steps of several requests beside the drafter (runtime::qwen4exp's row lists): the static depth by requests,
// the price of the lists that run - one card's 8- and 16-row lists, tp's second row group past 4 requests a list after
// the first's, or the 32-row list over both - and the deal over them, one card at 1..4 requests and tp at 1..8 (8 requests' slots, requests 0..N-1
// decoding). One request is its own round (its own verify and draft pass), as alone.
void test_qwen4_rows_price() {
  namespace rq = runtime::qwen4exp;
  const rq::RowsPrice& one = rq::kRowsPriceOneCard;
  const rq::RowsPrice& tp = rq::kRowsPriceTp;
  // Qwen3.8-Flash-Next's tp engine prices by its own table
  model::Qwen4ExpDesc named{};
  named.name = "qwen3.8-flash-next";
  CHECK(&rq::rows_price_tp(named) == &rq::kRowsPriceFlashNextTp);
  // its 32-row list priced at two .. eight requests (a step over both groups), rising with the requests
  const rq::RowsPrice& fn = rq::kRowsPriceFlashNextTp;
  rq::ExpertTier tier;
  CHECK_EQ(tier.host_fraction(), 0.0);
  tier.vram = {1, 1, 1, 1};
  CHECK_EQ(rq::rows_price_for_tier(fn, tier.host_fraction(), 512, 10).list32, fn.list32);
  tier.vram = {1, 0, 1, 0};
  CHECK_EQ(tier.host_fraction(), 0.5);
  const auto mixed = rq::rows_price_for_tier(rq::rows_price_tp(named), tier.host_fraction(), 512, 10);
  CHECK_EQ(mixed.own[0], 2 * fn.own[0]);
  CHECK(mixed.list32.back() > fn.list32.back());
  CHECK_EQ(mixed.pass32, fn.pass32);
  CHECK(fn.list32[0] > fn.list16[2] && std::ranges::is_sorted(fn.list32));
  CHECK_NEAR(rq::rows_list32_price(fn, {3, 3, 3, 3, 3}, 32), fn.list32[3] + fn.pass32, 1e-12);
  named.name = "qwen4-35b-a3b";
  CHECK(&rq::rows_price_tp(named) == &rq::kRowsPriceTp);
  // the tables that deal by themselves: the two-card ones
  CHECK(rq::kRowsPriceTp.deals_alone && rq::kRowsPriceFlashNextTp.deals_alone && !rq::kRowsPriceOneCard.deals_alone);
  constexpr uint32_t cap = rq::kDfRows;   // the drafter's 8-row passes
  constexpr double inf = std::numeric_limits<double>::infinity();
  // the static depth by a row group's requests, every list built: alone K 7 (its own 8-row lists), two 7 each, three
  // one at 7, four 3; without the 8-row lists K 3 throughout
  for (uint32_t n = 1; n <= 4; ++n) {
    CHECK_EQ(rq::group_max_k(n, true, true, true), n < 4 ? 7u : 3u);
    CHECK_EQ(rq::group_max_k(n, false, false, false), 3u);
  }
  // one card
  const auto price1 = [&](const std::vector<uint32_t>& k) { return rq::rows_group_price(one, k, true, true, cap); };
  for (uint32_t k = 0; k < rq::kDfRows; ++k) CHECK_NEAR(price1({k}), one.own[k] + (k ? one.pass : 0.0), 1e-12);
  CHECK(price1({rq::kDfRows}) == inf);
  // two: at 4 rows each the 8-row list and one pass; a draft past 3 the 16-row list (8 rows each) and two passes
  CHECK_NEAR(price1({3, 3}), one.list8 + one.pass, 1e-12);
  CHECK_NEAR(price1({0, 0}), one.list8, 1e-12);
  CHECK_NEAR(price1({7, 3}), one.list16[0] + 2 * one.pass, 1e-12);
  CHECK_NEAR(price1({7, 7}), one.list16[0] + 2 * one.pass, 1e-12);
  // three: the 16-row list, one at 8 rows; two past 3 no list; their blocks in 8-row passes
  CHECK_NEAR(price1({3, 3, 3}), one.list16[1] + 2 * one.pass, 1e-12);
  CHECK_NEAR(price1({7, 3, 3}), one.list84 + 2 * one.pass, 1e-12);
  CHECK_NEAR(price1({1, 1, 1}), one.list16[1] + one.pass, 1e-12);
  CHECK(price1({7, 7, 3}) == inf);
  // four: 4 rows each; a draft past 3 no list; K 1 each one pass, no drafts none
  CHECK_NEAR(price1({3, 3, 3, 3}), one.list16[2] + 2 * one.pass, 1e-12);
  CHECK_NEAR(price1({1, 1, 1, 1}), one.list16[2] + one.pass, 1e-12);
  CHECK_NEAR(price1({0, 0, 0, 0}), one.list16[2], 1e-12);
  CHECK(price1({7, 3, 3, 3}) == inf);
  // the int4 drafter's passes up to four blocks (32 rows): every run in one pass, priced by the 8-row blocks the runs'
  // blocks pack into - one the 8-row pass, two pass16, more pass32
  const auto pass32 = [&](const std::vector<uint32_t>& k) { return rq::rows_group_price(one, k, true, true, 32); };
  CHECK_NEAR(pass32({3, 3, 3, 3}), one.list16[2] + one.pass16, 1e-12);
  CHECK_NEAR(pass32({7, 3}), one.list16[0] + one.pass16, 1e-12);
  CHECK_NEAR(pass32({1, 1, 1}), one.list16[1] + one.pass, 1e-12);
  // (a group's 16 verify rows hold at most two 8-row blocks of drafts; tp's 32-row list over five requests three)
  CHECK_NEAR(rq::rows_list32_price(rq::kRowsPriceTp, {3, 3, 3, 3, 3}, 32),
             rq::kRowsPriceTp.list32[3] + rq::kRowsPriceTp.pass32 + rq::kRowsPriceTp.drafting, 1e-12);
  CHECK_NEAR(pass32({2, 4, 1}), one.list84 + one.pass16, 1e-12);   // 3 + 5 in one block, 2 in the next
  // a step that verifies fewer drafts than the pass made has paid the whole pass: on a group's list, a lone run's own,
  // the 32- and 64-row lists and the narrow ones beside them
  CHECK_NEAR(rq::rows_group_price(one, {3, 3, 3, 3}, true, true, 32, {3, 3, 3, 3}), pass32({3, 3, 3, 3}), 1e-12);
  CHECK_NEAR(rq::rows_group_price(one, {0, 3}, true, true, 32, {7, 7}), one.list8 + one.pass16, 1e-12);
  CHECK_NEAR(rq::rows_group_price(one, {0}, true, true, 32, {7}), one.own[0] + one.pass, 1e-12);
  {
    const rq::RowsPrice& two = rq::kRowsPriceTp;
    const std::vector<uint32_t> none(8, 0), k1(8, 1), k3(8, 3), deep3(16, 3), deep0(16, 0);
    CHECK_NEAR(rq::rows_list32_price(two, none, 32, 1, k3), two.list32x1[6] + two.pass32 + two.drafting, 1e-12);
    CHECK_NEAR(rq::rows_list32_price(two, k1, 32, 2, k3), two.list32x2[6] + two.pass32 + two.drafting, 1e-12);
    CHECK_NEAR(rq::rows_list64_price(two, deep0, 32, 1, deep3), two.list64x1[14] + 2 * two.pass32 + two.drafting, 1e-12);
    // eight requests' drafts, each kept at `alpha`, after a pass at K 3: unlikely ones stay unverified; a little
    // likelier they are worth their rows once the pass is paid, and are not where dropping them seems to save it
    const auto after = [&](double alpha, const std::vector<uint32_t>& made) {
      std::vector<std::vector<double>> kept(8);
      for (auto& k : kept)
        for (uint32_t j = 1; j <= 3; ++j) k.push_back(std::pow(alpha, j));
      return server::deal_by_cost(kept, k3, 32, [&](const std::vector<uint32_t>& k) {
        return rq::rows_list32_price(two, k, 32, rq::narrow_stride(k, true), made);
      });
    };
    CHECK(after(0.2, k3) == none && after(0.2, {}) == none);
    CHECK(after(0.4, k3) != none && after(0.4, {}) == none);
  }
  // the deal: two at 0.8 keep the 8-row list, at 0.85 pay for the 16; three give the 8 rows to the likeliest; four K 3
  CHECK((server::deal_by_cost({0.8, 0.8}, {7, 7}, 16, price1) == std::vector<uint32_t>{3, 3}));
  CHECK((server::deal_by_cost({0.85, 0.85}, {7, 7}, 16, price1) == std::vector<uint32_t>{7, 7}));
  CHECK((server::deal_by_cost({0.6, 0.85, 0.7}, {7, 7, 7}, 16, price1) == std::vector<uint32_t>{3, 7, 3}));
  CHECK((server::deal_by_cost({0.8, 0.8, 0.8, 0.8}, {7, 7, 7, 7}, 16, price1) == std::vector<uint32_t>{3, 3, 3, 3}));
  // tp: up to 4 requests one row group, past 4 two (slots 0..3, 4..7 of 8)
  CHECK_EQ(rq::rows_group1(4), 0u);
  CHECK_EQ(rq::rows_group1(5), 3u);
  const uint32_t g1 = rq::rows_group1(8);
  CHECK_EQ(g1, 4u);
  const auto groups = [&](const std::vector<uint32_t>& slots) {
    std::vector<uint32_t> g;
    for (uint32_t s : slots) g.push_back(s >= g1 ? 1 : 0);
    return g;
  };
  const auto first = [](uint32_t n) {
    std::vector<uint32_t> s(n);
    for (uint32_t i = 0; i < n; ++i) s[i] = i;
    return s;
  };
  // the deepest K each run takes: its group's count of requests
  const auto depth = [&](const std::vector<uint32_t>& slots) {
    const std::vector<uint32_t> g = groups(slots);
    std::vector<uint32_t> d;
    for (uint32_t x : g) d.push_back(rq::group_max_k(uint32_t(std::ranges::count(g, x)), true, true, true));
    return d;
  };
  const std::vector<std::vector<uint32_t>> deepest = {{7},
                                                      {7, 7},
                                                      {7, 7, 7},
                                                      {3, 3, 3, 3},
                                                      {3, 3, 3, 3, 7},
                                                      {3, 3, 3, 3, 7, 7},
                                                      {3, 3, 3, 3, 7, 7, 7},
                                                      {3, 3, 3, 3, 3, 3, 3, 3}};
  for (uint32_t n = 1; n <= 8; ++n) CHECK((depth(first(n)) == deepest[n - 1]));
  CHECK((depth({0, 1, 4, 5}) == std::vector<uint32_t>{7, 7, 7, 7}));   // four in two groups: two of each
  const auto price_tp = [&](const std::vector<uint32_t>& slots, const std::vector<uint32_t>& k) {
    return rq::rows_step_price(tp, groups(slots), k, {true, true}, {true, true}, cap);
  };
  const std::vector<uint32_t> k3(8, 3);
  // up to 4 requests one group's price; one request its own round
  for (uint32_t n = 1; n <= 4; ++n)
    CHECK_NEAR(price_tp(first(n), std::vector<uint32_t>(k3.begin(), k3.begin() + n)),
               rq::rows_group_price(tp, std::vector<uint32_t>(k3.begin(), k3.begin() + n), true, true, cap), 1e-12);
  CHECK_NEAR(price_tp({0}, {7}), tp.own[7] + tp.pass + tp.drafting, 1e-12);
  // past 4 the second group's list after the first's: 8 requests at K 3 twice 4's, 5 the fifth's own round, 6 two at
  // 8 rows each, 7 three with one at 8 (blocks of 4 / 8 / 4 rows: three passes)
  const double four = price_tp(first(4), {3, 3, 3, 3});
  CHECK_NEAR(price_tp(first(8), k3), 2 * four, 1e-12);
  CHECK_NEAR(price_tp(first(5), {3, 3, 3, 3, 7}), four + tp.own[7] + tp.pass + tp.drafting, 1e-12);
  CHECK_NEAR(price_tp(first(6), {3, 3, 3, 3, 7, 7}), four + tp.list16[0] + 2 * tp.pass + tp.drafting, 1e-12);
  CHECK_NEAR(price_tp(first(6), {3, 3, 3, 3, 3, 3}), four + tp.list8 + tp.pass + tp.drafting, 1e-12);
  CHECK_NEAR(price_tp(first(7), {3, 3, 3, 3, 3, 7, 3}), four + tp.list84 + 3 * tp.pass + tp.drafting, 1e-12);
  CHECK(price_tp(first(7), {3, 3, 3, 3, 7, 7, 3}) == inf);
  CHECK(price_tp(first(8), {7, 3, 3, 3, 3, 3, 3, 3}) == inf);
  // the deal over tp's groups: the second group's requests deeper where their acceptance pays for its list, the first's
  // at K 3; 8 requests K 3 each; four in two groups 7 each at high acceptance
  const auto deal_tp = [&](const std::vector<uint32_t>& slots, double a) {
    return server::deal_by_cost(std::vector<double>(slots.size(), a), std::vector<uint32_t>(slots.size(), 7), 32,
                                [&](const std::vector<uint32_t>& k) { return price_tp(slots, k); });
  };
  CHECK((deal_tp(first(5), 0.95) == std::vector<uint32_t>{3, 3, 3, 3, 7}));
  CHECK((deal_tp(first(6), 0.95) == std::vector<uint32_t>{3, 3, 3, 3, 7, 7}));
  CHECK((deal_tp(first(6), 0.8) == std::vector<uint32_t>{3, 3, 3, 3, 3, 3}));
  CHECK((deal_tp(first(8), 0.95) == k3));
  CHECK((deal_tp({0, 1, 4, 5}, 0.95) == std::vector<uint32_t>{7, 7, 7, 7}));
  // a step over both groups where the 32-row list is built: the list at its count stepping, K 3 each at most, the
  // drafter's passes after it; 8 requests K 3 each
  const auto price32 = [&](const std::vector<uint32_t>& k) { return rq::rows_list32_price(tp, k, cap); };
  for (uint32_t n = 2; n <= 8; ++n) {
    CHECK_NEAR(price32(std::vector<uint32_t>(n, 3)), tp.list32[n - 2] + (n + 1) / 2 * tp.pass + tp.drafting, 1e-12);   // 4-row blocks
    CHECK_NEAR(price32(std::vector<uint32_t>(n, 1)), tp.list32[n - 2] + (n + 3) / 4 * tp.pass + tp.drafting, 1e-12);   // 2-row blocks
    CHECK_NEAR(price32(std::vector<uint32_t>(n, 0)), tp.list32[n - 2], 1e-12);
    std::vector<uint32_t> deep(n, 3);
    deep[n - 1] = 4;
    CHECK(price32(deep) == inf);
  }
  CHECK(price32({3}) == inf);
  CHECK(price32(std::vector<uint32_t>(9, 3)) == inf);
  CHECK(price32(k3) < price_tp(first(8), k3));   // the 32-row list against the two groups' lists
  CHECK((server::deal_by_cost(std::vector<double>(8, 0.95), std::vector<uint32_t>(8, 3), 32, price32) == k3));
  std::print("Qwen4 row lists: depth by requests one card 1..4 and tp 1..8, the 8-, 16-row lists, tp's second group "
             "and its 32-row list priced, one request its own round OK\n");
}

// tp past 8 requests beside the drafter (runtime::qwen4exp::TpRowsRoute as Qwen4ExpTpEngine::build_rows lays the lists
// out at --max-num-seqs 16): a step of 2..4 requests, whichever of the 16, verifies on the one 16-row row card at the
// 8-request server's depth and price; 5..8 take the 32-row list, 9..16 the 64-row list; without the row card every
// step of several the 32- or 64-row list at K 3.
void test_tp_rows_route() {
  namespace rq = runtime::qwen4exp;
  constexpr uint32_t cap = 32;   // the int4 drafter's passes beside several requests
  const rq::TpRowsRoute eight{rq::rows_group1(8), rq::kTpRows, false, false, true, {true, true}, {true, true}};
  const rq::TpRowsRoute deep{rq::rows_group1(16), rq::kTpRows64, true, true, true, {true, true}, {true, true}};
  rq::TpRowsRoute wide_only = deep;   // the 64-row list's card alone
  wide_only.few = false;
  CHECK_EQ(deep.group_of(12), 1u);   // the drafter's session groups stay
  CHECK_EQ(deep.verify_of(12), 0u);
  for (const rq::RowsPrice* p : {&rq::kRowsPriceTp, &rq::kRowsPriceFlashNextTp}) {
    // the same step on the 8-request server: requests 0 .. n - 1 of its first group
    const auto same = [&](const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) {
      std::vector<uint32_t> low(slots.size());
      for (uint32_t i = 0; i < low.size(); ++i) low[i] = i;
      CHECK(!deep.spans(slots));
      for (uint32_t i = 0; i < slots.size(); ++i) CHECK_EQ(deep.run_max_k(slots, slots[i]), eight.run_max_k(low, low[i]));
      CHECK_NEAR(deep.price(*p, slots, ks, cap), eight.price(*p, low, ks, cap), 1e-12);
      return deep.price(*p, slots, ks, cap);
    };
    CHECK_NEAR(same({3, 12}, {7, 7}), p->list16[0] + rq::rows_passes_price(*p, {7, 7}, cap), 1e-12);
    CHECK_NEAR(same({3, 12}, {3, 3}), p->list8 + rq::rows_passes_price(*p, {3, 3}, cap), 1e-12);
    CHECK_NEAR(same({3, 9, 12}, {7, 3, 3}), p->list84 + rq::rows_passes_price(*p, {7, 3, 3}, cap), 1e-12);
    CHECK_NEAR(same({0, 5, 9, 15}, {3, 3, 3, 3}), p->list16[2] + rq::rows_passes_price(*p, {3, 3, 3, 3}, cap), 1e-12);
    CHECK(deep.price(*p, {3, 9, 12}, {7, 7, 3}, cap) == std::numeric_limits<double>::infinity());   // no list
    // five: the 32-row list (requests 0..7, or the lowest others idle beside them); nine: the 64-row list; K 3 each
    for (const std::vector<uint32_t>& slots :
         {std::vector<uint32_t>{0, 1, 2, 3, 4}, std::vector<uint32_t>{1, 4, 9, 12, 15}}) {
      CHECK(deep.spans(slots) && deep.all_width(slots) == rq::kTpRows &&
            deep.run_max_k(slots, slots[0]) == rq::kMaxDraft);
      CHECK_NEAR(deep.price(*p, slots, std::vector<uint32_t>(5, 3), cap),
                 rq::rows_list32_price(*p, std::vector<uint32_t>(5, 3), cap), 1e-12);
    }
    const std::vector<uint32_t> nine{0, 2, 4, 6, 8, 10, 12, 14, 15};
    CHECK(deep.spans(nine) && deep.all_width(nine) == rq::kTpRows64 && deep.run_max_k(nine, 15) == rq::kMaxDraft);
    CHECK_NEAR(deep.price(*p, nine, std::vector<uint32_t>(9, 3), cap),
               rq::rows_list64_price(*p, std::vector<uint32_t>(9, 3), cap), 1e-12);
  }
  // one request alone: its own verify (K 7 on its 8-row lists)
  CHECK(!deep.spans({12}) && deep.run_max_k({12}, 12) == 7u);
  // without the row card: two requests on the 32-row list at K 3
  CHECK(wide_only.spans({3, 12}) && wide_only.all_width({3, 12}) == rq::kTpRows && wide_only.run_max_k({3, 12}, 3) == 3u);
  std::print("tp at 16 requests: 2..4 on the 16-row row card at the 8-request server's depth and price, 5 on the "
             "32-row list, 9 on the 64-row list OK\n");
}

// The narrow lists beside the 32- and 64-row ones (runtime::qwen4exp::narrow_stride): a spanning step whose deepest K
// is 0 prices on the list at 1 row a request, K <= 1 at 2, any deeper the 4-row list - tp past 8 requests (the 64
// family where a request past slot 7 steps, else the 32), tp's 8-request server and one card (the 32 family). The deal
// over tp's table at 16 requests: K 0 at low acceptance, K 3 at high.
void test_narrow_rows_route() {
  namespace rq = runtime::qwen4exp;
  constexpr uint32_t cap = 32;
  rq::TpRowsRoute deep{rq::rows_group1(16), rq::kTpRows64, true, true, true, {true, true}, {true, true}};
  rq::TpRowsRoute eight{rq::rows_group1(8), rq::kTpRows, false, false, true, {true, true}, {true, true}};
  const auto first = [](uint32_t n) {
    std::vector<uint32_t> s(n);
    for (uint32_t i = 0; i < n; ++i) s[i] = i;
    return s;
  };
  const auto at = [](uint32_t n, uint32_t k, uint32_t deeper) {   // n requests at K k, the last at `deeper`
    std::vector<uint32_t> ks(n, k);
    ks.back() = deeper;
    return ks;
  };
  for (const rq::RowsPrice* p : {&rq::kRowsPriceTp, &rq::kRowsPriceFlashNextTp}) {
    for (bool narrow : {false, true}) {
      deep.narrow = eight.narrow = narrow;
      // sixteen requests: the 64 family
      const std::vector<uint32_t> s16 = first(16);
      CHECK(deep.narrow_deep(s16) && deep.spans(s16));
      CHECK_NEAR(deep.price(*p, s16, at(16, 0, 0), cap),
                 (narrow ? p->list64x1[14] : p->list64[14]) + rq::rows_passes_price(*p, at(16, 0, 0), cap), 1e-12);
      CHECK_NEAR(deep.price(*p, s16, at(16, 0, 1), cap),
                 (narrow ? p->list64x2[14] : p->list64[14]) + rq::rows_passes_price(*p, at(16, 0, 1), cap), 1e-12);
      CHECK_NEAR(deep.price(*p, s16, at(16, 1, 1), cap),
                 (narrow ? p->list64x2[14] : p->list64[14]) + rq::rows_passes_price(*p, at(16, 1, 1), cap), 1e-12);
      CHECK_NEAR(deep.price(*p, s16, at(16, 0, 3), cap),
                 p->list64[14] + rq::rows_passes_price(*p, at(16, 0, 3), cap), 1e-12);
      // six requests in slots 0..7: the 32 family, on the deep server and the 8-request one
      for (const rq::TpRowsRoute* r : {&deep, &eight}) {
        const std::vector<uint32_t> s6 = first(6);
        CHECK(!r->narrow_deep(s6) && r->spans(s6));
        CHECK_NEAR(r->price(*p, s6, at(6, 0, 0), cap), narrow ? p->list32x1[4] : p->list32[4], 1e-12);
        CHECK_NEAR(r->price(*p, s6, at(6, 1, 1), cap),
                   (narrow ? p->list32x2[4] : p->list32[4]) + rq::rows_passes_price(*p, at(6, 1, 1), cap), 1e-12);
        CHECK_NEAR(r->price(*p, s6, at(6, 0, 3), cap),
                   p->list32[4] + rq::rows_passes_price(*p, at(6, 0, 3), cap), 1e-12);
      }
      // a request past slot 7 among six: the 64 family's narrow list (over every request)
      CHECK(deep.narrow_deep({0, 1, 2, 3, 4, 12}));
    }
    // the stride the price and verify_rows take
    CHECK_EQ(deep.stride(at(16, 0, 0)), 1u);
    CHECK_EQ(deep.stride(at(16, 0, 1)), 2u);
    CHECK_EQ(deep.stride(at(16, 1, 2)), rq::kVerifyRows);
  }
  // the narrow lists' rows: 8 up to 8 requests at 1 row, 16 at 2 (or 16 at 1 past 8), 32 past 8 at 2
  CHECK_EQ(rq::narrow_width(8, 1), 8u);
  CHECK_EQ(rq::narrow_width(8, 2), 16u);
  CHECK_EQ(rq::narrow_width(16, 1), 16u);
  CHECK_EQ(rq::narrow_width(16, 2), 32u);
  CHECK_EQ(rq::narrow_width(5, 1), 8u);
  // one card (Qwen4ExpEngine::rows_price): eight requests on the 32 family
  const rq::RowsPrice& one = rq::kRowsPriceOneCard;
  const auto price1 = [&](const std::vector<uint32_t>& ks) {
    return rq::rows_list32_price(one, ks, cap, rq::narrow_stride(ks, true));
  };
  CHECK_NEAR(price1(at(8, 0, 0)), one.list32x1[6], 1e-12);
  CHECK_NEAR(price1(at(8, 0, 1)), one.list32x2[6] + rq::rows_passes_price(one, at(8, 0, 1), cap), 1e-12);
  CHECK_NEAR(price1(at(8, 0, 3)), one.list32[6] + rq::rows_passes_price(one, at(8, 0, 3), cap), 1e-12);
  CHECK_NEAR(rq::rows_list32_price(one, at(8, 0, 0), cap, rq::narrow_stride(at(8, 0, 0), false)), one.list32[6],
             1e-12);
  // the deal over tp's table at 16 requests on the deep server's narrow lists: every request at K 0 at acceptance 0.3,
  // K 3 at 0.9 - by the table's prices, whatever they hold
  deep.narrow = true;
  const std::vector<uint32_t> s16 = first(16);
  const auto deal = [&](double a) {
    return server::deal_by_cost(std::vector<double>(16, a), std::vector<uint32_t>(16, rq::kMaxDraft), 64,
                                [&](const std::vector<uint32_t>& k) { return deep.price(rq::kRowsPriceTp, s16, k, cap); });
  };
  CHECK((deal(0.3) == std::vector<uint32_t>(16, 0)));
  CHECK((deal(0.9) == std::vector<uint32_t>(16, rq::kMaxDraft)));
  std::print("narrow lists: 16 requests at K 0 / K <= 1 / K 3 on the 64 family's 1- / 2- / 4-row lists, six on the 32 "
             "family's, one card's eight; the deal at 16 K 0 at 0.3, K 3 at 0.9 OK\n");
}

// The round costs the server measures (LiveCost): the prior until a round is timed, a load-time seed in plain steps of
// its own plain step and scaling the deeper prior, rounds averaged in, a stall dropped, a depth reached only by drafted
// rounds priced over a plain step estimated from the prior's ratios; AdaptiveK reads it in place of its table.
void test_live_cost() {
  MtpCost shallow, deep;
  shallow.verify = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7};
  shallow.draft.assign(7, 0.2);
  deep.verify = {1.0, 1.2, 1.4, 1.6, 1.8, 2.0, 2.2, 2.4};
  deep.draft.assign(7, 0.1);
  LiveCost live({{4096, shallow}, {1u << 20, deep}});
  CHECK_NEAR(live.at(4096).verify[7], 1.7, 1e-12);
  CHECK_NEAR(live.at(1u << 20).draft[6], 0.1, 1e-12);
  live.seed(4096, {10, 11, 12, 13, 14, 15, 16, 18}, 3.0);   // 8 rows 1.8 plain steps, the draft 0.3
  CHECK_NEAR(live.at(4096).verify[7], 1.8, 1e-12);
  CHECK_NEAR(live.at(4096).draft[0], 0.3, 1e-12);
  CHECK_NEAR(live.at(1u << 20).verify[7], 2.4 * 1.8 / 1.7, 1e-12);   // the deep prior scaled by the seed's ratio
  CHECK_NEAR(live.at(1u << 20).draft[3], 0.1 * 0.3 / 0.2, 1e-12);
  for (int i = 0; i < 400; ++i) live.verify(4096, 8, 20.0);   // the seed averaged out over ~kWindow rounds
  live.verify(4096, 8, 1000.0);   // a stall
  CHECK_NEAR(live.at(4096).verify[7], 2.0, 1e-3);
  for (int i = 0; i < 8; ++i) {   // 1 Mi: only K 7 rounds, the plain step from the 8-row time over its prior ratio
    live.verify(1u << 20, 8, 48.0);
    live.draft(1u << 20, 7, 2.0);
  }
  const double plain = 48.0 / (2.4 * 1.8 / 1.7);
  CHECK_NEAR(live.at(1u << 20).verify[7], 2.4 * 1.8 / 1.7, 1e-9);
  CHECK_NEAR(live.at(1u << 20).draft[0], 2.0 / plain, 1e-9);   // an untimed K: the timed Ks' mean
  // An MTP-shaped prior (the head drafts K ids one after another): an untimed K keeps the prior's shape, scaled to
  // the timed K's - K 1 is not priced as K 3's draft.
  MtpCost head;
  head.verify = {1.0, 1.04, 1.07, 1.10};
  head.draft = {0.1, 0.2, 0.3};
  LiveCost lm({{4096, head.padded()}});
  lm.seed(4096, {10, 10, 10, 10, 10, 10, 10, 10}, 6.0);   // the K 3 draft measured at 0.6 plain steps
  CHECK_NEAR(lm.at(4096).draft[0], 0.2, 1e-12);
  CHECK_NEAR(lm.at(4096).draft[2], 0.6, 1e-12);
  AdaptiveKOptions o;
  o.max_k = 7;
  o.cost = shallow;
  o.warmup = 0;
  o.probe_every = 0;
  MtpCost dear = shallow;
  dear.draft.assign(7, 10.0);
  o.live = [&](uint32_t) { return dear; };
  AdaptiveK k(o);
  (void)k.next(4096);
  k.observe(7, 7);
  CHECK_EQ(k.current(), 0u);   // at ten plain steps a draft pass, plain whatever the table says
  // A width and a K's draft that noise priced too high stop being chosen, so no round refreshes them: after kStale
  // rounds without one they read as the seed's (the width) and the timed Ks' (the draft) again, and the next timed
  // round restarts their average from that at the seed's weight.
  LiveCost ls({{4096, head.padded()}});
  ls.seed(4096, {10, 10.4, 10.7, 11, 11, 11, 11, 11}, 3.0);   // K 3's draft 0.3, its 4-row verify 1.1
  for (int i = 0; i < 8; ++i) {   // noisy K 3 rounds: 4 rows at 2.0 plain steps, the 3 drafts at 0.9
    ls.verify(4096, 4, 20.0);
    ls.draft(4096, 3, 9.0);
  }
  CHECK(ls.at(4096).verify[3] > 1.4 && ls.at(4096).draft[2] > 0.5);
  for (uint32_t i = 0; i < LiveCost::kStale; ++i) {   // only K 1 rounds since: the drafts at the seed's 0.1
    ls.verify(4096, 2, 10.4);
    ls.draft(4096, 1, 1.0);
  }
  CHECK(ls.at(4096).verify[3] > 1.4);   // kStale rounds: still its average
  ls.verify(4096, 2, 10.4);
  ls.draft(4096, 1, 1.0);
  CHECK_NEAR(ls.at(4096).verify[3], 1.1, 1e-9);   // stale: the seed's ratio
  CHECK_NEAR(ls.at(4096).draft[2], 0.3, 1e-9);    // stale: K 1's timed draft in the prior's shape
  ls.verify(4096, 4, 11.5);
  ls.draft(4096, 3, 3.3);
  // restarted at 8 rounds of 11 / 3 ms plus the new one, over the plain step's seed (the unit does not age)
  CHECK_NEAR(ls.at(4096).verify[3], (8 * 11.0 + 11.5) / 9 / 10, 1e-9);
  CHECK_NEAR(ls.at(4096).draft[2], (8 * 3.0 + 3.3) / 9 / 10, 1e-9);
  std::print("live costs: seeded, averaged, a stall dropped, the deep plain step estimated, a stale width re-read; "
             "AdaptiveK reads them\n");
}

// The several-requests deal's table (LiveCost::row_cost): the 8/16/32-row verifies the prior until timed, a
// rounds averaged in, an untimed width on the prior; StepK reads the live table at its round's
// position in place of its own cost.
void test_live_cost_rows() {
  MtpCost shallow;
  shallow.verify = {1.0, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.7};
  shallow.draft.assign(7, 0.2);
  RowCost rp;   // the Qwen3.8 prior: v8 1.44 / v16 1.74 / v32 2.13, mtp_draft 0.13
  rp.dflash = false;
  rp.mtp_draft = 0.13;
  rp.v8 = 1.44;
  rp.v16 = 1.74;
  rp.v32 = 2.13;
  LiveCost live({{4096, shallow}}, rp);
  CHECK_NEAR(live.row_cost(4096).v8, 1.44, 1e-12);   // the prior at zero observations
  CHECK_NEAR(live.row_cost(4096).v32, 2.13, 1e-12);
  live.seed(4096, {10, 11, 12, 13, 14, 15, 16, 18}, 3.0);   // plain 10 ms, 8 rows 1.8, draft 0.3
  CHECK_NEAR(live.row_cost(4096).v8, 1.8, 1e-12);           // re-based to the measured 8-row
  CHECK_NEAR(live.row_cost(4096).v16, 1.74 * 1.8 / 1.44, 1e-12);   // the prior scaled by the v8 correction
  for (int i = 0; i < 400; ++i) live.verify(4096, 32, 40.0);   // averaged in: 4.0 plain steps
  CHECK_NEAR(live.row_cost(4096).v32, 4.0, 1e-3);
  CHECK_NEAR(live.row_cost(4096).mtp_draft, 0.3, 1e-9);   // the timed draft over the measured plain step
  // StepK reads the live table at begin()'s position in place of its cost table.
  server::DraftCalib calib;
  StepKOptions so;
  so.max_k = 3;
  MtpCost dear = shallow;
  dear.draft = {5.0, 5.0, 5.0};
  so.cost = dear;   // the table says drafting is dear: plain
  so.live = [&](uint32_t) { MtpCost cheap = shallow; cheap.draft = {0.01, 0.02, 0.03}; return cheap; };
  StepK sk(so, calib);
  CHECK_EQ(sk.begin(4096), 3u);   // the live table says draft all three whatever the table says
  std::print("live row costs: prior, wide seed, averaged, StepK reads the live table\n");
}

// A drafter's block of 16 (DSpine): its table covers K 1..15 (the 8-row lists' rows, then the one 16-row list's), a
// LiveCost takes it as a 16-row prior and hands it back whole; at high acceptance the policy drafts 15, at low it
// stays inside the 8-row lists. A K <= 7 table still pads to 8 rows, not 16.
void test_dspine_block16() {
  const MtpCost c = MtpCost::dspine();
  CHECK_EQ(c.verify.size(), size_t(16));
  CHECK_EQ(c.draft.size(), size_t(15));
  CHECK_EQ(c.max_k(), 15u);
  for (uint32_t m = 9; m <= 16; ++m) CHECK_EQ(c.verify[m - 1], MtpCost::kDSpineVerify16);
  for (uint32_t k = 1; k <= 15; ++k) CHECK_EQ(c.draft[k - 1], k <= 7 ? MtpCost::kDSpineDraft8 : MtpCost::kDSpineDraft);
  const MtpCost d = MtpCost::dflash(true, 2, true);
  CHECK_EQ(c.padded().verify.size(), size_t(16));
  CHECK_EQ(d.padded().verify.size(), size_t(8));
  CHECK_EQ(MtpCost::int8_head().padded().verify.size(), size_t(8));
  LiveCost live({{LiveCost::kFirstDepth, c.padded()}});
  const MtpCost back = live.at(4096);
  CHECK_EQ(back.verify.size(), size_t(16));
  CHECK_EQ(back.max_k(), 15u);
  CHECK_EQ(back.verify[15], MtpCost::kDSpineVerify16);
  bool threw = false;
  try {
    MtpCost odd = c;
    odd.verify.pop_back();
    LiveCost bad({{4096, odd}});
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  // every draft kept (2), every round's first in two rejected (0), or a prose request's: one or two kept a round,
  // alternately, the next rejected (acceptance 0.6) (1)
  const auto chosen = [&](int kept) {
    AdaptiveKOptions o;
    o.max_k = 15;
    o.live = [&](uint32_t pos) { return live.at(pos); };
    o.cost = c;
    AdaptiveK k(o);
    for (uint32_t i = 0; i < 64; ++i) {
      const uint32_t K = k.next(4096);
      k.observe(K, kept == 2 ? K : kept == 0 ? std::min(K, 1u) * (i % 2) : std::min(K, 1u + i % 2));
    }
    return k.current();
  };
  CHECK_EQ(chosen(2), 15u);
  CHECK(chosen(0) <= 7u);
  CHECK(chosen(1) <= 7u);   // the 8-row lists pay: K 7's 2.46 ids at 1.25 plain steps, K 15's 2.50 at 1.41
  std::print("a block of 16: K 1..15 priced (8-row lists, then the 16-row list), the live prior of 16 rows, the policy "
             "to 15 at high acceptance and inside the 8-row lists at low and at a prose request's 0.6\n");
}

void test_host_expert_cost_scaling() {
  const MtpCost base = MtpCost::qwen4_35b_dflash_one_card();
  // Zero host experts leaves the VRAM-resident table bit-for-bit unchanged.
  const MtpCost vram = base.with_host_experts(0.0, 256, 8);
  CHECK_EQ(vram.verify.size(), base.verify.size());
  for (size_t i = 0; i < base.verify.size(); ++i) CHECK_EQ(vram.verify[i], base.verify[i]);
  for (size_t i = 0; i < base.draft.size(); ++i) CHECK_EQ(vram.draft[i], base.draft[i]);

  // At 60% host experts (12 GB card), wider verify rows grow steeply while the VRAM-resident draft shrinks in ratio.
  const MtpCost host = base.with_host_experts(0.60, 256, 8);
  CHECK_EQ(host.verify[0], 1.0);
  CHECK(host.verify[3] > 2.4 && host.verify[3] < 3.2);
  CHECK(host.verify[7] > 4.2 && host.verify[7] < 5.4);
  CHECK(host.draft[0] < base.draft[0]);
  // Under moderate acceptance (alpha ~ 0.50), the host-expert table chooses a shallower K than the VRAM table.
  AdaptiveKOptions ov;
  ov.max_k = 7;
  ov.cost = base;
  AdaptiveKOptions oh = ov;
  oh.cost = host;
  AdaptiveK kv(ov), kh(oh);
  for (uint32_t i = 0; i < 40; ++i) {
    const uint32_t a = kv.next(4096);
    kv.observe(a, std::min(a, 1u));
    const uint32_t b = kh.next(4096);
    kh.observe(b, std::min(b, 1u));
  }
  CHECK(kh.current() < kv.current());

  // LiveCost preserves observed width ratios when verify[0] (plain step) has not been timed.
  LiveCost lc({{4096, base}});
  for (int i = 0; i < 8; ++i) {
    lc.verify(4096, 2, 25.0);
    lc.verify(4096, 8, 75.0);
  }
  const MtpCost live = lc.at(4096);
  const double ratio = live.verify[7] / live.verify[1];
  CHECK(ratio > 2.9 && ratio < 3.1);
  std::print("host expert cost scaling: VRAM unchanged, 60% host tier scales verify slope and trims K on low acceptance\n");
}

// Under a round planner K is the most a round may draft, past the end of the cost table too, whatever is kept; the
// acceptance is still learned.
void test_planned() {
  for (const bool backoff : {false, true})
    for (const uint32_t warmup : {0u, 8u}) {
      AdaptiveKOptions o;
      o.planned = true;
      o.max_k = 15;
      o.warmup = warmup;
      o.probe_backoff = backoff;
      CHECK(o.cost.max_k() < o.max_k);
      AdaptiveK p(o);
      const double start = p.alpha();
      for (uint32_t i = 0; i < 200; ++i) {
        CHECK_EQ(p.next(4096 + i), 15u);
        p.observe(i % 16, i % 5 == 0 ? std::min(i % 16, 2u) : 0);
      }
      CHECK(p.alpha() < start);
      CHECK_EQ(p.max_k(), 15u);
    }
  std::print("planned rounds: K stays 15 past a cost table that ends before it, 200 rounds of any acceptance\n");
}

int main() {
  test_planned();
  test_dspine_block16();
  test_deal_by_cost();
  test_qwen4_rows_price();
  test_tp_rows_route();
  test_narrow_rows_route();
  test_model();
  test_dflash_measured_cost();
  test_flash_next_cost();
  test_cost_table();
  test_depth_costs();
  test_inkling_policy();
  test_inkling_tables_equal();
  test_live_cost();
  test_live_cost_rows();
  test_up_on_high_acceptance();
  test_down_on_low_acceptance();
  test_recovers();
  test_hysteresis();
  test_deterministic();
  test_default_calib_unchanged();
  test_host_expert_cost_scaling();
  std::print("adaptive_k_test: all cases passed\n");
  return 0;
}
