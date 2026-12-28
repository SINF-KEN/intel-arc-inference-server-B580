#pragma once
// The odds that a drafter's candidates are the target's ids, for every drafter that proposes 16 a row, and the drafts and
// draft trees (runtime/draft_tree.h) they rank. What a round verifies of them is server/round_planner.h's. Pure host code,
// unit-tested by tests/server/round_planner_test.cc.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/pair_scores.h"
#include "runtime/draft_tree.h"
#include "server/spec_accept.h"

namespace server {

// How often a drafter's candidate is the target's id, given its row's scores: softmax(sharp x scores) states odds, a
// curve maps them to the measured ones (straight lines between its points, from {0, 0} to {1, 1}), and observe() moves
// the curve by what the target keeps while the server runs. The odds also hold that the id may be none of the 16.
// The start is measured by tools/oracle/drafter_replay.py's `fit`; the default is Muse Glimmer 1.5's DFlash 2 (66,000
// rows of 40 answers, greedy and sampled), and it states Qwen3.8's DFlash 2 and DSpine odds within a few per cent too: a
// new drafter starts with it.
class DraftOdds {
 public:
  static constexpr uint32_t kPoints = 12;
  using Points = std::array<std::pair<double, double>, kPoints>;   // {stated, measured}, both rising
  static constexpr Points kStart{{{0.014, 0.009},
                                  {0.032, 0.0205},
                                  {0.071, 0.0525},
                                  {0.142, 0.103},
                                  {0.265, 0.197},
                                  {0.418, 0.32},
                                  {0.6, 0.508},
                                  {0.777, 0.685},
                                  {0.906, 0.834},
                                  {0.976, 0.944},
                                  {0.9985, 0.996},
                                  {1.0, 0.9999}}};
  static constexpr double kStartWeight = 200;   // a point's start is worth this many observed candidates
  static constexpr double kDecay = 0.998;       // of what a point has observed, a candidate it observes

  explicit DraftOdds(double sharpness = 0.7, const Points& start = kStart) : sharp(sharpness), start_(start), at_(start) {}

  double sharp;
  double measured(double stated) const {
    const auto [i, f] = place(stated, [&](uint32_t k) { return at_[k].first; });
    const double lo = i ? at_[i - 1].second : 0.0;
    return lo + f * (at_[i].second - lo);
  }
  // A candidate of measured odds `p` whose sender was the target's id: whether it was the target's next.
  void observe(double p, bool hit) {
    const auto [i, f] = place(p, [&](uint32_t k) { return at_[k].second; });
    if (i > 0) learn(i - 1, 1.0 - f, hit);
    learn(i, f, hit);
    double last = 0.0;   // the curve keeps rising: a likelier candidate stays the likelier
    for (uint32_t k = 0; k < kPoints; ++k) {
      const double y = (start_[k].second * kStartWeight + hits_[k]) / (kStartWeight + seen_[k]);
      last = at_[k].second = std::max(y, last + 1e-9);
    }
  }

 private:
  // the point at or after x and how far x is from the one before it
  template <class X>
  static std::pair<uint32_t, double> place(double x, X&& at) {
    double lo = 0.0;
    for (uint32_t k = 0; k < kPoints; ++k) {
      const double hi = at(k);
      if (x <= hi || k + 1 == kPoints) return {k, std::clamp((x - lo) / (hi - lo), 0.0, 1.0)};
      lo = hi;
    }
    return {kPoints - 1, 1.0};
  }
  void learn(uint32_t k, double weight, bool hit) {
    hits_[k] = hits_[k] * kDecay + (hit ? weight : 0.0);
    seen_[k] = seen_[k] * kDecay + weight;
  }
  Points start_, at_;
  std::array<double, kPoints> hits_{}, seen_{};
};

// A row's 16 scores as log odds. A sampled request's row (T > 0) is read as the walk reads it and as the target draws
// there: S / T plus the noise of its position and each id (Noise, spec_accept.h).
struct RowOdds {
  const DraftOdds& odds;
  const runtime::dflash::DFlashDraftOut& o;
  float T = 0.0f;
  Noise n{};   // the anchor's row

  void operator()(uint32_t j, const float* s, double* out) const {
    double x[16], top = -INFINITY, sum = 0.0;
    for (uint32_t c = 0; c < 16; ++c) {
      x[c] = s[c];
      if (T > 0.0f) {
        const float u = noise_uniform(n.key, n.pos + j + kNoiseSalt, o.cand_row(j)[c]);
        x[c] = x[c] / T - std::log(-std::log1p(-double(u)));
      }
      x[c] = std::isnan(x[c]) ? -INFINITY : x[c] * odds.sharp;
      top = std::max(top, x[c]);
    }
    for (double& v : x) sum += v = std::exp(v - top);
    for (uint32_t c = 0; c < 16; ++c) out[c] = std::log(odds.measured(x[c] / sum));
  }
};

// The odds that the first j + 1 drafts of the walk's chain are all kept, j < k.
inline std::vector<double> chain_odds(const RowOdds& row, uint32_t k) {
  std::vector<double> kept;
  double lp[16], sum = 0.0;
  for (uint32_t j = 0; j < k; ++j) {
    row(j, row.o.scores_row(j), lp);
    kept.push_back(std::exp(sum += lp[row.o.chosen_at(j)]));
  }
  return kept;
}

// A drafter's nodes, best first: scores(j, s, sender, out) are draft row j's 16 scores after row j - 1's candidate s, the
// id `sender` (row 0: the anchor).
template <class Scores>
runtime::TreeOrder odds_tree(const RowOdds& row, uint32_t nodes, uint32_t depth, Scores&& scores) {
  return runtime::tree_order(row.o, nodes, depth, [&](uint32_t j, uint32_t s, uint32_t sender, double* out) {
    float x[16];
    scores(j, s, sender, x);
    row(j, x, out);
  });
}

}  // namespace server
