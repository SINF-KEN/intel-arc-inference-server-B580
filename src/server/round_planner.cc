#include "server/round_planner.h"

#include <bit>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace server {

namespace {
uint32_t column(uint32_t rows) {   // of the narrowest of 1, 2, 4, .. 64 rows that holds them
  const uint32_t i = std::bit_width(std::max(rows, 1u) - 1u);
  if (i >= StepFigures::kColumns) throw std::invalid_argument("StepFigures: a list of at most 64 rows");
  return i;
}
uint32_t list_index(uint32_t rows) {   // 1 to 8, 16, 32, 64 rows: 0 to 10
  return rows <= 8 ? std::max(rows, 1u) - 1 : column(rows) + 4;
}
constexpr std::array<uint32_t, 11> kListRows{1, 2, 3, 4, 5, 6, 7, 8, 16, 32, 64};
}  // namespace

double StepFigures::ms(Step s, uint32_t rows, uint32_t depth) const {
  const uint32_t c = column(rows);
  const auto read = [&](const At& a) {
    if (s == Step::Draft) return a.draft;
    const auto& t = s == Step::SharedDraft ? a.shared : a.verify;
    const auto at = [&](uint32_t i) {
      double v = t[i];
      for (uint32_t k = i; v == 0 && k-- > 0;) v = t[k] * double(1u << (i - k));
      return v;
    };
    double v = at(c);
    if (rows < 8 && rows < (1u << c)) v = std::lerp(at(c - 1), v, double(rows) / (1u << (c - 1)) - 1.0);
    return v + (s == Step::Tree ? tree : 0.0);
  };
  if (at.size() == 1 || depth <= at.front().depth) return read(at.front());
  size_t hi = 1;
  while (hi + 1 < at.size() && depth > at[hi].depth) ++hi;
  const At &a = at[hi - 1], &b = at[hi];
  const double f = (double(depth) - a.depth) / (double(b.depth) - a.depth);
  return read(a) + f * (read(b) - read(a));
}

double StepCosts::Cell::figure() const {
  const uint32_t m = std::min(n, kKeep);
  std::array<float, kKeep> r = ratio;
  std::sort(r.begin(), r.begin() + m);
  return r[(m - 1) / 3];
}

uint32_t StepCosts::group(uint32_t requests) { return std::min<uint32_t>(std::bit_width(std::max(requests, 1u) - 1u), kGroups - 1); }

uint32_t StepCosts::depth_of(uint32_t depth) {   // 4,096 x 2^i, the nearest
  return depth <= 4096 ? 0 : std::min<uint32_t>(uint32_t(std::lround(std::log2(depth / 4096.0))), kDepths - 1);
}

const StepCosts::Cell& StepCosts::cell(Step s, uint32_t rows, uint32_t g, uint32_t d) const {
  return cells_[((size_t(s) * kLists + list_index(rows)) * kGroups + g) * kDepths + d];
}

double StepCosts::ms(Step s, uint32_t rows, uint32_t requests, uint32_t depth) const {
  const double shipped = f_.ms(s, rows, depth);
  if (!learns_) return shipped;
  const uint32_t g = group(requests), d = depth_of(depth);
  if (const Cell& c = cell(s, rows, g, d); c.n >= kEnough) return shipped * c.figure();
  // the nearest timed cell: the same list at another depth or with other requests, then other lists of the same step
  const Cell* best = nullptr;
  int far = std::numeric_limits<int>::max();
  const int here = int(list_index(rows));
  for (uint32_t l = 0; l < kLists; ++l)
    for (uint32_t h = 0; h < kGroups; ++h)
      for (uint32_t e = 0; e < kDepths; ++e) {
        const Cell& c = cell(s, kListRows[l], h, e);
        if (c.n < kEnough) continue;
        const int away = 100 * std::abs(int(l) - here) + 10 * std::abs(int(h) - int(g)) + std::abs(int(e) - int(d));
        if (away < far) {
          far = away;
          best = &c;
        }
      }
  return best ? shipped * best->figure() : shipped;
}

bool StepCosts::unknown(Step s, uint32_t rows, uint32_t requests, uint32_t depth) const {
  return learns_ && cell(s, rows, group(requests), depth_of(depth)).n < kEnough;
}

void StepCosts::timed(Step s, uint32_t rows, uint32_t requests, uint32_t depth, double ms) {
  if (!learns_ || !(ms > 0)) return;
  Cell& c = const_cast<Cell&>(cell(s, rows, group(requests), depth_of(depth)));
  c.ratio[c.n++ % kKeep] = float(ms / f_.ms(s, rows, depth));
}

std::vector<bool> RoundPlanner::due(std::span<const Drafts> drafts, uint32_t budget, bool retry) const {
  const uint32_t requests = uint32_t(drafts.size());
  std::vector<bool> in(requests, false);
  if (!learns) return in;
  std::vector<uint32_t> order;   // the requests that drafted, the longest without a verified draft first
  for (uint32_t i = 0; i < requests; ++i)
    if (!drafts[i].chain.empty()) order.push_back(i);
  const auto waited = [&](uint32_t i) { return waited_.at(drafts[i].slot); };
  std::ranges::stable_sort(order, [&](uint32_t a, uint32_t b) {
    return waited(a) != waited(b) ? waited(a) > waited(b) : drafts[a].chain[0] > drafts[b].chain[0];
  });
  if (order.empty()) return in;
  if (!retry && waited(order[0]) < kProbe) return in;
  uint32_t rows = requests, list = 0;
  for (uint32_t i : order) {
    const uint32_t next = rows < budget ? list_(rows + 1, false) : 0;
    const bool joins = rows == requests || waited(i) >= kProbe / 2 || (next == list && waited(i) > 0);   // a free row
    if (next == 0 || !joins) break;
    in[i] = true;
    list = next;
    ++rows;
  }
  return in;
}

RoundPlanner::Plan RoundPlanner::plan(std::span<const Drafts> drafts, uint32_t budget, uint32_t depth, double spent) {
  const uint32_t requests = uint32_t(drafts.size());
  const double speed = outcome_.at(requests).speed();
  // a server without a speed of its own yet takes the most ids a ms
  const auto worth = [&](double ids, double ms) { return speed > 0.0 ? ids - kTimeWeight * speed * ms : ids / ms; };
  // a round drafted although plain steps write more is the odds' retry: it verifies a draft, or nothing would be learned
  const bool retry = learns && speed > 0.0 && speed < plain_speed(requests, depth);
  const std::vector<bool> first = due(drafts, budget, retry);
  Plan best;
  double most_worth = -std::numeric_limits<double>::infinity();
  std::vector<Plan> untried;   // on lists this server has hardly timed
  for (const bool trees : {false, true}) {
    if (trees && std::ranges::none_of(drafts, [](const Drafts& d) { return !d.tree.empty(); })) break;
    std::vector<uint32_t> n(requests, 0);
    double ids = requests;
    uint32_t rows = requests;
    bool all = true;   // of `first`
    for (uint32_t i = 0; i < requests; ++i) {
      if (!first[i]) continue;
      const std::vector<double>& k = trees ? drafts[i].tree : drafts[i].chain;
      if (k.empty()) {
        all = false;
        break;
      }
      n[i] = 1;
      ids += k[0];
      ++rows;
    }
    if (!all) continue;
    while (rows <= budget) {
      if (const uint32_t list = list_(rows, trees); list != 0) {
        const Step s = trees ? Step::Tree : Step::Chain;
        const double ms = spent + costs.ms(s, list, requests, depth) + costs.rest();
        const bool idle = retry && rows == requests;   // no draft fits
        if (const double w = idle ? std::numeric_limits<double>::lowest() : worth(ids, ms); w > most_worth) {
          most_worth = w;
          best = {trees, n, list, ids, ms};
        }
        if (!idle && (rows == list || rows == budget) && costs.unknown(s, list, requests, depth))
          untried.push_back({trees, n, list, ids, ms});
      } else if (rows > 32) {
        break;
      }
      // one row more: the likeliest draft not yet in
      uint32_t pick = requests;
      double most = 0.0;
      for (uint32_t i = 0; i < requests; ++i) {
        const std::vector<double>& k = trees ? drafts[i].tree : drafts[i].chain;
        if (n[i] < k.size() && k[n[i]] > most) {
          most = k[n[i]];
          pick = i;
        }
      }
      if (pick == requests) break;
      ++n[pick];
      ++rows;
      ids += most;
    }
  }
  if (best.n.empty()) throw std::logic_error("RoundPlanner: no list takes a row a request");
  // A list whose cost is the shipped figure is tried where that puts it near the best: a few rounds show what it takes,
  // and a figure that is too high would otherwise keep it out for good.
  for (Plan& p : untried)
    if (worth(p.ids, 0.9 * p.ms) >= most_worth) {
      best = std::move(p);
      break;
    }
  for (uint32_t i = 0; i < requests; ++i)
    if (uint32_t& w = waited_.at(drafts[i].slot); !drafts[i].chain.empty()) {
      w = best.n[i] > 0 ? 0 : w + 1;
      retried_[drafts[i].slot] = first[i];
    }
  return best;
}

void RoundPlanner::checked(uint32_t slot, bool kept) {
  if (retried_.at(slot) && kept) waited_[slot] = kProbe;
  retried_[slot] = false;
}

double RoundPlanner::plain_speed(uint32_t requests, uint32_t depth) const {
  return requests / (costs.ms(Step::Chain, list_(requests, false), requests, depth) + costs.rest());
}

bool RoundPlanner::drafts(uint32_t requests, uint32_t depth) {
  Outcome& o = outcome_.at(requests);
  if (!learns || o.speed() == 0.0) return true;
  if (o.speed() >= plain_speed(requests, depth)) return true;
  return ++o.plain % kProbe == 0;
}

void RoundPlanner::wrote(uint32_t requests, uint32_t depth, uint32_t ids, double ms) {
  if (!learns) return;
  Outcome& o = outcome_.at(requests);
  constexpr double kFade = 0.98;
  const double plain = plain_speed(requests, depth);
  if (o.speed() > 0.0 && o.speed() < plain && ids / (ms + costs.rest()) >= plain) o = {0.0, 0.0, kEnough, o.plain};
  o.ids = o.ids * kFade + ids;
  o.ms = o.ms * kFade + ms + costs.rest();
  ++o.rounds;
}

}  // namespace server
