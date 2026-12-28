#include "server/round_ways.h"

#include <algorithm>
#include <cmath>
#include <format>
#include <utility>

namespace server {

namespace {
constexpr double kFade = 1.0 - 1.0 / 64;   // the current ways' speed: over their last rounds
}  // namespace

// a pair's parts, the current way's block first or the other's; a gap is the one round at a change of way
RoundWays::Part RoundWays::part() const {
  using enum Part;
  static constexpr std::array<Part, 5> same_first{Same, GapOther, Other, GapSame, End};
  static constexpr std::array<Part, 5> other_first{GapOther, Other, GapSame, Same, End};
  return pair_.other_first ? other_first[pair_.part] : same_first[pair_.part];
}

const char* RoundWays::name(Way w, bool on) {
  switch (w) {
    case Way::Behind: return on ? "the next draft goes behind the verify" : "the next draft is made after the commits";
    case Way::Whole: return on ? "each request drafts its whole block" : "each request drafts what it is dealt";
    case Way::Cut: return on ? "a step verifies only the drafts worth their rows" : "a step verifies the drafts it was dealt";
    case Way::Alone: return on ? "the lists' prices alone deal the drafts" : "the drafts are dealt within each request's own K";
  }
  std::unreachable();
}

bool RoundWays::is(Way w, uint32_t requests, bool free) const {
  const uint32_t n = std::clamp(requests, 1u, kMost);
  const bool table = tables_[size_t(w)].start[n];
  if (!free || !open(w, n)) return table;
  const bool now = table != asked(w, n).left;
  return pair_.on && pair_.way == w && pair_.requests == n && other_now() ? !now : now;
}

bool RoundWays::wrote(uint32_t requests, uint32_t ids, double ms) {
  changed_.clear();
  const bool beside = std::exchange(beside_, false);
  if (!learns_ || requests == 0 || requests > kMost) return false;
  const bool moved = std::exchange(last_, requests) != requests;
  if (pair_.on && ++pair_.age > kStale) pair_ = {};
  if (pair_.on && pair_.requests != requests) pair_.skip = true;
  if (beside || moved || !(ms > 0) || ids == 0) {
    pair_.skip = pair_.on;
    return false;
  }
  Count& c = counts_[requests];
  c.ms += ms;
  ++c.rounds;
  if (!pair_.on || pair_.requests != requests) {
    ++c.since;
    c.ids_f = c.ids_f * kFade + ids;
    c.ms_f = c.ms_f * kFade + ms;
    if (pair_.on || c.rounds < kFirst || c.since < kBlock) return false;
    for (uint32_t i = 0; i < kWays; ++i) {
      const Way w = Way((c.next + i) % kWays);
      if (!open(w, requests) || asked(w, requests).charge > kShare / kWays * c.ms) continue;
      c.next = uint8_t((size_t(w) + 1) % kWays);
      pair_ = {.on = true, .way = w, .requests = requests, .other_first = asked(w, requests).tried % 2 == 1};
      break;
    }
    return false;
  }
  const Part p = part();
  const bool other = other_now();
  if (other || p == Part::GapSame) {   // charged whether it counts or not
    c.other += other;
    double& charge = asked_[size_t(pair_.way)][requests].charge;
    charge = std::max(0.0, charge + ms - ids * c.ms_f / c.ids_f);
  } else {
    c.ids_f = c.ids_f * kFade + ids;
    c.ms_f = c.ms_f * kFade + ms;
  }
  if (std::exchange(pair_.skip, false)) return false;
  bool ends = true;   // a gap is one round
  if (p == Part::Same || p == Part::Other) {
    Block& b = pair_.block[other];
    b.ids += ids;
    b.ms += ms;
    ends = ++b.rounds >= kBlock ||
           // half as fast as the current way after two rounds: enough is known
           (other && b.rounds >= 2 && b.ms / b.ids > 2 * c.ms_f / c.ids_f);
  }
  if (!ends) return false;
  ++pair_.part;
  return part() == Part::End && finish();
}

bool RoundWays::finish() {
  const Pair p = std::exchange(pair_, {});
  Asked& a = asked_[size_t(p.way)][p.requests];
  counts_[p.requests].since = 0;
  const auto speed = [](const Block& b) { return b.ids / b.ms; };
  const double y = std::clamp(std::log(speed(p.block[1]) / speed(p.block[0])), -1.4, 1.4);
  constexpr double f = 1.0 - 1.0 / kWindow;
  a.y = a.y * f + y;
  a.yy = a.yy * f + y * y;
  a.n = a.n * f + 1;
  if (++a.tried < kEnough) return false;
  const double mean = a.y / a.n, se = std::sqrt(std::max(a.yy / a.n - mean * mean, 0.0) / (a.n - 1));
  if (mean <= kSure * se) return false;
  a.left = !a.left;
  a.y = -a.y;   // the same pairs, read from the way taken
  changed_ = std::format("rounds of {} requests: {} ({:+.1f} % ids a ms over {} pairs of blocks of {} rounds, +- {:.1f})",
                         p.requests, name(p.way, tables_[size_t(p.way)].start[p.requests] != a.left),
                         100 * std::expm1(mean), a.tried, kBlock, 100 * se);
  return true;
}

}  // namespace server
