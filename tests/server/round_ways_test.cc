// server/round_ways.h, host only, against a stand-in engine whose rounds take the ms and write the ids of the way they
// run: a table wrong at the start is left for the faster way (whole blocks that take two draft passes where the table
// counts one; the draft behind the verify off where it wins, on where it loses), a right one is kept, and the rounds on
// the other way cost under the share the class names - with requests whose drafts are kept at odds that drift with their
// text, alone and with a prompt's chunk beside every sixth round.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <print>
#include <random>
#include <vector>

#include "check.h"
#include "server/round_ways.h"

namespace {

using server::RoundWays;
using Way = RoundWays::Way;

// What the stand-in's steps take, ms: Qwen3.8-27B's on two cards at eight requests where not said otherwise.
struct Figures {
  double verify = 35.0, pass = 4.19, whole_pass = 7.84, host = 2.0;
  double behind = 1.0;    // what a round saves with its draft made behind the last verify
  double cut = 0.0;       // the part of the verify a cut saves
  uint32_t beside = 0;    // a prompt's chunk before every so many rounds, on average; 0: none
};

class Engine {
 public:
  Engine(uint32_t requests, Figures f, uint32_t seed) : f_(f), q_(requests, 0.4), rng_(seed) {}
  struct Round {
    uint32_t ids;
    double ms;
    bool beside;
  };
  Round round(bool behind, bool whole, bool cut) {
    std::normal_distribution<double> drift(0.0, 0.04), jitter(0.0, 0.02);
    std::uniform_real_distribution<double> u(0.0, 1.0);
    const uint32_t deepest = whole ? 7 : 3;
    uint32_t ids = 0;
    for (double& q : q_) {   // a request keeps each further draft at odds that follow its text
      q = std::clamp(q + drift(rng_) + 0.1 * (0.4 - q), 0.1, 0.95);
      uint32_t k = 0;
      while (k < deepest && u(rng_) < q) ++k;
      ids += 1 + k;
    }
    const double draft = whole ? f_.whole_pass : f_.pass;
    double ms = f_.verify * (cut ? 1.0 - f_.cut : 1.0) + f_.host + draft;
    if (behind && was_behind_) ms -= f_.behind;   // the draft ran beside the host's work
    if (behind && !was_behind_) ms += draft;      // this round drafts for itself and for the next
    if (!behind && was_behind_) ms -= draft;      // its drafts were made
    was_behind_ = behind;
    ms *= 1.0 + std::abs(jitter(rng_));
    const bool beside = f_.beside != 0 && u(rng_) < 1.0 / f_.beside;
    if (beside) ms += 20.0 + 40.0 * u(rng_);
    return {ids, ms, beside};
  }

 private:
  Figures f_;
  std::vector<double> q_;
  std::mt19937 rng_;
  bool was_behind_ = false;
};

struct Start {
  bool behind, whole, cut;
};
std::array<RoundWays::Table, RoundWays::kWays> tables(Start s, uint32_t most) {
  return {RoundWays::Table::of([&](uint32_t) { return s.behind; }, 2, most),
          RoundWays::Table::of([&](uint32_t) { return s.whole; }, 2, most),
          RoundWays::Table::of([&](uint32_t) { return s.cut; }, 2, 0)};   // one way only
}

struct Outcome {
  std::vector<uint32_t> changes;   // the rounds
  Start end;
  double speed, other, charged;   // ids a ms; the rounds on the other way and their charge, parts of all
};
Outcome serve(uint32_t requests, Figures f, Start start, uint32_t rounds, uint32_t seed, bool learns = true) {
  Engine e(requests, f, seed);
  RoundWays w(tables(start, 16), learns);
  Outcome o{};
  double ids = 0, ms = 0;
  for (uint32_t t = 0; t < rounds; ++t) {
    const Engine::Round r = e.round(w.is(Way::Behind, requests), w.is(Way::Whole, requests), w.is(Way::Cut, requests));
    if (r.beside) w.beside();
    ids += r.ids;
    ms += r.ms;
    if (w.wrote(requests, r.ids, r.ms)) {
      CHECK(!w.changed().empty());
      o.changes.push_back(t);
      std::println("  round {}: {}", t, w.changed());
    }
  }
  o.end = {w.taken(Way::Behind, requests), w.taken(Way::Whole, requests), w.taken(Way::Cut, requests)};
  o.speed = ids / ms;
  o.other = double(w.other_rounds(requests)) / rounds;
  o.charged = w.charged(requests) / w.all_ms(requests);
  return o;
}

constexpr uint32_t kSeeds = 6;

}  // namespace

int main() {
  // the table's answers until a round is written; a question with one way, a server that does not learn and a round
  // that is not free keep them
  {
    RoundWays w(tables({true, false, true}, 16), true);
    CHECK(w.is(Way::Behind, 8) && !w.is(Way::Whole, 8) && w.is(Way::Cut, 8) && w.is(Way::Behind, 1) && w.is(Way::Behind, 200));
    RoundWays none;
    CHECK(!none.is(Way::Behind, 8) && !none.wrote(8, 20, 40.0));
    const Outcome fixed = serve(8, {}, {false, true, false}, 4000, 1, false);
    CHECK(fixed.changes.empty() && fixed.other == 0 && !fixed.end.behind && fixed.end.whole);
  }
  // each wrong start is left, every seed; with it the server writes more than the table alone
  struct Case {
    const char* name;
    uint32_t requests;
    Figures f;
    Start start, right;
    uint32_t within;
  };
  const Case wrong[] = {
      {"8 requests: whole blocks, two draft passes where the table counts one", 8, {}, {true, true, false},
       {true, false, false}, 16000},
      {"8 requests: the draft behind the verify off where it wins", 8, {}, {false, false, false}, {true, false, false},
       60000},
      {"16 requests: the draft behind the verify on where it loses 4 %", 16, {.verify = 50.0, .behind = -2.3},
       {true, false, false}, {false, false, false}, 12000},
      {"8 requests: both, a prompt's chunk beside every sixth round", 8, {.beside = 6}, {false, true, false},
       {true, false, false}, 80000},
      {"8 requests: whole blocks at half the speed", 8, {.whole_pass = 45.0}, {true, true, false}, {true, false, false},
       2500},
  };
  for (const Case& c : wrong) {
    std::println("{}", c.name);
    for (uint32_t seed = 0; seed < kSeeds; ++seed) {
      const Outcome o = serve(c.requests, c.f, c.start, c.within, seed);
      const Outcome table = serve(c.requests, c.f, c.start, c.within, seed, false);
      std::println("  seed {}: {:+.2f} % against the table alone, {:.1f} % of the rounds on the other way", seed,
                   100 * (o.speed / table.speed - 1), 100 * o.other);
      CHECK(o.end.behind == c.right.behind && o.end.whole == c.right.whole && !o.end.cut);
      CHECK(o.speed > table.speed);
    }
  }
  // a right table is kept, and trying the other ways costs under kShare of the rounds' time by the class's own count
  // and under 0.4 % against the same server without it
  for (const uint32_t requests : {2u, 8u, 16u}) {
    std::println("{} requests: the right table", requests);
    const Figures f{.verify = requests == 2 ? 17.0 : requests == 8 ? 35.0 : 50.0};
    for (uint32_t seed = 0; seed < kSeeds; ++seed) {
      const Outcome o = serve(requests, f, {true, false, false}, 40000, seed);
      const Outcome table = serve(requests, f, {true, false, false}, 40000, seed, false);
      std::println("  seed {}: {:+.2f} % against the table alone, {:.1f} % of the rounds on the other way, charged {:.3f} %",
                   seed, 100 * (o.speed / table.speed - 1), 100 * o.other, 100 * o.charged);
      CHECK(o.changes.empty() && o.end.behind && !o.end.whole);
      CHECK(o.charged < RoundWays::kShare * 1.1 && o.speed > table.speed * 0.996);
    }
  }
  // rounds of other numbers of requests and rounds that are not free pause a pair: the answers there stay the table's
  {
    RoundWays w(tables({false, false, false}, 16), true);
    Engine e8(8, {}, 3), e4(4, {.verify = 20.0}, 4);
    for (uint32_t t = 0; t < 20000; ++t) {
      const bool four = t % 7 == 3;
      CHECK(!w.is(Way::Behind, 8, false) && !w.is(Way::Whole, 8, false));
      const Engine::Round r = four ? e4.round(w.is(Way::Behind, 4), w.is(Way::Whole, 4), false)
                                   : e8.round(w.is(Way::Behind, 8), w.is(Way::Whole, 8), false);
      w.wrote(four ? 4 : 8, r.ids, r.ms);
    }
    CHECK(w.pairs(Way::Behind, 8) > 0 && w.pairs(Way::Whole, 8) > 0);
  }
  std::println("round_ways_test: ok");
  return 0;
}
