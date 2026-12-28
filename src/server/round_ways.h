#pragma once
// How a drafting server's rounds of several requests run where two ways write the same ids: the next round's draft behind
// the verify or after the commits, each request's whole block drafted or the drafts it is dealt, the confidence cut after
// the draft pass or none, the drafts dealt by the lists' prices alone or within each request's own K. One piece for every
// model, on one card and on two, by the number of requests in the round. A model's table (cli/behind_rule.h,
// cli/cut_rule.h) is the start; the server then times its own rounds and takes, at each number of requests, the way that
// writes more ids a ms. Pure host code, unit-tested by
// tests/server/round_ways_test.cc.
//
// How it measures. At one number of requests and for one question at a time it runs a pair of blocks of kBlock rounds,
// one each way, back to back and in alternating order, a round left out at each change of way (the draft behind a
// verify belongs to the round after it). A pair's figure is ln(the other way's ids a ms / the current way's): the text's
// easy and hard stretches and the depth are in both blocks alike. A round with other work before it (a prompt's chunk, a
// snapshot, a request stepping alone) or with another number of requests is not counted, nor is the round after it, and
// the pair goes on after them.
//
// How it decides. The pairs' figures fade over kWindow pairs. The server changes to the other way once their mean is
// kSure standard errors above zero over kEnough pairs or more, and back by the same rule: what the noise of the rounds
// does not tell apart stays as it is. A gain of g with pairs that scatter by s is found in about (kSure s / g)^2 pairs.
//
// What it costs. Every round on the other way, and the round back from it, is charged the time it took over what its
// ids take at the current way's speed. A question starts a new pair only while its charges at that number of requests
// are under its part of kShare of all the rounds' time there, and a block that runs half as fast as the current way
// after two rounds ends there. So a slower way is tried ever more rarely, a faster one back to back until it is taken.
//
// The target checks every draft, so a way changes how fast ids come and never which, as long as a verify row's bits do
// not depend on its list (docs/19-reproducibility.md). A round whose rows do depend on it is not `free`: it runs the
// table's way and is not counted, and a model whose rounds never are does not learn.
#include <array>
#include <cstdint>
#include <string>

namespace server {

class RoundWays {
 public:
  enum class Way : uint8_t { Behind, Whole, Cut, Alone };
  static constexpr uint32_t kWays = 4, kMost = 64;   // the requests of a round at most
  static constexpr uint32_t kBlock = 8, kFirst = 32, kEnough = 16, kWindow = 256, kStale = 512;
  static constexpr double kSure = 3.5, kShare = 0.002;

  // A question's answers by the number of requests as shipped, and the numbers at which the server may run both ways
  // (most 0: none - the engine has one way only).
  struct Table {
    std::array<bool, kMost + 1> start{};
    uint32_t least = 2, most = 0;
    // `on(requests)` at every number
    template <class F>
    static Table of(F&& on, uint32_t least, uint32_t most) {
      Table t{.least = least, .most = most};
      for (uint32_t n = 1; n <= kMost; ++n) t.start[n] = on(n);
      return t;
    }
  };
  RoundWays() = default;   // no question open: every answer false
  RoundWays(const std::array<Table, kWays>& tables, bool learns) : tables_(tables), learns_(learns) {}

  // The way a round of `requests` runs now. The answer changes only in wrote().
  bool is(Way w, uint32_t requests, bool free = true) const;
  // Work other than rounds has run since the last round, or the round to come is not free: it does not count.
  void beside() { beside_ = true; }
  // A round's outcome: the ids it wrote over all requests and the ms since the round before it ended. True when the
  // server changed a way; changed() says which.
  bool wrote(uint32_t requests, uint32_t ids, double ms);
  const std::string& changed() const { return changed_; }

  // for the tests and the logs
  // the way taken at `requests`, whatever a pair under way is trying
  bool taken(Way w, uint32_t requests) const {
    return tables_[size_t(w)].start.at(requests) != asked(w, requests).left;
  }
  uint32_t pairs(Way w, uint32_t requests) const { return asked(w, requests).tried; }
  double charged(uint32_t requests) const {   // ms, all questions
    double ms = 0;
    for (const auto& w : asked_) ms += w.at(requests).charge;
    return ms;
  }
  double all_ms(uint32_t requests) const { return counts_.at(requests).ms; }
  uint32_t other_rounds(uint32_t requests) const { return counts_.at(requests).other; }

 private:
  struct Asked {   // one question at one number of requests
    bool left = false;               // the server runs the way the table does not name
    double y = 0, yy = 0, n = 0;     // fading sums over the pairs: ln(the other way's speed / this one's), its square
    uint32_t tried = 0;              // pairs so far
    double charge = 0;               // ms: the other way's rounds' time over the current way's
  };
  struct Count {   // one number of requests
    double ms = 0;                   // all its rounds' time
    double ids_f = 0, ms_f = 0;      // fading sums of the current ways' rounds: their speed
    uint32_t rounds = 0, since = 0;  // counted rounds; those since the last pair
    uint32_t other = 0;              // rounds run on a way that is not the current one
    uint8_t next = 0;                // the question the next pair asks
  };
  struct Block {
    double ids = 0, ms = 0;
    uint32_t rounds = 0;
  };
  struct Pair {
    bool on = false;
    Way way = Way::Behind;
    uint32_t requests = 0;
    uint32_t part = 0, done = 0;     // the part under way and its rounds so far
    uint32_t age = 0;                // rounds since it started, of any kind
    bool other_first = false;
    bool skip = false;               // the next round at its number is not counted
    std::array<Block, 2> block{};    // the current way's, the other's
  };
  enum class Part : uint8_t { Same, Other, GapSame, GapOther, End };
  Part part() const;
  bool other_now() const { return part() == Part::Other || part() == Part::GapOther; }
  const Asked& asked(Way w, uint32_t requests) const { return asked_[size_t(w)].at(requests); }
  bool open(Way w, uint32_t requests) const {
    const Table& t = tables_[size_t(w)];
    return learns_ && requests >= t.least && requests <= t.most;
  }
  bool finish();
  static const char* name(Way w, bool on);

  std::array<Table, kWays> tables_{};
  bool learns_ = false, beside_ = false;
  uint32_t last_ = 0;   // the last round's requests
  std::array<std::array<Asked, kMost + 1>, kWays> asked_{};
  std::array<Count, kMost + 1> counts_{};
  Pair pair_;
  std::string changed_;
};

}  // namespace server
