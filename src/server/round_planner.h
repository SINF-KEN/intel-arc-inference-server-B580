#pragma once
// What a round of a drafting server verifies, for every model, drafter, card count and number of requests: after the
// draft pass, of each request's drafts as many, as a chain or a tree, as together are worth their time. The odds come
// from server/draft_odds.h, the steps' costs from the server's own steps as it runs, with shipped figures as the start. A
// model brings those figures and the lists its build has, no rule of its own. Pure host code, unit-tested by
// tests/server/round_planner_test.cc.
//
// The target checks every draft, so a plan changes how fast ids come and never which, as long as a verify row's bits do not
// depend on its list (docs/19-reproducibility.md). Where a model's do, its planner does not learn (`learns` false): costs
// and odds stay the shipped ones, and a round's plan is a function of its drafts alone, not of the machine's timing.
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <span>
#include <vector>

#include "server/draft_odds.h"

namespace server {

// The steps a round is made of. A list or a pass is named by its rows: 1 to 8, 16, 32 or 64.
enum class Step : uint8_t { Chain, Tree, Draft, SharedDraft };   // Draft: a pass of one request, SharedDraft: of several

// A model's figures on one card or two, ms, by context depth (ascending; straight lines between them and past the last).
struct StepFigures {
  static constexpr uint32_t kColumns = 7;
  struct At {
    uint32_t depth;
    std::array<double, kColumns> verify;   // lists of 1, 2, 4, .. 64 rows (3 and 5 to 7 rows: on the line between);
                                           // 0: as the next narrower one doubled
    double draft;                          // one request's draft pass
    std::array<double, kColumns> shared;   // several requests' pass by its rows
  };
  std::vector<At> at;
  double tree = 0.25;   // what a list of trees takes over the same list of chains
  double rest = 0.4;    // the host between two rounds
  double ms(Step s, uint32_t rows, uint32_t depth) const;
};

// What steps take on this server. A step's time is kept as its ratio to the shipped figure at its depth, by list, by the
// requests in it and by depth; what was never timed reads the nearest that was. Of a cell's last kKeep steps the one a third
// from the fastest counts: a step runs beside other work (a prompt's chunk, a snapshot's copies, the other card) only ever
// slower, so up to half of a cell's steps may be spoilt and its figure holds.
class StepCosts {
 public:
  static constexpr uint32_t kKeep = 16, kEnough = 4;
  StepCosts(StepFigures figures, bool learns) : f_(std::move(figures)), learns_(learns) {}
  double ms(Step s, uint32_t rows, uint32_t requests, uint32_t depth) const;
  double rest() const { return f_.rest; }
  void timed(Step s, uint32_t rows, uint32_t requests, uint32_t depth, double ms);
  // a list this server has not timed often enough here to trust the figure
  bool unknown(Step s, uint32_t rows, uint32_t requests, uint32_t depth) const;

 private:
  static constexpr uint32_t kSteps = 4, kLists = 11, kGroups = 5, kDepths = 10;
  struct Cell {
    std::array<float, kKeep> ratio{};
    uint32_t n = 0;   // steps timed so far
    double figure() const;
  };
  static uint32_t group(uint32_t requests);
  static uint32_t depth_of(uint32_t depth);
  const Cell& cell(Step s, uint32_t rows, uint32_t g, uint32_t d) const;
  StepFigures f_;
  bool learns_;
  std::array<Cell, size_t(kSteps) * kLists * kGroups * kDepths> cells_{};
};

// A plan's worth is the ids it promises less what its ms would write at the server's own speed, the time counted at
// kTimeWeight. Below 1 because a likely draft left out is still likely in the next round, while a row that gets a request
// past an unlikely id saves it a round: the ids a wider list adds are worth more than their number. 0.7 to 0.8 writes the
// most on 80 recorded answers of Muse Glimmer 1.5 and 96 of Qwen3.8-27B with DFlash 2 (round_planner_test --replay); 1
// loses 2 % with eight requests.
class RoundPlanner {
 public:
  static constexpr double kTimeWeight = 0.75;
  // The narrowest list of the build that takes `rows` rows, of chains or of trees; 0: none.
  using List = std::function<uint32_t(uint32_t rows, bool trees)>;
  RoundPlanner(StepFigures figures, List list, bool learns, DraftOdds odds = DraftOdds{})
      : odds(odds), costs(std::move(figures), learns), learns(learns), list_(std::move(list)) {}

  DraftOdds odds;
  StepCosts costs;
  const bool learns;

  // A request's drafts: the odds that the first j + 1 of its chain are all kept, and those of its tree's j-th likeliest
  // node (TreeOrder::kept; empty: no tree). Both fall. A request without drafts verifies its pending id alone.
  // `slot` names the request from round to round.
  struct Drafts {
    std::vector<double> chain, tree;
    uint32_t slot = 0;
  };
  struct Plan {
    bool trees = false;
    std::vector<uint32_t> n;   // of each request's drafts or nodes how many, the first ones
    uint32_t rows = 0;         // the list
    double ids = 0, ms = 0;    // promised, and taken with `spent`
  };
  // `budget` rows in all, each request's pending id among them; `depth` the requests' mean position; `spent` ms of the
  // round so far (the draft pass). A learning planner lets no request that drafts go without a verified one for long: past
  // kProbe rounds its first draft is in, before the others' and whatever its odds, and those nearly as far along come with
  // it, or as many as its list has rows for, so that a wider list is paid once for them all. One that is kept is followed by another in the next round.
  Plan plan(std::span<const Drafts> drafts, uint32_t budget, uint32_t depth, double spent);

  // What the target made of slot's verified drafts: whether it kept one.
  void checked(uint32_t slot, bool kept);

  uint32_t list(uint32_t rows, bool trees) const { return list_(rows, trees); }

  // Whether a round of these requests drafts at all: not where rounds that did have written fewer ids a ms than plain
  // steps do; every kProbe-th round then drafts again, and its plan verifies a draft whatever the odds.
  bool drafts(uint32_t requests, uint32_t depth);
  // A drafting round's outcome: its ids over all requests and its ms from the draft pass to the check.
  // A retry that wrote more than plain steps do counts alone from then on: what the drafts were worth before is over.
  void wrote(uint32_t requests, uint32_t depth, uint32_t ids, double ms);

 private:
  static constexpr uint32_t kProbe = 64, kSlots = 64;
  static constexpr uint32_t kEnough = 8;   // rounds before their outcome counts
  struct Outcome {
    double ids = 0, ms = 0;   // fading sums
    uint32_t rounds = 0, plain = 0;
    double speed() const { return rounds < kEnough ? 0.0 : ids / ms; }   // ids a ms, 0: not known yet
  };
  double plain_speed(uint32_t requests, uint32_t depth) const;   // ids a ms of plain steps
  // the requests whose first draft the round's plan verifies whatever its odds
  std::vector<bool> due(std::span<const Drafts> drafts, uint32_t budget, bool retry) const;
  List list_;
  std::array<Outcome, 65> outcome_{};   // by requests
  std::array<uint32_t, kSlots> waited_{};   // by slot: its drafting rounds since one verified a draft of it
  std::array<bool, kSlots> retried_{};      // ... and whether its last plan had its first draft in as due
};

}  // namespace server
