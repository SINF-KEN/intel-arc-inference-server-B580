#pragma once
// One drafting round of one request or several, for every model: the requests' drafts as the draft pass left them, the plan
// of what the verify checks (server/round_planner.h), each request's rows for the list, and what the target kept, which the
// drafter's odds learn from. An engine runs the draft pass and the verify, and commits; nothing here knows a model.
//
//   DraftRound round(planner, slots);                         // the slot of each of its requests
//   round.drafted(i, readback, pairs, k, room, T, noise);     // each request that drafted
//   round.given(i, ids, alpha);                               // ... or repeats earlier text
//   const RoundPlanner::Plan& plan = round.plan(budget, depth, ms since the round began);
//   round.ids(i, x), round.parent(i)                          // its rows for the engine's list
//   round.kept(i, accept_...(...))                            // the acceptance, a chain's or a tree's
#include <algorithm>
#include <bit>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <span>
#include <vector>

#include "common/round_parts.h"
#include "server/draft_odds.h"
#include "server/round_planner.h"

namespace server {

class DraftRound {
 public:
  DraftRound(RoundPlanner& planner, const std::vector<uint32_t>& slots)
      : planner_(planner), at_(slots.size()), drafts_(slots.size()) {
    for (size_t i = 0; i < slots.size(); ++i) drafts_[i].slot = slots[i];
  }

  // Request i's readback `o` with k drafts, copied as far as a round needs it. T and n: a sampled request's walk (RowOdds).
  // `scores` (odds_tree's) gives its candidates' scores after any sender, for a tree of up to `room` nodes.
  template <class Scores>
  void drafted(uint32_t i, const runtime::dflash::DFlashDraftOut& o, uint32_t k, uint32_t room, float T, Noise n,
               Scores&& scores) {
    const RowOdds row = chain(i, o, k, T, n);
    if (k == 0) return;
    at_[i].order = odds_tree(row, std::min(room, 15u), k, scores);
    drafts_[i].tree = at_[i].order.kept();
  }
  // DFlash 2's, from the drafter's codebooks; without them (a build with no tree lists) the request takes chains only.
  void drafted(uint32_t i, const runtime::dflash::DFlashDraftOut& o, const runtime::dflash::PairView& pairs, uint32_t k,
               uint32_t room, float T, Noise n) {
    if (pairs.pred == nullptr) return void(chain(i, o, k, T, n));
    drafted(i, o, k, room, T, n, [&](uint32_t j, uint32_t, uint32_t sender, float* out) {
      runtime::dflash::pair_row(pairs, o, j, sender, out);
    });
  }

  // Request i verifies these ids (at most 15), a chain its drafter did not make - text it wrote before -, each kept at the
  // rate `alpha`.
  void given(uint32_t i, std::span<const uint32_t> ids, double alpha) {
    at_.at(i).given.assign(ids.begin(), ids.end());
    std::vector<double>& kept = drafts_[i].chain;
    kept.clear();
    for (double all = alpha; kept.size() < ids.size(); all *= alpha) kept.push_back(all);
    drafts_[i].tree = kept;
  }

  const RoundPlanner::Plan& plan(uint32_t budget, uint32_t depth, double spent) {
    plan_ = planner_.plan(drafts_, budget, depth, spent);
    for (uint32_t i = 0; i < at_.size(); ++i) {
      Request& r = at_[i];
      const uint32_t n = plan_.n[i];
      r.tree = {};
      if (n == 0) continue;
      const auto* o = reinterpret_cast<const runtime::dflash::DFlashDraftOut*>(r.o.data());
      if (plan_.trees && r.given.empty()) {
        r.tree = runtime::tree_of(*o, r.order, n);
      } else {
        r.tree.rows = n + 1;
        for (uint32_t j = 0; j < n; ++j) {
          r.tree.id[j + 1] = r.given.empty() ? o->id(j) : r.given[j];
          r.tree.parent[j + 1] = uint8_t(j);
          r.tree.depth[j + 1] = uint8_t(j + 1);
          r.tree.logp[j + 1] = std::log(drafts_[i].chain[j]);
        }
      }
    }
    if (common::round_parts)
      common::round_parts->planned(std::accumulate(at_.begin(), at_.end(), 0u,
                                                   [](uint32_t n, const Request& r) { return n + r.tree.rows; }), trees());
    return plan_;
  }
  // whether a request's rows are no chain: the list is a tree list
  bool trees() const {
    return std::ranges::any_of(at_, [](const Request& r) { return !runtime::is_chain({r.tree.parent, r.tree.rows}); });
  }
  uint32_t rows(uint32_t i) const { return at_.at(i).tree.rows; }
  // The step the round's list is timed as: a plan of trees that all came out as chains runs on a chain's list.
  Step step() const { return trees() ? Step::Tree : Step::Chain; }
  uint32_t list() const {
    uint32_t n = 0;
    for (const Request& r : at_) n += r.tree.rows;
    return planner_.list(n, trees());
  }
  // the depth of request i's deepest row: the drafts a policy counts as made
  uint32_t depth(uint32_t i) const {
    const runtime::DraftTree& t = at_.at(i).tree;
    return *std::max_element(t.depth, t.depth + t.rows);
  }
  // Request i's rows, its pending id first, and each row's parent.
  std::vector<uint32_t> ids(uint32_t i, uint32_t pending) {
    runtime::DraftTree& t = at_.at(i).tree;
    t.id[0] = pending;
    return {t.id, t.id + t.rows};
  }
  std::vector<uint8_t> parent(uint32_t i) const {
    const runtime::DraftTree& t = at_.at(i).tree;
    return {t.parent, t.parent + t.rows};
  }
  // Request i's rows as a tree, a chain's too: what accept_sampled_tree and runtime::tree_accept walk.
  const runtime::DraftTree& tree(uint32_t i) const { return at_.at(i).tree; }
  // The target kept the rows of `path` (path[0] = 0): the ids after the pending one.
  std::vector<uint32_t> kept(uint32_t i, std::span<const uint8_t> path) {
    const runtime::DraftTree& t = at_.at(i).tree;
    for (uint32_t r = 1; planner_.learns && at_[i].given.empty() && r < t.rows; ++r)
      if (std::ranges::find(path, t.parent[r]) != path.end())
        planner_.odds.observe(std::exp(t.logp[r] - t.logp[t.parent[r]]), std::ranges::find(path, r) != path.end());
    if (t.rows > 1) planner_.checked(drafts_[i].slot, path.size() > 1);
    std::vector<uint32_t> ids;
    for (size_t d = 1; d < path.size(); ++d) ids.push_back(t.id[path[d]]);
    return ids;
  }

 private:
  RowOdds chain(uint32_t i, const runtime::dflash::DFlashDraftOut& o, uint32_t k, float T, Noise n) {
    Request& r = at_.at(i);
    r.o.resize(kHead);
    std::memcpy(r.o.data(), &o, kHead);
    const RowOdds row{planner_.odds, o, T, n};
    drafts_[i].chain = chain_odds(row, k);
    return row;
  }

  // a readback up to DSpine's table
  static constexpr size_t kHead = offsetof(runtime::dflash::DFlashDraftOut, pair);
  struct Request {
    std::vector<std::byte> o;
    std::vector<uint32_t> given;
    runtime::TreeOrder order;
    runtime::DraftTree tree;
  };
  RoundPlanner& planner_;
  std::vector<Request> at_;
  std::vector<RoundPlanner::Drafts> drafts_;
  RoundPlanner::Plan plan_;
};

}  // namespace server
