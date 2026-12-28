// host: the draft pass of several requests (runtime/draft_pass.h) and every model's table of lists.
//
//   1. Any table, any round: every request that asks is in exactly one pass, on a list that binds it and holds the
//      pass's requests; its block lies inside the list's rows, on no other block's rows and, up to a row block long,
//      across no edge; a copy's requests are on that copy's passes. Checked for every model's table on the cards it is
//      built over, for made-up tables over three and four cards, and for one to four copies of each.
//   2. Each model's table, 1 to 16 requests, every set of requests at one length and random mixes of lengths 0 (the
//      request does not draft) to the block's: the passes, their lists and each block's first row are the ones of the
//      rule each drafter had of its own - a pass over every request where both session groups draft and one list holds
//      them, else a pass a group on the group's first list that holds its blocks.
//   3. A request's block does not depend on the others: a mock drafter over a pass's rows gives each request the
//      values of its own pass alone.
//   4. More requests than a pass holds are two passes or more by the same rule; a block longer than a row block
//      starts at an edge; a table that breaks a rule is named; a number of cards a model has no lists for is refused.
//   5. The recorded list a step of an engine of more requests than a list binds takes (runtime/request_sets.h).
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/dflash_dims.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/draft_pass.h"
#include "runtime/inkling2/inkling2_sizes.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/request_sets.h"

namespace rd = runtime::dflash;
namespace kd = kernels::dflash;
using runtime::DraftAsk;
using runtime::DraftBlock;
using runtime::DraftList;
using runtime::DraftPass;
using runtime::DraftTable;

namespace {

std::string refusal(const std::function<void()>& f) {
  try {
    f();
  } catch (const std::invalid_argument& e) {
    return e.what();
  }
  return {};
}

// 1: what holds of every plan
void check_plan(const DraftTable& t, const std::vector<DraftAsk>& asks, const std::vector<DraftPass>& passes) {
  std::vector<uint32_t> seen(asks.size(), 0);
  uint32_t copy = 0;
  for (const DraftPass& p : passes) {
    CHECK(p.list < t.lists.size() && !p.blocks.empty());
    const DraftList& l = t.lists[p.list];
    CHECK(p.blocks.size() <= l.holds && p.used <= l.rows);
    CHECK(p.copy >= copy);   // the copies ascending
    copy = p.copy;
    std::vector<bool> row(l.rows, false);
    for (const DraftBlock& b : p.blocks) {
      CHECK(b.ask < asks.size());
      const DraftAsk& a = asks[b.ask];
      ++seen[b.ask];
      CHECK(a.copy == p.copy && a.slot == b.slot && a.rows == b.rows && l.binds(b.slot));
      CHECK(b.row0 + b.rows <= p.used);
      if (b.rows <= t.edge) CHECK(b.row0 / t.edge == (b.row0 + b.rows - 1) / t.edge);
      else CHECK(b.row0 % t.edge == 0);
      for (uint32_t r = b.row0; r < b.row0 + b.rows; ++r) {
        CHECK(!row[r]);
        row[r] = true;
      }
    }
  }
  for (const uint32_t n : seen) CHECK_EQ(n, 1u);
}

// 3: a mock drafter - a row's value from its request and its place in its block, the block read from its first row
uint32_t mix(uint32_t a, uint32_t b) { return (a ^ (b + 0x9E3779B9u + (a << 6) + (a >> 2))) * 2654435761u; }
std::vector<uint32_t> mock_rows(const DraftAsk& a) {
  std::vector<uint32_t> v;
  uint32_t s = mix(a.copy, a.slot);
  for (uint32_t i = 0; i < a.rows; ++i) v.push_back(s = mix(s, i));
  return v;
}
void check_alone(const DraftTable& t, const std::vector<DraftAsk>& asks, const std::vector<DraftPass>& passes) {
  for (const DraftPass& p : passes) {
    std::vector<uint32_t> rows(t.lists[p.list].rows, 0);
    for (const DraftBlock& b : p.blocks) {   // the pass: each block written at its rows
      const std::vector<uint32_t> v = mock_rows(asks[b.ask]);
      std::copy(v.begin(), v.end(), rows.begin() + b.row0);
    }
    for (const DraftBlock& b : p.blocks) {   // read back where the plan says, against the request alone
      const std::vector<DraftAsk> one{asks[b.ask]};
      const std::vector<DraftPass> own = runtime::draft_passes(t, one);
      CHECK_EQ(own.size(), 1u);
      CHECK_EQ(own[0].blocks[0].row0, 0u);
      CHECK(std::equal(rows.begin() + b.row0, rows.begin() + b.row0 + b.rows, mock_rows(one[0]).begin()));
    }
  }
}

// 2: the rule each DFlash drafter had of its own, over rd::pack_rows. A pass: the list's rows, its first request and
// each run's first row.
struct OldPass {
  uint32_t rows, first;
  std::vector<uint32_t> slots, row0;
  bool operator==(const OldPass&) const = default;
};
struct OldLists {
  uint32_t group1 = 0, sessions = 0, cap = 0;
  std::vector<rd::SeqsList> group[2], every;
};
OldLists old_lists(rd::DraftSplit split, uint32_t sessions, uint32_t draft_rows, uint32_t hidden) {
  OldLists o;
  o.sessions = sessions;
  o.group1 = sessions > kd::kSeqs ? (sessions + 1) / 2 : 0;
  o.cap = rd::one_pass_requests(hidden);
  for (uint32_t g = 0; g < (o.group1 ? 2u : 1u); ++g) {
    const uint32_t n = g ? sessions - o.group1 : o.group1 ? o.group1 : sessions;
    if (split == rd::DraftSplit::Halves) o.group[g] = {{16, kd::kSeqs}, {32, kd::kSeqs}};
    else if (draft_rows == kd::kM) o.group[g] = {{kd::kM, kd::seqs_blocks(n)}};
    else if (n > kd::kSeqs) o.group[g] = {{32, kd::seqs_blocks(n)}};
    else o.group[g] = {{8, kd::kSeqs}, {16, kd::kSeqs}, {32, kd::kSeqs}};
  }
  if (o.group1 && split != rd::DraftSplit::Halves)
    for (const uint32_t r : rd::every_list_rows(sessions, draft_rows)) o.every.push_back({r, kd::seqs_blocks(sessions)});
  return o;
}
// the passes, or none where the old rule had no list for a group's runs
bool old_passes(const OldLists& o, const std::vector<DraftAsk>& asks, std::vector<OldPass>& out) {
  std::vector<DraftAsk> g[2];
  for (const DraftAsk& a : asks) g[o.group1 != 0 && a.slot >= o.group1].push_back(a);
  const auto pass = [&](const std::vector<DraftAsk>& runs, const std::vector<rd::SeqsList>& lists, uint32_t first) {
    std::vector<uint32_t> need, slots;
    for (const DraftAsk& a : runs) {
      need.push_back(a.rows);
      slots.push_back(a.slot);
    }
    const rd::RowsPack p = rd::pack_rows(need, lists);
    if (p.rows == 0) return false;
    out.push_back({p.rows, first, slots, p.row0});
    return true;
  };
  if (!g[0].empty() && !g[1].empty() && asks.size() <= o.cap) {   // both groups draft: the lists over every request
    if (pass(asks, o.every, 0)) return true;
  }
  for (uint32_t i = 0; i < 2; ++i)
    if (!g[i].empty() && !pass(g[i], o.group[i], i ? o.group1 : 0)) return false;
  return true;
}
std::vector<OldPass> as_old(const DraftTable& t, const std::vector<DraftPass>& passes) {
  std::vector<OldPass> v;
  for (const DraftPass& p : passes) {
    OldPass& o = v.emplace_back(OldPass{t.lists[p.list].rows, t.lists[p.list].first, {}, {}});
    for (const DraftBlock& b : p.blocks) {
      o.slots.push_back(b.slot);
      o.row0.push_back(b.row0);
    }
  }
  return v;
}

// the rounds of `sessions` requests: every set of them at each one length, and random mixes
template <class F>
void rounds(uint32_t sessions, uint32_t deepest, std::mt19937& rng, F&& f) {
  std::vector<DraftAsk> asks;
  if (sessions <= 10)
    for (uint32_t set = 1; set < (1u << sessions); ++set)
      for (uint32_t rows = 1; rows <= deepest; ++rows) {
        asks.clear();
        for (uint32_t s = 0; s < sessions; ++s)
          if (set >> s & 1) asks.push_back({s, rows});
        f(asks);
      }
  for (uint32_t i = 0; i < 4000; ++i) {
    asks.clear();
    for (uint32_t s = 0; s < sessions; ++s)
      if (const uint32_t rows = rng() % (deepest + 1)) asks.push_back({s, rows});
    if (i % 4 == 3) std::shuffle(asks.begin(), asks.end(), rng);   // not in the order of the requests
    f(asks);
  }
}

struct Named {
  std::string name;
  DraftTable table;
  uint32_t sessions;
};

}  // namespace

// 5: which recorded list a step takes (runtime/request_sets.h)
void check_sets() {
  runtime::RequestSets s(16, 3);
  using V = std::vector<uint32_t>;
  auto p = s.place(1, V{9, 3, 12}, 8);
  CHECK(p.record && p.at == 0);
  CHECK(s.of(0) == (V{0, 1, 2, 3, 4, 5, 9, 12}));   // the lowest others in the places left
  CHECK(s.block(0, 9) == 6 && s.block(0, 0) == 0);
  p = s.place(1, V{12, 1}, 8);   // among them: the same list
  CHECK(!p.record && p.at == 0);
  p = s.place(2, V{12, 1}, 8);   // another kind of list
  CHECK(p.record && p.at == 1);
  p = s.place(1, V{12, 13}, 8);
  CHECK(p.record && p.at == 2);
  CHECK(s.place(1, V{0, 12}, 8).at == 2);   // both hold them: the one used last
  p = s.place(2, V{14}, 4);   // no place left: the one used longest ago makes way
  CHECK(p.record && p.at == 0 && s.size() == 3);
  CHECK(s.of(0) == (V{0, 1, 2, 14}));
  CHECK(!refusal([&] { s.place(1, V{16}, 8); }).empty());
  CHECK(!refusal([&] { s.place(1, V{2, 2}, 8); }).empty());
  CHECK(!refusal([&] { s.place(1, V{}, 8); }).empty());
  CHECK(!refusal([&] { s.place(1, V{1, 2, 3}, 2); }).empty());
}

int main() {
  check_sets();
  std::mt19937 rng(20261226);
  size_t plans = 0, same = 0;

  // ---- the models' tables ------------------------------------------------------------------------------------------
  std::vector<Named> tables;
  struct DFlashCase {
    const char* name;
    rd::DraftSplit split;
    uint32_t draft_rows, hidden, most;
  };
  // Qwen3.8-27B: one card on a 32-row scratch, two cards in halves; Qwen4-35B-A3B and Qwen3.8-Flash-Next: one card and
  // two (layers and head) on 64 rows past four requests, Flash-Next's hidden size its own; a drafter without the wide
  // scratch (8). The hidden size enters only as Flash-Next's or another.
  constexpr DFlashCase kDFlash[] = {
      {"dflash whole 32", rd::DraftSplit::Whole, 32, 2048, 8},
      {"dflash whole 8", rd::DraftSplit::Whole, 8, 2048, 8},
      {"dflash whole 64", rd::DraftSplit::Whole, 64, 2048, 8},
      {"dflash halves", rd::DraftSplit::Halves, 32, 2048, 8},
      {"dflash layers and head 64", rd::DraftSplit::LayersHead, 64, 2048, 16},
      {"dflash layers and head 32", rd::DraftSplit::LayersHead, 32, 2048, 8},
      {"dflash layers and head 64, Flash-Next", rd::DraftSplit::LayersHead, 64, kd::kFlashNextHidden, 16},
  };
  for (const DFlashCase& c : kDFlash) {
    const uint32_t cards = c.split == rd::DraftSplit::Whole ? 1 : 2;
    for (uint32_t n = 1; n <= c.most; ++n) {
      const DraftTable t = rd::draft_table(c.split, cards, n, c.draft_rows, c.hidden);
      CHECK(runtime::draft_table_error(t) == nullptr);
      CHECK_EQ(t.cards, cards);
      tables.push_back({std::string(c.name) + ", " + std::to_string(n) + " requests", t, n});
      // 2: the passes of the drafters' own rule, wherever that rule had lists for the round
      const OldLists o = old_lists(c.split, n, c.draft_rows, c.hidden);
      rounds(n, t.deepest, rng, [&](const std::vector<DraftAsk>& asks) {
        std::vector<OldPass> old;
        if (!old_passes(o, asks, old)) return;
        CHECK(as_old(t, runtime::draft_passes(t, asks)) == old);
        ++same;
      });
    }
    for (const uint32_t wrong : {1u, 2u, 3u, 4u}) {   // 4: no lists over another number of cards
      if (wrong == cards) continue;
      const std::string why = refusal([&] { rd::draft_table(c.split, wrong, 4, c.draft_rows, c.hidden); });
      CHECK(why.find("not over " + std::to_string(wrong)) != std::string::npos);
    }
  }
  // the halves with the lists over every request: eight at K 3 are one pass of 32 rows, deeper ones a pass a group
  {
    const DraftTable t = rd::draft_table(rd::DraftSplit::Halves, 2, 8, 32, 2048, true);
    CHECK(runtime::draft_table_error(t) == nullptr);
    tables.push_back({"dflash halves with the lists over every request", t, 8});
    std::vector<DraftAsk> asks;
    for (uint32_t s = 0; s < 8; ++s) asks.push_back({s, 4});
    std::vector<DraftPass> p = runtime::draft_passes(t, asks);
    CHECK_EQ(p.size(), 1u);
    CHECK(t.lists[p[0].list].rows == 32 && t.lists[p[0].list].span == 8);
    for (DraftAsk& a : asks) a.rows = 8;
    p = runtime::draft_passes(t, asks);
    CHECK_EQ(p.size(), 2u);
    CHECK(t.lists[p[0].list].first == 0 && t.lists[p[1].list].first == 4);
  }
  // past eight requests the halves have no groups: their lists bind any of the requests
  for (uint32_t n = 9; n <= 16; ++n)
    for (const bool every : {false, true}) {
      const DraftTable t = rd::draft_table(rd::DraftSplit::Halves, 2, n, 32, 2048, every);
      CHECK(runtime::draft_table_error(t) == nullptr);
      tables.push_back({"dflash halves, " + std::to_string(n) + " requests", t, n});
      CHECK_EQ(runtime::draft_pass_holds(t), every ? 8u : 4u);
      std::vector<DraftPass> p = runtime::draft_passes(t, std::vector<DraftAsk>{{3, 4}, {7, 4}, {8, 4}});
      CHECK(p.size() == 1 && t.lists[p[0].list].rows == 16);   // whichever they are, one pass on the narrow list
      std::vector<DraftAsk> asks;
      for (uint32_t s = n - 8; s < n; ++s) asks.push_back({s, 4});
      p = runtime::draft_passes(t, asks);
      CHECK_EQ(p.size(), every ? 1u : 2u);
      for (DraftAsk& a : asks) a.rows = 8;
      CHECK_EQ(runtime::draft_passes(t, asks).size(), 2u);   // eight requests of any depth are two passes at most
      if (!every) continue;
      // and with the list over sixteen requests' blocks: a block each of all of them in one pass
      const DraftTable m = rd::draft_table(rd::DraftSplit::Halves, 2, n, 32, 2048, true, true);
      CHECK(runtime::draft_table_error(m) == nullptr);
      tables.push_back({"dflash halves with the list over sixteen, " + std::to_string(n) + " requests", m, n});
      CHECK_EQ(runtime::draft_pass_holds(m), n);
      asks.clear();
      for (uint32_t s = 0; s < n; ++s) asks.push_back({s, 2});
      p = runtime::draft_passes(m, asks);
      CHECK(p.size() == 1 && m.lists[p[0].list].holds == n);
      asks.resize(8);
      p = runtime::draft_passes(m, asks);   // eight and fewer stay on the list over eight
      CHECK(p.size() == 1 && m.lists[p[0].list].holds == 8);
    }
  // Muse Glimmer 1.5 without and with the 32-row list the build may hold, and Inkling 2 Mini, one card and two
  for (const uint32_t cards : {1u, 2u}) {
    for (uint32_t n = 2; n <= runtime::muse::max_seqs(cards); ++n)
      for (const bool wide : {false, true}) {
        const DraftTable t = runtime::muse::draft_table(cards, n, true, wide);
        CHECK(runtime::draft_table_error(t) == nullptr);
        tables.push_back({"Muse, " + std::to_string(cards) + " cards, " + std::to_string(n) + " requests", t, n});
      }
    for (uint32_t n = 2; n <= (cards == 1 ? runtime::inkling2::kMaxSeqs : runtime::inkling2::kMaxTpSeqs); ++n) {
      const DraftTable t = runtime::inkling2::draft_table(cards, n);
      CHECK(runtime::draft_table_error(t) == nullptr);
      tables.push_back({"Inkling, " + std::to_string(cards) + " cards, " + std::to_string(n) + " requests", t, n});
    }
  }
  for (const uint32_t wrong : {3u, 4u}) {
    CHECK(!refusal([&] { runtime::muse::draft_table(wrong, 8, true, true); }).empty());
    CHECK(!refusal([&] { runtime::inkling2::draft_table(wrong, 8); }).empty());
  }
  // what a pass holds, the answers engine_features_test names
  CHECK_EQ(runtime::draft_pass_holds(runtime::muse::draft_table(1, 8, true, true)), 8u);
  CHECK_EQ(runtime::draft_pass_holds(runtime::muse::draft_table(2, 16, true, true)), 8u);
  CHECK_EQ(runtime::draft_pass_holds(runtime::muse::draft_table(2, 16, true, true, true)), 16u);
  CHECK_EQ(runtime::draft_pass_holds(runtime::muse::draft_table(2, 8, true, true, true)), 8u);   // no wider list for eight
  {   // sixteen requests' rings in the 32 rows: blocks of several depths in one pass, never across an 8-row edge
    const DraftTable t = runtime::muse::draft_table(2, 16, true, true, true);
    const auto one = [&](std::initializer_list<uint32_t> ks) {
      std::vector<runtime::DraftAsk> asks;
      for (const uint32_t k : ks) asks.push_back({uint32_t(asks.size()), k + 1});
      const std::vector<runtime::DraftPass> p = runtime::draft_passes(t, asks);
      if (p.size() != 1) return 0u;
      for (const runtime::DraftBlock& b : p[0].blocks) CHECK_EQ(b.row0 / 8, (b.row0 + b.rows - 1) / 8);
      return t.lists[p[0].list].holds;
    };
    CHECK_EQ(one({1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}), 16u);
    CHECK_EQ(one({2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1}), 16u);
    CHECK_EQ(one({3, 3, 3, 3, 2, 2, 2, 1, 1}), 16u);
    CHECK_EQ(one({3, 3, 3, 3, 3, 3, 3, 3}), 8u);    // eight keep the eight-ring list
    CHECK_EQ(one({3, 3, 3, 3, 3, 2, 2, 2, 2}), 0u);   // nine blocks of 4 and 3 rows leave no row block with room
    CHECK_EQ(one({2, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1}), 0u);   // 33 rows
  }
  CHECK_EQ(runtime::draft_pass_holds(runtime::muse::draft_table(2, 8, true, false)), 4u);
  CHECK_EQ(runtime::draft_pass_holds(runtime::inkling2::draft_table(1, 8)), 4u);
  CHECK_EQ(runtime::draft_pass_holds(runtime::inkling2::draft_table(2, 8)), 4u);
  CHECK_EQ(runtime::draft_pass_holds(rd::draft_table(rd::DraftSplit::Whole, 1, 8, 32, 2048)), 8u);
  CHECK_EQ(runtime::draft_pass_holds(rd::draft_table(rd::DraftSplit::Halves, 2, 8, 32, 2048)), 4u);
  CHECK_EQ(runtime::draft_pass_holds(rd::draft_table(rd::DraftSplit::Halves, 2, 8, 32, 2048, true)), 8u);
  CHECK_EQ(runtime::draft_pass_holds(rd::draft_table(rd::DraftSplit::LayersHead, 2, 16, 64, 2048)), 16u);
  CHECK_EQ(runtime::draft_pass_holds(rd::draft_table(rd::DraftSplit::LayersHead, 2, 16, 64, kd::kFlashNextHidden)), 8u);

  // ---- made-up tables over three and four cards --------------------------------------------------------------------
  // three cards: twelve requests in three groups of four, a list over the first two groups and lists over all
  tables.push_back({"three cards",
                    {.cards = 3,
                     .edge = 8,
                     .deepest = 8,
                     .lists = {{8, 0, 4, 4},   {16, 0, 4, 4},  {32, 0, 4, 4},  {16, 4, 4, 4},  {32, 4, 4, 4},
                               {32, 8, 4, 4},  {64, 0, 8, 8},  {64, 0, 12, 12}, {96, 0, 12, 12}}},
                    12});
  // four cards: sixteen requests in four groups, two halves over them, one list over all that holds twelve; blocks
  // of up to 12 rows (longer than a row block) and row blocks of 4
  tables.push_back({"four cards",
                    {.cards = 4,
                     .edge = 4,
                     .deepest = 12,
                     .lists = {{16, 0, 4, 4},  {32, 0, 4, 4},  {16, 4, 4, 4},  {32, 4, 4, 4},  {32, 8, 4, 4},
                               {48, 12, 4, 4}, {64, 0, 8, 8},  {64, 8, 8, 6},  {128, 0, 16, 12}}},
                    16});
  // one range that does not hold everything it binds, with no ranges inside: the longest runs one list holds
  tables.push_back({"one list of 16 rows over six requests", {.cards = 3, .edge = 8, .deepest = 8, .lists = {{16, 0, 6, 3}}}, 6});

  // ---- 1 and 3: every table, one to four copies --------------------------------------------------------------------
  for (const Named& n : tables) {
    CHECK(runtime::draft_table_error(n.table) == nullptr);
    rounds(n.sessions, n.table.deepest, rng, [&](const std::vector<DraftAsk>& asks) {
      const std::vector<DraftPass> p = runtime::draft_passes(n.table, asks);
      check_plan(n.table, asks, p);
      if (plans++ % 16 == 0) check_alone(n.table, asks, p);
    });
    for (uint32_t copies = 2; copies <= 4; ++copies)
      for (uint32_t i = 0; i < 200; ++i) {
        // each copy's requests alone give that copy's passes of the round of all copies
        std::vector<DraftAsk> all;
        std::vector<std::vector<DraftAsk>> own(copies);
        for (uint32_t c = 0; c < copies; ++c)
          for (uint32_t s = 0; s < n.sessions; ++s)
            if (const uint32_t rows = rng() % (n.table.deepest + 1)) own[c].push_back({s, rows, c});
        for (uint32_t s = 0; s < n.sessions; ++s)   // the copies' requests in turn
          for (uint32_t c = 0; c < copies; ++c)
            for (const DraftAsk& a : own[c])
              if (a.slot == s) all.push_back(a);
        const std::vector<DraftPass> p = runtime::draft_passes(n.table, all);
        check_plan(n.table, all, p);
        size_t at = 0;
        for (uint32_t c = 0; c < copies; ++c)
          for (const DraftPass& q : runtime::draft_passes(n.table, own[c])) {
            CHECK(at < p.size() && p[at].copy == c && p[at].list == q.list && p[at].blocks.size() == q.blocks.size());
            for (size_t b = 0; b < q.blocks.size(); ++b)
              CHECK(p[at].blocks[b].slot == q.blocks[b].slot && p[at].blocks[b].row0 == q.blocks[b].row0);
            ++at;
          }
        CHECK_EQ(at, p.size());
      }
  }

  // ---- 4 -----------------------------------------------------------------------------------------------------------
  {
    // sixteen requests at K 7 on the layers-and-head lists: no one list holds them, a pass a group of eight needs 64
    // rows of its 32, so each group takes two passes of four
    const DraftTable t = rd::draft_table(rd::DraftSplit::LayersHead, 2, 16, 64, 2048);
    std::vector<DraftAsk> asks;
    for (uint32_t s = 0; s < 16; ++s) asks.push_back({s, 8});
    const std::vector<DraftPass> p = runtime::draft_passes(t, asks);
    CHECK_EQ(p.size(), 4u);
    for (size_t i = 0; i < 4; ++i) CHECK(p[i].blocks.size() == 4 && p[i].blocks[0].slot == 4 * i);
    // at K 3 all sixteen are one pass of 64 rows; Flash-Next's holds eight, so its groups take a pass each
    for (DraftAsk& a : asks) a.rows = 4;
    CHECK_EQ(runtime::draft_passes(t, asks).size(), 1u);
    const DraftTable fn = rd::draft_table(rd::DraftSplit::LayersHead, 2, 16, 64, kd::kFlashNextHidden);
    CHECK_EQ(runtime::draft_passes(fn, asks).size(), 2u);
    asks.resize(8);
    CHECK_EQ(runtime::draft_passes(fn, asks).size(), 1u);   // eight requests of the first group: its own 32 rows
    CHECK_EQ(fn.lists[runtime::draft_passes(fn, asks)[0].list].rows, 32u);
  }
  {
    // a block longer than a row block starts at an edge and the next block may fill what it leaves
    const DraftTable t{.cards = 4, .edge = 4, .deepest = 12, .lists = {{32, 0, 4, 4}}};
    const std::vector<DraftAsk> asks{{0, 3}, {1, 10}, {2, 2}, {3, 1}};
    const std::vector<DraftPass> p = runtime::draft_passes(t, asks);
    CHECK_EQ(p.size(), 1u);
    CHECK_EQ(p[0].blocks[0].row0, 0u);
    CHECK_EQ(p[0].blocks[1].row0, 4u);    // rows 4 .. 13
    CHECK_EQ(p[0].blocks[2].row0, 14u);   // the two rows its last row block leaves
    CHECK_EQ(p[0].blocks[3].row0, 3u);    // the first row block's last row
    CHECK_EQ(p[0].used, 16u);
  }
  {
    const DraftTable t = rd::draft_table(rd::DraftSplit::Whole, 1, 8, 32, 2048);
    CHECK(!refusal([&] { runtime::draft_passes(t, std::vector<DraftAsk>{{0, 0}}); }).empty());           // no rows
    CHECK(!refusal([&] { runtime::draft_passes(t, std::vector<DraftAsk>{{0, 9}}); }).empty());           // past the deepest
    CHECK(!refusal([&] { runtime::draft_passes(t, std::vector<DraftAsk>{{8, 4}}); }).empty());           // no such request
    CHECK(!refusal([&] { runtime::draft_passes(t, std::vector<DraftAsk>{{1, 4}, {1, 4}}); }).empty());   // twice
    CHECK(runtime::draft_passes(t, std::vector<DraftAsk>{{1, 4}, {1, 4, 1}}).size() == 2);               // two copies
    CHECK(runtime::draft_passes(t, std::vector<DraftAsk>{}).empty());
    const auto bad = [](std::vector<DraftList> lists) {
      return runtime::draft_table_error(DraftTable{.cards = 1, .edge = 8, .deepest = 8, .lists = std::move(lists)}) != nullptr;
    };
    CHECK(bad({{12, 0, 4, 4}}));                    // not row blocks
    CHECK(bad({{8, 0, 4, 5}}));                     // holds more than it binds
    CHECK(bad({{8, 0, 4, 0}}));
    CHECK(bad({{16, 0, 4, 4}, {8, 0, 4, 4}}));      // not ascending
    CHECK(bad({{8, 0, 8, 8}, {8, 0, 4, 4}}));       // the wider range first
    CHECK(bad({{8, 0, 4, 4}, {8, 2, 4, 4}}));       // overlapping ranges
    CHECK(bad({{8, 0, 4, 4}, {8, 4, 4, 4}, {16, 0, 4, 4}}));   // a range's lists apart
    CHECK(!bad({{8, 0, 4, 4}, {16, 0, 4, 4}, {8, 4, 4, 4}, {32, 0, 8, 8}}));
    CHECK(runtime::draft_table_error(DraftTable{.cards = 0}) != nullptr);
  }

  std::printf("draft_pass_test: PASS (%zu plans, %zu the same as the drafters' own rule)\n", plans, same);
  return 0;
}
