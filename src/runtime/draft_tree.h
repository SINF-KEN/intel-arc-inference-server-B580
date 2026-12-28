#pragma once
// Draft trees, for every drafter that proposes 16 candidates a row (DFlash 2, DSpine) and every model that verifies one:
// the tree of a round, the table its verify reads, the greedy acceptance along it and the rows its commit moves. Pure
// host code. A round is
//   tree_order   the nodes most likely to be kept, best first, from the drafter's log-probabilities
//   tree_of      the first n of them as a verify's rows (how many: server/tree_deal.h, by the round's cost)
//   tree_rows    the table the verify's kernels read
//   tree_accept  the greedy path; a sampled request's is server::accept_sampled_tree
//   path_moves   the kept path's rows to the places a chain of the same ids has
//
// A node is a path of candidate indices; its log-probability is the sum along the path of its rows' log-probabilities,
// each row's after its parent's candidate as the sender. Best first, ties: score, row, candidate index, then the path
// (tools/oracle/drafter_replay.py's heap order). So the first n nodes of an order are the order of n nodes. Rows: the
// walk's own chain first (rows 1..d at depth = row, the candidates the walk chose - a node in the tree has its parent
// there, so the chain's nodes are a prefix of it), then the rest as they were taken. A tree that is a chain is therefore
// the chain list exactly, and a kept chain moves no row.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

#include "runtime/control.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/tree_schedule.h"

namespace runtime {

struct DraftTree {
  uint32_t rows = 1;                 // the anchor and its nodes (<= 16)
  uint8_t parent[16] = {}, depth[16] = {}, cand[16] = {};   // row r's parent row, depth, candidate index in its row
  uint32_t id[16] = {};              // row r's draft id (row 0: the anchor)
  double logp[16] = {};              // row r's path log-probability (row 0: 0)
};

// log-softmax of a table row (16 scores) in double; a NaN score is never taken (-inf)
inline void draft_logsoftmax(const float* s, double* out) {
  double mx = -INFINITY;
  for (uint32_t c = 0; c < 16; ++c)
    if (!std::isnan(s[c])) mx = std::max(mx, double(s[c]));
  double sum = 0.0;
  for (uint32_t c = 0; c < 16; ++c)
    if (!std::isnan(s[c])) sum += std::exp(double(s[c]) - mx);
  const double l = mx + std::log(sum);
  for (uint32_t c = 0; c < 16; ++c) out[c] = std::isnan(s[c]) ? -INFINITY : double(s[c]) - l;
}

// row j's log-probabilities under sender s: the walk's scores over the row's rms (dflash_control.h, pair_rms), the
// logits of its normalised row
inline void draft_row_logp(const dflash::DFlashDraftOut& o, uint32_t j, uint32_t s, double* out) {
  float x[16];
  for (uint32_t c = 0; c < 16; ++c) x[c] = o.pair[j][s][c] / o.pair_rms[j];
  draft_logsoftmax(x, out);
}

// The nodes of a draft, best first: at most `nodes` of them, at most `depth` deep. Each is one candidate after its parent.
struct TreeOrder {
  struct Node {
    double score;                    // -log-probability of its path
    uint32_t j, c;                   // its row (depth - 1), its candidate index there
    std::array<uint8_t, 15> key;     // the path's candidate indices, [0, j] of them
    double logp() const { return -score; }
    bool operator<(const Node& b) const {   // the heap's order: smaller first
      if (score != b.score) return score < b.score;
      if (j != b.j) return j < b.j;
      if (c != b.c) return c < b.c;
      return std::memcmp(key.data(), b.key.data(), j + 1) < 0;
    }
  };
  std::vector<Node> nodes;
  // the odds that a node is kept, falling: what server::deal_by_cost takes
  std::vector<double> kept() const {
    std::vector<double> p;
    for (const Node& n : nodes) p.push_back(std::exp(n.logp()));
    return p;
  }
};

// `logp(j, s, id, out)`: the log-probabilities out[16] of row j's candidates after row j - 1's candidate s, whose id is
// `id` (row 0: s = 0, the anchor's id).
template <class RowLogp>
TreeOrder tree_order(const dflash::DFlashDraftOut& o, uint32_t nodes, uint32_t depth, RowLogp&& logp) {
  if (nodes < 1 || nodes > 15 || depth < 1 || depth > 15)
    throw std::invalid_argument("tree_order: 1..15 nodes, 1..15 deep");
  double lp[16];
  std::vector<TreeOrder::Node> heap;
  heap.reserve(size_t(16) * nodes);
  logp(0u, 0u, o.anchor, lp);
  for (uint32_t c = 0; c < 16; ++c) heap.push_back({-lp[c], 0, c, {uint8_t(c)}});
  TreeOrder t;
  while (!heap.empty() && t.nodes.size() < nodes) {
    const auto it = std::min_element(heap.begin(), heap.end());
    const TreeOrder::Node n = *it;
    *it = heap.back();
    heap.pop_back();
    if (n.score == INFINITY) break;   // only candidates that are never kept are left
    t.nodes.push_back(n);
    if (n.j + 1 >= depth || t.nodes.size() == nodes) continue;
    logp(n.j + 1, n.c, o.cand_row(n.j)[n.c], lp);
    for (uint32_t c = 0; c < 16; ++c) {
      TreeOrder::Node kid{n.score - lp[c], n.j + 1, c, n.key};
      kid.key[n.j + 1] = uint8_t(c);
      heap.push_back(kid);
    }
  }
  return t;
}

// The tree of an order's first `nodes` nodes.
inline DraftTree tree_of(const dflash::DFlashDraftOut& o, const TreeOrder& t, uint32_t nodes) {
  nodes = std::min(nodes, uint32_t(t.nodes.size()));
  const auto same = [](const TreeOrder::Node& n, const std::array<uint8_t, 15>& key, uint32_t len) {
    return n.j + 1 == len && std::memcmp(n.key.data(), key.data(), len) == 0;
  };
  std::vector<uint32_t> rows;   // the walk's chain first, then the rest in the order taken
  std::array<uint8_t, 15> chain{};
  for (uint32_t d = 0; d < 15 && rows.size() == d; ++d) {
    chain[d] = uint8_t(o.chosen_at(d));
    for (uint32_t i = 0; i < nodes && rows.size() == d; ++i)
      if (same(t.nodes[i], chain, d + 1)) rows.push_back(i);
  }
  for (uint32_t i = 0; i < nodes; ++i)
    if (std::ranges::find(rows, i) == rows.end()) rows.push_back(i);
  DraftTree out;
  out.id[0] = o.anchor;
  out.rows = nodes + 1;
  for (uint32_t r = 1; r < out.rows; ++r) {
    const TreeOrder::Node& n = t.nodes[rows[r - 1]];
    uint32_t p = 0;
    for (uint32_t q = 1; n.j > 0 && q < r && p == 0; ++q)
      if (same(t.nodes[rows[q - 1]], n.key, n.j)) p = q;
    if (n.j > 0 && p == 0) throw std::logic_error("tree_of: a node before its parent");
    out.parent[r] = uint8_t(p);
    out.depth[r] = uint8_t(n.j + 1);
    out.cand[r] = uint8_t(n.c);
    out.id[r] = o.cand_row(n.j)[n.c];
    out.logp[r] = n.logp();
  }
  return out;
}

// DSpine's tree: its rows from the draft's own table.
inline TreeOrder tree_order(const dflash::DFlashDraftOut& o, uint32_t nodes, uint32_t depth) {
  return tree_order(o, nodes, depth,
                    [&](uint32_t j, uint32_t s, uint32_t, double* out) { draft_row_logp(o, j, s, out); });
}
inline DraftTree draft_tree(const dflash::DFlashDraftOut& o, uint32_t nodes, uint32_t depth) {
  return tree_of(o, tree_order(o, nodes, depth), nodes);
}

// the drafter's expected ids a round: 1 + the nodes' path probabilities
inline double tree_expected(const DraftTree& t) {
  double e = 1.0;
  for (uint32_t r = 1; r < t.rows; ++r) e += std::exp(t.logp[r]);
  return e;
}

// the tree's description for the list (Control::tree): rows past the tree see the anchor and themselves, at depth 1,
// outside the GDN order; the committed path cleared
inline void tree_desc(TreeDesc& d, const DraftTree& t) {
  std::vector<uint8_t> parent;
  for (uint32_t r = 0; r < 16; ++r) {
    const bool in = r < t.rows;
    d.parent[r] = r == 0 ? 0 : in ? t.parent[r] : 0;
    d.depth[r] = r == 0 ? 0 : in ? t.depth[r] : 1;
    d.anc[r] = uint16_t((r == 0 ? 0 : in ? d.anc[t.parent[r]] : 1u) | (1u << r));
    if (r > 0 && in) parent.push_back(t.parent[r]);
    d.path[r] = 0;
  }
  const std::vector<TreeStep> steps = tree_schedule(parent);
  for (uint32_t i = 0; i < 16; ++i) {
    const bool in = i < steps.size();
    d.sched[i][0] = in ? steps[i].row : 0;
    d.sched[i][1] = in && steps[i].restore >= 0 ? uint8_t(steps[i].restore) : uint8_t(TREE_NONE);
    d.sched[i][2] = in && steps[i].save >= 0 ? uint8_t(steps[i].save) : uint8_t(TREE_NONE);
    d.sched[i][3] = 0;
  }
  d.rows = t.rows;
  d.path_n = 0;
}

// a chain of `rows` rows as a tree (parent r - 1): the chain list's own rows
inline DraftTree chain_tree(uint32_t rows) {
  DraftTree t;
  t.rows = rows;
  for (uint32_t r = 1; r < rows; ++r) {
    t.parent[r] = uint8_t(r - 1);
    t.depth[r] = uint8_t(r);
  }
  return t;
}

// The greedy acceptance along the tree: from the anchor, the child whose id is the target's pick after its parent's
// row, while there is one. `out` the list's argmax a row (Engine::verify_ids). Returns the path's rows (path[0] = 0);
// its last row's pick is the next id.
inline std::vector<uint8_t> tree_accept(const DraftTree& t, const uint32_t* out) {
  std::vector<uint8_t> path{0};
  for (;;) {
    const uint32_t want = out[path.back()];
    uint32_t next = 0;
    for (uint32_t r = path.back() + 1; r < t.rows && next == 0; ++r)
      if (t.parent[r] == path.back() && t.id[r] == want) next = r;
    if (next == 0) return path;
    path.push_back(uint8_t(next));
  }
}

// One verify row as a tree list's kernels read it: 32 bytes a list row, rows of several requests in one list.
struct TreeRow {
  uint8_t depth;     // the row's depth in its request's tree (the anchor, the pending id: 0): its position is anchor + depth
  uint8_t index;     // its place among its request's rows (0 the anchor): its K, V, ring row and taps are at anchor + index
  // A recurrent state's order, by step: the entry at place s says which row of the request the state visits at step s, the
  // saved state it takes first and where it is saved after (TREE_NONE: none; tree_schedule).
  uint8_t visit, restore, save;
  uint8_t zero[11];
  uint8_t path[16];  // [t]: the place of its ancestor at depth t, itself at `depth`; TREE_NONE past it
};
static_assert(sizeof(TreeRow) == 32 && offsetof(TreeRow, visit) == 2 && offsetof(TreeRow, path) == 16);

// The table's rows of one request whose row r is a child of row parent[r] < r (parent[0]: the anchor's, unused): at most
// 16. A row's ancestors come before it, so path[] ascends and `index` is the last place a row reads.
inline void tree_rows(std::span<const uint8_t> parent, TreeRow* out) {
  if (parent.empty() || parent.size() > 16) throw std::invalid_argument("tree_rows: 1..16 rows");
  const std::vector<TreeStep> steps = tree_schedule({parent.begin() + 1, parent.end()});   // refuses parent[r] >= r
  for (uint32_t r = 0; r < parent.size(); ++r) {
    TreeRow& t = out[r];
    std::memset(&t, 0, sizeof(t));
    std::memset(t.path, TREE_NONE, sizeof(t.path));
    if (r > 0) {
      t = out[parent[r]];
      ++t.depth;
    }
    t.index = uint8_t(r);
    t.path[t.depth] = uint8_t(r);
    if (t.depth > 0 && t.path[t.depth - 1] >= r) throw std::logic_error("tree_rows: an ancestor after its row");
    t.visit = steps[r].row;
    t.restore = steps[r].restore >= 0 ? uint8_t(steps[r].restore) : uint8_t(TREE_NONE);
    t.save = steps[r].save >= 0 ? uint8_t(steps[r].save) : uint8_t(TREE_NONE);
  }
}

// a chain's parents, for its rows in a list of trees
inline std::vector<uint8_t> chain_parents(uint32_t rows) {
  std::vector<uint8_t> p(rows);
  for (uint32_t r = 1; r < rows; ++r) p[r] = uint8_t(r - 1);
  return p;
}
// A list's rows past its last one, [n, rows): each an anchor alone. Kernels stop before them; one that reads a whole group
// of rows finds a valid one.
inline void tree_pad(TreeRow* t, uint32_t n, uint32_t rows) {
  const uint8_t one[1] = {0};
  for (; n < rows; ++n) tree_rows(one, t + n);
}

// whether rows with these parents are a chain (none: the rows of a chain)
inline bool is_chain(std::span<const uint8_t> parent) {
  for (uint32_t r = 1; r < parent.size(); ++r)
    if (parent[r] != r - 1) return false;
  return true;
}

// The kept path (path[0] = 0, path[d] the row at depth d) to the places a chain has its rows: f(i, d), the row of index i
// goes to index d. Depth ascends and a row is never before its depth, so in this order no copy lands on a row still to be
// read. A kept chain moves none.
template <class F>
void path_moves(std::span<const uint8_t> path, F&& f) {
  for (uint32_t d = 1; d < path.size(); ++d) {
    if (path[d] < d) throw std::logic_error("path_moves: a row before its depth");
    if (path[d] != d) f(uint32_t(path[d]), d);
  }
}

}  // namespace runtime
