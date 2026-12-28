#pragma once
// Draft trees against chains, for every engine's row test: the trees a list is filled with, and the walk of requests
// through lists of them. Each tree's kept path is the reference's own ids, its other rows are ids of the text from
// elsewhere. Every row must be, bit for bit, the plain step's (the kept path) or the last row of its own path verified as a
// chain; after the kept paths are committed every request's state must be the one chains of the same ids leave.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "check.h"
#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/pair_scores.h"

namespace tree_walks {

struct Tree {
  const char* name;
  std::vector<uint8_t> parent, keep;   // row r's parent; the rows a commit keeps, by depth
  uint32_t rows() const { return uint32_t(parent.size()); }
  uint32_t depth(uint32_t r) const { return r ? depth(parent[r]) + 1 : 0; }
};
inline const std::vector<Tree>& trees() {
  static const std::vector<Tree> t = {
      {"8 rows, 3 deep", {0, 0, 1, 0, 3, 4, 3, 2}, {0, 3, 4, 5}},
      {"12 rows, 6 deep", {0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, {0, 5, 6, 7, 8, 10, 11}},
      {"16 rows, 6 deep", {0, 0, 1, 2, 3, 4, 5, 0, 7, 8, 1, 10, 2, 12, 7, 14}, {0, 1, 10, 11}},
      {"15 seconds", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 13}},
      {"a chain", {0, 0, 1}, {0, 1}},
      {"4 rows, 2 deep", {0, 0, 0, 2}, {0, 2, 3}},
  };
  return t;
}

using Bytes = std::vector<uint8_t>;
struct Row {
  uint32_t id = 0;   // its argmax
  Bytes bits;        // what the test compares: a head input or a logits row
};
struct Run {
  uint32_t slot;
  std::vector<uint32_t> ids;
  std::vector<uint8_t> parent;
};
// What the walk asks of an engine.
struct Ops {
  std::function<void(uint32_t slot)> restore;   // the request at the prompt's end
  // a chain's rows from the request's position, not committed: the last row. The request stays where it stands
  std::function<Row(uint32_t slot, const std::vector<uint32_t>& ids)> chain;
  std::function<std::vector<Row>(const std::vector<Run>&)> step;   // one row step
  std::function<void(uint32_t slot, const std::vector<uint8_t>& path, uint32_t next)> commit;
  std::function<Bytes(uint32_t slot)> state;    // its state and caches, the drafter's too
};

// The reference: g[0] the pending id at the prompt's end, g[i + 1] plain step i's pick, step(i) its row.
struct Reference {
  const std::vector<uint32_t>& g;
  std::function<Bytes(uint32_t i)> row;
};

// Qwen3.8's saved state [delta-net states][conv ring][the drafter's ring]: of the conv ring's rows only the three before
// position `pos` are read again; the others hold rejected rows, which a chain's walk does not write. They are cleared.
inline void clear_stale_ring(Bytes& state, const model::ModelDesc& d, uint32_t pos) {
  constexpr uint32_t kRing = runtime::PersistentDims::kConvRing;
  constexpr size_t kD = model::Qwen35::kGdnHeadDim;
  const size_t row = size_t(d.gdn_conv_dim()) * 2, ring = size_t(d.gdn_layers) * d.gdn_v_heads * kD * kD * 4;
  CHECK(state.size() >= ring + size_t(d.gdn_layers) * kRing * row);
  for (uint32_t g = 0; g < d.gdn_layers; ++g)
    for (uint32_t r = 0; r < kRing; ++r)
      if (r != (pos - 1) % kRing && r != (pos - 2) % kRing && r != (pos - 3) % kRing)
        std::memset(state.data() + ring + (size_t(g) * kRing + r) * row, 0, row);
}

// The drafter's candidates scored on the host after the walk's own senders: the kernel's scores up to fp32 rounding.
inline uint32_t check_pairs(const std::string& what, const runtime::dflash::DFlashDraftOut& o,
                            const runtime::dflash::PairView& v, uint32_t k) {
  CHECK(v.pred != nullptr);
  uint32_t bad = 0;
  for (uint32_t j = 0; j < k; ++j) {
    float s[runtime::dflash::DFlashDraftOut::kTopK];
    runtime::dflash::pair_row(v, o, j, j ? o.id(j - 1) : o.anchor, s);
    for (uint32_t c = 0; c < runtime::dflash::DFlashDraftOut::kTopK; ++c)
      bad += !(std::fabs(s[c] - o.scores_row(j)[c]) <= 1e-3f * (1.0f + std::fabs(s[c])));
  }
  std::printf("  %-34s %u drafts scored after their senders: %s\n", what.c_str(), k, bad ? "DIFFER" : "the kernel's scores");
  return bad;
}

// Lists of trees() by index, list l's i-th tree request i's; a request not in a list waits. Returns the failures.
inline uint32_t walk(const std::string& what, const Ops& ops, const Reference& ref, uint32_t max_rows,
                     const std::vector<std::vector<uint32_t>>& lists, uint32_t seed = 1) {
  uint32_t requests = 0, bad = 0, rows = 0, done = 0;
  for (const auto& l : lists) requests = std::max(requests, uint32_t(l.size()));
  std::vector<uint32_t> at(requests, 0);   // each request's place in the reference
  for (uint32_t q = 0; q < requests; ++q) ops.restore(q);
  const auto fail = [&](const std::string& why) {
    if (++bad <= 4) std::fprintf(stderr, "FAIL %s: %s\n", what.c_str(), why.c_str());
  };
  for (const auto& l : lists) {
    uint32_t total = 0;
    for (uint32_t t : l) total += trees()[t].rows();
    if (total > max_rows) continue;
    std::vector<Run> runs;
    std::vector<Row> want;
    for (uint32_t q = 0; q < l.size(); ++q) {
      const Tree& t = trees()[l[q]];
      CHECK(at[q] + t.keep.size() < ref.g.size());
      Run run{q, std::vector<uint32_t>(t.rows()), t.parent};
      for (uint32_t r = 0; r < t.rows(); ++r) {
        const uint32_t d = t.depth(r);
        const bool kept = std::ranges::find(t.keep, r) != t.keep.end();
        run.ids[r] = kept ? ref.g[at[q] + d] : ref.g[1 + (size_t(at[q]) * 7 + r * 13 + seed) % (ref.g.size() - 1)];
        if (kept) {
          want.push_back({ref.g[at[q] + d + 1], ref.row(at[q] + d)});
          continue;
        }
        std::vector<uint32_t> path;
        for (uint32_t x = r;; x = t.parent[x]) {
          path.insert(path.begin(), run.ids[x]);
          if (x == 0) break;
        }
        want.push_back(ops.chain(q, path));
      }
      runs.push_back(std::move(run));
    }
    const std::vector<Row> got = ops.step(runs);
    CHECK_EQ(got.size(), want.size());
    uint32_t at_row = 0;
    for (uint32_t q = 0; q < l.size(); ++q) {
      const Tree& t = trees()[l[q]];
      for (uint32_t r = 0; r < t.rows(); ++r, ++at_row, ++rows)
        if (got[at_row].id != want[at_row].id || got[at_row].bits != want[at_row].bits)
          fail(std::string(t.name) + " of request " + std::to_string(q) + ", row " + std::to_string(r) + " (list row " +
               std::to_string(at_row) + " of " + std::to_string(total) + "): " +
               (got[at_row].id != want[at_row].id ? "another id" : "the same id, other bits"));
    }
    for (uint32_t q = 0; q < l.size(); ++q) {
      const Tree& t = trees()[l[q]];
      at[q] += uint32_t(t.keep.size());
      ops.commit(q, t.keep, ref.g[at[q]]);
    }
    ++done;
  }
  std::vector<Bytes> state;
  for (uint32_t q = 0; q < requests; ++q) state.push_back(ops.state(q));
  // the same ids by chains of the same lengths
  std::fill(at.begin(), at.end(), 0);
  for (uint32_t q = 0; q < requests; ++q) ops.restore(q);
  for (const auto& l : lists) {
    uint32_t total = 0;
    for (uint32_t t : l) total += trees()[t].rows();
    if (total > max_rows) continue;
    std::vector<Run> runs;
    for (uint32_t q = 0; q < l.size(); ++q) {
      const uint32_t n = uint32_t(trees()[l[q]].keep.size());
      runs.push_back({q, {ref.g.begin() + at[q], ref.g.begin() + at[q] + n}, {}});
    }
    (void)ops.step(runs);
    for (uint32_t q = 0; q < l.size(); ++q) {
      const uint32_t n = uint32_t(trees()[l[q]].keep.size());
      std::vector<uint8_t> path(n);
      for (uint32_t d = 0; d < n; ++d) path[d] = uint8_t(d);
      at[q] += n;
      ops.commit(q, path, ref.g[at[q]]);
    }
  }
  for (uint32_t q = 0; q < requests; ++q)
    if (ops.state(q) != state[q]) fail("request " + std::to_string(q) + "'s state after the kept paths is not the chains'");
  std::printf("  %-34s %u lists of trees, %u rows: %s\n", what.c_str(), done, rows,
              bad ? "DIFFER" : "every row and state bitwise the chains'");
  return bad;
}

// What a pool of `slots` requests is walked through: one request in lists of its own, then several together, a chain
// beside a tree, and both halves of 32 rows.
inline std::vector<std::vector<uint32_t>> lone_lists() { return {{0}, {5}, {1}, {2}, {3}, {0}}; }
inline std::vector<std::vector<uint32_t>> shared_lists(uint32_t slots) {
  std::vector<std::vector<uint32_t>> l = {{5, 5}, {0, 4}, {4, 1}, {1, 0}, {2, 3}, {3, 1}};
  if (slots >= 4) l.insert(l.end(), {{0, 0, 0, 0}, {4, 1, 4, 1}, {2, 4, 5, 0}});
  if (slots >= 8) l.push_back({5, 5, 5, 5, 5, 5, 5, 5});
  return l;
}

}  // namespace tree_walks
