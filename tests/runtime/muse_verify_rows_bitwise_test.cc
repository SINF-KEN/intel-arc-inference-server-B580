// Bitwise verify-rows test for Muse Glimmer 1.5 (runtime::muse::MuseEngine and MuseTpEngine):
//   muse_verify_rows_bitwise_test <snapshot> <prompts-dir> [--tp] [--seqs N] [--draft <snapshot> [--trees]]
//   muse_verify_rows_bitwise_test <snapshot> <prompts-dir> --time <depth>[,<depth>...] [--draft <snapshot>] [--tp]
//   muse_verify_rows_bitwise_test <snapshot> <prompts-dir> --draft-pass --seqs N --draft <snapshot> [--tp]
//
// A verify row's bits do not depend on the list that computes it. After a prompt pass over a prefix, the next
// positions are computed three ways and compared bit for bit (every row's soft-capped fp32 logits, and the
// persistent state after the walk byte for byte):
//   - the plain one-row step, the reference;
//   - one request's lists of 2, 4, 8 and 16 rows, full and part-filled (3, 5, 11, 13 rows);
//   - with --seqs 2 or more, several requests' lists: rows of two requests at different depths in one list, in every
//     list size.
// Prefixes: the three short golden prompts from position 0, then about 600, 1,100, 2,100, 4,200 and 9,000 positions,
// 2,032 (rows across the 2,048-position sliding window), 8,180 (rows across the ring's end) and 16,372 (rows on both
// sides of 16,384 keys, where a global layer's key blocks grow past 128 keys).
// --draft in a build with the draft trees' kernels: each row of a tree against the plain step's row (the kept path) or
// the last row of its own path as a chain, and the state after the path's commit against the plain steps'; one request
// from the prefixes and from 2,040 (a tree whose rows are stored past the page's end, its path before it), and with
// several requests a tree beside a chain and two trees, on both halves of a 32-row list. --trees: these alone.
// --draft: the drafter attached; the persistent state then holds its cache, which the lists' commits fill. With several
// requests also one draft pass over their blocks against each request's own, a linear's 32 rows in one launch and in two.
// --tp: both cards (`--parallel tp`). Exits 77 (SKIP) when the snapshot is absent or --tp finds no two cards.
//
// --time compares nothing: after a prompt pass to each depth it times a verify list and its commit at 1, 2, 4, 8 and
// 16 rows (and with --draft a 15-row draft), 9 rounds interleaved, and prints the medians in units of the one-row
// list as server::MtpCost's muse_stepped_cost(r2, r4, r8, r16, rd) rows (src/server/adaptive_k.cc).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_tp_engine.h"

namespace {

using RowRun = runtime::muse::MuseEngine::RowRun;

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<uint32_t> ids;
  uint32_t id = 0;
  while (f >> id) ids.push_back(id);
  return ids;
}

// `n` ids of `src`, repeated from its second id on when it is shorter (the first is the start token).
std::vector<uint32_t> take(const std::vector<uint32_t>& src, size_t n) {
  std::vector<uint32_t> out(src.begin(), src.begin() + std::min(n, src.size()));
  while (out.size() < n) out.push_back(src[1 + (out.size() - 1) % (src.size() - 1)]);
  return out;
}

bool same_row(const std::string& what, uint32_t pos, const float* ref, const float* got, uint32_t vocab) {
  if (std::memcmp(ref, got, size_t(vocab) * sizeof(float)) == 0) return true;
  float max_abs = 0.0f;
  size_t n_diff = 0, first_i = 0;
  for (uint32_t j = 0; j < vocab; ++j) {
    if (std::memcmp(&ref[j], &got[j], sizeof(float)) != 0) {
      if (n_diff == 0) first_i = j;
      ++n_diff;
      max_abs = std::max(max_abs, std::fabs(ref[j] - got[j]));
    }
  }
  std::fprintf(stderr, "FAIL %s pos=%u: %zu/%u logits differ (first=%zu: %.9g vs %.9g, max_abs=%.9g)\n", what.c_str(),
               pos, n_diff, vocab, first_i, ref[first_i], got[first_i], max_abs);
  return false;
}

struct Saved {
  std::vector<uint8_t> state, kv;
  bool operator==(const Saved&) const = default;
};

template <class Engine>
Saved save(Engine& eng) {
  Saved s{std::vector<uint8_t>(eng.state_bytes()), std::vector<uint8_t>(eng.kv_bytes(eng.position()))};
  eng.save_state(s.state.data());
  eng.save_kv(0, eng.position(), s.kv.data());
  return s;
}

// Which rows of two saved states differ: a sliding layer's window, the drafter's rings, a global layer's K, V and scales.
template <class Engine>
void where(Engine& eng, const Saved& got, const Saved& want) {
  const auto& d = eng.desc();
  constexpr uint32_t kDraftLayers = 5, kDraftRing = 2048;
  const uint32_t cards = std::is_same_v<Engine, runtime::muse::MuseTpEngine> ? 2 : 1, pos = eng.position();
  const uint32_t kv_n = d.kv_heads * d.head_dim / cards;
  const auto rows = [&](const std::string& what, const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, size_t at,
                        uint32_t n, size_t row, uint32_t first) {
    uint32_t bad = 0, lo = 0, hi = 0;
    for (uint32_t r = 0; r < n; ++r)
      if (std::memcmp(&a[at + r * row], &b[at + r * row], row) != 0) {
        if (!bad++) lo = r;
        hi = r;
      }
    if (bad) std::fprintf(stderr, "    %s: %u rows differ, %u to %u\n", what.c_str(), bad, first + lo, first + hi);
  };
  size_t at = 0;
  for (uint32_t c = 0; c < cards; ++c)
    for (uint32_t l = 0; l < d.layers; ++l)
      for (const char* t : {"K", "V"}) {
        if (!d.is_sliding(l)) continue;
        rows("card " + std::to_string(c) + " layer " + std::to_string(l) + " " + t + ", window row", got.state, want.state, at,
             runtime::muse::kRingKeep, size_t(kv_n) * 2, 0);
        at += size_t(runtime::muse::kRingKeep) * kv_n * 2;
      }
  if (at < got.state.size()) {
    const size_t each = (got.state.size() - at) / (cards * 2 * kDraftLayers);
    CHECK(each * cards * 2 * kDraftLayers == got.state.size() - at && each % kDraftRing == 0);
    for (uint32_t c = 0; c < cards; ++c)
      for (const char* t : {"K", "V"})
        for (uint32_t l = 0; l < kDraftLayers; ++l, at += each)
          rows("card " + std::to_string(c) + " drafter layer " + std::to_string(l) + " " + t + ", ring row", got.state,
               want.state, at, kDraftRing, each / kDraftRing, 0);
  }
  at = 0;
  const uint32_t heads = d.kv_heads / cards;
  for (uint32_t c = 0; c < cards; ++c)
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (d.is_sliding(l)) continue;
      for (const auto& [t, row] : {std::pair{"K", size_t(heads) * 64}, {"V", size_t(heads) * 64}, {"scales", size_t(heads) * 32}}) {
        rows("card " + std::to_string(c) + " layer " + std::to_string(l) + " " + t + ", position", got.kv, want.kv, at, pos, row, 0);
        at += pos * row;
      }
    }
}

template <class Engine>
void start(Engine& eng, uint32_t slot, const std::vector<uint32_t>& seq, uint32_t prefix_len) {
  eng.select_slot(slot);
  eng.reset();
  if (prefix_len) (void)eng.prefill(std::vector<uint32_t>(seq.begin(), seq.begin() + prefix_len));
}

// The plain step's logits of seq[prefix_len ..) on `slot`, and the state it leaves.
template <class Engine>
std::vector<float> reference(Engine& eng, uint32_t slot, const std::vector<uint32_t>& seq, uint32_t prefix_len,
                             Saved& state) {
  const uint32_t vocab = eng.desc().vocab, n = uint32_t(seq.size()) - prefix_len;
  start(eng, slot, seq, prefix_len);
  std::vector<float> ref(size_t(n) * vocab);
  for (uint32_t i = 0; i < n; ++i) {
    (void)eng.step(seq[prefix_len + i], prefix_len + i);
    eng.read_logits({ref.data() + size_t(i) * vocab, vocab});
  }
  state = save(eng);
  return ref;
}

// One request's lists: every list size, full, then part-filled lists.
template <class Engine>
size_t check_one_request(Engine& eng, const std::string& name, const std::vector<uint32_t>& seq, uint32_t prefix_len) {
  const uint32_t vocab = eng.desc().vocab, n_check = uint32_t(seq.size()) - prefix_len;
  Saved ref_state;
  const std::vector<float> ref = reference(eng, 0, seq, prefix_len, ref_state);
  size_t bad = 0;
  auto walk = [&](const std::string& what, const std::vector<uint32_t>& sizes) {
    start(eng, 0, seq, prefix_len);
    std::vector<float> got;
    uint32_t off = 0;
    for (size_t k = 0; off < n_check; ++k) {
      const uint32_t rows = std::min(sizes[k % sizes.size()], n_check - off);
      eng.verify(std::vector<uint32_t>(seq.begin() + prefix_len + off, seq.begin() + prefix_len + off + rows), got);
      for (uint32_t r = 0; r < rows; ++r)
        if (!same_row(name + " " + what + " rows=" + std::to_string(rows), prefix_len + off + r,
                      ref.data() + size_t(off + r) * vocab, got.data() + size_t(r) * vocab, vocab))
          ++bad;
      off += rows;
    }
    CHECK_EQ(eng.position(), uint32_t(seq.size()));
    if (const Saved got_state = save(eng); !(got_state == ref_state)) {
      std::fprintf(stderr, "FAIL %s %s: the state after the walk differs from the plain step's\n", name.c_str(),
                   what.c_str());
      where(eng, got_state, ref_state);
      ++bad;
    }
  };
  for (uint32_t M : {2u, 4u, 8u, 16u}) walk("lists of " + std::to_string(M), {M});
  walk("part-filled lists", {3u, 5u, 11u, 13u});
  std::printf("  [%s] %-12s one request, %u rows from pos %u: lists of 2, 4, 8, 16 and part-filled\n",
              bad ? "FAIL" : "PASS", name.c_str(), n_check, prefix_len);
  return bad;
}

// Several requests' lists: slot 0 after `prefix0` of seq0 and slot 1 after `prefix1` of seq1, their rows in one list.
template <class Engine>
size_t check_two_requests(Engine& eng, const std::string& name, const std::vector<uint32_t>& seq0, uint32_t prefix0,
                          const std::vector<uint32_t>& seq1, uint32_t prefix1) {
  const uint32_t vocab = eng.desc().vocab;
  // rows of slot 0 and of slot 1 in each list: 2, 4, 4, 8, 8, 16, 16, 16 rows a list, then the 32-row list where the
  // engine takes one (17, 24, 31 and 32 of its rows; a request's rows in both halves)
  std::vector<std::array<uint32_t, 2>> mix = {{1, 1}, {1, 3}, {3, 1}, {5, 3}, {2, 6}, {8, 8}, {15, 1}, {1, 15}};
  if (eng.max_rows() > 16) mix.insert(mix.end(), {{12, 5}, {8, 16}, {15, 16}, {16, 16}});
  uint32_t need[2] = {0, 0};
  for (const auto& m : mix) {
    need[0] += m[0];
    need[1] += m[1];
  }
  CHECK(seq0.size() >= prefix0 + need[0] && seq1.size() >= prefix1 + need[1]);
  const std::vector<uint32_t> s0(seq0.begin(), seq0.begin() + prefix0 + need[0]);
  const std::vector<uint32_t> s1(seq1.begin(), seq1.begin() + prefix1 + need[1]);
  Saved ref_state[2];
  const std::vector<float> ref0 = reference(eng, 0, s0, prefix0, ref_state[0]);
  const std::vector<float> ref1 = reference(eng, 1, s1, prefix1, ref_state[1]);

  start(eng, 0, s0, prefix0);
  start(eng, 1, s1, prefix1);
  size_t bad = 0;
  uint32_t off0 = 0, off1 = 0;
  std::vector<float> got;
  for (const auto& m : mix) {
    const std::vector<uint32_t> ids0(s0.begin() + prefix0 + off0, s0.begin() + prefix0 + off0 + m[0]);
    const std::vector<uint32_t> ids1(s1.begin() + prefix1 + off1, s1.begin() + prefix1 + off1 + m[1]);
    (void)eng.verify_rows({RowRun{0, ids0}, RowRun{1, ids1}}, &got);
    const std::string what = name + " two requests " + std::to_string(m[0]) + "+" + std::to_string(m[1]);
    for (uint32_t r = 0; r < m[0]; ++r)
      if (!same_row(what + " slot 0", prefix0 + off0 + r, ref0.data() + size_t(off0 + r) * vocab,
                    got.data() + size_t(r) * vocab, vocab))
        ++bad;
    for (uint32_t r = 0; r < m[1]; ++r)
      if (!same_row(what + " slot 1", prefix1 + off1 + r, ref1.data() + size_t(off1 + r) * vocab,
                    got.data() + size_t(m[0] + r) * vocab, vocab))
        ++bad;
    eng.commit_rows({{0, m[0], 0}, {1, m[1], m[0]}});
    off0 += m[0];
    off1 += m[1];
  }
  for (uint32_t s = 0; s < 2; ++s) {
    eng.select_slot(s);
    if (!(save(eng) == ref_state[s])) {
      std::fprintf(stderr, "FAIL %s two requests: slot %u's state differs from the plain step's\n", name.c_str(), s);
      ++bad;
    }
  }
  eng.select_slot(0);
  std::printf("  [%s] %-12s two requests in one list, from pos %u and %u: %zu lists of 2 to %u rows\n",
              bad ? "FAIL" : "PASS", name.c_str(), prefix0, prefix1, mix.size(), eng.max_rows());
  return bad;
}

// A draft tree and the path a commit keeps of it.
struct TestTree {
  const char* name;
  std::vector<uint8_t> parent, keep;
};
const std::vector<TestTree>& test_trees() {
  static const std::vector<TestTree> t = {
      {"8 rows, 3 deep", {0, 0, 1, 0, 3, 4, 3, 2}, {0, 3, 4, 5}},
      {"12 rows, 6 deep", {0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, {0, 5, 6, 7, 8, 10, 11}},
      {"16 rows, 6 deep", {0, 0, 1, 2, 3, 4, 5, 0, 7, 8, 1, 10, 2, 12, 7, 14}, {0, 1, 10, 11}},
      {"15 seconds", {0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0}, {0, 13}},
      {"a chain", {0, 0, 1}, {0, 1}},
      {"4 rows, 2 deep", {0, 0, 0, 2}, {0, 2, 3}},
  };
  return t;
}

// Request `slot` at `pos`, walked through trees whose kept paths are seq[pos ..): its rows for a list, the logits each
// must have, and its commit.
template <class Engine>
struct TreeWalk {
  Engine& eng;
  uint32_t slot;
  const std::vector<uint32_t>& seq;
  const std::vector<float>& ref;   // the plain step's rows of seq[prefix ..)
  uint32_t prefix, pos;
  std::vector<uint32_t> ids = {};
  std::vector<float> want = {};

  uint32_t depth(const TestTree& t, uint32_t r) const { return r ? depth(t, t.parent[r]) + 1 : 0; }
  // the tree's ids and each row's logits: a row off the kept path runs as the last row of its path's chain
  RowRun rows(const TestTree& t) {
    const uint32_t vocab = eng.desc().vocab, n = uint32_t(t.parent.size());
    ids.assign(n, 0);
    want.resize(size_t(n) * vocab);
    eng.select_slot(slot);
    for (uint32_t r = 0; r < n; ++r) {
      const uint32_t d = depth(t, r);
      const bool kept = std::ranges::find(t.keep, r) != t.keep.end();
      ids[r] = kept ? seq[pos + d] : seq[1 + (size_t(pos) * 7 + r * 13) % (seq.size() - 1)];
      if (kept) {
        std::memcpy(&want[size_t(r) * vocab], &ref[size_t(pos - prefix + d) * vocab], size_t(vocab) * 4);
        continue;
      }
      std::vector<uint32_t> path;
      for (uint32_t at = r;; at = t.parent[at]) {
        path.insert(path.begin(), ids[at]);
        if (at == 0) break;
      }
      std::vector<float> got;
      (void)eng.verify_rows({RowRun{slot, path}}, &got);
      std::memcpy(&want[size_t(r) * vocab], &got[size_t(d) * vocab], size_t(vocab) * 4);
    }
    return {slot, ids, t.parent};
  }
  size_t check(const std::string& what, const TestTree& t, const float* got) const {
    size_t bad = 0;
    for (uint32_t r = 0; r < t.parent.size(); ++r)
      bad += !same_row(what + ", " + t.name + ", row " + std::to_string(r), pos + depth(t, r),
                       &want[size_t(r) * eng.desc().vocab], got + size_t(r) * eng.desc().vocab, eng.desc().vocab);
    return bad;
  }
  typename Engine::CommitRun kept(const TestTree& t, uint32_t row_off) {
    pos += uint32_t(t.keep.size());
    return {slot, uint32_t(t.keep.size()), row_off, t.keep};
  }
};

// `pairs` empty: request 0 through every tree in turn; else requests 0 and 1 with trees pairs[i] in one list.
template <class Engine>
size_t check_trees(Engine& eng, const std::vector<uint32_t>& ids, uint32_t prefix,
                   const std::vector<std::array<uint32_t, 2>>& pairs) {
  const auto& trees = test_trees();
  const uint32_t n = pairs.empty() ? 1 : 2, prefixes[2] = {prefix, prefix < 2000 ? 3000u : 610u};
  std::vector<uint32_t> seq[2];
  std::vector<float> ref[2];
  Saved want[2];
  for (uint32_t s = 0; s < n; ++s) {
    size_t len = 0;
    if (pairs.empty()) for (const TestTree& t : trees) len += t.keep.size();
    for (const auto& p : pairs) len += trees[p[s]].keep.size();
    seq[s] = take(ids, prefixes[s] + len);
    ref[s] = reference(eng, s, seq[s], prefixes[s], want[s]);
  }
  std::vector<TreeWalk<Engine>> walk;
  for (uint32_t s = 0; s < n; ++s) {
    start(eng, s, seq[s], prefixes[s]);
    walk.push_back({eng, s, seq[s], ref[s], prefixes[s], prefixes[s]});
  }
  size_t bad = 0, lists = 0;
  const std::string what = "trees from pos " + std::to_string(prefix);
  std::vector<float> got;
  for (size_t i = 0; i < (pairs.empty() ? trees.size() : pairs.size()); ++i) {
    const TestTree* t[2] = {&trees[pairs.empty() ? i : pairs[i][0]], pairs.empty() ? nullptr : &trees[pairs[i][1]]};
    uint32_t rows = 0;
    for (uint32_t s = 0; s < n; ++s) rows += uint32_t(t[s]->parent.size());
    CHECK(rows <= eng.max_rows());
    std::vector<RowRun> runs;
    for (uint32_t s = 0; s < n; ++s) runs.push_back(walk[s].rows(*t[s]));
    (void)eng.verify_rows(runs, &got);
    std::vector<typename Engine::CommitRun> commits;
    uint32_t off = 0;
    for (uint32_t s = 0; s < n; ++s) {
      bad += walk[s].check(what, *t[s], got.data() + size_t(off) * eng.desc().vocab);
      commits.push_back(walk[s].kept(*t[s], off));
      off += uint32_t(t[s]->parent.size());
    }
    eng.commit_rows(commits);
    ++lists;
  }
  for (uint32_t s = 0; s < n; ++s) {
    eng.select_slot(s);
    if (const Saved got_state = save(eng); !(got_state == want[s])) {
      std::fprintf(stderr, "FAIL %s: request %u's state after the kept paths differs from the plain step's\n", what.c_str(), s);
      where(eng, got_state, want[s]);
      ++bad;
    }
  }
  eng.select_slot(0);
  std::printf("  [%s] %s: %zu lists, %u request%s\n", bad ? "FAIL" : "PASS", what.c_str(), lists, n, n == 1 ? "" : "s");
  return bad;
}

// One draft pass over several requests against each request's own pass: the ids, the candidates and their scores, and
// the selector's projection of the block's rows, which scores a draft tree's candidates after any sender (where the
// target keeps it), greedy and sampled, from two requests to all of them, in the 16-row and the 32-row list.
template <class Engine>
size_t check_draft_rows(Engine& eng, const std::vector<uint32_t>& ids, uint32_t seqs) {
  using DraftRun = typename Engine::DraftRun;
  using Out = runtime::dflash::DFlashDraftOut;
  const uint32_t depths[] = {610, 40, 2300, 1030, 3000, 77, 2047, 900, 333, 1500, 64, 2800, 1111, 2048, 190, 700};
  std::vector<uint32_t> head;
  for (uint32_t s = 0; s < seqs; ++s) {
    eng.select_slot(s);
    eng.reset();
    head.push_back(eng.prefill(take(ids, depths[s])));
  }
  // each mix: the requests' drafts, request 0 first (0: it does not draft)
  const std::vector<std::vector<uint32_t>> mixes = {{7, 7}, {3, 3, 3, 3}, {0, 5, 1, 0, 2, 3}, {0, 0, 7, 0, 0, 0, 0, 7},
                                                    {3, 3, 3, 3, 3, 3, 3, 3}, {7, 7, 7}, {1, 1, 1, 1, 1, 1, 1, 1},
                                                    {5, 2, 6, 1, 4, 0, 2},
                                                    // more than eight requests: one draft each, blocks of two depths
                                                    // in one pass, requests that do not draft between them
                                                    {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                    {2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1},
                                                    {3, 3, 3, 3, 2, 2, 2, 1, 1},
                                                    {0, 1, 0, 2, 1, 0, 3, 1, 1, 0, 2, 1, 0, 1, 2, 1},
                                                    {3, 3, 2, 2, 1, 3, 3, 2, 2, 1}};
  size_t bad = 0, passes = 0;
  // one request's own list at the split the pass over several takes (MuseDFlash::down_split): the same bits then
  runtime::muse::MuseDFlash::down_split_fixed(runtime::muse::MuseDFlash::down_split(true));
  for (const auto& mix : mixes)
    for (const float t : {0.0f, 0.7f}) {
      if (mix.size() > seqs) continue;
      std::vector<DraftRun> runs;
      std::vector<Out> alone;
      std::vector<std::vector<float>> alone_hid;   // rows 0..k of each request's own pass
      std::vector<uint32_t> ks;
      for (uint32_t s = 0; s < mix.size(); ++s) {
        if (mix[s] == 0) continue;
        runs.push_back({s, head[s], mix[s], t, 0x1234567890ull + s});
        ks.push_back(mix[s]);
        eng.select_slot(s);
        alone.push_back(eng.propose(head[s], mix[s], t, 0x1234567890ull + s));
        const runtime::dflash::PairView v = eng.draft_pairs();
        alone_hid.push_back(v.hid ? std::vector<float>(v.hid, v.hid + size_t(mix[s] + 1) * v.rank) : std::vector<float>{});
      }
      if (eng.draft_pass_rows(ks) == 0) continue;   // the build holds no list for it: a pass a request
      // the pass with a linear's 32 rows in one launch where the build holds that, and in two launches of 16
      for (const uint32_t most : {runtime::muse::kRowsMost, runtime::muse::kDflashM}) {
        runtime::muse::MuseDFlash::linear_rows_most(most);
        eng.draft_rows(runs);
        ++passes;
        for (size_t i = 0; i < runs.size(); ++i) {
          const Out &a = alone[i], &b = eng.slot_draft(runs[i].slot);
          bool ok = a.k == b.k && a.anchor == b.anchor && a.pos == b.pos;
          for (uint32_t j = 0; j < runs[i].k; ++j)
            ok = ok && a.id(j) == b.id(j) && std::memcmp(a.cand_row(j), b.cand_row(j), 64) == 0 &&
                 std::memcmp(a.unary_row(j), b.unary_row(j), 64) == 0 &&
                 std::memcmp(a.scores_row(j), b.scores_row(j), 64) == 0;
          if (!alone_hid[i].empty())
            ok = ok && std::memcmp(alone_hid[i].data(), eng.slot_pairs(runs[i].slot).hid, alone_hid[i].size() * 4) == 0;
          if (!ok) {
            std::fprintf(stderr, "FAIL draft pass %zu, temperature %.1f, a linear's launch up to %u rows: request %u's %u "
                                 "drafts are not its own pass's\n", passes, double(t), most, runs[i].slot, runs[i].k);
            ++bad;
          }
        }
      }
      runtime::muse::MuseDFlash::linear_rows_most(runtime::muse::kRowsMost);
    }
  runtime::muse::MuseDFlash::down_split_fixed(0);
  eng.select_slot(0);
  std::printf("  [%s] %zu draft passes over 2 to %u requests: each request's drafts its own pass's\n",
              bad ? "FAIL" : "PASS", passes, seqs);
  return bad;
}

template <class Engine>
size_t run_all(Engine& eng, const std::string& pdir, uint32_t seqs, bool trees_only) {
  size_t bad = 0;
  constexpr uint32_t kRows = 48;
  const std::vector<uint32_t> agentic = read_ids(pdir + "/muse_agentic.ids");
  if (eng.has_drafter() && eng.takes_trees(8) && eng.takes_trees(16)) {
    bad += check_one_request(eng, "chains", take(agentic, 600 + kRows), 600);   // beside the drafter, its rings too
    if (bad && trees_only) return bad;
    for (uint32_t prefix : {600u, 2032u, 2040u, 8180u, 16372u}) {
      bad += check_trees(eng, agentic, prefix, {});
      if (bad && trees_only) return bad;   // the first place that differs is named
      if (seqs < 2) continue;
      std::vector<std::array<uint32_t, 2>> pairs = {{0, 4}, {4, 1}};
      if (eng.max_rows() > 16) pairs.insert(pairs.end(), {{1, 0}, {2, 3}, {3, 1}});
      bad += check_trees(eng, agentic, prefix, pairs);
    }
  } else {
    std::printf("  draft trees: not checked (--draft and a build with their kernels)\n");
    bad += trees_only;
  }
  if (trees_only) return bad;
  for (const char* name : {"prose", "code", "cjk"})
    bad += check_one_request(eng, name, take(read_ids(pdir + "/muse_" + name + ".ids"), 256), 0);
  const std::vector<uint32_t> other = read_ids(pdir + "/muse_long.ids");
  if (seqs > 1 && eng.has_drafter()) bad += check_draft_rows(eng, agentic, std::min(seqs, 16u));
  const std::vector<uint32_t> prefixes = {600, 1100, 2032, 2100, 4200, 8180, 9000, 16372};
  for (uint32_t prefix : prefixes) {
    const std::string name = "prefix_" + std::to_string(prefix);
    const std::vector<uint32_t> seq = take(agentic, prefix + kRows);
    bad += check_one_request(eng, name, seq, prefix);
    // the other request sits at another depth: near 600 positions, or deep when this one is shallow
    if (seqs > 1) bad += check_two_requests(eng, name, take(agentic, prefix + 2 * kRows), prefix, other, prefix < 2000 ? 3000 : 610);
  }
  return bad;
}

// --time: the cost of a verify list of 1, 2, 4, 8 and 16 rows with its commit, and of a 15-row draft, at each depth.
template <class Engine>
void time_lists(Engine& eng, const std::vector<uint32_t>& ids, const std::vector<uint32_t>& depths) {
  constexpr uint32_t kRounds = 9, kSizes[] = {1, 2, 4, 8, 16};
  for (uint32_t depth : depths) {
    eng.reset();
    uint32_t head = eng.prefill(take(ids, depth));
    std::vector<double> ms[6];
    for (uint32_t round = 0; round < kRounds + 1; ++round) {   // the first round warms the lists up
      for (uint32_t i = 0; i < 6; ++i) {
        const auto t0 = std::chrono::steady_clock::now();
        if (i < 5) {
          const std::vector<uint32_t> out = eng.verify_spec_greedy(std::vector<uint32_t>(kSizes[i], head));
          eng.commit_spec(kSizes[i]);
          head = out.back();
        } else if (eng.has_drafter()) {
          (void)eng.propose(head, 15);
        }
        const std::chrono::duration<double, std::milli> took = std::chrono::steady_clock::now() - t0;
        if (round) ms[i].push_back(took.count());
      }
    }
    double med[6];
    for (uint32_t i = 0; i < 6; ++i) {
      std::sort(ms[i].begin(), ms[i].end());
      med[i] = ms[i][ms[i].size() / 2];
      if (i == 5 && !eng.has_drafter()) med[i] = 0.0;   // no --draft: nothing was timed
    }
    std::printf("{%uu, muse_stepped_cost(%.3f, %.3f, %.3f, %.3f, %.3f)},   // plain step %.2f ms, draft %.2f ms\n",
                depth, med[1] / med[0], med[2] / med[0], med[3] / med[0], med[4] / med[0], med[5] / med[0], med[0],
                med[5]);
  }
}

// --time with --seqs: a step of 8 requests at each depth, ms: the verify of 8, 16 and 32 rows (1, 2 and 4 a request)
// with its commit, and the shared draft pass of 1 and 3 drafts a request.
template <class Engine>
void time_rows(Engine& eng, const std::vector<uint32_t>& ids, const std::vector<uint32_t>& depths, uint32_t seqs) {
  for (uint32_t depth : depths) {
    std::vector<uint32_t> head;
    for (uint32_t s = 0; s < seqs; ++s) {
      eng.select_slot(s);
      eng.reset();
      head.push_back(eng.prefill(take(ids, depth)));
    }
    std::vector<double> verify[3], draft[2], halves;   // halves: the 3-draft pass with a linear's 32 rows in two launches
    for (uint32_t round = 0; round < 18; ++round)
      for (uint32_t i = 0; i < 3; ++i) {
        const uint32_t n = 1u << i;
        if (n * seqs > eng.max_rows()) continue;
        if (n > 1 && eng.has_drafter()) {
          std::vector<typename Engine::DraftRun> d;
          for (uint32_t s = 0; s < seqs; ++s) d.push_back({s, head[s], n - 1});
          if (eng.draft_pass_rows(std::vector<uint32_t>(seqs, n - 1)) != 0) {
            const auto pass = [&](std::vector<double>& ms) {
              const auto t0 = std::chrono::steady_clock::now();
              eng.draft_rows(d);
              if (round > 1)
                ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
            };
            const auto narrow = [&] {
              runtime::muse::MuseDFlash::linear_rows_most(runtime::muse::kDflashM);
              pass(halves);
              runtime::muse::MuseDFlash::linear_rows_most(runtime::muse::kRowsMost);
            };
            // the pass of 32 rows in pairs, one launch a linear and two, the order turned each round
            const bool pair = n == 4 && n * seqs > runtime::muse::kDflashM;
            if (pair && round % 2 == 1) narrow();
            pass(draft[i - 1]);
            if (pair && round % 2 == 0) narrow();
          }
        }
        std::vector<RowRun> runs;
        std::vector<typename Engine::CommitRun> keep;
        for (uint32_t s = 0; s < seqs; ++s) {
          runs.push_back({s, std::vector<uint32_t>(n, head[s])});
          keep.push_back({s, n, s * n});
        }
        const auto t0 = std::chrono::steady_clock::now();
        (void)eng.verify_rows(runs);
        eng.commit_rows(keep);
        if (round > 1)
          verify[i].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
    const auto med = [](std::vector<double>& v) {
      std::ranges::sort(v);
      return v.empty() ? 0.0 : v[v.size() / 2];
    };
    std::printf("depth %6u, %u requests: verify %u / %u / %u rows %.2f / %.2f / %.2f ms, draft pass 1 / 3 each %.2f / "
                "%.2f ms\n", depth, seqs, seqs, 2 * seqs, 4 * seqs, med(verify[0]), med(verify[1]), med(verify[2]),
                med(draft[0]), med(draft[1]));
    if (!halves.empty())
      std::printf("depth %6u, %u requests: draft pass 3 each, a linear's 32 rows in %s: %.2f ms; in two launches of 16: "
                  "%.2f ms (%zu pairs)\n", depth, seqs,
                  runtime::muse::MuseDFlash::linear_rows() == runtime::muse::kRowsMost ? "one launch" : "two launches too",
                  med(draft[1]), med(halves), halves.size());
  }
}

// Two cards, `down` at the K split of 4 against 3 (MuseDFlash::down_split): one request's pass of 15 drafts at each -
// the ids that agree and the cosine of each request's head logits where the candidates are the same - then one
// request's pass and the pass of all, each timed in pairs at the two splits, the order turned each round.
template <class Engine>
void down_splits(Engine& eng, const std::vector<typename Engine::DraftRun>& d) {
  namespace mu = runtime::muse;
  using Out = runtime::dflash::DFlashDraftOut;
  const uint32_t kK = 15;
  size_t same = 0, of = 0;
  std::vector<double> cosine;
  for (const auto& r : d) {
    eng.select_slot(r.slot);
    mu::MuseDFlash::down_split_fixed(3);
    const Out a = eng.propose(r.anchor, kK);
    mu::MuseDFlash::down_split_fixed(4);
    const Out& b = eng.propose(r.anchor, kK);
    double ab = 0, aa = 0, bb = 0;
    for (uint32_t j = 0; j < kK; ++j) {
      ++of;
      same += a.id(j) == b.id(j);
      if (std::memcmp(a.cand_row(j), b.cand_row(j), 64) != 0) continue;
      for (uint32_t c = 0; c < 16; ++c) {
        const double x = a.unary_row(j)[c], y = b.unary_row(j)[c];
        ab += x * y, aa += x * x, bb += y * y;
      }
    }
    cosine.push_back(aa > 0 && bb > 0 ? ab / std::sqrt(aa * bb) : 0.0);
  }
  std::ranges::sort(cosine);
  std::printf("  `down` at the K split of 4 against 3, %zu requests at %u drafts: %zu of %zu ids the same, the head "
              "logits' cosine a request %.7f at least, %.7f median\n", d.size(), kK, same, of, cosine.front(),
              cosine[cosine.size() / 2]);
  eng.select_slot(0);
  for (const bool all : {false, true}) {
    std::vector<double> ms[2];
    for (uint32_t round = 0; round < 18; ++round)
      for (const bool first : {true, false}) {
        const bool four = first == (round % 2 == 0);
        mu::MuseDFlash::down_split_fixed(four ? 4 : 3);
        const auto t0 = std::chrono::steady_clock::now();
        if (all)
          eng.draft_rows(d);
        else
          (void)eng.propose(d[0].anchor, 7);
        if (round > 1) ms[four].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
    for (auto& x : ms) std::ranges::sort(x);
    std::printf("  %s: `down` at the K split of 4 %.3f ms, of 3 %.3f ms (medians of %zu pairs)\n",
                all ? "the pass of all at 3 drafts each" : "one request's pass", ms[1][ms[1].size() / 2],
                ms[0][ms[0].size() / 2], ms[0].size());
  }
  mu::MuseDFlash::down_split_fixed(0);
}

// --draft-pass: the draft pass alone, one load. check_draft_rows, then the pass of every request at 3 drafts each timed
// in pairs - a linear's 32 rows in one launch (where the build holds that) and in two launches of 16 - the order turned
// each round; on two cards down_splits after it.
template <class Engine>
int draft_pass_only(Engine& eng, const std::string& pdir, uint32_t seqs, bool tp) {
  if (seqs < 2 || !eng.has_drafter()) {
    std::fprintf(stderr, "muse_verify_rows_bitwise_test: --draft-pass takes --seqs 2 or more and --draft\n");
    return 2;
  }
  const std::vector<uint32_t> ids = read_ids(pdir + "/muse_agentic.ids");
  const uint32_t n = std::min(seqs, 8u), all = std::min(seqs, 16u);
  const size_t bad = check_draft_rows(eng, ids, all);
  std::vector<typename Engine::DraftRun> d, every;   // the first eight at 3 drafts; every request at 1
  for (uint32_t s = 0; s < all; ++s) {
    eng.select_slot(s);
    eng.reset();
    every.push_back({s, eng.prefill(take(ids, 600 + 100 * s)), 1});
    if (s < n) d.push_back({s, every.back().anchor, 3});
  }
  eng.select_slot(0);
  if (eng.draft_pass_rows(std::vector<uint32_t>(n, 3)) == 0) {
    std::printf("  no list of the build takes %u requests at 3 drafts each: nothing timed\n", n);
    return bad ? 1 : 0;
  }
  namespace mu = runtime::muse;
  std::vector<double> ms[2];
  for (uint32_t round = 0; round < 18; ++round)
    for (const bool first : {true, false}) {
      const bool one = first == (round % 2 == 0);
      mu::MuseDFlash::linear_rows_most(one ? mu::kRowsMost : mu::kDflashM);
      const auto t0 = std::chrono::steady_clock::now();
      eng.draft_rows(d);
      if (round > 1) ms[one].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
  mu::MuseDFlash::linear_rows_most(mu::kRowsMost);
  for (auto& x : ms) std::ranges::sort(x);
  std::printf("  draft pass, %u requests at 3 drafts each: a linear's 32 rows in %s %.3f ms, in two launches of 16 %.3f ms "
              "(medians of %zu pairs)\n", n,
              mu::MuseDFlash::linear_rows() == mu::kRowsMost ? "one launch" : "two launches too (no 32-row form in the build)",
              ms[1][ms[1].size() / 2], ms[0][ms[0].size() / 2], ms[0].size());
  if (tp) down_splits(eng, d);
  // more than eight requests in one pass, each arm's time in turn, the order turned each round: eight at 3 drafts each
  // beside them, sixteen at 1, twelve at 2 and 1, nine at 3, 2 and 1
  if (all > 8) {
    const std::vector<uint32_t> twelve = {2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1}, nine = {3, 3, 3, 3, 2, 2, 2, 1, 1};
    const auto runs_of = [&](const std::vector<uint32_t>& ks) {
      std::vector<typename Engine::DraftRun> v;
      for (uint32_t s = 0; s < ks.size() && s < all; ++s) v.push_back({s, every[s].anchor, ks[s]});
      return v;
    };
    struct Arm {
      const char* name;
      std::vector<typename Engine::DraftRun> runs;
      std::vector<double> ms = {};
    };
    std::vector<Arm> arms;
    arms.push_back({"8 requests at 3 drafts each", d});
    if (all == 16) arms.push_back({"16 requests at 1 draft each", every});
    if (all >= 12) arms.push_back({"12 requests, 8 at 2 drafts and 4 at 1", runs_of(twelve)});
    arms.push_back({"9 requests, 4 at 3 drafts, 3 at 2 and 2 at 1", runs_of(nine)});
    std::erase_if(arms, [&](const Arm& a) {
      std::vector<uint32_t> ks;
      for (const auto& r : a.runs) ks.push_back(r.k);
      return eng.draft_pass_rows(ks) == 0;
    });
    for (uint32_t round = 0; round < 18; ++round)
      for (size_t i = 0; i < arms.size(); ++i) {
        Arm& a = arms[(i + round) % arms.size()];
        const auto t0 = std::chrono::steady_clock::now();
        eng.draft_rows(a.runs);
        if (round > 1) a.ms.push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
      }
    for (Arm& a : arms) {
      std::ranges::sort(a.ms);
      std::printf("  draft pass, %s: %.3f ms (median of %zu)\n", a.name, a.ms[a.ms.size() / 2], a.ms.size());
    }
    if (arms.size() < 2) std::printf("  no list of the build takes more than eight requests in one pass\n");
  }
  std::printf("muse_verify_rows_bitwise_test --draft-pass %s\n", bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: muse_verify_rows_bitwise_test <snapshot> <prompts-dir> [--tp] [--seqs N] [--draft <snapshot>]\n"
                         "       muse_verify_rows_bitwise_test <snapshot> <prompts-dir> --time <depth>[,<depth>...] "
                         "[--draft <snapshot>] [--tp] [--seqs N]\n"
                         "       muse_verify_rows_bitwise_test <snapshot> <prompts-dir> --draft-pass --seqs N --draft "
                         "<snapshot> [--tp]\n");
    return 2;
  }
  const std::string snap = argv[1];
  const std::string pdir = argv[2];
  bool tp = false;
  uint32_t seqs = 1;
  std::vector<uint32_t> depths;
  std::string draft;
  bool draft_pass = false;
  bool trees_only = false;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--tp") {
      tp = true;
    } else if (a == "--trees") {
      trees_only = true;
    } else if (a == "--seqs" && i + 1 < argc) {
      seqs = uint32_t(std::stoul(argv[++i]));
    } else if (a == "--time" && i + 1 < argc) {
      const std::string list = argv[++i];
      for (size_t at = 0; at < list.size();) {
        depths.push_back(uint32_t(std::stoul(list.substr(at))));
        const size_t comma = list.find(',', at);
        at = comma == std::string::npos ? list.size() : comma + 1;
      }
    } else if (a == "--draft" && i + 1 < argc) {
      draft = argv[++i];
    } else if (a == "--draft-pass") {
      draft_pass = true;
    } else {
      std::fprintf(stderr, "muse_verify_rows_bitwise_test: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (!std::filesystem::exists(snap + "/config.json")) {
    std::printf("muse_verify_rows_bitwise_test: SKIP (no %s/config.json)\n", snap.c_str());
    return 77;
  }
  // --time: room for the deepest prompt and the timed lists, a multiple of 256
  const bool timing = !depths.empty();
  const uint32_t kMaxLen =
      timing ? (*std::max_element(depths.begin(), depths.end()) + 2048 + 255) / 256 * 256 : 16640;
  std::printf("muse_verify_rows_bitwise_test (%s, %s, %u request%s):\n", snap.c_str(), tp ? "two cards" : "one card",
              seqs, seqs == 1 ? "" : "s");
  size_t bad = 0;
  l0::Context d0(0);
  if (tp) {
    if (l0::Context::gpu_count() < 2) {
      std::printf("muse_verify_rows_bitwise_test: SKIP (--tp needs two cards)\n");
      return 77;
    }
    l0::Context d1(d0, 1);
    if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
      std::printf("muse_verify_rows_bitwise_test: SKIP (--tp: the cards cannot reach each other's memory)\n");
      return 77;
    }
    // --time reads its prompts with the faster int8 pass: only the lists are timed
    runtime::muse::MuseTpEngine eng(d0, d1, snap, kMaxLen, /*taps=*/false, /*pf_w4a8=*/timing,
                                    /*deterministic=*/false, seqs);
    if (!draft.empty()) eng.attach_drafter(draft);
    if (draft_pass) return draft_pass_only(eng, pdir, seqs, tp);
    if (timing) {
      const std::vector<uint32_t> ids = read_ids(pdir + "/muse_agentic.ids");
      if (seqs > 1)
        time_rows(eng, ids, depths, seqs);
      else
        time_lists(eng, ids, depths);
      return 0;
    }
    bad = run_all(eng, pdir, seqs, trees_only);
  } else {
    runtime::muse::MuseEngine eng(d0, snap, kMaxLen, /*taps=*/false, /*pf_w4a8=*/timing, /*deterministic=*/false,
                                  seqs);
    if (!draft.empty()) eng.attach_drafter(draft);
    if (draft_pass) return draft_pass_only(eng, pdir, seqs, tp);
    if (timing) {
      const std::vector<uint32_t> ids = read_ids(pdir + "/muse_agentic.ids");
      if (seqs > 1)
        time_rows(eng, ids, depths, seqs);
      else
        time_lists(eng, ids, depths);
      return 0;
    }
    bad = run_all(eng, pdir, seqs, trees_only);
  }
  CHECK_EQ(bad, size_t(0));
  std::printf("muse_verify_rows_bitwise_test OK\n");
  return 0;
}
