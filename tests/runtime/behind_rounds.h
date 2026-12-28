#pragma once
// The next round's draft submitted behind the running verify (runtime/held_draft.h) against the one drafted after the
// commits, over an engine's several requests: every request's ids and drafts, and its state after the rounds. A request
// whose last commit is shortened under that draft (recommit) drafts nothing in the next round, and its later drafts may
// differ (the drafter's ring kept the rows past the cut); a draft dropped before the commits is made again after them.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <vector>

#include "check.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/tap_drafter.h"

namespace runtime {

// a request's run: every id it generated, and every round's drafts
struct BehindRun {
  std::vector<uint32_t> ids, drafts;
};

// Requests 0..n-1 of `e` at each mix of K; `ring`: the drafter's bytes at the end of a saved state; `vocab`: a logits
// row's ids and the first `used` the argmax takes - a row is read whole while the draft waits (read_rows_logits_into).
// prompt(r) reads
// request r's prompt (selected and reset), draft(runs) is the batched draft after the commits, behind_it(runs) asks for
// the one behind the next verify_rows, readback(r) a request's drafts. The number of requests that differ.
template <class E>
int behind_rounds(E& e, uint32_t n, const std::vector<std::vector<uint32_t>>& mixes, size_t ring, uint32_t vocab, uint32_t used,
                  std::function_ref<void(uint32_t)> prompt,
                  std::function_ref<void(const std::vector<TapDrafter::DraftRun>&)> draft,
                  std::function_ref<bool(const std::vector<TapDrafter::DraftRun>&)> behind_it,
                  std::function_ref<const dflash::DFlashDraftOut&(uint32_t)> readback) {
  constexpr uint32_t kSteps = 24;
  int bad = 0;
  for (const std::vector<uint32_t>& ks : mixes) {
    struct Out {
      std::vector<BehindRun> run;
      std::vector<size_t> sure;   // the drafts up to the request's first cut
      std::vector<std::vector<uint8_t>> state;
      uint32_t cuts = 0, held = 0;
    };
    const auto go = [&](bool behind) {
      Out o{std::vector<BehindRun>(n), std::vector<size_t>(n, SIZE_MAX), {}};
      std::vector<TapDrafter::DraftRun> d;
      for (uint32_t r = 0; r < n; ++r) {
        e.select(r);
        e.reset();
        prompt(r);
        d.push_back({r, ks[r], 0.0f, 0});
      }
      std::vector<bool> cut(n, false);   // the request's last commit was shortened: its made drafts are not its own
      bool made = false;
      for (uint32_t i = 0; i < kSteps; ++i) {
        if (made) e.draft_end();
        else draft(d);
        std::vector<typename E::Run> v;
        std::vector<std::vector<uint32_t>> drafts(n);
        for (uint32_t r = 0; r < n; ++r) {
          v.push_back({r, cut[r] ? 0 : ks[r]});
          if (!cut[r]) drafts[r].assign(readback(r).ids, readback(r).ids + ks[r]);
          o.run[r].drafts.insert(o.run[r].drafts.end(), drafts[r].begin(), drafts[r].end());
        }
        const bool ask = behind && i + 1 < kSteps, drop = ask && i % 7 == 3;
        if (ask) CHECK(behind_it(d));
        e.verify_rows(v);
        if (ask) {
          CHECK(e.draft_shut());
          std::vector<float> row(vocab);
          e.read_rows_logits_into(row.data(), 0, 1);
          CHECK(row[e.rows_ids()[0]] == *std::max_element(row.begin(), row.begin() + used));
          CHECK(e.draft_shut());
        }
        if (drop) e.draft_drop();
        struct Kept {
          uint32_t j, next, to, to_next;   // the drafts kept, and those a request cut there keeps
        };
        std::vector<Kept> kept(n);
        const uint32_t* x = e.rows_ids();
        for (uint32_t r = 0; r < n; ++r) {
          Kept& k = kept[r];
          k.j = 0;
          while (k.j < v[r].k && drafts[r][k.j] == x[k.j]) ++k.j;
          k.next = x[k.j];
          k.to = k.j != 0 && (i + r) % 3 == 0 ? k.j - 1 : k.j;
          k.to_next = k.to == k.j ? k.next : drafts[r][k.to];
          o.run[r].ids.insert(o.run[r].ids.end(), x, x + k.to + 1);
          x += v[r].k + 1;
        }
        made = ask && !drop;
        for (uint32_t r = 0; r < n; ++r) {
          e.select(r);
          if (made) e.commit(kept[r].j, kept[r].next, true);
          else e.commit(kept[r].to, kept[r].to_next, true);
        }
        if (made) {
          e.draft_go();
          ++o.held;
        }
        for (uint32_t r = 0; r < n; ++r) {
          cut[r] = kept[r].to != kept[r].j;
          if (!cut[r]) continue;
          ++o.cuts;
          o.sure[r] = std::min(o.sure[r], o.run[r].drafts.size());
          if (!made) continue;
          e.select(r);
          e.recommit(kept[r].to, kept[r].to_next);
        }
      }
      for (uint32_t r = 0; r < n; ++r) {   // the target's state, the drafter's ring after it left out
        e.select(r);
        o.state.emplace_back(e.state_bytes());
        e.save_state(o.state.back().data());
        o.state.back().resize(e.state_bytes() - ring);
      }
      return o;
    };
    const Out after = go(false), held = go(true);
    for (uint32_t r = 0; r < n; ++r) {
      const size_t sure = std::min(after.sure[r], after.run[r].drafts.size());
      const char* d = after.run[r].ids != held.run[r].ids ? "ids"
                      : !std::equal(after.run[r].drafts.begin(), after.run[r].drafts.begin() + std::ptrdiff_t(sure),
                                    held.run[r].drafts.begin())
                          ? "drafts"
                      : after.state[r] != held.state[r] ? "state"
                                                        : nullptr;
      bad += d != nullptr;
      if (!d) continue;
      const auto parts = [](const std::vector<uint32_t>& a, const std::vector<uint32_t>& b) {
        return size_t(std::ranges::mismatch(a, b).in1 - a.begin());
      };
      std::printf("behind: request %u at K %u: its %s DIFFER (%zu and %zu ids, the same up to %zu; %zu and %zu drafts, the "
                  "same up to %zu, the first cut after %zu)\n", r, ks[r], d, after.run[r].ids.size(), held.run[r].ids.size(),
                  parts(after.run[r].ids, held.run[r].ids), after.run[r].drafts.size(), held.run[r].drafts.size(),
                  parts(after.run[r].drafts, held.run[r].drafts), sure);
    }
    CHECK(held.cuts > 0);
    if (held.cuts != after.cuts) {
      std::printf("behind: %u commits cut behind the verify, %u after the commits\n", held.cuts, after.cuts);
      ++bad;
    }
    std::printf("behind: %u requests at K %u: %u drafts behind their verify, %u commits cut under one: %s\n",
                n, ks[0], held.held, held.cuts, bad ? "FAILED" : "the ids, drafts and states of drafts after the commits");
  }
  for (uint32_t r = 0; r < n; ++r) {
    e.select(r);
    e.reset();
  }
  return bad;
}

// A step with a draft tree, of two requests the other's rows a chain, its kept rows moved inside the submission that waits
// behind it: the next drafts, every state and the logits a step from there reads, against the same commits with the draft
// after them. Two such steps, so the moves' tables are used again. Requests 0..n-1, n 1 or 2; `text` ids whose request r
// is at `at` + r; the callbacks are behind_rounds'.
template <class E>
int behind_trees(E& e, uint32_t n, const std::vector<uint32_t>& text, uint32_t at0, uint32_t vocab,
                 std::function_ref<void(uint32_t)> prompt,
                 std::function_ref<void(const std::vector<TapDrafter::DraftRun>&)> draft,
                 std::function_ref<bool(const std::vector<TapDrafter::DraftRun>&)> behind_it,
                 std::function_ref<const dflash::DFlashDraftOut&(uint32_t)> readback) {
  struct Out {
    std::vector<uint32_t> drafts;
    std::vector<std::vector<uint8_t>> state;
    std::vector<float> logits;
    bool operator==(const Out&) const = default;
  };
  const std::vector<uint8_t> parent = {0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, path = {0, 5, 6, 7, 8};
  const auto go = [&](bool behind) {
    Out o;
    std::vector<uint32_t> at;
    std::vector<TapDrafter::DraftRun> d;
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      e.reset();
      prompt(r);
      at.push_back(at0 + r);
      d.push_back({r, 7, 0.0f, 0});
    }
    for (uint32_t step = 0; step < 2; ++step) {
      std::vector<typename E::Run> v;
      for (uint32_t r = 0; r < n; ++r) {
        if (r != step % n) {
          v.push_back({r, 2, {text[at[r]], text[at[r] + 1], text[at[r] + 2]}, {}});
          continue;
        }
        std::vector<uint32_t> x(parent.size(), text[3]);
        for (uint32_t k = 0; k < path.size(); ++k) x[path[k]] = text[at[r] + k];
        v.push_back({r, uint32_t(x.size()) - 1, x, parent});
      }
      if (behind) CHECK(behind_it(d));
      e.verify_rows(v);
      CHECK(e.draft_shut() == behind);
      for (uint32_t r = 0; r < n; ++r) {
        const bool tree = r == step % n;
        at[r] += tree ? uint32_t(path.size()) : 2;
        e.select(r);
        if (tree) e.commit_path(path, text[at[r]], true);
        else e.commit(1, text[at[r]], true);
      }
      if (behind) {
        e.draft_go();
        e.draft_end();
      } else {
        draft(d);
      }
      for (uint32_t r = 0; r < n; ++r) o.drafts.insert(o.drafts.end(), readback(r).ids, readback(r).ids + 7);
    }
    std::vector<typename E::Run> v;
    for (uint32_t r = 0; r < n; ++r) {
      e.select(r);
      o.state.emplace_back(e.state_bytes());
      e.save_state(o.state.back().data());
      v.push_back({r, 1, {text[at[r]], text[at[r] + 1]}, {}});
    }
    e.verify_rows(v);
    o.logits.resize(size_t(2) * n * vocab);
    e.read_rows_logits_into(o.logits.data(), 0, 2 * n);
    return o;
  };
  const Out after = go(false), held = go(true);
  std::printf("behind: %u requests, a draft tree in each of two steps: %s\n", n,
              after.drafts != held.drafts   ? "the drafts DIFFER"
              : after.state != held.state   ? "a state DIFFERS"
              : after.logits != held.logits ? "the next step's logits DIFFER"
                                            : "the drafts, states and logits of drafts after the commits");
  return after == held ? 0 : 1;
}

}  // namespace runtime
