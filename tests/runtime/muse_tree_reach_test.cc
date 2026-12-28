// Muse Glimmer 1.5's lists of draft trees, one card and two, 8, 16 and 32 rows, 1 to 16 requests: every row of the
// caches a tree kernel reads or writes, worked out from the Controls and the table the engine writes
// (MuseEngine::place_rows) as the kernels work it out, is a row its own request holds and wrote - inside the rings, the
// page table and the pool - and a row's keys from its request's anchor on are its ancestors. The same for the rows a
// kept path moves (MuseEngine::row_place), and for the drafter's rows of a step (MuseDFlash::step_row). Host arithmetic
// only: which buffers a list binds is not in it.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "runtime/draft_tree.h"
#include "runtime/kv_pool.h"
#include "runtime/muse/muse_engine.h"

namespace {
using runtime::kKvPage;
using runtime::muse::kRing;
using runtime::muse::kRowsMost;
using runtime::muse::MuseDFlash;
using runtime::muse::MuseEngine;
constexpr uint32_t kHalf = 16;

struct Card {
  uint32_t seqs, max_len;
  runtime::KvPool pool;
  std::vector<uint32_t> table;   // the device's: [seqs][max pages], 0 past a request's pages
  Card(uint32_t n, uint32_t len, uint32_t pages) : seqs(n), max_len(len), pool(pages, n, runtime::kv_pages(len)) {}
  void write() {
    table.assign(size_t(seqs) * pool.max_pages(), 0u);
    for (uint32_t s = 0; s < seqs; ++s)
      std::ranges::copy(pool.pages_of(s), table.begin() + size_t(s) * pool.max_pages());
  }
};

// A position as the kernels look it up: the ring row in a sliding layer, the pool row in a global one.
MuseEngine::RowPlace device_place(const Card& c, uint32_t slot, uint32_t stride, uint32_t pos) {
  const size_t entry = size_t(slot) * stride / kKvPage + pos / kKvPage;
  CHECK(entry < c.table.size());
  return {uint64_t(slot) * kRing + (pos & (kRing - 1)), uint64_t(c.table[entry]) * kKvPage + pos % kKvPage};
}

size_t check_list(Card& c, const std::vector<MuseEngine::RowRun>& runs, const std::vector<uint32_t>& at, std::mt19937& rng) {
  const uint32_t stride = c.pool.max_pages() * kKvPage;
  for (const auto& r : runs) CHECK(c.pool.take(r.slot, at[r.slot] + uint32_t(r.ids.size())));
  c.write();
  const MuseEngine::RowsCall call =
      MuseEngine::place_rows(runs, at, c.max_len, c.seqs > 1 ? kRowsMost : kHalf, stride);
  CHECK(call.tree && call.M >= 8 && call.M >= call.total);
  const uint32_t per = std::min(call.M, kHalf);
  const uint64_t rings = uint64_t(c.seqs) * kRing, rows = uint64_t(c.pool.pages_total()) * kKvPage;
  size_t places = 0;
  uint32_t list_row = 0;
  for (const auto& r : runs) {
    const uint32_t n = uint32_t(r.ids.size());
    const std::vector<uint32_t>& held = c.pool.pages_of(r.slot);
    for (uint32_t i = 0; i < n; ++i, ++list_row) {
      const runtime::Control& ctl = call.ctrl[list_row / per];
      const uint32_t m = list_row % per;
      const runtime::TreeRow& t = call.table[(list_row / per) * per + m];   // the half's table at its row
      CHECK(m < ctl.n_active && ctl.deep_cur[32] == stride && ctl.deep_cur[16 + m] == r.slot);
      const uint32_t bound = ctl.deep_cur[m], anchor = bound - t.depth, stored = anchor + t.index;
      CHECK(anchor == at[r.slot] && t.index == i && t.depth <= i && bound < c.max_len);
      // where the row's own K, V and scales go, and where a commit looks for them
      const auto own = device_place(c, r.slot, stride, stored), host = MuseEngine::row_place(r.slot, at[r.slot] + i, held);
      CHECK(own.ring == host.ring && own.pool == host.pool && own.ring < rings && own.pool < rows);
      // every key from its request's first page to the row itself; from the anchor on its ancestors
      uint32_t a = i;
      for (uint32_t d = t.depth + 1; d-- > 0; a = r.parent.empty() ? a - 1 : r.parent[a]) CHECK(t.path[d] == a);
      for (uint32_t key = bound < 4 * kHalf ? 0 : bound - 4 * kHalf; key <= bound; ++key) {
        const uint32_t pos = key < anchor ? key : anchor + t.path[key - anchor];
        CHECK(pos < at[r.slot] + n && pos / kKvPage < held.size());
        const auto p = device_place(c, r.slot, stride, pos), h = MuseEngine::row_place(r.slot, pos, held);
        CHECK(p.ring == h.ring && p.pool == h.pool && p.ring < rings && p.pool < rows);
        ++places;
      }
    }
    // a kept path: a walk down the tree; its rows move to places of the same request
    std::vector<uint8_t> path{0};
    for (uint32_t i = 1; i < n; ++i)
      if ((r.parent.empty() ? i - 1 : r.parent[i]) == path.back() && rng() % 3) path.push_back(uint8_t(i));
    runtime::path_moves(path, [&](uint32_t from, uint32_t to) {
      CHECK(from < n && to < n && from > to);
      for (uint32_t i : {from, to}) {
        const auto p = MuseEngine::row_place(r.slot, at[r.slot] + i, held);
        CHECK(p.ring / kRing == r.slot && p.pool < rows && std::ranges::contains(held, uint32_t(p.pool / kKvPage)));
        ++places;
      }
    });
  }
  // the padding rows name the first request's anchor
  for (; list_row < call.M; ++list_row) {
    const runtime::Control& ctl = call.ctrl[list_row / per];
    CHECK(list_row % per >= ctl.n_active && ctl.deep_cur[list_row % per] == at[runs[0].slot]);
  }
  return places;
}
}  // namespace

int main() {
  // the drafter's rows of a step of 32, [half][layer][16 rows]: each its own row of the buffer, and found from its
  // layer's first row by the same offset in every layer, as the store of a run and the moves of kept paths look it up
  for (const uint32_t layers : {1u, 5u}) {
    std::vector<uint32_t> seen(size_t(layers) * kRowsMost, 0);
    for (uint32_t l = 0; l < layers; ++l)
      for (uint32_t r = 0; r < kRowsMost; ++r) {
        const size_t at = MuseDFlash::step_row(r, l, layers);
        CHECK(at < seen.size() && ++seen[at] == 1);
        CHECK_EQ(at, (size_t(r / kHalf) * layers + l) * kHalf + r % kHalf);
        CHECK_EQ(at, MuseDFlash::step_row(0, l, layers) + MuseDFlash::step_row(r, 0, layers));
      }
  }
  std::mt19937 rng(7);
  size_t lists = 0, places = 0;
  for (const uint32_t seqs : {1u, 2u, 3u, 4u, 8u, 16u})   // each card of two holds every request, as one card does
    for (const uint32_t max_len : {65536u, 1048576u})
      for (uint32_t round = 0; round < 400; ++round) {
        Card c(seqs, max_len, 640);
        std::vector<uint32_t> at(seqs, 0);
        // pages taken in turns and given back, so that a request's pages are not in order
        for (uint32_t k = 0; k < 3; ++k)
          for (uint32_t s = 0; s < seqs; ++s) {
            static constexpr uint32_t kAt[] = {1, 31, 600, 610, 2032, 2040, 2047, 2048, 3000, 8180, 8191, 16372, 40950, 65000};
            if (rng() % 3 == 0) (void)c.pool.release(s, 0);
            at[s] = kAt[rng() % std::size(kAt)];
            CHECK(c.pool.take(s, at[s]));
          }
        const uint32_t most = seqs > 1 ? kRowsMost : kHalf;
        std::vector<MuseEngine::RowRun> runs;
        uint32_t left = most, trees = 0;
        for (uint32_t s = 0; s < seqs && left > 0; ++s) {
          if (s + 1 < seqs && rng() % 4 == 0) continue;
          const uint32_t n = std::min({1 + uint32_t(rng() % 16), left, kHalf});
          MuseEngine::RowRun r{s, std::vector<uint32_t>(n, 5), {}};
          if (n > 2 && (trees == 0 || rng() % 3)) {
            r.parent.assign(n, 0);
            for (uint32_t i = 1; i < n; ++i) r.parent[i] = uint8_t(i - 1 - rng() % std::min(i, 3u));
            r.parent[n - 1] = 0;
            ++trees;
          }
          runs.push_back(r);
          left -= n;
        }
        if (trees == 0) continue;
        places += check_list(c, runs, at, rng);
        ++lists;
      }
  std::printf("%zu lists of trees, 1 to 16 requests: %zu cache rows read, written or moved, each its request's own\n",
              lists, places);
  CHECK(lists > 3000);
  return 0;
}
