// runtime::KvPool against a model of it, every call in one random sequence: take, release with and without kept pages,
// share, make_private, grow and shrink. No device.
//
// After every call:
//   - a page's count is the number of tables that hold it, and free + the pages held == the pool's pages;
//   - no table is longer than the cap;
//   - a call that says false changed nothing;
//   - a take gets pages that were free, one of the first pages while any of them is free, else the lowest grown ones;
//   - a release names, in table order, exactly the pages that became free with rows to zero: a page that was ever
//     shared whole, another one up to the written bound, none above it;
//   - a shrink takes the last pages only while every one of them is a free grown page.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <random>
#include <set>
#include <vector>

#include "check.h"
#include "runtime/kv_pool.h"

namespace {
using runtime::KvPool;
using runtime::kKvPage;

struct Model {
  uint32_t base = 0, total = 0, cap = 0;
  std::vector<std::vector<uint32_t>> tables;
  std::vector<uint32_t> refs;   // per page
  std::vector<bool> whole;      // per page: shared once since it was last free

  uint32_t free_pages() const { return uint32_t(std::count(refs.begin(), refs.end(), 0u)); }
  uint32_t free_base() const { return uint32_t(std::count(refs.begin(), refs.begin() + base, 0u)); }
};

void check_same(const KvPool& pool, const Model& m) {
  CHECK_EQ(pool.pages_total(), m.total);
  CHECK_EQ(pool.pages_base(), m.base);
  CHECK_EQ(pool.pages_free(), m.free_pages());
  std::vector<uint32_t> seen(m.total, 0);
  for (uint32_t s = 0; s < pool.seqs(); ++s) {
    CHECK(pool.pages_of(s) == m.tables[s]);
    CHECK(pool.pages_of(s).size() <= m.cap);
    for (const uint32_t p : pool.pages_of(s)) {
      CHECK(p < m.total);
      ++seen[p];
    }
  }
  uint32_t held = 0;
  for (uint32_t p = 0; p < m.total; ++p) {
    CHECK_EQ(pool.refs(p), seen[p]);
    CHECK_EQ(m.refs[p], seen[p]);
    held += seen[p] != 0;
  }
  CHECK_EQ(held + pool.pages_free(), m.total);
}

void run(uint32_t seed) {
  std::mt19937 rng(seed);
  const auto pick = [&](uint32_t lo, uint32_t hi) { return std::uniform_int_distribution<uint32_t>(lo, hi)(rng); };
  Model m;
  m.base = m.total = pick(1, 12);
  m.cap = pick(1, 10);
  const uint32_t seqs = pick(1, 5), seg = pick(1, 3);
  m.tables.resize(seqs);
  m.refs.assign(m.total, 0);
  m.whole.assign(m.total, false);
  KvPool pool(m.total, seqs, m.cap);
  check_same(pool, m);
  for (int step = 0; step < 4000; ++step) {
    const uint32_t s = pick(0, seqs - 1);
    std::vector<uint32_t>& t = m.tables[s];
    switch (pick(0, 9)) {
      case 0:
      case 1:
      case 2: {   // take
        const uint32_t want = pick(0, m.cap);
        const uint32_t upto = want == 0 ? 0 : (want - 1) * kKvPage + pick(1, kKvPage);
        const uint32_t more = want > t.size() ? want - uint32_t(t.size()) : 0;
        const bool fits = more <= m.free_pages();
        const uint32_t base_free = m.free_base();
        const std::vector<uint32_t> before = t;
        CHECK_EQ(pool.take(s, upto), fits);
        if (!fits) break;
        const std::vector<uint32_t>& now = pool.pages_of(s);
        CHECK_EQ(now.size(), before.size() + more);
        CHECK(std::equal(before.begin(), before.end(), now.begin()));
        uint32_t from_base = 0, highest_grown = 0;
        for (size_t i = before.size(); i < now.size(); ++i) {
          const uint32_t p = now[i];
          CHECK_EQ(m.refs[p], 0u);   // it was free
          m.refs[p] = 1;
          CHECK(!m.whole[p]);
          t.push_back(p);
          if (p < m.base) ++from_base;
          else highest_grown = std::max(highest_grown, p);
        }
        CHECK_EQ(from_base, std::min(more, base_free));   // the first pages while any of them is free
        for (uint32_t p = m.base; p < highest_grown; ++p) CHECK(m.refs[p] != 0);   // then the lowest grown ones
        break;
      }
      case 3:
      case 4: {   // release, some pages kept
        const uint32_t keep = pick(0, 2) == 0 ? pick(0, uint32_t(t.size())) : 0;
        const uint32_t written = pick(0, uint32_t(t.size()) * kKvPage);
        std::vector<KvPool::Zero> expect;
        for (uint32_t i = keep; i < t.size(); ++i) {
          const uint32_t p = t[i];
          if (--m.refs[p] != 0) continue;
          const uint64_t first = uint64_t(i) * kKvPage;
          if (m.whole[p]) expect.push_back({p, kKvPage});
          else if (written > first) expect.push_back({p, uint32_t(std::min<uint64_t>(written - first, kKvPage))});
          m.whole[p] = false;
        }
        if (keep < t.size()) t.resize(keep);
        const std::vector<KvPool::Zero> got = pool.release(s, written, keep);
        CHECK_EQ(got.size(), expect.size());
        for (size_t i = 0; i < got.size(); ++i) {
          CHECK_EQ(got[i].page, expect[i].page);
          CHECK_EQ(got[i].rows, expect[i].rows);
        }
        break;
      }
      case 5: {   // share the next page of another sequence
        const uint32_t from = pick(0, seqs - 1), index = uint32_t(t.size());
        if (from == s || m.tables[from].size() <= index || index >= m.cap) break;
        const uint32_t p = pool.share(s, index, from);
        CHECK_EQ(p, m.tables[from][index]);
        ++m.refs[p];
        m.whole[p] = true;
        t.push_back(p);
        break;
      }
      case 6: {   // a page of its own before a write
        if (t.empty()) break;
        const uint32_t index = pick(0, uint32_t(t.size()) - 1);
        const uint32_t was = t[index];
        uint32_t old = UINT32_MAX, fresh = UINT32_MAX;
        const bool ok = pool.make_private(s, index, &old, &fresh);
        CHECK_EQ(old, was);
        if (m.refs[was] == 1) {
          CHECK(ok);
          CHECK_EQ(fresh, was);
        } else if (m.free_pages() == 0) {
          CHECK(!ok);
        } else {
          CHECK(ok);
          CHECK(fresh != was);
          CHECK_EQ(m.refs[fresh], 0u);
          --m.refs[was];
          m.refs[fresh] = 1;
          t[index] = fresh;
        }
        break;
      }
      case 7: {   // grow by a segment
        if (m.total > 40) break;
        pool.grow(seg);
        m.total += seg;
        m.refs.resize(m.total, 0);
        m.whole.resize(m.total, false);
        break;
      }
      default: {   // the last segment back
        bool can = seg <= m.total - m.base;
        for (uint32_t p = m.total - std::min(seg, m.total); can && p < m.total; ++p) can = m.refs[p] == 0;
        CHECK_EQ(pool.shrink(seg), can);
        if (can) {
          m.total -= seg;
          m.refs.resize(m.total);
          m.whole.resize(m.total);
        }
        break;
      }
    }
    check_same(pool, m);
  }
  // every sequence ends: the pool is whole again and shrinks back to its first pages
  for (uint32_t s = 0; s < seqs; ++s) {
    for (const uint32_t p : m.tables[s]) --m.refs[p];
    m.tables[s].clear();
    (void)pool.release(s, 0);
  }
  check_same(pool, m);
  CHECK_EQ(pool.pages_free(), pool.pages_total());
  while (pool.pages_total() > pool.pages_base()) CHECK(pool.shrink(seg));
}
}  // namespace

int main() {
  for (uint32_t seed = 1; seed <= 200; ++seed) run(seed);
  std::printf("kv_pool_model_test: 200 random sequences of 4000 calls each agree with the model\n");
  return 0;
}
