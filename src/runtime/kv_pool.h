#pragma once
// the slots' KV page pool on the host. A card's KV is `total` pages of kKvPage
// positions (runtime/buffer_sizes.h); `seqs` sequences each own a table of the pages that hold their positions 0,
// kKvPage, 2 kKvPage, ... - the host mirror of the device page table Engine binds (Engine::kv_page_table). A
// sequence takes pages before a step writes them and gives them all back when it is reset or evicted.
//
// Every page has a reference count: 0 on the free list, 1 in one table. Above 1 is a page shared on purpose
// (read-only prefix pages: share, make_private before a write); take and release keep the count, so a
// shared page returns to the free list only when its last holder releases it, then zeroed whole. A release names the rows to zero on the pages it frees - every row below the
// sequence's written bound, none above (written-range reset, per page): the engine zeroes those before a
// page is handed out again, so a fresh sequence's pages are as zero as a fresh slot's.
//
// The free list is a stack: a fresh pool hands out pages 0, 1, 2, ... in order, and a released page is the next one
// taken. Device-free and header-only.
//
// The pool can grow past the pages it was made with (grow: the engine borrowed a segment of the expert cache for
// them) and shrink back (shrink: the segment goes back). Those pages are taken only when no page of the first
// `total` is free, the lowest first, and a released one is never preferred to a free page of the first `total`: so
// the last segment empties first and goes back at a request's end.
#include <algorithm>
#include <cstdint>
#include <set>
#include <vector>
#include "runtime/buffer_sizes.h"

namespace runtime {

class KvPool {
 public:
  // `max_pages`: the longest table a sequence may hold (the per-request cap in pages).
  KvPool(uint32_t total, uint32_t seqs, uint32_t max_pages)
    pre(total != 0 && seqs != 0 && max_pages != 0)
      : refs_(total, 0), whole_(total, false), tables_(seqs), max_pages_(max_pages), base_(total) {
    free_.reserve(total);
    for (uint32_t p = total; p-- > 0;) free_.push_back(p);
  }

  // Pages until `seq`'s table covers positions [0, upto_pos). False - and nothing changed - when the free pages do
  // not cover it. Past the per-sequence cap is the caller's error (a contract violation).
  bool take(uint32_t seq, uint32_t upto_pos)
    pre(kv_pages(upto_pos) <= max_pages()) {
    std::vector<uint32_t>& t = tables_.at(seq);
    const uint32_t want = kv_pages(upto_pos);
    if (want <= t.size()) return true;
    const size_t more = want - t.size();
    if (more > pages_free()) return false;
    for (size_t i = 0; i < more; ++i) {
      const uint32_t p = pop_free();
      refs_[p] = 1;
      t.push_back(p);
    }
    return true;
  }

  // A page and its rows [0, rows) to zero.
  struct Zero {
    uint32_t page = 0, rows = 0;
  };
  // Each of `seq`'s pages loses a reference; at none it returns to the free list. The table is left empty. `written`:
  // the sequence's written bound (its positions [0, written) may hold KV). Returns, for each page that returns to the
  // free list with rows below the bound, those rows: whole pages below it, the bound's page up to written % kKvPage,
  // none above. A bound past the sequence's pages is the caller's error (a contract violation).
  // `keep`: only the pages behind the first so many; those stay, and the table with them.
  std::vector<Zero> release(uint32_t seq, uint32_t written, uint32_t keep = 0)
    pre(uint64_t(written) <= uint64_t(pages_of(seq).size()) * kKvPage) {
    std::vector<uint32_t>& t = tables_.at(seq);
    std::vector<Zero> zero;
    for (size_t i = t.size(); i-- > keep;) {
      if (--refs_[t[i]] != 0) continue;
      push_free(t[i]);
      const uint64_t first = uint64_t(i) * kKvPage;
      if (whole_[t[i]])   // a page that was shared: its every row was written (by its first holder)
        zero.push_back({t[i], kKvPage});
      else if (written > first)
        zero.push_back({t[i], static_cast<uint32_t>(std::min<uint64_t>(written - first, kKvPage))});
      whole_[t[i]] = false;
    }
    if (keep < t.size()) t.resize(keep);
    std::reverse(zero.begin(), zero.end());   // in table order
    return zero;
  }

  // stage 2: `seq`'s next table entry becomes `from`'s page `index` - the positions [index kKvPage,
  // (index + 1) kKvPage) both hold, read-only while both do (the page's count says how many). `seq` must hold exactly
  // `index` pages and `from` more than `index` (a contract violation otherwise). Returns the page.
  uint32_t share(uint32_t seq, uint32_t index, uint32_t from)
    pre(seq != from && pages_of(seq).size() == index && pages_of(from).size() > index && index < max_pages()) {
    std::vector<uint32_t>& t = tables_.at(seq);
    const uint32_t p = tables_.at(from)[index];
    ++refs_[p];
    whole_[p] = true;
    t.push_back(p);
    return p;
  }
  // Before `seq` writes into its page `index`: when the page is shared, `seq` gets a fresh page in its place (the
  // others keep the old one); `old` and `fresh` say which (equal when it was its own). False - and nothing changed -
  // when no page is free.
  bool make_private(uint32_t seq, uint32_t index, uint32_t* old, uint32_t* fresh) {
    std::vector<uint32_t>& t = tables_.at(seq);
    *old = *fresh = t.at(index);
    if (refs_[*old] == 1) return true;
    if (pages_free() == 0) return false;
    *fresh = pop_free();
    refs_[*fresh] = 1;
    --refs_[*old];
    t[index] = *fresh;
    return true;
  }

  // `n` more pages, numbered from pages_total() on, all free.
  void grow(uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) {
      grown_.insert(pages_total());
      refs_.push_back(0);
      whole_.push_back(false);
    }
  }
  // The last `n` pages leave the pool, when every one of them is free and past the first `total` (false - nothing
  // changed - otherwise).
  bool shrink(uint32_t n) {
    const uint32_t total = pages_total();
    if (n > total - base_) return false;
    for (uint32_t p = total - n; p < total; ++p)
      if (!grown_.contains(p)) return false;
    for (uint32_t p = total - n; p < total; ++p) grown_.erase(p);
    refs_.resize(total - n);
    whole_.resize(total - n);
    return true;
  }
  // `seq`'s pages at `first` or above (the pages the next shrink from there would take).
  uint32_t held_from(uint32_t seq, uint32_t first) const {
    uint32_t n = 0;
    for (uint32_t p : tables_.at(seq)) n += p >= first;
    return n;
  }

  uint32_t pages_free() const { return static_cast<uint32_t>(free_.size() + grown_.size()); }
  uint32_t pages_total() const { return static_cast<uint32_t>(refs_.size()); }
  uint32_t pages_base() const { return base_; }   // the pages the pool was made with
  uint32_t max_pages() const { return max_pages_; }
  uint32_t seqs() const { return static_cast<uint32_t>(tables_.size()); }
  // `seq`'s table: entry i is the page holding its positions [i kKvPage, (i + 1) kKvPage).
  const std::vector<uint32_t>& pages_of(uint32_t seq) const { return tables_.at(seq); }
  uint32_t refs(uint32_t page) const { return refs_.at(page); }

 private:
  // a free page of the first `total` (the stack's back), else the lowest grown one
  uint32_t pop_free() {
    if (!free_.empty()) {
      const uint32_t p = free_.back();
      free_.pop_back();
      return p;
    }
    const uint32_t p = *grown_.begin();
    grown_.erase(grown_.begin());
    return p;
  }
  void push_free(uint32_t p) {
    if (p < base_) free_.push_back(p);
    else grown_.insert(p);
  }

  std::vector<uint32_t> refs_;                 // per page
  std::vector<bool> whole_;                    // per page: shared once, so all its rows were written
  std::vector<uint32_t> free_;                 // the first `total` pages free: a stack, back() taken next
  std::set<uint32_t> grown_;                   // the grown pages free
  std::vector<std::vector<uint32_t>> tables_;  // per sequence
  uint32_t max_pages_;
  uint32_t base_;
};

}  // namespace runtime
