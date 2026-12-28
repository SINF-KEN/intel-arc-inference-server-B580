#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

// The draft pass of several requests as host arithmetic, for every model with a drafter: from the requests that draft
// this round and the rows each asks for, which passes run, which of the drafter's lists takes each, where each request's
// block sits in its pass and so where its drafts are read back. A model gives its lists as a table for the number of
// cards its drafter is split over (DraftTable); nothing here knows a model. Host only (tests/runtime/draft_pass_test.cc).
//
// A request's block is the rows it asks for: its anchor and its drafts, or any other number of rows up to the table's
// deepest (a draft tree asks for the rows whose candidates it wants). A list is recorded once over the rings and Controls
// of a range of requests and has a number of rows; its rows are row blocks of `edge` rows, and a block of up to `edge`
// rows goes into the first row block with room, in the order asked, never across an edge - the attention reads a block
// from the row block that holds its first row. A longer block starts at an edge and goes on over the next row blocks.
// The kernels of a list are row-wise or read a block from its first row, so a block's rows are the same bits wherever
// it sits and whichever other requests share the pass.
//
// Which list: a pass goes to the narrowest range of requests that binds all of its requests, on the first of that
// range's lists (ascending by rows) that holds them. Requests that no one list holds are split: by the ranges inside
// that one where those cover them (a pass a group of requests), else into the longest runs one list holds, in the order
// asked. More requests than a pass holds are so two passes or more, by the same rule.
//
// Copies of a model (`--parallel replica`): a request lives on one copy, and each copy's requests are placed on that
// copy's lists alone; a slot is a request's number on its copy.
namespace runtime {

// A list a drafter has.
struct DraftList {
  uint32_t rows = 0;              // its rows, a multiple of the table's edge
  uint32_t first = 0, span = 0;   // the requests it binds, [first, first + span) of a copy; request s is its block s - first
  uint32_t holds = 0;             // the most requests one pass on it drafts (at most span)

  constexpr bool binds(uint32_t slot) const { return slot >= first && slot - first < span; }
  constexpr bool same_range(const DraftList& o) const { return first == o.first && span == o.span; }
  constexpr bool inside(const DraftList& o) const { return first >= o.first && first + span <= o.first + o.span; }
};

// A model's lists in one mode: narrower ranges before the ranges that hold them, a range's lists together and ascending
// by rows. Two ranges are apart or one holds the other.
struct DraftTable {
  uint32_t cards = 1;     // the cards the drafter is split over; each card runs its part of every list
  uint32_t edge = 8;      // a row block's rows
  uint32_t deepest = 8;   // the most rows a request's block has
  std::vector<DraftList> lists = {};
};

// A request that drafts: its slot on its copy and its block's rows.
struct DraftAsk {
  uint32_t slot = 0, rows = 0, copy = 0;
};

// A request's block in a pass: `ask` its index among the asks, its rows [row0, row0 + rows) of the pass's list.
struct DraftBlock {
  uint32_t ask = 0, slot = 0, row0 = 0, rows = 0;
};

// A pass: the copy it runs on, the table's list that takes it, the rows its row blocks span (a multiple of the edge,
// or the rows used when one row block) and its blocks in the order asked.
struct DraftPass {
  uint32_t copy = 0, list = 0, used = 0;
  std::vector<DraftBlock> blocks = {};
};

namespace draft_pass_detail {

constexpr void require(bool ok, const char* what) {
  if (!ok) throw std::invalid_argument(std::string("runtime draft pass: ") + what);
}

// the blocks of `asks[of[..]]` first fit into row blocks; returns the rows used
constexpr uint32_t pack(const DraftTable& t, std::span<const DraftAsk> asks, std::span<const uint32_t> of,
                        std::vector<DraftBlock>* out) {
  std::vector<uint32_t> room;   // each row block's free rows
  for (const uint32_t i : of) {
    const uint32_t n = asks[i].rows;
    size_t b = 0;
    if (n <= t.edge) {
      while (b < room.size() && room[b] < n) ++b;
      if (b == room.size()) room.push_back(t.edge);
      if (out) out->push_back({i, asks[i].slot, uint32_t(b) * t.edge + (t.edge - room[b]), n});
      room[b] -= n;
    } else {   // whole row blocks from the next edge on; what its last one leaves is free
      b = room.size();
      if (out) out->push_back({i, asks[i].slot, uint32_t(b) * t.edge, n});
      room.resize(b + (n + t.edge - 1) / t.edge, 0u);
      room.back() = uint32_t(room.size() - b) * t.edge - n;
    }
  }
  return room.size() == 1 ? t.edge - room[0] : uint32_t(room.size()) * t.edge;
}

// the first of the lists of `range`'s range that holds `of`; the table's size: none
constexpr size_t list_for(const DraftTable& t, size_t range, std::span<const DraftAsk> asks,
                          std::span<const uint32_t> of) {
  const uint32_t used = pack(t, asks, of, nullptr);
  for (size_t l = range; l < t.lists.size() && t.lists[l].same_range(t.lists[range]); ++l)
    if (of.size() <= t.lists[l].holds && used <= t.lists[l].rows) return l;
  return t.lists.size();
}

constexpr void place(const DraftTable& t, std::span<const DraftAsk> asks, std::vector<uint32_t> of,
                     std::vector<DraftPass>& out) {
  if (of.empty()) return;
  const auto binds_all = [&](const DraftList& l) {
    return std::ranges::all_of(of, [&](uint32_t i) { return l.binds(asks[i].slot); });
  };
  const auto emit = [&](size_t l, std::span<const uint32_t> part) {
    DraftPass& p = out.emplace_back(DraftPass{asks[part[0]].copy, uint32_t(l), 0, {}});
    p.used = pack(t, asks, part, &p.blocks);
  };
  // the ranges inside `range` (the table's size: the widest ranges of all) that hold no other of them, in table order
  const auto parts_of = [&](size_t range) {
    std::vector<size_t> parts;
    for (size_t l = 0; l < t.lists.size(); ++l) {
      const DraftList& x = t.lists[l];
      if (l > 0 && x.same_range(t.lists[l - 1])) continue;
      if (range != t.lists.size() && (x.same_range(t.lists[range]) || !x.inside(t.lists[range]))) continue;
      bool widest = true;
      for (size_t o = 0; o < t.lists.size() && widest; ++o) {
        const DraftList& y = t.lists[o];
        const bool in_range = range == t.lists.size() || (!y.same_range(t.lists[range]) && y.inside(t.lists[range]));
        widest = !(in_range && !y.same_range(x) && x.inside(y));
      }
      if (widest) parts.push_back(l);
    }
    return parts;
  };
  const auto split = [&](size_t range) {   // a pass a part, where the parts hold every request
    const std::vector<size_t> parts = parts_of(range);
    std::vector<std::vector<uint32_t>> by(parts.size());
    for (const uint32_t i : of) {
      size_t p = 0;
      while (p < parts.size() && !t.lists[parts[p]].binds(asks[i].slot)) ++p;
      if (p == parts.size()) return false;
      by[p].push_back(i);
    }
    for (std::vector<uint32_t>& part : by) place(t, asks, std::move(part), out);
    return true;
  };
  size_t range = 0;
  while (range < t.lists.size() && !binds_all(t.lists[range])) ++range;
  if (range == t.lists.size()) {
    require(split(range), "a request is outside every list's requests");
    return;
  }
  if (const size_t l = list_for(t, range, asks, of); l != t.lists.size()) return emit(l, of);
  if (split(range)) return;
  // the longest run from the first request on that one of the range's lists holds, then the rest
  size_t n = of.size() - 1, l = t.lists.size();
  for (; n > 0; --n)
    if (l = list_for(t, range, asks, std::span(of).first(n)); l != t.lists.size()) break;
  require(n > 0, "a request's block fits none of its lists");
  emit(l, std::span(of).first(n));
  place(t, asks, std::vector<uint32_t>(of.begin() + n, of.end()), out);
}

}  // namespace draft_pass_detail

// Why `t` is no table (the rules above DraftTable), or null.
constexpr const char* draft_table_error(const DraftTable& t) {
  if (t.cards == 0 || t.edge == 0 || t.deepest == 0) return "no cards, edge or deepest block";
  for (size_t i = 0; i < t.lists.size(); ++i) {
    const DraftList& l = t.lists[i];
    if (l.rows == 0 || l.rows % t.edge != 0) return "a list's rows are not row blocks";
    if (l.span == 0 || l.holds == 0 || l.holds > l.span) return "a list holds no request, or more than it binds";
    if (l.rows < std::min(t.deepest, t.edge)) return "a list is shorter than a block";
    for (size_t o = 0; o < i; ++o) {
      const DraftList& p = t.lists[o];
      if (p.same_range(l)) {
        if (o + 1 != i && !t.lists[i - 1].same_range(l)) return "a range's lists are not together";
        if (o + 1 == i && (p.rows > l.rows || (p.rows == l.rows && p.holds >= l.holds)))
          return "a range's lists are not ascending by rows, and by the requests held where the rows are the same";
      } else if (l.inside(p)) {
        return "a range comes after one that holds it";
      } else if (!p.inside(l) && l.first < p.first + p.span && p.first < l.first + l.span) {
        return "two ranges overlap";
      }
    }
  }
  return nullptr;
}

// The passes of one round: every ask in exactly one pass, a copy's asks on that copy's passes, the copies ascending.
// Throws std::invalid_argument on a table that is none, a block of no rows or more than the deepest, a request twice on
// a copy, or a request no list binds.
constexpr std::vector<DraftPass> draft_passes(const DraftTable& t, std::span<const DraftAsk> asks) {
  using draft_pass_detail::require;
  if (const char* why = draft_table_error(t)) require(false, why);
  std::vector<uint32_t> copies;
  for (size_t i = 0; i < asks.size(); ++i) {
    require(asks[i].rows >= 1 && asks[i].rows <= t.deepest, "a block of no rows, or of more than the deepest");
    for (size_t o = 0; o < i; ++o)
      require(asks[o].copy != asks[i].copy || asks[o].slot != asks[i].slot, "a request asks twice");
    if (std::ranges::find(copies, asks[i].copy) == copies.end()) copies.push_back(asks[i].copy);
  }
  std::ranges::sort(copies);
  std::vector<DraftPass> out;
  for (const uint32_t c : copies) {
    std::vector<uint32_t> of;
    for (size_t i = 0; i < asks.size(); ++i)
      if (asks[i].copy == c) of.push_back(uint32_t(i));
    draft_pass_detail::place(t, asks, std::move(of), out);
  }
  return out;
}

// The most requests one pass of the table drafts.
constexpr uint32_t draft_pass_holds(const DraftTable& t) {
  uint32_t n = 0;
  for (const DraftList& l : t.lists) n = std::max(n, l.holds);
  return n;
}

}  // namespace runtime
