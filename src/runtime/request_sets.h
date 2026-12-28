#pragma once
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <span>
#include <stdexcept>
#include <vector>

// Which command lists over several requests' own memory are recorded, for an engine that serves more requests than one
// list binds: a list is recorded over the memory of a set of requests (a drafter's rings, say) and serves every step
// whose requests are among them. RequestSets keeps the sets; the caller keeps the lists, one a set at the same index.
// Host only (tests/runtime/draft_pass_test.cc).
namespace runtime {

class RequestSets {
 public:
  // Where a step's list is: entry `at` of the caller's lists; `record`: it is new, or its set is another now, and the
  // caller records it over of(at) before it runs.
  struct Place {
    size_t at = 0;
    bool record = false;
  };

  // `requests`: how many the engine serves; `most`: the sets kept. A set past them takes the place of the one used
  // longest ago, whose list has ended when `most` is more than the lists two rounds run.
  RequestSets(uint32_t requests, uint32_t most) : requests_(requests), most_(most) {
    if (requests == 0 || most == 0) throw std::invalid_argument("runtime::RequestSets: no requests, or no set to keep");
  }

  // The list of kind `kind` (lists of different kinds never stand for one another) whose set holds every one of
  // `slots`: the one used last, else a new one over them and, up to `size`, the lowest of the other requests.
  Place place(uint32_t kind, std::span<const uint32_t> slots, uint32_t size) {
    if (slots.empty() || slots.size() > size) throw std::invalid_argument("runtime::RequestSets: no request, or more than a list binds");
    for (size_t i = 0; i < slots.size(); ++i)
      if (slots[i] >= requests_ || std::ranges::contains(slots.first(i), slots[i]))
        throw std::invalid_argument("runtime::RequestSets: a request that is not there, or one twice");
    size_t best = sets_.size();
    for (size_t i = 0; i < sets_.size(); ++i)
      if (sets_[i].kind == kind && (best == sets_.size() || sets_[i].used > sets_[best].used) &&
          std::ranges::all_of(slots, [&](uint32_t s) { return std::ranges::binary_search(sets_[i].of, s); }))
        best = i;
    const bool record = best == sets_.size();
    if (record) {
      Set n{kind, 0, {slots.begin(), slots.end()}};
      for (uint32_t s = 0; s < requests_ && n.of.size() < size; ++s)
        if (!std::ranges::contains(slots, s)) n.of.push_back(s);
      std::ranges::sort(n.of);
      if (sets_.size() < most_) {
        sets_.push_back(std::move(n));
      } else {
        best = size_t(std::ranges::min_element(sets_, {}, &Set::used) - sets_.begin());
        sets_[best] = std::move(n);
      }
    }
    sets_[best].used = ++clock_;
    return {best, record};
  }
  // The requests of entry `at`, ascending: the list's block z is request of(at)[z].
  const std::vector<uint32_t>& of(size_t at) const { return sets_.at(at).of; }
  // The block of `slot` in entry `at`, whose set holds it.
  uint32_t block(size_t at, uint32_t slot) const {
    const std::vector<uint32_t>& v = of(at);
    const auto it = std::ranges::lower_bound(v, slot);
    if (it == v.end() || *it != slot) throw std::logic_error("runtime::RequestSets: the list does not bind the request");
    return uint32_t(it - v.begin());
  }
  size_t size() const { return sets_.size(); }

 private:
  struct Set {
    uint32_t kind = 0;
    uint64_t used = 0;
    std::vector<uint32_t> of;
  };
  uint32_t requests_, most_;
  uint64_t clock_ = 0;
  std::vector<Set> sets_;
};

}  // namespace runtime
