#pragma once
#include <algorithm>
#include <cstddef>
#include <span>
#include <vector>

namespace runtime::prefill {

// What the launches of one Context::group() may not share. The card runs them side by side, so a buffer one of them
// writes is no other's. A launch does not say which of its pointers it writes: a pointer two of them take is either
// among the group's `shared` ones (every launch only reads it, or each its own rows of it) or the group is refused.
// Compares pointers, not ranges: rows at two offsets of one buffer count as two buffers.
class GroupArgs {
 public:
  void begin(std::span<const void* const> shared) {
    shared_.assign(shared.begin(), shared.end());
    taken_.clear();
  }
  // One launch's pointer arguments (null ones are skipped): the first that an earlier launch of the group took too and
  // the group does not share, or null.
  const void* add(std::span<const void* const> ptrs) {
    const size_t before = taken_.size();
    for (const void* p : ptrs) {
      if (!p || std::ranges::find(shared_, p) != shared_.end()) continue;
      if (std::find(taken_.begin(), taken_.begin() + std::ptrdiff_t(before), p) != taken_.begin() + std::ptrdiff_t(before))
        return p;
      taken_.push_back(p);
    }
    return nullptr;
  }

 private:
  std::vector<const void*> shared_, taken_;
};

}  // namespace runtime::prefill
