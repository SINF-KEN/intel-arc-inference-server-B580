#pragma once
#include <algorithm>
#include <cstdint>

// The target rows a DFlash 2 drafter reads of a prompt call: staged by the pass, request after request, then projected
// into each request's ring. One rule for the walk that stages them and for the plan that sizes the staging.
namespace runtime {

struct StagedTaps {
  uint32_t from = 0, rows = 0;   // positions [from, from + rows)
};
// Of the call's rows [base, base + n) of a request: those inside the drafter's `window` of its snapshot point (`snap`;
// 0: of the call's end, or of `reach`, the point past it that a drafter goes on from next), and on to the call's end.
// Where they start past `base` rows of the prompt are left out, and the caller empties the request's ring first: a slot of
// it holds the newest position staged there, so one of an earlier position would be read as one of those left out.
constexpr StagedTaps staged_taps(uint32_t base, uint32_t n, uint32_t snap, uint32_t reach, uint32_t window) {
  const uint64_t end = uint64_t(base) + n, to = snap ? snap : std::max<uint64_t>(end, reach);
  const uint64_t from = std::min(end, to > window ? std::max<uint64_t>(base, to - window) : base);
  return {uint32_t(from), uint32_t(end - from)};
}
// The most rows a call of up to `seqs` requests stages: `past` the rows a request's call may hold behind its snapshot
// point; never more than the call's rows.
constexpr uint32_t most_staged_taps(uint32_t window, uint32_t seqs, uint32_t past, uint32_t call_rows) {
  return uint32_t(std::min<uint64_t>(seqs * (uint64_t(window) + past), call_rows));
}

}  // namespace runtime
