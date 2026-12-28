#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <span>
#include <string>
#include <vector>

// What an engine's prompt call takes: the rules its prefill_runs checks the call by, before a run takes pages. Host only,
// so that tests/cli/prompt_calls_test.cc holds the scheduler's calls against the rules the engines read.
namespace runtime {

// One request's part of a call: its next `n` ids from position `pos`; `snap` (0: none) a snapshot point inside them.
struct CallRun {
  uint32_t slot = 0, pos = 0, n = 0, snap = 0;
};

struct CallRules {
  uint32_t slots = 1;              // the engine's requests
  uint32_t runs = 1;               // the most runs a call
  uint32_t rows = 0;               // a pass's rows
  uint32_t passes = 1;             // passes in flight a call
  bool lone_any = false;           // a run alone may be longer than the passes: the engine cuts it itself
  uint32_t snap_rows = 0;          // a snapshot point is at most so many rows before its run's end; 0: the call takes none
};
inline constexpr uint32_t kSnapAnywhere = UINT32_MAX;

// What is wrong with a call of `runs`, a request at most `max_len` positions; empty where the engine takes it.
inline std::string call_error(std::span<const CallRun> runs, const CallRules& rules, uint32_t max_len) {
  const auto slot = [](const CallRun& r) { return "request " + std::to_string(r.slot); };
  if (runs.empty() || runs.size() > rules.runs)
    return std::to_string(runs.size()) + " runs (1 to " + std::to_string(rules.runs) + ")";
  uint64_t rows = 0;
  for (size_t k = 0; k < runs.size(); ++k) {
    const CallRun& r = runs[k];
    if (r.slot >= rules.slots) return slot(r) + " of " + std::to_string(rules.slots);
    if (r.n == 0) return slot(r) + "'s run has no ids";
    for (size_t j = 0; j < k; ++j)
      if (runs[j].slot == r.slot) return slot(r) + " has two runs";
    if (uint64_t(r.pos) + r.n > max_len)
      return slot(r) + ": position " + std::to_string(r.pos) + " and " + std::to_string(r.n) + " ids exceed its " +
             std::to_string(max_len) + " positions";
    if (r.snap != 0 && (r.snap <= r.pos || r.snap >= r.pos + r.n || r.pos + r.n - r.snap > rules.snap_rows))
      return slot(r) + "'s snapshot point " + std::to_string(r.snap) + " in the rows " + std::to_string(r.pos) + " to " +
             std::to_string(r.pos + r.n);
    rows += r.n;
  }
  if (rows > uint64_t(rules.rows) * rules.passes && !(rules.lone_any && runs.size() == 1))
    return std::to_string(rows) + " rows exceed " + std::to_string(rules.passes) + " of " + std::to_string(rules.rows);
  return {};
}

// A pass's part: rows of the call's run `k` from position `pos`, at the pass's row row0.
struct CallPart {
  uint32_t k = 0, pos = 0, rows = 0, row0 = 0;
};
// Several runs over two passes in flight: they fill the first in order (`pass_cap`, 0: `rows`, its most rows), the run
// that does not fit splits on the 64-row grid, and what is left goes to the second. False: that does not fit it.
inline bool two_passes(std::span<const CallRun> runs, uint32_t rows, uint32_t pass_cap,
                       std::array<std::vector<CallPart>, 2>& parts) {
  uint32_t fill[2] = {0, 0};
  const uint32_t first = pass_cap != 0 ? std::min(rows, pass_cap) : rows;
  for (uint32_t k = 0; k < runs.size(); ++k) {
    uint32_t pos = runs[k].pos, left = runs[k].n, a = std::min(left, first - fill[0]);
    if (a < left) a = a / 64 * 64;
    if (a != 0) {
      parts[0].push_back({k, pos, a, fill[0]});
      fill[0] += a;
      pos += a;
      left -= a;
    }
    if (left == 0) continue;
    if (fill[1] + left > rows) return false;
    parts[1].push_back({k, pos, left, fill[1]});
    fill[1] += left;
  }
  return true;
}

}  // namespace runtime
