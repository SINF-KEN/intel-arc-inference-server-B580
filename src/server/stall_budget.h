#pragma once
// The stall budget of a prompt beside decode, host only. While requests decode, every prefill call between two steps
// holds all of them, so the scheduler (server/scheduler.h, pack_pass) gives such a call only the prompt rows that fit
// a time per step. A call's time is modelled per card as fixed + rows x per row, fitted to the calls measured there
// (PassCost: least squares with each older call weighing kPassCostDecay of the next; the fixed time is the pass's own
// cost whatever its rows - the launches of every layer, and on an expert cache in host memory the read ahead of each
// layer's missed experts). The rows are cut on the 64-position grid, where a prompt pass continues exactly as one
// pass from the start would (runtime/prefill_chunks.h, kRestoreGrid), so a prompt cut by the budget computes the bits
// it computes alone.
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace server {

// What a prompt call may hold the decoding requests for, a step (one card and tp alike), unless the call's fixed cost
// asks for more (kStallFixedFactor).
inline constexpr double kStallBudgetMs = 200;
// A cut call's budget is at least this many times the call's fitted fixed cost, so that cost stays at or under a
// quarter of each call: Qwen4-35B-A3B tp's calls cost ~130 ms whatever their rows, over half of a 200 ms budget. An
// engine may set its own (BatchEngineIface::stall_factor).
inline constexpr double kStallFixedFactor = 4;
inline constexpr uint32_t kStallGrid = 64;   // runtime::kRestoreGrid
inline constexpr double kPassCostDecay = 0.75;

class PassCost {
 public:
  // A prefill call of `rows` prompt rows took `ms`.
  void add(uint32_t rows, double ms) {
    if (rows == 0) return;
    const double r = rows;
    w_ = w_ * kPassCostDecay + 1;
    r_ = r_ * kPassCostDecay + r;
    t_ = t_ * kPassCostDecay + ms;
    rr_ = rr_ * kPassCostDecay + r * r;
    rt_ = rt_ * kPassCostDecay + r * ms;
    const double mr = r_ / w_, mt = t_ / w_, var = rr_ / w_ - mr * mr;
    // rows that differ by less than a grid step say nothing about the fixed time: it stays, the rest is per row
    if (var > double(kStallGrid) * kStallGrid) {
      const double b = (rt_ / w_ - mr * mt) / var;
      if (b > 0) {
        fixed_ = std::max(0.0, mt - b * mr);
        row_ = (mt - fixed_) / mr;
        return;
      }
    }
    fixed_ = std::min(fixed_, mt);
    row_ = (mt - fixed_) / mr;
  }
  bool known() const { return w_ > 0; }
  double fixed_ms() const { return fixed_; }
  double row_ms() const { return row_; }
  // The rows a call may take within `budget_ms`: a multiple of kStallGrid, at least one, and never below the rows
  // whose time equals the fixed time (a call of fewer would spend most of its time on the pass itself, and a prompt
  // cut so would take over twice its time). Unknown (nothing measured yet): no cut.
  uint32_t rows_within(double budget_ms) const {
    if (!known()) return UINT32_MAX;
    if (row_ <= 0) return UINT32_MAX;
    const double fit = (budget_ms - fixed_) / row_, floor = fixed_ / row_;
    const double r = std::max(fit, std::ceil(floor / kStallGrid) * kStallGrid);
    if (r >= double(UINT32_MAX - kStallGrid)) return UINT32_MAX;
    return std::max<uint32_t>(kStallGrid, uint32_t(r) / kStallGrid * kStallGrid);
  }
  // The rows a call beside decode takes: rows_within the stall budget, or `factor` x the fixed time where that is
  // longer.
  uint32_t rows_beside(double stall_ms, double factor = kStallFixedFactor) const {
    return rows_within(std::max(stall_ms, factor * fixed_));
  }

 private:
  double w_ = 0, r_ = 0, t_ = 0, rr_ = 0, rt_ = 0;   // the decayed sums: weight, rows, ms, rows^2, rows x ms
  double fixed_ = 0, row_ = 0;
};

}  // namespace server
