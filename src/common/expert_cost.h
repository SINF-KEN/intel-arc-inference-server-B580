#pragma once
#include <algorithm>
#include <cmath>
#include <cstdint>

namespace common {

// Relative to the fully resident plain step. On a 12 GB B580 with 60% of experts on the host,
// one row took about 15 ms (7.04 ms resident) and eight took about 75 ms (11.74 ms resident).
inline double host_expert_share(double fraction) { return 2.0 * std::clamp(fraction, 0.0, 1.0); }

// Expected distinct routed experts per layer for `rows` tokens relative to 1 token: E * (1 - (1 - K / E)^rows) / K.
inline double expected_distinct_expert_scale(uint32_t rows, uint32_t experts, uint32_t top_k) {
  if (rows <= 1 || experts == 0 || top_k == 0 || top_k >= experts) return 1.0;
  const double keep = 1.0 - double(top_k) / double(experts);
  return double(experts) * (1.0 - std::pow(keep, double(rows))) / double(top_k);
}

}  // namespace common
