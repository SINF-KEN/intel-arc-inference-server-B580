#pragma once
// b70-serve --prefix-cache-gb auto|N: how much SYSTEM RAM the prefix cache pins.
//
// The prefix cache is pinned host memory, not GPU memory: every prefill writes through to it
// and a restore copies back from it, so the card's size never limits it - the machine's RAM
// does. A cache sized past what the machine can spare starves everything else on it, and where its pages
// can be swapped it stops the cards (common/host_memory.h). `auto` therefore takes the smallest of
//   - 32 GiB (enough for ~500k positions of Qwen3.8 KV + snapshots),
//   - half of the machine's RAM,
//   - the RAM available when the cache is allocated (after the model is loaded) minus 8 GiB
//     of headroom for the server, the tokenizer, the OS and whatever else runs there,
// and turns the cache off below 4 GiB, where it would hold too little history to matter.
// Header-only and device-free: tests/cli/prefix_cache_size_test.cc feeds it /proc/meminfo
// text.
#include <algorithm>
#include <cstdint>
#include <format>
#include <string>

#include "common/host_memory.h"

namespace cli {

using common::HostMemory;
using common::host_memory;
using common::parse_meminfo;

struct PrefixCacheChoice {
  uint32_t gib = 0;   // 0 = off
  std::string why;    // for the startup line
};

constexpr uint64_t kGiB = uint64_t(1) << 30;
constexpr uint32_t kPrefixCacheMaxGiB = 32;
constexpr uint32_t kPrefixCacheMinGiB = 4;
constexpr uint64_t kPrefixCacheHeadroom = common::kHostKept;

inline PrefixCacheChoice auto_prefix_cache(const HostMemory& m) {
  if (!m.known) return {0, "auto: host RAM unknown, off"};
  const uint64_t half = m.total / 2;
  const uint64_t spare = m.available > kPrefixCacheHeadroom ? m.available - kPrefixCacheHeadroom : 0;
  const uint64_t most = std::min<uint64_t>(kPrefixCacheMaxGiB * kGiB, half);
  const uint64_t pick = std::min(most, spare) / kGiB;
  std::string why = std::format("auto: {:.0f} GiB RAM, {:.0f} GiB available", double(m.total) / kGiB,
                                double(m.available) / kGiB);
  if (pick < kPrefixCacheMinGiB) return {0, why + "; under " + std::to_string(kPrefixCacheMinGiB) +
                                                " GiB to spare, off"};
  if (spare < most)
    why += std::format("; {:d} instead of {:d} GiB, {:d} GiB stay free for the machine", pick, most / kGiB,
                       kPrefixCacheHeadroom / kGiB);
  return {uint32_t(pick), why};
}

// The warning about an explicit --prefix-cache-gb the machine cannot spare, with the size that it can (empty: it fits).
inline std::string prefix_cache_warning(uint32_t gib, const HostMemory& m) {
  if (gib == 0 || !m.known || uint64_t(gib) * kGiB + kPrefixCacheHeadroom <= m.available) return {};
  const uint64_t fits = m.available > kPrefixCacheHeadroom ? (m.available - kPrefixCacheHeadroom) / kGiB : 0;
  return std::format("--prefix-cache-gb {:d}: only {:.0f} GiB of host memory are available, and {:d} GiB should stay free "
                     "for the machine: --prefix-cache-gb {:d} fits. Short of memory the machine swaps, the cards stop "
                     "while it does, and the server gives parts of the cache back",
                     gib, double(m.available) / kGiB, kPrefixCacheHeadroom / kGiB, fits);
}

}  // namespace cli
