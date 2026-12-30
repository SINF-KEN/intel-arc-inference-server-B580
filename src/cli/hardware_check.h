#pragma once
// The CLIs run on 1, 2 or 4 Intel Arc Pro B70/B65/B60, Arc B580 or D270 cards (with 3 visible, the best P2P pair is used).
// Multi-card modes require same card model and bidirectional peer access per pair. All cards use the B70's
// kernels and grid shapes (bmg-g21 for the B60 and B580, cri for the D270).
#include <algorithm>
#include <array>
#include <cstdint>
#include <format>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "l0/gpu_info.h"

namespace cli {

enum class CardSupport { Full, Experimental };

struct CardModel {
  uint32_t device_id;
  const char* name;
  CardSupport support;
};
inline constexpr uint32_t kIntelVendor = 0x8086;
inline constexpr CardModel kCardModels[] = {
    {0xE223, "Intel Arc Pro B70", CardSupport::Full},
    {0xE222, "Intel Arc Pro B65", CardSupport::Full},
    {0xE211, "Intel Arc Pro B60", CardSupport::Full},
    {0xE20B, "Intel Arc B580", CardSupport::Experimental},
    // Crescent Island
    {0x674C, "Intel D270", CardSupport::Experimental},
    {0x674D, "Intel D270", CardSupport::Experimental},
    {0x674E, "Intel D270", CardSupport::Experimental},
    {0x674F, "Intel D270", CardSupport::Experimental},
    {0x6750, "Intel D270", CardSupport::Experimental},
    {0x6751, "Intel D270", CardSupport::Experimental},
    {0x6754, "Intel D270", CardSupport::Experimental},
    {0x6755, "Intel D270", CardSupport::Experimental},
    {0x6756, "Intel D270", CardSupport::Experimental},
};

using CardPair = std::array<uint32_t, 2>;

// The pair of cards a two-card mode runs on: the best pair of the hardware gate (cards 0 and 1 before it ran).
inline CardPair active_pair = {0, 1};

struct Hardware {
  uint32_t cards = 0;       // active cards usable by the engine: 1, 2 or 4
  std::string no_peer;      // why only one of two or three visible cards is usable ("" otherwise)
  uint32_t visible = 0;     // visible supported cards before 2-of-3 reduction
  size_t card_bytes = 0;    // smallest active card's memory (zeDeviceGetMemoryProperties)
  bool experimental = false;
  std::vector<l0::GpuInfo> gpus;
  std::vector<CardPair> pairs;      // {} for 1 card; {{a,b}} for 2 or 3 cards; {{a,b},{c,d}} for 4 cards
  std::vector<double> pair_bw_gbps; // measured min bidirectional bandwidth per selected pair (3 or 4 cards)
  uint32_t driver_build = 0;        // compute-runtime's build number (l0::Context::driver_build), 0 unknown
};

inline std::string hex4(uint32_t v) {
  std::string b;
  b = std::format("0x{:04X}", v);
  return b;
}

inline const CardModel* card_model(uint32_t id) {
  for (const CardModel& model : kCardModels)
    if (model.device_id == id) return &model;
  return nullptr;
}

inline std::string card_line(const l0::GpuInfo& gpu, uint32_t index) {
  const CardModel* model = card_model(gpu.device_id);
  const uint32_t v = gpu.guc_version;
  return std::format("card {}: {} ({}), {} Xe-cores, {} EUs, {} MHz, {:.1f} GB{}", index,
                     model ? model->name : gpu.name, hex4(gpu.device_id), gpu.xe_cores, gpu.eus,
                     gpu.max_clock_mhz, gpu.memory_bytes / 1e9,
                     v ? std::format(", GuC interface {}.{}.{}", v >> 16, (v >> 8) & 0xff, v & 0xff) : "");
}

inline void validate_visible_gpus(const std::vector<l0::GpuInfo>& gpus) {
  if (gpus.empty())
    throw std::runtime_error("no GPU: Level Zero shows none (is ZE_AFFINITY_MASK hiding the cards?) - b70 supports "
                             "the Intel Arc Pro B70, B65 and B60, Arc B580 and the D270");
  if (gpus.size() > 4)
    throw std::runtime_error(std::to_string(gpus.size()) + " GPUs visible: b70 supports 1, 2 or 4 Intel Arc Pro B70, "
                             "B65, B60, Arc B580 or D270 cards - pick them with ZE_AFFINITY_MASK (e.g. ZE_AFFINITY_MASK=0,1,2,3)");
  for (size_t i = 0; i < gpus.size(); ++i) {
    const l0::GpuInfo& g = gpus[i];
    const std::string which = "GPU " + std::to_string(i) + " (" + g.name + ", device id " + hex4(g.device_id) + ")";
    if (g.vendor_id != kIntelVendor)
      throw std::runtime_error(which + " is not an Intel GPU (vendor " + hex4(g.vendor_id) +
                               "): b70 supports the Intel Arc Pro B70, B65 and B60, Arc B580 and the D270");
    const CardModel* m = card_model(g.device_id);
    if (m == nullptr)
      throw std::runtime_error(which + " is not a supported card: b70 supports the Intel Arc Pro B70, B65 and B60, Arc B580 "
                               "and the D270");
    if (i != 0 && g.device_id != gpus[0].device_id)
      throw std::runtime_error(std::string("cannot use an ") + card_model(gpus[0].device_id)->name + " with an " +
                               m->name + ": use one visible card (ZE_AFFINITY_MASK=0 or 1) or matching cards");
  }
}

inline bool peer_both(const std::vector<std::vector<bool>>& peer, uint32_t a, uint32_t b) {
  return peer[a][b] && peer[b][a];
}

// The three ways to split four cards into two pairs.
inline constexpr std::array<std::array<CardPair, 2>, 3> kMatchings = {{
    {{{0, 1}, {2, 3}}},
    {{{0, 2}, {1, 3}}},
    {{{0, 3}, {1, 2}}},
}};

// The card pairs worth timing with 3 or 4 visible cards: those that can be part of a usable choice.
inline std::vector<std::pair<uint32_t, uint32_t>> candidate_probe_pairs(uint32_t n_gpus,
                                                                        const std::vector<std::vector<bool>>& peer) {
  std::vector<std::pair<uint32_t, uint32_t>> out;
  const auto add_unique = [&](uint32_t a, uint32_t b) {
    if (std::find(out.begin(), out.end(), std::make_pair(a, b)) == out.end()) out.emplace_back(a, b);
  };
  if (n_gpus == 3) {
    for (uint32_t i = 0; i < 3; ++i)
      for (uint32_t j = i + 1; j < 3; ++j)
        if (peer_both(peer, i, j)) add_unique(i, j);
  } else if (n_gpus == 4) {
    for (const auto& m : kMatchings)
      if (peer_both(peer, m[0][0], m[0][1]) && peer_both(peer, m[1][0], m[1][1])) {
        add_unique(m[0][0], m[0][1]);
        add_unique(m[1][0], m[1][1]);
      }
  }
  return out;
}

// The pairing rule over the peer access matrix and the measured pair bandwidths (GB/s, symmetric); {} for one card, and for
// two or three no two of which can access each other's memory.
inline std::vector<CardPair> select_best_pairs(uint32_t n_gpus, const std::vector<std::vector<bool>>& peer,
                                               const std::vector<std::vector<double>>& bw,
                                               std::vector<double>* out_bw = nullptr) {
  constexpr double kTieMargin = 1.02;   // keep the first choice unless another beats it by more than probe jitter
  if (out_bw) out_bw->clear();
  if (n_gpus <= 1) return {};
  if (n_gpus == 2) {
    if (!peer_both(peer, 0, 1)) return {};
    return {{0, 1}};
  }
  if (n_gpus == 3) {
    bool have = false;
    CardPair best{};
    double best_bw = 0.0;
    for (uint32_t i = 0; i < 3; ++i)
      for (uint32_t j = i + 1; j < 3; ++j) {
        if (!peer_both(peer, i, j)) continue;
        if (!have || bw[i][j] > best_bw * kTieMargin) {
          have = true;
          best = {i, j};
          best_bw = bw[i][j];
        }
      }
    if (!have) return {};
    if (out_bw) out_bw->push_back(best_bw);
    return {best};
  }
  bool have = false;
  std::array<CardPair, 2> best{};
  double best_min = 0.0, best_sum = 0.0, best_b0 = 0.0, best_b1 = 0.0;
  for (const auto& m : kMatchings) {
    if (!peer_both(peer, m[0][0], m[0][1]) || !peer_both(peer, m[1][0], m[1][1])) continue;
    const double b0 = bw[m[0][0]][m[0][1]];
    const double b1 = bw[m[1][0]][m[1][1]];
    const double mn = std::min(b0, b1);
    const double sm = b0 + b1;
    if (!have || mn > best_min * kTieMargin || (mn >= best_min / kTieMargin && sm > best_sum * kTieMargin)) {
      have = true;
      best = m;
      best_min = mn;
      best_sum = sm;
      best_b0 = b0;
      best_b1 = b1;
    }
  }
  if (!have)
    throw std::runtime_error("four GPUs visible but no split into two pairs has peer access in both directions "
                             "(zeDeviceCanAccessPeer is false; docs/01-hardware.md) - select two with ZE_AFFINITY_MASK");
  if (out_bw) {
    out_bw->push_back(best_b0);
    out_bw->push_back(best_b1);
  }
  return {best[0], best[1]};
}

inline Hardware check_hardware(const std::vector<l0::GpuInfo>& gpus, const std::vector<std::vector<bool>>& peer,
                               const std::vector<std::vector<double>>& bw) {
  validate_visible_gpus(gpus);
  Hardware hw;
  hw.visible = uint32_t(gpus.size());
  hw.gpus = gpus;
  hw.pairs = select_best_pairs(hw.visible, peer, bw, &hw.pair_bw_gbps);
  hw.cards = hw.pairs.empty() ? 1u : (hw.visible == 4 ? 4u : 2u);
  if (hw.visible > 1 && hw.pairs.empty())
    hw.no_peer = std::string(hw.visible == 2 ? "the two visible cards cannot" : "no two of the three visible cards can") +
                 " access each other's memory (zeDeviceCanAccessPeer is false; docs/01-hardware.md)";
  for (size_t i = 0; i < gpus.size(); ++i)
    hw.experimental |= card_model(gpus[i].device_id)->support == CardSupport::Experimental;
  auto min_mem = [&](uint32_t idx) {
    const size_t m = gpus[idx].memory_bytes;
    if (hw.card_bytes == 0 || m < hw.card_bytes) hw.card_bytes = m;
  };
  if (hw.pairs.empty()) {
    min_mem(0);
  } else {
    for (const CardPair& p : hw.pairs) {
      min_mem(p[0]);
      min_mem(p[1]);
    }
  }
  return hw;
}

// GuC firmware 70.83.0, as the submission interface version it reports (1.46.0): the oldest one model over two cards runs on.
inline constexpr uint32_t kGucMinInterface = (1u << 16) | (46u << 8);

// One warning per card of a pair whose GuC reports an older interface than kGucMinInterface; one card and cards whose
// version could not be read get none.
inline std::vector<std::string> guc_warnings(const Hardware& hw) {
  std::vector<std::string> out;
  for (const CardPair& p : hw.pairs)
    for (uint32_t i : p) {
      const uint32_t v = hw.gpus[i].guc_version;
      if (v == 0 || v >= kGucMinInterface) continue;
      out.push_back(std::format(
          "warning: card {}: GuC firmware older than 70.83.0 (submission interface {}.{}.{}, 70.83.0 reports 1.46.0) - "
          "one model over two cards (--parallel tp) needs 70.83.0 or newer, or the driver can reset a card; update it: "
          "https://github.com/urakozz/intel-arc-inference-server/blob/main/docs/guc-firmware.md",
          i, v >> 16, (v >> 8) & 0xff, v & 0xff));
    }
  return out;
}

// The oldest compute-runtime supported: 26.44.40734 (with its IGC 2.43). Older ones are not supported (26.35
// miscompiles intel_sub_group_block_write_us8, which the prompt pass's K/V writers use).
inline constexpr uint32_t kDriverMinBuild = 40734;

// A warning when compute-runtime is older than 26.44; none when it is new enough or its build could not be read.
inline std::string driver_warning(uint32_t build) {
  if (build == 0 || build >= kDriverMinBuild) return {};
  return std::format("warning: Intel compute-runtime build {} is older than 26.44.40734 (libze-intel-gpu1); older drivers "
                     "are not supported and can compute wrong results - update it: "
                     "https://github.com/intel/compute-runtime/releases",
                     build);
}

// Convenience overload for single-bool 2-card/uniform tests: off-diagonal P2P entries share `peer`, 0 bandwidth.
inline Hardware check_hardware(const std::vector<l0::GpuInfo>& gpus, bool peer) {
  const size_t n = gpus.size();
  std::vector<std::vector<bool>> pm(n, std::vector<bool>(n, peer));
  for (size_t i = 0; i < n; ++i) pm[i][i] = false;
  const std::vector<std::vector<double>> bw(n, std::vector<double>(n, 0.0));
  return check_hardware(gpus, pm, bw);
}

}  // namespace cli
