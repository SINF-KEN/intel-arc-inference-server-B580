// Host-only topology pairing and 1/2/3/4-card hardware rule checks (no GPU needed).
#include <cstdio>
#include <string>
#include <vector>
#include "check.h"
#include "cli/hardware_check.h"

namespace {

l0::GpuInfo make_b70(size_t bytes = 32530000000ull) {
  l0::GpuInfo g;
  g.vendor_id = 0x8086;
  g.device_id = 0xE223;
  g.name = "Intel(R) Graphics [0xe223]";
  g.xe_cores = 32;
  g.eus = 256;
  g.max_clock_mhz = 2800;
  g.memory_bytes = bytes;
  return g;
}

template <class Fn>
bool says(Fn&& fn, const std::string& want) {
  try {
    fn();
  } catch (const std::runtime_error& e) {
    return std::string(e.what()).find(want) != std::string::npos;
  }
  return false;
}

std::vector<std::vector<bool>> full_peer(uint32_t n) {
  std::vector<std::vector<bool>> p(n, std::vector<bool>(n, true));
  for (uint32_t i = 0; i < n; ++i) p[i][i] = false;
  return p;
}

}  // namespace

int main() {
  // 0. A D270 runs its own kernel build only; every card id of the D270's in the table is one.
  for (const cli::CardModel& m : cli::kCardModels) {
    const bool d270 = std::string(m.name) == "Intel D270";
    CHECK(l0::is_d270(m.device_id) == d270);
    CHECK(l0::runs_build(m.device_id, "cri"));
    CHECK(l0::runs_build(m.device_id, "bmg-g31") == !d270);
    CHECK(l0::runs_build(m.device_id, "unknown") == !d270);
  }

  // 1. Switch-local 4-card topology: {0,2} and {1,3} share fast switches (24 GB/s) vs slow root complex (11 GB/s).
  {
    const auto gpus = std::vector<l0::GpuInfo>(4, make_b70());
    const auto peer = full_peer(4);
    std::vector<std::vector<double>> bw(4, std::vector<double>(4, 11.0));
    bw[0][2] = bw[2][0] = 24.0;
    bw[1][3] = bw[3][1] = 23.5;
    const auto hw = cli::check_hardware(gpus, peer, bw);
    CHECK_EQ(hw.cards, 4u);
    CHECK_EQ(hw.visible, 4u);
    CHECK_EQ(hw.pairs.size(), 2u);
    CHECK_EQ(hw.pairs[0][0], 0u);
    CHECK_EQ(hw.pairs[0][1], 2u);
    CHECK_EQ(hw.pairs[1][0], 1u);
    CHECK_EQ(hw.pairs[1][1], 3u);
    CHECK(hw.pair_bw_gbps[0] > 23.9 && hw.pair_bw_gbps[1] > 23.4);
  }

  // 2. Bottleneck pair bandwidth wins over higher sum: M0={(0,1),(2,3)} = (24,10) min=10 vs M2={(0,3),(1,2)} = (16,16) min=16.
  {
    const auto gpus = std::vector<l0::GpuInfo>(4, make_b70());
    const auto peer = full_peer(4);
    std::vector<std::vector<double>> bw(4, std::vector<double>(4, 10.0));
    bw[0][1] = bw[1][0] = 24.0;
    bw[0][3] = bw[3][0] = 16.0;
    bw[1][2] = bw[2][1] = 16.0;
    const auto hw = cli::check_hardware(gpus, peer, bw);
    CHECK_EQ(hw.pairs[0][0], 0u);
    CHECK_EQ(hw.pairs[0][1], 3u);
    CHECK_EQ(hw.pairs[1][0], 1u);
    CHECK_EQ(hw.pairs[1][1], 2u);
  }

  // 3. Asymmetric one-way P2P disqualifies M0/M1; only M2 has bidirectional P2P on both pairs.
  {
    const auto gpus = std::vector<l0::GpuInfo>(4, make_b70());
    std::vector<std::vector<bool>> peer(4, std::vector<bool>(4, false));
    peer[0][1] = true; peer[1][0] = false;   // one-way only -> invalid
    peer[2][3] = true; peer[3][2] = true;
    peer[0][3] = peer[3][0] = true;
    peer[1][2] = peer[2][1] = true;
    std::vector<std::vector<double>> bw(4, std::vector<double>(4, 20.0));
    const auto hw = cli::check_hardware(gpus, peer, bw);
    CHECK_EQ(hw.pairs[0][0], 0u);
    CHECK_EQ(hw.pairs[0][1], 3u);
    CHECK_EQ(hw.pairs[1][0], 1u);
    CHECK_EQ(hw.pairs[1][1], 2u);
  }

  // 4. Tie within 2% hysteresis preserves canonical order {(0,1),(2,3)}.
  {
    const auto gpus = std::vector<l0::GpuInfo>(4, make_b70());
    const auto peer = full_peer(4);
    std::vector<std::vector<double>> bw(4, std::vector<double>(4, 24.0));
    bw[0][2] = bw[2][0] = 24.2;
    bw[1][3] = bw[3][1] = 24.2;
    const auto hw = cli::check_hardware(gpus, peer, bw);
    CHECK_EQ(hw.pairs[0][0], 0u);
    CHECK_EQ(hw.pairs[0][1], 1u);
    CHECK_EQ(hw.pairs[1][0], 2u);
    CHECK_EQ(hw.pairs[1][1], 3u);
  }

  // 5. No valid disjoint P2P matching refuses cleanly.
  {
    const auto gpus = std::vector<l0::GpuInfo>(4, make_b70());
    std::vector<std::vector<bool>> peer(4, std::vector<bool>(4, false));
    peer[0][1] = peer[1][0] = true;   // only 1 pair works -> cannot pair remaining {2,3}
    CHECK(says([&] { (void)cli::check_hardware(gpus, peer, {}); }, "no split into two pairs has peer access"));
  }

  // 6. Three cards pick the strongest bidirectional P2P pair and use its smaller memory.
  {
    const std::vector<l0::GpuInfo> gpus = {make_b70(32530000000ull), make_b70(31000000000ull), make_b70(32500000000ull)};
    const auto peer = full_peer(3);
    std::vector<std::vector<double>> bw(3, std::vector<double>(3, 12.0));
    bw[0][2] = bw[2][0] = 24.0;
    const auto hw = cli::check_hardware(gpus, peer, bw);
    CHECK_EQ(hw.cards, 2u);
    CHECK_EQ(hw.visible, 3u);
    CHECK_EQ(hw.pairs.size(), 1u);
    CHECK_EQ(hw.pairs[0][0], 0u);
    CHECK_EQ(hw.pairs[0][1], 2u);
    CHECK_EQ(hw.card_bytes, 32500000000ull);
  }

  // 7. Three cards without any bidirectional P2P pair are one usable card; >4 refuses naming ZE_AFFINITY_MASK.
  {
    const auto gpus3 = std::vector<l0::GpuInfo>(3, make_b70());
    std::vector<std::vector<bool>> peer3(3, std::vector<bool>(3, false));
    peer3[0][1] = true;   // one-way only
    const auto hw = cli::check_hardware(gpus3, peer3, {});
    CHECK(hw.cards == 1 && hw.pairs.empty() && hw.no_peer.find("no two of the three visible cards can access") == 0);
    const auto gpus5 = std::vector<l0::GpuInfo>(5, make_b70());
    CHECK(says([&] { (void)cli::check_hardware(gpus5, true); }, "ZE_AFFINITY_MASK"));
  }

  // 8. GuC firmware: a pair whose cards report an interface older than 1.46.0 (GuC 70.83.0) warns per card with the
  //    update doc; 1.46.0, an unread version (0) and one card warn nothing.
  {
    auto old = make_b70();
    old.guc_version = (1u << 16) | (30u << 8) | 1u;   // GuC 70.58.0
    auto ok = make_b70();
    ok.guc_version = (1u << 16) | (46u << 8);       // GuC 70.83.0
    const auto two_old = cli::guc_warnings(cli::check_hardware({old, old}, true));
    CHECK_EQ(two_old.size(), 2u);
    CHECK(two_old[1].find("card 1: GuC firmware older than 70.83.0 (submission interface 1.30.1") != std::string::npos);
    CHECK(two_old[0].find("docs/guc-firmware.md") != std::string::npos);
    CHECK_EQ(cli::guc_warnings(cli::check_hardware({ok, old}, true)).size(), 1u);
    CHECK(cli::guc_warnings(cli::check_hardware({ok, ok}, true)).empty());
    // compute-runtime older than 26.44.40734 warns; 26.44 and later, and an unread build, do not
    CHECK(cli::driver_warning(39758).find("39758 is older than 26.44.40734") != std::string::npos);
    CHECK(cli::driver_warning(40196).starts_with("warning: "));
    CHECK(cli::driver_warning(40734).empty() && cli::driver_warning(41415).empty() && cli::driver_warning(0).empty());
    CHECK(cli::guc_warnings(cli::check_hardware({make_b70(), make_b70()}, true)).empty());
    CHECK(cli::guc_warnings(cli::check_hardware({old}, true)).empty());
    CHECK(cli::card_line(ok, 0).ends_with(", 32.5 GB, GuC interface 1.46.0"));
  }

  std::printf("hardware_pair_test: all 3-card and 4-card pairing checks passed\n");
  return 0;
}
