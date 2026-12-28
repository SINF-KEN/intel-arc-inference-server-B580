#pragma once
// The PCIe link a B70 card trains at, read from sysfs without root, for the one message that names it (--parallel tp
// across four cards). The card's GPU and the downstream port of its on-board switch read an internal 2.5 GT/s x1 that
// says nothing about the slot; the first parent above them whose link is not that one is the switch's upstream port, and
// the lowest current_link_speed from there up to the root port is the slot's.
#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <optional>
#include <regex>
#include <string>
#include <vector>

namespace cli {

namespace pcie_detail {
inline std::optional<std::string> read_word(const std::filesystem::path& p) {
  std::ifstream f(p);
  std::string s;
  if (!(f >> s)) return std::nullopt;
  return s;
}
inline bool is_bdf(const std::string& s) {
  static const std::regex re("^[0-9a-f]{4}:[0-9a-f]{2}:[0-9a-f]{2}\\.[0-9a-f]$");
  return std::regex_match(s, re);
}
}  // namespace pcie_detail

// The lowest current_link_speed (GT/s) of the upstream ports above `drm_card` ("card0") under `sysfs` (/sys), or nullopt
// when the links cannot be read.
inline std::optional<double> upstream_link_gts(const std::filesystem::path& sysfs, const std::string& drm_card) {
  namespace fs = std::filesystem;
  std::error_code ec;
  fs::path dev = fs::canonical(sysfs / "class" / "drm" / drm_card / "device", ec);
  if (ec) return std::nullopt;
  std::vector<fs::path> chain;   // the GPU first, then each parent up to the root port
  for (fs::path p = dev; pcie_detail::is_bdf(p.filename().string()); p = p.parent_path()) chain.push_back(p);
  std::optional<double> lowest;
  bool above_switch = false;
  for (size_t i = 1; i < chain.size(); ++i) {   // the GPU's own link is the internal one
    const auto speed = pcie_detail::read_word(chain[i] / "current_link_speed");
    const auto width = pcie_detail::read_word(chain[i] / "current_link_width");
    if (!speed) continue;
    const double gts = std::atof(speed->c_str());
    if (!above_switch && gts < 2.6 && width && *width == "1") continue;   // the switch's internal downstream port
    above_switch = true;
    lowest = lowest ? std::min(*lowest, gts) : gts;
  }
  return lowest;
}

// The lowest upstream link over every Intel card the drm class lists; nullopt when none can be read.
inline std::optional<double> slowest_card_link_gts(const std::filesystem::path& sysfs = "/sys") {
  namespace fs = std::filesystem;
  std::error_code ec;
  std::optional<double> lowest;
  for (const auto& e : fs::directory_iterator(sysfs / "class" / "drm", ec)) {
    const std::string name = e.path().filename().string();
    if (!std::regex_match(name, std::regex("^card[0-9]+$"))) continue;
    const auto vendor = pcie_detail::read_word(e.path() / "device" / "vendor");
    if (!vendor || *vendor != "0x8086") continue;
    if (const auto g = upstream_link_gts(sysfs, name)) lowest = lowest ? std::min(*lowest, *g) : *g;
  }
  return lowest;
}

// The refusal text of --parallel tp with four cards: on PCIe 3.0 (8 GT/s) with the link named.
inline std::string tp_four_cards_message(std::optional<double> link_gts) {
  if (link_gts && *link_gts > 7.5 && *link_gts < 8.5)
    return "tp across four cards is not supported (every layer would exchange its results over PCIe 3.0); use --parallel "
           "replica-tp";
  return "tp across four cards is not supported; use --parallel replica-tp";
}

}  // namespace cli
