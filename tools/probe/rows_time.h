#pragma once
// --time of probe_qwen_rows_step and probe_tp_rows_step: what every list a step with the DFlash 2 drafter can verify in
// costs by requests, rows and depth - the numbers of server::RowCost and MtpCost. In one load, for each stage `depth x
// requests`: the first `requests` slots are read on to `depth`, the others given back, then `rounds` turns over every
// arm (a round of each a turn, so all of them see the same clock and nearly the same depth); medians over the turns.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <functional>
#include <map>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

namespace rows_time {

struct Stage {
  uint32_t depth, requests;
};
// "4096x8,24000x4"
inline std::vector<Stage> stages(const std::string& s) {
  std::vector<Stage> v;
  std::istringstream in(s);
  for (std::string p; std::getline(in, p, ',');)
    v.push_back({uint32_t(std::stoul(p)), uint32_t(std::stoul(p.substr(p.find('x') + 1)))});
  return v;
}

// One round of n requests: every request drafts `drafted` ids, then k[s] of slot s's are verified.
// joined: one request's draft pass and verify in one submission (one card).
struct Arm {
  uint32_t drafted = 0;
  std::vector<uint32_t> k;
  bool joined = false;
  uint32_t rows() const {
    uint32_t r = 0;
    for (uint32_t x : k) r += x + 1;
    return r;
  }
};
struct Ms {
  double draft = 0, verify = 0, round = 0;
};

inline std::vector<Arm> arms(uint32_t requests, bool joined) {
  static const std::vector<std::pair<uint32_t, std::vector<uint32_t>>> kRows = {
      {1, {1, 2, 3, 4, 5, 6, 7, 8}},
      {2, {2, 3, 4, 5, 6, 7, 8, 9, 12, 14, 15, 16}},
      {3, {4, 8, 12, 16, 17, 24}},
      {4, {4, 5, 6, 7, 8, 12, 15, 16, 17, 24, 31, 32}},
      {8, {8, 9, 16, 24, 32}}};
  std::vector<Arm> v;
  if (joined) v.push_back({7, {7}, true});
  for (const auto& [n, rows] : kRows) {
    if (n > requests) continue;
    for (uint32_t r : rows) {
      Arm a{n == 8 || (n == 4 && r <= 16) ? 3u : 7u, std::vector<uint32_t>(n), false};
      for (uint32_t i = 0; i < r - n; ++i) ++a.k[i % n];
      v.push_back(std::move(a));
    }
  }
  return v;
}

inline double median(std::vector<double> v) {
  std::ranges::sort(v);
  return v.size() % 2 ? v[v.size() / 2] : (v[v.size() / 2 - 1] + v[v.size() / 2]) / 2;
}

// round(arm): one round over slots 0 .. k.size() - 1
inline void run(const Stage& st, uint32_t rounds, bool joined, std::function_ref<Ms(const Arm&)> round) {
  const std::vector<Arm> as = arms(st.requests, joined);
  std::vector<std::vector<double>> verify(as.size()), wall(as.size());
  std::map<std::pair<uint32_t, uint32_t>, std::vector<double>> draft;   // requests, drafts each
  for (uint32_t it = 0; it < rounds + 2; ++it)
    for (size_t i = 0; i < as.size(); ++i) {
      const Ms m = round(as[i]);
      if (it < 2) continue;
      verify[i].push_back(m.verify);
      wall[i].push_back(m.round);
      if (!as[i].joined) draft[{uint32_t(as[i].k.size()), as[i].drafted}].push_back(m.draft);
    }
  for (const auto& [key, v] : draft)
    std::printf("time depth %u requests %u draft %u: %.3f ms\n", st.depth, key.first, key.second, median(v));
  for (size_t i = 0; i < as.size(); ++i)
    std::printf("time depth %u requests %zu rows %u%s: %.3f ms, the round %.3f ms\n", st.depth, as[i].k.size(),
                as[i].rows(), as[i].joined ? " joined" : "", median(verify[i]), median(wall[i]));
  std::fflush(stdout);
}

}  // namespace rows_time
