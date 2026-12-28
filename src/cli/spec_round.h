#pragma once
// What the serving adapters of every model ask when their requests' rounds are planned (server/draft_round.h).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <print>
#include <string_view>

#include "runtime/buffer_sizes.h"
#include "server/round_ways.h"
#include "server/spec_accept.h"

namespace cli {

// The nodes a request at position n may verify, k drafts of whose are sure to fit: its rows take a position each, and of
// several requests each keeps to the pages it holds.
template <class Engine>
uint32_t tree_room(const Engine& eng, uint32_t slot, uint32_t n, uint32_t k, uint32_t room) {
  if (eng.slots() == 1) return room;
  const uint32_t held = eng.pages_held(slot) * runtime::kKvPage;
  return std::max(k, std::min(room, held > n + 1 ? held - n - 1 : 0));
}
// Whether rounds may verify draft trees where the engine takes them: B70_DFLASH_TREE is not off.
inline bool trees_on() {
  const char* env = std::getenv("B70_DFLASH_TREE");
  return !(env && std::string_view(env) == "off");
}
// Whether a server takes the ways of its rounds from its own rounds' times (server/round_ways.h): with B70_ROUND_WAYS=on.
// Without it they stay the model's tables', and its steps are priced at the tables' figures.
inline bool ways_learn() {
  const char* env = std::getenv("B70_ROUND_WAYS");
  return env && std::string_view(env) == "on";
}
// A serving adapter's ways with their clock: a round's time runs from the end of the round before it, the host's work
// between the two included, and a way the server changes is one line of its log.
class ServedWays {
 public:
  using Way = server::RoundWays::Way;
  explicit ServedWays(server::RoundWays ways) : ways_(std::move(ways)) {}
  bool is(Way w, uint32_t requests, bool free = true) const { return ways_.is(w, requests, free); }
  void beside() { ways_.beside(); }
  void wrote(uint32_t requests, uint32_t ids) {
    const auto now = std::chrono::steady_clock::now();
    const double ms = std::chrono::duration<double, std::milli>(now - end_).count();
    end_ = now;
    if (ways_.wrote(requests, ids, ms)) std::print(stderr, "spec: {}\n", ways_.changed());
  }

 private:
  server::RoundWays ways_;
  std::chrono::steady_clock::time_point end_{};
};
// The temperature a request's drafts are drawn at: 0 where the target takes the best id it may, whatever its noise.
inline float draft_temperature(const server::Sampling& s) {
  return s.greedy || s.top_k == 1 ? 0.0f : server::dflash_temperature(s);
}

}  // namespace cli
