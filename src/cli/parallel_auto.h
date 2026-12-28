#pragma once
// Decided before the load: the mode --parallel auto takes, for b70-serve and b70-decode alike, and from the checkpoint's
// config.json whether l0-int8 runs on the int8 context.
#include <array>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <print>
#include <sstream>
#include <string>

#include "cli/pipeline_args.h"
#include "common/enum_reflect.h"
#include "common/json.h"
#include "loader/loader.h"
#include "model/model_desc.h"

namespace cli {

// whether l0-int8 on the checkpoint at `path` runs on the int8 context (cli::int8_pass_kv) - a dense model.
// Read before any device from config.json's architectures[0]; a path or config that does not read counts as dense
// (the load reports it by name), an architecture the Qwen family does not know (Flash-Next, Kolibri: their own flows
// decide l0-int8) as not.
inline bool int8_context_model(const std::string& path) {
  std::string snap;
  try {
    snap = loader::resolve_snapshot(path);
  } catch (const std::exception&) {
    return true;
  }
  std::ifstream f(snap + "config.json");
  if (!f) return true;
  std::stringstream ss;
  ss << f.rdbuf();
  const common::json::Value config = common::json::parse(ss.str());
  const common::json::Value* archs = config.find("architectures");
  if (!archs || !archs->is_array() || archs->arr().empty() || !archs->arr()[0].is_string()) return true;
  try {
    (void)model::desc_for_architecture(archs->arr()[0].str());
    return true;
  } catch (const std::exception&) {
    return false;
  }
}

// --parallel auto, one rule for every model: two cards where two usable ones are there and the model runs on two, with one
// request as with several. The prompt pass, the KV cache, the asked context and the images have no part in it: tensor
// parallel runs them all, and its context is the longer one.
struct ParallelModel {
  const char* name;
  bool tp;               // runs split over two cards
  bool one_card;         // runs on one card
  uint32_t pairs_from;   // four cards: two pairs from this many requests on, each running half of them (0: no replica-tp)
};
inline constexpr ParallelModel kParallelQwen38{"Qwen3.8-27B", true, true, 2};
inline constexpr ParallelModel kParallelQwen4{"Qwen4-35B-A3B", true, true, 2};
inline constexpr ParallelModel kParallelFlashNext{"Qwen3.8-Flash-Next", true, false, 2};
inline constexpr ParallelModel kParallelInkling{"Inkling 2 Mini", true, true, 3};   // a pair's page pool takes two requests or more
inline constexpr ParallelModel kParallelMuse{"Muse Glimmer 1.5", true, true, 0};
inline constexpr ParallelModel kParallelD1{"d1", false, true, 0};
inline constexpr std::array kParallelModels{kParallelQwen38,  kParallelQwen4, kParallelFlashNext,
                                            kParallelInkling, kParallelMuse,  kParallelD1};

struct ParallelChoice {
  Parallel mode;
  std::string why;
};
// `cards` usable ones (Hardware::cards), `no_peer` why more visible ones are not (Hardware::no_peer); `one_card_only`: an
// asked option that runs on one card alone, with its reason ("" none).
inline ParallelChoice choose_parallel(const ParallelModel& m, uint32_t cards, uint32_t requests,
                                      const std::string& no_peer = "", const std::string& one_card_only = "") {
  if (m.one_card && !one_card_only.empty()) return {Parallel::One, one_card_only};
  if (!m.tp) return {Parallel::One, std::string(m.name) + " runs on one card"};
  if (cards < 2) return {Parallel::One, no_peer.empty() ? "one card visible" : no_peer};
  if (cards == 4 && m.pairs_from != 0 && requests >= m.pairs_from)
    return {Parallel::ReplicaTp, "four cards: two pairs, every layer split over each pair's two"};
  return {Parallel::Tp, cards == 4 ? "every layer split over one pair of the four cards" : "every layer split over both cards"};
}
// The mode to run: the asked one, or auto's, said in one line.
inline Parallel resolve_parallel(Parallel asked, const ParallelModel& m, uint32_t cards, uint32_t requests,
                                 const std::string& no_peer = "", const std::string& one_card_only = "") {
  if (asked != Parallel::Auto) return asked;
  const ParallelChoice c = choose_parallel(m, cards, requests, no_peer, one_card_only);
  std::print(stderr, "parallel: auto -> {} ({})\n", common::enum_name(c.mode), c.why);
  return c.mode;
}

}  // namespace cli
