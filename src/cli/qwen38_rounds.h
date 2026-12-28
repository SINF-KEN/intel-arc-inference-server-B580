#pragma once
// Qwen3.8-27B's figures for the planner of its rounds beside the DFlash 2 drafter (server/round_planner.h): what its row
// lists and draft passes take, ms, int8 KV cache, by context depth, on one card and on two - the start of what a server
// measures as it runs.
#include <cstdint>
#include <type_traits>
#include <vector>

#include "cli/spec_round.h"
#include "runtime/engine.h"
#include "runtime/tp_engine.h"
#include "server/round_planner.h"

namespace cli::qwen38 {

inline server::StepFigures step_figures(bool tp) {
  if (tp)
    return {{{4096, {17.1, 17.1, 18.1, 20.6, 25.0, 35.0}, 2.36, {0, 0, 0, 0, 3.2, 4.2}},
             {24000, {19.0, 18.8, 19.8, 22.5, 27.4, 40.0}, 2.32, {0, 0, 0, 0, 3.2, 4.2}},
             {64000, {22.1, 22.3, 23.3, 26.3, 34.0, 52.0}, 2.31, {0, 0, 0, 0, 3.2, 4.2}}}};
  return {{{4096, {29.0, 29.0, 29.6, 31.2, 35.6, 47.4}, 3.44, {0, 0, 0, 0, 4.3, 5.9}},
           {24000, {31.2, 31.2, 31.6, 33.7, 40.7, 57.8}, 3.44, {0, 0, 0, 0, 4.3, 5.8}}},
          2.0};   // a list of trees over the same list of chains: 8 rows 35.5 against 33.4 ms at 32k, 32.2 against 30.0 at 4k
}

// Requests at once up to which each drafts its whole block of 7 and the planner picks among them all, past what one step's
// rows hold: 4 on one card (8 there gain nothing over 3 drafts each); on two cards 4 where the drafter takes eight
// requests' 3 drafts each in one pass (4.19 ms against 7.84 for their whole blocks in two passes), else 8.
template <class Engine>
uint32_t whole_blocks(const Engine& e) {
  if constexpr (std::is_same_v<Engine, runtime::TpEngine>) {
    std::vector<runtime::TapDrafter::DraftRun> eight;
    for (uint32_t s = 0; s < 8; ++s) eight.push_back({s, 3});
    return e.slots() >= 8 && e.tap_drafter()->passes_of(eight).size() == 1 ? 4 : 8;
  } else {
    return 4;
  }
}

template <class Engine>
server::RoundPlanner round_planner(const Engine& e) {
  return {step_figures(std::is_same_v<Engine, runtime::TpEngine>),
          [&e, on = trees_on()](uint32_t rows, bool trees) -> uint32_t {
            if (!trees && rows <= Engine::kMaxRows) return rows;
            for (uint32_t m = Engine::kMaxRows; m <= e.max_rows(); m *= 2)
              if (rows <= m && (!trees || (on && e.takes_trees(m)))) return m;
            return 0;
          },
          /*learns=*/true};
}

}  // namespace cli::qwen38
