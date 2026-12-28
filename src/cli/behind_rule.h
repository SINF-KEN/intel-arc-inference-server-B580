#pragma once
#include <cstdint>

#include "model/qwen4exp.h"

// Whether a step of several requests has the next round's draft submitted behind its verify (runtime/held_draft.h): by
// model, on one card and on two, the numbers of requests at which its texts are measured to be written faster than with
// the draft after the commits. At any other number a round drafts after them. A server that measures its own rounds
// (server/round_ways.h, B70_ROUND_WAYS=on) starts with these answers.
// Each step asks with the requests that go on, so where their number leaves the range the draft made is still used and
// none is made behind that step. The ids are the same either way. engine_features_test names each answer.
namespace cli {

struct BehindRule {
  struct Requests {
    uint32_t least = 2, most = 0;   // most 0: at no number
    constexpr bool has(uint32_t n) const { return n >= least && n <= most; }
  };
  Requests one_card, two_cards;   // a card's requests; the pair's
};
inline constexpr BehindRule kBehindQwen38{.one_card = {.most = 8}, .two_cards = {}};
inline constexpr BehindRule kBehindQwen4{.one_card = {.most = 8}, .two_cards = {.least = 9, .most = 16}};
inline constexpr BehindRule kBehindFlashNext{.one_card = {}, .two_cards = {.most = 16}};
inline constexpr BehindRule kBehindInkling2{.one_card = {.most = 4}, .two_cards = {.most = 8}};
inline constexpr BehindRule kBehindMuse15{.one_card = {.most = 8}, .two_cards = {.most = 16}};

// the two models of one engine
inline const BehindRule& behind_qwen4exp(const model::Qwen4ExpDesc& d) {
  return d.name == "qwen3.8-flash-next" ? kBehindFlashNext : kBehindQwen4;
}

}  // namespace cli
