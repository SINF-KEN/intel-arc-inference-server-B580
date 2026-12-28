#pragma once
#include <cstdint>

// The confidence cut after a DFlash 2 draft pass (cli::SlotsEngineT::set_draft_calib): by model, on one card and on two,
// the numbers of requests at which a step verifies only the drafts worth their rows, as its texts are measured to be
// written faster there. At any other number it verifies the drafts it was dealt. A server that measures its own rounds
// (server/round_ways.h, B70_ROUND_WAYS=on) starts with these answers. The calibrated stop of a request that steps alone is
// a choice of its own. The ids are the same either way. engine_features_test names each answer.
namespace cli {

struct CutRule {
  struct Mode {
    uint32_t full = 0;   // up to this many requests each drafts its own K before the cut
    uint32_t most = 0;   // the most requests of a step that is cut; 0: none
    bool lone = false;   // a request that steps alone has the calibrated stop
    constexpr bool on() const { return most != 0; }
  };
  Mode one_card, two_cards;   // a card's requests; the pair's
};
inline constexpr CutRule::Mode kCutAlways{.most = UINT32_MAX, .lone = true};
inline constexpr CutRule kCutQwen4{.one_card = kCutAlways, .two_cards = kCutAlways};
inline constexpr CutRule kCutFlashNext{.one_card = {.lone = true},
                                       .two_cards = {.full = 2, .most = UINT32_MAX, .lone = true}};

}  // namespace cli
