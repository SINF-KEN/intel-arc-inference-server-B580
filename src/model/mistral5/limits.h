#pragma once
// What Mistral 5's plug-in takes of its settings (model/limits.h).
#include <array>

#include "model/limits.h"
#include "mqb/speculation/speculation_engine.h"

namespace model::mistral5 {

// The widest prompt chunk the scratch is planned for: a launch of the experts' second product writes under 4 GiB.
inline constexpr uint32_t kPromptRowsMost = 8192;

inline constexpr std::array kDrafters{mqb::speculation::kMtp};

inline constexpr Limits kLimits = limits_of({
    .rows = kPromptRowsMost,
    .joined = true,
    .trees = true,
    .drafters = kDrafters,
    .experts = {.ahead = mqb::experts::kAheadBuffers, .cpu = true},
});

}  // namespace model::mistral5
