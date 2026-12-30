#pragma once
// Mistral 5 Nano's routed experts on the CPU (mqb/experts/cpu/expert_latent_run.h), at the inner width a card holds,
// with the slices a column's sum is cut into on the card (UP_SLICES and DOWN_SLICES of experts/latent.cl).
#include "mqb/experts/cpu/expert.h"

namespace model::mistral5 {

inline constexpr uint32_t kLatent = 768, kExpertInner = 2048;

const mqb::experts::cpu::Expert& cpu_expert(uint32_t inter);

}  // namespace model::mistral5
