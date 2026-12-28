#pragma once
#include <cstddef>
#include <vector>
#include "model/model_desc.h"

// The loaded weights by where they go, device-free.
namespace runtime {

// The loaded weights' device bytes by where they go.
struct PpWeights {
  std::vector<size_t> layer;   // per layer: its linears, small blocks
  size_t embed = 0;            // embed_tokens
  size_t head = 0;             // lm_head and the final norm
  size_t mtp = 0;   // the MTP head's weights (its linears, norms, FA block); not in total()
  size_t total() const;
};
// From the descriptor, in the device forms loader::load allocates (int4 layout 0: GPTQ
// words + f16 scales; layout 1: 136-word tiles with inline scales; bf16 a||b padded to
// 128 columns; the small blocks of loader/small_layout.h; lm_head in `lm_head`'s form). Qwen3.8 with its bf16 head:
// 18,082,777,088 B.
PpWeights pp_weights(const model::ModelDesc& d, model::WeightKind lm_head);

}  // namespace runtime
