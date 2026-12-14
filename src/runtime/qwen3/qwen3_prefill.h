#pragma once
#include <cstdint>

#include "loader/qwen3_loader.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/qwen3/qwen3_buffers.h"

namespace runtime::qwen3 {

// Appends one prefill chunk of C tokens (1 <= C <= kPfC) starting at `pos`.
// Caller must have uploaded token ids to scratch.ids and written pos / n_active=C into buffers.control.
void prefill_chunk(prefill::Context& cx, prefill::KernelCache& kc, Qwen3PrefillScratch& scratch,
                   const loader::Qwen3LoadedModel& model, Qwen3Buffers& buffers, uint32_t pos, uint32_t C,
                   uint32_t slot = 0);

}  // namespace runtime::qwen3
