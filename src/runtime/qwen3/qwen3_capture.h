#pragma once
#include <cstdint>

#include "l0/context.h"
#include "loader/qwen3_loader.h"
#include "runtime/capture.h"
#include "runtime/qwen3/qwen3_buffers.h"

namespace runtime::qwen3 {

// Captures the single-slot M=1 decode command list for Qwen3-8B.
CapturedStep build_decode(l0::Context& ctx, const loader::Qwen3LoadedModel& model, Qwen3Buffers& buffers,
                          ProfileEvents* profile = nullptr);

// Captures a batched multi-slot decode command list for M in {1, 2, 4, 8}.
// Uses buffers.slot_table ({slot_id, pos} pairs) and skips argmax_stage2 (host folds argmax_part).
CapturedStep build_batch_decode(l0::Context& ctx, const loader::Qwen3LoadedModel& model, Qwen3Buffers& buffers,
                                uint32_t M, ProfileEvents* profile = nullptr);

}  // namespace runtime::qwen3
