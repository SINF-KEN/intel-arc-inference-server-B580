#pragma once
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "l0/context.h"
#include "l0/memory.h"
#include "loader/lm_head_int8.h"
#include "loader/loader.h"   // DeviceWeight
#include "loader/qwen3_layout.h"
#include "model/qwen3.h"

namespace loader {

struct Qwen3Layer {
  std::unique_ptr<DeviceWeight> qkv, oproj, gate_up, down;
  std::unique_ptr<l0::Mem> norms;   // fp32 Qwen3Desc::norm_floats(), plain w
};

struct Qwen3LoadedModel {
  model::Qwen3Desc desc;
  std::vector<Qwen3Layer> layers;
  std::unique_ptr<l0::Mem> embed;
  std::unique_ptr<l0::Mem> final_norm;
  std::unique_ptr<DeviceWeight> lm_head;
  std::unique_ptr<l0::Mem> rope;
  uint32_t max_len = 0, trained_max_len = 0;
  model::WeightKind lm_head_kind = model::WeightKind::Bf16;
  uint32_t checkpoint_layers = 0;
  size_t weight_bytes = 0, rope_bytes = 0;
  size_t unconsumed = 0, read_per_token = 0;
  size_t subnormal_scales = 0;
  double seconds = 0, lm_head_quant_seconds = 0;
  size_t total_bytes() const { return weight_bytes + rope_bytes; }
};

bool is_qwen3_checkpoint(const std::string& snapshot_dir);

model::Qwen3Desc qwen3_checkpoint_desc(const std::string& snapshot_or_repo, uint32_t layers_limit = 0);

Qwen3LoadedModel load_qwen3(l0::Context& ctx, const std::string& snapshot_or_repo, uint32_t max_len,
                            LmHeadForm lm_form = LmHeadForm::Checkpoint, uint32_t layers_limit = 0);

}  // namespace loader
