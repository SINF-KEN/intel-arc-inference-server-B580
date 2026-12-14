#include "model/qwen3.h"

#include <iostream>
#include <stdexcept>

#include "common/json.h"
#include "kernels/qwen3_kernels.h"
#include "loader/qwen3_layout.h"
#include "runtime/qwen3/qwen3_sizes.h"
#include "check.h"

namespace {

common::json::Value goedel_config() {
  return common::json::parse(R"({
    "architectures": ["Qwen3ForCausalLM"],
    "attention_bias": false,
    "bos_token_id": 151643,
    "eos_token_id": 151645,
    "head_dim": 128,
    "hidden_act": "silu",
    "hidden_size": 4096,
    "intermediate_size": 12288,
    "max_position_embeddings": 40960,
    "model_type": "qwen3",
    "num_attention_heads": 32,
    "num_hidden_layers": 36,
    "num_key_value_heads": 8,
    "rms_norm_eps": 1e-06,
    "rope_scaling": null,
    "rope_theta": 1000000,
    "tie_word_embeddings": false,
    "use_sliding_window": false,
    "vocab_size": 151936
  })");
}

void test_descriptor() {
  const model::Qwen3Desc d = model::qwen3_desc(goedel_config(), model::WeightKind::Int4);
  CHECK(d.layers == 36);
  CHECK(d.hidden == 4096);
  CHECK(d.intermediate == 12288);
  CHECK(d.q_heads == 32);
  CHECK(d.kv_heads == 8);
  CHECK(d.head_dim == 128);
  CHECK(d.qkv_n() == 6144);
  CHECK(d.gate_up_n() == 24576);
  CHECK(d.gqa() == 4);
  CHECK(d.vocab == 151936);
  CHECK(d.trained_max_len == 40960);
  CHECK(model::is_qwen3_model_type("qwen3"));
  CHECK(!model::is_qwen3_model_type("qwen3_5"));
}

void test_config_refusals() {
  auto bad = common::json::parse(R"({
    "architectures": ["Qwen3ForCausalLM"],
    "head_dim": 128, "hidden_act": "silu", "hidden_size": 4096,
    "intermediate_size": 12288, "max_position_embeddings": 40960,
    "model_type": "qwen3", "num_attention_heads": 32, "num_hidden_layers": 36,
    "num_key_value_heads": 8, "rms_norm_eps": 1e-06, "rope_theta": 1000000,
    "tie_word_embeddings": true, "vocab_size": 151936
  })");
  bool threw = false;
  try {
    (void)model::qwen3_desc(bad);
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);
}

void test_memory_plan() {
  const model::Qwen3Desc& d = model::qwen3_8b();
  const size_t b580_vram = 12ULL * 1024 * 1024 * 1024;   // 12 GiB (Arc B580)
  const size_t b70_vram = 32ULL * 1024 * 1024 * 1024;    // 32 GiB (Arc Pro B70)
  for (model::WeightKind lk : {model::WeightKind::Int4, model::WeightKind::Int8, model::WeightKind::Bf16}) {
    const uint32_t fit = runtime::qwen3::fit_max_len(d, lk, b580_vram);
    CHECK(fit >= 16384);
    CHECK(fit <= d.trained_max_len);
    CHECK(fit % 256 == 0);
    const auto plan = runtime::qwen3::plan_qwen3(d, lk, fit, b580_vram);
    CHECK(plan.fits);
    const auto reserve = size_t(runtime::kDefaultReserveGb * 1e9);
    for (uint32_t slots = 1; slots <= runtime::qwen3::kMaxBatchM; ++slots) {
      for (size_t bytes : {b580_vram, b70_vram, size_t(64) << 30}) {
        const auto n = runtime::qwen3::fit_max_len(d, lk, bytes, 0, true, reserve, slots);
        CHECK(n > 0 && n <= d.trained_max_len);
        CHECK(runtime::qwen3::plan_qwen3(d, lk, n, bytes, true, reserve, slots).fits);
        if (n < d.trained_max_len)
          CHECK(!runtime::qwen3::plan_qwen3(d, lk, n + 256, bytes, true, reserve, slots).fits);
        if (bytes >= b70_vram && slots <= 4) CHECK(n == d.trained_max_len);
        if (bytes > b70_vram) CHECK(n == d.trained_max_len);
      }
    }
  }
  CHECK(runtime::qwen3::decode_launches(d) == 2 + 36 * 12 + 4);
  CHECK(runtime::qwen3::batch_decode_launches(d) == 2 + 36 * 12 + 3);
  CHECK(runtime::qwen3::prefill_sizes(d).partials == 48u * 1024 * 1024);
  CHECK(runtime::qwen3::prefill_launches(d) == 2954);
  CHECK(runtime::qwen3::prefill_launches(d, true) == 398);
  // Multi-slot batched planning on 12 GiB B580 (4 slots >= 8192/slot, 8 slots >= 4096/slot)
  // and 32 GiB B70 (full 40960 context at 4 slots, >= 20480/slot at 8 slots).
  CHECK(runtime::qwen3::fit_max_len(d, model::WeightKind::Int4, b580_vram, 0, true,
                                    size_t(runtime::kDefaultReserveGb * 1e9), 4) >= 8192);
  CHECK(runtime::qwen3::fit_max_len(d, model::WeightKind::Int4, b580_vram, 0, true,
                                    size_t(runtime::kDefaultReserveGb * 1e9), 8) >= 4096);
  CHECK(runtime::qwen3::fit_max_len(d, model::WeightKind::Int4, b70_vram, 0, true,
                                    size_t(runtime::kDefaultReserveGb * 1e9), 4) == d.trained_max_len);
  CHECK(runtime::qwen3::fit_max_len(d, model::WeightKind::Int4, b70_vram, 0, true,
                                    size_t(runtime::kDefaultReserveGb * 1e9), 8) >= 20480);
}

void test_variant_names() {
  for (model::WeightKind lk : {model::WeightKind::Int4, model::WeightKind::Int8, model::WeightKind::Bf16}) {
    const auto dv = kernels::qwen3::decode_variants(lk);
    CHECK(!dv.empty());
    for (const auto& name : dv) CHECK(!name.empty());
    for (unsigned bm : {1u, 2u, 4u, 8u}) {
      const auto bv = kernels::qwen3::batch_decode_variants(bm, lk);
      CHECK(!bv.empty());
      for (const auto& name : bv) CHECK(!name.empty());
    }
  }
  const auto pv = kernels::qwen3::prefill_variants();
  CHECK(!pv.empty());
  for (const auto& name : pv) CHECK(!name.empty());
}

}  // namespace

int main() {
  test_descriptor();
  test_config_refusals();
  test_memory_plan();
  test_variant_names();
  std::cout << "qwen3_test: PASS\n";
  return 0;
}
