#pragma once
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/gpu_trace.h"
#include "l0/queue.h"
#include "loader/qwen3_loader.h"
#include "runtime/capture.h"
#include "runtime/qwen3/qwen3_buffers.h"

namespace runtime {
class TopLogits;
}

namespace runtime::prefill {
class Context;
class KernelCache;
}  // namespace runtime::prefill

namespace runtime::qwen3 {

class Qwen3Engine {
 public:
  Qwen3Engine(l0::Context& ctx, loader::Qwen3LoadedModel model, uint32_t max_len, uint32_t slots = 1);
  ~Qwen3Engine();
  Qwen3Engine(const Qwen3Engine&) = delete;
  Qwen3Engine& operator=(const Qwen3Engine&) = delete;

  // --- Single-slot API (slots == 1) ---
  void reset();
  void ingest(const std::vector<uint32_t>& ids);
  void prefill(const std::vector<uint32_t>& ids);
  std::vector<uint32_t> generate(uint32_t n, const std::function<void(uint32_t)>& on_token = {});
  uint32_t step();
  void set_token(uint32_t id);
  uint32_t pending() const;
  void read_logits_into(float* dst);

  // --- Multi-slot batched API (slots >= 1) ---
  uint32_t slots() const { return slots_; }
  uint32_t slot_pos(uint32_t slot) const;
  void reset_slot(uint32_t slot) { rewind_slot(slot, 0); }
  void rewind_slot(uint32_t slot, uint32_t pos);
  void move_prompt_kv(uint32_t slot, uint32_t rows, uint32_t restore_at);
  // Prefills `n` tokens into `slot`. If `last` is true, runs the final token through decode so
  // logits row 0 and greedy argmax are ready; returns greedy next token (or 0 if !last).
  uint32_t prefill_slot(uint32_t slot, const uint32_t* ids, uint32_t n, bool last);
  // Runs one batched GPU decode step for `active_slots` (size 1..kMaxBatchM) feeding `tokens[i]`
  // into `active_slots[i]`. Returns each row's greedy argmax; row i's logits are in buffers_.logits[i].
  std::vector<uint32_t> step_slots(const std::vector<uint32_t>& active_slots, const std::vector<uint32_t>& tokens);
  void read_logits_row(uint32_t row, float* dst);
  static constexpr uint32_t kTopLogits = 64, kCandidateVocab = 151669;
  void read_top_logits_row(uint32_t row, uint32_t* ids, float* vals);

  uint32_t vocab() const { return model_.desc.vocab; }
  uint32_t max_len() const { return max_len_; }
  uint32_t pos() const;
  const model::Qwen3Desc& desc() const { return model_.desc; }
  const loader::Qwen3LoadedModel& model() const { return model_; }

  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }
  double last_prefill_ms() const { return last_prefill_ms_; }
  double last_prefill_tok_per_s() const { return last_prefill_tok_per_s_; }

 private:
  void ensure_prefill();
  void replay(CapturedStep& step);
  uint32_t replay_one();
  std::vector<uint32_t> fold_argmax_host(uint32_t n_rows);

  l0::Context& ctx_;
  loader::Qwen3LoadedModel model_;
  uint32_t max_len_ = 0;
  uint32_t slots_ = 1;
  l0::Queue queue_;
  l0::Fence fence_;
  l0::CmdList imm_;
  Qwen3Buffers buffers_;
  std::unique_ptr<ProfileEvents> profile_;
  std::unique_ptr<l0::GpuClockAnchor> trace_anchor_;
  std::unique_ptr<CapturedStep> decode_step_;            // slots_ == 1
  std::map<uint32_t, CapturedStep> batch_steps_;         // slots_ > 1: M in {1, 2, 4, 8}
  std::vector<uint32_t> slot_pos_;
  std::vector<float> argmax_host_;
  std::unique_ptr<TopLogits> top_;

  std::unique_ptr<prefill::Context> pf_ctx_;
  std::unique_ptr<prefill::KernelCache> pf_kc_;
  std::unique_ptr<Qwen3PrefillScratch> pf_scratch_;

  double last_tok_per_s_ = 0, last_gen_ms_ = 0, last_fence_ms_ = 0;
  double last_prefill_ms_ = 0, last_prefill_tok_per_s_ = 0;
};

}  // namespace runtime::qwen3
