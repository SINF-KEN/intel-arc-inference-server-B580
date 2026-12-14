#pragma once
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "runtime/control.h"
#include "runtime/prefill/bf16_mtp.h"
#include "runtime/prefill/bf16_plan.h"
#include "runtime/prefill/bf16_stream.h"
#include "runtime/prefill/step.h"

namespace runtime::prefill {

// Both prompt and decode traverse all the dense weights once per pass.
// The GDN state, convolution ring and attention KV stay on the card.
// When speculative decoding is enabled, GDN rollback buffers (179 MB VRAM) and
// the official Qwen3.8-27B BF16 MTP head (~595 MB packed3 RAM, 67 MB KV VRAM)
// allow verifying up to kMaxVerifyDrafts (15) tokens in a single weight pass (default MTP K=7).
class Bf16Engine {
 public:
  static constexpr uint32_t kMaxVerifyDrafts = 15;  // M <= 16 (wide prompt lookup up to 15 drafts!)
  static constexpr uint32_t kDefaultMtpK = 7;       // M = 8: dual-accumulator AVX-512 fixed<8> sweet spot

  Bf16Engine(l0::Context& ctx, const std::string& snap, const Bf16Plan& plan, bool overlap,
             bool enable_spec = false);
  void reset();
  void forward(std::span<const uint32_t> ids, const std::function<void(uint32_t, bool)>& hook = {});

  // Speculative decoding support:
  bool spec_enabled() const { return spec_enabled_; }
  bool has_mtp() const { return mtp_ != nullptr; }
  uint32_t max_verify_k() const;

  // Draft up to `k` tokens with the official BF16 MTP head starting from `pending_id`.
  void draft_mtp(uint32_t pending_id, uint32_t k, std::vector<uint32_t>& out_ids);

  // Verify `ids` = [pending_id, d_1, ..., d_k] (size M in [1, kMaxVerifyDrafts + 1]) in ONE weight pass.
  // If `read_all_logits` is true, fills `out_logits` with M * kVocab floats (for lossless stochastic acceptance).
  // Always fills `out_argmax` with M greedy token ids. Leaves GDN backup + recorded inputs intact so the
  // caller can call `commit_verified(ids, accepted)` to commit exactly `accepted + 1` tokens (0 <= accepted <= k).
  void verify_pass(std::span<const uint32_t> ids, bool read_all_logits,
                   std::vector<uint32_t>& out_argmax, std::vector<float>& out_logits);
  void commit_verified(std::span<const uint32_t> ids, uint32_t accepted);

  // Rewind after a stop/EOS/max_tokens inside a multi-token accepted run (only valid immediately
  // after commit_verified when new_pos is within the last verified span [last_base_pos_, pos()]).
  void truncate_to(uint32_t new_pos);

  uint32_t pos() const { return state_.control.as<Control>()->pos; }
  uint32_t max_len() const { return state_.max_len; }
  uint32_t pending() const { return state_.control.as<Control>()->cur_token[0]; }
  void read_logits(float* dst) { imm_.copy(dst, scratch_.logits.ptr(), scratch_.logits.size()); }

  size_t state_bytes() const {
    return state_.gdn_state.size() + state_.conv_ring.size() + (mtp_ ? mtp_->state_bytes() : 0);
  }
  size_t kv_bytes(uint32_t n) const {
    return 2 * state_.kv_lay.layers * n * state_.kv_lay.row_bytes() + (mtp_ ? mtp_->kv_bytes(n) : 0);
  }
  size_t head_bytes() const { return scratch_.logits.size() + sizeof(uint32_t); }
  void save_state(void* dst);
  void load_state(const void* src, uint32_t pos);
  void save_head(void* dst);
  void load_head(const void* src);
  void save_kv(uint32_t begin, uint32_t end, void* dst);
  void load_kv(uint32_t begin, uint32_t end, const void* src);

 private:
  loader::SafetensorsSet set_;
  loader::LoadedModel model_;
  PersistentBuffers state_;
  PrefillScratch scratch_;
  Bf16Stream stream_;
  KernelCache kernels_;
  Context cx_;
  l0::CmdList imm_;

  bool spec_enabled_ = false;
  std::unique_ptr<Bf16Mtp> mtp_;
  // GDN rollback buffers (allocated when spec_enabled_).
  std::unique_ptr<l0::Mem> spec_gdn_bak_;
  std::unique_ptr<l0::Mem> spec_conv_bak_;
  std::unique_ptr<l0::Mem> spec_qkvz_;
  std::unique_ptr<l0::Mem> spec_ab_;
  std::unique_ptr<l0::Mem> hid_buf_;  // [chunk_cap + 1][hidden] bf16 post-final_norm hidden states
  GdnRecord gdn_rec_{};

  // Last verify_pass metadata (used by commit_verified and truncate_to).
  uint32_t last_base_pos_ = 0;
  uint32_t last_verify_m_ = 0;
  std::vector<uint32_t> last_verify_ids_;
  bool can_truncate_ = false;
};

}  // namespace runtime::prefill
