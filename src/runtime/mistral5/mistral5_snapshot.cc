#include "runtime/mistral5/mistral5_engine.h"

#include <cstring>

#include "common/chrome_trace.h"

namespace runtime::mistral5 {

size_t Mistral5Engine::state_bytes() const {
  return model_.desc.gdp_layers * (conv_bytes_ + rec_bytes_) + (max_drafts() ? 2 * model_.desc.dim : 0);
}

size_t Mistral5Engine::kv_bytes(uint32_t rows) const {
  return dsa_kv_cache_.size() * rows * (4 * model_.desc.dsa_kv_dim() + 2 * model_.desc.idx_dim);
}

void Mistral5Engine::transfer_state(void* host, bool load) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      load ? "load_state" : "save_state");
  auto* p = static_cast<uint8_t*>(host);
  const uint32_t slot = load ? 0u : gdp_slot_;
  auto copy = [&](const l0::Mem& m, size_t n) {
    uint8_t* dev = m.as<uint8_t>() + size_t(slot) * n;
    if (load) trace_copy(dev, p, n, "copy_state_h2d");
    else trace_copy(p, dev, n, "copy_state_d2h");
    p += n;
  };
  for (auto& m : gdp_conv_state_) copy(m, conv_bytes_);
  for (auto& m : gdp_rec_state_) copy(m, rec_bytes_);
  if (max_drafts()) {
    if (load) trace_copy(d_hidden_.ptr(), p, 2 * model_.desc.dim, "copy_hidden_h2d");
    else trace_copy(p, d_hidden_.ptr(), 2 * model_.desc.dim, "copy_hidden_d2h");
  }
  imm_.host_synchronize();
  trace_drain();
  if (load) {
    gdp_slot_ = 0;
    verify_gdp_slot_ = 0;
  }
}

void Mistral5Engine::transfer_kv(uint32_t begin, uint32_t end, void* host, bool load) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      load ? "load_kv" : "save_kv");
  auto* p = static_cast<uint8_t*>(host);
  auto copy = [&](const l0::Mem& m, size_t stride) {
    auto* dev = m.as<uint8_t>() + begin * stride;
    const auto n = (end - begin) * stride;
    if (load) trace_copy(dev, p, n, "copy_kv_h2d");
    else trace_copy(p, dev, n, "copy_kv_d2h");
    p += n;
  };
  for (auto& m : dsa_kv_cache_) copy(m, 4 * model_.desc.dsa_kv_dim());
  for (auto& m : dsa_idx_k_cache_) copy(m, 2 * model_.desc.idx_dim);
  imm_.host_synchronize();
  trace_drain();
}

void Mistral5Engine::save_state(void* host) { transfer_state(host, false); }

void Mistral5Engine::load_state(const void* host, uint32_t pos) {
  transfer_state(const_cast<void*>(host), true);
  pos_ = pos;
  verifying_ = false;
  top_logits_valid_ = false;
  top_sum_valid_ = false;
}

void Mistral5Engine::save_kv(uint32_t begin, uint32_t end, void* host) {
  transfer_kv(begin, end, host, false);
}

void Mistral5Engine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  transfer_kv(begin, end, const_cast<void*>(host), true);
}

void Mistral5Engine::save_head(void* host) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      "save_head");
  read_logits_into(static_cast<float*>(host));
  std::memcpy(static_cast<float*>(host) + vocab(), &pending_, sizeof(pending_));
}

void Mistral5Engine::load_head(const void* host) {
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "prefix",
                                      "load_head");
  std::memcpy(h_logits_usm_[0].ptr(), host, size_t(vocab()) * sizeof(float));
  trace_copy(d_logits_f32_.ptr(), h_logits_usm_[0].ptr(), size_t(vocab()) * sizeof(float), "copy_logits_h2d");
  imm_.host_synchronize();
  trace_drain();
  logit_row_ = 0;
  prefetched_row_ = 0;
  prefetched_slot_ = 0;
  draft_cands_valid_ = false;
  top_logits_valid_ = false;
  top_sum_valid_ = false;
  funnel_scores_valid_ = false;
  std::memcpy(&pending_, static_cast<const float*>(host) + vocab(), sizeof(pending_));
}

}  // namespace runtime::mistral5
