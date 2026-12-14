#pragma once
#include <algorithm>
#include <cstdlib>
#include <optional>
#include <print>
#include <random>
#include <vector>

#include "runtime/prefill/bf16_engine.h"
#include "server/deps.h"
#include "server/spec_accept.h"

namespace cli {

struct Bf16Adapter : server::EngineIface {
  Bf16Adapter(runtime::prefill::Bf16Engine& engine, uint32_t used, uint32_t spec_k = 0)
      : engine_(engine), used_(used), spec_k_(spec_k) {}

  void reset() override {
    engine_.reset();
    key_set_ = false;
    pending_.reset();
  }
  void prefill(const std::vector<uint32_t>& ids) override {
    engine_.forward(ids, hook_);
    key_set_ = false;
    pending_.reset();
  }
  void set_block_hook(BlockHook hook) override { hook_ = std::move(hook); }
  uint32_t block() override { return runtime::PrefillScratch::kCDefault; }
  size_t state_bytes() override { return engine_.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return engine_.kv_bytes(n); }
  size_t head_bytes() override { return engine_.head_bytes(); }
  void save_state(void* dst) override { engine_.save_state(dst); }
  void load_state(const void* src, uint32_t pos) override {
    engine_.load_state(src, pos);
    key_set_ = false;
    pending_.reset();
  }
  void save_head(void* dst) override { engine_.save_head(dst); }
  void load_head(const void* src) override { engine_.load_head(src); }
  void save_kv(uint32_t b, uint32_t e, void* dst) override { engine_.save_kv(b, e, dst); }
  void load_kv(uint32_t b, uint32_t e, const void* src) override { engine_.load_kv(b, e, src); }

  void ingest(const std::vector<uint32_t>& ids) override {
    engine_.forward(ids);
    pending_.reset();
  }
  uint32_t max_len() override { return engine_.max_len(); }
  uint32_t pos() override { return engine_.pos(); }
  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (!pending_) {
      seed_key(sampling);
      pending_ = sample(sampling, {});
    }
    return pending_;
  }
  uint32_t step(const server::Sampling& sampling) override {
    const uint32_t id = *pending_id(sampling);
    engine_.forward({&id, 1});
    pending_ = sample(sampling, {&id, 1});
    return id;
  }

  // --- Lossless speculative decoding (Prompt Lookup + Official BF16 MTP) ---
  uint32_t verify_k() override {
    return engine_.spec_enabled() ? runtime::prefill::Bf16Engine::kMaxVerifyDrafts : 0;
  }
  uint32_t mtp_k() override {
    return (engine_.spec_enabled() && engine_.has_mtp()) ? spec_k_ : 0;
  }
  bool mtp_lookup() override { return engine_.spec_enabled() && engine_.has_mtp() && spec_k_ > 0; }
  uint32_t lookup_wide_k() override {
    return engine_.spec_enabled() ? runtime::prefill::Bf16Engine::kMaxVerifyDrafts : 0;
  }

  std::vector<uint32_t> step_drafts(const server::Sampling& sampling, const Proposer& propose) override {
    const uint32_t x = *pending_id(sampling);
    std::vector<uint32_t> drafts = propose(x);
    const uint32_t cap = engine_.max_verify_k();
    if (drafts.size() > cap) drafts.resize(cap);
    return verify_and_accept(sampling, x, drafts);
  }

  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    const uint32_t x = *pending_id(sampling);
    const uint32_t k = std::min({k_req, spec_k_, engine_.max_verify_k()});
    if (k == 0 || !engine_.has_mtp()) return {step(sampling)};
    std::vector<uint32_t> drafts;
    engine_.draft_mtp(x, k, drafts);
    return verify_and_accept(sampling, x, drafts);
  }

  std::vector<uint32_t> step_drafts_or_chosen(const server::Sampling& sampling, uint32_t k_mtp,
                                              const Proposer& propose, const DraftChoice& choose) override {
    return step_drafts_or_confirmed(sampling, k_mtp, propose, choose, {});
  }

  std::vector<uint32_t> step_drafts_or_confirmed(const server::Sampling& sampling, uint32_t k_mtp,
                                                 const Proposer& propose, const DraftChoice& choose,
                                                 const LookupConfirm& confirm) override {
    (void)choose;
    const uint32_t x = *pending_id(sampling);
    const uint32_t cap = engine_.max_verify_k();
    if (cap == 0) return {step(sampling)};
    std::vector<uint32_t> drafts = propose(x);
    if (!drafts.empty()) {
      if (drafts.size() > cap) drafts.resize(cap);
      return verify_and_accept(sampling, x, drafts);
    }
    const uint32_t k = std::min({k_mtp, spec_k_, cap});
    if (k == 0 || !engine_.has_mtp()) return {step(sampling)};
    // Check if prompt lookup has a short-match candidate (length >= 2); if MTP's first 2 drafts agree
    // with it, jump straight into wide verification (up to 15 drafts = 16 tokens in one pass!).
    std::vector<uint32_t> cand;
    if (confirm.candidate && k >= 2 && cap >= 2) cand = confirm.candidate();
    if (cand.size() > cap) cand.resize(cap);
    if (cand.size() >= 2) {
      engine_.draft_mtp(x, 2, drafts);
      if (drafts.size() >= 2 && drafts[0] == cand[0] && drafts[1] == cand[1]) {
        if (confirm.confirmed) confirm.confirmed();
        return verify_and_accept(sampling, x, cand);
      }
      // First 2 drafts disagreed with candidate; finish remaining MTP drafts cleanly.
      engine_.draft_mtp(x, k, drafts);
      return verify_and_accept(sampling, x, drafts);
    }
    engine_.draft_mtp(x, k, drafts);
    return verify_and_accept(sampling, x, drafts);
  }

  void truncate_to(uint32_t new_pos) override { engine_.truncate_to(new_pos); }

 private:
  std::vector<uint32_t> verify_and_accept(const server::Sampling& sampling, uint32_t x,
                                          const std::vector<uint32_t>& drafts) {
    if (drafts.empty()) return {step(sampling)};
    const uint32_t k = uint32_t(drafts.size());
    std::vector<uint32_t> ids;
    ids.reserve(k + 1);
    ids.push_back(x);
    ids.insert(ids.end(), drafts.begin(), drafts.end());

    const bool greedy = sampling.greedy && !sampling.penalised();
    const uint32_t base_pos = engine_.pos();
    std::vector<uint32_t> argmax;
    std::vector<float> all_logits;
    engine_.verify_pass(ids, !greedy, argmax, all_logits);

    server::AcceptResult ar{};
    if (greedy) {
      ar = server::accept_greedy(argmax.data(), drafts.data(), k);
      if (ar.next_token >= used_) {
        // Fallback if argmax landed outside used_ vocabulary: read that row's logits and filter.
        engine_.commit_verified(ids, ar.accepted);
        pending_ = sample(sampling, std::span<const uint32_t>(ids.data(), ar.accepted + 1));
        ids.resize(ar.accepted + 1);
        return ids;
      }
    } else {
      seed_key(sampling);
      ar = server::accept_sampled(all_logits.data(), drafts.data(), k, used_, model::Qwen35::kVocab,
                                  sampling, noise(base_pos), std::span<const uint32_t>(ids));
    }

    engine_.commit_verified(ids, ar.accepted);
    if (const char* p = std::getenv("B70_BF16_PROFILE"); p && p[0] == '1') {
      std::print(stderr, "[bf16_spec] drafted={} accepted={} emitted={}\n", k, ar.accepted, ar.accepted + 1);
    }
    pending_ = ar.next_token;
    ids.resize(ar.accepted + 1);
    return ids;
  }

  void seed_key(const server::Sampling& s) {
    if (!key_set_) {
      key_ = server::noise_key(s);
      key_set_ = true;
    }
  }
  server::Noise noise(uint32_t pos) const { return {key_, pos}; }

  uint32_t sample(const server::Sampling& s, std::span<const uint32_t> tail) {
    if (s.greedy && !s.penalised() && engine_.pending() < used_) return engine_.pending();
    seed_key(s);
    logits_.resize(model::Qwen35::kVocab);
    engine_.read_logits(logits_.data());
    const uint32_t row_pos = engine_.pos() ? engine_.pos() - 1 : 0u;
    return server::draw(server::filter_probs(logits_.data(), used_, s, tail), noise(row_pos));
  }

  runtime::prefill::Bf16Engine& engine_;
  uint32_t used_;
  uint32_t spec_k_;
  BlockHook hook_;
  std::optional<uint32_t> pending_;
  bool key_set_ = false;
  uint64_t key_ = 0;
  std::vector<float> logits_;
};

}  // namespace cli
