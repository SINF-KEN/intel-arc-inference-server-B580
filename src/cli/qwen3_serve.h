#pragma once
#include <algorithm>
#include <cstdint>
#include <optional>
#include <random>
#include <span>
#include <vector>

#include "runtime/prefill/gemm_l0.h"
#include "runtime/qwen3/qwen3_engine.h"
#include "server/batch_engine.h"
#include "server/deps.h"
#include "server/spec_accept.h"

namespace cli::qwen3 {

inline uint32_t sample_row(runtime::qwen3::Qwen3Engine& eng, uint32_t used, uint32_t row, const server::Sampling& s,
                           server::Noise n, std::vector<float>& scratch, std::span<const uint32_t> tail = {}) {
  constexpr uint32_t c = runtime::qwen3::Qwen3Engine::kTopLogits;
  if (used == eng.kCandidateVocab && server::top_rows_exact(s, c)) {
    uint32_t ids[c];
    float vals[c];
    eng.read_top_logits_row(row, ids, vals);
    return server::draw(server::filter_top(ids, vals, c, used, s), n);
  }
  scratch.resize(eng.vocab());
  eng.read_logits_row(row, scratch.data());
  return server::draw(server::filter_probs(scratch.data(), used, s, tail), n);
}

struct Qwen3EngineAdapter : server::EngineIface {
  Qwen3EngineAdapter(runtime::qwen3::Qwen3Engine& engine, uint32_t vocab_used)
      : eng(engine), vocab_used_(vocab_used) {}

  void reset() override {
    eng.reset();
    first_settled_ = false;
    seeded_ = false;
  }

  void move_prompt_kv(uint32_t rows, uint32_t at) override { eng.move_prompt_kv(0, rows, at); }

  void truncate_to(uint32_t pos) override {
    eng.rewind_slot(0, pos);
    first_settled_ = false;
    seeded_ = false;
  }

  void prefill(const std::vector<uint32_t>& ids) override {
    eng.prefill(ids);
    first_settled_ = false;
    seeded_ = false;
  }

  void ingest(const std::vector<uint32_t>& ids) override {
    if (ids.empty()) return;
    eng.ingest(ids);
    first_settled_ = false;
  }

  std::optional<uint32_t> pending_id(const server::Sampling& s) override {
    settle_first(s);
    return pending_;
  }

  uint32_t step(const server::Sampling& s) override {
    settle_first(s);
    const uint32_t out = pending_;
    eng.set_token(out);
    eng.step();
    if (s.greedy && !s.penalised() && eng.pending() < vocab_used_) {
      pending_ = eng.pending();
    } else {
      const uint32_t row_pos = eng.pos() ? eng.pos() - 1 : 0u;
      pending_ = sample_row(eng, vocab_used_, 0, s, {key_, row_pos}, host_logits_, {&out, 1});
    }
    return out;
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return eng.pos(); }

 private:
  void settle_first(const server::Sampling& s) {
    if (first_settled_) return;
    first_settled_ = true;
    if (!seeded_) {
      seeded_ = true;
      key_ = server::noise_key(s);
    }
    if (s.greedy && !s.penalised() && eng.pending() < vocab_used_) {
      pending_ = eng.pending();
    } else {
      const uint32_t row_pos = eng.pos() ? eng.pos() - 1 : 0u;
      pending_ = sample_row(eng, vocab_used_, 0, s, {key_, row_pos}, host_logits_);
    }
  }

  runtime::qwen3::Qwen3Engine& eng;
  uint32_t vocab_used_ = 0;
  std::vector<float> host_logits_;
  uint64_t key_ = 0;
  bool first_settled_ = false;
  bool seeded_ = false;
  uint32_t pending_ = 0;
};

struct Qwen3BatchAdapter : server::BatchEngineIface {
  Qwen3BatchAdapter(runtime::qwen3::Qwen3Engine& engine, uint32_t vocab_used)
      : eng(engine),
        vocab_used_(vocab_used),
        pending_(engine.slots(), 0),
        has_pending_(engine.slots(), false),
        key_(engine.slots(), 0) {}

  uint32_t slots() override { return eng.slots(); }
  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos(uint32_t slot) override { return eng.slot_pos(slot); }

  void reset(uint32_t slot) override {
    eng.reset_slot(slot);
    pending_[slot] = 0;
    has_pending_[slot] = false;
  }

  void move_prompt_kv(uint32_t slot, uint32_t rows, uint32_t at) override { eng.move_prompt_kv(slot, rows, at); }

  void truncate_to(uint32_t slot, uint32_t pos) override {
    eng.rewind_slot(slot, pos);
    has_pending_[slot] = false;
  }

  uint32_t interleave_rows(uint32_t limit) override { return std::min(limit, interleave_); }

  void prefill(const std::vector<Chunk>& chunks) override {
    for (const Chunk& c : chunks) {
      const uint32_t greedy_tok = eng.prefill_slot(c.slot, c.ids, c.n, c.last);
      // Aim for 100 ms of prefill between decode steps. Move by one GEMM tile and stay within
      // the direct int4 path. Final chunks include a decode, so they cannot calibrate the next cut.
      if (!c.last && c.n == interleave_) {
        const double ms = eng.last_prefill_ms();
        if (ms > 110 && interleave_ > 128) interleave_ -= 64;
        if (ms < 80 && interleave_ < runtime::prefill::kPfQ4MaxRows) interleave_ += 64;
      }
      if (c.last) {
        key_[c.slot] = c.sampling ? server::noise_key(*c.sampling) : 0;
        if (!c.sampling || (c.sampling->greedy && !c.sampling->penalised() && greedy_tok < vocab_used_)) {
          pending_[c.slot] = greedy_tok;
        } else {
          const uint32_t row_pos = eng.slot_pos(c.slot) ? eng.slot_pos(c.slot) - 1 : 0u;
          pending_[c.slot] = sample_row(eng, vocab_used_, 0, *c.sampling, {key_[c.slot], row_pos}, host_logits_);
        }
        has_pending_[c.slot] = true;
      }
    }
  }

  std::optional<uint32_t> pending_id(uint32_t slot, const server::Sampling&) override {
    if (slot < has_pending_.size() && has_pending_[slot]) return pending_[slot];
    return std::nullopt;
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    const size_t n = rows.size();
    std::vector<uint32_t> active_slots(n), feed_tokens(n), emitted(n);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t s = rows[i].slot;
      active_slots[i] = s;
      feed_tokens[i] = pending_[s];
      emitted[i] = pending_[s];
    }
    const std::vector<uint32_t> greedy_next = eng.step_slots(active_slots, feed_tokens);
    for (size_t i = 0; i < n; ++i) {
      const uint32_t s = rows[i].slot;
      const server::Sampling* sp = rows[i].sampling;
      if (!sp || (sp->greedy && !sp->penalised() && greedy_next[i] < vocab_used_)) {
        pending_[s] = greedy_next[i];
      } else {
        const uint32_t row_pos = eng.slot_pos(s) ? eng.slot_pos(s) - 1 : 0u;
        pending_[s] = sample_row(eng, vocab_used_, uint32_t(i), *sp, {key_[s], row_pos}, host_logits_, {&emitted[i], 1});
      }
      has_pending_[s] = true;
    }
    return emitted;
  }

 private:
  runtime::qwen3::Qwen3Engine& eng;
  uint32_t vocab_used_ = 0;
  std::vector<float> host_logits_;
  std::vector<uint32_t> pending_;
  std::vector<bool> has_pending_;
  std::vector<uint64_t> key_;
  uint32_t interleave_ = 256;
};

}  // namespace cli::qwen3
