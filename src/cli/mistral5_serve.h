#pragma once
#include <cstdint>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "runtime/mistral5/mistral5_engine.h"
#include "server/deps.h"
#include "server/spec_accept.h"

namespace cli::mistral5 {

// Mistral 5 (NemoChonk) Tekken v15 chat prompt renderer.
struct Mistral5TemplateAdapter : server::TemplateIface {
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                     bool enable_thinking) override {
    return render_with_kwargs(messages, tools, enable_thinking, nlohmann::json::object());
  }

  std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                 bool enable_thinking, const nlohmann::json& kwargs) override {
    std::string effort = enable_thinking ? "low" : "none";
    if (kwargs.is_object() && kwargs.contains("reasoning_effort") && kwargs.at("reasoning_effort").is_string()) {
      effort = kwargs.at("reasoning_effort").get<std::string>();
    }

    std::string out = "<s>[MODEL_SETTINGS]{\"reasoning_effort\": \"" + effort + "\"}[/MODEL_SETTINGS]";
    if (tools.is_array() && !tools.empty()) {
      out += "[AVAILABLE_TOOLS]" + tools.dump() + "[/AVAILABLE_TOOLS]";
    }

    auto text_of = [](const nlohmann::ordered_json& m) -> std::string {
      if (!m.contains("content") || m.at("content").is_null()) return "";
      const auto& c = m.at("content");
      if (c.is_string()) return c.get<std::string>();
      if (c.is_array()) {
        std::string s;
        for (const auto& part : c) {
          if (part.is_object() && part.contains("text") && part.at("text").is_string()) {
            if (!s.empty()) s += "\n";
            s += part.at("text").get<std::string>();
          }
        }
        return s;
      }
      return c.dump();
    };

    if (messages.is_array()) {
      for (const auto& m : messages) {
        if (!m.is_object()) continue;
        const std::string role = m.value("role", std::string());
        const std::string content = text_of(m);
        if (role == "system" || role == "developer") {
          out += "[SYSTEM_PROMPT]" + content + "[/SYSTEM_PROMPT]";
        } else if (role == "user") {
          out += "[INST]" + content + "[/INST]";
        } else if (role == "assistant") {
          if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) {
            const std::string rc = m.at("reasoning_content").get<std::string>();
            if (!rc.empty()) out += "[THINK]" + rc + "[/THINK]";
          }
          out += content;
          if (m.contains("tool_calls") && m.at("tool_calls").is_array()) {
            for (const auto& tc : m.at("tool_calls")) {
              if (!tc.is_object() || !tc.contains("function")) continue;
              const auto& fn = tc.at("function");
              const std::string name = fn.value("name", std::string());
              std::string args = "{}";
              if (fn.contains("arguments")) {
                args = fn.at("arguments").is_string() ? fn.at("arguments").get<std::string>() : fn.at("arguments").dump();
              }
              out += "[TOOL_CALLS]" + name + "[ARGS]" + args;
            }
          }
          out += "</s>";
        } else if (role == "tool") {
          out += "[TOOL_RESULTS]" + content + "[/TOOL_RESULTS]";
        }
      }
    }
    return out;
  }
};

struct Mistral5EngineAdapter : server::EngineIface {
  Mistral5EngineAdapter(runtime::mistral5::Mistral5Engine& engine, uint32_t vocab_used, bool fixed_k)
      : eng(engine), vocab_used_(vocab_used), fixed_k_(fixed_k) {}

  void reset() override {
    eng.reset();
    first_settled_ = false;
    seeded_ = false;
  }

  void prefill(const std::vector<uint32_t>& ids) override {
    if (!ids.empty()) eng.ingest(ids);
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
    const bool prefetch = !s.greedy || s.penalised() || s.banning() || vocab_used_ != eng.vocab();
    eng.step(out, prefetch, gpu_softmax_temp(s));
    pending_ = next_token(s, {&out, 1});
    return out;
  }

  uint32_t block() override { return eng.kBlock; }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  size_t head_bytes() override { return eng.head_bytes(); }
  void save_state(void* p) override { eng.save_state(p); }
  void load_state(const void* p, uint32_t pos) override {
    eng.load_state(p, pos);
    first_settled_ = seeded_ = false;
  }
  void save_kv(uint32_t begin, uint32_t end, void* p) override { eng.save_kv(begin, end, p); }
  void load_kv(uint32_t begin, uint32_t end, const void* p) override { eng.load_kv(begin, end, p); }
  void save_head(void* p) override { eng.save_head(p); }
  void load_head(const void* p) override {
    eng.load_head(p);
    first_settled_ = seeded_ = false;
  }

  uint32_t mtp_k() override { return eng.max_drafts(); }
  uint32_t drafted(uint32_t) override { return drafted_; }
  bool mtp_lookup() override { return eng.max_drafts() > 0 && !fixed_k_; }
  uint32_t lookup_cap(const server::Sampling& s) override {
    if (s.grammar || eng.pos() + 1 >= eng.max_len()) return 0;
    return std::min(eng.max_drafts(), eng.max_len() - eng.pos() - 1);
  }
  std::vector<uint32_t> step_many(const server::Sampling& s, uint32_t k) override {
    settle_first(s);
    drafted_ = 0;
    if (!k || s.grammar) return {step(s)};
    const uint32_t start = eng.pos();
    runtime::mistral5::Mistral5Engine::Sample sample;
    if (!s.greedy || s.penalised() || s.banning() || vocab_used_ != eng.vocab())
      sample = [&](std::span<const uint32_t> tail) {
        return sample_current(s, {key_, start + uint32_t(tail.size()) - 1}, tail);
      };
    auto ids = eng.step_many(k, pending_, sample, fixed_k_, gpu_softmax_temp(s));
    drafted_ = eng.drafted();
    pending_ = eng.pending();
    return ids;
  }
  std::vector<uint32_t> step_drafts_or_chosen(const server::Sampling& s, uint32_t k, const Proposer& propose,
                                              const DraftChoice&) override {
    settle_first(s);
    drafted_ = 0;
    if (!k || s.grammar) return {step(s)};
    const std::vector<uint32_t> d = propose(pending_);
    if (d.empty()) return step_many(s, k);
    const uint32_t start = eng.pos();
    runtime::mistral5::Mistral5Engine::Sample sample;
    if (!s.greedy || s.penalised() || s.banning() || vocab_used_ != eng.vocab())
      sample = [&](std::span<const uint32_t> tail) {
        return sample_current(s, {key_, start + uint32_t(tail.size()) - 1}, tail);
      };
    auto ids = eng.step_verify(pending_, d, sample, gpu_softmax_temp(s));
    drafted_ = eng.drafted();
    pending_ = eng.pending();
    return ids;
  }
  void truncate_to(uint32_t pos) override {
    eng.truncate_to(pos);
    pending_ = eng.pending();
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return eng.pos(); }

 private:
  float gpu_softmax_temp(const server::Sampling& s) const {
    if (s.greedy || s.top_k != 0 || vocab_used_ != eng.vocab() || s.banning() || s.grammar ||
        s.softcap > 0.0f || s.logit_mult != 1.0f || (s.top_p >= 1.0f && s.min_p <= 0.0f) ||
        !server::top_rows_usable_p(s, runtime::mistral5::Mistral5Engine::kTopLogits)) {
      return 0.0f;
    }
    return s.temperature > 0.0f ? s.temperature : 1.0f;
  }

  uint32_t sample_current(const server::Sampling& s, server::Noise n, std::span<const uint32_t> tail = {}) {
    if (!s.grammar && !s.banning()) {
      uint32_t cids[runtime::mistral5::Mistral5Engine::kDraftRescoreCands];
      float cvals[runtime::mistral5::Mistral5Engine::kDraftRescoreCands];
      if (const uint32_t nc = eng.read_draft_candidates(cids, cvals); nc > 0) {
        uint32_t valid = 0;
        for (uint32_t i = 0; i < nc; ++i)
          if (cids[i] < vocab_used_) ++valid;
        if (valid > 0 && (s.top_k == 0 || s.top_k <= valid)) {
          server::Sampling ds = s;
          ds.top_k = s.top_k == 0 ? valid : s.top_k;
          return server::draw(server::filter_top(cids, cvals, nc, vocab_used_, ds, tail), n);
        }
      }
    }
    if (uint32_t row_idx = 0;
        eng.top_logits_ready(row_idx) && server::top_rows_usable_p(s, runtime::mistral5::Mistral5Engine::kTopLogits)) {
      const server::TopRows top{eng.top_cand_ids(), eng.top_cand_vals(),
                                runtime::mistral5::Mistral5Engine::kTopLogits,
                                runtime::mistral5::Mistral5Engine::kTopLogits};
      const double exact_sum = eng.top_softmax_sum(row_idx, gpu_softmax_temp(s));
      if (auto f = server::filter_top_p(top, row_idx, vocab_used_, s, tail, exact_sum)) return server::draw(*f, n);
    }
    return server::draw(server::filter_probs(eng.read_logits(), vocab_used_, s, tail), n);
  }

  void settle_first(const server::Sampling& s) {
    if (first_settled_) return;
    first_settled_ = true;
    if (!seeded_) {
      seeded_ = true;
      key_ = server::noise_key(s);
    }
    pending_ = next_token(s, {});
  }

  uint32_t next_token(const server::Sampling& s, std::span<const uint32_t> tail) {
    if (s.greedy && !s.penalised() && eng.pending() < vocab_used_) return eng.pending();
    const uint32_t pos = eng.pos();
    const uint32_t row_pos = pos ? pos - 1 : 0u;
    return sample_current(s, {key_, row_pos}, tail);
  }

  runtime::mistral5::Mistral5Engine& eng;
  uint32_t drafted_ = 0;
  uint32_t vocab_used_ = 0;
  bool fixed_k_;
  uint64_t key_ = 0;
  bool first_settled_ = false;
  bool seeded_ = false;
  uint32_t pending_ = 0;
};

}  // namespace cli::mistral5
