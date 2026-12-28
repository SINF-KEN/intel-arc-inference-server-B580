#pragma once
// A drafter's candidates along the target's own answers, recorded for round_planner_test --replay and
// tools/oracle/drafter_replay.py's `walk`: what any rule for drafting would have verified and kept, without a card.
//
// Each line of the prompts file is a chat request ({"id", "category", "messages", "tools", "enable_thinking",
// "max_tokens"}), answered up to max_ids twice: greedily (<out>.greedy.safetensors) and as the model samples
// (<out>.sampled.safetensors). After `seconds` no further request begins; 0: the prompts are rendered and counted, without a
// card. The drafter drafts `rows` rows at every position of an answer but the last: per answer `ids` (prompt and answer),
// `chain` [positions][rows] the ids it chose, `cand` [positions][rows][16] its candidates and `table`
// [positions][rows][16][16] their scores after each candidate of the row before; a sampled answer's row at position p is
// drawn with the noise of (its `seed`, p) (server::draw), as its chain is.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <functional>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "loader/safetensors_writer.h"
#include "runtime/dflash/pair_scores.h"
#include "server/spec_accept.h"
#include "tokenizer/tokenizer.h"

namespace draft_recorder {

constexpr uint32_t kTopK = runtime::dflash::DFlashDraftOut::kTopK;

struct Answer {
  std::vector<uint32_t> ids;   // the prompt, then the answer
  uint32_t n_prompt = 0;
  uint32_t steps = 0;          // the target's: verifies, or one an id
  std::vector<uint32_t> chain, cand;
  std::vector<float> table;

  // The draft made after `anchor`, its scores after every candidate; the walk's own sender's are the kernel's.
  void draft(const runtime::dflash::DFlashDraftOut& o, const runtime::dflash::PairView& v, uint32_t rows, uint32_t anchor) {
    for (uint32_t j = 0; j < rows; ++j) {
      chain.push_back(o.id(j));
      cand.insert(cand.end(), o.cand_row(j), o.cand_row(j) + kTopK);
      const size_t at = table.size();
      table.resize(at + kTopK * kTopK);
      for (uint32_t from = 0; from < kTopK; ++from)
        runtime::dflash::pair_row(v, o, j, j ? o.cand_row(j - 1)[from] : anchor, &table[at + from * kTopK]);
      const float* own = &table[at + (j ? o.chosen_at(j - 1) : 0) * kTopK];
      for (uint32_t c = 0; c < kTopK; ++c) CHECK_NEAR(own[c], o.scores_row(j)[c], 1e-3f * (1.0f + std::fabs(own[c])));
    }
  }
};

struct Setup {
  uint32_t rows;              // the drafts at a position
  uint32_t max_len;           // the engine's context
  server::Sampling sampled;   // the model's own sampling
  std::string tokenizer;      // tokenizer.json
};

// `render`: a request's prompt text; `answer`: one answer of up to max_ids ids under a sampling, its engine loaded at the
// first call.
inline int record(Setup setup, const std::function<std::string(const nlohmann::ordered_json&)>& render,
                  const std::function<Answer(const std::vector<uint32_t>&, uint32_t, const server::Sampling&)>& answer,
                  const std::string& prompts, const std::string& out, uint32_t max_ids, double seconds) {
  const auto t0 = std::chrono::steady_clock::now();
  const auto since = [&] { return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(); };
  const tok::Tokenizer tokenizer(setup.tokenizer);
  struct Arm {
    const char* name;
    server::Sampling s{};
    safetensors_writer::Tensors ts{};
    std::map<std::string, std::string> meta{};
    uint32_t answers = 0, ids = 0, steps = 0;
  };
  Arm arms[2]{{"greedy"}, {"sampled", setup.sampled}};
  arms[1].s.greedy = false;
  arms[1].s.has_seed = true;
  const uint32_t rows = setup.rows;
  for (Arm& a : arms) a.meta = {{"kind", "dflash2"}, {"rows", std::to_string(rows)}};
  struct Request {
    std::string cat, id;
    uint32_t max_ids;
    std::vector<uint32_t> ids;
  };
  std::vector<Request> requests;   // every prompt rendered before the card is opened
  std::ifstream in(prompts);
  if (!in) throw std::runtime_error("cannot read " + prompts);
  for (std::string line; std::getline(in, line);) {
    if (line.empty()) continue;
    const auto req = nlohmann::ordered_json::parse(line);
    requests.push_back({req.at("category"), req.at("id"), std::min(max_ids, req.value("max_tokens", max_ids)),
                        tokenizer.encode(render(req))});
    const Request& r = requests.back();
    if (r.ids.size() + max_ids + rows + 1 > setup.max_len) throw std::runtime_error(r.cat + "/" + r.id + ": too long");
    if (seconds <= 0) std::printf("%s/%s: %zu ids\n", r.cat.c_str(), r.id.c_str(), r.ids.size());
  }
  if (seconds <= 0) return 0;
  for (uint32_t n = 0; n < requests.size() && since() < seconds; ++n) {
    const auto& [cat, id, most, prompt] = requests[n];
    const std::string key = cat + "__" + id;
    for (Arm& arm : arms) {
      arm.s.seed = 1000 + n;
      const Answer a = answer(prompt, most, arm.s);
      const auto put = [&](const std::string& name, const char* dtype, std::vector<uint64_t> shape, const auto& v) {
        const auto* p = reinterpret_cast<const uint8_t*>(v.data());
        arm.ts[key + name] = {dtype, std::move(shape), {p, p + v.size() * sizeof(v[0])}};
      };
      const uint64_t at = a.chain.size() / rows;
      put(".ids", "I32", {a.ids.size()}, a.ids);
      put(".chain", "I32", {at, rows}, a.chain);
      put(".cand", "I32", {at, rows, kTopK}, a.cand);
      put(".table", "F32", {at, rows, kTopK, kTopK}, a.table);
      const std::string about = nlohmann::json{{"name", cat + "/" + id}, {"n_prompt", a.n_prompt}, {"n", a.ids.size()},
                                               {"temperature", arm.s.greedy ? 0.0f : arm.s.temperature},
                                               {"seed", arm.s.seed}}
                                    .dump();
      const std::string quoted = nlohmann::json(about).dump();   // the writer puts the quotes around it
      arm.meta[key] = quoted.substr(1, quoted.size() - 2);
      ++arm.answers;
      arm.ids += uint32_t(a.ids.size()) - a.n_prompt;
      arm.steps += a.steps;
      std::printf("%6.1f s %s %s/%s: %u ids read, %zu written, %u steps\n", since(), arm.name, cat.c_str(), id.c_str(),
                  a.n_prompt, a.ids.size() - a.n_prompt, a.steps);
      std::fflush(stdout);
    }
  }
  for (Arm& a : arms) {
    if (a.answers == 0) throw std::runtime_error("no answer recorded within " + std::to_string(seconds) + " s");
    safetensors_writer::write_safetensors(out + "." + a.name + ".safetensors", a.ts, a.meta);
    std::printf("%s: %u answers, %u ids, %.3f ids a step\n", a.name, a.answers, a.ids, double(a.ids) / a.steps);
  }
  std::printf("done in %.1f s\n", since());
  return 0;
}

}  // namespace draft_recorder
