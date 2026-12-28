// muse_dflash_test - Muse Glimmer 1.5 DFlash 2 drafter verification on card:
//   muse_dflash_test <target-snapshot> <draft-snapshot> <prompts-dir> [n_tokens=64]
//   muse_dflash_test <target-snapshot> <draft-snapshot> --record <prompts.jsonl> <out> [max_ids=256] [seconds=240]
//
// Checks:
//   1. Attaching MuseDFlash to MuseEngine, prefill tap projection, propose() + verify_spec() + commit_spec()
//   2. Greedy speculative decoding at K = 3, 7, 15 produces the EXACT token ids of plain generate() (0 diffs)
//   3. Rollback after rejected drafts leaves state_bytes()/save_state() and subsequent tokens identical to plain
//   4. Reports measured draft ms, verify ms, commit ms, mean accepted tokens/round, and effective tok/s
//
// --record writes the drafter's candidates along the target's own answers instead (draft_recorder.h), 15 rows at every
// position, greedily and sampled at the model's own temperature 1, top-p 0.95, top-k 64.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/muse/muse_engine.h"
#ifdef B70_HAVE_TOKENIZER
#include <nlohmann/json.hpp>

#include "cli/muse_serve.h"
#include "loader/snapshot.h"
#include "runtime/draft_recorder.h"
#include "server/chat_muse.h"
#include "server/spec_accept.h"
#endif

namespace {

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot read " + path);
  std::vector<uint32_t> ids;
  uint32_t id = 0;
  while (f >> id) ids.push_back(id);
  return ids;
}

uint32_t argmax_row(const float* row, uint32_t vocab) {
  uint32_t best = 0;
  float bv = row[0];
  for (uint32_t i = 1; i < vocab; ++i) {
    if (row[i] > bv) {
      bv = row[i];
      best = i;
    }
  }
  return best;
}

#ifdef B70_HAVE_TOKENIZER
using Engine = runtime::muse::MuseEngine;
constexpr uint32_t kRows = 15;

// One answer of up to `max_ids` ids, with a draft of 15 at each of its positions but the last. The rounds are the
// engine's own - a draft, a 16-row verify - and their kept rows are committed one at a time, with a draft after each.
draft_recorder::Answer record_answer(Engine& eng, const std::vector<uint32_t>& prompt, uint32_t max_ids, const server::Sampling& s) {
  draft_recorder::Answer r;
  r.ids = prompt;
  r.n_prompt = uint32_t(prompt.size());
  eng.reset();
  uint32_t cur = eng.prefill(prompt);
  const uint64_t key = server::noise_key(s);
  const uint32_t vocab = eng.desc().vocab;
  cli::muse::SampledRows<Engine> rows(eng, vocab);
  if (!s.greedy) cur = server::draw(server::filter_probs(eng.logits().data(), vocab, s), {key, r.n_prompt - 1});
  r.ids.push_back(cur);
  const auto draft = [&]() -> const runtime::dflash::DFlashDraftOut& {
    const auto& o = eng.propose(cur, kRows, s.greedy ? 0.0f : server::dflash_temperature(s), key);
    r.draft(o, eng.draft_pairs(), kRows, cur);
    return o;
  };
  const auto ended = [&] { return cur == 200001 || cur == 200008 || r.ids.size() - prompt.size() >= max_ids; };
  while (!ended()) {
    const auto& o = draft();
    std::vector<uint32_t> run{cur};
    for (uint32_t j = 0; j < kRows; ++j) run.push_back(o.id(j));
    const uint32_t pos = eng.position();
    rows.expect(rows.takes(s));
    const std::vector<uint32_t> pred = eng.verify_spec_greedy(run);
    const server::AcceptResult a = s.greedy ? server::accept_greedy(pred.data(), run.data() + 1, kRows)
                                            : rows.accept(s, 0, run, {key, pos});
    ++r.steps;
    for (uint32_t i = 0; i <= a.accepted && !ended(); ++i) {
      eng.commit_rows({{0, 1, i}});
      cur = i < a.accepted ? run[i + 1] : a.next_token;
      r.ids.push_back(cur);
      if (i < a.accepted && !ended()) draft();
    }
  }
  return r;
}

int record(const std::string& snap, const std::string& draft_snap, const std::string& prompts, const std::string& out,
           uint32_t max_ids, double seconds) {
  const nlohmann::json kwargs{{"current_date", "2026-12-01"}};   // the prompts' ids do not move with the day
  server::Sampling sampled;
  sampled.top_k = 64;
  constexpr uint32_t kMaxLen = 40960;
  std::optional<l0::Context> ctx;
  std::optional<Engine> eng;
  return draft_recorder::record(
      {kRows, kMaxLen, sampled, loader::resolve_snapshot(snap) + "tokenizer.json"},
      [&](const nlohmann::ordered_json& req) {
        return server::muse_prompt(req.at("messages"), req.value("tools", nlohmann::ordered_json()),
                                   server::muse_controls(kwargs, nullptr, req.value("enable_thinking", false)));
      },
      [&](const std::vector<uint32_t>& prompt, uint32_t most, const server::Sampling& s) {
        if (!eng) {
          ctx.emplace(0);
          eng.emplace(*ctx, snap, kMaxLen, /*taps=*/false);
          eng->attach_drafter(draft_snap, /*pairs=*/true);
        }
        return record_answer(*eng, prompt, most, s);
      },
      prompts, out, max_ids, seconds);
}
#endif

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: muse_dflash_test <target-snapshot> <draft-snapshot> <prompts-dir> [n_tokens]\n");
    return 77;
  }
  const std::string snap = argv[1];
  const std::string draft_snap = argv[2];
  const std::string pdir = argv[3];
  if (pdir == "--record") {
#ifdef B70_HAVE_TOKENIZER
    if (argc >= 6)
      return record(snap, draft_snap, argv[4], argv[5], argc >= 7 ? uint32_t(std::stoul(argv[6])) : 256u,
                    argc >= 8 ? std::stod(argv[7]) : 240.0);
#endif
    std::fprintf(stderr, "muse_dflash_test: --record <prompts.jsonl> <out> [max_ids] [seconds], in a build with the tokenizer\n");
    return 2;
  }
  const uint32_t n_gen = argc >= 5 ? uint32_t(std::stoul(argv[4])) : 64u;
  if (!std::filesystem::exists(snap + "/config.json") || !std::filesystem::exists(draft_snap + "/config.json")) {
    std::printf("muse_dflash_test: SKIP (missing target or draft snapshot)\n");
    return 77;
  }

  l0::Context ctx(0);
  runtime::muse::MuseEngine eng(ctx, snap, /*max_len=*/4096, /*taps=*/false);
  const uint32_t vocab = eng.desc().vocab;

  // 1. Collect plain greedy reference tokens for prose, code, cjk BEFORE attaching drafter.
  struct Case {
    const char* name;
    std::vector<uint32_t> prompt;
    std::vector<uint32_t> ref_out;
    double plain_tps = 0.0;
  };
  std::vector<Case> cases;
  for (const char* name : {"prose", "code", "cjk"}) {
    Case c;
    c.name = name;
    c.prompt = read_ids(pdir + "/muse_" + name + ".ids");
    eng.reset();
    const uint32_t first = eng.prefill(c.prompt);
    double gen_s = 0.0;
    auto rest = eng.generate(n_gen - 1, &gen_s);
    c.ref_out.reserve(n_gen);
    c.ref_out.push_back(first);
    c.ref_out.insert(c.ref_out.end(), rest.begin(), rest.end());
    c.plain_tps = double(n_gen - 1) / gen_s;
    cases.push_back(std::move(c));
  }

  // 2. Attach DFlash 2 drafter.
  eng.attach_drafter(draft_snap);
  std::printf("muse_dflash_test: attached drafter in %.2f s (%.2f GiB device)\n",
              eng.drafter()->load_seconds(), double(eng.drafter()->device_bytes()) / double(1 << 30));

  // 3. Test speculative greedy decoding at K = 3, 7, 15 across prose, code, cjk.
  std::vector<float> vlogits;
  for (uint32_t K : {3u, 7u, 15u}) {
    std::printf("\n=== Speculative greedy K=%u (M=%u verify), %u tokens ===\n", K, K + 1, n_gen);
    for (const Case& c : cases) {
      eng.reset();
      uint32_t cur = eng.prefill(c.prompt);
      std::vector<uint32_t> got;
      got.reserve(n_gen);
      got.push_back(cur);

      double draft_ms = 0.0, verify_ms = 0.0, commit_ms = 0.0;
      uint32_t rounds = 0, total_accepted = 0;
      const auto t_start = std::chrono::steady_clock::now();
      while (got.size() < n_gen) {
        const uint32_t rem = n_gen - uint32_t(got.size());
        const uint32_t k_use = std::min(K, rem - 1);
        if (k_use == 0) {
          cur = eng.step(cur, eng.position());
          got.push_back(cur);
          break;
        }
        const auto td0 = std::chrono::steady_clock::now();
        const auto& dout = eng.propose(cur, k_use, 0.0f, 0);
        const auto td1 = std::chrono::steady_clock::now();
        draft_ms += std::chrono::duration<double, std::milli>(td1 - td0).count();

        std::vector<uint32_t> batch(1 + k_use);
        batch[0] = cur;
        for (uint32_t j = 0; j < k_use; ++j) batch[1 + j] = dout.id(j);

        const auto tv0 = std::chrono::steady_clock::now();
        const std::vector<uint32_t> preds = eng.verify_spec_greedy(batch);
        const auto tv1 = std::chrono::steady_clock::now();
        verify_ms += std::chrono::duration<double, std::milli>(tv1 - tv0).count();

        uint32_t accepted = 0;
        uint32_t next_tok = 0;
        for (uint32_t j = 0; j <= k_use; ++j) {
          const uint32_t pred = preds[j];
          if (j < k_use && pred == batch[1 + j]) {
            ++accepted;
          } else {
            next_tok = pred;
            break;
          }
        }
        const auto tc0 = std::chrono::steady_clock::now();
        eng.commit_spec(1 + accepted);
        const auto tc1 = std::chrono::steady_clock::now();
        commit_ms += std::chrono::duration<double, std::milli>(tc1 - tc0).count();

        for (uint32_t j = 0; j < accepted && got.size() < n_gen; ++j) got.push_back(batch[1 + j]);
        if (got.size() < n_gen) got.push_back(next_tok);
        cur = next_tok;
        total_accepted += accepted;
        ++rounds;
      }
      const double wall_s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t_start).count();
      CHECK_EQ(got.size(), c.ref_out.size());
      for (size_t i = 0; i < got.size(); ++i) {
        if (got[i] != c.ref_out[i]) {
          std::fprintf(stderr, "FAIL %s K=%u token %zu: got %u != ref %u\n", c.name, K, i, got[i], c.ref_out[i]);
          return 1;
        }
      }
      const double mean_acc = rounds ? double(total_accepted) / double(rounds) : 0.0;
      const double tps = double(n_gen - 1) / wall_s;
      std::printf(
          "  [PASS] %-5s | plain %5.1f t/s -> spec %5.1f t/s (%.2fx) | avg_acc %.2f/%u (%u rounds) | "
          "draft %.2f ms, verify %.2f ms, commit %.2f ms\n",
          c.name, c.plain_tps, tps, tps / c.plain_tps, mean_acc, K, rounds,
          rounds ? draft_ms / rounds : 0.0, rounds ? verify_ms / rounds : 0.0, rounds ? commit_ms / rounds : 0.0);
    }
  }

  // 4. Explicit rollback test: force 15 bogus draft tokens, verify_spec, commit_spec(1), verify next 8 tokens
  //    and persistent state match a clean plain walk byte for byte.
  {
    const auto& c = cases[1];  // code
    eng.reset();
    uint32_t tok = eng.prefill(c.prompt);
    std::vector<uint32_t> bogus(16, 12345u);
    bogus[0] = tok;
    eng.verify_spec(bogus, vlogits);
    const uint32_t next0 = argmax_row(vlogits.data(), vocab);
    CHECK_EQ(next0, c.ref_out[1]);
    eng.commit_spec(1);  // roll back all 15 bogus drafts
    std::vector<uint8_t> rolled_state(eng.state_bytes());
    eng.save_state(rolled_state.data());
    uint32_t cur = next0;
    for (uint32_t i = 2; i < 10; ++i) {
      cur = eng.step(cur, eng.position());
      CHECK_EQ(cur, c.ref_out[i]);
    }

    // Compare against clean plain step (no bogus drafts ever touched rings)
    eng.reset();
    tok = eng.prefill(c.prompt);
    const uint32_t clean_next0 = eng.step(tok, eng.position());
    CHECK_EQ(clean_next0, next0);
    std::vector<uint8_t> clean_state(eng.state_bytes());
    eng.save_state(clean_state.data());
    CHECK(rolled_state == clean_state);
    std::printf("\n  [PASS] rollback: 15 rejected drafts leave sliding rings, drafter rings and next 8 tokens byte-identical\n");
  }

  std::printf("\nmuse_dflash_test: PASS\n");
  return 0;
}
