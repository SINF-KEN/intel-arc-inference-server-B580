#pragma once
// d1-Omni-2B (LFM3's text model, one pass a request, no decode) in b70-decode and b70-serve: the checkpoint test, the
// bench of b70-decode --bench (the route of b70-serve: cli/d1_serve.h).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <map>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "audio/decode.h"
#include "audio/log_mel.h"
#include "audio/resample.h"
#include "common/json.h"
#include "l0/context.h"
#include "loader/snapshot.h"
#include "model/lfm3.h"
#include "runtime/prefill_backend.h"
#include "runtime/lfm3/audio_encoder.h"
#include "runtime/lfm3/lfm3_pass.h"

namespace cli::d1 {

inline bool is_d1(const std::string& path) {
  try {
    const auto dir = loader::resolve_snapshot(path);
    return model::is_lfm3_model_type(loader::model_type_of(loader::read_json(dir + "config.json")));
  } catch (const std::exception&) {
    return false;
  }
}

// A sequence of `len` tokens: `questions` questions of q tokens each after the state (q = len / (2 x questions), at
// most 32), every question's last row through the head at kAsked ids (a choice of 26 options in two forms, d1's
// readout: A and " A"); ids drawn below the vocabulary.
inline constexpr uint32_t kAsked = 52;
// the decoded audio (16 kHz fp32) the requests being answered hold at most, together
inline constexpr size_t kLiveAudioBytes = size_t(2) << 30;
inline runtime::lfm3::Sequence synthetic(uint32_t len, uint32_t questions, uint32_t vocab) {
  runtime::lfm3::Sequence s;
  const uint32_t q = std::max(1u, std::min(32u, len / (2 * questions)));
  s.state_len = len - q * questions;
  uint64_t r = 0x9E3779B97F4A7C15ull;
  for (uint32_t t = 0; t < len; ++t) {
    r ^= r << 13;
    r ^= r >> 7;
    r ^= r << 17;
    s.ids.push_back(uint32_t(r % vocab));
    s.question.push_back(t < s.state_len ? -1 : int32_t((t - s.state_len) / q));
  }
  for (uint32_t j = 0; j < questions; ++j) s.head_rows.push_back(s.state_len + (j + 1) * q - 1);
  s.slot_rows = s.head_rows;
  std::vector<uint32_t> asked;
  for (uint32_t i = 0; i < kAsked; ++i) asked.push_back(uint32_t((0x9E3779B9ull * (i + 1)) % vocab));
  s.head_ids.assign(questions, asked);
  return s;
}

// --prefill-backend l0-int8 on d1: the model's W8A8 export (loader::lfm3_w8a8_source) in place of the bf16 linears.
inline bool w8a8(bool given, runtime::PrefillBackend backend) {
  return given && backend == runtime::PrefillBackend::L0Int8;
}

// b70-decode d1 --bench --prefill-length a,b,...: each length with 1 and 16 questions, a warm-up pass and the median of
// five, the head included; ms and tokens/s a row. With B70_PREFILL_PROFILE=2 one more pass a length (1 question) prints
// its launches by stage and entry and a "pp:" line (tools/probe/step_budget.py --prompt --model d1-omni-2b).
inline int bench(const std::string& path, const std::vector<uint32_t>& lens, bool w8a8) {
  l0::Context ctx(0);
  runtime::lfm3::Pass pass(ctx, path, w8a8);
  std::print("{} on {}: {:.2f} GB of weights, {}\n", pass.desc().name, ctx.name(), pass.weight_bytes() / 1e9,
             w8a8 ? "W8A8" : "bf16");
  std::print("| tokens | questions | ms | tokens/s |\n|---|---|---|---|\n");
  for (uint32_t len : lens.empty() ? std::vector<uint32_t>{200, 1024, 4096} : lens)
    for (uint32_t questions : {1u, 16u}) {
      const runtime::lfm3::Sequence s = synthetic(len, questions, pass.desc().vocab);
      (void)pass.run(s);
      std::vector<double> ms;
      for (int i = 0; i < 5; ++i) ms.push_back(pass.run(s).ms);
      std::sort(ms.begin(), ms.end());
      std::print("| {} | {} | {:.2f} | {:.0f} |\n", len, questions, ms[2], len / ms[2] * 1e3);
    }
  const char* prof = std::getenv("B70_PREFILL_PROFILE");
  if (prof == nullptr || std::string(prof) != "2") return 0;
  for (uint32_t len : lens.empty() ? std::vector<uint32_t>{200, 1024, 4096} : lens) {
    const runtime::lfm3::Answer a = pass.run(synthetic(len, 1, pass.desc().vocab));
    std::print("  per-launch trace (B70_PREFILL_PROFILE=2): stage, entry, launches, L0_gpu_ms\n");
    size_t n = 0;
    for (const auto& [key, e] : a.profile) {
      std::print("    {:<13} {:<36} {:8d} {:10.3f}\n", key.first, key.second, e.first, e.second);
      n += e.first;
    }
    std::print("pp: {} ids in {:.2f} ms (chunk {}, PROFILED), {} L0 launches\n", len, a.ms, len, n);
  }
  return 0;
}

// The launches of a profiled run by stage and entry (B70_PREFILL_PROFILE=2); their count.
inline size_t print_profile(const std::map<std::pair<std::string, std::string>, std::pair<size_t, double>>& profile) {
  std::print("  per-launch trace (B70_PREFILL_PROFILE=2): stage, entry, launches, L0_gpu_ms\n");
  size_t n = 0;
  for (const auto& [key, e] : profile) {
    std::print("    {:<13} {:<36} {:8d} {:10.3f}\n", key.first, key.second, e.first, e.second);
    n += e.first;
  }
  return n;
}

// b70-decode d1-Omni-2B --bench --audio-seconds a,b,...: a seeded noise clip of each length at 16 kHz, its log-mel
// features on the host, its encode on the card (a warm-up and the median of five, the copies included), then the pass
// with the clip's rows heading the state and 1 and 16 questions after it (as the text bench: a warm-up pass and the
// median of five). With B70_PREFILL_PROFILE=2 one more encode and one more pass (1 question) a length print their
// launches by stage and entry, an "audio:" and a "pp:" line.
inline int bench_audio(const std::string& path, const std::vector<uint32_t>& seconds, bool w8a8) {
  l0::Context ctx(0);
  runtime::lfm3::Pass pass(ctx, path, w8a8);
  if (!runtime::lfm3::has_audio(path))
    throw std::runtime_error("--audio-seconds: " + pass.desc().name + " has no audio encoder (d1-Omni-2B has)");
  runtime::lfm3::AudioEncoder encoder(ctx, path);
  const common::json::Value cfg = loader::read_json(loader::resolve_snapshot(path) + "config.json");
  const common::json::Value* id = cfg.find("audio_token_id");
  if (id == nullptr || !id->is_number()) throw std::runtime_error("--audio-seconds: config.json has no audio_token_id");
  const uint32_t audio_id = uint32_t(id->num());
  std::print("{} on {}: {:.2f} GB of weights, {}; audio encoder {:.2f} GB\n", pass.desc().name, ctx.name(),
             pass.weight_bytes() / 1e9, w8a8 ? "W8A8" : "bf16", encoder.weight_bytes() / 1e9);
  std::print("| audio s | rows | front end ms | encode ms | tokens | questions | pass ms |\n|---|---|---|---|---|---|---|\n");
  const bool profiled = [] {
    const char* p = std::getenv("B70_PREFILL_PROFILE");
    return p != nullptr && std::string(p) == "2";
  }();
  for (uint32_t sec : seconds) {
    if (sec == 0 || sec > audio::kMaxClipSeconds)
      throw std::runtime_error("--audio-seconds: a clip is 1 to 600 s, not " + std::to_string(sec));
    std::vector<float> samples(size_t(sec) * audio::kTargetRate);
    uint64_t r = 0x2545F4914F6CDD1Dull + sec;
    for (float& x : samples) {
      r ^= r << 13;
      r ^= r >> 7;
      r ^= r << 17;
      x = float(int32_t(r >> 40) - (1 << 23)) / float(1 << 25);   // noise at a quarter of full scale
    }
    const auto f0 = std::chrono::steady_clock::now();
    const std::vector<uint16_t> features = audio::features(samples);
    const double front = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - f0).count();
    (void)encoder.encode(features);
    std::vector<double> enc;
    runtime::lfm3::AudioEncoder::Encoded e;
    for (int i = 0; i < 5; ++i) {
      e = encoder.encode(features);
      enc.push_back(e.ms);
    }
    std::sort(enc.begin(), enc.end());
    const uint32_t n = e.n;
    const std::shared_ptr<const void> rows(e.rows, e.rows->ptr());
    // the clip's run from row 1 (its markers' rows around it), the questions after the state
    auto sequence = [&](uint32_t questions) {
      runtime::lfm3::Sequence s = synthetic(n + 2 + 32 * questions, questions, pass.desc().vocab);
      for (uint32_t& id : s.ids)
        if (id == audio_id) --id;
      std::fill(s.ids.begin() + 1, s.ids.begin() + 1 + n, audio_id);
      s.media.push_back({1, n, rows});
      return s;
    };
    for (uint32_t questions : {1u, 16u}) {
      const runtime::lfm3::Sequence s = sequence(questions);
      (void)pass.run(s);
      std::vector<double> ms;
      for (int i = 0; i < 5; ++i) ms.push_back(pass.run(s).ms);
      std::sort(ms.begin(), ms.end());
      std::print("| {} | {} | {:.1f} | {:.2f} | {} | {} | {:.2f} |\n", sec, n, front, enc[2], s.ids.size(), questions,
                 ms[2]);
    }
    if (!profiled) continue;
    const runtime::lfm3::AudioEncoder::Encoded pe = encoder.encode(features);
    const size_t el = print_profile(pe.profile);
    std::print("audio: {} s, {} rows in {:.2f} ms (PROFILED), {} L0 launches\n", sec, n, pe.ms, el);
    const runtime::lfm3::Sequence s = sequence(1);
    const runtime::lfm3::Answer a = pass.run(s);
    const size_t pl = print_profile(a.profile);
    std::print("pp: {} ids in {:.2f} ms (chunk {}, PROFILED), {} L0 launches\n", s.ids.size(), a.ms, s.ids.size(), pl);
  }
  return 0;
}

}  // namespace cli::d1
