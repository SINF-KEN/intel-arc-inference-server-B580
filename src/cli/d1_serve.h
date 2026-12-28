#pragma once
// b70-serve's routes for d1-Omni-2B and d1-2B (cli/d1.h): the decision routes (the questions in, the answers out) and
// the raw slots route (up to 8 waiting sequences in one pass).
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <deque>
#include <exception>
#include <format>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "audio/log_mel.h"
#include "audio/resample.h"
#include "cli/d1.h"
#include "loader/snapshot.h"
#include "runtime/lfm3/audio_encoder.h"
#include "runtime/lfm3/decide.h"
#include "server/api_key.h"
#include "server/metrics.h"
#include "server/toolcall.h"

namespace cli::d1 {

inline std::string base64(const void* data, size_t n) {
  static constexpr char kA[] = "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/";
  const auto* p = static_cast<const uint8_t*>(data);
  std::string out;
  out.reserve((n + 2) / 3 * 4);
  for (size_t i = 0; i < n; i += 3) {
    const uint32_t v = uint32_t(p[i]) << 16 | (i + 1 < n ? uint32_t(p[i + 1]) << 8 : 0) | (i + 2 < n ? p[i + 2] : 0);
    out += kA[v >> 18];
    out += kA[(v >> 12) & 63];
    out += i + 1 < n ? kA[(v >> 6) & 63] : '=';
    out += i + 2 < n ? kA[v & 63] : '=';
  }
  return out;
}

// d1-Omni-2B's audio: a request body may reach 256 MiB (600 s of 48 kHz stereo 16-bit WAV is 154 MB in base64), and
// the requests being answered hold at most 2 GiB of decoded audio together (their clips' 16 kHz samples, fp32); a
// request that would pass it is answered 503 with Retry-After.
inline constexpr size_t kAudioBodyBytes = size_t(256) << 20;

// The decoded audio a request holds, counted against the live budget while it is answered; ok() false when the budget
// had no room for it (nothing is held then).
class AudioHold {
 public:
  AudioHold(std::atomic<size_t>& live, size_t bytes, size_t budget) : live_(live) {
    size_t cur = live_.load();
    while (cur + bytes <= budget)
      if (live_.compare_exchange_weak(cur, cur + bytes)) {
        bytes_ = bytes;
        ok_ = true;
        return;
      }
  }
  ~AudioHold() { live_ -= bytes_; }
  AudioHold(const AudioHold&) = delete;
  AudioHold& operator=(const AudioHold&) = delete;
  bool ok() const { return ok_; }

 private:
  std::atomic<size_t>& live_;
  size_t bytes_ = 0;
  bool ok_ = false;
};

// b70-serve d1 --metrics: GET /metrics (server/metrics.h) - each route's requests by status (b70:d1_requests_total),
// and of the decision requests answered their latency (vllm:e2e_request_latency_seconds), the tokens read
// (vllm:prompt_tokens_total), the questions answered (b70:d1_questions_total) and how they ended
// (vllm:request_success_total: stop when answered, error when the card failed; a refused one, a 400, counts in
// b70:d1_requests_total only); the audio clips encoded on both routes and their seconds (b70:d1_audio_clips_total,
// b70:d1_audio_seconds_total).
class Meter {
 public:
  explicit Meter(const std::string& model)
      : labels_(server::label("model_name", model) + "," + server::label("engine", "0")) {}
  void request(const char* route, int status) {
    const std::lock_guard<std::mutex> g(mu_);
    ++requests_[{route, status}];
  }
  void answered(double seconds, uint64_t tokens, uint64_t questions) {
    latency_.observe(seconds);
    tokens_.add(tokens);
    questions_.add(questions);
    answered_.add(1);
  }
  void failed() { failed_.add(1); }
  void audio(uint64_t clips, double seconds) {
    clips_.add(clips);
    const std::lock_guard<std::mutex> g(mu_);
    audio_seconds_ += seconds;
  }
  std::string text() const {
    std::string out;
    server::write_head(out, "vllm:e2e_request_latency_seconds", "Histogram of e2e request latency in seconds.",
                       "histogram");
    latency_.write(out, "vllm:e2e_request_latency_seconds", labels_);
    server::write_head(out, "vllm:prompt_tokens_total", "Number of prefill tokens processed.", "counter");
    server::write_sample(out, "vllm:prompt_tokens_total", labels_, double(tokens_.get()));
    server::write_head(out, "vllm:request_success_total", "Count of successfully processed requests.", "counter");
    server::write_sample(out, "vllm:request_success_total", labels_ + "," + server::label("finished_reason", "stop"),
                         double(answered_.get()));
    server::write_sample(out, "vllm:request_success_total", labels_ + "," + server::label("finished_reason", "error"),
                         double(failed_.get()));
    server::write_head(out, "b70:d1_questions_total", "Questions answered by the decision routes.", "counter");
    server::write_sample(out, "b70:d1_questions_total", labels_, double(questions_.get()));
    server::write_head(out, "b70:d1_audio_clips_total", "Audio clips encoded.", "counter");
    server::write_sample(out, "b70:d1_audio_clips_total", labels_, double(clips_.get()));
    server::write_head(out, "b70:d1_requests_total", "Requests by route and HTTP status.", "counter");
    {
      const std::lock_guard<std::mutex> g(mu_);
      for (const auto& [key, n] : requests_)
        server::write_sample(out, "b70:d1_requests_total",
                             labels_ + "," + server::label("route", key.first) + "," +
                                 server::label("status", std::to_string(key.second)),
                             double(n));
      server::write_head(out, "b70:d1_audio_seconds_total", "Seconds of audio encoded (at 16 kHz).", "counter");
      server::write_sample(out, "b70:d1_audio_seconds_total", labels_, audio_seconds_);
    }
    server::write_info(out, labels_, "1 card");
    return out;
  }

 private:
  std::string labels_;
  mutable std::mutex mu_;
  std::map<std::pair<std::string, int>, uint64_t> requests_;
  server::Histogram latency_{server::request_latency_buckets()};
  server::Counter tokens_, questions_, answered_, failed_, clips_;
  double audio_seconds_ = 0;
};

// Up to kMaxSeqs waiting sequences in one pass (runtime::lfm3::Pass::run over a list: each answer bitwise its
// sequence's own pass). A request queues its sequences; whoever holds the pass lock takes the oldest waiting ones (at
// most kPassRows rows together) and runs them, so requests that arrive while a pass runs share the next one. A pass
// that throws runs its sequences again one at a time, so a bad sequence fails only its own request.
class Packer {
 public:
  static constexpr size_t kMaxSeqs = 8;
  Packer(runtime::lfm3::Pass& pass, std::mutex& one_pass) : pass_(pass), one_pass_(one_pass) {}
  std::vector<runtime::lfm3::Answer> run(std::span<const runtime::lfm3::Sequence* const> seqs) {
    std::vector<Job> jobs(seqs.size());
    {
      const std::lock_guard<std::mutex> g(queue_);
      for (size_t i = 0; i < seqs.size(); ++i) {
        jobs[i].s = seqs[i];
        waiting_.push_back(&jobs[i]);
      }
    }
    for (;;) {
      const std::lock_guard<std::mutex> p(one_pass_);
      std::vector<Job*> batch;
      {
        const std::lock_guard<std::mutex> g(queue_);
        bool mine = true;
        for (const Job& j : jobs) mine = mine && j.done;
        if (mine) break;
        size_t rows = 0;
        while (!waiting_.empty() && batch.size() < kMaxSeqs &&
               rows + waiting_.front()->s->ids.size() <= runtime::lfm3::kPassRows) {
          rows += waiting_.front()->s->ids.size();
          batch.push_back(waiting_.front());
          waiting_.pop_front();
        }
        if (batch.empty() && !waiting_.empty()) {   // one sequence past the rows: its own pass refuses it
          batch.push_back(waiting_.front());
          waiting_.pop_front();
        }
      }
      run_batch(batch);
    }
    std::vector<runtime::lfm3::Answer> out;
    for (Job& j : jobs) {
      if (j.error) std::rethrow_exception(j.error);
      out.push_back(std::move(j.answer));
    }
    return out;
  }

 private:
  struct Job {
    const runtime::lfm3::Sequence* s = nullptr;
    runtime::lfm3::Answer answer;
    std::exception_ptr error;
    bool done = false;
  };
  // under the pass lock
  void run_batch(const std::vector<Job*>& batch) {
    std::vector<const runtime::lfm3::Sequence*> p;
    for (const Job* j : batch) p.push_back(j->s);
    std::vector<runtime::lfm3::Answer> got;
    try {
      got = pass_.run(p);
    } catch (...) {
      if (batch.size() == 1) {
        const std::lock_guard<std::mutex> g(queue_);
        batch[0]->error = std::current_exception();
        batch[0]->done = true;
        return;
      }
      for (Job* j : batch) run_batch({j});
      return;
    }
    const std::lock_guard<std::mutex> g(queue_);
    for (size_t i = 0; i < batch.size(); ++i) {
      batch[i]->answer = std::move(got[i]);
      batch[i]->done = true;
    }
  }
  runtime::lfm3::Pass& pass_;
  std::mutex& one_pass_;
  std::mutex queue_;
  std::deque<Job*> waiting_;
};

// b70-serve d1: POST /v1/d1/slots runs one sequence -
//   {"ids": [...], "state_len": S, "question": [...] (-1 on the state), "slot_rows": [...], "head_rows": [...],
//    "head_ids": [[...], ...] (optional, one list a head row), "state_rows": R, "media": [clip, ...] (optional)}
// and answers {"slot_hidden", "logits", "state_hidden": base64 of little-endian bf16 ([rows][2048], [head rows]
// [vocab] or each head row's head_ids in order, [R][2048]), "ms"}; d1's own host code (prompts, packing, pointer
// reads, calibration) stays the client's. With `media` (d1-Omni-2B), the clips in the order of the ids' <|audio|>
// runs, each run as long as its clip's encoder rows (d1's placeholder check), the clips are encoded and their rows
// take the runs' places; the answer adds "audio_ms", the encodes on the card.
//
// POST /v1/decisions (and /v1/systemone, the same handler) answers d1's own requests -
//   {"model", "state" (a string, any JSON value, or null), "questions": {name: {"type", "instructions", "criteria",
//    ...}}, "read_kwargs": {"set_size", "score_readout", "abstain_below"}}
// with {"model", "answers": {name: answer}, "usage": {"input_tokens", "output_tokens": 0}}; a JSON array of requests
// is answered by an array in the same order. Prompts, packing, readouts and reading the values are the engine's
// (runtime/lfm3/decide.h); a request it cannot answer (pictures, audio on d1-2B, past the limits) is refused with a
// 400 naming why. d1-Omni-2B takes audio (`media` and spoken questions): a request's clips are decoded and their
// log-mel features made on its own thread, then each clip is encoded once under the pass lock and its rows shared by
// every sequence that reads it. `model` names the responses' model field. `audio_budget`: the live decoded audio
// (kLiveAudioBytes; the test sets a small one).
// GET /health answers 200 once the model is loaded; GET /ready too, and 503 {"status":"full"} while `max_queued`
// requests already wait for the pass running (--max-queued-requests): one more is refused with 429 and Retry-After.
// Non-null `api_keys` (--api-key, --api-keys) refuse a request to the routes but /health and /ready (and /metrics with
// an unnamed key) that sends another key or none with 401 (server/api_key.h); named keys' limits are the chat server's
// alone. `listening` runs once the model is loaded, before the port is taken; `server` is set while it listens.
inline int serve(const std::string& path, bool w8a8, const std::string& model, const std::string& host, int port,
                 bool metrics, std::optional<uint32_t> max_queued, std::shared_ptr<server::ApiKeys> api_keys,
                 std::function_ref<void()> listening,
                 std::atomic<httplib::Server*>& server, size_t audio_budget = kLiveAudioBytes) {
  l0::Context ctx(0);
  runtime::lfm3::Pass pass(ctx, path, w8a8);
  std::optional<runtime::lfm3::AudioEncoder> encoder;
  if (runtime::lfm3::has_audio(path)) encoder.emplace(ctx, path);
  const runtime::lfm3::Decider decider(loader::resolve_snapshot(path));
  std::mutex one_pass;
  Packer packer(pass, one_pass);
  httplib::Server svr;
  if (encoder) svr.set_payload_max_length(kAudioBodyBytes);
  server::require_api_key(svr, std::move(api_keys));
  const auto error = [](httplib::Response& r, int status, const std::string& message) {
    r.status = status;
    r.set_content(nlohmann::json{{"error", {{"message", message}, {"type", "invalid_request_error"}}}}.dump(),
                  "application/json");
  };
  svr.Get("/health", [](const httplib::Request&, httplib::Response& r) {
    r.set_content(R"({"status":"ok"})", "application/json");
  });
  // the decision and slots requests received and not yet answered: one runs, the rest wait for its pass
  std::atomic<uint32_t> in_flight{0};
  const auto full = [&] { return max_queued && in_flight.load() > *max_queued; };
  svr.Get("/ready", [&](const httplib::Request&, httplib::Response& r) {
    if (full()) r.status = 503;
    r.set_content(nlohmann::json{{"status", full() ? "full" : "ready"}}.dump(), "application/json");
  });
  // A route's handler counted in in_flight, refused with 429 when the queue is full.
  const auto queued = [&](auto handler) {
    return [&, handler](const httplib::Request& req, httplib::Response& r) {
      if (++in_flight > (max_queued ? *max_queued + 1 : UINT32_MAX)) {
        --in_flight;
        r.set_header("Retry-After", "1");
        r.status = 429;
        r.set_content(nlohmann::json{{"error", {{"message", "server busy: " + std::to_string(*max_queued) +
                                                                " requests queued"},
                                                {"type", "rate_limit_exceeded"}}}}.dump(),
                      "application/json");
        return;
      }
      handler(req, r);
      --in_flight;
    };
  };
  std::optional<Meter> meter;
  if (metrics) {
    meter.emplace(model);
    svr.Get("/metrics", [&](const httplib::Request&, httplib::Response& r) {
      r.set_content(meter->text(), "text/plain; version=0.0.4; charset=utf-8");
    });
    // each of the model's routes by the status it answered (just before the response is written)
    svr.set_post_routing_handler([&](const httplib::Request& req, httplib::Response& r) {
      for (const char* route : {"/v1/decisions", "/v1/systemone", "/v1/d1/slots"})
        if (req.path == route) meter->request(route, r.status);
    });
  }
  std::atomic<size_t> live_audio{0};
  const auto audio_bytes = [](const std::vector<runtime::lfm3::Plan::Clip>& clips) {
    size_t b = 0;
    for (const runtime::lfm3::Plan::Clip& c : clips) b += c.samples.size() * sizeof(float);
    return b;
  };
  const auto audio_busy = [&](httplib::Response& r) {
    r.set_header("Retry-After", "1");
    r.status = 503;
    r.set_content(nlohmann::json{{"error", {{"message", "server busy: the requests being answered hold " +
                                                            std::to_string(audio_budget >> 20) +
                                                            " MiB of decoded audio; retry"},
                                            {"type", "server_busy"}}}}.dump(),
                  "application/json");
  };
  // A request's clips: features on its own thread, then each encoded once under the pass lock; their rows, the encodes'
  // milliseconds on the card added to `ms`
  const auto encode = [&](const std::vector<runtime::lfm3::Plan::Clip>& clips, double& ms) {
    if (!encoder) throw std::runtime_error("this checkpoint has no audio encoder");
    std::vector<std::vector<uint16_t>> features;
    double seconds = 0;
    for (const runtime::lfm3::Plan::Clip& c : clips) {
      features.push_back(audio::features(c.samples));
      seconds += double(c.samples.size()) / audio::kTargetRate;
    }
    std::vector<runtime::lfm3::MediaRows> rows;
    {
      const std::lock_guard<std::mutex> g(one_pass);
      for (const std::vector<uint16_t>& f : features) {
        runtime::lfm3::AudioEncoder::Encoded e = encoder->encode(f);
        ms += e.ms;
        rows.push_back({0, e.n, std::shared_ptr<const void>(e.rows, e.rows->ptr())});
      }
    }
    if (meter) meter->audio(clips.size(), seconds);
    return rows;
  };
  const auto decisions = [&](const httplib::Request& req, httplib::Response& r) {
    const auto t0 = std::chrono::steady_clock::now();
    std::vector<runtime::lfm3::Plan> plans;
    nlohmann::ordered_json body;
    try {   // every request of a batch is checked before the card runs any
      if (server::json_nests_past(req.body)) throw runtime::lfm3::Refused(server::body_too_deep());
      body = nlohmann::ordered_json::parse(req.body);
      if (body.is_array()) {
        for (size_t i = 0; i < body.size(); ++i) {
          try {
            plans.push_back(decider.plan(body[i]));
          } catch (const runtime::lfm3::Refused& e) {
            throw runtime::lfm3::Refused("request " + std::to_string(i) + ": " + e.what());
          }
        }
      } else {
        plans.push_back(decider.plan(body));
      }
    } catch (const nlohmann::json::exception& e) {
      return error(r, 400, std::string("the body is no JSON request: ") + e.what());
    } catch (const runtime::lfm3::Refused& e) {
      return error(r, 400, e.what());
    }
    size_t held_bytes = 0;
    for (const runtime::lfm3::Plan& plan : plans) held_bytes += audio_bytes(plan.clips);
    const AudioHold held(live_audio, held_bytes, audio_budget);
    if (!held.ok()) return audio_busy(r);
    uint64_t tokens = 0, questions = 0;
    try {
      nlohmann::ordered_json out = nlohmann::ordered_json::array();
      for (runtime::lfm3::Plan& plan : plans) {
        if (!plan.clips.empty()) {   // each clip once; every sequence's runs read its rows
          double ms = 0;
          const auto rows = encode(plan.clips, ms);
          for (size_t g = 0; g < plan.sequences.size(); ++g)
            for (const runtime::lfm3::Plan::Run& run : plan.groups[g].runs)
              plan.sequences[g].media.push_back({run.row, rows[run.clip].n, rows[run.clip].bf16});
        }
        std::vector<const runtime::lfm3::Sequence*> seqs;
        for (const runtime::lfm3::Sequence& s : plan.sequences) seqs.push_back(&s);
        const std::vector<runtime::lfm3::Answer> passes = packer.run(seqs);
        nlohmann::ordered_json a = decider.answer(plan, passes, pass.desc().hidden);
        tokens += a["usage"].value("input_tokens", uint64_t(0));
        questions += a["answers"].size();
        out.push_back({{"model", model}, {"answers", std::move(a["answers"])}, {"usage", std::move(a["usage"])}});
      }
      r.set_content((body.is_array() ? out : out[0]).dump(), "application/json");
      if (meter) meter->answered(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count(), tokens,
                                 questions);
    } catch (const std::exception& e) {
      if (meter) meter->failed();
      error(r, 500, e.what());
    }
  };
  svr.Post("/v1/decisions", queued(decisions));
  svr.Post("/v1/systemone", queued(decisions));
  svr.Post("/v1/d1/slots", queued([&](const httplib::Request& req, httplib::Response& r) {
    try {
      if (server::json_nests_past(req.body)) throw runtime::lfm3::Refused(server::body_too_deep());
      const nlohmann::ordered_json j = nlohmann::ordered_json::parse(req.body);
      runtime::lfm3::Sequence s;
      s.ids = j.at("ids").get<std::vector<uint32_t>>();
      s.state_len = j.at("state_len").get<uint32_t>();
      s.question = j.at("question").get<std::vector<int32_t>>();
      s.slot_rows = j.value("slot_rows", std::vector<uint32_t>{});
      s.head_rows = j.value("head_rows", std::vector<uint32_t>{});
      s.head_ids = j.value("head_ids", std::vector<std::vector<uint32_t>>{});
      s.state_rows = j.value("state_rows", 0u);
      // the clips in the order of the ids' <|audio|> runs, each run its clip's rows long (d1's placeholder check)
      std::vector<runtime::lfm3::Plan::Clip> clips;
      if (j.contains("media") && !j["media"].is_null()) {
        if (!j["media"].is_array()) throw runtime::lfm3::Refused("\"media\" is a list of audio clips");
        double seconds = 0;
        for (size_t i = 0; i < j["media"].size(); ++i) {
          clips.push_back(decider.clip(j["media"][i], "media item " + std::to_string(i)));
          seconds += double(clips.back().samples.size()) / audio::kTargetRate;
          if (seconds > runtime::lfm3::kMaxRequestAudioSeconds)
            throw runtime::lfm3::Refused("media item " + std::to_string(i) + ": past the " +
                                         std::to_string(int(runtime::lfm3::kMaxRequestAudioSeconds)) +
                                         " s of audio one request holds");
        }
      }
      std::vector<std::pair<uint32_t, uint32_t>> runs;   // each <|audio|> run's first id and length
      for (uint32_t i = 0; i < s.ids.size() && !clips.empty(); ++i)
        if (s.ids[i] == decider.audio_id()) {
          if (i == 0 || s.ids[i - 1] != decider.audio_id()) runs.emplace_back(i, 0);
          ++runs.back().second;
        }
      if (runs.size() != clips.size())
        throw runtime::lfm3::Refused("the ids hold " + std::to_string(runs.size()) + " <|audio|> runs and media " +
                                     std::to_string(clips.size()) + " clips");
      for (size_t c = 0; c < clips.size(); ++c)
        if (runs[c].second != clips[c].rows)
          throw runtime::lfm3::Refused("the <|audio|> run at id " + std::to_string(runs[c].first) + " is " +
                                       std::to_string(runs[c].second) + " ids long, and media item " +
                                       std::to_string(c) + " encodes to " + std::to_string(clips[c].rows) + " rows");
      const AudioHold held(live_audio, audio_bytes(clips), audio_budget);
      if (!held.ok()) return audio_busy(r);
      double audio_ms = 0;
      if (!clips.empty()) {
        const auto rows = encode(clips, audio_ms);
        for (size_t c = 0; c < clips.size(); ++c) s.media.push_back({runs[c].first, rows[c].n, rows[c].bf16});
      }
      const runtime::lfm3::Sequence* one = &s;
      const runtime::lfm3::Answer a = std::move(packer.run(std::span(&one, 1)).front());
      nlohmann::json out{{"slot_hidden", base64(a.slot_hidden.data(), a.slot_hidden.size() * 2)},
                         {"logits", base64(a.logits.data(), a.logits.size() * 2)},
                         {"state_hidden", base64(a.state_hidden.data(), a.state_hidden.size() * 2)},
                         {"ms", a.ms}};
      if (!clips.empty()) out["audio_ms"] = audio_ms;
      r.set_content(out.dump(), "application/json");
    } catch (const std::exception& e) {
      error(r, 400, e.what());
    }
  }));
  listening();
  std::print(stderr, "{} on {}: http://{}:{}/v1/decisions (also /v1/systemone; a sequence of up to {} "
             "questions, up to {} sequences in one pass), /v1/d1/slots ({}, {:.2f} GB of weights{})\n", pass.desc().name, ctx.name(), host, port,
             decider.set_size(), Packer::kMaxSeqs, w8a8 ? "W8A8" : "bf16", pass.weight_bytes() / 1e9,
             encoder ? std::format("; audio input on, encoder {:.2f} GB", encoder->weight_bytes() / 1e9) : "");
  if (meter)
    std::print(stderr, "metrics: http://{}:{}/metrics (vLLM metric names where one fits, b70:d1_* for the rest; vLLM's "
               "Grafana dashboard reads its latency, token and finish-reason panels as is: {})\n", host, port,
               server::kVllmDashboard);
  server = &svr;
  const bool ok = svr.listen(host, port);
  server = nullptr;
  if (!ok) throw std::runtime_error("failed to bind http://" + host + ":" + std::to_string(port));
  return 0;
}

}  // namespace cli::d1
