// Host only: b70-serve --metrics (server/metrics.h). The Prometheus text itself - HELP / TYPE lines, cumulative
// buckets ending in +Inf with _count and _sum, vLLM's bucket bounds, label escaping - and what requests through the
// server record over HTTP, on the one-request server (tests/server/mock.h MockEngine with MTP bursts, StateMockEngine with
// the prefix cache) and under the scheduler (MockBatchEngine: two slots on one KV page pool, DFlash-like drafts): a
// request ended by EOS, one by max_tokens, one whose client hung up, a prefix cache hit and the speculative counters;
// without the flag there is no route.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/engine_slots.h"
#include "server/metrics.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

// A sample's value in the text (the line `<sample> <value>`); NaN when absent.
double value(const std::string& text, const std::string& sample) {
  std::istringstream in(text);
  for (std::string line; std::getline(in, line);)
    if (line.size() > sample.size() && line.compare(0, sample.size(), sample) == 0 && line[sample.size()] == ' ')
      return std::stod(line.substr(sample.size() + 1));
  return std::numeric_limits<double>::quiet_NaN();
}

bool has_line(const std::string& text, const std::string& line) {
  return text.find("\n" + line + "\n") != std::string::npos || text.rfind(line + "\n", 0) == 0;
}

void test_format() {
  CHECK_EQ(server::escape_label("a\"b\\c\nd"), std::string("a\\\"b\\\\c\\nd"));
  CHECK_EQ(server::label("model_name", "x\"y"), std::string("model_name=\"x\\\"y\""));
  CHECK_EQ(server::number(1), std::string("1.0"));
  CHECK_EQ(server::number(0.25), std::string("0.25"));
  CHECK_EQ(server::number(7680), std::string("7680.0"));
  CHECK_EQ(server::number(std::numeric_limits<double>::infinity()), std::string("+Inf"));
  CHECK(server::request_tokens_buckets(1024) ==
        (std::vector<double>{1, 2, 5, 10, 20, 50, 100, 200, 500, 1000}));
  CHECK_EQ(server::request_latency_buckets().size(), size_t(21));
  CHECK_EQ(server::time_to_first_token_buckets().back(), 2560.0);
  CHECK_EQ(server::inter_token_latency_buckets().front(), 0.01);

  server::Histogram h({1, 2});
  for (double v : {0.5, 1.0, 1.5, 7.0}) h.observe(v);
  std::string out;
  server::write_head(out, "x", "An x.", "histogram");
  h.write(out, "x", "m=\"a\"");
  CHECK_EQ(out, std::string("# HELP x An x.\n"
                            "# TYPE x histogram\n"
                            "x_bucket{m=\"a\",le=\"1.0\"} 2.0\n"   // le: 1.0 is in the first bucket
                            "x_bucket{m=\"a\",le=\"2.0\"} 3.0\n"
                            "x_bucket{m=\"a\",le=\"+Inf\"} 4.0\n"
                            "x_count{m=\"a\"} 4.0\n"
                            "x_sum{m=\"a\"} 10.0\n"));

  // the request record: every vLLM interval from its times, the speculative counters per position
  server::Metrics m("odd \"name\"", 1024, "tp - every layer split over two cards");
  server::Metrics::Request r;
  r.reason = "length";
  r.prompt_tokens = 100;
  r.cached_tokens = 60;
  r.generation_tokens = 11;
  r.max_tokens = 11;
  r.arrived = 10;
  r.scheduled = 10.5;
  r.first_token = 11;
  r.finished = 13;
  r.prefix_cache = true;
  m.finished(r);
  m.failed("abort");
  m.failed("error");
  m.spec_step(3, 2);
  m.spec_step(3, 7);   // kept counts at most the drafts
  m.spec_step(0, 0);   // no drafts: not a draft
  m.inter_token(0.02);
  const std::string t = m.text({1, 2, 0.5});
  const std::string l = "{model_name=\"odd \\\"name\\\"\",engine=\"0\"";
  CHECK(has_line(t, "# HELP vllm:num_requests_running Number of requests in model execution batches."));
  CHECK(has_line(t, "# TYPE vllm:num_requests_running gauge"));
  CHECK(has_line(t, "# TYPE vllm:prompt_tokens_total counter"));   // prometheus_client names a counter's head so
  CHECK(has_line(t, "# TYPE vllm:e2e_request_latency_seconds histogram"));
  CHECK_EQ(value(t, "vllm:num_requests_running" + l + "}"), 1.0);
  CHECK_EQ(value(t, "vllm:num_requests_waiting" + l + "}"), 2.0);
  CHECK_EQ(value(t, "vllm:kv_cache_usage_perc" + l + "}"), 0.5);
  CHECK_EQ(value(t, "vllm:prompt_tokens_total" + l + "}"), 100.0);
  CHECK_EQ(value(t, "vllm:generation_tokens_total" + l + "}"), 11.0);
  CHECK_EQ(value(t, "vllm:prefix_cache_queries_total" + l + "}"), 100.0);
  CHECK_EQ(value(t, "vllm:prefix_cache_hits_total" + l + "}"), 60.0);
  CHECK_EQ(value(t, "vllm:request_success_total" + l + ",finished_reason=\"length\"}"), 1.0);
  CHECK_EQ(value(t, "vllm:request_success_total" + l + ",finished_reason=\"abort\"}"), 1.0);
  CHECK_EQ(value(t, "vllm:request_success_total" + l + ",finished_reason=\"error\"}"), 1.0);
  CHECK_EQ(value(t, "vllm:request_success_total" + l + ",finished_reason=\"stop\"}"), 0.0);
  CHECK_EQ(value(t, "vllm:request_success_total" + l + ",finished_reason=\"repetition\"}"), 0.0);
  CHECK_EQ(value(t, "vllm:time_to_first_token_seconds_sum" + l + "}"), 1.0);
  CHECK_EQ(value(t, "vllm:e2e_request_latency_seconds_sum" + l + "}"), 3.0);
  CHECK_EQ(value(t, "vllm:request_queue_time_seconds_sum" + l + "}"), 0.5);
  CHECK_EQ(value(t, "vllm:request_prefill_time_seconds_sum" + l + "}"), 0.5);
  CHECK_EQ(value(t, "vllm:request_decode_time_seconds_sum" + l + "}"), 2.0);
  CHECK_EQ(value(t, "vllm:request_inference_time_seconds_sum" + l + "}"), 2.5);
  CHECK_EQ(value(t, "vllm:request_time_per_output_token_seconds_sum" + l + "}"), 0.2);   // 2 s over 10 ids
  CHECK_EQ(value(t, "vllm:request_prompt_tokens_bucket" + l + ",le=\"50.0\"}"), 0.0);
  CHECK_EQ(value(t, "vllm:request_prompt_tokens_bucket" + l + ",le=\"100.0\"}"), 1.0);
  CHECK_EQ(value(t, "vllm:request_params_max_tokens_count" + l + "}"), 1.0);
  CHECK_EQ(value(t, "vllm:request_max_num_generation_tokens_sum" + l + "}"), 11.0);
  CHECK_EQ(value(t, "vllm:inter_token_latency_seconds_count" + l + "}"), 1.0);
  CHECK_EQ(value(t, "vllm:spec_decode_num_drafts_total" + l + "}"), 2.0);
  CHECK_EQ(value(t, "vllm:spec_decode_num_draft_tokens_total" + l + "}"), 6.0);
  CHECK_EQ(value(t, "vllm:spec_decode_num_accepted_tokens_total" + l + "}"), 5.0);
  CHECK_EQ(value(t, "vllm:spec_decode_num_accepted_tokens_per_pos_total" + l + ",position=\"0\"}"), 2.0);
  CHECK_EQ(value(t, "vllm:spec_decode_num_accepted_tokens_per_pos_total" + l + ",position=\"2\"}"), 1.0);
  CHECK(std::isnan(value(t, "vllm:spec_decode_num_accepted_tokens_per_pos_total" + l + ",position=\"3\"}")));
  CHECK(t.find("b70:info" + l + ",mode=\"tp\",parallel=\"tp - every layer split over two cards\",version=\"") !=
        std::string::npos);
  // the whole exposition, byte for byte: every name, HELP / TYPE line and sample in its order (the version masked)
  static constexpr char kGolden[] = {
#embed "metrics_text.golden"
      , 0};
  std::string whole = m.text({1, 2, 0.5}, 3);
  const size_t v = whole.rfind("version=\"") + 9;
  whole.replace(v, whole.find('"', v) - v, "@VERSION@");
  CHECK_EQ(whole, std::string(kGolden));
  std::printf("format: HELP / TYPE, cumulative buckets with +Inf, _count and _sum, escaping, vLLM's buckets\n");
}

struct Http {
  int port;
  std::string get(const std::string& path, int* status = nullptr) {
    httplib::Client c("127.0.0.1", port);
    const auto r = c.Get(path);
    CHECK(r);
    if (status) *status = r->status;
    return r->body;
  }
  json chat(const std::string& text, uint32_t max_tokens, const json& extra = json::object()) {
    json b = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", text}}})},
              {"max_tokens", max_tokens}, {"chat_template_kwargs", {{"enable_thinking", false}}}};
    b.update(extra);
    httplib::Client c("127.0.0.1", port);
    const auto r = c.Post("/v1/chat/completions", b.dump(), "application/json");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    return json::parse(r->body);
  }
  // A streamed request whose client hangs up after `frames` chunks.
  void hang_up(const std::string& text, uint32_t max_tokens, int frames, const std::function<void()>& meanwhile) {
    json b = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", text}}})},
              {"max_tokens", max_tokens}, {"stream", true}, {"chat_template_kwargs", {{"enable_thinking", false}}}};
    httplib::Client c("127.0.0.1", port);
    int n = 0;
    (void)c.Post("/v1/chat/completions", httplib::Headers(), b.dump(), "application/json",
                 [&](const char*, size_t) {
                   if (++n == frames) meanwhile();
                   return n < frames;
                 },
                 nullptr);
  }
  // The metrics once `sample` reached `want` (the server records a cancelled request when it notices).
  std::string once(const std::string& sample, double want) {
    for (int i = 0; i < 500; ++i) {
      const std::string t = get("/metrics");
      if (value(t, sample) == want) return t;
      std::this_thread::sleep_for(std::chrono::milliseconds(10));
    }
    std::fprintf(stderr, "metrics: %s never reached %g\n", sample.c_str(), want);
    std::exit(1);
  }
};

const std::string kL = "{model_name=\"mock-model\",engine=\"0\"";
std::string reason(const char* r) { return "vllm:request_success_total" + kL + ",finished_reason=\"" + r + "\"}"; }
std::string s(const char* name) { return std::string(name) + kL + "}"; }

server::Options options(bool metrics) {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.metrics = metrics;
  return o;
}

// The one-request server with MTP bursts: a request ended by EOS, then one by max_tokens; the speculative counters.
void test_serial_spec() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.mtp = 3;
  engine.bursts = {2};   // every K = 3 iteration keeps one draft
  server::Options o = options(true);
  o.parallel_desc = "1 card";
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  engine.script = tok.encode("a b c d e f");
  const json done = h.chat("hello there", 100);
  CHECK_EQ(done["choices"][0]["finish_reason"].get<std::string>(), std::string("stop"));
  engine.reset();
  engine.script = tok.encode("a b c d e f");
  const json cut = h.chat("hello there", 3);
  CHECK_EQ(cut["choices"][0]["finish_reason"].get<std::string>(), std::string("length"));
  const std::string t = h.get("/metrics");
  CHECK_EQ(value(t, reason("stop")), 1.0);
  CHECK_EQ(value(t, reason("length")), 1.0);
  const double prompt = done["usage"]["prompt_tokens"].get<double>() + cut["usage"]["prompt_tokens"].get<double>();
  CHECK_EQ(value(t, s("vllm:prompt_tokens_total")), prompt);
  CHECK_EQ(value(t, s("vllm:generation_tokens_total")), 6.0 + 3.0);
  CHECK_EQ(value(t, s("vllm:prefix_cache_queries_total")), 0.0);   // the cache is off
  CHECK_EQ(value(t, s("vllm:e2e_request_latency_seconds_count")), 2.0);
  CHECK_EQ(value(t, s("vllm:time_to_first_token_seconds_count")), 2.0);
  CHECK_EQ(value(t, s("vllm:request_generation_tokens_sum")), 9.0);
  CHECK_EQ(value(t, s("vllm:request_params_max_tokens_sum")), 103.0);
  const double drafts = value(t, s("vllm:spec_decode_num_drafts_total"));
  CHECK(drafts > 0);
  CHECK_EQ(value(t, s("vllm:spec_decode_num_draft_tokens_total")), 3 * drafts);
  CHECK_EQ(value(t, s("vllm:spec_decode_num_accepted_tokens_total")), drafts);
  CHECK_EQ(value(t, "vllm:spec_decode_num_accepted_tokens_per_pos_total" + kL + ",position=\"0\"}"), drafts);
  CHECK_EQ(value(t, "vllm:spec_decode_num_accepted_tokens_per_pos_total" + kL + ",position=\"2\"}"), 0.0);
  // a step returns two ids: one latency a step after the first id's
  CHECK(value(t, s("vllm:inter_token_latency_seconds_count")) > 0);
  CHECK_EQ(value(t, s("vllm:num_requests_running")), 0.0);
  CHECK_EQ(value(t, s("vllm:kv_cache_usage_perc")), 0.0);
  CHECK(t.find("b70:info" + kL + ",mode=\"1 card\",parallel=\"1 card\",version=\"") != std::string::npos);
  srv.stop();
  std::printf("serial, MTP: stop and length, %g drafts of 3 ids, one kept each\n", drafts);
}

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// StateMockEngine, slow enough to hang up on.
struct SlowState : StateMockEngine {
  std::atomic<int> step_us{0};
  uint32_t step(const server::Sampling& s) override {
    if (step_us != 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us.load()));
    return StateMockEngine::step(s);
  }
};

// The one-request server with the prefix cache: a second turn is a hit; a client that hangs up mid-decode is an abort,
// and while it runs the request is running and holds KV.
void test_serial_prefix_and_cancel() {
  MockTok tok;
  MockTemplate tmpl;
  SlowState engine;
  for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
  MallocAlloc alloc;
  server::Options o = options(true);
  o.prefix_cache_bytes = size_t(1) << 20;
  o.prefix_alloc = &alloc;
  EngineSlots srv_slots(engine, /*hooked=*/true);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  const json first = h.chat("one two three four five six seven eight nine", 4);
  const json again = h.chat("one two three four five six seven eight nine", 4);
  const double cached = again["usage"]["prompt_tokens_details"]["cached_tokens"].get<double>();
  CHECK(cached > 0);
  std::string t = h.get("/metrics");
  CHECK_EQ(value(t, reason("length")), 2.0);
  CHECK_EQ(value(t, s("vllm:prefix_cache_queries_total")),
           first["usage"]["prompt_tokens"].get<double>() + again["usage"]["prompt_tokens"].get<double>());
  CHECK_EQ(value(t, s("vllm:prefix_cache_hits_total")), cached);

  engine.step_us = 3000;
  double running = 0, kv = 0;
  h.hang_up("write forever", 900, 4, [&] {
    const std::string during = h.get("/metrics");
    running = value(during, s("vllm:num_requests_running"));
    kv = value(during, s("vllm:kv_cache_usage_perc"));
  });
  CHECK_EQ(running, 1.0);
  CHECK(kv > 0 && kv < 0.1);   // a few positions of 1024
  t = h.once(reason("abort"), 1.0);
  CHECK_EQ(value(t, s("vllm:kv_cache_usage_perc")), 0.0);
  CHECK_EQ(value(t, s("vllm:e2e_request_latency_seconds_count")), 3.0);
  CHECK(value(t, s("vllm:generation_tokens_total")) < 8 + 100);   // it stopped long before its 900

  // a request behind another: its queue time is its wait for the slot, not its arrival to its place in the queue
  const double waited = value(t, s("vllm:request_queue_time_seconds_sum"));
  std::thread ahead([&] { (void)h.chat("goes first", 60); });
  while (value(h.get("/metrics"), s("vllm:num_requests_running")) == 0) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  (void)h.chat("waits its turn", 4);
  ahead.join();
  CHECK(value(h.get("/metrics"), s("vllm:request_queue_time_seconds_sum")) - waited > 0.05);   // 60 steps of 3 ms
  srv.stop();
  std::printf("serial, prefix cache: %g of the second turn's ids hit; a hang-up is an abort (kv %.4f while it ran)\n",
              cached, kv);
}

// Under the scheduler: two slots on one KV page pool, DFlash-like drafts (MockBatchEngine's spec mode); two
// requests at once, then one whose client hangs up.
void test_scheduler() {
  MockTok tok;
  for (int i = 0; i < 24; ++i) (void)tok.id_of("w" + std::to_string(i));   // the batch engine's words, 1000..1023
  MockTemplate tmpl;
  StateMockEngine unused;   // only its properties are read
  MockBatchEngine batch(2);
  batch.spec = 7;
  batch.pool = 128;   // pages of 4 positions
  server::Options o = options(true);
  o.parallel_desc = "1 card, 2 requests on one KV page pool";
  server::Server srv({tok, tmpl, unused}, o, &batch);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  json a, b;
  std::thread ta([&] { a = h.chat("first request here", 40); });
  std::thread tb([&] { b = h.chat("second one", 40); });
  ta.join();
  tb.join();
  std::string t = h.get("/metrics");
  CHECK_EQ(value(t, reason("length")) + value(t, reason("stop")), 2.0);
  CHECK_EQ(value(t, s("vllm:generation_tokens_total")),
           a["usage"]["completion_tokens"].get<double>() + b["usage"]["completion_tokens"].get<double>());
  CHECK_EQ(value(t, s("vllm:request_queue_time_seconds_count")), 2.0);
  const double drafts = value(t, s("vllm:spec_decode_num_drafts_total"));
  CHECK(drafts > 0);
  CHECK(value(t, s("vllm:spec_decode_num_accepted_tokens_total")) <=
        value(t, s("vllm:spec_decode_num_draft_tokens_total")));
  CHECK(value(t, s("vllm:inter_token_latency_seconds_count")) > 0);
  CHECK_EQ(value(t, s("vllm:kv_cache_usage_perc")), 0.0);
  CHECK(t.find("mode=\"1 card\"") != std::string::npos);

  batch.step_us = 2000;
  double running = 0, kv = 0;
  h.hang_up("write forever", 900, 4, [&] {
    const std::string during = h.get("/metrics");
    running = value(during, s("vllm:num_requests_running"));
    kv = value(during, s("vllm:kv_cache_usage_perc"));
  });
  CHECK_EQ(running, 1.0);
  CHECK(kv > 0 && kv <= 1);
  t = h.once(reason("abort"), 1.0);
  CHECK_EQ(value(t, s("vllm:num_requests_running")), 0.0);
  CHECK_EQ(value(t, s("vllm:kv_cache_usage_perc")), 0.0);
  srv.stop();
  std::printf("scheduler: 2 requests at once, %g drafts; a hang-up is an abort (kv %.3f of the pool while it ran)\n",
              drafts, kv);
}

void test_off() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, options(false), &srv_slots);
  CHECK(srv.start());
  Http h{srv.bound_port()};
  int status = 0;
  (void)h.get("/metrics", &status);
  CHECK_EQ(status, 404);
  srv.stop();
  std::printf("without --metrics: no /metrics route\n");
}

}  // namespace

int main() {
  test_format();
  test_serial_spec();
  test_serial_prefix_and_cancel();
  test_scheduler();
  test_off();
  std::printf("metrics_test: OK\n");
  return 0;
}
