// Host only: b70-serve --metrics --otlp-traces-endpoint (server/trace.h). A collector stub (an httplib server in this
// test) receives the OTLP/HTTP JSON: a request's span keeps the traceparent header's trace and parent, a request
// without one starts a trace of its own, and the queue / prompt / decode spans carry their attributes - on the serial
// server (tests/server/mock.h MockEngine with MTP bursts, StateMockEngine with the prefix cache) and under the scheduler
// (MockBatchEngine, DFlash-like drafts). Without the endpoint no exporter thread starts; without --metrics the endpoint
// is refused and nothing is sent; a stub that stalls fills the queue and the drops are counted in /metrics.
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"
#include "server/trace.h"

namespace {

using json = nlohmann::json;

// The collector: every span it received; with `stall` set, a POST waits in its handler until release().
struct Collector {
  httplib::Server svr;
  std::thread thread;
  int port = 0;
  std::mutex mu;
  std::condition_variable cv;
  std::vector<json> spans;   // mu
  int posts = 0;             // mu: POSTs that reached the handler
  bool stall = false;        // mu

  Collector() {
    svr.Post("/v1/traces", [this](const httplib::Request& request, httplib::Response& response) {
      CHECK_EQ(request.get_header_value("Content-Type"), std::string("application/json"));
      const json body = json::parse(request.body);
      std::unique_lock<std::mutex> lock(mu);
      ++posts;
      cv.notify_all();
      cv.wait(lock, [this] { return !stall; });
      for (const json& rs : body.at("resourceSpans")) {
        CHECK_EQ(rs.at("resource").at("attributes").at(0).at("value").at("stringValue").get<std::string>(),
                 std::string("b70-serve"));
        for (const json& ss : rs.at("scopeSpans"))
          for (const json& s : ss.at("spans")) spans.push_back(s);
      }
      cv.notify_all();
      response.set_content("{}", "application/json");
    });
    port = svr.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    thread = std::thread([this] { svr.listen_after_bind(); });
  }
  ~Collector() {
    release();
    svr.stop();
    thread.join();
  }
  std::string url() const { return "http://127.0.0.1:" + std::to_string(port); }   // the path defaults
  void release() {
    std::lock_guard<std::mutex> lock(mu);
    stall = false;
    cv.notify_all();
  }
  // The spans once there are `n` (the exporter sends after the request's response).
  std::vector<json> wait_spans(size_t n) {
    std::unique_lock<std::mutex> lock(mu);
    if (!cv.wait_for(lock, std::chrono::seconds(10), [&] { return spans.size() >= n; })) {
      std::fprintf(stderr, "collector: %zu spans, waited for %zu\n", spans.size(), n);
      std::exit(1);
    }
    return spans;
  }
  void wait_posts(int n) {
    std::unique_lock<std::mutex> lock(mu);
    CHECK(cv.wait_for(lock, std::chrono::seconds(10), [&] { return posts >= n; }));
  }
  size_t count() {
    std::lock_guard<std::mutex> lock(mu);
    return spans.size();
  }
};

// An attribute's value object (null when absent).
json attr(const json& span, const std::string& key) {
  for (const json& a : span.at("attributes"))
    if (a.at("key") == key) return a.at("value");
  return nullptr;
}
int64_t int_of(const json& span, const std::string& key) {
  const json v = attr(span, key);
  CHECK(v.is_object());
  return std::stoll(v.at("intValue").get<std::string>());
}
json named(const std::vector<json>& spans, const std::string& trace, const std::string& name) {
  for (const json& s : spans)
    if (s.at("traceId") == trace && s.at("name") == name) return s;
  std::fprintf(stderr, "no span %s in trace %s\n", name.c_str(), trace.c_str());
  std::exit(1);
}
uint64_t ns(const json& span, const char* key) { return std::stoull(span.at(key).get<std::string>()); }

json chat(int port, const std::string& text, uint32_t max_tokens, const std::string& traceparent = "") {
  const json b = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", text}}})},
                  {"max_tokens", max_tokens}, {"chat_template_kwargs", {{"enable_thinking", false}}}};
  httplib::Client c("127.0.0.1", port);
  httplib::Headers headers;
  if (!traceparent.empty()) headers.emplace("traceparent", traceparent);
  const auto r = c.Post("/v1/chat/completions", headers, b.dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  return json::parse(r->body);
}

std::string metrics_text(int port) {
  httplib::Client c("127.0.0.1", port);
  const auto r = c.Get("/metrics");
  CHECK(r);
  return r->body;
}

server::Options options(bool metrics, const std::string& endpoint) {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.metrics = metrics;
  o.otlp_traces_endpoint = endpoint;
  return o;
}

const std::string kTrace = "4bf92f3577b34da6a3ce929d0e0e4736", kParent = "00f067aa0ba902b7";
const std::string kHeader = "00-" + kTrace + "-" + kParent + "-01";

void test_parse() {
  const auto p = server::parse_traceparent(kHeader);
  CHECK(p);
  CHECK_EQ(p->trace_id, kTrace);
  CHECK_EQ(p->span_id, kParent);
  CHECK(server::parse_traceparent("01-" + kTrace + "-" + kParent + "-01-later"));   // a later version's extra field
  CHECK(!server::parse_traceparent(""));
  CHECK(!server::parse_traceparent("ff-" + kTrace + "-" + kParent + "-01"));
  CHECK(!server::parse_traceparent("00-" + kTrace + "-" + kParent + "-01-x"));   // version 00 is exactly 55
  CHECK(!server::parse_traceparent("00-" + std::string(32, '0') + "-" + kParent + "-01"));
  CHECK(!server::parse_traceparent("00-" + kTrace + "-" + std::string(16, '0') + "-01"));
  CHECK(!server::parse_traceparent("00-4BF92F3577B34DA6A3CE929D0E0E4736-" + kParent + "-01"));   // lowercase only
  const std::string id = server::random_hex(16);
  CHECK_EQ(id.size(), size_t(32));
  CHECK(id != server::random_hex(16));
  CHECK_EQ(server::random_hex(8).size(), size_t(16));
  CHECK(server::otlp_refusal(true, "").empty());
  CHECK(server::otlp_refusal(true, "http://collector:4318/v1/traces").empty());
  CHECK(!server::otlp_refusal(true, "collector:4317").empty());   // a gRPC address is no URL
  CHECK(!server::otlp_refusal(true, "http://").empty());
  std::printf("traceparent: version 00 and later, ff / zeros / uppercase refused; ids random\n");
}

// Without --metrics the endpoint is refused and nothing goes out; with --metrics alone no exporter starts.
void test_off() {
  Collector stub;
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  bool refused = false;
  try {
    EngineSlots srv_slots(engine);
    server::Server srv({tok, tmpl, engine}, options(false, stub.url()), &srv_slots);
  } catch (const std::invalid_argument& e) {
    refused = std::string(e.what()).find("only with --metrics") != std::string::npos;
  }
  CHECK(refused);
  CHECK_EQ(server::Tracer::threads(), 0);
  {
    EngineSlots srv_slots(engine);
    server::Server srv({tok, tmpl, engine}, options(true, ""), &srv_slots);
    CHECK(srv.start());
    CHECK_EQ(server::Tracer::threads(), 0);
    engine.script = tok.encode("a b c");
    (void)chat(srv.bound_port(), "hello there", 10, kHeader);
    CHECK(metrics_text(srv.bound_port()).find("b70:trace_spans_dropped_total") == std::string::npos);
    srv.stop();
  }
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  CHECK_EQ(stub.count(), size_t(0));
  std::printf("off: the endpoint refused without --metrics, no exporter thread with --metrics alone, nothing sent\n");
}

// The one-request server with MTP bursts: the header's trace and parent, then a request that starts its own trace.
void test_serial() {
  Collector stub;
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.mtp = 3;
  engine.bursts = {2};   // every K = 3 iteration keeps one draft
  server::Options o = options(true, stub.url());
  o.parallel_desc = "1 card";
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  CHECK_EQ(server::Tracer::threads(), 1);
  engine.script = tok.encode("a b c d e f");
  const json done = chat(srv.bound_port(), "hello there", 100, kHeader);
  std::vector<json> spans = stub.wait_spans(4);
  const json req = named(spans, kTrace, "chat mock-model");
  CHECK_EQ(req.at("parentSpanId").get<std::string>(), kParent);
  CHECK_EQ(req.at("kind").get<int>(), 2);
  CHECK_EQ(attr(req, "gen_ai.operation.name").at("stringValue").get<std::string>(), std::string("chat"));
  CHECK_EQ(attr(req, "gen_ai.request.model").at("stringValue").get<std::string>(), std::string("mock-model"));
  CHECK_EQ(int_of(req, "gen_ai.usage.input_tokens"), done["usage"]["prompt_tokens"].get<int64_t>());
  CHECK_EQ(int_of(req, "gen_ai.usage.output_tokens"), int64_t(6));
  CHECK_EQ(int_of(req, "gen_ai.request.max_tokens"), int64_t(100));
  CHECK_EQ(attr(req, "gen_ai.response.finish_reasons").at("arrayValue").at("values").at(0).at("stringValue")
               .get<std::string>(), std::string("stop"));
  CHECK_EQ(attr(req, "b70.mode").at("stringValue").get<std::string>(), std::string("1 card"));
  CHECK_EQ(int_of(req, "b70.slot"), int64_t(0));
  const std::string root = req.at("spanId");
  const json queue = named(spans, kTrace, "queue");
  const json prompt = named(spans, kTrace, "prompt");
  const json decode = named(spans, kTrace, "decode");
  for (const json* s : {&queue, &prompt, &decode}) {
    CHECK_EQ(s->at("parentSpanId").get<std::string>(), root);
    CHECK_EQ(s->at("kind").get<int>(), 1);
    CHECK(ns(*s, "startTimeUnixNano") >= ns(req, "startTimeUnixNano"));
    CHECK(ns(*s, "endTimeUnixNano") <= ns(req, "endTimeUnixNano"));
  }
  CHECK_EQ(ns(queue, "endTimeUnixNano"), ns(prompt, "startTimeUnixNano"));
  CHECK_EQ(ns(prompt, "endTimeUnixNano"), ns(decode, "startTimeUnixNano"));
  CHECK_EQ(int_of(prompt, "b70.prompt.ids"), done["usage"]["prompt_tokens"].get<int64_t>());
  CHECK_EQ(int_of(prompt, "b70.prompt.computed_ids"), done["usage"]["prompt_tokens"].get<int64_t>());
  CHECK_EQ(attr(prompt, "b70.prefix_cache.hit").at("boolValue").get<bool>(), false);
  CHECK_EQ(int_of(decode, "b70.decode.ids"), int64_t(6));
  CHECK_EQ(attr(decode, "b70.finish_reason").at("stringValue").get<std::string>(), std::string("stop"));
  const int64_t rounds = int_of(decode, "b70.spec.rounds");
  CHECK(rounds > 0);
  CHECK_EQ(int_of(decode, "b70.spec.drafted_ids"), 3 * rounds);
  CHECK_EQ(int_of(decode, "b70.spec.accepted_ids"), rounds);

  engine.reset();
  engine.script = tok.encode("a b c d e f");
  (void)chat(srv.bound_port(), "hello there", 3);
  spans = stub.wait_spans(8);
  std::string other;
  for (const json& s : spans)
    if (s.at("name") == "chat mock-model" && s.at("traceId") != kTrace) other = s.at("traceId");
  CHECK_EQ(other.size(), size_t(32));
  const json fresh = named(spans, other, "chat mock-model");
  CHECK(!fresh.contains("parentSpanId"));
  CHECK_EQ(attr(named(spans, other, "decode"), "b70.finish_reason").at("stringValue").get<std::string>(),
           std::string("length"));
  CHECK(metrics_text(srv.bound_port()).find("b70:trace_spans_dropped_total{model_name=\"mock-model\",engine=\"0\"} 0.0") !=
        std::string::npos);
  srv.stop();
  std::printf("serial, MTP: the header's trace and parent kept, %lld rounds of 3 drafts; a new trace without it\n",
              static_cast<long long>(rounds));
}

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// The prefix cache: the second turn's prompt span is a hit with the ids it reused.
void test_prefix() {
  Collector stub;
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine engine;
  for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
  MallocAlloc alloc;
  server::Options o = options(true, stub.url());
  o.prefix_cache_bytes = size_t(1) << 20;
  o.prefix_alloc = &alloc;
  EngineSlots srv_slots(engine, /*hooked=*/true);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  (void)chat(srv.bound_port(), "one two three four five six seven eight nine", 4);
  const json again = chat(srv.bound_port(), "one two three four five six seven eight nine", 4,
                          "00-" + kTrace + "-" + kParent + "-00");
  const int64_t cached = again["usage"]["prompt_tokens_details"]["cached_tokens"].get<int64_t>();
  CHECK(cached > 0);
  const std::vector<json> spans = stub.wait_spans(8);
  const json prompt = named(spans, kTrace, "prompt");
  CHECK_EQ(attr(prompt, "b70.prefix_cache.on").at("boolValue").get<bool>(), true);
  CHECK_EQ(attr(prompt, "b70.prefix_cache.hit").at("boolValue").get<bool>(), true);
  CHECK_EQ(int_of(prompt, "b70.prefix_cache.reused_ids"), cached);
  CHECK_EQ(int_of(prompt, "b70.prompt.computed_ids"), again["usage"]["prompt_tokens"].get<int64_t>() - cached);
  CHECK(attr(named(spans, kTrace, "decode"), "b70.spec.rounds").is_null());   // no drafter
  srv.stop();
  std::printf("prefix cache: the second turn's prompt span a hit, %lld ids reused\n", static_cast<long long>(cached));
}

// Under the scheduler: the slot and the drafter's rounds.
void test_scheduler() {
  Collector stub;
  MockTok tok;
  for (int i = 0; i < 24; ++i) (void)tok.id_of("w" + std::to_string(i));   // the batch engine's words
  MockTemplate tmpl;
  StateMockEngine unused;
  MockBatchEngine batch(2);
  batch.spec = 7;
  batch.pool = 128;
  server::Options o = options(true, stub.url());
  o.parallel_desc = "replica - the model on both cards";
  server::Server srv({tok, tmpl, unused}, o, &batch);
  CHECK(srv.start());
  const json a = chat(srv.bound_port(), "first request here", 40, kHeader);
  const std::vector<json> spans = stub.wait_spans(4);
  const json req = named(spans, kTrace, "chat mock-model");
  CHECK_EQ(req.at("parentSpanId").get<std::string>(), kParent);
  CHECK_EQ(attr(req, "b70.mode").at("stringValue").get<std::string>(), std::string("replica"));
  CHECK(int_of(req, "b70.slot") >= 0 && int_of(req, "b70.slot") < 2);
  const json decode = named(spans, kTrace, "decode");
  CHECK_EQ(int_of(decode, "b70.decode.ids"), a["usage"]["completion_tokens"].get<int64_t>());
  CHECK(int_of(decode, "b70.spec.rounds") > 0);
  CHECK(int_of(decode, "b70.spec.accepted_ids") <= int_of(decode, "b70.spec.drafted_ids"));
  srv.stop();
  std::printf("scheduler: slot %lld, %lld drafter rounds\n", static_cast<long long>(int_of(req, "b70.slot")),
              static_cast<long long>(int_of(decode, "b70.spec.rounds")));
}

// Three requests at once on a server of `n`: each one's spans in its own trace, under its own parent, with its own counts.
void test_beside(uint32_t n) {
  Collector stub;
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine e[3];
  for (int i = 0; i < 24; ++i)
    for (StateMockEngine& x : e) x.words.push_back(tok.id_of("w" + std::to_string(i)));
  EngineSlots slots = n == 1 ? EngineSlots(e[0]) : EngineSlots({&e[0], &e[1], &e[2]});
  server::Server srv({tok, tmpl, e[0]}, options(true, stub.url()), &slots);
  CHECK(srv.start());
  const auto trace = [](int i) { return std::string(31, '0') + std::to_string(i + 1); };
  const auto parent = [](int i) { return std::string(15, 'a') + std::to_string(i + 1); };
  json done[3];
  std::vector<std::thread> clients;
  for (int i = 0; i < 3; ++i)
    clients.emplace_back([&, i] {
      done[i] = chat(srv.bound_port(), "request " + std::string(size_t(i + 1) * 2, 'x') + (i == 2 ? " and more" : ""),
                     uint32_t(200 + 50 * i), "00-" + trace(i) + "-" + parent(i) + "-01");
    });
  for (std::thread& t : clients) t.join();
  const std::vector<json> spans = stub.wait_spans(12);
  CHECK_EQ(spans.size(), size_t(12));
  for (int i = 0; i < 3; ++i) {
    const json req = named(spans, trace(i), "chat mock-model");
    CHECK_EQ(req.at("parentSpanId").get<std::string>(), parent(i));
    for (const char* name : {"queue", "prompt", "decode"})
      CHECK(named(spans, trace(i), name).at("parentSpanId") == req.at("spanId"));
    CHECK_EQ(int_of(named(spans, trace(i), "prompt"), "b70.prompt.ids"), done[i]["usage"]["prompt_tokens"].get<int64_t>());
    CHECK_EQ(int_of(named(spans, trace(i), "decode"), "b70.decode.ids"), int64_t(200 + 50 * i));
    CHECK(int_of(req, "b70.slot") >= 0 && int_of(req, "b70.slot") < int64_t(n));
  }
  srv.stop();
  std::printf("three requests at once on a server of %u: each its own trace\n", n);
}

// A collector that stalls: the queue (8 spans, two requests') fills and the next request's spans are dropped and
// counted; the request itself is answered as ever. Once it answers, what was queued arrives.
void test_drops() {
  Collector stub;
  stub.stall = true;
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  server::Options o = options(true, stub.url());
  o.otlp_queue_spans = 8;
  {
    EngineSlots srv_slots(engine);
    server::Server srv({tok, tmpl, engine}, o, &srv_slots);
    CHECK(srv.start());
    const auto one = [&] {
      engine.reset();
      engine.script = tok.encode("a b c");
      (void)chat(srv.bound_port(), "hello there", 10);
    };
    one();
    stub.wait_posts(1);   // the exporter holds the first request's spans, waiting on the stub
    one();
    one();                // the queue now holds 8
    one();                // dropped
    const std::string t = metrics_text(srv.bound_port());
    CHECK(t.find("# TYPE b70:trace_spans_dropped_total counter") != std::string::npos);
    CHECK(t.find("b70:trace_spans_dropped_total{model_name=\"mock-model\",engine=\"0\"} 4.0") != std::string::npos);
    stub.release();
    (void)stub.wait_spans(12);
    srv.stop();
  }
  CHECK_EQ(server::Tracer::threads(), 0);
  CHECK_EQ(stub.count(), size_t(12));
  std::printf("a stalled collector: 4 spans dropped and counted, the 12 queued arrive once it answers\n");
}

}  // namespace

int main() {
  test_parse();
  test_off();
  test_serial();
  test_beside(1);
  test_beside(3);
  test_prefix();
  test_scheduler();
  test_drops();
  std::printf("trace_test: OK\n");
  return 0;
}
