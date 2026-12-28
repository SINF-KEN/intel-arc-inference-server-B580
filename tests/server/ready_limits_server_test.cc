// What a Kubernetes deployment reads from b70-serve, over HTTP on mock engines, on the one-request server (one engine) and
// on the scheduler path (server::Scheduler over a cli::ReplicaEngine of two mock cards):
//   - GET /ready: 503 {"status":"loading"} from the LoadingListener, 200 once the Server has the port, 503
//     {"status":"full"} while the queue would refuse the next request (GET /health stays 200 then);
//   - --max-queued-requests: the request above the limit gets 429 with Retry-After, an OpenAI error on the OpenAI
//     routes and a rate_limit_error on /v1/messages;
//   - --request-timeout: a request cut by it ends with its partial output and finish_reason "timeout" (the Messages
//     API's stop_reason max_tokens), streamed and not, and one whose time runs out in the one-request server's queue leaves it with
//     no output while the request ahead still runs (the next request still gets its turn);
//   - a request whose client hangs up while it waits in the queue (streamed and not, on both APIs, with and without
//     --request-timeout): the next request still gets its turn.
// Host only.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <string>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/replica_engine.h"
#include "server/anthropic.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;

// A mock card whose steps can be slow (to hold its slot) - StateMockEngine otherwise.
struct Card : StateMockEngine {
  std::atomic<int> step_us{0};
  uint32_t step(const server::Sampling& s) override {
    if (step_us != 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us.load()));
    return StateMockEngine::step(s);
  }
};

// One server over a mock: the one-request one (MockEngine) or, `replica`, the scheduler over two Cards (two slots).
struct Fixture {
  Fixture(bool replica, size_t queue, bool limited, double timeout_s) {
    for (Card* c : {&c0, &c1})
      for (int i = 0; i < 24; ++i) c->words.push_back(tok.id_of("w" + std::to_string(i)));
    for (int i = 0; i < 400; ++i) engine.script.push_back(tok.id_of("w" + std::to_string(i % 24)));
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.queue_depth = queue;
    options.queue_full_429 = limited;
    options.request_timeout_s = timeout_s;
    if (replica) {
      batch = std::make_unique<cli::ReplicaEngine>(std::vector<cli::ReplicaEngine::Card>{{&c0, 8}, {&c1, 8}}, false,
                                                   true);
      server = std::make_unique<server::Server>(server::Deps{tok, tmpl, c0}, options, batch.get());
    } else {
      server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, options, &slots);
    }
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }
  httplib::Client client() {
    httplib::Client c("127.0.0.1", server->bound_port());
    c.set_read_timeout(30, 0);
    return c;
  }
  void slow(int step_ms) {
    engine.step_ms = step_ms;
    c0.step_us = c1.step_us = step_ms * 1000;
  }
  // GET /v1/status until it shows `running` and `waiting` (requests sent from other threads have arrived)
  void wait_status(int running, int waiting) {
    auto c = client();
    for (int i = 0; i < 1000; ++i) {
      const auto r = c.Get("/v1/status");
      CHECK(r);
      const json j = json::parse(r->body);
      if (j.at("running") == running && j.at("waiting") == waiting) return;
      std::this_thread::sleep_for(std::chrono::milliseconds(5));
    }
    CHECK(false);
  }

  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  Card c0, c1;
  server::Options options;
  std::unique_ptr<cli::ReplicaEngine> batch;
  std::unique_ptr<server::Server> server;
};

const json kMessages = json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}});

json chat(uint32_t max_tokens, bool stream = false) {
  return {{"model", "mock-model"}, {"messages", kMessages}, {"max_tokens", max_tokens}, {"stream", stream}};
}

std::string post_stream(httplib::Client& client, const std::string& path, const json& body) {
  std::string out;
  const auto response = client.Post(path, httplib::Headers(), body.dump(), "application/json",
                                    [&out](const char* data, size_t size) {
                                      out.append(data, size);
                                      return true;
                                    },
                                    nullptr);
  CHECK(response);
  CHECK_EQ(response->status, 200);
  return out;
}

std::vector<std::string> frames(const std::string& body) {
  std::vector<std::string> out;
  for (size_t at = 0; at < body.size();) {
    const size_t end = body.find("\n\n", at);
    CHECK(end != std::string::npos);
    out.push_back(body.substr(at, end - at));
    at = end + 2;
  }
  return out;
}

// A streamed chat reply: its content and the finish reason of its last choice frame.
struct Streamed {
  std::string content, finish;
};
Streamed openai_stream(const std::string& body) {
  Streamed s;
  const std::vector<std::string> f = frames(body);
  CHECK(!f.empty());
  CHECK_EQ(f.back(), std::string("data: [DONE]"));
  for (const std::string& frame : f) {
    if (frame == "data: [DONE]") continue;
    const json j = json::parse(frame.substr(6));
    if (j.at("choices").empty()) continue;
    const json& c = j.at("choices").at(0);
    if (c.contains("delta") && c.at("delta").contains("content") && c.at("delta").at("content").is_string())
      s.content += c.at("delta").at("content").get<std::string>();
    if (c.contains("finish_reason") && c.at("finish_reason").is_string()) s.finish = c.at("finish_reason");
  }
  return s;
}
// A streamed Messages API reply: its text and the message_delta's stop_reason; the last event is message_stop.
Streamed messages_stream(const std::string& body) {
  Streamed s;
  const std::vector<std::string> f = frames(body);
  CHECK(!f.empty());
  CHECK_EQ(f.back().substr(0, 19), std::string("event: message_stop"));
  for (const std::string& frame : f) {
    const json j = json::parse(frame.substr(frame.find("\ndata: ") + 7));
    if (j.at("type") == "content_block_delta" && j.at("delta").at("type") == "text_delta")
      s.content += j.at("delta").at("text").get<std::string>();
    if (j.at("type") == "message_delta") s.finish = j.at("delta").at("stop_reason");
  }
  return s;
}

std::string content_of(const json& reply) {
  const json& c = reply.at("choices").at(0).at("message").at("content");
  return c.is_null() ? "" : c.get<std::string>();
}

// The limit is reached: /ready is 503 full and /health 200, a chat request 429 in OpenAI's shape and a Messages API
// request 429 rate_limit_error, both with Retry-After.
void check_full(Fixture& f) {
  auto c = f.client();
  auto ready = c.Get("/ready");
  CHECK(ready);
  CHECK_EQ(ready->status, 503);
  CHECK_EQ(json::parse(ready->body).at("status"), json("full"));
  auto health = c.Get("/health");
  CHECK(health);
  CHECK_EQ(health->status, 200);
  auto r = c.Post("/v1/chat/completions", chat(8).dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 429);
  CHECK_EQ(r->get_header_value("Retry-After"), std::string("1"));
  json body = json::parse(r->body);
  CHECK_EQ(body.at("error").at("type"), json("rate_limit_exceeded"));
  CHECK(body.at("error").at("message").get<std::string>().find("queued") != std::string::npos);
  r = c.Post("/v1/messages", json{{"model", "m"}, {"max_tokens", 8}, {"messages", kMessages}}.dump(),
             "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 429);
  CHECK_EQ(r->get_header_value("Retry-After"), std::string("1"));
  body = json::parse(r->body);
  CHECK_EQ(body.at("type"), json("error"));
  CHECK_EQ(body.at("error").at("type"), json("rate_limit_error"));
}

// /ready through the load and the queue's states, and the 429 at the limit - `replica`: two running, one waiting.
void case_ready_and_limit(bool replica) {
  Fixture f(replica, 1, true, 0);
  if (!replica) {   // the LoadingListener on a port of its own, before the Server
    server::Options o = f.options;
    {
      Fixture other(false, 1, true, 0);
      o.port = other.server->bound_port();
    }
    server::LoadingListener loading(o);
    CHECK(loading.start());
    httplib::Client c("127.0.0.1", o.port);
    for (const char* route : {"/ready", "/health"}) {
      const auto r = c.Get(route);
      CHECK(r);
      CHECK_EQ(r->status, 503);
      CHECK_EQ(json::parse(r->body).at("status"), json("loading"));
    }
    loading.stop();
  }
  auto c = f.client();
  auto ready = c.Get("/ready");
  CHECK(ready);
  CHECK_EQ(ready->status, 200);
  CHECK_EQ(json::parse(ready->body).at("status"), json("ready"));

  f.slow(20);   // 60 ids: over a second a request
  const int running = replica ? 2 : 1;
  std::vector<std::thread> held;
  std::atomic<int> ok{0};
  for (int i = 0; i < running + 1; ++i) {
    held.emplace_back([&f, &ok] {
      auto client = f.client();
      const auto r = client.Post("/v1/chat/completions", chat(60).dump(), "application/json");
      CHECK(r);
      if (r->status == 200) ++ok;
    });
    f.wait_status(std::min(i + 1, running), i + 1 > running ? 1 : 0);
  }
  check_full(f);
  for (std::thread& t : held) t.join();
  CHECK_EQ(ok.load(), running + 1);
  ready = c.Get("/ready");
  CHECK(ready);
  CHECK_EQ(ready->status, 200);
}

// A request cut by --request-timeout: its partial output and finish_reason "timeout" on chat and completions, streamed
// and not; the Messages API's stop_reason max_tokens, streamed and not.
void case_timeout(bool replica) {
  Fixture f(replica, 4, false, 0.3);
  f.slow(20);   // 150 ids would take 3 s
  auto c = f.client();
  auto r = c.Post("/v1/chat/completions", chat(150).dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  json body = json::parse(r->body);
  CHECK_EQ(body.at("choices").at(0).at("finish_reason"), json("timeout"));
  CHECK(!content_of(body).empty());
  const uint32_t generated = body.at("usage").at("completion_tokens");
  CHECK(generated > 0 && generated < 150);

  const Streamed s = openai_stream(post_stream(c, "/v1/chat/completions", chat(150, true)));
  CHECK_EQ(s.finish, std::string("timeout"));
  CHECK(!s.content.empty());

  r = c.Post("/v1/completions", json{{"model", "mock-model"}, {"prompt", "the cat"}, {"max_tokens", 150}}.dump(),
             "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  body = json::parse(r->body);
  CHECK_EQ(body.at("choices").at(0).at("finish_reason"), json("timeout"));
  CHECK(!body.at("choices").at(0).at("text").get<std::string>().empty());

  const json message = {{"model", "m"}, {"max_tokens", 150}, {"messages", kMessages}};
  r = c.Post("/v1/messages", message.dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  body = json::parse(r->body);
  CHECK_EQ(body.at("stop_reason"), json("max_tokens"));
  CHECK(!body.at("content").empty());
  CHECK(!body.at("content").at(0).at("text").get<std::string>().empty());
  CHECK(body.at("usage").at("output_tokens").get<uint32_t>() < 150);

  json streamed = message;
  streamed["stream"] = true;
  const Streamed m = messages_stream(post_stream(c, "/v1/messages", streamed));
  CHECK_EQ(m.finish, std::string("max_tokens"));
  CHECK(!m.content.empty());
}

// The one-request server's queue: a request whose time runs out while it waits leaves the queue at once with no output (streamed and
// not), while the request ahead of it still runs; the request after them gets its turn.
void case_timeout_in_queue() {
  Fixture f(false, 4, false, 0.3);
  f.slow(500);   // the first request holds the engine for a step past every deadline
  std::atomic<bool> first_done{false}, late_before_first{false};
  std::thread first([&] {
    auto client = f.client();
    const auto r = client.Post("/v1/chat/completions", chat(8).dump(), "application/json");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    first_done = true;
  });
  f.wait_status(1, 0);
  std::thread late_stream([&] {
    auto client = f.client();
    const Streamed s = openai_stream(post_stream(client, "/v1/chat/completions", chat(8, true)));
    CHECK_EQ(s.finish, std::string("timeout"));
    CHECK(s.content.empty());
  });
  auto c = f.client();
  const auto r = c.Post("/v1/chat/completions", chat(8).dump(), "application/json");
  late_before_first = !first_done;
  CHECK(r);
  CHECK_EQ(r->status, 200);
  const json body = json::parse(r->body);
  CHECK_EQ(body.at("choices").at(0).at("finish_reason"), json("timeout"));
  CHECK(content_of(body).empty());
  late_stream.join();
  first.join();
  CHECK(late_before_first.load());
  f.slow(0);
  const auto next = c.Post("/v1/chat/completions", chat(4).dump(), "application/json");
  CHECK(next);
  CHECK_EQ(next->status, 200);
  CHECK_EQ(json::parse(next->body).at("choices").at(0).at("finish_reason"), json("length"));
}

// A request whose client hangs up while it waits behind others: its turn passes on, and a request after it is answered
// within the client's read timeout.
void case_gone_in_queue(bool replica, bool stream, bool messages, double timeout_s) {
  Fixture f(replica, 4, false, timeout_s);
  f.slow(20);
  const int at_once = replica ? 2 : 1;
  std::vector<std::thread> ahead;
  for (int i = 0; i < at_once; ++i)
    ahead.emplace_back([&] {
      auto client = f.client();
      const auto r = client.Post("/v1/chat/completions", chat(25).dump(), "application/json");
      CHECK(r);
      CHECK_EQ(r->status, 200);
    });
  f.wait_status(at_once, 0);
  auto leaving = f.client();
  std::thread gone([&] {
    const auto r = leaving.Post(messages ? "/v1/messages" : "/v1/chat/completions", chat(8, stream).dump(),
                                "application/json");
    CHECK(!r);
  });
  f.wait_status(at_once, 1);
  leaving.stop();
  gone.join();
  for (std::thread& t : ahead) t.join();
  f.slow(0);
  auto c = f.client();
  c.set_read_timeout(10, 0);
  const auto next = c.Post("/v1/chat/completions", chat(4).dump(), "application/json");
  CHECK(next);
  CHECK_EQ(next->status, 200);
  CHECK_EQ(json::parse(next->body).at("choices").at(0).at("finish_reason"), json("length"));
  f.wait_status(0, 0);
}

void case_messages_mapping() {
  CHECK_EQ(server::stop_reason("timeout", "").reason, std::string("max_tokens"));
  CHECK_EQ(server::messages_status(429), 429);
  CHECK_EQ(json::parse(server::messages_error_body(429, "x")).at("error").at("type"), json("rate_limit_error"));
}

}  // namespace

int main() {
  case_messages_mapping();
  case_ready_and_limit(false);
  case_ready_and_limit(true);
  case_timeout(false);
  case_timeout(true);
  case_timeout_in_queue();
  for (bool replica : {false, true})
    for (bool stream : {true, false})
      for (bool messages : {false, true})
        for (double timeout_s : {0.0, 30.0}) case_gone_in_queue(replica, stream, messages, timeout_s);
  std::printf("ready_limits_server_test OK: 22 cases\n");
  return 0;
}
