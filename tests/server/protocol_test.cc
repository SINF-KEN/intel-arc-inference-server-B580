#include <chrono>
#include <fstream>
#include <unistd.h>
#include <cstdlib>
#include <cstdio>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/engine_slots.h"
#include "server/server.h"
#include "server/mock.h"

namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct Fixture {
  explicit Fixture(size_t queue_depth = 4, const std::string& log_dir = "", uint32_t mtp = 0)
      : options(make_options(queue_depth, log_dir)), server({tok, tmpl, engine.with_mtp(mtp)}, options, &slots) {
    CHECK(server.start());
    CHECK(server.bound_port() > 0);
  }

  ~Fixture() { server.stop(); }

  static server::Options make_options(size_t queue_depth, const std::string& log_dir = "") {
    server::Options result;
    result.log_requests_dir = log_dir;
    result.host = "127.0.0.1";
    result.port = 0;
    result.served_model = "mock-model";
    result.queue_depth = queue_depth;
    result.eos_ids = {248046};
    return result;
  }

  httplib::Client client() { return httplib::Client("127.0.0.1", server.bound_port()); }

  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Options options;
  server::Server server;
};

json messages() {
  return json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}});
}

json chat_body() {
  return {{"model", "mock-model"}, {"messages", messages()}};
}

std::vector<uint32_t> ids(Fixture& fixture, const std::string& text) {
  return fixture.tok.encode(text);
}

std::vector<std::string> sse_frames(const std::string& body) {
  std::vector<std::string> frames;
  size_t begin = 0;
  while (begin < body.size()) {
    const size_t end = body.find("\n\n", begin);
    if (end == std::string::npos) break;
    frames.push_back(body.substr(begin, end - begin));
    begin = end + 2;
  }
  return frames;
}

json frame_json(const std::string& frame) {
  CHECK(frame.rfind("data: ", 0) == 0);
  return json::parse(frame.substr(6));
}

std::string streamed_text(const std::vector<std::string>& frames) {
  std::string text;
  for (const std::string& frame : frames) {
    if (frame == "data: [DONE]") continue;
    const json body = frame_json(frame);
    if (body.at("choices").empty()) continue;
    const json& choice = body.at("choices").at(0);
    if (choice.contains("delta") && choice.at("delta").contains("content")) {
      text += choice.at("delta").at("content").get<std::string>();
    } else if (choice.contains("text")) {
      text += choice.at("text").get<std::string>();
    }
  }
  return text;
}

struct StreamReply {
  int status = 0;
  std::string body;
  std::vector<std::string> chunks;
  std::vector<Clock::time_point> arrivals;
};

StreamReply stream(httplib::Client& client, const std::string& path, const json& body) {
  StreamReply reply;
  const auto response = client.Post(
      path, httplib::Headers(), body.dump(), "application/json",
      [&reply](const char* data, size_t size) {
        reply.chunks.emplace_back(data, size);
        reply.arrivals.push_back(Clock::now());
        reply.body.append(data, size);
        return true;
      },
      nullptr);
  CHECK(response);
  reply.status = response->status;
  return reply;
}

std::string response_text(const json& response) {
  const json& choice = response.at("choices").at(0);
  return choice.contains("message") ? choice.at("message").at("content").get<std::string>()
                                    : choice.at("text").get<std::string>();
}

void case_models() {
  Fixture fixture;
  auto client = fixture.client();
  const auto response = client.Get("/v1/models");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  const json body = json::parse(response->body);
  CHECK_EQ(body.at("data").at(0).at("id"), std::string("mock-model"));
}

// Issue 4: GET /health is 503 {"status":"loading"} from the LoadingListener b70-serve runs during the load (and every
// model route 503 there), 200 with the model once the Server has the port; GET /version the same from both.
void case_health_and_version() {
  server::Options options = Fixture::make_options(4);
  int port = 0;
  {
    // The listener takes a fixed port (b70-serve skips it at port 0): find a free one with a Server first.
    Fixture probe;
    port = probe.server.bound_port();
  }
  options.port = port;
  httplib::Client client("127.0.0.1", port);
  {
    server::LoadingListener loading(options);
    CHECK(loading.start());
    auto health = client.Get("/health");
    CHECK(health);
    CHECK_EQ(health->status, 503);
    CHECK_EQ(json::parse(health->body).at("status"), std::string("loading"));
    auto head = client.Head("/health");
    CHECK(head);
    CHECK_EQ(head->status, 503);
    auto version = client.Get("/version");
    CHECK(version);
    CHECK_EQ(version->status, 200);
    CHECK(!json::parse(version->body).at("version").get<std::string>().empty());
    for (const char* path : {"/v1/chat/completions", "/v1/completions", "/tokenize", "/detokenize"}) {
      auto r = client.Post(path, chat_body().dump(), "application/json");
      CHECK(r);
      CHECK_EQ(r->status, 503);
    }
    auto models = client.Get("/v1/models");
    CHECK(models);
    CHECK_EQ(models->status, 503);
    loading.stop();   // b70-serve's listen_until_stopped: the port goes to the Server
    MockTok tok;
    MockTemplate tmpl;
    MockEngine engine;
    EngineSlots ready_slots(engine);
    server::Server ready({tok, tmpl, engine}, options, &ready_slots);
    CHECK(ready.start());
    health = client.Get("/health");
    CHECK(health);
    CHECK_EQ(health->status, 200);
    const json body = json::parse(health->body);
    CHECK_EQ(body.at("status"), std::string("ok"));
    CHECK_EQ(body.at("model"), std::string("mock-model"));
    head = client.Head("/health");
    CHECK(head);
    CHECK_EQ(head->status, 200);
    version = client.Get("/version");
    CHECK(version);
    CHECK_EQ(version->status, 200);
    ready.stop();
  }
}

// vLLM's /tokenize and /detokenize: text -> ids -> text, and a chat body's ids are the prompt a chat request prefills.
void case_tokenize() {
  Fixture fixture;
  auto client = fixture.client();
  auto r = client.Post("/tokenize", json{{"model", "mock-model"}, {"prompt", "the cat sat"}}.dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  json body = json::parse(r->body);
  const std::vector<uint32_t> tokens = body.at("tokens");
  CHECK(tokens == ids(fixture, "the cat sat"));
  CHECK_EQ(body.at("count").get<size_t>(), tokens.size());
  CHECK_EQ(body.at("max_model_len").get<uint32_t>(), 1024U);
  r = client.Post("/detokenize", json{{"tokens", tokens}}.dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  CHECK_EQ(json::parse(r->body).at("prompt"), fixture.tok.decode(tokens));
  CHECK(ids(fixture, json::parse(r->body).at("prompt").get<std::string>()) == tokens);

  // Chat: the same ids as the chat request's own prompt_token_ids.
  r = client.Post("/tokenize", json{{"messages", messages()}, {"add_generation_prompt", true}}.dump(),
                  "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  body = json::parse(r->body);
  fixture.engine.script = ids(fixture, "Paris <|im_end|>");
  json chat = chat_body();
  chat["return_token_ids"] = true;
  const auto completion = client.Post("/v1/chat/completions", chat.dump(), "application/json");
  CHECK(completion);
  CHECK_EQ(completion->status, 200);
  CHECK(body.at("tokens") == json::parse(completion->body).at("prompt_token_ids"));
  CHECK_EQ(body.at("count").get<size_t>(), body.at("tokens").size());

  // The developer role is rendered as system, as in a chat request.
  const auto role_tokens = [&client](const std::string& role) {
    const auto reply = client.Post(
        "/tokenize", json{{"messages", json::array({{{"role", role}, {"content", "Be brief."}}})}}.dump(),
        "application/json");
    CHECK(reply);
    CHECK_EQ(reply->status, 200);
    return json::parse(reply->body).at("tokens");
  };
  CHECK(role_tokens("developer") == role_tokens("system"));

  // Refusals: no generation prompt, an id outside the vocabulary.
  r = client.Post("/tokenize", json{{"messages", messages()}, {"add_generation_prompt", false}}.dump(),
                  "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 400);
  r = client.Post("/detokenize", json{{"tokens", {1, -1}}}.dump(), "application/json");
  CHECK(r);
  CHECK_EQ(r->status, 400);
}

void case_non_stream_chat() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "Paris is the capital <|im_end|>");
  auto client = fixture.client();
  const auto response = client.Post("/v1/chat/completions", chat_body().dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  const json body = json::parse(response->body);
  CHECK_EQ(response_text(body), std::string("Paris is the capital "));
  CHECK_EQ(body.at("choices").at(0).at("finish_reason"), std::string("stop"));
  const std::string prompt = fixture.tmpl.render(messages(), nullptr, true);
  CHECK_EQ(body.at("usage").at("prompt_tokens"), fixture.tok.encode(prompt).size());
  CHECK_EQ(body.at("usage").at("completion_tokens"), 4);
  CHECK_EQ(fixture.engine.last_prompt, fixture.tok.encode(prompt));
}

void case_max_tokens() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "Paris is the capital <|im_end|>");
  json request = chat_body();
  request["max_tokens"] = 2;
  auto client = fixture.client();
  const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
  CHECK(response);
  const json body = json::parse(response->body);
  CHECK_EQ(response_text(body), std::string("Paris is "));
  CHECK_EQ(body.at("choices").at(0).at("finish_reason"), std::string("length"));
}

void case_stream_usage() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "Paris is the capital <|im_end|>");
  json request = chat_body();
  request["stream"] = true;
  request["stream_options"] = {{"include_usage", true}};
  auto client = fixture.client();
  const StreamReply reply = stream(client, "/v1/chat/completions", request);
  CHECK_EQ(reply.status, 200);
  const std::vector<std::string> frames = sse_frames(reply.body);
  CHECK_EQ(frames.size(), 8U);
  CHECK_EQ(frame_json(frames[0]).at("choices").at(0).at("delta").at("role"),
           std::string("assistant"));
  const std::vector<std::string> pieces = {"Paris ", "is ", "the ", "capital "};
  for (size_t i = 0; i < pieces.size(); ++i) {
    CHECK_EQ(frame_json(frames[i + 1]).at("choices").at(0).at("delta").at("content"), pieces[i]);
  }
  const json finish = frame_json(frames[5]);
  CHECK_EQ(finish.at("choices").at(0).at("finish_reason"), std::string("stop"));
  CHECK(finish.at("choices").at(0).at("delta").empty());
  const json usage = frame_json(frames[6]);
  CHECK(usage.at("choices").empty());
  CHECK(usage.contains("usage"));
  CHECK_EQ(frames[7], std::string("data: [DONE]"));
}

void case_unbuffered_first_frame() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "one two three four five six");
  fixture.engine.step_ms = 50;
  json request = chat_body();
  request["stream"] = true;
  request["max_tokens"] = 6;
  auto client = fixture.client();
  const Clock::time_point started = Clock::now();
  const StreamReply reply = stream(client, "/v1/chat/completions", request);
  CHECK_EQ(reply.status, 200);

  std::vector<Clock::time_point> content_arrivals;
  for (size_t i = 0; i < reply.chunks.size(); ++i) {
    if (reply.chunks[i].find("\"content\"") != std::string::npos) {
      content_arrivals.push_back(reply.arrivals[i]);
    }
  }
  CHECK_EQ(content_arrivals.size(), 6U);
  const auto first_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                            content_arrivals.front() - started)
                            .count();
  const auto last_gap_ms = std::chrono::duration_cast<std::chrono::milliseconds>(
                               content_arrivals.back() - content_arrivals.front())
                               .count();
  CHECK(first_ms < 120);
  CHECK(last_gap_ms >= 250);
  CHECK_EQ(fixture.engine.step_times.size(), 6U);
  for (size_t i = 0; i + 1 < content_arrivals.size(); ++i) {
    CHECK(content_arrivals[i] < fixture.engine.step_times[i + 1]);
  }
  std::printf("protocol_test case 5: first_frame_latency_ms=%lld last_frame_gap_ms=%lld\n",
              static_cast<long long>(first_ms), static_cast<long long>(last_gap_ms));
}

// the first id (the prefill's pending one) streams before the first decode call runs; an engine that cannot
// say it (peek off) streams it after that call, as before.
void case_first_id_before_step() {
  for (const bool peek : {true, false}) {
    Fixture fixture;
    fixture.engine.peek = peek;
    fixture.engine.script = ids(fixture, "one two three");
    fixture.engine.step_ms = 50;
    json request = chat_body();
    request["stream"] = true;
    request["max_tokens"] = 3;
    auto client = fixture.client();
    const StreamReply reply = stream(client, "/v1/chat/completions", request);
    CHECK_EQ(reply.status, 200);
    CHECK_EQ(streamed_text(sse_frames(reply.body)), std::string("one two three "));
    Clock::time_point first{};
    for (size_t i = 0; i < reply.chunks.size(); ++i)
      if (first == Clock::time_point{} && reply.chunks[i].find("\"content\"") != std::string::npos)
        first = reply.arrivals[i];
    CHECK_EQ(fixture.engine.step_times.size(), 3U);
    CHECK(peek ? first < fixture.engine.step_times[0] : first > fixture.engine.step_times[0]);
  }
}

// a first id that ends the request (EOS, a stop string, max_tokens 1) ends it as before - the same body, and
// the engine still runs the one call that consumes it (a plain step; without the peek MTP's burst is cut back to it).
void case_first_id_ends() {
  struct Case {
    const char* script;
    json stop;
    uint32_t max_tokens;
    uint32_t mtp;
  };
  const Case cases[] = {{"<|im_end|> x", json::array(), 8, 0}, {"STOP alpha", json::array({"STOP"}), 8, 0},
                        {"one two", json::array(), 1, 0},      {"<|im_end|> x y z", json::array(), 8, 3},
                        {"STOP alpha beta gamma", json::array({"STOP"}), 8, 3}, {"one two three four five", json::array(), 1, 3}};
  for (const Case& c : cases) {
    std::string bodies[2];
    std::vector<uint32_t> truncations[2];
    size_t at[2] = {};
    for (const bool peek : {true, false}) {
      Fixture fixture(4, "", c.mtp);
      fixture.engine.peek = peek;
      fixture.engine.script = ids(fixture, c.script);
      json request = chat_body();
      request["stop"] = c.stop;
      request["max_tokens"] = c.max_tokens;
      auto client = fixture.client();
      const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
      CHECK(response);
      CHECK_EQ(response->status, 200);
      json body = json::parse(response->body);
      body.erase("id");
      body.erase("created");
      body.erase("timings");   // wall-clock rates
      bodies[peek] = body.dump();
      truncations[peek] = fixture.engine.truncations;
      at[peek] = fixture.engine.at;
    }
    CHECK_EQ(bodies[1], bodies[0]);
    CHECK(truncations[1].empty());   // a plain step: nothing to hand back
    CHECK_EQ(at[1], at[0]);
    CHECK_EQ(at[1], 1U);
  }
}

// A sampled request's first id comes from sampling, not the prompt's argmax: the server hands the request's sampling to
// pending_id, so the streamed first id is the one the first decode call returns (the server throws on a mismatch);
// a greedy request keeps the argmax. With peek off the first call draws it.
void case_first_id_sampled() {
  for (const bool peek : {true, false})
    for (const bool sampled : {false, true}) {
      Fixture fixture;
      fixture.engine.peek = peek;
      fixture.engine.script = ids(fixture, "one two three");
      fixture.engine.sampled_script = ids(fixture, "four five six");
      json request = chat_body();
      request["stream"] = true;
      request["max_tokens"] = 3;
      request["temperature"] = sampled ? 1.0 : 0.0;
      request["seed"] = 7;
      auto client = fixture.client();
      const StreamReply reply = stream(client, "/v1/chat/completions", request);
      CHECK_EQ(reply.status, 200);
      CHECK_EQ(streamed_text(sse_frames(reply.body)), std::string(sampled ? "four five six " : "one two three "));
    }
}

void case_stop_strings() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "alpha beta STOP gamma <|im_end|>");
  json request = chat_body();
  request["stream"] = true;
  request["stop"] = json::array({"STOP"});
  auto client = fixture.client();
  const StreamReply reply = stream(client, "/v1/chat/completions", request);
  CHECK_EQ(reply.status, 200);
  CHECK(reply.body.find("STOP") == std::string::npos);
  const std::vector<std::string> frames = sse_frames(reply.body);
  CHECK_EQ(streamed_text(frames), std::string("alpha beta "));
  const json finish = frame_json(frames[frames.size() - 2]);
  CHECK_EQ(finish.at("choices").at(0).at("finish_reason"), std::string("stop"));

  Fixture split_fixture;
  split_fixture.engine.script = ids(split_fixture, "alpha beta STOP gamma <|im_end|>");
  json split_request = chat_body();
  split_request["stop"] = json::array({"beta STOP"});
  auto split_client = split_fixture.client();
  const auto response = split_client.Post("/v1/chat/completions", split_request.dump(), "application/json");
  CHECK(response);
  const json split_body = json::parse(response->body);
  CHECK_EQ(response_text(split_body), std::string("alpha "));
  CHECK_EQ(split_body.at("choices").at(0).at("finish_reason"), std::string("stop"));
}

// The text held back for a stop string is cut between characters: every frame is valid JSON, the text whole.
void case_stop_string_beside_wide_text() {
  const std::string text = "caf\u00e9 \u2014 \u65e5\u672c\u8a9e \U0001f600 na\u00efve \u2014\u2014 fin ";
  for (const std::string stop : {"4.", "END", "a longer stop string"}) {
    Fixture fixture;
    fixture.engine.script = ids(fixture, text + "<|im_end|>");
    json request = chat_body();
    request["stream"] = true;
    request["stop"] = json::array({stop});
    auto client = fixture.client();
    const StreamReply reply = stream(client, "/v1/chat/completions", request);
    CHECK_EQ(reply.status, 200);
    CHECK(reply.body.find("\"error\"") == std::string::npos);
    CHECK_EQ(streamed_text(sse_frames(reply.body)), text);
    // a Messages API stream replaces a broken character instead of failing
    fixture.engine.at = 0;
    const json messages = {{"model", "mock-model"}, {"max_tokens", 100}, {"stream", true},
                           {"stop_sequences", json::array({stop})}, {"messages", request["messages"]}};
    const StreamReply blocks = stream(client, "/v1/messages", messages);
    CHECK_EQ(blocks.status, 200);
    CHECK(blocks.body.find("text_delta") != std::string::npos);
    CHECK(blocks.body.find("\xEF\xBF\xBD") == std::string::npos && blocks.body.find("\\ufffd") == std::string::npos);
  }
}

void case_min_tokens_and_ignore_eos() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "x <|im_end|> y z <|im_end|>");
  json request = chat_body();
  request["min_tokens"] = 3;
  auto client = fixture.client();
  const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
  CHECK(response);
  const json body = json::parse(response->body);
  CHECK_EQ(response_text(body), std::string("x y z "));
  CHECK_EQ(body.at("choices").at(0).at("finish_reason"), std::string("stop"));
  CHECK_EQ(body.at("usage").at("completion_tokens"), 4);

  Fixture ignored_fixture;
  ignored_fixture.engine.script = ids(ignored_fixture, "x <|im_end|> y z <|im_end|>");
  json ignored = chat_body();
  ignored["ignore_eos"] = true;
  ignored["max_tokens"] = 4;
  auto ignored_client = ignored_fixture.client();
  const auto ignored_response =
      ignored_client.Post("/v1/chat/completions", ignored.dump(), "application/json");
  CHECK(ignored_response);
  const json ignored_body = json::parse(ignored_response->body);
  CHECK_EQ(response_text(ignored_body), std::string("x y z "));
  CHECK_EQ(ignored_body.at("usage").at("completion_tokens"), 4);
  CHECK_EQ(ignored_body.at("choices").at(0).at("finish_reason"), std::string("length"));
}

void case_completions_token_ids() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "Paris is <|im_end|>");
  const json request = {{"model", "mock-model"},
                        {"prompt", "hello world"},
                        {"return_token_ids", true}};
  auto client = fixture.client();
  const auto response = client.Post("/v1/completions", request.dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  const json body = json::parse(response->body);
  const std::vector<uint32_t> prompt_ids = fixture.tok.encode("hello world");
  const std::vector<uint32_t> out_ids = ids(fixture, "Paris is");
  CHECK_EQ(fixture.engine.last_prompt, prompt_ids);
  CHECK_EQ(body.at("prompt_token_ids"), prompt_ids);
  CHECK_EQ(body.at("choices").at(0).at("token_ids"), out_ids);
  CHECK_EQ(body.at("object"), std::string("text_completion"));
}

void case_errors() {
  Fixture fixture;
  auto client = fixture.client();
  const auto malformed = client.Post("/v1/chat/completions", "{", "application/json");
  CHECK(malformed);
  CHECK_EQ(malformed->status, 400);
  CHECK_EQ(json::parse(malformed->body).at("error").at("type"),
           std::string("invalid_request_error"));

  json bad_n = chat_body();
  bad_n["n"] = 2;
  const auto n_response = client.Post("/v1/chat/completions", bad_n.dump(), "application/json");
  CHECK(n_response);
  CHECK_EQ(n_response->status, 400);

  std::string long_prompt;
  for (int i = 0; i < 1030; ++i) long_prompt += "word ";
  const json too_long = {{"model", "mock-model"}, {"prompt", long_prompt}};
  const auto length_response = client.Post("/v1/completions", too_long.dump(), "application/json");
  CHECK(length_response);
  CHECK_EQ(length_response->status, 400);
  CHECK(json::parse(length_response->body).at("error").at("message").get<std::string>()
            .find("max_model_len") != std::string::npos);

  json content_array = chat_body();
  content_array["messages"][0]["content"] = json::array({{"type", "text"}});
  const auto content_response =
      client.Post("/v1/chat/completions", content_array.dump(), "application/json");
  CHECK(content_response);
  CHECK_EQ(content_response->status, 400);
}

void case_fifo_and_overload() {
  Fixture fixture(2);
  fixture.engine.script = ids(fixture, "a b c d e f g h i j k l m n o p q r s t");
  fixture.engine.step_ms = 30;
  const std::string full_text = fixture.tok.decode(fixture.engine.script);
  json request = chat_body();
  request["max_tokens"] = 20;
  constexpr int kRequests = 6;
  std::vector<int> statuses(kRequests, 0);
  std::vector<std::string> bodies(kRequests);
  std::vector<std::thread> workers;
  workers.reserve(kRequests);
  for (int i = 0; i < kRequests; ++i) {
    workers.emplace_back([&fixture, &request, &statuses, &bodies, i] {
      auto client = fixture.client();
      const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
      CHECK(response);
      statuses[i] = response->status;
      bodies[i] = response->body;
    });
  }
  for (auto& worker : workers) worker.join();

  int overloaded = 0;
  for (int status : statuses) {
    CHECK(status == 200 || status == 503);
    if (status == 503) ++overloaded;
  }
  for (int i = 0; i < kRequests; ++i) {
    if (statuses[i] == 200) CHECK_EQ(response_text(json::parse(bodies[i])), full_text);
  }
  CHECK(overloaded >= 1);
  CHECK(overloaded <= 4);
  CHECK_EQ(fixture.engine.max_active.load(), 1);
}

void case_unknown_fields() {
  Fixture fixture;
  fixture.engine.script = ids(fixture, "ok <|im_end|>");
  json request = chat_body();
  request["cache_prompt"] = true;
  request["return_token_ids"] = true;
  request["logprobs"] = nullptr;
  auto client = fixture.client();
  const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
}


// reasoning_content and tool_calls in chat responses; completions unchanged.
const char* kToolText =
    "plan it</think>\n\nI'll read it.\n<tool_call>\n<function=read>\n<parameter=filePath>\n"
    "/w/x.cc\n</parameter>\n</function>\n</tool_call>";

void check_call(const json& call, uint32_t index, bool streamed) {
  if (streamed) CHECK_EQ(call.at("index"), index);
  CHECK(call.at("id").get<std::string>().rfind("call_", 0) == 0);
  CHECK_EQ(call.at("type"), std::string("function"));
  CHECK_EQ(call.at("function").at("name"), std::string("read"));
  CHECK_EQ(json::parse(call.at("function").at("arguments").get<std::string>()),
           json({{"filePath", "/w/x.cc"}}));
}

const json kReadTool = {{"type", "function"},
                        {"function", {{"name", "read"},
                                      {"parameters", {{"type", "object"},
                                                      {"properties", {{"filePath", {{"type", "string"}}}}}}}}}};

json tool_body() {
  json b = chat_body();
  b["tools"] = json::array({kReadTool});
  return b;
}

void case_tool_calls() {
  Fixture fixture;
  fixture.tmpl.think_tag = true;
  std::vector<uint32_t> script = fixture.tok.raw(kToolText, 3);
  script.push_back(248046);
  fixture.engine.script = script;
  auto client = fixture.client();

  // Thinking on, non-streaming.
  auto response = client.Post("/v1/chat/completions", tool_body().dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  json body = json::parse(response->body);
  json choice = body.at("choices").at(0);
  CHECK_EQ(choice.at("finish_reason"), std::string("tool_calls"));
  CHECK_EQ(choice.at("message").at("role"), std::string("assistant"));
  CHECK_EQ(choice.at("message").at("reasoning_content"), std::string("plan it"));
  CHECK_EQ(choice.at("message").at("content"), std::string("I'll read it.\n"));
  CHECK_EQ(choice.at("message").at("tool_calls").size(), 1U);
  check_call(choice.at("message").at("tool_calls").at(0), 0, false);
  CHECK_EQ(body.at("usage").at("prompt_tokens_details").at("cached_tokens"), 0);

  // Thinking off: no reasoning split, the call still parsed.
  json off = tool_body();
  off["chat_template_kwargs"] = {{"enable_thinking", false}};
  response = client.Post("/v1/chat/completions", off.dump(), "application/json");
  CHECK(response);
  choice = json::parse(response->body).at("choices").at(0);
  CHECK(!choice.at("message").contains("reasoning_content"));
  CHECK_EQ(choice.at("message").at("content"), std::string("plan it</think>\n\nI'll read it.\n"));
  check_call(choice.at("message").at("tool_calls").at(0), 0, false);
  CHECK_EQ(choice.at("finish_reason"), std::string("tool_calls"));

  // Streaming, thinking on.
  json streamed = tool_body();
  streamed["stream"] = true;
  const StreamReply reply = stream(client, "/v1/chat/completions", streamed);
  CHECK_EQ(reply.status, 200);
  std::string reasoning, content, finish;
  std::vector<json> calls;
  for (const std::string& frame : sse_frames(reply.body)) {
    if (frame == "data: [DONE]") continue;
    const json c = frame_json(frame).at("choices").at(0);
    const json& delta = c.at("delta");
    if (delta.contains("reasoning_content")) reasoning += delta.at("reasoning_content").get<std::string>();
    if (delta.contains("content")) content += delta.at("content").get<std::string>();
    if (delta.contains("tool_calls")) {
      CHECK_EQ(delta.at("tool_calls").size(), 1U);
      calls.push_back(delta.at("tool_calls").at(0));
    }
    if (!c.at("finish_reason").is_null()) finish = c.at("finish_reason").get<std::string>();
  }
  CHECK_EQ(reasoning, std::string("plan it"));
  CHECK_EQ(content, std::string("I'll read it.\n"));
  CHECK_EQ(calls.size(), 1U);
  check_call(calls[0], 0, true);
  CHECK_EQ(finish, std::string("tool_calls"));

  // No tools (absent, null, []), as an agent client's compaction call sends: the call markup is content and
  // finish_reason stop, body and stream - vLLM parses calls only for a request with tools. The reasoning still splits.
  const std::string call_text = std::string(kToolText).substr(std::string(kToolText).find("I'll"));
  for (int form = 0; form < 3; ++form) {   // tools absent, null, []
    json plain = chat_body();
    if (form == 1) plain["tools"] = nullptr;
    if (form == 2) plain["tools"] = json::array();
    response = client.Post("/v1/chat/completions", plain.dump(), "application/json");
    CHECK(response);
    choice = json::parse(response->body).at("choices").at(0);
    CHECK_EQ(choice.at("finish_reason"), std::string("stop"));
    CHECK_EQ(choice.at("message").at("reasoning_content"), std::string("plan it"));
    CHECK_EQ(choice.at("message").at("content"), call_text);
    CHECK(!choice.at("message").contains("tool_calls"));
    plain["stream"] = true;
    const StreamReply r = stream(client, "/v1/chat/completions", plain);
    CHECK_EQ(r.status, 200);
    std::string text, end;
    for (const std::string& frame : sse_frames(r.body)) {
      if (frame == "data: [DONE]") continue;
      const json c = frame_json(frame).at("choices").at(0);
      CHECK(!c.at("delta").contains("tool_calls"));
      if (c.at("delta").contains("content")) text += c.at("delta").at("content").get<std::string>();
      if (!c.at("finish_reason").is_null()) end = c.at("finish_reason").get<std::string>();
    }
    CHECK_EQ(text, call_text);
    CHECK_EQ(end, std::string("stop"));
  }

  // /v1/completions: the raw text, as before.
  const json completion = {{"model", "mock-model"}, {"prompt", "hi"}};
  response = client.Post("/v1/completions", completion.dump(), "application/json");
  CHECK(response);
  body = json::parse(response->body);
  choice = body.at("choices").at(0);
  CHECK_EQ(choice.at("text"), std::string(kToolText));
  CHECK_EQ(choice.at("finish_reason"), std::string("stop"));
  CHECK(!choice.contains("message"));
  CHECK(!body.at("usage").contains("prompt_tokens_details"));
}

// The model ends inside its thinking on a complete call: a tool call, the thinking before it reasoning_content, the
// finish_reason tool_calls - body and stream alike. Text after the call, a cut by max_tokens or tool_choice none: all of
// it is reasoning.
void case_open_thinking_call() {
  const std::string call = "<tool_call>\n<function=read>\n<parameter=filePath>\n/w/x.cc\n</parameter>\n</function>\n</tool_call>";
  struct Want {
    std::string text;
    json extra;
    std::string reasoning, finish;
    bool call;
  };
  for (const Want& w : {Want{"plan it\n\n" + call, json::object(), "plan it", "tool_calls", true},
                        Want{"plan it\n" + call + "\nNo.", json::object(), "plan it\n" + call + "\nNo.", "stop", false},
                        Want{"plan it\n" + call, json{{"tool_choice", "none"}}, "plan it\n" + call, "stop", false},
                        Want{"plan it\n" + call, json{{"max_tokens", 34}}, "plan it\n" + call, "length", false}}) {
    Fixture fixture;
    fixture.tmpl.think_tag = true;
    std::vector<uint32_t> script = fixture.tok.raw(w.text, 3);
    const size_t generated = w.extra.contains("max_tokens") ? w.extra.at("max_tokens").get<size_t>() : script.size();
    CHECK_EQ(generated, script.size());   // the length case ends right after the call too
    script.push_back(248046);
    fixture.engine.script = script;
    auto client = fixture.client();
    json request = tool_body();
    request.update(w.extra);
    const auto response = client.Post("/v1/chat/completions", request.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 200);
    const json body = json::parse(response->body);
    const json& choice = body.at("choices").at(0);
    CHECK_EQ(choice.at("finish_reason"), json(w.finish));
    CHECK_EQ(choice.at("message").at("reasoning_content"), json(w.reasoning));
    CHECK_EQ(choice.at("message").contains("tool_calls"), w.call);
    CHECK_EQ(choice.at("message").at("content"), w.call ? json(nullptr) : json(""));
    if (w.call) {
      CHECK_EQ(choice.at("message").at("tool_calls").size(), 1U);
      check_call(choice.at("message").at("tool_calls").at(0), 0, false);
    }
    CHECK_EQ(body.at("usage").at("completion_tokens").get<size_t>(), generated);
    const uint32_t counted = body.at("usage").at("completion_tokens_details").at("reasoning_tokens");
    if (w.call) CHECK_EQ(counted, 3U);   // "plan it" in pieces of 3 bytes: the call's ids are not reasoning

    request["stream"] = true;
    request["stream_options"] = {{"include_usage", true}};
    const StreamReply reply = stream(client, "/v1/chat/completions", request);
    CHECK_EQ(reply.status, 200);
    std::string reasoning, content, finish;
    std::vector<json> calls;
    uint32_t streamed_count = 0;
    for (const std::string& frame : sse_frames(reply.body)) {
      if (frame == "data: [DONE]") continue;
      const json j = frame_json(frame);
      if (j.contains("usage") && j.at("usage").is_object())
        streamed_count = j.at("usage").at("completion_tokens_details").at("reasoning_tokens");
      if (j.at("choices").empty()) continue;
      const json& c = j.at("choices").at(0);
      const json& delta = c.at("delta");
      if (delta.contains("reasoning_content")) {
        CHECK(calls.empty());
        reasoning += delta.at("reasoning_content").get<std::string>();
      }
      if (delta.contains("content")) content += delta.at("content").get<std::string>();
      if (delta.contains("tool_calls")) calls.push_back(delta.at("tool_calls").at(0));
      if (!c.at("finish_reason").is_null()) finish = c.at("finish_reason").get<std::string>();
    }
    CHECK_EQ(reasoning, w.reasoning);
    CHECK(content.empty());
    CHECK_EQ(finish, w.finish);
    CHECK_EQ(calls.size(), w.call ? size_t(1) : size_t(0));
    if (w.call) check_call(calls[0], 0, true);
    CHECK_EQ(streamed_count, counted);
  }
}

// --log-requests writes each request with its ids.
void case_request_log() {
  char dir_template[] = "/tmp/b70_reqlog_XXXXXX";
  const char* dir = ::mkdtemp(dir_template);
  CHECK(dir != nullptr);
  {
    Fixture fixture(4, dir);
    fixture.engine.script = ids(fixture, "Paris is <|im_end|>");
    auto client = fixture.client();
    json streamed = chat_body();
    streamed["stream"] = true;
    CHECK_EQ(stream(client, "/v1/chat/completions", streamed).status, 200);
    const json completion = {{"model", "mock-model"}, {"prompt", "hi there"}};
    const auto response = client.Post("/v1/completions", completion.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 200);
  }
  const std::string first_path = std::string(dir) + "/000001.json";
  const std::string second_path = std::string(dir) + "/000002.json";
  std::ifstream first_in(first_path), second_in(second_path);
  CHECK(first_in.good() && second_in.good());
  const json first = json::parse(first_in), second = json::parse(second_in);
  CHECK_EQ(first.at("endpoint"), std::string("/v1/chat/completions"));
  CHECK_EQ(first.at("request").at("messages"), messages());
  CHECK(first.at("request").at("stream").get<bool>());
  CHECK_EQ(first.at("response_text"), std::string("Paris is "));
  CHECK_EQ(first.at("out_ids").size(), 2U);
  CHECK(!first.at("prompt_ids").empty());
  const double t0 = first.at("t_start"), t1 = first.at("t_first_token"), t2 = first.at("t_end");
  CHECK(t0 <= t1 && t1 <= t2);
  CHECK_EQ(second.at("endpoint"), std::string("/v1/completions"));
  CHECK_EQ(second.at("prompt_ids").get<std::vector<uint32_t>>().size(), 2U);
  ::unlink(first_path.c_str());
  ::unlink(second_path.c_str());
  ::rmdir(dir);
}
}  // namespace

int main() {
  case_models();
  case_health_and_version();
  case_tokenize();
  case_non_stream_chat();
  case_max_tokens();
  case_stream_usage();
  case_unbuffered_first_frame();
  case_stop_strings();
  case_stop_string_beside_wide_text();
  case_min_tokens_and_ignore_eos();
  case_completions_token_ids();
  case_errors();
  case_fifo_and_overload();
  case_unknown_fields();
  case_tool_calls();
  case_open_thinking_call();
  case_request_log();
  case_first_id_before_step();
  case_first_id_ends();
  case_first_id_sampled();
  std::printf("protocol_test OK: 18 cases\n");
  return 0;
}
