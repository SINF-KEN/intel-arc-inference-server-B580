// b70-serve's --api-key and --api-keys (server/api_key.h), over HTTP on mock engines:
//   - with a key, a request that sends another one or none gets 401 on every API route (OpenAI's invalid_api_key, the
//     Messages API's authentication_error on /v1/messages and count_tokens; a missing key says so), one that sends the
//     key (Bearer; x-api-key on the Messages routes) is served, and /health, /ready and /metrics answer whatever the
//     request sends;
//   - the same on the LoadingListener and on a listener with d1's routes (d1_serve.h installs the same check);
//   - without a key, a request with any Authorization is served;
//   - the setting: the flag, else B70_API_KEY (B70_API_KEYS_FILE for the file), the flag winning; an empty flag, and a
//     key and a file together, refused;
//   - the file's lines: names, hashes and limits read, every malformed line refused naming it;
//   - named keys: each served, none and a wrong one refused, /metrics only with a key and its series labelled by the
//     names, the names in the --log-requests records and on the OTLP root span; max_concurrent's 429 at once while the
//     key's request runs, tokens_per_minute's 429 with Retry-After; the file read again when it changes, a broken
//     file keeping the keys before it; the names on the scheduler's series too.
// Host only.
#include <algorithm>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <thread>
#include <tuple>
#include <utility>
#include <vector>

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/api_key.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"
#include "server/sha256.h"

namespace {

using json = nlohmann::json;

constexpr const char* kKey = "sk-b70-test-key";

const json kMessages = json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}});

struct Fixture {
  explicit Fixture(const std::string& key) {
    engine.script = tok.encode("Paris is <|im_end|>");
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.metrics = true;
    options.api_keys = key.empty() ? nullptr : server::ApiKeys::single(key);
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, options, &slots);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }

  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Options options;
  std::unique_ptr<server::Server> server;
};

struct Route {
  std::string method, path;
  json body;   // POST only
  bool messages = false;
};

std::vector<Route> api_routes() {
  const json chat = {{"model", "mock-model"}, {"messages", kMessages}, {"max_tokens", 4}};
  return {{"POST", "/v1/chat/completions", chat},
          {"POST", "/v1/completions", {{"model", "mock-model"}, {"prompt", "Paris is"}, {"max_tokens", 4}}},
          {"POST", "/v1/messages", chat, true},
          {"POST", "/v1/messages/count_tokens", {{"model", "mock-model"}, {"messages", kMessages}}, true},
          {"GET", "/v1/models", nullptr},
          {"GET", "/v1/models/mock-model", nullptr},
          {"POST", "/tokenize", {{"prompt", "Paris"}}},
          {"POST", "/detokenize", {{"tokens", json::array()}}},
          {"GET", "/v1/status", nullptr}};
}

httplib::Result send(int port, const Route& r, const httplib::Headers& headers) {
  httplib::Client c("127.0.0.1", port);
  c.set_read_timeout(30, 0);
  return r.method == "GET" ? c.Get(r.path, headers) : c.Post(r.path, headers, r.body.dump(), "application/json");
}

// A 401 in the route's error shape.
void check_refused(const httplib::Result& res, bool messages) {
  CHECK(res);
  CHECK_EQ(res->status, 401);
  const json body = json::parse(res->body);
  if (messages) {
    CHECK_EQ(body.at("type"), json("error"));
    CHECK_EQ(body.at("error").at("type"), json("authentication_error"));
  } else {
    CHECK_EQ(body.at("error").at("code"), json("invalid_api_key"));
    CHECK_EQ(body.at("error").at("type"), json("invalid_request_error"));
  }
  CHECK(res->body.find(kKey) == std::string::npos);
}

// A 401 whose message says no key was sent.
void check_missing(const httplib::Result& res, bool messages) {
  check_refused(res, messages);
  const std::string message = json::parse(res->body).at("error").at("message");
  CHECK(message.find(messages ? "required" : "Missing API key") != std::string::npos);
}

void check_served(const httplib::Result& res, int status = 200) {
  CHECK(res);
  CHECK_EQ(res->status, status);
}

const httplib::Headers kNone;
const httplib::Headers kRight = {{"Authorization", std::string("Bearer ") + kKey}};
const httplib::Headers kRightLower = {{"Authorization", std::string("bearer ") + kKey}};
const httplib::Headers kWrong = {{"Authorization", "Bearer sk-wrong"}};
const httplib::Headers kWrongPrefix = {{"Authorization", std::string("Bearer ") + kKey + "x"}};
const httplib::Headers kWrongScheme = {{"Authorization", std::string("Basic ") + kKey}};
const httplib::Headers kXRight = {{"x-api-key", kKey}};
const httplib::Headers kXWrong = {{"x-api-key", "sk-wrong"}};
const httplib::Headers kXRightBearerWrong = {{"x-api-key", kKey}, {"Authorization", "Bearer sk-wrong"}};

void case_server_with_key() {
  Fixture f(kKey);
  const int port = f.server->bound_port();
  for (const Route& r : api_routes()) {
    for (const httplib::Headers* h : {&kWrong, &kWrongPrefix, &kWrongScheme}) check_refused(send(port, r, *h), r.messages);
    check_missing(send(port, r, kNone), r.messages);
    for (const httplib::Headers* h : {&kRight, &kRightLower}) check_served(send(port, r, *h));
    if (r.messages) {
      check_refused(send(port, r, kXWrong), true);
      check_served(send(port, r, kXRight));
      check_served(send(port, r, kXRightBearerWrong));
    } else {   // x-api-key is the Messages API's header: elsewhere it is not read, so it is no key
      check_missing(send(port, r, kXRight), false);
    }
  }
  for (const char* path : {"/health", "/ready", "/metrics"})
    for (const httplib::Headers* h : {&kWrong, &kNone, &kRight}) check_served(send(port, {"GET", path, nullptr}, *h));
}

void case_server_without_key() {
  Fixture f("");
  const int port = f.server->bound_port();
  for (const Route& r : api_routes())
    for (const httplib::Headers* h : {&kWrong, &kWrongScheme, &kXWrong, &kNone}) check_served(send(port, r, *h));
}

void case_loading_listener() {
  server::Options o;
  o.host = "127.0.0.1";
  o.api_keys = server::ApiKeys::single(kKey);
  {   // a free port: one a Server bound and let go
    Fixture other("");
    o.port = other.server->bound_port();
  }
  server::LoadingListener loading(o);
  CHECK(loading.start());
  check_refused(send(o.port, {"POST", "/v1/chat/completions", json::object()}, kWrong), false);
  check_refused(send(o.port, {"POST", "/v1/messages", json::object()}, kXWrong), true);
  check_missing(send(o.port, {"POST", "/v1/chat/completions", json::object()}, kNone), false);
  check_served(send(o.port, {"POST", "/v1/chat/completions", json::object()}, kRight), 503);
  for (const char* path : {"/health", "/ready"}) check_served(send(o.port, {"GET", path, nullptr}, kWrong), 503);
  loading.stop();
}

// d1_serve.h's listener: its routes behind the same check (the model itself needs a card).
void case_d1_routes() {
  httplib::Server svr;
  server::require_api_key(svr, server::ApiKeys::single(kKey));
  for (const char* path : {"/v1/decisions", "/v1/systemone", "/v1/d1/slots"})
    svr.Post(path, [](const httplib::Request&, httplib::Response& r) { r.set_content("{}", "application/json"); });
  for (const char* path : {"/health", "/ready", "/metrics"})
    svr.Get(path, [](const httplib::Request&, httplib::Response& r) { r.set_content("{}", "application/json"); });
  const int port = svr.bind_to_any_port("127.0.0.1");
  CHECK(port > 0);
  std::thread t([&] { svr.listen_after_bind(); });
  svr.wait_until_ready();
  for (const char* path : {"/v1/decisions", "/v1/systemone", "/v1/d1/slots"}) {
    const Route r{"POST", path, json::object()};
    check_refused(send(port, r, kWrong), false);
    check_served(send(port, r, kRight));
    check_missing(send(port, r, kNone), false);
  }
  for (const char* path : {"/health", "/ready", "/metrics"}) check_served(send(port, {"GET", path, nullptr}, kWrong));
  svr.stop();
  t.join();
}

// What a request with these headers matches under `keys`: the key's name, or "" for none.
std::string matched(server::ApiKeys& keys, const httplib::Headers& headers, bool messages = false) {
  httplib::Request request;
  request.headers = headers;
  bool sent = false;
  const std::shared_ptr<const server::ApiKey> key = keys.match(request, messages, sent);
  return key ? key->name : "";
}

std::string hex_of(const std::string& key) { return server::sha256_hex(key.data(), key.size()); }

// The runtime_error `f` throws, or "" when it throws none.
template <typename F>
std::string refusal(F f) {
  try {
    f();
  } catch (const std::runtime_error& e) {
    return e.what();
  }
  return "";
}

std::string temp_dir(const std::string& name) {
  const std::filesystem::path dir = std::filesystem::temp_directory_path() / (name + "-" + std::to_string(getpid()));
  std::filesystem::create_directories(dir);
  return dir.string();
}

// `text` into `path`, its modification time moved `ahead` seconds past the last one: a change the reload sees even
// within the file system's time resolution.
void write_file(const std::string& path, const std::string& text, int ahead = 0) {
  std::ofstream(path, std::ios::binary | std::ios::trunc) << text;
  static auto t = std::filesystem::file_time_type::clock::now();
  t += std::chrono::seconds(ahead);
  std::filesystem::last_write_time(path, t);
}

void case_setting() {
  const auto setting = [](std::optional<std::string> key, const char* key_env, std::optional<std::string> file,
                          const char* file_env) { return server::api_keys_setting(key, key_env, file, file_env); };
  CHECK(setting(std::nullopt, nullptr, std::nullopt, nullptr) == nullptr);
  CHECK(setting(std::nullopt, "", std::nullopt, "") == nullptr);
  const httplib::Headers env = {{"Authorization", "Bearer from-env"}}, flag = {{"Authorization", "Bearer from-flag"}};
  const auto from_env = setting(std::nullopt, "from-env", std::nullopt, nullptr);
  CHECK(!from_env->named());
  CHECK_EQ(matched(*from_env, env), std::string("-"));
  const auto from_flag = setting(std::string("from-flag"), "from-env", std::nullopt, nullptr);
  CHECK_EQ(matched(*from_flag, flag), std::string("-"));
  CHECK_EQ(matched(*from_flag, env), std::string());
  CHECK(refusal([&] { (void)setting(std::string(), "from-env", std::nullopt, nullptr); })
            .find("--api-key needs a key") != std::string::npos);
  CHECK(refusal([&] { (void)setting(std::nullopt, nullptr, std::string(), nullptr); })
            .find("--api-keys needs a file") != std::string::npos);
  const std::string dir = temp_dir("api-keys-setting");
  const std::string file = dir + "/keys", other = dir + "/other";
  write_file(file, "alice " + hex_of("sk-alice") + "\n");
  write_file(other, "bob " + hex_of("sk-bob") + "\n");
  for (const auto& [key, key_env, path, path_env] :
       {std::tuple<std::optional<std::string>, const char*, std::optional<std::string>, const char*>{
            std::string("k"), nullptr, file, nullptr},
        {std::nullopt, "k", file, nullptr},
        {std::string("k"), nullptr, std::nullopt, file.c_str()},
        {std::nullopt, "k", std::nullopt, file.c_str()}})
    CHECK(refusal([&] { (void)setting(key, key_env, path, path_env); }).find("give one of them") != std::string::npos);
  const auto named = setting(std::nullopt, nullptr, std::nullopt, file.c_str());
  CHECK(named->named());
  CHECK_EQ(matched(*named, {{"Authorization", "Bearer sk-alice"}}), std::string("alice"));
  // the flag's file over the environment's
  CHECK_EQ(matched(*setting(std::nullopt, nullptr, other, file.c_str()), {{"Authorization", "Bearer sk-bob"}}),
           std::string("bob"));
  CHECK(refusal([&] { (void)setting(std::nullopt, nullptr, dir + "/missing", nullptr); }).find("cannot read") !=
        std::string::npos);
  write_file(other, "# no key\n");
  CHECK(refusal([&] { (void)setting(std::nullopt, nullptr, other, nullptr); }).find("no key in the file") !=
        std::string::npos);
  std::filesystem::remove_all(dir);
}

void case_parse() {
  const std::string a = hex_of("sk-a"), b = hex_of("sk-b");
  const std::vector<server::ApiKey> keys = server::parse_api_keys(
      "# the team's keys\n\nalice " + a + " max_concurrent=2\n  bob.ci_1 " + b +
      "\ttokens_per_minute=5000 max_concurrent=1\n");
  CHECK_EQ(keys.size(), size_t(2));
  CHECK_EQ(keys[0].name, std::string("alice"));
  CHECK(keys[0].sha256 == server::sha256("sk-a", 4));
  CHECK_EQ(keys[0].limits.max_concurrent, 2u);
  CHECK_EQ(keys[0].limits.tokens_per_minute, 0u);
  CHECK_EQ(keys[1].name, std::string("bob.ci_1"));
  CHECK_EQ(keys[1].limits.max_concurrent, 1u);
  CHECK_EQ(keys[1].limits.tokens_per_minute, 5000u);
  CHECK(server::parse_api_keys("# none\n").empty());
  for (const auto& [text, why] : std::vector<std::pair<std::string, std::string>>{
           {"alice\n", "line 1: a key line is"},
           {"\nal/ice " + a + "\n", "line 2: a name is"},
           {"alice " + a.substr(1) + "\n", "64 hex digits"},
           {"alice " + a.substr(1) + "g\n", "64 hex digits"},
           {"alice " + a + " max_concurrent=0\n", "max_concurrent takes a whole number above 0"},
           {"alice " + a + " max_concurrent=2x\n", "max_concurrent takes"},
           {"alice " + a + " tokens_per_minute=\n", "tokens_per_minute takes"},
           {"alice " + a + " burst=3\n", "unknown field 'burst=3'"},
           {"alice " + a + " max_concurrent\n", "unknown field"},
           {"alice " + a + "\nalice " + b + "\n", "line 2: the name 'alice' is given twice"},
           {"alice " + a + "\nbob " + a + "\n", "'bob' has the same key as 'alice'"}}) {
    const std::string got = refusal([&] { (void)server::parse_api_keys(text); });
    if (got.find(why) == std::string::npos) {
      std::fprintf(stderr, "parse: wanted '%s', got '%s'\n", why.c_str(), got.c_str());
      std::exit(1);
    }
  }
}

// The OTLP collector: every root span's b70.api_key attribute (the span without a parent in the server).
struct Collector {
  httplib::Server svr;
  std::thread thread;
  int port = 0;
  std::mutex mu;
  std::condition_variable cv;
  std::vector<std::string> keys;   // mu

  Collector() {
    svr.Post("/v1/traces", [this](const httplib::Request& request, httplib::Response& response) {
      const json body = json::parse(request.body);
      std::lock_guard<std::mutex> lock(mu);
      for (const json& rs : body.at("resourceSpans"))
        for (const json& ss : rs.at("scopeSpans"))
          for (const json& span : ss.at("spans"))
            for (const json& a : span.at("attributes"))
              if (a.at("key") == "b70.api_key") keys.push_back(a.at("value").at("stringValue").get<std::string>());
      cv.notify_all();
      response.set_content("{}", "application/json");
    });
    port = svr.bind_to_any_port("127.0.0.1");
    CHECK(port > 0);
    thread = std::thread([this] { svr.listen_after_bind(); });
  }
  ~Collector() {
    svr.stop();
    thread.join();
  }
  std::vector<std::string> wait(size_t n) {
    std::unique_lock<std::mutex> lock(mu);
    CHECK(cv.wait_for(lock, std::chrono::seconds(10), [&] { return keys.size() >= n; }));
    return keys;
  }
};

const httplib::Headers kAlice = {{"Authorization", "Bearer sk-alice"}};
const httplib::Headers kBob = {{"Authorization", "Bearer sk-bob"}};
const httplib::Headers kXBob = {{"x-api-key", "sk-bob"}};
const httplib::Headers kCarol = {{"Authorization", "Bearer sk-carol"}};

const Route kChat = {"POST", "/v1/chat/completions",
                     {{"model", "mock-model"}, {"messages", kMessages}, {"max_tokens", 4}}};

void case_named_keys() {
  const std::string dir = temp_dir("api-keys-named");
  const std::string file = dir + "/keys", logs = dir + "/logs";
  std::filesystem::create_directories(logs);
  write_file(file, "# names and limits\nalice " + hex_of("sk-alice") + " max_concurrent=1\nbob " + hex_of("sk-bob") +
                       " tokens_per_minute=40\n");
  Collector collector;
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("Paris is <|im_end|>");
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.metrics = true;
  o.otlp_traces_endpoint = "http://127.0.0.1:" + std::to_string(collector.port);
  o.log_requests_dir = logs;
  o.api_keys = server::ApiKeys::load(file);
  EngineSlots srv_slots(engine);
  server::Server srv({tok, tmpl, engine}, o, &srv_slots);
  CHECK(srv.start());
  const int port = srv.bound_port();

  for (const Route& r : api_routes()) {
    check_missing(send(port, r, kNone), r.messages);
    check_refused(send(port, r, kWrong), r.messages);
    check_served(send(port, r, kAlice));
  }
  check_served(send(port, {"POST", "/v1/messages", kChat.body, true}, kXBob));
  for (const char* path : {"/health", "/ready"}) check_served(send(port, {"GET", path, nullptr}, kNone));
  check_missing(send(port, {"GET", "/metrics", nullptr}, kNone), false);
  check_refused(send(port, {"GET", "/metrics", nullptr}, kWrong), false);
  const httplib::Result scrape = send(port, {"GET", "/metrics", nullptr}, kBob);
  check_served(scrape);
  for (const char* key : {"alice", "bob"}) {
    const std::string series = std::string("vllm:request_success_total{model_name=\"mock-model\",engine=\"0\",key=\"") +
                               key + "\",finished_reason=\"stop\"} ";
    CHECK(scrape->body.find(series) != std::string::npos);
    CHECK(scrape->body.find(std::string("vllm:e2e_request_latency_seconds_count{model_name=\"mock-model\",engine=\"0\","
                                        "key=\"") + key + "\"}") != std::string::npos);
  }
  CHECK(scrape->body.find("vllm:prompt_tokens_total{model_name=\"mock-model\",engine=\"0\"} ") == std::string::npos);
  CHECK(scrape->body.find("vllm:num_requests_running{model_name=\"mock-model\",engine=\"0\"} ") != std::string::npos);

  // the records and the traces: three chat-shaped requests of alice's (chat, completions, messages), one of bob's
  std::vector<std::string> recorded;
  for (const auto& entry : std::filesystem::directory_iterator(logs)) {
    std::ifstream in(entry.path());
    recorded.push_back(json::parse(in).at("key").get<std::string>());
  }
  std::sort(recorded.begin(), recorded.end());
  const std::vector<std::string> want = {"alice", "alice", "alice", "bob"};
  CHECK(recorded == want);
  std::vector<std::string> traced = collector.wait(4);
  std::sort(traced.begin(), traced.end());
  CHECK(traced == recorded);

  // max_concurrent=1: alice's second request while her first runs is refused at once, bob's is not limited by it
  engine.step_ms = 150;
  std::thread first([&] { check_served(send(port, kChat, kAlice)); });
  for (int i = 0; i < 200; ++i) {
    const httplib::Result status = send(port, {"GET", "/v1/status", nullptr}, kAlice);
    if (status && json::parse(status->body).at("running") == 1) break;
    std::this_thread::sleep_for(std::chrono::milliseconds(5));
  }
  const auto t0 = std::chrono::steady_clock::now();
  const httplib::Result busy = send(port, kChat, kAlice);
  CHECK(std::chrono::steady_clock::now() - t0 < std::chrono::milliseconds(150));   // not queued behind the first
  CHECK(busy);
  CHECK_EQ(busy->status, 429);
  CHECK_EQ(busy->get_header_value("Retry-After"), std::string("1"));
  CHECK_EQ(json::parse(busy->body).at("error").at("type"), json("rate_limit_exceeded"));
  CHECK(json::parse(busy->body).at("error").at("message").get<std::string>().find("max_concurrent") !=
        std::string::npos);
  first.join();
  engine.step_ms = 0;
  check_served(send(port, kChat, kAlice));   // its place back once the first ended

  // tokens_per_minute=40: bob's requests are served while the minute's ids are under it, then refused
  httplib::Result spent;
  int served = 0;
  for (; served < 20; ++served) {
    spent = send(port, kChat, kBob);
    CHECK(spent);
    if (spent->status != 200) break;
  }
  CHECK(served >= 1 && served < 20);
  CHECK_EQ(spent->status, 429);
  const int retry = std::stoi(spent->get_header_value("Retry-After"));
  CHECK(retry >= 1 && retry <= 60);
  CHECK(json::parse(spent->body).at("error").at("message").get<std::string>().find("40 tokens a minute") !=
        std::string::npos);
  const httplib::Result spent_messages = send(port, {"POST", "/v1/messages", kChat.body, true}, kXBob);
  CHECK(spent_messages);
  CHECK_EQ(spent_messages->status, 429);
  CHECK_EQ(json::parse(spent_messages->body).at("error").at("type"), json("rate_limit_error"));

  // the file changes: carol in, bob out
  write_file(file, "alice " + hex_of("sk-alice") + " max_concurrent=1\ncarol " + hex_of("sk-carol") + "\n", 2);
  check_served(send(port, kChat, kCarol));
  check_refused(send(port, kChat, kBob), false);
  check_served(send(port, kChat, kAlice));
  // a file that does not read keeps the keys before it
  write_file(file, "carol not-a-hash\n", 2);
  check_served(send(port, kChat, kCarol));
  check_served(send(port, kChat, kAlice));
  write_file(file, "alice " + hex_of("sk-alice") + "\n", 2);
  check_refused(send(port, kChat, kCarol), false);
  check_served(send(port, kChat, kAlice));
  const httplib::Result after = send(port, {"GET", "/metrics", nullptr}, kAlice);
  check_served(after);
  CHECK(after->body.find("key=\"carol\"") != std::string::npos);
  srv.stop();
  std::filesystem::remove_all(dir);
}

// Under the scheduler: the key's name on its series too.
void case_named_keys_scheduler() {
  const std::string dir = temp_dir("api-keys-scheduler");
  const std::string file = dir + "/keys";
  write_file(file, "alice " + hex_of("sk-alice") + "\n");
  MockTok tok;
  for (int i = 0; i < 24; ++i) (void)tok.id_of("w" + std::to_string(i));   // the batch engine's words
  MockTemplate tmpl;
  MockEngine unused;
  MockBatchEngine batch(2);
  batch.spec = 7;
  batch.pool = 128;
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.metrics = true;
  o.api_keys = server::ApiKeys::load(file);
  server::Server srv({tok, tmpl, unused}, o, &batch);
  CHECK(srv.start());
  const int port = srv.bound_port();
  check_missing(send(port, kChat, kNone), false);
  const Route longer = {"POST", "/v1/chat/completions",
                        {{"model", "mock-model"}, {"messages", kMessages}, {"max_tokens", 24}}};
  check_served(send(port, longer, kAlice));
  const httplib::Result scrape = send(port, {"GET", "/metrics", nullptr}, kAlice);
  check_served(scrape);
  for (const char* series : {"vllm:request_success_total{model_name=\"mock-model\",engine=\"0\",key=\"alice\",",
                             "vllm:inter_token_latency_seconds_count{model_name=\"mock-model\",engine=\"0\",key=\"alice\"}",
                             "vllm:spec_decode_num_drafts_total{model_name=\"mock-model\",engine=\"0\",key=\"alice\"}"})
    CHECK(scrape->body.find(series) != std::string::npos);
  srv.stop();
  std::filesystem::remove_all(dir);
}

}  // namespace

int main() {
  case_setting();
  case_parse();
  case_server_with_key();
  case_server_without_key();
  case_loading_listener();
  case_d1_routes();
  case_named_keys();
  case_named_keys_scheduler();
  std::printf("api_key_server_test OK: 8 cases\n");
  return 0;
}
