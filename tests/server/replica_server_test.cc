// The server's scheduler path over HTTP -
// server::Server with a cli::ReplicaEngine over two mock cards (tests/server/mock.h StateMockEngine, whose ids
// depend on its state AND its KV cache) - against the one-request server on one such card. Every response under
// the replica server must be the one-request server's for the same request (content, ids, finish reason), alone and
// with two clients at once, streamed or not, the prefix cache on (with --prefix-split-last) and off; a client that
// disconnects frees its card; a full queue is a 503; a stop mid-request returns at once; --log-requests writes one
// record per request with t_start the arrival. Host only.
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <map>
#include <sstream>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/replica_engine.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/prefix_cache.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;
using Clock = std::chrono::steady_clock;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// A mock card that can be slow (to hold a slot, or to prefill long) - StateMockEngine otherwise.
struct Card : StateMockEngine {
  std::atomic<int> step_us{0};
  std::atomic<uint64_t> steps{0};
  std::atomic<int> prefill_us_per_id{0};
  std::atomic<uint64_t> prefill_ids{0};
  uint32_t step(const server::Sampling& s) override {
    if (step_us != 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us.load()));
    ++steps;
    return StateMockEngine::step(s);
  }
  // The sampler re-arms per request, as EngineAdapter's does (seed_key after prefill / ingest).
  void prefill(const std::vector<uint32_t>& ids) override {
    if (prefill_us_per_id != 0)
      std::this_thread::sleep_for(std::chrono::microseconds(int64_t(prefill_us_per_id.load()) * int64_t(ids.size())));
    prefill_ids += ids.size();
    rng = 0;
    StateMockEngine::prefill(ids);
  }
  void ingest(const std::vector<uint32_t>& ids) override {
    rng = 0;
    StateMockEngine::ingest(ids);
  }
};

// MockTok whose streamer can fail: at a request's n-th piece (on_token on the tick thread) or at its flush (on_done).
struct FlakyTok : MockTok {
  std::atomic<int> push_throw_at{0};   // > 0: the n-th push of the `throwing_streamer`-th streamer made throws
  std::atomic<int> throwing_streamer{0}, made{0};
  std::atomic<bool> flush_throws{false};
  struct S : server::StreamerIface {
    S(FlakyTok& t, bool throws) : tok(t), throws(throws) {}
    std::string push(uint32_t id) override {
      if (throws && ++n == tok.push_throw_at) throw std::runtime_error("streamer push broke");
      return tok.piece(id);
    }
    std::string flush() override {
      if (tok.flush_throws) throw std::runtime_error("streamer flush broke");
      return "";
    }
    FlakyTok& tok;
    bool throws;
    int n = 0;
  };
  std::unique_ptr<server::StreamerIface> streamer() override {
    return std::make_unique<S>(*this, ++made == throwing_streamer);
  }
};

struct Reply {
  int status = 0;
  std::string content, finish;
  std::vector<uint32_t> out_ids;
  uint32_t cached = 0;
  std::string body;
};

// One server: `replica` = two mock cards behind the scheduler; otherwise the one-request server on one card.
struct Fixture {
  Fixture(bool replica, size_t cache_bytes, bool split, const std::string& log_dir = "", size_t queue = 4,
          uint32_t pairs = 1) {
    for (Card* c : {&c0, &c1})
      for (int i = 0; i < 24; ++i) c->words.push_back(tok.id_of("w" + std::to_string(i)));
    options.host = "127.0.0.1";
    options.port = 0;
    options.served_model = "mock-model";
    options.eos_ids = {248046};
    options.prefix_cache_bytes = cache_bytes;
    options.prefix_alloc = &alloc;
    options.prefix_split_last = split;
    options.log_requests_dir = log_dir;
    options.queue_depth = queue;
    if (replica) {
      engine = std::make_unique<cli::ReplicaEngine>(
          std::vector<cli::ReplicaEngine::Card>{{&c0, 8}, {&c1, 8}}, cache_bytes != 0, true, std::nullopt, pairs);
      server = std::make_unique<server::Server>(server::Deps{tok, tmpl, c0}, options, engine.get());
    } else {
      server = std::make_unique<server::Server>(server::Deps{tok, tmpl, c0}, options, &slots);
    }
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }

  json body(const json& messages, uint32_t max_tokens, const json& extra) {
    json b = {{"model", "mock-model"}, {"messages", messages}, {"max_tokens", max_tokens},
              {"return_token_ids", true}, {"chat_template_kwargs", {{"enable_thinking", false}}}};
    b.update(extra);
    return b;
  }
  Reply chat(const json& messages, uint32_t max_tokens, const json& extra = json::object()) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(60, 0);
    const auto response = client.Post("/v1/chat/completions", body(messages, max_tokens, extra).dump(),
                                      "application/json");
    CHECK(response);
    Reply r;
    r.status = response->status;
    r.body = response->body;
    if (r.status != 200) return r;
    const json j = json::parse(response->body);
    const json& choice = j.at("choices").at(0);
    const json& msg = choice.at("message");
    r.content = msg.at("content").is_null() ? "" : msg.at("content").get<std::string>();
    r.finish = choice.at("finish_reason").get<std::string>();
    r.out_ids = choice.at("token_ids").get<std::vector<uint32_t>>();
    r.cached = j.at("usage").at("prompt_tokens_details").at("cached_tokens").get<uint32_t>();
    return r;
  }
  // Streamed: the content deltas concatenated, the finish reason. `stop_after` > 0: the client hangs up after that
  // many chunks.
  Reply stream(const json& messages, uint32_t max_tokens, size_t stop_after = 0) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(60, 0);
    json b = body(messages, max_tokens, json::object());
    b["stream"] = true;
    std::string raw;
    size_t chunks = 0;
    const auto response = client.Post(
        "/v1/chat/completions", httplib::Headers(), b.dump(), "application/json",
        [&](const char* data, size_t size) {
          raw.append(data, size);
          return stop_after == 0 || ++chunks < stop_after;
        },
        nullptr);
    Reply r;
    if (stop_after != 0) return r;
    CHECK(response);
    r.status = response->status;
    size_t at = 0;
    while (at < raw.size()) {
      const size_t end = raw.find("\n\n", at);
      if (end == std::string::npos) break;
      const std::string frame = raw.substr(at, end - at);
      at = end + 2;
      if (frame == "data: [DONE]") continue;
      const json j = json::parse(frame.substr(6));
      if (j.at("choices").empty()) continue;
      const json& c = j.at("choices").at(0);
      if (c.contains("delta") && c.at("delta").contains("content") && c.at("delta").at("content").is_string())
        r.content += c.at("delta").at("content").get<std::string>();
      if (c.contains("finish_reason") && c.at("finish_reason").is_string()) r.finish = c.at("finish_reason");
    }
    return r;
  }

  // The client hangs up `after_ms` into its request (streamed or not) without having read a frame.
  void hang_up(const json& messages, uint32_t max_tokens, bool stream, int after_ms) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(0, after_ms * 1000);
    json b = body(messages, max_tokens, json::object());
    b["stream"] = stream;
    const auto response = client.Post("/v1/chat/completions", b.dump(), "application/json");
    CHECK(!response);
  }
  uint64_t steps() const { return c0.steps + c1.steps; }
  uint64_t prefill_ids() const { return c0.prefill_ids + c1.prefill_ids; }

  FlakyTok tok;
  MockTemplate tmpl;
  Card c0, c1;
  EngineSlots slots{c0};
  MallocAlloc alloc;
  server::Options options;
  std::unique_ptr<cli::ReplicaEngine> engine;
  std::unique_ptr<server::Server> server;
};

json msg(const std::string& role, const std::string& content) { return {{"role", role}, {"content", content}}; }

std::string words(const std::string& stem, int n) {
  std::string s;
  for (int i = 0; i < n; ++i) s += (i ? " " : "") + stem + std::to_string(i % 7);
  return s;
}

void same(const char* what, const Reply& got, const Reply& want) {
  if (got.status != want.status || got.content != want.content || got.out_ids != want.out_ids ||
      got.finish != want.finish) {
    std::fprintf(stderr, "%s: replica '%s' (%s, %d), serial '%s' (%s, %d)\n", what, got.content.c_str(),
                 got.finish.c_str(), got.status, want.content.c_str(), want.finish.c_str(), want.status);
    std::exit(1);
  }
}

// A conversation of turns and side requests, sequential: the replica server answers as the one-request one, cache on
// (split-last) and off.
void test_sequential(size_t cache, bool split) {
  Fixture rep(true, cache, split), ser(false, cache, split);
  const std::string system = words("sys", 41);
  json conv = json::array({msg("system", system), msg("user", "first question here")});
  const json seeded = {{"temperature", 0.8}, {"seed", 7}};
  const json stop = {{"stop", json::array({"w5"})}};
  for (int turn = 0; turn < 4; ++turn) {
    const Reply a = rep.chat(conv, 9), b = ser.chat(conv, 9);
    same("turn", a, b);
    if (cache != 0 && turn > 0) CHECK(a.cached > 0);
    // A side request (a title) and a seeded / stopped one between the turns.
    same("side", rep.chat(json::array({msg("user", "make a title " + std::to_string(turn))}), 5),
         ser.chat(json::array({msg("user", "make a title " + std::to_string(turn))}), 5));
    same("seeded", rep.chat(conv, 6, seeded), ser.chat(conv, 6, seeded));
    same("stop", rep.chat(conv, 30, stop), ser.chat(conv, 30, stop));
    conv.push_back(msg("assistant", a.content));
    conv.push_back(msg("user", "next " + std::to_string(turn)));
  }
  std::printf("sequential (cache %s%s): every reply equals the one-request server's\n", cache ? "on" : "off",
              split ? ", split-last" : "");
}

// B2 on the host: two clients at once; each reply equals the same request on a fresh one-request server.
void test_concurrent() {
  Fixture rep(true, size_t(1) << 20, true);
  rep.c0.step_us = rep.c1.step_us = 300;
  const json a = json::array({msg("system", words("sa", 30)), msg("user", "main session")});
  const json b = json::array({msg("user", "a subagent's question " + words("sb", 9))});
  // MockTok numbers a word at its first sight: every fixture sees both prompts in one order first.
  const auto warm = [&](Fixture& f) {
    for (const json* m : {&a, &b}) (void)f.tok.encode(f.tmpl.render(*m, json::array(), false));
  };
  warm(rep);
  Reply ra, rb, sb;
  std::thread ta([&] { ra = rep.chat(a, 40); });
  std::thread tb([&] {
    rb = rep.chat(b, 25, {{"temperature", 0.7}, {"seed", 3}});
    sb = rep.stream(b, 25);
  });
  ta.join();
  tb.join();
  Fixture s1(false, size_t(1) << 20, true), s2(false, size_t(1) << 20, true), s3(false, size_t(1) << 20, true);
  warm(s1);
  warm(s2);
  warm(s3);
  same("concurrent A", ra, s1.chat(a, 40));
  same("concurrent B", rb, s2.chat(b, 25, {{"temperature", 0.7}, {"seed", 3}}));
  const Reply plain_b = s3.chat(b, 25);
  CHECK(sb.content == plain_b.content && sb.finish == plain_b.finish);
  // Both cards did work.
  CHECK(rep.c0.steps > 0 && rep.c1.steps > 0);
  std::printf("concurrent: two clients at once, each reply the one-request server's (streamed too)\n");
}

// a client that hangs up mid-stream frees its card; a full queue is a 503.
void test_disconnect_and_busy() {
  {
    Fixture rep(true, 0, false);
    rep.c0.step_us = rep.c1.step_us = 2000;
    const json longer = json::array({msg("user", "write forever")});
    (void)rep.stream(longer, 100000, 3);   // hangs up after 3 chunks
    // Both cards serve two new requests at once, promptly: the cancelled one no longer holds a card.
    const auto t0 = Clock::now();
    Reply x, y;
    std::thread tx([&] { x = rep.chat(json::array({msg("user", "x")}), 20); });
    std::thread ty([&] { y = rep.chat(json::array({msg("user", "y")}), 20); });
    tx.join();
    ty.join();
    const double s = std::chrono::duration<double>(Clock::now() - t0).count();
    CHECK_EQ(x.status, 200);
    CHECK_EQ(y.status, 200);
    CHECK(s < 5.0);   // 20 steps at 2 ms each on its own card; the abandoned request would take 200 s
    const uint64_t steps = rep.c0.steps + rep.c1.steps;
    std::this_thread::sleep_for(std::chrono::milliseconds(100));
    CHECK_EQ(rep.c0.steps + rep.c1.steps, steps);   // nothing runs after the last request
  }
  {
    Fixture rep(true, 0, false, "", /*queue=*/0);
    rep.c0.step_us = rep.c1.step_us = 2000;
    Reply a, b;
    std::thread ta([&] { a = rep.chat(json::array({msg("user", "a")}), 300); });
    std::thread tb([&] { b = rep.chat(json::array({msg("user", "b")}), 300); });
    std::this_thread::sleep_for(std::chrono::milliseconds(200));
    const Reply c = rep.chat(json::array({msg("user", "c")}), 3);
    CHECK_EQ(c.status, 503);
    CHECK(c.body.find("server busy") != std::string::npos);
    ta.join();
    tb.join();
    CHECK_EQ(a.status, 200);
    CHECK_EQ(b.status, 200);
  }
  std::printf("disconnect frees the card; both slots busy and no queue: 503\n");
}

// A client that hangs up before any frame - not streamed, mid-decode; or during a long prefill, streamed or not (the
// role frame waits for the first id, so nothing is written that could fail) - stops its request: no step after it, a
// prefill under the scheduler cut at the chunk in flight, and the next requests are answered as a fresh server answers
// them (the engine and the prefix cache are left clean).
void test_hang_up(bool replica) {
  Fixture f(replica, size_t(1) << 20, false), fresh(replica, size_t(1) << 20, false);
  const json first = json::array({msg("user", "write forever")});
  const json next = json::array({msg("user", "after the hang-up")});
  const json long_a = json::array({msg("user", words("pa", 300))});
  const json long_b = json::array({msg("user", words("pb", 300))});
  // MockTok numbers a word at its first sight: both fixtures see the prompts in one order first.
  size_t long_ids = 0;
  for (Fixture* x : {&f, &fresh})
    for (const json* m : {&first, &next, &long_a, &long_b})
      long_ids = x->tok.encode(x->tmpl.render(*m, json::array(), false)).size();
  CHECK(long_ids >= 300);

  // Not streamed, mid-decode: 5 ms a step, about 1000 steps to the end of the context.
  f.c0.step_us = f.c1.step_us = 5000;
  f.hang_up(first, 100000, false, 300);
  std::this_thread::sleep_for(std::chrono::milliseconds(400));
  const uint64_t decoded = f.steps();
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  CHECK_EQ(f.steps(), decoded);
  CHECK(decoded > 0 && decoded < 300);
  f.c0.step_us = f.c1.step_us = 0;

  // During the prefill: 5 ms an id, 1.5 s for the prompt; the client leaves after 0.3 s.
  f.c0.prefill_us_per_id = f.c1.prefill_us_per_id = 5000;
  for (const bool stream : {false, true}) {
    const uint64_t steps0 = f.steps(), ids0 = f.prefill_ids();
    f.hang_up(stream ? long_b : long_a, 50, stream, 300);
    std::this_thread::sleep_for(std::chrono::milliseconds(1700));   // a pass that went on would have ended
    CHECK_EQ(f.steps(), steps0);   // not a step for the dead request
    CHECK(f.prefill_ids() - ids0 < long_ids);   // the prefill stops at the chunk in flight
  }
  f.c0.prefill_us_per_id = f.c1.prefill_us_per_id = 0;

  // The next requests (a new one, and the dead ones again) are the fresh server's.
  same("after hang-up: next", f.chat(next, 10), fresh.chat(next, 10));
  same("after hang-up: first again", f.chat(first, 10), fresh.chat(first, 10));
  same("after hang-up: long again", f.chat(long_a, 10), fresh.chat(long_a, 10));
  std::printf("hang-up (%s): not streamed mid-decode and during prefill (streamed or not) stops the request; the "
              "next replies are a fresh server's\n", replica ? "replica" : "serial");
}

// Server::stop() mid-request (b70-serve's Ctrl-C / SIGTERM) while the client stays connected: the request stops at its
// next decode step or prompt chunk and stop() returns at once, on the one-request server and under the scheduler. Before,
// stop() waited for the request's last id: 3 s here.
void test_stop(bool replica, bool in_prompt) {
  std::atomic<uint64_t> serial_ids{0};   // the serial prompt pass's ids written
  // the serial prompt pass stops at a snapshot point: the prefix cache on
  Fixture f(replica, !replica && in_prompt ? size_t(1) << 20 : 0, false);
  const json conv = json::array({msg("user", in_prompt ? words("p", 900) : "write forever")});
  const auto progress = [&]() -> uint64_t {
    if (!in_prompt) return f.steps();
    return replica ? f.prefill_ids() : serial_ids.load();
  };
  if (!in_prompt) {
    f.c0.step_us = f.c1.step_us = 3000;   // 1000 steps to the end of the context
  } else if (replica) {
    f.c0.prefill_us_per_id = f.c1.prefill_us_per_id = 3000;   // a chunk of 8 ids at a time, 2.7 s for the prompt
  } else {
    f.c0.on_prefill_id = [&](uint32_t) {   // one call, 2.7 s, its snapshot points every 4 ids
      std::this_thread::sleep_for(std::chrono::milliseconds(3));
      ++serial_ids;
    };
  }
  std::thread client([&] {
    httplib::Client c("127.0.0.1", f.server->bound_port());
    c.set_read_timeout(60, 0);
    (void)c.Post("/v1/chat/completions", f.body(conv, in_prompt ? 10 : 100000, json::object()).dump(),
                 "application/json");
  });
  while (progress() < 40) std::this_thread::sleep_for(std::chrono::milliseconds(1));
  const auto t0 = Clock::now();
  f.server->stop();
  const double s = std::chrono::duration<double>(Clock::now() - t0).count();
  const uint64_t done = progress();
  client.join();
  CHECK(s < 0.5);
  CHECK(done < (in_prompt ? 600u : 300u));
  std::printf("stop (%s, %s): returned in %.0f ms, the request stopped after %llu %s\n", replica ? "replica" : "serial",
              in_prompt ? "in the prompt" : "in decode", s * 1e3, static_cast<unsigned long long>(done),
              in_prompt ? "prompt ids" : "steps");
}

// Two cards as two pairs (the four-card layout's router): requests sent together use both, every reply is the serial
// server's, and the queue is a pair's depth each - with one waiting a pair, the fifth request at once is a 503.
void test_pairs() {
  {
    Fixture rep(true, size_t(1) << 20, false, "", 4, /*pairs=*/2);
    // Steps that take time, so the two requests overlap on a slow runner instead of the first ending before the second
    // arrives and both landing on one pair.
    rep.c0.step_us = rep.c1.step_us = 2000;
    Fixture serial(false, 0, false);
    const json ja = json::array({msg("user", words("alpha", 30))}), jb = json::array({msg("user", words("beta", 30))});
    // MockTok numbers a word at its first sight: both fixtures see the prompts in one order before the two threads race.
    for (Fixture* x : {&rep, &serial})
      for (const json* m : {&ja, &jb}) x->tok.encode(x->tmpl.render(*m, json::array(), false));
    Reply a, b;
    std::thread ta([&] { a = rep.chat(ja, 12); });
    std::thread tb([&] { b = rep.chat(jb, 12); });
    ta.join();
    tb.join();
    same("pairs: first", a, serial.chat(ja, 12));
    same("pairs: second", b, serial.chat(jb, 12));
    CHECK(rep.c0.steps > 0 && rep.c1.steps > 0);
  }
  Fixture rep(true, 0, false, "", /*queue=*/1, /*pairs=*/2);
  rep.c0.step_us = rep.c1.step_us = 2000;
  Reply a, b, c, d;
  std::thread ta([&] { a = rep.chat(json::array({msg("user", "a")}), 300); });
  std::thread tb([&] { b = rep.chat(json::array({msg("user", "b")}), 300); });
  std::this_thread::sleep_for(std::chrono::milliseconds(200));
  std::thread tc([&] { c = rep.chat(json::array({msg("user", "c")}), 3); });
  std::thread td([&] { d = rep.chat(json::array({msg("user", "d")}), 3); });
  std::this_thread::sleep_for(std::chrono::milliseconds(100));
  const Reply e = rep.chat(json::array({msg("user", "e")}), 3);
  CHECK_EQ(e.status, 503);
  for (std::thread* t : {&ta, &tb, &tc, &td}) t->join();
  for (const Reply* r : {&a, &b, &c, &d}) CHECK_EQ(r->status, 200);
  std::printf("pairs: two requests at once use both pairs and answer as the one-request server; one waiting a pair, the "
              "fifth is a 503\n");
}

// --log-requests from the scheduler path: one record per request, server.cc's fields, t_start <= t_first_token <=
// t_end, the ids the reply carried.
void test_request_log() {
  const std::filesystem::path dir =
      std::filesystem::temp_directory_path() / ("b70-replica-log-" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  {
    Fixture rep(true, size_t(1) << 20, true, dir.string());
    Reply a, b;
    std::thread ta([&] { a = rep.chat(json::array({msg("user", "log me")}), 7); });
    std::thread tb([&] { b = rep.chat(json::array({msg("user", "and me")}), 5); });
    ta.join();
    tb.join();
    std::vector<json> records;
    for (const auto& e : std::filesystem::directory_iterator(dir)) {
      std::ifstream f(e.path());
      std::stringstream ss;
      ss << f.rdbuf();
      records.push_back(json::parse(ss.str()));
    }
    CHECK_EQ(records.size(), size_t(2));
    for (const json& r : records) {
      for (const char* k : {"t_start", "t_first_token", "t_end", "endpoint", "request", "prompt_ids", "out_ids",
                            "response_text"})
        CHECK(r.contains(k));
      CHECK(r.at("t_start").get<double>() <= r.at("t_first_token").get<double>());
      CHECK(r.at("t_first_token").get<double>() <= r.at("t_end").get<double>());
      const auto ids = r.at("out_ids").get<std::vector<uint32_t>>();
      CHECK(ids == a.out_ids || ids == b.out_ids);
      CHECK(r.contains("slot") && r.at("slot").get<int>() >= 0 && r.at("slot").get<int>() < 2);
    }
  }
  for (const auto& e : std::filesystem::directory_iterator(dir)) std::filesystem::remove(e.path());
  std::filesystem::remove(dir);
  std::printf("request log: one record per request, t_start <= t_first_token <= t_end\n");
}

// The same prompt again starts from its end's head image, without a prompt pass: on two cards of one request each, and
// on two of two requests each.
void test_same_prompt(bool several) {
  FlakyTok tok;
  MockTemplate tmpl;
  Card c[4];
  for (Card& x : c) {
    x.heads = true;
    for (int i = 0; i < 24; ++i) x.words.push_back(tok.id_of("w" + std::to_string(i)));
  }
  EngineSlots s0({&c[0], &c[1]}, /*hooked=*/true), s1({&c[2], &c[3]}, /*hooked=*/true);
  std::vector<cli::ReplicaEngine::Card> cards(2);
  if (several) {
    cards[0].slots = &s0;
    cards[1].slots = &s1;
  } else {
    cards[0].engine = &c[0];
    cards[1].engine = &c[1];
  }
  cli::ReplicaEngine engine(cards, /*hooked=*/true, /*wide_stride=*/false);
  MallocAlloc alloc;
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.prefix_cache_bytes = size_t(1) << 20;
  o.prefix_alloc = &alloc;
  server::Server server({tok, tmpl, c[0]}, o, &engine);
  CHECK(server.start());
  const auto ask = [&] {
    httplib::Client client("127.0.0.1", server.bound_port());
    const json b = {{"messages", json::array({msg("user", words("same", 27))})}, {"max_tokens", 9}, {"return_token_ids", true}};
    const auto r = client.Post("/v1/chat/completions", b.dump(), "application/json");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    return json::parse(r->body);
  };
  const auto read = [&] { return c[0].prefilled + c[1].prefilled + c[2].prefilled + c[3].prefilled; };
  const json first = ask();
  const size_t ids = first.at("prompt_token_ids").size();
  CHECK_EQ(read(), ids);
  const json again = ask();
  CHECK_EQ(again.at("usage").at("prompt_tokens_details").at("cached_tokens").get<size_t>(), ids);
  CHECK_EQ(read(), ids);
  CHECK(again.at("choices")[0].at("token_ids") == first.at("choices")[0].at("token_ids"));
  server.stop();
  std::printf("same prompt (%s): %zu ids from the cache, none read again, the same answer\n",
              several ? "two requests a card" : "one request a card", ids);
}

// The engine knows whether the server has a prefix cache before the first prompt, whatever it was built with (an engine
// may be built before the cache is sized): one engine, two cards and two pairs, of one request and of several.
void test_cache_known_at_start(bool cache) {
  constexpr uint32_t kPrompt = 500, kPoint = 448;   // its grid point: 64 x 7
  FlakyTok tok;
  MockTemplate tmpl;
  Card c[4];
  for (Card& x : c) {
    x.grid = 64;
    x.blk = 512;
  }
  EngineSlots one(c[0], !cache), s0({&c[0], &c[1]}, !cache), s1({&c[2], &c[3]}, !cache);
  using Cards = std::vector<cli::ReplicaEngine::Card>;
  const Cards lone{{&c[0], 4096}, {&c[2], 4096}}, several{{nullptr, 4096, &s0}, {nullptr, 4096, &s1}};
  cli::ReplicaEngine lone_cards(lone, !cache, true), cards(several, !cache, true),
      lone_pairs(lone, !cache, true, std::nullopt, 2), pairs(several, !cache, true, std::nullopt, 2);
  MallocAlloc alloc;
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.prefix_cache_bytes = cache ? size_t(1) << 20 : 0;
  o.prefix_alloc = cache ? &alloc : nullptr;
  for (server::BatchEngineIface* e : std::initializer_list<server::BatchEngineIface*>{&one, &s0, &lone_cards, &cards,
                                                                                       &lone_pairs, &pairs}) {
    server::Server server({tok, tmpl, c[0]}, o, e);
    for (uint32_t s = 0; s < e->slots(); ++s) CHECK_EQ(e->prefill_cut(s, 0, kPrompt), cache ? kPoint : kPrompt);
    if (e == &cards || e == &pairs)   // and each card's own engine
      for (EngineSlots* own : {&s0, &s1}) CHECK_EQ(own->prefill_cut(0, 0, kPrompt), cache ? kPoint : kPrompt);
    for (EngineSlots* own : {&s0, &s1}) own->set_hooked(!cache);
  }
  std::printf("prefix cache %s: every engine knows it before the first prompt\n", cache ? "on" : "off");
}

}  // namespace

// A request whose text rules throw - mid-generation (on_token) or at its end (on_done) - fails
// with a 500 instead of hanging its client; the other card's request and the next requests are served.
void test_text_rules_throw() {
  Fixture rep(true, size_t(1) << 20, false);
  rep.c0.step_us = rep.c1.step_us = 300;
  rep.tok.push_throw_at = 5;
  rep.tok.throwing_streamer = 2;   // B's streamer is the first made, A's the second
  Reply a, b;
  std::thread tb([&] { b = rep.chat(json::array({msg("user", "this one runs")}), 1000); });
  std::this_thread::sleep_for(std::chrono::milliseconds(50));   // B decoding on its card
  std::thread ta([&] { a = rep.chat(json::array({msg("user", "this one breaks")}), 20); });
  ta.join();
  tb.join();
  CHECK_EQ(a.status, 500);
  CHECK(a.body.find("streamer push broke") != std::string::npos);
  CHECK_EQ(b.status, 200);
  CHECK_EQ(b.out_ids.size(), size_t(1000));
  rep.tok.flush_throws = true;   // on_done's flush (a request that runs to max_tokens)
  const Reply c = rep.chat(json::array({msg("user", "end breaks")}), 4);
  CHECK_EQ(c.status, 500);
  CHECK(c.body.find("streamer flush broke") != std::string::npos);
  rep.tok.flush_throws = false;
  Reply d, e;
  std::thread td([&] { d = rep.chat(json::array({msg("user", "after d")}), 6); });
  std::thread te([&] { e = rep.chat(json::array({msg("user", "after e")}), 6); });
  td.join();
  te.join();
  CHECK_EQ(d.status, 200);
  CHECK_EQ(e.status, 200);
  std::printf("text rules throwing: 500 for that request (mid-stream and at its end), the others served\n");
}

int main() {
  for (const bool cache : {true, false}) test_cache_known_at_start(cache);
  test_same_prompt(false);
  test_same_prompt(true);
  test_sequential(0, false);
  test_sequential(size_t(1) << 20, false);
  test_sequential(size_t(1) << 20, true);
  test_concurrent();
  test_disconnect_and_busy();
  test_hang_up(false);
  test_hang_up(true);
  for (const bool replica : {false, true})
    for (const bool in_prompt : {false, true}) test_stop(replica, in_prompt);
  test_pairs();
  test_request_log();
  test_text_rules_throw();
  std::printf("replica_server_test: all cases passed\n");
  return 0;
}
