// b70-serve's reconfigure in place (POST /v1/control/reconfigure, cli/serve_reconfigure.h), host only: the route's
// refusals (a non-object body, a server that switches nothing), each key applied or refused with its reason, the
// proposer switched off and back on through the adapter, and every arm's reply the same bytes as before the switch.
// POST /v1/control/reset: the engine's reset_to_load, the next reply the same bytes, refused while a request runs.
// A server of several requests (the scheduler over MockBatchEngine): the proposer, the prompt-chunk width,
// --spec-fixed-k and the prefix cache's size switched once the running request has finished, every slot back to its
// loaded state, the reply the same bytes; reset there; the server's own keys refused on a server of one request.
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include <unistd.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "cli/flags.h"
#include "cli/serve_reconfigure.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/normalise.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;
using cli::flags::Arg;
using cli::flags::Help;

// The flags the test names (b70-serve's own, by name).
struct Flags {
  [[=Help("S", "")]] std::string spec = "auto";
  [[=Help("K", "")]] Arg<uint32_t> spec_max;
  [[=Help("bf16|int8", "")]] std::string kv_cache;
  [[=Help("auto|L", "")]] std::string max_len = "auto";
  [[=Help("auto|gpu|cpu", "")]] std::string host_experts = "auto";
  [[=Help("N", "")]] Arg<uint32_t> max_num_seqs{1};
  [[=Help("l0|l0-int8", "")]] Arg<std::string> prefill_backend;
};

server::Options base() {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  return o;
}

httplib::Result post(server::Server& s, const std::string& path, const std::string& body) {
  httplib::Client client("127.0.0.1", s.bound_port());
  return client.Post(path, body, "application/json");
}

std::string complete(server::Server& s, const std::string& prompt = "one two three") {
  const json body = {{"model", "mock-model"}, {"prompt", prompt}, {"max_tokens", 12}};
  const auto r = post(s, "/v1/completions", body.dump());
  CHECK(r);
  CHECK_EQ(r->status, 200);
  json j = json::parse(normalise(r->body, false));
  j.erase("id");   // the server's request counter
  return j.dump();
}

void loopback() {
  CHECK(server::is_loopback("127.0.0.1"));
  CHECK(server::is_loopback("127.1.2.3"));
  CHECK(server::is_loopback("::1"));
  CHECK(server::is_loopback("::ffff:127.0.0.1"));
  CHECK(!server::is_loopback("10.0.0.1"));
  CHECK(!server::is_loopback("::ffff:10.0.0.1"));
  CHECK(!server::is_loopback("fe80::1"));
  CHECK(!server::is_loopback(""));
  std::printf("loopback: 127.0.0.0/8, ::1 and the IPv4-mapped form only\n");
}

void nothing_in_place() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl, engine}, base(), &s_slots);
  CHECK(s.start());
  const auto bad = post(s, "/v1/control/reconfigure", "[1]");
  CHECK(bad);
  CHECK_EQ(bad->status, 400);
  const auto none = post(s, "/v1/control/reconfigure", R"({"spec": "off"})");
  CHECK(none);
  CHECK_EQ(none->status, 409);
  CHECK(none->body.find("restart it with the new flags") != std::string::npos);
  s.stop();
  std::printf("refusals: a non-object body 400, a server without reconfigure 409\n");
}

void switch_spec() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
  engine.mtp = 3;
  engine.bursts = {4, 1, 3};
  server::Options o = base();
  o.mtp_auto = true;
  o.mtp_adaptive.max_k = 3;
  cli::InPlace in;
  in.spec = "mtp";
  in.spec_auto = true;
  in.spec_max = 3;
  in.host_experts_why = "it is for another model";
  std::vector<std::pair<uint32_t, bool>> calls;
  in.set_proposer = [&](uint32_t k, bool on) {
    calls.push_back({k, on});
    engine.mtp = on ? k : 0;
  };
  o.reconfigure = cli::reconfigure<Flags>(in, o);
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl, engine}, o, &s_slots);
  CHECK(s.start());
  const std::string mtp = complete(s);
  CHECK(engine.burst_calls > 0);

  const auto r = post(s, "/v1/control/reconfigure",
                      R"({"spec": "off", "spec-max": 2, "kv-cache": "int8", "max-len": 4096, "host-experts": "cpu",
                          "model": "other", "no-such-flag": 1, "spec-max-x": true})");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  const json j = json::parse(r->body);
  CHECK_EQ(j.at("applied").size(), size_t(2));
  CHECK(j.at("applied")[0] == (json{{"setting", "spec"}, {"from", "mtp"}, {"to", "off"}}));
  CHECK(j.at("applied")[1] == (json{{"setting", "spec-max"}, {"from", "3"}, {"to", "2"}}));
  std::vector<std::string> refused;
  for (const json& x : j.at("refused")) refused.push_back(x.at("setting").get<std::string>() + ": " +
                                                          x.at("reason").get<std::string>());
  CHECK_EQ(refused.size(), size_t(6));
  // nlohmann::json's objects iterate in key order
  CHECK(refused[0] == "host-experts: it is for another model");
  CHECK(refused[1] == "kv-cache: needs a restart: it changes the memory plan");
  CHECK(refused[2] == "max-len: needs a restart: it changes the memory plan");
  CHECK(refused[3] == "model: serving another model needs a restart");
  CHECK(refused[4] == "no-such-flag: not a b70-serve flag");
  CHECK(refused[5] == "spec-max-x: not a b70-serve flag");
  CHECK_EQ(engine.mtp, 0U);
  CHECK_EQ(calls.back().second, false);
  engine.burst_calls = 0;
  CHECK(complete(s) == mtp);
  CHECK_EQ(engine.burst_calls, size_t(0));   // off: step() only

  const auto back = post(s, "/v1/control/reconfigure", R"({"spec": "auto"})");
  CHECK(back);
  CHECK_EQ(back->status, 200);
  CHECK(json::parse(back->body).at("applied")[0] == (json{{"setting", "spec"}, {"from", "off"}, {"to", "mtp"}}));
  CHECK_EQ(engine.mtp, 2U);   // the K the last request set
  engine.ks.clear();
  CHECK(complete(s) == mtp);
  CHECK(engine.burst_calls > 0);
  for (uint32_t k : engine.ks) CHECK(k <= 2U);

  const auto other = post(s, "/v1/control/reconfigure", R"({"spec": "dflash", "spec-max": 4})");
  CHECK(other);
  const json oj = json::parse(other->body);
  CHECK(oj.at("applied").empty());
  CHECK(oj.at("refused")[0].at("reason") == "--spec dflash needs a restart: this server switches between mtp and off");
  CHECK(oj.at("refused")[1].at("reason") == "--spec-max 4: this server's mtp runs K 1..3; a larger K needs a restart");
  s.stop();
  std::printf("spec: mtp -> off -> mtp (auto) through the adapter, K 3 -> 2, every reply the same bytes; restart "
              "flags, unknown keys and another proposer refused with their reasons\n");
}

// system_fingerprint: every reply carries it, two servers of the same setup give the same string, a switched proposer
// another one, and switched back the started one again (the change names --spec auto as mtp); a server without a setup
// gives none.
void fingerprint() {
  const auto of = [](server::Server& s) {
    const auto r = post(s, "/v1/completions", json{{"model", "mock-model"}, {"prompt", "one"}, {"max_tokens", 2}}.dump());
    CHECK(r);
    CHECK_EQ(r->status, 200);
    const json j = json::parse(r->body);
    return j.contains("system_fingerprint") ? j.at("system_fingerprint").get<std::string>() : std::string();
  };
  const auto serve = [](MockTok& tok, MockTemplate& tmpl, MockEngine& engine, EngineSlots& slots, bool setup) {
    engine.script = tok.encode("w1 w2 w3 w4");
    engine.mtp = 3;
    server::Options o = base();
    o.mtp_auto = true;
    o.mtp_adaptive.max_k = 3;
    o.parallel_desc = "1 card";
    if (setup) o.fingerprint_setup = {{"export", "0123"}, {"spec", "auto"}, {"spec-max", ""}, {"kv-cache", ""}};
    cli::InPlace in;
    in.spec = "mtp";
    in.spec_auto = true;
    in.spec_max = 3;
    in.set_proposer = [&engine](uint32_t k, bool on) { engine.mtp = on ? k : 0; };
    o.reconfigure = cli::reconfigure<Flags>(in, o);
    return std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, o, &slots);
  };
  MockTok tok;
  MockTemplate tmpl;
  MockEngine e1, e2, e3;
  EngineSlots s1(e1), s2(e2), s3(e3);
  auto a = serve(tok, tmpl, e1, s1, true), b = serve(tok, tmpl, e2, s2, true), none = serve(tok, tmpl, e3, s3, false);
  CHECK(a->start() && b->start() && none->start());
  const std::string started = of(*a);
  CHECK(started.starts_with("b70-"));
  CHECK(of(*a) == started);
  CHECK(of(*b) == started);
  CHECK(of(*none).empty());
  CHECK(post(*a, "/v1/control/reconfigure", R"({"spec": "off"})"));
  const std::string off = of(*a);
  CHECK(!off.empty() && off != started);
  CHECK(post(*a, "/v1/control/reconfigure", R"({"spec": "auto"})"));
  CHECK(of(*a) == started);
  a->stop();
  b->stop();
  none->stop();
  // the export's digest: config.json and the weights index; another index another digest, no config.json none
  const auto dir = std::filesystem::temp_directory_path() / ("fingerprint_test_" + std::to_string(::getpid()));
  std::filesystem::create_directories(dir);
  std::ofstream(dir / "config.json") << R"({"model_type": "qwen4_moe"})";
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map": {"a": "model-1.safetensors"}})";
  const std::string d1 = server::export_digest(dir.string());
  CHECK_EQ(d1.size(), size_t(64));
  CHECK(server::export_digest(dir.string()) == d1);
  std::ofstream(dir / "model.safetensors.index.json") << R"({"weight_map": {"a": "model-2.safetensors"}})";
  CHECK(server::export_digest(dir.string()) != d1);
  std::filesystem::remove(dir / "config.json");
  CHECK(server::export_digest(dir.string()).empty());
  std::filesystem::remove_all(dir);
  std::printf("system_fingerprint: %s on both servers of one setup, another with the proposer off, the started one "
              "back on; none without a setup\n", started.c_str());
}

// Inkling 2 Mini's in-place switch as b70-serve sets it (serve_inkling): its drafter is the started proposer
// under the name auto (on) / off, K 1..7; --host-experts refused with its reason (every expert is on the card).
void switch_spec_inkling() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
  engine.mtp = 7;
  engine.bursts = {4, 1, 3};
  server::Options o = base();
  o.mtp_auto = true;
  o.mtp_adaptive.max_k = 7;
  o.mtp_adaptive.cost = server::MtpCost::inkling_dspark();
  cli::InPlace in;
  in.spec = "auto";
  in.spec_auto = true;
  in.spec_max = 7;
  in.host_experts_why = "Inkling 2 Mini keeps every expert on the card";
  in.set_proposer = [&](uint32_t k, bool on) { engine.mtp = on ? k : 0; };
  o.reconfigure = cli::reconfigure<Flags>(in, o);
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl, engine}, o, &s_slots);
  CHECK(s.start());
  const std::string drafted = complete(s);
  const auto r = post(s, "/v1/control/reconfigure", R"({"spec": "off", "host-experts": "cpu"})");
  CHECK(r);
  const json j = json::parse(r->body);
  CHECK(j.at("applied")[0] == (json{{"setting", "spec"}, {"from", "auto"}, {"to", "off"}}));
  CHECK(j.at("refused")[0] == (json{{"setting", "host-experts"}, {"reason", "Inkling 2 Mini keeps every expert on the card"}}));
  CHECK_EQ(engine.mtp, 0U);
  CHECK(complete(s) == drafted);
  const auto back = post(s, "/v1/control/reconfigure", R"({"spec": "auto", "spec-max": 5})");
  CHECK(back);
  CHECK_EQ(json::parse(back->body).at("applied").size(), size_t(2));
  CHECK_EQ(engine.mtp, 5U);
  CHECK(complete(s) == drafted);
  const auto mtp = post(s, "/v1/control/reconfigure", R"({"spec": "mtp"})");
  CHECK(mtp);
  CHECK(json::parse(mtp->body).at("refused")[0].at("reason") ==
        "--spec mtp needs a restart: this server switches between auto and off");
  s.stop();
  std::printf("Inkling: the drafter auto -> off -> auto at K 5, every reply the same bytes; --host-experts and another "
              "proposer refused with their reasons\n");
}

void reset_to_load() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl, engine}, base(), &s_slots);
  CHECK(s.start());
  const std::string first = complete(s);
  const auto r = post(s, "/v1/control/reset", "");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  CHECK_EQ(engine.load_resets, size_t(1));
  CHECK(complete(s) == first);
  engine.step_ms = 40;   // a request of 12 steps runs ~0.5 s
  std::thread running([&] { (void)complete(s); });
  while (engine.active.load() == 0) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  const auto busy = post(s, "/v1/control/reset", "");
  CHECK(busy);
  CHECK_EQ(busy->status, 409);
  CHECK(busy->body.find("a request is running") != std::string::npos);
  running.join();
  CHECK_EQ(engine.load_resets, size_t(1));
  s.stop();
  std::printf("reset: the engine's reset_to_load, the next reply the same bytes; refused (409) while a request runs\n");
}

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

// The prompt chunks (one per "prefill s:n" entry) the engine saw from event `from` on.
std::vector<uint32_t> chunks(const MockBatchEngine& e, size_t from) {
  std::vector<uint32_t> out;
  for (size_t i = from; i < e.events.size(); ++i) {
    const std::string& ev = e.events[i];
    if (!ev.starts_with("prefill ")) continue;
    for (size_t at = ev.find(':'); at != std::string::npos; at = ev.find(':', at + 1))
      out.push_back(uint32_t(std::stoul(ev.substr(at + 1))));
  }
  return out;
}

// The engine's last calls were every slot's reset (its reset_to_load), the scheduler started again idle.
bool ends_as_loaded(const MockBatchEngine& e) {
  const size_t n = e.events.size();
  return n >= 2 && e.events[n - 2] == "reset 0 @0" && e.events[n - 1] == "reset 1 @0";
}

json reconfigure(server::Server& s, const std::string& body) {
  const auto r = post(s, "/v1/control/reconfigure", body);
  CHECK(r);
  CHECK_EQ(r->status, 200);
  return json::parse(r->body);
}

// A server of several requests as b70-serve's one card with slots: two slots, a 256-row prompt pass, MTP K 3, a 1 GiB
// prefix cache.
void several_requests() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine first;   // the serial view (its properties only)
  MockBatchEngine eng(2, 2048);
  eng.pass = 256;
  eng.spec = 3;
  MallocAlloc alloc;
  server::Options o = base();
  o.mtp_auto = true;
  o.mtp_adaptive.max_k = 3;
  o.prefix_cache_bytes = size_t(1) << 30;
  o.prefix_alloc = &alloc;
  cli::InPlace in;
  in.spec = "mtp";
  in.spec_max = 3;
  in.host_experts_why = "it is for another model";
  in.set_proposer = [&](uint32_t k, bool on) { eng.spec = on ? k : 0; };
  o.reconfigure = cli::reconfigure<Flags>(in, o);
  server::Server s({tok, tmpl, first}, o, &eng);
  CHECK(s.start());
  std::string prompt;
  for (int i = 0; i < 600; ++i) prompt += "w" + std::to_string(i % 40) + " ";
  const std::string drafted = complete(s, prompt);
  for (uint32_t n : chunks(eng, 0)) CHECK(n <= 256U);

  // the turn: a running request finishes first (no step after the reply), the next one waits for the switch
  eng.step_us = 20000;
  const uint64_t steps_before = eng.steps.load();
  std::thread running([&] { CHECK(complete(s, prompt) == drafted); });
  while (eng.steps.load() == steps_before) std::this_thread::sleep_for(std::chrono::milliseconds(2));
  const json j = reconfigure(s, R"({"spec": "off", "prefill-chunk": 64, "spec-fixed-k": true, "prefix-cache-gb": 0,
                                    "max-num-seqs": 4, "prefill-backend": "l0-int8"})");
  const uint64_t steps_at_reply = eng.steps.load();
  running.join();
  CHECK_EQ(eng.steps.load(), steps_at_reply);
  eng.step_us = 0;
  CHECK_EQ(j.at("applied").size(), size_t(4));
  CHECK(j.at("applied")[0] == (json{{"setting", "spec"}, {"from", "mtp"}, {"to", "off"}}));
  CHECK(j.at("applied")[1] == (json{{"setting", "prefix-cache-gb"}, {"from", "1"}, {"to", "0"}}));
  CHECK(j.at("applied")[2] == (json{{"setting", "prefill-chunk"}, {"from", "auto"}, {"to", "64"}}));
  CHECK(j.at("applied")[3] == (json{{"setting", "spec-fixed-k"}, {"from", "off"}, {"to", "on"}}));
  CHECK_EQ(j.at("refused").size(), size_t(2));
  CHECK(j.at("refused")[0].at("reason") == "needs a restart: it changes the memory plan");
  CHECK(j.at("refused")[1].at("setting") == "prefill-backend");
  CHECK_EQ(eng.spec, 0U);
  CHECK(ends_as_loaded(eng));
  const size_t after = eng.events.size();
  CHECK(complete(s, prompt) == drafted);
  const std::vector<uint32_t> narrow = chunks(eng, after);
  CHECK(narrow.size() >= 10U);
  for (uint32_t n : narrow) CHECK(n <= 64U);
  for (size_t i = after; i < eng.events.size(); ++i) CHECK(!eng.events[i].starts_with("spec"));   // off: plain steps

  // back on, K fixed at 3 every iteration
  const json on = reconfigure(s, R"({"spec": "mtp", "prefill-chunk": "auto"})");
  CHECK_EQ(on.at("applied").size(), size_t(2));
  CHECK_EQ(eng.spec, 3U);
  const size_t spec_from = eng.events.size();
  CHECK(complete(s, prompt) == drafted);
  size_t spec_steps = 0, full = 0;   // every iteration drafts 3 (but where the request's end cuts it)
  for (size_t i = spec_from; i < eng.events.size(); ++i)
    if (eng.events[i].starts_with("spec ")) {
      ++spec_steps;
      full += eng.events[i].ends_with(":3");
    }
  CHECK(spec_steps > 0U);
  CHECK(full + 1 >= spec_steps);
  for (uint32_t n : chunks(eng, spec_from)) CHECK(n > 64U || n == 600 % 256);

  const json bad = reconfigure(s, R"({"prefill-chunk": 100, "prefix-cache-gb": 2, "spec-fixed-k": "maybe"})");
  CHECK(bad.at("applied").empty());
  std::vector<std::string> why;
  for (const json& x : bad.at("refused")) why.push_back(x.at("setting").get<std::string>() + ": " + x.at("reason").get<std::string>());
  CHECK_EQ(why.size(), size_t(3));
  CHECK(why[0] == "prefix-cache-gb: this server set aside 1 GiB of pinned host memory at startup; a larger cache needs a "
                  "restart");
  CHECK(why[1] == "prefill-chunk: --prefill-chunk 100: a multiple of 64 up to the 256 rows the engine planned");
  CHECK(why[2] == "spec-fixed-k: expects true or false (on / off)");

  (void)complete(s, prompt);
  CHECK(!ends_as_loaded(eng));
  const auto r = post(s, "/v1/control/reset", "");
  CHECK(r);
  CHECK_EQ(r->status, 200);
  CHECK(ends_as_loaded(eng));
  CHECK(complete(s, prompt) == drafted);
  s.stop();

  // the width at startup: refused unless a multiple of 64 within the pass
  server::Options wide = base();
  wide.prefill_chunk = 512;
  bool threw = false;
  try {
    server::Server w({tok, tmpl, first}, wide, &eng);
  } catch (const std::invalid_argument& e) {
    threw = std::string(e.what()).find("up to the 256 rows") != std::string::npos;
  }
  CHECK(threw);
  std::printf("several requests: spec mtp -> off -> mtp, prompt chunks 256 -> 64 -> 256, K fixed at 3, the prefix "
              "cache 1 -> 0 GiB, after the running request and with every slot as loaded, every reply the same bytes; "
              "reset; restart keys and bad values refused\n");
}

// A server of one request switches the prompt-chunk width and --spec-fixed-k in place as one of several does;
// --prefill-chunk at startup within the engine's plan is accepted; the prefix cache's size switches within what it
// started with.
void one_request_own_keys() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  engine.script = tok.encode("w1 w2 w3 w4 w5 w6 w7 w8 w9 w10 w11 w12");
  cli::InPlace in;
  in.set_proposer = [](uint32_t, bool) {};
  server::Options o = base();
  o.reconfigure = cli::reconfigure<Flags>(in, o);
  EngineSlots s_slots(engine);
  server::Server s({tok, tmpl, engine}, o, &s_slots);
  CHECK(s.start());
  const json j = reconfigure(s, R"({"prefill-chunk": 64, "spec-fixed-k": true, "prefix-cache-gb": 4})");
  CHECK_EQ(j.at("applied").size(), size_t(2));
  CHECK(j.at("applied")[0] == (json{{"setting", "prefill-chunk"}, {"from", "auto"}, {"to", "64"}}));
  CHECK(j.at("applied")[1].at("setting") == "spec-fixed-k");
  CHECK_EQ(j.at("refused").size(), size_t(1));
  CHECK(j.at("refused")[0].at("reason") == "this server started with the prefix cache off and set aside no pinned host "
                                           "memory for it; a cache needs a restart");
  s.stop();
  server::Options chunked = base();
  chunked.prefill_chunk = 256;
  EngineSlots c_slots(engine);
  server::Server c({tok, tmpl, engine}, chunked, &c_slots);   // within the engine's plan: no refusal
  std::printf("one request: prefill-chunk and spec-fixed-k switched in place, --prefill-chunk accepted at startup, a "
              "prefix cache larger than the started one refused\n");
}

// The disk tier's cap switches in place (the cache is rebuilt over the same directory, as for prefix-cache-gb); a
// server started without the tier refuses the key.
void disk_cap() {
  MockTok tok;
  MockTemplate tmpl;
  MockEngine first;
  MockBatchEngine eng(2, 2048);
  eng.pass = 256;
  eng.spec = 3;
  cli::InPlace in;
  in.spec = "mtp";
  in.spec_max = 3;
  in.host_experts_why = "it is for another model";
  in.set_proposer = [&](uint32_t k, bool on) { eng.spec = on ? k : 0; };
  MallocAlloc alloc;
  const char* tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/reconfigure_disk.XXXXXX";
  CHECK(::mkdtemp(dir.data()) != nullptr);
  server::Options o = base();
  o.mtp_auto = true;
  o.mtp_adaptive.max_k = 3;
  o.prefix_cache_bytes = size_t(1) << 30;
  o.prefix_alloc = &alloc;
  o.prefix_disk.dir = dir;
  o.prefix_disk.cap_bytes = size_t(4) << 30;
  o.prefix_disk.model = "mock";
  o.reconfigure = cli::reconfigure<Flags>(in, o);
  {
    server::Server s({tok, tmpl, first}, o, &eng);
    CHECK(s.start());
    const json j = reconfigure(s, R"({"prefix-cache-disk-gb": 2})");
    CHECK_EQ(j.at("applied").size(), size_t(1));
    CHECK(j.at("applied")[0] == (json{{"setting", "prefix-cache-disk-gb"}, {"from", "4"}, {"to", "2"}}));
    const json back = reconfigure(s, R"({"prefix-cache-disk-gb": "auto"})");
    CHECK(back.at("applied")[0] == (json{{"setting", "prefix-cache-disk-gb"}, {"from", "2"}, {"to", "4"}}));
    const json bad = reconfigure(s, R"({"prefix-cache-disk-gb": 0})");
    CHECK(bad.at("applied").empty());
    CHECK(bad.at("refused")[0].at("reason") == "expects auto or a whole number of GiB above 0, as on the command line");
    s.stop();
  }   // its writer and pruner finish before the directory goes
  std::filesystem::remove_all(dir);
  server::Options without = base();
  without.mtp_auto = true;
  without.mtp_adaptive.max_k = 3;
  without.prefix_cache_bytes = size_t(1) << 30;
  without.prefix_alloc = &alloc;
  MockBatchEngine other(2, 2048);
  without.reconfigure = cli::reconfigure<Flags>(in, without);
  server::Server n({tok, tmpl, first}, without, &other);
  CHECK(n.start());
  const json off = reconfigure(n, R"({"prefix-cache-disk-gb": 2})");
  CHECK(off.at("refused")[0].at("reason") ==
        "this server started without --prefix-cache-disk; the disk tier needs a restart");
  n.stop();
  std::printf("disk cap: prefix-cache-disk-gb switches in place, refused without the tier or at 0\n");
}

// The disk tier's directory replaced by a file after the start: a reset (one request at a time) and a reconfigure
// (several) cannot start the tier again, keep the prefix cache in RAM, say so, and the next request is served.
void disk_gone() {
  MockTok tok;
  MockTemplate tmpl;
  StateMockEngine engine;   // a prefix cache needs an engine that saves and loads its state
  for (int i = 0; i < 24; ++i) engine.words.push_back(tok.id_of("w" + std::to_string(i)));
  MallocAlloc alloc;
  const char* tmp = std::getenv("TMPDIR");
  std::string dir = std::string(tmp && *tmp ? tmp : "/tmp") + "/reconfigure_gone.XXXXXX";
  CHECK(::mkdtemp(dir.data()) != nullptr);
  // The live server's writer may be renaming a file into the directory meanwhile: delete until it is gone.
  const auto gone = [&dir] {
    std::error_code renamed;
    while (std::filesystem::exists(dir)) std::filesystem::remove_all(dir, renamed);
    std::ofstream(dir) << "not a directory";
  };
  server::Options o = base();
  o.prefix_cache_bytes = size_t(1) << 30;
  o.prefix_alloc = &alloc;
  o.prefix_disk.dir = dir;
  o.prefix_disk.cap_bytes = size_t(4) << 30;
  o.prefix_disk.model = "mock";
  const std::string warning = "the disk tier did not start again";
  {
    EngineSlots s_slots(engine, /*hooked=*/true);
    server::Server s({tok, tmpl, engine}, o, &s_slots);
    CHECK(s.start());
    const std::string first = complete(s);
    gone();
    const auto r = post(s, "/v1/control/reset", "");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    CHECK(json::parse(r->body).at("warning").get<std::string>().starts_with(warning));
    CHECK(complete(s) == first);
    s.stop();
  }
  std::filesystem::remove_all(dir);
  CHECK(std::filesystem::create_directory(dir));
  MockEngine one;
  MockBatchEngine eng(2, 2048);
  cli::InPlace in;
  in.set_proposer = [](uint32_t, bool) {};
  o.reconfigure = cli::reconfigure<Flags>(in, o);
  {
    server::Server s({tok, tmpl, one}, o, &eng);
    CHECK(s.start());
    const std::string first = complete(s);
    gone();
    const json j = reconfigure(s, R"({"prefix-cache-disk-gb": 2})");
    CHECK_EQ(j.at("applied").size(), size_t(1));
    CHECK(j.at("warning").get<std::string>().starts_with(warning));
    CHECK(complete(s) == first);
    s.stop();
  }
  std::filesystem::remove_all(dir);
  std::printf("disk gone: a reset and a reconfigure keep the prefix cache in RAM, say so, and serve the next "
              "request\n");
}

}  // namespace

int main() {
  loopback();
  nothing_in_place();
  switch_spec();
  switch_spec_inkling();
  fingerprint();
  reset_to_load();
  several_requests();
  one_request_own_keys();
  disk_cap();
  disk_gone();
  return 0;
}
