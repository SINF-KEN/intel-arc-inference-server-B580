// host only: the server with prompt lookup inside MTP (`--spec auto` / `mtp`'s default) over a scripted
// MTP engine with lookup inside it (MockEngine::step_drafts_or_chosen; a greedy target whose output is the script).
//   - every response is byte-identical to the plain server's and to plain --spec mtp's (modulo `created`) across EOS,
//     a stop string, max_tokens inside an accepted run and a tool call - each inside a lookup run - and the engine
//     never ends past the plain server's position;
//   - the proposals are exactly what a fresh server::LookupInDFlash with no window over a fresh matcher proposes,
//     iteration by iteration (lookup entered, MTP iterations in between);
//   - the MTP iterations keep the per-step draft choice (step_chosen with the server's StepK) for greedy requests, and
//     a sampled request's MTP iterations run step_many (AdaptiveK's K);
//   - no repeat: every iteration is MTP's; the constructor's refusals; off, the engine is never asked.
#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/engine_slots.h"
#include "server/lookup_in_dflash.h"
#include "server/mock.h"
#include "server/normalise.h"
#include "server/prompt_lookup.h"
#include "server/server.h"
#include "server/session_record.h"

namespace {

using json = nlohmann::json;

enum class Mode { Off, Mtp, MtpLookup };
constexpr uint32_t kK = 3;

server::Options options(Mode m) {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  if (m != Mode::Off) {   // b70-serve's --spec mtp / auto: the per-step choice over the int8 head's costs
    o.mtp_auto = true;
    o.mtp_adaptive.max_k = kK;
    o.mtp_adaptive.cost = server::MtpCost::int8_head();
  }
  o.spec_mtp_lookup = m == Mode::MtpLookup;
  return o;
}

struct Fixture {
  explicit Fixture(Mode m, const std::function<void(MockEngine&)>& arm = {}) {
    if (m != Mode::Off) {
      engine.mtp = kK;
      engine.chooses = true;
      engine.mtp_lookup_on = true;
      engine.bursts = {3, 1, 4, 2};   // the scripted MTP acceptance
    }
    if (arm) arm(engine);
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, options(m), &slots);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  std::unique_ptr<server::Server> server;
};

std::string post(Fixture& f, const std::string& path, const json& body) {
  httplib::Client client("127.0.0.1", f.server->bound_port());
  std::string raw;
  const auto response = client.Post(path, httplib::Headers(), body.dump(), "application/json",
                                    [&raw](const char* d, size_t n) {
                                      raw.append(d, n);
                                      return true;
                                    },
                                    nullptr);
  CHECK(response);
  CHECK_EQ(response->status, 200);
  return normalise(raw, body.value("stream", false));
}

struct Run {
  std::string body;
  uint32_t pos = 0;
  size_t lookup_iterations = 0, mtp_iterations = 0, chosen_iterations = 0, lookup_drafts = 0;
};

// Replays the recorded iterations against a fresh policy (no window) over a fresh matcher (the prompt, then every
// pending id and kept draft): every proposal must be the policy's.
void check_proposals(const MockEngine& e) {
  server::PromptLookup m;
  m.append(e.last_prompt);
  server::LookupInDFlashOptions o;
  o.window = 0;
  o.max_k = kK;
  server::LookupInDFlash ref(o);
  size_t at = 0;
  for (size_t it = 0; it < e.proposals.size(); ++it) {
    CHECK_EQ(e.pendings[it], e.target(at));
    m.append(e.target(at));
    const std::vector<uint32_t>& d = e.proposals[it];
    CHECK(ref.propose(m) == d);
    const size_t kept = e.returned[it] - 1;
    if (!d.empty()) {
      size_t j = 0;
      while (j < d.size() && d[j] == e.target(at + 1 + j)) ++j;
      CHECK_EQ(kept, j);
      ref.observe(uint32_t(d.size()), uint32_t(kept));
    }
    for (size_t i = 1; i <= kept; ++i) m.append(e.target(at + i));
    at += kept + 1;
  }
}

template <class Script>
Run serve(Mode mode, const std::string& path, const json& body, Script script) {
  Fixture f(mode);
  f.engine.script = script(f.tok);
  Run r;
  r.body = post(f, path, body);
  r.pos = f.engine.pos();
  r.lookup_iterations = f.engine.lookup_iterations;
  r.mtp_iterations = f.engine.dflash_iterations;   // the engine's own iterations: MTP's here
  r.chosen_iterations = f.engine.chosen_iterations;
  for (const auto& d : f.engine.proposals) r.lookup_drafts += d.size();
  if (mode == Mode::MtpLookup) check_proposals(f.engine);
  return r;
}

json completion(const std::string& prompt, uint32_t max_tokens, bool stream, std::vector<std::string> stop = {}) {
  json b = {{"model", "mock-model"}, {"prompt", prompt}, {"max_tokens", max_tokens}, {"stream", stream}};
  if (!stop.empty()) b["stop"] = stop;
  if (stream) b["stream_options"] = {{"include_usage", true}};
  return b;
}

// 40 distinct words of a "file", then 30 words of other text.
std::string file_prompt() {
  std::string p;
  for (int i = 0; i < 40; ++i) p += "f" + std::to_string(i) + " ";
  for (int i = 0; i < 30; ++i) p += "o" + std::to_string(i) + " ";
  return p;
}

// The output re-emits the file's first `n` words (an edit's re-emitted file), then `tail`.
std::vector<uint32_t> reemit(MockTok& t, int n, const std::string& tail) {
  std::string text;
  for (int i = 0; i < n; ++i) text += "f" + std::to_string(i) + " ";
  return t.encode(text + tail);
}

template <class Script>
void same_as_plain(const char* what, const std::string& path, const json& body, Script script) {
  const Run off = serve(Mode::Off, path, body, script);
  const Run mtp = serve(Mode::Mtp, path, body, script);
  const Run lk = serve(Mode::MtpLookup, path, body, script);
  if (lk.body != off.body || mtp.body != off.body) {
    std::fprintf(stderr, "%s: differs\noff:        %s\nmtp:        %s\nmtp-lookup: %s\n", what, off.body.c_str(),
                 mtp.body.c_str(), lk.body.c_str());
    std::exit(1);
  }
  CHECK(lk.pos <= off.pos && mtp.pos <= off.pos);
  CHECK(lk.lookup_iterations > 0);   // the copy entered lookup
  CHECK(lk.mtp_iterations > 0);      // and the head drafted before (and after) it ...
  CHECK_EQ(lk.chosen_iterations, lk.mtp_iterations);   // ... with the per-step choice, every MTP iteration
  CHECK(mtp.chosen_iterations > 0 && mtp.lookup_iterations == 0);   // plain --spec mtp: no lookup
  std::printf("%s: identical to plain and to --spec mtp; %zu lookup iterations (%zu drafts), %zu MTP (all per-step "
              "chosen), pos %u\n",
              what, lk.lookup_iterations, lk.lookup_drafts, lk.mtp_iterations, lk.pos);
}

void equality_cases() {
  const std::string p = file_prompt();
  const auto then_eos = [](MockTok& t) {
    std::vector<uint32_t> s = reemit(t, 30, "new tail words here");
    s.push_back(248046);
    return s;
  };
  same_as_plain("re-emit then EOS", "/v1/completions", completion(p, 80, false), then_eos);
  same_as_plain("re-emit then EOS, streamed", "/v1/completions", completion(p, 80, true), then_eos);
  same_as_plain("max_tokens inside a lookup run", "/v1/completions", completion(p, 17, false), then_eos);
  same_as_plain("stop inside a lookup run", "/v1/completions", completion(p, 80, true, {"f20 f21"}), then_eos);
  const auto eos_mid = [](MockTok& t) {
    std::vector<uint32_t> s = reemit(t, 19, "");
    s.push_back(248046);
    for (uint32_t id : t.encode("f19 f20 f21")) s.push_back(id);
    return s;
  };
  same_as_plain("EOS inside a lookup run", "/v1/completions", completion(p, 80, false), eos_mid);
  const auto tool = [](MockTok& t) {
    std::vector<uint32_t> s = t.raw("<tool_call>\n<function=edit>\n<parameter=new>\n", 5);
    for (uint32_t id : reemit(t, 30, "")) s.push_back(id);
    for (uint32_t id : t.raw("\n</parameter>\n</function>\n</tool_call>", 5)) s.push_back(id);
    s.push_back(248046);
    return s;
  };
  json chat = {{"model", "mock-model"},
               {"messages", {{{"role", "user"}, {"content", p}}}},
               {"max_tokens", 120},
               {"stream", true},
               {"tools", {{{"type", "function"},
                           {"function", {{"name", "edit"}, {"parameters", {{"type", "object"}}}}}}}}};
  same_as_plain("chat tool call", "/v1/chat/completions", chat, tool);
}

// A sampled request: no per-step choice (greedy only) - its MTP iterations are step_many at AdaptiveK's K; lookup
// still enters on the copy (the mock target is the script whatever the sampling).
void sampled_uses_adaptive_k() {
  const auto then_eos = [](MockTok& t) {
    std::vector<uint32_t> s = reemit(t, 30, "new tail words here");
    s.push_back(248046);
    return s;
  };
  json b = completion(file_prompt(), 80, false);
  b["temperature"] = 0.7;
  b["seed"] = 1;
  const Run lk = serve(Mode::MtpLookup, "/v1/completions", b, then_eos);
  const Run off = serve(Mode::Off, "/v1/completions", b, then_eos);
  CHECK(lk.body == off.body);
  CHECK(lk.lookup_iterations > 0 && lk.mtp_iterations > 0);
  CHECK_EQ(lk.chosen_iterations, size_t(0));
  std::printf("sampled: %zu lookup iterations, %zu MTP iterations at AdaptiveK's K, none per-step chosen\n",
              lk.lookup_iterations, lk.mtp_iterations);
}

// No repeat of 8 ids: every iteration is the head's.
void no_repeat_is_mtp() {
  const auto fresh = [](MockTok& t) {
    std::vector<uint32_t> s = t.encode("n1 n2 n3 n4 n5 n6 n7 n8 n9 n10 n11 n12 n13 n14 o28 o29 x y z");
    s.push_back(248046);
    return s;
  };
  const Run lk = serve(Mode::MtpLookup, "/v1/completions", completion(file_prompt(), 40, false), fresh);
  const Run off = serve(Mode::Off, "/v1/completions", completion(file_prompt(), 40, false), fresh);
  CHECK(lk.body == off.body);
  CHECK_EQ(lk.lookup_iterations, size_t(0));
  CHECK_EQ(lk.chosen_iterations, lk.mtp_iterations);
  std::printf("no repeat: %zu MTP iterations, no lookup\n", lk.mtp_iterations);
}

// A prefix-aware target whose continuation depends on both the state and restored KV.
struct StoreEngine : StateMockEngine {
  size_t confirmed = 0;
  uint32_t mtp_k() override { return 3; }
  uint32_t lookup_wide_k() override { return 15; }
  bool mtp_lookup() override { return true; }
  std::vector<uint32_t> step_drafts_or_confirmed(const server::Sampling& s, uint32_t, const Proposer& propose,
                                                 const DraftChoice&, const LookupConfirm& confirm) override {
    auto drafts = propose(cur);
    std::this_thread::sleep_for(std::chrono::milliseconds(3));
    std::vector<uint32_t> out{step(s)};
    if (drafts.empty() && confirm.store_candidate) {
      auto d = confirm.store_candidate(15);
      // These are the mock head's two greedy drafts from the pending id.
      const uint32_t first = cur;
      const uint64_t saved_state = state;
      step(s);
      const uint32_t second = cur;
      --p;
      state = saved_state;
      cur = first;
      if (!d.empty() && d[0] == first && d[1] == second) {
        confirm.confirmed();
        ++confirmed;
        drafts = std::move(d);
      }
    }
    for (uint32_t id : drafts) {
      if (id != cur) break;
      out.push_back(step(s));
    }
    return out;
  }
  void truncate_to(uint32_t n) override {
    p = n;
    state = 0;
    for (uint32_t i = 0; i < p; ++i) state = mix(state, kv[i]);
    cur = next();
  }
};

struct StoreAlloc : server::HostAlloc {
  void* alloc(size_t bytes) override { return std::malloc(bytes); }
  void free(void* p, size_t) override { std::free(p); }
};

void store_keeps_ids_on_cold_and_prefix_hit() {
  auto base = (std::filesystem::temp_directory_path() / "mtp_lookup_store_test-XXXXXX").string();
  CHECK(mkdtemp(base.data()) != nullptr);
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  const std::string vocab = "ba4baead3835e2e8";
  const auto dir = server::SessionRecord::store_dir(vocab);
  MockTok tok;
  MockTemplate tmpl;
  StoreEngine engine;
  std::string prompt;
  for (int i = 0; i < 24; ++i) {
    prompt += "p" + std::to_string(i) + " ";
    engine.words.push_back(tok.id_of("w" + std::to_string(i)));
  }
  const json body = {{"model", "mock-model"}, {"messages", {{{"role", "user"}, {"content", prompt}}}},
                     {"max_tokens", 42}, {"return_token_ids", true}, {"temperature", 0.0}};
  auto o = options(Mode::MtpLookup);
  auto run = [&](server::Server& s) {
    httplib::Client c(o.host, s.bound_port());
    auto reply = c.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(reply && reply->status == 200);
    return json::parse(reply->body);
  };
  auto ids = [](const json& j) {
    return j.at("choices").at(0).at("token_ids").get<std::vector<uint32_t>>();
  };
  json plain;
  {
    EngineSlots without_slots(engine);
    server::Server without({tok, tmpl, engine}, o, &without_slots);
    CHECK(without.start());
    plain = run(without);
    CHECK_EQ(engine.confirmed, 0u);
  }
  {
    server::SessionRecord rec(vocab, "test");
    rec.record(plain.at("prompt_token_ids").get<std::vector<uint32_t>>(), ids(plain));
  }
  server::session_store_build(dir, 12, {});
  o.session_lookup = std::make_shared<server::SessionLookup>(vocab, server::SessionEncode{});
  StoreAlloc alloc;
  o.prefix_cache_bytes = 1 << 20;
  o.prefix_alloc = &alloc;
  {
    EngineSlots with_slots(engine, /*hooked=*/true);
    server::Server with({tok, tmpl, engine}, o, &with_slots);
    CHECK(with.start());
    const auto cold = run(with);
    const auto count = engine.confirmed;
    CHECK(count > 0);
    const auto hit = run(with);
    CHECK(engine.confirmed > count);
    CHECK(hit.at("usage").at("prompt_tokens_details").at("cached_tokens").get<uint32_t>() > 0);
    CHECK(ids(cold) == ids(plain));
    CHECK(ids(hit) == ids(cold));
  }
  o.session_lookup.reset();
  std::filesystem::remove_all(base);
}

void refusals() {
  MockTok tok;
  MockTemplate tmpl;
  const auto throws = [&](MockEngine& engine, const server::Options& o) {
    try {
      EngineSlots s_slots(engine);
      server::Server s({tok, tmpl, engine}, o, &s_slots);
    } catch (const std::invalid_argument&) {
      return true;
    }
    return false;
  };
  {
    MockEngine engine;   // MTP without lookup inside it
    engine.mtp = kK;
    CHECK(throws(engine, options(Mode::MtpLookup)));
  }
  {
    MockEngine engine;
    engine.mtp = kK;
    engine.mtp_lookup_on = true;
    engine.lookup_k = 3;
    server::Options o = options(Mode::MtpLookup);
    o.spec_lookup = true;
    CHECK(throws(engine, o));
  }
  // Off (spec_mtp_lookup unset, the test-only arm): the engine's lookup path is never asked.
  Fixture f(Mode::Mtp);
  f.engine.script = tok.encode("a b c");
  (void)post(f, "/v1/completions", completion("a b c a b", 3, false));
  CHECK(f.engine.proposals.empty());
  std::printf("refusals and plain --spec mtp: ok\n");
}

// The engine's prices and bar decide between its head's round and a lookup verify, the ids the same: a verify at the
// head's price takes the copy, one far dearer never runs, one 2.5 times as dear runs once the head's drafts keep failing;
// and a bar longer than the copy leaves every round to the head.
void priced() {
  const json body = completion(file_prompt(), 60, false);
  const auto script = [](MockTok& t) { return reemit(t, 40, "x y z"); };
  const std::string plain = serve(Mode::Off, "/v1/completions", body, script).body;
  const auto lookups = [&](double verify, std::vector<uint32_t> bursts, uint32_t first_match = 0) {
    Fixture f(Mode::MtpLookup, [&](MockEngine& e) {
      e.head_price = 1;
      e.verify_price = verify;
      e.bursts = std::move(bursts);
      e.first_match = first_match;
    });
    f.engine.script = script(f.tok);
    CHECK(post(f, "/v1/completions", body) == plain);
    return f.engine.lookup_iterations;
  };
  const size_t even = lookups(1, {4}), dear = lookups(100, {4}), failing = lookups(2.5, {1}), barred = lookups(1, {4}, 64);
  CHECK(even > 0);
  CHECK_EQ(dear, size_t(0));
  CHECK(failing > 0);
  CHECK_EQ(lookups(2.5, {4}), size_t(0));
  CHECK_EQ(barred, size_t(0));
  std::printf("prices: %zu lookup verifies at the head's price, none at 100 times it, %zu at 2.5 times beside a failing "
              "head and none beside a good one; none under a bar of 64 ids\n", even, failing);
}

}  // namespace

int main() {
  priced();
  equality_cases();
  sampled_uses_adaptive_k();
  no_repeat_is_mtp();
  refusals();
  store_keeps_ids_on_cold_and_prefix_hit();
  std::printf("mtp_lookup_server_test: ok\n");
  return 0;
}
