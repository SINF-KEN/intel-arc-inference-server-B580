// tool_choice without a grammar (server/chat_format.h ToolOpener, Sampling::banned), host only:
//   1. each format's opener: the text written where the answer starts - after the reasoning's close and what the
//      template writes after it, or before the first id with no reasoning - and the format's own parser reading the
//      forced text and the model's arguments as a call to the forced name (Qwen / Qwen3.8, Qwen4, Kolibri, Inkling);
//   2. a banned id is never drawn, greedy or sampled, and the candidate rows are not used while one is banned;
//   3. tool_choice as both APIs send it, and the refusals;
//   4. the server over the mock engine, one request (plain and speculative) and the scheduler: the forced ids land
//      right after the reasoning's end (or first, with thinking off), the reply holds the forced call; none bans the
//      call opener on the request's sampling; on an engine that redraws banned ids the greedy request keeps the device
//      path and its drafter, a run is cut just before the banned id and the masked argmax takes its place;
//   5. a call the thinking ends in, never closed, on the scheduler: a call with auto, reasoning with none.
#include <algorithm>
#include <cstdio>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/anthropic.h"
#include "server/chat_format.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"
#include "server/spec_accept.h"
#include "server/toolcall_inkling2.h"
#include "server/toolcall_kolibri.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using server::ChatFormat;
using server::ToolOpener;

const json kTools = json::array({{{"type", "function"},
                                  {"function", {{"name", "get_weather"},
                                                {"parameters", {{"type", "object"},
                                                                {"properties", {{"city", {{"type", "string"}}}}}}}}}},
                                 {{"type", "function"}, {"function", {{"name", "get_time"}, {"parameters", {{"type", "object"}}}}}}});

// The opener fed `pieces` one by one; the text it writes once it is due (empty: never due).
std::string opened(ToolOpener& o, const std::vector<std::string>& pieces) {
  for (const std::string& p : pieces) {
    if (o.due()) break;
    o.push(p);
  }
  return o.due() ? o.take() : "";
}

void check_one_call(const server::ParsedOutput& p, const std::string& name) {
  CHECK_EQ(p.tool_calls.size(), size_t(1));
  CHECK_EQ(p.tool_calls[0].name, name);
  CHECK_EQ(p.tool_calls[0].arguments, ojson({{"city", "Paris"}}));
}

// ---- 1. the openers ----

void qwen() {
  const ChatFormat f;
  const std::string prompt = "<|im_start|>assistant\n<think>\n";
  ToolOpener named(f, prompt, "get_weather");
  CHECK(!named.due());
  const std::string text = opened(named, {"Plan", " it.", "\n", "</think>"});
  CHECK_EQ(text, std::string("\n\n<tool_call>\n<function=get_weather>\n"));
  CHECK(!named.due());
  const std::string out = "Plan it.\n</think>" + text + "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
  const server::ParsedOutput p = server::parse_output(out, true, kTools);
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  CHECK(p.content.empty());
  check_one_call(p, "get_weather");
  // the model wrote the template's newlines with the close: only the call is left
  ToolOpener any(f, prompt, "");
  CHECK_EQ(opened(any, {"x", "</think>\n\n"}), std::string("<tool_call>\n"));
  // thinking off: before the first id
  ToolOpener off(f, "<|im_start|>assistant\n<think>\n\n</think>\n\n", "get_time");
  CHECK(off.due());
  CHECK_EQ(off.take(), std::string("<tool_call>\n<function=get_time>\n"));
  CHECK(any.banned().empty());
  std::printf("qwen: the call after </think> and its newlines, the parser reads get_weather; thinking off: first\n");
}

void qwen4() {
  const ChatFormat f = ChatFormat::qwen4();
  const std::string prompt = "<|im_start|>assistant\n<think>";
  ToolOpener named(f, prompt, "get_weather");
  const std::string text = opened(named, {"Plan it.", "</think>"});
  CHECK_EQ(text, std::string("<tool_call>\n<function=get_weather>\n"));   // the encoder writes nothing between
  const auto parser = server::make_output_parser(f, prompt, json::object(), kTools);
  const server::ParsedOutput p = server::fold_output(
      *parser, "Plan it.</think>" + text + "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>");
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  check_one_call(p, "get_weather");
  ToolOpener off(f, "<|im_start|>assistant\n<think></think>", "");
  CHECK(off.due());
  CHECK_EQ(off.take(), std::string("<tool_call>\n"));
  std::printf("qwen4: the call right after </think>; effort off: first\n");
}

void kolibri() {
  const ChatFormat f = ChatFormat::kolibri();
  const std::string prompt = "<|im_start|>assistant\n";
  ToolOpener named(f, prompt, "get_weather");
  CHECK(!named.due());
  const std::string text = opened(named, {"<th", "ink>\n", "Plan it.", "\n</think>"});
  CHECK_EQ(text, std::string("\n\n<tool_call>\n{\"name\": \"get_weather\", \"arguments\":"));
  const server::ParsedOutput p =
      server::parse_output_kolibri("<think>\nPlan it.\n</think>" + text + " {\"city\": \"Paris\"}}\n</tool_call>", kTools);
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  check_one_call(p, "get_weather");
  // the model answers without reasoning: the call follows what it wrote
  ToolOpener skip(f, prompt, "");
  CHECK_EQ(opened(skip, {"\n", "Sure"}), std::string("<tool_call>\n"));
  ToolOpener off(f, "<|im_start|>assistant\n<think>\n\n</think>\n\n", "");
  CHECK(off.due());
  std::printf("kolibri: the call after the model's own reasoning; without one, after its first word\n");
}

void inkling() {
  const ChatFormat f = ChatFormat::inkling();
  const std::string prompt = "<|message_user|><|content_text|>hi<|end_message|>";
  ToolOpener named(f, prompt, "get_weather");
  const std::string text =
      opened(named, {"<|message_model|>", "<|content_thinking|>", "Plan it.", "<|end_message|>"});
  CHECK_EQ(text, std::string("<|message_model|>get_weather<|content_invoke_tool_json|>{\"name\":\"get_weather\",\"args\":"));
  const std::string out = "<|message_model|><|content_thinking|>Plan it.<|end_message|>" + text + "{\"city\":\"Paris\"}}<|end_message|>";
  const server::ParsedOutput p = server::parse_output_inkling2(out, kTools);
  CHECK_EQ(p.reasoning, std::string("Plan it."));
  CHECK(p.content.empty());
  check_one_call(p, "get_weather");
  // thinking off: the prompt's open text block is closed empty first
  const std::string off_prompt = prompt + "<|message_model|><|content_text|>";
  ToolOpener off(f, off_prompt, "get_weather");
  CHECK(off.due());
  const std::string off_text = off.take();
  CHECK_EQ(off_text, "<|end_message|>" + text);
  const auto parser = server::make_output_parser(f, off_prompt, json::object(), kTools);
  const server::ParsedOutput q = server::fold_output(*parser, off_text + "{\"city\":\"Paris\"}}<|end_message|>");
  CHECK(q.content.empty());
  check_one_call(q, "get_weather");
  // required: the block header, the markers of every block but a call banned from there on
  ToolOpener any(f, prompt, "");
  CHECK_EQ(opened(any, {"<|message_model|>", "<|content_text|>"}), std::string("<|end_message|><|message_model|>"));
  CHECK_EQ(any.banned().size(), size_t(4));
  CHECK(std::ranges::find(any.banned(), std::string("<|content_text|>")) != any.banned().end());
  CHECK(server::tool_call_markers(f) == std::vector<std::string>{"<|content_invoke_tool_json|>"});
  CHECK(server::tool_call_markers(ChatFormat{}) == std::vector<std::string>{"<tool_call>"});
  std::printf("inkling: the call block after the thinking block; thinking off: the text block closed first\n");
}

// ---- 2. the ban ----

void banned_never_drawn() {
  std::vector<float> row(64, 0.0f);
  row[7] = 9.0f;   // the leader
  row[3] = 5.0f;
  const std::vector<uint32_t> ban{7};
  server::Sampling greedy;
  greedy.ban(ban);
  CHECK(!greedy.greedy);
  CHECK_EQ(greedy.top_k, 1u);
  CHECK(!server::top_rows_exact(greedy, 64));
  const server::FilteredProbs g = server::filter_probs(row.data(), uint32_t(row.size()), greedy);
  CHECK(g.ids == std::vector<uint32_t>{3});
  server::Sampling sampled;
  sampled.greedy = false;
  sampled.top_k = 0;
  sampled.top_p = 1.0f;
  sampled.ban(ban);
  CHECK(!sampled.greedy);
  CHECK_EQ(sampled.top_k, 0u);
  const server::FilteredProbs s = server::filter_probs(row.data(), uint32_t(row.size()), sampled);
  CHECK_EQ(s.prob(7), 0.0);
  for (uint32_t at = 0; at < 200; ++at) CHECK(server::draw(s, server::Noise{1234, at}) != 7);
  std::printf("ban: the leader is never drawn (greedy takes the next, 200 sampled draws miss it)\n");
}

// ---- 3. parsing ----

template <typename F>
void expect_refused(F parse, const std::string& want) {
  try {
    parse();
    CHECK(false);
  } catch (const server::BadRequest& e) {
    if (std::string(e.what()).find(want) == std::string::npos) std::fprintf(stderr, "refused: %s\n", e.what());
    CHECK(std::string(e.what()).find(want) != std::string::npos);
  }
}

void parsing() {
  using C = server::Request::ToolChoice;
  const auto openai = [](json choice, json tools = kTools) {
    json body = {{"messages", json::array({{{"role", "user"}, {"content", "hi"}}})}, {"tools", tools}};
    if (!choice.is_null()) body["tool_choice"] = choice;
    return server::parse_request(body.dump(), true);
  };
  CHECK(openai(nullptr).tool_choice == C::Auto);
  CHECK(openai("auto").tool_choice == C::Auto);
  CHECK(openai("none").tool_choice == C::None);
  CHECK_EQ(openai("none").tools.size(), size_t(2));   // the tools stay in the prompt
  CHECK(openai("required").tool_choice == C::Required);
  const server::Request named = openai({{"type", "function"}, {"function", {{"name", "get_time"}}}});
  CHECK(named.tool_choice == C::Named);
  CHECK_EQ(named.tool_choice_name, std::string("get_time"));
  expect_refused([&] { openai({{"type", "function"}, {"function", {{"name", "nope"}}}}); }, "not in tools");
  expect_refused([&] { openai("required", nullptr); }, "tools is empty");
  expect_refused([&] { openai("sometimes"); }, "tool_choice must be");

  const auto messages = [](json choice) {
    json body = {{"max_tokens", 64},
                 {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                 {"tools", json::array({{{"name", "get_weather"}, {"input_schema", {{"type", "object"}}}}})}};
    if (!choice.is_null()) body["tool_choice"] = choice;
    return server::parse_messages(body.dump(), server::Sampling{}, nullptr);
  };
  CHECK(messages({{"type", "auto"}}).tool_choice == C::Auto);
  CHECK(messages({{"type", "any"}}).tool_choice == C::Required);
  CHECK(messages({{"type", "none"}}).tool_choice == C::None);
  CHECK_EQ(messages({{"type", "none"}}).tools.size(), size_t(1));
  const server::Request tool = messages({{"type", "tool"}, {"name", "get_weather"}, {"disable_parallel_tool_use", true}});
  CHECK(tool.tool_choice == C::Named);
  CHECK_EQ(tool.tool_choice_name, std::string("get_weather"));
  expect_refused([&] { messages({{"type", "tool"}, {"name", "get_time"}}); }, "not in tools");
  expect_refused([&] { messages({{"type", "tool"}}); }, "needs a string name");
  expect_refused([&] { messages({{"type", "maybe"}}); }, "auto, any, tool or none");
  std::printf("parsing: both APIs' forms; a name not in tools, a forced call with no tools and unknown forms refused\n");
}

// ---- 4. the server ----

// Every text encodes to one id a byte (scripted text decodes byte-exact), the same ids for the same text.
struct ExactTok : MockTok {
  std::map<std::string, std::vector<uint32_t>, std::less<>> cache;
  std::vector<uint32_t> encode(std::string_view text) override {
    std::lock_guard<std::recursive_mutex> lock(mu);
    auto it = cache.find(text);
    if (it == cache.end()) it = cache.emplace(std::string(text), raw(std::string(text), 1)).first;
    return it->second;
  }
};

// The sampling of the engine's last step, kept.
struct SeeingEngine : MockEngine {
  std::vector<uint32_t> banned;
  bool greedy = true;
  uint32_t step(const server::Sampling& s) override {
    banned = s.banned ? *s.banned : std::vector<uint32_t>{};
    greedy = s.greedy;
    return MockEngine::step(s);
  }
};

template <typename Tok>
struct Fixture {
  // `spec`: the engine's K, read when the server starts
  // `cache`: the batched engine redraws banned ids and keeps head images, behind a prefix cache
  explicit Fixture(bool batched = false, uint32_t spec = 0, bool cache = false) : eng(2, 2048) {
    tmpl.think_tag = true;
    eng.spec = engine.mtp = spec;
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "mock-model";
    o.eos_ids = {248046};
    if (cache) {
      eng.redraws = eng.heads = true;
      o.prefix_cache_bytes = size_t(1) << 24;
      o.prefix_alloc = &alloc;
    }
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, engine}, std::move(o),
                                              batched ? static_cast<server::BatchEngineIface*>(&eng) : &slots);
    CHECK(server->start());
  }
  ~Fixture() { server->stop(); }
  json post(const std::string& path, json body) {
    httplib::Client client("127.0.0.1", server->bound_port());
    client.set_read_timeout(60);
    const auto r = client.Post(path, body.dump(), "application/json");
    CHECK(r);
    if (r->status != 200) std::fprintf(stderr, "%s\n", r->body.c_str());
    CHECK_EQ(r->status, 200);
    return json::parse(r->body);
  }
  Tok tok;
  MockTemplate tmpl;
  SeeingEngine engine;
  EngineSlots slots{engine};
  MockBatchEngine eng;
  struct : server::HostAlloc {
    void* alloc(size_t n) override { return std::malloc(n); }
    void free(void* p, size_t) override { std::free(p); }
  } alloc;
  std::unique_ptr<server::Server> server;
};

const std::string kArgs = "<parameter=city>\nParis\n</parameter>\n</function>\n</tool_call>";
const json kHi = json::array({{{"role", "user"}, {"content", "hi there"}}});

std::vector<uint32_t> cat(std::vector<uint32_t> a, const std::vector<uint32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

json chat_body(json choice, bool think = true) {
  json body = {{"messages", kHi}, {"tools", kTools}, {"tool_choice", choice}, {"max_tokens", 200},
               {"return_token_ids", true}};
  if (!think) body["chat_template_kwargs"] = {{"enable_thinking", false}};
  return body;
}

void check_call(const json& reply, const std::string& name) {
  const json& c = reply.at("choices")[0];
  CHECK_EQ(c.at("finish_reason"), json("tool_calls"));
  const json& calls = c.at("message").at("tool_calls");
  CHECK_EQ(calls.size(), size_t(1));
  CHECK_EQ(calls[0].at("function").at("name"), json(name));
  CHECK_EQ(json::parse(calls[0].at("function").at("arguments").get<std::string>()), (json{{"city", "Paris"}}));
}

// One request: the call's ids go through ingest() right after the id that closed the reasoning; the model's
// arguments follow. With a speculative engine the burst's ids past the close go back first.
void serial(uint32_t mtp) {
  Fixture<ExactTok> f(/*batched=*/false, mtp);
  const std::vector<uint32_t> thinking = f.tok.raw("Plan it.\n</think>", 1), filler = f.tok.raw("ignored", 1),
                              args = f.tok.raw(kArgs, 1);
  const std::vector<uint32_t> call = f.tok.encode("\n\n<tool_call>\n<function=get_weather>\n");
  f.engine.script = cat(thinking, filler);
  f.engine.after_ingest = cat(args, {248046});
  json reply = f.post("/v1/chat/completions", chat_body({{"type", "function"}, {"function", {{"name", "get_weather"}}}}));
  CHECK_EQ(f.engine.ingested.size(), size_t(1));
  CHECK(f.engine.ingested[0] == call);
  CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == cat(cat(thinking, call), args));
  check_call(reply, "get_weather");
  CHECK_EQ(reply.at("choices")[0].at("message").at("reasoning_content"), json("Plan it."));
  CHECK(f.engine.greedy);   // no ban: the device's argmax as before

  // thinking off: the call before the first id
  f.engine.ingested.clear();
  f.engine.script = filler;
  const std::vector<uint32_t> named_args = f.tok.raw("<function=get_time>\n" + kArgs, 1), opener = f.tok.encode("<tool_call>\n");
  f.engine.after_ingest = cat(named_args, {248046});
  reply = f.post("/v1/chat/completions", chat_body("required", false));
  CHECK_EQ(f.engine.ingested.size(), size_t(1));
  CHECK(f.engine.ingested[0] == opener);
  CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == cat(opener, named_args));
  check_call(reply, "get_time");
  std::printf("serial%s: the named call ingested right after </think>, the reply's call is get_weather; "
              "thinking off: required's opener first\n", mtp ? " (speculative)" : "");
}

// The Messages API on the same path: tool choice tool -> a tool_use block of that name.
void messages() {
  Fixture<ExactTok> f;
  f.engine.script = cat(f.tok.raw("Plan it.\n</think>", 1), f.tok.raw("ignored", 1));
  f.engine.after_ingest = cat(f.tok.raw(kArgs, 1), {248046});
  const json reply = f.post("/v1/messages", {{"max_tokens", 200},
                                             {"messages", kHi},
                                             {"tools", json::array({{{"name", "get_weather"},
                                                                     {"input_schema", {{"type", "object"}}}}})},
                                             {"tool_choice", {{"type", "tool"}, {"name", "get_weather"}}}});
  CHECK_EQ(reply.at("stop_reason"), json("tool_use"));
  const json& blocks = reply.at("content");
  CHECK_EQ(blocks.back().at("type"), json("tool_use"));
  CHECK_EQ(blocks.back().at("name"), json("get_weather"));
  CHECK_EQ(blocks.back().at("input"), (json{{"city", "Paris"}}));
  CHECK_EQ(blocks.front().at("type"), json("thinking"));
  std::printf("messages: tool_choice tool -> a get_weather tool_use after the thinking block\n");
}

// The scheduler: the call is a replay of its ids after the id that closed the reasoning (the mock engine consumes
// script positions for them), the model's arguments follow.
void batched(uint32_t spec) {
  Fixture<ExactTok> f(/*batched=*/true, spec);
  const std::string forced = "\n\n<tool_call>\n<function=get_weather>\n";
  const std::vector<uint32_t> thinking = f.tok.raw("Plan it.\n</think>", 1), call = f.tok.encode(forced),
                              args = f.tok.raw(kArgs, 1);
  // the script is keyed by the prompt's second id (the mock template's render of kHi)
  const std::vector<uint32_t> prompt = f.tok.encode("user: hi there\nassistant:\n<think>\n");
  f.eng.scripts[prompt[1]] = cat(cat(thinking, f.tok.raw(std::string(call.size(), 'x'), 1)), args);
  const json reply = f.post("/v1/chat/completions", chat_body({{"type", "function"}, {"function", {{"name", "get_weather"}}}}));
  CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == cat(cat(thinking, call), args));
  check_call(reply, "get_weather");
  std::printf("batched%s: the call replayed right after </think>, the reply's call is get_weather\n",
              spec ? " (speculative)" : "");
}

// The scheduler, the model ending inside its thinking on a complete call.
void batched_open_thinking(uint32_t spec) {
  const std::string call = "<tool_call>\n<function=get_weather>\n" + kArgs;
  for (const char* choice : {"auto", "none"}) {
    Fixture<ExactTok> f(/*batched=*/true, spec);
    f.eng.redraws = true;   // none keeps the request greedy: the script is what it generates
    const std::vector<uint32_t> prompt = f.tok.encode("user: hi there\nassistant:\n<think>\n");
    f.eng.scripts[prompt[1]] = f.tok.raw("Plan it.\n" + call, 1);
    const json reply = f.post("/v1/chat/completions", chat_body(choice));
    const json& c = reply.at("choices")[0];
    if (choice == std::string("auto")) {
      check_call(reply, "get_weather");
      CHECK_EQ(c.at("message").at("reasoning_content"), json("Plan it."));
    } else {
      CHECK_EQ(c.at("finish_reason"), json("stop"));
      CHECK(!c.at("message").contains("tool_calls"));
      CHECK_EQ(c.at("message").at("reasoning_content"), json("Plan it.\n" + call));
    }
  }
  std::printf("batched%s: a call the open thinking ends in is a call with auto, reasoning with none\n",
              spec ? " (speculative)" : "");
}

// none: the call opener (one id) banned on every step's sampling, a greedy request taken on the host.
void none() {
  Fixture<MockTok> f;
  f.engine.script = f.tok.encode("Plan it. </think> Paris <|im_end|>");
  const json reply = f.post("/v1/chat/completions", chat_body("none"));
  CHECK(f.engine.banned == std::vector<uint32_t>{f.tok.id_of("<tool_call>")});
  CHECK(!f.engine.greedy);
  CHECK(!reply.at("choices")[0].at("message").contains("tool_calls"));
  f.post("/v1/chat/completions", chat_body("auto"));
  CHECK(f.engine.banned.empty());
  CHECK(f.engine.greedy);
  std::printf("none: <tool_call> banned on the sampling, greedy on the host; auto bans nothing\n");
}

// none on an engine that redraws banned ids: the greedy request keeps the device path and the drafter; a run holding
// the banned id is cut just before it, the redraw puts the masked argmax there, and the steps after it draft again.
void serial_redraw(uint32_t mtp) {
  Fixture<MockTok> f(/*batched=*/false, mtp);
  f.engine.redraws = true;
  f.engine.masked_alt = f.tok.id_of("instead");
  // with K 3 the runs are ids 0-3 and 4-7: <tool_call> is the second id of the second run
  const std::vector<uint32_t> script = f.tok.encode("Plan it. </think> a b <tool_call> c d e f g h <|im_end|>");
  f.engine.script = script;
  const json reply = f.post("/v1/chat/completions", chat_body("none"));
  std::vector<uint32_t> want(script.begin(), script.end() - 1);
  want[5] = f.engine.masked_alt;
  CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == want);
  CHECK(!reply.at("choices")[0].at("message").contains("tool_calls"));
  CHECK(f.engine.greedy);   // the device path
  CHECK_EQ(f.engine.redrawn, size_t(1));
  if (mtp) {
    CHECK_EQ(f.engine.truncations.size(), size_t(1));   // the cut before the banned id
    CHECK(f.engine.ks.size() >= 3);                     // and drafting after it
    CHECK(std::ranges::all_of(f.engine.ks, [](uint32_t k) { return k == 3; }));
  }
  std::printf("serial redraw%s: <tool_call> cut from its run, the masked argmax in its place, %zu runs at K 3\n",
              mtp ? " (speculative)" : "", f.engine.ks.size());
}

// The scheduler, the banned id at each of several positions (some inside a run, some its first): the same ids every
// time, the masked argmax at the banned position; speculative, at least one run was cut and drafts were kept after it.
void batched_redraw(uint32_t spec) {
  size_t cuts = 0, later = 0;
  for (size_t at = 3; at < 9; ++at) {
    Fixture<MockTok> f(/*batched=*/true, spec);
    f.eng.redraws = true;
    f.eng.masked_alt = f.tok.id_of("instead");
    std::vector<uint32_t> script = f.tok.encode("Plan it. </think> a b c d e f g h i j");
    script[at] = f.tok.id_of("<tool_call>");
    f.eng.scripts[f.tok.id_of("hi")] = script;   // keyed by the prompt's second id ("user: hi there ...")
    const json reply = f.post("/v1/chat/completions", chat_body("none"));
    std::vector<uint32_t> want = script;
    want[at] = f.eng.masked_alt;
    CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == want);
    CHECK_EQ(f.eng.redrawn, size_t(1));
    CHECK_EQ(f.eng.masked_last, size_t(1));   // the prompt's last chunk named the mask
    cuts += f.eng.truncations.size();
    // the drafter's runs that kept drafts after the banned position (the prompt's ids, then `at` generated)
    const size_t banned_pos = f.tok.encode("user: hi there\nassistant:\n<think>\n").size() + at;
    for (const auto& [slot, log] : f.eng.spec_log)
      for (const auto& [anchor, kept] : log) later += anchor > banned_pos && kept > 0;
  }
  if (spec) {
    CHECK(cuts > 0);
    CHECK(later > 0);
  }
  std::printf("batched redraw%s: the masked argmax at 6 banned positions, %zu runs cut, %zu runs kept drafts after\n",
              spec ? " (speculative)" : "", cuts, later);
}

// The same prompt twice, its first id banned: the second answer starts from the prompt's head image, whose id is redrawn
// as after the pass.
void banned_first_id_again(uint32_t spec) {
  Fixture<MockTok> f(/*batched=*/true, spec, /*cache=*/true);
  f.eng.masked_alt = f.tok.id_of("instead");
  std::vector<uint32_t> want = f.tok.encode("<tool_call> a b c d e f g");
  f.eng.scripts[f.tok.id_of("hi")] = want;   // keyed by the prompt's second id ("user: hi there ...")
  want[0] = f.eng.masked_alt;
  for (const size_t redrawn : {size_t(1), size_t(2)}) {
    const json reply = f.post("/v1/chat/completions", chat_body("none"));
    CHECK(reply.at("choices")[0].at("token_ids").get<std::vector<uint32_t>>() == want);
    CHECK_EQ(f.eng.redrawn, redrawn);
    CHECK_EQ(reply.at("usage").at("prompt_tokens_details").at("cached_tokens").get<size_t>(),
             redrawn == 1 ? 0 : reply.at("prompt_token_ids").size());
  }
  std::printf("banned first id%s: redrawn after the pass and from the prompt's head image\n",
              spec ? " (speculative)" : "");
}

// The ids a request's sampler counts (a penalty, Muse's header rules) before a step of several requests' engine are the
// ones its slot consumed: the first id, sent before the step that consumes it, is that step's pending id, which the rows
// add themselves.
void batched_seen_ids(uint32_t spec) {
  for (const bool peek : {false, true}) {
    Fixture<ExactTok> f(/*batched=*/true, spec);
    f.eng.peek = peek;
    f.eng.words = f.tok.raw("abcdefghijklmnop", 1);   // a sampled request draws from these
    std::vector<std::pair<uint32_t, uint32_t>> rows;   // ids counted, ids consumed
    f.eng.on_row = [&](const server::Sampling& s, const MockBatchEngine::Slot& slot) {
      CHECK(s.seen != nullptr);
      uint32_t counted = 0;
      for (const auto& [id, n] : s.seen->output_counts()) counted += n;
      rows.emplace_back(counted, slot.p - slot.prompt_end);
    };
    (void)f.post("/v1/chat/completions", {{"messages", kHi}, {"presence_penalty", 1.0}, {"max_tokens", 24}, {"ignore_eos", true}});
    CHECK(rows.size() > 3);
    for (const auto& [counted, consumed] : rows) CHECK_EQ(counted, consumed);
  }
  std::printf("batched%s: a penalty counts the ids the slot consumed, the first id once\n", spec ? " (speculative)" : "");
}

}  // namespace

int main() {
  qwen();
  qwen4();
  kolibri();
  inkling();
  banned_never_drawn();
  parsing();
  serial(0);
  serial(3);
  messages();
  batched(0);
  batched(3);
  batched_seen_ids(0);
  batched_seen_ids(3);
  batched_open_thinking(0);
  batched_open_thinking(3);
  none();
  serial_redraw(0);
  serial_redraw(3);
  batched_redraw(0);
  batched_redraw(3);
  banned_first_id_again(0);
  banned_first_id_again(3);
  std::printf("tool_choice_test: OK\n");
  return 0;
}
