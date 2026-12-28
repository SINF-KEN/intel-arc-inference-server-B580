// The Messages API (server/anthropic.h), host only:
//   1. the golden requests of tests/golden/messages (tools/serve/messages_golden.py: bodies as Claude Code and opencode
//      send them) through the translation, rendered by Qwen4's encoder, against <case>.prompt.txt - the request's
//      fields, the prompt, and the pieces a signed thinking block's exact ids stand for; each case's scripted output
//      as the reply body and the stream against <case>.reply.json and <case>.stream.txt. The signatures in the bodies
//      are real (the fixed test key of cases.json): the server signs the same bytes, a stored block comes back as its
//      ids, an unstored one as its text, another service's is dropped;
//   2. the translation's rules one by one: unknown fields ignored, the refusals, tool_choice none, thinking disabled,
//      stop reasons, usage;
//   3. b70-serve's routes over the mock engine: /v1/messages plain and streamed (thinking, text, a tool call),
//      count_tokens, the error shape, stop_sequences, max_tokens, and the signed thinking round trip (verified, edited,
//      tampered, omitted).
// B70_WRITE_EXPECTED=1 writes the expected files of part 1 from this build instead of comparing (read them before a
// commit).
#include <unistd.h>

#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <format>
#include <fstream>
#include <iterator>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/anthropic.h"
#include "server/chat_qwen4.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/server.h"
#include "server/thinking_sign.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
namespace fs = std::filesystem;

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(1);
  }
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

std::string temp_dir() {
  char t[] = "/tmp/b70_messages_XXXXXX";
  const char* d = ::mkdtemp(t);
  CHECK(d != nullptr);
  return d;
}

// ---- 1. the golden requests ----

struct Golden {
  std::string dir;
  bool write = false;
  int compared = 0;
  void check(const std::string& name, const std::string& actual) {
    const std::string path = dir + "/" + name;
    if (write) {
      std::ofstream(path, std::ios::binary) << actual;
      return;
    }
    const std::string expected = slurp(path);
    if (expected != actual) {
      std::fprintf(stderr, "%s differs; this build writes:\n%s\n", path.c_str(), actual.c_str());
      std::exit(1);
    }
    ++compared;
  }
};

server::ThinkingRestore restorer(server::ThinkingSigner& signer, const std::string& fingerprint, int& dropped) {
  return [&signer, fingerprint, &dropped](const server::ThinkingIn& in) {
    server::ThinkingKept kept;
    if (in.redacted) return ++dropped, kept;
    auto r = signer.restore(fingerprint, in.signature, in.text);
    if (r.kind == server::ThinkingSigner::Restored::Dropped) return ++dropped, kept;
    kept.keep = true;
    kept.text = r.text;
    if (r.kind == server::ThinkingSigner::Restored::FromIds) kept.ids = r.ids;   // Qwen4 writes them as they are
    return kept;
  };
}

std::string fields_line(const server::Request& r, int dropped) {
  std::string stop;
  for (const std::string& s : r.stop) stop += (stop.empty() ? "" : ",") + s;
  return std::format(
      "max_tokens={} stream={} thinking={} budget={} omitted={} greedy={} temperature={:g} top_k={} stop=[{}] "
      "tools={} dropped_thinking={}\n",
      r.max_tokens ? std::to_string(*r.max_tokens) : "none", r.stream, r.enable_thinking,
      r.reasoning_budget ? std::to_string(*r.reasoning_budget) : "none", r.thinking_omitted, r.sampling.greedy,
      r.sampling.temperature, r.sampling.top_k, stop, r.tools.is_array() ? r.tools.size() : 0, dropped);
}

void case_golden(Golden& g) {
  const json cases = json::parse(slurp(g.dir + "/cases.json"));
  const std::string fingerprint = cases.at("fingerprint");
  std::string key;
  const std::string key_hex = cases.at("key_hex");
  for (size_t i = 0; i < key_hex.size(); i += 2) key += static_cast<char>(std::stoi(key_hex.substr(i, 2), nullptr, 16));
  for (const json& c : cases.at("cases")) {
    const std::string name = c.at("name");
    const std::string store = temp_dir();
    std::ofstream(store + "/key", std::ios::binary) << key;
    server::ThinkingSigner signer(store);
    CHECK(signer.warning().empty());
    for (const json& s : c.at("store"))   // the blocks the server wrote in earlier turns: the same signature
      CHECK_EQ(signer.sign(fingerprint, s.at("ids").get<std::vector<uint32_t>>(), s.at("text").get<std::string>()),
               s.at("signature").get<std::string>());

    int dropped = 0;
    const server::Request r =
        server::parse_messages(slurp(g.dir + "/" + name + ".request.json"), server::Sampling{},
                               restorer(signer, fingerprint, dropped));
    CHECK(r.chat && r.messages_api);
    std::vector<std::string> images;
    const std::vector<server::PromptPiece> pieces =
        server::qwen4_prompt(r.messages, r.tools, server::qwen4_controls(r.template_kwargs, r.reasoning_effort),
                             &images, &r.reasoning_ids);
    std::string prompt = fields_line(r, dropped);
    for (const std::string& url : images) prompt += std::format("image: {} bytes of URL\n", url.size());
    prompt += "---\n";
    for (const server::PromptPiece& p : pieces) {
      if (p.ids.empty()) {
        prompt += p.text;
        continue;
      }
      prompt += "<<ids";   // a thinking block restored from the ids the model wrote
      for (uint32_t id : p.ids) prompt += " " + std::to_string(id);
      prompt += ">>";
    }
    g.check(name + ".prompt.txt", prompt + "\n");

    // the scripted output as the reply and as the stream
    const json& out = c.at("output");
    server::ParsedOutput parsed;
    std::vector<server::Delta> deltas;
    for (const json& d : out.at("deltas")) {
      server::Delta delta;
      const std::string kind = d.at("kind");
      if (kind == "call") {
        delta.kind = server::Delta::Call;
        delta.call = {d.at("id").get<std::string>(), d.at("name").get<std::string>(), ojson::parse(d.at("arguments").dump())};
        delta.index = static_cast<uint32_t>(parsed.tool_calls.size());
        parsed.tool_calls.push_back(delta.call);
      } else {
        delta.kind = kind == "reasoning" ? server::Delta::Reasoning : server::Delta::Content;
        delta.text = d.at("text").get<std::string>();
        (kind == "reasoning" ? parsed.reasoning : parsed.content) += delta.text;
      }
      if (d.contains("reasoning_ids")) delta.reasoning_ids = d.at("reasoning_ids").get<std::vector<uint32_t>>();
      deltas.push_back(std::move(delta));
    }
    const json& u = out.at("usage");
    server::Usage usage;
    usage.prompt_tokens = u.at("prompt_tokens");
    usage.cached_tokens = u.at("cached_tokens");
    usage.completion_tokens = u.at("completion_tokens");
    const auto stop =
        server::stop_reason(out.at("finish_reason").get<std::string>(), out.at("stop_sequence").get<std::string>());
    const auto out_ids = out.at("out_ids").get<std::vector<uint32_t>>();
    // the server signs the ids before the close of the reasoning: the scripted reasoning_ids are those
    std::vector<uint32_t> reasoning_ids;
    for (const server::Delta& d : deltas)
      if (!d.reasoning_ids.empty()) reasoning_ids = d.reasoning_ids;
    const std::string signature =
        parsed.reasoning.empty() ? std::string() : signer.sign(fingerprint, reasoning_ids, parsed.reasoning);
    // the reply's blocks, as the server keeps them: a run of deltas of one kind is one block
    std::vector<server::ReplyBlock> blocks;
    for (const server::Delta& d : deltas) {
      if (d.kind == server::Delta::Call || blocks.empty() || blocks.back().kind != d.kind)
        blocks.push_back({d.kind, "", d.kind == server::Delta::Reasoning ? signature : std::string(), d.call});
      if (d.kind != server::Delta::Call) blocks.back().text += d.text;
    }
    const std::string body = server::message_body("msg_golden", r.model, blocks, r.thinking_omitted, stop, usage);
    g.check(name + ".reply.json", ojson::parse(body).dump(2) + "\n");

    server::MessagesStream stream("msg_golden", r.model, r.thinking_omitted,
                                  [&](const std::vector<uint32_t>& ids, const std::string& text) {
                                    return signer.sign(fingerprint, ids, text);
                                  });
    std::string events = stream.start();
    for (const server::Delta& d : deltas) events += stream.delta(d);
    events += stream.end(stop, usage, out_ids);
    g.check(name + ".stream.txt", events);

    // the reply's thinking block comes back in the next turn: restored from the ids it was signed over
    if (!signature.empty()) {
      const auto back = signer.restore(fingerprint, signature, r.thinking_omitted ? "" : parsed.reasoning);
      CHECK_EQ(back.kind, server::ThinkingSigner::Restored::FromIds);
      CHECK(back.ids == reasoning_ids);
      CHECK_EQ(back.text, parsed.reasoning);
    }
  }
}

// ---- 2. the translation's rules ----

server::Request parse(const ojson& body) { return server::parse_messages(body.dump(), server::Sampling{}, nullptr); }

void expect_refused(const ojson& body, const std::string& part) {
  try {
    (void)parse(body);
  } catch (const server::BadRequest& e) {
    if (std::string(e.what()).find(part) == std::string::npos) {
      std::fprintf(stderr, "refusal '%s' does not name '%s'\n", e.what(), part.c_str());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "not refused: %s\n", body.dump().c_str());
  std::exit(1);
}

ojson user(const std::string& text) { return ojson{{"role", "user"}, {"content", text}}; }

void case_rules() {
  // unknown fields, cache_control and a block's extras are ignored
  ojson body{{"model", "m"},
             {"max_tokens", 100},
             {"service_tier", "auto"},
             {"container", nullptr},
             {"messages", ojson::array({ojson{{"role", "user"},
                                              {"content", ojson::array({ojson{{"type", "text"},
                                                                             {"text", "hi"},
                                                                             {"cache_control", {{"type", "ephemeral"}}},
                                                                             {"citations", nullptr}}})}}})},
             {"metadata", {{"user_id", "u"}}}};
  server::Request r = parse(body);
  CHECK_EQ(r.messages.size(), 1u);
  CHECK_EQ(r.messages[0].at("content"), ojson("hi"));
  CHECK_EQ(*r.max_tokens, 100u);
  CHECK(r.enable_thinking);   // no thinking field: the model's default

  // system blocks join with a blank line; adjacent text blocks too; an image keeps the parts apart
  body["system"] = ojson::array({ojson{{"type", "text"}, {"text", "A"}}, ojson{{"type", "text"}, {"text", "B"}}});
  body["messages"] = ojson::array({ojson{{"role", "user"},
                                         {"content", ojson::array({ojson{{"type", "text"}, {"text", "x"}},
                                                                   ojson{{"type", "text"}, {"text", "y"}},
                                                                   ojson{{"type", "image"},
                                                                         {"source", {{"type", "base64"},
                                                                                     {"media_type", "image/jpeg"},
                                                                                     {"data", "AAAA"}}}}})}}});
  r = parse(body);
  CHECK_EQ(r.messages[0], (ojson{{"role", "system"}, {"content", "A\n\nB"}}));
  const ojson& parts = r.messages[1].at("content");
  CHECK_EQ(parts.size(), 2u);
  CHECK_EQ(parts[0].at("text"), ojson("x\n\ny"));
  CHECK_EQ(parts[1].at("image_url").at("url"), ojson("data:image/jpeg;base64,AAAA"));

  // a server tool (no input_schema) is left out; tool_choice keeps the tools in the prompt (tool_choice_test holds
  // what each choice does)
  body = {{"messages", ojson::array({user("hi")})},
          {"tools", ojson::array({ojson{{"name", "f"}, {"input_schema", {{"type", "object"}}}},
                                  ojson{{"type", "web_search_20250305"}, {"name", "web_search"}}})}};
  r = parse(body);
  CHECK_EQ(r.tools.size(), 1u);
  CHECK_EQ(r.tools[0], (ojson{{"type", "function"}, {"function", {{"name", "f"}, {"parameters", {{"type", "object"}}}}}}));
  body["tool_choice"] = {{"type", "none"}};
  r = parse(body);
  CHECK_EQ(r.tools.size(), 1u);
  CHECK(r.tool_choice == server::Request::ToolChoice::None);

  // thinking disabled: off for every format (the kwargs too); enabled carries its budget
  body = {{"messages", ojson::array({user("hi")})}, {"thinking", {{"type", "disabled"}}}};
  r = parse(body);
  CHECK(!r.enable_thinking);
  CHECK_EQ(r.template_kwargs.at("enable_thinking"), json(false));
  body["thinking"] = {{"type", "enabled"}, {"budget_tokens", 2048}};
  r = parse(body);
  CHECK(r.enable_thinking);
  CHECK_EQ(*r.reasoning_budget, 2048);
  body["temperature"] = 0;
  body["stop_sequences"] = ojson::array({"END", ""});
  r = parse(body);
  CHECK(r.sampling.greedy);
  CHECK(r.stop == std::vector<std::string>{"END"});

  // a thinking block without a restore is dropped; one in a user turn is never the model's
  body = {{"messages", ojson::array({user("a"),
                                     ojson{{"role", "assistant"},
                                           {"content", ojson::array({ojson{{"type", "thinking"},
                                                                          {"thinking", "t"},
                                                                          {"signature", "s"}},
                                                                    ojson{{"type", "text"}, {"text", "b"}}})}},
                                     user("c")})}};
  r = parse(body);
  CHECK(!r.messages[1].contains("reasoning_content"));
  CHECK_EQ(r.messages[1].at("content"), ojson("b"));

  // the refusals
  expect_refused({{"messages", "x"}}, "messages must be an array");
  expect_refused({{"messages", ojson::array()}}, "must not be empty");
  expect_refused({{"messages", ojson::array({ojson{{"role", "system"}, {"content", "x"}}})}}, "user or assistant");
  expect_refused({{"messages", ojson::array({user("a"), ojson{{"role", "assistant"}, {"content", "b"}}})}}, "prefilled");
  expect_refused({{"messages", ojson::array({ojson{{"role", "user"},
                                                    {"content", ojson::array({ojson{{"type", "document"}}})}}})}},
                 "'document'");
  expect_refused({{"messages", ojson::array({user("a")})}, {"max_tokens", 0}}, "max_tokens");
  expect_refused({{"messages", ojson::array({user("a")})}, {"top_p", 2}}, "top_p");
  try {
    (void)server::parse_messages("{", server::Sampling{}, nullptr);
    CHECK(false);
  } catch (const server::BadRequest&) {
  }

  // stop reasons, usage, the error body and its statuses
  CHECK_EQ(server::stop_reason("stop", "").reason, std::string("end_turn"));
  CHECK_EQ(server::stop_reason("stop", "END").reason, std::string("stop_sequence"));
  CHECK_EQ(*server::stop_reason("stop", "END").sequence, std::string("END"));
  CHECK_EQ(server::stop_reason("length", "").reason, std::string("max_tokens"));
  CHECK_EQ(server::stop_reason("tool_calls", "").reason, std::string("tool_use"));
  server::Usage u;
  u.prompt_tokens = 100;
  u.cached_tokens = 60;
  u.completion_tokens = 7;
  CHECK_EQ(server::messages_usage(u),
           (ojson{{"input_tokens", 40}, {"cache_creation_input_tokens", 0}, {"cache_read_input_tokens", 60},
                  {"output_tokens", 7}}));
  CHECK_EQ(json::parse(server::messages_error_body(400, "bad")),
           (json{{"type", "error"}, {"error", {{"type", "invalid_request_error"}, {"message", "bad"}}}}));
  CHECK_EQ(server::messages_status(503), 529);
  CHECK_EQ(json::parse(server::messages_error_body(503, "busy")).at("error").at("type"), json("overloaded_error"));
  CHECK_EQ(json::parse(server::messages_error_body(500, "x")).at("error").at("type"), json("api_error"));
  CHECK_EQ(server::tool_use_id("call_00ab"), std::string("toolu_00ab"));
}

// ---- 3. the routes over the mock engine ----

struct ReasoningTemplate : MockTemplate {
  ojson last;   // the messages of the last prompt rendered
  std::string render(const ojson& messages, const ojson& tools, bool think) override {
    last = messages;
    return MockTemplate::render(messages, tools, think);
  }
};

struct Fixture {
  explicit Fixture(const std::string& thinking_dir = "") : options(make_options(thinking_dir)), server({tok, tmpl, engine}, options, &slots) {
    CHECK(server.start());
  }
  ~Fixture() { server.stop(); }
  static server::Options make_options(const std::string& thinking_dir) {
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "mock-model";
    o.eos_ids = {248046};
    o.thinking_dir = thinking_dir;
    return o;
  }
  httplib::Client client() { return httplib::Client("127.0.0.1", server.bound_port()); }
  MockTok tok;
  ReasoningTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Options options;
  server::Server server;
  std::vector<uint32_t> tool_script;
};

struct Event {
  std::string type;
  json data;
};

std::vector<Event> events(const std::string& body) {
  std::vector<Event> out;
  size_t at = 0;
  while (at < body.size()) {
    const size_t end = body.find("\n\n", at);
    CHECK(end != std::string::npos);
    const std::string frame = body.substr(at, end - at);
    at = end + 2;
    CHECK(frame.rfind("event: ", 0) == 0);
    const size_t nl = frame.find('\n');
    CHECK(frame.compare(nl + 1, 6, "data: ") == 0);
    out.push_back({frame.substr(7, nl - 7), json::parse(frame.substr(nl + 7))});
    CHECK_EQ(out.back().data.at("type").get<std::string>(), out.back().type);
  }
  return out;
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
  CHECK_EQ(response->get_header_value("Content-Type"), std::string("text/event-stream"));
  return out;
}

const json kQuestion = json::array({{{"role", "user"}, {"content", "What is the capital of France?"}}});

void case_plain_and_count() {
  Fixture f;
  f.engine.script = f.tok.encode("Paris is <|im_end|>");
  auto client = f.client();
  // the headers and fields clients add are ignored
  const httplib::Headers headers = {{"anthropic-version", "2023-06-01"},
                                    {"anthropic-beta", "interleaved-thinking-2025-05-14"},
                                    {"x-api-key", "sk-ant-anything"}};
  const json body = {{"model", "claude-x"}, {"max_tokens", 64}, {"messages", kQuestion},
                     {"metadata", {{"user_id", "u"}}}, {"context_management", {{"edits", json::array()}}}};
  auto response = client.Post("/v1/messages", headers, body.dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  const json reply = json::parse(response->body);
  CHECK(reply.at("id").get<std::string>().rfind("msg_", 0) == 0);
  CHECK_EQ(reply.at("type"), json("message"));
  CHECK_EQ(reply.at("role"), json("assistant"));
  CHECK_EQ(reply.at("model"), json("claude-x"));
  CHECK_EQ(reply.at("content"), json::array({{{"type", "text"}, {"text", "Paris is "}}}));
  CHECK_EQ(reply.at("stop_reason"), json("end_turn"));
  CHECK(reply.at("stop_sequence").is_null());
  const json& usage = reply.at("usage");
  CHECK_EQ(usage.at("cache_read_input_tokens"), json(0));
  CHECK_EQ(usage.at("cache_creation_input_tokens"), json(0));
  CHECK(usage.at("output_tokens").get<int>() > 0);

  // count_tokens: the prompt /v1/messages prefilled, the ids /tokenize counts for the same messages
  response = client.Post("/v1/messages/count_tokens", headers, json{{"model", "m"}, {"messages", kQuestion}}.dump(),
                         "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  const size_t counted = json::parse(response->body).at("input_tokens");
  CHECK_EQ(counted, f.engine.last_prompt.size());
  CHECK_EQ(usage.at("input_tokens").get<size_t>(), counted);
  response = client.Post("/tokenize", json{{"messages", kQuestion}}.dump(), "application/json");
  CHECK_EQ(json::parse(response->body).at("count").get<size_t>(), counted);

  // the error shape, with the status
  for (const std::string& bad : {std::string("{"), json{{"model", "m"}}.dump(),
                                 json{{"messages", json::array({{{"role", "user"}, {"content", 5}}})}}.dump()}) {
    response = client.Post("/v1/messages", bad, "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 400);
    const json error = json::parse(response->body);
    CHECK_EQ(error.at("type"), json("error"));
    CHECK_EQ(error.at("error").at("type"), json("invalid_request_error"));
    CHECK(!error.at("error").at("message").get<std::string>().empty());
  }
  response = client.Post("/v1/messages/count_tokens", "[]", "application/json");
  CHECK_EQ(response->status, 400);
  CHECK_EQ(json::parse(response->body).at("type"), json("error"));
  // a refusal inside a stream is the error event
  f.engine.script = f.tok.encode("x <|im_end|>");
  std::string text;
  for (int i = 0; i < 1100; ++i) text += "w ";
  const auto refused = events(post_stream(client, "/v1/messages",
                                          {{"stream", true}, {"messages", json::array({{{"role", "user"}, {"content", text}}})}}));
  CHECK_EQ(refused.size(), 1u);
  CHECK_EQ(refused[0].type, std::string("error"));
  CHECK_EQ(refused[0].data.at("error").at("type"), json("invalid_request_error"));
}

void case_stop_and_length() {
  Fixture f;
  auto client = f.client();
  f.engine.script = f.tok.encode("Paris is nice <|im_end|>");
  auto response = client.Post("/v1/messages",
                              json{{"messages", kQuestion}, {"stop_sequences", {"nice"}}}.dump(), "application/json");
  json reply = json::parse(response->body);
  CHECK_EQ(reply.at("stop_reason"), json("stop_sequence"));
  CHECK_EQ(reply.at("stop_sequence"), json("nice"));
  CHECK_EQ(reply.at("content").at(0).at("text"), json("Paris is "));
  f.engine.reset();
  response = client.Post("/v1/messages", json{{"messages", kQuestion}, {"max_tokens", 1}}.dump(), "application/json");
  reply = json::parse(response->body);
  CHECK_EQ(reply.at("stop_reason"), json("max_tokens"));
  CHECK_EQ(reply.at("usage").at("output_tokens"), json(1));
}

const char* kToolText =
    "plan it</think>\n\nI'll read it.\n<tool_call>\n<function=read>\n<parameter=filePath>\n"
    "/w/x.cc\n</parameter>\n</function>\n</tool_call>";

const json kReadTool = {{"name", "read"},
                        {"description", "Read a file"},
                        {"input_schema",
                         {{"type", "object"},
                          {"properties", {{"filePath", {{"type", "string"}}}}},
                          {"required", {"filePath"}}}}};

// The same ids every time (MockTok::raw mints new ones a call): the same run signs the same.
void script_tool(Fixture& f) {
  if (f.tool_script.empty()) {
    f.tool_script = f.tok.raw(kToolText, 3);
    f.tool_script.push_back(248046);
  }
  f.engine.script = f.tool_script;
  f.engine.reset();
}

void case_stream_tool_call() {
  Fixture f;
  f.tmpl.think_tag = true;
  script_tool(f);
  auto client = f.client();
  const auto ev = events(post_stream(client, "/v1/messages",
                                     {{"stream", true}, {"max_tokens", 256}, {"messages", kQuestion},
                                      {"tools", json::array({kReadTool})},
                                      {"thinking", {{"type", "enabled"}, {"budget_tokens", 1024}}}}));
  CHECK(ev.size() >= 10);
  CHECK_EQ(ev.front().type, std::string("message_start"));
  CHECK(ev.front().data.at("message").at("id").get<std::string>().rfind("msg_", 0) == 0);
  CHECK_EQ(ev.back().type, std::string("message_stop"));
  const Event& md = ev[ev.size() - 2];
  CHECK_EQ(md.type, std::string("message_delta"));
  CHECK_EQ(md.data.at("delta").at("stop_reason"), json("tool_use"));
  CHECK(md.data.at("usage").at("input_tokens").get<int>() > 0);

  // the blocks in order: thinking (its signature last), text, tool_use; every start has its stop
  std::vector<std::string> kinds;
  std::string thinking, text, signature, partial;
  json tool;
  int open = -1;
  for (size_t i = 1; i + 2 < ev.size(); ++i) {
    const json& d = ev[i].data;
    if (ev[i].type == "content_block_start") {
      CHECK_EQ(open, -1);
      open = d.at("index");
      CHECK_EQ(open, static_cast<int>(kinds.size()));
      kinds.push_back(d.at("content_block").at("type").get<std::string>());
      if (kinds.back() == "tool_use") tool = d.at("content_block");
    } else if (ev[i].type == "content_block_delta") {
      CHECK_EQ(d.at("index").get<int>(), open);
      const json& delta = d.at("delta");
      const std::string type = delta.at("type").get<std::string>();
      if (type == "thinking_delta") thinking += delta.at("thinking").get<std::string>();
      else if (type == "signature_delta") signature = delta.at("signature").get<std::string>();
      else if (type == "text_delta") text += delta.at("text").get<std::string>();
      else if (type == "input_json_delta") partial += delta.at("partial_json").get<std::string>();
      else CHECK(false);
    } else {
      CHECK_EQ(ev[i].type, std::string("content_block_stop"));
      CHECK_EQ(d.at("index").get<int>(), open);
      open = -1;
    }
  }
  CHECK(kinds == (std::vector<std::string>{"thinking", "text", "tool_use"}));
  CHECK_EQ(thinking, std::string("plan it"));
  CHECK(!signature.empty());
  CHECK_EQ(text, std::string("I'll read it.\n"));
  CHECK(tool.at("id").get<std::string>().rfind("toolu_", 0) == 0);
  CHECK_EQ(tool.at("name"), json("read"));
  CHECK_EQ(tool.at("input"), json::object());
  CHECK_EQ(json::parse(partial), (json{{"filePath", "/w/x.cc"}}));

  // the same run not streamed: the same blocks in one body
  script_tool(f);
  auto response = client.Post("/v1/messages", json{{"messages", kQuestion}, {"tools", json::array({kReadTool})}}.dump(),
                              "application/json");
  const json reply = json::parse(response->body);
  CHECK_EQ(reply.at("stop_reason"), json("tool_use"));
  CHECK_EQ(reply.at("content").size(), 3u);
  CHECK_EQ(reply.at("content").at(0).at("type"), json("thinking"));
  CHECK_EQ(reply.at("content").at(0).at("signature"), json(signature));   // the same ids and text sign the same
  CHECK_EQ(reply.at("content").at(2).at("input"), (json{{"filePath", "/w/x.cc"}}));

  // No tools (absent, or []), as a client's compaction call sends: the call markup is text, stop_reason end_turn and no
  // tool_use block, streamed and not.
  const std::string call_text = std::string(kToolText).substr(std::string(kToolText).find("I'll"));
  script_tool(f);
  const auto plain = events(post_stream(client, "/v1/messages", {{"stream", true}, {"max_tokens", 256}, {"messages", kQuestion}}));
  std::string plain_text;
  for (const Event& e : plain) {
    if (e.type == "content_block_start") CHECK(e.data.at("content_block").at("type") != json("tool_use"));
    if (e.type == "content_block_delta" && e.data.at("delta").at("type") == json("text_delta"))
      plain_text += e.data.at("delta").at("text").get<std::string>();
  }
  CHECK_EQ(plain_text, call_text);
  CHECK_EQ(plain[plain.size() - 2].data.at("delta").at("stop_reason"), json("end_turn"));
  script_tool(f);
  response = client.Post("/v1/messages", json{{"messages", kQuestion}, {"tools", json::array()}}.dump(), "application/json");
  const json no_tools = json::parse(response->body);
  CHECK_EQ(no_tools.at("stop_reason"), json("end_turn"));
  CHECK_EQ(no_tools.at("content").size(), 2u);
  CHECK_EQ(no_tools.at("content").at(0).at("type"), json("thinking"));
  CHECK_EQ(no_tools.at("content").at(1).at("type"), json("text"));
  CHECK_EQ(no_tools.at("content").at(1).at("text"), json(call_text));
}

// The model ends inside its thinking on a complete call: the thinking block is closed and signed over the ids before the
// call - the signature of the same thinking closed by the model -, then the tool_use, stop_reason tool_use; streamed and
// not.
void case_open_thinking_call() {
  const std::string dir = temp_dir();
  Fixture f(dir);
  f.tmpl.think_tag = true;
  auto client = f.client();
  const std::vector<uint32_t> thinking = f.tok.raw("plan it\n\n", 1),
                              call = f.tok.raw("<tool_call>\n<function=read>\n<parameter=filePath>\n/w/x.cc\n</parameter>\n"
                                               "</function>\n</tool_call>", 3);
  const auto run = [&](bool close, bool stream) {
    f.engine.script = thinking;
    if (close) f.engine.script.push_back(f.tok.id_of("</think>"));
    f.engine.script.insert(f.engine.script.end(), call.begin(), call.end());
    f.engine.script.push_back(248046);
    f.engine.reset();
    const json body = {{"stream", stream}, {"max_tokens", 256}, {"messages", kQuestion}, {"tools", json::array({kReadTool})}};
    if (stream) return post_stream(client, "/v1/messages", body);
    const auto response = client.Post("/v1/messages", body.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 200);
    return response->body;
  };
  const json closed = json::parse(run(true, false)), open = json::parse(run(false, false));
  for (const json& reply : {closed, open}) {
    CHECK_EQ(reply.at("stop_reason"), json("tool_use"));
    CHECK_EQ(reply.at("content").size(), 2u);
    CHECK_EQ(reply.at("content").at(0).at("type"), json("thinking"));
    CHECK_EQ(reply.at("content").at(0).at("thinking"), json("plan it"));
    CHECK_EQ(reply.at("content").at(1).at("type"), json("tool_use"));
    CHECK_EQ(reply.at("content").at(1).at("input"), (json{{"filePath", "/w/x.cc"}}));
  }
  const json signature = open.at("content").at(0).at("signature");
  CHECK_EQ(signature, closed.at("content").at(0).at("signature"));

  std::vector<std::string> kinds;
  std::string text, partial;
  json signed_stream;
  const auto ev = events(run(false, true));
  for (const Event& e : ev) {
    if (e.type == "content_block_start") kinds.push_back(e.data.at("content_block").at("type").get<std::string>());
    if (e.type != "content_block_delta") continue;
    const json& d = e.data.at("delta");
    if (d.at("type") == json("thinking_delta")) text += d.at("thinking").get<std::string>();
    if (d.at("type") == json("signature_delta")) signed_stream = d.at("signature");
    if (d.at("type") == json("input_json_delta")) partial += d.at("partial_json").get<std::string>();
  }
  CHECK(kinds == (std::vector<std::string>{"thinking", "tool_use"}));
  CHECK_EQ(text, std::string("plan it"));
  CHECK_EQ(signed_stream, signature);
  CHECK_EQ(json::parse(partial), (json{{"filePath", "/w/x.cc"}}));
  CHECK_EQ(ev[ev.size() - 2].data.at("delta").at("stop_reason"), json("tool_use"));
}

// The turn after a reply, as a client sends it back: the reply's blocks as the assistant turn, the tool's result.
json next_turn(const json& reply_content) {
  std::string call_id;
  for (const json& b : reply_content)
    if (b.at("type") == "tool_use") call_id = b.at("id").get<std::string>();
  return json::array({kQuestion[0],
                      {{"role", "assistant"}, {"content", reply_content}},
                      {{"role", "user"},
                       {"content", json::array({{{"type", "tool_result"}, {"tool_use_id", call_id}, {"content", "int x;"}}})}}});
}

void case_thinking_round_trip() {
  const std::string dir = temp_dir();
  Fixture f(dir);
  f.tmpl.think_tag = true;
  auto client = f.client();
  const json tools = json::array({kReadTool});
  script_tool(f);
  auto response = client.Post("/v1/messages", json{{"messages", kQuestion}, {"tools", tools}}.dump(), "application/json");
  const json content = json::parse(response->body).at("content");
  CHECK_EQ(content.at(0).at("thinking"), json("plan it"));
  CHECK(fs::exists(dir + "/key"));

  const auto send = [&](const json& messages, const json& extra = json::object()) {
    f.engine.script = f.tok.encode("done <|im_end|>");
    f.engine.reset();
    json body = {{"messages", messages}, {"tools", tools}};
    body.update(extra);
    const auto r = client.Post("/v1/messages", body.dump(), "application/json");
    CHECK(r);
    CHECK_EQ(r->status, 200);
    return f.tmpl.last.at(1);   // the assistant turn as the template got it
  };
  // verified: the reasoning is back in the prompt, the tool call with its id
  ojson assistant = send(next_turn(content));
  CHECK_EQ(assistant.at("reasoning_content"), ojson("plan it"));
  CHECK_EQ(assistant.at("tool_calls").at(0).at("id"), ojson(content.at(2).at("id").get<std::string>()));
  CHECK_EQ(f.tmpl.last.at(2).at("role"), ojson("tool"));
  // the text edited while the store holds the ids: the stored text, as written
  json edited = content;
  edited[0]["thinking"] = "something else";
  CHECK_EQ(send(next_turn(edited)).at("reasoning_content"), ojson("plan it"));
  // a signature that does not verify: the block is left out
  json tampered = content;
  std::string sig = tampered[0].at("signature");
  sig[10] = sig[10] == 'A' ? 'B' : 'A';
  tampered[0]["signature"] = sig;
  CHECK(!send(next_turn(tampered)).contains("reasoning_content"));
  // another server's block (a redacted one too)
  json foreign = content;
  foreign[0] = {{"type", "redacted_thinking"}, {"data", "EmwKAhgBEgy3va3pzix"}};
  CHECK(!send(next_turn(foreign)).contains("reasoning_content"));

  // display "omitted": no text out, the signature kept, and the text comes back from the store
  script_tool(f);
  response = client.Post("/v1/messages",
                         json{{"messages", kQuestion}, {"tools", tools}, {"thinking", {{"type", "adaptive"}, {"display", "omitted"}}}}.dump(),
                         "application/json");
  const json omitted = json::parse(response->body).at("content");
  CHECK_EQ(omitted.at(0).at("thinking"), json(""));
  CHECK_EQ(omitted.at(0).at("signature"), content.at(0).at("signature"));
  CHECK_EQ(send(next_turn(omitted)).at("reasoning_content"), ojson("plan it"));
  // streamed with display omitted: no thinking_delta, the signature_delta still there
  script_tool(f);
  const auto ev = events(post_stream(client, "/v1/messages",
                                     {{"stream", true}, {"messages", kQuestion}, {"tools", tools},
                                      {"thinking", {{"type", "enabled"}, {"budget_tokens", 4096}, {"display", "omitted"}}}}));
  bool signature = false;
  for (const Event& e : ev) {
    if (e.type != "content_block_delta") continue;
    CHECK(e.data.at("delta").at("type") != json("thinking_delta"));
    if (e.data.at("delta").at("type") == json("signature_delta")) signature = true;
  }
  CHECK(signature);

  // a restarted server with the same directory still verifies the block
  {
    Fixture again(dir);
    again.tmpl.think_tag = true;
    again.engine.script = again.tok.encode("done <|im_end|>");
    auto c2 = again.client();
    const auto r = c2.Post("/v1/messages", json{{"messages", next_turn(omitted)}, {"tools", tools}}.dump(), "application/json");
    CHECK_EQ(r->status, 200);
    CHECK_EQ(again.tmpl.last.at(1).at("reasoning_content"), ojson("plan it"));
  }
  // a server with another key does not
  {
    Fixture other(temp_dir());
    other.engine.script = other.tok.encode("done <|im_end|>");
    auto c3 = other.client();
    const auto r = c3.Post("/v1/messages", json{{"messages", next_turn(content)}, {"tools", tools}}.dump(), "application/json");
    CHECK_EQ(r->status, 200);
    CHECK(!other.tmpl.last.at(1).contains("reasoning_content"));
  }
}

}  // namespace

int main(int argc, char** argv) {
  Golden g;
  g.dir = argc > 1 ? argv[1] : "tests/golden/messages";
  g.write = std::getenv("B70_WRITE_EXPECTED") != nullptr;
  case_golden(g);
  case_rules();
  case_plain_and_count();
  case_stop_and_length();
  case_stream_tool_call();
  case_open_thinking_call();
  case_thinking_round_trip();
  std::printf("anthropic_test: ok (%d expected files %s)\n", g.write ? 9 : g.compared, g.write ? "written" : "compared");
  return 0;
}
