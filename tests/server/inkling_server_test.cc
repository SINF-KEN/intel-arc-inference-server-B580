// the server's Inkling 2 Mini chat path over a mock engine (no device, no checkpoint), with the REAL chat template
// (tests/tokenizer/inkling2's vendored chat_template.jinja, chat::Template - template_inkling2_test holds it equal to
// transformers'). With Options::chat_format = ChatFormat::for_model_type("inkling2_loop"):
//   - thinking off (chat_template_kwargs.enable_thinking false, or reasoning_effort none / 0, top-level or a kwarg):
//     the prompt is the template's render at effort none ("Thinking effort level: 0") plus an open text block
//     <|message_model|><|content_text|> - at effort 0 the model still opens a thinking block itself, and reopens one
//     after an empty, closed one - and the reply up to <|end_message|> is the content, with no reasoning;
//   - thinking on (no kwargs, or an effort above 0): the prompt is the template's render as it is, and the model's
//     thinking block comes back as reasoning_content, its text block as content;
//   - with thinking off a call block after the text block is an OpenAI tool call;
//   - no block marker (<|...|>) reaches a client: body and streamed frames (one character per token) alike.
//   inkling_server_test <tests/tokenizer/inkling2>
#include <cstdio>
#include <string>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/engine_slots.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"
#include "tokenizer/chat_template.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const std::string kAnswerStart = "<|message_model|><|content_text|>";

struct RealTemplate : server::TemplateIface {
  explicit RealTemplate(const std::string& dir) : t(dir) {}
  std::string render(const ojson& m, const ojson& tools, bool think) override { return t.render(m, tools, think); }
  std::string render_with_kwargs(const ojson& m, const ojson& tools, bool think, const json& kwargs) override {
    return t.render(m, tools, think, kwargs);
  }
  chat::Template t;
};

struct Fixture {
  explicit Fixture(const std::string& dir) : tmpl(dir), server({tok, tmpl, engine}, options(), &slots) { CHECK(server.start()); }
  ~Fixture() { server.stop(); }
  static server::Options options() {
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "inkling";
    o.eos_ids = {248046};   // the mock's end id (the model's is 200006, <|content_model_end_sampling|>)
    o.chat_format = server::ChatFormat::for_model_type("inkling2_loop");
    return o;
  }
  httplib::Client client() { return httplib::Client("127.0.0.1", server.bound_port()); }
  // The engine generates `text` one character per token, then the end id.
  void script(const std::string& text) {
    engine.script = tok.raw(text, 1);
    engine.script.push_back(248046);
  }

  MockTok tok;
  RealTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Server server;
};

const json kTools = json::parse(R"([{"type":"function","function":{"name":"grep","parameters":{"type":"object",
  "properties":{"pattern":{"type":"string"}},"required":["pattern"]}}}])");

const ojson kMessages = ojson::parse(R"([{"role":"user","content":"Plan day 2 in Sintra."}])");

struct Reply {
  std::string finish, reasoning, content;
  json calls = json::array();
  uint32_t reasoning_tokens = 0;
};

Reply post(Fixture& f, const json& b) {
  auto client = f.client();
  Reply r;
  if (!b.value("stream", false)) {
    const auto response = client.Post("/v1/chat/completions", b.dump(), "application/json");
    CHECK(response);
    CHECK_EQ(response->status, 200);
    CHECK(response->body.find("<|") == std::string::npos);
    const json j = json::parse(response->body);
    const json& c = j.at("choices").at(0);
    const json& m = c.at("message");
    r.finish = c.at("finish_reason");
    if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) r.reasoning = m.at("reasoning_content");
    if (m.at("content").is_string()) r.content = m.at("content");
    if (m.contains("tool_calls")) r.calls = m.at("tool_calls");
    r.reasoning_tokens = j.at("usage").at("completion_tokens_details").at("reasoning_tokens");
    return r;
  }
  std::string sse;
  const auto response = client.Post("/v1/chat/completions", httplib::Headers(), b.dump(), "application/json",
                                    [&sse](const char* d, size_t n) {
                                      sse.append(d, n);
                                      return true;
                                    },
                                    nullptr);
  CHECK(response);
  CHECK_EQ(response->status, 200);
  CHECK(sse.find("<|") == std::string::npos);
  for (size_t at = 0, end; (end = sse.find("\n\n", at)) != std::string::npos; at = end + 2) {
    const std::string frame = sse.substr(at, end - at);
    if (frame == "data: [DONE]") continue;
    const json j = json::parse(frame.substr(6));
    if (j.contains("usage") && j.at("usage").is_object())
      r.reasoning_tokens = j.at("usage").at("completion_tokens_details").at("reasoning_tokens");
    if (j.at("choices").empty()) continue;
    const json& c = j.at("choices").at(0);
    const json& d = c.at("delta");
    if (d.contains("reasoning_content") && d.at("reasoning_content").is_string())
      r.reasoning += d.at("reasoning_content").get<std::string>();
    if (d.contains("content") && d.at("content").is_string()) r.content += d.at("content").get<std::string>();
    if (d.contains("tool_calls")) r.calls.push_back(d.at("tool_calls").at(0));
    if (!c.at("finish_reason").is_null()) r.finish = c.at("finish_reason");
  }
  return r;
}

json body(const json& extra, bool stream, bool tools = false) {
  json b = {{"model", "inkling"}, {"messages", kMessages}, {"stream", stream}};
  if (stream) b["stream_options"] = {{"include_usage", true}};
  if (tools) b["tools"] = kTools;
  b.update(extra);
  return b;
}

// The ids the engine was given are the template's render with `kwargs`, then `tail`.
void expect_prompt(Fixture& f, const json& kwargs, const std::string& tail, const json& tools = json()) {
  const std::string want = f.tmpl.t.render(kMessages, tools.is_null() ? ojson() : ojson(tools), true, kwargs) + tail;
  CHECK(f.engine.last_prompt == f.tok.encode(want));
}

void case_off(const std::string& dir) {
  const std::string answer = "Day 2: Sintra by train.<|end_message|>";
  for (const json& off : {json{{"chat_template_kwargs", {{"enable_thinking", false}}}}, json{{"reasoning_effort", "none"}}, json{{"chat_template_kwargs", {{"reasoning_effort", 0}}}}}) {
    for (bool stream : {false, true}) {
      Fixture f(dir);
      f.script(answer);
      const Reply r = post(f, body(off, stream));
      const json effort = off.contains("chat_template_kwargs") && off.at("chat_template_kwargs").contains("reasoning_effort")
                              ? off.at("chat_template_kwargs").at("reasoning_effort")
                              : json("none");
      expect_prompt(f, {{"reasoning_effort", effort}}, kAnswerStart);
      CHECK_EQ(r.content, std::string("Day 2: Sintra by train."));
      CHECK_EQ(r.reasoning, std::string(""));
      CHECK_EQ(r.reasoning_tokens, 0u);
      CHECK_EQ(r.finish, std::string("stop"));
    }
  }
  std::printf("off: enable_thinking false, effort none / 0 - effort 0 rendered, the prompt ends in "
              "an open text block, the reply is the content (body and stream)\n");
}

void case_on(const std::string& dir) {
  const std::string reply =
      "<|message_model|><|content_thinking|>Sintra: Pena first.<|end_message|>"
      "<|message_model|><|content_text|>Day 2: Pena, then lunch.<|end_message|>";
  for (const json& on : {json::object(), json{{"chat_template_kwargs", {{"reasoning_effort", "low"}}}}}) {
    for (bool stream : {false, true}) {
      Fixture f(dir);
      f.script(reply);
      const Reply r = post(f, body(on, stream));
      expect_prompt(f, on.empty() ? json::object() : on.at("chat_template_kwargs"), "");
      CHECK_EQ(r.reasoning, std::string("Sintra: Pena first."));
      CHECK_EQ(r.content, std::string("Day 2: Pena, then lunch."));
      CHECK(r.reasoning_tokens > 0);
      CHECK_EQ(r.finish, std::string("stop"));
    }
  }
  std::printf("on: the template's render as it is; the thinking block is reasoning_content, the text block content "
              "(body and stream)\n");
}

void case_off_call(const std::string& dir) {
  const std::string reply =
      "Searching.<|end_message|><|message_model|>grep<|content_invoke_tool_json|>{\"name\":\"grep\",\"args\":{\"pattern\":\"Sintra\"}}"
      "<|end_message|>";
  for (bool stream : {false, true}) {
    Fixture f(dir);
    f.script(reply);
    const Reply r = post(f, body({{"chat_template_kwargs", {{"enable_thinking", false}}}}, stream, true));
    expect_prompt(f, {{"reasoning_effort", "none"}}, kAnswerStart, kTools);
    CHECK_EQ(r.calls.size(), 1U);
    CHECK_EQ(r.calls.at(0).at("function").at("name"), std::string("grep"));
    CHECK_EQ(r.reasoning, std::string(""));
    CHECK_EQ(r.content, std::string("Searching."));
    CHECK_EQ(r.finish, std::string("tool_calls"));
  }
  std::printf("off with tools: a call block after the text block is a tool call (body and stream)\n");
  for (bool stream : {false, true}) {
    Fixture f(dir);
    f.script(reply);
    const Reply r = post(f, body({{"chat_template_kwargs", {{"enable_thinking", false}}}}, stream));
    CHECK(r.calls.empty());
    CHECK_EQ(r.content, std::string("Searching.grep{\"name\":\"grep\",\"args\":{\"pattern\":\"Sintra\"}}"));
    CHECK_EQ(r.finish, std::string("stop"));
  }
  std::printf("off without tools: the call block is content, finish_reason stop (body and stream)\n");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/tokenizer/inkling2";
  case_off(dir);
  case_on(dir);
  case_off_call(dir);
  std::printf("inkling_server_test OK: 3 cases\n");
  return 0;
}
