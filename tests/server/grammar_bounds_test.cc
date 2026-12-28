// A schema from a client never costs the server more than a refusal (server/grammar.h, server/structured_output.h),
// host only:
//   1. the grammar and its matcher: a rule that reaches itself with nothing written and has a way out is read once;
//      one with no way out, and one that owes text after the reference to itself, is refused; a long row of rules
//      that write nothing costs no call depth, alternatives that all write nothing are opened once, and an ambiguous
//      recursion, which doubles the open stacks with every level, ends in a refusal of what leads on;
//   2. schemas: a $ref to itself, a cycle over two and three $ref, allOf and anyOf that only lead back, an array and
//      an object that must hold themselves - a 400 at the parse of the request, through response_format, a strict
//      tool and the Messages API's output_config; the same schemas with a way out work (A: anyOf[$ref A, string];
//      A -> B -> A; a tree, read 3,000 levels deep);
//   3. size: a schema nested 100,000 deep, a body and a call's arguments nested deeper than the server reads JSON,
//      a schema whose grammar would have millions of rules or elements, one that opens more ways to go on than the
//      matcher keeps - refused; a value a model writes that deep stays text; a chain of 100 schemas that name each
//      other works, and the deepest schema read fits a server thread's stack;
//   4. strict tools under tool_choice required, in both call syntaxes, with a recursive parameter;
//   5. b70-serve over the mock engine: each of the refusals is a 400 on /v1/chat/completions and /v1/messages, and
//      the server answers the next request.
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <pthread.h>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/anthropic.h"
#include "server/chat_qwen4.h"
#include "server/engine_slots.h"
#include "server/grammar.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"
#include "server/structured_output.h"
#include "server/toolcall.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;
using server::grammar::Constraint;
using server::grammar::Elem;
using server::grammar::Grammar;
using server::grammar::GrammarError;
using server::grammar::Matcher;

// `run` is refused with a text that names `part`.
void expect_refused(const std::function<void()>& run, const std::string& part) {
  try {
    run();
  } catch (const std::exception& e) {
    if (std::string(e.what()).find(part) == std::string::npos) {
      std::fprintf(stderr, "refusal '%s' does not name '%s'\n", e.what(), part.c_str());
      std::exit(1);
    }
    return;
  }
  std::fprintf(stderr, "not refused (%s)\n", part.c_str());
  std::exit(1);
}

uint32_t feed(Matcher& m, const std::string& text) {
  uint32_t s = m.start();
  for (const char c : text) s = m.byte(s, static_cast<unsigned char>(c));
  return s;
}

// ---- 1. the grammar and its matcher ----

void case_grammar() {
  {   // X -> X | 'a': the reference back adds nothing
    auto g = std::make_shared<Grammar>();
    const uint32_t x = g->add_rule();
    g->alt(x, {Grammar::ref(x)});
    g->alt(x, {g->byte('a')});
    g->set_root(x);
    g->finish();
    Matcher m(g);
    CHECK(feed(m, "a") != Matcher::kDead);
    CHECK(feed(m, "b") == Matcher::kDead);
    CHECK(feed(m, "aa") == Matcher::kDead);
  }
  {   // ... also behind a rule that may write nothing: X -> W X | 'a', W -> '' | ' '
    auto g = std::make_shared<Grammar>();
    const uint32_t w = g->add_rule(), x = g->add_rule();
    g->alt(w, {});
    g->alt(w, {g->byte(' ')});
    g->alt(x, {Grammar::ref(w), Grammar::ref(x)});
    g->alt(x, {g->byte('a')});
    g->set_root(x);
    g->finish();
    Matcher m(g);
    CHECK(feed(m, "a") != Matcher::kDead);
    CHECK(feed(m, "   a") != Matcher::kDead);
    CHECK(feed(m, " b") == Matcher::kDead);
  }
  {   // X -> X: nothing ends it
    Grammar g;
    const uint32_t x = g.add_rule();
    g.alt(x, {Grammar::ref(x)});
    g.set_root(x);
    expect_refused([&] { g.finish(); }, "no text can follow it to its end");
  }
  {   // A -> B, B -> A
    Grammar g;
    const uint32_t a = g.add_rule(), b = g.add_rule();
    g.alt(a, {Grammar::ref(b)});
    g.alt(b, {Grammar::ref(a)});
    g.set_root(a);
    expect_refused([&] { g.finish(); }, "no text can follow it to its end");
  }
  {   // X -> '[' X ']': it can only go deeper; with a second alternative that ends, the first stays
    Grammar g;
    const uint32_t x = g.add_rule();
    g.alt(x, {g.byte('['), Grammar::ref(x), g.byte(']')});
    g.set_root(x);
    expect_refused([&] { g.finish(); }, "no text can follow it to its end");
    auto ok = std::make_shared<Grammar>();
    const uint32_t y = ok->add_rule();
    ok->alt(y, {ok->byte('['), Grammar::ref(y), ok->byte(']')});
    ok->alt(y, {ok->byte('x')});
    ok->set_root(y);
    ok->finish();
    Matcher m(ok);
    CHECK(feed(m, "[[x]]") != Matcher::kDead);
  }
  {   // an alternative that never ends is left out of a rule that has one that does: X -> D | 'a', D -> '[' D
    auto g = std::make_shared<Grammar>();
    const uint32_t d = g->add_rule(), x = g->add_rule();
    g->alt(d, {g->byte('['), Grammar::ref(d)});
    g->alt(x, {Grammar::ref(d)});
    g->alt(x, {g->byte('a')});
    g->set_root(x);
    g->finish();
    CHECK(g->alts(d).empty());
    Matcher m(g);
    CHECK(feed(m, "a") != Matcher::kDead);
    CHECK(feed(m, "[") == Matcher::kDead);
  }
  {   // X -> X 'a' | 'a': text is owed after the reference back
    Grammar g;
    const uint32_t x = g.add_rule();
    g.alt(x, {Grammar::ref(x), g.byte('a')});
    g.alt(x, {g.byte('a')});
    g.set_root(x);
    expect_refused([&] { g.finish(); }, "refers to itself before the text");
  }
  {   // 60,000 rules in a row that may each write nothing, then 'a': no call depth
    auto g = std::make_shared<Grammar>();
    const uint32_t opt = g->add_rule();
    g->alt(opt, {});
    g->alt(opt, {g->byte('b')});
    std::vector<Elem> row(60000, Grammar::ref(opt));
    row.push_back(g->byte('a'));
    g->set_root(g->seq(row));
    g->finish();
    Matcher m(g);
    CHECK(feed(m, "a") != Matcher::kDead);
    CHECK(feed(m, "bbba") != Matcher::kDead);
    CHECK(feed(m, "c") == Matcher::kDead);
  }
  {   // 48 rules in a row, each of two alternatives that write nothing: one opening each, not 2^48
    auto g = std::make_shared<Grammar>();
    std::vector<Elem> row;
    for (int i = 0; i < 48; ++i) {
      const uint32_t a = g->add_rule(), b = g->add_rule(), either = g->add_rule();
      g->alt(a, {});
      g->alt(b, {});
      g->alt(either, {Grammar::ref(a)});
      g->alt(either, {Grammar::ref(b)});
      row.push_back(Grammar::ref(either));
    }
    row.push_back(g->byte('a'));
    g->set_root(g->seq(row));
    g->finish();
    Matcher m(g);
    CHECK(feed(m, "a") != Matcher::kDead);
  }
  {   // S -> '[' S ']' | '[' S '}' | 'x': every '[' doubles the stacks left open; past kMaxStacks the next is refused
    auto g = std::make_shared<Grammar>();
    const uint32_t s = g->add_rule();
    g->alt(s, {g->byte('['), Grammar::ref(s), g->byte(']')});
    g->alt(s, {g->byte('['), Grammar::ref(s), g->byte('}')});
    g->alt(s, {g->byte('x')});
    g->set_root(s);
    g->finish();
    Matcher m(g);
    CHECK(feed(m, "[[[x]}]") != Matcher::kDead);
    CHECK(feed(m, std::string(8, '[')) != Matcher::kDead);
    CHECK(feed(m, std::string(64, '[')) == Matcher::kDead);
    CHECK(m.states() < 200);
  }
}

// ---- 2. schemas ----

struct Vocab {
  std::vector<std::string> bytes;
  std::vector<uint8_t> marker;
  uint32_t eos = 0, think_open = 0, think_close = 0, call_open = 0, call_close = 0;
  std::shared_ptr<const server::grammar::TokenTable> table;
  uint32_t add(const std::string& b, bool m) {
    bytes.push_back(b);
    marker.push_back(m ? 1 : 0);
    return static_cast<uint32_t>(bytes.size() - 1);
  }
  Vocab() {
    for (int b = 0; b < 256; ++b) add(std::string(1, static_cast<char>(b)), false);
    eos = add("<|im_end|>", true);
    think_open = add("<think>", true);
    think_close = add("</think>", true);
    call_open = add("<tool_call>", true);
    call_close = add("</tool_call>", true);
    table = server::grammar::TokenTable::make(bytes, marker);
  }
};
const Vocab& vocab() {
  static const Vocab v;
  return v;
}

bool walks(const std::shared_ptr<const Grammar>& g, const std::vector<uint32_t>& ids) {
  Constraint c(g, vocab().table);
  for (const uint32_t id : ids) {
    if (!c.row().allows(id)) return false;
    c.advance(id);
  }
  return !c.off();
}

std::vector<uint32_t> text_ids(const std::string& text) {
  std::vector<uint32_t> ids;
  for (const char c : text) ids.push_back(static_cast<uint8_t>(c));
  return ids;
}

// `text` is a whole answer the schema's grammar allows.
bool accepts(const ojson& schema, const std::string& text, bool strict = true) {
  server::OutputSpec spec;
  spec.out.json = true;
  spec.out.schema = schema;
  spec.out.strict = strict;
  spec.markers.eos = {vocab().eos};
  std::vector<uint32_t> ids = text_ids(text);
  ids.push_back(vocab().eos);
  return walks(server::output_grammar(spec), ids);
}

std::string chat_body(const ojson& schema, bool strict) {
  return ojson{{"messages", ojson::array({{{"role", "user"}, {"content", "x"}}})},
               {"response_format", {{"type", "json_schema"}, {"json_schema", {{"name", "s"}, {"strict", strict}, {"schema", schema}}}}}}
      .dump();
}
std::string chat_tool_body(const ojson& parameters) {
  return ojson{{"messages", ojson::array({{{"role", "user"}, {"content", "x"}}})},
               {"tools", ojson::array({{{"type", "function"},
                                        {"function", {{"name", "f"}, {"strict", true}, {"parameters", parameters}}}}})}}
      .dump();
}
std::string messages_body(const ojson& schema) {
  return ojson{{"max_tokens", 64},
               {"messages", ojson::array({{{"role", "user"}, {"content", "x"}}})},
               {"output_config", {{"format", {{"type", "json_schema"}, {"schema", schema}}}}}}
      .dump();
}
std::string messages_tool_body(const ojson& parameters) {
  return ojson{{"max_tokens", 64},
               {"messages", ojson::array({{{"role", "user"}, {"content", "x"}}})},
               {"tools", ojson::array({{{"name", "f"}, {"strict", true}, {"input_schema", parameters}}})}}
      .dump();
}
// A tool's parameters whose required `p` has `schema`; the schema's "$defs" and "#" move with it.
ojson as_parameter(const ojson& schema) {
  ojson params = {{"type", "object"}, {"properties", {{"p", schema}}}, {"required", {"p"}}};
  if (schema.contains("$defs")) params["$defs"] = schema.at("$defs");
  return params;
}

// The schemas nothing can be written for. (`#` is the whole schema; as a tool's parameter the cycle goes through
// "$defs".)
const char* const kEndless[] = {
    R"({"$defs":{"A":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
    R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
    R"({"$defs":{"A":{"$ref":"#/$defs/B"},"B":{"$ref":"#/$defs/C"},"C":{"$ref":"#/$defs/A"}},"$ref":"#/$defs/A"})",
    R"({"$defs":{"A":{"allOf":[{"$ref":"#/$defs/A"}]}},"$ref":"#/$defs/A"})",
    R"({"$defs":{"A":{"anyOf":[{"$ref":"#/$defs/A"},{"$ref":"#/$defs/A"}]}},"$ref":"#/$defs/A"})",
    R"({"$defs":{"A":{"type":"array","items":{"$ref":"#/$defs/A"},"minItems":1}},"$ref":"#/$defs/A"})",
    R"({"$defs":{"A":{"type":"object","properties":{"next":{"$ref":"#/$defs/A"}},"required":["next"]}},"$ref":"#/$defs/A"})",
};

void case_schemas() {
  const char* const kNoValue = "allows no value that can be written";
  for (const char* text : kEndless) {
    const ojson schema = ojson::parse(text);
    for (const bool strict : {true, false}) {
      expect_refused([&] { server::check_schema(schema, strict, "the schema"); }, kNoValue);
      expect_refused([&] { (void)server::parse_request(chat_body(schema, strict), true); }, kNoValue);
    }
    expect_refused([&] { (void)server::parse_request(chat_tool_body(as_parameter(schema)), true); }, kNoValue);
    expect_refused([&] { (void)server::parse_messages(messages_body(schema), server::Sampling{}, nullptr); }, kNoValue);
    expect_refused([&] { (void)server::parse_messages(messages_tool_body(as_parameter(schema)), server::Sampling{}, nullptr); },
                   kNoValue);
  }
  // the whole schema as its own reference
  expect_refused([] { server::check_schema(ojson::parse(R"({"$ref":"#"})"), true, "the schema"); }, kNoValue);
  expect_refused([] { server::check_schema(ojson::parse(R"({"anyOf":[{"$ref":"#"}]})"), true, "the schema"); }, kNoValue);
  // a schema that is not strict reads oneOf as anyOf: the same
  expect_refused([] { server::check_schema(ojson::parse(R"({"oneOf":[{"$ref":"#"}]})"), false, "the schema"); }, kNoValue);

  // with a way out the same shapes work: the reference back adds nothing
  const ojson self_or_string = ojson::parse(R"({"$defs":{"A":{"anyOf":[{"$ref":"#/$defs/A"},{"type":"string"}]}},"$ref":"#/$defs/A"})");
  CHECK(accepts(self_or_string, "\"x\""));
  CHECK(!accepts(self_or_string, "1"));
  (void)server::parse_request(chat_body(self_or_string, true), true);
  (void)server::parse_request(chat_tool_body(as_parameter(self_or_string)), true);
  (void)server::parse_messages(messages_tool_body(as_parameter(self_or_string)), server::Sampling{}, nullptr);
  const ojson two = ojson::parse(R"({"$defs":{"A":{"anyOf":[{"$ref":"#/$defs/B"},{"type":"integer"}]},"B":{"$ref":"#/$defs/A"}},
                                     "$ref":"#/$defs/A"})");
  CHECK(accepts(two, "5"));
  (void)server::parse_request(chat_tool_body(as_parameter(two)), true);
  (void)server::parse_messages(messages_tool_body(as_parameter(two)), server::Sampling{}, nullptr);
  CHECK(!accepts(two, "\"x\""));
  CHECK(accepts(ojson::parse(R"({"anyOf":[{"$ref":"#"},{"type":"boolean"}]})"), "true"));
  CHECK(accepts(ojson::parse(R"({"oneOf":[{"$ref":"#"},{"type":"null"}]})"), "null", /*strict=*/false));
  // an array that must hold itself, beside a string: the array of strings is written
  const ojson nested = ojson::parse(R"({"anyOf":[{"type":"array","items":{"$ref":"#"},"minItems":1},{"type":"string"}]})");
  CHECK(accepts(nested, R"([["a"],"b"])"));
  CHECK(!accepts(nested, "[]"));
  // an optional member of its own type, and a tree read 3,000 levels deep
  const ojson list = ojson::parse(R"({"type":"object","properties":{"next":{"$ref":"#"}},"additionalProperties":false})");
  CHECK(accepts(list, R"({"next":{"next":{}}})"));
  const ojson tree = ojson::parse(R"({"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array",
      "items":{"$ref":"#"}}},"required":["v","kids"],"additionalProperties":false})");
  std::string deep, close;
  for (int i = 0; i < 3000; ++i) {
    deep += R"({"v":1,"kids":[)";
    close += "]}";
  }
  CHECK(accepts(tree, deep + close));
  CHECK(!accepts(tree, deep + close.substr(1)));
}

// ---- 3. size ----

void case_size() {
  // a schema 100,000 schemas deep
  ojson deep = ojson::object();
  for (int i = 0; i < 100000; ++i) {
    ojson outer = ojson::object();
    outer["type"] = "array";
    outer["items"] = std::move(deep);
    deep = std::move(outer);
  }
  for (const bool strict : {true, false})
    expect_refused([&] { server::check_schema(deep, strict, "the schema"); }, "nests more than 512 schemas deep");
  // ... and as a request's text: the body is not read past the depth the server holds JSON at
  std::string open, close;
  for (int i = 0; i < 100000; ++i) {
    open += R"({"type":"array","items":)";
    close += "}";
  }
  const std::string head = R"({"messages":[{"role":"user","content":"x"}],)";
  expect_refused([&] {
    (void)server::parse_request(head + R"("response_format":{"type":"json_schema","json_schema":{"name":"s","schema":)" +
                                    open + "{}" + close + "}}}", true);
  }, "the request body nests more than 256 levels deep");
  expect_refused([&] {
    (void)server::parse_messages(R"({"max_tokens":8,"messages":[{"role":"user","content":"x"}],"output_config":{"format":)"
                                 R"({"type":"json_schema","schema":)" + open + "{}" + close + "}}}",
                                 server::Sampling{}, nullptr);
  }, "the request body nests more than 256 levels deep");
  // brackets inside a string are text
  CHECK(!server::json_nests_past("{\"a\": \"" + std::string(5000, '[') + "\\\"[[\"}"));
  CHECK(server::json_nests_past(std::string(257, '[')));
  CHECK(!server::json_nests_past(std::string(256, '[') + std::string(256, ']') + std::string(256, '[')));
  // a call's arguments, a JSON text inside the body's string
  const std::string arguments = ojson(std::string("{\"a\":") + std::string(5000, '[') + std::string(5000, ']') + "}").dump();
  expect_refused([&] {
    (void)server::parse_request(R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":null,"tool_calls":[)"
                                R"({"id":"c","type":"function","function":{"name":"f","arguments":)" + arguments +
                                    R"(}}]},{"role":"tool","tool_call_id":"c","content":"r"}]})", true);
  }, "tool call arguments nest more than 256 levels deep");
  // ... also in a call without a "function" object, whose arguments Qwen4's renderer parses itself
  const ojson bare = ojson::parse(R"([{"role":"user","content":"x"},{"role":"assistant","content":null,"tool_calls":[)"
                                  R"({"name":"f","arguments":)" + arguments + "}]}]");
  expect_refused([&] { (void)server::qwen4_prompt(bare, ojson(nullptr), server::Qwen4Controls{}); },
                 "tool call arguments nest more than 256 levels deep");
  // a value a model writes that deep stays the text it is; a JSON call that deep is no call
  const std::string written = std::string(100000, '[') + std::string(100000, ']');
  CHECK_EQ(server::convert_value(written, "f", "p", json(nullptr)), ojson(written));
  server::ToolCall call;
  CHECK(!server::parse_json_call("{\"name\": \"f\", \"arguments\": {\"p\": " + written + "}}", json(nullptr), call));
  CHECK(!server::parse_json_call(ojson{{"name", "f"}, {"arguments", "{\"p\": " + written + "}"}}.dump(), json(nullptr), call));

  // a schema whose grammar would hold millions of rules (a rule a character of every bounded string)
  ojson properties = ojson::object();
  for (int i = 0; i < 400; ++i) properties["s" + std::to_string(i)] = {{"type", "string"}, {"maxLength", 10000 - i}};
  for (const bool strict : {true, false})
    expect_refused([&] { server::check_schema(ojson{{"type", "object"}, {"properties", properties}}, strict, "the schema"); },
                   "the schema is too large");
  // a bounded string by itself is fine
  CHECK(accepts(ojson::parse(R"({"type":"string","maxLength":10000})"), "\"" + std::string(10000, 'a') + "\""));
  CHECK(!accepts(ojson::parse(R"({"type":"string","maxLength":10000})"), "\"" + std::string(10001, 'a') + "\""));
  // ... and strings of the same bounds share its rules
  properties.clear();
  for (int i = 0; i < 400; ++i) properties["s" + std::to_string(i)] = {{"type", "string"}, {"maxLength", 10000}};
  server::check_schema(ojson{{"type", "object"}, {"properties", properties}}, true, "the schema");
  // lower bounds: a few rules of 10,000 elements each
  for (int i = 0; i < 400; ++i) properties["s" + std::to_string(i)] = {{"type", "string"}, {"minLength", 10000 - i}};
  expect_refused([&] { server::check_schema(ojson{{"type", "object"}, {"properties", properties}}, true, "the schema"); },
                 "the schema is too large");
  // arrays inside arrays: what an array adds after its items counts
  ojson arrays = {{"type", "string"}};
  for (int i = 0; i < 100; ++i) arrays = ojson{{"type", "array"}, {"items", arrays}, {"maxItems", 10000}};
  expect_refused([&] { server::check_schema(arrays, true, "the schema"); }, "the schema is too large");

  // more ways to go on than the matcher keeps open: refused, at the top and inside a member
  ojson values = ojson::array(), branches = ojson::array();
  for (int i = 0; i < 70000; ++i) {
    values.push_back(i);
    branches.push_back({{"const", i}});
  }
  const auto member = [](const ojson& s) {
    return ojson{{"type", "object"}, {"properties", {{"p", s}}}, {"required", {"p"}}};
  };
  for (const ojson& wide : {ojson{{"enum", values}}, ojson{{"anyOf", branches}}}) {
    expect_refused([&] { (void)server::parse_request(chat_body(wide, true), true); }, "holds more than 64512 entries");
    expect_refused([&] { (void)server::parse_request(chat_tool_body(member(wide)), true); }, "holds more than 64512 entries");
  }
  ojson half = ojson::array(), other = ojson::array();
  for (int i = 0; i < 40000; ++i) {
    half.push_back(i);
    other.push_back(-1 - i);
  }
  expect_refused([&] {
    (void)server::parse_request(chat_body(ojson{{"anyOf", {{{"enum", half}}, {{"enum", other}}}}}, true), true);
  }, "may begin in more than 64512 ways");
  CHECK(accepts(ojson{{"enum", half}}, "39999"));
  CHECK(!accepts(ojson{{"enum", half}}, "40000"));
}

// A chain of `n` schemas in "$defs", each an object whose first member may be a list of the next one and whose other
// `refs - 1` members name schemas of the chain, as a data model's classes that hold each other are exported.
ojson linked(int n, int refs) {
  ojson defs = ojson::object();
  const auto name = [n](int i) { return ojson{{"$ref", "#/$defs/M" + std::to_string(i % n)}}; };
  const ojson null = {{"type", "null"}};
  for (int i = 0; i < n; ++i) {
    ojson p = {{"name", {{"type", "string"}}}};
    p["r0"] = ojson{{"anyOf", ojson::array({ojson{{"type", "array"}, {"items", name(i + 1)}}, null})}};
    for (int j = 1; j < refs; ++j) p["r" + std::to_string(j)] = ojson{{"anyOf", ojson::array({name(i * 7 + j * 13), null})}};
    defs["M" + std::to_string(i)] = ojson{{"type", "object"}, {"properties", p}, {"required", {"name"}},
                                          {"additionalProperties", false}};
  }
  return ojson{{"$defs", defs}, {"$ref", "#/$defs/M0"}};
}

// `run` on a thread with a stack of `bytes`; true when it threw a SchemaError.
bool refused_on_stack(size_t bytes, std::function<void()> run) {
  struct Job {
    std::function<void()> run;
    bool refused = false;
  } job{std::move(run)};
  pthread_attr_t attr;
  CHECK_EQ(pthread_attr_init(&attr), 0);
  CHECK_EQ(pthread_attr_setstacksize(&attr, bytes), 0);
  pthread_t thread;
  CHECK_EQ(pthread_create(&thread, &attr, [](void* p) -> void* {
    Job& j = *static_cast<Job*>(p);
    try {
      j.run();
    } catch (const server::SchemaError&) {
      j.refused = true;
    }
    return nullptr;
  }, &job), 0);
  CHECK_EQ(pthread_join(thread, nullptr), 0);
  pthread_attr_destroy(&attr);
  return job.refused;
}

void case_depth() {
  const ojson models = linked(100, 5);
  CHECK(accepts(models, R"({"name":"a","r0":[{"name":"b","r0":[{"name":"c"}],"r3":null}],"r1":{"name":"d"}})"));
  CHECK(!accepts(models, R"({"name":"a","r0":[{"r0":[]}]})"));
  (void)server::parse_request(chat_body(models, true), true);
  // The deepest schemas read, each kind of nesting the compiler steps through, and the first refused, on 2 MiB: what a
  // server's thread has at the least (glibc's default without a stack limit; with one, the limit, usually 8 MiB).
  const auto chain = [](int links, const std::function<ojson(const ojson&)>& wrap) {
    ojson defs = ojson::object();
    for (int i = 0; i < links; ++i)
      defs["D" + std::to_string(i)] = wrap(ojson{{"$ref", "#/$defs/D" + std::to_string(i + 1)}});
    defs["D" + std::to_string(links)] = {{"type", "array"}, {"items", {{"type", "string"}}}, {"maxItems", 10000}};
    return ojson{{"$defs", defs}, {"$ref", "#/$defs/D0"}};
  };
  const std::pair<int, std::function<ojson(const ojson&)>> kinds[] = {   // the schemas a link is deep, and the link
      {1, [](const ojson& next) { return next; }},
      {2, [](const ojson& next) { return ojson{{"type", "object"}, {"properties", {{"p", next}}}, {"required", {"p"}}}; }},
      {2, [](const ojson& next) { return ojson{{"type", "array"}, {"items", next}}; }},
      {2, [](const ojson& next) { return ojson{{"anyOf", ojson::array({next, {{"type", "null"}}})}}; }},
      {2, [](const ojson& next) { return ojson{{"allOf", ojson::array({next})}}; }},
      {2, [](const ojson& next) { return ojson{{"type", {"object", "null"}}, {"additionalProperties", next}}; }}};
  for (const auto& [deep, wrap] : kinds) {
    const int most = (512 - 3) / deep;   // beside the links: the first "$ref", the last definition and its items
    CHECK(!refused_on_stack(size_t(2) << 20, [&, w = wrap] { server::check_schema(chain(most, w), true, "the schema"); }));
    CHECK(refused_on_stack(size_t(2) << 20, [&, w = wrap] { server::check_schema(chain(most + 1, w), true, "the schema"); }));
  }
}

// ---- 4. strict tools under tool_choice ----

void case_tool_choice() {
  const Vocab& v = vocab();
  const ojson tree = ojson::parse(R"({"$defs":{"T":{"type":"object","properties":{"v":{"type":"integer"},"kids":{"type":"array",
      "items":{"$ref":"#/$defs/T"}}},"required":["v","kids"],"additionalProperties":false}},
      "type":"object","properties":{"p":{"$ref":"#/$defs/T"}},"required":["p"],"additionalProperties":false})");
  const std::string value = R"({"v":1,"kids":[{"v":2,"kids":[]}]})";
  for (const bool required : {false, true}) {
    server::OutputSpec spec;
    spec.out.strict_tools = {"f"};
    spec.tools = ojson::array({{{"type", "function"}, {"function", {{"name", "f"}, {"strict", true}, {"parameters", tree}}}}});
    spec.calls_allowed = true;
    spec.call_required = required;   // tool_choice required, or the tool named
    spec.markers = {v.think_open, v.think_close, v.call_open, v.call_close, {v.eos}};
    const auto call = [&](const std::string& body) {
      std::vector<uint32_t> ids = {v.call_open};
      const std::vector<uint32_t> text = text_ids(body);
      ids.insert(ids.end(), text.begin(), text.end());
      ids.push_back(v.call_close);
      ids.push_back(v.eos);
      return ids;
    };
    spec.calls = server::CallSyntax::QwenXml;
    const auto xml = server::output_grammar(spec);
    CHECK(walks(xml, call("\n<function=f>\n<parameter=p>\n" + value + "\n</parameter>\n</function>\n")));
    CHECK(!walks(xml, call("\n<function=f>\n<parameter=p>\n{\"v\":1}\n</parameter>\n</function>\n")));
    CHECK_EQ(walks(xml, {v.eos}), !required);
    spec.calls = server::CallSyntax::HermesJson;
    const auto hermes = server::output_grammar(spec);
    CHECK(walks(hermes, call("{\"name\": \"f\", \"arguments\": {\"p\":" + value + "}}")));
    CHECK(!walks(hermes, call("{\"name\": \"f\", \"arguments\": {\"p\":{\"v\":1}}}")));
  }
}

// ---- 5. the server ----

// Qwen4's prompt comes in pieces: their joined text encoded.
struct PieceTok : MockTok {
  std::vector<uint32_t> encode_pieces(const std::vector<server::PromptPiece>& pieces, bool) override {
    std::string text;
    for (const server::PromptPiece& p : pieces) text += p.text;
    return encode(text);
  }
};

void case_served() {
  PieceTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  server::Options options;
  options.host = "127.0.0.1";
  options.port = 0;
  options.served_model = "m";
  options.eos_ids = {248046};
  options.chat_format = server::ChatFormat{server::ChatFormat::Kind::Qwen4};   // its renderer parses arguments itself
  EngineSlots server_slots(engine);
  server::Server server({tok, tmpl, engine}, options, &server_slots);
  CHECK(server.start());
  httplib::Client client("127.0.0.1", server.bound_port());
  const auto refused = [&](const char* path, const std::string& body, const std::string& part) {
    const auto response = client.Post(path, body, "application/json");
    CHECK(response);
    if (response->status != 400 || response->body.find(part) == std::string::npos) {
      std::fprintf(stderr, "%s: status %d, body %s\n", path, response->status, response->body.c_str());
      std::exit(1);
    }
  };
  const char* const kNoValue = "allows no value that can be written";
  for (const char* text : kEndless) {
    const ojson schema = ojson::parse(text);
    refused("/v1/chat/completions", chat_body(schema, true), kNoValue);
    refused("/v1/chat/completions", chat_body(schema, false), kNoValue);
    refused("/v1/chat/completions", chat_tool_body(as_parameter(schema)), kNoValue);
    refused("/v1/messages", messages_body(schema), kNoValue);
    refused("/v1/messages", messages_tool_body(as_parameter(schema)), kNoValue);
    // ... whatever the request's tool_choice
    ojson named = ojson::parse(chat_tool_body(as_parameter(schema)));
    named["tool_choice"] = "required";
    refused("/v1/chat/completions", named.dump(), kNoValue);
    named["tool_choice"] = {{"type", "function"}, {"function", {{"name", "f"}}}};
    refused("/v1/chat/completions", named.dump(), kNoValue);
  }
  // a top-level enum of more values than the matcher keeps open
  ojson values = ojson::array();
  for (int i = 0; i < 70000; ++i) values.push_back(i);
  refused("/v1/chat/completions", chat_body(ojson{{"enum", values}}, true), "holds more than 64512 entries");
  refused("/v1/messages", messages_body(ojson{{"enum", values}}), "holds more than 64512 entries");
  // JSON nested too deep in a list of ids and in the arguments of a call without a "function" object
  const std::string nested = std::string(100000, '[') + std::string(100000, ']');
  refused("/detokenize", R"({"tokens":[)" + nested + "]}", "nests more than 256 levels deep");
  refused("/tokenize", R"({"messages":)" + nested + "}", "nests more than 256 levels deep");
  refused("/v1/control/reconfigure", R"({"spec":)" + nested + "}", "nests more than 256 levels deep");
  refused("/v1/chat/completions",
          R"({"messages":[{"role":"user","content":"x"},{"role":"assistant","content":null,"tool_calls":[{"name":"f",)"
          R"("arguments":)" + ojson("{\"a\":" + nested + "}").dump() + R"(}]},{"role":"user","content":"y"}]})",
          "tool call arguments nest more than 256 levels deep");
  std::string open, close;
  for (int i = 0; i < 100000; ++i) {
    open += R"({"type":"array","items":)";
    close += "}";
  }
  refused("/v1/chat/completions",
          R"({"messages":[{"role":"user","content":"x"}],"response_format":{"type":"json_schema","json_schema":{"name":"s",)"
          R"("schema":)" + open + "{}" + close + "}}}",
          "nests more than 256 levels deep");
  refused("/v1/messages",
          R"({"max_tokens":8,"messages":[{"role":"user","content":"x"}],"output_config":{"format":{"type":"json_schema",)"
          R"("schema":)" + open + "{}" + close + "}}}",
          "nests more than 256 levels deep");
  // the server is there for the next request
  engine.script = tok.encode("Paris <|im_end|>");
  const auto response = client.Post("/v1/chat/completions", R"({"messages":[{"role":"user","content":"x"}]})", "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  server.stop();
}

}  // namespace

int main() {
  case_grammar();
  case_schemas();
  case_size();
  case_depth();
  case_tool_choice();
  case_served();
  std::puts("grammar_bounds_test: ok");
  return 0;
}
