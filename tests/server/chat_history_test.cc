// What a chat's history is in the next prompt, host only: a message must reach the model's template as the client
// sent it, or be refused by name.
//   1. numbers: an unsigned integer above 2^63 - 1 and an integer of more than 64 bits keep their digits from the
//      request into Muse's and Qwen4's prompt and from a model's call into the reply (server/json_exact.h); a float is
//      Python's repr;
//   2. the typing of a call's arguments by what the tool's schema allows (server::convert_value): every schema form
//      (a type or a type list, anyOf / oneOf / allOf, $ref, enum, const, nullable) against every kind of text
//      (tests/golden/history/argument_types.json), through the Qwen XML, Muse and Inkling parsers whole and streamed;
//      a strict tool's grammar writes a parameter the way the parser reads it; a parameter written twice;
//   3. roles and parts: `developer` keeps its role where the template has one (Muse Glimmer 1.5) and is `system`
//      elsewhere; a role or a content part Muse's template would leave out is refused by name;
//   4. the Messages API's assistant turn: one message for the templates with one reasoning, one content and one call
//      list a message; for Muse one message a run of thinking, text and calls, so the blocks keep their order -
//      against the template's own render (tests/golden/history/*.prompt.txt, written from chat_template.jinja by
//      Jinja2);
//   5. the shapes clients send: Claude Code's system blocks with cache_control, tool results with is_error, nested
//      parts and an image, results out of order, an empty text block, a redacted thinking block, a trailing assistant
//      turn; opencode's and Cline's string and part contents, empty and null content beside tool_calls, call ids of
//      other formats;
//   6. b70-serve over the mock engine, Muse's format: a reply with reasoning before and after its text holds two
//      thinking blocks, each with its own signature, streamed and not, and the next request's prompt holds the turn
//      as it was generated; a call's typed arguments in the Qwen XML, Muse and Inkling formats on both APIs, whole and
//      streamed.
//   chat_history_test <tests/golden/history>
#include <unistd.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <iterator>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/anthropic.h"
#include "server/chat_muse.h"
#include "server/chat_qwen4.h"
#include "server/engine_slots.h"
#include "server/grammar.h"
#include "server/json_exact.h"
#include "server/mock.h"
#include "server/openai.h"
#include "server/server.h"
#include "server/structured_output.h"
#include "server/toolcall.h"
#include "server/toolcall_inkling2.h"
#include "server/toolcall_muse.h"

namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

std::string slurp(const std::string& path) {
  std::ifstream in(path, std::ios::binary);
  if (!in) {
    std::fprintf(stderr, "cannot read %s\n", path.c_str());
    std::exit(1);
  }
  return std::string((std::istreambuf_iterator<char>(in)), {});
}

void expect_text(const std::string& what, const std::string& got, const std::string& want) {
  if (got == want) return;
  size_t at = 0;
  while (at < got.size() && at < want.size() && got[at] == want[at]) ++at;
  std::fprintf(stderr, "%s differs at byte %zu:\n  got : %s\n  want: %s\n", what.c_str(), at, got.c_str(), want.c_str());
  std::exit(1);
}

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

// Muse's prompt after its system turn, on a fixed date.
std::string muse_tail(const ojson& messages, const ojson& tools = nullptr) {
  server::MuseControls controls;
  controls.current_date = "2026-12-24";
  const std::string prompt = server::muse_prompt(messages, tools, controls);
  return prompt.substr(prompt.find("<|eot|>") + 7);
}

std::string qwen4_text(const ojson& messages, const ojson& tools = nullptr) {
  std::string out;
  for (const server::PromptPiece& p : server::qwen4_prompt(messages, tools, server::qwen4_controls(json::object(), nullptr)))
    out += p.text;
  return out;
}

bool has(const std::string& text, const std::string& part) { return text.find(part) != std::string::npos; }

// A thinking block comes back with the text it was sent with (the server's store does the same for a block it signed).
const server::ThinkingRestore kKeepThinking = [](const server::ThinkingIn& in) {
  server::ThinkingKept kept;
  kept.keep = !in.redacted;
  kept.text = in.text;
  return kept;
};

// ---- 1. numbers ----

const char* const kNumbers =
    R"({"n":18446744073709551615,"big":100000000000000000000,"neg":-100000000000000000000,"f":1e15,"g":1.10,)"
    R"("nested":{"big":[100000000000000000000],"u":18446744073709551615}})";

void case_numbers() {
  // the parse keeps what nlohmann::json keeps, and the digits of an integer of more than 64 bits
  const ojson v = server::parse_exact(kNumbers);
  CHECK(v.at("n").is_number_unsigned());
  CHECK(server::is_big_integer(v.at("big")));
  CHECK_EQ(server::big_integer_digits(v.at("neg")), std::string("-100000000000000000000"));
  CHECK(v.at("f").is_number_float());
  CHECK_EQ(server::dump_exact(v),
           std::string(R"({"n":18446744073709551615,"big":100000000000000000000,"neg":-100000000000000000000,)"
                       R"("f":1e+15,"g":1.1,"nested":{"big":[100000000000000000000],"u":18446744073709551615}})"));
  CHECK(server::parse_exact("{\"a\":").is_discarded());
  CHECK(server::parse_exact("{} x").is_discarded());
  // a repeated key keeps its first place and its last value, as nlohmann's own parse
  CHECK_EQ(server::dump_exact(server::parse_exact(R"({"a":1,"b":2,"a":[3]})")), std::string(R"({"a":[3],"b":2})"));
  // every other text parses to the value nlohmann::json reads
  for (const char* text : {R"({"a":[1,-2,3.5,true,null,"x\u00e9",{"b":{}}],"c":[]})", "[]", "7", "\"s\"", "-0", "1e400"}) {
    const ojson plain = ojson::parse(text, nullptr, false);
    const ojson exact = server::parse_exact(text);
    CHECK_EQ(plain.is_discarded(), exact.is_discarded());
    if (!plain.is_discarded()) CHECK_EQ(plain, exact);
  }
  CHECK_EQ(server::without_big_integers(v).at("nested").at("big").at(0), ojson(1e20));
  CHECK_EQ(server::python_float_repr(1e15), std::string("1000000000000000.0"));
  CHECK_EQ(server::python_float_repr(1e16), std::string("1e+16"));
  CHECK_EQ(server::python_float_repr(1e-5), std::string("1e-05"));
  CHECK_EQ(server::python_float_repr(-0.0), std::string("-0.0"));

  // a chat request's arguments string, into Qwen4's prompt as the release's json.dumps writes it
  const std::string body = std::string(R"({"messages":[{"role":"user","content":"Count."},{"role":"assistant","content":"",)") +
                           R"("tool_calls":[{"id":"call_a","type":"function","function":{"name":"count","arguments":)" +
                           json(kNumbers).dump() + R"(}}]},{"role":"tool","tool_call_id":"call_a","content":"1"}]})";
  const server::Request r = server::parse_request(body, true);
  const std::string qwen4 = qwen4_text(r.messages);
  CHECK(has(qwen4, "<parameter=n>\n18446744073709551615\n</parameter>\n"));
  CHECK(has(qwen4, "<parameter=big>\n100000000000000000000\n</parameter>\n"));
  CHECK(has(qwen4, "<parameter=neg>\n-100000000000000000000\n</parameter>\n"));
  CHECK(has(qwen4, "<parameter=f>\n1000000000000000.0\n</parameter>\n"));
  CHECK(has(qwen4, "<parameter=g>\n1.1\n</parameter>\n"));
  CHECK(has(qwen4, "<parameter=nested>\n{\"big\": [100000000000000000000], \"u\": 18446744073709551615}\n</parameter>\n"));
  // ... and into Muse's (the whole prompt is case_openai_shapes')
  const std::string muse = muse_tail(r.messages);
  CHECK(has(muse, "<atem:parameter name=\"n\">18446744073709551615</atem:parameter>"));
  CHECK(has(muse, "<atem:parameter name=\"big\">100000000000000000000</atem:parameter>"));

  // a number the model wrote, to the client: the digits it wrote, in both APIs' replies
  const json tools = json::parse(R"([{"type":"function","function":{"name":"count","parameters":{"type":"object",
    "properties":{"n":{"type":"integer"},"big":{"type":"integer"},"s":{"type":"string"}}}}}])");
  const server::ParsedOutput qwen = server::parse_output(
      "<tool_call>\n<function=count>\n<parameter=n>\n18446744073709551615\n</parameter>\n<parameter=big>\n"
      "100000000000000000000\n</parameter>\n<parameter=s>\n100000000000000000000\n</parameter>\n</function>\n</tool_call>",
      false, tools);
  CHECK_EQ(qwen.tool_calls.size(), 1u);
  const char* const kWritten = R"({"n":18446744073709551615,"big":100000000000000000000,"s":"100000000000000000000"})";
  CHECK_EQ(server::dump_exact(qwen.tool_calls[0].arguments), std::string(kWritten));
  server::Request chat;
  chat.chat = true;
  const json reply = json::parse(server::completion_body(chat, "id", 0, "", "tool_calls", server::Usage{}, nullptr, nullptr, &qwen));
  CHECK_EQ(reply.at("choices").at(0).at("message").at("tool_calls").at(0).at("function").at("arguments"), json(kWritten));
  const std::string message = server::message_body(
      "msg", "m", {{server::Delta::Call, "", "", qwen.tool_calls[0]}}, false, server::stop_reason("tool_calls", ""), server::Usage{});
  CHECK(has(message, std::string("\"input\":") + kWritten));
  server::MessagesStream stream("msg", "m", false, nullptr);
  server::Delta call;
  call.kind = server::Delta::Call;
  call.call = qwen.tool_calls[0];
  CHECK(has(stream.delta(call), json(kWritten).dump()));
  // the client sends the call back: the prompt holds the text the model wrote
  ojson echoed = ojson::parse(R"([{"role":"user","content":"Count."},{"role":"assistant","content":"","tool_calls":[
    {"id":"c","type":"function","function":{"name":"count"}}]}])");
  echoed[1]["tool_calls"][0]["function"]["arguments"] = server::parse_exact(kWritten);
  CHECK(has(qwen4_text(echoed), "<function=count>\n<parameter=n>\n18446744073709551615\n</parameter>\n<parameter=big>\n"
                                "100000000000000000000\n</parameter>\n<parameter=s>\n100000000000000000000\n</parameter>\n</function>\n"));
}

// ---- 2. the typing of arguments ----

// A tool `f` whose one parameter `p` has `schema`, `defs` being the parameters' "$defs".
json one_tool(const json& schema, const json& defs, bool strict = false) {
  json fn = {{"name", "f"},
             {"parameters", {{"type", "object"}, {"$defs", defs}, {"properties", {{"p", schema}}}, {"required", {"p"}}}}};
  if (strict) fn["strict"] = true;
  return json::array({{{"type", "function"}, {"function", fn}}});
}

std::string qwen_call(const std::string& text) {
  return "<tool_call>\n<function=f>\n<parameter=p>\n" + text + "\n</parameter>\n</function>\n</tool_call>";
}
std::string muse_call(const std::string& text) {
  return " to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n<atem:parameter name=\"p\">" + text +
         "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
}
std::string inkling_call(const std::string& value) {
  return "<|message_model|>f<|content_invoke_tool_json|>{\"name\":\"f\",\"args\":{\"p\":" + value + "}}<|end_message|>";
}

// The one call of `text` read by `parser`, whole or a byte at a time: the JSON text of its `p`.
std::string read_p(server::OutputParser&& parser, const std::string& text, bool streamed) {
  std::vector<server::Delta> deltas;
  const auto take = [&deltas](std::vector<server::Delta> more) {
    deltas.insert(deltas.end(), more.begin(), more.end());
  };
  if (streamed)   // (a marker's two-byte code is one piece, as a marker is one id)
    for (size_t at = 0, n; at < text.size(); at += n) take(parser.push(text.substr(at, n = text[at] == '\xFF' ? 2 : 1)));
  else
    take(parser.push(text));
  take(parser.finish());
  std::string out = "no call";
  for (const server::Delta& d : deltas)
    if (d.kind == server::Delta::Call) out = server::dump_exact(d.call.arguments.at("p"));
  return out;
}

// A vocabulary of every byte and the markers a Qwen XML output grammar names.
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

// The strict tool's grammar lets the model write `call` between the call's markers.
bool call_writes(const std::shared_ptr<const server::grammar::Grammar>& g, const Vocab& v, const std::string& call) {
  std::vector<uint32_t> ids = {v.call_open};
  for (const char c : call) ids.push_back(static_cast<uint8_t>(c));
  ids.push_back(v.call_close);
  ids.push_back(v.eos);
  server::grammar::Constraint c(g, v.table);
  for (const uint32_t id : ids) {
    if (!c.row().allows(id)) return false;
    c.advance(id);
  }
  return !c.off();
}

// ... and `text` as the value of `p`.
bool grammar_writes(const std::shared_ptr<const server::grammar::Grammar>& g, const Vocab& v, const std::string& text) {
  return call_writes(g, v, "\n<function=f>\n<parameter=p>\n" + text + "\n</parameter>\n</function>\n");
}

void case_argument_types(const std::string& dir) {
  // The matrix of tests/golden/history/argument_types.json (the rule written out in Python: every schema form
  // against every text), through convert_value and through the Qwen XML and Muse parsers, whole and streamed.
  const json golden = json::parse(slurp(dir + "/argument_types.json"));
  const json& defs = golden.at("root").at("$defs");
  size_t rows = 0;
  for (const json& row : golden.at("text")) {
    const std::string name = row.at("name"), text = row.at("text");
    const json tools = one_tool(row.at("schema"), defs);
    const std::string want = server::dump_exact(server::parse_exact(row.at("want").get<std::string>()));
    const std::string what = "schema '" + name + "', text '" + text + "'";
    expect_text(what, server::dump_exact(server::convert_value(text, "f", "p", tools)), want);
    for (const bool streamed : {false, true}) {
      expect_text(what + " (Qwen XML)", read_p(server::OutputStream(false, tools), qwen_call(text), streamed), want);
      expect_text(what + " (Muse)", read_p(server::MuseOutputStream(tools), server::muse_marked(muse_call(text)), streamed), want);
    }
    ++rows;
  }
  CHECK(rows >= 500);
  // ... and the calls that are JSON (Inkling's blocks, Kolibri's hermes calls): the value is the one the model wrote;
  // one that is no string where the schema allows a string only is its JSON text, a null stays null where the schema
  // allows null
  rows = 0;
  for (const json& row : golden.at("json")) {
    const json tools = one_tool(row.at("schema"), defs);
    const std::string value = row.at("value").dump(), want = server::dump_exact(server::parse_exact(row.at("want").dump()));
    const std::string what = "schema '" + row.at("name").get<std::string>() + "', JSON value " + value;
    for (const bool streamed : {false, true})
      expect_text(what + " (Inkling)", read_p(server::Inkling2OutputStream(tools), inkling_call(value), streamed), want);
    server::ToolCall call;
    CHECK(server::parse_json_call("{\"name\": \"f\", \"arguments\": {\"p\": " + value + "}}", tools, call));
    expect_text(what + " (hermes JSON)", server::dump_exact(call.arguments.at("p")), want);
    ++rows;
  }
  CHECK(rows >= 200);
  // a long integer in a JSON call keeps its digits
  expect_text("Inkling's long integer",
              read_p(server::Inkling2OutputStream(one_tool({{"type", "integer"}}, defs)), inkling_call("100000000000000000000"), true),
              "100000000000000000000");

  // A strict tool: the grammar and the parser read a schema the same way. A parameter the parser reads as text is
  // written as raw text - every text may be written and comes back as that text (`null` as null where the schema
  // allows it), or, where the schema lists its values, exactly those may. Any other parameter is a JSON literal:
  // whatever the grammar lets the model write comes back as that JSON value.
  const Vocab v;
  // the grammar of the one strict tool `f` with these parameters, under tool_choice auto or required / the tool named
  const auto tool_grammar = [&v](const json& tools, bool required) {
    server::OutputSpec spec;
    spec.out.strict_tools = {"f"};
    spec.tools = ojson::parse(tools.dump());
    spec.calls = server::CallSyntax::QwenXml;
    spec.calls_allowed = true;
    spec.call_required = required;
    spec.markers = {v.think_open, v.think_close, v.call_open, v.call_close, {v.eos}};
    return server::output_grammar(spec);
  };
  const std::vector<std::string> texts = {"abc", "123", "1.5", "true", "null", "[1]", "{\"a\": 1}", "\"q\"", "\"src/a.cc\"",
                                          "src/a.cc", "", "fast", "1", "42", "a"};
  size_t strict = 0, raw = 0, literal = 0;
  std::string last;
  for (const json& row : golden.at("text")) {
    const std::string name = row.at("name");
    if (name == last) continue;
    last = name;
    const json& schema = row.at("schema");
    for (const bool required : {false, true}) {
      std::shared_ptr<const server::grammar::Grammar> g;
      try {
        g = tool_grammar(one_tool(schema, defs, true), required);
      } catch (const server::SchemaError&) {
        continue;   // a schema the strict grammar refuses (a $ref that leads nowhere or only to itself, an unknown type)
      }
      ++strict;
      const json tools = one_tool(schema, defs);
      const auto form = server::text_form(schema, tools[0].at("function").at("parameters"));
      for (const std::string& text : texts) {
        const bool writes = grammar_writes(g, v, text);
        const std::string what = "strict schema '" + name + "', text '" + text + "'";
        const std::string got = read_p(server::OutputStream(false, tools), qwen_call(text), true);
        if (form) {
          const bool may = !form->listed || form->listed->empty() || std::ranges::find(*form->listed, text) != form->listed->end();
          if (writes != may) {
            std::fprintf(stderr, "%s: the grammar %s it\n", what.c_str(), writes ? "writes" : "refuses");
            std::exit(1);
          }
          if (!writes) continue;
          // the client gets the text, never a quoted or re-typed form of it; `null` is null exactly where the schema
          // allows null
          expect_text(what, got, form->null && text == "null" ? "null" : json(text).dump());
          ++raw;
        } else if (writes) {
          expect_text(what, got, server::dump_exact(server::parse_exact(text)));
          ++literal;
        }
      }
    }
  }
  std::printf("strict tools: %zu grammars, %zu raw texts and %zu JSON literals written and read back\n", strict, raw, literal);
  CHECK(strict >= 40);
  CHECK(raw >= 80);
  CHECK(literal >= 60);
  // the forms a strict tool's string parameter comes in are all raw text, on the Messages API as well (a strict schema
  // may not use oneOf)
  for (const char* form : {R"({"anyOf":[{"type":"string"},{"type":"null"}]})",
                           R"({"$ref":"#/$defs/M"})", R"({"allOf":[{"$ref":"#/$defs/M"}]})", R"({"enum":["fast","1"]})",
                           R"({"const":"fast"})", R"({"type":"string","nullable":true})"}) {
    const json schema = json::parse(form);
    CHECK(server::text_form(schema, json{{"$defs", defs}}));
    const server::Request r = server::parse_messages(
        json{{"messages", json::array({{{"role", "user"}, {"content", "x"}}})},
             {"tools", json::array({{{"name", "f"}, {"strict", true},
                                     {"input_schema", one_tool(schema, defs)[0].at("function").at("parameters")}}})}}.dump(),
        server::Sampling{}, nullptr);
    CHECK(r.structured.strict_tools == std::vector<std::string>{"f"});
  }
  // a schema that leads back to itself many times over is read once
  json wide = json::array();
  for (int i = 0; i < 64; ++i) wide.push_back({{"$ref", "#/$defs/X"}});
  CHECK(!server::text_form({{"$ref", "#/$defs/X"}}, {{"$defs", {{"X", {{"anyOf", wide}}}}}}));

  // A length limit bounds the raw text, counted in characters, wherever the schema writes it: on the parameter, inside
  // anyOf beside null (as pydantic writes an optional bounded string), behind a $ref, inside an allOf of one. `null`
  // stays possible where the schema allows it, whatever the limits.
  const json limits = json::parse(R"({"S":{"type":"string","minLength":2,"maxLength":5}})");
  const std::string e = "\xC3\xA9";   // one character, two bytes
  for (const char* form : {R"({"type":"string","minLength":2,"maxLength":5})", R"({"$ref":"#/$defs/S"})",
                           R"({"allOf":[{"$ref":"#/$defs/S"}]})", R"({"anyOf":[{"$ref":"#/$defs/S"},{"type":"null"}]})",
                           R"({"anyOf":[{"type":"string","minLength":2,"maxLength":5},{"type":"null"}]})"}) {
    const json schema = json::parse(form);
    const json tools = one_tool(schema, limits);
    const bool null = std::string(form).find("null") != std::string::npos;
    for (const bool required : {false, true}) {
      const auto g = tool_grammar(one_tool(schema, limits, true), required);
      for (const std::string& ok : {std::string("ab"), std::string("abcde"), e + e + e + e + e, std::string("a\n<b"), std::string("\n</p")}) {
        CHECK(grammar_writes(g, v, ok));
        expect_text(std::string(form) + " '" + ok + "'", read_p(server::OutputStream(false, tools), qwen_call(ok), true), json(ok).dump());
      }
      for (const std::string& bad : {std::string("a"), std::string(""), std::string("abcdef"), e + e + e + e + e + e})
        CHECK(!grammar_writes(g, v, bad));
      CHECK_EQ(grammar_writes(g, v, "null"), true);   // four characters: within the limits as text too
    }
    // (null where the limits would not let its four characters through)
    json tight = schema;
    if (null && tight.at("anyOf")[0].contains("maxLength")) {
      tight["anyOf"][0]["maxLength"] = 3;
      const auto g = tool_grammar(one_tool(tight, limits, true), false);
      CHECK(grammar_writes(g, v, "null"));
      CHECK(!grammar_writes(g, v, "abcd"));
      expect_text("null beside a tight limit", read_p(server::OutputStream(false, one_tool(tight, limits)), qwen_call("null"), true), "null");
    }
  }
  // every short text, and the same behind all but the last byte of the text that closes the value, against a count of
  // its characters
  {
    const std::vector<std::string> chars = {"x", "\n", "<", e};
    std::vector<std::pair<std::string, uint32_t>> all = {{"", 0}};
    for (size_t at = 0; at < all.size(); ++at)
      if (all[at].second < 5)
        for (const std::string& c : chars) all.push_back({all[at].first + c, all[at].second + 1});
    const std::string close = "\n</parameter";
    size_t checked = 0;
    for (const uint32_t shift : {0u, uint32_t(close.size())})
      for (uint32_t min = 0; min <= 4; ++min)
        for (uint32_t max = std::max(min, 1u); max <= 5; ++max) {
          const json schema = {{"type", "string"}, {"minLength", min + shift}, {"maxLength", max == 5 ? 5000 : max + shift}};
          const auto g = tool_grammar(one_tool(schema, limits, true), false);
          for (const auto& [text, n] : all) {
            if (shift && n > 3) continue;
            const bool may = n >= min && (max == 5 || n <= max);
            if (grammar_writes(g, v, (shift ? close : "") + text) != may) {
              std::fprintf(stderr, "raw text of %u..%u characters, shift %u: '%s' (%u)\n", min, max, shift, text.c_str(), n);
              std::exit(1);
            }
            ++checked;
          }
        }
    std::printf("raw text limits: %zu texts checked\n", checked);
  }
  // parameters of the same limits share their rules, so twelve of 1,024 characters are all held to them; of twelve
  // different limits the last ones find no room and are not enforced
  for (const bool same : {true, false}) {
    json tools = one_tool({{"type", "string"}, {"maxLength", 1000}}, limits, true);
    json& params = tools[0]["function"]["parameters"];
    std::string call = "\n<function=f>\n";
    json properties = json::object();
    for (int i = 0; i < 12; ++i) {
      const std::string name = std::string("a") + char('a' + i);
      properties[name] = {{"type", "string"}, {"maxLength", same ? 1000 : 1000 + i}};
      call += "<parameter=" + name + ">\n" + std::string(i == 11 ? 1012 : 1000, 'x') + "\n</parameter>\n";
    }
    params["properties"] = properties;
    params["required"] = json::array();
    const auto g = tool_grammar(tools, false);
    CHECK_EQ(call_writes(g, v, call + "</function>\n"), !same);
  }
  // a limit of more characters than the grammar counts is not enforced, and is no refusal
  {
    const json schema = json::parse(R"({"anyOf":[{"type":"string","maxLength":5000},{"type":"null"}]})");
    CHECK(grammar_writes(tool_grammar(one_tool(schema, limits, true), false), v, std::string(6000, 'a')));
  }
  // an enum of a string type that lists null: null is no value of it, so `null` cannot be written (it would be read
  // as the text)
  {
    const json schema = json::parse(R"({"type":"string","enum":["a",null]})");
    const auto g = tool_grammar(one_tool(schema, limits, true), false);
    CHECK(grammar_writes(g, v, "a"));
    CHECK(!grammar_writes(g, v, "null"));
    CHECK(server::text_form(schema, json::object())->listed == std::vector<std::string>{"a"});
  }
  // beside integer without number a text with a fraction or an exponent stays the text: a version keeps its zero
  CHECK_EQ(server::convert_value("1.10", "f", "p", one_tool(json::parse(R"({"type":["string","integer"]})"), defs)), ojson("1.10"));
  CHECK_EQ(server::convert_value("110", "f", "p", one_tool(json::parse(R"({"type":["string","integer"]})"), defs)), ojson(110));
  CHECK_EQ(server::convert_value("1.10", "f", "p", one_tool(json::parse(R"({"type":["string","number"]})"), defs)), ojson(1.1));

  // a parameter written twice: its last value, at its first place
  const json two = json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object","properties":{
    "body":{"anyOf":[{"type":"string"},{"type":"null"}]},"flag":{"type":"boolean"},"plain":{"type":"string"},
    "count":{"type":"integer"}}}}}])");
  const server::ParsedOutput qwen = server::parse_output(
      "<tool_call>\n<function=write>\n<parameter=body>\n{\"a\": 1}\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n"
      "<parameter=plain>\nfirst\n</parameter>\n<parameter=count>\n1\n</parameter>\n<parameter=plain>\nsecond\n</parameter>\n"
      "</function>\n</tool_call>",
      false, two);
  CHECK_EQ(qwen.tool_calls.size(), 1u);
  CHECK_EQ(qwen.tool_calls[0].arguments.dump(), std::string(R"({"body":"{\"a\": 1}","flag":true,"plain":"second","count":1})"));
}

// ---- 3. roles and parts ----

void case_roles() {
  const std::string body = R"({"messages":[{"role":"developer","content":"Be brief."},{"role":"user","content":"Hi."},
    {"role":"assistant","content":"Hello."},{"role":"developer","content":"Mid-chat note."},{"role":"user","content":"Go on."}]})";
  // a template that knows `system` only reads the developer messages as system messages ...
  const server::Request plain = server::parse_request(body, true);
  CHECK_EQ(plain.messages[0].at("role"), ojson("system"));
  CHECK_EQ(plain.messages[3].at("role"), ojson("system"));
  CHECK(has(qwen4_text(plain.messages), "<|im_start|>system\nMid-chat note.<|im_end|>\n"));
  // ... and Muse's writes its developer role: the first as the system turn's instructions, a later one as itself
  const server::Request muse = server::parse_request(body, true, server::Sampling{}, /*developer_role=*/true);
  CHECK_EQ(muse.messages[0].at("role"), ojson("developer"));
  CHECK_EQ(muse.messages[3].at("role"), ojson("developer"));
  server::MuseControls controls;
  controls.current_date = "2026-12-24";
  const std::string prompt = server::muse_prompt(muse.messages, nullptr, controls);
  CHECK(has(prompt.substr(0, prompt.find("<|eot|>")), "\n\nBe brief.\n\n"));
  expect_text("Muse's prompt with developer messages", prompt.substr(prompt.find("<|eot|>") + 7),
              "<|start|>user<|message|>Hi.<|eot|><|start|>assistant to=user<|message|>Hello.<|eot|>"
              "<|start|>developer<|message|>Mid-chat note.<|eot|><|start|>user<|message|>Go on.<|eot|><|start|>assistant");
  // the same request with the role renamed is another prompt: a system message in its place
  CHECK(has(muse_tail(plain.messages), "<|start|>system<|message|>Mid-chat note.<|eot|>"));

  // a role Muse's template writes nothing for is refused by name, with its place
  const auto with_role = [](const char* role) {
    return ojson::array({{{"role", "user"}, {"content", "Hi."}}, {{"role", role}, {"content", "x"}}});
  };
  expect_refused([&] { (void)muse_tail(with_role("function")); }, "messages[1]: a message of role 'function'");
  expect_refused([&] { (void)muse_tail(with_role("")); }, "role ''");
  // ... as Qwen4's encoder refuses it
  expect_refused([&] { (void)qwen4_text(with_role("function")); }, "unsupported message role 'function'");
  // a content part of another type than the template's that holds a text is read as that text; one without is refused
  const auto with_part = [](const ojson& part) {
    return ojson::array({{{"role", "user"}, {"content", ojson::array({{{"type", "text"}, {"text", "a"}}, part})}}});
  };
  CHECK(has(muse_tail(with_part({{"type", "input_text"}, {"text", "b"}})), "<|start|>user<|message|>ab<|eot|>"));
  CHECK(has(muse_tail(with_part({{"text", "b"}})), "<|start|>user<|message|>ab<|eot|>"));
  CHECK(has(muse_tail(with_part({{"type", "refusal"}, {"text", "b"}})), "<|start|>user<|message|>ab<|eot|>"));
  expect_refused([&] { (void)muse_tail(with_part({{"type", "file"}, {"file_id", "f"}})); }, "content part of type 'file' holds no text");
  // an assistant's refusal part, as the OpenAI SDK's types hold it, is its text for every model
  const server::Request refusal = server::parse_request(
      R"({"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":[{"type":"text","text":"No. "},
          {"type":"refusal","refusal":"I cannot."}]},{"role":"user","content":"Why?"}]})", true);
  CHECK_EQ(refusal.messages[1].at("content")[1], (ojson{{"type", "text"}, {"text", "I cannot."}}));
  CHECK(has(muse_tail(refusal.messages), "<|start|>assistant to=user<|message|>No. I cannot.<|eot|>"));
  // a reasoning part of an assistant message that names no reasoning is its message to self; elsewhere it is left out
  const ojson reasoning = ojson::parse(R"([{"role":"user","content":[{"type":"reasoning","text":"not mine"},{"type":"text","text":"Q"}]},
    {"role":"assistant","content":[{"type":"reasoning","text":"Think."},{"type":"text","text":"A"}]},
    {"role":"assistant","reasoning_content":"Kept.","content":[{"type":"thinking","text":"Twice."},{"type":"text","text":"B"}]},
    {"role":"user","content":"Next"}])");
  expect_text("Muse's prompt with reasoning parts", muse_tail(reasoning),
              "<|start|>user<|message|>Q<|eot|><|start|>assistant to=self<|message|>Think.<|eom|><|start|>assistant to=user"
              "<|message|>A<|eot|><|start|>assistant to=self<|message|>Kept.<|eom|><|start|>assistant to=user<|message|>B<|eot|>"
              "<|start|>user<|message|>Next<|eot|><|start|>assistant");
  // ... and one that holds its text under another key, as a request: Muse's template gets it as the reasoning, any
  // other template's content is left without it
  const std::string keyed = R"({"messages":[{"role":"user","content":"Q"},
    {"role":"assistant","content":[{"type":"thinking","thinking":"Deep."},{"type":"redacted_thinking","data":"xx"},
                                   {"type":"text","text":"A"}]},
    {"role":"assistant","content":[{"type":"reasoning","summary":[{"type":"summary_text","text":"S1"},{"text":"S2"}]},
                                   {"type":"text","text":"B"}]},
    {"role":"user","content":"Next"}]})";
  const server::Request for_muse = server::parse_request(keyed, true, server::Sampling{}, /*developer_role=*/true);
  expect_text("Muse's prompt with keyed reasoning parts", muse_tail(for_muse.messages),
              "<|start|>user<|message|>Q<|eot|><|start|>assistant to=self<|message|>Deep.<|eom|><|start|>assistant to=user"
              "<|message|>A<|eot|><|start|>assistant to=self<|message|>S1\n\nS2<|eom|><|start|>assistant to=user<|message|>B<|eot|>"
              "<|start|>user<|message|>Next<|eot|><|start|>assistant");
  const server::Request for_others = server::parse_request(keyed, true);
  CHECK_EQ(for_others.messages[1].at("content"), ojson::array({{{"type", "text"}, {"text", "A"}}}));
  CHECK_EQ(for_others.messages[2].at("content"), ojson::array({{{"type", "text"}, {"text", "B"}}}));
}

// ---- 4. the Messages API's assistant turn ----

const char* const kTurn = R"({"model":"m","max_tokens":64,"messages":[
  {"role":"user","content":"Read both files."},
  {"role":"assistant","content":[
    {"type":"thinking","thinking":"The source first.","signature":"s1"},
    {"type":"text","text":"Looking."},
    {"type":"thinking","thinking":"Then its header.","signature":"s2"},
    {"type":"tool_use","id":"toolu_01","name":"read","input":{"path":"a.cc"}},
    {"type":"text","text":"And the header."},
    {"type":"tool_use","id":"toolu_02","name":"read","input":{"path":"a.h"}}]},
  {"role":"user","content":[
    {"type":"tool_result","tool_use_id":"toolu_02","content":"H"},
    {"type":"tool_result","tool_use_id":"toolu_01","content":[{"type":"text","text":"C"}]},
    {"type":"text","text":"<system-reminder>ok</system-reminder>"}]}]})";

void case_turn_order(const std::string& dir) {
  // Muse: every block where the model wrote it, as consecutive assistant messages
  const server::Request muse = server::parse_messages(kTurn, server::Sampling{}, kKeepThinking, /*turn_order=*/true);
  const ojson want = ojson::parse(R"([
    {"role":"user","content":"Read both files."},
    {"role":"assistant","content":"Looking.","reasoning_content":"The source first.","recipient":"commentary"},
    {"role":"assistant","content":"","reasoning_content":"Then its header.","tool_calls":[
      {"id":"toolu_01","type":"function","function":{"name":"read","arguments":{"path":"a.cc"}}}]},
    {"role":"assistant","content":"And the header.","tool_calls":[
      {"id":"toolu_02","type":"function","function":{"name":"read","arguments":{"path":"a.h"}}}]},
    {"role":"tool","tool_call_id":"toolu_02","content":"H"},
    {"role":"tool","tool_call_id":"toolu_01","content":"C"},
    {"role":"user","content":"<system-reminder>ok</system-reminder>"}])");
  expect_text("the Messages turn in order", muse.messages.dump(), want.dump());
  expect_text("Muse's prompt of it", muse_tail(muse.messages), slurp(dir + "/muse_turn_order.prompt.txt"));

  // the other templates: one message, the text of both blocks before both calls
  const server::Request one = server::parse_messages(kTurn, server::Sampling{}, kKeepThinking);
  CHECK_EQ(one.messages.size(), 5u);
  CHECK_EQ(one.messages[1].at("content"), ojson("Looking.\n\nAnd the header."));
  CHECK_EQ(one.messages[1].at("reasoning_content"), ojson("The source first.\n\nThen its header."));
  CHECK_EQ(one.messages[1].at("tool_calls").size(), 2u);
  CHECK(!one.messages[1].contains("recipient"));
  CHECK(has(qwen4_text(one.messages),
            "<think>The source first.\n\nThen its header.</think>Looking.\n\nAnd the header.<tool_call>\n<function=read>\n"
            "<parameter=path>\na.cc\n</parameter>\n</function>\n</tool_call><tool_call>\n<function=read>\n<parameter=path>\n"
            "a.h\n</parameter>\n</function>\n</tool_call><|im_end|>\n"));

  // thinking blocks that do not come back leave no break: text and a call are one message
  const server::Request dropped = server::parse_messages(kTurn, server::Sampling{}, nullptr, true);
  CHECK_EQ(dropped.messages.size(), 6u);
  CHECK_EQ(dropped.messages[1].at("content"), ojson("Looking."));
  CHECK_EQ(dropped.messages[1].at("tool_calls").at(0).at("id"), ojson("toolu_01"));
  CHECK(!dropped.messages[1].contains("reasoning_content"));
  // a turn that ends in its answer: the last text is the message to the user
  const std::string answer = R"({"messages":[{"role":"user","content":"Q"},{"role":"assistant","content":[
    {"type":"thinking","thinking":"t","signature":"s"},{"type":"text","text":"Working."},
    {"type":"thinking","thinking":"u","signature":"s"},{"type":"text","text":"Done."}]},{"role":"user","content":"Next"}]})";
  expect_text("Muse's prompt of a turn with two texts",
              muse_tail(server::parse_messages(answer, server::Sampling{}, kKeepThinking, true).messages),
              "<|start|>user<|message|>Q<|eot|><|start|>assistant to=self<|message|>t<|eom|><|start|>assistant to=commentary"
              "<|message|>Working.<|eom|><|start|>assistant to=self<|message|>u<|eom|><|start|>assistant to=user<|message|>"
              "Done.<|eot|><|start|>user<|message|>Next<|eot|><|start|>assistant");
}

// ---- 5. the shapes clients send ----

void case_messages_shapes() {
  const std::string body = R"({"model":"m","max_tokens":64,"stream":true,
    "system":[{"type":"text","text":"You are Claude Code."},
              {"type":"text","text":"Rules.","cache_control":{"type":"ephemeral"}},
              {"type":"text","text":""}],
    "messages":[
      {"role":"user","content":[{"type":"text","text":"<system-reminder>ctx</system-reminder>"},
                                {"type":"text","text":""},
                                {"type":"text","text":"Fix it.","cache_control":{"type":"ephemeral"}}]},
      {"role":"assistant","content":[
        {"type":"redacted_thinking","data":"EmwKAhgB"},
        {"type":"text","text":""},
        {"type":"tool_use","id":"toolu_a","name":"Bash","input":{"command":"ls"},"caller":{"type":"direct"}},
        {"type":"tool_use","id":"toolu_b","name":"Read","input":{}},
        {"type":"tool_use","id":"toolu_c","name":"Shot","input":null}]},
      {"role":"user","content":[
        {"type":"tool_result","tool_use_id":"toolu_b","is_error":true,"content":[{"type":"text","text":"No such file"},
                                                                                {"type":"text","text":"cwd: /w"}]},
        {"type":"tool_result","tool_use_id":"toolu_a","content":"a.cc","cache_control":{"type":"ephemeral"}},
        {"type":"tool_result","tool_use_id":"toolu_c","content":[
          {"type":"text","text":""},
          {"type":"image","source":{"type":"base64","media_type":"image/png","data":"AAAA"}}]},
        {"type":"tool_result","tool_use_id":"toolu_d","is_error":true},
        {"type":"text","text":"Go on."}]}],
    "thinking":{"type":"enabled","budget_tokens":31999},"metadata":{"user_id":"u"}})";
  const server::Request r = server::parse_messages(body, server::Sampling{}, kKeepThinking);
  const ojson want = ojson::parse(R"([
    {"role":"system","content":"You are Claude Code.\n\nRules."},
    {"role":"user","content":"<system-reminder>ctx</system-reminder>\n\nFix it."},
    {"role":"assistant","content":"","tool_calls":[
      {"id":"toolu_a","type":"function","function":{"name":"Bash","arguments":{"command":"ls"}}},
      {"id":"toolu_b","type":"function","function":{"name":"Read","arguments":{}}},
      {"id":"toolu_c","type":"function","function":{"name":"Shot","arguments":{}}}]},
    {"role":"tool","tool_call_id":"toolu_b","content":"Error: No such file\n\ncwd: /w"},
    {"role":"tool","tool_call_id":"toolu_a","content":"a.cc"},
    {"role":"tool","tool_call_id":"toolu_c","content":[{"type":"image_url","image_url":{"url":"data:image/png;base64,AAAA"}}]},
    {"role":"tool","tool_call_id":"toolu_d","content":"Error: "},
    {"role":"user","content":"Go on."}])");
  expect_text("Claude Code's request as messages", r.messages.dump(), want.dump());
  CHECK(r.stream && r.enable_thinking);
  CHECK_EQ(*r.reasoning_budget, 31999);
  // Muse writes each result under its call's name, in the order sent, the image as its pad, the unknown id as itself
  std::vector<std::string> images;
  server::MuseControls controls;
  controls.current_date = "2026-12-24";
  const std::string muse = server::muse_prompt(r.messages, nullptr, controls, &images);
  CHECK(has(muse, "<|start|>tool Read<|message|><tool_output name=\"Read\">\nError: No such file\n\ncwd: /w\n</tool_output><|eot|>"
                  "<|start|>tool Bash<|message|><tool_output name=\"Bash\">\na.cc\n</tool_output><|eot|>"
                  "<|start|>tool Shot<|message|><tool_output name=\"Shot\">\n<|patch|>\n</tool_output><|eot|>"
                  "<|start|>tool toolu_d<|message|><tool_output name=\"toolu_d\">\nError: \n</tool_output><|eot|>"
                  "<|start|>user<|message|>Go on.<|eot|><|start|>assistant"));
  CHECK_EQ(images.size(), 1u);

  // what is refused, by name
  const auto refused = [](const std::string& messages, const std::string& part) {
    expect_refused([&] { (void)server::parse_messages("{\"messages\":" + messages + "}", server::Sampling{}, nullptr); }, part);
  };
  refused(R"([{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"text","text":"{"}]}])", "prefilled");
  refused(R"([{"role":"user","content":[{"type":"document","source":{}}]}])", "'document'");
  refused(R"([{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"server_tool_use","id":"s","name":"web_search","input":{}}]},{"role":"user","content":"b"}])",
          "'server_tool_use'");
  refused(R"([{"role":"user","content":[{"type":"tool_result","tool_use_id":"t","content":[{"type":"search_result"}]}]}])",
          "'search_result'");
  refused(R"([{"role":"user","content":[{"type":"tool_result","content":"x"}]}])", "tool_use_id");
  refused(R"([{"role":"user","content":"a"},{"role":"assistant","content":[{"type":"tool_use","id":"t","name":"f","input":"ls"}]},{"role":"user","content":"b"}])",
          "input must be an object");
  refused(R"([{"role":"system","content":"x"}])", "user or assistant");
}

void case_openai_shapes(const std::string& dir) {
  // opencode / Cline: a developer message, part and string contents, "" and null beside tool_calls, arguments as JSON
  // strings, results out of order, a call id of another format
  const std::string body = std::string(R"({"model":"m","messages":[
    {"role":"developer","content":"Be brief."},
    {"role":"user","content":[{"type":"text","text":"Count."},{"type":"text","text":" Now.","cache_control":{"type":"ephemeral"}}]},
    {"role":"assistant","content":"","tool_calls":[
      {"id":"call_a","type":"function","function":{"name":"count","arguments":)") + json(kNumbers).dump() + R"(}},
      {"id":"call_b","type":"function","function":{"name":"count","arguments":""}}]},
    {"role":"tool","tool_call_id":"call_b","content":"2"},
    {"role":"tool","tool_call_id":"call_a","content":[{"type":"text","text":"1"}]},
    {"role":"assistant","content":null,"tool_calls":[
      {"id":"functions.count:2","type":"function","function":{"name":"count","arguments":"{\"n\":1}"}}]},
    {"role":"tool","tool_call_id":"functions.count:2","content":"3"},
    {"role":"developer","content":"Mid-chat note."},
    {"role":"user","content":"Go on."}]})";
  const server::Request muse = server::parse_request(body, true, server::Sampling{}, /*developer_role=*/true);
  expect_text("Muse's prompt of an OpenAI client's history", muse_tail(muse.messages), slurp(dir + "/muse_openai.prompt.txt"));
  // an assistant turn without the content key reads as null
  const server::Request absent = server::parse_request(
      R"({"messages":[{"role":"user","content":"a"},{"role":"assistant","tool_calls":[{"id":"c","type":"function",
          "function":{"name":"f","arguments":"{}"}}]},{"role":"tool","tool_call_id":"c","content":"r"}]})", true);
  CHECK(absent.messages[1].at("content").is_null());
  CHECK(has(muse_tail(absent.messages), "<|eot|><|start|>assistant to=f<|message|><atem:function_calls>\n<atem:invoke name=\"f\">\n"
                                        "</atem:invoke>\n</atem:function_calls><|eot|><|start|>tool f<|message|>"));
  // arguments that are no JSON object name the call
  expect_refused([] {
    (void)server::parse_request(R"({"messages":[{"role":"assistant","content":null,"tool_calls":[{"id":"c9","type":"function",
        "function":{"name":"f","arguments":"{\"a\":"}}]}]})", true);
  }, "the call 'f' (id 'c9')");
  // a tool message that names no call cannot be placed: Muse's template raises, the request is refused
  expect_refused([] { (void)muse_tail(ojson::parse(R"([{"role":"user","content":"a"},{"role":"tool","content":"r"}])")); },
                 "no name and no matching tool_call_id");
}

// ---- 6. the server ----

// Muse's output as the mock engine's script: each of the format's markers as its one id, everything else a byte a
// piece.
std::vector<uint32_t> muse_script(MockTok& tok, const std::string& text) {
  std::vector<uint32_t> ids;
  for (size_t at = 0; at < text.size();) {
    bool marker = false;
    for (const char* m : {"<|start|>", "<|message|>", "<|eom|>", "<|eot|>", "<|end_of_text|>"}) {
      if (text.compare(at, std::char_traits<char>::length(m), m) != 0) continue;
      const uint32_t id = tok.id_of(m);
      tok.raw_pieces[id] = m;   // the id decodes to the marker itself
      ids.push_back(id);
      at += std::char_traits<char>::length(m);
      marker = true;
      break;
    }
    if (marker) continue;
    const std::vector<uint32_t> piece = tok.raw(text.substr(at, 1), 1);
    ids.push_back(piece[0]);
    ++at;
  }
  ids.push_back(248046);
  return ids;
}

struct NoTemplate : server::TemplateIface {
  std::string render(const ojson&, const ojson&, bool) override { throw std::logic_error("Muse renders natively"); }
  std::string render_with_kwargs(const ojson&, const ojson&, bool, const json&) override {
    throw std::logic_error("Muse renders natively");
  }
};

struct Fixture {
  explicit Fixture(const std::string& thinking_dir) : server({tok, tmpl, engine}, options(thinking_dir), &slots) { CHECK(server.start()); }
  ~Fixture() { server.stop(); }
  static server::Options options(const std::string& thinking_dir) {
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "muse15";
    o.eos_ids = {248046};
    o.chat_format = server::ChatFormat::for_model_type("muse_glimmer");
    o.thinking_dir = thinking_dir;
    return o;
  }
  httplib::Client client() { return httplib::Client("127.0.0.1", server.bound_port()); }
  MockTok tok;
  NoTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Server server;
};

void case_two_thinking_blocks() {
  char t[] = "/tmp/b70_history_XXXXXX";
  const char* dir = ::mkdtemp(t);
  CHECK(dir != nullptr);
  Fixture f(dir);
  auto client = f.client();
  const std::string call = "<atem:function_calls>\n<atem:invoke name=\"read\">\n<atem:parameter name=\"path\">src/a.cc"
                           "</atem:parameter>\n</atem:invoke>\n</atem:function_calls>";
  const std::string generated = " to=self<|message|>first plan<|eom|><|start|>assistant to=commentary<|message|>Looking.<|eom|>"
                                "<|start|>assistant to=self<|message|>second plan<|eom|><|start|>assistant to=read<|message|>" + call;
  const std::vector<uint32_t> script = muse_script(f.tok, generated);
  const json tools = json::parse(R"([{"name":"read","input_schema":{"type":"object","properties":{"path":{"type":"string"}}}}])");
  const json question = json::array({{{"role", "user"}, {"content", "Read src/a.cc."}}});
  const auto body = [&](bool stream, const json& messages) {
    return json{{"model", "muse15"}, {"max_tokens", 4096}, {"temperature", 0}, {"stream", stream}, {"messages", messages}, {"tools", tools}};
  };

  // not streamed: thinking, text, thinking, tool_use, each thinking block with its own text and signature
  f.engine.script = script;
  f.engine.reset();
  auto response = client.Post("/v1/messages", body(false, question).dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  const json content = json::parse(response->body).at("content");
  CHECK_EQ(content.size(), 4u);
  CHECK_EQ(content[0].at("type"), json("thinking"));
  CHECK_EQ(content[0].at("thinking"), json("first plan"));
  CHECK_EQ(content[1], (json{{"type", "text"}, {"text", "Looking."}}));
  CHECK_EQ(content[2].at("type"), json("thinking"));
  CHECK_EQ(content[2].at("thinking"), json("second plan"));
  CHECK_EQ(content[3].at("type"), json("tool_use"));
  CHECK_EQ(content[3].at("input"), (json{{"path", "src/a.cc"}}));
  CHECK(content[0].at("signature") != content[2].at("signature"));

  // streamed: the same blocks in the same order, the same two signatures
  f.engine.script = script;
  f.engine.reset();
  std::string sse;
  response = client.Post("/v1/messages", httplib::Headers(), body(true, question).dump(), "application/json",
                         [&sse](const char* data, size_t size) {
                           sse.append(data, size);
                           return true;
                         },
                         nullptr);
  CHECK(response);
  CHECK_EQ(response->status, 200);
  std::vector<std::string> kinds, signatures, thinking;
  for (size_t at = 0, end; (end = sse.find("\n\n", at)) != std::string::npos; at = end + 2) {
    const std::string frame = sse.substr(at, end - at);
    const json data = json::parse(frame.substr(frame.find("\ndata: ") + 7));
    if (data.at("type") == "content_block_start") {
      kinds.push_back(data.at("content_block").at("type").get<std::string>());
      if (kinds.back() == "thinking") thinking.emplace_back();
    }
    if (data.at("type") != "content_block_delta") continue;
    const json& d = data.at("delta");
    if (d.at("type") == "thinking_delta") thinking.back() += d.at("thinking").get<std::string>();
    if (d.at("type") == "signature_delta") signatures.push_back(d.at("signature").get<std::string>());
  }
  CHECK(kinds == (std::vector<std::string>{"thinking", "text", "thinking", "tool_use"}));
  CHECK(thinking == (std::vector<std::string>{"first plan", "second plan"}));
  CHECK(signatures == (std::vector<std::string>{content[0].at("signature").get<std::string>(),
                                                content[2].at("signature").get<std::string>()}));

  // the next request sends the turn back with its texts omitted: the prompt holds the turn as it was generated,
  // each reasoning in its own message from the store
  json sent = content;
  sent[0]["thinking"] = "";
  sent[2]["thinking"] = "";
  const json next = json::array({question[0],
                                 {{"role", "assistant"}, {"content", sent}},
                                 {{"role", "user"},
                                  {"content", json::array({{{"type", "tool_result"},
                                                            {"tool_use_id", content[3].at("id")},
                                                            {"content", "int x;"}}})}}});
  f.engine.script = muse_script(f.tok, " to=user<|message|>done");
  f.engine.reset();
  response = client.Post("/v1/messages", body(false, next).dump(), "application/json");
  CHECK(response);
  CHECK_EQ(response->status, 200);
  json kept = next;
  kept[1]["content"] = content;   // the texts the store gives back
  const server::Request want = server::parse_messages(body(false, kept).dump(), server::Sampling{}, kKeepThinking, true);
  const std::string prompt =
      server::muse_prompt(want.messages, want.tools, server::muse_controls(json::object(), nullptr, true));
  CHECK(has(prompt, "<|start|>assistant" + generated + "<|eot|><|start|>tool read<|message|>"));
  CHECK(f.engine.last_prompt == f.tok.encode(prompt));
}

// One call through b70-serve in each model family's format, on both APIs, whole and streamed: the arguments the
// client gets are typed by the schema - a JSON file body and a number for string parameters stay text, `null` for an
// optional string is null, a list for a string-or-list parameter is the list, a long integer keeps its digits.
template <class Template>
struct Served {
  explicit Served(const server::ChatFormat& format) : server({tok, tmpl, engine}, options(format), &slots) { CHECK(server.start()); }
  ~Served() { server.stop(); }
  static server::Options options(const server::ChatFormat& format) {
    server::Options o;
    o.host = "127.0.0.1";
    o.port = 0;
    o.served_model = "m";
    o.eos_ids = {248046};
    o.chat_format = format;
    return o;
  }
  MockTok tok;
  Template tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Server server;
};

template <class Template>
void typed_calls(const char* family, const server::ChatFormat& format, const std::string& generated) {
  const std::string want =
      R"({"body":"{\"a\": 1}","opt":null,"paths":["a.cc"],"n":7,"flag":true,"note":"123","big":100000000000000000000})";
  const json parameters = json::parse(R"({"type":"object","properties":{
    "body":{"anyOf":[{"type":"string"},{"type":"null"}]},"opt":{"anyOf":[{"type":"string"},{"type":"null"}]},
    "paths":{"anyOf":[{"type":"string"},{"type":"array","items":{"type":"string"}}]},"n":{"type":"integer"},
    "flag":{"type":"boolean"},"note":{"type":"string"},"big":{"type":"integer"}}})");
  Served<Template> f(format);
  httplib::Client client("127.0.0.1", f.server.bound_port());
  std::vector<uint32_t> script;
  if (format.kind == server::ChatFormat::Kind::Muse) {
    script = muse_script(f.tok, generated);
  } else {
    script = f.tok.raw(generated, 1);
    script.push_back(248046);
  }
  const json messages = json::array({{{"role", "user"}, {"content", "Write it."}}});
  for (const bool messages_api : {false, true}) {
    for (const bool stream : {false, true}) {
      f.engine.script = script;
      f.engine.reset();
      json body = {{"model", "m"}, {"max_tokens", 4096}, {"temperature", 0}, {"stream", stream}, {"messages", messages}};
      body["tools"] = messages_api ? json::array({{{"name", "write"}, {"input_schema", parameters}}})
                                   : json::array({{{"type", "function"}, {"function", {{"name", "write"}, {"parameters", parameters}}}}});
      std::string reply;
      const auto response = client.Post(messages_api ? "/v1/messages" : "/v1/chat/completions", httplib::Headers(), body.dump(),
                                        "application/json",
                                        [&reply](const char* data, size_t size) {
                                          reply.append(data, size);
                                          return true;
                                        },
                                        nullptr);
      CHECK(response);
      CHECK_EQ(response->status, 200);
      const std::string what = std::string(family) + (messages_api ? ", /v1/messages" : ", /v1/chat/completions") +
                               (stream ? ", streamed" : "");
      std::string got;
      if (!stream && messages_api) {
        const size_t at = reply.find("\"input\":");
        CHECK(at != std::string::npos);
        got = reply.substr(at + 8, want.size());
      } else if (!stream) {
        got = json::parse(reply).at("choices").at(0).at("message").at("tool_calls").at(0).at("function").at("arguments");
      } else {
        for (size_t at = 0, end; (end = reply.find("\n\n", at)) != std::string::npos; at = end + 2) {
          const std::string frame = reply.substr(at, end - at);
          const size_t data = frame.find("data: ");
          if (data == std::string::npos || frame.compare(data + 6, 6, "[DONE]") == 0) continue;
          const json event = json::parse(frame.substr(data + 6));
          if (messages_api) {
            if (event.at("type") == "content_block_delta" && event.at("delta").at("type") == "input_json_delta")
              got += event.at("delta").at("partial_json").get<std::string>();
          } else if (!event.at("choices").empty() && event.at("choices").at(0).at("delta").contains("tool_calls")) {
            got += event.at("choices").at(0).at("delta").at("tool_calls").at(0).at("function").at("arguments").get<std::string>();
          }
        }
      }
      expect_text(what, got, want);
    }
  }
}

void case_typed_calls_served() {
  typed_calls<MockTemplate>(
      "Qwen XML", server::ChatFormat{},
      "<tool_call>\n<function=write>\n<parameter=body>\n{\"a\": 1}\n</parameter>\n<parameter=opt>\nnull\n</parameter>\n"
      "<parameter=paths>\n[\"a.cc\"]\n</parameter>\n<parameter=n>\n7\n</parameter>\n<parameter=flag>\nTrue\n</parameter>\n"
      "<parameter=note>\n123\n</parameter>\n<parameter=big>\n100000000000000000000\n</parameter>\n</function>\n</tool_call>");
  typed_calls<NoTemplate>(
      "Muse", server::ChatFormat::muse(),
      " to=write<|message|><atem:function_calls>\n<atem:invoke name=\"write\">\n<atem:parameter name=\"body\">{\"a\": 1}"
      "</atem:parameter>\n<atem:parameter name=\"opt\">null</atem:parameter>\n<atem:parameter name=\"paths\">[\"a.cc\"]"
      "</atem:parameter>\n<atem:parameter name=\"n\">7</atem:parameter>\n<atem:parameter name=\"flag\">True</atem:parameter>\n"
      "<atem:parameter name=\"note\">123</atem:parameter>\n<atem:parameter name=\"big\">100000000000000000000</atem:parameter>\n"
      "</atem:invoke>\n</atem:function_calls>");
  typed_calls<MockTemplate>(
      "Inkling", server::ChatFormat::inkling(),
      "<|message_model|>write<|content_invoke_tool_json|>{\"name\":\"write\",\"args\":{\"body\":\"{\\\"a\\\": 1}\",\"opt\":null,"
      "\"paths\":[\"a.cc\"],\"n\":7,\"flag\":true,\"note\":123,\"big\":100000000000000000000}}<|end_message|>");
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/golden/history";
  case_numbers();
  case_argument_types(dir);
  case_roles();
  case_turn_order(dir);
  case_messages_shapes();
  case_openai_shapes(dir);
  case_two_thinking_blocks();
  case_typed_calls_served();
  std::puts("chat_history_test: ok");
  return 0;
}
