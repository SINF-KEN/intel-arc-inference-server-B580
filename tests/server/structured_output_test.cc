// Structured output, host only (server/grammar.h, server/structured_output.h, the grammar in server/spec_accept.h):
//   1. JSON Schema to grammar: texts that follow the schema are accepted, ones that do not are refused;
//   2. the mask: a row's bits are allows() over every id, the sorted walk against one token at a time;
//   3. the output grammar: the reasoning free up to its close, then the JSON and the EOS; calls in place of the JSON,
//      a strict tool's Qwen XML parameters held to its schema; the same over a reply of messages (Muse, Inkling);
//   4. the sampler: a refused id is never drawn, the candidate rows decide a constrained row exactly as the whole row
//      does (or hand it to the whole row), and a draft the grammar refuses ends the acceptance there, the corrected id
//      drawn from the masked row;
//   5. the 400s: a strict schema keyword the grammar cannot enforce, named, through both APIs.
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "server/anthropic.h"
#include "server/grammar.h"
#include "server/openai.h"
#include "server/spec_accept.h"
#include "server/structured_output.h"

namespace {

using ojson = nlohmann::ordered_json;
using server::grammar::Constraint;
using server::grammar::Grammar;
using server::grammar::TokenTable;

// A vocabulary of every byte, some longer pieces as a BPE vocabulary has them, and five markers.
struct Vocab {
  std::vector<std::string> bytes;
  std::vector<uint8_t> marker;
  std::map<std::string, uint32_t> id;
  uint32_t eos = 0, think_open = 0, think_close = 0, call_open = 0, call_close = 0;
  uint32_t start = 0, end = 0, message = 0, thinking = 0, text = 0, invoke = 0;   // a reply of messages
  std::shared_ptr<const TokenTable> table;

  uint32_t add(const std::string& b, bool m = false) {
    bytes.push_back(b);
    marker.push_back(m ? 1 : 0);
    const uint32_t i = static_cast<uint32_t>(bytes.size() - 1);
    if (!m) id.emplace(b, i);
    return i;
  }
  Vocab() {
    for (int b = 0; b < 256; ++b) add(std::string(1, static_cast<char>(b)));
    for (const char* p : {"{\"", "\":", "\": ", "\",", "\"}", "name", "kind", "tags", "loc", "true", "false", "null",
                          "\n\n", "\n  ", "12", "3.5", "\"a\"", "\"c\"", "},", "]}", "<parameter=", "</parameter>",
                          "<function=", "</function>", "city", "Paris", "hello world", "\nfoo"})
      add(p);
    add("");   // an id of no text
    eos = add("<|im_end|>", true);
    think_open = add("<think>", true);
    think_close = add("</think>", true);
    call_open = add("<tool_call>", true);
    call_close = add("</tool_call>", true);
    start = add("<|start|>", true);
    end = add("<|eom|>", true);
    message = add("<|message|>", true);
    thinking = add("<|content_thinking|>", true);
    text = add("<|content_text|>", true);
    invoke = add("<|content_invoke_tool_json|>", true);
    table = TokenTable::make(bytes, marker);
  }
  // `text` as the longest pieces from the left (markers never)
  std::vector<uint32_t> encode(const std::string& text) const {
    std::vector<uint32_t> out;
    for (size_t at = 0; at < text.size();) {
      size_t best = 1;
      for (const auto& [b, i] : id)
        if (b.size() > best && text.compare(at, b.size(), b) == 0) best = b.size();
      out.push_back(id.at(text.substr(at, best)));
      at += best;
    }
    return out;
  }
};

const Vocab& vocab() {
  static const Vocab v;
  return v;
}

// A grammar of one JSON value (the schema's) followed by the EOS.
std::shared_ptr<const Grammar> schema_grammar(const ojson& schema, bool strict = true) {
  server::OutputSpec spec;
  spec.out.json = true;
  spec.out.schema = schema;
  spec.out.strict = strict;
  spec.markers.eos = {vocab().eos};
  return server::output_grammar(spec);
}

// The ids walked through a fresh constraint: false at the first one refused; `complete` also needs the EOS after them.
bool walks(const std::shared_ptr<const Grammar>& g, const std::vector<uint32_t>& ids) {
  Constraint c(g, vocab().table);
  for (const uint32_t id : ids) {
    if (!c.row().allows(id)) return false;
    c.advance(id);
  }
  return !c.off();
}
bool accepts_json(const std::shared_ptr<const Grammar>& g, const std::string& text) {
  std::vector<uint32_t> ids = vocab().encode(text);
  ids.push_back(vocab().eos);
  return walks(g, ids);
}

const ojson kSchema = ojson::parse(R"({
  "type": "object",
  "properties": {
    "name": {"type": "string", "maxLength": 12},
    "kind": {"enum": ["a", "b"]},
    "tags": {"type": "array", "items": {"type": "number"}, "minItems": 1},
    "loc": {"type": "object", "properties": {"x": {"type": "integer"}}, "required": ["x"],
            "additionalProperties": false},
    "opt": {"type": "boolean"},
    "note": {"anyOf": [{"type": "string"}, {"type": "null"}]}
  },
  "required": ["name", "kind", "tags", "loc"],
  "additionalProperties": false
})");

void schema_cases() {
  const auto g = schema_grammar(kSchema);
  CHECK(accepts_json(g, R"({"name":"x","kind":"a","tags":[1,2.5,-3e2],"loc":{"x":3}})"));
  CHECK(accepts_json(g, R"({"name":"x","kind":"b","tags":[0],"loc":{"x":-12},"opt":true,"note":null})"));
  CHECK(accepts_json(g, R"({"name":"été","kind":"a","tags":[1],"loc":{"x":0},"note":"hello world"})"));
  CHECK(accepts_json(g, "\n\n{\n  \"name\": \"x\",\n  \"kind\": \"a\",\n  \"tags\": [\n    12\n  ],\n  \"loc\": {\"x\": 1}\n}\n"));
  CHECK(!accepts_json(g, R"({"name":"x","kind":"a","tags":[1]})"));                         // loc is required
  CHECK(!accepts_json(g, R"({"name":"x","kind":"c","tags":[1],"loc":{"x":3}})"));            // not in the enum
  CHECK(!accepts_json(g, R"({"name":"x","kind":"a","tags":[1],"loc":{"x":3},"more":1})"));   // no other member
  CHECK(!accepts_json(g, R"({"name":"x","kind":"a","tags":["1"],"loc":{"x":3}})"));          // numbers
  CHECK(!accepts_json(g, R"({"name":"x","kind":"a","tags":[1],"loc":{"x":1.5}})"));          // an integer
  CHECK(!accepts_json(g, R"({"name":"x","kind":"a","tags":[01],"loc":{"x":1}})"));           // no leading zero
  CHECK(!accepts_json(g, R"({"name":"x","kind":"a","tags":[],"loc":{"x":1}})"));             // minItems
  CHECK(!accepts_json(g, R"({"name":"abcdefghijklm","kind":"a","tags":[1],"loc":{"x":1}})"));   // maxLength
  CHECK(!accepts_json(g, R"({"kind":"a","name":"x","tags":[1],"loc":{"x":1}})"));            // the schema's order
  // the JSON ends the answer: the EOS, then nothing
  {
    std::vector<uint32_t> ids = vocab().encode(R"({"name":"x","kind":"a","tags":[1],"loc":{"x":1}})");
    CHECK(!walks(g, [&] { auto v = ids; v.push_back(vocab().id.at("x")); return v; }()));
    Constraint c(g, vocab().table);
    for (uint32_t id : ids) c.advance(id);
    CHECK(c.row().allows(vocab().eos));
  }
  // $ref and recursion, json_object, a boolean schema, oneOf when not strict
  const ojson tree = ojson::parse(R"({"$defs": {"node": {"type": "object", "properties": {"v": {"type": "integer"},
      "kids": {"type": "array", "items": {"$ref": "#/$defs/node"}}}, "required": ["v", "kids"]}},
      "$ref": "#/$defs/node"})");
  CHECK(accepts_json(schema_grammar(tree), R"({"v":1,"kids":[{"v":2,"kids":[]},{"v":3,"kids":[{"v":4,"kids":[]}]}]})"));
  CHECK(!accepts_json(schema_grammar(tree), R"({"v":1,"kids":[{"v":2}]})"));
  const auto obj = schema_grammar(nullptr);
  CHECK(accepts_json(obj, R"({"a":[1,{"b":null}],"c":"d"})"));
  CHECK(!accepts_json(obj, R"([1])"));
  CHECK(accepts_json(schema_grammar(true), R"([1, "x"])"));
  const auto one = schema_grammar(ojson::parse(R"({"oneOf": [{"type": "integer"}, {"type": "boolean"}]})"), false);
  CHECK(accepts_json(one, "true"));
  CHECK(!accepts_json(one, "\"x\""));
  // a number cannot run on: 20 integer digits at most
  CHECK(accepts_json(schema_grammar(ojson{{"type", "integer"}}), "12345678901234567890"));
  CHECK(!accepts_json(schema_grammar(ojson{{"type", "integer"}}), "123456789012345678901"));
}

void mask_cases() {
  const auto g = schema_grammar(kSchema);
  const Vocab& v = vocab();
  Constraint c(g, v.table);
  const std::vector<uint32_t> ids = v.encode(R"({"name":"hello world","kind":"a","tags":[12,3.5],"loc":{"x":)");
  size_t checked = 0;
  for (size_t at = 0; at <= ids.size(); ++at) {
    const server::grammar::Row row = c.row();
    const std::vector<uint64_t>& bits = row.bits();
    for (uint32_t id = 0; id < v.table->size(); ++id) {
      const bool bit = (bits[id / 64] >> (id % 64) & 1) != 0;
      CHECK_EQ(bit, row.allows(id));
      ++checked;
    }
    // the tail: the row after the remaining ids from here equals the row after advancing through them
    if (at < ids.size()) {
      CHECK(row.allows(ids[at]));
      c.advance(ids[at]);
    }
  }
  CHECK(checked > 0);
  // after "x": only digits or a minus
  const server::grammar::Row row = c.row();
  CHECK(row.allows(v.id.at("1")));
  CHECK(row.allows(v.id.at("12")));
  CHECK(row.allows(v.id.at("-")));
  CHECK(!row.allows(v.id.at("\"a\"")));
  CHECK(!row.allows(v.eos));
  CHECK(!row.allows(v.id.at("")));
  CHECK(!row.all());
}

void output_cases() {
  const Vocab& v = vocab();
  server::OutputSpec spec;
  spec.out.json = true;
  spec.out.schema = ojson::parse(R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})");
  spec.out.strict = true;
  spec.out.strict_tools = {"get_weather"};
  spec.tools = ojson::parse(R"([{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{
      "type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
      {"type":"function","function":{"name":"free_tool","parameters":{"type":"object"}}}])");
  spec.calls = server::CallSyntax::QwenXml;
  spec.calls_allowed = true;
  spec.starts_thinking = true;
  spec.markers = {v.think_open, v.think_close, v.call_open, v.call_close, {v.eos}};
  const auto g = server::output_grammar(spec);
  const auto seq = [&](std::vector<std::vector<uint32_t>> parts) {
    std::vector<uint32_t> out;
    for (const auto& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
  };
  const std::vector<uint32_t> think = v.encode("hello world {not json} <tool_call>");
  const std::vector<uint32_t> json = v.encode(R"({"city": "Paris"})");
  // the reasoning is free (every id but the EOS: the reply may not end in it), then the JSON and the EOS
  {
    Constraint c(g, v.table);
    CHECK(!c.row().all());   // the EOS is refused
    CHECK(c.row().allows(v.id.at("{\"")));
    CHECK(c.row().allows(v.call_open));
    CHECK(!c.row().allows(v.eos));
  }
  CHECK(walks(g, seq({think, {v.think_close}, v.encode("\n\n"), json, {v.eos}})));
  CHECK(!walks(g, seq({think, {v.think_close}, v.encode("\n\nSure: "), json})));
  CHECK(!walks(g, seq({think, {v.eos}})));
  // a strict call: its Qwen XML parameters in the schema's order, the string as raw text, the integer as JSON
  const std::vector<uint32_t> call = seq({{v.call_open}, v.encode("\n<function=get_weather>\n<parameter=city>\nParis, "
                                                                  "the <b>city</b>\n</parameter>\n<parameter=days>\n3\n"
                                                                  "</parameter>\n</function>\n"),
                                          {v.call_close}});
  CHECK(walks(g, seq({think, {v.think_close}, v.encode("\n\n"), call, v.encode("\n"), {v.eos}})));
  CHECK(walks(g, seq({think, {v.think_close}, call, call, {v.eos}})));
  CHECK(!walks(g, seq({think, {v.think_close}, {v.call_open}, v.encode("\n<function=get_weather>\n<parameter=days>\nx"
                                                                        "\n</parameter>\n")})));   // not an integer
  CHECK(!walks(g, seq({think, {v.think_close}, {v.call_open},
                       v.encode("\n<function=get_weather>\n<parameter=days>\n3\n</parameter>\n</function>")})));   // city
  CHECK(!walks(g, seq({think, {v.think_close}, {v.call_open}, v.encode("\n<function=other>")})));   // not a tool
  // a tool that is not strict is free up to its close
  CHECK(walks(g, seq({think, {v.think_close}, {v.call_open}, v.encode("\n<function=free_tool>\nanything {at all\n"),
                      {v.call_close}, {v.eos}})));
  // no response_format, a strict tool: the answer is free text, the call held
  spec.out.json = false;
  spec.out.schema = nullptr;
  const auto g2 = server::output_grammar(spec);
  CHECK(walks(g2, seq({think, {v.think_close}, v.encode("hello world\n"), call, v.encode("\nhello"), {v.eos}})));
  CHECK(walks(g2, seq({think, {v.eos}})));   // without a JSON answer the reasoning may end the reply
  // ... unless a call is required (tool_choice), also where the model opens the reasoning itself
  {
    server::OutputSpec must = spec;
    must.call_required = true;
    CHECK(server::output_grammar_key(must) != server::output_grammar_key(spec));
    const auto g3 = server::output_grammar(must);
    CHECK(!walks(g3, seq({think, {v.eos}})));
    CHECK(!walks(g3, seq({think, {v.think_close}, v.encode("hello"), {v.eos}})));
    CHECK(walks(g3, seq({think, {v.think_close}, call, {v.eos}})));
    must.starts_thinking = false;
    must.opens_thinking = true;
    const auto g4 = server::output_grammar(must);
    CHECK(!walks(g4, seq({{v.think_open}, v.encode("hello world"), {v.eos}})));
    CHECK(walks(g4, seq({{v.think_open}, v.encode("hello world"), {v.think_close}, call, {v.eos}})));
  }
  CHECK(!walks(g2, seq({{v.think_close}, {v.call_open}, v.encode("\n<function=get_weather>\n<parameter=nope>")})));
}

// Replies written as messages (Muse Glimmer 1.5) and blocks (Inkling 2 Mini): the JSON answer, strict calls, a required
// call, and the prompts that end inside the answer.
void message_cases() {
  const Vocab& v = vocab();
  using Ids = std::vector<uint32_t>;
  const auto seq = [](std::vector<Ids> parts) {
    Ids out;
    for (const Ids& p : parts) out.insert(out.end(), p.begin(), p.end());
    return out;
  };
  server::OutputSpec base;
  base.out.schema = ojson::parse(R"({"type":"object","properties":{"city":{"type":"string"}},"required":["city"]})");
  base.out.strict = true;
  base.out.strict_tools = {"get_weather"};
  base.tools = ojson::parse(R"([{"type":"function","function":{"name":"get_weather","strict":true,"parameters":{
      "type":"object","properties":{"city":{"type":"string"},"days":{"type":"integer"}},"required":["city"]}}},
      {"type":"function","function":{"name":"free_tool","parameters":{"type":"object"}}},
      {"type":"namespace","name":"files","tools":[{"type":"function","name":"read"}]}])");
  base.markers.eos = {v.eos};
  base.markers.start = v.start;
  base.markers.end = v.end;
  const Ids json = v.encode(R"({"city": "Paris"})"), prose = v.encode("hello world");
  for (const bool muse : {true, false}) {
    server::OutputSpec spec = base;
    spec.calls = muse ? server::CallSyntax::MuseMessages : server::CallSyntax::InklingBlocks;
    if (muse) spec.markers.message = v.message;
    else spec.markers.thinking = v.thinking, spec.markers.text = v.text, spec.markers.invoke = v.invoke;
    // a message from where the reply begins, and the close that lets another one follow or ends the reply
    const auto msg = [&](const std::string& to, const Ids& body) {
      if (muse) return seq({v.encode(" to=" + to), {v.message}, body});
      return seq({{v.start}, {to == "self" ? v.thinking : v.text}, body, {v.end}});
    };
    const Ids more = muse ? seq({{v.end}, {v.start}, v.encode("assistant")}) : Ids{}, done = {v.eos};
    const auto call = [&](const std::string& name, const std::string& muse_body, const std::string& ink_body) {
      return muse ? seq({v.encode(" to=" + name), {v.message}, v.encode(muse_body)})
                  : seq({{v.start}, v.encode(name), {v.invoke}, v.encode(ink_body), {v.end}});
    };
    const std::string open = "<atem:function_calls>\n<atem:invoke name=\"get_weather\">\n",
                      close = "</atem:invoke>\n</atem:function_calls>";
    const Ids good = call("get_weather", open + "<atem:parameter name=\"city\">Paris, the <b>city</b></atem:parameter>\n"
                                         "<atem:parameter name=\"days\">3</atem:parameter>\n" + close,
                          R"({"name":"get_weather","args":{"city":"Paris","days":3}})");
    const Ids no_city = call("get_weather", open + "<atem:parameter name=\"days\">3</atem:parameter>\n" + close,
                             R"({"name":"get_weather","args":{"days":3}})");
    const Ids bad_days = call("get_weather", open + "<atem:parameter name=\"city\">Paris</atem:parameter>\n"
                                             "<atem:parameter name=\"days\">x</atem:parameter>\n" + close,
                              R"({"name":"get_weather","args":{"city":"Paris","days":"x"}})");
    const Ids loose = call("free_tool", "anything {at all", "anything {at all");
    const Ids think = msg("self", prose);

    // no tools: any reasoning, then the JSON alone
    spec.out.json = true;
    auto g = server::output_grammar(spec);
    CHECK(walks(g, seq({msg("user", json), done})));
    CHECK(walks(g, seq({think, more, think, more, msg("user", json), done})));
    CHECK(!walks(g, seq({think, done})));
    CHECK(!walks(g, msg("user", prose)));
    CHECK(!walks(g, seq({msg("user", json), more, msg("user", json)})));
    CHECK(!walks(g, good));
    if (muse) CHECK(!walks(g, msg("commentary", prose)));

    // with tools: calls in place of the JSON
    spec.calls_allowed = true;
    g = server::output_grammar(spec);
    CHECK(walks(g, seq({think, more, msg("user", json), done})));
    CHECK(walks(g, seq({think, more, good, done})));
    CHECK(walks(g, seq({good, more, loose, done})));
    CHECK(!walks(g, seq({good, more, msg("user", json)})));
    CHECK(!walks(g, no_city));
    CHECK(!walks(g, bad_days));
    CHECK(!walks(g, call("other", "x", "x")));
    if (muse) CHECK(walks(g, seq({call("files.read", "x", ""), done})));

    // the prompt ended inside the answer
    server::OutputSpec inside = spec;
    inside.in_answer = true;
    CHECK(server::output_grammar_key(inside) != server::output_grammar_key(spec));
    g = server::output_grammar(inside);
    CHECK(walks(g, muse ? seq({json, done}) : seq({json, {v.end}, done})));
    CHECK(!walks(g, prose));

    // no response_format: free text, the strict tool's calls held
    spec.out.json = false;
    spec.out.schema = nullptr;
    g = server::output_grammar(spec);
    CHECK(walks(g, seq({think, more, msg("user", prose), done})));
    CHECK(walks(g, seq({think, more, msg("user", prose), more, good, done})));
    CHECK(walks(g, seq({think, done})));
    CHECK(!walks(g, seq({think, more, bad_days})));

    // a required call: no end before it, and a message the server closes empty for it
    spec.call_required = true;
    g = server::output_grammar(spec);
    CHECK(!walks(g, seq({think, done})));
    CHECK(walks(g, seq({think, more, good, done})));
    CHECK(walks(g, muse ? seq({v.encode(" to=get_w"), {v.message}, more, good, done})
                        : seq({{v.start}, v.encode("get_w"), {v.end}, good, done})));
    CHECK(!walks(g, muse ? seq({v.encode("hello"), {v.message}}) : seq({{v.start}, v.encode("hello")})));
    CHECK(!walks(g, seq({think, more, no_city})));
  }
}

// Logits over the vocabulary with a seeded spread; `favour` ids lifted to the top in order.
std::vector<float> logits_row(std::mt19937& rng, const std::vector<uint32_t>& favour = {}) {
  std::normal_distribution<float> n(0.0f, 2.0f);
  std::vector<float> row(vocab().table->size());
  for (float& x : row) x = n(rng);
  float top = 20.0f;
  for (uint32_t id : favour) row[id] = top--;
  return row;
}

// The row's best `cover` ids (filter_probs' order), as the device's candidate read gives them.
server::TopRows top_of(const std::vector<float>& row, uint32_t cover, std::vector<uint32_t>& ids, std::vector<float>& lg) {
  std::vector<uint32_t> order(row.size());
  for (uint32_t i = 0; i < order.size(); ++i) order[i] = i;
  std::ranges::sort(order, [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
  ids.assign(order.begin(), order.begin() + cover);
  std::ranges::reverse(ids);   // any order
  lg.clear();
  for (uint32_t id : ids) lg.push_back(row[id]);
  return {ids.data(), lg.data(), cover, cover};
}

void sampler_cases() {
  const Vocab& v = vocab();
  const auto g = schema_grammar(kSchema);
  const uint32_t vu = v.table->size();
  std::mt19937 rng(7);
  // a constrained row: every draw allowed, and the candidates decide it as the whole row does
  uint32_t decided = 0, handed = 0, scaled = 0;
  for (int trial = 0; trial < 200; ++trial) {
    Constraint c(g, v.table);
    const std::vector<uint32_t> pre = v.encode(R"({"name":"x","kind":)");
    const size_t keep = static_cast<size_t>(trial) % (pre.size() + 1);
    for (size_t i = 0; i < keep; ++i) c.advance(pre[i]);
    server::Sampling s;
    s.greedy = false;
    s.temperature = 0.8f;
    s.top_k = trial % 3 == 0 ? 1 : 5;
    s.top_p = 0.95f;
    s.constrain(c);
    CHECK(!s.greedy);
    const std::vector<float> row = logits_row(rng, trial % 2 ? std::vector<uint32_t>{v.id.at("\"a\""), v.id.at("x")}
                                                             : std::vector<uint32_t>{});
    const server::FilteredProbs whole = server::filter_probs(row.data(), vu, s);
    CHECK(!whole.ids.empty());
    for (uint32_t id : whole.ids) CHECK(c.row().allows(id));
    const uint32_t drawn = server::draw(whole, server::Noise{uint64_t(trial), 3});
    CHECK(c.row().allows(drawn));
    std::vector<uint32_t> ids;
    std::vector<float> lg;
    const server::TopRows top = top_of(row, 16, ids, lg);
    CHECK(!server::top_rows_exact(s, top.cover));
    CHECK(server::top_rows_usable(s, top.cover));
    if (const auto f = server::filter_top_penalised(top, 0, vu, s, {})) {
      ++decided;
      CHECK(f->ids == whole.ids);
      if (f->scaled) {   // decided on fewer than top-k candidates: the probabilities one common factor apart
        ++scaled;
        for (size_t i = 0; i < whole.ids.size(); ++i)
          CHECK(std::abs(f->probs[i] / f->mass - whole.probs[i] / whole.mass) <= 1e-12);
      } else {
        CHECK(f->probs == whole.probs);
        CHECK(f->mass == whole.mass);
      }
    } else {
      ++handed;
    }
    // the whole-row fallback draws the same id
    CHECK_EQ(server::draw(top, 0, vu, s, server::Noise{uint64_t(trial), 3}, {}, [&](uint32_t) { return row.data(); }),
             drawn);
  }
  CHECK(decided > 0);
  CHECK(handed > 0);
  CHECK(scaled > 0);
  // the draft check: drafts the grammar allows are kept while the target draws them, the first it refuses ends the
  // acceptance, and the id in its place is the masked row's
  {
    Constraint c(g, v.table);
    const std::vector<uint32_t> pre = v.encode(R"({"name":"x)");
    for (uint32_t id : pre) c.advance(id);
    server::Sampling s;
    s.constrain(c);   // greedy: top-k 1 on the host over the masked rows
    const uint32_t x = v.id.at("\",");               // the pending id (allowed: it closes the string)
    const uint32_t d1 = v.id.at("\"");               // opens the next key: allowed after x
    const uint32_t d2 = v.id.at("tags");             // "tags" is not the next key ("kind" is): refused
    const uint32_t d3 = v.id.at("\":");
    std::vector<std::vector<float>> rows = {logits_row(rng, {d1}), logits_row(rng, {d2, v.id.at("kind")}),
                                            logits_row(rng, {d3}), logits_row(rng)};
    std::vector<float> flat;
    for (const auto& r : rows) flat.insert(flat.end(), r.begin(), r.end());
    const uint32_t drafts[3] = {d1, d2, d3};
    const std::vector<uint32_t> history = {x, d1, d2, d3};
    const server::AcceptResult a =
        server::accept_sampled(flat.data(), drafts, 3, vu, vu, s, server::Noise{1, 10}, history);
    CHECK_EQ(a.accepted, 1u);
    CHECK_EQ(a.next_token, v.id.at("kind"));   // the masked argmax of row 1: the refused leader skipped
    // the same over the candidate rows
    std::vector<uint32_t> cids;
    std::vector<float> clg;
    for (const auto& r : rows) {
      std::vector<uint32_t> i;
      std::vector<float> l;
      top_of(r, 16, i, l);
      cids.insert(cids.end(), i.begin(), i.end());
      clg.insert(clg.end(), l.begin(), l.end());
    }
    const server::TopRows top{cids.data(), clg.data(), 16, 16};
    const server::AcceptResult b = server::accept_sampled(top, drafts, 3, vu, s, server::Noise{1, 10}, history,
                                                          [&](uint32_t i) { return flat.data() + size_t(i) * vu; });
    CHECK_EQ(b.accepted, a.accepted);
    CHECK_EQ(b.next_token, a.next_token);
    // a draft refused at the first place: nothing kept, the masked argmax of row 0
    const uint32_t bad[1] = {v.id.at("}")};
    const std::vector<uint32_t> h2 = {x, bad[0]};
    std::vector<float> r0 = logits_row(rng, {bad[0], d1});
    const server::AcceptResult c0 = server::accept_sampled(r0.data(), bad, 1, vu, vu, s, server::Noise{1, 10}, h2);
    CHECK_EQ(c0.accepted, 0u);
    CHECK_EQ(c0.next_token, d1);
  }
}

void refusal_cases() {
  const auto refused = [](const std::string& body, const std::string& word, bool messages = false) {
    try {
      if (messages) (void)server::parse_messages(body, server::Sampling{}, nullptr);
      else (void)server::parse_request(body, true);
    } catch (const server::BadRequest& e) {
      if (std::string(e.what()).find(word) == std::string::npos) {
        std::fprintf(stderr, "refusal without \"%s\": %s\n", word.c_str(), e.what());
        return false;
      }
      return true;
    }
    return false;
  };
  const std::string msgs = R"("messages":[{"role":"user","content":"hi"}])";
  const auto rf = [&](const std::string& schema, bool strict) {
    return "{" + msgs + R"(,"response_format":{"type":"json_schema","json_schema":{"name":"x","strict":)" +
           (strict ? "true" : "false") + R"(,"schema":)" + schema + "}}}";
  };
  CHECK(refused(rf(R"({"type":"string","pattern":"^a"})", true), "\"pattern\""));
  CHECK(refused(rf(R"({"type":"object","properties":{"age":{"type":"integer","minimum":0}}})", true), "\"minimum\""));
  CHECK(refused(rf(R"({"type":"object","properties":{"age":{"type":"integer","minimum":0}}})", true), "/properties/age"));
  CHECK(refused(rf(R"({"oneOf":[{"type":"string"},{"type":"integer"}]})", true), "\"oneOf\""));
  CHECK(refused(rf(R"({"type":"string","format":"email"})", true), "\"format\""));
  CHECK(refused(rf(R"({"$ref":"#/$defs/missing"})", true), "points at nothing"));
  CHECK(refused(rf(R"({"type":"wat"})", false), "unknown type"));
  CHECK(refused("{" + msgs + R"(,"response_format":{"type":"yaml"}})", "response_format.type"));
  // not strict: read past what it cannot enforce
  const server::Request ok = server::parse_request(rf(R"({"type":"string","pattern":"^a"})", false), true);
  CHECK(ok.structured.json);
  CHECK(!ok.structured.strict);
  const server::Request obj = server::parse_request("{" + msgs + R"(,"response_format":{"type":"json_object"}})", true);
  CHECK(obj.structured.json);
  CHECK(obj.structured.schema.is_null());
  CHECK(!server::parse_request("{" + msgs + R"(,"response_format":{"type":"text"}})", true).structured.any());
  // a strict tool's parameters
  const std::string tool = "{" + msgs + R"(,"tools":[{"type":"function","function":{"name":"f","strict":true,)"
                                        R"("parameters":{"type":"object","properties":{"n":{"type":"number",)"
                                        R"("multipleOf":2}}}}}]})";
  CHECK(refused(tool, "\"multipleOf\""));
  const server::Request tools = server::parse_request(
      "{" + msgs + R"(,"tools":[{"type":"function","function":{"name":"f","strict":true,"parameters":{"type":"object",)"
                   R"("properties":{"n":{"type":"number"}}}}},{"type":"function","function":{"name":"g",)"
                   R"("parameters":{"type":"object","properties":{"n":{"type":"number","minimum":1}}}}}]})",
      true);
  CHECK(tools.structured.strict_tools == std::vector<std::string>{"f"});
  // the Messages API: output_config.format is always strict, a tool's strict flag likewise
  const std::string m = R"({"model":"m","max_tokens":8,"messages":[{"role":"user","content":"hi"}])";
  CHECK(refused(m + R"(,"output_config":{"format":{"type":"json_schema","schema":{"type":"string","pattern":"x"}}}})",
                "\"pattern\"", true));
  CHECK(refused(m + R"(,"tools":[{"name":"t","strict":true,"input_schema":{"type":"object","properties":)"
                    R"({"a":{"type":"string","format":"uri"}}}}]})",
                "\"format\"", true));
  const server::Request mr = server::parse_messages(
      m + R"(,"output_config":{"format":{"type":"json_schema","schema":{"type":"object"}}}})", server::Sampling{},
      nullptr);
  CHECK(mr.structured.json);
  CHECK(mr.structured.strict);
}

void forced_prefix_and_single_cases() {
  const Vocab& v = vocab();
  // Strict object with required keys "name" and "kind" (optional whitespace allows single-space/no-space, so test
  // an exact literal rule for forced_bytes + forced_single and schema grammar for forced_single at EOS/marker).
  {
    auto g = std::make_shared<server::grammar::Grammar>();
    const uint32_t root = g->add_rule();
    std::vector<server::grammar::Elem> seq = g->lit(R"({"name":")");
    seq.push_back(g->marker({v.eos}));
    g->alt(root, std::move(seq));
    g->set_root(root);
    g->finish();

    server::grammar::Matcher m(g);
    CHECK_EQ(m.forced_byte(m.start()), int('{'));
    CHECK_EQ(m.forced_bytes(m.start()), std::string(R"({"name":")"));

    Constraint c(g, v.table);
    const std::vector<uint32_t> fp = c.forced_prefix({}, 16);
    CHECK(!fp.empty());
    // Decoded bytes of forced_prefix (excluding final EOS marker) must equal {"name":", followed by EOS!
    CHECK_EQ(fp.back(), v.eos);
    std::string decoded;
    for (size_t i = 0; i + 1 < fp.size(); ++i) decoded += v.table->bytes[fp[i]];
    CHECK_EQ(decoded, std::string(R"({"name":")"));

    // After advancing through {"name":", the only allowed token in the entire vocabulary is v.eos -> forced_single!
    for (size_t i = 0; i + 1 < fp.size(); ++i) c.advance(fp[i]);
    const auto only = c.row().forced_single();
    CHECK(only.has_value());
    CHECK_EQ(*only, v.eos);

    // filter_probs AND filter_top_penalised return {v.eos, prob 1.0} even when v.eos is NOT in the GPU top-16!
    std::mt19937 rng(123);
    std::vector<float> row = logits_row(rng);
    row[v.eos] = -100.0f;  // deliberately excluded from raw top-16
    server::Sampling s;
    s.greedy = false;
    s.temperature = 0.8f;
    s.top_k = 5;
    s.constrain(c);
    const server::FilteredProbs whole = server::filter_probs(row.data(), v.table->size(), s);
    CHECK_EQ(whole.ids.size(), size_t(1));
    CHECK_EQ(whole.ids[0], v.eos);
    CHECK_EQ(whole.probs[0], 1.0);

    std::vector<uint32_t> cids;
    std::vector<float> clg;
    const server::TopRows top = top_of(row, 16, cids, clg);
    CHECK(std::ranges::find(cids, v.eos) == cids.end());  // confirmed absent from GPU top-16
    const auto fast = server::filter_top_penalised(top, 0, v.table->size(), s, {});
    CHECK(fast.has_value());  // zero-D2H fast path succeeds without reading full row!
    CHECK_EQ(fast->ids.size(), size_t(1));
    CHECK_EQ(fast->ids[0], v.eos);
    CHECK_EQ(fast->probs[0], 1.0);
  }
  // On the full JSON schema, forced_prefix at `{"name":"x",` covers `"kind"` boilerplate cleanly.
  {
    const auto g = schema_grammar(kSchema);
    Constraint c(g, v.table);
    for (uint32_t id : v.encode(R"({"name":"x","ki)")) c.advance(id);
    const std::vector<uint32_t> fp = c.forced_prefix({}, 8);
    CHECK(!fp.empty());
    std::string dec;
    for (uint32_t id : fp) dec += v.table->bytes[id];
    CHECK(dec.starts_with("nd\""));
  }
}

}  // namespace

int main() {
  schema_cases();
  mask_cases();
  output_cases();
  message_cases();
  sampler_cases();
  refusal_cases();
  forced_prefix_and_single_cases();
  std::printf("structured_output_test: ok\n");
  return 0;
}
