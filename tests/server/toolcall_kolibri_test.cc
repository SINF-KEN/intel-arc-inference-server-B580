// Kolibri-1's reasoning and hermes JSON tool-call parser (server/toolcall_kolibri.h).
//   toolcall_kolibri_test <tests/tokenizer>
// Every parse is checked whole, byte at a time and in random 1-7 byte pieces (streaming
// rule: the deltas of any split concatenate to the whole-text parse). Cases:
//   - the round trip: every assistant turn of the HF renders of kolibri_template_cases.json (reasoning
//     before and after the last query, content, one and two calls, German arguments, <think> inside
//     content) parses back to the message the template rendered;
//   - reasoning opened by the model (with thinking on the prompt ends in
//     "<|im_start|>assistant\n"), thinking off (the output is the answer), whitespace before <think>,
//     reasoning cut by the end of generation, a lone </think>, <think> later in the text;
//   - a call that is not valid JSON (a missing brace) or not a call (no name, a name
//     with whitespace, array arguments) becomes content verbatim with its tags; a call cut by
//     max_tokens is dropped (neither a call nor content); "arguments" as a JSON string holding an
//     object; two calls separated by "\n"; content around calls; schema typing; whitespace-only content dropped;
//   - German argument strings keep their bytes (also from \u escapes), and the
//     server's arguments text (nlohmann's dump) writes them as UTF-8, not re-escaped;
//   - raw newlines / tabs / control bytes inside string arguments (multi-line file contents, patches; HF
//     Kolibri-1 discussions #8 / #9) are repaired into the call, also inside a string-held arguments
//     object; still-broken bodies stay content verbatim; the fuzz writes half its calls in that raw form;
//   - the shared parse_json_call;
//   - a fuzz: 2000 generated outputs (reasoning or not, content with tag fragments, 0-3 valid calls
//     with random arguments) parse to the generated structure, and the same outputs cut at a random
//     byte, with broken calls spliced in, parse identically under every split.
#include <cstdio>
#include <fstream>
#include <random>
#include <sstream>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "server/chat_format.h"
#include "server/toolcall.h"
#include "server/toolcall_kolibri.h"

namespace {

using json = nlohmann::json;
using server::Delta;
using server::KolibriOutputStream;
using server::ParsedOutput;

std::string slurp(const std::string& path) {
  std::ifstream file(path, std::ios::binary);
  CHECK(file.good());
  std::stringstream contents;
  contents << file.rdbuf();
  return contents.str();
}

ParsedOutput collect(const std::vector<Delta>& deltas) {
  ParsedOutput out;
  for (const Delta& d : deltas) {
    if (d.kind == Delta::Reasoning) out.reasoning += d.text;
    if (d.kind == Delta::Content) out.content += d.text;
    if (d.kind == Delta::Call) {
      CHECK_EQ(d.index, static_cast<uint32_t>(out.tool_calls.size()));
      out.tool_calls.push_back(d.call);
    }
  }
  return out;
}

bool same(const ParsedOutput& a, const ParsedOutput& b) {
  if (a.reasoning != b.reasoning || a.content != b.content) return false;
  if (a.tool_calls.size() != b.tool_calls.size()) return false;
  for (size_t i = 0; i < a.tool_calls.size(); ++i) {
    if (a.tool_calls[i].name != b.tool_calls[i].name) return false;
    if (a.tool_calls[i].arguments != b.tool_calls[i].arguments) return false;
  }
  return true;
}

std::string show(const ParsedOutput& p) {
  json calls = json::array();
  for (const auto& c : p.tool_calls) calls.push_back({{"name", c.name}, {"arguments", c.arguments}});
  return json({{"reasoning", p.reasoning}, {"content", p.content}, {"calls", calls}}).dump();
}

ParsedOutput stream(const std::string& text, const json& tools, const std::vector<size_t>& sizes) {
  KolibriOutputStream s(tools);
  std::vector<Delta> all;
  size_t at = 0;
  for (size_t i = 0; at < text.size(); ++i) {
    const size_t n = sizes[i % sizes.size()];
    const std::vector<Delta> d = s.push(text.substr(at, n));
    all.insert(all.end(), d.begin(), d.end());
    at += n;
  }
  const std::vector<Delta> d = s.finish();
  all.insert(all.end(), d.begin(), d.end());
  return collect(all);
}

uint32_t g_seed = 11;
size_t g_parses = 0;

// The whole-text parse equals byte-at-a-time and random 1-7 byte streaming.
ParsedOutput parse_checked(const std::string& text, const json& tools) {
  const ParsedOutput whole = server::parse_output_kolibri(text, tools);
  for (const server::ToolCall& c : whole.tool_calls) {
    CHECK(c.arguments.is_object());
    CHECK_EQ(c.id.size(), 29U);
    CHECK(c.id.rfind("call_", 0) == 0);
  }
  const ParsedOutput bytes = stream(text, tools, {1});
  if (!same(whole, bytes)) {
    std::fprintf(stderr, "byte stream differs for %s\n  whole: %s\n  bytes: %s\n", json(text).dump().c_str(),
                 show(whole).c_str(), show(bytes).c_str());
    CHECK(false);
  }
  std::mt19937 rng(g_seed++);
  std::vector<size_t> sizes(64);
  for (size_t& n : sizes) n = 1 + rng() % 7;
  const ParsedOutput pieces = stream(text, tools, sizes);
  if (!same(whole, pieces)) {
    std::fprintf(stderr, "random pieces differ for %s\n  whole: %s\n  split: %s\n", json(text).dump().c_str(),
                 show(whole).c_str(), show(pieces).c_str());
    CHECK(false);
  }
  ++g_parses;
  return whole;
}

void expect(const std::string& text, const json& tools, const std::string& reasoning, const std::string& content,
            const json& calls) {
  const ParsedOutput p = parse_checked(text, tools);
  bool ok = p.reasoning == reasoning && p.content == content && p.tool_calls.size() == calls.size();
  for (size_t i = 0; ok && i < calls.size(); ++i)
    ok = p.tool_calls[i].name == calls[i].at(0).get<std::string>() && nlohmann::json(p.tool_calls[i].arguments) == calls[i].at(1);
  if (!ok) {
    std::fprintf(stderr, "parse of %s\n  got:  %s\n  want: %s\n", json(text).dump().c_str(), show(p).c_str(),
                 json({{"reasoning", reasoning}, {"content", content}, {"calls", calls}}).dump().c_str());
    CHECK(false);
  }
}

const json kTools = json::parse(R"([
  {"type":"function","function":{"name":"read","parameters":{"type":"object","properties":{
    "filePath":{"type":"string"},"offset":{"type":"integer"},"limit":{"type":"integer"}}}}},
  {"type":"function","function":{"name":"grep","parameters":{"type":"object","properties":{
    "pattern":{"type":"string"},"path":{"type":"string"},"include":{"type":["string","null"]}}}}},
  {"type":"function","function":{"name":"f","parameters":{"type":"object","properties":{"a":{"type":"integer"}}}}}
])");

// --- calls the open reasoning ends in ---------------------------------------------
void case_open_thinking() {
  const std::string call = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}}\n</tool_call>";
  const std::string read = "<tool_call>{\"name\": \"read\", \"arguments\": {\"filePath\": \"/x\"}}</tool_call>";
  const json f = json::array({"f", {{"a", 1}}}), r = json::array({"read", {{"filePath", "/x"}}});
  const json none = json::array();
  expect("<think>\nplan\n\n" + call, kTools, "plan", "", json::array({f}));
  expect("<think>\nplan\n" + call + "\n" + read + "\n", kTools, "plan", "", json::array({f, r}));
  expect("<think>" + call, kTools, "", "", json::array({f}));
  // a mention before the ending stays reasoning
  expect("<think>\nI use <tool_call> here.\n" + call, kTools, "I use <tool_call> here.", "", json::array({f}));
  expect("<think>\n" + read + " or\n" + call, kTools, read + " or", "", json::array({f}));
  // text after it, a tool the request does not have, a body that is no call, no tools: reasoning, verbatim
  expect("<think>\nplan\n" + call + "\nNo.", kTools, "plan\n" + call + "\nNo.", "", none);
  const std::string unknown = "<tool_call>\n{\"name\": \"g\", \"arguments\": {}}\n</tool_call>";
  const std::string broken = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": }\n</tool_call>";
  for (const std::string& t : {unknown, call + unknown, broken})
    expect("<think>\nplan\n" + t, kTools, "plan\n" + t, "", none);
  expect("<think>\nplan\n" + call, nullptr, "plan\n" + call, "", none);
  for (size_t n = 1; n < call.size(); ++n) {   // cut anywhere
    std::string want = "plan\n" + call.substr(0, n);
    while (want.back() == '\n' || want.back() == ' ') want.pop_back();
    expect("<think>\nplan\n" + call.substr(0, n), kTools, want, "", none);
  }
  // not ended by the model
  KolibriOutputStream s(kTools);
  std::vector<Delta> all = s.push("<think>\nplan\n" + call);
  CHECK_EQ(collect(all).reasoning, std::string("plan"));   // the call is held
  const std::vector<Delta> d = s.finish(false);
  all.insert(all.end(), d.begin(), d.end());
  CHECK_EQ(collect(all).reasoning, "plan\n" + call);
  CHECK(collect(all).tool_calls.empty());
  std::printf("open thinking: calls the reasoning ends in are calls; mentioned, cut, unknown or followed by text: reasoning\n");
}

// --- the round trip through the HF renders --------------------------------------------------------
std::string strip_nl(const std::string& s) {
  size_t b = 0, e = s.size();
  while (b < e && s[b] == '\n') ++b;
  while (e > b && s[e - 1] == '\n') --e;
  return s.substr(b, e - b);
}

void case_round_trip(const std::string& dir) {
  const json spec = json::parse(slurp(dir + "/kolibri_template_cases.json"));
  const std::string turn = "<|im_start|>assistant\n";
  size_t turns = 0, calls = 0, with_reasoning = 0;
  for (const json& c : spec.at("cases")) {
    const std::string name = c.at("name");
    json tools = nullptr;
    if (c.at("tools").is_array()) {
      tools = json::array();
      for (const json& n : c.at("tools")) tools.push_back(spec.at("tools").at(n.get<std::string>()));
    }
    const std::string text = slurp(dir + "/kolibri_template_" + name + ".txt");
    std::vector<const json*> assistants;
    for (const json& m : c.at("messages"))
      if (m.at("role") == "assistant") assistants.push_back(&m);
    size_t at = 0, k = 0;
    for (size_t i = text.find(turn); i != std::string::npos; i = text.find(turn, at)) {
      const size_t body = i + turn.size();
      const size_t end = text.find("<|im_end|>", body);
      if (end == std::string::npos) break;   // the generation prompt
      // What the model generated for this turn is everything after the generation prompt.
      const std::string generated = text.substr(body, end - body);
      CHECK(k < assistants.size());
      const json& m = *assistants[k++];
      const ParsedOutput p = parse_checked(generated, tools);
      // The template's own reading of the message (its reasoning / content split).
      std::string content = m.at("content").is_string() ? m.at("content").get<std::string>() : "";
      std::string reasoning;
      if (m.contains("reasoning") && m.at("reasoning").is_string()) {
        reasoning = m.at("reasoning");
      } else if (m.contains("reasoning_content") && m.at("reasoning_content").is_string()) {
        reasoning = m.at("reasoning_content");
      } else if (content.find("</think>") != std::string::npos) {
        const std::string before = content.substr(0, content.find("</think>"));
        reasoning = before.substr(before.rfind("<think>") == std::string::npos ? 0 : before.rfind("<think>") + 7);
        content = content.substr(content.rfind("</think>") + 8);
      }
      while (!content.empty() && content.front() == '\n') content.erase(0, 1);
      // A turn before the last user query is rendered without its reasoning.
      const bool rendered = generated.rfind("<think>\n", 0) == 0;
      const std::string want_reasoning = rendered ? strip_nl(reasoning) : "";
      bool ok = p.reasoning == want_reasoning && p.content == content;
      const json want_calls = m.contains("tool_calls") ? m.at("tool_calls") : json::array();
      ok = ok && p.tool_calls.size() == want_calls.size();
      for (size_t j = 0; ok && j < want_calls.size(); ++j)
        ok = p.tool_calls[j].name == want_calls[j].at("function").at("name").get<std::string>() &&
             nlohmann::json(p.tool_calls[j].arguments) == want_calls[j].at("function").at("arguments");
      if (!ok) {
        std::fprintf(stderr, "round trip %s turn %zu: %s\n  from %s\n", name.c_str(), k, show(p).c_str(),
                     json(generated).dump().c_str());
        CHECK(false);
      }
      calls += p.tool_calls.size();
      with_reasoning += rendered ? 1 : 0;
      ++turns;
      at = end;
    }
    CHECK_EQ(k, assistants.size());
  }
  CHECK_EQ(turns, 8U);
  CHECK_EQ(calls, 5U);
  CHECK_EQ(with_reasoning, 7U);
  std::printf("round trip: %zu assistant turns (%zu with reasoning), %zu calls parse back to their messages\n",
              turns, with_reasoning, calls);
}

// --- reasoning opened by the model -------------------------------------------------
void case_reasoning() {
  const json none = json::array();
  // Thinking on: the output opens <think>; the newline after it and the whitespace before </think>
  // are the template's, not the reasoning's; the blank line after </think> is not content.
  expect("<think>\nLet me think.\nOk.\n</think>\n\nThe answer is 4.", nullptr, "Let me think.\nOk.",
         "The answer is 4.", none);
  // Thinking off (the prompt ended in "<think>\n\n</think>\n\n"): the output is the answer.
  expect("The answer is 4.", nullptr, "", "The answer is 4.", none);
  // Whitespace before <think> is not content.
  expect("\n \n<think>\nx\n</think>\n\ny", nullptr, "x", "y", none);
  // Reasoning cut by the end of generation is reasoning (trailing whitespace dropped).
  expect("<think>\nstill thinking </thi", nullptr, "still thinking </thi", "", none);
  expect("<think>\nstill thinking\n\n", nullptr, "still thinking", "", none);
  // A prefix of <think> at the very end is content; an empty reasoning block is none.
  expect("<thi", nullptr, "", "<thi", none);
  expect("<think></think>answer", nullptr, "", "answer", none);
  expect("<think>\n\n</think>\n\nanswer", nullptr, "", "answer", none);
  // A close tag without an open one, and <think> after other text, are content.
  expect("plain </think> text", nullptr, "", "plain </think> text", none);
  expect("Sure. <think>no</think> done", nullptr, "", "Sure. <think>no</think> done", none);
  // A call inside reasoning is reasoning text (calls live in the body).
  expect("<think>\nmaybe <tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>\n</think>\n\nok", kTools,
         "maybe <tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>", "ok", none);
  // Reasoning keeps inner whitespace verbatim.
  expect("<think>\n  a\n\n  b  \n</think>\n\nc", nullptr, "  a\n\n  b", "c", none);
  std::printf("reasoning: opened by the model, thinking off, whitespace before <think>, cut, lone tags\n");
}

// --- calls that are not valid JSON, or cut -----------------------------------------
void case_calls() {
  const json none = json::array();
  // The template's own form: content, "\n", the call.
  expect("<think>\nRead it.\n</think>\n\nReading.\n<tool_call>\n{\"name\": \"read\", \"arguments\": "
         "{\"filePath\": \"/w/a.cc\", \"offset\": 12}}\n</tool_call>",
         kTools, "Read it.", "Reading.", json::array({json::array({"read", {{"filePath", "/w/a.cc"}, {"offset", 12}}})}));
  // A missing brace: content, verbatim with its tags and the newline before it.
  const std::string broken = "<tool_call>\n{\"name\": \"f\", \"arguments\": {\"a\": 1}\n</tool_call>";
  expect("Calling.\n" + broken, kTools, "", "Calling.\n" + broken, none);
  expect(broken, kTools, "", broken, none);
  // Cut by max_tokens inside the call: dropped - neither a call nor content; the text before it stays.
  expect("Ok.\n<tool_call>\n{\"name\": \"read\", \"argu", kTools, "", "Ok.\n", none);
  expect("<tool_call>", kTools, "", "", none);
  expect("x <tool_ca", kTools, "", "x <tool_ca", none);
  // "arguments" as a JSON string holding an object; absent; null.
  expect("<tool_call>\n{\"name\": \"f\", \"arguments\": \"{\\\"a\\\": 1}\"}\n</tool_call>", kTools, "", "",
         json::array({json::array({"f", {{"a", 1}}})}));
  expect("<tool_call>{\"name\": \"f\"}</tool_call>", kTools, "", "", json::array({json::array({"f", json::object()})}));
  expect("<tool_call>{\"name\": \"f\", \"arguments\": null}</tool_call>", kTools, "", "",
         json::array({json::array({"f", json::object()})}));
  // Not a call: no name, a name with whitespace, array arguments, a string that is not an object.
  for (const std::string& body : {std::string("{\"arguments\": {}}"), std::string("{\"name\": \"a b\", \"arguments\": {}}"),
                                  std::string("{\"name\": \"f\", \"arguments\": [1]}"),
                                  std::string("{\"name\": \"f\", \"arguments\": \"[1]\"}"), std::string("not json")}) {
    const std::string raw = "<tool_call>" + body + "</tool_call>";
    expect(raw, kTools, "", raw, none);
  }
  // Two calls separated by "\n" (the template's parallel form): no content between them.
  expect("<tool_call>\n{\"name\": \"grep\", \"arguments\": {\"pattern\": \"TODO\"}}\n</tool_call>\n<tool_call>\n"
         "{\"name\": \"read\", \"arguments\": {\"filePath\": \"/r\"}}\n</tool_call>",
         kTools, "", "",
         json::array({json::array({"grep", {{"pattern", "TODO"}}}), json::array({"read", {{"filePath", "/r"}}})}));
  // A valid call, then a broken one: one call, the broken one content.
  expect("<tool_call>{\"name\": \"f\", \"arguments\": {\"a\": 2}}</tool_call>\n<tool_call>{\"name\": </tool_call>",
         kTools, "", "<tool_call>{\"name\": </tool_call>", json::array({json::array({"f", {{"a", 2}}})}));
  // Content after a call; whitespace after a call dropped.
  expect("<tool_call>{\"name\": \"f\", \"arguments\": {}}</tool_call>\n\nDone.", kTools, "", "Done.",
         json::array({json::array({"f", json::object()})}));
  // The first </tool_call> closes (vLLM's hermes regex is non-greedy).
  expect("<tool_call>{\"name\": \"read\", \"arguments\": {\"filePath\": \"</tool_call>\"}}</tool_call>", kTools, "",
         "<tool_call>{\"name\": \"read\", \"arguments\": {\"filePath\": \"</tool_call>\"}}</tool_call>", none);
  // Schema typing: a schema string written as a number is its JSON text; integers stay integers;
  // a string | null schema written as null stays null (the call is JSON: nothing is guessed).
  expect("<tool_call>{\"name\": \"read\", \"arguments\": {\"filePath\": 123, \"limit\": 5}}</tool_call>", kTools, "",
         "", json::array({json::array({"read", {{"filePath", "123"}, {"limit", 5}}})}));
  expect("<tool_call>{\"name\": \"grep\", \"arguments\": {\"pattern\": \"x\", \"include\": null}}</tool_call>", kTools,
         "", "", json::array({json::array({"grep", {{"pattern", "x"}, {"include", nullptr}}})}));
  // Whitespace-only content is dropped; content whitespace at the very end is kept.
  expect("\n\n", nullptr, "", "", none);
  expect("<think>\nx\n</think>\n\n", nullptr, "x", "", none);
  expect("Hello\n", nullptr, "", "Hello\n", none);
  expect("  Hello", nullptr, "", "  Hello", none);
  std::printf("calls: valid, broken (verbatim with tags), cut, string arguments, two calls, schema typing\n");
}

// --- raw control bytes inside string arguments (HF Kolibri-1 discussions #8 / #9) --------------------
void case_raw_controls() {
  const json none = json::array();
  const json write_tools = json::parse(R"([{"type":"function","function":{"name":"write","parameters":{"type":"object",
    "properties":{"path":{"type":"string"},"content":{"type":"string"}}}}}])");
  // A multi-line file content written with raw newlines and a raw tab: the call, the bytes kept.
  const std::string file = "int main() {\n\treturn 0;\r\n}\n";
  expect("Schreibe.\n<tool_call>\n{\"name\": \"write\", \"arguments\": {\"path\": \"/w/a.c\", \"content\": \"" + file +
             "\"}}\n</tool_call>",
         write_tools, "", "Schreibe.", json::array({json::array({"write", {{"path", "/w/a.c"}, {"content", file}}})}));
  // Raw newlines outside strings are JSON whitespace already; escaped ones stay as written; mixed in one value.
  expect("<tool_call>\n{\n  \"name\": \"write\",\n  \"arguments\": {\"content\": \"a\\nb\nc\\\\\"}\n}\n</tool_call>",
         write_tools, "", "", json::array({json::array({"write", {{"content", "a\nb\nc\\"}}})}));
  // Other control bytes become \u escapes; a quote escaped before a raw newline does not end the string.
  expect(std::string("<tool_call>{\"name\": \"write\", \"arguments\": {\"content\": \"x\x01y \\\"q\\\"\nz\"}}</tool_call>"),
         write_tools, "", "", json::array({json::array({"write", {{"content", "x\x01y \"q\"\nz"}}})}));
  // A patch (apply_patch style) with an apostrophe, braces and German text inside the string.
  const std::string patch = "*** Begin Patch\n*** Update File: a.py\n@@\n-x = {'a': 1}\n+x = {'a': 2}  # Größe\n*** End Patch";
  expect("<tool_call>\n{\"name\": \"apply_patch\", \"arguments\": {\"input\": \"" + patch + "\"}}\n</tool_call>", nullptr,
         "", "", json::array({json::array({"apply_patch", {{"input", patch}}})}));
  // "arguments" as a string holding an object whose string has raw newlines (repaired in both layers).
  expect("<tool_call>{\"name\": \"write\", \"arguments\": \"{\\\"content\\\": \\\"l1\nl2\\\"}\"}</tool_call>", write_tools,
         "", "", json::array({json::array({"write", {{"content", "l1\nl2"}}})}));
  // Still broken after the repair (a missing brace; an unterminated string; a backslash before a raw
  // newline): content verbatim, nothing guessed.
  for (const std::string& body : {std::string("{\"name\": \"write\", \"arguments\": {\"content\": \"a\nb\"}"),
                                  std::string("{\"name\": \"write\", \"arguments\": {\"content\": \"a\nb}}"),
                                  std::string("{\"name\": \"write\", \"arguments\": {\"content\": \"a\\\nb\"}}")}) {
    const std::string raw = "<tool_call>\n" + body + "\n</tool_call>";
    expect("Ok.\n" + raw, write_tools, "", "Ok.\n" + raw, none);
  }
  // The helper itself: only bytes inside literals change; a cut literal is not repaired.
  std::string out;
  CHECK(server::escape_raw_controls("{\n\"a\":\t\"x\ty\"\n}", out));
  CHECK_EQ(out, std::string("{\n\"a\":\t\"x\\ty\"\n}"));
  CHECK(!server::escape_raw_controls("{\"a\": \"x\\ny\"}", out));   // nothing raw
  CHECK(!server::escape_raw_controls("{\"a\": \"x\ny", out));       // ends inside the literal
  std::printf("raw controls: newlines / tabs / \\x01 inside string arguments repaired (both layers), nothing else\n");
}

// --- German bytes -------------------------------------------------------------------
void case_german() {
  const std::string pattern = "Größe „Straße“ – Donaudampfschifffahrtsgesellschaftskapitän ẞ";
  const json args = {{"pattern", pattern}, {"path", "/w/maß"}};
  const std::string text = "<think>\nIch suche „Größe“.\n</think>\n\nIch suche nach „Größe“.\n<tool_call>\n" +
                           json({{"name", "grep"}, {"arguments", args}}).dump() + "\n</tool_call>";
  const ParsedOutput p = parse_checked(text, kTools);
  CHECK_EQ(p.reasoning, std::string("Ich suche „Größe“."));
  CHECK_EQ(p.content, std::string("Ich suche nach „Größe“."));
  CHECK_EQ(p.tool_calls.size(), 1U);
  CHECK_EQ(p.tool_calls[0].arguments.at("pattern").get<std::string>(), pattern);
  // The server sends arguments as call.arguments.dump(): UTF-8 bytes, not \u escapes.
  const std::string dumped = p.tool_calls[0].arguments.dump();
  CHECK(dumped.find("Größe „Straße“") != std::string::npos);
  CHECK(dumped.find("\\u") == std::string::npos);
  // \u escapes in the model's JSON decode to the same bytes.
  const ParsedOutput q =
      parse_checked("<tool_call>{\"name\": \"grep\", \"arguments\": {\"pattern\": \"Gr\\u00f6\\u00dfe\"}}</tool_call>", kTools);
  CHECK_EQ(q.tool_calls.size(), 1U);
  CHECK_EQ(q.tool_calls[0].arguments.at("pattern").get<std::string>(), std::string("Größe"));
  std::printf("german: umlauts, ß, „…“ and a 42-letter compound keep their bytes in reasoning, content and arguments\n");
}

// --- parse_json_call -------------------------------------------------------------------------------
void case_parse_json_call() {
  server::ToolCall c;
  CHECK(server::parse_json_call("  {\"name\": \"f\", \"arguments\": {\"a\": 1}}\n", kTools, c));
  CHECK_EQ(c.name, std::string("f"));
  CHECK_EQ(nlohmann::json(c.arguments), json({{"a", 1}}));
  CHECK(c.id.empty());   // ids are the stream's
  CHECK(!server::parse_json_call("{\"name\": \"\", \"arguments\": {}}", kTools, c));
  CHECK(!server::parse_json_call("{\"name\": 3}", kTools, c));
  CHECK(!server::parse_json_call("[]", kTools, c));
  CHECK(!server::parse_json_call("{\"name\": \"f\", \"arguments\": \"nope\"}", kTools, c));
  std::printf("parse_json_call: the shared JSON body rule\n");
}

// --- the chat format's dispatch ----------------------------------------------------------------------
void case_format() {
  const server::ChatFormat f = server::ChatFormat::for_model_type("kolibri1");
  CHECK(f.kind == server::ChatFormat::Kind::Kolibri);
  CHECK(f.template_kwargs());
  CHECK(f.string_content());
  CHECK_EQ(std::string(f.name()), std::string("kolibri1"));
  CHECK(server::ChatFormat::for_model_type("qwen3_5").kind == server::ChatFormat::Kind::Qwen);
  // The parser ignores the prompt's ending (the model opens reasoning itself).
  auto parser = server::make_output_parser(f, "<|im_start|>assistant\n", json::object(), nullptr);
  std::vector<Delta> d = parser->push("<think>\nr\n</think>\n\nc");
  const std::vector<Delta> tail = parser->finish();
  d.insert(d.end(), tail.begin(), tail.end());
  const ParsedOutput p = collect(d);
  CHECK_EQ(p.reasoning, std::string("r"));
  CHECK_EQ(p.content, std::string("c"));
  // Kwargs: the seven efforts and null pass, anything else is the client's error.
  for (const char* e : {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
    server::check_template_kwargs(f, {{"reasoning_effort", e}});
  server::check_template_kwargs(f, {{"reasoning_effort", nullptr}, {"preserve_thinking", true}});
  for (const json& bad : {json({{"reasoning_effort", "extreme"}}), json({{"reasoning_effort", 3}}),
                          json({{"preserve_thinking", "yes"}})}) {
    bool threw = false;
    try {
      server::check_template_kwargs(f, bad);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
  }
  // List content becomes a string (the template concatenates content).
  const json msgs = json::array({{{"role", "user"}, {"content", json::array({{{"type", "text"}, {"text", "a"}},
                                                                              {{"type", "text"}, {"text", "b"}}})}},
                                 {{"role", "assistant"}, {"content", nullptr}}});
  const json flat = server::template_messages(f, msgs);
  CHECK_EQ(flat.at(0).at("content"), json("a\nb"));
  CHECK(flat.at(1).at("content").is_null());
  CHECK_EQ(json(server::template_messages(server::ChatFormat{}, msgs)), msgs);
  std::printf("format: kolibri1 -> Kolibri (kwargs, string content, the output parser)\n");
}

// --- the fuzz ----------------------------------------------------------------------------------------
std::string pick(std::mt19937& rng, const std::vector<std::string>& from) { return from[rng() % from.size()]; }

// Text that never forms a tag, starting and ending with a non-whitespace byte.
std::string words(std::mt19937& rng, size_t n) {
  static const std::vector<std::string> alphabet = {"a", "Größe", " ", "\n", "x y", "<too", "<thi", "</thin", "<",
                                                    ">", "{", "}", "\"", "ß", "„", "“", "tool_calls", "thinks", "\t"};
  std::string s = pick(rng, {"A", "Ö", "z", "1"});
  for (size_t i = 0; i < n; ++i) s += pick(rng, alphabet);
  return s + pick(rng, {".", "!", "b", "ä"});
}

json random_args(std::mt19937& rng) {
  json a = json::object();
  const size_t n = rng() % 4;
  for (size_t i = 0; i < n; ++i) {
    const std::string key = pick(rng, {"a", "path", "pattern", "n", "flag", "nested"});
    switch (rng() % 4) {
      case 0: a[key] = words(rng, rng() % 6); break;
      case 1: a[key] = int(rng() % 1000) - 500; break;
      case 2: a[key] = bool(rng() % 2); break;
      default: a[key] = {{"k", words(rng, 2)}, {"v", json::array({1, "two"})}};
    }
  }
  return a;
}

// A request that names no tools (null, []): the hermes call stays in the content, no call; whole and byte by byte, a cut
// call kept as text too. With tools the same text is a call.
void case_request_without_tools() {
  const server::ChatFormat f = server::ChatFormat::kolibri();
  const auto run = [&f](const json& tools, const std::string& text, size_t piece) {
    auto parser = server::make_output_parser(f, "<|im_start|>assistant\n", json::object(), tools);
    std::vector<Delta> all;
    for (size_t at = 0; at < text.size(); at += piece) {
      const std::vector<Delta> d = parser->push(text.substr(at, piece));
      all.insert(all.end(), d.begin(), d.end());
    }
    const std::vector<Delta> d = parser->finish();
    all.insert(all.end(), d.begin(), d.end());
    return collect(all);
  };
  const std::string body = "I'll read.\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"filePath\": \"/w/x.cc\"}}\n</tool_call>";
  const std::string text = "<think>\nplan\n</think>\n\n" + body;
  for (size_t piece : {text.size(), size_t(1)}) {
    for (const json& none : {json(nullptr), json::array()}) {
      const ParsedOutput p = run(none, text, piece);
      CHECK_EQ(p.reasoning, std::string("plan"));
      CHECK_EQ(p.content, body);
      CHECK(p.tool_calls.empty());
      CHECK_EQ(run(none, body.substr(0, 30), piece).content, body.substr(0, 30));
    }
    const ParsedOutput with = run(kTools, text, piece);
    CHECK_EQ(with.reasoning, std::string("plan"));
    CHECK_EQ(with.content, std::string("I'll read."));
    CHECK_EQ(with.tool_calls.size(), 1U);
    CHECK_EQ(with.tool_calls.at(0).name, std::string("read"));
  }
  std::printf("no tools: the call markup is content, no call (whole and byte by byte); with tools a call\n");
}

void case_fuzz() {
  std::mt19937 rng(20251006);
  size_t calls = 0, cut = 0;
  for (int it = 0; it < 2000; ++it) {
    std::string text, reasoning, content;
    json want = json::array();
    if (rng() % 2) {
      reasoning = words(rng, rng() % 8);
      text += pick(rng, {"", "\n", " \n"}) + "<think>\n" + reasoning + pick(rng, {"\n", "", "\n\n "}) + "</think>\n\n";
    }
    const size_t n = rng() % 4;
    if (n == 0 || rng() % 2) {
      content = words(rng, rng() % 8);
      text += content;
      if (n) text += "\n";
    }
    for (size_t i = 0; i < n; ++i) {
      const std::string name = pick(rng, {"read", "grep", "edit_file", "now"});
      const json args = random_args(rng);
      std::string call = json({{"name", name}, {"arguments", args}}).dump();
      if (rng() % 2) {
        // The model's raw form: the escaped newlines and tabs written as raw bytes (the alphabet has no
        // backslash, so every "\n" / "\t" escape in the dump is one); parses to the same arguments.
        for (const auto& [esc, raw] : {std::pair<std::string, std::string>{"\\n", "\n"}, {"\\t", "\t"}})
          for (size_t at = call.find(esc); at != std::string::npos; at = call.find(esc, at + 1)) call.replace(at, 2, raw);
      }
      text += (i ? "\n" : "") + std::string("<tool_call>\n") + call + "\n</tool_call>";
      want.push_back(json::array({name, args}));
    }
    if (n && rng() % 3 == 0) {
      const std::string after = words(rng, rng() % 4);
      text += "\n" + after;
      content += after;
    }
    expect(text, nullptr, reasoning, content, want);
    calls += n;
    // The same output cut at a random byte, or with a broken call spliced in: every split equals the whole.
    std::string other = text.substr(0, rng() % (text.size() + 1));
    if (rng() % 2) other += "\n<tool_call>\n{\"name\": \"read\", \"arguments\": {\"a\": 1}\n</tool_call>" + words(rng, 2);
    (void)parse_checked(other, kTools);
    ++cut;
  }
  std::printf("fuzz: 2000 outputs (%zu calls) parse to their structure; %zu cut / broken variants split-invariant\n",
              calls, cut);
}

}  // namespace

int main(int argc, char** argv) {
  const std::string dir = argc > 1 ? argv[1] : "tests/tokenizer";
  case_round_trip(dir);
  case_reasoning();
  case_open_thinking();
  case_calls();
  case_raw_controls();
  case_german();
  case_parse_json_call();
  case_format();
  case_request_without_tools();
  case_fuzz();
  std::printf("toolcall_kolibri_test OK: %zu parses, each whole = byte stream = random pieces\n", g_parses);
  return 0;
}
