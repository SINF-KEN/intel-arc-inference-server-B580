#pragma once

// Qwen XML tool calls and reasoning in the generated text.
// The checkpoint writes
//   <tool_call>\n<function=NAME>\n<parameter=KEY>\nVALUE\n</parameter>\n...</function>\n</tool_call>
// (vLLM's qwen3_xml / qwen3_coder format; tools/toolcall/score.py is the reference
// reading). With thinking on the prompt ends in "<think>\n", so the output up to
// "</think>" is reasoning. Pure host code: no engine, no tokenizer.
//
// Calls in open thinking, every family's alike: the model can write its calls while its reasoning is still open and end
// there. When the model ends the output itself (EOS) and the open reasoning ends in one or more complete calls - only
// whitespace between and after them, each naming a tool of the request - those are calls and the reasoning is the text
// before the first. Any other call text in the reasoning is reasoning, verbatim: one followed by more text or by the
// reasoning's close, a cut one, one of an unknown tool, one before a finish by length.
// So a stream holds the reasoning back from a call marker on for as long as such an ending is still possible: the text
// after the marker so far is the start of a call to one of the request's tools in the format's own layout, or whole
// such calls. The first byte that breaks this, or more than OutputParser::kMaxHeld bytes of it, releases the held text
// as reasoning. Nothing is sent meanwhile, as while a call after the reasoning is being written.

#include <cstdint>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

namespace server {

struct ToolCall {
  std::string id;            // "call_" + 24 hex chars
  std::string name;
  // An object, keys in the order the model wrote them (ordered_json): the response's arguments string keeps that
  // order, so a client echoing it back is rendered as the turn was generated (the session's prefix stays a prefix).
  nlohmann::ordered_json arguments;
};

struct ParsedOutput {
  std::string reasoning;  // empty when thinking is off or none was produced
  std::string content;    // text outside reasoning and outside tool calls
  std::vector<ToolCall> tool_calls;
};

// thinking: the prompt ended in "<think>\n". tools: the request's "tools" array or null.
ParsedOutput parse_output(const std::string& text, bool thinking, const nlohmann::json& tools);

struct Delta {
  enum Kind { Reasoning, Content, Call } kind = Content;
  std::string text;    // Reasoning / Content
  ToolCall call;       // Call (complete)
  uint32_t index = 0;  // Call: its position among this output's calls
  // A call the open reasoning ended in: the bytes of the output from the first such call's marker on (0: any other
  // call).
  size_t open_bytes = 0;
  // A Messages API request's first delta after the reasoning: the ids generated up to it (the thinking block's
  // signature covers them). Empty on every other delta.
  std::vector<uint32_t> reasoning_ids;
};

// what the server reads a chat request's generated text with - this file's Qwen
// XML OutputStream, or another family's (server/toolcall_kolibri.h); server/chat_format.h
// picks one per model and request.
struct OutputParser {
  virtual ~OutputParser() = default;
  virtual std::vector<Delta> push(const std::string& piece) = 0;  // a detokenised piece
  // end of generation; `eos`: the model ended it (not the length)
  virtual std::vector<Delta> finish(bool eos = true) = 0;

  // Off for a request that names no tools: the family's tool-call markup is content, verbatim, and no call is emitted
  // (vLLM parses calls only when the request gives tools). Reasoning is read either way.
  void set_parse_calls(bool on) { parse_calls_ = on; }
  // Off: a call in open thinking is always reasoning (tool_choice none).
  void set_open_calls(bool on) { open_calls_ = on; }

  static constexpr size_t kMaxHeld = 256 << 10;   // the most text held back for calls in open thinking (~64k ids)

 protected:
  // The open reasoning's text from a call marker on, read as calls up to its end.
  struct Run {
    enum Kind { Dead, Open, Calls } kind = Open;   // it cannot be calls; not settled yet; whole calls
    std::vector<ToolCall> calls;                   // the whole ones, without ids
  };
  // The run that starts at the marker at `at`. A run Dead for a text is Dead for every text that continues it.
  virtual Run read_run(const std::string& text, size_t at) const = 0;
  // The first `marker` of `text` before `end` whose run is not Dead (npos: none), and that run.
  size_t find_run(const std::string& text, const std::string& marker, size_t end, Run& run) const;
  // The run's calls as deltas; `bytes`: Delta::open_bytes.
  static void emit_run(std::vector<Delta>& out, Run& run, uint64_t seed, uint32_t& index, size_t bytes);
  bool reads_open_calls() const { return parse_calls_ && open_calls_; }

  bool parse_calls_ = true;
  bool open_calls_ = true;
};

// The whole of `text` through `stream` (push, then finish on EOS), its deltas folded into one ParsedOutput: every
// family's parse_output.
ParsedOutput fold_output(OutputParser& stream, const std::string& text);

// Length of the longest suffix of s that is a proper prefix of tag: text that may still become the tag once more
// pieces arrive. The families' streams hold that much back.
size_t tag_prefix_suffix(const std::string& s, const std::string& tag);

// Incremental form of parse_output: the concatenation of the deltas of any split of
// a text equals parse_output of the whole text (call ids aside, which each stream
// draws itself). Holds back only what may still be a tag, a call until it closes, and calls in open thinking (above).
class OutputStream : public OutputParser {
 public:
  OutputStream(bool thinking, nlohmann::json tools);
  std::vector<Delta> push(const std::string& piece) override;  // a detokenised piece
  std::vector<Delta> finish(bool eos = true) override;          // end of generation

  // A call still open when generation ends is DROPPED - neither a call nor content - unless its </function> had closed
  // (only </tool_call> missing: the call is complete). On by default for every model: a call cut
  // by max_tokens is never executed with only the parameters that closed. Off: the call is emitted with those.
  void set_drop_cut_calls(bool on) { drop_cut_calls_ = on; }

 private:
  enum class State { ReasoningStart, Reasoning, Body, Call };
  void run(std::vector<Delta>& out, bool final, bool eos);
  Run read_run(const std::string& text, size_t at) const override;
  void content(std::vector<Delta>& out, const std::string& text);
  bool close_call(std::vector<Delta>& out, const std::string& body, bool final);

  State state_;
  nlohmann::json tools_;
  std::string buf_;
  std::string held_ws_;     // Reasoning: trailing whitespace; Body: leading ws of a segment
  bool skip_ws_ = false;    // Body: drop whitespace until the next non-space (after a tag)
  bool seg_started_ = false;
  uint32_t calls_ = 0;
  uint64_t seed_;
  bool drop_cut_calls_ = true;
};

// JSON text whose arrays and objects open more than `depth` deep (brackets inside its strings do not count). The
// server holds a JSON value in a tree it copies, prints and renders level by level on the call stack, so no JSON
// from outside - a request body, a call's arguments, a value a model wrote - is read past kMaxJsonDepth: a body is
// refused, a model's value stays the text it is.
inline constexpr size_t kMaxJsonDepth = 256;
bool json_nests_past(std::string_view text, size_t depth = kMaxJsonDepth);
// The refusal of a request body that does.
inline std::string body_too_deep() {
  return "the request body nests more than " + std::to_string(kMaxJsonDepth) + " levels deep";
}

// The text a model wrote for parameter `key` of `function` as its JSON value, typed by what the tool's schema allows
// there - its "type" (a name or a list), "enum", "const", "anyOf" / "oneOf" / "allOf", a "$ref" into the tool's
// parameters, "nullable" (a JSON value keeps its key order, an integer its digits). A string only: the text as
// written. A string or null: `null` is null, anything else the text. A string beside other types: a whole JSON value
// of an allowed type, else the text. The rule is written out at the definition. A parameter a call writes twice holds
// its last value, at its first place. Exposed for tests.
nlohmann::ordered_json convert_value(const std::string& value, const std::string& function,
                             const std::string& key, const nlohmann::json& tools);

// The same reading for a strict tool's grammar (server/structured_output.h), so that it writes what convert_value
// reads. A parameter whose schema (`root`: the tool's parameters its "$ref" points into) allows a string and at most
// null beside it is raw text, and this is what the text may be; nullopt: any other parameter, a JSON literal.
struct TextForm {
  bool null = false;   // the schema allows null: the text `null` is read as null
  // the string's minLength and maxLength, in characters, from the schema that says what the string is (through
  // "$ref", an "allOf" of one, the one string among "anyOf" / "oneOf" branches)
  uint32_t min_chars = 0, max_chars = UINT32_MAX;
  // the texts it may hold where the schema lists them - "enum" and "const" values, through "$ref", "anyOf" /
  // "oneOf" and an "allOf" of one, a null as `null` where null is allowed
  std::optional<std::vector<std::string>> listed;
};
std::optional<TextForm> text_form(const nlohmann::json& schema, const nlohmann::json& root);

// Shared with the other families' parsers: how the tool's schema types `key` of `function` -
// 1 a string (or string | null, in any of the forms above), 0 other types, -1 none (no such tool or key, or no
// keyword that types it); and the call ids, "call_" + 24 hex chars from a per-stream seed. A JSON call's value that
// is no string where the schema allows a string only becomes its JSON text; a null stays null where the schema
// allows null (parse_json_call).
int schema_string_type(const std::string& function, const std::string& key,
                       const nlohmann::json& tools);
// `name` is one of the tools' names, or (`whole` false) the start of one.
bool names_tool(const nlohmann::json& tools, const std::string& name, bool whole = true);
uint64_t new_call_seed();
std::string make_call_id(uint64_t seed, uint32_t index);

// A JSON call body, Kolibri-1's hermes calls
// (server/toolcall_kolibri.h): the trimmed `body` is {"name": <string without whitespace>,
// "arguments": <object | a string holding an object | null | absent>}; an argument the tool's schema
// types as a string but written as another JSON value becomes its JSON text. Fills call.name and
// call.arguments (not call.id); false when the body does not parse as such a call.
// A body (or a string-held arguments object) that does not parse is tried once more after
// escape_raw_controls: models write multi-line string arguments (file contents, patches) with RAW
// newlines / tabs inside the string - invalid JSON that would lose
// the call. Nothing outside string literals changes and no quote or brace is guessed; a body that
// still does not parse is not a call (the stream keeps it as content).
bool parse_json_call(const std::string& body, const nlohmann::json& tools, ToolCall& call);

// The JSON text with every raw control byte (< 0x20) INSIDE a string literal escaped (\n, \r, \t, \b,
// \f, else \u00XX), bytes outside string literals copied unchanged; a literal runs from its opening
// quote through backslash escapes to its closing quote. False when nothing was escaped or the text
// ends inside a literal (cut or unbalanced: not repaired). Exposed for tests.
bool escape_raw_controls(const std::string& text, std::string& out);

}  // namespace server
