#pragma once

// How the server reads a model's chat requests and outputs - the per-model choice
// behind one Server. b70-serve picks it from config.json's model_type; the request path asks
// it, never the model name.
//
//   Qwen        Qwen3.8 (and anything not listed): the template reads
//               enable_thinking only; the output opens with reasoning when the prompt ends
//               in "<think>\n"; tool calls are Qwen XML (server/toolcall.h).
//   Kolibri     Kolibri-1 (model_type kolibri1): ChatML; the template also reads the
//               request's chat_template_kwargs (reasoning_effort none | minimal | low | medium |
//               high | xhigh | max, enable_thinking, preserve_thinking); the MODEL opens its
//               reasoning with <think> (the prompt never ends in it), so the output parser keys
//               reasoning on the output; tool calls are hermes JSON in <tool_call>
//               (server/toolcall_kolibri.h). The template concatenates content as a string, so a
//               message's list of text parts is joined with "\n" first (vLLM's "string" content
//               format). EOS [127906, 127901] and the sampling defaults (generation_config.json:
//               T 1.0, top-p 0.97, top-k 128 - Options::sampling_defaults) are b70-serve's.
//   Inkling     Inkling 2 Mini (model_type inkling2_loop): the template reads the request's
//               chat_template_kwargs - reasoning_effort (none | minimal | low | medium | high | xhigh | max, or
//               a number in [0, 0.99]; the template's default 0.9), which it writes into a system message;
//               enable_thinking false (top-level or a kwarg) is effort none unless the request names one. The
//               template has no generation prompt and no hard "thinking off": at effort 0 the model still opens a
//               thinking block first (and reopens one after an empty, closed one), so with thinking off
//               (enable_thinking false, or effort none / 0) the server ends the prompt in an open text block
//               (inkling_prompt_end) and the reply is the answer; a call block may follow it. Otherwise the model
//               opens its own blocks, so the parser keys reasoning on the output (server/toolcall_inkling2.h). Content
//               parts are the template's own. EOS 200006 (<|content_model_end_sampling|>) and the sampling
//               defaults (generation_config.json) are b70-serve's.
//   Qwen4       Qwen4-35B-A3B / Qwen4-27B (model_type qwen4_moe, qwen4 and their _text forms): the release's own encoder
//               (server/chat_qwen4.h), not the Jinja template - the prompt in pieces, message data encoded as plain
//               text; reasoning effort xhigh | high | low | off and preserve_thinking; the prompt ends in "<think>"
//               (no newline) and the output opens with reasoning, or in "<think></think>" with effort off; tool calls
//               are Qwen XML (server/toolcall.h).

//   Muse        Muse Glimmer 1.5 (model_type muse_glimmer): native C++ renderer (server/chat_muse.h), not the Jinja
//               template; harmony-like format ending "<|start|>assistant" with reasoning_effort (low | medium | high |
//               xhigh, default xhigh). The model writes " to=self<|message|>...<|eom|>" reasoning, " to=user" /
//               " to=commentary" content, and " to=NAME<|message|><atem:function_calls>..." tool calls
//               (server/toolcall_muse.h). The markers are read as ids: the parser, the loop guard and the tool
//               opener get a marker id as a code and never find one in text. The template has no "thinking off".
//               With enable_thinking false and no tool to call, the prompt ends with " to=user<|message|>" so the
//               reply starts in content. With tools the prompt keeps the template's ending - a message to the user
//               ends the turn, so a call must come before it - and a row inside a header may not complete the
//               recipient "self" (HeaderRules, server/deps.h), with a reasoning budget of 0 behind it. EOS
//               [200001, 200008] and sampling defaults (generation_config.json) are b70-serve's.

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/deps.h"
#include "server/toolcall.h"

namespace server {

struct ChatFormat {
  enum class Kind { Qwen, Kolibri, Inkling, Qwen4, Mistral5, Muse };
  Kind kind = Kind::Qwen;

  // config.json's model_type -> the format; anything unlisted reads as Qwen.
  static ChatFormat for_model_type(const std::string& model_type);
  static ChatFormat kolibri() { return ChatFormat{Kind::Kolibri}; }
  static ChatFormat inkling() { return ChatFormat{Kind::Inkling}; }
  static ChatFormat qwen4() { return ChatFormat{Kind::Qwen4}; }
  static ChatFormat mistral5() { return ChatFormat{Kind::Mistral5}; }
  static ChatFormat muse() { return ChatFormat{Kind::Muse}; }
  const char* name() const;
  // The request's chat_template_kwargs reach the template beside enable_thinking.
  bool template_kwargs() const { return kind == Kind::Kolibri || kind == Kind::Inkling || kind == Kind::Mistral5; }
  // The template reads every message's content as a string (Kolibri-1, Mistral 5).
  bool string_content() const { return kind == Kind::Kolibri || kind == Kind::Mistral5; }
};

// The messages as this format's template reads them: with string_content(), a content that is a
// list of text parts becomes their texts joined with "\n" (vLLM's "string" content format); otherwise the messages
// unchanged.
nlohmann::ordered_json template_messages(const ChatFormat& format, const nlohmann::ordered_json& messages);

// The request's chat_template_kwargs that this format reads, checked before anything runs
// (a bad value is the client's error, a 400): Kolibri's reasoning_effort (a string of its seven, or null) and preserve_thinking (a bool);
// Inkling's reasoning_effort (one of its seven names, a number in [0, 0.99], or null).
// Throws std::invalid_argument naming the field.
void check_template_kwargs(const ChatFormat& format, const nlohmann::json& kwargs);

// The kwargs this format's template gets for a request - its chat_template_kwargs, and the OpenAI top-level
// `reasoning_effort` (null: absent) mapped where a format has one. Kolibri-1: the template's own `reasoning_effort` variable (one of its seven efforts, else
// std::invalid_argument), unless the kwargs name it. Inkling: the same (one of its seven names or a number in [0, 0.99]),
// and `enable_thinking` false (`thinking`, the request's) is effort none where neither names an effort. Every other
// format: the kwargs unchanged (reasoning_effort ignored).
nlohmann::json request_template_kwargs(const ChatFormat& format, const nlohmann::json& kwargs,
                                       const nlohmann::json& reasoning_effort, bool thinking = true);

// What the server appends to Inkling's rendered prompt: with thinking off - `thinking` (the template's enable_thinking)
// false, or `kwargs` (request_template_kwargs') reasoning_effort none or 0 - an open text block
// "<|message_model|><|content_text|>", the start the template writes for an assistant message without reasoning;
// otherwise nothing. Every other format: nothing.
std::string inkling_prompt_end(const ChatFormat& format, const nlohmann::json& kwargs, bool thinking);

// The built-in loop default: the presence penalty of a sampled request when neither --override-generation-config nor
// the request names presence_penalty (server::with_loop_default), by the model
// card's recommended settings where it gives them: the Qwen formats (Qwen3.8, Qwen3.8-Flash-Next, Qwen4) 1.5 with
// thinking off and 0 with it on, as their cards list for the two modes. Kolibri-1's and Inkling 2 Mini's cards name
// none (Kolibri-1's suggests a penalty against repetition, Inkling's notes reasoning loops): 0.5, a third of the Qwen
// value, in both modes. `thinking`: the output opens in the model's reasoning (GuardTags::starts_thinking).
float default_presence_penalty(const ChatFormat& format, bool thinking);
// b70-serve's startup line for it: the resolved presence default and its source - the override's value when
// `override_presence` (--override-generation-config names presence_penalty), else the model's built-in one.
std::string loop_default_line(const ChatFormat& format, bool override_presence, float override_value);

// tool_choice required, or a named tool, without a grammar: the text the server writes where the answer starts, so the
// model goes on inside a call - the format's call opener and, for a named tool, the call up to its arguments, spelled
// as the format's output parser reads a call:
//   Qwen, Qwen4   <tool_call>\n                      named: <tool_call>\n<function=NAME>\n
//   Kolibri       <tool_call>\n                      named: <tool_call>\n{"name": "NAME", "arguments":
//   Inkling       <|message_model|>, its markers of a text, thinking or error block masked from there on (banned());
//                                                    named: <|message_model|>NAME<|content_invoke_tool_json|>{"name":"NAME","args":
//   Muse          nothing: until a message to a tool has ended no row may end the turn, address the user or
//                 close a header without a recipient (HeaderRules); with one tool to call it is that tool named
//                                                    named: <|start|>assistant to=NAME<|message|><atem:function_calls>\n
//                                                           <atem:invoke name="NAME">\n
//                 (without "<|start|>assistant" where the prompt, or a close the server wrote, left the header open)
// The answer starts after the reasoning's close (</think>, Inkling's <|end_message|> of its thinking block, Muse's
// <|eom|> of its to=self message) and what
// the template writes after it (Qwen "\n\n"), or at the first id when there is no reasoning: the prompt closed it
// (thinking off; Inkling's open text block is closed first), or a model that opens its own reasoning wrote something
// else first. A named call stops where the arguments begin, so the model writes their first token as it would
// (" {", "<parameter="). One object per request, fed each generated id's text. Pure host code: no engine, no tokenizer.
class ToolOpener {
 public:
  // `name`: the named tool, empty for required. `thinking` false: the model writes no reasoning before the answer
  // (Muse, whose prompt ends the same way with thinking on and off).
  ToolOpener(const ChatFormat& format, const std::string& prompt, const std::string& name, bool thinking = true);
  // the text of the next generated id
  void push(std::string_view piece);
  // the answer starts here (before the first id when the prompt leaves no reasoning)
  bool due() const { return state_ == State::Due; }
  // the text to write now, once; due() is false after
  std::string take();
  // the markers the model may not write from the answer start on (each one id: Sampling::banned)
  const std::vector<std::string>& banned() const { return banned_; }

 private:
  enum class State { Open, Think, Due, Done };   // Open: the model may still open its reasoning
  State state_ = State::Done;
  std::string think_open_, think_close_, after_close_, call_, buf_, prefix_;
  bool inkling_ = false, muse_ = false;
  std::vector<std::string> banned_;
};

// Muse Glimmer 1.5, read from its tokenizer once. muse_call_messages: the ids of its message markers and the
// headers that open no call (SeenIds::CallMessages). muse_header_rules: the rules' fixed part (HeaderRules) - the
// role's ids, <|message|> and `ends`, the ids that end a turn. muse_request_rules: one request's part - the headers
// its `tools` and the fixed recipients write, as the tree over ids, no reasoning message from the first id
// (`no_self`), a call before the turn may end (`call_first`); it reads the tokenizer.
SeenIds::CallMessages muse_call_messages(TokIface& tok);
HeaderRules muse_header_rules(TokIface& tok, const std::vector<uint32_t>& ends);
void muse_request_rules(TokIface& tok, HeaderRules& rules, const nlohmann::ordered_json& tools, bool no_self,
                        bool call_first);

// tool_choice none: the format's call markers, masked on the logits for the whole request (Qwen, Qwen4, Kolibri
// <tool_call>; Inkling <|content_invoke_tool_json|>). Muse has none: its calls are messages to a tool, read as content
// under tool_choice none.
std::vector<std::string> tool_call_markers(const ChatFormat& format);

// Where the system prompt and tools that open a chat's prompt end, in the prompt's ids: the ids below it are the same
// in every chat with the same system prompt and tools (and, where the template writes it before them, the same
// reasoning effort). Read from the message markers, each an added token, so no text is encoded again:
//   Qwen, Qwen4   the first <|im_start|> that opens another role than system (the tools are in the system turn)
//   Inkling       the last <|message_system|> before another role's message: the template writes the thinking effort
//                 there, after the tools and the system prompt, so chats at different efforts share what is before it
//   Kolibri       none: its prompt pass stores a snapshot at every block end already
//   Muse          none: its prompt pass stores snapshots on its own grid
// A marker spelled out inside a system prompt can only end it early, at ids those chats share as well.
class SystemEnd {
 public:
  // Whether a rendered prompt opens with a message marker of the format: only such a prompt has an end to read.
  static bool opens(const ChatFormat& format, std::string_view prompt);
  SystemEnd(const ChatFormat& format, TokIface& tok);
  // 0: the prompt opens with no system prompt or tools, or the tokenizer has no such markers
  uint32_t operator()(const std::vector<uint32_t>& ids) const;

 private:
  bool inkling_ = false;
  std::vector<uint32_t> open_;   // <|im_start|>; Inkling: the openers of every other role. Empty: no markers
  uint32_t system_ = 0;          // "system", the id after <|im_start|>; Inkling: <|message_system|>
};

// The parser of one chat request's output. `prompt` is the rendered prompt (its ending says
// whether the output opens with reasoning), `kwargs` the request's chat_template_kwargs,
// `tools` its tools (they type the call arguments). Tools absent, null or an empty array: no call is parsed, the call
// markup is content (OutputParser::set_parse_calls), as vLLM reads a request without tools.
std::unique_ptr<OutputParser> make_output_parser(const ChatFormat& format, const std::string& prompt,
                                                 const nlohmann::json& kwargs,
                                                 const nlohmann::json& tools);

}  // namespace server
