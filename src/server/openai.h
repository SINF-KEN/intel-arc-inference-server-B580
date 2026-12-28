#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "server/deps.h"
#include "server/structured_output.h"
#include "server/toolcall.h"

namespace server {

class KeyUse;

struct Request {
  bool chat = false;
  // In the request body's key order: the chat template prints it (tools via tojson, call arguments via | items), and
  // transformers / vLLM render a client's dicts in their order - a sorted copy is another prompt (the
  // server's ids then differ from the reference set's), and a sorted echo of the model's own call is not the ids it generated.
  nlohmann::ordered_json messages;
  nlohmann::ordered_json tools;
  // tool_choice, both APIs': auto leaves the call to the model; none masks the format's call markers on the logits;
  // required opens a call where the answer starts, a named tool its call up to the arguments (server/chat_format.h
  // ToolOpener). The arguments follow no schema.
  enum class ToolChoice { Auto, None, Required, Named } tool_choice = ToolChoice::Auto;
  std::string tool_choice_name;
  bool enable_thinking = true;
  // chat_template_kwargs as sent (an object; enable_thinking included). Which of
  // them reach the template, and which the output parser reads, is the model's
  // (server/chat_format.h).
  nlohmann::json template_kwargs = nlohmann::json::object();
  std::string prompt;
  std::optional<uint32_t> max_tokens;
  uint32_t min_tokens = 0;
  bool ignore_eos = false;
  bool stream = false;
  bool include_usage = false;
  std::vector<std::string> stop;
  bool return_token_ids = false;
  Sampling sampling;
  // The body names presence_penalty / frequency_penalty (null is absent; 0 counts as named): the request's own, not
  // the server's (with_loop_default).
  bool names_presence = false, names_frequency = false;
  std::string model;
  // the OpenAI top-level `reasoning_effort` as sent (null when absent). Which models read it, and how, is
  // the chat format's (Kolibri-1 hands it to its template);
  // every other model ignores it.
  nlohmann::json reasoning_effort;
  // The most ids of reasoning before the server ends it (chat; 0: none at all), by llama.cpp's reasoning_budget_tokens
  // / thinking_budget_tokens or vLLM's thinking_token_budget; -1 or absent: the server's --reasoning-budget.
  std::optional<int64_t> reasoning_budget;
  // The request's W3C traceparent header, not a body field: read only when the server exports traces.
  std::string traceparent;
  // The server's system_fingerprint, not a body field: every response body and stream frame carries it (empty: none).
  std::string system_fingerprint;
  // The request's hold on its API key (server/api_key.h), not a body field: its name goes on the request log, the
  // metrics and the trace, and the key counts it as running while a copy lives. Null: the server checks no key.
  std::shared_ptr<KeyUse> key;
  // POST /v1/messages (server/anthropic.h): the reply is the Messages API's, its thinking block signed over the ids of
  // the reasoning (Delta::reasoning_ids). thinking_omitted: thinking.display "omitted" (the blocks without their text).
  bool messages_api = false, thinking_omitted = false;
  // Messages API: an assistant message's reasoning restored from its exact ids, by its index in `messages`. Qwen4's
  // encoder writes them as they are; the formats that render the prompt as one text use the message's
  // reasoning_content.
  std::map<size_t, std::vector<uint32_t>> reasoning_ids;
  // response_format (the Messages API's output_config.format) and the tools declared strict: the grammar the answer
  // and those tools' arguments follow (server/structured_output.h). any() false: none.
  StructuredOutput structured;
};

struct BadRequest : std::runtime_error {
  using std::runtime_error::runtime_error;
};

// Sets r.tool_choice, refusing (BadRequest) a forced call without tools and a name the tools do not hold. `r.tools`: the
// OpenAI form ({"type": "function", "function": {"name": ...}} each).
void set_tool_choice(Request& r, Request::ToolChoice choice, const std::string& name = "");

Request parse_request(const std::string& body, bool chat);
// with the model's sampling defaults - what a request that names no temperature / top_p /
// top_k samples with (b70-serve sets them for every model from its generation_config.json). The two-argument form
// is this one with Sampling{}. `developer_role`: the model's chat template has a developer role of its own (Muse
// Glimmer 1.5), so a `developer` message keeps its role; otherwise it becomes a `system` message, the role every
// other template reads instructions from. That template also has a place for a content's reasoning parts, which
// reach it as {"type": "reasoning", "text": ...}; for the others a reasoning part without a `text` is left out.
Request parse_request(const std::string& body, bool chat, const Sampling& defaults, bool developer_role = false);
// generation_config.json's sampling fields as defaults: do_sample true -> sampled (greedy when it is
// false or absent, or temperature is 0), temperature / top_p / top_k / repetition_penalty where present, and for a field
// the file does not name Hugging Face's GenerationConfig default (temperature 1.0, top_k 50, top_p 1.0, penalty 1.0;
// before it, Sampling{}'s top_k 20 / top_p 0.95, which no served model's file left to the default).
// Throws std::invalid_argument naming a field of the wrong type or range.
Sampling generation_sampling(const nlohmann::json& generation_config);
// vLLM's --override-generation-config: the JSON object's fields over a model's generation_config.json defaults
// (temperature, top_p, top_k, min_p, repetition_penalty, presence_penalty, frequency_penalty), each checked as a
// request's field is; any other key is refused. A temperature samples (0: greedy); a request's own fields still win.
Sampling override_generation(Sampling defaults, const nlohmann::json& overrides);
// The request's sampling with the server-side penalties, each field layered on its own: the model's
// generation_config.json, then the built-in loop default `loop_presence` (default_presence_penalty's, a sampled request
// only), then --override-generation-config (`override_presence`: it names presence_penalty, whose value is in the
// defaults and replaces the loop default; 0 turns it off), then the request's own fields. A presence or frequency
// penalty the request does not name is the server's and exempts tool-call blocks (Sampling::presence_exempt /
// frequency_exempt); one it names is its own, applied everywhere. repetition_penalty and frequency_penalty never
// cancel the loop default. A greedy request gets no loop default: its ids stay the device argmax's.
Sampling with_loop_default(const Request& r, float loop_presence, bool override_presence);
// generation_config.json's `eos_token_id` - an integer or a non-empty list of integers (HF allows both); anything
// else throws std::invalid_argument naming the key. b70-serve's eos_ids calls it.
std::vector<uint32_t> generation_eos_ids(const nlohmann::json& generation_config);

std::string error_body(const std::string& message, const std::string& type);

struct Usage {
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;
  uint32_t cached_tokens = 0;  // chat: usage.prompt_tokens_details.cached_tokens
  // chat: usage.completion_tokens_details.reasoning_tokens - the generated ids up to the last one whose text was
  // reasoning (0 when none was); the answer is the ids after them.
  uint32_t reasoning_tokens = 0;
};

std::string completion_body(const Request& r, const std::string& id, uint64_t created,
                            const std::string& text, const std::string& finish_reason, Usage u,
                            const std::vector<uint32_t>* prompt_ids,
                            const std::vector<uint32_t>* out_ids,
                            const ParsedOutput* parsed = nullptr);  // chat: reasoning, calls
std::string stream_frame_role(const Request& r, const std::string& id, uint64_t created);
std::string stream_frame_text(const Request& r, const std::string& id, uint64_t created,
                              const std::string& text);
std::string stream_frame_reasoning(const Request& r, const std::string& id, uint64_t created,
                                   const std::string& text);
std::string stream_frame_tool_call(const Request& r, const std::string& id, uint64_t created,
                                   const ToolCall& call, uint32_t index);
std::string stream_frame_finish(const Request& r, const std::string& id, uint64_t created,
                                const std::string& finish_reason);
std::string stream_frame_usage(const Request& r, const std::string& id, uint64_t created,
                               Usage u);
inline const char* kDone = "data: [DONE]\n\n";
std::string models_body(const std::string& served_name, uint64_t created, uint32_t max_model_len);
std::string model_body(const std::string& served_name, uint64_t created, uint32_t max_model_len);

}  // namespace server
