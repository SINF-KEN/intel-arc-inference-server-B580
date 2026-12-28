#include "server/openai.h"

#include <algorithm>
#include <atomic>
#include <cfloat>
#include <cmath>
#include <cstdio>
#include <format>
#include <iterator>
#include <limits>
#include <utility>

#include "server/json_exact.h"
#include "server/json_struct.h"

namespace server {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;   // messages and tools: the body's key order

[[noreturn]] void invalid(const std::string& message) {
  throw BadRequest(message);
}

bool is_uint(const json& value) {
  if (value.is_number_unsigned()) return value.get<uint64_t>() <= UINT32_MAX;
  return value.is_number_integer() && value.get<int64_t>() >= 0 &&
         static_cast<uint64_t>(value.get<int64_t>()) <= UINT32_MAX;
}

// The request's fields as OpenAI clients send them, read by server/json_struct.h - Head, then (chat) the messages
// and ChatFields, then Tail, each in member order: the first fault is the one refused.
bool is_one(const uint32_t& n) { return n == 1; }
bool positive(const uint32_t& n) { return n > 0; }
bool at_most_4(const std::vector<std::string>& stop) { return stop.size() <= 4; }
bool non_negative(const double& t) { return std::isfinite(t) && t >= 0.0; }
bool in_unit(const double& p) { return std::isfinite(p) && p > 0.0 && p <= 1.0; }
// vLLM's rule for repetition_penalty: finite and > 0, no upper bound (a float).
bool penalty(const double& r) { return std::isfinite(r) && r > 0.0 && r <= FLT_MAX; }
// OpenAI's range for presence_penalty and frequency_penalty (vLLM enforces the same).
bool additive_penalty(const double& r) { return std::isfinite(r) && r >= -2.0 && r <= 2.0; }
bool in_closed_unit(const double& r) { return std::isfinite(r) && r >= 0.0 && r <= 1.0; }

using json_struct::Holds;
using json_struct::Says;

struct Head {
  std::optional<std::string> model;
  [[=Says("must be 1"), =Holds<uint32_t>(is_one)]] std::optional<uint32_t> n;
};
struct ChatTemplateKwargs {
  std::optional<bool> enable_thinking;
};
struct ChatFields {
  std::optional<ChatTemplateKwargs> chat_template_kwargs;
  json reasoning_effort;
};
struct StreamOptions {
  std::optional<bool> include_usage;
};
struct Tail {
  [[=Says("must be a positive integer"), =Holds<uint32_t>(positive)]] std::optional<uint32_t> max_tokens;
  std::optional<uint32_t> min_tokens;
  std::optional<bool> ignore_eos, stream, return_token_ids;
  std::optional<StreamOptions> stream_options;
  [[=Holds<std::vector<std::string>>(at_most_4, "must contain at most 4 strings")]]
  std::optional<std::vector<std::string>> stop;
  [[=Holds<double>(non_negative, "must be non-negative")]] std::optional<double> temperature;
  std::optional<uint32_t> top_k;
  [[=Holds<double>(in_unit, "must be in (0, 1]")]] std::optional<double> top_p;
  // vLLM's extension field: Hugging Face's multiplicative penalty over the prompt and the output; 1.0 is none.
  // Null is the same as absent. The check applies to every model's request (an engine that does not apply the penalty
  // still refuses a malformed value).
  [[=json_struct::null_is_absent, =Says("must be a finite number > 0"), =Holds<double>(penalty)]]
  std::optional<double> repetition_penalty;
  // OpenAI's additive penalties over the ids generated so far in the request (the prompt is not counted), and vLLM's
  // min_p; 0 is none for all three. Null is the same as absent.
  [[=json_struct::null_is_absent, =Says("must be a number in [-2, 2]"), =Holds<double>(additive_penalty)]]
  std::optional<double> presence_penalty;
  [[=json_struct::null_is_absent, =Says("must be a number in [-2, 2]"), =Holds<double>(additive_penalty)]]
  std::optional<double> frequency_penalty;
  [[=json_struct::null_is_absent, =Says("must be a number in [0, 1]"), =Holds<double>(in_closed_unit)]]
  std::optional<double> min_p;
  std::optional<uint64_t> seed;
};

// The response bodies and stream chunks (written with their keys sorted, json_struct::write).
struct Function {
  std::string name, arguments;
};
struct ToolCallOut {
  std::string id, type = "function";
  Function function{};
  std::optional<uint32_t> index{};   // stream chunks
};
struct Message {
  std::string role = "assistant";
  [[=json_struct::nullable]] std::optional<std::string> content{};   // null beside tool calls
  std::optional<std::string> reasoning_content{};
  std::optional<std::vector<ToolCallOut>> tool_calls{};
};
struct ChunkDelta {
  std::optional<std::string> role{}, content{}, reasoning_content{};
  std::optional<std::vector<ToolCallOut>> tool_calls{};
};
struct Choice {
  uint32_t index = 0;
  [[=json_struct::nullable]] std::optional<std::string> finish_reason{};   // null until the last chunk
  std::optional<Message> message{};          // chat completion
  std::optional<ChunkDelta> delta{};         // chat chunk
  std::optional<std::string> text{};         // completions
  std::optional<std::nullptr_t> logprobs{};  // completions: null
  std::optional<std::vector<uint32_t>> token_ids{};
};
struct CachedTokens {
  uint32_t cached_tokens;
};
struct ReasoningTokens {
  uint32_t reasoning_tokens;
};
struct UsageOut {
  uint32_t prompt_tokens, completion_tokens, total_tokens;
  std::optional<CachedTokens> prompt_tokens_details{};        // chat
  std::optional<ReasoningTokens> completion_tokens_details{};   // chat
};
struct Body {
  std::string id, object;
  uint64_t created;
  std::string model;
  std::optional<std::string> system_fingerprint{};
  std::vector<Choice> choices{};
  std::optional<UsageOut> usage{};
  std::optional<std::vector<uint32_t>> prompt_token_ids{};
};

Body base(const Request& r, const std::string& id, uint64_t created, const char* object) {
  Body body{.id = id, .object = object, .created = created, .model = r.model};
  if (!r.system_fingerprint.empty()) body.system_fingerprint = r.system_fingerprint;
  return body;
}

UsageOut usage_out(const Request& r, Usage u) {
  UsageOut usage{u.prompt_tokens, u.completion_tokens, u.prompt_tokens + u.completion_tokens};
  if (r.chat) {
    usage.prompt_tokens_details = CachedTokens{u.cached_tokens};
    usage.completion_tokens_details = ReasoningTokens{u.reasoning_tokens};
  }
  return usage;
}

// The chunk's one choice: chat's delta, or the completion's text.
Choice chunk_choice(const Request& r, ChunkDelta delta, const std::string& text) {
  Choice c;
  if (r.chat) {
    c.delta = std::move(delta);
  } else {
    c.text = text;
    c.logprobs = nullptr;
  }
  return c;
}

ToolCallOut tool_call_out(const ToolCall& call) {
  // (A string argument cut inside a character by the model's output must not throw out of the response body: replace.)
  // An integer of more than 64 bits goes out with the digits the model wrote (server/json_exact.h).
  return {.id = call.id, .function = {call.name, dump_exact(call.arguments)}};
}

// The image a content part names: OpenAI's image_url ({"url": ...} or the URL alone), the Responses API's
// input_image (its image_url), transformers' image (its image / url / base64 field). Null: not an image part.
const ojson* image_ref(const ojson& part) {
  const std::string type =
      part.contains("type") && part.at("type").is_string() ? part.at("type").get<std::string>() : "";
  if (type == "image_url" || type == "input_image") {
    const ojson* info = part.contains("image_url") ? &part.at("image_url") : nullptr;
    if (info && info->is_object()) info = info->contains("url") ? &info->at("url") : nullptr;
    if (!info) invalid("content part of type '" + type + "' holds no image_url");
    return info;
  }
  if (type == "image") {
    for (const char* key : {"image", "url", "base64"})
      if (part.contains(key)) return &part.at(key);
    invalid("content part of type 'image' holds no image (its image, url or base64 field)");
  }
  return nullptr;
}

// A content part of a reasoning type without a `text` of its own, and the reasoning it holds (empty: none to read).
bool reasoning_part(const ojson& part, std::string& reasoning) {
  if (!part.is_object() || (part.contains("text") && part.at("text").is_string())) return false;
  const std::string type = part.value("type", ojson()).is_string() ? part.at("type").get<std::string>() : "";
  if (type != "thinking" && type != "redacted_thinking" && type != "reasoning" && type != "reasoning_text" &&
      type != "summary_text")
    return false;
  if (part.contains("thinking") && part.at("thinking").is_string()) reasoning = part.at("thinking").get<std::string>();
  if (part.contains("summary") && part.at("summary").is_array())
    for (const ojson& item : part.at("summary"))
      if (item.is_object() && item.contains("text") && item.at("text").is_string())
        reasoning += (reasoning.empty() ? "" : "\n\n") + item.at("text").get<std::string>();
  return true;
}

// Messages as OpenAI clients send them: content may be null, or left out of an assistant turn, which reads as null (a
// turn holding only tool calls), or a list of text and image parts; tool-call arguments arrive as a
// JSON string and the chat template iterates them as an object (parsed in its own key order, as vLLM's json.loads, an
// integer of any length kept digit by digit as Python keeps it: server/json_exact.h).
ojson normalize_message(const ojson& message, bool developer_role) {
  ojson out = message;
  // OpenAI's `developer` role is the newer name for `system`: a template that knows `system` only gets that; one
  // with a developer role of its own (`developer_role`) gets the message as it was sent.
  if (!developer_role && out.at("role") == "developer") out["role"] = "system";
  static const ojson kNull;
  const ojson& content = message.contains("content") ? message.at("content") : kNull;
  if (content.is_null()) out["content"] = nullptr;
  if (content.is_array()) {
    std::vector<size_t> left_out;
    for (size_t i = 0; i < content.size(); ++i) {
      const ojson& part = content[i];
      // A reasoning part that holds its text under another key ({"type": "thinking", "thinking": ...}, {"type":
      // "reasoning", "summary": [{"text": ...}]}, a redacted one with none): for a template with a place for it
      // (`developer_role`'s) the part {"type": "reasoning", "text": ...}; for any other it is left out, as no template
      // writes reasoning from the content.
      if (std::string reasoning; reasoning_part(part, reasoning)) {
        if (developer_role && !reasoning.empty()) out["content"][i] = ojson{{"type", "reasoning"}, {"text", reasoning}};
        else left_out.push_back(i);
        continue;
      }
      // an image part in any of its forms becomes {"type": "image_url", "image_url": {"url": ...}} - the server takes
      // it where the model's vision tower is loaded and refuses it otherwise. A video / audio / file part is refused
      // by name - no served model loads its encoder. A text-bearing part of another type (input_text) stays text.
      if (const ojson* url = part.is_object() ? image_ref(part) : nullptr) {
        if (!url->is_string()) invalid("an image part's URL must be a string");
        out["content"][i] = ojson{{"type", "image_url"}, {"image_url", {{"url", *url}}}};
        continue;
      }
      static const char* const kMedia[] = {"video", "video_url", "input_video", "audio", "input_audio", "file",
                                           "input_file"};
      const bool media = part.is_object() && part.contains("type") && part.at("type").is_string() &&
                         std::any_of(std::begin(kMedia), std::end(kMedia),
                                     [&](const char* m) { return part.at("type") == m; });
      if (media) {
        invalid("content part of type '" + part.at("type").get<std::string>() +
                "' is refused: this server takes text and images - no video or audio encoder is loaded");
      }
      // an assistant's refusal part (OpenAI's {"type": "refusal", "refusal": ...}) is the text it holds
      if (part.is_object() && part.value("type", ojson()) == "refusal" && part.contains("refusal") &&
          part.at("refusal").is_string()) {
        out["content"][i] = ojson{{"type", "text"}, {"text", part.at("refusal")}};
        continue;
      }
      if (!part.is_object() || !part.contains("text") || !part.at("text").is_string()) {
        invalid("content parts must be text or image parts");
      }
    }
    for (size_t n = left_out.size(); n-- > 0;) out["content"].erase(left_out[n]);
    static std::atomic<bool> said{false};
    if (!left_out.empty() && !said.exchange(true)) {
      std::fprintf(stderr, "a reasoning part of a message's content is left out of the prompt (reasoning is read from "
                           "reasoning_content); said once\n");
      std::fflush(stderr);
    }
  } else if (!content.is_string() && !content.is_null()) {
    invalid("content must be a string");
  }
  if (message.contains("tool_calls") && message.at("tool_calls").is_array()) {
    for (ojson& call : out.at("tool_calls")) {
      if (!call.is_object() || !call.contains("function") || !call.at("function").is_object()) continue;
      ojson& fn = call.at("function");
      if (fn.contains("arguments") && fn.at("arguments").is_string()) {
        const std::string text = fn.at("arguments").get<std::string>();
        if (json_nests_past(text)) invalid("tool call arguments nest more than " + std::to_string(kMaxJsonDepth) + " levels deep");
        ojson parsed = text.empty() ? ojson::object() : parse_exact(text);
        if (parsed.is_discarded() || !parsed.is_object()) {
          // name the call - a template that iterates the arguments (it may raise
          // on a string) must never see one, and the client must see which call it sent wrong.
          const std::string name = fn.contains("name") && fn.at("name").is_string() ? fn.at("name").get<std::string>() : "";
          const std::string id = call.contains("id") && call.at("id").is_string() ? call.at("id").get<std::string>() : "";
          invalid("tool call arguments must be a JSON object (or a JSON string holding one): the call '" + name +
                  "' (id '" + id + "')");
        }
        fn["arguments"] = std::move(parsed);
      }
    }
  }
  return out;
}

std::string frame(const Body& body) {
  return "data: " + json_struct::write(body).dump() + "\n\n";
}

}  // namespace

Request parse_request(const std::string& body, bool chat) { return parse_request(body, chat, Sampling{}); }

Sampling generation_sampling(const json& g) {
  // a field the file does not name takes Hugging Face's GenerationConfig default (temperature 1.0, top_k 50,
  // top_p 1.0, repetition_penalty 1.0), not Sampling{}'s request defaults (top_k 20, top_p 0.95). Kolibri-1's file
  // names all of temperature, top_p and top_k, so their resolved sampling is as before.
  Sampling s;
  s.temperature = 1.0f;
  s.top_k = 50;
  s.top_p = 1.0f;
  s.repetition_penalty = 1.0f;
  if (!g.is_object()) throw std::invalid_argument("generation_config.json is not an object");
  const auto number = [&](const char* key, double lo, double hi) {
    const json& v = g.at(key);
    if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() < lo || v.get<double>() > hi)
      throw std::invalid_argument(std::string("generation_config.json ") + key + " is not a number in [" +
                                  std::to_string(lo) + ", " + std::to_string(hi) + "]");
    return v.get<double>();
  };
  if (g.contains("temperature")) s.temperature = static_cast<float>(number("temperature", 0.0, 1e6));
  if (g.contains("top_p")) {
    s.top_p = static_cast<float>(number("top_p", 0.0, 1.0));
    if (s.top_p <= 0.0f) throw std::invalid_argument("generation_config.json top_p must be in (0, 1]");
  }
  if (g.contains("top_k")) {
    const json& v = g.at("top_k");
    if (!is_uint(v)) throw std::invalid_argument("generation_config.json top_k is not a non-negative integer");
    s.top_k = v.get<uint32_t>();
  }
  if (g.contains("repetition_penalty")) {
    // HF accepts any strictly positive float (no upper bound), as does vLLM's request field; so does this.
    const json& v = g.at("repetition_penalty");
    if (!v.is_number() || !std::isfinite(v.get<double>()) || v.get<double>() <= 0.0 || v.get<double>() > FLT_MAX)
      throw std::invalid_argument("generation_config.json repetition_penalty is not a finite number > 0");
    s.repetition_penalty = static_cast<float>(v.get<double>());
  }
  bool sample = false;
  if (g.contains("do_sample")) {
    if (!g.at("do_sample").is_boolean()) throw std::invalid_argument("generation_config.json do_sample is not a boolean");
    sample = g.at("do_sample").get<bool>();
  }
  s.greedy = !sample || s.temperature == 0.0f;
  return s;
}

Sampling override_generation(Sampling s, const json& o) {
  if (!o.is_object()) throw std::invalid_argument("--override-generation-config is not a JSON object");
  const auto number = [&](const std::string& key, double lo, double hi, bool open_lo) {
    const json& v = o.at(key);
    const bool ok = v.is_number() && std::isfinite(v.get<double>()) &&
                    (open_lo ? v.get<double>() > lo : v.get<double>() >= lo) && v.get<double>() <= hi;
    if (!ok)
      throw std::invalid_argument("--override-generation-config " + key + " is not a number in " + (open_lo ? "(" : "[") +
                                  std::format("{:g}, {:g}]", lo, hi));
    return static_cast<float>(v.get<double>());
  };
  for (const auto& [key, value] : o.items()) {
    if (key == "temperature") {
      s.temperature = number(key, 0.0, 1e6, false);
      s.greedy = s.temperature == 0.0f;
    } else if (key == "top_p") {
      s.top_p = number(key, 0.0, 1.0, true);
    } else if (key == "top_k") {
      if (!is_uint(value)) throw std::invalid_argument("--override-generation-config top_k is not a non-negative integer");
      s.top_k = value.get<uint32_t>();
    } else if (key == "min_p") {
      s.min_p = number(key, 0.0, 1.0, false);
    } else if (key == "repetition_penalty") {
      s.repetition_penalty = number(key, 0.0, FLT_MAX, true);
    } else if (key == "presence_penalty" || key == "frequency_penalty") {
      (key == "presence_penalty" ? s.presence_penalty : s.frequency_penalty) = number(key, -2.0, 2.0, false);
    } else {
      throw std::invalid_argument("--override-generation-config " + key + ": not a sampling field (temperature, top_p, "
                                  "top_k, min_p, repetition_penalty, presence_penalty, frequency_penalty)");
    }
  }
  return s;
}

Sampling with_loop_default(const Request& r, float loop_presence, bool override_presence) {
  Sampling s = r.sampling;
  if (!r.names_presence) {
    if (!override_presence && !s.greedy) s.presence_penalty = loop_presence;
    s.presence_exempt = s.presence_penalty != 0.0f;
  }
  if (!r.names_frequency) s.frequency_exempt = s.frequency_penalty != 0.0f;
  return s;
}

std::vector<uint32_t> generation_eos_ids(const json& g) {
  if (!g.is_object() || !g.contains("eos_token_id"))
    throw std::invalid_argument("generation_config.json has no eos_token_id");
  const auto add = [](const json& value, std::vector<uint32_t>& ids) {
    if (!value.is_number_unsigned() && !value.is_number_integer())
      throw std::invalid_argument("generation_config.json eos_token_id is not an integer");
    const int64_t id = value.get<int64_t>();
    if (id < 0 || static_cast<uint64_t>(id) > 0xFFFFFFFFull)
      throw std::invalid_argument("generation_config.json eos_token_id is out of range");
    ids.push_back(static_cast<uint32_t>(id));
  };
  std::vector<uint32_t> ids;
  const json& value = g.at("eos_token_id");
  if (value.is_array()) {
    for (const json& id : value) add(id, ids);
  } else {
    add(value, ids);
  }
  if (ids.empty()) throw std::invalid_argument("generation_config.json eos_token_id is empty");
  return ids;
}

void set_tool_choice(Request& r, Request::ToolChoice choice, const std::string& name) {
  using C = Request::ToolChoice;
  if ((choice == C::Required || choice == C::Named) && (!r.tools.is_array() || r.tools.empty()))
    invalid("tool_choice " + std::string(choice == C::Named ? "names a tool" : "requires a call") + " but tools is empty");
  if (choice == C::Named) {
    bool held = false;
    for (const ojson& t : r.tools)
      held = held || (t.is_object() && t.contains("function") && t.at("function").is_object() &&
                      t.at("function").value("name", "") == name);
    if (!held) invalid("tool_choice names \"" + name + "\", which is not in tools");
  }
  r.tool_choice = choice;
  r.tool_choice_name = name;
}

Request parse_request(const std::string& body, bool chat, const Sampling& defaults, bool developer_role) {
  // Parsed in the body's key order; messages and tools are taken out as they are (the template prints that order).
  if (json_nests_past(body)) invalid(body_too_deep());
  ojson request;
  try {
    request = ojson::parse(body);
  } catch (const json::parse_error&) {
    invalid("invalid JSON body");
  }
  if (!request.is_object()) invalid("request body must be an object");

  Request out;
  out.chat = chat;
  out.sampling = defaults;
  out.sampling.has_seed = false;
  out.sampling.seed = 0;
  Head head;
  json_struct::read(request, head, invalid);
  out.model = head.model.value_or("");

  if (chat) {
    if (!request.contains("messages")) invalid("missing messages");
    const ojson& messages = request.at("messages");
    if (!messages.is_array()) invalid("messages must be an array");
    if (messages.empty()) invalid("messages must not be empty");
    for (size_t m = 0; m < messages.size(); ++m) {
      const ojson& message = messages[m];
      if (!message.is_object()) invalid("messages entries must be objects");
      if (!message.contains("role") || !message.at("role").is_string()) {
        invalid("message role must be a string");
      }
      if (!message.contains("content") && message.at("role") != "assistant")
        invalid("messages[" + std::to_string(m) + "]: a message of role '" + message.at("role").get<std::string>() +
                "' needs content (the key is missing)");
    }
    out.messages = ojson::array();
    for (const ojson& message : messages) out.messages.push_back(normalize_message(message, developer_role));
    out.tools = request.contains("tools") ? std::move(request.at("tools")) : ojson(nullptr);
    // "auto", "none", "required" or {"type": "function", "function": {"name": ...}}; null and allowed_tools are auto
    if (const auto c = request.find("tool_choice"); c != request.end() && !c->is_null()) {
      using C = Request::ToolChoice;
      if (*c == "none") set_tool_choice(out, C::None);
      else if (*c == "required") set_tool_choice(out, C::Required);
      else if (c->is_object() && c->value("type", "") == "function") {
        const auto f = c->find("function");
        if (f == c->end() || !f->is_object() || !f->contains("name") || !f->at("name").is_string())
          invalid("tool_choice.function.name must be a string");
        set_tool_choice(out, C::Named, f->at("name").get<std::string>());
      } else if (*c != "auto" && !(c->is_object() && c->value("type", "") == "allowed_tools")) {
        invalid("tool_choice must be \"none\", \"auto\", \"required\" or a function");
      }
    }
    ChatFields fields;
    json_struct::read(request, fields, invalid);
    if (fields.chat_template_kwargs) {
      out.enable_thinking = fields.chat_template_kwargs->enable_thinking.value_or(out.enable_thinking);
      out.template_kwargs = request.at("chat_template_kwargs");
    }
    out.reasoning_effort = std::move(fields.reasoning_effort);
    // The `thinking` object other OpenAI-shaped APIs take ({"type": "enabled" | "disabled"}, Anthropic's
    // "budget_tokens" with it): an agent harness configured for one of them sends it to us as well. Its switch where
    // chat_template_kwargs.enable_thinking does not say, its budget where none of the budget fields below does.
    std::optional<int64_t> thinking_budget;
    if (const auto t = request.find("thinking"); t != request.end() && t->is_object()) {
      const auto type = t->find("type");
      const bool given = fields.chat_template_kwargs && fields.chat_template_kwargs->enable_thinking;
      if (type != t->end() && type->is_string() && !given) {
        if (*type == "disabled") out.enable_thinking = false;
        if (*type == "enabled") out.enable_thinking = true;
      }
      if (const auto b = t->find("budget_tokens"); b != t->end() && !b->is_null()) {
        if (!b->is_number_integer() || b->get<int64_t>() < 0) invalid("thinking.budget_tokens must be an integer, 0 or more");
        thinking_budget = b->get<int64_t>();
      }
    }
    // The first of the names clients use that the body carries (null is absent; -1 leaves it to the server's flag).
    for (const char* key : {"reasoning_budget_tokens", "thinking_budget_tokens", "thinking_token_budget"}) {
      if (!request.contains(key) || request.at(key).is_null()) continue;
      const auto& v = request.at(key);
      if (!v.is_number_integer() || v.get<int64_t>() < -1) invalid(std::string(key) + " must be an integer, -1 or more");
      if (v.get<int64_t>() >= 0) out.reasoning_budget = v.get<int64_t>();
      break;
    }
    if (!out.reasoning_budget && thinking_budget) out.reasoning_budget = thinking_budget;
  } else {
    if (!request.contains("prompt")) invalid("missing prompt");
    if (!request.at("prompt").is_string()) invalid("prompt must be a string");
    out.prompt = request.at("prompt").get<std::string>();
  }
  // structured output (server/structured_output.h): a strict schema the grammar cannot enforce is refused here
  try {
    if (const auto rf = request.find("response_format"); rf != request.end()) read_response_format(*rf, out.structured);
    if (chat) read_strict_tools(out.tools, out.structured);
  } catch (const SchemaError& e) {
    invalid(e.what());
  }

  Tail tail;
  json_struct::read(request, tail, invalid);
  out.max_tokens = tail.max_tokens;
  out.min_tokens = tail.min_tokens.value_or(out.min_tokens);
  out.ignore_eos = tail.ignore_eos.value_or(out.ignore_eos);
  out.stream = tail.stream.value_or(out.stream);
  out.return_token_ids = tail.return_token_ids.value_or(out.return_token_ids);
  if (tail.stream_options) out.include_usage = tail.stream_options->include_usage.value_or(out.include_usage);
  out.stop = tail.stop.value_or(out.stop);
  if (tail.temperature) {
    out.sampling.temperature = static_cast<float>(*tail.temperature);
    out.sampling.greedy = out.sampling.temperature == 0.0f;
  }
  out.sampling.top_k = tail.top_k.value_or(out.sampling.top_k);
  if (tail.top_p) out.sampling.top_p = static_cast<float>(*tail.top_p);
  if (tail.repetition_penalty) out.sampling.repetition_penalty = static_cast<float>(*tail.repetition_penalty);
  out.names_presence = tail.presence_penalty.has_value();
  out.names_frequency = tail.frequency_penalty.has_value();
  if (tail.presence_penalty) out.sampling.presence_penalty = static_cast<float>(*tail.presence_penalty);
  if (tail.frequency_penalty) out.sampling.frequency_penalty = static_cast<float>(*tail.frequency_penalty);
  if (tail.min_p) out.sampling.min_p = static_cast<float>(*tail.min_p);
  if (tail.seed) {
    out.sampling.seed = *tail.seed;
    out.sampling.has_seed = true;
  }
  return out;
}

std::string error_body(const std::string& message, const std::string& type) {
  struct Error {
    std::string message, type;
    std::nullptr_t param, code;
  };
  struct ErrorBody {
    Error error;
  };
  // a message that is not valid UTF-8 (a refusal quoting the request) has the bad bytes replaced: the error path
  // must not throw
  return json_struct::write(ErrorBody{{message, type, nullptr, nullptr}}).dump(-1, ' ', false,
                                                                               json::error_handler_t::replace);
}

std::string completion_body(const Request& r, const std::string& id, uint64_t created,
                            const std::string& text, const std::string& finish_reason, Usage u,
                            const std::vector<uint32_t>* prompt_ids,
                            const std::vector<uint32_t>* out_ids,
                            const ParsedOutput* parsed) {
  Body body = base(r, id, created, r.chat ? "chat.completion" : "text_completion");
  Choice choice{.finish_reason = finish_reason};
  if (r.chat && parsed != nullptr) {
    Message message{.content = parsed->content};
    if (parsed->content.empty() && !parsed->tool_calls.empty()) message.content.reset();
    if (!parsed->reasoning.empty()) message.reasoning_content = parsed->reasoning;
    if (!parsed->tool_calls.empty()) {
      message.tool_calls.emplace();
      for (const ToolCall& call : parsed->tool_calls) message.tool_calls->push_back(tool_call_out(call));
    }
    choice.message = std::move(message);
  } else if (r.chat) {
    choice.message = Message{.content = text};
  } else {
    choice.text = text;
    choice.logprobs = nullptr;
  }
  if (r.return_token_ids && out_ids != nullptr) choice.token_ids = *out_ids;
  body.choices.push_back(std::move(choice));
  body.usage = usage_out(r, u);
  if (r.return_token_ids && prompt_ids != nullptr) body.prompt_token_ids = *prompt_ids;
  return json_struct::write(body).dump();
}

std::string stream_frame_role(const Request& r, const std::string& id, uint64_t created) {
  if (!r.chat) return "";
  Body body = base(r, id, created, "chat.completion.chunk");
  body.choices.push_back(chunk_choice(r, ChunkDelta{.role = "assistant"}, ""));
  return frame(body);
}

std::string stream_frame_text(const Request& r, const std::string& id, uint64_t created,
                              const std::string& text) {
  Body body = base(r, id, created, r.chat ? "chat.completion.chunk" : "text_completion");
  body.choices.push_back(chunk_choice(r, ChunkDelta{.content = text}, text));
  return frame(body);
}

std::string stream_frame_reasoning(const Request& r, const std::string& id, uint64_t created,
                                   const std::string& text) {
  Body body = base(r, id, created, "chat.completion.chunk");
  body.choices.push_back(Choice{.delta = ChunkDelta{.reasoning_content = text}});
  return frame(body);
}

std::string stream_frame_tool_call(const Request& r, const std::string& id, uint64_t created,
                                   const ToolCall& call, uint32_t index) {
  Body body = base(r, id, created, "chat.completion.chunk");
  ToolCallOut entry = tool_call_out(call);
  entry.index = index;
  body.choices.push_back(Choice{.delta = ChunkDelta{.tool_calls = std::vector<ToolCallOut>{std::move(entry)}}});
  return frame(body);
}

std::string stream_frame_finish(const Request& r, const std::string& id, uint64_t created,
                                const std::string& finish_reason) {
  Body body = base(r, id, created, r.chat ? "chat.completion.chunk" : "text_completion");
  body.choices.push_back(chunk_choice(r, ChunkDelta{}, ""));
  body.choices[0].finish_reason = finish_reason;
  return frame(body);
}

std::string stream_frame_usage(const Request& r, const std::string& id, uint64_t created, Usage u) {
  Body body = base(r, id, created, r.chat ? "chat.completion.chunk" : "text_completion");
  body.usage = usage_out(r, u);
  return frame(body);
}

// One model's object, as GET /v1/models lists it and GET /v1/models/<id> returns it: max_model_len is the context the
// server runs with (vLLM's field; agent harnesses read it to size their history).
struct ModelEntry {
  std::string id, object;
  uint64_t created;
  std::string owned_by;
  uint32_t max_model_len;
};

std::string models_body(const std::string& served_name, uint64_t created, uint32_t max_model_len) {
  struct Models {
    std::string object;
    std::vector<ModelEntry> data;
  };
  return json_struct::write(Models{"list", {{served_name, "model", created, "b70", max_model_len}}}).dump();
}

std::string model_body(const std::string& served_name, uint64_t created, uint32_t max_model_len) {
  return json_struct::write(ModelEntry{served_name, "model", created, "b70", max_model_len}).dump();
}

}  // namespace server
