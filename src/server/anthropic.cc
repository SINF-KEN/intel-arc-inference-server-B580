#include "server/anthropic.h"

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <utility>

#include "server/json_exact.h"

namespace server {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

[[noreturn]] void invalid(const std::string& message) { throw BadRequest(message); }

std::string type_of(const ojson& block) {
  return block.is_object() && block.contains("type") && block.at("type").is_string() ? block.at("type").get<std::string>()
                                                                                      : std::string();
}

std::string string_field(const ojson& block, const char* key, const std::string& where) {
  if (!block.contains(key) || !block.at(key).is_string()) invalid(where + " needs a string " + key);
  return block.at(key).get<std::string>();
}

// The content parts of one message, as the OpenAI form holds them: adjacent text joined with a blank line, an image as
// {"type": "image_url", "image_url": {"url": ...}}. One text part alone is a string.
struct Parts {
  ojson list = ojson::array();
  void text(const std::string& t) {
    if (!list.empty() && list.back().at("type") == "text") {
      list.back()["text"] = list.back().at("text").get<std::string>() + "\n\n" + t;
    } else {
      list.push_back(ojson{{"type", "text"}, {"text", t}});
    }
  }
  void image(const ojson& block) {
    const ojson* source = block.contains("source") && block.at("source").is_object() ? &block.at("source") : nullptr;
    if (!source) invalid("an image block needs a source object");
    const std::string kind = type_of(*source);
    std::string url;
    if (kind == "base64") {
      url = "data:" + string_field(*source, "media_type", "a base64 image source") + ";base64," +
            string_field(*source, "data", "a base64 image source");
    } else if (kind == "url") {
      url = string_field(*source, "url", "a url image source");
    } else {
      invalid("an image source of type '" + kind + "' is not supported: send the image as base64");
    }
    list.push_back(ojson{{"type", "image_url"}, {"image_url", {{"url", url}}}});
  }
  ojson content() const {
    if (list.empty()) return "";
    if (list.size() == 1 && list.at(0).at("type") == "text") return list.at(0).at("text");
    return list;
  }
};

void add_block(Parts& parts, const ojson& block, const std::string& where) {
  const std::string type = type_of(block);
  if (type == "text") {
    // an empty text block holds nothing to render (and must not leave its blank line between its neighbours)
    if (const std::string text = string_field(block, "text", "a text block"); !text.empty()) parts.text(text);
  } else if (type == "image") {
    parts.image(block);
  } else {
    invalid(where + ": a content block of type '" + type +
            "' is not supported (text, image, tool_use, tool_result, thinking)");
  }
}

// A string, or text and image blocks: a system prompt, a tool result, a message's content.
ojson content_of(const ojson& content, const std::string& where) {
  if (content.is_null()) return "";
  if (content.is_string()) return content;
  if (!content.is_array()) invalid(where + " must be a string or an array of content blocks");
  Parts parts;
  for (const ojson& block : content) add_block(parts, block, where);
  return parts.content();
}

std::string event(const std::string& type, const ojson& data) {
  return "event: " + type + "\ndata: " + data.dump(-1, ' ', false, json::error_handler_t::replace) + "\n\n";
}

ojson tool_use_block(const ToolCall& call) {
  return ojson{{"type", "tool_use"},
               {"id", tool_use_id(call.id)},
               {"name", call.name},
               {"input", call.arguments.is_null() ? ojson::object() : call.arguments}};
}

const char* error_type(int status) {
  switch (status) {
    case 400: return "invalid_request_error";
    case 401: return "authentication_error";
    case 403: return "permission_error";
    case 404: return "not_found_error";
    case 413: return "request_too_large";
    case 429: return "rate_limit_error";
    case 529: return "overloaded_error";
    default: return "api_error";
  }
}

}  // namespace

Request parse_messages(const std::string& body, const Sampling& defaults, const ThinkingRestore& restore,
                       bool turn_order) {
  if (json_nests_past(body)) invalid(body_too_deep());
  // (a tool_use block's input keeps an integer of any length digit by digit: server/json_exact.h)
  ojson request = parse_exact(body);
  if (request.is_discarded()) invalid("invalid JSON body");
  if (!request.is_object()) invalid("request body must be an object");

  Request out;
  out.chat = true;
  out.messages_api = true;
  out.sampling = defaults;
  out.sampling.has_seed = false;
  out.sampling.seed = 0;
  if (request.contains("model")) {
    if (!request.at("model").is_string()) invalid("model must be a string");
    out.model = request.at("model").get<std::string>();
  }

  out.messages = ojson::array();
  if (request.contains("system") && !request.at("system").is_null()) {
    const ojson system = content_of(request.at("system"), "system");
    if (!system.is_string()) invalid("system must be a string or text blocks");
    if (!system.get<std::string>().empty()) out.messages.push_back(ojson{{"role", "system"}, {"content", system}});
  }

  if (!request.contains("messages") || !request.at("messages").is_array()) invalid("messages must be an array");
  const ojson& messages = request.at("messages");
  if (messages.empty()) invalid("messages must not be empty");
  for (size_t m = 0; m < messages.size(); ++m) {
    const ojson& message = messages[m];
    const std::string where = "messages[" + std::to_string(m) + "]";
    if (!message.is_object() || !message.contains("role") || !message.at("role").is_string())
      invalid(where + " needs a string role");
    const std::string role = message.at("role").get<std::string>();
    if (role != "user" && role != "assistant") invalid(where + ".role must be user or assistant, not '" + role + "'");
    if (!message.contains("content")) invalid(where + " needs content");
    const ojson& content = message.at("content");
    if (content.is_string()) {
      out.messages.push_back(ojson{{"role", role}, {"content", content}});
      continue;
    }
    if (!content.is_array()) invalid(where + ".content must be a string or an array of content blocks");

    // The turn's blocks as messages. A user turn and, without `turn_order`, an assistant turn are one message: the
    // thinking, the text and images, the calls. With `turn_order` an assistant turn is a run of them wherever the
    // blocks go back in that order (a thinking block after anything, text after a call), so the template writes every
    // block where the model wrote it.
    struct Segment {
      Parts parts;
      ojson calls = ojson::array();
      std::vector<ThinkingKept> kept;
      bool empty() const { return parts.list.empty() && calls.empty() && kept.empty(); }
    };
    std::vector<Segment> segments(1);
    bool results = false;
    for (const ojson& block : content) {
      const std::string type = type_of(block);
      Segment& seg = segments.back();
      if (type == "tool_result" && role == "user") {
        // a tool message, before the turn's other blocks (the API puts the results first)
        ojson result = content_of(block.contains("content") ? block.at("content") : ojson(), where + " tool_result");
        // the templates have no error flag: the model reads it in the result's text
        if (block.contains("is_error") && block.at("is_error") == true) {
          if (result.is_string()) result = "Error: " + result.get<std::string>();
          else if (result.at(0).at("type") == "text") result[0]["text"] = "Error: " + result[0].at("text").get<std::string>();
          else result.insert(result.begin(), ojson{{"type", "text"}, {"text", "Error:"}});
        }
        results = true;
        out.messages.push_back(ojson{{"role", "tool"},
                                     {"tool_call_id", string_field(block, "tool_use_id", "a tool_result block")},
                                     {"content", std::move(result)}});
      } else if (type == "tool_use" && role == "assistant") {
        ojson input = block.contains("input") ? block.at("input") : ojson::object();
        if (input.is_null()) input = ojson::object();
        if (!input.is_object()) invalid(where + ": a tool_use block's input must be an object");
        seg.calls.push_back(ojson{{"id", string_field(block, "id", "a tool_use block")},
                                  {"type", "function"},
                                  {"function", {{"name", string_field(block, "name", "a tool_use block")},
                                                {"arguments", std::move(input)}}}});
      } else if ((type == "thinking" || type == "redacted_thinking") && role == "assistant") {
        ThinkingIn in;
        in.redacted = type == "redacted_thinking";
        if (!in.redacted) {
          in.text = block.contains("thinking") && block.at("thinking").is_string() ? block.at("thinking").get<std::string>() : "";
          in.signature = block.contains("signature") && block.at("signature").is_string()
                             ? block.at("signature").get<std::string>() : "";
        }
        ThinkingKept k = restore ? restore(in) : ThinkingKept{};
        if (!k.keep) continue;
        if (turn_order && !seg.empty()) segments.emplace_back();
        segments.back().kept.push_back(std::move(k));
      } else if (type == "thinking" || type == "redacted_thinking") {
        // only an assistant turn has reasoning: elsewhere it is nothing the model wrote
      } else {
        Parts added;
        add_block(added, block, where);
        if (added.list.empty()) continue;
        if (turn_order && role == "assistant" && !seg.calls.empty()) segments.emplace_back();
        Parts& parts = segments.back().parts;
        if (added.list[0].at("type") == "text") parts.text(added.list[0].at("text").get<std::string>());
        else parts.list.push_back(std::move(added.list[0]));
      }
    }
    if (role == "user") {
      // a turn of tool results alone is its tool messages
      const Parts& parts = segments[0].parts;
      if (!parts.list.empty() || !results) out.messages.push_back(ojson{{"role", "user"}, {"content", parts.content()}});
      continue;
    }
    for (size_t i = 0; i < segments.size(); ++i) {
      Segment& seg = segments[i];
      ojson assistant{{"role", "assistant"}, {"content", seg.parts.content()}};
      if (!seg.kept.empty()) {
        std::string text;
        for (const ThinkingKept& k : seg.kept) text += (text.empty() ? "" : "\n\n") + k.text;
        assistant["reasoning_content"] = text;
        // the exact ids stand for the reasoning only where they are the whole of it
        if (seg.kept.size() == 1 && !seg.kept[0].ids.empty()) out.reasoning_ids[out.messages.size()] = seg.kept[0].ids;
      }
      if (!seg.calls.empty()) assistant["tool_calls"] = std::move(seg.calls);
      // text the turn goes on after is no answer: the template's message to the user would end the turn there
      else if (i + 1 < segments.size() && !seg.parts.list.empty()) assistant["recipient"] = "commentary";
      out.messages.push_back(std::move(assistant));
    }
  }
  if (out.messages.back().at("role") == "assistant")
    invalid("the last message is an assistant turn: this server does not continue a prefilled answer; end with a "
            "user turn");

  if (request.contains("tools") && request.at("tools").is_array()) {
    out.tools = ojson::array();
    for (const ojson& tool : request.at("tools")) {
      if (!tool.is_object()) invalid("tools entries must be objects");
      // the API's own server tools (web search, code execution ...) carry a type and no input_schema: nothing here runs
      // them, so they are left out
      if (!tool.contains("input_schema")) continue;
      ojson fn{{"name", string_field(tool, "name", "a tool")}};
      if (tool.contains("description") && tool.at("description").is_string()) fn["description"] = tool.at("description");
      fn["parameters"] = without_big_integers(tool.at("input_schema"));
      // a strict tool's arguments follow its input_schema (server/structured_output.h); the prompt's tools stay as
      // they were
      if (tool.contains("strict") && tool.at("strict") == true) {
        ojson view = fn;
        view["strict"] = true;
        try {
          read_strict_tools(ojson::array({ojson{{"type", "function"}, {"function", std::move(view)}}}), out.structured);
        } catch (const SchemaError& e) {
          invalid(e.what());
        }
      }
      out.tools.push_back(ojson{{"type", "function"}, {"function", std::move(fn)}});
    }
    if (out.tools.empty()) out.tools = nullptr;
  }
  // structured output: output_config.format, or the earlier beta's output_format
  try {
    if (const auto oc = request.find("output_config"); oc != request.end() && oc->is_object() && oc->contains("format"))
      read_output_format(without_big_integers(oc->at("format")), out.structured);
    else if (const auto of = request.find("output_format"); of != request.end())
      read_output_format(without_big_integers(*of), out.structured);
  } catch (const SchemaError& e) {
    invalid(e.what());
  }
  // {"type": "auto" | "any" | "tool" (with "name") | "none"}; disable_parallel_tool_use is not read
  if (const auto c = request.find("tool_choice"); c != request.end() && !c->is_null()) {
    using C = Request::ToolChoice;
    const std::string type = type_of(*c);
    if (type == "none") set_tool_choice(out, C::None);
    else if (type == "any") set_tool_choice(out, C::Required);
    else if (type == "tool") set_tool_choice(out, C::Named, string_field(*c, "name", "tool_choice"));
    else if (type != "auto") invalid("tool_choice.type must be auto, any, tool or none");
  }

  if (const auto t = request.find("thinking"); t != request.end() && t->is_object()) {
    if (type_of(*t) == "disabled") {
      out.enable_thinking = false;
      out.template_kwargs["enable_thinking"] = false;   // the formats that read it from the kwargs (Qwen4, Kolibri-1)
    }
    if (const auto b = t->find("budget_tokens"); b != t->end() && !b->is_null()) {
      if (!b->is_number_integer() || b->get<int64_t>() < 0) invalid("thinking.budget_tokens must be an integer, 0 or more");
      if (type_of(*t) != "disabled") out.reasoning_budget = b->get<int64_t>();
    }
    if (const auto d = t->find("display"); d != t->end() && *d == "omitted") out.thinking_omitted = true;
  }

  if (const auto v = request.find("max_tokens"); v != request.end() && !v->is_null()) {
    if (!v->is_number_integer() || v->get<int64_t>() <= 0 || v->get<int64_t>() > UINT32_MAX)
      invalid("max_tokens must be a positive integer");
    out.max_tokens = static_cast<uint32_t>(v->get<int64_t>());
  }
  if (const auto v = request.find("stream"); v != request.end() && !v->is_null()) {
    if (!v->is_boolean()) invalid("stream must be a boolean");
    out.stream = v->get<bool>();
  }
  if (const auto v = request.find("stop_sequences"); v != request.end() && !v->is_null()) {
    if (!v->is_array()) invalid("stop_sequences must be an array of strings");
    for (const ojson& s : *v) {
      if (!s.is_string()) invalid("stop_sequences must be an array of strings");
      if (!s.get<std::string>().empty()) out.stop.push_back(s.get<std::string>());
    }
  }
  if (const auto v = request.find("temperature"); v != request.end() && !v->is_null()) {
    if (!v->is_number() || !std::isfinite(v->get<double>()) || v->get<double>() < 0) invalid("temperature must be non-negative");
    out.sampling.temperature = static_cast<float>(v->get<double>());
    out.sampling.greedy = out.sampling.temperature == 0.0f;
  }
  if (const auto v = request.find("top_p"); v != request.end() && !v->is_null()) {
    if (!v->is_number() || !(v->get<double>() > 0.0 && v->get<double>() <= 1.0)) invalid("top_p must be in (0, 1]");
    out.sampling.top_p = static_cast<float>(v->get<double>());
  }
  if (const auto v = request.find("top_k"); v != request.end() && !v->is_null()) {
    if (!v->is_number_integer() || v->get<int64_t>() < 0 || v->get<int64_t>() > UINT32_MAX)
      invalid("top_k must be a non-negative integer");
    out.sampling.top_k = static_cast<uint32_t>(v->get<int64_t>());
  }
  return out;
}

int messages_status(int status) { return status == 503 ? 529 : status; }

std::string messages_error_body(int status, const std::string& message) {
  const ojson body{{"type", "error"}, {"error", {{"type", error_type(messages_status(status))}, {"message", message}}}};
  return body.dump(-1, ' ', false, json::error_handler_t::replace);
}

StopReason stop_reason(const std::string& finish_reason, const std::string& stop_sequence) {
  // --request-timeout's cut is a server limit like max_tokens: the output stops short and the client may continue it.
  // (pause_turn would read closer, but clients send a paused turn back unchanged at once, which defeats the limit.)
  if (finish_reason == "length" || finish_reason == "timeout") return {"max_tokens", std::nullopt};
  if (finish_reason == "tool_calls") return {"tool_use", std::nullopt};
  if (finish_reason == "stop" && !stop_sequence.empty()) return {"stop_sequence", stop_sequence};
  return {"end_turn", std::nullopt};
}

nlohmann::ordered_json messages_usage(const Usage& u) {
  const uint32_t cached = std::min(u.cached_tokens, u.prompt_tokens);
  return ojson{{"input_tokens", u.prompt_tokens - cached},
               {"cache_creation_input_tokens", 0},
               {"cache_read_input_tokens", cached},
               {"output_tokens", u.completion_tokens}};
}

std::string tool_use_id(const std::string& call_id) {
  return "toolu_" + (call_id.starts_with("call_") ? call_id.substr(5) : call_id);
}

std::string message_body(const std::string& id, const std::string& model, const std::vector<ReplyBlock>& blocks,
                         bool omit_thinking, const StopReason& stop, const Usage& u) {
  ojson content = ojson::array();
  for (const ReplyBlock& b : blocks) {
    if (b.kind == Delta::Call) {
      content.push_back(tool_use_block(b.call));
    } else if (b.text.empty()) {
      continue;
    } else if (b.kind == Delta::Reasoning) {
      content.push_back(ojson{{"type", "thinking"},
                              {"thinking", omit_thinking ? std::string() : b.text},
                              {"signature", b.signature}});
    } else {
      content.push_back(ojson{{"type", "text"}, {"text", b.text}});
    }
  }
  const ojson body{{"id", id},
                   {"type", "message"},
                   {"role", "assistant"},
                   {"model", model},
                   {"content", std::move(content)},
                   {"stop_reason", stop.reason},
                   {"stop_sequence", stop.sequence ? ojson(*stop.sequence) : ojson(nullptr)},
                   {"usage", messages_usage(u)}};
  return dump_exact(body);
}

MessagesStream::MessagesStream(std::string id, std::string model, bool omit_thinking, Sign sign)
    : id_(std::move(id)), model_(std::move(model)), omit_thinking_(omit_thinking), sign_(std::move(sign)) {}

std::string MessagesStream::start() {
  // the prompt's counts are not known before the prompt pass: message_delta carries the whole usage
  return event("message_start", ojson{{"type", "message_start"},
                                      {"message", {{"id", id_},
                                                   {"type", "message"},
                                                   {"role", "assistant"},
                                                   {"model", model_},
                                                   {"content", ojson::array()},
                                                   {"stop_reason", nullptr},
                                                   {"stop_sequence", nullptr},
                                                   {"usage", messages_usage(Usage{})}}}});
}

std::string MessagesStream::open(Block kind, ojson block) {
  block_ = kind;
  ++index_;
  return event("content_block_start",
               ojson{{"type", "content_block_start"}, {"index", index_}, {"content_block", std::move(block)}});
}

std::string MessagesStream::close(const std::vector<uint32_t>* ids) {
  std::string out;
  if (block_ == Block::None) return out;
  if (block_ == Block::Thinking) {
    const std::string signature = sign_ ? sign_(ids ? *ids : reasoning_ids_, thinking_) : std::string();
    out += event("content_block_delta", ojson{{"type", "content_block_delta"},
                                              {"index", index_},
                                              {"delta", {{"type", "signature_delta"}, {"signature", signature}}}});
    thinking_.clear();
    reasoning_ids_.clear();   // the next thinking block has its own
  }
  out += event("content_block_stop", ojson{{"type", "content_block_stop"}, {"index", index_}});
  block_ = Block::None;
  return out;
}

std::string MessagesStream::delta(const Delta& d) {
  if (!d.reasoning_ids.empty()) reasoning_ids_ = d.reasoning_ids;
  std::string out;
  if (d.kind == Delta::Reasoning) {
    if (d.text.empty()) return out;
    if (block_ != Block::Thinking) {
      out += close(nullptr);
      out += open(Block::Thinking, ojson{{"type", "thinking"}, {"thinking", ""}, {"signature", ""}});
    }
    thinking_ += d.text;
    if (!omit_thinking_)
      out += event("content_block_delta", ojson{{"type", "content_block_delta"},
                                                {"index", index_},
                                                {"delta", {{"type", "thinking_delta"}, {"thinking", d.text}}}});
    return out;
  }
  if (d.kind == Delta::Content) {
    if (d.text.empty()) return out;
    if (block_ != Block::Text) {
      out += close(nullptr);
      out += open(Block::Text, ojson{{"type", "text"}, {"text", ""}});
    }
    return out + event("content_block_delta", ojson{{"type", "content_block_delta"},
                                                    {"index", index_},
                                                    {"delta", {{"type", "text_delta"}, {"text", d.text}}}});
  }
  out += close(nullptr);
  ojson block = tool_use_block(d.call);
  const std::string input = dump_exact(block.at("input"));
  block["input"] = ojson::object();
  out += open(Block::Tool, std::move(block));
  out += event("content_block_delta", ojson{{"type", "content_block_delta"},
                                            {"index", index_},
                                            {"delta", {{"type", "input_json_delta"}, {"partial_json", input}}}});
  return out + close(nullptr);
}

std::string MessagesStream::end(const StopReason& stop, const Usage& u, const std::vector<uint32_t>& open_ids) {
  std::string out = close(reasoning_ids_.empty() ? &open_ids : nullptr);
  out += event("message_delta", ojson{{"type", "message_delta"},
                                      {"delta", {{"stop_reason", stop.reason},
                                                 {"stop_sequence", stop.sequence ? ojson(*stop.sequence) : ojson(nullptr)}}},
                                      {"usage", messages_usage(u)}});
  return out + event("message_stop", ojson{{"type", "message_stop"}});
}

std::string MessagesStream::ping() { return event("ping", ojson{{"type", "ping"}}); }

std::string MessagesStream::error(int status, const std::string& message) {
  return "event: error\ndata: " + messages_error_body(status, message) + "\n\n";
}

}  // namespace server
