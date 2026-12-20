#include "server/chat_format.h"

#include <format>
#include <stdexcept>

#include "server/json_struct.h"
#include "server/toolcall_inkling2.h"
#include "server/toolcall_kolibri.h"

namespace server {
namespace {

using json = nlohmann::json;

bool ends_with(const std::string& s, const std::string& tail) {
  return s.size() >= tail.size() && s.compare(s.size() - tail.size(), tail.size(), tail) == 0;
}

// Kolibri's template: its seven efforts (none disables thinking; minimal = low; xhigh, max = high), or null.
bool kolibri_effort(const std::string& e) {
  for (const char* k : {"none", "minimal", "low", "medium", "high", "xhigh", "max"})
    if (e == k) return true;
  return false;
}
struct KolibriKwargs {
  [[=json_struct::null_is_absent, =json_struct::Says("must be one of none, minimal, low, medium, high, xhigh, max"),
    =json_struct::Holds<std::string>(kolibri_effort)]]
  std::optional<std::string> reasoning_effort;
  std::optional<bool> preserve_thinking;
};

// Inkling's template: its seven effort names, or a number in [0, 0.99] (it raises outside), or null.
bool inkling_effort(const json& e) {
  if (e.is_null()) return true;
  if (e.is_number()) return e.get<double>() >= 0.0 && e.get<double>() <= 0.99;
  return e.is_string() && kolibri_effort(e.get<std::string>());
}
// Inkling's prompt end with thinking off: the reply starts inside a text block.
const std::string kInklingAnswer = "<|message_model|><|content_text|>";
const char* const kInklingEfforts = "must be one of none, minimal, low, medium, high, xhigh, max, or a number from 0 to 0.99";

}  // namespace

ChatFormat ChatFormat::for_model_type(const std::string& model_type) {
  if (model_type == "kolibri1") return kolibri();
  if (model_type == "inkling2_loop") return inkling();
  for (const char* t : {"qwen4_moe", "qwen4_moe_text", "qwen4", "qwen4_text"})
    if (model_type == t) return qwen4();
  return ChatFormat{};
}

const char* ChatFormat::name() const {
  switch (kind) {
    case Kind::Kolibri: return "kolibri1";
    case Kind::Inkling: return "inkling2";
    case Kind::Qwen4: return "qwen4";
    case Kind::Mistral5: return "mistral5";
    default: return "qwen";
  }
}

nlohmann::ordered_json template_messages(const ChatFormat& format, const nlohmann::ordered_json& messages) {
  if (!format.string_content() || !messages.is_array()) return messages;
  nlohmann::ordered_json out = messages;
  for (nlohmann::ordered_json& m : out) {
    if (!m.is_object() || !m.contains("content") || !m.at("content").is_array()) continue;
    std::string text;
    bool first = true;
    for (const nlohmann::ordered_json& part : m.at("content")) {
      if (!part.is_object() || !part.contains("text") || !part.at("text").is_string()) continue;
      if (!first) text += "\n";
      text += part.at("text").get<std::string>();
      first = false;
    }
    m["content"] = text;
  }
  return out;
}

void check_template_kwargs(const ChatFormat& format, const json& kwargs) {
  const auto fail = [](const std::string& what) {
    throw std::invalid_argument("chat_template_kwargs." + what);
  };
  if (format.kind == ChatFormat::Kind::Kolibri && kwargs.is_object()) {
    KolibriKwargs k;
    json_struct::read(kwargs, k, fail);
  }
  if (format.kind == ChatFormat::Kind::Inkling && kwargs.is_object() && kwargs.contains("reasoning_effort") &&
      !inkling_effort(kwargs.at("reasoning_effort")))
    fail(std::string("reasoning_effort ") + kInklingEfforts);
}

json request_template_kwargs(const ChatFormat& format, const json& kwargs, const json& reasoning_effort, bool thinking) {
  if (format.kind == ChatFormat::Kind::Inkling) {
    if (!inkling_effort(reasoning_effort))
      throw std::invalid_argument(std::string("reasoning_effort ") + kInklingEfforts + " (Inkling 2)");
    json out = kwargs.is_object() ? kwargs : json::object();
    const bool off = !thinking || (out.contains("enable_thinking") && out.at("enable_thinking") == false);
    if (!out.contains("reasoning_effort") || out.at("reasoning_effort").is_null()) {
      if (!reasoning_effort.is_null()) out["reasoning_effort"] = reasoning_effort;
      else if (off) out["reasoning_effort"] = "none";
    }
    return out;
  }
  if (format.kind == ChatFormat::Kind::Kolibri && !reasoning_effort.is_null()) {
    // Kolibri's template reads `reasoning_effort` itself (vLLM hands the top-level field to the template as this kwarg);
    // an explicit chat_template_kwargs.reasoning_effort wins.
    bool ok = false;
    for (const char* e : {"none", "minimal", "low", "medium", "high", "xhigh", "max"}) ok = ok || reasoning_effort == e;
    if (!ok)
      throw std::invalid_argument("reasoning_effort must be one of none, minimal, low, medium, high, xhigh, max (Kolibri-1)");
    json out = kwargs.is_object() ? kwargs : json::object();
    if (!out.contains("reasoning_effort")) out["reasoning_effort"] = reasoning_effort;
    return out;
  }
  if (format.kind == ChatFormat::Kind::Mistral5) {
    json out = kwargs.is_object() ? kwargs : json::object();
    if (!out.contains("reasoning_effort") || out.at("reasoning_effort").is_null()) {
      if (!reasoning_effort.is_null() && reasoning_effort.is_string()) out["reasoning_effort"] = reasoning_effort;
      else if (!thinking) out["reasoning_effort"] = "none";
    }
    return out;
  }
  return kwargs;
}

std::string inkling_prompt_end(const ChatFormat& format, const json& kwargs, bool thinking) {
  if (format.kind != ChatFormat::Kind::Inkling) return "";
  const json effort = kwargs.is_object() && kwargs.contains("reasoning_effort") ? kwargs.at("reasoning_effort") : json();
  const bool off = !thinking || effort == "none" || (effort.is_number() && effort.get<double>() == 0.0);
  return off ? kInklingAnswer : "";
}

ToolOpener::ToolOpener(const ChatFormat& format, const std::string& prompt, const std::string& name) {
  const std::string quoted = json(name).dump();
  switch (format.kind) {
    case ChatFormat::Kind::Inkling:
      inkling_ = true;
      think_open_ = "<|message_model|><|content_thinking|>";
      think_close_ = "<|end_message|>";
      call_ = "<|message_model|>";
      if (name.empty())
        banned_ = {"<|content_text|>", "<|content_thinking|>", "<|content_tool_error|>", "<|content_invoke_tool_text|>"};
      else
        call_ += name + "<|content_invoke_tool_json|>{\"name\":" + quoted + ",\"args\":";
      // thinking off: the prompt opened a text block, closed empty before the call
      state_ = ends_with(prompt, kInklingAnswer) ? State::Due : State::Open;
      if (state_ == State::Due) prefix_ = think_close_;
      return;
    case ChatFormat::Kind::Mistral5:
      think_open_ = "[THINK]";
      think_close_ = "[/THINK]";
      call_ = "[TOOL_CALLS]";
      state_ = State::Open;
      return;
    case ChatFormat::Kind::Kolibri:
      think_open_ = "<think>";
      after_close_ = "\n\n";
      call_ = "<tool_call>\n";
      if (!name.empty()) call_ += "{\"name\": " + quoted + ", \"arguments\":";
      state_ = ends_with(prompt, "</think>\n\n") ? State::Due : State::Open;
      break;
    case ChatFormat::Kind::Qwen4:
    case ChatFormat::Kind::Qwen: {
      // Qwen4's encoder writes the answer right after </think>, Qwen's template after "</think>\n\n"
      const bool qwen4 = format.kind == ChatFormat::Kind::Qwen4;
      after_close_ = qwen4 ? "" : "\n\n";
      call_ = "<tool_call>\n";
      if (!name.empty()) call_ += "<function=" + name + ">\n";
      state_ = ends_with(prompt, qwen4 ? "<think>" : "<think>\n") ? State::Think : State::Due;
      break;
    }
  }
  think_close_ = "</think>";
}

void ToolOpener::push(std::string_view piece) {
  if (state_ == State::Open) {
    buf_.append(piece);
    const size_t lead = buf_.find_first_not_of(" \t\r\n");
    const std::string_view text = lead == std::string::npos ? std::string_view() : std::string_view(buf_).substr(lead);
    if (text.size() < think_open_.size() && think_open_.starts_with(text)) return;
    if (!text.starts_with(think_open_)) {
      // the model answers without reasoning: a block it opened (Inkling) is closed first
      state_ = State::Due;
      if (inkling_ && text.starts_with("<|message_model|>")) prefix_ = think_close_;
      return;
    }
    buf_.erase(0, lead + think_open_.size());
    state_ = State::Think;
    piece = {};
  }
  if (state_ != State::Think) return;
  buf_.append(piece);
  const size_t at = buf_.find(think_close_);
  if (at == std::string::npos) {
    if (buf_.size() > think_close_.size()) buf_.erase(0, buf_.size() - think_close_.size());
    return;
  }
  // what the template writes after the close and the model has not written yet
  const std::string_view after = std::string_view(buf_).substr(at + think_close_.size());
  if (after_close_.starts_with(after)) prefix_ = after_close_.substr(after.size());
  state_ = State::Due;
}

std::string ToolOpener::take() {
  state_ = State::Done;
  buf_.clear();
  return prefix_ + call_;
}

std::vector<std::string> tool_call_markers(const ChatFormat& format) {
  if (format.kind == ChatFormat::Kind::Inkling) return {"<|content_invoke_tool_json|>"};
  return {"<tool_call>"};
}

std::unique_ptr<OutputParser> make_output_parser(const ChatFormat& format, const std::string& prompt,
                                                 const json& /*kwargs*/, const json& tools) {
  std::unique_ptr<OutputParser> parser;
  // Kolibri: the model opens its reasoning itself; the parser reads it from the output.
  if (format.kind == ChatFormat::Kind::Kolibri) parser = std::make_unique<KolibriOutputStream>(tools);
  else if (format.kind == ChatFormat::Kind::Mistral5)
    parser = std::make_unique<KolibriOutputStream>(tools, "[THINK]", "[/THINK]", "", "");
  // Inkling: the model opens its blocks, unless thinking off opened the text block in the prompt.
  else if (format.kind == ChatFormat::Kind::Inkling)
    parser = std::make_unique<Inkling2OutputStream>(tools, ends_with(prompt, kInklingAnswer));
  // Qwen4: the prompt ends in "<think>" unless effort off closed it ("<think></think>").
  else if (format.kind == ChatFormat::Kind::Qwen4)
    parser = std::make_unique<OutputStream>(ends_with(prompt, "<think>"), tools);
  // Qwen: with thinking on, the prompt ends in "<think>\n" and the output opens with reasoning.
  else parser = std::make_unique<OutputStream>(ends_with(prompt, "<think>\n"), tools);
  // A request without tools gets the call markup as content (a client's compaction call sends none and reads text).
  parser->set_parse_calls(tools.is_array() && !tools.empty());
  return parser;
}

float default_presence_penalty(const ChatFormat& format, bool thinking) {
  switch (format.kind) {
    case ChatFormat::Kind::Qwen:
    case ChatFormat::Kind::Qwen4:
      return thinking ? 0.0f : 1.5f;
    case ChatFormat::Kind::Kolibri:
    case ChatFormat::Kind::Inkling:
    case ChatFormat::Kind::Mistral5:
      break;
  }
  return 0.5f;
}

std::string loop_default_line(const ChatFormat& format, bool override_presence, float override_value) {
  const std::string tail = " for sampled requests that name no presence_penalty; ids inside a tool call exempt";
  if (override_presence)
    return override_value == 0.0f ? "loop default: off (--override-generation-config presence_penalty 0)"
                                  : std::format("loop default: presence penalty {:.2f} (--override-generation-config){}",
                                                override_value, tail);
  const float off = default_presence_penalty(format, false), on = default_presence_penalty(format, true);
  const bool card = format.kind == ChatFormat::Kind::Qwen || format.kind == ChatFormat::Kind::Qwen4;
  const std::string value = off == on ? std::format("presence penalty {:.2f}", off)
                                      : std::format("presence penalty {:.2f} with thinking off, {:.2f} with it on", off, on);
  return "loop default: " + value + (card ? " (built in: the model card's)" : " (built in: the model card names none)") +
         tail;
}

}  // namespace server
