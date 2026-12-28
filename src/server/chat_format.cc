#include "server/chat_format.h"

#include <algorithm>
#include <map>
#include <optional>
#include <format>
#include <stdexcept>

#include "server/json_struct.h"
#include "server/toolcall_inkling2.h"
#include "server/toolcall_kolibri.h"
#include "server/toolcall_muse.h"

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

// Muse 1.5's prompt end with thinking off and no tool to call: the reply starts inside a user message. kMuseStart:
// the template's generation prompt, an open header.
const std::string kMuseAnswer = " to=user<|message|>";
const std::string kMuseStart = "<|start|>assistant";
const std::string kMuseClose = "<|eom|>";

}  // namespace

ChatFormat ChatFormat::for_model_type(const std::string& model_type) {
  if (model_type == "kolibri1") return kolibri();
  if (model_type == "inkling2_loop") return inkling();
  if (model_type == "muse_glimmer") return muse();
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
    case Kind::Muse: return "muse_glimmer";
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

ToolOpener::ToolOpener(const ChatFormat& format, const std::string& prompt, const std::string& name, bool thinking) {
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
    case ChatFormat::Kind::Muse:
      // the prompt left the header open after "<|start|>assistant": with thinking off the call's header goes on from
      // there; otherwise a header the model began for another message is closed as an empty one. The markers read
      // are the codes of their ids (server/toolcall_muse.h); the text written is the template's
      muse_ = true;
      think_open_ = "to=self" + std::string(muse_mark::kMessage);
      think_close_ = std::string(muse_mark::kEom);
      call_ = " to=" + name + "<|message|><atem:function_calls>\n<atem:invoke name=" + quoted + ">\n";
      if (ends_with(prompt, kMuseAnswer)) {   // an open answer message: closed empty before the call
        state_ = State::Due;
        prefix_ = kMuseClose + kMuseStart;
      } else {
        state_ = thinking ? State::Open : State::Due;
      }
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
      // Muse: the header the model began is closed as an empty message (one it closed itself needs no <|message|>)
      if (muse_)
        prefix_ = (text.find(muse_mark::kMessage) == std::string_view::npos ? "<|message|>" : "") + kMuseClose +
                  kMuseStart;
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
  // Muse: the call's header follows "<|start|>assistant", which a close the server wrote may hold already - or an
  // answer message it opened, closed empty first
  if (muse_)
    prefix_ = after.ends_with(muse_marked(kMuseStart)) ? "" : after.ends_with(muse_marked(kMuseStart + kMuseAnswer))
                                                                 ? kMuseClose + kMuseStart
                                                                 : kMuseStart;
  state_ = State::Due;
}

std::string ToolOpener::take() {
  state_ = State::Done;
  buf_.clear();
  return prefix_ + call_;
}

namespace {
uint32_t one_id(TokIface& tok, const char* marker) {
  const std::vector<uint32_t> ids = tok.encode(marker);
  return ids.empty() ? 0u : ids[0];
}
}  // namespace

SeenIds::CallMessages muse_call_messages(TokIface& tok) {
  SeenIds::CallMessages m;
  m.start = one_id(tok, "<|start|>");
  m.message = one_id(tok, "<|message|>");
  m.ends = {one_id(tok, "<|eom|>"), one_id(tok, "<|eot|>"), one_id(tok, "<|end_of_text|>")};
  // a header as the template writes it, and what the model writes of it after a prompt that ends in the role
  m.plain = {{}, tok.encode("assistant")};
  for (const char* recipient : {" to=self", " to=user", " to=commentary"}) {
    m.plain.push_back(tok.encode(recipient));
    m.plain.push_back(tok.encode(std::string("assistant") + recipient));
  }
  return m;
}

HeaderRules muse_header_rules(TokIface& tok, const std::vector<uint32_t>& ends) {
  HeaderRules rules;
  rules.role = tok.encode("assistant");
  rules.message = one_id(tok, "<|message|>");
  rules.ends = ends;
  rules.tokens = std::make_shared<std::map<std::string, std::optional<uint32_t>>>();
  return rules;
}

void muse_request_rules(TokIface& tok, HeaderRules& rules, const nlohmann::ordered_json& tools, bool no_self,
                        bool call_first) {
  rules.no_self = no_self;
  rules.call_first = call_first;
  std::vector<std::pair<std::string, uint8_t>> headers = {{" to=self", HeaderRules::kSelf},
                                                          {" to=user", HeaderRules::kUser},
                                                          {" to=commentary", HeaderRules::kCommentary}};
  const auto name_of = [](const nlohmann::ordered_json& tool) -> const std::string* {
    const nlohmann::ordered_json& fn = tool.is_object() && tool.contains("function") ? tool.at("function") : tool;
    if (!fn.is_object() || !fn.contains("name") || !fn.at("name").is_string()) return nullptr;
    return &fn.at("name").get_ref<const std::string&>();
  };
  if (tools.is_array())
    for (const nlohmann::ordered_json& tool : tools) {
      const std::string* name = name_of(tool);
      if (!name) continue;
      const bool space = tool.contains("type") && tool.at("type") == "namespace";
      if (!space) headers.emplace_back(" to=" + *name, HeaderRules::kTool);
      if (space && tool.contains("tools") && tool.at("tools").is_array())
        for (const nlohmann::ordered_json& member : tool.at("tools"))
          if (const std::string* inner = name_of(member))
            headers.emplace_back(" to=" + *name + "." + *inner, HeaderRules::kTool);
    }
  // the tree: a node a text the headers begin with, an edge every whole token that writes the next part of one
  constexpr size_t kPiece = 24;   // the longest part tried as one token
  rules.nodes.assign(1, {});
  std::map<std::string, uint32_t> node_of = {{"", 0}};
  if (!rules.tokens) rules.tokens = std::make_shared<std::map<std::string, std::optional<uint32_t>>>();
  auto& token = *rules.tokens;
  for (const auto& [header, kind] : headers) {
    std::vector<uint8_t> reaches(header.size() + 1, 0);   // from this offset on the header is written to its end
    reaches[header.size()] = 1;
    std::vector<std::vector<std::pair<size_t, uint32_t>>> steps(header.size());   // per offset: the end and the id
    for (size_t at = header.size(); at-- > 0;)
      for (size_t end = at + 1; end <= std::min(header.size(), at + kPiece); ++end) {
        if (!reaches[end]) continue;
        const std::string part = header.substr(at, end - at);
        auto it = token.find(part);
        if (it == token.end()) {
          const std::vector<uint32_t> ids = tok.encode(part);
          it = token.emplace(part, ids.size() == 1 && tok.decode(ids) == part ? std::optional(ids[0]) : std::nullopt).first;
        }
        if (!it->second) continue;
        steps[at].emplace_back(end, *it->second);
        reaches[at] = 1;
      }
    if (!reaches[0]) continue;
    for (size_t at = 0; at <= header.size(); ++at) {
      const auto here = node_of.find(header.substr(0, at));
      if (here == node_of.end() || !reaches[at]) continue;
      rules.nodes[here->second].leads |= kind;
      if (at == header.size()) rules.nodes[here->second].closes |= kind;
      if (at == header.size()) break;
      for (const auto& [end, id] : steps[at]) {
        const auto [to, added] = node_of.emplace(header.substr(0, end), uint32_t(rules.nodes.size()));
        if (added) rules.nodes.emplace_back();
        auto& next = rules.nodes[here->second].next;
        if (std::ranges::find(next, std::pair(id, to->second)) == next.end()) next.emplace_back(id, to->second);
      }
    }
  }
}

std::vector<std::string> tool_call_markers(const ChatFormat& format) {
  if (format.kind == ChatFormat::Kind::Inkling) return {"<|content_invoke_tool_json|>"};
  if (format.kind == ChatFormat::Kind::Muse) return {};
  return {"<tool_call>"};
}

bool SystemEnd::opens(const ChatFormat& format, std::string_view prompt) {
  switch (format.kind) {
    case ChatFormat::Kind::Kolibri:
    case ChatFormat::Kind::Muse: return false;
    case ChatFormat::Kind::Inkling: return prompt.starts_with("<|message_system|>");
    default: return prompt.starts_with("<|im_start|>");
  }
}

SystemEnd::SystemEnd(const ChatFormat& format, TokIface& tok) : inkling_(format.kind == ChatFormat::Kind::Inkling) {
  if (format.kind == ChatFormat::Kind::Kolibri) return;
  const std::vector<uint32_t> system = tok.encode(inkling_ ? "<|message_system|>" : "system");
  if (system.size() != 1) return;
  system_ = system[0];
  const std::vector<std::string> openers =
      inkling_ ? std::vector<std::string>{"<|message_user|>", "<|message_model|>", "<|message_tool|>"}
               : std::vector<std::string>{"<|im_start|>"};
  for (const std::string& marker : openers) {
    const std::vector<uint32_t> id = tok.encode(marker);
    if (id.size() != 1) {
      open_.clear();
      return;
    }
    open_.push_back(id[0]);
  }
}

uint32_t SystemEnd::operator()(const std::vector<uint32_t>& ids) const {
  uint32_t effort = 0;   // Inkling: the last system message so far
  for (uint32_t i = 0; i < ids.size() && !open_.empty(); ++i) {
    if (inkling_ && ids[i] == system_) effort = i;
    if (std::find(open_.begin(), open_.end(), ids[i]) == open_.end()) continue;
    if (inkling_) return effort;
    if (i + 1 == ids.size() || ids[i + 1] != system_) return i;
  }
  return 0;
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
  // Muse: the prompt ends in "<|start|>assistant" (header), unless thinking off opened " to=user<|message|>".
  else if (format.kind == ChatFormat::Kind::Muse)
    parser = std::make_unique<MuseOutputStream>(tools, ends_with(prompt, kMuseAnswer));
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
    case ChatFormat::Kind::Muse:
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
