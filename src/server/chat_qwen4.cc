#include "server/chat_qwen4.h"

#include <algorithm>
#include <cmath>
#include <map>
#include <stdexcept>
#include <tuple>

#include "server/json_exact.h"
#include "server/toolcall.h"

namespace server {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const char* const kEfforts[] = {"xhigh", "high", "low", "off"};
// An assistant message's reasoning ids (qwen4_prompt's reasoning_ids), carried on the message through the reorder; a
// key of that name the request itself sent is removed first.
const char* const kReasoningIds = "b70.reasoning_ids";

// Python's json.dumps(v, ensure_ascii=False): ", " and ": " between items, non-ASCII kept, keys in their order.
std::string py_dumps(const ojson& v) {
  if (v.is_object()) {
    std::string out = "{";
    bool first = true;
    for (const auto& [key, value] : v.items()) {
      if (!first) out += ", ";
      out += ojson(key).dump(-1, ' ', false) + ": " + py_dumps(value);
      first = false;
    }
    return out + "}";
  }
  if (v.is_array()) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) out += (i ? ", " : "") + py_dumps(v[i]);
    return out + "]";
  }
  // a number as Python writes it: an integer of any length digit by digit, a float as its repr
  if (is_big_integer(v)) return big_integer_digits(v);
  if (v.is_number_float() && std::isfinite(v.get<double>())) return python_float_repr(v.get<double>());
  return v.dump(-1, ' ', false);
}

// encoding_qwen4.py's _as_text: a string as it is, anything else as json.dumps.
std::string as_text(const ojson& v) { return v.is_string() ? v.get<std::string>() : py_dumps(v); }

// Python's str.isspace() for one code point.
bool py_space(uint32_t c) {
  return (c >= 0x09 && c <= 0x0D) || (c >= 0x1C && c <= 0x20) || c == 0x85 || c == 0xA0 || c == 0x1680 ||
         (c >= 0x2000 && c <= 0x200A) || c == 0x2028 || c == 0x2029 || c == 0x202F || c == 0x205F || c == 0x3000;
}

// The code point starting at byte i of valid UTF-8, and its length.
uint32_t code_at(const std::string& s, size_t i, size_t& len) {
  const auto b = [&](size_t k) { return uint32_t(uint8_t(s[i + k])); };
  const uint32_t c = b(0);
  if (c < 0x80) return len = 1, c;
  if (c < 0xE0) return len = 2, (c & 0x1F) << 6 | (b(1) & 0x3F);
  if (c < 0xF0) return len = 3, (c & 0x0F) << 12 | (b(1) & 0x3F) << 6 | (b(2) & 0x3F);
  return len = 4, (c & 0x07) << 18 | (b(1) & 0x3F) << 12 | (b(2) & 0x3F) << 6 | (b(3) & 0x3F);
}

std::string lstrip(const std::string& s) {
  size_t i = 0, len = 0;
  while (i < s.size() && py_space(code_at(s, i, len))) i += len;
  return s.substr(i);
}

std::string rstrip(const std::string& s) {
  size_t end = s.size();
  while (end > 0) {
    size_t start = end - 1, len = 0;
    while (start > 0 && (uint8_t(s[start]) & 0xC0) == 0x80) --start;
    if (!py_space(code_at(s, start, len))) break;
    end = start;
  }
  return s.substr(0, end);
}

struct Pieces {
  std::vector<PromptPiece> out;
  std::vector<std::string> images;   // the image parts' URLs, in the order of their pads
  void sp(const std::string& text) {
    if (!text.empty()) out.push_back({text, true});
  }
  void dt(const std::string& text) {
    if (!text.empty()) out.push_back({text, false});
  }
};

// _render_content: text parts as data, an image part as its markers around one pad (the request path brought every
// image part to the image_url form and refused video and audio before this).
void content(Pieces& p, const ojson& c) {
  if (c.is_null()) return;
  if (c.is_string()) return p.dt(c.get<std::string>());
  if (c.is_array()) {
    for (const ojson& part : c) {
      if (part.is_string()) {
        p.dt(part.get<std::string>());
      } else if (part.contains("type") && part.at("type") == "image_url") {
        p.sp("<|vision_start|><|image_pad|><|vision_end|>");
        p.images.push_back(part.at("image_url").at("url").get<std::string>());
      } else {
        p.dt(part.value("text", std::string()));
      }
    }
    return;
  }
  p.dt(as_text(c));
}

// _reasoning_to_text
std::string reasoning_text(const ojson& r) {
  if (r.is_null()) return "";
  if (r.is_string()) return r.get<std::string>();
  if (r.is_array()) {
    std::string out;
    for (const ojson& part : r) {
      if (part.is_string()) out += part.get<std::string>();
      else if (part.is_object() && (!part.contains("type") || part.at("type").is_null() || part.at("type") == "text"))
        out += part.value("text", std::string());
      else out += as_text(part);
    }
    return out;
  }
  return as_text(r);
}

// str(x) of a call id as Python prints a JSON string or number.
std::string id_key(const ojson& id) { return id.is_string() ? id.get<std::string>() : id.dump(); }

// _reorder_tool_results: each run of tool messages in the order of the preceding assistant's tool_calls, matched by
// tool_call_id (else id) == tool_calls[].id; a run with an unmatched message keeps its order.
ojson reorder_tool_results(const ojson& messages) {
  ojson out = ojson::array();
  std::map<std::string, size_t> index;   // call id -> 1-based position in tool_calls
  size_t i = 0;
  const size_t n = messages.size();
  while (i < n) {
    const ojson& m = messages[i];
    const std::string role = m.value("role", std::string());
    if (role == "assistant") {
      index.clear();
      if (m.contains("tool_calls") && m.at("tool_calls").is_array()) {
        size_t position = 0;
        for (const ojson& call : m.at("tool_calls")) {
          ++position;
          if (!call.is_object() || !call.contains("id") || call.at("id").is_null()) continue;
          index.emplace(id_key(call.at("id")), position);   // a repeated id keeps its first position
        }
      }
    }
    if (role != "tool") {
      out.push_back(m);
      ++i;
      continue;
    }
    std::vector<std::tuple<size_t, size_t, const ojson*>> run;
    bool unresolved = false;
    for (size_t off = 0; i < n && messages[i].value("role", std::string()) == "tool"; ++i, ++off) {
      const ojson& tm = messages[i];
      const ojson cid = tm.contains("tool_call_id") ? tm.at("tool_call_id") : tm.value("id", ojson());
      const auto hit = cid.is_null() ? index.end() : index.find(id_key(cid));
      if (hit == index.end()) unresolved = true;
      run.emplace_back(hit == index.end() ? 0 : hit->second, off, &tm);
    }
    if (!unresolved) std::sort(run.begin(), run.end());
    for (const auto& r : run) out.push_back(*std::get<2>(r));
  }
  return out;
}

// _normalize_tools
ojson normalize_tools(const ojson& tools) {
  ojson out = ojson::array();
  if (tools.is_null() || (tools.is_array() && tools.empty())) return out;
  if (!tools.is_array()) throw std::invalid_argument("tools must be an array");
  for (const ojson& t : tools) {
    if (!t.is_object()) throw std::invalid_argument("unsupported tool spec: " + t.dump());
    if (t.value("type", ojson()) == "function" && t.contains("function")) out.push_back(t);
    else if (t.contains("function")) out.push_back(ojson{{"type", "function"}, {"function", t.at("function")}});
    else out.push_back(ojson{{"type", "function"}, {"function", t}});
  }
  return out;
}

void tools_block(Pieces& p, const ojson& tools) {
  p.sp("# Tools\n\nYou may call one or more functions to assist with the user query.\n\nYou are provided with function "
       "signatures within <tools></tools> XML tags:\n<tools>\n");
  for (const ojson& t : tools) {
    p.dt(py_dumps(t));
    p.sp("\n");
  }
  p.sp("</tools>\n\nIf you choose to call a function, use exactly this format:\n");
  p.sp("<tool_call>\n");
  p.dt("<function={function-name}>\n<parameter={parameter-name}>\n{parameter-value}\n</parameter>\n</function>\n");
  p.sp("</tool_call>");
}

// _tool_call_segments: the body between <tool_call> and </tool_call> is one data piece.
void tool_call(Pieces& p, const ojson& tc) {
  const bool fn = tc.contains("function") && tc.at("function").is_object();
  const ojson& src = fn ? tc.at("function") : tc;
  const ojson name = src.value("name", ojson(""));
  if (!name.is_string()) throw std::invalid_argument("tool call name must be a string");
  ojson args = src.value("arguments", ojson());
  if (args.is_string()) {   // a JSON text (the request path parsed those under "function" already)
    const std::string text = rstrip(lstrip(args.get<std::string>()));
    if (json_nests_past(text))
      throw std::invalid_argument("tool call arguments nest more than " + std::to_string(kMaxJsonDepth) + " levels deep");
    args = text.empty() ? ojson() : ojson::parse(text, nullptr, false);
    if (args.is_discarded()) throw std::invalid_argument("tool arguments not valid JSON: " + text);
  }
  std::vector<std::pair<std::string, const ojson*>> pairs;
  if (args.is_object()) {
    for (const auto& [k, v] : args.items()) pairs.emplace_back(k, &v);
  } else if (args.is_array()) {
    for (const ojson& item : args) {
      if (!item.is_object()) throw std::invalid_argument("list argument element must be an object, got " + item.dump());
      for (const auto& [k, v] : item.items()) pairs.emplace_back(k, &v);
    }
  } else if (!args.is_null()) {
    throw std::invalid_argument("unsupported tool call arguments: " + args.dump());
  }
  std::string body = "<function=" + name.get<std::string>() + ">\n";
  for (const auto& [k, v] : pairs) body += "<parameter=" + k + ">\n" + as_text(*v) + "\n</parameter>\n";
  body += "</function>\n";
  p.sp("<tool_call>\n");
  p.dt(body);
  p.sp("</tool_call>");
}

void assistant(Pieces& p, const ojson& m) {
  p.sp("<|im_start|>assistant\n");
  Pieces block;
  content(block, m.value("content", ojson()));
  // the content's outer whitespace (Python's str.strip), so a past turn re-encodes to the same ids - each end up to
  // the first image's markers
  for (PromptPiece& piece : block.out)
    if (piece.special || !(piece.text = lstrip(piece.text)).empty()) break;
  for (auto it = block.out.rbegin(); it != block.out.rend(); ++it)
    if (it->special || !(it->text = rstrip(it->text)).empty()) break;
  const ojson reasoning = m.contains("reasoning_content") ? m.at("reasoning_content") : m.value("reasoning", ojson());
  p.sp("<think>");
  if (const auto ids = m.find(kReasoningIds); ids != m.end())
    p.out.push_back({rstrip(lstrip(reasoning_text(reasoning))), false, ids->get<std::vector<uint32_t>>()});
  else
    p.dt(rstrip(lstrip(reasoning_text(reasoning))));
  p.sp("</think>");
  for (PromptPiece& piece : block.out) piece.special ? p.sp(piece.text) : p.dt(piece.text);
  p.images.insert(p.images.end(), block.images.begin(), block.images.end());
  if (m.contains("tool_calls") && m.at("tool_calls").is_array())
    for (const ojson& tc : m.at("tool_calls")) tool_call(p, tc);
  p.sp("<|im_end|>");
  p.sp("\n");
}

}  // namespace

Qwen4Controls qwen4_controls(const json& kwargs, const json& reasoning_effort) {
  const auto kw = [&](const char* key) { return kwargs.is_object() && kwargs.contains(key) ? kwargs.at(key) : json(); };
  const json thinking = kw("enable_thinking");
  if (!thinking.is_null() && !thinking.is_boolean())
    throw std::invalid_argument("chat_template_kwargs.enable_thinking must be true, false or null");
  const json preserve = kw("preserve_thinking");
  if (!preserve.is_null() && !preserve.is_boolean())
    throw std::invalid_argument("chat_template_kwargs.preserve_thinking must be true, false or null");
  // an explicit chat_template_kwargs.reasoning_effort wins over the top-level field
  const bool from_kwargs = !kw("reasoning_effort").is_null();
  json effort = from_kwargs ? kw("reasoning_effort") : reasoning_effort;
  if (effort == "none") effort = "off";   // vLLM's thinking off
  const std::string field = from_kwargs ? "chat_template_kwargs.reasoning_effort" : "reasoning_effort";
  if (!effort.is_null() && (!effort.is_string() || std::none_of(std::begin(kEfforts), std::end(kEfforts),
                                                                 [&](const char* e) { return effort == e; })))
    throw std::invalid_argument(effort == "medium"
                                    ? field + " \"medium\" is not supported by Qwen4: use \"high\" (or xhigh, low, off)"
                                    : field + " must be one of xhigh, high, low, off (Qwen4), not " + effort.dump());
  Qwen4Controls c;
  c.preserve_thinking = preserve.is_null() || preserve.get<bool>();
  if (thinking.is_null()) {
    if (!effort.is_null()) c.effort = effort.get<std::string>();
  } else if (thinking.get<bool>()) {
    if (effort == "off")
      throw std::invalid_argument("chat_template_kwargs.enable_thinking true conflicts with " + field +
                                  " \"off\" (off turns thinking off)");
    if (!effort.is_null()) c.effort = effort.get<std::string>();
  } else {
    if (!effort.is_null() && effort != "off")
      throw std::invalid_argument("chat_template_kwargs.enable_thinking false conflicts with " + field + " " +
                                  effort.dump() + " (thinking off is effort off)");
    c.effort = "off";
  }
  return c;
}

std::vector<PromptPiece> qwen4_prompt(const ojson& messages, const ojson& tools, const Qwen4Controls& controls,
                                      std::vector<std::string>* images,
                                      const std::map<size_t, std::vector<uint32_t>>* reasoning_ids,
                                      size_t* prefix_piece_end) {
  if (prefix_piece_end) *prefix_piece_end = 0;
  ojson msgs = ojson::array();
  for (ojson m : messages) {
    if (m.value("role", std::string()) == "developer") m["role"] = "system";
    const std::string role = m.value("role", std::string());
    if (role != "system" && role != "user" && role != "assistant" && role != "tool")
      throw std::invalid_argument("unsupported message role '" + role + "': system, developer, user, assistant or tool");
    if (m.is_object()) m.erase(kReasoningIds);
    msgs.push_back(std::move(m));
  }
  // preserve_thinking false: the reasoning of the assistant turns before the last user turn is dropped
  size_t last_user = 0;   // one past the last user turn's index; 0: none
  if (!controls.preserve_thinking)
    for (size_t i = 0; i < msgs.size(); ++i)
      if (msgs[i].at("role") == "user") last_user = i + 1;
  // the drop is decided on the request's order, before the tool results are reordered (as the release's encoder)
  for (size_t i = 0; i + 1 < last_user; ++i)
    if (msgs[i].at("role") == "assistant") msgs[i]["reasoning_content"] = ojson::array();
  if (reasoning_ids)
    for (const auto& [i, ids] : *reasoning_ids)
      if (i < msgs.size() && msgs[i].at("role") == "assistant" && i + 1 >= last_user && !ids.empty())
        msgs[i][kReasoningIds] = ids;
  msgs = reorder_tool_results(msgs);
  const ojson tools_norm = normalize_tools(tools);

  Pieces p;
  // the effort's system turn comes first and carries the tools
  size_t tools_end = 0;
  p.sp("<|im_start|>system\n");
  p.dt("Reasoning effort is set to " + controls.effort + ".");
  if (!tools_norm.empty()) {
    p.sp("\n\n");
    tools_block(p, tools_norm);
  }
  p.sp("<|im_end|>\n");
  if (!tools_norm.empty()) tools_end = p.out.size();
  size_t system_end = 0, penult_end = 0;
  bool leading_system = true;
  for (size_t i = 0; i < msgs.size(); ++i) {
    const ojson& m = msgs[i];
    const std::string role = m.at("role").get<std::string>();
    if (role == "assistant") {
      assistant(p, m);
    } else if (role == "tool") {
      p.sp("<|im_start|>tool\n");
      content(p, m.value("content", ojson()));
      p.sp("\n<|im_end|>\n");
    } else {
      p.sp("<|im_start|>" + role + "\n");
      content(p, m.value("content", ojson()));
      p.sp("<|im_end|>\n");
    }
    if (role == "system" && leading_system) {
      if (i + 1 < msgs.size()) system_end = p.out.size();
    } else {
      leading_system = false;
    }
    if (i + 2 == msgs.size()) penult_end = p.out.size();
  }
  p.sp("<|im_start|>assistant\n");
  p.sp("<think>");
  if (controls.effort == "off") p.sp("</think>");
  if (images) *images = std::move(p.images);
  if (prefix_piece_end) *prefix_piece_end = penult_end ? penult_end : (system_end ? system_end : tools_end);
  return p.out;
}

}  // namespace server
