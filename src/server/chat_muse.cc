#include "server/chat_muse.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <ctime>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

#include "server/json_exact.h"

namespace server {
namespace {

using json = nlohmann::json;
using ojson = nlohmann::ordered_json;

const char* const kMuseEfforts = "must be one of low, medium, high, xhigh";

int effort_strength(std::string_view effort) {
  if (effort == "low") return 8;
  if (effort == "medium") return 32;
  if (effort == "high") return 256;
  if (effort == "xhigh") return 512;
  return 0;
}

bool truthy(const ojson& v) {
  if (v.is_null()) return false;
  if (v.is_boolean()) return v.get<bool>();
  if (v.is_number_integer()) return v.get<int64_t>() != 0;
  if (v.is_number_unsigned()) return v.get<uint64_t>() != 0;
  if (v.is_number_float()) return v.get<double>() != 0.0;
  if (v.is_string()) return !v.get_ref<const std::string&>().empty();
  if (v.is_array() || v.is_object()) return !v.empty();
  return false;
}

bool is_sameas_false(const ojson& obj, const char* key) {
  auto it = obj.find(key);
  return it != obj.end() && it->is_boolean() && !it->get<bool>();
}

// Python/Jinja tojson: ", " and ": " separators, non-ASCII UTF-8 preserved, ordered keys, Python float repr.
void append_py_json(std::string& out, const ojson& v) {
  if (v.is_object()) {
    out.push_back('{');
    bool first = true;
    for (const auto& [key, value] : v.items()) {
      if (!first) out.append(", ");
      out.append(ojson(key).dump(-1, ' ', false));
      out.append(": ");
      append_py_json(out, value);
      first = false;
    }
    out.push_back('}');
  } else if (v.is_array()) {
    out.push_back('[');
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) out.append(", ");
      append_py_json(out, v[i]);
    }
    out.push_back(']');
  } else if (v.is_number_float() && std::isfinite(v.get<double>())) {
    out.append(python_float_repr(v.get<double>()));
  } else if (is_big_integer(v)) {   // an integer of more than 64 bits: its digits, as Python prints the int
    out.append(big_integer_digits(v));
  } else {
    out.append(v.dump(-1, ' ', false));
  }
}

std::string py_json(const ojson& v) {
  std::string out;
  append_py_json(out, v);
  return out;
}

std::string jinja_str(const ojson& v) {
  if (v.is_string()) return v.get<std::string>();
  // (is_number_integer() holds for an unsigned value too: one above 2^63 - 1 must not be read as signed)
  if (v.is_number_unsigned()) return std::to_string(v.get<uint64_t>());
  if (v.is_number_integer()) return std::to_string(v.get<int64_t>());
  if (is_big_integer(v)) return big_integer_digits(v);
  if (v.is_number_float()) return python_float_repr(v.get<double>());
  if (v.is_boolean()) return v.get<bool>() ? "True" : "False";
  if (v.is_null()) return "None";
  return py_json(v);
}

// Neutralize control sequences in caller text: "<|" -> "< |", "<image>" -> "< image>", "<video>" -> "< video>".
// Single linear scan jumping straight to '<' via memchr-backed string_view::find.
void append_esc(std::string& out, std::string_view s) {
  size_t pos = 0;
  while (pos < s.size()) {
    const size_t lt = s.find('<', pos);
    if (lt == std::string_view::npos) {
      out.append(s.data() + pos, s.size() - pos);
      return;
    }
    out.append(s.data() + pos, lt - pos);
    const std::string_view rest = s.substr(lt);
    if (rest.starts_with("<|")) {
      out.append("< |");
      pos = lt + 2;
    } else if (rest.starts_with("<image>")) {
      out.append("< image>");
      pos = lt + 7;
    } else if (rest.starts_with("<video>")) {
      out.append("< video>");
      pos = lt + 7;
    } else {
      out.push_back('<');
      pos = lt + 1;
    }
  }
}

void append_esc_header(std::string& out, std::string_view s) {
  const size_t start = out.size();
  append_esc(out, s);
  for (size_t i = start; i < out.size(); ++i)
    if (out[i] == '\r' || out[i] == '\n') out[i] = ' ';
}

void append_esc_attr(std::string& out, std::string_view s) {
  std::string h;
  h.reserve(s.size());
  append_esc_header(h, s);
  for (char c : h) {
    switch (c) {
      case '&': out.append("&amp;"); break;
      case '"': out.append("&quot;"); break;
      case '\'': out.append("&#39;"); break;
      case '<': out.append("&lt;"); break;
      case '>': out.append("&gt;"); break;
      default: out.push_back(c); break;
    }
  }
}

std::string replace_all(std::string_view s, std::string_view from, std::string_view to) {
  size_t pos = s.find(from);
  if (pos == std::string_view::npos) return std::string(s);
  std::string out;
  out.reserve(s.size() + 32);
  size_t cur = 0;
  while (pos != std::string_view::npos) {
    out.append(s.data() + cur, pos - cur);
    out.append(to);
    cur = pos + from.size();
    pos = s.find(from, cur);
  }
  out.append(s.data() + cur, s.size() - cur);
  return out;
}

bool contains_ci_reasoning_strength(std::string_view s) {
  constexpr std::string_view needle = "reasoning strength:";
  if (s.size() < needle.size()) return false;
  for (size_t i = 0; i + needle.size() <= s.size(); ++i) {
    size_t j = 0;
    for (; j < needle.size(); ++j) {
      unsigned char c = static_cast<unsigned char>(s[i + j]);
      if (c >= 'A' && c <= 'Z') c = static_cast<unsigned char>(c - 'A' + 'a');
      if (c != static_cast<unsigned char>(needle[j])) break;
    }
    if (j == needle.size()) return true;
  }
  return false;
}

std::string local_date_ymd() {
  const std::time_t now = std::chrono::system_clock::to_time_t(std::chrono::system_clock::now());
  std::tm lt{};
  localtime_r(&now, &lt);
  char buf[32];
  const size_t n = std::strftime(buf, sizeof(buf), "%Y-%m-%d", &lt);
  return std::string(buf, n);
}

// A message's content as the template's render_content writes it. Beyond the template: a part of another type that
// holds a text is that text (an untyped part, a refusal), where the template would write nothing; a reasoning part
// goes to `reasoning` (an assistant message's, written as its message to self) or, with none, is counted in
// `dropped`.
void append_content(std::string& out, const ojson& content, std::vector<std::string>* images, size_t& dropped,
                    std::string* reasoning = nullptr) {
  if (content.is_string()) {
    append_esc(out, content.get_ref<const std::string&>());
    return;
  }
  if (!content.is_array()) return;
  for (const ojson& part : content) {
    if (!part.is_object()) continue;
    const auto pt_it = part.find("type");
    const std::string_view pt =
        pt_it != part.end() && pt_it->is_string() ? std::string_view(pt_it->get_ref<const std::string&>()) : "";
    if (pt == "image" || pt == "input_image" || pt == "image_url") {
      out.append("<|patch|>");
      if (images && pt == "image_url") {
        const auto iu = part.find("image_url");
        if (iu != part.end() && iu->is_object()) {
          const auto u = iu->find("url");
          if (u != iu->end() && u->is_string()) images->push_back(u->get<std::string>());
        }
      }
    } else if (pt == "video" || pt == "input_video" || pt == "video_url") {
      out.append("<|video|>");
    } else if (pt == "text" || pt == "input_text" || pt == "output_text") {
      const auto t = part.find("text");
      if (t != part.end() && !t->is_null()) {
        if (t->is_string())
          append_esc(out, t->get_ref<const std::string&>());
        else
          append_esc(out, jinja_str(*t));
      }
    } else if (const auto t = part.find("text"); t != part.end() && t->is_string()) {
      if (pt != "reasoning" && pt != "thinking" && pt != "reasoning_text" && pt != "summary_text")
        append_esc(out, t->get_ref<const std::string&>());
      else if (reasoning)
        reasoning->append(t->get_ref<const std::string&>());
      else
        ++dropped;
    } else {
      // the template writes nothing for such a part: what it holds would be missing from the prompt
      throw std::invalid_argument("content part of type '" + std::string(pt) +
                                  "' holds no text: Muse Glimmer 1.5's template writes text and image parts");
    }
  }
}

void append_atem(std::string& out, const ojson& tc) {
  if (!tc.is_object() || !tc.contains("function") || !tc.at("function").is_object())
    throw std::invalid_argument("tool call is missing function object");
  const ojson& fn = tc.at("function");
  // a call without parameters may come with no arguments at all (absent or null): an invoke with none
  static const ojson kNone = ojson::object();
  const bool none = !fn.contains("arguments") || fn.at("arguments").is_null();
  if (!none && !fn.at("arguments").is_object())
    throw std::invalid_argument(
        "This chat template requires tool_call.function.arguments to be a dict (mapping).");
  const std::string fname = fn.contains("name") ? jinja_str(fn.at("name")) : "";
  out.append("<atem:function_calls>\n<atem:invoke name=\"");
  append_esc_attr(out, fname);
  out.append("\">\n");
  for (const auto& [k, v] : (none ? kNone : fn.at("arguments")).items()) {
    out.append("<atem:parameter name=\"");
    append_esc_attr(out, k);
    out.append("\">");
    if (v.is_boolean()) {
      out.append(v.get<bool>() ? "true" : "false");
    } else if (v.is_null()) {
      out.append("null");
    } else if (v.is_object() || v.is_array()) {
      append_esc(out, py_json(v));
    } else if (v.is_string()) {
      append_esc(out, v.get_ref<const std::string&>());
    } else {
      append_esc(out, jinja_str(v));
    }
    out.append("</atem:parameter>\n");
  }
  out.append("</atem:invoke>\n</atem:function_calls>");
}

void append_fn_line(std::string& out, std::string_view name, const ojson& fn, bool deferred,
                    std::string_view deferred_mode) {
  std::string desc;
  if (const auto it = fn.find("description"); it != fn.end() && truthy(*it)) desc = jinja_str(*it);
  const ojson empty_obj = ojson::object();
  const auto pit = fn.find("parameters");
  const ojson& p = (pit != fn.end() && truthy(*pit)) ? *pit : empty_obj;

  if (deferred) {
    const std::string d = (deferred_mode == "tool_name_only" ? std::string() : desc + " ") +
                          "[deferred: use tool_search to load full schema]";
    out.append("\n{\"name\": ");
    append_esc(out, py_json(ojson(name)));
    out.append(", \"description\": ");
    append_esc(out, py_json(ojson(d)));
    out.append(", \"defer_loading\": true}");
    return;
  }
  std::string p_str;
  if (p.is_object() && p.empty()) {
    p_str = "{\"type\": \"object\", \"properties\": {}, \"additionalProperties\": false}";
  } else if (p.is_object() && !p.contains("additionalProperties")) {
    p_str = py_json(p);
    p_str.pop_back();
    p_str.append(", \"additionalProperties\": false}");
  } else {
    p_str = py_json(p);
  }
  out.append("\n{\"name\": ");
  append_esc(out, py_json(ojson(name)));
  out.append(", \"description\": ");
  append_esc(out, py_json(ojson(desc)));
  out.append(", \"parameters\": ");
  append_esc(out, p_str);
  out.push_back('}');
}

std::string render_tool_defs(const ojson& tools, std::string_view deferred_mode) {
  std::string out;
  out.reserve(4096);
  out.append(
      "In this environment you have access to a set of tools you can use to answer the user's question.\n\n"
      "You can invoke a function by writing a \"<atem:function_calls>\" block like the following:\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"$FUNCTION_NAME\">\n"
      "<atem:parameter name=\"$PARAMETER_NAME\">$PARAMETER_VALUE</atem:parameter>\n"
      "...\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "String and scalar parameters should be specified as is, while lists and objects should use JSON format. "
      "Note that spaces for string values are not stripped. The output is not expected to be valid XML and is "
      "parsed with regular expressions.\n"
      "Here are the functions available in JSONSchema format:\n");
  std::string meta, fns;
  bool loose = false;
  for (const ojson& tool : tools) {
    if (!tool.is_object()) continue;
    const auto tit = tool.find("type");
    if (tit != tool.end() && tit->is_string() && tit->get_ref<const std::string&>() == "namespace") {
      const bool ns_deferred = tool.contains("defer_loading") && truthy(tool.at("defer_loading"));
      std::string ns_desc = (tool.contains("description") && truthy(tool.at("description")))
                                ? jinja_str(tool.at("description"))
                                : "";
      const ojson empty_arr = ojson::array();
      const ojson& members = (tool.contains("tools") && tool.at("tools").is_array()) ? tool.at("tools") : empty_arr;
      bool flag_t = false, flag_f = false;
      for (const ojson& m : members) {
        const ojson& mfn = (m.is_object() && m.contains("function")) ? m.at("function") : m;
        const bool sf = mfn.is_object() && is_sameas_false(mfn, "defer_loading");
        flag_t = flag_t || !sf;
        flag_f = flag_f || sf;
      }
      if (ns_deferred) {
        if (deferred_mode == "tool_name_only")
          ns_desc = "[deferred: use tool_search to load descriptions and schemas]";
        else
          ns_desc = (ns_desc.empty() ? std::string() : ns_desc + " ") + "[deferred: use tool_search to discover functions]";
      }
      const std::string tname = tool.contains("name") ? jinja_str(tool.at("name")) : "";
      meta.append("\n{\"name\": ");
      append_esc(meta, py_json(ojson(tname)));
      meta.append(", \"description\": ");
      append_esc(meta, py_json(ojson(ns_desc)));
      meta.append(ns_deferred ? ", \"has_deferred_functions\": true}" : "}");
      for (const ojson& m : members) {
        const ojson& mfn = (m.is_object() && m.contains("function")) ? m.at("function") : m;
        const bool eager = flag_t && flag_f && mfn.is_object() && is_sameas_false(mfn, "defer_loading");
        if (!ns_deferred || eager || deferred_mode == "tool_name_only") {
          const bool m_def = ns_deferred ? !eager : (mfn.is_object() && mfn.contains("defer_loading") && truthy(mfn.at("defer_loading")));
          const std::string mname = (mfn.is_object() && mfn.contains("name")) ? jinja_str(mfn.at("name")) : "";
          append_fn_line(fns, tname + "." + mname, mfn, m_def, deferred_mode);
        }
      }
    } else {
      const ojson& fn = tool.contains("function") ? tool.at("function") : tool;
      if (!loose) {
        meta.append("\n{\"name\": \"\", \"description\": \"\"}");
        loose = true;
      }
      const std::string fname = (fn.is_object() && fn.contains("name")) ? jinja_str(fn.at("name")) : "";
      const bool f_def = fn.is_object() && fn.contains("defer_loading") && truthy(fn.at("defer_loading"));
      append_fn_line(fns, fname, fn, f_def, deferred_mode);
    }
  }
  out.append("// Tool metadata");
  out.append(meta);
  out.append("\n// Function schemas");
  out.append(fns);
  out.append(
      "\n\n"
      "Here are examples of how to call functions in the tool set. To make parallel tool calls, emit each call as its "
      "own message (one tool call per message) in consecutive messages, as shown below:\n"
      "(If the tool namespace is not specified, invoke the function directly as `example_function_name_1` rather than "
      "`example_tool_name_1.example_function_name_1`)\n\n"
      "to=example_tool_name_1.example_function_name_1\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name_1.example_function_name_1\">\n"
      "<atem:parameter name=\"example_parameter_1\">value_1</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "to=example_tool_name_2.example_function_name_2\n\n"
      "<atem:function_calls>\n"
      "<atem:invoke name=\"example_tool_name_2.example_function_name_2\">\n"
      "<atem:parameter name=\"example_parameter_2\">This is the value for the second parameter\n"
      "that can span\n"
      "\"multiple\" lines\n"
      "</atem:parameter>\n"
      "<atem:parameter name=\"example_parameter_3\">value_3</atem:parameter>\n"
      "</atem:invoke>\n"
      "</atem:function_calls>\n\n"
      "Tool Use Constraints:\n"
      "You can only invoke one tool call in a single message. To invoke multiple tools in parallel, emit them across "
      "separate messages in the same assistant turn, one per message.");
  return out;
}

// `self`: the reasoning's recipient is listed and explained (the template always does).
std::string render_valid_recipients(const ojson& tools, bool self) {
  std::vector<std::string> recipients = {"\"commentary\""};
  if (self) recipients.insert(recipients.begin(), "\"self\"");
  std::string out = "Use the appropriate recipient for each message:\n\n";
  if (self) out.append("- \"self\": private reasoning and tool planning.\n");
  out.append(
      "- \"commentary\": user-visible intermediate updates while the assistant will continue working, including "
      "messages sent to the user before or between tool calls.\n");
  if (tools.is_array() && !tools.empty()) {
    bool has_first = false;
    std::vector<std::string> names;
    for (const ojson& tool : tools) {
      if (!tool.is_object()) continue;
      const auto tit = tool.find("type");
      if (tit != tool.end() && tit->is_string() && tit->get_ref<const std::string&>() == "namespace") {
        const std::string tname = tool.contains("name") ? jinja_str(tool.at("name")) : "";
        names.push_back(tname + ".*");
      } else if (!has_first) {
        const ojson& fn = tool.contains("function") ? tool.at("function") : tool;
        const std::string fname = (fn.is_object() && fn.contains("name")) ? jinja_str(fn.at("name")) : "";
        has_first = true;
        names.push_back("[func_name] (e.g., " + fname + ")");
      }
    }
    std::sort(names.begin(), names.end());
    names.erase(std::unique(names.begin(), names.end()), names.end());
    for (const std::string& n : names) {
      std::string r = "\"";
      append_esc_header(r, n);
      r.push_back('"');
      recipients.push_back(std::move(r));
    }
    out.append("- \"tool\" or \"[tool name]\": the name of the tool to call.\n");
  }
  recipients.push_back("\"user\"");
  out.append(
      "- \"user\": messages that end the assistant turn, such as a completed response or clarification question that "
      "waits for the user's reply; do not use for pre-tool updates or partial responses.\n"
      "\n# Valid recipients: ");
  for (size_t i = 0; i < recipients.size(); ++i) {
    if (i) out.append(", ");
    out.append(recipients[i]);
  }
  out.push_back('.');
  return out;
}

}  // namespace

MuseControls muse_controls(const json& kwargs, const json& reasoning_effort, bool enable_thinking) {
  const auto kw = [&](const char* key) -> const json* {
    if (!kwargs.is_object()) return nullptr;
    const auto it = kwargs.find(key);
    return it == kwargs.end() ? nullptr : &(*it);
  };

  MuseControls c;
  c.enable_thinking = enable_thinking;
  if (const json* et = kw("enable_thinking")) {
    if (!et->is_null() && !et->is_boolean())
      throw std::invalid_argument("chat_template_kwargs.enable_thinking must be true, false or null");
    if (et->is_boolean()) c.enable_thinking = et->get<bool>();
  }

  // chat_template_kwargs.reasoning_effort wins over the top-level reasoning_effort field.
  const json* kw_eff = kw("reasoning_effort");
  const bool from_kwargs = kw_eff != nullptr && !kw_eff->is_null();
  const json& eff = from_kwargs ? *kw_eff : reasoning_effort;
  if (!eff.is_null()) {
    if (!eff.is_string() || effort_strength(eff.get_ref<const std::string&>()) == 0) {
      if (from_kwargs)
        throw std::invalid_argument(std::string("chat_template_kwargs.reasoning_effort ") + kMuseEfforts);
      throw std::invalid_argument(std::string("reasoning_effort ") + kMuseEfforts + " (Muse Glimmer 1.5)");
    }
    c.effort = eff.get<std::string>();
  } else if (!c.enable_thinking) {
    c.effort = kMuseThinkingOffEffort;   // thinking off and no effort named
  }

  if (const json* cd = kw("cutoff_date"); cd && cd->is_string() && !cd->get_ref<const std::string&>().empty())
    c.cutoff_date = cd->get<std::string>();

  if (const json* cur = kw("current_date"); cur && !cur->is_null()) {
    if (cur->is_string() && !cur->get_ref<const std::string&>().empty()) c.current_date = cur->get<std::string>();
  } else {
    c.current_date = local_date_ymd();
  }

  if (const json* dm = kw("deferred_render_mode"); dm && dm->is_string() && !dm->get_ref<const std::string&>().empty())
    c.deferred_render_mode = dm->get<std::string>();

  if (const json* rf = kw("response_format"); rf && rf->is_object())
    c.response_format = ojson::parse(rf->dump());

  return c;
}

std::string muse_prompt(const ojson& messages, const ojson& tools, const MuseControls& controls,
                        std::vector<std::string>* images) {
  const int strength = effort_strength(controls.effort);
  if (strength == 0)
    throw std::invalid_argument("Unsupported reasoning_effort: " + controls.effort +
                                ". Expected one of: low, medium, high, xhigh.");
  if (!messages.is_array()) throw std::invalid_argument("messages must be an array");

  // Estimate output size up front to avoid repeated reallocations on long conversations.
  size_t est = 4096;
  for (const ojson& m : messages) {
    if (!m.is_object()) continue;
    if (const auto c = m.find("content"); c != m.end() && c->is_string()) est += c->get_ref<const std::string&>().size();
    if (const auto r = m.find("reasoning_content"); r != m.end() && r->is_string())
      est += r->get_ref<const std::string&>().size();
    est += 128;
  }

  size_t dropped = 0;   // reasoning parts with no place in the prompt

  // O(M) index of tool_call_id -> function.name across all messages (last match wins, matching the Jinja loop).
  std::unordered_map<std::string, std::string> id_to_name;
  for (const ojson& m : messages) {
    if (!m.is_object()) continue;
    const auto tcs = m.find("tool_calls");
    if (tcs == m.end() || !tcs->is_array()) continue;
    for (const ojson& tc : *tcs) {
      if (!tc.is_object()) continue;
      const auto id_it = tc.find("id");
      const auto fn_it = tc.find("function");
      if (id_it == tc.end() || id_it->is_null() || fn_it == tc.end() || !fn_it->is_object()) continue;
      const auto n_it = fn_it->find("name");
      if (n_it == fn_it->end()) continue;
      id_to_name[id_it->dump()] = jinja_str(*n_it);
    }
  }

  std::string out;
  out.reserve(est);
  out.append("<|begin_of_text|>");

  // System turn: optional leading system/developer message becomes instructions inside the first system message.
  std::string instructions;
  size_t rest_start = 0;
  if (!messages.empty() && messages[0].is_object()) {
    const std::string r0 = messages[0].value("role", std::string());
    if (r0 == "system" || r0 == "developer") {
      std::string raw;
      if (const auto cit = messages[0].find("content"); cit != messages[0].end()) append_content(raw, *cit, images, dropped);
      raw = replace_all(raw, "Reasoning effort", "Reasoning strength");
      raw = replace_all(raw, "Reasoning Effort", "Reasoning Strength");
      raw = replace_all(raw, "reasoning effort", "reasoning strength");
      raw = replace_all(raw, "REASONING EFFORT", "REASONING STRENGTH");
      instructions = std::move(raw);
      rest_start = 1;
    }
  }

  std::vector<std::string> sys_parts;
  sys_parts.push_back("You are an open source large language model trained by Meta Superintelligence Labs");
  sys_parts.push_back("Knowledge cutoff: " + controls.cutoff_date + ".");
  if (controls.current_date && !controls.current_date->empty())
    sys_parts.push_back("Current date: " + *controls.current_date + ".");
  if (!instructions.empty()) sys_parts.push_back(instructions);
  if (tools.is_array() && !tools.empty()) sys_parts.push_back(render_tool_defs(tools, controls.deferred_render_mode));
  if (controls.response_format.is_object() && controls.response_format.value("type", std::string()) == "json_schema" &&
      controls.response_format.contains("json_schema") && controls.response_format.at("json_schema").is_object() &&
      controls.response_format.at("json_schema").contains("schema") &&
      controls.response_format.at("json_schema").at("schema").is_object()) {
    std::string rf_line =
        "In your final response to the user's latest message the output must adhere to the following json schema: ";
    append_esc(rf_line, py_json(controls.response_format.at("json_schema").at("schema")));
    sys_parts.push_back(std::move(rf_line));
  }
  if (!contains_ci_reasoning_strength(instructions))
    sys_parts.push_back("Reasoning strength: " + std::to_string(strength) + ".");
  // thinking off and no tools: the answer's message is opened for the model, which is not offered the reasoning's
  sys_parts.push_back(render_valid_recipients(tools, controls.enable_thinking || (tools.is_array() && !tools.empty())));

  out.append("<|start|>system<|message|>");
  for (size_t i = 0; i < sys_parts.size(); ++i) {
    if (i) out.append("\n\n");
    out.append(sys_parts[i]);
  }
  out.append("<|eot|>");

  // Conversation turns.
  const size_t n = messages.size();
  for (size_t i = rest_start; i < n; ++i) {
    const ojson& m = messages[i];
    if (!m.is_object()) continue;
    const std::string role = m.value("role", std::string());
    const bool same_next = (i + 1 < n) && messages[i + 1].is_object() &&
                           messages[i + 1].value("role", std::string()) == role;
    const std::string_view end_token = same_next ? "<|eom|>" : "<|eot|>";

    if (role == "system" || role == "developer") {
      out.append("<|start|>");
      out.append(role);
      out.append("<|message|>");
      if (const auto cit = m.find("content"); cit != m.end()) append_content(out, *cit, images, dropped);
      out.append("<|eot|>");
    } else if (role == "user") {
      out.append("<|start|>user<|message|>");
      const auto rts = m.find("render_timestamp");
      const auto ts = m.find("timestamp");
      if (rts != m.end() && truthy(*rts) && ts != m.end() && truthy(*ts) && ts->is_string()) {
        out.push_back('[');
        append_esc_header(out, ts->get_ref<const std::string&>());
        out.append("] ");
      }
      if (const auto cit = m.find("content"); cit != m.end()) append_content(out, *cit, images, dropped);
      out.append("<|eot|>");
    } else if (role == "tool") {
      std::string tname;
      if (const auto nit = m.find("name"); nit != m.end() && truthy(*nit)) {
        tname = jinja_str(*nit);
      } else if (const auto cid = m.find("tool_call_id"); cid != m.end() && !cid->is_null()) {
        if (const auto hit = id_to_name.find(cid->dump()); hit != id_to_name.end()) {
          tname = hit->second;
        } else if (truthy(*cid)) {
          tname = jinja_str(*cid);
        }
      }
      if (tname.empty()) throw std::invalid_argument("tool message has no name and no matching tool_call_id");
      out.append("<|start|>tool ");
      append_esc_header(out, tname);
      out.append("<|message|><tool_output name=\"");
      append_esc_attr(out, tname);
      out.append("\">\n");
      if (const auto cit = m.find("content"); cit != m.end()) append_content(out, *cit, images, dropped);
      out.append("\n</tool_output><|eot|>");
    } else if (role == "assistant") {
      std::string reasoning;
      if (const auto rit = m.find("reasoning_content"); rit != m.end() && truthy(*rit))
        reasoning = jinja_str(*rit);
      else if (const auto rit2 = m.find("reasoning"); rit2 != m.end() && truthy(*rit2))
        reasoning = jinja_str(*rit2);
      // the content's reasoning parts are the message's reasoning where it names none
      std::string body, parts_reasoning;
      if (const auto cit = m.find("content"); cit != m.end())
        append_content(body, *cit, images, dropped, reasoning.empty() ? &parts_reasoning : nullptr);
      if (reasoning.empty()) reasoning = std::move(parts_reasoning);
      if (!reasoning.empty()) {
        out.append("<|start|>assistant to=self<|message|>");
        append_esc(out, reasoning);
        out.append("<|eom|>");
      }

      const auto tcs = m.find("tool_calls");
      if (tcs != m.end() && tcs->is_array() && !tcs->empty()) {
        if (!body.empty()) {
          out.append("<|start|>assistant to=commentary<|message|>");
          out.append(body);
          out.append("<|eom|>");
        }
        const size_t ntc = tcs->size();
        for (size_t k = 0; k < ntc; ++k) {
          const ojson& tc = (*tcs)[k];
          const std::string fname =
              (tc.is_object() && tc.contains("function") && tc.at("function").is_object() &&
               tc.at("function").contains("name"))
                  ? jinja_str(tc.at("function").at("name"))
                  : "";
          out.append("<|start|>assistant to=");
          append_esc_header(out, fname);
          out.append("<|message|>");
          append_atem(out, tc);
          out.append((k + 1 == ntc) ? end_token : std::string_view("<|eom|>"));
        }
      } else if (!body.empty() || reasoning.empty()) {
        std::string recipient = "user";
        if (const auto rec = m.find("recipient"); rec != m.end() && truthy(*rec)) recipient = jinja_str(*rec);
        bool end_turn = false;
        if (recipient == "user") {
          end_turn = true;
        } else if (recipient == "self" || recipient == "commentary") {
          end_turn = false;
        } else if (const auto et = m.find("end_turn"); et != m.end() && !et->is_null()) {
          end_turn = truthy(*et);
        }
        out.append("<|start|>assistant to=");
        append_esc_header(out, recipient);
        out.append("<|message|>");
        out.append(body);
        out.append(end_turn ? "<|eot|>" : "<|eom|>");
      }
    } else {
      // the template writes nothing for any other role: the message would be missing from the prompt
      throw std::invalid_argument("messages[" + std::to_string(i) + "]: a message of role '" + role +
                                  "' is not one Muse Glimmer 1.5's template writes: system, developer, user, "
                                  "assistant or tool");
    }
  }

  static std::atomic<bool> said{false};
  if (dropped != 0 && !said.exchange(true)) {
    std::fprintf(stderr, "muse: a reasoning part is left out of the prompt (outside an assistant message, or beside "
                         "its reasoning_content); said once\n");
    std::fflush(stderr);
  }
  out.append("<|start|>assistant");
  // thinking off: the answer's message is open, unless the request may call a tool - the model names its receiver
  const bool may_call = controls.calls && tools.is_array() && !tools.empty();
  if (!controls.enable_thinking && !may_call) out.append(" to=user<|message|>");
  return out;
}

}  // namespace server
