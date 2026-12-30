#include "server/reasoning_memory.h"

#include <algorithm>
#include <cctype>
#include <map>
#include <string_view>

#include "server/sha256.h"

namespace server {
using mqb::chat::ToolCall;
namespace {

using ojson = nlohmann::ordered_json;

std::string trim_ascii(std::string_view s) {
  size_t a = 0, b = s.size();
  while (a < b && std::isspace(static_cast<unsigned char>(s[a]))) ++a;
  while (b > a && std::isspace(static_cast<unsigned char>(s[b - 1]))) --b;
  return std::string(s.substr(a, b - a));
}

bool has_nonempty_reasoning(const ojson& m) {
  auto check = [&](const char* key) {
    if (!m.contains(key) || m.at(key).is_null()) return false;
    const ojson& v = m.at(key);
    if (v.is_string()) return !trim_ascii(v.get<std::string>()).empty();
    if (v.is_array()) return !v.empty();
    return true;
  };
  return check("reasoning_content") || check("reasoning");
}

}  // namespace

std::string ReasoningMemory::canonical_json(const ojson& v) {
  if (v.is_object()) {
    // Sort object keys lexicographically so key-order differences collapse to one canonical spelling.
    std::map<std::string, const ojson*> sorted;
    for (const auto& [k, val] : v.items()) sorted.emplace(k, &val);
    std::string out = "{";
    bool first = true;
    for (const auto& [k, val] : sorted) {
      if (!first) out += ',';
      out += ojson(k).dump(-1, ' ', false);
      out += ':';
      out += canonical_json(*val);
      first = false;
    }
    out += '}';
    return out;
  }
  if (v.is_array()) {
    std::string out = "[";
    for (size_t i = 0; i < v.size(); ++i) {
      if (i) out += ',';
      out += canonical_json(v[i]);
    }
    out += ']';
    return out;
  }
  return v.dump(-1, ' ', false);
}

std::string ReasoningMemory::canonical_content(const ojson& c) {
  if (c.is_null()) return {};
  if (c.is_string()) return trim_ascii(c.get<std::string>());
  if (c.is_array()) {
    std::string out;
    for (const ojson& part : c) {
      if (part.is_string()) {
        out += part.get<std::string>();
      } else if (part.is_object()) {
        const std::string type = part.value("type", std::string());
        if (type == "image_url" && part.contains("image_url") && part.at("image_url").is_object()) {
          out += "\x1fIMG:";
          out += part.at("image_url").value("url", std::string());
          out += '\x1f';
        } else if (part.contains("text") && part.at("text").is_string()) {
          out += part.at("text").get<std::string>();
        } else {
          out += canonical_json(part);
        }
      } else {
        out += canonical_json(part);
      }
    }
    return trim_ascii(out);
  }
  return canonical_json(c);
}

std::string ReasoningMemory::canonical_tool_calls_from_json(const ojson& tc) {
  if (!tc.is_array() || tc.empty()) return {};
  std::string out;
  for (const ojson& item : tc) {
    if (!item.is_object()) continue;
    const ojson& fn = (item.contains("function") && item.at("function").is_object()) ? item.at("function") : item;
    const std::string name = fn.value("name", std::string());
    std::string args_canon;
    if (fn.contains("arguments")) {
      const ojson& a = fn.at("arguments");
      if (a.is_string()) {
        const std::string raw = trim_ascii(a.get<std::string>());
        const ojson parsed = raw.empty() ? ojson::object() : ojson::parse(raw, nullptr, false);
        args_canon = parsed.is_discarded() ? raw : canonical_json(parsed);
      } else if (!a.is_null()) {
        args_canon = canonical_json(a);
      }
    }
    out += name;
    out += '\x1e';
    out += args_canon;
    out += '\x1d';
  }
  return out;
}

std::string ReasoningMemory::canonical_tool_calls_from_vec(const std::vector<ToolCall>& calls) {
  if (calls.empty()) return {};
  std::string out;
  for (const ToolCall& c : calls) {
    const std::string args_canon = c.arguments.is_null() ? std::string() : canonical_json(c.arguments);
    out += c.name;
    out += '\x1e';
    out += args_canon;
    out += '\x1d';
  }
  return out;
}

std::string ReasoningMemory::canonical_prefix_hash(const ojson& messages, size_t count, const ojson& tools, std::string_view scope) {
  std::string buf;
  auto feed = [&](std::string_view s) {
    buf.append(s.data(), s.size());
    buf.push_back('\0');
  };
  feed(scope);
  if (tools.is_array() && !tools.empty()) {
    feed("tools");
    feed(canonical_json(tools));
  }
  if (messages.is_array()) {
    const size_t n = std::min(count, messages.size());
    for (size_t i = 0; i < n; ++i) {
      const ojson& m = messages[i];
      if (!m.is_object()) continue;
      const std::string role = m.value("role", std::string());
      feed(role);
      feed(m.contains("content") ? canonical_content(m.at("content")) : std::string());
      if (m.contains("tool_calls")) feed(canonical_tool_calls_from_json(m.at("tool_calls")));
      if (role == "tool" && m.contains("name") && m.at("name").is_string()) feed(m.at("name").get<std::string>());
    }
  }
  return sha256_hex(buf.data(), buf.size());
}

std::string ReasoningMemory::make_key(const std::string& prefix_hash, const std::string& content_canon,
                                      const std::string& tools_canon) {
  std::string buf;
  buf.reserve(prefix_hash.size() + content_canon.size() + tools_canon.size() + 3);
  auto feed = [&](std::string_view s) {
    buf.append(s.data(), s.size());
    buf.push_back('\x1c');
  };
  feed(prefix_hash);
  feed(content_canon);
  feed(tools_canon);
  return sha256_hex(buf.data(), buf.size());
}

void ReasoningMemory::evict_if_needed() {
  while (!lru_.empty() && (lru_.size() > opts_.max_entries || total_bytes_ > opts_.max_bytes)) {
    const Entry& oldest = lru_.back();
    total_bytes_ -= oldest.mem_bytes;
    index_.erase(oldest.key);
    lru_.pop_back();
  }
}

void ReasoningMemory::remember(const ojson& messages_before, const std::string& content,
                               const std::vector<ToolCall>& tool_calls, const std::string& reasoning_text,
                               const std::vector<uint32_t>& reasoning_ids, const ojson& tools, std::string_view scope) {
  if (opts_.max_entries == 0 || opts_.max_bytes == 0) return;
  if (reasoning_text.empty() && reasoning_ids.empty() && tool_calls.empty()) return;
  if (!messages_before.is_array()) return;

  const std::string pfx = canonical_prefix_hash(messages_before, messages_before.size(), tools, scope);
  const std::string key = make_key(pfx, trim_ascii(content), canonical_tool_calls_from_vec(tool_calls));

  Entry e;
  e.key = key;
  e.reasoning = reasoning_text;
  e.reasoning_ids = reasoning_ids;
  e.raw_tool_args.reserve(tool_calls.size());
  e.raw_tool_args_str.reserve(tool_calls.size());
  size_t bytes = e.key.size() + e.reasoning.size() + e.reasoning_ids.size() * sizeof(uint32_t) + sizeof(Entry);
  for (const ToolCall& tc : tool_calls) {
    const std::string dumped = tc.arguments.is_null() ? std::string() : tc.arguments.dump(-1, ' ', false);
    e.raw_tool_args.push_back(tc.arguments);
    e.raw_tool_args_str.push_back(dumped);
    bytes += dumped.size() * 2;
  }
  e.mem_bytes = bytes;
  if (e.mem_bytes > opts_.max_bytes) return;

  std::lock_guard<std::mutex> lock(mu_);
  if (const auto it = index_.find(key); it != index_.end()) {
    total_bytes_ -= it->second->mem_bytes;
    lru_.erase(it->second);
    index_.erase(it);
  }
  lru_.push_front(std::move(e));
  index_[key] = lru_.begin();
  total_bytes_ += lru_.front().mem_bytes;
  ++stores_;
  evict_if_needed();
}

size_t ReasoningMemory::restore(ojson& messages, std::map<size_t, std::vector<uint32_t>>& reasoning_ids_out,
                                const ojson& tools, std::string_view scope) {
  if (!messages.is_array() || messages.empty()) return 0;
  size_t restored = 0;

  std::lock_guard<std::mutex> lock(mu_);
  if (lru_.empty()) return 0;

  for (size_t i = 0; i < messages.size(); ++i) {
    ojson& m = messages[i];
    if (!m.is_object() || m.value("role", std::string()) != "assistant") continue;
    const bool has_r = has_nonempty_reasoning(m) || reasoning_ids_out.contains(i);
    const bool has_tc = m.contains("tool_calls") && m.at("tool_calls").is_array() && !m.at("tool_calls").empty();
    if (has_r && !has_tc) continue;

    const std::string pfx = canonical_prefix_hash(messages, i, tools, scope);
    const std::string content_c = m.contains("content") ? canonical_content(m.at("content")) : std::string();
    const std::string tools_c = has_tc ? canonical_tool_calls_from_json(m.at("tool_calls")) : std::string();
    const std::string key = make_key(pfx, content_c, tools_c);

    const auto it = index_.find(key);
    if (it == index_.end()) continue;

    lru_.splice(lru_.begin(), lru_, it->second);
    const Entry& e = *it->second;
    bool changed = false;

    if (!has_r) {
      if (!e.reasoning.empty()) {
        m["reasoning_content"] = e.reasoning;
        changed = true;
      }
      if (!e.reasoning_ids.empty()) {
        reasoning_ids_out[i] = e.reasoning_ids;
        changed = true;
      }
    }
    if (has_tc && m.at("tool_calls").size() == e.raw_tool_args.size()) {
      ojson& tcs = m.at("tool_calls");
      for (size_t t = 0; t < tcs.size(); ++t) {
        if (!tcs[t].is_object() || e.raw_tool_args[t].is_null()) continue;
        ojson& fn = (tcs[t].contains("function") && tcs[t].at("function").is_object()) ? tcs[t].at("function") : tcs[t];
        if (!fn.contains("arguments")) continue;
        if (fn.at("arguments").is_string()) {
          if (!e.raw_tool_args_str[t].empty() && fn.at("arguments").get<std::string>() != e.raw_tool_args_str[t]) {
            fn["arguments"] = e.raw_tool_args_str[t];
            changed = true;
          }
        } else if (fn.at("arguments").is_object() && fn.at("arguments").dump(-1, ' ', false) != e.raw_tool_args_str[t]) {
          fn["arguments"] = e.raw_tool_args[t];
          changed = true;
        }
      }
    }
    if (changed) {
      ++restored;
      ++hits_;
    }
  }
  return restored;
}

size_t ReasoningMemory::entries() const {
  std::lock_guard<std::mutex> lock(mu_);
  return lru_.size();
}

size_t ReasoningMemory::bytes() const {
  std::lock_guard<std::mutex> lock(mu_);
  return total_bytes_;
}

uint64_t ReasoningMemory::hits() const {
  std::lock_guard<std::mutex> lock(mu_);
  return hits_;
}

uint64_t ReasoningMemory::stores() const {
  std::lock_guard<std::mutex> lock(mu_);
  return stores_;
}

void ReasoningMemory::clear() {
  std::lock_guard<std::mutex> lock(mu_);
  lru_.clear();
  index_.clear();
  total_bytes_ = 0;
}

}  // namespace server
