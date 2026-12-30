#pragma once
// Bounded LRU that restores stripped reasoning (text + Qwen4 token ids) and original tool-call JSON
// argument key order on prior assistant turns so client history rewrites keep prefix-cache hits.
#include <cstddef>
#include <cstdint>
#include <list>
#include <map>
#include <mutex>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

#include <nlohmann/json.hpp>

#include "mqb/chat/parser.h"

namespace server {

struct ReasoningMemoryOptions {
  size_t max_entries = 512;
  size_t max_bytes = 16 * 1024 * 1024;
};

class ReasoningMemory {
 public:
  explicit ReasoningMemory(const ReasoningMemoryOptions& opts = {}) : opts_(opts) {}

  // Record a completed assistant turn generated after `messages_before` (scoped by `tools` definitions).
  // `reasoning_ids` are the exact generated thinking token ids (optional; empty if unavailable).
  void remember(const nlohmann::ordered_json& messages_before, const std::string& content,
                const std::vector<mqb::chat::ToolCall>& tool_calls, const std::string& reasoning_text,
                const std::vector<uint32_t>& reasoning_ids,
                const nlohmann::ordered_json& tools = nlohmann::ordered_json(), std::string_view scope = {});

  // Restore missing reasoning (text + exact token ids into `reasoning_ids_out[msg_idx]`) and original raw tool-call
  // arguments on prior assistant messages in `messages` (scoped by `tools` definitions). Returns the number of
  // assistant turns restored.
  size_t restore(nlohmann::ordered_json& messages,
                 std::map<size_t, std::vector<uint32_t>>& reasoning_ids_out,
                 const nlohmann::ordered_json& tools = nlohmann::ordered_json(), std::string_view scope = {});

  size_t entries() const;
  size_t bytes() const;
  uint64_t hits() const;
  uint64_t stores() const;
  void clear();

 private:
  struct Entry {
    std::string key;
    std::string reasoning;
    std::vector<uint32_t> reasoning_ids;
    std::vector<nlohmann::ordered_json> raw_tool_args;
    std::vector<std::string> raw_tool_args_str;
    size_t mem_bytes = 0;
  };

  static std::string canonical_json(const nlohmann::ordered_json& v);
  static std::string canonical_content(const nlohmann::ordered_json& c);
  static std::string canonical_tool_calls_from_json(const nlohmann::ordered_json& tc);
  static std::string canonical_tool_calls_from_vec(const std::vector<mqb::chat::ToolCall>& calls);
  static std::string canonical_prefix_hash(const nlohmann::ordered_json& messages, size_t count,
                                           const nlohmann::ordered_json& tools, std::string_view scope);
  static std::string make_key(const std::string& prefix_hash, const std::string& content_canon,
                              const std::string& tools_canon);

  void evict_if_needed();

  ReasoningMemoryOptions opts_;
  mutable std::mutex mu_;
  std::list<Entry> lru_;
  std::unordered_map<std::string, std::list<Entry>::iterator> index_;
  size_t total_bytes_ = 0;
  uint64_t hits_ = 0;
  uint64_t stores_ = 0;
};

}  // namespace server
