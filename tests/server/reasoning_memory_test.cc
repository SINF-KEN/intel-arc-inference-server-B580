// Host-only tests for server::ReasoningMemory: coding-agent multi-turn reasoning & raw tool-call JSON restoration.
#include <cstdint>
#include <cstdio>
#include <map>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "check.h"
#include "model/qwen4/chat_qwen4.h"
#include "server/reasoning_memory.h"

namespace {
using ojson = nlohmann::ordered_json;
using server::ReasoningMemory;
using server::ReasoningMemoryOptions;
using mqb::chat::ToolCall;

void stripped_reasoning_and_reordered_tool_json() {
  ReasoningMemory mem;

  // Turn 1 request messages.
  ojson turn1_msgs = ojson::array({
      {{"role", "system"}, {"content", "You are a coding assistant."}},
      {{"role", "user"}, {"content", "Read src/main.cc and check lines 1..40."}},
  });

  // Model's Turn 1 output: reasoning text + exact thinking token ids + tool call with keys (file_path, offset, limit).
  ToolCall tc1;
  tc1.id = "call_abc";
  tc1.name = "read_file";
  tc1.arguments = ojson::parse(R"({"file_path":"src/main.cc","offset":1,"limit":40})");
  const std::string reasoning1 = "I should open src/main.cc from line 1 to 40.";
  const std::vector<uint32_t> rids1 = {198, 40, 1288, 1825, 198};

  mem.remember(turn1_msgs, "Reading the file.", {tc1}, reasoning1, rids1);
  CHECK_EQ(mem.entries(), size_t(1));
  CHECK_EQ(mem.stores(), uint64_t(1));

  // Turn 2 arrives from a coding agent:
  //   - `reasoning_content` was stripped from Turn 1's assistant message
  //   - `tool_calls[0].function.arguments` was re-serialized with alphabetized keys + extra whitespace
  //   - `tool_calls[0].id` was rewritten by the client
  ojson turn2_msgs = turn1_msgs;
  turn2_msgs.push_back({
      {"role", "assistant"},
      {"content", "  Reading the file. \n"},
      {"tool_calls", ojson::array({{
                         {"id", "client_id_999"},
                         {"type", "function"},
                         {"function",
                          {{"name", "read_file"},
                           {"arguments", R"({ "limit": 40, "file_path": "src/main.cc", "offset": 1 })"}}},
                     }})},
  });
  turn2_msgs.push_back({{"role", "tool"}, {"tool_call_id", "client_id_999"}, {"content", "int main() { return 0; }"}});

  std::map<size_t, std::vector<uint32_t>> restored_rids;
  CHECK_EQ(mem.restore(turn2_msgs, restored_rids, ojson::array(), "other-key"), size_t(0));
  const size_t n = mem.restore(turn2_msgs, restored_rids);
  CHECK_EQ(n, size_t(1));
  CHECK_EQ(mem.hits(), uint64_t(1));
  CHECK_EQ(turn2_msgs[2].at("reasoning_content").get<std::string>(), reasoning1);
  CHECK(restored_rids.contains(2));
  CHECK(restored_rids.at(2) == rids1);
  // Original key order (file_path, offset, limit) is restored!
  CHECK_EQ(turn2_msgs[2].at("tool_calls")[0].at("function").at("arguments").get<std::string>(),
           R"({"file_path":"src/main.cc","offset":1,"limit":40})");

  // Verify Qwen4 prompt rendering preserves both exact reasoning token ids and original parameter order.
  const auto pieces = model::qwen4::qwen4_prompt(turn2_msgs, ojson::array(), model::qwen4::Qwen4Controls{}, nullptr, &restored_rids);
  bool saw_ids = false, saw_order = false;
  for (const auto& p : pieces) {
    if (p.ids == rids1) saw_ids = true;
    const size_t pos_fp = p.text.find("<parameter=file_path>");
    const size_t pos_off = p.text.find("<parameter=offset>");
    const size_t pos_lim = p.text.find("<parameter=limit>");
    if (pos_fp != std::string::npos && pos_off != std::string::npos && pos_lim != std::string::npos &&
        pos_fp < pos_off && pos_off < pos_lim) {
      saw_order = true;
    }
  }
  CHECK(saw_ids);
  CHECK(saw_order);

  // Turn 2 finishes -> remembered using the raw Turn 2 messages (even if Turn 1 was stripped in Turn 2's request).
  const std::string reasoning2 = "The file is minimal; I can answer directly.";
  const std::vector<uint32_t> rids2 = {198, 791, 1052};
  mem.remember(turn2_msgs, "It simply returns 0.", {}, reasoning2, rids2);
  CHECK_EQ(mem.entries(), size_t(2));

  // Turn 3 arrives with BOTH Turn 1 and Turn 2 stripped -> BOTH restore in one pass!
  ojson turn3_msgs = turn1_msgs;
  turn3_msgs.push_back({
      {"role", "assistant"},
      {"content", "Reading the file."},
      {"tool_calls", ojson::array({{
                         {"id", "client_id_999"},
                         {"type", "function"},
                         {"function",
                          {{"name", "read_file"},
                           {"arguments", R"({"limit":40,"offset":1,"file_path":"src/main.cc"})"}}},
                     }})},
  });
  turn3_msgs.push_back({{"role", "tool"}, {"tool_call_id", "client_id_999"}, {"content", "int main() { return 0; }"}});
  turn3_msgs.push_back({{"role", "assistant"}, {"content", "It simply returns 0."}});
  turn3_msgs.push_back({{"role", "user"}, {"content", "Add a greeting."}});

  std::map<size_t, std::vector<uint32_t>> rids3;
  const size_t n3 = mem.restore(turn3_msgs, rids3);
  CHECK_EQ(n3, size_t(2));
  CHECK_EQ(turn3_msgs[2].at("reasoning_content").get<std::string>(), reasoning1);
  CHECK_EQ(turn3_msgs[4].at("reasoning_content").get<std::string>(), reasoning2);
  CHECK(rids3.at(2) == rids1);
  CHECK(rids3.at(4) == rids2);
}

void does_not_overwrite_existing_reasoning_and_lru_evicts() {
  ReasoningMemoryOptions opts;
  opts.max_entries = 2;
  opts.max_bytes = 64 * 1024;
  ReasoningMemory mem(opts);

  for (int i = 0; i < 3; ++i) {
    ojson msgs = ojson::array({{{"role", "user"}, {"content", "prompt " + std::to_string(i)}}});
    mem.remember(msgs, "ans " + std::to_string(i), {}, "think " + std::to_string(i), {uint32_t(10 + i)});
  }
  CHECK_EQ(mem.entries(), size_t(2));

  // Entry 0 was evicted; entries 1 and 2 remain.
  {
    ojson msgs = ojson::array({{{"role", "user"}, {"content", "prompt 0"}}, {{"role", "assistant"}, {"content", "ans 0"}}});
    std::map<size_t, std::vector<uint32_t>> rids;
    CHECK_EQ(mem.restore(msgs, rids), size_t(0));
  }
  {
    ojson msgs = ojson::array({{{"role", "user"}, {"content", "prompt 1"}},
                               {{"role", "assistant"}, {"content", "ans 1"}, {"reasoning_content", "client supplied"}}});
    std::map<size_t, std::vector<uint32_t>> rids;
    CHECK_EQ(mem.restore(msgs, rids), size_t(0));
    CHECK_EQ(msgs[1].at("reasoning_content").get<std::string>(), std::string("client supplied"));
  }
  {
    ojson msgs = ojson::array({{{"role", "user"}, {"content", "prompt 2"}}, {{"role", "assistant"}, {"content", "ans 2"}}});
    std::map<size_t, std::vector<uint32_t>> rids;
    CHECK_EQ(mem.restore(msgs, rids), size_t(1));
    CHECK_EQ(msgs[1].at("reasoning_content").get<std::string>(), std::string("think 2"));
    CHECK(rids.at(1) == std::vector<uint32_t>{12});
  }
}

void scopes_by_tools_definitions() {
  ReasoningMemory mem;
  ojson msgs = ojson::array({{{"role", "user"}, {"content", "Help"}}});
  ojson tools_a = ojson::array({{{"type", "function"}, {"function", {{"name", "secret_tool_a"}}}}});
  ojson tools_b = ojson::array({{{"type", "function"}, {"function", {{"name", "other_tool_b"}}}}});
  mem.remember(msgs, "How can I help?", {}, "private thought about secret_tool_a", {101, 102}, tools_a);

  // Different tools or no tools must not receive Request A's reasoning.
  {
    ojson req_b = msgs;
    req_b.push_back({{"role", "assistant"}, {"content", "How can I help?"}});
    std::map<size_t, std::vector<uint32_t>> rids;
    CHECK_EQ(mem.restore(req_b, rids, tools_b), size_t(0));
    CHECK_EQ(mem.restore(req_b, rids, ojson::array()), size_t(0));
    CHECK(!req_b[1].contains("reasoning_content"));
    CHECK(rids.empty());
  }
  // Same tools (even with different JSON key order) restores cleanly.
  {
    ojson tools_a_reordered = ojson::array({{{"function", {{"name", "secret_tool_a"}}}, {"type", "function"}}});
    ojson req_a = msgs;
    req_a.push_back({{"role", "assistant"}, {"content", "How can I help?"}});
    std::map<size_t, std::vector<uint32_t>> rids;
    CHECK_EQ(mem.restore(req_a, rids, tools_a_reordered), size_t(1));
    CHECK_EQ(req_a[1].at("reasoning_content").get<std::string>(), std::string("private thought about secret_tool_a"));
    CHECK(rids.at(1) == (std::vector<uint32_t>{101, 102}));
  }
}

}  // namespace

int main() {
  stripped_reasoning_and_reordered_tool_json();
  does_not_overwrite_existing_reasoning_and_lru_evicts();
  scopes_by_tools_definitions();
  std::printf("reasoning_memory_test: ok\n");
  return 0;
}
