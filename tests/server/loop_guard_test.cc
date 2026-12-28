// The repetition-loop guard and the thinking budget (server/loop_guard.h), host only: the detector on id sequences and
// on repeated sentences in the reasoning, then the server over a scripted engine (one request, with and without a speculative burst) and over the batched mock
// engine (the scheduler): a loop inside the reasoning gets the model's close text fed through the decode replay and
// the answer follows; a loop in the answer stops the request with "length"; a tool call, a code fence and a request
// with ignore_eos are never touched; the budget ends the reasoning after N ids, at once with 0, a request's field over
// the flag; streamed or not; one request looping beside one that does not.
#include <cstdint>
#include <chrono>
#include <cstdio>
#include <functional>
#include <memory>
#include <set>
#include <string>
#include <utility>
#include <thread>
#include <vector>

#include <httplib.h>
#include <nlohmann/json.hpp>

#include "check.h"
#include "server/engine_slots.h"
#include "server/loop_guard.h"
#include "server/mock.h"
#include "server/normalise.h"
#include "server/server.h"

namespace {

using json = nlohmann::json;
using server::GuardVerdict;
using server::LoopGuard;

// ---- the detector ----------------------------------------------------------------------------------------------

LoopGuard text_guard(bool detect = true, int64_t budget = -1, bool thinking = false) {
  return LoopGuard(server::guard_tags(server::ChatFormat{}, thinking ? "assistant\n<think>\n" : "assistant\n"), detect,
                   budget);
}

// `reps` copies of the P ids `base` .. `base + P - 1` pushed in order; the first verdict that is not None, with the
// number of ids pushed when it came (0: none).
struct Fired {
  GuardVerdict v;
  uint32_t after = 0;
};
Fired push_cycle(LoopGuard& g, uint32_t base, uint32_t p, uint32_t reps) {
  uint32_t n = 0;
  for (uint32_t r = 0; r < reps; ++r)
    for (uint32_t i = 0; i < p; ++i) {
      ++n;
      const GuardVerdict v = g.push(base + i, "w ");
      if (v.kind != GuardVerdict::None) return {v, n};
    }
  return {};
}

void detector() {
  {
    LoopGuard g = text_guard();
    const Fired f = push_cycle(g, 100, 16, 3);
    CHECK(f.v.kind == GuardVerdict::StopLoop);
    CHECK_EQ(f.after, 48U);   // on the third occurrence's last id, not before
    CHECK_EQ(f.v.period, 16U);
    CHECK_EQ(f.v.repeats, 3U);
    CHECK_EQ(f.v.at, 48U);
  }
  {
    LoopGuard g = text_guard();
    CHECK_EQ(push_cycle(g, 100, 16, 2).after, 0U);   // twice is not a loop
    CHECK_EQ(push_cycle(g, 500, 16, 2).after, 0U);
  }
  {
    LoopGuard g = text_guard();
    CHECK_EQ(push_cycle(g, 100, 15, 3).after, 0U);   // a cycle under 16 ids: 45 ids, no 16-id cycle in them
    CHECK_EQ(push_cycle(g, 100, 8, 5).after, 0U);
  }
  {
    LoopGuard g = text_guard();   // a short cycle written long enough is a 16-id cycle three times: it fires
    const Fired f = push_cycle(g, 100, 8, 7);
    CHECK_EQ(f.after, 48U);
    CHECK_EQ(f.v.period, 16U);
  }
  {
    LoopGuard g = text_guard();   // the longest cycle the per-period counters follow, and the first the windows do
    CHECK_EQ(push_cycle(g, 100, server::kLoopMaxPeriod, 3).after, 3 * server::kLoopMaxPeriod);
    LoopGuard h = text_guard();
    const Fired f = push_cycle(h, 100, server::kLoopMaxPeriod + 1, 3);
    CHECK_EQ(f.after, 3 * (server::kLoopMaxPeriod + 1));
    CHECK_EQ(f.v.period, server::kLoopMaxPeriod + 1);
    CHECK_EQ(f.v.repeats, 3U);
  }
  {
    // a long cycle in the reasoning (a drafted file and its deliberation, 2,743 ids, written again and again): ended on
    // the third occurrence's last id; twice is not a loop; past the longest period looked for, nothing
    LoopGuard g = text_guard(true, -1, /*thinking=*/true);
    const Fired f = push_cycle(g, 100, 2743, 4);
    CHECK(f.v.kind == GuardVerdict::EndThinking);
    CHECK_EQ(f.after, 3 * 2743U);
    CHECK_EQ(f.v.period, 2743U);
    CHECK_EQ(f.v.repeats, 3U);
    LoopGuard h = text_guard();
    CHECK_EQ(push_cycle(h, 100, 2743, 2).after, 0U);
    LoopGuard k = text_guard();
    CHECK_EQ(push_cycle(k, 100, server::kLoopLongMaxPeriod + 1, 3).after, 0U);
  }
  {
    // a long cycle whose own ids repeat inside it (ids 0-99 again at 300-399, more than kLoopMaxPeriod apart): the
    // windows first follow 300 ids, lose it, and find the cycle's 600 within its fourth occurrence
    std::vector<uint32_t> c(600);
    for (uint32_t i = 0; i < 600; ++i) c[i] = 1000 + (i >= 300 && i < 400 ? i - 300 : i);
    LoopGuard g = text_guard();
    uint32_t after = 0;
    GuardVerdict v;
    for (uint32_t r = 0; r < 4 && v.kind == GuardVerdict::None; ++r)
      for (uint32_t i = 0; i < 600 && v.kind == GuardVerdict::None; ++i, ++after) v = g.push(c[i], "w ");
    CHECK(v.kind == GuardVerdict::StopLoop);
    CHECK_EQ(v.period, 600U);
    CHECK(after <= 4 * 600U);
    std::printf("detector: a 600-id cycle with a repeat inside it ended at id %u\n", after);
  }
  {
    LoopGuard g = text_guard(/*detect=*/false);   // a request with ignore_eos
    CHECK_EQ(push_cycle(g, 100, 20, 10).after, 0U);
  }
  {
    LoopGuard g = text_guard(true, -1, /*thinking=*/true);   // in the reasoning: its end is asked for
    const Fired f = push_cycle(g, 100, 20, 3);
    CHECK(f.v.kind == GuardVerdict::EndThinking);
    CHECK(!f.v.budget);
    CHECK_EQ(f.v.period, 20U);
    g.push_forced(1, "\n");
    g.push_forced(2, "</think>");
    g.push_forced(3, "\n\n");
    g.end_forced();
    CHECK(!g.thinking());
    CHECK_EQ(push_cycle(g, 100, 20, 2).after, 0U);           // the cycle must be whole after the close
    CHECK_EQ(push_cycle(g, 100, 20, 1).v.kind, GuardVerdict::StopLoop);
  }
  {
    LoopGuard g = text_guard();   // a tool call, its markers split over ids: nothing inside it
    CHECK(g.push(1, "<tool_").kind == GuardVerdict::None);
    CHECK(g.push(2, "call>\n").kind == GuardVerdict::None);
    CHECK_EQ(push_cycle(g, 100, 20, 5).after, 0U);
    CHECK(g.push(3, "</tool_call>").kind == GuardVerdict::None);
    CHECK_EQ(push_cycle(g, 100, 20, 2).after, 0U);   // the run does not reach back into the call
    CHECK_EQ(push_cycle(g, 100, 20, 1).v.kind, GuardVerdict::StopLoop);
  }
  {
    LoopGuard g = text_guard();   // a fenced block
    CHECK(g.push(1, "```py").kind == GuardVerdict::None);
    CHECK_EQ(push_cycle(g, 100, 20, 5).after, 0U);
    CHECK(g.push(2, "\n``").kind == GuardVerdict::None);
    CHECK(g.push(3, "`\n").kind == GuardVerdict::None);
    CHECK_EQ(push_cycle(g, 100, 20, 3).v.kind, GuardVerdict::StopLoop);
  }
  {
    LoopGuard g = text_guard(true, 3, true);   // the budget: the third id of the reasoning
    CHECK(g.push(1, "a ").kind == GuardVerdict::None);
    CHECK(g.push(2, "b ").kind == GuardVerdict::None);
    const GuardVerdict v = g.push(3, "c ");
    CHECK(v.kind == GuardVerdict::EndThinking);
    CHECK(v.budget);
    CHECK_EQ(v.at, 3U);
  }
  {
    LoopGuard g = text_guard(true, 3, true);   // the model closes within it
    CHECK(g.push(1, "a ").kind == GuardVerdict::None);
    CHECK(g.push(2, "</think>").kind == GuardVerdict::None);
    CHECK(g.push(3, "answer ").kind == GuardVerdict::None);
    CHECK(g.push(4, "answer ").kind == GuardVerdict::None);
  }
  {
    LoopGuard g = text_guard(true, 0, true);   // budget 0: due before the first id, once
    CHECK(g.close_due_at_start());
    g.push_forced(1, "\n</think>\n\n");
    g.end_forced();
    CHECK(!g.close_due_at_start());
    LoopGuard h = text_guard(true, 0, false);   // an answer that opens no reasoning: nothing is due
    CHECK(!h.close_due_at_start());
  }
  {
    // Inkling 2 Mini's blocks: the reasoning and a call each end at <|end_message|>
    LoopGuard g(server::guard_tags(server::ChatFormat::inkling(), ""), true, -1);
    CHECK(g.push(1, "<|message_model|><|content_thinking|>").kind == GuardVerdict::None);
    CHECK(g.thinking());
    CHECK(push_cycle(g, 100, 20, 3).v.kind == GuardVerdict::EndThinking);
    g.push_forced(2, "<|end_message|>");
    g.end_forced();
    CHECK(!g.thinking());
    CHECK(g.push(3, "<|message_model|>run<|content_invoke_tool_json|>").kind == GuardVerdict::None);
    CHECK_EQ(push_cycle(g, 100, 20, 5).after, 0U);
  }
  {
    // the cost of an id: no cycle in 200k ids of ordinary text
    LoopGuard g = text_guard(true, -1, true);
    uint64_t x = 12345;
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t i = 0; i < 200000; ++i) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      CHECK(g.push(uint32_t(x >> 40) % 50000, "word ").kind == GuardVerdict::None);
    }
    const double ns = std::chrono::duration<double, std::nano>(std::chrono::steady_clock::now() - t0).count() / 200000;
    std::printf("detector: %.0f ns an id\n", ns);
    CHECK(ns < 5000);
  }
  std::printf("detector: a verbatim cycle of 16 to %u ids three times; not twice, not shorter, not in a call or a fence, "
              "not with ignore_eos; the budget and its 0\n", server::kLoopLongMaxPeriod);
}

// ---- repeated sentences in the reasoning ------------------------------------------------------------------------

// Text pushed as ids of a word and the white space after it (the same piece is the same id); the first verdict that is
// not None, with the ids pushed so far when it came. With `every` set, a speculative step of `drafted` drafts, `kept`
// of them kept, is reported before every `every`-th id (MTP's three drafts all kept: every 4, drafted 3, kept 3).
struct TextPush {
  TextPush(LoopGuard& guard, uint32_t e = 0, uint32_t d = 0, uint32_t k = 0) : g(guard), every(e), drafted(d), kept(k) {}
  LoopGuard& g;
  uint32_t every, drafted, kept;
  uint32_t pushed = 0;
  Fired fired;
  void operator()(const std::string& text) {
    size_t at = 0;
    while (at < text.size() && fired.after == 0) {
      size_t end = text.find_first_of(" \n", at);
      if (end != std::string::npos) end = text.find_first_not_of(" \n", end);
      if (end == std::string::npos) end = text.size();
      const std::string piece = text.substr(at, end - at);
      at = end;
      if (every && pushed % every == 0) g.step(drafted, kept);
      ++pushed;
      const GuardVerdict v = g.push(static_cast<uint32_t>(std::hash<std::string>{}(piece) % 50000), piece);
      if (v.kind != GuardVerdict::None) fired = {v, pushed};
    }
  }
};

// Ordinary reasoning that never repeats itself: sentences of 8 to 15 words drawn at random.
std::string fresh_sentences(uint64_t& x, uint32_t count) {
  static const char* words[] = {"the", "request", "returns", "a", "list", "of", "orders", "which", "means", "we",
                                "need", "parse", "field", "date", "then", "compare", "it", "with", "cached", "value",
                                "server", "replies", "slowly", "because", "page", "size", "is", "large", "user",
                                "wants", "summary", "table", "so", "group", "by", "month", "and", "count", "rows"};
  std::string out;
  for (uint32_t s = 0; s < count; ++s) {
    x = x * 6364136223846793005ull + 1442695040888963407ull;
    const uint32_t n = 8 + uint32_t(x >> 33) % 8;
    for (uint32_t w = 0; w < n; ++w) {
      x = x * 6364136223846793005ull + 1442695040888963407ull;
      out += words[(x >> 33) % (sizeof words / sizeof *words)];
      out += w + 1 == n ? ". " : " ";
    }
    if (s % 4 == 3) out += "\n";
  }
  return out;
}

void sentences() {
  // A model going round five sentences in a shifting order, short fillers between them, after ordinary reasoning.
  const std::vector<std::string> stuck = {
      "Sending the request now.", "But - precision counts here. Hmm.",
      "Right, final answer: read the summary file, then reply.",
      "Wait, maybe I should double-check whether the cache is stale.",
      "Hmm, OK - I keep going around in circles. Let me just send it."};
  const std::vector<std::string> fillers = {"Hmm. ", "OK. ", "So.\n", "Right. ", "\n"};
  // `rounds` rounds of `cycle` after ordinary reasoning; every 4th id reports a step of 3 drafts, `kept` of them kept
  // (0: a model with no drafter).
  const auto paraphrase = [&](const std::vector<std::string>& cycle, uint32_t rounds, uint32_t kept) {
    LoopGuard g = text_guard(true, -1, /*thinking=*/true);
    TextPush push{g, kept ? 4U : 0U, 3, kept};
    uint64_t x = 7;
    push(fresh_sentences(x, 60));
    CHECK_EQ(push.fired.after, 0U);
    const uint32_t before = push.pushed;
    for (uint32_t round = 0; round < rounds && push.fired.after == 0; ++round) {
      std::vector<std::string> order = cycle;
      for (size_t i = order.size(); i > 1; --i) {
        x = x * 6364136223846793005ull + 1442695040888963407ull;
        std::swap(order[i - 1], order[(x >> 33) % i]);
      }
      for (size_t i = 0; i < order.size(); ++i)
        push(order[i] + (i % 2 ? "\n" : " ") + fillers[(round + i) % fillers.size()]);
    }
    return std::pair<Fired, uint32_t>{push.fired, before};
  };
  {
    const auto [f, before] = paraphrase(stuck, 20, 0);
    CHECK(f.v.kind == GuardVerdict::EndThinking);
    CHECK(!f.v.budget);
    CHECK(!f.v.accepted);
    CHECK_EQ(f.v.period, 0U);
    CHECK(f.v.sentences >= server::kSentenceDistinct);
    CHECK(f.after < 2000);
    std::printf("sentences: a paraphrasing loop ended at id %u, %u ids after it began (%u sentences repeated)\n",
                f.after, f.after - before, f.v.sentences);
    // The same with every draft kept: two repeated sentences are enough, so it ends sooner.
    const auto [fast, fast_before] = paraphrase(stuck, 20, 3);
    CHECK(fast.v.kind == GuardVerdict::EndThinking);
    CHECK(fast.v.accepted);
    CHECK_EQ(fast.v.sentences, server::kSentenceDistinctFast);
    CHECK(fast.after < f.after);
    // ... and drafts kept at an ordinary rate (two of three) change nothing.
    const auto [usual, usual_before] = paraphrase(stuck, 20, 2);
    CHECK_EQ(usual.after, f.after);
    std::printf("sentences: with its drafts all accepted it ended at id %u, at two of three at id %u\n", fast.after,
                usual.after);
  }
  {
    // A loop of two sentences: only with the drafts accepted whole.
    const std::vector<std::string> two = {stuck[2], stuck[3]};
    CHECK_EQ(paraphrase(two, 12, 0).first.after, 0U);
    const auto [f, before] = paraphrase(two, 12, 3);
    CHECK(f.v.kind == GuardVerdict::EndThinking);
    CHECK(f.v.accepted);
    std::printf("sentences: a two-sentence loop ends only with its drafts accepted whole (at id %u)\n", f.after);
  }
  {
    // Long ordinary reasoning with the short phrases it repeats: no verdict.
    LoopGuard g = text_guard(true, -1, true);
    TextPush push{g};
    uint64_t x = 11;
    for (uint32_t i = 0; i < 40; ++i) {
      push(fresh_sentences(x, 3));
      push("Let me check. OK. Hmm, wait.\n");
      push("- [ ] item\n- src/server/loop_guard.cc\n- `parse_order_summary_field`\n");
      push("Now open src/server/loop_guard.cc and look at parse_order_summary_field for case " + std::to_string(i) + ". ");
      push("| month | orders | rows |\n|---|---|---|\n| jan | 12 | 40 |\n| feb | 12 | 40 |\n");
      push("1. ");
    }
    // Two restated sentences, each many times: a restatement, not a loop.
    for (uint32_t i = 0; i < 6; ++i) {
      push("So the plan is to read the summary file first. ");
      push(fresh_sentences(x, 2));
      push("The answer must stay under one page of text.\n");
    }
    // Three sentences each three times, but further apart than the window.
    for (uint32_t i = 0; i < 3; ++i) {
      push("First we fetch the detail page for every order. Then we merge the rows by month. Last we write the table "
           "out.\n");
      push(fresh_sentences(x, 100));
    }
    CHECK_EQ(push.fired.after, 0U);
    CHECK(push.pushed > 5000);
    std::printf("sentences: %u ids of ordinary reasoning with repeated short phrases, two restated sentences and three "
                "sentences repeated far apart: no verdict\n", push.pushed);
  }
  {
    // Every draft kept over ordinary reasoning (fresh sentences, short phrases, a table, one sentence restated six
    // times): acceptance alone never fires.
    LoopGuard g = text_guard(true, -1, true);
    TextPush push{g, 8, 7, 7};
    uint64_t x = 5;
    for (uint32_t i = 0; i < 40; ++i) {
      push(fresh_sentences(x, 3));
      push("Let me check. OK. Hmm, wait.\n");
      push("| month | orders | rows |\n|---|---|---|\n| jan | 12 | 40 |\n");
      if (i % 4 == 0) push("So the plan is to read the summary file first. ");
    }
    CHECK_EQ(push.fired.after, 0U);
    std::printf("sentences: %u ids of ordinary reasoning with every draft kept: no verdict\n", push.pushed);
  }
  {
    // A fenced block inside the reasoning: the same draft four times is not read ...
    LoopGuard g = text_guard(true, -1, true);
    TextPush push{g};
    for (uint32_t i = 0; i < 4; ++i)
      push("```cpp\nfor (const auto& order : orders) {\n  total_rows += order.rows.size();\n"
           "  summary.add_month(order.date.month);\n}\n```\n");
    CHECK_EQ(push.fired.after, 0U);
    // ... and the reasoning after it is read again
    for (uint32_t i = 0; i < 3 && push.fired.after == 0; ++i)
      for (const std::string& s : stuck) push(s + " ");
    CHECK(push.fired.v.kind == GuardVerdict::EndThinking);
    CHECK(push.fired.v.sentences >= server::kSentenceDistinct);
  }
  {
    // The answer and a tool call: repeated sentences are left to the exact cycle.
    LoopGuard g = text_guard(true, -1, false);
    TextPush push{g};
    uint64_t x = 3;
    for (uint32_t round = 0; round < 6; ++round) {
      for (const std::string& s : stuck) push(s + " ");
      push(fresh_sentences(x, 1));
    }
    push("<tool_call>\n");
    for (uint32_t round = 0; round < 6; ++round)
      for (const std::string& s : stuck) push("{\"note\": \"" + s + "\"}\n");
    push("</tool_call>");
    CHECK_EQ(push.fired.after, 0U);
  }
  {
    // The model's own close of the reasoning starts the count again.
    LoopGuard g = text_guard(true, -1, true);
    TextPush push{g};
    for (uint32_t i = 0; i < 2; ++i)
      for (const std::string& s : stuck) push(s + " ");
    push("</think>\n\n");
    for (const std::string& s : stuck) push(s + " ");
    CHECK_EQ(push.fired.after, 0U);
  }
  std::printf("sentences: not in a fenced block of the reasoning, not in the answer or a tool call\n");
}

// ---- the server over a scripted engine ---------------------------------------------------------------------------

uint32_t piece(MockTok& t, const std::string& text) { return t.raw(text, text.size())[0]; }

std::vector<uint32_t> cycle(MockTok& t, uint32_t p, const std::string& tag) {
  std::vector<uint32_t> out;
  for (uint32_t i = 0; i < p; ++i) out.push_back(piece(t, tag + std::to_string(i) + " "));
  return out;
}
std::vector<uint32_t> repeat(const std::vector<uint32_t>& c, uint32_t reps) {
  std::vector<uint32_t> out;
  for (uint32_t r = 0; r < reps; ++r) out.insert(out.end(), c.begin(), c.end());
  return out;
}
std::vector<uint32_t> cat(std::vector<uint32_t> a, const std::vector<uint32_t>& b) {
  a.insert(a.end(), b.begin(), b.end());
  return a;
}

server::Options options(bool guard = true, int64_t budget = -1) {
  server::Options o;
  o.host = "127.0.0.1";
  o.port = 0;
  o.served_model = "mock-model";
  o.eos_ids = {248046};
  o.loop_guard = guard;
  o.reasoning_budget = budget;
  return o;
}

struct Reply {
  int status = 0;
  std::string reasoning, content, finish;
  std::vector<uint32_t> ids;
  std::string raw;
};

Reply read_reply(const httplib::Result& r, bool stream) {
  CHECK(r);
  Reply out;
  out.status = r->status;
  out.raw = r->body;
  if (!stream) {
    const json j = json::parse(r->body);
    const json& c = j.at("choices")[0];
    out.finish = c.at("finish_reason").get<std::string>();
    const json& m = c.at("message");
    if (m.contains("reasoning_content")) out.reasoning = m.at("reasoning_content").get<std::string>();
    if (m.contains("content") && m.at("content").is_string()) out.content = m.at("content").get<std::string>();
    if (c.contains("token_ids")) out.ids = c.at("token_ids").get<std::vector<uint32_t>>();
    return out;
  }
  size_t at = 0;
  while ((at = r->body.find("data: {", at)) != std::string::npos) {
    const size_t end = r->body.find("\n\n", at);
    const json j = json::parse(r->body.substr(at + 6, end - at - 6));
    at = end;
    if (!j.contains("choices") || j.at("choices").empty()) continue;
    const json& c = j.at("choices")[0];
    if (c.contains("finish_reason") && c.at("finish_reason").is_string()) out.finish = c.at("finish_reason").get<std::string>();
    if (!c.contains("delta")) continue;
    const json& d = c.at("delta");
    if (d.contains("reasoning_content")) out.reasoning += d.at("reasoning_content").get<std::string>();
    if (d.contains("content") && d.at("content").is_string()) out.content += d.at("content").get<std::string>();
  }
  return out;
}

Reply chat(server::Server& s, json extra = json::object(), bool stream = false, uint32_t max_tokens = 400) {
  json body = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", "hi there"}}})},
               {"max_tokens", max_tokens}, {"return_token_ids", true}, {"stream", stream}};
  for (auto it = extra.begin(); it != extra.end(); ++it) body[it.key()] = it.value();
  httplib::Client client("127.0.0.1", s.bound_port());
  client.set_read_timeout(60);
  return read_reply(client.Post("/v1/chat/completions", body.dump(), "application/json"), stream);
}

struct Serial {
  Serial(server::Options o, bool think_tag, uint32_t mtp = 0)
      : server({tok, tmpl, engine.with_mtp(mtp)}, std::move(o), &slots) {
    tmpl.think_tag = think_tag;
    CHECK(server.start());
  }
  ~Serial() { server.stop(); }
  MockTok tok;
  MockTemplate tmpl;
  MockEngine engine;
  EngineSlots slots{engine};
  server::Server server;
  std::vector<uint32_t> close() { return tok.encode("\n</think>\n\n"); }
};

// A loop in the reasoning: the close goes through ingest(), the answer follows, the response says so.
void loop_in_thinking(uint32_t mtp, bool stream) {
  Serial f(options(), /*think_tag=*/true, mtp);
  const std::vector<uint32_t> pre = cycle(f.tok, 5, "t"), c = cycle(f.tok, 16, "c"), answer = cycle(f.tok, 4, "answer");
  f.engine.script = cat(pre, repeat(c, 10));
  f.engine.after_ingest = answer;
  const Reply r = chat(f.server, json::object(), stream);
  CHECK_EQ(r.status, 200);
  CHECK_EQ(f.engine.ingested.size(), size_t(1));
  CHECK(f.engine.ingested[0] == f.close());
  if (!stream) CHECK(r.ids == cat(cat(cat(pre, repeat(c, 3)), f.close()), answer));   // the cut at the third cycle
  CHECK(r.finish == "stop");
  CHECK(r.reasoning.find("t0 ") != std::string::npos);
  CHECK(r.reasoning.find("</think>") == std::string::npos);
  CHECK(r.content.find("answer0 ") != std::string::npos);
  CHECK(r.content.find("c0 ") == std::string::npos);
  if (!mtp) CHECK_EQ(f.engine.pos(), uint32_t(f.engine.last_prompt.size() + f.engine.extra + answer.size()));
  std::printf("loop in the reasoning (%s%s): %zu ids written, the close ingested, the answer in content\n",
              mtp ? "bursts of 4" : "one id a step", stream ? ", streamed" : "", pre.size() + 3 * c.size());
}

void loop_in_answer(bool stream) {
  Serial f(options(), /*think_tag=*/false);
  const std::vector<uint32_t> pre = cycle(f.tok, 3, "p"), c = cycle(f.tok, 20, "c");
  f.engine.script = cat(pre, repeat(c, 10));
  const Reply r = chat(f.server, json::object(), stream);
  CHECK_EQ(r.status, 200);
  CHECK(r.finish == "length");
  CHECK(f.engine.ingested.empty());
  if (!stream) CHECK(r.ids == cat(pre, repeat(c, 3)));
  CHECK(r.content.find("c19 ") != std::string::npos);
  std::printf("loop in the answer%s: stopped with length after %zu ids of 203\n", stream ? " (streamed)" : "",
              pre.size() + 3 * c.size());
}

void untouched() {
  const auto check = [](const char* what, auto build, server::Options o, json extra = json::object(), bool think = false) {
    Serial f(std::move(o), think);
    const std::vector<uint32_t> script = build(f.tok);
    f.engine.script = script;
    const Reply r = chat(f.server, std::move(extra));
    CHECK_EQ(r.status, 200);
    CHECK(r.finish != "length");
    CHECK(r.ids == script);
    CHECK(f.engine.ingested.empty());
    std::printf("untouched: %s\n", what);
  };
  check("two cycles", [](MockTok& t) { return cat(cycle(t, 3, "p"), repeat(cycle(t, 16, "c"), 2)); }, options());
  check("a cycle of 15", [](MockTok& t) { return repeat(cycle(t, 15, "c"), 3); }, options());
  check("a cycle of 8, five times", [](MockTok& t) { return repeat(cycle(t, 8, "c"), 5); }, options());
  check("a tool call", [](MockTok& t) {
    return cat(cat(std::vector<uint32_t>{piece(t, "<tool_call>\n")}, repeat(cycle(t, 20, "c"), 4)),
               std::vector<uint32_t>{piece(t, "</tool_call>")});
  }, options());
  check("a code fence", [](MockTok& t) {
    return cat(cat(std::vector<uint32_t>{piece(t, "```py\n")}, repeat(cycle(t, 20, "c"), 4)),
               std::vector<uint32_t>{piece(t, "\n```\n")});
  }, options());
  check("--loop-guard off", [](MockTok& t) { return repeat(cycle(t, 20, "c"), 6); }, options(false));
}

// ignore_eos: the whole max_tokens is written (its finish is "length" either way: the ids tell).
void ignore_eos_runs_on() {
  Serial f(options(), false);
  f.engine.script = repeat(cycle(f.tok, 20, "c"), 10);
  const Reply r = chat(f.server, json{{"ignore_eos", true}}, false, 150);
  CHECK(r.finish == "length");
  CHECK_EQ(r.ids.size(), size_t(150));
  std::printf("ignore_eos: 150 of 150 ids written beside a 20-id cycle\n");
}

std::vector<uint32_t> thinking_script(MockTok& t, uint32_t n) {
  std::vector<uint32_t> out;
  for (uint32_t i = 0; i < n; ++i) out.push_back(piece(t, "think" + std::to_string(i) + " "));
  return out;
}

void budgets() {
  const auto run = [](server::Options o, json extra, uint32_t expect_thinking_ids, const char* what) {
    Serial f(std::move(o), true);
    const std::vector<uint32_t> script = thinking_script(f.tok, 40), answer = cycle(f.tok, 3, "answer");
    f.engine.script = script;
    f.engine.after_ingest = answer;
    const Reply r = chat(f.server, std::move(extra));
    CHECK_EQ(r.status, 200);
    CHECK_EQ(f.engine.ingested.size(), size_t(1));
    CHECK(f.engine.ingested[0] == f.close());
    std::vector<uint32_t> want(script.begin(), script.begin() + expect_thinking_ids);
    want = cat(cat(want, f.close()), answer);
    CHECK(r.ids == want);
    CHECK(r.content.find("answer0 ") != std::string::npos);
    CHECK(r.reasoning.find("think" + std::to_string(expect_thinking_ids) + " ") == std::string::npos);
    if (expect_thinking_ids > 0) CHECK(r.reasoning.find("think0 ") != std::string::npos);
    std::printf("budget: %s -> %u ids of reasoning, then the close\n", what, expect_thinking_ids);
  };
  run(options(), json{{"reasoning_budget_tokens", 5}}, 5, "reasoning_budget_tokens 5");
  run(options(), json{{"thinking_budget_tokens", 7}}, 7, "thinking_budget_tokens 7");
  run(options(), json{{"thinking_token_budget", 9}}, 9, "thinking_token_budget 9");
  run(options(true, 4), json::object(), 4, "the flag, 4");
  run(options(true, 4), json{{"reasoning_budget_tokens", 11}}, 11, "the request's 11 over the flag's 4");
  run(options(true, 4), json{{"reasoning_budget_tokens", -1}}, 4, "the request's -1: the flag's 4");
  run(options(true, 4), json{{"reasoning_budget_tokens", 0}}, 0, "the request's 0 over the flag's 4");
  run(options(), json{{"reasoning_budget_tokens", 0}}, 0, "0: the close before the first id");
  run(options(false), json{{"reasoning_budget_tokens", 6}}, 6, "a budget with --loop-guard off");
  run(options(), json{{"reasoning_budget_tokens", 6}, {"ignore_eos", true}, {"max_tokens", 13}}, 6, "a budget with ignore_eos");
  {
    Serial f(options(), true);   // the model closes inside its budget: nothing is written for it
    std::vector<uint32_t> script = thinking_script(f.tok, 3);
    script.push_back(piece(f.tok, "</think>"));
    const std::vector<uint32_t> answer = cycle(f.tok, 3, "answer");
    script = cat(script, answer);
    f.engine.script = script;
    const Reply r = chat(f.server, json{{"reasoning_budget_tokens", 10}});
    CHECK(f.engine.ingested.empty());
    CHECK(r.ids == script);
    CHECK(r.content.find("answer0 ") != std::string::npos);
  }
  {
    Serial f(options(), true);   // a budget below 0 is the client's error
    httplib::Client client("127.0.0.1", f.server.bound_port());
    const json body = {{"model", "mock-model"}, {"messages", json::array({{{"role", "user"}, {"content", "hi"}}})},
                       {"reasoning_budget_tokens", -2}};
    const auto r = client.Post("/v1/chat/completions", body.dump(), "application/json");
    CHECK(r);
    CHECK_EQ(r->status, 400);
  }
}

// A budget on a speculative engine: the burst's ids past the cut go back, the close takes their place.
void budget_in_a_burst() {
  std::string text;
  for (const uint32_t mtp : {0U, 3U}) {
    Serial f(options(), true, mtp);
    f.engine.bursts = {4, 2, 3};
    f.engine.script = thinking_script(f.tok, 40);
    f.engine.after_ingest = cycle(f.tok, 3, "answer");
    const Reply r = chat(f.server, json{{"reasoning_budget_tokens", 5}});
    CHECK_EQ(f.engine.ingested.size(), size_t(1));
    if (mtp) CHECK(!f.engine.truncations.empty());
    if (text.empty()) text = r.reasoning + "|" + r.content;
    CHECK(text == r.reasoning + "|" + r.content);
    if (!mtp) CHECK_EQ(f.engine.pos(), uint32_t(f.engine.last_prompt.size() + 5 + 4 + 3));
  }
  std::printf("budget in a burst: the same text and position as one id a step\n");
}

// The reasoning goes round five sentences while the drafts are kept whole, or not: an engine that says its pending id
// (sent with the round that made it) gets the cut at the same id, for the same reason, as one that cannot.
std::vector<uint32_t> stuck_script(MockTok& t) {
  uint64_t x = 7;
  std::string text = fresh_sentences(x, 60);
  const std::vector<std::string> stuck = {"Sending the request now. ", "But precision counts here a lot. ",
                                          "Right, final answer: read the summary file, then reply. ",
                                          "Wait, maybe I should double-check whether the cache is stale. ",
                                          "Hmm, I keep going around in circles, let me just send it. "};
  for (uint32_t round = 0; round < 20; ++round)
    for (uint32_t i = 0; i < 5; ++i) text += stuck[(i * (1 + round % 4) + round) % 5] + (i == round % 5 ? "Hmm. " : "");
  std::vector<uint32_t> out;
  for (size_t at = 0; at < text.size();) {
    size_t end = text.find_first_of(" \n", at);
    end = end == std::string::npos ? text.size() : std::min(text.find_first_not_of(" \n", end), text.size());
    out.push_back(piece(t, text.substr(at, end - at)));
    at = end;
  }
  return out;
}

void same_cut_sent_ahead() {
  std::set<size_t> cuts;
  for (const std::vector<uint32_t>& bursts : {std::vector<uint32_t>{4}, {1}, {4, 4, 4, 4, 4, 1}, {4, 3, 4, 4, 2}, {2, 4}}) {
    std::vector<uint32_t> ids[2];
    std::string text[2];
    for (const bool peek : {false, true}) {
      Serial f(options(), true, /*mtp=*/3);
      f.engine.peek = peek;
      f.engine.bursts = bursts;
      f.engine.script = stuck_script(f.tok);
      f.engine.after_ingest = cycle(f.tok, 3, "answer");
      const Reply r = chat(f.server, json::object(), false, 4000);
      CHECK_EQ(f.engine.ingested.size(), size_t(1));
      ids[peek] = r.ids;
      text[peek] = r.reasoning + "|" + r.content + "|" + r.finish;
    }
    CHECK(ids[0] == ids[1]);
    CHECK(text[0] == text[1]);
    cuts.insert(ids[0].size());
  }
  CHECK(cuts.size() > 1);   // the acceptance moves the cut
  std::printf("a loop in the reasoning cut at the same id with the ids sent ahead, at %zu places by the acceptance\n",
              cuts.size());
}

// ---- the server over the batched mock engine ----------------------------------------------------------------------

struct Batched {
  Batched(server::Options o, bool think_tag) : eng(2, 2048) {
    tmpl.think_tag = think_tag;
    server = std::make_unique<server::Server>(server::Deps{tok, tmpl, first}, std::move(o), &eng);
    CHECK(server->start());
  }
  ~Batched() { server->stop(); }
  MockTok tok;
  MockTemplate tmpl;
  MockEngine first;
  MockBatchEngine eng;
  std::unique_ptr<server::Server> server;
  std::vector<uint32_t> close() { return tok.encode("\n</think>\n\n"); }
  // The request whose prompt's first word is `key` writes `script` (then EOS).
  void script(const std::string& key, std::vector<uint32_t> ids) { eng.scripts[tok.id_of(key)] = std::move(ids); }
  size_t replays() const {
    size_t n = 0;
    for (const std::string& e : eng.events) n += e.starts_with("replay ") && e.ends_with(":4");
    return n;
  }
};

json prompt_of(const std::string& key, int n = 20) {
  std::string s = key + " ";
  for (int i = 0; i < n; ++i) s += "w" + std::to_string(i) + " ";
  return json{{"messages", json::array({{{"role", "user"}, {"content", s}}})}};
}

// The close takes the positions of 4 ids in the script (the engine consumes them whatever they are).
std::vector<uint32_t> pad(MockTok& t) { return cycle(t, 4, "pad"); }

void batched(bool spec, bool peek) {
  Batched f(options(), /*think_tag=*/true);
  if (spec) f.eng.spec = 3;
  f.eng.peek = peek;
  const std::vector<uint32_t> pre = cycle(f.tok, 5, "t"), c = cycle(f.tok, 16, "c"), answer = cycle(f.tok, 4, "answer");
  f.script("loop", cat(cat(cat(pre, repeat(c, 3)), pad(f.tok)), answer));
  const Reply r = chat(*f.server, prompt_of("loop"));
  CHECK_EQ(r.status, 200);
  CHECK(r.ids == cat(cat(cat(pre, repeat(c, 3)), f.close()), answer));
  CHECK(r.finish == "stop");
  CHECK(r.reasoning.find("t0 ") != std::string::npos);
  CHECK(r.reasoning.find("</think>") == std::string::npos);
  CHECK(r.content.find("answer0 ") != std::string::npos);
  CHECK_EQ(f.replays(), size_t(1));
  std::printf("batched%s%s: the close fed as a replay of 4 ids after %zu ids, the answer in content\n",
              spec ? " (speculative)" : "", peek ? ", ids sent ahead" : "", pre.size() + 3 * c.size());
}

void batched_answer_and_ignore_eos(bool peek) {
  Batched f(options(), /*think_tag=*/false);
  f.eng.peek = peek;
  const std::vector<uint32_t> pre = cycle(f.tok, 3, "p"), c = cycle(f.tok, 20, "c");
  f.script("loop", cat(pre, repeat(c, 10)));
  Reply r = chat(*f.server, prompt_of("loop"));
  CHECK(r.finish == "length");
  CHECK(r.ids == cat(pre, repeat(c, 3)));
  json body = prompt_of("loop");
  body["ignore_eos"] = true;
  r = chat(*f.server, body, false, 150);
  CHECK_EQ(r.ids.size(), size_t(150));
  std::printf("batched answer: stopped after %zu of 203 ids; with ignore_eos 150 of 150 written\n", pre.size() + 3 * c.size());
}

void batched_budget(bool peek) {
  Batched f(options(), true);
  f.eng.peek = peek;
  const std::vector<uint32_t> th = thinking_script(f.tok, 40), answer = cycle(f.tok, 3, "answer");
  f.script("five", cat(cat(std::vector<uint32_t>(th.begin(), th.begin() + 5), pad(f.tok)), answer));
  f.script("zero", cat(pad(f.tok), answer));
  json body = prompt_of("five");
  body["reasoning_budget_tokens"] = 5;
  Reply r = chat(*f.server, body);
  CHECK(r.ids == cat(cat(std::vector<uint32_t>(th.begin(), th.begin() + 5), f.close()), answer));
  CHECK(r.content.find("answer0 ") != std::string::npos);
  body = prompt_of("zero");
  body["reasoning_budget_tokens"] = 0;
  r = chat(*f.server, body);
  CHECK(r.ids == cat(f.close(), answer));
  CHECK(r.reasoning.empty());
  std::printf("batched budget: 5 ids then the close; 0: the close first\n");
}

// One request loops while another does not: the other's ids are what it writes alone.
void batched_neighbour() {
  const auto serve = [](bool together) {
    Batched f(options(), true);
    f.eng.step_us = 1000;
    const std::vector<uint32_t> pre = cycle(f.tok, 5, "t"), c = cycle(f.tok, 16, "c");
    f.script("loop", cat(cat(cat(pre, repeat(c, 3)), pad(f.tok)), cycle(f.tok, 4, "answer")));
    const std::vector<uint32_t> own = cycle(f.tok, 120, "n");   // the neighbour's own text: no loop in it
    f.script("other", own);
    std::thread looper;
    if (together) looper = std::thread([&] { (void)chat(*f.server, prompt_of("loop")); });
    json body = prompt_of("other");
    body["ignore_eos"] = true;   // its own: the guard is off for it, as for a bench
    const Reply r = chat(*f.server, body, false, 100);
    if (looper.joinable()) looper.join();
    CHECK(r.ids == std::vector<uint32_t>(own.begin(), own.begin() + 100));
    if (together) CHECK_EQ(f.replays(), size_t(1));
    return r.ids;
  };
  const std::vector<uint32_t> alone = serve(false), with_loop = serve(true);
  CHECK(alone == with_loop);
  std::printf("batched neighbour: its 100 ids are the same beside a request whose reasoning was closed\n");
}

}  // namespace

int main() {
  detector();
  sentences();
  loop_in_thinking(0, false);
  loop_in_thinking(0, true);
  loop_in_thinking(3, false);
  loop_in_answer(false);
  loop_in_answer(true);
  untouched();
  ignore_eos_runs_on();
  budgets();
  budget_in_a_burst();
  same_cut_sent_ahead();
  for (const bool peek : {false, true}) {
    batched(false, peek);
    batched(true, peek);
    batched_answer_and_ignore_eos(peek);
    batched_budget(peek);
  }
  batched_neighbour();
  std::printf("loop_guard_test: ok\n");
  return 0;
}
