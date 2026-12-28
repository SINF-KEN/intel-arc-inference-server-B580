#pragma once

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstring>
#include <functional>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "common/beside_wait.h"
#include "runtime/prefill_chunks.h"
#include "server/batch_engine.h"
#include "server/deps.h"

struct MockTok : server::TokIface {
  std::vector<std::string> vocab;
  std::map<std::string, uint32_t> index;
  // the scheduler path encodes on HTTP threads while the tick thread streams pieces.
  std::recursive_mutex mu;

  uint32_t id_of(const std::string& word) {
    std::lock_guard<std::recursive_mutex> lock(mu);
    if (word == "<|im_end|>") return 248046;
    const auto it = index.find(word);
    if (it != index.end()) return it->second;
    const uint32_t id = 1000 + static_cast<uint32_t>(vocab.size());
    vocab.push_back(word);
    index[word] = id;
    return id;
  }

  std::vector<uint32_t> encode(std::string_view text) override {
    std::lock_guard<std::recursive_mutex> lock(mu);
    std::vector<uint32_t> out;
    std::string word;
    for (char c : text) {
      if (c == ' ' || c == '\n') {
        if (!word.empty()) out.push_back(id_of(word));
        word.clear();
        if (c == '\n') out.push_back(id_of("\n"));
      } else {
        word += c;
      }
    }
    if (!word.empty()) out.push_back(id_of(word));
    return out;
  }

  // Raw pieces decode byte-exact (no trailing space): scripted generated text.
  std::map<uint32_t, std::string> raw_pieces;
  std::vector<uint32_t> raw(const std::string& text, size_t piece_bytes) {
    std::vector<uint32_t> out;
    for (size_t at = 0; at < text.size(); at += piece_bytes) {
      const uint32_t id = 200000 + static_cast<uint32_t>(raw_pieces.size());
      raw_pieces[id] = text.substr(at, piece_bytes);
      out.push_back(id);
    }
    return out;
  }

  std::string piece(uint32_t id) {
    std::lock_guard<std::recursive_mutex> lock(mu);
    if (id == 248046) return "<|im_end|>";
    const auto raw_it = raw_pieces.find(id);
    if (raw_it != raw_pieces.end()) return raw_it->second;
    const std::string& word = vocab.at(id - 1000);
    return word == "\n" ? "\n" : word + " ";
  }

  std::string decode(const std::vector<uint32_t>& ids) override {
    std::string text;
    for (uint32_t id : ids) text += piece(id);
    return text;
  }

  struct Streamer : server::StreamerIface {
    explicit Streamer(MockTok& tokenizer) : tokenizer(tokenizer) {}
    std::string push(uint32_t id) override { return tokenizer.piece(id); }
    std::string flush() override { return ""; }
    MockTok& tokenizer;
  };

  std::unique_ptr<server::StreamerIface> streamer() override {
    return std::make_unique<Streamer>(*this);
  }

  uint32_t vocab_used() override { return 248077; }
};

struct MockTemplate : server::TemplateIface {
  bool think_tag = false;  // end a thinking prompt in "<think>\n" as the real template does
  // ChatML turns, the tools in the system turn before the system text, each marker a word of its own (one MockTok id)
  bool chatml = false;
  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools, bool think) override {
    std::string text;
    if (chatml) {
      const auto turn = [&text](const std::string& role, const std::string& body) {
        text += "<|im_start|> " + role + " \n " + body + " <|im_end|> \n ";
      };
      const auto said = [&messages](size_t i) { return messages[i].at("content").get<std::string>(); };
      const bool system = !messages.empty() && messages[0].at("role") == "system";
      if (system || !tools.empty())
        turn("system", (tools.empty() ? std::string() : tools.dump() + " \n ") + (system ? said(0) : std::string()));
      for (size_t i = system ? 1 : 0; i < messages.size(); ++i)
        turn(messages[i].at("role").get<std::string>(), said(i));
      return text + "<|im_start|> assistant \n" + (think ? " <think> \n" : "");
    }
    for (const auto& message : messages) {
      text += message.at("role").get<std::string>() + ": " +
              message.at("content").get<std::string>() + "\n";
    }
    if (think_tag && think) return text + "assistant:\n<think>\n";
    return text + (think ? "assistant(think): " : "assistant: ");
  }
};

struct MockEngine : server::EngineIface {
  std::vector<uint32_t> script;
  size_t at = 0;
  int step_ms = 0;
  std::vector<uint32_t> last_prompt;
  std::vector<std::chrono::steady_clock::time_point> step_times;
  std::atomic<int> active{0};
  std::atomic<int> max_active{0};

  size_t load_resets = 0;   // reset_to_load calls
  void reset() override {
    at = 0;
    extra = 0;
  }
  void reset_to_load() override {
    ++load_resets;
    reset();
  }
  void prefill(const std::vector<uint32_t>& ids) override {
    last_prompt = ids;
    ring = ids;   // mock drafter: the prompt's positions projected at prefill
  }
  std::shared_ptr<const runtime::PromptMedia> media;   // set_media's, kept to be read
  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { media = std::move(m); }

  uint32_t step(const server::Sampling& s) override {
    sample_first(s);
    const int now_active = ++active;
    max_active = std::max(max_active.load(), now_active);
    if (step_ms != 0) std::this_thread::sleep_for(std::chrono::milliseconds(step_ms));
    step_times.push_back(std::chrono::steady_clock::now());
    const uint32_t id = at < script.size() ? script[at++] : 248046;
    --active;
    return id;
  }

  uint32_t max_len() override { return 1024; }
  uint32_t pos() override { return static_cast<uint32_t>(last_prompt.size() + extra + at); }
  // ids the server wrote itself (the guard's close of the reasoning) through ingest(): recorded per call, counted in
  // pos(); with `after_ingest` set the script goes on with it from there (the model's answer to the close).
  size_t extra = 0;
  std::vector<std::vector<uint32_t>> ingested;
  std::vector<uint32_t> after_ingest;
  void ingest(const std::vector<uint32_t>& ids) override {
    ingested.push_back(ids);
    if (!after_ingest.empty()) {
      extra += at;
      script = after_ingest;
      at = 0;
    }
    extra += ids.size();
  }
  // redraws_banned: a banned pending id (the script's next) becomes `masked_alt`, the masked argmax the test names;
  // `redrawn` counts the ids replaced
  bool redraws = false;
  uint32_t masked_alt = 0;
  size_t redrawn = 0;
  bool redraws_banned() override { return redraws; }
  void redraw_banned(const server::Sampling& m) override {
    if (!m.banning() || at >= script.size() || std::find(m.banned->begin(), m.banned->end(), script[at]) == m.banned->end())
      return;
    script[at] = masked_alt;
    ++redrawn;
  }
  // the pending id is the script's next id; `peek` false is an engine that cannot say (the server's older
  // path: the first id comes back from the first decode call).
  bool peek = true;
  std::optional<uint32_t> pending_id(const server::Sampling& s) override {
    if (!peek) return std::nullopt;
    sample_first(s);
    return target(at);
  }
  // A sampled request's first id is drawn, not the prompt's argmax: with `sampled_script` set, a request that samples
  // generates it instead of `script`, from its first id on (pending_id or the first step, whichever comes first).
  std::vector<uint32_t> sampled_script;
  void sample_first(const server::Sampling& s) {
    if (at == 0 && !s.greedy && !sampled_script.empty()) script = sampled_script;
  }

  // a scripted speculative engine. With mtp > 0, step_many(s, k)
  // returns the next `bursts[i % bursts.size()]` ids of the script (clamped to
  // 1..k + 1: the burst is how many drafts the "head" would get right), and
  // truncate_to() rewinds `at`; every truncation and every requested k is recorded.
  uint32_t mtp = 0;
  MockEngine& with_mtp(uint32_t k) {   // for a member initializer: a server reads mtp_k() as it starts
    mtp = k;
    return *this;
  }
  std::vector<uint32_t> bursts{4};
  size_t burst_calls = 0;
  std::vector<uint32_t> truncations;
  std::vector<uint32_t> ks;
  uint32_t mtp_k() override { return mtp; }
  std::vector<uint32_t> step_many(const server::Sampling& s, uint32_t k) override {
    if (k > mtp) throw std::logic_error("mock: step_many past mtp_k()");
    ks.push_back(k);
    uint32_t n = bursts[burst_calls++ % bursts.size()];
    n = std::max<uint32_t>(1, std::min<uint32_t>(n, k + 1));
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < n; ++i) out.push_back(step(s));
    ring.insert(ring.end(), out.begin(), out.end());   // mock drafter: the commit's projection
    return out;
  }
  void truncate_to(uint32_t p) override {
    truncations.push_back(p);
    at = p - last_prompt.size() - extra;
    if (ring.size() > p) ring.resize(p);
  }

  // a greedy target that verifies external drafts. The script is the target's
  // output (EOS past its end); step_drafts() hands the proposer the pending id script[at],
  // keeps the drafts while they equal the script's next ids (at most lookup_k), and returns
  // the pending id and the kept drafts by step() calls, as a verify would. Every pending id
  // handed out and every proposal (clamped to lookup_k) is recorded.
  uint32_t lookup_k = 0;
  std::vector<uint32_t> pendings;
  std::vector<std::vector<uint32_t>> proposals;
  uint32_t target(size_t i) const { return i < script.size() ? script[i] : 248046; }
  uint32_t verify_k() override { return lookup_k; }
  std::vector<uint32_t> step_drafts(const server::Sampling& s, const Proposer& propose) override {
    if (lookup_k == 0) throw std::logic_error("mock: step_drafts with lookup_k 0");
    pendings.push_back(target(at));
    std::vector<uint32_t> d = propose(target(at));
    if (d.size() > lookup_k) throw std::logic_error("mock: more drafts than verify_k()");
    proposals.push_back(d);
    size_t j = 0;
    while (j < d.size() && d[j] == target(at + 1 + j)) ++j;
    std::vector<uint32_t> out;
    for (size_t i = 0; i <= j; ++i) out.push_back(step(s));
    return out;
  }

  // a DFlash engine with lookup inside it (window > 0, mtp > 0). step_drafts_or_many() hands the proposer
  // the pending id; drafts are kept while they equal the script (at most mtp), as step_drafts() keeps them; no drafts
  // is step_many(s, k) (the scripted DFlash burst). The drafter's "ring" is every position the engine committed - the
  // prompt at prefill, then each iteration's kept ids, whichever proposer drafted them (EngineAdapter's commit runs
  // the projection either way) - and truncate_to() takes positions back off it. pendings / proposals record every
  // iteration (an empty proposal = a DFlash iteration).
  uint32_t window = 0;
  std::vector<uint32_t> ring;
  size_t lookup_iterations = 0, dflash_iterations = 0;
  uint32_t dflash_window() override { return window; }
  std::vector<uint32_t> step_drafts_or_many(const server::Sampling& s, uint32_t k, const Proposer& propose) override {
    if (window == 0 || mtp == 0) throw std::logic_error("mock: step_drafts_or_many without a drafter");
    return drafts_or(s, propose, [&] { return step_many(s, k); });   // step_many projects its own burst
  }

  // an MTP engine with lookup inside it (mtp > 0, mtp_lookup_on). step_drafts_or_chosen() is
  // step_drafts_or_many()'s iteration whose own iteration (counted in dflash_iterations) is step_chosen(s, k, choose)
  // when `choose` is set, step_many(s, k) otherwise. With `chooses` the engine reports the head's probabilities:
  // step_chosen asks choose(j, 0.9) after each scripted draft (up to k) and returns step_many at the K it answered.
  bool mtp_lookup_on = false, chooses = false;
  size_t chosen_iterations = 0;
  // The engine's bar and prices for lookup inside MTP: the match that enters lookup (0: the policy's own), the head's
  // round and a lookup verify in plain steps (0: unpriced).
  uint32_t first_match = 0;
  double head_price = 0, verify_price = 0;
  void lookup_policy(server::LookupInDFlashOptions& o) override {
    if (first_match != 0) o.first_match = first_match;
  }
  double round_cost(uint32_t, uint32_t) override { return head_price; }
  double verify_cost(uint32_t, uint32_t) override { return verify_price; }
  bool mtp_lookup() override { return mtp_lookup_on; }
  bool chooses_drafts() override { return chooses; }
  std::vector<uint32_t> step_chosen(const server::Sampling& s, uint32_t k, const DraftChoice& choose) override {
    if (!chooses) throw std::logic_error("mock: step_chosen without chooses");
    ++chosen_iterations;
    int v = -1;
    uint32_t j = 0;
    while (v < 0 && j < k) v = choose(++j, 0.9f);
    return step_many(s, v < 0 ? j : static_cast<uint32_t>(v));
  }
  std::vector<uint32_t> step_drafts_or_chosen(const server::Sampling& s, uint32_t k, const Proposer& propose,
                                              const DraftChoice& choose) override {
    if (!mtp_lookup_on || mtp == 0) throw std::logic_error("mock: step_drafts_or_chosen without the MTP head");
    return drafts_or(s, propose, [&] { return choose ? step_chosen(s, k, choose) : step_many(s, k); });
  }

  // The lookup-inside iteration: the proposer's drafts kept while they equal the script, or the engine's own.
  template <class Own>
  std::vector<uint32_t> drafts_or(const server::Sampling& s, const Proposer& propose, Own own) {
    pendings.push_back(target(at));
    const std::vector<uint32_t> d = propose(target(at));
    if (d.size() > mtp) throw std::logic_error("mock: more lookup drafts than mtp_k()");
    proposals.push_back(d);
    std::vector<uint32_t> out;
    if (d.empty()) {
      ++dflash_iterations;
      out = own();
    } else {
      ++lookup_iterations;
      size_t j = 0;
      while (j < d.size() && d[j] == target(at + 1 + j)) ++j;
      for (size_t i = 0; i <= j; ++i) out.push_back(step(s));
      if (project_lookup) ring.insert(ring.end(), out.begin(), out.end());   // the projection kept in lookup
    }
    returned.push_back(out.size());
    return out;
  }
  std::vector<size_t> returned;   // ids each step_drafts_or_many() returned
  bool project_lookup = true;   // false: a mutant whose lookup iterations skip the drafter's projection
};

// an engine with a real session for the prefix cache tests. The state is
// a hash of every id consumed so far, the KV cache is the ids per position, and the next
// id is a function of BOTH (the state and a hash over KV [0, pos)), so a wrong state or a
// stale KV position after a restore generates different ids. It follows runtime::Engine's
// protocol: prefill leaves the first generated id pending, step() returns the pending id
// and consumes it (its KV is written, pos advances).
// What a mock engine writes for `id` at position p of a request with images (set_media): an image token its feature
// row's first value, a token off the plain positions (p, p, p) its positions mixed in - so a wrong row, position or
// shift changes what it writes, and so what it generates. Without images: the id.
constexpr uint32_t kMockHidden = 8;   // the feature rows' width
inline uint32_t media_value(const runtime::PromptMedia* m, uint32_t p, uint32_t id) {
  if (!m) return id;
  uint32_t v = id;
  for (const runtime::PromptMedia::Rows& r : m->rows)
    if (p >= r.at && p < r.at + r.bf16.size() / kMockHidden) v = 0x40000000u | r.bf16[size_t(p - r.at) * kMockHidden];
  const uint32_t q = uint32_t(int64_t(p) + m->shift);
  const std::array<uint32_t, 3> at = p < m->pos.size() ? m->pos[p] : std::array<uint32_t, 3>{q, q, q};
  if (at != std::array<uint32_t, 3>{p, p, p}) v ^= (at[0] * 0x9E3779B1u) ^ (at[1] * 0x85EBCA77u) ^ (at[2] * 0xC2B2AE3Du);
  return v;
}

struct StateMockEngine : server::EngineIface {
  uint32_t blk = 4;
  // restore_grid(); above 1 the prompt pass mixes each id's place in its call's grid into the state (as the gated
  // delta rule's 64-position sub-chunks, counted from the call's first id, round), so a prefill that continues a
  // restore off the grid computes another state than a cold run
  uint32_t grid = 1;
  uint32_t maxlen = 1024;
  std::vector<uint32_t> words;   // what it generates: ids the MockTok knows
  uint32_t bad_id = 0xFFFFFFFFu; // prefill throws when it meets it (after writing the ids before)
  std::vector<uint32_t> kv = std::vector<uint32_t>(1024, 0);
  uint64_t state = 0;
  size_t state_extra = 0;   // bytes a saved state takes beside `state` (the engines' are as large as thousands of rows)
  uint32_t p = 0, cur = 0;
  uint64_t rng = 0;
  size_t prefilled = 0, ingested = 0, resets = 0, state_loads = 0, kv_loaded = 0;
  std::shared_ptr<const runtime::PromptMedia> media;   // set_media's (reset() keeps it)
  std::shared_ptr<const runtime::PromptMedia> seen;    // the last set_media's that was not null
  size_t media_sets = 0;
  // The numbers of the calls (prefill, step, ingest; from 1) whose second card came too late: the call writes wrong
  // rows and throws; the state is then lost until a reset or a restore.
  std::set<uint32_t> late_calls;
  uint32_t calls = 0;
  bool lost = false;
  bool state_lost() override { return lost; }
  bool late_call() {
    if (lost) throw std::logic_error("mock: a call on a lost state");
    if (!late_calls.contains(++calls)) return false;
    state = ~state;
    return lost = true;
  }
  static void throw_late() { throw std::runtime_error("mock: card 0 waited for card 1's part"); }
  // called inside prefill() after each id is written (a test's slow or paused prompt pass)
  std::function<void(uint32_t pos)> on_prefill_id;

  static uint64_t mix(uint64_t h, uint64_t v) {
    h ^= v + 0x9E3779B97F4A7C15ull + (h << 6) + (h >> 2);
    return h * 0xBF58476D1CE4E5B9ull;
  }
  uint32_t next() const {
    uint64_t h = state;
    for (uint32_t i = 0; i < p; ++i) h = mix(h, kv[i]);
    return words[h % words.size()];
  }
  void consume(uint32_t id) {
    if (p >= maxlen) throw std::runtime_error("mock: past max_len");
    const uint32_t v = media_value(media.get(), p, id);
    kv[p++] = v;
    state = mix(state, v);
  }

  void reset() override {
    ++resets;
    std::fill(kv.begin(), kv.end(), 0);
    state = 0;
    p = 0;
    cur = 0;
    lost = false;
  }
  void prefill(const std::vector<uint32_t>& ids) override {
    if (ids.empty()) throw std::runtime_error("mock: empty prefill");
    const bool too_late = late_call();
    const uint32_t start = p;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == bad_id) throw std::runtime_error("mock: id out of vocabulary");
      consume(ids[i]);
      if (grid > 1) state = mix(state, (p - 1 - start) % grid);
      ++prefilled;
      if (on_prefill_id) on_prefill_id(p);
    }
    cur = next();
    if (too_late) throw_late();
  }
  uint32_t step(const server::Sampling& s) override {
    if (late_call()) throw_late();
    const uint32_t id = cur;
    consume(id);
    cur = next();
    if (!s.greedy) {   // "sampling": a different pick than the argmax, seeded
      if (rng == 0) rng = s.has_seed ? s.seed + 1 : 12345;
      rng = mix(rng, 7);
      cur = words[(rng >> 7) % words.size()];
    }
    return id;
  }
  uint32_t max_len() override { return maxlen; }
  uint32_t pos() override { return p; }
  std::optional<uint32_t> pending_id(const server::Sampling&) override { return cur; }   // what step() returns next

  uint32_t block() override { return blk; }
  uint32_t restore_grid() override { return grid; }
  size_t state_bytes() override { return sizeof state + state_extra; }
  size_t kv_bytes(uint32_t n) override { return size_t(n) * sizeof(uint32_t); }
  void save_state(void* host) override { std::memcpy(host, &state, sizeof state); }
  void load_state(const void* host, uint32_t at) override {
    std::memcpy(&state, host, sizeof state);
    p = at;
    lost = false;
    ++state_loads;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override {
    std::memcpy(host, kv.data() + b, size_t(e - b) * 4);
  }
  void load_kv(uint32_t b, uint32_t e, const void* host) override {
    std::memcpy(kv.data() + b, host, size_t(e - b) * 4);
    kv_loaded += e - b;
  }
  // The prompt's head image: the id its last row gave, the first generated one.
  bool heads = false;
  size_t head_bytes() override { return heads ? sizeof cur : 0; }
  void save_head(void* host) override { std::memcpy(host, &cur, sizeof cur); }
  void load_head(const void* host) override { std::memcpy(&cur, host, sizeof cur); }
  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override {
    if (m) seen = m;
    media = std::move(m);
    ++media_sets;
  }
  void ingest(const std::vector<uint32_t>& ids) override {
    if (late_call()) throw_late();
    for (uint32_t id : ids) {
      if (id == bad_id) throw std::runtime_error("mock: id out of vocabulary");
      consume(id);
      ++ingested;
    }
    cur = next();
  }
};

// StateMockEngine with a DFlash-like drafter ring - `window` slots, slot p % window holding position p's
// "projection" (a hash of the ids up to and including p, as the real projection is a function of position p's taps).
// It fills the ring as runtime::Engine does: a prefill call projects only the positions inside the window of the
// call's end (so a mid-call block end's snapshot may hold unprojected positions), every decode step and ingested id
// projects its own position, reset() zeroes it. With `ring_in_state` (the engine's form) save_state / load_state
// carry the ring after the target's state; without it (the mutant) a restore leaves the ring as it was.
struct DrafterMockEngine : StateMockEngine {
  uint32_t window = 4;
  bool ring_in_state = true;
  uint64_t key = 0xD1AF7E2;
  std::vector<uint64_t> ring = std::vector<uint64_t>(4, 0);

  uint64_t projection(uint32_t at) const {
    uint64_t h = 0x51ED27;
    for (uint32_t i = 0; i <= at; ++i) h = mix(h, kv[i]);
    return h;
  }
  void project(uint32_t at) { ring[at % window] = projection(at); }

  void reset() override {
    StateMockEngine::reset();
    ring.assign(window, 0);
  }
  void prefill(const std::vector<uint32_t>& ids) override {
    if (ids.empty()) throw std::runtime_error("mock: empty prefill");
    const uint32_t base = p, end = p + uint32_t(ids.size());
    const uint32_t from = end > window ? std::max(base, end - window) : base;
    for (size_t i = 0; i < ids.size(); ++i) {
      if (ids[i] == bad_id) throw std::runtime_error("mock: id out of vocabulary");
      consume(ids[i]);
      ++prefilled;
      if (p - 1 >= from) project(p - 1);
      const bool last = i + 1 == ids.size();
      if (last) cur = next();
    }
  }
  uint32_t step(const server::Sampling& s) override {
    const uint32_t id = StateMockEngine::step(s);
    project(p - 1);
    return id;
  }
  void ingest(const std::vector<uint32_t>& ids) override {
    for (uint32_t id : ids) {
      if (id == bad_id) throw std::runtime_error("mock: id out of vocabulary");
      consume(id);
      project(p - 1);
      ++ingested;
    }
    cur = next();
  }
  uint64_t drafter_key() override { return key; }
  size_t state_bytes() override { return sizeof(uint64_t) + (ring_in_state ? window * sizeof(uint64_t) : 0); }
  void save_state(void* host) override {
    StateMockEngine::save_state(host);
    if (ring_in_state) std::memcpy(static_cast<uint8_t*>(host) + 8, ring.data(), window * sizeof(uint64_t));
  }
  void load_state(const void* host, uint32_t at) override {
    StateMockEngine::load_state(host, at);
    if (ring_in_state) std::memcpy(ring.data(), static_cast<const uint8_t*>(host) + 8, window * sizeof(uint64_t));
  }
};

// a batched engine with `n_slots` independent sessions, each a
// StateMockEngine: the next id is a function of the slot's state hash AND its KV ids, so a
// wrong restore or a row mixed up with another slot's generates different ids. Sampled rows
// draw from the row's own generator only. `clock` counts cost in mock ticks: a decode step
// costs `step_cost` whatever its row count (decode is bandwidth-bound), a
// prefill call costs `prefill_fixed` + its ids / `prefill_rate` + `prefill_run` for every chunk behind the first;
// `step_costs`, where set, holds a step's cost by its rows (1 at [0]). `events` logs the calls for ordering checks.
//
// with `spec` > 0 it is a speculative batched engine with a DFlash-like drafter: one ring per slot
// (`window` slots, filled as runtime::Engine fills its drafter's: a prefill chunk projects the positions inside the
// window of its end, every consumed decode id its own position; reset() zeroes it), carried by the slot's
// save_state / load_state and keyed by drafter_key(). step_spec drafts for a row from ITS slot's ring alone: with a
// ring that holds the true projections of the window before the anchor n, draft j >= 2 is wrong when
// mix(hash(the ring), n * 8 + j) % 4 == 0 (draft 1 always right); with any slot of that window wrong (a ring another
// session left, a cold one) every draft is wrong. So the acceptance a slot sees is a function of its own ring - a row
// that read another slot's ring, or a restore that left the ring behind, accepts differently. A right draft is the
// target's own next id (greedy: the argmax rule; sampled: the row's own draw, one per id exactly as step_batch
// draws), and the run stops at the first wrong one. `spec_log[slot]` records every iteration's (anchor, drafts kept).
// truncate_to rewinds the slot to any point of its last run (state, pending id and ring as they were there).
//
// `lens` (per-slot max_len, empty = maxlen everywhere); a replay chunk (Chunk::replay) consumes its ids
// as a prefill does but logs "replay"; `lookup` > 0 verifies drafts proposed outside (SpecRow::propose: the
// pending id, then each draft while it equals the target's next id, at most `lookup`; every proposal is logged in
// `proposals_of[slot]`); `cut` > 0 cuts every prefill call at the next multiple of `cut` (prefill_cut, absolute
// positions); `overlap` runs prefill_begin / prefill_ready / prefill_end, a chunk busy for `prefill_polls` polls
// (logged "begin" / "end s"); `fail_at[slot] = n` makes the
// slot's n-th step (or, with `fail_prefill`, its prefill) fail with a SlotsFailed naming that row only; `echo`
// makes the output a copy of the context `echo` positions back.
//
// `pool` > 0 makes the slots share that many KV pages of `blk` positions (the per-request cap is maxlen):
// take_pages hands them out (and makes a shared page about to be written private), reset gives back, load_kv takes,
// share_page maps another slot's page; every position a prefill, a step or load_kv writes must be on a
// page its slot holds and holds alone - a scheduler that steps before taking the page throws here.
struct MockBatchEngine : server::BatchEngineIface {
  struct Slot {
    std::vector<uint32_t> kv;
    uint64_t state = 0;
    uint32_t p = 0, cur = 0, prompt_end = 0;
    bool pending = false;
    std::vector<uint64_t> ring;
    std::shared_ptr<const runtime::PromptMedia> media;   // set_media's (reset keeps it)
    std::shared_ptr<const runtime::PromptMedia> seen;    // the last set_media's that was not null
    uint64_t snap_state = 0;   // the state at snap_at, copied by a chunk's snapshot point (Chunk::snap)
    uint32_t snap_at = 0;
    bool snap_view = false;
    std::map<uint32_t, uint64_t> snap_states;
  };
  explicit MockBatchEngine(uint32_t n_slots = 4, uint32_t len = 1024) : maxlen(len) {
    slot.resize(n_slots);
    for (auto& s : slot) {
      s.kv.assign(maxlen, 0);
      s.ring.assign(window, 0);
    }
    for (uint32_t i = 0; i < 24; ++i) words.push_back(1000 + i);
  }
  uint32_t maxlen;
  uint32_t blk = 4;
  std::vector<Slot> slot;
  std::vector<uint32_t> words;
  uint32_t eos = 248046;
  // A session whose first id is `key` generates EOS as its n-th generated id (n >= 1).
  std::map<uint32_t, uint32_t> eos_at;
  // A session whose second id is the key generates these ids (its forced ids, a replay chunk of several ids, take
  // positions of their own), then EOS.
  std::map<uint32_t, std::vector<uint32_t>> scripts;
  uint32_t bad_id = 0xFFFFFFFFu;   // prefill throws when it meets it
  double clock = 0, step_cost = 1, prefill_rate = 32;
  double prefill_fixed = 0;        // a prefill call's own cost beside its ids' (a pass's launches)
  double prefill_run = 0;
  std::function<double(uint32_t rows, size_t chunks)> prefill_cost;   // where set, a prefill call's whole cost
  std::vector<double> step_costs;
  int step_us = 0;                 // wall-clock sleep per step (threaded tests)
  std::vector<std::string> events;
  std::atomic<uint64_t> steps{0};
  // the speculative mode (see above).
  uint32_t spec = 0;
  static constexpr uint32_t window = 4;
  uint64_t dkey = 0xD1AF7E2;
  bool ring_in_state = true;             // false: DFlash's snapshot (the ring stays as it was) - the mutant
  std::vector<std::vector<Slot>> runs;   // per slot: the slot after each id of its last run
  std::map<uint32_t, std::vector<std::pair<uint32_t, uint32_t>>> spec_log;   // per slot: (anchor pos, kept)
  std::vector<uint32_t> truncations;     // every truncate_to's pos
  // an engine that commits a step's runs together (Inkling's): a snapshot commits every slot's last run, which no
  // truncate_to can shorten after
  bool commit_together = false;
  // snapshot copies that run on beside the engine's next work (snap_beside): taken only when they are waited for, from the
  // slot as it is then, so a call that changed it first without waiting shows in the stored bytes. The next prompt call or
  // step of the slot waits for its state's copy alone; the rows' run on until somebody waits, or
  // asks the copy_asks-th time
  static inline bool besides = false;   // every engine built from here on has them
  // the prompt pass rounds its own way: a row it wrote leaves another state than the decode step's row of the same id
  static inline bool pass_rounds = false;
  bool has_beside = besides, beside = false;
  struct Copy {
    uint32_t slot;
    bool state;   // the live state: the next call rewrites it
    std::function<void()> take;
  };
  std::vector<Copy> copies;
  uint32_t asked = 0, copy_asks = 3;   // snap_beside_done calls since copies were last taken
  std::mutex copies_mu;   // under cli::ReplicaEngine the wait comes from the scheduler's thread while the card steps
  size_t steps_beside = 0;               // steps that ran while copies did
  bool snap_beside(bool on) override {
    beside = has_beside && on;
    return has_beside;
  }
  bool stuck_copies = false;             // the wait gives up on the copies, which still land later
  void snap_beside_wait() override {
    const std::lock_guard lock(copies_mu);
    if (stuck_copies && !copies.empty()) throw std::runtime_error("mock: the copies did not end");
    take_copies();
  }
  bool snap_beside_done() override {
    const std::lock_guard lock(copies_mu);
    if (!copies.empty() && ++asked < copy_asks) return false;
    take_copies();
    return true;
  }
  void take_copies() {   // under copies_mu
    asked = 0;
    for (const Copy& c : std::exchange(copies, {})) c.take();
  }
  bool copying() {
    const std::lock_guard lock(copies_mu);
    return !copies.empty();
  }
  void copied(uint32_t i, bool state, std::function<void()> copy) {
    if (!beside) return copy();
    const std::lock_guard lock(copies_mu);
    copies.push_back({i, state, std::move(copy)});
  }
  void saved(uint32_t i) {   // the engine's own wait before a call that changes slot i
    const std::lock_guard lock(copies_mu);
    if (std::ranges::any_of(copies, [i](const Copy& c) { return c.slot == i; })) take_copies();
  }
  void state_saved(uint32_t i) {   // before a prompt call or a step of slot i
    const std::lock_guard lock(copies_mu);
    std::erase_if(copies, [&](const Copy& c) {
      if (c.slot == i && c.state) c.take();
      return c.slot == i && c.state;
    });
  }

  static uint64_t projection(const Slot& s, uint32_t at) {
    uint64_t h = 0x51ED27;
    for (uint32_t i = 0; i <= at; ++i) h = StateMockEngine::mix(h, s.kv[i]);
    return h;
  }
  static void project(Slot& s, uint32_t at) { s.ring[at % window] = projection(s, at); }
  static bool ring_true(const Slot& s, uint32_t n) {
    for (uint32_t q = n > window ? n - window : 0; q < n; ++q)
      if (s.ring[q % window] != projection(s, q)) return false;
    return true;
  }
  static uint64_t ring_hash(const Slot& s) {
    uint64_t h = 0;
    for (uint64_t r : s.ring) h = StateMockEngine::mix(h, r);
    return h;
  }
  std::vector<Slot>& run_of(uint32_t i) {
    if (runs.size() < slot.size()) runs.resize(slot.size());
    return runs[i];
  }

  uint32_t next(const Slot& s) const {
    const uint32_t generated = s.p - s.prompt_end + 1;   // the pending id's index, 1-based
    const auto it = eos_at.find(s.kv[0]);
    if (it != eos_at.end() && generated == it->second) return eos;
    if (s.p > 1) {   // a scripted request: keyed by the prompt's second id, EOS past its end
      const auto sc = scripts.find(s.kv[1]);
      if (sc != scripts.end()) return generated <= sc->second.size() ? sc->second[generated - 1] : eos;
    }
    if (echo != 0 && s.p >= echo) return s.kv[s.p - echo];   // a predictable continuation
    uint64_t h = s.state;
    for (uint32_t i = 0; i < s.p; ++i) h = StateMockEngine::mix(h, s.kv[i]);
    return words[h % words.size()];
  }
  void consume(Slot& s, uint32_t id, bool pass = false) {
    if (s.p >= maxlen) throw std::runtime_error("mock: past max_len");
    if (pool != 0) {   // a write goes to a page the slot holds, and never into a shared one
      const std::vector<uint32_t>& t = tab[uint32_t(&s - slot.data())];
      if (s.p >= t.size() * blk) throw std::logic_error("mock: a position on no page");
      if (refs[t[s.p / blk]] > 1) throw std::logic_error("mock: a write into a shared page");
    }
    const uint32_t v = media_value(s.media.get(), s.p, id);
    s.kv[s.p++] = v;
    s.state = StateMockEngine::mix(s.state, pass && pass_rounds ? v ^ 0x40000000u : v);
  }
  static std::string ev(const std::string& what, uint32_t i, uint32_t at) {
    return what + " " + std::to_string(i) + " @" + std::to_string(at);
  }

  // Batching.
  std::vector<uint32_t> lens;
  uint32_t lookup = 0, cut = 0;
  uint32_t echo = 0;   // > 0: the next id repeats the one `echo` positions back (prompt lookup finds it)
  bool overlap = false, fail_prefill = false;
  std::map<uint32_t, uint32_t> fail_at;        // slot -> its failing step (1-based), counted in slot_steps
  std::map<uint32_t, uint32_t> slot_steps;
  std::map<uint32_t, std::vector<std::vector<uint32_t>>> proposals_of;
  bool fails(uint32_t i) {
    const auto it = fail_at.find(i);
    return it != fail_at.end() && ++slot_steps[i] == it->second;
  }
  uint32_t slot_max_len(uint32_t i) override { return lens.empty() ? maxlen : lens.at(i); }
  // `peek` - pending_id says the slot's pending id (off: the engine cannot, the scheduler's older order).
  // `sample_first` - the prompt's last chunk draws a sampled request's first id from its seed (first_draw), as
  // cli::SlotsEngine's prefill does.
  bool peek = false, sample_first = false;
  std::optional<uint32_t> pending_id(uint32_t i, const server::Sampling&) override {
    if (!peek || !slot.at(i).pending) return std::nullopt;
    return slot.at(i).cur;
  }
  uint32_t first_draw(const server::Sampling& s) const {
    std::mt19937_64 g(s.seed);
    return words[g() % words.size()];
  }
  uint32_t verify_k() override { return lookup; }
  uint32_t prefill_cut(uint32_t, uint32_t at, uint32_t remaining) override {
    uint32_t r = cut == 0 ? 0 : std::min(remaining, cut - at % cut);
    // `grid` > 1: also at the prompt's grid point (the engines' prefill_chunk_rows); `snaps`: the pass copies the state
    // at a chunk's snapshot point (Chunk::snap), save_state reads it under snap_view
    const uint64_t end = uint64_t(at) + remaining;
    if (const uint64_t g = runtime::prefill_grid_point(end); grid > 1 && at < g) {
      r = std::min<uint32_t>(r == 0 ? remaining : r, uint32_t(g - at));
      if (snaps) {
        if (const uint32_t sb = runtime::prefix_sub_block(blk, grid); sb != 0) {
          const uint64_t last_block = (end / blk) * blk;
          if (at < last_block) {
            if (last_block < g) r = std::min<uint32_t>(r == 0 ? remaining : r, uint32_t(last_block - at));
          } else {
            const uint64_t sub_next = (uint64_t(at) / sb + 1) * sb;
            if (sub_next < g) r = std::min<uint32_t>(r == 0 ? remaining : r, uint32_t(sub_next - at));
          }
        }
      }
    }
    return r;
  }
  uint32_t grid = 1;
  bool snaps = false;
  uint32_t restore_grid() override { return grid; }
  uint32_t staging_cap = 0;
  uint32_t staging_win = 0;
  bool pass_snaps() override { return snaps; }
  uint32_t snap_limit() override { return snaps ? Chunk::kMaxSnaps : 0; }
  uint32_t df_staging_cap() override { return staging_cap; }
  uint32_t df_window() override { return staging_win; }
  void snap_view(uint32_t i, bool on) override {
    if (on && slot.at(i).snap_at == 0) throw std::logic_error("mock: no snapshot point in the slot's last chunk");
    slot.at(i).snap_view = on;
  }
  bool sliced = false;
  uint32_t yield_slices = 0;   // number of mid-prefill yield callbacks invoked inside prefill()
  uint32_t yields_run = 0;
  bool in_yield = false;
  uint32_t yield_borrows = 0, yield_give_backs = 0;
  std::function<bool()> pf_yield;
  bool layer_sliced() override { return sliced; }
  void set_prefill_yield(std::function<bool()> fn) override { pf_yield = std::move(fn); }
  void snap_view_at(uint32_t i, uint32_t at) override {
    Slot& s = slot.at(i);
    if (at == 0) {
      s.snap_view = false;
      return;
    }
    const auto it = s.snap_states.find(at);
    if (it == s.snap_states.end()) throw std::logic_error("mock: no snapshot at " + std::to_string(at));
    s.snap_at = at;
    s.snap_state = it->second;
    s.snap_view = true;
  }
  bool overlaps_prefill() override { return overlap; }
  // the pass form (runtime::Engine::prefill_runs): a call's chunks are one pass of `pass` rows (0: no pass).
  uint32_t pass = 0, n_passes = 1;
  uint32_t pass_rows() override { return pass; }
  uint32_t passes() override { return n_passes; }
  double factor = server::kStallFixedFactor;   // stall_factor
  double stall_factor() override { return factor; }
  bool equal = false;   // equal_calls
  bool equal_calls() override { return equal; }
  uint32_t one_pass_rows = 0;   // one_pass: calls of up to so many rows
  bool one_pass(uint32_t rows) override { return rows <= one_pass_rows; }
  uint32_t min_pass = 0;   // min_pass_rows
  uint32_t min_pass_rows() override { return min_pass; }
  uint32_t beside_rows = 0;   // cut_rows
  uint32_t cut_rows() override { return beside_rows; }
  uint32_t next_cap = 0;            // set_pass_cap's, for the next prefill
  std::vector<uint32_t> pass_caps;  // each pass engine prefill call's
  void set_pass_cap(uint32_t, uint32_t rows) override { next_cap = rows; }
  // The overlap mode's card: prefill_begin writes each chunk at once ("begin", then its "prefill s:n") but the slot
  // stays busy for `prefill_polls` prefill_ready() calls, as a card still running it; prefill_end(slot) ("end s")
  // throws what that chunk threw. Steps of other slots run meanwhile.
  uint32_t prefill_polls = 0;
  std::map<uint32_t, uint32_t> busy;
  std::map<uint32_t, std::string> pf_error;
  void prefill_begin(const std::vector<Chunk>& chunks) override {
    events.push_back("begin");
    for (const Chunk& c : chunks) {
      if (busy.count(c.slot) != 0) throw std::logic_error("mock: slot " + std::to_string(c.slot) + " in flight");
      try {
        prefill({c});
      } catch (const server::SlotsFailed& f) {
        pf_error[c.slot] = f.errors.empty() ? f.what() : f.errors[0];
      } catch (const std::exception& e) {
        pf_error[c.slot] = e.what();
      }
      busy[c.slot] = prefill_polls;
    }
  }
  bool prefill_ready(uint32_t i) override {
    const auto it = busy.find(i);
    if (it == busy.end() || it->second == 0) return true;
    --it->second;
    return false;
  }
  void prefill_end(uint32_t i) override {
    busy.erase(i);
    events.push_back("end " + std::to_string(i));
    const auto it = pf_error.find(i);
    if (it == pf_error.end()) return;
    const std::string e = it->second;
    pf_error.erase(it);
    throw std::runtime_error(e);
  }

  // Pool.
  uint32_t pool = 0;
  // physical pages - each slot's table, a count per page (shared above 1), the pages in use.
  std::map<uint32_t, std::vector<uint32_t>> tab;
  std::map<uint32_t, uint32_t> refs;
  uint32_t next_page = 0, shares = 0;
  std::vector<uint32_t> spare;
  // growth into the expert cache: up to `segments` segments of `seg` pages past the `pool` pages, numbered on from
  // there; a borrowed page is taken only when no page of the first `pool` is free, the lowest first (runtime::KvPool's
  // rule), so the last segment empties first.
  uint32_t seg = 0, segments = 0, borrowed = 0, borrows = 0, give_backs = 0;
  std::set<uint32_t> grown;   // the borrowed pages free
  uint32_t kv_pool_pages() override { return pool + borrowed * seg; }
  uint32_t pages_free() override {
    uint32_t used = 0;
    for (const auto& [p, n] : refs) used += n != 0;
    return kv_pool_pages() - used;
  }
  uint32_t pages_held(uint32_t i) override { return pool != 0 ? uint32_t(tab[i].size()) : 0; }
  uint32_t fresh() {
    if (!spare.empty()) {
      const uint32_t p = spare.back();
      spare.pop_back();
      return p;
    }
    if (next_page < pool) return next_page++;
    const uint32_t p = *grown.begin();
    grown.erase(grown.begin());
    return p;
  }
  bool borrow_pages(uint32_t) override {
    if (in_yield) ++yield_borrows;
    if (borrowed == segments) return false;
    for (uint32_t p = kv_pool_pages(); p < kv_pool_pages() + seg; ++p) grown.insert(p);
    ++borrowed;
    ++borrows;
    return true;
  }
  bool give_back_pages(uint32_t) override {
    if (in_yield) ++yield_give_backs;
    if (borrowed == 0) return false;
    const uint32_t top = kv_pool_pages();
    for (uint32_t p = top - seg; p < top; ++p)
      if (!grown.contains(p)) return false;
    for (uint32_t p = top - seg; p < top; ++p) grown.erase(p);
    --borrowed;
    ++give_backs;
    return true;
  }
  uint32_t pages_borrowed(uint32_t) override { return borrowed * seg; }
  uint32_t kv_pool_ceiling(uint32_t) override { return pool + segments * seg; }
  uint32_t pages_in_last(uint32_t i) override {
    uint32_t n = 0;
    if (borrowed != 0)
      for (uint32_t p : tab[i]) n += p >= kv_pool_pages() - seg;
    return n;
  }
  // The pages a step writes from the slot's position on: taken, and a shared one replaced by a private copy.
  bool take_pages(uint32_t i, uint32_t upto) override {
    if (pool == 0) return true;
    if (upto > maxlen) throw std::logic_error("mock: pages past the cap");
    std::vector<uint32_t>& t = tab[i];
    const uint32_t want = (upto + blk - 1) / blk;
    uint32_t need = want > t.size() ? want - uint32_t(t.size()) : 0;
    const uint32_t from = slot.at(i).p / blk;
    for (uint32_t j = from; j < t.size() && j < want; ++j) need += refs[t[j]] > 1;
    if (need > pages_free()) return false;
    for (uint32_t j = from; j < t.size() && j < want; ++j)
      if (refs[t[j]] > 1) {
        --refs[t[j]];
        t[j] = fresh();
        refs[t[j]] = 1;
      }
    while (t.size() < want) {
      t.push_back(fresh());
      refs[t.back()] = 1;
    }
    return true;
  }
  bool keeps = true;   // keep_pages
  bool keep_pages(uint32_t i, uint32_t upto) override {
    if (pool == 0 || !keeps) return false;
    saved(i);
    const uint32_t keep = (upto + blk - 1) / blk;
    if (keep >= tab[i].size()) return true;
    release(i, keep);
    std::fill(slot.at(i).kv.begin() + size_t(keep) * blk, slot.at(i).kv.end(), 0);
    events.push_back(ev("keep", i, upto));
    return true;
  }
  bool share_page(uint32_t i, uint32_t index, uint32_t from) override {
    if (pool == 0 || i == from || tab[i].size() != index || tab[from].size() <= index) return false;
    const uint32_t p = tab[from][index];
    tab[i].push_back(p);
    ++refs[p];
    ++shares;
    std::copy(slot.at(from).kv.begin() + index * blk, slot.at(from).kv.begin() + (index + 1) * blk,
              slot.at(i).kv.begin() + index * blk);   // the page's content, which the mock keeps per slot
    return true;
  }
  void release(uint32_t i, uint32_t keep = 0) {   // the pages behind the first `keep`
    for (size_t k = keep; k < tab[i].size(); ++k)
      if (const uint32_t p = tab[i][k]; --refs[p] == 0) {
        refs.erase(p);
        if (p < pool) spare.push_back(p);
        else grown.insert(p);
      }
    tab[i].resize(std::min<size_t>(keep, tab[i].size()));
  }

  uint32_t slots() override { return static_cast<uint32_t>(slot.size()); }
  uint32_t max_len() override {
    uint32_t m = maxlen;
    if (!lens.empty()) m = *std::max_element(lens.begin(), lens.end());
    return m;
  }
  uint32_t pos(uint32_t i) override { return slot.at(i).p; }
  void set_media(uint32_t i, std::shared_ptr<const runtime::PromptMedia> m) override {
    if (m) slot.at(i).seen = m;
    slot.at(i).media = std::move(m);
  }
  void reset(uint32_t i) override {
    saved(i);
    Slot& s = slot.at(i);
    std::fill(s.kv.begin(), s.kv.end(), 0);
    s.state = 0;
    s.p = s.cur = s.prompt_end = 0;
    s.pending = false;
    s.ring.assign(window, 0);
    run_of(i).clear();
    lost.erase(i);
    if (pool != 0) release(i);
    events.push_back(ev("reset", i, 0));
  }
  // The numbers of the calls (prefill, step; from 1) whose second card came too late: each throws, its requests' states
  // are lost until a reset or a restore, and with `late_beside` those of every other request too (their commits ran with
  // the call). A call that names a lost request throws before it runs.
  std::set<uint32_t> late_calls, lost;
  uint32_t calls = 0;
  bool late_beside = false;
  std::string late_error = "mock: card 0 waited for card 1's part";
  bool state_lost(uint32_t i) override { return lost.contains(i); }
  template <class Rows>
  void call(const Rows& rows) {
    for (const auto& r : rows)
      if (lost.contains(r.slot)) throw std::runtime_error("mock: a request without a valid state; reset() first");
    if (!late_calls.contains(++calls)) return;
    for (const auto& r : rows) lost.insert(r.slot);
    for (uint32_t i = 0; i < slot.size() && late_beside; ++i)
      if (slot[i].p != 0) lost.insert(i);
    for (uint32_t i : lost) slot[i].state = ~slot[i].state;
    throw std::runtime_error(late_error);
  }
  std::function<void()> at_prefill;   // called as a prompt call starts
  // Chunk::walk: a chunk read on over its cuts (prefill_cut's), its state at each one shown to the walk, which is asked
  // there whether to go on. `late_at`: the position inside a walk where the second card comes too late, once (0: never).
  bool walks = false;
  uint32_t late_at = 0;
  bool walks_on() override { return walks; }
  std::function<void(uint32_t at)> on_walk;   // called at each cut inside a walk, before it is asked whether to go on
  // the next cut of a walk behind `from`, the walk's end `end`
  uint32_t walk_cut(uint32_t slot, uint32_t from, uint32_t end) {
    const uint32_t r = prefill_cut(slot, from, end - from);
    return from + (r == 0 ? end - from : r);
  }
  void prefill(const std::vector<Chunk>& chunks) override {
    if (at_prefill) at_prefill();
    call(chunks);
    for (const Chunk& c : chunks)
      if (c.snap) saved(c.slot);   // the last point's image is still copied from
      else state_saved(c.slot);
    if (pass != 0) pass_caps.push_back(std::exchange(next_cap, 0u));
    std::string e = chunks.size() == 1 && chunks[0].replay ? "replay" : "prefill";
    uint32_t total = 0;
    std::vector<std::string> errors(chunks.size());
    bool any_failed = false;
    for (size_t ci = 0; ci < chunks.size(); ++ci) {
      const Chunk& c = chunks[ci];
      if (c.n == 0) throw std::runtime_error("mock: empty chunk");
      if (c.last && c.masked != nullptr && c.masked->banning()) ++masked_last;
      if (fail_prefill && fails(c.slot)) {
        errors[ci] = "mock: slot " + std::to_string(c.slot) + "'s card failed";
        any_failed = true;
        continue;
      }
      Slot& s = slot.at(c.slot);
      if (s.p + c.n > slot_max_len(c.slot)) throw std::runtime_error("mock: past the slot's max_len");
      e += " " + std::to_string(c.slot) + ":" + std::to_string(c.n);
      run_of(c.slot).clear();
      std::vector<uint32_t> chunk_snaps;
      if (c.n_snaps > 0) {
        for (uint32_t si = 0; si < c.n_snaps; ++si) chunk_snaps.push_back(c.snaps[si]);
      } else if (c.snap != 0) {
        chunk_snaps.push_back(c.snap);
      }
      for (uint32_t sp : chunk_snaps) {
        if (!snaps || sp <= s.p || sp >= s.p + c.n)
          throw std::logic_error("mock: a snapshot point outside the chunk");
        e += "@" + std::to_string(sp);
      }
      s.snap_at = 0;
      s.snap_states.clear();
      const uint32_t end = s.p + c.n, from = end > window ? std::max(s.p, end - window) : s.p;
      if (c.walk && (!walks || chunks.size() != 1 || c.snap != 0)) throw std::logic_error("mock: a walk it does not take");
      uint32_t cut_at = c.walk ? walk_cut(c.slot, s.p, end) : 0;
      bool whole = true;
      for (uint32_t k = 0; k < c.n; ++k) {
        if (c.walk && late_at != 0 && s.p >= late_at) {
          late_at = 0;
          lost.insert(c.slot);
          s.state = ~s.state;
          throw std::runtime_error(late_error);
        }
        if (c.walk && s.p == cut_at) {
          if (c.walk->at) c.walk->at(s.p);
          if (on_walk) on_walk(s.p);
          if (c.walk->stop()) {
            events.push_back(ev("walk ends", c.slot, s.p));
            whole = false;
            break;
          }
          cut_at = walk_cut(c.slot, s.p, end);
        }
        if (c.ids[k] == bad_id) throw std::runtime_error("mock: id out of vocabulary");
        for (uint32_t sp : chunk_snaps)
          if (s.p == sp) {
            s.snap_state = s.state;
            s.snap_at = s.p;
            s.snap_states[s.p] = s.state;
          }
        consume(s, c.ids[k], !c.replay);
        if (s.p - 1 >= from) project(s, s.p - 1);
      }
      total += whole ? c.n : c.n - (end - s.p);
      if (c.last && whole) {
        if (!(c.replay && c.n > 1)) s.prompt_end = s.p;   // a replay of several ids is the guard's close: the request goes on
        s.cur = next(s);
        s.pending = true;
        if (c.head != nullptr) std::memcpy(c.head, &s.cur, sizeof(uint32_t));
        if (sample_first && c.sampling != nullptr && !c.sampling->greedy && s.cur != eos) s.cur = first_draw(*c.sampling);
      }
    }
    if (sliced && yield_slices > 0 && !(chunks.size() == 1 && chunks[0].replay)) {
      const double slice_dt = (prefill_fixed + total / prefill_rate) / double(yield_slices + 1);
      bool more = true;
      for (uint32_t y = 0; y < yield_slices; ++y) {
        clock += slice_dt;
        if (more && pf_yield) {
          ++yields_run;
          in_yield = true;
          try {
            more = pf_yield();
          } catch (...) {
            in_yield = false;
            throw;
          }
          in_yield = false;
        }
      }
      clock += slice_dt;
    } else {
      clock += prefill_cost ? prefill_cost(uint32_t(total), chunks.size())
                          : prefill_fixed + total / prefill_rate + prefill_run * double(chunks.size() - 1);
    }
    events.push_back(e);
    if (any_failed) throw server::SlotsFailed(errors, {});
  }
  // the engine's wait for a card: the work its thread put off runs, then `at_wait` (a test's look at what it did)
  bool waits = true;
  std::function<void()> at_wait;
  void wait_card() {
    if (!waits) return;
    common::beside_wait();
    if (at_wait) at_wait();
  }
  // called for every row of a step, before it runs: the row's sampling and its slot
  std::function<void(const server::Sampling&, const Slot&)> on_row;
  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    for (const Row& r : rows) state_saved(r.slot);
    call(rows);
    for (const Row& r : rows)
      if (on_row) on_row(*r.sampling, slot.at(r.slot));
    wait_card();
    if (step_us != 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us));
    std::vector<uint32_t> out;
    std::string e = "step";
    std::vector<std::string> errors(rows.size());
    std::vector<std::vector<uint32_t>> runs(rows.size());
    bool any_failed = false;
    for (size_t ri = 0; ri < rows.size(); ++ri) {
      const Row& r = rows[ri];
      Slot& s = slot.at(r.slot);
      if (!s.pending) throw std::logic_error("mock: step on a slot with nothing pending");
      if (!fail_prefill && fails(r.slot)) {
        errors[ri] = "mock: slot " + std::to_string(r.slot) + "'s card failed";
        any_failed = true;
        out.push_back(0);
        continue;
      }
      e += " " + std::to_string(r.slot);
      run_of(r.slot).clear();
      const uint32_t id = s.cur;
      consume(s, id);
      project(s, s.p - 1);
      s.cur = next(s);
      if (!r.sampling->greedy && s.cur != eos) s.cur = words[(*r.rng)() % words.size()];
      out.push_back(id);
      runs[ri] = {id};
    }
    clock += step_costs.empty() ? step_cost : step_costs.at(rows.size() - 1);
    events.push_back(e);
    ++steps;
    steps_beside += copying();
    if (any_failed) throw server::SlotsFailed(errors, runs);
    return out;
  }

  // one draft / verify / accept iteration per row (see the struct's comment).
  uint32_t spec_k() override { return spec; }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    for (const SpecRow& r : rows) state_saved(r.slot);
    if (spec == 0 && lookup == 0) throw std::logic_error("mock: step_spec with spec_k 0");
    call(rows);
    for (const SpecRow& r : rows)
      if (on_row) on_row(*r.sampling, slot.at(r.slot));
    wait_card();
    if (step_us != 0) std::this_thread::sleep_for(std::chrono::microseconds(step_us));
    std::vector<std::vector<uint32_t>> out;
    std::string e = "spec";
    for (const SpecRow& r : rows) {
      Slot& s = slot.at(r.slot);
      if (!s.pending) throw std::logic_error("mock: step_spec on a slot with nothing pending");
      if (r.propose != nullptr) {   // drafts from outside (prompt lookup)
        if (lookup == 0) throw std::logic_error("mock: a proposer row with verify_k 0");
        std::vector<uint32_t> d = (*r.propose)(s.cur);
        if (d.size() > r.k) throw std::logic_error("mock: more drafts than the row asked for");
        proposals_of[r.slot].push_back(d);
        e += " " + std::to_string(r.slot) + ":L" + std::to_string(d.size());
        std::vector<Slot>& hist = run_of(r.slot);
        hist.clear();
        std::vector<uint32_t> ids;
        for (size_t j = 0; j <= d.size(); ++j) {
          if (j > 0 && d[j - 1] != s.cur) break;   // draft j is not the target's next id
          if (j > 0 && s.p + 1 >= maxlen) break;
          const uint32_t id = s.cur;
          consume(s, id);
          project(s, s.p - 1);
          s.cur = next(s);
          if (!r.sampling->greedy && s.cur != eos) s.cur = words[(*r.rng)() % words.size()];
          ids.push_back(id);
          hist.push_back(s);
        }
        out.push_back(ids);
        continue;
      }
      if (r.k > spec) throw std::logic_error("mock: a row asked for more drafts than spec_k()");
      const uint32_t k = std::min(r.k, s.p + 1 < maxlen ? maxlen - s.p - 1 : 0u);
      e += " " + std::to_string(r.slot) + ":" + std::to_string(k);
      const uint64_t rh = ring_hash(s);   // the drafter reads its ring before the verify writes anything
      const uint32_t n = s.p;
      const bool good = ring_true(s, n);
      std::vector<Slot>& hist = run_of(r.slot);
      hist.clear();
      std::vector<uint32_t> ids;
      for (uint32_t j = 0; j <= k; ++j) {
        if (j > 0 && (!good || (j >= 2 && StateMockEngine::mix(rh, uint64_t(n) * 8 + j) % 4 == 0)))
          break;   // draft j is wrong
        const uint32_t id = s.cur;
        consume(s, id);
        project(s, s.p - 1);
        s.cur = next(s);
        if (!r.sampling->greedy && s.cur != eos) s.cur = words[(*r.rng)() % words.size()];
        ids.push_back(id);
        hist.push_back(s);
      }
      spec_log[r.slot].push_back({n, uint32_t(ids.size() - 1)});
      out.push_back(ids);
    }
    clock += step_costs.empty() ? step_cost : step_costs.at(rows.size() - 1);
    events.push_back(e);
    ++steps;
    steps_beside += copying();
    return out;
  }
  void truncate_to(uint32_t i, uint32_t at) override {
    truncations.push_back(at);
    Slot& s = slot.at(i);
    if (at == s.p) return;
    for (const Slot& h : run_of(i))
      if (h.p == at) {
        s = h;
        run_of(i).clear();   // committed, as the engines': a run is cut once
        events.push_back(ev("truncate", i, at));
        return;
      }
    throw std::logic_error("mock: truncate_to " + std::to_string(at) + " is not inside slot " + std::to_string(i) +
                           "'s last run");
  }
  uint64_t drafter_key() override { return spec ? dkey : 0; }
  // a prompt's head image (the argmax of its last row), what a prompt restored to its end starts from
  bool heads = false;
  size_t head_bytes() override { return heads ? sizeof(uint32_t) : 0; }
  void load_head(uint32_t i, const void* host, const server::Sampling& sampling, const server::Sampling* masked) override {
    Slot& s = slot.at(i);
    std::memcpy(&s.cur, host, sizeof(uint32_t));
    s.pending = true;
    s.prompt_end = s.p;
    if (masked) redraw_banned(i, *masked);
    if (sample_first && !sampling.greedy && s.cur != eos) s.cur = first_draw(sampling);
    events.push_back(ev("load_head", i, s.p));
  }
  // redraws_banned: a slot's banned pending id becomes `masked_alt` (the masked argmax the test names);
  // `masked_last` counts the prompts' last chunks that carried the request's mask (Chunk::masked)
  bool redraws = false;
  uint32_t masked_alt = 0;
  size_t redrawn = 0, masked_last = 0;
  bool redraws_banned() override { return redraws; }
  void redraw_banned(uint32_t i, const server::Sampling& m) override {
    Slot& s = slot.at(i);
    if (!m.banning() || !s.pending || std::find(m.banned->begin(), m.banned->end(), s.cur) == m.banned->end()) return;
    s.cur = masked_alt;
    ++redrawn;
  }

  uint32_t block() override { return blk; }
  size_t state_bytes() override {
    return sizeof(uint64_t) + (spec && ring_in_state ? window * sizeof(uint64_t) : 0);
  }
  size_t kv_bytes(uint32_t n) override { return size_t(n) * sizeof(uint32_t); }
  void save_state(uint32_t i, void* host) override {
    if (commit_together)
      for (uint32_t x = 0; x < slot.size(); ++x) run_of(x).clear();
    const Slot& sl = slot.at(i);
    if (spec && ring_in_state && sl.snap_view) throw std::logic_error("mock: no ring at a snapshot point");
    const auto copy = [this, i, host, at = sl.snap_view ? sl.snap_at : 0u] {
      const Slot& s = slot.at(i);
      std::memcpy(host, at ? &s.snap_states.at(at) : &s.state, sizeof(uint64_t));
      if (spec && ring_in_state)
        std::memcpy(static_cast<uint8_t*>(host) + 8, s.ring.data(), window * sizeof(uint64_t));
    };
    copied(i, !sl.snap_view, copy);   // a snapshot point's comes from its image
    events.push_back(ev("save_state", i, sl.snap_view ? sl.snap_at : sl.p));
  }
  void load_state(uint32_t i, const void* host, uint32_t at) override {
    saved(i);
    Slot& s = slot.at(i);
    std::memcpy(&s.state, host, sizeof(uint64_t));
    if (spec && ring_in_state)
      std::memcpy(s.ring.data(), static_cast<const uint8_t*>(host) + 8, window * sizeof(uint64_t));
    s.p = at;
    s.pending = false;
    lost.erase(i);
    run_of(i).clear();
    events.push_back(ev("load_state", i, at));
  }
  void save_kv(uint32_t i, uint32_t b, uint32_t e, void* host) override {
    const auto copy = [this, i, b, e, host] { std::memcpy(host, slot.at(i).kv.data() + b, size_t(e - b) * 4); };
    copied(i, false, copy);
  }
  size_t kv_loaded = 0;   // positions copied in from the prefix cache
  void load_kv(uint32_t i, uint32_t b, uint32_t e, const void* host) override {
    saved(i);
    kv_loaded += e - b;
    if (pool != 0) {   // a restore takes the pages it fills (the engine's load_kv), the write starting at b
      const uint32_t at = slot.at(i).p;
      slot.at(i).p = b;
      const bool ok = take_pages(i, e);
      slot.at(i).p = at;
      if (!ok) throw std::runtime_error("mock: no pages for a restore");
    }
    std::memcpy(slot.at(i).kv.data() + b, host, size_t(e - b) * 4);
  }
};
