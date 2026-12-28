// The scheduler's prompt calls against what each engine's prompt pass takes, without a card: server::Scheduler and the
// prefix cache over a stand-in that answers the scheduler with the engine's own rules (cli::PromptCalls,
// cli::muse::MusePromptCalls) and refuses what the engine refuses (E::call_rules with runtime::call_error, and how its
// call becomes passes: two_passes, tp_pass_parts, pass_parts with pass_error) - the functions the engines read, no copy.
//
// Every model, one card and two, both prompt passes, at each width of a pass, a server of 1, 8 and 16 requests:
//   cold      each prompt of kLens alone
//   hit       the same prompt again, then one that leaves it near its end, in its middle and at its restore point
//   system    chats with a system prompt and tools of 3,000 ids: its end is a snapshot point once an earlier chat had it
//   at once   as many short prompts, long prompts and prompts of mixed lengths as the server takes
//   beside    the prompts while other requests write
//   turns     Qwen3.8 on two cards: prompts of 8,000 and 32,000 ids, alone and four at once, then each with its last 60 and
//             300 ids replaced: the turn restarts at the prompt's grid point (without a grid its last block end), and at
//             its last block end
// Every request is read to its end and answers as it does alone.
#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <functional>
#include <map>
#include <print>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "cli/muse_serve.h"
#include "cli/qwen4exp_slots.h"
#include "cli/slots_engine.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_tp_engine.h"
#include "runtime/prompt_call.h"
#include "server/mock.h"
#include "server/scheduler.h"

namespace {
using runtime::CallRun;
using runtime::PrefillBackend;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kLens[] = {1, 65, 304, 340, 421, 4096, 4097, 13068, 31593};
constexpr uint32_t kMaxLen = 40960;

// The values of an engine its rules read.
struct Values {
  uint32_t rows = 0;   // its prompt pass's
  PrefillBackend backend = PrefillBackend::L0;
  bool tp = false, on_cards = true;   // on_cards: every expert on the cards
  struct Model {
    uint32_t pf_rows;
    struct Tier {
      bool on;
      bool all() const { return on; }
    } tier, tier1;
  };
  uint32_t prefill_chunk_cap() const { return rows; }
  uint32_t prefill_rows() const { return rows; }
  uint32_t chunk_rows(size_t prompt) const { return runtime::inkling2::TpEngine::chunk_rows(prompt, rows); }
  PrefillBackend prefill_backend() const { return backend; }
  Model model() const { return {rows, {on_cards}, {on_cards}}; }
  bool is_tp() const { return tp; }
  bool pf_w4a8() const { return backend == PrefillBackend::L0Int8; }
  bool restore_grid_on() const { return runtime::muse::restore_grid_on(pf_w4a8(), false); }
};

// One engine as the scheduler sees it, and what it refuses.
struct Cell {
  std::string name;
  uint32_t slots = 1, block = 0, pass_rows = 0, passes = 1, min_pass = 0, cut_rows = 0;
  bool grid = true, walks = false, snaps = false, equal = false;
  bool block_end = false;   // a prompt's calls end at its last block end
  double stall = server::kStallFixedFactor;
  std::function<uint32_t(uint32_t pos, uint32_t remaining)> cut;
  std::function<bool(uint32_t rows)> one_pass;
  runtime::CallRules rules;
  std::function<std::string(std::span<const CallRun>, uint32_t pass_cap)> passes_of;   // empty: the call becomes passes
};

std::string two(std::span<const CallRun> runs, uint32_t rows, uint32_t pass_cap) {
  std::array<std::vector<runtime::CallPart>, 2> parts;
  return runs.size() == 1 || runtime::two_passes(runs, rows, pass_cap, parts) ? "" : "the runs do not fit two passes";
}

// how the engine's call becomes passes
template <class E>
std::string passes_of(std::span<const CallRun> runs, const Values& v, uint32_t slots, uint32_t pass_cap) {
  if constexpr (std::is_same_v<E, runtime::Engine>) {
    namespace pf = runtime::prefill;
    std::vector<uint32_t> base;
    for (const CallRun& r : runs) base.push_back(r.pos);
    const std::vector<pf::PrefillSlot> slot(runs.size());
    const std::function<void(uint32_t)> copy = [](uint32_t) {};
    std::array<char, 2 * runtime::kMaxPassRuns> ctl{};
    std::vector<pf::PassRun> pass;
    for (const pf::PassPart& t : pf::pass_parts(runs, std::span<const uint32_t>(base)))
      pass.push_back({t.row0, t.rows, t.pos, &ctl.at(pass.size()), slots > 1 ? &slot[t.k] : nullptr, nullptr, nullptr,
                      t.to_snap ? &copy : nullptr});
    const char* const why = pf::pass_error(pass, kMaxLen, 64);
    return why ? why : "";
  } else if constexpr (std::is_same_v<E, runtime::TpEngine>) {
    return two(runs, v.rows, pass_cap);
  } else if constexpr (std::is_same_v<E, runtime::inkling2::TpEngine>) {
    return two(runs, v.chunk_rows(v.rows), pass_cap);
  } else if constexpr (std::is_same_v<E, runtime::qwen4exp::Qwen4ExpTpEngine>) {
    std::vector<runtime::qwen4exp::TpPassRun> in;
    for (const CallRun& r : runs) in.push_back({r.pos, r.n, r.snap});
    return runs.size() == 1 || !runtime::qwen4exp::tp_pass_parts(in, pass_cap ? std::min(v.rows, pass_cap) : v.rows,
                                                                  runtime::qwen4exp::kTpPfChunks).empty()
               ? ""
               : "the runs do not fit the passes";
  } else {
    return "";
  }
}

template <class E>
Cell cell(std::string name, Values v, uint32_t slots, bool grid) {
  using Calls = cli::PromptCalls<E>;
  Cell c;
  c.name = std::format("{}, {}, {} rows a pass, {} request{}", name, v.pf_w4a8() ? "l0-int8" : "l0", v.rows, slots,
                       slots == 1 ? "" : "s");
  c.slots = slots;
  c.block = E::kBlock;
  c.grid = grid;
  c.pass_rows = Calls::pass_rows(v);
  c.passes = Calls::passes(v);
  c.min_pass = Calls::min_pass_rows(v);
  c.walks = Calls::kWalks;
  c.snaps = Calls::kSnaps;
  c.block_end = std::is_same_v<E, runtime::TpEngine>;
  c.equal = Calls::equal_calls(v);
  c.stall = Calls::stall_factor(v);
  c.cut = [v, grid](uint32_t pos, uint32_t remaining) { return Calls::cut(v, pos, remaining, true, grid); };
  c.one_pass = [v](uint32_t rows) { return Calls::one_pass(v, rows); };
  c.rules = E::call_rules(slots, c.pass_rows);
  c.passes_of = [v, slots](std::span<const CallRun> runs, uint32_t cap) { return passes_of<E>(runs, v, slots, cap); };
  return c;
}

template <class E>
Cell muse(std::string name, Values v, uint32_t slots) {
  using Calls = cli::muse::MusePromptCalls<E>;
  Cell c;
  c.name = std::format("{}, {}, {} request{}", name, v.pf_w4a8() ? "l0-int8" : "l0", slots, slots == 1 ? "" : "s");
  c.slots = slots;
  c.block = E::kBlock;
  c.grid = v.restore_grid_on();
  c.pass_rows = E::kPfC;
  c.min_pass = Calls::min_pass_rows(v);
  c.cut_rows = Calls::cut_rows(v);
  c.walks = v.tp;
  c.snaps = true;
  c.cut = [v](uint32_t pos, uint32_t remaining) { return Calls::cut(v, pos, remaining, true); };
  c.one_pass = [](uint32_t) { return false; };
  c.rules = E::call_rules(slots, E::kPfC);
  c.passes_of = [](std::span<const CallRun>, uint32_t) { return std::string(); };
  return c;
}

// The stand-in: a mock's text, the cell's answers, and the engine's refusals.
struct StandIn : MockBatchEngine {
  const Cell& c;
  std::map<std::string, uint32_t> refused;   // why, how often
  uint32_t calls = 0, with_point = 0, shared = 0, walked = 0;
  explicit StandIn(const Cell& cell) : MockBatchEngine(cell.slots, kMaxLen), c(cell) {
    blk = c.block;
    pass = c.pass_rows;
    n_passes = c.passes;
    min_pass = c.min_pass;
    beside_rows = c.cut_rows;
    grid = c.grid ? runtime::kRestoreGrid : 1;
    walks = c.walks;
    snaps = c.snaps;
    equal = c.equal;
    factor = c.stall;
    prefill_fixed = 0.05;
    prefill_rate = 4000;
    step_cost = 0.02;
  }
  uint32_t prefill_cut(uint32_t, uint32_t pos, uint32_t remaining) override { return c.cut(pos, remaining); }
  bool one_pass(uint32_t rows) override { return c.one_pass(rows); }
  void prefill(const std::vector<Chunk>& chunks) override {
    std::vector<CallRun> runs;
    for (const Chunk& k : chunks)
      if (!k.replay) runs.push_back({k.slot, slot.at(k.slot).p, k.n, k.snap});
    if (!runs.empty()) {
      ++calls;
      shared += runs.size() > 1;
      with_point += std::ranges::any_of(runs, [](const CallRun& r) { return r.snap != 0; });
      walked += chunks[0].walk != nullptr;
      std::string why = runtime::call_error(runs, c.rules, kMaxLen);
      if (why.empty()) why = c.passes_of(runs, next_cap);
      if (!why.empty()) {
        ++refused[why];
        throw std::runtime_error("refused: " + why);
      }
    }
    MockBatchEngine::prefill(chunks);
  }
};

Ids text(uint32_t key, uint32_t n) {
  Ids p;
  for (uint32_t i = 0; i < n; ++i) p.push_back(5000 + (key * 7919 + i * 31) % 90000);
  return p;
}
Ids behind(const Ids& from, uint32_t at, uint32_t key, uint32_t n) {   // from[0, at), then other ids, n in all
  Ids p(from.begin(), from.begin() + at);
  const Ids rest = text(key, n - at);
  p.insert(p.end(), rest.begin(), rest.end());
  return p;
}

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t n) override { return std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};
struct Asked {
  Ids prompt;
  uint32_t tokens = 3, system = 0;
};
struct Answer {
  Ids ids;
  server::Finish fin;
  bool done = false;
};

struct Server {
  StandIn eng;
  MallocAlloc alloc;
  server::PrefixSlots cache;
  server::Scheduler s;
  uint32_t requests = 0, failed = 0;
  explicit Server(const Cell& c) : eng(c), cache(eng, size_t(64) << 20, alloc), s(eng, options(eng), &cache) {}
  static server::SchedulerOptions options(StandIn& e) {
    server::SchedulerOptions o;
    o.eos_ids = {e.eos};
    o.queue_depth = 64;
    o.clock = [&e] { return e.clock; };
    return o;
  }
  // all of them at once; `beside`: that many requests write meanwhile. The positions each prompt restarted at
  std::vector<uint32_t> ask(const std::vector<Asked>& asked, uint32_t beside = 0) {
    std::vector<Answer> out(asked.size() + beside);
    const auto submit = [&](const Asked& a, Answer& to) {
      server::SchedRequest r;
      r.prompt = a.prompt;
      r.max_tokens = a.tokens;
      r.ignore_eos = true;
      r.system = a.system;
      r.on_token = [&to](uint32_t id) { return to.ids.push_back(id), true; };
      r.on_done = [&to](const server::Finish& f) { to.fin = f, to.done = true; };
      CHECK(s.submit(std::move(r)) != nullptr);
    };
    for (uint32_t i = 0; i < beside; ++i) submit({text(900 + i, 40), 60}, out[asked.size() + i]);
    for (uint32_t i = 0; beside != 0 && i < 4; ++i) s.tick();
    for (size_t i = 0; i < asked.size(); ++i) submit(asked[i], out[i]);
    long n = 0;
    while ((s.waiting() != 0 || s.active() != 0) && n++ < 1000000) s.tick();
    CHECK(s.waiting() == 0 && s.active() == 0);
    for (size_t i = 0; i < out.size(); ++i) {
      ++requests;
      const bool ok = out[i].done && out[i].fin.reason == server::Finish::Length &&
                      out[i].ids.size() == (i < asked.size() ? asked[i].tokens : 60);
      failed += !ok;
    }
    std::vector<uint32_t> at;
    for (size_t i = 0; i < asked.size(); ++i) at.push_back(out[i].fin.cached_tokens);
    return at;
  }
};

// true: a next turn restarts at the last of its prompt's two points that it still shares
bool turns(const Cell& c) {
  bool ok = true;
  for (const uint32_t at_once : {1u, 4u}) {
    if (at_once > c.slots) break;
    Server v(c);
    uint32_t key = 5000;
    for (const uint32_t n : {8000u, 32000u}) {
      const uint32_t block = (n - 1) / c.block * c.block;
      std::vector<Asked> prompts;
      for (uint32_t i = 0; i < at_once; ++i) prompts.push_back({text(key++, n)});
      v.ask(prompts);
      for (const auto& [replaced, want] :
           {std::pair{60u, c.grid ? uint32_t(runtime::prefill_grid_point(n)) : block}, std::pair{300u, block}})
        for (const Asked& p : prompts) {
          const uint32_t at = v.ask({{behind(p.prompt, n - replaced, key++, n)}})[0];
          if (at == want) continue;
          std::print("       {} at once, {} ids, the last {} replaced: restarts at {}, not {}\n", at_once, n, replaced, at, want);
          ok = false;
        }
    }
    for (const auto& [why, n] : v.eng.refused) std::print("       {} times: {}\n", n, why);
    ok = ok && v.eng.refused.empty() && v.failed == 0;
  }
  std::print("{} {}: a next turn restarts at its prompt's last block end or grid point\n", ok ? "ok  " : "FAIL", c.name);
  return ok;
}

// true: the engine takes every call
bool check(const Cell& c) {
  Server v(c);
  uint32_t key = 1;
  for (const uint32_t n : kLens) {
    const Ids p = text(key++, n);
    v.ask({{p}});   // cold, then whole from the cache
    v.ask({{p}});
    if (n > 200) {
      v.ask({{behind(p, n - 20, key, n + 30)}});       // near its end
      v.ask({{behind(p, n / 2, key + 1, n)}});         // in its middle
      v.ask({{behind(p, uint32_t(runtime::prefill_grid_point(n)), key + 2, n + 400)}});
    }
    key += 3;
  }
  const Ids system = text(777, 3000);
  for (const uint32_t n : {3001u, 3065u, 3421u, 7096u, 16068u}) v.ask({{behind(system, 3000, key++, n), 3, 3000}});
  if (c.slots > 1) {
    for (const uint32_t n : kLens) {   // as many as the server takes, of one length
      if (n > 13068) continue;
      std::vector<Asked> all;
      for (uint32_t i = 0; i < c.slots; ++i) all.push_back({text(key++, n)});
      v.ask(all);
    }
    std::vector<Asked> mixed, chats;
    for (uint32_t i = 0; i < c.slots; ++i) {
      mixed.push_back({text(key++, kLens[i % 8] + i)});
      chats.push_back({behind(system, 3000, key, 3010 + 97 * (i + 1)), 3, 3000});
      ++key;
    }
    v.ask(mixed);
    v.ask(chats);
    for (const uint32_t others : {1u, c.slots / 2, c.slots - 1}) {
      std::vector<Asked> late;
      for (uint32_t i = 0; i + others < c.slots; ++i) late.push_back({text(key++, kLens[(i + 2) % 9] + 3 * i)});
      v.ask(late, others);
    }
  }
  const bool ok = v.eng.refused.empty() && v.failed == 0;
  std::print("{} {}: {} requests, {} prompt calls, {} with a restore point inside, {} of several requests, {} read on over their "
             "points\n", ok ? "ok  " : "FAIL", c.name, v.requests, v.eng.calls, v.eng.with_point, v.eng.shared, v.eng.walked);
  for (const auto& [why, n] : v.eng.refused) std::print("       {} times: {}\n", n, why);
  if (v.failed != 0) std::print("       {} requests without their whole answer\n", v.failed);
  return ok;
}
}  // namespace

int main() {
  namespace q4 = runtime::qwen4exp;
  namespace ink = runtime::inkling2;
  namespace mu = runtime::muse;
  std::vector<Cell> cells;
  for (const PrefillBackend b : {PrefillBackend::L0, PrefillBackend::L0Int8}) {
    const bool grid = runtime::prefill::prefill_grid(b);
    for (const uint32_t at_once : {1u, 8u, 16u}) {  
      const auto of = [at_once](uint32_t most) { return std::min(at_once, most); };
      for (const uint32_t rows : {2048u, 4096u, 8192u}) {
        if (at_once <= 8) cells.push_back(cell<runtime::Engine>("Qwen3.8, one card", {rows, b}, of(runtime::SlotDims::kMaxSeqs), grid));
        cells.push_back(cell<runtime::TpEngine>("Qwen3.8, two cards", {rows, b, true}, of(runtime::SlotDims::kMaxTpSeqs), grid));
        if (at_once <= 8) cells.push_back(cell<q4::Qwen4ExpEngine>("Qwen4, one card", {rows, b}, of(q4::kMaxSeqsCard), true));
        cells.push_back(cell<q4::Qwen4ExpTpEngine>("Qwen4, two cards", {rows, b, true}, of(q4::kMaxSeqs), true));
        cells.push_back(cell<q4::Qwen4ExpTpEngine>("Flash-Next, two cards", {rows, b, true, false}, of(q4::kMaxSeqs), true));
        if (rows < 4096) continue;
        if (at_once <= 8) cells.push_back(cell<ink::Engine>("Inkling, one card", {rows, b}, of(ink::kMaxSeqs), true));
        cells.push_back(cell<ink::TpEngine>("Inkling, two cards", {rows, b, true}, of(ink::kMaxTpSeqs), true));
      }
      if (at_once <= 8) cells.push_back(muse<mu::MuseEngine>("Muse, one card", {mu::kPrefillChunk, b}, of(mu::kMaxSeqs)));
      cells.push_back(muse<mu::MuseTpEngine>("Muse, two cards", {mu::kPrefillChunk, b, true}, of(mu::kMaxTpSeqs)));
    }
  }
  uint32_t bad = 0;
  for (const Cell& c : cells) bad += !check(c) || (c.block_end && !turns(c));
  std::print("{} of {} engines take every prompt call of the scheduler\n", cells.size() - bad, cells.size());
  return bad != 0;
}
