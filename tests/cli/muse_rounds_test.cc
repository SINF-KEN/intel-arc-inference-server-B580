// Muse Glimmer 1.5's planned rounds without a card: cli::muse::MuseSlotsEngineT over a stand-in engine, under
// server::Scheduler and the prefix cache. The stand-in's next id is a function of every id committed before it, so an id
// that is lost, or committed twice, changes the text from there on. Rounds of chains and of draft trees, most with the next
// round's draft behind their verify (runtime/held_draft.h): each request's text is the one its prompt gives, whether
//   1. it ends by max_tokens or by a stop id, others going on beside it, or
//   2. it is paused for want of a page and goes on later, or
//   3. the prefix cache has room for the K/V rows of its end and none for its state, or
//   4. a page of its K/V rows is shared with another request while its last run's commit waits;
// and a next turn on that text starts from its end in the prefix cache, every id of it there, and goes on as it would alone.
#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <random>
#include <span>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "cli/muse_serve.h"
#include "runtime/kv_pool.h"
#include "server/prefix_cache.h"
#include "server/scheduler.h"

namespace {

using Ids = std::vector<uint32_t>;
using runtime::dflash::DFlashDraftOut;

constexpr uint32_t kVocab = 64, kEos = 1, kFirst = 8, kText = 48;   // a text's ids: kFirst .. kFirst + kText - 1, or kEos

uint64_t mix(uint64_t h, uint32_t id) {
  h = (h ^ (id + 1)) * 0xBF58476D1CE4E5B9ull;
  return h ^ (h >> 29);
}
uint64_t hash_of(std::span<const uint32_t> ids) {
  uint64_t h = 0x9E3779B97F4A7C15ull;
  for (uint32_t id : ids) h = mix(h, id);
  return h;
}
// the target's id after a text with this hash
uint32_t target(uint64_t h) { return h % 61 == 0 ? kEos : kFirst + uint32_t((h >> 20) % kText); }

struct MuseStandIn {
  static constexpr uint32_t kBlock = runtime::muse::kBlock, kPfC = runtime::muse::kPrefillChunk, kTopLogits = 64;
  using BlockHook = std::function<void(uint32_t, bool)>;
  struct RowRun {
    uint32_t slot = 0;
    Ids ids;
    std::vector<uint8_t> parent{};
  };
  struct CommitRun {
    uint32_t slot = 0, keep_n = 0, row_off = 0;
    std::vector<uint8_t> path{};
  };
  struct PromptRun {
    uint32_t slot = 0;
    std::span<const uint32_t> ids;
    uint32_t cut_end = 0, reach = 0;
    bool head = false;
    uint32_t snap = 0;
    const runtime::PromptWalk* walk = nullptr;
  };
  struct DraftRun {
    uint32_t slot = 0, anchor = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  struct Request {
    Ids text;             // committed
    uint64_t hash = hash_of({});
    Ids rows;             // the last verify's, uncommitted
    uint32_t row_off = 0, kept = 0;
    Ids unmoved;          // a kept path's K/V rows as the step wrote them, from `unmoved_at` on: moved by the draft behind it
    uint32_t unmoved_at = 0;
    bool moved = false;   // that changed a row of its last whole block since its last step, and no state was saved since
    uint32_t pages = 0;
    uint32_t head = 0;
    uint32_t snap_at = 0;   // the last pass's point inside the rows, the hash there
    uint64_t snap_hash = 0;
    bool snap_view = false;
    DFlashDraftOut out{};
  };
  enum class At { None, Asked, Shut, Runs };

  MuseStandIn(uint32_t requests, uint32_t pool_pages, bool with_trees)
      : at_(requests), pool(pool_pages), trees(with_trees) {}
  std::vector<Request> at_;
  uint32_t pool;
  bool trees;
  uint32_t cur = 0;
  At held = At::None;
  std::vector<DraftRun> held_runs;
  std::vector<uint32_t> loaded;   // the positions states were loaded at
  uint64_t tree_steps = 0, off_chain = 0, steps = 0, behind = 0, recommits = 0, snaps = 0;
  uint32_t first_blocks = 0;   // a text's first block saved
  uint64_t kv_alone = 0;   // K/V rows saved right after a wait that changed them, with no state before them

  Request& r() { return at_[cur]; }
  void add(Request& q, uint32_t id) {
    q.text.push_back(id);
    q.hash = mix(q.hash, id);
  }

  uint32_t slots() const { return uint32_t(at_.size()); }
  uint32_t max_len() const { return 16384; }
  uint32_t max_rows() const { return 32; }
  bool tp = false, grid = true;
  bool is_tp() const { return tp; }
  bool pf_w4a8() const { return false; }
  bool restore_grid_on() const { return grid; }
  bool takes_trees(uint32_t rows) const { return trees && (rows == 8 || rows == 16); }
  void select_slot(uint32_t slot) { cur = slot; }
  uint32_t active_slot() const { return cur; }
  uint32_t position() const { return uint32_t(at_[cur].text.size()); }
  uint32_t position_of(uint32_t slot) const { return uint32_t(at_.at(slot).text.size()); }

  // --- pages ---
  uint32_t kv_pool_pages() const { return pool; }
  uint32_t kv_pool_ceiling() const { return pool; }
  uint32_t pages_free() const {
    uint32_t n = pool;
    for (const Request& q : at_) n -= q.pages;
    return n;
  }
  uint32_t pages_held(uint32_t slot) const { return at_.at(slot).pages; }
  bool take_pages(uint32_t slot, uint32_t upto) {
    const uint32_t need = (upto + runtime::kKvPage - 1) / runtime::kKvPage, has = at_.at(slot).pages;
    if (need <= has) return true;
    if (need - has > pages_free()) return false;
    at_[slot].pages = need;
    return true;
  }
  // the engine's rule: a page is shared whole, the last run of the request that holds it committed
  bool shares = false;   // shares(): pages are shared
  bool share_page(uint32_t, uint32_t, uint32_t from) {
    if (!shares) return false;
    CHECK(at_.at(from).rows.empty());
    return true;
  }
  void keep_pages(uint32_t upto) {
    draft_end();
    r().pages = std::min(r().pages, (upto + runtime::kKvPage - 1) / runtime::kKvPage);
  }
  bool borrow_pages() { return false; }
  bool give_back_pages() { return false; }
  uint32_t pages_borrowed() const { return 0; }
  uint32_t pages_in_last(uint32_t) const { return 0; }

  // --- a request's life ---
  void reset() {
    draft_end();
    r() = Request{};
  }
  void set_media(std::shared_ptr<const runtime::PromptMedia>) {}
  void set_block_hook(BlockHook) {}
  void prefill_runs(std::span<const PromptRun> runs) {
    draft_end();
    for (const PromptRun& p : runs) {
      Request& q = at_.at(p.slot);
      CHECK(q.rows.empty() && whole(q));
      CHECK(take_pages(p.slot, uint32_t(q.text.size() + p.ids.size())));
      CHECK(p.snap == 0 || (p.snap > q.text.size() && p.snap < q.text.size() + p.ids.size()));
      q.snap_at = p.snap;
      for (uint32_t id : p.ids) {
        add(q, id);
        if (q.text.size() == p.snap) q.snap_hash = q.hash;
      }
      snaps += p.snap != 0;
      q.head = target(q.hash);
    }
  }
  uint32_t prefill_head(uint32_t slot) {
    cur = slot;
    return r().head;
  }
  uint32_t prefill(const Ids& ids) {
    prefill_runs(std::vector<PromptRun>{{cur, ids, 0, 0, true}});
    return r().head;
  }
  uint32_t head_id() const { return at_[cur].head; }
  uint32_t step(uint32_t id, uint32_t at) {
    draft_end();
    CHECK(r().rows.empty() && whole(r()));
    CHECK_EQ(at, position());
    CHECK(take_pages(cur, at + 1));
    add(r(), id);
    ++steps;
    return target(r().hash);
  }
  void read_logits(std::span<float> out) {
    std::ranges::fill(out, 0.0f);
    out[target(r().hash)] = 1.0f;
  }
  uint32_t top_width() const { return 0; }
  void rows_top(bool) {}
  void read_rows(uint32_t, uint32_t, float*) { throw std::logic_error("greedy requests read no rows"); }
  bool read_top_rows(uint32_t, uint32_t, uint32_t*, float*) { return false; }

  // --- the drafter: 16 candidates a draft, the target's id the first of them in most, further down in some ---
  bool drafter() const { return true; }
  uint64_t drafter_key() const { return 7; }
  void draft(uint32_t slot, uint32_t anchor, uint32_t k) {
    Request& q = at_.at(slot);
    CHECK(q.rows.empty());
    q.out.k = k;
    q.out.anchor = anchor;
    q.out.pos = uint32_t(q.text.size());
    uint64_t h = mix(q.hash, anchor);
    for (uint32_t j = 0; j < k; ++j) {
      const uint32_t good = target(h), odds = uint32_t((h >> 40) % 100), rank = odds < 60 ? 0 : odds < 80 ? 1 : odds < 90 ? 2 : 16;
      const bool low = j < DFlashDraftOut::kRows;
      const uint32_t x = low ? j : j - DFlashDraftOut::kRows;
      uint32_t* cand = low ? q.out.cand[x] : q.out.x_cand[x];
      float* unary = low ? q.out.unary[x] : q.out.x_unary[x];
      float* scores = low ? q.out.scores[x] : q.out.x_scores[x];
      uint32_t other = uint32_t((h >> 8) % kText);
      for (uint32_t c = 0; c < DFlashDraftOut::kTopK; ++c) {
        if (kFirst + other % kText == good) ++other;
        cand[c] = c == rank ? good : kFirst + other++ % kText;
        unary[c] = scores[c] = c < 3 ? 3.0f - float(c) : -4.0f - float(c);
      }
      (low ? q.out.ids[x] : q.out.x_ids[x]) = cand[0];
      (low ? q.out.chosen[x] : q.out.x_chosen[x]) = 0;
      h = mix(h, good);
    }
  }
  const DFlashDraftOut& propose(uint32_t anchor, uint32_t k, float, uint64_t) {
    draft_end();
    draft(cur, anchor, k);
    return r().out;
  }
  runtime::dflash::PairView draft_pairs() const {   // a candidate's score is the same after every sender
    static const uint16_t none = 0;
    return {&none, &none, nullptr, 0, 0, 0.0f};
  }
  runtime::dflash::PairView slot_pairs(uint32_t) const { return draft_pairs(); }
  const DFlashDraftOut& slot_draft(uint32_t slot) const { return at_.at(slot).out; }
  uint32_t draft_pass_rows(const std::vector<uint32_t>& ks) const {
    uint32_t n = 0;
    for (uint32_t k : ks) n += k < 4 ? 4 : k < 8 ? 8 : 16;
    return ks.empty() || n > 32 ? 0 : n <= 16 ? 16 : 32;
  }
  void draft_rows(const std::vector<DraftRun>& runs) {
    draft_end();
    for (const DraftRun& d : runs) draft(d.slot, d.anchor, d.k);
  }

  // --- the draft behind a step (runtime/held_draft.h) ---
  bool no_behind = false;   // shares(): no draft behind a verify, so every run's commit waits for the next step
  bool draft_behind(const std::vector<DraftRun>& runs) {
    draft_end();
    if (no_behind) return false;
    std::vector<uint32_t> ks;
    for (const DraftRun& d : runs) ks.push_back(d.k);
    if (draft_pass_rows(ks) == 0) return false;
    held = At::Asked;
    return true;
  }
  bool draft_shut() const { return held == At::Shut; }
  void draft_go(const std::vector<DraftRun>& runs) {
    CHECK(held == At::Shut);
    for (const DraftRun& d : runs) CHECK(at_.at(d.slot).rows.empty());   // its commit is made
    held_runs = runs;
    held = At::Runs;
    ++behind;
  }
  void draft_drop() {
    CHECK(held == At::Shut);
    held = At::None;
  }
  void draft_end() {
    if (held == At::Runs)
      for (const DraftRun& d : held_runs) draft(d.slot, d.anchor, d.k);
    held = At::None;
    for (Request& q : at_) {
      const uint32_t whole_to = uint32_t(q.text.size()) / kBlock * kBlock;
      for (uint32_t i = 0; i < q.unmoved.size() && q.unmoved_at + i < whole_to; ++i)
        q.moved = q.moved || q.unmoved[i] != q.text[q.unmoved_at + i];
      q.unmoved.clear();
    }
  }

  // --- row steps ---
  Ids verify_rows(const std::vector<RowRun>& runs) {
    if (held != At::Asked) draft_end();
    Ids next;
    for (const Request& q : at_) CHECK(q.rows.empty());   // every request's last run is committed
    for (const RowRun& v : runs) {
      Request& q = at_.at(v.slot);
      CHECK(whole(q));
      const bool tree = !v.parent.empty();
      CHECK(v.ids.size() <= 16 && (!tree || trees));
      if (!take_pages(v.slot, uint32_t(q.text.size() + v.ids.size()))) throw std::runtime_error("no free page");
      std::vector<uint64_t> h(v.ids.size());
      for (size_t i = 0; i < v.ids.size(); ++i) {
        h[i] = mix(i == 0 ? q.hash : h[tree ? v.parent[i] : i - 1], v.ids[i]);
        next.push_back(target(h[i]));
      }
      q.rows = v.ids;
      q.moved = false;
      q.row_off = uint32_t(next.size() - v.ids.size());
      tree_steps += tree && &v == &runs.front();
    }
    CHECK(next.size() <= max_rows());
    if (held == At::Asked) held = At::Shut;
    ++steps;
    return next;
  }
  Ids verify_spec_greedy(const Ids& rows) { return verify_rows({{cur, rows, {}}}); }
  void commit_rows(const std::vector<CommitRun>& runs) {
    if (held == At::Runs) draft_end();
    for (const CommitRun& c : runs) {
      Request& q = at_.at(c.slot);
      CHECK(c.keep_n >= 1 && c.keep_n <= q.rows.size());
      CHECK_EQ(c.row_off, q.row_off);
      CHECK(c.path.empty() || (c.path.size() == c.keep_n && c.path[0] == 0));
      if (held == At::Shut && !c.path.empty()) {
        q.unmoved.assign(q.rows.begin(), q.rows.begin() + c.keep_n);
        q.unmoved_at = uint32_t(q.text.size());
      }
      for (uint32_t d = 0; d < c.keep_n; ++d) {
        const uint32_t row = c.path.empty() ? d : c.path[d];
        off_chain += row != d;
        add(q, q.rows.at(row));
      }
      q.rows.clear();
      q.kept = c.keep_n;
    }
  }
  void recommit(uint32_t slot, uint32_t fewer) {
    draft_end();
    Request& q = at_.at(slot);
    CHECK(q.rows.empty() && fewer < q.kept);
    q.text.resize(q.text.size() - fewer);
    q.kept -= fewer;
    q.hash = hash_of(q.text);
    ++recommits;
  }

  // --- the prefix cache's copies: the state holds the text's length and hash, the K/V rows its ids ---
  static constexpr size_t kState = 17;   // no number of K/V rows has this size
  size_t state_bytes() const { return kState; }
  size_t kv_bytes(uint32_t n) const { return size_t(n) * 4; }
  void save_state(void* host) {
    draft_end();
    CHECK(r().rows.empty());
    r().moved = false;
    const uint64_t s[2] = {r().snap_view ? r().snap_at : r().text.size(), r().snap_view ? r().snap_hash : r().hash};
    std::memcpy(host, s, sizeof(s));
  }
  void snap_view(bool on) {
    CHECK(!on || r().snap_at != 0);
    r().snap_view = on;
  }
  void load_state(const void* host, uint32_t pos) {
    draft_end();
    uint64_t s[2];
    std::memcpy(s, host, sizeof(s));
    CHECK_EQ(s[0], uint64_t(pos));
    r().rows.clear();
    r().text.resize(pos);
    r().hash = s[1];
    loaded.push_back(pos);
  }
  // the rows as they lie in the pages: nothing here waits for a draft that has yet to move some
  void save_kv(uint32_t b, uint32_t e, void* host) {
    CHECK(e <= r().text.size());
    Ids rows = r().text;
    std::ranges::copy(r().unmoved, rows.begin() + r().unmoved_at);
    std::memcpy(host, rows.data() + b, size_t(e - b) * 4);
    kv_alone += r().moved;
    first_blocks += b == 0 && e == kBlock;
  }
  void load_kv(uint32_t b, uint32_t e, const void* host) {
    CHECK(held == At::None);
    if (r().text.size() < e) r().text.resize(e);
    std::memcpy(r().text.data() + b, host, size_t(e - b) * 4);
  }
  void snap_beside(bool) {}
  void snap_beside_wait() {}
  bool snap_beside_done() { return true; }
  void snap_state_wait() {}
  // the ids in the K/V rows are the ones the state has read
  static bool whole(const Request& q) { return hash_of(q.text) == q.hash; }
};

struct MallocAlloc : server::HostAlloc {
  bool states = true;   // room for a request's state
  void* alloc(size_t n) override { return n == MuseStandIn::kState && !states ? nullptr : std::malloc(n); }
  void free(void* p, size_t) override { std::free(p); }
};

struct Out {
  Ids ids;
  server::Finish fin;
  bool done = false;
};

// what a prompt gives, alone and undrafted; `stopped`: by the stop id, which `through` takes as any other
Ids alone(const Ids& prompt, uint32_t most, bool through, bool& stopped) {
  uint64_t h = hash_of(prompt);
  Ids ids;
  for (stopped = false; ids.size() < most;) {
    const uint32_t id = target(h);
    if ((stopped = id == kEos && !through)) break;
    ids.push_back(id);
    h = mix(h, id);
  }
  return ids;
}

struct Served {
  MuseStandIn eng;
  cli::muse::MuseSlotsEngineT<MuseStandIn> slots;
  server::RoundPlanner planner;
  MallocAlloc alloc;
  server::PrefixSlots cache;
  server::Scheduler sched;

  Served(uint32_t requests, uint32_t pages, bool trees)
      : eng(requests, pages, trees),
        slots(eng, kVocab, /*spec_k=*/15, /*hooked=*/true),
        planner(cli::muse::step_figures(false),   // the figures as they stand: a round's plan does not depend on the clock
                [trees](uint32_t rows, bool tree) -> uint32_t {
                  for (uint32_t m = tree ? 8 : 1; m <= (tree ? 16u : 32u); m *= 2)
                    if (rows <= m && (!tree || trees)) return m;
                  return 0;
                },
                /*learns=*/false),
        cache(slots, size_t(1) << 26, alloc),
        sched(slots, options(), &cache) {
    slots.set_planner(&planner);
  }
  static server::SchedulerOptions options() {
    server::SchedulerOptions o;
    o.eos_ids = {kEos};
    o.queue_depth = 16;
    o.spec.planned = true;
    o.spec.max_k = 15;
    return o;
  }
  void submit(const Ids& prompt, uint32_t most, Out& out, bool through = false) {
    server::SchedRequest q;
    q.prompt = prompt;
    q.max_tokens = most;
    q.ignore_eos = through;
    q.sampling.greedy = true;
    q.on_token = [&out](uint32_t id) {
      CHECK(!out.done);
      out.ids.push_back(id);
      return true;
    };
    q.on_done = [&out](const server::Finish& f) {
      CHECK(!out.done);
      out.done = true;
      out.fin = f;
    };
    CHECK(sched.submit(std::move(q)) != nullptr);
  }
  void drain() {
    for (uint32_t n = 0; sched.waiting() != 0 || sched.active() != 0; ++n) {
      CHECK(n < 1000000);
      sched.tick();
    }
  }
  // a request's text is the one its prompt gives; true: it ended by the stop id
  static bool check(const Ids& prompt, uint32_t most, const Out& out, bool through = false) {
    bool stopped = false;
    const Ids want = alone(prompt, most, through, stopped);
    CHECK(out.done && out.ids == want);
    CHECK_EQ(out.fin.reason, stopped ? server::Finish::Stop : server::Finish::Length);
    return stopped;
  }
  void forget_sessions() {   // what a prompt starts from is in the cache alone
    for (uint32_t s = 0; s < slots.slots(); ++s) {
      slots.reset(s);
      cache.fail(s);
    }
    eng.loaded.clear();
  }
  // The next turn on a finished request's text, its live session gone: it starts from the text's end in the cache.
  void next_turn(const Ids& prompt, const Out& out, bool stopped) {
    forget_sessions();
    Ids next = prompt;
    next.insert(next.end(), out.ids.begin(), out.ids.end());
    if (stopped) next.push_back(kEos);
    const uint32_t end = uint32_t(next.size());
    for (uint32_t i = 0; i < 5; ++i) next.push_back(kFirst + i);
    Out again;
    submit(next, 20, again);
    drain();
    CHECK_EQ(eng.loaded.size(), size_t(1));
    CHECK_EQ(eng.loaded[0], end);
    check(next, 20, again);
  }
};

Ids prompt_of(std::mt19937_64& rng, uint32_t n) {
  Ids p(n);
  for (uint32_t& id : p) id = kFirst + uint32_t(rng() % kText);
  return p;
}

// 1. eight requests on four slots, each to end by its max_tokens or by the stop id, then each one's next turn
void ends(bool trees) {
  std::mt19937_64 rng(trees ? 11 : 12);
  uint32_t by_length = 0, by_stop = 0;
  uint64_t tree_steps = 0, off_chain = 0, steps = 0, behind = 0, recommits = 0;
  for (uint32_t round = 0; round < 40; ++round) {
    Served v(4, /*pages=*/16, trees);
    std::vector<Ids> prompts;
    std::vector<uint32_t> most;
    std::vector<Out> outs(8);
    for (uint32_t i = 0; i < 8; ++i) {
      prompts.push_back(prompt_of(rng, 5 + uint32_t(rng() % 60)));
      most.push_back(1 + uint32_t(rng() % 90));
      v.submit(prompts[i], most[i], outs[i]);
    }
    v.drain();
    tree_steps += v.eng.tree_steps, off_chain += v.eng.off_chain, steps += v.eng.steps, behind += v.eng.behind;
    recommits += v.eng.recommits;
    for (uint32_t i = 0; i < 8; ++i) {
      const bool stopped = Served::check(prompts[i], most[i], outs[i]);
      ++(stopped ? by_stop : by_length);
      v.next_turn(prompts[i], outs[i], stopped);
    }
  }
  std::printf("%s: %llu steps (%llu of trees, %llu kept rows off the first path), %llu drafts behind a step, %llu commits "
              "cut; %u requests ended by max_tokens, %u by the stop id: each text and its next turn from the prefix cache\n",
              trees ? "trees" : "chains", (unsigned long long)steps, (unsigned long long)tree_steps,
              (unsigned long long)off_chain, (unsigned long long)behind, (unsigned long long)recommits, by_length, by_stop);
  CHECK(behind > steps / 4 && recommits > 0 && by_length > 50 && by_stop > 50);
  CHECK(trees ? tree_steps > steps / 4 && off_chain > 100 : tree_steps == 0);
}

// 2. Three requests in a pool of 7 pages. Each is let in with the 2 pages of its prompt and a page of output, and each text
// runs on past them: the first to get there takes the last page, the second finds none, and the newest request is paused
// at that step, its state and ids in host memory until another one ends.
void pauses(bool trees) {
  constexpr uint32_t kRounds = 20, kMost = 2600;
  std::mt19937_64 rng(trees ? 21 : 22);
  uint32_t paused = 0;
  uint64_t behind = 0, tree_steps = 0, snaps = 0;
  for (uint32_t round = 0; round < kRounds; ++round) {
    Served v(3, /*pages=*/7, trees);
    std::vector<Ids> prompts;
    std::vector<Out> outs(3);
    for (uint32_t i = 0; i < 3; ++i) {
      prompts.push_back(prompt_of(rng, runtime::kKvPage - 58 + uint32_t(rng() % 42)));
      v.submit(prompts[i], kMost, outs[i], /*through=*/true);
    }
    bool out_of_slot = false;   // the newest request has written and is not done, and holds no slot
    for (uint32_t n = 0; v.sched.waiting() != 0 || v.sched.active() != 0; ++n) {
      CHECK(n < 1000000);
      v.sched.tick();
      out_of_slot = out_of_slot || (v.sched.waiting() == 1 && !outs[2].ids.empty() && !outs[2].done);
    }
    CHECK_EQ(v.eng.loaded.size(), size_t(1));   // it came back once, with its state, past its prompt and before its end
    CHECK(v.eng.loaded[0] > prompts[2].size() + 1000 && v.eng.loaded[0] < prompts[2].size() + outs[2].ids.size());
    paused += out_of_slot;
    behind += v.eng.behind, tree_steps += v.eng.tree_steps, snaps += v.eng.snaps;
    for (uint32_t i = 0; i < 3; ++i) CHECK(!Served::check(prompts[i], kMost, outs[i], /*through=*/true));
    v.next_turn(prompts[2], outs[2], false);
  }
  std::printf("%s: the newest of three requests paused and resumed in %u of %u rounds, %llu steps of trees, %llu drafts behind "
              "a step: every text, and the paused one's next turn from the prefix cache\n", trees ? "trees" : "chains", paused,
              kRounds, (unsigned long long)tree_steps, (unsigned long long)behind);
  CHECK_EQ(paused, kRounds);
  CHECK(snaps > 2 * kRounds);   // a prompt's grid point is inside its last call
}

// 3. A request ends by the stop id at the end of a block or one id past it, two others going on, while the cache has room
// for K/V rows and none for a state. Then two prompts that start with that block: the first finds no state there, reads all
// of itself and leaves one; the second starts from that state and the block's rows as the first request's end left them.
void rows_alone(bool trees) {
  constexpr uint32_t kRounds = 400, kBlock = runtime::kKvPage;
  std::mt19937_64 rng(trees ? 31 : 32);
  uint64_t kv_alone = 0;
  for (uint32_t round = 0; round < kRounds; ++round) {
    Served v(3, /*pages=*/16, trees);
    Ids ends, text;
    for (bool stopped = false; !stopped || text.size() < kBlock;) {
      text = ends = prompt_of(rng, kBlock - 40 + uint32_t(rng() % 30));
      const Ids ids = alone(ends, kBlock + 1 - uint32_t(ends.size()), false, stopped);
      text.insert(text.end(), ids.begin(), ids.end());
      text.push_back(kEos);
    }
    const std::vector<Ids> prompts = {ends, prompt_of(rng, 30), prompt_of(rng, 40)};
    std::vector<Out> outs(3);
    v.alloc.states = false;
    for (uint32_t i = 0; i < 3; ++i) v.submit(prompts[i], 300, outs[i], /*through=*/i != 0);
    while (!outs[0].done) v.sched.tick();
    v.alloc.states = true;   // a state refused at the others' ends would push the block out
    CHECK(!outs[1].done && !outs[2].done);
    v.drain();
    for (uint32_t i = 0; i < 3; ++i) CHECK_EQ(Served::check(prompts[i], 300, outs[i], /*through=*/i != 0), i == 0);
    kv_alone += v.eng.kv_alone;
    for (uint32_t turn = 0; turn < 2; ++turn) {
      v.forget_sessions();
      Ids next(text.begin(), text.begin() + kBlock);
      for (uint32_t i = 0; i < 5; ++i) next.push_back(kFirst + turn + i);
      Out out;
      v.submit(next, 20, out);
      v.drain();
      CHECK(v.eng.loaded == (turn == 0 ? Ids{} : Ids{kBlock}));
      CHECK_EQ(v.eng.first_blocks, 1u);   // the block is the one the first request left
      Served::check(next, 20, out);
    }
  }
  std::printf("%s: %u requests ended at a block's end with no room for their state, %llu of them with rows of "
              "that block just moved: a later prompt goes on from it\n", trees ? "trees" : "chains", kRounds,
              (unsigned long long)kv_alone);
  CHECK(trees ? kv_alone > 0 : kv_alone == 0);
}

// A page shared from a request whose last run's commit waits: the commit is made first, the request the restore works
// on is selected after it, and every request goes on with its text. One request (its own round's commit) and two (a
// row step's, with no draft behind it).
void shares(bool trees, uint32_t requests) {
  Served v(3, /*pages=*/16, trees);
  v.eng.no_behind = true;
  std::mt19937_64 rng((trees ? 31 : 32) + requests);
  std::vector<Ids> prompts;
  std::vector<Out> outs(requests);
  for (uint32_t i = 0; i < requests; ++i) {
    prompts.push_back(prompt_of(rng, 40 + 9 * i));
    v.submit(prompts[i], 60, outs[i], /*through=*/true);
  }
  // a step that left the commit of every request waiting
  std::vector<uint32_t> waits;
  for (uint32_t n = 0; n < 1000 && waits.size() != requests; ++n) {
    v.sched.tick();
    waits.clear();
    for (uint32_t s = 0; s < 3; ++s)
      if (!v.eng.at_[s].rows.empty()) waits.push_back(s);
  }
  CHECK_EQ(waits.size(), size_t(requests));
  const uint32_t from = waits[0];
  uint32_t to = 0;
  while (std::ranges::contains(waits, to)) ++to;
  v.eng.shares = true;
  CHECK(v.slots.share_page(to, 0, from));
  v.eng.shares = false;
  CHECK(v.eng.at_[from].rows.empty());
  CHECK_EQ(v.eng.cur, to);
  v.drain();
  for (uint32_t i = 0; i < requests; ++i) Served::check(prompts[i], 60, outs[i], /*through=*/true);
  std::printf("%s, %u requests: a page is shared from a request after its last run's commit, the other request "
              "selected\n", trees ? "trees" : "chains", requests);
}

// set_hooked, which the server calls at its start: a prompt's call then ends at the prompt's grid point.
void cuts() {
  MuseStandIn eng(2, 8, false);
  cli::muse::MuseSlotsEngineT<MuseStandIn> slots(eng, kVocab, /*spec_k=*/15, /*hooked=*/false);
  CHECK_EQ(slots.prefill_cut(0, 0, 1500), 1500u);
  slots.set_hooked(true);
  CHECK_EQ(slots.prefill_cut(0, 0, 1500), 1472u);
  CHECK(slots.pass_snaps());
  // one card's call ends at every block; two cards' spans two, so each of its two chunks in flight is one
  const auto walk = [&](bool tp, bool grid) {
    eng.tp = tp;
    eng.grid = grid;
    Ids ends;
    for (uint32_t pos = 0; pos < 11000;) ends.push_back(pos += slots.prefill_cut(0, pos, 11000 - pos));
    return ends;
  };
  CHECK((walk(false, true) == Ids{2048, 4096, 6144, 8192, 10240, 10944, 11000}));
  CHECK((walk(true, true) == Ids{4096, 8192, 10944, 11000}));
  CHECK((walk(true, false) == Ids{4096, 8192, 10240, 11000}));   // no grid point: the last block end
  CHECK_EQ(slots.cut_rows(), 512u);   // beside running answers
  eng.tp = false;
  CHECK_EQ(slots.cut_rows(), 256u);
}

}  // namespace

int main() {
  setenv("B70_ROUND_WAYS", "off", 1);   // every round the way its rule names: the counts below are of those
  cuts();
  for (const bool trees : {false, true}) {
    ends(trees);
    pauses(trees);
    rows_alone(trees);
    shares(trees, 1);
    shares(trees, 2);
  }
  std::printf("muse_rounds_test OK\n");
  return 0;
}
