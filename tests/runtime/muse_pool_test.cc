// The page pool of Muse Glimmer 1.5's global layers under several requests, on one card (8) or two (16):
//   muse_pool_test <snapshot> <dflash_snapshot> <prompts_dir> [--tp] [--w4a8] [--behind]
//
// `--behind`: the next round's draft submitted behind the running row step (behind_rounds.h), nothing else.
// One engine for every part, its pool one segment from the start and one lent to the prompt pass's weight copies. Each
// prompt's ids and the long one's K, V and scales are first taken with that request alone.
//   1. A request on pages that are not next to each other, out of order: the same ids and the same bytes.
//   2. Every request the mode takes writes at once, one row each in a step: each has its lone ids. Its logits row there is
//      bitwise the one of a step of half the requests, and of one more than half (another row list).
//   3. A full pool: a request that asks for more gets nothing, a prompt pass past it throws, and both leave every
//      request as it was.
//   4. A page two requests share: the second goes on from a position inside it, on a copy of its own, to the lone ids,
//      and the first one's bytes stay.
//   5. A request paused (its state and K/V to the host, its pages to another) and resumed on other pages, then beside a
//      second one with drafts: the lone ids. The same with the scheduler's calls, without drafts, with them and seeded,
//      132 ids past the pause (pause_check.h).
//      With the draft trees' kernels also a tree whose rows are stored past the page's end while its deepest row lies
//      before it: refused without the next page, and with it the chain's ids and bytes; a server's plan keeps to the pages held.
//   6. Every request ended: the whole pool is free and zero.
//   7. Prompts read together: four in one pass, then a long one in two parts beside others: every one its lone ids, the
//      long one's K, V and scales the lone ones.
//   8. The pool grows into the weight copies: a prompt on the new pages, read without the copies, has the lone ids and
//      bytes; the segment goes back only once no request holds its pages, and the copies are made again (l0 only).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <memory>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/muse_serve.h"
#include "l0/context.h"
#include "runtime/behind_rounds.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_tp_engine.h"
#include "runtime/pause_check.h"

namespace {
using Ids = std::vector<uint32_t>;
using Bytes = std::vector<uint8_t>;
namespace rm = runtime::muse;
constexpr uint32_t kPage = runtime::kKvPage, kGen = 24, kLong = 2;   // prompt 2 crosses a page
constexpr uint32_t kMaxLen = 40 * kPage, kBase = rm::kPoolSeg;
constexpr uint32_t kCut = 1984;   // a prefix cache hit's restart inside the long prompt's first page

Ids load_ids(const std::string& path) {
  std::ifstream f(path);
  CHECK(f.good());
  Ids ids;
  uint32_t x = 0;
  while (f >> x) ids.push_back(x);
  CHECK(!ids.empty());
  return ids;
}

std::vector<uint32_t> table_of(rm::MuseEngine& e) { return e.page_table(); }
std::vector<uint32_t> table_of(rm::MuseTpEngine& e) {
  const std::vector<uint32_t> t = e.card(0).page_table();
  CHECK(t == e.card(1).page_table());
  return t;
}

// The engine as behind_rounds.h drives one: each request's next id and drafts kept here, since a row step takes the ids
// themselves and a commit its rows' place in the step.
template <class Engine>
struct Behind {
  struct Run {
    uint32_t slot, k;
  };
  Engine& e;
  uint32_t cur = 0;
  Ids next = Ids(e.slots()), row = Ids(e.slots()), kept = Ids(e.slots()), ids = {};
  std::vector<typename Engine::DraftRun> held = {};

  std::vector<typename Engine::DraftRun> with_ids(const std::vector<runtime::TapDrafter::DraftRun>& runs) const {
    std::vector<typename Engine::DraftRun> v;
    for (const auto& r : runs) v.push_back({r.slot, next[r.slot], r.k, r.temperature, r.seed});
    return v;
  }
  bool behind(const std::vector<runtime::TapDrafter::DraftRun>& runs) {
    held = with_ids(runs);
    return e.draft_behind(held);
  }
  void select(uint32_t s) { e.select_slot(cur = s); }
  void reset() { e.reset(); }
  void verify_rows(const std::vector<Run>& runs) {
    std::vector<typename Engine::RowRun> v;
    uint32_t at = 0;
    for (const Run& r : runs) {
      Ids x{next[r.slot]};
      if (r.k) x.insert(x.end(), e.slot_draft(r.slot).ids, e.slot_draft(r.slot).ids + r.k);
      row[r.slot] = at;
      at += r.k + 1;
      v.push_back({r.slot, std::move(x)});
    }
    ids = e.verify_rows(v);
  }
  const uint32_t* rows_ids() const { return ids.data(); }
  void read_rows_logits_into(float* host, uint32_t r0, uint32_t n) { e.read_rows(r0, n, host); }
  void commit(uint32_t j, uint32_t id, bool) {
    e.commit_rows({{cur, kept[cur] = j + 1, row[cur]}});
    next[cur] = id;
  }
  void recommit(uint32_t j, uint32_t id) {
    e.recommit(cur, kept[cur] - (j + 1));
    next[cur] = id;
  }
  bool draft_shut() const { return e.draft_shut(); }
  void draft_go() {
    for (auto& r : held) r.anchor = next[r.slot];
    e.draft_go(held);
  }
  void draft_drop() { e.draft_drop(); }
  void draft_end() { e.draft_end(); }
  size_t state_bytes() const { return e.state_bytes(); }
  void save_state(void* host) { e.save_state(host); }
};

// A step of a draft tree beside a chain, its kept rows moved inside the submission that waits behind it: both requests'
// next drafts, their states and the logits a step from there reads, against the same commits with the draft after them.
// A second such step follows, so the moves' tables are used again.
template <class Engine>
int behind_trees(Engine& eng, const Ids& text) {
  struct Out {
    Ids drafts;
    std::vector<std::vector<uint8_t>> state;
    std::vector<float> logits;
    bool operator==(const Out&) const = default;
  };
  const std::vector<uint8_t> parent = {0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, path = {0, 5, 6, 7, 8};
  const auto go = [&](bool behind) {
    Out o;
    uint32_t at[2] = {700, 650};
    for (uint32_t s = 0; s < 2; ++s) {
      eng.select_slot(s);
      eng.reset();
      eng.prefill(Ids(text.begin(), text.begin() + at[s]));
    }
    const auto drafts = [&] {
      return std::vector<typename Engine::DraftRun>{{0, text[at[0]], 7}, {1, text[at[1]], 7}};
    };
    for (uint32_t step = 0; step < 2; ++step) {
      const uint32_t tree = step, chain = 1 - step;   // the request with the tree
      std::vector<typename Engine::RowRun> v(2);
      Ids x(parent.size(), text[3]);
      for (uint32_t d = 0; d < path.size(); ++d) x[path[d]] = text[at[tree] + d];
      v[tree] = {tree, x, parent};
      v[chain] = {chain, {text[at[chain]], text[at[chain] + 1], text[at[chain] + 2]}};
      if (behind) CHECK(eng.draft_behind(drafts()));
      eng.verify_rows(v);
      CHECK_EQ(eng.draft_shut(), behind);
      std::vector<typename Engine::CommitRun> keep(2);
      keep[tree] = {tree, uint32_t(path.size()), tree == 0 ? 0u : 3u, path};
      keep[chain] = {chain, 2, chain == 0 ? 0u : uint32_t(parent.size())};
      eng.commit_rows(keep);
      at[tree] += uint32_t(path.size());
      at[chain] += 2;
      if (behind) {
        eng.draft_go(drafts());
        eng.draft_end();
      } else {
        eng.draft_rows(drafts());
      }
      for (uint32_t s = 0; s < 2; ++s) o.drafts.insert(o.drafts.end(), eng.slot_draft(s).ids, eng.slot_draft(s).ids + 7);
    }
    for (uint32_t s = 0; s < 2; ++s) {
      eng.select_slot(s);
      o.state.emplace_back(eng.state_bytes());
      eng.save_state(o.state.back().data());
    }
    eng.verify_rows({{0, {text[at[0]], text[at[0] + 1]}}, {1, {text[at[1]], text[at[1] + 1]}}}, &o.logits);
    return o;
  };
  const Out after = go(false), held = go(true);
  std::printf("behind: a draft tree beside a chain, twice: %s\n",
              after.drafts != held.drafts   ? "the drafts DIFFER"
              : after.state != held.state   ? "a state DIFFERS"
              : after.logits != held.logits ? "the next step's logits DIFFER"
                                            : "the drafts, states and logits of drafts after the commits");
  return after == held ? 0 : 1;
}

// Two requests at K 7, four at K 3 and, where the build holds the 32-row lists, eight.
template <class Engine>
int run_behind(Engine& eng, const std::string& dflash, const std::string& pdir) {
  const Ids lng = load_ids(pdir + "/muse_long.ids");
  eng.attach_drafter(dflash);
  Behind<Engine> b{eng};
  const size_t ring = (eng.is_tp() ? 2 : 1) * eng.drafter()->ring_bytes();
  using Runs = std::vector<runtime::TapDrafter::DraftRun>;
  int bad = 0;
  for (const auto& [n, k] : {std::pair{2u, 7u}, {4u, 3u}, {8u, 3u}}) {
    if (n * (k + 1) > eng.max_rows() || eng.draft_pass_rows(Ids(n, k)) == 0) {
      std::printf("behind: no list of this build takes %u requests at K %u\n", n, k);
      continue;
    }
    bad += runtime::behind_rounds(
        b, n, {Ids(n, k), Ids(n, 1)}, ring, eng.desc().vocab, eng.desc().vocab,
        [&](uint32_t s) { b.next[s] = eng.prefill(Ids(lng.begin() + 100 * s, lng.begin() + 100 * s + 700)); },
        [&](const Runs& d) { eng.draft_rows(b.with_ids(d)); }, [&](const Runs& d) { return b.behind(d); },
        [&](uint32_t s) -> const runtime::dflash::DFlashDraftOut& { return eng.slot_draft(s); });
  }
  if (eng.takes_trees(16) && eng.draft_pass_rows({7, 7}) != 0) bad += behind_trees(eng, lng);
  std::printf("muse_pool_test --behind: %s\n", bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}

template <class Engine>
void run(Engine& eng, const std::string& dflash, const std::string& pdir, uint32_t n_slots, uint32_t pages) {
  const std::vector<Ids> prompts = {load_ids(pdir + "/muse_prose.ids"), load_ids(pdir + "/muse_code.ids"),
                                    load_ids(pdir + "/muse_long.ids"), load_ids(pdir + "/muse_cjk.ids")};
  const Ids& lng = prompts[kLong];
  CHECK(lng.size() > kPage + kGen && lng.size() + kGen < 2 * kPage);
  eng.attach_drafter(dflash);
  cli::muse::MuseSlotsEngineT<Engine> slots(eng, eng.desc().vocab, /*spec_k=*/7, /*hooked=*/false);
  const bool lends = !eng.pf_w4a8();
  CHECK_EQ(slots.kv_pool_pages(), pages);
  CHECK_EQ(slots.kv_pool_ceiling(0), pages + (lends ? rm::kPoolSeg : 0));
  CHECK_EQ(slots.slot_max_len(0), eng.max_len());
  server::Sampling greedy{};
  greedy.greedy = true;
  std::mt19937_64 rng(1);

  const auto read = [&](uint32_t s, const Ids& ids, uint32_t from, uint32_t to) {
    CHECK(slots.take_pages(s, to));
    const bool last = to == ids.size();
    slots.prefill({{s, ids.data() + from, to - from, last, false, last ? &greedy : nullptr, 0}});
  };
  const auto start = [&](uint32_t s, const Ids& ids) {
    slots.reset(s);
    read(s, ids, 0, uint32_t(ids.size()));
  };
  // `n` steps of one row each for the requests of `who`; their ids are appended to out[i]
  const auto write = [&](const std::vector<uint32_t>& who, uint32_t n, std::vector<Ids>& out) {
    out.resize(who.size());
    for (uint32_t t = 0; t < n; ++t) {
      std::vector<server::BatchEngineIface::Row> rows;
      for (uint32_t s : who) {
        CHECK(slots.take_pages(s, slots.pos(s) + 1));
        rows.push_back({s, &greedy, &rng});
      }
      const Ids got = slots.step_batch(rows);
      CHECK_EQ(got.size(), who.size());
      for (size_t i = 0; i < who.size(); ++i) out[i].push_back(got[i]);
    }
  };
  const auto kv = [&](uint32_t s, uint32_t to) {
    Bytes b(slots.kv_bytes(to));
    slots.save_kv(s, 0, to, b.data());
    return b;
  };
  const auto state = [&](uint32_t s) {
    Bytes b(slots.state_bytes());
    slots.save_state(s, b.data());
    return b;
  };

  // the lone runs, on request 0
  std::vector<Ids> ref(prompts.size());
  Bytes cut_state, ref_kv;
  const uint32_t end = uint32_t(lng.size()) + kGen;
  for (uint32_t p = 0; p < prompts.size(); ++p) {
    std::vector<Ids> out;
    if (p == kLong) {
      slots.reset(0);
      read(0, lng, 0, kCut);
      cut_state = state(0);
      read(0, lng, kCut, uint32_t(lng.size()));
    } else {
      start(0, prompts[p]);
    }
    write({0}, kGen, out);
    ref[p] = out[0];
    if (p == kLong) ref_kv = kv(0, end);
  }
  slots.reset(0);
  CHECK_EQ(slots.pages_free(), pages);

  // 1. request 5 on pages 2, 0: requests 0 and 2 took and gave back a page each around request 1's
  for (uint32_t s : {0u, 1u, 2u}) CHECK(slots.take_pages(s, 1));
  slots.reset(0);
  slots.reset(2);
  start(5, lng);
  {
    const std::vector<uint32_t> t = table_of(eng);
    const uint32_t per = eng.max_len() / kPage;
    CHECK_EQ(slots.pages_held(5), 2u);
    CHECK(t[5 * per + 1] != t[5 * per] + 1);
    std::vector<Ids> out;
    write({5}, kGen, out);
    CHECK(out[0] == ref[kLong]);
    CHECK(kv(5, end) == ref_kv);
    std::printf("  [PASS] pages %u, %u of the pool: the lone ids and bytes\n", t[5 * per], t[5 * per + 1]);
  }

  // 2. every request at once
  for (uint32_t s = 0; s < n_slots; ++s) slots.reset(s);
  std::vector<uint32_t> all(n_slots);
  for (uint32_t s = 0; s < n_slots; ++s) start(all[s] = s, prompts[s % prompts.size()]);
  CHECK(slots.take_pages(0, slots.pages_free() * kPage));   // it holds one: all but one are taken
  CHECK_EQ(slots.pages_free(), 1u);
  std::vector<Ids> got;
  write(all, kGen / 2, got);

  // 3. the pool is full but for a page
  {
    const std::vector<uint32_t> t = table_of(eng);
    CHECK(!slots.take_pages(1, 2 * kPage + 1));   // two more, one free
    CHECK_EQ(slots.pages_held(1), 1u);
    CHECK_EQ(slots.pages_free(), 1u);
    Ids twice = lng;   // three pages more
    twice.insert(twice.end(), lng.begin(), lng.end());
    bool threw = false;
    try {
      slots.prefill({{1, twice.data(), uint32_t(twice.size()), true, false, &greedy, 0}});
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("no free page") != std::string::npos;
    }
    CHECK(threw);
    CHECK(table_of(eng) == t);
  }
  write(all, kGen - kGen / 2, got);
  for (uint32_t s = 0; s < n_slots; ++s) CHECK(got[s] == ref[s % prompts.size()]);
  std::printf("  [PASS] %u requests in one step, the pool full: every one its lone ids\n", n_slots);

  // 4. request 3 shares request 2's first page and goes on inside it
  slots.reset(3);
  slots.load_state(3, cut_state.data(), kCut);
  CHECK(slots.share_page(3, 0, 2));
  CHECK(!slots.share_page(3, 0, 2));   // its next page is number 1
  CHECK_EQ(slots.pages_held(3), 1u);
  slots.reset(0);
  read(3, lng, kCut, uint32_t(lng.size()));
  got.clear();
  write({3}, kGen, got);
  CHECK(got[0] == ref[kLong]);
  CHECK(kv(3, end) == ref_kv);
  CHECK(kv(2, end) == ref_kv);
  std::printf("  [PASS] a shared page written from %u on: a copy, both requests' bytes the lone ones\n", kCut);

  // 5. request 2 paused after four ids, its pages taken by request 0, resumed on others
  slots.reset(3);
  start(2, lng);
  got.clear();
  write({2}, 4, got);
  const uint32_t at = slots.pos(2), next = *slots.pending_id(2, greedy);
  const Bytes at_state = state(2), at_kv = kv(2, at);
  const std::vector<uint32_t> before = table_of(eng);
  slots.reset(2);
  start(0, lng);
  CHECK(slots.take_pages(2, at));
  slots.load_state(2, at_state.data(), at);
  slots.load_kv(2, 0, at, at_kv.data());
  const uint32_t row = 2 * (eng.max_len() / kPage);   // request 2's part of the table
  CHECK(table_of(eng)[row] != before[row]);
  slots.adapter(2).set_pending_next(next);
  std::vector<Ids> two = {{}, got[0]};
  while (two[0].size() < kGen || two[1].size() < kGen) {
    for (uint32_t s : {0u, 2u}) CHECK(slots.take_pages(s, slots.pos(s) + 8));
    const auto runs = slots.step_spec({{0, &greedy, &rng, 7}, {2, &greedy, &rng, 7}});
    for (uint32_t i = 0; i < 2; ++i) two[i].insert(two[i].end(), runs[i].begin(), runs[i].end());
  }
  for (Ids& ids : two) {
    ids.resize(kGen);
    CHECK(ids == ref[kLong]);
  }
  std::printf("  [PASS] a request paused at %u and resumed on other pages, then drafting beside another\n", at);

  // the plain step of every request against steps of half of them and of one more than half, from the same positions
  {
    for (uint32_t s = 0; s < n_slots; ++s) {
      start(s, prompts[s % prompts.size()]);
      CHECK(slots.take_pages(s, slots.pos(s) + 1));
    }
    const size_t vocab = eng.desc().vocab;
    const auto step = [&](uint32_t from, uint32_t to) {
      std::vector<rm::MuseEngine::RowRun> runs;
      for (uint32_t s = from; s < to; ++s) runs.push_back({s, {ref[s % prompts.size()][0]}});
      std::vector<float> logits;
      eng.verify_rows(runs, &logits);
      CHECK_EQ(logits.size(), (to - from) * vocab);
      return logits;
    };
    const uint32_t half = n_slots / 2;
    const std::vector<float> every = step(0, n_slots);
    uint32_t others = 0;
    for (const auto& [from, to] : {std::pair{0u, half}, {half, n_slots}, {0u, half + 1}, {half - 1, n_slots}}) {
      const std::vector<float> some = step(from, to);
      for (uint32_t s = from; s < to; ++s) {
        const float *a = every.data() + s * vocab, *b = some.data() + (s - from) * vocab;
        if (std::memcmp(a, b, vocab * sizeof(float)) == 0) continue;
        float most = 0;
        for (size_t i = 0; i < vocab; ++i) most = std::max(most, std::abs(a[i] - b[i]));
        std::fprintf(stderr, "request %u's logits in the step of %u are not those in one of %u: up to %.6g apart\n", s,
                     n_slots, to - from, double(most));
        ++others;
      }
    }
    CHECK_EQ(others, 0u);
    std::printf("  [PASS] %u requests' plain step: every logits row the one of a step of %u and of %u\n", n_slots, half,
                half + 1);
  }

  for (uint32_t s = 0; s < n_slots; ++s) slots.reset(s);
  CHECK(pause_check::run(slots, prompts[1], prompts[0], 7));

  if (eng.takes_trees(16)) {   // 12 rows from kPage - 8 on: stored up to kPage + 3, the deepest at position kPage - 5
    const Ids head(lng.begin(), lng.begin() + kPage - 8);
    const uint32_t at = uint32_t(head.size());
    const std::vector<uint8_t> parent = {0, 0, 0, 0, 0, 0, 0, 0, 0, 8, 9, 0}, path = {0, 8, 9};
    Ids rows(parent.size(), lng[1]);
    rows[0] = lng[at];
    rows[8] = lng[at + 1];
    rows[9] = lng[at + 2];
    // three ids of the prompt by a verify, then the rest of it by a pass, and the ids after it
    const auto go_on = [&](uint32_t next) {
      slots.adapter(0).set_pending_next(next);
      read(0, lng, at + 3, uint32_t(lng.size()));
      std::vector<Ids> out;
      write({0}, kGen, out);
      return std::pair{out[0], kv(0, end)};
    };
    for (uint32_t s = 0; s < n_slots; ++s) slots.reset(s);
    start(0, head);
    const Ids chain = eng.verify_rows({{0, {lng[at], lng[at + 1], lng[at + 2]}}});
    eng.commit_rows({{0, 3, 0}});
    const auto want = go_on(chain[2]);
    start(0, head);
    start(1, prompts[0]);
    CHECK(slots.take_pages(1, (slots.pages_free() + 1) * kPage));   // no page left
    CHECK_EQ(slots.pages_free(), 0u);
    CHECK_EQ(slots.pages_held(0), 1u);
    CHECK_EQ(cli::tree_room(eng, 0, at, /*k=*/3, /*room=*/15), 7u);
    const std::vector<uint32_t> t = table_of(eng);
    bool threw = false;
    try {
      (void)eng.verify_rows({{0, rows, parent}});
    } catch (const std::runtime_error& e) {
      threw = std::string(e.what()).find("no free page") != std::string::npos;
    }
    CHECK(threw && table_of(eng) == t);
    slots.reset(1);
    const Ids tree = eng.verify_rows({{0, rows, parent}});
    CHECK_EQ(slots.pages_held(0), 2u);
    CHECK_EQ(tree[9], chain[2]);
    eng.commit_rows({{0, 3, 0, path}});
    CHECK(go_on(tree[9]) == want);
    std::printf("  [PASS] a draft tree over the page's end: refused without the page, the chain's ids and bytes with it\n");
  }

  // 6. nothing left behind
  for (uint32_t s = 0; s < n_slots; ++s) slots.reset(s);
  CHECK_EQ(slots.pages_free(), pages);
  uint32_t seen = 0;
  for (uint32_t s = 0; s < n_slots && slots.pages_free() != 0; ++s) {
    const uint32_t n = std::min(eng.max_len() / kPage, slots.pages_free());
    CHECK(slots.take_pages(s, n * kPage));
    const Bytes b = kv(s, n * kPage);
    CHECK(std::ranges::all_of(b, [](uint8_t x) { return x == 0; }));
    seen += n;
  }
  std::printf("  [PASS] every request ended: %u of %u pages free, %u read back as zeros\n", pages, pages, seen);
  for (uint32_t s = 0; s < n_slots; ++s) slots.reset(s);

  // 7. one pass over several prompts
  {
    struct Part {
      uint32_t slot, prompt, from, to, reach;
    };
    const auto pass = [&](const std::vector<Part>& parts) {
      std::vector<server::BatchEngineIface::Chunk> chunks;
      for (const Part& p : parts) {
        const Ids& ids = prompts[p.prompt];
        const bool last = p.to == ids.size();
        if (p.from == 0) slots.reset(p.slot);
        CHECK(slots.take_pages(p.slot, p.to));
        server::BatchEngineIface::Chunk c{p.slot, ids.data() + p.from, p.to - p.from, last, false,
                                          last ? &greedy : nullptr};
        c.cut_end = p.reach;
        chunks.push_back(c);
      }
      slots.prefill(chunks);
    };
    const auto size = [&](uint32_t p) { return uint32_t(prompts[p].size()); };
    pass({{0, 0, 0, size(0), 0}, {1, 1, 0, size(1), 0}, {2, 2, 0, size(2), 0}, {3, 3, 0, size(3), 0}});
    std::vector<Ids> out;
    write({0, 1, 2, 3}, kGen, out);
    for (uint32_t p = 0; p < 4; ++p) CHECK(out[p] == ref[p]);
    CHECK(kv(2, end) == ref_kv);
    pass({{4, 1, 0, size(1), 0}, {5, kLong, 0, 1024, size(kLong)}});
    pass({{5, kLong, 1024, size(kLong), size(kLong)}, {6, 0, 0, size(0), 0}});
    std::vector<Ids> two(3);
    while (two[0].size() < kGen || two[1].size() < kGen || two[2].size() < kGen) {
      for (uint32_t s : {4u, 5u, 6u}) CHECK(slots.take_pages(s, slots.pos(s) + 4));
      const auto runs = slots.step_spec({{4, &greedy, &rng, 3}, {5, &greedy, &rng, 3}, {6, &greedy, &rng, 3}});
      for (uint32_t i = 0; i < 3; ++i) two[i].insert(two[i].end(), runs[i].begin(), runs[i].end());
    }
    const uint32_t of[3] = {1, kLong, 0};
    for (uint32_t i = 0; i < 3; ++i) {
      two[i].resize(kGen);
      CHECK(two[i] == ref[of[i]]);
    }
    std::printf("  [PASS] four prompts in one pass, and one in two parts beside others: the lone ids\n");
    for (uint32_t s = 0; s < 7; ++s) slots.reset(s);
  }

  // 7b. a snapshot point inside a pass, the prompt's grid point: the state there is a call's that ends there, the drafter's
  // ring included, alone and beside another prompt, and the prompt goes on with the lone ids and bytes
  {
    const uint32_t n = uint32_t(lng.size()), snap = uint32_t(runtime::prefill_grid_point(n)), other = uint32_t(prompts[1].size());
    CHECK(snap > rm::kDflashRing && snap < n);
    slots.reset(0);
    read(0, lng, 0, snap);
    const Bytes want = state(0);
    for (const bool beside : {false, true}) {
      slots.reset(1);
      slots.reset(2);
      CHECK(slots.take_pages(1, n) && slots.take_pages(2, other));
      server::BatchEngineIface::Chunk c{1, lng.data(), n, true, false, &greedy};
      c.snap = c.reach = snap;
      std::vector<server::BatchEngineIface::Chunk> chunks;
      if (beside) chunks.push_back({2, prompts[1].data(), other, true, false, &greedy});
      chunks.push_back(c);
      slots.prefill(chunks);
      const Bytes end_state = state(1);
      slots.snap_view(1, true);
      CHECK(state(1) == want);
      slots.snap_view(1, false);
      CHECK(end_state != want && state(1) == end_state);
      std::vector<Ids> out;
      write({1}, kGen, out);
      CHECK(out[0] == ref[kLong]);
      CHECK(kv(1, end) == ref_kv);
    }
    std::printf("  [PASS] a snapshot point at %u inside a pass of %u rows: the state of a call that ends there\n", snap, n);
    for (uint32_t s = 0; s < 3; ++s) slots.reset(s);
  }

  // 8. the second segment
  if (!lends) return;
  const size_t copies = eng.lent_copy_bytes();
  CHECK(copies > 0);
  CHECK(slots.take_pages(1, (pages - 1) * kPage));
  CHECK(!slots.take_pages(0, end));   // two, one free
  CHECK(slots.borrow_pages(0));
  CHECK(!slots.borrow_pages(0));      // the pool's most
  CHECK_EQ(slots.kv_pool_pages(), pages + rm::kPoolSeg);
  CHECK_EQ(slots.pages_borrowed(0), rm::kPoolSeg);
  CHECK_EQ(eng.lent_copy_bytes(), size_t(0));
  const auto alone = [&](const char* what) {
    start(0, lng);
    std::vector<Ids> out;
    write({0}, kGen, out);
    CHECK(out[0] == ref[kLong]);
    CHECK(kv(0, end) == ref_kv);
    std::printf("  [PASS] %s: the lone ids and bytes\n", what);
  };
  alone("a prompt on a page of the segment the weight copies left");
  CHECK_EQ(slots.pages_in_last(0), 1u);
  CHECK_EQ(eng.lent_copy_bytes(), size_t(0));
  CHECK(!slots.give_back_pages(0));   // request 0 holds a page of it
  slots.reset(0);
  CHECK(slots.give_back_pages(0));
  CHECK_EQ(slots.kv_pool_pages(), pages);
  slots.reset(1);
  alone("the segment back, its weight copies made again");
  CHECK_EQ(eng.lent_copy_bytes(), copies);
}

}  // namespace

int main(int argc, char** argv) {
  std::vector<std::string> args(argv + 1, argv + argc);
  const bool tp = std::erase(args, "--tp") != 0, w4a8 = std::erase(args, "--w4a8") != 0,
             behind = std::erase(args, "--behind") != 0;
  if (args.size() != 3) {
    std::fprintf(stderr, "usage: muse_pool_test <snapshot> <dflash_snapshot> <prompts_dir> [--tp] [--w4a8] [--behind]\n");
    return 77;
  }
  for (int i : {0, 1})
    if (args[i].empty() || !std::filesystem::exists(args[i] + "/config.json")) {
      std::printf("muse_pool_test: SKIP (no snapshot)\n");
      return 77;
    }
  const uint32_t n = rm::max_seqs(tp ? 2 : 1), pages = kBase + (w4a8 ? 0 : rm::kPoolSeg), base = w4a8 ? 0 : kBase;
  const uint32_t len = std::min(kMaxLen, pages * kPage);   // the int8 pass has no segment to lend: a request fits the base
  l0::Context d0(0);
  // deterministic, where a server's default is not: the parts compare a prompt read in cuts with one read whole, and the
  // int8 pass keeps its rows' bits across a cut only so
  if (!tp) {
    rm::MuseEngine eng(d0, args[0], len, /*taps=*/false, w4a8, /*deterministic=*/true, n, pages, base);
    eng.set_weight_cache_budget(0);   // the copies in the segment only
    if (behind) return run_behind(eng, args[1], args[2]);
    run(eng, args[1], args[2], n, kBase);
  } else {
    if (l0::Context::gpu_count() < 2) {
      std::printf("muse_pool_test: SKIP (--tp needs two cards)\n");
      return 77;
    }
    l0::Context d1(d0, 1);
    rm::MuseTpEngine eng(d0, d1, args[0], len, /*taps=*/false, w4a8, /*deterministic=*/true, n, pages, base);
    eng.set_weight_cache_budget(0, 0);
    if (behind) return run_behind(eng, args[1], args[2]);
    run(eng, args[1], args[2], n, kBase);
  }
  std::printf("muse_pool_test OK (%s, %u requests, %u pages)\n", tp ? "tp" : "one card", n, pages);
  return 0;
}
