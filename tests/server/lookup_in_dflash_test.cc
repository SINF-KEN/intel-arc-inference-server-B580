// server::LookupInDFlash - the ENTER / STAY / EXIT transitions on scripted acceptances,
// the window filter (a match whose source is inside the drafter's window never enters), the full-depth K and its caps
// (max_k, the engine's cap, a boundary); wide runs (HOT) and confirmed candidates; earned
// width; the head's round as the price of a lookup verify (lookup inside MTP). Host only.
#include <chrono>
#include <cstdint>
#include <filesystem>
#include <thread>
#include <cstdio>
#include <vector>

#include "check.h"
#include "server/lookup_in_dflash.h"
#include "server/prompt_lookup.h"
#include "server/session_record.h"

namespace {

using server::HeadRound;
using server::LookupInDFlash;
using server::LookupInDFlashOptions;
using server::PromptLookup;

// `far` fresh ids, then a gap of `gap` other fresh ids, then the first `copied` ids of `far` again: the context's
// tail matches the far span with length `copied` (source at 0 .. copied - 1, continuation at `copied`).
PromptLookup context(uint32_t far, uint32_t gap, uint32_t copied) {
  PromptLookup m;
  for (uint32_t i = 0; i < far; ++i) m.append(1000 + i);
  for (uint32_t i = 0; i < gap; ++i) m.append(100000 + i);
  for (uint32_t i = 0; i < copied; ++i) m.append(1000 + i);
  return m;
}

LookupInDFlashOptions opts(uint32_t window, uint32_t max_k) {
  LookupInDFlashOptions o;
  o.window = window;
  o.max_k = max_k;
  return o;
}

void store_is_second_and_one_step_late() {
  using namespace std::chrono_literals;
  auto base = (std::filesystem::temp_directory_path() / "lookup_policy_test-XXXXXX").string();
  CHECK(mkdtemp(base.data()) != nullptr);
  setenv("XDG_CACHE_HOME", base.c_str(), 1);
  const std::string vocab = "ba4baead3835e2e8";
  const std::string dir = server::SessionRecord::store_dir(vocab);
  std::vector<uint32_t> repeat;
  for (uint32_t i = 1000; i < 1025; ++i) repeat.push_back(i);
  std::vector<uint32_t> stored(repeat.begin(), repeat.begin() + 8);
  stored.push_back(1008);
  for (uint32_t i = 2000; i < 2020; ++i) stored.push_back(i);
  {
    server::SessionRecord rec(vocab, "test");
    rec.record(stored, {});
    std::vector<uint32_t> changed{1002, 1003, 1004, 1005, 1006, 1007, 1008, 2000, 2001, 2002, 42};
    for (uint32_t i = 2200; i < 2220; ++i) changed.push_back(i);
    rec.record(changed, {});
  }
  server::session_store_build(dir, 7, {});
  auto store = server::SessionStore::open(dir + "store.ngs", vocab);
  auto wait = [](const server::SessionStore::Client& client) {
    const auto deadline = std::chrono::steady_clock::now() + 2s;
    while (!client.ready() && std::chrono::steady_clock::now() < deadline)
      std::this_thread::sleep_for(1ms);
    CHECK(client.ready());
  };

  auto client = store->client();
  LookupInDFlash p(opts(16, 3));
  p.reset(client);
  PromptLookup m;
  m.append(std::vector<uint32_t>(repeat.begin(), repeat.begin() + 8));
  CHECK(p.propose(m).empty());
  wait(client);
  m.append(1008);
  CHECK(p.propose(m) == (std::vector<uint32_t>{2000, 2001, 2002}));
  p.observe(3, 3);
  CHECK_EQ(p.session_counts.entries, 1u);
  CHECK_EQ(p.session_counts.accepted, 3u);
  wait(client);
  m.append(42);  // the committed ids diverged from the earlier answer
  CHECK(p.propose(m).empty());

  LookupInDFlashOptions mtp = opts(0, 3);
  mtp.wide_k = 15;
  LookupInDFlash head(mtp);
  head.reset(client = store->client(), true);
  m.clear();
  m.append(std::vector<uint32_t>(repeat.begin(), repeat.begin() + 8));
  CHECK(head.propose(m).empty());
  wait(client);
  m.append(1008);
  CHECK(head.propose(m).empty());
  const auto candidate = head.candidate(m);
  CHECK_EQ(candidate.size(), 15u);
  CHECK_EQ(candidate.front(), 2000u);
  CHECK_EQ(head.session_counts.entries, 0u);
  head.confirmed();
  head.observe(15, 3);
  CHECK_EQ(head.session_counts.entries, 1u);
  CHECK_EQ(head.session_counts.drafted, 15u);
  wait(client);
  m.append(std::vector<uint32_t>{2000, 2001, 2002, 42});
  CHECK(head.propose(m).empty());
  // A different store occurrence after a correction must earn its own confirmation.
  const auto replacement = head.candidate(m);
  CHECK_EQ(replacement.size(), 15u);
  CHECK_EQ(replacement.front(), 2200u);
  CHECK_EQ(head.session_counts.entries, 1u);

  // Earlier answers do not override an ENTER match from the request.
  p.reset(client = store->client());
  PromptLookup local = context(17, 64, 7);
  CHECK(p.propose(local).empty());
  wait(client);
  local.append(1007);
  CHECK(p.propose(local) == (std::vector<uint32_t>{1008, 1009, 1010}));
  CHECK_EQ(p.session_counts.entries, 0u);
  std::filesystem::remove_all(base);
}

void enter_needs_eight_beyond_the_window() {
  // 8 copied ids, the source 64 + 8 back: beyond a window of 16 - enters, K 7 drafts = the far span's continuation.
  {
    LookupInDFlash p(opts(16, 7));
    const PromptLookup m = context(64, 64, 8);
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(7));
    for (uint32_t i = 0; i < 7; ++i) CHECK_EQ(d[i], 1008 + i);
    CHECK(p.in_lookup());
    CHECK_EQ(p.enters, uint64_t(1));
  }
  // 7 copied ids: below ENTER's 8.
  {
    LookupInDFlash p(opts(16, 7));
    CHECK(p.propose(context(64, 64, 7)).empty());
    CHECK(!p.in_lookup());
  }
  // The source inside the window: the far span starts at 0, the context is 64 + 4 + 8 = 76 long, a window of 2048
  // covers it all - DFlash sees the text itself, no lookup.
  {
    LookupInDFlash p(opts(2048, 7));
    CHECK(p.propose(context(64, 4, 8)).empty());
    CHECK(!p.in_lookup());
  }
  // The boundary of the window: the continuation's source is position 8 (e = 7); the pending id is the last one, at
  // pos = size() - 1. It enters iff 8 < pos - window.
  for (uint32_t gap : {0u, 1u, 2u, 40u}) {
    const PromptLookup m = context(64, gap, 8);
    const uint32_t window = uint32_t(m.size()) - 1 - 9;   // pos - window = 9: 8 < 9 enters
    LookupInDFlash in(opts(window, 7)), out(opts(window + 1, 7));
    CHECK(!in.propose(m).empty());
    CHECK(out.propose(m).empty());
  }
  std::printf("ENTER: >= 8 ids, the source beyond the window (boundary exact)\n");
}

void stay_and_exit() {
  LookupInDFlash p(opts(16, 7));
  const PromptLookup m = context(200, 64, 8);
  CHECK(!p.propose(m).empty());
  p.observe(7, 7);
  CHECK(p.in_lookup());
  p.observe(7, 3);   // >= 3 stays
  CHECK(p.in_lookup());
  p.observe(2, 2);   // fewer than 3 verified, all kept: stays
  CHECK(p.in_lookup());
  p.observe(7, 2);   // below 3: exit
  CHECK(!p.in_lookup());
  CHECK_EQ(p.exits, uint64_t(1));
  // Re-entry on the next proposal when the match still holds.
  CHECK(!p.propose(m).empty());
  CHECK_EQ(p.enters, uint64_t(2));
  p.observe(1, 0);   // the only draft rejected: exit
  CHECK(!p.in_lookup());
  // In lookup but the match is gone (the context diverged): exit at the proposal, no drafts.
  LookupInDFlash q(opts(16, 7));
  PromptLookup mm = context(200, 64, 8);
  CHECK(!q.propose(mm).empty());
  q.observe(7, 7);
  mm.append(424242);   // a fresh id: no match at all
  CHECK(q.propose(mm).empty());
  CHECK(!q.in_lookup());
  CHECK_EQ(q.exits, uint64_t(1));
  CHECK_EQ(q.iterations, uint64_t(1));
  CHECK_EQ(q.drafted, uint64_t(7));
  CHECK_EQ(q.accepted, uint64_t(7));
  // STAY's match bar is 3, ENTER's 8: a 4-id far match continues a hot lookup but does not start one.
  {
    LookupInDFlash hot(opts(16, 7)), cold(opts(16, 7));
    CHECK(!hot.propose(context(200, 64, 8)).empty());
    hot.observe(7, 7);
    const PromptLookup four = context(200, 64, 4);
    CHECK_EQ(hot.propose(four).size(), size_t(7));
    CHECK(hot.in_lookup());
    CHECK(cold.propose(four).empty());
    hot.observe(7, 1);   // exit
    CHECK(hot.propose(four).empty());   // re-entry needs 8 again
    CHECK(!hot.in_lookup());
    const PromptLookup two = context(200, 64, 2);
    LookupInDFlash hot2(opts(16, 7));
    CHECK(!hot2.propose(context(200, 64, 8)).empty());
    hot2.observe(7, 7);
    CHECK(hot2.propose(two).empty());   // below STAY's 3: exit
    CHECK(!hot2.in_lookup());
  }
  std::printf("STAY >= 3 kept (or every draft of fewer) and a match >= 3, EXIT otherwise; re-entry needs 8\n");
}

// first_match 12: a match of 8..11 does not enter before the request has copied.
void first_match() {
  LookupInDFlashOptions o = opts(16, 7);
  o.first_match = 12;
  LookupInDFlash p(o);
  const PromptLookup eleven = context(200, 64, 11), twelve = context(200, 64, 12), eight = context(200, 64, 8);
  CHECK(p.propose(eleven).empty());
  CHECK_EQ(p.propose(twelve).size(), size_t(7));
  p.observe(7, 1);                          // a false entry: its first verify kept fewer than 3
  CHECK(p.propose(eleven).empty());
  CHECK(!p.propose(twelve).empty());
  p.observe(7, 7);                          // one verify kept whole is not a copy yet
  p.observe(7, 1);
  CHECK(!p.in_lookup());
  CHECK(p.propose(eleven).empty());
  CHECK(!p.propose(twelve).empty());
  p.observe(7, 7);
  p.observe(7, 7);                          // the second one is
  p.observe(7, 1);                          // the copy's end: the next one enters at 8
  CHECK(!p.in_lookup());
  CHECK_EQ(p.propose(eight).size(), size_t(7));
  p.observe(7, 0);                          // a false entry again
  CHECK(p.propose(eleven).empty());
  CHECK(!p.propose(twelve).empty());
  p.observe(7, 7);
  p.observe(7, 7);
  p.reset();                                // the next request starts at 12
  CHECK(p.propose(eleven).empty());
  std::printf("first_match: 12 ids until the request has copied, then 8, 12 again after a false entry\n");
}

// A copy priced against the drafter at the same rows (the scheduler's several requests, 3 drafts a row): replayed over a
// text of 600 ids copied as it is, and copied with a name of two ids changed every `every` ids, beside a drafter that
// misses one id of `miss`. The copy as it is runs on lookup alone; the one with changed names takes at most
// 3 % more rounds than the drafter does by itself (the few lookup verifies that show it breaks off).
void priced_copies() {
  constexpr uint32_t kRow = 3;
  const auto rounds = [](uint32_t every, uint32_t miss, bool lookup, uint32_t* looked) {
    PromptLookup m;
    std::vector<uint32_t> source, answer;
    for (uint32_t i = 0; i < 600; ++i) source.push_back(3000 + i);
    for (uint32_t i = 0; i < 600; ++i)
      answer.push_back(every != 0 && i % every >= every - 2 ? 9000 + i % every : source[i]);
    std::vector<uint32_t> prompt = source;
    for (uint32_t i = 0; i < 40; ++i) prompt.push_back(100 + i);
    m.append(prompt);
    LookupInDFlashOptions o = opts(16, 7);
    o.first_match = LookupInDFlash::kFirstMatch;
    LookupInDFlash p(o);
    const HeadRound drafter{kRow, 1.0, [](uint32_t) { return 1.0; }};
    uint32_t n = 0;
    for (size_t at = 0; at < answer.size(); ++n) {   // `at`: the pending id
      m.append(std::vector<uint32_t>{answer[at]});
      const std::vector<uint32_t> d = lookup ? p.propose(m, kRow, &drafter) : std::vector<uint32_t>{};
      uint32_t kept = 0;
      if (!d.empty()) {
        while (kept < d.size() && at + 1 + kept < answer.size() && d[kept] == answer[at + 1 + kept]) ++kept;
        p.observe(uint32_t(d.size()), kept);
        ++*looked;
      } else {
        while (kept < kRow && at + 1 + kept < answer.size() && (at + 1 + kept) % miss != 0) ++kept;
        p.observe_head(kRow, kept);
      }
      m.append(std::vector<uint32_t>(answer.begin() + long(at) + 1, answer.begin() + long(at + 1 + kept)));
      at += kept + 1;
    }
    return n;
  };
  for (const uint32_t miss : {5u, 11u, 23u}) {
    uint32_t none = 0, copied = 0;
    const uint32_t drafter = rounds(0, miss, false, &none), copy = rounds(0, miss, true, &copied);
    CHECK(copy < drafter && copied > 9 * copy / 10);
    std::printf("priced: a drafter that misses one id of %u, rounds alone %u; a verbatim copy %u (%u by lookup)", miss,
                drafter, copy, copied);
    for (const uint32_t every : {8u, 14u, 30u}) {
      uint32_t looked = 0;
      const uint32_t renamed = rounds(every, miss, true, &looked);
      std::printf("; a name changed every %u: %u (%u)", every, renamed, looked);
      CHECK(100 * renamed <= 103 * drafter);
    }
    std::printf("\n");
  }
}

void k_caps() {
  // max_k 3, then the engine's cap 2, then a boundary 4 ids after the source.
  {
    LookupInDFlash p(opts(16, 3));
    CHECK_EQ(p.propose(context(200, 64, 8)).size(), size_t(3));
  }
  {
    LookupInDFlash p(opts(16, 7));
    CHECK_EQ(p.propose(context(200, 64, 8), 2).size(), size_t(2));
  }
  {
    LookupInDFlash p(opts(16, 7));
    PromptLookup m;
    for (uint32_t i = 0; i < 12; ++i) m.append(1000 + i);
    m.boundary();
    for (uint32_t i = 0; i < 64; ++i) m.append(100000 + i);
    for (uint32_t i = 0; i < 8; ++i) m.append(1000 + i);
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(4));   // 1008..1011, then the boundary
    CHECK_EQ(d[3], 1011u);
  }
  // A short context (size() <= window): nothing is beyond the window.
  {
    LookupInDFlash p(opts(2048, 7));
    CHECK(p.propose(context(8, 0, 8)).empty());
  }
  std::printf("K: max_k, the engine's cap, a boundary; a context inside the window never enters\n");
}

// no window (lookup inside MTP), max_k 3, wide_k 15.
void wide_runs() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  {
    LookupInDFlash p(o);
    const PromptLookup m = context(200, 64, 8);
    CHECK_EQ(p.propose(m).size(), size_t(3));   // enters at max_k
    p.observe(3, 3);                            // every draft kept: hot
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(15));             // a long source: wide
    CHECK_EQ(d[14], 1008u + 14);
    p.observe(15, 9);                           // >= 8 kept: stays hot
    CHECK_EQ(p.propose(m).size(), size_t(15));
    p.observe(15, 5);                           // < 8 kept: lookup, not hot
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 2);                            // < 3 kept: exit
    CHECK(!p.in_lookup());
    CHECK_EQ(p.wide, uint64_t(2));
  }
  {
    // Hot, but the source has fewer than 8 ids before a boundary: the usual max_k.
    LookupInDFlash p(o);
    PromptLookup m;
    for (uint32_t i = 0; i < 14; ++i) m.append(1000 + i);
    m.boundary();
    for (uint32_t i = 0; i < 64; ++i) m.append(100000 + i);
    for (uint32_t i = 0; i < 8; ++i) m.append(1000 + i);
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m).size(), size_t(3));   // 6 ids left: not wide
  }
  {
    // Without wide_k the policy is max_k after every full keep.
    LookupInDFlash p(opts(0, 3));
    const PromptLookup m = context(200, 64, 8);
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m).size(), size_t(3));
    CHECK(p.candidate(context(200, 64, 2)).empty());
  }
  {
    // A candidate: a match of 2 (below ENTER) with >= 8 ids to copy; confirmed enters hot.
    LookupInDFlash p(o);
    const PromptLookup m = context(200, 64, 2);
    CHECK(p.propose(m).empty());
    const std::vector<uint32_t> c = p.candidate(m);
    CHECK_EQ(c.size(), size_t(15));
    CHECK_EQ(c[0], 1002u);
    p.confirmed();
    CHECK(p.in_lookup());
    p.observe(15, 15);
    CHECK_EQ(p.confirms, uint64_t(1));
    CHECK(p.candidate(m).empty());   // in lookup: no candidate
  }
  std::printf("wide: hot after a full keep, wide while >= 8 kept and the source holds >= 8; confirmed enters hot\n");
}

// deep_k 31 beside wide_k 15 - a run earns its width.
void deep_runs() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  o.deep_k = 31;
  LookupInDFlash p(o);
  const PromptLookup m = context(200, 64, 8);
  CHECK_EQ(p.propose(m).size(), size_t(3));
  p.observe(3, 3);                             // hot
  CHECK_EQ(p.propose(m).size(), size_t(15));   // the first wide verify: wide_k
  p.observe(15, 15);                           // kept whole: the next asks for deep_k
  const std::vector<uint32_t> d = p.propose(m);
  CHECK_EQ(d.size(), size_t(31));
  CHECK_EQ(d[30], 1008u + 30);
  p.observe(31, 20);                           // a partial keep (>= 8: still hot) drops back to wide_k
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(31));
  p.observe(31, 31);                           // whole again: stays deep
  CHECK_EQ(p.propose(m).size(), size_t(31));
  p.observe(31, 2);                            // exit: the next run starts again at wide_k
  CHECK(!p.in_lookup());
  CHECK_EQ(p.propose(m).size(), size_t(3));
  p.observe(3, 3);
  CHECK_EQ(p.propose(m).size(), size_t(15));
  CHECK_EQ(p.deep, uint64_t(3));
  std::printf("deep: a wide verify kept whole earns 31 drafts, a partial keep or an exit goes back to 15\n");
}

// deep_k 63 - a 15-draft verify kept whole asks for 63 next; a keep of at least half drops a width, less
// goes back to 15; two wide misses in a row keep the request at 15 until reset().
void deep64_runs() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  o.deep_k = 63;
  LookupInDFlash p(o);
  const PromptLookup m = context(400, 64, 8);
  const auto hot = [&] {
    CHECK_EQ(p.propose(m).size(), size_t(3));
    p.observe(3, 3);
  };
  hot();
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(63));
  p.observe(63, 63);
  CHECK_EQ(p.propose(m).size(), size_t(63));   // stays at the top
  p.observe(63, 40);                           // at least half: down a width
  CHECK_EQ(p.propose(m).size(), size_t(31));
  p.observe(31, 31);                           // whole: the miss count starts again
  CHECK_EQ(p.propose(m).size(), size_t(63));
  p.observe(63, 20);                           // under half (>= 8: still hot): back to 15
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 10);                           // the second wide miss in a row: the request stays at 15
  CHECK_EQ(p.narrowed, uint64_t(1));
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(15));   // kept whole, still 15
  p.observe(15, 15);
  p.reset();                                   // the next request earns again
  hot();
  CHECK_EQ(p.propose(m).size(), size_t(15));
  p.observe(15, 15);
  CHECK_EQ(p.propose(m).size(), size_t(63));
  std::printf("deep64: 15 -> 63 on a whole keep, down a width at >= half, two wide misses keep the request at 15\n");
}

// lookup inside MTP priced against the head's round: a narrow verify 1.2 plain steps, the 16-row one 4.2.
void head_round() {
  LookupInDFlashOptions o = opts(0, 3);
  o.wide_k = 15;
  server::HeadRound head;
  head.k = 3;
  head.cost = 1.6;
  head.verify = [](uint32_t rows) { return rows <= 4 ? 1.2 : 4.2; };
  const PromptLookup m = context(200, 64, 8);
  {
    // a copy: lookup's prior is near-certain - narrow first, then wide once hot
    LookupInDFlash p(o);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(15));
    p.observe(15, 15);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(15));
    CHECK_EQ(p.yielded, uint64_t(0));
  }
  {
    // a head that keeps every draft in a cheap round: no lookup verify can beat it
    LookupInDFlash p(o);
    for (int i = 0; i < 30; ++i) p.observe_head(3, 3);
    server::HeadRound cheap = head;
    cheap.cost = 1.0;
    CHECK(p.propose(m, 0, &cheap).empty());
    CHECK(!p.in_lookup());
    CHECK_EQ(p.yielded, uint64_t(1));
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));   // at 1.6 plain steps the narrow verify wins
    // lookup's misses lower its acceptance until the head's round wins ...
    p.observe(3, 0);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    p.observe(3, 0);
    CHECK(p.propose(m, 0, &head).empty());
    CHECK_EQ(p.yielded, uint64_t(2));
    // ... and fade back toward the prior while the head runs
    for (int i = 0; i < 60; ++i) p.observe_head(3, 3);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    // without a measured cost the gate is off
    LookupInDFlash q(o);
    for (int i = 0; i < 30; ++i) q.observe_head(3, 3);
    server::HeadRound unpriced = cheap;
    unpriced.cost = 0;
    CHECK_EQ(q.propose(m, 0, &unpriced).size(), size_t(3));
  }
  {
    // hot, but kept short wide runs make the 16-row verify the worse one: narrow
    LookupInDFlashOptions ow = o;
    ow.wide_keep = 4;
    LookupInDFlash p(ow);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
    p.observe(3, 3);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(15));
    p.observe(15, 5);   // >= wide_keep: still hot
    p.observe_head(0, 0);
    CHECK_EQ(p.propose(m, 0, &head).size(), size_t(3));
  }
  std::printf("head round: lookup verifies only where they expect more ids a plain step than the head's round\n");
}

void in_window_suffix_cascade() {
  LookupInDFlashOptions o = opts(2048, 7);
  o.in_window_cascade = true;
  o.cascade_min_draft = 4;
  // Exact 8-token match inside the drafter's 2048-token window with >= 4 continuation drafts fires the bypass.
  {
    LookupInDFlash p(o);
    const PromptLookup m = context(64, 4, 8);
    const std::vector<uint32_t> d = p.propose(m);
    CHECK_EQ(d.size(), size_t(7));
    CHECK_EQ(d[0], 1008u);
    CHECK_EQ(p.cascade_hits, uint64_t(1));
    p.observe(7, 7);
    CHECK_EQ(p.cascade_standdowns, uint64_t(0));
  }
  // Too few continuation drafts (< cascade_min_draft) stays on DFlash.
  {
    LookupInDFlash p(o);
    PromptLookup m;
    for (uint32_t i = 0; i < 11; ++i) m.append(1000 + i);
    m.boundary();
    for (uint32_t i = 0; i < 4; ++i) m.append(100000 + i);
    for (uint32_t i = 0; i < 8; ++i) m.append(1000 + i);
    CHECK(p.propose(m).empty());   // only 3 continuation ids left before boundary
    CHECK_EQ(p.cascade_hits, uint64_t(0));
  }
  // Low acceptance on an in-window cascade triggers cooldown; DFlash rounds tick it down until it re-enables.
  {
    LookupInDFlash p(o);
    const PromptLookup m = context(64, 4, 8);
    CHECK_EQ(p.propose(m).size(), size_t(7));
    p.observe(7, 1);   // acceptance 1/7 < 0.45: enters 32-step cooldown
    CHECK_EQ(p.cascade_standdowns, uint64_t(1));
    CHECK(p.propose(m).empty());   // suppressed during cooldown
    for (int i = 0; i < 31; ++i) p.observe_head(7, 4);
    CHECK(p.propose(m).empty());   // 1 step left
    p.observe_head(7, 4);
    CHECK_EQ(p.propose(m).size(), size_t(7));   // re-enabled
    CHECK_EQ(p.cascade_hits, uint64_t(2));
  }
  std::printf("in-window suffix cascade: >= 8 match with >= 4 drafts bypasses drafter, backs off on low acceptance\n");
}

void confidence_and_jacobi_carry() {
  // Ambiguous in-window match (8 branches -> p = 0.125) is pruned instead of bypassing the drafter.
  {
    LookupInDFlashOptions o = opts(2048, 7);
    o.in_window_cascade = true;
    o.cascade_min_draft = 4;
    o.confidence_scoring = true;
    PromptLookup m;
    for (uint32_t b = 0; b < 8; ++b) {
      for (uint32_t i = 0; i < 8; ++i) m.append(500 + i);
      for (uint32_t j = 0; j < 6; ++j) m.append(2000 + b * 100 + j);
    }
    for (uint32_t i = 0; i < 8; ++i) m.append(500 + i);
    LookupInDFlash p(o);
    CHECK(p.propose(m).empty());
    CHECK_EQ(p.cascade_hits, uint64_t(0));
    CHECK_EQ(p.confidence_pruned, uint64_t(1));
  }
  // Jacobi carry caches unaccepted verified target tails and proposes them when suffix lookup misses.
  {
    LookupInDFlashOptions o = opts(2048, 7);
    o.jacobi_carry = true;
    LookupInDFlash p(o);
    const std::vector<uint32_t> drafts = {10, 20, 30, 40};
    // Suppose draft[0]=10 matched, draft[1]=20 was rejected (verified[1]=99), and verified[2..4] = {201, 202, 203}.
    const std::vector<uint32_t> verified = {10, 99, 201, 202, 203};
    p.observe_verify_tail(drafts, verified, /*kept=*/1);

    PromptLookup m;
    m.append(std::vector<uint32_t>{1, 2, 3, 20});  // pending == 20 (the rejected draft trigger), no suffix match
    const std::vector<uint32_t> carried = p.propose(m);
    CHECK(carried == (std::vector<uint32_t>{201, 202, 203}));
    CHECK_EQ(p.jacobi_hits, uint64_t(1));

    // Update in place for the same trigger overwrites with the newest verified continuation.
    const std::vector<uint32_t> verified2 = {10, 88, 301, 302, 303};
    p.observe_verify_tail(drafts, verified2, /*kept=*/1);
    CHECK(p.propose_jacobi(20, 7) == (std::vector<uint32_t>{301, 302, 303}));
    CHECK(p.propose_jacobi(20, 2) == (std::vector<uint32_t>{301, 302}));

    // Fill 16 distinct triggers to exercise ring eviction of trigger 20.
    for (uint32_t t = 500; t < 516; ++t) {
      const std::vector<uint32_t> dr = {t, t + 1};
      const std::vector<uint32_t> vr = {999, 800 + t, 900 + t};
      p.observe_verify_tail(dr, vr, /*kept=*/0);
    }
    CHECK(p.propose_jacobi(20, 7).empty());
    CHECK(p.propose_jacobi(515, 7) == (std::vector<uint32_t>{800 + 515, 900 + 515}));

    // Jacobi carry does not enter sticky lookup or increment jacobi_hits when HeadRound yields.
    p.reset();
    p.observe_verify_tail(drafts, verified, /*kept=*/1);
    server::HeadRound head;
    head.k = 3;
    head.cost = 1.0;
    head.verify = [](uint32_t) { return 2.0; };
    for (int i = 0; i < 30; ++i) p.observe_head(3, 3);
    const uint64_t hits_before = p.jacobi_hits;
    CHECK(p.propose(m, 0, &head).empty());
    CHECK_EQ(p.jacobi_hits, hits_before);
    CHECK(!p.in_lookup());

    // Without HeadRound, taking a Jacobi carry does not enter sticky lookup.
    CHECK(p.propose(m) == (std::vector<uint32_t>{201, 202, 203}));
    CHECK_EQ(p.jacobi_hits, hits_before + 1);
    CHECK(!p.in_lookup());
    p.observe(3, 1);
    CHECK(!p.in_lookup());
  }
  // Wide proposal (d.size() > k) with low empirical branch confidence must also tighten exp_n against HeadRound.
  {
    LookupInDFlashOptions o = opts(0, 3);
    o.wide_k = 15;
    o.confidence_scoring = true;
    LookupInDFlash p(o);
    // Enter and become hot on an unambiguous far copy first.
    const PromptLookup clean = context(200, 64, 8);
    CHECK_EQ(p.propose(clean).size(), size_t(3));
    p.observe(3, 3);

    // Now build an ambiguous context with 6 equal branches (p = 1/6 >= 0.15) of 9 tokens after an 8-id suffix,
    // yielding 9 > k drafts with empirical_expected = 9/6 = 1.5 < expected_ids(0.97, 3) - 1.
    PromptLookup amb;
    for (uint32_t b = 0; b < 6; ++b) {
      for (uint32_t i = 0; i < 8; ++i) amb.append(700 + i);
      for (uint32_t j = 0; j < 9; ++j) amb.append(5000 + b * 100 + j);
      amb.boundary();
    }
    for (uint32_t i = 0; i < 8; ++i) amb.append(700 + i);
    server::HeadRound head;
    head.k = 3;
    head.cost = 1.6;
    head.verify = [](uint32_t rows) { return rows <= 4 ? 1.2 : 4.2; };
    for (int i = 0; i < 20; ++i) p.observe_head(3, 3);
    // Head expects ~4.0 / 1.6 = 2.5 ids/step; ambiguous narrow expects <= (1 + ~1.5)/1.2 = 2.08 -> must yield.
    CHECK(p.propose(amb, 0, &head).empty());
    CHECK_EQ(p.yielded, uint64_t(1));
  }
  std::printf("confidence pruning and Jacobi carry: ok\n");
}

}  // namespace

int main() {
  store_is_second_and_one_step_late();
  enter_needs_eight_beyond_the_window();
  stay_and_exit();
  first_match();
  priced_copies();
  k_caps();
  wide_runs();
  deep_runs();
  deep64_runs();
  head_round();
  in_window_suffix_cascade();
  confidence_and_jacobi_carry();
  std::printf("lookup_in_dflash_test: ok\n");
  return 0;
}
