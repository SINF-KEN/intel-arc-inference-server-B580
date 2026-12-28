// Several requests on the two tp cards' KV page pools: runtime::inkling2::TpEngine's pool form (4 requests sharing 16
// pages a card, a request up to 16,384 positions), the golden prompts (code, chat, agentic):
//   inkling2_tp_pool_test <snapshot> <golden dir> [kv8] [dflash=<DFlash 2 drafter>]
//   T1  a request alone is the one-request tp engine: the code prompt and 24 plain steps in a one-request tp engine
//   (loaded,
//       run and freed first) and in request 2 of the pool's give the same ids; with the drafter, 6 one-submission
//       rounds at K 3 the same.
//   T2  the cards' page tables stay equal: after a prompt (pages taken), a shared page (share_page), a write into the
//       shared page (made private: a fresh page in its place) and a reset (pages given back), each card's device
//       table is the other's.
//   T3  four requests at once: their prompts, then 16 row steps of every request's one row (with the drafter: each
//       request's own draft, then the row step of its anchor and one draft) - both cards' ids equal every step (the
//       engine holds them; a request's pages taken between a row step and its commits, as the scheduler takes them),
//       and each request's ids against its own one-row steps alone, reported where they part.
//   T6  the 16-row step: the four requests again from their prompts, row steps of 4 rows each (the anchor and 3
//       drafts: its own draft pass, or without the drafter its anchor repeated), the accepted prefix kept - both cards'
//       ids equal every step, each request's ids against its one-row steps alone as in T3.
//   T7  (with the drafter) the batched draft (draft_rows: every request's block in one draft list a card, the head's
//       halves merged through one all-reduce row) of four requests against each request's own draft (propose) from
//       the same state, greedy and sampled (temperature 0.7, a seed a request): both cards' drafts equal (the engine
//       holds them), the first draft each request's own, the 7 drafts and the candidates' logits printed (inkling2_pool
//       _test's D2 bar: the batched attention's key split and its 32-row linears round apart from the 8-row pass).
//   T8  (with the drafter) the server's flow (cli::SlotsEngineT): request 0's prompt and one lone round, request 1's
//       prompt ending through the split-last replay (a one-row verify) while request 0's commit is deferred, request
//       0's next lone rounds its ids alone, then both in row steps with the batched draft (both cards' drafts equal).
//   T5  a row step the pool cannot cover (one request's run takes the last free page, the next run needs one more):
//       refused, both cards' pools and tables alike and every card on the request selected before.
//   T4  a crossing that fails (one card's list left out) with several requests: the failed call's request is refused
//       until its own reset and then runs the same ids as before; the request beside it goes on with its own ids. The
//       same after a throw inside the prompt walk with units in flight.
//   T10 request 0's prompt pass stopped by its hook at the first snapshot point, stored there (a cancelled request),
//       beside request 1: request 1's ids stay its own, request 0 is refused until the restore, which needs no reset,
//       and then gives the cold run's ids. The same after a lost crossing: request 1, which was not in the failed
//       pass, goes on.
//   T11 failures beside a decoding request, which is not restored and goes on from where it stood with its own ids
//       (with the drafter its drafts too) each time, both cards at rest after each: a 5,000-id prompt's walk (two
//       chunks in flight) stopped between two units, after card 0's part of a unit and inside a part; the walk of two
//       requests' prompts (prefill_runs) the same ways; a list left out of a row step of two requests. The failed
//       call's requests are refused until their reset and then give the unfailed call's ids.
//   inkling2_tp_pool_test <snapshot> <golden dir> [kv8] dflash8=<DFlash 2 drafter>: eight requests, the drafter's
//   two groups of four -
//   T9  the batched draft of all eight (a pass a group, both cards' drafts equal) against each request's own draft:
//       its first draft its own, the candidates' logits within 1; then 8 rounds of all eight at K 1 (the 16-row step,
//       a commit over both groups' rings), each request's ids against its rounds alone printed, and the draft check
//       again from the state they left. Then a batched draft refused at its second group after the first group's
//       pass ran: a step of another request that fails afterwards takes that request's state alone.
//   inkling2_tp_pool_test <snapshot> <golden dir> [kv8] pause=<DFlash 2 drafter>: a request paused in its answer and
//   resumed through cli::InklingTpSlotsEngine (pause_check.h).
//   inkling2_tp_pool_test <snapshot> <golden dir> [kv8] many=<DFlash 2 drafter>: sixteen requests at once -
//   T12 the row step of all sixteen (one row each) against steps of eight and of nine from the same state: every
//       request's logits bitwise; then steps of 16, 3, 8, 9, 5 and 16 requests in turn, those of up to eight drafting,
//       their requests anywhere among the sixteen, against the same rounds with each drafting request alone and the
//       plain steps in halves: every request's ids and state (its window rings, convolution rows and drafter ring)
//       bitwise; then a pause (pause_check.h).
// T2 also restores a snapshot into a shared page from below the restored position: the page becomes the request's own.
//   R1 / R2  several requests' prompts in one call; R4  a prompt read in cut calls beside a decoding request
//       (tests/runtime/cut_calls.h).
// argv[3]: kv8 (the int8 cache), int8 (the int8 prompt pass on it), else bf16; behind=<drafter> last: the next round's
// draft submitted behind the running row step (tests/runtime/behind_rounds.h), nothing else.
// Two cards; no snapshot or golden prompts: SKIP (77).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdio>
#include <cstring>
#include <functional>
#include <filesystem>
#include <fstream>
#include <random>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "check.h"
#include "runtime/inkling2_behind.h"
#include "runtime/lost_word.h"
#include "runtime/refuse_submit.h"
#include "cli/slots_engine.h"
#include "l0/context.h"
#include "runtime/cut_calls.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/pause_check.h"

namespace {
namespace ri = runtime::inkling2;
using D = model::Inkling2Desc;
using Tp = ri::TpEngine;
constexpr uint32_t kCap = 16384;

std::vector<uint32_t> read_ids(const std::string& path) {
  std::ifstream file(path);
  std::vector<uint32_t> ids;
  for (uint32_t id; file >> id;) ids.push_back(id);
  CHECK(!ids.empty());
  return ids;
}

// A greedy one-row step through verify and its commit.
uint32_t lone_step(Tp& e, uint32_t id) {
  const uint32_t next = e.verify({&id, 1})[0];
  e.commit(1);
  return next;
}

void same_tables(Tp& e, const char* after) {
  if (e.page_table(0) != e.page_table(1)) {
    std::fprintf(stderr, "the cards' page tables differ after %s\n", after);
    CHECK(false);
  }
}
// T9: eight requests beside the drafter (its two groups)
int eight(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint,
          const std::vector<std::vector<uint32_t>>& prompts, bool kv8, bool behind) {
  constexpr uint32_t kN = 8, chunk = 2048;
  Tp e(card0, card1, checkpoint, runtime::PoolShape{kN, 32, kCap}, true, chunk, kv8);
  CHECK(e.slots() == kN && e.batched_draft());
  if (behind) return ri::behind(e, checkpoint.desc().draft, 2, prompts, chunk);
  std::vector<uint32_t> next(kN);
  for (uint32_t s = 0; s < kN; ++s) {
    e.select(s);
    e.reset();
    next[s] = e.prefill(prompts[s], chunk);
  }
  const auto check_drafts = [&](const char* when) {
    std::vector<Tp::DraftRun> runs;
    for (const uint32_t s : {5u, 0u, 7u, 2u, 1u, 6u, 3u, 4u}) runs.push_back({s, next[s]});
    e.draft_rows(runs);   // both cards' drafts equal, or it throws
    constexpr size_t n = (ri::kRows - 1) * runtime::dflash::DFlashDraftOut::kTopK;
    for (uint32_t s = 0; s < kN; ++s) {
      e.select(s);
      const auto& o = e.draft_out();
      const std::vector<uint32_t> batched(o.ids, o.ids + ri::kRows - 1);
      const auto* u = reinterpret_cast<const float*>(o.unary);
      const std::vector<float> logits(u, u + n);
      const auto own = e.propose(next[s], ri::kRows - 1);
      uint32_t same = 0;
      for (uint32_t j = 0; j < ri::kRows - 1; ++j) same += own[j] == batched[j];
      const auto* w = reinterpret_cast<const float*>(e.draft_out().unary);
      float worst = 0.f;
      for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(w[i] - logits[i]));
      std::printf("T9 (%s): request %u: %u of 7 drafts its own draft's, the candidates' logits within %g\n", when, s,
                  same, worst);
      CHECK(own[0] == batched[0] && worst < 1.f);
    }
  };
  check_drafts("after the prompts");
  std::vector<std::vector<uint32_t>> together(kN);
  for (uint32_t i = 0; i < 8; ++i) {
    std::vector<Tp::DraftRun> draft;
    for (uint32_t s = 0; s < kN; ++s) draft.push_back({s, next[s]});
    e.draft_rows(draft);
    std::vector<Tp::RowRun> runs;
    for (uint32_t s = 0; s < kN; ++s) {
      e.select(s);
      runs.push_back(Tp::RowRun{s, {next[s], e.draft_out().ids[0]}});
    }
    const auto pred = e.verify_rows(runs);
    for (uint32_t s = 0; s < kN; ++s) {
      const uint32_t acc = runs[s].ids[1] == pred[2 * s] ? 2 : 1;
      together[s].insert(together[s].end(), runs[s].ids.begin(), runs[s].ids.begin() + acc);
      next[s] = pred[2 * s + acc - 1];
      e.select(s);
      e.commit(acc);
    }
  }
  check_drafts("after the rounds");
  for (uint32_t s = 0; s < kN; ++s) {
    e.select(s);
    e.reset();
    uint32_t x = e.prefill(prompts[s], chunk);
    std::vector<uint32_t> own;
    while (own.size() < together[s].size()) {
      const auto d = e.propose(x, 1);
      const std::vector<uint32_t> rows{x, d[0]};
      const auto pred = e.verify(rows);
      const uint32_t acc = d[0] == pred[0] ? 2 : 1;
      own.insert(own.end(), rows.begin(), rows.begin() + acc);
      x = pred[acc - 1];
      e.commit(acc);
    }
    size_t i = 0;
    while (i < own.size() && i < together[s].size() && own[i] == together[s][i]) ++i;
    std::printf("T9: 8 requests at K 1, request %u: %zu of %zu ids equal its rounds alone\n", s, i, own.size());
  }
  // A batched draft whose second group's list is refused (request 5 twice) after the first group's pass ran names no
  // request afterwards: a step of request 6 that then fails takes request 6's state alone, requests 0 and 1 go on.
  {
    for (const uint32_t s : {0u, 1u, 5u, 6u}) {
      e.select(s);
      e.reset();
      next[s] = e.prefill(prompts[s], chunk);
    }
    const auto throws = [&](const std::function<void()>& f) {
      try {
        f();
      } catch (const std::exception&) {
        return true;
      }
      return false;
    };
    const std::vector<Tp::DraftRun> twice{{0, next[0]}, {1, next[1]}, {5, next[5]}, {5, next[5]}};
    CHECK(throws([&] { e.draft_rows(twice); }));
    e.select(6);
    e.drop_next(1);
    CHECK(throws([&] { (void)e.append(next[6]); }));
    CHECK(throws([&] { (void)e.append(next[6]); }));   // refused until its reset
    for (const uint32_t s : {0u, 1u, 5u}) {
      e.select(s);
      CHECK(!throws([&] { (void)e.append(next[s]); }));
    }
    std::puts("T9: a batched draft refused at its second group names no request: a later failed step takes its own");
  }
  std::printf("inkling2_tp_pool_test OK (DFlash 2, eight requests, %s cache)\n", kv8 ? "int8" : "bf16");
  return 0;
}

// T12: sixteen requests beside the drafter, its lists recorded over the requests of a step
int sixteen(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint,
            const std::vector<std::vector<uint32_t>>& prompts, bool kv8) {
  constexpr uint32_t kN = ri::kMaxTpSeqs, chunk = 2048;
  CHECK_EQ(prompts.size(), size_t(kN));
  Tp e(card0, card1, checkpoint, runtime::PoolShape{kN, 48, kCap}, true, chunk, kv8);
  CHECK(e.slots() == kN && e.batched_draft());
  using Slots = std::vector<uint32_t>;
  std::vector<uint32_t> next(kN);
  std::vector<std::vector<uint32_t>> ids(kN);
  const auto prepare = [&] {
    for (uint32_t s = 0; s < kN; ++s) {
      e.select(s);
      e.reset();
      next[s] = e.prefill(prompts[s], chunk);
      ids[s].clear();
    }
  };
  const auto from_to = [](uint32_t a, uint32_t b) {
    Slots v;
    for (; a < b; ++a) v.push_back(a);
    return v;
  };
  int failed = 0;   // the parts that failed: each runs whatever the ones before it gave
  // one round of `slots`, `k` drafts each (0: a plain row each)
  const auto round = [&](const Slots& slots, uint32_t k) {
    if (k != 0) {
      std::vector<Tp::DraftRun> d;
      for (const uint32_t s : slots) d.push_back({s, next[s]});
      e.draft_rows(d);
    }
    std::vector<Tp::RowRun> runs;
    for (const uint32_t s : slots) {
      Tp::RowRun r{s, {next[s]}};
      e.select(s);
      for (uint32_t j = 0; j < k; ++j) r.ids.push_back(e.draft_out().ids[j]);
      runs.push_back(r);
    }
    const auto pred = e.verify_rows(runs);
    uint32_t r0 = 0;
    for (const Tp::RowRun& r : runs) {
      uint32_t acc = 1;
      while (acc < r.ids.size() && r.ids[acc] == pred[r0 + acc - 1]) ++acc;
      ids[r.slot].insert(ids[r.slot].end(), r.ids.begin(), r.ids.begin() + acc);
      next[r.slot] = pred[r0 + acc - 1];
      e.select(r.slot);
      e.commit(acc);
      r0 += uint32_t(r.ids.size());
    }
  };
  {   // one plain step, its commit dropped with each request's reset
    int bad = 0;
    std::vector<std::vector<float>> all(kN, std::vector<float>(D::vocab_used));
    const std::vector<Slots> parts{from_to(0, kN), from_to(0, 8), from_to(8, 16), from_to(0, 9), from_to(7, 16)};
    for (size_t p = 0; p < parts.size(); ++p) {
      prepare();
      std::vector<Tp::RowRun> runs;
      for (const uint32_t s : parts[p]) runs.push_back({s, {next[s]}});
      (void)e.verify_rows(runs);
      for (uint32_t i = 0; i < runs.size(); ++i) {
        std::vector<float> row(D::vocab_used);
        e.read_row_logits(i, row);
        if (p == 0) all[runs[i].slot] = std::move(row);
        else if (std::memcmp(row.data(), all[runs[i].slot].data(), row.size() * 4) != 0) {
          const std::vector<float>& want = all[runs[i].slot];
          float most = 0;
          for (size_t j = 0; j < row.size(); ++j) most = std::max(most, std::abs(row[j] - want[j]));
          std::fprintf(stderr, "FAIL T12: request %u's logits in the step of sixteen are not those in one of %zu: up to "
                       "%.6g apart\n", runs[i].slot, runs.size(), double(most));
          ++bad;
        }
      }
      for (const Tp::RowRun& r : runs) {
        e.select(r.slot);
        e.commit(1);
      }
    }
    std::printf("T12: sixteen plain rows against steps of eight and nine: %s\n", bad ? "FAILED" : "bitwise");
    failed += bad != 0;
  }
  struct Phase {
    Slots slots;
    uint32_t rounds, k;
  };
  const std::vector<Phase> phases{{from_to(0, kN), 4, 0},
                                  {{3, 9, 12}, 2, 4},
                                  {{1, 2, 4, 6, 8, 10, 12, 15}, 3, 1},
                                  {{0, 3, 5, 7, 9, 11, 12, 13, 14}, 3, 0},
                                  {{0, 5, 9, 11, 14}, 2, 2},
                                  {{15}, 2, 7},
                                  {from_to(0, kN), 2, 0}};
  const auto states = [&] {
    std::vector<std::vector<std::byte>> v(kN);
    for (uint32_t s = 0; s < kN; ++s) {
      e.select(s);
      v[s].resize(e.state_bytes());
      e.save_state(v[s].data());
    }
    return v;
  };
  prepare();
  for (const Phase& p : phases)
    for (uint32_t i = 0; i < p.rounds; ++i) {
      if (p.k != 0) {
        for (const uint32_t s : p.slots) round({s}, p.k);
        continue;
      }
      const auto half = p.slots.begin() + ptrdiff_t(p.slots.size() / 2);
      round(Slots(p.slots.begin(), half), 0);
      round(Slots(half, p.slots.end()), 0);
    }
  const std::vector<std::vector<uint32_t>> want = ids;
  const std::vector<std::vector<std::byte>> want_state = states();
  prepare();
  for (const Phase& p : phases)
    for (uint32_t i = 0; i < p.rounds; ++i) round(p.slots, p.k);
  const std::vector<std::vector<std::byte>> state = states();
  int bad = 0;
  for (uint32_t s = 0; s < kN; ++s) {
    if (ids[s] == want[s] && state[s] == want_state[s]) continue;
    std::fprintf(stderr, "FAIL T12: request %u beside the others: its ids %s, its state %s\n", s,
                 ids[s] == want[s] ? "equal" : "others", state[s] == want_state[s] ? "equal" : "another");
    ++bad;
  }
  std::printf("T12: rounds of 16, 3, 8, 9, 5, 1 and 16 requests against each without the others: %s\n",
              bad ? "FAILED" : "bitwise");
  failed += bad != 0;
  for (uint32_t s = 0; s < kN; ++s) {
    e.select(s);
    e.reset();
  }
  cli::InklingTpSlotsEngine se(e, D::vocab_used, 7, false, false, Tp::kMaxRows, true);
  CHECK(se.row_budget(8) > 8);
  CHECK_EQ(se.row_budget(9), e.one_pass_requests() >= 9 ? e.max_rows() : 9u);
  if (!pause_check::run(se, prompts[2], prompts[1], 7)) ++failed;
  std::printf("inkling2_tp_pool_test many: %s\n", failed ? "FAILED" : "OK");
  return failed ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  std::string drafter;
  bool eight_requests = false, behind = false, pause = false, many = false;
  if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("dflash8=")) {
    eight_requests = true;
    drafter = argv[--argc] + 8;
  } else if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("behind=")) {
    eight_requests = behind = true;
    drafter = argv[--argc] + 7;
  } else if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("dflash=")) {
    drafter = argv[--argc] + 7;
  } else if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("pause=")) {
    pause = true;
    drafter = argv[--argc] + 6;
  } else if (argc >= 4 && std::string_view(argv[argc - 1]).starts_with("many=")) {
    many = true;
    drafter = argv[--argc] + 5;
  }
  const std::string_view form = argc == 4 ? argv[3] : "";
  CHECK(argc == 3 || form == "kv8" || form == "int8");
  const bool kv8 = argc == 4, int8_pass = form == "int8";
  if (!std::filesystem::exists(argv[1]) || !std::filesystem::exists(std::string(argv[2]) + "/code.ids") ||
      (!drafter.empty() && !std::filesystem::exists(drafter))) {
    std::puts("SKIP: no Inkling snapshot, golden prompts or drafter");
    return 77;
  }
  if (l0::Context::gpu_count() < 2) {
    std::puts("SKIP: one card");
    return 77;
  }
  const bool draft = !drafter.empty();
  const loader::Inkling2Checkpoint checkpoint = draft ? loader::Inkling2Checkpoint(argv[1], drafter)
                                                      : loader::Inkling2Checkpoint(argv[1]);
  const std::string golden = argv[2];
  const auto code = read_ids(golden + "/code.ids"), chat = read_ids(golden + "/chat.ids"),
             agentic = read_ids(golden + "/agentic.ids");
  const std::vector<std::vector<uint32_t>> prompts{code, chat, std::vector<uint32_t>(agentic.begin(), agentic.begin() + 3000),
                                                   std::vector<uint32_t>(agentic.end() - 200, agentic.end())};
  l0::Context card0(0);
  l0::Context card1(card0, 1);
  if (eight_requests || many) {   // distinct prompts: the golden ones and cuts of the agentic one
    std::vector<std::vector<uint32_t>> p8;
    for (uint32_t s = 0; s < (many ? ri::kMaxTpSeqs : 8u); ++s) {
      const auto& src = s % 3 == 0 ? code : s % 3 == 1 ? chat : agentic;
      const size_t n = std::min<size_t>(src.size(), 600 + 150 * s);
      p8.emplace_back(src.end() - n, src.end());
    }
    return many ? sixteen(card0, card1, checkpoint, p8, kv8) : eight(card0, card1, checkpoint, p8, kv8, behind);
  }
  const uint32_t chunk = 2048;   // the tp chunk below 8k prompts (TpEngine::chunk_rows)
  if (pause) {
    Tp e(card0, card1, checkpoint, runtime::PoolShape{4, 16, kCap}, true, chunk, kv8, int8_pass);
    cli::InklingTpSlotsEngine se(e, D::vocab_used, 7, false, false, Tp::kMaxRows, true);
    const bool ok = pause_check::run(se, prompts[2], chat, 7);
    std::printf("inkling2_tp_pool_test pause: %s\n", ok ? "PASS" : "FAIL");
    return ok ? 0 : 1;
  }
  // T1: a request alone
  const auto plain = [](Tp& e, uint32_t next) {
    std::vector<uint32_t> out{next};
    for (uint32_t i = 0; i < 24; ++i) out.push_back(next = e.append(next));
    return out;
  };
  const auto rounds = [](Tp& e, uint32_t next) {
    std::vector<uint32_t> out;
    for (uint32_t i = 0; i < 6; ++i) next = e.step_drafted(next, 3, out);
    out.push_back(next);
    return out;
  };
  std::vector<uint32_t> want_plain, want_rounds;
  std::vector<std::vector<uint32_t>> alone(4);   // T3's references: each prompt's one-row steps
  {
    Tp e(card0, card1, checkpoint, kCap, draft, chunk, kv8, int8_pass);
    want_plain = plain(e, e.prefill(code, chunk));
    if (draft) {
      e.reset();
      want_rounds = rounds(e, e.prefill(code, chunk));
    }
    for (uint32_t s = 0; s < 4; ++s) {
      e.reset();
      uint32_t next = e.prefill(prompts[s], chunk);
      alone[s].push_back(next);
      for (uint32_t i = 0; i < 16; ++i) alone[s].push_back(next = lone_step(e, next));
    }
  }
  // a prompt pass's bound of 4 s (T9): under the 5 s after which the driver takes a waiting list for a hung one
  Tp e(card0, card1, checkpoint, runtime::PoolShape{4, 16, kCap}, draft, chunk, kv8, int8_pass, 30000, 4000);
  CHECK(e.slots() == 4 && e.batched_draft() == draft);
  e.select(2);
  CHECK(plain(e, e.prefill(code, chunk)) == want_plain);
  if (draft) {
    e.reset();
    CHECK(rounds(e, e.prefill(code, chunk)) == want_rounds);
  }
  std::printf("T1: request 2 alone: %zu plain ids%s, today's tp engine's\n", want_plain.size(),
              draft ? " and 6 drafted rounds at K 3" : "");
  e.reset();

  // T2: the cards' page tables after each pool operation
  e.select(0);
  (void)e.prefill(prompts[2], chunk);   // 3,000 positions: two pages
  same_tables(e, "a prompt");
  CHECK(e.pages_held(0) == 2);
  CHECK(e.share_page(1, 0, 0));
  same_tables(e, "a shared page");
  e.select(1);
  CHECK(e.take_pages(runtime::kKvPage + 1));   // request 1 writes from position 0: its shared page made its own
  same_tables(e, "a write into a shared page");
  CHECK(e.pages_held(1) == 2);
  // a restore into a shared page from below the request's restored position makes the page its own
  {
    e.select(0);
    std::vector<std::byte> state(e.state_bytes()), kv(e.kv_bytes(3000));
    e.save_state(state.data());
    e.save_kv(0, 3000, kv.data());
    e.select(2);
    CHECK(e.share_page(2, 0, 0));
    e.load_state(state.data(), 3000);
    e.load_kv(0, 3000, kv.data());
    const auto t = e.page_table(0);
    const uint32_t cap_pages = runtime::kv_pages(kCap);
    CHECK(t[2 * cap_pages] != t[0]);
    same_tables(e, "a restore into a shared page");
    // request 0's snapshot with its copies beside a step of request 2 (TpEngine::snap_beside): the same bytes
    std::vector<std::byte> s(state.size()), k(kv.size());
    e.select(0);
    e.snap_beside(true);
    e.save_state(s.data());
    e.save_kv(0, 3000, k.data());
    e.snap_beside(false);
    e.select(2);
    (void)e.append(prompts[2][0]);
    e.snap_beside_wait();
    CHECK(s == state && k == kv);
    e.reset();
  }
  e.select(0);
  e.reset();
  same_tables(e, "a reset");
  e.select(1);
  e.reset();
  same_tables(e, "the second reset");
  CHECK(e.pages_free() == e.kv_pool_pages());
  std::puts("T2: the cards' page tables equal after a prompt, a shared page, its write and the resets");

  // T3: four requests at once
  std::vector<std::vector<uint32_t>> got(4);
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    got[s].push_back(e.prefill(prompts[s], chunk));
  }
  uint32_t row_steps = 0;
  for (uint32_t i = 0; i < 16; ++i) {
    std::vector<Tp::RowRun> runs;
    std::vector<uint32_t> drafts(4, 0);
    for (uint32_t s = 0; s < 4; ++s) {
      Tp::RowRun r{s, {got[s].back()}};
      if (draft) {   // each request's own pass: its first draft verified beside its anchor
        e.select(s);
        drafts[s] = e.propose(got[s].back(), 1)[0];
        r.ids.push_back(drafts[s]);
      }
      runs.push_back(r);
    }
    const auto ids = e.verify_rows(runs);   // both cards' ids equal, or it throws
    ++row_steps;
    std::vector<uint32_t> row(ids.begin(), ids.end());
    e.select(i % 4);   // the scheduler's pages for a request's next step, its runs not yet committed (SlotsEngineT)
    CHECK(e.take_pages(e.pos() + 2 * ri::kRows));
    uint32_t r0 = 0;
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      uint32_t keep = 1;
      if (draft && row[r0] == drafts[s]) keep = 2;   // the draft accepted: its row's id follows
      got[s].push_back(row[r0]);
      if (keep == 2) got[s].push_back(row[r0 + 1]);
      e.commit(keep);
      r0 += uint32_t(runs[s].ids.size());
    }
  }
  for (uint32_t s = 0; s < 4; ++s) {
    const size_t n = std::min(got[s].size(), alone[s].size());
    const size_t part = std::mismatch(got[s].begin(), got[s].begin() + n, alone[s].begin()).first - got[s].begin();
    std::printf("T3: request %u: %zu ids in row steps, %s\n", s, got[s].size(),
                part == n ? "its one-row steps' ids" : ("parting from its one-row steps at id " + std::to_string(part)).c_str());
    CHECK(part >= 1);   // the prompt's first id is the request's own
  }
  std::printf("T3: four requests in %u row steps, both cards' ids equal every step\n", row_steps);

  // T6: the 16-row step
  CHECK(e.max_rows() == 16);
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
    got[s] = {e.prefill(prompts[s], chunk)};
  }
  for (uint32_t i = 0; i < 6; ++i) {
    std::vector<Tp::RowRun> runs;
    for (uint32_t s = 0; s < 4; ++s) {
      Tp::RowRun r{s, {got[s].back()}};
      e.select(s);
      std::vector<uint32_t> d(3, got[s].back());
      if (draft) {
        const auto p = e.propose(got[s].back(), 3);
        d.assign(p.begin(), p.begin() + 3);
      }
      for (const uint32_t id : d) r.ids.push_back(id);
      runs.push_back(r);
    }
    const auto ids = e.verify_rows(runs);   // both cards' ids equal, or it throws
    CHECK(ids.size() == 16);
    std::vector<uint32_t> row(ids.begin(), ids.end());
    uint32_t r0 = 0;
    for (uint32_t s = 0; s < 4; ++s) {
      uint32_t acc = 1;
      while (acc < 4 && runs[s].ids[acc] == row[r0 + acc - 1]) ++acc;
      got[s].insert(got[s].end(), runs[s].ids.begin() + 1, runs[s].ids.begin() + acc);
      got[s].push_back(row[r0 + acc - 1]);
      e.select(s);
      e.commit(acc);
      r0 += 4;
    }
  }
  for (uint32_t s = 0; s < 4; ++s) {
    const size_t n = std::min(got[s].size(), alone[s].size());
    const size_t part = std::mismatch(got[s].begin(), got[s].begin() + n, alone[s].begin()).first - got[s].begin();
    std::printf("T6: request %u: %zu ids in 16-row steps, %s\n", s, got[s].size(),
                part == n ? "its one-row steps' ids" : ("parting from its one-row steps at id " + std::to_string(part)).c_str());
    CHECK(part >= 1);
  }
  std::puts("T6: four requests in 16-row steps, both cards' ids equal every step");
  if (draft) {   // T7: the batched draft against each request's own
    CHECK(e.batched_draft());
    std::vector<uint32_t> anchors(4);
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
      anchors[s] = e.prefill(prompts[s], chunk);
    }
    for (const float T : {0.f, 0.7f}) {
      std::vector<Tp::DraftRun> runs;
      for (const uint32_t s : {1u, 0u, 3u, 2u}) runs.push_back({s, anchors[s], T, 1000003ull * (s + 1)});
      e.draft_rows(runs);   // both cards' drafts equal, or it throws
      std::vector<std::vector<uint32_t>> batched(4);
      std::vector<std::vector<float>> logits(4);
      constexpr size_t n = (ri::kRows - 1) * runtime::dflash::DFlashDraftOut::kTopK;
      for (uint32_t s = 0; s < 4; ++s) {
        e.select(s);
        const auto& o = e.draft_out();
        batched[s].assign(o.ids, o.ids + ri::kRows - 1);
        const auto* unary = reinterpret_cast<const float*>(o.unary);
        logits[s].assign(unary, unary + n);
      }
      for (uint32_t s = 0; s < 4; ++s) {
        e.select(s);
        const auto own = e.propose(anchors[s], ri::kRows - 1, T, 1000003ull * (s + 1));
        uint32_t same = 0;
        for (uint32_t j = 0; j < ri::kRows - 1; ++j) same += own[j] == batched[s][j];
        const auto* unary = reinterpret_cast<const float*>(e.draft_out().unary);
        float worst = 0.f;
        for (size_t i = 0; i < n; ++i) worst = std::max(worst, std::fabs(unary[i] - logits[s][i]));
        std::printf("T7: T %.1f request %u: %u of 7 drafts its own draft's, the candidates' logits within %g\n", T, s,
                    same, worst);
        CHECK(own[0] == batched[s][0] && worst < 1.f);
      }
    }
    std::puts("T7: the batched draft of four requests on both cards: each request's first draft its own draft's");
    // T8: the server's flow (cli::SlotsEngineT, greedy, K 3): request 0's prompt and one lone round, its commit
    // deferred; request 1's prompt to its last id and that id through the split-last replay (a one-row verify); then
    // request 0's lone rounds - its ids as alone (its deferred commit made before request 1's verify rewrites the step
    // scratch the commit reads) - and both requests in row steps with the batched draft, both cards' drafts equal
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    {
      const server::Sampling greedy;
      std::mt19937_64 rng;
      const auto rounds_of = [&](cli::SlotsEngineT<Tp>& se, const std::vector<uint32_t>& slots, uint32_t n) {
        std::vector<std::vector<uint32_t>> out(slots.size());
        for (uint32_t i = 0; i < n; ++i) {
          std::vector<server::BatchEngineIface::SpecRow> rows;
          for (const uint32_t s : slots) rows.push_back({s, &greedy, &rng, 3});
          const auto runs = se.step_spec(rows);
          for (size_t r = 0; r < slots.size(); ++r) out[r].insert(out[r].end(), runs[r].begin(), runs[r].end());
        }
        return out;
      };
      const auto& p0 = prompts[0];
      const auto& p1 = prompts[1];
      std::vector<uint32_t> alone0;
      {
        cli::SlotsEngineT<Tp> se(e, D::vocab_used, 7, false, false, Tp::kMaxRows, true);
        se.prefill({{0, p0.data(), uint32_t(p0.size()), true}});
        alone0 = rounds_of(se, {0}, 4)[0];
        se.reset(0);
      }
      cli::SlotsEngineT<Tp> se(e, D::vocab_used, 7, false, false, Tp::kMaxRows, true);
      se.prefill({{0, p0.data(), uint32_t(p0.size()), true}});
      auto got0 = rounds_of(se, {0}, 1)[0];
      se.prefill({{1, p1.data(), uint32_t(p1.size()) - 1, false}});
      server::BatchEngineIface::Chunk last{1, p1.data() + p1.size() - 1, 1, true};
      last.replay = true;
      se.prefill({last});
      const auto more = rounds_of(se, {0}, 3)[0];
      got0.insert(got0.end(), more.begin(), more.end());
      CHECK(got0 == alone0);
      const auto both = rounds_of(se, {0, 1}, 8);   // the engine throws where the cards' drafts differ
      std::printf("T8: request 0's %zu ids in lone rounds around request 1's split-last replay its own alone, then %zu "
                  "and %zu ids in 8 row steps\n", got0.size(), both[0].size(), both[1].size());
      se.reset(0);
      se.reset(1);
    }
  }
  // R1 / R2: several requests' prompts in one call of two chunks (prefill_runs): one run is prefill(); two requests'
  // last 700 ids and four requests' last 256 together - each request's next ids against its own prefill of the same
  // cuts, both cards' first ids equal (the engine holds them), the part reported.
  {
    const auto follow = [&](Tp& en, uint32_t next) { return draft ? rounds(en, next) : plain(en, next); };
    std::vector<std::vector<uint32_t>> prompts;   // 2,000-id windows of the agentic prompt (code / chat are shorter)
    for (size_t at : {0, 3000, 6000, 9000}) prompts.emplace_back(agentic.begin() + at, agentic.begin() + at + 2000);
    for (uint32_t q = 0; q < 4; ++q) {
      e.select(q);
      e.reset();
    }
    e.select(1);
    const uint32_t a = e.prefill(prompts[0], chunk);
    const auto fa = follow(e, a);
    e.select(1);
    e.reset();
    const runtime::inkling2::Engine::PrefillRunIn one{1, prompts[0].data(), uint32_t(prompts[0].size()), true};
    e.prefill_runs({&one, 1});
    const uint32_t b = e.prefill_head(1);
    const auto fb = follow(e, b);
    CHECK(a == b && fa == fb);
    std::puts("R1: one run is prefill(): the same ids");
    for (const auto& [n, tail] : {std::pair<uint32_t, uint32_t>{2, 700}, std::pair<uint32_t, uint32_t>{4, 256}}) {
      std::vector<std::vector<uint32_t>> head(n), last(n), ref(n);
      for (uint32_t q = 0; q < n; ++q) {
        head[q].assign(prompts[q].begin(), prompts[q].end() - tail);
        last[q].assign(prompts[q].end() - tail, prompts[q].end());
        e.select(q);
        e.reset();
        e.prefill(head[q], chunk);
        ref[q] = follow(e, e.prefill(last[q], chunk));
      }
      std::vector<runtime::inkling2::Engine::PrefillRunIn> in;
      for (uint32_t q = 0; q < n; ++q) {
        e.select(q);
        e.reset();
        e.prefill(head[q], chunk);
        in.push_back({q, last[q].data(), tail, true});
      }
      e.prefill_runs(in);
      std::vector<uint32_t> first(n);
      for (uint32_t q = 0; q < n; ++q) first[q] = e.prefill_head(q);
      for (uint32_t q = 0; q < n; ++q) {
        e.select(q);
        const auto got = follow(e, first[q]);
        size_t i = 0;
        while (i < got.size() && i < ref[q].size() && got[i] == ref[q][i]) ++i;
        std::printf("R2: %u runs of %u, request %u: %zu of %zu ids equal its prefill alone\n", n, tail, q, i,
                    ref[q].size());
        CHECK(i > 0);   // the first id its own; a later part is the pass's rounding (reported)
      }
    }
    {   // R4: one pass a call, and two passes in flight
      const std::vector<uint32_t> ids(agentic.begin(), agentic.begin() + 4032);
      e.select(1);
      e.reset();
      uint32_t other = e.prefill(prompts[1], chunk);
      CutHooks<Tp> h;
      h.prefill = [&](std::span<const uint32_t> part) { return e.prefill(part, chunk); };
      h.run = [&](const Tp::PrefillRunIn& r, uint32_t cap) {
        e.prefill_runs({&r, 1}, cap);
        return r.last ? e.prefill_head(r.slot) : 0u;
      };
      h.follow = [&](uint32_t next) { return follow(e, next); };
      h.beside = [&] { other = e.append(other); };
      CHECK(cut_calls(e, 0, ids, std::vector<CutCase>{{448, 0}, {1344, 0}, {2688, 1344}}, h) == 0);
    }
    for (uint32_t q = 0; q < 4; ++q) {
      e.select(q);
      e.reset();
    }
  }

  // T5: a row step the pool cannot cover: request A's run takes the last free page, request C's needs one more - the
  // step is refused with both cards' pools and tables alike and every card on the request selected before
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  {
    std::vector<uint32_t> filler;
    while (filler.size() < 16000) filler.insert(filler.end(), agentic.begin(), agentic.end());
    const auto take = [&](uint32_t s, uint32_t n) {
      e.select(s);
      return e.prefill(std::vector<uint32_t>(filler.begin(), filler.begin() + n), chunk);
    };
    const uint32_t a = take(0, 2048), b = take(1, 16000), c = take(2, 6 * runtime::kKvPage);
    (void)b;
    CHECK(e.pages_free() == 1);
    e.select(3);
    std::vector<Tp::RowRun> runs{{0, {a}}, {2, {c}}};
    bool refused = false;
    try {
      (void)e.verify_rows(runs);
    } catch (const std::runtime_error&) {
      refused = true;
    }
    CHECK(refused);
    same_tables(e, "a refused row step");
    CHECK(e.card(0).pages_free() == e.card(1).pages_free());
    CHECK(e.selected() == 3 && e.card(1).selected() == 3);
  }
  std::puts("T5: a row step the pool cannot cover leaves both cards' pools alike and the selection as it was");

  // T4: a failed crossing with several requests: the failed call's request is refused until its reset, the one
  // beside it goes on
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  const auto clean_run = [&] {
    e.select(0);
    std::vector<uint32_t> out{e.prefill(code, chunk)};
    for (uint32_t i = 0; i < 8; ++i) out.push_back(e.append(out.back()));
    return out;
  };
  const auto clean = clean_run();
  e.reset();
  e.select(1);   // the request beside: its next two ids, then back at its prompt's end
  const uint32_t first1 = e.prefill(chat, chunk);
  const uint32_t second1 = e.append(first1), third1 = e.append(second1);
  e.reset();
  CHECK(e.prefill(chat, chunk) == first1);
  e.select(0);
  const uint32_t first = e.prefill(code, chunk);
  e.drop_next(1);
  const auto throws = [&](const std::function<void()>& f) {
    try {
      f();
    } catch (const std::runtime_error&) {
      return true;
    }
    return false;
  };
  CHECK(throws([&] { (void)e.append(first); }));
  CHECK(throws([&] { (void)e.append(first); }));
  e.select(1);   // it was not in the failed call: it goes on, the crossings restarted under it
  CHECK(e.append(first1) == second1);
  e.select(0);
  CHECK(throws([&] { (void)e.append(first); }));
  e.reset();   // request 0 runs again
  CHECK(clean_run() == clean);
  e.select(1);
  CHECK(e.append(second1) == third1);
  e.reset();
  e.select(0);
  e.reset();
  for (uint32_t s = 2; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  CHECK(clean_run() == clean);
  // a throw inside the prompt walk, units in flight (what a kernel binary missing at its first use does): request 0 is
  // refused until its reset, request 1 goes on
  e.reset();
  e.select(1);
  CHECK(e.prefill(chat, chunk) == first1);
  e.select(0);
  for (uint32_t units : {3u, 40u}) {
    e.throw_in_walk(units);
    CHECK(throws([&] { (void)e.prefill(code, chunk); }));
    CHECK(throws([&] { (void)e.append(first); }));
    e.select(1);
    CHECK(e.append(units == 3 ? first1 : second1) == (units == 3 ? second1 : third1));
    e.select(0);
    e.reset();
    CHECK(clean_run() == clean);
    e.reset();
  }
  e.select(1);
  e.reset();
  e.select(0);
  for (int r = 0; r < 2; ++r) {   // the same after one card's submit is refused by the driver
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    e.select(0);
    const uint32_t x = e.prefill(code, chunk);
    CHECK(submit_refused(r ? "a step on card 1" : "a step on card 0", r == 0, r == 1, [&] { (void)e.append(x); }));
    CHECK(throws([&] { (void)e.append(x); }));
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    CHECK(clean_run() == clean);
  }
  std::puts("T4: a failed call refuses its own requests until their reset, the one beside goes on; a throw inside the "
            "prompt walk the same");

  for (int n : {13, 15}) {   // the word of the card that waits for the rows, in two crossings (the ones between are the senders')
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    e.select(0);
    CHECK(word_lost(n, [&] { (void)e.prefill(code, chunk); }));
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
    }
    CHECK(clean_run() == clean);
  }
  std::puts("T9: a crossing of the prompt pass that never arrives is an error within its bound; then the same ids as before");

  // T10: a prompt pass its hook stopped, then one with a lost crossing: a restore goes on with no reset between
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  {
    const std::vector<uint32_t> p(agentic.begin(), agentic.begin() + 5000);
    const auto steps = [&](uint32_t id) {   // the selected request's next ids from `id`
      std::vector<uint32_t> out{id};
      for (uint32_t i = 0; i < 8; ++i) out.push_back(e.append(out.back()));
      return out;
    };
    e.select(1);
    const uint32_t x1 = e.prefill(chat, chunk);
    std::vector<std::byte> state1(e.state_bytes());
    e.save_state(state1.data());
    const auto want1 = steps(x1);
    const auto rewind1 = [&] {   // request 1 at its prompt's end again: its state alone, its KV rows are on the cards
      e.select(1);
      e.load_state(state1.data(), uint32_t(chat.size()));
    };
    e.select(0);
    const uint32_t x0 = e.prefill(p, chunk);
    const auto want0 = steps(x0);
    e.reset();
    rewind1();
    uint32_t at = 0;
    std::vector<std::byte> state0(e.state_bytes()), kv0;
    e.select(0);
    e.set_block_hook([&](uint32_t end, bool) {
      at = end;
      e.save_state(state0.data());
      kv0.resize(e.kv_bytes(end));
      e.save_kv(0, end, kv0.data());
      throw std::runtime_error("cancelled");
    });
    CHECK(throws([&] { (void)e.prefill(p, chunk); }));
    e.set_block_hook({});
    CHECK(at > 0 && at < p.size());
    const auto retry0 = [&] {
      e.select(0);
      e.load_state(state0.data(), at);
      e.load_kv(0, at, kv0.data());
      CHECK(e.prefill(std::vector<uint32_t>(p.begin() + at, p.end()), chunk) == x0);
      CHECK(steps(x0) == want0);
    };
    CHECK(throws([&] { (void)e.append(x0); }));
    e.select(1);
    CHECK(steps(x1) == want1);
    retry0();
    if (real_word) {
      e.reset();
      rewind1();
      e.select(0);
      CHECK(word_lost(1, [&] { (void)e.prefill(p, chunk); }));
      CHECK(throws([&] { (void)e.append(x0); }));
      retry0();
      e.select(1);   // it was not in the failed pass: it goes on
      CHECK(steps(x1) == want1);
    }
    same_tables(e, "the restores after a stopped and a failed prompt pass");
  }
  std::puts("T10: a prompt pass its hook stopped, one with a lost crossing: each request's restore gives its own ids");

  // T11: failures beside a decoding request
  for (uint32_t s = 0; s < 4; ++s) {
    e.select(s);
    e.reset();
  }
  {
    const std::vector<uint32_t> p(agentic.begin(), agentic.begin() + 5000);
    const auto steps = [&](uint32_t id) {   // the selected request's next ids from `id`
      std::vector<uint32_t> out{id};
      for (uint32_t i = 0; i < 8; ++i) out.push_back(e.append(out.back()));
      return out;
    };
    // request 2 decodes: a stretch (its drafts from `id`, then its next two ids) from where it stands, with no
    // restore. First with nothing beside it, a stretch a failure below; then from its prompt's end again.
    constexpr uint32_t kFailures = 8;
    const auto beside = [&](uint32_t& id) {
      e.select(2);
      std::vector<uint32_t> out;
      if (draft) {
        const auto d = e.propose(id, 3);
        out.assign(d.begin(), d.end());
      }
      for (uint32_t i = 0; i < 2; ++i) out.push_back(id = e.append(id));
      return out;
    };
    e.select(2);
    const uint32_t x2 = e.prefill(chat, chunk);
    std::vector<std::vector<uint32_t>> want2;
    for (uint32_t id = x2; want2.size() < kFailures;) want2.push_back(beside(id));
    e.reset();
    CHECK(e.prefill(chat, chunk) == x2);
    uint32_t id2 = x2, failures = 0;
    const auto goes_on = [&] {   // not refused, and its own ids
      try {
        return beside(id2) == want2.at(failures++);
      } catch (const std::runtime_error& ex) {
        std::printf("T11: the request beside was refused: %s\n", ex.what());
        return false;
      }
    };
    const auto refused = [&](uint32_t slot) {
      e.select(slot);
      return throws([&] { (void)e.append(x2); });
    };
    // a 5,000-id prompt's walk, two chunks in flight, stopped between two units (an odd count), after card 0's part of
    // a unit (an even one) and inside a part, where a kernel binary missing at its first use throws
    e.select(0);
    const uint32_t x0 = e.prefill(p, chunk);
    const auto want0 = steps(x0);
    for (const auto& [parts, in_part] : {std::pair<uint32_t, bool>{5, false}, {122, false}, {61, true}}) {
      e.select(0);
      e.reset();
      e.throw_in_walk(parts, in_part);
      CHECK(throws([&] { (void)e.prefill(p, chunk); }));
      CHECK(e.prompt_lists_idle());
      CHECK(refused(0));
      CHECK(goes_on());
    }
    e.select(0);
    e.reset();
    CHECK(e.prefill(p, chunk) == x0);
    CHECK(steps(x0) == want0);
    // two requests' prompts in one call, its walk stopped the same ways. `first` fills the first chunk with request
    // 0's rows and the head of request 1's, whose rest is the second chunk.
    using Runs = std::vector<runtime::inkling2::Engine::PrefillRunIn>;
    const auto pass = [&](const Runs& in) {
      e.prefill_runs(in);
      std::vector<std::vector<uint32_t>> out;
      for (uint32_t q : {0u, 1u}) {
        const uint32_t first = e.prefill_head(q);
        e.select(q);
        out.push_back(steps(first));
      }
      return out;
    };
    const auto reset01 = [&] {
      for (uint32_t q : {0u, 1u}) {
        e.select(q);
        e.reset();
      }
    };
    CHECK(code.size() < chunk);
    const Runs both{{0, code.data(), uint32_t(code.size()), true},
                    {1, p.data(), (chunk - uint32_t(code.size())) / 64 * 64 + chunk / 2, true}};
    reset01();
    const auto want01 = pass(both);
    for (uint32_t parts : {5u, 60u}) {
      reset01();
      e.throw_in_walk(parts);
      CHECK(throws([&] { (void)pass(both); }));
      CHECK(e.prompt_lists_idle());
      CHECK(refused(0) && refused(1));
      CHECK(goes_on());
    }
    // each chunk one request's rows: the walk reads that request's buffers while it records the chunk's parts. Stopped
    // inside a part, the cards read the selected request's again: its reset first, then the other's, and the call
    const Runs own{{0, p.data(), chunk, true}, {1, p.data() + chunk, 1000, true}};
    reset01();
    const auto want_own = pass(own);
    reset01();
    e.throw_in_walk(7, true);
    CHECK(throws([&] { (void)pass(own); }));
    CHECK(e.prompt_lists_idle());
    {
      const uint32_t sel = e.selected();
      CHECK(sel < 2 && e.card(0).selected() == sel && e.card(1).selected() == sel);
      e.reset();
      CHECK(refused(1 - sel));
      e.reset();
    }
    CHECK(goes_on());
    CHECK(pass(own) == want_own);
    reset01();
    CHECK(pass(both) == want01);
    // a list left out of a row step of requests 0 and 1: they are refused, request 2 goes on
    {
      const std::vector<Tp::RowRun> runs{{0, {want01[0].back()}}, {1, {want01[1].back()}}};
      e.drop_next(1);
      CHECK(throws([&] { (void)e.verify_rows(runs); }));
      CHECK(refused(0) && refused(1));
      CHECK(goes_on());
    }
    reset01();
    CHECK(pass(both) == want01);
    CHECK(failures <= kFailures);
    same_tables(e, "the calls that failed beside a decoding request");
  }
  std::puts("T11: a throw in a prompt's walk, in two prompts' walk and a row step without a list: both cards at rest, "
            "the request beside goes on");
  std::puts("inkling2_tp_pool_test OK");
  return 0;
}
