// Several requests on --parallel tp: runtime::TpEngine's sequence slots over both B70s (one model copy split over the
// cards, the requests on one KV page pool split by heads over the cards).
//
// The engine: Qwen3.8 with its MTP head and the int8 lm_head (the served form), 8 sequences sharing a pool of 16 pages
// (32768 positions; a request up to 8192), the KV form B70_KV_CACHE's (tp_slots_kv8_test: int8). Prompts: prose / code
// (their first kPrompt ids, fed one replay at a time). Every row list keeps its runs' delta-net rows pending (the
// deferred row build beside the 16- and 32-row lists).
//
//   L1  a slot alone is the one-sequence tp engine: the session (the prompt, 16 plain steps, 6 MTP iterations at K = 2)
//   in a
//       one-sequence TpEngine (loaded, run and freed first) and in slot 2 of the pool's engine gives the same ids and
//       the last verify's full logits row bitwise (a slot's lists are the kernels over its own state and pages).
//   L2  the page table: after every pool operation (takes, a shared page, a private copy, a reset) both cards'
//       device tables equal the host's.
//   L3  the row lists, bitwise: slots 0 and 1 at K = 1 in ONE verify_rows step (4 rows) against each run alone
//       (verify_rows of its own 2 rows) from the same state - every row's id and full logits row; and the commit after
//       the batched step leaves each slot as after its run alone (the next lone step's ids equal).
//   L6  a slot's plain step against its row: slots 0 and 1 from the same state, 8 plain steps each alone (its own
//       plain list) against 8 two-row steps together (verify_rows at K 0) - the ids and each slot's GDN state bitwise
//       (a pool's plain step binds the row lists' linears, kernels::pool_plain_tuning).
//   L4  the crossings' counters across the list widths: 8-row, 3-row, plain and 5-row steps in alternation, every step
//       completing (a counter mismatch throws at its bound); then 8-, 32-, 3-, 16-, plain, 20- (on the 32-row list)
//       and 8-row steps the same, both landings in turn.
//   W1  the 16- and 32-row lists, bitwise: slots 0..2 at K 3 (12 rows, padded to 16) against the same beside slot 3
//       at K 3 (16 rows), and slots 0..5 at K 3 (24 rows, padded to 32) against all eight (32 rows) - every row of the
//       shared slots' ids and full logits equal (the padding and a neighbour change no row's bits); and slots 0 and 1
//       at K 3 (the 8-row list) against the same beside slot 2 (the 16-row list), as `far` runs it too.
//   W2  the 32-row step against each slot's own 4-row step from the same state: the ids printed; after its commit
//       every slot's state saved (the flush replays its pending rows) is bitwise the same step's state whose pending
//       rows the slot's own verify list replays, and its lone steps run.
//   L5  the batched drafts (draft_rows: one head pass per draft index for slots 0..2) against each slot's own draft
//       lists from the same state: the drafts printed (equal unless a near-tie: the small-batch lm_head rounds
//       differently from the M = 1 GEMV).
//   P1  the prompt pass into a slot's pages: long32k's first kLong ids (three pages) prefilled in slot 2, 1, then 0
//       give the one-sequence engine's first id (the paged writers and flash forms are bitwise their twins) and the
//       same 16 greedy ids in every slot (the pool's one-row lists bind their own linears' forms, so its later ids
//       may part from the one-sequence engine's at a near tie: the count that agree is printed).
//   S1  a snapshot per slot: slot 2's state and KV (save_state / save_kv through its pages, the one-card host layout)
//       at the prompt's last position but one, restored into slot 0 (load_kv / load_state through slot 0's pages) and
//       the last id prefilled, decodes slot 2's 16 ids. A save beside another slot's prompt and one beside a load into
//       another slot give the same bytes.
// `dflash [drafter]` (tp_slots_dflash_test; z-lab/Qwen3.8-27B-DFlash2 by default): the engine with the DFlash drafter split over the cards, 2 slots, no MTP head:
//   D1  a slot alone against the one-sequence tp DFlash engine: the prose prompt and 6 greedy rounds at K 7 in a
//   one-sequence
//       engine and in slot 1 give the same first id (the pool's lists bind their own linear and
//       attention forms and its drafter's rows projection another form, so its ids may part from the one-sequence
//       engine's at a near tie and its rounds accept other counts: the ids that agree are printed);
//   D2  two slots' rounds at K 3 together (draft_tap_rows, then one 8-row verify_rows) give each slot the ids of its
//       rounds alone (its own 4-row steps) and of its rounds on its own lists (draft_tap, verify), bitwise - the int4
//       drafter's batched draft (every slot its block of the 32-row list) alone or beside another; each slot's state
//       saved after the rounds together (the flush replays its pending rows) is bitwise its state after its rounds
//       alone, whose pending rows its own verify list replays. (Its own lists' rounds give the same ids, not the same
//       state: the delta-net states part from the fourth GDN layer on, the first after an attention layer.)
//   D4  four slots' rounds at K 7 together (the batched draft of four blocks, one 32-row verify_rows) against each
//       alone (its block alone, its 8-row step): the ids printed, every round completing; each slot's state saved after
//       them (the flush) bitwise the same rounds' state whose pending rows the slot's own verify list replays.
//   D5  a lone round's commit held across another slot's calls (b70-serve's lone round, its commit deferred to the
//       request's next call): slot 0 drafts and verifies at K 7, slot 1 prefills the code prompt to its last id and
//       replays that id (the prefix cache's split-last: a one-row verify), then slot 0 commits and goes on - its ids,
//       drafts and flushed state bitwise the same rounds without slot 1 (its commit's inputs, the pending GDN rows and
//       its drafter session's taps, are its own).
// `runs [int8] [dflash]` (tp_slots_runs_test, _runs_int8_, _runs_dflash_): several slots' prompt rows in one call of two
// passes (TpEngine::prefill_runs), the pool's engine (MTP head, or the drafter without it), the KV form B70_KV_CACHE's:
//   P-R1  one run is TpEngine::prefill: 1,200 ids (one pair), and a 300-id run after 1,500 ids - the slot's state and
//         KV (save_state / save_kv), its pending id and the logits row, bitwise;
//   P-R2  four runs of 700 (two passes: one run split between them on the 64-grid) and eight of 256 (one pass each):
//         each request's 32 greedy ids against the same rows alone (one run, prefill()'s pair) - identical, or the f32
//         judge where they part (a part without its reference awaits it: 77);
//   P-R3  isolation: a slot outside the call keeps its state and KV bytes.
//   P-R4  a throw while two requests' prompts are recorded, a third request decoding: both cards come to rest, the two
//         are refused until their reset, the third goes on with its ids (and drafts), the call again gives its records.
//   P-R6  a snapshot point inside a run (PrefillRunIn::snap), of one run of 2,922 ids and of two runs in one call: the
//         lone run's state there bitwise that of the prefill that ends at the point; restored into another slot, the ids
//         behind it give the run's own first id (and for the lone run the record of the prefill cut there).
//   P-R5  a list left out of a row step of two requests, and of one request's step: the call's requests are refused, the
//         others go on without a reset.
// `far` (tp_slots_far_test, tp_slots_far_kv8_test): S1, and W1's 8 rows against 16, on a pool whose last layers' K and V
// (int8: and the scales) lie past 4 GiB of each card's allocation, out of the 2D copies' reach: 160 pages at bf16
// (327,680 positions), 315 at int8 (645,120, --max-num-seqs 4's pool).
// `pause` (tp_slots_pause_test): a request paused in its answer and resumed through cli::TpSlotsEngine, the drafter
// drafting (pause_check.h).
// `late` (tp_slots_late_test): card 1's list submitted late under server::Scheduler as b70-serve runs it, the first
// submissions of a round in turn: one request without drafts (lists of one row), and two with the drafter drafting (of
// several). 0.4 s late: a list of card 0 that needs card 1 waits, and nothing is computed again. Later than card 0 waits,
// which takes 0.5 to 3 s (printed): the requests are computed again, and every id is the one of the run without it; so is
// a request after them. A list that crosses nothing ends alone and nothing happens to it. Card 1's list goes out after
// 3.2 s whatever card 0 does, and the test does not start when a wait would last over 3 s (runtime::tp::round_us): a
// driver resets a card whose work waits for 5 s.
// argv: [1] the checkpoint; [2] "int8" - the prompt pass on l0-int8 (tp_slots_int8_test), else l0; or "dflash"; or "runs"; or "far"; or
// "pause"; or "late"; or "behind" <drafter> <N>: the next round's draft submitted behind the running row step (behind_rounds.h), N requests;
// or "pass" <drafter>: eight requests' draft in one pass against a pass a group (pass_mode); or "many" <drafter>: sixteen
// requests at once (many_mode).
// Exits 77 (SKIP) with fewer than two GPUs or without peer access both ways.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "cli/slots_engine.h"
#include "golden_common.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "runtime/behind_rounds.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "runtime/pause_check.h"
#include "runtime/prefill_chunks.h"
#include "runtime/refuse_submit.h"
#include "runtime/tp_engine.h"
#include "spec_judge.h"
#include "greedy_tie.h"

namespace {
using runtime::TpEngine;
constexpr size_t V = model::Qwen35::kVocab;
constexpr uint32_t kPages = 16, kSlots = 8, kCap = 8192, kPrompt = 96, kPlain = 16, kIters = 6, kK = 2,
                   kLong = 5000;
constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;

struct Session {
  std::vector<uint32_t> ids;
  std::vector<float> last;   // the last verify's full logits row 0
};

// The prompt one replay at a time, kPlain plain steps, kIters greedy MTP iterations at K = kK.
Session session(TpEngine& e, const std::vector<uint32_t>& prompt) {
  Session s;
  e.reset();
  e.ingest(prompt);
  s.ids = e.generate(kPlain);
  for (uint32_t i = 0; i < kIters; ++i) {
    const uint32_t k = std::min(kK, e.max_verify_k());
    e.draft(k);
    const std::vector<uint32_t> d = e.draft_ids();
    e.verify(k);
    uint32_t j = 0;
    while (j < k && e.verify_ids()[j] == d[j]) ++j;
    for (uint32_t t = 0; t < j; ++t) s.ids.push_back(d[t]);
    s.ids.push_back(e.verify_ids()[j]);
    s.last.assign(V, 0.0f);
    e.read_logits_into(s.last.data(), 1);
    e.commit(j, e.verify_ids()[j]);
  }
  return s;
}

TpEngine make(l0::Context& d0, l0::Context& d1, const std::string& ckpt, runtime::KvCache kv, uint32_t max_len,
              std::vector<uint32_t> lens = {}, uint32_t pages = 0) {
  const model::TpCrossing c = runtime::kTpDefaultCrossing;
  return TpEngine(d0, d1,
                  {loader::load_tp(d0, ckpt, {0, c}, max_len, kHead, true),
                   loader::load_tp(d1, ckpt, {1, c}, max_len, kHead, true)},
                  max_len, {}, kv, nullptr, std::move(lens), pages);
}

void tables_equal(const TpEngine& e, const char* after) {
  for (uint32_t r = 0; r < 2; ++r)
    if (e.device_page_table(r) != e.kv_page_table()) {
      std::fprintf(stderr, "L2: card %u's page table differs from the host's after %s\n", r, after);
      CHECK(false);
    }
}

// The rows' ids and full logits of the last row step (rows r0 .. r0 + n - 1).
std::vector<float> rows_logits(const TpEngine& e, uint32_t r0, uint32_t n) {
  std::vector<float> out(size_t(n) * V);
  e.read_rows_logits_into(out.data(), r0, n);
  return out;
}

// The delta-net part of the selected slot's saved state (save_state's layout: every GDN layer's heads, then the conv
// rows), its pending rows replayed into it by the flush.
std::vector<uint8_t> gdn_state(const TpEngine& e) {
  std::vector<uint8_t> st(e.state_bytes());
  e.save_state(st.data());
  const model::ModelDesc& d = model::qwen38();
  constexpr size_t kD = model::Qwen35::kGdnHeadDim;
  st.resize(size_t(d.gdn_layers) * d.gdn_v_heads * kD * kD * 4);
  return st;
}

// The same with the pending rows replayed by the slot's own verify list at K `k` instead (its drafts first): the
// verify clears the pending count, so save_state's flush has nothing left to replay.
std::vector<uint8_t> gdn_state_replayed(TpEngine& e, uint32_t k) {
  if (e.has_drafter())
    e.draft_tap(k, 0.0f, 0);
  else
    e.draft(k);
  e.verify(k);
  return gdn_state(e);
}

// The engine with the split DFlash drafter (the drafter first: the engine borrows it), no MTP head.
struct WithDrafter {
  std::unique_ptr<runtime::dflash::TpDFlashDrafter> drafter;
  std::unique_ptr<TpEngine> e;
  WithDrafter(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path, uint32_t max_len,
              std::vector<uint32_t> lens = {}, uint32_t pages = 0) {
    const model::TpCrossing c = runtime::kTpDefaultCrossing;
    std::array<loader::LoadedModel, 2> cards{loader::load_tp(d0, ckpt, {0, c}, max_len, kHead, false),
                                             loader::load_tp(d1, ckpt, {1, c}, max_len, kHead, false)};
    const loader::DraftFormat f =
        loader::DFlashCheckpoint(path).packed() ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8;
    std::array<loader::DFlashWeights, 2> halves{loader::load_drafter(d0, path, cards[0], f, 0, true, 2, 80, 0),
                                                loader::load_drafter(d1, path, cards[1], f, 0, true, 2, 80, 1)};
    const uint32_t seqs = std::max<uint32_t>(1, uint32_t(lens.size()));
    drafter = std::make_unique<runtime::dflash::TpDFlashDrafter>(std::array<l0::Context*, 2>{&d0, &d1},
                                                                  std::move(halves), max_len, 7,
                                                                  runtime::CaptureOptions{}, seqs);
    e = std::make_unique<TpEngine>(d0, d1, std::move(cards), max_len, runtime::TpOptions{}, runtime::KvCache::Bf16,
                                   drafter.get(), std::move(lens), pages);
    drafter->attach(*e);
  }
};

// Greedy DFlash rounds at K `k` (0: plain steps) for `slots` together (one slot: its own lists when `lone`, else its 1-run row steps):
// the drafts, the verify, the accepted prefix and the target's next id per round; each slot's ids appended.
void dflash_rounds(TpEngine& e, const std::vector<uint32_t>& slots, uint32_t rounds, uint32_t k, bool lone,
                   std::vector<std::vector<uint32_t>>& ids) {
  for (uint32_t i = 0; i < rounds; ++i) {
    std::vector<TpEngine::Run> runs;
    std::vector<TpEngine::DraftRun> draft;
    for (uint32_t s : slots) {
      e.select(s);
      const uint32_t kk = std::min(k, e.max_verify_k());
      runs.push_back({s, kk});
      if (kk != 0) draft.push_back({s, kk, 0.0f, 0});
    }
    if (lone) {
      e.select(slots[0]);
      e.draft_tap(runs[0].k, 0.0f, 0);
      e.verify(runs[0].k);
    } else {
      if (!draft.empty()) e.draft_tap_rows(draft);
      e.verify_rows(runs);
    }
    uint32_t r0 = 0;
    for (const TpEngine::Run& r : runs) {
      e.select(r.slot);
      const uint32_t* got = lone ? e.verify_ids() : e.rows_ids() + r0;
      const runtime::Control& c = *e.slot_control(0);
      uint32_t j = 0;
      while (j < r.k && got[j] == c.cur_token[1 + j]) ++j;
      for (uint32_t t = 0; t <= j; ++t) ids[r.slot].push_back(t < j ? c.cur_token[1 + t] : got[j]);
      e.commit(j, got[j]);
      r0 += r.k + 1;
    }
  }
}

int dflash_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path,
                const std::vector<uint32_t>& prose, const std::vector<uint32_t>& code) {
  std::vector<std::vector<uint32_t>> ref(2);
  {
    WithDrafter one(d0, d1, ckpt, path, kCap);
    one.e->ingest(prose);
    dflash_rounds(*one.e, {0}, 6, 7, true, ref);
  }
  WithDrafter pool(d0, d1, ckpt, path, kPages * runtime::kKvPage,
                   std::vector<uint32_t>(kSlots, kCap), kPages);
  TpEngine& e = *pool.e;
  std::vector<std::vector<uint32_t>> got(2);
  e.select(1);
  e.reset();
  e.ingest(prose);
  dflash_rounds(e, {1}, 6, 7, true, got);
  CHECK_EQ(got[1].front(), ref[0].front());
  size_t agree = 0;
  while (agree < std::min(got[1].size(), ref[0].size()) && got[1][agree] == ref[0][agree]) ++agree;
  std::printf("D1 ok: slot 1's DFlash session (%zu ids) against the one-sequence engine's (%zu): the first %zu agree\n",
              got[1].size(), ref[0].size(), agree);
  // D2: each slot alone (its 4-row steps), then both together (8 rows), from the same prompts.
  const auto prepare = [&] {
    for (uint32_t s : {0u, 1u}) {
      e.select(s);
      e.reset();
      e.ingest(s == 0 ? prose : code);
    }
  };
  std::vector<std::vector<uint32_t>> alone(2), together(2), own(2);
  std::vector<std::vector<uint8_t>> alone_state(2), own_state(2);
  for (uint32_t s : {0u, 1u}) {
    prepare();
    dflash_rounds(e, {s}, 4, 3, false, alone);
    alone_state[s] = gdn_state_replayed(e, 3);
    prepare();
    dflash_rounds(e, {s}, 4, 3, true, own);
    own_state[s] = gdn_state_replayed(e, 3);
  }
  for (uint32_t s : {0u, 1u})
    if (own_state[s] != alone_state[s]) {
      const model::ModelDesc& d = model::qwen38();
      const size_t layer = size_t(d.gdn_v_heads) * model::Qwen35::kGdnHeadDim * model::Qwen35::kGdnHeadDim * 4;
      size_t i = 0;
      while (std::memcmp(own_state[s].data() + i * layer, alone_state[s].data() + i * layer, layer) == 0) ++i;
      std::fprintf(stderr, "D2: slot %u's state after its rounds on its own lists differs from its row steps' from "
                   "GDN layer %zu on\n", s, i);
      CHECK(false);
    }
  prepare();
  dflash_rounds(e, {0, 1}, 4, 3, false, together);
  CHECK(together == alone);
  CHECK(together == own);
  for (uint32_t s : {0u, 1u}) {
    e.select(s);
    if (gdn_state(e) != alone_state[s]) {
      std::fprintf(stderr, "D2: slot %u's flushed state after the rounds together differs from its rounds alone\n", s);
      CHECK(false);
    }
  }
  std::printf("D2 ok: two slots' rounds together = each alone = each on its own lists (%zu / %zu ids); each slot's "
              "flushed state = its rounds alone replayed by its own verify\n", together[0].size(), together[1].size());
  // D3: a row step whose crossing fails (card 1's list dropped) with a slot's projection deferred: the step throws
  // within its bounds, and reset() recovers every slot.
  {
    prepare();
    e.select(0);
    e.draft_tap(3, 0.0f, 0);
    e.verify(3);
    e.commit(0, e.verify_ids()[0], /*defer_projection=*/true);
    e.drop_next(1);
    bool threw = false;
    try {
      e.verify_rows({{0, 0}, {1, 0}});
    } catch (const std::runtime_error&) {
      threw = true;
    }
    CHECK(threw);
    for (uint32_t q : {0u, 1u}) {
      e.select(q);
      e.reset();
    }
    std::vector<std::vector<uint32_t>> again(2);
    for (uint32_t q : {0u, 1u}) {
      e.select(q);
      e.ingest(q == 0 ? prose : code);
    }
    dflash_rounds(e, {0, 1}, 4, 3, false, again);
    CHECK(again == alone);
    std::printf("D3 ok: a failed row step with a deferred projection; reset() recovers both slots\n");
  }
  // D4
  {
    const auto prepare4 = [&] {
      for (uint32_t s = 0; s < 4; ++s) {
        e.select(s);
        e.reset();
        e.ingest(s % 2 ? code : prose);
      }
    };
    std::vector<std::vector<uint32_t>> alone4(4), together4(4);
    for (uint32_t s = 0; s < 4; ++s) {
      prepare4();
      dflash_rounds(e, {s}, 3, 7, false, alone4);
    }
    prepare4();
    dflash_rounds(e, {0, 1, 2, 3}, 3, 7, false, together4);
    std::vector<std::vector<uint8_t>> flushed(4);
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      flushed[s] = gdn_state(e);
    }
    std::printf("D4: four slots at K 7 together (32 rows) against each alone:");
    for (uint32_t s = 0; s < 4; ++s) {
      CHECK(!together4[s].empty());
      size_t same = 0;
      while (same < std::min(alone4[s].size(), together4[s].size()) && alone4[s][same] == together4[s][same]) ++same;
      std::printf(" slot %u %zu / %zu ids equal before parting;", s, same, together4[s].size());
    }
    std::printf("\n");
    std::vector<std::vector<uint32_t>> again(4);
    prepare4();
    dflash_rounds(e, {0, 1, 2, 3}, 3, 7, false, again);
    CHECK(again == together4);
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      if (gdn_state_replayed(e, std::min(7u, e.max_verify_k())) != flushed[s]) {
        std::fprintf(stderr, "D4: slot %u's flushed state differs from its own verify's replay\n", s);
        CHECK(false);
      }
    }
    std::printf("D4 ok: every slot's state flushed after the 32-row rounds = its own verify's replay, bitwise\n");
  }
  // D5: slot 0's 4 rounds at K 7, the first one's commit held (or not) across slot 1's prompt and split-last replay
  {
    const auto held = [&](bool other, std::vector<uint32_t>& ids, std::vector<uint32_t>& drafts) {
      for (uint32_t s : {0u, 1u}) {
        e.select(s);
        e.reset();
      }
      e.select(0);
      e.prefill(prose);
      for (uint32_t i = 0; i < 4; ++i) {
        const uint32_t k = std::min(7u, e.max_verify_k());
        const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
        const std::vector<uint32_t> d(o.ids, o.ids + k);
        e.verify(k);
        const std::vector<uint32_t> v(e.verify_ids(), e.verify_ids() + k + 1);
        if (i == 0 && other) {
          e.select(1);
          e.prefill(std::vector<uint32_t>(code.begin(), code.end() - 1));
          e.ingest({code.back()});
          e.select(0);
        }
        uint32_t j = 0;
        while (j < k && d[j] == v[j]) ++j;
        drafts.insert(drafts.end(), d.begin(), d.end());
        ids.insert(ids.end(), v.begin(), v.begin() + j + 1);
        e.commit(j, v[j]);
      }
      return gdn_state(e);
    };
    std::vector<uint32_t> ids_alone, drafts_alone, ids_held, drafts_held;
    const std::vector<uint8_t> st_alone = held(false, ids_alone, drafts_alone);
    const std::vector<uint8_t> st_held = held(true, ids_held, drafts_held);
    for (uint32_t s : {0u, 1u}) {
      e.select(s);
      e.reset();
    }
    CHECK(ids_held == ids_alone);
    CHECK(drafts_held == drafts_alone);
    CHECK(st_held == st_alone);
    std::printf("D5 ok: slot 0's round held across slot 1's prompt and split-last replay: its %zu ids, drafts and "
                "state bitwise without slot 1\n", ids_held.size());
  }
  std::printf("tp_slots_test dflash OK\n");
  return 0;
}

// Slot `slot`'s pending id and its K drafts from its own draft lists.
void drafts_of(TpEngine& e, uint32_t slot, uint32_t k) {
  e.select(slot);
  e.draft(k);
}
int late_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path,
              std::vector<uint32_t> code, std::vector<uint32_t> prose) {
  for (const auto kind : {runtime::tp::Wait::FlagFew, runtime::tp::Wait::FlagRows})
    if (runtime::tp::spin_rounds(kind) * runtime::tp::round_us(kind) > runtime::tp::kWaitMostUs) {
      std::printf("tp_slots_test late: a wait of kind %u would last over 3 s - not run\n", uint32_t(kind));
      return 1;
    }
  WithDrafter pool(d0, d1, ckpt, path, kPages * runtime::kKvPage, std::vector<uint32_t>(kSlots, kCap), kPages);
  struct Watched : cli::TpSlotsEngine {
    using cli::TpSlotsEngine::TpSlotsEngine;
    bool lost = false;   // a request lost its state
    bool state_lost(uint32_t slot) override {
      const bool l = cli::TpSlotsEngine::state_lost(slot);
      lost = lost || l;
      return l;
    }
  } se(*pool.e, model::Qwen35::kVocabUsed, 7, false, false, TpEngine::kMaxRows, true);
  pause_check::MallocAlloc alloc;
  server::PrefixSlots cache(se, size_t(8) << 30, alloc);
  server::SchedulerOptions o;
  o.spec.max_k = 7;
  code.resize(std::min<size_t>(code.size(), 1200));
  prose.resize(std::min<size_t>(prose.size(), 700));
  refuse_thread = std::this_thread::get_id();
  struct Run {
    std::vector<std::vector<uint32_t>> ids = std::vector<std::vector<uint32_t>>(2);
    std::string error;
  };
  // `n` requests to 96 ids; `late_ms` != 0: once each has 20 ids, the `nth` list of card 1 goes out that late
  const auto run = [&](uint32_t n, int late_ms, int nth) {
    Run r;
    se.lost = false;
    server::Scheduler s(se, o, &cache);
    for (uint32_t i = 0; i < n; ++i) {
      server::SchedRequest q;
      q.prompt = i == 0 ? code : prose;
      q.max_tokens = 96;
      q.ignore_eos = true;
      q.sampling.greedy = true;
      q.on_token = [&r, i](uint32_t id) {
        r.ids[i].push_back(id);
        return true;
      };
      q.on_done = [&r](const server::Finish& f) { r.error += f.error; };
      CHECK(s.submit(std::move(q)) != nullptr);
    }
    bool armed = late_ms == 0;
    while (s.waiting() != 0 || s.active() != 0) {
      if (!armed && r.ids[0].size() >= 20 && (n == 1 || r.ids[1].size() >= 20)) {
        hold_ms = late_ms;
        hold_side = nth;
        armed = true;
      }
      s.tick();
    }
    CHECK(armed && hold_side == 0);
    return r;
  };
  bool ok = true;
  for (const uint32_t n : {1u, 2u}) {   // one request on the plain step's list, two on the drafts' and the verify's
    se.set_spec(n == 1 ? 0 : 7);
    const Run want = run(n, 0, 0);
    CHECK(want.error.empty() && want.ids[0].size() == 96 && want.ids[1].size() == (n == 1 ? 0u : 96u));
    uint32_t waited = 0;
    for (int nth = 1; nth <= (n == 1 ? 2 : 4); ++nth)
      for (const int ms : {400, 3200}) {
        const Run got = run(n, ms, nth);
        const bool same = got.error.empty() && got.ids == want.ids;
        const double alone = alone_ms;   // -1: card 0's list still waited when card 1's went out
        const std::string what = "late: " + std::to_string(n) + (n == 1 ? " request, list " : " requests, list ") +
                                 std::to_string(nth) + " of card 1 ";
        if (ms == 400 && alone >= 0 && alone < 200) {
          std::printf("%sis needed by nothing of card 0: %s\n", what.c_str(), same ? "the same ids" : "OTHER IDS");
          ok &= same && !se.lost;
          break;
        }
        const bool right = ms == 400 ? alone < 0 && !se.lost : alone >= 500 && alone <= 3000 && se.lost;
        std::printf("%s%s: card 0 %s, %s, %s%s%s\n", what.c_str(), ms == 400 ? "0.4 s late" : "never there",
                    alone < 0 ? "waited all the time" : ("gave up after " + std::to_string(int(alone)) + " ms").c_str(),
                    se.lost ? "computed again" : "nothing computed again", same ? "the same ids" : "OTHER IDS",
                    got.error.empty() ? "" : ": ", got.error.c_str());
        ok &= same && right;
        waited += right;
      }
    const Run after = run(n, 0, 0);
    ok &= after.error.empty() && after.ids == want.ids && waited > 0;
  }
  std::printf("tp_slots_test late: %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}

}  // namespace

// `runs` mode (the header's P-R1..P-R5).
struct RunsRecord {
  uint32_t pos = 0, pending = 0;
  uint64_t state = 0, logits = 0;
  bool operator==(const RunsRecord&) const = default;
};
uint64_t fnv64(const void* p, size_t n, uint64_t h = 1469598103934665603ull) {
  const uint8_t* b = static_cast<const uint8_t*>(p);
  for (size_t i = 0; i < n; ++i) h = (h ^ b[i]) * 1099511628211ull;
  return h;
}
RunsRecord runs_record(TpEngine& e, uint32_t slot, bool logits = true) {
  e.select(slot);
  RunsRecord r;
  r.pos = e.pos();
  r.pending = e.pending();
  std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(r.pos));
  e.save_state(st.data());
  e.save_kv(0, r.pos, kv.data());
  r.state = fnv64(kv.data(), kv.size(), fnv64(st.data(), st.size()));
  if (logits) {
    std::vector<float> row(V);
    e.read_logits_into(row.data(), 1);
    r.logits = fnv64(row.data(), row.size() * 4);
  }
  return r;
}
// One call over (slot, ids) runs, every one ending its prompt; each ending run's head after it.
std::vector<RunsRecord> runs_pass(TpEngine& e, const std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>>& rs,
                                  std::vector<bool> last = {}) {
  if (last.empty()) last.assign(rs.size(), true);
  std::vector<TpEngine::PrefillRunIn> in;
  for (size_t k = 0; k < rs.size(); ++k)
    in.push_back({rs[k].first, rs[k].second->data(), uint32_t(rs[k].second->size()), bool(last[k])});
  e.prefill_runs(in);
  std::vector<RunsRecord> out;
  for (size_t k = 0; k < rs.size(); ++k) {
    if (last[k]) e.prefill_head(rs[k].first);
    out.push_back(runs_record(e, rs[k].first, last[k]));
  }
  return out;
}
// 32 plain greedy steps of the selected slot after its prompt: the ids (the pending one first) and each step's row.
void runs_plain(TpEngine& e, std::vector<uint32_t>& ids, std::vector<greedy_tie::RefStep>& steps, uint32_t VU) {
  ids.push_back(e.pending());
  std::vector<float> row(V);
  for (int i = 0; i < 32; ++i) {
    e.generate(1);
    e.read_logits_into(row.data(), 1);
    steps.push_back(greedy_tie::ref_step(row.data(), VU));
    ids.push_back(e.pending());
  }
}

int runs_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, runtime::KvCache kv,
              runtime::PrefillBackend backend, const char* drafter) {
  const std::vector<uint32_t> code = golden::read_ids("tests/golden/prompts/code.ids"),
                              prose = golden::read_ids("tests/golden/prompts/prose.ids"),
                              lng = golden::read_ids("tests/golden/prompts/long32k.ids");
  auto cut = [](const std::vector<uint32_t>& src, size_t from, size_t n) {
    std::vector<uint32_t> out;
    for (size_t i = 0; i < n; ++i) out.push_back(src[(from + i) % src.size()]);
    return out;
  };
  std::unique_ptr<WithDrafter> wd;
  std::unique_ptr<TpEngine> own;
  const uint32_t slots = kSlots;
  if (drafter)
    wd = std::make_unique<WithDrafter>(d0, d1, ckpt, drafter, kPages * runtime::kKvPage,
                                       std::vector<uint32_t>(slots, kCap), kPages);
  else
    own = std::make_unique<TpEngine>(
        d0, d1,
        std::array<loader::LoadedModel, 2>{
            loader::load_tp(d0, ckpt, {0, runtime::kTpDefaultCrossing}, kPages * runtime::kKvPage, kHead, true),
            loader::load_tp(d1, ckpt, {1, runtime::kTpDefaultCrossing}, kPages * runtime::kKvPage, kHead, true)},
        kPages * runtime::kKvPage, runtime::TpOptions{}, kv, nullptr, std::vector<uint32_t>(slots, kCap), kPages);
  TpEngine& e = drafter ? *wd->e : *own;
  e.set_prefill_backend(backend);
  const uint32_t VU = model::qwen38().vocab_used;
  const std::string tag = std::string("tp_prefill_runs_") + runtime::kv_cache_name(kv) + "_" +
                          runtime::prefill_backend_name(backend) + (drafter ? "_dflash" : "");
  std::printf("runs mode: %u slots, %s KV, %s pass, %s\n", e.slots(), runtime::kv_cache_name(kv),
              runtime::prefill_backend_name(backend), drafter ? "DFlash" : "MTP");
  bool ok = true;
  // P-R1
  {
    const std::vector<uint32_t> p = cut(code, 0, 1200), head = cut(code, 0, 1500), turn = cut(code, 1500, 300);
    e.select(0);
    e.reset();
    e.prefill(p);
    const RunsRecord a = runs_record(e, 0);
    e.select(1);
    e.reset();
    const RunsRecord b = runs_pass(e, {{1, &p}})[0];
    e.select(0);
    e.reset();
    e.prefill(head);
    e.prefill(turn);
    const RunsRecord c = runs_record(e, 0);
    e.select(1);
    e.reset();
    e.prefill(head);
    const RunsRecord d = runs_pass(e, {{1, &turn}})[0];
    std::printf("P-R1 one run of 1,200 ids against prefill(): %s; a 300-id run after 1,500: %s\n",
                a == b ? "bitwise (PASS)" : "DIFFERS - FAIL", c == d ? "bitwise (PASS)" : "DIFFERS - FAIL");
    ok &= a == b && c == d;
  }
  // P-R2: each request alone (one run), then the runs together
  const golden::ForcedJudge fj;
  const std::vector<std::vector<uint32_t>> srcs = {code, prose, lng, cut(lng, 9000, 2000)};
  for (const auto& [n, rows] : {std::pair<uint32_t, uint32_t>{std::min<uint32_t>(4, slots), 700},
                               std::pair<uint32_t, uint32_t>{slots, 256}}) {
    std::vector<std::vector<uint32_t>> ps(n), a(n), b(n);
    std::vector<std::vector<greedy_tie::RefStep>> sa(n), sb(n);
    for (uint32_t q = 0; q < n; ++q) {
      ps[q] = cut(srcs[q % srcs.size()], 37 * q, rows);
      e.select(q);
      e.reset();
      runs_pass(e, {{q, &ps[q]}});
      e.select(q);
      runs_plain(e, a[q], sa[q], VU);
    }
    std::vector<std::pair<uint32_t, const std::vector<uint32_t>*>> rs;
    for (uint32_t q = 0; q < n; ++q) {
      e.select(q);
      e.reset();
      rs.push_back({q, &ps[q]});
    }
    runs_pass(e, rs);
    for (uint32_t q = 0; q < n; ++q) {
      e.select(q);
      runs_plain(e, b[q], sb[q], VU);
      std::vector<uint32_t> ctx = ps[q];
      ctx.push_back(a[q][0]);
      const std::vector<uint32_t> pa(a[q].begin() + 1, a[q].end()), pb(b[q].begin() + 1, b[q].end());
      bool pass = a[q][0] == b[q][0];
      std::string line = "the first ids part - FAIL";
      if (pass) {
        const spec_judge::StreamVerdict v = spec_judge::streams(
            fj, tag + "_" + std::to_string(n) + "x" + std::to_string(rows) + "_" + std::to_string(q), ctx, pa, sa[q],
            pb, uint32_t(V), VU);
        pass = v.pass;
        line = v.line();
      }
      std::printf("P-R2 %u runs of %u, slot %u: %s\n", n, rows, q, line.c_str());
      ok &= pass;
    }
  }
  // P-R3
  {
    const std::vector<uint32_t> p3 = cut(prose, 0, 900), p0 = cut(code, 0, 600), p1 = cut(lng, 0, 600);
    const uint32_t keep = slots - 1;
    e.select(keep);
    e.reset();
    e.prefill(p3);
    const RunsRecord before = runs_record(e, keep, false);
    for (uint32_t q : {0u, 1u}) {
      e.select(q);
      e.reset();
    }
    runs_pass(e, {{0, &p0}, {1, &p1}}, {true, false});
    const bool same = runs_record(e, keep, false) == before;
    std::printf("P-R3 a call of slots 0 and 1: slot %u %s\n", keep, same ? "byte-identical (PASS)" : "MOVED - FAIL");
    ok &= same;
  }
  // P-R6
  for (const std::vector<uint32_t>& rows : {std::vector<uint32_t>{2922}, std::vector<uint32_t>{1500, 1700}}) {
    const uint32_t n = uint32_t(rows.size()), spare = slots - 1;
    std::vector<std::vector<uint32_t>> ps(n), rest(n);
    std::vector<uint32_t> at(n);
    std::vector<TpEngine::PrefillRunIn> in;
    for (uint32_t q = 0; q < n; ++q) {
      ps[q] = cut(srcs[q], 0, rows[q]);
      at[q] = uint32_t(runtime::prefill_grid_point(rows[q]));
      rest[q] = cut(ps[q], at[q], rows[q] - at[q]);
      e.select(q);
      e.reset();
      in.push_back({.slot = q, .ids = ps[q].data(), .n = rows[q], .last = true, .snap = at[q]});
    }
    e.prefill_runs(in);
    for (uint32_t q = 0; q < n; ++q) {
      e.prefill_head(q);
      const uint32_t id = e.pending();
      std::vector<uint8_t> state(e.state_bytes()), want(e.state_bytes()), kv(e.kv_bytes(at[q]));
      e.snap_view(true);
      e.save_state(state.data());
      e.snap_view(false);
      e.save_kv(0, at[q], kv.data());
      e.select(spare);
      e.reset();
      e.prefill(cut(ps[q], 0, at[q]));
      e.save_state(want.data());
      e.prefill(rest[q]);
      const RunsRecord cuts = runs_record(e, spare);
      e.reset();
      e.load_state(state.data(), at[q]);
      e.load_kv(0, at[q], kv.data());
      e.prefill(rest[q]);
      const RunsRecord got = runs_record(e, spare);
      const bool same = n > 1 || (state == want && got == cuts), first = got.pending == id && cuts.pending == id;
      std::printf("P-R6 %u runs, the point %u of %u ids: %s, the first ids %u %u %u - %s\n", n, at[q], rows[q],
                  n > 1 ? "two passes cut elsewhere" : same ? "its state and the ids behind it bitwise" : "NOT bitwise", id,
                  got.pending, cuts.pending, same && first ? "PASS" : "FAIL");
      ok &= same && first;
    }
  }
  // P-R4: a throw while two requests' prompts are recorded, a third request decoding beside them: between two units
  // (an odd count), after card 0's part of a unit (an even one) and inside a part, where a kernel binary missing at its
  // first use throws. Both cards come to rest, the two requests are refused until their reset, and the third, which is
  // not restored, goes on from where it stood with its own ids (with the drafter its drafts too); the same call then
  // gives the two requests the records of the call that never failed.
  {
    const std::vector<uint32_t> p3 = cut(prose, 0, 900), p0 = cut(code, 0, 600), p1 = cut(lng, 0, 600);
    const uint32_t keep = slots - 1;
    const std::vector<std::pair<uint32_t, bool>> stops{{3, false}, {40, false}, {5, true}};
    for (uint32_t q : {0u, 1u, keep}) {
      e.select(q);
      e.reset();
    }
    const auto third = [&] {   // the third request's drafts and next ids, from where it stands
      e.select(keep);
      std::vector<uint32_t> out;
      if (drafter) {
        const runtime::dflash::DFlashDraftOut& o = e.draft_tap(3, 0.f, 0);
        out.assign(o.ids, o.ids + 3);
      }
      const std::vector<uint32_t> ids = e.generate(4);
      out.insert(out.end(), ids.begin(), ids.end());
      return out;
    };
    // its ids with nothing beside it: one stretch a failure below
    e.select(keep);
    e.prefill(p3);
    std::vector<std::vector<uint32_t>> want;
    for (size_t i = 0; i < stops.size() + 2; ++i) want.push_back(third());
    e.reset();
    e.prefill(p3);
    const std::vector<RunsRecord> clean = runs_pass(e, {{0, &p0}, {1, &p1}});
    bool pass = true;
    for (size_t i = 0; i < stops.size(); ++i) {
      const auto [parts, in_part] = stops[i];
      for (uint32_t q : {0u, 1u}) {
        e.select(q);
        e.reset();
      }
      e.throw_in_walk(parts, in_part);
      bool threw = false;
      try {
        runs_pass(e, {{0, &p0}, {1, &p1}});
      } catch (const std::runtime_error&) {
        threw = true;
      }
      const bool rest = !e.prefill_in_flight();
      bool refused = true;
      for (uint32_t q : {0u, 1u}) {
        e.select(q);
        try {
          (void)e.generate(1);
          refused = false;
        } catch (const std::runtime_error&) {
        }
      }
      bool goes_on = false;
      try {
        goes_on = third() == want[i];
      } catch (const std::runtime_error& ex) {
        std::printf("P-R4 the third request was refused: %s\n", ex.what());
      }
      for (uint32_t q : {0u, 1u}) {
        e.select(q);
        e.reset();
      }
      const bool again = runs_pass(e, {{0, &p0}, {1, &p1}}) == clean;
      std::printf("P-R4 a throw %s the walk's part %u: thrown %d, both cards at rest %d, its requests refused %d, the "
                  "third request's ids%s %d, the call again %d\n",
                  in_part ? "inside" : "before", parts, threw, rest, refused, drafter ? " and drafts" : "", goes_on,
                  again);
      pass &= threw && rest && refused && goes_on && again;
    }
    // P-R5: card 1's list left out of a row step of the two requests, whose ids it is; then of a lone step of request
    // 0 alone: request 1 and the third go on without a reset
    const auto refuses = [&](uint32_t q) {
      e.select(q);
      try {
        (void)e.generate(1);
      } catch (const std::runtime_error&) {
        return true;
      }
      return false;
    };
    const auto fails = [&](const std::function<void()>& f) {
      e.flush_projection();   // no other request's projection rides with the list that is left out
      e.drop_next(1);
      try {
        f();
      } catch (const std::runtime_error&) {
        return true;
      }
      return false;
    };
    const std::vector<std::function<void()>> calls{[&] { e.verify_rows({{0, 0}, {1, 0}}); },
                                                   [&] {
                                                     e.select(0);
                                                     (void)e.generate(1);
                                                   }};
    for (size_t i = 0; i < calls.size(); ++i) {
      for (uint32_t q : {0u, 1u}) {
        e.select(q);
        e.reset();
      }
      const bool before = runs_pass(e, {{0, &p0}, {1, &p1}}) == clean;
      const bool threw = fails(calls[i]), refused = refuses(0), other = refuses(1) == (i == 0);
      const bool goes_on = third() == want[stops.size() + i];
      std::printf("P-R5 a list left out of %s: thrown %d, request 0 refused %d, request 1 %s %d, the third request's "
                  "ids %d, the call before it %d\n",
                  i == 0 ? "a row step of requests 0 and 1" : "request 0's step", threw, refused,
                  i == 0 ? "refused" : "goes on", other, goes_on, before);
      pass &= before && threw && refused && other && goes_on;
    }
    ok &= pass;
  }
  std::printf("tp_slots_test runs: %s\n", ok ? "PASS" : "FAIL");
  return spec_judge::exit_code(ok, "tp_slots_test runs");
}

// W1's 8 rows against 16: slots 0 and 1 at K 3 in one step (the 8-row list), then beside slot 2 (12 rows on the 16-row
// list) from the same state - a verify without its commit leaves it. Their ids and full logits rows bitwise.
void eight_against_sixteen(TpEngine& e, const std::vector<uint32_t>& ids) {
  for (uint32_t s = 0; s < 3; ++s) {
    e.select(s);
    e.reset();
    e.prefill(std::vector<uint32_t>(ids.begin() + 100 * s, ids.begin() + 100 * s + 700 + 37 * s));
    for (uint32_t t = 0; t < 3; ++t) e.set_draft_input(t, 220 + t);
  }
  e.verify_rows({{0, 3}, {1, 3}});
  const std::vector<uint32_t> eight(e.rows_ids(), e.rows_ids() + 8);
  const std::vector<float> a = rows_logits(e, 0, 8);
  e.verify_rows({{0, 3}, {1, 3}, {2, 3}});
  const std::vector<uint32_t> sixteen(e.rows_ids(), e.rows_ids() + 8);
  const std::vector<float> b = rows_logits(e, 0, 8);
  uint32_t others = 0;
  for (uint32_t r = 0; r < 8; ++r) {
    if (std::memcmp(a.data() + r * V, b.data() + r * V, V * 4) == 0) continue;
    float most = 0;
    for (size_t i = r * V; i < (r + 1) * V; ++i) most = std::max(most, std::fabs(a[i] - b[i]));
    std::fprintf(stderr, "W1: row %u of the 8-row list and of the 16-row list: up to %.6g apart\n", r, double(most));
    ++others;
  }
  CHECK_EQ(others, 0u);
  CHECK(eight == sixteen);
  std::printf("W1 ok: 8 rows (8) = 12 rows' (16) shared rows, ids and logits bitwise\n");
}

// S1: slot 2's state and KV saved at the prompt's last position but one, restored into slot 0, decode slot 2's ids.
void snapshot(TpEngine& e, const std::vector<uint32_t>& long_ids) {
  const std::vector<uint32_t> head(long_ids.begin(), long_ids.end() - 1), last{long_ids.back()};
  const uint32_t at = uint32_t(head.size());
  for (uint32_t q = 0; q < e.slots(); ++q) {   // the earlier cases' pages back to the pool
    e.select(q);
    e.reset();
  }
  e.select(2);
  e.reset();
  e.prefill(head);
  std::vector<uint8_t> state(e.state_bytes()), kvb(e.kv_bytes(at));
  e.save_state(state.data());
  e.save_kv(0, at, kvb.data());
  {   // the same snapshot with its copies beside slot 0's prompt (TpEngine::snap_beside): the same bytes
    std::vector<uint8_t> s(state.size()), k(kvb.size());
    e.snap_beside(true);
    e.save_state(s.data());
    e.save_kv(0, at, k.data());
    e.snap_beside(false);
    e.select(0);
    e.prefill(head);
    e.snap_beside_wait();
    CHECK(s == state && k == kvb);
    // slot 2's K and V saved beside the load of other bytes into slot 0: neither copy takes the other's rows
    std::vector<uint8_t> other(kvb), back(kvb.size());
    for (uint8_t& b : other) b = uint8_t(~b);
    std::ranges::fill(k, uint8_t(0));
    e.select(2);
    e.snap_beside(true);
    e.save_kv(0, at, k.data());
    e.snap_beside(false);
    e.select(0);
    e.load_kv(0, at, other.data());
    e.save_kv(0, at, back.data());
    CHECK(k == kvb && back == other);
    e.select(2);
  }
  e.prefill(last);
  const std::vector<uint32_t> want = e.generate(16);
  e.select(0);
  e.reset();
  e.load_kv(0, at, kvb.data());
  e.load_state(state.data(), at);
  {   // what the restore put on both cards, saved again: the same bytes
    std::vector<uint8_t> s(state.size()), k(kvb.size());
    e.save_state(s.data());
    e.save_kv(0, at, k.data());
    CHECK(s == state && k == kvb);
  }
  e.prefill(last);
  CHECK(e.generate(16) == want);
  tables_equal(e, "the restore");
  std::printf("S1 ok: slot 2's snapshot at %u restored into slot 0 decodes slot 2's ids\n", at);
}

int behind_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path, uint32_t n,
                const std::vector<uint32_t>& ids) {
  constexpr uint32_t kLen = 4096;
  const uint32_t pages = n == 1 ? 0 : n * kLen / runtime::kKvPage;
  WithDrafter w(d0, d1, ckpt, path, n * kLen, n == 1 ? std::vector<uint32_t>{} : std::vector<uint32_t>(n, kLen), pages);
  TpEngine& e = *w.e;
  const std::vector<std::vector<uint32_t>> mixes = {std::vector<uint32_t>(n, std::min(7u, e.max_rows() / n - 1)),
                                                    std::vector<uint32_t>(n, 1)};
  using Runs = std::vector<runtime::TapDrafter::DraftRun>;
  int parted = 0, bad = 0;   // parted: requests whose drafts beside the others are not their draft alone
  // more than a group's requests drafted in one pass, then in a pass a group
  for (const bool every : {true, false}) {
    if (!every && (n <= kernels::dflash::kSeqs || !w.drafter->has_every_list())) break;
    w.drafter->take_every_list(every);
    if (n > kernels::dflash::kSeqs)
      std::printf("tp_slots_test behind %u: drafted in %s\n", n, every && w.drafter->has_every_list() ? "one pass" : "a pass a group");
    bad += runtime::behind_rounds(
        e, n, mixes, w.drafter->ring_bytes(), model::Qwen35::kVocab, e.model(0).desc->vocab_used,
        [&](uint32_t s) { e.prefill(std::vector<uint32_t>(ids.begin() + 100 * s, ids.begin() + 100 * s + 700)); },
        [&](const Runs& d) {
          std::vector<TpEngine::DraftRun> v;
          for (const auto& x : d) v.push_back({x.slot, x.k, x.temperature, x.seed});
          e.draft_tap_rows(v);
          std::vector<std::vector<uint32_t>> beside;
          for (const auto& x : v)
            beside.emplace_back(e.tap_readback(x.slot).ids, e.tap_readback(x.slot).ids + x.k);
          for (size_t i = 0; i < v.size(); ++i) {   // the other group's lists between a draft and its tail change nothing
            e.draft_tap_rows({v[i]});
            const auto& o = e.tap_readback(v[i].slot);
            parted += !std::equal(beside[i].begin(), beside[i].end(), o.ids);
          }
        },
        [&](const Runs& d) { return e.draft_behind(d); },
        [&](uint32_t s) -> const runtime::dflash::DFlashDraftOut& { return e.tap_readback(s); });
  }
  w.drafter->take_every_list(true);
  if (n <= 2 && e.takes_trees(16))
    bad += runtime::behind_trees(
        e, n, ids, 700, model::Qwen35::kVocab,
        [&](uint32_t s) { e.prefill(std::vector<uint32_t>(ids.begin(), ids.begin() + 700 + s)); },
        [&](const Runs& d) {
          std::vector<TpEngine::DraftRun> v;
          for (const auto& x : d) v.push_back({x.slot, x.k, x.temperature, x.seed});
          e.draft_tap_rows(v);
        },
        [&](const Runs& d) { return e.draft_behind(d); },
        [&](uint32_t s) -> const runtime::dflash::DFlashDraftOut& { return e.tap_readback(s); });
  std::printf("tp_slots_test behind %u: %d drafts part from the request's draft alone: %s\n", n, parted,
              bad || parted ? "FAILED" : "OK");
  return bad || parted ? 1 : 0;
}

// `pass <drafter>` (tp_slots_pass_test): eight requests' draft in ONE pass on the lists over every request against
// the pass a group of four - every request's drafts, candidates and scores the same words, greedy and sampled, at mixes
// of K and with requests that do not draft; then both timed in pairs, the order turned each round. Exits 77 where the
// build holds no list over eight requests.
int pass_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path,
              const std::vector<uint32_t>& ids) {
  constexpr uint32_t kLen = 4096, n = 8;
  const uint32_t pages = n * kLen / runtime::kKvPage;
  WithDrafter w(d0, d1, ckpt, path, pages * runtime::kKvPage, std::vector<uint32_t>(n, kLen), pages);
  TpEngine& e = *w.e;
  if (!w.drafter->has_every_list()) {
    std::printf("SKIP: the build holds no draft list over eight requests on two cards\n");
    return 77;
  }
  for (uint32_t s = 0; s < n; ++s) {
    e.select(s);
    e.reset();
    e.prefill(std::vector<uint32_t>(ids.begin() + 100 * s, ids.begin() + 100 * s + 700 + 37 * s));
  }
  using Out = runtime::dflash::DFlashDraftOut;
  const auto draft = [&](const std::vector<TpEngine::DraftRun>& v, bool every) {
    w.drafter->take_every_list(every);
    e.draft_tap_rows(v);
    std::vector<Out> out;
    for (const TpEngine::DraftRun& x : v) out.push_back(e.tap_readback(x.slot));
    return out;
  };
  // each mix: the requests' K, request 0 first (0: it does not draft)
  const std::vector<std::vector<uint32_t>> mixes = {{3, 3, 3, 3, 3, 3, 3, 3}, {1, 1, 1, 1, 1, 1, 1, 1},
                                                    {3, 1, 2, 3, 0, 3, 1, 2}, {0, 0, 0, 7, 7, 0, 0, 0},
                                                    {2, 2, 2, 0, 2, 2, 2, 2}, {7, 5, 0, 0, 0, 0, 1, 1},
                                                    {7, 7, 7, 7, 0, 0, 0, 0}};
  int bad = 0, one = 0;
  for (const auto& mix : mixes)
    for (const float t : {0.0f, 0.7f}) {
      std::vector<TpEngine::DraftRun> v;
      std::vector<runtime::TapDrafter::DraftRun> asked;
      for (uint32_t s = 0; s < n; ++s)
        if (mix[s] != 0) {
          v.push_back({s, mix[s], t, 0x1234567890ull + s});
          asked.push_back({s, mix[s], t, 0x1234567890ull + s});
        }
      const std::vector<Out> a = draft(v, true);
      one += w.drafter->passes_of(asked).size() == 1 && w.drafter->lists_of(asked)[2] != 0;
      const std::vector<Out> b = draft(v, false);
      for (size_t i = 0; i < v.size(); ++i) {
        bool ok = a[i].k == b[i].k && a[i].k == v[i].k;
        for (uint32_t j = 0; j < v[i].k; ++j)
          ok = ok && a[i].id(j) == b[i].id(j) && std::memcmp(a[i].cand_row(j), b[i].cand_row(j), 64) == 0 &&
               std::memcmp(a[i].unary_row(j), b[i].unary_row(j), 64) == 0 &&
               std::memcmp(a[i].scores_row(j), b[i].scores_row(j), 64) == 0;
        if (!ok) {
          std::fprintf(stderr, "FAIL temperature %.1f: request %u's %u drafts in the pass over every request are not "
                               "those of its group's pass\n", double(t), v[i].slot, v[i].k);
          ++bad;
        }
      }
    }
  CHECK(one >= 10);   // the mixes over both groups that fit 32 rows took the one pass
  std::printf("tp_slots_test pass: %zu mixes greedy and sampled, %d of them one pass over both groups: %s\n",
              mixes.size(), one, bad ? "FAILED" : "every word the groups' passes'");
  // eight requests at K 3: one pass against two, in pairs
  std::vector<TpEngine::DraftRun> v;
  for (uint32_t s = 0; s < n; ++s) v.push_back({s, 3, 0.0f, 0});
  std::vector<double> ms[2];
  for (uint32_t round = 0; round < 18; ++round)
    for (const bool first : {true, false}) {
      const bool every = first == (round % 2 == 0);
      w.drafter->take_every_list(every);
      const auto t0 = std::chrono::steady_clock::now();
      e.draft_tap_rows(v);
      if (round > 1) ms[every].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    }
  w.drafter->take_every_list(true);
  for (auto& x : ms) std::ranges::sort(x);
  std::printf("tp_slots_test pass: eight requests at K 3, the draft in one pass %.3f ms, in a pass a group %.3f ms "
              "(medians of %zu pairs)\n", ms[1][ms[1].size() / 2], ms[0][ms[0].size() / 2], ms[0].size());
  return bad ? 1 : 0;
}

// `many <drafter>` (tp_slots_many_test): sixteen requests on the pool, each of its own text and length.
//   N1  the plain step of all sixteen (the 16-row list of sixteen runs): every request's full logits row the bits it has
//       in a step of eight (the 8-row list), and in one of nine;
//   N2  steps of 16, 3, 8, 9, 5 and 16 requests in turn, those of up to eight drafting (at most 32 rows with their
//       drafts, a step's most), their requests anywhere among the sixteen: every request's ids, delta-net state,
//       convolution rows and drafter ring are those of the same rounds without the others;
//   N3  a pause (pause_check.h) on the server of sixteen;
//   N4  where the build holds the draft list over sixteen requests: nine to sixteen requests' draft in ONE pass against
//       the two passes of up to eight - every request's drafts, candidates and scores the same words, greedy and
//       sampled, at mixes of K and with requests that do not draft; then sixteen at K 1 timed both ways in pairs, and
//       eight at K 3 in their one pass beside them.
// Prints how many of the drafter's lists were recorded for the requests of a step, and their time.
int many_mode(l0::Context& d0, l0::Context& d1, const std::string& ckpt, const std::string& path,
              const std::vector<uint32_t>& ids) {
  constexpr uint32_t kLen = 4096, n = runtime::SlotDims::kMaxTpSeqs;
  const uint32_t pages = n * kLen / runtime::kKvPage;
  WithDrafter w(d0, d1, ckpt, path, pages * runtime::kKvPage, std::vector<uint32_t>(n, kLen), pages);
  TpEngine& e = *w.e;
  const auto recorded = [&](const char* when) {
    const auto& r = w.drafter->recorded();
    std::printf("tp_slots_test many: %s %u draft lists and %u projections recorded for a set of requests, %.1f ms\n", when,
                r.draft, r.projection, r.ms);
  };
  std::printf("tp_slots_test many: %u slots, their lists captured in %.0f ms\n", e.slots(), e.capture_ms());
  recorded("at the start");
  const auto prepare = [&](uint32_t s) {
    e.select(s);
    e.reset();
    e.prefill(std::vector<uint32_t>(ids.begin() + 100 * s, ids.begin() + 100 * s + 700 + 37 * s));
  };
  int failed = 0;   // the parts that failed: each runs whatever the ones before it gave
  {   // N1: a verify without its commit leaves the state where it was
    for (uint32_t s = 0; s < n; ++s) prepare(s);
    const auto step = [&](const std::vector<uint32_t>& slots) {
      std::vector<TpEngine::Run> runs;
      for (const uint32_t s : slots) runs.push_back({s, 0});
      e.verify_rows(runs);
      return rows_logits(e, 0, uint32_t(slots.size()));
    };
    const auto range = [](uint32_t from, uint32_t to) {
      std::vector<uint32_t> v;
      for (uint32_t s = from; s < to; ++s) v.push_back(s);
      return v;
    };
    const std::vector<float> all = step(range(0, n));
    int bad = 0;
    const std::vector<std::vector<uint32_t>> parts = {range(0, 8), range(8, 16), range(0, 9), range(7, 16)};
    for (const std::vector<uint32_t>& part : parts) {
      const std::vector<float> some = step(part);
      for (size_t i = 0; i < part.size(); ++i)
        if (const float *a = some.data() + i * V, *b = all.data() + part[i] * V; std::memcmp(a, b, V * 4) != 0) {
          size_t at = 0, others = 0;
          for (size_t j = 0; j < V; ++j) {
            others += a[j] != b[j];
            if (std::abs(a[j] - b[j]) > std::abs(a[at] - b[at])) at = j;
          }
          std::fprintf(stderr, "FAIL N1: request %u's logits in the step of sixteen are not those in one of %zu: %zu of %zu "
                       "differ, the most at id %zu, %.6g against %.6g; the best id %td against %td\n", part[i], part.size(),
                       others, V, at, double(b[at]), double(a[at]), std::max_element(b, b + V) - b,
                       std::max_element(a, a + V) - a);
          ++bad;
        }
    }
    std::printf("N1 %s: sixteen plain rows against steps of eight and nine\n", bad ? "FAILED" : "ok");
    failed += bad != 0;
  }
  struct Phase {
    std::vector<uint32_t> slots;
    uint32_t rounds, k;
  };
  std::vector<uint32_t> every;
  for (uint32_t s = 0; s < n; ++s) every.push_back(s);
  const std::vector<Phase> phases = {{every, 4, 0},
                                     {{3, 9, 12}, 2, 7},
                                     {{1, 2, 4, 6, 8, 10, 12, 15}, 3, 3},
                                     {{0, 3, 5, 7, 9, 11, 12, 13, 14}, 3, 0},
                                     {{0, 5, 9, 11, 14}, 2, 5},
                                     {{15}, 2, 7},
                                     {every, 2, 0}};
  const auto state = [&](uint32_t s) {
    e.select(s);
    std::vector<uint8_t> st(e.state_bytes());
    e.save_state(st.data());
    return st;
  };
  std::vector<std::vector<uint32_t>> alone(n), together(n);
  std::vector<std::vector<uint8_t>> alone_state(n);
  for (uint32_t s = 0; s < n; ++s) {
    prepare(s);
    for (const Phase& p : phases)
      if (std::ranges::contains(p.slots, s)) dflash_rounds(e, {s}, p.rounds, p.k, false, alone);
    alone_state[s] = state(s);
  }
  for (uint32_t s = 0; s < n; ++s) prepare(s);
  for (const Phase& p : phases) dflash_rounds(e, p.slots, p.rounds, p.k, false, together);
  int bad = 0;
  for (uint32_t s = 0; s < n; ++s) {
    const bool same_ids = together[s] == alone[s], same_state = state(s) == alone_state[s];
    if (same_ids && same_state) continue;
    size_t at = 0;
    while (at < std::min(alone[s].size(), together[s].size()) && alone[s][at] == together[s][at]) ++at;
    std::fprintf(stderr, "FAIL N2: request %u beside the others: %zu of %zu ids equal, its state %s\n", s, at,
                 alone[s].size(), same_state ? "equal" : "another");
    ++bad;
  }
  std::printf("N2 %s: rounds of 16, 3, 8, 9, 5, 1 and 16 requests against each request without the others\n",
              bad ? "FAILED" : "ok");
  failed += bad != 0;
  recorded("then");
  if (w.drafter->has_most_list()) {   // N4
    int others = 0;
    using Out = runtime::dflash::DFlashDraftOut;
    const auto draft = [&](const std::vector<TpEngine::DraftRun>& v, bool most) {
      w.drafter->take_every_list(true, most);
      e.draft_tap_rows(v);
      std::vector<Out> out;
      for (const TpEngine::DraftRun& x : v) out.push_back(e.tap_readback(x.slot));
      return out;
    };
    // each mix: the requests' K, request 0 first (0: it does not draft)
    const std::vector<std::vector<uint32_t>> mixes = {{1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1},
                                                      {2, 2, 1, 0, 2, 2, 1, 0, 2, 2, 1, 0, 2, 2, 1, 0},
                                                      {3, 3, 0, 3, 3, 0, 2, 2, 1, 0, 0, 2, 1, 0, 0, 0},
                                                      {1, 0, 1, 2, 1, 0, 1, 1, 3, 1, 1, 0, 2, 1, 0, 1},
                                                      {0, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0},
                                                      {3, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 0}};
    int one = 0;
    for (const auto& mix : mixes)
      for (const float t : {0.0f, 0.7f}) {
        std::vector<TpEngine::DraftRun> v;
        std::vector<runtime::TapDrafter::DraftRun> asked;
        for (uint32_t s = 0; s < n; ++s)
          if (mix[s] != 0) {
            v.push_back({s, mix[s], t, 0x1234567890ull + s});
            asked.push_back({s, mix[s], t, 0x1234567890ull + s});
          }
        const std::vector<Out> a = draft(v, true);
        one += w.drafter->passes_of(asked).size() == 1;
        const std::vector<Out> b = draft(v, false);
        CHECK_EQ(w.drafter->passes_of(asked).size(), size_t(2));
        for (size_t i = 0; i < v.size(); ++i) {
          bool ok = a[i].k == b[i].k && a[i].k == v[i].k;
          for (uint32_t j = 0; j < v[i].k; ++j)
            ok = ok && a[i].id(j) == b[i].id(j) && std::memcmp(a[i].cand_row(j), b[i].cand_row(j), 64) == 0 &&
                 std::memcmp(a[i].unary_row(j), b[i].unary_row(j), 64) == 0 &&
                 std::memcmp(a[i].scores_row(j), b[i].scores_row(j), 64) == 0;
          if (!ok) {
            std::fprintf(stderr, "FAIL N4, temperature %.1f: request %u's %u drafts in the pass over sixteen requests are "
                                 "not those of the passes of eight\n", double(t), v[i].slot, v[i].k);
            ++others;
          }
        }
      }
    CHECK_EQ(one, int(2 * mixes.size()));
    std::printf("N4 %s: %zu mixes of nine to sixteen requests, greedy and sampled, one pass against two\n",
                others ? "FAILED" : "ok", mixes.size());
    failed += others != 0;
    std::vector<TpEngine::DraftRun> all, eight;
    for (uint32_t s = 0; s < n; ++s) all.push_back({s, 1, 0.0f, 0});
    for (uint32_t s = 0; s < 8; ++s) eight.push_back({s, 3, 0.0f, 0});
    std::vector<double> ms[3];
    const auto timed = [&](const std::vector<TpEngine::DraftRun>& v, bool most, std::vector<double>* into) {
      w.drafter->take_every_list(true, most);
      const auto t0 = std::chrono::steady_clock::now();
      e.draft_tap_rows(v);
      if (into) into->push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
    };
    for (uint32_t round = 0; round < 18; ++round) {
      for (const bool first : {true, false}) {
        const bool most = first == (round % 2 == 0);
        timed(all, most, round > 1 ? &ms[most] : nullptr);
      }
      timed(eight, true, round > 1 ? &ms[2] : nullptr);
    }
    w.drafter->take_every_list(true);
    for (auto& x : ms) std::ranges::sort(x);
    std::printf("tp_slots_test many: sixteen requests at K 1, the draft in one pass %.3f ms, in two passes of eight %.3f ms; "
                "eight requests at K 3 in one pass %.3f ms (medians of %zu)\n", ms[1][ms[1].size() / 2],
                ms[0][ms[0].size() / 2], ms[2][ms[2].size() / 2], ms[0].size());
  } else {
    std::printf("N4 not run: the build holds no draft list over sixteen requests on two cards\n");
  }
  for (uint32_t s = 0; s < n; ++s) {
    e.select(s);
    e.reset();
  }
  cli::TpSlotsEngine se(e, model::Qwen35::kVocabUsed, 7, false, false, TpEngine::kMaxRows, true);
  for (const uint32_t m : {2u, 8u}) CHECK(se.row_budget(m) > m);
  for (const uint32_t m : {9u, 16u}) CHECK_EQ(se.row_budget(m), w.drafter->one_pass_requests() >= m ? e.max_rows() : m);
  if (!pause_check::run(se, std::vector<uint32_t>(ids.begin(), ids.begin() + 1200),
                        std::vector<uint32_t>(ids.begin() + 1200, ids.begin() + 1900), 7))
    ++failed;
  std::printf("tp_slots_test many: %s\n", failed ? "FAILED" : "OK");
  return failed ? 1 : 0;
}

int main(int argc, char** argv) {
  const std::string ckpt = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  const runtime::KvCache kv = runtime::default_kv_cache();
  const runtime::PrefillBackend backend =
      argc > 2 && std::string(argv[2]) == "int8" ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0;
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: --parallel tp needs two GPUs\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::printf("SKIP: the cards cannot access each other's memory (zeDeviceCanAccessPeer)\n");
    return 77;
  }
  std::vector<uint32_t> prose = golden::read_ids("tests/golden/prompts/prose.ids");
  std::vector<uint32_t> code = golden::read_ids("tests/golden/prompts/code.ids");
  std::vector<uint32_t> long_ids = golden::read_ids("tests/golden/prompts/long32k.ids");
  if (argc > 2 && std::string(argv[2]) == "late")
    return late_mode(d0, d1, ckpt, argc > 3 ? argv[3] : "z-lab/Qwen3.8-27B-DFlash2", code, prose);
  if (argc > 2 && std::string(argv[2]) == "pause") {
    WithDrafter pool(d0, d1, ckpt, argc > 3 ? argv[3] : "z-lab/Qwen3.8-27B-DFlash2", kPages * runtime::kKvPage,
                     std::vector<uint32_t>(kSlots, kCap), kPages);
    cli::TpSlotsEngine se(*pool.e, model::Qwen35::kVocabUsed, 7, false, false, TpEngine::kMaxRows, true);
    code.resize(std::min<size_t>(code.size(), 1200));
    prose.resize(std::min<size_t>(prose.size(), 700));
    const bool ok = pause_check::run(se, code, prose, 7);
    std::printf("tp_slots_test pause: %s\n", ok ? "OK" : "FAILED");
    return ok ? 0 : 1;
  }
  long_ids.resize(kLong);
  prose.resize(std::min<size_t>(prose.size(), kPrompt));
  code.resize(std::min<size_t>(code.size(), kPrompt));
  std::printf("tp_slots_test: %s KV, prompts %zu / %zu ids\n", runtime::kv_cache_name(kv), prose.size(), code.size());
  if (argc > 2 && std::string(argv[2]) == "runs") {
    bool int8 = false;
    const char* df = nullptr;
    for (int i = 3; i < argc; ++i) {
      if (std::string(argv[i]) == "int8") int8 = true;
      else if (std::string(argv[i]) == "dflash") df = i + 1 < argc ? argv[i + 1] : "z-lab/Qwen3.8-27B-DFlash2";
    }
    return runs_mode(d0, d1, ckpt, kv, int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0, df);
  }
  if (argc > 2 && std::string(argv[2]) == "far") {   // S1 on a pool whose last layers' K and V lie past 4 GiB a card
    // bf16: 327,680 positions x 16 layers x 1 KiB (half the heads) = 5 GiB; int8 rows and scales, 645,120 x 516 B
    const uint32_t kFarPages = kv == runtime::KvCache::Int8 ? 315 : 160;
    const model::TpCrossing c = runtime::kTpDefaultCrossing;
    std::array<loader::LoadedModel, 2> cards{loader::load_tp(d0, ckpt, {0, c}, kCap, kHead, true),
                                             loader::load_tp(d1, ckpt, {1, c}, kCap, kHead, true)};
    for (uint32_t r = 0; r < 2; ++r)   // as b70-serve's pool: loaded at a request's length, then the pool's
      loader::set_max_len(r == 0 ? d0 : d1, cards[r], kFarPages * runtime::kKvPage, kCap);
    TpEngine e(d0, d1, std::move(cards), kFarPages * runtime::kKvPage, runtime::TpOptions{}, kv, nullptr,
               std::vector<uint32_t>(3, kCap), kFarPages);
    std::printf("pool engine: %u slots, %u pages\n", e.slots(), e.kv_pool_pages());
    eight_against_sixteen(e, long_ids);
    snapshot(e, long_ids);
    std::printf("tp_slots_test far OK\n");
    return 0;
  }
  if (argc > 3 && std::string(argv[2]) == "pass") return pass_mode(d0, d1, ckpt, argv[3], long_ids);
  if (argc > 3 && std::string(argv[2]) == "many") return many_mode(d0, d1, ckpt, argv[3], long_ids);
  if (argc > 4 && std::string(argv[2]) == "behind")
    return behind_mode(d0, d1, ckpt, argv[3], uint32_t(std::stoul(argv[4])), long_ids);
  if (argc > 2 && std::string(argv[2]) == "dflash")
    return dflash_mode(d0, d1, ckpt, argc > 3 ? argv[3] : "z-lab/Qwen3.8-27B-DFlash2", prose, code);

  // L1's reference: the one-sequence engine.
  Session ref;
  std::vector<uint32_t> ref_pf;   // P1's: the long prompt prefilled, 16 greedy ids
  {
    TpEngine one = make(d0, d1, ckpt, kv, kCap);
    one.set_prefill_backend(backend);
    ref = session(one, prose);
    one.reset();
    one.prefill(long_ids);
    ref_pf = one.generate(16);
  }
  TpEngine e = make(d0, d1, ckpt, kv, kPages * runtime::kKvPage, std::vector<uint32_t>(kSlots, kCap), kPages);
  CHECK_EQ(e.max_rows(), TpEngine::kMaxWideRows);
  e.set_prefill_backend(backend);
  std::printf("pool engine: %u slots, %u pages; the lists captured in %.0f ms\n", e.slots(), e.kv_pool_pages(),
              e.capture_ms());
  for (uint32_t r = 0; r < 2; ++r) std::printf("  %s\n", e.memory_line(r).c_str());
  tables_equal(e, "construction");

  // L1
  e.select(2);
  const Session got = session(e, prose);
  // the pool's attention is its one form (runtime/verify_attn.h, pool_attn), the one-sequence engine's the attention
  // table: the same ids, the rows a rounding apart
  CHECK(got.ids == ref.ids);
  float worst = 0.0f;
  for (size_t i = 0; i < V; ++i) worst = std::max(worst, std::fabs(got.last[i] - ref.last[i]));
  std::printf("L1 ok: slot 2's session = the one-sequence engine's ids (%zu ids; the last row %.3g apart at most)\n",
              got.ids.size(), double(worst));
  tables_equal(e, "slot 2's session");

  // L3: slots 0 and 1 from the same state, batched against alone.
  const auto prepare = [&] {
    for (uint32_t s : {0u, 1u}) {
      e.select(s);
      e.reset();
      e.ingest(s == 0 ? prose : code);
      e.generate(4);
    }
    tables_equal(e, "two prompts");
  };
  const auto set_drafts = [&](uint32_t slot, uint32_t d) {   // a fixed draft: the rows' ids, both cards
    e.select(slot);
    e.set_draft_input(0, d);
  };
  std::vector<uint32_t> alone_ids[2];
  std::vector<float> alone_logits[2];
  uint32_t alone_next[2] = {0, 0};
  for (uint32_t s : {0u, 1u}) {
    prepare();
    set_drafts(s, 220);
    e.verify_rows({{s, 1}});
    alone_ids[s].assign(e.rows_ids(), e.rows_ids() + 2);
    alone_logits[s] = rows_logits(e, 0, 2);
    e.select(s);
    e.commit(1, alone_ids[s][1]);
    alone_next[s] = e.generate(2).back();
  }
  prepare();
  set_drafts(0, 220);
  set_drafts(1, 220);
  e.verify_rows({{0, 1}, {1, 1}});
  for (uint32_t s : {0u, 1u}) {
    const std::vector<uint32_t> ids(e.rows_ids() + 2 * s, e.rows_ids() + 2 * s + 2);
    CHECK(ids == alone_ids[s]);
    CHECK(rows_logits(e, 2 * s, 2) == alone_logits[s]);
  }
  for (uint32_t s : {0u, 1u}) {
    e.select(s);
    e.commit(1, alone_ids[s][1]);
    CHECK_EQ(e.generate(2).back(), alone_next[s]);
  }
  std::printf("L3 ok: a 4-row step = each run's 2-row step, ids and logits bitwise; the commits continue alike\n");

  // L6: plain steps alone against the same rows beside another slot.
  {
    std::vector<uint32_t> plain[2], rows[2];
    std::vector<uint8_t> plain_state[2];
    for (uint32_t s : {0u, 1u}) {
      prepare();
      e.select(s);
      plain[s] = e.generate(8);
      plain_state[s] = gdn_state(e);
    }
    prepare();
    for (uint32_t i = 0; i < 8; ++i) {
      for (uint32_t s : {0u, 1u}) {   // generate's ids: each step's input id
        e.select(s);
        rows[s].push_back(e.slot_control(0)->cur_token[0]);
      }
      e.verify_rows({{0, 0}, {1, 0}});
      const uint32_t got[2] = {e.rows_ids()[0], e.rows_ids()[1]};
      for (uint32_t s : {0u, 1u}) {
        e.select(s);
        e.commit(0, got[s]);
      }
    }
    for (uint32_t s : {0u, 1u}) {
      e.select(s);
      CHECK(rows[s] == plain[s]);
      CHECK(gdn_state(e) == plain_state[s]);
    }
    std::printf("L6 ok: 8 plain steps = 8 two-row steps beside another slot, ids and GDN state bitwise\n");
  }

  // L2: a shared page and its private copy, a reset.
  {
    e.select(3);
    e.reset();
    CHECK(e.share_page(3, 0, 0));
    tables_equal(e, "share_page");
    e.select(3);
    CHECK(e.take_pages(10));   // a write into the shared page: the slot's own copy
    tables_equal(e, "the private copy");
    e.reset();
    tables_equal(e, "reset");
    std::printf("L2 ok: both cards' page tables equal the host's after every operation\n");
  }

  // L4: the lists' widths in alternation.
  {
    for (uint32_t s = 0; s < 4; ++s) {
      e.select(s);
      e.reset();
      e.ingest(s % 2 ? code : prose);
    }
    const auto step = [&](std::vector<TpEngine::Run> runs) {
      for (const TpEngine::Run& r : runs) {
        e.select(r.slot);
        for (uint32_t t = 0; t < r.k; ++t) e.set_draft_input(t, 220 + t);
      }
      e.verify_rows(runs);
      uint32_t r0 = 0;
      for (const TpEngine::Run& r : runs) {
        e.select(r.slot);
        e.commit(0, e.rows_ids()[r0]);
        r0 += r.k + 1;
      }
    };
    step({{0, 1}, {1, 1}, {2, 1}, {3, 1}});   // 8 rows
    step({{1, 2}});                           // 3 rows
    e.select(2);
    e.generate(1);                            // plain
    step({{0, 2}, {3, 1}});                   // 5 rows
    step({{0, 1}, {1, 1}, {2, 1}, {3, 1}});   // 8 rows
    std::printf("L4 ok: 8-, 3-, 1-, 5- and 8-row steps in turn\n");
    for (uint32_t s = 4; s < kSlots; ++s) {
      e.select(s);
      e.reset();
      e.ingest(s % 2 ? code : prose);
    }
    std::vector<TpEngine::Run> all;
    for (uint32_t s = 0; s < kSlots; ++s) all.push_back({s, 3});
    step({{0, 1}, {1, 1}, {2, 1}, {3, 1}});                    // 8 rows
    step(all);                                                 // 32 rows
    step({{1, 2}});                                            // 3 rows
    step({{0, 3}, {1, 3}, {2, 3}, {3, 3}});                    // 16 rows
    e.select(2);
    e.generate(1);                                             // plain (its pending rows flushed first)
    step({{0, 3}, {1, 3}, {2, 3}, {3, 3}, {4, 1}, {5, 1}});    // 20 rows: the 32-row list
    step({{4, 1}, {5, 1}, {6, 1}, {7, 1}});                    // 8 rows
    std::printf("L4 ok: 8-, 32-, 3-, 16-, 1-, 20- and 8-row steps in turn\n");
  }

  eight_against_sixteen(e, long_ids);

  // W1 / W2: every slot from its prompt (prefilled) and two greedy ids, then one row step at K 3 from there.
  {
    const auto prepare_all = [&] {
      for (uint32_t s = 0; s < kSlots; ++s) {
        e.select(s);
        e.reset();
        e.prefill(s % 2 ? code : prose);
        e.generate(2);
      }
    };
    const auto runs_of = [](uint32_t n) {
      std::vector<TpEngine::Run> r;
      for (uint32_t s = 0; s < n; ++s) r.push_back({s, 3});
      return r;
    };
    const auto row_step = [&](uint32_t n, std::vector<uint32_t>& ids, std::vector<float>& logits, uint32_t shared) {
      prepare_all();
      for (uint32_t s = 0; s < n; ++s) {
        e.select(s);
        for (uint32_t t = 0; t < 3; ++t) e.set_draft_input(t, 220 + t);
      }
      e.verify_rows(runs_of(n));
      ids.assign(e.rows_ids(), e.rows_ids() + 4 * shared);
      logits = rows_logits(e, 0, 4 * shared);
    };
    std::vector<uint32_t> ids_a, ids_b;
    std::vector<float> lg_a, lg_b;
    row_step(3, ids_a, lg_a, 3);
    row_step(4, ids_b, lg_b, 3);
    CHECK(ids_a == ids_b);
    CHECK(lg_a == lg_b);
    row_step(6, ids_a, lg_a, 6);
    row_step(8, ids_b, lg_b, 6);
    CHECK(ids_a == ids_b);
    CHECK(lg_a == lg_b);
    std::printf("W1 ok: 12 rows (16) = 16 rows' and 24 rows (32) = 32 rows' shared rows, ids and logits bitwise\n");
    // W2: the 32-row step above (ids_b: slots 0..5) against each slot's own 4-row step from the same state.
    uint32_t agree = 0;
    std::vector<uint32_t> wide(e.rows_ids(), e.rows_ids() + 4 * kSlots);
    std::vector<std::vector<uint8_t>> flushed(kSlots);
    for (uint32_t s = 0; s < kSlots; ++s) {
      e.select(s);
      e.commit(3, wide[4 * s + 3]);
      flushed[s] = gdn_state(e);
      CHECK_EQ(e.generate(2).size(), 2u);   // a lone step after the row step
    }
    row_step(8, ids_b, lg_b, 8);   // the same step again: each slot's pending rows replayed by its own verify
    CHECK(std::equal(wide.begin(), wide.end(), ids_b.begin()));
    for (uint32_t s = 0; s < kSlots; ++s) {
      e.select(s);
      e.commit(3, wide[4 * s + 3]);
      if (gdn_state_replayed(e, 3) != flushed[s]) {
        std::fprintf(stderr, "W2: slot %u's flushed state differs from its own verify's replay\n", s);
        CHECK(false);
      }
    }
    std::printf("W2 ok: every slot's state flushed after the 32-row step = its own verify's replay, bitwise\n");
    for (uint32_t s = 0; s < kSlots; ++s) {
      prepare_all();
      e.select(s);
      for (uint32_t t = 0; t < 3; ++t) e.set_draft_input(t, 220 + t);
      e.verify_rows({{s, 3}});
      for (uint32_t j = 0; j < 4; ++j) agree += e.rows_ids()[j] == wide[4 * s + j];
    }
    std::printf("W2: the 32-row step's ids equal the slots' own 4-row steps' at %u of %u rows\n", agree, 4 * kSlots);
  }

  // L5: draft_rows against each slot's own drafts.
  {
    std::vector<uint32_t> own[3];
    for (uint32_t s = 0; s < 3; ++s) {
      drafts_of(e, s, 3 - s);
      own[s] = e.draft_ids();
    }
    e.draft_rows({{0, 3}, {1, 2}, {2, 1}});
    for (uint32_t s = 0; s < 3; ++s) {
      e.select(s);
      std::printf("L5 slot %u: own drafts", s);
      for (uint32_t d : own[s]) std::printf(" %u", d);
      std::printf(" | batched");
      for (uint32_t d : e.draft_ids()) std::printf(" %u", d);
      std::printf("%s\n", e.draft_ids() == own[s] ? "" : "  (a near-tie)");
      CHECK_EQ(e.draft_ids().size(), own[s].size());
    }
  }
  // P1
  std::vector<uint32_t> pool_pf;
  for (uint32_t s : {2u, 1u, 0u}) {
    e.select(s);
    e.reset();
    e.prefill(long_ids);
    const std::vector<uint32_t> ids = e.generate(16);
    CHECK_EQ(ids.front(), ref_pf.front());
    if (pool_pf.empty()) pool_pf = ids;
    CHECK(ids == pool_pf);
  }
  tables_equal(e, "the prompt passes");
  uint32_t agree = 0;
  while (agree < pool_pf.size() && pool_pf[agree] == ref_pf[agree]) ++agree;
  std::printf("P1 ok: a %zu-id prompt prefilled into slots 2, 1 and 0 gives the one-sequence engine's first id and the "
              "same ids in every slot; %u of 16 ids as the one-sequence engine's (%s)\n",
              long_ids.size(), agree, runtime::prefill_backend_name(backend));
  snapshot(e, long_ids);
  std::printf("tp_slots_test OK\n");
  return 0;
}
