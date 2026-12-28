// DFlash under tensor parallel over two B70s - runtime::TpEngine with the drafter split over both cards
// (runtime::dflash::TpDFlashDrafter), the gate checkpoint with its int8 head and bf16 KV.
//
//   plain   --parallel tp without a proposer: per case, prefill and 64 greedy ids one replay at a time, each deciding
//           row kept - the reference the bars judge against.
//   dflash  --parallel tp with the split drafter (argv[2]: int4 g64 when it is an AutoRound export, else int8 at load;
//           the 2-bit candidate head):
//             G1  greedy speculative decoding at K = 7, 3, 1 (draft_tap -> verify(K) -> the longest agreeing prefix ->
//                 commit, its projection deferred to the next draft) against `plain`, graded by the spec judge
//                 (tests/server/spec_judge.h streams: the tie rule, the f32 judges of the first divergence's context,
//                 the bf16-unstable rule, the reviewed rows); a context without its f32 reference ends SKIP (77)
//                 "awaiting" (B70_DUMP_FORCED dumps it, f32_refs.sh forced-qwen with QWEN_KEYS_RE='^tp_dflash_').
//                 Tokens a round printed per case and K;
//             T1  after each run both Controls agree, and both drafter halves hold the same residual and final-norm
//                 rows bitwise (every all-reduce leaves the same sum on both cards);
//             S1  a snapshot after the prefill (save_state with the ring in one card's layout, save_kv) restored after
//                 reset() gives the same ids and the same drafts every round, bitwise;
//             T4  a draft list with card 1's dropped throws within its bounds; reset() recovers (the prose case's ids
//                 again).
//
// argv: [1] the checkpoint, [2] the drafter, [3] the mode: "gate" (the above) or "cost <depth> [by-rows]" - the cost
// table at a depth (by-rows: without TpOptions::deterministic, each list in its fastest form, to price the one form
// b70-serve runs): verify(k) + commit at M = k + 1 for k = 0..7 (0..15 for a block of 16, DSpine: k 8..15 on the
// 16-row tap list) in units of the K = 0 iteration, the round's parts (draft_tap, verify, commit) at K = 7 (and at
// K = 15 for a block of 16), and the crossings' share of a verify at M = 1 and 8 (per-launch events:
// tp_send + tp_res_fold over the list's sum, each card) - interleaved rounds after a warm-up, medians. Exits 77 (SKIP)
// with fewer than two GPUs or without peer access both ways.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "forced_judge.h"
#include "golden_common.h"
#include "greedy_tie.h"
#include "spec_judge.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/control.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "runtime/tp_engine.h"

namespace {
constexpr uint32_t kGen = 64;
constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;
constexpr uint32_t kV = model::Qwen35::kVocab, kUsed = model::Qwen35::kVocabUsed;
std::string g_ckpt, g_drafter;

struct Case {
  std::string name;
  std::vector<uint32_t> ids;
};

struct Run {
  std::vector<uint32_t> ids;
  std::vector<std::vector<float>> rows;     // rows[i] decided ids[i] (rows[0]: the prefill's, not recorded)
  std::vector<std::vector<uint32_t>> drafts;   // each round's drafts
  uint64_t rounds = 0, accepted = 0;
};

// The two cards' slices, at max_len.
std::array<loader::LoadedModel, 2> load_cards(l0::Context& d0, l0::Context& d1, uint32_t max_len) {
  const model::TpCrossing c = runtime::kTpDefaultCrossing;
  return {loader::load_tp(d0, g_ckpt, {0, c}, max_len, kHead, false),
          loader::load_tp(d1, g_ckpt, {1, c}, max_len, kHead, false)};
}

// The engine with the split drafter (the drafter first: the engine borrows it).
struct Tp {
  std::unique_ptr<runtime::dflash::TpDFlashDrafter> drafter;
  std::unique_ptr<runtime::TpEngine> e;
  // `max_k`: the drafts a round verifies at most (the drafter's block less one for the cost table)
  Tp(l0::Context& d0, l0::Context& d1, uint32_t max_len, uint32_t max_k = 7, runtime::TpOptions opt = {}) {
    std::array<loader::LoadedModel, 2> cards = load_cards(d0, d1, max_len);
    // The drafter's own form: an AutoRound int4 export's packed linears (int4 g64 layout 1), else int8 at load.
    const loader::DraftFormat f =
        loader::DFlashCheckpoint(g_drafter).packed() ? loader::DraftFormat::Int4G64 : loader::DraftFormat::Int8;
    std::array<loader::DFlashWeights, 2> halves{loader::load_drafter(d0, g_drafter, cards[0], f, 0, true, 2, 80, 0),
                                                loader::load_drafter(d1, g_drafter, cards[1], f, 0, true, 2, 80, 1)};
    drafter = std::make_unique<runtime::dflash::TpDFlashDrafter>(std::array<l0::Context*, 2>{&d0, &d1},
                                                                  std::move(halves), max_len, max_k);
    e = std::make_unique<runtime::TpEngine>(d0, d1, std::move(cards), max_len, opt, runtime::KvCache::Bf16,
                                            drafter.get());
    drafter->attach(*e);
  }
};

// Plain TP greedy ids one replay at a time, each deciding row kept.
Run plain(l0::Context& d0, l0::Context& d1, const std::vector<uint32_t>& prompt, uint32_t max_len) {
  runtime::TpEngine e(d0, d1, load_cards(d0, d1, max_len), max_len, {}, runtime::KvCache::Bf16);
  float* pinned = e.host_rows(kV);
  Run r;
  e.prefill(prompt);
  for (uint32_t i = 0; i < kGen; ++i) {
    if (i == 0) {
      r.rows.emplace_back();
    } else {
      e.read_logits_into(pinned, 1);
      r.rows.emplace_back(pinned, pinned + kV);
    }
    r.ids.push_back(e.generate(1).at(0));
  }
  return r;
}

// Greedy speculative decoding at a fixed K: draft_tap -> verify -> the agreeing prefix -> commit (deferred).
Run speculative(runtime::TpEngine& e, uint32_t K) {
  Run r;
  while (r.ids.size() < kGen) {
    const uint32_t k = std::min(K, e.max_verify_k());
    const uint32_t x = e.pending();
    uint32_t j = 0;
    if (k == 0) {
      e.verify(0);
      e.commit(0, e.verify_ids()[0], true);
    } else {
      const runtime::dflash::DFlashDraftOut& o = e.draft_tap(k, 0.0f, 0);
      e.verify(k);
      std::vector<uint32_t> d(o.ids, o.ids + k);
      while (j < k && d[j] == e.verify_ids()[j]) ++j;
      e.commit(j, e.verify_ids()[j], true);
      r.drafts.push_back(d);
      ++r.rounds;
      r.accepted += j;
      r.ids.push_back(x);
      for (uint32_t i = 0; i < j && r.ids.size() < kGen; ++i) r.ids.push_back(d[i]);
      continue;
    }
    r.ids.push_back(x);
  }
  r.ids.resize(kGen);
  e.flush_projection();
  return r;
}

// T1: one Control, and both drafter halves' residual and final-norm rows bitwise.
void t1(runtime::TpEngine& e, runtime::dflash::TpDFlashDrafter& d) {
  const runtime::Control& a = e.control(0);
  const runtime::Control& b = e.control(1);
  CHECK_EQ(a.pos, b.pos);
  CHECK_EQ(a.cur_token[0], b.cur_token[0]);
  CHECK_EQ(a.gdn_live, b.gdn_live);
  for (const char* which : {"resid", "x"}) {
    std::vector<uint8_t> h[2];
    for (uint32_t r = 0; r < 2; ++r) {
      const l0::Mem& m = std::string(which) == "resid" ? d.buffers(r).resid : d.buffers(r).x;
      h[r].resize(m.size());
      l0::CmdList imm = l0::CmdList::immediate(e.context(r));
      imm.copy(h[r].data(), m.ptr(), m.size());
    }
    if (h[0] != h[1]) std::printf("T1 FAIL: the drafter halves' %s rows differ between the cards\n", which);
    CHECK(h[0] == h[1]);
  }
}

// tp_mtp_test's judge (spec_judge.h's streams: the tie rule, the f32 judges of the first divergence's context, the
// bf16-unstable rule with `plain_row`, the reviewed rows; awaiting a judge is counted for spec_judge::exit_code).
bool judge(const std::string& what, const std::string& tag, const std::vector<uint32_t>& prompt, const Run& ref,
           const Run& got, const spec_judge::PlainRow& plain_row = {}) {
  std::vector<greedy_tie::RefStep> steps;
  for (const std::vector<float>& row : ref.rows)
    steps.push_back(row.empty() ? greedy_tie::RefStep{} : greedy_tie::ref_step(row.data(), kUsed));
  const spec_judge::StreamVerdict v =
      spec_judge::streams(golden::ForcedJudge{}, tag, prompt, ref.ids, steps, got.ids, kV, kUsed, plain_row);
  std::printf("%s: %s", what.c_str(), v.line().c_str());
  if (got.rounds)
    std::printf("; %.3f tokens a round (%llu rounds, %llu accepted)",
                double(got.rounds + got.accepted) / double(got.rounds), (unsigned long long)got.rounds,
                (unsigned long long)got.accepted);
  std::printf("\n");
  return v.pass;
}

// The bf16-unstable rule's plain row: prompt + `generated` through the M = 1 path (reset, prefill, one ingest a decoded
// id) and the gathered row. Clobbers the session.
spec_judge::PlainRow plain_row(runtime::TpEngine& e, const std::vector<uint32_t>& prompt) {
  return [&e, prompt](const std::vector<uint32_t>& generated) {
    e.reset();
    e.prefill(prompt);
    for (uint32_t id : generated) e.ingest({id});
    float* pinned = e.host_rows(kV);
    e.read_logits_into(pinned, 1);
    return std::vector<float>(pinned, pinned + kV);
  };
}

// `only`: G1 on the named case only (a diagnostic run); empty: every case.
int gate(l0::Context& d0, l0::Context& d1, const std::string& only) {
  constexpr uint32_t kMaxLen = 16384;
  std::vector<uint32_t> six = golden::read_ids("tests/golden/prompts/long32k.ids");
  six.resize(6000);
  const std::vector<Case> cases{{"prose", golden::read_ids("tests/golden/prompts/prose.ids")},
                                {"code", golden::read_ids("tests/golden/prompts/code.ids")},
                                {"long", golden::read_ids("tests/golden/prompts/long.ids")},
                                {"long32k[:6000]", six}};
  std::vector<Run> ref;
  for (const Case& c : cases)
    ref.push_back(only.empty() || c.name == only || c.name == "prose" || c.name == "long" ? plain(d0, d1, c.ids, kMaxLen)
                                                                                         : Run{});
  std::printf("plain --parallel tp: %zu cases x %u ids\n", cases.size(), kGen);

  Tp tp(d0, d1, kMaxLen);
  runtime::TpEngine& e = *tp.e;
  for (uint32_t r = 0; r < 2; ++r) std::printf("%s\n", e.memory_line(r).c_str());
  bool ok = true;
  for (size_t i = 0; i < cases.size(); ++i)
    for (uint32_t K : {7u, 3u, 1u}) {
      if (!only.empty() && cases[i].name != only) continue;
      e.reset();
      e.prefill(cases[i].ids);
      const Run got = speculative(e, K);
      t1(e, *tp.drafter);
      ok &= judge("G1 " + cases[i].name + " K = " + std::to_string(K),
                  "tp_dflash_" + cases[i].name + "_k" + std::to_string(K), cases[i].ids, ref[i], got,
                  plain_row(e, cases[i].ids));
    }

  // S1: the snapshot after the prefill, restored: the same ids and drafts every round, bitwise.
  try {
    const std::vector<uint32_t>& p = cases[2].ids;
    e.reset();
    e.prefill(p);
    const uint32_t pos = e.pos(), pending = e.pending();
    std::vector<uint8_t> state(e.state_bytes()), kv(e.kv_bytes(pos));
    e.save_state(state.data());
    e.save_kv(0, pos, kv.data());
    std::printf("S1 cold run from pos %u\n", pos);
    const Run cold = speculative(e, 7);
    std::printf("S1 restore\n");
    e.reset();
    e.load_state(state.data(), pos);
    e.load_kv(0, pos, kv.data());
    std::vector<uint8_t> state2(state.size()), kv2(kv.size());   // both cards' ring, state and KV, saved again
    e.save_state(state2.data());
    e.save_kv(0, pos, kv2.data());
    const bool bytes = state2 == state && kv2 == kv;
    e.set_token(pending);
    const Run warm = speculative(e, 7);
    const bool same = cold.ids == warm.ids && cold.drafts == warm.drafts;
    std::printf("S1 a restore after the prefill: %s, its bytes saved again %s\n",
                same ? "the same ids and drafts, bitwise" : "DIFFERENT", bytes ? "the same" : "DIFFERENT");
    ok = ok && same && bytes;
  } catch (const std::exception& ex) {
    std::printf("S1 FAIL: threw at pos %u: %s\n", e.pos(), ex.what());
    ok = false;
  }

  // T4: a dropped draft list fails within its bounds; reset() recovers.
  {
    e.reset();
    e.prefill(cases[0].ids);
    e.drop_next(1);
    bool threw = false;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      e.draft_tap(7, 0.0f, 0);
    } catch (const std::exception& ex) {
      threw = true;
      std::printf("T4 the dropped draft list: %s\n", ex.what());
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("T4 threw %s after %.2f s\n", threw ? "yes" : "NO", s);
    ok = ok && threw;
    try {
      e.reset();
      e.prefill(cases[0].ids);
      const Run again = speculative(e, 7);
      ok &= judge("T4 prose after reset, K = 7", "tp_dflash_prose_k7", cases[0].ids, ref[0], again,
                  plain_row(e, cases[0].ids));
    } catch (const std::exception& ex) {
      std::printf("T4 FAIL: the run after reset threw at pos %u: %s\n", e.pos(), ex.what());
      ok = false;
    }
  }
  std::printf("tp_dflash_test %s\n", ok ? "every check passed (f32 references: below)" : "FAIL");
  return spec_judge::exit_code(ok, "tp_dflash_test");
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// The crossings' share of a verify at M rows: per card, the summed durations of its tp_send and tp_res_fold launches
// against the list's summed durations (medians of 8 replays; the fold's time includes its wait).
void crossings(runtime::TpEngine& e, uint32_t M) {
  std::array<std::unique_ptr<runtime::ProfileEvents>, 2> ev;
  std::array<runtime::CaptureOptions, 2> opt;
  for (uint32_t r = 0; r < 2; ++r) {
    ev[r] = std::make_unique<runtime::ProfileEvents>(e.context(r));
    opt[r].profile = ev[r].get();
    opt[r].profile_m = M;
  }
  e.recapture_verify(opt);
  std::vector<double> cross[2], all[2];
  std::array<std::vector<std::vector<double>>, 2> per;   // per launch, its durations (tools/probe/step_budget.py)
  for (int i = 0; i < 9; ++i) {
    for (uint32_t r = 0; r < 2; ++r)
      for (auto& x : ev[r]->events) x.reset();
    for (uint32_t m = 0; m + 1 < M; ++m) e.set_draft_input(m, e.pending());
    e.verify(M - 1);
    e.commit(0, e.verify_ids()[0], true);
    if (i == 0) continue;   // warm-up
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::CapturedStep& s = e.verify_step(r, M);
      double c = 0, a = 0;
      for (size_t l = 0; l < s.labels.size(); ++l) {
        const double us = ev[r]->events[l].duration_us();
        a += us;
        per[r].resize(s.labels.size());
        per[r][l].push_back(us);
        if (s.labels[l].find(" tp_send ") != std::string::npos || s.labels[l].find(" tp_res_fold ") != std::string::npos)
          c += us;
      }
      cross[r].push_back(c / 1000.0);
      all[r].push_back(a / 1000.0);
    }
  }
  for (uint32_t r = 0; r < 2; ++r)
    std::printf("  crossings at M = %u, card %u: %.3f ms of %.3f ms summed launch time (%.1f %%)\n", M, r,
                median(cross[r]), median(all[r]), 100.0 * median(cross[r]) / median(all[r]));
  if (std::getenv("B70_TP_LAUNCHES"))   // every launch's median, step_budget.py's line form, each card
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::CapturedStep& s = e.verify_step(r, M);
      std::printf("%u-row list: %.4f ms summed card %u\n", M, median(all[r]), r);
      for (size_t l = 0; l < s.labels.size() && l < per[r].size(); ++l)
        std::printf("launch %u-row %.3f us d%u %s\n", M, median(per[r][l]), r, s.labels[l].c_str());
    }
  e.recapture_verify({});
}

// The draft list at K = k, launch by launch (B70_TP_LAUNCHES): each card's draft and projection lists captured again
// with per-launch events, draft_tap(k) replayed 9 times (the first a warm-up; its deferred projection the one row the
// verify before it committed), every launch's median in step_budget.py --draft's line form with draft_tap's
// instrumented wall; then the production lists again.
void draft_launches(Tp& tp, uint32_t k) {
  runtime::TpEngine& e = *tp.e;
  std::array<std::unique_ptr<runtime::ProfileEvents>, 2> ev, pv;
  for (uint32_t r = 0; r < 2; ++r) {
    ev[r] = std::make_unique<runtime::ProfileEvents>(e.context(r));
    pv[r] = std::make_unique<runtime::ProfileEvents>(e.context(r));
  }
  tp.drafter->recapture_draft(e, {ev[0].get(), ev[1].get()}, {pv[0].get(), pv[1].get()});
  std::array<std::vector<std::vector<double>>, 2> per, pper;
  std::array<std::vector<double>, 2> span_p, span_d, span_all;   // device spans: first launch's start to last's end
  std::vector<double> wall;
  for (int i = 0; i < 9; ++i) {
    for (uint32_t r = 0; r < 2; ++r) {
      for (auto& x : ev[r]->events) x.reset();
      for (auto& x : pv[r]->events) x.reset();
    }
    const auto t0 = std::chrono::steady_clock::now();
    e.draft_tap(k, 0.0f, 0);
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    e.verify(0);
    e.commit(0, e.verify_ids()[0], true);
    if (i == 0) continue;
    wall.push_back(ms);
    for (uint32_t r = 0; r < 2; ++r) {
      per[r].resize(ev[r]->events.size());
      for (size_t l = 0; l < ev[r]->events.size(); ++l) per[r][l].push_back(ev[r]->events[l].duration_us());
      pper[r].resize(pv[r]->events.size());
      for (size_t l = 0; l < pv[r]->events.size(); ++l) pper[r][l].push_back(pv[r]->events[l].duration_us());
      span_p[r].push_back(pv[r]->events.back().elapsed_us(pv[r]->events.front()) / 1000.0);
      span_d[r].push_back(ev[r]->events.back().elapsed_us(ev[r]->events.front()) / 1000.0);
      span_all[r].push_back(ev[r]->events.back().elapsed_us(pv[r]->events.front()) / 1000.0);
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    const runtime::CapturedStep& s = tp.drafter->draft_step(r);
    std::printf("draft K%u-d%u: %.4f ms wall (draft_tap, instrumented: the projection, the draft list, the merge)\n", k,
                r, median(wall));
    std::printf("draft K%u-d%u spans: projection %.4f ms, draft list %.4f ms, projection start to draft end %.4f ms\n",
                k, r, median(span_p[r]), median(span_d[r]), median(span_all[r]));
    for (size_t l = 0; l < s.labels.size() && l < per[r].size(); ++l)
      std::printf("launch draft K%u-d%u %.3f us %s\n", k, r, median(per[r][l]), s.labels[l].c_str());
    const runtime::CapturedStep& p = tp.drafter->project_step(r);
    for (size_t l = 0; l < p.labels.size() && l < pper[r].size(); ++l)
      std::printf("launch draft project-d%u %.3f us %s\n", r, median(pper[r][l]), p.labels[l].c_str());
  }
  tp.drafter->recapture_draft(e, {nullptr, nullptr});
}

int cost(l0::Context& d0, l0::Context& d1, uint32_t depth, bool deterministic) {
  const uint32_t len = std::max(32768u, (depth + 2048 + 255) / 256 * 256);
  runtime::TpOptions opt;
  opt.deterministic = deterministic;
  Tp tp(d0, d1, len, loader::DFlashCheckpoint(g_drafter).desc().max_k(), opt);
  runtime::TpEngine& e = *tp.e;
  const uint32_t kmax = e.max_draft();   // 7, or 15 where the 16-row tap list is built (a block of 16)
  const std::vector<uint32_t> prose = golden::read_ids("tests/golden/prompts/prose.ids");
  std::vector<uint32_t> ids;
  while (ids.size() < depth) ids.push_back(prose[ids.size() % prose.size()]);
  e.prefill(ids);
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  constexpr int kReps = 16, kRounds = 5;
  std::vector<double> v[16], dr, dv, dc, dw;
  for (int round = 0; round <= kRounds; ++round) {   // round 0 warms up
    for (uint32_t k = 0; k <= kmax; ++k) {
      const auto t0 = Clock::now();
      for (int i = 0; i < kReps; ++i) {
        for (uint32_t m = 0; m < k; ++m) e.set_draft_input(m, e.pending());
        e.verify(k);
        e.commit(0, e.verify_ids()[0], true);
      }
      if (round) v[k].push_back(ms(t0) / kReps);
    }
    // The round at K = 7: the draft (deferred projection, both cards' draft lists, the host merge), the verify (the
    // tails first), the commit.
    double a = 0, b = 0, c = 0, w = 0;
    for (int i = 0; kmax > 7 && i < kReps; ++i) {   // a block of 16: the draft at K = 15 alone
      const auto t0 = Clock::now();
      e.draft_tap(kmax, 0.0f, 0);
      w += ms(t0);
      e.verify(0);
      e.commit(0, e.verify_ids()[0], true);
    }
    for (int i = 0; i < kReps; ++i) {
      const auto t0 = Clock::now();
      e.draft_tap(7, 0.0f, 0);
      const auto t1 = Clock::now();
      e.verify(7);
      const auto t2 = Clock::now();
      e.commit(0, e.verify_ids()[0], true);
      const auto t3 = Clock::now();
      a += std::chrono::duration<double, std::milli>(t1 - t0).count();
      b += std::chrono::duration<double, std::milli>(t2 - t1).count();
      c += std::chrono::duration<double, std::milli>(t3 - t2).count();
    }
    if (round) {
      dr.push_back(a / kReps);
      dv.push_back(b / kReps);
      dc.push_back(c / kReps);
      dw.push_back(w / kReps);
    }
  }
  const double base = median(v[0]);
  std::printf("tp dflash cost at depth %u (bf16 KV): K = 0 iteration %.3f ms (verify M = 1 + commit)\n", depth, base);
  std::printf("  verify at M = 1..%u (units of the K = 0 iteration):", kmax + 1);
  for (uint32_t k = 0; k <= kmax; ++k) std::printf(" %.4f", median(v[k]) / base);
  std::printf("\n  ms:");
  for (uint32_t k = 0; k <= kmax; ++k) std::printf(" %.3f", median(v[k]));
  std::printf("\n  the round at K = 7: draft_tap %.3f ms (the deferred projection, both draft lists, the merge), verify "
              "%.3f ms (the tails first), commit %.3f ms; %.3f ms in all (medians of %d rounds of %d)\n",
              median(dr), median(dv), median(dc), median(dr) + median(dv) + median(dc), kRounds, kReps);
  std::printf("  draft_tap units of the K = 0 iteration: K = 7 %.4f", median(dr) / base);
  if (kmax > 7) std::printf(", K = %u %.4f (%.3f ms)", kmax, median(dw) / base, median(dw));
  std::printf("\n");
  crossings(e, 1);
  crossings(e, 8);
  if (kmax > 7) crossings(e, kmax + 1);
  if (std::getenv("B70_TP_LAUNCHES")) draft_launches(tp, kmax);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  g_ckpt = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  golden::load_end_of_turn(g_ckpt);
  g_drafter = argc > 2 ? argv[2] : "z-lab/Qwen3.8-27B-DFlash2";
  const std::string mode = argc > 3 ? argv[3] : "gate";
  const uint32_t gpus = l0::Context::gpu_count();
  if (gpus < 2) {
    std::printf("SKIP: --parallel tp needs two GPUs, Level Zero shows %u\n", gpus);
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::printf("SKIP: the cards cannot access each other's memory (zeDeviceCanAccessPeer)\n");
    return 77;
  }
  if (mode == "cost") {
    if (argc < 5) {
      std::fprintf(stderr, "usage: tp_dflash_test <ckpt> <drafter> cost <depth> [by-rows]\n");
      return 2;
    }
    return cost(d0, d1, uint32_t(std::atoi(argv[4])), argc <= 5 || std::string(argv[5]) != "by-rows");
  }
  return gate(d0, d1, mode == "gate" ? std::string() : mode);   // any other mode: G1 on that case only
}
