// Qwen3.8-Flash-Next's MTP head under `--parallel tp` (GPU only; label
// checkpoint;qwen4exp;tp). One engine a process (each pins the 51.8 GB PLE table), so the comparison is two runs:
//   qwen4exp_tp_mtp_test <checkpoint> <ids> plain|mtp <ids file> [layers 18] [n 64]
//   (a mode ending in -kv8: the same with the int8 KV cache - plain-kv8 writes, mtp-kv8 reads)
// The prompts are <ids> cycled to 120 and 2100 positions, filled by decode (ingest, one id a step).
//   plain  tp without the head: each prompt's n greedy ids (the plain decode list) -> <ids file>
//   mtp    tp with the head whole on card 1:
//          (1) plain steps (verify(0) + commit(0)): the n ids equal the plain run's, bitwise (every verify row is the
//              M = 1 step's arithmetic)
//          (2) greedy loop at K = 1..3 (draft k, verify, accept the drafts equal to the verify's argmax,
//              commit): the n ids equal the plain run's; acceptance printed
//          (3) a snapshot at the prompt's end restored into a reset engine, then the loop at K 3: the same ids;
//              (3b) the same snapshot restored over another prompt's state (2100 ids prefilled, 16 generated) with no
//              reset between, as the prefix cache restores: the same ids
//          (4) the prompt PREFILLED (the head's pass on card 1), then the loop at K 3: the plain run's prefilled ids;
//              (4b) a snapshot saved right after that prefill under a block hook (the server's deferred prompt-end
//              store), restored as (3b): the same ids
//   plain also writes each prompt's n greedy ids after a prefill (after the ingest ones)
//   cost tp with the head, <ids file> unused: after the 2100-id prompt, a draft step
//          and a verify at K = 0..3, ms (medians of 16 iterations, interleaved; the head's drafts are the same work at
//          any layer count, the verify's are not)
//   cost-rows  the same with the verify lists' per-row MoE (the pair against the union-read MoE)
//   wide   tp with the head, <ids file> unused: the 16-row verify list, from S0 of each prompt (a snapshot after the
//          ingest) with the plain run's ids g as drafts (one card's qwen4exp_mtp_test wide, under tp):
//          W1 every row's argmax the plain step's id, or a near tie there - at most 8 bf16 ulp of the plain row's top
//             below it (the linears are gemv's M = 1 arithmetic under tp, the MoE's crossing is not: each card combines
//             its slots before it); the logits' worst cosine against the plain steps printed, and whether rows 0..3
//             are bitwise the 4-row list's;
//          W2 no row leaks into an earlier one - with junk drafts past row j the rows 0..j are bitwise the true drafts';
//          W3 a rejected row leaves nothing behind - commit(j) after the junk drafts, then 8 plain ids and the next
//             step's logits bitwise those after commit(j) of the true drafts; whether the ids are the plain run's is
//             printed (the accepted rows' state carries the 16-row list's MoE arithmetic);
//          W4 the cost: a 16-row verify against a plain step after the 2100-id prompt, median of 8 interleaved.
//   eight  the 8-row verify lists (M = 5..8, the DFlash drafter's; here the head's engine captures them,
//          Q4TpOptions::eight_rows) by wide's W1..W4 at 8 rows (W2 / W3 at j 0, 3, 4, 6, 7); W1 also holds rows 0..3 to
//          the 4-row list's (each row's argmax the 4-row list's, or within 8 bf16 ulp of its top: the 4-row list's
//          linears are gemv's, the 8-row list's gemm_sm's); and W5: each list at M = 5..7 rows bitwise the 8-row list's
//          first M rows.
//   refused  tp with the head, <ids file> unused, the PLE rows read from the drive: one card's submit of a plain step, a
//          draft step and a verify refused by the driver while the other card's list is on its device. Each call throws
//          that error, a snapshot restored without a reset (b70-serve's next request) goes on bitwise the clean run
//          (64 ids and the state), and the engine's destructor returns after another. Before them, a crossing of the
//          prompt pass that timed out on one card: the prompt's own call throws
//   crossing-int8  that failed crossing under the int8 prompt pass
// Exit 77 (SKIP) with one GPU or without the checkpoint.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"
#include "runtime/lost_word.h"
#include "runtime/refuse_submit.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;

Ids speculative(rq::Qwen4ExpTpEngine& e, uint32_t K, uint32_t n, uint64_t& drafted, uint64_t& accepted) {
  Ids out;
  while (out.size() < n) {
    const uint32_t k = std::min(K, e.max_verify_k());
    if (k == 0) {
      out.push_back(e.generate(1)[0]);
      continue;
    }
    const uint32_t x = e.pending();
    e.draft(k);
    e.verify(k);
    const uint32_t* v = e.verify_ids();
    uint32_t j = 0;
    while (j < k && e.draft_ids()[j] == v[j]) ++j;
    out.push_back(x);
    for (uint32_t i = 0; i < j; ++i) out.push_back(e.draft_ids()[i]);
    drafted += k;
    accepted += j;
    e.commit(j, v[j]);
  }
  out.resize(n);
  return out;
}

size_t first_diff(const Ids& a, const Ids& b) {
  size_t i = 0;
  while (i < a.size() && i < b.size() && a[i] == b[i]) ++i;
  return i;
}

double cosine(const float* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / std::sqrt(aa * bb + 1e-300);
}

// How far below row r's top (in bf16 ulp of it) `logits` puts `id`.
double ulp_below(const float* logits, uint32_t top, uint32_t id) {
  return (double(logits[top]) - logits[id]) / std::ldexp(1.0, std::ilogb(logits[top]) - 7);
}

// The header's W1-W4 (W = 16: wide) or W1-W5 (W = 8: eight) over `prompts`.
int run_wide(rq::Qwen4ExpTpEngine& e, const std::vector<Ids>& prompts, uint32_t W = rq::kWideRows) {
  const char* name = W == rq::kWideRows ? "tp-wide" : "tp-eight";
  if (W == rq::kWideRows ? !e.wide_built() : !e.eight_built()) {
    std::printf("%s: SKIP (the %u-row list's binaries are not built: B70_VERIFY_M8=ON)\n", name, W);
    return 0;
  }
  const uint32_t K = W - 1, V = e.vocab();
  int bad = 0;
  for (const Ids& prompt : prompts) {
    e.reset();
    e.ingest(prompt);
    const uint32_t n = e.pos();
    std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(n));
    e.save_state(st.data());
    e.save_kv(0, n, kv.data());
    // the plain run from S0: g[0] the pending id, the rows' logits, then 8 more ids
    Ids g{e.pending()};
    std::vector<std::vector<float>> ref;
    for (uint32_t r = 0; r < W; ++r) {
      e.verify(0);
      ref.emplace_back(V);
      e.read_logits_into(ref.back().data(), 1);
      g.push_back(e.verify_ids()[0]);
      e.commit(0, g.back());
    }
    const Ids tail = e.generate(8);
    Ids full = g;
    full.insert(full.end(), tail.begin() + 1, tail.end());   // full[0..W + 8): generate's first is g[W]
    const auto restore = [&] {
      e.reset();
      e.load_kv(0, n, kv.data());
      e.load_state(st.data(), n);
      e.set_token(g[0]);
    };
    // the drafts: g[1..K] through row j, a junk id past it (-1: no junk)
    const auto wide_from_s0 = [&](int junk_after) {
      restore();
      for (uint32_t i = 0; i < K; ++i)
        e.set_draft_input(i, junk_after >= 0 && int(i) >= junk_after ? (g[1 + i] + 7919u) % (V / 2) : g[1 + i]);
      e.verify(K);
      std::vector<float> rows(size_t(W) * V);
      e.read_logits_into(rows.data(), W);
      return rows;
    };
    // W1
    restore();
    for (uint32_t i = 0; i < rq::kMaxDraft; ++i) e.set_draft_input(i, g[1 + i]);
    e.verify(rq::kMaxDraft);
    std::vector<float> four(size_t(rq::kVerifyRows) * V);
    e.read_logits_into(four.data(), rq::kVerifyRows);
    e.commit(0, g[1]);
    const std::vector<float> wide = wide_from_s0(-1);
    const Ids wide_ids(e.verify_ids(), e.verify_ids() + W);
    e.commit(0, g[1]);
    const bool same4 = std::equal(four.begin(), four.end(), wide.begin());
    double worst = 1.0, worst_ulp = 0;
    uint32_t differ = 0, exact = 0, far = 0;
    for (uint32_t r = 0; r < W; ++r) {
      worst = std::min(worst, cosine(wide.data() + size_t(r) * V, ref[r].data(), V));
      exact += std::equal(ref[r].begin(), ref[r].end(), wide.begin() + size_t(r) * V);
      if (wide_ids[r] == g[r + 1]) continue;
      ++differ;
      const double ulp = ulp_below(ref[r].data(), g[r + 1], wide_ids[r]);
      worst_ulp = std::max(worst_ulp, ulp);
      far += ulp > 8.0;
    }
    // rows 0..3 against the 4-row list's (eight): its argmax, or within 8 bf16 ulp of its top
    uint32_t differ4 = 0, far4 = 0;
    for (uint32_t r = 0; W != rq::kWideRows && r < rq::kVerifyRows; ++r) {
      const float* f = four.data() + size_t(r) * V;
      const uint32_t top = uint32_t(std::max_element(f, f + V) - f);
      if (wide_ids[r] == top) continue;
      ++differ4;
      far4 += ulp_below(f, top, wide_ids[r]) > 8.0;
    }
    const bool w1 = far == 0 && far4 == 0;
    std::printf("%s W1 prompt %zu (pos %u): rows 0..3 %s the 4-row list's (argmax %u differ, %u past 8 bf16 ulp); %u "
                "rows' argmax %u differ from the plain steps' ids (%u past 8 bf16 ulp of the top, worst %.2f); logits "
                "worst cosine %.7f, %u of %u rows bitwise the plain steps'%s\n",
                name, prompt.size(), n, same4 ? "bitwise" : "NOT bitwise", differ4, far4, W, differ, far, worst_ulp,
                worst, exact, W, w1 ? "" : " - FAIL");
    bad += !w1;
    // W2 / W3: drafts 0..j - 1 true (rows 0..j), junk past them
    const auto after_commit = [&](uint32_t j, int junk_after) {
      wide_from_s0(junk_after);
      e.commit(j, g[j + 1]);
      const Ids ids = e.generate(8);
      e.verify(0);
      std::vector<float> row(V);
      e.read_logits_into(row.data(), 1);
      e.commit(0, e.verify_ids()[0]);
      return std::make_pair(ids, row);
    };
    const std::vector<uint32_t> js = W == rq::kWideRows ? std::vector<uint32_t>{0, 3, 7, 14, 15}
                                                         : std::vector<uint32_t>{0, 3, 4, 6, 7};
    for (const uint32_t j : js) {
      if (j < K) {
        const std::vector<float> junk = wide_from_s0(int(j));
        const bool w2 = std::equal(junk.begin(), junk.begin() + size_t(j + 1) * V, wide.begin());
        if (!w2) std::printf("%s W2 prompt %zu, j %u: rows 0..%u differ with junk drafts past row %u - FAIL\n", name,
                             prompt.size(), j, j, j);
        bad += !w2;
      }
      const auto clean = after_commit(j, -1);
      const bool w3 = j == K || after_commit(j, int(j)) == clean;
      const Ids want(full.begin() + j + 1, full.begin() + j + 9);
      const bool ok = w3;
      std::printf("%s W2/W3 prompt %zu, commit(%u): rejected rows %s; the 8 ids after it %s%s\n", name,
                  prompt.size(), j, w3 ? "leave nothing (ids and the next logits bitwise)" : "LEAK into the state",
                  clean.first == want ? "the plain run's" : "DIFFER from the plain run's", ok ? "" : " - FAIL");
      bad += !ok;
    }
    // W5: the 5..7-row lists' rows are the 8-row list's
    for (uint32_t M = rq::kVerifyRows + 1; W != rq::kWideRows && M < W; ++M) {
      restore();
      for (uint32_t i = 0; i + 1 < M; ++i) e.set_draft_input(i, g[1 + i]);
      e.verify(M - 1);
      std::vector<float> rows(size_t(M) * V);
      e.read_logits_into(rows.data(), M);
      e.commit(0, g[1]);
      const bool w5 = std::equal(rows.begin(), rows.end(), wide.begin());
      std::printf("%s W5 prompt %zu: the %u-row list's rows %s the 8-row list's%s\n", name, prompt.size(), M,
                  w5 ? "bitwise" : "NOT bitwise", w5 ? "" : " - FAIL");
      bad += !w5;
    }
  }
  // W4
  e.reset();
  e.ingest(prompts.back());
  using Clock = std::chrono::steady_clock;
  std::vector<double> plain, wide;
  for (int it = 0; it < 8; ++it) {
    const auto t0 = Clock::now();
    e.verify(0);
    plain.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t0).count());
    e.commit(0, e.verify_ids()[0]);
    for (uint32_t i = 0; i < K; ++i) e.set_draft_input(i, e.pending());
    const auto t1 = Clock::now();
    e.verify(K);
    wide.push_back(std::chrono::duration<double, std::milli>(Clock::now() - t1).count());
    e.commit(0, e.verify_ids()[0]);
  }
  std::sort(plain.begin(), plain.end());
  std::sort(wide.begin(), wide.end());
  std::printf("%s W4 cost (%u layers, pos ~%u): plain step %.3f ms, %u-row verify %.3f ms (x%.2f)\n", name,
              e.model().desc.layers, e.pos(), plain[4], W, wide[4], wide[4] / plain[4]);
  std::printf("%s %s\n", name, bad ? "FAILED" : "OK");
  return bad;
}
}  // namespace

static int run_refused(rq::Qwen4ExpTpEngine& e, const Ids& p) {
  constexpr uint32_t n = 64;
  uint64_t drafted = 0, accepted = 0;
  std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(uint32_t(p.size()))), end(e.state_bytes()), got(e.state_bytes());
  e.reset();
  e.prefill(p);
  const uint32_t at = e.pos(), pend = e.pending();
  e.save_state(st.data());
  e.save_kv(0, at, kv.data());
  const auto restore = [&] {
    e.load_state(st.data(), at);
    e.load_kv(0, at, kv.data());
    e.set_token(pend);
  };
  const Ids clean = speculative(e, rq::kMaxDraft, n, drafted, accepted);
  const uint32_t clean_pos = e.pos();
  e.save_state(end.data());
  int bad = 0;
  const auto check = [&](const char* what, int main, int side, const std::function<void()>& call) {
    bad += !submit_refused(what, main, side, call);
    restore();
    const Ids g = speculative(e, rq::kMaxDraft, n, drafted, accepted);
    e.save_state(got.data());
    const bool same = g == clean && e.pos() == clean_pos && got == end;
    std::printf("refused: a restore after it: %s\n", same ? "ids and state bitwise the clean run" : "DIFFERS");
    bad += !same;
  };
  for (int card = 0; card < 2; ++card) {
    const int m = card == 0, s = card == 1;
    const std::string on = " on card " + std::to_string(card);
    restore();
    check(("a plain step" + on).c_str(), m, s, [&] { e.generate(1); });
    restore();
    check(("a draft step" + on).c_str(), m, s, [&] { e.draft(rq::kMaxDraft); });
    restore();
    e.draft(rq::kMaxDraft);
    check(("a verify" + on).c_str(), m, s, [&] { e.verify(rq::kMaxDraft); });
  }
  restore();
  bad += !submit_refused("a plain step on card 0", 1, 0, [&] { e.generate(1); });
  return bad;
}

// A crossing of the prompt pass that never arrives: the pass throws within its bound with every list let go, and after a
// reset the same prompt gives its clean first id.
static int run_lost_crossing(rq::Qwen4ExpTpEngine& e, const Ids& p) {
  const auto pass = [&] {
    e.reset();
    e.prefill(p);
  };
  pass();
  const uint32_t clean = e.pending();
  int bad = 0;
  for (int n : {13, 14, 15, 16}) {
    bad += !word_lost(n, pass);
    pass();
    bad += e.pending() != clean;
  }
  std::printf("lost crossings: %s\n", bad ? "WRONG" : "each an error in its bound, then the clean first id");
  return bad;
}

// A crossing of the prompt pass that timed out on one card: the prompt's own call throws - a request of one token never
// gets an id - and after a reset the same prompt gives its clean first id.
static int run_failed_crossing(rq::Qwen4ExpTpEngine& e, const Ids& p) {
  e.reset();
  e.prefill(p);
  const uint32_t clean = e.pending();
  int bad = 0;
  for (uint32_t card = 0; card < 2; ++card) {
    e.reset();
    e.fail_crossing(card);
    std::string msg;
    try {
      e.prefill(p);
    } catch (const std::exception& ex) {
      msg = ex.what();
    }
    const bool named = msg.find("card " + std::to_string(card) + "'s all-reduce timed out in the prompt pass") != std::string::npos;
    e.reset();
    e.prefill(p);
    const bool same = e.pending() == clean;
    std::printf("a failed crossing in card %u's prompt pass: %s; after a reset the first id %s\n", card,
                msg.empty() ? "NO ERROR" : msg.c_str(), same ? "is the clean run's" : "DIFFERS");
    bad += !named + !same;
  }
  return bad;
}

int main(int argc, char** argv) {
  if (argc < 5) {
    std::fprintf(stderr, "usage: qwen4exp_tp_mtp_test <checkpoint> <ids> plain|mtp|cost|cost-rows|wide|eight|refused|"
                 "crossing-int8 <ids file> "
                 "[layers] [n]\n");
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const uint32_t layers = argc > 5 ? uint32_t(std::atoi(argv[5])) : 18;
  const uint32_t n = argc > 6 ? uint32_t(std::atoi(argv[6])) : 64;
  std::string mode = argv[3];
  const std::string path = argv[4];
  const bool kv8 = mode.size() > 4 && mode.compare(mode.size() - 4, 4, "-kv8") == 0;   // the int8 KV cache
  if (kv8) mode.resize(mode.size() - 4);
  CHECK(mode == "plain" || mode == "mtp" || mode == "cost" || mode == "cost-rows" || mode == "wide" || mode == "eight" ||
        mode == "refused" || mode == "crossing-int8");
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::open(rig, 1);
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: one GPU\n");
    return 77;
  }
  qwen4exp_rig::open(rig, 2);
  const uint32_t max_len = 16384;
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, layers, kv8);
  const Ids src = qwen4exp_rig::read_ids(argv[2], d.vocab);
  CHECK(!src.empty());
  const bool head = mode != "plain";
  rq::Q4TpOptions tp_opt;
  tp_opt.per_row_moe = mode == "cost-rows";
  tp_opt.eight_rows = mode == "eight";
  if (mode == "refused") tp_opt.timeout_ms = 4000;   // under the 5 s after which the driver takes a waiting list for a hung one
  auto eng = std::make_unique<rq::Qwen4ExpTpEngine>(*rig.c0, *rig.c1,
                         loader::load_qwen4exp(rig.ctx, snap, max_len, model::Q4Placement::tp2(d, model::Q4TpEnds::Split),
                                               loader::LmHeadForm::Int8, layers, head, nullptr, nullptr,
                                               runtime::qwen4exp::kPfC, kv8, mode == "refused",
                                               /*pf_int8=*/mode == "crossing-int8"),
                         max_len, tp_opt);
  rq::Qwen4ExpTpEngine& e = *eng;
  CHECK_EQ(e.mtp(), head);
  const std::vector<size_t> lens = {120, 2100};
  const auto prompt = [&](size_t len) {
    Ids p(len);
    for (size_t i = 0; i < len; ++i) p[i] = src[i % src.size()];
    return p;
  };
  if (!head) {
    FILE* f = std::fopen(path.c_str(), "wb");
    CHECK(f != nullptr);
    for (size_t len : lens) {
      e.reset();
      e.ingest(prompt(len));
      const Ids g = e.generate(n);
      CHECK(std::fwrite(g.data(), 4, g.size(), f) == g.size());
      std::printf("tp-mtp: plain, prompt %zu: %u greedy ids, %.1f t/s\n", len, n, e.last_tok_per_s());
    }
    for (size_t len : lens) {
      e.reset();
      e.prefill(prompt(len));
      const Ids g = e.generate(n);
      CHECK(std::fwrite(g.data(), 4, g.size(), f) == g.size());
    }
    std::fclose(f);
    std::printf("qwen4exp_tp_mtp_test OK\n");
    return 0;
  }
  if (mode == "crossing-int8") {
    const int bad = run_failed_crossing(e, prompt(2100));
    std::printf("qwen4exp_tp_mtp_test %s\n", bad == 0 ? "OK" : "FAILED");
    return bad == 0 ? 0 : 1;
  }
  if (mode == "refused") {
    int bad = run_failed_crossing(e, prompt(2100)) + run_refused(e, prompt(2100)) + run_lost_crossing(e, prompt(2100));
    const auto t0 = std::chrono::steady_clock::now();
    eng.reset();
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    std::printf("refused: the engine destroyed in %.2f s\n", s);
    bad += s > 20.0;
    std::printf("qwen4exp_tp_mtp_test %s\n", bad == 0 ? "OK" : "FAILED");
    return bad == 0 ? 0 : 1;
  }
  if (mode == "wide" || mode == "eight") {
    const int bad = run_wide(e, {prompt(120), prompt(2100)}, mode == "wide" ? rq::kWideRows : rq::kDfRows);
    std::printf("qwen4exp_tp_mtp_test %s\n", bad == 0 ? "OK" : "FAILED");
    return bad == 0 ? 0 : 1;
  }
  if (mode == "cost" || mode == "cost-rows") {
    using Clock = std::chrono::steady_clock;
    const auto ms = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
    const auto median = [](std::vector<double> x) {
      std::sort(x.begin(), x.end());
      return x[x.size() / 2];
    };
    e.reset();
    e.ingest(prompt(2100));
    std::vector<std::vector<double>> v(rq::kMaxDraft + 1), dr(rq::kMaxDraft + 1);
    for (int it = 0; it < 16; ++it)
      for (uint32_t k = 0; k <= rq::kMaxDraft; ++k) {   // interleaved
        if (k > 0) {
          const auto t0 = Clock::now();
          e.draft(k);
          dr[k].push_back(ms(t0) / k);
        }
        const auto t1 = Clock::now();
        e.verify(k);
        v[k].push_back(ms(t1));
        e.commit(0, e.verify_ids()[0]);
      }
    std::printf("tp-mtp %s (%u layers): verify M = 1 %.3f ms", mode.c_str(), layers, median(v[0]));
    for (uint32_t k = 1; k <= rq::kMaxDraft; ++k)
      std::printf(", M = %u %.3f ms (x%.2f)", k + 1, median(v[k]), median(v[k]) / median(v[0]));
    std::printf("; a draft step %.3f ms\n", median(dr[1]));
    // card 0's verify list at 4 rows profiled: the device time by kernel entry (the MoE's and the rest)
    e.draft(rq::kMaxDraft);
    e.verify(rq::kMaxDraft);
    std::vector<std::string> lab;
    const std::vector<double> us = e.profile_verify(0, rq::kMaxDraft, 8, &lab);
    double total = 0, moe = 0;
    std::vector<std::pair<std::string, double>> by;
    for (size_t i = 0; i < us.size(); ++i) {
      const size_t a = lab[i].find(' '), b = lab[i].find(' ', a + 1);
      const std::string key = lab[i].substr(a + 1, b == std::string::npos ? std::string::npos : b - a - 1);
      auto it = std::find_if(by.begin(), by.end(), [&](const auto& x) { return x.first == key; });
      if (it == by.end()) by.push_back({key, 0.0}), it = by.end() - 1;
      it->second += us[i];
      total += us[i];
      if (lab[i].find("q4_moe") != std::string::npos) moe += us[i];
    }
    std::sort(by.begin(), by.end(), [](const auto& x, const auto& y) { return x.second > y.second; });
    std::printf("tp-mtp %s: card 0's verify at M = 4, device time %.1f us, the MoE kernels %.1f us; by entry:", mode.c_str(),
                total, moe);
    for (size_t i = 0; i < by.size() && i < 12; ++i) std::printf(" %s %.0f;", by[i].first.c_str(), by[i].second);
    std::printf("\n");
    e.commit(0, e.verify_ids()[0]);
    std::printf("qwen4exp_tp_mtp_test OK\n");
    return 0;
  }
  std::vector<Ids> plain(lens.size(), Ids(n)), plain_pf(lens.size(), Ids(n));
  {
    FILE* f = std::fopen(path.c_str(), "rb");
    CHECK(f != nullptr);
    for (Ids& g : plain) CHECK(std::fread(g.data(), 4, n, f) == n);
    for (Ids& g : plain_pf) CHECK(std::fread(g.data(), 4, n, f) == n);
    std::fclose(f);
  }
  int bad = 0;
  for (size_t i = 0; i < lens.size(); ++i) {
    const Ids p = prompt(lens[i]);
    e.reset();
    e.ingest(p);
    const Ids g = e.generate(n);
    const size_t f1 = first_diff(g, plain[i]);
    std::printf("tp-mtp: (1) prompt %zu, plain steps with the head: %s (first difference at %zu of %u), %.1f t/s\n",
                lens[i], f1 == n ? "the plain run's ids" : "DIFFER", f1, n, e.last_tok_per_s());
    bad += f1 != n;
    for (uint32_t K = 1; K <= rq::kMaxDraft; ++K) {
      e.reset();
      e.ingest(p);
      uint64_t drafted = 0, accepted = 0;
      const Ids s = speculative(e, K, n, drafted, accepted);
      const size_t f2 = first_diff(s, plain[i]);
      std::printf("tp-mtp: (2) prompt %zu, K %u: %s (first difference at %zu), acceptance %.3f (%llu of %llu)\n",
                  lens[i], K, f2 == n ? "the plain run's ids" : "DIFFER", f2, drafted ? double(accepted) / drafted : 0.0,
                  (unsigned long long)accepted, (unsigned long long)drafted);
      bad += f2 != n;
    }
    // (3) the snapshot round trip at the prompt's end
    e.reset();
    e.ingest(p);
    std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(uint32_t(p.size())));
    const uint32_t at = e.pos(), pend = e.pending();
    e.save_state(st.data());
    e.save_kv(0, at, kv.data());
    e.reset();
    e.load_kv(0, at, kv.data());
    e.load_state(st.data(), at);
    e.set_token(pend);
    uint64_t drafted = 0, accepted = 0;
    const Ids s = speculative(e, rq::kMaxDraft, n, drafted, accepted);
    const size_t f3 = first_diff(s, plain[i]);
    std::printf("tp-mtp: (3) prompt %zu, restored snapshot, K 3: %s (first difference at %zu), acceptance %.3f\n",
                lens[i], f3 == n ? "the plain run's ids" : "DIFFER", f3, drafted ? double(accepted) / drafted : 0.0);
    bad += f3 != n;
    // (3b) the same snapshot restored over another prompt's state, no reset between (the prefix cache's restore)
    {
      Ids other(2100);
      for (size_t j = 0; j < other.size(); ++j) other[j] = src[(j + 7) % src.size()];
      e.reset();
      e.prefill(other);
      e.generate(16);
      e.load_state(st.data(), at);
      e.load_kv(0, at, kv.data());
      e.set_token(pend);
      drafted = accepted = 0;
      const Ids s3 = speculative(e, rq::kMaxDraft, n, drafted, accepted);
      const size_t f3b = first_diff(s3, plain[i]);
      std::printf("tp-mtp: (3b) prompt %zu, restored over another prompt's state, K 3: %s (first difference at %zu)\n",
                  lens[i], f3b == n ? "the plain run's ids" : "DIFFER", f3b);
      bad += f3b != n;
    }
    // (4) prefilled
    e.reset();
    e.prefill(p);
    drafted = accepted = 0;
    const Ids s4 = speculative(e, rq::kMaxDraft, n, drafted, accepted);
    const size_t f4 = first_diff(s4, plain_pf[i]);
    std::printf("tp-mtp: (4) prompt %zu, prefilled, K 3: %s (first difference at %zu), acceptance %.3f\n", lens[i],
                f4 == n ? "the plain run's prefilled ids" : "DIFFER", f4, drafted ? double(accepted) / drafted : 0.0);
    bad += f4 != n;
    // (4b) a snapshot right after the prefill (the server's prompt-end store), restored over another prompt's state
    {
      e.reset();
      std::vector<uint8_t> logits_at_end;
      e.set_block_hook([&](uint32_t end, bool) {   // the prefix cache's: the prompt end's hook (its store deferred)
        if (end == p.size()) logits_at_end.assign(1, 1);
      });
      e.prefill(p);
      e.set_block_hook({});
      CHECK_EQ(logits_at_end.size(), size_t(1));
      // in the driver's host memory, as b70-serve's prefix cache holds them on two cards (PinnedAlloc, plain Host)
      l0::Mem st2(*rig.c0, l0::MemKind::Host, e.state_bytes(), size_t(64) << 10),
          kv2(*rig.c0, l0::MemKind::Host, e.kv_bytes(uint32_t(p.size())), size_t(64) << 10);
      const uint32_t at2 = e.pos(), pend2 = e.pending();
      e.save_state(st2.ptr());
      e.save_kv(0, at2, kv2.ptr());
      Ids other(2100);
      for (size_t j = 0; j < other.size(); ++j) other[j] = src[(j + 7) % src.size()];
      e.reset();
      e.prefill(other);
      e.generate(16);
      e.load_state(st2.ptr(), at2);
      e.load_kv(0, at2, kv2.ptr());
      e.set_token(pend2);
      drafted = accepted = 0;
      const Ids s4b = speculative(e, rq::kMaxDraft, n, drafted, accepted);
      const size_t f4b = first_diff(s4b, plain_pf[i]);
      std::printf("tp-mtp: (4b) prompt %zu, saved after the prefill, restored over another prompt's state, K 3: %s "
                  "(first difference at %zu)\n", lens[i], f4b == n ? "the plain run's prefilled ids" : "DIFFER", f4b);
      bad += f4b != n;
    }
  }
  CHECK_EQ(bad, 0);
  std::printf("qwen4exp_tp_mtp_test OK\n");
  return 0;
}
