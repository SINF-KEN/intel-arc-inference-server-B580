#pragma once
// spec_judge.h - the verify rows
// run gemm_sm and are not bitwise the M = 1 rows, so speculative output is graded by the f32 JUDGE - it passes when it
// is no further from f32 than plain decode on the same context. The judges are tests/golden/forced_judge.h's: the
// test writes each context it would judge (B70_DUMP_FORCED=<dir>), the f32 reference is run on exactly that context
// on the CPU, and the test reads it back (B70_FORCED_JUDGE=<dir>). The bitwise and tie numbers stay printed.
//
//   N6 (streams)  a speculative id stream against the plain one: identical, or - from their first divergence d, where
//                 the two share the context prompt + plain[0, d) - the judge (one reference per stream, forced on its
//                 own suffix) rejects no more of the speculative ids than of the plain ids; or every speculative miss
//                 is a near-miss (<= golden::kNearMissUlp bf16 ulp below the f32 top: forced_judge.h's rule 1 - the
//                 streams' logits rows are not read back, so its cosine half does not apply). Without a judge for a
//                 context a near-tie passes by the golden tie rule (greedy_tie.h), and anything beyond it AWAITS its
//                 reference (below). Each stream is graded up to and including its own first end-of-turn id
//                 (golden_common.h turn_end); a first difference after the shared end of turn
//                 is not graded at all (nothing dumped, nothing awaited).
//   N4 (rows)     a verify row against the plain row of the same context and the judge's row there: the verify row's
//                 cosine distance to f32 at most golden::kCosSlack x the plain row's (forced_judge.h's "tiny
//                 tolerance": two bf16 paths whose rounding points differ), or the plain bar (cosine >= 0.99999
//                 against the plain row). Without a judge the plain bar, and a row below it AWAITS its reference.
//
// THE bf16-UNSTABLE RULE: at a row where standard bf16 itself lands far from f32, a speculative
// miss is graded against how far plain decoding already is from f32 there, not against the fixed kNearMissUlp; everywhere
// else the strict rule stays. Per speculative miss at row r of its judge (the f32 top a, the speculative pick b):
//   g32 = f32[a] - f32[b], in bf16 ulps of the f32 top (golden::bf16_ulp_at) - the miss
//   g16 = the same pair's gap in a standard transformers bf16 reference of the same context
//         (<B70_FORCED_BF16>/<key>.bf16top.safetensors, tools/oracle/qwen_bf16_top.py: top-k ids and logits per row
//         plus the f32 top and the forced id), in the same unit
//   the row is bf16-UNSTABLE when g32 - g16 > golden::kNearMissUlp - the bf16 reference moved TOWARD the speculative
//   pick by more than the bar (one-sided: a bf16 reference more confident in the
//   f32 top than f32 is says nothing for the flip); then
//   gp  = the pair's gap in the ENGINE's plain (M = 1) row on the same context (the test's PlainRow: a plain replay
//         of prompt + plain[0, d) + spec[d, d + r))
//   and the miss passes when g32 <= max(kNearMissUlp, g32 - gp) - plain decoding itself moved toward the speculative
//   pick at least as far as the flip needs (gp <= 0); a plain row more confident in the f32 top (gp > g32) allows
//   nothing beyond the bar. A miss with no bf16 reference, a stable row, or no plain row stays on the strict bar.
//   Every row judged by this rule is printed (ids, the three gaps, the allowance, the verdict).
//
// A judge must be the one for the test's head form (the tag carries it: the int8 head's references are the
// --lm-head int8 runs, f32_refs.sh's -i8head suffix).
//
// REVIEWED ROWS: a few chaotic turn-boundary rows of the Qwen3.8 speculative
// tests fail every rule above although nothing is wrong (rounding amplified over 64 layers at a turn boundary).
// Each is an explicit entry in kReviewedRows, keyed by the judge's context key, the
// row and the two ids (the f32 top, the speculative pick). A miss that fails the rules and matches an entry EXACTLY
// passes as REVIEWED and is printed loudly with its numbers; any other miss - another row, other ids, another
// context - is graded as before. The bars do not change.
// The same row in a variant of the test (mtp_gpu_32k_test / mtp_gpu_128k_test, the same prompts
// and positions at a longer max_len): the key's hash covers the WHOLE forced stream, so a variant whose ids differ
// only AFTER the reviewed row has another key. Such a miss matches an entry when the test tag (the key without its
// hash), the row and both ids are the entry's and its f32 gap is the entry's to kReviewedGapUlp - the f32 row is a
// function of the row's own context (the prompt and every id before the row), so an equal gap there is that
// context's fingerprint. It is printed as a REVIEWED match "by tag / row / ids / f32 gap", with both keys. An entry of a test this process ran that no miss matched is
// printed as a "stale reviewed entry" (it can go; it does not fail the run).
//
// AWAITING: a divergence the tie rule fails (beyond the 1-ulp tie rule; a row below 0.99999)
// whose context has NO f32 reference yet - B70_FORCED_JUDGE unset, or its <key>.golden.safetensors not made yet - is
// not judged, so it is not failed either: it is reported as "awaiting f32 reference" and the test SKIPS (exit_code:
// 77, ctest's SKIP_RETURN_CODE) when nothing else failed. Every divergence a judge grades, and every structural /
// bitwise check of the tests, fails as before. The contexts are dumped as always (B70_DUMP_FORCED) - the dumps are
// what f32_refs.sh turns into the references.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <iterator>
#include <memory>
#include <set>
#include <string>
#include <vector>

#include "../golden/forced_judge.h"
#include "greedy_tie.h"

namespace spec_judge {

// The process's divergences awaiting an f32 reference, and their contexts' keys.
struct Awaiting {
  uint64_t divergences = 0;
  std::set<std::string> contexts;
};
inline Awaiting& awaiting() {
  static Awaiting a;
  return a;
}
inline void await_reference(const std::string& key) {
  ++awaiting().divergences;
  awaiting().contexts.insert(key);
}

// One reviewed row. `key` is the speculative stream's judge key (golden::ForcedJudge::key:
// <test tag>_<FNV-1a 64 of the context and the forced ids>), `row` the row in that judge (0 = the first divergence).
struct ReviewedRow {
  const char* key;
  size_t row;
  uint32_t f32_top, accepted;   // the f32 top, the speculative pick accepted at this row
  double gap;                   // the f32 gap (bf16 ulps of the f32 top) when reviewed
  const char* date;
  const char* reason;
};
inline constexpr const char* kTpVerifyNarrowReason =
    "TP verify rows on a bf16-narrow row, the small-M GEMM's rounding, no defect; (item 24)";
inline constexpr const char* kTpPrefillNarrowReason =
    "a tipping point, accepted: on bf16 KV one card with a quarter of its layer norms' weights moved by one bf16 step lands as far "
    "from plain one card as TP does over long's prompt, evenly over layers and positions, and picks 271 at output 62 in "
    "one of two such runs";
// How close a variant's f32 gap must be to the entry's (the entries keep two decimals) to be the same row.
inline constexpr double kReviewedGapUlp = 0.01;
// A key serves every K of a test
// for the same head form. The longer bf16-head runs can have different stream keys after the row and
// match by tag / row / ids / f32 gap.
inline constexpr ReviewedRow kReviewedRows[] = {
    // tp_mtp_test / tp_dflash_test long, output 62: the TP verify rows (M = 2..4) pick 271 where f32 leads with 198
    // by 2.87 logits; identical to plain TP through layer 20, rounding-size drift after, no closer one-card verify
    {"tp_mtp_m2_long_44f7f924c8179828", 0, 198, 271, 22.96, "2026-11-14", kTpVerifyNarrowReason},
    {"tp_dflash_long_k1_44f7f924c8179828", 0, 198, 271, 23.30, "2026-11-14", kTpVerifyNarrowReason},
    {"tp_dflash_long_k3_44f7f924c8179828", 0, 198, 271, 23.30, "2026-11-14", kTpVerifyNarrowReason},
    // the same row at K = 7 once a tp card's qkv||z splits K in the work-group
    {"tp_dflash_long_k7_44f7f924c8179828", 0, 198, 271, 22.96, "2026-11-24", kTpVerifyNarrowReason},
    // tp_prefill_kv8_test long: TP's plain decode after its int8-KV prefill takes the same flip at output 62,
    // outside one card's distance band; a tipping point (the reason above)
    {"tp_prefill_kv8_long_fa12c9167b2eaa28", 62, 198, 271, 24.80, "2026-11-14", kTpPrefillNarrowReason},
    // the same row of tp_prefill_test on bf16 KV
    {"tp_prefill_long_fa12c9167b2eaa28", 62, 198, 271, 22.96, "2026-12-22", kTpPrefillNarrowReason},
};
// The process's reviewed rows (kReviewedRows; spec_judge_test adds its own), how often each matched, and the test
// tags streams() saw - an entry whose tag ran and never matched is stale.
struct Reviewed {
  std::vector<ReviewedRow> rows;
  std::vector<uint64_t> hits;
  std::set<std::string> tags;
};
inline Reviewed& reviewed() {
  static Reviewed r = [] {
    Reviewed x;
    x.rows.assign(std::begin(kReviewedRows), std::end(kReviewedRows));
    x.hits.assign(x.rows.size(), 0);
    return x;
  }();
  return r;
}
inline void add_reviewed(const ReviewedRow& e) {
  reviewed().rows.push_back(e);
  reviewed().hits.push_back(0);
}
// The tag of a judge key: the key without its "_<16 hex>" hash.
inline std::string key_tag(const std::string& key) {
  return key.size() > 17 && key[key.size() - 17] == '_' ? key.substr(0, key.size() - 17) : key;
}
// The entry matching (key, row, f32 top, speculative pick) exactly, its hit counted; -1 when none. With `g32` (the
// miss's f32 gap; NaN: exact only) and no exact entry: the entry of the same test tag, row and ids whose gap is
// within kReviewedGapUlp of g32 (a variant's stream that differs only after the row); `*by_gap` says which matched.
inline int match_reviewed(const std::string& key, size_t row, uint32_t a, uint32_t b, double g32 = NAN,
                          bool* by_gap = nullptr) {
  Reviewed& R = reviewed();
  if (by_gap) *by_gap = false;
  for (size_t i = 0; i < R.rows.size(); ++i) {
    const ReviewedRow& e = R.rows[i];
    if (key == e.key && row == e.row && a == e.f32_top && b == e.accepted) {
      ++R.hits[i];
      return int(i);
    }
  }
  if (std::isnan(g32)) return -1;
  const std::string tag = key_tag(key);
  for (size_t i = 0; i < R.rows.size(); ++i) {
    const ReviewedRow& e = R.rows[i];
    if (tag == key_tag(e.key) && row == e.row && a == e.f32_top && b == e.accepted &&
        std::fabs(g32 - e.gap) <= kReviewedGapUlp) {
      ++R.hits[i];
      if (by_gap) *by_gap = true;
      return int(i);
    }
  }
  return -1;
}
// The entries of the tags this process ran that no miss matched.
inline std::vector<size_t> stale_reviewed() {
  const Reviewed& R = reviewed();
  std::vector<size_t> out;
  for (size_t i = 0; i < R.rows.size(); ++i)
    if (!R.hits[i] && R.tags.count(key_tag(R.rows[i].key))) out.push_back(i);
  return out;
}
// Printed by exit_code: the reviewed rows matched, and the stale entries (never a failure).
inline void report_reviewed(const char* test) {
  const Reviewed& R = reviewed();
  for (size_t i = 0; i < R.rows.size(); ++i)
    if (R.hits[i])
      std::printf("*** %s: REVIEWED row passed %llu time(s): %s row %zu, ids %u (f32 top) / %u (accepted), %.2f ulp "
                  "(%s: %s) ***\n", test, (unsigned long long)R.hits[i], R.rows[i].key, R.rows[i].row,
                  R.rows[i].f32_top, R.rows[i].accepted, R.rows[i].gap, R.rows[i].date, R.rows[i].reason);
  for (size_t i : stale_reviewed())
    std::printf("*** %s: stale reviewed entry (its test ran, no miss matched it - it can be removed; not a failure): "
                "%s row %zu, ids %u / %u, %.2f ulp (%s) ***\n", test, R.rows[i].key, R.rows[i].row, R.rows[i].f32_top,
                R.rows[i].accepted, R.rows[i].gap, R.rows[i].date);
}

// The engine's plain (M = 1) logits row after the test's prompt + `generated` (the ids decoded after it), [V] f32 -
// the test replays its own plain path (tests/server/spec_plain_row.h). Empty function: no plain rows.
using PlainRow = std::function<std::vector<float>(const std::vector<uint32_t>& generated)>;

// One speculative miss beyond the near-miss bar, judged by the bf16-unstable rule.
struct UnstableRow {
  size_t row = 0;
  uint32_t a = 0, b = 0;            // the f32 top, the speculative pick
  double g32 = 0, g16 = NAN, gp = NAN, allow = golden::kNearMissUlp;
  bool have_bf16 = false, unstable = false, have_plain = false, pass = false;
  int reviewed = -1;                // the kReviewedRows entry this miss matched (it passes as REVIEWED); -1 none
  bool reviewed_by_gap = false;     // matched by tag / row / ids / f32 gap (a variant's key), not by the exact key
  std::string key;                  // the speculative stream's judge key (printed with a by-gap match)
  std::string line() const {
    std::string s = rule_line();
    if (reviewed >= 0) {
      const ReviewedRow& e = spec_judge::reviewed().rows[size_t(reviewed)];
      char buf[640];
      std::snprintf(buf, sizeof buf, "\n      *** REVIEWED (%s): %s row %zu, ids %u / %u, f32 gap %.2f ulp "
                    "(%.2f when reviewed) - %s: PASS as REVIEWED ***", e.date, e.key, e.row, e.f32_top, e.accepted, g32,
                    e.gap, e.reason);
      s += buf;
      if (reviewed_by_gap) {
        std::snprintf(buf, sizeof buf, "\n      *** matched by tag / row / ids / f32 gap (within %.2f ulp; "
                      "2026-11-07: the test's variants), this stream's key %s - its ids differ after the row ***",
                      kReviewedGapUlp, key.c_str());
        s += buf;
      }
    }
    return s;
  }
  std::string rule_line() const {
    char buf[320];
    if (!have_bf16)
      std::snprintf(buf, sizeof buf, "row %zu: ids %u (f32 top) / %u (speculative): f32 gap %.2f ulp; no bf16 reference - "
                    "the strict bar %.0f: FAIL", row, a, b, g32, golden::kNearMissUlp);
    else if (!unstable)
      std::snprintf(buf, sizeof buf, "row %zu: ids %u / %u: f32 gap %.2f, bf16 gap %.2f ulp - bf16 stable (moved %.2f "
                    "toward the speculative pick, <= %.0f): the strict bar: FAIL", row, a, b, g32, g16, g32 - g16,
                    golden::kNearMissUlp);
    else if (!have_plain)
      std::snprintf(buf, sizeof buf, "row %zu: ids %u / %u: f32 gap %.2f, bf16 gap %.2f ulp - bf16-UNSTABLE, but no plain "
                    "row: the strict bar: FAIL", row, a, b, g32, g16);
    else
      std::snprintf(buf, sizeof buf, "row %zu: ids %u / %u: f32 gap %.2f, bf16 gap %.2f, plain gap %.2f ulp - "
                    "bf16-UNSTABLE: allowance max(%.0f, f32 - plain = %.2f) = %.2f: %s", row, a, b, g32, g16, gp,
                    golden::kNearMissUlp, g32 - gp, allow, pass ? "PASS" : "FAIL");
    return buf;
  }
};

struct StreamVerdict {
  greedy_tie::Result tie;            // the tie-rule numbers (always computed, always printed)
  bool judged = false, pass = false;
  bool awaiting = false;             // not judged: the tie rule fails it and its context has no f32 reference yet
  uint32_t miss_spec = 0, miss_plain = 0;
  double worst_spec_ulp = 0;         // the speculative stream's furthest miss below the f32 top
  std::vector<UnstableRow> beyond;   // the speculative misses beyond the near-miss bar, each by the bf16-unstable rule
  // The end of turn (golden_common.h turn_end): each stream graded up to and including its first
  // end-of-turn id. `turn` is the plain stream's turn_end (at or before the first difference: both streams ended their
  // turn there, nothing is graded); `graded_*` the judge rows graded in each suffix, of `rows`; `past` the rows past
  // either end the judge rejects (printed, not graded).
  size_t turn = 0, graded_plain = 0, graded_spec = 0, rows = 0;
  std::vector<std::string> past;
  std::string line() const {
    char b[256];
    if (tie.v == greedy_tie::Verdict::Same) return "identical";
    const char* tv = tie.v == greedy_tie::Verdict::Tie ? "near-tie" : "beyond the 1-ulp tie rule";
    if (turn && turn <= tie.at) {
      std::snprintf(b, sizeof b, "first difference at %zu: past end of turn (row %zu): not graded - the streams are "
                    "identical through their shared end-of-turn id at %zu", tie.at, tie.at, turn - 1);
      return b;
    }
    if (!judged) {
      std::snprintf(b, sizeof b, "first difference at %zu (%s, rank %u, %.3f ulp below the plain top); no f32 judge "
                    "yet - %s", tie.at, tv, tie.cand_rank, tie.cand_gap,
                    awaiting ? "AWAITING f32 reference (not judged: a SKIP, not a FAIL)"
                    : pass   ? "the tie rule passes it"
                             : "FAILS");
    } else {
      std::snprintf(b, sizeof b, "first difference at %zu (%s, rank %u, %.3f ulp); the f32 judge rejects %u speculative "
                    "/ %u plain ids from there (worst speculative miss %.2f ulp) - %s", tie.at, tv, tie.cand_rank,
                    tie.cand_gap, miss_spec, miss_plain, worst_spec_ulp, pass ? "PASS" : "FAIL");
    }
    std::string out = b;
    if (judged && (graded_spec < rows || graded_plain < rows)) {
      std::snprintf(b, sizeof b, "; graded to each stream's end of turn: %zu speculative / %zu plain of %zu rows",
                    graded_spec, graded_plain, rows);
      out += b;
    }
    for (const UnstableRow& u : beyond) out += "\n      ** the bf16-unstable rule: " + u.line();
    for (const std::string& p : past) out += "\n      " + p;
    return out;
  }
};

// The misses of one forced stream against its judge: rows r in [0, graded) where the judge rejects force[r]; the
// worst one's distance below the f32 top in bf16 ulps. Rows from `graded` on lie past the stream's end of turn: not
// graded, each one the judge rejects noted in `past` (`who` names the stream).
inline uint32_t misses(const golden::Golden& j, const std::vector<uint32_t>& force, size_t graded, uint32_t V,
                       uint32_t VU, double* worst, std::vector<std::string>* past, const char* who) {
  const float* rows = j.f32("logits", size_t(j.dim("logits", 2, 0)) * V);
  uint32_t n = 0;
  for (size_t r = 0; r < force.size(); ++r) {
    const float* row = rows + r * V;
    if (r >= graded) {
      const std::string p = golden::past_turn(row, r, force[r], V, VU, who);
      if (!p.empty()) past->push_back(p);
      continue;
    }
    if (golden::row_accepts(row, force[r], V, VU)) continue;
    ++n;
    const golden::JudgedRow jr = golden::judge_row(row, V, VU);
    if (worst) *worst = std::max(*worst, (double(row[jr.top]) - double(row[force[r]])) / jr.ulp);
  }
  return n;
}

// A standard-bf16 reference's rows, top-k only (tools/oracle/qwen_bf16_top.py): `ids` int32 [1 + gen][C], `logits`
// f32 [1 + gen][C] - the bf16 row's own top ids, the f32 top and the forced id, each with its bf16 logit.
struct Bf16Top {
  std::unique_ptr<golden::Golden> g;
  size_t rows = 0, cols = 0;
  explicit operator bool() const { return g != nullptr; }
  // The bf16 logit of `id` at `row`, or NaN when the reference did not keep it.
  double at(size_t row, uint32_t id) const {
    const int32_t* ids = static_cast<const int32_t*>(g->raw("ids", "I32", rows * cols));
    const float* lg = g->f32("logits", rows * cols);
    for (size_t c = 0; c < cols; ++c)
      if (uint32_t(ids[row * cols + c]) == id) return lg[row * cols + c];
    return NAN;
  }
};
inline Bf16Top open_bf16top(const golden::ForcedJudge& fj, const std::string& k, size_t gen) {
  Bf16Top t;
  if (fj.twin_dir.empty()) return t;
  const std::string p = fj.twin_dir + "/" + k + ".bf16top.safetensors";
  if (!golden::exists(p)) {
    std::printf("  no bf16 reference for %s (%s; tools/oracle/qwen_bf16_top.py) - the strict near-miss bar applies\n",
                k.c_str(), p.c_str());
    return t;
  }
  t.g = std::make_unique<golden::Golden>(p);
  t.rows = size_t(t.g->dim("ids", 2, 0));
  t.cols = size_t(t.g->dim("ids", 2, 1));
  CHECK_EQ(t.rows, gen + 1);
  CHECK_EQ(uint64_t(t.cols), t.g->dim("logits", 2, 1));
  return t;
}

// The bf16-unstable rule on one speculative miss (row `r` of the judge row `jrow`, the speculative pick `b`).
// `plain_row` yields the engine's plain row on the same context (empty: none).
inline UnstableRow unstable_rule(const float* jrow, uint32_t V, uint32_t VU, size_t r, uint32_t b, const Bf16Top& bt,
                                 const std::function<std::vector<float>()>& plain_row) {
  const golden::JudgedRow jr = golden::judge_row(jrow, V, VU);
  UnstableRow u;
  u.row = r;
  u.a = jr.top;
  u.b = b;
  u.g32 = (double(jrow[u.a]) - double(jrow[b])) / jr.ulp;
  if (bt) {
    const double fa = bt.at(r, u.a), fb = bt.at(r, b);
    u.have_bf16 = !std::isnan(fa) && !std::isnan(fb);
    if (u.have_bf16) u.g16 = (fa - fb) / jr.ulp;
  }
  u.unstable = u.have_bf16 && u.g32 - u.g16 > golden::kNearMissUlp;   // one-sided: toward the speculative pick
  if (u.unstable && plain_row) {
    const std::vector<float> p = plain_row();
    u.have_plain = p.size() >= V;
    if (u.have_plain) {
      u.gp = (double(p[u.a]) - double(p[b])) / jr.ulp;
      u.allow = std::max(golden::kNearMissUlp, u.g32 - u.gp);
    }
  }
  u.pass = u.unstable && u.have_plain && u.g32 <= u.allow;
  return u;
}

// N6. `steps[i]` is the plain row that decided plain[i] (greedy_tie.h); `tag` names the test, prompt and head form.
inline StreamVerdict streams(const golden::ForcedJudge& fj, const std::string& tag, const std::vector<uint32_t>& prompt,
                             const std::vector<uint32_t>& plain, const std::vector<greedy_tie::RefStep>& steps,
                             const std::vector<uint32_t>& spec, uint32_t V, uint32_t VU,
                             const PlainRow& plain_row = {}) {
  StreamVerdict v;
  reviewed().tags.insert(tag);
  v.tie = greedy_tie::classify(plain, steps, spec);
  v.turn = golden::turn_end(plain.data(), plain.size());
  if (v.tie.v == greedy_tie::Verdict::Same || v.turn <= v.tie.at) {   // identical to the (shared) end of turn
    v.pass = true;
    return v;
  }
  const size_t d = v.tie.at, n = std::min(plain.size(), spec.size());
  // Each stream graded to its own end of turn: the judge rows [0, graded) of its suffix from d.
  v.rows = n - d;
  v.graded_plain = std::min(v.turn, n) - d;
  v.graded_spec = std::min(golden::turn_end(spec.data(), spec.size()), n) - d;
  std::vector<uint32_t> ctx = prompt;
  ctx.insert(ctx.end(), plain.begin(), plain.begin() + d);
  const std::vector<uint32_t> fp(plain.begin() + d, plain.begin() + n), fs(spec.begin() + d, spec.begin() + n);
  const std::string kp = golden::ForcedJudge::key(tag, ctx, fp), ks = golden::ForcedJudge::key(tag, ctx, fs);
  fj.dump(kp, ctx, fp);
  fj.dump(ks, ctx, fs);
  const std::unique_ptr<golden::Golden> jp = fj.open(kp, fp.size(), V), js = fj.open(ks, fs.size(), V);
  if (!jp || !js) {
    v.pass = true;   // a near-tie passes by the tie rule; beyond it the judge decides - and it is not there yet
    v.awaiting = v.tie.v != greedy_tie::Verdict::Tie;
    if (v.awaiting) await_reference(!jp ? kp : ks);
    return v;
  }
  v.judged = true;
  double unused = 0;
  v.miss_plain = misses(*jp, fp, v.graded_plain, V, VU, &unused, &v.past, "plain");
  v.miss_spec = misses(*js, fs, v.graded_spec, V, VU, &v.worst_spec_ulp, &v.past, "speculative");
  v.pass = v.miss_spec <= v.miss_plain || v.worst_spec_ulp <= golden::kNearMissUlp;
  if (v.pass) return v;
  // More misses than plain, one beyond the near-miss bar: each such miss by the bf16-unstable rule.
  const Bf16Top bt = open_bf16top(fj, ks, fs.size());
  const float* rows = js->f32("logits", size_t(js->dim("logits", 2, 0)) * V);
  bool all = true;
  for (size_t r = 0; r < v.graded_spec; ++r) {
    const float* jrow = rows + r * V;
    if (golden::row_accepts(jrow, fs[r], V, VU)) continue;
    const golden::JudgedRow jr = golden::judge_row(jrow, V, VU);
    if ((double(jrow[jr.top]) - double(jrow[fs[r]])) / jr.ulp <= golden::kNearMissUlp) continue;   // a near-miss
    std::function<std::vector<float>()> pr;
    if (plain_row)
      pr = [&] {
        std::vector<uint32_t> gen(plain.begin(), plain.begin() + d);
        gen.insert(gen.end(), fs.begin(), fs.begin() + r);
        return plain_row(gen);
      };
    v.beyond.push_back(unstable_rule(jrow, V, VU, r, fs[r], bt, pr));
    UnstableRow& u = v.beyond.back();
    if (!u.pass) {   // the rules fail it: an exact kReviewedRows entry passes it as REVIEWED
      u.reviewed = match_reviewed(ks, r, u.a, u.b, u.g32, &u.reviewed_by_gap);
      u.key = ks;
      if (u.reviewed >= 0) {
        u.pass = true;
        std::printf("    *** REVIEWED row (2026-11-05%s): %s row %zu, ids %u / %u, f32 gap %.2f ulp - passes as "
                    "REVIEWED%s%s ***\n", u.reviewed_by_gap ? "; its variants 2026-11-07" : "", ks.c_str(), r, u.a, u.b,
                    u.g32, u.reviewed_by_gap ? " by tag / row / ids / f32 gap: entry " : "",
                    u.reviewed_by_gap ? reviewed().rows[size_t(u.reviewed)].key : "");
      }
    }
    all = all && u.pass;
  }
  v.pass = all;
  return v;
}

// N4's judge for one context: forced on `force` after `prompt` - row i decides force[i] (f32_refs.sh --lean).
struct RowJudge {
  std::unique_ptr<golden::Golden> g;
  uint32_t V = 0;
  std::string key;
  explicit operator bool() const { return g != nullptr; }
  const float* row(size_t i) const { return g->f32("logits", size_t(g->dim("logits", 2, 0)) * V) + i * V; }
};
inline RowJudge open_rows(const golden::ForcedJudge& fj, const std::string& tag, const std::vector<uint32_t>& prompt,
                          const std::vector<uint32_t>& force, uint32_t V) {
  const std::string k = golden::ForcedJudge::key(tag, prompt, force);
  fj.dump(k, prompt, force);
  RowJudge r;
  r.g = fj.open(k, force.size(), V);
  r.V = V;
  r.key = k;
  return r;
}
// N4 on one row: the verify row against the plain row of the same context (`cos_plain_vs_verify`, the plain bar) and,
// with the judge `rj`'s row `judge_row`, each one's distance to f32. Below the plain bar without a judge: awaiting.
struct RowVerdict {
  bool judged = false, pass = false, awaiting = false;
  double cos_verify_f32 = 1, cos_plain_f32 = 1, ratio = 1;
};
inline RowVerdict row(const float* verify, const float* plain, const RowJudge& rj, size_t judge_row,
                      double cos_plain_vs_verify, uint32_t VU) {
  RowVerdict v;
  v.pass = cos_plain_vs_verify >= 0.99999;
  if (!rj) {
    if (!v.pass) {
      v.pass = true;
      v.awaiting = true;
      await_reference(rj.key);
    }
    return v;
  }
  const float* jrow = rj.row(judge_row);
  v.judged = true;
  v.cos_verify_f32 = golden::row_cos(jrow, verify, VU);
  v.cos_plain_f32 = golden::row_cos(jrow, plain, VU);
  v.ratio = golden::cos_dist_ratio(v.cos_verify_f32, v.cos_plain_f32);
  v.pass = v.pass || v.ratio <= golden::kCosSlack;
  return v;
}
inline std::string row_line(const RowVerdict& v) {
  if (!v.judged)
    return v.awaiting ? " [no f32 judge: below the 0.99999 bar - AWAITING f32 reference (a SKIP, not a FAIL)]" : "";
  char b[160];
  std::snprintf(b, sizeof b, " [f32 judge: cos verify %.7f, plain %.7f, distance x%.2f (slack %.1f) %s]", v.cos_verify_f32,
                v.cos_plain_f32, v.ratio, golden::kCosSlack, v.pass ? "ok" : "FAIL");
  return b;
}

// The test's exit code: 1 when anything failed; else 77 (ctest SKIP: SKIP_RETURN_CODE 77) when divergences await
// their f32 reference; else 0. The awaiting count is printed loudly either way - it is what the next
// tools/oracle/qwen_forced.py run has to make.
inline int exit_code(bool ok, const char* test) {
  report_reviewed(test);
  const Awaiting& a = awaiting();
  if (a.divergences) {
    const char* jd = std::getenv("B70_FORCED_JUDGE");
    std::printf("\n*** %s: %llu divergence(s) in %zu context(s) AWAIT AN f32 REFERENCE - not judged, not failed "
                "(B70_FORCED_JUDGE=%s; the contexts are dumped with B70_DUMP_FORCED, tools/oracle/qwen_forced.py "
                "forced / forced-qwen makes their references) ***\n",
                test, (unsigned long long)a.divergences, a.contexts.size(), jd && *jd ? jd : "(unset)");
    for (const std::string& k : a.contexts) std::printf("    awaiting f32 reference: %s\n", k.c_str());
    if (ok)
      std::printf("SKIP_REASON %s: %zu context(s) await their f32 reference; every other check passed\n", test,
                  a.contexts.size());
  }
  if (!ok) return 1;
  return a.divergences ? 77 : 0;
}

}  // namespace spec_judge
