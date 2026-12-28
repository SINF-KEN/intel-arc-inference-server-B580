// 3, 4: Qwen3.8-Flash-Next's MTP head and draft /
// verify / commit on the card - GPU only (labels checkpoint;qwen4exp). The synthetic checkpoints (make_synth.py
// --mtp: 4 real-width layers and the head, its bf16 experts RTN int4 g64 at load) carry it; our export's --layers 18
// when present.
//
//   qwen4exp_mtp_test <checkpoint> <fixture dir> <ids> [m1] [m2] [m3] [cost] [wide] [eight] [seqs]
//                     [layers:N] [int8] [kv8] [ingest] [rows] (kv8: the int8 KV cache; rows: the verify lists' per-row
//                     MoE, the pair against the union-read one)
//
// (no mode: all but seqs). <fixture dir> holds tools/oracle/qwen4exp_mtp_fixture.py's mtp_single.safetensors
// for this checkpoint; without it M1 SKIPs and the rest runs.
//   M1  the head against port (tools/oracle/qwen4exp_mtp.py MtpHead, vLLM's form, the engine-format experts:
//       RTN int4 g64 dequantised): per fixture sample i the engine
//       at pos 1 (one id prefilled), R_0 replaced by the fixture's R_i (write_mtp_R), the pending id t_i, draft(3) -
//       steps at positions 0, 1, 2, steps 1 and 2 on step 0's list - against chain(R_i, [t_i], 3):
//       every step's logits cosine >= 0.9999, its id tie-aware equal (golden_decision; the comparison
//       stops at the first legitimate divergence), the last step's pre-mixer H cosine >= 0.9999;
//       with mtp_single.f32.safetensors beside it (the fixture's --dtype fp32 --R-from: the head in fp32 on the same R
//       and t_i) the reference is the fp32 chain and the bar the bf16 chain's distance from it, as the golden test's
//       baseline: the engine's worst step logits cosine and worst pre-mixer H cosine at least the bf16 chain's, and
//       every engine id within the bf16 chain's largest shift of fp32's top-8 logits (bf16 ulps of the top) below
//       fp32's top (each chain compared up to where its own draft parts from fp32's) - on real weights the head's bf16
//       rounding alone moves a step's logits that far (Qwen4-35B-A3B's RTN export: the bf16 chain at cosine 0.9746
//       against fp32, its top-8 logits shifted up to 31.9 ulps, median 1.0; the engine at 0.9935, its one id apart
//       0.96 ulp below fp32's top);
//   M2  verify rows are decode rows: from S0 (a prompt prefilled - a short one, and 2100 ids so
//       the selection is active) the reference is 4 plain steps (verify(0) + commit(0)); for k = 1..3 the restored S0
//       verifies the true greedy drafts at M = k + 1 and row r is BITWISE step r: logits, route rows, every QSA
//       layer's selection, K / V written at pos + r, the GDN state after commit(r) (the verify writes no
//       per-row state - row r's is the committed state of a verify(k) + commit(r) from S0, against the plain step's
//       after its commit); then commit(k) and 8 more plain ids equal the reference's;
//   M3  greedy lossless: 64 ids by draft / verify / commit at K = 1, 2, 3 (greedy acceptance) equal
//       generate(64) with the head - and with the head off (a second engine): the short and the 2100-id prompts;
//   cost the verify's cost: ms a draft step and a verify at K = 0..3 (median of 16 iterations, interleaved), and per
//       layer the union of experts over the verify rows at K = 3 (read_verify_routes.6's MTP term) -
//       recorded, no bar.
// the verify lists' dense int4 projections and int8 head run gemm_sm at M = 2..4 (runtime::gemv_kind), so
// their rows are not bitwise the M = 1 steps. M2, M3 and cost run twice: the `gemv` arm (the lists
// forced onto gemv / gemv_i8w, CaptureOptions::force_linear - the gates above, BITWISE) and the
// `gemm_sm` arm (the default) under the rules for a context without an f32 judge (none
// exists for the synthetics): N4 - every verify row's logits cosine >= 0.99999 against the plain step's; N6 - the ids
// (a verify row's argmax, the 8 after commit, M3's 64) identical to the plain run's or first differing at a near-tie
// by the golden tie rule (tests/server/greedy_tie.h, widened to ids within 3 bf16 ulps of the top - Qwen4-35B-A3B's
// real weights: its precision spread, set_bars - tie_set; the
// comparison stops there). Routes, selections, K / V and the GDN states are printed (differing rows, cosine), not
// gated: they follow from the rows' last bits. The cost line of each arm is its speed.
//   wide  the 16-row verify list (the gemm_sm arm only; its linears have no gemv rows), from S0 of the short and the
//       2100-id prompts with the plain run's ids g as drafts: W1 every row's logits cosine >= 0.998 against its
//       plain step and its argmax the plain id or a near-tie (whether rows 0..3 are bitwise the 4-row list's is
//       printed: the 16-row MoE's gate||up runs on the matrix engine, the 4-row list's on the scalar chain); W2 no
//       row leaks into an earlier one - with junk drafts past row j the rows 0..j are bitwise the true drafts' rows; W3 a
//       rejected row leaves nothing behind - commit(j) after the junk drafts, then 8 plain ids and the next step's
//       logits bitwise those after commit(j) of the true drafts, and the ids the plain run's (or a near-tie); W4 the
//       cost: a 16-row verify against a plain step, median of 8 interleaved (recorded, no bar).
//   eight the 8-row verify lists (M = 5..8, the DFlash drafter's; here the head's engine captures them,
//       CaptureOptions::eight_rows) by wide's W1..W4 at 8 rows (W2 / W3 at j 0, 3, 4, 6, 7), and W5: each list at
//       M = 5..7 on the true drafts writes rows 0..M - 1 bitwise the 8-row list's.
//   seqs  two requests' state in one engine (Qwen4ExpDesc::seqs 2; the plan's bytes the allocation's): a short and a 2100-id prompt, each prefilled
//       and then 12 iterations of draft / verify / commit at K 0, 1, 2, 3 in turn (greedy acceptance; with the 16-row
//       list every fifth a 16-row verify of junk drafts, commit(0)) - each request run alone, then both again from
//       reset with their prefills and iterations interleaved (select() between every call): every iteration's logits
//       rows, verify ids and route rows, and at the end every QSA layer's K / V rows and every GDN layer's committed
//       state bitwise the request's run alone; then both again from reset IN FLIGHT - each request's prefill and
//       iterations on its own thread (Qwen4ExpEngine::bind), the two at once - bitwise each alone too (the iterations'
//       wall time in flight against the two alone one after the other printed, no bar); then a prefix cache hit beside
//       a decode: request 1's first block saved (save_state / save_kv), and once request 0's prompt is in, request 1
//       restores it and prefills its rest on its thread while request 0 runs its iterations - both bitwise alone.
// Exit 77 (SKIP) when the checkpoint is absent, has no MTP head, or two GPUs are needed.
#include <algorithm>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <set>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "golden_common.h"
#include "golden/forced_judge.h"
#include "server/greedy_tie.h"
#include "qwen4exp_rig.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace {

namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kMaxLen = 8192;
constexpr double kCos = 0.9999;   // the logits rows' cosine bar

double cosine(const float* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return ab / std::sqrt(aa * bb + 1e-300);
}
float bf(uint16_t h) {
  const uint32_t u = uint32_t(h) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
double cosine_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
  std::vector<float> fa(n), fb(n);
  for (size_t i = 0; i < n; ++i) {
    fa[i] = bf(a[i]);
    fb[i] = bf(b[i]);
  }
  return cosine(fa.data(), fb.data(), n);
}

Ids cycle(const Ids& base, size_t n) {
  Ids v(n);
  for (size_t i = 0; i < n; ++i) v[i] = base[i % base.size()];
  return v;
}

// `ingest` (a test flag) fills the prompts one replay per id (Engine::ingest: the plain step with the head's
// KV pass) instead of prefill - for when the prefill is the thing under repair.
// M2 / M3 / cost compare runs filled the same way, so the gates hold either way.
bool g_ingest = false;
template <class E>
void fill(E& e, const Ids& ids) {
  if (g_ingest)
    e.ingest(ids);
  else
    e.prefill(ids);
}

// --- M1 -----------------------------------------------------------------------------------------------------------
// M1 against the fp32 chain `f`, the bf16 chain `b` (same R and t_i) the bar.
struct ChainDist {
  double cos = 1.0, h = 1.0;
  double shift = 0;    // the largest |logit - fp32's| over fp32's top 8, in bf16 ulps of fp32's top
  double id_gap = 0;   // the largest gap of an id taken below fp32's top, the same unit
  uint32_t steps = 0, parted = 0;
};
int run_m1_f32(rq::Qwen4ExpEngine& e, const golden::Golden& b, const golden::Golden& f, const char* norm) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  const uint32_t V = e.vocab(), HN = d.hc_n(), K = 3;
  const uint32_t S = uint32_t(f.dim("R", 2, 0));
  CHECK_EQ(uint32_t(b.dim("R", 2, 0)), S);
  CHECK(std::memcmp(b.bf16("R", size_t(S) * HN), f.bf16("R", size_t(S) * HN), size_t(S) * HN * 2) == 0);
  const uint16_t* R = f.bf16("R", size_t(S) * HN);
  const int32_t* tok = f.i32("tokens", S);
  const float* flg = f.f32("logits", size_t(S) * K * V);
  const int32_t* fids = f.i32("draft", size_t(S) * K);
  const uint16_t* fM = f.bf16("M", size_t(S) * HN);
  const float* blg = b.f32("logits", size_t(S) * K * V);
  const int32_t* bids = b.i32("draft", size_t(S) * K);
  const uint16_t* bM = b.bf16("M", size_t(S) * HN);
  ChainDist de, db;   // the engine's, the bf16 chain's
  // one chain's step against fp32's: logits `q`, id `got`; false once the chain parts from fp32's
  const auto step = [&](ChainDist& d, const float* q, uint32_t got, uint32_t i, uint32_t s) {
    const float* ref = flg + (size_t(i) * K + s) * V;
    d.cos = std::min(d.cos, cosine(q, ref, V));
    ++d.steps;
    std::vector<uint32_t> top(V);
    for (uint32_t v = 0; v < V; ++v) top[v] = v;
    const uint32_t used = e.model().desc.vocab_used;
    std::partial_sort(top.begin(), top.begin() + 8, top.begin() + used, [&](uint32_t a, uint32_t b) { return ref[a] > ref[b]; });
    const double u = golden::bf16_ulp_at(ref[top[0]]);
    for (uint32_t t = 0; t < 8; ++t) d.shift = std::max(d.shift, std::fabs(double(q[top[t]]) - ref[top[t]]) / u);
    d.id_gap = std::max(d.id_gap, (double(ref[top[0]]) - ref[got]) / u);
    if (got == uint32_t(fids[size_t(i) * K + s])) return true;
    ++d.parted;
    return false;
  };
  // one sample's distances into the chain's
  const auto merge = [](ChainDist& d, const ChainDist& p) {
    d.cos = std::min(d.cos, p.cos), d.h = std::min(d.h, p.h), d.shift = std::max(d.shift, p.shift);
    d.id_gap = std::max(d.id_gap, p.id_gap), d.steps += p.steps, d.parted += p.parted;
  };
  std::vector<float> q(V);
  for (uint32_t i = 0; i < S; ++i) {
    ChainDist pe, pb;   // this sample's
    bool same = true;
    for (uint32_t s = 0; s < K && same; ++s)
      same = step(pb, blg + (size_t(i) * K + s) * V, uint32_t(bids[size_t(i) * K + s]), i, s);
    if (same) pb.h = cosine_bf16(bM + size_t(i) * HN, fM + size_t(i) * HN, HN);
    e.reset();
    e.prefill({uint32_t(tok[i])});   // pos 1: the head's step 0 at position 0 on an empty head cache
    e.write_mtp_R(std::vector<uint16_t>(R + size_t(i) * HN, R + size_t(i + 1) * HN));
    e.set_token(uint32_t(tok[i]));
    e.draft(K);
    same = true;
    std::string per_step;   // each step's logits cosine against fp32's
    for (uint32_t s = 0; s < K && same; ++s) {
      e.read_draft_logits_into(q.data(), s);
      char c[24];
      std::snprintf(c, sizeof c, " %.6f", cosine(q.data(), flg + (size_t(i) * K + s) * V, V));
      per_step += c;
      same = step(pe, q.data(), e.draft_ids()[s], i, s);
      if (!d.dense()) {   // the head's routed experts at this step, ascending (a route flip against fp32's)
        std::vector<uint32_t> rt = e.read_draft_routes(s);
        rt.resize(d.top_k);
        std::sort(rt.begin(), rt.end());
        std::string ids;
        for (uint32_t x : rt) ids += " " + std::to_string(x);
        std::printf("  engine sample %u step %u routes%s\n", i, s, ids.c_str());
      }
    }
    if (same) {
      const std::vector<uint16_t> H = e.read_draft_H();
      pe.h = cosine_bf16(H.data(), fM + size_t(i) * HN, HN);
    }
    // a chain stops at its first id apart from fp32's: its later steps and its H are not compared
    std::printf("M1 %s sample %u: engine logits cosine by step%s, H %.6f%s; bf16 chain min %.6f over %u, H %.6f%s\n",
                norm, i, per_step.c_str(), pe.h, pe.parted ? " (parted)" : "", pb.cos, pb.steps, pb.h,
                pb.parted ? " (parted)" : "");
    merge(de, pe), merge(db, pb);
  }
  const bool ok = de.cos >= db.cos && de.h >= db.h && de.id_gap <= db.shift;
  const auto print = [&](const char* who, const ChainDist& d) {
    std::printf("M1 %s against the fp32 chain, %s: %u samples x %u steps (%u compared, %u chains parted): logits cosine "
                "min %.6f, pre-mixer H cosine min %.6f, fp32's top-8 logits shifted up to %.1f bf16 ulps, ids taken up to "
                "%.2f ulps below fp32's top\n", norm, who, S, K, d.steps, d.parted, d.cos, d.h, d.shift, d.id_gap);
  };
  print("engine", de);
  print("bf16 chain", db);
  std::printf("M1 %s: the engine %s the bf16 chain's distance from fp32%s\n", norm, ok ? "within" : "past",
              ok ? " - PASS" : " - FAIL");
  return ok ? 0 : 1;
}

int run_m1(qwen4exp_rig::Rig& rig, const std::string& snap, qwen4exp_rig::Options o, const std::string& fixdir) {
  int bad = 0, ran = 0;
  for (const char* norm : {"single"}) {
    const std::string path = fixdir + "/mtp_" + norm + ".safetensors";
    if (!golden::exists(path)) {
      std::printf("M1 %s: SKIP (no %s: tools/oracle/qwen4exp_mtp_fixture.py, r34.fixture)\n", norm, path.c_str());
      continue;
    }
    o.mtp = true;
    qwen4exp_rig::build(rig, snap, o);
    rq::Qwen4ExpEngine& e = *rig.eng;
    const golden::Golden g(path);
    const std::string fpath = fixdir + "/mtp_" + norm + ".f32.safetensors";
    if (golden::exists(fpath)) {
      bad += run_m1_f32(e, g, golden::Golden(fpath), norm);
      ++ran;
      continue;
    }
    const uint32_t V = e.vocab(), HN = e.model().desc.hc_n(), K = 3;
    const uint32_t S = uint32_t(g.dim("R", 2, 0));
    const uint16_t* R = g.bf16("R", size_t(S) * HN);
    const int32_t* tok = g.i32("tokens", S);
    const float* lg = g.f32("logits", size_t(S) * K * V);
    const int32_t* ids = g.i32("draft", size_t(S) * K);
    const uint16_t* M3 = g.bf16("M", size_t(S) * HN);
    std::vector<float> q(V);
    double worst = 1.0, worst_h = 1.0;
    uint32_t steps = 0, undetermined = 0, diverged = 0;
    for (uint32_t i = 0; i < S; ++i) {
      e.reset();
      e.prefill({uint32_t(tok[i])});   // pos 1: the head's step 0 at position 0 on an empty head cache
      e.write_mtp_R(std::vector<uint16_t>(R + size_t(i) * HN, R + size_t(i + 1) * HN));
      e.set_token(uint32_t(tok[i]));
      e.draft(K);
      bool same = true;
      for (uint32_t s = 0; s < K && same; ++s) {
        e.read_draft_logits_into(q.data(), s);
        const float* ref = lg + (size_t(i) * K + s) * V;
        const double c = cosine(q.data(), ref, V);
        worst = std::min(worst, c);
        const golden::GoldenDecision dec = golden::golden_decision(ref, V, e.model().desc.vocab_used);
        const uint32_t got = e.draft_ids()[s];
        ++steps;
        if (!dec.determined()) ++undetermined;
        if (c < kCos || !dec.contains(got)) {
          std::fprintf(stderr, "M1 %s sample %u step %u: cosine %.6f, engine id %u, reference %d (set of %zu)\n", norm, i,
                       s, c, got, ids[size_t(i) * K + s], dec.set.size());
          ++bad;
        }
        if (got != uint32_t(ids[size_t(i) * K + s])) {   // a tie the reference broke its own way: the chains part
          same = false;
          ++diverged;
        }
      }
      if (same) {
        const std::vector<uint16_t> H = e.read_draft_H();
        const double ch = cosine_bf16(H.data(), M3 + size_t(i) * HN, HN);
        worst_h = std::min(worst_h, ch);
        if (ch < kCos) {
          std::fprintf(stderr, "M1 %s sample %u: the last step's pre-mixer H cosine %.6f\n", norm, i, ch);
          ++bad;
        }
      }
    }
    ++ran;
    std::printf("M1 %s (reuse selection): %u samples x %u steps (%u compared, %u undetermined, %u chains parted on a tie): "
                "logits cosine min %.6f, pre-mixer H cosine min %.6f%s\n", norm, S,
                K, steps, undetermined, diverged, worst, worst_h, bad ? "" : " - PASS");
  }
  if (ran == 0) std::printf("M1: SKIP (no fixture)\n");
  return bad;
}

// --- M2 -----------------------------------------------------------------------------------------------------------
struct StepRef {
  std::vector<float> logits;
  std::vector<uint32_t> routes;                     // [layers][32]
  std::vector<std::vector<uint32_t>> sel;           // per QSA layer
  std::vector<std::vector<uint16_t>> k, v;          // per QSA layer: the row written at pos + r
  std::vector<std::vector<float>> gdn;              // per GDN layer: the committed state after the step
  uint32_t id = 0;
};

StepRef record(rq::Qwen4ExpEngine& e, uint32_t r, uint32_t M, uint32_t n) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  StepRef s;
  std::vector<float> rows(size_t(M) * d.vocab);
  e.read_logits_into(rows.data(), M);
  s.logits.assign(rows.begin() + size_t(r) * d.vocab, rows.begin() + size_t(r + 1) * d.vocab);
  const std::vector<uint32_t> rt = e.read_verify_routes();
  for (uint32_t l = 0; l < d.layers; ++l)
    s.routes.insert(s.routes.end(), rt.begin() + (size_t(l) * M + r) * rq::kRouteWords,
                    rt.begin() + (size_t(l) * M + r + 1) * rq::kRouteWords);
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.is_qsa(l)) {
      s.sel.push_back(e.read_verify_selection(l, r));
      s.k.push_back(e.read_kv(l, n + r, 1, false));
      s.v.push_back(e.read_kv(l, n + r, 1, true));
    }
  }
  s.id = e.verify_ids()[r];
  return s;
}
// every GDN layer's committed state (read_gdn_state replays the rows the last commit left first).
std::vector<std::vector<float>> gdn_states(rq::Qwen4ExpEngine& e) {
  std::vector<std::vector<float>> v;
  for (uint32_t l = 0; l < e.model().desc.layers; ++l)
    if (!e.model().desc.is_qsa(l)) v.push_back(e.read_gdn_state(l));
  return v;
}

std::string first_diff(const StepRef& a, const StepRef& b) {
  if (a.logits != b.logits) return "logits";
  if (a.routes != b.routes) return "route rows";
  if (a.sel != b.sel) return "selections";
  if (a.k != b.k || a.v != b.v) return "K / V";
  if (a.gdn != b.gdn) return "GDN state";
  if (a.id != b.id) return "argmax";
  return "";
}

// the plain row that decided id `p` of the greedy run from `prompt` (p >= 1; prefill, then p plain steps),
// for the tie rule at a divergence. The row's top-1 must be that id (greedy_tie::classify checks it).
greedy_tie::RefStep plain_row(rq::Qwen4ExpEngine& e, const Ids& prompt, size_t p) {
  e.reset();
  fill(e, prompt);
  if (p > 0) e.generate(uint32_t(p));
  const std::vector<float> row = e.read_logits();
  return greedy_tie::ref_step(row.data(), e.model().desc.vocab_used);
}
// N6 under the tie rule: `got` against the plain ids `want`, which are positions first .. of the greedy run from
// `prompt`. Returns the verdict (the plain row read only at a divergence).
greedy_tie::Result tie_verdict(rq::Qwen4ExpEngine& e, const Ids& prompt, size_t first, const Ids& want, const Ids& got) {
  size_t d = 0;
  while (d < want.size() && d < got.size() && want[d] == got[d]) ++d;
  std::vector<greedy_tie::RefStep> steps;
  if (d < want.size() && d < got.size() && first + d > 0) {
    steps.resize(d + 1);
    steps[d] = plain_row(e, prompt, first + d);
  }
  return greedy_tie::classify(want, steps, got);
}
// On our export a verify row may take a plain row's rank-3 id where the top three sit within a few bf16 ulps (up to
// 2.661 ulp below the top: the gemm_sm verify rows' rounding). A divergence passes when the id taken is within
// kTieSetUlps of the
// plain row's top-1; greedy_tie's rule (the runner-up within 1 ulp) is the first case of it.
//
// Qwen4-35B-A3B on real weights takes its bars from its own precision spread instead (its RTN export: the
// bf16 CPU golden against an fp32 card golden on the same weights, tools/oracle/qwen4exp_ref.py): bf16 rounding alone
// moves fp32's top-8 logits of a decision row by up to 28.9 bf16 ulps of the top
// and leaves a decision row's logits at cosine 0.936 - 0.999 (median 0.986 on q4exp_short, 0.988 on
// q4exp_4k). A verify / speculative id within that shift of the plain row's top is as far as the reference's own
// rounding moves it (the 35B's routing flips on last-bit differences - half its expert sets differ
// between bf16 and fp32), and the 16-row list's rows past 2048 positions (the M-row and one-row int4 scores selecting
// apart, as on Flash-Next) are held to the median decision row's cosine.
//
// Qwen3.8-Flash-Next on real weights (our export, --layers 18): the gemm_sm rows part from the M = 1 steps past
// 3 ulps from the state the prompt pass leaves (its hyper-connection up-mix runs on the matrix engine): a last-bit
// rounding carried through near-tie routes. Its ids are held to the golden near-miss bar (kNearMissUlp, 10 ulps)
// and the 16-row rows to cosine 0.997. The synthetics keep the bars above.
struct Bars {
  double tie_ulps = 3.0;    // kTieSetUlps
  double wide_cos = 0.998;  // W1
};
Bars g_bars;
void set_bars(const model::Qwen4ExpDesc& d, const std::string& snapdir) {
  if (golden::exists(snapdir + "/qwen4exp_synth.json")) return;
  if (d.name == "qwen3.8-flash-next") {
    g_bars.tie_ulps = golden::kNearMissUlp;
    g_bars.wide_cos = 0.997;
    std::printf("bars: Qwen3.8-Flash-Next's gemm_sm rows - ids within %.0f bf16 ulps of the top (the golden near-miss "
                "bar), the 16-row list's rows at cosine >= %.3f\n", g_bars.tie_ulps, g_bars.wide_cos);
    return;
  }
  if (d.name != "qwen4-35b-a3b") return;
  g_bars.tie_ulps = 29.0;
  g_bars.wide_cos = 0.986;
  std::printf("bars: Qwen4-35B-A3B's measured bf16-vs-fp32 spread - ids within %.0f bf16 ulps of the top, the 16-row "
              "list's rows at cosine >= %.3f\n", g_bars.tie_ulps, g_bars.wide_cos);
}
bool tie_set(const greedy_tie::Result& r) {
  return r.v != greedy_tie::Verdict::Diverged || (r.cand_rank < 8 && r.cand_gap <= g_bars.tie_ulps);
}
const char* verdict_name(const greedy_tie::Result& r) {
  return r.v == greedy_tie::Verdict::Same ? "identical"
         : r.v == greedy_tie::Verdict::Tie ? "a near-tie"
         : tie_set(r)                      ? "within the tie set (bars)"
                                           : "DIVERGED";
}
double cos_u16(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b) {
  return a.size() == b.size() && !a.empty() ? cosine_bf16(a.data(), b.data(), a.size()) : 0.0;
}

// `bitwise`: the gemv arm (the earlier gate); else the gemm_sm arm's N4 / N6 (the header).
int run_m2(rq::Qwen4ExpEngine& e, const Ids& base, bool bitwise) {
  int bad = 0;
  const char* arm = bitwise ? "gemv" : "gemm_sm";
  for (const size_t len : {size_t(120), size_t(2100)}) {
    const Ids prompt = cycle(base, len);
    e.reset();
    fill(e, prompt);
    const uint32_t n = e.pos();
    std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(n));
    e.save_state(st.data());
    e.save_kv(0, n, kv.data());
    Ids g{e.pending()};
    // the reference: plain steps (verify(0) + commit(0)) from S0
    std::vector<StepRef> ref;
    for (uint32_t r = 0; r < rq::kVerifyRows; ++r) {
      e.verify(0);
      ref.push_back(record(e, 0, 1, n + r));
      g.push_back(ref.back().id);
      e.commit(0, ref.back().id);
      ref.back().gdn = gdn_states(e);
    }
    // the greedy sequence from S0: g[0..3] stepped above, then generate's ids (its first is g[4], the pending one)
    Ids full(g.begin(), g.begin() + rq::kVerifyRows);
    const Ids cont = e.generate(8);
    full.insert(full.end(), cont.begin(), cont.end());
    for (uint32_t k = 1; k <= rq::kMaxDraft; ++k) {
      const auto from_s0 = [&] {
        e.reset();
        e.load_kv(0, n, kv.data());
        e.load_state(st.data(), n);
        e.set_token(g[0]);
        for (uint32_t i = 0; i < k; ++i) e.set_draft_input(i, g[1 + i]);
        e.verify(k);
      };
      // row r's GDN state: the committed state after verify(k) + commit(r) from S0 (no per-row state)
      std::vector<std::vector<std::vector<float>>> row_gdn;
      for (uint32_t r = 0; r <= k; ++r) {
        from_s0();
        e.commit(r, g[r + 1]);
        row_gdn.push_back(gdn_states(e));
      }
      from_s0();
      for (uint32_t r = 0; r <= k; ++r) {
        StepRef got = record(e, r, k + 1, n);
        got.gdn = row_gdn[r];
        if (bitwise) {
          const std::string diff = first_diff(got, ref[r]);
          if (!diff.empty()) {
            std::fprintf(stderr, "M2 prompt %zu, k %u: row %u differs from the plain step %u at %s\n", len, k, r, r,
                         diff.c_str());
            ++bad;
          }
          continue;
        }
        // N4: the row's logits against the plain step's; N6: its argmax (the tie rule on the plain row)
        const double c = cosine(got.logits.data(), ref[r].logits.data(), got.logits.size());
        const greedy_tie::RefStep rs = greedy_tie::ref_step(ref[r].logits.data(), e.model().desc.vocab_used);
        const greedy_tie::Result tv = greedy_tie::classify({ref[r].id}, {rs}, {got.id});
        size_t route_rows = 0;
        for (size_t i = 0; i < got.routes.size(); i += rq::kRouteWords)
          route_rows += !std::equal(got.routes.begin() + i, got.routes.begin() + i + rq::kRouteWords, ref[r].routes.begin() + i);
        size_t sel = 0;
        for (size_t i = 0; i < got.sel.size(); ++i) sel += got.sel[i] != ref[r].sel[i];
        double kv = 1, gdn = 1;
        for (size_t i = 0; i < got.k.size(); ++i) kv = std::min({kv, cos_u16(got.k[i], ref[r].k[i]), cos_u16(got.v[i], ref[r].v[i])});
        for (size_t i = 0; i < got.gdn.size(); ++i)
          gdn = std::min(gdn, cosine(got.gdn[i].data(), ref[r].gdn[i].data(), got.gdn[i].size()));
        const bool ok = c >= 0.99999 && tie_set(tv);
        std::printf("M2 gemm_sm prompt %zu, k %u, row %u: logits cosine %.7f (N4 >= 0.99999), id %s; route rows "
                    "differing %zu, selections differing %zu, K / V cosine %.7f, GDN state cosine %.7f%s\n", len, k, r, c,
                    verdict_name(tv), route_rows, sel, kv, gdn, ok ? "" : " - FAIL");
        bad += !ok;
      }
      e.commit(k, g[k + 1]);
      // after commit(k) pos is n + k + 1 and the pending id g[k + 1]: generate's 8 ids are full[k + 1 .. k + 9)
      const Ids after = e.generate(8);
      const Ids want(full.begin() + k + 1, full.begin() + k + 9);
      if (bitwise) {
        if (after != want) {
          std::fprintf(stderr, "M2 prompt %zu, k %u: the ids after commit(%u) are not the plain run's\n", len, k, k);
          ++bad;
        }
      } else if (after != want) {
        const greedy_tie::Result tv = tie_verdict(e, prompt, k + 1, want, after);
        std::printf("M2 gemm_sm prompt %zu, k %u: the 8 ids after commit(%u) first differ from the plain run's at %zu: "
                    "%s (margin %.3f ulp, rank %u)\n", len, k, k, tv.at, verdict_name(tv), tv.margin_ulps, tv.cand_rank);
        bad += !tie_set(tv);
      }
    }
    std::printf("M2 [%s] prompt of %zu ids (pos %u): verify rows at M = 2, 3, 4 %s\n", arm, len, n,
                bitwise ? (bad ? "DIFFER from M = 1's steps (logits, routes, selections, K / V, GDN states, ids)"
                               : "bitwise M = 1's steps (logits, routes, selections, K / V, GDN states, ids)")
                        : (bad ? "FAIL the f32 judge (lines above)" : "pass the f32 judge (lines above)"));
  }
  return bad;
}

// --- M3 -----------------------------------------------------------------------------------------------------------
// greedy loop: draft k, verify, accept the drafts while they equal the verify's argmax, commit.
Ids speculative(rq::Qwen4ExpEngine& e, uint32_t K, uint32_t n, uint64_t* drafted = nullptr, uint64_t* accepted = nullptr) {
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
    if (drafted) *drafted += k;
    if (accepted) *accepted += j;
    e.commit(j, v[j]);
  }
  out.resize(n);
  return out;
}

int run_m3(qwen4exp_rig::Rig& rig, const std::string& snap, qwen4exp_rig::Options o, const Ids& base) {
  int bad = 0;
  const bool bitwise = o.force_linear == runtime::LinearForce::Gemv;
  const char* arm = bitwise ? "gemv" : "gemm_sm";
  std::vector<Ids> plain;
  o.mtp = false;
  qwen4exp_rig::build(rig, snap, o);
  for (const size_t len : {size_t(120), size_t(2100)}) {
    rig.eng->reset();
    fill(*rig.eng, cycle(base, len));
    plain.push_back(rig.eng->generate(64));
  }
  o.mtp = true;
  qwen4exp_rig::build(rig, snap, o);
  rq::Qwen4ExpEngine& e = *rig.eng;
  size_t pi = 0;
  for (const size_t len : {size_t(120), size_t(2100)}) {
    const Ids prompt = cycle(base, len);
    e.reset();
    fill(e, prompt);
    const Ids with_head = e.generate(64);
    // the first ids of both runs, every arm: which engine leaves the other arm's ids (the dense head's M3 gemm_sm miss)
    std::printf("M3 [%s] prompt %zu: first ids plain %u %u %u %u, with the head %u %u %u %u\n", arm, len, plain[pi][0],
                plain[pi][1], plain[pi][2], plain[pi][3], with_head[0], with_head[1], with_head[2], with_head[3]);
    if (with_head != plain[pi]) {
      std::fprintf(stderr, "M3 prompt %zu: generate() with the head is not the plain engine's\n", len);
      ++bad;
    }
    for (uint32_t K = 1; K <= rq::kMaxDraft; ++K) {
      e.reset();
      fill(e, prompt);
      uint64_t dr = 0, ac = 0;
      const Ids got = speculative(e, K, 64, &dr, &ac);
      std::string how = got == plain[pi] ? "bitwise" : "DIFFER from";
      bool ok = got == plain[pi];
      if (!ok && !bitwise) {   // N6 under the tie rule (no f32 judge for the synthetics)
        const greedy_tie::Result tv = tie_verdict(e, prompt, 0, plain[pi], got);
        ok = tie_set(tv);
        char b[192];
        std::snprintf(b, sizeof b, "first differ at %zu from (%s, margin %.3f ulp, rank %u, %.3f ulp below the top)",
                      tv.at, verdict_name(tv), tv.margin_ulps, tv.cand_rank, tv.cand_gap);
        how = b;
      }
      bad += ok ? 0 : 1;
      std::printf("M3 [%s] prompt %zu, K %u: 64 ids %s the plain run (drafts accepted %llu / %llu - a truncated or "
                  "synthetic model's acceptance means nothing, the real checkpoint measures it)\n", arm, len, K, how.c_str(),
                  (unsigned long long)ac, (unsigned long long)dr);
    }
    ++pi;
  }
  return bad;
}

// --- two requests in one engine ----------------------------------------------------------------------------------
struct SeqRun {
  std::vector<float> logits;
  Ids ids;
  std::vector<uint32_t> routes;
  std::vector<std::vector<uint16_t>> kv;   // per QSA layer: K then V rows [0, pos)
  std::vector<std::vector<float>> gdn;
};

// iteration i of request `run`: K i % 4 (every fifth a 16-row verify of junk drafts where the list is built)
void seq_iteration(rq::Qwen4ExpEngine& e, uint32_t i, SeqRun& run) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  const bool wide = e.wide_built() && i % 5 == 4 && e.max_wide_k() != 0;
  const uint32_t k = wide ? rq::kWideK : std::min(i % 4, e.max_verify_k());
  if (wide)
    for (uint32_t r = 0; r < k; ++r) e.set_draft_input(r, e.pending());
  else if (k > 0)
    e.draft(k);
  e.verify(k);
  const uint32_t* v = e.verify_ids();
  uint32_t j = 0;
  while (!wide && j < k && e.draft_ids()[j] == v[j]) ++j;
  std::vector<float> rows(size_t(k + 1) * d.vocab);
  e.read_logits_into(rows.data(), k + 1);
  run.logits.insert(run.logits.end(), rows.begin(), rows.end());
  run.ids.insert(run.ids.end(), v, v + k + 1);
  const std::vector<uint32_t> rt = e.read_verify_routes();
  run.routes.insert(run.routes.end(), rt.begin(), rt.end());
  e.commit(j, v[j]);
}

void seq_finish(rq::Qwen4ExpEngine& e, SeqRun& run) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) {
      std::vector<uint16_t> kv = e.read_kv(l, 0, e.pos(), false);
      const std::vector<uint16_t> v = e.read_kv(l, 0, e.pos(), true);
      kv.insert(kv.end(), v.begin(), v.end());
      run.kv.push_back(std::move(kv));
    }
  run.gdn = gdn_states(e);
  run.ids.push_back(e.pending());
}

int run_seqs(rq::Qwen4ExpEngine& e, const Ids& base) {
  constexpr uint32_t kIters = 12;
  int bad = 0;
  const std::vector<rq::DevicePlan> plan = rq::plan(e.model().desc, e.model().placement, e.max_len(), false, true);
  e.build_rows();   // the shared rows' stage the plan counts (b70-serve builds it)
  CHECK(e.rows_built());
  {
    const runtime::MemoryComponents m = e.memory_use();
    std::printf("seqs: kv %zu / plan %zu, decode state %zu / %zu\n", m.kv, plan[0].kv, m.decode_state,
                plan[0].decode_state);
    if (m.kv != plan[0].kv || m.decode_state != plan[0].decode_state) {
      std::fprintf(stderr, "seqs: the allocation is not its plan\n");
      ++bad;
    }
  }
  const Ids p0 = cycle(base, 120);
  const Ids p1 = cycle(Ids(base.rbegin(), base.rend()), 2100);
  const Ids* prompt[2] = {&p0, &p1};
  SeqRun alone[2], both[2];
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    e.reset();
    fill(e, *prompt[r]);
    for (uint32_t i = 0; i < kIters; ++i) seq_iteration(e, i, alone[r]);
    seq_finish(e, alone[r]);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    e.reset();
  }
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    fill(e, *prompt[r]);
  }
  for (uint32_t i = 0; i < kIters; ++i)
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      seq_iteration(e, i, both[r]);
    }
  // in flight: each request on its own thread
  SeqRun flight[2];
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    e.reset();
  }
  using Clock = std::chrono::steady_clock;
  Clock::time_point t0;
  {
    std::exception_ptr err[2];
    std::vector<std::thread> th;
    std::barrier filled(2, [&]() noexcept { t0 = Clock::now(); });   // both prompts in: the iterations timed
    for (uint32_t r = 0; r < 2; ++r)
      th.emplace_back([&, r] {
        try {
          e.bind(r);
          fill(e, *prompt[r]);
          filled.arrive_and_wait();
          for (uint32_t i = 0; i < kIters; ++i) seq_iteration(e, i, flight[r]);
          seq_finish(e, flight[r]);
        } catch (...) {
          err[r] = std::current_exception();
          filled.arrive_and_drop();
        }
      });
    for (std::thread& t : th) t.join();
    for (const std::exception_ptr& x : err)
      if (x) std::rethrow_exception(x);
  }
  const double flight_ms = std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  double serial_ms = 0;
  for (uint32_t r = 0; r < 2; ++r) {   // the two alone again, their iterations timed
    e.select(r);
    e.reset();
    SeqRun again;
    fill(e, *prompt[r]);
    const Clock::time_point t1 = Clock::now();
    for (uint32_t i = 0; i < kIters; ++i) seq_iteration(e, i, again);
    serial_ms += std::chrono::duration<double, std::milli>(Clock::now() - t1).count();
    seq_finish(e, again);
  }
  std::printf("seqs: the iterations of the two in flight %.1f ms, one after the other %.1f ms (x%.2f)\n", flight_ms,
              serial_ms, serial_ms / flight_ms);
  // a prefix cache hit for request 1 while request 0 decodes: request 1's first block saved; then, once request 0's
  // prompt is in, request 1 restores it and prefills the rest on its thread while request 0 runs its iterations on its
  // own - each bitwise itself alone (the restored run the cold one)
  SeqRun hit[2];
  {
    const uint32_t at = rq::Qwen4ExpEngine::kBlock;
    e.select(1);
    e.reset();
    fill(e, Ids(p1.begin(), p1.begin() + at));
    std::vector<uint8_t> st(e.state_bytes()), kv(e.kv_bytes(at));
    e.save_state(st.data());
    e.save_kv(0, at, kv.data());
    for (uint32_t r = 0; r < 2; ++r) {
      e.select(r);
      e.reset();
    }
    std::exception_ptr err[2];
    std::barrier filled(2);
    std::thread th0([&] {
      try {
        e.bind(0);
        fill(e, p0);
        filled.arrive_and_wait();
        for (uint32_t i = 0; i < kIters; ++i) seq_iteration(e, i, hit[0]);
        seq_finish(e, hit[0]);
      } catch (...) {
        err[0] = std::current_exception();
        filled.arrive_and_drop();
      }
    });
    std::thread th1([&] {
      try {
        e.bind(1);
        filled.arrive_and_wait();
        e.load_kv(0, at, kv.data());
        e.load_state(st.data(), at);
        fill(e, Ids(p1.begin() + at, p1.end()));
        for (uint32_t i = 0; i < kIters; ++i) seq_iteration(e, i, hit[1]);
        seq_finish(e, hit[1]);
      } catch (...) {
        err[1] = std::current_exception();
        filled.arrive_and_drop();
      }
    });
    th0.join();
    th1.join();
    for (const std::exception_ptr& x : err)
      if (x) std::rethrow_exception(x);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    e.select(r);
    seq_finish(e, both[r]);
    const char* what = both[r].logits != alone[r].logits ? "logits"
                       : both[r].ids != alone[r].ids     ? "ids"
                       : both[r].routes != alone[r].routes ? "route rows"
                       : both[r].kv != alone[r].kv       ? "K / V"
                       : both[r].gdn != alone[r].gdn     ? "GDN state"
                                                         : nullptr;
    std::printf("seqs: request %u (prompt %zu, %zu ids out) beside the other %s\n", r, prompt[r]->size(),
                alone[r].ids.size(), what ? "DIFFERS from itself alone" : "bitwise itself alone");
    if (what) {
      std::fprintf(stderr, "seqs: request %u: %s differ\n", r, what);
      ++bad;
    }
    const SeqRun& f = flight[r];
    const char* fw = f.logits != alone[r].logits ? "logits"
                     : f.ids != alone[r].ids     ? "ids"
                     : f.routes != alone[r].routes ? "route rows"
                     : f.kv != alone[r].kv       ? "K / V"
                     : f.gdn != alone[r].gdn     ? "GDN state"
                                                 : nullptr;
    std::printf("seqs: request %u in flight beside the other %s\n", r, fw ? "DIFFERS from itself alone" : "bitwise itself alone");
    if (fw) {
      std::fprintf(stderr, "seqs: request %u in flight: %s differ\n", r, fw);
      ++bad;
    }
    const SeqRun& h = hit[r];
    const char* hw = h.logits != alone[r].logits ? "logits"
                     : h.ids != alone[r].ids     ? "ids"
                     : h.routes != alone[r].routes ? "route rows"
                     : h.kv != alone[r].kv       ? "K / V"
                     : h.gdn != alone[r].gdn     ? "GDN state"
                                                 : nullptr;
    std::printf("seqs: request %u %s %s\n", r, r ? "restored from a snapshot while the other decodes"
                                                 : "decoding while the other restores and prefills",
                hw ? "DIFFERS from itself alone" : "bitwise itself alone");
    if (hw) {
      std::fprintf(stderr, "seqs: request %u beside the other's restore: %s differ\n", r, hw);
      ++bad;
    }
  }
  e.select(0);
  std::printf("seqs %s\n", bad ? "FAILED" : "OK");
  return bad;
}

// --- the verify's cost --------------------------------------------------------------------------------------------
// W = 16: the 16-row list; W = 8: the 8-row lists ("eight").
int run_wide(rq::Qwen4ExpEngine& e, const Ids& base, uint32_t W = rq::kWideRows) {
  const char* name = W == rq::kWideRows ? "wide" : "eight";
  if (W == rq::kWideRows ? !e.wide_built() : !e.eight_built()) {
    std::printf("%s: SKIP (the %u-row list's binaries are not built: B70_VERIFY_M8=ON)\n", name, W);
    return 0;
  }
  const model::Qwen4ExpDesc& d = e.model().desc;
  const uint32_t K = W - 1, V = d.vocab;
  int bad = 0;
  std::printf("%s: the %u-row list %zu launches\n", name, W,
              W == rq::kWideRows ? e.wide_list_launches() : e.verify_list_launches(W));
  for (const size_t len : {size_t(120), size_t(2100)}) {
    const Ids prompt = cycle(base, len);
    e.reset();
    fill(e, prompt);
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
        e.set_draft_input(i, junk_after >= 0 && int(i) >= junk_after ? (g[1 + i] + 7919u) % d.vocab_used : g[1 + i]);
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
    double worst = 1.0;
    uint32_t ties = 0, diverged = 0;
    for (uint32_t r = 0; r < W; ++r) {
      worst = std::min(worst, cosine(wide.data() + size_t(r) * V, ref[r].data(), V));
      const greedy_tie::RefStep rs = greedy_tie::ref_step(ref[r].data(), d.vocab_used);
      const greedy_tie::Result tv = greedy_tie::classify({g[r + 1]}, {rs}, {wide_ids[r]});
      ties += tv.v == greedy_tie::Verdict::Tie;
      diverged += !tie_set(tv);
    }
    // >= 0.998: past 2048 positions the M-row and one-row
    // queries' int4 scores select apart (0.99825 at 16 rows and 0.99861 at 8 rows at position 2100, 1.0 at 120).
    const bool w1 = worst >= g_bars.wide_cos && diverged == 0;
    std::printf("W1 prompt %zu (pos %u): rows 0..3 %s the 4-row list's; %u rows' logits worst cosine %.7f against "
                "the plain steps (>= %.3f), argmax %u near-tie(s), %u diverged%s\n", len, n,
                same4 ? "bitwise" : "NOT bitwise", W, worst, g_bars.wide_cos, ties, diverged, w1 ? "" : " - FAIL");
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
        if (!w2) std::printf("W2 prompt %zu, j %u: rows 0..%u differ with junk drafts past row %u - FAIL\n", len, j, j, j);
        bad += !w2;
      }
      const auto clean = after_commit(j, -1);
      const bool w3 = j == K || after_commit(j, int(j)) == clean;
      const Ids want(full.begin() + j + 1, full.begin() + j + 9);
      bool ok = w3;
      if (clean.first != want) {
        const greedy_tie::Result tv = tie_verdict(e, prompt, j + 1, want, clean.first);
        std::printf("W3 prompt %zu, j %u: the 8 ids after commit first differ from the plain run's at %zu: %s\n", len, j,
                    tv.at, verdict_name(tv));
        ok = ok && tie_set(tv);
      }
      std::printf("W2/W3 prompt %zu, commit(%u): rejected rows %s%s\n", len, j,
                  w3 ? "leave nothing (ids and the next logits bitwise)" : "LEAK into the state", ok ? "" : " - FAIL");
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
      std::printf("W5 prompt %zu: the %u-row list's rows %s the 8-row list's%s\n", len, M,
                  w5 ? "bitwise" : "NOT bitwise", w5 ? "" : " - FAIL");
      bad += !w5;
    }
  }
  // W4
  e.reset();
  fill(e, cycle(base, 2100));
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
  std::printf("W4 cost (%u layers, pos ~%u): plain step %.3f ms, %u-row verify %.3f ms (x%.2f)\n",
              d.layers, e.pos(), plain[4], W, wide[4], wide[4] / plain[4]);
  std::printf("%s %s\n", name, bad ? "FAILED" : "OK");
  return bad;
}

void run_cost(rq::Qwen4ExpEngine& e, const Ids& base, const char* arm) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  e.reset();
  fill(e, cycle(base, 2100));
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point a) { return std::chrono::duration<double, std::milli>(Clock::now() - a).count(); };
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
  const auto median = [](std::vector<double> x) {
    std::sort(x.begin(), x.end());
    return x.empty() ? 0.0 : x[x.size() / 2];
  };
  std::printf("cost [%s] (%u layers, flash attention): verify M = 1 %.3f ms", arm, d.layers,
              median(v[0]));
  for (uint32_t k = 1; k <= rq::kMaxDraft; ++k)
    std::printf(", M = %u %.3f ms (x%.2f)", k + 1, median(v[k]), median(v[k]) / median(v[0]));
  std::printf("; a draft step %.3f ms (step 0 selects)\n", median(dr[1]));
  std::printf("cost: launches - verify M = 1..4: %zu %zu %zu %zu, draft steps %zu %zu %zu, plain %zu\n",
              e.verify_list_launches(1), e.verify_list_launches(2), e.verify_list_launches(3), e.verify_list_launches(4),
              e.draft_list_launches(0), e.draft_list_launches(1), e.draft_list_launches(2), e.launches());
  // the per-layer union of experts over the 4 verify rows (the MTP term)
  e.set_draft_input(0, e.pending());
  e.set_draft_input(1, e.pending());
  e.set_draft_input(2, e.pending());
  e.verify(rq::kMaxDraft);
  const std::vector<uint32_t> rt = e.read_verify_routes();
  e.commit(0, e.verify_ids()[0]);
  const uint32_t M = rq::kVerifyRows;
  std::printf("cost: experts a layer over the %u verify rows (union of 10 each; the shared expert apart):", M);
  double sum = 0;
  for (uint32_t l = 0; l < d.layers; ++l) {
    std::set<uint32_t> u;
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t s = 0; s < d.top_k; ++s) u.insert(rt[(size_t(l) * M + r) * rq::kRouteWords + s]);
    sum += double(u.size());
    std::printf(" L%u %zu", l, u.size());
  }
  std::printf("; mean %.2f (10 = every row the same experts, 40 = all distinct)\n", sum / d.layers);
}

}  // namespace

int main(int argc, char** argv) {
  std::string why;
  const std::string snapdir = qwen4exp_rig::qwen4exp_snapshot(argc > 1 ? argv[1] : "", &why);
  if (snapdir.empty()) {
    std::printf("SKIP: no Qwen3.8-Flash-Next checkpoint at '%s' (%s)\n", argc > 1 ? argv[1] : "", why.c_str());
    return 77;
  }
  const std::string fixdir = argc > 2 ? argv[2] : "";
  qwen4exp_rig::Options o;
  o.max_len = kMaxLen;
  bool m1 = false, m2 = false, m3 = false, cost = false, wide = false, eight = false, seqs = false, auto_only = false;
  for (int i = 4; i < argc; ++i) {
    const std::string x = argv[i];
    if (x == "m1") m1 = true;
    else if (x == "m2") m2 = true;
    else if (x == "m3") m3 = true;
    else if (x == "cost") cost = true;
    else if (x == "wide") wide = true;
    else if (x == "eight") eight = true;
    else if (x == "seqs") seqs = true;
    else if (x == "arm:auto") auto_only = true;   // the default (gemm_sm) arm alone: its engines the process's first
    else if (x.rfind("layers:", 0) == 0) {
      o.layers = uint32_t(std::strtoul(x.c_str() + 7, nullptr, 10));
    } else if (x == "int8") {
      o.int8_head = true;
    } else if (x == "kv8") {
      o.kv8 = true;
    } else if (x == "ingest") {
      g_ingest = true;
    } else if (x == "rows") {
      o.per_row_moe = true;
    } else {
      std::fprintf(stderr, "qwen4exp_mtp_test: unknown flag %s (m1 m2 m3 cost wide eight seqs arm:auto "
                   "layers:N int8 kv8 ingest rows)\n", x.c_str());
      return 2;
    }
  }
  if (!m1 && !m2 && !m3 && !cost && !wide && !eight && !seqs) m1 = m2 = m3 = cost = wide = eight = true;
  const model::Qwen4ExpDesc pre = loader::qwen4exp_checkpoint_desc(snapdir, o.layers);
  set_bars(pre, snapdir);
  const Ids base = qwen4exp_rig::read_ids(argc > 3 ? argv[3] : "", pre.vocab);
  CHECK(!base.empty());
  qwen4exp_rig::Rig rig;
  int bad = 0;
  try {
    if (m1) bad += run_m1(rig, snapdir, o, fixdir);
    // the gemv arm (the earlier binding, bitwise gates) then the gemm_sm arm (the default)
    for (const runtime::LinearForce arm : {runtime::LinearForce::Gemv, runtime::LinearForce::Auto}) {
      if (auto_only && arm == runtime::LinearForce::Gemv) continue;
      o.force_linear = arm;
      const bool bitwise = arm == runtime::LinearForce::Gemv;
      if ((m2 || cost || wide || eight) && !((wide || eight) && !m2 && !cost && bitwise)) {
        o.mtp = true;
        o.eight_rows = eight && !bitwise;
        qwen4exp_rig::build(rig, snapdir, o);
        std::printf("engine [%s]: %u layers, the head (%s norm, %s selection); verify launches M = 1..4: "
                    "%zu %zu %zu %zu; draft steps %zu / %zu\n", bitwise ? "gemv" : "gemm_sm", rig.eng->model().desc.layers,
                    "single", "reuse",
                    rig.eng->verify_list_launches(1), rig.eng->verify_list_launches(2), rig.eng->verify_list_launches(3),
                    rig.eng->verify_list_launches(4), rig.eng->draft_list_launches(0), rig.eng->draft_list_launches(1));
        if (m2) bad += run_m2(*rig.eng, base, bitwise);
        if (cost) run_cost(*rig.eng, base, bitwise ? "gemv" : "gemm_sm");
        if (wide && !bitwise) bad += run_wide(*rig.eng, base);
        if (eight && !bitwise) bad += run_wide(*rig.eng, base, rq::kDfRows);
      }
      if (m3) bad += run_m3(rig, snapdir, o, base);
    }
    if (seqs) {   // the default binding (gemm_sm), two requests' state
      o.force_linear = runtime::LinearForce::Auto;
      o.mtp = true;
      o.seqs = 2;
      qwen4exp_rig::build(rig, snapdir, o);
      bad += run_seqs(*rig.eng, base);
      o.seqs = 1;
    }
  } catch (const std::exception& ex) {
    const std::string w = ex.what();
    if (w.find("mtp") != std::string::npos && w.find("load") != std::string::npos) {
      std::printf("SKIP: %s\n", w.c_str());
      return 77;
    }
    throw;
  }
  std::printf("qwen4exp_mtp_test %s\n", bad == 0 ? "OK" : "FAILED");
  return bad == 0 ? 0 : 1;
}
