// Qwen3.8-Flash-Next's several requests on the KV page pool (GPU only; label checkpoint;qwen4exp; SKIP 77 without the
// checkpoint, and under tp with one GPU):
//   qwen4exp_pool_test <checkpoint> <ids> one|tp [kv8] [seqs:N] [pass|rows|rows-cost [ssd]]
// on one card or two cards' tp, with the MTP head, N requests (default 4) on the pool. A
// request's run (its trace): a prompt fed in pieces (prefill calls of kBlock ids, so pieces of several requests
// interleave page by page), then 12 greedy MTP iterations at K 3 (draft, verify, accept, commit), recording every id
// and the logits after each commit. The one-request engine (desc.seqs 1, contiguous KV) gives each prompt's trace
// alone; then the pool engine:
//   P1 a lone request on the pool (request 0, then the last request) is bitwise its trace on the one-request engine;
//      one card: every layer's persistent bytes too (read_layer_state, the KV through its page table);
//   P2 the page tables: after every pool call (each prompt piece, each iteration, each reset) every request's table as
//      the card (tp: each card) holds it equals the host pool's; the pages free plus those held are the pool's;
//   P3 N requests interleaved piece by piece and iteration by iteration (their pages scattered over the pool): each
//      bitwise itself alone;
//   P4 the pages given back: after every request's reset all pages are free, and the interleaved run again (now over
//      pages other requests wrote and gave back) is bitwise the first;
//   P5 a snapshot taken from one request (its first block: state and KV) restored into another (other pages) and its
//      prompt continued: bitwise the first request's trace alone;
//   P6 memory_use is the plan's (one card: plan, tp: tp_plan): the pool once, every request's own state, scratch
//      (tp: and crossings), and on one card the shared rows' stage (build_rows).
// Both engines load the same expert tier, 8 of each layer's 512 experts resident and the rest read from host memory
// (more than the prompt scratch lends on the 4-layer synthetic), so
// the pool engine lends each idle request's own buffers to the tier (Q4LendState::add_request): every request above
// starts on buffers it took back from the tier and zeroed, and its ids are held to its run alone.
//   P7 every request on its own thread (bind: b70-serve's form - tp's turns a step at a time), its
//      prompt in pieces and its iterations: each bitwise itself alone, and every page free after the resets.
//   P8 a request's iteration held across another's calls (b70-serve's lone round, its commit deferred to the request's
//      next call): request 0 drafts and verifies, the last request's prompt and its last id through the split-last
//      replay (a one-row verify), then request 0 commits and goes on - bitwise itself alone (its commit's inputs, the
//      pending GDN rows and the head's hidden rows, are its own).
// With `pass`: several requests' prompt pieces in one pass (Qwen4ExpEngine::prefill_runs or
// Qwen4ExpTpEngine::prefill_runs, a 4096-row scratch), each ending piece's head after it (prefill_head),
// then the requests' iterations - each request against its trace alone on the one-request engine at the same cuts
// (prefill of each piece), every piece's rows and the pass's on the same side of the small GEMM's 1024 rows:
//   B1 a lone request's pieces of 1536 ids a pass each: bitwise prefill() (tp: it is prefill());
//   B2 two requests' pieces of 1536 ids into passes of 3072 rows, and three requests' of 1280 into 3840: each bitwise
//      itself alone (B4: the others' different prompts leave its pages and state alone);
//   B3 every request's pieces of 128 ids into passes of up to 512 rows: each bitwise itself alone;
//   tp: B6 up to four requests' 2048 ids into two passes of 4096 rows (two in flight), and B7
//      two requests' 2560 ids into 4096 + 1024 rows - the second's run split over both passes, alone cut the same
//      way (1536, then 1024): each bitwise itself alone.
//   B8 a run with a snapshot point inside it (PrefillRunIn::snap: the run in two parts, the state between them copied
//      into its shadow) against the same ids cut there into two calls: its state at the point (save_state under
//      snap_view) and both requests' traces bitwise - 200 ids at 192 and 2100 at 2048 beside a second request of 300
//      ids, and on tp the second request first with 2048 ids (the point at the second pass's start) and 2900 (inside
//      it), and with 2972 ids before 1500 at 1024 (the run also split to fit its pass after the point, at 1088); and
//      each run alone (one card: one pass; tp: two prefill() calls cut there inside one prefill_runs), 200 at 192, 2100
//      at 2048 and 3272 at 3264.
// With `rows` (one card): the requests' prompts in pieces as above, then each iteration's verifies in one list
// (each request's own draft chain; verify_rows: one verify over every request's 4 rows; each commits):
//   V1 two requests, V2 every request (up to 4: 16 rows): each bitwise itself alone - its ids, its logits after each
//      commit and every layer's state.
//   D1, D2 the same with each draft step one list over the requests (draft_rows: lossless, not bitwise the request's
//      own drafts): each request's ids the same as alone over the ids both hold, and over the requests no fewer ids
//      (the drafts accepted at least as often).
// With `rows-cost` (one card, the expert tier as loaded, no check): after N prompts of 2048 ids, the median of 8 of
// each request's verify(3) one after another against one verify_rows over all of them, ms. `ssd`: the PLE table's
// rows read from the drive (--n-gram-location ssd, what b70-serve runs) in place of pinned in host memory.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <map>
#include <set>
#include <span>
#include <memory>
#include <type_traits>
#include <string>
#include <thread>
#include <vector>

#include "check.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"
#include "runtime/refuse_launch.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;

constexpr uint32_t kIters = 12, kK = 3, kPiece = rq::Qwen4ExpEngine::kBlock;

struct Trace {
  Ids ids;
  std::vector<std::vector<float>> logits;   // after each commit
  std::vector<std::vector<uint8_t>> layers; // one card: every layer's persistent bytes at the end
  bool operator==(const Trace& o) const { return ids == o.ids && logits == o.logits && layers == o.layers; }
};
const char* first_difference(const Trace& a, const Trace& b) {
  return a.ids != b.ids ? "ids" : a.logits != b.logits ? "logits" : a.layers != b.layers ? "layer state" : nullptr;
}

// The pieces of a prompt: `cut` ids each, the last shorter.
std::vector<Ids> pieces(const Ids& p, size_t cut = kPiece) {
  std::vector<Ids> out;
  for (size_t i = 0; i < p.size(); i += cut) out.emplace_back(p.begin() + i, p.begin() + std::min(p.size(), i + cut));
  return out;
}

template <class E>
uint32_t cards_of(E&) {
  return std::is_same_v<E, rq::Qwen4ExpTpEngine> ? 2 : 1;
}
template <class E>
std::vector<uint32_t> page_table(E& e, uint32_t card, uint32_t seq) {
  if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) return e.read_page_table(card, seq);
  else return e.read_page_table(seq);
}
template <class E>
runtime::MemoryComponents memory_of(E& e, uint32_t card) {
  if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) return e.memory_use(card);
  else return e.memory_use();
}

// P2: every request's table on the card (tp: each card) is the host pool's, and the pages add up.
template <class E>
int check_tables(E& e, const char* after) {
  uint32_t held = 0;
  const uint32_t sel = e.selected();
  for (uint32_t r = 0; r < e.seqs(); ++r) {
    const std::vector<uint32_t> host = e.pool_pages_of(r);
    held += uint32_t(host.size());
    for (uint32_t dev = 0; dev < cards_of(e); ++dev)
      if (page_table(e, dev, r) != host) {
        std::fprintf(stderr, "P2: after %s request %u's page table on card %u is not the host pool's\n", after, r, dev);
        return 1;
      }
  }
  e.select(sel);
  if (held + e.pages_free() != e.kv_pool_pages()) {
    std::fprintf(stderr, "P2: after %s %u pages held + %u free != the pool's %u\n", after, held, e.pages_free(),
                 e.kv_pool_pages());
    return 1;
  }
  return 0;
}

// One greedy MTP iteration at K 3 (kK) of the selected request into `t`.
template <class E>
void iteration(E& e, Trace& t, size_t vocab) {
  const uint32_t k = std::min(kK, e.max_verify_k());
  if (k == 0) {
    t.ids.push_back(e.generate(1)[0]);
  } else {
    const uint32_t x = e.pending();
    e.draft(k);
    e.verify(k);
    const uint32_t* v = e.verify_ids();
    uint32_t j = 0;
    while (j < k && e.draft_ids()[j] == v[j]) ++j;
    t.ids.push_back(x);
    for (uint32_t i = 0; i < j; ++i) t.ids.push_back(e.draft_ids()[i]);
    e.commit(j, v[j]);
  }
  std::vector<float> l(vocab);
  e.read_logits_into(l.data(), 1);
  t.logits.push_back(std::move(l));
}

template <class E>
void finish(E& e, Trace& t) {
  t.ids.push_back(e.pending());
  if constexpr (std::is_same_v<E, rq::Qwen4ExpEngine>)
    for (uint32_t l = 0; l < e.model().desc.layers; ++l) t.layers.push_back(e.read_layer_state(l));
}

// Requests `reqs` (with their prompts) run together: piece by piece, then iteration by iteration, every pool call
// followed by P2's check. One request: its trace alone.
// `lens`: one request's pieces at these lengths in place of `cut`'s, each prefill at `chunk` rows (0: the engine's).
template <class E>
std::vector<Trace> together(E& e, const std::vector<uint32_t>& reqs, const std::vector<Ids>& prompts, int& bad,
                            size_t cut = kPiece, const std::vector<size_t>& lens = {}, uint32_t chunk = 0) {
  const size_t vocab = e.model().desc.vocab;
  std::vector<Trace> t(reqs.size());
  std::vector<std::vector<Ids>> ps;
  for (const Ids& p : prompts) ps.push_back(pieces(p, cut));
  if (!lens.empty()) {
    ps[0].clear();
    for (size_t at = 0, i = 0; i < lens.size(); at += lens[i++])
      ps[0].emplace_back(prompts[0].begin() + at, prompts[0].begin() + at + lens[i]);
  }
  for (uint32_t i : reqs) {
    e.select(i);
    e.reset();
  }
  if (e.kv_pool_pages()) bad += check_tables(e, "the resets");
  size_t most = 0;
  for (const auto& p : ps) most = std::max(most, p.size());
  for (size_t piece = 0; piece < most; ++piece)
    for (size_t r = 0; r < reqs.size(); ++r)
      if (piece < ps[r].size()) {
        e.select(reqs[r]);
        e.prefill(ps[r][piece], chunk);
        if (e.kv_pool_pages()) bad += check_tables(e, "a prompt piece");
      }
  for (uint32_t it = 0; it < kIters; ++it)
    for (size_t r = 0; r < reqs.size(); ++r) {
      e.select(reqs[r]);
      iteration(e, t[r], vocab);
      if (e.kv_pool_pages()) bad += check_tables(e, "an iteration");
    }
  for (size_t r = 0; r < reqs.size(); ++r) {
    e.select(reqs[r]);
    finish(e, t[r]);
  }
  return t;
}

int report(const char* what, const Trace& got, const Trace& alone) {
  const char* d = first_difference(got, alone);
  std::printf("%s: %s\n", what, d ? "DIFFERS from the request alone" : "bitwise the request alone");
  if (d) std::fprintf(stderr, "%s: %s differ\n", what, d);
  return d ? 1 : 0;
}

// Requests `reqs` (their prompts cut at `cut` ids) a piece each a pass (prefill_runs), each ending piece's head
// after it, every pass followed by P2's check; then their iterations.
template <class E>
std::vector<Trace> in_passes(E& e, const std::vector<uint32_t>& reqs, const std::vector<Ids>& prompts, size_t cut,
                             int& bad) {
  const size_t vocab = e.model().desc.vocab;
  std::vector<Trace> t(reqs.size());
  std::vector<std::vector<Ids>> ps;
  for (const Ids& p : prompts) ps.push_back(pieces(p, cut));
  for (uint32_t i : reqs) {
    e.select(i);
    e.reset();
  }
  size_t most = 0;
  for (const auto& p : ps) most = std::max(most, p.size());
  for (size_t piece = 0; piece < most; ++piece) {
    std::vector<typename E::PrefillRunIn> runs;
    for (size_t r = 0; r < reqs.size(); ++r)
      if (piece < ps[r].size())
        runs.push_back({reqs[r], ps[r][piece].data(), uint32_t(ps[r][piece].size()), piece + 1 == ps[r].size()});
    e.prefill_runs(runs);
    for (const auto& r : runs)
      if (r.last) e.prefill_head(r.slot);
    if (e.kv_pool_pages()) bad += check_tables(e, "a pass");
  }
  for (uint32_t it = 0; it < kIters; ++it)
    for (size_t r = 0; r < reqs.size(); ++r) {
      e.select(reqs[r]);
      iteration(e, t[r], vocab);
    }
  for (size_t r = 0; r < reqs.size(); ++r) {
    e.select(reqs[r]);
    finish(e, t[r]);
  }
  return t;
}

// Requests `reqs` (with their prompts): piece by piece, then every iteration's verifies in one list (verify_rows).
std::vector<Trace> in_rows(rq::Qwen4ExpEngine& e, const std::vector<uint32_t>& reqs, const std::vector<Ids>& prompts,
                           int& bad,
                           bool batched = false) {
  const size_t vocab = e.model().desc.vocab;
  std::vector<Trace> t(reqs.size());
  std::vector<std::vector<Ids>> ps;
  for (const Ids& p : prompts) ps.push_back(pieces(p));
  for (uint32_t i : reqs) {
    e.select(i);
    e.reset();
  }
  size_t most = 0;
  for (const auto& p : ps) most = std::max(most, p.size());
  for (size_t piece = 0; piece < most; ++piece)
    for (size_t r = 0; r < reqs.size(); ++r)
      if (piece < ps[r].size()) {
        e.select(reqs[r]);
        e.prefill(ps[r][piece]);
      }
  for (uint32_t it = 0; it < kIters; ++it) {
    std::vector<uint32_t> x(reqs.size());
    for (size_t r = 0; r < reqs.size(); ++r) {
      e.select(reqs[r]);
      CHECK(e.max_verify_k() >= kK);
      x[r] = e.pending();
    }
    std::vector<rq::Qwen4ExpEngine::Run> runs;
    for (uint32_t r : reqs) runs.push_back({r, kK});
    if (batched) {
      e.draft_rows(runs, [](size_t, uint32_t, uint32_t argmax) { return argmax; });
    } else {   // each request's own draft chain: its verify rows bitwise its own
      for (uint32_t r : reqs) {
        e.select(r);
        e.draft(kK);
      }
    }
    e.verify_rows(runs);
    for (size_t r = 0; r < reqs.size(); ++r) {
      e.select(reqs[r]);
      const uint32_t* v = e.verify_ids();
      uint32_t j = 0;
      while (j < kK && e.draft_ids()[j] == v[j]) ++j;
      t[r].ids.push_back(x[r]);
      for (uint32_t i = 0; i < j; ++i) t[r].ids.push_back(e.draft_ids()[i]);
      e.commit(j, v[j]);
      std::vector<float> l(vocab);
      e.read_logits_into(l.data(), 1);
      t[r].logits.push_back(std::move(l));
    }
    if (e.kv_pool_pages()) bad += check_tables(e, "a verify over several requests");
  }
  for (size_t r = 0; r < reqs.size(); ++r) {
    e.select(reqs[r]);
    finish(e, t[r]);
  }
  return t;
}

int run_rows(const std::function<std::unique_ptr<rq::Qwen4ExpEngine>(uint32_t seqs)>& build, const Ids& src, uint32_t n) {
  int bad = 0;
  std::vector<Ids> prompts;
  for (uint32_t r = 0; r < n; ++r) {
    Ids p(2600 - 300 * r);
    for (size_t i = 0; i < p.size(); ++i) p[i] = src[(101 * r + 7 * i) % src.size()];
    prompts.push_back(std::move(p));
  }
  std::vector<Trace> alone;
  {
    std::unique_ptr<rq::Qwen4ExpEngine> one = build(1);
    for (uint32_t r = 0; r < n; ++r) alone.push_back(together(*one, {0}, {prompts[r]}, bad)[0]);
  }
  std::unique_ptr<rq::Qwen4ExpEngine> e = build(n);
  e->build_rows();
  CHECK(e->rows_built());
  std::vector<uint32_t> all(n);
  for (uint32_t r = 0; r < n; ++r) all[r] = r;
  const std::vector<std::pair<const char*, std::vector<uint32_t>>> cases = {{"V1", {n - 1, 0}}, {"V2", all}};
  for (const auto& [name, reqs] : cases) {
    std::vector<Ids> ps;
    for (uint32_t r : reqs) ps.push_back(prompts[r]);
    const std::vector<Trace> t = in_rows(*e, reqs, ps, bad);
    for (size_t i = 0; i < t.size(); ++i)
      bad += report((std::string(name) + ": request " + std::to_string(reqs[i]) + " of " + std::to_string(reqs.size()) +
                     " in one verify")
                        .c_str(),
                    t[i], alone[reqs[i]]);
  }
  // D1 / D2: the same with each draft step one list over the requests (lossless, not bitwise the request's own
  // drafts): each request's ids the same as alone over the ids both hold, and no fewer ids over the same iterations
  // (the drafts accepted at least as often)
  for (const auto& [name, reqs] : cases) {
    std::vector<Ids> ps;
    for (uint32_t r : reqs) ps.push_back(prompts[r]);
    const std::vector<Trace> t = in_rows(*e, reqs, ps, bad, true);
    size_t got = 0, want = 0;
    for (size_t i = 0; i < t.size(); ++i) {
      const Ids& a = alone[reqs[i]].ids;
      const size_t m = std::min(t[i].ids.size(), a.size());
      const bool same = std::equal(a.begin(), a.begin() + m, t[i].ids.begin());
      std::printf("D%s: request %u of %zu, drafts as one list: ids %s the request alone over %zu, %zu ids against %zu\n",
                  name + 1, reqs[i], reqs.size(), same ? "the same as" : "DIFFER from", m, t[i].ids.size(), a.size());
      bad += !same;
      got += t[i].ids.size();
      want += a.size();
    }
    std::printf("D%s: %zu ids against %zu alone over %u iterations each (%s)\n", name + 1, got, want, kIters,
                got >= want ? "accepted at least as often" : "FEWER accepted");
    bad += got < want;
  }
  return bad;
}

int rows_cost(const std::function<std::unique_ptr<rq::Qwen4ExpEngine>(uint32_t seqs)>& build, const Ids& src, uint32_t n) {
  std::unique_ptr<rq::Qwen4ExpEngine> e = build(n);
  e->build_rows();
  CHECK(e->rows_built());
  std::vector<rq::Qwen4ExpEngine::Run> runs;
  for (uint32_t r = 0; r < n; ++r) {
    Ids p(2048);
    for (size_t i = 0; i < p.size(); ++i) p[i] = src[(101 * r + 7 * i) % src.size()];
    e->select(r);
    e->reset();
    e->prefill(p);
    runs.push_back({r, kK});
  }
  const auto ms = [](auto t) { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t).count(); };
  std::vector<double> apart, together, commits;
  // the routed experts a layer reads: each request's own verify (the union over its 4 rows), summed over the requests,
  // against the union over all 16 rows (the row list's) - the row list's inputs are the same rows bitwise
  const model::Qwen4ExpDesc& d = e->model().desc;
  double own = 0, all = 0;
  uint32_t layers = 0;
  std::vector<double> drafts;
  for (uint32_t it = 0; it < 9; ++it) {   // the first a warm-up; each pass commits nothing (row 0 again: commit(0))
    auto t = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->draft(kK);
    }
    if (it) drafts.push_back(ms(t));
    t = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->verify(kK);
      e->commit(0, e->verify_ids()[0]);
    }
    if (it) apart.push_back(ms(t));
    std::vector<std::set<uint32_t>> u_all(d.layers);
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      const std::vector<uint32_t> routes = e->read_verify_routes();
      for (uint32_t l = 0; l < d.layers; ++l) {
        std::set<uint32_t> u;
        for (uint32_t row = 0; row < rq::kVerifyRows; ++row)
          for (uint32_t j = 0; j < d.top_k; ++j) {
            const uint32_t id = routes[(size_t(l) * rq::kVerifyRows + row) * rq::kRouteWords + j];
            if (id < d.experts) u.insert(id);
          }
        own += double(u.size());
        u_all[l].insert(u.begin(), u.end());
      }
    }
    for (const auto& u : u_all) {
      all += double(u.size());
      layers += u.empty() ? 0 : 1;
    }
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->draft(kK);
    }
    t = std::chrono::steady_clock::now();
    e->verify_rows(runs);
    const auto tc = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->commit(0, e->verify_ids()[0]);
    }
    if (it) together.push_back(ms(t)), commits.push_back(ms(tc));
  }
  std::sort(commits.begin(), commits.end());
  std::printf("rows-cost: the %u requests' commits after one verify_rows %.3f ms\n", n, commits[commits.size() / 2]);
  std::sort(apart.begin(), apart.end());
  std::vector<double> drafts_rows;
  for (uint32_t it = 0; it < 9; ++it) {
    const auto t = std::chrono::steady_clock::now();
    e->draft_rows(runs, [](size_t, uint32_t, uint32_t argmax) { return argmax; });
    if (it) drafts_rows.push_back(ms(t));
  }
  std::sort(drafts_rows.begin(), drafts_rows.end());
  std::printf("rows-cost: the %u requests' drafts as one draft_rows (K 3) %.2f ms\n", n, drafts_rows[drafts_rows.size() / 2]);
  std::sort(drafts.begin(), drafts.end());
  std::printf("rows-cost: the %u requests' drafts (K 3 each, one after another) %.2f ms\n", n, drafts[drafts.size() / 2]);
  std::sort(together.begin(), together.end());
  std::printf("rows-cost: %u requests at 2048 + K 3: each its own verify %.2f ms in all, one verify_rows %.2f ms (x%.2f)\n",
              n, apart[apart.size() / 2], together[together.size() / 2],
              apart[apart.size() / 2] / together[together.size() / 2]);
  std::printf("rows-cost: routed experts a MoE layer reads (%u of %u layers, top %u of %u): %.1f as %u requests' own "
              "verifies, %.1f as one list over their rows (x%.2f)\n",
              layers / 9, d.layers, d.top_k, d.experts, own / std::max(layers, 1u), n, all / std::max(layers, 1u),
              own / std::max(all, 1.0));
  // where the time goes: the launches by entry point, the row list against one request's 4-row list x n
  const auto by_entry = [](const std::vector<std::pair<std::string, double>>& prof, std::map<std::string, double>& m) {
    double all = 0;
    for (const auto& [label, us] : prof) {
      const size_t b = label.rfind(' ');   // "d<card> <where> <entry> <variant>"
      if (b == std::string::npos || b == 0 || label.ends_with(" span") || label == "host wall ms") continue;
      const size_t a = label.rfind(' ', b - 1) + 1;
      m[label.substr(a, b - a)] += us;
      all += us;
    }
    return all;
  };
  std::map<std::string, double> rows_m, one_m;
  const double rows_all = by_entry(e->profile_rows(runs, 8), rows_m);
  e->select(0);
  const double one_all = by_entry(e->profile_wide(8, rq::kVerifyRows), one_m);
  std::printf("rows-cost: kernels %.2f ms in the row list, %u x %.2f ms in the 4-row lists\n", rows_all / 1000, n,
              one_all / 1000);
  for (const auto& [entry, us] : rows_m)
    std::printf("rows-cost:   %-28s rows %8.1f us   %u x 4-row %8.1f us\n", entry.c_str(), us, n, n * one_m[entry]);
  return 0;
}

// A crossing of a two-request pass that timed out on `card`: the pass throws and neither request goes on before its
// reset; after it both run.
template <class E>
int failed_crossing(E& e, const Ids& p0, const Ids& p1, uint32_t card) {
  using In = typename E::PrefillRunIn;
  const std::vector<In> runs = {{0, p0.data(), uint32_t(p0.size()), true}, {1, p1.data(), uint32_t(p1.size()), true}};
  const auto reset = [&] {
    for (uint32_t r : {1u, 0u}) {
      e.select(r);
      e.reset();
    }
  };
  const auto error = [](const auto& f) {
    try {
      f();
    } catch (const std::exception& ex) {
      return std::string(ex.what());
    }
    return std::string();
  };
  reset();
  e.fail_crossing(card);
  const std::string pass = error([&] { e.prefill_runs(runs); });
  int bad = pass.find("all-reduce timed out in the prompt pass") == std::string::npos;
  for (uint32_t r : {0u, 1u}) {
    e.select(r);
    bad += error([&] { e.generate(1); }).find("reset() first") == std::string::npos;
  }
  reset();
  bad += !error([&] { e.prefill_runs(runs); }).empty();
  e.select(0);
  e.fail_crossing(card);
  bad += error([&] { e.prefill_head(0); }).find("all-reduce timed out in the prompt head") == std::string::npos;
  bad += !error([&] { e.prefill_head(1); }).empty();   // the other request's head is its own
  reset();
  bad += !error([&] {
    e.prefill_runs(runs);
    for (uint32_t r : {0u, 1u}) e.prefill_head(r);
  }).empty();
  std::printf("a failed crossing on card %u in a pass of two requests: %s%s\n", card, pass.empty() ? "NO ERROR" : pass.c_str(),
              bad ? " - FAILED" : "; both wait for their reset, then run");
  return bad;
}

// A pass of two requests of which one head is never read (its caller failed before it): the next call runs, the unread
// request goes on only after its reset, and one that starts anew first is not refused for it.
template <class E>
int unread_head(E& e, const Ids& p0, const Ids& p1) {
  using In = typename E::PrefillRunIn;
  const std::vector<In> both = {{0, p0.data(), uint32_t(p0.size()), true}, {1, p1.data(), uint32_t(p1.size()), true}};
  const auto lone = [&](uint32_t r) {
    e.select(r);
    e.reset();
    e.prefill_runs(std::span(&both[r], 1));
    e.prefill_head(r);
    return e.generate(8);
  };
  const auto refused = [&](uint32_t r) {
    e.select(r);
    try {
      e.generate(1);
    } catch (const std::exception& ex) {
      return std::string(ex.what()).find("reset() first") != std::string::npos;
    }
    return false;
  };
  const Ids want0 = lone(0), want1 = lone(1);
  int bad = 0;
  for (const bool anew : {false, true}) {   // the unread request untouched, or reset, before the next call
    for (uint32_t r : {1u, 0u}) {
      e.select(r);
      e.reset();
    }
    e.prefill_runs(both);
    e.prefill_head(0);
    if (anew) {
      e.select(1);
      e.reset();
    }
    bad += lone(0) != want0;
    bad += refused(1) == anew;
    bad += lone(1) != want1;
  }
  std::printf("a prompt head never read: the next call runs, its request waits for a reset%s\n", bad ? " - FAILED" : "");
  for (uint32_t r : {1u, 0u}) {
    e.select(r);
    e.reset();
  }
  return bad;
}

// B8 (the file comment): request 0's p0 with its point at s, request 1's p1 beside it (first when `first1`).
template <class E>
int snap_case(E& e, const Ids& p0, const Ids& p1, uint32_t s, bool first1) {
  using In = typename E::PrefillRunIn;
  const size_t vocab = e.model().desc.vocab;
  std::array<std::vector<uint8_t>, 2> st;
  std::array<std::array<Trace, 2>, 2> t;
  for (uint32_t way = 0; way < 2; ++way) {   // 0: two calls cut at s, 1: one call with the point inside
    for (uint32_t r : {0u, 1u}) {
      e.select(r);
      e.reset();
    }
    const In a{0, p0.data(), way ? uint32_t(p0.size()) : s, way == 1, way ? s : 0u};
    const In b{1, p1.data(), uint32_t(p1.size()), true};
    const std::vector<In> runs = first1 ? std::vector<In>{b, a} : std::vector<In>{a, b};
    e.prefill_runs(runs);
    for (const In& r : runs)
      if (r.last) e.prefill_head(r.slot);
    e.select(0);
    st[way].resize(e.state_bytes());
    if (way) {
      e.snap_view(true);
      e.save_state(st[way].data());
      e.snap_view(false);
    } else {
      e.save_state(st[way].data());
      const In rest{0, p0.data() + s, uint32_t(p0.size() - s), true};
      e.prefill_runs(std::span(&rest, 1));
      e.prefill_head(0);
    }
    for (uint32_t it = 0; it < kIters; ++it)
      for (uint32_t r : {0u, 1u}) {
        e.select(r);
        iteration(e, t[way][r], vocab);
      }
    for (uint32_t r : {0u, 1u}) {
      e.select(r);
      finish(e, t[way][r]);
    }
  }
  const std::string what = "B8: " + std::to_string(p0.size()) + " ids, the point at " + std::to_string(s) + " beside " +
                           std::to_string(p1.size()) + (first1 ? " (first)" : "");
  const bool same = st[0] == st[1];
  std::printf("%s: the point's state %s\n", what.c_str(), same ? "bitwise the call cut there" : "DIFFERS");
  return (same ? 0 : 1) + report((what + ", request 0").c_str(), t[1][0], t[0][0]) +
         report((what + ", request 1").c_str(), t[1][1], t[0][1]);
}

// B8 alone (the file comment): request 0's p0 with its point at s, its run the call's only one.
template <class E>
int snap_alone(E& e, const Ids& p0, uint32_t s) {
  using In = typename E::PrefillRunIn;
  const size_t vocab = e.model().desc.vocab;
  std::array<std::vector<uint8_t>, 2> st;
  std::array<Trace, 2> t;
  for (uint32_t way = 0; way < 2; ++way) {   // 0: two calls cut at s, 1: one call with the point inside
    e.select(0);
    e.reset();
    const In a{0, p0.data(), way ? uint32_t(p0.size()) : s, way == 1, way ? s : 0u};
    e.prefill_runs(std::span(&a, 1));
    if (way) e.prefill_head(0);
    st[way].resize(e.state_bytes());
    if (way) {
      e.snap_view(true);
      e.save_state(st[way].data());
      e.snap_view(false);
    } else {
      e.save_state(st[way].data());
      const In rest{0, p0.data() + s, uint32_t(p0.size() - s), true};
      e.prefill_runs(std::span(&rest, 1));
      e.prefill_head(0);
    }
    for (uint32_t it = 0; it < kIters; ++it) iteration(e, t[way], vocab);
    finish(e, t[way]);
  }
  const std::string what = "B8: " + std::to_string(p0.size()) + " ids alone, the point at " + std::to_string(s);
  const bool same = st[0] == st[1];
  std::printf("%s: the point's state %s\n", what.c_str(), same ? "bitwise the call cut there" : "DIFFERS");
  return (same ? 0 : 1) + report(what.c_str(), t[1], t[0]);
}

template <class E>
int run_passes(const std::function<std::unique_ptr<E>(uint32_t seqs)>& build, const Ids& src, uint32_t n, bool two) {
  int bad = 0;
  const auto cycle = [&](size_t len, size_t from) {
    Ids p(len);
    for (size_t i = 0; i < len; ++i) p[i] = src[(from + 7 * i) % src.size()];
    return p;
  };
  std::vector<Ids> prompts;   // 3272 ids: pieces of 1536, 1536, 200 (B1, B2); then shorter ones
  for (uint32_t r = 0; r < n; ++r) prompts.push_back(cycle(3272 - 300 * r, 101 * r));
  // each case's prompts at most `len` ids (0: whole): a pass's last pieces together stay at most 1024 rows
  struct Case {
    const char* name;
    std::vector<uint32_t> reqs;
    size_t cut, len;
    std::vector<std::vector<size_t>> lens = {};   // each request's pieces alone where not `cut`'s (empty: cut's)
  };
  std::vector<Case> cases = {{"B1", {n - 1}, 1536, 0}, {"B2", {0, 1}, 1536, 0}};
  if (n >= 3) cases.push_back({"B2", {0, 1, 2}, 1280, 2660});
  std::vector<uint32_t> all(n);
  for (uint32_t r = 0; r < n; ++r) all[r] = r;
  cases.push_back({"B3", all, 128, 300});
  if (two) {   // the passes past one: whole runs in each, then a run split over both
    std::vector<uint32_t> four(all.begin(), all.begin() + std::min(n, 4u));
    cases.push_back({"B6", four, 2048, 2048});
    cases.push_back({"B7", {0, 1}, 2560, 2560, {{2560}, {1536, 1024}}});
  }
  const auto prompt = [&](const Case& c, uint32_t r) {
    return c.len ? Ids(prompts[r].begin(), prompts[r].begin() + c.len) : prompts[r];
  };
  std::vector<std::vector<Trace>> alone(cases.size());
  {
    std::unique_ptr<E> one = build(1);
    for (size_t c = 0; c < cases.size(); ++c)
      for (size_t i = 0; i < cases[c].reqs.size(); ++i)
        alone[c].push_back(together(*one, {0}, {prompt(cases[c], cases[c].reqs[i])}, bad, cases[c].cut,
                                    cases[c].lens.empty() ? std::vector<size_t>{} : cases[c].lens[i],
                                    // tp: a piece alone at one chunk, as in its pass (a lone run is prefill()
                                    // at its own chunk)
                                    two && cases[c].cut > 1024 && cases[c].reqs.size() > 1 ? rq::kPfCWide : 0)[0]);
  }
  std::unique_ptr<E> e = build(n);
  for (size_t c = 0; c < cases.size(); ++c) {
    std::vector<Ids> ps;
    for (uint32_t r : cases[c].reqs) ps.push_back(prompt(cases[c], r));
    const std::vector<Trace> t = in_passes(*e, cases[c].reqs, ps, cases[c].cut, bad);
    for (size_t i = 0; i < t.size(); ++i)
      bad += report((std::string(cases[c].name) + ": request " + std::to_string(cases[c].reqs[i]) + ", pieces of " +
                     std::to_string(cases[c].cut) + " in passes of " + std::to_string(cases[c].reqs.size()))
                        .c_str(),
                    t[i], alone[c][i]);
    for (uint32_t r : cases[c].reqs) {
      e->select(r);
      e->reset();
    }
  }
  const auto head = [&](uint32_t r, size_t len) { return Ids(prompts[r].begin(), prompts[r].begin() + len); };
  if (n >= 2 && !two) {   // a pass whose 40th launch the driver refuses: that error at once, then the requests as before
    const Case& c = cases[1];
    std::vector<Ids> ps;
    std::vector<typename E::PrefillRunIn> runs;
    for (uint32_t r : c.reqs) ps.push_back(prompt(c, r));
    for (size_t i = 0; i < ps.size(); ++i) runs.push_back({c.reqs[i], ps[i].data(), uint32_t(c.cut), false});
    refuse_after = 40;
    refuse_armed = true;
    std::string what;
    const auto t0 = std::chrono::steady_clock::now();
    try {
      e->prefill_runs(runs);
    } catch (const std::exception& x) {
      what = x.what();
    }
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const bool threw = refuse_after == 0 && what.find("0x70000003") != std::string::npos && s < 10.0;
    bool held = false;   // its requests take nothing before a reset
    try {
      e->select(c.reqs[0]);
      e->prefill(Ids(ps[0].begin(), ps[0].begin() + 8));
    } catch (const std::exception& x) {
      held = std::string(x.what()).find("reset() first") != std::string::npos;
    }
    std::printf("a pass's launch 40 refused: %s after %.2f s; the next piece %s\n",
                what.empty() ? "NO ERROR" : what.c_str(), s, held ? "refused until a reset" : "RAN");
    bad += !threw + !held;
    refuse_after = 0;
    refuse_armed = false;
    const std::vector<Trace> t = in_passes(*e, c.reqs, ps, c.cut, bad);
    for (size_t i = 0; i < t.size(); ++i)
      bad += report(("request " + std::to_string(c.reqs[i]) + " after the refused pass").c_str(), t[i], alone[1][i]);
    for (uint32_t r : c.reqs) {
      e->select(r);
      e->reset();
    }
  }
  if (n >= 2) {
    if constexpr (requires { e->fail_crossing(0u); })
      for (uint32_t card : {0u, 1u}) bad += failed_crossing(*e, head(0, 200), head(1, 300), card);
    bad += unread_head(*e, head(0, 200), head(1, 300));
    bad += snap_case(*e, head(0, 200), head(1, 300), 192, false);
    bad += snap_case(*e, head(0, 2100), head(1, 300), 2048, false);
    bad += snap_alone(*e, head(0, 200), 192);
    bad += snap_alone(*e, head(0, 2100), 2048);
    bad += snap_alone(*e, head(0, 3272), 3264);
    if (two) {
      bad += snap_case(*e, head(0, 2100), head(1, 2048), 2048, true);
      bad += snap_case(*e, head(0, 2100), head(1, 2900), 2048, true);
      // the run split to fit its pass after the point too (1024 | 1088, the rest the next pass): the point's state only
      bad += snap_case(*e, head(0, 1500), head(1, 2972), 1024, true);
    }
  }
  return bad;
}

template <class E>
int run(const std::function<std::unique_ptr<E>(uint32_t seqs)>& build, const Ids& src, uint32_t n) {
  int bad = 0;
  const auto cycle = [&](size_t len, bool rev) {
    Ids p(len);
    for (size_t i = 0; i < len; ++i) p[i] = rev ? src[src.size() - 1 - i % src.size()] : src[i % src.size()];
    return p;
  };
  // the prompts: 120 ids (one page), 2100 (two, the first block's selection), 4500 (three pieces), 6200 (four)
  const std::vector<Ids> prompts = {cycle(120, false), cycle(2100, true), cycle(4500, false), cycle(6200, true)};
  // the traces alone on the one-request engine
  std::vector<Trace> alone;
  Trace longest;   // the longest prompt's alone (P5's reference)
  {
    std::unique_ptr<E> one = build(1);
    CHECK_EQ(one->kv_pool_pages(), 0u);
    for (uint32_t r = 0; r < n; ++r) alone.push_back(together(*one, {0}, {prompts[r % prompts.size()]}, bad)[0]);
    longest = together(*one, {0}, {prompts[3]}, bad)[0];
  }
  std::unique_ptr<E> e = build(n);
  CHECK_EQ(e->seqs(), n);
  CHECK_EQ(e->kv_pool_pages(), rq::pool_pages(e->model().desc, e->max_len()));
  {   // P6
    const auto& md = e->model();
    std::vector<rq::DevicePlan> plan;
    if constexpr (std::is_same_v<E, rq::Qwen4ExpTpEngine>) {
      plan = rq::tp_plan(md.desc, md.placement, e->max_len(), true, true);
    } else {
      plan = rq::plan(md.desc, md.placement, e->max_len(), false, true);
      e->build_rows();   // one card: the shared rows' stage the plan counts (b70-serve builds it)
    }
    for (uint32_t dev = 0; dev < cards_of(*e); ++dev) {
      const runtime::MemoryComponents m = memory_of(*e, dev);
      std::printf("P6: card %u kv %zu / plan %zu, decode state %zu / %zu\n", dev, m.kv, plan[dev].kv,
                  m.decode_state, plan[dev].decode_state);
      if (m.kv != plan[dev].kv || m.decode_state != plan[dev].decode_state) {
        std::fprintf(stderr, "P6: card %u's allocation is not its plan\n", dev);
        ++bad;
      }
    }
  }
  // P1: a lone request (the first and the last) on the pool
  for (const uint32_t r : {0u, n - 1}) {
    const Trace t = together(*e, {r}, {prompts[r % prompts.size()]}, bad)[0];
    bad += report(("P1: request " + std::to_string(r) + " alone on the pool").c_str(), t, alone[r]);
  }
  // P3, P4: every request together, twice
  std::vector<uint32_t> all(n);
  std::vector<Ids> ps;
  for (uint32_t r = 0; r < n; ++r) {
    all[r] = r;
    ps.push_back(prompts[r % prompts.size()]);
  }
  for (const char* pass : {"P3", "P4"}) {
    const std::vector<Trace> t = together(*e, all, ps, bad);
    for (uint32_t r = 0; r < n; ++r)
      bad += report((std::string(pass) + ": request " + std::to_string(r) + " beside " + std::to_string(n - 1) +
                        " others").c_str(), t[r], alone[r]);
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->reset();
    }
    if (e->pages_free() != e->kv_pool_pages()) {
      std::fprintf(stderr, "%s: %u of %u pages free after every reset\n", pass, e->pages_free(), e->kv_pool_pages());
      ++bad;
    }
  }
  // P7: every request on its own thread
  {
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->reset();
    }
    std::vector<Trace> t(n);
    std::vector<std::exception_ptr> err(n);
    std::vector<std::thread> th;
    for (uint32_t r = 0; r < n; ++r)
      th.emplace_back([&, r] {
        try {
          e->bind(r);
          for (const Ids& piece : pieces(ps[r])) e->prefill(piece);
          for (uint32_t it = 0; it < kIters; ++it) iteration(*e, t[r], e->model().desc.vocab);
          finish(*e, t[r]);
        } catch (...) {
          err[r] = std::current_exception();
        }
      });
    for (std::thread& x : th) x.join();
    for (uint32_t r = 0; r < n; ++r) {
      if (err[r]) {
        try {
          std::rethrow_exception(err[r]);
        } catch (const std::exception& x) {
          std::fprintf(stderr, "P7: request %u on its own thread threw: %s\n", r, x.what());
        }
        ++bad;
        continue;
      }
      bad += report(("P7: request " + std::to_string(r) + " on its own thread beside " + std::to_string(n - 1) +
                     " others").c_str(), t[r], alone[r]);
    }
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->reset();
    }
    if (e->pages_free() != e->kv_pool_pages()) {
      std::fprintf(stderr, "P7: %u of %u pages free after every reset\n", e->pages_free(), e->kv_pool_pages());
      ++bad;
    }
  }
  // P5: request 0's first block into request n - 1 (the others hold pages first, so its pages are other ones)
  {
    const Ids& p = prompts[3];
    const std::vector<Ids> pc = pieces(p);
    e->select(0);
    e->reset();
    e->prefill(pc[0]);
    std::vector<uint8_t> st(e->state_bytes()), kv(e->kv_bytes(kPiece));
    e->save_state(st.data());
    e->save_kv(0, kPiece, kv.data());
    for (uint32_t r = 1; r + 1 < n; ++r) {   // the requests between hold pages
      e->select(r);
      e->reset();
      e->prefill(pieces(prompts[r % prompts.size()])[0]);
    }
    e->select(n - 1);
    e->reset();
    e->load_kv(0, kPiece, kv.data());
    e->load_state(st.data(), kPiece);
    bad += check_tables(*e, "a restore");
    Trace t;
    for (size_t i = 1; i < pc.size(); ++i) e->prefill(pc[i]);
    for (uint32_t it = 0; it < kIters; ++it) iteration(*e, t, e->model().desc.vocab);
    finish(*e, t);
    bad += report("P5: a snapshot of one request restored into another and continued", t, longest);
  }
  // P8: a request's iteration held across another's calls (b70-serve's lone round: its commit waits in the request's
  // adapter until the request's next call) - request 0 drafts and verifies, request n - 1's prompt to its last id and
  // that id through the prefix cache's split-last replay (ingest: a one-row verify), then request 0's commit and its
  // other iterations: bitwise request 0 alone
  {
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->reset();
    }
    const size_t vocab = e->model().desc.vocab;
    Trace t;
    e->select(0);
    for (const Ids& piece : pieces(ps[0])) e->prefill(piece);
    const uint32_t k = std::min(kK, e->max_verify_k());
    CHECK(k > 0);
    const uint32_t x = e->pending();
    e->draft(k);
    const Ids d(e->draft_ids().begin(), e->draft_ids().begin() + k);
    e->verify(k);
    const Ids v(e->verify_ids(), e->verify_ids() + k + 1);
    std::vector<float> l(vocab);
    e->read_logits_into(l.data(), 1);
    const Ids& other = ps[n - 1];
    e->select(n - 1);
    for (const Ids& piece : pieces(Ids(other.begin(), other.end() - 1))) e->prefill(piece);
    e->ingest({other.back()});
    e->select(0);
    uint32_t j = 0;
    while (j < k && d[j] == v[j]) ++j;
    t.ids.push_back(x);
    t.ids.insert(t.ids.end(), d.begin(), d.begin() + j);
    e->commit(j, v[j]);
    t.logits.push_back(std::move(l));
    for (uint32_t it = 1; it < kIters; ++it) iteration(*e, t, vocab);
    finish(*e, t);
    bad += report("P8: request 0's iteration held across another request's prompt and split-last replay", t, alone[0]);
    for (uint32_t r = 0; r < n; ++r) {
      e->select(r);
      e->reset();
    }
  }
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: qwen4exp_pool_test <checkpoint> <ids> one|tp [kv8] [seqs:N] [pass|rows|rows-cost [ssd]]\n");
    return 2;
  }
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  const std::string mode = argv[3];
  CHECK(mode == "one" || mode == "tp");
  bool kv8 = false, pass = false, rows = false, cost = false, ssd = false;
  uint32_t n = 4;
  for (int i = 4; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "kv8") kv8 = true;
    else if (a == "pass") pass = true;
    else if (a == "rows") rows = true;
    else if (a == "rows-cost") cost = rows = true;
    else if (a == "ssd") ssd = true;
    else if (a.rfind("seqs:", 0) == 0) n = uint32_t(std::atoi(a.c_str() + 5));
    else CHECK(false);
  }
  CHECK(n >= 2 && n <= rq::kMaxSeqs && (!rows || (mode == "one" && n <= 4 && !pass)));
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::open(rig, 1);
  if (mode != "one" && l0::Context::gpu_count() < 2) {
    std::printf("SKIP: one GPU\n");
    return 77;
  }
  const uint32_t max_len = 16384;
  const model::Qwen4ExpDesc d = loader::qwen4exp_checkpoint_desc(snap, 0, kv8);
  const Ids src = qwen4exp_rig::read_ids(argv[2], d.vocab);
  CHECK(!src.empty());
  int bad = 0;
  const size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  if (mode == "tp") {
    qwen4exp_rig::open(rig, 2);
    const model::Q4Placement pl = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
    rq::ExpertBudget b = rq::tp_expert_budget(d, pl, max_len, true, true, true,
                                              {rig.c0->memory_bytes(), rig.c1->memory_bytes()}, reserve);
    for (size_t& c : b.cache) c = size_t(d.layers) * (d.experts / 64) * b.expert_bytes;   // 8 of each layer's 512
    const rq::ExpertTier t0 = rq::tp_fill_tier(d, b, 0, nullptr), t1 = rq::tp_fill_tier(d, b, 1, nullptr);
    const std::function<std::unique_ptr<rq::Qwen4ExpTpEngine>(uint32_t)> build = [&](uint32_t seqs) {
      loader::Q4LoadedModel m = loader::load_qwen4exp(rig.ctx, snap, max_len, pl, loader::LmHeadForm::Int8, 0, true,
                                                      &t0, &t1, pass ? rq::kPfCWide : rq::kPfC, kv8);
      m.desc.seqs = seqs;
      m.desc.pool_pages = seqs > 1 ? seqs * runtime::kv_pages(max_len) : 0;
      return std::make_unique<rq::Qwen4ExpTpEngine>(*rig.c0, *rig.c1, std::move(m), max_len);
    };
    bad = pass ? run_passes<rq::Qwen4ExpTpEngine>(build, src, n, true) : run<rq::Qwen4ExpTpEngine>(build, src, n);
  } else {
    qwen4exp_rig::Options base;
    base.max_len = max_len;
    base.mtp = true;
    const model::Q4Placement pl = model::Q4Placement::one(d);
    model::Qwen4ExpDesc dn = d;   // the budget at the engine's requests and its bf16 head, as b70-serve plans
    dn.seqs = n;
    rq::ExpertBudget b = rq::expert_budget(dn, pl, max_len, false, true, true, {rig.c0->memory_bytes(), 0}, reserve);
    if (!cost) b.cache[0] = size_t(d.layers) * (d.experts / 64) * b.expert_bytes;   // 8 of each layer's 512
    const rq::ExpertTier tier = rq::fill_tier(d, b, nullptr);
    const std::function<std::unique_ptr<rq::Qwen4ExpEngine>(uint32_t)> build = [&](uint32_t seqs) {
          qwen4exp_rig::Options o;
          o.max_len = max_len;
          o.tier = &tier;
          o.mtp = true;
          o.kv8 = kv8;
          o.ple_ssd = ssd;
          o.seqs = seqs;
          o.pool_pages = seqs > 1 ? seqs * runtime::kv_pages(max_len) : 0;
          if (pass) o.pf_rows = rq::kPfCWide;
          rig.eng.reset();
          qwen4exp_rig::build(rig, snap, o);
          return std::unique_ptr<rq::Qwen4ExpEngine>(rig.eng.release());
        };
    bad = pass ? run_passes<rq::Qwen4ExpEngine>(build, src, n, false)
          : cost ? rows_cost(build, src, n)
          : rows ? run_rows(build, src, n)
                 : run<rq::Qwen4ExpEngine>(build, src, n);
  }
  std::printf("qwen4exp_pool_test %s%s%s, %u requests: %s\n", mode.c_str(), kv8 ? " kv8" : "",
              pass ? " pass" : rows ? " rows" : "", n,
              bad ? "FAILED" : "OK");
  return bad ? 1 : 0;
}
