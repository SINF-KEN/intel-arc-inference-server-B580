// cli::SlotsEngineT's batched DFlash step with SAMPLED requests, over a mock pool engine (Inkling's traits, the real
// per-request adapter): the ids a request emits are distributed as a plain sampled step's, whatever the drafter
// proposes. The mock target's next-id logits depend on the last consumed id only, so the emitted stream is a Markov
// chain whose transition row after id a is server::filter_probs(row a, the request's Sampling); the mock drafter
// walks like df_select.cl on the host - Gumbel-argmax of scores / T over 16 candidates keyed by (seed, position, id),
// argmax at T == 0 - and writes the readback server::dflash_q reads. Opens no card (no_card.h).
//   D1  four requests in one row step - T 0.6 / top-k 20 / top-p 0.95, T 1.0 / min-p 0.05, greedy, T 1.3 / top-k 3 -
//       each request's transitions a -> b match its own filtered row (chi-square), the greedy one is the argmax;
//   D2  the walk is called at each request's own temperature (0 for the greedy one) with its request's key (the
//       target's draws use the same one), and every row step drafts every request;
//   D3  one request alone (its adapter's own rounds) emits the same ids as in D1's row steps;
//   D4  an engine that starts the next round's draft behind the verify (runtime/held_draft.h): through runs cut short,
//       requests that end and start again, sit out steps or have their state read between two, every request's ids are
//       the ones it emits without drafts, and nothing reads the card while the draft waits on it. A step given up with
//       the draft waiting (Qwen4's n-gram rows too late) drops it: its requests, computed again, emit the same ids. So
//       they do where the number of requests leaves the range the drafts go behind at (cli/behind_rule.h) and comes back;
//   D5  D4 with one planner deciding every step's rows (SlotsEngineT::set_planner), chains and draft trees, and rows that
//       bring earlier text for drafts: the ids are the same, with fixed step figures and with the steps it measures;
//   D6  the same under server::Scheduler with Qwen3.8-27B's figures, eight requests at once down to one, whose drafts are
//       likely, middling or never kept: a round gives some more rows than the scheduler dealt them, within the lists' rows
//       and the pages each request holds, and every request's text is its undrafted one.
#include <cstdlib>
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdio>
#include <functional>
#include <inplace_vector>
#include <map>
#include <numeric>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "check.h"
#include "cli/no_card.h"
#include "cli/qwen38_rounds.h"
#include "cli/slots_engine.h"
#include "l0/context.h"
#include "server/scheduler.h"
#include "server/spec_accept.h"

namespace {
using D = model::Inkling2Desc;
constexpr uint32_t kRows = 8, kStepRows = 16, kStates = 8, kFirst = 100;

double gammq(double a, double x) {   // Numerical Recipes gammq, as dflash_accept_test's
  if (x <= 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; ++n) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 1000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

// The target: the logits row after consuming id a, on the ids kFirst .. kFirst + kStates - 1 (the rest at -1000).
const std::vector<float>& target_row(uint32_t a) {
  static const std::vector<std::vector<float>> rows = [] {
    std::vector<std::vector<float>> r(kStates, std::vector<float>(D::vocab_used, -1000.0f));
    for (uint32_t s = 0; s < kStates; ++s)
      for (uint32_t t = 0; t < kStates; ++t) r[s][kFirst + t] = float(2.2 * std::sin(1.7 * s + 2.3 * t));
    return r;
  }();
  return rows[a % kStates];
}
uint32_t target_argmax(uint32_t a) {
  const auto& r = target_row(a);
  return uint32_t(std::max_element(r.begin(), r.end()) - r.begin());
}

double hash_uniform(uint64_t seed, uint32_t pos, uint32_t id) {   // (0, 1), a function of (seed, position, id)
  uint64_t z = seed + 0x9E3779B97F4A7C15ull * (uint64_t(pos) << 32 | id);
  z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
  z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
  z ^= z >> 31;
  return (double(z >> 11) + 0.5) * 0x1p-53;
}

struct MockInk {
  static constexpr uint32_t kBlock = 2048, kMaxRows = kRows;
  using BlockHook = std::function<void(uint32_t, bool)>;
  struct RowRun {
    uint32_t slot;
    std::inplace_vector<uint32_t, kStepRows> ids;
  };
  struct DraftRun {
    uint32_t slot, anchor;
    float temperature = 0.f;
    uint64_t seed = 0;
  };
  struct Seq {
    std::vector<uint32_t> h;          // committed ids
    std::vector<uint32_t> verified;   // the last verify's ids, uncommitted
    runtime::dflash::DFlashDraftOut out{};
    uint32_t cur[kRows] = {};
  };
  uint32_t least_rows = 2, most_rows = kStepRows;   // a row step's
  uint32_t drafting = 0;                            // the slot whose walk runs
  virtual ~MockInk() = default;
  // the selector's score of candidate c at draft row j after the id `prev`, and the walk's noise
  virtual float score(uint32_t prev, uint32_t c, uint32_t j) const {
    return float((c < kStates ? 0.7 * target_row(prev)[kFirst + c] : 0.0) + 0.9 * std::cos(0.9 * prev + 1.3 * c + 0.5 * j));
  }
  virtual double uniform(uint64_t seed, uint32_t pos, uint32_t id) const { return hash_uniform(seed, pos + (1u << 30), id); }
  explicit MockInk(l0::Context& c, uint32_t n) : ctx(c), seqs(n), want_t(n, 0.f), want_seed(n, 0) {}
  l0::Context& ctx;
  std::vector<Seq> seqs;
  uint32_t cur = 0;
  std::vector<uint32_t> row_ids, row_pred, row_last;
  uint64_t row_steps = 0, lone_verifies = 0;
  // what the walks were called with
  std::vector<float> want_t;                  // the temperature each slot's walk must be called at
  std::vector<uint64_t> want_seed;            // the key each slot's sampled walks must be called with
  uint64_t walks = 0, sampled_walks = 0, wrong_seeds = 0, wrong_t = 0;
  std::map<uint32_t, uint64_t> walks_of;     // by slot

  // the drafter, as df_select.cl walks: 16 candidates a row (the last one never drawn: -inf), scores that follow
  // the previous id and the target's rows loosely, Gumbel-argmax of scores / T keyed by (seed, position, candidate id)
  // at T > 0, argmax at T == 0
  void draft(uint32_t slot, uint32_t anchor, float T, uint64_t seed) {
    Seq& q = seqs[slot];
    drafting = slot;
    ++walks;
    ++walks_of[slot];
    if (T != want_t[slot]) ++wrong_t;
    if (T > 0.f) {
      ++sampled_walks;
      if (seed != want_seed[slot]) ++wrong_seeds;
    }
    const uint32_t pos = uint32_t(q.h.size());
    q.out = {};
    q.out.k = kRows - 1;
    uint32_t prev = anchor;
    for (uint32_t j = 0; j + 1 < kRows; ++j) {
      uint32_t best = 0;
      double bv = -INFINITY;
      for (uint32_t c = 0; c < 16; ++c) {
        const uint32_t id = kFirst + c;
        const float s = c == 15 ? -INFINITY : score(prev, c, j);
        q.out.cand[j][c] = id;
        q.out.unary[j][c] = c == 15 ? -INFINITY : 0.f;
        q.out.scores[j][c] = s;
        double x = double(s);
        if (T > 0.f) x = x / double(T) - std::log(-std::log1p(-uniform(seed, pos + j, id)));
        if (x > bv) {
          bv = x;
          best = c;
        }
      }
      prev = q.out.cand[j][best];
      q.out.ids[j] = q.cur[1 + j] = prev;
      q.out.chosen[j] = best;
    }
  }
  std::vector<uint32_t> predict(std::span<const uint32_t> ids) const {
    std::vector<uint32_t> p;
    for (uint32_t id : ids) p.push_back(target_argmax(id));
    return p;
  }
  Seq& s() { return seqs[cur]; }
  std::span<const uint32_t> verify(std::span<const uint32_t> ids, bool = false) {
    ++lone_verifies;
    s().verified.assign(ids.begin(), ids.end());
    row_last.assign(ids.begin(), ids.end());
    row_pred = predict(ids);
    return row_pred;
  }
  void commit(uint32_t rows) {
    CHECK(rows >= 1 && rows <= s().verified.size());
    s().h.insert(s().h.end(), s().verified.begin(), s().verified.begin() + rows);
    s().verified.clear();
  }
  uint32_t append(uint32_t id) {
    const auto p = verify({&id, 1})[0];
    commit(1);
    return p;
  }
  uint32_t prefill(std::span<const uint32_t> ids, uint32_t) {
    s().h.insert(s().h.end(), ids.begin(), ids.end());
    row_last = {s().h.back()};   // the head row the prompt pass leaves, which the first id is drawn from
    return target_argmax(s().h.back());
  }
  void read_logits(uint32_t r, std::span<float> out) {
    const auto& row = target_row(row_last.at(r));
    std::copy(row.begin(), row.end(), out.begin());
  }
  void read_prefill_logits(std::span<float> out) {
    const auto& row = target_row(s().h.back());
    std::copy(row.begin(), row.end(), out.begin());
  }
  uint32_t head_id() { return target_argmax(s().h.back()); }
  std::span<const uint32_t> propose(uint32_t anchor, uint32_t count, float T = 0.f, uint64_t seed = 0) {
    draft(cur, anchor, T, seed);
    return {s().cur + 1, count};
  }
  const runtime::dflash::DFlashDraftOut& draft_out() const { return seqs[cur].out; }
  uint32_t step_drafted(uint32_t, uint32_t, std::vector<uint32_t>&) { throw std::logic_error("not served"); }
  void snap_beside(bool) {}
  void snap_beside_wait() const {}
  void snap_state_wait() const {}
  bool snap_beside_done() const { return true; }
  void reset() { s() = Seq{}; }
  void set_media(std::shared_ptr<const runtime::PromptMedia>) {}   // text requests only
  uint32_t position() const { return uint32_t(seqs[cur].h.size()); }
  uint32_t max_len() const { return 1u << 30; }
  bool drafter() const { return true; }
  bool dflash() const { return true; }
  uint64_t packed_draft_key() const { return 0; }
  bool kv8() const { return false; }
  size_t state_bytes() const { return 0; }
  size_t kv_bytes(uint32_t) const { return 0; }
  void save_state(void*) {}
  void load_state(const void*, uint32_t) {}
  void save_kv(uint32_t, uint32_t, void*) {}
  void load_kv(uint32_t, uint32_t, const void*) {}
  void set_block_hook(BlockHook) {}
  uint32_t slots() const { return uint32_t(seqs.size()); }
  void select(uint32_t slot) { cur = slot; }
  uint32_t max_rows() const { return most_rows; }
  uint32_t max_draft() const { return kRows - 1; }
  uint32_t slot_len(uint32_t) const { return max_len(); }
  uint32_t pos() const { return position(); }
  uint32_t max_verify_k() const { return kRows - 1; }
  uint32_t kv_pool_pages() const { return 0; }
  uint32_t pages_free() const { return 0; }
  uint32_t pages_held(uint32_t) const { return 0; }
  bool take_pages(uint32_t) { return true; }
  void keep_pages(uint32_t) {}
  bool share_page(uint32_t, uint32_t, uint32_t) { return false; }
  uint32_t prefill_rows() const { return 4096; }
  l0::Context& context() { return ctx; }
  bool batched_draft() const { return true; }
  void draft_rows(std::span<const DraftRun> runs) {
    for (const DraftRun& r : runs) draft(r.slot, r.anchor, r.temperature, r.seed);
  }
  std::span<const uint32_t> verify_rows(std::span<const RowRun> runs) {
    ++row_steps;
    for (Seq& q : seqs) CHECK(q.verified.empty());   // every request's last run committed (the engine's rule)
    size_t rows = 0;
    for (const RowRun& r : runs) rows += r.ids.size();
    if (rows < least_rows || rows > max_rows()) throw std::invalid_argument("verify_rows: a row step's rows");
    row_ids.clear();
    row_last.clear();
    for (const RowRun& r : runs) {
      Seq& q = seqs[r.slot];
      q.verified.assign(r.ids.begin(), r.ids.end());
      const auto p = predict(q.verified);
      row_ids.insert(row_ids.end(), p.begin(), p.end());
      row_last.insert(row_last.end(), r.ids.begin(), r.ids.end());
    }
    return row_ids;
  }
  void read_row_logits(uint32_t row, std::span<float> out) {
    const auto& r = target_row(row_last.at(row));
    std::copy(r.begin(), r.end(), out.begin());
  }
};

// The mock with the next round's draft behind its row step: the draft runs from what the commits before draft_go left,
// and its drafts are there after draft_end. While it waits on the card only the step's rows can be read.
struct MockBehind : MockInk {
  static constexpr uint32_t kTopLogits = 64;
  struct Behind {
    uint32_t slot, k, pos, anchor;
    float temperature;
    uint64_t seed;
  };
  enum class At { None, Asked, Shut, Runs } at = At::None;
  std::vector<Behind> runs_;
  std::vector<uint32_t> anchor = std::vector<uint32_t>(seqs.size()), kept = std::vector<uint32_t>(seqs.size());
  bool top = false;
  cli::BehindRule::Requests rule{.least = 1, .most = 4};
  bool late = false;   // the next row step is given up once its lists, the draft behind them, are on the card
  uint64_t behind = 0, dropped = 0, recommits = 0, drafts = 0;
  using MockInk::MockInk;

  bool draft_shut() const { return at == At::Shut; }
  void draft_go() {
    CHECK(at == At::Shut);
    for (Behind& r : runs_) {
      CHECK(seqs[r.slot].verified.empty());   // its commit is made
      r.pos = uint32_t(seqs[r.slot].h.size());
      r.anchor = anchor[r.slot];
    }
    at = At::Runs;
    ++behind;
  }
  void draft_drop() {
    CHECK(at == At::Shut);
    at = At::None;
    ++dropped;
  }
  void draft_end() {
    if (at == At::Shut) return draft_drop();
    if (std::exchange(at, At::None) != At::Runs) return;
    for (const Behind& r : runs_) {
      CHECK(seqs[r.slot].h.size() == r.pos);   // no commit moved under the draft
      draft(r.slot, r.anchor, r.temperature, r.seed);
    }
  }
  void recommit(uint32_t j, uint32_t next) {
    draft_end();
    CHECK(j + 1 < kept[cur]);
    s().h.resize(s().h.size() - kept[cur] + j + 1);
    kept[cur] = j + 1;
    anchor[cur] = next;
    ++recommits;
  }
  void draft_rows(std::span<const DraftRun> runs) {
    CHECK(at == At::None);
    ++drafts;
    MockInk::draft_rows(runs);
  }
  std::span<const uint32_t> verify_rows(std::span<const RowRun> runs) {
    CHECK(at == At::None || at == At::Asked);
    if (at == At::Asked) at = At::Shut;
    const auto ids = MockInk::verify_rows(runs);
    if (std::exchange(late, false)) throw std::runtime_error("the step's rows came too late");
    return ids;
  }
  void read_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits) {   // a kernel of its own
    CHECK(at != At::Shut);
    top_of(row0, rows, ids, logits);
  }
  void save_state(void*) { CHECK(at == At::None); }
  void reset() {
    CHECK(at == At::None);
    MockInk::reset();
  }
  void rows_top(bool on) { top = on; }
  bool rows_top_read() const { return top; }
  uint32_t top_logits_width(uint32_t) const { return kTopLogits; }
  void read_rows_top_logits(uint32_t r0, uint32_t n, uint32_t* ids, float* logits) {
    CHECK(top);   // in the verify's own submission, so asked for before it
    top_of(r0, n, ids, logits);
  }
  void top_of(uint32_t r0, uint32_t n, uint32_t* ids, float* logits) {
    for (uint32_t r = 0; r < n; ++r) {   // the states' ids, then the first of the others (all alike)
      const std::vector<float>& row = target_row(row_last.at(r0 + r));
      for (uint32_t c = 0; c < kTopLogits; ++c) {
        const uint32_t id = c < kStates ? kFirst + c : c - kStates;
        ids[size_t(r) * kTopLogits + c] = id;
        logits[size_t(r) * kTopLogits + c] = row[id];
      }
    }
  }
};

// ... whose row steps also take draft trees: a selector's scores of any two ids from the host's codebooks (dflash::pair_row),
// and a commit of the rows on a path. With a pool, a request's rows lie on the pages it holds.
struct MockTrees : MockBehind {
  static constexpr uint32_t kTreeRows = kStepRows, kRank = 16, kIds = kFirst + 16;
  enum Drafts : uint32_t { Middling, Likely, Unlikely, kDrafts };   // how often a slot's drafts are kept
  std::array<std::vector<uint16_t>, kDrafts> pred;   // bf16 [kIds][kRank]: a pair's score is the sender's lane at the
  std::vector<uint16_t> succ;                        // candidate's index
  std::vector<float> hid;
  std::vector<Drafts> drafts_of;   // by slot
  uint32_t pool = 0;               // pages; 0: no pool
  std::vector<uint32_t> pages;     // by slot
  uint64_t tree_steps = 0, chain_steps = 0, off_chain = 0;
  MockTrees(l0::Context& c, uint32_t n)
      : MockBehind(c, n), succ(kIds * kRank), hid(kRows * kRank, 1.f), drafts_of(n, Middling), pages(n) {
    const auto bf16 = [](float x) { return uint16_t(std::bit_cast<uint32_t>(x) >> 16); };
    for (std::vector<uint16_t>& p : pred) p.resize(kIds * kRank);
    for (uint32_t v = 0; v < kIds; ++v)
      for (uint32_t r = 0; r + 1 < kRank; ++r) {
        const float target = r < kStates ? target_row(v)[kFirst + r] : -4.f;
        pred[Middling][v * kRank + r] = bf16(MockInk::score(v, r, 0));
        pred[Likely][v * kRank + r] = bf16(4 * target);
        pred[Unlikely][v * kRank + r] = bf16(-target);
        succ[v * kRank + r] = bf16(v == kFirst + r ? 1.f : 0.f);
      }
  }
  runtime::dflash::PairView view(uint32_t slot) const {
    return {pred[drafts_of[slot]].data(), succ.data(), hid.data(), kIds, kRank, 0.f};
  }
  float score(uint32_t prev, uint32_t c, uint32_t) const override {
    return prev < kIds ? std::bit_cast<float>(uint32_t(pred[drafts_of[drafting]][prev * kRank + c]) << 16) : 0.f;
  }
  uint32_t kv_pool_pages() const { return pool; }
  uint32_t pages_free() const { return pool - std::accumulate(pages.begin(), pages.end(), 0u); }
  uint32_t pages_held(uint32_t slot) const { return pages[slot]; }
  bool take_pages(uint32_t upto) {
    const uint32_t need = runtime::kv_pages(upto);
    if (need > pages[cur] && need - pages[cur] > pages_free()) return false;
    pages[cur] = std::max(pages[cur], need);
    return true;
  }
  void reset() {
    MockBehind::reset();
    pages[cur] = 0;
  }
  double uniform(uint64_t seed, uint32_t pos, uint32_t id) const override {
    return server::noise_uniform(seed, pos + server::kNoiseSalt, id);
  }
  void commit_path(std::span<const uint8_t> path) {   // cur's rows on it, the others gone
    CHECK(!path.empty() && path[0] == 0);
    std::vector<uint32_t> ids;
    for (size_t d = 0; d < path.size(); ++d) {
      if (d > 0) off_chain += path[d] != d;
      ids.push_back(s().verified.at(path[d]));
    }
    s().verified = ids;
    commit(uint32_t(ids.size()));
  }
};

}  // namespace

namespace cli {
template <> struct SlotsTraits<MockInk> : InklingSlotsTraits<MockInk> {};
template <class E> struct BehindTraits : InklingSlotsTraits<E> {
  using Base = InklingSlotsTraits<E>;
  using typename Base::Adapter;
  static constexpr bool kOneRow = true;
  static bool behind(const E& e, uint32_t requests) { return e.rule.has(requests); }
  static bool draft_behind(E& e, const std::vector<SlotDraft>& runs) {
    CHECK(e.at == MockBehind::At::None && e.rule.has(uint32_t(runs.size())));
    e.runs_.clear();
    for (const SlotDraft& d : runs) e.runs_.push_back({d.slot, d.k, 0, 0, d.temperature, d.seed});
    e.at = MockBehind::At::Asked;
    return true;
  }
  static void commit(E& e, Adapter& a, uint32_t j, uint32_t next, bool defer) {
    e.anchor[e.cur] = next;
    e.kept[e.cur] = j + 1;
    Base::commit(e, a, j, next, defer);
  }
  static void recommit(E& e, Adapter& a, uint32_t j, uint32_t next) {
    e.recommit(j, next);
    a.resume(next);
  }
};
template <> struct SlotsTraits<MockBehind> : BehindTraits<MockBehind> {};
template <> struct SlotsTraits<MockTrees> : BehindTraits<MockTrees> {
  static runtime::dflash::PairView pairs(MockTrees& e, uint32_t slot) { return e.view(slot); }
  static bool takes_trees(const MockTrees&, uint32_t rows) { return rows <= MockTrees::kTreeRows; }
  static const uint32_t* verify_planned(MockTrees& e, const std::vector<PlannedRun>& runs) {
    std::vector<MockTrees::RowRun> r;
    bool trees = false;
    for (const PlannedRun& x : runs) {
      CHECK(x.parent.empty() || (x.parent.size() == x.ids.size() && x.parent[0] == 0));
      for (uint32_t i = 1; i < x.parent.size(); ++i) {
        CHECK(x.parent[i] < i);
        trees = trees || x.parent[i] != i - 1;
      }
      CHECK(e.pool == 0 || e.seqs[x.slot].h.size() + x.ids.size() <= size_t(e.pages[x.slot]) * runtime::kKvPage);
      r.push_back({x.slot, {}});
      r.back().ids.assign(x.ids.begin(), x.ids.end());
    }
    for (const PlannedRun& x : runs) CHECK(x.parent.empty() == !trees);
    ++(trees ? e.tree_steps : e.chain_steps);
    return e.verify_rows(r).data();
  }
  static void commit_path(MockTrees& e, Adapter& a, std::span<const uint8_t> path, uint32_t next, bool) {
    e.anchor[e.cur] = next;
    e.kept[e.cur] = uint32_t(path.size());
    e.commit_path(path);
    a.resume(next);
  }
};
}  // namespace cli

namespace {

server::Sampling sampled(float T, uint32_t top_k, float top_p, uint64_t seed) {
  server::Sampling s;
  s.greedy = false;
  s.temperature = T;
  s.top_k = top_k;
  s.top_p = top_p;
  s.seed = seed;
  s.has_seed = true;
  return s;
}

using Stream = std::vector<uint32_t>;

// Each transition a -> b of the stream against the filtered row a: chi-square over the row's support; a greedy
// request's every transition is the argmax.
void check_stream(const Stream& ids, const server::Sampling& s, const char* what) {
  std::vector<std::vector<uint64_t>> n(kStates, std::vector<uint64_t>(kStates, 0));
  for (size_t i = 0; i + 1 < ids.size(); ++i) {
    CHECK(ids[i] >= kFirst && ids[i] < kFirst + kStates && ids[i + 1] >= kFirst && ids[i + 1] < kFirst + kStates);
    ++n[ids[i] - kFirst][ids[i + 1] - kFirst];
  }
  double worst = 1.0;
  uint32_t rows = 0;
  for (uint32_t a = 0; a < kStates; ++a) {
    uint64_t total = 0;
    for (uint64_t c : n[a]) total += c;
    if (s.greedy) {
      for (uint32_t b = 0; b < kStates; ++b) CHECK(n[a][b] == 0 || kFirst + b == target_argmax(kFirst + a));
      continue;
    }
    if (total < 300) continue;   // a state this request rarely reaches
    ++rows;
    const server::FilteredProbs f = server::filter_probs(target_row(kFirst + a).data(), D::vocab_used, s);
    double chi2 = 0;
    int bins = 0;
    for (uint32_t b = 0; b < kStates; ++b) {
      const double p = f.prob(kFirst + b);
      if (p == 0) {
        CHECK(n[a][b] == 0);
        continue;
      }
      const double e = p * double(total);
      chi2 += (double(n[a][b]) - e) * (double(n[a][b]) - e) / e;
      ++bins;
    }
    const double pv = bins > 1 ? gammq(0.5 * (bins - 1), 0.5 * chi2) : 1.0;
    worst = std::min(worst, pv);
    if (pv < 0.05) {
      std::printf("  state %u: n %llu chi2 %.1f p %.4f; observed/expected:", a, (unsigned long long)total, chi2, pv);
      for (uint32_t b = 0; b < kStates; ++b) std::printf(" %llu/%.0f", (unsigned long long)n[a][b], f.prob(kFirst + b) * double(total));
      std::printf("\n");
    }
  }
  CHECK(s.greedy || rows >= 3);
  std::printf("%s: %zu ids, worst per-row chi-square p-value %.4f\n", what, ids.size(), worst);
  CHECK(worst >= 1e-3);
}

}  // namespace

// dflash_sampled_slots_test [part]: one of kParts, a test each in tests/CMakeLists.txt; without one, all of them.
int main(int argc, char** argv) {
  setenv("B70_ROUND_WAYS", "off", 1);   // every round the way its rule names: the counts below are of those
  constexpr std::array<std::string_view, 9> kParts{"rows",     "behind1",  "behind2",      "behind3",      "planned1",
                                                   "planned2", "planned3", "scheduler_tp", "scheduler_one"};
  const std::string_view part = argc > 1 ? argv[1] : "";
  CHECK(part.empty() || std::ranges::contains(kParts, part));
  const auto wanted = [&](std::string_view p) { return part.empty() || p == part; };
  l0::Context& ctx = no_card();
  // (a presence or frequency penalty makes a request's next row depend on its whole output, not the last id: its
  // exactness is spec_accept_test's)
  server::Sampling min_p_request = sampled(1.0f, 0, 1.0f, 44);
  min_p_request.min_p = 0.05f;
  const server::Sampling cfg[4] = {sampled(0.6f, 20, 0.95f, 11), min_p_request, server::Sampling{},
                                   sampled(1.3f, 3, 1.0f, 33)};
  const char* name[4] = {"T 0.6 top-k 20 top-p 0.95", "T 1.0 min-p 0.05", "greedy", "T 1.3 top-k 3"};
  const uint32_t iters = 2500;

  // D1 / D2: four requests, every step one batched row step
  std::vector<Stream> out(4);
  if (wanted("rows")) {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    std::vector<uint32_t> prompt{5, 6, 7, kFirst + 1};
    for (uint32_t s = 0; s < 4; ++s) {
      e.prefill({{s, prompt.data(), uint32_t(prompt.size()), true}});
      m.want_t[s] = cfg[s].greedy ? 0.f : server::dflash_temperature(cfg[s]);
      m.want_seed[s] = cfg[s].seed;
    }
    std::mt19937_64 unused;
    for (uint32_t i = 0; i < iters; ++i) {
      std::vector<server::BatchEngineIface::SpecRow> rows;
      for (uint32_t s = 0; s < 4; ++s) rows.push_back({s, &cfg[s], &unused, 3});
      const auto runs = e.step_spec(rows);
      for (uint32_t s = 0; s < 4; ++s) out[s].insert(out[s].end(), runs[s].begin(), runs[s].end());
    }
    CHECK(m.row_steps == iters && e.batched_steps() == iters && m.lone_verifies == 0);
    for (uint32_t s = 0; s < 4; ++s) check_stream(out[s], cfg[s], name[s]);
    std::printf("D1: four requests' row steps: each request's ids follow its own filtered rows\n");
    CHECK(m.walks == uint64_t(4) * iters && m.sampled_walks == uint64_t(3) * iters);
    for (uint32_t s = 0; s < 4; ++s) CHECK(m.walks_of[s] == iters);
    CHECK(m.wrong_t == 0 && m.wrong_seeds == 0);
    std::printf("D2: %llu walks at each request's own temperature, %llu sampled ones with their request's key\n",
                (unsigned long long)m.walks, (unsigned long long)m.sampled_walks);
  }
  // D3: one request alone
  if (wanted("rows")) {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    std::vector<uint32_t> prompt{5, 6, 7, kFirst + 1};
    e.prefill({{0, prompt.data(), uint32_t(prompt.size()), true}});
    m.want_t[0] = server::dflash_temperature(cfg[0]);
    m.want_seed[0] = cfg[0].seed;
    std::mt19937_64 unused;
    Stream alone;
    for (uint32_t i = 0; i < iters; ++i) {
      const auto runs = e.step_spec({{0, &cfg[0], &unused, 3}});
      alone.insert(alone.end(), runs[0].begin(), runs[0].end());
    }
    CHECK(m.row_steps == 0 && m.wrong_t == 0 && m.wrong_seeds == 0);
    check_stream(alone, cfg[0], name[0]);
    const size_t n = std::min(alone.size(), out[0].size());
    CHECK(n > 0 && std::equal(alone.begin(), alone.begin() + n, out[0].begin()));
    std::printf("D3: one request alone: its ids follow its filtered rows, the same %zu ids as beside three others\n", n);
  }
  // D4, D5: the next round's draft behind the verify
  if (part.empty() || part.starts_with("behind") || part.starts_with("planned")) {
    const server::Sampling(&req)[4] = cfg;   // the second without a top-k: its rows are read whole
    const std::vector<uint32_t> prompt{5, 6, 7, kFirst + 1};
    std::vector<Stream> plain(4);   // each request alone, no drafts
    for (uint32_t s = 0; s < 4; ++s) {
      std::mt19937_64 unused;
      MockInk m(ctx, 4);
      cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 0, false, false, kRows, false);
      e.prefill({{0, prompt.data(), uint32_t(prompt.size()), true, false, &req[s]}});
      for (uint32_t i = 0; i < 4 * iters; ++i) plain[s].push_back(e.step_batch({{0, &req[s], &unused}})[0]);
    }
    // `repeats`: some rows bring the ids to come for drafts, now and then with a wrong one. Where the rule leaves numbers
    // of requests out, a request in three sits a step out, so the number leaves the rule's and comes back all the time.
    const auto rounds = [&]<class M>(M& m, cli::SlotsEngineT<M>& e, bool repeats, const char* what) {
      std::mt19937_64 unused, pick(7);
      const bool every = m.rule.has(1) && m.rule.has(4);
      m.least_rows = 1;
      std::vector<Stream> ids(4);
      const auto begin = [&](uint32_t s) {
        ids[s].clear();
        e.prefill({{s, prompt.data(), uint32_t(prompt.size()), true, false, &req[s]}});
        m.want_t[s] = req[s].greedy ? 0.f : server::dflash_temperature(req[s]);
        m.want_seed[s] = req[s].seed;
      };
      const auto check = [&](uint32_t s) {
        const size_t n = std::min(ids[s].size(), plain[s].size());
        CHECK(std::equal(ids[s].begin(), ids[s].begin() + n, plain[s].begin()));
      };
      for (uint32_t s = 0; s < 4; ++s) begin(s);
      uint64_t cut = 0, ends = 0, lone = 0, wrote = 0, lost = 0;
      uint64_t left = 0, back = 0;   // the steps at which the number of requests left the rule's and came back
      bool was = true;
      for (uint32_t i = 0; i < iters; ++i) {
        std::vector<server::BatchEngineIface::SpecRow> rows;
        std::array<uint32_t, 4> drafted{};
        std::array<server::BatchEngineIface::Proposer, 4> text;
        for (uint32_t s = 0; s < 4; ++s) {
          if (i / 100 % 5 == 4 ? s != i / 500 % 4 : pick() % (every ? 40 : 3) == 0) continue;   // every fifth hundred steps one alone
          rows.push_back({s, &req[s], &unused, uint32_t(pick() % 8 ? 3 : pick() % 3)});
          rows.back().drafted = &drafted[s];
          rows.back().last = pick() % 100 == 0;
          if (rows.back().last) rows.back().k = 0;
          const size_t at = ids[s].size() + 1;   // the pending id's successor
          if (!repeats || rows.back().last || pick() % 6 || at + 12 > plain[s].size()) continue;
          Stream d(plain[s].begin() + at, plain[s].begin() + at + pick() % 12);
          if (d.size() > 2 && pick() % 2) d[2] = kFirst + 9;
          text[s] = [d](uint32_t) { return d; };
          rows.back().propose = &text[s];
          rows.back().dflash_lookup = true;
          rows.back().lookup_alpha = 0.8;
        }
        if (rows.empty()) continue;
        lone += rows.size() == 1;
        const bool in = m.rule.has(uint32_t(std::ranges::count(rows, false, &server::BatchEngineIface::SpecRow::last)));
        left += was && !in;
        back += !was && in;
        was = in;
        m.late = pick() % 100 == 0;
        const uint64_t dropped = m.dropped;
        std::vector<std::vector<uint32_t>> runs;
        try {
          runs = e.step_spec(rows);
        } catch (const std::runtime_error&) {   // the server computes them again: the prompt, then the ids so far
          CHECK(!m.draft_shut());   // the step left none on the card
          lost += m.dropped - dropped;
          for (const auto& r : rows) e.reset(r.slot);
          for (const auto& r : rows) {
            std::vector<uint32_t> all = prompt;
            all.insert(all.end(), ids[r.slot].begin(), ids[r.slot].end());
            e.prefill({{r.slot, all.data(), uint32_t(all.size()), true, false, &req[r.slot]}});
          }
          continue;
        }
        for (size_t r = 0; r < rows.size(); ++r) {
          const uint32_t s = rows[r].slot;
          std::vector<uint32_t> run = runs[r];
          CHECK(run.size() <= drafted[s] + 1);
          if (run.size() > 1 && pick() % 16 == 0) {   // cut short, and goes on from there
            const uint32_t drop = 1 + uint32_t(pick() % (run.size() - 1));
            e.truncate_to(s, e.pos(s) - drop);
            run.resize(run.size() - drop);
            ++cut;
          }
          ids[s].insert(ids[s].end(), run.begin(), run.end());
          wrote += run.size();
        }
        // as the scheduler: every row is cut before a request's position or state is read or a request ends
        for (const auto& r : rows) {
          CHECK(e.pos(r.slot) == prompt.size() + ids[r.slot].size());
          if (pick() % 50 == 0) e.save_state(r.slot, nullptr);
          if (!r.last) continue;
          check(r.slot);
          e.reset(r.slot);
          begin(r.slot);
          ++ends;
        }
      }
      for (uint32_t s = 0; s < 4; ++s) check(s);
      CHECK(m.wrong_t == 0 && m.wrong_seeds == 0 && m.dropped == lost && m.lone_verifies == 0 && lone >= iters / 6);
      std::printf("%s, behind the verify with %u to %u requests: %llu ids, %llu drafts behind their verify, %llu passes on "
                  "their own, the number left that %llu times and came back %llu, %llu runs cut short, %llu requests ended, "
                  "%llu steps of one request, %llu given up: every request's ids are its undrafted ones\n", what,
                  m.rule.least, m.rule.most, (unsigned long long)wrote, (unsigned long long)m.behind,
                  (unsigned long long)m.drafts, (unsigned long long)left, (unsigned long long)back,
                  (unsigned long long)cut, (unsigned long long)ends, (unsigned long long)lone, (unsigned long long)lost);
      if (!every) CHECK(left > 100 && back > 100);
      CHECK(ends > 20);
      return cut;
    };
    using Rule = cli::BehindRule::Requests;
    const auto behind_enough = [](const MockBehind& m) {
      CHECK(m.recommits > 0);
      if (m.rule.has(1) && m.rule.has(4)) CHECK(m.behind > iters * 9 / 10 && m.drafts < iters / 4 && m.dropped > 5);
      else CHECK(m.behind > iters / 10 && m.drafts > iters / 10);
    };
    uint32_t nth = 0;
    for (const Rule rule : {Rule{.least = 1, .most = 4}, Rule{.most = 3}, Rule{.least = 3, .most = 4}}) {
      if (!wanted("behind" + std::to_string(++nth))) continue;
      MockBehind m(ctx, 4);
      m.rule = rule;
      cli::SlotsEngineT<MockBehind> e(m, D::vocab_used, 7, false, false, kRows, true);
      CHECK(rounds(m, e, false, "D4") > 100);
      behind_enough(m);
    }
    struct Planned {
      Rule rule;
      bool learns;
    };
    for (const auto& [rule, learns] : {Planned{{.least = 1, .most = 4}, false}, Planned{{.least = 1, .most = 4}, true},
                                       Planned{{.most = 3}, false}}) {
      if (!wanted("planned" + std::to_string(++nth - 3))) continue;
      MockTrees m(ctx, 4);
      m.rule = rule;
      cli::SlotsEngineT<MockTrees> e(m, D::vocab_used, 7, true, false, kRows, true);
      const server::StepFigures figures{{{4096, {10.0, 10.1, 10.2, 10.4, 11.0, 14.0}, 1.0, {0, 0, 0, 0, 1.5, 2.0}}}};
      e.set_planner(server::RoundPlanner(
          figures, [](uint32_t rows, bool) { return rows <= 8 ? 8u : rows <= kStepRows ? kStepRows : 0u; }, learns),
          /*whole=*/2);
      const uint64_t cut = rounds(m, e, true, learns ? "D5, measured steps" : "D5, fixed steps");
      std::printf("  %llu steps of trees, %llu of chains, %llu kept rows off the first path\n",
                  (unsigned long long)m.tree_steps, (unsigned long long)m.chain_steps, (unsigned long long)m.off_chain);
      if (!learns) {   // measured, the drafts of a round depend on the machine's times
        CHECK(cut > 100);
        behind_enough(m);
        CHECK(m.tree_steps > iters / 4 && m.off_chain > iters / 10);
      }
    }
  }
  // D6: under the scheduler
  for (const bool tp : {true, false}) {
    if (!wanted(tp ? "scheduler_tp" : "scheduler_one")) continue;
    constexpr uint32_t kSlots = 8, kRequests = 16;
    std::mt19937_64 pick(tp ? 5 : 6);
    MockTrees m(ctx, kSlots);
    m.rule = {.least = tp ? 1u : 2u, .most = kSlots};
    m.least_rows = 1;
    m.most_rows = 32;
    m.pool = 4 * kSlots;
    for (uint32_t s = 0; s < kSlots; ++s) m.drafts_of[s] = MockTrees::Drafts(s % MockTrees::kDrafts);
    cli::SlotsEngineT<MockTrees> e(m, D::vocab_used, 7, false, false, kRows, true);
    e.set_planner(server::RoundPlanner(cli::qwen38::step_figures(tp),
                                       [](uint32_t rows, bool trees) -> uint32_t {
                                         for (uint32_t n = 8; n <= (trees ? kStepRows : 32u); n *= 2)
                                           if (rows <= n) return n;
                                         return 0;
                                       },
                                       /*learns=*/false),
                  /*whole=*/tp ? 8 : 4);
    server::SchedulerOptions o;
    o.eos_ids = {1};
    o.queue_depth = kRequests;
    o.spec.planned = true;
    o.spec.max_k = 7;
    server::Scheduler sched(e, o);
    struct Request {
      std::vector<uint32_t> prompt;
      Stream ids;
      uint32_t most = 0;
      bool done = false;
      server::Finish fin;
    };
    std::vector<Request> all(kRequests);
    uint32_t running = kRequests;
    std::array<uint64_t, kSlots + 1> past{};   // by the requests decoding: runs longer than an even share of the rows
    for (uint32_t i = 0; i < kRequests; ++i) {
      Request& q = all[i];
      q.prompt.assign(runtime::kKvPage - pick() % 300, 5);   // its text runs over the end of a page
      q.prompt.back() = kFirst + uint32_t(pick() % kStates);
      q.most = 100 + uint32_t(pick() % 400);
      server::SchedRequest r;
      r.prompt = q.prompt;
      r.max_tokens = q.most;
      r.sampling = cfg[i % 4];
      r.on_token = [&q](uint32_t id) {
        q.ids.push_back(id);
        return true;
      };
      r.on_step = [&](uint32_t drafted, uint32_t kept) {
        CHECK(kept <= drafted);
        const uint32_t n = std::min(running, kSlots);
        past[n] += n > 1 && drafted > m.most_rows / n - 1;
      };
      r.on_done = [&](const server::Finish& f) {
        q.fin = f;
        q.done = true;
        --running;
      };
      CHECK(sched.submit(std::move(r)) != nullptr);
    }
    for (uint32_t n = 0; sched.waiting() != 0 || sched.active() != 0; ++n) {
      CHECK(n < 100000);
      sched.tick();
    }
    for (uint32_t i = 0; i < kRequests; ++i) {
      const Request& q = all[i];
      if (!q.fin.error.empty()) std::printf("request %u: %s\n", i, q.fin.error.c_str());
      CHECK(q.done && q.fin.error.empty() && q.ids.size() == q.most);
      std::mt19937_64 unused;
      MockInk plain(ctx, 1);
      cli::SlotsEngineT<MockInk> alone(plain, D::vocab_used, 0, false, false, kRows, false);
      alone.prefill({{0, q.prompt.data(), uint32_t(q.prompt.size()), true, false, &cfg[i % 4]}});
      for (const uint32_t id : q.ids) CHECK_EQ(alone.step_batch({{0, &cfg[i % 4], &unused}})[0], id);
    }
    std::printf("D6, %s: %u requests, eight at once: %llu steps of trees, %llu of chains, %llu drafts behind their verify; "
                "more drafts than an even share at 8 to 5 requests: %llu %llu %llu %llu\n", tp ? "two cards" : "one card",
                kRequests, (unsigned long long)m.tree_steps, (unsigned long long)m.chain_steps,
                (unsigned long long)m.behind, (unsigned long long)past[8], (unsigned long long)past[7],
                (unsigned long long)past[6], (unsigned long long)past[5]);
    CHECK(m.tree_steps > 0 && m.chain_steps > 0 && m.behind > 0);
    if (tp) CHECK(past[8] > 20);
  }
  std::printf("dflash_sampled_slots_test OK\n");
  return 0;
}
