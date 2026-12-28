// cli::SlotsEngineT over Inkling's traits (InklingSlotsTraits) with a mock of the pool engine's calls - the real
// Inkling2EngineAdapterT per request, a deterministic model (each id a function of the history before it) and a
// drafter that misses now and then, so a request's ids are known whatever its steps. Opens no card (no_card.h):
//   S1  three requests decoding together (row steps of three runs, the batched draft) give each request the ids it
//       gets alone (its own adapter's lone rounds), greedy;
//   S2  truncate_to inside a row step's run keeps exactly the ids consumed, and the request then continues as alone;
//   S3  a request reset while its run is pending: the others' runs commit and continue as alone;
//   S4  lookup inside the drafter: a row whose proposer answers verifies the lookup's drafts in the row step;
//   S5  a request's pending id after a row step is sent once: pending_id is the next step's first id, never repeated;
//   S6  every request's commit is made before any call (the engine commits a row step's runs together): a lone step of
//       one request right after a row step of three;
//   S7  rows the lookup answers keep the step's rows: four rows dealt K 1, each proposer answering 7 drafts, fill the
//       16-row step (7, 3, 1, 1 drafts); two rows keep the 8-row step (5, 1);
//   S8  the row budget: 8 rows for two decoding requests, the engine's 16 from three; four requests at K 3 (16-row
//       steps) give each request its ids alone;
//   S9  a lone round's deferred commit is made before another request's call: the engine commits a lone verify from
//       the step scratch (the convolution rows, the drafter's taps), which the other request's split-last replay (a
//       one-row verify) rewrites - the mock checks a lone verify's commit is the last one's.
//   S10 set_media reaches the selected slot's request only, and null takes it away again.
//   S11 a greedy request with a mask (tool_choice none: redraw_banned) gives the ids the model gives with the banned
//       ids replaced by the row's best other id - its first id, inside a lone round and inside a row step of three -
//       while the other two requests keep their ids alone.
//   S12 an engine whose drafts are written into each request's own ids and whose lists are priced (the Qwen engines'
//       form): the row the lookup answers is held to its K, left out of the draft pass, and dealt beside the drafter's
//       rows by the odds its drafts are kept - all 3 at 0.97, none at 0.05, told through SpecRow::proposed; alone it
//       verifies all 7. Every request's ids are its ids alone.
//   S13 an engine that verifies a request of a row step by the request's own list, whose rows move the engine's position
//       until the commit: the slot's position is the last id kept, what the prefix cache stores the answer at.
//   S14 set_hooked, which the server calls at its start: a prompt's call then ends at the prompt's grid point.
//   S15 a KV page shared from a request whose last run's commit waits (share_page): the commit is made first and the
//       request the page goes to is selected after it; both requests keep their ids alone.
#include <cstdlib>
#include <algorithm>
#include <cstdio>
#include <functional>
#include <inplace_vector>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "cli/no_card.h"
#include "cli/slots_engine.h"
#include "l0/context.h"
#include "server/qwen4_dflash2_calib_seed.h"

namespace {
using D = model::Inkling2Desc;
constexpr uint32_t kRows = 8, kStepRows = 16;

uint32_t model_next(const std::vector<uint32_t>& h) {   // the mock target: the next id after the history
  uint64_t x = 1469598103934665603ull;
  for (size_t i = h.size() > 3 ? h.size() - 3 : 0; i < h.size(); ++i) x = (x ^ h[i]) * 1099511628211ull;
  return 1000 + uint32_t(x % 50000);
}

struct MockInk {
  static constexpr uint32_t kBlock = 2048, kMaxRows = kRows;
  using BlockHook = std::function<void(uint32_t, bool)>;
  struct RowRun {
    uint32_t slot;
    std::inplace_vector<uint32_t, kRows> ids;
  };
  struct DraftRun {
    uint32_t slot, anchor;
    float temperature = 0.f;
    uint64_t seed = 0;
  };
  struct Seq {
    std::vector<uint32_t> h;          // committed ids
    std::vector<uint32_t> verified;   // the last verify's ids, uncommitted
    bool lone = false;                // they are a lone verify's (not a row step's run)
    runtime::dflash::DFlashDraftOut out{};
    uint32_t cur[kRows] = {};
    std::shared_ptr<const runtime::PromptMedia> media;
  };
  explicit MockInk(l0::Context& c, uint32_t n) : ctx(c), seqs(n) {}
  l0::Context& ctx;
  std::vector<Seq> seqs;
  uint32_t cur = 0;
  std::vector<uint32_t> row_ids, row_pred;
  uint64_t row_steps = 0, lone_verifies = 0;
  bool rows_built_on = true;
  bool rows_built() const { return rows_built_on; }
  // the request whose lone verify the step scratch holds: the engine commits a lone verify from that scratch (the
  // convolution rows, the drafter's taps), which any other request's verify or row step rewrites
  uint32_t scratch = UINT32_MAX;
  // the drafter: the model's ids, but a draft misses where (position + index) % 5 == 4
  void draft(Seq& q, uint32_t anchor) {
    std::vector<uint32_t> h = q.h;
    h.push_back(anchor);
    q.out = {};
    q.out.k = kRows - 1;
    for (uint32_t j = 0; j + 1 < kRows; ++j) {
      uint32_t d = model_next(h);
      if ((q.h.size() + j) % 5 == 4) d += 1;
      q.out.ids[j] = q.cur[1 + j] = d;
      q.out.cand[j][0] = d;
      h.push_back(d);
    }
  }
  std::vector<uint32_t> predict(const Seq& q, std::span<const uint32_t> ids) const {
    std::vector<uint32_t> h = q.h, p;
    for (uint32_t id : ids) {
      h.push_back(id);
      p.push_back(model_next(h));
    }
    return p;
  }
  // the one-request engine's calls (Inkling2EngineAdapterT's), on the selected request
  Seq& s() { return seqs[cur]; }
  std::span<const uint32_t> verify(std::span<const uint32_t> ids, bool = false) {
    ++lone_verifies;
    s().verified.assign(ids.begin(), ids.end());
    s().lone = true;
    scratch = cur;
    row_pred = predict(s(), ids);
    return row_pred;
  }
  void commit(uint32_t rows) {
    CHECK(rows >= 1 && rows <= s().verified.size());
    if (s().lone && scratch != cur) {
      std::fprintf(stderr, "request %u's lone verify committed after request %u's call rewrote the step scratch\n", cur,
                   scratch);
      CHECK(false);
    }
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
    return model_next(s().h);
  }
  // a row's logits: its id first, the next id (model_next + 1) second
  static void row(uint32_t id, std::span<float> out) {
    std::fill(out.begin(), out.end(), -1.f);
    out[id] = 1.f;
    out[id + 1] = 0.5f;
  }
  void read_logits(uint32_t r, std::span<float> out) {   // the engine's rule: the last verify's rows until their commit
    CHECK(r < s().verified.size() && s().lone);
    row(row_pred.at(r), out);
  }
  void read_prefill_logits(std::span<float> out) { row(model_next(s().h), out); }
  uint32_t head_id() { return model_next(s().h); }
  std::span<const uint32_t> propose(uint32_t anchor, uint32_t count, float = 0.f, uint64_t = 0) {
    draft(s(), anchor);
    return {s().cur + 1, count};
  }
  const runtime::dflash::DFlashDraftOut& draft_out() const { return seqs[cur].out; }
  uint32_t step_drafted(uint32_t, uint32_t, std::vector<uint32_t>&) { throw std::logic_error("not served"); }
  void snap_beside(bool) {}
  void snap_beside_wait() const {}
  void snap_state_wait() const {}
  bool snap_beside_done() const { return true; }
  void reset() {
    auto media = std::move(s().media);   // reset() keeps the request's images
    s() = Seq{};
    s().media = std::move(media);
  }
  void set_media(std::shared_ptr<const runtime::PromptMedia> m) { s().media = std::move(m); }
  uint32_t position() const { return uint32_t(seqs[cur].h.size()); }
  uint32_t max_len() const { return 16384; }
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
  // the pool engine's calls (SlotsEngineT's and InklingSlotsTraits')
  uint32_t slots() const { return uint32_t(seqs.size()); }
  void select(uint32_t slot) { cur = slot; }
  uint32_t max_rows() const { return kStepRows; }
  uint32_t max_draft() const { return kRows - 1; }
  uint32_t slot_len(uint32_t) const { return max_len(); }
  uint32_t pos() const { return position(); }
  uint32_t max_verify_k() const { return kRows - 1; }
  uint32_t pool = 0;   // S15: KV pages (0: no pool)
  uint32_t kv_pool_pages() const { return pool; }
  uint32_t pages_free() const { return 0; }
  uint32_t pages_held(uint32_t) const { return 0; }
  bool take_pages(uint32_t) { return true; }
  void keep_pages(uint32_t) {}
  // the engine's rule: a page is shared whole, the last run of the request that holds it committed
  uint32_t shared_to = UINT32_MAX;   // the request selected when a page was shared
  bool share_page(uint32_t, uint32_t, uint32_t from) {
    CHECK(seqs.at(from).verified.empty());
    shared_to = cur;
    return true;
  }
  uint32_t prefill_rows() const { return 4096; }
  l0::Context& context() { return ctx; }
  bool batched_draft() const { return true; }
  void draft_rows(std::span<const DraftRun> runs) {
    for (const DraftRun& r : runs) draft(seqs[r.slot], r.anchor);
  }
  std::span<const uint32_t> verify_rows(std::span<const RowRun> runs) {
    ++row_steps;
    for (Seq& q : seqs) CHECK(q.verified.empty());   // every request's last run committed (the engine's rule)
    size_t rows = 0;
    for (const RowRun& r : runs) rows += r.ids.size();
    if (rows < 2 || rows > max_rows()) throw std::invalid_argument("Inkling verify_rows: a row step carries 2..16 rows");
    row_ids.clear();
    scratch = UINT32_MAX;
    for (const RowRun& r : runs) {
      Seq& q = seqs[r.slot];
      q.verified.assign(r.ids.begin(), r.ids.end());
      q.lone = false;
      const auto p = predict(q, q.verified);
      row_ids.insert(row_ids.end(), p.begin(), p.end());
    }
    return row_ids;
  }
  void read_row_logits(uint32_t r, std::span<float> out) { row(row_ids.at(r), out); }
};

// S12's engine: the drafts a verify reads are the ones in each request's own ids
struct MockRows : MockInk {
  using MockInk::MockInk;
  std::vector<uint32_t> drafted;   // the requests of the last draft pass
  void draft_rows(std::span<const DraftRun> runs) {
    drafted.clear();
    for (const DraftRun& r : runs) drafted.push_back(r.slot);
    MockInk::draft_rows(runs);
  }
  // S13: a verified request's position is past its list's rows (4 or 8) until its commit
  bool own_lists = false;
  uint32_t pos() const {
    const size_t n = seqs[cur].verified.size();
    return position() + (own_lists && n != 0 ? (n <= 4 ? 4u : 8u) : 0u);
  }
};
struct RowsAdapter : cli::inkling2::Inkling2EngineAdapterT<MockRows> {
  using Base = cli::inkling2::Inkling2EngineAdapterT<MockRows>;
  using Base::Base;
  void set_draft_stop(bool, const server::DraftCalib::SeedTable&) {}
};

}  // namespace

namespace cli {
template <> struct SlotsTraits<MockInk> : InklingSlotsTraits<MockInk> {};
template <> struct SlotsTraits<MockRows> : InklingSlotsTraits<MockRows> {
  using Adapter = RowsAdapter;
  static constexpr bool kSpareRows = false;
  static std::unique_ptr<Adapter> adapter(MockRows& e, uint32_t vocab, uint32_t k, bool lookup, bool) {
    return std::make_unique<Adapter>(e, vocab, e.prefill_rows(), k, lookup);
  }
  static void set_draft(MockRows& e, uint32_t t, uint32_t id) { e.s().cur[1 + t] = id; }
  static uint32_t row_k(MockRows&, const std::vector<uint32_t>&, uint32_t) { return 3; }
  static double row_price(MockRows&, const std::vector<uint32_t>&, const std::vector<uint32_t>& ks) {
    double c = 1;
    for (uint32_t k : ks) c += 0.2 * k;
    return c;
  }
  static const uint32_t* verify_rows(MockRows& e, const std::vector<Run>& runs, const std::vector<uint32_t>& xs,
                                     const std::vector<std::vector<uint32_t>>&) {
    std::vector<std::vector<uint32_t>> own;
    for (const Run& r : runs) own.emplace_back(e.seqs[r.slot].cur + 1, e.seqs[r.slot].cur + 1 + r.k);
    return InklingSlotsTraits<MockRows>::verify_rows(e, runs, xs, own);
  }
};
// tp's prompt passes are two chunks in flight (TpEngine::prefill_runs' two lanes of chunk_rows(prefill_rows())): the
// scheduler's room is both lanes less the 64-grid split, or a call of 4,096 rows overflows the second lane
static_assert(SlotsTraits<runtime::inkling2::TpEngine>::kPasses == 2);
static_assert(SlotsTraits<runtime::inkling2::Engine>::kPasses == 1);
}  // namespace cli

namespace {

std::vector<uint32_t> prompt(uint32_t seed, uint32_t n) {
  std::vector<uint32_t> p(n);
  for (uint32_t i = 0; i < n; ++i) p[i] = 2000 + (seed * 977 + i * 131) % 40000;
  return p;
}

// `n` iterations of every request in `slots` (each a row; K 3, within the step's `rows` as the scheduler deals),
// greedy; returns each request's ids.
std::vector<std::vector<uint32_t>> decode(cli::SlotsEngineT<MockInk>& e, const std::vector<uint32_t>& slots, uint32_t n,
                                          std::vector<std::vector<uint32_t>> out = {}, uint32_t step_rows = kRows) {
  static const server::Sampling greedy;
  static std::mt19937_64 rng;
  out.resize(slots.size());
  for (uint32_t i = 0; i < n; ++i) {
    std::vector<server::BatchEngineIface::SpecRow> rows;
    const uint32_t k = std::min<uint32_t>(3, step_rows / uint32_t(slots.size()) - 1);
    for (uint32_t s : slots) rows.push_back({s, &greedy, &rng, k});
    const auto runs = e.step_spec(rows);
    for (size_t r = 0; r < slots.size(); ++r) out[r].insert(out[r].end(), runs[r].begin(), runs[r].end());
  }
  return out;
}

// The ids a masked greedy request gives: the model's, a banned id replaced by the row's second (model_next + 1).
std::vector<uint32_t> masked_ids(std::vector<uint32_t> h, size_t n, const std::vector<uint32_t>& banned) {
  std::vector<uint32_t> out;
  while (out.size() < n) {
    uint32_t x = model_next(h);
    if (std::ranges::find(banned, x) != banned.end()) ++x;
    out.push_back(x);
    h.push_back(x);
  }
  return out;
}

// decode() as the scheduler runs a request with a mask: redraw_banned before each step, a run cut just before its
// first banned id.
std::vector<std::vector<uint32_t>> decode_masked(cli::SlotsEngineT<MockInk>& e, const std::vector<uint32_t>& slots,
                                                 uint32_t n, uint32_t masked_slot, const server::Sampling& mask) {
  static const server::Sampling greedy;
  static std::mt19937_64 rng;
  std::vector<std::vector<uint32_t>> out(slots.size());
  for (uint32_t i = 0; i < n; ++i) {
    std::vector<server::BatchEngineIface::SpecRow> rows;
    const uint32_t k = std::min<uint32_t>(3, kRows / uint32_t(slots.size()) - 1);
    for (uint32_t s : slots) {
      if (s == masked_slot) e.redraw_banned(s, mask);
      rows.push_back({s, &greedy, &rng, k});
    }
    auto runs = e.step_spec(rows);
    for (size_t r = 0; r < slots.size(); ++r) {
      std::vector<uint32_t>& run = runs[r];
      if (slots[r] == masked_slot)
        for (size_t at = 1; at < run.size(); ++at)
          if (std::ranges::find(*mask.banned, run[at]) != mask.banned->end()) {
            e.truncate_to(slots[r], e.pos(slots[r]) - uint32_t(run.size() - at));
            run.resize(at);
            break;
          }
      out[r].insert(out[r].end(), run.begin(), run.end());
    }
  }
  return out;
}

}  // namespace

int main() {
  setenv("B70_ROUND_WAYS", "off", 1);   // every round the way its rule names: the deals below are of those
  l0::Context& ctx = no_card();
  const server::Sampling greedy;
  // alone: each request through its own adapter's rounds (a one-row step)
  std::vector<std::vector<uint32_t>> alone;
  for (uint32_t s = 0; s < 4; ++s) {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    const auto p = prompt(s, 40 + 7 * s);
    e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    alone.push_back(decode(e, {s}, 12)[0]);
    CHECK(m.row_steps == 0);
  }
  // S1: together
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    for (uint32_t s = 0; s < 3; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    const auto both = decode(e, {0, 1, 2}, 12);
    for (uint32_t s = 0; s < 3; ++s) {
      const size_t n = std::min(both[s].size(), alone[s].size());
      CHECK(n > 12 && std::equal(both[s].begin(), both[s].begin() + n, alone[s].begin()));
    }
    CHECK(m.row_steps == 12 && e.batched_steps() == 12);
    std::printf("S1: three requests' row steps (%llu) give each request its ids alone\n",
                (unsigned long long)m.row_steps);
    // S6: a lone step right after: every run committed first (the mock checks it at its next row step)
    const auto lone = decode(e, {1}, 1);
    const auto again = decode(e, {0, 1, 2}, 1);
    CHECK(!lone[0].empty() && !again[0].empty());
    std::printf("S6: a lone step between row steps commits every request's run first\n");
  }
  // S2 / S3 / S5
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    for (uint32_t s = 0; s < 3; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    // S5: the pending id is the first id of the next step, once
    std::vector<uint32_t> first(3);
    for (uint32_t s = 0; s < 3; ++s) first[s] = *e.pending_id(s, greedy);
    auto ids = decode(e, {0, 1, 2}, 1);
    for (uint32_t s = 0; s < 3; ++s) CHECK(ids[s][0] == first[s] && ids[s][0] == alone[s][0]);
    // S2: request 1 keeps only its run's first id; its next ids are alone's from there
    const uint32_t before = e.pos(1);
    e.truncate_to(1, before - uint32_t(ids[1].size()) + 1);
    // S3: request 2 reset with its run pending
    e.reset(2);
    auto more = decode(e, {0, 1}, 6);
    CHECK(std::equal(ids[0].begin(), ids[0].end(), alone[0].begin()));
    std::vector<uint32_t> s0 = ids[0];
    s0.insert(s0.end(), more[0].begin(), more[0].end());
    CHECK(std::equal(s0.begin(), s0.end(), alone[0].begin()));
    std::vector<uint32_t> s1{ids[1][0]};
    s1.insert(s1.end(), more[1].begin(), more[1].end());
    CHECK(std::equal(s1.begin(), s1.end(), alone[1].begin()));
    std::printf("S2 / S3 / S5: truncate_to inside a run, a reset with its run pending, the pending id sent once\n");
  }
  // S4: lookup inside the drafter, in a row step
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, true, false, kRows, true);
    CHECK(e.dflash_window() > 0);
    for (uint32_t s = 0; s < 2; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    std::mt19937_64 rng;
    // request 0's proposer answers with the true continuation (from alone), request 1's with nothing
    server::BatchEngineIface::Proposer answer = [&](uint32_t x) {
      CHECK(x == alone[0][0]);
      return std::vector<uint32_t>(alone[0].begin() + 1, alone[0].begin() + 4);
    };
    server::BatchEngineIface::Proposer none = [](uint32_t) { return std::vector<uint32_t>{}; };
    uint32_t cap0 = 0, cap1 = 0, drafted0 = 0, drafted1 = 0;
    std::vector<server::BatchEngineIface::SpecRow> rows(2);
    rows[0] = {0, &greedy, &rng, 3, &answer};
    rows[0].dflash_lookup = true;
    rows[0].lookup_cap = &cap0;
    rows[0].drafted = &drafted0;
    rows[1] = {1, &greedy, &rng, 3, &none};
    rows[1].dflash_lookup = true;
    rows[1].lookup_cap = &cap1;
    rows[1].drafted = &drafted1;
    const auto runs = e.step_spec(rows);
    CHECK(runs[0].size() == 4 && std::equal(runs[0].begin(), runs[0].end(), alone[0].begin()));
    CHECK(drafted0 == 3 && drafted1 == 3);
    CHECK(std::equal(runs[1].begin(), runs[1].end(), alone[1].begin()));
    std::printf("S4: a row's lookup drafts verified in the row step (4 ids kept), the other row's drafter\n");
  }
  // S7: rows dealt K 1 each, every proposer answering 7 drafts: the lookup fills the step's rows and no more - four
  // rows the 16-row step's, two the 8-row step's
  for (const uint32_t n : {4u, 2u}) {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, true, false, kRows, true);
    for (uint32_t s = 0; s < n; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    std::mt19937_64 rng;
    std::vector<server::BatchEngineIface::Proposer> answer(n);
    std::vector<uint32_t> caps(n), drafted(n);
    std::vector<server::BatchEngineIface::SpecRow> rows(n);
    for (uint32_t s = 0; s < n; ++s) {
      answer[s] = [&, s](uint32_t) { return std::vector<uint32_t>(alone[s].begin() + 1, alone[s].begin() + 8); };
      rows[s] = {s, &greedy, &rng, 1, &answer[s]};
      rows[s].dflash_lookup = true;
      rows[s].lookup_cap = &caps[s];
      rows[s].drafted = &drafted[s];
    }
    const auto runs = e.step_spec(rows);
    const std::vector<uint32_t> want = n == 4 ? std::vector<uint32_t>{7, 3, 1, 1} : std::vector<uint32_t>{5, 1};
    for (uint32_t s = 0; s < n; ++s) {
      CHECK(drafted[s] == want[s]);
      CHECK(std::equal(runs[s].begin(), runs[s].end(), alone[s].begin()));
    }
    std::printf("S7: lookup drafts held to the step's %u rows (%u rows of K 1)\n", n == 4 ? 16u : 8u, n);
  }
  // S8: the row budget, and four requests' 16-row steps
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    CHECK(e.row_budget(2) == kRows && e.row_budget(3) == kStepRows && e.row_budget(4) == kStepRows);
    for (uint32_t s = 0; s < 4; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    const auto four = decode(e, {0, 1, 2, 3}, 6, {}, kStepRows);
    for (uint32_t s = 0; s < 4; ++s) {
      const size_t n = std::min(four[s].size(), alone[s].size());
      CHECK(n > 6 && std::equal(four[s].begin(), four[s].begin() + n, alone[s].begin()));
    }
    std::printf("S8: 8 rows for two requests, 16 from three; four requests' 16-row steps give each its ids alone\n");
  }
  // S9: a lone round's commit stays deferred in its request's adapter; another request's prompt then ends through
  // the split-last replay (a one-row verify): the deferred commit is made before that verify rewrites the step
  // scratch, and both requests keep their ids alone
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    const auto p0 = prompt(0, 40);
    e.prefill({{0, p0.data(), uint32_t(p0.size()), true}});
    auto s0 = decode(e, {0}, 1)[0];   // a lone round, its commit deferred
    const auto p1 = prompt(1, 47);
    e.prefill({{1, p1.data(), uint32_t(p1.size()) - 1, false}});
    server::BatchEngineIface::Chunk last{1, p1.data() + p1.size() - 1, 1, true};
    last.replay = true;
    e.prefill({last});
    const auto more = decode(e, {0}, 3)[0];
    s0.insert(s0.end(), more.begin(), more.end());
    CHECK(std::equal(s0.begin(), s0.end(), alone[0].begin()));
    const auto s1 = decode(e, {1}, 3)[0];
    CHECK(std::equal(s1.begin(), s1.end(), alone[1].begin()));
    std::printf("S9: a lone round's deferred commit made before another request's split-last replay\n");
  }
  // S10: a slot's media is its own request's; reset keeps it, null clears it
  {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    const auto media = std::make_shared<runtime::PromptMedia>();
    e.set_media(2, media);
    CHECK(m.seqs[2].media == media && !m.seqs[0].media && !m.seqs[1].media);
    e.reset(2);
    CHECK(m.seqs[2].media == media);
    e.set_media(2, nullptr);
    CHECK(!m.seqs[2].media);
    std::printf("S10: set_media reaches the selected slot's request, reset keeps it, null clears it\n");
  }
  // S11: request 0 with a mask, alone and beside two others. The banned ids: its first id alone, and the ids at three
  // later places of the stream that ban gives (each a fresh id there, so each is reached).
  {
    const auto p0 = prompt(0, 40);
    std::vector<uint32_t> banned{alone[0][0]};
    for (size_t at : {3, 7, 12}) {
      const auto ids = masked_ids(p0, at + 1, banned);
      if (std::ranges::find(ids.begin(), ids.end() - 1, ids[at]) == ids.end() - 1) banned.push_back(ids[at]);
    }
    CHECK(banned.size() == 4);
    server::Sampling mask;
    mask.ban(banned);
    const auto want = masked_ids(p0, 24, banned);
    for (const bool together : {false, true}) {
      MockInk m(ctx, 4);
      cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
      CHECK(e.redraws_banned());
      const server::Sampling greedy0;
      const uint32_t n = together ? 3 : 1;
      for (uint32_t s = 0; s < n; ++s) {
        const auto p = prompt(s, 40 + 7 * s);
        e.prefill({{s, p.data(), uint32_t(p.size()), true, false, &greedy0, 0, s == 0 ? &mask : nullptr}});
      }
      CHECK(*e.pending_id(0, greedy0) == want[0]);   // the first id redrawn at the prompt's end
      std::vector<uint32_t> slots{0};
      if (together) slots = {0, 1, 2};
      const auto got = decode_masked(e, slots, 16, 0, mask);
      CHECK(got[0].size() >= want.size() / 2 &&
            std::equal(got[0].begin(), got[0].begin() + std::min(got[0].size(), want.size()), want.begin()));
      for (size_t r = 1; r < slots.size(); ++r) {
        const size_t k = std::min(got[r].size(), alone[r].size());
        CHECK(k > 8 && std::equal(got[r].begin(), got[r].begin() + k, alone[r].begin()));
      }
      CHECK(together ? m.row_steps > 0 : m.row_steps == 0);
    }
    std::printf("S11: a masked request's banned ids replaced by the row's next best - first id, lone rounds, row "
                "steps - the others' ids unchanged\n");
  }
  // Multi-slot pass prefill without row verify lists: row_budget() is 0, and step_batch / step_spec fall back to
  // per-slot stepping with the exact same greedy ids as lone runs.
  {
    MockInk m(ctx, 4);
    m.rows_built_on = false;
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    CHECK_EQ(e.row_budget(3), 0u);
    for (uint32_t s = 0; s < 3; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    const auto got = decode(e, {0, 1, 2}, 10);
    for (uint32_t s = 0; s < 3; ++s) {
      const size_t k = std::min(got[s].size(), alone[s].size());
      CHECK(k > 10 && std::equal(got[s].begin(), got[s].begin() + k, alone[s].begin()));
    }
    CHECK_EQ(m.row_steps, uint64_t(0));
    CHECK(e.lone_steps() > 0);
    std::printf("no-rows fallback: three slots step through their own adapters with greedy parity\n");
  }
  // S12: the lookup's row beside the drafter's on priced lists
  for (const double alpha : {0.97, 0.05}) {
    MockRows m(ctx, 4);
    cli::SlotsEngineT<MockRows> e(m, D::vocab_used, 7, true, false, kRows, true);
    e.set_draft_calib(server::kQwen4Dflash2CalibSeed);
    for (uint32_t s = 0; s < 4; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
    }
    std::mt19937_64 rng;
    uint32_t cap = 0, proposed = 0;
    size_t at = 1;   // the first id of the answer the proposer continues with
    server::BatchEngineIface::Proposer answer = [&](uint32_t x) {
      CHECK(x == alone[0][at - 1]);
      std::vector<uint32_t> d(alone[0].begin() + at, alone[0].begin() + at + 7);
      d.resize(std::min<size_t>(d.size(), cap));
      proposed = uint32_t(d.size());
      return d;
    };
    server::BatchEngineIface::SpecRow row{0, &greedy, &rng, 3, &answer};
    row.dflash_lookup = true;
    row.lookup_cap = &cap;
    row.lookup_alpha = alpha;
    row.proposed = &proposed;
    const auto runs = e.step_spec({row, {1, &greedy, &rng, 3}, {2, &greedy, &rng, 3}, {3, &greedy, &rng, 3}});
    CHECK(cap == 3);
    CHECK((m.drafted == std::vector<uint32_t>{1, 2, 3}));
    CHECK(proposed == (alpha > 0.5 ? 3u : 0u) && runs[0].size() == proposed + 1);
    for (uint32_t s = 0; s < 4; ++s) CHECK(std::equal(runs[s].begin(), runs[s].end(), alone[s].begin()));
    at = runs[0].size() + 1;
    row.k = 1;
    const auto lone = e.step_spec({row});
    CHECK(cap == 7 && proposed == 7 && lone[0].size() == 8);
    CHECK(std::equal(lone[0].begin(), lone[0].end(), alone[0].begin() + runs[0].size()));
    std::printf("S12: priced lists, lookup drafts kept at %.2f: %zu of 3 verified beside three drafting rows, 7 "
                "alone\n", alpha, runs[0].size() - 1);
  }
  // S13
  {
    MockRows m(ctx, 4);
    m.own_lists = true;
    cli::SlotsEngineT<MockRows> e(m, D::vocab_used, 7, false, false, kRows, true);
    std::mt19937_64 rng;
    uint32_t n[2];
    for (uint32_t s = 0; s < 2; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
      n[s] = uint32_t(p.size());
    }
    for (int i = 0; i < 4; ++i) {
      const auto runs = e.step_spec({{0, &greedy, &rng, 3}, {1, &greedy, &rng, 3}});
      for (uint32_t s = 0; s < 2; ++s) {
        n[s] += uint32_t(runs[s].size());
        CHECK_EQ(e.pos(s), n[s]);
      }
    }
    std::printf("S13: a slot's position after a row step is the last id kept, whatever list verified it\n");
  }
  // S14
  {
    MockInk m(ctx, 2);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, /*hooked=*/false, kRows, true);
    CHECK_EQ(e.prefill_cut(0, 24576, 4000), 4000u);
    e.set_hooked(true);
    CHECK_EQ(e.prefill_cut(0, 24576, 4000), 3968u);
    std::printf("S14: a prompt's call ends at its grid point once the server has a prefix cache\n");
  }
  // S15: a row step's run of two requests, and one request's own round
  for (const uint32_t requests : {2u, 1u}) {
    MockInk m(ctx, 4);
    cli::SlotsEngineT<MockInk> e(m, D::vocab_used, 7, false, false, kRows, true);
    std::vector<uint32_t> slots;
    for (uint32_t s = 0; s < requests; ++s) {
      const auto p = prompt(s, 40 + 7 * s);
      e.prefill({{s, p.data(), uint32_t(p.size()), true}});
      slots.push_back(s);
    }
    auto ids = decode(e, slots, 5);
    CHECK(!m.seqs[0].verified.empty());   // its last run's commit waits
    CHECK_EQ(m.row_steps != 0, requests == 2);
    m.pool = 8;
    CHECK(e.share_page(2, 0, 0));
    m.pool = 0;
    CHECK(m.seqs[0].verified.empty());
    CHECK_EQ(m.shared_to, 2u);
    ids = decode(e, slots, 7, ids);
    for (uint32_t s = 0; s < requests; ++s) {
      const size_t n = std::min(ids[s].size(), alone[s].size());
      CHECK(n >= 12 && std::equal(ids[s].begin(), ids[s].begin() + n, alone[s].begin()));
    }
  }
  std::printf("S15: a page is shared from a request after its last run's commit, the other request selected; the "
              "requests go on with their ids\n");
  std::printf("inkling2_slots_test OK\n");
  return 0;
}
