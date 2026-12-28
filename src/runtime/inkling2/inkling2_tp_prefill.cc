// the tp prompt pass, two chunks in flight with the all-reduces on the copy engine.
//
// A chunk's walk is recorded in units (Engine::record_prefill_part): unit 0 runs up to the first all-reduce's part,
// unit i (1..96) starts with all-reduce i - 1's sum and runs to the next part (or, the last, to the chunk's end and
// the head). Two visits' crossings a visit, 48 visits: 96 a chunk. Per crossing and card: the compute list signals
// `ready`; the copy list waits on it, copies the card's part into the other card's landing of the chunk's lane
// (two slots, crossing i in slot i % 2) and signals `sent`; the next unit on each card waits for both cards' `sent`
// (the other's rows are in, its own part may be rewritten) and adds the two parts, card 0's first.
//
// A chunk of at least 64 rows splits its glue rows between the cards (Engine::tp_split_rows): each all-reduce sums
// only the rows a card's glue reads, and after each part's glue a gather writes the card's rows of its output (the
// attention's or the experts' normed inputs; at the end the head's row and the drafter's taps) into the other card,
// which waits for them as for an all-reduce: up to 193 crossings a chunk.
//
// Two lanes (chunk j's scratch is lane j % 2): the lagging chunk's next unit is recorded once the leading chunk has
// committed every visit that unit reaches, so its visit v starts after the leader finished visit v (its caches, rings and
// convolution histories); each unit's crossing then has the other chunk's unit to hide behind. Both cards record the same units in the same order.
// With the prefix cache's hook a chunk that ends at a mid-prompt block end copies each visit's state slots into a
// shadow right after the visit (the next chunk rewrites them a visit later) and the host stores that block end while
// the next chunks run: the copies of block end h are recorded only after the hook stored h - 2.
#include <algorithm>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/inkling2_kernels.h"
#include "runtime/inkling2/inkling2_media.h"
#include "runtime/inkling2/inkling2_tp_engine.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/prefill_chunks.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;
namespace k = kernels::inkling2;
constexpr uint32_t kCrossings = 4 * D::visit_count + 1;   // a split chunk's all-reduces and gathers, at most
// The bf16 copy of an all-reduce's part (tp_part's fp32 rows), behind them (its rows' capacity x hidden x 6 bytes); the
// int8 rows and their scales (tp_i8_sums.h) in its place, as in a landing slot, where the sums cross so.
std::byte* packed(const PrefillBuffers& s) {
  return static_cast<std::byte*>(s.tp_part->ptr()) + s.tp_part->size() / 6 * 4;
}
constexpr size_t kScales = D::hidden / prefill::kTpI8Group;   // a row's
// Rows from `first` on of a packed part or landing slot of `cap` rows: the bf16 rows, or the int8 rows; their scales.
template <class T>
T* rows_at(T* base, size_t first, bool int8) {
  return base + first * D::hidden * (int8 ? 1 : sizeof(uint16_t));
}
template <class T>
T* scales_at(T* base, size_t cap, size_t first) {
  return base + cap * D::hidden + first * kScales * sizeof(float);
}
// The rows' capacity of a chunk's part and of its landing slots
size_t part_rows(const PrefillBuffers& s) { return s.tp_part->size() / (size_t(D::hidden) * 6); }
uint32_t i8_groups(uint32_t rows) { return (rows + k::kTpSumsI8Rows - 1) / k::kTpSumsI8Rows; }
}  // namespace

// The part's rows [first, first + rows) to the words that cross and that this card adds: bf16, or int8 rows and scales
void TpEngine::pack_part(Engine& e, l0::CmdList& list, const PrefillBuffers& s, const void* part, uint32_t first,
                         uint32_t rows) {
  if (!rows) return;
  const float* const from = static_cast<const float*>(part) + size_t(first) * D::hidden;
  if (i8_sums_)
    e.launch(list, std::string(k::kTpPrefillSumsI8), "pf_tp_pack_i8", k::kTpSumsI8Group, i8_groups(rows), 1, from,
             rows_at(packed(s), first, true), scales_at(packed(s), part_rows(s), first), rows);
  else
    e.launch(list, std::string(k::kTpPrefillGlue), "ink_pack", 128, rows * D::hidden / 128, 1, from,
             rows_at(packed(s), first, false));
}
// Both cards' rows [first, first + rows) of crossing slot `slot` added into `sum`, card 0's first
void TpEngine::add_parts(uint32_t r, Engine& e, l0::CmdList& list, const PrefillBuffers& s, uint32_t slot, void* sum,
                         uint32_t first, uint32_t rows) {
  if (!rows) return;
  const std::byte* const mine = packed(s);
  const std::byte* const theirs = static_cast<const std::byte*>(s.tp_landing->ptr()) + slot * (s.tp_landing->size() / 2);
  const std::byte* const p[2] = {r == 0 ? mine : theirs, r == 0 ? theirs : mine};
  float* const out = static_cast<float*>(sum) + size_t(first) * D::hidden;
  if (i8_sums_)
    e.launch(list, std::string(k::kTpPrefillSumsI8), "pf_tp_sum_i8", k::kTpSumsI8Group, i8_groups(rows), 1,
             rows_at(p[0], first, true), scales_at(p[0], part_rows(s), first), rows_at(p[1], first, true),
             scales_at(p[1], part_rows(s), first), out, rows);
  else
    e.launch(list, std::string(k::kTpPrefillGlue), "ink_tp_sum", 128, D::hidden / 128, rows,
             rows_at(p[0], first, false), rows_at(p[1], first, false), out);
}
// This card's packed rows [first, first + rows) into the other card's landing slot, on the copy list
void TpEngine::send_part(l0::CmdList& copy, const PrefillBuffers& s, const PrefillBuffers& theirs, uint32_t slot,
                         uint32_t first, uint32_t rows) {
  if (!rows) return;
  std::byte* const landing = static_cast<std::byte*>(theirs.tp_landing->ptr()) + slot * (theirs.tp_landing->size() / 2);
  copy.copy(rows_at(landing, first, i8_sums_), rows_at(packed(s), first, i8_sums_),
            size_t(rows) * D::hidden * (i8_sums_ ? 1 : sizeof(uint16_t)));
  if (i8_sums_)
    copy.copy(scales_at(landing, part_rows(theirs), first), scales_at(packed(s), part_rows(s), first),
              size_t(rows) * kScales * sizeof(float));
}

uint32_t TpEngine::prefill(std::span<const uint32_t> ids, uint32_t cap, bool head, uint32_t reach,
                           const PromptWalk* over) {
  // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
  contract_assert(std::ranges::all_of(ids, [](uint32_t id) { return id < D::vocab; }));
  cap = std::min(cap, chunk_rows(ids.size()));
  if (over && over->rows != 0) cap = std::min(cap, over->rows / 2);   // two chunks in flight
  const bool hooked = over ? bool(over->at) : bool(block_hook_);
  const uint32_t base = position(), end = base + uint32_t(ids.size());
  prepare(end, "prefill");
  std::array<uint32_t*, 2> staging{};
  for (uint32_t r = 0; r < 2; ++r) {
    Engine& e = *cards_[r];
    staging[r] = static_cast<uint32_t*>(e.buffers_.prefill.ids->ptr());
    std::copy(ids.begin(), ids.end(), staging[r]);
    e.written_ = std::max(e.written_, end);
    e.prefill_end_ = over ? reach : std::max(end, reach);   // the DFlash 2 drafter's in-window rows
    e.empty_rings(base, e.prefill_end_);
    e.ctrl_->pos = end - 1;
    e.ctrl_->n_active = 1;
  }
  const std::array<size_t, 2> first{cards_[0]->kernels_.size(), cards_[1]->kernels_.size()};
  for (auto& e : cards_) e->begin_media_stage(media_rows(e->media_.get(), base, end, D::hidden));
  // B70_PREFILL_PROFILE=2: every launch timed on each card, by its stage; a card's device span against the time inside
  // its kernels is what it waited (for the other card's rows, its copy engine, the chunk ahead).
  const char* profile = std::getenv("B70_PREFILL_PROFILE");
  if (profile && std::strcmp(profile, "2") == 0)
    for (auto& e : cards_) {
      constexpr uint32_t kEvents = 1u << 18;
      e->profile_pool_ = std::make_unique<l0::EventPool>(e->ctx_, kEvents);
      e->profile_events_.reserve(kEvents);
    }
  const auto start = std::chrono::steady_clock::now();
  // With the prefix cache's hook every chunk ends at a snapshot point or the prompt's end (Engine::prefill's rule).
  std::vector<PrefillChunk> chunks;
  if (hooked) {
    for (uint32_t pos = base; pos < end;) {
      const uint32_t rows = prefill_chunk_rows(pos, end - pos, cap, true, kBlock, /*wide_stride=*/true,
                                               /*tail=*/0, /*grid=*/!over || over->to_end);
      chunks.push_back({pos, rows, lead().desc_.visits});
      pos += rows;
    }
  } else {
    chunks = prefill_chunks(lead().desc_, base, uint32_t(ids.size()), cap, prefill_rows_);
  }
  const auto n = uint32_t(chunks.size());
  std::vector<int> hook_of(n, -1);   // the chunk's mid-prompt snapshot point (a block end or the grid point), by its index
  std::vector<uint32_t> points;
  for (uint32_t j = 0; j < n; ++j) {
    const uint32_t at = chunks[j].position + chunks[j].rows;
    if (hooked && at < end && prefill_hook_point(at, end, kBlock)) {
      hook_of[j] = int(points.size());
      points.push_back(at);
    }
  }
  // Events: ready / sent / sent late (Engine::Crossing::late) a crossing and card, then each card's `shadowed` a hook.
  const uint32_t events = 6 * kCrossings * n + 2 * uint32_t(points.size());
  Engine& e0 = lead();
  if (!chunk_events_ || chunk_events_->size() < events) {
    chunk_events_ = std::make_unique<l0::SyncEventPool>(
        e0.ctx_, std::vector<const l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_}, events);
    chunk_events_->arrivals({&cards_[0]->ctx_, &cards_[1]->ctx_});   // the lists wait for each other's rows by these
  }
  auto& pool = *chunk_events_;
  for (uint32_t i = 0; i < events; ++i) pool.host_reset(i);
  pool.next_round();
  const auto ready = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(6 * (kCrossings * j + c) + r); };
  const auto sent = [&](uint32_t j, uint32_t c, uint32_t r) { return 6 * (kCrossings * j + c) + 2 + r; };
  const auto late = [&](uint32_t j, uint32_t c, uint32_t r) { return 6 * (kCrossings * j + c) + 4 + r; };
  const auto shadowed = [&](uint32_t h, uint32_t r) { return 6 * kCrossings * n + 2 * h + r; };
  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]) compute_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(cards_[r]->ctx_));
    if (!copy_[r]) copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  }
  // release every list waiting on an event that will not come; true when every list, the hooks' KV stores too, ended
  const auto drain = [&] {
    for (uint32_t i = 0; i < events; ++i) pool.host_signal(i);
    bool idle = pool.release_arrivals(prefill_timeout_ns_);
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), cards_[r]->kv_store_.get()})
        if (l) idle = l->host_synchronize(prefill_timeout_ns_) && idle;
    return idle;
  };
  // every list ended by itself: a unit in flight waits only for rows whose send is recorded too
  const auto at_rest = [&] {   // the first list that runs out of time ends the wait: the events are released next
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), cards_[r]->kv_store_.get()})
        if (l && !l->host_synchronize(prefill_timeout_ns_)) return false;
    return true;
  };

  // Each chunk's walk on each card, its units recorded so far, the crossing its last unit left.
  struct Lane {
    std::array<Engine::PrefillWalk, 2> walk;
    std::array<Engine::Crossing, 2> crossing{};
    uint32_t units = 0;
    bool done = false;
  };
  std::vector<Lane> lanes;
  lanes.reserve(n);
  for (uint32_t j = 0; j < n; ++j) {
    const bool last = head && j + 1 == n;
    std::array<Engine::PrefillWalk, 2> walk{
        cards_[0]->prefill_walk(chunks[j], staging[0] + (chunks[j].position - base), last,
                                j % 2 ? cards_[0]->buffers_.prefill_b : cards_[0]->buffers_.prefill),
        cards_[1]->prefill_walk(chunks[j], staging[1] + (chunks[j].position - base), last,
                                j % 2 ? cards_[1]->buffers_.prefill_b : cards_[1]->buffers_.prefill)};
    lanes.push_back({walk});
  }
  uint32_t stored = 0;   // the hooks called
  const auto store = [&] {
    const uint32_t h = stored++;
    if (!pool.host_wait(shadowed(h, 0), prefill_timeout_ns_) || !pool.host_wait(shadowed(h, 1), prefill_timeout_ns_)) {
      drain();
      fail("the prompt chunk ending at " + std::to_string(points[h]) + " did not finish");
    }
    shadow_ = int(h % 2);
    shadow_pos_ = points[h];
    for (auto& e : cards_) e->committed_ = points[h];   // what the hook stores
    overlap_kv_ = true;
    try {
      if (over) over->at(points[h]);
      else block_hook_(points[h], points[h] % kBlock == 0);
    } catch (...) {
      shadow_ = -1;
      overlap_kv_ = false;
      throw;   // the walk's catch settles both cards: the chunks past the snapshot point ran on
    }
    shadow_ = -1;
    overlap_kv_ = false;
    for (auto& e : cards_) e->committed_ = base;
  };
  // An all-reduce's row ranges (first, count) card r sums, which are the ones the other card sends it: every row, or
  // on a split chunk the rows the card's glue and commit read (Engine::Crossing::half).
  const auto sum_ranges = [](const Engine::Crossing& x, uint32_t r) -> std::array<std::pair<uint32_t, uint32_t>, 2> {
    if (!x.half) return {{{0, x.rows}, {0, 0}}};
    return Engine::tp_sum_rows(x.rows, x.half, r);
  };
  // One unit of chunk j on both cards.
  const auto unit = [&](uint32_t j) {
    Lane& lane = lanes[j];
    const uint32_t u = lane.units++;
    const int hook = hook_of[j];
    // the unit after a visit's experts' all-reduce: that visit's convolution and commit run first
    const int32_t ended = u ? lane.crossing[0].mlp_visit : -1;
    if (hook >= 0 && ended == 0)   // its first shadow copy follows: shadow hook % 2 must be stored
      while (stored + 2 <= uint32_t(hook)) store();
    for (uint32_t r = 0; r < 2; ++r) {
      if (!walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
        throw std::runtime_error("Inkling tp: the walk stopped (throw_in_walk)");
      Engine& e = *cards_[r];
      auto& list = *compute_[r];
      auto& walk = lane.walk[r];
      if (u) {   // crossing u - 1: both cards' rows in; an all-reduce sums them, card 0's first
        const uint32_t c = u - 1;
        const auto& x = lane.crossing[r];
        l0::wait_rows(list, pool, r, sent(j, c, 1 - r));
        // This card's own rows: on a split chunk nothing writes them again before the other card, having read them,
        // sends its next rows; without the split, and in the last visit (the next chunk takes the lane), wait for the
        // copy.
        const bool split = x.half || !x.part;
        if (!split || walk.visit + 1 >= walk.chunk.visits.size()) {
          l0::wait_rows(list, pool, r, sent(j, c, r));
          if (x.has_late()) l0::wait_rows(list, pool, r, late(j, c, r));
        }
        if (x.has_late()) walk.late = late(j, c, 1 - r), walk.late_rows = &pool, walk.card = r;
        if (x.part) {
          for (const auto& [first, rows] : sum_ranges(x, r)) add_parts(r, e, list, *walk.s, c % 2, x.sum, first, rows);
        }
      }
      if (walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
        throw std::runtime_error("Inkling tp: the walk stopped (throw_in_walk)");
      const auto crossing = e.record_prefill_part(list, walk);
      // The visit whose all-reduce this unit began with just ended (its experts' convolution and commit): its state
      // slots into the block end's shadow; after the last unit, the last visit's and the drafter's.
      if (hook >= 0 && ended >= 0) e.record_visit_shadow(list, uint32_t(ended), uint32_t(hook) % 2);
      if (crossing) {
        Engine::Crossing x = *crossing;
        const uint32_t c = u;
        Engine& peer = *cards_[1 - r];
        const auto& theirs = j % 2 ? peer.buffers_.prefill_b : peer.buffers_.prefill;
        // the part's rows packed behind them: what crosses and what this card sums
        const auto pack = [&](uint32_t first, uint32_t rows) { pack_part(e, list, *walk.s, x.part, first, rows); };
        const auto theirs_rows = sum_ranges(x, 1 - r);   // the rows the other card sums, into its landing
        if (x.part)
          for (const auto& [first, rows] : theirs_rows) pack(first, rows);
        list.barrier_signal(ready(j, c, r));
        copy_[r]->wait_event(ready(j, c, r));
        if (x.part) {
          for (const auto& [first, rows] : theirs_rows) send_part(*copy_[r], *walk.s, theirs, c % 2, first, rows);
        } else {   // this card's rows of the glue's output (and their route rows), into the other card's same place
          const PrefillBuffers& mine = *walk.s;
          for (uint32_t i = 0; i < x.ranges; ++i) {
            if (x.has_late() && i == x.late) l0::rows_left(*copy_[r], pool, r, sent(j, c, r));
            const auto [from, bytes] = x.gather[i];
            const auto* p = static_cast<const std::byte*>(from);
            void* to = nullptr;
            for (const auto member : {&PrefillBuffers::inputs, &PrefillBuffers::draft_taps, &PrefillBuffers::routes,
                                      &PrefillBuffers::messages, &PrefillBuffers::int8_scales,
                                      &PrefillBuffers::projections, &PrefillBuffers::full_taps}) {
              const auto& own = mine.*member;
              const auto* base = own ? static_cast<const std::byte*>(own->ptr()) : nullptr;
              if (base && p >= base && p + bytes <= base + own->size())
                to = static_cast<std::byte*>((theirs.*member)->ptr()) + (p - base);
            }
            contract_assert(to != nullptr);
            copy_[r]->copy(to, from, bytes);
          }
        }
        l0::rows_left(*copy_[r], pool, r, x.has_late() ? late(j, c, r) : sent(j, c, r));
        if (x.more) x = e.record_prefill_part(list, walk).value();
        if (x.part && x.half) {   // the rows only this card sums, while the others cross
          if (r == 0) pack(0, x.half - 3);
          else pack(x.half, x.rows - 3 - x.half);
        }
        lane.crossing[r] = x;
      } else {
        contract_assert(walk.done);
        if (hook >= 0) {
          e.record_visit_shadow(list, D::visit_count, uint32_t(hook) % 2);
          list.barrier_signal(pool.handle(shadowed(uint32_t(hook), r)));
        }
      }
    }
    lane.done = lane.walk[0].done;
  };
  // Whatever leaves the walk (a kernel binary missing at its first use, a refused append, a wait that ran out, the
  // hook's stop) leaves chunks in flight over the request's rings and histories: its state is lost, and every list is
  // waited for before the error goes on. Once both cards are idle no crossing is open (the steps' counters are not the
  // prompt pass's) and the other requests go on; lists that did not end are waited for again before the next call.
  uint32_t run = n;   // the chunks that run: fewer once the walk is stopped
  try {
    // The leading chunk and the one behind it; the next chunk takes the leader's lane once the leader is done.
    uint32_t lead_j = 0, lag_j = 1;
    while (lead_j < run) {
      Lane& lead_lane = lanes[lead_j];
      if (!lead_lane.done) unit(lead_j);
      if (lag_j < run) {
        Lane& lag = lanes[lag_j];
        // every visit its next unit reaches committed by the leader first (caches, rings, histories): its own, and on a
        // chunk too short to split its glue rows, past its experts' all-reduce, the next visit too - that unit runs on
        // through the next visit's attention (a split chunk stops at the next visit's gather). A split leader's visit
        // count moves on at that gather, before the visit's keys: a 52-row tail behind an 832-row chunk read the keys
        // and histories of a visit the leader had not written (9,076 ids, the last 52 rows' caches differed)
        const auto& w = lag.walk[0];
        const size_t reach = w.visit + (w.phase == 2 && Engine::tp_split_rows(w.chunk.rows) == 0 ? 1 : 0);
        if (!lag.done && (lead_lane.done || reach < lead_lane.walk[0].visit)) unit(lag_j);
      }
      if (lead_lane.done) {
        lead_j = lag_j;
        lag_j = lag_j + 1;
        if (over && run == n && lead_j < n && over->stop()) run = lanes[lead_j].units != 0 ? lag_j : lead_j;
      }
    }
    while (stored < points.size() && points[stored] <= chunks[run - 1].position + chunks[run - 1].rows) store();
    for (uint32_t r = 0; r < 2; ++r)
      if (!compute_[r]->host_synchronize(prefill_timeout_ns_) || !copy_[r]->host_synchronize(prefill_timeout_ns_)) {
        drain();
        fail("the prompt pass did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000) + " ms");
      }
    for (auto& e : cards_)
      if (e->kv_store_) e->kv_store_->host_synchronize();   // the mid-prompt KV stores, beside the chunks after them
  } catch (...) {
    shadow_ = -1;
    overlap_kv_ = false;
    lost_[selected()] = true;
    bool idle = false;
    try {   // the lists end by themselves; the events are released only for one that does not
      idle = at_rest() || drain();
    } catch (...) {
    }
    if (!idle) broken_ = true;
    for (uint32_t r = 0; idle && r < 2; ++r)
      while (cards_[r]->kernels_.size() > first[r]) cards_[r]->kernels_.pop_back();
    throw;
  }
  const double wall = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
  for (uint32_t r = 0; r < 2; ++r)
    if (cards_[r]->profile_pool_)
      cards_[r]->report_profile(
          "tp card " + std::to_string(r) + " prompt profile: " + std::to_string(ids.size()) + " ids", wall);
  for (uint32_t r = 0; r < 2; ++r)
    while (cards_[r]->kernels_.size() > first[r]) cards_[r]->kernels_.pop_back();
  const uint32_t at = chunks[run - 1].position + chunks[run - 1].rows;   // `end`, or where the walk was stopped
  if (run < n) head = false;
  set_position(at, 0);
  prefill_logits_ = head;
  if (!head) {
    for (auto& e : cards_) e->ctrl_->pos = at;
    return 0;
  }
  if (lead().ctrl_->out_token[0] != cards_[1]->ctrl_->out_token[0])
    fail("the two cards' first ids differ after the prompt pass");
  if (block_hook_) block_hook_(end, end % kBlock == 0);   // the prompt's end: its first id chosen
  return lead().ctrl_->out_token[0];
}

void TpEngine::prefill_runs(std::span<const Engine::PrefillRunIn> runs, uint32_t pass_cap) {
  auto bad = [](const std::string& what) { throw std::runtime_error("inkling2::TpEngine::prefill_runs: " + what); };
  const uint32_t lane_cap = chunk_rows(prefill_rows_);
  std::vector<CallRun> in;
  for (const Engine::PrefillRunIn& r : runs) {
    if (r.slot < slots()) select(r.slot);
    in.push_back({r.slot, position(), r.n, 0});
  }
  if (const std::string why = call_error(in, call_rules(slots(), lane_cap), max_len()); !why.empty()) bad(why);
  if (pass_heads_.size() != slots()) pass_heads_.assign(slots(), PassHead{});
  if (runs.size() == 1) {   // one request: prefill() of its ids (its head in the walk)
    const Engine::PrefillRunIn& r = runs[0];
    select(r.slot);
    const uint32_t end = position() + r.n;
    const uint32_t first = prefill({r.ids, r.n}, pass_cap != 0 ? std::min(pass_cap, prefill_rows_) : prefill_rows_,
                                   r.last, r.reach, r.walk);
    pass_heads_[r.slot] = r.last && position() == end ? PassHead{end, 0, UINT32_MAX, first, true} : PassHead{};
    return;
  }
  if (block_hook_) bad("a block hook is set");
  // each run's rows into chunk A in order (the one that does not fit split on the 64-grid), the rest into chunk B
  using Part = CallPart;
  std::array<std::vector<Part>, 2> parts;
  std::vector<uint32_t> base(runs.size());
  for (size_t k = 0; k < runs.size(); ++k) {   // every run checked and placed before any takes pages
    const Engine::PrefillRunIn& r = runs[k];
    need_state(r.slot);
    select(r.slot);
    if (pending() != 0) bad("request " + std::to_string(r.slot) + "'s last step is not committed");
    // TODO(gcc17): GCC 16.2 drops a lone contract_assert in a loop body; recheck and go back to the plain form
    contract_assert(std::all_of(r.ids, r.ids + r.n, [](uint32_t id) { return id < D::vocab; }));
    base[k] = position();
  }
  if (!two_passes(in, lane_cap, pass_cap, parts)) bad("the runs do not fit two chunks of " + std::to_string(lane_cap) + " rows");
  for (size_t k = 0; k < runs.size(); ++k) {
    select(runs[k].slot);
    prepare(base[k] + runs[k].n, "prefill");
    for (auto& e : cards_) {
      e->written_ = std::max(e->written_, base[k] + runs[k].n);
      e->empty_rings(base[k], std::max(base[k] + runs[k].n, runs[k].reach));
    }
  }
  const uint32_t n = parts[1].empty() ? 1 : 2;
  std::array<uint32_t, 2> fill{};   // the chunks' rows
  for (uint32_t j = 0; j < n; ++j) fill[j] = parts[j].back().row0 + parts[j].back().rows;
  std::array<uint32_t*, 2> staging{};
  std::array<std::vector<std::vector<Engine::PassRun>>, 2> pass;   // [card][chunk]
  for (uint32_t r = 0; r < 2; ++r) {
    Engine& e = *cards_[r];
    staging[r] = static_cast<uint32_t*>(e.buffers_.prefill.ids->ptr());
    pass[r].resize(n);
  }
  for (uint32_t j = 0; j < n; ++j)
    for (const Part& t : parts[j]) {
      select(runs[t.k].slot);
      for (uint32_t r = 0; r < 2; ++r) {
        std::copy(runs[t.k].ids + (t.pos - base[t.k]), runs[t.k].ids + (t.pos - base[t.k]) + t.rows,
                  staging[r] + j * fill[0] + t.row0);
        pass[r][j].push_back(
            {t.row0, t.rows, t.pos, std::max(base[t.k] + runs[t.k].n, runs[t.k].reach), cards_[r]->view_,
             cards_[r]->media_.get()});
      }
    }
  const std::array<size_t, 2> first{cards_[0]->kernels_.size(), cards_[1]->kernels_.size()};
  for (uint32_t r = 0; r < 2; ++r) {
    uint64_t image_rows = 0;
    for (const std::vector<Engine::PassRun>& chunk : pass[r])
      for (const Engine::PassRun& p : chunk)
        image_rows += media_rows(p.media, p.position, p.position + p.rows, D::hidden);
    cards_[r]->begin_media_stage(image_rows);
  }
  const uint32_t events = 4 * kCrossings * n;
  Engine& e0 = lead();
  if (!chunk_events_ || chunk_events_->size() < events) {
    chunk_events_ = std::make_unique<l0::SyncEventPool>(
        e0.ctx_, std::vector<const l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_}, events);
    chunk_events_->arrivals({&cards_[0]->ctx_, &cards_[1]->ctx_});   // the lists wait for each other's rows by these
  }
  auto& pool = *chunk_events_;
  for (uint32_t i = 0; i < events; ++i) pool.host_reset(i);
  pool.next_round();
  const auto ready = [&](uint32_t j, uint32_t c, uint32_t r) { return pool.handle(4 * (kCrossings * j + c) + r); };
  const auto sent = [&](uint32_t j, uint32_t c, uint32_t r) { return 4 * (kCrossings * j + c) + 2 + r; };
  for (uint32_t r = 0; r < 2; ++r) {
    if (!compute_[r]) compute_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_async(cards_[r]->ctx_));
    if (!copy_[r]) copy_[r] = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(cards_[r]->ctx_));
  }
  // release every list waiting on an event that will not come; true when every list ended
  const auto drain = [&] {
    for (uint32_t i = 0; i < events; ++i) pool.host_signal(i);
    bool idle = pool.release_arrivals(prefill_timeout_ns_);
    for (uint32_t r = 0; r < 2; ++r) {
      idle = compute_[r]->host_synchronize(prefill_timeout_ns_) && idle;
      idle = copy_[r]->host_synchronize(prefill_timeout_ns_) && idle;
    }
    return idle;
  };
  // every list ended by itself: a unit in flight waits only for rows whose send is recorded too
  const auto at_rest = [&] {   // the first list that runs out of time ends the wait: the events are released next
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get()})
        if (!l->host_synchronize(prefill_timeout_ns_)) return false;
    return true;
  };
  struct Lane {
    std::array<Engine::PrefillWalk, 2> walk;
    std::array<Engine::Crossing, 2> crossing{};
    uint32_t units = 0;
    bool done = false;
  };
  std::vector<Lane> lanes;
  for (uint32_t j = 0; j < n; ++j) {
    std::array<Engine::PrefillWalk, 2> walk{
        cards_[0]->prefill_walk(PrefillChunk{parts[j][0].pos, fill[j], lead().desc_.visits}, staging[0] + j * fill[0],
                                false, j % 2 ? cards_[0]->buffers_.prefill_b : cards_[0]->buffers_.prefill),
        cards_[1]->prefill_walk(PrefillChunk{parts[j][0].pos, fill[j], lead().desc_.visits}, staging[1] + j * fill[0],
                                false, j % 2 ? cards_[1]->buffers_.prefill_b : cards_[1]->buffers_.prefill)};
    lanes.push_back({walk});
  }
  // a chunk of several runs takes the walk's several-requests form; a chunk of one run is that request's chunk at its
  // own position, read through its buffers (view_ and prefill_end_ while its units record)
  for (uint32_t j = 0; j < n; ++j)
    for (uint32_t r = 0; r < 2; ++r)
      lanes[j].walk[r].runs = pass[r][j];   // one run too: its glue on every row (no split), its own buffers
  const auto unit = [&](uint32_t j) {
    Lane& lane = lanes[j];
    const uint32_t u = lane.units++;
    for (uint32_t r = 0; r < 2; ++r) {
      if (!walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
        throw std::runtime_error("Inkling tp: the walk stopped (throw_in_walk)");
      Engine& e = *cards_[r];
      auto& list = *compute_[r];
      auto& walk = lane.walk[r];
      if (u) {
        const uint32_t c = u - 1;
        const auto& x = lane.crossing[r];
        l0::wait_rows(list, pool, r, sent(j, c, 1 - r));
        l0::wait_rows(list, pool, r, sent(j, c, r));
        if (x.part) add_parts(r, e, list, *walk.s, c % 2, x.sum, 0, x.rows);
      }
      // a single run's chunk reads its request's buffers (the walk's view_): select it on this card
      const Engine::View saved = e.view_;
      const uint32_t saved_end = e.prefill_end_;
      if (walk.runs.size() == 1) {   // the single-run form reads the selected request's: this run's
        e.view_ = pass[r][j][0].view;
        e.prefill_end_ = pass[r][j][0].end;
      }
      if (walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
        throw std::runtime_error("Inkling tp: the walk stopped (throw_in_walk)");
      const auto crossing = e.record_prefill_part(list, walk);
      e.view_ = saved;
      e.prefill_end_ = saved_end;
      if (crossing) {
        contract_assert(crossing->part && !crossing->half);   // every row on both cards
        lane.crossing[r] = *crossing;
        const uint32_t c = u;
        Engine& peer = *cards_[1 - r];
        const auto& theirs = j % 2 ? peer.buffers_.prefill_b : peer.buffers_.prefill;
        pack_part(e, list, *walk.s, crossing->part, 0, crossing->rows);
        list.barrier_signal(ready(j, c, r));
        copy_[r]->wait_event(ready(j, c, r));
        send_part(*copy_[r], *walk.s, theirs, c % 2, 0, crossing->rows);
        l0::rows_left(*copy_[r], pool, r, sent(j, c, r));
      } else {
        contract_assert(walk.done);
      }
    }
    lane.done = lane.walk[0].done;
  };
  // Whatever leaves the walk leaves chunks in flight over every run's request: their state is lost, each card's view
  // goes back to the selected request's, and every list is waited for before the error goes on.
  const std::array<Engine::View, 2> views{cards_[0]->view_, cards_[1]->view_};
  const std::array<uint32_t, 2> ends{cards_[0]->prefill_end_, cards_[1]->prefill_end_};
  try {
    uint32_t lead_j = 0, lag_j = 1;
    while (lead_j < n) {
      Lane& lead_lane = lanes[lead_j];
      if (!lead_lane.done) unit(lead_j);
      if (lag_j < n) {
        Lane& lag = lanes[lag_j];
        if (!lag.done && (lead_lane.done || lag.walk[0].visit < lead_lane.walk[0].visit)) unit(lag_j);
      }
      if (lead_lane.done) {
        lead_j = lag_j;
        lag_j = lag_j + 1;
      }
    }
    for (uint32_t r = 0; r < 2; ++r)
      if (!compute_[r]->host_synchronize(prefill_timeout_ns_) || !copy_[r]->host_synchronize(prefill_timeout_ns_)) {
        drain();
        fail("the prompt pass did not finish within " + std::to_string(prefill_timeout_ns_ / 1000000) + " ms");
      }
  } catch (...) {
    for (uint32_t r = 0; r < 2; ++r) {
      cards_[r]->view_ = views[r];
      cards_[r]->prefill_end_ = ends[r];
    }
    for (const Engine::PrefillRunIn& r : runs) lost_[r.slot] = true;
    bool idle = false;
    try {   // the lists end by themselves; the events are released only for one that does not
      idle = at_rest() || drain();
    } catch (...) {
    }
    if (!idle) broken_ = true;
    for (uint32_t r = 0; idle && r < 2; ++r)
      while (cards_[r]->kernels_.size() > first[r]) cards_[r]->kernels_.pop_back();
    throw;
  }
  for (uint32_t r = 0; r < 2; ++r)
    while (cards_[r]->kernels_.size() > first[r]) cards_[r]->kernels_.pop_back();
  // each request at its end; an ending request's head row (its last part's chunk and row)
  for (size_t k = 0; k < runs.size(); ++k) {
    select(runs[k].slot);
    const uint32_t end = base[k] + runs[k].n;
    set_position(end, 0);
    for (auto& e : cards_) e->ctrl_->pos = end;
    prefill_logits_ = false;
    PassHead h{};
    for (uint32_t j = 0; j < n; ++j)
      for (const Part& t : parts[j])
        if (t.k == k) h = PassHead{end, j, t.row0 + t.rows - 1, 0, false};
    pass_heads_[runs[k].slot] = runs[k].last ? h : PassHead{};
  }
}

uint32_t TpEngine::prefill_head(uint32_t slot) {
  PassHead h = pass_heads_.at(slot);
  pass_heads_[slot] = PassHead{};
  select(slot);
  if (h.walked) return h.first;
  if (h.row == UINT32_MAX)
    throw std::logic_error("inkling2::TpEngine::prefill_head: slot " + std::to_string(slot) +
                           " has no ending run from the last prefill_runs");
  for (auto& e : cards_) e->head_from_row(h.chunk % 2 ? e->buffers_.prefill_b : e->buffers_.prefill, h.row, h.end);
  set_position(h.end, 0);
  for (auto& e : cards_) e->ctrl_->pos = h.end;
  prefill_logits_ = true;
  if (lead().ctrl_->out_token[0] != cards_[1]->ctrl_->out_token[0])
    fail("the two cards' first ids differ after the prompt pass");
  return lead().ctrl_->out_token[0];
}

}  // namespace runtime::inkling2
