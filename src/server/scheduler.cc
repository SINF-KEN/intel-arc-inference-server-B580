#include "server/scheduler.h"

#include "common/card_fault.h"
#include "common/beside_wait.h"
#include "common/host_memory.h"
#include "common/round_parts.h"
#include "runtime/prefill_chunks.h"
#include "server/grammar.h"
#include "server/prompt_lookup.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <condition_variable>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <deque>
#include <format>
#include <functional>
#include <limits>
#include <mutex>
#include <numeric>
#include <print>
#include <ranges>
#include <set>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#include <utility>

namespace server {
namespace {
double ms_since(std::chrono::steady_clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}
}  // namespace

// ---- PrefixSlots: prefix cache per slot ---------------------------------------------------------

PrefixSlots::PrefixSlots(BatchEngineIface& engine, size_t budget_bytes, HostAlloc& alloc, const DiskConfig* disk,
                         bool recompute_answers, uint64_t host_low)
    : engine_(engine),
      alloc_(alloc),
      recompute_(recompute_answers),
      cache_(budget_bytes, engine.state_bytes(), PrefixCache::KvBytesFn([this](uint32_t n) {
               return engine_.kv_bytes(n);
             }),
             engine.block(), alloc, /*hash=*/{}, store_root(engine.kv_form(), engine.drafter_key()),
             engine.head_bytes(), engine.restore_grid()),
      slots_(engine.slots()) {
  cache_.set_host_low(host_low);
  cache_.prompt_pass_only(recompute_);
  if (disk != nullptr) cache_.enable_disk(*disk);
}

uint32_t PrefixSlots::match(uint32_t slot, const std::vector<uint32_t>& prompt) {
  const Slot& s = slots_.at(slot);
  if (!s.valid) return 0;
  const size_t n = std::min(prompt.size(), s.resident.size());
  uint32_t lcp = 0;
  while (lcp < n && prompt[lcp] == s.resident[lcp]) ++lcp;
  return lcp;
}

uint32_t PrefixSlots::begin(uint32_t slot, const std::vector<uint32_t>& prompt, const Sampling* whole,
                            const Sampling* masked) {
  settle();
  Slot& s = slots_.at(slot);
  s.report = {};
  const auto t_plan = std::chrono::steady_clock::now();
  // a resident prompt alone (no id fed) off the grid is not continued: the prompt restores its grid snapshot instead;
  // recompute_answers: neither is a session decode wrote into, and only its prompt-pass rows count as on the card
  const bool on_grid = s.resident.size() % engine_.restore_grid() == 0;
  PrefixCache::Plan plan =
      recompute_ && s.decoded
          ? cache_.plan(prompt, std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + s.pass_end), s.valid,
                        whole != nullptr, false)
          : cache_.plan(prompt, s.resident, s.valid, whole != nullptr, recompute_ ? on_grid : s.decoded || on_grid);
  // The MTP head's row at a position pairs it with the id behind it: where the two texts part at the end of the rows kept,
  // the last of them is the old text's, and the prompt pass from a point further on does not write it again
  if (const uint32_t common = match(slot, prompt);
      plan.kind == PrefixCache::Plan::Restore && plan.restart > common && common != 0 && plan.kv_from == common) {
    cache_.release();
    plan = cache_.plan(prompt, std::vector<uint32_t>(s.resident.begin(), s.resident.begin() + common - 1), true,
                       whole != nullptr, false);
  }
  const size_t ids = std::hash<std::string_view>{}(
      {reinterpret_cast<const char*>(prompt.data()), prompt.size() * sizeof(uint32_t)});
  const auto known = std::ranges::find(seen_, ids);
  s.again = known != seen_.end();
  if (s.again) seen_.erase(known);
  seen_.push_front(ids);
  if (seen_.size() > kSeen) seen_.pop_back();
  s.whole = false;
  s.report.kind = plan.kind;
  s.report.restart = plan.restart;
  s.report.disk_entries = plan.disk_entries;
  s.report.disk_bytes = plan.disk_bytes;
  s.report.disk_ms = plan.disk_ms;
  s.report.plan_ms = ms_since(t_plan);
  const auto t_restore = std::chrono::steady_clock::now();
  if (plan.disk_entries != 0)
    std::print(stderr, "prefix: slot {:d} read {:d} entries ({:.1f} MB) back from disk in {:.1f} ms\n", slot,
               plan.disk_entries, plan.disk_bytes / 1e6, plan.disk_ms);
  // an evicted session's entries are held no longer once it comes back (plan() pinned what it restores).
  for (auto it = held_.begin(); it != held_.end();) {
    const bool back = it->ids.size() <= prompt.size() && std::equal(it->ids.begin(), it->ids.end(), prompt.begin());
    if (!back) {
      ++it;
      continue;
    }
    cache_.unkeep(it->handle);
    it = held_.erase(it);
  }
  s.valid = false;
  try {
    if (plan.kind == PrefixCache::Plan::Cold) {
      engine_.reset(slot);
    } else if (plan.kind == PrefixCache::Plan::Restore) {
      engine_.load_state(slot, plan.state, plan.restart);
      (void)engine_.keep_pages(slot, std::min(plan.restart, plan.kv_from));   // the rows on the card the prompt goes on from
      // a whole block another slot's session holds on this card is shared (its page mapped, read-only
      // until one of them writes there) instead of copied in from host memory. The donor's ids must also agree on the
      // id after the block when the restore goes past it - the MTP head's KV row at the block's last position pairs
      // it with that id.
      uint32_t shared = 0, donor = 0;
      for (const auto& run : plan.kv) {
        const uint32_t blk = cache_.block();
        if (run.begin % blk == 0 && run.end - run.begin == blk) {
          const int d = donor_of(slot, prompt, run.end < plan.restart ? run.end + 1 : run.end);
          if (d >= 0 && engine_.share_page(slot, run.begin / blk, uint32_t(d))) {
            ++shared;
            donor = uint32_t(d);
            continue;
          }
        }
        engine_.load_kv(slot, run.begin, run.end, run.host);
        s.report.kv_bytes += engine_.kv_bytes(run.end - run.begin);
      }
      if (shared != 0)
        std::print(stderr, "prefix: slot {:d} shares {:d} KV pages with slot {:d} (no copy from host memory)\n", slot,
                   shared, donor);
      if (plan.head) engine_.load_head(slot, plan.head, *whole, masked);   // the prompt's end, the first id pending
    }
  } catch (...) {
    cache_.release();
    throw;
  }
  cache_.release();
  s.report.restore_ms = ms_since(t_restore);
  s.resident.assign(prompt.begin(), prompt.begin() + plan.restart);
  s.prompt = prompt;
  s.valid = true;
  s.decoded = false;
  s.pass_end = plan.restart;
  s.system_at = 0;
  if (plan.kind != PrefixCache::Plan::Continue) s.ring_from = plan.ring_from;
  return plan.restart;
}

uint32_t PrefixSlots::system_point(uint32_t slot, uint32_t system, uint32_t pass_end) {
  Slot& s = slots_.at(slot);
  const uint32_t at = runtime::system_end_point(system, cache_.block(), cache_.grid());
  const bool again = cache_.used(s.prompt, at);   // an earlier chat had this system prompt and these tools
  s.system_at = again ? runtime::system_point(at, uint32_t(s.resident.size()), pass_end, cache_.block(), cache_.grid()) : 0;
  return s.system_at;
}

void* PrefixSlots::prompt_end(uint32_t slot, bool alone) {
  Slot& s = slots_.at(slot);
  const size_t bytes = engine_.head_bytes();
  s.whole = bytes != 0 && s.valid && (alone || s.again);
  if (!s.whole) return nullptr;
  if (s.head == nullptr) s.head = alloc_.alloc(bytes);
  s.whole = s.head != nullptr;
  return s.head;
}

// a slot other than `slot` whose resident session holds prompt[0:upto] (-1: none).
int PrefixSlots::donor_of(uint32_t slot, const std::vector<uint32_t>& prompt, uint32_t upto) const {
  for (uint32_t q = 0; q < slots_.size(); ++q) {
    const Slot& k = slots_[q];
    // recompute_answers: a page the prompt pass wrote, not decode
    if (q == slot || !k.valid || k.resident.size() < upto || prompt.size() < upto || (recompute_ && k.pass_end < upto))
      continue;
    if (engine_.overlaps_prefill() && engine_.card_of(q) != engine_.card_of(slot)) continue;   // pages never cross cards
    if (std::equal(prompt.begin(), prompt.begin() + upto, k.resident.begin())) return int(q);
  }
  return -1;
}

void PrefixSlots::prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) {
  Slot& s = slots_.at(slot);
  if (!s.valid) return;
  s.resident.assign(s.prompt.begin(), s.prompt.begin() + end);
  s.pass_end = end;
  const uint32_t g = cache_.grid();
  // a block end, the grid point, the end of the system prompt and tools, --prefix-split-last's prompt end (len - 1,
  // restored there wherever it sits), and the prompt's end with its head image (prompt_end); without one a prompt end
  // off the grid is never a restore point, so it is not stored
  const bool split_end = last && end != s.prompt.size(), head = s.whole && end == s.prompt.size();
  if (end % cache_.block() == 0 || end == runtime::restore_grid_point(pass_end, g) ||
      (engine_.pass_snaps() && runtime::is_tail_sub_block(end, pass_end, cache_.block(), g)) || end == s.system_at || split_end || head)
    store(slot, end, split_end && !recompute_, /*request_end=*/false, head);
}

void PrefixSlots::passing(uint32_t slot, uint32_t end, uint32_t pass_end) {
  passing_ = true;
  try {
    prefilled(slot, end, false, pass_end);
  } catch (...) {
    passing_ = false;
    throw;
  }
  passing_ = false;
}

void PrefixSlots::prefilled_snap(uint32_t slot, uint32_t end, uint32_t pass_end) {
  Slot& s = slots_.at(slot);
  if (!s.valid) return;
  s.resident.assign(s.prompt.begin(), s.prompt.begin() + end);
  s.pass_end = end;
  const uint32_t g = cache_.grid();
  if (end > 0 && end < pass_end && (end % cache_.block() == 0 || (g > 1 && end % g == 0)))
    store(slot, end, false, /*request_end=*/false);
}

void PrefixSlots::fed(uint32_t slot, uint32_t id) {
  Slot& s = slots_.at(slot);
  if (s.valid) {
    s.resident.push_back(id);
    s.decoded = true;
  }
}

void PrefixSlots::end(uint32_t slot) {
  Slot& s = slots_.at(slot);
  if (!s.valid) return;
  const uint32_t pos = engine_.pos(slot);   // the engine's pos is the truth
  if (s.resident.size() > pos) s.resident.resize(pos);
  if (s.resident.size() != pos) {
    std::print(stderr, "prefix cache: slot {:d}'s request end not stored: the cache saw {:d} ids, the slot holds {:d}\n",
               slot, s.resident.size(), pos);
    s.valid = false;
    return;
  }
  if (recompute_ && s.decoded) return;   // the prompt pass's snapshots are stored already; decode's rows never are
  store(slot, pos, s.decoded, /*request_end=*/true);
  if (open_.empty() || open_.back().slot != slot) stored(slot, pos);   // else settle() says it
}

void PrefixSlots::settle() {
  if (open_.empty()) return;
  const std::vector<Open> open = std::exchange(open_, {});
  bool done = true;
  try {
    engine_.snap_beside_wait();
  } catch (const std::exception& e) {
    done = false;
    std::print(stderr, "prefix cache: {:d} snapshots not stored: {}\n", open.size(), e.what());
  }
  for (const Open& o : open) {
    if (done) {
      cache_.commit(o.entries, /*past_queue=*/!o.request_end);
    } else {   // a copy may still write there: no other entry gets that memory
      cache_.abandon(o.entries);
      slots_[o.slot].valid = false;
    }
  }
  cache_.release();
  if (done)
    for (const Open& o : open)
      if (o.request_end) stored(o.slot, o.end);
}

void PrefixSlots::settle_ended() {
  if (open_.empty()) return;
  bool ended = true;
  try {
    ended = engine_.snap_beside_done();
  } catch (const std::exception&) {   // settle() says it
  }
  if (ended) settle();
}

void PrefixSlots::stored(uint32_t slot, uint32_t pos) const {
  const Slot& s = slots_.at(slot);
  if (!s.valid || s.resident.size() < pos) return;
  bool snap = false;
  const uint32_t blocks = cache_.holds(s.resident, pos, &snap);
  if (!snap)   // a store that did not fit (or no store at all): say so, a later turn will prefill again
    std::print(stderr, "prefix cache: slot {:d}'s request end ({:d} ids) not stored: {:d} of its {:d} blocks and no "
                       "snapshot; the store has {:d} entries, {:.2f} of {:.2f} GB\n",
               slot, pos, blocks, pos / cache_.block(), cache_.entries(), cache_.bytes_used() / 1e9,
               cache_.budget() / 1e9);
}

void PrefixSlots::fail(uint32_t slot) { slots_.at(slot).valid = false; }

uint32_t PrefixSlots::evict(uint32_t slot, uint32_t upto) {
  settle();
  Slot& s = slots_.at(slot);
  uint32_t restore_at = 0;
  // Given up for a request that continues only resident[0:upto): that request restores at once (begin pins what it
  // restores) and nothing past upto is ever restored by a prompt that ends before it (a recurrent state does not
  // rewind) - held, the session's end would only push out the snapshots other prompts restore from.
  if (s.valid && upto >= s.resident.size()) {
    const uint64_t h = cache_.keep(s.resident, uint32_t(s.resident.size()), &restore_at);
    if (h != 0) held_.push_back({s.resident, h});
    if (restore_at == 0) {   // what the store has of it instead
      bool snap = false;
      const uint32_t blocks = cache_.holds(s.resident, uint32_t(s.resident.size()), &snap);
      std::print(stderr, "prefix cache: slot {:d}'s session ({:d} ids): {:d} of its {:d} blocks stored, no snapshot at "
                         "its end; the store has {:d} entries, {:.2f} of {:.2f} GB\n",
                 slot, s.resident.size(), blocks, s.resident.size() / cache_.block(), cache_.entries(),
                 cache_.bytes_used() / 1e9, cache_.budget() / 1e9);
    }
    if (held_.size() > slots_.size()) {   // bounded: as many held sessions as slots, the oldest let go first
      cache_.unkeep(held_.front().handle);
      held_.pop_front();
    }
  }
  s.valid = false;
  return restore_at;
}

PrefixSlots::~PrefixSlots() {
  settle();
  for (Slot& s : slots_)
    if (s.head) alloc_.free(s.head, engine_.head_bytes());
  for (auto& [handle, p] : parked_) cache_.free_aside(&p.aside);
}

uint64_t PrefixSlots::park(uint32_t slot) {
  settle();
  Slot& s = slots_.at(slot);
  Parked p;
  p.pos = engine_.pos(slot);   // the engine's pos is the truth
  if (cache_.aside_bytes(p.pos) > cache_.budget()) return 0;
  while (!cache_.set_aside(p.pos, &p.aside)) {   // the idle sessions held (evict) make room, the oldest first
    if (held_.empty()) return 0;
    cache_.unkeep(held_.front().handle);
    held_.pop_front();
  }
  try {
    const bool beside = engine_.snap_beside(true);   // every copy at once, waited for together
    engine_.save_state(slot, p.aside.state);
    for (const PrefixCache::Piece& k : p.aside.kv) engine_.save_kv(slot, k.begin, k.end, k.host);
    engine_.snap_beside(false);
    if (beside) engine_.snap_beside_wait();
  } catch (...) {   // copies may run: nothing is freed before they end
    engine_.snap_beside(false);
    engine_.snap_beside_wait();
    cache_.free_aside(&p.aside);
    throw;
  }
  p.slot = std::move(s);
  s = {};
  s.head = std::exchange(p.slot.head, nullptr);   // the slot's own memory
  if (p.slot.resident.size() > p.pos) p.slot.resident.resize(p.pos);
  if (p.slot.resident.size() != p.pos) p.slot.valid = false;
  parked_.emplace(++next_park_, std::move(p));
  return next_park_;
}

void PrefixSlots::unpark(uint32_t slot, uint64_t handle) {
  settle();
  Parked p = std::move(parked_.extract(handle).mapped());
  Slot& s = slots_.at(slot);
  s.valid = false;
  try {
    engine_.reset(slot);
    engine_.load_state(slot, p.aside.state, p.pos);
    for (const PrefixCache::Piece& k : p.aside.kv) engine_.load_kv(slot, k.begin, k.end, k.host);
  } catch (...) {
    cache_.free_aside(&p.aside);
    throw;
  }
  cache_.free_aside(&p.aside);
  p.slot.head = s.head;
  s = std::move(p.slot);
}

void PrefixSlots::drop(uint64_t handle) {
  const auto it = parked_.find(handle);
  if (it == parked_.end()) return;
  cache_.free_aside(&it->second.aside);
  parked_.erase(it);
}

void PrefixSlots::ease() {
  if (!cache_.ease() || held_.empty()) return;
  cache_.unkeep(held_.front().handle);   // the idle session held longest: the next look may drop it
  held_.pop_front();
}

uint32_t PrefixSlots::held(uint32_t slot) {
  const Slot& s = slots_.at(slot);
  return s.valid ? static_cast<uint32_t>(s.resident.size()) : 0;
}

uint32_t PrefixSlots::turn_from(uint32_t slot) {
  const Slot& s = slots_.at(slot);
  if (!s.valid) return 0;
  const uint32_t at = uint32_t(runtime::restore_grid_point(s.pass_end, engine_.restore_grid()));
  return std::min(at != 0 ? at : s.pass_end, uint32_t(s.resident.size()));
}

void PrefixSlots::store(uint32_t slot, uint32_t end, bool anywhere, bool request_end, bool head) {
  Slot& s = slots_.at(slot);
  const auto t0 = std::chrono::steady_clock::now();
  bool beside = false;
  try {
    PrefixCache::Slot r = cache_.reserve(s.resident, end, end % cache_.block() == 0, head, anywhere, s.ring_from);
    if (!r.empty()) {
      if (r.head) std::memcpy(r.head, s.head, engine_.head_bytes());
      beside = passing_ || engine_.snap_beside(true);
      if (r.state) engine_.save_state(slot, r.state);
      for (const auto& p : r.kv) engine_.save_kv(slot, p.begin, p.end, p.host);
      if (beside) {
        if (!passing_) engine_.snap_beside(false);
        open_.push_back({slot, end, std::move(r), request_end});
        s.report.store_ms += ms_since(t0);
        return;
      }
      cache_.commit(r, /*past_queue=*/!request_end);
    }
  } catch (...) {
    if (beside) {   // copies of this one may run: nothing is freed before they end
      engine_.snap_beside(false);
      engine_.snap_beside_wait();
    }
    settle();
    s.valid = false;
    cache_.release();
    throw;
  }
  if (open_.empty()) cache_.release();   // else settle() does
  s.report.store_ms += ms_since(t0);
}

// ---- Scheduler -----------------------------------------------------------------------------

struct Scheduler::Impl {
  mutable std::mutex mu;
  std::condition_variable cv;
  std::deque<std::shared_ptr<Job>> waiting;   // mu: arrived; with several pairs, until a pair's queue takes it
  // several pairs (BatchEngineIface::pairs): the requests placed on a pair, in arrival order (a paused one first); mu
  uint32_t n_pairs = 1;
  std::vector<std::deque<std::shared_ptr<Job>>> pair_waiting;
  template <class F>
  void each_queue(F f) {   // mu
    f(waiting);
    for (auto& q : pair_waiting) f(q);
  }
  size_t queued() {   // mu
    size_t n = 0;
    each_queue([&](auto& q) { n += q.size(); });
    return n;
  }
  size_t active = 0;                          // mu: slots held
  // mu: a request submitted now would be refused - queue_depth already wait beyond the free slots (a pair's each)
  bool full(size_t queue_depth) { return queued() >= n_slots - active + queue_depth * n_pairs; }
  uint64_t next_order = 0;                    // mu
  uint64_t wake = 0;                          // mu: bumped by submit, cancel and incoming()
  int incoming = 0;                           // mu: requests received and not yet submitted (incoming())
  bool stopping = false;                      // mu
  bool cancel_all = false;                    // mu: cancel_all() asked, the next tick cancels every request
  std::thread thread;
  // Tick thread only.
  std::vector<std::shared_ptr<Job>> slots;
  std::vector<PromptKv> prompts;   // completed prompts on each rewindable slot
  std::vector<std::shared_ptr<Job>> granting;   // out of the queue and not yet all in a slot: a tick that throws fails them
  std::vector<std::shared_ptr<Job>> ready;      // their on_ready is put off (ready_later)
  std::set<uint32_t> eos;
  uint32_t n_slots = 0, max_len = 0;
  std::vector<uint32_t> slot_len;             // slot_max_len per slot
  bool spec = false;                          // step_spec rounds (a speculative engine or lookup)
  bool lookup = false;                        // prompt lookup per request
  bool mtp_lookup = false;                    // lookup inside MTP per request (replica)
  bool dflash_lookup = false;                 // lookup inside the drafter per request
  bool inside = false;                        // either: the request's LookupInDFlash proposes beside the engine
  std::vector<DraftCalib> calib;              // per card, the head's calibration there
  uint32_t cap = 0;                           // drafts per row at most (spec_k or verify_k)
  bool deepest = false;                       // every drafting row at cap (BatchEngineIface::drafts_deepest)
  std::vector<std::unique_ptr<PromptLookup>> matchers;            // one per slot
  std::vector<std::deque<std::vector<uint32_t>>> history;        // per slot (lookup_history)
  size_t inflight = 0;                        // chunks prefill_begin'd, not yet joined
  // Replica x slots: overlaps_prefill(), each slot's card (BatchEngineIface::card_of) and the number of cards.
  bool overlap = false;
  std::vector<uint32_t> slot_card;
  uint32_t n_cards = 0;
  // the slots share a KV page pool (BatchEngineIface::kv_pool_pages); when each slot's last request ended
  // (idle sessions leave the card least recently used first).
  bool pool = false;
  std::vector<bool> card_pool;   // per card
  std::vector<uint32_t> pool_group;   // per card: the pool its pages come from (BatchEngineIface::pool_group)
  std::vector<uint64_t> ended;
  uint64_t ends = 0;
  std::vector<bool> media;   // the slot holds its last request's images (BatchEngineIface::set_media)
  // per-card stepping (BatchEngineIface::steps_per_card) - each card's step in flight: its requests and rows.
  bool per_card = false;
  struct CardStep {
    bool on = false;
    std::vector<std::shared_ptr<Job>> jobs;
    std::vector<BatchEngineIface::SpecRow> rows;
  };
  std::vector<CardStep> steps;
  size_t steps_inflight = 0;
  // the stall budget (pack_pass): per card, its prefill calls' measured cost; with overlaps_prefill() each card's
  // call in flight - its start (now()) and prompt rows (0: none timed)
  std::vector<PassCost> cost;
  // the oldest prompt of the calls that take prompts in turn (pack_pass), and the rows it is owed
  struct Owed {
    uint64_t order = UINT64_MAX;
    uint32_t rows = 0;
  };
  std::vector<Owed> owed;   // a card each
  std::vector<double> call_t0;
  std::vector<uint32_t> call_rows;
  uint32_t sub_block = 0;   // validated B70_PREFIX_SUB_BLOCK stride cached at startup
  uint32_t decode_per_slice = 1;
  bool in_prefill_yield = false;
  std::vector<uint32_t> deferred_returns;
  std::vector<uint32_t> call_reqs;   // ... and its chunks (B70_STEP_LOG's "requests")
  std::vector<double> step_t0;       // per-card stepping: each card's step in flight, its start (B70_STEP_LOG)
  bool step_log = false;   // B70_STEP_LOG=1: each tick's prefill call and decode step on stderr
  // ... and the decode round's parts: with per-card stepping a card each, else one
  std::vector<common::RoundParts> rounds;
  common::RoundParts* round(uint32_t c) { return step_log ? &rounds[c] : nullptr; }
  std::atomic<double> kv_usage{0};            // SchedulerOptions::kv_usage: written by the tick thread
  PoolStatus pool_status;                     // SchedulerOptions::pool_status: written by the tick thread under mu
  double pool_status_at = -1;                 // ... when (now()): every 0.1 s at most (a replica card's figures wait
                                              // for its thread)
};

struct Scheduler::PrefillCall {
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<BatchEngineIface::Chunk> chunks;
  uint32_t pass_cap = 0;   // BatchEngineIface::set_pass_cap (pack_pass)
  runtime::PromptWalk walk;   // the one chunk's, where its `walk` is set (walk_on)
  uint32_t passed = 0;     // the last snapshot point the walk took
};

Scheduler::Scheduler(BatchEngineIface& engine, SchedulerOptions opts, SlotCacheIface* cache)
    : engine_(engine), opts_(std::move(opts)), cache_(cache), impl_(std::make_unique<Impl>()) {
  impl_->n_slots = engine_.slots();
  if (impl_->n_slots == 0) throw std::invalid_argument("Scheduler: the engine has no slots");
  impl_->sub_block = runtime::prefix_sub_block(engine_.block(), engine_.restore_grid());
  impl_->max_len = 0;
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    impl_->slot_len.push_back(engine_.slot_max_len(s));
    impl_->max_len = std::max(impl_->max_len, impl_->slot_len.back());
  }
  impl_->slots.resize(impl_->n_slots);
  if (opts_.reuse_prompt_kv) impl_->prompts.resize(impl_->n_slots);
  impl_->overlap = engine_.overlaps_prefill();
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    impl_->slot_card.push_back(impl_->overlap ? engine_.card_of(s) : 0);
    impl_->n_cards = std::max(impl_->n_cards, impl_->slot_card.back() + 1);
  }
  impl_->eos.insert(opts_.eos_ids.begin(), opts_.eos_ids.end());
  impl_->cost.resize(impl_->n_cards);
  impl_->owed.resize(impl_->n_cards);
  impl_->call_t0.assign(impl_->n_cards, 0);
  impl_->call_rows.assign(impl_->n_cards, 0);
  if (const char* v = std::getenv("B70_DECODE_PER_SLICE"); v && *v) {
    if (*v < '1' || *v > '8' || v[1] != '\0')
      throw std::invalid_argument("B70_DECODE_PER_SLICE must be an integer in 1..8");
    impl_->decode_per_slice = uint32_t(*v - '0');
  }
  impl_->call_reqs.assign(impl_->n_cards, 0);
  impl_->step_t0.assign(impl_->n_cards, 0);
  if (const char* v = std::getenv("B70_STEP_LOG")) {
    if (std::string(v) != "1") throw std::invalid_argument("B70_STEP_LOG: 1 or unset, got \"" + std::string(v) + "\"");
    impl_->step_log = true;
  }
  impl_->pool = engine_.kv_pool_pages() != 0;
  for (uint32_t c = 0; impl_->pool && c < impl_->n_cards; ++c) {   // which cards have a pool, and which one
    impl_->card_pool.push_back(engine_.card_pool_pages(c) != 0);
    impl_->pool_group.push_back(engine_.pool_group(c));
  }
  impl_->ended.assign(impl_->n_slots, 0);
  impl_->media.assign(impl_->n_slots, opts_.media_held);
  impl_->n_pairs = std::max<uint32_t>(engine_.pairs(), 1);
  if (impl_->n_pairs > 1) {
    impl_->pair_waiting.resize(impl_->n_pairs);
    for (uint32_t s = 0; s < impl_->n_slots; ++s)
      if (pair_of(s) >= impl_->n_pairs) throw std::invalid_argument("Scheduler: a slot's pool group is not below the engine's pairs");
  }
  if (opts_.lookup) {   // server.cc's refusals for external lookup, per engine
    if (engine_.verify_k() == 0)
      throw std::invalid_argument("external prompt-lookup drafts: this engine cannot verify them");
    if (engine_.spec_k() != 0)
      throw std::invalid_argument("external prompt-lookup drafts and the MTP head are one proposer each; pick one");
    PromptLookup probe;
    if (opts_.lookup_min_match < PromptLookup::kMinMatch ||
        opts_.lookup_min_match > probe.options().max_match)
      throw std::invalid_argument("the lookup minimum match must be in [2, 64]");
    impl_->lookup = true;
    for (uint32_t s = 0; s < impl_->n_slots; ++s) impl_->matchers.push_back(std::make_unique<PromptLookup>());
    impl_->history.resize(impl_->n_slots);
  }
  if (opts_.mtp_lookup) {   // under replica: server.cc's refusals, per engine
    if (opts_.lookup)
      throw std::invalid_argument("prompt lookup inside MTP and external prompt-lookup drafts are one proposer each");
    if (!engine_.mtp_lookup() || engine_.spec_k() == 0)
      throw std::invalid_argument("prompt lookup inside MTP needs every card's engine with the MTP head");
    impl_->mtp_lookup = true;
    for (uint32_t s = 0; s < impl_->n_slots; ++s) impl_->matchers.push_back(std::make_unique<PromptLookup>());
    impl_->history.resize(impl_->n_slots);
  }
  if (opts_.dflash_lookup_window == 0) opts_.dflash_lookup_deal = false;
  if (opts_.dflash_lookup_window != 0) {   // lookup inside the drafter (each card's under replica)
    if (opts_.lookup || opts_.mtp_lookup)
      throw std::invalid_argument("prompt lookup inside the drafter and external prompt-lookup drafts / lookup inside MTP are one each");
    if (engine_.dflash_window() == 0 || engine_.spec_k() == 0)
      throw std::invalid_argument("prompt lookup inside the drafter needs every card's engine with its drafter");
    impl_->dflash_lookup = true;
    for (uint32_t s = 0; s < impl_->n_slots; ++s) impl_->matchers.push_back(std::make_unique<PromptLookup>());
    impl_->history.resize(impl_->n_slots);
  }
  impl_->inside = impl_->mtp_lookup || impl_->dflash_lookup;
  impl_->calib.resize(impl_->n_cards);   // the per-step draft choice's calibration, a card's (with or without lookup)
  impl_->spec = engine_.spec_k() > 0 || impl_->lookup;
  impl_->cap = impl_->lookup ? engine_.verify_k() : engine_.spec_k();
  impl_->deepest = !impl_->lookup && engine_.drafts_deepest();
  impl_->per_card = impl_->overlap && impl_->spec && engine_.steps_per_card();
  impl_->steps.resize(impl_->n_cards);
  impl_->rounds.resize(impl_->per_card ? impl_->n_cards : 1);
  if (impl_->per_card)   // a card's step that ends wakes the tick (it polled every 200 us)
    engine_.set_step_done([this] {
      {
        std::lock_guard<std::mutex> lock(impl_->mu);
        ++impl_->wake;
      }
      impl_->cv.notify_all();
    });
}

// Requests still queued or holding a slot are dropped without on_done: the owner of the
// scheduler drains it (or cancels and ticks) before destroying it.
Scheduler::~Scheduler() {
  stop();
  if (common::beside.arg == this) common::beside = {};   // a caller that ticked it on this thread
  if (impl_ && impl_->per_card) engine_.set_step_done({});
}

double Scheduler::now() const {
  if (opts_.clock) return opts_.clock();
  return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

std::shared_ptr<Job> Scheduler::submit(SchedRequest r) {
  if (r.prompt.empty()) throw std::invalid_argument("prompt encodes to zero tokens");
  if (r.prompt.size() + 1 > impl_->max_len) {
    throw std::invalid_argument("prompt is " + std::to_string(r.prompt.size()) +
                                " tokens; max_model_len is " + std::to_string(impl_->max_len));
  }
  auto job = std::make_shared<Job>();
  // The room to generate is the granted slot's (per-slot lengths); clamped at the grant.
  job->max_tokens = r.max_tokens;
  job->rng.seed(r.sampling.has_seed ? r.sampling.seed : std::random_device{}());
  job->fin.prompt_tokens = static_cast<uint32_t>(r.prompt.size());
  job->req = std::move(r);
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (impl_->full(opts_.queue_depth)) return nullptr;
    job->arrived = now();
    job->order = impl_->next_order++;
    impl_->waiting.push_back(job);
    ++impl_->wake;
  }
  impl_->cv.notify_all();
  return job;
}

void Scheduler::incoming(int delta) {
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->incoming += delta;
    ++impl_->wake;
  }
  impl_->cv.notify_all();
}

void Scheduler::cancel(const std::shared_ptr<Job>& job) {
  if (!job) return;
  job->cancelled_ = true;
  bool queued = false;   // never granted: nobody else holds it once it is out of the queue
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->each_queue([&](auto& q) {
      queued = queued || std::erase_if(q, [&](const auto& j) { return j == job && j->fin.granted == 0; }) != 0;
    });
    ++impl_->wake;
  }
  impl_->cv.notify_all();
  if (queued) finish(job, Finish::Cancelled);
}

void Scheduler::cancel_all() {
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->cancel_all = true;
    ++impl_->wake;
  }
  impl_->cv.notify_all();
}

bool Scheduler::full() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->full(opts_.queue_depth);
}

size_t Scheduler::waiting() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->queued();
}

size_t Scheduler::active() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->active;
}

double Scheduler::kv_usage() const { return impl_->kv_usage.load(std::memory_order_relaxed); }

PoolStatus Scheduler::pool_status() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->pool_status;
}

void Scheduler::publish_pool_status() {
  PoolStatus st;
  std::set<uint32_t> groups;   // a pool shared by several cards counted once
  for (uint32_t c = 0; impl_->pool && c < impl_->n_cards; ++c) {
    if (!impl_->card_pool[c] || !groups.insert(impl_->pool_group[c]).second) continue;
    st.pages += engine_.card_pool_pages(c);
    st.free += engine_.card_pages_free(c);
    st.borrowed += engine_.pages_borrowed(c);
    st.ceiling += engine_.kv_pool_ceiling(c);
    st.page_positions = engine_.block();
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  impl_->pool_status = st;
}

void Scheduler::publish_kv_usage() {
  double used = 0, total = 0;
  if (impl_->pool) {
    std::set<uint32_t> groups;   // a pool shared by several cards counted once
    for (uint32_t c = 0; c < impl_->n_cards; ++c)
      if (impl_->card_pool[c] && groups.insert(impl_->pool_group[c]).second) total += engine_.card_pool_pages(c);
    for (uint32_t s = 0; s < impl_->n_slots; ++s)
      if (impl_->slots[s] && pooled(s)) used += engine_.pages_held(s);
  } else {
    for (uint32_t s = 0; s < impl_->n_slots; ++s) {
      total += impl_->slot_len[s];
      if (impl_->slots[s]) used += engine_.pos(s);
    }
  }
  impl_->kv_usage.store(total > 0 ? std::min(used / total, 1.0) : 0.0, std::memory_order_relaxed);
}

// Batched admission holds a burst up to burst_hold_s. An engine with prompt passes, while no request holds a slot,
// holds the first while other requests the server has received are still being rendered and tokenized (incoming(),
// one at a time: 6k-id prompts reach submit 15-25 ms apart though sent within 3 ms), up to kPassGatherS: they are
// granted together and share one pass from the first. Granted alone, the first would take a whole call of up to passes
// x pass_rows rows - on tp its whole 6k prompt - and then decode alone while the others' prompts run. A request with
// none behind it, or
// beside running ones, is granted at once. Under impl_->mu.
bool Scheduler::holds() const {
  return opts_.admission == Admission::Batched ||
         (engine_.pass_rows() != 0 && impl_->active == 0 && impl_->incoming > 0);
}

double Scheduler::hold_s() const { return opts_.admission == Admission::Batched ? opts_.burst_hold_s : kPassGatherS; }

double Scheduler::hold_remaining() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  const size_t free = impl_->n_slots - impl_->active;
  const size_t queued = impl_->queued();
  if (!holds() || queued == 0 || free == 0 || queued >= free) return -1;
  double first = std::numeric_limits<double>::max();
  impl_->each_queue([&](auto& q) {
    if (!q.empty()) first = std::min(first, q.front()->arrived);
  });
  return std::max(0.0, hold_s() - (now() - first));
}

// Replica x slots: a card is busy while one of its slots has a chunk in flight that has not finished - any call on
// the card would wait behind it, so the tick grants and cancels nothing there (its steps: chunk_on_card).
bool Scheduler::card_busy(uint32_t card) const {
  if (!impl_->overlap) return false;
  if (impl_->per_card && impl_->steps[card].on) return true;   // its rows' results are not yet taken
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    const std::shared_ptr<Job>& j = impl_->slots[s];
    if (impl_->slot_card[s] == card && j && j->inflight && !engine_.prefill_ready(s)) return true;
  }
  return false;
}

// the free slot the prompt fits whose resident session matches the most of
// it (affinity: the card that holds the request's prefix); among equal matches the
// one whose session holds least - a new conversation does not evict a long one from a card
// while another card holds nothing. Replica x slots: with no match anywhere, the card with the
// fewest running requests first, then the most free slots (with a pool: free pages), then the
// least held there - a slot granted this tick has taken no pages yet, so free pages alone would
// put requests sent together on one card. One slot per card or one card: every
// card runs the same count, so the session rule decides. A busy card (a chunk running there) is
// never asked for its pages - the question would wait on its thread behind the chunk, and the tick
// with it, so requests sent together prefilled one card after the other: a free slot there counts by
// its match and its card's running requests only, and when it would win on those the request waits
// for the next tick; on a tie the idle card takes it.
// Row groups (BatchEngineIface::row_cost: tp past 4 requests verifies slots 0..3 and 4..7 one group after the
// other): with no match, among slots equal on the rules above the one whose step with the running requests costs
// least - a new request joins the group that already runs instead of opening the other one (two batched drafts and
// two verifies a step); then the one whose session holds least.
// `avoid`: a slot whose pool is left out (-1: none) - the request's prefix pool had no room for it. `only`: the one
// pair whose slots are looked at (-1: all). Several pairs (BatchEngineIface::pairs): the running requests and the
// free slots are counted per pair (pair_of), not per card - a pair's cards are requests of one engine.
int Scheduler::pick_slot(const Job& job, int avoid, int only) const {
  int best = -1;
  uint32_t best_match = 0, best_held = 0, best_free = 0, best_running = 0;
  uint32_t busy_match = 0, busy_running = UINT32_MAX;
  const size_t need = job.req.prompt.size() + 1;
  std::vector<uint32_t> free_on(std::max(impl_->n_cards, impl_->n_pairs), 0), running_on(free_on);
  for (uint32_t s = 0; s < impl_->n_slots; ++s) ++(impl_->slots[s] ? running_on : free_on)[pair_of(s)];
  std::vector<bool> busy(impl_->n_cards, false);
  for (uint32_t c = 0; c < impl_->n_cards; ++c) busy[c] = card_busy(c);
  // The step of the candidate's card with it: the slots of the requests running there and, last, its own (row groups);
  // each request at the drafts it runs (up to 3, a request's most on every row list), not at none: rounds without drafts
  // have lists of their own, whose price says nothing about the lists the drafts need. 0: no table, or it runs alone.
  const auto step_cost = [&](uint32_t s) {
    std::vector<uint32_t> with;
    for (uint32_t q = 0; q < impl_->n_slots; ++q)
      if (impl_->slots[q] && impl_->slot_card[q] == impl_->slot_card[s]) with.push_back(q);
    if (with.empty()) return 0.0;
    with.push_back(s);
    return engine_.row_cost(with, std::vector<uint32_t>(with.size(), std::min(impl_->cap, 3u)));
  };
  double best_cost = 0;
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    if (impl_->slots[s] || impl_->slot_len[s] < need) continue;
    if (avoid >= 0 && same_pool(s, static_cast<uint32_t>(avoid))) continue;
    if (only >= 0 && pair_of(s) != static_cast<uint32_t>(only)) continue;
    uint32_t m = session_match(job, s);
    if (opts_.reuse_prompt_kv) {
      m = impl_->prompts[s].match(cache_ids(job));
      // A shared chat header should not displace a long session while a slot is empty.
      // Still reuse those rows at grant if this slot wins.
      if (m < 32 && m + 1 < job.req.prompt.size() && impl_->prompts[s].ids.size() >= PromptKv::kLong) m = 0;
    }
    if (busy[impl_->slot_card[s]]) {
      busy_match = std::max(busy_match, m);
      busy_running = std::min(busy_running, running_on[pair_of(s)]);
      continue;
    }
    uint32_t h = pooled(s) ? engine_.pages_held(s) : cache_held(s);
    if (opts_.reuse_prompt_kv) h = uint32_t(impl_->prompts[s].ids.size() + impl_->prompts[s].saved.size());
    // with a pool a card's room is its free pages, not its free slots.
    const uint32_t f = pooled(s) ? engine_.card_pages_free(impl_->slot_card[s]) : free_on[pair_of(s)];
    const uint32_t r = running_on[pair_of(s)];
    const double c = m == 0 ? step_cost(s) : 0;
    const bool better = best < 0 || m > best_match ||
                        (m == best_match && (m == 0 && r != best_running ? r < best_running
                                             : m == 0 && f != best_free  ? f > best_free
                                             : m == 0 && c != best_cost  ? c < best_cost
                                                                         : h < best_held));
    if (better) {
      best = static_cast<int>(s);
      best_match = m;
      best_held = h;
      best_free = f;
      best_running = r;
      best_cost = c;
    }
  }
  if (best >= 0 && (busy_match > best_match || (busy_match == 0 && best_match == 0 && busy_running < best_running)))
    return -1;
  return best;
}

void Scheduler::grant(const std::shared_ptr<Job>& job, uint32_t slot) {
  contract_assert(slot < impl_->n_slots && !impl_->slots[slot]);   // a free slot
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    ++impl_->active;
  }
  impl_->slots[slot] = job;
  job->slot = static_cast<int>(slot);
  job->fin.slot = job->slot;
  const bool first = job->fin.granted == 0;
  if (first) job->fin.granted = now();   // a paused request's grant again: its first one stands
  job->state = Job::State::Prefilling;
  const uint32_t most = job->max_tokens;   // as it waited: a grant that finds no pages puts it back
  // a resumed request's prompt holds the ids it kept: the steps it took count against its room as before
  job->max_tokens = std::min(job->max_tokens,
                             job->steps + impl_->slot_len[slot] - static_cast<uint32_t>(job->req.prompt.size()));
  if (!job->resumed) {
    job->asked = static_cast<uint32_t>(job->req.prompt.size());
    job->pass_end = job->asked - (job->req.split_last && cache_ != nullptr ? 1 : 0);
  }
  // under replica: a greedy row's MTP iterations by the per-step choice,
  // with or without lookup inside MTP.
  if (!impl_->lookup && impl_->spec && opts_.step_k && job->req.sampling.greedy) {
    StepKOptions o;
    o.max_k = std::min(opts_.spec.max_k, impl_->cap);
    o.cost = opts_.spec.cost;
    o.live = opts_.spec.live;
    job->step_k = std::make_unique<StepK>(o, impl_->calib.at(impl_->slot_card[slot]));
    Job* raw = job.get();
    raw->choose = [raw](uint32_t j, float p) { return raw->step_k->choose(j, p); };
  } else if (impl_->spec && (impl_->lookup || opts_.spec_fixed_k == 0)) {   // the request's own K policy
    AdaptiveKOptions o = impl_->lookup ? opts_.lookup_adaptive : opts_.spec;
    o.max_k = std::min(o.max_k, impl_->cap);
    job->policy = std::make_unique<AdaptiveK>(o);
  }
  if (impl_->lookup) {
    Job* raw = job.get();
    job->propose = [this, raw](uint32_t pending) {
      if (raw->head_indexed) throw std::logic_error("BatchEngineIface::step_spec: propose twice");
      PromptLookup& m = *impl_->matchers[static_cast<uint32_t>(raw->slot)];
      m.append(pending);
      raw->head_indexed = true;
      std::vector<uint32_t> d =
          raw->iter_k > 0 ? m.propose(raw->iter_k, opts_.lookup_min_match) : std::vector<uint32_t>{};
      if (raw->iter_k > 0 && raw->req.sampling.grammar && !raw->req.sampling.grammar->off()) {
        const uint32_t p[1] = {pending};
        std::vector<uint32_t> fp = raw->req.sampling.grammar->forced_prefix(p, raw->iter_k);
        if (fp.size() > d.size()) d = std::move(fp);
      }
      raw->proposed = static_cast<uint32_t>(d.size());
      return d;
    };
  }
  if (impl_->inside) {   // server.cc's next_lookup_inside, on this request's own state
    LookupInDFlashOptions o;
    o.window = impl_->dflash_lookup ? opts_.dflash_lookup_window : 0;   // a drafter's window; MTP sees the whole context
    o.max_k = impl_->cap;
    if (impl_->dflash_lookup) o.first_match = opts_.dflash_first_match;
    o.wide_k = impl_->dflash_lookup ? 0 : engine_.lookup_wide_k(slot);   // MTP's wide verify list
    o.deep_k = impl_->dflash_lookup ? 0 : engine_.lookup_deep_k(slot);   // and its 32- and 64-row lists
    o.in_window_cascade = impl_->dflash_lookup;
    if (impl_->mtp_lookup) engine_.lookup_policy(slot, o);
    job->inside = std::make_unique<LookupInDFlash>(o);
    if (job->req.session_store)
      job->inside->reset(job->req.session_store->client(), impl_->mtp_lookup);
    Job* raw = job.get();
    job->propose = [this, raw](uint32_t pending) {
      if (raw->head_indexed) throw std::logic_error("BatchEngineIface::step_spec: propose twice");
      PromptLookup& m = *impl_->matchers[static_cast<uint32_t>(raw->slot)];
      m.append(pending);
      raw->head_indexed = true;
      std::vector<uint32_t> d;
      if (opts_.dflash_lookup_deal) {
        // the rows cost the step the same whoever drafts them, and the draft pass runs for the others: the more ids kept
        const HeadRound drafter{std::min(raw->iter_k, raw->lookup_cap), 1.0, [](uint32_t) { return 1.0; }};
        if (raw->lookup_cap > 0) d = raw->inside->propose(m, raw->lookup_cap, &drafter);
      } else {
        HeadRound head;   // inside MTP the head's round a lookup verify must beat
        if (impl_->mtp_lookup) {
          const uint32_t at = static_cast<uint32_t>(raw->slot), pos = static_cast<uint32_t>(m.size()) - 1;
          head = {raw->iter_k, engine_.round_cost(at, pos, raw->iter_k),
                  [this, at, pos](uint32_t rows) { return engine_.verify_cost(at, pos, rows); }};
        }
        d = raw->inside->propose(m, 0, impl_->mtp_lookup ? &head : nullptr);
        if (d.size() > raw->lookup_cap) d.resize(raw->lookup_cap);
      }
      raw->grammar_proposed = false;
      if (d.empty() && raw->req.sampling.grammar && !raw->req.sampling.grammar->off()) {
        const uint32_t gcap = std::min(raw->lookup_cap, raw->inside->options().max_k);
        if (gcap >= 2) {
          const uint32_t p[1] = {pending};
          std::vector<uint32_t> fp = raw->req.sampling.grammar->forced_prefix(p, gcap);
          if (fp.size() >= 2) {
            d = std::move(fp);
            raw->grammar_proposed = true;
          }
        }
      }
      raw->proposed = static_cast<uint32_t>(d.size());
      return d;
    };
    raw->confirm.candidate = [this, raw]() {
      raw->cand = raw->inside->candidate(*impl_->matchers[static_cast<uint32_t>(raw->slot)]);
      return raw->cand;
    };
    if (job->req.session_store) {
      raw->confirm.store_candidate = [raw](uint32_t cap) {
        raw->cand = raw->inside->store_candidate(std::min(cap, raw->lookup_cap));
        return raw->cand;
      };
    }
    raw->confirm.confirmed = [raw]() {
      raw->inside->confirmed();
      raw->proposed = static_cast<uint32_t>(raw->cand.size());
    };
  }
  bool taken = true;       // the request's pages, where its card has a pool
  bool unparked = false;   // a paused request's rows are on the card again
  try {
    // the prefix plan is taken here, at the grant, against what the slot
    // and the host store hold now - not when the request arrived.
    uint32_t restart = 0;
    const double t0 = now();   // B70_STEP_LOG: the grant's parts
    // a slot whose idle session this request leaves after m ids keeps those ids' pages: begin() loads the state at a
    // point of them and reads from the prefix cache only what the card does not hold. A paused request brings its own
    // rows; without one id in common, or on an engine that only gives back all pages, the session is given up as an
    // eviction does, but holds none of its prefix cache entries (PrefixSlots::evict).
    if (pooled(slot) && engine_.pages_held(slot) != 0) {
      const uint32_t m = cache_ ? cache_->match(slot, cache_ids(*job)) : 0;
      if (!cache_ || (m < cache_held(slot) && (m == 0 || job->parked != 0 || !engine_.keep_pages(slot, m)))) evict(slot, m);
    }
    const double t1 = now();
    if (job->parked != 0) {   // paused: every id it wrote but the last is on the card again, as it was
      cache_->unpark(slot, std::exchange(job->parked, 0));
      unparked = true;
      restart = static_cast<uint32_t>(job->req.prompt.size()) - 1;
      job->system_at = 0;
    } else if (cache_) {
      const std::vector<uint32_t>& ids = cache_ids(*job);
      restart = job->resumed ? cache_->begin(slot, std::vector<uint32_t>(ids.begin(), ids.begin() + job->asked))
                             : cache_->begin(slot, ids, job->req.split_last ? nullptr : &job->req.sampling,
                                             job->req.masked ? &*job->req.masked : nullptr);
      job->system_at = cache_->system_point(slot, job->req.system, job->pass_end);
    } else {
      if (opts_.reuse_prompt_kv) {
        restart = impl_->prompts[slot].begin(cache_ids(*job), impl_->slot_len[slot], job->max_tokens,
                                             [&](uint32_t rows, uint32_t at) { engine_.move_prompt_kv(slot, rows, at); });
      }
      if (restart) engine_.truncate_to(slot, restart);
      else engine_.reset(slot);
    }
    const double t2 = now();
    // the request's positions and image rows - and plain positions again after a request with images on the slot
    if (job->req.media || impl_->media[slot]) engine_.set_media(slot, job->req.media);
    impl_->media[slot] = job->req.media != nullptr;
    // the reservation the admission made room for (tick: reserve_upto). Where the pool does not hold it after all (the
    // session cut above shared pages with a running request: those stay with it), idle sessions on the card make the
    // rest, and then the one page more a restore onto shared pages needs for its first write's private copy.
    const uint32_t upto = reserve_upto(*job, slot);
    taken = !pooled(slot) || engine_.take_pages(slot, upto);
    for (uint32_t extra = 0; !taken && extra < 2; ++extra)
      taken = make_room(slot, upto, extra) && engine_.take_pages(slot, upto);
    if (taken) {
      if (impl_->step_log)
        std::print(stderr, "step log: grant slot {:d}: evict {:.1f} ms, prefix begin {:.1f} ms (restart {:d}), pages {:.1f} ms\n",
                   slot, (t1 - t0) * 1e3, (t2 - t1) * 1e3, restart, (now() - t2) * 1e3);
      job->prefilled = restart;
      job->ring_from = cache_ ? cache_->ring_from(slot) : 0;
      if (!job->resumed) job->fin.cached_tokens = restart;
      if (impl_->lookup || impl_->inside)
        lookup_begin(*impl_->matchers[slot], impl_->history[slot], opts_.lookup_history, job->req.prompt);
    }
  } catch (const std::exception& error) {
    // A restore that finds no page for its rows throws: the slot's pages and the free ones are then fewer than the
    // reservation. Any other failure ends the request.
    const uint32_t blk = engine_.block();
    taken = !pooled(slot) || engine_.pages_held(slot) + engine_.card_pages_free(impl_->slot_card[slot]) >=
                                 (uint64_t(reserve_upto(*job, slot)) + blk - 1) / blk;
    if (taken) {
      finish(job, Finish::Error, error.what());
      return;
    }
  }
  if (!taken) {
    // The pool did not hold the request's start: it waits again at the head of its queue (tick), the grant undone. Its
    // slot is empty; what it restored is held in the prefix cache for its next grant, a paused request's rows in host
    // memory again. A request this happens to twice in a row ends.
    if (std::exchange(job->returned, true)) {
      finish(job, Finish::Error, "scheduler: no KV pages left on the card for this request's start");
      return;
    }
    const uint32_t pages = engine_.pages_held(slot);
    try {
      if (unparked) job->parked = cache_->park(slot);
    } catch (const std::exception& e) {
      std::print(stderr, "scheduler: a paused request's session on slot {:d} was not saved: {}\n", slot, e.what());
    }
    try {
      engine_.reset(slot);
      if (cache_) cache_->evict(slot, UINT32_MAX);
      if (impl_->media[slot]) engine_.set_media(slot, nullptr);
    } catch (const std::exception& e) {
      if (cache_) cache_->fail(slot);
      finish(job, Finish::Error, e.what());
      return;
    }
    impl_->media[slot] = false;
    std::print(stderr, "scheduler: slot {:d}'s request waits again at the head of the queue: the kv pool did not hold "
                       "its start ({:d} KV pages back to the pool)\n", slot, pages);
    impl_->slots[slot] = nullptr;
    job->slot = -1;
    job->fin.slot = -1;
    if (first) job->fin.granted = 0;
    job->state = Job::State::Waiting;
    job->max_tokens = most;
    job->policy.reset();
    job->step_k.reset();
    job->inside.reset();
    std::lock_guard<std::mutex> lock(impl_->mu);
    --impl_->active;
    return;
  }
  job->returned = false;
  if (job->prefilled < job->req.prompt.size()) return;
  prompt_in(job);   // restored to its end: no pass
  if (job->max_tokens == 0) finish(job, Finish::Length);
}

// The request's prompt is in, its first id pending.
void Scheduler::prompt_in(const std::shared_ptr<Job>& job) {
  if (const uint32_t ring = engine_.drafter_ring(); ring != 0) {
    const uint32_t end = job->pass_end, most = std::min(end, ring);
    job->fin.ring_most = most;
    job->fin.ring_rows = end - std::clamp(job->ring_from, end - most, end);
    if (impl_->step_log && job->fin.ring_rows < most)
      std::print(stderr, "step log: slot {:d}: the drafter starts with {:d} of the {:d} rows before it, the point the prompt went "
                         "on from had no more\n", job->slot, job->fin.ring_rows, most);
  }
  if (job->fin.begun == 0) job->fin.begun = now();
  job->state = Job::State::Decoding;
  if (job->max_tokens != 0) peek_first(job);
}

// Never throws: a request ends here whatever its callbacks or the cache do.
void Scheduler::finish(const std::shared_ptr<Job>& job, Finish::Reason reason, std::string error) {
  if (job->finished_) return;
  if (job->parked != 0) cache_->drop(std::exchange(job->parked, 0));   // it ends while it waits
  if (job->inside) job->fin.session_lookup = job->inside->session_counts;
  job->req.session_store.reset();
  job->fin.reason = reason;
  job->fin.error = std::move(error);
  if (job->slot >= 0) {
    const uint32_t slot = static_cast<uint32_t>(job->slot);
    // --max-num-seqs: a request cut by its slot's end, not its max_tokens, is said.
    if (reason == Finish::Length && job->req.prompt.size() + job->steps >= impl_->slot_len[slot]) {
      if (pooled(slot))
        std::print(stderr, "scheduler: a request reached the longest a request may grow ({:d} positions): finished "
                           "with length\n", impl_->slot_len[slot]);
      else
        std::print(stderr, "scheduler: a request reached the end of slot {:d} ({:d} positions{}): finished with length\n",
                   slot, impl_->slot_len[slot],
                   impl_->n_cards > 1 ? (", card " + std::to_string(impl_->slot_card[slot])).c_str() : "");
    }
    if (job->inflight) {   // a chunk still on the card: join it first (the tick only gets here once it is ready)
      try {
        engine_.prefill_end(slot);
      } catch (const std::exception& e) {
        std::print(stderr, "scheduler: slot {:d}'s prefill failed at the request's end: {}\n", slot, e.what());
      }
      job->inflight = false;
      --impl_->inflight;
      if (cache_) cache_->fail(slot);   // the chunk's positions are not in the cache's view of the slot
    }
    if (cache_) {
      // the slot's final state goes to the host store now, before the
      // slot can be granted again.
      try {
        if (reason == Finish::Error) cache_->fail(slot);
        else cache_->end(slot);
      } catch (const std::exception& e) {
        std::print(stderr, "scheduler: request-end snapshot on slot {:d} failed: {}\n", slot,
                   e.what());
        cache_->fail(slot);
      }
    }
    if (impl_->lookup && (reason == Finish::Stop || reason == Finish::Length)) {
      try {
        lookup_end(impl_->history[slot], opts_.lookup_history, job->out);
      } catch (const std::exception&) {
      }
    }
    if (opts_.reuse_prompt_kv) {
      if (reason == Finish::Stop || reason == Finish::Length) impl_->prompts[slot].ids = cache_ids(*job);
      else impl_->prompts[slot] = {};
    }
    if (impl_->media[slot]) {   // the request's images go with it: the next request on the slot sets its own
      try {
        engine_.set_media(slot, nullptr);
      } catch (const std::exception& e) {
        std::print(stderr, "scheduler: slot {:d}'s images could not be dropped at the request's end: {}\n", slot,
                   e.what());
      }
      impl_->media[slot] = false;
    }
    impl_->slots[slot] = nullptr;
    impl_->ended[slot] = ++impl_->ends;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      --impl_->active;
    }
    if (pooled(slot)) {
      try {
        give_back(impl_->slot_card[slot]);
      } catch (const std::exception& e) {   // the request still gets its end
        std::print(stderr, "scheduler: slot {:d}'s pages did not go back to {}: {}\n", slot, engine_.pool_lender(),
                   e.what());
      }
    }
  }
  job->req.media.reset();
  job->finished_ = true;
  if (job->req.on_done) {
    try {
      job->req.on_done(job->fin);
    } catch (const std::exception& e) {
      std::print(stderr, "scheduler: a request's on_done threw: {}\n", e.what());
    } catch (...) {
      std::print(stderr, "scheduler: a request's on_done threw\n");
    }
  }
}

// Where a drafter goes on from next once the prompt is read to `end` (BatchEngineIface::Chunk::reach): new chats with the
// same system prompt leave at its end, the next turn at the grid point, the request itself at the prompt's end.
uint32_t Scheduler::drafts_from(const Job& j, uint32_t end) {
  const uint32_t turn = cache_ ? uint32_t(runtime::restore_grid_point(j.pass_end, engine_.restore_grid())) : j.pass_end;
  if (end == j.system_at || end >= turn) return end;
  return end < j.system_at ? j.system_at : turn;
}

// Before a prefill call: from where on the rings of its requests' drafters will hold their rows. A call that leaves rows
// out empties the ring first (Chunk::reach, runtime/tap_staging.h).
void Scheduler::ring_filled(const PrefillCall& call) {
  const uint32_t ring = engine_.drafter_ring();
  if (ring == 0) return;
  for (size_t i = 0; i < call.chunks.size(); ++i) {
    const BatchEngineIface::Chunk& c = call.chunks[i];
    if (c.replay) continue;
    Job& j = *call.jobs[i];
    // a call read on over its snapshot points fills it for the first of them a drafter goes on from
    const uint32_t to = c.n_snaps ? c.snaps[0] : c.snap ? c.snap : c.walk ? c.reach : std::max(j.prefilled + c.n, c.reach);
    const uint32_t first = to > ring ? to - ring : 0;
    j.ring_from = first > j.prefilled ? first : std::min(j.ring_from, j.prefilled);
    if (cache_) cache_->set_ring_from(c.slot, j.ring_from);
  }
}

// The next prefill call's chunk for a prefilling request: up to where its prompt pass ends (Job::pass_end), then the
// replay of the ids after it (the last one under split-last), cut by the engine's rule when it has one,
// else at `chunk` when `cut` (Interleave while rows decode); at most prefill_rows when set.
static uint32_t staged_rows(uint32_t base, uint32_t rows, uint32_t first_snap, uint32_t win) {
  if (win == 0) return rows;
  const uint32_t before = first_snap ? first_snap - base : rows;
  return rows - before + std::min(before, win);
}

uint32_t Scheduler::hint_snap(const Job& j) const {
  if (!cache_ || j.req.prefix_hint == 0) return 0;
  const uint32_t g = engine_.restore_grid();
  if (g <= 1 || j.req.prefix_hint < g) return 0;
  const uint32_t end = j.pass_end;
  const uint32_t at = (j.req.prefix_hint / g) * g;
  if (at == 0 || at >= end || at % engine_.block() == 0 || at == runtime::restore_grid_point(end, g)) return 0;
  return at;
}

BatchEngineIface::Chunk Scheduler::next_chunk(Job& j, bool cut) {
  const uint32_t len = static_cast<uint32_t>(j.req.prompt.size());
  const uint32_t slot = static_cast<uint32_t>(j.slot);
  const uint32_t end = j.pass_end;
  const Sampling* masked = j.req.masked ? &*j.req.masked : nullptr;
  if (j.prefilled >= end) {
    const uint32_t n = std::min(len - j.prefilled, kReplayIds);
    BatchEngineIface::Chunk replay{slot, j.req.prompt.data() + j.prefilled, n, j.prefilled + n == len, true,
                                   &j.req.sampling, 0, masked};
    replay.rng = &j.rng;
    return replay;
  }
  uint32_t n = end - j.prefilled;
  const uint32_t engine_cut = engine_.prefill_cut(slot, j.prefilled, n);
  if (engine_cut != 0) n = std::min(n, engine_cut);
  else if (cut && opts_.chunk != 0) n = std::min(n, engine_.interleave_rows(opts_.chunk));
  if (const uint32_t w = cut && opts_.stall_ms > 0 ? engine_.cut_rows() : 0; w != 0 && n > w) {
    // a call beside decoding requests: up to `w` rows, ending on the grid; its cut's last rows whole where fewer than
    // the engine's floor would be left
    const uint32_t cut_n = (j.prefilled + w) / kPassRowAlign * kPassRowAlign - j.prefilled;
    if (n - cut_n >= engine_.min_pass_rows()) n = cut_n;
  }
  if (j.system_at > j.prefilled) n = std::min(n, j.system_at - j.prefilled);   // a call ends at this snapshot point too
  // Snapshot cuts inside the final partial block (optional sub-block checkpoints + the prompt's restore grid point):
  // merge them into one pass so weights and host experts stream once while each mid-pass state is copied into a shadow.
  std::array<uint32_t, BatchEngineIface::Chunk::kMaxSnaps> snaps{};
  uint32_t n_snaps = 0;
  const uint32_t limit = std::min(engine_.snap_limit(), BatchEngineIface::Chunk::kMaxSnaps);
  const uint32_t pass_cap = opts_.prefill_rows != 0 && engine_.pass_rows() != 0
                                ? std::min(opts_.prefill_rows, engine_.pass_rows())
                                : (opts_.prefill_rows != 0 ? opts_.prefill_rows : engine_.pass_rows());
  const uint32_t df_cap = engine_.df_staging_cap();
  const uint32_t df_win = engine_.df_window();
  while (engine_cut != 0 && cache_ && engine_.pass_snaps() && engine_.restore_grid() > 1 &&
         j.prefilled + n < end && n_snaps < limit) {
    const uint32_t at = j.prefilled + n;
    if (at == j.system_at) break;
    const bool is_grid = (at == runtime::prefill_grid_point(end));
    const bool is_sub = runtime::is_tail_sub_block(at, end, engine_.block(), engine_.restore_grid(), impl_->sub_block);
    if (!is_grid && !is_sub) break;
    const uint32_t more_cut = engine_.prefill_cut(slot, at, end - at);
    const uint32_t more = more_cut != 0 ? more_cut : end - at;
    if (j.system_at > at && at + more > j.system_at) break;
    if (pass_cap != 0 && n + more > pass_cap) break;
    const uint32_t first_snap = n_snaps > 0 ? snaps[0] : at;
    if (df_cap != 0 && staged_rows(j.prefilled, n + more, first_snap, df_win) > df_cap) break;
    snaps[n_snaps++] = at;
    n += more;
    if (is_grid) break;
  }
  if (opts_.prefill_rows != 0) n = std::min(n, opts_.prefill_rows);
  uint32_t kept = 0;
  for (uint32_t s = 0; s < n_snaps; ++s)
    if (snaps[s] < j.prefilled + n) snaps[kept++] = snaps[s];
  n_snaps = kept;
  // Chat prefix-boundary checkpoint: capture a grid-aligned snapshot at the end of the shared system prompt or prior
  // turns inside the same pass when mid-chunk shadow snapshots are supported, else end the chunk there.
  if (const uint32_t hs = hint_snap(j); hs > j.prefilled && hs < j.prefilled + n) {
    if (n_snaps < limit) {
      const bool dup = std::find(snaps.begin(), snaps.begin() + n_snaps, hs) != snaps.begin() + n_snaps;
      if (!dup) {
        const uint32_t first_snap = n_snaps > 0 ? std::min(snaps[0], hs) : hs;
        if (df_cap == 0 || staged_rows(j.prefilled, n, first_snap, df_win) <= df_cap) {
          snaps[n_snaps++] = hs;
          std::sort(snaps.begin(), snaps.begin() + n_snaps);
        }
      }
    } else {
      n = hs - j.prefilled;
      uint32_t trimmed = 0;
      for (uint32_t s = 0; s < n_snaps; ++s)
        if (snaps[s] < j.prefilled + n) snaps[trimmed++] = snaps[s];
      n_snaps = trimmed;
    }
  }
  BatchEngineIface::Chunk c{slot, j.req.prompt.data() + j.prefilled, n, j.prefilled + n == len, false,
                            &j.req.sampling};
  c.snap = n_snaps > 0 ? snaps[n_snaps - 1] : 0;
  c.snaps = snaps;
  c.n_snaps = n_snaps;
  c.masked = masked;
  c.rng = &j.rng;
  if (c.last && cache_ && !j.resumed) c.head = cache_->prompt_end(slot, alone(slot));
  return c;
}

bool Scheduler::prefill_plan(PrefillCall& call) {
  bool decoding = false;
  for (const auto& j : impl_->slots) {
    if (!j) continue;
    if (j->state == Job::State::Decoding) decoding = true;
    if (j->state == Job::State::Prefilling) call.jobs.push_back(j);
  }
  if (call.jobs.empty()) return false;
  std::sort(call.jobs.begin(), call.jobs.end(), [](const auto& a, const auto& b) { return a->order < b->order; });
  if (engine_.pass_rows() != 0) {
    const size_t prompts = call.jobs.size();
    pack_pass(call, decoding, 0);
    if (prompts == 1 && !decoding) walk_on(call);
    return !call.chunks.empty();
  }
  if (opts_.admission == Admission::Interleave) call.jobs.resize(1);   // the oldest, one chunk
  for (const auto& j : call.jobs)
    call.chunks.push_back(next_chunk(*j, opts_.admission == Admission::Interleave && decoding));
  return true;
}

bool Scheduler::somebody_waits() const {
  std::lock_guard<std::mutex> lock(impl_->mu);
  return impl_->active < impl_->n_slots && (impl_->queued() != 0 || impl_->incoming > 0);
}

// A prompt nobody waits behind, on an engine whose chunks run into each other: its rest in one call, up to the end of its
// system prompt and tools or its own, the snapshots taken on the way. The call ends early for a request that could start,
// for the prompt's cancellation and for the server's stop; what is in flight then is no more than a call of the prompt's
// own cut on an engine of several requests.
void Scheduler::walk_on(PrefillCall& call) {
  if (!engine_.walks_on() || call.chunks.size() != 1 || call.chunks[0].replay || opts_.prefill_rows != 0) return;
  const std::shared_ptr<Job>& j = call.jobs[0];
  BatchEngineIface::Chunk& c = call.chunks[0];
  const uint32_t end = j->system_at > j->prefilled ? j->system_at : j->pass_end;
  if (j->prefilled + c.n >= end || somebody_waits()) return;
  if (pooled(c.slot) && !engine_.take_pages(c.slot, end)) return;
  call.walk.to_end = end == j->pass_end;
  if (impl_->n_slots > 1) call.walk.rows = engine_.prefill_cut(c.slot, 0, UINT32_MAX / 2);
  if (cache_)
    call.walk.at = [this, &call, slot = c.slot, pass_end = j->pass_end](uint32_t at) {
      cache_->passing(slot, at, pass_end);
      call.passed = at;
    };
  call.walk.stop = [this, j] {
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      if (j->cancelled_ || impl_->cancel_all || impl_->stopping) return true;
    }
    return somebody_waits();
  };
  c.n = end - j->prefilled;
  c.snap = 0;
  c.n_snaps = 0;
  c.cut_end = end;
  c.reach = drafts_from(*j, j->prefilled + 1);
  c.ahead = std::min(j->pass_end - end, c.n);
  c.last = end == j->req.prompt.size();
  if (c.last && cache_ && !j->resumed) c.head = cache_->prompt_end(c.slot, alone(c.slot));
  c.walk = &call.walk;
}

// A pass engine's call: the room R (pass_rows - at most prefill_rows - x passes) shared max-min among the prefilling requests, oldest first.
// Each asks for its next cut (next_chunk: the engine's own cut, never past a snapshot point); a request asking at most
// the fair share takes it all and the rest is shared again among the others; those share the room left so their
// prompts' rests come level (the most behind first), in multiples of kPassRowAlign, a run at least kMinPassRun or
// none - the oldest requests whose asks fit R (a minimum run each, or its whole cut where that is shorter: short
// prompts beside decode share one call), the others in a later call. Its chunk is then its cut held to
// its share, so it still ends at or before its next snapshot point. A request alone gets its whole cut.
// A request whose pages the pool cannot give sits out this call. A split-last replay is its own chunk after the runs.
// Beside an answer a call that cannot hold every ask gives its rows to the prompts in turn instead, so they end one after
// the other: the calls beside it are cut (below) whoever ends, and prompts that all end last keep every request waiting.
// First the prompts with the fewest rows left, in steps of a power of two, so prompts of about one length go in the order
// they came; each takes its whole ask while the room lasts. One row in kOldestShare is the oldest prompt's whatever came
// after it: what it did not get of them is owed to it, and from a minimum run on it goes first for as many rows.
// While requests decode on the card, R is cut to the rows its measured calls say fit the stall budget
// (PassCost::rows_beside: the budget, or the engine's stall_factor() x the calls' fixed time; at least kMinPassRun and the
// engine's min_pass_rows), or to the engine's own cut_rows(): every share then ends on the 64-position grid, as the
// shares always do.
void Scheduler::pack_pass(PrefillCall& call, bool decoding, uint32_t card) {
  const uint32_t passes = std::max<uint32_t>(1, engine_.passes());
  const uint32_t rows = opts_.prefill_rows != 0 ? std::min(opts_.prefill_rows, engine_.pass_rows()) : engine_.pass_rows();
  uint32_t room = rows * passes;
  // the engine's floor: a run the budget cuts keeps at least that many rows, and leaves none fewer before its cut's
  // end (a snapshot point), so no pass of the floor's other form comes from the budget
  const bool beside = decoding && opts_.stall_ms > 0 && !engine_.layer_sliced();
  const uint32_t floor = beside && engine_.cut_rows() == 0 ? engine_.min_pass_rows() : 0;
  if (beside)   // at least one minimum run, or a prompt would never get a share
    room = std::min(room, std::max({kMinPassRun, floor, impl_->cost[card].rows_beside(opts_.stall_ms, engine_.stall_factor())}));
  // An engine that names its own width beside decode (cut_rows): that many rows, and a cut is shared in parts of at least
  // its floor, or not at all.
  const uint32_t width = engine_.cut_rows(), least = width ? std::max(kMinPassRun, engine_.min_pass_rows()) : kMinPassRun;
  if (width != 0 && beside) room = std::min(rows * passes, std::max(least, width));
  const bool cut = room < rows * passes;
  const uint32_t used = (room + rows - 1) / rows;   // the passes the call's room fills
  struct Ask {
    std::shared_ptr<Job> job;
    BatchEngineIface::Chunk chunk;
    uint32_t rest;   // the prompt's rows left
  };
  std::vector<Ask> asks;   // oldest first
  PrefillCall replays;
  uint64_t all = 0;
  for (const auto& j : call.jobs) {
    BatchEngineIface::Chunk c = next_chunk(*j, false);
    if (c.replay) {
      replays.jobs.push_back(j);
      replays.chunks.push_back(c);
    } else {
      all += c.n;
      asks.push_back({j, c, j->pass_end - j->prefilled});
    }
  }
  const bool in_turn = decoding && asks.size() > 1 && all > room;   // a whole pass too: the budget moves with the measured calls
  Impl::Owed& owed = impl_->owed[card];
  if (!in_turn || owed.order != asks[0].job->order) owed = {in_turn ? asks[0].job->order : UINT64_MAX, 0};
  uint32_t oldest_first = 0;   // the rows the oldest prompt goes first for, out of its turn
  if (in_turn) {
    const auto turn = [&](const Ask& a) { return a.rest <= least ? 0 : std::bit_width((a.rest - 1) / least); };
    const auto by_turn = [&](const Ask& a, const Ask& b) { return turn(a) < turn(b); };
    const bool its_turn = std::ranges::min_element(asks, by_turn) == asks.begin();
    if (!its_turn && owed.rows >= std::min(asks[0].chunk.n, least))
      oldest_first = (std::max(owed.rows, least) + kPassRowAlign - 1) / kPassRowAlign * kPassRowAlign;
    std::stable_sort(asks.begin() + (oldest_first != 0), asks.end(), by_turn);
  }
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<BatchEngineIface::Chunk> cuts;
  uint32_t asked = 0;   // the room the requests taken ask at least: a minimum run each, or its whole cut if shorter
  for (const Ask& a : asks)
    if (jobs.empty() || asked + std::min(a.chunk.n, least) <= room) {
      asked += std::min(a.chunk.n, least);
      jobs.push_back(a.job);
      cuts.push_back(a.chunk);
    }
  if (cut && !in_turn && engine_.equal_calls()) {   // in turn, the next prompt fills what the one before leaves of a call
    uint64_t want = 0;
    for (const BatchEngineIface::Chunk& c : cuts) want += c.n;
    if (want > room) {
      const uint64_t calls = (want + room - 1) / room;
      const auto even = uint32_t((want + calls * kPassRowAlign - 1) / (calls * kPassRowAlign) * kPassRowAlign);
      room = std::min(room, std::max({even, kMinPassRun, floor}));
    }
  }
  // several runs over passes in flight: a run that crosses from one pass to the next splits on the 64-grid there
  // (TpEngine::prefill_runs, runtime::qwen4exp::tp_pass_parts), which may move up to 63 rows into the next pass at each
  // of the passes - 1 crossings - room for them
  const uint32_t crossings = used > 1 && jobs.size() > 1 ? (used - 1) * kPassRowAlign : 0;
  if (!in_turn) room -= crossings;
  std::vector<uint32_t> share(jobs.size(), 0);
  std::vector<bool> whole(jobs.size(), false);
  uint32_t left = room;
  size_t open = jobs.size();
  std::vector<size_t> by_rest;   // the runs that may be parts of their asks, the first to be served first
  if (in_turn) {
    uint32_t runs = 0;
    for (size_t i = 0; i < jobs.size(); ++i) {
      const uint32_t cross = runs == 1 ? std::min(left, crossings) : 0;   // a second run: the crossings' room
      uint32_t n = std::min(cuts[i].n, left - cross);
      if (i == 0 && oldest_first != 0) n = std::min(n, oldest_first);
      if (n < cuts[i].n) n = n / kPassRowAlign * kPassRowAlign;
      if (n == 0 || (n < cuts[i].n && n < least)) continue;
      // a prompt the pool has no pages for leaves its turn to the next
      if (pooled(cuts[i].slot) && !engine_.take_pages(cuts[i].slot, jobs[i]->prefilled + n)) continue;
      share[i] = n;
      left -= n + cross;
      ++runs;
    }
    for (size_t i = 0; i < jobs.size(); ++i) {   // rows no other run could take: to the first that goes on
      if (share[i] == 0) continue;
      by_rest.push_back(i);
      const uint32_t more = std::min(left, cuts[i].n - share[i]) / kPassRowAlign * kPassRowAlign;
      if (more == 0 || (pooled(cuts[i].slot) && !engine_.take_pages(cuts[i].slot, jobs[i]->prefilled + share[i] + more)))
        continue;
      share[i] += more;
      left -= more;
    }
    open = 0;
  }
  for (bool moved = true; moved && open != 0;) {
    moved = false;
    const uint32_t fair = left / uint32_t(open);
    for (size_t i = 0; i < jobs.size(); ++i)
      if (!whole[i] && cuts[i].n <= fair) {
        share[i] = cuts[i].n;
        whole[i] = true;
        left -= cuts[i].n;
        --open;
        moved = true;
      }
  }
  if (open != 0) {
    // The requests left share the room so that their prompts' rests come level: the most behind first (a level t,
    // each taking min(its cut, its rest - t)) - requests sent together end in the same pass, and one that started a
    // pass earlier waits for the others to reach it. Equal rests: equal shares.
    std::vector<uint32_t> rest(jobs.size(), 0);
    for (size_t i = 0; i < jobs.size(); ++i)
      rest[i] = jobs[i]->pass_end - jobs[i]->prefilled;
    auto take = [&](uint32_t t) {
      uint64_t sum = 0;
      for (size_t i = 0; i < jobs.size(); ++i)
        if (!whole[i]) sum += std::min(cuts[i].n, rest[i] > t ? rest[i] - t : 0u);
      return sum;
    };
    uint32_t lo = 0, hi = *std::max_element(rest.begin(), rest.end());   // take(hi) = 0 <= left
    while (lo < hi) {   // the lowest level whose takes fit the room
      const uint32_t mid = lo + (hi - lo) / 2;
      if (take(mid) <= left) hi = mid;
      else lo = mid + 1;
    }
    for (size_t i = 0; i < jobs.size(); ++i)
      if (!whole[i]) {
        const uint32_t t = std::min(cuts[i].n, rest[i] > lo ? rest[i] - lo : 0u);
        share[i] = t == cuts[i].n ? t : t / kPassRowAlign * kPassRowAlign;
        left -= share[i];
        by_rest.push_back(i);
      }
    std::stable_sort(by_rest.begin(), by_rest.end(), [&](size_t a, size_t b) { return rest[a] > rest[b]; });
    for (size_t i : by_rest) {   // the rounding's rest to the most behind, in kPassRowAlign rows
      const uint32_t more = std::min(left / kPassRowAlign * kPassRowAlign, (cuts[i].n - share[i]) / kPassRowAlign * kPassRowAlign);
      share[i] += more;
      left -= more;
    }
    for (size_t i : by_rest)   // a run below the minimum waits for a later pass (unless it is its whole cut)
      if (share[i] < least && share[i] != cuts[i].n) share[i] = 0;
  }
  if (!by_rest.empty()) {
    // a run that would leave fewer rows than the floor takes its whole cut where the passes hold it; where they do not,
    // it leaves the floor's rows, or waits for a later pass
    uint32_t spare = rows * passes - (passes > 1 && jobs.size() > 1 ? (passes - 1) * kPassRowAlign : 0);
    for (const uint32_t n : share) spare -= std::min(spare, n);
    for (size_t i : by_rest) {
      const uint32_t rest_rows = cuts[i].n - share[i];
      if (share[i] == 0 || rest_rows == 0 || rest_rows >= floor) continue;
      uint32_t n = cuts[i].n;
      if (rest_rows > spare) {
        n = n > floor ? (n - floor) / kPassRowAlign * kPassRowAlign : 0;
        if (n < kMinPassRun) n = 0;
      }
      spare = spare + share[i] - n;
      share[i] = n;
    }
  }
  call.jobs.clear();
  call.chunks.clear();
  const uint32_t df_cap = engine_.df_staging_cap();
  const uint32_t df_win = engine_.df_window();
  uint32_t df_used = 0;
  std::vector<size_t> by_age(jobs.size());
  std::iota(by_age.begin(), by_age.end(), size_t(0));
  std::sort(by_age.begin(), by_age.end(), [&](size_t x, size_t y) { return jobs[x]->order < jobs[y]->order; });
  for (const size_t i : by_age) {
    const Job& j = *jobs[i];
    BatchEngineIface::Chunk c = cuts[i];
    c.cut_end = c.snap != 0 ? c.snap : j.prefilled + c.n;
    c.reach = drafts_from(j, c.cut_end);
    c.n = std::min(c.n, share[i]);
    if (c.n == 0) continue;   // waits for a later pass
    const auto trim_snaps = [&](BatchEngineIface::Chunk& ch) {
      uint32_t kept = 0;
      for (uint32_t s = 0; s < ch.n_snaps; ++s)
        if (ch.snaps[s] < j.prefilled + ch.n) ch.snaps[kept++] = ch.snaps[s];
      ch.n_snaps = kept;
      if (kept > 0) ch.snap = ch.snaps[kept - 1];
      else if (j.prefilled + ch.n <= ch.snap) ch.snap = 0;
    };
    trim_snaps(c);
    uint32_t need = 0;
    if (df_cap != 0) {
      const uint32_t first_snap = c.n_snaps > 0 ? c.snaps[0] : c.snap;
      need = staged_rows(j.prefilled, c.n, first_snap, df_win);
      if (df_used + need > df_cap) {
        const uint32_t avail = df_cap > df_used ? df_cap - df_used : 0u;
        const uint32_t aligned = avail / kPassRowAlign * kPassRowAlign;
        if (aligned == 0 || (aligned < kMinPassRun && !call.chunks.empty())) continue;
        c.n = std::min(c.n, aligned);
        trim_snaps(c);
        const uint32_t trimmed_first = c.n_snaps > 0 ? c.snaps[0] : c.snap;
        need = staged_rows(j.prefilled, c.n, trimmed_first, df_win);
        if (df_used + need > df_cap) continue;
      }
    }
    c.last = j.prefilled + c.n == j.req.prompt.size();
    if (!c.last) c.head = nullptr;
    c.ahead = std::min(j.pass_end - std::min(j.pass_end, j.prefilled + c.n), c.n);
    if (pooled(c.slot) && !engine_.take_pages(c.slot, j.prefilled + c.n)) continue;   // sits out this call
    df_used += need;
    call.jobs.push_back(jobs[i]);
    call.chunks.push_back(c);
  }
  // a cut call on passes in flight (tp): its rows in two passes, the first rounded up to the grid, so the call keeps
  // two in flight where a whole pass would hold every row of it - unless the second would be under a minimum run or
  // a pass's share of the engine's floor, or the engine runs so few rows faster in one pass
  uint32_t total = 0, oldest = 0;
  for (size_t i = 0; i < call.chunks.size(); ++i) {
    total += call.chunks[i].n;
    if (call.jobs[i]->order == owed.order) oldest = call.chunks[i].n;
  }
  if (in_turn) owed.rows = owed.rows + total / kOldestShare - std::min(oldest, owed.rows + total / kOldestShare);
  const uint32_t first = (total + 2 * kPassRowAlign - 1) / (2 * kPassRowAlign) * kPassRowAlign;
  call.pass_cap = cut && passes > 1 && !engine_.one_pass(total) && total > first &&
                          total - first >= std::max(kMinPassRun, floor / passes)
                      ? first
                      : 0;
  call.jobs.insert(call.jobs.end(), replays.jobs.begin(), replays.jobs.end());
  call.chunks.insert(call.chunks.end(), replays.chunks.begin(), replays.chunks.end());
}

void Scheduler::prefill_timed(uint32_t card, uint32_t rows, size_t requests, double ms) {
  impl_->cost[card].add(rows, ms);
  if (impl_->step_log && impl_->overlap)
    std::print(stderr, "step log: {:.3f} card {:d} prefill {:.1f} ms {:d} rows of {:d} requests (fit {:.1f} ms + {:.4f} "
               "a row)\n", now(), card, ms, rows, requests, impl_->cost[card].fixed_ms(), impl_->cost[card].row_ms());
}

// After the prefill call: `error` null when every chunk went in; a SlotsFailed fails only the
// chunks it names, any other error every chunk of the call.
void Scheduler::prefill_done(PrefillCall& call, std::exception_ptr error) {
  std::vector<std::string> failed(call.jobs.size());
  if (error) {
    try {
      std::rethrow_exception(error);
    } catch (const SlotsFailed& f) {
      for (size_t i = 0; i < failed.size(); ++i)
        failed[i] = i < f.errors.size() ? f.errors[i] : std::string(f.what());
    } catch (const std::exception& e) {
      calls_failed(call.jobs, e.what());
      return;
    }
  }
  for (size_t i = 0; i < call.chunks.size(); ++i) {   // a call that ended early
    BatchEngineIface::Chunk& c = call.chunks[i];
    if (!c.walk || !failed[i].empty()) continue;
    const uint32_t read = engine_.pos(c.slot) - call.jobs[i]->prefilled;
    if (read == c.n) continue;
    c.n = read;
    c.last = false;
  }
  // A prompt that is in gives its first id before the call's snapshots are stored: a client waits for that id, nobody for
  // them - unless the server writes ids first (force_due), which move the slot past its prompt's end.
  const auto first = [&](size_t i) { return failed[i].empty() && call.chunks[i].last; };
  const auto forced = [&](size_t i) { return call.jobs[i]->req.force_due && call.jobs[i]->req.force_due(); };
  std::vector<bool> given(call.jobs.size(), false);
  for (size_t i = 0; i < call.jobs.size(); ++i) {
    if (!first(i) || forced(i)) continue;
    given[i] = true;
    prompt_in(call.jobs[i]);
  }
  for (size_t i = 0; i < call.jobs.size(); ++i) {
    const auto& j = call.jobs[i];
    const BatchEngineIface::Chunk& c = call.chunks[i];
    if (j->finished_) continue;   // its first id's callback threw
    if (!failed[i].empty()) {
      call_failed(j, failed[i]);
      continue;
    }
    try {
      if (c.replay) {   // split-last: the last prompt id went through the decode replay; or ids of a paused request
        j->prefilled += c.n;
        for (uint32_t k = 0; cache_ && k < c.n; ++k) cache_->fed(c.slot, c.ids[k]);
      } else {
        j->prefilled += c.n;
        if (cache_ && (c.n_snaps > 0 || c.snap)) {   // mid-chunk snapshot points: state from each call shadow
          const auto store_mid = [&](uint32_t at) {
            engine_.snap_view_at(c.slot, at);
            try {
              cache_->prefilled_snap(c.slot, at, j->pass_end);
            } catch (...) {
              engine_.snap_view_at(c.slot, 0);
              throw;
            }
            engine_.snap_view_at(c.slot, 0);
          };
          if (c.n_snaps > 0) {
            for (uint32_t s = 0; s < c.n_snaps; ++s) store_mid(c.snaps[s]);
          } else {
            store_mid(c.snap);
          }
        }
        // The prompt-end snapshot: at the request's prompt's len, or at len - 1 under split-last.
        if (cache_ && (call.passed == 0 || call.passed != j->prefilled)) {   // taken inside the call where it ended early there
          if (j->prefilled == hint_snap(*j) && j->prefilled != j->pass_end)
            cache_->prefilled_snap(c.slot, j->prefilled, j->pass_end);
          else cache_->prefilled(c.slot, j->prefilled, j->prefilled == j->pass_end, j->pass_end);
        }
      }
    } catch (const std::exception& e) {
      finish(j, Finish::Error, e.what());
      continue;
    }
    if (!c.last) continue;
    if (!given[i]) prompt_in(j);
    if (j->max_tokens == 0) finish(j, Finish::Length);
  }
}

// Whether no other request holds a slot.
bool Scheduler::alone(uint32_t slot) const {
  return std::ranges::none_of(impl_->slots,
                              [&](const std::shared_ptr<Job>& o) { return o && o->slot != static_cast<int>(slot); });
}

void Scheduler::ready_later(const std::shared_ptr<Job>& j) {
  if (!j->req.on_ready || j->finished_) return;
  impl_->ready.push_back(j);
  common::beside = {[](void* s) noexcept { static_cast<Scheduler*>(s)->ready_now(); }, this};
}

void Scheduler::ready_now() noexcept {
  common::beside = {};
  for (const auto& j : std::exchange(impl_->ready, {}))
    if (!j->finished_) j->req.on_ready();
}

// The prompt's last chunk left the first id pending.
void Scheduler::peek_first(const std::shared_ptr<Job>& j) {
  if (j->req.force_due && j->req.force_due()) {   // thinking budget 0: the close of the reasoning comes first
    force(j);
    if (j->finished_ || j->state != Job::State::Decoding) return;
  }
  try {
    if (j->req.masked) engine_.redraw_banned(static_cast<uint32_t>(j->slot), *j->req.masked);
    peek(j, j->req.on_token);
    if (j->peeked && j->req.on_ready) j->req.on_ready();   // the first id waits for no step
    // In-place reuse keeps prompt rows only. No later request reads the answer's final row.
    if (opts_.reuse_prompt_kv && j->peeked_ends) finish(j, *j->peeked_ends);
  } catch (const std::exception& error) {
    finish(j, Finish::Error, error.what());
  }
}

// The slot's pending id goes through the per-id rules - and out through `on_id` - now, before the step that returns
// it first; the round consumes it there (fed, counted), so the engine and the cache get the same calls in the same
// order. An id that ends the request still waits for that step: the slot holds it.
void Scheduler::peek(const std::shared_ptr<Job>& j, const std::function<bool(uint32_t)>& on_id) {
  j->peeked = engine_.pending_id(static_cast<uint32_t>(j->slot), j->req.sampling);
  j->peeked_ends.reset();
  if (!j->peeked) return;
  const uint32_t id = *j->peeked;
  if (impl_->eos.contains(id) && !j->req.ignore_eos && j->fin.completion_tokens >= j->req.min_tokens) {
    j->peeked_ends = Finish::Stop;
    return;
  }
  ++j->fin.completion_tokens;
  if (impl_->lookup && opts_.lookup_history != 0) j->out.push_back(id);
  j->kept.push_back(id);
  if (on_id && !on_id(id)) j->peeked_ends = Finish::Stop;
  else if (j->steps + 1 >= j->max_tokens) j->peeked_ends = Finish::Length;
}

// After a round: the id its last row gave. Not of a request with masked ids or a grammar, whose pending id may still be
// redrawn, and not where the step that consumes it has no page yet: a request that gets none ends without that id.
void Scheduler::peek_next(const std::shared_ptr<Job>& j) {
  if (j->finished_ || j->state != Job::State::Decoding || j->req.masked || j->req.sampling.grammar) return;
  try {
    const uint32_t slot = static_cast<uint32_t>(j->slot);
    if (pooled(slot) && engine_.pos(slot) >= engine_.pages_held(slot) * engine_.block()) return;
    peek(j, j->req.on_ahead ? j->req.on_ahead : j->req.on_token);
    if (opts_.reuse_prompt_kv && j->peeked_ends) {
      const bool settled = !j->req.on_settled || j->req.on_settled();
      finish(j, settled ? *j->peeked_ends : Finish::Stop);
    }
  } catch (const std::exception& error) {   // a throwing callback ends this request only
    finish(j, Finish::Error, error.what());
  }
}

// The guard's close of the reasoning (SchedRequest::force_due): the slot holds exactly the ids the request consumed,
// the close's ids go through its decode replay - the --prefix-split-last path - leaving the next id pending (the
// one sampled before the close is dropped), and each passes the per-id rules as a generated id.
void Scheduler::force(const std::shared_ptr<Job>& j) {
  if (j->finished_ || j->state != Job::State::Decoding || j->slot < 0) return;
  const uint32_t slot = static_cast<uint32_t>(j->slot);
  try {
    const std::vector<uint32_t> ids = j->req.take_forced(j->steps < j->max_tokens ? j->max_tokens - j->steps : 0);
    if (ids.empty()) return;
    const uint32_t n = static_cast<uint32_t>(ids.size());
    if (pooled(slot) && !grow(j, engine_.pos(slot) + n, /*end=*/false)) {
      finish(j, Finish::Length);
      return;
    }
    BatchEngineIface::Chunk replay{slot, ids.data(), n, true, true, &j->req.sampling, 0,
                                   j->req.masked ? &*j->req.masked : nullptr};
    replay.rng = &j->rng;
    engine_.prefill({replay});
    (void)engine_.pending_id(slot, j->req.sampling);   // a sampled request draws its next id from the replay's row now
    for (uint32_t id : ids) {
      if (cache_) cache_->fed(slot, id);
      if ((impl_->lookup || impl_->inside)) impl_->matchers[slot]->append(id);
      ++j->steps;
      ++j->fin.completion_tokens;
      if (impl_->lookup && opts_.lookup_history != 0) j->out.push_back(id);
      j->kept.push_back(id);
      if (j->req.on_token && !j->req.on_token(id)) {
        finish(j, Finish::Stop);
        return;
      }
    }
    if (j->steps >= j->max_tokens) finish(j, Finish::Length);
    ready_later(j);
  } catch (const std::exception& error) {
    if (cache_) cache_->fail(slot);
    finish(j, Finish::Error, error.what());
  }
}

// one speculative iteration over every decoding slot; each row's run goes through the per-id rules in
// order, and the ids past the one that ends a request are handed back before its request-end snapshot.
// With prompt lookup each row carries its request's proposer; a SlotsFailed fails only the rows it names.
// One speculative step's rows: every decoding request whose card `take` accepts (and has no chunk in flight), its K from
// its own policy, dealt within the card's (or the engine's) row budget.
void Scheduler::spec_rows(std::function_ref<bool(uint32_t card)> take, std::vector<std::shared_ptr<Job>>& jobs,
                          std::vector<BatchEngineIface::SpecRow>& rows) {
  const uint32_t cap = impl_->cap;
  std::vector<uint32_t> ks;
  const std::vector<bool> busy = chunk_on_card();
  for (const auto& j : impl_->slots) {
    if (!j || j->state != Job::State::Decoding || j->cancelled_ || j->pending_force) continue;
    const uint32_t card = impl_->slot_card[static_cast<uint32_t>(j->slot)];
    if (busy[card] || !take(card)) continue;
    if (j->req.masked) engine_.redraw_banned(static_cast<uint32_t>(j->slot), *j->req.masked);
    jobs.push_back(j);
    if (j->peeked_ends) {   // the step only consumes its last id: no drafts, no policy
      ks.push_back(0);
      continue;
    }
    const uint32_t k = j->step_k   ? j->step_k->begin(engine_.pos(static_cast<uint32_t>(j->slot)))
                       : j->policy ? j->policy->next(engine_.pos(static_cast<uint32_t>(j->slot)))
                                   : std::min(opts_.spec_fixed_k, cap);
    ks.push_back(impl_->deepest && k > 0 ? cap : std::min(k, cap));
  }
  // a request inside a lookup run is dealt drafts by what that run keeps, up to the deepest K: the drafter's K and
  // acceptance say nothing of a copy
  const auto in_run = [&](size_t i) {
    return opts_.dflash_lookup_deal && !jobs[i]->peeked_ends && jobs[i]->inside->in_lookup();
  };
  // the engine's row budget for this many rows (0: none) - every row keeps its pending id, and the drafts
  // left are dealt one at a time round the rows, the longest-running request first, each up to its own K: an even deal
  // keeps more ids a step than a deep block for the oldest row.
  // Replica x slots (overlaps_prefill()): each card's rows against that card's own budget.
  const auto deal = [&](std::vector<size_t> by_age, uint32_t budget) {
    std::sort(by_age.begin(), by_age.end(), [&](size_t a, size_t b) { return jobs[a]->order < jobs[b]->order; });
    uint32_t left = budget > by_age.size() ? budget - static_cast<uint32_t>(by_age.size()) : 0;
    std::vector<uint32_t> want = ks;
    for (size_t i : by_age) {
      if (in_run(i)) want[i] = cap;
      ks[i] = 0;
    }
    for (bool dealt = true; left > 0 && dealt;) {
      dealt = false;
      for (size_t i : by_age)
        if (left > 0 && ks[i] < want[i]) {
          ++ks[i];
          --left;
          dealt = true;
        }
    }
  };
  // with the engine's cost table (row_cost) the drafts are dealt by server::deal_by_cost - the count
  // of drafts with the most expected ids per cost of the step (a wider list costs more, so four requests at K 7 only
  // where their acceptance pays for the 32 rows); the requests' own acceptance (alpha). Where the engine's prices say all
  // (prices_alone) AdaptiveK's K is no bound: it is the best on one request's lists, and a draft in a list several
  // requests share costs less, often nothing.
  const auto deal_cost = [&](std::vector<size_t> by_age, uint32_t budget) {
    std::sort(by_age.begin(), by_age.end(), [&](size_t a, size_t b) { return jobs[a]->order < jobs[b]->order; });
    std::vector<uint32_t> slots;
    for (size_t i : by_age) slots.push_back(static_cast<uint32_t>(jobs[i]->slot));
    if (engine_.row_cost(slots, std::vector<uint32_t>(by_age.size(), 0)) <= 0) return false;
    std::vector<double> alpha;
    std::vector<uint32_t> want;
    for (size_t i : by_age) {
      alpha.push_back(in_run(i) ? jobs[i]->inside->alpha() : jobs[i]->policy ? jobs[i]->policy->alpha() : 0.8);
      const bool priced = jobs[i]->policy && !jobs[i]->step_k && !jobs[i]->peeked_ends &&
                          engine_.prices_alone(static_cast<uint32_t>(jobs[i]->slot), static_cast<uint32_t>(by_age.size()));
      want.push_back(in_run(i) ? cap : priced ? std::min(cap, jobs[i]->policy->max_k()) : ks[i]);
    }
    const bool full = engine_.drafts_in_full(slots[0], static_cast<uint32_t>(slots.size()));
    const auto cost = [&](const std::vector<uint32_t>& x) {
      const double c = engine_.row_cost(slots, x);
      return full && !std::isinf(c) ? 1.0 : c;
    };
    const std::vector<uint32_t> dealt = deal_by_cost(alpha, want, budget, cost);
    std::vector<const DraftRetry*> retry;
    for (size_t i : by_age) retry.push_back(&jobs[i]->retry);
    const std::vector<uint32_t> k = deal_retries(dealt, want, retry, budget, cost);
    for (size_t n = 0; n < k.size(); ++n) {
      ks[by_age[n]] = k[n];
      jobs[by_age[n]]->retry.deal(want[n], dealt[n], k[n]);
    }
    return true;
  };
  if (impl_->overlap) {
    std::vector<std::vector<size_t>> on_card(impl_->n_cards);
    for (size_t i = 0; i < jobs.size(); ++i)
      on_card[impl_->slot_card[static_cast<uint32_t>(jobs[i]->slot)]].push_back(i);
    for (uint32_t c = 0; c < impl_->n_cards; ++c) {
      if (on_card[c].empty()) continue;
      if (const uint32_t budget = engine_.card_row_budget(c, static_cast<uint32_t>(on_card[c].size())); budget != 0)
        if (!deal_cost(on_card[c], budget)) deal(on_card[c], budget);
    }
  } else if (const uint32_t budget = engine_.row_budget(static_cast<uint32_t>(jobs.size())); budget != 0) {
    std::vector<size_t> all(jobs.size());
    for (size_t i = 0; i < all.size(); ++i) all[i] = i;
    if (!deal_cost(all, budget)) deal(all, budget);
  }
  if (impl_->pool) {   // the pages the verify writes - with no page for the drafts, a plain step
    std::vector<std::shared_ptr<Job>> kept;
    std::vector<uint32_t> kept_k;
    for (size_t i = 0; i < jobs.size(); ++i) {
      if (!jobs[i]->decoding()) continue;   // an earlier row's growth paused it, or ended it
      if (!pooled(static_cast<uint32_t>(jobs[i]->slot))) {
        kept.push_back(jobs[i]);
        kept_k.push_back(ks[i]);
        continue;
      }
      const uint32_t pos = engine_.pos(static_cast<uint32_t>(jobs[i]->slot));
      if (ks[i] > 0 && !grow(jobs[i], pos + ks[i] + 1, /*end=*/false)) ks[i] = 0;
      if (ks[i] == 0 && !grow(jobs[i], pos + 1)) continue;
      kept.push_back(jobs[i]);
      kept_k.push_back(ks[i]);
    }
    jobs.clear();
    ks.clear();
    for (size_t i = 0; i < kept.size(); ++i)   // a later row's growth may have paused an earlier one
      if (kept[i]->decoding()) {
        jobs.push_back(kept[i]);
        ks.push_back(kept_k[i]);
      }
  }
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& j = jobs[i];
    BatchEngineIface::SpecRow row{static_cast<uint32_t>(j->slot), &j->req.sampling, &j->rng, ks[i], nullptr};
    row.least = j->retry.trying ? std::min(ks[i], 1u) : 0;
    if (impl_->lookup || impl_->inside) {
      j->iter_k = row.k;
      j->proposed = 0;
      j->head_indexed = false;
      j->grammar_proposed = false;
      row.propose = &j->propose;
    }
    if (j->peeked_ends && !impl_->lookup) {
      row.propose = nullptr;
      j->drafted = 0;
      row.drafted = &j->drafted;
      row.last = true;
      rows.push_back(row);
      continue;
    }
    if (impl_->mtp_lookup) {   // the iteration is lookup's when the request's policy proposes
      row.mtp_lookup = true;
      row.confirm = &j->confirm;
    }
    if (impl_->dflash_lookup) {   // the same, inside the drafter
      row.dflash_lookup = true;
      if (opts_.dflash_lookup_deal) {
        row.lookup_alpha = j->inside->alpha();
        row.proposed = &j->proposed;
      }
    }
    if (impl_->inside) row.lookup_cap = &j->lookup_cap;
    j->drafted = row.k;
    row.drafted = &j->drafted;
    if (j->step_k) row.choose = &j->choose;
    rows.push_back(row);
  }
}

// One speculative step's outcome over its rows: `step` runs it (step_spec, or a card's step_spec_end) and returns the
// runs; server.cc's per-id rules for each row.
void Scheduler::spec_results(const std::vector<std::shared_ptr<Job>>& jobs,
                             const std::vector<BatchEngineIface::SpecRow>& rows,
                             std::function_ref<std::vector<std::vector<uint32_t>>()> step) {
  std::vector<std::vector<uint32_t>> runs;
  std::vector<std::string> failed(rows.size());
  try {
    try {
      runs = step();
    } catch (const SlotsFailed& f) {
      runs = f.runs;
      runs.resize(rows.size());
      for (size_t i = 0; i < rows.size(); ++i) failed[i] = i < f.errors.size() ? f.errors[i] : std::string(f.what());
    }
    ready_now();   // a step that waited for no card on this thread
    common::round_part(common::RoundPart::Streams);
    if (runs.size() != rows.size())
      throw std::logic_error("BatchEngineIface::step_spec returned " + std::to_string(runs.size()) +
                             " runs for " + std::to_string(rows.size()) + " rows");
    for (size_t i = 0; i < runs.size(); ++i) {
      if (!failed[i].empty()) continue;
      const bool own = impl_->lookup || jobs[i]->proposed > 0;   // the request's drafts (lookup's)
      const uint32_t most = own ? jobs[i]->proposed : std::max(rows[i].k, jobs[i]->drafted);   // a planned round: past k
      if (runs[i].empty() || runs[i].size() > size_t(most) + 1)
        throw std::logic_error("BatchEngineIface::step_spec returned " + std::to_string(runs[i].size()) +
                               " ids for a row of " + std::to_string(most) + " drafts");
    }
  } catch (const std::exception& error) {
    calls_failed(jobs, error.what());
    return;
  }
  // Every row's ids are consumed (its slot truncated to them) before any request ends: an engine that commits a
  // step's runs together (Inkling's) commits every slot's run at the request-end snapshot, so a later row's
  // truncate_to must come first.
  struct Ended {
    std::shared_ptr<Job> job;
    Finish::Reason reason;
    std::string error;
    bool call = false;   // the engine's call failed for it
  };
  std::vector<Ended> ends;
  std::vector<std::shared_ptr<Job>> forces;   // the guard's close of the reasoning, after every row's truncation
  std::vector<std::shared_ptr<Job>> peeks;    // the requests that go on: the id their last row gave goes out as well
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& j = jobs[i];
    const uint32_t slot = rows[i].slot, k = rows[i].k;
    if (!failed[i].empty()) {
      ends.push_back({j, Finish::Error, failed[i], /*call=*/true});
      continue;
    }
    try {   // a throwing callback ends this request only; the next rows still get their ids
      std::vector<uint32_t>& run = runs[i];
      // the slot keeps the run's first `ids`: cut once, after the request's rules have run over it
      const auto keep = [&, whole = run.size()](size_t ids) {
        if (ids < whole) engine_.truncate_to(slot, engine_.pos(slot) - static_cast<uint32_t>(whole - ids));
      };
      // SchedRequest::masked: the run ends just before its first banned id (the next step's redraw replaces it)
      if (j->req.masked && j->req.masked->banned)
        for (size_t at = 1; at < run.size(); ++at)
          if (std::ranges::find(*j->req.masked->banned, run[at]) != j->req.masked->banned->end()) {
            run.resize(at);
            break;
          }
      const uint32_t kept_drafts = static_cast<uint32_t>(run.size() - 1);
      // each proposer learns from its own iterations, as server.cc's next_lookup_inside.
      const bool own = impl_->lookup || j->proposed > 0;
      if (j->peeked_ends) {   // drafted nothing
      } else if (impl_->lookup) {
        if (j->policy) j->policy->observe(j->proposed, kept_drafts);   // server.cc's next_lookup
      } else if (own) {
        if (!j->grammar_proposed) j->inside->observe(j->proposed, kept_drafts);
      } else if (j->step_k) {
        j->step_k->observe(kept_drafts, k);
        if (impl_->mtp_lookup) j->inside->observe_head(j->step_k->verified(), kept_drafts);
      } else if (j->policy) {
        const uint32_t made = j->drafted;
        j->policy->observe(made, std::min(made, kept_drafts));
        if (j->inside) j->inside->observe_head(made, kept_drafts);
      } else if (j->inside) {
        j->inside->observe_head(std::min(k, j->drafted), kept_drafts);
      }
      ++j->fin.spec_iters;
      const uint32_t drafted = own ? j->proposed : j->drafted;
      j->fin.spec_drafted += drafted;
      j->retry.checked(drafted, kept_drafts > 0);
      if (common::round_parts) common::round_parts->drafts(own ? j->proposed : k, drafted, kept_drafts);
      if (j->req.on_step) j->req.on_step(drafted, kept_drafts);
      // server.cc's per-id rules over the run; `end` = the reason, at the id that ends the request.
      bool ended = false, forced = false;
      Finish::Reason reason = Finish::Length;
      size_t used = 0;
      for (; used < run.size() && !ended && !forced;) {
        const uint32_t id = run[used++];
        if ((impl_->lookup || impl_->inside) && (used > 1 || !j->head_indexed))
          impl_->matchers[slot]->append(id);
        if (cache_) cache_->fed(slot, id);
        if (j->req.on_fed) j->req.on_fed(id);
        ++j->steps;
        if (const auto peeked = std::exchange(j->peeked, std::nullopt)) {   // its rules have run
          if (id != *peeked) throw std::logic_error("BatchEngineIface::pending_id: the next step returned another id");
          const bool goes_on = !j->req.on_settled || j->req.on_settled();
          if (!goes_on || j->peeked_ends) {
            ended = true;
            reason = goes_on ? *j->peeked_ends : Finish::Stop;
            break;
          }
        } else {
          const bool is_eos = impl_->eos.contains(id);
          if (is_eos && !j->req.ignore_eos && j->fin.completion_tokens >= j->req.min_tokens) {
            ended = true;
            reason = Finish::Stop;
            break;
          }
          ++j->fin.completion_tokens;
          if (impl_->lookup && opts_.lookup_history != 0) j->out.push_back(id);
          j->kept.push_back(id);
          if (j->req.on_token && !j->req.on_token(id)) {
            ended = true;
            reason = Finish::Stop;
            break;
          }
          if (j->steps >= j->max_tokens) {
            ended = true;
            reason = Finish::Length;
            break;
          }
        }
        forced = j->req.force_due && j->req.force_due();   // the rest of the run is dropped, the close takes its place
      }
      j->fin.spec_accepted += static_cast<uint32_t>(used - 1);
      keep(used);   // exactly the ids consumed; then the request-end snapshot (finish)
      if (!ended && !forced) {
        peeks.push_back(j);
        continue;
      }
      if (forced) { if (impl_->in_prefill_yield) j->pending_force = true; else forces.push_back(j); }
      else ends.push_back({j, reason, {}});
    } catch (const std::exception& error) {
      if (cache_) cache_->fail(slot);   // the ids after the throw were never consumed by the request
      ends.push_back({j, Finish::Error, error.what()});
    }
  }
  for (const auto& j : peeks) peek_next(j);
  common::round_part(common::RoundPart::Ends);
  if (cache_) cache_->settle_ended();   // copies that ran beside this step
  for (auto& e : ends) {
    if (e.call) call_failed(e.job, e.error);
    else finish(e.job, e.reason, std::move(e.error));
  }
  for (const auto& j : jobs) ready_later(j);
  for (const auto& j : forces) {
    force(j);
    peek_next(j);
  }
}


bool Scheduler::spec_round() {
  if (impl_->per_card) return spec_cards();
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<BatchEngineIface::SpecRow> rows;
  common::round_part(common::RoundPart::Choose);
  spec_rows([](uint32_t) { return true; }, jobs, rows);
  if (rows.empty()) return false;
  common::round_part(common::RoundPart::DraftBuild);
  spec_results(jobs, rows, [&] { return engine_.step_spec(rows); });
  return true;
}

// Per-card stepping (BatchEngineIface::steps_per_card, --parallel replica): each card's step starts as soon as that card
// is free and is joined when it is done, so a card never waits for the other's step (a 1-row step beside an 8-row
// verify). Each card's rows and calls are the ones the joined step gave them: the same policy calls, in the same order.
bool Scheduler::spec_cards() {
  bool did = false;
  std::vector<bool> joined(impl_->n_cards, false);
  for (uint32_t c = 0; c < impl_->n_cards; ++c) {
    Impl::CardStep& st = impl_->steps[c];
    if (!st.on || !engine_.step_ready(c)) continue;
    st.on = false;
    joined[c] = true;
    --impl_->steps_inflight;
    if (impl_->step_log)   // the card's step, from its start to this join
      std::print(stderr, "step log: {:.3f} decode {:.1f} ms {:d} requests\n", impl_->step_t0[c],
                 (now() - impl_->step_t0[c]) * 1e3, st.jobs.size());
    const common::RoundTimed timed(impl_->round(c));
    spec_results(st.jobs, st.rows, [&] { return engine_.step_spec_end(c); });
    if (common::round_parts)
      std::print(stderr, "step log: card {:d} {}\n", c, common::round_parts->end(st.jobs.size()));
    st.jobs.clear();
    st.rows.clear();
    did = true;
  }
  // A card with a request waiting to prefill runs that chunk first (overlapped_prefills after the step): chunk, step,
  // chunk, step, as with the joined step.
  // A card just joined with a free slot while a request waits starts its next step at the next tick instead, so that
  // tick's grants see it idle: a card whose step runs is never asked for its pages (card_busy), and with each card
  // stepping back to back a waiting request would be placed only once a card has no row left.
  bool queued = false;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    queued = impl_->queued() != 0;
  }
  std::vector<bool> prefilling(impl_->n_cards, false), room(impl_->n_cards, false);
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    const std::shared_ptr<Job>& j = impl_->slots[s];
    if (!j) room[impl_->slot_card[s]] = true;
    if (j && !j->inflight && j->state == Job::State::Prefilling && !j->cancelled_) prefilling[impl_->slot_card[s]] = true;
  }
  for (uint32_t c = 0; c < impl_->n_cards; ++c) {
    Impl::CardStep& st = impl_->steps[c];
    if (st.on || (joined[c] && (prefilling[c] || (queued && room[c])))) continue;
    const common::RoundTimed timed(impl_->round(c));
    if (common::round_parts) common::round_parts->begin(common::RoundPart::Choose);
    spec_rows([c](uint32_t card) { return card == c; }, st.jobs, st.rows);
    if (st.rows.empty()) {
      if (common::round_parts) common::round_parts->stop();
      continue;
    }
    common::round_part(common::RoundPart::DraftBuild);   // the card's thread goes on from here until the join
    try {
      engine_.step_spec_begin(st.rows);
    } catch (const std::exception& error) {   // nothing was started (the engine checks before it posts)
      for (const auto& j : st.jobs) finish(j, Finish::Error, error.what());
      st.jobs.clear();
      st.rows.clear();
      did = true;
      continue;
    }
    st.on = true;
    impl_->step_t0[c] = now();
    ++impl_->steps_inflight;
    did = true;
  }
  ready_now();   // the cards' own threads wait for them
  return did;
}

bool Scheduler::decode_round() {
  if (impl_->spec) return spec_round();   // prompt lookup
  std::vector<std::shared_ptr<Job>> jobs;
  std::vector<BatchEngineIface::Row> rows;
  common::round_part(common::RoundPart::Choose);
  const std::vector<bool> busy = chunk_on_card();
  bool finished = false;
  for (std::shared_ptr<Job> j : impl_->slots) {   // a copy: grow() may finish the job and empty its slot
    if (!j || j->state != Job::State::Decoding || j->cancelled_ || j->pending_force ||
        busy[impl_->slot_card[static_cast<uint32_t>(j->slot)]]) continue;
    const uint32_t slot = static_cast<uint32_t>(j->slot);
    if (pooled(slot) && !grow(j, engine_.pos(slot) + 1)) continue;   // the page the step writes
    if (j->req.masked && !j->peeked) engine_.redraw_banned(slot, *j->req.masked);
    jobs.push_back(j);
    rows.push_back({slot, &j->req.sampling, &j->rng});
  }
  for (size_t i = jobs.size(); i-- > 0;)   // a later row's growth may have paused an earlier one
    if (!jobs[i]->decoding()) {
      jobs.erase(jobs.begin() + std::ptrdiff_t(i));
      rows.erase(rows.begin() + std::ptrdiff_t(i));
    }
  if (rows.empty()) return finished;
  std::vector<uint32_t> ids;
  std::vector<std::string> failed(rows.size());
  common::round_part(common::RoundPart::DraftBuild);
  try {
    try {
      ids = engine_.step_batch(rows);
    } catch (const SlotsFailed& f) {   // the rows it names fail, the others stand
      ids.assign(rows.size(), 0);
      for (size_t i = 0; i < rows.size(); ++i) {
        failed[i] = i < f.errors.size() ? f.errors[i] : std::string(f.what());
        if (failed[i].empty() && (i >= f.runs.size() || f.runs[i].size() != 1))
          throw std::logic_error("BatchEngineIface::step_batch: SlotsFailed without a completed row's id");
        if (failed[i].empty()) ids[i] = f.runs[i][0];
      }
    }
    ready_now();   // a step that waited for no card on this thread
    common::round_part(common::RoundPart::Streams);
    if (ids.size() != rows.size())
      throw std::logic_error("BatchEngineIface::step_batch returned " + std::to_string(ids.size()) +
                             " ids for " + std::to_string(rows.size()) + " rows");
  } catch (const std::exception& error) {
    calls_failed(jobs, error.what());
    return true;
  }
  if (cache_) cache_->settle_ended();   // copies that ran beside this step
  // server.cc's per-id rules, per row: the id is consumed (fed) whatever happens next.
  std::vector<std::shared_ptr<Job>> forces;   // the guard's close of the reasoning, once every row's id is in
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& j = jobs[i];
    if (!failed[i].empty()) {
      call_failed(j, failed[i]);
      continue;
    }
    const uint32_t id = ids[i];
    try {   // a throwing on_token ends this request only; the next rows still get their ids
      if (cache_) cache_->fed(rows[i].slot, id);
      if (j->req.on_fed) j->req.on_fed(id);
      ++j->steps;
      if (const auto peeked = std::exchange(j->peeked, std::nullopt)) {   // its rules have run
        if (id != *peeked) throw std::logic_error("BatchEngineIface::pending_id: the next step returned another id");
        if (j->req.on_settled && !j->req.on_settled()) finish(j, Finish::Stop);
        else if (j->peeked_ends) finish(j, *j->peeked_ends);
        else if (j->req.force_due && j->req.force_due()) {
          if (impl_->in_prefill_yield) j->pending_force = true;
          else forces.push_back(j);
        } else peek_next(j);
        continue;
      }
      const bool is_eos = impl_->eos.contains(id);
      if (is_eos && !j->req.ignore_eos && j->fin.completion_tokens >= j->req.min_tokens) {
        finish(j, Finish::Stop);
        continue;
      }
      ++j->fin.completion_tokens;
      j->kept.push_back(id);
      if (j->req.on_token && !j->req.on_token(id)) {
        finish(j, Finish::Stop);
        continue;
      }
      if (j->steps >= j->max_tokens) finish(j, Finish::Length);
      else if (j->req.force_due && j->req.force_due()) {
        if (impl_->in_prefill_yield) j->pending_force = true;
        else forces.push_back(j);
      } else peek_next(j);
    } catch (const std::exception& error) {
      finish(j, Finish::Error, error.what());
    }
  }
  common::round_part(common::RoundPart::Ends);
  for (const auto& j : jobs) ready_later(j);
  for (const auto& j : forces) {
    force(j);
    peek_next(j);
  }
  return true;
}

// Replica x slots: the cards with a chunk in flight (started, not yet joined - finished or not). Their rows sit out
// the step: the step would wait behind a running chunk, and one that finished is joined (with the cache's hooks) at
// the next tick before the card steps - so a card runs chunk, step, chunk, step. One slot per card: a card with a
// chunk has no decoding row, nothing changes.
std::vector<bool> Scheduler::chunk_on_card() const {
  std::vector<bool> on(impl_->n_cards, false);
  for (uint32_t s = 0; s < impl_->n_slots; ++s)
    if (impl_->slots[s] && impl_->slots[s]->inflight) on[impl_->slot_card[s]] = true;
  return on;
}

// the overlapping engine's prefills. Joins every slot whose chunk is done (its
// prefill_done: the cache hooks, Decoding when the prompt is in), then starts the next chunk of
// every prefilling slot with none in flight - all of them in one prefill_begin, so two prompts
// prefill on their two cards at once. Returns true when it joined or started anything.
// Replica x slots: at most one chunk in flight per card - the oldest prefilling request's there.
// Before the step (!after_step) the joins and the cards with no decoding row; after the step the
// other cards, so a card with rows decoding runs chunk, step, chunk, step (the slots' interleave on
// one card) and its rows sit out only the ticks its chunk runs. One slot per card: a
// prefilling card has no decoding row, so everything starts before the step, as before.
bool Scheduler::overlapped_prefills(bool after_step) {
  bool did = false;
  for (uint32_t s = 0; s < impl_->n_slots && !after_step; ++s) {
    const std::shared_ptr<Job> j = impl_->slots[s];
    if (!j || !j->inflight || !engine_.prefill_ready(s)) continue;
    std::exception_ptr error;
    try {
      engine_.prefill_end(s);
    } catch (...) {
      error = std::current_exception();
    }
    j->inflight = false;
    --impl_->inflight;
    PrefillCall call;
    call.jobs.push_back(j);
    call.chunks.push_back(j->chunk);
    j->fin.prefill_ms += (now() - impl_->call_t0[impl_->slot_card[s]]) * 1e3;
    if (const uint32_t c = impl_->slot_card[s]; impl_->call_rows[c] != 0) {   // the card's call, joined first here
      prefill_timed(c, impl_->call_rows[c], impl_->call_reqs[c], (now() - impl_->call_t0[c]) * 1e3);
      impl_->call_rows[c] = 0;
      impl_->call_reqs[c] = 0;
    }
    prefill_done(call, error);
    did = true;
  }
  std::vector<bool> taken(impl_->n_cards, false), decoding(impl_->n_cards, false);
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    const std::shared_ptr<Job>& j = impl_->slots[s];
    if (!j) continue;
    if (j->inflight) taken[impl_->slot_card[s]] = true;
    if (j->state == Job::State::Decoding) decoding[impl_->slot_card[s]] = true;
  }
  for (uint32_t c = 0; impl_->per_card && c < impl_->n_cards; ++c)
    if (impl_->steps[c].on) taken[c] = true;   // the card's step runs; its chunk starts once it is joined
  std::vector<std::shared_ptr<Job>> oldest(impl_->n_cards);
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    const std::shared_ptr<Job>& j = impl_->slots[s];
    const uint32_t c = impl_->slot_card[s];
    if (!j || j->inflight || j->state != Job::State::Prefilling || j->cancelled_) continue;
    if (taken[c] || (!after_step && decoding[c])) continue;
    if (!oldest[c] || j->order < oldest[c]->order) oldest[c] = j;
  }
  PrefillCall start;
  if (engine_.pass_rows() != 0) {
    // a pass engine's card: one pass over every prefilling request of the card (pack_pass), one call a card
    for (uint32_t c = 0; c < impl_->n_cards; ++c) {
      if (!oldest[c]) continue;
      PrefillCall card;
      for (uint32_t s = 0; s < impl_->n_slots; ++s) {
        const std::shared_ptr<Job>& j = impl_->slots[s];
        if (j && !j->inflight && j->state == Job::State::Prefilling && !j->cancelled_ && impl_->slot_card[s] == c)
          card.jobs.push_back(j);
      }
      std::sort(card.jobs.begin(), card.jobs.end(), [](const auto& a, const auto& b) { return a->order < b->order; });
      pack_pass(card, decoding[c], c);
      engine_.set_pass_cap(c, card.pass_cap);
      start.jobs.insert(start.jobs.end(), card.jobs.begin(), card.jobs.end());
      start.chunks.insert(start.chunks.end(), card.chunks.begin(), card.chunks.end());
    }
  } else {
    for (const std::shared_ptr<Job>& j : oldest) {
      if (!j) continue;
      start.jobs.push_back(j);
      start.chunks.push_back(next_chunk(*j, true));
    }
  }
  if (start.jobs.empty()) return did;
  try {
    ring_filled(start);
    engine_.prefill_begin(start.chunks);
  } catch (const std::exception& error) {   // nothing was started (the engine checks before it posts)
    for (const auto& j : start.jobs) finish(j, Finish::Error, error.what());
    return true;
  }
  for (const auto& [job, chunk] : std::views::zip(start.jobs, start.chunks)) {
    job->inflight = true;
    job->chunk = chunk;
    ++impl_->inflight;
    const uint32_t c = impl_->slot_card[chunk.slot];
    if (impl_->call_rows[c] == 0) impl_->call_t0[c] = now();
    impl_->call_rows[c] += chunk.replay ? 0 : chunk.n;
    ++impl_->call_reqs[c];
  }
  return true;
}

// what a request reserves at its grant - its prompt, one page of output and a verify's rows - within
// the cap. Never all of max_tokens: agent clients ask for the whole context, and the pool would serve one at a time.
uint32_t Scheduler::reserve_upto(const Job& job, uint32_t slot) const {
  const uint64_t upto = uint64_t(job.req.prompt.size()) + engine_.block() + impl_->cap + 1;
  return static_cast<uint32_t>(std::min<uint64_t>(upto, impl_->slot_len[slot]));
}

// the slot's card has a KV page pool (one card: the engine has one).
bool Scheduler::pooled(uint32_t slot) const { return impl_->pool && impl_->card_pool[impl_->slot_card[slot]]; }

// Two slots' pages come from one pool (their cards' groups, BatchEngineIface::pool_group).
bool Scheduler::same_pool(uint32_t a, uint32_t b) const {
  const uint32_t ca = impl_->slot_card[a], cb = impl_->slot_card[b];
  return impl_->pool_group.empty() ? ca == cb : impl_->pool_group[ca] == impl_->pool_group[cb];
}

// What a slot's request counts against: with several pairs the pair (its card's pool group), else its card.
uint32_t Scheduler::pair_of(uint32_t slot) const {
  const uint32_t card = impl_->slot_card[slot];
  return impl_->n_pairs > 1 && !impl_->pool_group.empty() ? impl_->pool_group[card] : card;
}

// Several pairs: the pair a new request queues on (-1: every pair's queue is full), `queued` the requests each pair's
// queue holds. A pair with a free slot beyond its queued requests starts the request now; among those the one holding
// the longest prefix of it, else the fewest running and queued requests, then the most free pages (a request granted
// this tick has taken no pages yet, so the count of requests comes first). With no such pair the request waits: on the
// pair holding its prefix if that queue has room, else on the least loaded one.
int Scheduler::pick_pair(const Job& job, const std::vector<size_t>& queued) const {
  const uint32_t np = impl_->n_pairs;
  const size_t need = job.req.prompt.size() + 1;
  std::vector<uint32_t> match(np, 0), running(np, 0), pages(np, 0);
  std::vector<size_t> free_fit(np, 0), free_all(np, 0);   // free slots (the prompt fits), free slots
  std::vector<bool> fits(np, false);
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    const uint32_t p = pair_of(s);
    fits[p] = fits[p] || impl_->slot_len[s] >= need;
    if (impl_->slots[s]) {
      ++running[p];
      continue;
    }
    ++free_all[p];
    if (impl_->slot_len[s] < need) continue;
    ++free_fit[p];
    const uint32_t m = session_match(job, s);
    match[p] = std::max(match[p], m);
    if (pooled(s) && !card_busy(impl_->slot_card[s]))
      pages[p] = std::max(pages[p], engine_.card_pages_free(impl_->slot_card[s]));
  }
  int best = -1;
  const auto better = [&](uint32_t p) {
    if (best < 0) return true;
    const uint32_t b = static_cast<uint32_t>(best);
    if (match[p] != match[b]) return match[p] > match[b];
    if (running[p] + queued[p] != running[b] + queued[b]) return running[p] + queued[p] < running[b] + queued[b];
    return pages[p] > pages[b];
  };
  for (const bool start : {true, false}) {
    for (uint32_t p = 0; p < np; ++p) {
      const bool ok = start ? free_fit[p] > queued[p] : fits[p] && queued[p] < free_all[p] + opts_.queue_depth;
      if (ok && better(p)) best = static_cast<int>(p);
    }
    if (best >= 0) break;
  }
  return best;
}

// Several pairs: up to `n` requests from the queues of pairs with no free slot, for `pair`, which has free slots left
// after its own queue: it would wait for a running request there (every session of that pair is running), and starts
// now on this pair, cold.
void Scheduler::steal(uint32_t pair, size_t n, std::vector<std::shared_ptr<Job>>& into) {
  std::vector<uint32_t> free_on(impl_->n_pairs, 0);
  for (uint32_t s = 0; s < impl_->n_slots; ++s) free_on[pair_of(s)] += !impl_->slots[s];
  std::lock_guard<std::mutex> lock(impl_->mu);
  for (uint32_t o = 0; o < impl_->n_pairs && n != 0; ++o) {
    if (o == pair || free_on[o] != 0) continue;
    auto& q = impl_->pair_waiting[o];
    while (n != 0 && !q.empty()) {
      into.push_back(q.front());
      q.pop_front();
      --n;
    }
  }
}

// Several pairs: the arrived requests, in order, each to a pair's queue (pick_pair); one every queue is full for stays
// at the head of the arrivals.
void Scheduler::place_waiting() {
  std::vector<std::shared_ptr<Job>> arrived;
  std::vector<size_t> queued(impl_->n_pairs, 0);
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    arrived.assign(impl_->waiting.begin(), impl_->waiting.end());
    impl_->waiting.clear();
    for (uint32_t p = 0; p < impl_->n_pairs; ++p) queued[p] = impl_->pair_waiting[p].size();
  }
  std::vector<std::vector<std::shared_ptr<Job>>> placed(impl_->n_pairs);
  std::vector<std::shared_ptr<Job>> left;
  for (const auto& j : arrived) {
    const int p = pick_pair(*j, queued);
    if (p < 0) {
      left.push_back(j);
      continue;
    }
    ++queued[static_cast<uint32_t>(p)];
    placed[static_cast<uint32_t>(p)].push_back(j);
  }
  std::lock_guard<std::mutex> lock(impl_->mu);
  for (uint32_t p = 0; p < impl_->n_pairs; ++p)
    impl_->pair_waiting[p].insert(impl_->pair_waiting[p].end(), placed[p].begin(), placed[p].end());
  impl_->waiting.insert(impl_->waiting.begin(), left.begin(), left.end());
}

// The positions the slot's resident session holds by the prefix cache's view (0 without a cache).
uint32_t Scheduler::cache_held(uint32_t slot) const { return cache_ ? cache_->held(slot) : 0; }

// The ids of the request's prompt the slot's session holds. In a pool only a match that goes on with that session counts:
// all of it, or all but its last answer (SlotCacheIface::turn_from). A shorter one (a shared system prompt) would drop
// the session from the card for nothing, while a slot holding no pages is free and maps the shared ones.
uint32_t Scheduler::session_match(const Job& job, uint32_t slot) const {
  if (!cache_) return 0;
  const uint32_t m = cache_->match(slot, cache_ids(job));
  return !pooled(slot) || m >= cache_->turn_from(slot) ? m : 0;
}

// The idle slot whose session ended longest ago, holding pages, other than `keep`; -1 when none.
int Scheduler::oldest_idle(uint32_t keep) const {
  int best = -1;
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    // a pool is its group's - only that group's sessions free its pages (a shared pool: every card's).
    if (s == keep || impl_->slots[s] || engine_.pages_held(s) == 0 || !same_pool(s, keep))
      continue;
    if (best < 0 || impl_->ended[s] < impl_->ended[static_cast<uint32_t>(best)]) best = static_cast<int>(s);
  }
  return best;
}

// An idle session leaves the card: its pages go back to the pool. Its blocks and its request-end snapshot are in the
// host prefix cache (stored when its request ended), so its next turn is a prefix cache hit.
void Scheduler::evict(uint32_t slot, uint32_t upto) {
  const uint32_t pages = engine_.pages_held(slot), ids = cache_held(slot);
  engine_.reset(slot);
  const uint32_t held = cache_ ? cache_->evict(slot, upto) : 0;   // the slot holds nothing now; its next grant plans anew
  if (upto < ids)
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card for a new request that continues {:d} of its "
                       "{:d} positions ({:d} KV pages back to the pool; the rest is not held in the prefix cache)\n",
               slot, upto, ids, pages);
  else if (held != 0)
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card for a new request ({:d} KV pages back to the "
                       "pool; its next turn restores {:d} positions from the prefix cache)\n", slot, pages, held);
  else
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card for a new request ({:d} KV pages back to the "
                       "pool; the prefix cache holds no snapshot of it, so its next turn prefills again)\n", slot, pages);
}

// Frees pages until `slot` can take its pages up to `upto` (its own pages count), evicting idle sessions least
// recently used first, the pool grown into the expert cache for what they do not cover. False - and nothing evicted -
// when even every idle session's pages and the pool at its ceiling would not cover it.
bool Scheduler::make_room(uint32_t slot, uint32_t upto, uint32_t extra) {
  const uint32_t blk = engine_.block(), card = impl_->slot_card[slot];
  const uint32_t want = static_cast<uint32_t>((uint64_t(upto) + blk - 1) / blk) + extra;
  const uint32_t own = engine_.pages_held(slot);
  if (want <= own) return true;
  uint32_t idle = 0;
  for (uint32_t s = 0; s < impl_->n_slots; ++s)
    if (s != slot && !impl_->slots[s] && same_pool(s, slot))
      idle += engine_.pages_held(s);
  // past every idle session's pages the pool grows into the expert cache, a segment at a time, up to its ceiling
  const uint32_t room = engine_.kv_pool_ceiling(card) - engine_.card_pool_pages(card);
  if (engine_.card_pages_free(card) + idle + room < want - own) return false;
  while (engine_.card_pages_free(card) + idle < want - own)
    if (!borrow(slot)) return false;
  // A shared page an idle session gives back stays with its other holder, so the count above may promise more.
  while (engine_.card_pages_free(card) < want - own) {
    const int s = oldest_idle(slot);
    if (s < 0) return false;
    evict(static_cast<uint32_t>(s));
  }
  return true;
}

bool Scheduler::borrow(uint32_t slot) {
  if (impl_->in_prefill_yield) return false;
  const uint32_t card = impl_->slot_card[slot];
  const auto t0 = std::chrono::steady_clock::now();
  if (!engine_.borrow_pages(card)) return false;
  std::print(stderr, "scheduler: kv pool full with no idle session - it grew into {} in {:.1f} ms: {:d} pages, {:d} "
                     "of them borrowed, up to {:d}\n",
             engine_.pool_lender(),
             std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
             engine_.card_pool_pages(card), engine_.pages_borrowed(card), engine_.kv_pool_ceiling(card));
  return true;
}

void Scheduler::give_back(uint32_t card) {
  if (impl_->in_prefill_yield) {
    auto& cards = impl_->deferred_returns;
    if (std::find(cards.begin(), cards.end(), card) == cards.end()) cards.push_back(card);
    return;
  }
  if (engine_.pages_borrowed(card) == 0) return;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    bool waits = !impl_->waiting.empty();
    for (const auto& q : impl_->pair_waiting) waits = waits || !q.empty();
    if (waits) return;   // the pages go to the next request
  }
  const auto in_pool = [&](uint32_t s) {
    const uint32_t c = impl_->slot_card[s];
    return impl_->pool_group.empty() ? c == card : impl_->pool_group[c] == impl_->pool_group[card];
  };
  while (engine_.pages_borrowed(card) != 0) {
    const auto t0 = std::chrono::steady_clock::now();
    if (engine_.give_back_pages(card)) {   // its pages unmapped; its experts' copy runs beside the next steps
      std::print(stderr, "scheduler: a segment went back to {} in {:.1f} ms: {:d} KV pages, {:d} of them "
                         "borrowed\n",
                 engine_.pool_lender(),
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                 engine_.card_pool_pages(card), engine_.pages_borrowed(card));
      continue;
    }
    int idle = -1;
    for (uint32_t s = 0; s < impl_->n_slots; ++s) {
      if (!in_pool(s) || engine_.pages_in_last(s) == 0) continue;
      if (impl_->slots[s]) return;   // a running request holds a page of it
      idle = static_cast<int>(s);
    }
    if (idle < 0 || !cache_) return;   // without a prefix store the session stays: its next turn needs its pages
    const uint32_t s = static_cast<uint32_t>(idle), pages = engine_.pages_held(s);
    engine_.reset(s);
    const uint32_t held = cache_->evict(s, UINT32_MAX);
    std::print(stderr, "scheduler: slot {:d}'s idle session left the card so a segment can go back to {} ({:d} KV "
                       "pages; its next turn {})\n", s, engine_.pool_lender(), pages,
               held != 0 ? std::format("restores {:d} positions from the prefix cache", held) : "prefills again");
  }
}

// A running request's pages up to `upto` before a step writes there; idle sessions leave the card for it. With none
// left and `end` (the step's own row, not its drafts) the pool grows into the expert cache, then the newest request
// pauses, then the request ends with "length" - false when it does not get them.
bool Scheduler::grow(const std::shared_ptr<Job>& job, uint32_t upto, bool end) {
  const uint32_t slot = static_cast<uint32_t>(job->slot);
  upto = std::min(upto, impl_->slot_len[slot]);   // near the cap the engine drafts fewer
  while (!engine_.take_pages(slot, upto)) {
    // Mid-prefill yield must not borrow segments (replanning the active walk's ring), evict, pause, or end slots:
    // defer this slot's step until the prefill pass completes.
    if (impl_->in_prefill_yield) return false;
    const int idle = oldest_idle(slot);
    if (idle < 0) {
      if (!end) return false;      // drafts past the free pages: fewer of them, nothing borrowed for them
      if (borrow(slot)) continue;   // a segment of the expert cache before anyone pauses
      if (pause(slot)) {   // the newest decoding request left the card - this one, or another for it
        if (job->slot < 0 || job->finished_) return false;
        continue;
      }
      uint32_t running = 0;
      for (const auto& j : impl_->slots) running += j != nullptr;
      std::print(stderr, "kv pool full: {:d} pages{}, {:d} requests running; --kv-cache int8 or a smaller "
                         "--max-num-seqs gives a request more\n", engine_.kv_pool_pages(),
                 engine_.pages_borrowed(impl_->slot_card[slot]) != 0 ? std::format(" ({} at its floor)", engine_.pool_lender()) : "",
                 running);
      finish(job, Finish::Length);
      return false;
    }
    evict(static_cast<uint32_t>(idle));
  }
  return true;
}

// The id sent before the step that would have consumed it: the request goes on after it, through the decode step. False:
// the request ended here (a stop rule).
bool Scheduler::consume_peeked(const std::shared_ptr<Job>& job) {
  if (!job->peeked) return true;
  ++job->steps;
  if (job->req.on_fed) job->req.on_fed(*job->peeked);
  if (!job->req.on_settled || job->req.on_settled()) return true;
  finish(job, Finish::Stop);
  return false;
}

// A granted request leaves its slot and waits again, in arrival order: its prompt is then its own and every id it kept,
// of which the prompt pass reads its own only (Job::pass_end).
void Scheduler::requeue(const std::shared_ptr<Job>& job) {
  const uint32_t s = static_cast<uint32_t>(job->slot);
  if (cache_) cache_->fail(s);
  engine_.reset(s);
  if (!job->req.keys.empty()) job->req.keys.insert(job->req.keys.end(), job->kept.begin(), job->kept.end());
  job->req.prompt.insert(job->req.prompt.end(), job->kept.begin(), job->kept.end());
  job->kept.clear();
  impl_->slots[s] = nullptr;
  impl_->ended[s] = ++impl_->ends;
  job->state = Job::State::Waiting;
  job->slot = -1;
  job->prefilled = 0;
  job->peeked.reset();
  job->peeked_ends.reset();
  job->resumed = true;
  job->policy.reset();
  job->step_k.reset();
  job->inside.reset();
  std::lock_guard<std::mutex> lock(impl_->mu);
  --impl_->active;
  auto& q = impl_->n_pairs > 1 ? impl_->pair_waiting[pair_of(s)] : impl_->waiting;
  q.insert(std::ranges::find_if(q, [&](const auto& w) { return w->order > job->order; }), job);
}

// An engine call failed for the request. Where the cards are well and only its state is gone (BatchEngineIface::
// state_lost: one card's part came too late), the request is computed again once: its prompt from the prefix cache or the
// prompt pass, the ids it has sent through the decode step, so its text goes on where it stood.
void Scheduler::call_failed(const std::shared_ptr<Job>& job, const std::string& error) {
  if (job->finished_) return;
  try {
    if (job->slot >= 0 && !common::card_faulted() && engine_.state_lost(static_cast<uint32_t>(job->slot))) {
      if (std::exchange(job->again, true)) return finish(job, Finish::Error, error + " - a second time; " +
                                                                                 common::late_advice(error));
      if (cache_) cache_->fail(static_cast<uint32_t>(job->slot));
      if (job->peeked_ends) return finish(job, *job->peeked_ends);   // its last id is out
      if (!consume_peeked(job)) return;
      const int slot = job->slot;
      requeue(job);
      std::print(stderr, "scheduler: slot {:d}'s request is computed again, its {:d} ids so far kept: {} - {}\n", slot,
                 job->req.prompt.size() - job->asked, error, common::late_advice(error));
      return;
    }
  } catch (const std::exception& e) {
    return finish(job, Finish::Error, error + " - and its slot did not start again: " + e.what());
  }
  finish(job, Finish::Error, error);
}

// A call failed as a whole: its requests without a valid state are computed again. One that kept its state was not run
// (the call named a request whose state was gone already) and goes on with the next call.
void Scheduler::calls_failed(const std::vector<std::shared_ptr<Job>>& jobs, const std::string& error) {
  std::vector<bool> lost;
  for (const auto& j : jobs)
    lost.push_back(!common::card_faulted() && j->slot >= 0 && !j->finished_ && engine_.state_lost(uint32_t(j->slot)));
  const bool any = std::ranges::contains(lost, true);
  for (size_t i = 0; i < jobs.size(); ++i) {
    const auto& j = jobs[i];
    if (any && !lost[i] && !j->finished_ && j->slot >= 0 &&
        (j->state == Job::State::Decoding || engine_.pos(uint32_t(j->slot)) == j->prefilled))
      continue;
    call_failed(j, error);
  }
}

bool Scheduler::pause(uint32_t slot) {
  if (!cache_) return false;
  std::shared_ptr<Job> newest;
  uint32_t decoding = 0;
  for (const auto& j : impl_->slots) {
    if (!j || j->state != Job::State::Decoding || !same_pool(static_cast<uint32_t>(j->slot), slot))
      continue;
    ++decoding;
    if (!newest || j->order > newest->order) newest = j;
  }
  if (decoding < 2) return false;   // alone on the card it would wait for its own pages
  // The id its next step takes, through the rules now where the round before left it for that step (peek_next): the
  // resume feeds it to the decode step, so nothing the prompt pass rounds its own way stands between the two.
  if (!newest->peeked) {
    try {
      if (newest->req.masked) engine_.redraw_banned(static_cast<uint32_t>(newest->slot), *newest->req.masked);
      peek(newest, newest->req.on_ahead ? newest->req.on_ahead : newest->req.on_token);
      ready_later(newest);
    } catch (const std::exception& e) {   // a throwing callback ends this request only
      finish(newest, Finish::Error, e.what());
      return true;
    }
  }
  if (newest->peeked_ends) {   // its last id is out: it ends here, without the step that would consume that id
    finish(newest, *newest->peeked_ends);
    return true;
  }
  const bool pending = newest->peeked.has_value();
  if (!consume_peeked(newest)) return true;
  const uint32_t s = static_cast<uint32_t>(newest->slot);
  const uint32_t pages = engine_.pages_held(s);
  try {
    if (pending) newest->parked = cache_->park(s);
  } catch (const std::exception& e) {
    std::print(stderr, "scheduler: a paused request's session on slot {:d} was not saved: {}\n", s, e.what());
  }
  requeue(newest);
  std::print(stderr, "scheduler: kv pool full with no idle session - slot {:d}'s request (the newest) paused: {:d} KV "
                     "pages back to the pool, its {:d} positions {}; it waits at the head of the queue\n",
             s, pages, newest->req.prompt.size(),
             newest->parked != 0 ? "in host memory until it resumes"
                                 : "computed again when it resumes, its answer a decode step an id (--prefix-cache-gb "
                                   "holds no room for them)");
  return true;
}

bool Scheduler::tick() {
  bool did = false;
  // B70_STEP_LOG: the decode round's parts; with per-card stepping each card's round is its own (spec_cards)
  const common::RoundTimed timed(impl_->per_card ? nullptr : impl_->round(0));
  if (common::round_parts) common::round_parts->begin(common::RoundPart::Grants);
  const double t_grants = now();   // B70_STEP_LOG: the cancellations' and grants' time (evictions, prefix plans, pages)
  if (cache_ && impl_->inflight == 0) cache_->ease();
  // 1. Cancellations: queued ones leave the queue, granted ones free their slot.
  std::vector<std::shared_ptr<Job>> dropped;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    if (std::exchange(impl_->cancel_all, false)) {
      impl_->each_queue([](auto& q) {
        for (const auto& j : q) j->cancelled_ = true;
      });
      for (const auto& j : impl_->slots)
        if (j) j->cancelled_ = true;
    }
    impl_->each_queue([&](auto& q) {
      for (auto it = q.begin(); it != q.end();) {
        if ((*it)->cancelled_) {
          dropped.push_back(*it);
          it = q.erase(it);
        } else {
          ++it;
        }
      }
    });
  }
  for (const auto& j : dropped) finish(j, Finish::Cancelled);
  did = !dropped.empty();
  for (uint32_t s = 0; s < impl_->n_slots; ++s) {
    const std::shared_ptr<Job> j = impl_->slots[s];
    if (!j || !j->cancelled_) continue;
    if (card_busy(impl_->slot_card[s])) continue;   // its card finishes the chunk first
    finish(j, Finish::Cancelled);
    did = true;
  }

  // 2. Grants, in arrival order; a request no free slot fits (per-slot lengths)
  // goes back to the head of the queue. Several pairs: each pair grants from its own queue, so a pair with no
  // room never holds back a request waiting for another.
  if (impl_->n_pairs > 1) place_waiting();
  for (uint32_t p = 0; p < impl_->n_pairs; ++p) {
    const bool pairs = impl_->n_pairs > 1;
    std::vector<std::shared_ptr<Job>> granted;
    size_t steal_n = 0;
    {
      std::lock_guard<std::mutex> lock(impl_->mu);
      auto& q = pairs ? impl_->pair_waiting[p] : impl_->waiting;
      size_t free = impl_->n_slots - impl_->active;
      if (pairs) {
        free = 0;
        for (uint32_t s = 0; s < impl_->n_slots; ++s) free += !impl_->slots[s] && pair_of(s) == p;
      }
      if (free != 0 && !q.empty()) {
        const bool go = !holds() || q.size() >= free || now() - q.front()->arrived >= hold_s();
        while (go && granted.size() < free && !q.empty()) {
          granted.push_back(q.front());
          q.pop_front();
        }
      }
      if (pairs && granted.size() < free && q.empty()) steal_n = free - granted.size();
    }
    if (steal_n != 0) steal(p, steal_n, granted);
    impl_->granting = granted;
    std::vector<std::shared_ptr<Job>> back;
    for (const auto& j : granted) {
      int slot = pick_slot(*j, -1, pairs ? static_cast<int>(p) : -1);
      // the pool must cover the reservation - idle sessions leave the card for it, else the request waits; a pool of
      // another pair of cards that has room takes it cold before it waits.
      const auto room = [&](int sl) {
        if (sl < 0) return false;
        const uint32_t s = static_cast<uint32_t>(sl);
        if (!pooled(s)) return true;
        // make_room counts the slot's pages as the request's. A session the grant gives up whole (a paused request
        // brings its own rows, the prefix plan keeps no page of a session the cache does not know, one without an id
        // in common is evicted) leaves the card here, so that only its pages that came back count: one shared with a
        // running request stays with that one. A request a grant put back gets a slot whose session it continues whole
        // or that holds nothing and, where the pool can hold it, the page a private copy takes: its grant then finds
        // what was counted.
        const bool again = j->returned;
        if (engine_.pages_held(s) != 0) {
          const uint32_t m = cache_ ? cache_->match(s, cache_ids(*j)) : 0, held = cache_held(s);
          if (j->parked != 0 || held == 0 || m == 0 || (again && m < held)) evict(s, m);
        }
        const uint32_t upto = reserve_upto(*j, s), blk = engine_.block();
        const bool more = again && (uint64_t(upto) + blk - 1) / blk < engine_.kv_pool_ceiling(impl_->slot_card[s]);
        return make_room(s, upto, more ? 1 : 0);
      };
      bool ok = room(slot);
      if (!ok && slot >= 0 && impl_->pool_group.size() > 1) {
        slot = pick_slot(*j, slot);
        ok = room(slot);
      }
      if (!ok) {
        back.push_back(j);
        continue;
      }
      grant(j, static_cast<uint32_t>(slot));
      did = true;
      if (j->slot < 0 && !j->finished_) back.push_back(j);   // the pool did not hold its start: it waits again
    }
    if (!back.empty()) {
      std::lock_guard<std::mutex> lock(impl_->mu);
      auto& q = pairs ? impl_->pair_waiting[p] : impl_->waiting;
      for (auto it = back.rbegin(); it != back.rend(); ++it) q.push_front(*it);
    }
    impl_->granting.clear();
  }

  const double grants_ms = (now() - t_grants) * 1e3;
  // 3. At most one prefill call; 4. one decode step. With overlaps_prefill() (one card
  // per slot) every prefilling slot has a chunk in flight on its card while the others step - the
  // step never waits for a prefill. Replica x slots: a card's rows skip the step while its chunk
  // runs, and a card with rows decoding starts its next chunk after the step.
  common::round_part(common::RoundPart::Prompt);
  uint32_t decoding = 0;
  bool stepped = false;
  if (impl_->overlap) {
    if (overlapped_prefills(false)) did = true;
    for (const auto& j : impl_->slots) decoding += j && j->state == Job::State::Decoding;
    const double t1 = now();
    stepped = decode_round();
    if (stepped) did = true;
    common::round_part(common::RoundPart::Rest);
    if (impl_->step_log && stepped && decoding != 0 && !impl_->per_card)   // the cards' prompt calls print their own
      std::print(stderr, "step log: {:.3f} decode {:.1f} ms {:d} requests\n", t1, (now() - t1) * 1e3, decoding);
    common::round_part(common::RoundPart::Prompt);
    if (overlapped_prefills(true)) did = true;
  } else {
    PrefillCall call;
    const bool prefill = prefill_plan(call);
    double pf_ms = 0;
    if (prefill) {
      ready_now();   // a prompt call is far longer than a step: the last step's ids go out before it, not at its first wait
      const auto can_yield_decode = [](const auto& j) {
        return j && j->state == Job::State::Decoding && !j->cancelled_ && !j->pending_force;
      };
      const bool has_decoding = std::any_of(impl_->slots.begin(), impl_->slots.end(), can_yield_decode);
      const bool sliced = has_decoding && engine_.layer_sliced();
      double yield_ms = 0;
      if (sliced) {
        engine_.set_prefill_yield([&]() -> bool {
          const double yt0 = now();
          impl_->in_prefill_yield = true;
          struct ClearFlag {
            bool& f;
            ~ClearFlag() { f = false; }
          } clr{impl_->in_prefill_yield};
          // A step can finish the last request or defer it until the pass releases the pool.
          bool more = true;
          for (uint32_t i = 0; i < impl_->decode_per_slice && more; ++i)
            more = decode_round() && std::any_of(impl_->slots.begin(), impl_->slots.end(), can_yield_decode);
          yield_ms += (now() - yt0) * 1e3;
          return more;
        });
      }
      struct ClearYield {
        BatchEngineIface& e;
        bool on;
        ~ClearYield() {
          if (on) e.set_prefill_yield({});
        }
      } clear_yield{engine_, sliced};
      std::exception_ptr error;
      const double t0 = now();
      try {
        engine_.set_pass_cap(0, call.pass_cap);
        ring_filled(call);
        engine_.prefill(call.chunks);
      } catch (...) {
        error = std::current_exception();
      }
      pf_ms = std::max(0.0, (now() - t0) * 1e3 - yield_ms);
      for (const auto& j : call.jobs) j->fin.prefill_ms += pf_ms;
      if (!error) {
        uint32_t rows = 0;
        for (const BatchEngineIface::Chunk& c : call.chunks) rows += c.replay ? 0 : c.n;
        // a call over snapshot points is no measure of what one beside running answers takes
        if (call.chunks[0].walk == nullptr) prefill_timed(0, rows, call.chunks.size(), pf_ms);
      }
      for (uint32_t card : std::exchange(impl_->deferred_returns, {})) give_back(card);
      prefill_done(call, error);
      for (std::shared_ptr<Job> j : impl_->slots)
        if (j && std::exchange(j->pending_force, false) && !j->cancelled_) force(j);
      did = true;
    }
    for (const auto& j : impl_->slots) decoding += j && j->state == Job::State::Decoding;
    const double t1 = now();
    stepped = decode_round();
    if (stepped) did = true;
    common::round_part(common::RoundPart::Rest);
    if (impl_->step_log && (prefill || decoding != 0)) {
      uint32_t rows = 0;
      for (const BatchEngineIface::Chunk& c : call.chunks) rows += c.replay ? 0 : c.n;
      std::print(stderr, "step log: {:.3f} prefill {:.1f} ms {:d} rows of {:d} requests (fit {:.1f} ms + {:.4f} a row) "
                         "| decode {:.1f} ms {:d} requests | grants {:.1f} ms\n", t1, pf_ms, rows, call.chunks.size(),
                 impl_->cost[0].fixed_ms(), impl_->cost[0].row_ms(), (now() - t1) * 1e3, decoding, grants_ms);
    }
  }
  common::round_part(common::RoundPart::Rest);   // after the prompt chunks started behind the step
  if (cache_ && !stepped) {   // copies run on beside the next prompt call or step, not beside an idle server's sleep
    if (did || impl_->steps_inflight != 0) cache_->settle_ended();
    else cache_->settle();
  }
  if (!stepped) ready_now();
  if (opts_.kv_usage) publish_kv_usage();
  if (opts_.pool_status && now() - impl_->pool_status_at >= 0.1) {
    publish_pool_status();
    impl_->pool_status_at = now();
  }
  if (common::round_parts) {
    if (stepped) std::print(stderr, "step log: {}\n", common::round_parts->end(decoding));
    else common::round_parts->stop();
  }
  return did;
}

// A tick threw outside every request's own calls: the requests it was about to start end with the error - or, with none,
// every running one whose card is idle (a busy card's at a later tick), or the first waiting one. False: none ended.
bool Scheduler::fail_held(const std::string& error) {
  std::vector<std::shared_ptr<Job>> held;
  for (const auto& j : std::exchange(impl_->granting, {}))
    if (!j->finished_) held.push_back(j);
  bool running = false;
  if (held.empty())
    for (uint32_t s = 0; s < impl_->n_slots; ++s) {
      if (!impl_->slots[s]) continue;
      running = true;
      if (!card_busy(impl_->slot_card[s])) held.push_back(impl_->slots[s]);
    }
  if (held.empty() && !running) {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->each_queue([&](auto& q) {
      if (!held.empty() || q.empty()) return;
      held.push_back(q.front());
      q.pop_front();
    });
  }
  for (const auto& j : held) finish(j, Finish::Error, error);
  return !held.empty();
}

void Scheduler::start() {
  if (impl_->thread.joinable()) return;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->stopping = false;
  }
  impl_->thread = std::thread([this] {
    for (;;) {
      uint64_t seen = 0;
      {
        std::lock_guard<std::mutex> lock(impl_->mu);
        if (impl_->stopping || common::card_faulted()) return;   // the server answers a fault's requests
        seen = impl_->wake;
      }
      bool did = false;
      try {
        did = tick();
      } catch (const std::exception& error) {
        std::print(stderr, "scheduler: tick failed: {}\n", error.what());
        if (common::card_faulted()) return;
        did = fail_held(error.what());
      }
      if (did) continue;
      const double hold = hold_remaining();
      std::unique_lock<std::mutex> lock(impl_->mu);
      const auto woken = [&] { return impl_->stopping || impl_->wake != seen; };
      if (impl_->inflight != 0 || impl_->steps_inflight != 0)   // a card's chunk or step runs - poll it
        impl_->cv.wait_for(lock, std::chrono::microseconds(200), woken);
      else if (hold >= 0) impl_->cv.wait_for(lock, std::chrono::duration<double>(hold), woken);
      else if (cache_) impl_->cv.wait_for(lock, std::chrono::seconds(1), woken);   // an idle server gives memory back too
      else impl_->cv.wait(lock, woken);
    }
  });
}

void Scheduler::stop() {
  if (!impl_ || !impl_->thread.joinable()) return;
  {
    std::lock_guard<std::mutex> lock(impl_->mu);
    impl_->stopping = true;
  }
  impl_->cv.notify_all();
  impl_->thread.join();
}

}  // namespace server
