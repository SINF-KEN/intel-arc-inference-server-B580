#pragma once
// b70-serve --parallel replica - two single-sequence engines, one
// per card, behind server::BatchEngineIface: a two-slot batched engine with no new kernels. Slot i IS card i's
// engine (a server::EngineIface: EngineAdapter over a runtime::Engine on the GPU machine, a mock in the host test).
//
// Threads: every call on a card's engine runs on that card's own worker thread, so the engines
// never share a thread and each sees exactly the call sequence a server over it alone would make. A call over several
// slots (step_batch, step_spec) is posted to every card's worker and joined; a call that failed on some cards throws
// server::SlotsFailed naming those rows only, with the others' results. A prefill (overlaps_prefill() is true) is
// started per card by prefill_begin and joined per card by prefill_end(slot) once prefill_ready(slot): the scheduler
// keeps stepping the other card meanwhile, and both cards may prefill at once.
//
// Bitwise per card (R1): the engines are independent - nothing is shared but the host prefix store (the scheduler's
// PrefixSlots: a snapshot saved on card 0 restores on card 1, the host layout being the same - checked at
// construction). The prompt is cut where one Engine::prefill call for the whole of it cuts it (prefill_cut,
// runtime::prefill_chunk_rows with the card's chunk cap, at the snapshot points when the prefix
// cache is on). The request's noise key is the card adapter's own, taken from the request's seed at its first sampled
// id (EngineAdapter::seed_key); the scheduler's per-row generator (Row::rng) is not used.
//
// Replica x slots: a card whose --max-len leaves spare memory serves several requests - its
// Card is then a server::BatchEngineIface (cli::SlotsEngine over the card's runtime::Engine with slots, a
// mock in the host test) instead of one EngineIface. The scheduler's slots are the cards' slots in card order (card
// 0's first; card_of says which card): a call over rows of one card is ONE call of that card's batched engine on that
// card's thread (its own rows, its own slot numbers, in the scheduler's order), so each card sees exactly the calls
// the one-card server makes for the same slot schedule (R1 per card), and a card that throws fails its rows only
// (its own SlotsFailed is mapped to those rows). The scheduler keeps one chunk in flight per card and leaves a busy
// card alone (BatchEngineIface::card_of); each card's step has its own row budget (card_row_budget). A card with one
// slot runs the EngineIface path, call for call.
//
// Host only: this header includes no device code (tests/cli/replica_engine_test.cc runs it).
#include <algorithm>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <exception>
#include <functional>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <ranges>
#include <stdexcept>
#include <string>
#include <thread>
#include <type_traits>
#include <utility>
#include <vector>

#include "common/round_parts.h"
#include "runtime/prefill_chunks.h"
#include "server/batch_engine.h"
#include "server/deps.h"

namespace cli {

// One thread that runs the tasks posted to it, in order.
class CardWorker {
 public:
  CardWorker() : thread_([this] { loop(); }) {}
  ~CardWorker() {
    {
      std::lock_guard<std::mutex> lock(mu_);
      stopping_ = true;
    }
    cv_.notify_all();
    thread_.join();
  }
  CardWorker(const CardWorker&) = delete("runs its own threads; pass it by reference");
  CardWorker& operator=(const CardWorker&) = delete("runs its own threads; pass it by reference");

  std::future<void> post(std::function<void()> fn) {
    std::packaged_task<void()> task(std::move(fn));
    std::future<void> done = task.get_future();
    {
      std::lock_guard<std::mutex> lock(mu_);
      tasks_.push_back(std::move(task));
    }
    cv_.notify_all();
    return done;
  }
  std::thread::id id() const { return thread_.get_id(); }

 private:
  void loop() {
    for (;;) {
      std::packaged_task<void()> task;
      {
        std::unique_lock<std::mutex> lock(mu_);
        cv_.wait(lock, [this] { return stopping_ || !tasks_.empty(); });
        if (tasks_.empty()) return;   // stopping, nothing left
        task = std::move(tasks_.front());
        tasks_.pop_front();
      }
      task();   // an exception is stored in the task's future
    }
  }
  std::mutex mu_;
  std::condition_variable cv_;
  std::deque<std::packaged_task<void()>> tasks_;
  bool stopping_ = false;
  std::thread thread_;   // last: started once the queue exists
};

class ReplicaEngine : public server::BatchEngineIface {
 public:
  // Exactly one of `engine` (one slot: the single-sequence engine) and `slots` (several: the card's batched
  // engine, cli::SlotsEngine) is set.
  struct Card {
    server::EngineIface* engine = nullptr;
    uint32_t chunk_cap = 2048;   // the card's runtime::Engine::prefill_chunk_cap()
    server::BatchEngineIface* slots = nullptr;
    uint32_t tail = 0;           // the card's prefill tail (runtime::prefill_chunk_rows' `tail`)
    // run once on the card's thread before any other call (Qwen3.8-Flash-Next's requests: a "card" is one request of
    // one engine, Qwen4ExpEngine::bind ties the thread to it)
    std::function<void()> on_thread = {};
    uint32_t pool = 0;   // with shared pools: the one its request's pages come from (its engine's)
  };
  // Cards that are requests of ONE engine on one KV page pool (Qwen3.8-Flash-Next's --max-num-seqs): the scheduler sees
  // the pool once - every card's free pages are the pool's, and an idle session on any card gives pages back. `pages`,
  // `free` and `held` (a card's request) are read from any thread; `take` (the card's request's pages up to a position,
  // false - nothing taken - when the free pages do not cover them) runs on the card's own thread. Several pools (one
  // engine a physical card under --parallel replica): each card names its own (Card::pool), the scheduler sees each
  // pool as one group of cards (pool_group). A pool that grows into the expert cache (BatchEngineIface::borrow_pages)
  // has the rest: `borrow` and `give_back` run on the asking card's thread, `borrowed`, `ceiling` and `in_last` (a
  // card's request's pages in the last segment borrowed) from any, `lender` names what lends; empty: the pool never
  // grows.
  struct SharedPool {
    std::function<uint32_t()> pages, free;
    std::function<uint32_t(uint32_t card)> held;
    std::function<bool(uint32_t upto)> take;
    std::function<bool()> borrow = {}, give_back = {};
    std::function<uint32_t()> borrowed = {}, ceiling = {};
    std::function<uint32_t(uint32_t card)> in_last = {};
    const char* lender = nullptr;
    std::function<void(uint32_t upto)> keep = {};   // keep_pages, on the request's thread
  };
  // `hooked`: the prefix cache is on (every chunk is then cut at a stride end);
  // `wide_stride`: the model's prefill passes it to runtime::prefill_chunk_rows (Qwen3.8: yes).
  // `pairs`: the cards are that many pairs of cards (four cards: 2), each pair's cards one pool group, numbered from 0.
  ReplicaEngine(std::vector<Card> cards, bool hooked, bool wide_stride, std::optional<SharedPool> shared = std::nullopt,
                uint32_t pairs = 1)
      : ReplicaEngine(std::move(cards), hooked, wide_stride,
                      shared ? std::vector<SharedPool>{std::move(*shared)} : std::vector<SharedPool>{}, pairs) {}
  ReplicaEngine(std::vector<Card> cards, bool hooked, bool wide_stride, std::vector<SharedPool> pools,
                uint32_t pairs = 1)
      : cards_(std::move(cards)), hooked_(hooked), wide_(wide_stride), pools_(std::move(pools)), pairs_(pairs) {
    pass_cap_.assign(cards_.size(), 0);
    if (cards_.empty()) throw std::invalid_argument("ReplicaEngine: at least one card");
    for (const Card& c : cards_)
      if ((c.engine == nullptr) == (c.slots == nullptr))
        throw std::invalid_argument("ReplicaEngine: a card needs one engine (single-sequence or slots)");
    for (const Card& c : cards_)
      if (!pools_.empty() && (c.slots != nullptr || c.pool >= pools_.size()))
        throw std::invalid_argument("ReplicaEngine: a shared pool's cards are single-sequence, each naming its pool");
    for (const SharedPool& p : pools_)
      if (p.borrow && p.lender == nullptr) throw std::invalid_argument("ReplicaEngine: a pool that grows names its lender");
    for (size_t i = 0; i < cards_.size(); ++i) {
      workers_.push_back(std::make_unique<CardWorker>());
      if (cards_[i].on_thread) workers_.back()->post(cards_[i].on_thread).get();
    }
    // The slots, card by card; what the scheduler and the shared host store read once, from each card on its own
    // thread.
    for (uint32_t c = 0; c < cards_.size(); ++c) {
      uint32_t n = 1;
      if (cards_[c].slots != nullptr) on_card(c, [&] { n = cards_[c].slots->slots(); });
      if (n == 0) throw std::invalid_argument("ReplicaEngine: card " + std::to_string(c) + " has no slot");
      for (uint32_t l = 0; l < n; ++l) {
        Facts f;
        on_card(c, [&] { f = facts_of(c, l); });
        facts_.push_back(f);
        slot_card_.push_back(c);
        slot_local_.push_back(l);
      }
    }
    inflight_.resize(facts_.size());
    saving_ = std::vector<std::atomic<bool>>(cards_.size());
    for (uint32_t c = 0; c < cards_.size(); ++c)
      on_card(c, [&] {
        besides_ = (cards_[c].engine ? cards_[c].engine->snap_beside(false) : cards_[c].slots->snap_beside(false)) && besides_;
      });
    pass_ = true;
    for (uint32_t c = 0; c < cards_.size(); ++c) {
      if (cards_[c].slots == nullptr) {
        pass_ = false;
        continue;
      }
      on_card(c, [&] {
        pass_rows_ = cards_[c].slots->pass_rows();
        passes_ = cards_[c].slots->passes();
        min_pass_rows_ = cards_[c].slots->min_pass_rows();
      });
      pass_ = pass_ && pass_rows_ != 0;
    }
    for (uint32_t i = 1; i < slots(); ++i) {
      const Facts &a = facts_[0], &b = facts_[i];
      if (a.mtp_k != b.mtp_k || a.verify_k != b.verify_k || a.block != b.block || a.grid != b.grid ||
          a.kv_form != b.kv_form || a.drafter_key != b.drafter_key || a.head_bytes != b.head_bytes)
        throw std::invalid_argument("ReplicaEngine: card " + std::to_string(slot_card_[i]) +
                                    "'s engine differs from card 0's (proposer, block, KV form, drafter or head image)");
    }
  }
  ~ReplicaEngine() override {
    for (auto& f : inflight_)
      if (f.valid()) f.wait();   // a prefill still on a card finishes before the threads go
    for (auto& f : steps_)
      if (f.valid()) f.wait();   // and a step
    workers_.clear();   // joins every card's thread
  }

  // Every card back to the state its load left, on its own thread, and the facts read again: a reconfigure may have
  // switched the cards' proposers (no request runs: nothing is in flight).
  void reset_to_load() override {
    for (uint32_t c = 0; c < cards_.size(); ++c)
      on_card(c, [&] {
        if (server::EngineIface* e = cards_[c].engine) e->reset_to_load();
        else cards_[c].slots->reset_to_load();
      });
    for (uint32_t s = 0; s < slots(); ++s) on(s, [&] { facts_[s] = facts_of(slot_card_[s], slot_local_[s]); });
  }
  void set_hooked(bool on) override {
    hooked_ = on;
    for (uint32_t c = 0; c < cards_.size(); ++c)
      if (cards_[c].slots != nullptr) on_card(c, [&] { cards_[c].slots->set_hooked(on); });
  }

  // The worker thread of card `i` (tests).
  std::thread::id thread_of(uint32_t i) const { return workers_.at(i)->id(); }

  uint32_t slots() override { return static_cast<uint32_t>(facts_.size()); }
  uint32_t card_of(uint32_t slot) override { return slot_card_.at(slot); }
  uint32_t max_len() override {
    uint32_t m = 0;
    for (const Facts& f : facts_) m = std::max(m, f.max_len);
    return m;
  }
  uint32_t slot_max_len(uint32_t slot) override { return facts_.at(slot).max_len; }
  uint32_t pos(uint32_t slot) override {
    uint32_t p = 0;
    on(slot, [&] { p = single(slot) ? card(slot).pos() : batch(slot).pos(local(slot)); });
    return p;
  }
  bool state_lost(uint32_t slot) override {
    bool lost = false;
    on(slot, [&] { lost = single(slot) ? card(slot).state_lost() : batch(slot).state_lost(local(slot)); });
    return lost;
  }
  void reset(uint32_t slot) override {
    on(slot, [&] {
      if (single(slot)) saved(slot).reset();
      else batch(slot).reset(local(slot));
    });
  }
  void set_media(uint32_t slot, std::shared_ptr<const runtime::PromptMedia> m) override {
    on(slot, [&] {
      if (single(slot)) card(slot).set_media(m);
      else batch(slot).set_media(local(slot), m);
    });
  }

  // A card with slots cuts as cli::SlotsEngine::prefill_cut does (the same rule over its Card::chunk_cap - the card
  // engine's prefill_chunk_cap() - and runtime::Engine::kBlock), without a call on the card.
  // The scheduler passes the prompt's whole rest, so the card's tail applies; the cards' loops below
  // re-cut one such chunk, whose cut is made (tail 0 leaves it whole).
  uint32_t prefill_cut(uint32_t slot, uint32_t pos, uint32_t remaining) override {
    return cut(slot, pos, remaining, cards_.at(slot_card_.at(slot)).tail);
  }
  bool overlaps_prefill() override { return true; }
  // Cards with prompt passes (every card's batched engine has them): the scheduler packs one pass a card, which
  // prefill_begin starts as ONE call of that card's engine.
  uint32_t pass_rows() override { return pass_ ? pass_rows_ : 0; }
  uint32_t passes() override { return pass_ ? passes_ : 1; }
  bool one_pass(uint32_t rows) override { return pass_ && cards_[0].slots->one_pass(rows); }
  uint32_t min_pass_rows() override { return pass_ ? min_pass_rows_ : 0; }
  uint32_t cut_rows() override { return pass_ ? cards_[0].slots->cut_rows() : 0; }
  // A chunk's snapshot point reaches its card with the chunk (prefill_begin), which copies the state there in the pass.
  bool pass_snaps() override {
    return pass_ && std::ranges::all_of(cards_, [](const Card& c) { return c.slots->pass_snaps(); });
  }
  void snap_view(uint32_t slot, bool v) override {
    if (!single(slot)) on(slot, [&] { batch(slot).snap_view(local(slot), v); });
  }
  bool equal_calls() override { return pass_ && cards_[0].slots->equal_calls(); }
  double stall_factor() override { return pass_ ? cards_[0].slots->stall_factor() : server::kStallFixedFactor; }
  // the scheduler's card is a card here (overlaps_prefill): each card's next pass call gets its own
  void set_pass_cap(uint32_t card, uint32_t rows) override {
    if (card < pass_cap_.size()) pass_cap_[card] = rows;
  }
  // Synchronous: every chunk's card started, then each joined (a failure names its chunk only).
  void prefill(const std::vector<Chunk>& chunks) override {
    prefill_begin(chunks);
    std::vector<std::string> errors(chunks.size());
    bool failed = false;
    for (auto&& [chunk, error] : std::views::zip(chunks, errors)) {
      try {
        prefill_end(chunk.slot);
      } catch (const std::exception& e) {
        error = e.what()[0] != '\0' ? e.what() : "a card failed";
        failed = true;
      }
    }
    if (failed) throw server::SlotsFailed(std::move(errors), {});
  }
  // Starts each chunk on its card's thread and returns. Checked before anything is posted: one chunk per slot, and
  // no slot with a prefill still in flight - so a throw here started nothing. Two chunks on one card run one after
  // the other on its thread (the scheduler starts one per card).
  void prefill_begin(const std::vector<Chunk>& chunks) override {
    std::vector<bool> seen(facts_.size(), false);
    for (const Chunk& c : chunks) {
      if (c.slot >= facts_.size()) throw std::out_of_range("ReplicaEngine: no slot " + std::to_string(c.slot));
      if (seen[c.slot]) throw std::logic_error("ReplicaEngine: two chunks of slot " + std::to_string(c.slot));
      if (inflight_[c.slot].valid())
        throw std::logic_error("ReplicaEngine: slot " + std::to_string(c.slot) + " has a prefill in flight");
      seen[c.slot] = true;
    }
    if (pass_) {   // one call a card: the card's chunks, in the scheduler's order, as one pass of its engine
      std::vector<std::vector<Chunk>> per(cards_.size());
      std::vector<std::vector<std::vector<uint32_t>>> keep(cards_.size());
      for (const Chunk& c : chunks) {
        const uint32_t k = slot_card_.at(c.slot);
        keep[k].emplace_back(c.ids, c.ids + c.n + c.ahead);   // the ids it reads ahead for too
      }
      for (const Chunk& c : chunks) {
        Chunk l = c;
        l.slot = local(c.slot);
        per[slot_card_.at(c.slot)].push_back(l);
      }
      for (uint32_t k = 0; k < cards_.size(); ++k) {
        if (per[k].empty()) continue;
        const uint32_t cap = std::exchange(pass_cap_[k], 0u);
        std::shared_future<void> done =
            workers_[k]->post([this, k, cap, call = std::move(per[k]), ids = std::move(keep[k])]() mutable {
              for (size_t i = 0; i < call.size(); ++i) call[i].ids = ids[i].data();   // the lambda's own copies
              cards_[k].slots->set_pass_cap(0, cap);
              cards_[k].slots->prefill(call);
            }).share();
        for (const Chunk& c : chunks)
          if (slot_card_.at(c.slot) == k) inflight_[c.slot] = done;
      }
      return;
    }
    for (const Chunk& c : chunks) {
      const uint32_t slot = c.slot;
      std::vector<uint32_t> ids(c.ids, c.ids + c.n);
      const bool replay = c.replay, last = c.last;
      const server::Sampling* sampling = c.sampling;
      const server::Sampling* masked = c.masked;
      void* const head = c.head;
      if (!single(slot)) {   // the card's batched engine, its own slot number, cut as the card's one call cuts it
        inflight_[slot] = worker(slot).post([this, slot, ids = std::move(ids), replay, last, sampling, masked, head] {
          server::BatchEngineIface& b = batch(slot);
          const uint32_t l = local(slot);
          if (replay) {
            b.prefill({{l, ids.data(), static_cast<uint32_t>(ids.size()), last, true, sampling, 0, masked}});
            return;
          }
          size_t at = 0;
          while (at < ids.size()) {
            const uint32_t n = cut(slot, b.pos(l), static_cast<uint32_t>(ids.size() - at), 0, /*grid=*/false);
            b.prefill({{l, ids.data() + at, n, last && at + n == ids.size(), false, sampling, 0, masked, 0, head}});
            at += n;
          }
        });
        continue;
      }
      inflight_[slot] = worker(slot).post([this, slot, ids = std::move(ids), replay, last, head] {
        server::EngineIface& e = saved(slot);
        if (replay) {   // --prefix-split-last: the ingest of the last id
          e.ingest(ids);
          return;
        }
        // One Engine::prefill call per card chunk: the cut one call for the whole prompt makes (bitwise).
        size_t at = 0;
        while (at < ids.size()) {
          const uint32_t n = cut(slot, e.pos(), static_cast<uint32_t>(ids.size() - at), 0, /*grid=*/false);
          e.prefill(std::vector<uint32_t>(ids.begin() + long(at), ids.begin() + long(at + n)));
          at += n;
        }
        if (last && head) e.save_head(head);
      });
    }
  }
  bool prefill_ready(uint32_t slot) override {
    const std::shared_future<void>& f = inflight_.at(slot);
    return !f.valid() || f.wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }
  // Joins the slot's prefill (waiting if it still runs) and throws what it threw; nothing in flight: nothing.
  void prefill_end(uint32_t slot) override {
    std::shared_future<void>& f = inflight_.at(slot);
    if (!f.valid()) return;
    std::shared_future<void> done = std::move(f);   // the slot is free again whatever get() throws
    done.get();
  }

  // the slot's card peeks on its thread (a single-sequence card draws a sampled first id there;
  // a card with slots drew it in its prefill).
  std::optional<uint32_t> pending_id(uint32_t slot, const server::Sampling& sampling) override {
    std::optional<uint32_t> id;
    on(slot, [&] { id = single(slot) ? card(slot).pending_id(sampling) : batch(slot).pending_id(local(slot), sampling); });
    return id;
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    std::vector<std::vector<uint32_t>> runs(rows.size());
    std::vector<std::string> errors(rows.size());
    const std::vector<std::vector<size_t>> groups = batched_rows(rows);   // every slot checked before any post
    common::RoundParts* const round = round_of(rows, groups);
    std::vector<Post> done;
    for (size_t r = 0; r < rows.size(); ++r) {
      const Row row = rows[r];
      if (!single(row.slot)) continue;
      done.push_back({worker(row.slot).post([this, row, &runs, r, round] {
                        const common::RoundTimed timed(round);
                        runs[r] = {saved(row.slot).step(*row.sampling)};
                      }),
                      {r}});
    }
    for (const std::vector<size_t>& mine : groups)   // one call per card with slots
      done.push_back(post_card(rows, mine, runs, errors, round,
                               [](server::BatchEngineIface& b, const std::vector<Row>& own) {
                                 std::vector<std::vector<uint32_t>> got;
                                 for (uint32_t id : b.step_batch(own)) got.push_back({id});
                                 return got;
                               }));
    if (round == nullptr) common::round_part(common::RoundPart::VerifyWait);
    join(done, errors, &runs);
    std::vector<uint32_t> ids;
    for (const auto& run : runs) ids.push_back(run.at(0));
    return ids;
  }

  // MTP (the head on each card), DFlash (each card's drafter), prompt lookup (a row with a proposer) or lookup inside
  // MTP (a row with mtp_lookup, the card's step_drafts_or_confirmed).
  uint32_t spec_k() override { return facts_[0].mtp_k; }
  bool drafts_deepest() override { return facts_[0].deepest; }
  uint32_t verify_k() override { return facts_[0].verify_k; }
  // lookup inside MTP on every card (a card with slots too), each
  // card's own wide verify depth, the per-step draft choice on every card.
  bool mtp_lookup() override {
    for (const Facts& f : facts_)
      if (!f.mtp_lookup) return false;
    return true;
  }
  uint32_t lookup_wide_k(uint32_t slot) override { return facts_.at(slot).wide_k; }
  uint32_t lookup_deep_k(uint32_t slot) override { return facts_.at(slot).deep_k; }
  void lookup_policy(uint32_t slot, server::LookupInDFlashOptions& o) override {
    on(slot, [&] {
      if (single(slot)) card(slot).lookup_policy(o);
      else batch(slot).lookup_policy(local(slot), o);
    });
  }
  // asked for inside the slot's step: on the card's thread already
  double round_cost(uint32_t slot, uint32_t pos, uint32_t k) override {
    return single(slot) ? card(slot).round_cost(pos, k) : batch(slot).round_cost(local(slot), pos, k);
  }
  double verify_cost(uint32_t slot, uint32_t pos, uint32_t rows) override {
    return single(slot) ? card(slot).verify_cost(pos, rows) : batch(slot).verify_cost(local(slot), pos, rows);
  }
  // lookup inside every card's drafter needs it on all of them, at one window.
  uint32_t dflash_window() override {
    for (const Facts& f : facts_)
      if (f.dflash_window == 0 || f.dflash_window != facts_[0].dflash_window) return 0;
    return facts_[0].dflash_window;
  }
  uint32_t drafter_ring() override { return facts_[0].drafter_ring; }
  bool chooses_drafts() override {
    for (const Facts& f : facts_)
      if (!f.chooses) return false;
    return true;
  }
  // Replica x slots: each card's own budget for its rows (a single-sequence card: none).
  uint32_t card_row_budget(uint32_t c, uint32_t active) override {
    return cards_.at(c).slots != nullptr ? cards_[c].slots->row_budget(active) : 0;
  }
  // One card's step by that card's own table (rows of several cards are several steps). Read on the caller's thread, as
  // the budget above: the scheduler deals to a card, and places a request on one, only while nothing runs there.
  double row_cost(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks) override {
    std::vector<uint32_t> own;
    for (uint32_t s : slots) {
      if (slot_card_.at(s) != slot_card_.at(slots[0])) throw std::logic_error("ReplicaEngine::row_cost: rows of two cards");
      own.push_back(local(s));
    }
    return own.empty() || single(slots[0]) ? 0 : batch(slots[0]).row_cost(own, ks);
  }
  bool prices_alone(uint32_t slot, uint32_t requests) override {
    return !single(slot) && batch(slot).prices_alone(local(slot), requests);
  }
  bool drafts_in_full(uint32_t slot, uint32_t requests) override {
    return !single(slot) && batch(slot).drafts_in_full(local(slot), requests);
  }
  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    std::vector<std::vector<uint32_t>> runs(rows.size());
    std::vector<std::string> errors(rows.size());
    const std::vector<std::vector<size_t>> groups = batched_rows(rows);   // every slot checked before any post
    common::RoundParts* const round = round_of(rows, groups);
    std::vector<Post> done;
    for (size_t r = 0; r < rows.size(); ++r) {
      const SpecRow row = rows[r];
      if (!single(row.slot)) continue;
      done.push_back({worker(row.slot).post([this, row, &runs, r, round] {
                        const common::RoundTimed timed(round);
                        runs[r] = step_single(row);
                      }),
                      {r}});
    }
    for (const std::vector<size_t>& mine : groups)   // one call per card with slots
      done.push_back(post_card(rows, mine, runs, errors, round,
                               [](server::BatchEngineIface& b, const std::vector<SpecRow>& own) {
                                 return b.step_spec(own);
                               }));
    if (round == nullptr) common::round_part(common::RoundPart::VerifyWait);
    join(done, errors, &runs);
    return runs;
  }
  // per-card stepping - a card's step_spec on its own (a helper thread posts it to the card's worker and
  // joins it there), so the scheduler starts each card's next step when that card is free.
  bool steps_per_card() override { return true; }
  void step_spec_begin(const std::vector<SpecRow>& rows) override {
    if (rows.empty()) throw std::logic_error("ReplicaEngine::step_spec_begin: no rows");
    const uint32_t c = slot_card_.at(rows[0].slot);
    for (const SpecRow& r : rows)
      if (slot_card_.at(r.slot) != c) throw std::logic_error("ReplicaEngine::step_spec_begin: rows of two cards");
    if (steps_.size() < cards_.size()) steps_.resize(cards_.size());
    if (steps_[c].valid()) throw std::logic_error("ReplicaEngine: card " + std::to_string(c) + " has a step in flight");
    if (rows.size() == 1 && single(rows[0].slot)) {   // straight onto the card's thread: no helper thread, no hop
      auto out = std::make_shared<std::promise<std::vector<std::vector<uint32_t>>>>();
      steps_[c] = out->get_future();
      worker(rows[0].slot).post([this, row = rows[0], out, round = common::round_parts] {
        const common::RoundTimed timed(round);
        try {
          std::vector<uint32_t> run = step_single(row);
          common::round_part(common::RoundPart::Rest);   // until the scheduler joins the step
          out->set_value({std::move(run)});
        } catch (const std::exception& e) {   // step_spec's form: the row named
          out->set_exception(std::make_exception_ptr(
              server::SlotsFailed({*e.what() ? std::string(e.what()) : std::string("a card failed")}, {{}})));
        }
        step_done();
      });
      return;
    }
    steps_[c] = std::async(std::launch::async, [this, rows, round = common::round_parts] {
      const common::RoundTimed timed(round);
      struct Done {
        ReplicaEngine* e;
        ~Done() { e->step_done(); }
      } done{this};
      std::vector<std::vector<uint32_t>> runs = step_spec(rows);
      common::round_part(common::RoundPart::Rest);   // until the scheduler joins the step
      return runs;
    });
  }
  void set_step_done(std::function<void()> fn) override {
    const std::lock_guard<std::mutex> lock(step_done_mu_);
    step_done_ = std::move(fn);
  }
  bool step_ready(uint32_t c) override {
    return c >= steps_.size() || !steps_[c].valid() || steps_[c].wait_for(std::chrono::seconds(0)) == std::future_status::ready;
  }
  std::vector<std::vector<uint32_t>> step_spec_end(uint32_t c) override {
    std::future<std::vector<std::vector<uint32_t>>> done = std::move(steps_.at(c));   // the card is free whatever get() throws
    return done.get();
  }
  void truncate_to(uint32_t slot, uint32_t p) override {
    on(slot, [&] {
      if (single(slot)) card(slot).truncate_to(p);
      else batch(slot).truncate_to(local(slot), p);
    });
  }
  // the slot's card redraws its banned pending id (every card's engine redraws, or none here)
  bool redraws_banned() override {
    for (const Facts& f : facts_)
      if (!f.redraws) return false;
    return true;
  }
  void redraw_banned(uint32_t slot, const server::Sampling& masked) override {
    on(slot, [&] {
      if (single(slot)) card(slot).redraw_banned(masked);
      else batch(slot).redraw_banned(local(slot), masked);
    });
  }

  // per card; the host layouts are the cards' own (equal: checked above, state_bytes / kv_bytes below).
  uint32_t block() override { return facts_[0].block; }
  uint32_t restore_grid() override { return facts_[0].grid; }
  size_t state_bytes() override {
    size_t b0 = 0;
    for (uint32_t c = 0; c < cards_.size(); ++c) {
      size_t b = 0;
      on_card(c, [&] { b = cards_[c].engine ? cards_[c].engine->state_bytes() : cards_[c].slots->state_bytes(); });
      if (c == 0) b0 = b;
      else if (b != b0) throw std::invalid_argument("ReplicaEngine: the cards' state snapshots differ in size");
    }
    return b0;
  }
  size_t kv_bytes(uint32_t n) override {
    size_t b = 0;
    on_card(0, [&] { b = cards_[0].engine ? cards_[0].engine->kv_bytes(n) : cards_[0].slots->kv_bytes(n); });
    return b;
  }
  uint64_t kv_form() override { return facts_[0].kv_form; }
  uint64_t drafter_key() override { return facts_[0].drafter_key; }
  size_t head_bytes() override { return facts_[0].head_bytes; }
  void load_head(uint32_t slot, const void* host, const server::Sampling& sampling, const server::Sampling* masked) override {
    on(slot, [&] {
      if (!single(slot)) return batch(slot).load_head(local(slot), host, sampling, masked);
      card(slot).load_head(host);
      if (masked == nullptr) return;
      (void)card(slot).pending_id(sampling);
      card(slot).redraw_banned(*masked);
    });
  }

  // a KV page pool per card with slots (cli::SlotsEngine over a pool engine); the scheduler sees their
  // sum and each card's own, and a slot's pages are its card's. Pages never cross cards: share_page within one.
  uint32_t kv_pool_pages() override {
    if (!pools_.empty()) {
      uint32_t n = 0;
      for (SharedPool& p : pools_) n += p.pages();
      return n;
    }
    uint32_t n = 0;
    for (uint32_t c = 0; c < cards_.size(); ++c)
      if (cards_[c].slots != nullptr) on_card(c, [&] { n += cards_[c].slots->kv_pool_pages(); });
    return n;
  }
  uint32_t pages_free() override {
    if (!pools_.empty()) {
      uint32_t n = 0;
      for (SharedPool& p : pools_) n += p.free();
      return n;
    }
    uint32_t n = 0;
    for (uint32_t c = 0; c < cards_.size(); ++c) n += card_pages_free(c);
    return n;
  }
  uint32_t card_pool_pages(uint32_t c) override {
    if (!pools_.empty()) return pools_[cards_.at(c).pool].pages();
    uint32_t n = 0;
    if (cards_.at(c).slots != nullptr) on_card(c, [&] { n = cards_[c].slots->kv_pool_pages(); });
    return n;
  }
  uint32_t card_pages_free(uint32_t c) override {
    if (!pools_.empty()) return pools_[cards_.at(c).pool].free();
    uint32_t n = 0;
    if (cards_.at(c).slots != nullptr) on_card(c, [&] { n = cards_[c].slots->pages_free(); });
    return n;
  }
  bool pool_shared() override { return pools_.size() == 1; }
  uint32_t pool_group(uint32_t card) override { return pools_.empty() ? card : cards_.at(card).pool; }
  uint32_t pairs() override { return pairs_; }
  uint32_t pages_held(uint32_t slot) override {
    if (!pools_.empty()) return pools_[cards_.at(slot_card_.at(slot)).pool].held(slot_card_.at(slot));
    uint32_t n = 0;
    if (!single(slot)) on(slot, [&] { n = batch(slot).pages_held(local(slot)); });
    return n;
  }
  bool take_pages(uint32_t slot, uint32_t upto) override {
    bool ok = true;
    if (!pools_.empty()) {
      on(slot, [&] { ok = pools_[cards_.at(slot_card_.at(slot)).pool].take(upto); });
      return ok;
    }
    if (!single(slot)) on(slot, [&] { ok = batch(slot).take_pages(local(slot), upto); });
    return ok;
  }
  bool keep_pages(uint32_t slot, uint32_t upto) override {
    bool ok = false;
    if (!pools_.empty()) {
      const SharedPool& p = pools_[cards_.at(slot_card_.at(slot)).pool];
      if (ok = bool(p.keep); ok)
        on(slot, [&] {
          (void)saved(slot);
          p.keep(upto);
        });
      return ok;
    }
    if (!single(slot)) on(slot, [&] { ok = batch(slot).keep_pages(local(slot), upto); });
    return ok;
  }
  bool borrow_pages(uint32_t c) override {
    bool ok = false;
    if (!pools_.empty()) {
      SharedPool& p = pools_[cards_.at(c).pool];
      if (p.borrow) on_card(c, [&] { ok = p.borrow(); });
    } else if (cards_.at(c).slots != nullptr) {
      on_card(c, [&] { ok = cards_[c].slots->borrow_pages(0); });
    }
    return ok;
  }
  bool give_back_pages(uint32_t c) override {
    bool ok = false;
    if (!pools_.empty()) {
      SharedPool& p = pools_[cards_.at(c).pool];
      if (p.give_back) on_card(c, [&] { ok = p.give_back(); });
    } else if (cards_.at(c).slots != nullptr) {
      on_card(c, [&] { ok = cards_[c].slots->give_back_pages(0); });
    }
    return ok;
  }
  uint32_t pages_borrowed(uint32_t c) override {
    if (!pools_.empty()) {
      const SharedPool& p = pools_[cards_.at(c).pool];
      return p.borrowed ? p.borrowed() : 0;
    }
    uint32_t n = 0;
    if (cards_.at(c).slots != nullptr) on_card(c, [&] { n = cards_[c].slots->pages_borrowed(0); });
    return n;
  }
  uint32_t kv_pool_ceiling(uint32_t c) override {
    if (!pools_.empty()) {
      const SharedPool& p = pools_[cards_.at(c).pool];
      return p.ceiling ? p.ceiling() : p.pages();
    }
    uint32_t n = 0;
    if (cards_.at(c).slots != nullptr) on_card(c, [&] { n = cards_[c].slots->kv_pool_ceiling(0); });
    return n;
  }
  // the cards run one model: what lends to one card's pool lends to every card's
  const char* pool_lender() override {
    if (!pools_.empty()) return pools_[0].lender ? pools_[0].lender : BatchEngineIface::pool_lender();
    return cards_[0].slots != nullptr ? cards_[0].slots->pool_lender() : BatchEngineIface::pool_lender();
  }
  uint32_t pages_in_last(uint32_t slot) override {
    if (!pools_.empty()) {
      const SharedPool& p = pools_[cards_.at(slot_card_.at(slot)).pool];
      return p.in_last ? p.in_last(slot_card_.at(slot)) : 0;
    }
    uint32_t n = 0;
    if (!single(slot)) on(slot, [&] { n = batch(slot).pages_in_last(local(slot)); });
    return n;
  }
  bool share_page(uint32_t slot, uint32_t index, uint32_t from) override {
    if (single(slot) || slot_card_.at(from) != slot_card_.at(slot)) return false;
    bool ok = false;
    on(slot, [&] { ok = batch(slot).share_page(local(slot), index, local(from)); });
    return ok;
  }
  void save_state(uint32_t slot, void* host) override {
    save(slot, [&](auto& e, auto... s) { e.save_state(s..., host); });
  }
  void load_state(uint32_t slot, const void* host, uint32_t p) override {
    on(slot, [&] {
      if (single(slot)) saved(slot).load_state(host, p);
      else batch(slot).load_state(local(slot), host, p);
    });
  }
  void save_kv(uint32_t slot, uint32_t b, uint32_t e, void* host) override {
    save(slot, [&](auto& engine, auto... s) { engine.save_kv(s..., b, e, host); });
  }
  void load_kv(uint32_t slot, uint32_t b, uint32_t e, const void* host) override {
    on(slot, [&] {
      if (single(slot)) saved(slot).load_kv(b, e, host);
      else batch(slot).load_kv(local(slot), b, e, host);
    });
  }
  // Each save tells its own card (save()), so a card in a step is not asked. The wait is the calling thread's: on a
  // card's thread it would wait for that card's step or prompt chunk first, and every other card's next step with it.
  bool snap_beside(bool v) override {
    beside_ = v && besides_;
    return besides_;
  }
  void snap_beside_wait() override {
    for (uint32_t c = 0; c < cards_.size(); ++c) {
      if (!saving_[c]) continue;
      if (cards_[c].engine != nullptr) cards_[c].engine->snap_beside_wait();
      else cards_[c].slots->snap_beside_wait();
      saving_[c] = false;
    }
  }
  bool snap_beside_done() override {   // of every card, asked as snap_beside_wait waits
    for (uint32_t c = 0; c < cards_.size(); ++c)
      if (saving_[c] && !(cards_[c].engine ? cards_[c].engine->snap_beside_done() : cards_[c].slots->snap_beside_done()))
        return false;
    return true;
  }

 private:
  struct Facts {
    uint32_t max_len = 0, mtp_k = 0, verify_k = 0, block = 0, grid = 1;
    uint64_t kv_form = 0, drafter_key = 0;
    size_t head_bytes = 0;
    bool mtp_lookup = false, chooses = false;   // single-sequence cards only
    bool deepest = false;                       // drafts_deepest
    uint32_t wide_k = 0;
    uint32_t dflash_window = 0;                 // the card's tap drafter's window (single-sequence cards)
    uint32_t drafter_ring = 0;                  // the positions its ring holds
    uint32_t deep_k = 0;                        // its deepest lookup verify
    bool redraws = false;                       // redraws_banned
  };
  // A posted call and the rows (of the multi-slot call) it serves.
  struct Post {
    std::future<void> done;
    std::vector<size_t> rows;
  };
  // One single-sequence card's step for `row` (on the card's thread): the call a server over that card
  // alone makes for it.
  std::vector<uint32_t> step_single(const SpecRow& row) {
    using E = server::EngineIface;
    E& e = saved(row.slot);
    std::vector<uint32_t> run;
    if (row.lookup_cap != nullptr) *row.lookup_cap = e.lookup_cap(*row.sampling);
    if (row.dflash_lookup) run = e.step_drafts_or_many(*row.sampling, row.k, *row.propose);
    else if (row.mtp_lookup)
      run = e.step_drafts_or_confirmed(*row.sampling, row.k, *row.propose, row.choose ? *row.choose : E::DraftChoice{},
                                       row.confirm ? *row.confirm : E::LookupConfirm{});
    else if (row.propose != nullptr) run = e.step_drafts(*row.sampling, *row.propose);
    else if (row.choose != nullptr) run = e.step_chosen(*row.sampling, row.k, *row.choose);
    else if (facts_[row.slot].mtp_k > 0) run = e.step_many(*row.sampling, row.k);
    else run = {e.step(*row.sampling)};
    if (row.drafted != nullptr) *row.drafted = e.drafted(row.k);
    return run;
  }
  void step_done() {
    const std::lock_guard<std::mutex> lock(step_done_mu_);
    if (step_done_) step_done_();
  }
  // What the scheduler and the shared host store read of card `c`'s slot `l` (on the card's thread).
  Facts facts_of(uint32_t c, uint32_t l) {
    Facts f;
    if (server::EngineIface* e = cards_[c].engine) {
      f.max_len = e->max_len();
      f.mtp_k = e->mtp_k();
      f.deepest = e->drafts_deepest();
      f.verify_k = e->verify_k();
      f.block = e->block();
      f.grid = e->restore_grid();
      f.kv_form = e->kv_form();
      f.drafter_key = e->drafter_key();
      f.head_bytes = e->head_bytes();
      f.mtp_lookup = e->mtp_lookup();
      f.wide_k = e->lookup_wide_k();
      f.chooses = e->chooses_drafts();
      f.dflash_window = e->dflash_window();
      f.drafter_ring = e->drafter_ring();
      f.deep_k = e->lookup_deep_k();
      f.redraws = e->redraws_banned();
    } else {
      server::BatchEngineIface& b = *cards_[c].slots;
      f.max_len = b.slot_max_len(l);
      f.mtp_k = b.spec_k();
      f.deepest = b.drafts_deepest();
      f.verify_k = b.verify_k();
      f.block = b.block();
      f.grid = b.restore_grid();
      f.kv_form = b.kv_form();
      f.drafter_key = b.drafter_key();
      f.head_bytes = b.head_bytes();
      f.mtp_lookup = b.mtp_lookup();   // a card's slots run lookup inside MTP too
      f.wide_k = b.lookup_wide_k(l);
      f.chooses = b.chooses_drafts();
      f.dflash_window = b.dflash_window();   // and inside the drafter (Inkling's)
      f.drafter_ring = b.drafter_ring();
      f.deep_k = b.lookup_deep_k(l);
      f.redraws = b.redraws_banned();
    }
    return f;
  }
  bool single(uint32_t slot) const { return cards_.at(slot_card_.at(slot)).engine != nullptr; }
  uint32_t local(uint32_t slot) const { return slot_local_.at(slot); }
  server::EngineIface& card(uint32_t slot) { return *cards_.at(slot_card_.at(slot)).engine; }
  server::BatchEngineIface& batch(uint32_t slot) { return *cards_.at(slot_card_.at(slot)).slots; }
  // A single-sequence card before a call that changes its session: the snapshot's copies have read it (a card with slots
  // sees to its own).
  server::EngineIface& saved(uint32_t slot) {
    if (saving_[slot_card_.at(slot)]) card(slot).snap_beside_wait();
    return card(slot);
  }
  // snap_beside on a card's engine for the life of one save
  template <class E>
  struct Beside {
    explicit Beside(E& on) : engine(on) { engine.snap_beside(true); }
    ~Beside() { engine.snap_beside(false); }
    Beside(const Beside&) = delete("one save's");
    Beside& operator=(const Beside&) = delete("one save's");
    E& engine;
  };
  // One save on the slot's card, `call(engine, its slot number if it has slots)`; between snap_beside(true) and
  // snap_beside(false) its copies run on when it returns.
  template <class Call>
  void save(uint32_t slot, Call call) {
    const bool beside = beside_;
    if (beside) saving_[slot_card_.at(slot)] = true;
    const auto run = [&](auto& engine, auto... s) {
      std::optional<Beside<std::remove_reference_t<decltype(engine)>>> during;
      if (beside) during.emplace(engine);
      call(engine, s...);
    };
    on(slot, [&] {
      if (single(slot)) run(card(slot));
      else run(batch(slot), local(slot));
    });
  }
  CardWorker& worker(uint32_t slot) { return *workers_.at(slot_card_.at(slot)); }
  // `grid`: whether pos + remaining is the prompt's end, whose grid point ends a chunk too. A card's own loop over one
  // chunk of the scheduler's passes false: that chunk's end is not the prompt's, or its grid point was cut already.
  uint32_t cut(uint32_t slot, uint32_t pos, uint32_t remaining, uint32_t tail, bool grid = true) const {
    return runtime::prefill_chunk_rows(pos, remaining, cards_.at(slot_card_.at(slot)).chunk_cap, hooked_,
                                       facts_.at(slot).block, wide_, tail, grid && facts_.at(slot).grid > 1);
  }
  // Runs fn on slot `slot`'s card's thread (card `c`'s) and waits; rethrows what it threw.
  void on(uint32_t slot, std::function<void()> fn) { worker(slot).post(std::move(fn)).get(); }
  void on_card(uint32_t c, std::function<void()> fn) { workers_.at(c)->post(std::move(fn)).get(); }
  // The rows on cards with slots, grouped per card in the call's order.
  template <class R>
  std::vector<std::vector<size_t>> batched_rows(const std::vector<R>& rows) const {
    std::vector<std::vector<size_t>> per(cards_.size());
    for (size_t r = 0; r < rows.size(); ++r) {
      if (rows[r].slot >= facts_.size())
        throw std::out_of_range("ReplicaEngine: no slot " + std::to_string(rows[r].slot));
      if (!single(rows[r].slot)) per[slot_card_[rows[r].slot]].push_back(r);
    }
    std::vector<std::vector<size_t>> out;
    for (auto& p : per)
      if (!p.empty()) out.push_back(std::move(p));
    return out;
  }
  // The calling thread's round (common::round_parts), handed to the card that runs all of the call's rows; null when
  // several cards run at once: their parts overlap, and the caller's wait for them is the one part.
  template <class R>
  common::RoundParts* round_of(const std::vector<R>& rows, const std::vector<std::vector<size_t>>& groups) const {
    const bool one = groups.empty() ? rows.size() == 1 : groups[0].size() == rows.size();
    return one ? common::round_parts : nullptr;
  }
  // One call of a card's batched engine over the call's rows `mine` (all on that card, in the call's order), posted
  // to its thread: the rows with the card's own slot numbers; its runs, or a SlotsFailed of its, onto those rows.
  template <class R, class Call>
  Post post_card(const std::vector<R>& rows, const std::vector<size_t>& mine, std::vector<std::vector<uint32_t>>& runs,
                 std::vector<std::string>& errors, common::RoundParts* round, Call call) {
    const uint32_t c = slot_card_[rows[mine[0]].slot];
    std::vector<R> own;
    for (size_t r : mine) {
      own.push_back(rows[r]);
      own.back().slot = local(rows[r].slot);
    }
    std::future<void> done = workers_[c]->post([this, c, own = std::move(own), mine, &runs, &errors, round, call] {
      const common::RoundTimed timed(round);
      try {
        std::vector<std::vector<uint32_t>> got = call(*cards_[c].slots, own);
        if (got.size() != mine.size())
          throw std::logic_error("ReplicaEngine: card " + std::to_string(c) + " returned " +
                                 std::to_string(got.size()) + " results for " + std::to_string(mine.size()) + " rows");
        for (auto&& [row, run] : std::views::zip(mine, got)) runs[row] = std::move(run);
      } catch (const server::SlotsFailed& f) {
        scatter(f, mine, &runs, &errors);
      }
    });
    return {std::move(done), mine};
  }
  // A card's SlotsFailed onto the call's rows `mine` (its rows in order): its failed rows' errors, the others' runs.
  static void scatter(const server::SlotsFailed& f, const std::vector<size_t>& mine,
                      std::vector<std::vector<uint32_t>>* runs, std::vector<std::string>* errors) {
    for (size_t i = 0; i < mine.size(); ++i) {
      std::string e = i < f.errors.size() ? f.errors[i] : std::string(f.what());
      if (e.empty() && (i >= f.runs.size() || f.runs[i].empty())) e = f.what();
      if (!e.empty()) (*errors)[mine[i]] = e;
      else (*runs)[mine[i]] = f.runs[i];
    }
  }
  // Waits for every posted call; a call that threw fails its rows, and with the rows a card's SlotsFailed named
  // (`errors`, per row) they become one SlotsFailed (per row, in order) with the completed rows' results - nothing
  // returns before every card is done (no task outlives the call's locals).
  // `errors` is read only after every call is done (the cards' tasks write into it).
  static void join(std::vector<Post>& done, std::vector<std::string>& errors,
                   std::vector<std::vector<uint32_t>>* runs) {
    for (Post& p : done) p.done.wait();
    bool failed = false;
    for (const std::string& e : errors)
      if (!e.empty()) failed = true;
    for (Post& p : done) {
      std::string error;
      try {
        p.done.get();
      } catch (const std::exception& e) {
        error = e.what();
        if (error.empty()) error = "a card failed";
      } catch (...) {
        error = "a card failed";
      }
      if (error.empty()) continue;
      for (size_t r : p.rows) errors[r] = error;
      failed = true;
    }
    if (!failed) return;
    std::vector<std::vector<uint32_t>> kept;
    if (runs != nullptr) {
      kept = *runs;
      for (size_t i = 0; i < kept.size(); ++i)
        if (!errors[i].empty()) kept[i].clear();
    }
    throw server::SlotsFailed(std::move(errors), std::move(kept));
  }

  std::vector<Card> cards_;
  bool hooked_, wide_;
  std::vector<SharedPool> pools_;   // empty: each card its own pool (or none)
  uint32_t pairs_ = 1;
  std::mutex step_done_mu_;
  std::function<void()> step_done_;   // set_step_done
  std::vector<Facts> facts_;
  std::vector<uint32_t> slot_card_, slot_local_;      // per slot: its card, its number on the card
  std::vector<std::shared_future<void>> inflight_;   // a card's pass is one future for its slots
  bool pass_ = false;   // every card's batched engine runs a call's chunks as one pass
  uint32_t pass_rows_ = 0, passes_ = 1, min_pass_rows_ = 0;
  std::vector<uint32_t> pass_cap_;   // set_pass_cap, a card each
  bool besides_ = true, beside_ = false;     // every card has snap_beside; it is on
  std::vector<std::atomic<bool>> saving_;    // per card: a snapshot's copies may still run
  std::vector<std::future<std::vector<std::vector<uint32_t>>>> steps_;   // each card's step in flight          // per slot: the prefill started, not yet joined
  std::vector<std::unique_ptr<CardWorker>> workers_;   // one thread per card
};

}  // namespace cli
