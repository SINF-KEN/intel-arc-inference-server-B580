#pragma once
// what the batching scheduler (server/scheduler.h) needs from a
// batched engine. runtime::Engine implements it (per-slot state, KV base and
// Control; one captured decode list per batch size); tests/server/mock.h has a host mock
// (MockBatchEngine) the scheduler is written and tested against.
//
// Every slot follows runtime::Engine's single-sequence protocol:
//   - a prefill chunk appends ids to the slot's session at pos(slot); the chunk that ends
//     the prompt (`last`) leaves the slot's first generated id pending;
//   - a decode step returns the slot's pending id and consumes it (its KV is written,
//     pos advances by one) and leaves the next id pending.
// Calls come from one thread (the scheduler's tick loop); nothing here is thread-safe.
//
// the two-engine mode: an engine whose slots are separate devices
// (cli::ReplicaEngine: one runtime::Engine per card) also says how a prompt is cut between
// ticks (prefill_cut), runs a prefill call beside a step (overlaps_prefill), fails one slot
// without the others (SlotsFailed), verifies drafts proposed outside it per row
// (SpecRow::propose, prompt lookup; lookup inside MTP, SpecRow::mtp_lookup) and
// feeds --prefix-split-last's last prompt id through the decode replay (Chunk::replay).
#include <cstddef>
#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "runtime/prompt_walk.h"
#include "server/deps.h"
#include "server/stall_budget.h"

namespace server {

// some rows (or chunks) of one call failed and the others completed - an engine
// whose slots are independent devices throws this, so that a failure on one card ends that
// slot's request only. `errors` is per row / chunk in call order (empty: it
// completed); `runs` per row the result it would have returned (step_batch: one id; step_spec:
// the run; prefill: nothing), empty for a failed row.
struct SlotsFailed : std::runtime_error {
  SlotsFailed(std::vector<std::string> e, std::vector<std::vector<uint32_t>> r)
      : std::runtime_error(first(e)), errors(std::move(e)), runs(std::move(r)) {}
  std::vector<std::string> errors;
  std::vector<std::vector<uint32_t>> runs;

 private:
  static std::string first(const std::vector<std::string>& e) {
    for (const std::string& s : e)
      if (!s.empty()) return s;
    return "a slot failed";
  }
};

struct BatchEngineIface {
  virtual ~BatchEngineIface() = default;

  virtual uint32_t slots() = 0;              // B: sequences one decode step can carry
  virtual uint32_t max_len() = 0;            // positions per slot (the largest slot's)
  // the positions slot `slot` holds (a replica engine's cards may differ).
  virtual uint32_t slot_max_len(uint32_t /*slot*/) { return max_len(); }
  virtual uint32_t pos(uint32_t slot) = 0;   // ids the slot's session holds
  virtual void reset(uint32_t slot) = 0;     // empty the slot (pos 0, nothing pending)
  // the slot's request's images: EngineIface::set_media per slot (reset(slot) keeps them)
  virtual void set_media(uint32_t /*slot*/, std::shared_ptr<const runtime::PromptMedia>) {
    throw std::logic_error("BatchEngineIface: this engine takes no images");
  }
  // POST /v1/control/reset and /v1/control/reconfigure, with no request running and the scheduler stopped: every slot
  // back to the state the load left (the default: each slot emptied, EngineIface::reset_to_load's twin). An engine
  // that reads its cards' settings once (cli::ReplicaEngine) reads them again: a reconfigure may have switched their
  // proposer.
  virtual void reset_to_load() {
    for (uint32_t s = 0; s < slots(); ++s) reset(s);
  }
  // Whether the server has a prefix cache, before its scheduler starts and after a switch in place: a prompt is then cut
  // at its snapshot points (prefill_cut) or not. The default: a cut that does not depend on it.
  virtual void set_hooked(bool /*on*/) {}

  // One prefill call over one or more slots: chunk interleaving passes one chunk of one
  // slot; batched admission passes every admitted prompt in one call.
  struct Chunk {
    uint32_t slot;
    const uint32_t* ids;
    uint32_t n;      // > 0
    bool last;       // the prompt ends here: the first generated id is then pending
    // --prefix-split-last, a paused request's answer: the ids go through the decode replay one each
    // (EngineIface::ingest), not the prefill - the last prompt id, after the prefill to
    // len - 1 whose end the prompt-end snapshot holds.
    bool replay = false;
    // The request's sampling: a chunk that ends the prompt draws the first generated id from the prompt's last
    // logits row with it (EngineAdapter::sample_first). Null: the argmax.
    const Sampling* sampling = nullptr;
    // A snapshot point inside the chunk (0: none; only where pass_snaps()): the prompt's grid point, its state copied
    // during the call (the tail after it needs no call of its own); save_state reads it between snap_view(slot, true)
    // and snap_view(slot, false).
    uint32_t snap = 0;
    // The request's mask (SchedRequest::masked) where the engine redraws banned ids: the first generated id is redrawn
    // with it right after the prompt's last chunk (redraw_banned). Null: none.
    const Sampling* masked = nullptr;
    // Where a drafter goes on from next (0: the chunk's end): the chunk's own end or snapshot point where that is the end
    // of the system prompt and tools, the prompt's grid point or later; else the next of them. A drafter's ring is
    // filled for that point alone: the snapshots at the block ends before hold a ring without the rows left out.
    uint32_t reach = 0;
    // A chunk that ends the prompt (null: not asked): head_bytes() of host memory for its head image (save_head's),
    // taken before the first generated id is drawn.
    void* head = nullptr;
    // The prompt's ids after the chunk's n that its next call reads (0: none, or not known), for an engine that reads
    // ahead for them (Qwen4's n-gram rows from the drive): ids[n .. n + ahead).
    uint32_t ahead = 0;
    // Where the cut this chunk is a part of ends (0: the chunk's end).
    uint32_t cut_end = 0;
    // The chunk is a prompt's rest or a long part of it, read on over its snapshot points (null: a cut as prefill_cut
    // gives; only where walks_on(), and only a call's one chunk). It may end early: pos(slot) then says where, and the
    // prompt goes on there in a later call.
    const runtime::PromptWalk* walk = nullptr;
    // The request's generator (Job::rng): shared across prefill, replay and decode so seeded sampling advances
    // one stream instead of repeating the first draw.
    std::mt19937_64* rng = nullptr;
    // Ordered mid-chunk snapshot positions inside one pass (e.g. sub-block tail checkpoints + restore grid point).
    static constexpr uint32_t kMaxSnaps = 4;
    std::array<uint32_t, kMaxSnaps> snaps{};
    uint32_t n_snaps = 0;
  };
  virtual void prefill(const std::vector<Chunk>& chunks) = 0;
  // Whether prefill() of one chunk may read on over its snapshot points (Chunk::walk): the engine's chunks run into each
  // other, so a call's end costs it the time both cards run empty.
  virtual bool walks_on() { return false; }
  virtual bool pass_snaps() { return false; }
  // A single shadow can only hold the last snapshot taken during a call.
  virtual uint32_t snap_limit() { return pass_snaps() ? 1u : 0u; }
  virtual void snap_view(uint32_t /*slot*/, bool /*on*/) {}
  virtual bool layer_sliced() { return false; }
  virtual void set_prefill_yield(std::function<bool()> /*fn*/) {}
  virtual void snap_view_at(uint32_t slot, uint32_t at) { snap_view(slot, at != 0); }
  // Max tapped rows the drafter staging buffer holds in one prefill call (0: no drafter / unbounded).
  virtual uint32_t df_staging_cap() { return 0; }
  // Drafter context window rows tapped per run end/snapshot (0: charge full run rows when df_staging_cap() > 0).
  virtual uint32_t df_window() { return 0; }
  // An engine that runs one call's chunks as ONE prompt pass (runtime::Engine::prefill_runs: the linears once over
  // every chunk's rows): the rows a pass carries, and the passes one call runs. 0 (the default): no pass - the
  // scheduler's Interleave, one chunk of the oldest prefilling request a call. With a pass the scheduler shares a
  // call's rows among every prefilling request (Scheduler's pack_pass); each chunk is still cut by prefill_cut.
  virtual uint32_t pass_rows() { return 0; }
  // The rows of a prompt call while other requests decode, where the engine names them itself: the width that keeps a
  // call near the stall budget and most of the prompt's speed. A call may end at any multiple of 64 positions with at
  // least min_pass_rows() rows on both sides (a row's bits there do not depend on the chunk it is read in); with
  // pass_rows() its requests share the width, a request min_pass_rows() rows at least or its whole cut. 0 (the
  // default): every call takes prefill_cut's whole cut, or with pass_rows() what the stall budget allows.
  virtual uint32_t cut_rows() { return 0; }
  virtual uint32_t passes() { return 1; }
  // passes() > 1: whether a call of `rows` rows the stall budget cut runs faster in one pass than halved over two in
  // flight (set_pass_cap): every pass reads the experts' weights once whatever its rows.
  virtual bool one_pass(uint32_t /*rows*/) { return false; }
  // The fewest rows the stall budget may cut a call to (0: kMinPassRun's floor only; on passes in flight, every
  // pass's together): a pass engine whose linears change form at some pass width keeps every cut above it, so the cuts
  // add no pass of the other form.
  virtual uint32_t min_pass_rows() { return 0; }
  // What the stall budget is at least, in fixed costs of a call (server/stall_budget.h): lower gives shorter pauses and,
  // where the fixed cost is a large part of a call, a slower prompt.
  virtual double stall_factor() { return kStallFixedFactor; }
  // Whether the calls the stall budget cuts share what the prompts ask for evenly: 4,096 rows at a budget of 2,432 as
  // two calls of 2,048, not 2,432 and 1,664. Calls of one width keep the fitted fixed cost where it is, so an engine
  // whose fit then stays low keeps the uneven ones.
  virtual bool equal_calls() { return false; }
  // A call the stall budget cut on an engine with passes in flight (passes() > 1): every pass of the next prompt call
  // on scheduler card `card` holds at most `rows` rows (half the call's, on the grid), so a short call keeps two passes
  // in flight; 0: as pass_rows() fills them. Set before each prefill() / prefill_begin().
  virtual void set_pass_cap(uint32_t /*card*/, uint32_t /*rows*/) {}
  // Per slot: EngineIface::state_lost - asked after a call that threw, or that failed the slot's row.
  virtual bool state_lost(uint32_t /*slot*/) { return false; }
  // Per slot: EngineIface::pending_id's twin - the slot's pending id read without a decode step, which the
  // scheduler then sends before that step runs. std::nullopt (the default): the scheduler learns it from the step.
  virtual std::optional<uint32_t> pending_id(uint32_t /*slot*/, const Sampling& /*sampling*/) { return std::nullopt; }
  // how many of `remaining` prompt ids the slot's next prefill call takes at `pos`;
  // 0 = the scheduler's own rule (SchedulerOptions::chunk). A replica engine returns its
  // card's own cut (runtime::prefill_chunk_rows, the cut one runtime::Engine::prefill call
  // makes): the chunk boundaries are part of what a prefill computes, so a prompt cut between
  // ticks must be cut where one call for the whole of it cuts it (bitwise per card).
  virtual uint32_t prefill_cut(uint32_t /*slot*/, uint32_t /*pos*/, uint32_t /*remaining*/) { return 0; }
  // A tighter limit while another row decodes, for engines without fixed chunk boundaries.
  virtual uint32_t interleave_rows(uint32_t limit) { return limit; }
  // true when each slot is its own device (one card per slot), so a slot's prefill
  // runs while the scheduler keeps stepping the others. The scheduler then starts one chunk per
  // prefilling slot with prefill_begin (which returns at once - every prefilling slot at the
  // same time), polls prefill_ready(slot) each tick, and joins a finished one with
  // prefill_end(slot), which throws what that slot's prefill threw. No other call touches a slot
  // between its prefill_begin and its prefill_end, so a card's prefill never delays the other
  // card's steps. The defaults (one device) run the prefill inside prefill_begin.
  virtual bool overlaps_prefill() { return false; }
  virtual void prefill_begin(const std::vector<Chunk>& chunks) { prefill(chunks); }
  virtual bool prefill_ready(uint32_t /*slot*/) { return true; }
  virtual void prefill_end(uint32_t /*slot*/) {}
  // Replica x slots (several slots per card, cli::ReplicaEngine over cli::SlotsEngine): the card slot `slot` runs on.
  // With overlaps_prefill() a card runs one call at a time, so the scheduler keeps at most one chunk in flight per
  // card and touches none of a card's slots while its chunk runs (the card is busy: the call would wait behind it).
  // The default - each slot its own card - is replica; an engine without overlaps_prefill() is one device
  // whatever this says.
  virtual uint32_t card_of(uint32_t slot) { return slot; }

  // One decode step over the active rows (distinct slots, each with an id pending). Returns,
  // per row in order, the slot's pending id (consumed). The next pending id is the argmax,
  // or with !sampling->greedy a draw from the filtered row (server::filter_probs) with
  // *rng - the request's own generator, so a seeded request draws the same ids whatever
  // else shares the step.
  struct Row {
    uint32_t slot;
    const Sampling* sampling;
    std::mt19937_64* rng;
  };
  virtual std::vector<uint32_t> step_batch(const std::vector<Row>& rows) = 0;

  // one drafter ring per slot, the draft list batching slots as the verify does:
  // speculative decoding under the scheduler. spec_k() == 0 (the default) means the scheduler calls step_batch()
  // only. Otherwise step_spec(rows) runs ONE draft / verify / accept iteration over every row
  // (distinct slots, each with an id pending): row r drafts up to rows[r].k ids (<= spec_k(); 0 = a plain step; the
  // engine may draft fewer near max_len) from ITS SLOT'S proposer state alone - a DFlash drafter's ring per slot,
  // which no other slot's row reads or writes - verifies them, and keeps the longest acceptable prefix (greedy: the
  // target's argmax; sampled: the target's own draws keyed by the request at the rows' positions (server::Noise), so
  // a seeded request draws the same ids whatever shares the step and whatever was drafted). It returns per row the pending id then the kept drafts (1 .. k + 1 ids); pos(slot)
  // counts them all and the next id is pending. truncate_to(slot, pos) keeps fewer of the slot's last run (an EOS,
  // a stop or max_tokens inside it): the slot is then exactly what that many plain steps leave - EngineIface's
  // truncate_to, per slot. The slot's snapshots (save_state) carry its ring, keyed by drafter_key().
  //
  // prompt lookup per request: a row with `propose` set verifies
  // drafts proposed OUTSIDE the engine, as EngineIface::step_drafts does: the engine calls
  // propose(x) exactly once with the slot's pending id x, verifies what it answers (at most
  // verify_k() ids; the proposer has already cut them to the row's k) and returns x and the
  // kept drafts. verify_k() == 0 (the default): no row ever carries a proposer.
  //
  // under replica (one request a card): a row with `mtp_lookup` set is a lookup inside
  // MTP iteration on its card - EngineIface::step_drafts_or_confirmed(*sampling, k, *propose, choose, confirm), with
  // `choose` / `confirm` the request's own (unset: none). mtp_lookup() == false (the default): no row ever sets it.
  using Proposer = std::function<std::vector<uint32_t>(uint32_t pending)>;
  struct SpecRow {
    uint32_t slot;
    const Sampling* sampling;
    std::mt19937_64* rng;
    uint32_t k;      // drafts asked for this iteration (the request's own policy, server::AdaptiveK)
    const Proposer* propose = nullptr;   // the request's own drafts (prompt lookup)
    bool mtp_lookup = false;                                // lookup inside MTP (propose set)
    const EngineIface::DraftChoice* choose = nullptr;       // ... the request's per-step choice (server::StepK)
    const EngineIface::LookupConfirm* confirm = nullptr;    // ... confirmed entry
    // lookup inside the tap drafter (propose set): a row alone in its step is EngineIface::step_drafts_or_many(
    // *sampling, k, *propose); in a step of several rows the row
    // verifies the proposed drafts and the drafter's pass leaves it out.
    bool dflash_lookup = false;
    // with a lookup inside the proposer, where the card writes EngineIface::lookup_cap before it proposes
    // (the scheduler cuts the proposal to it).
    uint32_t* lookup_cap = nullptr;
    // Where the card writes EngineIface::drafted(k) after the row's iteration (the drafts it verified; more than k where
    // the engine plans its rounds - drafts_deepest - and took the pages for them).
    uint32_t* drafted = nullptr;
    // with dflash_lookup: the odds this request's lookup drafts are kept, each (LookupInDFlash::alpha), and where the
    // engine writes the proposed drafts it verified when it verifies fewer (a step's drafts dealt by their odds).
    double lookup_alpha = 1.0;
    uint32_t* proposed = nullptr;
    // of the k drafts verified however unlikely the draft pass finds them (server::DraftRetry's)
    uint32_t least = 0;
    bool last = false;   // the request ends with its pending id: no draft is made for it behind this step
  };
  virtual uint32_t spec_k() { return 0; }
  virtual uint32_t verify_k() { return 0; }
  // every row drafts its deepest block and verifies its own count up to spec_k() (EngineIface::drafts_deepest)
  virtual bool drafts_deepest() { return false; }
  // Under replica: every slot's engine runs lookup inside MTP, slot `slot`'s deepest lookup
  // verify (EngineIface::lookup_wide_k), and every slot's engine chooses its drafts (EngineIface::chooses_drafts).
  virtual bool mtp_lookup() { return false; }
  // every card's tap drafter's window (EngineIface::dflash_window), 0 when a card has none.
  virtual uint32_t dflash_window() { return 0; }
  virtual uint32_t drafter_ring() { return 0; }   // EngineIface::drafter_ring's twin
  virtual uint32_t lookup_wide_k(uint32_t /*slot*/) { return 0; }
  // slot `slot`'s deepest lookup verify beside it (EngineIface::lookup_deep_k, 32- / 64-row lists).
  virtual uint32_t lookup_deep_k(uint32_t /*slot*/) { return 0; }
  // EngineIface::lookup_policy, round_cost and verify_cost of slot `slot`'s engine: the bars of its wide verify, and
  // what the head's round and a lookup verify cost there (0: no table, lookup runs unpriced). The costs are asked for
  // inside a step, by the row's proposer, on the thread that runs it.
  virtual void lookup_policy(uint32_t /*slot*/, LookupInDFlashOptions&) {}
  virtual double round_cost(uint32_t /*slot*/, uint32_t /*pos*/, uint32_t /*k*/) { return 0; }
  virtual double verify_cost(uint32_t /*slot*/, uint32_t /*pos*/, uint32_t /*rows*/) { return 0; }
  virtual bool chooses_drafts() { return false; }
  // the 8-row budget: the most rows one step_spec may carry when `active` rows decode (each
  // row's pending id counts one, each draft one more); 0 = no limit (the default). The scheduler clips the
  // rows' K to it - every row keeps its pending id, the drafts go to the longest-running requests first - and feeds
  // each request's policy the K it was given.
  virtual uint32_t row_budget(uint32_t /*active*/) { return 0; }
  // a step's cost when its rows, of the requests in `slots`, draft `ks` (one entry a row each, the same order; plain
  // steps in server::RowCost, the measured ms of the lists that run beside Qwen4's drafter, where a request's slot
  // picks its row group) - the scheduler then deals the drafts for the most expected ids per cost within the budget;
  // 0: no table (the deal above).
  virtual double row_cost(const std::vector<uint32_t>& /*slots*/, const std::vector<uint32_t>& /*ks*/) { return 0; }
  // Whether row_cost alone bounds the drafts of `slot`'s request in a step of `requests`: the lists' own measured prices,
  // with a cut after the draft pass. False: the K its acceptance gives on one request's lists bounds them too.
  virtual bool prices_alone(uint32_t /*slot*/, uint32_t /*requests*/) { return false; }
  // Whether that step drafts in full: the cut knows each draft's own odds, so the scheduler deals each request its K as
  // far as the step's lists and rows go, whatever row_cost says of them.
  virtual bool drafts_in_full(uint32_t /*slot*/, uint32_t /*requests*/) { return false; }
  // Replica x slots: the budget of one card's step when `active` of its rows decode - with overlaps_prefill() the
  // scheduler deals each card's rows their drafts against that card's own budget (each card runs its own step).
  virtual uint32_t card_row_budget(uint32_t /*card*/, uint32_t active) { return row_budget(active); }
  virtual std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) {
    std::vector<Row> plain;
    for (const SpecRow& r : rows) plain.push_back({r.slot, r.sampling, r.rng});
    std::vector<std::vector<uint32_t>> out;
    for (uint32_t id : step_batch(plain)) out.push_back({id});
    return out;
  }
  // Per-card stepping (--parallel replica): steps_per_card() true means each card steps on its own -
  // step_spec_begin(rows), every row on ONE card, starts that card's step_spec and returns; step_ready(card) polls it;
  // step_spec_end(card) joins it and returns its runs (or throws what step_spec throws, SlotsFailed for some rows).
  // The scheduler then starts a card's next step as soon as that card is free, so one card's 1-row step never waits for
  // the other card's 8-row verify; each card sees the calls the joined step_spec made on it, in the same order. No
  // other call touches a card between its step_spec_begin and step_spec_end. false (the default): step_spec only.
  virtual bool steps_per_card() { return false; }
  // With per-card stepping: `fn` runs as each card's step ends (on that card's thread), so the scheduler joins it at
  // once rather than at its next poll; an empty `fn` stops the calls.
  virtual void set_step_done(std::function<void()> /*fn*/) {}
  virtual void step_spec_begin(const std::vector<SpecRow>& /*rows*/) {
    throw std::logic_error("BatchEngineIface::step_spec_begin: this engine steps every slot at once");
  }
  virtual bool step_ready(uint32_t /*card*/) { return true; }
  virtual std::vector<std::vector<uint32_t>> step_spec_end(uint32_t /*card*/) {
    throw std::logic_error("BatchEngineIface::step_spec_end: this engine steps every slot at once");
  }
  // EngineIface::move_prompt_kv for one rewindable slot.
  virtual void move_prompt_kv(uint32_t, uint32_t, uint32_t) {
    throw std::logic_error("this engine cannot move a prompt within a slot");
  }
  virtual void truncate_to(uint32_t slot, uint32_t pos) {
    if (pos != this->pos(slot))
      throw std::logic_error("BatchEngineIface::truncate_to: no speculative run to shorten on this engine");
  }
  // EngineIface::redraws_banned / redraw_banned for one slot: the slot's pending id redrawn when banned (the scheduler
  // asks before each step of such a request, after cutting a run just before a banned id).
  virtual bool redraws_banned() { return false; }
  virtual void redraw_banned(uint32_t slot, const Sampling& masked) { (void)slot, (void)masked; }

  // an engine whose slots share one pool of KV pages, each page block() positions (kv_pool_pages() > 0; 0 =
  // no pool: each slot its own fixed length - one request on a card, or a test engine). slot_max_len is then the per-request cap, the same for every slot. A
  // slot holds pages_held(slot) pages; take_pages(slot, upto) makes them cover positions [0, upto), those its next
  // step writes its own (a shared one copied) - false when the free pages do not cover it. reset(slot) gives all of
  // the slot's pages back (an idle session evicted: its next request restarts from the prefix cache); load_kv takes
  // the pages it fills.
  // The scheduler takes the pages a prefill or a step writes before it calls it.
  virtual uint32_t kv_pool_pages() { return 0; }
  virtual uint32_t pages_free() { return 0; }
  virtual uint32_t pages_held(uint32_t /*slot*/) { return 0; }
  // --parallel replica: each card has its own pool; its free pages (one card: pages_free()).
  virtual uint32_t card_pages_free(uint32_t /*card*/) { return pages_free(); }
  virtual uint32_t card_pool_pages(uint32_t /*card*/) { return kv_pool_pages(); }
  // one pool across every card (cli::ReplicaEngine::SharedPool: the cards are requests of one engine): an idle session
  // on any card gives its pages back to every card.
  virtual bool pool_shared() { return false; }
  // the pool a card's pages come from: cards of one group share it (an idle session on any of them gives its pages
  // back to all of them; card_pages_free is the group's) - every card one group under pool_shared, else each its own;
  // --parallel replica of pooled engines: a group a physical card, its requests the cards.
  virtual uint32_t pool_group(uint32_t card) { return pool_shared() ? 0 : card; }
  // Pairs of cards behind this engine that serve requests on their own (four cards: two tensor-parallel
  // pairs): each pair's cards are the pool groups numbered below pairs(). The scheduler counts running requests,
  // places new ones and queues waiting ones per pair. 1: one card, two cards or one pair.
  virtual uint32_t pairs() { return 1; }
  virtual bool take_pages(uint32_t /*slot*/, uint32_t /*upto*/) { return true; }
  // The slot's pages past those of positions [0, upto) go back to the pool; its rows below stay, for a prompt that goes
  // back to a point of them (its state loaded there, no KV copied in). False - nothing changed - where the engine only
  // gives back all of them (reset).
  virtual bool keep_pages(uint32_t /*slot*/, uint32_t /*upto*/) { return false; }
  // A pool that grows into the expert cache (kv_pool_ceiling(card) above card_pool_pages(card)): borrow_pages(card)
  // adds one segment of the card's expert cache to its pool as free pages - false at the ceiling, where the expert
  // cache is down to its floor; give_back_pages(card) returns the last segment borrowed when none of its pages is
  // held (false, nothing changed, otherwise); pages_in_last(slot) the slot's pages in that segment. card_pool_pages
  // counts the borrowed pages, pages_borrowed(card) says how many.
  virtual bool borrow_pages(uint32_t /*card*/) { return false; }
  virtual bool give_back_pages(uint32_t /*card*/) { return false; }
  virtual uint32_t pages_borrowed(uint32_t /*card*/) { return 0; }
  virtual uint32_t kv_pool_ceiling(uint32_t card) { return card_pool_pages(card); }
  // What the borrowed pages hold otherwise, for the log ("the expert cache" above stands for it).
  virtual const char* pool_lender() { return "the expert cache"; }
  virtual uint32_t pages_in_last(uint32_t /*slot*/) { return 0; }
  // shared prefix pages: slot's next page becomes `from`'s page `index`, read-only for both until one
  // writes there (take_pages then gives the writer a private copy). The caller vouches for the same KV there (the
  // same ids, the page whole). False - nothing changed - when it cannot (no pool, or the tables do not line up).
  virtual bool share_page(uint32_t /*slot*/, uint32_t /*index*/, uint32_t /*from*/) { return false; }

  // (snapshot calls), per slot. The host layouts are EngineIface's: one
  // state blob of state_bytes(), KV in save_kv's layout, kv_bytes(n) for n positions.
  // Defaults throw, so an engine without them runs with the prefix cache off only.
  virtual uint32_t block() { return 2048; }
  virtual uint32_t restore_grid() { return 1; }   // EngineIface::restore_grid's twin
  virtual size_t state_bytes() { return unsupported<size_t>(); }
  virtual size_t kv_bytes(uint32_t) { return unsupported<size_t>(); }
  // the KV cache's form (0 = bf16, 1 = int8), which keys the prefix cache so a
  // bf16 entry is never restored into an int8 engine (EngineIface::kv_form's twin).
  virtual uint64_t kv_form() { return 0; }
  // EngineIface::head_bytes / load_head per slot: what a prompt restored to its end starts from in place of a pass (0,
  // the default: none kept). load_head comes after the state and the KV of that end, and leaves the slot as the pass
  // did: the first generated id is drawn from the image with `sampling`, and redrawn with `masked` as Chunk::masked's.
  virtual size_t head_bytes() { return 0; }
  virtual void load_head(uint32_t /*slot*/, const void* /*host*/, const Sampling& /*sampling*/, const Sampling* /*masked*/) {
    throw std::logic_error("BatchEngineIface: this engine keeps no head image");
  }
  // EngineIface::drafter_key's twin (every slot's ring is the same drafter's).
  virtual uint64_t drafter_key() { return 0; }
  virtual void save_state(uint32_t /*slot*/, void*) { unsupported<int>(); }
  virtual void load_state(uint32_t /*slot*/, const void*, uint32_t /*pos*/) { unsupported<int>(); }
  virtual void save_kv(uint32_t /*slot*/, uint32_t, uint32_t, void*) { unsupported<int>(); }
  virtual void load_kv(uint32_t /*slot*/, uint32_t, uint32_t, const void*) { unsupported<int>(); }
  // Between snap_beside(true) and snap_beside(false) save_state and save_kv return with their copies to the host still
  // running, beside the next prompt calls and steps; snap_beside_wait() waits for all of them, snap_beside_done() asks
  // whether they ended. The engine waits itself before a call that changes what they read: a slot's prompt call or step
  // for its state's alone (the K/V rows it writes come after the saved ones). False: it copies within each call (the
  // default). Both may come from another thread than the engine's calls while a step or a prompt chunk runs
  // (cli::ReplicaEngine: they do not queue behind the card's work).
  virtual bool snap_beside(bool /*on*/) { return false; }
  virtual void snap_beside_wait() {}
  virtual bool snap_beside_done() { return true; }

 private:
  template <class T>
  static T unsupported() {
    throw std::logic_error("BatchEngineIface: this engine does not support the prefix cache");
  }
};

}  // namespace server
