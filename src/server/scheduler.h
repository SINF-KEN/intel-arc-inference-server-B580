#pragma once
// the batching scheduler, host only. It owns a
// BatchEngineIface (server/batch_engine.h) and serves up to slots() requests at once: a
// request is queued, granted a slot (its prefix plan is taken then, not at arrival),
// prefilled, then decoded one id per tick in a step shared with every other decoding slot.
//
// One tick (Scheduler::tick):
//   1. cancellations: a cancelled request leaves the queue or frees its slot (a client
//      disconnect never stalls the others: its row is simply not in the next step);
//   2. grants: waiting requests take free slots in arrival order (Admission::Batched holds
//      them up to `burst_hold_s` after the first arrival, or until they fill the free slots; an idle engine with
//      prompt passes holds them while the server still renders other received requests, up to kPassGatherS);
//   3. at most one prefill call:
//        Admission::Interleave (the default) - one chunk of the oldest prefilling request,
//          at most `chunk` ids while other rows are decoding (the whole rest otherwise);
//        Admission::Batched - every granted prompt, whole, in one call (one
//          admission prefill for a burst; it stalls the decoding rows for that call);
//        an engine with prompt passes (BatchEngineIface::pass_rows()) - every prefilling request's next rows in
//          one call, the call's rows shared max-min among them (pack_pass), so the prompts of a burst end together;
//          while other requests decode, the call's rows are cut to the stall budget (SchedulerOptions::stall_ms,
//          server/stall_budget.h: the rows the card's measured calls say fit that time, on the 64-position grid);
//   4. one decode step over every decoding slot; per row, server.cc's per-id rules: EOS
//      (unless ignore_eos or min_tokens not reached) ends the request without emitting it,
//      otherwise the id goes to on_token (which may end it: a stop string on the text),
//      and max_tokens steps end it with Length. A finishing slot's final state is
//      snapshotted (SlotCacheIface::end) before anything else can take the slot.
//      with a speculative engine (BatchEngineIface::spec_k() > 0) the step is one
//      draft / verify / accept iteration (step_spec): each row asks for K drafts from its
//      request's own policy (server::AdaptiveK over SchedulerOptions::spec, fed only by that
//      request's acceptance - or spec_fixed_k), gets back 1..K + 1 ids and runs them through
//      the same per-id rules in order; ids past the one that ends the request are handed
//      back with truncate_to(slot, pos) BEFORE the request-end snapshot, so the slot holds
//      exactly the prompt and the ids consumed, as plain steps would leave it.
//
// the server's features carried through the scheduler:
//   - per-slot lengths: a request is granted a free slot it fits (slot_max_len), its
//     max_tokens clamped to that slot's room;
//   - the prefill cut: an engine with prefill_cut() decides every chunk (each call = one of
//     its card's own prefill chunks, so a replica engine's prompt is cut where the serial
//     server's one call cuts it); with overlaps_prefill() (one card per slot) every prefilling
//     slot has its next chunk in flight at once, polled each tick and joined when done
//     (prefill_ready / prefill_end), so a card's prefill never slows the other card's steps and
//     two prompts prefill on the two cards together;
//   - --prefix-split-last (SchedRequest::split_last, with a cache): the prompt is prefilled
//     to len - 1 (its prompt-end snapshot there) and its last id goes through the decode
//     replay (Chunk::replay) - PrefixSession::begin(prompt, true)'s order, per slot;
//   - prompt lookup (SchedulerOptions::lookup, an engine with verify_k() > 0): each request's
//     drafts come from its slot's matcher (server::PromptLookup over the request's prompt and
//     every id it consumed, plus with lookup_history the slot's earlier requests' generated
//     ids) - never another slot's; its K from its own AdaptiveK over
//     lookup_adaptive, fed (drafts proposed, drafts kept) as server.cc's loop feeds it;
//   - under replica (SchedulerOptions::mtp_lookup, one request a card: an engine
//     with mtp_lookup()): prompt lookup inside MTP per request, server.cc's lookup-inside loop
//     per row - the request's own server::LookupInDFlash (stay / enter, hot run
//     at the slot's lookup_wide_k) over its slot's matcher (re-indexed to the request's prompt at
//     the grant, as lookup_begin does for external lookup), its own server::StepK for a greedy row
//     (SchedulerOptions::step_k; over its card's DraftCalib, the head's calibration on that card)
//     or AdaptiveK; nothing of it is read by another request or card;
//   - replica x slots (several slots per card, BatchEngineIface::card_of): at most one chunk in
//     flight per card; while it runs that card's rows sit out the step and nothing else touches
//     the card; a card with rows decoding starts its next chunk after the step (chunk, step,
//     chunk, ...). A request goes to the slot holding its prefix (affinity), else to the card
//     with the most free slots; each card's rows are dealt drafts against that card's own
//     budget (card_row_budget);
//   - several pairs of cards (BatchEngineIface::pairs(), four cards): running requests, free slots and pool pages
//     are counted per pair (a pair's cards are one pool group). A new request is queued on one pair: the one
//     with a free slot beyond its queue holding the longest prefix of it, else the fewest running and queued
//     requests, else (every pair full) the pair holding its prefix if its queue has room, else the least loaded
//     (queue_depth a pair). Each pair grants from its own queue, so a full pair never holds back a request
//     another pair has room for; a request its pair's pool cannot hold runs cold on another pair that has room;
//     a paused request waits at the head of its own pair's queue; a pair with free slots and no queue takes the
//     oldest request waiting on a pair with none (it runs cold). Idle sessions
//     are evicted within their pair;
//   - per-slot failures: an engine that throws SlotsFailed fails only the rows it names; a
//     callback (on_token / on_done) that throws ends its own request with Error and nothing
//     else - the other rows of the step still get their ids, the engine stays usable.
//
// Threading: submit() and cancel() may be called from any thread; engine calls and the
// callbacks run on the thread calling tick() (the start() loop in the server, the test's
// own thread in tests) with no scheduler lock held.
#include <atomic>
#include <cstddef>
#include <exception>
#include <cstdint>
#include <deque>
#include <functional>
#include <memory>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include "runtime/prompt_media.h"
#include "server/adaptive_k.h"
#include "server/batch_engine.h"
#include "server/deps.h"
#include "server/lookup_in_dflash.h"
#include "server/prefix_cache.h"
#include "server/stall_budget.h"
#include "server/step_k.h"

namespace server {

enum class Admission { Interleave, Batched };

// A prompt pass's sharing (Scheduler's pack_pass): each request's share of a pass is a multiple of kPassRowAlign
// rows and at least kMinPassRun, unless its whole next cut is smaller. kMinPassRun: the smallest multiple of 64 at
// which a pass full of minimum runs pays at most 5 % of the pass in per-run costs (a further run's own GDN chains
// and attention ~3.7 ms on Qwen3.8 one card, 352 launches; a 2,048-row pass 1,094 ms: 10 runs of 192, 3.0 %).
inline constexpr uint32_t kPassRowAlign = 64, kMinPassRun = 192;
// The longest an idle pass engine holds a waiting request for others still being rendered (Scheduler::holds).
inline constexpr double kPassGatherS = 0.25;

struct SchedulerOptions {
  Admission admission = Admission::Interleave;
  uint32_t chunk = 512;          // Interleave: prompt ids per tick while rows decode (decide)
  // --prefill-chunk: the most prompt ids a prefill call gives one request, and the rows of a prompt pass (an engine
  // with pass_rows()); 0 = the engine's own cut and pass.
  uint32_t prefill_rows = 0;
  // An engine with prompt passes, while requests decode beside a prompt: the most a prefill call may hold them, ms
  // (server/stall_budget.h); 0: no cut, each call takes the pass's whole room.
  double stall_ms = kStallBudgetMs;
  double burst_hold_s = 0.005;   // Batched: admission waits this long after the first arrival
  size_t queue_depth = 4;        // requests waiting beyond the free slots (a pair's, with several pairs); more get nullptr
  std::vector<uint32_t> eos_ids;
  std::function<double()> clock; // seconds; empty = std::chrono::steady_clock
  // a speculative engine only: each request's K policy (max_k clamped to the
  // engine's spec_k(); the cost table is the proposer's, e.g. MtpCost::dflash), or a fixed K
  // for every iteration when spec_fixed_k > 0.
  AdaptiveKOptions spec;
  uint32_t spec_fixed_k = 0;
  // prompt lookup per request - server::Options'
  // spec_lookup / lookup_min_match / lookup_history / lookup_adaptive, with the server's
  // meaning, per slot. Needs an engine with verify_k() > 0 and spec_k() == 0.
  bool lookup = false;
  uint32_t lookup_min_match = 3;
  uint32_t lookup_history = 0;
  AdaptiveKOptions lookup_adaptive;
  // under replica: lookup inside MTP per request (above; an engine with mtp_lookup() and spec_k() > 0,
  // not beside `lookup`), and with step_k a greedy row's MTP iterations by the per-step choice (StepK at
  // spec's max_k and cost, the engine's chooses_drafts()).
  bool mtp_lookup = false;
  bool step_k = false;
  // under replica: prompt lookup inside a tap drafter per request (server.cc's lookup inside DFlash, one
  // request a card) - the drafter's window (BatchEngineIface::dflash_window); 0 = off. Not beside mtp_lookup or lookup.
  uint32_t dflash_lookup_window = 0;
  bool reuse_prompt_kv = false;   // slots can rewind to any prefilled position
  // b70-serve --metrics: kv_usage() kept current after every tick.
  bool kv_usage = false;
  // b70-serve's /v1/status: pool_status() kept current after every tick.
  bool pool_status = false;
  // The engine's slots may hold an earlier scheduler's images (BatchEngineIface::set_media; the engine keeps them
  // across reset_to_load): each slot's first request sets its own, null for a text one. The server's restart after a
  // control route, with a vision side.
  bool media_held = false;
};

// The KV page pools as of the last tick (pool_status()), every pool counted once: the pages in them now (the
// borrowed ones too), those free (an idle session's pages are not), those borrowed from the expert cache, and the
// most they may grow to; the positions a page holds. All 0 without a pool.
struct PoolStatus {
  uint32_t pages = 0, free = 0, borrowed = 0, ceiling = 0, page_positions = 0;
};

struct Finish {
  enum Reason { Stop, Length, Cancelled, Error } reason = Length;
  std::string error;             // Error only
  uint32_t prompt_tokens = 0;
  uint32_t completion_tokens = 0;   // ids passed to on_token
  uint32_t cached_tokens = 0;       // prompt positions the slot grant reused
  int slot = -1;                    // -1: never granted
  double granted = 0;               // the clock (SchedulerOptions::clock) at its first grant; 0: never granted
  // speculative iterations, drafts asked for, drafts kept (consumed ids only).
  uint32_t spec_iters = 0, spec_drafted = 0, spec_accepted = 0;
  SessionLookupCounts session_lookup;
};

struct SchedRequest {
  std::vector<uint32_t> prompt;     // non-empty, prompt.size() + 1 <= max_len
  // a prompt with images (server/images.h): the ids the prefix cache matches in place of `prompt`'s (empty: the
  // prompt's), and the positions and rows the engine takes for it (BatchEngineIface::set_media; null: none)
  std::vector<uint32_t> keys;
  std::shared_ptr<const runtime::PromptMedia> media;
  uint32_t max_tokens = UINT32_MAX; // clamped to max_len - prompt.size()
  uint32_t min_tokens = 0;
  bool ignore_eos = false;
  // --prefix-split-last (a chat request): prefill to len - 1, the last id by the
  // decode replay, so the prompt-end snapshot sits at len - 1. Only with a cache.
  bool split_last = false;
  // Optional chat prefix boundary (e.g. end of system prompt or penultimate message): when set and a prefix cache is
  // active, the scheduler also snapshots at the restore-grid multiple at or below this position so the first reuse
  // restores the shared prefix instead of falling back to the preceding block boundary. 0 = none.
  uint32_t prefix_hint = 0;
  Sampling sampling;
  std::shared_ptr<SessionStore> session_store;
  // Tick thread, in order: every id the request keeps (an EOS that ends it is not passed).
  // Return false to end the request with Stop (a stop string found in the text).
  std::function<bool(uint32_t)> on_token;
  // Tick thread: every id a step hands the slot, before its rules (the peeked first id too, when the first step returns
  // it; an EOS that ends the request too). Ids the server writes (take_forced) do not come here. Unset: none.
  std::function<void(uint32_t)> on_fed;
  // Tick thread, before a speculative iteration's ids go to on_token: the drafts verified and the ones kept.
  std::function<void(uint32_t drafted, uint32_t kept)> on_step;
  // The loop guard / thinking budget (server/loop_guard.h) and tool_choice's call (server/chat_format.h ToolOpener):
  // after an id on_token kept, force_due() true means the server writes ids here (the reasoning's close, the call).
  // The scheduler hands back the slot's unconsumed ids, calls take_forced(room) - the ids to write, at most `room`,
  // none when they do not fit - feeds them through the slot's decode replay (a Chunk::replay) and passes each to
  // on_token as a generated id. It is asked before the first id too (the budget 0, a call with no reasoning before
  // it). Unset: never.
  // tool_choice's masked ids on a greedy request the engine redraws (BatchEngineIface::redraws_banned): the request's
  // sampling with the mask (Sampling::banned). Before each step the slot's pending id is redrawn with it, and a
  // speculative run is cut just before its first banned id, which the next step's redraw then replaces. Unset: none.
  std::optional<Sampling> masked;
  std::function<bool()> force_due;
  std::function<std::vector<uint32_t>(uint32_t room)> take_forced;
  std::function<void(const Finish&)> on_done;   // exactly once, after the last on_token
};

// A submitted request. Held by the caller and the scheduler; finished() is safe anywhere.
class Job {
 public:
  bool finished() const { return finished_.load(); }

 private:
  friend class Scheduler;
  enum class State { Waiting, Prefilling, Decoding };
  SchedRequest req;
  std::atomic<bool> cancelled_{false};
  std::atomic<bool> finished_{false};
  std::mt19937_64 rng;       // the request's own generator
  double arrived = 0;
  uint64_t order = 0;        // arrival order
  // Tick thread only.
  State state = State::Waiting;
  int slot = -1;
  uint32_t max_tokens = 0;
  uint32_t prefilled = 0;    // prompt ids the slot holds
  uint32_t steps = 0;        // decode steps taken (the EOS that ends it included)
  Finish fin;
  std::unique_ptr<AdaptiveK> policy;   // this request's K (speculative engines)
  bool split = false;        // split_last honoured (a cache is present)
  bool pending_force = false;   // force_due() triggered during a prefill yield: replay once prefill finishes
  // prompt lookup: the row's proposer over the slot's matcher, this iteration's K,
  // the drafts it proposed, whether the pending id went into the matcher, and the ids kept
  // (for lookup_history).
  BatchEngineIface::Proposer propose;
  uint32_t iter_k = 0, proposed = 0;
  bool head_indexed = false;
  bool grammar_proposed = false;
  std::vector<uint32_t> out;
  // under replica: the request's lookup inside MTP - its policy, its per-step choice (greedy), the row's
  // callbacks and the candidate an MTP iteration may confirm.
  std::unique_ptr<LookupInDFlash> inside;
  std::unique_ptr<StepK> step_k;
  EngineIface::DraftChoice choose;
  EngineIface::LookupConfirm confirm;
  std::vector<uint32_t> cand;
  // the most lookup drafts this iteration's verify checks on the card (EngineIface::lookup_cap, written by the
  // card's engine before it proposes - the serial loop's cut).
  uint32_t lookup_cap = UINT32_MAX;
  uint32_t drafted = 0;   // the drafts the card verified in this iteration (EngineIface::drafted), row.k until written
  // an overlapping engine: a chunk of this request is in flight (prefill_begin'd, not
  // yet joined), and which.
  bool inflight = false;
  BatchEngineIface::Chunk chunk{0, nullptr, 0, false, false};
  // the first id, peeked after the prompt's last chunk and already through the per-id rules (sent), and the
  // reason it ends the request - both settled when the first step returns it.
  std::optional<uint32_t> first;
  std::optional<Finish::Reason> first_ends;
  // every id passed to on_token (a pooled engine's request): a paused request resumes as the prompt followed by them.
  std::vector<uint32_t> kept;
  bool resumed = false;   // granted again after a pause (Scheduler::pause)
  uint32_t granted_steps = 0;   // the steps taken before the latest grant (a resumed request's)
};

// Per slot: the scheduler's prefix-cache calls. PrefixSlots is the implementation
// over PrefixCache. With no host store, only rewindable slots can reuse a prompt.
struct SlotCacheIface {
  virtual ~SlotCacheIface() = default;
  // Positions of `prompt` the slot's resident session already holds (slot affinity).
  virtual uint32_t match(uint32_t slot, const std::vector<uint32_t>& prompt) = 0;
  // At the slot grant: plan `prompt` against the slot's resident session and the host
  // store, restore into the slot; returns the positions reused (< prompt.size()).
  virtual uint32_t begin(uint32_t slot, const std::vector<uint32_t>& prompt) = 0;
  // After a prefill call: the slot holds prompt[0:end); `last` when the prompt is in. `pass_end`: where the prompt
  // pass ends (len, or len - 1 under --prefix-split-last), whose grid point is a snapshot point.
  virtual void prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) = 0;
  // Explicit mid-pass or prefix-boundary snapshot at a restore-grid point `end` inside [0, pass_end).
  virtual void prefilled_snap(uint32_t slot, uint32_t end, uint32_t pass_end) { prefilled(slot, end, false, pass_end); }
  virtual void fed(uint32_t slot, uint32_t id) = 0;   // every id a step consumed
  virtual void end(uint32_t slot) = 0;   // request end: snapshot the slot's final state
  virtual void fail(uint32_t slot) = 0;  // the slot's session is unknown after an error
  // positions the slot's resident session holds (what a grant there would evict);
  // the grant prefers, among equal matches, the slot that holds least.
  virtual uint32_t held(uint32_t /*slot*/) { return 0; }
  // the slot's idle session leaves the card (its KV pages went back to the pool). Its entries in the host
  // store - stored when its request ended - stay until it comes back (as many held sessions as slots, the oldest let
  // go first). Returns the positions its next turn can restore from them (0: none - it prefills again). Given up for
  // a request that continues only its first `upto` ids, it holds nothing: that request restores at once.
  virtual uint32_t evict(uint32_t slot, uint32_t /*upto*/) {
    fail(slot);
    return 0;
  }
};

// The prefix cache per slot: one host store (PrefixCache) shared by the slots, one resident
// session per slot. Blocks and a snapshot are stored after the prefill call that reaches a
// block end or the prompt pass's grid point (the engine's cut ends a call there; no in-prefill
// hook: a chunk that is not a block multiple stores its crossed blocks at the next such call).
// The prompt's end is stored only on the grid. `--prefix-split-last`
//: the scheduler calls prefilled(slot, len - 1, true, len - 1) after the prefill to len - 1
// (the prompt-end snapshot there) and fed(slot, last id) after the replay.
class PrefixSlots : public SlotCacheIface {
 public:
  // `disk`: the disk tier's directory and cap (null: no disk tier).
  // `recompute_answers`: PrefixSession's - a hit never resumes from state decode wrote (a slot's session, a request end,
  // a page another slot's answer wrote), so the prompt pass computes an earlier answer's ids again.
  PrefixSlots(BatchEngineIface& engine, size_t budget_bytes, HostAlloc& alloc, const DiskConfig* disk = nullptr,
              bool recompute_answers = false);
  uint32_t match(uint32_t slot, const std::vector<uint32_t>& prompt) override;
  uint32_t begin(uint32_t slot, const std::vector<uint32_t>& prompt) override;
  void prefilled(uint32_t slot, uint32_t end, bool last, uint32_t pass_end) override;
  void prefilled_snap(uint32_t slot, uint32_t end, uint32_t pass_end) override;
  void fed(uint32_t slot, uint32_t id) override;
  void end(uint32_t slot) override;
  void fail(uint32_t slot) override;
  uint32_t held(uint32_t slot) override;
  uint32_t evict(uint32_t slot, uint32_t upto) override;

  PrefixCache& cache() { return cache_; }
  PrefixCache::Plan::Kind last_kind(uint32_t slot) const { return slots_.at(slot).kind; }

 private:
  struct Slot {
    std::vector<uint32_t> resident;   // ids the slot's session holds (valid only)
    std::vector<uint32_t> prompt;     // the prompt being prefilled
    bool valid = false;
    bool decoded = false;             // decode wrote the resident session's last rows (PrefixSession::decoded_)
    uint32_t pass_end = 0;            // resident[0:pass_end) the prompt pass wrote
    PrefixCache::Plan::Kind kind = PrefixCache::Plan::Cold;
  };
  // evicted sessions' ids and their held entries (PrefixCache::keep), oldest first, as many as slots.
  struct Held {
    std::vector<uint32_t> ids;
    uint64_t handle = 0;
  };
  std::deque<Held> held_;
  void store(uint32_t slot, uint32_t end, bool anywhere = false);
  int donor_of(uint32_t slot, const std::vector<uint32_t>& prompt, uint32_t upto) const;

  BatchEngineIface& engine_;
  bool recompute_;
  PrefixCache cache_;
  std::vector<Slot> slots_;
};

class Scheduler {
 public:
  Scheduler(BatchEngineIface& engine, SchedulerOptions opts, SlotCacheIface* cache = nullptr);
  ~Scheduler();
  Scheduler(const Scheduler&) = delete;
  Scheduler& operator=(const Scheduler&) = delete;

  // Thread-safe. nullptr when the queue is full (the server's 503: more than queue_depth
  // requests would wait beyond the free slots). Throws std::invalid_argument for an empty
  // prompt or one that leaves no room to generate.
  std::shared_ptr<Job> submit(SchedRequest r);
  // Thread-safe: a client disconnect. The request ends with Cancelled at the next tick.
  void cancel(const std::shared_ptr<Job>& job);
  // Thread-safe: cancel() of every request queued or holding a slot (the server stopping).
  void cancel_all();

  // One scheduling round on the calling thread. False when there was nothing to do.
  bool tick();
  // A thread that ticks while there is work and sleeps otherwise; stop() joins it.
  void start();
  void stop();

  size_t waiting() const;    // queued, not yet granted
  bool full() const;         // a submit now would get nullptr (GET /ready's 503)
  size_t active() const;     // holding a slot (tick thread's view, read under the lock)
  // Thread-safe, with SchedulerOptions::kv_usage (else 0): the KV the running requests hold, 0..1 - their pages of
  // the KV page pools (an idle session's pages count as free: they go to a request that needs them), or without a
  // pool their positions of their slots' lengths, as of the last tick.
  double kv_usage() const;
  // Thread-safe, with SchedulerOptions::pool_status (else all 0).
  PoolStatus pool_status() const;
  // The seconds until a held burst is admitted; < 0 when nothing is held.
  double hold_remaining() const;
  // The server's requests received and not yet submitted: +1 on receipt, -1 once submitted or refused. An idle
  // engine with prompt passes holds its grants while any are, so requests sent together share the first pass.
  void incoming(int delta);

 private:
  bool holds() const;    // grants hold the waiting requests (Batched admission; an idle pass engine with incoming ones)
  double hold_s() const;  // ... up to this long after the first arrival
  struct Impl;
  struct PrefillCall;   // one prefill call's requests and chunks
  void grant(const std::shared_ptr<Job>& job, uint32_t slot)
    pre(job != nullptr && job->slot < 0);   // a waiting request (a paused one gave its slot back)
  // a granted request's next prefill call, never empty
  uint32_t hint_snap(const Job& job) const;
  BatchEngineIface::Chunk next_chunk(Job& job, bool cut)
    pre(job.slot >= 0 && job.prefilled <= job.req.prompt.size())
    post(c: c.n >= 1);
  bool prefill_plan(PrefillCall& call);
  // a pass engine's call over call.jobs (oldest first) on `card`; `decoding`: requests decode there (the stall budget)
  void pack_pass(PrefillCall& call, bool decoding, uint32_t card);
  void prefill_timed(uint32_t card, const PrefillCall& call, double ms);   // the call's time into the card's PassCost
  void prefill_done(PrefillCall& call, std::exception_ptr error);
  void peek_pending(const std::shared_ptr<Job>& job, bool first);
  // The guard's close of the reasoning for requests whose on_token left force_due() true, after their step's runs are
  // consumed: `at_start` before the first id (budget 0).
  void force(const std::shared_ptr<Job>& job, bool at_start = false);
  bool overlapped_prefills(bool after_step);   // join the finished chunks, start the next ones
  bool card_busy(uint32_t card) const;         // replica x slots: a chunk still runs on the card
  std::vector<bool> chunk_on_card() const;     // replica x slots: a chunk not yet joined on the card
  bool decode_round();
  bool spec_round();
  // a step's rows (the decoding requests on the cards `take` accepts) and its outcome; per-card stepping.
  void spec_rows(std::function_ref<bool(uint32_t card)> take, std::vector<std::shared_ptr<Job>>& jobs,
                 std::vector<BatchEngineIface::SpecRow>& rows);
  void spec_results(const std::vector<std::shared_ptr<Job>>& jobs, const std::vector<BatchEngineIface::SpecRow>& rows,
                    std::function_ref<std::vector<std::vector<uint32_t>>()> step);
  bool spec_cards();
  void finish(const std::shared_ptr<Job>& job, Finish::Reason reason, std::string error = {});
  void publish_kv_usage();     // tick thread: kv_usage()'s value
  void publish_pool_status();  // tick thread: pool_status()'s value
  int pick_slot(const Job& job, int avoid = -1, int only = -1) const;   // -1: no free slot the prompt fits
  // several pairs (BatchEngineIface::pairs): what a slot's request counts against, where a new request queues
  uint32_t pair_of(uint32_t slot) const;
  int pick_pair(const Job& job, const std::vector<size_t>& queued) const;   // -1: every pair's queue is full
  void place_waiting();
  void steal(uint32_t pair, size_t n, std::vector<std::shared_ptr<Job>>& into);
  // a KV page pool: the reservation, the eviction of idle sessions, a running request's growth.
  uint32_t reserve_upto(const Job& job, uint32_t slot) const;
  int oldest_idle(uint32_t keep) const;
  uint32_t cache_held(uint32_t slot) const;
  // the ids a request's prefix-cache calls take: its keys where its prompt has images
  static const std::vector<uint32_t>& cache_ids(const Job& job) {
    return job.req.keys.empty() ? job.req.prompt : job.req.keys;
  }
  bool pooled(uint32_t slot) const;
  bool same_pool(uint32_t a, uint32_t b) const;
  void evict(uint32_t slot, uint32_t upto = UINT32_MAX);   // upto: the ids of its session the new request continues
  bool make_room(uint32_t slot, uint32_t upto, uint32_t extra = 0);
  // the pool of `slot`'s card grows by a segment of the expert cache (BatchEngineIface::borrow_pages); false at its
  // ceiling
  bool borrow(uint32_t slot);
  // a request on `card` ended: the segments borrowed go back while no request waits, the last first - an idle session
  // holding a page of the last one leaves the card for it (its next turn restores from the prefix cache); a running
  // request holding one keeps them all.
  void give_back(uint32_t card);
  bool grow(const std::shared_ptr<Job>& job, uint32_t upto, bool end = true)
    pre(job->slot >= 0);
  // a full pool with no idle session left: the newest decoding request on the slot's card leaves it - its state and KV
  // into the prefix store (a request end's snapshot), its pages back, itself at the head of the queue; its grant
  // resumes it by a restore of its prompt and every id it kept. False (nothing done) without a prefix store or with
  // no other decoding request on the card.
  bool pause(uint32_t slot);
  double now() const;

  BatchEngineIface& engine_;
  SchedulerOptions opts_;
  SlotCacheIface* cache_;
  std::unique_ptr<Impl> impl_;
};

}  // namespace server
