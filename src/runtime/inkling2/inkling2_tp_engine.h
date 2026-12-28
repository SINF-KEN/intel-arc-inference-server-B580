#pragma once
#include <algorithm>
#include <array>
#include <functional>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/fence.h"
#include "l0/sync_event.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/inkling2/inkling2_tp_split.h"
#include "runtime/side_thread.h"

namespace runtime::inkling2 {

// `--parallel tp`: one request on two cards, each holding half of every visit's heads and of every
// expert's width (tp_weights); the walk's glue (the depth mixes, the controllers, the norms, the router and its top
// 8, the convolutions over the hidden row), the head and the drafter run whole on both cards on the same rows, so
// both hold the same residual, the same ids and the same drafts. The drafter's layers split as the visits are (12 q /
// 4 kv heads, half the MLP's columns, an all-reduce after o_proj and after down), its head and Markov fold by rows (a
// one-row all-reduce of each card's best a draft): 13 all-reduces a draft pass. Engine's contract, on two cards.
//
// **Decode, verify, the drafted round.** Each card's list is the one-card list form (Engine's verify / plain step /
// drafted round, one submission) at its widths, with the all-reduce after o_proj and after the experts' down
// projection (Engine::record_all_reduce: one launch of tp.cl's tp_mail, this card's part into the other card's landing,
// then both parts summed from its own, card 0's first, so both cards sum the same bits). The host submits card 0's list
// then card 1's and waits on
// both fences with a bound; then it reads both cards' crossing state words (a wait that ran out its bound, or a
// stale chunk, throws naming the card) and holds both cards' ids equal (a difference throws: the cards diverged).
// A failed call takes the state of its own requests (and of those with rows of a row step not yet committed): each is
// refused until its own reset() or load_state(). The crossings restart on both cards before the next call of any
// request; one that was not in the failed call keeps its session.
//
// **The prompt pass** (prefill, inkling2_tp_prefill.cc): two chunks in flight, the crossings on the copy engine.
//
// The prefix cache: each card's own tensors in Engine's host order, card 0's then card 1's half - the halves of the
// caches, rings and k / v histories; the replicated tensors (the attention and MLP convolution histories, the
// drafter's caches and taps) once, card 0's on save, written to both on load. A tp entry is not a one-card entry.
//
// **Several requests** (`--max-num-seqs N`, the pool constructor): each card's Engine in its pool form - the card's
// heads of every page, its half of each request's rings and k / v histories, the attention and MLP histories whole -
// and both cards' pools driven by the same calls in the same order, so their page tables stay equal (a request's
// pages are the same pages on both cards). Every call of the one-request engine acts on the selected request (select,
// both cards) with that request's own lists; verify_rows submits both cards' row step at once (Engine::rows_step)
// and holds the rows' ids equal. Each request drafts with its own pass (the DFlash 2 head splits over the cards: no
// batched draft).
class TpEngine {
 public:
  // card1 is a view of card0's context; throws unless each card can write the other's memory.
  TpEngine(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint, uint32_t max_len,
           bool draft, uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false,
           uint32_t timeout_ms = 30000, uint32_t prefill_timeout_ms = 120000)
      pre(prefill_rows <= kPrefillRowsMax)
      pre(!int8_pass || kv8);
  // Several requests on the cards' KV page pools (tp_pool_that_fits): pool.seqs requests, each up to pool.cap.
  TpEngine(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint, const PoolShape& pool,
           bool draft, uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false,
           uint32_t timeout_ms = 30000, uint32_t prefill_timeout_ms = 120000)
      pre(pool.seqs >= 2 && pool.seqs <= kMaxTpSeqs && prefill_rows <= kPrefillRowsMax)
      pre(!int8_pass || kv8);
  ~TpEngine();
  void reset();
  // The selected request's images (Engine::set_media's contract), on both cards: each embeds every prompt row.
  void set_media(const std::shared_ptr<const PromptMedia>& m) {
    for (auto& e : cards_) e->set_media(m);
  }
  uint32_t append(uint32_t token);
  uint32_t prefill(std::span<const uint32_t> ids, uint32_t chunk) { return prefill(ids, chunk, true, 0); }
  // Engine::prefill's; `over`: the snapshot points on the way, and an early end (0 returned, position() says where).
  // `reach` is then the first point the drafter goes on from, inside the call or at its end.
  uint32_t prefill(std::span<const uint32_t> ids, uint32_t chunk, bool head, uint32_t reach,
                   const PromptWalk* over = nullptr)
      pre(pending() == 0 && !ids.empty() && ids.size() <= max_len() - position())
      pre(chunk > 0 && chunk <= prefill_rows_);
  // Several requests' prompt rows in one call of two chunks in flight (Engine::prefill_runs' contract on both cards):
  // the runs fill the first chunk (at most chunk_rows(prefill_rows()) rows; the run that does not fit splits on the
  // 64-grid, its rest first in the second), then the second. One run is prefill() of its ids. `pass_cap` (a call the
  // stall budget cut, BatchEngineIface::set_pass_cap): the first chunk holds at most that many rows, one run's chunks
  // too.
  using PrefillRunIn = Engine::PrefillRunIn;
  void prefill_runs(std::span<const PrefillRunIn> runs, uint32_t pass_cap = 0);
  // What a call takes, of an engine of `slots` requests with passes of `rows` rows, chunk_rows(prefill_rows()) (runtime/prompt_call.h).
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) {
    return {.slots = slots, .runs = slots, .rows = rows, .passes = 2, .lone_any = true};
  }
  uint32_t prefill_head(uint32_t slot);
  void read_prefill_logits(std::span<float> out) pre(prefill_logits_ && out.size() == model::Inkling2Desc::vocab_used);
  std::span<const uint32_t> verify(std::span<const uint32_t> tokens);
  void commit(uint32_t rows);
  void read_logits(uint32_t row, std::span<float> out);
  // Engine::read_top_logits on the lead card's rows (both halves gathered there, read_logits').
  static constexpr uint32_t kTopLogits = Engine::kTopLogits;
  uint32_t top_logits_width(uint32_t vocab_used) const { return lead().top_logits_width(vocab_used); }
  // whether a verify of `rows` rows at `pos` takes the deep lists (Engine::deep_verify): one choice for both cards
  bool deep_verify(uint32_t rows, uint32_t pos) const { return lead().deep_verify(rows, pos); }
  void read_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits) {
    lead().read_top_logits(row0, rows, ids, logits);
  }
  void read_rows_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits) {
    lead().read_rows_top_logits(row0, rows, ids, logits);
  }
  void rows_top(bool on) { lead().rows_top(on); }
  bool rows_top_read() const { return lead().rows_top_read(); }
  // Both cards draw with the same key, so their drafts stay equal.
  std::span<const uint32_t> propose(uint32_t anchor, uint32_t count, float temperature = 0.f, uint64_t seed = 0);
  const dflash::DFlashDraftOut& draft_out() const { return lead().draft_out(); }
  // One target step of `rows` rows, card 0's launch by launch (--profile; the all-reduces' waits show as tp_sum).
  void profile_target(std::span<const uint32_t> tokens)
      pre(pending() == 0 && !tokens.empty() && tokens.size() <= kRows && tokens.size() <= max_len() - position());
  // The draft pass after `anchor`, card 0's launch by launch (--profile with the drafter).
  void profile_draft(uint32_t anchor) pre(pending() == 0 && position() > 0 && drafter());
  uint32_t step_drafted(uint32_t anchor, uint32_t max_drafts, std::vector<uint32_t>& output);
  size_t launch_count(uint32_t rows, uint32_t accepted) const { return lead().launch_count(rows, accepted); }
  bool drafter() const { return lead().drafter(); }
  bool dflash() const { return lead().dflash(); }
  uint64_t packed_draft_key() const { return lead().packed_draft_key(); }
  bool kv8() const { return lead().kv8(); }
  uint32_t prefill_rows() const { return prefill_rows_; }
  uint32_t head_id() const pre(prefill_logits_) { return lead().ctrl_->out_token[0]; }

  static constexpr uint32_t kBlock = Engine::kBlock;
  using BlockHook = Engine::BlockHook;
  // A mid-prompt hook may throw (a cancelled request): prefill() rethrows once both cards are idle, and the request is
  // refused until its reset() or load_state().
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(void* host) pre(pending() == 0);
  void load_state(const void* host, uint32_t pos) pre(pos <= max_len());
  void save_kv(uint32_t begin, uint32_t end, void* host) pre(pending() == 0 && begin <= end && end <= max_len());
  // Between snap_beside(true) and snap_beside(false) save_state and save_kv return with their device-to-host copies
  // still running on the copy engine, beside whatever the engine is asked to run next; snap_beside_wait() waits for
  // all of them, snap_beside_done() asks whether they ended. Until then the caller leaves the session they read (and the
  // host memory) alone - but for its next prompt call or step, which rewrites the state and no saved K/V row: those wait
  // for the state's copies alone (snap_state_wait).
  void snap_beside(bool on) { snap_beside_ = on; }
  void snap_beside_wait();
  void snap_state_wait();
  bool snap_beside_done();
  void load_kv(uint32_t begin, uint32_t end, const void* host) pre(pending() == 0 && begin <= end && end <= max_len());

  uint32_t position() const { return lead().committed_; }
  uint32_t max_len() const { return lead().max_len_; }
  uint32_t pending() const { return lead().pending_; }

  // Several requests (Engine's calls, on both cards): the selected request, the pools, a row step.
  uint32_t slots() const { return lead().slots(); }
  // Whether request `slot` has no valid state: a call it was in failed on one card, or its prompt pass stopped part way.
  // The cards are well; its reset() or load_state() starts it again.
  bool state_lost(uint32_t slot) const { return lost_.at(slot); }
  void select(uint32_t slot) pre(slot < slots());
  uint32_t selected() const { return lead().selected(); }
  uint32_t kv_pool_pages() const { return lead().kv_pool_pages(); }
  uint32_t pages_free() const { return lead().pages_free(); }
  uint32_t pages_held(uint32_t slot) const { return lead().pages_held(slot); }
  bool take_pages(uint32_t upto);
  void keep_pages(uint32_t upto) {   // Engine::keep_pages on both cards
    draft_end();
    for (auto& e : cards_) e->keep_pages(upto);
  }
  bool share_page(uint32_t slot, uint32_t index, uint32_t from);
  using RowRun = Engine::RowRun;
  using DraftRun = Engine::DraftRun;
  std::span<const uint32_t> verify_rows(std::span<const RowRun> runs);
  void read_row_logits(uint32_t row, std::span<float> out) { lead().read_row_logits(row, out); }
  // Engine::draft_rows on both cards: every run's block in one batched draft list a card, the head's halves merged
  // through one all-reduce row; both cards' drafts held equal.
  bool batched_draft() const { return lead().batched_draft(); }
  uint32_t one_pass_requests() const { return lead().one_pass_requests(); }
  void draft_rows(std::span<const DraftRun> runs);
  // Engine::draft_behind on both cards, one gate for the pair.
  bool draft_behind(const std::vector<TapDrafter::DraftRun>& runs);
  bool draft_shut() const { return held_.at == HeldDraft::At::Shut; }
  void draft_go() { release_draft(false); }
  void draft_drop() {
    release_draft(true);
    draft_end();
  }
  void draft_end();
  void recommit(uint32_t rows) {
    draft_end();
    for (auto& e : cards_) e->recommit(rows);
  }
  void set_anchor(uint32_t id) {
    for (auto& e : cards_) e->set_anchor(id);
  }
  static constexpr uint32_t kMaxRows = kRows;
  uint32_t max_rows() const { return lead().max_rows(); }
  uint32_t max_draft() const { return kRows - 1; }
  uint32_t slot_len(uint32_t) const { return max_len(); }
  uint32_t pos() const { return position(); }
  uint32_t max_verify_k() const { return lead().max_verify_k(); }
  l0::Context& context() { return lead().ctx_; }
  // card c's device page table, every request's row (both cards' equal: tests)
  std::vector<uint32_t> page_table(uint32_t card) const pre(card < 2);
  // Tests: the next submission leaves card `card`'s list out, so the other card's first all-reduce waits for a part
  // that never comes (a failed crossing).
  void drop_next(uint32_t card) pre(card < 2) { drop_ = int(card); }
  // Tests: the next prompt pass throws before it records its `parts`-th part (a card's share of a unit), with the
  // parts before it in flight: an odd count stops between two units, an even one after card 0's part of a unit.
  // `in_part`: inside that part instead, after its waits for the other card's rows and with a one-request chunk's
  // buffers selected, where a kernel binary missing at its first use throws. And whether the prompt pass's lists are
  // idle.
  void throw_in_walk(uint32_t parts, bool in_part = false) { walk_throw_ = parts, walk_throw_in_part_ = in_part; }
  bool prompt_lists_idle() const {
    bool idle = true;
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get()})
        if (l) idle = l->host_synchronize(0) && idle;
    return idle;
  }
  // The prompt pass's chunk: two chunks in flight need several a prompt, so 2,048 rows, and 4,096 (or the wider
  // chunk the scratch holds) from 8k on, where the wider chunk's own speed wins. prefill() takes at most this.
  static constexpr uint32_t chunk_rows(size_t prompt, uint32_t prefill_rows) {
    return prompt >= 2 * size_t(kPrefillRows) ? std::max(kPrefillRows, prefill_rows) : 2048;
  }
  uint32_t chunk_rows(size_t prompt) const { return chunk_rows(prompt, prefill_rows_); }
  Engine& card(uint32_t i) pre(i < 2) { return *cards_[i]; }
  MemoryComponents memory(uint32_t i) const pre(i < 2);

 private:
  Engine& lead() const { return *cards_[0]; }
  // The prompt pass's partial sums: rows of a card's part packed, sent and added (inkling2_tp_prefill.cc).
  void pack_part(Engine& e, l0::CmdList& list, const PrefillBuffers& s, const void* part, uint32_t first, uint32_t rows);
  void add_parts(uint32_t r, Engine& e, l0::CmdList& list, const PrefillBuffers& s, uint32_t slot, void* sum,
                 uint32_t first, uint32_t rows);
  void send_part(l0::CmdList& copy, const PrefillBuffers& s, const PrefillBuffers& theirs, uint32_t slot, uint32_t first,
                 uint32_t rows);
  // Both cards' lists (card 1's submitted on side_ beside card 0's), each with its fence; bounded; the state words
  // the lists copied to the host (close()) checked.
  // `behind`: a list in card 0's submission behind its own
  void run(std::array<l0::CmdList*, 2> lists, const char* what, l0::CmdList* behind = nullptr);
  // the draft behind a row step, submitted by run() behind that step's lists
  HeldDraft held_;
  std::unique_ptr<l0::Gate> gate_;
  std::array<std::unique_ptr<l0::Fence>, 2> held_fences_;
  void submit_behind();
  void release_draft(bool empty);
  void same_drafts(uint32_t slot, const char* what);   // both cards' drafts of the request, or the call fails
  // Ends card r's list with the copy of its crossing state words to state_host_ and closes it: one list a submission.
  // The copy as a second list in the same submission left the next prompt pass with the prefix cache's hook (after
  // DSpark draft rounds) writing at address 0 on both cards: DEVICE_LOST (inkling2_tp_test).
  void close(l0::CmdList& list, uint32_t r);
  // the state words (device memory) as state_host holds them: run() copies them there, other callers pull() first
  void pull_state();
  void check_crossings(const char* what);
  [[noreturn]] void fail(const std::string& what);
  // Throws when request `slot`'s state is not valid (lost_).
  void need_state(uint32_t slot) const;
  // After a failed crossing: waits for every list of the failed call, then both cards' crossings start from zero. Every
  // request's buffers and pages stay as they are.
  void restart_crossings();
  void set_position(uint32_t committed, uint32_t pending);
  // The selected request's state valid, else it throws. Several requests: every card's last row step committed and the
  // selected request's pages up to `upto` taken, the same on both cards (their pools are driven alike); throws with
  // nothing written when the pool cannot cover them.
  void prepare(uint32_t upto, const char* what, uint32_t from);
  void prepare(uint32_t upto, const char* what) { prepare(upto, what, position()); }
  // both cards' list slots for the selected request (Engine's, swapped by select)
  std::unique_ptr<l0::CmdList>& target(uint32_t r, uint32_t m, bool deep) {
    return cards_[r]->target_[0][deep][m - 1];
  }
  std::unique_ptr<l0::CmdList>& commit_list(uint32_t r, uint32_t m, uint32_t rows) {
    return cards_[r]->commits_[m - 1][rows - 1];
  }
  // the pool form's constructor and the one-request form's: max_len, or the pool (seqs 0: one request)
  TpEngine(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint, uint32_t max_len,
           const PoolShape& pool, bool draft, uint32_t prefill_rows, bool kv8, bool int8_pass, uint32_t timeout_ms,
           uint32_t prefill_timeout_ms);
  // Each card's snapshot runs in the host order: f(card, tensor, run, again). Card 1's runs of the replicated tensors
  // are left out (`both`: given too, as `again` after card 0's run of the same bytes - a load writes them twice).
  template <class F>
  void in_host_order(const std::array<std::vector<Engine::SnapRun>, 2>& runs, bool both, F f) const;

  std::array<std::unique_ptr<TpWeights>, 2> split_;
  std::array<std::unique_ptr<Engine>, 2> cards_;
  const uint32_t prefill_rows_;
  const bool i8_sums_;   // the prompt pass's partial sums cross and are added as int8 rows (prefill/tp_i8_sums.h)
  const uint64_t timeout_ns_, prefill_timeout_ns_;
  std::array<std::unique_ptr<l0::Fence>, 2> fences_;
  // each card's crossing state words in host memory, copied there at the end of every list run() submits (the host
  // reading Shared state words migrates their page every step)
  std::array<std::unique_ptr<l0::Mem>, 2> state_host_;
  SideThread side_;   // card 1's submits
  // The list `at(card)` holds on each card: recorded by `record(engine, list)` on both cards at once where it is not
  // there yet, begun by `begin(engine)`.
  template <class At, class Begin, class Record>
  void both_lists(At at, Begin begin, Record record) {
    if (at(0) && at(1)) return;
    side_.both([&](uint32_t r) {
      std::unique_ptr<l0::CmdList>& list = at(r);
      if (list) return;
      Engine& e = *cards_[r];
      list = std::make_unique<l0::CmdList>(begin(e));
      const Engine::Recording recording{list};
      record(e, *list);
      close(*list, r);
    });
  }
  const PoolShape pool_;
  bool prefill_logits_ = false;
  bool broken_ = false;   // a call failed or left lists running: no list runs before restart_crossings()
  // prefill_runs' ending runs, for prefill_head: each slot's prompt end, its chunk and row (walked: the single run's
  // head ran in its walk, `first` its id)
  struct PassHead {
    uint32_t end = 0, chunk = 0, row = UINT32_MAX, first = 0;
    bool walked = false;
  };
  std::vector<PassHead> pass_heads_;
  int drop_ = -1;
  uint32_t walk_throw_ = 0;   // throw_in_walk
  bool walk_throw_in_part_ = false;
  // The requests whose state is not valid until their own reset() or load_state(): those of a call that failed, those
  // whose prompt pass stopped part way.
  std::vector<bool> lost_;
  // the requests of a call over several (verify_rows, draft_rows) while its lists run: fail()'s
  std::vector<uint32_t> call_slots_;
  BlockHook block_hook_;
  // the other requests' prefill_logits_ / block_hook_ while one is selected
  struct Seq {
    bool prefill_logits = false;
    BlockHook block_hook;
  };
  std::vector<Seq> seqs_;
  // The prompt pass's lists (engine members: their events outlive each prompt and are host-reset by the next) and
  // its events, grown to the longest prompt.
  std::array<std::unique_ptr<l0::CmdList>, 2> compute_, copy_;
  std::unique_ptr<l0::SyncEventPool> chunk_events_;
  // Inside a mid-prompt hook: the shadow save_state reads (0 or 1) and the block end it holds; save_kv's copies go on
  // each card's copy engine (Engine::kv_store_) beside the next chunks and are joined before prefill() returns.
  int shadow_ = -1;
  uint32_t shadow_pos_ = 0;
  bool overlap_kv_ = false;
  bool snap_beside_ = false;
};

}  // namespace runtime::inkling2
