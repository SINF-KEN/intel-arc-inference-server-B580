#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <stdexcept>
#include <memory>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "l0/memory.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_control.h"   // DFlashDraftOut: a plain struct, no link dependency
#include "runtime/dflash/pair_scores.h"

// a speculative proposer fed by the target's own hidden states - DFlash. The Engine
// (runtime/engine.h) knows a drafter only through this interface, because the drafter's code (runtime/dflash,
// b70_dflash_runtime) links b70_runtime and not the other way round. runtime::dflash::DFlashDrafter implements it.
//
// What the Engine does with one:
//   - its verify lists at M = k + 1 rows also copy the TAPS of every row - the target's residual stream at the output
//     of each layer in tap_layers() (the input of the layer after it: vLLM's target_layer_id + 1), bf16, into taps()
//     laid out [row][tap][hidden] (runtime/capture.h, build_verify_taps);
//   - Engine::commit(j, t) replays projection(pos, j + 1): rows 0..j of taps() - the committed positions - into the
//     drafter's ring. Rows past j (the rejected drafts) are never projected; the newest token (t) has no tap yet - it
//     is the next block's row 0;
//   - Engine::prefill writes the taps of the prompt positions inside window() of its end and projects them a chunk's
//     rows at once (project_wide), or where that is not built at most kernels' 8 rows a replay through the same
//     projection(pos, n) with taps() refilled per group;
//   - Engine::reset() calls reset(): the drafter's ring holds no position afterwards (a cold drafter);
//   - Engine::save_state / load_state carry the ring - save_ring / load_ring,
//     ring_bytes() of it after the target's state - so a prefix-cache restore resumes the drafter exactly where the
//     snapshot left it; and key() names the drafter in the prefix store's keys (server::store_root).
// Everything runs on the Engine's queue. A deferred commit's projection may precede the next draft and verify
// in one submit; snapshots and plain/prefill boundaries materialize it first. No public call leaves work in flight.
namespace runtime {

class Engine;
struct PrefillScratch;
namespace prefill {
class Context;
class KernelCache;
}

// The target engine's side of a drafter, apart from the proposer's - what an engine's verify lists,
// commit, prefill, reset and snapshots need (the methods below up to key()). runtime::kolibri::KolibriEngine holds a
// TapSink (its drafter is runtime::dflash::DSparkDrafter); runtime::Engine and runtime::TpEngine hold the TapDrafter below, which adds the Qwen3.8 proposer's calls.
class TapSink {
 public:
  virtual ~TapSink() = default;
  // The largest K one draft makes (the verify lists then go up to M = max_k() + 1 <= 8 rows).
  virtual uint32_t max_k() const = 0;
  // A block of 16 (DSpine): the draft list reads its anchor from Control::wide_cur[0] (which the engine keeps equal to
  // cur_token[0] before a draft) and writes its drafts to wide_cur[1..k] - the first 7 to cur_token[1..7] too; k 8..15
  // verify on the 16-row tap list.
  virtual bool wide_block() const { return false; }
  // The target layers whose OUTPUT is tapped (ascending, each < the target's layer count), and the tap buffer:
  // bf16 [16][tap_layers().size()][target hidden].
  virtual const std::vector<uint32_t>& tap_layers() const = 0;
  virtual l0::Mem& taps() = 0;
  // Positions the drafter reads back from the newest one (its ring); prefill taps only the prompt's last window().
  virtual uint32_t window() const = 0;
  // Rows 0..n-1 of taps() are positions pos .. pos + n - 1 (1 <= n <= 8): writes the projection's control block and
  // returns its captured list, which the caller replays next (and before anything rewrites taps()).
  virtual l0::CmdList& projection(uint32_t pos, uint32_t n) = 0;
  // The same list with no rows: it stores nothing. For a list submitted before its rows are known, which projection()
  // then names.
  virtual l0::CmdList& projection_none() { throw std::logic_error("runtime::TapDrafter: no projection of no rows"); }
  // A cold drafter: the ring and the scratch zeroed (Engine::reset).
  virtual void reset(l0::CmdList& imm) = 0;
  // Device bytes the drafter holds - its weights and its buffers (Engine::memory_use's `drafter`).
  virtual size_t bytes() const = 0;

  // the drafter's share of a session snapshot - its whole ring (every slot of every
  // layer's K and V, as the device holds it), so the ring after load_ring is bitwise the ring at save_ring. Both copy
  // on `imm` (a synchronous immediate list) with nothing in flight; host memory of ring_bytes().
  virtual size_t ring_bytes() const = 0;
  virtual void save_ring(l0::CmdList& imm, void* host) const = 0;
  virtual void load_ring(l0::CmdList& imm, const void* host) = 0;
  // A 64-bit name for what the ring's bytes mean - the drafter's shapes, format and norm weights - which the prefix
  // store folds into every key, so a snapshot written beside one drafter is never restored beside another. Never 0.
  virtual uint64_t key() const = 0;
};

class TapDrafter : public TapSink {
 public:

  // The proposer's side, for the serving loop (cli EngineAdapter, b70-decode): one block of k drafts at the
  // engine's pos into Control.cur_token[1..k] - greedy at temperature 0, sampled at `temperature` with `seed` -
  // and the readback (per draft row its id, its 16 candidates and their scores: the draft distribution q).
  // Throws unless the drafter can draft k at e's pos (k <= e.max_verify_k()).
  virtual const dflash::DFlashDraftOut& draft(Engine& e, uint32_t k, float temperature, uint64_t seed) = 0;
  // A block of 16 whose draft carries a tree's table (DSpine: DFlashDraftOut::pair) holds the target's tree list's
  // saved GDN states (TapVerify::tree_scratch); null: no tree list.
  virtual const l0::Mem* tree_scratch() const { return nullptr; }
  // What scores the last draft of `slot` after any sender (dflash::pair_row), for a draft tree: DFlash 2's where the
  // engine verifies trees (Engine::takes_trees), else empty. DSpine's scores are in its readback (DFlashDraftOut::pair).
  virtual dflash::PairView slot_pairs(uint32_t slot) {
    (void)slot;
    return {};
  }

  // the same proposer beside a target that is not a runtime::Engine.
  // attach_target captures the draft list once against `target` (its embedding and head on the drafter's device) and
  // that device's Control block `control` (the anchor pos / cur_token[0]; the drafts go to its cur_token[1..k]); the drafter's buffers must be at `max_len`.
  // draft_with drafts k ids (1 .. max_k(); the caller bounds k by its own max_verify_k) by handing the draft list to
  // `replay`, which runs it on the drafter's device and waits (it may also submit the target's verify); it returns
  // the draft readback after that fence.
  virtual void attach_target(l0::Context& ctx, const loader::LoadedModel& target, const l0::Mem& control,
                             uint32_t max_len) = 0;
  virtual const dflash::DFlashDraftOut& draft_with(std::function_ref<void(l0::CmdList&)> replay, uint32_t k,
                                                  float temperature, uint64_t seed) = 0;
  // The draft split over two cards (runtime::dflash::DFlashDrafter::attach_split): `layers` runs the layers' list on
  // the drafter's card, `head` the head's list on the other, each waiting for it. split() says which form is attached.
  virtual bool split() const { return false; }
  virtual const dflash::DFlashDraftOut& draft_with(std::function_ref<void(l0::CmdList&)> layers,
                                                  std::function_ref<void(l0::CmdList&)> head, uint32_t k,
                                                  float temperature, uint64_t seed) {
    (void)layers, (void)head, (void)k, (void)temperature, (void)seed;
    throw std::logic_error("runtime::TapDrafter: this drafter has no split form");
  }
  // The prefill tail at prefill width: rows 0..n-1 of `taps` (bf16 [row][tap][hidden], the engine's staging - its
  // rows up to n padded to 256 are read) are positions pos .. pos + n - 1, projected into the ring on `cx`'s list
  // in one pass over the weights, in the chunk's dead scratch `s` (x, the slab, partials past the rows step_head
  // still reads). Nothing is waited for: the caller waits before the ring is read. The ring rows agree with
  // projection()'s within the GEMM's summation order, not bitwise. False, with nothing appended, when it is not
  // built for the drafter - the caller projects through projection().
  virtual bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps,
                            uint32_t pos, uint32_t n) = 0;
  // The same in dead scratch a walk other than Qwen3.8's names (Qwen3.8-Flash-Next's): fp32 `partials` (the fc
  // rows [cap][hidden], the k||v rows [cap][2 kv_n], then room for the weights' slabs), bf16 `x` [cap][hidden] and
  // `slab`, `cap` a multiple of 256 at or above n.
  struct WideScratch {
    void* partials = nullptr;
    size_t partials_bytes = 0;
    void* x = nullptr;
    size_t x_bytes = 0;
    void* slab = nullptr;
    size_t slab_bytes = 0;
    uint32_t cap = 0;
  };
  virtual bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, const WideScratch& s, const void* taps,
                            uint32_t pos, uint32_t n) = 0;
  // False when the drafter drafts greedily only (a DFlash v1 drafter: its sampled q is a full-vocabulary softmax
  // the readback cannot carry) - a sampled request then decodes plainly.
  virtual bool samples() const = 0;

  // a drafter beside n sequence slots (runtime::Engine's): add_sessions(n) gives it a session per slot -
  // its own ring, taps, control block, readback and lists, the weights and scratch shared - and select(q) makes slot q's
  // the one every call above acts on (Engine::select forwards; reset() then zeroes that session only). One session
  // (never added to) is the one-request drafter.
  virtual void add_sessions(l0::Context& ctx, uint32_t n) = 0;
  // The same sessions beside a target whose requests take turns, each drafting and verifying its own block
  // (Qwen3.8-Flash-Next): no row lists and no batched draft.
  virtual void add_turn_sessions(l0::Context& ctx, uint32_t n) {
    (void)ctx, (void)n;
    throw std::logic_error("runtime::TapDrafter: this drafter has no sessions a request");
  }
  virtual void select(uint32_t slot) = 0;
  // Engine::verify_rows beside the drafter: every row list copies its rows' taps into rows_taps()
  // ([rows][taps][hidden] bf16, row r at row r), and the committed rows of several slots go into their own sessions'
  // rings in one replay of the lists rows_projection returns (each commit: slot, its first row, rows committed, first
  // pos): one list, or past four sessions one a group of them - one launch a layer for every request's commit.
  struct RowsCommit {
    uint32_t slot = 0, row0 = 0, n = 0, pos = 0;
  };
  virtual l0::Mem& rows_taps() = 0;
  // the drafter's 2-bit copy of the target's int8 head (gemm_sm's layout 3) when it has one, which the
  // engine's greedy verify lists read too (loader::LoadedModel::cand_head); null otherwise.
  virtual std::shared_ptr<const loader::DeviceWeight> candidate_head2() const { return nullptr; }
  virtual std::vector<l0::CmdList*> rows_projection(const std::vector<RowsCommit>& commits) = 0;
  // rows_projection in two halves, for lists submitted before their commits are known: the lists that take commits of at
  // most `most`'s rows (each slot's first row there), and before those lists run their tables for the rows `commits`
  // kept of them - a slot of `most` that is not in `commits` stores nothing.
  virtual std::vector<l0::CmdList*> rows_projection_lists(const std::vector<RowsCommit>& most) {
    (void)most;
    throw std::logic_error("runtime::TapDrafter: this drafter has no rows projection");
  }
  virtual void rows_projection_fill(const std::vector<RowsCommit>& most, const std::vector<RowsCommit>& commits) {
    (void)most, (void)commits;
    throw std::logic_error("runtime::TapDrafter: this drafter has no rows projection");
  }
  // the rows of rows_taps() the rows projection reaches (0: none built): a commit past them takes its session's own
  // projection (its rows copied into taps() first)
  virtual uint32_t rows_projection_rows() const { return 0; }
  // the batched draft: ONE pass of the block's 8 rows shared by the runs - each run a slot's block of k + 1
  // rows (its anchor cur_token[0] at its pos, k drafts, 1 <= k <= its max_verify_k(); greedy at temperature 0, else
  // the Gumbel walk keyed by `seed`), in run order, at most draft_rows_max() rows (past 8, a pass of
  // up to four blocks of 8 - each run its own block - where the drafter has one; the row steps' commits then reach
  // that many rows too). Each slot's drafts land in its Control's
  // cur_token[1..k] (what Engine::verify_rows reads) and its session's readback (readback(slot)). Any deferred
  // projection runs first.
  struct DraftRun {
    uint32_t slot = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  virtual void draft_rows(Engine& e, const std::vector<DraftRun>& runs) = 0;
  // the same beside a target that is not runtime::Engine (Qwen4ExpEngine's requests, after attach_rows): `at(slot)`
  // gives a run's request's pos, its positions and its pending id, `replay` runs the list (its Controls pushed before,
  // pulled after).
  struct SlotAt {
    uint32_t pos = 0, len = 0, anchor = 0;
  };
  virtual void draft_rows_with(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at,
                               std::function_ref<void(l0::CmdList&)> replay) {
    (void)runs, (void)at, (void)replay;
    throw std::logic_error("runtime::TapDrafter: this drafter has no batched draft beside this target");
  }
  // the same split over two cards (split(), after attach_split_rows): one pass over `runs` written into its row tables
  // and its pair of lists, `layers` for the drafter's card and `head` for the other, which waits on the device for the
  // layers' rows - both submitted at once. Two passes of different session groups may be on the cards together (the
  // second's layers beside the first's head): each group has its own tables and hand-off. split_rows_done(runs) after
  // both cards' waits: each run drafted its k.
  struct SplitRows {
    l0::CmdList *layers = nullptr, *head = nullptr;
  };
  virtual SplitRows split_rows(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at) {
    (void)runs, (void)at;
    throw std::logic_error("runtime::TapDrafter: this drafter has no split batched draft");
  }
  virtual void split_rows_done(const std::vector<DraftRun>& runs) { (void)runs; }
  // One pass over `runs` in two halves, for lists submitted before the runs' positions and pending ids are known: the
  // lists that take the runs' K (one card: `layers` is the whole draft, `head` null; both null: no one pass takes them),
  // and before they run their tables - from `at`, or with `none` tables of no run: the lists then draft nothing.
  // split_rows_done(runs) after both cards' waits, not with `none`. The one-request drafter's pass is its own draft list,
  // its row taps its session's taps and its rows projection the session's own.
  virtual SplitRows rows_lists(const std::vector<DraftRun>& runs) {
    (void)runs;
    return {};
  }
  virtual void rows_fill(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at, bool none) {
    (void)runs, (void)at, (void)none;
    throw std::logic_error("runtime::TapDrafter: this drafter has no batched draft");
  }
  // The passes a batched draft of `runs` takes (runtime/draft_pass.h), each the runs of one draft_rows_with, split_rows
  // or rows_lists call, in the order they run.
  virtual std::vector<std::vector<DraftRun>> draft_passes_of(const std::vector<DraftRun>& runs) const { return {runs}; }
  // The rows of the batched lists `runs` take: session group 0's, group 1's, the one over both. Zeros: no lists, or none
  // that take the runs.
  virtual std::array<uint32_t, 3> lists_of(const std::vector<DraftRun>& runs) const {
    (void)runs;
    return {};
  }
  virtual uint32_t draft_rows_max() const = 0;
  virtual const dflash::DFlashDraftOut& readback(uint32_t slot) = 0;
};

// a tap drafter split over the two cards of `--parallel tp` (runtime::dflash::TpDFlashDrafter), as the
// target is - each card holds its half (its heads of the attention, its half of the MLP, its vocabulary half of the
// candidate head; the rest replicated) and runtime::TpEngine drives both. TpEngine knows it through this interface (the
// drafter's code links b70_runtime, not the other way round). A round is two phases:
//   draft_lists(k, T, seed)  each card's draft list (the block over its half, ten all-reduces with the other card, its
//                            vocabulary half's top 16 with exact scores); TpEngine submits both - after any deferred
//                            projection - and waits;
//   merge()                  on the host: the two halves' top-16 lists per row into one (exact score, ties to the lower
//                            id), written to both cards' selector input; returns each card's tail list (the selector),
//                            which TpEngine submits at the front of the next verify - each tail writes its own card's
//                            Control.cur_token[1..k], the same ids on both (the same inputs, the same arithmetic);
//   readback()               the drafts, their candidates and scores - valid once the tails ran (after that verify).
// card(r) is card r's half as a TapSink: its tap buffer (TpEngine's tap verify lists write it from the card's own
// residual), its projection list (the committed rows into its half of the ring) and reset. The snapshot's ring is ONE
// card's layout (both halves gathered by KV head; ring_bytes() of it), so a snapshot moves between one card and TP.
// project_wide(r, ...) is TapDrafter::project_wide for card r's half (its k||v heads into its ring half), on card r's
// prefill context.
// Beside a TpEngine's sequence slots (TpEngine's constructor calls add_sessions(n) before the engine attaches the
// drafter): a session per slot on both halves - its ring, taps, control block, readback and lists, the weights and the
// scratch shared - and select(q) makes slot q's the one every call above acts on (card(r)'s TapSink calls too). The
// slots draft one after another; rows_taps(r) is card r's buffer of the row lists' taps ([rows][taps][hidden] bf16, row
// i at row i): the slots' committed rows go from there into their own rings in one rows projection a card
// (rows_projection, TapDrafter's, where built: rows_projection_rows() > 0), else each slot's are copied into its
// session's taps before its projection.
class TpTapDrafter {
 public:
  virtual ~TpTapDrafter() = default;
  virtual TapSink& card(uint32_t r) = 0;
  virtual bool project_wide(uint32_t r, prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s,
                            const void* taps, uint32_t pos, uint32_t n) = 0;
  virtual std::array<l0::CmdList*, 2> draft_lists(uint32_t k, float temperature, uint64_t seed) = 0;
  virtual std::array<l0::CmdList*, 2> merge() = 0;
  virtual const dflash::DFlashDraftOut& readback() const = 0;
  // TapDrafter::slot_pairs, after the slot's tails have run
  virtual dflash::PairView slot_pairs(uint32_t slot) {
    (void)slot;
    return {};
  }
  virtual bool samples() const = 0;
  virtual size_t ring_bytes() const = 0;
  // both cards' halves into one card's layout and back, appended to each card's list; the caller waits for both
  virtual void save_ring(std::array<l0::CmdList*, 2> lists, void* host) const = 0;
  virtual void load_ring(std::array<l0::CmdList*, 2> lists, const void* host) = 0;
  virtual uint64_t key() const = 0;
  virtual void add_sessions(uint32_t n) = 0;
  virtual void select(uint32_t slot) = 0;
  virtual l0::Mem& rows_taps(uint32_t r) = 0;
  virtual uint32_t rows_projection_rows() const { return 0; }
  virtual std::vector<std::array<l0::CmdList*, 2>> rows_projection(const std::vector<TapDrafter::RowsCommit>& commits) {
    (void)commits;
    throw std::logic_error("runtime::TpTapDrafter: this drafter has no rows projection");
  }
  // ... in two halves (TapDrafter's): the lists that take the rows a step may commit, `most`, each a pair of the cards'
  // to run in order, and before they run their tables for the rows kept (none: they store nothing)
  virtual std::vector<std::array<l0::CmdList*, 2>> rows_projection_lists(const std::vector<TapDrafter::RowsCommit>& most) {
    (void)most;
    return {};
  }
  virtual void rows_projection_fill(const std::vector<TapDrafter::RowsCommit>& most,
                                    const std::vector<TapDrafter::RowsCommit>& commits) {
    (void)most, (void)commits;
    throw std::logic_error("runtime::TpTapDrafter: this drafter has no rows projection");
  }
  // The batched draft beside several slots (TpEngine::draft_tap_rows), where built (batched()): every run's block in
  // ONE draft list a card - draft_seqs fills both halves' row tables and returns the lists (each card's half up to its
  // candidates), merge_seqs merges both halves' candidates of every row and returns the tails (each block's drafts into
  // its slot's Control and its session's readback), or none where the host made the drafts: they are in the readbacks. A run's slot, K, position, anchor (its pending id), temperature
  // and seed - draft_lists' arguments. `pass`: which of the round's passes (passes_of) it is. Past four slots a round
  // may be two passes: both draft lists may run before either's merge, then the tails seqs_group 0's first.
  struct SeqsRun {
    uint32_t slot = 0, k = 0, pos = 0, anchor = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  virtual bool batched() const = 0;
  // what merge_seqs knows a pass by (0 or 1): the group of its first run's `slot` (past four slots two groups of lists,
  // four blocks each), or past eight slots, where a list binds any of them, the pass's number. One draft_seqs call
  // takes the runs of one pass (passes_of)
  virtual uint32_t seqs_group(uint32_t slot, uint32_t pass) const {
    (void)slot, (void)pass;
    return 0;
  }
  // TapDrafter::lists_of
  virtual std::array<uint32_t, 3> lists_of(const std::vector<TapDrafter::DraftRun>& runs) const {
    (void)runs;
    return {};
  }
  // The most requests one pass drafts, 0 without a batched draft.
  virtual uint32_t one_pass_requests() const { return 0; }
  // The passes a batched draft of `runs` takes (runtime/draft_pass.h): for each, in the order they run, the indices of
  // its runs - one draft_seqs (seqs_lists, seqs_fill) call each, its merge_seqs by its seqs_group.
  virtual std::vector<std::vector<uint32_t>> passes_of(const std::vector<TapDrafter::DraftRun>& runs) const {
    std::vector<uint32_t> all(runs.size());
    for (uint32_t i = 0; i < all.size(); ++i) all[i] = i;
    return {all};
  }
  virtual std::array<l0::CmdList*, 2> draft_seqs(const std::vector<SeqsRun>& runs, uint32_t pass) = 0;
  // draft_seqs in two halves: the lists by the runs' slots and K, and before they run both row tables with the runs'
  // positions and pending ids, or with `none` no run
  virtual std::array<l0::CmdList*, 2> seqs_lists(const std::vector<SeqsRun>& runs, uint32_t pass) = 0;
  virtual void seqs_fill(const std::vector<SeqsRun>& runs, uint32_t pass, bool none) = 0;
  virtual std::array<l0::CmdList*, 2> merge_seqs(uint32_t g) = 0;   // group `g`'s
};

}  // namespace runtime
