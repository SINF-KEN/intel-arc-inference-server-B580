#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <vector>

#include "l0/context.h"
#include "l0/sync_event.h"
#include "loader/dflash_loader.h"
#include "runtime/capture.h"
#include "runtime/dflash/dflash_buffers.h"
#include "runtime/dflash/dflash_capture.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/engine.h"
#include "runtime/tap_drafter.h"

// the DFlash drafter in the decode loop - DFlash's weights, buffers and two
// captured lists behind runtime::TapDrafter, so runtime::Engine verifies its drafts, writes its taps and fills its
// ring (runtime/tap_drafter.h has the Engine's side).
//
// Lifetime and order (the Engine borrows the drafter; the drafter's draft list binds the Engine's Control):
//   1. loader::load_drafter(ctx, path, target model, format)            the weights, beside the loaded target
//   2. DFlashDrafter d(ctx, std::move(weights), head rows, max_len)     buffers at the engine's max_len, the
//                                                                       projection list
//   3. runtime::Engine e(ctx, std::move(target), max_len, false, kv, &d)  verify lists with the taps; reset()
//   4. d.attach(e)                                         the draft list over e's model and Control
// then per iteration: d.draft(e, k, T, seed) -> e.verify(k) -> host acceptance -> e.commit(j, next) (which replays
// the projection of rows 0..j). The drafter must outlive the Engine.
namespace runtime::dflash {

class DFlashDrafter final : public TapDrafter {
 public:
  // `head_rows`: the rows of the target head the draft list reads (vocab_size). `max_len`: the engine's (the RoPE rows). `max_k`: the deepest
  // block the engine verifies, 1 .. desc.max_k() (7 for DFlash 2's block of 8; `--spec-max`).
  // `seqs`: the engine's sequence slots - beside several, the scratch holds the batched pass's rows. `eight`: past
  // four slots the scratch holds eight blocks (the one pass over both session groups).
  DFlashDrafter(l0::Context& ctx, loader::DFlashWeights w, uint32_t head_rows, uint32_t max_len, uint32_t max_k,
                uint32_t seqs = 1, bool eight = false);

  // Captures the draft list against the engine's target model (embedding and head) and its Control block.
  // `e` must have been built with this drafter. Once. One draft list per engine slot, each over its slot's Control and session.
  void attach(Engine& e);
  bool attached() const { return draft_ != nullptr; }

  // One block at the engine's pos: the anchor cur_token[0], K = k drafts into cur_token[1..k] (what e.verify(k)
  // reads), the walk greedy at temperature 0 or Gumbel at `temperature` with `seed` (set_draft_params' rules: a v1
  // drafter drafts greedily only). k must be 1 .. min(max_k(), e.max_verify_k()). Returns the readback: per draft
  // row its id, its 16 candidates (real ids), their head logits and the selector's realized scores - the draft
  // distribution q of row j is softmax(scores[j] / temperature) over cand[j] (server::dflash_q).
  const DFlashDraftOut& draft(Engine& e, uint32_t k, float temperature, uint64_t seed) override;
  // DFlash 2's walk and DSpine's draw at the request's temperature (v1 is greedy only)
  bool samples() const override { return w_.desc.v2() || w_.desc.dspine(); }
  bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps, uint32_t pos,
                    uint32_t n) override;
  bool project_wide(prefill::Context& cx, prefill::KernelCache& kc, const WideScratch& s, const void* taps, uint32_t pos,
                    uint32_t n) override;
  // the same beside any target that is not a runtime::Engine - runtime/tap_drafter.h.
  void attach_target(l0::Context& ctx, const loader::LoadedModel& target, const l0::Mem& control, uint32_t max_len) override;
  // the same beside a target given by its parts (Qwen3.8-Flash-Next: device 0's embedding, the last device's head)
  void attach_target(l0::Context& ctx, const DFlashTarget& target, const l0::Mem& control, uint32_t max_len);
  // after attach_target, beside a target of several requests (add_turn_sessions): sessions 1.. draft lists, session s's
  // over its request's Control `controls[s - 1]` on attach_target's device. Once.
  void attach_sessions(l0::Context& ctx, const DFlashTarget& target, const std::vector<const l0::Mem*>& controls);
  // after attach_sessions, one card: the batched draft over every request's Control (`controls`, the drafter's
  // device's; session s at s) - its lists at the block's rows and, with the int4 drafter's scratch (`seqs` > 1,
  // seqs_rows), at 16 and 32, the blocks packed into the smallest that holds them (draft_rows_with) - and the rows
  // projection. Once.
  void attach_rows(l0::Context& ctx, const DFlashTarget& target, const std::vector<const l0::Mem*>& controls);
  const DFlashDraftOut& draft_with(std::function_ref<void(l0::CmdList&)> replay, uint32_t k, float temperature,
                                   uint64_t seed) override;
  // the draft split over two cards (`--parallel tp`): the drafter built on `layers`' card (its weights, ring,
  // taps and projection there), the selector's codebooks and projection moved to `head`'s card; the layers' list over
  // `layers_control`, the head's over `head_control` (its drafts land there). The candidate head is split by the
  // target's int8 vocabulary halves `halves` (card r's rows [124160 r, + 124160)): each card's 2-bit pass (card 1's
  // rows copied from the whole copy's second half) and rescore on its half, the two lists merged on the head's card
  // (DFlashHeadSide). The batched draft (attach_split_rows) rescores on the whole int8 head `target.head` on the head's
  // card. Once, in place of attach_target. A pair of lists a session: session s's over its request's Controls
  // `layers_control[s]` / `head_control[s]` (one each without add_turn_sessions).
  void attach_split(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                    const std::vector<const l0::Mem*>& layers_control, const std::vector<const l0::Mem*>& head_control,
                    uint32_t max_len, std::array<const loader::DeviceWeight*, 2> halves);
  // the split draft: `layers` submits the layers' list on its card, then `head` the head's list on the other, which
  // waits on the device for the layers' rows - so `layers` returns at once and `head` waits for both lists
  const DFlashDraftOut& draft_with(std::function_ref<void(l0::CmdList&)> layers,
                                   std::function_ref<void(l0::CmdList&)> head, uint32_t k, float temperature,
                                   uint64_t seed) override;
  bool split() const override { return head_ != nullptr; }
  // after attach_split, beside several requests (add_turn_sessions): the batched draft's two lists - its layers' over
  // the requests' Controls on the layers' card, its head's over theirs on the head's card (session s at s) - at
  // attach_rows' rows (past four requests a pair a group, and the pairs over every request at 32 and 64 rows, past eight
  // at 64), and the rows projection on the layers' card. Once.
  void attach_split_rows(l0::Context& layers, l0::Context& head, const DFlashTarget& target,
                         const std::vector<const l0::Mem*>& layers_control,
                         const std::vector<const l0::Mem*>& head_control);
  void add_sessions(l0::Context& ctx, uint32_t n) override;
  void add_turn_sessions(l0::Context& ctx, uint32_t n) override;
  void select(uint32_t slot) override;
  uint32_t sessions() const { return uint32_t(b_.sessions.size()) + 1; }

  // the batched draft and the row steps (runtime/tap_drafter.h): the lists over DFlashBuffers' tables.
  void draft_rows(Engine& e, const std::vector<DraftRun>& runs) override;
  void draft_rows_with(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at,
                       std::function_ref<void(l0::CmdList&)> replay) override;
  SplitRows split_rows(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at) override;
  void split_rows_done(const std::vector<DraftRun>& runs) override { check_rows(runs); }
  SplitRows rows_lists(const std::vector<DraftRun>& runs) override;
  void rows_fill(const std::vector<DraftRun>& runs, std::function_ref<SlotAt(uint32_t)> at, bool none) override;
  // the lists over every session (past four): one pass whenever both groups draft, a list holds them and they are at
  // most one_pass_requests - a pass costs mostly its weight read
  std::vector<std::vector<DraftRun>> draft_passes_of(const std::vector<DraftRun>& runs) const override;
  // the batched lists as the draft pass's table (runtime/draft_pass.h): the one place that says which list a pass takes
  const DraftTable& pass_table() const { return table_; }
  std::array<uint32_t, 3> lists_of(const std::vector<DraftRun>& runs) const override;
  // beside several slots, the scratch's rows up to a session group's widest list (a pass over both groups' runs takes
  // more: the passes' price and packing stay per group)
  uint32_t draft_rows_max() const override {
    return b_.sessions.empty() ? kernels::dflash::kM : std::min(b_.draft_rows, kernels::dflash::kSeqsRows);
  }
  const DFlashDraftOut& readback(uint32_t slot) override { return *b_.session(slot).readback(); }
  l0::Mem& rows_taps() override { return sessions() == 1 ? b_.taps : *b_.rows_taps; }
  std::shared_ptr<const loader::DeviceWeight> candidate_head2() const override {
    return w_.candidate_bits == 2 ? w_.candidate_head : nullptr;
  }
  std::vector<l0::CmdList*> rows_projection(const std::vector<RowsCommit>& commits) override {
    rows_projection_fill(commits, commits);
    return rows_projection_lists(commits);
  }
  std::vector<l0::CmdList*> rows_projection_lists(const std::vector<RowsCommit>& most) override;
  void rows_projection_fill(const std::vector<RowsCommit>& most, const std::vector<RowsCommit>& commits) override;
  // (past kSeqsWide sessions both halves': a commit's rows sit in its half's 32)
  uint32_t rows_projection_rows() const override {
    if (one_request()) return kernels::dflash::kM;
    const uint32_t r = rows_project_w_[0] ? kernels::dflash::kSeqsRows : rows_project_[0] ? kernels::dflash::kM : 0;
    return rows_project_[1] ? 2 * kernels::dflash::kSeqsRows : r;
  }
  static constexpr uint32_t kEvery = 2;   // a Batched's group: the lists over every session
  // the split draft's head-card rows (probes: its lists built again with timestamps)
  const DFlashHeadSide& head_side() const { return hs_; }

  const model::DFlashDesc& desc() const { return w_.desc; }
  const loader::DFlashWeights& weights() const { return w_; }
  DFlashBuffers& buffers() { return b_; }
  const CapturedStep& project_step() const { return project_; }
  const CapturedStep* draft_step() const { return draft_.get(); }
  // The projection's last replay arguments (tests): its first position and its row count - the selected session's.
  uint32_t projected_pos() const { return ses().ctl()->proj_pos; }
  uint32_t projected_n() const { return ses().ctl()->proj_n; }

  // --- TapDrafter ---
  uint32_t max_k() const override { return max_k_; }
  bool wide_block() const override { return w_.desc.dspine(); }
  const l0::Mem* tree_scratch() const override { return b_.ds_tree.get(); }
  PairView slot_pairs(uint32_t slot) override { return b_.pairs.view(slot); }
  const std::vector<uint32_t>& tap_layers() const override { return w_.desc.taps; }
  l0::Mem& taps() override { return *ses().taps; }
  uint32_t window() const override;
  l0::CmdList& projection(uint32_t pos, uint32_t n) override;
  l0::CmdList& projection_none() override;
  void reset(l0::CmdList& imm) override;
  size_t bytes() const override { return w_.bytes + b_.bytes(); }
  // the ring in a snapshot - ring_k's bytes then ring_v's, as the device holds them (every layer, every
  // slot): 41,943,040 B for Qwen3.8's drafter. The key: FNV-1a over the descriptor's shapes, the format and the
  // hidden / final norm weights' bytes (read once at construction).
  size_t ring_bytes() const override { return b_.ring_k.size() + b_.ring_v.size(); }   // every session's size
  void save_ring(l0::CmdList& imm, void* host) const override;
  void load_ring(l0::CmdList& imm, const void* host) override;
  uint64_t key() const override { return key_; }

 private:
  // a batched list: group g's (0, 1, or kEvery: every session's block, the one pass over both groups) at its rows and
  // blocks, its draft list (split: the layers') and the split draft's head list
  struct Batched {
    uint32_t group = 0;
    SeqsList shape;
    std::unique_ptr<CapturedStep> draft, head;
  };
  std::vector<Batched> batched_;   // each group's ascending by rows
  // the table of batched_ (dflash_rows.h's draft_table at this drafter's sessions and scratch) and each of its lists'
  // Batched
  DraftTable table_;
  std::vector<const Batched*> table_batched_;
  void bind_table(DraftSplit split);
  // the passes of `runs` by the table (a run's block is its k + 1 rows), and the pass that alone takes them all
  std::vector<DraftPass> passes(const std::vector<DraftRun>& runs) const;
  std::optional<DraftPass> one_pass(const std::vector<DraftRun>& runs) const;
  // a pass's row table (DFlashBuffers::seqs) written: its blocks of `runs`, or with `none` no block; its list
  const Batched& rows_table(const DraftPass& p, const std::vector<DraftRun>& runs,
                            std::function_ref<SlotAt(uint32_t)> at, bool none = false);
  void check_rows(const std::vector<DraftRun>& runs);   // each run drafted its k
  // A drafter of one session: a pass is its own draft list(s), the row taps are its taps, the rows projection its own
  // list - the host's words of both in its control block (K 0: no draft written, no row stored).
  bool one_request() const { return sessions() == 1 && w_.desc.v2(); }
  void one_run(const std::vector<DraftRun>& runs) const;   // refuses what is not one run of session 0
  loader::DFlashWeights w_;
  DFlashBuffers b_;
  uint32_t max_k_;
  uint64_t key_ = 0;
  CapturedStep project_;
  std::unique_ptr<CapturedStep> draft_;
  // the split form: the head card's rows and its list, the vocabulary halves' two hand-offs (x, then card 0's 16)
  std::vector<std::unique_ptr<l0::Mem>> head_mem_;
  // beside an Engine: the Controls its batched lists (one slot: behind_) write the drafts into, a slot each, in host
  // memory (the slots' own are shared memory, which a list waiting on the card must not name while the host writes it);
  // the drafts reach the slots' own from the readbacks
  std::unique_ptr<l0::Mem> seqs_control_;
  // beside an Engine of one request: its draft list over such a Control, for the draft that waits behind a verify
  std::unique_ptr<CapturedStep> behind_;
  DFlashHeadSide hs_;
  // the batched split draft's hand-offs: [0] the first group's and the lists' over every session, [1] the second
  // group's - its own x, candidates, row tables and event, so both groups' pairs run together
  std::array<DFlashHeadSide, 2> sides_;
  std::array<std::unique_ptr<l0::SyncEvent>, 2> rows_ready_;
  std::unique_ptr<l0::SyncEvent> x_ready_, c_ready_;
  std::unique_ptr<CapturedStep> head_;
  std::vector<CapturedStep> heads_;   // the further sessions' head lists
  Engine* engine_ = nullptr;
  // the selected session, the further sessions' projection lists and the further slots' draft lists (split: their
  // layers' lists).
  uint32_t cur_ = 0;
  std::vector<CapturedStep> projects_;
  std::vector<CapturedStep> drafts_;
  // past kSeqs sessions (8 requests on one card or two) the batched lists bind two groups: sessions 0 .. group1_ - 1 and
  // group1_ .. sessions() - 1 (group1_ 0: one group)
  uint32_t group1_ = 0;
  // the rows of group g's batched lists: kM, and for the int4 drafter (its scratch's draft_rows) kSeqsRowsHalf and
  // kSeqsRows; kEvery's every_list_rows
  std::vector<uint32_t> list_rows(uint32_t g) const;
  uint32_t group_slots(uint32_t g) const;   // group g's sessions (kEvery: every one)
  // the batched lists over the sessions' Controls `ctrls` (session s at s): the groups past kSeqs sessions, each
  // group's lists and kEvery's - attach (one card's Engine) and attach_rows
  void build_groups(l0::Context& ctx, const DFlashTarget& target, const std::vector<const void*>& ctrls);
  // the rows projection (several slots): one list over every session (past kSeqs its eight-ring store), at kM rows
  // and at kSeqsRows (seqs_rows' forms); past kSeqsWide sessions a list a half ([1]: sessions 8 ..)
  std::array<std::unique_ptr<CapturedStep>, 2> rows_project_, rows_project_w_;
  // the rows projection's lists for commits that end inside `most`'s rows: each half's (none: no row there) with the
  // rows its table is laid out at
  struct ProjList {
    CapturedStep* step = nullptr;
    uint32_t rows = 0;
  };
  std::array<ProjList, 2> proj_lists(const std::vector<RowsCommit>& most) const;
  // builds them on `ctx` (the drafter's buffers' card) once the groups are known: add_sessions (one card's Engine),
  // attach_rows and attach_split_rows (Qwen4-35B-A3B's requests)
  void build_rows_projection(l0::Context& ctx);
  DFlashBuffers::Session ses() const { return const_cast<DFlashBuffers&>(b_).session(cur_); }
};

}  // namespace runtime::dflash
