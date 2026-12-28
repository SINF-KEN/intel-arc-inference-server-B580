#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <vector>

#include "kernels/dflash_dims.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/dflash_loader.h"
#include "runtime/capture.h"
#include "runtime/dflash/dflash_buffers.h"
#include "runtime/dflash/dflash_capture.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/request_sets.h"
#include "runtime/side_thread.h"
#include "runtime/tap_drafter.h"
#include "runtime/tp_engine.h"

// the DFlash drafter split over the two cards of `--parallel tp`, behind
// runtime::TpTapDrafter - runtime::TpEngine's side of it is there. Each card holds its half (loader::load_drafter's
// tp_rank: its 16 q / 4 kv heads of every layer's attention and their ring, its half of every MLP, its vocabulary half
// of the candidate head; fc, the norms, the convolutions and the selector whole) and three lists over it:
//   draft   the block over its half (build_dflash_draft_tp: ten all-reduces with the other card, through the target's
//           crossing), its top 16 candidates a row with their global ids and exact scores (shared memory);
//   tail    the selector over the merged 16 (build_dflash_tail) - drafts into the card's own Control;
//   project the committed rows' taps into its half of the ring (build_dflash_project at the card's shapes); beside
//           several slots (the int4 drafter) also every slot's committed rows of a row step straight from the row
//           lists' taps, one launch a layer (build_dflash_project_rows at kSeqsRows).
// merge(): per draft row the two halves' 16 into the best 16 by exact score, ties to the lower id - the one-card
// re-rank's order over the union of both halves' candidates (which holds every candidate one card's top 80 holds).
//
// Lifetime: load both halves (loader::load_drafter(ctx_r, path, card r's model, format, ..., tp_rank r)) ->
// TpDFlashDrafter d(ctxs, halves, max_len, max_k) -> runtime::TpEngine e(..., &d) -> d.attach(e). It must outlive e.
// Beside the engine's sequence slots (add_sessions, TpTapDrafter's): each session's draft, tail and projection lists on
// both halves, bound to its slot's Control and its own ring; and with `seqs` > 1 slots (the int4 DFlash 2 drafter) the
// batched draft and its tail on each half - every slot's block of up to 8 rows packed into one 16- or 32-row list
// (past four slots one such list pair for each of two groups of slots, run one after the other, and where the build
// holds the DPAS part over eight rings a 32-row pair over every slot: runtime/draft_pass.h says which a pass takes;
// past eight slots the pairs and the projection of the committed rows are recorded over the slots a round has, whichever
// they are, and kept: runtime/request_sets.h)
// (build_dflash_draft_tp_seqs, its all-reduces on the target's 32-row landing; runtime/dflash/dflash_rows.h), the
// merge of both halves' candidates of every row, the selector over them (build_dflash_tail_seqs).
namespace runtime::dflash {

class TpDFlashDrafter final : public TpTapDrafter {
 public:
  // `seqs`: the engine's sequence slots (the batched draft's scratch at four blocks beside several).
  TpDFlashDrafter(std::array<l0::Context*, 2> ctx, std::array<loader::DFlashWeights, 2> halves, uint32_t max_len,
                  uint32_t max_k, const CaptureOptions& opt = {}, uint32_t seqs = 1);
  // Captures each card's draft and tail lists against the engine's card (its target, Control and crossing). Once.
  void attach(TpEngine& e);

  TapSink& card(uint32_t r) override;
  bool project_wide(uint32_t r, prefill::Context& cx, prefill::KernelCache& kc, PrefillScratch& s, const void* taps,
                    uint32_t pos, uint32_t n) override;
  std::array<l0::CmdList*, 2> draft_lists(uint32_t k, float temperature, uint64_t seed) override;
  std::array<l0::CmdList*, 2> merge() override;
  const DFlashDraftOut& readback() const override;
  PairView slot_pairs(uint32_t slot) override { return half_[0]->b.pairs.view(slot); }
  bool samples() const override { return true; }   // DFlash 2 and DSpine (the TP lists are built for them)
  size_t ring_bytes() const override;
  void save_ring(std::array<l0::CmdList*, 2> lists, void* host) const override;
  void load_ring(std::array<l0::CmdList*, 2> lists, const void* host) override;
  uint64_t key() const override { return key_; }
  void add_sessions(uint32_t n) override;
  void select(uint32_t slot) override;
  // one request: its session's own taps, projection, draft and tail lists in the batched forms' place
  l0::Mem& rows_taps(uint32_t r) override { return one_request() ? half_.at(r)->b.taps : *half_.at(r)->b.rows_taps; }
  // the rows projection on each half (the int4 drafter beside several slots: its kSeqsRows list over every session, or
  // past eight slots over the slots that commit, up to eight a list)
  uint32_t rows_projection_rows() const override {
    if (one_request()) return kernels::dflash::kM;
    return half_[0]->rows_project || proj_sets_ ? kernels::dflash::kSeqsRows : 0;
  }
  std::vector<std::array<l0::CmdList*, 2>> rows_projection(const std::vector<TapDrafter::RowsCommit>& commits) override {
    std::vector<std::array<l0::CmdList*, 2>> lists = rows_projection_lists(commits);
    rows_projection_fill(commits, commits);
    return lists;
  }
  std::vector<std::array<l0::CmdList*, 2>> rows_projection_lists(
      const std::vector<TapDrafter::RowsCommit>& most) override;
  void rows_projection_fill(const std::vector<TapDrafter::RowsCommit>& most,
                            const std::vector<TapDrafter::RowsCommit>& commits) override;
  bool batched() const override { return one_request() || seqs_sets_ || half_[0]->seqs_draft[1] != nullptr; }
  uint32_t seqs_group(uint32_t slot, uint32_t pass) const override {
    return seqs_sets_ ? pass : group1_ && slot >= group1_;
  }
  std::array<uint32_t, 3> lists_of(const std::vector<TapDrafter::DraftRun>& runs) const override;
  std::vector<std::vector<uint32_t>> passes_of(const std::vector<TapDrafter::DraftRun>& runs) const override;
  uint32_t one_pass_requests() const override { return one_request() ? 1 : draft_pass_holds(table_); }
  const DraftTable& pass_table() const { return table_; }
  std::array<l0::CmdList*, 2> draft_seqs(const std::vector<SeqsRun>& runs, uint32_t pass) override {
    const std::array<l0::CmdList*, 2> lists = seqs_lists(runs, pass);
    seqs_fill(runs, pass, false);
    return lists;
  }
  std::array<l0::CmdList*, 2> seqs_lists(const std::vector<SeqsRun>& runs, uint32_t pass) override;
  void seqs_fill(const std::vector<SeqsRun>& runs, uint32_t pass, bool none) override;
  std::array<l0::CmdList*, 2> merge_seqs(uint32_t g) override;

  // Tests and probes.
  // Past eight slots: the lists recorded over a set of slots so far (a draft list and its tail are one), and the host
  // time that took, ms.
  struct Recorded {
    uint32_t draft = 0, projection = 0;
    double ms = 0;
  };
  const Recorded& recorded() const { return recorded_; }
  // The lists over every request (kEveryList) are built; with `on` false the passes go without them, a pass a group as
  // in a build that holds no such lists. Each request's drafts are the same.
  // Past eight slots the list over sixteen requests' blocks too (has_most_list), which `most` false leaves out alone.
  bool has_every_list() const { return every_; }
  bool has_most_list() const { return most_; }
  void take_every_list(bool on, bool most = true);
  const loader::DFlashWeights& weights(uint32_t r) const { return half_.at(r)->w; }
  DFlashBuffers& buffers(uint32_t r) { return half_.at(r)->b; }
  const CapturedStep& draft_step(uint32_t r) const { return *half_.at(r)->draft.at(0); }
  const CapturedStep& tail_step(uint32_t r) const { return *half_.at(r)->tail.at(0); }
  const CapturedStep& project_step(uint32_t r) const { return *half_.at(r)->project.at(0); }
  // one session: each card's draft and projection lists captured again against `e`, with prof[r]'s / project[r]'s
  // per-launch events on card r (nullptr: none, the production list)
  void recapture_draft(TpEngine& e, std::array<ProfileEvents*, 2> prof, std::array<ProfileEvents*, 2> project = {});

 private:
  struct Half final : TapSink {
    Half(l0::Context& c, loader::DFlashWeights w, uint32_t max_len, uint32_t max_k, const CaptureOptions& opt,
         uint32_t seqs);
    uint32_t max_k() const override { return k_max; }
    bool wide_block() const override { return w.desc.dspine(); }
    const std::vector<uint32_t>& tap_layers() const override { return w.desc.taps; }
    l0::Mem& taps() override { return *b.session(cur).taps; }
    uint32_t window() const override;
    l0::CmdList& projection(uint32_t pos, uint32_t n) override;
    l0::CmdList& projection_none() override;
    // one session: the whole drafter half; several: the selected session's ring, taps and control
    void reset(l0::CmdList& imm) override {
      if (b.sessions.empty())
        b.zero(imm);
      else
        b.zero_session(imm, cur);
    }
    size_t bytes() const override { return w.bytes + b.bytes(); }
    size_t ring_bytes() const override { return b.ring_k.size() + b.ring_v.size(); }
    void save_ring(l0::CmdList& imm, void* host) const override;
    void load_ring(l0::CmdList& imm, const void* host) override;
    uint64_t key() const override { return 0; }   // the pair's (TpDFlashDrafter::key)

    l0::Context& ctx;
    loader::DFlashWeights w;
    DFlashBuffers b;
    uint32_t k_max;
    // per session: its projection, draft and tail lists, and the selected session
    std::vector<std::unique_ptr<CapturedStep>> project, draft, tail;
    // the batched draft and its tail (several slots) at kSeqsRowsHalf and kSeqsRows rows, entry 2 g + i: group g's
    // (past four slots two groups, TpDFlashDrafter::seqs_group) at its i-th rows
    // and at kEveryList the 32-row lists over every request (eight blocks), where built
    std::array<std::unique_ptr<CapturedStep>, 5> seqs_draft, seqs_tail;
    std::unique_ptr<CapturedStep> rows_project;            // the rows projection (several slots, the int4 drafter)
    // past eight slots the lists of seqs_sets_ and proj_sets_, a set's at its entry
    std::vector<std::unique_ptr<CapturedStep>> set_draft, set_tail, set_project;
    std::vector<const void*> controls;                     // ... and every slot's Control on this card
    uint32_t cur = 0;
    mutable l0::CmdList imm;
  };
  std::array<std::unique_ptr<Half>, 2> half_;
  // the batched lists as the draft pass's table (runtime/draft_pass.h), in seqs_draft's order (entry 2 g + i, then
  // kEveryList), and the one pass of `runs` by it
  static constexpr uint32_t kEveryList = 4;
  DraftTable table_;
  DraftPass seqs_pass(const std::vector<SeqsRun>& runs) const;
  bool one_request() const { return half_[0]->project.size() == 1 && half_[0]->w.desc.v2(); }
  std::array<uint32_t, 2> seqs_rows_{};   // the rows of each group's last batched draft's list (seqs_lists; merge_seqs)
  std::array<uint32_t, 2> seqs_list_{};   // ... and its entry of seqs_draft / seqs_tail
  // whether group `g`'s last list has the host's second row table and candidates (build_dflash_draft_tp_seqs' image)
  bool second_image(uint32_t g) const { return seqs_sets_ ? g != 0 : table_.lists[seqs_list_[g]].first != 0; }
  // The runs of each group's last batched draft and each one's first row (seqs_fill); a pass over both groups is kept
  // by its first run's group, as seqs_rows_.
  struct Drafting {
    SeqsRun run;
    uint32_t row0;
  };
  std::array<std::vector<Drafting>, 2> drafting_;
  // Group `g`'s walks over the merged candidates on the host (`second`: the second group's list's), into the runs'
  // readbacks; false: the tails make them (no scores here, DFlashBuffers::pairs).
  bool walk(uint32_t g, bool second);
  // Past eight slots: the sets of slots the batched lists and the rows projections are recorded over. A round runs at
  // most two of each, image 0's first (build_dflash_draft_tp_seqs); kSetsKept of each are kept, so no list still running
  // is recorded over.
  static constexpr uint32_t kSetsKept = 64;
  std::optional<RequestSets> seqs_sets_, proj_sets_;
  std::array<size_t, 2> seqs_at_{}, proj_at_{};   // the entry of each pass (seqs_lists) and projection (its lists) last given
  std::unique_ptr<SideThread> side_;
  TpEngine* engine_ = nullptr;
  Recorded recorded_;
  size_t draft_set(uint32_t rows, std::span<const uint32_t> slots, uint32_t image);
  size_t project_set(std::span<const uint32_t> slots, uint32_t image);
  // the slots of `most` by projection: one of up to eight slots, or the slots below eight and the others
  std::array<std::vector<uint32_t>, 2> project_slots(const std::vector<TapDrafter::RowsCommit>& most) const;
  bool every_ = false;       // the build holds the lists over eight requests' blocks
  bool most_ = false;        // and, past eight slots, the list over sixteen's (attach)
  uint32_t group1_ = 0;      // past four slots the second group's first slot (the batched lists bind four blocks)
  // One row's merge of both halves' top kTopK (merge, merge_seqs: `second` group's): their candidates' best kTopK by
  // exact score into both halves' cand / unary row j.
  void merge_row(uint32_t j, bool second = false);
  CaptureOptions opt_;
  uint64_t key_ = 0;
};

}  // namespace runtime::dflash
