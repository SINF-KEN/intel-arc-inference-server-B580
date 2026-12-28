#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "model/muse15.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/muse/muse_engine.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prompt_media.h"
#include "runtime/side_thread.h"

// Two-card Tensor Parallel (`--parallel tp`) engine for Muse Glimmer 1.5 (meta-models/Muse-Glimmer-1.5-30B-INT4):
//   - Column-parallel Q|K|V|G (16 q / 1 kv head/card), Gate|Up (9984 inter/card) and lm_head (101,024 rows/card);
//     row-parallel OProj (K=2048/card) and Down (K=9984/card); replicated embed_tokens, sandwich norms and RoPE.
//   - Decode / verify (M in {1, 2, 4, 8, 16}): fused P2P mailbox all-reduce inside muse_post_a_tp (tp_mail.h) before
//     every sandwich post-norm so both cards hold bit-identical residuals; vocab-sharded tp_argmax merged on host.
//   - Prompt pass (prefill): 2 chunks in flight over dual per-card lanes with BCS copy-engine P2P DMA + SyncEventPool
//     events hiding o_proj / down_proj transfers behind the paired chunk's compute, plus prefix-cache hooks.
//   - DFlash 2 drafter: TP-sharded 5-layer body (Q=16, KV=4, inter=9984/card) with parallel bf16-packed P2P mailbox
//     all-reduce and GPU top-16 merge -> df_select in one submit.
namespace runtime::muse {

class MuseTpEngine {
 public:
  static constexpr uint32_t kPfC = kPrefillChunk;
  static constexpr uint32_t kBlock = runtime::muse::kBlock;
  using RowRun = MuseEngine::RowRun;
  using BlockHook = MuseEngine::BlockHook;

  // `card1` must be a view of `card0`'s Level Zero context with symmetric P2P access. `max_len`, `pool_pages`
  // and `pool_base`: MuseEngine's; each card's pool holds its heads of the same pages.
  MuseTpEngine(l0::Context& card0, l0::Context& card1, const std::string& snapshot, uint32_t max_len,
               bool taps = false, bool pf_w4a8 = false, bool deterministic = false, uint32_t max_num_seqs = 1,
               uint32_t pool_pages = 0, uint32_t pool_base = 0, uint32_t timeout_ms = 30000,
               uint32_t prefill_timeout_ms = 120000);
  ~MuseTpEngine();

  void select_slot(uint32_t slot);
  uint32_t slots() const { return lead().slots(); }
  // Whether request `slot` has no valid state: a call it was in failed on one card, or its prompt pass stopped part way.
  // The cards are well; its reset() or load_state() starts it again.
  bool state_lost(uint32_t slot) const { return lost_.at(slot); }
  uint32_t active_slot() const { return lead().active_slot(); }
  uint32_t position_of(uint32_t slot) const { return lead().position_of(slot); }

  // The pool of the global layers' pages (MuseEngine's), the same pages taken on both cards.
  uint32_t kv_pool_pages() const { return lead().kv_pool_pages(); }
  uint32_t pages_free() const { return lead().pages_free(); }
  uint32_t pages_held(uint32_t slot) const { return lead().pages_held(slot); }
  bool take_pages(uint32_t slot, uint32_t upto);
  void keep_pages(uint32_t upto) {   // MuseEngine::keep_pages on both cards
    draft_end();
    for (auto& e : cards_) e->keep_pages(upto);
  }
  bool share_page(uint32_t slot, uint32_t index, uint32_t from);
  bool borrow_pages();
  bool give_back_pages();
  uint32_t pages_borrowed() const { return lead().pages_borrowed(); }
  uint32_t kv_pool_ceiling() const { return lead().kv_pool_ceiling(); }
  uint32_t pages_in_last(uint32_t slot) const { return lead().pages_in_last(slot); }
  size_t lent_copy_bytes() const { return lead().lent_copy_bytes(); }

  std::vector<uint32_t> verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out = nullptr);
  uint32_t max_rows() const { return lead().max_rows(); }
  bool takes_trees(uint32_t rows) const { return lead().takes_trees(rows); }
  using CommitRun = MuseEngine::CommitRun;
  void commit_rows(const std::vector<CommitRun>& runs);
  void commit_slot(uint32_t slot, uint32_t keep_n, uint32_t row_off = 0) { commit_rows({{slot, keep_n, row_off}}); }

  uint32_t step(uint32_t id, uint32_t pos);
  uint32_t prefill(const std::vector<uint32_t>& ids, double* seconds = nullptr,
                   std::map<std::string, double>* profile = nullptr, uint32_t chunk_rows = 0,
                   bool one_walk = false, uint32_t reach = 0, uint32_t snap = 0, const PromptWalk* over = nullptr);
  // MuseEngine::prefill_runs on both cards, two chunks in flight as prefill()'s.
  using PromptRun = MuseEngine::PromptRun;
  void prefill_runs(std::span<const PromptRun> runs);
  // a call's rows over both chunks in flight
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) { return MuseEngine::call_rules(slots, rows); }
  uint32_t prefill_head(uint32_t slot);
  std::vector<uint32_t> generate(uint32_t n, double* seconds = nullptr);
  void profile_step(std::map<std::string, double>& profile);
  void verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);

  void attach_drafter(const std::string& draft_snapshot);
  bool has_drafter() const { return lead().has_drafter(); }
  const MuseDFlash* drafter() const { return lead().drafter(); }
  uint64_t drafter_key() const { return lead().drafter_key(); }

  const dflash::DFlashDraftOut& propose(uint32_t anchor, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  using DraftRun = MuseEngine::DraftRun;
  void draft_rows(const std::vector<DraftRun>& runs);
  uint32_t draft_pass_rows(const std::vector<uint32_t>& ks) const { return lead().draft_pass_rows(ks); }
  static bool draft_one_launch() { return MuseEngine::draft_one_launch(); }
  // MuseEngine::draft_behind on both cards, one gate for the pair.
  bool draft_behind(const std::vector<DraftRun>& runs);
  bool draft_shut() const { return held_.at == HeldDraft::At::Shut; }
  void draft_go(const std::vector<DraftRun>& runs) { release_draft(runs, false); }
  void draft_drop() {
    release_draft(held_runs_, true);
    draft_end();
  }
  void draft_end();
  void recommit(uint32_t slot, uint32_t fewer);
  // MuseEngine's; card 0 holds the drafter's selector
  dflash::PairView draft_pairs() const { return cards_[0]->draft_pairs(); }
  dflash::PairView slot_pairs(uint32_t slot) const { return cards_[0]->slot_pairs(slot); }
  const dflash::DFlashDraftOut& slot_draft(uint32_t slot) const { return cards_[0]->slot_draft(slot); }
  void verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);
  std::vector<uint32_t> verify_spec_greedy(const std::vector<uint32_t>& ids);
  void commit_spec(uint32_t keep_n);

  void reset();
  void set_media(std::shared_ptr<const PromptMedia> m);
  // Each card's bound for the l0 pass's bf16 weight copies (MuseEngine::set_weight_cache_budget).
  void set_weight_cache_budget(size_t card0, size_t card1) {
    cards_[0]->set_weight_cache_budget(card0);
    cards_[1]->set_weight_cache_budget(card1);
  }
  // Every device byte card `r`'s engine allocated, and its weight copies' share of them.
  size_t device_bytes(uint32_t r) const { return cards_.at(r)->device_bytes(); }
  size_t weight_copy_bytes(uint32_t r) const { return cards_.at(r)->weight_copy_bytes(); }
  void set_deterministic(bool on);
  bool deterministic() const { return lead().deterministic(); }
  bool pf_w4a8() const { return lead().pf_w4a8(); }
  bool restore_grid_on() const { return lead().restore_grid_on(); }
  bool is_tp() const { return true; }
  uint32_t position() const { return lead().position(); }
  uint32_t max_len() const { return lead().max_len(); }

  // A mid-prompt hook may throw (a cancelled request): prefill() rethrows once both cards are idle, and the request is
  // refused until its reset() or load_state().
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(void* host);
  void snap_view(bool on) { lead().snap_view(on); }   // MuseEngine's
  void load_state(const void* host, uint32_t pos);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  void load_kv(uint32_t begin, uint32_t end, const void* host);
  // Between snap_beside(true) and snap_beside(false) save_state and save_kv return with their device-to-host copies
  // still running on the copy engine, beside whatever the engine is asked to run next; snap_beside_wait() waits for
  // them, snap_beside_done() asks whether they ended. The caller waits before it changes the request they read; before
  // the request's next prompt call or step, which rewrites its state and no saved K/V row, for the state's alone
  // (snap_state_wait).
  void snap_beside(bool on) { snap_beside_ = on; }
  void snap_beside_wait();
  void snap_state_wait();
  bool snap_beside_done();

  std::vector<float> logits();
  void read_logits(std::span<float> dst);
  // MuseEngine's; a row's candidates are both cards' kTopLogits side by side (top_width() 2 x kTopLogits).
  static constexpr uint32_t kTopLogits = MuseEngine::kTopLogits;
  uint32_t top_width() const { return lead().top_width() && cards_[1]->top_width() ? 2 * kTopLogits : 0; }
  void rows_top(bool on);
  void read_rows(uint32_t r0, uint32_t n, float* dst);
  bool read_top_rows(uint32_t r0, uint32_t n, uint32_t* ids, float* logits);
  std::vector<uint16_t> taps();

  const model::Muse15Desc& desc() const { return lead().desc(); }
  uint32_t head_id() const { return lead().head_id(); }
  size_t weight_bytes() const { return lead().weight_bytes(); }
  size_t vision_skipped() const { return vision_skipped_; }
  double load_seconds() const { return load_seconds_; }
  const std::string& load_profile() const { return load_profile_; }

  // Diagnostics & testing helpers.
  MuseEngine& card(uint32_t r) { return *cards_.at(r); }
  const MuseEngine& card(uint32_t r) const { return *cards_.at(r); }
  // Failures on demand, for tests: the next call's list of a card left out (its crossings wait out their bound on the
  // other card), or refused at its submit; the prompt walk throwing before it records its `parts`-th part (a card's
  // share of a unit; an odd count stops between two units, an even one after card 0's part of a unit) or, with
  // `in_part`, inside that part after its waits for the other card's rows, where a kernel binary missing at its first
  // use throws; other wait bounds. And whether the prompt pass's lists are idle.
  void drop_next(uint32_t card_idx) { drop_ = int(card_idx); }
  void refuse_next(uint32_t card_idx) { refuse_ = int(card_idx); }
  void throw_in_walk(uint32_t parts, bool in_part = false) { walk_throw_ = parts, walk_throw_in_part_ = in_part; }
  bool prompt_lists_idle() const {
    bool idle = true;
    for (uint32_t r = 0; r < 2; ++r)
      for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), kv_copy_[r].get()})
        if (l) idle = l->host_synchronize(0) && idle;
    return idle;
  }
  void set_timeouts_ms(uint32_t step_ms, uint32_t prefill_ms) {
    timeout_ns_ = uint64_t(step_ms) * 1000000ull;
    prefill_timeout_ns_ = uint64_t(prefill_ms) * 1000000ull;
  }
  void poison_scratch();
  void read_persistent_state(std::vector<uint8_t>& out);

 private:
  MuseEngine& lead() { return *cards_[0]; }
  const MuseEngine& lead() const { return *cards_[0]; }
  void run_step(std::array<l0::CmdList*, 2> lists, uint32_t M, const char* what);   // a step's lists of M rows (MuseEngine::step_lists)
  void run_lists(std::array<l0::CmdList*, 2> lists, const char* what);
  // each card's closed lists, in order, as one submission; with tap_rows the drafter's projection of that many rows
  // behind it (MuseDFlash::project_step)
  void run_lists(std::array<std::vector<ze_command_list_handle_t>, 2> lists, const char* what,
                 uint32_t tap_rows = 0);
  void commit_drafter(const std::vector<CommitRun>& runs);   // each card's MuseEngine::store_kept
  // the draft behind a row step (MuseEngine's members of these names), submitted by run_lists behind that step's lists
  void submit_behind();
  void release_draft(const std::vector<DraftRun>& runs, bool empty);
  HeldDraft held_;
  std::vector<DraftRun> held_runs_;
  std::vector<MuseDFlash::SlotRows> held_most_, held_kept_;
  bool held_trees_ = false;
  std::unique_ptr<l0::Gate> gate_;
  void check_crossings(const char* what);
  // A call failed with the crossings' state unknown: its requests (call_slots_; the selected one without any) lose
  // their state, and the crossings restart before the next call. The other requests' buffers were not written.
  void call_failed();
  [[noreturn]] void fail(const std::string& what);
  // `slot`'s drafter rings emptied where a prompt call from `base` leaves rows out of them, for a drafter that goes on at `to`
  void empty_ring(uint32_t slot, uint32_t base, uint32_t to);
  // MuseEngine::need_pages on both cards.
  void need_pages(uint32_t slot, uint32_t upto, uint32_t from, const char* what);
  // Throws when request `slot`'s state is not valid (lost_).
  void need_state(uint32_t slot) const;
  // After a failed crossing: waits for every list of the failed call, then both cards' crossings start from zero. Every
  // request's buffers stay as they are.
  void restart_crossings();
  using PassRun = MuseEngine::PassRun;
  // A chunk of a prompt pass: its rows are ids [off, off + C) of the call's
  struct ChunkPlan {
    uint32_t off = 0, C = 0;
    std::vector<PassRun> runs;
    bool hook_after = false;
  };
  // Returns the chunks that ran: every one, unless `over` stopped the walk.
  uint32_t run_pass(std::span<const uint32_t> ids, const std::vector<ChunkPlan>& chunks, uint32_t head_end, double* seconds,
                    std::map<std::string, double>* profile, const PromptWalk* over = nullptr);
  uint32_t take_head(uint32_t end);
  struct PassHead {
    uint32_t slot, lane, row, end;
    std::optional<uint32_t> id;   // a pass of one request made it
  };
  std::vector<PassHead> pass_heads_;   // prefill_runs' ending runs
  void project_prefill_both(std::span<const PassRun> runs, uint32_t lane);
  void invoke_mid_hook(uint32_t hook_pos, const PromptWalk* over);
  void read_verify_logits_merged(uint32_t rows, std::vector<float>& dst);

  std::array<std::unique_ptr<MuseEngine>, 2> cards_;
  uint64_t timeout_ns_, prefill_timeout_ns_;
  SideThread side_;
  bool broken_ = false;   // a call failed or left lists running: no list runs before restart_crossings()
  std::array<bool, 2> pending_{};   // a card's list submitted with its fence not yet waited out
  int drop_ = -1, refuse_ = -1;
  uint32_t walk_throw_ = 0;
  bool walk_throw_in_part_ = false;
  // The requests whose state is not valid until their own reset() or load_state(): those of a call that failed, the
  // one whose prompt pass stopped part way.
  std::vector<bool> lost_;
  std::vector<uint32_t> call_slots_;   // the requests of a call over several (verify_rows, commit_rows)
  BlockHook block_hook_;
  bool in_mid_hook_ = false;
  bool snap_beside_ = false;
  uint32_t mid_hook_pos_ = 0;
  size_t vision_skipped_ = 0;
  double load_seconds_ = 0.0;
  std::string load_profile_;

  // Persistent TP prefill async compute/copy lists, cross-device event pool, and host staging.
  std::array<std::unique_ptr<l0::CmdList>, 2> compute_, copy_, kv_copy_;
  std::array<l0::CmdList*, 2> copy_lists();   // kv_copy_, made on first use
  // the state's copies under snap_beside, made on first use: the next call waits for them, not for the K/V rows' (kv_copy_)
  std::array<std::unique_ptr<l0::CmdList>, 2> state_copy_;
  std::array<l0::CmdList*, 2> load_lists();   // each card's MuseEngine::load_list
  std::unique_ptr<l0::SyncEventPool> chunk_events_;
  std::array<std::unique_ptr<l0::Mem>, 2> pf_ids_host_, pf_ctrl_host_;
};

}  // namespace runtime::muse
