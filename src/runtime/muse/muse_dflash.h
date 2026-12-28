#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "model/dflash.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/dflash/pair_scores.h"
#include "runtime/muse/muse_sizes.h"

// Muse Glimmer 1.5's DFlash 2 drafter on one card (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant):
//   - 5 sliding-window (2,048) non-causal layers, hidden 6656, 32 q / 8 kv heads x 128, inter 19968, eps 1e-5,
//     RoPE theta 500000 (inv_freq), grouped 2-tap convolutions (group 16), selector rank 256 / top-16, block 16
//     (anchor + up to 15 drafts, mask_token_id 201818), 5 target residual taps [1, 13, 25, 37, 49].
//   - 36 fractional_q4 g256 linears (W4A16, XMX DPAS via muse_sm_fq4) + 11 bf16 conv/selector projections (XMX DPAS
//     via muse_sm_bf16). Shares MuseEngine's fractional_q4 embed_tokens (raw, no embed_norm) and lm_head (raw dots,
//     output_multiplier 1.0, no softcapping).
namespace runtime::muse {

class MuseDFlash {
 public:
  struct TargetView {
    void* ctrl = nullptr;
    const void* emb_codes = nullptr;
    const void* emb_scale = nullptr;
    const void* emb_offset = nullptr;
    const void* head_codes = nullptr;
    const void* head_scale = nullptr;
    const void* head_offset = nullptr;
    uint32_t head_K = 0;
    uint32_t head_N = 0;
    uint32_t tp_rank = 0;
    uint32_t tp_world = 1;
    void* ctrl_in_host = nullptr;    // TP=2 pinned host Control mirror (copied into ctrl inside draft list)
    void* tp_state = nullptr;        // TP=2 target crossing status words (device)
    void* tp_state_host = nullptr;   // TP=2 target crossing status mirror (host)
    size_t tp_state_bytes = 0;
    // Host-side copy of the mask token's dequantized raw embedding row (fp32 [hidden]).
    std::vector<float> mask_row;
    // pairs() below: the draft lists also bring the selector's projection to the host, which keeps its codebooks
    // (207 MB of host memory)
    bool pairs = false;
  };

  MuseDFlash(l0::Context& ctx, l0::Queue& q, l0::CmdList& imm, const std::string& draft_snapshot,
             const TargetView& target, uint32_t seqs = 1);

  void select_slot(uint32_t slot);
  uint32_t slots() const { return seqs_; }

  // Runs one captured M=16 draft pass at position `pos` with anchor token `anchor`, proposing `k` (1..15) drafts.
  // Writes drafts into ctrl->wide_cur[1..k] (and ctrl->cur_token[1..min(k, 7)]) and returns the host-visible readback.
  const dflash::DFlashDraftOut& draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature = 0.0f,
                                      uint64_t seed = 0);

  // The tapped rows [0, rows) of the step just submitted through fc, the norm and the layers' k||v, submitted behind it
  // and not waited for: the card does them while the host checks the step's rows, and commit() only stores the kept ones.
  void project_step(uint32_t rows);

  // Kept rows of a step: its rows [row_off, row_off + n) into `slot`'s rings at [pos, pos + n). A request whose kept
  struct SlotRows {
    uint32_t slot = 0, pos = 0, n = 0, row_off = 0;
  };
  // Stores the kept rows of project_step()'s step, every request's in one submission that is not waited for: the
  // queue's next list runs after it. commit_wait() returns once it has run, for a copy of the rings by another list.
  void commit(const std::vector<SlotRows>& rows);
  // Those rows as project_step() leaves them, a buffer a layer, for the moves of a draft tree's kept path (row_moves.h):
  // row r of a step at step_row_at(r) in each.
  std::vector<void*> step_rows() const;
  size_t step_row_bytes() const { return size_t(2) * (d_.kv_n() / target_.tp_world) * 4; }
  size_t step_row_at(uint32_t r) const { return step_row(r, 0, d_.layers) * step_row_bytes(); }
  // Row r of a step in layer l, counted in rows of the buffer: a half of 16 rows of all layers behind the other.
  static constexpr size_t step_row(uint32_t r, uint32_t l, uint32_t layers) {
    return (size_t(r / kDflashM) * layers + l) * kDflashM + r % kDflashM;
  }
  void commit_wait();
  // The stores of a step still running and a draft pass over several requests behind them, as lists that wait on the
  // card until behind_fill() has written what they copy in (runtime/held_draft.h): `most`, the rows each request of the
  // pass may keep of the step.
  struct SlotDraft;
  std::vector<ze_command_list_handle_t> behind_lists(const std::vector<SlotRows>& most, const std::vector<SlotDraft>& runs);
  // `kept`: the rows of `most` each request keeps; `none`: no row stored, no request drafted for.
  void behind_fill(const std::vector<SlotRows>& most, const std::vector<SlotRows>& kept, const std::vector<SlotDraft>& runs,
                   bool none);

  // Projects `n` prefill tap rows from pf_taps_ lane `lane`, row `row` on, into the active slot's 5 sliding KV rings at
  // [pos0, pos0 + n): at most kDflashRing before `snap` and kSnapRows from it on. `snap` (0: none), a snapshot point: the
  // ring's rows that the positions from it on replace are kept first (save_ring's `kept`).
  void project_prefill(uint32_t pos0, uint32_t n, uint32_t lane = 0, uint32_t row = 0, uint32_t snap = 0);

  // Two-card TP hooks: finish_tp_init binds peer mailbox pointers and records draft lists; prepare_draft stages
  // Control/DFlashCtl for single-submit TP execution (parallel P2P mailbox all-reduce + GPU top-16 merge -> df_select).
  void finish_tp_init(void* peer_tp_landing, void* peer_topk_box);
  void reset_tp_crossings();
  void* tp_landing_ptr() const { return tp_landing_ ? tp_landing_->ptr() : nullptr; }
  void* topk_box_ptr() const { return topk_box_ ? topk_box_->ptr() : nullptr; }
  l0::CmdList& prepare_draft(uint32_t anchor, uint32_t pos, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  const dflash::DFlashDraftOut& draft_out() const { return *static_cast<const dflash::DFlashDraftOut*>(out_->ptr()); }

  // One request's part of a draft pass over several: k (1..7) drafts after `anchor` at `pos`.
  struct SlotDraft {
    uint32_t slot = 0, anchor = 0, pos = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  static constexpr uint32_t kRowsDraftMost = kernels::dflash::kR;   // a request's drafts in such a pass
  // The rows of the list one pass over these requests' drafts takes, their blocks packed; 0: no list whose kernels the
  // build holds takes them in one pass.
  uint32_t pass_rows(const std::vector<uint32_t>& ks) const;
  // Drafts for every request of `runs` in one pass, each what draft() gives it alone; slot_out reads a request's.
  void draft_rows(const std::vector<SlotDraft>& runs);
  // The most rows one launch of a drafter's fq4 linear takes in such a pass: 32 where the build holds the linears' forms
  // for 17 to 32 rows, else 16 (the 32 rows in two launches).
  static uint32_t linear_rows();
  // Tests: with 16 the lists recorded from now on launch a linear over 32 rows as two launches of 16 (what a build
  // without the 32-row forms does), with 32 as one where the build holds the forms. Each request's drafts are the same.
  static void linear_rows_most(uint32_t most) { linear_rows_most_ = most; }
  // The K split of `down` on a card of two (9,984 inputs into 6,656 outputs) in a draft list: 4 in the pass over
  // `several` requests where the build holds the 32-row forms (8 requests at 3 drafts 4.885 ms against 4.991), 3 in one
  // request's own list (3.562 ms against 3.590 at 4). The slices are summed in another order, so a request's scores
  // differ in their last bits between its own list and the pass (120 of 120 ids the same at 15 drafts, the head logits'
  // cosine 0.9999993 at least); at one split they are the same bits in both.
  static uint32_t down_split(bool several);
  // Tests: 3 or 4 holds it for every draft list from now on (recorded when first used), 0 gives the rule.
  static void down_split_fixed(uint32_t split) { down_split_ = split; }
  l0::CmdList& prepare_draft_rows(const std::vector<SlotDraft>& runs);
  const dflash::DFlashDraftOut& slot_out(uint32_t slot) const {
    return rows_out_host_->as<const dflash::DFlashDraftOut>()[rows_block_.at(slot)];
  }

  // What scores the last draft()'s candidates after any sender (dflash::pair_row), slot_pairs the last draft_rows()'s
  // of `slot`. Null codebooks without TargetView::pairs and on the second card, which runs no selector.
  dflash::PairView pairs() const { return pairs_at(0); }
  dflash::PairView slot_pairs(uint32_t slot) const { return pairs_at(rows_row0_.at(slot)); }

  void reset();
  void empty_ring(uint32_t slot);   // before a prompt call that leaves rows out of it (runtime/tap_staging.h)

  size_t ring_bytes() const { return ring_k_[0]->size() + ring_v_[0]->size(); }
  // `kept` (0: the ring as it is): the ring as it was at that snapshot point of the last prompt pass.
  void save_ring(void* host, l0::CmdList* copy_list = nullptr, uint32_t kept = 0);
  void load_ring(const void* host, l0::CmdList* copy_list = nullptr);

  void* step_taps_ptr() const { return step_taps_->ptr(); }
  void* pf_taps_ptr(uint32_t lane = 0, uint32_t row = 0) const;

  const model::DFlashDesc& desc() const { return d_; }
  uint64_t key() const { return key_; }
  size_t device_bytes() const { return device_bytes_; }
  double load_seconds() const { return load_seconds_; }

 private:
  struct Fq4Linear {
    std::unique_ptr<l0::Mem> codes, scale, offset;
    uint32_t K = 0, N = 0;
  };
  struct Layer {
    Fq4Linear qkv, o, gate_up, down;
    std::unique_ptr<l0::Mem> attn_kproj, mlp_kproj;  // transposed bf16 [K][N]
    std::unique_ptr<l0::Mem> attn_base, mlp_base;    // fp32 [2][2][H]
    std::unique_ptr<l0::Mem> in_norm, post_norm;     // fp32 [H]
  };

  dflash::PairView pairs_at(uint32_t row0) const {
    if (!hid_host_) return {};
    return {pred_host_.data(), succ_host_.data(), hid_host_->as<const float>() + size_t(row0) * d_.sel_rank, d_.vocab,
            d_.sel_rank};
  }
  l0::Kernel& kernel(const std::string& bin, const std::string& entry);
  std::unique_ptr<l0::Mem> alloc_dev(const void* src, size_t bytes);
  void upload_fq4(const std::string& bin_name, const std::vector<uint32_t>& codes, const std::vector<uint16_t>& scale,
                  const std::vector<uint16_t>& offset, uint32_t K, uint32_t N, Fq4Linear& dst);
  l0::Kernel& topk_stage1(const std::string& topk_bin);
  l0::Kernel& mail_sum();
  bool sum_row_ = false;   // mail_sum()'s kernel takes a row a work-group
  void record_draft_list(l0::CmdList& L, uint32_t slot);
  // The pass over several requests: its rows, its blocks (requests), the rings its blocks read.
  struct RowsList {
    uint32_t M = 0, blocks = 0, linear_rows = 0, down_split = 0;   // linear_rows() and down_split(true) when it was recorded
    std::vector<uint32_t> slots;   // block z reads slots[z]'s rings
    l0::CmdList list;
  };
  void record_draft_rows(RowsList& r);
  // A pass over `runs` by the draft pass's table (rows_table_of_): their blocks, its list's rows, and the requests the
  // list's blocks are (blocks in the order of slots).
  struct RowsPass {
    DraftPass pass;
    uint32_t rows = 0;
    std::vector<uint32_t> slots;
  };
  RowsPass rows_pass(const std::vector<SlotDraft>& runs) const;
  l0::CmdList& draft_rows_list(const RowsPass& pass);
  void draft_rows_fill(const RowsPass& pass, const std::vector<SlotDraft>& runs);
  // f(slot, pos, n, row_off) over a request's rows, those of the step's first 16 and of its second apart
  template <class F>
  void for_halves(const SlotRows& r, F&& f) const;
  std::vector<ze_command_list_handle_t> store_lists(const std::vector<SlotRows>& rows);
  void store_ctl(const std::vector<SlotRows>& rows);
  // launch_sm_* over M > 16 rows: the bf16 linears 16 at a time, the fq4 ones linear_rows() at a time
  static inline uint32_t linear_rows_most_ = kRowsMost;
  static inline uint32_t down_split_ = 0;
  static bool rows32_held();   // the build holds the linears' forms for 17 to 32 rows
  void launch_rows_fq4(l0::CmdList& L, const Fq4Linear& w, const void* A, void* C, uint32_t M, uint32_t N);
  void launch_rows_bf16(l0::CmdList& L, const void* B, const void* A, void* C, uint32_t M, uint32_t K, uint32_t N);
  void record_project_kv(l0::CmdList& L, const void* taps, uint32_t M, void* kv);
  void record_ctx_store(l0::CmdList& L, const void* ctl, uint32_t slot, uint32_t row_off);
  void launch_sm_fq4(l0::CmdList& L, const Fq4Linear& w, const void* A, void* C, uint32_t M, uint32_t N,
                     uint32_t n_off = 0);
  void launch_sm_fq4_raw(l0::CmdList& L, const void* codes, const void* scale, const void* offset, uint32_t K,
                         uint32_t ld_n, const void* A, void* C, uint32_t M, uint32_t N, uint32_t n_off = 0);
  void launch_sm_bf16(l0::CmdList& L, const void* B, const void* A, void* C, uint32_t M, uint32_t K, uint32_t N);

  l0::Context& ctx_;
  l0::Queue& q_;
  l0::CmdList& imm_;
  TargetView target_;
  model::DFlashDesc d_;

  std::map<std::string, std::shared_ptr<l0::Module>> mods_;
  std::map<std::pair<std::string, std::string>, std::unique_ptr<l0::Kernel>> kerns_;

  // Weights
  Fq4Linear fc_;
  std::unique_ptr<l0::Mem> hidden_norm_, final_norm_, qk_norm_;
  std::vector<Layer> layers_;
  std::unique_ptr<l0::Mem> sel_proj_, pred_, succ_, mask_row_, inv_freq_;

  // Persistent state & shared control/readback (one KV ring pair per slot)
  uint32_t seqs_ = 1;
  uint32_t slot_ = 0;
  std::unique_ptr<l0::Mem> dctl_, out_;
  std::vector<std::unique_ptr<l0::Mem>> ring_k_, ring_v_;
  std::vector<std::unique_ptr<l0::Mem>> ring_kept_;   // per slot: kSnapRows rows of every layer's K, then of its V
  // The parts of a ring kept from position `snap` on: f(its V, its offset, the offset in ring_kept_, bytes)
  template <class F>
  void for_kept(uint32_t snap, F&& f) const {
    const size_t row = size_t(d_.kv_n() / target_.tp_world) * 2;
    const uint32_t at = snap % kDflashRing, first = std::min(kSnapRows, kDflashRing - at);
    size_t kept = 0;
    for (const bool v : {false, true})
      for (uint32_t l = 0; l < d_.layers; ++l, kept += kSnapRows * row) {
        const size_t layer = size_t(l) * kDflashRing * row;
        f(v, layer + at * row, kept, first * row);
        if (first < kSnapRows) f(v, layer, kept + first * row, (kSnapRows - first) * row);
      }
  }
  std::unique_ptr<l0::Mem> step_taps_, pf_taps_;

  // Scratch (M = 16)
  std::unique_ptr<l0::Mem> resid_, h_, x_, xa_, gout_, co_, qbuf_, kb_, vb_, part_, kv_;
  std::unique_ptr<l0::Mem> logits_, tpart_, cand_, unary_, hid_;
  // TP=2 mailbox buffers (allocated only when target_.tp_world > 1).
  std::unique_ptr<l0::Mem> tp_landing_, tp_ctr_, topk_box_, topk_ctr_;
  void* peer_tp_landing_ = nullptr;
  void* peer_topk_box_ = nullptr;
  // Prefill context projection scratch (up to 64 rows per batch)
  std::unique_ptr<l0::Mem> pf_bf16_, pf_f32_, pf_x_;

  // one request's draft list a slot at the split lists_split_, and at another split asked for later (slot, split)
  std::vector<l0::CmdList> draft_lists_;
  std::map<std::pair<uint32_t, uint32_t>, l0::CmdList> draft_lists_other_;
  uint32_t lists_split_ = 3;
  uint32_t split_now_ = 3;   // the split of the draft list being recorded; 3 for every other list
  // project_step: a half's rows to kv_ (at most 8 rows, at most 16), two steps' lists in turn; commit: one ring store a
  // (slot, first row), recorded when first used; rows_ctl_: a control block a row of a step, a store's its first row's,
  // which rows_ctl_in_ copies in from the host's
  struct ProjectLists {
    explicit ProjectLists(l0::Queue& q) : fence(q) {}
    std::vector<l0::CmdList> lists;
    l0::Fence fence;
    bool submitted = false;
  };
  std::array<ProjectLists, 2> rows_kv_;
  uint32_t kv_turn_ = 0;
  std::map<std::pair<uint32_t, uint32_t>, l0::CmdList> rows_store_lists_;
  std::unique_ptr<l0::Mem> rows_ctl_, rows_ctl_host_;
  l0::CmdList rows_ctl_in_;
  // draft_rows: its lists, the row table and each row's id to embed, and per block a Control and a readback; the host's
  // images of the table, the ids and the readbacks, which each list copies in and out
  std::vector<std::unique_ptr<RowsList>> rows_lists_;
  std::unique_ptr<l0::Mem> rows_table_, rows_ids_, rows_cur_, rows_out_, rows_table_host_, rows_ids_host_, rows_out_host_;
  std::vector<uint32_t> rows_block_, rows_row0_;   // per slot its block in the last pass and the block's first row
  // TargetView::pairs: the codebooks on the host, and hid_ as the last draft list left it
  std::vector<uint16_t> pred_host_, succ_host_;
  std::unique_ptr<l0::Mem> hid_host_;
  DraftTable rows_table_of_;   // the lists whose kernels the build holds (runtime::muse::draft_table)
  l0::Fence fence_, commit_fence_;
  bool committing_ = false;   // commit_fence_ not yet waited for
  uint64_t key_ = 0;
  size_t device_bytes_ = 0;
  double load_seconds_ = 0.0;
};

}  // namespace runtime::muse
