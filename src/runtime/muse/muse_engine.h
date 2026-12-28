#pragma once
#include <algorithm>
#include <array>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/event.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "l0/virtual_memory.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"
#include "model/muse15.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/draft_tree.h"
#include "runtime/held_draft.h"
#include "runtime/kv_elastic.h"
#include "runtime/kv_pool.h"
#include "runtime/muse/muse_dflash.h"
#include "runtime/prompt_call.h"
#include "runtime/row_moves.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prompt_media.h"
#include "runtime/prompt_walk.h"
#include "runtime/top_logits.h"

// Muse Glimmer 1.5's decode on one card, one token a step: the release's checkpoint uploaded in its card layout
// (loader/muse15_layout.h), and ONE captured list a step replays -
//
//   muse_embed (ctrl's current token) -> muse_norm_q
//   each layer: q|k|v|g GEMV -> muse_attn_prep (RoPE + ring | 4-bit K/V + cache) -> muse_attn decode + reduce
//               -> muse_gate_q -> o_proj GEMV -> muse_post_add_q -> gate|up GEMV -> muse_swiglu_q -> down GEMV
//               -> muse_post_add_q (the next layer's input norm, or the final norm)
//   lm_head GEMV -> muse_head (soft cap) -> argmax (ctrl.out_token[0]; it also sets the next current token and
//   advances ctrl.pos)
//
// The prompt pass (prefill) runs chunks of up to 4096 rows through the same layers: short chunks (direct_rows) use
// direct on-the-fly FQ4 GEMM (muse_pf_gemm_fq4); longer chunks use exact muse_dequant + pf_gemm_T0_B16_RG8 by default,
// or opt-in native group-256 W4A8 (muse_pf_gemm_w4a8_RG8 + fused OUT_I8 muse_prep_M4096_I8, zero dequant) when
// pf_w4a8 is set (--prefill-backend l0-int8); muse_pf_attn.cl's PAIR RB=2 flash attention; then the last row's head and argmax.
// K/V: a sliding layer's 8192-row bf16 ring a request (a chunk and the window before it); a global layer's packed 4-bit
// cache (320 B a position, widened once per layer into reusable bf16 scratch during prefill), one pool of pages of
// kKvPage positions for every request (runtime::KvPool), which the kernels read through the device's page table.
namespace runtime::muse {

class MuseTpEngine;

class MuseEngine {
 public:
  struct Tp {
    uint32_t rank = 0;
    uint32_t world = 1;
  };
  // Loads `snapshot` (config.json read by model::muse15_desc: its layer count may be a prefix of the 52) onto
  // `ctx`'s card. `taps`: the list also copies the residual stream after the embedding and after each layer (the
  // reference's `embed` and `resid.L<i>`), read by taps(). `deterministic`: under l0-int8 (pf_w4a8), a short chunk
  // deep in the cache keeps the one-pass global attention and a hooked prefill cuts at the restore grid, so a prefix
  // cache hit's tail chunks are a cold run's bit for bit (l0 does both without it). `max_len`: what one request may grow
  // to. `pool_pages`: the global layers' pages for all `max_num_seqs` requests; 0: every request's whole max_len.
  // `pool_base`: how many of them are there from the start (runtime::muse::pool_base), the others in segments of
  // kPoolSeg pages that hold the l0 pass's weight copies until borrow_pages(); 0: all.
  MuseEngine(l0::Context& ctx, const std::string& snapshot, uint32_t max_len, bool taps = false, bool pf_w4a8 = false,
             bool deterministic = false, uint32_t max_num_seqs = 1, uint32_t pool_pages = 0,
             uint32_t pool_base = 0);

  void select_slot(uint32_t slot);
  uint32_t slots() const { return seqs_; }
  uint32_t active_slot() const { return cur_slot_; }
  uint32_t position_of(uint32_t slot) const { return slots_.at(slot).pos; }

  // The pool of the global layers' pages and a request's part of it. Every call that writes a request's positions takes
  // the pages it lacks and throws, nothing written, when the free ones do not cover them; reset() gives a request's back.
  uint32_t kv_pool_pages() const { return pool_.pages_total(); }
  uint32_t pages_free() const { return pool_.pages_free(); }
  uint32_t pages_held(uint32_t slot) const { return uint32_t(pool_.pages_of(slot).size()); }
  // `slot`'s pages for positions [0, upto), a shared one it will write from position `from` on made its own (its rows
  // below `from` copied): false, and nothing changed, when the free pages do not cover them.
  bool take_pages(uint32_t slot, uint32_t upto, uint32_t from);
  bool take_pages(uint32_t slot, uint32_t upto) { return take_pages(slot, upto, slots_.at(slot).pos); }
  // The selected request's pages past those of positions [0, upto) go back to the pool, zeroed as reset() does; its rows
  // below stay (a prompt that goes back to `upto`, its state loaded there).
  void keep_pages(uint32_t upto);
  // `slot`'s next page becomes `from`'s page `index`, read-only while both hold it (KvPool::share): the caller vouches
  // for the same K and V there. False - nothing changed - when the tables do not line up.
  bool share_page(uint32_t slot, uint32_t index, uint32_t from);
  // The pool's next segment leaves the weight copies, which the prompt pass then unpacks again on every chunk, and its
  // pages join the pool, all zero: false at the ceiling. give_back_pages() returns the last one, for the next prompt to
  // make its copies again: false, and nothing changed, while a request holds one of its pages. With one request the
  // engine does both itself: a call that lacks pages borrows, reset() gives back.
  bool borrow_pages();
  bool give_back_pages();
  uint32_t pages_borrowed() const { return elastic_ ? elastic_->borrowed() * elastic_->seg_pages() : 0; }
  uint32_t kv_pool_ceiling() const { return elastic_ ? elastic_->ceiling() : pool_.pages_total(); }
  uint32_t pages_in_last(uint32_t slot) const {
    return pages_borrowed() ? pool_.held_from(slot, pool_.pages_total() - elastic_->seg_pages()) : 0;
  }
  // The device's page table, for tests: [slots()][kv_pages(max_len())].
  std::vector<uint32_t> page_table();

  // Multi-slot batched decode/verify: packs arbitrary slots and per-slot token runs (total 1..16 rows) into ONE
  // forward pass (M in {2, 4, 8, 16}), returning GPU argmax per row and optionally copying fp32 logits. A run with
  // `parent` is a draft tree (runtime/draft_tree.h): row r follows row parent[r], and gives what a chain of the ids on
  // its path gives there; in a build without the tree lists' kernels (takes_trees) such a run is refused.
  struct RowRun {
    uint32_t slot = 0;
    std::vector<uint32_t> ids;
    std::vector<uint8_t> parent{};   // one a row, parent[0] unused; empty: a chain
  };
  static bool has_trees(const std::vector<RowRun>& runs) {
    return std::ranges::any_of(runs, [](const RowRun& r) { return !is_chain(r.parent); });
  }
  std::vector<uint32_t> verify_rows(const std::vector<RowRun>& runs, std::vector<float>* logits_out = nullptr);
  // The rows a verify_rows list takes: 16, or 32 with several requests where the build holds the linears' 32-row forms.
  uint32_t max_rows() const;
  // Whether a list of `rows` rows may hold draft trees: the build has its kernels.
  bool takes_trees(uint32_t rows) const;
  // A verify_rows call's list: its rows (M: the list's), its Controls (one a 16 rows) and each row's result in them.
  struct RowsCall {
    uint32_t total = 0, M = 2;
    bool shared = false;
    bool tree = false;                       // a run is no chain: the list reads `table`
    uint32_t deepest = 0;                    // the largest of its rows' depths
    std::array<Control, 2> ctrl{};
    std::array<TreeRow, kRowsMost> table{};
    size_t bytes() const { return (M > kDflashM ? 2 : 1) * sizeof(Control); }
    struct Out {
      uint32_t id, value;   // value: a card's best logit (fp32 bits), two cards only
    };
    Out out(const Control* c, uint32_t row) const {
      const Control& h = c[row / kDflashM];
      const uint32_t i = row % kDflashM;
      return M > 8 ? Out{h.wide_out[i], h.deep_out[i]} : Out{h.out_token[i], h.out_value[i]};
    }
  };
  RowsCall rows_call(const std::vector<RowRun>& runs) const;
  // Its rows' places alone, `at` each request's position and `stride` kv_stride(): the Controls and the trees' table.
  static RowsCall place_rows(const std::vector<RowRun>& runs, std::span<const uint32_t> at, uint32_t max_len,
                             uint32_t max_rows, uint32_t stride);
  // Where position `pos` of request `slot`, which holds the pages `held`, lies: its row in every sliding layer's rings and
  // in every global layer's pool.
  struct RowPlace {
    uint64_t ring = 0, pool = 0;
  };
  static RowPlace row_place(uint32_t slot, uint32_t pos, std::span<const uint32_t> held);
  void note_rows(const std::vector<RowRun>& runs);   // before the list: it may fail part way
  void stage_tree(const RowsCall& call);             // its table, for the tree list that runs next
  // Keeps the first `keep_n` rows of a request's run in the last verify_rows, which starts at row `row_off` of its list.
  // Several requests' runs commit together: the drafter reads all their rows in one submission. A draft tree's run
  // names the rows it keeps (`path`, keep_n of them, the row at each depth): those off a chain's places are moved there.
  struct CommitRun {
    uint32_t slot = 0, keep_n = 0, row_off = 0;
    std::vector<uint8_t> path{};
  };
  void commit_rows(const std::vector<CommitRun>& runs);
  void commit_slot(uint32_t slot, uint32_t keep_n, uint32_t row_off = 0) { commit_rows({{slot, keep_n, row_off}}); }

  // Runs `id` at position `pos` through the model; returns the greedy next id.
  uint32_t step(uint32_t id, uint32_t pos);
  // The prompt pass: appends `ids` at positions [pos_, pos_ + ids.size()) in chunks of up to `chunk_rows` (default
  // kPfC); returns the greedy next id, the control block left for generate(), the pass's wall time in `seconds`.
  // `profile`: every chunk launch's device time added to its family's row (us), the sum of every chunk. `one_walk`:
  // l0-int8 reads the global layers' keys in one walk whatever the chunks' rows (prefill_runs). `reach`, `snap`: PromptRun's.
  uint32_t prefill(const std::vector<uint32_t>& ids, double* seconds = nullptr,
                   std::map<std::string, double>* profile = nullptr, uint32_t chunk_rows = kPfC,
                   bool one_walk = false, uint32_t reach = 0, uint32_t snap = 0);
  // One pass over the next prompt rows of several requests (distinct, kPfC rows in all, a request's behind its position):
  // the linears once over every row, each request's rotary positions, caches and attention its own. A request's K, V and
  // ids are those of its rows read alone. `cut_end`: the end of the rows the request would read in one call alone, of which
  // these are a part (0: these are all). `reach`: where its drafter goes on from next, at or past the rows' end (0: their
  // end): its ring holds the positions before that point alone. `head`: the prompt ends here, prefill_head() then gives its
  // first id. `snap` (0: none): a snapshot point inside the rows, at most kSnapRows before their end; the last few ids then
  // need no pass of their own, and snap_view(true) makes save_state give the state there until snap_view(false).
  struct PromptRun {
    uint32_t slot = 0;
    std::span<const uint32_t> ids;
    uint32_t cut_end = 0, reach = 0;
    bool head = false;
    uint32_t snap = 0;
    const PromptWalk* walk = nullptr;   // MuseTpEngine's one run, read on over its snapshot points
    // the point whose window the drafter's ring holds after the rows up to `end`
    uint32_t drafts_from(uint32_t end) const { return snap ? snap : std::max(end, reach); }
  };
  void prefill_runs(std::span<const PromptRun> runs);
  // What a call takes, of an engine of `slots` requests with passes of `rows` rows (runtime/prompt_call.h).
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) {
    return {.slots = slots, .runs = slots, .rows = rows, .lone_any = true, .snap_rows = kSnapRows};
  }
  // The head of `slot`'s run of the last prefill_runs: its id, its logits then in read_logits(); `slot` is selected.
  uint32_t prefill_head(uint32_t slot);
  static constexpr uint32_t kPfC = kPrefillChunk;
  static constexpr uint32_t kBlock = runtime::muse::kBlock;
  // Replays `n` steps from the device's own control block (each step's argmax feeding the next); returns their ids
  // and the replay's wall time in `seconds`.
  std::vector<uint32_t> generate(uint32_t n, double* seconds = nullptr);
  // One decode step from the device's control block (as generate's), every launch's device time added to its
  // family's row (us).
  void profile_step(std::map<std::string, double>& profile);
  // Verifies 1..16 contiguous tokens starting at pos_ in one multi-row list (M in {2, 4, 8, 16}: every kernel role
  // the plain step's form or one with its bits, a global layer's keys in the plain step's blocks), writes every row's
  // soft-capped fp32 logits to logits_out ([n][vocab]),
  // and advances pos_ by ids.size().
  void verify(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);
  // Attaches a DFlash 2 drafter (meta-models/Muse-Glimmer-1.5-30B-INT4-assistant) sharing this engine's Control,
  // embedding and lm_head, and enables residual tap capture in step, verify and prefill. `pairs`: its drafts can be
  // scored after any sender (draft_pairs), what a draft tree is built from; always where the build has tree lists.
  void attach_drafter(const std::string& draft_snapshot, bool pairs = false);
  dflash::PairView draft_pairs() const { return drafter_->pairs(); }
  dflash::PairView slot_pairs(uint32_t slot) const { return drafter_->slot_pairs(slot); }
  bool has_drafter() const { return drafter_ != nullptr; }
  const MuseDFlash* drafter() const { return drafter_.get(); }
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0ull; }
  // Speculative round: propose k (1..15) drafts from anchor at pos_, verify [anchor, drafts...] without advancing
  // pos_, then commit_spec(keep_n) to advance pos_ by keep_n (1..n) and project only those committed tap rows.
  const dflash::DFlashDraftOut& propose(uint32_t anchor, uint32_t k, float temperature = 0.0f, uint64_t seed = 0);
  // Drafts for several requests in one pass (MuseDFlash::draft_rows), each at its own position; slot_draft reads one's.
  struct DraftRun {
    uint32_t slot = 0, anchor = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  void draft_rows(const std::vector<DraftRun>& runs);
  uint32_t draft_pass_rows(const std::vector<uint32_t>& ks) const { return drafter_ ? drafter_->pass_rows(ks) : 0; }
  // whether a shared pass of 32 rows launches each of the drafter's linears once
  static bool draft_one_launch() { return MuseDFlash::linear_rows() == kRowsMost; }
  const dflash::DFlashDraftOut& slot_draft(uint32_t slot) const { return drafter_->slot_out(slot); }
  std::vector<MuseDFlash::SlotDraft> slot_drafts(const std::vector<DraftRun>& runs) const;
  // The next round's draft behind the next verify_rows (runtime/held_draft.h), where one shared pass takes it (else
  // false): the drafter stores the rows commit_rows keeps, then drafts. draft_go names the runs asked for again, now with
  // their pending ids. recommit: a request's last commit shortened by its last `fewer` rows.
  bool draft_behind(const std::vector<DraftRun>& runs);
  bool draft_shut() const { return held_.at == HeldDraft::At::Shut; }
  void draft_go(const std::vector<DraftRun>& runs) { release_draft(runs, false); }
  void draft_drop() {
    release_draft(held_runs_, true);
    draft_end();
  }
  void draft_end();
  void recommit(uint32_t slot, uint32_t fewer);
  void verify_spec(const std::vector<uint32_t>& ids, std::vector<float>& logits_out);
  // GPU-argmax speculative verify for greedy rounds: reads back only Control (256 B) instead of M x vocab fp32 logits.
  std::vector<uint32_t> verify_spec_greedy(const std::vector<uint32_t>& ids);
  void commit_spec(uint32_t keep_n);
  // Resets logical position to 0 and zeroes all per-sequence device state (control block, sliding rings, global KV).
  // Keeps media_ (cleared by set_media(nullptr)).
  void reset();
  void set_media(std::shared_ptr<const PromptMedia> m);
  // The most bytes the l0 pass's bf16 weight copies may take beside the pool's segments, from the planner (runtime::muse::weight_cache_budget):
  // it knows what else the card holds, the vision tower and buffers allocated later, and leaves the reserve every
  // model keeps (kDefaultReserveGb). Set before the first prefill(). Without it the copies take what the card has
  // free at the first prefill() less 2.5 GiB.
  void set_weight_cache_budget(size_t bytes) { weight_cache_budget_ = bytes; }
  // Every device byte this engine allocated, its drafter's, the whole pool and the weight copies included; the copies
  // outside the pool; and those made in the pool's segments.
  size_t device_bytes() const { return vram_used_; }
  size_t weight_copy_bytes() const {
    size_t n = 0;
    for (const Layer& l : layers_)
      for (const Linear& w : l.lin) n += w.bf16_w ? w.bf16_w->size() : 0;
    return n;
  }
  size_t lent_copy_bytes() const {
    size_t n = 0;
    for (const Layer& l : layers_)
      for (const Linear& w : l.lin) n += w.lent_w && w.bf16_ready ? size_t(w.K) * w.N * 2 : 0;
    return n;
  }
  void set_deterministic(bool on) { deterministic_ = on; }
  bool deterministic() const { return deterministic_; }
  bool pf_w4a8() const { return pf_w4a8_; }
  bool is_tp() const { return tp_.world > 1u; }
  // True when a hooked prefill cuts at kRestoreGrid (64) before the prompt end: always on l0, and on l0-int8 under
  // --deterministic (matching Qwen3.8's rule in runtime/prefill_chunks.h).
  bool restore_grid_on() const { return runtime::muse::restore_grid_on(pf_w4a8_, deterministic_); }
  uint32_t position() const { return cur().pos; }
  uint32_t max_len() const { return max_len_; }
  // Prefix-cache snapshot/restore hooks (sliding rings' last kRingKeep rows + global 4-bit KV [begin, end)).
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(void* host);
  void snap_view(bool on);   // the selected request's (PromptRun::snap)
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
  // The last step's soft-capped fp32 logits.
  std::vector<float> logits();
  void read_logits(std::span<float> dst);
  // Rows [r0, r0 + n) of the last step or verify: their logits whole ([n][vocab]), or each row's kTopLogits best ids and
  // logits (server::TopRows, top_width() wide), which that step's own submission brought where rows_top was on.
  // top_width() 0: the build holds no kernel for them.
  static constexpr uint32_t kTopLogits = runtime::kTopLogits;
  uint32_t top_width() const { return top_ ? kTopLogits : 0; }
  void rows_top(bool on) { rows_top_ = on; }
  void read_rows(uint32_t r0, uint32_t n, float* dst);
  bool read_top_rows(uint32_t r0, uint32_t n, uint32_t* ids, float* logits);
  // Per-card local logits readback (equals vocab on 1-card, vocab/2 on TP=2).
  void read_logits_local(std::span<float> dst);
  uint32_t vocab_local() const { return vocab_loc(); }
  // The last step's taps: bf16 [layers + 1][hidden], the embedding's row first (empty unless built with taps).
  std::vector<uint16_t> taps();
  // Diagnostics and byte-test helpers: launched kernel entries, device weight readback, persistent state dump, scratch
  // poison (verifies no kernel reads uninitialized scratch).
  const std::set<std::string>& launched_kernels() const { return launched_kernels_; }
  void clear_launched_kernels() { launched_kernels_.clear(); }
  void read_linear_device(uint32_t layer, model::MuseLinearId id, std::vector<uint32_t>& codes,
                          std::vector<uint16_t>& scale, std::vector<uint16_t>& offset);
  void read_embed_device(std::vector<uint8_t>& codes, std::vector<uint16_t>& scale, std::vector<uint16_t>& offset);
  void read_persistent_state(std::vector<uint8_t>& out);
  void poison_scratch();
  const model::Muse15Desc& desc() const { return d_; }
  uint32_t head_id() const { return cur().head_id; }
  size_t weight_bytes() const { return weight_bytes_; }
  size_t vision_skipped() const { return vision_skipped_; }
  double load_seconds() const { return load_seconds_; }
  const std::string& load_profile() const { return load_profile_; }

 private:
  friend class MuseTpEngine;
  // TP=2 per-card constructor: allocates weight/KV/scratch/mailbox buffers without opening the checkpoint
  // (MuseTpEngine streams both cards from a single disk read and then calls finish_tp_init()).
  MuseEngine(l0::Context& ctx, const model::Muse15Desc& d, uint32_t max_len, bool taps, bool pf_w4a8,
             bool deterministic, uint32_t max_num_seqs, uint32_t pool_pages, uint32_t pool_base, Tp tp);
  void init_pool();   // the global layers' pages and the page table, all zero
  // take_pages() before a call named `what` writes `slot`'s positions [from, upto); throws where it says false
  void need_pages(uint32_t slot, uint32_t upto, uint32_t from, const char* what);
  void give_back(uint32_t keep);   // the selected request's pages behind its first `keep`, the rows it wrote there zeroed
  void write_table(uint32_t slot, uint32_t index, uint32_t n);   // entries [index, index + n) of `slot`, to the device
  // The K, V and scales of global layer `l`, with their bytes a position.
  struct GlobalTensor {
    void* base;
    size_t row_bytes;
  };
  std::array<GlobalTensor, 3> global_kv(uint32_t l) const;
  // f(offset in [begin, end), the pool's row, rows): a request's positions as runs of rows next to each other
  template <class F>
  void for_runs(uint32_t slot, uint32_t begin, uint32_t end, F&& f) const;
  // The positions a request's part of the page table covers: Control's stride where rows carry their request.
  uint32_t kv_stride() const { return pool_.max_pages() * kKvPage; }
  // the page table from the first request's entries, and from the selected one's
  void* pages_ptr() const { return page_table_->ptr(); }
  void* slot_pages_ptr(uint32_t slot) const { return page_table_->as<uint32_t>() + size_t(slot) * pool_.max_pages(); }
  void finish_tp_init(void* peer_tp_landing);
  void reset_tp_crossings();
  void ensure_tp_prefill_scratch();
  // One request's rows of a prompt pass's chunk: [row0, row0 + rows) of it at positions from `pos`.
  struct PassRun {
    uint32_t slot = 0, pos = 0, rows = 0, row0 = 0;
    bool one_walk = false;                             // l0-int8: no split attention (split_rows)
    uint32_t tap_row0 = 0, tap_rows = 0, tap_at = 0;   // the drafter's: its rows from tap_row0 on, their staging row
    uint32_t snap = 0;                                 // PromptRun's: the drafter's ring is kept there
  };
  // Whether `slot`'s rows [pos, pos + rows), a part of the cut that ends at `cut_end`, are of a cut wider than split_rows().
  bool walks_whole(uint32_t slot, uint32_t pos, uint32_t rows, uint32_t cut_end);
  // The image rows among a run's: f(the row in its chunk, the features, their bytes)
  template <class F>
  static void for_media(const PromptMedia* media, const PassRun& r, uint32_t hidden, F&& f) {
    if (!media) return;
    for (const PromptMedia::Rows& img : media->rows) {
      if (img.bf16.size() % hidden != 0)
        throw std::invalid_argument("muse: image feature buffer is not a multiple of hidden_size");
      const uint32_t a = std::max(r.pos, img.at), b = std::min(r.pos + r.rows, img.at + uint32_t(img.bf16.size() / hidden));
      if (a < b) f(r.row0 + a - r.pos, img.bf16.data() + size_t(a - img.at) * hidden, size_t(b - a) * hidden * 2);
    }
  }
  struct MediaSlice {
    uint32_t chunk_row;
    size_t stage_off;
    size_t bytes;
  };
  struct Prof {
    uint32_t cap;
    l0::EventPool pool;
    std::vector<l0::Event> ev;
    std::vector<std::string> fam;
    explicit Prof(l0::Context& ctx, uint32_t max_events = 2048) : cap(max_events), pool(ctx, max_events) {
      ev.reserve(max_events);
    }
    l0::Event* next(const std::string& f) {
      if (ev.size() >= cap)
        throw std::overflow_error("muse: profile event pool exceeded (" + std::to_string(cap) + ")");
      ev.emplace_back(pool, uint32_t(ev.size()));
      fam.push_back(f);
      return &ev.back();
    }
  };
  // Records one unit of a 2-chunk-in-flight TP prefill chunk on `lane_idx` (0 or 1):
  //   unit 0: embed + norm + layer 0 attention + o_proj -> lane.part
  //   unit 2*l + 1: o_proj post_add_q_tp + layer l MLP + down -> lane.part
  //   unit 2*l + 2: down post_add_q_tp (+ optional tap copy) + layer l+1 attention + o_proj -> lane.part
  //   unit 2*layers: final down post_add_q_tp (bf16 -> lane.xq) (+ optional tap copy)
  // Returns lane.part when a crossing follows (unit < 2*layers), else nullptr.
  void* record_tp_prefill_unit(l0::CmdList& L, uint32_t lane_idx, uint32_t unit_idx, std::span<const PassRun> runs,
                               uint32_t C, const void* ids_src, const void* ctrl_src,
                               const std::vector<MediaSlice>& media_slices, Prof* prof);
  void record_tp_prefill_head(l0::CmdList& L, uint32_t lane_idx, uint32_t last_row, const void* ctrl_src);
  size_t rings_state_bytes() const;
  void save_rings(void* host, uint32_t pos, l0::CmdList* copy_list = nullptr);
  void load_rings(const void* host, uint32_t pos, l0::CmdList* copy_list = nullptr);
  void save_global_kv(uint32_t begin, uint32_t end, void* host, l0::CmdList* copy_list = nullptr);
  void load_global_kv(uint32_t begin, uint32_t end, const void* host, l0::CmdList* copy_list = nullptr);

  uint32_t q_heads_loc() const { return d_.q_heads / tp_.world; }
  uint32_t kv_heads_loc() const { return d_.kv_heads / tp_.world; }
  uint32_t q_n_loc() const { return q_heads_loc() * d_.head_dim; }
  uint32_t kv_n_loc() const { return kv_heads_loc() * d_.head_dim; }
  uint32_t qkvg_n_loc() const { return 2 * q_n_loc() + 2 * kv_n_loc(); }
  uint32_t inter_loc() const { return d_.inter / tp_.world; }
  uint32_t vocab_loc() const { return d_.vocab / tp_.world; }
  uint32_t argmax_groups() const { return (vocab_loc() + 1023u) / 1024u; }
  // muse_attn.cl's blk_keys(): the block length of a global layer's row with `len` keys, the same at every row count.
  static uint32_t blk_keys(uint32_t len) { return std::max(kFullBlockMin, ((len + kFullTgt - 1u) / kFullTgt + 31u) & ~31u); }
  // Whether a list of M rows of ONE request, at positions first_pos .. last_pos, takes muse_attn_decode_shared in its
  // global layers: that entry cuts every row's keys by one block length, so its bits are muse_attn_decode's where the
  // rows' block lengths are equal (all but a list that crosses a multiple of 32 x kFullTgt keys).
  bool shares_blocks(uint32_t M, uint32_t first_pos, uint32_t last_pos) const {
    return M >= 4u && blk_keys(first_pos + 1u) == blk_keys(last_pos + 1u);
  }
  size_t global_kv_bytes_loc() const { return size_t(2) * (kv_n_loc() / 2 + kv_n_loc() / d_.kv_group * 4); }

  struct Linear {
    std::unique_ptr<l0::Mem> codes, scale, offset;
    std::unique_ptr<l0::Mem> bf16_w;   // optional resident unpacked bf16 [K][N] in spare VRAM for prefill
    void* lent_w = nullptr;            // or its place in the pool's segments, the last of them lent_last
    uint32_t lent_last = 0;
    bool bf16_ready = false;
    uint32_t K = 0, N = 0, S = 1;
    bool nc2 = false;
  };
  struct Layer {
    Linear lin[4];                       // QkvG, OProj, GateUp, Down
    std::unique_ptr<l0::Mem> norms;      // fp32 [4][hidden]
    // sliding: bf16 [seqs][ring][kv_heads_loc][128]; global: the pool's packed 4-bit rows, u32 [pages][kKvPage]
    // [kv_heads_loc][16]
    std::unique_ptr<l0::Mem> k, v;
    std::unique_ptr<l0::Mem> kv_so;      // global only: packed f16 {scale, offset}, u32 [pages][kKvPage][kv_heads_loc][8]
  };
  std::unique_ptr<l0::Mem> up(const void* p, size_t bytes);
  void place_weight_copies();
  // `w`'s bf16 copy while it has one: its own memory, or its place where no segment of it is in the pool
  void* weight_copy(const Linear& w) const {
    if (w.bf16_w) return w.bf16_w->ptr();
    return w.lent_w && w.lent_last < elastic_->segments() - elastic_->borrowed() ? w.lent_w : nullptr;
  }
  l0::Kernel& kernel(const std::string& bin, const char* entry);
  struct RowBufs {
    void *h, *xq, *part, *qv, *g, *attn_acc, *attn_ms, *attn_out, *logits, *argmax_part, *sw_h, *sw_amax, *post_a,
        *post_ssa, *post_ssh, *post_mh, *post_mn;
  };
  void gemv(l0::CmdList& list, Linear& w, const void* x, Prof* prof, const char* fam, uint32_t M = 1,
            void* part_out = nullptr);
  void record(l0::CmdList& L, Prof* prof);
  void record_rows(l0::CmdList& L, uint32_t rows, const RowBufs& all, Prof* prof, bool shared = false,
                   bool tree = false);
  void record_chunk(l0::CmdList& L, std::span<const PassRun> runs, uint32_t C, Prof* prof,
                    const std::vector<MediaSlice>& media_slices);
  void ensure_prefill_scratch(uint32_t rows);
  // One chunk of the prompt pass, run and waited for: `ids` its rows', `runs` its requests'; their positions move on
  void run_chunk(const uint32_t* ids, std::span<const PassRun> runs, uint32_t C, std::map<std::string, double>* profile);
  // The head of the last chunk's row `row`, the prompt end `end` of the selected request
  uint32_t head_of_row(uint32_t row, uint32_t end);
  void ensure_verify_scratch();

  struct SlotState {
    uint32_t pos = 0;
    uint32_t head_id = 0;
    uint32_t kv_dirty_pos = 0;
    uint32_t spec_verified_n = 0;
    uint32_t cut_from = 0, cut_at = 0, cut_end = 0;   // walks_whole: a cut read in parts, the next one's position
    uint32_t snap_at = 0;   // the last prompt pass's point inside the request's rows (0: none)
    bool snap_view = false;
    std::shared_ptr<const PromptMedia> media;
  };
  // Notes the run's point for snap_view; throws where it is not inside the rows, near their end.
  void set_snap(const PromptRun& r);
  SlotState& cur() { return slots_[cur_slot_]; }
  const SlotState& cur() const { return slots_[cur_slot_]; }
  // a sliding layer's rings of request `s`
  void* ring_k(uint32_t l, uint32_t s) const;
  void* ring_v(uint32_t l, uint32_t s) const;
  l0::CmdList& ensure_verify_list(uint32_t M, bool shared, bool tree = false);
  // The kept rows of the last verify_rows into the caches and the drafter's rings, submitted and not waited for: what
  // copies or clears a request's caches by another list calls settle_moves() first.
  void store_kept(const std::vector<CommitRun>& runs);
  void check_commit(const std::vector<CommitRun>& runs) const;
  // The kept rows of the last verify_rows as a run each from its request's first row, where the moves collected here (for
  // the list in moves_) put a draft tree's kept path.
  std::vector<MuseDFlash::SlotRows> kept_rows(const std::vector<CommitRun>& runs);
  void add_moves(const CommitRun& r);
  void record_moves();
  size_t ring_row() const { return kv_n_loc() * 2; }   // bytes a position: a sliding layer's K or V, a pool layer's
  size_t codes_row() const { return kv_heads_loc() * 16 * 4; }
  size_t scales_row() const { return kv_heads_loc() * 8 * 4; }
  void settle_moves() {
    if (drafter_) drafter_->commit_wait();
  }
  // A step's submission: its list of `M` rows (1: the plain step's buffers), then their candidates' where rows_top is on.
  std::vector<ze_command_list_handle_t> step_lists(l0::CmdList& list, uint32_t M);
  void load_top();   // the candidates' kernel, where the build holds it
  // submitted, the drafter's projection of its rows behind it, and waited for; `rows`: a row step's runs, whose results
  // the submission brings to ctrl_out_host_ and which the draft asked for (draft_behind) follows
  void execute(l0::CmdList& list, uint32_t M, const std::vector<RowRun>* rows = nullptr);
  // the rows each request of `drafts` may keep of a row step's `runs`
  std::vector<MuseDFlash::SlotRows> most_rows(const std::vector<RowRun>& runs, const std::vector<DraftRun>& drafts) const;
  void submit_behind(const std::vector<RowRun>& runs);
  // A card's lists of the draft behind a step (the moves, the drafter's store, its pass), and what the host writes for
  // them before the gate opens; `none`: no request in them.
  std::vector<ze_command_list_handle_t> behind_lists(const std::vector<MuseDFlash::SlotRows>& most,
                                                     const std::vector<MuseDFlash::SlotDraft>& drafts, bool trees);
  void behind_fill(const std::vector<MuseDFlash::SlotRows>& most, const std::vector<MuseDFlash::SlotRows>& kept,
                   const std::vector<MuseDFlash::SlotDraft>& drafts, bool none);
  void release_draft(const std::vector<DraftRun>& runs, bool empty);
  // The last step's logits, a card's [rows][vocab_loc].
  const float* rows_logits() const { return (last_rows_ > 1 ? verify_bufs_->logits : logits_)->as<float>(); }

  l0::Context& ctx_;
  l0::Queue q_;
  l0::Fence fence_;
  l0::CmdList imm_;
  // the snapshots' copies under snap_beside (the copy engine, lazy): the state's, and the K/V rows', which no later call
  // rewrites
  std::unique_ptr<l0::CmdList> snap_copy_, snap_rows_;
  std::unique_ptr<l0::CmdList> load_;   // a restore's copies and fills (load_list, lazy)
  l0::CmdList* load_list();
  bool snap_beside_ = false;
  model::Muse15Desc d_;
  Tp tp_{};
  uint32_t max_len_;
  uint32_t seqs_ = 1;
  uint32_t cur_slot_ = 0;
  std::vector<SlotState> slots_;
  uint32_t pool_pages_;   // the most the pool may grow to
  KvPool pool_;
  std::unique_ptr<l0::Mem> page_table_;   // u32 [seqs][kv_pages(max_len)]: a page of the pool an entry
  size_t weight_bytes_ = 0;
  size_t vision_skipped_ = 0;
  size_t vram_used_ = 0;
  size_t weight_cache_budget_ = SIZE_MAX;
  double load_seconds_ = 0.0;
  std::string load_profile_;

  std::vector<Layer> layers_;
  std::unique_ptr<l0::ZeVm> vm_;
  std::unique_ptr<ElasticKv> elastic_;   // the pages past the pool's base, in the global layers' reserved ranges
  Linear head_;
  std::unique_ptr<l0::Mem> emb_codes_, emb_scale_, emb_offset_, final_norm_, rope_;
  std::unique_ptr<l0::Mem> ctrl_, h_, xq_, part_, qv_, g_, attn_acc_, attn_ms_, attn_out_, logits_, argmax_part_, taps_;
  std::unique_ptr<l0::Mem> sw_h_, sw_amax_;   // decode's SwiGLU: h bf16 [inter_loc] and its work-groups' amaxes
  std::unique_ptr<l0::Mem> post_a_, post_ssa_, post_ssh_, post_mh_, post_mn_;   // decode's 3-phase post-add + norm scratches
  // TP=2 decode/verify mailbox state and pinned host Control mirrors (allocated only when tp_.world > 1).
  std::unique_ptr<l0::Mem> tp_landing_, tp_ctr_, tp_state_, tp_state_host_, ctrl_in_host_, ctrl_out_host_;
  void* peer_tp_landing_ = nullptr;
  // the prompt pass's (allocated by its first call): ids, h, the activations, a linear's fp32 output, q, the gate, the
  // attention's output - each kPfC rows - and one linear's bf16 weights
  std::unique_ptr<l0::Mem> pf_ids_, pf_h_, pf_xq_, pf_part_, pf_q_, pf_g_, pf_attn_, pf_w_, pf_wk_, pf_wv_, pf_silu_tab_,
      pf_sig_tab_, pf_ctrl_, pf_xq_i8_, pf_xs_, pf_xsum_;
  struct PfLane {
    std::unique_ptr<l0::Mem> ctrl, ids, h, xq, part, q, g, attn, peer, xq_i8, xs, xsum;
  };
  PfLane pf_lanes_[2];
  struct PassHead {
    uint32_t slot, row, end;
    std::optional<uint32_t> id;   // a pass of one request made it
  };
  std::vector<PassHead> pass_heads_;   // prefill_runs' ending runs
  std::unique_ptr<l0::Mem> media_stage_;
  BlockHook block_hook_;
  bool pf_w4a8_ = false;
  bool deterministic_ = false;
  std::set<std::string> launched_kernels_;
  std::map<std::string, std::shared_ptr<l0::Module>> mods_;
  std::map<std::string, l0::Kernel> kers_;
  l0::CmdList list_;
  struct VerifyBufs {
    std::unique_ptr<l0::Mem> h, xq, part, qv, g, attn_acc, attn_ms, attn_out, logits, argmax_part, sw_h, sw_amax,
        post_a, post_ssa, post_ssh, post_mh, post_mn;
  };
  std::unique_ptr<VerifyBufs> verify_bufs_;
  std::map<uint32_t, l0::CmdList> verify_lists_, shared_verify_lists_, tree_lists_, shared_tree_lists_;
  // the tree lists' table (TreeRow [kRowsMost]) and its host copy, which the lists bring in; the moves of kept paths in
  // the sliding layers' rings, in the pool's codes and scales and in the drafter's rows of the step
  std::unique_ptr<l0::Mem> tree_table_, tree_host_;
  std::unique_ptr<RowMover> moves_;
  uint32_t move_ring_ = 0, move_codes_ = 0, move_scales_ = 0, move_draft_ = 0;
  std::unique_ptr<MuseDFlash> drafter_;
  // the draft behind a row step: its runs, the rows its requests may keep and those they keep
  HeldDraft held_;
  std::vector<DraftRun> held_runs_;
  std::vector<MuseDFlash::SlotRows> held_most_, held_kept_;
  bool held_moves_ = false;   // the step has trees: their kept paths move before the drafter stores them
  std::unique_ptr<l0::Gate> gate_;
  std::optional<l0::Fence> held_fence_;
  std::optional<l0::CmdList> rows_out_;   // one card: a row step's Controls to ctrl_out_host_
  std::unique_ptr<l0::CmdList> tap_list_;
  std::unique_ptr<TopLogits> top_;
  StepTopLogits top_one_, top_rows_;   // over the plain step's logits, over the verify lists'
  bool rows_top_ = false;
  uint32_t last_rows_ = 1;   // the last step's list
};

}  // namespace runtime::muse
