#pragma once
#include <array>
#include <utility>
#include <cstddef>
#include <exception>
#include <functional>
#include <map>
#include <optional>
#include <memory>
#include <inplace_vector>
#include <numeric>
#include <span>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/event.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/pair_host.h"
#include "runtime/held_draft.h"
#include "runtime/inkling2/inkling2_buffers.h"
#include "runtime/batch_rows.h"
#include "runtime/inkling2/inkling2_prefill.h"
#include "runtime/kv_pool.h"
#include "runtime/prompt_call.h"
#include "runtime/prompt_media.h"
#include "runtime/prompt_walk.h"
#include "runtime/request_sets.h"
#include "runtime/top_logits.h"

namespace runtime::inkling2 {

class Engine {
 public:
  // kv8: the 8 full visits' cache in int8 (`--kv-cache int8`); the rings and the drafter stay bf16.
  // int8_pass: the int8 prompt pass (`--prefill-backend l0-int8`): int8 scores on the int8 cache's full visits;
  // it runs on the int8 cache.
  Engine(l0::Context& context, const loader::Inkling2Checkpoint& checkpoint, uint32_t max_len, bool draft,
         uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false)
      pre(prefill_rows <= kPrefillRowsMax)
      pre(!int8_pass || kv8);
  // Several requests on one KV page pool (`--max-num-seqs N`, pool_sizes): pool.seqs requests share the full visits'
  // pool.pages pages, each up to pool.cap positions, each with its own rings, convolution histories, Control and
  // DFlash 2 session (the drafter DFlash 2 or none). Every call of the one-request engine acts on the SELECTED request
  // (select; 0 at construction) exactly as that engine on its sequence - its own lists, recorded on its first use,
  // read its full visits through its page table (bitwise the one-request engine); prefill, verify, append,
  // step_drafted and load_kv take the pages they write first (KvPool), and throw with nothing written when the pool
  // cannot cover them; reset gives the request's pages back. verify_rows steps several requests at once (below).
  Engine(l0::Context& context, const loader::Inkling2Checkpoint& checkpoint, const PoolShape& pool, bool draft,
         uint32_t prefill_rows = 0, bool kv8 = false, bool int8_pass = false)
      pre(pool.seqs >= 2 && pool.seqs <= kMaxSeqs && prefill_rows <= kPrefillRowsMax)
      pre(!int8_pass || kv8);
  ~Engine();
  uint32_t slots() const { return seqs_.empty() ? 1 : uint32_t(seqs_.size()); }
  void select(uint32_t slot) pre(slot < slots());
  uint32_t selected() const { return cur_; }
  // The pool (0 pages: one request, no pool) and the selected request's part of it.
  uint32_t kv_pool_pages() const { return pool_ ? pool_->pages_total() : 0; }
  uint32_t pages_free() const { return pool_ ? pool_->pages_free() : 0; }
  uint32_t pages_held(uint32_t slot) const { return pool_ ? uint32_t(pool_->pages_of(slot).size()) : 0; }
  // The selected request's pages up to position `upto` (exclusive), a shared page it will write from position `from`
  // on made its own (its rows below `from` copied; `from` defaults to its position): false, and nothing changed, when
  // the free pages do not cover them.
  bool take_pages(uint32_t upto) pre(pool_.has_value()) { return take_pages(upto, committed_); }
  bool take_pages(uint32_t upto, uint32_t from) pre(pool_.has_value());
  // The selected request's pages past those of positions [0, upto) go back to the pool, zeroed as reset() does; its rows
  // below stay (a prompt that goes back to `upto`, its state loaded there).
  void keep_pages(uint32_t upto);
  // `slot`'s next page becomes `from`'s page `index`, read-only while both hold it (KvPool::share): the caller vouches
  // for the same KV there. False - nothing changed - when the tables do not line up.
  bool share_page(uint32_t slot, uint32_t index, uint32_t from) pre(pool_.has_value());
  // A row step: several requests' rows verified in one replay - each run a request's pending id and its drafts (1..8
  // ids, every request at most once, 2..max_rows() rows in all) at the request's position. Returns every row's argmax, in
  // run order; read_row_logits(r) reads row r's logits (softcapped). Each request's rows stay pending: select(slot) +
  // commit(j) keeps j of its rows, deferred to the next call that steps, prefills, resets or snapshots any request (ONE
  // commit list over every run), so a run left uncommitted must be committed or reset first. A row's ids are the
  // one-request engine's up to the M-row GEMMs' rounding (the f32 judge); a request's rows read nothing of another's.
  struct RowRun {
    uint32_t slot;
    std::inplace_vector<uint32_t, kRows> ids;
  };
  std::span<const uint32_t> verify_rows(std::span<const RowRun> runs);
  void read_row_logits(uint32_t row, std::span<float> out);
  // The DFlash 2 drafter's batched draft (several requests, the packed int4 drafter: batched_draft()): each run's
  // request drafts its block of kRows rows (`anchor`, the mask rows) - up to kDraftSeqs blocks in ONE pass, each
  // bitwise its own propose(anchor, 7, temperature, seed): its drafts in its Control's cur_token[1..7] (draft_ids) and
  // its draft_out(). Every request at most once, with rows to draft into.
  struct DraftRun {
    uint32_t slot, anchor;
    float temperature = 0.f;
    uint64_t seed = 0;
  };
  bool batched_draft() const {
    return pool_ && dflash() && buffers_.weights.draft && weights_.draft_format == loader::DraftFormat::Int4G64;
  }
  // The most requests one pass of it drafts, 0 without it.
  uint32_t one_pass_requests() const { return batched_draft() ? draft_pass_holds(draft_lists_) : 0; }
  void draft_rows(std::span<const DraftRun> runs);
  // The passes a batched draft of `runs` takes (runtime/draft_pass.h over this engine's lists, a block of kRows rows a
  // request), in the order they run: draft_rows_list takes the runs of one.
  std::vector<std::vector<DraftRun>> draft_passes_of(std::span<const DraftRun> runs) const;
  // draft_rows' row table for `runs` written and its list returned (recorded on first use, closed by `close`) - tp
  // submits both cards' lists together (TpEngine::draft_rows).
  l0::CmdList& draft_rows_list(std::span<const DraftRun> runs, std::function_ref<void(l0::CmdList&)> close);
  // The next round's draft behind the running row step (runtime/held_draft.h; batched_draft()): the drafter's context of
  // the step's rows, then its passes. The convolution histories wait for the commit of the next call, so recommit keeps
  // fewer rows of the selected request's run. set_anchor: the selected request's pending id, the draft's start.
  bool draft_behind(const std::vector<TapDrafter::DraftRun>& runs);
  bool draft_shut() const { return held_.at == HeldDraft::At::Shut; }
  void draft_go() { release_draft(false); }
  void draft_drop() {
    release_draft(true);
    draft_end();
  }
  void draft_end();
  void recommit(uint32_t rows);
  void set_anchor(uint32_t id) { anchors_.at(cur_) = id; }
  // The selected request's drafts of its last draft (propose or draft_rows).
  std::span<const uint32_t> draft_ids(uint32_t count) const { return {ctrl_->cur_token + 1, count}; }
  // The batched engine's calls (cli::SlotsEngineT): a request's rows (kMaxRows) and a step's (max_rows: a row step of
  // several requests up to kStepRows), a request's deepest draft and cap, the selected request's position and the
  // drafts a verify there may add.
  static constexpr uint32_t kMaxRows = kRows;
  uint32_t max_rows() const { return pool_ ? kStepRows : kRows; }
  uint32_t max_draft() const { return kRows - 1; }
  uint32_t slot_len(uint32_t) const { return max_len_; }
  uint32_t pos() const { return committed_; }
  // The selected request's images (runtime/prompt_media.h; only `rows`: Inkling's positions are the index, a media with
  // pos or shift is refused), held for every later prefill of the request until the next set_media - reset(),
  // load_state() and a prefix cache restore keep them. A prompt pass (prefill, prefill_runs; both tp cards) copies the
  // rows over the embedding of the tokens they cover, by absolute position, so a restore that starts inside or after an
  // image reads the same rows; the DFlash 2 and DSpark drafters read the target's tap rows, which come from the
  // injected ones, and embed only the anchor. Only a prompt pass reads the rows: a step's token (verify, append,
  // ingest) takes the table's, so the prompt must end in text. null: the table's rows again.
  void set_media(std::shared_ptr<const PromptMedia> m);
  const PromptMedia* media() const { return media_.get(); }
  // Several requests: within the pages the request holds (the scheduler takes them for its K before the step).
  uint32_t max_verify_k() const {
    uint32_t left = max_len_ - committed_;
    if (pool_) left = std::min(left, pages_held(cur_) * kKvPage - committed_);
    return left > 1 ? std::min(kRows - 1, left - 1) : 0;
  }
  l0::Context& context() { return ctx_; }
  void reset();
  uint32_t append(uint32_t token);
  // Appends the prompt at the current position and returns the first ID after
  // it. The caller passes live token IDs and an already planned chunk width.
  uint32_t prefill(std::span<const uint32_t> ids, uint32_t chunk) { return prefill(ids, chunk, true, 0); }
  // One run of prefill_runs: without `head` the prompt goes on in the next call (no head, 0 returned); `reach` as
  // PrefillRunIn's.
  uint32_t prefill(std::span<const uint32_t> ids, uint32_t chunk, bool head, uint32_t reach)
      pre(pending_ == 0 && !ids.empty() && ids.size() <= max_len_ - committed_)
      pre(chunk > 0 && chunk <= prefill_rows_);
  // Several requests' prompt rows in ONE prompt pass (one card, the pool): a run is slot `slot`'s next `n` ids from
  // its position, one chunk (prefill_rows() at most together), `last` when they end its prompt. The glue, linears and
  // experts run once over every row; each request's attention, convolution histories, rings and drafter context on
  // its own rows. One run is prefill() of the same ids. A run that ends its prompt has its head run by prefill_head.
  // `reach` (0: the run's end): where the request's state is read next, at or past the run's end - the caller has more of
  // the prompt to read up to there, so the drafter's rings take the rows they hold at `reach`.
  struct PrefillRunIn {
    uint32_t slot = 0;
    const uint32_t* ids = nullptr;
    uint32_t n = 0;
    bool last = false;
    uint32_t reach = 0;
    const PromptWalk* walk = nullptr;   // TpEngine::prefill_runs' one run, read on over its snapshot points
  };
  void prefill_runs(std::span<const PrefillRunIn> runs);
  // What a call takes, of an engine of `slots` requests with passes of `rows` rows (runtime/prompt_call.h).
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) {
    return {.slots = slots, .runs = slots, .rows = rows, .lone_any = true};
  }
  // The head of slot `slot`'s ending run of the last prefill_runs: its first id, its logits row for
  // read_prefill_logits (prefill()'s). Selects the slot.
  uint32_t prefill_head(uint32_t slot);
  void read_prefill_logits(std::span<float> out)
      pre(prefill_logits_ && out.size() == model::Inkling2Desc::vocab_used);
  // Until commit, the caller owns the previous position and must not replay
  // another target list. Each prediction follows the corresponding input. `candidates`: the greedy head, the plain
  // step's (record_candidate_head) - the ids only, read_logits then has no full head rows.
  std::span<const uint32_t> verify(std::span<const uint32_t> tokens, bool candidates = false);
  void commit(uint32_t rows);
  void read_logits(uint32_t row, std::span<float> out);
  // A sampled acceptance's candidate rows (runtime::TopLogits over the head_candidates binary): rows [row0, row0 + rows)
  // of the last verify (read_logits') or row step (read_row_logits'), each row's kTopLogits best ids below vocab_used
  // with their logits softcapped as read_logits gives them, at ids / logits [rows][kTopLogits]. The softcap is monotone,
  // so the raw logits' best are the capped ones'. top_logits_width(vocab_used): kTopLogits where the binary is built,
  // the sampler masks at the live vocabulary and the scratch holds a row step's rows, else 0 (read the whole rows).
  static constexpr uint32_t kTopLogits = runtime::kTopLogits;
  uint32_t top_logits_width(uint32_t vocab_used) const;
  void read_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits);
  // ... of the last row step's rows
  void read_rows_top_logits(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits);
  // Whether the next verify_rows also reads its rows' candidates, in its own submission: read_rows_top_logits then
  // finds them in host memory.
  void rows_top(bool on) { rows_top_ = on; }
  bool rows_top_read() const { return rows_top_read_; }   // whether the last verify_rows did
  // The drafter's tap slots (bf16 [rows][4][hidden], DSpark's taps) of rows [first, first + rows): the last verify's,
  // or with `prompt` the last prompt chunk's (b70-decode --dump-taps reads them from a block hook).
  void read_taps(bool prompt, uint32_t first, uint32_t rows, void* host)
      pre(buffers_.weights.draft != nullptr);
  // The DFlash 2 drafter's walk draws at `temperature` (0: the argmax walk) keyed by `seed` (df_select.cl's Gumbel
  // keying); DSpark's head is greedy and ignores both.
  std::span<const uint32_t> propose(uint32_t anchor, uint32_t count, float temperature = 0.f, uint64_t seed = 0);
  // The last DFlash 2 draft pass's readback: its drafts, each row's 16 candidates and the walk's realized scores.
  const dflash::DFlashDraftOut& draft_out() const pre(dflash()) {
    return *reinterpret_cast<const dflash::DFlashDraftOut*>(view_.dctl + sizeof(dflash::DFlashCtl));
  }
  // What scores the last propose()'s candidates after any sender (dflash::pair_row). keep_draft_pairs(), called before the
  // first draft, makes every draft bring the selector's projection to the host, which keeps its codebooks (206 MB of host
  // memory).
  void keep_draft_pairs() pre(dflash() && !draft_list_);
  dflash::PairView draft_pairs() pre(pairs_.on());
  // The anchor and up to max_drafts drafts verified and their accepted prefix committed in one submission (a plain
  // step when no draft fits); appends the committed ids to output and returns the next anchor.
  uint32_t step_drafted(uint32_t anchor, uint32_t max_drafts, std::vector<uint32_t>& output);
  // One target step of `rows` rows at the position, as the plain and drafted steps run it (the greedy head), every
  // launch timed and printed by its stage (--profile); the rows are left uncommitted.
  void profile_target(std::span<const uint32_t> tokens)
      pre(pending_ == 0 && !tokens.empty() && tokens.size() <= kRows && tokens.size() <= max_len_ - committed_);
  // The draft pass after `anchor`, launch by launch (--profile with the drafter).
  void profile_draft(uint32_t anchor) pre(pending_ == 0 && committed_ > 0 && buffers_.weights.draft);
  // The last one-row step's expert ids, 8 a visit in visit order (--profile's route statistics).
  std::array<uint32_t, 8 * model::Inkling2Desc::visit_count> routes();
  size_t launch_count(uint32_t rows, uint32_t accepted) const {
    return target_launches_[rows - 1] + commit_launches_[rows - 1][accepted - 1];
  }
  uint32_t position() const { return committed_; }
  // A verify of `rows` rows at `pos` takes the deep lists: its full visits' attention on the prompt
  // flash's split form over kVerifySpans key spans (DPAS, every span's work-group busy) in place of kol_attn's rows,
  // whose cost grows with the rows (one fma chain a (head, row) pair). Not bitwise the plain step's attention (q
  // rounded to bf16 for the
  // DPAS, the spans merged): the f32 judge. `b70-serve --deterministic` turns them off (set_deep_lists): a request's
  // rows beside other requests take kol_attn's rows, so alone its verify keeps them too and holds the plain step's bits.
  // On the page pool its full visits then take the row step's form (lone_rows): the same bits as the one-request build.
  // The flash costs about the same at every row count, so the fewer the rows, the deeper it starts: kDeepFrom[rows - 3],
  // the first position of a 3, 4, 5, .. 8-row verify on the deep lists where they are the faster ones, one card's and
  // a tp card's (half the heads); fewer rows never take them.
  static constexpr uint32_t kVerifySpans = 32, kNeverDeep = UINT32_MAX;
  static constexpr std::array<uint32_t, 6> kDeepFrom{kNeverDeep, 32768, 16384, 16384, 16384, 16384},
      kTpDeepFrom{81920, 40960, 40960, 16384, 16384, 16384};
  static void set_deep_lists(bool on) { deep_lists_ = on; }
  static inline bool deep_lists_ = true;
  bool deep_verify(uint32_t rows, uint32_t pos) const {
    return deep_lists_ && deep_attn_ && rows >= 3 && pos >= (tp_.on() ? kTpDeepFrom : kDeepFrom)[rows - 3];
  }
  uint32_t max_len() const { return max_len_; }
  bool drafter() const { return buffers_.weights.draft != nullptr; }
  // The drafter is the DFlash 2 one (loader::Inkling2Checkpoint's `dflash` folder), not the DSpark head.
  bool dflash() const { return desc_.draft.form == model::DFlashForm::Vllm; }
  uint64_t packed_draft_key() const { return weights_.packed_draft_key; }
  bool kv8() const { return kv8_; }
  uint32_t prefill_rows() const { return prefill_rows_; }
  // The id the last prefill's head chose (its argmax over the live vocabulary), what prefill() returned.
  uint32_t head_id() const pre(prefill_logits_) { return ctrl_->out_token[0]; }

  // The prefix cache, runtime::Engine's calls. Every tensor the sizes structs tag (SnapTensor)
  // is stored; control and the drafter's recurrence (NotSnapshotted) are rebuilt from the restored position:
  //   state  the 40 window rings' rows of [pos - 1023, pos) (zeros for positions before 0; the window reads no
  //          older key), the 48 visits' convolution histories, the drafter's two window rings and its last tap row;
  //   kv     positions [begin, end) of the 8 full visits' K and V (int8 codes and fp16 scales under `kv8`) and of
  //          the drafter's full layer.
  // In host order [tensor][slot][rows][row bytes], tensors in SnapTensor order. Each call runs with no step in
  // flight (a pending verify is the caller's to commit first). load_state leaves the engine at `pos` with nothing
  // pending; load_kv follows it for [0, pos).
  static constexpr uint32_t kBlock = 2048;
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  // With a hook, prefill() cuts its chunks at the snapshot points (runtime::prefill_chunk_rows over kBlock, the
  // stride of a chunk wider than a block) and calls the hook on the host after each chunk that ends at a block end
  // before the prompt's end (pos == end_pos; no step in flight unless store-only), then once at the prompt's end (its
  // first id chosen, head_id() readable). Empty: uniform chunks, no call. Several requests: the selected request's hook.
  // `store_only`: a mid-prompt call only stores (save_state, save_kv) and runs once the next chunk is in flight, the
  // state from the block end's shadow image; otherwise it may read the chunk's scratch (--dump-taps' taps).
  void set_block_hook(BlockHook hook, bool store_only = true) {
    block_hook_ = std::move(hook);
    store_only_hook_ = store_only;
  }
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t positions) const;
  void save_state(void* host) pre(pending_ == 0);
  void load_state(const void* host, uint32_t pos) pre(pos <= max_len_);
  void save_kv(uint32_t begin, uint32_t end, void* host) pre(pending_ == 0 && begin <= end && end <= max_len_);
  // Between snap_beside(true) and snap_beside(false) save_state and save_kv return with their device-to-host copies
  // still running on the copy engine, beside whatever the engine is asked to run next; snap_beside_wait() waits for
  // all of them, snap_beside_done() asks whether they ended. Until then the caller leaves the session they read (and the
  // host memory) alone - but for its next prompt call or step, which rewrites the state and no saved K/V row: those wait
  // for the state's copies alone (snap_state_wait).
  void snap_beside(bool on) { snap_beside_ = on; }
  void snap_beside_wait();
  void snap_state_wait();
  bool snap_beside_done();
  void load_kv(uint32_t begin, uint32_t end, const void* host) pre(pending_ == 0 && begin <= end && end <= max_len_);

 private:
  friend struct PrefillTestAccess;
  friend struct ReplayProbeAccess;   // tools/probe/probe_ink_replay.cc
  friend struct RowsProbeAccess;     // tools/probe/probe_ink_rows_step.cc
  friend class TpEngine;
  // `--parallel tp` (TpEngine): card tp.rank's part at its layout (tp_weights'); its weights are not uploaded here -
  // TpEngine streams the checkpoint once into both cards, then calls loaded().
  // `pool` (seqs > 1): several requests on a KV page pool (the public pool constructor's; tp's), max_len its cap.
  Engine(l0::Context& context, const loader::Inkling2Checkpoint& checkpoint, uint32_t max_len, bool draft,
         uint32_t prefill_rows, bool kv8, bool int8_pass, const loader::Inkling2WeightLayout& layout,
         const Tp& tp = {}, const PoolShape& pool = {})
      pre(prefill_rows <= kPrefillRowsMax)
      pre(!int8_pass || kv8)
      pre(pool.seqs <= 1 || pool.cap == max_len);
  void loaded();   // after the upload: the int8 pass's rotated linears, then reset()
  template <class T>
  static void argument(l0::Kernel& kernel, uint32_t index, T value) {
    if constexpr (std::is_pointer_v<T> || std::is_null_pointer_v<T>) kernel.arg_ptr(index, value);
    else kernel.arg(index, value);
  }

  template <class... Args>
  void launch(l0::CmdList& list, const std::string& variant, const char* entry, uint32_t group,
              uint32_t gx, uint32_t gy, Args... args) {
    launch_3d(list, variant, entry, group, gx, gy, 1, args...);
  }

  template <class... Args>
  void launch_3d(l0::CmdList& list, const std::string& variant, const char* entry, uint32_t group,
                 uint32_t gx, uint32_t gy, uint32_t gz, Args... args) {
    auto it = modules_.find(variant);
    if (it == modules_.end()) it = add_module(variant);
    kernels_.push_back(it->second->kernel(entry));
    auto& k = kernels_.back();
    k.group_size(group);
    uint32_t arg = 0;
    (argument(k, arg++, args), ...);
    if (!profile_pool_) return list.launch(k, gx, gy, gz);
    profile_names_.push_back(profile_stage_.empty() ? std::string(entry) : profile_stage_ + " " + entry);
    auto& event = profile_events_.emplace_back(*profile_pool_, uint32_t(profile_events_.size()));
    list.launch(k, gx, gy, gz, &event);
  }
  // A verify list of 2 rows and more and its commit (one card's and tp's, a row step's): a regular list whose
  // independent launches run side by side (l0::CmdList::group), as the plain step's do. The one-row verify lists, the
  // drafted rounds and the drafter's own lists stay in-order lists.
  static l0::CmdList verify_list(l0::Context& ctx, uint32_t rows) {
    return rows >= 2 ? l0::CmdList::regular_grouped(ctx) : l0::CmdList::regular(ctx);
  }
  using Modules = std::map<std::string, std::shared_ptr<l0::Module>>;
  Modules::iterator add_module(const std::string& name);
  // candidates: the greedy head (record_candidate_head) - the plain and drafted steps and a greedy verify; the full
  // head's logits are what read_logits returns.
  // deep: a verify for depth (deep_verify), its full visits' attention on the split prompt flash.
  void record_target(l0::CmdList& list, uint32_t rows, bool candidates = false, bool deep = false);
  std::string deep_attn() const;   // a deep verify's full visits' attention kernel
  // `--parallel tp`: the all-reduce of `rows` fp32 hidden rows in one launch (tp.cl tp_mail) - this card's `part` into
  // the other card's landing, then both cards' parts summed in one order (card 0's first) into `sum`; bounded waits. A
  // 16-row step's crossings use their own landing and counters (TpBuffers' wide ones, laid out for 16 rows). The wire
  // is fp32 at every row count, so a row's sum is the one-row crossing's whatever the list; `bf16_wire` (the DSpark
  // drafter's crossings, which only propose) halves the bytes past one row.
  void record_all_reduce(l0::CmdList& list, uint32_t rows, const void* part, void* sum, bool bf16_wire = false);
  // The all-reduce of a sublayer's rows, then ink_post_conv over the sums (a row step: each row over its request's rows
  // and history) into `out`: the hidden row after the sublayer. One launch (tp_mail_conv, a work-group a strip of
  // columns at every row) at the row counts that have that kernel, else the two; the same bits.
  void record_all_reduce_conv(l0::CmdList& list, uint32_t rows, const void* part, void* sum, const void* history,
                              const void* taps, const void* residual, void* out, void* draft_tap);
  void record_candidate_head(l0::CmdList& list, uint32_t rows);
  StepIo* step_io() const;
  void record_step_inputs(l0::CmdList& list);
  void record_step_outputs(l0::CmdList& list, bool round);
  void build_candidate_head();
  void record_commit(l0::CmdList& list, uint32_t rows, uint32_t accepted, bool on_device = false);
  void set_commit_control(uint32_t rows);
  void record_draft(l0::CmdList& list);
  // `--parallel tp`: the card's first tile and scale of a k-major int8 head cut by rows (its kTpHeadHalf rows from rank
  // x kTpHeadHalf).
  std::pair<void*, void*> head_half(const std::string& name) const;
  void record_draft_context(l0::CmdList& list, uint32_t rows, bool on_device = false);
  // A row step's lists (bound once to request 0's buffers, the requests' strides, the row table and the row step's
  // Control): its target walk over `rows` rows (the full head and argmax), and the commit of every run's accepted rows:
  // the convolution histories, and the DFlash 2 drafter's context.
  // A step of more than kRows rows reads and writes its ids in Control::wide_cur / wide_out.
  void record_rows_target(l0::CmdList& list, uint32_t rows);
  void record_rows_commit(l0::CmdList& list);
  void record_rows_context(l0::CmdList& list, uint32_t rows, std::span<const uint32_t> of);
  // The batched draft's pass over kDraftSeqsRows rows (record_dflash_draft's walk in the SEQS forms) with table `g`:
  // block z is request of[z] (at most kDraftSeqs).
  void record_dflash_draft_seqs(l0::CmdList& list, uint32_t g, std::span<const uint32_t> of);
  // The requests of draft_lists_'s list `g`, a fixed group of them (up to kMaxSeqs requests).
  std::vector<uint32_t> group_of(uint32_t g) const {
    std::vector<uint32_t> of(draft_lists_.lists.at(g).span);
    std::iota(of.begin(), of.end(), draft_lists_.lists[g].first);
    return of;
  }
  // Table `g`'s words: a batched draft's (`commit` false; g the round's pass) or a rows commit's (the g-th kDraftSeqs of
  // its requests), at draft_table_ and in d.seqs
  static size_t table_at(uint32_t g, bool commit) { return (commit * kDraftGroups + g) * kSeqsTableBytes; }
  // The 2-bit head's `scales` argument at `rows` rows of x: past 8 rows its rows' sums by the binary's gemm_sm_rowsum
  // into `table` ([hidden / 64][rows rounded up to 8] fp32, spent before the head's candidates write it), otherwise
  // `head` (layout 3 reads no scales).
  const void* head_scales(l0::CmdList& list, uint32_t rows, const kernels::SmallMTuning& t, const void* head,
                          const void* x, void* table);
  // The last row step's commit, every run's count set (or its request reset): before anything else reads or writes.
  void flush_rows();
  // every run of the last row step committed or dropped (else it throws): whether accepted rows of one are not in the
  // drafter's rings yet
  bool context_left() const;
  // ... its convolution part in two halves: its image from the step's and the runs' accepted rows, then submitted ahead
  // of the next row step's list (submit_rows) or by flush_rows
  void stage_commit();
  // a row step's list, a staged commit ahead of it, `behind` (or null) after it
  void submit_rows(l0::CmdList& list, l0::CmdList* behind, l0::Fence& fence);
  // A list over some requests' rings: its table (the first of a context's), its blocks' requests - a context's block z is
  // of table g + z / kDraftSeqs - and the list, empty until it is recorded.
  struct RingsList {
    uint32_t g = 0;
    std::vector<uint32_t> of;
    std::unique_ptr<l0::CmdList>* list = nullptr;
  };
  RingsList context_to();   // the last row step's context
  RingsList set_list(uint32_t g, uint32_t kind, std::span<const uint32_t> slots, uint32_t size);   // one of sets_'s
  // the drafter's context list of the last row step, and its tables' host image: the accepted rows of each committed run
  // not yet stored, or `none`
  l0::CmdList& context_list();
  void context_table(bool none);
  // The draft behind a row step, a card's part: its lists after the gate (a pass a group of `runs`; `close` ends one
  // recorded now), the tables they copy in (`none`: no request in them), and after its wait the drafts from draft_ids_
  // into the requests' Controls.
  // draft_rows' parts: what takes pass `p`, the `i`-th of those whose tables are filled before the first runs, its
  // table for `runs` (none of them: an empty one; `at`: each run's block in the pass), and its list
  RingsList draft_to(const DraftPass& p, uint32_t i);
  void draft_table(const RingsList& to, std::span<const DraftRun> runs, std::span<const DraftBlock> at);
  // the batched draft's lists (runtime::inkling2::draft_table), and the passes of `runs` by them
  DraftTable draft_lists_;
  template <class Run>
  std::vector<DraftPass> passes_of(std::span<const Run> runs) const {
    std::vector<DraftAsk> asks;
    for (const Run& r : runs) asks.push_back({r.slot, kRows});
    return draft_passes(draft_lists_, asks);
  }
  l0::CmdList& draft_seqs_list(const RingsList& to, std::function_ref<void(l0::CmdList&)> close);
  std::vector<ze_command_list_handle_t> behind_lists(const std::vector<TapDrafter::DraftRun>& runs,
                                                     std::function_ref<void(l0::CmdList&)> close);
  void behind_tables(const std::vector<TapDrafter::DraftRun>& runs, bool none);
  void take_drafts(uint32_t slot);
  void submit_behind();
  void release_draft(bool empty);
  // Under `--deterministic` (no deep lists) on the page pool, a request's own verify of 2+ rows runs its full visits'
  // attention on the row step's form (attn_rows) over a one-run row table, which its list copies from rows_host_ -
  // lone_rows writes that table for the selected request's `m` rows from `pos`, after flush_rows, before the replay.
  bool lone_rows_attn(uint32_t m) const { return pool_ && !deep_lists_ && m > 1; }
  void lone_rows(uint32_t pos, uint32_t m);
  // A row step's checks, pages, row table and pending runs, and its list (recorded once a row count, ended by
  // `close`): verify_rows submits it; TpEngine both cards' together.
  l0::CmdList& rows_step(std::span<const RowRun> runs, std::function_ref<void(l0::CmdList&)> close);
  // The selected request's rows of the last row step dropped: a commit of none (reset, load_state); every request's
  // (drop_all_runs: after a failed tp crossing, nothing of the step is committed).
  void drop_row_run();
  void drop_all_runs();
  // a row step that was recorded or prepared but never submitted: its requests stand where they stood before it
  void undo_rows_step();
  // Every buffer zeroed and the page table emptied: the first reset, and tp's recovery once every request is reset.
  void zero_all();
  // The selected request's pages for positions [from, upto) before a step writes them (take_pages); throws with
  // nothing written when the pool cannot cover them.
  void need_pages(uint32_t upto, const char* what, uint32_t from);
  void need_pages(uint32_t upto, const char* what) { need_pages(upto, what, committed_); }
  // a kept list while it is recorded: dropped when the recording throws, so the next call records it anew
  struct Recording {
    std::unique_ptr<l0::CmdList>& list;
    const int thrown = std::uncaught_exceptions();
    ~Recording() {
      if (std::uncaught_exceptions() > thrown) list.reset();
    }
  };
  // restores the selected request when a call that selects others leaves (by a throw too)
  struct KeepSelected {
    Engine& e;
    const uint32_t slot;
    ~KeepSelected() { e.select(slot); }
  };
  void write_table(uint32_t slot, uint32_t index, uint32_t n);
  void copy_rows(uint32_t src_row, uint32_t dst_row, uint32_t n);
  // The selected request's buffers (view_), and swapping its host-side state in and out of seqs_.
  void bind(uint32_t slot);
  void zero_slot();
  void give_back(uint32_t keep);   // its pages behind the first `keep`, the rows it wrote there zeroed
  // the DFlash 2 drafter (dflash()): the block of 8 rows at ctrl pos (the anchor, 7 mask rows) through its
  // five layers, the target's int8 head over rows 1..7, the top 16 raw logits and the selector's capped walk - the
  // drafts into ctrl cur_token[1..7], the readback after the draft control; and the context of `rows` committed rows
  // from their tap rows (fc, hidden_norm, each layer's k || v, k_norm + RoPE into its ring slot pos % 2048, the
  // draft control's proj_pos / proj_n).
  void record_dflash_draft(l0::CmdList& list);
  void record_dflash_context(l0::CmdList& list, uint32_t rows);
  // The prompt chunk's rows at or after prefill_end_ - 2048 (the rings' reach), chunk-wide on pf_gemm.
  void record_dflash_prompt_context(l0::CmdList& list, const PrefillChunk& chunk, const PrefillBuffers& s,
                                    uint32_t row0 = 0);
  void record_prefill_chunk(l0::CmdList& list, const PrefillChunk& chunk, const uint32_t* ids, bool head);
  // A pass's head (prefill_runs): the unembedding of the normed row `row` of `s`, the argmax into the selected
  // request's Control at the prompt's end `end`; waited for.
  void head_from_row(const PrefillBuffers& s, uint32_t row, uint32_t end);
  // One prompt chunk's walk, recorded in parts: under `--parallel tp` a part ends where an all-reduce crosses (after
  // o_proj, after the experts' sum); on one card the chunk is one part. `s` is the chunk's scratch (tp
  // runs two chunks in flight, each with its own), `quantized` its int8 pass's cached input.
  // The selected request's device state: its Control, its rings', histories' and drafter rings' byte offsets in their
  // buffers, its draft control and StepIo, its slice of the page table (null: one request, contiguous full visits).
  struct View {
    Control* ctrl = nullptr;
    size_t ring = 0, conv_kv = 0, conv_h = 0, draft_ring = 0;
    std::byte* dctl = nullptr;
    StepIo* io = nullptr;
    const uint32_t* pages = nullptr;
  };
  // A prompt pass of several requests (prefill_runs): one request's rows [row0, row0 + rows) of the pass, at its
  // positions, its buffers (`view`) and `end`, where its drafter goes on from next, which its rings reach back from: at
  // the rows' end or past it (PrefillRunIn::reach), so the request's position is position + rows.
  struct PassRun {
    uint32_t row0 = 0, rows = 0, position = 0, end = 0;
    View view;
    const PromptMedia* media = nullptr;   // the request's images, or null
  };
  // ink_mix / ink_ctrl (runtime/prefill/fp32_operands.h): a glue stream's bf16 rows (activ 0..2) whose int8 rows and
  // scales the glue wrote itself from the fp32 value (its `_Q` build); the linears reading that stream take them, no
  // quantiser.
  struct GlueRows {
    const void* input = nullptr;
    const void* xq = nullptr;
    const void* xs = nullptr;
    uint32_t per = 1;   // scales a row: 1, or a 64-k group's (the experts' rows, `_Q64`)
  };
  struct PrefillWalk {
    PrefillChunk chunk;
    const uint32_t* ids;
    bool head;
    PrefillBuffers* s;
    std::vector<PassRun> runs;   // several requests (empty: the selected one's chunk)
    size_t visit = 0;
    uint32_t phase = 0;   // the visit's next part: 0 its attention, 1 its experts, 2 the rest of the visit
    bool gathered = false;   // tp, a split chunk: the part's glue ran and its rows crossed (the part's linears next)
    bool sent_first = false;   // tp, a split chunk: the other card's rows of the experts' sum are recorded
    const l0::SyncEventPool* late_rows = nullptr;   // tp: the k and v linears' rows arrive with its event `late` (Crossing::late)
    uint32_t late = 0, card = 0;
    void *current = nullptr, *next = nullptr, *midpoint = nullptr, *prev_midpoint = nullptr;
    uint32_t finished = 0;
    const void* quantized = nullptr;
    std::array<GlueRows, 3> glue_q{};
    bool done = false;
  };
  // tp: an all-reduce (`part` set) or, on a chunk whose glue rows the cards split (tp_split_rows), the gather of the
  // glue's output: this card's rows of each range written into the other card's same place.
  struct Crossing {
    const void* part = nullptr;   // this card's rows (fp32 [rows][hidden])
    void* sum = nullptr;          // where both cards' rows go, card 0's first
    uint32_t rows = 0;
    // A split chunk's all-reduce: card 0 sums the rows [0, half) and the last three (the commit's histories), card 1
    // the rows from half - 3 (its first rows' convolutions read the three before). 0: every row on both.
    uint32_t half = 0;
    int32_t mlp_visit = -1;   // the experts' all-reduce of this walk visit
    // (this card's rows, bytes): the glue's bf16 streams (and their int8 rows and scales under the `_Q` glue), the
    // route rows
    std::array<std::pair<const void*, size_t>, 10> gather{};
    uint32_t ranges = 0;
    // The ranges from here on are read only by the k and v linears: they cross last and are waited for there.
    uint32_t late = 0;
    bool has_late() const { return late && late < ranges; }
    // The all-reduce of the experts: `part` holds the rows the other card sums; recording the walk again adds the rest
    // while they cross.
    bool more = false;
  };
  // The rows of a split chunk's all-reduce (first, count) that card `rank` sums: the ones its glue and commit read
  // (`half`). The other card sends it those.
  static std::array<std::pair<uint32_t, uint32_t>, 2> tp_sum_rows(uint32_t rows, uint32_t half, uint32_t rank) {
    if (rank == 0) return {{{0, half}, {rows - 3, 3}}};
    return {{{half - 3, rows - half + 3}, {0, 0}}};
  }
  // tp: the first row of a prompt chunk's glue that card 1 runs (card 0 the rows before it), 0 when the chunk is
  // too short to split: whole 8-row groups (ink_prefill_controller's), at least 64 rows.
  static uint32_t tp_split_rows(uint32_t rows) { return rows >= 64 ? rows / 2 / 8 * 8 : 0; }
  // The rows of `run`'s images over the chunk's embedding rows at `x` (fp32 [rows][hidden]): each block of image
  // tokens staged as fp32 in media_stage_, after the rows the pass staged before it, and copied on `list` after the
  // embedding's launch.
  void inject_media(l0::CmdList& list, void* x, const PassRun& run);
  // A prompt pass starts: media_stage_ holds `rows` image rows (media_rows of its runs), staged from its start.
  void begin_media_stage(uint64_t rows);
  PrefillWalk prefill_walk(const PrefillChunk& chunk, const uint32_t* ids, bool head, PrefillBuffers& s);
  // The walk up to its next all-reduce (returned; the next part starts after its sum is in place) or to its end.
  std::optional<Crossing> record_prefill_part(l0::CmdList& list, PrefillWalk& walk);
  // tp: right after the visit's experts' all-reduce and convolution (a part's first launches), the visit's slots of
  // the state a snapshot stores, copied into `shadow` (the state buffers' images, Buffers::tp_shadow) - before the
  // chunk after it rewrites them. `visit` the walk's index.
  void record_visit_shadow(l0::CmdList& list, uint32_t visit, uint32_t shadow);
  // One card: the state a snapshot at `pos` stores (state_runs'), copied into the shadow image in the host's layout at
  // a mid-prompt block end's chunk end - the chunk after it runs while the hook stores the image.
  void record_state_shadow(l0::CmdList& list, uint32_t pos);
  // The offset of tensor t's image in one tp shadow (the state tensors' buffers whole, in SnapTensor order).
  size_t shadow_image(SnapTensor t) const;
  // The prompt pass's linear, on the walk's scratch (pf_) and its cached int8 input (quantized_).
  void prefill_linear(l0::CmdList& list, const std::string& name, uint32_t rows, const void* input, void* output);
  void rotate_int8_linears();
  void make_s4_experts();
  void copy_logits(uint32_t row, std::span<float> out);
  dflash::PairHost pairs_;   // keep_draft_pairs
  size_t hid_bytes(uint32_t rows) const;   // the selector's projection of `rows` rows, its slices one after another
  std::unique_ptr<TopLogits> top_;   // read_top_logits' kernels (made and warmed at load)
  StepTopLogits step_top_;           // rows_top's
  bool rows_top_ = false;
  // The candidates' list behind a row step of `rows` rows, null without rows_top.
  l0::CmdList* rows_top_list(uint32_t rows);
  void report_profile(const std::string& what, double wall);
  void profile_list(const std::string& what, std::function_ref<void(l0::CmdList&)> record);
  void linear(l0::CmdList& list, const std::string& name, uint32_t rows, const void* input, void* output);
  const void* weight(const std::string& name) const;
  // One contiguous range of a buffer in a snapshot's host order; `zero`: positions before 0 (state only).
  struct SnapRun {
    l0::Mem* mem;
    size_t offset, bytes;
    bool zero;
  };
  std::vector<SnapRun> state_runs(uint32_t pos) const;
  std::vector<SnapRun> kv_runs(uint32_t begin, uint32_t end) const;
  l0::Mem* snapshot_buffer(SnapTensor t) const;

  // A request's host-side state while another is selected (select swaps it with the members it shadows).
  struct Seq {
    std::array<std::array<std::array<std::unique_ptr<l0::CmdList>, kRows>, 2>, 2> target;
    std::unique_ptr<l0::CmdList> draft_list, plain;
    std::array<std::array<std::unique_ptr<l0::CmdList>, kRows>, kRows> commits;
    std::array<std::unique_ptr<l0::CmdList>, kRows - 1> rounds, deep_rounds;
    std::array<size_t, kRows> target_launches{};
    std::array<std::array<size_t, kRows>, kRows> commit_launches{};
    uint32_t committed = 0, pending = 0, written = UINT32_MAX;
    bool prefill_logits = false;
    int32_t row_run = -1;   // its run in the last row step, uncommitted (rows_runs_)
    BlockHook block_hook;
    std::shared_ptr<const PromptMedia> media;
  };
  void swap_seq(Seq& s);

  l0::Context& ctx_;
  const model::Inkling2Desc desc_;
  const loader::Inkling2WeightLayout weights_;
  const uint32_t max_len_;
  const uint32_t prefill_rows_;
  const bool kv8_;
  const bool int8_pass_;
  const Tp tp_;
  Buffers buffers_;
  Control* ctrl_;
  l0::Queue queue_;
  Modules modules_;
  std::vector<l0::Kernel> kernels_;
  std::array<std::array<std::array<std::unique_ptr<l0::CmdList>, kRows>, 2>, 2> target_;   // [candidates][deep]
  std::unique_ptr<l0::CmdList> draft_list_;
  std::array<std::array<std::unique_ptr<l0::CmdList>, kRows>, kRows> commits_;
  std::array<std::unique_ptr<l0::CmdList>, kRows - 1> rounds_, deep_rounds_;   // step_drafted's list a draft count
  std::unique_ptr<l0::CmdList> plain_;                            // append's
  bool deep_attn_ = false;
  std::array<size_t, kRows> target_launches_{};
  std::array<std::array<size_t, kRows>, kRows> commit_launches_{};
  uint32_t committed_ = 0, pending_ = 0;
  // the positions any step or restore has written since the last reset (a verify's tentative rows too);
  // all of them before the first reset (the allocation's contents are unknown).
  uint32_t written_ = UINT32_MAX;
  BlockHook block_hook_;
  std::shared_ptr<const PromptMedia> media_;   // the selected request's images (set_media), or null
  // The prompt pass's image rows, fp32 back to back in host memory: a pass records all its chunks before it waits, so
  // each chunk's rows stay until the pass ends. One allocation, grown to the largest pass's image rows and kept.
  std::unique_ptr<l0::Mem> media_stage_;
  uint64_t media_staged_ = 0;   // the rows the pass has staged
  // inside a mid-prompt hook save_kv appends its copies here (the copy engine) and returns; they run beside
  // the next chunks (the positions they read are final) and are joined before prefill() returns.
  bool overlap_kv_ = false;
  std::unique_ptr<l0::CmdList> kv_store_;
  // the snapshots' copies outside such a hook (the copy engine, lazy; tp: each card's); snap_beside_: snap_beside
  // The K/V rows have a list of their own: no later call rewrites them, so a call waits for the state's alone.
  std::unique_ptr<l0::CmdList> snap_end_, snap_rows_;
  l0::CmdList& snap_end();
  l0::CmdList& snap_rows();
  bool snap_beside_ = false;
  // one card, inside a store-only mid-prompt hook: save_state reads the shadow image (record_state_shadow), which
  // shadowed_ signals written.
  bool store_only_hook_ = true, shadow_ = false;
  std::unique_ptr<l0::SyncEvent> shadowed_;
  bool prefill_logits_ = false;
  uint32_t prefill_end_ = 0;   // the prompt being recorded ends here (the DFlash 2 drafter's in-window rows)
  // The selected request's drafter rings emptied where a prompt call from `base` leaves rows out of them, for a drafter
  // that goes on at `to` (runtime/tap_staging.h).
  void empty_rings(uint32_t base, uint32_t to);
  // prefill_runs' ending runs, for prefill_head: each slot's prompt end and its head row of the pass (row UINT32_MAX:
  // none; the single run's head ran in its walk, `first` its id).
  struct PassHead {
    uint32_t end = 0, row = UINT32_MAX, first = 0;
    bool walked = false;
  };
  std::vector<PassHead> pass_heads_;
  bool trace_prelude_ = false;
  // B70_PREFILL_PROFILE=2: every prompt-pass launch timed and named by its stage.
  std::unique_ptr<l0::EventPool> profile_pool_;
  std::vector<l0::Event> profile_events_;
  std::vector<std::string> profile_names_;
  std::string profile_stage_;
  // The int8 pass's rotated linears by weight name: (offset in buffers_.weights.prompt_int8, K, N, the stored
  // columns); and the input whose quantised rows int8_rows holds (cleared where the rows are rewritten).
  struct RotatedLinear {
    size_t offset;
    uint32_t K, N, columns;
  };
  std::map<std::string, RotatedLinear> int8_linears_;
  // Two cards' int8 pass: each NVFP4 layer's gate||up as its rotated s4 copy (in buffers_.weights.prompt_experts), or
  // null.
  std::array<const void*, model::Inkling2Desc::layers> s4_experts_{};
  const void* quantized_ = nullptr;
  // ink_mix / ink_ctrl: the streams whose int8 rows the glue wrote (GlueRows); cleared with quantized_ and wherever
  // int8_rows is rewritten.
  std::array<GlueRows, 3> glue_q_{};
  PrefillBuffers* pf_ = nullptr;   // the scratch of the walk being recorded
  // `--parallel tp`: the other card's landing (its TpBuffers::tp_landing, written by this card's tp_mail) and the
  // waits' bound in flag loads; TpEngine sets both before any list is recorded.
  void* peer_landing_ = nullptr, *peer_landing_wide_ = nullptr;
  // Several requests: the pool, the host page table ([slot][cap_pages_]), each request's state (the selected one's in
  // the members above), the full visits' rows a visit (max_len_ with one request, the pool's positions with several).
  std::optional<KvPool> pool_;
  std::vector<uint32_t> pages_;
  uint32_t cap_pages_ = 0, kv_rows_ = 0, cur_ = 0;
  std::vector<Seq> seqs_;
  int32_t row_run_ = -1;   // the selected request's (Seq::row_run)
  View view_;
  size_t ring_stride_ = 0, conv_kv_stride_ = 0, conv_h_stride_ = 0, draft_ring_stride_ = 0;   // bytes a request
  // The row step: its lists (rows_target_[m - 1], and rows_many_ for a step of more than kMaxSeqs requests, whose
  // attention launches a run for each: what a step of fewer costs does not depend on slots()), its Control and StepIo (after the requests'), the row table's host
  // image, the 16-row step's ids (wide_cur's then wide_out's image), the last step's runs awaiting their commit
  // (slot, first row, rows, accepted - 0 until committed or reset).
  std::array<std::unique_ptr<l0::CmdList>, kStepRows> rows_target_, rows_many_, rows_context_;
  std::unique_ptr<l0::CmdList> rows_commit_;
  std::array<std::unique_ptr<l0::CmdList>, kDraftGroups> draft_seqs_;   // up to kMaxSeqs requests: a group's batched draft
  // past kMaxSeqs requests: the sets of requests the batched drafts and the rows commits' contexts are recorded over, a
  // set's list at its entry (more are kept than two rounds run, so no list still running is recorded over)
  std::optional<RequestSets> sets_;
  std::vector<std::unique_ptr<l0::CmdList>> set_lists_;
  uint32_t* draft_table_ = nullptr;   // the batched draft's row tables' host image, then the rows commit's (table_at)
  Control* rows_ctrl_ = nullptr;
  StepIo* rows_io_ = nullptr;
  BatchRow* rows_host_ = nullptr;
  uint32_t* rows_wide_ = nullptr;
  const uint32_t* rows_out() const { return rows_io_->n_active > kRows ? rows_wide_ + kStepRows : rows_io_->out_token; }
  struct PendingRun {
    uint32_t slot, first, rows, accepted;
    bool done;
    bool stored = false;   // its accepted rows are in the drafter's rings (context_table)
  };
  std::vector<PendingRun> rows_runs_;
  struct CommitImage {   // the committed step's count and row table, as rows_commit_ copies them in
    StepIo io;
    BatchRow rows[kStepRows];
  };
  std::unique_ptr<l0::Mem> commit_image_;
  bool commit_staged_ = false;
  // The Controls the batched draft writes its ids into, a request each, in host memory: the requests' own are shared
  // memory, which a list waiting on the card must not name while the host writes it.
  std::unique_ptr<l0::Mem> draft_ids_;
  std::vector<uint32_t> anchors_ = {0};   // set_anchor, a request each
  HeldDraft held_;
  std::unique_ptr<l0::Gate> gate_;
  l0::Gate* closed_ = nullptr;   // the gate a draft waits at on this card (tp: the pair's, on the lead card): copy_logits
  std::optional<l0::Fence> rows_fence_, held_fence_;   // a row step's submission, the draft's behind it
  bool rows_top_read_ = false;   // rows_top_read
  bool recording_rows_ = false;   // record_target is recording the row step's walk
  uint32_t recording_runs_ = 0;   // ... for a step of up to this many requests
};

}  // namespace runtime::inkling2
