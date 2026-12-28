#pragma once
#include "runtime/prefill_chunks.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdint>
#include <functional>
#include <limits>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <shared_mutex>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "loader/qwen4exp_loader.h"
#include "runtime/buffer_sizes.h"   // KvCache (device-free)
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/held_draft.h"
#include "runtime/kv_pool.h"
#include "runtime/memory_plan.h"
#include "runtime/pipeline_link.h"   // PipelineOptions
#include "runtime/prompt_call.h"
#include "runtime/prompt_media.h"
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"   // ListSpec, MtpBinding
#include "runtime/qwen4exp/qwen4exp_ple_stage.h"
#include "runtime/tap_drafter.h"
#include "runtime/top_logits.h"

// Qwen3.8-Flash-Next's decode loop - runtime::Engine's contract (KolibriEngine's arrangement) on one
// card: it owns the weights (loader::load_qwen4exp's part, the PLE table in host USM), one Qwen4ExpBuffers and one
// captured list, and a token is a replay of the list. A prompt is fed one id per replay (`ingest`); the prefill, the
// snapshots and MTP are added on top. Two cards are Qwen4ExpTpEngine (runtime/qwen4exp/qwen4exp_tp_engine.h).
//
// **At construction:** the PLE hash constants (multipliers, head sizes, offsets - the descriptor's, which the
// loader held equal to the checkpoint's I64 tensors) are written to the card, and the PLE table's host
// ranges are read back BY THE DEVICE (q4_ple_check: the first u64 of every 2 MiB page through the pointer table)
// against the page words the loader recorded - a mismatch throws naming the range and the page (an aliased or
// unmapped host page: the xe hazard). With the expert tier's table, the device
// reads sampled words of every routed block through its table (q4_expert_check: every 2 MiB page of every VRAM arena
// and host mirror) against the checkpoint's - a mismatch throws naming the layer, expert and block.
//
// **The DFlash drafter** (`--spec dflash`, in place of the MTP head): the drafter (runtime/tap_drafter.h, borrowed)
// lives on the card beside the output head, its draft list bound to the card's Control and the target's embedding
// (host RAM) and head. The verify lists at M = 1..4 (no head's KV pass) tap layers tap_layers()'s outputs into its
// taps() rows; commit(j, t) replays its projection of rows 0..j; draft_tap(k, T, seed) replays its draft list and
// leaves the drafts in cur_token[1..k]. With it ingest() and generate() run verify(0) + commit(0) per id (pos 0
// included), prefill() taps the call's last window() positions into a staging and projects each chunk's rows once
// the card has finished it (before the chunk's hook), and the snapshots carry the ring after the state.
//
// **The injected run** (debug input): set_injected_selection(true) switches every replay to a
// second capture whose QSA layers read their lists from host-USM rows the caller writes before each
// replay (injected_list), without q4_qsa_score / _select; its launch count is injected_launches().
namespace runtime::qwen4exp {

// prefill() and its accessors are DEFINED in b70_qwen4exp_prefill (runtime/qwen4exp/
// qwen4exp_prefill_engine.cc), not in b70_qwen4exp_runtime - KolibriEngine's arrangement (runtime/kolibri/
// kolibri_engine.h): a target that never prefills links what it always linked; one that does links
// b70_qwen4exp_prefill. The prefill state is lazy (allocated by the first prefill or prepare_prefill), so a
// decode-only engine holds exactly what it did.
struct Qwen4ExpPrefillState;   // runtime/qwen4exp/qwen4exp_prefill_engine.cc

class Qwen4ExpEngine {
 public:
  // `ctx` is the card's context; `model` was loaded onto it (Q4Placement::one) at `max_len`. debug_tap: the
  // per-layer H copy the partial-forward gate reads.
  // `cap`: the plain step's and the verify lists' capture override - tests and probes only
  // (CaptureOptions::force_linear Gemv binds the earlier gemv / gemv_i8w at every M; the default binds gemm_sm at
  // M >= 2 and at one row where the shape is built there, runtime::gemv_kind, kernels::pool_plain_tuning).
  // cpu_experts (b70-decode / b70-serve --host-experts auto|gpu|cpu): Adaptive (auto) computes the host-memory
  // experts on the CPU where the startup measurement says it is faster; All (cpu) on the CPU always; Off (gpu) reads them
  // over PCIe.
  // model.desc.seqs (b70-serve --max-num-seqs, up to kMaxSeqsCard): that many requests' state - each its own buffers (the
  // persistent group and the decode scratch at max_len), head buffers, and captured lists;
  // select() picks the one every call below acts on. 1: one request. Above 1 their KV is one page pool
  // (the KV page pool below): each request reads and writes its positions through its page table.
  //
  // **The KV page pool** (several requests): the card holds one Qwen4ExpPool - its QSA layers' K / V, scales and
  // indexer keys, the MTP head's - of pool_pages(desc, max_len) pages of kKvPage positions; a host runtime::KvPool
  // hands them out. A request takes the pages a call writes before it runs - a step (plain, verify, the 16-
  // and 8-row lists: up to pos + its rows), a draft chain (up to pos + k: the head's rows), a prefill (the call's
  // positions), load_kv (up to end) - its new table entries written to the card first, and throws with nothing
  // written when the pool cannot cover them (never at the default pool: every request's pages at the cap). reset()
  // gives the request's pages back, each zeroed below the positions it wrote (as a fresh request's KV is zero). Each
  // list of the request binds the paged binaries over its table (runtime/qwen4exp/qwen4exp_capture.h), so a request
  // alone computes what the one-request engine computes, bit for bit; snapshots keep their host layouts.
  // `drafter` (null: none): the DFlash drafter on the card (its buffers at max_len), borrowed - it must outlive
  // the engine; the model is loaded without the MTP head. Attach its draft list afterwards (control_block(), the
  // embedding and the head). Several requests: a drafter session each (its ring, taps, control block and lists;
  // TapDrafter::add_turn_sessions), so attach each request's draft list too - request r selected, its control_block()
  // (dflash::DFlashDrafter::attach_sessions).
  Qwen4ExpEngine(l0::Context& ctx, loader::Q4LoadedModel model, uint32_t max_len,
                 bool debug_tap = false, const PipelineOptions& opt = {}, const CaptureOptions& cap = {},
                 CpuExperts::Mode cpu_experts = CpuExperts::Mode::Off, TapDrafter* drafter = nullptr,
                 const CpuExperts* cpu_pool_of = nullptr);
  ~Qwen4ExpEngine();
  Qwen4ExpEngine(const Qwen4ExpEngine&) = delete("an engine owns card memory and lists; pass it by reference");
  Qwen4ExpEngine& operator=(const Qwen4ExpEngine&) = delete("an engine owns card memory and lists; pass it by reference");

  // The request every other call acts on (0 after construction); each request's verify pending its commit, its
  // position and its pending id stay its own.
  void select(uint32_t seq);
  uint32_t selected() const { return seq_; }
  // Two requests in flight: the calling thread's calls act on request `seq` from now on, whatever is selected. Each
  // request's calls then run on its own thread, two requests' steps at once (their lists on their own queues: each
  // card runs whichever request's half is ready); a prefill waits for every step in flight and holds the others back
  // until it ends (its scratch is shared, and between prefills lent to the expert tier).
  void bind(uint32_t seq);
  uint32_t seqs() const { return uint32_t(seqs_.size()); }
  // The KV page pool (0 pages: one request, no pool): its pages, those free, those request `seq` holds (its positions'
  // order, the host table), and (tests) request `seq`'s table as the card holds it, its first pages_held entries.
  uint32_t kv_pool_pages() const { return pool_ ? pool_->pages_total() : 0; }
  uint32_t pages_free() const;
  uint32_t pages_held(uint32_t seq) const;
  // The bound / selected request's pages up to position `upto` (b70-serve's scheduler takes them before a prompt
  // chunk or a step writes there): false - nothing taken - when the free pages do not cover them.
  bool take_pages(uint32_t upto);
  // The selected request's pages past those of positions [0, upto) go back to the pool, zeroed as reset() does; its rows
  // below stay (a prompt that goes back to `upto`, its state loaded there).
  void keep_pages(uint32_t upto);
  // The pool's growth into the expert cache (desc.pool_borrow segments of desc.pool_seg pages; Qwen4ExpPool's
  // `elastic`): borrow_pages moves the expert tier out of the next segment (its rows back to the host mirrors)
  // and adds its pages to the pool, zeroed - false at the ceiling; give_back_pages returns the last segment borrowed
  // when none of its pages is held - false, nothing changed, otherwise - and starts its experts' copy in on the copy
  // engine beside the next steps (their rows move once it has landed: Q4LendState::lend before a step, or
  // settle_experts). Both wait for every step and prompt list first. pages_in_last(seq): request seq's pages in that segment.
  bool borrow_pages();
  bool give_back_pages();
  uint32_t pages_borrowed() const;
  uint32_t pool_ceiling() const;
  uint32_t pages_in_last(uint32_t seq) const;
  std::vector<uint32_t> pool_pages_of(uint32_t seq) const;
  std::vector<uint32_t> read_page_table(uint32_t seq);

  // Zeroes the persistent group (control, KV, indexer keys and tails, GDN state and rings, the PLE rings); clears a
  // failed prefill.
  void reset();
  // reset() and the expert tier back to the load's: the prefill scratch's lent experts as the load left them
  // (POST /v1/control/reset, b70-decode's --prefill-length list)
  void reset_to_load();
  // Waits for the experts copied into the idle prefill scratch after a prompt (the fill: ~4.6 GB a Flash-Next tp card)
  // and points the table rows at them: the steady decode state at once. A cost measure runs after it - the steps
  // during the fill read several times the host-memory experts.
  void settle_experts();
  // The host-memory experts' CPU route (--host-experts auto or cpu, where some layer has a host mirror) of the
  // selected request (each request has its own: two in flight hand off at once); null without.
  CpuExperts* cpu_experts() { return q().cpu.get(); }
  // The selected (bound) request's images (runtime/prompt_media.h; a model loaded with its vision tower takes them -
  // Flash-Next or Qwen4-35B-A3B with Qwen4ExpDesc::mrope - every other throws), held for every later prefill, ingest
  // and step of the request until the next set_media - reset(), reset_to_load() and load_state() keep them. A prefill
  // starting at `base` reads the positions of tokens [base - base % 4, end) (the indexer's group start before the
  // chunk) and the rows overlapping [base, end), wherever a prefix cache restore left base; a step ropes its token at
  // p + the media's shift. null: positions are the index again. A prompt that ends inside an image's tokens (or whose last
  // group does) is refused by prefill(), and ingest() refuses a token that is not text after the last image: only
  // prefill() reads rows and per-token positions.
  void set_media(std::shared_ptr<const PromptMedia> m);
  const PromptMedia* media() const { return q().media.get(); }
  // One replay per id; ids must be < vocab. pos advances by ids.size().
  void ingest(const std::vector<uint32_t>& ids);
  // Greedy-generates n ids (Engine::generate's contract: id i is the previous fence's, the (n+1)-th is left
  // pending in cur_token).
  std::vector<uint32_t> generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token = {});
  void set_token(uint32_t id);
  uint32_t pending() const;
  uint32_t vocab() const { return model_.desc.vocab; }

  // --- the injected run (debug) -----------------------------------------------------------------
  // On: every following replay runs the injected capture (built on first use); off: the normal one.
  void set_injected_selection(bool on);
  bool injected() const { return injected_; }
  // QSA layer qsa_index's host-USM row (kM = 1): positions [0, count), the count at word kCountWord. The caller
  // writes it before each replay.
  uint32_t* injected_list(uint32_t qsa_index);
  size_t injected_launches() const;

  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }

  // bf16 [layers][10240] of the last replay (debug_tap).
  std::vector<uint16_t> read_debug_H();
  // Qwen4-35B-A3B's DFlash taps, [tap][hidden] from each tap's next layer (debug_tap).
  std::vector<uint16_t> read_debug_dflash();
  // fp32 [layers][router_n] of the last replay: each MoE layer's router GEMV output before q4_route's bf16 rounding
  // (debug_tap; a MoE model).
  std::vector<float> read_debug_router();
  // u32 [layers][32]: every layer's route row of the last replay (kernels::qwen4exp::route).
  std::vector<uint32_t> read_routes();
  // of the last plain step's routed experts, those read from host memory (step_misses) - a sample off the timed path.
  uint32_t read_step_misses();
  // QSA layer `layer`'s selection of the last replay: positions [0, count) then the count (count + 1 words).
  std::vector<uint32_t> read_selection(uint32_t layer);
  // fp32 [qsa layers][2]: the 512th / 513th block scores of the last replay (+INF / -INF without a cut).
  std::vector<float> read_selection_diag();
  // fp32 [max_len / 4]: row 0's block scores of the last replay in the LAST QSA layer (the QSA layers share the
  // scores row, so only the last one's survive) - the prefill test's selection judge.
  std::vector<float> read_last_qsa_scores();
  // u64 [16]: the PLE row ids of the last replay (the golden set's ple.ids row).
  std::vector<uint64_t> read_ple_ids();
  // fp32 [vocab]: the last replay's logits.
  std::vector<float> read_logits();
  void read_logits_into(float* host);
  // bf16 [count][2][256] of QSA layer `layer`'s K (or V) for positions [first, first + count) (--kv-cache int8: the
  // int8 codes, two a word).
  std::vector<uint16_t> read_kv(uint32_t layer, uint32_t first, uint32_t count, bool v);
  // Every persistent byte of layer `layer` (QSA: K, V, the indexer keys and the tail ring; GDN: the state and
  // the conv ring) and, on the PLE layer, the PLE rings after them (the comparisons).
  std::vector<uint8_t> read_layer_state(uint32_t layer);
  Control control() const;

  MemoryComponents memory_use() const;
  std::string memory_line() const;

  uint32_t pos() const;
  uint32_t max_len() const { return max_len_; }
  size_t launches() const;
  const loader::Q4LoadedModel& model() const { return model_; }
  const CapturedStep& step() const;
  // Probes only: the decode list rebuilt with a timestamp event a launch, replayed `replays` times (each
  // replay decodes one id, pos advances); returns each launch's mean device time in us, walk order (step().labels).
  std::vector<double> profile_decode(uint32_t replays);
  // The PLE table's device read-back at construction: pages checked (q4_ple_check).
  size_t ple_pages_checked() const { return ple_pages_checked_; }
  // --n-gram-location ssd (the model loaded with its PLE reader): every step's PLE q rows are read from the drive right before
  // its submit (the request's Q4PleStage; the rows whose ids exist earlier - the next token at commit, each draft as it
  // is made - are read ahead), and each prompt chunk's before its walk. On: after every step the card's ids_out rows
  // are read back and compared with the ids the host read (b70-decode's check; one small copy a step) - steps
  // compared and those that differed.
  void check_ple_ids(bool on) { ple_check_ = on; }
  std::pair<uint64_t, uint64_t> ple_id_checks() const { return {ple_checked_, ple_mismatched_}; }
  // The expert tier's device read-back at construction (the table form): block words read through the card's
  // table and held to the checkpoint's (q4_expert_check over loader::Q4DevicePart::check_*); 0 in the direct form.
  size_t expert_words_checked() const { return expert_words_checked_; }

  // --- prefill (defined in b70_qwen4exp_prefill) --------------------------------------------------------
  // Runs `ids` from the current pos in chunks of `chunk` (0 = prefill_chunk(ids.size())) through qwen4exp_prefill.h's
  // walk, then decode's head on the last row: leaves pos += ids.size() and the first
  // generated id pending in cur_token (Engine::prefill's contract). The state it writes (KV, compressed keys and tail
  // rings, GDN state and conv rings, the PLE rings) is decode's to a cosine bar (the GEMMs' sum orders, the chunked GDN,
  // the flash walks), not bitwise. A prompt may be continued by another prefill. A chunk that does not finish within
  // the bound throws naming it and marks the engine until reset(). With injected() on, the sparse rows read the lists set_prefill_injector's callback writes before
  // each chunk (q4_qsa_score / _select not launched).
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0);
  // Several requests' prompt pieces in ONE pass (qwen4exp_prefill.h prefill_pass): run i is request runs[i].slot's next
  // runs[i].n ids from its pos; `last`: they end its prompt. Per run the set-up prefill() does (its buffers claimed,
  // its pages taken, its GDN rows flushed, its pending verify dropped, its n-gram rows staged), the pass over every
  // run's rows (each run's MTP head pass, and the DFlash drafter's taps of its rows inside the window of its end,
  // projected into its session's ring after the call), then each run's state as prefill() of its ids leaves it (a run
  // that does not end its prompt: its pos + n). A run that ends its prompt has its first id from prefill_head(slot),
  // each before the next prefill_runs. Each slot at most once, together at most the scratch's rows a pass; no block
  // hook (the caller cuts each run at its snapshot points and stores after the call), no injected selection. One run
  // followed by its prefill_head is prefill() of the same ids at one chunk, bitwise; a run in a pass is bitwise its prefill() where its rows and the pass's are on the same side of
  // prefill::kPfSmallMaxRows. `snap` (0: none), a position inside the run: the run goes in as two parts split there and
  // the request's state at `snap` is copied into its host shadow between them (the prompt's grid point, whose tail
  // then needs no pass of its own); snap_view(true) makes save_state read that shadow until snap_view(false).
  // `reach` (0: the run's end): where the state is read next, at or past the run's end - the caller has more of the
  // prompt to read up to there, so the drafter's taps are the rows inside the window of `reach`.
  struct PrefillRunIn {
    uint32_t slot = 0;
    const uint32_t* ids = nullptr;
    uint32_t n = 0;
    bool last = false;
    uint32_t snap = 0;
    uint32_t reach = 0;
    // the prompt's ids after the run's n that its next call reads (0: none, or not known): their n-gram rows are read
    // from the drive while the cards run this call (--n-gram-location ssd), or the next call's second layer waits for them
    uint32_t ahead = 0;
    std::array<uint32_t, kMaxRunSnaps> snaps{};
    uint32_t n_snaps = 0;
  };
  void prefill_runs(std::span<const PrefillRunIn> runs);
  // What a call takes, of an engine of `slots` requests with passes of `rows` rows (runtime/prompt_call.h).
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) {
    return {.slots = slots, .runs = slots, .rows = rows, .snap_rows = kSnapAnywhere};
  }
  void snap_view(bool on);
  bool layer_sliced() const;
  void set_prefill_yield(std::function<bool()> fn) { pf_yield_ = std::move(fn); }
  void snap_view_at(uint32_t at);
  uint32_t df_staging_cap() const;
  uint32_t df_window() const;
  // The head of slot `slot`'s ending run of the last prefill_runs call: decode's final mixer, lm_head and the argmax
  // from its last row (pos = the prompt's end, the first id in cur_token, as after prefill()).
  void prefill_head(uint32_t slot);
  // The chunk rows a prompt of n ids takes: kPfC up to kPfC ids (one chunk either way; its walk leaves a wider scratch's
  // tails lent); else pf_long_chunk - at most kPfCWide under kPfLongFrom ids, whose walk leaves a wider scratch's far
  // tails lent.
  // An asked --prefill-chunk (set_prefill_asked) is every prompt's chunk rows.
  uint32_t prefill_chunk(size_t n) const {
    return asked_ ? asked_ : n <= kPfC ? kPfC : pf_long_chunk(n, model_.pf_rows);
  }
  void set_prefill_asked(uint32_t rows) { asked_ = rows; }
  // Allocates the prefill scratch and Context, and checks every binary the walk binds exists; prefill() calls it. A CLI calls it before timing the first prefill.
  void prepare_prefill();
  // Every layer's host-memory experts read once on the read-ahead copy list, waited for, then the lend refilled (the read went through the buffers it lends); the ms it took. Without it the first
  // prefill after a load pays the first reads of the mirrors: b70-serve calls it last at load, as under tp.
  double read_host_experts();
  // Launches the prefill Context has appended since it was made (0 before the first prefill).
  size_t prefill_launches() const;
  bool prefill_ready() const { return pf_bytes_ != 0; }
  // u32 [layers][walk rows][32]: every layer's route rows of the last chunk (rows [0, C) written; pf_route_at at the last
  // prefill's walk rows: at most kPfCWide, or pf_rows under a wider chunk). Throws before the first prefill.
  std::vector<uint32_t> read_prefill_routes();
  // QSA layer `layer`'s selection rows of the last chunk, u32 [walk rows][kListRow] (positions [0, count), the count at
  // kCountWord; rows [0, C) written, the dense rows' identity lists only when the chunk had sparse rows - or the
  // injected rows when injected() is on).
  std::vector<uint32_t> read_prefill_selection(uint32_t layer);
  // fp32 [walk rows][max_len / 4]: the last chunk's rows' block scores in the LAST QSA layer (read_last_qsa_scores' rule;
  // rows [0, C) written when the chunk had sparse rows).
  std::vector<float> read_prefill_last_qsa_scores();
  // The injected run on prefill (debug input): with injected() on, before each chunk the engine calls
  // `f(qsa_index, pos, rows, lists)` for every QSA layer, `lists` the host-USM rows [rows][kListRow] the chunk's sparse
  // rows read (positions [0, count), count at kCountWord).
  using PrefillInjector = std::function<void(uint32_t qsa_index, uint32_t pos, uint32_t rows, uint32_t* lists)>;
  void set_prefill_injector(PrefillInjector f) { pf_inject_ = std::move(f); }
  // block (runtime::Engine::kBlock); prefix cache hooks into the chunk walk: with a hook set every
  // chunk ends at a multiple of its stride, at the prompt's last block end below its end, or at the prompt end, and
  // the hook runs at each snapshot point (pos == end_pos, n_active 0) while the card runs the next chunk - save_state
  // reads the state the walk copied there, save_kv the rows below it - and once at the prompt end (the first generated
  // id in cur_token, the card idle). Each chunk's end before the prompt's is hooked.
  static constexpr uint32_t kBlock = 2048;
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }

  // --- prefix-cache snapshots ---------------------------------------------------------------
  // The state at pos (the GDN states and conv rows, the PLE history, the QSA layers' open-block raw keys; with the MTP
  // head its tail and R_{pos-1}) and the blocks (K / V rows and the complete blocks' compressed keys; the head's last):
  // runtime/qwen4exp/qwen4exp_sizes.h's state_runs / kv_runs give both HOST layouts (tp's are the same). state_bytes() is 115,651,592 B at the real 48 layers and kv_bytes(n) the blocks of n positions
  // from a block start (24,792 B a position; derived). save_state copies the state at pos() (the zero runs' history:
  // zeros, the PLE ids as EOS; the rows a commit left replayed first); load_state writes it back and sets pos
  // (n_active 0; the GDN state into gdn_state with no committed rows over it; the prefill that follows every
  // restore, sets the pending id). save_kv / load_kv copy [begin, end), begin a multiple of 4 (the
  // cache's is of kBlock); begin == end copies nothing. Every
  // call runs on the card's immediate list with no step of the request in flight and waits for another request's
  // prefill (a failed prefill is reset by load_state,
  // which overwrites everything a session reads). kv_cache() is the descriptor's KV form (Int8 with
  // --kv-cache int8, its scales runs of their own), the prefix cache's kv_form 0 / 1.
  size_t state_bytes() const;
  size_t kv_bytes(uint32_t n_pos) const;
  KvCache kv_cache() const { return model_.desc.kv4 ? KvCache::Int4 : model_.desc.kv8 ? KvCache::Int8 : KvCache::Bf16; }
  void save_state(void* host);
  void load_state(const void* host, uint32_t pos)
    pre(pos <= max_len_);
  void save_kv(uint32_t begin, uint32_t end, void* host);
  // Between snap_beside(true) and snap_beside(false) save_state and save_kv return with their device-to-host copies
  // still running on the copy engine, beside whatever the engine is asked to run next; snap_beside_wait() waits for
  // all of them, snap_beside_done() asks whether they ended. Until then the caller leaves the session they read (and the
  // host memory) alone - but for its next prompt call or step, which rewrites the state and no saved K/V row: those wait
  // for the state's copies alone (snap_state_wait).
  void snap_beside(bool on) { snap_beside_ = on; }
  void snap_beside_wait();
  void snap_state_wait();
  bool snap_beside_done();
  // The n-gram reads started while the returned scope lives wake the reader's threads once, at its end (several
  // requests' commits, --n-gram-location ssd).
  loader::Q4PleReader::Together reads_together() { return loader::Q4PleReader::Together(model_.ple_reader.get()); }
  void load_kv(uint32_t begin, uint32_t end, const void* host);

  // --- the DFlash drafter (see the header) -------------------------------------------------
  TapDrafter* tap_drafter() const { return drafter_; }
  // The deepest k a drafter's round verifies (its max_k within the 4-row lists, or the 8-row ones where they are
  // built); 0 without a drafter.
  uint32_t max_draft() const {
    return drafter_ ? std::min(eight_ ? kDfRows - 1 : kMaxDraftRows - 1, drafter_->max_k()) : 0;
  }
  // The drafter's block of k drafts at pos (1 <= k <= max_verify_k()) into cur_token[1..k]; the readback.
  const dflash::DFlashDraftOut& draft_tap(uint32_t k, float temperature, uint64_t seed);
  // Several requests' blocks in the drafter's batched draft (after build_rows and the drafter's attach_rows):
  // each run request `slot`'s block of k + 1 rows (1 <= k <= its max_verify_k(); greedy at temperature 0, else the
  // walk keyed by `seed`), the runs packed into the drafter's rows a pass (TapDrafter::draft_rows_max; more passes
  // when they do not fit). Each request's drafts land in its cur_token[1..k] (what verify_rows reads) and its
  // session's readback (tap_readback). Every run's deferred projection runs first.
  struct DraftRun {
    uint32_t slot = 0, k = 0;
    float temperature = 0.0f;
    uint64_t seed = 0;
  };
  void draft_tap_rows(const std::vector<DraftRun>& runs);
  // The next round's draft behind the running verify (runtime/held_draft.h).
  bool draft_behind(const std::vector<DraftRun>& runs);
  bool draft_shut() const { return held_.at == HeldDraft::At::Shut; }
  void draft_go() { release_draft(false); }
  void draft_drop() {
    release_draft(true);
    draft_end();
  }
  void draft_end();
  void recommit(uint32_t j, uint32_t next_token);
  const dflash::DFlashDraftOut& tap_readback(uint32_t slot) const { return drafter_->readback(slot); }
  bool tap_samples() const { return drafter_ && drafter_->samples(); }
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0; }
  uint32_t drafter_window() const { return drafter_ ? drafter_->window() : 0; }   // prompt lookup inside the drafter
  // The Control block (the drafter's draft list binds it).
  const l0::Mem& control_block() const;

  // --- the MTP head - draft / verify / commit (runtime/engine.h's contracts) -----------------
  //
  // On iff the model was loaded with its head (loader::load_qwen4exp(..., mtp = true)); off, none of this allocates
  // or captures anything and every call below throws. On, the scratch holds kVerifyRows rows and the GDN layers their
  // pending rows, beside the head's buffers (runtime/qwen4exp/qwen4exp_sizes.h), and the engine captures a verify list
  // per M = 1..4, a GDN flush list and kMaxDraft draft lists.
  //
  // One iteration at pos = n, pending id x_n in cur_token[0]:
  //   draft(k)       the head drafts d_1..d_k: step i at position n - 1 + i on (R, t) - step 0 on
  //                  (R_{n-1}, x_n), step i on (its own pre-mixer H, d_i); step 0 selects its QSA blocks, later steps
  //                  attend step 0's list. The ids go to
  //                  cur_token[1..k] and draft_ids(); draft i's logits (q_i) are the head's row i
  //                  (read_draft_logits_into). `pick(i)` (the sampled path) replaces the on-card argmax as d_{i+1}.
  //                  `more(i, p)` (greedy): p the head's softmax probability at draft i's argmax (fp32,
  //                  max-subtracted, draft_prob.cl); false stops drafting there, so draft_ids() may hold fewer than k.
  //   verify(k)      the main model at M = k + 1 rows (x_n, d_1..d_k at n..n+k): row r's argmax in
  //                  verify_ids()[r], its logits row r (read_logits_into(host, k + 1)), its GDN recurrence inputs into
  //                  the pending rows (no per-row state), every row its own selection and top-10; then the
  //                  head's KV pass over the rows (positions n - 1 .. n + k - 1 from (R_{n-1+r}, x_{n+r})).
  //   commit(j, t)   j accepted drafts (0 <= j <= k): pos = n + j + 1, rows 0..j left for the next
  //                  launch to replay into the GDN state (Control::gdn_pend), R_{n+j} the next draft's R, t the pending
  //                  id. Rows past j are stale and never read.
  // verify(0) + commit(0, verify_ids()[0]) is one plain token; with the head on, ingest() and generate() run exactly
  // that (pos 0: the plain list, then its pre-mixer H into the head's R row), so the head's KV stays filled whatever
  // mix of plain and speculative steps runs; prefill() runs the head's pass per chunk.
  // verify(k) needs 1 <= pos and pos + k + 1 <= max_len; max_verify_k() is the largest k allowed now.
  static constexpr uint32_t kMaxDraft = runtime::qwen4exp::kMaxDraft;   // 3: verify at M <= 4
  static constexpr uint32_t kMaxDraftRows = runtime::qwen4exp::kVerifyRows;
  bool mtp() const { return q().mtp != nullptr; }
  uint32_t max_verify_k() const;
  void draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t i)>> pick = {},
             std::optional<std::function_ref<bool(uint32_t i, float p)>> more = {});
  bool draft_probs() const { return mtp(); }   // every draft step ends with its probability (cli::pp's step-K choice)
  const std::vector<uint32_t>& draft_ids() const { return q().draft_ids; }
  void verify(uint32_t k);
  // Several requests' verifies in one list a row group (build_rows' lists; 2..4 requests of a group, distinct; past
  // 4 requests beside the drafter a step over both groups the 32-row list): run i is request `slot`
  // with its pending id and k <= kMaxDraft drafts in its Control (as verify(k) reads them). The embedding, the linears,
  // the router, the MoE (each distinct expert read once over every row) and the head's logits run once over all rows;
  // each request's PLE block, GDN step, attention and head's KV pass on its own kVerifyRows rows (the rows past its k
  // verify copies of its last draft, which commit never keeps). Afterwards each request is as after its own verify(k):
  // bound or selected, verify_ids(), read_logits_into() and commit() act on its rows. rows_ids() holds every run's
  // k + 1 argmaxes back to back, read_rows_logits_into their logits rows. A run without room for kVerifyRows rows
  // (pos + 4 > max_len), or a lone run, takes its own verify(k).
  struct Run {
    uint32_t slot, k;
  };
  void verify_rows(const std::vector<Run>& runs);
  // The shared 16 rows' buffers and a list for each set of 2..4 requests (with MTP or the DFlash drafter; without the
  // CPU experts route, the rows' MoE built), and with MTP each set's draft_rows lists; a no-op otherwise. b70-serve
  // builds them for several requests. Beside the drafter the list taps the drafter's layers of every row
  // into its rows_taps() (row r at row r; no head's KV pass), and a request's commit after it copies its committed rows
  // into its session's taps before its projection; a run then verifies k <= rows_max_k(n): two requests each 8 rows
  // (their parts the 8-row lists' wide forms, the commit list writing their rings), three one at 8 rows and two at 4
  // (lists84: a list a set and its 8-row request), four 4 rows each - the runs' drafts fit verify_row_widths
  // (rows_price).
  // Two requests at 4 rows each beside the drafter take an 8-row list of their own (lists2: the shared rows at 8).
  // Past 4 requests two row groups (rows_group1: requests 0 .. group1_ - 1 and the rest), each its own 16 rows and its
  // own sets' lists; a step over both groups beside the drafter takes one 32-row list over every request (request q's
  // 4 rows at q x 4, the others idle) where its binaries are built (the rows-form MoE at 32 rows and the GDN step over
  // 8 runs), else each group's list one after the other.
  void build_rows();
  bool rows_built() const { return groups_[0].st != nullptr; }
  // the drafts a run of row group g's list over `n` of its requests takes at most (group_max_k: kDfRows - 1 for two or
  // three beside the drafter - each of two 8 rows, one of three - else kMaxDraft, 4 rows each; a lone run its own
  // lists'); run_max_k: request `slot`'s in a step over `slots` - its group's count of them, the 32-row list's K 3
  uint32_t rows_max_k(uint32_t n, uint32_t g = 0) const {
    return group_max_k(n, !groups_[g].lists8.empty(), !groups_[g].lists84.empty(), eight_);
  }
  uint32_t run_max_k(const std::vector<uint32_t>& slots, uint32_t slot) const {
    if (spans(slots)) return kMaxDraft;
    return rows_max_k(uint32_t(std::ranges::count_if(slots, [&](uint32_t s) { return group_of(s) == group_of(slot); })),
                      group_of(slot));
  }
  double host_expert_fraction() const { return model_.tier.host_fraction(); }
  // whether rows_price alone deals a step's drafts (RowsPrice::deals_alone)
  bool rows_price_deals_alone() const { return kRowsPriceOneCard.deals_alone; }
  // what a step over these requests (`slots`) at these drafts (call order) beside the drafter costs: each row group's
  // batched draft passes and list, one group after the other (rows_step_price, ms at kRowsPriceOneCard; a step over
  // both groups the 32-row list, rows_list32_price); infinity where a group's list does not take its runs
  // (`made`: the drafts the passes made, where the step verifies fewer).
  double rows_price(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
                    const std::vector<uint32_t>& made = {}) const {
    const RowsPrice price =
        rows_price_for_tier(kRowsPriceOneCard, host_expert_fraction(), model_.desc.experts, model_.desc.top_k);
    if (spans(slots))
      return rows_list32_price(price, ks, drafter_->draft_rows_max(), narrow_stride(ks, narrow_ && narrow_on_),
                               made);
    std::vector<uint32_t> group;
    for (uint32_t s : slots) group.push_back(group_of(s));
    return rows_step_price(price, group, ks,
                           {!groups_[0].lists8.empty(), !groups_[1].lists8.empty()},
                           {!groups_[0].lists84.empty(), !groups_[1].lists84.empty()}, drafter_->draft_rows_max(), made);
  }
  // the row group request `slot`'s steps verify in (rows_group1)
  uint32_t group_of(uint32_t slot) const { return group1_ != 0 && slot >= group1_ ? 1 : 0; }
  // whether a step over `slots` takes the 32-row list (built, and its requests in both groups)
  bool spans(const std::vector<uint32_t>& slots) const {
    return all_.st && std::ranges::any_of(slots, [&](uint32_t s) { return group_of(s) != group_of(slots[0]); });
  }
  // probes and tests: whether a step over both groups takes the narrow lists where they are built (on: their price
  // and their lists; off: the 32-row list at every K)
  void use_narrow(bool on) { narrow_on_ = on; }
  bool narrow_built() const { return narrow_; }
  // tests: every list over several requests captured again at its next step, `positions` the least reach (rows_reach)
  void set_rows_reach(uint32_t positions);
  uint32_t rows_reached() const { return rows_reach_; }
  // Several requests' MTP drafts (each `k` steps; 2..draft_rows_most() requests): draft step s of every request still
  // drafting in one list a row group - each request's head step on its own buffers, the head GEMV once over their rows
  // - then each request's draft id from pick(the request's index in `runs`, s, its argmax) (the argmax for greedy).
  // Each request's draft_ids() as its own draft(k)'s. Without the rows' lists, or for a lone request (in its group),
  // each its own draft(k).
  uint32_t draft_rows_most() const { return (group1_ ? 2 : 1) * kMaxDraftRows; }
  void draft_rows(const std::vector<Run>& runs, std::function_ref<uint32_t(size_t, uint32_t, uint32_t)> pick);
  // request m of the last draft_rows' head row at its current step (pick's sampled path), fp32 [vocab]
  void read_draft_row_logits_into(float* host, uint32_t m);
  // ... that row as candidates (read_draft_top_logits_into's layout)
  void read_draft_row_top_logits_into(uint32_t* ids, float* logits, uint32_t m);
  const uint32_t* rows_ids() const { return rows_ids_.data(); }
  void read_rows_logits_into(float* host, uint32_t r0, uint32_t n);
  // probes: each launch of the runs' list ("d0 <label>") and its mean us over `replays` verify_rows + commit(0), with
  // the head or the drafter (its 8-row runs' list where a run takes more than kMaxDraft drafts); then "host wall ms"
  // (verify_rows' mean wall in us) and "d0 span" (the first launch's start to the last one's end, us)
  std::vector<std::pair<std::string, double>> profile_rows(const std::vector<Run>& runs, uint32_t replays);
  // cli::SlotsEngineT's names for the requests (the engine's sequence slots)
  static constexpr uint32_t kMaxRows = kWideRows;
  uint32_t slots() const { return seqs(); }
  // Whether request `slot` has no valid state: a step's or a prompt chunk's n-gram rows came too late from the drive, or
  // its prompt pass stopped part way. Its reset() or load_state() starts it again.
  bool state_lost(uint32_t slot) const { return seqs_.at(slot)->broken; }
  uint32_t slot_len(uint32_t) const { return max_len_; }
  uint32_t max_rows() const { return (group1_ ? 2 : 1) * kWideRows; }   // two row groups past 4 requests
  bool share_page(uint32_t, uint32_t, uint32_t) { return false; }   // no prefix pages shared between requests
  // the Level Zero context: the embedding's. b70-serve encodes every request's images on card 0's (under replica the
  // first engine's); card 1's requests take the features through host memory
  l0::Context& context() const { return stage_ctx(); }
  const uint32_t* verify_ids() const;   // out_token[0..k]
  // `defer_projection` (the drafter): its projection of the committed rows stays pending and runs at the front of the
  // next draft_tap's submit (every other call that reads or rewrites the taps or the ring runs it first), and after a
  // wide-form list the commit list (the accepted rows' ring slots) at the front of the next step's or verify's
  // submission (every other call that reads or writes the rings runs it first).
  void commit(uint32_t j, uint32_t next_token, bool defer_projection = false)
    pre(next_token < model_.desc.vocab);
  // prompt lookup: draft i's id from outside (cur_token[1 + i]) before verify(k); i up to
  // kWideK - 1 for the 16-row list (wide_cur[1 + i]), up to kDfRows - 2 for the 8-row lists.
  void set_draft_input(uint32_t i, uint32_t id);
  // The 8-row verify lists (M = 5..8; the drafter's, or the head's under CaptureOptions::eight_rows): verify(k) at
  // k = 4..7 runs list M = k + 1 - the 16-row list's form, its commit list writing the accepted rows' ring slots.
  static constexpr uint32_t kDfRows = runtime::qwen4exp::kDfRows;
  bool eight_built() const { return eight_; }
  // The 16-row verify list (prompt lookup's long runs): verify(kWideK) checks 15 drafts set by
  // set_draft_input, verify_ids() then holds its 16 argmaxes and commit(j, t) takes j up to 15 - the commit also
  // writes the accepted rows' ring slots (the list writes none, so a rejected row leaves nothing the next step
  // reads). max_wide_k(): kWideK where the list is built and its 16 rows fit at pos, else 0.
  static constexpr uint32_t kWideK = runtime::qwen4exp::kWideK;
  bool wide_built() const { return wide_; }
  uint32_t max_wide_k() const;
  size_t wide_list_launches() const;
  // Probes only: the 16-row list (or an 8-row one at M = 5..8, or the verify list at M <= 4) rebuilt with a timestamp
  // event a launch, replayed `replays` times (copies of the pending id as drafts, then commit(0)); each
  // launch's label and mean device us; a wide-form list with the CPU route where it is on, then (a wide-form list)
  // "host wall ms" (its mean wall time in us) and last "d0 span" (the first launch's start to the last one's end, us).
  std::vector<std::pair<std::string, double>> profile_wide(uint32_t replays, uint32_t M = kWideRows);
  // Diagnosis only (one card, k <= kMaxDraft): verify(k) through a list built for the call that also copies H after
  // every combine (ListSpec::h_tap) - bf16 [kHTapCombines][k + 1][hc_n]. The engine is then as after verify(k).
  std::vector<uint16_t> verify_h(uint32_t k);
  // The last verify's (or plain step's) logits rows [0, rows) - fp32 [rows][vocab] - and draft step i's head row.
  void read_logits_into(float* host, uint32_t rows);
  void read_draft_logits_into(float* host, uint32_t i);
  // A sampled acceptance's candidate rows (runtime::TopLogits): the rows read_logits_into would read, each row's
  // kTopLogits best ids below the model's vocab_used with their logits, at ids / logits [rows][top_logits_width()].
  // top_logits_width(vocab_used): kTopLogits where the binary is built and the sampler masks at the model's
  // vocab_used, else 0 (the caller reads the whole rows).
  static constexpr uint32_t kTopLogits = runtime::kTopLogits;
  uint32_t top_logits_width(uint32_t vocab_used) const;
  void read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows);
  // The candidate rows of the last verify_rows' step rows [r0, r0 + n) (rows_ids()' order), one read of the shared
  // list's rows; false (nothing read) where a request verified on its own list or the rows do not fit the scratch -
  // the caller reads each request's own.
  bool read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n);
  // Whether the next verify_rows also reads its rows' candidates, in its own submission: read_rows_top_logits_into
  // then finds them in host memory.
  void rows_top(bool on) { rows_top_ = on; }
  bool rows_top_read() const { return rows_top_read_; }   // whether the last verify_rows did, for every row
  // draft step i's head row (read_draft_logits_into's) as candidates, the same layout at one row.
  void read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i);
  // Pinned host rows for the sampled path (EngineAdapter's): `floats` fp32, allocated once (grown on demand).
  float* host_rows(size_t floats);
  // u32 [layers][M][32]: the last verify's route rows (M = its k + 1) - the
  // per-layer union of experts over the verify rows is the MTP verify's expert term.
  std::vector<uint32_t> read_verify_routes();
  uint32_t last_verify_rows() const { return q().last_verify_m; }
  // QSA layer `layer`'s selection of the last verify's row r (positions, then the count) - M2's per-row compare.
  std::vector<uint32_t> read_verify_selection(uint32_t layer, uint32_t r);
  // fp32 [48][128][128] of GDN layer `layer`'s committed state (the rows the last commit left replayed first).
  std::vector<float> read_gdn_state(uint32_t layer);
  // u32: draft step i's route row (the head's MoE).
  std::vector<uint32_t> read_draft_routes(uint32_t i);
  // bf16 [10240] of the head's R row 0 (R_{pos-1}) and of the last draft step's pre-mixer H (the next step's R).
  std::vector<uint16_t> read_mtp_R();
  std::vector<uint16_t> read_draft_H();
  // M1's test hook: replace R_{pos-1} (hh row 0) - the head then drafts on a reference's R (bf16 [10240]).
  void write_mtp_R(const std::vector<uint16_t>& R);
  size_t verify_list_launches(uint32_t M) const;   // the verify list at M
  size_t draft_list_launches(uint32_t i) const;
  // The head's KV / compressed keys of positions [first, first + count) (bf16 [count][2][256] - int8: the codes, two
  // a word - / blocks [count][128]); with several requests through the selected request's page table, as read_kv.
  std::vector<uint16_t> read_mtp_kv(uint32_t first, uint32_t count, bool v);
  std::vector<uint16_t> read_mtp_idx_keys(uint32_t first_block, uint32_t count);

 private:
  struct Stage;
  // the card's pieces for the prefill half (b70_qwen4exp_prefill), which cannot see Stage.
  l0::Context& stage_ctx() const;
  Qwen4ExpBuffers& stage_buffers() const;
  Control* stage_control() const;
  l0::CmdList& stage_imm() const;
  l0::CmdList& snap_copy();   // the bound request's (Seq::snap_copy)
  l0::CmdList& snap_rows();   // and Seq::snap_rows
  // before the shadow of a point inside a pass is written: the copies of the last point's image (snap_view) have read it
  void image_saved() {
    if (image_saving_) snap_beside_wait();
  }
  bool image_saving_ = false;
  bool snap_beside_ = false;
  void step_once();
  bool settle();
  [[noreturn]] void fail(const std::string& what);
  Stage& st() const;   // the bound / selected request's
  void build_injected();
  void ple_init();
  void ple_consts();
  void expert_check();
  CapturedStep& active() const;
  // One step of `list` (the bounds, the PLE reads) - step_once's body; the plain step, the verify lists.
  // `wide`: a wide-form list (its rows' ids in Control::wide_cur; --n-gram-location ssd stages them from there).
  void submit(CapturedStep& list, bool wide = false, CpuExperts* cpu = nullptr, uint32_t cpu_m = 0,
              CapturedStep* cpu_list = nullptr);
  // a snapshot run's device bytes (the GDN state's live slot with the MTP head).
  uint8_t* snap_ptr(const SnapRun& r) const;
  void settle_all(const char* what);
  // the MTP head's plain token (verify(0) + commit(0), or at pos 0 the plain list and R_0 into hh row 0),
  // what ingest() and generate() run with the head on; the rows the last commit left replayed into gdn_state
  // (the flush list, at n_active 0; before anything that reads gdn_state directly: a snapshot, a
  // prefill); the check every MTP call starts with.
  void mtp_step1();
  void flush_gdn();
  void verify_wide(uint32_t M, CapturedStep* list = nullptr);
  void require_mtp(const char* what) const;
  void require_spec(const char* what) const;   // the head or the drafter
  bool spec_on() const { return q().mtp != nullptr || drafter_ != nullptr; }
  // n staged tap rows at `staging` ([row][tap][hidden]) at positions pos .. pos + n - 1 into the drafter's ring, 8
  // rows a replay of its projection list (the prefill calls it).
  void drafter_project(const void* staging, uint32_t pos, uint32_t n);
  // a deferred commit's projection, now, and (`rows`) every request's commits of the row lists in one rows projection
  void flush_projection(bool rows = true);
  void empty_ring();   // the request's drafter ring, before a prompt call that leaves rows out of it (tap_staging.h)
  void flush_commit();       // a deferred commit's list, now
  Control* hctl() const;
  // Several requests: the selected request's pages up to position `upto` (exclusive) taken from the pool, their table
  // entries written to the card's pool; throws naming `what` when the pool cannot cover them. Nothing with one
  // request.
  void need_pages(uint32_t upto, const char* what);
  // The positions the bound / selected request's rows may reach: the context, with a pool no further than the pages it
  // holds and the free ones (max_verify_k, max_wide_k).
  uint32_t rows_room() const;
  // The snapshot runs of [begin, end): kv_runs', or with several requests through the selected request's table.
  std::vector<SnapRun> kv_runs_of(uint32_t begin, uint32_t end) const;
  // Elements [first, first + count) of a per-position allocation (element i: `bytes` B at base + i bytes; a page holds
  // `unit` of them) into `out` - with several requests through the selected request's table, an element of a page it
  // does not hold read as zero (what the one-request engine's unwritten rows hold).
  void read_positions(const void* base, size_t bytes, uint32_t unit, uint32_t first, uint32_t count, void* out);

  loader::Q4LoadedModel model_;
  uint32_t asked_ = 0;   // --prefill-chunk's width (0: the planner's)
  uint32_t max_len_;
  PipelineOptions opt_;
  CaptureOptions cap_;   // the verify lists' override (tests only)
  bool rows_top_read_ = false;   // rows_top_read
  bool rows_top_ = false;     // rows_top
  std::string top_variant_;   // read_top_logits_into's binary ("": none built at the model's vocabulary)
  static constexpr uint32_t kNoVerify = ~0u;
  // A request's state: its stage (buffers, lists), the MTP head's buffers (null without it) and their binding into the
  // lists, the iteration's bookkeeping.
  static constexpr uint32_t kNoRows = 0xFFFFFFFFu;
  struct Seq {
    uint32_t index = 0;    // its place in seqs_: its sequence in the KV page pool
    std::shared_ptr<const PromptMedia> media;   // its images (set_media), or null
    uint32_t kv_end = 0xFFFFFFFFu;   // the positions [0, kv_end) its calls may have written since its reset (all before
                                     // the first)
    // the host-RAM experts on the CPU (null: not asked for, or none in host RAM). Before st: the lists wait on its
    // events and read its host buffers, so it is destroyed after them.
    std::unique_ptr<CpuExperts> cpu;
    std::unique_ptr<Stage> st;
    std::unique_ptr<Qwen4ExpMtpBuffers> mtp;
    MtpBinding mtp_bind;
    bool pending = false;   // its last list submitted and not yet waited for
    bool broken = false;
    uint32_t verify_k = kNoVerify, verify_pos = 0, last_verify_m = 0;
    std::array<std::unique_ptr<l0::Mem>, kMaxRunSnaps> snap_sh;   // mid-run snapshots of the last prefill_runs call
    std::array<uint32_t, kMaxRunSnaps> snap_at{};
    uint32_t snap_count = 0;
    uint32_t snap_view_idx = UINT32_MAX;
    // the ids its prompt's next call reads: `ahead` of them after the call's `n` (ids[0] at position base)
    struct Next {
      const uint32_t* ids = nullptr;
      uint32_t base = 0, n = 0, ahead = 0;
    } next;
    void warm_next() {   // their n-gram rows into the reader's row cache
      const Next x = std::exchange(next, {});
      if (ple && x.ahead) ple->warm(x.base, x.ids, x.base + x.n, x.ahead);
    }
    // the copy engine's lists: its snapshots' copies (lazy), those that read what no later call rewrites - the K/V rows,
    // the state's image at snap_at - on one of their own, so that a call waits for the state's alone
    std::unique_ptr<l0::CmdList> snap_copy, snap_rows;
    uint32_t wide_x0 = 0;     // the 16-row list's row 0 id (the commit list's PLE ring reads wide_cur[0])
    bool rings = false;       // the last verify was a wide-form list: its commit runs the commit list
    uint32_t rows_at = kNoRows;   // its first row in the last verify_rows' list while its logits are read from there
    uint32_t rows_g = 0;          // that list's row group (kAllRows: the 32-row list)
    std::vector<uint32_t> draft_ids;
    l0::CmdList* df_pending = nullptr;   // a deferred commit's projection list (its rows already in its session's control)
    [[=gs::Outside("pinned host memory: outside the device plan")]] std::unique_ptr<l0::Mem> host_rows;
    std::unique_ptr<Q4PleStage> ple;   // --n-gram-location ssd: the request's staged PLE rows (null: the table in host memory)
    std::unique_ptr<l0::SyncEvent> ple_ready;   // and the event its lists wait on before the gather (the host signals it)
    // several requests: its buffers' group in the lend (Q4LendState::add_request), and whether they hold lent experts
    // now (from its reset until its next call that uses them)
    uint32_t lend_group = 0xFFFFFFFFu;   // kNoGroup: nothing lent (every expert resident)
    bool lent = false;
  };
  static constexpr uint32_t kNoGroup = 0xFFFFFFFFu;
  // Several requests: the selected request's buffers back from the expert tier, zeroed (before a call that uses them),
  // and lent to it again (after its reset) - each alone (the table rows change under no step).
  void claim();
  void lend_idle();
  void reset_request();   // reset() between them
  // request `r`'s buffers (lend_regions: what it lends to the tier while idle)
  const Qwen4ExpBuffers& seq_buffers(const Seq& r) const;
  // Several requests: the card's KV page pool (declared before seqs_: their lists bind it, so it is destroyed after
  // them), the host pool handing out its pages, and the lock its calls take (two requests in flight: each on its thread)
  std::unique_ptr<Qwen4ExpPool> kv_pool_;
  std::optional<KvPool> pool_;
  mutable std::mutex pool_mu_;
  std::vector<std::unique_ptr<Seq>> seqs_;
  uint32_t seq_ = 0;   // the selected request
  Seq& q() const { return *seqs_[bound_serial_ == serial_ ? bound_seq_ : seq_]; }
  // bind()'s, a thread each: the engine by a serial no later engine reuses (an address can be: a thread that bound a
  // destroyed engine would read a stale request in an engine built at the same address)
  static thread_local uint64_t bound_serial_;
  static thread_local uint32_t bound_seq_;
  static inline std::atomic<uint64_t> serials_{0};
  const uint64_t serial_ = ++serials_;
  // steps hold it shared (submit), a prefill alone; the scratch's lend to the tier is taken alone too
  mutable std::shared_mutex run_mu_;
  // the engine whose prefill this thread runs (its block hook's snapshots hold run_mu_ already); null otherwise
  static thread_local const Qwen4ExpEngine* prefilling_;
  // the snapshots' hold: shared, so not under another request's prefill - unless called from this thread's own
  // prefill (its block hook), which holds it alone
  std::shared_lock<std::shared_mutex> snap_lock() const {
    return prefilling_ == this ? std::shared_lock<std::shared_mutex>() : std::shared_lock<std::shared_mutex>(run_mu_);
  }
  // prefill_runs' ending runs whose head is still to run: the slot, its last row of its pass, its prompt's end
  struct PassHead {
    uint32_t slot, row, end;
  };
  std::vector<PassHead> pass_heads_;
  // the bound request starts anew: a head it never read is not its own any more
  void forget_head() {
    std::erase_if(pass_heads_, [&](const PassHead& h) { return h.slot == q().index; });
  }
  [[=gs::Outside("the debug tap: memory_use and the plan's debug_tap term count it")]]
  std::unique_ptr<l0::Mem> tap_;
  [[=gs::Outside("the injected selection rows: host memory, outside the device plan")]]
  std::unique_ptr<l0::Mem> inj_rows_;
  bool injected_ = false;
  size_t ple_pages_checked_ = 0, expert_words_checked_ = 0;
  bool ple_check_ = false;
  uint64_t ple_checked_ = 0, ple_mismatched_ = 0;
  // --n-gram-location ssd: the prompt chunks' staged PLE rows, a slot each (host [C][16][160]; lazy)
  [[=gs::Outside("--n-gram-location ssd: the prompt chunks' staged PLE rows, host memory outside the device plan")]]
  std::vector<std::unique_ptr<l0::Mem>> ple_chunks_;
  std::unique_ptr<l0::SyncEventPool> ple_landed_;   // an event a slot (a pass: a part) for its gather (Q4PleChunks)
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0, last_fence_ms_ = 0.0;
  BlockHook block_hook_;           // empty = no hook (uniform chunks)
  PrefillInjector pf_inject_;      // the injected run's lists on prefill
  bool wide_ = false;        // the 16-row list is built
  // verify_rows: the requests' shared rows - their buffers and queue (16 rows), its lists by the set of requests (slot
  // order; lists8: beside the drafter two requests at 8 rows each; lists84 by the set and its request at 8 rows: three
  // requests, the other two at 4; lists2: beside the drafter two requests at 4 rows each in an 8-row list) - and its 16
  // rows of the drafter's row taps.
  // narrow (all_'s): the narrow lists by their rows a request.
  struct RowSet {
    std::unique_ptr<Stage> st;
    std::map<std::vector<uint32_t>, CapturedStep> lists, lists8, lists2;
    std::map<std::pair<std::vector<uint32_t>, uint32_t>, CapturedStep> lists84;
    std::map<std::vector<uint32_t>, CapturedStep> cpu_lists, cpu_lists8, cpu_lists2;
    std::map<std::pair<std::vector<uint32_t>, uint32_t>, CapturedStep> cpu_lists84;
    std::map<uint32_t, CapturedStep> narrow;
  };
  // up to 4 requests one group; past 4 two, requests group1_.. the second's; past 4 beside the drafter all_: the 32-row
  // list's stage and its one list under every request (request r's rows at r x 4), and beside it on the same stage the
  // narrow lists under every request at 1 or 2 rows a request (narrow_stride: a step whose deepest K is 0 or 1;
  // narrow_width's 8 or 16 rows; request r's rows at r x 1 or r x 2)
  std::array<RowSet, 2> groups_;
  RowSet all_;
  bool narrow_ = false, narrow_on_ = true;
  // the reach a list over several requests is captured to (list_reach): the last one, a new list's; the least
  uint32_t rows_reach_ = kRowsReach, rows_least_ = kRowsReach;
  uint32_t group1_ = 0;   // the second group's first request (0: one group)
  static constexpr uint32_t kAllRows = 2;   // the row group of all_
  RowSet& row_set(uint32_t g) { return g == kAllRows ? all_ : groups_[g]; }
  // row group g's list of M shared rows over the requests `order` at `rows` rows each, `wide` (when among them) at
  // kDfRows, captured to rows_reach_; beside the drafter every row's taps into the drafter's row taps from the group's
  // first row (kWideRows g, the 32-row list's 0)
  CapturedStep rows_list(uint32_t g, const std::vector<uint32_t>& order, uint32_t rows, uint32_t wide = ~0u,
                         uint32_t M = kWideRows, CpuExperts* list_cpu = nullptr);
  std::vector<uint32_t> every_slot() const {   // all_'s list's key
    std::vector<uint32_t> v(seqs_.size());
    for (uint32_t i = 0; i < v.size(); ++i) v[i] = i;
    return v;
  }
  // two runs of at most kMaxDraft drafts with group g's 8-row list built
  bool two_short(const std::vector<uint32_t>& ks, uint32_t g) const {
    return ks.size() == 2 && ks[0] <= kMaxDraft && ks[1] <= kMaxDraft && !groups_[g].lists2.empty();
  }
  struct RowVerify {
    std::vector<uint32_t> order, at;
    std::vector<uint32_t> per, row0;   // each run's rows and its first row in the list (call order)
    l0::CmdList* list = nullptr;
    uint32_t g = 0;   // the row group whose stage runs the list
    uint32_t list_m = 0;
    CpuExperts* cpu = nullptr;
    // the 32-row list's requests that do not step, and their Controls' n_active / gdn_pend while it runs (no rows,
    // nothing replayed), put back after it
    std::vector<uint32_t> idle;
    std::vector<std::pair<uint32_t, uint32_t>> held;
    std::vector<uint32_t> commits;   // the requests whose deferred commit list runs ahead of the list
  };
  // runs of one row group (kAllRows: the 32-row list; `stride` 1 or 2 a narrow list) in their list; each run's argmaxes
  // into ids
  void verify_group(const std::vector<Run>& runs, uint32_t g, std::map<uint32_t, std::vector<uint32_t>>& ids,
                    uint32_t stride = 0);
  // the runs of row group g (kAllRows: the 32-row list, or at `stride` rows a request a narrow list) in one list
  RowVerify prepare_verify_rows(const std::vector<Run>& runs, std::map<uint32_t, std::vector<uint32_t>>& ids,
                                uint32_t g, uint32_t stride = 0);
  // draft_rows: draft step s of a set of requests (slot order), by (the set, s)
  std::map<std::pair<std::vector<uint32_t>, uint32_t>, CapturedStep> rows_drafts_;
  std::vector<Run> draft_runs_;         // the last draft_rows' runs and the step it is at (read_draft_row_logits_into)
  uint32_t draft_step_ = 0;
  std::vector<Run> rows_runs_;          // the last verify_rows' runs, its argmaxes back to back
  std::vector<uint32_t> rows_ids_;
  bool eight_ = false;       // the 8-row lists are built
  TapDrafter* drafter_ = nullptr;   // borrowed
  // The drafter for the calling request: its session selected, held against another request's drafter calls (two
  // requests in flight: the drafter's scratch is one, so its lists run one at a time; a lone request never waits)
  mutable std::recursive_mutex df_mu_;
  std::unique_lock<std::recursive_mutex> df_use() const {
    std::unique_lock lock(df_mu_);
    drafter_->select(q().index);
    return lock;
  }
  // under df_mu_: the requests' commits of verify_rows runs whose taps the rows projection reads from the row lists'
  // buffer (one list for all of them, before the next row list rewrites it); take_rows_projection gives its lists
  // (none without commits) for the next submission and clears them, drop_rows_commits drops the selected request's
  std::vector<TapDrafter::RowsCommit> rows_commits_;
  std::vector<ze_command_list_handle_t> take_rows_projection();
  void drop_rows_commits();
  // the draft behind a verify: its gate and the stage whose queue holds it; submit_behind submits it on that stage's
  HeldDraft held_;
  std::unique_ptr<l0::Gate> gate_;
  Stage* held_on_ = nullptr;
  void submit_behind(Stage& s);
  void release_draft(bool empty);
  // the prefill's tap staging: the drafter's window() rows of [taps][hidden] bf16
  [[=gs::Outside("the drafter's prompt tap staging: memory_use and the plan's drafter term count it")]]
  std::unique_ptr<l0::Mem> df_staging_;
  // set by prepare_prefill (b70_qwen4exp_prefill) - waits (bounded) for every prefill list to go idle; reset() calls
  // it.
  std::function<bool()> pf_settle_;
  // set by prepare_prefill - pf_lend_(true, wait) points the table rows at the experts copied into the idle prefill
  // scratch once that copy has finished (Q4LendState::lend; with `wait` after waiting for it); pf_lend_(false, _) says
  // whether the copy waits for that.
  // submit() calls it before each step.
  std::function<bool(bool apply, bool wait)> pf_lend_;
  std::function<bool()> pf_yield_;
  uint32_t layer_slice_ = 0;
  bool in_prefill_yield_ = false;
  std::function<void(l0::CmdList&, const Qwen4ExpBuffers&, uint32_t, uint32_t)> pf_decode_route_;
  // set by prepare_prefill - the lent experts back as the load left them (reset_to_load)
  std::function<void()> pf_unlend_;
  // Inside a mid-prompt block hook: the state at the hook's point, save_state's image with the drafter's ring (host;
  // save_state copies it from there, and nothing settles the prefill lists - the card runs the next chunks). Null
  // otherwise.
  const uint8_t* pf_shadow_ = nullptr;
  // inside such a hook: the read ahead list (the copy engine), save_kv's copies appended after the copies on it and not
  // waited for - the prefill waits for the list before it returns
  ze_command_list_handle_t pf_kv_ = nullptr;
  // The state at `pos` as copies into a host image of save_state's layout (the drafter's ring not among them), each
  // tagged with the layer whose walk last writes it before a later chunk does (a GDN layer's state and conv rows, a QSA
  // layer's open block, the PLE layer's ids and ring; the MTP head's: d.layers, the chunk's tail); `ple`: the PLE
  // layer's ids and ring, written by its prologue before that layer's mixer.
  struct ShadowCopy {
    uint32_t layer;
    bool ple;
    const uint8_t* dev;
    size_t at, bytes;
  };
  std::vector<ShadowCopy> shadow_copies(uint32_t pos) const;
  // the prefill state, lazy; declared LAST so it (its Context, kernels and recordings) is destroyed before the buffers
  // it points into. The deleter is set where the state is made (b70_qwen4exp_prefill), so this header names no
  // prefill symbol. pf_bytes_: the prefill scratch and its own allocations, for memory_use().
  size_t pf_bytes_ = 0;
  uint32_t sub_block_ = 0;
  std::unique_ptr<Qwen4ExpPrefillState, void (*)(Qwen4ExpPrefillState*)> pf_{nullptr, nullptr};
};

}  // namespace runtime::qwen4exp
