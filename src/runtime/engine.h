#pragma once
#include <algorithm>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "loader/loader.h"
#include "runtime/batch_rows.h"
#include "runtime/buffers.h"
#include "runtime/capture.h"
#include "runtime/kept_paths.h"
#include "runtime/control.h"
#include "runtime/held_draft.h"
#include "runtime/kv_pool.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill/chunk_media.h"
#include "runtime/prefill_backend.h"
#include "runtime/prefill_chunks.h"
#include "runtime/prompt_call.h"
#include "runtime/prompt_media.h"
#include "runtime/tap_drafter.h"
#include "runtime/top_logits.h"

namespace runtime {

// The prefill path's per-engine state: `runtime::prefill::Context` (the L0
// immediate list) and its `KernelCache`. **Incomplete here on purpose.** Everything
// that touches it -- `Engine::prefill`, `prefill_launches`, and the deleter -- is
// compiled into `b70_prefill_host`. `b70_runtime` is linked by every decode binary
// and test, and none of those needs the prefill walk, so the member below is a
// `unique_ptr` with a FUNCTION-POINTER deleter: that
// instantiation needs no complete type and emits no reference to any prefill
// symbol in a translation unit that never calls `prefill()`.
struct PrefillEngine;

// The decode loop, and nothing else. It owns the weights, the buffers and the
// one captured command list, and a token is a replay of that list: the host
// writes at most four bytes of shared memory (the ingested id), submits, waits
// on the fence, reads four bytes back. No kernel is appended, no argument is
// rebound and no branch in the loop depends on a value the device produced -
// that is what makes a replay bitwise reproducible, and
// tests/runtime/replay_determinism_test proves it for the raw loop this class
// wraps.
//
// Not thread-safe and deliberately single-queue: one Engine drives one device
// context, and `generate()` blocks on every token.
class Engine {
 public:
  // debug_resid=true captures the per-layer tap (golden gate); costs 64 device
  // copies per token - off for benchmarking. `max_len` must equal the max_len
  // `model` was loaded with (the RoPE table, the KV allocation and the
  // attention variants' baked MAXLEN are one number - runtime::build throws if
  // they disagree). The constructor captures the list and then reset()s, so a
  // fresh Engine starts from an explicitly zeroed state.
  //
  // `kv` (`--kv-cache`): the KV cache's form for the session's lifetime - bf16
  // or int8 (rotkv: int8 rows + fp16 scales, the writers
  // and readers of src/kernels/kv8.cl). The default is runtime::default_kv_cache()
  // (B70_KV_CACHE, unset = bf16), which is how the gate tests run over the int8 cache.
  // int8 needs decode attention v2 and, for prefill(), the L0 backends' flash attention;
  // anything else throws (at capture, or at the first prefill) rather than reading int8
  // rows as bf16.
  //
  // `drafter` (`--spec dflash`): a proposer fed by the target's taps (runtime/tap_drafter.h), borrowed - it
  // must outlive the Engine. The Engine then allocates 8 GDN state slots (TapVerifyDims) - on Qwen3.8's shapes,
  // whose lists keep the committed rows pending and read no slot, only a snapshot's staging (EngineSizes::df_slots)
  // - and captures the verify lists at M = 1 .. drafter->max_k() + 1 with the taps (build_verify_taps); ingest(),
  // generate() and commit() keep the drafter's ring filled. Not with the MTP head (one proposer per engine): throws.
  //
  // `slot_lens` and `pool_pages` (the KV page pool): empty and 0 (the default) - or one length,
  // max_len - is one sequence of max_len. Several
  // sequences share a KV page pool: `pool_pages` pages of kKvPage positions (max_len = pool_pages x kKvPage) that they
  // take as they grow, and `slot_lens` names every sequence's cap, all equal (2..SlotDims::kMaxSeqs of them).
  // Several sequences without a pool throw.
  Engine(l0::Context& ctx, loader::LoadedModel model, uint32_t max_len,
         bool debug_resid = false, KvCache kv = default_kv_cache(), TapDrafter* drafter = nullptr,
         std::vector<uint32_t> slot_lens = {}, uint32_t pool_pages = 0);
  ~Engine();

  // Zeroes exactly the persistent group - control, gdn_state, conv_ring, kv_k,
  // kv_v. Scratch is deliberately NOT zeroed: no step may read scratch it has
  // not first written, and replay_determinism_test's run C is the standing
  // proof of that. Zeroing scratch here would mask a regression of it.
  // with several sequence slots, the SELECTED slot's persistent state only - its Control and head
  // Control, its GDN states, conv ring, hh rows and KV range (main and head); no other slot's byte moves.
  void reset();

  // Feeds prompt ids one per replay (argmax result overwritten by the next
  // write; pos advances in-kernel). After ingest, control.pos == ids.size()
  // for a freshly reset Engine - ingest is incremental, so it may be called
  // repeatedly to extend a session.
  void ingest(const std::vector<uint32_t>& ids);

  // Prefill `ids` in chunks of at most `chunk` positions starting at the
  // current pos; on return pos == old pos + ids.size(), the persistent state
  // holds those positions, and control_->cur_token[0] is the argmax of the LAST
  // position's logits (the first generated id) -- exactly as ingest() would
  // have left it, which is what tests/prefill/prefill_consistency_test.cc
  // grades. Default chunk = the session's chunk cap (prefill_chunk_cap(): 2048 unless set;
  // 4096 by set_prefill_chunk_cap).
  //
  // Throws if `ids` is empty, if `chunk > prefill_chunk_cap()`, if any id is
  // outside the vocabulary (`pf_embed_gather` has no `Control::debug_flag`
  // channel, so the host is the only bound), or if pos + ids.size() > max_len.
  // Allocates `PrefillScratch` and the prefill `Context` on the FIRST call
  //: a decode-only Engine's device residency is unchanged.
  //
  // **Defined in b70_prefill_host, not in b70_runtime** -- see PrefillEngine
  // above. A binary that never calls this links exactly what it linked before.
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0);
  // Several sequence slots' prompt rows in ONE prompt pass (prefill::step_pass). A run is slot `slot`'s next `n`
  // ids from its pos, one chunk of its prompt; `last`: they end its prompt. Per run the set-up prefill() does for a
  // chunk (the slot's pages taken, its pending projection flushed, its live GDN slot normalised), the pass over every
  // run's rows, then per run the MTP head's KV and the drafter's projection, each on its own slot. A run that ends its
  // prompt has its last row normed into its own head row for prefill_head(slot); a run that does not leaves its
  // slot at pos + n. At most kMaxPassRuns runs, each slot at most once, together at most the chunk cap; no block hook
  // (the scheduler cuts each run at its snapshot points and stores after the call). One run followed by its
  // prefill_head is prefill() of the same ids, bitwise.
  // `reach` (0: the run's end): where the slot's state is read next, at or past the run's end - the caller has more of
  // the prompt to read up to there, so the drafter's taps are the rows inside the window of `reach`.
  // `snap` (0: none): a snapshot point inside the run, near its end - the state there is copied during the pass (the rows
  // behind it need no call of their own), and save_state gives it between snap_view(true) and snap_view(false) on the
  // slot.
  struct PrefillRunIn {
    uint32_t slot = 0;
    const uint32_t* ids = nullptr;
    uint32_t n = 0;
    bool last = false;
    uint32_t reach = 0;
    uint32_t snap = 0;
  };
  void prefill_runs(std::span<const PrefillRunIn> runs);
  // What a call takes, of an engine of `slots` requests with passes of `rows` rows (runtime/prompt_call.h).
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) {
    return {.slots = slots, .runs = kMaxPassRuns, .rows = rows, .snap_rows = kSnapAnywhere};
  }
  void snap_view(bool on);
  // The head of slot `slot`'s ending run of the last prefill_runs call: lm_head and the argmax from its head row
  // into the slot's Control (pos = the prompt's end, cur_token[0] the first id, as after prefill()), its logits row in
  // prefill_scratch()->logits. Selects the slot. The heads share the logits row: each is read before the next runs.
  void prefill_head(uint32_t slot);
  // Everything prefill() sets up before its first chunk, done now: the prefill
  // scratch and Context, and on the l0-int8 backend every int4 linear's rotated
  // column scales (one pf_colmax_rot pass per linear). Idempotent;
  // prefill() calls it too. A CLI that serves prompts calls it right after
  // load, so the one-time scale pass (about 140 ms) never lands inside a
  // request. Decode-only engines never call it (prefill allocations stay lazy).
  void prepare_prefill();

  // Non-null only after the first prefill(); for the tests and the CLI report.
  const PrefillScratch* prefill_scratch() const { return pf_.get(); }
  // Context::launches() -- the L0 launches this engine's prefill path has
  // appended since the first prefill(). 0 before it.
  size_t prefill_launches() const;

  // the backend prefill() runs. Unset means the default, l0
  // (runtime::prefill::default_prefill_backend()). It may change
  // between prefill() calls -- persistent state is shared, scratch is per backend.
  void set_prefill_backend(PrefillBackend b) { pf_backend_ = b; }
  PrefillBackend prefill_backend() const;          // defined in engine_prefill.cc

  // the session's prefill chunk cap - the most rows a chunk has, and so the rows of
  // every per-chunk buffer (PrefillScratch, Int8State's xq / xs, MTP's prefill hidden rows, a
  // drafter's tap staging). 2048 (PrefillScratchDims::kCDefault) or 4096 (kCMax); the CLIs
  // set the one their memory plan counted (runtime::prefill_chunk_cap_that_fits). Unset means
  // runtime::default_prefill_chunk_cap() (2048; a test may move it). Throws
  // std::invalid_argument for a cap check_prefill_chunk_cap refuses, and std::logic_error once the prefill scratch exists at another cap (the buffers
  // are sized once; set it before prepare_prefill()). Defined in engine_prefill.cc.
  void set_prefill_chunk_cap(uint32_t cap);
  uint32_t prefill_chunk_cap() const;
  // The device memory the plan leaves free (set before prepare_prefill): prepare_prefill holds linears' prompt slabs
  // there for the session, layer by layer while they fit - l0-int8 every linear's int8 slabs (no requant a chunk), l0
  // the mixer linears' bf16 slabs (no dequant a chunk); TpEngine's rule. Bitwise either way. prefill_resident_bytes:
  // what prepare_prefill held.
  void set_prefill_resident_budget(size_t bytes) { pf_resident_budget_ = bytes; }
  size_t prefill_resident_bytes() const { return pf_resident_bytes_; }

  // one line summing the device memory this engine holds --
  //   memory: model <GB>, kv <GB>, decode state <GB>, prefill scratch <GB>, int8 <GB>,
  //   total <GB> of <device GB>
  // model = the loader report's total (RoPE included); kv = kv_k + kv_v; decode state =
  // the rest of PersistentBuffers plus DecodeScratch; prefill scratch = PrefillScratch's
  // bytes() + lazy_bytes() as allocated NOW; int8 = Int8State::bytes(). The CLIs print it
  // after prepare_prefill(), before the first prefill. Defined in engine_prefill.cc.
  std::string memory_line() const;
  // The five figures memory_line() prints, in bytes: what
  // runtime::plan() predicts for this model, max_len and path, and what
  // tests/runtime/memory_plan_box_test.cc holds it to. Defined in engine_prefill.cc.
  MemoryComponents memory_use() const;

  // snapshots of the session for prefix caching. The GDN state and the
  // conv ring are valid only at the exact position they were computed to, so a restore
  // point needs both; the KV cache of positions [0, pos) is copied by range. Every call
  // is blocking and runs on `imm_` (a synchronous immediate list) outside the captured
  // decode list, which reads `pos` and the persistent buffers these calls write in
  // place. Host pointers are l0::MemKind::Host allocations (device-visible). The caller
  // must not have a prefill or a replay in flight -- none of the public calls leaves one.
  // the exception is a mid-prompt block hook (below): there save_kv's device-to-host
  // copies, and with the MTP head save_state's (from a device copy of the state in its
  // staging - EngineSizes::snap_stage on Qwen3.8, else the sequence's verify slots, idle during a prefill), go on the
  // copy engine and run while the next chunk computes; the host bytes are complete once prefill() returns or throws.
  static constexpr uint32_t kBlock = 2048;
  // with MTP on, the state also carries the
  // head's input hidden h_{pos-1} (MtpBuffers::hh row 0, 10240 B) and the KV the head's
  // own layer (a 17th KV layer); both sizes grow accordingly.
  // with a drafter, its whole ring as well (TapDrafter::ring_bytes, 41.94 MB for
  // Qwen3.8's) - a restore then resumes the drafter where the snapshot found it, not cold.
  size_t state_bytes() const;                 // gdn_state + conv_ring (166.72 MB) [+ hh0] [+ the drafter's ring]
  // n_pos * (fa_layers [+1]) * KvLayout::pos_bytes(), K and V: 4 x 256 x 2 B per layer and
  // position at bf16; 4 x (256 + 2) B at int8 (the rows and their scales).
  size_t kv_bytes(uint32_t n_pos) const;
  // Layout: gdn_state (the LIVE slot) then conv_ring [then hh row 0 | then the drafter's ring]. conv_ring is a
  // ring indexed by pos % kConvRing; the whole ring is copied, so a restore at any
  // pos % 16 is exact.
  void save_state(void* host) const;
  // Writes both (and the hidden row / the drafter's ring), then control.pos = pos, control.n_active = 0.
  // cur_token is NOT restored: prefill at least one id after a restore.
  void load_state(const void* host, uint32_t pos)
    pre(pos <= max_len());
  // Positions [begin, end) of kv_k and kv_v. Host layout: K [16][end-begin][4][256]
  // bf16, then V the same; with MTP on, [17] layers each, the head's cache last. begin == end copies nothing (host
  // may be null). begin <= end <= max_len - for save_kv with a KV page pool, <= the positions its pages hold.
  // int8: K is [layers][end-begin][4][256] int8 rows, then [layers][end-begin][4]
  // fp16 scales (the head's layer last in both), then V the same - kv_bytes(end - begin)
  // bytes. A store holds one form only: the bytes are not convertible, so the prefix cache
  // keys its entries by the engine's form as well (server/prefix_cache.h).
  void save_kv(uint32_t begin, uint32_t end, void* host) const
    pre(begin <= end && end <= (pool_ ? pages_held(cur_) * kKvPage : max_len()));
  // Between snap_beside(true) and snap_beside(false) save_state and save_kv return with their device-to-host copies
  // still running on the copy engine, beside whatever the engine is asked to run next; snap_beside_wait() waits for
  // all of them, snap_beside_done() asks whether they ended. Until then the caller leaves the session they read (and the
  // host memory) alone - but for its next prompt call or step, which rewrites the state and no saved K/V row: those wait
  // for the state's copies alone (snap_state_wait).
  void snap_beside(bool on) { snap_beside_ = on; }
  void snap_beside_wait() const;
  void snap_state_wait() const;
  bool snap_beside_done() const;
  void load_kv(uint32_t begin, uint32_t end, const void* host)
    pre(begin <= end && end <= max_len());

  // called on the host after every prefill chunk whose end position is a
  // multiple of kBlock, with the device idle and the persistent state exactly at
  // `end_pos` (control.pos == end_pos, n_active == 0; cur_token is not yet the argmax),
  // and after the LAST chunk of every prefill (the prompt end), whatever its end, once
  // the first generated id is in cur_token. `is_block_end` tells whether end_pos is a
  // multiple of kBlock. A prompt that ends on a block end gets ONE call. With a hook set,
  // every chunk ends at a block end or at the prompt end: chunk rows are
  // min(chunk, S - pos % S, remaining), S = chunk rounded up to whole kBlocks
  // (runtime/prefill_chunks.h) - kBlock itself up to 2048 rows, 4096 at a 4096-row chunk
  // (the hook then fires at every second block end) to the prompt's end. S follows the call's
  // `chunk`, not the cap: prefill(ids, 1024) at cap 4096 still hooks every 2048. Without one (an empty function, the
  // default), chunking follows the cap alone. If the hook throws, the exception propagates
  // with pos == end_pos: the state holds exactly the chunks written.
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }

  // The selected slot's request's images (runtime/prompt_media.h; a model with a vision tower: Qwen3.8-27B),
  // held for every later prefill, ingest and step of the slot until the next set_media - reset(), load_state()
  // and the snapshots keep them. Only an engine built with the tower loaded (loader::LoadedModel::mrope) takes any;
  // its attention preps are the M-RoPE builds (kernels/mrope.h), the others' the plain ones. A prefill starting at
  // `base` reads the rotary positions of tokens [base - base % 4, end) and the embedding rows over [base, end),
  // wherever a prefix cache restore left base; a step ropes its token at pos + the media's shift
  // (Control::rope_shift, the row table's shift in the row lists). The MTP head and the DFlash drafter keep index
  // positions. null: positions are the index again. A prompt that ends inside an image's tokens is refused by
  // prefill(), and ingest() refuses a token that is not text after the last image: only prefill() reads rows and
  // per-token positions.
  void set_media(std::shared_ptr<const PromptMedia> m);
  const PromptMedia* media() const { return seq().media.get(); }

  // Greedy-generates n ids; on_token is called after each fence (host side,
  // overlaps nothing in v1). Returns the ids.
  //
  // Token i is read out of the control block *before* replay i - it is what
  // the previous fence (the last ingest step, or generation step i-1) sampled.
  // Replay i then embeds it and samples token i+1, so `n` tokens cost `n`
  // replays, `pos` advances by `n`, and the (n+1)-th token is left pending in
  // the control block: two back-to-back generate() calls are one continuous
  // stream.
  std::vector<uint32_t> generate(uint32_t n,
                                 std::optional<std::function_ref<void(uint32_t)>> on_token = {});

  // Over the last generate() call, wall clock around the whole loop (callback
  // included). 0 before the first call.
  double last_tok_per_s() const { return last_tok_per_s_; }
  // The same call, split for breakdown: wall time, and the part of it
  // spent inside execute+fence.wait(). Both in milliseconds.
  double last_gen_ms() const { return last_gen_ms_; }
  double last_fence_ms() const { return last_fence_ms_; }

  // Golden-gate accessors: the per-layer resid tap for the last replay, read
  // back in debug buffer order [layer][m][hidden] bf16. What tap[L] *means* is
  // documented in exactly one place - runtime/capture.h's `debug_resid`
  // paragraph - and is not restated here.
  std::vector<uint16_t> read_debug_resid();  // throws unless debug_resid
  bool debug_resid() const { return own_.tap != nullptr; }

  // --- MTP speculative decoding --------------------------------
  //
  // On iff the model was loaded with its MTP head (`loader::load(..., mtp = true)`).
  // Off, none of this allocates or captures anything and every call below throws.
  // On, the engine also captures three draft lists and a verify list per M = 1..4.
  //
  // One iteration at pos = n, pending id x_n in cur_token[0]:
  //   draft(k)        the head drafts d_1..d_k (greedy, on the card) at positions
  //                   n-1 .. n+k-2 from (h_{n-1}, x_n) and its own chained hidden.
  //                   The ids go to cur_token[1..k] (the verify inputs) and draft_ids();
  //                   draft i's logits (q_i) are row i of mtp_logits_device().
  //                   A host sampler may overwrite cur_token[1..k] before verify().
  //   verify(k)       the main model at M = k + 1 rows (x_n, d_1..d_k at n..n+k): row r's
  //                   argmax in verify_ids()[r], logits in verify_logits_device() [k+1][V],
  //                   the GDN state after every row kept (Control index, no copy), and the
  //                   head's KV rewritten at n-1..n+k-1 from the main hidden.
  //   commit(j, t)    j accepted drafts (0 <= j <= k): pos = n + j + 1, row j's GDN state
  //                   and hidden become live, t is the pending id. Rows past j are stale
  //                   and never read (the causal bound; the conv ring's positions).
  // verify(0) + commit(0, verify_ids()[0]) is one plain token; with MTP on, ingest() and
  // generate() run exactly that (at pos 0, the plain list), so the head's KV stays
  // filled whatever mix of plain and speculative steps the caller runs.
  //
  // Positions: verify(k) needs 1 <= pos and pos + k + 1 <= max_len; max_verify_k() is the
  // largest k allowed now (0 in the last positions: the M = 1 fallback). draft(k) needs
  // the same k.
  static constexpr uint32_t kMaxDraft = MtpBuffers::kMaxK;   // 3
  bool mtp() const { return mtp_ != nullptr; }
  // `pick` (sampled drafting): called on the host after draft list i with the
  // device idle and q_i in mtp_logits_device() row i; its return value replaces the
  // on-card argmax as d_{i+1} (the next draft's input, cur_token[1 + i], draft_ids()).
  // `more` (the server's per-step K): called after draft list i with the device idle and the
  // head's probability for draft i (its softmax at the drafted id, draft_prob.cl); false stops drafting there, so
  // draft_ids() may hold fewer than k. Needs draft_probs().
  void draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t i)>> pick = {},
             std::optional<std::function_ref<bool(uint32_t i, float p)>> more = {});
  // the selected slot has the draft lists with the probability (one-slot engines with the head).
  bool draft_probs() const;
  const std::vector<uint32_t>& draft_ids() const { return seq().draft_ids; }
  const float* mtp_logits_device() const;      // [kMaxDraft][kVocab] fp32, device memory
  // A tap drafter may supply its list: pending projection, draft and verify run in one submit.
  void verify(uint32_t k, l0::CmdList* draft = nullptr);
  // on, the next verifies at 2..8 rows take the main head as the 2-bit candidate pass + the exact rescore
  // where the lists carry it (Qwen3.8's int8 head with loader::LoadedModel::cand_head): verify_ids() is the same argmax,
  // but verify_logits_device() then holds the 2-bit scores - a request that reads the logits (sampled) keeps it off.
  void greedy_head(bool on) { greedy_head_ = on; }
  const uint32_t* verify_ids() const {
    const uint32_t k = seq().verify_k;
    return k == kDeepK32 || k == kDeepK64            ? control_->deep_out
           : k == kWideK || seq().verify_m == 16 ? control_->wide_out
                                                    : control_->out_token;
  }
  // the one-card wide verify list - prompt lookup's long runs, checked 16 rows at once. Built with the
  // MTP head on one sequence slot (the deferred GDN build), the bf16 KV cache and the int8 head; its drafts are an
  // external proposer's (no draft list goes this deep). The caller writes the 15 drafts into control()->wide_cur[1..15]
  // and calls verify(kWideK) (row 0 is cur_token[0]); verify_ids() then reads Control::wide_out, and commit(j, t)
  // takes j up to 15 as after any verify. max_wide_k(): kWideK where the list is built and the rows fit, else 0.
  static constexpr uint32_t kWideK = DecodeScratchDims::kWideM - 1;   // 15
  // the deep lists beside it - 32 and 64 rows (31 / 63 drafts in control()->deep_cur[1..], ids in
  // Control::deep_out), built where the 16-row list is. max_wide_k() is then the deepest k (63, 31, 15) whose list
  // is built, whose rows fit before max_len and that B70_SPEC_LOOKUP_ROWS (a test handle: 16, 32 or 64) allows - the
  // 64-row list up to kDeep64MaxKeys keys (runtime/verify_attn.h, per-depth cap).
  static constexpr uint32_t kDeepK32 = 31, kDeepK64 = 63;
  uint32_t max_wide_k() const;
  bool wide_built() const { return seq().wide != nullptr; }
  bool deep_built(uint32_t k) const { return (k == kDeepK32 ? seq().deep32 : seq().deep64) != nullptr; }
  // The list verify(k) replays for k = kWideK / kDeepK32 / kDeepK64 (probes read its launch labels).
  const CapturedStep* wide_step(uint32_t k) const {
    return k == kWideK ? seq().wide.get() : k == kDeepK32 ? seq().deep32.get() : seq().deep64.get();
  }
  // The deepest k max_wide_k() can return at any position (0 without the 16-row list).
  uint32_t widest_k() const {
    if (!wide_built()) return 0;
    for (const uint32_t k : {kDeepK64, kDeepK32})
      if (deep_built(k) && k + 1 <= deep_rows_) return k;
    return kWideK;
  }
  const float* verify_logits_device() const;   // [k + 1][kVocab] fp32, device memory
  // A sampled acceptance's candidate rows (runtime::TopLogits): the selected slot's rows [0, rows) of its last verify
  // (verify_logits_device(), or its run's rows of the last verify_rows in rows_logits_device()), each row's kTopLogits
  // best ids below the model's vocab_used with their logits, at ids / logits [rows][kTopLogits].
  // top_logits_width(vocab_used): kTopLogits where the binary is built and the sampler masks at the model's
  // vocab_used, else 0 (the caller reads the whole rows).
  static constexpr uint32_t kTopLogits = runtime::kTopLogits;
  uint32_t top_logits_width(uint32_t vocab_used) const;
  void read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows);
  // the selected slot's draft i's head row (mtp_logits_device() row i) as candidates, the same layout at one row.
  void read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i);
  // `rows` fp32 [kVocab] logits rows of this card at `device` as candidates, the same layout: a plain step's row (the
  // decode replay's or the prompt pass's head row), a row draft's (rows_logits_device() row m). No proposer needed.
  void read_top_logits_at(const float* device, uint32_t rows, uint32_t* ids, float* logits);
  // The candidate rows of the last verify_rows' rows [r0, r0 + n) (rows_logits_device()), one read; false (nothing
  // read) where they do not fit the scratch - the caller reads each request's own.
  bool read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n);
  // Whether the next verify_rows also reads its rows' candidates, in its own submission: read_rows_top_logits_into
  // then finds them in host memory.
  void rows_top(bool on) { rows_top_ = on; }
  bool rows_top_read() const { return rows_top_read_; }   // whether the last verify_rows did, for every row
  // The next round's draft behind the running verify (runtime/held_draft.h).
  bool draft_behind(const std::vector<TapDrafter::DraftRun>& runs);
  bool draft_shut() const { return held_.at == HeldDraft::At::Shut; }
  void draft_go() { release_draft(false); }
  void draft_drop() {
    release_draft(true);
    draft_end();
  }
  void draft_end() const;
  void recommit(uint32_t j, uint32_t next_token) pre(next_token < model::Qwen35::kVocab);
  // the drafts of a batched draft's runs from the sessions' readbacks into the slots' Controls
  void take_drafts(const std::vector<TapDrafter::DraftRun>& runs) const;
  void commit(uint32_t j, uint32_t next_token, bool defer_projection = false)
    pre(next_token < model::Qwen35::kVocab);
  // A draft tree in the 16-row tap list, where the drafter holds its saved states (TapDrafter::tree_scratch: DSpine,
  // one slot, the bf16 KV cache and the int8 head - tree_built()). The host writes control()->tree (runtime/
  // draft_tree.h's tree_desc) and wide_cur[1..15] (row r's draft id; rows past the tree any id), then verify_tree();
  // verify_ids() holds each row's argmax. commit_tree(path, t) commits the path's rows (path[0] = 0, path[d] the row
  // at depth d) and the next id t: the rows off the chain's places are moved there first (tree_move.cl), so
  // everything after - the GDN replay, the conv ring, the KV cache, the drafter's projection - is what the chain list
  // of the same ids leaves. A tree that is a chain is the chain list's rows exactly.
  bool tree_built() const { return seq().tree != nullptr; }
  void verify_tree();
  void commit_tree(const std::vector<uint8_t>& path, uint32_t next_token, bool defer_projection = false)
    pre(next_token < model::Qwen35::kVocab);
  void flush_projection() const;
  uint64_t queue_submissions() const { return queue_.submissions(); }
  // verify-cost-m8, tests and probes: whether the verify lists commit by replay (gdn_step's DEFERRED build), whether
  // committed rows are pending (a state read flushes them: one more submission), and the committed GDN state.
  bool gdn_deferred() const { return seq().pend != nullptr; }
  bool gdn_rows_pending() const { return seq().pend && (control_->gdn_pend & 0xFFu) != 0; }
  const void* gdn_state_now() const { return live_gdn_slot(); }
  uint32_t max_verify_k() const;
  // For tests: the MTP buffers and lists (null / throw when MTP is off).
  MtpBuffers* mtp_buffers() { return mtp_.get(); }
  // The last prefill chunk's main hidden rows: bf16 [chunk_cap + 1][hidden], row 1 + r = position
  // (last chunk base + r) post-final-norm (step_mtp_kv). Null before an MTP prefill.
  const l0::Mem* mtp_prefill_hidden() const { return pf_own_.mtp_hid.get(); }
  const CapturedStep& verify_step(uint32_t M) const;
  const CapturedStep& draft_step(uint32_t i) const;
  // tests and probes only (no engine flag, no environment variable): capture the verify lists again under
  // `opt` (CaptureOptions::force_attn: the verify attention v2 or DPAS at every M >= 2 instead of the table's
  // rule) - the MTP head's or the drafter's, whichever this Engine has. Session state is untouched.
  void recapture_verify(const CaptureOptions& opt);
  // the verify lists captured twice (by depth) and their capture time - printed at engine start.
  uint32_t verify_deep_lists() const;
  double verify_deep_capture_ms() const { return verify_deep_ms_; }
  // the 32- and 64-row lookup verify lists' capture time (their binaries loaded and the lists recorded).
  const double* deep_capture_ms() const { return deep_capture_ms_; }
  // The list verify(k) submits at row 0's key count `keys` (pos + 1): tests and probes.
  const CapturedStep& verify_step_at(uint32_t M, uint32_t keys) const;

  // --- a tap drafter (DFlash) -------------------------------------------------
  //
  // On iff the Engine was built with a TapDrafter. Then verify(k) / commit(j, t) / max_verify_k() are the MTP verify's
  // contract with three differences:
  //   - k goes up to max_draft() = drafter->max_k() (7 for DFlash 2's block of 8; up to 15 for a block of 16 -
  //     TapDrafter::wide_block - whose k 8..15 run the 16-row tap list on one slot's pending rows, the bf16 KV cache
  //     and the int8 head, else 7) and the verify list is
  //     build_verify_taps' at M = k + 1 over TapVerifyDims::kSlots (8) GDN slots: row m's state into slot
  //     (live + m) % 8, so commit(j, t) makes row j's state live by setting Control::gdn_live = (live + j) % 8 -
  //     the GDN state is then exactly the state after the last accepted row, rows past j are stale slots that no
  //     list reads before a later verify overwrites them (and the conv ring's positions past n + j are rewritten
  //     before any row reads them - gdn_step.cl's slot disjointness at ring depth 16 >= M + 3);
  //   - the drafts are whatever the caller (the drafter's draft list) wrote into cur_token[1..k]; there is no
  //     draft() / draft_ids() (those are the MTP head's);
  //   - commit(j, t) then replays the drafter's projection of verify rows 0..j - the committed positions
  //     n .. n + j - into its ring (TapDrafter::projection). With defer_projection it runs at the front of the next
  //     batched verify, or flushes before snapshots, plain steps and prefill. Reset/restore discard it. Otherwise
  //     commit projects before returning. Rejected rows are never projected; t has no tap (the next row 0).
  // verify(0) + commit(0, verify_ids()[0]) is one plain token and, with a drafter, is what ingest() and generate()
  // run (pos 0 included: nothing here needs h_{-1}). prefill() fills the ring from the prompt's last window()
  // positions.
  bool has_drafter() const { return drafter_ != nullptr; }
  TapDrafter* tap_drafter() const { return drafter_; }
  // The deepest k verify() takes: kMaxDraft with the MTP head, drafter->max_k() with a drafter, 0 otherwise.
  // The selected slot's (every slot of several keeps its rows pending, so the drafter's whole block).
  uint32_t max_draft() const;
  // The GDN slot count of the verify lists: MtpBuffers::kSlots (MTP) or TapVerifyDims::kSlots (drafter) - the
  // selected slot's (1 with the rows pending: Qwen3.8's every slot with MTP or a drafter).
  uint32_t gdn_slots() const { return seq().states; }
  // a one-slot engine's EngineSizes::df_slots: the drafter's GDN state slots 1..7 (slot-major, one gdn_state each),
  // or with the rows pending (gdn_deferred()) a snapshot's staging; null without a drafter or with several slots
  // (their rows pending, each slot one state in SlotBuffers).
  const l0::Mem* drafter_slots() const { return own_.df_slots.get(); }
  // Replays a list that is not the Engine's own (the drafter's draft and projection lists) on this engine's queue
  // and waits for it: nothing of the Engine's is in flight before or after. The list must only read Control and
  // the buffers it was captured against.
  void replay_aux(l0::CmdList& list);

  // --- sequence slots - several requests on one card ------------------------------------------------
  //
  // `slot_lens` (the constructor's): the engine's sequence slots. Slot q is up to slot_len(q)
  // positions of the KV caches (the main one and the MTP head's), with its own GDN states (gdn_slots() of them: the
  // live one and, with MTP off the pending rows, three speculative), conv ring, Control, head Control and hh rows, and
  // its own copy of every captured list (plain, verify and draft) bound to them - so a slot alone runs the one-slot
  // engine's arithmetic over its own state: bitwise what it computes for that session.
  //
  // with several slots those positions are KV pages of the pool (runtime/buffer_sizes.h, kKvPage):
  // slot q's page p is the cache's page kv_page_table()[slot_base(q) / kKvPage + p] of every FA
  // layer, main and head, and every slot's lists - slot 0's too - and the row lists bind the paged binaries over that
  // table (capture.h, SlotBind). Snapshots (save_kv / load_kv) keep their format whatever the table.
  //
  // Every single-sequence call above and below (reset, ingest, prefill, generate, draft, verify, commit,
  // max_verify_k, pos, max_len, the snapshots, control) acts on the SELECTED slot - select(q); 0 at construction.
  //
  // verify_rows(runs) is ONE decode step over several slots' rows (row table; runtime::build_rows, the
  // small-batch kernels): each run is a slot's pending id and its k drafts (cur_token[0..k] of that slot's Control -
  // draft(k) with the slot selected writes them, as for verify) at the slot's pos .. pos + k; at least two rows, at
  // most kMaxRows, each slot at most once, at pos >= 1 with MTP. rows_ids() / rows_logits_device() then hold every
  // row's argmax and logits in run order, and per run select(slot) + commit(j, t) commits that slot exactly as after
  // its own verify(k) (row j's GDN state live, pos + j + 1, row j's hidden its h_{pos-1}) - or not yet: as after
  // verify(), the run stays committable until the slot's next verify. Rows of one step never read each other's slot
  // (gdn_step's state indices, the KV bases), and a rejected row writes only its own slot's speculative state, ring
  // positions and KV rows past the commit, which nothing reads (B3).
  static constexpr uint32_t kMaxRows = DecodeScratchDims::kM;   // 8
  // with the MTP head beside several Qwen3.8 sequences (the deferred delta-net rows, the int8 head)
  // the row lists also exist at 16 and 32 rows - a step of 9..16 or 17..32 rows runs the wider list, the rows past its
  // n_active the table's padding. max_rows() is a step's ceiling: kMaxWideRows there, kMaxRows elsewhere; every run at
  // most kMaxRows rows (a sequence with pending rows verifies up to kMaxRows - 1 drafts in a row step).
  static constexpr uint32_t kMaxWideRows = DecodeScratchDims::kWideRowsM;   // 32
  // One sequence's steps are its own verify lists' (up to kMaxRows rows, one row too) and, where they are built, the lists
  // of draft trees at 8 and 16 rows.
  uint32_t max_rows() const {
    return rows_wide_[1] ? kMaxWideRows : slots() == 1 && rows_tree_[1] ? kTreeRows : kMaxRows;
  }
  // the row lists' attention at the pool's one form's 8 key blocks a run (BatchRowsBind::attn_blocks, kPoolAttnBlocks:
  // the same blocks as every other list of the pool, so a row's bits do not depend on its list).
  static constexpr uint32_t kRowsAttnBlocks = kPoolAttnBlocks;
  // Tests and probes: every step of m..8 rows on the 16-row list (0: a step on the narrowest list that holds it).
  void probe_rows_wide_from(uint32_t m) { rows_wide_from_ = m; }
  uint32_t slots() const { return static_cast<uint32_t>(seqs_.size()); }
  void select(uint32_t slot)
    pre(slot < slots());
  uint32_t selected() const { return cur_; }
  uint32_t slot_len(uint32_t slot) const { return seqs_.at(slot).len; }
  uint32_t slot_base(uint32_t slot) const { return seqs_.at(slot).base; }
  // the KV page table's host copy (empty with one slot).
  const std::vector<uint32_t>& kv_page_table() const { return pages_; }
  // Probes (probe_pool_speed --profile-rows): what the row lists bind, to build them again with events.
  const BatchRowsBind& rows_bind() const { return rows_bind_; }
  // The cache row (every FA layer's, main and head) of slot q's position p: below the positions its pages hold with a
  // KV page pool, max_len with one sequence.
  uint32_t kv_row(uint32_t slot, uint32_t p) const
    pre(slot < slots())
    pre(p < (pool_ ? pages_held(slot) * kKvPage : slot_len(slot)));
  // --- the KV page pool ----------------------------------------------------------------------------------
  //
  // With several sequences (the constructor's `pool_pages`) every sequence is alike: slot_len = the per-request cap, slot_base its
  // region of the page table (kv_pages(cap) entries a sequence), and its KV pages are taken from the pool as it grows
  // (runtime::KvPool on the host, each new table entry written to the card between submits). Every call that writes
  // KV takes the pages it writes first - prefill (the call's positions), a plain step, draft(k), verify(k),
  // verify_rows and draft_rows (up to pos + k + 1), load_kv - and throws, with nothing written, when the pool cannot
  // cover them; max_verify_k() counts the pages the sequence could still take. reset() gives the selected sequence's
  // pages back and zeroes only their rows below its written bound (bound, kept per sequence). The kernels
  // are the paged builds. A table entry no page backs reads page 0 and
  // is never read or written (every read and write is below the positions the sequence holds).
  uint32_t kv_pool_pages() const { return pool_ ? pool_->pages_total() : 0; }
  uint32_t pages_free() const { return pool_ ? pool_->pages_free() : 0; }
  uint32_t pages_held(uint32_t slot) const { return pool_ ? uint32_t(pool_->pages_of(slot).size()) : 0; }
  // The physical pages slot `slot` holds, its positions' order (empty without a pool).
  std::vector<uint32_t> pool_pages_of(uint32_t slot) const { return pool_ ? pool_->pages_of(slot) : std::vector<uint32_t>{}; }
  // The selected sequence's pages up to position `upto` (exclusive), taken now: false, and nothing changed, when the
  // free pages do not cover them. A pool, and at most the per-request cap.
  bool take_pages(uint32_t upto)
    pre(pool_ != nullptr) { return take_pages_of(cur_, upto, kv_write_from(cur_)); }
  // The selected request's pages past those of positions [0, upto) go back to the pool, zeroed as reset() does; its rows
  // below stay (a prompt that goes back to `upto`, its state loaded there).
  void keep_pages(uint32_t upto);
  // shared prefix pages: slot's next page becomes `from_slot`'s page `index` - its positions [index
  // kKvPage, (index + 1) kKvPage), read-only for both until one writes there (then that one gets a private copy, see
  // take_pages). The caller vouches that both hold the same KV there (the same ids, the page whole). False - nothing
  // changed - unless `slot` holds exactly `index` pages and `from_slot` more.
  bool share_page(uint32_t slot, uint32_t index, uint32_t from_slot);
  struct Run {
    uint32_t slot = 0;
    uint32_t k = 0;   // drafts in the slot's cur_token[1..k]
    // k + 1 ids to verify in place of the slot's cur_token (the pending id first), and a draft tree's parents
    // (runtime/draft_tree.h: row r follows row parent[r], parent[0] unused; empty: a chain). A tree has up to
    // kTreeRows rows; its row r gives what a chain of the ids on its path gives there.
    std::vector<uint32_t> ids{};
    std::vector<uint8_t> parent{};
  };
  static constexpr uint32_t kTreeRows = DecodeScratchDims::kWideM;   // 16
  // Whether a step of `rows` rows may hold draft trees: beside a drafter, in a build with their kernels.
  bool takes_trees(uint32_t rows) const {
    return rows <= max_rows() && rows_tree_[rows <= kMaxRows ? 0 : rows <= kTreeRows ? 1 : 2] != nullptr;
  }
  // commit() of a run whose kept rows are the tree's `path` (path[0] = 0, path[d] the row at depth d): they are moved to
  // a chain's places before anything reads them (src/runtime/row_moves.h), and every state is as after that chain.
  void commit_path(std::span<const uint8_t> path, uint32_t next_token, bool defer_projection = false)
    pre(!path.empty());
  // A step of one chain beside a drafter runs that slot's own verify list (the same bits; its head choice greedy_head()'s),
  // its pending id alone too.
  void verify_rows(const std::vector<Run>& runs)
    pre(slots() >= 2 || drafter_)
    pre(runs.size() <= max_rows());
  // The MTP drafts of several slots at once (runtime::build_draft_rows: the head and lm_head read once a draft index
  // for all of them): runs[r] = (slot, k), 2 <= runs <= kMaxDraftRows, every k in 1..max_verify_k() of its slot and
  // every slot room for max(k). Each run drafts max(k) ids and keeps its first k: they land in its cur_token[1..k] and
  // its draft_ids(), as draft(k) with the slot selected leaves them. `pick(r, i, argmax)` (sampled drafting): called
  // after draft index i, per run, with the device idle and run r's draft logits in rows_logits_device() row r; its
  // return replaces the row's argmax as d_{i+1} (draft()'s `pick`). Up to every slot of a card (SlotDims::kMaxSeqs),
  // the 5..8-row lists on the binaries a tensor-parallel card's row draft lists bind at the head's one-card shapes.
  static constexpr uint32_t kMaxDraftRows = DecodeScratchDims::kM;
  void draft_rows(const std::vector<Run>& runs,
                  std::optional<std::function_ref<uint32_t(size_t r, uint32_t i, uint32_t argmax)>> pick = {});
  const uint32_t* rows_ids() const;            // [rows] the argmax of every row, run order
  const float* rows_logits_device() const;     // [rows][kVocab] fp32, device memory (verify_logits_device()'s)
  void read_rows_logits_into(float* host, uint32_t r0, uint32_t n);   // its rows [r0, r0 + n)
  // The selected slot's Control (shared memory): the pending id cur_token[0], the drafts cur_token[1..k].
  Control* control() const { return control_; }
  // Tests and probes: slot q's device state - its GDN states (state0, then gdn_slots() - 1 at spec), conv ring, hh
  // rows (MTP; [kM + 1][hidden]) - its Control and its KV range.
  struct SlotView {
    const uint8_t* state0 = nullptr;
    const uint8_t* spec = nullptr;
    uint32_t states = 1;
    const uint8_t* ring = nullptr;
    const uint8_t* hh = nullptr;
    Control* control = nullptr;
    uint32_t base = 0, len = 0;
  };
  SlotView slot_view(uint32_t q) const {
    const Seq& s = seqs_.at(q);
    return {s.state0, s.spec, s.states, s.ring, s.hh, s.control, s.base, s.len};
  }

  l0::Context& context() const { return ctx_; }
  const loader::LoadedModel& model() const { return model_; }
  KvCache kv_cache() const { return persist_.kv_lay.form; }
  DecodeBuffers& buffers() { return buffers_; }
  const CapturedStep& step() const { return plain(); }
  // Position of the next token, i.e. how many tokens this session has consumed.
  uint32_t pos() const { return control_->pos; }
  // the selected slot's positions (max_len with one slot).
  uint32_t max_len() const { return seqs_[cur_].len; }

 private:
  // One replay: the precondition, the submit, the wait. Every attention
  // kernel's bound assumes `pos + n_active <= max_len`, and the caller of the
  // list is what guarantees it - the Engine is that caller, so
  // the check lives here permanently and throws rather than replaying past the
  // KV cache and the RoPE table.
  void replay();
  // one plain token with MTP on (verify(0) + commit(0), or the plain list at
  // pos 0 plus the hidden bookkeeping) - what ingest() and generate() run then.
  // With a drafter, verify(0) + commit(0) at every pos.
  void mtp_step1();
  void require_mtp(const char* what) const;
  void require_spec(const char* what) const;   // MTP or a drafter
  // before anything that reads gdn_state directly (prefill, save_state's
  // callers see the live slot): copy the live slot into slot 0 and make 0 live.
  // from the drafter's slots as well.
  void mtp_normalise_live();
  // The live GDN slot's device address (slot 0 = gdn_state; MTP's or the drafter's slots) - the selected sequence's.
  // verify-cost-m8: with the pending rows, flushes them first (the state is then gdn_state, slot 0).
  const void* live_gdn_slot() const;
  // verify-cost-m8: the committed rows the next verify would replay (Control::gdn_pend), into gdn_state now - the
  // flush list at n_active 0. Every reader of the GDN state calls it first; nothing to do without pending rows.
  void flush_gdn() const { flush_gdn(seq()); }
  // a mid-prompt hook's snapshot copies, appended to the copy engine's list (made on first use), and the
  // wait for every one appended so far.
  void snap_copy(void* host, const void* dev, size_t bytes) const;
  void snap_wait() const;
  // defined in engine_prefill.cc: the prefill tail of the drafter's ring - the n staged tap rows
  // (pf_own_.df_taps rows 0..n-1) at positions pos .. pos + n - 1, projected at prefill width (TapDrafter::project_wide)
  // or, where the drafter has no such path, 8 rows a replay.
  // `row`: the staging row the n rows start at (a pass's run).
  void drafter_project_staged(uint32_t pos, uint32_t n, uint32_t row = 0);
  // prefill_runs' ending runs: each slot's prompt end and head row, for prefill_head (row null: none pending).
  struct PassHead {
    uint32_t end = 0;
    const void* row = nullptr;
  };
  std::vector<PassHead> pass_heads_;

  l0::Context& ctx_;
  loader::LoadedModel model_;
  // The two owned groups, then the view over them. Declaration order is the
  // construction order and `buffers_` binds references into the two above it,
  // so this order is load-bearing, not stylistic. `pf_` stays null until the
  // first prefill(): a decode-only Engine allocates no prefill buffer.
  PersistentBuffers persist_;
  DecodeScratch decode_scratch_;
  DecodeBuffers buffers_;
  std::unique_ptr<PrefillScratch> pf_;
  // The function-pointer deleter is what keeps `PrefillEngine` incomplete here;
  // both halves stay null until the first prefill().
  std::unique_ptr<PrefillEngine, void (*)(PrefillEngine*)> pfx_{nullptr, nullptr};
  std::optional<PrefillBackend> pf_backend_;   // unset = default_prefill_backend()
  std::optional<uint32_t> pf_chunk_cap_;       // unset = default_prefill_chunk_cap()
  size_t pf_resident_budget_ = 0, pf_resident_bytes_ = 0;
  bool pf_resident_made_ = false;
  BlockHook block_hook_;
  // the prompt walk's staging of a chunk's images: its rotary positions and the rows that replace image tokens' (made
  // by prepare_prefill)
  [[=gs::Outside("host memory: a chunk's rotary positions and image rows")]]
  std::unique_ptr<prefill::MediaStage> pf_media_;
  // Engine's own allocations (EngineSizes: the debug tap, the drafter's slots, the deferred GDN rows, the deep
  // chain scratch), each null until made.
  EngineBuffers own_;
  // null unless the model carries the MTP head. Declared before step_ so it
  // exists when the lists are captured (constructor body).
  std::unique_ptr<MtpBuffers> mtp_;
  std::string top_variant_;          // read_top_logits_into's binary ("": none built at the model's vocabulary)
  std::unique_ptr<TopLogits> top_;   // its kernels (made and warmed at load)
  StepTopLogits step_top_;           // rows_top's lists over rows_logits_device()
  bool rows_top_ = false;
  bool rows_top_read_ = false;   // rows_top_read
  // the further sequence slots' state (null with one slot).
  std::unique_ptr<SlotBuffers> slot_bufs_;
  CapturedStep step_;   // slot 0's plain list (the other slots' are Seq::plain)

  // one sequence slot - its region of the KV page table, the device addresses of its state, its Control blocks
  // and every list captured for it (slot 0's: the buffers' own state; Seq::bind all null).
  static constexpr uint32_t kNoVerify = 0xFFFFFFFFu;
  struct Seq {
    std::shared_ptr<const PromptMedia> media;   // its images (set_media), or null
    uint32_t base = 0, len = 0;
    SlotBind bind;                  // what its lists were captured with
    Control* control = nullptr;
    Control* hctl = nullptr;        // MTP
    uint8_t* state0 = nullptr;      // GDN state 0, one whole-model state
    uint8_t* spec = nullptr;        // states 1..: MTP's (kSlots - 1) or the drafter's (7), off the pending rows
    uint32_t states = 1;            // its GDN states (gdn_slots())
    uint32_t first = 0;             // the GDN index of its state 0 (the row lists' pool numbering, gdn_index)
    TapVerify tv;                   // what its verify lists bind beside a drafter
    // A deferred commit's projection of its drafter session (one a slot).
    mutable l0::CmdList* pending = nullptr;
    // its last verify was a verify_rows step's run at rows row0 .. (its taps in the rows' tap buffer).
    bool from_rows = false;
    uint32_t rows_row0 = 0;
    uint8_t* ring = nullptr;
    uint8_t* hh = nullptr;          // MTP: [kM + 1] rows ([kWideM + 1] on one slot), row 0 = h_{pos-1}
    std::vector<CapturedStep> plain;   // the plain list of each slot of several (one slot's is step_)
    std::vector<CapturedStep> draft_steps;    // [kMaxDraft], MTP on only
    std::vector<CapturedStep> draft_prob_steps;   // the same ending in draft_prob (every slot)
    std::vector<CapturedStep> verify_steps;   // [M - 1] for M = 1..kSlots
    // two lists per M where the
    // verify-attention table switches an M to DPAS at a depth (runtime/verify_attn.h, a finite dpas_from > 1): the
    // list at M is captured twice - verify_steps by the rule at row 0's key count 1 (v2) and verify_deep with DPAS
    // bound - and verify() submits the deep one when row 0's keys (pos + 1) reach verify_deep_from. Null / never
    // where one list serves every depth.
    std::vector<std::unique_ptr<CapturedStep>> verify_deep;   // [M - 1], parallel to verify_steps
    std::vector<uint32_t> verify_deep_from;
    // the 16-row list (slot 0 of one slot), null where not built: the MTP head's, or a drafter's tap list (its block
    // of 16: verify(k) at k 8..15)
    std::unique_ptr<CapturedStep> wide;
    std::unique_ptr<CapturedStep> deep32, deep64;   // the 32- and 64-row lists, where the 16-row one is
    std::unique_ptr<CapturedStep> tree;   // the draft tree's 16-row tap list (one slot, beside a drafter's wide)
    bool verify_tree = false;             // the last verify was verify_tree()
    std::vector<uint32_t> draft_ids;
    uint32_t verify_k = kNoVerify, verify_pos = 0;
    uint32_t verify_m = 0;   // the last verify list's rows (16: its ids in Control::wide_out)
    // verify-cost-m8 (every slot of several with the MTP head): its slice of own_.gdn_pend (two
    // parities of kernels::gdn_pend_parity_bytes) its verify lists' DEFERRED build replays, and the list that applies
    // them where the state is read. Null elsewhere: the slot builds, gdn_live moved at commit.
    uint8_t* pend = nullptr;
    std::unique_ptr<CapturedStep> flush;
    // Where commit(j) takes row j's hidden: hh row 1 after verify(), the row list's saved row r0 after verify_rows.
    const uint8_t* verify_hidden = nullptr;
    uint32_t kv_end = 0;   // written bound for this sequence (note_kv), what reset() zeroes
    // PrefillRunIn::snap of its last pass: the state there, as save_state lays it out (host memory, lazy)
    std::unique_ptr<l0::Mem> snap_sh;
    bool snapped = false, snap_view = false;
  };
  std::vector<Seq> seqs_;
  uint32_t cur_ = 0;
  Seq& seq() { return seqs_[cur_]; }
  const Seq& seq() const { return seqs_[cur_]; }
  void flush_gdn(const Seq& s) const;   // flush_gdn() for sequence `s` (verify_rows: every run's slot)
  // Slot 0 of several is paged: its own plain list, like every further slot's.
  const CapturedStep& plain() const { return seqs_[cur_].plain.empty() ? step_ : seqs_[cur_].plain.at(0); }
  CapturedStep& plain() { return seqs_[cur_].plain.empty() ? step_ : seqs_[cur_].plain.at(0); }
  // the row lists at M = 2..kMaxRows (index M - 2) and what they read - several slots only.
  std::vector<CapturedStep> rows_steps_;
  std::unique_ptr<CapturedStep> rows_wide_[2];   // the 16- and 32-row lists, where built
  void build_rows_wide();
  // the row lists at 8, 16 and 32 rows for draft trees, where built (takes_trees), and the kept paths
  std::unique_ptr<CapturedStep> rows_tree_[3];
  mutable std::unique_ptr<KeptPaths> kept_;
  void build_rows_tree();
  void flush_moves() const;
  uint32_t rows_wide_from_ = 0;
  uint32_t rows_w_ = 0;                          // the last row step's list width (its ids' Control fields)
  bool rows_defer_ = false;                      // the last row step left its delta-net rows pending
  const uint32_t* own_ids_ = nullptr;            // the last row step was one slot's own list: its ids
  bool takes_own_list(const Run& r) const;
  void verify_own(const Run& r);
  // the selected slot's verify list of k + 1 rows, what it reads from the host written
  CapturedStep& arm_verify(uint32_t k, bool draft);
  // a row step's list of M rows, their candidates (rows_top) and the draft behind it; `most`: the rows its runs may keep
  void submit_rows(l0::CmdList& list, uint32_t M, std::vector<TapDrafter::RowsCommit> most);
  BatchRowsBind rows_bind_;
  std::vector<CapturedStep> draft_rows_steps_;   // MTP: the row draft lists at M = 2..min(slots, kMaxDraftRows)
  DraftRowsBind draft_bind_;
  BatchLayout layout_;
  void setup_slots(const std::vector<uint32_t>& lens, uint32_t pool_pages);
  void capture_slot(uint32_t q);
  uint32_t gdn_index(uint32_t slot, uint32_t k) const { return seqs_[slot].first + k; }
  uint32_t max_draft_of(const Seq& s) const;
  void drop_rows_commits();   // the selected slot's unprojected rows commits (reset / restore discard them)
  void zero_slot();
  // The selected slot's pages behind its first `keep` given back, the rows it wrote on them zeroed; its table's entries too
  void give_back(uint32_t keep);
  void zero_rows(const std::vector<std::pair<uint32_t, uint32_t>>& rows);   // every KV layer's (the head's too)
  // one slot: a bound on the KV positions written since the last zero (all of them until the constructor's
  // reset). reset() zeroes positions [0, kv_end_) only - the rest is still zero, so the bytes match a whole fill. It is
  // raised before pos is lowered (load_state, reset) and by the host's own KV writes (prefill chunks, load_kv);
  // kKvAhead covers the rows a decode, draft or verify step writes past the pos it leaves (a 64-row verify keeps at
  // least one row, a draft chain writes the head's rows up to 3 ahead).
  static constexpr uint32_t kKvAhead = 2 * DecodeScratchDims::kDeepM;
  uint32_t kv_end_ = UINT32_MAX;
  void note_kv(uint32_t end) {
    kv_end_ = std::max(kv_end_, end);
    seqs_[cur_].kv_end = std::max(seqs_[cur_].kv_end, end);   // the pool's per-sequence bound
  }
  // the pool (null with one sequence), a sequence's pages taken (the table entries written), and the same
  // that throws for `what` when the pool is full.
  std::unique_ptr<KvPool> pool_;
  // Pages up to `upto`, and those from `from` on made the sequence's own (a shared one copied first).
  bool take_pages_of(uint32_t slot, uint32_t upto, uint32_t from);
  void need_pages(uint32_t slot, uint32_t from, uint32_t upto, const char* what);
  uint32_t kv_write_from(uint32_t slot) const;   // the first position a step of the slot writes
  void write_table(uint32_t slot, uint32_t index, uint32_t n);   // its entries [index, index + n) to the card
  void copy_rows(uint32_t src_row, uint32_t dst_row, uint32_t n);   // every FA layer's KV rows, main and head
  // the KV page table's host copy (empty with one slot) and the cache rows of slot `s`'s positions
  // [begin, end) as (first row, rows) runs - consecutive pages merged, so one run unless the table scatters them.
  std::vector<uint32_t> pages_;
  std::vector<std::pair<uint32_t, uint32_t>> kv_rows(const Seq& s, uint32_t begin, uint32_t end) const;

  double verify_deep_ms_ = 0;   // the deep lists' capture time
  double deep_capture_ms_[2] = {0, 0};   // the 32- and 64-row lists'
  void capture_verify(uint32_t M, const CaptureOptions& opt);
  void capture_wide(const CaptureOptions& opt);   // the 16-row list where it is built
  // the prefill's own allocations (EnginePrefillSizes: the MTP head's hidden rows, a drafter's tap staging).
  EnginePrefillBuffers pf_own_;
  // the borrowed drafter (its GDN slots or snapshot staging: own_.df_slots), and the prefill's tap staging (bf16
  // [chunk_cap][taps][hidden], lazy: the first prefill).
  TapDrafter* drafter_ = nullptr;
  // verify-cost-m8: with the pending GDN rows (own_.gdn_pend; a slice for every slot of several
  // with the MTP head, Seq::pend) the verify lists bind gdn_step's DEFERRED build (no per-row state; the committed rows
  // are replayed by the next launch), and the slot's flush list (Seq::flush) applies them where the state is read.
  // Null elsewhere: the slot builds, gdn_live moved at commit.
  // the ring copy a commit of rows 16.. runs (gdn_ring_commit.cl) beside the deep lists' chain scratch
  // (own_.gdn_x / conv_x); deep_rows_ the widest rows B70_SPEC_LOOKUP_ROWS allows (64 unset).
  std::unique_ptr<l0::Module> ring_mod_;
  bool greedy_head_ = false;   // verify() writes it into own_.head_gate (head_gate.h; 1: the candidate pass)
  std::unique_ptr<l0::Kernel> ring_k_;
  std::unique_ptr<l0::CmdList> ring_list_;
  // a draft tree's commit: the path's rows to the chain's places (tree_move.cl over the pending GDN rows, the conv
  // ring, the taps and the KV rows), run by commit() where the path leaves the chain
  std::unique_ptr<l0::Module> tree_mod_;
  std::vector<std::unique_ptr<l0::Kernel>> tree_k_;
  std::unique_ptr<l0::CmdList> tree_list_;
  void build_tree_move();
  uint32_t deep_rows_ = 64;
  // the commits of verify_rows runs not yet projected - one rows projection replay for all of them.
  mutable std::vector<TapDrafter::RowsCommit> rows_commits_;
  l0::CmdList* profile_projection_ = nullptr;   // CaptureOptions test/probe override, borrowed
  // Snapshots materialize a deferred projection without changing the logical session.
  mutable l0::Queue queue_;
  mutable l0::Fence fence_;
  // the draft behind a verify, its gate and its submission's fence
  mutable HeldDraft held_;
  bool held_trees_ = false;   // its step holds draft trees: their kept paths move first
  bool held_own_ = false;     // its step is a slot's own list: the slot's own projection, of own_commit_
  TapDrafter::RowsCommit own_commit_;
  l0::CmdList& own_projection(const TapDrafter::RowsCommit& c) const;   // c.n 0: it stores nothing
  mutable std::unique_ptr<l0::Gate> gate_;
  mutable std::optional<l0::Fence> held_fence_;
  void submit_behind();
  void release_draft(bool empty) const;
  // Uploads, readbacks and snapshot copies only, never a token. `mutable`: the
  // save_* calls are const on the session and still append to it.
  mutable l0::CmdList imm_;
  // the copy engine's list for a mid-prompt hook's snapshot copies (null until the first), `snap_async_` set
  // while such a hook runs, `snap_pending_` while copies may be in flight.
  mutable std::unique_ptr<l0::CmdList> snap_bcs_;
  // the snapshots' copies outside such a hook, on a copy-engine list of their own (lazy); snap_beside_: snap_beside
  // The K/V rows have a list of their own: no later call rewrites them, so a call waits for the state's alone.
  mutable std::unique_ptr<l0::CmdList> snap_end_, snap_rows_;
  l0::CmdList& snap_end() const;
  l0::CmdList& snap_rows() const;
  bool snap_beside_ = false;
  // copies of a slot's snap_sh may still run (on snap_rows' list: no step rewrites it, only the next pass with a point)
  mutable bool image_saving_ = false;
  uint8_t* snap_image();   // the selected slot's snap_sh, free to be written
  bool snap_async_ = false;
  mutable bool snap_pending_ = false;
  Control* control_;               // shared memory: the selected slot's (slot 0's is buffers_.control)
  Control* hctl_ = nullptr;        // the selected slot's head control block (slot 0's: MtpBuffers::hctl)
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0, last_fence_ms_ = 0.0;
};

}  // namespace runtime
