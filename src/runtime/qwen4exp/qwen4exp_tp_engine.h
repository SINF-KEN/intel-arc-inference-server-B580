#pragma once
#include <algorithm>
#include <array>
#include <atomic>
#include <deque>
#include <mutex>
#include <numeric>
#include <cstdint>
#include <functional>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/memory.h"
#include "l0/queue.h"
#include "l0/sync_event.h"
#include "loader/qwen4exp_loader.h"
#include "runtime/capture.h"
#include "runtime/control.h"
#include "runtime/held_draft.h"
#include "runtime/kv_pool.h"
#include "runtime/prompt_call.h"
#include "runtime/prompt_media.h"
#include "runtime/buffer_sizes.h"   // KvCache
#include "runtime/qwen4exp/qwen4exp_buffers.h"
#include "runtime/qwen4exp/qwen4exp_capture.h"   // MtpBinding
#include "runtime/qwen4exp/qwen4exp_ple_stage.h"
#include "runtime/qwen4exp/qwen4exp_cpu_experts.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"   // SnapRun, kMaxDraft
#include "runtime/side_thread.h"
#include "runtime/tap_drafter.h"
#include "runtime/top_logits.h"
#include "runtime/tp_protocol.h"

// Qwen3.8-Flash-Next decode with tensor parallelism over two B70s (`--parallel tp`) - Qwen3.8's
// TpEngine arrangement (runtime/tp_engine.h) over this family's lists (runtime/qwen4exp/qwen4exp_capture.h, tp).
//
//   card r   its half of every layer (loader::load_qwen4exp at the tp placement: model::q4_tp_card's shapes), the final
//            mixer and its vocabulary half of the int8 head; the embedding on card 0 (card 1 gathers its row from it
//            over peer access); its own Qwen4ExpBuffers at the card's shapes, Control, crossing buffers and one list.
//
// A token is one replay of each card's list, submitted back to back; the lists order themselves through the crossings
// (src/kernels/tp.cl: tp_send into the peer's landing buffer, tp_sum waiting in the card's own; bounded by
// spin_limit loads, a failure recorded in the card's state words). After both fences (bounded) the host reads the
// state words - any failure throws naming the card and the chunk, and the engine stays failed until reset() - then
// merges the two heads: the larger value, ties to card 0 (its ids are the lower half), written into both Controls'
// out_token and cur_token. Both cards hold the same residual, and it is one card's bit for bit: the crossings are the
// slices form in one card's summation order (runtime/qwen4exp/qwen4exp_capture.h, tp).
//
// At construction: the PLE hash constants on both cards, the expert tier's table check on each card, one discarded
// warm-up step.
//
// `cpu_experts`, b70-decode / b70-serve --host-experts: each card's host-memory half experts computed on the
// CPU (runtime/qwen4exp/qwen4exp_cpu_experts.h, under tp) - a second plain list and a second verify list a card with the
// CPU's hand-offs, picked per step as Qwen4ExpEngine does; the draft steps run the head whole on card 1 (VRAM) and stay
// as they are. The CPU's partials are the card's own bit for bit, so the ids are the GPU route's.
//
// the MTP head (the model loaded with it: whole on card 1, the Split placement): the MTP
// draft / verify / commit as Qwen4ExpEngine's. A verify at k is both cards' verify lists at M = k + 1 (the crossings at
// M rows; card 1 adds the head's KV pass), the host merging each row's two halves as a decode step's. A draft step runs
// the head on card 1 up to its normed row, which card 0 reads over peer access for its half of the head (a
// cross-device event between the two lists); the host merges the two winners. A plain step is verify(0) + commit (the
// GDN slots), as on one card.
//
// the DFlash drafter (`drafter`, in place of the head; split, dflash::DFlashDrafter::attach_split: its layers, ring and
// taps on card 0, its rerank over the full int8 head and its selector on card 1 - the caller builds the head from both
// halves): the verify lists at M = 1..4 without the head's KV pass, card 0's also writing the drafter's taps (the mean
// of H's four streams after each tap layer - H is replicated, so card 0 alone taps every layer); draft_tap runs the
// drafter's layers on card 0, then its head on card 1, and its drafts go into both Controls; commit projects the
// committed rows into the drafter's ring on card 0 (deferred into the next draft's submit); the prefill taps the
// prompt's last window() positions on card 1 into a staging there (under the gated residuals split by rows card 1's
// rows; card 0's into a staging on card 0), copies each chunk's rows into card 0's prefill scratch and projects them
// there; the snapshots carry the ring. Several requests: a drafter session each (its ring, taps, control block and
// lists on both cards; TapDrafter::add_turn_sessions), attached as a pair of Controls a request (request r selected,
// its control_block(0) and (1)); every drafter call selects the calling request's session under run_mu_.
//
// The 16-row verify list (prompt lookup's long runs, Qwen4ExpEngine's contract): each card's list at 16 rows - its
// halves at the card's shapes, the replicated rows as one card's 16-row list - over its own two crossings (landings laid
// out at 16 rows, their own counters), the MoE's partials summed between the down and the finish; the host merges 16
// rows of the two vocabulary halves (Control::wide_out, the values in deep_out). Its commit list a card writes the
// accepted rows' ring slots (each card's indexer tails and PLE rings, the head's tail on card 1).
//
// The 8-row verify lists (the drafter's 4..7 drafts; with the head for its tests only: Q4TpOptions::eight_rows): the
// 16-row list's form at M = 5..8 rows over the same crossings, their ids in Control::cur_token / out_token (the host
// merges each row's two halves from out_value) and copied to wide_cur for the PLE gather and the commit list, which
// writes their accepted rows' ring slots as the 16-row list's.
//
// prefill (defined in b70_qwen4exp_prefill: qwen4exp_tp_prefill.cc, the one-card engine's
// arrangement): each chunk of at most kPfC positions is the tensor-parallel walk (qwen4exp_prefill.h, Q4TpPrefill) on
// both cards' immediate prefill lists - two crossings a layer, card to card copies and cross-device events - then a
// bounded wait on both; the prompt's last row runs prefill_head_tp on both cards and the host merges the two heads as a
// decode step's. Leaves pos += ids.size() and the first generated id pending, the state decode continues from (to the
// prefill's cosine bar against decode's fill, not bitwise: the K halves are summed apart).
//
// Several requests (model.desc.seqs 2..kMaxSeqs, b70-serve --parallel tp --max-num-seqs): each request its own pair of
// cards' state - Card (buffers, Control, crossings, lists), the head's buffers and draft event, its CPU route (one
// CPU pool) and staged PLE rows, its iteration's bookkeeping - and every call acts on the selected request (select;
// bind for a thread), as Qwen4ExpEngine's requests. Their KV is one page pool a card (Qwen4ExpEngine's KV page pool:
// each card's half of the K / V heads, the indexer keys whole, the head's on card 1), one host runtime::KvPool for both,
// so a request's page table is the same on both cards (read_page_table). Two requests' lists never run on the cards at
// once (each pair's crossings spin on the other card): a step, a draft chain and a prompt hold run_mu_, so requests on
// their own threads take turns a step at a time; reset and the snapshot calls hold it too (reset releases a waiting
// prompt list, the snapshots share the copy lists), so they never run beside another request's prompt.
//
// Several requests beside the drafter (build_rows; b70-serve under cli::SlotsEngineT): a step of 2..4 requests is one
// batched draft (the split draft's two lists over every request's block: draft_tap_rows) and one verify of their rows
// (verify_rows) - a list a card over a pair of row cards of their own at 16 rows: the embedding, the linears, the MoE,
// the two crossings and the head's half once over all rows in the 16-row list's form; each request's PLE block, GDN
// step (4-row runs: one launch for all, gdn_step's RUNS build) and attention on its own card's rows (4 a request, or 8
// each of two - the 8-row lists' form); each request's argmaxes into its own Controls, which the host merges as its
// own verify's. Its 4-row runs are the 16-row list's form, not the narrow verify lists' bits (as the 8-row lists are).
// Past 8 requests a step of 2..4 requests takes the same 16-row lists on one row card of its own pair (any of the 16
// requests: few_list), 5..16 the 32- or 64-row list over every request.
namespace runtime::qwen4exp {

struct Q4TpPrefillState;   // runtime/qwen4exp/qwen4exp_tp_prefill.cc

struct Q4TpOptions {
  uint32_t timeout_ms = 30000;                  // one step's fence wait
  uint32_t spin_limit = 0;                      // rounds of loads every wait polls; 0: its form's (tp::spin_rounds)
  bool per_row_moe = false;                     // tests / probes only: CaptureOptions::force_per_row_moe
  bool eight_rows = false;                      // tests / probes only: CaptureOptions::eight_rows (with the head)
};

class Qwen4ExpTpEngine {
 public:
  // `d1` is a view of d0's context; both cards must access each other's memory. `model` was loaded at the tp placement.
  Qwen4ExpTpEngine(l0::Context& d0, l0::Context& d1, loader::Q4LoadedModel model, uint32_t max_len,
                   const Q4TpOptions& opt = {}, CpuExperts::Mode cpu_experts = CpuExperts::Mode::Off,
                   TapDrafter* drafter = nullptr, const CpuExperts* cpu_pool_of = nullptr);
  ~Qwen4ExpTpEngine();
  Qwen4ExpTpEngine(const Qwen4ExpTpEngine&) = delete("an engine owns card memory and lists; pass it by reference");
  Qwen4ExpTpEngine& operator=(const Qwen4ExpTpEngine&) = delete("an engine owns card memory and lists; pass it by reference");

  // The request every other call acts on (0 after construction); bind(seq): the calling thread's calls act on `seq`.
  void select(uint32_t seq);
  uint32_t selected() const { return seq_; }
  void bind(uint32_t seq);
  uint32_t seqs() const { return uint32_t(seqs_.size()); }
  // The KV page pool (0 pages: one request): Qwen4ExpEngine's calls.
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
  // `elastic`) (each card's at once: both pools grow and shrink together): borrow_pages moves the expert tier out of the next segment (its rows back to the host mirrors)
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
  std::vector<uint32_t> read_page_table(uint32_t card, uint32_t seq);

  void reset();
  // reset() and the expert tier back to the load's: the prefill scratch's lent experts as the load left them
  // (POST /v1/control/reset, b70-decode's --prefill-length list)
  void reset_to_load();
  // The selected (bound) request's images: Qwen4ExpEngine::set_media's contract on both cards (each gathers the
  // embedding, so each takes the rows; both read the positions), held across reset().
  void set_media(std::shared_ptr<const PromptMedia> m);
  const PromptMedia* media() const { return q().media.get(); }
  // card `card`'s Level Zero context (card 0 holds the embedding: where a request's images are encoded)
  l0::Context& context(uint32_t card = 0) const;
  // the lent experts' fill waited for and the table rows at it (Qwen4ExpEngine::settle_experts)
  void settle_experts();
  void ingest(const std::vector<uint32_t>& ids);
  std::vector<uint32_t> generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token = {});
  void set_token(uint32_t id);
  uint32_t pending() const;
  uint32_t pos() const;
  uint32_t vocab() const { return model_.desc.vocab; }
  uint32_t max_len() const { return max_len_; }
  double last_tok_per_s() const { return last_tok_per_s_; }
  double last_gen_ms() const { return last_gen_ms_; }
  size_t launches(uint32_t card) const;
  const CapturedStep& step(uint32_t card) const;
  const loader::Q4LoadedModel& model() const { return model_; }
  // The test hooks: card `card`'s 4-stream H after the last replay (bf16 [10240]); fp32 [vocab] logits, both halves;
  // u32 [layers][32] route rows (card 0's - both cards route on the same bits); the crossing's state words.
  std::vector<uint16_t> read_H(uint32_t card);
  std::vector<float> read_logits();
  std::vector<uint32_t> read_routes(uint32_t card);
  // u32 [layers][M][32]: the last verify's route rows on card 0 (M = its k + 1), as Qwen4ExpEngine::read_verify_routes
  std::vector<uint32_t> read_verify_routes();
  // card `card`'s selection of QSA layer `layer` in the last plain step: positions [0, count) then the count. Each card
  // scores and selects on its own (the indexer is whole on both), and a card that picked other blocks would still
  // leave both cards' H equal (each attends its own heads; only the o_proj halves cross), so the lists are compared too.
  std::vector<uint32_t> read_selection(uint32_t card, uint32_t layer);
  // of the last plain step's routed experts, those card `card` read from host memory
  // (step_misses over its half) - a sample off the timed path.
  uint32_t read_step_misses(uint32_t card);
  std::array<uint32_t, tp::kStateWords> state_words(uint32_t card) const;
  void fail_crossing(uint32_t card);   // tests only: `card`'s failure record as a crossing that timed out leaves it
  uint32_t set_timeout(uint32_t ms) { return std::exchange(opt_.timeout_ms, ms); }   // tests only: the bound before
  // Probes only: card `card`'s list rebuilt with a timestamp event a launch, both lists replayed `replays` times;
  // each launch's mean device time in us, walk order (step(card).labels).
  std::vector<double> profile_decode(uint32_t card, uint32_t replays);
  // Probes only: after a verify(k), card `card`'s verify list at k drafts rebuilt with a timestamp event a launch and
  // replayed `replays` times beside the other card's (Control as verify(k) left it); each launch's mean device time in
  // us, walk order, and its labels into `labels`.
  std::vector<double> profile_verify(uint32_t card, uint32_t k, uint32_t replays, std::vector<std::string>* labels);
  // --- several requests (see the header) ---------------------------------------------------------
  // cli::SlotsEngineT's names for the requests and their rows
  static constexpr uint32_t kMaxRows = kWideRows;
  uint32_t slots() const { return seqs(); }
  // Whether request `slot` has no valid state: a call it was in failed on one card, its n-gram rows came too late from
  // the drive, or its prompt pass stopped part way. The cards are well; its reset() or load_state() starts it again.
  bool state_lost(uint32_t slot) const { return seqs_.at(slot)->broken; }
  uint32_t slot_len(uint32_t) const { return max_len_; }
  // two row groups past 4 requests, the 64-row list past 8
  uint32_t max_rows() const { return std::max((group1_ ? 2 : 1) * kWideRows, all_rows_); }
  bool share_page(uint32_t, uint32_t, uint32_t) { return false; }   // no prefix pages shared between requests
  // The row cards and a list a card for each set of 2..4 requests of a group (beside the drafter, without the CPU
  // experts route, where the 16-row list's and the GDN step's RUNS binaries are built); past 4 requests (q4m) also the
  // 32-row list's card and its list over every request (a step over both groups); past 8 requests (two cards' 16) the
  // 64-row list's card, its list and the 32-row list over requests 0..7 on that card, and one 16-row row card for the
  // steps of 2..4 requests (its lists built at a step's first use: few_list). A no-op otherwise.
  void build_rows();
  bool rows_built() const { return groups_[0].cards[0] != nullptr || all_.cards[0] != nullptr; }
  // the drafts a run of row group g's list over `n` of its requests takes at most: alone its own lists', two requests
  // 8 rows each, three one at 8 rows and two at 4, four 4 rows each (group_max_k, as Qwen4ExpEngine::rows_max_k);
  // run_max_k: request `slot`'s in a step over `slots` - its group's count of them
  uint32_t rows_max_k(uint32_t n, uint32_t g = 0) const { return route().rows_max_k(n, g); }
  uint32_t run_max_k(const std::vector<uint32_t>& slots, uint32_t slot) const { return route().run_max_k(slots, slot); }
  // whether rows_price alone deals a step's drafts (RowsPrice::deals_alone)
  double host_expert_fraction() const { return model_.tier.host_fraction(); }
  bool rows_price_deals_alone() const { return rows_price_tp(model_.desc).deals_alone; }
  // what a step over these requests (`slots`) at these drafts (call order) costs: each row group's batched draft passes
  // and list, one group after the other (rows_step_price, ms at rows_price_tp; a step over both groups the 32-row list,
  // rows_list32_price, past 8 requests every step of five or more the 64-row one, rows_list64_price); infinity where a
  // group's list does not take its runs (`made`: the drafts the passes made, where the step verifies fewer)
  double rows_price(const std::vector<uint32_t>& slots, const std::vector<uint32_t>& ks,
                    const std::vector<uint32_t>& made = {}) const {
    const RowsPrice price =
        rows_price_for_tier(rows_price_tp(model_.desc), host_expert_fraction(), model_.desc.experts, model_.desc.top_k);
    return route().price(price, slots, ks, drafter_->draft_rows_max(), made);
  }
  // the row group request `slot`'s drafts batch in (rows_group1: the drafter's session groups), and the one its steps
  // of 2..4 requests verify in (past 8 requests the one 16-row row card's)
  uint32_t group_of(uint32_t slot) const { return route().group_of(slot); }
  uint32_t verify_of(uint32_t slot) const { return route().verify_of(slot); }
  // whether a step over `slots` takes the 32-row list (built, and its requests in both groups), or past 8 requests the
  // 64-row list (built, and two requests or more - five or more where the 16-row row card is built)
  bool spans(const std::vector<uint32_t>& slots) const { return route().spans(slots); }
  // the row lists as the routing sees them
  TpRowsRoute route() const {
    return {group1_, all_rows_, low32_, few_, eight_, {has8(0), has8(1)}, {has84(0), has84(1)}, narrow_ && narrow_on_};
  }
  // probes and tests: whether a spanning step takes the narrow lists where they are built (on: their price and their
  // lists; off: the 32- and 64-row lists at every K)
  void use_narrow(bool on) { narrow_on_ = on; }
  bool narrow_built() const { return narrow_; }
  // tests: every list over several requests captured again at its next step, `positions` the least reach (rows_reach)
  void set_rows_reach(uint32_t positions);
  uint32_t rows_reached() const { return rows_reach_; }
  // Qwen4ExpEngine::verify_rows' contract: run i is request `slot` with its pending id and k drafts in its Controls;
  // afterwards each request is as after its own verify(k) (verify_ids(), read_logits_into(), commit() act on its rows),
  // rows_ids() holds every run's k + 1 argmaxes back to back. A lone run, or one without room for its rows, takes its
  // own verify(k).
  struct Run {
    uint32_t slot, k;
  };
  // probes: each launch of the runs' list on both cards ("d<card> <label>") and its mean us over `replays`
  // verify_rows + commit(0), then "host wall ms" and each card's "d<card> span" (Qwen4ExpEngine::profile_rows; the
  // runs of one group's list, no set with one run at 8 rows)
  std::vector<std::pair<std::string, double>> profile_rows(const std::vector<Run>& runs, uint32_t replays);
  void verify_rows(const std::vector<Run>& runs);
  const uint32_t* rows_ids() const { return rows_ids_.data(); }
  void read_rows_logits_into(float* host, uint32_t r0, uint32_t n);
  // Qwen4ExpEngine::draft_tap_rows' contract over the split draft: the layers' list on card 0, then the head's on card
  // 1, each run's drafts into both of its Controls' cur_token[1..k].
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

  // The expert tier's device read-back at construction: block words read through each card's table.
  size_t expert_words_checked() const { return words_checked_; }
  // --n-gram-location ssd: Qwen4ExpEngine's (one staging both cards read, card 0's ids compared).
  void check_ple_ids(bool on) { ple_check_ = on; }
  std::pair<uint64_t, uint64_t> ple_id_checks() const { return {ple_checked_, ple_mismatched_}; }
  // The selected request's host-memory experts on the CPU (null: not asked for, or none in host memory).
  CpuExperts* cpu_experts() { return q().cpu.get(); }

  // --- prefill (b70_qwen4exp_prefill) ---------------------------------------------------------------
  // Runs `ids` from pos in chunks of `chunk` (0 = prefill_chunk(ids.size())) on both cards, then the head on the last
  // row: pos += ids.size() on both, the first generated id pending in cur_token. A crossing or a card that does not
  // finish within the bound releases both lists, throws naming the card and the chunk, and the engine stays failed
  // until reset().
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk = 0) { prefill(ids, chunk, true, 0); }
  // Several requests' prompt pieces in one call of up to kTpPfChunks passes in flight (prefill_pair_tp, a pass in place
  // of each chunk): run i is request runs[i].slot's next runs[i].n ids from its pos, `last` when they end its prompt.
  // The runs fill the passes in order, each at most model().pf_rows rows (a run that does not fit leads the next with
  // its rest). Per run what prefill() does first (its buffers claimed, its pages taken, its GDN rows flushed, its
  // pending verify and projection dropped / run), then the passes - each run's own state, MTP head pass and DFlash
  // taps on its buffers (the taps of its rows inside the drafter's window of its end, projected into its session's
  // ring after the call) - and each run's state as prefill() leaves it (a run that does not end its prompt: pos + n).
  // An ending run's head runs at prefill_head(slot), before the next call. One run is prefill() of its ids (its head
  // run there): bitwise and launch for launch - unless it has a snapshot point and at most kPfC rows: then the passes,
  // as several runs', its two parts in one pass. Each slot at most once; no block hook (the caller cuts each run at its
  // snapshot points and stores after the call). `snap`: as Qwen4ExpEngine::PrefillRunIn's - the run in two parts split
  // there (in one pass or across two), the state between them copied into the request's shadow, which save_state
  // reads between snap_view(true) and snap_view(false). `reach`: as Qwen4ExpEngine::PrefillRunIn's. A call whose runs
  // all go on (none `last`) leaves the lent experts out of the scratch (Q4LendState::fill): the next call needs it.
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
  };
  // `pass_cap` (a call the stall budget cut, BatchEngineIface::set_pass_cap): every pass holds at most that many rows
  // (one run: prefill() in chunks of that many), so a short call keeps two passes in flight.
  void prefill_runs(std::span<const PrefillRunIn> runs, uint32_t pass_cap = 0);
  // What a call takes, of an engine of `slots` requests with passes of `rows` rows (runtime/prompt_call.h).
  static constexpr CallRules call_rules(uint32_t slots, uint32_t rows) {
    return {.slots = slots, .runs = slots, .rows = rows, .passes = kTpPfChunks, .snap_rows = kSnapAnywhere};
  }
  void snap_view(bool on);
  bool layer_sliced() const { return layer_slice_ > 0 && layer_slice_ < model_.desc.layers; }
  void set_prefill_yield(std::function<bool()> fn) { pf_yield_ = std::move(fn); }
  // The head of slot `slot`'s ending run of the last prefill_runs: both cards' heads on its last row, merged into its
  // Controls (pos = the prompt's end, the first id pending), as after prefill().
  void prefill_head(uint32_t slot);
  // The chunk rows a prompt of n ids takes: kPfC up to kPfCWide + kPfSmallMaxRows ids with every routed expert on the
  // cards, else up to kTpPfChunks x kPfC ids (one group in flight), whose walk leaves a wider scratch's lent tails in
  // place; under kPfLongFrom ids kPfCWide (at most model().pf_rows), whose walk
  // leaves the far tails in place; longer prompts a quarter of n rounded up to whole kPfC, at least kPfCWide and at most
  // model().pf_rows - so a group of kTpPfChunks chunks still fills the pipeline and each host-expert copy serves up to
  // kTpPfChunks x pf_rows ids.
  uint32_t prefill_chunk(size_t n) const;
  // An asked --prefill-chunk is every prompt's chunk rows.
  void set_prefill_asked(uint32_t rows) { asked_ = rows; }
  // Allocates both cards' prefill scratch, fold slots, down rows and the crossing events, and checks every binary the
  // walk binds exists; prefill() calls it. A CLI calls it before timing the first prefill.
  void prepare_prefill();
  // Every layer's host-memory experts read once on each card's read-ahead copy list, both cards at once, waited for;
  // the ms it took. Without it the first prefill after a load pays the first reads of the mirrors (a 4,511-id prefill
  // 6.6 s, later ones ~2 s): b70-serve calls it last at load. (The ~40 MB/s crawl past the 30 s bound was the driver
  // swapping host memory out under the model's page cache, see loader::MappedFile.)
  double read_host_experts();
  size_t prefill_launches() const;   // both cards' prefill lists, since prepare_prefill
  // u32 [layers][pf_rows][32]: every layer's route rows of the last chunk (card 0's; both cards route on the same bits).
  std::vector<uint32_t> read_prefill_routes();
  // block and hook: with a hook every chunk ends at a block end or at the prompt end; the hook runs at each set's
  // snapshot point (prefill: a set's end on a block end, or the prompt's last block end inside its last set) with
  // pos == end and n_active 0 while the cards run the next set or the head - save_state reads the state the walk copied
  // there, save_kv the rows below it - and once at the prompt end (both cards idle, the first generated id pending).
  static constexpr uint32_t kBlock = 2048;
  using BlockHook = std::function<void(uint32_t end_pos, bool is_block_end)>;
  void set_block_hook(BlockHook hook) { block_hook_ = std::move(hook); }

  // --- the server's calls (cli::pp::PipelineEngineAdapterT) --------------------------------------
  // snapshots in the one-card runs and sizes (runtime/qwen4exp/qwen4exp_sizes.h's state_runs / kv_runs over
  // Q4Placement::one). Each one-card run is cut into the cards' pieces: a GDN layer's state is card 0's v-heads then
  // card 1's; a conv ring row's channels q | k | v, each card 0's part then card 1's; a K / V run (int8: a scale run)
  // card 0's rows of its kv head, then card 1's - one contiguous copy a card, so its K / V bytes are not the one-card
  // engine's; the replicated tensors (the indexer keys and tails, the PLE state) are card 0's on save and both cards'
  // on load.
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
  // The last step's logits, both halves (rows 1); pinned host rows for the sampled path.
  void read_logits_into(float* host, uint32_t rows);
  // Qwen4ExpEngine's candidate rows a card at a time: row r's kTopLogits best of card 0's half, then card 1's, at
  // ids / logits [rows][top_logits_width()] (2 kTopLogits: the row's kTopLogits best are among them).
  static constexpr uint32_t kTopLogits = runtime::kTopLogits;
  uint32_t top_logits_width(uint32_t vocab_used) const;
  void read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows);
  // The candidate rows of the last verify_rows' step rows [r0, r0 + n) (rows_ids()' order), one read a group's list a
  // card, every card's started before any is waited on; false (nothing read) where a request verified on its own
  // lists or the rows do not fit the scratch - the caller reads each request's own.
  bool read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n);
  // Whether the next verify_rows also reads its rows' candidates, in its own submission: read_rows_top_logits_into
  // then finds them in host memory.
  void rows_top(bool on) { rows_top_ = on; }
  bool rows_top_read() const { return rows_top_read_; }   // whether the last verify_rows did, for every row
  // draft step i's head row (read_draft_logits_into's: card 0's half, then card 1's) as candidates, one row.
  void read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i);
  float* host_rows(size_t floats);
  // MTP: on iff the model was loaded with its head.
  static constexpr uint32_t kMaxDraft = runtime::qwen4exp::kMaxDraft;
  bool mtp() const { return q().mtp != nullptr; }
  uint32_t max_verify_k() const;
  // `more(i, p)` (greedy; Qwen4ExpEngine::draft's): p merged from the two halves' softmax max and
  // normaliser; false stops drafting there.
  void draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t i)>> pick = {},
             std::optional<std::function_ref<bool(uint32_t i, float p)>> more = {});
  bool draft_probs() const { return mtp(); }
  const std::vector<uint32_t>& draft_ids() const { return q().draft_ids; }
  void verify(uint32_t k);
  const uint32_t* verify_ids() const;
  // The 16-row list: verify(kWideK) checks 15 drafts set by set_draft_input (i up to kWideK - 1), verify_ids() then
  // holds its 16 merged argmaxes and commit(j, t) takes j up to 15. max_wide_k(): kWideK where the list is built and
  // its 16 rows fit at pos, else 0.
  static constexpr uint32_t kWideK = runtime::qwen4exp::kWideK;
  bool wide_built() const { return wide_; }
  uint32_t max_wide_k() const;
  // Probes only: both cards' 16-row list (M = kWideRows; drafts the pending id), an 8-row one (M = 5..8) or the verify
  // list at M rows rebuilt with a timestamp event a launch, replayed `replays` times (each then committed at j 0): each
  // launch's mean device time in us, labelled "d<card> <label>", then (a wide-form list) "host wall ms" (in us) and
  // last "d<card> span" a card (its first launch's start to its last one's end, us).
  std::vector<std::pair<std::string, double>> profile_wide(uint32_t replays, uint32_t M = kWideRows);
  // `defer_projection` (the drafter): its projection of the committed rows runs at the front of the next draft_tap's
  // submit (every other call that reads or rewrites the taps or the ring runs it first).
  void commit(uint32_t j, uint32_t next_token, bool defer_projection = false)
    pre(next_token < model_.desc.vocab);
  void set_draft_input(uint32_t i, uint32_t id);
  void read_draft_logits_into(float* host, uint32_t i);

  // --- the DFlash drafter (see the header) -------------------------------------------------
  TapDrafter* tap_drafter() const { return drafter_; }
  // The deepest k a drafter's round verifies (its max_k within the 4-row lists, or the 8-row ones where they are
  // built); 0 without a drafter.
  uint32_t max_draft() const { return drafter_ ? std::min(eight_ ? kDfRows - 1 : kMaxDraft, drafter_->max_k()) : 0; }
  // The 8-row verify lists (see the header): verify(k) at k = 4..7 runs list M = k + 1.
  static constexpr uint32_t kDfRows = runtime::qwen4exp::kDfRows;
  bool eight_built() const { return eight_; }
  // The drafter's block of k drafts at pos (1 <= k <= max_verify_k()) into both cards' cur_token[1..k]; the readback.
  const dflash::DFlashDraftOut& draft_tap(uint32_t k, float temperature, uint64_t seed);
  bool tap_samples() const { return drafter_ && drafter_->samples(); }
  uint64_t drafter_key() const { return drafter_ ? drafter_->key() : 0; }
  uint32_t drafter_window() const { return drafter_ ? drafter_->window() : 0; }   // prompt lookup inside the drafter
  const l0::Mem& control_block(uint32_t card) const;   // card 1's: the drafter's draft list binds it
  // Card `card`'s device bytes in tp_plan's terms: its model half, every request's KV and decode state (buffers,
  // crossings, the head's on card 1) and with several requests the card's KV page pool once. Not the prefill scratch
  // (prepare_prefill holds it to the plan itself) nor the drafter (its weights and buffers on both cards and its prompt
  // tap stagings).
  MemoryComponents memory_use(uint32_t card) const;

 private:
  struct Card;
  void submit(CapturedStep* l0, CapturedStep* l1, bool wide = false);   // wide: the rows' ids in Control::wide_cur
  void execute_pair(l0::CmdList& l0, l0::CmdList& l1);   // card 1's execute on side_ beside card 0's
  void release_rows();   // after a refused submit: the rows' reads collected, the lists waiting for them released
  void merge_heads();   // the two cards' head halves into both Controls, each row (the larger value, ties to card 0)
  void require_mtp(const char* what) const;
  void require_spec(const char* what) const;   // the head or the drafter
  bool spec_on() const { return q().mtp != nullptr || drafter_ != nullptr; }
  // n staged tap rows at `staging` (on card 0, [row][tap][hidden]) at positions pos .. pos + n - 1 into the
  // drafter's ring, 8 rows a replay of its projection list (the prefill calls it where the wide projection is not built).
  void drafter_project(const void* staging, uint32_t pos, uint32_t n);
  // a deferred commit's projection, now (on card 0, the drafter's), and (`rows`) every request's commits of the row
  // lists in one rows projection (a list a session group)
  void flush_projection(bool rows = true);
  void empty_ring();   // the request's drafter ring, before a prompt call that leaves rows out of it (tap_staging.h)
  void flush_commit();       // a deferred commit's lists, now (both cards)
  void step_plain();    // one decode step: both cards' M = 1 lists
  void mtp_step1();     // the head's plain token: verify(0) + commit(0), or at pos 0 the plain list and R_0
  void flush_gdn();      // the rows the last commit left replayed into gdn_state on both cards (flush lists)
  // a wide-form list at M rows (16, or 5..8); null: the cards' own lists
  void verify_wide(uint32_t M, CapturedStep* l0 = nullptr, CapturedStep* l1 = nullptr);
  [[noreturn]] void fail(const std::string& what);
  // Both cards' crossing state words after `what` finished: a failed wait throws (fail) naming it.
  void check_crossings(const std::string& what);
  // card r's failed crossing in `c`'s state words as a sentence (empty: none)
  static std::string crossing_error(const Card& c, uint32_t r, const std::string& what);
  // the crossings and bindings of a pair of cards (`wide`: the wide-form lists' too)
  void wire(std::array<std::unique_ptr<Card>, 2>& cards, bool wide);
  void ple_init();
  void expert_check();
  CapturedStep capture(Card& c, uint32_t r, ListSpec spec, const MtpBinding* head, const Q4TpBinding* binding);
  CapturedStep build_card(uint32_t r, ProfileEvents* prof, const CpuExperts* cpu = nullptr);

  // Several requests: the selected request's pages up to `upto` taken, their entries written to both cards' tables;
  // its snapshot runs of [begin, end) (one card's host layout) through its table.
  void need_pages(uint32_t upto, const char* what);
  // The positions the bound / selected request's rows may reach: the context, with a pool no further than the pages it
  // holds and the free ones (max_verify_k, max_wide_k).
  uint32_t rows_room() const;
  std::vector<SnapRun> kv_runs_of(uint32_t begin, uint32_t end) const;

  loader::Q4LoadedModel model_;
  uint32_t asked_ = 0;   // --prefill-chunk's width (0: the planner's)
  uint32_t max_len_;
  Q4TpOptions opt_;
  bool rows_top_read_ = false;   // rows_top_read
  bool rows_top_ = false;                   // rows_top
  std::array<std::string, 2> top_variant_;   // read_top_logits_into's binaries, a card's half each ("": none built)
  // the prompt chunks' staged PLE rows (--n-gram-location ssd; host; lazy)
  [[=gs::Outside("--n-gram-location ssd: the prompt chunks' staged PLE rows, host memory outside the device plan")]]
  std::vector<std::unique_ptr<l0::Mem>> ple_chunks_;
  std::unique_ptr<l0::SyncEventPool> ple_landed_;   // an event a slot (a pass: a part) for both cards' gathers (Q4PleChunks)
  bool ple_check_ = false;
  uint64_t ple_checked_ = 0, ple_mismatched_ = 0;
  // Several requests: the cards' descriptors the pools are laid out for, each card's KV page pool (before seqs_: the
  // lists bind it), the host pool and its lock.
  std::deque<model::Qwen4ExpDesc> card_descs_;
  std::vector<std::unique_ptr<Qwen4ExpPool>> pools_;
  std::optional<KvPool> pool_;
  mutable std::mutex pool_mu_;
  static constexpr uint32_t kNoVerify = ~0u, kNoRows = ~0u;
  // A request: its cards, the head's buffers, binding and draft event, the iteration's bookkeeping.
  struct Seq {
    uint32_t index = 0;    // its sequence in the KV page pool
    std::shared_ptr<const PromptMedia> media;   // its images (set_media), or null
    // several requests: its cards' buffers' group in each card's lend (Q4LendState::add_request; kNoGroup: the card
    // lends nothing), and whether they hold lent experts now (from its reset until its next call that uses them)
    std::vector<uint32_t> lend_group;
    bool lent = false;
    uint32_t kv_end = 0xFFFFFFFFu;   // the positions [0, kv_end) it may have written since its reset (all before the
                                     // first)
    // before cards - their lists wait on its events and read its host buffers, so it is destroyed after them.
    std::unique_ptr<CpuExperts> cpu;
    // --n-gram-location ssd: the staged PLE rows both cards' gathers read (before cards: destroyed after their lists)
    std::unique_ptr<Q4PleStage> ple;
    std::unique_ptr<l0::SyncEvent> ple_ready;   // the event both cards' lists wait on before the gather
    std::array<std::unique_ptr<Card>, 2> cards;
    bool broken = false;
    std::vector<uint32_t> draft_ids;
    std::unique_ptr<Qwen4ExpMtpBuffers> mtp;   // the head's buffers on card 1
    MtpBinding mtp_bind;
    std::unique_ptr<l0::SyncEvent> draft_ev;
    uint32_t verify_k = kNoVerify, verify_pos = 0, last_verify_m = 0;
    std::unique_ptr<l0::Mem> snap_sh;   // the state at snap_at of its last prefill_runs' run (PrefillRunIn::snap)
    // the ids its prompt's next call reads: `ahead` of them after the call's `n` (ids[0] at position base)
    struct Next {
      const uint32_t* ids = nullptr;
      uint32_t base = 0, n = 0, ahead = 0;
    } next;
    void warm_next() {   // their n-gram rows into the reader's row cache
      const Next x = std::exchange(next, {});
      if (ple && x.ahead) ple->warm(x.base, x.ids, x.base + x.n, x.ahead);
    }
    uint32_t snap_at = 0;
    bool snap_view = false;
    uint32_t rows_at = kNoRows;   // its first row in the last verify_rows' lists while its logits are read from there
    uint32_t rows_g = 0;          // ... of its group's row cards (kAllRows: the 32-row list's)
    uint32_t rows_tap = 0;        // ... and of the drafter's row taps (its commit's rows projection reads them there)
    bool rings = false;       // the last verify was a wide-form list: its commit runs the commit list
    uint32_t wide_x0 = 0;     // its row 0 id (the commit list's PLE ring reads wide_cur[0])
    l0::CmdList* df_pending = nullptr;   // a deferred commit's projection list
    bool commit_pending = false;         // a deferred commit's lists (each card's wide_commit) not yet submitted
    [[=gs::Outside("pinned host memory: outside the device plan")]] std::unique_ptr<l0::Mem> host_rows;
  };
  std::vector<std::unique_ptr<Seq>> seqs_;
  // verify_rows: a group of up to 4 requests' row cards (16 rows, their own crossings), each card's lists by the set of
  // the group's requests (slot order; lists8: two requests at 8 rows each; lists84 by the set and its request at 8 rows:
  // three requests, the other two at 4; lists2: two at 4 rows each in an 8-row list) and its rows of the drafter's row
  // taps.
  // Up to 4 requests one group; past 4 (two cards' 8) two, requests group1_.. the second's: a step's verify a list a
  // group (the Qwen4 verify lists are built up to 16 rows), each group's logits on its own row cards.
  // narrow: the narrow lists on its cards by (rows a request, the requests' key) - see narrow_
  struct RowGroup {
    std::array<std::unique_ptr<Card>, 2> cards;
    std::array<std::map<std::vector<uint32_t>, CapturedStep>, 2> lists, lists8, lists2;
    std::array<std::map<std::pair<std::vector<uint32_t>, uint32_t>, CapturedStep>, 2> lists84;
    std::array<std::map<std::pair<uint32_t, std::vector<uint32_t>>, CapturedStep>, 2> narrow;
    // CPU hand-offs exist for the 8, 16 and 32 row lists. The deep and narrow lists stay on the cards.
    decltype(lists) cpu_lists, cpu_lists8, cpu_lists2;
    decltype(lists84) cpu_lists84;
    bool restart = false;   // a step on them failed: settle_rows before the next list
  };
  std::array<RowGroup, 2> groups_;
  // past 4 requests the 32-row list's card (kTpRows rows) and a list a card in `lists` under every request (request r's
  // rows at r x 4, the requests that do not step idle in it): a step over both groups; past 8 the same at kTpRows64
  // rows, every step of several requests (no group cards), and beside it the 32-row list over requests 0..7 on the same
  // cards (under low_slots()) for the steps whose requests all sit there
  RowGroup all_;
  uint32_t all_rows_ = 0;   // all_'s rows (0: not built)
  bool low32_ = false;      // past 8 requests: the 32-row list over requests 0..7 built beside the 64-row one
  // Beside the 32- and 64-row lists the narrow ones over the same requests, 1 or 2 rows a request (narrow_stride; a
  // step whose deepest K is 0 or 1): over every request (narrow_width: 8 or 16 rows up to 8 requests, 16 or 32 past 8)
  // and past 8 requests over requests 0..7 (8 or 16 rows) for the steps whose requests all sit there. The 8- and 16-row
  // ones on the 16-row row card (groups_[0], its lists' form), the 32-row one on the 64-row list's card.
  bool narrow_ = false, narrow_on_ = true;
  // the reach a list over several requests is captured to (list_reach): the last one, a new list's; the least
  uint32_t rows_reach_ = kRowsReach, rows_least_ = kRowsReach;
  std::vector<uint32_t> narrow_key(const std::vector<uint32_t>& slots) const {
    return route().narrow_deep(slots) || all_rows_ != kTpRows64 ? every_slot() : low_slots();
  }
  static constexpr uint32_t kAllRows = 2;   // verify_group's group of all_
  RowGroup& row_group(uint32_t g) { return g == kAllRows ? all_ : groups_[g]; }
  std::vector<uint32_t> every_slot() const {   // all_'s lists' key
    std::vector<uint32_t> v(seqs_.size());
    std::iota(v.begin(), v.end(), 0u);
    return v;
  }
  std::vector<uint32_t> low_slots() const {   // the 32-row list's key past 8 requests: requests 0..7
    std::vector<uint32_t> v(kTpRows / kVerifyRows);
    std::iota(v.begin(), v.end(), 0u);
    return v;
  }
  // the rows of the all_ list a step over `slots` takes: past 8 requests the 32-row one for up to 8 requests
  uint32_t all_width(const std::vector<uint32_t>& slots) const { return route().all_width(slots); }
  // the key of the all_ list a step over `slots` (ascending) takes: every request's, or past 8 requests the 32-row list's
  // eight requests - the step's, and the lowest others idle in it (requests 0..7 where the step's all sit there)
  std::vector<uint32_t> all_key(const std::vector<uint32_t>& slots) const {
    if (all_width(slots) == all_rows_) return every_slot();
    std::vector<uint32_t> key = slots;
    for (uint32_t s = 0; key.size() < kTpRows / kVerifyRows; ++s)
      if (!std::ranges::binary_search(slots, s)) key.push_back(s);
    std::ranges::sort(key);
    return key;
  }
  // a 32-row list over eight requests not 0..7, built at the first step that takes it and kept with the kSubsetLists last used
  static constexpr size_t kSubsetLists = 32;
  std::deque<std::vector<uint32_t>> subset_lists_;   // their keys, the least recently used first
  void subset_list(const std::vector<uint32_t>& key);
  bool two_short(const std::vector<uint32_t>& ks) const {   // Qwen4ExpEngine::two_short
    return ks.size() == 2 && ks[0] <= kMaxDraft && ks[1] <= kMaxDraft && (few_ ? eight_ : !groups_[0].lists2[0].empty());
  }
  // row group g's lists of two requests at 8 rows each (has8) and of three with one at 8 rows (has84): built, or past
  // 8 requests built at a step's first use where the 8-row lists are
  bool has8(uint32_t g) const { return few_ ? eight_ : !groups_[g].lists8[0].empty(); }
  bool has84(uint32_t g) const { return few_ ? eight_ : !groups_[g].lists84[0].empty(); }
  // past 8 requests the 16-row row card (groups_[0]) of a step of 2..4 requests: its lists of a set of requests
  // (`order`, ascending) by form - 4 rows each (lists), two at 8 (lists8), two at 4 in the 8-row list (lists2), three
  // with request `wide` at 8 (lists84) - built at the first step that takes them, and kept with the kFewLists last used
  // (a list a card each). Every set up front would be 2,500 sets of 2..4 of 16 requests.
  bool few_ = false;
  enum class Few : uint8_t { Four, Two8, Two4, One8 };
  static constexpr size_t kFewLists = 32;
  std::deque<std::tuple<Few, std::vector<uint32_t>, uint32_t>> few_lists_;   // their keys, the least recently used first
  void few_list(Few form, const std::vector<uint32_t>& order, uint32_t wide);
  uint32_t group1_ = 0;   // the second group's first request (0: one group)
  // verify_rows' runs of one group (kAllRows: all_); `stride` 1 or 2: on the narrow list at that many rows a request
  void verify_group(uint32_t g, const std::vector<Run>& runs, uint32_t stride = 0);
  CapturedStep group_list(uint32_t g, uint32_t r, const std::vector<uint32_t>& order, uint32_t rows, uint32_t wide,
                          uint32_t M, ProfileEvents* prof, CpuExperts* cpu = nullptr);
  std::vector<Run> rows_runs_;          // the last verify_rows' runs, its argmaxes back to back
  std::vector<uint32_t> rows_ids_;
  uint32_t seq_ = 0;   // the selected request
  Seq& q() const { return *seqs_[bound_serial_ == serial_ ? bound_seq_ : seq_]; }
  // bind()'s, a thread each: the engine by a serial no later engine reuses (an address can be: a thread that bound a
  // destroyed engine would read a stale request in an engine built at the same address)
  static thread_local uint64_t bound_serial_;
  static thread_local uint32_t bound_seq_;
  static inline std::atomic<uint64_t> serials_{0};
  const uint64_t serial_ = ++serials_;
  // held by every call that runs lists on both cards (a step, a draft chain, a prompt), by reset and the snapshot
  // calls: one request's at a time (recursive: a prompt's block hooks save from inside it)
  std::recursive_mutex run_mu_;
  uint32_t layer_slice_ = 0;
  bool in_prefill_yield_ = false;
  std::function<bool()> pf_yield_;
  bool yield_prefill(std::unique_lock<std::recursive_mutex>& lock);
  std::function<void(uint32_t, l0::CmdList&, const Qwen4ExpBuffers&, uint32_t, uint64_t)> pf_decode_route_;
  // the drafter for the calling request: run_mu_ held, its session selected
  std::unique_lock<std::recursive_mutex> df_use() {
    std::unique_lock lock(run_mu_);
    drafter_->select(q().index);
    return lock;
  }
  // under run_mu_: Qwen4ExpEngine's rows commits - the requests' commits of verify_rows runs, projected from the row
  // lists' taps on card 0 in one rows projection before the next row list rewrites them
  std::vector<TapDrafter::RowsCommit> rows_commits_;
  // The draft behind a verify: its gate, the row cards whose queues hold it, the drafter's rows moved before it runs
  // (a list a round); submit_behind submits it behind `gr`'s verify, whose taps `moves` puts where the drafter reads them
  HeldDraft held_;
  std::unique_ptr<l0::Gate> gate_;
  RowGroup* held_on_ = nullptr;
  std::optional<l0::CmdList> held_moves_;
  struct TapMove {
    uint32_t to, from, n;   // rows of the drafter's row taps
  };
  void submit_behind(RowGroup& gr, const std::vector<TapMove>& moves);
  void release_draft(bool empty);
  void move_taps(l0::CmdList& list, const std::vector<TapMove>& moves);
  // the runs as the batched draft's passes: a group's blocks packed while they fit its rows, or both groups' in one
  std::vector<std::vector<TapDrafter::DraftRun>> draft_passes(const std::vector<DraftRun>& runs) const;
  // passes i and i + 1 run together (two groups' own passes)
  bool passes_together(const std::vector<std::vector<TapDrafter::DraftRun>>& passes, size_t i) const {
    return i + 1 < passes.size() && group_of(passes[i][0].slot) != group_of(passes[i + 1][0].slot);
  }
  std::vector<ze_command_list_handle_t> take_rows_projection();
  void drop_rows_commits();
  static constexpr uint32_t kNoGroup = 0xFFFFFFFFu;
  // Several requests: the selected request's buffers back from the expert tier, zeroed (before a call that uses them),
  // and lent to it again (after its reset), under run_mu_ (the table rows change under no step).
  void claim();
  void lend_idle();
  // prefill(), or one run of prefill_runs: without `head` the prompt goes on in the next call (no head, no refill of
  // the lent experts), and the drafter's taps are the rows inside its window of `reach` (0: of the ids' end). `snap`:
  // the state at that point, the grid point before the ids' end, into the request's shadow (snap_view), without a hook
  void prefill(const std::vector<uint32_t>& ids, uint32_t chunk, bool head, uint32_t reach, uint32_t snap = 0);
  // every request's and row group's last step and the prompt list waited for (`what` names the caller in the error)
  // before the table rows and the pool's pages change, under run_mu_
  void quiesce(const char* what);
  // After a step over several requests that failed on `gr`: its cards' crossings start again in step, at once or, while a
  // card still runs, in settle_rows. settle_rows runs before any request's next list and before a reset zeroes what that
  // step uses, under run_mu_; it throws while a card still runs.
  void restart_rows(RowGroup& gr);
  void settle_rows();
  SideThread side_;   // card 1's executes
  size_t words_checked_ = 0;
  double last_tok_per_s_ = 0.0, last_gen_ms_ = 0.0;
  BlockHook block_hook_;
  // prefill_runs' ending runs whose head is still to run: the slot, its pass and last row there, its prompt's end (row
  // kHeadRan: prefill() ran it); the call's walk width (Q4TpPrefillState::Dev::tp)
  struct PassHead {
    uint32_t slot, pass, row, end;
    uint32_t rows = 0;   // its pass's rows
  };
  static constexpr uint32_t kHeadRan = ~0u;
  std::vector<PassHead> pass_heads_;
  // the bound request starts anew: a head it never read is not its own any more
  void forget_head() {
    std::erase_if(pass_heads_, [&](const PassHead& h) { return h.slot == q().index; });
  }
  uint32_t pass_w_ = 0;
  bool wide_ = false;        // the 16-row list is built
  bool eight_ = false;       // the 8-row lists are built
  TapDrafter* drafter_ = nullptr;      // split over the cards (layers on card 0), borrowed
  // the prefill's tap staging on card 1: the drafter's window() rows of [taps][hidden] bf16. Each chunk's rows go to
  // card 0 by card 1's copy engine writing card 0's memory: faster than card 0 reading card 1's, and than card 1's walk
  // writing its taps straight into card 0's memory.
  [[=gs::Outside("the drafter's prompt tap staging: the plan's drafter term counts it")]]
  std::unique_ptr<l0::Mem> df_staging_;
  // card 0's: its own rows of the window under the gated residuals' row split (card 1 holds only its half's H and x)
  [[=gs::Outside("the drafter's prompt tap staging: the plan's drafter term counts it")]]
  std::unique_ptr<l0::Mem> df_staging0_;
  // One one-card snapshot run's pieces on the cards: (card, device pointer, host offset within the run, bytes).
  struct Piece {
    uint32_t card;
    uint8_t* dev;
    size_t at, bytes;
  };
  std::vector<Piece> pieces(const SnapRun& r, bool load) const;
  // The state at `pos` as copies into a host image of save_state's layout (the drafter's ring not among them), each
  // tagged with the walk's unit that last writes it before a later chunk does: a layer's mixer unit (2 x layer: its GDN
  // state and conv rows, a QSA layer's open block; `ple`: the PLE layer's ids and ring, written in its gated residual's
  // part) or 2 x layers (the head's pass).
  struct ShadowCopy {
    uint32_t card, unit;
    bool ple;
    const uint8_t* dev;
    size_t at, bytes;
  };
  std::vector<ShadowCopy> shadow_copies(uint32_t pos) const;
  // inside a block hook the prefill runs beside its next set of chunks: the state at the hook's end, the image
  // shadow_copies and the drafter's save_ring wrote (save_state copies it from there)
  const uint8_t* pf_shadow_ = nullptr;
  // inside such a hook: each card's crossing list (the copy engine), save_kv's copies appended after the crossings
  // already on it and not waited for - the prefill waits for both lists before it returns
  std::array<ze_command_list_handle_t, 2> pf_kv_{};
  // each card's copy-engine lists: the snapshots' copies (lazy), those that read what no later call rewrites - the K/V
  // rows, the state's image at snap_at - on one of their own, so that a call waits for the state's alone; snap_beside_:
  // snap_beside
  std::vector<l0::CmdList> snap_copy_, snap_rows_;
  l0::CmdList& snap_copy(uint32_t card);
  l0::CmdList& snap_rows(uint32_t card);
  // before the shadow of a point inside a pass is written: the copies of the last point's image (snap_view) have read it
  void image_saved() {
    if (image_saving_) snap_beside_wait();
  }
  bool image_saving_ = false;
  bool snap_beside_ = false;
  // releases a prefill list waiting on a crossing that will not come and waits (bounded) for both
  // prefill lists to go idle; reset() calls it. The prefill state is lazy and declared LAST, destroyed before the
  // cards whose buffers it points into; its deleter is set where it is made (b70_qwen4exp_prefill).
  std::function<bool()> pf_settle_;
  // set by prepare_prefill - points the table rows at the experts copied into the idle
  // prefill scratch once that copy has finished (Q4LendState::lend; with `wait` after waiting for it); submit() calls
  // it before each step.
  std::function<void(bool wait)> pf_lend_;
  // set by prepare_prefill - the lent experts back as the load left them (reset_to_load)
  std::function<void()> pf_unlend_;
  std::unique_ptr<Q4TpPrefillState, void (*)(Q4TpPrefillState*)> pf_{nullptr, nullptr};
};

}  // namespace runtime::qwen4exp
