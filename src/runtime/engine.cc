#include "runtime/engine.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <numeric>
#include <string>
#include <utility>

#include "common/round_parts.h"
#include "kernels/kernels.h"
#include "model/qwen35.h"
#include "runtime/qwen4exp/qwen4exp_media.h"

namespace runtime {
namespace {
using model::Qwen35;
using Clock = std::chrono::steady_clock;

double ms_since(Clock::time_point t0) {
  return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
}

// The captured list's M. It is runtime/capture.cc's `kCapM` - 1 in this plan -
// and it sizes the tap the same way capture.cc's check_sizes() expects it, so
// the two constants have to move together. (capture.cc keeps it file-local; it
// is the M the kernel *variants* were compiled for, not DecodeBuffers::kM,
// which is the allocation capacity.)
constexpr uint32_t kCapM = 1;
// The tap is bf16 [layers][kCapM][hidden] - the descriptor's layer count
// and hidden size (5120 on Qwen3.8).
size_t tap_elems(const model::ModelDesc& d) { return size_t(d.layers) * kCapM * d.hidden; }
// One bf16 hidden row: the descriptor's hidden x 2 (10240 B on Qwen3.8).
size_t hid_bytes(const model::ModelDesc& d) { return size_t(d.hidden) * 2; }

// Checked in the member-initialiser list so it throws before DecodeBuffers
// allocates ~1.2 GB. runtime::build() checks the same identity, but only after
// the buffers exist and the weights are already resident.
uint32_t checked_max_len(const loader::LoadedModel& m, uint32_t max_len) {
  if (m.max_len != max_len)
    throw std::runtime_error("runtime::Engine: model was loaded with max_len " +
                             std::to_string(m.max_len) + " but the engine was asked for " +
                             std::to_string(max_len) +
                             " - the RoPE table, the KV allocation and the attention variants'"
                             " baked MAXLEN are one number");
  return max_len;
}

// The sequences' caps, checked against max_len before anything is allocated (empty: one sequence of max_len).
// Several sequences share a KV page pool - every cap equal, at most the pool - and max_len is the pool's positions.
std::vector<uint32_t> checked_slots(const loader::LoadedModel& m, uint32_t max_len, std::vector<uint32_t> slots,
                                    uint32_t pool_pages) {
  if (slots.empty() && pool_pages != 0) throw std::runtime_error("runtime::Engine: a KV page pool without sequences");
  if (slots.empty()) return {max_len};
  for (uint32_t l : slots)
    if (l == 0) throw std::runtime_error("runtime::Engine: a sequence slot of 0 positions");
  if (pool_pages == 0) {
    if (slots.size() > 1)
      throw std::runtime_error("runtime::Engine: several sequences share a KV page pool - pass its pages");
    if (slots[0] != max_len)
      throw std::runtime_error("runtime::Engine: one sequence of " + std::to_string(slots[0]) +
                               " positions, but max_len is " + std::to_string(max_len));
  } else {
    if (slots.size() < 2 || std::count(slots.begin(), slots.end(), slots[0]) != std::ptrdiff_t(slots.size()))
      throw std::runtime_error("runtime::Engine: a KV page pool serves two or more sequences of one cap");
    if (uint64_t(pool_pages) * kKvPage != max_len || slots[0] > max_len)
      throw std::runtime_error("runtime::Engine: a pool of " + std::to_string(pool_pages) + " pages of " +
                               std::to_string(kKvPage) + " is max_len " + std::to_string(uint64_t(pool_pages) * kKvPage) +
                               " (asked " + std::to_string(max_len) + "), and a request's cap " +
                               std::to_string(slots[0]) + " at most that");
  }
  if (slots.size() > SlotDims::kMaxSeqs)
    throw std::runtime_error("runtime::Engine: " + std::to_string(slots.size()) + " sequence slots; at most " +
                             std::to_string(SlotDims::kMaxSeqs));
  if (slots.size() > 1) {
    // The row builds bake one whole-model GDN state and ring of Qwen3.8's shape (src/kernels/CMakeLists.txt,
    // BR_GDN_QWEN), and the paged attention at its heads.
    const model::ModelDesc& d = *m.desc;
    const bool qwen38 = d.gdn_layers == 48 && d.gdn_k_heads == 16 && d.gdn_v_heads == 48 && d.fa_q_heads == 24 &&
                        d.fa_kv_heads == 4;
    if (!qwen38)
      throw std::runtime_error("runtime::Engine: sequence slots are built for Qwen3.8; " + d.name +
                               " serves one sequence");
  }
  return slots;
}

// where capture_wide builds the 16-, 32- and 64-row lists - DecodeScratchDims::rows' conditions and the
// int8 head (gemm_sm_i8w's wide builds; the bf16 head has none). Only there is the decode scratch sized for 64 rows.
bool wide_lists(const loader::LoadedModel& m, KvCache kv, size_t seqs) {
  return DecodeScratchDims::rows(*m.desc, m.mtp != nullptr, kv, uint32_t(seqs)) ==
             DecodeScratchDims::kDeepM &&
         m.linears.at({loader::kTopLevel, model::LinearId::LmHead}).kind == model::WeightKind::Int8;
}
// The decode scratch's rows: the deep lists' 64 (above), 32 for several Qwen3.8 sequences with a
// proposer (DecodeScratchDims::rows, as the planner counts them), else 16.
uint32_t scratch_rows(const loader::LoadedModel& m, KvCache kv, size_t seqs, bool drafter) {
  if (wide_lists(m, kv, seqs)) return DecodeScratchDims::kDeepM;
  return seqs > 1 ? DecodeScratchDims::rows(*m.desc, m.mtp != nullptr || drafter, kv, uint32_t(seqs))
                  : DecodeScratchDims::kWideM;
}
}  // namespace

Engine::Engine(l0::Context& ctx, loader::LoadedModel model, uint32_t max_len, bool debug_resid,
               KvCache kv, TapDrafter* drafter, std::vector<uint32_t> slot_lens, uint32_t pool_pages)
    : ctx_(ctx),
      model_(std::move(model)),
      persist_(ctx, checked_max_len(model_, max_len), *model_.desc, kv),
      decode_scratch_(ctx, persist_.max_len, *model_.desc,
                      scratch_rows(model_, kv, checked_slots(model_, max_len, slot_lens, pool_pages).size(),
                                   drafter != nullptr)),
      buffers_(persist_, decode_scratch_),
      own_{.tap = debug_resid ? std::make_unique<l0::Mem>(
                                    ctx, l0::MemKind::Device, EngineDims::sizes(*model_.desc, kv, 1, false, false, true).tap)
                              : nullptr,
            .df_slots = nullptr, .snap_stage = nullptr, .gdn_pend = nullptr, .gdn_x = nullptr, .conv_x = nullptr,
            .head_gate = nullptr},
      // on Qwen3.8's shapes every MTP list keeps its rows pending: no GDN slot past each sequence's state 0
      mtp_(model_.mtp ? std::make_unique<MtpBuffers>(
                            ctx, persist_.max_len, *model_.desc,
                            kv, MtpBuffers::kSlots,
                            static_cast<uint32_t>(checked_slots(model_, max_len, slot_lens, pool_pages).size()),
                            EngineDims::deferred(*model_.desc))
                      : nullptr),
      step_(build(ctx, model_, buffers_, own_.tap.get())),
      queue_(ctx),
      fence_(queue_),
      imm_(l0::CmdList::immediate(ctx)),
      control_(buffers_.control.as<Control>()) {
  top_variant_ = TopLogits::variant(model::Qwen35::kVocab, model_.desc->vocab_used);
  const std::vector<uint32_t> lens = checked_slots(model_, max_len, std::move(slot_lens), pool_pages);
  // the drafter's slots and the deferred GDN rows are made exactly when the plan counts them.
  const EngineSizes es = EngineDims::sizes(*model_.desc, kv, uint32_t(lens.size()), mtp_ != nullptr,
                                           drafter != nullptr, debug_resid, drafter ? drafter->ring_bytes() : 0);
  if (drafter) {
    // one proposer per engine, and the drafter's verify lists at M = 1 .. max_k + 1 over its 8 slots.
    if (mtp_)
      throw std::runtime_error("runtime::Engine: a tap drafter and the MTP head are two proposers - load the "
                               "model without its head (one proposer per server)");
    // 1..7 on the 8-row lists; a block of 16 up to 15 (8..15 on the 16-row tap list, where it is built)
    const uint32_t most = drafter->wide_block() ? kWideK : TapVerifyDims::kSlots - 1;
    if (drafter->max_k() == 0 || drafter->max_k() > most)
      throw std::runtime_error("runtime::Engine: the drafter drafts " + std::to_string(drafter->max_k()) +
                               " ids a block; the verify lists take 1.." + std::to_string(most));
    drafter_ = drafter;
    // one sequence's 7 speculative states, or on the pending rows' shapes the snapshot's staging (several
    // sequences keep their rows pending).
    if (es.df_slots) own_.df_slots = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, es.df_slots);
  }
  // the MTP head's mid-prompt snapshot staging, one for every sequence (EngineSizes::snap_stage)
  if (es.snap_stage) own_.snap_stage = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, es.snap_stage);
  setup_slots(lens, pool_pages);
  {
    // One slot with a proposer on a DEFERRED build's shapes - EngineSizes::gdn_pend
    // with the MTP head every slot of several, each its own slice (a lone request's verify lists the one-slot
    // engine's; a row step flushes them first, verify_rows).
    if (es.gdn_pend) {
      own_.gdn_pend = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, es.gdn_pend);
      const size_t each = es.gdn_pend / seqs_.size();
      for (size_t q = 0; q < seqs_.size(); ++q) {
        Seq& s = seqs_[q];
        s.pend = own_.gdn_pend->as<uint8_t>() + q * each;
        s.bind.gdn_pend = s.pend;
        s.flush = std::make_unique<CapturedStep>(build_gdn_flush(ctx, model_, buffers_, s.bind));
      }
      if (slots() == 1) seqs_[0].tv.gdn_pend = own_.gdn_pend.get();
      // the row lists bind the deferred row build over the same pending rows.
      rows_bind_.pend = own_.gdn_pend->ptr();
    }
  }
  // the int8 head's 2-bit copy - the CLI's beside the MTP head, else a DFlash drafter's own - and the word
  // the verify lists read for the head a step takes (greedy_head).
  if (!model_.cand_head && drafter) model_.cand_head = drafter->candidate_head2();
  if (es.head_gate) {
    own_.head_gate = std::make_unique<l0::Mem>(ctx, l0::MemKind::Shared, es.head_gate);
    *own_.head_gate->as<uint32_t>() = 0;
  }
  if (drafter) {
    // a drafter session per slot; slot 0's verify lists here, the further slots' in capture_slot.
    if (slots() > 1) drafter->add_sessions(ctx, slots());
    if (slots() > 1 || !drafter->wide_block()) {
      rows_bind_.taps = &drafter->rows_taps();   // the row lists copy every row's taps
      rows_bind_.tap_layers = drafter->tap_layers();
    }
    Seq& z = seqs_[0];
    z.tv.gdn_spec = z.spec ? own_.df_slots.get() : nullptr;   // the slot build's; the pending rows read none
    z.tv.slots = z.states;
    z.tv.taps = &drafter->taps();
    z.tv.layers = drafter->tap_layers();
    for (uint32_t M = 1; M <= std::min(drafter->max_k(), TapVerifyDims::kSlots - 1) + 1; ++M) capture_verify(M, {});
    capture_wide({});   // a block of 16's tap list at 16 rows
  }
  if (mtp_) {
    // the draft lists (one per draft index, each writing its own logits row)
    // and the verify lists at M = 1..kSlots. Only the head's model carries these.
    hctl_ = mtp_->hctl.as<Control>();
    seqs_[0].hctl = hctl_;
    for (uint32_t i = 0; i < kMaxDraft; ++i)   // slot 0 of several binds its KV pages
      seqs_[0].draft_steps.push_back(build_draft(ctx, model_, buffers_, *mtp_, i, seqs_[0].bind));
    // the same lists ending with the draft's probability, for the per-step K (every
    // slot's too).
    for (uint32_t i = 0; i < kMaxDraft; ++i)
      seqs_[0].draft_prob_steps.push_back(build_draft(ctx, model_, buffers_, *mtp_, i, seqs_[0].bind, true));
    for (uint32_t M = 1; M <= MtpBuffers::kSlots; ++M) capture_verify(M, {});
    capture_wide({});
  }
  // every further slot's own lists, then the row lists; then every slot reset (slot 0 last: selected).
  // slot 0 of several has its own paged plain list too (step_ stays the one-slot engine's).
  if (slots() > 1) seqs_[0].plain.push_back(build(ctx, model_, buffers_, nullptr, nullptr, 1, {}, seqs_[0].bind));
  for (uint32_t q = 1; q < slots(); ++q) capture_slot(q);
  // the 16- and 32-row lists - the MTP head's sequences on Qwen3.8 with their
  // pending delta-net rows, the int8 head (gemm_sm_i8w's wide rows) and a decode scratch of kMaxWideRows rows,
  // and a drafter's whose batched draft takes that many rows (its rows projection the same).
  const bool wide = slots() > 1 && (mtp_ || (drafter_ && drafter_->draft_rows_max() >= kMaxWideRows)) &&
                    rows_bind_.pend && decode_scratch_.logits.size() >= size_t(kMaxWideRows) * Qwen35::kVocab * 4 &&
                    model_.linears.at({loader::kTopLevel, model::LinearId::LmHead}).kind == model::WeightKind::Int8;
  if (slots() > 1) {
    BatchRowsBind nb = rows_bind_;
    // the 2..8-row lists' attention on the DPAS row build at the pool's one form (verify_attn.h, pool_attn): attn_v2's
    // row build reads a run's keys once a row and rounds apart from the slots' own lists.
    if (pool_attn(kMaxRows, model_.desc->fa_q_heads, model_.desc->fa_kv_heads)) {
      nb.dpas = true;
      nb.attn_blocks = kRowsAttnBlocks;
    }
    for (uint32_t M = 2; M <= kMaxRows; ++M) rows_steps_.push_back(build_rows(ctx, model_, buffers_, nb, M));
  }
  if (wide) build_rows_wide();
  build_rows_tree();
  if (slots() > 1 && mtp_)
    for (uint32_t M = 2; M <= std::min(slots(), kMaxDraftRows); ++M)
      draft_rows_steps_.push_back(build_draft_rows(ctx, model_, buffers_, *mtp_, draft_bind_, M));
  if (!top_variant_.empty()) {   // the candidate kernels built and launched once here (TopLogits::warm)
    top_ = std::make_unique<TopLogits>(ctx_, top_variant_, uint32_t(model::Qwen35::kVocab));
    top_->warm(imm_, buffers_.logits.ptr(), buffers_.attn_part.ptr(), buffers_.attn_part.size());
  }
  for (uint32_t q = slots(); q-- > 0;) {
    select(q);
    reset();
  }
}

// --- sequence slots ----------------------------------------------------------------------------------------

void Engine::build_rows_wide() {
  BatchRowsBind b = rows_bind_;
  b.attn_blocks = kRowsAttnBlocks;
  rows_wide_[0] = std::make_unique<CapturedStep>(build_rows(ctx_, model_, buffers_, b, 16));
  rows_wide_[1] = std::make_unique<CapturedStep>(build_rows(ctx_, model_, buffers_, b, kMaxWideRows));
}

void Engine::build_rows_tree() {
  const model::ModelDesc& d = *model_.desc;
  if (!drafter_ || drafter_->wide_block() || !rows_bind_.pend || !rows_bind_.pages ||
      !pool_attn(kMaxRows, d.fa_q_heads, d.fa_kv_heads) || !RowMover::built() ||
      !rows_trees_built(d, kv_cache() == KvCache::Int8))
    return;
  KeptPaths::Buffers k;
  k.pend = own_.gdn_pend->as<uint8_t>();
  k.pend_each = own_.gdn_pend->size() / slots();
  k.ring = seqs_[0].ring;
  k.rings = slots() > 1 ? slot_bufs_->rings->as<uint8_t>() : nullptr;
  k.ring_bytes = persist_.conv_ring.size();
  k.taps = drafter_->rows_taps().as<uint8_t>();
  k.tap_row = drafter_->tap_layers().size() * hid_bytes(d);
  k.kv = persist_.kv_lay;
  k.kv_k = persist_.kv_k.ptr();
  k.kv_v = persist_.kv_v.ptr();
  kept_ = std::make_unique<KeptPaths>(ctx_, d, k);
  BatchRowsBind b = rows_bind_;
  b.dpas = true;
  b.attn_blocks = kRowsAttnBlocks;
  b.tree = slot_bufs_->control_block(SlotDims::tree_table_at(slots()));
  const bool int8_head =
      model_.linears.at({loader::kTopLevel, model::LinearId::LmHead}).kind == model::WeightKind::Int8;
  b.tree_x = buffers_.logits.ptr();   // written by the list's head, after the last layer
  for (uint32_t i = 0; i < 3; ++i) {
    const uint32_t M = kMaxRows << i;
    // past 8 rows where several requests have their lists, one request's at 16 rows with the same int8 head
    if (i > 0 && !(slots() > 1 ? rows_wide_[i - 1] != nullptr : i == 1 && int8_head)) break;
    if (buffers_.logits.size() < tree_states_bytes(d, M)) break;
    rows_tree_[i] = std::make_unique<CapturedStep>(build_rows(ctx_, model_, buffers_, b, M));
  }
}

void Engine::flush_moves() const {
  if (!kept_ || kept_->moves().empty()) return;
  if (held_.on_cards()) draft_end();   // the draft behind a step runs the same list
  const common::RoundCommit commit_part;
  kept_->moves().fill();
  queue_.execute(kept_->moves().list(), &fence_);
  fence_.wait();
}

void Engine::setup_slots(const std::vector<uint32_t>& lens, uint32_t pool_pages) {
  const model::ModelDesc& d = *model_.desc;
  const uint32_t S = static_cast<uint32_t>(lens.size());
  const size_t state = persist_.gdn_state.size(), ring = persist_.conv_ring.size();
  const size_t hid = size_t(d.hidden) * 2;
  seqs_.resize(S);
  for (uint32_t q = 0; q < S; ++q) {
    seqs_[q].len = lens[q];
    layout_.slots.push_back({lens[q], mtp_ != nullptr});
    seqs_[q].base = layout_.kv_base(q);   // with several slots, a page boundary
  }
  // The GDN states a slot holds: off the pending rows' shapes MTP's kSlots and a drafter's 8 in one slot, else 1 (on
  // them every MTP slot and every drafter slot - its committed rows stay pending); `first` numbers them as the row
  // lists' pool does (index i >= 1 at pool + (i - 1) whole states).
  const bool slot_build = drafter_ && S == 1 && !EngineDims::deferred(d);
  const bool mtp_slots = mtp_ && mtp_->gdn_spec;
  for (uint32_t q = 0; q < S; ++q) {
    Seq& s = seqs_[q];
    s.states = mtp_slots ? MtpBuffers::kSlots : slot_build ? TapVerifyDims::kSlots : 1;
    s.first = q == 0 ? 0 : seqs_[q - 1].first + seqs_[q - 1].states;
  }
  Seq& z = seqs_[0];   // slot 0: the buffers' own state (bind all null but, of several, its pages)
  z.control = control_;
  z.state0 = persist_.gdn_state.as<uint8_t>();
  z.ring = persist_.conv_ring.as<uint8_t>();
  if (mtp_) {
    z.hctl = mtp_->hctl.as<Control>();
    if (mtp_slots) z.spec = mtp_->gdn_spec->as<uint8_t>();
    z.hh = mtp_->hh.as<uint8_t>();
  }
  if (slot_build) z.spec = own_.df_slots->as<uint8_t>();
  if (S == 1) {
    if (!drafter_ || !EngineDims::deferred(d)) return;
    // the row lists of draft trees read a page table: one request's KV is not paged, so page p is page p
    const uint32_t n = kv_pages(lens[0]);
    slot_bufs_ = std::make_unique<SlotBuffers>(ctx_, d, 1, false, n);
    std::vector<uint32_t> same(n);
    std::iota(same.begin(), same.end(), 0);
    imm_.copy(slot_bufs_->pages.ptr(), same.data(), size_t(n) * 4);
    rows_bind_.rows = slot_bufs_->control_block(SlotDims::rows_table_at(1));
    rows_bind_.control = slot_bufs_->control_block(SlotDims::rows_control_at(1));
    rows_bind_.pages = slot_bufs_->pages.as<uint32_t>();
    rows_bind_.seqs = 1;
    return;
  }
  // the KV page pool's table: every sequence's region of kv_pages(cap) entries (its base, layout_'s), all
  // page 0 until it takes pages.
  const uint32_t n_pages = layout_.total() / kKvPage;
  // The further slots' GDN states live in MtpBuffers::gdn_spec (MTP off the pending rows), else SlotBuffers holds one a
  // slot.
  slot_bufs_ = std::make_unique<SlotBuffers>(ctx_, d, S, mtp_slots, n_pages);
  pages_.assign(n_pages, 0);
  pool_ = std::make_unique<KvPool>(pool_pages, S, kv_pages(lens[0]));
  imm_.copy(slot_bufs_->pages.ptr(), pages_.data(), size_t(n_pages) * 4);
  const uint32_t* table = slot_bufs_->pages.as<uint32_t>();
  z.bind.pages = table;
  // GDN index i >= 1 lives at pool + (i - 1) whole states: with MTP's slots MtpBuffers::gdn_spec (slot 0's three, then
  // every further slot's four - MtpDims' `seqs`), else SlotBuffers::states (one a further slot).
  uint8_t* pool = mtp_slots ? mtp_->gdn_spec->as<uint8_t>() : slot_bufs_->states->as<uint8_t>();
  for (uint32_t q = 1; q < S; ++q) {
    Seq& s = seqs_[q];
    s.control = reinterpret_cast<Control*>(slot_bufs_->control_block(SlotDims::control_at(S, q)));
    s.state0 = pool + (size_t(s.first) - 1) * state;
    s.ring = slot_bufs_->rings->as<uint8_t>() + size_t(q - 1) * ring;
    if (s.states > 1) s.spec = s.state0 + state;
    if (mtp_) {
      s.hctl = reinterpret_cast<Control*>(slot_bufs_->control_block(SlotDims::head_control_at(S, q)));
      s.hh = mtp_->hh.as<uint8_t>() + size_t(q) * (DecodeScratchDims::kM + 1) * hid;
    }
    s.bind.control = s.control;
    s.bind.gdn_state = s.state0;
    s.bind.gdn_spec = s.spec;
    s.bind.conv_ring = s.ring;
    s.bind.kv_base = s.base;
    s.bind.hctl = s.hctl;
    s.bind.hh = s.hh;
    s.bind.pages = table + s.base / kKvPage;
  }
  // The row lists' bindings (capture.h, build_rows): their own Control blocks and tables, the pools above, and with
  // MTP the gather over MtpBuffers::hh - every slot's rows (slot q's h_{pos-1} at row q x (kM + 1)), then the saved
  // rows, then the head's input rows (MtpDims::hh_rows).
  BatchRowsBind& b = rows_bind_;
  b.rows = slot_bufs_->control_block(SlotDims::rows_table_at(S));
  b.control = slot_bufs_->control_block(SlotDims::rows_control_at(S));
  b.state_pool = pool;
  b.ring_pool = slot_bufs_->rings->ptr();
  b.pages = table;
  b.seqs = S;
  draft_bind_.pages = table;
  if (mtp_) {
    b.mtp = mtp_.get();
    b.head_rows = slot_bufs_->control_block(SlotDims::head_table_at(S));
    b.hctl = slot_bufs_->control_block(SlotDims::rows_head_control_at(S));
    b.gctl = slot_bufs_->control_block(SlotDims::gather_control_at(S));
    b.table = mtp_->hh.ptr();
    b.saved = mtp_->hh.as<uint8_t>() + size_t(S) * (DecodeScratchDims::kM + 1) * hid;
    b.hin = static_cast<uint8_t*>(b.saved) + size_t(DecodeScratchDims::kWideRowsM) * hid;   // MtpDims::hh_rows
    // The row draft lists: their own head Control and table, the chain rows after the gather's, the logits rows of
    // the decode scratch (read before the verify that rewrites them).
    draft_bind_.hctl = slot_bufs_->control_block(SlotDims::draft_control_at(S));
    draft_bind_.head_rows = slot_bufs_->control_block(SlotDims::draft_table_at(S));
    draft_bind_.dh = static_cast<uint8_t*>(b.hin) + size_t(DecodeScratchDims::kWideRowsM) * hid;
    draft_bind_.logits = buffers_.logits.ptr();
  }
}

void Engine::capture_slot(uint32_t q) {
  // Slot q's own copy of every list slot 0 has (the constructor's), bound to slot q's state (Seq::bind): the same
  // kernels, the same order, its own pointers.
  select(q);
  Seq& s = seq();
  s.plain.push_back(build(ctx_, model_, buffers_, nullptr, nullptr, 1, {}, s.bind));
  if (drafter_) {   // its verify lists and its session's taps (deferred, M = 1 .. max_k + 1)
    s.tv.slots = s.states;
    s.tv.taps = &drafter_->taps();
    s.tv.layers = drafter_->tap_layers();
    for (uint32_t M = 1; M <= max_draft() + 1; ++M) capture_verify(M, {});
  }
  if (!mtp_) return;
  for (uint32_t i = 0; i < kMaxDraft; ++i) {
    s.draft_steps.push_back(build_draft(ctx_, model_, buffers_, *mtp_, i, s.bind));
    s.draft_prob_steps.push_back(build_draft(ctx_, model_, buffers_, *mtp_, i, s.bind, true));
  }
  for (uint32_t M = 1; M <= MtpBuffers::kSlots; ++M) capture_verify(M, {});
}

Engine::~Engine() {
  try {   // never free buffers under a running list
    draft_end();
  } catch (...) {
  }
}

void Engine::select(uint32_t slot) {
  cur_ = slot;
  control_ = seqs_[slot].control;
  hctl_ = seqs_[slot].hctl;
  if (drafter_) drafter_->select(slot);   // the drafter's calls act on the slot's session
}

void Engine::zero_slot() {
  // exactly the selected slot's persistent state - what reset() zeroes for one slot.
  Seq& s = seq();
  // what the sequence wrote (bound, as reset() takes it for one slot), read before Control is zeroed.
  s.kv_end = std::max(s.kv_end, s.control->pos + kKvAhead);
  const size_t state = persist_.gdn_state.size();
  imm_.fill(s.control, 0u, sizeof(Control));
  s.control->rope_shift = s.media ? s.media->shift : 0;   // the request's images outlive a reset
  imm_.fill(s.state0, 0u, state);
  imm_.fill(s.ring, 0u, persist_.conv_ring.size());
  if (mtp_) {
    imm_.fill(s.hctl, 0u, sizeof(Control));
    if (s.states > 1) imm_.fill(s.spec, 0u, state * (s.states - 1));
    imm_.fill(s.hh, 0u, size_t(DecodeScratchDims::kM + 1) * model_.desc->hidden * 2);
  }
  if (drafter_) {   // its speculative states (one slot) and its drafter session
    if (s.states > 1) imm_.fill(s.spec, 0u, state * (s.states - 1));
    drafter_->reset(imm_);
  }
  // Its KV range, every layer (K, V and at int8 the scales; the head's layer too) - its pages.
  // a pool's sequence gives its pages back - only their rows below its written bound are zeroed (the rest are
  // still zero), and its table entries point at page 0 again.
  if (pool_) give_back(0);
  else zero_rows(kv_rows(s, 0, s.len));
}

void Engine::keep_pages(uint32_t upto) {
  if (!pool_) return;
  draft_end();
  Seq& s = seq();
  s.kv_end = std::max(s.kv_end, s.control->pos + kKvAhead);
  give_back(kv_pages(upto));
}

void Engine::give_back(uint32_t keep) {
  Seq& s = seq();
  const uint32_t held = uint32_t(pool_->pages_of(cur_).size());
  const uint32_t bound = uint32_t(std::min<uint64_t>(s.kv_end, uint64_t(held) * kKvPage));
  if (keep == 0) s.kv_end = 0;
  if (keep >= held) return;
  std::vector<std::pair<uint32_t, uint32_t>> rows;
  for (const KvPool::Zero& z : pool_->release(cur_, bound, keep)) rows.push_back({z.page * kKvPage, z.rows});
  s.kv_end = std::min(bound, keep * kKvPage);
  const uint32_t first = s.base / kKvPage + keep;
  std::fill(pages_.begin() + first, pages_.begin() + first + (held - keep), 0u);
  imm_.copy(slot_bufs_->pages.as<uint32_t>() + first, pages_.data() + first, size_t(held - keep) * 4);
  zero_rows(rows);
}

void Engine::zero_rows(const std::vector<std::pair<uint32_t, uint32_t>>& rows) {
  const auto range = [&](const KvLayout& L, l0::Mem& k, l0::Mem& v) {
    for (uint32_t l = 0; l < L.layers; ++l)
      for (const auto& [row, n] : rows) {
        const KvLayer x = L.at_base(L.layer(k.ptr(), v.ptr(), l), row);
        imm_.fill(x.k, 0u, size_t(n) * L.row_bytes());
        imm_.fill(x.v, 0u, size_t(n) * L.row_bytes());
        if (x.int8()) {
          imm_.fill(x.ks, 0u, size_t(n) * L.scale_row_bytes());
          imm_.fill(x.vs, 0u, size_t(n) * L.scale_row_bytes());
        }
      }
  };
  range(persist_.kv_lay, persist_.kv_k, persist_.kv_v);
  if (mtp_) range(mtp_->kv_lay, mtp_->kv_k, mtp_->kv_v);
}

std::vector<std::pair<uint32_t, uint32_t>> Engine::kv_rows(const Seq& s, uint32_t begin, uint32_t end) const {
  std::vector<std::pair<uint32_t, uint32_t>> runs;
  if (pages_.empty()) {   // one slot: its positions are the rows
    if (begin < end) runs.push_back({s.base + begin, end - begin});
    return runs;
  }
  for (uint32_t p = begin; p < end;) {
    const uint32_t n = std::min(end, (p / kKvPage + 1) * kKvPage) - p;   // to the page's end
    const uint32_t row = pages_[(s.base + p) / kKvPage] * kKvPage + p % kKvPage;
    if (!runs.empty() && runs.back().first + runs.back().second == row)
      runs.back().second += n;
    else
      runs.push_back({row, n});
    p += n;
  }
  return runs;
}

uint32_t Engine::kv_row(uint32_t slot, uint32_t p) const {
  return kv_rows(seqs_[slot], p, p + 1).at(0).first;
}

uint32_t Engine::kv_write_from(uint32_t slot) const {
  const uint32_t pos = seqs_.at(slot).control->pos;
  return mtp_ && pos > 0 ? pos - 1 : pos;   // with the MTP head a step rewrites the head's row at pos - 1
}

void Engine::write_table(uint32_t slot, uint32_t index, uint32_t n) {
  const uint32_t first = seqs_.at(slot).base / kKvPage + index;
  std::copy(pool_->pages_of(slot).begin() + index, pool_->pages_of(slot).begin() + index + n, pages_.begin() + first);
  imm_.copy(slot_bufs_->pages.as<uint32_t>() + first, pages_.data() + first, size_t(n) * 4);
}

void Engine::copy_rows(uint32_t src_row, uint32_t dst_row, uint32_t n) {
  flush_moves();
  // Every FA layer's rows (K, V and at int8 the scales; the head's layer too), as zero_slot walks them.
  const auto range = [&](const KvLayout& L, l0::Mem& k, l0::Mem& v) {
    for (uint32_t l = 0; l < L.layers; ++l) {
      const KvLayer base = L.layer(k.ptr(), v.ptr(), l);
      const KvLayer s = L.at_base(base, src_row), d = L.at_base(base, dst_row);
      imm_.copy(d.k, s.k, size_t(n) * L.row_bytes());
      imm_.copy(d.v, s.v, size_t(n) * L.row_bytes());
      if (s.int8()) {
        imm_.copy(d.ks, s.ks, size_t(n) * L.scale_row_bytes());
        imm_.copy(d.vs, s.vs, size_t(n) * L.scale_row_bytes());
      }
    }
  };
  range(persist_.kv_lay, persist_.kv_k, persist_.kv_v);
  if (mtp_) range(mtp_->kv_lay, mtp_->kv_k, mtp_->kv_v);
}

bool Engine::take_pages_of(uint32_t slot, uint32_t upto, uint32_t from) {
  contract_assert(pool_ != nullptr);
  const uint32_t before = uint32_t(pool_->pages_of(slot).size());
  if (!pool_->take(slot, upto)) return false;
  const uint32_t now = uint32_t(pool_->pages_of(slot).size());
  if (now != before) write_table(slot, before, now - before);
  // a shared page about to be written becomes the sequence's own - a fresh page with the rows below its
  // position copied on the card (the KV it holds; with the MTP head a step rewrites the head's row at pos - 1, but the
  // main row there is the sequence's), its table entry swapped; the other holders keep the old one.
  const uint32_t below = std::max(from, seqs_.at(slot).control->pos);
  for (uint32_t i = from / kKvPage; i < std::min(before, kv_pages(upto)); ++i) {
    uint32_t old = 0, fresh = 0;
    if (!pool_->make_private(slot, i, &old, &fresh)) return false;
    if (old == fresh) continue;
    const uint32_t keep = below > i * kKvPage ? std::min(below - i * kKvPage, kKvPage) : 0;
    if (keep != 0) copy_rows(old * kKvPage, fresh * kKvPage, keep);
    seqs_[slot].kv_end = std::max(seqs_[slot].kv_end, i * kKvPage + keep);
    write_table(slot, i, 1);
  }
  return true;
}

bool Engine::share_page(uint32_t slot, uint32_t index, uint32_t from_slot) {
  contract_assert(pool_ != nullptr);
  if (from_slot == slot || pool_->pages_of(slot).size() != index || pool_->pages_of(from_slot).size() <= index)
    return false;
  pool_->share(slot, index, from_slot);
  write_table(slot, index, 1);
  return true;
}

void Engine::need_pages(uint32_t slot, uint32_t from, uint32_t upto, const char* what) {
  if (!pool_ || take_pages_of(slot, upto, from)) return;
  throw std::runtime_error(std::string("runtime::Engine::") + what + ": the KV pool has no free page for slot " +
                           std::to_string(slot) + "'s positions up to " + std::to_string(upto) + " (" +
                           std::to_string(pool_->pages_total()) + " pages, " + std::to_string(pool_->pages_free()) +
                           " free) - nothing was written");
}

bool Engine::takes_own_list(const Run& r) const {
  return drafter_ && !drafter_->wide_block() && is_chain(r.parent) && r.k < seqs_.at(r.slot).verify_steps.size();
}

void Engine::verify_own(const Run& r) {
  const uint32_t keep = cur_;
  select(r.slot);
  if (!r.ids.empty()) {
    if (r.ids.size() != r.k + 1)
      throw std::runtime_error("runtime::Engine::verify_rows: a run's ids are its k + 1 rows'");
    std::ranges::copy(r.ids, control_->cur_token);
  }
  CapturedStep& list = arm_verify(r.k, false);
  own_ids_ = control_->out_token;
  held_own_ = true;
  submit_rows(list.list, r.k + 1, {{r.slot, 0, r.k + 1, control_->pos}});
  control_->gdn_pend &= ~0xFFu;   // as verify()
  select(keep);
}

void Engine::submit_rows(l0::CmdList& list, uint32_t M, std::vector<TapDrafter::RowsCommit> most) {
  std::array<ze_command_list_handle_t, 2> h{list.handle(), nullptr};
  uint32_t nh = 1;
  step_top_.drop();
  if (rows_top_ && top_)
    if (l0::CmdList* top = step_top_.list(ctx_, *top_, buffers_.logits.ptr(), buffers_.logits.size(), M,
                                          buffers_.attn_part.ptr(), buffers_.attn_part.size()))
      h[nh++] = top->handle();
  rows_top_read_ = nh == 2;
  queue_.execute(nh, h.data(), &fence_);
  std::exception_ptr behind;   // thrown once the verify has ended
  if (held_.at == HeldDraft::At::Asked) {
    held_.most = std::move(most);
    try {
      submit_behind();
    } catch (...) {
      behind = std::current_exception();
    }
  }
  fence_.wait();
  if (behind) std::rethrow_exception(behind);
}

void Engine::verify_rows(const std::vector<Run>& runs) {
  common::round_verify();
  flush_projection();   // the rows' tap buffer is rewritten below
  if (runs.size() == 1 && takes_own_list(runs[0])) return verify_own(runs[0]);
  own_ids_ = nullptr;
  held_own_ = false;
  RowRuns rr;
  // The list's width first (below).
  uint32_t M = 0;
  bool tree = false;   // a chain past a list's 8 rows a run is a tree's list too
  for (const Run& r : runs) {
    M += r.k + 1;
    tree = tree || !is_chain(r.parent) || r.k >= kMaxRows;
  }
  if (tree && !takes_trees(M))
    throw std::runtime_error("runtime::Engine::verify_rows: no lists for draft trees at " + std::to_string(M) + " rows");
  // an 8-row step stays on its own list at any depth: its attention is the 16-row list's DPAS row build (beside the
  // wide lists), its linears narrower.
  const bool on16 = rows_wide_[0] && rows_wide_from_ && M >= rows_wide_from_;
  const uint32_t W = tree                      ? (M <= kMaxRows ? kMaxRows : M <= kTreeRows ? kTreeRows : kMaxWideRows)
                     : M <= kMaxRows && !on16 ? M
                     : M <= 16                ? 16
                                              : kMaxWideRows;
  auto* const table_of_trees =
      tree ? reinterpret_cast<TreeRow*>(slot_bufs_->control_block(SlotDims::tree_table_at(slots()))) : nullptr;
  const bool defer = rows_bind_.pend != nullptr;
  rows_defer_ = defer;
  M = 0;
  for (const Run& r : runs) {
    const Seq& s = seqs_.at(r.slot);
    const uint32_t pos = s.control->pos;
    // beside the wide lists a sequence's run takes up to kMaxRows - 1 drafts (its rows pending).
    const uint32_t kmax = tree ? kTreeRows - 1 : rows_wide_[1] ? kMaxRows - 1 : max_draft_of(s);
    if ((!r.ids.empty() && r.ids.size() != r.k + 1) || (!r.parent.empty() && r.parent.size() != r.k + 1) ||
        (r.ids.empty() && r.k >= kMaxRows))
      throw std::runtime_error("runtime::Engine::verify_rows: a run's ids and parents are its k + 1 rows'");
    if (r.k > kmax || (mtp_ && pos == 0) || size_t(pos) + r.k + 1 > s.len)
      throw std::runtime_error("runtime::Engine::verify_rows: slot " + std::to_string(r.slot) + ": k " +
                               std::to_string(r.k) + " at pos " + std::to_string(pos) + " (k <= " +
                               std::to_string(kmax) + ", pos >= 1 with the MTP head, pos + k + 1 <= its " +
                               std::to_string(s.len) + " positions)");
    const uint32_t* ids = r.ids.empty() ? s.control->cur_token : r.ids.data();
    for (uint32_t j = 0; j <= r.k; ++j)
      if (ids[j] >= Qwen35::kVocab)
        throw std::runtime_error("runtime::Engine::verify_rows: slot " + std::to_string(r.slot) + "'s id " +
                                 std::to_string(ids[j]) + " in row " + std::to_string(j) +
                                 " is outside the vocabulary");
    need_pages(r.slot, kv_write_from(r.slot), pos + r.k + 1, "verify_rows");   // the rows' KV (main, head)
    // the deferred row build replays the slot's committed rows itself (state 0, gdn_live 0 - every
    // commit of a deferred slot leaves it there); the slot build reads a flushed state.
    if (!defer) flush_gdn(s);
    RowRun x;
    x.slot = r.slot;
    x.pos = pos;
    x.rows = r.k + 1;
    const uint32_t live = s.control->gdn_live;
    x.src = gdn_index(r.slot, live);
    x.pend = defer ? s.control->gdn_pend : 0;
    x.shift = s.media ? s.media->shift : 0;   // the rows rope at pos + the request's shift (the _MR row builds)
    for (uint32_t j = 0; j <= r.k; ++j)   // verify()'s; unused by the deferred build
      x.dst.push_back(defer ? x.src : gdn_index(r.slot, (live + j) % s.states));
    if (tree) {
      TreeRow* at = table_of_trees + M;
      tree_rows(r.parent.empty() ? chain_parents(x.rows) : r.parent, at);
      x.tree = {at, x.rows};
    }
    rr.push_back(x);
    M += x.rows;
  }
  if (M < 2 || M > max_rows())
    throw std::runtime_error("runtime::Engine::verify_rows: " + std::to_string(M) + " rows; a row step takes 2.." +
                             std::to_string(max_rows()) + " (one slot's lone step is its own verify / generate)");
  const RowTable t = make_rows(layout_, rr, defer);   // check_rows: one run a slot, every rule
  // the list - its own at M <= 8, else the 16- or 32-row one, whose rows M.. are padding: every
  // kernel stops at n_active but embed_gather (an id each: 0), the gather (a valid hh row: 0) and the attention's
  // groups of 8 (a row each: position 0 of the first run's sequence - one key of its own KV, read only).
  rows_w_ = W;
  // The ids' fields: cur_token / out_token at 8 rows, wide_cur / wide_out at 16, deep_cur / deep_out at 32
  // (embed_gather.cl's CTRL_CUR, argmax.cl's CTRL_OUT).
  const auto ids_in = [W](Control* c) { return W > 16 ? c->deep_cur : W > kMaxRows ? c->wide_cur : c->cur_token; };
  // The host's writes: the tables, the rows' ids, the head's pairs (h_{p-1}, x_p) at p - 1, the gather's table rows.
  auto* table = static_cast<BatchRowTable*>(rows_bind_.rows);
  auto* rc = static_cast<Control*>(rows_bind_.control);
  rc->n_active = M;
  uint32_t m = 0;
  for (size_t i = 0; i < rr.size(); ++i)
    for (uint32_t j = 0; j < rr[i].rows; ++j, ++m) {
      table->row[m] = t[m];
      ids_in(rc)[m] = (runs[i].ids.empty() ? seqs_[rr[i].slot].control->cur_token : runs[i].ids.data())[j];
    }
  BatchRow pad = t[0];
  pad.pos = 0;
  if (tree) tree_pad(table_of_trees, M, W);
  for (; m < W; ++m) {
    table->row[m] = pad;
    ids_in(rc)[m] = 0;
  }
  if (mtp_) {
    auto* ht = static_cast<BatchRowTable*>(rows_bind_.head_rows);
    auto* hc = static_cast<Control*>(rows_bind_.hctl);
    auto* gc = static_cast<Control*>(rows_bind_.gctl);
    hc->n_active = M;
    gc->n_active = M;
    const uint32_t row_hh = DecodeScratchDims::kM + 1, saved = slots() * row_hh;
    for (uint32_t i = 0; i < W; ++i) {
      if (i >= M) {   // padding (above)
        ht->row[i] = pad;
        ids_in(hc)[i] = 0;
        ids_in(gc)[i] = 0;
        continue;
      }
      ht->row[i] = t[i];
      ht->row[i].pos = t[i].pos - 1;
      ids_in(hc)[i] = ids_in(rc)[i];
      const bool first = i == 0 || t[i - 1].slot != t[i].slot;
      ids_in(gc)[i] = first ? t[i].slot * row_hh : saved + i - 1;
    }
  }
  held_trees_ = tree;
  std::vector<TapDrafter::RowsCommit> most;   // of a tree a path is kept, moved to its request's first rows
  uint32_t row0 = 0;
  for (const RowRun& x : rr) {
    uint32_t deep = tree ? 0 : x.rows - 1;
    for (const TreeRow& r : x.tree) deep = std::max(deep, uint32_t(r.depth));
    most.push_back({x.slot, row0, deep + 1, x.pos});
    row0 += x.rows;
  }
  submit_rows(tree            ? rows_tree_[std::countr_zero(W / kMaxRows)]->list
              : W <= kMaxRows ? rows_steps_.at(M - 2).list
                              : rows_wide_[W > 16]->list,
              M, std::move(most));
  // Per run: committable as after its own verify(k) - row j's hidden is the saved row r0 + j.
  const size_t hid = size_t(model_.desc->hidden) * 2;
  uint32_t r0 = 0;
  for (const RowRun& x : rr) {
    Seq& s = seqs_[x.slot];
    s.verify_k = x.rows - 1;
    s.verify_m = 0;
    s.verify_pos = x.pos;
    s.verify_hidden = mtp_ ? static_cast<const uint8_t*>(rows_bind_.saved) + size_t(r0) * hid : nullptr;
    s.from_rows = true;
    s.rows_row0 = r0;
    s.control->n_active = x.rows;
    // the list replayed the slot's committed rows (as Engine::verify clears them after its list).
    if (defer) s.control->gdn_pend &= ~0xFFu;
    r0 += x.rows;
  }
}

void Engine::draft_rows(const std::vector<Run>& runs,
                        std::optional<std::function_ref<uint32_t(size_t, uint32_t, uint32_t)>> pick) {
  require_mtp("draft_rows");
  const uint32_t M = static_cast<uint32_t>(runs.size());
  if (M < 2 || M - 2 >= draft_rows_steps_.size())
    throw std::runtime_error("runtime::Engine::draft_rows: " + std::to_string(M) + " runs; 2.." +
                             std::to_string(draft_rows_steps_.size() + 1) + " (one is the slot's own draft())");
  uint32_t K = 0;
  for (const Run& r : runs) K = std::max(K, r.k);
  const size_t hid = hid_bytes(*model_.desc);
  auto* hc = static_cast<Control*>(draft_bind_.hctl);
  auto* table = static_cast<BatchRowTable*>(draft_bind_.head_rows);
  for (size_t m = 0; m < runs.size(); ++m) {
    Seq& s = seqs_.at(runs[m].slot);
    const uint32_t pos = s.control->pos;
    if (runs[m].k == 0 || runs[m].k > kMaxDraft || pos == 0 || size_t(pos) + K + 1 > s.len)
      throw std::runtime_error("runtime::Engine::draft_rows: slot " + std::to_string(runs[m].slot) + ": k " +
                               std::to_string(runs[m].k) + " (the step drafts " + std::to_string(K) + ") at pos " +
                               std::to_string(pos) + " of its " + std::to_string(s.len) + " positions");
    for (size_t n = 0; n < m; ++n)
      if (runs[n].slot == runs[m].slot) throw std::runtime_error("runtime::Engine::draft_rows: a slot twice");
    need_pages(runs[m].slot, pos - 1, pos + K, "draft_rows");   // the head's rows pos - 1 .. pos + K - 2
    // The chain's first hidden is the slot's h_{pos-1}; its first input the pending id (draft()'s start).
    imm_.copy(static_cast<uint8_t*>(draft_bind_.dh) + m * hid, s.hh, hid);
    hc->cur_token[m] = s.control->cur_token[0];
    s.draft_ids.clear();
  }
  hc->n_active = M;
  CapturedStep& list = draft_rows_steps_[M - 2];
  for (uint32_t i = 0; i < K; ++i) {
    for (size_t m = 0; m < runs.size(); ++m) {
      const Seq& s = seqs_[runs[m].slot];
      BatchRow row;
      row.pos = s.control->pos - 1 + i;   // draft i of the slot at position pos - 1 + i (draft())
      row.kv_base = s.base;
      row.slot = runs[m].slot;
      table->row[m] = row;
    }
    queue_.execute(list.list, &fence_);
    fence_.wait();
    for (size_t m = 0; m < runs.size(); ++m) {
      Seq& s = seqs_[runs[m].slot];
      uint32_t d = hc->out_token[m];
      if (pick) {
        d = (*pick)(m, i, d);
        if (d >= Qwen35::kVocab)
          throw std::runtime_error("runtime::Engine::draft_rows: picked id " + std::to_string(d) +
                                   " is outside the vocabulary");
      }
      hc->cur_token[m] = d;   // the next draft index's input
      if (i < runs[m].k) {
        s.draft_ids.push_back(d);
        s.control->cur_token[1 + i] = d;
      }
    }
  }
}

const uint32_t* Engine::rows_ids() const {
  if (own_ids_) return own_ids_;
  const Control* c = static_cast<const Control*>(rows_bind_.control);
  return rows_w_ > 16 ? c->deep_out : rows_w_ > kMaxRows ? c->wide_out : c->out_token;
}
const float* Engine::rows_logits_device() const { return buffers_.logits.as<float>(); }

void Engine::read_rows_logits_into(float* host, uint32_t r0, uint32_t n) {
  constexpr size_t V = model::Qwen35::kVocab;
  const float* rows = rows_logits_device() + size_t(r0) * V;
  if (draft_shut()) gate_->read(0, host, rows, n * V * sizeof(float));
  else imm_.copy(host, rows, n * V * sizeof(float));
}

// --- the single-sequence calls, on the selected slot -----------------------------------------------------------------

void Engine::capture_verify(uint32_t M, const CaptureOptions& opt) {
  Seq& s = seq();
  s.bind.head_gate = own_.head_gate ? own_.head_gate->ptr() : nullptr;   // both heads, gated, at M 2..8
  auto one = [&](const CaptureOptions& o) {
    return drafter_ ? build_verify_taps(ctx_, model_, buffers_, s.tv, M, o, s.bind)
                    : build_verify(ctx_, model_, buffers_, *mtp_, M, nullptr, o, s.bind);
  };
  // the deep list where the rule switches this M at a depth (and nothing forces one kind).
  const model::ModelDesc& d = *model_.desc;
  // (a several-request server's lists and one sequence's at Qwen3.8's heads bind the one form at every depth: no
  // second list)
  const bool kv8 = kv_cache() == KvCache::Int8;
  const uint32_t from = opt.force_attn == VerifyAttnForce::Auto && !s.bind.pages &&
                                !one_form_attn(M, kv8, d.fa_q_heads, d.fa_kv_heads)
                            ? verify_attn_deep_from(M, kv8, d.fa_q_heads, d.fa_kv_heads)
                            : kDpasNever;
  const bool by_depth = from != kDpasNever;
  CaptureOptions shallow = opt;
  if (by_depth && opt.profile_keys >= from) shallow.profile = nullptr;
  s.verify_steps.push_back(one(shallow));
  if (by_depth) {
    const auto t0 = std::chrono::steady_clock::now();
    CaptureOptions deep = attn_forced(VerifyAttnForce::Dpas);
    if (opt.profile_keys >= from) {
      deep.profile = opt.profile;
      deep.profile_m = opt.profile_m;
    }
    s.verify_deep.push_back(std::make_unique<CapturedStep>(one(deep)));
    verify_deep_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    s.verify_deep_from.push_back(from);
  } else {
    s.verify_deep.push_back(nullptr);
    s.verify_deep_from.push_back(kDpasNever);
  }
}

// the wide list where it is built - one slot with the deferred GDN rows, the bf16 KV cache, the int8 head
// (gemm_sm_i8w's 16-row build; the bf16 head has none) and Qwen3.8's attention heads. One list
// for every depth: the 16-row attention is DPAS from the first key (runtime/verify_attn.h).
static_assert(MtpDims::kGdnPendParity == kernels::kGdnPendParityBytes &&
                  MtpDims::kGdnConvXLayer == kernels::kGdnConvXLayerBytes,
              "MtpDims' deep terms are the kernels' pending rows and conv scratch");
void Engine::capture_wide(const CaptureOptions& opt) {
  const model::ModelDesc& d = *model_.desc;
  if (drafter_) {   // a block of 16 (TapDrafter::wide_block): its tap list at 16 rows on one slot's pending rows
    if (drafter_->wide_block() && drafter_->max_k() >= TapVerifyDims::kSlots && slots() == 1 && seqs_[0].tv.gdn_pend &&
        kv_cache() == KvCache::Bf16 &&
        model_.linears.at({loader::kTopLevel, model::LinearId::LmHead}).kind == model::WeightKind::Int8) {
      seqs_[0].wide = std::make_unique<CapturedStep>(
          build_verify_taps(ctx_, model_, buffers_, seqs_[0].tv, DecodeScratchDims::kWideM, opt, seqs_[0].bind));
      if (drafter_->tree_scratch()) {   // and its draft tree's list, the same rows in the tree's order
        TapVerify tv = seqs_[0].tv;
        tv.tree_scratch = drafter_->tree_scratch();
        seqs_[0].tree = std::make_unique<CapturedStep>(
            build_verify_taps(ctx_, model_, buffers_, tv, DecodeScratchDims::kWideM, opt, seqs_[0].bind));
        if (!tree_list_) build_tree_move();
      }
    }
    return;
  }
  if (!own_.gdn_pend || !wide_lists(model_, kv_cache(), slots())) return;
  // A probe's per-launch events (CaptureOptions::profile) go to the list at profile_m rows.
  const auto prof = [&](uint32_t M) { return opt.profile_m == M ? opt.profile : nullptr; };
  seqs_[0].wide = std::make_unique<CapturedStep>(
      build_verify(ctx_, model_, buffers_, *mtp_, DecodeScratchDims::kWideM, prof(16), opt, seqs_[0].bind));
  // the 32- and 64-row lists, their chain scratch and the ring copy (allocated once; a recapture reuses them).
  if (!own_.gdn_x) {
    // the ring copy at the model's conv channels (Qwen3.8 10240)
    const uint32_t conv = d.gdn_conv_dim();
    const EngineSizes es = EngineDims::sizes(d, kv_cache(), 1, true, false);   // wide_lists: one slot, the head
    own_.gdn_x = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, es.gdn_x);
    own_.conv_x = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device, es.conv_x);
    ring_mod_ = std::make_unique<l0::Module>(ctx_, kernels::path(kernels::gdn_ring_commit_variant(conv)));
    ring_k_ = std::make_unique<l0::Kernel>(*ring_mod_, "gdn_ring_commit");
    ring_k_->group_size(256);
    ring_k_->arg_ptr(0, control_);
    ring_k_->arg_ptr(1, seqs_[0].ring);
    ring_k_->arg_ptr(2, own_.conv_x->ptr());
    ring_list_ = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx_));
    ring_list_->launch(*ring_k_, conv / 256, 3, d.gdn_layers);
    ring_list_->close();
    if (const char* v = std::getenv("B70_SPEC_LOOKUP_ROWS")) {
      const std::string r = v;
      if (r != "16" && r != "32" && r != "64")
        throw std::runtime_error("B70_SPEC_LOOKUP_ROWS=" + r + ": 16, 32 or 64 (the widest lookup verify)");
      deep_rows_ = uint32_t(std::stoul(r));
    }
  }
  SlotBind b = seqs_[0].bind;
  b.gdn_x = own_.gdn_x->ptr();
  b.conv_x = own_.conv_x->ptr();
  const auto t0 = std::chrono::steady_clock::now();
  seqs_[0].deep32 = std::make_unique<CapturedStep>(build_verify(ctx_, model_, buffers_, *mtp_, 32, prof(32), opt, b));
  const auto t1 = std::chrono::steady_clock::now();
  seqs_[0].deep64 = std::make_unique<CapturedStep>(build_verify(ctx_, model_, buffers_, *mtp_, 64, prof(64), opt, b));
  deep_capture_ms_[0] = std::chrono::duration<double, std::milli>(t1 - t0).count();
  deep_capture_ms_[1] = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t1).count();
}

uint32_t Engine::max_wide_k() const {
  const uint32_t pos = control_->pos;
  if (!seq().wide || pos == 0) return 0;
  // with a pool, no further than the pages the sequence holds and the free ones (max_verify_k's bound)
  const uint64_t room = pool_ ? std::min<uint64_t>(max_len(), (uint64_t(pages_held(cur_)) + pages_free()) * kKvPage)
                              : max_len();
  for (const uint32_t k : {kDeepK64, kDeepK32, kWideK})   // 64 rows up to kDeep64MaxKeys (verify_attn.h)
    if ((k == kWideK || deep_built(k)) && k + 1 <= deep_rows_ && size_t(pos) + k + 1 <= room &&
        (k != kDeepK64 || pos + 1 <= kDeep64MaxKeys))
      return k;
  return 0;
}

void Engine::recapture_verify(const CaptureOptions& opt) {
  flush_projection();
  profile_projection_ = opt.profile_projection;
  // The constructor's loops, with `opt`: index M - 1 is the list at M rows (a CapturedStep moves, it does not
  // assign: the old lists go first). Every slot's.
  const uint32_t keep = cur_;
  verify_deep_ms_ = 0;
  for (uint32_t q = 0; q < slots(); ++q) {
    select(q);
    Seq& s = seq();
    const uint32_t n = uint32_t(s.verify_steps.size());
    s.verify_steps.clear();
    s.verify_deep.clear();
    s.verify_deep_from.clear();
    for (uint32_t M = 1; M <= n; ++M) capture_verify(M, opt);
  }
  select(keep);
  if (seqs_[0].wide) capture_wide(opt);
}

uint32_t Engine::verify_deep_lists() const {
  uint32_t n = 0;
  for (const auto& p : seq().verify_deep) n += p != nullptr;
  return n;
}

const CapturedStep& Engine::verify_step_at(uint32_t M, uint32_t keys) const {
  require_spec("verify_step_at");
  const size_t i = M - 1;
  const Seq& s = seq();
  if (M == DecodeScratchDims::kWideM && s.wide && drafter_) return *s.wide;   // a block of 16's tap list
  return s.verify_deep.at(i) && keys >= s.verify_deep_from[i] ? *s.verify_deep[i] : s.verify_steps.at(i);
}

void Engine::reset() {
  draft_end();
  seq().pending = nullptr;
  drop_rows_commits();
  if (slots() > 1) {
    // the selected slot only; the shared scratch (dh, the draft logits) is written before it is read.
    zero_slot();
    seq().verify_k = kNoVerify;
    seq().draft_ids.clear();
    return;
  }
  // Exactly the persistent group, in exactly the order PersistentBuffers'
  // constructor filled it - one function, so "reset writes what construction
  // wrote" is a property of the code and not of two lists agreeing. Scratch is
  // left alone on purpose - see the header.
  // the KV at the positions written since the last zero only.
  note_kv(control_->pos + kKvAhead);
  persist_.zero(imm_, kv_end_);
  control_->rope_shift = seq().media ? seq().media->shift : 0;   // the request's images outlive a reset
  if (mtp_) mtp_->zero(imm_, kv_end_);
  kv_end_ = 0;
  // the drafter's slots (as MtpBuffers::zero does the head's) and a cold drafter.
  own_.zero(imm_);   // EngineSizes' zero_on_reset buffers - the drafter's slots
  if (drafter_) drafter_->reset(imm_);
  control_->gdn_pend = 0;
  seq().verify_k = kNoVerify;
  seq().draft_ids.clear();
}

void Engine::replay() {
  draft_end();
  common::round_verify();
  const size_t pos = control_->pos, n = control_->n_active;
  if (pos + n > size_t(max_len()))
    throw std::runtime_error(
        "runtime::Engine: pos " + std::to_string(pos) + " + n_active " + std::to_string(n) +
        " exceeds max_len " + std::to_string(max_len()) +
        " - the KV cache and the RoPE table stop there. Start a new session with reset(), or"
        " load the model and the engine with a larger max_len.");
  need_pages(cur_, uint32_t(pos), uint32_t(pos + n), "replay");
  queue_.execute(plain().list, &fence_);
  fence_.wait();
}

void Engine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (m && !model_.mrope)
    throw std::logic_error("runtime::Engine::set_media: the engine was built without a vision tower "
                           "(loader::LoadedModel::mrope): its attention writers take no image positions");
  if (m) qwen4exp::check_media(*m, model_.desc->hidden);
  seq().media = std::move(m);
  control_->rope_shift = seq().media ? seq().media->shift : 0;
}

void Engine::ingest(const std::vector<uint32_t>& ids) {
  // a step ropes its token at pos + shift and takes the table's row: a request's image tokens go through prefill()
  if (!qwen4exp::media_decodable(media(), pos(), pos() + uint32_t(ids.size()), model_.desc->hidden))
    throw std::logic_error("runtime::Engine::ingest: this request's image tokens go through prefill()");
  control_->n_active = 1;
  for (uint32_t id : ids) {
    control_->cur_token[0] = id;
    if (mtp_ || drafter_)
      mtp_step1();
    else
      replay();
  }
}

std::vector<uint32_t> Engine::generate(uint32_t n,
                                       std::optional<std::function_ref<void(uint32_t)>> on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  control_->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    // Produced by the previous fence; replay i is what turns it into i + 1.
    const uint32_t id = control_->cur_token[0];
    const Clock::time_point f0 = Clock::now();
    if (mtp_ || drafter_)
      mtp_step1();
    else
      replay();
    fence_ms += ms_since(f0);
    out.push_back(id);
    if (on_token) (*on_token)(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_fence_ms_ = fence_ms;
  last_tok_per_s_ = (n != 0 && last_gen_ms_ > 0.0) ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

// --- MTP -------------------------------------------------------------------


void Engine::require_mtp(const char* what) const {
  if (!mtp_)
    throw std::runtime_error(std::string("runtime::Engine::") + what +
                             ": MTP is off - load the model with its head (loader::load(..., mtp"
                             " = true), b70 --spec mtp)");
}

void Engine::require_spec(const char* what) const {
  if (!mtp_ && !drafter_)
    throw std::runtime_error(std::string("runtime::Engine::") + what +
                             ": no proposer - load the model with its MTP head (b70 --spec mtp) or build the engine "
                             "with a drafter (--spec dflash)");
}

uint32_t Engine::max_draft_of(const Seq& s) const {
  // a sequence with pending rows verifies the drafter's whole block whatever its states.
  // past 7 only on the 16-row tap list (a block of 16 on one slot's pending rows)
  const uint32_t most = s.wide ? kWideK : DecodeBuffers::kM - 1;
  return mtp_       ? kMaxDraft
         : drafter_ ? std::min(s.pend ? drafter_->max_k() : std::min(drafter_->max_k(), s.states - 1), most)
                    : 0;
}
uint32_t Engine::max_draft() const { return max_draft_of(seq()); }

void Engine::drop_rows_commits() {
  rows_commits_.erase(std::remove_if(rows_commits_.begin(), rows_commits_.end(),
                                     [&](const TapDrafter::RowsCommit& c) { return c.slot == cur_; }),
                      rows_commits_.end());
  if (kept_) kept_->moves().drop(cur_);
}

void Engine::replay_aux(l0::CmdList& list) {
  draft_end();
  Seq& s = seq();
  const bool alone = std::ranges::all_of(seqs_, [&](const Seq& o) { return &o == &s || !o.pending; });
  if (alone && rows_commits_.empty() && s.pending) {   // the pending projection in the same submission
    ze_command_list_handle_t lists[2] = {(profile_projection_ ? profile_projection_ : s.pending)->handle(), list.handle()};
    queue_.execute(2, lists, &fence_);
    fence_.wait();
    s.pending = nullptr;
    return;
  }
  flush_projection();
  queue_.execute(list, &fence_);
  fence_.wait();
}

void Engine::flush_projection() const {
  flush_moves();
  const common::RoundCommit commit_part;
  if (held_.on_cards()) draft_end();
  for (const Seq& s : seqs_) {   // every slot's - each reads only its own session
    if (!s.pending) continue;
    queue_.execute(*s.pending, &fence_);
    fence_.wait();
    s.pending = nullptr;
  }
  if (!rows_commits_.empty()) {   // every committed run of the row steps, one replay
    std::vector<ze_command_list_handle_t> h;
    for (l0::CmdList* l : drafter_->rows_projection(rows_commits_)) h.push_back(l->handle());
    queue_.execute(uint32_t(h.size()), h.data(), &fence_);
    fence_.wait();
    rows_commits_.clear();
  }
}

uint32_t Engine::max_verify_k() const {
  const uint32_t pos = control_->pos;
  // a drafter's verify needs no h_{pos-1}, so pos 0 drafts too.
  // with a pool, no further than the pages the sequence holds and the free ones.
  const uint64_t room = pool_ ? std::min<uint64_t>(max_len(), (uint64_t(pages_held(cur_)) + pages_free()) * kKvPage)
                              : max_len();
  if ((!mtp_ && !drafter_) || (mtp_ && pos == 0) || pos + 1 >= room) return 0;
  const uint32_t k = uint32_t(std::min<uint64_t>(max_draft(), room - pos - 1));
  // a drafter's k 8..15 runs the 16-row list, whose 16 rows must fit
  return drafter_ && k >= DecodeBuffers::kM && pos + DecodeScratchDims::kWideM > room ? DecodeBuffers::kM - 1 : k;
}

const float* Engine::mtp_logits_device() const {
  require_mtp("mtp_logits_device");
  return mtp_->logits.as<float>();
}
const float* Engine::verify_logits_device() const {
  require_spec("verify_logits_device");
  return buffers_.logits.as<float>();
}
uint32_t Engine::top_logits_width(uint32_t vocab_used) const {
  return !top_variant_.empty() && vocab_used == model_.desc->vocab_used ? kTopLogits : 0;
}

void Engine::read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows) {
  const Seq& s = seq();   // a plain row step's rows too (verify_rows without a proposer)
  const uint32_t r0 = s.from_rows ? s.rows_row0 : 0;
  if (rows == 0 || (r0 + rows) * size_t(model::Qwen35::kVocab) * 4 > buffers_.logits.size())
    throw std::out_of_range("read_top_logits_into: " + std::to_string(rows) + " rows");
  read_top_logits_at(buffers_.logits.as<float>() + size_t(r0) * model::Qwen35::kVocab, rows, ids, logits);
}

void Engine::read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i) {
  require_mtp("read_draft_top_logits_into");
  if (i >= kMaxDraft) throw std::out_of_range("read_draft_top_logits_into: draft " + std::to_string(i));
  read_top_logits_at(mtp_->logits.as<float>() + size_t(i) * model::Qwen35::kVocab, 1, ids, logits);
}

bool Engine::read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
  constexpr size_t V = model::Qwen35::kVocab;
  if (top_variant_.empty() || n == 0 || TopLogits::scratch_bytes(V, n) > buffers_.attn_part.size()) return false;
  if ((r0 + n) * V * 4 > buffers_.logits.size())
    throw std::out_of_range("read_rows_top_logits_into: rows " + std::to_string(r0) + " + " + std::to_string(n));
  if (step_top_.has(r0 + n)) step_top_.take(*top_, r0, n, 0, ids, logits, kTopLogits);
  else read_top_logits_at(rows_logits_device() + size_t(r0) * V, n, ids, logits);
  return true;
}

void Engine::read_top_logits_at(const float* device, uint32_t rows, uint32_t* ids, float* logits) {
  if (top_variant_.empty()) throw std::logic_error("read_top_logits_at: no candidate binary at this vocabulary");
  constexpr size_t V = model::Qwen35::kVocab;
  if (rows == 0 || TopLogits::scratch_bytes(V, rows) > buffers_.attn_part.size())
    throw std::out_of_range("read_top_logits_at: " + std::to_string(rows) + " rows");
  top_->read(imm_, device, rows, buffers_.attn_part.ptr(), 0, ids, logits, kTopLogits);
}

const CapturedStep& Engine::verify_step(uint32_t M) const {
  require_spec("verify_step");
  return seq().verify_steps.at(M - 1);
}
const CapturedStep& Engine::draft_step(uint32_t i) const {
  require_mtp("draft_step");
  return seq().draft_steps.at(i);
}

void Engine::draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t)>> pick,
                   std::optional<std::function_ref<bool(uint32_t, float)>> more) {
  require_mtp("draft");
  Seq& s = seq();
  if (more && s.draft_prob_steps.empty())
    throw std::runtime_error("runtime::Engine::draft: no draft lists with the probability on this slot (draft_probs())");
  const uint32_t pos = control_->pos;
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::Engine::draft: k " + std::to_string(k) +
                             " is outside [1, max_verify_k() = " + std::to_string(max_verify_k()) +
                             "] at pos " + std::to_string(pos));
  need_pages(cur_, pos - 1, pos + k, "draft");   // the head's rows pos - 1 .. pos + k - 2
  // The chain's first hidden is h_{pos-1} (hh row 0); each draft list writes its own
  // output hidden back into dh. Draft i runs at position pos - 1 + i.
  imm_.copy(mtp_->dh.ptr(), s.hh, hid_bytes(*model_.desc));
  hctl_->pos = pos - 1;
  hctl_->n_active = 1;
  hctl_->cur_token[0] = control_->cur_token[0];
  s.draft_ids.clear();
  for (uint32_t i = 0; i < k; ++i) {
    queue_.execute((more ? s.draft_prob_steps : s.draft_steps)[i].list, &fence_);
    fence_.wait();
    uint32_t d = hctl_->out_token[0];
    if (pick) {
      d = (*pick)(i);
      if (d >= Qwen35::kVocab)
        throw std::runtime_error("runtime::Engine::draft: picked id " + std::to_string(d) +
                                 " is outside the vocabulary");
      hctl_->cur_token[0] = d;   // the next draft list's input
    }
    s.draft_ids.push_back(d);
    control_->cur_token[1 + i] = d;
    if (more) {
      float norm;
      std::memcpy(&norm, &hctl_->draft_stat[1], 4);
      if (!(*more)(i, 1.0f / norm)) break;
    }
  }
}

bool Engine::draft_probs() const { return mtp_ && !seq().draft_prob_steps.empty(); }

void Engine::verify(uint32_t k, l0::CmdList* draft) {
  common::round_verify();
  draft_end();
  step_top_.drop();   // a row step's candidates: the rows are rewritten
  rows_top_read_ = false;
  own_ids_ = nullptr;
  require_spec("verify");
  if (!draft || !rows_commits_.empty()) flush_projection();
  CapturedStep& list = arm_verify(k, draft != nullptr);
  Seq& s = seq();
  if (draft) {
    ze_command_list_handle_t lists[3];
    uint32_t count = 0;
    if (s.pending) lists[count++] = (profile_projection_ ? profile_projection_ : s.pending)->handle();
    lists[count++] = draft->handle();
    lists[count++] = list.list.handle();
    queue_.execute(count, lists, &fence_);
  } else {
    queue_.execute(list.list, &fence_);
  }
  fence_.wait();
  s.pending = nullptr;
  control_->gdn_pend &= ~0xFFu;   // the list replayed the committed rows: a second replay must not (gdn_step.cl, DEFERRED)
}

CapturedStep& Engine::arm_verify(uint32_t k, bool draft) {
  Seq& s = seq();
  const uint32_t pos = control_->pos;
  // the 16-row list; the 32- and 64-row lists. A drafter's k 8..15: its 16-row tap list (rows past k verify stale
  // drafts, never committed).
  CapturedStep* const wl = drafter_ ? (k >= DecodeBuffers::kM ? s.wide.get() : nullptr)
                           : draft  ? nullptr
                           : k == kWideK  ? s.wide.get()
                           : k == kDeepK32 ? s.deep32.get()
                           : k == kDeepK64 ? s.deep64.get()
                                           : nullptr;
  const bool wide = wl != nullptr;
  const uint32_t rows = wl && wl == s.wide.get() ? DecodeScratchDims::kWideM : k + 1;
  if ((k > max_draft() && !wide) || (mtp_ && pos == 0) || size_t(pos) + rows > max_len())
    throw std::runtime_error("runtime::Engine::verify: k " + std::to_string(k) + " at pos " +
                             std::to_string(pos) + " (max_verify_k() = " +
                             std::to_string(max_verify_k()) + "; k <= " + std::to_string(max_draft()) +
                             ", pos >= 1 with the MTP head, and pos + k + 1 <= max_len " +
                             std::to_string(max_len()) + ")");
  need_pages(cur_, kv_write_from(cur_), pos + rows, "verify");   // the rows' KV, before anything is written
  // after a row step's commit the live state may be a speculative one; the DEFERRED build reads
  // state 0.
  if (s.pend && control_->gdn_live != 0) mtp_normalise_live();
  // df_select writes the other rows on the device in the batched path.
  // the wide list's rows are Control::wide_cur (its embed_gather's CTRL_CUR 32), row 0 the pending id.
  uint32_t* const ids = !wide ? control_->cur_token : rows == DecodeScratchDims::kWideM ? control_->wide_cur
                                                                                        : control_->deep_cur;
  if (wide) ids[0] = control_->cur_token[0];
  if (drafter_ && drafter_->wide_block()) control_->wide_cur[0] = control_->cur_token[0];   // the draft's anchor
  for (uint32_t r = 0; r <= (draft ? 0 : k); ++r)
    if (ids[r] >= Qwen35::kVocab)
      throw std::runtime_error("runtime::Engine::verify: id " + std::to_string(ids[r]) + " in row " +
                               std::to_string(r) + " is outside the vocabulary");
  control_->n_active = rows;
  if (mtp_) {
    // The head's KV fill of the same rows at pos - 1 .. pos + k - 1: row r is the pair
    // (hh[r], cur_token[r]) = (h_{pos-1+r}, x[pos+r]) - capture.h, build_verify.
    hctl_->pos = pos - 1;
    hctl_->n_active = k + 1;
    uint32_t* const hids = !wide ? hctl_->cur_token : k == kWideK ? hctl_->wide_cur : hctl_->deep_cur;
    for (uint32_t r = 0; r <= k; ++r) hids[r] = ids[r];
  }
  if (own_.head_gate) *own_.head_gate->as<uint32_t>() = greedy_head_ ? 1u : 0u;   // the gated head kernels
  s.verify_pos = pos;
  s.verify_k = k;
  s.verify_m = rows;
  s.from_rows = false;
  s.verify_hidden = mtp_ ? s.hh + hid_bytes(*model_.desc) : nullptr;   // hh row 1 + j: row j's hidden
  // the deep list (DPAS bound) once row 0's keys reach the table's threshold.
  if (wide) return *wl;
  return s.verify_deep[k] && pos + 1 >= s.verify_deep_from[k] ? *s.verify_deep[k] : s.verify_steps[k];
}

void Engine::build_tree_move() {
  const model::ModelDesc& d = *model_.desc;
  const Seq& z = seqs_[0];
  tree_mod_ = std::make_unique<l0::Module>(ctx_, kernels::path("tree_move"));
  tree_list_ = std::make_unique<l0::CmdList>(l0::CmdList::regular(ctx_));
  constexpr size_t u = 2;   // the kernel's ushort words
  const size_t kh = size_t(d.gdn_k_heads) * Qwen35::kGdnHeadDim, vh = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim;
  constexpr size_t pr = 64;   // gdn_step.cl's PR: the pending rows a parity holds
  const size_t pend_layer = kernels::gdn_pend_layer_bytes(d.gdn_k_heads, d.gdn_v_heads);
  const size_t par = kernels::gdn_pend_parity_bytes(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads);
  uint8_t* const pend = static_cast<uint8_t*>(z.tv.gdn_pend->ptr());
  const size_t taps_row = z.tv.layers.size() * d.hidden;
  const KvLayer kv = persist_.kv_lay.layer(persist_.kv_k.ptr(), persist_.kv_v.ptr(), 0);
  const size_t kv_row = persist_.kv_lay.row_bytes() / u;
  struct Job {
    void* buf;
    size_t par, layer, row, width;
    uint32_t pos_mode, ring, layers;
  };
  const Job jobs[] = {
      {pend, par / u, pend_layer / u, kh, kh, 0, 0, d.gdn_layers},                                     // kf
      {pend + pr * kh * u, par / u, pend_layer / u, vh, vh, 0, 0, d.gdn_layers},                       // v
      {pend + pr * (kh + vh) * u, par / u, pend_layer / u, d.gdn_v_heads * 4u, d.gdn_v_heads * 4u, 0, 0,
       d.gdn_layers},                                                                                   // decay, beta
      {z.ring, 0, persist_.conv_ring.size() / d.gdn_layers / u, d.gdn_conv_dim(), d.gdn_conv_dim(), 1,
       PersistentDims::kConvRing, d.gdn_layers},                                                        // conv ring
      {drafter_->taps().ptr(), 0, 0, taps_row, taps_row, 0, 0, 1},                                     // taps
      {kv.k, 0, persist_.kv_lay.layer_rows() / u, kv_row, kv_row, 1, 0, d.fa_layers},                  // K
      {kv.v, 0, persist_.kv_lay.layer_rows() / u, kv_row, kv_row, 1, 0, d.fa_layers},                  // V
  };
  for (const Job& j : jobs) {
    tree_k_.push_back(std::make_unique<l0::Kernel>(*tree_mod_, "tree_move"));
    l0::Kernel& k = *tree_k_.back();
    k.group_size(256);
    k.arg_ptr(0, control_);
    k.arg_ptr(1, j.buf);
    k.arg(2, uint64_t(j.par));
    k.arg(3, uint64_t(j.layer));
    k.arg(4, uint64_t(j.row));
    k.arg(5, uint32_t(j.width));
    k.arg(6, j.pos_mode);
    k.arg(7, j.ring);
    tree_list_->launch(k, uint32_t((j.width + 255) / 256), j.layers);
  }
  tree_list_->close();
}

void Engine::verify_tree() {
  common::round_verify();
  require_spec("verify_tree");
  Seq& s = seq();
  if (!s.tree) throw std::runtime_error("runtime::Engine::verify_tree: no draft tree list (tree_built())");
  flush_projection();
  const uint32_t pos = control_->pos;
  if (size_t(pos) + DecodeScratchDims::kWideM > max_len())
    throw std::runtime_error("runtime::Engine::verify_tree: 16 rows at pos " + std::to_string(pos) + " pass max_len " +
                             std::to_string(max_len()));
  const TreeDesc& t = control_->tree;
  if (t.rows < 1 || t.rows > DecodeScratchDims::kWideM)
    throw std::runtime_error("runtime::Engine::verify_tree: the tree holds " + std::to_string(t.rows) + " rows");
  need_pages(cur_, kv_write_from(cur_), pos + DecodeScratchDims::kWideM, "verify");
  if (s.pend && control_->gdn_live != 0) mtp_normalise_live();
  control_->wide_cur[0] = control_->cur_token[0];
  for (uint32_t r = 0; r < DecodeScratchDims::kWideM; ++r)
    if (control_->wide_cur[r] >= Qwen35::kVocab)
      throw std::runtime_error("runtime::Engine::verify_tree: id " + std::to_string(control_->wide_cur[r]) +
                               " in row " + std::to_string(r) + " is outside the vocabulary");
  control_->tree.path_n = 0;
  control_->n_active = DecodeScratchDims::kWideM;
  if (own_.head_gate) *own_.head_gate->as<uint32_t>() = greedy_head_ ? 1u : 0u;
  s.verify_pos = pos;
  s.verify_k = kWideK;
  s.verify_m = DecodeScratchDims::kWideM;
  s.from_rows = false;
  s.verify_tree = true;
  s.verify_hidden = nullptr;
  queue_.execute(s.tree->list, &fence_);
  fence_.wait();
  control_->gdn_pend &= ~0xFFu;
}

void Engine::commit_tree(const std::vector<uint8_t>& path, uint32_t next_token, bool defer_projection) {
  Seq& s = seq();
  if (!s.verify_tree || path.empty() || path[0] != 0 || path.size() > control_->tree.rows)
    throw std::runtime_error("runtime::Engine::commit_tree: a path from the anchor after verify_tree()");
  for (size_t d = 1; d < path.size(); ++d)
    if (path[d] >= control_->tree.rows || control_->tree.parent[path[d]] != path[d - 1])
      throw std::runtime_error("runtime::Engine::commit_tree: row " + std::to_string(path[d]) + " is not a child of " +
                               std::to_string(path[d - 1]));
  for (size_t d = 0; d < path.size(); ++d) control_->tree.path[d] = path[d];
  control_->tree.path_n = uint32_t(path.size());
  commit(uint32_t(path.size()) - 1, next_token, defer_projection);
}

void Engine::commit_path(std::span<const uint8_t> path, uint32_t next_token, bool defer_projection) {
  Seq& s = seq();
  bool chain = true;
  for (uint32_t d = 0; d < path.size(); ++d) chain = chain && path[d] == d;
  if (!chain) {
    if (!kept_ || !s.from_rows || s.verify_k == kNoVerify || path[0] != 0 || path.back() > s.verify_k ||
        !std::ranges::is_sorted(path, std::less_equal<>{}))
      throw std::runtime_error("runtime::Engine::commit_path: rows of the last verify_rows' tree, the anchor's first");
    mark_kept(*static_cast<BatchRowTable*>(rows_bind_.rows), s.rows_row0, path);
    // the parity the list wrote, the one commit() makes current
    kept_->add(cur_, path, s.verify_pos, s.rows_row0, ((control_->gdn_pend >> 8) & 1u) ^ 1u,
               [&](uint32_t p) { return kv_row(cur_, p); });
  }
  commit(uint32_t(path.size()) - 1, next_token, defer_projection);
}

void Engine::commit(uint32_t j, uint32_t next_token, bool defer_projection) {
  Seq& s = seq();
  // a slot of a verify_rows step commits without a proposer too (its plain row, j = 0).
  if (s.verify_k == kNoVerify || (!mtp_ && !drafter_ && slots() == 1)) require_spec("commit");
  if (s.verify_k == kNoVerify || j > s.verify_k)
    throw std::runtime_error("runtime::Engine::commit: j " + std::to_string(j) +
                             (s.verify_k == kNoVerify ? " with no verify() pending"
                                                      : " exceeds the last verify's k " +
                                                            std::to_string(s.verify_k)));
  // Row j's GDN state is slot (live + j) % slots (gdn_step.cl SPEC_SLOTS; row
  // lists write the same indices): make it live. Row j's hidden is the next iteration's
  // h_{pos-1}.
  // verify-cost-m8: with the pending rows, rows 0..j are what the next launch replays - they sit in the parity the
  // verify wrote, the other one (gdn_step.cl, DEFERRED).
  // a row step's run of the slot build wrote every row's state; the deferred row
  // build's run left its rows pending, as a verify does.
  if (s.pend && (!s.from_rows || rows_defer_))
    control_->gdn_pend = (j + 1) | ((((control_->gdn_pend >> 8) & 1u) ^ 1u) << 8);
  else
    control_->gdn_live = (control_->gdn_live + j) % gdn_slots();
  if (mtp_) imm_.copy(s.hh, s.verify_hidden + size_t(j) * hid_bytes(*model_.desc), hid_bytes(*model_.desc));
  control_->pos = s.verify_pos + j + 1;
  control_->n_active = 1;
  control_->cur_token[0] = next_token;
  // a deep verify's accepted rows 16.. sit in the conv scratch - the ones the next window reads go to the
  // ring now (gdn_ring_commit.cl), before anything reads it.
  if ((s.verify_k == kDeepK32 || s.verify_k == kDeepK64) && j >= 16) {
    control_->ring_commit = j + 1;
    queue_.execute(*ring_list_, &fence_);
    fence_.wait();
    control_->ring_commit = 0;
  }
  // a draft tree's path off the chain's rows: its rows to rows 0..j before the projection, the replay or the next
  // window reads them (tree_move.cl; Control::tree.path_n 0 after verify_tree() without commit_tree() moves nothing)
  if (s.verify_tree) {
    s.verify_tree = false;
    bool chain = true;
    for (uint32_t d = 0; d < control_->tree.path_n; ++d) chain = chain && control_->tree.path[d] == d;
    if (!chain) {
      queue_.execute(*tree_list_, &fence_);
      fence_.wait();
    }
    control_->tree.path_n = 0;
  }
  s.verify_k = kNoVerify;
  // the committed rows' taps (rows 0..j: positions verify_pos .. + j) into the drafter's ring. The
  // projection list reads only the taps and its own control block, so Control's new pos / cur_token above do not
  // reach it; it runs before anything can rewrite the taps (the next verify).
  if (drafter_) {
    if (s.from_rows && s.rows_row0 + j + 1 <= drafter_->rows_projection_rows()) {
      // its rows' taps are in the row lists' buffer - the rows projection
      rows_commits_.push_back({cur_, s.rows_row0, j + 1, s.verify_pos});
    } else if (!s.from_rows && draft_shut()) {   // the draft behind its own list holds its projection
      own_commit_ = {cur_, 0, j + 1, s.verify_pos};
    } else {
      if (s.from_rows) {   // past the rows projection's rows (DSpine: none built): its rows into its session's taps
        const size_t row = drafter_->tap_layers().size() * hid_bytes(*model_.desc);
        flush_moves();
        imm_.copy(drafter_->taps().ptr(), drafter_->rows_taps().as<uint8_t>() + s.rows_row0 * row,
                  (size_t(j) + 1) * row);
      }
      s.pending = &drafter_->projection(s.verify_pos, j + 1);
    }
    if (!defer_projection) flush_projection();
  }
}

// --- the next round's draft behind the running verify (runtime/held_draft.h) ----------------------------------------
bool Engine::draft_behind(const std::vector<TapDrafter::DraftRun>& runs) {
  draft_end();
  if (!drafter_ || (slots() == 1 && drafter_->wide_block()) || runs.empty()) return false;
  held_ = {.at = HeldDraft::At::Asked, .passes = {runs}};
  return true;
}

void Engine::submit_behind() {
  held_.at = HeldDraft::At::None;
  for (const TapDrafter::RowsCommit& c : held_.most)
    if (!held_own_ && c.row0 + c.n > drafter_->rows_projection_rows()) return;
  const TapDrafter::SplitRows l = drafter_->rows_lists(held_.passes[0]);
  if (!l.layers) return;   // no batched draft, or the runs take more than one pass
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&ctx_});
  std::vector<ze_command_list_handle_t> h{gate_->list(0)};
  own_commit_ = {};
  if (held_own_) {
    h.push_back(own_projection({held_.most[0].slot, 0, 0, 0}).handle());
  } else {
    if (held_trees_) h.push_back(kept_->moves().list().handle());   // the kept paths before the projection reads their taps
    for (l0::CmdList* p : drafter_->rows_projection_lists(held_.most)) h.push_back(p->handle());
  }
  h.push_back(l.layers->handle());
  if (!held_fence_) held_fence_.emplace(queue_);
  gate_->shut();
  queue_.execute(uint32_t(h.size()), h.data(), &*held_fence_);
  held_.at = HeldDraft::At::Shut;
}

void Engine::release_draft(bool empty) const {
  if (!draft_shut()) throw std::logic_error("runtime::Engine: no draft waits behind the verify");
  const auto at = [&](uint32_t slot) {
    const Seq& s = seqs_[slot];
    return TapDrafter::SlotAt{s.control->pos, s.len, s.control->cur_token[0]};
  };
  const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
    if (held_own_) {
      own_projection(none ? TapDrafter::RowsCommit{held_.most[0].slot, 0, 0, 0} : own_commit_);
    } else {
      if (held_trees_) kept_->moves().fill(none);
      drafter_->rows_projection_fill(held_.most, none ? std::vector<TapDrafter::RowsCommit>{} : rows_commits_);
    }
    drafter_->rows_fill(held_.passes[0], at, none);
  });
  if (err) {
    draft_end();
    if (own_commit_.n) seqs_[own_commit_.slot].pending = &own_projection(own_commit_);
    std::rethrow_exception(err);
  }
  if (!empty) rows_commits_.clear();
}

l0::CmdList& Engine::own_projection(const TapDrafter::RowsCommit& c) const {
  drafter_->select(c.slot);
  l0::CmdList& list = c.n ? drafter_->projection(c.pos, c.n) : drafter_->projection_none();
  drafter_->select(cur_);
  return list;
}

void Engine::draft_end() const {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(true);
  if (std::exchange(held_.at, HeldDraft::At::None) == HeldDraft::At::Asked) return;
  held_fence_->wait();
  if (held_.empty) return;
  drafter_->split_rows_done(held_.passes[0]);
  take_drafts(held_.passes[0]);
}

void Engine::take_drafts(const std::vector<TapDrafter::DraftRun>& runs) const {
  for (const TapDrafter::DraftRun& r : runs) {
    const dflash::DFlashDraftOut& o = drafter_->readback(r.slot);
    for (uint32_t t = 0; t < r.k; ++t) seqs_[r.slot].control->cur_token[1 + t] = o.id(t);
  }
}

void Engine::recommit(uint32_t j, uint32_t next_token) {
  draft_end();
  Seq& s = seq();
  const uint32_t kept = control_->pos - s.verify_pos;   // the rows the commit kept
  if (s.verify_k != kNoVerify || !(s.from_rows || own_ids_) || j >= kept)
    throw std::logic_error("runtime::Engine::recommit: no commit of a row step to shorten to " + std::to_string(j + 1) +
                           " rows");
  if (s.pend && (!s.from_rows || rows_defer_)) control_->gdn_pend = (j + 1) | (control_->gdn_pend & 0x100u);
  else control_->gdn_live = (control_->gdn_live + gdn_slots() - (kept - 1 - j) % gdn_slots()) % gdn_slots();
  control_->pos = s.verify_pos + j + 1;
  control_->n_active = 1;
  control_->cur_token[0] = next_token;
}

void Engine::mtp_step1() {
  if (drafter_) {   // no hidden bookkeeping; the projection rides in commit()
    verify(0);
    commit(0, control_->out_token[0]);
    return;
  }
  if (control_->pos == 0) {
    // No h_{-1}: the plain list, which reads and writes slot 0 (live is 0 at pos 0 -
    // reset() and load_state() both leave it so), then its hidden into hh row 0.
    mtp_normalise_live();
    replay();
    imm_.copy(seq().hh, buffers_.x.ptr(), hid_bytes(*model_.desc));
    return;
  }
  verify(0);
  commit(0, control_->out_token[0]);
}

void Engine::flush_gdn(const Seq& s) const {
  flush_moves();
  const common::RoundCommit commit_part;
  if (!s.pend || (s.control->gdn_pend & 0xFFu) == 0) return;
  const uint32_t n = s.control->n_active;
  s.control->n_active = 0;
  queue_.execute(s.flush->list, &fence_);
  fence_.wait();
  s.control->gdn_pend &= ~0xFFu;
  s.control->n_active = n;
}

const void* Engine::live_gdn_slot() const {
  flush_gdn();
  const uint32_t live = (mtp_ || drafter_) ? control_->gdn_live : 0;
  const Seq& s = seq();
  if (live == 0) return s.state0;
  return s.spec + size_t(live - 1) * persist_.gdn_state.size();
}

void Engine::mtp_normalise_live() {
  flush_gdn();
  const uint32_t live = control_->gdn_live;
  if ((!mtp_ && !drafter_) || live == 0) return;
  imm_.copy(seq().state0, live_gdn_slot(), persist_.gdn_state.size());
  control_->gdn_live = 0;
}

// --- snapshots -----------------------------------------------------------

size_t Engine::state_bytes() const {
  // with a drafter, its ring follows (TapDrafter::ring_bytes; never with the MTP head - one proposer).
  return persist_.gdn_state.size() + persist_.conv_ring.size() + (mtp_ ? hid_bytes(*model_.desc) : 0) +
         (drafter_ ? drafter_->ring_bytes() : 0);
}

size_t Engine::kv_bytes(uint32_t n_pos) const {
  const size_t fa = model_.desc->fa_layers;   // 16 on Qwen3.8
  // One position of one layer: the rows, and at int8 their scales.
  return 2 * persist_.kv_lay.pos_bytes() * (fa + (mtp_ ? 1 : 0)) * n_pos;   // K and V
}

void Engine::snap_copy(void* host, const void* dev, size_t bytes) const {
  if (!snap_bcs_) snap_bcs_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  snap_bcs_->copy(host, dev, bytes);
  snap_pending_ = true;
}

void Engine::snap_wait() const {
  if (!snap_pending_) return;
  snap_bcs_->host_synchronize();
  snap_pending_ = false;
}

l0::CmdList& Engine::snap_end() const {
  if (!snap_end_) snap_end_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  return *snap_end_;
}

l0::CmdList& Engine::snap_rows() const {
  if (!snap_rows_) snap_rows_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(ctx_));
  return *snap_rows_;
}

void Engine::snap_beside_wait() const {
  if (snap_end_) snap_end_->host_synchronize();
  if (snap_rows_) snap_rows_->host_synchronize();
}

void Engine::snap_state_wait() const {
  if (mtp_) return snap_beside_wait();   // the next call rewrites the head's last K/V row
  if (snap_end_) snap_end_->host_synchronize();
}

bool Engine::snap_beside_done() const {
  return (!snap_end_ || snap_end_->host_synchronize(0)) && (!snap_rows_ || snap_rows_->host_synchronize(0));
}

void Engine::snap_view(bool on) {
  if (on && !seq().snapped)
    throw std::logic_error("runtime::Engine::snap_view: the last pass had no snapshot point inside the slot's run");
  seq().snap_view = on;
}

uint8_t* Engine::snap_image() {
  if (std::exchange(image_saving_, false)) snap_rows().host_synchronize();
  std::unique_ptr<l0::Mem>& m = seq().snap_sh;
  if (!m) m = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, state_bytes());
  return m->as<uint8_t>();
}

void Engine::save_state(void* host) const {
  auto* h = static_cast<uint8_t*>(host);
  const Seq& s = seq();
  if (s.snap_view) {   // the point inside the last pass: its image, already in the host layout
    if (!snap_beside_) return void(std::memcpy(h, s.snap_sh->ptr(), state_bytes()));
    snap_rows().copy(h, s.snap_sh->ptr(), state_bytes());
    image_saving_ = true;
    return;
  }
  flush_projection();
  // inside a mid-prompt hook with the MTP head or a one-sequence drafter the next chunk rewrites the state, the ring
  // and hh row 0 or the drafter's ring, so they are copied in the host layout into a staging - the MTP head's
  // (EngineSizes::snap_stage, one for every sequence: a hook waits for the last one's copies first), else the
  // sequence's verify slots (from state 1 on; a prefill keeps slot 0 live, mtp_normalise_live), or the drafter's
  // (EngineSizes::df_slots) - and go to the host from there on the copy engine, beside the next chunk. With
  // synchronous copies the cards wait for each hook's device-to-host copy (~150 MB on Qwen3.8 + DFlash).
  if (snap_async_ && (mtp_ || (drafter_ && own_.df_slots && state_bytes() <= own_.df_slots->size()))) {
    const size_t gdn = persist_.gdn_state.size(), ring = persist_.conv_ring.size();
    uint8_t* const stage = own_.snap_stage ? own_.snap_stage->as<uint8_t>()
                           : mtp_          ? s.spec
                                           : own_.df_slots->as<uint8_t>();
    imm_.copy(stage, live_gdn_slot(), gdn);
    imm_.copy(stage + gdn, s.ring, ring);
    if (mtp_) imm_.copy(stage + gdn + ring, s.hh, hid_bytes(*model_.desc));
    if (drafter_) drafter_->save_ring(imm_, stage + gdn + ring);
    snap_copy(h, stage, state_bytes());
    return;
  }
  // The LIVE GDN slot (after a commit it may be one of gdn_spec's, or of the
  // drafter's slots). With a drafter its whole ring
  // follows, so a restore resumes the drafter bitwise where this snapshot found it.
  // on the copy engine, as Inkling's (the device-to-host runs at ~2/3 of the compute list's time) - its own
  // list, so the wait is for these copies only, not for a hook's still in flight on snap_bcs_.
  l0::CmdList& list = snap_end();
  list.copy(h, live_gdn_slot(), persist_.gdn_state.size());
  list.copy(h + persist_.gdn_state.size(), s.ring, persist_.conv_ring.size());
  if (mtp_) list.copy(h + persist_.gdn_state.size() + persist_.conv_ring.size(), s.hh, hid_bytes(*model_.desc));
  if (drafter_) drafter_->save_ring(list, h + persist_.gdn_state.size() + persist_.conv_ring.size());
  if (!snap_beside_) list.host_synchronize();
}

void Engine::load_state(const void* host, uint32_t pos) {
  draft_end();
  seq().pending = nullptr;
  drop_rows_commits();
  const auto* h = static_cast<const uint8_t*>(host);
  Seq& s = seq();
  imm_.copy(s.state0, h, persist_.gdn_state.size());
  imm_.copy(s.ring, h + persist_.gdn_state.size(), persist_.conv_ring.size());
  if (mtp_) {
    imm_.copy(s.hh, h + persist_.gdn_state.size() + persist_.conv_ring.size(), hid_bytes(*model_.desc));
    control_->gdn_live = 0;   // the state went into slot 0
    s.verify_k = kNoVerify;
  }
  control_->gdn_pend = 0;   // verify-cost-m8: no committed rows over a loaded state
  if (drafter_) {   // the state went into slot 0; and the ring is the snapshot's
    drafter_->load_ring(imm_, h + persist_.gdn_state.size() + persist_.conv_ring.size());
    control_->gdn_live = 0;
    s.verify_k = kNoVerify;
  }
  note_kv(control_->pos + kKvAhead);   // the rows written up to here stay written
  control_->pos = pos;
  control_->n_active = 0;
}

// kv_k / kv_v are KvLayout's: [fa_layers][max_len][4][256] rows (bf16, or int8 then the
// [fa_layers][max_len][4] fp16 scales). A position range is one contiguous run per layer,
// so fa_layers (16 on Qwen3.8) copies each for K and V, plus as many scale
// runs at int8. The two loops below walk the same (allocation, offset, bytes)
// list in the same order, one copying out and the other in. The selected slot's
// positions, from its KV base. Its rows through the page table (Engine::kv_rows) - a layer's
// range one copy per run of consecutive pages, in position order, so the host image is the same whatever the table.
namespace {
struct KvRun {
  uint8_t* dev;
  size_t bytes;
};
// Every device run of the rows `rows` ((first row, rows) runs, position order), in host order: per tensor (K, V),
// the rows of every layer (the head's last), then at int8 the scales the same way.
std::vector<KvRun> kv_runs(const PersistentBuffers& p, const MtpBuffers* mtp,
                           const std::vector<std::pair<uint32_t, uint32_t>>& rows) {
  std::vector<KvRun> runs;
  const KvLayout& L = p.kv_lay;
  for (int kv = 0; kv < 2; ++kv) {
    uint8_t* base = (kv == 0 ? p.kv_k : p.kv_v).as<uint8_t>();
    uint8_t* hbase = mtp ? (kv == 0 ? mtp->kv_k : mtp->kv_v).as<uint8_t>() : nullptr;
    for (uint32_t l = 0; l < L.layers; ++l)
      for (const auto& [begin, n] : rows)
        runs.push_back({base + L.rows_offset(l) + size_t(begin) * L.row_bytes(), size_t(n) * L.row_bytes()});
    if (mtp)   // the head's layer, after the last FA layer
      for (const auto& [begin, n] : rows)
        runs.push_back({hbase + mtp->kv_lay.rows_offset(0) + size_t(begin) * L.row_bytes(), size_t(n) * L.row_bytes()});
    if (L.scale_row_bytes() == 0) continue;
    for (uint32_t l = 0; l < L.layers; ++l)
      for (const auto& [begin, n] : rows)
        runs.push_back({base + L.scales_offset(l) + size_t(begin) * L.scale_row_bytes(),
                        size_t(n) * L.scale_row_bytes()});
    if (mtp)
      for (const auto& [begin, n] : rows)
        runs.push_back({hbase + mtp->kv_lay.scales_offset(0) + size_t(begin) * L.scale_row_bytes(),
                        size_t(n) * L.scale_row_bytes()});
  }
  return runs;
}
}  // namespace

void Engine::save_kv(uint32_t begin, uint32_t end, void* host) const {
  flush_projection();
  if (begin == end) return;
  auto* h = static_cast<uint8_t*>(host);
  const std::vector<KvRun> runs = kv_runs(persist_, mtp_.get(), kv_rows(seq(), begin, end));
  if (!snap_async_) {
    l0::CmdList& list = snap_rows();
    for (const KvRun& r : runs) {
      list.copy(h, r.dev, r.bytes);
      h += r.bytes;
    }
    if (!snap_beside_) list.host_synchronize();
    return;
  }
  // inside a mid-prompt hook: later chunks write rows from the hook's end on, so the runs go to the host on
  // the copy engine as they stand - all but the MTP head's row end - 1, which the next chunk's step_mtp_kv rewrites
  // (its own last position): that row is copied now, after save_state's image in its staging, and written over its
  // place in the host image after the runs (the list is in order).
  for (const KvRun& r : runs) {
    snap_copy(h, r.dev, r.bytes);
    h += r.bytes;
  }
  const uint32_t at = control_->pos;   // the hook's end
  if (!mtp_ || begin >= at || at > end) return;
  const KvLayout& H = mtp_->kv_lay;   // kv_runs' addressing of the head's row
  const size_t row = kv_rows(seq(), at - 1, at)[0].first, rb = persist_.kv_lay.row_bytes(),
               sb = persist_.kv_lay.scale_row_bytes();
  const std::pair<const uint8_t*, size_t> parts[4] = {
      {mtp_->kv_k.as<uint8_t>() + H.rows_offset(0) + row * rb, rb},
      {mtp_->kv_v.as<uint8_t>() + H.rows_offset(0) + row * rb, rb},
      {mtp_->kv_k.as<uint8_t>() + H.scales_offset(0) + row * sb, sb},
      {mtp_->kv_v.as<uint8_t>() + H.scales_offset(0) + row * sb, sb}};
  uint8_t* stage = (own_.snap_stage ? own_.snap_stage->as<uint8_t>() : seq().spec) + state_bytes();
  for (const auto& [dev, bytes] : parts) {
    if (bytes == 0) continue;   // bf16: no scales
    imm_.copy(stage, dev, bytes);
    h = static_cast<uint8_t*>(host);
    for (const KvRun& r : runs) {
      if (dev >= r.dev && dev + bytes <= r.dev + r.bytes) snap_copy(h + (dev - r.dev), stage, bytes);
      h += r.bytes;
    }
    stage += bytes;
  }
}

void Engine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  if (begin == end) return;
  need_pages(cur_, begin, end, "load_kv");
  note_kv(end);
  const auto* h = static_cast<const uint8_t*>(host);
  for (const KvRun& r : kv_runs(persist_, mtp_.get(), kv_rows(seq(), begin, end))) {
    imm_.copy(r.dev, h, r.bytes);
    h += r.bytes;
  }
}

std::vector<uint16_t> Engine::read_debug_resid() {
  if (!own_.tap)
    throw std::runtime_error(
        "runtime::Engine::read_debug_resid: this engine was constructed with debug_resid=false,"
        " so no per-layer tap was captured");
  std::vector<uint16_t> out(tap_elems(*model_.desc));
  imm_.copy(out.data(), own_.tap->ptr(), out.size() * 2);
  return out;
}

}  // namespace runtime
