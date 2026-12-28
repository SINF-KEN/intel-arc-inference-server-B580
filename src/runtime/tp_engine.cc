#include "runtime/tp_engine.h"

#include <algorithm>
#include <bit>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <stdexcept>
#include <utility>

#include "common/round_parts.h"
#include "l0/error.h"
#include "model/qwen35.h"
#include "runtime/qwen4exp/qwen4exp_media.h"
#include "runtime/tp_engine_card.h"
#include "runtime/tp_gather.h"
#include "runtime/verify_attn.h"

namespace runtime {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }

size_t weight_bytes(const loader::DeviceWeight& w) { return w.mem.size() + (w.scales ? w.scales->size() : 0); }

// Every device byte a card's model holds: weights, small tensors, the embedding, the final norm, the RoPE table,
// the MTP head (LoadReport::mtp_bytes' allocations) - memory_line()'s `model` term.
size_t model_device_bytes(const loader::LoadedModel& m) {
  size_t t = m.embed.size() + m.final_norm.size() + m.rope.size();
  for (const auto& kv : m.linears) t += weight_bytes(kv.second);
  for (const loader::SmallTensors& s : m.layer_small) t += s.norms.size() + s.gdn.size();
  for (const auto& kv : m.ab_prefill) t += weight_bytes(kv.second);
  if (m.mtp) {
    const loader::MtpHead& h = *m.mtp;
    t += weight_bytes(h.fc) + weight_bytes(h.qkv) + weight_bytes(h.o) + h.norms.size() + h.fa.size();
    if (h.gate_up) t += weight_bytes(*h.gate_up);
    if (h.down) t += weight_bytes(*h.down);
  }
  return t;
}

const char* status_name(uint32_t s) {
  return s == tp::kTimeout ? "timed out (the flag never reached the call)"
                           : s == tp::kStale ? "stale (the flag came without its data's trailer)" : "failed";
}

// The sequences' caps (Engine's checked_slots): empty - one sequence of max_len; several share a KV page pool of
// `pool_pages` pages (max_len = pool_pages x kKvPage), every cap equal, at most the pool.
std::vector<uint32_t> checked_tp_slots(uint32_t max_len, std::vector<uint32_t> slots, uint32_t pool_pages) {
  if (slots.empty() && pool_pages != 0) throw std::invalid_argument("runtime::TpEngine: a KV page pool without sequences");
  if (slots.empty()) return {max_len};
  if (pool_pages == 0) {
    if (slots.size() > 1 || slots[0] != max_len)
      throw std::invalid_argument("runtime::TpEngine: several sequences share a KV page pool - pass its pages (one "
                                  "sequence is max_len)");
    return slots;
  }
  if (slots.size() < 2 || slots.size() > SlotDims::kMaxTpSeqs ||
      std::count(slots.begin(), slots.end(), slots[0]) != std::ptrdiff_t(slots.size()) || slots[0] == 0)
    throw std::invalid_argument("runtime::TpEngine: a KV page pool serves 2.." + std::to_string(SlotDims::kMaxTpSeqs) +
                                " sequences of one cap (" + std::to_string(slots.size()) + " asked)");
  if (uint64_t(pool_pages) * kKvPage != max_len || slots[0] > max_len)
    throw std::invalid_argument("runtime::TpEngine: a pool of " + std::to_string(pool_pages) + " pages of " +
                                std::to_string(kKvPage) + " is max_len " +
                                std::to_string(uint64_t(pool_pages) * kKvPage) + " (asked " + std::to_string(max_len) +
                                "), and a request's cap " + std::to_string(slots[0]) + " at most that");
  return slots;
}
}  // namespace

TpEngine::Card& TpEngine::cd(uint32_t card) const {
  if (card >= model::kTpSize)
    throw std::out_of_range("runtime::TpEngine: card " + std::to_string(card) + " (two are built)");
  return *cards_[card];
}

TpEngine::TpEngine(l0::Context& d0, l0::Context& d1, std::array<loader::LoadedModel, 2> cards, uint32_t max_len,
                   const TpOptions& opt, KvCache kv, TpTapDrafter* drafter, std::vector<uint32_t> slot_lens,
                   uint32_t pool_pages)
    : max_len_(max_len), opt_(opt), kv_(kv), pf_cap_(default_prefill_chunk_cap()) {
  const std::vector<uint32_t> lens = checked_tp_slots(max_len, std::move(slot_lens), pool_pages);
  if (d1.handle() != d0.handle())
    throw std::invalid_argument("runtime::TpEngine: card 1 is not a view of card 0's Level Zero context");
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0))
    throw std::runtime_error("--parallel tp: the two cards cannot both access each other's memory "
                             "(zeDeviceCanAccessPeer 0 -> 1 / 1 -> 0), and every crossing writes the other card's "
                             "VRAM. Peer access needs the P2P-capable kernel and both cards under one root complex "
                             "(docs/01-hardware.md)");
  const model::ModelDesc* desc = cards[0].desc;
  if (!desc || cards[1].desc != desc)
    throw std::invalid_argument("runtime::TpEngine: the two cards' models are not one TP descriptor");
  if (desc == &model::tp_card_desc(model::qwen38(), model::TpCrossing::Slices))
    crossing_ = model::TpCrossing::Slices;
  else if (desc == &model::tp_card_desc(model::qwen38(), model::TpCrossing::Folded))
    crossing_ = model::TpCrossing::Folded;
  else
    throw std::invalid_argument("runtime::TpEngine: " + desc->name + " is not a TP card's descriptor (loader::load_tp)");
  for (const loader::LoadedModel& m : cards) {
    if (m.max_len != max_len)
      throw std::runtime_error("runtime::TpEngine: a card's model was loaded with max_len " + std::to_string(m.max_len) +
                               " but the engine was asked for " + std::to_string(max_len));
  }
  // the MTP head on both cards or on neither; the folded crossing (the verify lists' binaries).
  if (bool(cards[0].mtp) != bool(cards[1].mtp))
    throw std::invalid_argument("runtime::TpEngine: the MTP head is loaded on one card only");
  mtp_ = cards[0].mtp != nullptr;
  if (mtp_ && crossing_ != model::TpCrossing::Folded)
    throw std::invalid_argument("runtime::TpEngine: MTP under tensor parallel is built for the folded crossing "
                                "(runtime::kTpDefaultCrossing); the slices form runs plain decode");
  // a tap drafter - one proposer, the folded crossing, its block within the 8 GDN slots on both halves.
  if (drafter) {
    if (mtp_)
      throw std::invalid_argument("runtime::TpEngine: a tap drafter and the MTP head are two proposers - load the "
                                  "cards without the head (one proposer per server)");
    if (crossing_ != model::TpCrossing::Folded)
      throw std::invalid_argument("runtime::TpEngine: DFlash under tensor parallel is built for the folded crossing");
    const uint32_t mk = drafter->card(0).max_k();
    // 1..7 on the 8-row lists; a block of 16 up to 15 (8..15 on the 16-row tap list, where it is built)
    const uint32_t most = drafter->card(0).wide_block() ? DecodeScratchDims::kWideM - 1 : TapVerifyDims::kSlots - 1;
    if (mk == 0 || mk > most || drafter->card(1).max_k() != mk)
      throw std::invalid_argument("runtime::TpEngine: the drafter's halves draft " + std::to_string(mk) + " / " +
                                  std::to_string(drafter->card(1).max_k()) + " ids a block; the verify lists take "
                                  "1.." + std::to_string(most) + " on both cards");
    drafter_ = drafter;
  }
  if (opt.timeout_ms == 0)
    throw std::invalid_argument("runtime::TpEngine: a crossing needs non-zero bounds");
  if (lens.size() > 1 && crossing_ != model::TpCrossing::Folded)
    throw std::invalid_argument("runtime::TpEngine: sequence slots are built for the folded crossing");
  if (opt.deterministic && crossing_ != model::TpCrossing::Folded)
    throw std::invalid_argument("runtime::TpEngine: the deterministic lists are built for the folded crossing");
  if (lens.size() > 1 && drafter_) drafter_->add_sessions(uint32_t(lens.size()));
  layout_ = tp::layout(*desc, crossing_);
  const bool folded = crossing_ == model::TpCrossing::Folded;
  // the 16- and 32-row lists beside several sequences with a proposer (the class comment's **Sequence slots**)
  wide_ = (mtp_ || drafter_) && lens.size() > 1;
  // a drafter's block of 16 on one sequence: its 16-row tap list (pending rows, bf16 KV) crosses on the 32-row landing
  wide_taps_ = drafter_ && drafter_->card(0).wide_block() && lens.size() == 1 && kv == KvCache::Bf16;
  one_trees_ = drafter_ && !drafter_->card(0).wide_block() && lens.size() == 1;
  const uint32_t wide_seqs = wide_ ? uint32_t(lens.size()) : wide_taps_ || one_trees_ ? 1 : 0;
  // with a proposer every sequence's verify lists keep its committed delta-net rows pending (one card's verify lists)
  const uint32_t pend_seqs = mtp_ || drafter_ ? uint32_t(lens.size()) : 0;
  cards_[0] = std::make_unique<Card>(d0, std::move(cards[0]), max_len, kv, layout_, folded, opt.debug_resid, wide_seqs,
                                     pend_seqs);
  cards_[1] = std::make_unique<Card>(d1, std::move(cards[1]), max_len, kv, layout_, folded, opt.debug_resid, wide_seqs,
                                     pend_seqs);
  const uint32_t rows = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    Card& peer = cd(1 - r);
    TpLink link;
    link.rank = r;
    link.folded = folded;
    link.peer_land = peer.land.ptr();
    link.land = c.land.ptr();
    link.send_ctr = c.send_ctr.ptr();
    link.fold_ctr = c.fold_ctr.ptr();
    link.own = c.own ? c.own->ptr() : nullptr;
    link.state = c.state.ptr();
    link.spin_limit = opt.spin_limit;
    // The card's real rows: card 0's half is all real, card 1's ends at the tokenizer's count (argmax.cl's mask).
    const uint32_t first = r * rows;
    link.vocab_used = desc->vocab_used > first ? std::min(rows, desc->vocab_used - first) : 0;
    top_variant_[r] = TopLogits::variant(rows, link.vocab_used);
    // the head's descriptor - the one-card model's (the head is whole on each card; tp_card_desc is cut
    // from model::qwen38(), the one model TP is built for).
    link.head = mtp_ ? &model::qwen38() : nullptr;
    link.deterministic = opt.deterministic;
    c.link = link;
    if (wide_seqs != 0) {   // the same crossing on the landing laid out for 32 rows
      link.peer_land = peer.land_w->ptr();
      link.land = c.land_w->ptr();
      link.send_ctr = c.send_ctr_w->ptr();
      link.fold_ctr = c.fold_ctr_w->ptr();
      c.link_w = link;
    }
    // the head's buffers (every slot's hidden rows; no GDN slot: every list keeps its rows pending)
    if (mtp_)
      c.mtp = std::make_unique<MtpBuffers>(c.ctx, max_len_, *c.model.desc, model::qwen38(), kv_,
                                           uint32_t(lens.size()));
  }
  setup_slots(lens, pool_pages);
  // every slot's own lists on both cards, then the row lists; then every slot reset (slot 0 last: selected).
  const Clock::time_point t0 = Clock::now();
  for (uint32_t q = 0; q < slots(); ++q) capture_slot(q);
  if (slots() > 1) capture_rows();
  build_rows_tree();
  capture_ms_ = ms_since(t0);
  if (!top_variant_[0].empty() && !top_variant_[1].empty())   // the candidate kernels built and launched once here
    for (uint32_t r = 0; r < model::kTpSize; ++r) {           // (TopLogits::warm)
      Card& c = cd(r);
      c.top = std::make_unique<TopLogits>(c.ctx, top_variant_[r], rows);
      c.top_list.emplace(l0::CmdList::immediate_async(c.ctx));
      c.top->warm(c.imm, c.buffers.logits.ptr(), c.buffers.attn_part.ptr(), c.buffers.attn_part.size());
      c.top->warm(*c.top_list, c.buffers.logits.ptr(), c.buffers.attn_part.ptr(), c.buffers.attn_part.size());
    }
  for (uint32_t q = slots(); q-- > 0;) {
    select(q);
    reset();
  }
}

// --- sequence slots ---------------------------------------------------------------------------------------------

void TpEngine::setup_slots(const std::vector<uint32_t>& lens, uint32_t pool_pages) {
  const uint32_t S = static_cast<uint32_t>(lens.size());
  seqs_.resize(S);
  for (uint32_t q = 0; q < S; ++q) {
    seqs_[q].len = lens[q];
    slots_layout_.slots.push_back({lens[q], mtp_});
    seqs_[q].base = slots_layout_.kv_base(q);   // with several slots, a page boundary
    // its one GDN state: with a proposer every list keeps its rows pending and reads state 0 alone (MTP's 3 more and
    // 4 a further slot, the drafter's 7 more and 8 a further slot, 0.0755 GB a state of a card, were never read);
    // `first` numbers them as the row lists' pool does (index i >= 1 at the pool's state i - 1)
    seqs_[q].first = q == 0 ? 0 : seqs_[q - 1].first + seqs_[q - 1].states;
  }
  for (uint32_t r = 0; r < model::kTpSize; ++r) {   // slot 0: the card's own state
    Card& c = cd(r);
    SlotCard& z = seqs_[0].card[r];
    z.ctl = c.ctl;
    z.state0 = c.persist.gdn_state.as<uint8_t>();
    z.ring = c.persist.conv_ring.as<uint8_t>();
    if (mtp_) {
      z.hctl = c.mtp->hctl.as<Control>();
      z.hh = c.mtp->hh.as<uint8_t>();
    }
    if (drafter_) {   // its half's taps
      z.tv.slots = TapVerifyDims::kSlots;
      z.tv.taps = &drafter_->card(r).taps();
      z.tv.layers = drafter_->card(r).tap_layers();
    }
    // every sequence's slice of the card's pending delta-net rows (sequence q at q x two parities, the kernels'
    // PEND_SEQ): its verify lists' DEFERRED build and its flush
    if (c.gdn_pend) {
      const size_t each = c.gdn_pend->size() / S;
      for (uint32_t q = 0; q < S; ++q) {
        seqs_[q].card[r].pend = c.gdn_pend->as<uint8_t>() + q * each;
        seqs_[q].card[r].bind.gdn_pend = seqs_[q].card[r].pend;
      }
    }
  }
  if (S == 1) {
    if (!one_trees_) return;
    // the row lists of draft trees read a page table: one request's KV is not paged, so page p is page p
    const uint32_t n = kv_pages(lens[0]);
    std::vector<uint32_t> same(n);
    std::iota(same.begin(), same.end(), 0);
    for (uint32_t r = 0; r < model::kTpSize; ++r) {
      Card& c = cd(r);
      c.slot_bufs = std::make_unique<SlotBuffers>(c.ctx, *c.model.desc, 1, false, n);
      c.imm.copy(c.slot_bufs->pages.ptr(), same.data(), size_t(n) * 4);
      BatchRowsBind& b = rows_bind_[r];
      b.rows = c.slot_bufs->control_block(SlotDims::rows_table_at(1));
      b.control = c.slot_bufs->control_block(SlotDims::rows_control_at(1));
      b.pages = c.slot_bufs->pages.as<uint32_t>();
      b.seqs = 1;
      b.taps = &drafter_->rows_taps(r);
      b.tap_layers = drafter_->card(r).tap_layers();
      b.pend = c.gdn_pend->ptr();
      rows_wide_bind_[r] = b;
    }
    return;
  }
  // the pool's table: every sequence's region of kv_pages(cap) entries, all page 0 until it takes pages - one host
  // copy, the same entries on both cards.
  const uint32_t n_pages = slots_layout_.total() / kKvPage;
  pages_.assign(n_pages, 0);
  pool_ = std::make_unique<KvPool>(pool_pages, S, kv_pages(lens[0]));
  const model::ModelDesc& d = *cd(0).model.desc;
  const size_t hid = size_t(d.hidden) * 2;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    const size_t state = c.persist.gdn_state.size(), ring = c.persist.conv_ring.size();
    c.slot_bufs = std::make_unique<SlotBuffers>(c.ctx, d, S, false, n_pages);   // states: the pool below
    c.imm.copy(c.slot_bufs->pages.ptr(), pages_.data(), size_t(n_pages) * 4);
    const uint32_t* table = c.slot_bufs->pages.as<uint32_t>();
    seqs_[0].card[r].bind.pages = table;
    // GDN index i >= 1 at pool + (i - 1) whole states: SlotBuffers::states, one a further slot (with a proposer too).
    uint8_t* pool = c.slot_bufs->states->as<uint8_t>();
    for (uint32_t q = 1; q < S; ++q) {
      Seq& s = seqs_[q];
      SlotCard& x = s.card[r];
      x.ctl = reinterpret_cast<Control*>(c.slot_bufs->control_block(SlotDims::control_at(S, q)));
      x.state0 = pool + (size_t(s.first) - 1) * state;
      x.ring = c.slot_bufs->rings->as<uint8_t>() + size_t(q - 1) * ring;
      if (mtp_) {
        x.hctl = reinterpret_cast<Control*>(c.slot_bufs->control_block(SlotDims::head_control_at(S, q)));
        x.hh = c.mtp->hh.as<uint8_t>() + size_t(q) * (DecodeScratchDims::kM + 1) * hid;
      }
      x.bind.control = x.ctl;
      x.bind.gdn_state = x.state0;
      x.bind.conv_ring = x.ring;
      x.bind.kv_base = s.base;
      x.bind.hctl = x.hctl;
      x.bind.hh = x.hh;
      x.bind.pages = table + s.base / kKvPage;
      if (drafter_) {   // its tap verify lists: its session's taps
        drafter_->select(q);
        x.tv.slots = TapVerifyDims::kSlots;
        x.tv.taps = &drafter_->card(r).taps();
        x.tv.layers = drafter_->card(r).tap_layers();
      }
    }
    // The row lists' bindings (Engine::setup_slots'): their own Controls and tables, the pools above, and with MTP the
    // gather over MtpBuffers::hh - every slot's rows, then the saved rows, then the head's input rows.
    BatchRowsBind& b = rows_bind_[r];
    b.rows = c.slot_bufs->control_block(SlotDims::rows_table_at(S));
    b.control = c.slot_bufs->control_block(SlotDims::rows_control_at(S));
    b.state_pool = pool;
    b.ring_pool = c.slot_bufs->rings->ptr();
    b.pages = table;
    b.seqs = std::min(S, kMaxRows);   // a step of more takes rows_many_
    DraftRowsBind& db = draft_bind_[r];
    db.pages = table;
    if (drafter_) {   // the row lists copy every row's taps
      b.taps = &drafter_->rows_taps(r);
      b.tap_layers = drafter_->card(r).tap_layers();
    }
    // every row list keeps the runs' delta-net rows pending in the slots' slices (above)
    if (c.gdn_pend) b.pend = c.gdn_pend->ptr();
    if (mtp_) {
      b.mtp = c.mtp.get();
      b.head_rows = c.slot_bufs->control_block(SlotDims::head_table_at(S));
      b.hctl = c.slot_bufs->control_block(SlotDims::rows_head_control_at(S));
      b.gctl = c.slot_bufs->control_block(SlotDims::gather_control_at(S));
      b.table = c.mtp->hh.ptr();
      b.saved = c.mtp->hh.as<uint8_t>() + size_t(S) * (DecodeScratchDims::kM + 1) * hid;
      b.hin = static_cast<uint8_t*>(b.saved) + size_t(DecodeScratchDims::kWideRowsM) * hid;   // MtpDims::hh_rows
      db.hctl = c.slot_bufs->control_block(SlotDims::draft_control_at(S));
      db.head_rows = c.slot_bufs->control_block(SlotDims::draft_table_at(S));
      db.dh = static_cast<uint8_t*>(b.hin) + size_t(DecodeScratchDims::kWideRowsM) * hid;
      db.logits = c.buffers.logits.ptr();   // [M][the card's vocabulary half]
    }
    rows_wide_bind_[r] = b;
    rows_wide_bind_[r].attn_blocks = kTpRowsAttnBlocks;
    // the 2..8-row lists' attention on its DPAS row build at the pool's one form (Engine's: a run's keys read once,
    // not once a row, and the bits of the slots' own lists)
    if (pool_attn(kMaxRows, d.fa_q_heads, d.fa_kv_heads)) {
      b.dpas = true;
      b.attn_blocks = kTpRowsAttnBlocks;
    }
  }
}

// Slot q's own lists on both cards, bound to its state there (SlotCard::bind): the plain list, with MTP its draft and
// verify lists, beside a drafter its tap verify lists. Slot 0 of one sequence: the residual tap too.
void TpEngine::capture_slot(uint32_t q) {
  Seq& s = seqs_[q];
  side_.both([&](uint32_t r) {
    Card& c = cd(r);
    SlotCard& x = s.card[r];
    x.plain.emplace(build_tp(c.ctx, c.model, c.buffers, c.link, slots() == 1 ? c.tap.get() : nullptr, x.bind));
    if (x.pend)   // the flush of its pending rows into its state 0 (the slot's Control and state, its slice)
      x.flush.emplace(build_gdn_flush(c.ctx, c.model, c.buffers, x.bind));
    if (mtp_) capture_mtp_lists(r, s);
    if (drafter_) capture_tap_lists(r, s, {});
  });
}

// Each card's row lists at M = 2..kMaxRows (16 and 32 where wide_) and, with MTP, its row draft lists at M =
// 2..min(slots, kMaxDraftRows).
void TpEngine::capture_rows() {
  side_.both([&](uint32_t r) {
    Card& c = cd(r);
    for (uint32_t M = 2; M <= kMaxRows; ++M)
      rows_steps_[r].push_back(build_tp_rows(c.ctx, c.model, c.buffers, rows_bind_[r], c.link, M));
    if (wide_)
      for (uint32_t i = 0; i < 2; ++i)
        rows_wide_[r][i].emplace(build_tp_rows(c.ctx, c.model, c.buffers, rows_wide_bind_[r], c.link_w,
                                               i == 0 ? 16 : kMaxWideRows));
    if (wide_ && slots() > kMaxRows) {
      BatchRowsBind b = rows_wide_bind_[r];
      b.seqs = slots();
      for (uint32_t i = 0; i < 2; ++i)
        rows_many_[r][i].emplace(build_tp_rows(c.ctx, c.model, c.buffers, b, c.link_w, i == 0 ? 16 : kMaxWideRows));
    }
    if (mtp_)
      for (uint32_t M = 2; M <= std::min(slots(), kMaxDraftRows); ++M)
        draft_rows_steps_[r].push_back(build_tp_draft_rows(c.ctx, c.model, c.buffers, *c.mtp, draft_bind_[r], c.link, M));
  });
}

// Engine::build_rows_tree on both cards.
void TpEngine::build_rows_tree() {
  const model::ModelDesc& d = *cd(0).model.desc;
  if (!drafter_ || !cd(0).gdn_pend || !rows_bind_[0].pages || !pool_attn(kMaxRows, d.fa_q_heads, d.fa_kv_heads) ||
      !RowMover::built() || !rows_trees_built(d, kv_ == KvCache::Int8))
    return;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    KeptPaths::Buffers k;
    k.pend = c.gdn_pend->as<uint8_t>();
    k.pend_each = c.gdn_pend->size() / slots();
    k.ring = seqs_[0].card[r].ring;
    k.rings = slots() > 1 ? c.slot_bufs->rings->as<uint8_t>() : nullptr;
    k.ring_bytes = c.persist.conv_ring.size();
    k.taps = drafter_->rows_taps(r).as<uint8_t>();
    k.tap_row = drafter_->card(r).tap_layers().size() * size_t(d.hidden) * 2;
    k.kv = c.persist.kv_lay;
    k.kv_k = c.persist.kv_k.ptr();
    k.kv_v = c.persist.kv_v.ptr();
    kept_[r] = std::make_unique<KeptPaths>(c.ctx, *c.model.desc, k);
    for (uint32_t i = 0; i < (wide_ ? 3u : one_trees_ ? 2u : 1u); ++i) {
      const uint32_t M = kMaxRows << i;
      BatchRowsBind b = i == 0 ? rows_bind_[r] : rows_wide_bind_[r];
      b.dpas = true;
      b.attn_blocks = kTpRowsAttnBlocks;
      b.tree = c.slot_bufs->control_block(SlotDims::tree_table_at(slots()));
      b.tree_x = c.buffers.logits.ptr();   // written by the list's head, after the last layer
      if (c.buffers.logits.size() < tree_states_bytes(d, M)) break;
      rows_tree_[r][i].emplace(build_tp_rows(c.ctx, c.model, c.buffers, b, i == 0 ? c.link : c.link_w, M));
      if (i == 0 || slots() <= kMaxRows) continue;
      b.seqs = slots();
      rows_many_tree_[r][i - 1].emplace(build_tp_rows(c.ctx, c.model, c.buffers, b, c.link_w, M));
    }
  }
}

void TpEngine::flush_moves(uint32_t r) const {
  if (!kept_[r] || kept_[r]->moves().empty()) return;
  if (held_.on_cards()) const_cast<TpEngine*>(this)->draft_end();   // the draft behind a step runs the same list
  Card& c = cd(r);
  kept_[r]->moves().fill();
  c.queue.execute(kept_[r]->moves().list(), &c.fence);
  c.fence.wait();
}

void TpEngine::select(uint32_t slot) {
  if (slot >= slots())
    throw std::out_of_range("runtime::TpEngine::select: slot " + std::to_string(slot) + " of " +
                            std::to_string(slots()));
  cur_ = slot;
  if (drafter_ && slots() > 1) drafter_->select(slot);   // the drafter's calls act on the slot's session
}

const void* TpEngine::slot_device_control(uint32_t slot, uint32_t card) const {
  return slot == 0 ? cd(card).persist.control.ptr() : seqs_.at(slot).card[card].ctl;
}

void TpEngine::draft_tap_rows(const std::vector<DraftRun>& runs) {
  if (!drafter_) throw std::runtime_error("runtime::TpEngine::draft_tap_rows: no drafter (built without --spec dflash)");
  draft_end();
  for (const DraftRun& r : runs) need_state(r.slot);
  const uint32_t keep = cur_;
  if (drafter_->batched()) {   // one batched draft list a card (past four slots a group's), the merge, the tails
    std::vector<TpTapDrafter::SeqsRun> all;
    std::vector<TapDrafter::DraftRun> asked;
    for (const DraftRun& r : runs) {
      select(r.slot);
      if (r.k == 0 || r.k > max_verify_k())
        throw std::runtime_error("runtime::TpEngine::draft_tap_rows: slot " + std::to_string(r.slot) + "'s k " +
                                 std::to_string(r.k) + " is outside [1, " + std::to_string(max_verify_k()) +
                                 "] at pos " + std::to_string(pos()));
      all.push_back({r.slot, r.k, pos(), pending(), r.temperature, r.seed});
      asked.push_back({r.slot, r.k, r.temperature, r.seed});
    }
    std::vector<std::vector<TpTapDrafter::SeqsRun>> sr;   // a pass each
    for (const std::vector<uint32_t>& pass : drafter_->passes_of(asked)) {
      std::vector<TpTapDrafter::SeqsRun>& x = sr.emplace_back();
      for (const uint32_t i : pass) x.push_back(all[i]);
    }
    select(keep);
    if (pending_tail_[0] || pending_tail_[1])
      throw std::logic_error("runtime::TpEngine::draft_tap_rows: the last block's drafts were never verified");
    std::vector<uint32_t> of, groups;
    for (const DraftRun& r : runs) of.push_back(r.slot);
    const CallOf call(call_slots_, std::vector<uint32_t>(of));
    Front front = take_front(false);   // a deferred projection lands first
    std::array<l0::CmdList*, model::kTpSize> last{};
    for (const std::vector<TpTapDrafter::SeqsRun>& pass : sr) {
      for (uint32_t r = 0; r < model::kTpSize; ++r)
        if (last[r]) front[r].push_back(last[r]);
      const uint32_t i = uint32_t(groups.size());
      last = drafter_->draft_seqs(pass, i);
      groups.push_back(drafter_->seqs_group(pass[0].slot, i));
    }
    if (groups.empty()) return;
    run_lists(last, true, "batched draft list", {}, front);
    draft_tails(groups, of);
    return;
  }
  for (const DraftRun& r : runs) {
    select(r.slot);
    draft_tap(r.k, r.temperature, r.seed);
    const std::array<l0::CmdList*, model::kTpSize> tails = pending_tail_;   // the slot's tails now: its drafts
    pending_tail_ = {};                                                        // into its Controls
    run_lists(tails, false, "drafter tail");
  }
  select(keep);
}

void TpEngine::draft_tails(const std::vector<uint32_t>& groups, const std::vector<uint32_t>& of) {
  Front front;
  std::array<l0::CmdList*, model::kTpSize> last{};
  for (const uint32_t g : groups) {
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      if (last[r]) front[r].push_back(last[r]);
    last = drafter_->merge_seqs(g);
  }
  if (last[0]) return run_lists(last, false, "batched drafter tail", {}, front);
  const uint32_t keep = cur_;   // the host made the drafts
  for (const uint32_t s : of) {
    select(s);
    const dflash::DFlashDraftOut& o = drafter_->readback();
    for (uint32_t r = 0; r < model::kTpSize; ++r) std::copy_n(o.ids, o.k, sc(r).ctl->cur_token + 1);
  }
  select(keep);
}

const dflash::DFlashDraftOut& TpEngine::tap_readback(uint32_t slot) {
  if (!drafter_) throw std::runtime_error("runtime::TpEngine::tap_readback: no drafter");
  select(slot);
  return drafter_->readback();
}

uint32_t TpEngine::max_len() const { return seq().len; }

Control* TpEngine::slot_control(uint32_t card) const { return sc(card).ctl; }

uint8_t* TpEngine::live_gdn(uint32_t card) const {
  const SlotCard& x = sc(card);
  const uint32_t live = (mtp_ || drafter_) ? x.ctl->gdn_live : 0;
  if (live == 0) return x.state0;
  return x.spec + size_t(live - 1) * cd(card).persist.gdn_state.size();
}

// exactly the selected slot's state on both cards - what reset() zeroes for one slot of several (Engine::zero_slot).
void TpEngine::zero_slot() {
  Seq& s = seq();
  s.kv_end = std::max(s.kv_end, sc(0).ctl->pos + DecodeScratchDims::kDeepM);   // a step's rows past pos (Engine's kKvAhead)
  const model::ModelDesc& d = *cd(0).model.desc;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    SlotCard& x = s.card[r];
    const size_t state = c.persist.gdn_state.size();
    std::memset(x.ctl, 0, sizeof(Control));   // host memory (slot 0's copy) or shared
    x.ctl->rope_shift = s.media ? s.media->shift : 0;   // the request's images outlive a reset
    c.imm.fill(x.state0, 0u, state);
    c.imm.fill(x.ring, 0u, c.persist.conv_ring.size());
    if (mtp_) {
      std::memset(x.hctl, 0, sizeof(Control));
      c.imm.fill(x.hh, 0u, size_t(DecodeScratchDims::kM + 1) * d.hidden * 2);
    }
    if (drafter_) drafter_->card(r).reset(c.imm);   // the slot's session: a cold drafter
  }
  give_back(0);
}

void TpEngine::keep_pages(uint32_t upto) {
  if (!pool_) return;
  draft_end();
  seq().kv_end = std::max(seq().kv_end, sc(0).ctl->pos + DecodeScratchDims::kDeepM);
  give_back(kv_pages(upto));
}

void TpEngine::give_back(uint32_t keep) {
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
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    c.imm.copy(c.slot_bufs->pages.as<uint32_t>() + first, pages_.data() + first, size_t(held - keep) * 4);
    const auto range = [&](const KvLayout& L, l0::Mem& k, l0::Mem& v) {
      for (uint32_t l = 0; l < L.layers; ++l)
        for (const auto& [row, n] : rows) {
          const KvLayer y = L.at_base(L.layer(k.ptr(), v.ptr(), l), row);
          c.imm.fill(y.k, 0u, size_t(n) * L.row_bytes());
          c.imm.fill(y.v, 0u, size_t(n) * L.row_bytes());
          if (y.int8()) {
            c.imm.fill(y.ks, 0u, size_t(n) * L.scale_row_bytes());
            c.imm.fill(y.vs, 0u, size_t(n) * L.scale_row_bytes());
          }
        }
    };
    range(c.persist.kv_lay, c.persist.kv_k, c.persist.kv_v);
    if (mtp_) range(c.mtp->kv_lay, c.mtp->kv_k, c.mtp->kv_v);
  }
}

uint32_t TpEngine::kv_write_from(uint32_t slot) const {
  const uint32_t pos = seqs_.at(slot).card[0].ctl->pos;
  return mtp_ && pos > 0 ? pos - 1 : pos;   // with the MTP head a step rewrites the head's row at pos - 1
}

void TpEngine::write_table(uint32_t slot, uint32_t index, uint32_t n) {
  const uint32_t first = seqs_.at(slot).base / kKvPage + index;
  std::copy(pool_->pages_of(slot).begin() + index, pool_->pages_of(slot).begin() + index + n, pages_.begin() + first);
  for (uint32_t r = 0; r < model::kTpSize; ++r)   // one change, both cards' tables, before the next submit
    cd(r).imm.copy(cd(r).slot_bufs->pages.as<uint32_t>() + first, pages_.data() + first, size_t(n) * 4);
}

std::vector<uint32_t> TpEngine::device_page_table(uint32_t card) const {
  std::vector<uint32_t> t(pages_.size());
  if (!t.empty()) cd(card).imm.copy(t.data(), cd(card).slot_bufs->pages.ptr(), t.size() * 4);
  return t;
}

void TpEngine::copy_kv_rows(uint32_t src_row, uint32_t dst_row, uint32_t n) {
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    flush_moves(r);
    const auto range = [&](const KvLayout& L, l0::Mem& k, l0::Mem& v) {
      for (uint32_t l = 0; l < L.layers; ++l) {
        const KvLayer base = L.layer(k.ptr(), v.ptr(), l);
        const KvLayer a = L.at_base(base, src_row), b = L.at_base(base, dst_row);
        c.imm.copy(b.k, a.k, size_t(n) * L.row_bytes());
        c.imm.copy(b.v, a.v, size_t(n) * L.row_bytes());
        if (a.int8()) {
          c.imm.copy(b.ks, a.ks, size_t(n) * L.scale_row_bytes());
          c.imm.copy(b.vs, a.vs, size_t(n) * L.scale_row_bytes());
        }
      }
    };
    range(c.persist.kv_lay, c.persist.kv_k, c.persist.kv_v);
    if (mtp_) range(c.mtp->kv_lay, c.mtp->kv_k, c.mtp->kv_v);
  }
}

bool TpEngine::take_pages_of(uint32_t slot, uint32_t upto, uint32_t from) {
  const uint32_t before = uint32_t(pool_->pages_of(slot).size());
  if (!pool_->take(slot, upto)) return false;
  const uint32_t now = uint32_t(pool_->pages_of(slot).size());
  if (now != before) write_table(slot, before, now - before);
  // a shared page about to be written becomes the sequence's own (Engine::take_pages_of): a fresh page with the rows
  // below its position copied on both cards, its table entry swapped.
  const uint32_t below = std::max(from, seqs_.at(slot).card[0].ctl->pos);
  for (uint32_t i = from / kKvPage; i < std::min(before, kv_pages(upto)); ++i) {
    uint32_t old = 0, fresh = 0;
    if (!pool_->make_private(slot, i, &old, &fresh)) return false;
    if (old == fresh) continue;
    const uint32_t keep = below > i * kKvPage ? std::min(below - i * kKvPage, kKvPage) : 0;
    if (keep != 0) copy_kv_rows(old * kKvPage, fresh * kKvPage, keep);
    seqs_[slot].kv_end = std::max(seqs_[slot].kv_end, i * kKvPage + keep);
    write_table(slot, i, 1);
  }
  return true;
}

bool TpEngine::take_pages(uint32_t upto) {
  if (!pool_) throw std::logic_error("runtime::TpEngine::take_pages: one sequence has no KV page pool");
  return take_pages_of(cur_, upto, kv_write_from(cur_));
}

bool TpEngine::share_page(uint32_t slot, uint32_t index, uint32_t from_slot) {
  if (!pool_) throw std::logic_error("runtime::TpEngine::share_page: one sequence has no KV page pool");
  if (from_slot == slot || pool_->pages_of(slot).size() != index || pool_->pages_of(from_slot).size() <= index)
    return false;
  pool_->share(slot, index, from_slot);
  write_table(slot, index, 1);
  return true;
}

void TpEngine::need_pages(uint32_t slot, uint32_t from, uint32_t upto, const char* what) {
  if (!pool_ || take_pages_of(slot, upto, from)) return;
  throw std::runtime_error(std::string("runtime::TpEngine::") + what + ": the KV pool has no free page for slot " +
                           std::to_string(slot) + "'s positions up to " + std::to_string(upto) + " (" +
                           std::to_string(pool_->pages_total()) + " pages, " + std::to_string(pool_->pages_free()) +
                           " free) - nothing was written");
}

// a card's tap verify lists at M = 1..max_k + 1, each captured twice where table switches its
// attention by depth (Engine::capture_verify's rule; a forced kind or a profiled width keeps one list per M).
void TpEngine::capture_tap_lists(uint32_t card, Seq& s, const CaptureOptions& opt) {
  Card& c = cd(card);
  SlotCard& x = s.card[card];
  x.verifies.clear();
  x.verify_deep.clear();
  x.verify_deep_from.clear();
  const model::ModelDesc& d = *c.model.desc;
  x.wide.reset();
  for (uint32_t M = 1; M <= std::min(drafter_->card(card).max_k(), TapVerifyDims::kSlots - 1) + 1; ++M) {
    const uint32_t from = opt.force_attn == VerifyAttnForce::Auto && opt.profile == nullptr && !x.bind.pages &&
                                  !c.link.deterministic
                              ? verify_attn_deep_from(M, kv_ == KvCache::Int8, d.fa_q_heads, d.fa_kv_heads)
                              : kDpasNever;
    x.verifies.push_back(build_tp_verify_taps(c.ctx, c.model, c.buffers, x.tv, c.link, M, opt, x.bind));
    x.verify_deep.push_back(from != kDpasNever ? std::make_unique<CapturedStep>(build_tp_verify_taps(
                                                     c.ctx, c.model, c.buffers, x.tv, c.link, M,
                                                     attn_forced(VerifyAttnForce::Dpas), x.bind))
                                               : nullptr);
    x.verify_deep_from.push_back(from);
  }
  // a block of 16's tap list at 16 rows (verify(k) at k 8..15)
  if (wide_taps_)
    x.wide.emplace(build_tp_verify_taps(c.ctx, c.model, c.buffers, x.tv, c.link_w, DecodeScratchDims::kWideM, opt,
                                        x.bind));
}

void TpEngine::recapture_verify(const std::array<CaptureOptions, model::kTpSize>& opt) {
  if (!drafter_) throw std::runtime_error("runtime::TpEngine::recapture_verify: built for the drafter's lists only");
  flush_projection();
  side_.both([&](uint32_t r) { capture_tap_lists(r, seqs_[0], opt[r]); });
}

// a slot's MTP lists on a card - the draft lists i = 0..kMaxDraft - 1 and the verify lists at M = 1..kSlots, each M
// captured twice where table switches its attention by depth (Engine::capture_verify).
void TpEngine::capture_mtp_lists(uint32_t card, Seq& s) {
  Card& c = cd(card);
  SlotCard& x = s.card[card];
  for (uint32_t i = 0; i < kMaxDraft; ++i)
    x.drafts.push_back(build_tp_draft(c.ctx, c.model, c.buffers, *c.mtp, c.link, i, false, x.bind));
  for (uint32_t i = 0; i < kMaxDraft; ++i)   // the same with the card's half of the draft probability
    x.draft_probs.push_back(build_tp_draft(c.ctx, c.model, c.buffers, *c.mtp, c.link, i, true, x.bind));
  const model::ModelDesc& d = *c.model.desc;
  for (uint32_t M = 1; M <= MtpBuffers::kSlots; ++M) {
    x.verifies.push_back(build_tp_verify(c.ctx, c.model, c.buffers, *c.mtp, c.link, M, {}, x.bind));
    const uint32_t from = x.bind.pages || c.link.deterministic
                              ? kDpasNever
                              : verify_attn_deep_from(M, kv_ == KvCache::Int8, d.fa_q_heads, d.fa_kv_heads);
    x.verify_deep.push_back(from != kDpasNever ? std::make_unique<CapturedStep>(build_tp_verify(
                                                     c.ctx, c.model, c.buffers, *c.mtp, c.link, M,
                                                     attn_forced(VerifyAttnForce::Dpas), x.bind))
                                               : nullptr);
    x.verify_deep_from.push_back(from);
  }
}

TpEngine::~TpEngine() {
  try {
    draft_end();
  } catch (...) {
  }
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    try {
      if (cards_[r]) settle(r);
    } catch (...) {
    }
  }
}

bool TpEngine::settle(uint32_t card) {
  if (!pending_[card]) return true;
  if (cd(card).fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull)) pending_[card] = false;
  return !pending_[card];
}

void TpEngine::reset() {
  draft_end();
  // A failed step may have left a list running (a wait up to its spin bound), a failed prompt pass its chunks: they
  // finish before their buffers move.
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!settle(r))
      throw std::runtime_error("runtime::TpEngine::reset: card " + std::to_string(r) + "'s last step is still running "
                               "after " + std::to_string(opt_.timeout_ms) + " ms");
  if (pf_ && !pf_settle_(pf_.get(), uint64_t(opt_.timeout_ms) * 1000000ull))
    throw std::runtime_error("runtime::TpEngine::reset: a failed prompt pass is still running");
  if (cur_ < lost_.size()) lost_[cur_] = false;
  if (slots() > 1) {   // the selected slot (zero_slot) and the crossing's buffers on both cards
    if (broken_) restart_crossings();
    flush_projection();   // another slot's deferred projection lands first
    pending_tail_ = {};
    for (uint32_t r = 0; r < model::kTpSize; ++r) cd(r).zero(false);
    zero_slot();
    broken_ = false;
    drop_ = -1;
    seq().verify_k = kNoVerify;
    seq().draft_ids.clear();
    return;
  }
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    cd(r).persist.zero(cd(r).imm);
    cd(r).zero();   // the crossing and the drafter's slots
    // after zero(): slot 0's Control is the card's host copy, which zero() clears
    sc(r).ctl->rope_shift = media() ? media()->shift : 0;   // the request's images outlive a reset
    if (cd(r).mtp) cd(r).mtp->zero(cd(r).imm);   // the head's KV, slots, hidden rows and Control
    if (drafter_) drafter_->card(r).reset(cd(r).imm);   // a cold drafter half
  }
  pending_projection_ = {};
  projection_slots_ = 0;
  pending_tail_ = {};
  broken_ = false;
  drop_ = -1;
  seq().verify_k = kNoVerify;
  seq().draft_ids.clear();
}

void TpEngine::mark_lost(uint32_t slot) {
  if (lost_.size() < slots()) lost_.resize(slots(), false);
  lost_[slot] = true;
}

void TpEngine::need_state(uint32_t slot) const {
  if (slot < lost_.size() && lost_[slot])
    throw std::runtime_error("tensor parallel: a call of this request failed or its prompt pass stopped part way; its "
                             "state is not valid - reset() first");
}

// The running call's requests lose their state: those it named, else the selected one, and those whose projection
// was at the front of its submission.
void TpEngine::lose_call() {
  if (call_slots_.empty()) mark_lost(cur_);
  for (const uint32_t s : call_slots_) mark_lost(s);
  for (uint32_t q = 0; q < slots(); ++q)
    if ((front_slots_ >> q) & 1u) mark_lost(q);
  front_slots_ = 0;
}

// After a failed call: every list that still runs has ended, and the crossings start from zero on both cards.
void TpEngine::restart_crossings() {
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!settle(r))
      throw std::runtime_error("tensor parallel: card " + std::to_string(r) + "'s failed step is still running after " +
                               std::to_string(opt_.timeout_ms) + " ms");
  if (pf_ && !pf_settle_(pf_.get(), uint64_t(opt_.timeout_ms) * 1000000ull))
    throw std::runtime_error("tensor parallel: a failed prompt pass is still running");
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    cd(r).zero(slots() == 1);   // one slot: its Control is the card's host copy, cleared here
    if (slots() == 1) sc(r).ctl->rope_shift = media() ? media()->shift : 0;   // the request's images stay
  }
  broken_ = false;
  drop_ = -1;
}

void TpEngine::fail(const std::string& what) {
  broken_ = true;
  lose_call();
  throw std::runtime_error("tensor parallel: " + what + ". The call's requests have no valid state; reset() each before "
                           "its next step");
}

void TpEngine::step_once() {
  draft_end();
  need_state(cur_);
  common::round_verify();
  const size_t pos = sc(0).ctl->pos, n = sc(0).ctl->n_active;
  if (pos + n > size_t(max_len()))
    throw std::runtime_error("runtime::TpEngine: pos " + std::to_string(pos) + " + n_active " + std::to_string(n) +
                             " exceeds max_len " + std::to_string(max_len()) +
                             " - the KV cache and the RoPE table stop there. Start a new session with reset().");
  need_pages(cur_, uint32_t(pos), uint32_t(pos + n), "step");
  flush_gdn(cur_);   // the plain list reads the slot's state
  run_lists({&sc(0).plain->list, &sc(1).plain->list}, true, "step", {sc(0).ctl, sc(1).ctl});
}

void TpEngine::run_lists(const std::array<l0::CmdList*, model::kTpSize>& lists, bool crossings, const char* what,
                         const std::array<Control*, model::kTpSize>& heads, const Front& front) {
  if (held_.on_cards()) draft_end();
  const std::array<l0::CmdList*, model::kTpSize> behind = std::exchange(behind_, {});
  if (broken_) {   // another request's failed call
    try {
      restart_crossings();
    } catch (...) {   // its lists still run: what was taken for the front of this submission is gone
      lose_call();
      throw;
    }
  }
  const int drop = drop_;
  drop_ = -1;
  // the deferred projection / the drafter's tails first, one submit a card; card 1's on side_ beside card 0's
  const auto submit = [&](uint32_t r) {
    std::inplace_vector<ze_command_list_handle_t, Front::value_type::capacity() + 2> h;
    for (l0::CmdList* l : front[r]) h.push_back(l->handle());
    h.push_back(lists[r]->handle());
    if (behind[r]) h.push_back(behind[r]->handle());
    cd(r).run(h);
  };
  // both joined before either error is thrown (the side's task reads this frame's references), each card that took its
  // list marked: reset() waits for it
  std::exception_ptr err;
  if (drop != 1) side_.start([&] { submit(1); });
  try {
    if (drop != 0) {
      submit(0);
      pending_[0] = true;
    }
  } catch (...) {
    err = std::current_exception();
  }
  try {
    if (drop != 1) {
      side_.join();
      pending_[1] = true;
    }
  } catch (...) {
    if (!err) err = std::current_exception();
  }
  if (err) {   // one card's list without the other's: the crossings are out of step
    broken_ = true;
    lose_call();
    std::rethrow_exception(err);
  }
  std::exception_ptr held;   // thrown once this call has ended
  if (held_.at == HeldDraft::At::Asked && !held_.most.empty()) {
    try {
      if (drop < 0) submit_behind();
      else held_.at = HeldDraft::At::None;
    } catch (...) {
      held = std::current_exception();
    }
  }
  const std::string dropped =
      drop >= 0 ? " [card " + std::to_string(drop) + "'s list was not submitted: drop_next()]" : std::string();
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!settle(r))
      fail("card " + std::to_string(r) + "'s " + what + " did not finish within " + std::to_string(opt_.timeout_ms) +
           " ms" + dropped);
  if (!crossings) {
    if (drop >= 0) fail("card " + std::to_string(drop) + "'s " + what + " list was not submitted (drop_next())");
    front_slots_ = 0;
    return;
  }
  if (drop < 0) front_slots_ = 0;   // both cards ran their projections, which cross nothing
  check_crossings(dropped);
  if (drop >= 0) fail("card " + std::to_string(drop) + "'s list was not submitted (drop_next()) but no wait failed");
  if (heads[0]) merge(*heads[0], *heads[1], heads[0]->n_active);
  if (held) std::rethrow_exception(held);
}

void TpEngine::check_crossings(const std::string& dropped) {
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    const uint32_t* w = cd(r).state_host.as<uint32_t>();
    if (w[tp::kStatus] != tp::kOk)
      fail("card " + std::to_string(r) + "'s wait for card " + std::to_string(1 - r) + "'s part " +
           status_name(w[tp::kStatus]) + ": call " + std::to_string(w[tp::kWant]) + ", chunk " +
           std::to_string(w[tp::kChunk]) + ", flag " + std::to_string(w[tp::kFlag]) + ", trailer " +
           std::to_string(w[tp::kStamp]) + "; " + std::to_string(w[tp::kFailed]) + " failed chunk(s)" +
           (w[tp::kLate] == 0u    ? std::string()
            : w[tp::kLate] == ~0u ? std::string("; the trailer never arrived")
                                  : "; the trailer arrived " + std::to_string(w[tp::kLate] - 1u) + " loads later") +
           dropped);
  }
}

// what rides at the front of the next submit - each card's deferred projection, and (`tails`) the
// drafter's pending tails - taken, so a failed submit does not replay them.
void TpEngine::stage_rows() {
  if (rows_commits_.empty()) return;
  if (held_.on_cards()) draft_end();   // the projection's table is one
  for (const std::array<l0::CmdList*, model::kTpSize>& lists : drafter_->rows_projection(rows_commits_))
    for (uint32_t r = 0; r < model::kTpSize; ++r) pending_projection_[r].push_back(lists[r]);
  rows_commits_.clear();
}

TpEngine::Front TpEngine::take_front(bool tails) {
  stage_rows();
  Front f;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    if (kept_[r] && !kept_[r]->moves().empty()) {   // the kept paths first: the projections read the taps they move
      kept_[r]->moves().fill();
      f[r].push_back(&kept_[r]->moves().list());
    }
    for (l0::CmdList* l : pending_projection_[r]) f[r].push_back(l);
    if (tails && pending_tail_[r]) f[r].push_back(pending_tail_[r]);
  }
  pending_projection_ = {};
  front_slots_ = std::exchange(projection_slots_, 0);
  if (tails) pending_tail_ = {};
  return f;
}

void TpEngine::flush_projection() {
  const common::RoundCommit commit_part;
  if (held_.on_cards()) draft_end();
  stage_rows();
  if (pending_projection_[0].empty() && pending_projection_[1].empty()) return;
  std::vector<uint32_t> of;
  for (uint32_t q = 0; q < slots(); ++q)
    if ((projection_slots_ >> q) & 1u) of.push_back(q);
  const CallOf call(call_slots_, std::move(of));
  // every committed slot's projection in one submit a card: the last its list, the others in front of it
  std::array<l0::CmdList*, model::kTpSize> lists{};
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    lists[r] = pending_projection_[r].back();
    pending_projection_[r].pop_back();
  }
  run_lists(lists, false, "drafter projection", {}, take_front(false));
}

void TpEngine::run_aux(const std::array<l0::CmdList*, model::kTpSize>& lists, const char* what) {
  run_lists(lists, true, what, {}, take_front(false));
}

const dflash::DFlashDraftOut& TpEngine::draft_tap(uint32_t k, float temperature, uint64_t seed) {
  if (!drafter_) throw std::runtime_error("runtime::TpEngine::draft_tap: no drafter (built without --spec dflash)");
  draft_end();
  need_state(cur_);
  if (k == 0 || k > max_verify_k())
    throw std::runtime_error("runtime::TpEngine::draft_tap: k " + std::to_string(k) + " is outside [1, " +
                             std::to_string(max_verify_k()) + "] at pos " + std::to_string(pos()));
  if (pending_tail_[0] || pending_tail_[1])
    throw std::logic_error("runtime::TpEngine::draft_tap: the last block's drafts were never verified");
  if (drafter_->card(0).wide_block())   // a block of 16 reads its anchor from wide_cur[0]
    for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->wide_cur[0] = sc(r).ctl->cur_token[0];
  run_aux(drafter_->draft_lists(k, temperature, seed), "draft list");
  pending_tail_ = drafter_->merge();
  return drafter_->readback();
}

const TpLink& TpEngine::link(uint32_t card, bool wide) const {
  if (wide && !wide_ && !wide_taps_)
    throw std::logic_error("runtime::TpEngine::link: no 16- / 32-row lists (their landing)");
  return wide ? cd(card).link_w : cd(card).link;
}

// The head's merge of a step's `n` rows: argmax.cl's comparator over the two halves' winners, into both Controls.
void TpEngine::merge(Control& a, Control& b, uint32_t n) {
  if (a.pos != b.pos || a.n_active != b.n_active)
    fail("the two Controls disagree after the step (pos " + std::to_string(a.pos) + " / " + std::to_string(b.pos) + ")");
  for (uint32_t m = 0; m < n; ++m) {
    float va, vb;
    std::memcpy(&va, &a.out_value[m], 4);
    std::memcpy(&vb, &b.out_value[m], 4);
    const uint32_t ia = a.out_token[m], ib = b.out_token[m];
    const bool b_wins = (vb > va) || (vb == va && ib < ia);
    a.out_token[m] = b.out_token[m] = b_wins ? ib : ia;
  }
  if (n != 0) a.cur_token[0] = b.cur_token[0] = a.out_token[n - 1];
}

void TpEngine::set_token(uint32_t id) {
  if (id >= model::Qwen35::kVocab)
    throw std::runtime_error("runtime::TpEngine::set_token: id " + std::to_string(id) + " is outside the vocabulary");
  sc(0).ctl->cur_token[0] = id;
  sc(1).ctl->cur_token[0] = id;
}

uint32_t TpEngine::pending() const { return sc(0).ctl->cur_token[0]; }

void TpEngine::set_media(std::shared_ptr<const PromptMedia> m) {
  if (m && !cd(0).model.mrope)
    throw std::logic_error("runtime::TpEngine::set_media: the engine was built without a vision tower "
                           "(loader::LoadedModel::mrope): its attention writers take no image positions");
  if (m) qwen4exp::check_media(*m, cd(0).model.desc->hidden);
  seq().media = std::move(m);
  for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->rope_shift = media() ? media()->shift : 0;
}

void TpEngine::ingest(const std::vector<uint32_t>& ids) {
  if (!qwen4exp::media_decodable(media(), sc(0).ctl->pos, sc(0).ctl->pos + uint32_t(ids.size()),
                                 cd(0).model.desc->hidden))
    throw std::logic_error("runtime::TpEngine::ingest: this request's image tokens go through prefill()");
  flush_projection();
  for (uint32_t id : ids) {
    for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->n_active = 1;
    set_token(id);
    if (mtp_ || drafter_)
      mtp_step1();
    else
      step_once();
  }
}

std::vector<uint32_t> TpEngine::generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = sc(0).ctl->cur_token[0];   // == card 1's after the merge
    const Clock::time_point f0 = Clock::now();
    if (mtp_ || drafter_)
      mtp_step1();
    else
      step_once();
    fence_ms += ms_since(f0);
    out.push_back(id);
    if (on_token) (*on_token)(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_fence_ms_ = fence_ms;
  last_tok_per_s_ = (n != 0 && last_gen_ms_ > 0.0) ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

uint32_t TpEngine::pos() const { return sc(0).ctl->pos; }
const CapturedStep& TpEngine::step(uint32_t card) const { return *sc(card).plain; }
DecodeBuffers& TpEngine::buffers(uint32_t card) { return cd(card).buffers; }
const Control& TpEngine::control(uint32_t card) const { return *sc(card).ctl; }
const loader::LoadedModel& TpEngine::model(uint32_t card) const { return cd(card).model; }
l0::Context& TpEngine::context(uint32_t card) const { return cd(card).ctx; }

// --- host layouts of one card ----------------------------------------------------------------------------

namespace {
size_t hid_bytes(const model::ModelDesc& d) { return size_t(d.hidden) * 2; }
}  // namespace

size_t TpEngine::state_bytes() const {
  size_t t = 0;
  for (uint32_t r = 0; r < model::kTpSize; ++r) t += cd(r).persist.gdn_state.size() + cd(r).persist.conv_ring.size();
  // the head's h_{pos-1}; the drafter's ring, one card's layout
  return t + (mtp_ ? hid_bytes(*cd(0).model.desc) : 0) + (drafter_ ? drafter_->ring_bytes() : 0);
}

size_t TpEngine::kv_bytes(uint32_t n_pos) const {
  // with MTP the head's layer, at its own kv heads (the head is whole on each card).
  const size_t head = mtp_ ? 2 * cd(0).mtp->kv_lay.pos_bytes() * size_t(n_pos) : 0;
  return model::kTpSize * 2 * cd(0).persist.kv_lay.pos_bytes() * size_t(cd(0).model.desc->fa_layers) * n_pos + head;
}

namespace {
// `rows` rows of `width` bytes from src (rows `src_pitch` apart) to dst (rows `dst_pitch` apart), appended to `l`:
// below kCopyRowsReach into a device allocation.
void copy_rows(l0::CmdList& l, void* dst, size_t dst_pitch, const void* src, size_t src_pitch, size_t width,
               size_t rows) {
  const ze_copy_region_t region{0, 0, 0, uint32_t(width), uint32_t(rows), 0};   // depth 0: a 2D copy
  ZE_CHECK(zeCommandListAppendMemoryCopyRegion(l.handle(), dst, &region, uint32_t(dst_pitch), 0, src, &region,
                                               uint32_t(src_pitch), 0, nullptr, 0, nullptr));
}
}  // namespace

l0::CmdList& TpEngine::snap_copy(uint32_t card) const {
  if (snap_copy_.empty())
    for (uint32_t r = 0; r < model::kTpSize; ++r) snap_copy_.push_back(l0::CmdList::immediate_copy(cd(r).ctx));
  return snap_copy_[card];
}

l0::CmdList& TpEngine::snap_rows(uint32_t card) const {
  if (snap_rows_.empty())
    for (uint32_t r = 0; r < model::kTpSize; ++r) snap_rows_.push_back(l0::CmdList::immediate_copy(cd(r).ctx));
  return snap_rows_[card];
}

void TpEngine::snap_beside_wait() const {
  for (l0::CmdList& l : snap_copy_) l.host_synchronize();
  for (l0::CmdList& l : snap_rows_) l.host_synchronize();
}

void TpEngine::snap_state_wait() const {
  if (mtp_) return snap_beside_wait();   // the next call rewrites the head's last K/V row
  for (l0::CmdList& l : snap_copy_) l.host_synchronize();
}

bool TpEngine::snap_beside_done() const {
  const auto done = [](l0::CmdList& l) { return l.host_synchronize(0); };
  return std::ranges::all_of(snap_copy_, done) && std::ranges::all_of(snap_rows_, done);
}

// The one-card layout (tp::gather_state's): each layer's GDN heads and each conv row's q / k / v parts are card 0's
// then card 1's, then the head's hidden row (the same bytes on both cards).
std::vector<TpEngine::HostRows> TpEngine::state_rows(bool load) const {
  const model::ModelDesc& d = *cd(0).model.desc;
  constexpr size_t kD = model::Qwen35::kGdnHeadDim;
  const size_t card_layer = size_t(d.gdn_v_heads) * kD * kD * 4;
  const size_t kq = size_t(d.gdn_k_heads) * kD * 2, v = size_t(d.gdn_v_heads) * kD * 2;   // bytes, bf16
  const size_t card_row = 2 * kq + v, rows = size_t(d.gdn_layers) * PersistentDims::kConvRing;
  const size_t conv = model::kTpSize * d.gdn_layers * card_layer;
  std::vector<HostRows> out;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    // saved from the LIVE GDN slot (after a commit it may be one of the head's speculative slots, Engine's rule),
    // loaded into slot 0
    uint8_t* gdn = load ? sc(r).state0 : live_gdn(r);
    for (uint32_t layer = 0; layer < d.gdn_layers; ++layer)
      out.push_back({r, gdn + layer * card_layer, (2 * size_t(layer) + r) * card_layer, card_layer});
    for (const auto& [off, bytes] : {std::pair<size_t, size_t>{0, kq}, {kq, kq}, {2 * kq, v}})
      out.push_back({r, sc(r).ring + off, conv + 2 * off + r * bytes, bytes, rows, card_row, 2 * card_row});
    if (mtp_ && (load || r == 0)) out.push_back({r, sc(r).hh, state_bytes() - hid_bytes(d), hid_bytes(d)});
  }
  return out;
}

// state_rows' places of one layer.
std::vector<TpEngine::HostRows> TpEngine::layer_rows(uint32_t r, uint32_t gdn, uint8_t* state, uint8_t* ring) const {
  const model::ModelDesc& d = *cd(0).model.desc;
  constexpr size_t kD = model::Qwen35::kGdnHeadDim, kRing = PersistentDims::kConvRing;
  const size_t layer = size_t(d.gdn_v_heads) * kD * kD * 4;
  const size_t kq = size_t(d.gdn_k_heads) * kD * 2, v = size_t(d.gdn_v_heads) * kD * 2, row = 2 * kq + v;
  const size_t at = model::kTpSize * d.gdn_layers * layer + gdn * kRing * 2 * row;
  std::vector<HostRows> out{{r, state + gdn * layer, (2 * size_t(gdn) + r) * layer, layer}};
  for (const auto& [off, bytes] : {std::pair<size_t, size_t>{0, kq}, {kq, kq}, {2 * kq, v}})
    out.push_back({r, ring + gdn * kRing * row + off, at + 2 * off + r * bytes, bytes, kRing, row, 2 * row});
  return out;
}

void TpEngine::snap_view(bool on) {
  if (on && !seq().snapped)
    throw std::logic_error("runtime::TpEngine::snap_view: the last pass had no snapshot point inside the slot's run");
  seq().snap_view = on;
}

uint8_t* TpEngine::snap_image() {
  if (std::exchange(image_saving_, false))
    for (l0::CmdList& l : snap_rows_) l.host_synchronize();
  std::unique_ptr<l0::Mem>& m = seq().snap_sh;
  if (!m) m = std::make_unique<l0::Mem>(cd(0).ctx, l0::MemKind::Host, state_bytes());
  return m->as<uint8_t>();
}

// Straight from each card by 2D copies on its copy engine, both cards at once: no pageable staging and no gather on the
// host. The point inside the last pass (snap_view): its image, already in that layout, half by each card's copy engine.
void TpEngine::save_state(void* host) const {
  need_state(cur_);
  if (seq().snap_view) {
    const uint8_t* const image = seq().snap_sh->as<uint8_t>();
    if (!snap_beside_) return void(std::memcpy(host, image, state_bytes()));
    const size_t half = state_bytes() / 2 & ~size_t(63);
    snap_rows(0).copy(host, image, half);
    snap_rows(1).copy(static_cast<uint8_t*>(host) + half, image + half, state_bytes() - half);
    image_saving_ = true;
    return;
  }
  const_cast<TpEngine*>(this)->flush_projection();   // the logical session is unchanged (Engine::save_state's rule)
  const_cast<TpEngine*>(this)->flush_gdn(cur_);      // the pending delta-net rows into the state saved
  auto* h = static_cast<uint8_t*>(host);
  copy_out(state_rows(false), h, /*kv=*/false);
  if (drafter_) drafter_->save_ring({&snap_copy(0), &snap_copy(1)}, h + state_bytes() - drafter_->ring_bytes());
  if (!snap_beside_) snap_beside_wait();
}

void TpEngine::copy_out(const std::vector<HostRows>& rows, uint8_t* host, bool kv) const {
  for (const HostRows& p : rows) {
    l0::CmdList& l = kv ? snap_rows(p.card) : snap_copy(p.card);
    if (p.rows == 1) {
      l.copy(host + p.at, p.dev, p.width);
    } else if (!p.far) {
      copy_rows(l, host + p.at, p.host_pitch, p.dev, p.dev_pitch, p.width, p.rows);
    } else {   // past 4 GiB (a page pool of several requests, 645,120 positions at --max-num-seqs 4): a plain copy each
               // into the card's own small allocation, the 2D copies start there
      void* via = cd(p.card).far_rows->ptr();
      const size_t most = kFarRowsBytes / p.width;
      for (size_t i = 0; i < p.rows; i += most) {
        const size_t n = std::min(most, p.rows - i);
        l.copy(via, p.dev + i * p.width, n * p.width);
        copy_rows(l, host + p.at + i * p.host_pitch, p.host_pitch, via, p.width, p.width, n);
      }
    }
  }
}

// Both cards' copy engines read the host's rows where they lie; the caller waits for them (snap_beside_wait).
void TpEngine::copy_in(const std::vector<HostRows>& rows, const uint8_t* host) {
  for (const HostRows& p : rows) {
    // the rows past 4 GiB behind those a save still copies: both pass through far_rows
    l0::CmdList& l = p.far ? snap_rows(p.card) : snap_copy(p.card);
    if (p.rows == 1) {
      l.copy(p.dev, host + p.at, p.width);
    } else if (!p.far) {
      copy_rows(l, p.dev, p.dev_pitch, host + p.at, p.host_pitch, p.width, p.rows);
    } else {   // past 4 GiB: the 2D copies end in the card's own small allocation, a plain copy each takes them on
      void* via = cd(p.card).far_rows->ptr();
      const size_t most = kFarRowsBytes / p.width;
      for (size_t i = 0; i < p.rows; i += most) {
        const size_t n = std::min(most, p.rows - i);
        copy_rows(l, via, p.width, host + p.at + i * p.host_pitch, p.host_pitch, p.width, n);
        l.copy(p.dev + i * p.width, via, n * p.width);
      }
    }
  }
}

void TpEngine::load_state(const void* host, uint32_t pos) {
  if (pos > max_len())
    throw std::runtime_error("runtime::TpEngine::load_state: pos " + std::to_string(pos) + " exceeds max_len " +
                             std::to_string(max_len()));
  draft_end();
  // A restore replaces the whole session, so it clears a failed crossing as reset() does (the crossings' buffers,
  // counters and state words zeroed after both cards settle) - the prefix cache's hit path calls no reset() first, and
  // without this every later request on the engine would fail.
  if (broken_) restart_crossings();
  const auto* h = static_cast<const uint8_t*>(host);
  if (projection_slots_ & ~(1u << cur_)) flush_projection();   // the other slots' land first
  pending_projection_ = {};   // a restore discards a deferred projection (Engine's rule)
  std::erase_if(rows_commits_, [&](const TapDrafter::RowsCommit& c) { return c.slot == cur_; });
  for (auto& k : kept_)
    if (k) k->moves().drop(cur_);
  projection_slots_ = 0;
  pending_tail_ = {};
  copy_in(state_rows(true), h);
  if (drafter_) drafter_->load_ring({&snap_copy(0), &snap_copy(1)}, h + state_bytes() - drafter_->ring_bytes());
  snap_beside_wait();
  Seq& s = seq();
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    SlotCard& x = sc(r);
    if (mtp_ || drafter_) x.ctl->gdn_live = 0;   // the state went into state 0
    x.ctl->gdn_pend = 0;   // no committed rows over a loaded state
    s.kv_end = std::max(s.kv_end, x.ctl->pos + DecodeScratchDims::kDeepM);   // the rows written up to here stay written
    x.ctl->pos = pos;
    x.ctl->n_active = 0;
  }
  s.verify_k = kNoVerify;
  if (cur_ < lost_.size()) lost_[cur_] = false;   // the restore replaced the request's state
}

namespace {
// One card's KV runs of positions [begin, end) in Engine::save_kv's per-card layout (at its own heads): per tensor
// every layer's rows, then (int8) every layer's scales. `head`: the MTP head's one layer the same way.
struct KvRun {
  uint8_t* dev;
  size_t bytes;
  size_t end;   // in its allocation, dev's offset plus bytes
};
// `rows`: the positions' cache rows as (first row, rows) runs in position order (TpEngine::kv_rows).
std::vector<KvRun> card_kv_runs(const l0::Mem& k, const l0::Mem& v, const KvLayout& L,
                                const std::vector<std::pair<uint32_t, uint32_t>>& rows) {
  std::vector<KvRun> runs;
  for (const l0::Mem* t : {&k, &v}) {
    for (uint32_t l = 0; l < L.layers; ++l)
      for (const auto& [row, n] : rows)
        runs.push_back({t->as<uint8_t>() + L.rows_offset(l) + size_t(row) * L.row_bytes(), n * L.row_bytes(),
                        L.rows_offset(l) + size_t(row + n) * L.row_bytes()});
    if (L.form == KvCache::Int8)
      for (uint32_t l = 0; l < L.layers; ++l)
        for (const auto& [row, n] : rows)
          runs.push_back({t->as<uint8_t>() + L.scales_offset(l) + size_t(row) * L.scale_row_bytes(),
                          n * L.scale_row_bytes(), L.scales_offset(l) + size_t(row + n) * L.scale_row_bytes()});
  }
  return runs;
}
}  // namespace

// The selected slot's positions [begin, end) as cache rows - (first row, rows) runs in position order, consecutive pages
// merged (Engine::kv_rows): one run of the contiguous KV with one slot.
TpEngine::Rows TpEngine::kv_rows(uint32_t begin, uint32_t end) const {
  Rows runs;
  const Seq& s = seq();
  if (pages_.empty()) {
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

// The one-card layout (tp::gather_kv's, with MTP tp::splice_head_kv's): every row (and int8 scale row) of a position is
// card 0's kv heads then card 1's, so card r's run of `unit`-byte rows at offset `at` of its own save_kv layout lies at
// 2 x at + r x unit of the gathered tensors.
std::vector<TpEngine::HostRows> TpEngine::kv_host_rows(uint32_t begin, uint32_t end, bool load) const {
  const Rows at_rows = kv_rows(begin, end);
  const uint32_t n = end - begin;
  const model::ModelDesc& d = *cd(0).model.desc;
  const KvLayout& lay = cd(0).persist.kv_lay;
  const size_t rows = size_t(lay.layers) * n * lay.row_bytes();   // one tensor's rows on one card
  const size_t tensor = rows + size_t(lay.layers) * n * (lay.form == KvCache::Int8 ? lay.scale_row_bytes() : 0);
  // with MTP each gathered tensor is followed by the head's layer, rows after rows and scales after scales
  tp::KvSplit ks{};
  if (mtp_) ks = tp::kv_split(d.fa_layers, model::kTpSize * d.fa_kv_heads, cd(0).mtp->kv_lay.kv_heads, kv_, n);
  const size_t host_tensor = 2 * tensor + ks.head_tensor();
  std::vector<HostRows> out;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    const PersistentBuffers& p = cd(r).persist;
    size_t at = 0;   // in the card's own layout
    for (const KvRun& run : card_kv_runs(p.kv_k, p.kv_v, p.kv_lay, at_rows)) {
      const size_t t = at / tensor, in = at % tensor;
      const size_t unit = in < rows ? p.kv_lay.row_bytes() : p.kv_lay.scale_row_bytes();
      out.push_back({r, run.dev, t * host_tensor + 2 * in + (in < rows ? 0 : ks.rows_head) + r * unit, unit,
                     run.bytes / unit, unit, 2 * unit, run.end > kCopyRowsReach});
      at += run.bytes;
    }
    if (!mtp_ || (!load && r != 0)) continue;
    const MtpBuffers& m = *cd(r).mtp;   // the head's layer, whole on each card: saved from card 0
    at = 0;
    for (const KvRun& run : card_kv_runs(m.kv_k, m.kv_v, m.kv_lay, at_rows)) {
      const size_t t = at / ks.head_tensor(), in = at % ks.head_tensor();
      out.push_back({r, run.dev, t * host_tensor + 2 * rows + (in < ks.rows_head ? in : ks.scales_main + in),
                     run.bytes});
      at += run.bytes;
    }
  }
  return out;
}

void TpEngine::save_kv(uint32_t begin, uint32_t end, void* host) const {
  const uint32_t held = pool_ ? pages_held(cur_) * kKvPage : max_len();
  if (begin > end || end > held)
    throw std::runtime_error("runtime::TpEngine::save_kv: range [" + std::to_string(begin) + ", " +
                             std::to_string(end) + ") is not within [0, " + std::to_string(held) +
                             ") (the positions the slot holds)");
  if (begin == end) return;
  for (uint32_t c = 0; c < model::kTpSize; ++c) flush_moves(c);
  copy_out(kv_host_rows(begin, end, false), static_cast<uint8_t*>(host), /*kv=*/true);
  if (!snap_beside_) snap_beside_wait();
}

void TpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  if (begin > end || end > max_len())
    throw std::runtime_error("runtime::TpEngine::load_kv: range [" + std::to_string(begin) + ", " +
                             std::to_string(end) + ") is not within [0, max_len " + std::to_string(max_len()) + ")");
  if (begin == end) return;
  need_pages(cur_, begin, end, "load_kv");
  seq().kv_end = std::max(seq().kv_end, end);
  copy_in(kv_host_rows(begin, end, true), static_cast<const uint8_t*>(host));
  snap_beside_wait();
}

// --- MTP ------------------------------------------------------------------------------------------------

void TpEngine::require_mtp(const char* what) const {
  if (!mtp_)
    throw std::runtime_error(std::string("runtime::TpEngine::") + what +
                             ": MTP is off - load both cards with the head (loader::load_tp's mtp, --spec mtp)");
}

void TpEngine::require_spec(const char* what) const {
  if (!mtp_ && !drafter_)
    throw std::runtime_error(std::string("runtime::TpEngine::") + what +
                             ": no proposer - load both cards with the MTP head (--spec mtp) or build the engine with a "
                             "drafter (--spec dflash)");
}

// past 7 only on the 16-row tap list (a block of 16 on one sequence)
uint32_t TpEngine::max_draft() const {
  return mtp_       ? kMaxDraft
         : drafter_ ? std::min(drafter_->card(0).max_k(), wide_taps_ ? DecodeScratchDims::kWideM - 1
                                                                     : TapVerifyDims::kSlots - 1)
                    : 0;
}

uint32_t TpEngine::max_verify_k() const {
  const uint32_t pos = sc(0).ctl->pos;
  // a drafter's verify needs no h_{pos-1}, so pos 0 verifies too (Engine's rule); with a pool no further than the
  // pages the sequence holds and the free ones.
  const uint64_t room = pool_ ? std::min<uint64_t>(max_len(), (uint64_t(pages_held(cur_)) + pages_free()) * kKvPage)
                              : max_len();
  if ((!mtp_ && !drafter_) || (mtp_ && pos == 0) || pos + 1 >= room) return 0;
  const uint32_t k = uint32_t(std::min<uint64_t>(max_draft(), room - pos - 1));
  // a drafter's k 8..15 runs the 16-row list, whose 16 rows must fit
  return k >= DecodeBuffers::kM && pos + DecodeScratchDims::kWideM > room ? DecodeBuffers::kM - 1 : k;
}

const uint32_t* TpEngine::verify_ids() const {
  return seq().verify_m == DecodeScratchDims::kWideM ? sc(0).ctl->wide_out : sc(0).ctl->out_token;
}

void TpEngine::set_draft_input(uint32_t i, uint32_t id) {
  if (i >= std::max(kMaxDraft, max_draft()) || id >= model::Qwen35::kVocab)   // a drafter's 7
    throw std::runtime_error("runtime::TpEngine::set_draft_input: draft " + std::to_string(i) + ", id " +
                             std::to_string(id));
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    if (1 + i < DecodeBuffers::kM) sc(r).ctl->cur_token[1 + i] = id;
    if (wide_taps_) sc(r).ctl->wide_cur[1 + i] = id;   // the 16-row list's ids
  }
}

void TpEngine::draft(uint32_t k, std::optional<std::function_ref<uint32_t(uint32_t)>> pick,
                     std::optional<std::function_ref<bool(uint32_t, float)>> more) {
  require_mtp("draft");
  need_state(cur_);
  Seq& s = seq();
  const uint32_t pos = sc(0).ctl->pos;
  if (k == 0 || k > kMaxDraft || k > max_verify_k())
    throw std::runtime_error("runtime::TpEngine::draft: k " + std::to_string(k) + " is outside [1, max_verify_k() = " +
                             std::to_string(max_verify_k()) + "] at pos " + std::to_string(pos));
  need_pages(cur_, pos - 1, pos + k, "draft");   // the head's rows pos - 1 .. pos + k - 2
  // Engine::draft per card: the chain's first hidden is h_{pos-1} (hh row 0); draft i runs at pos - 1 + i.
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    SlotCard& x = sc(r);
    c.imm.copy(c.mtp->dh.ptr(), x.hh, hid_bytes(*c.model.desc));
    x.hctl->pos = pos - 1;
    x.hctl->n_active = 1;
    x.hctl->cur_token[0] = x.ctl->cur_token[0];
  }
  s.draft_ids.clear();
  for (uint32_t i = 0; i < k; ++i) {
    if (more)
      run_lists({&sc(0).draft_probs[i].list, &sc(1).draft_probs[i].list}, false, "draft list");
    else
      run_lists({&sc(0).drafts[i].list, &sc(1).drafts[i].list}, false, "draft list");
    // The head's merge (the rule over the two vocabulary halves' winners), into both head Controls.
    Control& a = *sc(0).hctl;
    Control& b = *sc(1).hctl;
    float va, vb;
    std::memcpy(&va, &a.out_value[0], 4);
    std::memcpy(&vb, &b.out_value[0], 4);
    uint32_t d = (vb > va) || (vb == va && b.out_token[0] < a.out_token[0]) ? b.out_token[0] : a.out_token[0];
    if (pick) {
      a.out_token[0] = b.out_token[0] = d;   // what the device drafted, for a sampler that reads it
      d = (*pick)(i);
      if (d >= model::Qwen35::kVocab)
        throw std::runtime_error("runtime::TpEngine::draft: picked id " + std::to_string(d) +
                                 " is outside the vocabulary");
    }
    a.out_token[0] = b.out_token[0] = d;
    a.cur_token[0] = b.cur_token[0] = d;   // the next draft list's input
    s.draft_ids.push_back(d);
    for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->cur_token[1 + i] = d;
    if (more) {
      // the two halves' softmax (max, normaliser) merged - the head's probability for the merged winner.
      float ma, sa, mb, sb;
      std::memcpy(&ma, &a.draft_stat[0], 4);
      std::memcpy(&sa, &a.draft_stat[1], 4);
      std::memcpy(&mb, &b.draft_stat[0], 4);
      std::memcpy(&sb, &b.draft_stat[1], 4);
      const float m = std::max(ma, mb);
      if (!(*more)(i, 1.0f / (sa * std::exp(ma - m) + sb * std::exp(mb - m)))) break;
    }
  }
}

bool TpEngine::draft_probs() const { return mtp_ && !sc(0).draft_probs.empty(); }

void TpEngine::verify(uint32_t k) {
  draft_end();
  need_state(cur_);
  common::round_verify();
  run_verify(k, false);
}

void TpEngine::top_behind(uint32_t rows) {
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    c.step_top.drop();
    if (rows_top_ && c.top)
      behind_[r] = c.step_top.list(c.ctx, *c.top, c.buffers.logits.ptr(), c.buffers.logits.size(), rows,
                                   c.buffers.attn_part.ptr(), c.buffers.attn_part.size());
  }
  rows_top_read_ = behind_[0] && behind_[1];
}

void TpEngine::run_verify(uint32_t k, bool behind) {
  require_spec("verify");
  Seq& s = seq();
  const uint32_t pos = sc(0).ctl->pos;
  // a drafter's k 8..15: its 16-row tap list (ids Control::wide_cur, rows past k verify stale drafts, never committed)
  const bool wide = drafter_ && k >= DecodeBuffers::kM;
  const uint32_t rows = wide ? DecodeScratchDims::kWideM : k + 1;
  if (k > max_draft() || (mtp_ && pos == 0) || size_t(pos) + rows > max_len())
    throw std::runtime_error("runtime::TpEngine::verify: k " + std::to_string(k) + " at pos " + std::to_string(pos) +
                             " (max_verify_k() = " + std::to_string(max_verify_k()) + "; k <= " +
                             std::to_string(max_draft()) + ", pos >= 1 with the MTP head, and pos + k + 1 <= max_len " +
                             std::to_string(max_len()) + ")");
  // with the drafter's tails pending, rows 1..k are written on the cards by the tails - checked after.
  const bool tails = pending_tail_[0] != nullptr;
  if (tails != (pending_tail_[1] != nullptr))
    throw std::logic_error("runtime::TpEngine::verify: the drafter's tail is pending on one card only");
  const auto ids = [wide](Control* c) { return wide ? c->wide_cur : c->cur_token; };
  if (wide)
    for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->wide_cur[0] = sc(r).ctl->cur_token[0];
  for (uint32_t r = 0; r <= (tails ? 0 : k); ++r)
    if (ids(sc(0).ctl)[r] >= model::Qwen35::kVocab || ids(sc(1).ctl)[r] != ids(sc(0).ctl)[r])
      throw std::runtime_error("runtime::TpEngine::verify: row " + std::to_string(r) + "'s id " +
                               std::to_string(ids(sc(0).ctl)[r]) +
                               " is outside the vocabulary or differs between the cards");
  need_pages(cur_, kv_write_from(cur_), pos + rows, "verify");   // the rows' KV, before anything is written
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    SlotCard& x = sc(r);
    x.ctl->n_active = rows;
    if (!mtp_) continue;
    // The head's KV fill of the same rows at pos - 1 .. pos + k - 1 (Engine::verify).
    x.hctl->pos = pos - 1;
    x.hctl->n_active = k + 1;
    for (uint32_t m = 0; m <= k; ++m) x.hctl->cur_token[m] = x.ctl->cur_token[m];
  }
  s.verify_pos = pos;
  s.verify_k = k;
  s.verify_m = rows;
  s.from_rows = false;
  // the deep list (DPAS bound) once row 0's keys reach the table's threshold - the same M on both cards.
  std::array<l0::CmdList*, model::kTpSize> lists{};
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    SlotCard& x = sc(r);
    lists[r] = wide                                                  ? &x.wide->list
               : x.verify_deep[k] && pos + 1 >= x.verify_deep_from[k] ? &x.verify_deep[k]->list
                                                                      : &x.verifies[k].list;
  }
  const Front front = take_front(true);
  own_ids_ = nullptr;
  if (behind) {
    own_ids_ = sc(0).ctl->out_token;
    top_behind(rows);
    held_trees_ = false;
    held_own_ = true;
    if (held_.at == HeldDraft::At::Asked) held_.most = {{cur_, 0, rows, pos}};
  } else {   // a row step's candidates: the rows are rewritten
    for (uint32_t r = 0; r < model::kTpSize; ++r) cd(r).step_top.drop();
    rows_top_read_ = false;
  }
  if (wide) {   // its ids in wide_out, values in deep_out[0..15] (tp_argmax_M16): the row lists' merge
    run_lists(lists, true, "verify step", {}, front);
    merge_rows(*sc(0).ctl, *sc(1).ctl, rows, rows);
  } else {
    run_lists(lists, true, "verify step", {sc(0).ctl, sc(1).ctl}, front);
  }
  // the list replayed the committed rows: a second replay must not (gdn_step.cl, DEFERRED)
  for (uint32_t r = 0; r < model::kTpSize; ++r) sc(r).ctl->gdn_pend &= ~0xFFu;
  if (tails)
    for (uint32_t r = 1; r <= k; ++r)
      if (ids(sc(1).ctl)[r] != ids(sc(0).ctl)[r])
        fail("the drafter's tails wrote draft " + std::to_string(r) + " as " + std::to_string(ids(sc(0).ctl)[r]) +
             " on card 0 and " + std::to_string(ids(sc(1).ctl)[r]) + " on card 1");
}

void TpEngine::commit_path(std::span<const uint8_t> path, uint32_t next_token, bool defer_projection) {
  const Seq& s = seq();
  bool chain = true;
  for (uint32_t d = 0; d < path.size(); ++d) chain = chain && path[d] == d;
  if (!chain) {
    if (!kept_[0] || !s.from_rows || s.verify_k == kNoVerify || path[0] != 0 || path.back() > s.verify_k ||
        !std::ranges::is_sorted(path, std::less_equal<>{}))
      throw std::runtime_error("runtime::TpEngine::commit_path: rows of the last verify_rows' tree, the anchor's first");
    if (drafter_ && ((projection_slots_ >> cur_) & 1u)) flush_projection();   // commit()'s first act
    const std::vector<uint32_t> held = pool_ ? pool_->pages_of(cur_) : std::vector<uint32_t>{};
    for (uint32_t r = 0; r < model::kTpSize; ++r) {
      mark_kept(*static_cast<BatchRowTable*>(rows_bind_[r].rows), s.rows_row0, path);
      kept_[r]->add(cur_, path, s.verify_pos, s.rows_row0, ((sc(r).ctl->gdn_pend >> 8) & 1u) ^ 1u, [&](uint32_t p) {
        return pool_ ? held.at(p / kKvPage) * kKvPage + p % kKvPage : p;
      });
    }
  }
  commit(uint32_t(path.size()) - 1, next_token, defer_projection);
}

void TpEngine::commit(uint32_t j, uint32_t next_token, bool defer_projection) {
  need_state(cur_);
  // a slot's projection reads its session's taps and control block: a second commit of the slot lands the first's first
  if (drafter_ && ((projection_slots_ >> cur_) & 1u)) flush_projection();
  Seq& s = seq();
  // a slot of a verify_rows step commits without a proposer too (its plain row, j = 0).
  if (s.verify_k == kNoVerify || (!mtp_ && !drafter_ && slots() == 1)) require_spec("commit");
  if (s.verify_k == kNoVerify || j > s.verify_k)
    throw std::runtime_error("runtime::TpEngine::commit: j " + std::to_string(j) +
                             (s.verify_k == kNoVerify ? " with no verify() pending"
                                                      : " exceeds the last verify's k " + std::to_string(s.verify_k)));
  if (next_token >= model::Qwen35::kVocab)
    throw std::runtime_error("runtime::TpEngine::commit: next_token " + std::to_string(next_token) +
                             " is outside the vocabulary");
  // a row step's rows straight from the row lists' taps, in one rows projection with the other slots' (where built)
  const bool rows = drafter_ && s.from_rows && s.rows_row0 + j + 1 <= drafter_->rows_projection_rows();
  const bool held = drafter_ && !s.from_rows && draft_shut();   // the draft behind its own list holds its projection
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    SlotCard& x = sc(r);
    const size_t row = hid_bytes(*c.model.desc);
    // Engine::commit's rule: a verify and a row step leave their rows pending - rows 0..j are what the next launch
    // replays, in the parity the list wrote (gdn_step.cl, DEFERRED); without pending rows row j's state live.
    if (x.pend)
      x.ctl->gdn_pend = (j + 1) | ((((x.ctl->gdn_pend >> 8) & 1u) ^ 1u) << 8);
    else
      x.ctl->gdn_live = (x.ctl->gdn_live + j) % s.states;
    // row j's hidden: hh row 1 + j after verify(), the row list's saved row r0 + j after verify_rows
    if (mtp_)
      c.imm.copy(x.hh,
                 s.from_rows ? static_cast<const uint8_t*>(rows_bind_[r].saved) + (size_t(s.rows_row0) + j) * row
                             : x.hh + (1 + size_t(j)) * row,
                 row);
    x.ctl->pos = s.verify_pos + j + 1;
    x.ctl->n_active = 1;
    x.ctl->cur_token[0] = next_token;
    // the committed rows' taps (rows 0..j) into each card's half of the ring - before anything rewrites
    // the taps (the next verify), at the front of the next submit when deferred; a row step's rows from the row
    // lists' taps into the slot's session first.
    if (drafter_ && !rows && !held) {
      if (s.from_rows) {
        const size_t row = drafter_->card(r).tap_layers().size() * size_t(c.model.desc->hidden) * 2;
        flush_moves(r);
        c.imm.copy(drafter_->card(r).taps().ptr(), drafter_->rows_taps(r).as<uint8_t>() + s.rows_row0 * row,
                   (size_t(j) + 1) * row);
      }
      pending_projection_[r].push_back(&drafter_->card(r).projection(s.verify_pos, j + 1));
    }
  }
  if (rows) rows_commits_.push_back({cur_, s.rows_row0, j + 1, s.verify_pos});
  if (held) own_commit_ = {cur_, 0, j + 1, s.verify_pos};
  else if (drafter_) projection_slots_ |= 1u << cur_;
  s.verify_k = kNoVerify;
  if (drafter_ && !defer_projection) flush_projection();
}

// --- the next round's draft behind the running row step (runtime/held_draft.h) --------------------------------------
bool TpEngine::draft_behind(const std::vector<TapDrafter::DraftRun>& runs) {
  draft_end();
  if (!drafter_ || !drafter_->batched() || drafter_->rows_projection_rows() == 0 || runs.empty()) return false;
  held_ = {.at = HeldDraft::At::Asked};
  for (const std::vector<uint32_t>& pass : drafter_->passes_of(runs)) {
    std::vector<TapDrafter::DraftRun>& x = held_.passes.emplace_back();
    for (const uint32_t i : pass) x.push_back(runs[i]);
  }
  return true;
}

std::vector<TpTapDrafter::SeqsRun> TpEngine::held_runs(size_t pass, bool at) {
  std::vector<TpTapDrafter::SeqsRun> v;
  const uint32_t keep = cur_;
  for (const TapDrafter::DraftRun& r : held_.passes[pass]) {
    select(r.slot);
    v.push_back({r.slot, r.k, at ? pos() : 0, at ? pending() : 0, r.temperature, r.seed});
  }
  select(keep);
  return v;
}

void TpEngine::submit_behind() {
  held_.at = HeldDraft::At::None;
  for (const TapDrafter::RowsCommit& c : held_.most)
    if (!held_own_ && c.row0 + c.n > drafter_->rows_projection_rows()) return;
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&cd(0).ctx, &cd(1).ctx});
  std::array<std::vector<ze_command_list_handle_t>, 2> lists;
  const auto add = [&](const std::array<l0::CmdList*, 2>& l) {
    for (uint32_t r = 0; r < model::kTpSize; ++r) lists[r].push_back(l[r]->handle());
  };
  for (uint32_t r = 0; r < model::kTpSize; ++r) lists[r].push_back(gate_->list(r));
  if (slots() == 1) add({&cd(0).held_in, &cd(1).held_in});   // its draft lists read the Control, not a row table
  if (held_trees_) add({&kept_[0]->moves().list(), &kept_[1]->moves().list()});   // before the projections read their taps
  own_commit_ = {};
  const auto project = [&](const std::vector<TapDrafter::RowsCommit>& kept) {
    if (held_own_) own_projection(kept.empty() ? TapDrafter::RowsCommit{held_.most[0].slot, 0, 0, 0} : kept[0]);
    else drafter_->rows_projection_fill(held_.most, kept);
  };
  if (held_own_) add(own_projection({held_.most[0].slot, 0, 0, 0}));
  else for (const std::array<l0::CmdList*, 2>& l : drafter_->rows_projection_lists(held_.most)) add(l);
  for (size_t i = 0; i < held_.passes.size(); ++i) add(drafter_->seqs_lists(held_runs(i, false), uint32_t(i)));
  add({&cd(0).held_out, &cd(1).held_out});
  gate_->shut();
  const auto submit = [&](uint32_t r) {
    Card& c = cd(r);
    std::vector<ze_command_list_handle_t>& h = lists[r];
    if (!c.held_fence) c.held_fence.emplace(c.queue);
    c.queue.execute(uint32_t(h.size()), h.data(), &*c.held_fence);
  };
  submit(0);
  try {
    submit(1);
  } catch (...) {   // card 0's half alone: released with nothing in it, its waits for the other card are bounded
    if (held_trees_) kept_[0]->moves().fill(/*none=*/true);
    project({});
    for (size_t i = 0; i < held_.passes.size(); ++i) drafter_->seqs_fill(held_runs(i, false), uint32_t(i), true);
    gate_->open();
    cd(0).held_fence->wait();
    broken_ = true;   // the crossings are out of step
    lose_call();
    throw;
  }
  held_.at = HeldDraft::At::Shut;
}

void TpEngine::release_draft(bool empty) {
  if (!draft_shut()) throw std::logic_error("runtime::TpEngine: no draft waits behind the row step");
  const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
    if (held_trees_)
      for (auto& k : kept_) k->moves().fill(none);
    if (held_own_) own_projection(none ? TapDrafter::RowsCommit{held_.most[0].slot, 0, 0, 0} : own_commit_);
    else drafter_->rows_projection_fill(held_.most, none ? std::vector<TapDrafter::RowsCommit>{} : rows_commits_);
    for (size_t i = 0; i < held_.passes.size(); ++i) drafter_->seqs_fill(held_runs(i, !none), uint32_t(i), none);
  });
  if (err) {
    draft_end();
    if (own_commit_.n) {
      const std::array<l0::CmdList*, model::kTpSize> l = own_projection(own_commit_);
      for (uint32_t r = 0; r < model::kTpSize; ++r) pending_projection_[r].push_back(l[r]);
      projection_slots_ |= 1u << own_commit_.slot;
    }
    std::rethrow_exception(err);
  }
  if (empty) return;
  for (const TapDrafter::RowsCommit& c : rows_commits_) projection_slots_ &= ~(1u << c.slot);
  rows_commits_.clear();
}

std::array<l0::CmdList*, model::kTpSize> TpEngine::own_projection(const TapDrafter::RowsCommit& c) {
  const uint32_t keep = cur_;
  select(c.slot);
  std::array<l0::CmdList*, model::kTpSize> l{};
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    TapSink& half = drafter_->card(r);
    l[r] = c.n ? &half.projection(c.pos, c.n) : &half.projection_none();
  }
  select(keep);
  return l;
}

void TpEngine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(true);
  if (held_.at == HeldDraft::At::Asked) {
    held_.at = HeldDraft::At::None;
    return;
  }
  std::vector<uint32_t> of;   // the requests whose rings and drafts it writes
  for (const TapDrafter::RowsCommit& c : held_.most) of.push_back(c.slot);
  const CallOf call(call_slots_, std::move(of));
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!cd(r).held_fence->wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
      fail("card " + std::to_string(r) + "'s draft behind a row step did not finish within " +
           std::to_string(opt_.timeout_ms) + " ms");
  held_.at = HeldDraft::At::None;
  if (held_.empty) return;
  check_crossings();
  std::vector<uint32_t> groups, drafted;
  for (const std::vector<TapDrafter::DraftRun>& p : held_.passes) {
    if (!p.empty()) groups.push_back(drafter_->seqs_group(p[0].slot, uint32_t(groups.size())));
    for (const TapDrafter::DraftRun& x : p) drafted.push_back(x.slot);
  }
  draft_tails(groups, drafted);
}

void TpEngine::recommit(uint32_t j, uint32_t next_token) {
  draft_end();
  Seq& s = seq();
  const uint32_t kept = sc(0).ctl->pos - s.verify_pos;   // the rows the commit kept
  if (s.verify_k != kNoVerify || !(s.from_rows || own_ids_) || j >= kept)
    throw std::logic_error("runtime::TpEngine::recommit: no commit of a row step to shorten to " +
                           std::to_string(j + 1) + " rows");
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    SlotCard& x = sc(r);
    if (x.pend) x.ctl->gdn_pend = (j + 1) | (x.ctl->gdn_pend & 0x100u);
    else x.ctl->gdn_live = (x.ctl->gdn_live + s.states - (kept - 1 - j) % s.states) % s.states;
    x.ctl->pos = s.verify_pos + j + 1;
    x.ctl->n_active = 1;
    x.ctl->cur_token[0] = next_token;
  }
}

void TpEngine::mtp_normalise_live() {
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    SlotCard& x = sc(r);
    if ((!mtp_ && !drafter_) || x.ctl->gdn_live == 0) continue;
    cd(r).imm.copy(x.state0, live_gdn(r), cd(r).persist.gdn_state.size());
    x.ctl->gdn_live = 0;
  }
}

void TpEngine::mtp_step1() {
  if (sc(0).ctl->pos == 0 && !drafter_) {   // a drafter verifies at pos 0 too
    // No h_{-1}: the plain list, which reads and writes slot 0, then its hidden into hh row 0 (Engine::mtp_step1).
    mtp_normalise_live();
    step_once();
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      cd(r).imm.copy(sc(r).hh, cd(r).buffers.x.ptr(), hid_bytes(*cd(r).model.desc));
    return;
  }
  verify(0);
  // a drafter's projection of the row rides at the front of the next submit (one submit a plain token).
  commit(0, verify_ids()[0], drafter_ != nullptr);
}

// --- several slots' rows in one step ------------------------------------------------------------------------------

void TpEngine::verify_rows(const std::vector<Run>& runs) {
  for (const Run& r : runs) need_state(r.slot);
  common::round_verify();
  if (held_.on_cards()) draft_end();
  if (runs.size() == 1 && drafter_ && !drafter_->card(0).wide_block() && is_chain(runs[0].parent) &&
      runs[0].k < seqs_.at(runs[0].slot).card[0].verifies.size()) {   // one chain: its slot's own list, the same bits
    const Run& x = runs[0];
    const uint32_t keep = cur_;
    select(x.slot);
    if (!x.ids.empty()) {
      if (x.ids.size() != x.k + 1)
        throw std::runtime_error("runtime::TpEngine::verify_rows: a run's ids are its k + 1 rows'");
      for (uint32_t r = 0; r < model::kTpSize; ++r) std::ranges::copy(x.ids, sc(r).ctl->cur_token);
    }
    run_verify(x.k, true);
    select(keep);
    return;
  }
  own_ids_ = nullptr;
  held_own_ = false;
  // the list's width first: its own at M <= 8, else the 16- or 32-row one whose rows M.. are the table's padding.
  uint32_t M = 0;
  bool tree = false;   // a chain past a list's 8 rows a run is a tree's list too
  for (const Run& r : runs) {
    M += r.k + 1;
    tree = tree || !is_chain(r.parent) || r.k >= kMaxRows;
  }
  if (tree && !takes_trees(M))
    throw std::runtime_error("runtime::TpEngine::verify_rows: no lists for draft trees at " + std::to_string(M) + " rows");
  if (M < 2 || M > max_rows())
    throw std::runtime_error("runtime::TpEngine::verify_rows: " + std::to_string(M) + " rows; a row step takes 2.." +
                             std::to_string(max_rows()) + " (one slot's lone step is its own verify / generate)");
  const uint32_t W = M <= kMaxRows ? (tree ? kMaxRows : M) : M <= kTreeRows ? kTreeRows : kMaxWideRows;
  std::array<TreeRow, kMaxWideRows> trees;   // both cards' table
  uint32_t row0 = 0;
  // the deferred row build (every row list beside the wide ones) reads a run's state at its state 0 and replays its
  // pending rows; the slot build writes every row's state into the slot's own states.
  const bool defer = rows_bind_[0].pend != nullptr;
  RowRuns rr;
  for (const Run& r : runs) {
    if (r.slot >= slots()) throw std::out_of_range("runtime::TpEngine::verify_rows: slot " + std::to_string(r.slot));
    const Seq& s = seqs_[r.slot];
    const Control& c0 = *s.card[0].ctl;
    const uint32_t pos = c0.pos;
    // a run's rows are pending rows, not states: the slot's one state bounds no k (Engine::max_draft_of's rule)
    const uint32_t kmax = tree ? kTreeRows - 1 : max_draft();
    if ((!r.ids.empty() && r.ids.size() != r.k + 1) || (!r.parent.empty() && r.parent.size() != r.k + 1) ||
        (r.ids.empty() && r.k >= kMaxRows))
      throw std::runtime_error("runtime::TpEngine::verify_rows: a run's ids and parents are its k + 1 rows'");
    if (r.k > kmax || (mtp_ && pos == 0) || size_t(pos) + r.k + 1 > s.len)
      throw std::runtime_error("runtime::TpEngine::verify_rows: slot " + std::to_string(r.slot) + ": k " +
                               std::to_string(r.k) + " at pos " + std::to_string(pos) + " (k <= " +
                               std::to_string(kmax) +
                               ", pos >= 1 with the MTP head, pos + k + 1 <= its " + std::to_string(s.len) +
                               " positions)");
    const uint32_t* ids[2] = {r.ids.empty() ? c0.cur_token : r.ids.data(),
                              r.ids.empty() ? s.card[1].ctl->cur_token : r.ids.data()};
    for (uint32_t j = 0; j <= r.k; ++j)
      if (ids[0][j] >= model::Qwen35::kVocab || ids[1][j] != ids[0][j])
        throw std::runtime_error("runtime::TpEngine::verify_rows: slot " + std::to_string(r.slot) + "'s id " +
                                 std::to_string(ids[0][j]) + " in row " + std::to_string(j) +
                                 " is outside the vocabulary or differs between the cards");
    need_pages(r.slot, kv_write_from(r.slot), pos + r.k + 1, "verify_rows");   // the rows' KV (main, head)
    if (defer && c0.gdn_live != 0) {   // a lone step's commit left the live state elsewhere: into state 0
      const uint32_t keep = cur_;
      select(r.slot);
      mtp_normalise_live();
      select(keep);
    }
    RowRun x;
    x.slot = r.slot;
    x.pos = pos;
    x.rows = r.k + 1;
    const uint32_t live = c0.gdn_live;
    x.src = gdn_index(r.slot, live);
    x.pend = defer ? c0.gdn_pend : 0;
    x.shift = seqs_[r.slot].media ? seqs_[r.slot].media->shift : 0;   // the rows rope at pos + the request's shift
    for (uint32_t j = 0; j <= r.k; ++j) x.dst.push_back(defer ? x.src : gdn_index(r.slot, (live + j) % s.states));
    if (tree) {
      tree_rows(r.parent.empty() ? chain_parents(x.rows) : r.parent, &trees[row0]);
      x.tree = {&trees[row0], x.rows};
      row0 += x.rows;
    }
    rr.push_back(x);
  }
  if (tree) tree_pad(trees.data(), M, W);
  const RowTable t = make_rows(slots_layout_, rr, defer);   // check_rows: one run a slot, every rule
  rows_w_ = W;
  // The ids' fields: cur_token at 8 rows, wide_cur at 16, deep_cur at 32 (embed_gather's CTRL_CUR).
  const auto ids_in = [W](Control* c) { return W > 16 ? c->deep_cur : W > kMaxRows ? c->wide_cur : c->cur_token; };
  // The host's writes on both cards (the same bytes): the tables, the rows' ids, the head's pairs (h_{p-1}, x_p) at
  // p - 1 and the gather's rows (a run's first: its slot's hh row 0; else the saved row before it); the padding rows
  // of a wider list position 0 of the first run's slot, id 0, gather row 0 (every kernel but embed_gather, the gather
  // and the attention's 8-row groups stops at n_active; those read, never write, there).
  const uint32_t row_hh = DecodeScratchDims::kM + 1, saved = slots() * row_hh;
  BatchRow pad = t[0];
  pad.pos = 0;
  std::array<l0::CmdList*, model::kTpSize> lists{};
  for (uint32_t c = 0; c < model::kTpSize; ++c) {
    const BatchRowsBind& b = W > kMaxRows ? rows_wide_bind_[c] : rows_bind_[c];
    auto* table = static_cast<BatchRowTable*>(b.rows);
    auto* rc = static_cast<Control*>(b.control);
    rc->n_active = M;
    rc->pos = 0;   // the list's argmax advances it, nobody reads it: both cards' start equal (merge compares them)
    if (tree)
      std::memcpy(cd(c).slot_bufs->control_block(SlotDims::tree_table_at(slots())), trees.data(), W * sizeof(TreeRow));
    uint32_t m = 0;
    for (size_t i = 0; i < rr.size(); ++i)
      for (uint32_t j = 0; j < rr[i].rows; ++j, ++m) {
        table->row[m] = t[m];
        ids_in(rc)[m] = (runs[i].ids.empty() ? seqs_[rr[i].slot].card[c].ctl->cur_token : runs[i].ids.data())[j];
      }
    for (; m < W; ++m) {
      table->row[m] = pad;
      ids_in(rc)[m] = 0;
    }
    if (mtp_) {
      auto* ht = static_cast<BatchRowTable*>(b.head_rows);
      auto* hc = static_cast<Control*>(b.hctl);
      auto* gc = static_cast<Control*>(b.gctl);
      hc->n_active = M;
      gc->n_active = M;
      for (uint32_t i = 0; i < W; ++i) {
        if (i >= M) {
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
    lists[c] = rr.size() > kMaxRows ? &(tree ? rows_many_tree_ : rows_many_)[c][W > 16]->list
               : tree               ? &rows_tree_[c][std::countr_zero(W / kMaxRows)]->list
               : W <= kMaxRows      ? &rows_steps_[c].at(M - 2).list
                                    : &rows_wide_[c][W > 16]->list;
  }
  Control* rc0 = static_cast<Control*>((W > kMaxRows ? rows_wide_bind_[0] : rows_bind_[0]).control);
  Control* rc1 = static_cast<Control*>((W > kMaxRows ? rows_wide_bind_[1] : rows_bind_[1]).control);
  std::vector<uint32_t> of;
  for (const RowRun& x : rr) of.push_back(x.slot);
  const CallOf call(call_slots_, std::move(of));
  if (tree && held_.at == HeldDraft::At::Asked)   // the list that moves kept paths runs again behind this step
    for (uint32_t r = 0; r < model::kTpSize; ++r) flush_moves(r);
  const Front front = take_front(false);
  top_behind(M);
  if (held_.at == HeldDraft::At::Asked) {
    held_trees_ = tree;
    uint32_t row0 = 0;
    for (const RowRun& x : rr) {   // of a tree a path is kept, moved to its request's first rows
      uint32_t deep = tree ? 0 : x.rows - 1;
      for (const TreeRow& t : x.tree) deep = std::max(deep, uint32_t(t.depth));
      held_.most.push_back({x.slot, row0, deep + 1, x.pos});
      row0 += x.rows;
    }
  }
  run_lists(lists, true, "row step", {}, front);   // the row lists' last commits before it rewrites the taps
  merge_rows(*rc0, *rc1, M, W);
  // Per run: committable as after its own verify(k) - row j's hidden is the saved row r0 + j; a deferred run's
  // committed rows were replayed by the list (a second replay must not: Engine::verify_rows' rule).
  uint32_t r0 = 0;
  for (const RowRun& x : rr) {
    Seq& s = seqs_[x.slot];
    s.verify_k = x.rows - 1;
    s.verify_m = 0;
    s.verify_pos = x.pos;
    s.from_rows = true;
    s.rows_row0 = r0;
    for (uint32_t c = 0; c < model::kTpSize; ++c) {
      s.card[c].ctl->n_active = x.rows;
      if (defer) s.card[c].ctl->gdn_pend &= ~0xFFu;
    }
    r0 += x.rows;
  }
}

std::array<std::vector<std::pair<std::string, double>>, model::kTpSize> TpEngine::profile_rows(uint32_t rows,
                                                                                               uint32_t reps) {
  const bool wide = rows > kMaxRows;
  std::array<std::unique_ptr<ProfileEvents>, model::kTpSize> prof;
  std::array<std::optional<CapturedStep>, model::kTpSize> l;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    prof[r] = std::make_unique<ProfileEvents>(c.ctx);
    l[r].emplace(build_tp_rows(c.ctx, c.model, c.buffers, wide ? rows_wide_bind_[r] : rows_bind_[r],
                               wide ? c.link_w : c.link, rows, prof[r].get()));
  }
  std::array<std::vector<double>, model::kTpSize> acc;
  for (uint32_t r = 0; r < model::kTpSize; ++r) acc[r].assign(l[r]->kernel_count, 0.0);
  for (uint32_t i = 0; i < reps + 4; ++i) {
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      for (l0::Event& ev : prof[r]->events) ev.reset();
    run_lists({&l[0]->list, &l[1]->list}, true, "profiled row step");
    if (i >= 4)
      for (uint32_t r = 0; r < model::kTpSize; ++r)
        for (size_t j = 0; j < l[r]->kernel_count; ++j) acc[r][j] += prof[r]->events[j].duration_us();
  }
  std::array<std::vector<std::pair<std::string, double>>, model::kTpSize> out;
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    for (size_t j = 0; j < l[r]->kernel_count; ++j) out[r].emplace_back(l[r]->labels[j], acc[r][j] / reps);
  return out;
}

// merge()'s rule over a row step's rows: the ids in its argmax's CTRL_OUT field (out_token, wide_out at 16 rows,
// deep_out[0..31] at 32), the values in its CTRL_OUTV one (out_value, deep_out[0..15], deep_out[32..63]).
void TpEngine::merge_rows(Control& a, Control& b, uint32_t n, uint32_t W) {
  if (W <= kMaxRows) return merge(a, b, n);
  if (a.pos != b.pos || a.n_active != b.n_active)
    fail("the two Controls disagree after the row step (pos " + std::to_string(a.pos) + " / " + std::to_string(b.pos) +
         ")");
  uint32_t* ia = W > 16 ? a.deep_out : a.wide_out;
  uint32_t* ib = W > 16 ? b.deep_out : b.wide_out;
  const uint32_t* va = W > 16 ? a.deep_out + kMaxWideRows : a.deep_out;
  const uint32_t* vb = W > 16 ? b.deep_out + kMaxWideRows : b.deep_out;
  for (uint32_t m = 0; m < n; ++m) {
    float fa, fb;
    std::memcpy(&fa, &va[m], 4);
    std::memcpy(&fb, &vb[m], 4);
    const bool b_wins = (fb > fa) || (fb == fa && ib[m] < ia[m]);
    ia[m] = ib[m] = b_wins ? ib[m] : ia[m];
  }
}

void TpEngine::flush_gdn(uint32_t slot) {
  const common::RoundCommit commit_part;
  Seq& s = seqs_.at(slot);
  if (!s.card[0].pend || (s.card[0].ctl->gdn_pend & 0xFFu) == 0) return;
  for (uint32_t c = 0; c < model::kTpSize; ++c) flush_moves(c);
  uint32_t n[model::kTpSize];
  for (uint32_t c = 0; c < model::kTpSize; ++c) {
    n[c] = s.card[c].ctl->n_active;
    s.card[c].ctl->n_active = 0;
  }
  run_lists({&s.card[0].flush->list, &s.card[1].flush->list}, false, "delta-net flush");
  for (uint32_t c = 0; c < model::kTpSize; ++c) {
    s.card[c].ctl->gdn_pend &= ~0xFFu;
    s.card[c].ctl->n_active = n[c];
  }
}

const uint32_t* TpEngine::rows_ids() const {
  if (own_ids_) return own_ids_;
  const Control& c = *static_cast<const Control*>((rows_w_ > kMaxRows ? rows_wide_bind_[0] : rows_bind_[0]).control);
  return rows_w_ > 16 ? c.deep_out : rows_w_ > kMaxRows ? c.wide_out : c.out_token;
}

void TpEngine::read_rows_logits_into(float* host, uint32_t row0, uint32_t rows) const {
  if (row0 + rows > max_rows())
    throw std::runtime_error("runtime::TpEngine::read_rows_logits_into: rows " + std::to_string(row0) + " + " +
                             std::to_string(rows));
  const uint32_t N = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t m = 0; m < rows; ++m)
    for (uint32_t r = 0; r < model::kTpSize; ++r) {
      float* const to = host + size_t(m) * model::Qwen35::kVocab + size_t(r) * N;
      const float* const from = cd(r).buffers.logits.as<float>() + size_t(row0 + m) * N;
      if (draft_shut()) gate_->read(r, to, from, size_t(N) * sizeof(float));
      else cd(r).imm.copy(to, from, size_t(N) * sizeof(float));
    }
}

void TpEngine::read_draft_rows_logits_into(float* host, uint32_t m) const {
  // the row draft lists' logits are the decode scratch's rows (DraftRowsBind::logits): [M][half] a card
  read_rows_logits_into(host, m, 1);
}

void TpEngine::draft_rows(const std::vector<Run>& runs,
                          std::optional<std::function_ref<uint32_t(size_t, uint32_t, uint32_t)>> pick) {
  require_mtp("draft_rows");
  for (const Run& r : runs) need_state(r.slot);
  const uint32_t M = static_cast<uint32_t>(runs.size());
  if (M < 2 || M - 2 >= draft_rows_steps_[0].size())
    throw std::runtime_error("runtime::TpEngine::draft_rows: " + std::to_string(M) + " runs; 2.." +
                             std::to_string(draft_rows_steps_[0].size() + 1) + " (one is the slot's own draft())");
  uint32_t K = 0;
  for (const Run& r : runs) K = std::max(K, r.k);
  const size_t hid = hid_bytes(*cd(0).model.desc);
  for (size_t m = 0; m < runs.size(); ++m) {
    Seq& s = seqs_.at(runs[m].slot);
    const uint32_t pos = s.card[0].ctl->pos;
    if (runs[m].k == 0 || runs[m].k > kMaxDraft || pos == 0 || size_t(pos) + K + 1 > s.len)
      throw std::runtime_error("runtime::TpEngine::draft_rows: slot " + std::to_string(runs[m].slot) + ": k " +
                               std::to_string(runs[m].k) + " (the step drafts " + std::to_string(K) + ") at pos " +
                               std::to_string(pos) + " of its " + std::to_string(s.len) + " positions");
    for (size_t n = 0; n < m; ++n)
      if (runs[n].slot == runs[m].slot) throw std::runtime_error("runtime::TpEngine::draft_rows: a slot twice");
    need_pages(runs[m].slot, pos - 1, pos + K, "draft_rows");   // the head's rows pos - 1 .. pos + K - 2
    // The chain's first hidden is the slot's h_{pos-1}; its first input the pending id (draft()'s start).
    for (uint32_t c = 0; c < model::kTpSize; ++c) {
      cd(c).imm.copy(static_cast<uint8_t*>(draft_bind_[c].dh) + m * hid, s.card[c].hh, hid);
      static_cast<Control*>(draft_bind_[c].hctl)->cur_token[m] = s.card[c].ctl->cur_token[0];
    }
    s.draft_ids.clear();
  }
  for (uint32_t c = 0; c < model::kTpSize; ++c) static_cast<Control*>(draft_bind_[c].hctl)->n_active = M;
  std::vector<uint32_t> of;
  for (const Run& r : runs) of.push_back(r.slot);
  const CallOf call(call_slots_, std::move(of));
  for (uint32_t i = 0; i < K; ++i) {
    for (uint32_t c = 0; c < model::kTpSize; ++c) {
      auto* table = static_cast<BatchRowTable*>(draft_bind_[c].head_rows);
      for (size_t m = 0; m < runs.size(); ++m) {
        const Seq& s = seqs_[runs[m].slot];
        BatchRow row;
        row.pos = s.card[0].ctl->pos - 1 + i;   // draft i of the slot at position pos - 1 + i (draft())
        row.kv_base = s.base;
        row.slot = runs[m].slot;
        table->row[m] = row;
      }
    }
    run_lists({&draft_rows_steps_[0][M - 2].list, &draft_rows_steps_[1][M - 2].list}, false, "row draft list");
    Control& a = *static_cast<Control*>(draft_bind_[0].hctl);
    Control& b = *static_cast<Control*>(draft_bind_[1].hctl);
    for (size_t m = 0; m < runs.size(); ++m) {
      Seq& s = seqs_[runs[m].slot];
      float va, vb;
      std::memcpy(&va, &a.out_value[m], 4);
      std::memcpy(&vb, &b.out_value[m], 4);
      uint32_t d = (vb > va) || (vb == va && b.out_token[m] < a.out_token[m]) ? b.out_token[m] : a.out_token[m];
      if (pick) {
        d = (*pick)(m, i, d);
        if (d >= model::Qwen35::kVocab)
          throw std::runtime_error("runtime::TpEngine::draft_rows: picked id " + std::to_string(d) +
                                   " is outside the vocabulary");
      }
      a.cur_token[m] = b.cur_token[m] = d;   // the next draft index's input
      if (i < runs[m].k) {
        s.draft_ids.push_back(d);
        for (uint32_t c = 0; c < model::kTpSize; ++c) s.card[c].ctl->cur_token[1 + i] = d;
      }
    }
  }
}

void TpEngine::read_logits_into(float* host, uint32_t rows) const {
  if (rows == 0 || rows > DecodeBuffers::kM)   // a drafter's verify rows, up to 8
    throw std::runtime_error("runtime::TpEngine::read_logits_into: rows " + std::to_string(rows));
  // The gather - each card's [rows][N] half into the full [rows][kVocab] row.
  const uint32_t N = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t m = 0; m < rows; ++m)
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      cd(r).imm.copy(host + size_t(m) * model::Qwen35::kVocab + size_t(r) * N,
                     cd(r).buffers.logits.as<float>() + size_t(m) * N, size_t(N) * sizeof(float));
}

void TpEngine::read_draft_logits_into(float* host, uint32_t i) const {
  require_mtp("read_draft_logits_into");
  if (i >= kMaxDraft) throw std::runtime_error("runtime::TpEngine::read_draft_logits_into: row " + std::to_string(i));
  const uint32_t N = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    cd(r).imm.copy(host + size_t(r) * N, cd(r).mtp->logits.as<float>() + size_t(i) * model::Qwen35::kVocab,
                   size_t(N) * sizeof(float));
}

uint32_t TpEngine::top_logits_width(uint32_t vocab_used) const {
  if (vocab_used != cd(0).model.desc->vocab_used) return 0;
  for (const std::string& v : top_variant_)
    if (v.empty()) return 0;
  return model::kTpSize * kTopLogits;
}

void TpEngine::read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows) {
  // a run's rows of the last verify_rows until its commit; a plain step or a prompt after it writes row 0
  const Seq& s = seq();
  top_rows_at(s.from_rows && s.verify_k != kNoVerify ? s.rows_row0 : 0, rows, ids, logits);
}

void TpEngine::read_draft_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t m) {
  // the row draft lists' logits are the decode scratch's rows (read_draft_rows_logits_into)
  top_rows_at(m, 1, ids, logits);
}

void TpEngine::top_rows_at(uint32_t row0, uint32_t rows, uint32_t* ids, float* logits) {
  if (top_variant_[0].empty() || top_variant_[1].empty())
    throw std::logic_error("read_top_logits_into: no candidate binary at this vocabulary");
  const uint32_t N = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    const Card& c = cd(r);
    if (rows == 0 || size_t(row0 + rows) * N * 4 > c.buffers.logits.size() ||
        TopLogits::scratch_bytes(N, rows) > c.buffers.attn_part.size())
      throw std::out_of_range("read_top_logits_into: " + std::to_string(rows) + " rows");
  }
  for (uint32_t r = 0; r < model::kTpSize; ++r) {   // card 1's read starts before card 0's is waited on
    Card& c = cd(r);
    c.top->start(*c.top_list, c.buffers.logits.as<float>() + size_t(row0) * N, rows, c.buffers.attn_part.ptr());
  }
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    c.top->finish(*c.top_list, r * N, ids + r * kTopLogits, logits + r * kTopLogits, model::kTpSize * kTopLogits);
  }
}

bool TpEngine::read_rows_top_logits_into(uint32_t* ids, float* logits, uint32_t r0, uint32_t n) {
  if (top_variant_[0].empty() || top_variant_[1].empty() || n == 0) return false;
  const uint32_t N = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (TopLogits::scratch_bytes(N, n) > cd(r).buffers.attn_part.size()) return false;
  if (cd(0).step_top.has(r0 + n) && cd(1).step_top.has(r0 + n)) {
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      cd(r).step_top.take(*cd(r).top, r0, n, r * N, ids + r * kTopLogits, logits + r * kTopLogits,
                          model::kTpSize * kTopLogits);
    return true;
  }
  top_rows_at(r0, n, ids, logits);
  return true;
}

void TpEngine::read_draft_top_logits_into(uint32_t* ids, float* logits, uint32_t i) {
  require_mtp("read_draft_top_logits_into");
  if (top_variant_[0].empty() || top_variant_[1].empty())
    throw std::logic_error("read_draft_top_logits_into: no candidate binary at this vocabulary");
  if (i >= kMaxDraft) throw std::out_of_range("runtime::TpEngine::read_draft_top_logits_into: row " + std::to_string(i));
  const uint32_t N = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    Card& c = cd(r);
    c.top->read(c.imm, c.mtp->logits.as<float>() + size_t(i) * model::Qwen35::kVocab, 1, c.buffers.attn_part.ptr(),
                r * N, ids + r * kTopLogits, logits + r * kTopLogits, model::kTpSize * kTopLogits);
  }
}

float* TpEngine::host_rows(size_t floats) {
  if (!host_rows_ || host_rows_->size() < floats * sizeof(float))
    host_rows_ = std::make_unique<l0::Mem>(cd(0).ctx, l0::MemKind::Host, floats * sizeof(float));
  return host_rows_->as<float>();
}

const CapturedStep& TpEngine::verify_step(uint32_t card, uint32_t M) const {
  require_spec("verify_step");
  if (M == DecodeScratchDims::kWideM && sc(card).wide) return *sc(card).wide;   // a block of 16's tap list
  return sc(card).verifies.at(M - 1);
}
const CapturedStep& TpEngine::draft_step(uint32_t card, uint32_t i) const {
  require_mtp("draft_step");
  return sc(card).drafts.at(i);
}
const MtpBuffers* TpEngine::mtp_buffers(uint32_t card) const { return cd(card).mtp.get(); }

uint32_t TpEngine::verify_deep_lists() const {
  uint32_t n = 0;
  for (const auto& p : sc(0).verify_deep) n += p != nullptr;
  return n;
}

std::vector<float> TpEngine::read_logits() const {
  const uint32_t rows = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  std::vector<float> out(size_t(rows) * model::kTpSize);
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    cd(r).imm.copy(out.data() + size_t(r) * rows, cd(r).buffers.logits.ptr(), size_t(rows) * sizeof(float));
  return out;
}

std::vector<uint16_t> TpEngine::read_debug_resid(uint32_t card) const {
  const Card& c = cd(card);
  if (!c.tap) throw std::runtime_error("runtime::TpEngine::read_debug_resid: built without debug_resid");
  std::vector<uint16_t> out(c.tap->size() / 2);
  c.imm.copy(out.data(), c.tap->ptr(), c.tap->size());
  return out;
}

MemoryComponents TpEngine::memory_use(uint32_t card) const {
  static_assert(gs::buffers_problem<l0::Mem, TpEngine>().empty(), gs::buffers_problem<l0::Mem, TpEngine>());
  const Card& c = cd(card);
  MemoryComponents m;
  m.model = model_device_bytes(c.model);
  m.kv = c.persist.kv_k.size() + c.persist.kv_v.size();
  // the card's own allocations (TpCardSizes: the crossing, the tap, the pending rows), one of each
  // name (here: Card is private to the engine).
  static_assert(gs::buffers_problem<l0::Mem, Card, TpCardSizes>().empty(),
                gs::buffers_problem<l0::Mem, Card, TpCardSizes>());
  m.decode_state = c.persist.bytes() - m.kv + c.scratch.bytes() + c.bytes() +
                   (c.mtp ? c.mtp->bytes() : 0) +              // the head's buffers
                   (c.slot_bufs ? c.slot_bufs->bytes() : 0);   // the further slots' state, Controls and page table
  m.drafter = drafter_ ? drafter_->card(card).bytes() : 0;   // its half's weights and buffers
  m.prefill_scratch = pf_bytes_[card];   // after prepare_prefill()
  m.int8 = pf_int8_bytes_[card];
  return m;
}

std::string TpEngine::memory_line(uint32_t card) const {
  const std::string label = "memory, card " + std::to_string(card);
  return format_memory(label.c_str(), memory_use(card), cd(card).ctx.memory_bytes());
}

}  // namespace runtime
