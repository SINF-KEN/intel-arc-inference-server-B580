#include "runtime/inkling2/inkling2_tp_engine.h"

#include <algorithm>
#include <cstring>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>

#include "common/round_parts.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/tp_protocol.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;

// The tensors both cards hold whole: card 1's copy is card 0's (the drafter's caches are each card's heads, its last
// tap row whole).
bool replicated(SnapTensor t) {
  return t == SnapTensor::ConvAttn || t == SnapTensor::ConvMlp || t == SnapTensor::DraftTap;
}
}  // namespace

TpEngine::TpEngine(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint,
                   uint32_t max_len, bool draft, uint32_t prefill_rows, bool kv8, bool int8_pass, uint32_t timeout_ms,
                   uint32_t prefill_timeout_ms)
    : TpEngine(card0, card1, checkpoint, max_len, PoolShape{}, draft, prefill_rows, kv8, int8_pass, timeout_ms,
               prefill_timeout_ms) {}

TpEngine::TpEngine(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint,
                   const PoolShape& pool, bool draft, uint32_t prefill_rows, bool kv8, bool int8_pass,
                   uint32_t timeout_ms, uint32_t prefill_timeout_ms)
    : TpEngine(card0, card1, checkpoint, pool.cap, pool, draft, prefill_rows, kv8, int8_pass, timeout_ms,
               prefill_timeout_ms) {}

TpEngine::TpEngine(l0::Context& card0, l0::Context& card1, const loader::Inkling2Checkpoint& checkpoint,
                   uint32_t max_len, const PoolShape& pool, bool draft, uint32_t prefill_rows, bool kv8,
                   bool int8_pass, uint32_t timeout_ms, uint32_t prefill_timeout_ms)
    : prefill_rows_(prefill_rows), i8_sums_(prefill::tp_i8_sums(int8_pass)), timeout_ns_(uint64_t(timeout_ms) * 1000000),
      prefill_timeout_ns_(uint64_t(prefill_timeout_ms) * 1000000), pool_(pool) {
  if (card1.handle() != card0.handle())
    throw std::invalid_argument("Inkling tp: card 1 is not a view of card 0's Level Zero context");
  if (!card0.can_access_peer(card1) || !card1.can_access_peer(card0))
    throw std::runtime_error("--parallel tp: the cards cannot write each other's memory (zeDeviceCanAccessPeer is "
                             "false), and every all-reduce does. Peer access needs the P2P-capable kernel and both "
                             "cards under one root complex (docs/01-hardware.md)");
  const std::array<l0::Context*, 2> ctx{&card0, &card1};
  for (uint32_t r = 0; r < 2; ++r) {
    split_[r] = std::make_unique<TpWeights>(tp_weights(checkpoint.desc(), checkpoint.layout(), r));
    cards_[r].reset(new Engine(*ctx[r], checkpoint, max_len, draft, prefill_rows, kv8, int8_pass, split_[r]->layout,
                               Tp{r, 2}, pool));
  }
  const std::array<std::pair<l0::Context*, Buffers*>, 2> both{{{&card0, &cards_[0]->buffers_},
                                                               {&card1, &cards_[1]->buffers_}}};
  const std::array<const TpWeights*, 2> parts{split_[0].get(), split_[1].get()};
  Buffers::upload(both, parts, checkpoint);
  for (uint32_t r = 0; r < 2; ++r) {
    cards_[r]->peer_landing_ = cards_[1 - r]->buffers_.tp.tp_landing->ptr();
    if (const auto& wide = cards_[1 - r]->buffers_.tp.tp_landing_wide) cards_[r]->peer_landing_wide_ = wide->ptr();
  }
  for (auto& e : cards_) e->loaded();
  for (uint32_t r = 0; r < 2; ++r) {
    fences_[r] = std::make_unique<l0::Fence>(cards_[r]->queue_);
    const l0::Mem& s = *cards_[r]->buffers_.tp.tp_state;
    state_host_[r] = std::make_unique<l0::Mem>(*ctx[r], l0::MemKind::Host, s.size());
    std::memset(state_host_[r]->ptr(), 0, s.size());
  }
  seqs_.resize(slots());
  lost_.assign(slots(), false);
}

TpEngine::~TpEngine() {   // never free buffers under a running list (a crossing's waits are bounded)
  try {
    draft_end();
  } catch (...) {
  }
  for (auto& e : cards_) e->queue_.synchronize();
  for (auto& l : compute_)
    if (l) l->host_synchronize();
  for (auto& l : copy_)
    if (l) l->host_synchronize();
}

MemoryComponents TpEngine::memory(uint32_t i) const {
  const Engine& e = *cards_[i];
  if (pool_.seqs > 1)
    return pool_sizes(e.desc_, e.weights_, pool_, e.buffers_.weights.draft != nullptr, e.prefill_rows_, e.kv8_,
                      e.int8_pass_, e.tp_).memory();
  return sizes(e.desc_, e.weights_, e.max_len_, e.buffers_.weights.draft != nullptr, e.prefill_rows_, e.kv8_,
               e.int8_pass_, e.tp_).memory();
}

void TpEngine::reset() {
  // both idle: the crossing's counters and landings restart together. Several requests: the selected request's state
  // and pages, the crossings' state words untouched (the other requests' steps keep counting) unless one failed.
  draft_end();
  if (broken_) restart_crossings();
  for (auto& e : cards_) e->reset();
  prefill_logits_ = false;
  for (auto& s : state_host_) std::memset(s->ptr(), 0, s->size());
  lost_[selected()] = false;
  call_slots_.clear();
}

void TpEngine::need_state(uint32_t slot) const {
  if (lost_.at(slot))
    throw std::runtime_error("Inkling tp: the request's state is not valid (an all-reduce failed or its prompt pass "
                             "was stopped); reset or restore it first");
}

void TpEngine::restart_crossings() {
  for (uint32_t r = 0; r < 2; ++r) {
    for (l0::CmdList* l : {compute_[r].get(), copy_[r].get(), cards_[r]->kv_store_.get()})
      if (l && !l->host_synchronize(prefill_timeout_ns_))
        throw std::runtime_error("Inkling tp: card " + std::to_string(r) + "'s failed prompt pass is still running");
    cards_[r]->queue_.synchronize();   // a step's waits for the other card are bounded
  }
  for (uint32_t r = 0; r < 2; ++r) {
    Engine& e = *cards_[r];
    e.drop_all_runs();   // nothing of a failed row step is committed
    e.flush_rows();      // the step before it is, where its commit waited for that step's list
    auto list = l0::CmdList::immediate(e.ctx_);
    e.buffers_.zero_crossings(list);
    std::memset(state_host_[r]->ptr(), 0, state_host_[r]->size());
    fences_[r] = std::make_unique<l0::Fence>(e.queue_);   // the failed step's may have been left unread
  }
  broken_ = false;
}

void TpEngine::select(uint32_t slot) {
  const uint32_t cur = selected();
  if (slot == cur) return;
  seqs_[cur] = {prefill_logits_, std::move(block_hook_)};
  for (auto& e : cards_) e->select(slot);
  prefill_logits_ = seqs_[slot].prefill_logits;
  block_hook_ = std::move(seqs_[slot].block_hook);
}

void TpEngine::prepare(uint32_t upto, const char* what, uint32_t from) {
  need_state(selected());
  if (held_.on_cards()) draft_end();
  if (broken_) restart_crossings();   // another request's failed call: its lists end and its runs go first
  if (slots() == 1) return;
  for (auto& e : cards_) e->flush_rows();
  if (upto) {
    lead().need_pages(upto, what, from);   // throws with nothing taken; the other card's pool then takes the same
    const bool same = cards_[1]->take_pages(upto, from);
    contract_assert(same);
  }
}

bool TpEngine::take_pages(uint32_t upto) {   // between a row step and its commits too (the scheduler's pages)
  if (!lead().take_pages(upto)) return false;
  const bool same = cards_[1]->take_pages(upto);   // the same pool, the same answer
  contract_assert(same);
  return true;
}

bool TpEngine::share_page(uint32_t slot, uint32_t index, uint32_t from) {
  if (!lead().share_page(slot, index, from)) return false;
  const bool same = cards_[1]->share_page(slot, index, from);
  contract_assert(same);
  return true;
}

std::vector<uint32_t> TpEngine::page_table(uint32_t card) const {
  const l0::Mem& t = *cards_[card]->buffers_.persistent.page_table;
  std::vector<uint32_t> out(t.size() / sizeof(uint32_t));
  l0::CmdList::immediate(cards_[card]->ctx_).copy(out.data(), t.ptr(), t.size());
  return out;
}

std::span<const uint32_t> TpEngine::verify_rows(std::span<const RowRun> runs) {
  common::round_verify();
  for (const RowRun& r : runs)
    if (r.slot < slots()) need_state(r.slot);
  if (held_.on_cards()) draft_end();
  if (broken_) restart_crossings();
  // every run's pages on both cards in pairs before either card's row step (a pool that cannot cover a run leaves
  // both cards' pools as they were before it), then the requests selected as before
  const uint32_t keep = selected();
  {
    const Engine::KeepSelected keep0{*cards_[0], keep}, keep1{*cards_[1], keep};
    for (const RowRun& r : runs) {
      if (r.slot >= slots() || r.ids.empty()) continue;   // rows_step refuses it, before anything is written
      for (auto& e : cards_) e->select(r.slot);
      if (lead().pending_ != 0) continue;   // rows_step refuses it too
      const uint32_t upto = position() + uint32_t(r.ids.size());
      lead().need_pages(upto, "verify_rows", position());   // throws with nothing taken; card 1's pool then takes the same
      const bool same = cards_[1]->take_pages(upto, position());
      contract_assert(same);
    }
  }
  std::array<l0::CmdList*, 2> lists{};
  try {
    for (uint32_t r = 0; r < 2; ++r)
      lists[r] = &cards_[r]->rows_step(runs, [&, r](l0::CmdList& l) { close(l, r); });
  } catch (...) {   // card 1's list was refused behind card 0's, which was not submitted either
    if (lists[0]) cards_[0]->undo_rows_step();
    throw;
  }
  call_slots_.clear();   // a failure of this step takes these requests' state (fail)
  for (const RowRun& r : runs) call_slots_.push_back(r.slot);
  l0::CmdList* const top = lead().rows_top_list(lead().rows_io_->n_active);
  lead().rows_top_read_ = top != nullptr;
  held_.most.assign(1, {});   // this is the step the draft was asked for
  run(lists, "a row step", top);
  const uint32_t m = lead().rows_io_->n_active;
  if (!std::equal(lead().rows_out(), lead().rows_out() + m, cards_[1]->rows_out()))
    fail("the two cards' predictions differ after a row step");
  call_slots_.clear();
  for (const RowRun& r : runs) seqs_[r.slot].prefill_logits = false;   // the selected request's is the member
  prefill_logits_ = false;
  return {lead().rows_out(), m};
}

void TpEngine::fail(const std::string& what) {
  // The call's requests lose their state: the ones it named (call_slots_), else the selected one, and every request
  // with rows of a row step not yet committed (restart_crossings drops them). A request that was in none of these
  // keeps its session: its rows, pages and rings were not written.
  broken_ = true;
  if (call_slots_.empty()) lost_[selected()] = true;
  for (uint32_t s : call_slots_) lost_[s] = true;
  call_slots_.clear();
  for (auto& e : cards_)
    for (const Engine::PendingRun& r : e->rows_runs_) lost_[r.slot] = true;
  throw std::runtime_error("Inkling tp: " + what + ". The call's requests have no valid state; reset or restore each.");
}

void TpEngine::set_position(uint32_t committed, uint32_t pending) {
  for (auto& e : cards_) {
    e->committed_ = committed;
    e->pending_ = pending;   // Control's pos is written by the list that next reads it (StepIo or the caller)
  }
}

void TpEngine::pull_state() {
  for (uint32_t r = 0; r < 2; ++r) {
    const l0::Mem& s = *cards_[r]->buffers_.tp.tp_state;
    l0::CmdList::immediate(cards_[r]->ctx_).copy(state_host_[r]->ptr(), s.ptr(), s.size());
  }
}

void TpEngine::close(l0::CmdList& list, uint32_t r) {
  const l0::Mem& s = *cards_[r]->buffers_.tp.tp_state;
  list.copy(state_host_[r]->ptr(), s.ptr(), s.size());
  list.close();
}

void TpEngine::check_crossings(const char* what) {
  for (uint32_t r = 0; r < 2; ++r) {
    const auto* w = static_cast<const uint32_t*>(state_host_[r]->ptr());
    if (w[tp::kStatus] == tp::kOk) continue;
    fail(std::string(what) + ": card " + std::to_string(r) + "'s all-reduce " +
         (w[tp::kStatus] == tp::kTimeout ? "waited out its bound" : "read a chunk without its data") + " (chunk " +
         std::to_string(w[tp::kChunk]) + ", call " + std::to_string(w[tp::kWant]) + ", flag " +
         std::to_string(w[tp::kFlag]) + ", " + std::to_string(w[tp::kFailed]) + " chunks failed)");
  }
}

void TpEngine::run(std::array<l0::CmdList*, 2> lists, const char* what, l0::CmdList* behind) {
  if (broken_) restart_crossings();   // a call that failed: the crossings start from zero once its lists have ended
  const int drop = std::exchange(drop_, -1);
  const auto submit = [&](uint32_t r) {
    if (int(r) == drop) return;
    cards_[r]->submit_rows(*lists[r], r == 0 ? behind : nullptr, *fences_[r]);
  };
  // both joined before a refused submit fails the step (the side's task reads this frame's references)
  std::array<std::string, 2> refused;
  side_.start([&] { submit(1); });
  try {
    submit(0);
  } catch (const std::exception& e) {
    refused[0] = e.what();
  }
  try {
    side_.join();
  } catch (const std::exception& e) {
    refused[1] = e.what();
  }
  for (uint32_t r = 0; r < 2; ++r)
    if (!refused[r].empty()) {   // the other card's list ends within its bound
      if (refused[1 - r].empty() && int(1 - r) != drop) fences_[1 - r]->wait_for(timeout_ns_);
      fail(std::string(what) + " on card " + std::to_string(r) + ": " + refused[r]);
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
  for (uint32_t r = 0; r < 2; ++r)
    if (int(r) != drop && !fences_[r]->wait_for(timeout_ns_))
      fail(std::string(what) + " on card " + std::to_string(r) + " did not finish within " +
           std::to_string(timeout_ns_ / 1000000) + " ms");
  check_crossings(what);
  if (held) std::rethrow_exception(held);
}

// --- the next round's draft behind the running row step (runtime/held_draft.h) --------------------------------------
bool TpEngine::draft_behind(const std::vector<TapDrafter::DraftRun>& runs) {
  draft_end();
  if (!batched_draft() || runs.empty()) return false;
  held_ = {.at = HeldDraft::At::Asked, .passes = {runs}};
  return true;
}

void TpEngine::submit_behind() {
  held_.at = HeldDraft::At::None;
  if (!gate_) gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>{&cards_[0]->ctx_, &cards_[1]->ctx_});
  std::array<std::vector<ze_command_list_handle_t>, 2> h;
  for (uint32_t r = 0; r < 2; ++r) {
    h[r] = cards_[r]->behind_lists(held_.passes[0], [&, r](l0::CmdList& l) { close(l, r); });
    h[r].insert(h[r].begin(), gate_->list(r));
    if (!held_fences_[r]) held_fences_[r] = std::make_unique<l0::Fence>(cards_[r]->queue_);
  }
  gate_->shut();
  cards_[0]->queue_.execute(uint32_t(h[0].size()), h[0].data(), held_fences_[0].get());
  try {
    cards_[1]->queue_.execute(uint32_t(h[1].size()), h[1].data(), held_fences_[1].get());
  } catch (...) {   // card 0's half alone: released with nothing in it, its waits for the other card are bounded
    cards_[0]->behind_tables(held_.passes[0], true);
    gate_->open();
    held_fences_[0]->wait_for(timeout_ns_);
    fail("the draft behind a row step was refused on card 1");
  }
  held_.at = HeldDraft::At::Shut;
  lead().closed_ = gate_.get();
}

void TpEngine::release_draft(bool empty) {
  if (!draft_shut()) throw std::logic_error("Inkling tp: no draft waits behind the row step");
  lead().closed_ = nullptr;
  if (const std::exception_ptr err = held_.release(*gate_, empty, [&](bool none) {
        for (auto& e : cards_) e->behind_tables(held_.passes[0], none);
      })) {
    draft_end();
    std::rethrow_exception(err);
  }
}

void TpEngine::draft_end() {
  if (held_.at == HeldDraft::At::None) return;
  if (draft_shut()) release_draft(true);
  if (held_.at == HeldDraft::At::Asked) {
    held_.at = HeldDraft::At::None;
    return;
  }
  call_slots_.clear();   // a failure of it takes its requests' state (fail)
  for (const TapDrafter::DraftRun& r : held_.passes[0]) call_slots_.push_back(r.slot);
  for (uint32_t r = 0; r < 2; ++r)
    if (!held_fences_[r]->wait_for(timeout_ns_))
      fail("the draft behind a row step on card " + std::to_string(r) + " did not finish within " +
           std::to_string(timeout_ns_ / 1000000) + " ms");
  held_.at = HeldDraft::At::None;
  if (!held_.empty) {
    check_crossings("a batched draft pass");
    for (const TapDrafter::DraftRun& r : held_.passes[0]) same_drafts(r.slot, "a batched draft pass");
  }
  call_slots_.clear();
}

void TpEngine::same_drafts(uint32_t slot, const char* what) {
  for (auto& e : cards_) e->take_drafts(slot);
  const auto ids = [&](uint32_t r) { return cards_[r]->draft_ids_->as<Control>()[slot].cur_token; };
  if (std::equal(ids(0) + 1, ids(0) + kRows, ids(1) + 1)) return;
  call_slots_.assign(1, slot);
  fail(std::string("the two cards' drafts differ after ") + what);
}

std::span<const uint32_t> TpEngine::verify(std::span<const uint32_t> ids) {
  common::round_verify();
  need_state(selected());   // a failed row step leaves its requests' rows pending
  if (pending()) throw std::logic_error("Commit pending Inkling rows before verifying again");
  if (ids.empty() || ids.size() > kRows || ids.size() > max_len() - position())
    throw std::invalid_argument("Inkling input rows exceed the context or verify width");
  for (const auto id : ids)
    if (id >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
  const auto m = uint32_t(ids.size());
  prepare(position() + m, "verify");
  const bool deep = lead().deep_verify(m, position());   // one choice for both cards
  both_lists([&](uint32_t r) -> auto& { return target(r, m, deep); },
             [&](Engine& e) { return Engine::verify_list(e.ctx_, m); },
             [&](Engine& e, l0::CmdList& list) {
               const auto first = e.kernels_.size();
               e.record_target(list, m, false, deep);
               if (m == 1) e.record_commit(list, m, 1);
               e.target_launches_[m - 1] = e.kernels_.size() - first;
             });
  const uint32_t pos = position();
  for (auto& e : cards_) {
    std::copy(ids.begin(), ids.end(), e->ctrl_->cur_token);
    e->ctrl_->pos = pos;
    e->ctrl_->n_active = m;
    e->lone_rows(pos, m);
    e->written_ = std::max(e->written_, pos + m);
    if (m == 1) e->set_commit_control(1);
  }
  run({target(0, m, deep).get(), target(1, m, deep).get()}, "a verify step");
  if (!std::equal(lead().ctrl_->out_token, lead().ctrl_->out_token + m, cards_[1]->ctrl_->out_token))
    fail("the two cards' predictions differ after a verify step");
  set_position(pos, m);
  prefill_logits_ = false;
  return {lead().ctrl_->out_token, m};
}

void TpEngine::commit(uint32_t rows) {
  const common::RoundCommit commit_part;
  const uint32_t m = pending();
  if (rows == 0 || rows > m) throw std::invalid_argument("Inkling commit must consume a prefix of the pending rows");
  if (lead().row_run_ >= 0) {   // its run of a row step: the count, committed with every run's at the next call
    for (auto& e : cards_) e->commit(rows);
    return;
  }
  if (m > 1) {
    both_lists([&](uint32_t r) -> auto& { return commit_list(r, m, rows); },
               [&](Engine& e) { return Engine::verify_list(e.ctx_, m); },
               [&](Engine& e, l0::CmdList& list) {
                 const auto first = e.kernels_.size();
                 e.record_commit(list, m, rows);
                 e.commit_launches_[m - 1][rows - 1] = e.kernels_.size() - first;
               });
    for (auto& e : cards_) e->set_commit_control(rows);
    run({commit_list(0, m, rows).get(), commit_list(1, m, rows).get()}, "a commit");
  }
  set_position(position() + rows, 0);
}

void TpEngine::read_logits(uint32_t row, std::span<float> out) {
  if (row >= pending() || out.size() != D::vocab_used)
    throw std::invalid_argument("Inkling logit read requires a pending row and the live vocabulary");
  lead().copy_logits(row, out);
}

void TpEngine::read_prefill_logits(std::span<float> out) { lead().copy_logits(0, out); }

// Both cards run the draft pass, its all-reduces crossing.
std::span<const uint32_t> TpEngine::propose(uint32_t anchor, uint32_t count, float temperature, uint64_t seed) {
  Engine& e0 = lead();
  if (!e0.buffers_.weights.draft || pending() || !position() || anchor >= D::vocab || count >= kRows ||
      count + 1 > max_len() - position())
    throw std::invalid_argument("Inkling draft is outside the committed context or the draft width");
  prepare(0, "propose");
  both_lists([&](uint32_t r) -> auto& { return cards_[r]->draft_list_; },
             [](Engine& e) { return l0::CmdList::regular(e.ctx_); },
             [](Engine& e, l0::CmdList& list) { e.record_draft(list); });
  for (auto& e : cards_) {
    e->ctrl_->cur_token[0] = anchor;
    e->ctrl_->pos = position();
    auto* dctl = reinterpret_cast<dflash::DFlashCtl*>(e->view_.dctl);
    dctl->k = kRows - 1;
    dctl->temperature = temperature;
    dctl->seed_lo = uint32_t(seed);
    dctl->seed_hi = uint32_t(seed >> 32);
  }
  run({e0.draft_list_.get(), cards_[1]->draft_list_.get()}, "a draft pass");
  if (!std::equal(e0.ctrl_->cur_token + 1, e0.ctrl_->cur_token + 1 + count, cards_[1]->ctrl_->cur_token + 1))
    fail("the two cards' drafts differ after a draft pass");
  return {e0.ctrl_->cur_token + 1, count};
}

void TpEngine::draft_rows(std::span<const DraftRun> runs) {
  for (const DraftRun& d : runs) need_state(d.slot);
  draft_end();
  if (broken_) restart_crossings();
  for (auto& e : cards_) e->flush_rows();
  for (const std::vector<DraftRun>& g : lead().draft_passes_of(runs)) {   // each card's half of every pass
    std::array<l0::CmdList*, 2> lists{};
    for (uint32_t r = 0; r < 2; ++r)
      lists[r] = &cards_[r]->draft_rows_list(g, [&, r](l0::CmdList& l) { close(l, r); });
    call_slots_.clear();   // a failure of this pass takes its group's requests' state (fail)
    for (const DraftRun& d : g) call_slots_.push_back(d.slot);
    run(lists, "a batched draft pass");
    call_slots_.clear();   // it ran: an error while the next group's list is recorded names none
  }
  for (const DraftRun& d : runs) same_drafts(d.slot, "a batched draft pass");
}

void TpEngine::profile_target(std::span<const uint32_t> ids) {
  // card 1's step beside card 0's profiled one, as profile_draft runs them
  Engine& e1 = *cards_[1];
  const auto m = uint32_t(ids.size());
  auto list = l0::CmdList::regular(e1.ctx_);
  e1.record_target(list, m, true);
  list.close();
  std::copy(ids.begin(), ids.end(), e1.ctrl_->cur_token);
  e1.ctrl_->pos = position();
  e1.ctrl_->n_active = m;
  e1.lone_rows(position(), m);
  e1.queue_.execute(list, fences_[1].get());
  lead().profile_target(ids);
  if (!fences_[1]->wait_for(timeout_ns_)) fail("card 1's profiled target step did not finish");
  pull_state();
  check_crossings("a profiled target step");
}

void TpEngine::profile_draft(uint32_t anchor) {
  Engine& e0 = lead();
  // card 1's pass beside card 0's profiled one (their all-reduces meet), then card 1 joined and the crossings read
  Engine& e1 = *cards_[1];
  if (!e1.draft_list_) {
    e1.draft_list_ = std::make_unique<l0::CmdList>(l0::CmdList::regular(e1.ctx_));
    const Engine::Recording recording{e1.draft_list_};
    e1.record_draft(*e1.draft_list_);
    close(*e1.draft_list_, 1);
  }
  e1.ctrl_->cur_token[0] = anchor;
  e1.ctrl_->pos = position();
  reinterpret_cast<dflash::DFlashCtl*>(e1.view_.dctl)->k = kRows - 1;
  e1.queue_.execute(*e1.draft_list_, fences_[1].get());
  e0.profile_draft(anchor);
  if (!fences_[1]->wait_for(timeout_ns_)) fail("card 1's draft pass did not finish");
  pull_state();
  check_crossings("a profiled draft pass");
}

uint32_t TpEngine::step_drafted(uint32_t anchor, uint32_t max_drafts, std::vector<uint32_t>& output) {
  Engine& e0 = lead();
  if (max_drafts > 0 && max_len() - position() > 1 && e0.buffers_.weights.draft && position()) {
    need_state(selected());   // a failed row step leaves its requests' rows pending
    if (pending()) throw std::logic_error("Commit pending Inkling rows before a drafted step");
    if (anchor >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
    // Engine::step_drafted's one submission a card: the draft, the verify, the commit by ink_accept's count.
    const uint32_t k = std::min({max_drafts, kRows - 1, max_len() - position() - 1});
    prepare(position() + k + 1, "step_drafted");
    const bool deep = e0.deep_verify(k + 1, position());
    const auto rounds = [&](uint32_t r) -> std::unique_ptr<l0::CmdList>& {
      return (deep ? cards_[r]->deep_rounds_ : cards_[r]->rounds_)[k - 1];
    };
    // in order, as one card's drafted round
    both_lists(rounds, [](Engine& e) { return l0::CmdList::regular(e.ctx_); },
               [&](Engine& e, l0::CmdList& list) {
                 e.record_step_inputs(list);
                 e.record_draft(list);
                 e.record_target(list, k + 1, true, deep);
                 e.record_commit(list, k + 1, 0, true);
                 e.record_step_outputs(list, true);
               });
    for (auto& e : cards_) {
      auto* io = e->step_io();
      io->cur_token[0] = anchor;
      io->pos = io->proj_pos = position();
      io->n_active = k + 1;
      io->k = kRows - 1;
      io->proj_n = 0;
      e->lone_rows(position(), k + 1);
      e->written_ = std::max(e->written_, position() + k + 1);
    }
    run({rounds(0).get(), rounds(1).get()}, "a drafted step");
    const auto* io = e0.step_io();
    const auto* io1 = cards_[1]->step_io();
    const uint32_t accepted = io->accepted;
    if (accepted != io1->accepted || !std::equal(io->drafts + 1, io->drafts + accepted, io1->drafts + 1) ||
        !std::equal(io->out_token, io->out_token + accepted, io1->out_token))
      fail("the two cards' drafts or predictions differ after a drafted step");
    uint32_t host_accepted = 1;
    while (host_accepted <= k && io->drafts[host_accepted] == io->out_token[host_accepted - 1]) ++host_accepted;
    contract_assert(accepted == host_accepted);
    // drafts[0] is not the anchor by now: argmax_stage2 wrote the last row's prediction there (Engine::step_drafted's)
    output.push_back(anchor);
    output.insert(output.end(), io->drafts + 1, io->drafts + accepted);
    set_position(position() + accepted, 0);
    prefill_logits_ = false;
    return io->out_token[accepted - 1];
  }
  output.push_back(anchor);
  return append(anchor);
}

uint32_t TpEngine::append(uint32_t token) {
  common::round_verify();
  need_state(selected());   // a failed row step leaves its requests' rows pending
  if (pending()) throw std::logic_error("Commit pending Inkling rows before appending");
  if (position() >= max_len()) throw std::invalid_argument("Inkling input rows exceed the context");
  if (token >= D::vocab) throw std::invalid_argument("An Inkling input token is outside its embedding table");
  prepare(position() + 1, "append");
  both_lists([&](uint32_t r) -> auto& { return cards_[r]->plain_; },
             [](Engine& e) { return l0::CmdList::regular_grouped(e.ctx_); },
             [](Engine& e, l0::CmdList& list) {
               e.record_step_inputs(list);
               e.record_target(list, 1, true);
               e.record_commit(list, 1, 1);
               e.record_step_outputs(list, false);
             });
  for (auto& e : cards_) {
    auto* io = e->step_io();
    io->pos = io->proj_pos = position();
    io->n_active = io->proj_n = 1;
    io->cur_token[0] = token;
    io->k = kRows - 1;
    e->written_ = std::max(e->written_, position() + 1);
  }
  run({cards_[0]->plain_.get(), cards_[1]->plain_.get()}, "a decode step");
  const uint32_t next = lead().step_io()->out_token[0];
  if (next != cards_[1]->step_io()->out_token[0]) fail("the two cards' predictions differ after a decode step");
  set_position(position() + 1, 0);
  prefill_logits_ = false;
  return next;
}

template <class F>
void TpEngine::in_host_order(const std::array<std::vector<Engine::SnapRun>, 2>& runs, bool both, F f) const {
  for (uint32_t t = 0; t <= uint32_t(SnapTensor::DraftTap); ++t) {
    const auto tensor = SnapTensor(t);
    std::array<const l0::Mem*, 2> mem{cards_[0]->snapshot_buffer(tensor), cards_[1]->snapshot_buffer(tensor)};
    if (!mem[0]) continue;
    std::vector<const Engine::SnapRun*> own;   // card 0's runs of the tensor
    for (const auto& r : runs[0])
      if (r.mem == mem[0]) own.push_back(&r);
    if (replicated(tensor)) {
      // the same runs on card 1 (the same buffer sizes): card 0's bytes, written to both on a load
      std::vector<const Engine::SnapRun*> peer;
      for (const auto& r : runs[1])
        if (r.mem == mem[1]) peer.push_back(&r);
      contract_assert(peer.size() == own.size());
      for (size_t i = 0; i < own.size(); ++i) {
        f(0u, tensor, *own[i], false);
        if (both) f(1u, tensor, *peer[i], true);
      }
      continue;
    }
    for (const auto* r : own) f(0u, tensor, *r, false);
    for (const auto& r : runs[1])
      if (r.mem == mem[1]) f(1u, tensor, r, false);
  }
}

size_t TpEngine::state_bytes() const {
  size_t n = 0;
  in_host_order({lead().state_runs(0), cards_[1]->state_runs(0)}, false,
                [&](uint32_t, SnapTensor, const Engine::SnapRun& r, bool) { n += r.bytes; });
  return n;
}

size_t TpEngine::kv_bytes(uint32_t positions) const {
  size_t n = 0;
  in_host_order({lead().kv_runs(0, positions), cards_[1]->kv_runs(0, positions)}, false,
                [&](uint32_t, SnapTensor, const Engine::SnapRun& r, bool) { n += r.bytes; });
  return n;
}

void TpEngine::snap_beside_wait() {
  for (auto& e : cards_) e->snap_beside_wait();
}

void TpEngine::snap_state_wait() {
  for (auto& e : cards_) e->snap_state_wait();
}

bool TpEngine::snap_beside_done() {
  return cards_[0]->snap_beside_done() && cards_[1]->snap_beside_done();
}

void TpEngine::save_state(void* host) {
  prepare(0, "save_state");
  for (auto& e : cards_) e->queue_.synchronize();
  // The copy engines, as Engine::save_state's (the rings' device-to-host runs at ~2/3 of the compute engine's time).
  auto* h = static_cast<std::byte*>(host);
  const uint32_t pos = shadow_ >= 0 ? shadow_pos_ : position();
  in_host_order({lead().state_runs(pos), cards_[1]->state_runs(pos)}, false,
                [&](uint32_t c, SnapTensor t, const Engine::SnapRun& r, bool) {
                  const Engine& e = *cards_[c];
                  const std::byte* from = static_cast<const std::byte*>(r.mem->ptr()) + r.offset;
                  if (shadow_ >= 0) {   // inside a mid-prompt hook: the block end's image (record_visit_shadow)
                    const auto& shadow = *e.buffers_.shadow.snapshot_shadow;
                    // the selected request's part of the tensor at its offset in the image
                    const size_t part = r.mem->size() / e.slots() * e.selected();
                    from = static_cast<const std::byte*>(shadow.ptr()) + shadow_ * (shadow.size() / 2) +
                           e.shadow_image(t) + r.offset - part;
                  }
                  if (r.zero) std::memset(h, 0, r.bytes);   // positions before 0: never read
                  else cards_[c]->snap_end().copy(h, from, r.bytes);
                  h += r.bytes;
                });
  if (!snap_beside_) snap_beside_wait();
}

void TpEngine::load_state(const void* host, uint32_t pos) {
  // A restore replaces the request's state, so it ends a failure as reset() does. The KV rows on the cards stay: the
  // caller loads those it does not count on (load_kv), and a failed call wrote only its own requests' rows, from their
  // positions on.
  draft_end();
  if (broken_) restart_crossings();
  lost_[selected()] = false;
  call_slots_.clear();
  if (slots() > 1)
    for (auto& e : cards_) e->drop_row_run();   // its rows of the last row step: a commit of none (as reset())
  prepare(0, "load_state");
  for (auto& e : cards_) e->queue_.synchronize();
  std::array<l0::CmdList, 2> lists{l0::CmdList::immediate_async(cards_[0]->ctx_),
                                   l0::CmdList::immediate_async(cards_[1]->ctx_)};
  const auto* h = static_cast<const std::byte*>(host);
  in_host_order({lead().state_runs(pos), cards_[1]->state_runs(pos)}, true,
                [&](uint32_t c, SnapTensor, const Engine::SnapRun& r, bool again) {
                  if (again) h -= r.bytes;   // card 0's bytes of a replicated run, once more for card 1
                  auto* to = static_cast<std::byte*>(r.mem->ptr()) + r.offset;
                  if (r.zero) lists[c].fill(to, 0, r.bytes);   // positions before 0: zeros, written on the card
                  else lists[c].copy(to, h, r.bytes);
                  h += r.bytes;
                });
  for (auto& l : lists) l.host_synchronize();
  set_position(pos, 0);
  for (auto& e : cards_) {
    e->ctrl_->pos = pos;   // a restore is not a step: whatever runs next may read pos before writing it
    e->ctrl_->n_active = 0;
    e->written_ = std::max(e->written_, pos);
  }
  prefill_logits_ = false;
}

void TpEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  if (!overlap_kv_) prepare(0, "save_kv");
  // Inside a mid-prompt hook the positions are final: the copies run on each card's copy engine beside the next
  // chunks (Engine::kv_store_) and are joined at the prompt's end.
  std::array<l0::CmdList*, 2> lists{};
  for (uint32_t c = 0; c < 2; ++c) {
    Engine& e = *cards_[c];
    if (overlap_kv_) {
      if (!e.kv_store_) e.kv_store_ = std::make_unique<l0::CmdList>(l0::CmdList::immediate_copy(e.ctx_));
      lists[c] = e.kv_store_.get();
    } else {
      e.queue_.synchronize();
      lists[c] = &e.snap_rows();
    }
  }
  auto* h = static_cast<std::byte*>(host);
  in_host_order({lead().kv_runs(begin, end), cards_[1]->kv_runs(begin, end)}, false,
                [&](uint32_t c, SnapTensor, const Engine::SnapRun& r, bool) {
                  lists[c]->copy(h, static_cast<const std::byte*>(r.mem->ptr()) + r.offset, r.bytes);
                  h += r.bytes;
                });
  if (!overlap_kv_ && !snap_beside_) snap_beside_wait();
}

void TpEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  prepare(end, "load_kv", begin);   // a shared page the restore writes made its own
  for (auto& e : cards_) e->queue_.synchronize();
  std::array<l0::CmdList, 2> lists{l0::CmdList::immediate_async(cards_[0]->ctx_),
                                   l0::CmdList::immediate_async(cards_[1]->ctx_)};
  const auto* h = static_cast<const std::byte*>(host);
  in_host_order({lead().kv_runs(begin, end), cards_[1]->kv_runs(begin, end)}, true,
                [&](uint32_t c, SnapTensor, const Engine::SnapRun& r, bool again) {
                  if (again) h -= r.bytes;
                  lists[c].copy(static_cast<std::byte*>(r.mem->ptr()) + r.offset, h, r.bytes);
                  h += r.bytes;
                });
  for (auto& l : lists) l.host_synchronize();
  for (auto& e : cards_) e->written_ = std::max(e->written_, end);
}

}  // namespace runtime::inkling2
