#include "mqb/engine/conductor.h"
#include "common/card_fault.h"
#include "common/chrome_trace.h"
#include "l0/written_once.h"
#include "mqb/draft_tree/rows.h"
#include "mqb/speculation/speculation_engine.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <format>
#include <limits>
#include <print>
#include <stdexcept>
#include <utility>

namespace mqb::engine {

namespace {
std::string ms(uint64_t ns) { return std::to_string(ns / 1000000ull) + " ms"; }
struct Joined {
  uint32_t id, with, card;
  float v;
};
}  // namespace

Conductor::Conductor(std::span<l0::Context* const> ctx, std::vector<std::unique_ptr<card::Card>> cards,
                     CopySeats& seats, const Memory& memory)
    : seats_(seats), requests_(std::max(memory.requests, 1u)), loan_(std::max(memory.loan, 1u)) {
  if (ctx.empty() || ctx.size() != cards.size() || ctx.size() > kMostCards)
    throw std::invalid_argument("mqb: a copy has 1 to " + std::to_string(kMostCards) + " cards and one card engine a card");
  for (size_t r = 0; r < ctx.size(); ++r) cards_.push_back(std::make_unique<Seat>(*ctx[r], std::move(cards[r])));
  in_place_.assign(requests_, 0);
  for (size_t r = 1; r < ctx.size(); ++r) side_.push_back(std::make_unique<SideThread>());
  gate_ = std::make_unique<l0::Gate>(std::vector<l0::Context*>(ctx.begin(), ctx.end()));
  pool_ = std::make_unique<mnemosyne::MQBMnemosyne>(memory.pages, requests_, memory.max_pages);
  copier_ = std::make_unique<mnemosyne::MQBCopier>(uint32_t(ctx.size()), requests_, [this](uint32_t card, mnemosyne::MQBCopier::Kind kind) {
    return cards_.at(card)->engine->copy_list(kind);
  });
  for (auto& c : cards_) pool_->add_card(c->engine->pool_card());
  pool_->add_copies({[this] { return copier_->saved(); }, [this] { copier_->save_wait(); }});
  for (auto& c : cards_) c->engine->bind(*pool_, *copier_);
  for (auto& c : cards_) c->engine->record_start();
}

Conductor::~Conductor() {
  // every list still on the cards ends before the queues and the card engines go
  if (held_at_ == Held::Shut) gate_->open();
  for (auto& c : cards_) {
    try {
      if (c->held_pending) c->held_fence.wait_for(step_ns_);
      if (c->pending) c->fence.wait_for(step_ns_);
    } catch (...) {
    }
  }
}

template <class F>
void Conductor::each(F&& f) {
  for (uint32_t r = 1; r < cards(); ++r) side_[r - 1]->start([&f, r] { f(r); });
  std::exception_ptr err;
  try {
    f(0u);
  } catch (...) {
    err = std::current_exception();
  }
  for (uint32_t r = 1; r < cards(); ++r) {
    try {
      side_[r - 1]->join();
    } catch (...) {
      if (!err) err = std::current_exception();
    }
  }
  if (err) std::rethrow_exception(err);
}

void Conductor::mark_failed() {
  for (uint32_t q : call_) {
    if (q >= lost_.size()) lost_.resize(size_t(q) + 1, 0);
    lost_[q] = 1;
    failed_.push_back(q);
    if (drafters_) drafters_->lost(q);
  }
  call_.clear();
  broken_ = true;
  seats_.release_events();
}

void Conductor::drafters(speculation::SpeculationEngine* drafters) {
  drafters_ = drafters;
  for (auto& c : cards_) c->engine->drafters(drafters);
}

size_t Conductor::state_bytes() const {
  return cards_[0]->engine->state_bytes() + (drafters_ ? drafters_->state_bytes() : 0);
}

size_t Conductor::kv_bytes(uint32_t positions) const {
  return cards_[0]->engine->kv_bytes(positions) + (drafters_ ? drafters_->kv_row_bytes() * positions : 0);
}

void Conductor::fail(const std::string& what) {
  mark_failed();
  throw std::runtime_error("mqb: " + what);
}

void Conductor::restart() {
  for (uint32_t r = 0; r < cards(); ++r) {
    Seat& c = *cards_[r];
    if (!c.pending) continue;
    if (!c.fence.wait_for(step_ns_))
      throw std::runtime_error("mqb: card " + std::to_string(r) + "'s failed call is still running");
    c.pending = false;
  }
  open();
  held_at_ = Held::None;
  for (uint32_t r = 0; r < cards(); ++r) {
    Seat& c = *cards_[r];
    if (!c.held_pending) continue;
    if (!c.held_fence.wait_for(step_ns_))
      throw std::runtime_error("mqb: card " + std::to_string(r) + "'s held lists are still running");
    c.held_pending = false;
  }
  // every card is idle: the crossings start from zero, and what belonged to the failed call's requests is dropped
  seats_.zero();
  for (auto& c : cards_) {
    c->engine->end(false);
    c->engine->forget(failed_);
  }
  failed_.clear();
  broken_ = false;
}

void Conductor::idle() {
  if (held() && drafters_) drafters_->ends_waiting();   // its words still name the rows of the draft before it
  if (held()) end_held();
  if (broken_) restart();
  for (auto& c : cards_) {
    c->engine->engine_free();
    if (c->engine->wants_idle()) c->engine->idle();
  }
}

void Conductor::profile(bool on) {
  idle();
  for (auto& c : cards_) c->engine->profile(on);
}

void Conductor::begin_call(std::span<const uint32_t> requests) {
  for (const uint32_t q : requests)
    if (lost(q))
      throw std::logic_error("mqb: request " + std::to_string(q) + " lost its state in a failed call: reset it first");
  idle();
  call_.assign(requests.begin(), requests.end());
  // a save of a request's state that still runs reads what this call rewrites
  for (const uint32_t q : call_) copier_->state_wait(q);
  settled_.clear();
}

void Conductor::submit(std::span<const uint32_t> takes, const Lists& lists, const char* what) {
  if (call_.empty()) call_.assign(takes.begin(), takes.end());
  for (uint32_t r = 0; r < cards(); ++r) {
    Seat& c = *cards_[r];
    c.lists.clear();
    lists(r, c.lists);
    if (const ze_command_list_handle_t report = seats_.report(r); report && !c.lists.empty()) c.lists.push_back(report);
  }
  seats_.reset_events();
  try {
    each([&](uint32_t r) {
      Seat& c = *cards_[r];
      if (c.lists.empty()) return;
      c.queue.execute(uint32_t(c.lists.size()), c.lists.data(), &c.fence);
      c.pending = true;
      // what rides right behind: nothing waits for it but the next submission's order
      if (!c.behind.empty()) c.queue.execute(uint32_t(c.behind.size()), c.behind.data(), nullptr);
      c.behind.clear();
      // what was held for this step: behind it, at the gate
      if (!c.held.empty()) {
        c.queue.execute(uint32_t(c.held.size()), c.held.data(), &c.held_fence);
        c.held_pending = true;
        c.held.clear();
      }
      c.engine->submitted();
    });
  } catch (...) {
    // one card's lists without another's: the crossings are out of step. What was submitted ends within the bound.
    mark_failed();
    for (auto& c : cards_) {
      try {
        if (c->pending && c->fence.wait_for(step_ns_)) c->pending = false;
      } catch (...) {
      }
    }
    throw;
  }
  for (uint32_t r = 0; r < cards(); ++r) {
    Seat& c = *cards_[r];
    if (!c.pending) continue;
    bool ended = false;
    try {
      ended = c.fence.wait_for(step_ns_);
    } catch (...) {   // the wait itself failed: the lists' end is unknown, as after a wait that ran out
      mark_failed();
      throw;
    }
    if (!ended) fail(std::string(what) + " on card " + std::to_string(r) + " did not finish within " + ms(step_ns_));
    c.pending = false;
  }
  for (uint32_t r = 0; r < cards(); ++r)
    if (const std::optional<std::string> f = seats_.failed(r))
      fail(std::string(what) + ": card " + std::to_string(r) + ": " + *f);
}

void Conductor::join(std::span<Candidates> h, std::vector<uint32_t>& ids, const char* what) {
  std::vector<Joined> best;
  for (;;) {
    const uint32_t rows = h[0].rows, W = h[0].width;
    uint32_t shares = 0, wholes = 0, first = cards();   // first: a card that holds candidates
    for (uint32_t r = 0; r < cards(); ++r) {
      if (h[r].rows != rows || h[r].width != W)
        throw std::logic_error("mqb: the cards disagree on the rows of " + std::string(what));
      if (h[r].takes) continue;
      ++(h[r].values != nullptr ? shares : wholes);
      first = std::min(first, r);
    }
    if (rows != 0 && (first == cards() || (shares != 0 && wholes != 0)))
      throw std::logic_error("mqb: the cards disagree on who holds the candidates of " + std::string(what));
    const size_t ids0 = ids.size();
    ids.resize(ids0 + rows);
    if (shares == 0) {   // whole on every card that holds them: equal, and handed to the cards that take them
      for (uint32_t r = 0; r < cards(); ++r) {
        if (r == first) continue;
        if (h[r].takes) {
          std::memcpy(h[r].ids, h[first].ids, size_t(rows) * W * 4);
          continue;
        }
        for (size_t i = 0; i < size_t(rows) * W; ++i)
          if (h[r].ids[i] != h[first].ids[i])
            fail(std::string(what) + ": card " + std::to_string(r) + " and card " + std::to_string(first) +
                 " differ at row " + std::to_string(i / W) + " (" + std::to_string(h[r].ids[i]) + " against " +
                 std::to_string(h[first].ids[i]) + ")");
      }
      for (uint32_t i = 0; i < rows; ++i) ids[ids0 + i] = h[first].ids[size_t(i) * W];
    } else {
      const uint32_t real = h[first].real;
      const auto before = [real](const Joined& a, const Joined& b) {
        if ((a.id < real) != (b.id < real)) return a.id < real;
        const bool na = std::isnan(a.v), nb = std::isnan(b.v);
        if (na || nb) return na && nb ? a.card > b.card : nb;
        if (a.v != b.v) return a.v > b.v;
        return a.id != b.id ? a.id < b.id : a.card < b.card;
      };
      for (uint32_t i = 0; i < rows; ++i) {
        const size_t at = size_t(i) * W;
        best.clear();
        for (uint32_t r = 0; r < cards(); ++r) {
          if (h[r].takes) continue;
          for (uint32_t c = 0; c < W; ++c) {
            Joined x{h[r].ids[at + c], h[r].with ? h[r].with[at + c] : 0, r, 0.0f};
            std::memcpy(&x.v, &h[r].values[at + c], 4);
            best.push_back(x);
          }
        }
        if (W == 1)   // the best one alone
          std::swap(best[0], *std::min_element(best.begin(), best.end(), before));
        else
          std::stable_sort(best.begin(), best.end(), before);
        for (uint32_t r = 0; r < cards(); ++r)
          for (uint32_t c = 0; c < W; ++c) {
            h[r].ids[at + c] = best[c].id;
            if (W > 1 && h[r].values) std::memcpy(&h[r].values[at + c], &best[c].v, 4);
            if (h[r].with) h[r].with[at + c] = best[c].with;
          }
        ids[ids0 + i] = best[0].id;
      }
    }
    if (!h[0].more) break;
    for (uint32_t r = 0; r < cards(); ++r) {
      if (!h[r].more) throw std::logic_error("mqb: the cards disagree on the rows of " + std::string(what));
      h[r] = *h[r].more;
    }
  }
}

std::span<const uint32_t> Conductor::step(uint32_t list, std::span<const Run> runs, bool best) {
  namespace trace = common::chrome_trace;
  trace::ScopedSpan span(trace::kPidCpu, trace::current_main_tid(), "engine", "decode_step");
  std::vector<uint32_t> requests;
  for (const Run& r : runs) requests.push_back(r.request);
  begin_call(requests);
  // Every card's host half. Card 0's refusal changes nothing; a later card's finds cards that have begun: nothing
  // is submitted, and the step's requests lose their state.
  std::array<card::Work, kMostCards> work;
  uint32_t begun = 0;
  try {
    for (; begun < cards(); ++begun) work[begun] = cards_[begun]->engine->begin({list, runs, best});
  } catch (...) {
    for (uint32_t r = 0; r < begun; ++r) cards_[r]->engine->end(false);
    if (begun > 0)
      mark_failed();
    else
      call_.clear();
    throw;
  }
  for (uint32_t r = 0; r < cards(); ++r) {
    cards_[r]->behind.assign(work[r].behind.begin(), work[r].behind.end());
    for (const uint32_t q : work[r].also)
      if (!std::ranges::contains(call_, q)) call_.push_back(q);
  }
  if (drafters_) {   // the rows each request may keep at most; a draft asked behind this step is held here
    const card::Card& c0 = *cards_[0]->engine;
    std::vector<speculation::KeptRows> most;
    for (const model::StepRun& r : c0.step_runs())
      most.push_back({r.request, c0.step_key(), r.row0, uint32_t(r.ids.size()), r.pos, !draft_tree::is_chain(r.parent)});
    drafters_->step(most);
  }
  if (held_at_ == Held::Asked) {   // the held submission's lists, behind the gate's
    gate_->shut();
    bool any = false;
    for (uint32_t r = 0; r < cards(); ++r) {
      Seat& c = *cards_[r];
      c.held.clear();
      held_lists_(r, c.held);
      any = any || !c.held.empty();
    }
    for (uint32_t r = 0; any && r < cards(); ++r) {
      Seat& c = *cards_[r];
      c.paths.clear();   // a kept branch's rows are in order before the held lists read them
      c.engine->hold_paths(c.paths);
      c.held.insert(c.held.begin(), c.paths.begin(), c.paths.end());
      if (c.held.empty()) continue;
      c.held.insert(c.held.begin(), gate_->list(r));
      if (const ze_command_list_handle_t report = seats_.report(r, true)) c.held.push_back(report);
    }
    held_at_ = any ? Held::Shut : Held::None;
    for (auto& c : cards_)
      if (any) c->engine->engine_waits();
  }
  submit(requests, [&](uint32_t r, std::vector<ze_command_list_handle_t>& out) {
    out.assign(work[r].lists.begin(), work[r].lists.end());
  }, "a step");
  std::array<Candidates, kMostCards> h;
  for (uint32_t r = 0; r < cards(); ++r) h[r] = cards_[r]->engine->found();
  ids_.clear();
  join({h.data(), cards()}, ids_, "a step");
  for (auto& c : cards_) c->engine->end(true);
  call_.clear();
  ++steps_since_;
  return ids_;
}

void Conductor::prompt_call(std::string said) {
  last_prompt_ = std::move(said);
  steps_since_ = 0;
  ++prompt_calls_;
  if (const uint32_t n = l0::written_once::calls(); n != 0 && prompt_calls_ % n == 0) memory_check();
}

void Conductor::memory_check() {
  if (!l0::written_once::on()) return;
  const auto t0 = std::chrono::steady_clock::now();
  const l0::written_once::Seen seen = l0::written_once::check();
  if (seen.damage)
    common::card_fault(std::format("card memory that is written once holds other bytes: {}; found behind prompt call {} and "
                                   "{} steps, it was right behind prompt call {}; the last one: {}",
                                   seen.damage->text(), prompt_calls_, steps_since_, checked_, last_prompt_));
  checked_ = prompt_calls_;
  if (seen.compared != 0 && seen.first == 0 && !std::exchange(memory_told_, true))
    std::print(stderr, "memory check: {:.1f} GB on {} cards are as written, {:.0f} ms a check\n", double(seen.compared) / 1e9,
               cards(), std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
}

void Conductor::call(std::span<const uint32_t> requests, const Lists& lists, const char* what, const Found& found,
                     uint32_t ahead) {
  begin_call(requests);
  // The pages of the rows the lists write ahead of each request, before anything is submitted, and the requests'
  // table on the cards: a call that cannot have them changes nothing.
  try {
    for (const uint32_t q : requests)
      if (ahead != 0) cards_[0]->engine->need_pages(q, ahead, what);
  } catch (...) {
    call_.clear();
    throw;
  }
  for (auto& c : cards_) c->engine->sync_tables();
  // The model's Keep lists that wait ride first: what these lists read of the last step (a kept path's rows, a state)
  // is in its place behind them.
  std::array<card::Work, kMostCards> work;
  for (uint32_t r = 0; r < cards(); ++r) {
    cards_[r]->engine->keeps(work[r]);
    for (const uint32_t q : work[r].also)
      if (!std::ranges::contains(call_, q)) call_.push_back(q);
  }
  submit(requests, [&](uint32_t r, std::vector<ze_command_list_handle_t>& out) {
    out.assign(work[r].lists.begin(), work[r].lists.end());
    lists(r, out);
  }, what);
  if (found) {
    std::array<Candidates, kMostCards> h;
    for (uint32_t r = 0; r < cards(); ++r) h[r] = found(r);
    std::vector<uint32_t> firsts;
    if (h[0].rows != 0) join({h.data(), cards()}, firsts, what);
  }
  call_.clear();
}

void Conductor::hold(std::span<const uint32_t> requests, Lists lists, Found found) {
  if (held()) end_held();
  held_requests_.assign(requests.begin(), requests.end());
  held_lists_ = std::move(lists);
  held_found_ = std::move(found);
  held_at_ = Held::Asked;
}

void Conductor::open() {
  if (held_at_ != Held::Shut) return;
  for (auto& c : cards_) c->engine->gate_opens();
  gate_->open();
  held_at_ = Held::Runs;
}

void Conductor::end_held() {
  if (held_at_ == Held::None) return;
  if (held_at_ == Held::Asked) {
    held_at_ = Held::None;
    return;
  }
  open();
  held_at_ = Held::None;
  call_ = held_requests_;   // a failure of it takes these requests' state
  for (uint32_t r = 0; r < cards(); ++r) {
    Seat& c = *cards_[r];
    if (!c.held_pending) continue;
    bool ended = false;
    try {
      ended = c.held_fence.wait_for(step_ns_);
    } catch (...) {
      mark_failed();
      throw;
    }
    if (!ended) fail("the lists held behind a step on card " + std::to_string(r) + " did not finish within " + ms(step_ns_));
    c.held_pending = false;
  }
  if (broken_) {   // the step in front of the gate failed and has said so: nothing these lists found is read
    call_.clear();
    return;
  }
  for (uint32_t r = 0; r < cards(); ++r)
    if (const std::optional<std::string> f = seats_.failed(r))
      fail("the lists held behind a step: card " + std::to_string(r) + ": " + *f);
  if (held_found_) {
    std::array<Candidates, kMostCards> h;
    for (uint32_t r = 0; r < cards(); ++r) h[r] = held_found_(r);
    std::vector<uint32_t> firsts;
    if (h[0].rows != 0) join({h.data(), cards()}, firsts, "the lists held behind a step");
  }
  call_.clear();
}

void Conductor::lose(uint32_t request) {
  if (request >= lost_.size()) lost_.resize(size_t(request) + 1, 0);
  lost_[request] = 1;
  failed_.push_back(request);
  if (drafters_) drafters_->lost(request);
  broken_ = true;
}

void Conductor::prompted(uint32_t request, uint32_t pos) {
  settled_.clear();
  for (auto& c : cards_) c->engine->prompted(request, pos, c->engine->pending(request));
}

Conductor::Best Conductor::best() {
  std::array<Candidates, kMostCards> h;
  for (uint32_t r = 0; r < cards(); ++r) h[r] = cards_[r]->engine->best();
  if (h[0].rows == 0) return {};
  std::vector<uint32_t> firsts;
  join({h.data(), cards()}, firsts, "a step's best ids");
  const Candidates c = cards_[0]->engine->best();   // every card holds the joined rows
  const size_t n = size_t(c.rows) * c.width;
  best_ids_.assign(c.ids, c.ids + n);
  best_values_.assign(n, 0.0f);
  if (c.values) {
    // the joined rows' logits as read_rows() gives a whole row's; the places behind a row's last id hold no logit
    std::memcpy(best_values_.data(), c.values, n * sizeof(float));
    for (uint32_t r = 0; r < c.rows; ++r) {
      const auto row = best_values_.begin() + size_t(r) * c.width;
      cards_[0]->engine->shape_logits({row, std::find(row, row + c.width, -std::numeric_limits<float>::infinity())});
    }
  }
  return {c.rows, c.width, best_ids_.data(), c.values ? best_values_.data() : nullptr};
}

uint32_t Conductor::joined_head(uint32_t request) {
  std::array<Candidates, kMostCards> h;
  for (uint32_t r = 0; r < cards(); ++r) h[r] = cards_[r]->engine->head(request);
  std::vector<uint32_t> id;
  call_.assign(1, request);
  join({h.data(), cards()}, id, "a prompt's head");
  call_.clear();
  set_pending(request, id.at(0));
  return id[0];
}

bool Conductor::borrow_pages() {
  const uint32_t most = cards_[0]->engine->lends();
  const uint32_t want = std::min(loan_, most - std::min(most, pool_->borrowed_now()));
  if (want == 0) return false;
  idle();
  std::array<uint32_t, kMostCards> got{};
  uint32_t n = want;
  for (uint32_t r = 0; r < cards(); ++r) n = std::min(n, got[r] = cards_[r]->engine->lend_pages(want));
  for (uint32_t r = 0; r < cards(); ++r)
    if (got[r] > n) cards_[r]->engine->take_back(got[r] - n);
  if (n == 0) return false;
  pool_->grow(n);
  borrowed_.push_back(n);
  return true;
}

bool Conductor::give_back_pages() {
  if (borrowed_.empty() || !pool_->shrink(borrowed_.back())) return false;
  idle();
  for (auto& c : cards_) c->engine->take_back(borrowed_.back());
  borrowed_.pop_back();
  return true;
}

uint32_t Conductor::pages_in_last(uint32_t request) const {
  return borrowed_.empty() ? 0 : pool_->held_from(request, pool_->pages_total() - borrowed_.back());
}

void Conductor::borrows_itself() {
  borrows_itself_ = true;
  pool_->set_borrow([this] { return borrow_pages(); });
}

bool Conductor::take_pages(uint32_t request, uint32_t upto) {
  while (!cards_[0]->engine->take_pages(request, upto))
    if (!borrows_itself_ || !borrow_pages()) return false;
  return true;
}

void Conductor::read_head(uint32_t request, float* host, size_t width) {
  for (auto& c : cards_) c->engine->read_head(request, host, width, held());
}

void Conductor::keep(std::span<const Keep> keeps) {
  settled_.clear();
  for (auto& c : cards_) c->engine->keep(keeps);
  if (!drafters_) return;
  const card::Card& c0 = *cards_[0]->engine;
  std::vector<speculation::KeptRows> kept;
  for (const Keep& k : keeps) {
    bool moved = false;
    for (uint32_t j = 0; j < k.path.size(); ++j) moved = moved || k.path[j] != j;
    kept.push_back({k.request, c0.list(k.request), c0.row0(k.request), k.rows, c0.base(k.request), moved});
  }
  drafters_->kept(kept, true);
}

void Conductor::settle(uint32_t request) {
  if (std::ranges::contains(settled_, request)) return;
  if (drafters_) drafters_->settle();   // its follows put off run now, a draft that waits is ended
  const uint32_t one[1] = {request};
  begin_call(one);
  std::array<card::Work, kMostCards> work;
  for (uint32_t r = 0; r < cards(); ++r) work[r] = cards_[r]->engine->settle(request);
  submit(one, [&](uint32_t r, std::vector<ze_command_list_handle_t>& out) {
    out.assign(work[r].lists.begin(), work[r].lists.end());
  }, "a flush");
  for (auto& c : cards_) c->engine->end(true);
  call_.clear();
  settled_.push_back(request);
}

void Conductor::read_rows(uint32_t row0, uint32_t n, float* host, size_t width) {
  for (auto& c : cards_) c->engine->read_rows(row0, n, host, width);
}

void Conductor::set_pending(uint32_t request, uint32_t id) {
  for (auto& c : cards_) c->engine->set_pending(request, id);
}

void Conductor::reset(uint32_t request) {
  settled_.clear();
  idle();
  copier_->state_wait(request);   // a save of it that still runs reads what is written here
  for (auto& c : cards_) c->engine->reset(request);
  if (drafters_) drafters_->reset(request);
  if (request < lost_.size()) lost_[request] = 0;
}

void Conductor::save_state(uint32_t request, void* host) {
  settle(request);
  pieces_.clear();
  for (auto& c : cards_) c->engine->state_pieces(request, pos(request), false, false, pieces_);
  const size_t own = cards_[0]->engine->state_bytes();   // the model's part of the image, the drafters' behind it
  for (uint32_t r = 0; drafters_ && r < cards(); ++r) drafters_->state_pieces(request, r, pos(request), own, false, false, pieces_);
  const std::span<uint8_t> image{static_cast<uint8_t*>(host), own};
  // once the copies have ended, wherever the request stands by then: a model whose image holds words no card has
  // patches them
  copier_->save(request, true, pieces_, host, [this, request, at = pos(request), image] {
    for (auto& c : cards_) c->engine->saved(request, at, image);
  });
}

void Conductor::save_snapshot(uint32_t request, uint32_t at, void* host) {
  pieces_.clear();
  for (auto& c : cards_) c->engine->state_pieces(request, at, false, true, pieces_);
  const size_t own = cards_[0]->engine->state_bytes();
  for (uint32_t r = 0; drafters_ && r < cards(); ++r) drafters_->state_pieces(request, r, at, own, false, true, pieces_);
  // once the copies have ended the model is told, with the point the image stands at
  const std::span<uint8_t> image{static_cast<uint8_t*>(host), own};
  std::function<void()> after = [this, request, at, image] {
    for (auto& c : cards_) c->engine->saved(request, at, image);
  };
  if (in_place_.at(request)) copier_->save(request, /*state=*/true, pieces_, host, std::move(after));
  else copier_->save_image(request, pieces_, host, std::move(after));
}

void Conductor::load_state(uint32_t request, const void* host, uint32_t pos) {
  settled_.clear();
  idle();
  copier_->state_wait(request);
  for (auto& c : cards_) c->engine->restoring(request, pos);
  if (drafters_) drafters_->restoring(request);   // rows it kept and put off do not land behind the stored chat
  pieces_.clear();
  for (auto& c : cards_) c->engine->state_pieces(request, pos, true, false, pieces_);
  const size_t own = cards_[0]->engine->state_bytes();
  for (uint32_t r = 0; drafters_ && r < cards(); ++r) drafters_->state_pieces(request, r, pos, own, true, false, pieces_);
  if (request < lost_.size()) lost_[request] = 0;   // the restore gives the request a state again
  const std::span<const uint8_t> image{static_cast<const uint8_t*>(host), own};
  copier_->restore(request, pieces_, host, [this, request, pos, image] {
    for (auto& c : cards_) c->engine->restored(request, pos, image);
  });
}

void Conductor::save_kv(uint32_t request, uint32_t begin, uint32_t end, void* host) {
  settle(request);
  pieces_.clear();
  for (auto& c : cards_) c->engine->kv_pieces(request, begin, end, false, pieces_);
  for (uint32_t r = 0; drafters_ && begin < end && r < cards(); ++r)
    drafters_->kv_pieces(request, r, begin, end, cards_[0]->engine->kv_bytes(end - begin), false, pieces_);
  // its pages stay as they are until the copies end
  if (copier_->save_beside() || copier_->in_hook(0)) pool_->reading(request, end);
  copier_->save(request, false, pieces_, host);
}

void Conductor::load_kv(uint32_t request, uint32_t begin, uint32_t end, const void* host) {
  settled_.clear();
  idle();
  pool_->need(request, end, begin, begin, "mqb", "a restore");
  pool_->wrote(request, end);
  pieces_.clear();
  for (auto& c : cards_) c->engine->kv_pieces(request, begin, end, true, pieces_);
  for (uint32_t r = 0; drafters_ && begin < end && r < cards(); ++r)
    drafters_->kv_pieces(request, r, begin, end, cards_[0]->engine->kv_bytes(end - begin), true, pieces_);
  copier_->restore(request, pieces_, host);
}

}  // namespace mqb::engine
