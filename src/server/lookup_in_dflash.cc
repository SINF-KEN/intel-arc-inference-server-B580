#include "server/lookup_in_dflash.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <utility>

namespace server {

LookupInDFlash::LookupInDFlash(const LookupInDFlashOptions& o) : o_(o), enter_(o.first_match), width_(o.wide_k) {
  if (o_.max_k == 0) throw std::invalid_argument("LookupInDFlash: max_k must be >= 1");
  if (o_.deep_k != 0 && o_.deep_k <= o_.wide_k)
    throw std::invalid_argument("LookupInDFlash: deep_k must exceed wide_k");
}

namespace {
// The ids a verify of n drafts yields (the pending one and the kept run) when each draft is kept with alpha.
double expected_ids(double alpha, uint32_t n) {
  double e = 1, p = 1;
  for (uint32_t i = 0; i < n; ++i) e += p *= alpha;
  return e;
}
}  // namespace

std::vector<uint32_t> LookupInDFlash::propose(const PromptLookup& m, uint32_t cap_k, const HeadRound* head) {
  // The pending id sits at pos = size() - 1; a source must lie before pos - window.
  const uint32_t pos = m.size() > 0 ? static_cast<uint32_t>(m.size()) - 1 : 0;
  const uint32_t source_before = pos > o_.window ? pos - o_.window : 0;
  uint32_t k = o_.max_k;
  if (cap_k > 0) k = std::min(k, cap_k);
  const uint32_t min_n = std::min(lookup_ ? kStayMatch : enter_, m.options().max_match);
  std::vector<uint32_t> d;
  double empirical_expected = -1.0;
  const auto fetch = [&](uint32_t ask_k, uint32_t req_n, uint32_t before) {
    if (!o_.confidence_scoring) return m.propose(ask_k, req_n, nullptr, before);
    auto sc = m.propose_scored(ask_k, req_n, before, o_.min_token_prob, o_.spec_factor, o_.spec_offset);
    if (sc.match_count > 1 && sc.ids.size() < ask_k) ++confidence_pruned;
    if (!sc.ids.empty()) empirical_expected = sc.expected_accept;
    return std::move(sc.ids);
  };
  if (lookup_ && hot_ && o_.wide_k > k && source_before > 0) {   // a hot run goes wide where it can
    d = fetch(width_, min_n, source_before);   // the width the run has earned
    if (d.size() < o_.wide_keep && d.size() > k) d.resize(k);
  } else if (source_before > 0) {
    d = fetch(k, min_n, source_before);
  }
  const bool was_store = store_active_;
  bool continued = false;
  store_candidate_ = store_active_ = cascade_active_ = jacobi_active_ = false;
  if (d.empty() && o_.in_window_cascade && cascade_cooldown_ == 0 && k > 0) {
    const uint32_t need = std::min(o_.cascade_min_draft, k);
    const uint32_t cmin = std::min(kEnterMatch, m.options().max_match);
    if (o_.confidence_scoring) {
      auto cd = m.propose_scored(k, cmin, PromptLookup::kNone, o_.min_token_prob, o_.spec_factor, o_.spec_offset);
      if (cd.ids.size() >= need && cd.expected_accept >= 0.65 * double(need)) {
        empirical_expected = cd.expected_accept;
        d = std::move(cd.ids);
        cascade_active_ = true;
      } else if (cd.match_count > 1) {
        ++confidence_pruned;
      }
    } else {
      std::vector<uint32_t> cd = m.propose(k, cmin, nullptr, PromptLookup::kNone);
      if (cd.size() >= need) {
        d = std::move(cd);
        cascade_active_ = true;
      }
    }
  }
  if (store_.enabled()) {
    continued = step_store(m, source_before);
    if (d.empty() && (!confirm_store_ || (lookup_ && was_store && continued))) {
      const auto ids = store_drafts();
      const uint32_t width = lookup_ && hot_ && ids.size() >= o_.wide_keep ? std::max(k, width_) : k;
      const auto draft = ids.first(std::min<size_t>(width, ids.size()));
      d.assign(draft.begin(), draft.end());
      store_active_ = !d.empty();
      empirical_expected = -1.0;
    }
  } else {
    store_run_.reset();
  }
  if (d.empty() && o_.jacobi_carry && k > 0 && m.size() > 0) {
    d = propose_jacobi(m.ids().back(), k);
    if (!d.empty()) jacobi_active_ = true;
  }
  if (!d.empty() && head != nullptr && head->cost > 0) {
    // the narrow verify (up to k drafts) or, past k, the wide one (wide_k + 1 rows whatever the source holds), the
    // better of them against the head's round; when empirical branch confidence is lower than look_.alpha(), tighten
    // the expected-accepted estimate so ambiguous suffixes yield to the neural drafter
    const double a = look_.alpha();
    const uint32_t n = std::min<uint32_t>(static_cast<uint32_t>(d.size()), k);
    double exp_n = expected_ids(a, n);
    if (empirical_expected >= 0.0) exp_n = std::min(exp_n, 1.0 + empirical_expected);
    double best = exp_n / head->verify(n + 1);
    uint32_t take = n;
    if (d.size() > k) {
      double exp_w = expected_ids(a, static_cast<uint32_t>(d.size()));
      if (empirical_expected >= 0.0) exp_w = std::min(exp_w, 1.0 + empirical_expected);
      const double w = exp_w / head->verify(o_.wide_k + 1);
      if (w > best) best = w, take = static_cast<uint32_t>(d.size());
    }
    if (best <= expected_ids(head_.alpha(), head->k) / head->cost) {
      ++yielded;
      d.clear();
      hot_ = false;
      streak_ = 0;
    } else {
      d.resize(take);
    }
  }
  if (d.empty()) {
    store_active_ = cascade_active_ = jacobi_active_ = false;
    if (lookup_) ++exits;   // the match is gone (or the head's round wins): back to DFlash
    lookup_ = false;
    return d;
  }
  if (jacobi_active_) {
    ++jacobi_hits;
    if (lookup_) {
      ++exits;
      lookup_ = hot_ = false;
      streak_ = 0;
      width_ = o_.wide_k;
    }
    return d;
  }
  if (cascade_active_) ++cascade_hits;
  if (!lookup_) {
    ++enters;
    entry_ = true;
  }
  if (store_active_ && !(was_store && continued)) ++session_counts.entries;
  lookup_ = true;
  return d;
}

void LookupInDFlash::observe(uint32_t proposed, uint32_t kept) {
  if (proposed == 0 || kept > proposed)
    throw std::invalid_argument("LookupInDFlash::observe: " + std::to_string(kept) + " kept of " +
                                std::to_string(proposed) + " lookup drafts");
  if (jacobi_active_) {
    jacobi_active_ = false;
    ++iterations;
    drafted += proposed;
    accepted += kept;
    return;
  }
  if (store_active_) {
    session_counts.drafted += proposed;
    session_counts.accepted += kept;
  }
  ++iterations;
  drafted += proposed;
  accepted += kept;
  look_.add(kept, kept + (kept < proposed), kDecay);
  const bool entry = std::exchange(entry_, false), left = kept < std::min(kStayAccepted, proposed);
  if (entry && left) enter_ = o_.first_match;
  if (!entry && kept == proposed && kept >= kStayAccepted) enter_ = kEnterMatch;
  const bool was_wide = proposed > o_.max_k;
  wide += was_wide;
  deep += o_.deep_k != 0 && proposed > o_.wide_k;
  streak_ = !was_wide && kept == proposed ? streak_ + 1 : 0;
  hot_ = was_wide ? kept >= o_.wide_keep : streak_ >= o_.wide_after;
  // a wide verify kept whole lets the next one ask for deep_k (the adapter checks the drafts in the narrowest
  // list that holds them: the source's remaining continuation decides the width), one kept at least half drops a
  // width (63 -> 31 -> 15), any other verify (or a cold run) goes back to wide_k. Two wide misses in a row
  // keep the request at wide_k.
  if (was_wide) {
    misses_ = kept < proposed ? misses_ + 1 : 0;
    if (misses_ >= 2 && !narrow_ && o_.deep_k != 0) {
      narrow_ = true;
      ++narrowed;
    }
  }
  uint32_t w = o_.wide_k;   // the list this verify ran on: the narrowest width holding its drafts
  while (w < proposed && w < o_.deep_k) w = 2 * w + 1;
  width_ = !was_wide || narrow_ || o_.deep_k == 0 ? o_.wide_k
           : kept == proposed                     ? o_.deep_k
           : 2 * kept >= proposed                 ? std::max((w - 1) / 2, o_.wide_k)
                                                  : o_.wide_k;
  if (cascade_active_) {
    cascade_active_ = false;
    const double f = double(kept) / double(proposed);
    cascade_ema_ = cascade_n_++ == 0 ? f : cascade_ema_ + kCascadeAlpha * (f - cascade_ema_);
    if (cascade_ema_ < kCascadeMinAccept) {
      cascade_cooldown_ = kCascadeCooldown;
      cascade_n_ = 0;
      ++cascade_standdowns;
    }
  }
  if (left) {
    lookup_ = hot_ = store_active_ = false;
    width_ = o_.wide_k;
    streak_ = 0;
    ++exits;
  }
}

void LookupInDFlash::observe_head(uint32_t made, uint32_t kept) {
  if (cascade_cooldown_ > 0) --cascade_cooldown_;
  if (made == 0) return;   // a plain step
  kept = std::min(kept, made);
  head_.add(kept, kept + (kept < made), kDecay);
  look_.fade(kLookFade, kLookPrior);
}

void LookupInDFlash::observe_verify_tail(std::span<const uint32_t> drafts, std::span<const uint32_t> verified,
                                         uint32_t kept) {
  if (!o_.jacobi_carry || drafts.empty() || verified.size() <= drafts.size()) return;
  const uint32_t k = static_cast<uint32_t>(drafts.size());
  if (kept >= k) return;
  const uint32_t tail_len = std::min<uint32_t>(kJacobiMaxLen, k - kept);
  if (tail_len == 0) return;
  // Cache the target's already-verified continuation following the rejected draft token drafts[kept]:
  // verified[kept + 1 .. kept + tail_len]. Update in place if this trigger already exists.
  const uint32_t trigger = drafts[kept];
  size_t slot = kJacobiSlots;
  for (size_t i = 0; i < jacobi_count_; ++i) {
    if (jacobi_[i].trigger == trigger) {
      slot = i;
      break;
    }
  }
  if (slot == kJacobiSlots) {
    slot = jacobi_head_;
    jacobi_head_ = (jacobi_head_ + 1) % kJacobiSlots;
    if (jacobi_count_ < kJacobiSlots) ++jacobi_count_;
  }
  JacobiEntry& e = jacobi_[slot];
  e.trigger = trigger;
  e.len = tail_len;
  for (uint32_t i = 0; i < tail_len; ++i) e.tokens[i] = verified[kept + 1 + i];
}

std::vector<uint32_t> LookupInDFlash::propose_jacobi(uint32_t pending, uint32_t cap_k) const {
  if (!o_.jacobi_carry || cap_k == 0 || jacobi_count_ == 0) return {};
  // Search newest-first so the most recent verified continuation wins.
  for (size_t step = 0; step < jacobi_count_; ++step) {
    const size_t idx = (jacobi_head_ + kJacobiSlots - 1 - step) % kJacobiSlots;
    const JacobiEntry& e = jacobi_[idx];
    if (e.trigger == pending && e.len > 0) {
      const uint32_t take = std::min(cap_k, e.len);
      return std::vector<uint32_t>(e.tokens, e.tokens + take);
    }
  }
  return {};
}

bool LookupInDFlash::step_store(const PromptLookup& m, uint32_t source_before) {
  auto answer = store_.take();
  const size_t previous = std::exchange(previous_size_, m.size());
  if (source_before && m.match(std::min(enter_, m.options().max_match), source_before).end !=
                           PromptLookup::kNone) {
    store_run_.reset();
    return false;
  }
  const auto tail = std::span(m.ids());
  const auto follows = [tail](const SessionStore::Answer& a) {
    if (a.step >= tail.size() || tail.size() - a.step >= a.ids.size()) return false;
    const auto committed = tail.subspan(a.step);
    return std::equal(committed.begin(), committed.end(), a.ids.begin());
  };
  const bool continued = store_run_ && follows(*store_run_);
  if (!continued) {
    store_run_.reset();
    if (answer && answer->step == previous && follows(*answer)) store_run_ = std::move(answer);
    store_ahead_ = false;
  }
  if (store_run_) {
    store_cursor_ = tail.size() - store_run_->step;
    if (!store_ahead_ && store_cursor_ >= store_run_->ids.size() / 2) {
      store_.read_ahead(uint64_t(store_run_->position) + store_run_->ids.size());
      store_ahead_ = true;
    }
  }
  const auto boundary = std::find_if(tail.rbegin(), tail.rbegin() + std::min<size_t>(64, tail.size()),
                                    [](uint32_t id) { return id >= PromptLookup::kBoundaryFloor; });
  store_.submit(tail.last(boundary - tail.rbegin()), tail.size());
  return continued;
}

std::span<const uint32_t> LookupInDFlash::store_drafts() const {
  if (!store_run_) return {};
  return std::span(store_run_->ids).subspan(store_cursor_);
}

std::vector<uint32_t> LookupInDFlash::candidate(const PromptLookup& m) {
  const uint32_t pos = m.size() > 0 ? static_cast<uint32_t>(m.size()) - 1 : 0;
  const uint32_t source_before = pos > o_.window ? pos - o_.window : 0;
  if (lookup_ || o_.wide_k == 0) return {};
  if (source_before) {
    auto d = m.propose(o_.wide_k, kConfirmMatch, nullptr, source_before);
    if (d.size() >= kWideMin) return d;
  }
  return store_candidate(o_.wide_k);
}

std::vector<uint32_t> LookupInDFlash::store_candidate(uint32_t cap) {
  if (o_.wide_k) cap = std::min(cap, o_.wide_k);
  if (lookup_ || !confirm_store_ || cap < 2 || !store_.enabled()) return {};
  const auto ids = store_drafts();
  if (ids.size() < std::min(kWideMin, cap)) return {};
  size_t width = std::min<size_t>(cap, ids.size());
  if (width > o_.max_k && width < o_.wide_keep) width = o_.max_k;
  if (width < 2) return {};
  const auto draft = ids.first(width);
  store_candidate_ = true;
  return {draft.begin(), draft.end()};
}

void LookupInDFlash::confirmed() {
  if (lookup_) throw std::logic_error("LookupInDFlash::confirmed: already in lookup");
  lookup_ = hot_ = true;
  width_ = o_.wide_k;
  ++enters;
  ++confirms;
  store_active_ = store_candidate_;
  if (store_active_) ++session_counts.entries;
}

}  // namespace server
