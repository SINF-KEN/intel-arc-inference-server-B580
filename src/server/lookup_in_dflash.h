#pragma once
// `b70-serve --spec dflash`: prompt lookup inside DFlash - the policy. Pure host
// code over the server's matcher (server::PromptLookup, which holds the prompt and every id consumed so far, the
// pending one included); unit-tested by tests/server/lookup_in_dflash_test.cc.
//
// DFlash stays the proposer; lookup takes over only where it is near-certain and the drafter is blind:
//   - ENTER lookup when the matcher finds a continuation match of >= kEnterMatch (8) ids whose source lies BEYOND the
//     drafter's window (source position < pos - window, pos = the pending id's position; the drafter's ring holds
//     positions pos - window .. pos - 1, so a copy from inside it is DFlash's own business). With first_match the first
//     entry needs that many ids instead: the fixed text around a tool call (its tags, a parameter's name) repeats 8 ids
//     and more of an earlier call or of the tool definitions and then goes on differently, and such a verify keeps
//     fewer ids than a drafter round. A run whose second or later verify keeps every draft is a copy: from then on 8
//     ids enter, until an entry's first verify falls below the STAY bar;
//   - STAY while each lookup verify keeps >= kStayAccepted (3) drafts (or every draft, when fewer than 3 were
//     verified: a match cut short by a boundary or the engine's max_verify_k is not a miss) AND a match of
//     >= kStayMatch (3) ids beyond the window still exists; EXIT to DFlash otherwise - and re-entering needs 8 again
//     (a match of 3 alone does not pay on free generation, so a short match only continues a copy that is already
//     paying);
//   - full-depth lookup verify: K = max_k (the server's --spec-max, the drafter's deepest K), capped by the drafts the
//     match has (PromptLookup::propose stops at a boundary) - not AdaptiveK's DFlash-tuned K.
// The constants are code constants, not flags; the window is the drafter's own (runtime::TapDrafter::window(), 2048 for
// Qwen3.8's DFlash2), so a drafter with another window needs no change here.
//
// What the engine does with the answer (EngineIface::step_drafts_or_many): drafts -> they are verified on the tap
// verify list (the drafter's draft pass skipped, its projection of the committed rows kept, so the ring is warm at the
// exit); no drafts -> one DFlash iteration.
#include <cstdint>
#include <functional>
#include <vector>

#include "server/prompt_lookup.h"
#include "server/session_store.h"

namespace server {

// lookup inside MTP on one card, the engine's wide verify list: long runs go wide.
//   - HOT: the last lookup verify kept every draft it checked (or, wide, >= kWideMin of them): the next one asks the
//     matcher for up to wide_k drafts and, when the source continues for >= kWideMin, checks them all in one wide verify
//     (fewer: the usual max_k);
//   - a short match the drafter confirms (candidate() / confirmed()): outside lookup, the continuation of the context's
//     longest match of any length >= 2, when it holds >= kWideMin drafts; the engine adapter checks it against the MTP
//     head's first two drafts and, when they agree, verifies the candidate wide and calls confirmed() - lookup is
//     entered hot (a suffix match alone, below 8 ids, does not pay against MTP).
// wide_k 0 (the default, every engine without the wide list) is the policy above unchanged.
// deep_k, the engine's widest list: 31 or 63 drafts: a run earns its width - a hot run's first wide verify
// asks for wide_k drafts; one that keeps every draft it checked lets the next one ask for deep_k (checked in the
// narrowest list that holds what the source still has), one that keeps at least half drops the next one a width, one
// that keeps fewer goes back to wide_k (below kWideMin kept the run is no longer hot, as above). A request whose last
// two wide verifies both missed (kept fewer than they checked) stays at wide_k to its end: text whose copied runs break
// every few dozen ids does not pay at the wider lists.
struct LookupInDFlashOptions {
  uint32_t window = 2048;   // the drafter's window: a source must lie before pos - window
  uint32_t max_k = 7;       // the lookup verify's depth (--spec-max)
  uint32_t wide_k = 0;      // the engine's wide verify depth (runtime::Engine::kWideK), 0 = none
  uint32_t deep_k = 0;      // the engine's widest verify depth (runtime::Engine::widest_k), 0 = none
  // An engine whose wide verify costs more plain steps sets the bars higher (EngineIface::lookup_policy): a wide verify
  // needs, and stays hot with, >= wide_keep drafts; a run goes wide after wide_after narrow lookup verifies in a row
  // that kept every draft.
  uint32_t wide_keep = 8;
  uint32_t wide_after = 1;
  // Suffix-cascade bypass inside the drafter's window: when an exact match of >= kEnterMatch ids anywhere in the
  // context yields >= cascade_min_draft continuation drafts, skip the GPU draft pass (backed off on low acceptance).
  bool in_window_cascade = false;
  uint32_t cascade_min_draft = 4;
  // Confidence-scored suffix continuation pruning (empirical branch ratio across all occurrences).
  bool confidence_scoring = true;
  double min_token_prob = 0.15;
  double spec_factor = 1.5;
  uint32_t spec_offset = 2;
  // Jacobi carry: reuse already-verified unaccepted target tail tokens when suffix lookup misses.
  bool jacobi_carry = false;
  uint32_t first_match = 8;   // ENTER's ids until this request has copied (LookupInDFlash::kFirstMatch in a drafter)
};

// lookup inside MTP: the head's round a lookup verify would replace, in plain steps of the server's round costs
// (LiveCost). With it, propose() takes the narrow or wide verify with the most expected ids a plain step and only when
// that beats the head's round: expected ids from each proposer's own acceptance this request (a draft kept with alpha,
// the run cut at the first miss), the head's from observe_head(), lookup's from observe().
struct HeadRound {
  uint32_t k = 0;                                // the head's K this iteration
  double cost = 0;                               // its round: the draft pass and the K + 1-row verify
  std::function<double(uint32_t rows)> verify;   // a lookup verify of `rows` rows (its drafts free)
};

struct SessionLookupCounts {
  uint64_t entries = 0, drafted = 0, accepted = 0;
};

class LookupInDFlash {
 public:
  static constexpr uint32_t kEnterMatch = 8;     // ENTER: a match of >= 8 ids beyond the window
  static constexpr uint32_t kFirstMatch = 12;    // ... and first_match for lookup inside a drafter
  static constexpr uint32_t kStayAccepted = 3;   // STAY: each lookup verify keeps >= 3 drafts ...
  static constexpr uint32_t kStayMatch = 3;      // ... and a match of >= 3 ids beyond the window remains
  static constexpr uint32_t kWideMin = 8;        // a wide verify needs >= 8 drafts (and keeps it hot)
  static constexpr uint32_t kConfirmMatch = 2;   // ... a confirmed candidate's shortest match

  explicit LookupInDFlash(const LookupInDFlashOptions& o = {});

  // A request starts in DFlash (the counters are kept: they are the server's whole run).
  void reset(SessionStore::Client store = {}, bool confirm_store = false) {
    lookup_ = hot_ = narrow_ = entry_ = false;
    enter_ = o_.first_match;
    width_ = o_.wide_k;
    misses_ = streak_ = 0;
    head_ = Rate{kHeadPrior};
    look_ = Rate{kLookPrior};
    store_ = std::move(store);
    confirm_store_ = confirm_store;
    store_run_.reset();
    previous_size_ = store_cursor_ = 0;
    store_active_ = store_candidate_ = store_ahead_ = false;
    cascade_active_ = false;
    cascade_ema_ = 0.0;
    cascade_n_ = 0;
    cascade_cooldown_ = 0;
    jacobi_count_ = 0;
    jacobi_head_ = 0;
    jacobi_active_ = false;
    session_counts = {};
  }

  // This iteration's lookup drafts, or none (a DFlash iteration). `m` holds every id consumed so far and the pending
  // one; its size() is the pending id's position + 1. Entering or leaving lookup happens here; `cap_k` is the engine's
  // bound for this iteration (0 = no bound beyond max_k).
  // `head` (lookup inside MTP): the round it would replace - none proposed when the head's expected ids a plain step
  // are the larger (the run leaves lookup, as an exit).
  std::vector<uint32_t> propose(const PromptLookup& m, uint32_t cap_k = 0, const HeadRound* head = nullptr);
  // What the lookup iteration just proposed did: `accepted` of `proposed` drafts kept (proposed > 0). Below the STAY
  // bar the policy exits to DFlash.
  void observe(uint32_t proposed, uint32_t accepted);
  // an MTP iteration: `accepted` of the head's `drafted` drafts kept (HeadRound's acceptance).
  void observe_head(uint32_t made, uint32_t accepted);
  // Record the unaccepted verified target tail from any verify round (`drafts` of size k, `verified` of size k + 1,
  // `kept` < k accepted) so a later lookup miss on a carried trigger can propose the verified continuation at zero cost.
  void observe_verify_tail(std::span<const uint32_t> drafts, std::span<const uint32_t> verified, uint32_t kept);
  // Propose a zero-cost Jacobi carry continuation for `pending` (empty if no cached entry matches).
  std::vector<uint32_t> propose_jacobi(uint32_t pending, uint32_t cap_k) const;
  // outside lookup, the continuation a drafter may confirm (empty below kWideMin drafts or without
  // wide_k); confirmed() enters lookup hot - the iteration's observe() follows as for any lookup verify.
  std::vector<uint32_t> candidate(const PromptLookup& m);
  std::vector<uint32_t> store_candidate(uint32_t cap);
  void confirmed();

  bool in_lookup() const { return lookup_; }
  double alpha() const { return look_.alpha(); }   // the odds a lookup draft is kept (this request's lookup verifies)
  const LookupInDFlashOptions& options() const { return o_; }

  SessionLookupCounts session_counts;  // this request

  // Counters since construction.
  uint64_t enters = 0, exits = 0, iterations = 0, drafted = 0, accepted = 0;
  uint64_t wide = 0, confirms = 0;   // wide verifies, confirmed entries
  uint64_t deep = 0;                 // the wide verifies past wide_k drafts
  uint64_t narrowed = 0;             // requests kept at wide_k by two wide misses in a row
  uint64_t yielded = 0;              // lookup verifies not taken: the head's round expected more ids a plain step
  uint64_t cascade_hits = 0;         // in-window suffix-cascade bypasses taken
  uint64_t cascade_standdowns = 0;   // backoff cooldowns triggered by low in-window cascade acceptance
  uint64_t jacobi_hits = 0;          // zero-cost Jacobi carry proposals taken
  uint64_t confidence_pruned = 0;    // ambiguous suffix continuations shortened or skipped by branch probability

 private:
  struct JacobiEntry {
    uint32_t trigger = 0;
    uint32_t len = 0;
    uint32_t tokens[8] = {};
  };
  static constexpr size_t kJacobiSlots = 16;
  static constexpr uint32_t kJacobiMaxLen = 8;

  bool step_store(const PromptLookup& m, uint32_t source_before);
  std::span<const uint32_t> store_drafts() const;

  LookupInDFlashOptions o_;
  SessionStore::Client store_;
  std::optional<SessionStore::Answer> store_run_;
  size_t previous_size_ = 0, store_cursor_ = 0;
  bool confirm_store_ = false, store_active_ = false, store_candidate_ = false, store_ahead_ = false;
  bool lookup_ = false;
  bool entry_ = false;   // the run's first verify is still to come
  uint32_t enter_;       // the ids ENTER needs now: first_match, or kEnterMatch once the request has copied
  bool hot_ = false;
  uint32_t width_ = 0;   // the drafts a hot run's next wide verify may ask for (wide_k .. deep_k)
  uint32_t misses_ = 0;  // wide verifies in a row that missed, this request
  bool narrow_ = false;  // two of them - the request stays at wide_k
  uint32_t streak_ = 0;  // narrow lookup verifies in a row that kept every draft
  bool cascade_active_ = false;
  double cascade_ema_ = 0.0;
  uint32_t cascade_n_ = 0, cascade_cooldown_ = 0;
  JacobiEntry jacobi_[kJacobiSlots] = {};
  size_t jacobi_count_ = 0, jacobi_head_ = 0;
  bool jacobi_active_ = false;
  static constexpr double kCascadeAlpha = 0.25, kCascadeMinAccept = 0.45;
  static constexpr uint32_t kCascadeCooldown = 32;
  // A proposer's draft acceptance this request: kept drafts over checked ones (a verify's checks end at its first
  // miss), a prior worth kPriorWeight checks, the history decayed per observation. Lookup's prior is high - a copy
  // is near-certain - and its history fades while the head runs, so a request that left lookup can try it again.
  static constexpr double kPriorWeight = 6, kHeadPrior = 0.8, kLookPrior = 0.97;
  static constexpr double kDecay = 0.9, kLookFade = 0.97;   // per own observation; lookup's per head round
  struct Rate {
    double kept, checked;
    explicit Rate(double prior) : kept(prior * kPriorWeight), checked(kPriorWeight) {}
    double alpha() const { return kept / checked; }
    void add(uint32_t k, uint32_t c, double decay) {
      kept = decay * kept + k;
      checked = decay * checked + c;
    }
    void fade(double f, double prior) {   // toward the prior
      kept = f * kept + (1 - f) * prior * kPriorWeight;
      checked = f * checked + (1 - f) * kPriorWeight;
    }
  };
  Rate head_{kHeadPrior}, look_{kLookPrior};
};

}  // namespace server
