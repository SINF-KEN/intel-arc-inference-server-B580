#pragma once
// `--spec mtp` with auto K (Qwen3.8) - the drafts of every iteration chosen as they are made,
// from the MTP head's own confidence in each, instead of one K per request (server::AdaptiveK). Pure host code,
// unit-tested by tests/server/step_k_test.cc.
//
// After draft j (1-based) the head has said how sure it is of it - its softmax probability p_j at the drafted id
// (runtime::Engine::draft's `more`, draft_prob.cl). DraftCalib turns p_j into q_j, the odds that the main model
// accepts that draft: decayed counts of accepted / tested drafts per draft position and probability bin, the stated
// probability as the prior. The expected ids of an iteration that verifies K drafts are
//   E(K) = 1 + q_1 + q_1 q_2 + ... + q_1 ... q_K,
// its cost (in plain steps, MtpCost) verify[K] + draft[d - 1] when d drafts were made. After each draft StepK either
// stops - verifying the K <= j with the most E(K) per cost - or drafts another, when some deeper K (the drafts not
// yet made counted at the last draft's q: confidence comes in stretches) promises more ids per cost. So a
// confident stretch (code) verifies all three, an unsure draft stops the chain at the previous one, and before any
// draft the request's recent acceptance decides whether to draft at all (a K = 0 run probes K = 1 now and then, as
// AdaptiveK does). Only which drafts are verified changes: the main model checks every one, so the output does not.
#include <array>
#include <cstdint>

#include "server/adaptive_k.h"

namespace server {

// How often a draft at position i (0-based) whose head stated probability p was accepted. One per server: it is the
// head's calibration, a property of the model, not of a request.
class DraftCalib {
 public:
  // runtime::Engine::kMaxDraft is 3 (StepK's MTP heads); 8-row DFlash 2 drafters seed 7 positions, and 16-row blocks
  // (Muse Glimmer 1.5, DSpine) calibrate up to kMaxPositions = 15 draft positions.
  static constexpr uint32_t kPositions = 7;
  static constexpr uint32_t kMaxPositions = MtpCost::kMaxRows - 1;
  static constexpr uint32_t kBins = 9;
  static constexpr double kDecay = 0.98;      // per tested draft of that bin
  static constexpr double kPriorN = 10;       // the stated probability is worth this many drafts

  // A measured seed for the prior (a DFlash 2 drafter's rates, dflash2_calib_seed.h, flash_next_dflash2_calib_seed.h):
  // cell i * kBins + b is (position i, bin b), the measured rate over its n tested drafts.
  struct SeedCell {
    float rate;
    uint32_t n;
  };
  using SeedTable = std::array<SeedCell, kPositions * kBins>;
  using WideSeedTable = std::array<SeedCell, kMaxPositions * kBins>;
  static constexpr uint32_t kSeedMinN = 20;   // below this many samples a cell falls back to the stated probability

  DraftCalib() = default;
  // The seed as the prior at `weight` (in place of the stated probability), `decay` per tested draft - the DFlash 2
  // drafters of Inkling, Qwen3.8, Qwen4 (7 positions) and Muse Glimmer 1.5 (15 positions); every other caller keeps
  // the default (the stated probability at kPriorN, kDecay).
  explicit DraftCalib(const SeedTable& seed, double weight, double decay = kDecay);
  explicit DraftCalib(const WideSeedTable& seed, double weight, double decay = kDecay);

  static uint32_t bin(float p);
  double rate(uint32_t i, float p) const;     // q: (accepted + prior) / (tested + prior's weight)
  void observe(uint32_t i, float p, bool accepted);

 private:
  std::array<std::array<double, kBins>, kMaxPositions> ok_{}, n_{};
  const SeedCell* seed_ = nullptr;
  uint32_t seed_positions_ = 0;
  double weight_ = 0, decay_ = kDecay;
};

// The DFlash 2 round's stop: of k drafts with selector probabilities p[0..k), the count to verify with the most
// expected ids per cost - draft j kept with p[j] calibrated at its position (`calib`), their running product the odds
// the first j are all kept, priced on `c` (the cheapest verify of at least j drafts + the draft pass). k when no count does better.
uint32_t dflash_stop(const DraftCalib& calib, const MtpCost& c, const float* p, uint32_t k);

struct StepKOptions {
  uint32_t max_k = 3;
  // The per-request acceptance at each draft position (conditional on the drafts before it accepted) - what the
  // drafts are counted at before the first is made: AdaptiveK's prior, weight and decay.
  double prior = 0.8;
  double prior_weight = 4;
  double decay = 0.9;
  uint32_t probe_every = 4;   // after this many plain iterations in a row, one iteration drafts
  MtpCost cost;
  // The server's round costs (LiveCost::at: the model's table by depth), in place of `cost` when set - read at each
  // round's position, as AdaptiveKOptions::live does for AdaptiveK.
  std::function<MtpCost(uint32_t pos)> live;
};

class StepK {
 public:
  StepK(const StepKOptions& opts, DraftCalib& calib);

  // Before an iteration at `pos`: the most drafts it may make (0 = a plain step; the request's acceptance says
  // drafting does not pay, except every probe_every-th plain iteration, which drafts one). With `live` set, the
  // iteration's costs come from it at `pos`, not the table.
  uint32_t begin(uint32_t pos = 0);
  // After draft j (1 <= j <= begin()'s cap) with the head's probability p: < 0 to draft another, otherwise how
  // many of the j drafts to verify (0..j). At the cap it always answers.
  int choose(uint32_t j, float p);
  // After the verify: drafts kept of the ones verified (the last answer of choose(), or every draft made when the
  // engine stopped drafting before it answered - the last positions of max_len).
  // `made`: the drafts verified when they were made without choose() - a step of several rows.
  void observe(uint32_t accepted, uint32_t made = 0);

  uint32_t verified() const { return verified_; }
  uint32_t max_k() const { return max_k_; }
  double position_rate(uint32_t i) const { return s_[i] / t_[i]; }

  // E(K) / cost for the known q's q[0..j) and the last one (or, with none, the request's rates) past them: the best K
  // in [lo, hi] and its rate.
  // `drafted` drafts already made (their cost counted whatever K); deeper K draft up to K.
  double best(const double* q, uint32_t j, uint32_t lo, uint32_t hi, uint32_t drafted, uint32_t* k_out) const;

 private:
  StepKOptions o_;
  DraftCalib& calib_;
  uint32_t max_k_;
  std::array<double, DraftCalib::kPositions> s_{}, t_{};   // weighted accepted / tested per position (prior in)
  std::array<float, DraftCalib::kPositions> p_{};          // this iteration's stated probabilities
  std::array<double, DraftCalib::kPositions> q_{};         // ... calibrated
  uint32_t cap_ = 0, drafted_ = 0, verified_ = 0;
  bool answered_ = false;
  uint32_t plain_run_ = 0;
};

}  // namespace server
