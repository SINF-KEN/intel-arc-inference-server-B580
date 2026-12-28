#include "server/adaptive_k.h"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

#include "common/expert_cost.h"

namespace server {

MtpCost MtpCost::bf16_head() { return MtpCost{}; }

// The int8 head, in units of the int8 plain step at depth 4096: the verify rows on gemm_sm, the drafts on the int8
// head.
MtpCost MtpCost::int8_head() {
  MtpCost c;
  c.verify = {1.00, 1.04, 1.07, 1.10};
  c.draft = {0.13, 0.26, 0.38};
  return c;
}

// tensor parallel (`--parallel tp`), in units of the K = 0 iteration (verify(0) + commit) at depth 4096. The M-row
// crossings make TP's verify rows dearer than one card's; the draft (the whole head's layer plus the card's half of
// the int8 head) is 0.16 of a TP step against one card's 0.13.
MtpCost MtpCost::tp_int8_head() {
  MtpCost c;
  c.verify = {1.00, 1.09, 1.13, 1.20};
  c.draft = {0.16, 0.32, 0.48};
  return c;
}

// Qwen3.8-Flash-Next with the expert tier, its layers over two cards, one served iteration against a plain step of the
// same prompt. Each verify row reads its own missed experts from host memory, so the cost varies with the text; the
// table sits in the upper part of the real-text range, so a request whose drafts are accepted below ~0.7 runs plain
// steps, while code (~0.88) and tool calls (~0.97) keep K = 3.
MtpCost MtpCost::flash_next() {
  MtpCost c;
  c.verify = {1.00, 1.80, 2.10, 2.30};
  c.draft = {0.10, 0.20, 0.30};
  return c;
}

// Qwen3.8-Flash-Next, --parallel tp with the expert tier and the read ahead: a served iteration against a plain step of
// the same prompt, medians over text prompts. A draft step is the head alone on card 1 (0.07 of a plain step); the
// verify rows take the rest.
MtpCost MtpCost::tp_flash_next() {
  MtpCost c;
  c.verify = {1.00, 1.51, 2.02, 2.34};
  c.draft = {0.07, 0.14, 0.21};
  return c;
}

// Qwen4-35B-A3B on one card, the MTP head: served round costs in plain steps, flat in depth from 2.3k to 125k
// positions.
MtpCost MtpCost::qwen4_35b_one_card() {
  MtpCost c;
  c.verify = {1.00, 1.01, 1.17, 1.30};
  c.draft = {0.11, 0.22, 0.33};
  return c;
}

// Qwen4-35B-A3B on one card, several requests' rows in one verify, in plain steps: 8 rows as the load measures them
// (served 8-row steps carry the requests' prompt pieces), the served 16-row step, 32 rows on the line through 8 and
// 16; mtp_draft: a draft step over the rows.
RowCost RowCost::qwen4_35b_one_card() { return {.mtp_draft = 0.13, .v8 = 1.86, .v16 = 3.89, .v32 = 7.95}; }

// Qwen3.8-27B's row lists beside its DFlash 2 drafter at depth 4096, medians of interleaved rounds. One card, a plain step
// of 29.09 ms: two requests' verify 31.13 / 33.10 / 35.70 ms at 2 / 8 / 16 rows, four's 36.11 / 38.05 / 48.12 at 8 / 16 /
// 32, the draft pass 4.4 ms at 16 rows and 5.9 at 32. tp, 16.76 ms: 18.31 / 21.65 / 24.83 and 23.38 / 26.11 / 34.88, 3.2
// and 4.6.
RowCost RowCost::qwen38_dflash(bool tp) {
  if (tp)
    return {.dflash = true, .dflash8 = 0.19, .dflash32 = 0.22, .v8 = 1.292, .v16 = 1.481, .v32 = 2.005, .v2 = 1.092,
            .request = 0.038};
  return {.dflash = true, .dflash8 = 0.15, .dflash32 = 0.17, .v8 = 1.138, .v16 = 1.227, .v32 = 1.564, .v2 = 1.070,
          .request = 0.045};
}

// Qwen4-35B-A3B on --parallel tp: served round costs at depth 4096, in the plain step the load measures (no served
// round runs it: tp always drafts).
MtpCost MtpCost::qwen4_35b_tp() {
  MtpCost c;
  c.verify = {1.00, 0.93, 1.23, 1.28};
  c.draft = {0.06, 0.12, 0.18};
  return c;
}

// Qwen3.8-Flash-Next with the DFlash 2 drafter, its layers over two cards: b70-serve's load-time measurement (depth
// 4096): 2..4 rows in the 4-row lists, 5..8 in the 8-row lists, the draft pass 0.087.
MtpCost MtpCost::flash_next_dflash() {
  MtpCost c;
  c.verify = {1.00, 0.85, 0.99, 1.16, 1.38, 1.40, 1.76, 1.92};
  c.draft.assign(7, 0.087);
  return c;
}

// Qwen3.8-Flash-Next with the DFlash 2 drafter under tp: b70-serve's load-time measurement (depth 4096, the medians of
// several loads).
MtpCost MtpCost::tp_flash_next_dflash() {
  MtpCost c;
  c.verify = {1.000, 1.175, 1.429, 1.608, 1.664, 1.797, 1.975, 2.089};
  c.draft.assign(7, 0.120);
  return c;
}

// Qwen4-35B-A3B with the DFlash 2 drafter, one card and tp: b70-serve's load-time measurement (depth 4096, the medians
// of several loads), in the mode's plain steps.
MtpCost MtpCost::qwen4_35b_dflash_one_card() {
  MtpCost c;
  c.verify = {1.000, 1.136, 1.284, 1.335, 1.433, 1.533, 1.622, 1.702};
  c.draft.assign(7, 0.149);
  return c;
}

MtpCost MtpCost::qwen4_35b_dflash_tp() {
  MtpCost c;
  c.verify = {1.000, 1.228, 1.449, 1.547, 1.494, 1.607, 1.722, 1.818};
  c.draft.assign(7, 0.169);
  return c;
}

MtpCost MtpCost::tp_dflash() {
  MtpCost c;
  // probe_tp_rows_step --time at depth 4096: verify(k) at M = k + 1 in K = 0 verifies, and the draft (the deferred
  // projection, both cards' draft lists, the host merge), the same whatever K - the block runs whole.
  c.verify = {1.000, 1.009, 1.038, 1.075, 1.120, 1.156, 1.195, 1.225};
  c.draft.assign(7, 2.362 / 16.755);
  return c;
}

MtpCost MtpCost::dflash(bool i8_head, unsigned drafter_format, bool candidate_head) {
  MtpCost c;
  // H1/B4 paired medians at depth 4096, in plain steps; the second table is the candidate head's. The bf16 verify rows
  // use the int8 table.
  c.verify = {1.000091, 1.048509, 1.102680, 1.123232, 1.170806, 1.199997, 1.228823, 1.246703};
  if (candidate_head)
    c.verify = {1.000, 0.997, 1.010, 1.021, 1.036, 1.048, 1.067, 1.080};   // probe_qwen_rows_step --time
  const double body = drafter_format == 0 ? kDFlashDrafterBf16 : kDFlashDrafterInt8;
  double d = body + (i8_head ? kDFlashHeadInt8 : kDFlashHeadBf16);
  if (candidate_head) {
    d = drafter_format == 2 ? kDFlashDraftCandidateInt4 : kDFlashDraftCandidateInt8;
    if (drafter_format == 0) d += kDFlashDrafterBf16 - kDFlashDrafterInt8;
  }
  c.draft.assign(7, d);
  return c;
}

MtpCost MtpCost::dspine() {
  MtpCost c;
  c.verify = {1.0, 1.0139, 1.0238, 1.0371, 1.0526, 1.0665, 1.0783, 1.0883};
  while (c.verify.size() < kMaxRows) c.verify.push_back(kDSpineVerify16);
  c.draft.assign(kListRows - 1, kDSpineDraft8);
  while (c.draft.size() < kMaxRows - 1) c.draft.push_back(kDSpineDraft);
  return c;
}

MtpCost MtpCost::tp_dspine() {
  MtpCost c;
  c.verify = {1.0, 1.0657, 1.0872, 1.1267, 1.1891, 1.2353, 1.2780, 1.2779};
  while (c.verify.size() < kMaxRows) c.verify.push_back(kTpDSpineVerify16);
  c.draft.assign(kListRows - 1, kTpDSpineDraft8);
  while (c.draft.size() < kMaxRows - 1) c.draft.push_back(kTpDSpineDraft);
  return c;
}

MtpCost MtpCost::kolibri_dspark(bool i8_head) {
  const double plain = kKolPlainGB + (i8_head ? kKolHeadInt8GB : kKolHeadBf16GB);
  MtpCost c;
  c.verify.clear();
  for (uint32_t M = 1; M <= 8; ++M) c.verify.push_back(std::round((1.0 + double(M - 1) * kKolRowGB / plain) * 1000.0) / 1000.0);
  const double d = (kKolDrafterGB + (i8_head ? kKolHeadInt8GB : kKolHeadBf16GB)) / plain;
  c.draft.assign(7, std::round(d * 1000.0) / 1000.0);
  return c;
}

MtpCost MtpCost::inkling_dspark() {
  MtpCost c;
  c.verify = {1.000, 1.182, 1.380, 1.534, 1.731, 1.870, 2.008, 2.218};
  c.draft.assign(7, 0.329);
  return c;
}

MtpCost MtpCost::inkling_dflash2() {
  MtpCost c;
  c.verify = {1.000, 1.170, 1.360, 1.476, 1.614, 1.761, 1.872, 1.960};
  c.draft.assign(7, 0.145);
  return c;
}

MtpCost MtpCost::inkling_dflash2_tp() {
  MtpCost c;
  c.verify = {1.000, 1.097, 1.246, 1.363, 1.477, 1.586, 1.663, 1.778};
  c.draft.assign(7, 0.213);
  return c;
}

MtpCost MtpCost::inkling_dspark_tp() {
  MtpCost c;
  c.verify = {1.000, 1.102, 1.226, 1.328, 1.454, 1.535, 1.640, 1.835};
  c.draft.assign(7, 0.310);
  return c;
}

MtpCost MtpCost::with_free_drafts() const {
  MtpCost c = *this;
  c.draft.assign(verify.empty() ? 0 : verify.size() - 1, 0.0);
  return c;
}

MtpCost MtpCost::with_host_experts(double host_fraction, uint32_t experts, uint32_t top_k) const {
  if (!(host_fraction > 0.0) || experts == 0 || top_k == 0 || verify.empty()) return *this;
  const double pcie_share = common::host_expert_share(host_fraction);
  const double denom = 1.0 + pcie_share;
  MtpCost c = *this;
  c.verify[0] = 1.0;
  for (uint32_t m = 1; m < c.verify.size(); ++m) {
    const double r = common::expected_distinct_expert_scale(m + 1, experts, top_k);
    c.verify[m] = (verify[m] + pcie_share * r) / denom;
  }
  for (double& d : c.draft) d /= denom;
  return c;
}

RowCost RowCost::with_host_experts(double host_fraction, uint32_t experts, uint32_t top_k) const {
  if (!(host_fraction > 0.0) || experts == 0 || top_k == 0) return *this;
  const double pcie_share = common::host_expert_share(host_fraction);
  const double denom = 1.0 + pcie_share;
  RowCost c = *this;
  c.v8 = (v8 + pcie_share * common::expected_distinct_expert_scale(8, experts, top_k)) / denom;
  c.v16 = (v16 + pcie_share * common::expected_distinct_expert_scale(16, experts, top_k)) / denom;
  c.v32 = (v32 + pcie_share * common::expected_distinct_expert_scale(32, experts, top_k)) / denom;
  c.mtp_draft /= denom;
  c.dflash8 /= denom;
  c.dflash32 /= denom;
  return c;
}

uint32_t MtpCost::max_k() const {
  if (verify.empty()) return 0;
  return static_cast<uint32_t>(std::min(verify.size() - 1, draft.size()));
}

double MtpCost::cost(uint32_t k) const {
  if (k == 0) return 1.0;
  if (k > max_k()) throw std::out_of_range("MtpCost: no cost for K = " + std::to_string(k));
  return verify[k] + draft[k - 1];
}

MtpCost MtpCost::padded() const {
  MtpCost c = *this;
  if (c.verify.size() >= 2) {
    const double dv = c.verify.back() - c.verify[c.verify.size() - 2];
    while (c.verify.size() < kListRows) c.verify.push_back(c.verify.back() + dv);
  } else {
    while (c.verify.size() < kListRows) c.verify.push_back(c.verify.empty() ? 1.0 : c.verify.back());
  }
  while (c.draft.size() < c.verify.size() - 1) c.draft.push_back(c.draft.empty() ? 0.0 : c.draft.back());
  return c;
}

AdaptiveK::AdaptiveK(const AdaptiveKOptions& opts)
    : o_(opts),
      max_k_(opts.planned ? opts.max_k : std::min(opts.max_k, opts.cost.max_k())),
      s_(opts.prior * opts.prior_weight),
      t_(opts.prior_weight),
      cur_(max_k_),
      probe_gap_(opts.probe_every) {
  if (!(opts.prior_weight > 0) || !(opts.prior > 0 && opts.prior <= 1))
    throw std::invalid_argument("AdaptiveK: the prior needs 0 < prior <= 1 and a weight > 0");
  if (o_.probe_backoff && o_.warmup == 0 && !o_.planned) cur_ = best(alpha());
}

double RowCost::verify(uint32_t rows) const {
  if (rows >= 2 && rows <= 8 && v2 > 0) return v2 + (v8 - v2) * (rows - 2) / 6.0;
  if (rows <= 8) return 1.0 + (v8 - 1.0) * (rows > 1 ? rows - 1 : 0) / 7.0;
  return rows <= 16 ? v16 : v32;
}

double RowCost::step(const std::vector<uint32_t>& ks, const std::vector<uint32_t>& drafted) const {
  uint32_t rows = 0, deepest = 0, drafting = 0;
  for (uint32_t k : ks) rows += k + 1;
  for (uint32_t k : drafted) {
    deepest = std::max(deepest, k);
    if (k > 0) drafting += k + 1;
  }
  const double drafts = !dflash ? mtp_draft * deepest : drafting == 0 ? 0.0 : drafting <= 8 ? dflash8 : dflash32;
  return verify(rows) + (ks.size() > 2 ? request * double(ks.size() - 2) : 0.0) + drafts;
}

std::vector<uint32_t> deal_by_cost(const std::vector<double>& alpha, const std::vector<uint32_t>& want, uint32_t budget,
                                   std::function_ref<double(const std::vector<uint32_t>&)> cost) {
  std::vector<std::vector<double>> kept(alpha.size());
  for (size_t n = 0; n < alpha.size(); ++n)
    for (uint32_t j = 0; j < want[n]; ++j) kept[n].push_back(std::pow(alpha[n], j + 1.0));
  return deal_by_cost(kept, want, budget, cost);
}

std::vector<uint32_t> deal_by_cost(const std::vector<std::vector<double>>& kept, const std::vector<uint32_t>& want,
                                   uint32_t budget, std::function_ref<double(const std::vector<uint32_t>&)> cost,
                                   const std::vector<uint32_t>& least) {
  std::vector<uint32_t> k = least;
  k.resize(kept.size(), 0);
  const auto expected = [&] {
    double e = 0;
    for (size_t n = 0; n < k.size(); ++n) {
      e += 1.0;
      for (uint32_t j = 0; j < k[n]; ++j) e += kept[n][j];
    }
    return e;
  };
  std::vector<uint32_t> best = k, cap = want;
  double best_rate = expected() / cost(k);
  size_t rows = k.size();
  for (uint32_t x : k) rows += x;
  while (rows < budget) {
    size_t pick = k.size();
    double gain = -1;
    for (size_t n = 0; n < k.size(); ++n)
      if (k[n] < cap[n] && kept[n][k[n]] > gain) {
        gain = kept[n][k[n]];
        pick = n;
      }
    if (pick == k.size()) break;
    ++k[pick];
    const double c = cost(k);
    if (std::isinf(c)) {   // no list of the engine's takes this draft: the row stays at its drafts
      --k[pick];
      cap[pick] = k[pick];
      continue;
    }
    ++rows;
    if (const double r = expected() / c; r > best_rate) {
      best_rate = r;
      best = k;
    }
  }
  return best;
}

std::vector<uint32_t> deal_retries(std::vector<uint32_t> k, const std::vector<uint32_t>& want,
                                   const std::vector<const DraftRetry*>& retry, uint32_t budget,
                                   std::function_ref<double(const std::vector<uint32_t>&)> cost) {
  const bool drafting = std::ranges::any_of(k, [](uint32_t x) { return x > 0; });
  std::vector<size_t> rows;
  bool due = false;
  for (size_t n = 0; n < k.size(); ++n) {
    if (k[n] > 0 || want[n] == 0) continue;
    due = due || retry[n]->due();
    if (retry[n]->due() || !drafting) rows.push_back(n);
  }
  if (!due) return k;
  std::ranges::stable_sort(rows, [&](size_t a, size_t b) { return retry[a]->idle > retry[b]->idle; });
  uint32_t used = uint32_t(k.size());
  for (uint32_t x : k) used += x;
  const double base = drafting ? 0.0 : cost(k);
  std::vector<uint32_t> best = k;
  double least = std::numeric_limits<double>::infinity();
  uint32_t tries = 0;
  for (size_t n : rows) {
    const std::vector<uint32_t> before = k;
    if (used >= budget) {   // the step is full: the row with the most drafts gives one
      const auto deepest = std::ranges::max_element(k);
      if (*deepest < 2) break;
      --*deepest;
      --used;
    }
    k[n] = 1;
    ++used;
    const double c = cost(k);
    if (std::isinf(c)) {
      k = before;
      used = uint32_t(k.size());
      for (uint32_t x : k) used += x;
      continue;
    }
    ++tries;
    if (const double each = drafting ? 0.0 : (c - base) / tries; each <= least) {
      least = each;
      best = k;
    }
  }
  return best;
}

double AdaptiveK::expected_ids(double alpha, uint32_t k) {
  if (alpha >= 1.0) return k + 1.0;
  return (1.0 - std::pow(alpha, static_cast<double>(k + 1))) / (1.0 - alpha);
}

double AdaptiveK::cost(uint32_t k) const { return o_.cost.cost(k); }

double AdaptiveK::rate(double alpha, uint32_t k) const {
  return expected_ids(alpha, k) / cost(k);
}

uint32_t AdaptiveK::best(double alpha) const {
  uint32_t b = 0;
  double r = rate(alpha, 0);
  for (uint32_t k = 1; k <= max_k_; ++k) {
    const double rk = rate(alpha, k);
    if (rk > r) {
      b = k;
      r = rk;
    }
  }
  return b;
}

MtpCost cost_at_depth(const std::vector<std::pair<uint32_t, MtpCost>>& by_depth, uint32_t pos) {
  const auto& d = by_depth;
  size_t i = 0;
  while (i < d.size() && d[i].first < pos) ++i;
  if (i == 0 || i == d.size()) return d[i == 0 ? 0 : d.size() - 1].second;
  MtpCost c = d[i - 1].second;
  const double t = double(pos - d[i - 1].first) / double(d[i].first - d[i - 1].first);
  const auto mix = [t](auto& out, const auto& a, const auto& b) {
    for (size_t n = 0; n < out.size(); ++n) out[n] = a[n] + t * (b[n] - a[n]);
  };
  mix(c.verify, d[i - 1].second.verify, d[i].second.verify);
  mix(c.draft, d[i - 1].second.draft, d[i].second.draft);
  return c;
}

uint32_t AdaptiveK::next(uint32_t pos) {
  if (o_.fixed || o_.planned) return max_k_;
  if (o_.live)
    o_.cost = o_.live(pos);
  else if (!o_.by_depth.empty())
    o_.cost = cost_at_depth(o_.by_depth, pos);
  if (iters_ < o_.warmup) return max_k_;
  if (cur_ == 0 && max_k_ > 0 && o_.probe_every > 0 && plain_run_ >= probe_gap_) return 1;
  return cur_;
}

void AdaptiveK::observe(uint32_t k, uint32_t accepted) {
  if (accepted > k)
    throw std::invalid_argument("AdaptiveK::observe: " + std::to_string(accepted) +
                                " drafts kept of " + std::to_string(k));
  ++iters_;
  const bool probe = k > 0 && cur_ == 0 && iters_ > o_.warmup;
  if (k == 0) {
    ++plain_run_;   // no drafts, nothing learned
  } else {
    plain_run_ = 0;
    // The drafts after the first rejection were never tried.
    const double tried = accepted < k ? accepted + 1.0 : static_cast<double>(k);
    s_ = o_.decay * s_ + accepted;
    t_ = o_.decay * t_ + tried;
  }
  if (iters_ < o_.warmup || o_.planned) return;   // planned: K stays the most, and the costs may end before it
  const double a = alpha();
  const uint32_t b = best(a);
  if (b != cur_ && rate(a, b) > rate(a, cur_) * (1.0 + o_.hysteresis)) cur_ = b;
  if (cur_ > 0)
    probe_gap_ = o_.probe_every;
  else if (probe && o_.probe_backoff)   // a rejected probe waits longer, a kept one keeps the short gap
    probe_gap_ = accepted == 0 ? std::min(probe_gap_ * 2, std::max(o_.probe_max, o_.probe_every)) : o_.probe_every;
}

LiveCost::LiveCost(std::vector<std::pair<uint32_t, MtpCost>> prior, RowCost row_prior)
    : prior_(std::move(prior)), row_prior_(row_prior) {
  const auto rows = [](const MtpCost& c) { return c.verify.size(); };
  if (prior_.empty() || (rows(prior_.front().second) != kRows && rows(prior_.front().second) != MtpCost::kMaxRows) ||
      std::ranges::any_of(prior_, [&](const auto& p) {
        return rows(p.second) != rows(prior_.front().second) || p.second.draft.size() != rows(p.second) - 1;
      }))
    throw std::invalid_argument("LiveCost: the prior is a table by depth of 8 verify widths and 7 drafts (16 and 15 "
                                "for a drafter's block of 16)");
}

namespace {
uint32_t depth_index(uint32_t pos) {
  if (pos <= LiveCost::kFirstDepth) return 0;
  const long i = std::lround(std::log2(double(pos) / LiveCost::kFirstDepth));
  return uint32_t(std::min<long>(i, LiveCost::kDepths - 1));
}
}  // namespace

void LiveCost::Mean::add(double x, uint64_t round) {
  if (!(x > 0) || (n >= 4 && x > 4 * ms)) return;
  at = round;
  n = std::min(n + 1, kWindow);
  ms += (x - ms) / n;
}

void LiveCost::seed(uint32_t pos, const std::array<double, kRows>& verify_ms, double draft_ms, bool wide_rebase) {
  const std::lock_guard lock(mu_);
  const MtpCost p = cost_at_depth(prior_, pos);
  for (auto& [depth, c] : prior_) {
    for (uint32_t m = 1; m < kRows; ++m) c.verify[m] *= verify_ms[m] / verify_ms[0] / p.verify[m];
    for (auto& d : c.draft) d *= draft_ms / verify_ms[0] / p.draft.back();
  }
  // The wide prior re-bases to the measured plain step like the depth prior (v8 measured, the wider widths scaled by
  // the same ratio).
  const double r8 = wide_rebase ? verify_ms[7] / verify_ms[0] / row_prior_.v8 : 1.0;
  const double rd = draft_ms / verify_ms[0] / row_prior_.mtp_draft;
  row_prior_.v2 *= r8;
  row_prior_.v8 *= r8;
  row_prior_.v16 *= r8;
  row_prior_.v32 *= r8;
  row_prior_.mtp_draft *= rd;
  row_prior_.dflash8 *= rd;
  row_prior_.dflash32 *= rd;
  Depth& d = d_[depth_index(pos)];
  for (uint32_t m = 0; m < kRows; ++m) d.verify[m] = {verify_ms[m], kWindow / 4, d.rounds};
  d.draft.back() = {draft_ms, kWindow / 4, d.rounds};
}

void LiveCost::verify(uint32_t pos, uint32_t rows, double ms) {
  if (rows == 0 || rows > kWideRows) return;
  const std::lock_guard lock(mu_);
  const uint32_t i = depth_index(pos);
  Depth& d = d_[i];
  Mean& m = d.verify[rows - 1];
  ++d.rounds;
  // the plain step, the unit, does not age
  if (rows > 1 && m.n && !d.fresh(m))
    restart(m, d, rows <= kRows ? cost(i).verify[rows - 1] : row_cost_at_depth(i).verify(rows));
  m.add(ms, d.rounds);
}

void LiveCost::draft(uint32_t pos, uint32_t k, double ms) {
  if (k == 0 || k > kRows - 1) return;
  const std::lock_guard lock(mu_);
  const uint32_t i = depth_index(pos);
  Depth& d = d_[i];
  Mean& m = d.draft[k - 1];
  if (m.n && !d.fresh(m)) restart(m, d, cost(i).draft[k - 1]);
  m.add(ms, d.rounds);
}

// A stale mean starts over from what it reads as (`plain_steps`, the prior or the timed Ks' drafts) at a seed's
// weight, in the plain step's milliseconds - or from nothing when the depth has no plain step timed.
void LiveCost::restart(Mean& m, const Depth& d, double plain_steps) {
  m = d.verify[0].n ? Mean{plain_steps * d.verify[0].ms, kWindow / 4, d.rounds} : Mean{};
}

MtpCost LiveCost::cost(uint32_t i) const {
  const MtpCost p = cost_at_depth(prior_, kFirstDepth << i);
  const Depth& d = d_[i];
  double plain = d.verify[0].n ? d.verify[0].ms : 0;
  // When no plain step has been timed, anchor to the narrowest timed verify width so observed latency growth across
  // wider rows (e.g. host-RAM expert reads on VRAM-constrained cards) is preserved rather than averaged away.
  if (!d.verify[0].n) {
    for (uint32_t m = 1; m < kRows; ++m)
      if (d.fresh(d.verify[m])) {
        plain = d.verify[m].ms / p.verify[m];
        break;
      }
  }
  // An untimed K's draft is the prior's at that K scaled by the timed Ks' mean ratio to theirs: the MTP head drafts K
  // ids one after another (K = 1 a third of K = 3), the DFlash 2 pass its block whole (one cost whatever K).
  double draft = 0, ratio = 0;
  uint32_t drafts = 0;
  for (uint32_t k = 0; k + 1 < kRows; ++k)
    if (d.fresh(d.draft[k])) {
      draft += d.draft[k].ms / p.draft[k] * p.draft.back();
      ratio += d.draft[k].ms / p.draft[k];
      ++drafts;
    }
  if (!(plain > 0) && drafts) plain = draft / drafts / p.draft.back();
  if (!(plain > 0)) return p;
  MtpCost c = p;
  for (uint32_t m = 1; m < kRows; ++m)
    if (d.fresh(d.verify[m])) c.verify[m] = d.verify[m].ms / plain;
  for (uint32_t k = 0; k < c.draft.size(); ++k)
    if (k + 1 < kRows && d.fresh(d.draft[k])) c.draft[k] = d.draft[k].ms / plain;
    else if (drafts) c.draft[k] = p.draft[k] * ratio / drafts / plain;
  return c;
}

MtpCost LiveCost::at(uint32_t pos) const {
  const std::lock_guard lock(mu_);
  std::vector<std::pair<uint32_t, MtpCost>> by_depth;
  for (uint32_t i = 0; i < kDepths; ++i) by_depth.emplace_back(kFirstDepth << i, cost(i));
  return cost_at_depth(by_depth, pos);
}

// Depth d's RowCost: the 8 / 16 / 32-row verifies in plain steps of the same depth (the prior's wide table for a width
// no round timed), the drafts from the timed Ks' mean (the deal's mtp_draft / dflash8 / dflash32). The plain step is
// verify[0]'s time, else each timed width over its prior ratio averaged (as cost() does for the MtpCost).
RowCost LiveCost::row_cost_at_depth(uint32_t i) const {
  const Depth& d = d_[i];
  double plain = d.verify[0].n ? d.verify[0].ms : 0;
  uint32_t timed = 0;
  for (uint32_t m = 1; m < kWideRows && !d.verify[0].n; ++m)
    if (d.fresh(d.verify[m])) {
      plain += d.verify[m].ms / row_prior_.verify(m);
      ++timed;
    }
  if (timed) plain /= timed;
  double draft = 0;
  uint32_t drafts = 0;
  for (const Mean& x : d.draft)
    if (d.fresh(x)) {
      draft += x.ms;
      ++drafts;
    }
  if (!(plain > 0) && drafts) plain = draft / drafts / row_prior_.mtp_draft;
  RowCost c = row_prior_;
  if (!(plain > 0)) return c;
  if (d.fresh(d.verify[7])) c.v8 = d.verify[7].ms / plain;
  if (d.fresh(d.verify[15])) c.v16 = d.verify[15].ms / plain;
  if (d.fresh(d.verify[31])) c.v32 = d.verify[31].ms / plain;
  const double dm = drafts ? draft / drafts / plain : c.mtp_draft;
  c.mtp_draft = dm;
  c.dflash8 = dm;
  c.dflash32 = dm;
  return c;
}

RowCost LiveCost::row_cost(uint32_t pos) const {
  const std::lock_guard lock(mu_);
  // The wide verifies are not depth-interpolated (a step of several rows is one depth's); the nearest depth's table.
  return row_cost_at_depth(depth_index(pos));
}

}  // namespace server
