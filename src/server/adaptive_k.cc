#include "server/adaptive_k.h"

#include <algorithm>
#include <cmath>
#include <stdexcept>

#include "common/expert_cost.h"

namespace server {

MtpCost MtpCost::bf16_head() { return MtpCost{}; }

// The int8 head, in units of the int8 plain step. Verify: gemm_sm rows, measured 2026-11-01 by
// probe_mtp_steps' interleaved pairs at depth 4096 (1.037 / 1.086 / 1.131; before the verify rebind 1.18 / 1.56 / 1.79, derived); GDN step at M >= 2 (2026-11-13, the same probe, busy machine): 1.039 / 1.073 / 1.100. Drafts: (34 % cheaper than bf16's),
// which the same run measured at 0.133 / 0.256 / 0.369.
MtpCost MtpCost::int8_head() {
  MtpCost c;
  c.verify = {1.00, 1.04, 1.07, 1.10};
  c.draft = {0.13, 0.26, 0.38};
  return c;
}

// tensor parallel (`--parallel tp`), in units of the K = 0 iteration (verify(0) + commit: 18.93 ms at depth
// 4096). Measured 2026-11-10 by tp_mtp_test `cost` (medians of 5 interleaved rounds of 16, machine shared with a CPU
// job): verify M = 1..4 18.93 / 20.60 / 21.43 / 22.66 ms, drafts k = 1..3 3.01 / 6.02 / 9.00 ms at 4096 (at 32768:
// 1.010 / 1.070 / 1.128 and 0.151 a draft). The M-row crossings make TP's verify rows dearer than one card's
// (1.04 / 1.09 / 1.13); the draft (the whole head's layer plus the card's half of the int8 head) is 0.16 of a TP step
// against one card's 0.13.
MtpCost MtpCost::tp_int8_head() {
  MtpCost c;
  c.verify = {1.00, 1.09, 1.13, 1.20};
  c.draft = {0.16, 0.32, 0.48};
  return c;
}

// Qwen3.8-Flash-Next with the expert tier, its layers over two cards: served 2026-11-16 at a fixed K, medians
// of 3 rounds on 6 real-text prompts and 5 tool calls, one iteration against a plain step of the same prompt: K = 1
// 1.4-2.1, K = 3 2.0-2.8 (median 2.4) on real text, 3.6 on a short story (h 0.75: each verify row reads its own missed
// experts from host memory). The table sits in the upper part of the real-text range, so a request whose drafts are
// accepted below ~0.7 runs plain steps (on that story K = 3 was 13.4 t/s against 23.7 plain), while code (~0.88) and
// tool calls (~0.97) keep K = 3.
MtpCost MtpCost::flash_next() {
  MtpCost c;
  c.verify = {1.00, 1.80, 2.10, 2.30};
  c.draft = {0.10, 0.20, 0.30};
  return c;
}

// Qwen3.8-Flash-Next, --parallel tp with the expert tier and the read ahead: served 2026-11-17 at a fixed K,
// one session a K on 5 text prompts (C++ source, code-writing, golden code / prose, docs prose),
// an iteration against a plain step of the same prompt, medians: K = 1 / 2 / 3 1.58 / 2.16 / 2.55 (prose 1.75 / 2.48 /
// 3.0). A draft step is the head alone on card 1: 1.45 ms (qwen4exp_tp_mtp_test cost) of a ~21 ms plain step = 0.07.
// The verify rows take the rest.
MtpCost MtpCost::tp_flash_next() {
  MtpCost c;
  c.verify = {1.00, 1.51, 2.02, 2.34};
  c.draft = {0.07, 0.14, 0.21};
  return c;
}

// Qwen4-35B-A3B on one card, the MTP head: what the server's timed costs (LiveCost) settled at over served golden,
// tool-call and depth prompts (2026-12-05, card 0, 2.3k to 125k positions) - flat in depth: a verify of 2 / 3 / 4 rows
// 1.00-1.03 / 1.16-1.18 / 1.29-1.33 plain steps, a draft 0.10-0.115 (the load-time seed's 0.157 was its high end).
MtpCost MtpCost::qwen4_35b_one_card() {
  MtpCost c;
  c.verify = {1.00, 1.01, 1.17, 1.30};
  c.draft = {0.11, 0.22, 0.33};
  return c;
}

// Qwen4-35B-A3B on one card, several requests' rows in one verify (2026-12-05, card 1, 4 requests over served golden,
// tool-call and prompt-set requests): the 16-row step 28.78 ms against the 7.40 ms plain step (3.89); 8 rows 1.86 as
// the load measures them (served 8-row steps carry the requests' prompt pieces); 32 rows on the line through 8 and 16;
// a draft step over the rows 0.13.
RowCost RowCost::qwen4_35b_one_card() { return {.mtp_draft = 0.13, .v8 = 1.86, .v16 = 3.89, .v32 = 7.95}; }

// Qwen4-35B-A3B on --parallel tp: the server's timed costs over served golden, tool-call and depth prompts (2026-12-05,
// 4.5k rounds at 4096 positions): a verify of 2 / 3 / 4 rows 8.83 / 11.63 / 12.15 ms, a
// draft 0.57 ms, in the plain step of 9.46 ms the load measured (no served round runs it: tp always drafts).
MtpCost MtpCost::qwen4_35b_tp() {
  MtpCost c;
  c.verify = {1.00, 0.93, 1.23, 1.28};
  c.draft = {0.06, 0.12, 0.18};
  return c;
}

// Qwen3.8-Flash-Next with the DFlash 2 drafter, its layers over two cards: b70-serve's load-time measurement (depth 4096, 2026-11-29,
// a 23.1 ms plain step): 2..4 rows in the 4-row lists, 5..8 in the 8-row lists, the draft pass 0.087.
MtpCost MtpCost::flash_next_dflash() {
  MtpCost c;
  c.verify = {1.00, 0.85, 0.99, 1.16, 1.38, 1.40, 1.76, 1.92};
  c.draft.assign(7, 0.087);
  return c;
}

// Qwen3.8-Flash-Next with the DFlash 2 drafter under tp: b70-serve's load-time measurement (depth 4096, the medians of
// seven loads 2026-12-08..09, a 12.6..14.0 ms plain step; one load's 8-row verify read 1.96 to 2.48 plain steps). The
// draft pass scaled by the faster drafter head's top-64 and rescore (qwen4_dflash_rounds, 4k: 1.655 -> 1.573 ms).
MtpCost MtpCost::tp_flash_next_dflash() {
  MtpCost c;
  c.verify = {1.000, 1.175, 1.429, 1.608, 1.664, 1.797, 1.975, 2.089};
  c.draft.assign(7, 0.120);
  return c;
}

// Qwen4-35B-A3B with the DFlash 2 drafter: b70-serve's load-time measurement (depth 4096, the medians of six loads on
// one card, a 7.4 ms plain step, and of twelve under tp, 5.8 ms, 2026-12-09). The draft pass scaled by the faster
// drafter head (qwen4_dflash_rounds, 4k: one card 1.362 -> 1.186 ms, tp 1.166 -> 1.059).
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
  // tp_dflash_test cost 4096, 2026-11-14 (both cards held, the CPU reference job running; medians of 5 interleaved
  // rounds of 16): verify(k) + commit at M = k + 1 in K = 0 iterations (19.083 ms), and the draft (the deferred
  // projection, both cards' draft lists, the host merge) 3.697 ms whatever K - the block runs whole.
  c.verify = {1.000, 1.081, 1.104, 1.156, 1.238, 1.311, 1.367, 1.417};
  c.draft.assign(7, 3.697 / 19.083);
  return c;
}

MtpCost MtpCost::dflash(bool i8_head, unsigned drafter_format, bool candidate_head) {
  MtpCost c;
  // H1/B4 paired medians at depth4096, busy machine, 2026-11-12 (the benchmark record); the candidate head's rows re-measured
  // with final form (2026-11-14, BENCHMARKS "Round cost").
  // The bf16 verify rows use the int8 measurements.
  c.verify = {1.000091, 1.048509, 1.102680, 1.123232, 1.170806, 1.199997, 1.228823, 1.246703};
  if (candidate_head)
    c.verify = {1.000230, 1.041410, 1.073907, 1.105789, 1.151472, 1.180781, 1.205189, 1.221471};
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
      max_k_(std::min(opts.max_k, opts.cost.max_k())),
      s_(opts.prior * opts.prior_weight),
      t_(opts.prior_weight),
      cur_(max_k_),
      probe_gap_(opts.probe_every) {
  if (!(opts.prior_weight > 0) || !(opts.prior > 0 && opts.prior <= 1))
    throw std::invalid_argument("AdaptiveK: the prior needs 0 < prior <= 1 and a weight > 0");
  if (o_.probe_backoff && o_.warmup == 0) cur_ = best(alpha());
}

double RowCost::verify(uint32_t rows) const {
  if (rows <= 8) return 1.0 + (v8 - 1.0) * (rows > 1 ? rows - 1 : 0) / 7.0;
  return rows <= 16 ? v16 : v32;
}

double RowCost::step(const std::vector<uint32_t>& ks) const {
  uint32_t rows = 0, deepest = 0, drafting = 0;
  for (uint32_t k : ks) {
    rows += k + 1;
    deepest = std::max(deepest, k);
    if (k > 0) drafting += k + 1;
  }
  const double drafts = !dflash ? mtp_draft * deepest : drafting == 0 ? 0.0 : drafting <= 8 ? dflash8 : dflash32;
  return verify(rows) + drafts;
}

std::vector<uint32_t> deal_by_cost(const std::vector<double>& alpha, const std::vector<uint32_t>& want, uint32_t budget,
                                   std::function_ref<double(const std::vector<uint32_t>&)> cost) {
  std::vector<std::vector<double>> kept(alpha.size());
  for (size_t n = 0; n < alpha.size(); ++n)
    for (uint32_t j = 0; j < want[n]; ++j) kept[n].push_back(std::pow(alpha[n], j + 1.0));
  return deal_by_cost(kept, want, budget, cost);
}

std::vector<uint32_t> deal_by_cost(const std::vector<std::vector<double>>& kept, const std::vector<uint32_t>& want,
                                   uint32_t budget, std::function_ref<double(const std::vector<uint32_t>&)> cost) {
  std::vector<uint32_t> k(kept.size(), 0);
  const auto rate = [&] {
    double e = 0;
    for (size_t n = 0; n < k.size(); ++n) {
      e += 1.0;
      for (uint32_t j = 0; j < k[n]; ++j) e += kept[n][j];
    }
    return e / cost(k);
  };
  std::vector<uint32_t> best = k, cap = want;
  double best_rate = rate();
  for (size_t rows = k.size(); rows < budget;) {
    size_t pick = k.size();
    double gain = -1;
    for (size_t n = 0; n < k.size(); ++n)
      if (k[n] < cap[n] && kept[n][k[n]] > gain) {
        gain = kept[n][k[n]];
        pick = n;
      }
    if (pick == k.size()) break;
    ++k[pick];
    if (std::isinf(cost(k))) {   // no list of the engine's takes this draft: the row stays at its drafts
      --k[pick];
      cap[pick] = k[pick];
      continue;
    }
    ++rows;
    if (const double r = rate(); r > best_rate) {
      best_rate = r;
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
  if (o_.fixed) return max_k_;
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
  if (iters_ < o_.warmup) return;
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
