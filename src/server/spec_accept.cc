#include "server/spec_accept.h"

#include "common/noise.h"
#include "common/round_parts.h"
#include "server/grammar.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <functional>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <future>
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>

namespace server {

double FilteredProbs::prob(uint32_t id) const {
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == id) return probs[i] / mass;
  return 0.0;
}

namespace {
// The model's logit transform (Sampling's multiplier and softcap, fp32): monotone, so an order by the raw logits is the
// transformed order. Unset (1, 0): the raw logit.
float shaped(float z, const Sampling& s) {
  if (s.softcap <= 0.0f && s.logit_mult == 1.0f) return z;
  const float x = z * s.logit_mult;
  return s.softcap > 0.0f ? s.softcap * std::tanh(x / s.softcap) : x;
}

// HF's repetition penalty on one logit: the whole row's and the candidates' operation.
float repeated(float l, float penalty) { return l < 0 ? l * penalty : l / penalty; }

// filter_probs' part after the top-k: `z_raw` are the logits of f.ids (k of them, in order); the softmax at the
// temperature, min_p and the top-p cut into f.probs and f.mass, f.ids cut with them.
void weigh(FilteredProbs& f, const std::vector<float>& z_raw, const Sampling& s) {
  std::vector<uint32_t>& idx = f.ids;
  const uint32_t k = static_cast<uint32_t>(idx.size());
  const float temperature = s.temperature > 0.0f ? s.temperature : 1.0f;
  const float top_logit = shaped(z_raw[0], s);
  std::vector<double>& probs = f.probs;
  probs.resize(k);
  double sum = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    probs[i] = std::exp(static_cast<double>((shaped(z_raw[i], s) - top_logit) / temperature));
    sum += probs[i];
  }
  for (double& p : probs) p /= sum;

  // min_p: the candidates are in descending probability, so the ones under min_p x the top's are a suffix; the rest
  // are renormalised before top-p, as vLLM's min_p masks the logits and top-p then reads the softmax of what is left
  if (s.min_p > 0.0f) {
    const double floor = static_cast<double>(s.min_p) * probs[0];
    uint32_t keep = k;
    while (keep > 1 && probs[keep - 1] < floor) --keep;
    if (keep < k) {
      probs.resize(keep);
      idx.resize(keep);
      sum = 0.0;
      for (double p : probs) sum += p;
      for (double& p : probs) p /= sum;
    }
  }

  double cumulative = 0.0;
  uint32_t kept = static_cast<uint32_t>(probs.size());
  const double top_p = std::clamp(static_cast<double>(s.top_p), 0.0, 1.0);
  for (uint32_t i = 0; i < probs.size(); ++i) {
    cumulative += probs[i];
    if (cumulative >= top_p) {
      kept = i + 1;
      break;
    }
  }
  kept = std::max<uint32_t>(kept, 1);
  probs.resize(kept);
  idx.resize(kept);
  f.mass = 0.0;
  for (double p : probs) f.mass += p;
}
}  // namespace

namespace {
// `idx` (ids in ascending order) by descending logit, equal logits by id: a radix sort over the logits' bits, 11 at a
// time, which keeps the ids' order inside equal keys.
void sort_by_logit(std::vector<uint32_t>& idx, const float* logits) {
  struct Item {
    uint32_t key, id;
  };
  const size_t n = idx.size();
  std::vector<Item> a(n), b(n);
  std::array<std::array<uint32_t, 2048>, 3> at{};
  for (size_t i = 0; i < n; ++i) {
    // ascending keys are descending logits: a positive number's bits flipped below 2^31, a negative one's as they are
    // (they grow as it falls); + 0.0f makes -0 a 0
    const uint32_t z = std::bit_cast<uint32_t>(logits[idx[i]] + 0.0f);
    const uint32_t key = z >> 31 ? z : z ^ 0x7FFFFFFFu;
    a[i] = {key, idx[i]};
    ++at[0][key & 2047u];
    ++at[1][key >> 11 & 2047u];
    ++at[2][key >> 22];
  }
  for (uint32_t p = 0; p < 3; ++p) {
    uint32_t sum = 0;
    for (uint32_t& c : at[p]) sum += std::exchange(c, sum);
    for (const Item& x : a) b[at[p][x.key >> 11 * p & 2047u]++] = x;
    a.swap(b);
  }
  for (size_t i = 0; i < n; ++i) idx[i] = a[i].id;
}

// The request's grammar at a row after `tail`; nullopt: none, or one that refuses nothing there.
std::optional<grammar::Row> grammar_row(const Sampling& s, std::span<const uint32_t> tail) {
  if (!s.grammar) return std::nullopt;
  grammar::Row row = s.grammar->row(tail);
  if (row.all()) return std::nullopt;
  return row;
}

#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
// Vectorized hot-candidate scan + exact cold-tail exp sum over logits[0..n) for !shaped && !banning.
// Uses AVX-512F 8-wide double Cody-Waite range reduction + degree-10 Horner polynomial (< 2.5e-13 rel err)
// and vscalefpd, turning 262k scalar libm exp() calls (~3.2 ms) into ~0.12 ms on Zen 4.
__attribute__((always_inline, target("avx512f"))) inline __m512d exp_pd8_avx512(__m512d vd) noexcept {
  const __m512d v_min_d = _mm512_set1_pd(-60.0);
  const __m512d v_invln2 = _mm512_set1_pd(1.44269504088896340736);
  const __m512d v_ln2_hi = _mm512_set1_pd(0.693147180369123816490);
  const __m512d v_ln2_lo = _mm512_set1_pd(1.90821492927058770002e-10);
  vd = _mm512_max_pd(vd, v_min_d);
  const __m512d kd =
      _mm512_roundscale_pd(_mm512_mul_pd(vd, v_invln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
  const __m512d r = _mm512_fnmadd_pd(kd, v_ln2_lo, _mm512_fnmadd_pd(kd, v_ln2_hi, vd));
  __m512d p = _mm512_fmadd_pd(_mm512_set1_pd(1.0 / 3628800.0), r, _mm512_set1_pd(1.0 / 362880.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 40320.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 5040.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 720.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 120.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 24.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0 / 6.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(0.5));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
  p = _mm512_fmadd_pd(p, r, _mm512_set1_pd(1.0));
  return _mm512_scalef_pd(p, kd);
}

__attribute__((target("avx512f"))) double scan_hot_and_cold_avx512(const float* logits, uint32_t n, float top_logit,
                                                                    double inv_t, float hot_thresh, float exp_thresh,
                                                                    std::vector<uint32_t>& idx) {
  const __m512 v_hot = _mm512_set1_ps(hot_thresh);
  const __m512 v_exp = _mm512_set1_ps(exp_thresh);
  const __m512d v_top = _mm512_set1_pd(static_cast<double>(top_logit));
  const __m512d v_invt = _mm512_set1_pd(inv_t);

  __m512d acc_lo = _mm512_setzero_pd();
  __m512d acc_hi = _mm512_setzero_pd();
  const uint32_t vec_end = n & ~15u;
  for (uint32_t b = 0; b < vec_end; b += 16) {
    const __m512 vf = _mm512_loadu_ps(logits + b);
    const __mmask16 exp_m = _mm512_cmp_ps_mask(vf, v_exp, _CMP_GE_OQ);
    if (!exp_m) continue;
    const __mmask16 hot_m = _mm512_cmp_ps_mask(vf, v_hot, _CMP_GE_OQ);
    if (hot_m) {
      uint32_t m = hot_m;
      while (m) {
        const uint32_t j = static_cast<uint32_t>(std::countr_zero(m));
        idx.push_back(b + j);
        m &= m - 1;
      }
    }
    const __mmask16 cold_m = static_cast<__mmask16>(exp_m & ~hot_m);
    if (cold_m) {
      const __mmask8 m_lo = static_cast<__mmask8>(cold_m & 0xFFu);
      const __mmask8 m_hi = static_cast<__mmask8>(cold_m >> 8);
      if (m_lo) {
        const __m512d d_lo = _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm512_castps512_ps256(vf)), v_top), v_invt);
        acc_lo = _mm512_mask_add_pd(acc_lo, m_lo, acc_lo, exp_pd8_avx512(d_lo));
      }
      if (m_hi) {
        const __m512d d_hi =
            _mm512_mul_pd(_mm512_sub_pd(_mm512_cvtps_pd(_mm256_loadu_ps(logits + b + 8)), v_top), v_invt);
        acc_hi = _mm512_mask_add_pd(acc_hi, m_hi, acc_hi, exp_pd8_avx512(d_hi));
      }
    }
  }
  double cold_sum = _mm512_reduce_add_pd(_mm512_add_pd(acc_lo, acc_hi));
  for (uint32_t i = vec_end; i < n; ++i) {
    const float v = logits[i];
    if (v >= hot_thresh) {
      idx.push_back(i);
    } else if (v >= exp_thresh) {
      cold_sum += std::exp(static_cast<double>(v - top_logit) * inv_t);
    }
  }
  return cold_sum;
}
#endif
}  // namespace

FilteredProbs filter_probs(const float* logits, uint32_t vocab_used, const Sampling& s,
                           std::span<const uint32_t> tail) {
  std::optional<grammar::Row> mask = grammar_row(s, tail);
  if (mask && !s.banning()) {
    if (const auto only = mask->forced_single(); only && *only < vocab_used) {
      return FilteredProbs{{*only}, {1.0}, 1.0};
    }
  }
  thread_local std::vector<float> penalised;
  const bool penalty = s.penalised() && (s.seen || !tail.empty());
  if (penalty || s.banning()) penalised.assign(logits, logits + vocab_used);
  if (s.banning()) {
    std::vector<uint32_t> banned, only;
    if (s.banned) banned = *s.banned;
    if (s.header_rules && s.header_rules->row(*s.seen, tail, banned, only)) {
      std::vector<float> kept(vocab_used, -std::numeric_limits<float>::infinity());
      for (uint32_t id : only)
        if (id < vocab_used) kept[id] = penalised[id];
      penalised.swap(kept);
    }
    for (uint32_t id : banned)
      if (id < vocab_used) penalised[id] = -std::numeric_limits<float>::infinity();
    logits = penalised.data();
  }
  if (penalty) {
    if (s.repetition_penalty != 1.0f) {
      std::vector<uint32_t> ids;
      if (s.seen) ids = s.seen->distinct();
      ids.insert(ids.end(), tail.begin(), tail.end());
      apply_repetition_penalty(penalised.data(), vocab_used, ids, s.repetition_penalty);
    }
    apply_additive_penalties(penalised.data(), vocab_used, s.seen, tail, s.presence_penalty, s.frequency_penalty,
                             s.presence_exempt, s.frequency_exempt);
    logits = penalised.data();
  }
  const uint32_t k = std::min(s.top_k == 0 ? vocab_used : s.top_k, vocab_used);
  FilteredProbs f;
  std::vector<uint32_t>& idx = f.ids;
  // descending logit, equal logits by id: one order whatever the pass
  const auto before = [logits](uint32_t a, uint32_t b) { return logits[a] > logits[b] || (logits[a] == logits[b] && a < b); };

  // Full-vocab (top_k == 0 or >= vocab_used) fast path when top_p < 1 or min_p > 0 and no grammar mask:
  // partition into hot candidates within hot_delta*T of max (typically ~10-200 ids) and an exact cold
  // tail sum, avoiding an O(V log V) sort over the entire 262k vocabulary.
  if (!mask && k == vocab_used && vocab_used > 256 && (s.top_p < 1.0f || s.min_p > 0.0f)) {
    float max_raw = -std::numeric_limits<float>::infinity();
    bool has_nan = false;
    for (uint32_t i = 0; i < vocab_used; ++i) {
      const float v = logits[i];
      if (v > max_raw) max_raw = v;
      else if (std::isnan(v)) has_nan = true;
    }
    if (!has_nan && std::isfinite(max_raw)) {
      const float temperature = s.temperature > 0.0f ? s.temperature : 1.0f;
      const bool shaped = s.softcap > 0.0f || s.logit_mult != 1.0f;
      const auto shape = [&s](float z) {
        const float x = z * s.logit_mult;
        return s.softcap > 0.0f ? s.softcap * std::tanh(x / s.softcap) : x;
      };
      const float top_logit = shaped ? shape(max_raw) : max_raw;
      double hot_delta = 12.0;
      if (s.min_p > 0.0f) hot_delta = std::max(hot_delta, -std::log(static_cast<double>(s.min_p)) + 1.0);
      constexpr double kExpDelta = 52.0;   // 262144 * exp(-52) < 7e-18 << DBL_EPSILON relative to sum >= 1.0
      double cold_sum = 0.0;
      uint32_t non_banned = 0;
      idx.clear();
      idx.reserve(512);
      if (!shaped) {
        const float hot_thresh = static_cast<float>(static_cast<double>(top_logit) - hot_delta * temperature);
        const float exp_thresh = static_cast<float>(static_cast<double>(top_logit) - kExpDelta * temperature);
        const bool banning = s.banning();
        const float neg_inf = -std::numeric_limits<float>::infinity();
#if defined(__x86_64__) && (defined(__GNUC__) || defined(__clang__))
        if (!banning && __builtin_cpu_supports("avx512f")) {
          non_banned = vocab_used;
          cold_sum = scan_hot_and_cold_avx512(logits, vocab_used, top_logit, 1.0 / static_cast<double>(temperature),
                                              hot_thresh, exp_thresh, idx);
        } else
#endif
        {
          for (uint32_t i = 0; i < vocab_used; ++i) {
            const float v = logits[i];
            if (banning && v == neg_inf) continue;
            ++non_banned;
            if (v >= hot_thresh) {
              idx.push_back(i);
            } else if (v >= exp_thresh) {
              cold_sum += std::exp(static_cast<double>((v - top_logit) / temperature));
            }
          }
        }
      } else {
        const bool banning = s.banning();
        const float neg_inf = -std::numeric_limits<float>::infinity();
        for (uint32_t i = 0; i < vocab_used; ++i) {
          const float v = logits[i];
          if (banning && v == neg_inf) continue;
          ++non_banned;
          const float z = shape(v);
          const double d = static_cast<double>((z - top_logit) / temperature);
          if (d >= -hot_delta) {
            idx.push_back(i);
          } else if (d >= -kExpDelta) {
            cold_sum += std::exp(d);
          }
        }
      }
      if (!idx.empty()) {
        std::sort(idx.begin(), idx.end(), before);
        std::vector<double>& probs = f.probs;
        probs.resize(idx.size());
        double hot_sum = 0.0;
        for (size_t i = 0; i < idx.size(); ++i) {
          const float z = shaped ? shape(logits[idx[i]]) : logits[idx[i]];
          probs[i] = std::exp(static_cast<double>((z - top_logit) / temperature));
          hot_sum += probs[i];
        }
        const double total_sum = hot_sum + cold_sum;
        for (double& p : probs) p /= total_sum;
        bool sufficient = (idx.size() == non_banned);
        if (s.min_p > 0.0f) {
          // Every non-banned id outside idx has (z - top_logit)/T < -hot_delta <= log(min_p) - 1,
          // so its probability is strictly below min_p * probs[0] and is cut here.
          const double floor = static_cast<double>(s.min_p) * probs[0];
          uint32_t keep = static_cast<uint32_t>(probs.size());
          while (keep > 1 && probs[keep - 1] < floor) --keep;
          if (keep < non_banned) {
            probs.resize(keep);
            idx.resize(keep);
            double s2 = 0.0;
            for (double p : probs) s2 += p;
            for (double& p : probs) p /= s2;
          }
          sufficient = true;
        }
        const double top_p = std::clamp(static_cast<double>(s.top_p), 0.0, 1.0);
        double cumulative = 0.0;
        uint32_t kept = static_cast<uint32_t>(probs.size());
        for (uint32_t i = 0; i < probs.size(); ++i) {
          cumulative += probs[i];
          if (cumulative >= top_p) {
            kept = i + 1;
            sufficient = true;
            break;
          }
        }
        if (sufficient) {
          kept = std::max<uint32_t>(kept, 1u);
          probs.resize(kept);
          idx.resize(kept);
          f.mass = 0.0;
          for (double p : probs) f.mass += p;
          return f;
        }
      }
    }
  }

  // the grammar's mask: an id it refuses is never a candidate
  const auto select = [&] {
    idx.clear();
    if (uint64_t(k) * 64 <= vocab_used) {
      // a small k (the models' 20-50 of 248k): one pass keeping the best 4k seen, cut to k whenever full - an id at or
      // below the k-th kept logit cannot enter (a later id loses the tie), so nearly every id costs one compare (and
      // the grammar is asked only of the ids that would enter)
      idx.reserve(4 * size_t(k));
      bool cut = false;
      float worst = 0.0f;
      // a grammar that allows few ids never fills the 4k: past 8192 asks its whole mask is read instead
      const std::vector<uint64_t>* bits = nullptr;
      uint32_t asked = 0;
      for (uint32_t i = 0; i < vocab_used; ++i) {
        if (cut && !(logits[i] > worst)) continue;
        if (mask) {
          if (!bits && ++asked > 8192) bits = &mask->bits();
          if (bits ? ((*bits)[i / 64] >> (i % 64) & 1) == 0 : !mask->allows(i)) continue;
        }
        idx.push_back(i);
        if (idx.size() == 4 * size_t(k)) {
          std::nth_element(idx.begin(), idx.begin() + (k - 1), idx.end(), before);
          idx.resize(k);
          worst = logits[*std::min_element(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) { return before(b, a); })];
          cut = true;
        }
      }
      std::sort(idx.begin(), idx.end(), before);
      if (idx.size() > k) idx.resize(k);
    } else {
      idx.reserve(vocab_used);
      const std::vector<uint64_t>* bits = mask ? &mask->bits() : nullptr;
      for (uint32_t i = 0; i < vocab_used; ++i)
        if (!bits || ((*bits)[i / 64] >> (i % 64) & 1)) idx.push_back(i);
      const size_t kept = std::min<size_t>(k, idx.size());
      if (kept * 8 < idx.size()) std::partial_sort(idx.begin(), idx.begin() + kept, idx.end(), before);
      else sort_by_logit(idx, logits);   // most of the row or all of it
      idx.resize(kept);
    }
  };
  select();
  if (idx.empty() && mask) {   // a grammar that allows none of the row's ids (cannot happen): the row unmasked
    mask.reset();
    select();
  }
  // banned ids sort last: they leave the candidates before the logit transform (a softcap would make them finite)
  while (s.banning() && idx.size() > 1 && logits[idx.back()] == -std::numeric_limits<float>::infinity()) idx.pop_back();
  std::vector<float> z(idx.size());
  for (size_t i = 0; i < idx.size(); ++i) z[i] = logits[idx[i]];
  weigh(f, z, s);
  return f;
}

namespace {
using Counts = std::unordered_map<uint32_t, uint32_t>;

// What the presence and frequency penalties take off an id's logit: p * (count > 0) + f * count, its count over `counts`
// (null: none) plus the tail's.
struct CountPenalty {
  const Counts* counts;
  Counts in_tail;
  float p, f;
  uint32_t count(uint32_t id) const {
    uint32_t n = 0;
    if (counts)
      if (const auto it = counts->find(id); it != counts->end()) n = it->second;
    const auto t = in_tail.find(id);
    return n + (t == in_tail.end() ? 0 : t->second);
  }
  float delta(uint32_t n) const { return p * (n > 0 ? 1.0f : 0.0f) + f * static_cast<float>(n); }
};

// The penalties of apply_additive_penalties as `apply(CountPenalty)`, in their order: the counts of every id, then those
// outside the tool-call blocks.
template <class Apply>
void additive_penalties(Apply&& apply, const SeenIds* seen, std::span<const uint32_t> tail, float presence,
                        float frequency, bool presence_exempt, bool frequency_exempt) {
  // without the markers (no SeenIds::exempt_calls) the server's penalty is applied everywhere
  const bool exempt = seen && seen->calls_exempt();
  const float pe = exempt && presence_exempt ? presence : 0.0f, fe = exempt && frequency_exempt ? frequency : 0.0f;
  if (presence - pe != 0.0f || frequency - fe != 0.0f) {
    Counts in_tail;
    for (uint32_t id : tail) ++in_tail[id];
    apply(CountPenalty{seen ? &seen->output_counts() : nullptr, std::move(in_tail), presence - pe, frequency - fe});
  }
  if (pe == 0.0f && fe == 0.0f) return;
  // the exempt part: the tail's ids inside a block are not counted, and a row inside one is not penalised
  Counts outside;
  SeenIds::CallState at = seen->call_state();
  for (uint32_t id : tail)
    if (!seen->call_step(id, at)) ++outside[id];
  if (!at.exempt()) apply(CountPenalty{&seen->outside_counts(), std::move(outside), pe, fe});
}

// One candidate row's logits with the request's penalties (filter_probs' rule: the repetition penalty over s.seen's
// ids and `tail`, then the presence / frequency penalty over s.seen's counts and `tail`), into `out` (c values, the
// candidates' places); false when no penalty applies (the row as read).
bool penalise_top(const uint32_t* ids, const float* logits, uint32_t c, const Sampling& s,
                  std::span<const uint32_t> tail, std::vector<float>& out) {
  if (!s.penalised() || (!s.seen && tail.empty())) return false;
  out.assign(logits, logits + c);
  if (s.repetition_penalty != 1.0f)   // each listed id once, from its value as read (apply_repetition_penalty's gather)
    for (uint32_t i = 0; i < c; ++i)
      if ((s.seen && s.seen->contains(ids[i])) || std::ranges::find(tail, ids[i]) != tail.end())
        out[i] = repeated(out[i], s.repetition_penalty);
  additive_penalties(   // each candidate's count looked up: the cost does not grow with the answer
      [&](const CountPenalty& a) {
        for (uint32_t i = 0; i < c; ++i)
          if (const uint32_t n = a.count(ids[i])) out[i] -= a.delta(n);
      },
      s.seen, tail, s.presence_penalty, s.frequency_penalty, s.presence_exempt, s.frequency_exempt);
  return true;
}

// filter_top's part after the penalty: `logits` the candidates' values as filtered
// `fewer`: the candidates are every id the row allows (a grammar's), so top-k may hold fewer
FilteredProbs filter_values(const uint32_t* ids, const float* logits, uint32_t c, uint32_t vocab_used,
                            const Sampling& s, bool fewer = false) {
  uint32_t k = std::min(s.top_k == 0 ? vocab_used : s.top_k, vocab_used);
  std::vector<uint32_t> at;   // the candidates' places, in filter_probs' order (descending logit, equal logits by id)
  at.reserve(c);
  for (uint32_t i = 0; i < c; ++i)
    if (ids[i] < vocab_used) at.push_back(i);
  if (fewer) k = std::min<uint32_t>(k, static_cast<uint32_t>(at.size()));
  if (at.size() < k)
    throw std::logic_error("server::filter_top: " + std::to_string(at.size()) + " candidates for top-k " +
                           std::to_string(k));
  std::partial_sort(at.begin(), at.begin() + k, at.end(), [&](uint32_t a, uint32_t b) {
    return logits[a] > logits[b] || (logits[a] == logits[b] && ids[a] < ids[b]);
  });
  FilteredProbs f;
  f.ids.resize(k);
  std::vector<float> z(k);
  for (uint32_t i = 0; i < k; ++i) {
    f.ids[i] = ids[at[i]];
    z[i] = logits[at[i]];
  }
  weigh(f, z, s);
  return f;
}

// The row from the `ids` above `bound` alone, fewer than its top-k, where top-p's cut is certain: each of the `missing`
// ids has a logit at most `bound`, so together they add at most missing x exp((bound - top) / temperature) to the
// softmax's sum (nothing once min_p drops an id at the bound), and the cut stands at the same id with that much more.
// The kept ids are filter_probs', their probabilities up to one factor (FilteredProbs::scaled). std::nullopt: the
// missing ids could move the cut.
std::optional<FilteredProbs> certain_cut(const std::vector<uint32_t>& ids, const std::vector<float>& logits,
                                         float bound, uint32_t missing, uint32_t vocab_used, const Sampling& s) {
  if (ids.empty()) return std::nullopt;
  const float temperature = s.temperature > 0.0f ? s.temperature : 1.0f;
  const float top = shaped(*std::ranges::max_element(logits), s);
  const double at_bound = std::exp(static_cast<double>((shaped(bound, s) - top) / temperature));
  const double rest = at_bound < static_cast<double>(s.min_p) ? 0.0 : missing * at_bound;
  FilteredProbs f = filter_values(ids.data(), logits.data(), static_cast<uint32_t>(ids.size()), vocab_used, s, true);
  // probs[0] = 1 / the sum of the known weights, the top's being 1; the slack is far above the sums' rounding
  if (f.mass < static_cast<double>(s.top_p) * (1.0 + rest * f.probs[0]) + 1e-9) return std::nullopt;
  f.scaled = true;
  return f;
}
}  // namespace

FilteredProbs filter_top(const uint32_t* ids, const float* logits, uint32_t c, uint32_t vocab_used,
                         const Sampling& s, std::span<const uint32_t> tail) {
  std::vector<float> penalised;
  if (penalise_top(ids, logits, c, s, tail, penalised)) logits = penalised.data();
  return filter_values(ids, logits, c, vocab_used, s);
}

void apply_repetition_penalty(float* logits, uint32_t vocab_used, const std::vector<uint32_t>& ids, float penalty) {
  if (penalty == 1.0f) return;
  std::vector<float> scores;
  scores.reserve(ids.size());
  for (uint32_t id : ids) scores.push_back(repeated(id < vocab_used ? logits[id] : 0.0f, penalty));
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] < vocab_used) logits[ids[i]] = scores[i];
}

void apply_additive_penalties(float* logits, uint32_t vocab_used, const SeenIds* seen, std::span<const uint32_t> tail,
                              float presence, float frequency, bool presence_exempt, bool frequency_exempt) {
  additive_penalties(
      [&](const CountPenalty& a) {
        const auto sub = [&](uint32_t id) {
          if (id < vocab_used) logits[id] -= a.delta(a.count(id));
        };
        if (a.counts)
          for (const auto& [id, count] : *a.counts) sub(id);
        for (const auto& [id, count] : a.in_tail)
          if (!a.counts || !a.counts->contains(id)) sub(id);
      },
      seen, tail, presence, frequency, presence_exempt, frequency_exempt);
}

float noise_uniform(uint64_t key, uint32_t salted_pos, uint32_t id) {
  return common::murmur3_uniform(key, salted_pos, id);
}

uint64_t noise_key(const Sampling& s) {
  if (s.has_seed) return s.seed;
  std::random_device rd;
  return uint64_t(rd()) << 32 | rd();
}

uint32_t draw(const FilteredProbs& f, Noise n) {
  // x_i = log p_i + g(u_i), the largest wins, the first of equals. g falls as u grows, so an id whose u is above what the
  // block's largest probability would need to pass `top` cannot win: a row of a whole vocabulary takes the logarithms
  // of a few hundred ids. 1e-6 covers the rounding of the bound.
  constexpr size_t kBlock = 64;
  uint32_t best = 0;
  double top = -INFINITY;
  std::array<float, kBlock> u;
  for (size_t b = 0; b < f.ids.size(); b += kBlock) {
    const size_t m = std::min(kBlock, f.ids.size() - b);
    const double most = *std::max_element(f.probs.begin() + b, f.probs.begin() + b + m);
    if (!(most > 0.0)) continue;
    for (size_t i = 0; i < m; ++i) u[i] = noise_uniform(n.key, n.pos + kNoiseSalt, f.ids[b + i]);
    const double reach = -std::expm1(-std::exp(std::log(most) - top + 1e-6));
    for (size_t i = 0; i < m; ++i) {
      if (double(u[i]) > reach || !(f.probs[b + i] > 0.0)) continue;
      const double x = std::log(f.probs[b + i]) - std::log(-std::log1p(-double(u[i])));
      if (x > top) {
        top = x;
        best = uint32_t(b + i);
      }
    }
  }
  return f.ids[best];
}

namespace {
// Row i follows the pending id and drafts 1..i: history[0 .. i].
std::span<const uint32_t> row_tail(std::span<const uint32_t> history, uint32_t i) {
  return history.first(std::min<size_t>(history.size(), size_t(i) + 1));
}
}  // namespace

AcceptResult accept_greedy(const uint32_t* verify_argmax, const uint32_t* drafts, uint32_t k) {
  common::round_accept();
  uint32_t j = 0;
  while (j < k && drafts[j] == verify_argmax[j]) ++j;
  return {j, verify_argmax[j]};
}

uint32_t sample_draft(const float* q_row, uint32_t vocab_used, const Sampling& s, Noise n,
                      std::span<const uint32_t> tail) {
  return draw(filter_probs(q_row, vocab_used, s, tail), n);
}

namespace {
// The rule over the target's filtered rows `p(i)` (row i's FilteredProbs): the whole rows' filter_probs or the
// candidate rows' filter_top, one rule either way.
template <class P>
AcceptResult sampled_rule(const P& p_row, const uint32_t* drafts, uint32_t k, Noise n) {
  for (uint32_t i = 0; i < k; ++i) {
    const uint32_t y = draw(p_row(i), n.at(i));
    if (y != drafts[i]) return {i, y};
  }
  return {k, draw(p_row(k), n.at(k))};
}

// row i of the whole rows, its penalty over history[0 .. i]; row i of the candidate rows
auto full_rows(const float* p_rows, uint32_t vocab_used, size_t row_stride, const Sampling& s,
               std::span<const uint32_t> history) {
  return [=, &s](uint32_t i) {
    return filter_probs(p_rows + i * row_stride, vocab_used, s, row_tail(history, i));
  };
}
auto top_rows(const TopRows& p, uint32_t vocab_used, const Sampling& s) {
  if (!top_rows_exact(s, p.cover))
    throw std::logic_error("server: the candidate rows cover " + std::to_string(p.cover) +
                           " ids, the request's top-k is " + std::to_string(s.top_k) +
                           (s.penalised() ? " with a penalty" : ""));
  return [&p, vocab_used, &s](uint32_t i) {
    return filter_top(p.ids + size_t(i) * p.c, p.logits + size_t(i) * p.c, p.c, vocab_used, s);
  };
}
}  // namespace

bool top_rows_exact(const Sampling& s, uint32_t cover) {
  return !s.penalised() && !s.banning() && !s.grammar && s.top_k > 0 && s.top_k <= cover;
}

bool top_rows_usable(const Sampling& s, uint32_t cover) {
  return s.repetition_penalty >= 1.0f && s.presence_penalty >= 0.0f && s.frequency_penalty >= 0.0f && s.top_k > 0 &&
         s.top_k <= cover;
}

bool top_rows_usable_p(const Sampling& s, uint32_t cover) {
  if (top_rows_usable(s, cover)) return true;
  return s.top_k == 0 && (s.top_p < 1.0f || s.min_p > 0.0f) && s.repetition_penalty >= 1.0f &&
         s.presence_penalty >= 0.0f && s.frequency_penalty >= 0.0f;
}

std::optional<FilteredProbs> filter_top_p(const TopRows& p, uint32_t i, uint32_t vocab_used,
                                          const Sampling& s, std::span<const uint32_t> tail,
                                          double exact_total_sum) {
  if (top_rows_usable(s, p.cover)) return filter_top_penalised(p, i, vocab_used, s, tail);
  if (!top_rows_usable_p(s, p.cover)) return std::nullopt;
  const uint32_t* ids = p.ids + size_t(i) * p.c;
  const float* logits = p.logits + size_t(i) * p.c;
  const std::optional<grammar::Row> mask = grammar_row(s, tail);
  if (mask) {
    if (const auto only = mask->forced_single(); only && *only < vocab_used) {
      return FilteredProbs{{*only}, {1.0}, 1.0};
    }
  }
  std::vector<float> pen;
  const bool penalised = penalise_top(ids, logits, p.c, s, tail, pen);
  std::vector<uint32_t> banned, only;
  if (s.banned) banned = *s.banned;
  if (s.header_rules && s.header_rules->row(*s.seen, tail, banned, only)) return std::nullopt;
  const auto allows = [&](uint32_t id) {
    return std::ranges::find(banned, id) == banned.end() && (!mask || mask->allows(id));
  };
  const float* values = penalised ? pen.data() : logits;
  std::vector<float> raw;
  raw.reserve(p.c);
  for (uint32_t c = 0; c < p.c; ++c)
    if (ids[c] < vocab_used) raw.push_back(logits[c]);
  const bool every = raw.size() < p.cover;
  float bound = -std::numeric_limits<float>::infinity();
  if (!every) {
    std::nth_element(raw.begin(), raw.begin() + (p.cover - 1), raw.end(), std::greater<float>());
    bound = raw[p.cover - 1];
  }

  // Fast exact full-vocab top_p / min_p cut using GPU-computed exact_total_sum (zero 1 MB D2H fallback).
  // Supports both unpenalised rows (exact full-vocab denominator) and monotonically penalised rows
  // (repetition >= 1, presence/frequency >= 0, where unseen tail weights can only decrease, so
  // exact_total_sum - hot_raw_sum gives a ~10,000x tighter upper bound than missing * exp((bound-top)/T)).
  if (!every && exact_total_sum > 0.0 && std::isfinite(exact_total_sum) && !mask && banned.empty() &&
      s.softcap <= 0.0f && s.logit_mult == 1.0f) {
    std::vector<uint32_t> at;
    at.reserve(p.c);
    for (uint32_t c = 0; c < p.c; ++c)
      if (ids[c] < vocab_used) at.push_back(c);
    if (!at.empty()) {
      const float temperature = s.temperature > 0.0f ? s.temperature : 1.0f;
      const double top_p = std::clamp(static_cast<double>(s.top_p), 0.0, 1.0);
      constexpr double kTol = 1e-4;
      if (!penalised) {
        std::sort(at.begin(), at.end(), [&](uint32_t a, uint32_t b) {
          return logits[a] > logits[b] || (logits[a] == logits[b] && ids[a] < ids[b]);
        });
        const float top = logits[at[0]];
        const uint32_t k = static_cast<uint32_t>(at.size());
        FilteredProbs f;
        f.ids.resize(k);
        f.probs.resize(k);
        double hot_sum = 0.0;
        for (uint32_t j = 0; j < k; ++j) {
          f.ids[j] = ids[at[j]];
          f.probs[j] = std::exp(static_cast<double>((logits[at[j]] - top) / temperature));
          hot_sum += f.probs[j];
        }
        const double total_sum = std::max(exact_total_sum, hot_sum);
        for (double& pr : f.probs) pr /= total_sum;
        bool sufficient = false;
        if (s.min_p > 0.0f) {
          const double floor = static_cast<double>(s.min_p) * f.probs[0];
          if (f.probs.back() < floor - 1e-6) {
            uint32_t keep = k;
            while (keep > 1 && f.probs[keep - 1] < floor) --keep;
            if (keep < k && f.probs[keep - 1] > floor + 1e-6) {
              f.probs.resize(keep);
              f.ids.resize(keep);
              double s2 = 0.0;
              for (double pr : f.probs) s2 += pr;
              for (double& pr : f.probs) pr /= s2;
              sufficient = true;
            }
          }
        }
        double cumulative = 0.0;
        uint32_t kept = static_cast<uint32_t>(f.probs.size());
        for (uint32_t j = 0; j < f.probs.size(); ++j) {
          const double prev = cumulative;
          cumulative += f.probs[j];
          if (cumulative >= top_p) {
            if (sufficient || (cumulative >= top_p + kTol && (j == 0 || prev <= top_p - kTol))) {
              kept = j + 1;
              sufficient = true;
            }
            break;
          }
        }
        if (sufficient) {
          kept = std::max<uint32_t>(kept, 1u);
          f.probs.resize(kept);
          f.ids.resize(kept);
          f.mass = 0.0;
          for (double pr : f.probs) f.mass += pr;
          return f;
        }
      } else if (s.min_p <= 0.0f) {
        // Penalised monotonic path (covers default b70-serve presence_penalty = 0.50).
        float raw_top = logits[at[0]];
        for (uint32_t c : at)
          if (logits[c] > raw_top) raw_top = logits[c];
        double hot_raw_sum = 0.0;
        for (uint32_t c : at) hot_raw_sum += std::exp(static_cast<double>((logits[c] - raw_top) / temperature));
        const double r_raw = std::max(0.0, exact_total_sum - hot_raw_sum) + 1e-5 * exact_total_sum;
        std::sort(at.begin(), at.end(), [&](uint32_t a, uint32_t b) {
          return values[a] > values[b] || (values[a] == values[b] && ids[a] < ids[b]);
        });
        const float top_pen = values[at[0]];
        if (top_pen > bound) {
          const double r_max = r_raw * std::exp(static_cast<double>((raw_top - top_pen) / temperature));
          const uint32_t k = static_cast<uint32_t>(at.size());
          std::vector<double> w(k);
          double s_known = 0.0;
          for (uint32_t j = 0; j < k; ++j) {
            w[j] = std::exp(static_cast<double>((values[at[j]] - top_pen) / temperature));
            s_known += w[j];
          }
          double cum_w = 0.0;
          for (uint32_t j = 0; j < k && values[at[j]] > bound; ++j) {
            const double prev_w = cum_w;
            cum_w += w[j];
            const double lo = cum_w / (s_known + r_max);
            if (lo >= top_p + kTol) {
              const double hi_prev = prev_w / s_known;
              if (j == 0 || hi_prev <= top_p - kTol) {
                const uint32_t kept = j + 1;
                FilteredProbs f;
                f.ids.resize(kept);
                f.probs.resize(kept);
                f.mass = 0.0;
                for (uint32_t m = 0; m < kept; ++m) {
                  f.ids[m] = ids[at[m]];
                  f.probs[m] = w[m] / s_known;
                  f.mass += f.probs[m];
                }
                f.scaled = true;
                return f;
              }
              break;
            }
          }
        }
      }
    }
  }

  std::vector<uint32_t> above_ids;
  std::vector<float> above;
  above_ids.reserve(p.c);
  above.reserve(p.c);
  for (uint32_t c = 0; c < p.c; ++c) {
    if (ids[c] >= vocab_used || !allows(ids[c])) continue;
    if (every || values[c] > bound) {
      above_ids.push_back(ids[c]);
      above.push_back(values[c]);
    }
  }
  if (every) return above_ids.empty() ? std::nullopt : std::optional<FilteredProbs>(filter_values(above_ids.data(), above.data(), static_cast<uint32_t>(above_ids.size()), vocab_used, s, true));
  const uint32_t missing = vocab_used > above_ids.size() ? vocab_used - static_cast<uint32_t>(above_ids.size()) : 0u;
  return certain_cut(above_ids, above, bound, missing, vocab_used, s);
}

std::optional<FilteredProbs> filter_top_penalised(const TopRows& p, uint32_t i, uint32_t vocab_used,
                                                  const Sampling& s, std::span<const uint32_t> tail) {
  if (!top_rows_usable(s, p.cover))
    throw std::logic_error("server::filter_top_penalised: a penalty that can raise a logit, or top-k " +
                           std::to_string(s.top_k) + " past " + std::to_string(p.cover) + " candidates");
  const uint32_t* ids = p.ids + size_t(i) * p.c;
  const float* logits = p.logits + size_t(i) * p.c;
  const std::optional<grammar::Row> mask = grammar_row(s, tail);
  if (mask) {
    if (const auto only = mask->forced_single(); only && *only < vocab_used) {
      return FilteredProbs{{*only}, {1.0}, 1.0};
    }
  }
  std::vector<float> pen;
  const bool penalised = penalise_top(ids, logits, p.c, s, tail, pen);
  std::vector<uint32_t> banned, only;
  if (s.banned) banned = *s.banned;
  // a header that may go on with a few ids only: they need not be among the candidates
  if (s.header_rules && s.header_rules->row(*s.seen, tail, banned, only)) return std::nullopt;
  const auto allows = [&](uint32_t id) { return std::ranges::find(banned, id) == banned.end() && (!mask || mask->allows(id)); };
  if (!penalised && !mask && banned.empty()) return filter_values(ids, logits, p.c, vocab_used, s);
  const float* values = penalised ? pen.data() : logits;
  std::vector<float> raw;
  for (uint32_t c = 0; c < p.c; ++c)
    if (ids[c] < vocab_used) raw.push_back(logits[c]);
  const bool every = raw.size() < p.cover;   // every id below vocab_used is a candidate
  // an id past the candidates has a logit at most the cover-th best's, and a penalty only lowers it: the top-k of the
  // candidates above it (the ones the row allows, with a grammar or banned ids) are the row's
  float bound = -std::numeric_limits<float>::infinity();
  if (!every) {
    std::nth_element(raw.begin(), raw.begin() + (p.cover - 1), raw.end(), std::greater<float>());
    bound = raw[p.cover - 1];
  }
  const uint32_t k = std::min(s.top_k, vocab_used);
  if (!mask && banned.empty()) {
    std::vector<uint32_t> above_ids;
    std::vector<float> above;
    for (uint32_t c = 0; c < p.c; ++c)
      if (ids[c] < vocab_used && pen[c] > bound) above_ids.push_back(ids[c]), above.push_back(pen[c]);
    if (!every && above.size() < k)
      return certain_cut(above_ids, above, bound, k - static_cast<uint32_t>(above.size()), vocab_used, s);
    return filter_values(ids, pen.data(), p.c, vocab_used, s);
  }
  std::vector<uint32_t> kept_ids, above_ids;
  std::vector<float> kept, above;
  for (uint32_t c = 0; c < p.c; ++c) {
    if (ids[c] >= vocab_used || !allows(ids[c])) continue;
    kept_ids.push_back(ids[c]);
    kept.push_back(values[c]);
    if (values[c] > bound) above_ids.push_back(ids[c]), above.push_back(values[c]);
  }
  bool fewer = every;
  if (!every && above.size() < k) {
    // fewer than top-k allowed above the bound: the candidates still decide the row when top-p cuts among them whatever
    // the others are, or when they hold every id the grammar allows (a key's or an enum's few)
    if (auto f = certain_cut(above_ids, above, bound, k - static_cast<uint32_t>(above.size()), vocab_used, s)) return f;
    if (!mask) return std::nullopt;
    const std::vector<uint64_t>& bits = mask->bits();
    uint32_t outside = 0;
    for (size_t w = 0; w < bits.size() && outside == 0; ++w)
      for (uint64_t b = bits[w]; b != 0 && outside == 0; b &= b - 1) {
        const uint32_t id = static_cast<uint32_t>(w * 64 + static_cast<size_t>(std::countr_zero(b)));
        if (id < vocab_used && std::ranges::find(banned, id) == banned.end() &&
            std::ranges::find(kept_ids, id) == kept_ids.end())
          ++outside;
      }
    if (outside != 0) return std::nullopt;
    fewer = true;
  }
  if (kept_ids.empty()) return std::nullopt;
  return filter_values(kept_ids.data(), kept.data(), static_cast<uint32_t>(kept_ids.size()), vocab_used, s, fewer);
}

namespace {
// row i of the candidate rows under top_rows_usable, its penalty over `tail`: filter_top_penalised, else the row read
// whole
FilteredProbs top_row(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s,
                      std::span<const uint32_t> tail, WholeRow whole) {
  if (top_rows_exact(s, p.cover))
    return filter_top(p.ids + size_t(i) * p.c, p.logits + size_t(i) * p.c, p.c, vocab_used, s);
  if (std::optional<FilteredProbs> f = filter_top_penalised(p, i, vocab_used, s, tail)) return *std::move(f);
  return filter_probs(whole(i), vocab_used, s, tail);
}
}  // namespace

AcceptResult accept_sampled(const float* p_rows, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            size_t row_stride, const Sampling& s, Noise n, std::span<const uint32_t> history) {
  common::round_accept();
  const auto row = full_rows(p_rows, vocab_used, row_stride, s, history);
  // Without a top-k a row costs milliseconds (a whole vocabulary weighed and sorted): four at a time, each on a thread
  // of its own. A grammar's tables grow as its rows are read: one thread's.
  constexpr uint32_t kAtOnce = 4;
  if (k == 0 || s.grammar || (s.top_k > 0 && uint64_t(s.top_k) * 8 < vocab_used) || vocab_used < (1u << 16))
    return sampled_rule(row, drafts, k, n);
  for (uint32_t i = 0;; i += kAtOnce) {
    const uint32_t m = std::min(kAtOnce, k + 1 - i);
    const auto drawn = [&](uint32_t j) { return draw(row(j), n.at(j)); };
    std::array<std::future<uint32_t>, kAtOnce> beside;
    for (uint32_t j = 1; j < m; ++j) beside[j] = std::async(std::launch::async, drawn, i + j);
    std::array<uint32_t, kAtOnce> y{drawn(i)};
    for (uint32_t j = 1; j < m; ++j) y[j] = beside[j].get();
    for (uint32_t j = 0; j < m; ++j)
      if (i + j == k || y[j] != drafts[i + j]) return {i + j, y[j]};
  }
}

AcceptResult accept_sampled(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            const Sampling& s, Noise n) {
  common::round_accept();
  return sampled_rule(top_rows(p, vocab_used, s), drafts, k, n);
}

AcceptResult accept_sampled(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            const Sampling& s, Noise n, std::span<const uint32_t> history, WholeRow whole) {
  common::round_accept();
  return sampled_rule([&](uint32_t i) { return top_row(p, i, vocab_used, s, row_tail(history, i), whole); }, drafts,
                      k, n);
}

uint32_t draw(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n) {
  return draw(top_rows(p, vocab_used, s)(i), n.at(i));
}

uint32_t draw(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n,
              std::span<const uint32_t> tail, WholeRow whole) {
  return draw(top_row(p, i, vocab_used, s, tail, whole), n.at(i));
}

uint32_t sample_draft(const TopRows& q, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n) {
  return draw(q, i, vocab_used, s, n);
}

uint32_t sample_draft(const TopRows& q, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n,
                      std::span<const uint32_t> tail, WholeRow whole) {
  return draw(q, i, vocab_used, s, n, tail, whole);
}

double SparseQ::prob(uint32_t id) const {
  for (uint32_t i = 0; i < n; ++i)
    if (ids[i] == id) return probs[i];
  return 0.0;
}

SparseQ dflash_q(const uint32_t* cand, const float* scores, uint32_t n, float temperature) {
  if (n > SparseQ::kMax) throw std::invalid_argument("server::dflash_q: more than 16 candidates");
  if (!(temperature > 0.0f)) throw std::invalid_argument("server::dflash_q: the temperature must be > 0");
  SparseQ q;
  q.n = n;
  double mx = -INFINITY;
  for (uint32_t i = 0; i < n; ++i)
    if (std::isfinite(scores[i])) mx = std::max(mx, double(scores[i]) / temperature);
  double z = 0.0;
  for (uint32_t i = 0; i < n; ++i) {
    q.ids[i] = cand[i];
    q.probs[i] = std::isfinite(scores[i]) ? std::exp(double(scores[i]) / temperature - mx) : 0.0;
    z += q.probs[i];
  }
  if (!(z > 0.0)) throw std::invalid_argument("server::dflash_q: no candidate has a finite score");
  for (uint32_t i = 0; i < n; ++i) q.probs[i] /= z;
  return q;
}

SparseQ dflash_q(const uint32_t* cand, const float* scores, float rms, uint32_t n, float temperature) {
  if (n > SparseQ::kMax) throw std::invalid_argument("server::dflash_q: more than 16 candidates");
  float s[SparseQ::kMax];
  for (uint32_t i = 0; i < n; ++i) s[i] = scores[i] / rms;
  return dflash_q(cand, s, n, temperature);
}

float dflash_temperature(const Sampling& s) { return s.temperature > 0.0f ? s.temperature : 1.0f; }

namespace {
template <class P>
TreeAcceptResult sampled_tree_rule(const P& p_row, uint32_t rows, const uint8_t* parent, const uint32_t* id, Noise n) {
  TreeAcceptResult out{{0}, 0};
  for (;;) {
    const uint32_t at = out.path.back();
    const uint32_t y = draw(p_row(at, out.path), n.at(uint32_t(out.path.size() - 1)));
    uint32_t next = 0;
    for (uint32_t c = at + 1; c < rows && next == 0; ++c)
      if (parent[c] == at && id[c] == y) next = c;
    if (next == 0) {
      out.next_token = y;
      return out;
    }
    out.path.push_back(uint8_t(next));
  }
}
}  // namespace

TreeAcceptResult accept_sampled_tree(const float* p_rows, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                     uint32_t vocab_used, size_t row_stride, const Sampling& s, Noise n, uint32_t x) {
  common::round_accept();
  return sampled_tree_rule(
      [&](uint32_t r, const std::vector<uint8_t>& path) {
        const bool tailed = s.penalised() || s.grammar || s.header_rules;
        std::vector<uint32_t> tail{x};
        if (tailed)
          for (size_t d = 1; d < path.size(); ++d) tail.push_back(id[path[d]]);
        return filter_probs(p_rows + r * row_stride, vocab_used, s, tailed ? std::span<const uint32_t>(tail)
                                                                           : std::span<const uint32_t>{});
      },
      rows, parent, id, n);
}

TreeAcceptResult accept_sampled_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                     uint32_t vocab_used, const Sampling& s, Noise n) {
  common::round_accept();
  const auto row = top_rows(p, vocab_used, s);
  return sampled_tree_rule([&](uint32_t r, const std::vector<uint8_t>&) { return row(r); }, rows, parent, id, n);
}

TreeAcceptResult accept_sampled_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                     uint32_t vocab_used, const Sampling& s, Noise n, uint32_t x, WholeRow whole) {
  common::round_accept();
  return sampled_tree_rule(
      [&](uint32_t r, const std::vector<uint8_t>& path) {
        std::vector<uint32_t> tail{x};
        for (size_t d = 1; d < path.size(); ++d) tail.push_back(id[path[d]]);
        return top_row(p, r, vocab_used, s, tail, whole);
      },
      rows, parent, id, n);
}

}  // namespace server
