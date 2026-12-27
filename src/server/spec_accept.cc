#include "server/spec_accept.h"

#include "server/grammar.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <functional>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <limits>
#include <optional>
#include <random>
#include <stdexcept>
#include <string>
#include <unordered_map>

namespace server {

double FilteredProbs::prob(uint32_t id) const {
  for (size_t i = 0; i < ids.size(); ++i)
    if (ids[i] == id) return probs[i] / mass;
  return 0.0;
}

namespace {
// HF's repetition penalty on one logit: the whole row's and the candidates' operation.
float repeated(float l, float penalty) { return l < 0 ? l * penalty : l / penalty; }

// filter_probs' part after the top-k: `z_raw` are the logits of f.ids (k of them, in order); the softmax at the
// temperature, min_p and the top-p cut into f.probs and f.mass, f.ids cut with them.
void weigh(FilteredProbs& f, const std::vector<float>& z_raw, const Sampling& s) {
  std::vector<uint32_t>& idx = f.ids;
  const uint32_t k = static_cast<uint32_t>(idx.size());
  const float temperature = s.temperature > 0.0f ? s.temperature : 1.0f;
  // the model's logit transform (Sampling's multiplier and softcap, fp32) on the k candidates only - it
  // is monotone, so the top-k / top-p order by the raw logits is the transformed order. Unset (1, 0): the raw logits,
  // exactly as before.
  const bool shaped = s.softcap > 0.0f || s.logit_mult != 1.0f;
  const auto shape = [&s](float z) {
    const float x = z * s.logit_mult;
    return s.softcap > 0.0f ? s.softcap * std::tanh(x / s.softcap) : x;
  };
  const float top_logit = shaped ? shape(z_raw[0]) : z_raw[0];
  std::vector<double>& probs = f.probs;
  probs.resize(k);
  double sum = 0.0;
  for (uint32_t i = 0; i < k; ++i) {
    const float z = shaped ? shape(z_raw[i]) : z_raw[i];
    probs[i] = std::exp(static_cast<double>((z - top_logit) / temperature));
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
    for (uint32_t id : *s.banned)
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
      if (kept == idx.size())
        std::sort(idx.begin(), idx.end(), before);
      else
        std::partial_sort(idx.begin(), idx.begin() + kept, idx.end(), before);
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
// logit[id] -= delta for every id apply_additive_penalties penalises, through `sub(id, delta)`: the whole row's or the
// candidates' copy, the same float subtractions in the same order either way.
template <class Sub>
void additive_penalties(Sub&& sub, const SeenIds* seen, std::span<const uint32_t> tail, float presence,
                        float frequency, bool presence_exempt, bool frequency_exempt) {
  using Counts = std::unordered_map<uint32_t, uint32_t>;
  // logit -= p * (count > 0) + f * count over `counts` (null: none) plus the tail's `in_tail`
  const auto penalise = [&](const Counts* counts, const Counts& in_tail, float p, float f) {
    if (p == 0.0f && f == 0.0f) return;
    const auto apply = [&](uint32_t id, uint32_t count) {
      sub(id, p * (count > 0 ? 1.0f : 0.0f) + f * static_cast<float>(count));
    };
    if (counts)
      for (const auto& [id, count] : *counts) {
        const auto t = in_tail.find(id);
        apply(id, count + (t == in_tail.end() ? 0 : t->second));
      }
    for (const auto& [id, count] : in_tail)
      if (!counts || !counts->contains(id)) apply(id, count);
  };
  // without the markers (no SeenIds::exempt_calls) the server's penalty is applied everywhere
  const bool exempt = seen && seen->calls_exempt();
  const float pe = exempt && presence_exempt ? presence : 0.0f, fe = exempt && frequency_exempt ? frequency : 0.0f;
  Counts in_tail;
  for (uint32_t id : tail) ++in_tail[id];
  penalise(seen ? &seen->output_counts() : nullptr, in_tail, presence - pe, frequency - fe);
  if (pe == 0.0f && fe == 0.0f) return;
  // the exempt part: the tail's ids inside a block are not counted, and a row inside one is not penalised
  Counts outside;
  bool in_call = seen->in_call();
  for (uint32_t id : tail)
    if (!seen->call_step(id, in_call)) ++outside[id];
  if (!in_call) penalise(&seen->outside_counts(), outside, pe, fe);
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
  std::unordered_map<uint32_t, uint32_t> place;
  for (uint32_t i = 0; i < c; ++i) place.emplace(ids[i], i);
  additive_penalties(
      [&](uint32_t id, float delta) {
        if (const auto it = place.find(id); it != place.end()) out[it->second] -= delta;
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
      [&](uint32_t id, float delta) {
        if (id < vocab_used) logits[id] -= delta;
      },
      seen, tail, presence, frequency, presence_exempt, frequency_exempt);
}

namespace {
uint32_t rotl32(uint32_t v, uint32_t s) { return (v << s) | (v >> (32u - s)); }
uint32_t mm_mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}
}  // namespace

float noise_uniform(uint64_t key, uint32_t salted_pos, uint32_t id) {
  uint32_t h = 0;
  h = mm_mix(h, uint32_t(key));
  h = mm_mix(h, uint32_t(key >> 32));
  h = mm_mix(h, salted_pos);
  h = mm_mix(h, id);
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return float(h >> 16) * 0x1p-16f + (float(h & 0xFFFFu) + 0.5f) * 0x1p-32f;
}

uint64_t noise_key(const Sampling& s) {
  if (s.has_seed) return s.seed;
  std::random_device rd;
  return uint64_t(rd()) << 32 | rd();
}

uint32_t draw(const FilteredProbs& f, Noise n) {
  uint32_t best = 0;
  double top = -INFINITY;
  for (size_t i = 0; i < f.ids.size(); ++i) {
    if (!(f.probs[i] > 0.0)) continue;
    const double u = noise_uniform(n.key, n.pos + kNoiseSalt, f.ids[i]);
    const double x = std::log(f.probs[i]) - std::log(-std::log1p(-u));
    if (x > top) {
      top = x;
      best = uint32_t(i);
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
  return s.repetition_penalty >= 1.0f && s.presence_penalty >= 0.0f && s.frequency_penalty >= 0.0f && !s.banning() &&
         s.top_k > 0 && s.top_k <= cover;
}

std::optional<FilteredProbs> filter_top_penalised(const TopRows& p, uint32_t i, uint32_t vocab_used,
                                                  const Sampling& s, std::span<const uint32_t> tail) {
  if (!top_rows_usable(s, p.cover))
    throw std::logic_error("server::filter_top_penalised: a penalty that can raise a logit, banned ids, or top-k " +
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
  if (!penalised && !mask) return filter_values(ids, logits, p.c, vocab_used, s);
  const float* values = penalised ? pen.data() : logits;
  std::vector<float> raw;
  for (uint32_t c = 0; c < p.c; ++c)
    if (ids[c] < vocab_used) raw.push_back(logits[c]);
  const bool every = raw.size() < p.cover;   // every id below vocab_used is a candidate
  // an id past the candidates has a logit at most the cover-th best's, and a penalty only lowers it: the top-k of the
  // candidates above it (the ones the grammar allows, with a grammar) are the row's
  float bound = -std::numeric_limits<float>::infinity();
  if (!every) {
    std::nth_element(raw.begin(), raw.begin() + (p.cover - 1), raw.end(), std::greater<float>());
    bound = raw[p.cover - 1];
  }
  const uint32_t k = std::min(s.top_k, vocab_used);
  if (!mask) {
    uint32_t above = 0;
    for (uint32_t c = 0; c < p.c; ++c)
      if (ids[c] < vocab_used && pen[c] > bound) ++above;
    if (!every && above < k) return std::nullopt;
    return filter_values(ids, pen.data(), p.c, vocab_used, s);
  }
  std::vector<uint32_t> kept_ids;
  std::vector<float> kept;
  uint32_t above = 0;
  for (uint32_t c = 0; c < p.c; ++c) {
    if (ids[c] >= vocab_used || !mask->allows(ids[c])) continue;
    kept_ids.push_back(ids[c]);
    kept.push_back(values[c]);
    if (values[c] > bound) ++above;
  }
  bool fewer = every;
  if (!every && above < k) {
    // fewer than top-k allowed above the bound: the candidates still decide the row when they hold every id the
    // grammar allows (a key's or an enum's few)
    const std::vector<uint64_t>& bits = mask->bits();
    uint32_t outside = 0;
    for (size_t w = 0; w < bits.size() && outside == 0; ++w)
      for (uint64_t b = bits[w]; b != 0 && outside == 0; b &= b - 1) {
        const uint32_t id = static_cast<uint32_t>(w * 64 + static_cast<size_t>(std::countr_zero(b)));
        if (id < vocab_used && std::ranges::find(kept_ids, id) == kept_ids.end()) ++outside;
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
  return sampled_rule(full_rows(p_rows, vocab_used, row_stride, s, history), drafts, k, n);
}

AcceptResult accept_sampled(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            const Sampling& s, Noise n) {
  return sampled_rule(top_rows(p, vocab_used, s), drafts, k, n);
}

AcceptResult accept_sampled(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            const Sampling& s, Noise n, std::span<const uint32_t> history, WholeRow whole) {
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
  return sampled_tree_rule(
      [&](uint32_t r, const std::vector<uint8_t>& path) {
        const bool tailed = s.penalised() || s.grammar;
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
  const auto row = top_rows(p, vocab_used, s);
  return sampled_tree_rule([&](uint32_t r, const std::vector<uint8_t>&) { return row(r); }, rows, parent, id, n);
}

TreeAcceptResult accept_sampled_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                     uint32_t vocab_used, const Sampling& s, Noise n, uint32_t x, WholeRow whole) {
  return sampled_tree_rule(
      [&](uint32_t r, const std::vector<uint8_t>& path) {
        std::vector<uint32_t> tail{x};
        for (size_t d = 1; d < path.size(); ++d) tail.push_back(id[path[d]]);
        return top_row(p, r, vocab_used, s, tail, whole);
      },
      rows, parent, id, n);
}

}  // namespace server
