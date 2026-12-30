// Host-only: the speculative acceptance rule over
// synthetic logits rows. No device.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <optional>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "server/spec_accept.h"

namespace {

using server::Sampling;

// Regularised upper incomplete gamma Q(a, x) (Numerical Recipes gammq).
double gammq(double a, double x) {
  if (x <= 0) return 1.0;
  const double gln = std::lgamma(a);
  if (x < a + 1) {
    double ap = a, sum = 1.0 / a, del = sum;
    for (int n = 0; n < 1000; ++n) {
      ap += 1;
      del *= x / ap;
      sum += del;
      if (std::fabs(del) < std::fabs(sum) * 1e-15) break;
    }
    return 1.0 - sum * std::exp(-x + a * std::log(x) - gln);
  }
  double b = x + 1 - a, c = 1e300, d = 1 / b, h = d;
  for (int i = 1; i < 1000; ++i) {
    const double an = -i * (i - a);
    b += 2;
    d = an * d + b;
    if (std::fabs(d) < 1e-300) d = 1e-300;
    c = b + an / c;
    if (std::fabs(c) < 1e-300) c = 1e-300;
    d = 1 / d;
    const double del = d * c;
    h *= del;
    if (std::fabs(del - 1) < 1e-15) break;
  }
  return std::exp(-x + a * std::log(x) - gln) * h;
}

// Chi-square p-value of `counts` against the filtered distribution `f`; ids the
// filter dropped must have count 0.
double chi2_pvalue(const std::vector<uint64_t>& counts, const server::FilteredProbs& f,
                   const char* what) {
  uint64_t n = 0;
  for (uint64_t c : counts) n += c;
  double chi2 = 0;
  int bins = 0;
  for (uint32_t id = 0; id < counts.size(); ++id) {
    const double p = f.prob(id);
    if (p == 0) {
      if (counts[id] != 0) {
        std::fprintf(stderr, "%s: id %u has p = 0 but %llu draws\n", what, id,
                     static_cast<unsigned long long>(counts[id]));
        std::exit(1);
      }
      continue;
    }
    const double e = p * double(n);
    chi2 += (double(counts[id]) - e) * (double(counts[id]) - e) / e;
    ++bins;
  }
  const double pv = bins > 1 ? gammq(0.5 * (bins - 1), 0.5 * chi2) : 1.0;
  std::printf("%s: n %llu, bins %d, chi2 %.2f, p-value %.4f\n", what,
              static_cast<unsigned long long>(n), bins, chi2, pv);
  return pv;
}

std::vector<float> random_rows(uint32_t rows, uint32_t v, uint64_t seed, float scale) {
  std::mt19937_64 g(seed);
  std::normal_distribution<float> nd(0.0f, scale);
  std::vector<float> out(size_t(rows) * v);
  for (float& x : out) x = nd(g);
  return out;
}

using server::Noise;

// The full procedure (drafts drawn from q, kept by the target's draws) over 1e6 keys: the first emitted token is
// distributed as filtered p_0, the second, given d_1 was kept, as filtered p_1 (the synthetic rows are fixed, so p_1
// does not depend on the first token); and every emitted id is the plain step's draw at its row.
void chi_square_case(const Sampling& s, const char* name) {
  constexpr uint32_t V = 50, K = 2;
  constexpr int kDraws = 1000000;
  const std::vector<float> p = random_rows(K + 1, V, 11, 1.5f);
  // The draft head approximates the main model: q_i = p_i + noise.
  std::vector<float> q = random_rows(K, V, 23, 0.8f);
  for (size_t i = 0; i < q.size(); ++i) q[i] += p[i];
  const server::FilteredProbs f0 = server::filter_probs(p.data(), V, s), f1 = server::filter_probs(p.data() + V, V, s);
  std::vector<uint64_t> first(V, 0), second(V, 0);
  uint64_t kept = 0;
  for (int it = 0; it < kDraws; ++it) {
    const Noise n{2026u + uint64_t(it), 100};
    uint32_t d[K];
    for (uint32_t i = 0; i < K; ++i) d[i] = server::sample_draft(q.data() + i * V, V, s, n.at(i));
    const server::AcceptResult r = server::accept_sampled(p.data(), d, K, V, V, s, n);
    CHECK(r.accepted <= K);
    const uint32_t t0 = r.accepted >= 1 ? d[0] : r.next_token;
    CHECK_EQ(t0, server::draw(f0, n));
    ++first[t0];
    kept += r.accepted >= 1;
    if (r.accepted >= 1) {
      const uint32_t t1 = r.accepted >= 2 ? d[1] : r.next_token;
      CHECK_EQ(t1, server::draw(f1, n.at(1)));
      ++second[t1];
    }
  }
  const std::string n0 = std::string(name) + " first token vs p_0";
  const std::string n1 = std::string(name) + " second token | d_1 kept vs p_1";
  CHECK(chi2_pvalue(first, f0, n0.c_str()) >= 0.01);
  CHECK(chi2_pvalue(second, f1, n1.c_str()) >= 0.01);
  // the drafts drawn with the target's noise: kept more often than an independent draw from q would be (sum q p), and
  // less than the best any rule keeps them (sum min(p, q), the rule that draws fresh noise for the correction)
  const server::FilteredProbs fq = server::filter_probs(q.data(), V, s);
  double independent = 0, best = 0;
  for (uint32_t id = 0; id < V; ++id) {
    independent += fq.prob(id) * f0.prob(id);
    best += std::min(fq.prob(id), f0.prob(id));
  }
  std::printf("%s: d_1 kept %.4f (independent %.4f, at best %.4f)\n", name, double(kept) / kDraws, independent, best);
  CHECK(double(kept) / kDraws > independent);
}

// Deterministic drafts (prompt lookup): drafts cycling through a likely id, an unlikely one, one the filter drops
// (p = 0) and the argmax; the emitted tokens are distributed as filtered p_0 and, given d_1 kept, p_1 - the drafts
// never move the distribution. The kept rate of a draft d is p(d).
void point_mass_case(const Sampling& s, const char* name) {
  constexpr uint32_t V = 50, K = 2;
  constexpr int kDraws = 1000000;
  const std::vector<float> p = random_rows(K + 1, V, 41, 1.5f);
  const server::FilteredProbs f0 = server::filter_probs(p.data(), V, s);
  const server::FilteredProbs f1 = server::filter_probs(p.data() + V, V, s);
  // Draft choices per row: [argmax, the 2nd, the last kept, an id the filter drops (id V - 1
  // when it drops none)].
  uint32_t dropped0 = 0;
  while (f0.prob(dropped0) > 0 && dropped0 + 1 < V) ++dropped0;
  const uint32_t choice[4][K] = {{f0.ids[0], f1.ids[0]},
                                 {f0.ids[std::min<size_t>(1, f0.ids.size() - 1)], f1.ids.back()},
                                 {f0.ids.back(), f1.ids[0]},
                                 {dropped0, f1.ids[std::min<size_t>(1, f1.ids.size() - 1)]}};
  std::vector<uint64_t> first(V, 0), second(V, 0);
  uint64_t tried[4] = {}, kept[4] = {};
  for (int it = 0; it < kDraws; ++it) {
    const uint32_t* d = choice[it % 4];
    const server::AcceptResult r = server::accept_sampled(p.data(), d, K, V, V, s, Noise{2028u + uint64_t(it), 7});
    CHECK(r.accepted <= K && r.next_token < V);
    ++tried[it % 4];
    kept[it % 4] += r.accepted >= 1;
    if (r.accepted == 0) CHECK(r.next_token != d[0]);   // a rejected id is never the correction
    ++first[r.accepted >= 1 ? d[0] : r.next_token];
    if (r.accepted >= 1) ++second[r.accepted >= 2 ? d[1] : r.next_token];
  }
  const std::string n0 = std::string(name) + " point mass: first token vs p_0";
  const std::string n1 = std::string(name) + " point mass: second token | d_1 kept vs p_1";
  CHECK(chi2_pvalue(first, f0, n0.c_str()) >= 0.01);
  CHECK(chi2_pvalue(second, f1, n1.c_str()) >= 0.01);
  for (int c = 0; c < 4; ++c) {
    const double rate = double(kept[c]) / double(tried[c]);
    const double want = f0.prob(choice[c][0]);
    // 5 sigma of a binomial over 250000 tries (and exact 0 for a dropped id).
    CHECK(std::fabs(rate - want) <= 5 * std::sqrt(want * (1 - want) / double(tried[c])) + 1e-12);
  }
}

// The candidate rows (the device's top 64 a verify row, one card's list or tp's two halves' lists): filter_top is
// filter_probs bit for bit, and every acceptance gives the same result with the same RNG use, across seeds.
void candidate_rows_case() {
  constexpr uint32_t V = 248320, used = 248077, half = 124160, C = 64, R = 8, K = R - 1;
  std::mt19937_64 g(1313);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::vector<float> p(size_t(R) * V), q(size_t(K) * V);
  for (float& v : p) v = normal(g);
  for (float& v : q) v = normal(g);
  for (uint32_t r = 0; r < R; ++r) {
    float* row = p.data() + size_t(r) * V;
    for (uint32_t i = used; i < V; ++i) row[i] = 100.0f;   // the padded rows: never candidates
    // ties at the top: a run of equal logits across both halves, and (rows 1, 5) one past the 20th place
    for (uint32_t t = 0; t < 6; ++t) row[(t * 41257 + r * 977) % used] = 12.0f;
    if (r % 4 == 1)
      for (uint32_t t = 0; t < 30; ++t) row[(t * 8191 + 3) % used] = 9.5f;
    if (r == 3) row[17] = 40.0f;   // one dominant id
  }
  const auto before = [](const float* row) {
    return [row](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); };
  };
  // one card: the row's best C below `used`, best first; tp: each half's best C, card 0's list first
  const auto candidates = [&](const std::vector<float>& rows_in, uint32_t n, std::vector<uint32_t>& ids1,
                              std::vector<float>& val1, std::vector<uint32_t>& ids2, std::vector<float>& val2) {
    ids1.resize(size_t(n) * C), ids2.resize(size_t(n) * 2 * C);
    val1.resize(ids1.size()), val2.resize(ids2.size());
    for (uint32_t r = 0; r < n; ++r) {
      const float* row = rows_in.data() + size_t(r) * V;
      std::vector<uint32_t> all(used);
      for (uint32_t i = 0; i < used; ++i) all[i] = i;
      std::partial_sort(all.begin(), all.begin() + C, all.end(), before(row));
      for (uint32_t c = 0; c < C; ++c) {
        ids1[r * C + c] = all[c];
        val1[r * C + c] = row[all[c]];
      }
      for (uint32_t h = 0; h < 2; ++h) {
        std::vector<uint32_t> part;
        for (uint32_t i = h * half; i < std::min(used, (h + 1) * half); ++i) part.push_back(i);
        std::partial_sort(part.begin(), part.begin() + C, part.end(), before(row));
        for (uint32_t c = 0; c < C; ++c) {
          ids2[r * 2 * C + h * C + c] = part[c];
          val2[r * 2 * C + h * C + c] = row[part[c]];
        }
      }
    }
  };
  std::vector<uint32_t> ids1, ids2, qids1, qids2;
  std::vector<float> val1, val2, qval1, qval2;
  candidates(p, R, ids1, val1, ids2, val2);
  candidates(q, K, qids1, qval1, qids2, qval2);   // the MTP head's draft rows
  const server::TopRows one{ids1.data(), val1.data(), C, C}, two{ids2.data(), val2.data(), 2 * C, C};
  const server::TopRows qone{qids1.data(), qval1.data(), C, C}, qtwo{qids2.data(), qval2.data(), 2 * C, C};
  std::vector<Sampling> modes(4);
  for (Sampling& s : modes) s.greedy = false;
  modes[0].temperature = 0.7f, modes[0].top_k = 20, modes[0].top_p = 0.95f;   // the Qwen defaults
  modes[1].temperature = 1.0f, modes[1].top_k = 64, modes[1].top_p = 1.0f;
  modes[2].temperature = 0.6f, modes[2].top_k = 20, modes[2].top_p = 0.8f, modes[2].min_p = 0.05f;
  modes[3].temperature = 1.3f, modes[3].top_k = 5, modes[3].top_p = 0.9f, modes[3].softcap = 30.0f,
  modes[3].logit_mult = 0.5f;
  CHECK(!server::top_rows_exact(modes[0], 19));
  Sampling off = modes[0];
  off.top_k = 0;
  CHECK(!server::top_rows_exact(off, C));
  off.top_k = 20;
  off.presence_penalty = 0.5f;
  CHECK(!server::top_rows_exact(off, C));
  for (const Sampling& s : modes) {
    CHECK(server::top_rows_exact(s, C));
    for (uint32_t r = 0; r < R; ++r) {
      const server::FilteredProbs f = server::filter_probs(p.data() + size_t(r) * V, used, s);
      for (const server::TopRows* t : {&one, &two}) {
        const server::FilteredProbs c = server::filter_top(t->ids + r * t->c, t->logits + r * t->c, t->c, used, s);
        CHECK(c.ids == f.ids);
        CHECK(c.probs == f.probs);
        CHECK(c.mass == f.mass);
      }
    }
    for (uint64_t seed = 0; seed < 100; ++seed) {
      const Noise n{seed, uint32_t(seed * 37)};
      // a plain step's draw from each row (the k = 0 row, the first id)
      for (uint32_t r = 0; r < R; ++r) {
        const uint32_t id = server::draw(server::filter_probs(p.data() + size_t(r) * V, used, s), n.at(r));
        for (const server::TopRows* t : {&one, &two}) CHECK_EQ(server::draw(*t, r, used, s, n), id);
      }
      std::mt19937_64 dg(seed * 7919 + 1);
      uint32_t d[K];
      std::vector<uint32_t> hist{ids1[0]};
      // drafts: the drafter's sparse q over each row's 16 best (a skewed q), a draw from it
      for (uint32_t i = 0; i < K; ++i) {
        float sc[16];
        for (uint32_t c = 0; c < 16; ++c) sc[c] = float(dg() % 1000) / 200.0f;
        const server::SparseQ sq = server::dflash_q(&ids1[(i + 1) * C], sc, 16, server::dflash_temperature(s));
        std::discrete_distribution<uint32_t> pick(sq.probs, sq.probs + 16);
        d[i] = sq.ids[pick(dg)];
        hist.push_back(d[i]);
      }
      // MTP's rule: drafts drawn from the head's whole rows q
      uint32_t dq[K];
      for (uint32_t i = 0; i < K; ++i) dq[i] = server::sample_draft(q.data() + size_t(i) * V, used, s, n.at(i));
      const server::AcceptResult ra = server::accept_sampled(p.data(), d, K, used, V, s, n, hist);
      const server::AcceptResult sa = server::accept_sampled(p.data(), dq, K, used, V, s, n, hist);
      for (const server::TopRows* t : {&one, &two}) {
        const server::AcceptResult rb = server::accept_sampled(*t, d, K, used, s, n);
        CHECK_EQ(ra.accepted, rb.accepted);
        CHECK_EQ(ra.next_token, rb.next_token);
        const server::AcceptResult sb = server::accept_sampled(*t, dq, K, used, s, n);
        CHECK_EQ(sa.accepted, sb.accepted);
        CHECK_EQ(sa.next_token, sb.next_token);
      }
      // the head's draft rows as candidates too: the same drafts drawn
      for (const server::TopRows* tq : {&qone, &qtwo})
        for (uint32_t i = 0; i < K; ++i) CHECK_EQ(server::sample_draft(*tq, i, used, s, n), dq[i]);
    }
  }
  std::printf("candidate rows: filter_top == filter_probs bit for bit, accept_sampled the same results over 100 keys x "
              "4 samplings, one card and tp halves, for the drafter's and the head's drafts; the head's draft rows as "
              "candidates: the same drafts; a plain step's draw the same id\n");
}

// `c`, a row filtered from its candidates, is `f`, the whole row's: bit for bit, or (`scaled`) the same ids with the
// probabilities one common factor apart
void check_same_filter(const server::FilteredProbs& c, const server::FilteredProbs& f) {
  CHECK(c.ids == f.ids);
  if (!c.scaled) {
    CHECK(c.probs == f.probs);
    CHECK(c.mass == f.mass);
    return;
  }
  CHECK(c.mass >= f.mass * (1.0 - 1e-12));
  for (size_t i = 0; i < f.ids.size(); ++i)
    CHECK(std::abs(c.probs[i] / c.mass - f.probs[i] / f.mass) <= 1e-12 * (f.probs[i] / f.mass));
}

// A presence / frequency penalty on the candidate rows (the server's loop default, 1.5 with thinking off): where
// filter_top_penalised decides a row, it is filter_probs over the penalised whole row (check_same_filter), and the
// acceptance (a row it cannot decide read whole) agrees, one card's list and tp's halves, the tool-call exemption on
// and off; a penalty that pushes the row's leaders under its 64th logit leaves the row undecided.
void penalised_candidate_rows_case() {
  constexpr uint32_t V = 8192, used = 8000, half = 4096, C = 64, R = 8, K = R - 1;
  constexpr uint32_t open = 7000, close = 7001;   // the tool-call markers
  std::mt19937_64 g(4242);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::vector<float> p(size_t(R) * V);
  for (float& v : p) v = normal(g);
  for (uint32_t r = 0; r < R; ++r) {
    float* row = p.data() + size_t(r) * V;
    for (uint32_t i = used; i < V; ++i) row[i] = 100.0f;
    for (uint32_t t = 0; t < 6; ++t) row[(t * 1237 + r * 97) % used] = 11.0f;   // ties at the top
  }
  const auto before = [](const float* row) {
    return [row](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); };
  };
  std::vector<uint32_t> ids1(size_t(R) * C), ids2(size_t(R) * 2 * C);
  std::vector<float> val1(ids1.size()), val2(ids2.size());
  for (uint32_t r = 0; r < R; ++r) {
    const float* row = p.data() + size_t(r) * V;
    std::vector<uint32_t> all(used);
    for (uint32_t i = 0; i < used; ++i) all[i] = i;
    std::partial_sort(all.begin(), all.begin() + C, all.end(), before(row));
    for (uint32_t c = 0; c < C; ++c) ids1[r * C + c] = all[c], val1[r * C + c] = row[all[c]];
    for (uint32_t h = 0; h < 2; ++h) {
      std::vector<uint32_t> part;
      for (uint32_t i = h * half; i < std::min(used, (h + 1) * half); ++i) part.push_back(i);
      std::partial_sort(part.begin(), part.begin() + C, part.end(), before(row));
      for (uint32_t c = 0; c < C; ++c)
        ids2[r * 2 * C + h * C + c] = part[c], val2[r * 2 * C + h * C + c] = row[part[c]];
    }
  }
  const server::TopRows one{ids1.data(), val1.data(), C, C}, two{ids2.data(), val2.data(), 2 * C, C};
  uint32_t covered = 0, tried = 0;
  for (const bool exempt : {false, true}) {
    // the request's output so far: some of every row's leaders (twice for a few), a call block among them
    server::SeenIds seen;
    if (exempt) seen.exempt_calls(open, close);
    for (uint32_t r = 0; r < R; ++r)
      for (uint32_t c = 0; c < C; c += 5) seen.add_output(ids1[r * C + c]);
    seen.add_output(open);
    for (uint32_t c = 1; c < 12; c += 3) seen.add_output(ids1[c]);
    seen.add_output(close);
    for (uint32_t c = 0; c < 20; c += 4) seen.add_output(ids1[2 * C + c]);
    Sampling s;
    s.greedy = false, s.temperature = 0.7f, s.top_k = 20, s.top_p = 0.95f;
    s.presence_penalty = 1.5f, s.frequency_penalty = 0.25f;
    s.presence_exempt = s.frequency_exempt = exempt;
    s.seen = &seen;
    CHECK(!server::top_rows_exact(s, C));
    CHECK(server::top_rows_usable(s, C));
    for (uint64_t seed = 0; seed < 100; ++seed) {
      const Noise n{seed, uint32_t(seed * 31)};
      std::mt19937_64 dg(seed * 104729 + 7);
      uint32_t d[K];
      std::vector<uint32_t> hist{seed % 3 == 0 ? open : ids1[0]};   // a row inside a call block on some keys
      for (uint32_t i = 0; i < K; ++i) {
        d[i] = ids1[(i + 1) * C + dg() % 24];
        hist.push_back(d[i]);
      }
      const server::AcceptResult ra = server::accept_sampled(p.data(), d, K, used, V, s, n, hist);
      for (const server::TopRows* t : {&one, &two}) {
        for (uint32_t r = 0; r < R; ++r) {
          ++tried;
          const std::span<const uint32_t> tail = std::span<const uint32_t>(hist).first(r + 1);
          const std::optional<server::FilteredProbs> c = server::filter_top_penalised(*t, r, used, s, tail);
          if (!c) continue;
          ++covered;
          const server::FilteredProbs f = server::filter_probs(p.data() + size_t(r) * V, used, s, tail);
          check_same_filter(*c, f);
        }
        const auto whole = [&](uint32_t i) { return p.data() + size_t(i) * V; };
        const server::AcceptResult rb = server::accept_sampled(*t, d, K, used, s, n, hist, whole);
        CHECK_EQ(ra.accepted, rb.accepted);
        CHECK_EQ(ra.next_token, rb.next_token);
      }
    }
    // every leader of row 0 penalised far down: past the candidates' 64th logit, so the row is left undecided
    server::SeenIds all;
    for (uint32_t c = 0; c < C; ++c) all.add_output(ids1[c]);
    Sampling hard = s;
    hard.presence_exempt = hard.frequency_exempt = false;
    hard.presence_penalty = 30.0f;
    hard.seen = &all;
    const std::vector<uint32_t> h0{ids1[0]};
    CHECK(!server::filter_top_penalised(one, 0, used, hard, h0));
    CHECK(!server::filter_top_penalised(two, 0, used, hard, h0));
  }
  CHECK(covered * 10 >= tried * 9);   // the server's 1.5 keeps nearly every row on the candidates
  std::printf("penalised candidate rows: %u of %u rows decided on the candidates, filter_top_penalised is "
              "filter_probs there and the same acceptance, one card and tp halves, exemption off and on; a "
              "30 penalty on the leaders leaves the row to the whole row\n",
              covered, tried);
}

// Inkling 2 Mini's candidate rows: the device ranks the raw head rows (200064 a row, 200058 live) and the host caps the
// 64 values as read_logits caps the whole row (30 tanh(x / 30)); the capped rows' filter is the whole capped rows' bit for
// bit (the cap is monotone: the raw best are the capped best), and the acceptances agree.
void capped_candidate_rows_case() {
  constexpr uint32_t N = 200064, used = 200058, C = 64, R = 8, K = R - 1;
  constexpr float cap = 30.0f;
  std::mt19937_64 g(2027);
  std::normal_distribution<float> normal(0.0f, 4.0f);
  std::vector<float> raw(size_t(R) * N);
  for (float& v : raw) v = normal(g);
  for (uint32_t r = 0; r < R; ++r) {
    float* row = raw.data() + size_t(r) * N;
    for (uint32_t i = used; i < N; ++i) row[i] = 200.0f;   // the padded rows: never candidates
    for (uint32_t t = 0; t < 6; ++t) row[(t * 33331 + r * 977) % used] = 14.0f;   // ties at the top
    if (r == 2) row[11] = 90.0f;   // one dominant id, past the cap's knee
  }
  const auto capped = [&](float x) { return cap * std::tanh(x / cap); };
  std::vector<float> p(size_t(R) * used);   // read_logits' rows: the live ids, capped
  std::vector<uint32_t> ids(size_t(R) * C);
  std::vector<float> val(ids.size());
  for (uint32_t r = 0; r < R; ++r) {
    const float* row = raw.data() + size_t(r) * N;
    for (uint32_t i = 0; i < used; ++i) p[size_t(r) * used + i] = capped(row[i]);
    std::vector<uint32_t> all(used);
    for (uint32_t i = 0; i < used; ++i) all[i] = i;
    std::partial_sort(all.begin(), all.begin() + C, all.end(),
                      [row](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (uint32_t c = 0; c < C; ++c) {
      ids[r * C + c] = all[c];
      val[r * C + c] = capped(row[all[c]]);
    }
  }
  const server::TopRows top{ids.data(), val.data(), C, C};
  Sampling s;
  s.greedy = false;
  s.temperature = 0.7f, s.top_k = 20, s.top_p = 0.95f;
  for (uint32_t r = 0; r < R; ++r) {
    const server::FilteredProbs f = server::filter_probs(p.data() + size_t(r) * used, used, s);
    const server::FilteredProbs c = server::filter_top(top.ids + r * C, top.logits + r * C, C, used, s);
    CHECK(c.ids == f.ids);
    CHECK(c.probs == f.probs);
    CHECK(c.mass == f.mass);
  }
  for (uint64_t seed = 0; seed < 100; ++seed) {
    std::mt19937_64 dg(seed * 7919 + 1);
    uint32_t d[K];
    for (uint32_t i = 0; i < K; ++i) {
      float sc[16];
      for (uint32_t c = 0; c < 16; ++c) sc[c] = float(dg() % 1000) / 200.0f;
      const server::SparseQ sq = server::dflash_q(&ids[(i + 1) * C], sc, 16, server::dflash_temperature(s));
      std::discrete_distribution<uint32_t> pick(sq.probs, sq.probs + 16);
      d[i] = sq.ids[pick(dg)];
    }
    const Noise n{seed, 11};
    const server::AcceptResult ra = server::accept_sampled(p.data(), d, K, used, used, s, n);
    const server::AcceptResult rb = server::accept_sampled(top, d, K, used, s, n);
    CHECK_EQ(ra.accepted, rb.accepted);
    CHECK_EQ(ra.next_token, rb.next_token);
  }
  std::printf("capped candidate rows (Inkling): filter_top == filter_probs bit for bit on the capped values, "
              "accept_sampled the same results over 100 keys\n");
}

// The candidate count sized from the model's default top-k (runtime::TopLogits' C): a request with top-k at most C takes
// the candidate path, above C (or none, or a penalty) the whole rows. Kolibri's C 128 at its default sampling (top-k
// 128, T 1.0, top-p 0.97): its 128 candidates a row (the head's 128000 rows, the tokenizer's 127998 live) filter and
// draw as the whole row, bit for bit, the acceptance too.
void kolibri_candidate_rows_case() {
  constexpr uint32_t V = 128000, used = 127998, C = 128, R = 4, K = R - 1;
  for (uint32_t c : {64u, 128u}) {
    Sampling s;
    s.greedy = false;
    for (uint32_t k : {1u, 20u, 64u, 65u, 128u, 129u}) {
      s.top_k = k;
      CHECK_EQ(server::top_rows_exact(s, c), k <= c);
    }
    s.top_k = 0;
    CHECK(!server::top_rows_exact(s, c));
    s.top_k = c;
    s.repetition_penalty = 1.1f;
    CHECK(!server::top_rows_exact(s, c));
  }
  std::mt19937_64 g(4242);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  std::vector<float> p(size_t(R) * V);
  for (float& v : p) v = normal(g);
  for (uint32_t r = 0; r < R; ++r) {
    float* row = p.data() + size_t(r) * V;
    row[used] = row[used + 1] = 50.0f;   // the rows the tokenizer does not define: never candidates
    for (uint32_t t = 0; t < 8; ++t) row[(t * 15913 + r * 101) % used] = 11.0f;   // ties at the top
  }
  std::vector<uint32_t> ids(size_t(R) * C);
  std::vector<float> val(ids.size());
  for (uint32_t r = 0; r < R; ++r) {
    const float* row = p.data() + size_t(r) * V;
    std::vector<uint32_t> all(used);
    for (uint32_t i = 0; i < used; ++i) all[i] = i;
    std::partial_sort(all.begin(), all.begin() + C, all.end(),
                      [row](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
    for (uint32_t c = 0; c < C; ++c) {
      ids[r * C + c] = all[c];
      val[r * C + c] = row[all[c]];
    }
  }
  const server::TopRows top{ids.data(), val.data(), C, C};
  Sampling s;
  s.greedy = false;
  s.temperature = 1.0f, s.top_k = 128, s.top_p = 0.97f;
  CHECK(server::top_rows_exact(s, C));
  for (uint32_t r = 0; r < R; ++r) {
    const server::FilteredProbs f = server::filter_probs(p.data() + size_t(r) * V, used, s);
    const server::FilteredProbs t = server::filter_top(ids.data() + r * C, val.data() + r * C, C, used, s);
    CHECK(t.ids == f.ids);
    CHECK(t.probs == f.probs);
    CHECK(t.mass == f.mass);
  }
  for (uint64_t seed = 0; seed < 50; ++seed) {
    const Noise n{seed, 3};
    for (uint32_t r = 0; r < R; ++r)
      CHECK_EQ(server::draw(top, r, used, s, n), server::draw(server::filter_probs(p.data() + size_t(r) * V, used, s),
                                                              n.at(r)));
    // DSpark's sparse q over each row's 16 best, a draw from it, then the acceptance on the whole rows and the candidates
    std::mt19937_64 dg(seed + 77);
    uint32_t d[K];
    for (uint32_t i = 0; i < K; ++i) {
      float sc[16];
      for (uint32_t c = 0; c < 16; ++c) sc[c] = float(dg() % 1000) / 200.0f;
      const server::SparseQ sq = server::dflash_q(&ids[(i + 1) * C], sc, 16, server::dflash_temperature(s));
      std::discrete_distribution<uint32_t> pick(sq.probs, sq.probs + 16);
      d[i] = sq.ids[pick(dg)];
    }
    const server::AcceptResult ra = server::accept_sampled(p.data(), d, K, used, V, s, n);
    const server::AcceptResult rb = server::accept_sampled(top, d, K, used, s, n);
    CHECK_EQ(ra.accepted, rb.accepted);
    CHECK_EQ(ra.next_token, rb.next_token);
  }
  std::printf("candidate count: top-k <= C takes the candidate path (C 64 and 128), above C / none / a penalty the "
              "whole rows; Kolibri's 128 candidates at its default sampling: the same filter, draws and acceptance\n");
}

// Candidate rows under penalties that only lower logits (server::top_rows_usable): each row's penalised candidates give
// filter_probs' result over the penalised whole row bit for bit wherever the bound holds (the k-th kept penalised logit
// above the cover-th candidate's raw one), and the row is read whole where it does not - the same kept set, the same
// draws and acceptances for a key, one card's candidates and tp's two halves alike. Rows 0 and 4: 80 generated ids lead
// the row by far, so every penalty pushes them under the bound and the row falls back; rows 2 and 6: logits on a 0.5
// grid with the penalty 1.5 on it too, ties at the bound everywhere.
void penalised_fallback_rows_case() {
  constexpr uint32_t V = 4096, used = 4000, half = 2048, C = 64, R = 8, K = R - 1;
  constexpr uint32_t kOpen = 3990, kClose = 3991;
  std::mt19937_64 g(5151);
  std::normal_distribution<float> normal(0.0f, 2.5f);
  std::vector<uint32_t> hot(80);
  for (uint32_t j = 0; j < hot.size(); ++j) hot[j] = 7 + 37 * j;
  // the request's ids: a prompt, the hot ids generated outside a tool-call block (a quarter twice), a block, more ids
  server::SeenIds seen;
  seen.exempt_calls(kOpen, kClose);
  for (uint32_t t = 0; t < 50; ++t) seen.add(uint32_t(g() % used));
  for (uint32_t j = 0; j < hot.size(); ++j) {
    seen.add_output(hot[j]);
    if (j % 4 == 0) seen.add_output(hot[j]);
  }
  for (uint32_t id : {kOpen, hot[1], 11u, kClose}) seen.add_output(id);
  for (uint32_t t = 0; t < 40; ++t) seen.add_output(uint32_t(g() % used));
  const auto make_rows = [&](uint32_t n) {
    std::vector<float> rows(size_t(n) * V);
    for (float& v : rows) v = normal(g);
    for (uint32_t r = 0; r < n; ++r) {
      float* row = rows.data() + size_t(r) * V;
      for (uint32_t i = used; i < V; ++i) row[i] = 100.0f;   // the padded ids: never candidates
      if (r % 4 == 0)
        for (uint32_t j = 0; j < hot.size(); ++j) row[hot[j]] = 12.0f + float(j % 10) * 0.1f;
      if (r % 4 == 2)
        for (uint32_t i = 0; i < used; ++i) row[i] = std::round(row[i] * 2.0f) / 2.0f;
      if (r % 2 == 1)
        for (uint32_t j = 0; j < 10; ++j) row[hot[j * 7]] += 3.0f;   // a few generated ids among the leaders
    }
    return rows;
  };
  const std::vector<float> p = make_rows(R), q = make_rows(K);
  const auto before = [](const float* row) {
    return [row](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); };
  };
  // one card: the row's best C below `used`; tp: each half's best C, card 0's list first
  const auto candidates = [&](const std::vector<float>& rows, uint32_t n, std::vector<uint32_t>& ids1,
                              std::vector<float>& val1, std::vector<uint32_t>& ids2, std::vector<float>& val2) {
    ids1.resize(size_t(n) * C), ids2.resize(size_t(n) * 2 * C);
    val1.resize(ids1.size()), val2.resize(ids2.size());
    for (uint32_t r = 0; r < n; ++r) {
      const float* row = rows.data() + size_t(r) * V;
      std::vector<uint32_t> all(used);
      for (uint32_t i = 0; i < used; ++i) all[i] = i;
      std::partial_sort(all.begin(), all.begin() + C, all.end(), before(row));
      for (uint32_t c = 0; c < C; ++c) ids1[r * C + c] = all[c], val1[r * C + c] = row[all[c]];
      for (uint32_t h = 0; h < 2; ++h) {
        std::vector<uint32_t> part;
        for (uint32_t i = h * half; i < std::min(used, (h + 1) * half); ++i) part.push_back(i);
        std::partial_sort(part.begin(), part.begin() + C, part.end(), before(row));
        for (uint32_t c = 0; c < C; ++c)
          ids2[r * 2 * C + h * C + c] = part[c], val2[r * 2 * C + h * C + c] = row[part[c]];
      }
    }
  };
  std::vector<uint32_t> ids1, ids2, qids1, qids2;
  std::vector<float> val1, val2, qval1, qval2;
  candidates(p, R, ids1, val1, ids2, val2);
  candidates(q, K, qids1, qval1, qids2, qval2);
  const server::TopRows one{ids1.data(), val1.data(), C, C}, two{ids2.data(), val2.data(), 2 * C, C};
  const server::TopRows qone{qids1.data(), qval1.data(), C, C}, qtwo{qids2.data(), qval2.data(), 2 * C, C};

  std::vector<Sampling> modes(7);
  for (Sampling& s : modes) s.greedy = false, s.seen = &seen;
  // the server's default for Qwen4 with thinking off: presence 1.5, exempt inside tool calls
  modes[0].temperature = 0.7f, modes[0].top_k = 20, modes[0].top_p = 0.95f, modes[0].presence_penalty = 1.5f,
  modes[0].presence_exempt = true;
  modes[1].temperature = 1.0f, modes[1].top_k = 64, modes[1].top_p = 1.0f, modes[1].presence_penalty = 0.3f,
  modes[1].frequency_penalty = 0.4f;
  modes[2].temperature = 0.6f, modes[2].top_k = 20, modes[2].top_p = 0.8f, modes[2].min_p = 0.05f,
  modes[2].repetition_penalty = 1.25f;
  modes[3].temperature = 1.3f, modes[3].top_k = 5, modes[3].top_p = 0.9f, modes[3].softcap = 30.0f,
  modes[3].logit_mult = 0.5f, modes[3].presence_penalty = 1.0f, modes[3].frequency_penalty = 0.2f,
  modes[3].repetition_penalty = 1.1f;
  // banned ids: some of each row's best, one no candidate, one past the vocabulary; alone and with a penalty
  std::vector<uint32_t> banned{3999, used + 5};
  for (uint32_t r = 0; r < R; ++r) banned.push_back(ids1[size_t(r) * C + r % 3]);
  modes[4].temperature = 0.8f, modes[4].top_k = 40, modes[4].top_p = 0.95f, modes[4].banned = &banned;
  modes[5] = modes[0];
  modes[5].banned = &banned;
  // Muse's header rules: a request that has to call first (the turn's end banned), a draft that opens a header (the rows
  // in it may go on with a few ids only)
  server::SeenIds::CallMessages marks;
  marks.start = ids1[2 * C + 1], marks.message = 77, marks.ends = {ids1[C], ids1[3 * C + 1]}, marks.plain = {{}, {5}};
  server::SeenIds muse_seen;
  muse_seen.exempt_call_messages(&marks, false);
  for (uint32_t id : {11u, 12u, 13u}) muse_seen.add_output(id);
  server::HeaderRules rules;
  rules.call_first = true;
  rules.role = {5};
  rules.message = marks.message;
  rules.ends = marks.ends;
  modes[6].temperature = 1.0f, modes[6].top_k = 50, modes[6].top_p = 0.95f, modes[6].seen = &muse_seen;
  modes[6].header_rules = &rules;
  // the rule: penalties that only lower logits, banned ids and header rules, top-k set and at most the cover
  for (const Sampling& s : modes) CHECK(server::top_rows_usable(s, C) && !server::top_rows_exact(s, C));
  {
    Sampling s = modes[0];
    CHECK(server::top_rows_usable(s, C));
    s.presence_penalty = -0.1f;
    CHECK(!server::top_rows_usable(s, C));
    s = modes[1];
    s.frequency_penalty = -0.1f;
    CHECK(!server::top_rows_usable(s, C));
    s = modes[2];
    s.repetition_penalty = 0.9f;
    CHECK(!server::top_rows_usable(s, C));
    s = modes[0];
    s.top_k = 0;
    CHECK(!server::top_rows_usable(s, C));
    s.top_k = C + 1;
    CHECK(!server::top_rows_usable(s, C));
    s = modes[0];
    s.presence_penalty = 0.0f;   // no penalty at all: the exact rule
    CHECK(server::top_rows_usable(s, C) && server::top_rows_exact(s, C));
  }

  uint32_t decided[2] = {0, 0}, fell[2] = {0, 0};
  std::vector<uint32_t> by_mode(modes.size(), 0);
  for (const Sampling& s : modes)
    for (uint64_t seed = 0; seed < 40; ++seed) {
      const Noise n{seed, uint32_t(seed * 53)};
      std::mt19937_64 dg(seed * 104729 + 3);
      // the pending id and the drafts: row 1's best candidate, then ids from the next rows' candidates; some histories
      // open a tool-call block (the server's exempt penalty then leaves the later rows alone)
      std::vector<uint32_t> hist{seed % 5 == 4 ? kOpen : ids1[0]};
      uint32_t d[K];
      for (uint32_t i = 0; i < K; ++i) {
        d[i] = &s == &modes[6] && i == 5 && seed % 4 == 0 ? marks.start : ids1[size_t(i + 1) * C + dg() % 8];
        hist.push_back(d[i]);
      }
      for (const server::TopRows* t : {&one, &two}) {
        const uint32_t w = t == &one ? 0 : 1;
        std::vector<uint32_t> read;   // the rows read whole
        const auto whole = [&](uint32_t i) {
          read.push_back(i);
          return p.data() + size_t(i) * V;
        };
        for (uint32_t r = 0; r < R; ++r) {
          const std::span<const uint32_t> tail(hist.data(), r + 1);
          const server::FilteredProbs f = server::filter_probs(p.data() + size_t(r) * V, used, s, tail);
          const std::optional<server::FilteredProbs> c = server::filter_top_penalised(*t, r, used, s, tail);
          if (c) {
            ++decided[w];
            ++by_mode[size_t(&s - modes.data())];
            check_same_filter(*c, f);
          } else {
            ++fell[w];
          }
          read.clear();
          CHECK_EQ(server::draw(*t, r, used, s, n, tail, whole), server::draw(f, n.at(r)));
          CHECK(read.empty() == c.has_value());   // only a row the candidates cannot decide is read, and only it
          if (!read.empty()) CHECK(read.size() == 1 && read[0] == r);
        }
        // the acceptance: the whole rows' result, a row read only where its candidates cannot decide it
        read.clear();
        const server::AcceptResult a = server::accept_sampled(p.data(), d, K, used, V, s, n, hist);
        const server::AcceptResult b = server::accept_sampled(*t, d, K, used, s, n, hist, whole);
        CHECK_EQ(a.accepted, b.accepted);
        CHECK_EQ(a.next_token, b.next_token);
        for (uint32_t i : read)
          CHECK(!server::filter_top_penalised(*t, i, used, s, std::span<const uint32_t>(hist.data(), i + 1)));
        // a draft tree: row r a child of parent[r], its id one of the parent row's leaders
        const uint8_t parent[R] = {0, 0, 0, 1, 1, 2, 3, 5};
        uint32_t tid[R] = {0};
        for (uint32_t r = 1; r < R; ++r) tid[r] = ids1[size_t(parent[r]) * C + (r + seed) % 3];
        const server::TreeAcceptResult ta =
            server::accept_sampled_tree(p.data(), R, parent, tid, used, V, s, n, hist[0]);
        const server::TreeAcceptResult tb = server::accept_sampled_tree(*t, R, parent, tid, used, s, n, hist[0], whole);
        CHECK(ta.path == tb.path);
        CHECK_EQ(ta.next_token, tb.next_token);
      }
      // MTP's drafts from the head's rows: the candidates' draws are the whole rows' (the q row read where needed)
      for (const server::TopRows* tq : {&qone, &qtwo}) {
        const auto whole_q = [&](uint32_t i) { return q.data() + size_t(i) * V; };
        std::vector<uint32_t> h{hist[0]};
        for (uint32_t i = 0; i < K; ++i) {
          const uint32_t want = server::sample_draft(q.data() + size_t(i) * V, used, s, n.at(i), h);
          CHECK_EQ(server::sample_draft(*tq, i, used, s, n, h, whole_q), want);
          h.push_back(want);
        }
      }
    }
  for (uint32_t w = 0; w < 2; ++w) CHECK(decided[w] > 0 && fell[w] > 0);
  CHECK(by_mode[4] > 0 && by_mode[5] > 0 && by_mode[6] > 0);   // banned ids, header rules
  std::printf("penalised candidate rows, bound and fallback: %u / %u rows decided on the candidates (one card / tp halves), %u / %u read "
              "whole; filter_top_penalised is filter_probs where decided, draws, accept_sampled, the tree "
              "and the head's drafts the whole rows' over 40 keys x 7 samplings\n",
              decided[0], decided[1], fell[0], fell[1]);
}

// No top-k (or one past an eighth of the vocabulary): filter_probs over a whole vocabulary of 200,000 ids holds them by
// descending logit, equal logits by id, and draw takes the largest log p + g, the first of equals - against a plain sort
// and a plain walk. Rows on a grid (ties everywhere, 0 and -0), with banned ids and penalties, min_p and a top_p near 1.
void whole_vocabulary_case() {
  constexpr uint32_t V = 200000;
  std::mt19937_64 g(99);
  std::normal_distribution<float> normal(0.0f, 3.0f);
  server::SeenIds seen;
  for (uint32_t t = 0; t < 300; ++t) seen.add_output(uint32_t(g() % V));
  const std::vector<uint32_t> banned{5, 77, 1999};
  uint32_t draws = 0;
  for (const float grid : {0.0f, 0.5f})
    for (uint32_t mode = 0; mode < 6; ++mode) {
      std::vector<float> row(V);
      for (uint32_t i = 0; i < V; ++i) {
        const float z = normal(g);
        row[i] = grid > 0.0f ? std::round(z / grid) * grid : z;   // round() gives both 0 and -0
      }
      for (uint32_t j = 0; j < 5; ++j) row[g() % V] = 14.0f + float(j / 2);
      Sampling s;
      s.greedy = false, s.temperature = 0.9f, s.top_k = 0, s.top_p = 1.0f;
      if (mode == 1) s.top_p = 0.999f;
      if (mode == 2) s.min_p = 0.001f;
      if (mode == 3) s.presence_penalty = 0.7f, s.frequency_penalty = -0.3f, s.seen = &seen;
      if (mode == 4) s.banned = &banned, s.softcap = 30.0f;
      if (mode == 5) s.top_k = 60000;
      std::vector<float> z = row;
      if (mode == 3) server::apply_additive_penalties(z.data(), V, &seen, {}, s.presence_penalty, s.frequency_penalty);
      std::vector<uint32_t> want;
      for (uint32_t i = 0; i < V; ++i)
        if (mode != 4 || std::ranges::find(banned, i) == banned.end()) want.push_back(i);
      std::ranges::sort(want, [&](uint32_t a, uint32_t b) { return z[a] > z[b] || (z[a] == z[b] && a < b); });
      const server::FilteredProbs f = server::filter_probs(row.data(), V, s);
      CHECK(f.ids.size() <= want.size() && std::equal(f.ids.begin(), f.ids.end(), want.begin()));
      if (mode == 0) CHECK_EQ(f.ids.size(), size_t(V));
      if (mode == 5) CHECK_EQ(f.ids.size(), size_t(60000));
      for (uint32_t t = 0; t < 50; ++t, ++draws) {
        const Noise n{g(), uint32_t(t * 7)};
        double top = -INFINITY;
        uint32_t best = 0;
        for (size_t i = 0; i < f.ids.size(); ++i) {
          const double u = server::noise_uniform(n.key, n.pos + server::kNoiseSalt, f.ids[i]);
          const double x = f.probs[i] > 0.0 ? std::log(f.probs[i]) - std::log(-std::log1p(-u)) : -INFINITY;
          if (x > top) top = x, best = f.ids[i];
        }
        CHECK_EQ(server::draw(f, n), best);
      }
    }
  // the acceptance over whole rows, several at once: the plain steps' draws, whatever row the drafts end at
  std::vector<float> rows(size_t(10) * V);
  for (float& z : rows) z = normal(g);
  for (uint32_t r = 0; r < 10; ++r) rows[size_t(r) * V + g() % V] = 30.0f;
  Sampling s;
  s.greedy = false, s.top_k = 0, s.top_p = 1.0f, s.presence_penalty = 0.4f, s.seen = &seen;
  for (uint32_t t = 0; t < 12; ++t) {
    const Noise n{g(), t * 31};
    std::vector<uint32_t> hist{3}, drafts;
    uint32_t next = 0;
    for (uint32_t i = 0; i < 10; ++i) {   // the ids of plain steps, a wrong draft at place t
      next = server::draw(server::filter_probs(rows.data() + size_t(i) * V, V, s, hist), n.at(i));
      if (i == t || i == 9) break;
      drafts.push_back(next);
      hist.push_back(next);
    }
    const uint32_t kept = uint32_t(drafts.size());
    while (drafts.size() < 9) drafts.push_back(next + 1), hist.push_back(next + 1);
    const server::AcceptResult a = server::accept_sampled(rows.data(), drafts.data(), 9, V, V, s, n, hist);
    CHECK_EQ(a.accepted, kept);
    CHECK_EQ(a.next_token, next);
  }
  std::printf("whole vocabulary: the order of a plain sort and the draw of a plain walk, %u draws; ten rows accepted as "
              "plain steps draw them\n", draws);
}

}  // namespace

int main() {
  int cases = 0;
  // 1. Greedy.
  {
    const uint32_t argmax[4] = {7, 8, 9, 10};
    const uint32_t all[3] = {7, 8, 9};
    server::AcceptResult r = server::accept_greedy(argmax, all, 3);
    CHECK_EQ(r.accepted, 3u);
    CHECK_EQ(r.next_token, 10u);
    const uint32_t first_bad[3] = {1, 8, 9};
    r = server::accept_greedy(argmax, first_bad, 3);
    CHECK_EQ(r.accepted, 0u);
    CHECK_EQ(r.next_token, 7u);
    const uint32_t mid_bad[3] = {7, 2, 9};
    r = server::accept_greedy(argmax, mid_bad, 3);
    CHECK_EQ(r.accepted, 1u);
    CHECK_EQ(r.next_token, 8u);
    r = server::accept_greedy(argmax, nullptr, 0);   // k = 0: the plain step
    CHECK_EQ(r.accepted, 0u);
    CHECK_EQ(r.next_token, 7u);
    ++cases;
  }
  // 2-3. M4 chi-square, without and with the filter.
  {
    Sampling s;
    s.greedy = false;
    s.temperature = 1.0f;
    s.top_k = 0;
    s.top_p = 1.0f;
    chi_square_case(s, "unfiltered");
    ++cases;
    s.temperature = 0.7f;
    s.top_k = 12;
    s.top_p = 0.8f;
    chi_square_case(s, "top_k 12, top_p 0.8, T 0.7");
    ++cases;
  }
  // 4. One candidate left after filtering: a draft off it is always refused and the correction is that candidate; on
  // it, always kept.
  {
    constexpr uint32_t V = 20;
    Sampling s;
    s.greedy = false;
    s.top_k = 1;
    s.top_p = 0.95f;
    std::vector<float> p(3 * V, 0.0f), q(2 * V, 0.0f);
    for (uint32_t r = 0; r < 3; ++r) p[r * V + 5] = 3.0f;   // p one-hot on 5
    for (uint32_t r = 0; r < 2; ++r) q[r * V + 9] = 3.0f;   // q one-hot on 9
    for (uint64_t key = 0; key < 1000; ++key) {
      const Noise n{key, 0};
      uint32_t d[2] = {server::sample_draft(q.data(), V, s, n), server::sample_draft(q.data() + V, V, s, n.at(1))};
      CHECK_EQ(d[0], 9u);
      server::AcceptResult r = server::accept_sampled(p.data(), d, 2, V, V, s, n);
      CHECK_EQ(r.accepted, 0u);
      CHECK_EQ(r.next_token, 5u);
      d[0] = d[1] = 5;
      r = server::accept_sampled(p.data(), d, 2, V, V, s, n);
      CHECK_EQ(r.accepted, 2u);
      CHECK_EQ(r.next_token, 5u);
      r = server::accept_sampled(p.data(), nullptr, 0, V, V, s, n);   // k = 0: the plain step
      CHECK_EQ(r.accepted, 0u);
      CHECK_EQ(r.next_token, 5u);
    }
    // top_p leaving one candidate (a dominant logit), unfiltered by top_k.
    s.top_k = 0;
    s.top_p = 0.5f;
    std::vector<float> p2 = random_rows(2, V, 5, 0.1f), q2 = random_rows(1, V, 6, 0.1f);
    p2[3] = 20.0f;
    p2[V + 4] = 20.0f;
    q2[3] = 20.0f;
    for (uint64_t key = 0; key < 1000; ++key) {
      const Noise n{key, 9};
      uint32_t d[1] = {server::sample_draft(q2.data(), V, s, n)};
      CHECK_EQ(d[0], 3u);
      const server::AcceptResult r = server::accept_sampled(p2.data(), d, 1, V, V, s, n);
      CHECK_EQ(r.accepted, 1u);
      CHECK_EQ(r.next_token, 4u);
    }
    ++cases;
  }
  // 5. The emitted ids of a request whatever its rounds: rows that depend on the position only, a plain step a row
  // against rounds of 1..4 drafts (drawn from a head q, or the lookup's fixed ids, or the target's own draws): the same
  // ids. The same key gives the same ids, another key others; the draw at one position is the same at any k.
  {
    constexpr uint32_t V = 40, kRows = 7, kIds = 3000;
    Sampling s;
    s.greedy = false;
    s.temperature = 0.9f;
    s.top_k = 20;
    s.top_p = 0.95f;
    const std::vector<float> rows = random_rows(kRows, V, 77, 1.0f), q = random_rows(kRows, V, 78, 1.0f);
    const auto row = [&](uint32_t pos) { return rows.data() + size_t(pos % kRows) * V; };
    const auto plain = [&](uint64_t key) {
      std::vector<uint32_t> out;
      for (uint32_t pos = 0; pos < kIds; ++pos) out.push_back(server::draw(server::filter_probs(row(pos), V, s), {key, pos}));
      return out;
    };
    // drafts: 0 the head's draws at the rows' noise, 1 fixed ids, 2 the target's own draws (all kept)
    const auto rounds = [&](uint64_t key, int form) {
      std::vector<uint32_t> out;
      std::vector<float> p(5 * V);
      for (uint32_t pos = 0, it = 0; out.size() < kIds; ++it) {
        const uint32_t k = 1 + it % 4;
        const Noise n{key, pos};
        uint32_t d[4];
        for (uint32_t i = 0; i < k; ++i)
          d[i] = form == 0   ? server::sample_draft(q.data() + size_t((pos + i) % kRows) * V, V, s, n.at(i))
                 : form == 1 ? uint32_t(it * 7 + i) % V
                             : server::draw(server::filter_probs(row(pos + i), V, s), n.at(i));
        for (uint32_t i = 0; i <= k; ++i) std::copy(row(pos + i), row(pos + i) + V, p.begin() + size_t(i) * V);
        const server::AcceptResult r = server::accept_sampled(p.data(), d, k, V, V, s, n);
        if (form == 2) CHECK_EQ(r.accepted, k);
        for (uint32_t i = 0; i < r.accepted; ++i) out.push_back(d[i]);
        out.push_back(r.next_token);
        pos += r.accepted + 1;
      }
      out.resize(kIds);
      return out;
    };
    const std::vector<uint32_t> a = plain(4242);
    CHECK(a == plain(4242));
    CHECK(a != plain(4243));
    for (int form = 0; form < 3; ++form) CHECK(rounds(4242, form) == a);
    CHECK(rounds(4243, 0) == plain(4243));
    std::printf("keyed draws: a request's ids the same over plain steps and rounds of 1..4 drafts (the head's, fixed, "
                "the target's own), %u ids\n", kIds);
    ++cases;
  }
  // 6. a point-mass proposal (prompt lookup), without and with the filter; the one-hot edges.
  {
    Sampling s;
    s.greedy = false;
    s.temperature = 1.0f;
    s.top_k = 0;
    s.top_p = 1.0f;
    point_mass_case(s, "unfiltered");
    s.temperature = 0.7f;
    s.top_k = 12;
    s.top_p = 0.8f;
    point_mass_case(s, "top_k 12, top_p 0.8, T 0.7");
    constexpr uint32_t V = 20;
    std::vector<float> p(3 * V, 0.0f);
    for (uint32_t r = 0; r < 3; ++r) p[r * V + 5] = 30.0f;   // p (numerically) one-hot on 5
    s.top_k = 1;
    for (uint64_t key = 0; key < 1000; ++key) {
      const uint32_t right[2] = {5, 5}, wrong[2] = {9, 5};
      server::AcceptResult r = server::accept_sampled(p.data(), right, 2, V, V, s, {key, 0});
      CHECK_EQ(r.accepted, 2u);
      CHECK_EQ(r.next_token, 5u);
      r = server::accept_sampled(p.data(), wrong, 2, V, V, s, {key, 0});
      CHECK_EQ(r.accepted, 0u);
      CHECK_EQ(r.next_token, 5u);
    }
    ++cases;
  }
  // Case 8: the repetition penalty (HF's rule): a seen id's positive logit is divided, a negative one multiplied; an id
  // listed twice is penalised once; 1.0 changes nothing; the penalty reaches filter_probs (seen ids and the tail) and
  // the acceptance rows (row i: the pending id and drafts 1..i).
  {
    std::vector<float> row = {2.0f, -2.0f, 0.5f, 3.0f};
    server::apply_repetition_penalty(row.data(), 4, {0, 1, 1, 9}, 2.0f);
    CHECK(row == (std::vector<float>{1.0f, -4.0f, 0.5f, 3.0f}));
    std::vector<float> same = row;
    server::apply_repetition_penalty(same.data(), 4, {0, 1, 2, 3}, 1.0f);
    CHECK(same == row);

    Sampling s;
    s.greedy = false;
    s.top_k = 1;
    s.temperature = 1.0f;
    const std::vector<float> logits = {1.0f, 5.0f, 4.0f};
    CHECK_EQ(server::filter_probs(logits.data(), 3, s).ids[0], 1u);   // no penalty: the leader
    s.repetition_penalty = 2.0f;
    CHECK_EQ(server::filter_probs(logits.data(), 3, s).ids[0], 1u);   // a penalty, nothing seen: the leader
    server::SeenIds seen;
    seen.add(1);
    s.penalise(seen);
    CHECK_EQ(server::filter_probs(logits.data(), 3, s).ids[0], 2u);   // 5 / 2 < 4
    server::Sampling t = s;
    t.seen = nullptr;
    const uint32_t tail[] = {1};
    CHECK_EQ(server::filter_probs(logits.data(), 3, t, tail).ids[0], 2u);   // the same through the tail
    s.repetition_penalty = 1.0f;
    CHECK_EQ(server::filter_probs(logits.data(), 3, s, tail).ids[0], 1u);   // penalty 1.0 ignores both
    // penalise(): a greedy request becomes top-k 1 on the host; a sampled one keeps its fields.
    Sampling g;
    server::SeenIds none;
    g.penalise(none);
    CHECK(!g.greedy && g.top_k == 1u && g.seen == &none);
    Sampling h;
    h.greedy = false;
    h.top_k = 40;
    h.penalise(none);
    CHECK(h.top_k == 40u);

    // Acceptance rows: row 0 follows x = 1, row 1 follows x = 1, d_1 = 2, row 2 (the bonus) the same plus d_2 = 0.
    // top-k 1, penalty 2 over logits (id 0..2) rows: leader 1 (5) vs 2 (4) -> 2 after x = 1; row 1: ids 1 and 2 seen,
    // leader 0 (6 vs 5 / 2, 4 / 2).
    const std::vector<float> rows = {1.0f, 5.0f, 4.0f,    //
                                     6.0f, 5.0f, 4.0f,    //
                                     1.0f, 5.0f, 4.0f};
    Sampling a;
    a.greedy = false;
    a.top_k = 1;
    a.repetition_penalty = 2.0f;
    const uint32_t history[] = {1, 2, 0};
    const uint32_t drafts[] = {2, 0};
    const Noise n{1, 0};
    server::AcceptResult r = server::accept_sampled(rows.data(), drafts, 2, 3, 3, a, n, history);
    CHECK_EQ(r.accepted, 2u);   // d_1 = 2 is row 0's penalised leader, d_2 = 0 row 1's
    CHECK_EQ(r.next_token, 1u);   // row 2 after x, d_1, d_2: ids 1, 2, 0 all penalised -> 2.5, 2, 0.5
    const uint32_t wrong[] = {1, 0};   // the unpenalised leader of row 0
    r = server::accept_sampled(rows.data(), wrong, 2, 3, 3, a, n, history);
    CHECK_EQ(r.accepted, 0u);
    CHECK_EQ(r.next_token, 2u);
    a.repetition_penalty = 1.0f;
    r = server::accept_sampled(rows.data(), wrong, 2, 3, 3, a, n, history);
    CHECK_EQ(r.accepted, 2u);   // penalty 1.0: the rows as given, the history unused
    ++cases;
  }
  // 8. The top-k: the k highest logits in descending order, equal logits by id - the one-pass form (small k) and the
  // partial sort (large k) against a full sort, on rows with many ties (logits on a coarse grid).
  {
    std::mt19937 g(5);
    std::uniform_int_distribution<int> grid(-40, 40);
    for (const uint32_t V : {248077u, 5000u, 64u}) {
      std::vector<float> row(V);
      for (float& x : row) x = 0.25f * float(grid(g));
      std::vector<uint32_t> ref(V);
      for (uint32_t i = 0; i < V; ++i) ref[i] = i;
      std::sort(ref.begin(), ref.end(),
                [&](uint32_t a, uint32_t b) { return row[a] > row[b] || (row[a] == row[b] && a < b); });
      for (const uint32_t k : {1u, 20u, 50u, 64u, 3000u}) {
        Sampling s;
        s.greedy = false;
        s.top_k = k;
        s.top_p = 1.0f;
        const server::FilteredProbs f = server::filter_probs(row.data(), V, s);
        const uint32_t kk = std::min(k, V);
        CHECK_EQ(f.ids.size(), size_t(kk));
        for (uint32_t i = 0; i < kk; ++i) CHECK_EQ(f.ids[i], ref[i]);
      }
    }
    ++cases;
  }
  // 9. The presence and frequency penalties: logit -= presence * (count > 0) + frequency * count over the generated ids
  // (SeenIds::add_output and the tail), the prompt's ids not counted; 0 / 0 changes nothing; a greedy request with one
  // becomes top-k 1; through filter_probs they come before temperature; a speculative row counts the ids before it
  // only, where a draft id repeats inside the run.
  {
    server::SeenIds seen;
    seen.add(3);   // a prompt id
    seen.add_output(0);
    seen.add_output(0);
    seen.add_output(1);
    CHECK_EQ(seen.output_count(0), 2u);
    CHECK_EQ(seen.output_count(3), 0u);
    CHECK(seen.contains(0) && seen.contains(3));
    const std::vector<float> row = {1.0f, 2.0f, 3.0f, 0.5f};
    std::vector<float> got = row;
    const uint32_t tail[] = {1, 2};   // id 1 now twice, id 2 once
    server::apply_additive_penalties(got.data(), 4, &seen, tail, 1.0f, 0.5f);
    CHECK(got == (std::vector<float>{-1.0f, 0.0f, 1.5f, 0.5f}));
    got = row;
    server::apply_additive_penalties(got.data(), 4, nullptr, tail, -1.0f, 0.0f);   // negative: a bonus
    CHECK(got == (std::vector<float>{1.0f, 3.0f, 4.0f, 0.5f}));
    got = row;
    server::apply_additive_penalties(got.data(), 4, &seen, tail, 0.0f, 0.0f);
    CHECK(got == row);

    Sampling s;
    s.greedy = false;
    s.top_k = 0;
    s.top_p = 1.0f;
    s.presence_penalty = 1.0f;
    s.frequency_penalty = 0.5f;
    s.seen = &seen;
    const server::FilteredProbs f = server::filter_probs(row.data(), 4, s, tail);
    const std::vector<float> want = {-1.0f, 0.0f, 1.5f, 0.5f};
    double z = 0;
    for (float x : want) z += std::exp(double(x));
    for (uint32_t id = 0; id < 4; ++id) CHECK(std::fabs(f.prob(id) - std::exp(double(want[id])) / z) < 1e-12);
    s.temperature = 0.5f;   // the penalty first, then the temperature
    double z2 = 0;
    for (float x : want) z2 += std::exp(double(x) / 0.5);
    CHECK(std::fabs(server::filter_probs(row.data(), 4, s, tail).prob(2) - std::exp(1.5 / 0.5) / z2) < 1e-12);

    Sampling g;
    g.frequency_penalty = 0.1f;
    CHECK(g.penalised());
    g.penalise(seen);
    CHECK(!g.greedy && g.top_k == 1u);

    // History {x = 1, d_1 = 2, d_2 = 2}: row 0 counts x, row 1 x and d_1, the bonus row all three (id 2 twice).
    // Frequency 1, top-k 1; the rows' ids 0..2.
    const std::vector<float> rows = {2.0f, 3.0f, 2.5f,    // after x: 2, 2, 2.5 -> 2
                                     2.0f, 3.0f, 3.8f,    // after x, d_1: 2, 2, 2.8 -> 2 (3.8 - 2 = 1.8 if d_2 counted)
                                     2.0f, 3.0f, 3.8f};   // after x, d_1, d_2: 2, 2, 1.8 -> 0
    Sampling a;
    a.greedy = false;
    a.top_k = 1;
    a.frequency_penalty = 1.0f;
    const uint32_t history[] = {1, 2, 2};
    const uint32_t drafts[] = {2, 2};
    const Noise n{3, 0};
    server::AcceptResult r = server::accept_sampled(rows.data(), drafts, 2, 3, 3, a, n, history);
    CHECK_EQ(r.accepted, 2u);
    CHECK_EQ(r.next_token, 0u);
    a.frequency_penalty = 0.0f;
    r = server::accept_sampled(rows.data(), drafts, 2, 3, 3, a, n, history);
    CHECK_EQ(r.accepted, 0u);   // no penalty: the history unused, row 0's leader is id 1 and d_1 = 2 is refused
    CHECK_EQ(r.next_token, 1u);
    ++cases;
  }
  // 10. min_p: after temperature, a candidate under min_p x the top's probability is dropped, the rest renormalised
  // before top-p; 0 drops nothing; the top candidate always stays.
  {
    const std::vector<float> row = {0.0f, -1.0f, -2.0f, -3.0f, -4.0f};   // p_i / p_0 = e^-i at T 1
    Sampling s;
    s.greedy = false;
    s.top_k = 0;
    s.top_p = 1.0f;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(5));
    s.min_p = 0.1f;   // e^-2 = 0.135 stays, e^-3 = 0.050 goes
    server::FilteredProbs f = server::filter_probs(row.data(), 5, s);
    CHECK_EQ(f.ids.size(), size_t(3));
    const double z = 1 + std::exp(-1.0) + std::exp(-2.0);
    CHECK(std::fabs(f.mass - 1.0) < 1e-12 && std::fabs(f.prob(1) - std::exp(-1.0) / z) < 1e-12 && f.prob(3) == 0.0);
    s.min_p = 0.14f;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(2));
    s.temperature = 0.5f;   // e^-2i: 0.135 and 0.018 -> two stay at min_p 0.1
    s.min_p = 0.1f;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(2));
    s.temperature = 1.0f;
    s.min_p = 1.0f;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(1));
    // top-p reads the renormalised set: p_0 is 0.632 of all five and 0.665 of the three kept
    s.min_p = 0.0f;
    s.top_p = 0.65f;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(2));
    s.min_p = 0.1f;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(1));
    // with top-k: min_p measures against the top candidate either way
    s.top_p = 1.0f;
    s.top_k = 2;
    CHECK_EQ(server::filter_probs(row.data(), 5, s).ids.size(), size_t(2));
    ++cases;
  }
  // 11. Exactness with the new filters: accept_sampled over rows filtered with presence 1.5 / frequency 0.3 / min_p 0.05
  // (and top-k, top-p, temperature), the request already holding generated ids, x = 3 a draft candidate so a draft
  // id repeats inside the run: the first token follows row 0 given {x}, the second - given d_1 kept - row 1 given
  // {x, d_1}, whatever d_1 was.
  {
    constexpr uint32_t V = 12, K = 2, C = 8;
    constexpr int kDraws = 1000000;
    constexpr uint32_t x = 3;
    server::SeenIds seen;
    seen.add(1);
    seen.add_output(5);
    seen.add_output(5);
    seen.add_output(1);
    Sampling s;
    s.greedy = false;
    s.temperature = 0.8f;
    s.top_k = 8;
    s.top_p = 0.95f;
    s.presence_penalty = 1.5f;
    s.frequency_penalty = 0.3f;
    s.min_p = 0.05f;
    s.seen = &seen;
    const std::vector<float> p = random_rows(K + 1, V, 61, 1.5f);
    std::vector<float> scores = random_rows(K, C, 67, 1.0f);
    server::SparseQ q[K];
    std::mt19937_64 rng(2030);
    for (uint32_t i = 0; i < K; ++i) {
      uint32_t cand[C];
      for (uint32_t c = 0; c < C; ++c) cand[c] = c;
      q[i] = server::dflash_q(cand, scores.data() + i * C, C, 1.0f);
    }
    std::vector<uint64_t> first(V, 0);
    std::vector<std::vector<uint64_t>> second(V, std::vector<uint64_t>(V, 0));
    uint32_t repeats = 0;
    for (int it = 0; it < kDraws; ++it) {
      uint32_t d[K];
      for (uint32_t i = 0; i < K; ++i) {
        std::discrete_distribution<uint32_t> dist(q[i].probs, q[i].probs + C);
        d[i] = q[i].ids[dist(rng)];
      }
      repeats += d[0] == x || d[1] == d[0];
      const uint32_t history[] = {x, d[0], d[1]};
      const server::AcceptResult r =
          server::accept_sampled(p.data(), d, K, V, V, s, Noise{2030u + uint64_t(it), 5}, history);
      ++first[r.accepted >= 1 ? d[0] : r.next_token];
      if (r.accepted >= 1) ++second[d[0]][r.accepted >= 2 ? d[1] : r.next_token];
    }
    CHECK(repeats > 0);
    const uint32_t one[] = {x};
    CHECK(chi2_pvalue(first, server::filter_probs(p.data(), V, s, one), "penalties: first token vs p_0 given x") >= 0.01);
    for (uint32_t d1 = 0; d1 < C; ++d1) {
      uint64_t n = 0;
      for (uint64_t c : second[d1]) n += c;
      if (n < 5000) continue;
      const uint32_t two[] = {x, d1};
      const std::string name = "penalties: second token | d_1 = " + std::to_string(d1) + " kept vs p_1 given x, d_1";
      CHECK(chi2_pvalue(second[d1], server::filter_probs(p.data() + V, V, s, two), name.c_str()) >= 0.01);
    }
    ++cases;
  }
  // 12. The same penalties through the other two paths: the plain step (draw over filter_probs with the pending id as
  // the tail) and the MTP round (sample_draft + accept_sampled, dense q rows), each first token and second token given
  // d_1 kept against the penalised filtered rows.
  {
    constexpr uint32_t V = 12, K = 2;
    constexpr int kDraws = 600000;
    constexpr uint32_t x = 3;
    server::SeenIds seen;
    seen.add_output(5);
    seen.add_output(5);
    seen.add_output(1);
    Sampling s;
    s.greedy = false;
    s.temperature = 0.8f;
    s.top_k = 8;
    s.top_p = 0.95f;
    s.presence_penalty = 1.5f;
    s.frequency_penalty = 0.3f;
    s.min_p = 0.05f;
    s.seen = &seen;
    const std::vector<float> p = random_rows(K + 1, V, 71, 1.5f);
    std::vector<float> q = random_rows(K, V, 73, 0.8f);
    for (size_t i = 0; i < q.size(); ++i) q[i] += p[i];
    const uint32_t one[] = {x};
    std::mt19937_64 rng(2031);
    std::vector<uint64_t> plain(V, 0), first(V, 0);
    std::vector<std::vector<uint64_t>> second(V, std::vector<uint64_t>(V, 0));
    for (int it = 0; it < kDraws; ++it) {
      const Noise n{2031u + uint64_t(it), 0};
      ++plain[server::draw(server::filter_probs(p.data(), V, s, one), Noise{n.key + kDraws, 0})];
      std::vector<uint32_t> hist{x};
      uint32_t d[K];
      for (uint32_t i = 0; i < K; ++i) {
        d[i] = server::sample_draft(q.data() + i * V, V, s, n.at(i), hist);
        hist.push_back(d[i]);
      }
      const server::AcceptResult r = server::accept_sampled(p.data(), d, K, V, V, s, n, hist);
      ++first[r.accepted >= 1 ? d[0] : r.next_token];
      if (r.accepted >= 1) ++second[d[0]][r.accepted >= 2 ? d[1] : r.next_token];
    }
    const server::FilteredProbs f0 = server::filter_probs(p.data(), V, s, one);
    CHECK(chi2_pvalue(plain, f0, "penalties: plain draw vs p_0 given x") >= 0.01);
    CHECK(chi2_pvalue(first, f0, "penalties: accept_sampled first token vs p_0 given x") >= 0.01);
    for (uint32_t d1 = 0; d1 < V; ++d1) {
      uint64_t n = 0;
      for (uint64_t c : second[d1]) n += c;
      if (n < 5000) continue;
      const uint32_t two[] = {x, d1};
      const std::string name = "penalties: accept_sampled second token | d_1 = " + std::to_string(d1);
      CHECK(chi2_pvalue(second[d1], server::filter_probs(p.data() + V, V, s, two), name.c_str()) >= 0.01);
    }
    ++cases;
  }
  // 13. The candidate rows: filter_top and the acceptances on them as on the whole rows.
  candidate_rows_case();
  ++cases;
  // 14. Inkling's: the raw rows ranked, the values capped on the host.
  capped_candidate_rows_case();
  ++cases;
  // 14b. The server's presence / frequency penalty on the candidates, where filter_top_penalised decides a row.
  penalised_candidate_rows_case();
  ++cases;
  // 15. The candidate count: top-k <= C routes to the candidates; Kolibri's 128 at its default sampling.
  kolibri_candidate_rows_case();
  ++cases;
  // 16. The tool-call exemption of the server's penalties (SeenIds::exempt_calls, presence_exempt / frequency_exempt):
  // the ids inside a block, its two markers included, are not counted for them, and a row whose history (the counted
  // ids, then the tail) ends inside a block gets none - the same rule for a plain step's row and a speculative row. A
  // penalty the request sends (not exempt) counts every generated id and applies inside a block too.
  {
    constexpr uint32_t kOpen = 5, kClose = 6;
    server::SeenIds seen;
    seen.exempt_calls(kOpen, kClose);
    seen.add(7);   // a prompt id
    for (uint32_t id : {0u, kOpen, 0u, 1u, kClose, 1u}) seen.add_output(id);
    CHECK_EQ(seen.output_count(0), 2u);   // every generated id, for a request's own penalty
    CHECK_EQ(seen.output_count(kOpen), 1u);
    CHECK(seen.outside_counts().at(0) == 1u && seen.outside_counts().at(1) == 1u);   // the 0 and 1 inside not counted
    CHECK(!seen.outside_counts().contains(kOpen) && !seen.outside_counts().contains(kClose));
    CHECK(!seen.call_state().in_call && seen.contains(kOpen) && seen.contains(7));
    const std::vector<float> row = {1.0f, 2.0f, 3.0f, 0.5f, 0.0f, 1.0f, 1.0f, 0.0f};
    std::vector<float> got = row;
    const uint32_t opened[] = {kOpen, 2};   // the row is inside a block: no server penalty at all
    server::apply_additive_penalties(got.data(), 8, &seen, opened, 1.5f, 0.0f, true, false);
    CHECK(got == row);
    got = row;
    const uint32_t closed[] = {kOpen, 2, kClose, 2};   // the 2 inside is not counted, the 2 after is
    server::apply_additive_penalties(got.data(), 8, &seen, closed, 1.5f, 0.0f, true, false);
    CHECK(got == (std::vector<float>{-0.5f, 0.5f, 1.5f, 0.5f, 0.0f, 1.0f, 1.0f, 0.0f}));
    got = row;
    const uint32_t frequency_tail[] = {2, kOpen, 2, kClose};
    server::apply_additive_penalties(got.data(), 8, &seen, frequency_tail, 0.0f, 1.0f, false, true);
    CHECK(got == (std::vector<float>{0.0f, 1.0f, 2.0f, 0.5f, 0.0f, 1.0f, 1.0f, 0.0f}));
    got = row;   // the request's own presence penalty: every generated id, markers too, inside a block as well
    server::apply_additive_penalties(got.data(), 8, &seen, opened, 1.5f, 0.0f);
    CHECK(got == (std::vector<float>{-0.5f, 0.5f, 1.5f, 0.5f, 0.0f, -0.5f, -0.5f, 0.0f}));
    got = row;   // the server's presence penalty beside the request's frequency penalty: only the latter inside a block
    server::apply_additive_penalties(got.data(), 8, &seen, opened, 1.5f, 1.0f, true, false);
    CHECK(got == (std::vector<float>{-1.0f, 0.0f, 2.0f, 0.5f, 0.0f, -1.0f, 0.0f, 0.0f}));
    seen.add_output(kOpen);   // the counted ids end inside a block: the row is not penalised until the tail closes it
    CHECK(seen.call_state().in_call);
    got = row;
    server::apply_additive_penalties(got.data(), 8, &seen, {}, 1.5f, 0.0f, true, false);
    CHECK(got == row);
    const uint32_t close_only[] = {kClose};
    server::apply_additive_penalties(got.data(), 8, &seen, close_only, 1.5f, 0.0f, true, false);
    CHECK(got == (std::vector<float>{-0.5f, 0.5f, 3.0f, 0.5f, 0.0f, 1.0f, 1.0f, 0.0f}));

    // Through filter_probs: inside a block the filtered row is the unpenalised one; without the markers (no
    // exempt_calls) the server's penalty applies everywhere.
    Sampling s;
    s.greedy = false;
    s.top_k = 0;
    s.top_p = 1.0f;
    s.presence_penalty = 1.5f;
    s.presence_exempt = true;
    s.seen = &seen;
    Sampling plain = s;
    plain.presence_penalty = 0.0f;
    plain.seen = nullptr;
    const uint32_t more[] = {0};
    const server::FilteredProbs inside = server::filter_probs(row.data(), 8, s, more);
    const server::FilteredProbs unpenalised = server::filter_probs(row.data(), 8, plain);
    CHECK(inside.ids == unpenalised.ids && inside.probs == unpenalised.probs);
    server::SeenIds counted;
    for (uint32_t id : {0u, kOpen}) counted.add_output(id);
    s.seen = &counted;
    CHECK(server::filter_probs(row.data(), 8, s, more).prob(0) < unpenalised.prob(0));
    ++cases;
  }
  // 17. Penalties that only lower logits (repetition too) on the candidates: the bound, the rows read whole where it
  // fails, the draws, the tree and the head's drafts.
  penalised_fallback_rows_case();
  whole_vocabulary_case();
  ++cases;
  // 18. Full-vocab (top_k == 0) two-stage cutoff fast path vs exact full-sort reference over realistic peaked
  // distributions, min_p, softcap, banned ids, presence penalty, and flat fallback distributions.
  {
    auto ref_filter = [](const float* raw, uint32_t V, const Sampling& s, std::span<const uint32_t> tail) {
      std::vector<float> l(raw, raw + V);
      if (s.banning())
        for (uint32_t id : *s.banned)
          if (id < V) l[id] = -std::numeric_limits<float>::infinity();
      if (s.penalised() && (s.seen || !tail.empty())) {
        if (s.repetition_penalty != 1.0f) {
          std::vector<uint32_t> ids;
          if (s.seen) ids = s.seen->distinct();
          ids.insert(ids.end(), tail.begin(), tail.end());
          server::apply_repetition_penalty(l.data(), V, ids, s.repetition_penalty);
        }
        server::apply_additive_penalties(l.data(), V, s.seen, tail, s.presence_penalty, s.frequency_penalty,
                                         s.presence_exempt, s.frequency_exempt);
      }
      std::vector<uint32_t> idx(V);
      for (uint32_t i = 0; i < V; ++i) idx[i] = i;
      std::sort(idx.begin(), idx.end(), [&](uint32_t a, uint32_t b) {
        return l[a] > l[b] || (l[a] == l[b] && a < b);
      });
      while (s.banning() && idx.size() > 1 && l[idx.back()] == -std::numeric_limits<float>::infinity()) idx.pop_back();
      const float T = s.temperature > 0.0f ? s.temperature : 1.0f;
      const bool shaped = s.softcap > 0.0f || s.logit_mult != 1.0f;
      auto shape = [&](float z) {
        const float x = z * s.logit_mult;
        return s.softcap > 0.0f ? s.softcap * std::tanh(x / s.softcap) : x;
      };
      const float top = shaped ? shape(l[idx[0]]) : l[idx[0]];
      std::vector<double> probs(idx.size());
      double sum = 0.0;
      for (size_t i = 0; i < idx.size(); ++i) {
        const float z = shaped ? shape(l[idx[i]]) : l[idx[i]];
        probs[i] = std::exp(double((z - top) / T));
        sum += probs[i];
      }
      for (double& p : probs) p /= sum;
      if (s.min_p > 0.0f) {
        const double floor = double(s.min_p) * probs[0];
        uint32_t keep = uint32_t(probs.size());
        while (keep > 1 && probs[keep - 1] < floor) --keep;
        if (keep < probs.size()) {
          probs.resize(keep);
          idx.resize(keep);
          double s2 = 0.0;
          for (double p : probs) s2 += p;
          for (double& p : probs) p /= s2;
        }
      }
      double cum = 0.0;
      uint32_t kept = uint32_t(probs.size());
      const double top_p = std::clamp(double(s.top_p), 0.0, 1.0);
      for (uint32_t i = 0; i < probs.size(); ++i) {
        cum += probs[i];
        if (cum >= top_p) { kept = i + 1; break; }
      }
      kept = std::max(kept, 1u);
      probs.resize(kept);
      idx.resize(kept);
      double mass = 0.0;
      for (double p : probs) mass += p;
      return server::FilteredProbs{std::move(idx), std::move(probs), mass};
    };

    auto check_same = [&](const server::FilteredProbs& got, const server::FilteredProbs& want) {
      CHECK(got.ids == want.ids);
      CHECK_EQ(got.probs.size(), want.probs.size());
      for (size_t i = 0; i < got.probs.size(); ++i) CHECK(std::fabs(got.probs[i] - want.probs[i]) < 1e-12);
      CHECK(std::fabs(got.mass - want.mass) < 1e-12);
      for (uint64_t k = 0; k < 20; ++k) CHECK_EQ(server::draw(got, {k + 100, 7}), server::draw(want, {k + 100, 7}));
    };

    // Peaked 262,144-vocab row matching Mistral 5 decode (top_k=0, top_p=0.95, T=0.7, presence_penalty=0.5).
    constexpr uint32_t V = 262144;
    std::mt19937 g(1337);
    std::normal_distribution<float> bg(-6.0f, 2.0f);
    std::vector<float> peaked(V);
    for (float& x : peaked) x = bg(g);
    for (uint32_t i = 0; i < 40; ++i) peaked[i * 5003u % V] = 14.0f - 0.35f * float(i);
    server::SeenIds seen;
    for (uint32_t i = 0; i < 10; ++i) seen.add_output(i * 5003u % V);
    const uint32_t tail[] = {0u, 5003u};
    const std::vector<uint32_t> banned{0u, 10006u};

    Sampling s;
    s.greedy = false;
    s.temperature = 0.7f;
    s.top_k = 0;
    s.top_p = 0.95f;
    s.presence_penalty = 0.5f;
    s.seen = &seen;
    check_same(server::filter_probs(peaked.data(), V, s, tail), ref_filter(peaked.data(), V, s, tail));

    // With min_p > 0 and banned ids.
    s.min_p = 0.05f;
    s.banned = &banned;
    check_same(server::filter_probs(peaked.data(), V, s, tail), ref_filter(peaked.data(), V, s, tail));

    // With softcap + logit_mult.
    s.min_p = 0.0f;
    s.banned = nullptr;
    s.softcap = 30.0f;
    s.logit_mult = 0.5f;
    check_same(server::filter_probs(peaked.data(), V, s, tail), ref_filter(peaked.data(), V, s, tail));

    // Flat distribution (forces fallback past hot_delta).
    std::vector<float> flat(2048, 0.0f);
    for (uint32_t i = 0; i < flat.size(); ++i) flat[i] = 0.001f * float(i % 17);
    Sampling sf;
    sf.greedy = false;
    sf.temperature = 1.0f;
    sf.top_k = 0;
    sf.top_p = 0.95f;
    check_same(server::filter_probs(flat.data(), uint32_t(flat.size()), sf),
               ref_filter(flat.data(), uint32_t(flat.size()), sf, {}));
    ++cases;
  }

  // 20. filter_top_p with top_k == 0 (Mistral 5 default server sampling: T=0.7, top_p=0.95, presence_penalty=0.5).
  {
    constexpr uint32_t V = 262144, C = 64;
    std::mt19937 g(2026);
    std::normal_distribution<float> bg(-6.0f, 2.0f);
    std::vector<float> peaked(V);
    for (float& x : peaked) x = bg(g);
    for (uint32_t i = 0; i < 32; ++i) peaked[i * 7919u % V] = 15.0f - 0.4f * float(i);
    std::vector<uint32_t> ord(V);
    std::iota(ord.begin(), ord.end(), 0u);
    std::partial_sort(ord.begin(), ord.begin() + C, ord.end(), [&](uint32_t a, uint32_t b) {
      return peaked[a] > peaked[b] || (peaked[a] == peaked[b] && a < b);
    });
    std::vector<uint32_t> cids(ord.begin(), ord.begin() + C);
    std::vector<float> cvals(C);
    for (uint32_t i = 0; i < C; ++i) cvals[i] = peaked[cids[i]];
    const server::TopRows top{cids.data(), cvals.data(), C, C};

    server::SeenIds seen;
    for (uint32_t i = 0; i < 8; ++i) seen.add_output(i * 7919u % V);
    const uint32_t tail[] = {0u, 7919u};

    Sampling s;
    s.greedy = false;
    s.temperature = 0.7f;
    s.top_k = 0;
    s.top_p = 0.95f;
    s.presence_penalty = 0.5f;
    s.seen = &seen;
    CHECK(!server::top_rows_usable(s, C));
    CHECK(server::top_rows_usable_p(s, C));
    const auto got = server::filter_top_p(top, 0, V, s, tail);
    CHECK(got.has_value());
    const auto want = server::filter_probs(peaked.data(), V, s, tail);
    CHECK(got->ids == want.ids);
    for (uint64_t k = 0; k < 40; ++k) CHECK_EQ(server::draw(*got, {k + 500, 11}), server::draw(want, {k + 500, 11}));

    // Flat row: certain_cut cannot rule out the tail, so filter_top_p must return nullopt for exact fallback.
    std::vector<uint32_t> fids(C);
    std::vector<float> fvals(C, 0.0f);
    std::iota(fids.begin(), fids.end(), 0u);
    const server::TopRows ftop{fids.data(), fvals.data(), C, C};
    Sampling sf;
    sf.greedy = false;
    sf.temperature = 1.0f;
    sf.top_k = 0;
    sf.top_p = 0.95f;
    CHECK(!server::filter_top_p(ftop, 0, V, sf, {}).has_value());
    CHECK(!server::filter_top_p(ftop, 0, V, sf, {}, double(V)).has_value());

    // Realistic prose row where top - bound < 10.8 (certain_cut fails because worst-case assumes all 262k
    // unseen tokens sit at bound=7.0), while the real background is -2.0 so exact_total_sum decides
    // cleanly inside top-64 and matches filter_probs identically.
    std::vector<float> prose(V, -2.0f);
    for (uint32_t i = 0; i < 16; ++i) prose[i * 1000u] = 15.0f - 0.35f * float(i);
    for (uint32_t i = 16; i < C; ++i) prose[i * 1000u] = 9.0f - 0.04f * float(i - 16);
    std::vector<uint32_t> pids(C);
    std::vector<float> pvals(C);
    for (uint32_t i = 0; i < C; ++i) {
      pids[i] = i * 1000u;
      pvals[i] = prose[pids[i]];
    }
    const server::TopRows ptop{pids.data(), pvals.data(), C, C};
    Sampling sp;
    sp.greedy = false;
    sp.temperature = 0.7f;
    sp.top_k = 0;
    sp.top_p = 0.95f;
    CHECK(!server::filter_top_p(ptop, 0, V, sp, {}).has_value());   // worst-case bound cannot decide
    double exact_sum = 0.0;
    for (float v : prose) exact_sum += std::exp(double((v - pvals[0]) / sp.temperature));
    const auto pgot = server::filter_top_p(ptop, 0, V, sp, {}, exact_sum);
    CHECK(pgot.has_value());
    const auto pwant = server::filter_probs(prose.data(), V, sp, {});
    CHECK(pgot->ids == pwant.ids);
    for (uint64_t k = 0; k < 40; ++k) CHECK_EQ(server::draw(*pgot, {k + 700, 17}), server::draw(pwant, {k + 700, 17}));

    // Same prose row with default b70-serve presence_penalty = 0.50 (monotonic penalty): exact_total_sum
    // still bounds the unseen tail tightly enough to decide inside top-64 and match filter_probs identically.
    server::SeenIds pseen;
    for (uint32_t i = 0; i < 6; ++i) pseen.add_output(i * 1000u);
    pseen.add_output(12345u);   // also penalise an unseen token
    Sampling spp = sp;
    spp.presence_penalty = 0.5f;
    spp.frequency_penalty = 0.1f;
    spp.seen = &pseen;
    const uint32_t ptail[] = {0u, 2000u};
    CHECK(!server::filter_top_p(ptop, 0, V, spp, ptail).has_value());
    const auto ppgot = server::filter_top_p(ptop, 0, V, spp, ptail, exact_sum);
    CHECK(ppgot.has_value());
    const auto ppwant = server::filter_probs(prose.data(), V, spp, ptail);
    CHECK(ppgot->ids == ppwant.ids);
    for (uint64_t k = 0; k < 40; ++k) CHECK_EQ(server::draw(*ppgot, {k + 800, 19}), server::draw(ppwant, {k + 800, 19}));

    // Heavy-tail row where >5% of mass truly lives outside top-64: exact_total_sum must still fall back.
    std::vector<float> heavy(V, -5.0f);
    for (uint32_t i = 0; i < 16; ++i) heavy[i * 1000u] = 4.0f - 0.35f * float(i);
    for (uint32_t i = 16; i < C; ++i) heavy[i * 1000u] = -2.0f - 0.05f * float(i - 16);
    std::vector<float> hvals(C);
    for (uint32_t i = 0; i < C; ++i) hvals[i] = heavy[pids[i]];
    const server::TopRows htop{pids.data(), hvals.data(), C, C};
    double heavy_sum = 0.0;
    for (float v : heavy) heavy_sum += std::exp(double((v - hvals[0]) / sp.temperature));
    CHECK(!server::filter_top_p(htop, 0, V, sp, {}, heavy_sum).has_value());
    ++cases;
  }
  std::printf("spec_accept_test: %d/20 cases passed\n", cases);
  return cases == 20 ? 0 : 1;
}
