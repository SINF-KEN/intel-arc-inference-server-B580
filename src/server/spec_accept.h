#pragma once
// the speculative acceptance rule, on the host.
// Pure functions over logits rows: no device, no Engine, unit-tested by
// tests/server/spec_accept_test.cc.
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <vector>

#include "server/deps.h"

namespace server {

// The filter the host sampler applies, shared by
// `sample()` (src/cli/serve_adapters.h) and the acceptance rule so that p and q
// are filtered exactly as a plain sampled step filters its row:
//
// - top-k: the k highest-logit ids among the first `vocab_used` (k = min(top_k, vocab_used); top_k == 0 means no
//   cap), in descending logit order, equal logits by id (a small k in one pass, else `std::partial_sort`). Ids >=
//   vocab_used are never candidates -- that is the vocabulary mask.
// - softmax over exactly those k, at `temperature` (<= 0 treated as 1.0) - of the model's transformed
//   logits when Sampling::logit_mult / softcap say so (e.g.
//   20 tanh(z x 0.196... / 20), fp32, on the k candidates; monotone, so the raw order is kept).
// - top-p: walk the k in probability order, cut after the first prefix whose
//   cumulative mass >= top_p; at least one candidate is always kept.
//
// `probs` are the softmax over the top-k, truncated at the top-p cut and NOT
// renormalised -- the weights `draw()` reads; `mass` is their sum. The filtered distribution is probs[i] / mass on ids[i]
// (ids in descending logit order).
struct FilteredProbs {
  std::vector<uint32_t> ids;
  std::vector<double> probs;
  double mass = 0.0;
  // the top-k was not held whole (filter_top_penalised): probs and mass are the full top-k's times one common factor,
  // which neither draw() nor prob() sees beyond a double's rounding
  bool scaled = false;
  // Probability of `id` under the filtered, renormalised distribution; 0 when
  // the filter dropped it.
  double prob(uint32_t id) const;
};
//
// With Sampling::repetition_penalty != 1, presence_penalty or frequency_penalty != 0 the penalties (apply_repetition_penalty,
// then apply_additive_penalties below) go onto a copy of the row first, over `s.seen` and `tail` - the ids consumed
// after the ones `s.seen` holds, i.e. the pending id and the drafts before this row in a speculative iteration. No
// penalty: the row as given, nothing copied. Sampling::banned ids go to -inf on the same copy, before the penalties.
// With Sampling::grammar the ids it refuses after `tail` are never candidates (the top-k is the best k it allows).
// Sampling::min_p then drops the candidates under min_p x the top
// probability, after temperature and before top-p (vLLM's order).
FilteredProbs filter_probs(const float* logits, uint32_t vocab_used, const Sampling& s,
                           std::span<const uint32_t> tail = {});

// A verify row's top candidates read back instead of the whole row (the device's df_candidate top C a row, both
// halves' under tp): row i's `c` ids and their logits at ids[i * c], logits[i * c], in any order, holding the row's
// `cover` best ids below vocab_used by filter_probs' order (larger logit, equal logits by id) - entries at or above
// vocab_used (the kernel's empty places) are skipped.
struct TopRows {
  const uint32_t* ids;
  const float* logits;
  uint32_t c, cover;
};
// Whether the filtered p of a row is exactly filter_probs' from its `cover` best ids: top-k set and at most `cover`,
// no penalty (one can demote a leader and bring in an id from past the candidates), no banned ids and no grammar. Temperature,
// min_p, top-p and the logit transform read the top-k only.
bool top_rows_exact(const Sampling& s, uint32_t cover);
// Whether a sampled request's rows are read as candidates: top_rows_exact, or penalties that only lower logits
// (presence and frequency >= 0, repetition >= 1), banned ids and header rules, with the top-k set and at most `cover`.
// There a row is decided on its candidates where filter_top_penalised says so, and that row alone is read whole where
// it does not. A penalty that can raise a logit (a negative one, repetition below 1): the whole rows.
bool top_rows_usable(const Sampling& s, uint32_t cover);
// Extended usability check that also accepts top_k == 0 when top_p < 1.0 or min_p > 0.0 (and penalties
// only lower logits): filter_top_p decides the row from the candidates whenever top_p's cut is certain
// against the worst-case tail bound, returning std::nullopt to fall back to the whole row otherwise.
bool top_rows_usable_p(const Sampling& s, uint32_t cover);
// filter_probs over row i of the candidate rows with the request's penalties over `tail` (filter_probs' tail), put on
// the candidates by the same fp32 operations (filter_top with a tail): the same ids, probabilities and mass as
// filter_probs over the penalised whole row wherever the row's top-k penalised candidates all sit above its cover-th
// best raw logit - an id past the candidates has a raw logit at most that and a penalty only lowers it (strictly
// above: an equal logit with a lower id would sort first). With a grammar (Sampling::grammar) or banned ids the
// candidates refused after `tail` are dropped first, and the bound must hold for top-k of the ones it allows - or the candidates hold every
// id it allows (fewer than top-k: those). Fewer than top-k above the bound still decide the row where top-p cuts among
// them however much the ids at or below the bound weigh: the same ids, FilteredProbs::scaled. (Constrained decoding
// lives there: the grammar refuses most of the 64 candidates, the top id holds nearly all of the mass.) std::nullopt
// where none holds: the whole row decides. top_rows_usable must hold.
std::optional<FilteredProbs> filter_top_penalised(const TopRows& p, uint32_t i, uint32_t vocab_used,
                                                  const Sampling& s, std::span<const uint32_t> tail);
// Like filter_top_penalised, additionally handling top_k == 0 when top_rows_usable_p holds.
// When `exact_total_sum > 0` provides the full-vocab sum_{i<vocab_used} exp((z_i - top)/T)
// (unpenalised, unshaped, unbanned), uses the exact softmax denominator instead of the worst-case
// missing * exp((bound - top)/T) tail bound so top_p cuts inside the top-C never fall back to full D2H.
std::optional<FilteredProbs> filter_top_p(const TopRows& p, uint32_t i, uint32_t vocab_used,
                                          const Sampling& s, std::span<const uint32_t> tail,
                                          double exact_total_sum = 0.0);
// Row i of the rows the candidates stand for, whole on the host ([vocab] logits): a row filter_top_penalised cannot
// decide.
using WholeRow = std::function_ref<const float*(uint32_t i)>;
// filter_probs over one row's `c` candidates: the same ids, probabilities and mass as filter_probs over the whole row,
// bit for bit, whenever top_rows_exact holds for the candidates' cover (the top-k chosen by the same order, the same
// fp32 logits into the same softmax), or the request's penalties over s.seen and `tail` where filter_top_penalised's
// bound holds (the same operations on the candidates' logits). Throws std::logic_error when fewer than top-k candidates
// are below vocab_used.
FilteredProbs filter_top(const uint32_t* ids, const float* logits, uint32_t c, uint32_t vocab_used, const Sampling& s,
                         std::span<const uint32_t> tail = {});

// Hugging Face's repetition penalty (logits_process.py, RepetitionPenaltyLogitsProcessor) on the host
// logits row, applied BEFORE filter_probs - before temperature, top-k and top-p, HF's order, so the penalty can demote a
// leader out of the top-k: each listed id's logit l becomes `l < 0 ? l * penalty : l / penalty`. The ids are gathered
// first and scattered after, as HF does, so an id listed twice is penalised once. Ids at or above `vocab_used` are
// ignored. A penalty of 1.0 returns without touching the row.
void apply_repetition_penalty(float* logits, uint32_t vocab_used, const std::vector<uint32_t>& ids, float penalty);

// OpenAI's presence and frequency penalties on the host logits row: logit[t] -= presence * (count[t] > 0) + frequency *
// count[t], count[t] being the occurrences of t among the generated ids `seen` counted (SeenIds::add_output) and `tail`
// (generated ids not yet added). The prompt is not counted. Ids at or above `vocab_used` are ignored; both 0 returns
// without touching the row. An exempt penalty (`presence_exempt` / `frequency_exempt`: the server's, with
// SeenIds::exempt_calls) counts the ids outside a tool-call block only (the markers not counted) and is not applied to
// a row whose history (`seen`, then `tail`) ends inside a block; a penalty that is not exempt counts every generated id.
void apply_additive_penalties(float* logits, uint32_t vocab_used, const SeenIds* seen, std::span<const uint32_t> tail,
                              float presence, float frequency, bool presence_exempt = false,
                              bool frequency_exempt = false);

// --- keyed sampling: the draw at a position --------------
//
// A sampled id is the Gumbel-argmax over its filtered row: the kept id with the largest log p(id) + g(id),
// g = -log(-log1p(-u)), u = noise_uniform(key, row position + kNoiseSalt, id) - df_select.cl's murmur3 keying, so the
// same (key, position, id) always draws the same uniform. The id is distributed as the filtered p, and it is a
// function of the request's key, the row's position and the row alone: the same whatever else runs beside the request,
// however many drafts a round verified, with speculative decoding on or off. A row's position is the position of the
// id whose logits it holds (a verify of pending x at n: row i at n + i; the prompt's last row at its length - 1).
struct Noise {
  uint64_t key = 0;   // the request's (noise_key)
  uint32_t pos = 0;   // the position of the row drawn from
  Noise at(uint32_t i) const { return {key, pos + i}; }
};
// df_select.cl's SALT: the walk keys its draft j at the anchor's position + j + kNoiseSalt, the same noise as verify
// row j's, so a draft whose row is close to the target's lands on the id the target draws.
inline constexpr uint32_t kNoiseSalt = 1u << 30;
// df_select.cl's murmur3_uniform: a uniform in (0, 1) from the key's two halves, the salted position and the id.
float noise_uniform(uint64_t key, uint32_t salted_pos, uint32_t id);
// The request's key: its seed, or a random one when it gave none.
uint64_t noise_key(const Sampling& s);

// The draw from a filtered row at `n` (its position).
uint32_t draw(const FilteredProbs& f, Noise n);
// The draw from row i of the candidate rows, at n.at(i): the id draw(filter_probs(row)) gives over the whole row
// (top_rows_exact must hold; filter_top throws otherwise).
uint32_t draw(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n);
// ... under top_rows_usable: row i's penalty over `tail`, the row read whole through `whole` where its candidates
// cannot decide it - the id draw(filter_probs(row, tail)) gives.
uint32_t draw(const TopRows& p, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n,
              std::span<const uint32_t> tail, WholeRow whole);

// j drafts kept, then one id from p (the target's draw at the first draft it did not keep, or past the last). The
// iteration emits the pending id, d_1 .. d_j, and `next_token` becomes the pending id.
struct AcceptResult {
  uint32_t accepted;
  uint32_t next_token;
};

// Greedy: accept d_i while d_i == argmax p_{i-1}; next_token = argmax p_j.
AcceptResult accept_greedy(const uint32_t* verify_argmax, const uint32_t* drafts, uint32_t k);

// Sampled: accept d_i while d_i is the target's own draw from row i - 1 (draw at n.at(i - 1)); next_token = the draw
// from row j. The output is the ids the plain steps draw at the same positions whatever the drafts were (and however
// they were proposed: the drafter's walk, the MTP head, prompt lookup), so it is distributed as the filtered p.
// `n`: row 0's position (the pending id's).
AcceptResult accept_sampled(const float* p_rows /*[k+1][row_stride]*/, const uint32_t* drafts, uint32_t k,
                            uint32_t vocab_used, size_t row_stride, const Sampling& s, Noise n,
                            std::span<const uint32_t> history = {});
// accept_sampled on the candidate rows: the same result as over the whole rows (top_rows_exact must hold; throws
// std::logic_error otherwise).
AcceptResult accept_sampled(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            const Sampling& s, Noise n);
// ... under top_rows_usable: row i's penalty over history[0 .. i] (the whole rows' form below), a row its candidates
// cannot decide read whole through `whole` (that row only) - the same result as over the whole rows.
AcceptResult accept_sampled(const TopRows& p, const uint32_t* drafts, uint32_t k, uint32_t vocab_used,
                            const Sampling& s, Noise n, std::span<const uint32_t> history, WholeRow whole);

// With a penalty, `history` is {x, d_1 .. d_k} (the pending id, then the drafts): row i's penalty covers
// s.seen and history[0 .. i], the ids consumed before the row's own - what a plain step at that position would use.
// Empty history (no penalty): rows are filtered as they are.

// A draft from the head's row q_i at its row's position (n: draft i's, the verify row it is checked against), filtered
// like p (`tail`: the pending id and the drafts before it): the head's own Gumbel-argmax over the target's noise.
uint32_t sample_draft(const float* q_row, uint32_t vocab_used, const Sampling& s, Noise n,
                      std::span<const uint32_t> tail = {});
// The same draw from row i of the head's candidate rows, at n.at(i) (top_rows_exact must hold).
uint32_t sample_draft(const TopRows& q, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n);
// ... under top_rows_usable: the penalty over `tail`, the head's row read whole through `whole` where its candidates
// cannot decide it.
uint32_t sample_draft(const TopRows& q, uint32_t i, uint32_t vocab_used, const Sampling& s, Noise n,
                      std::span<const uint32_t> tail, WholeRow whole);

// --- the DFlash drafter's sparse q --------------
//
// The drafter's walk (df_select.cl) samples draft row j by Gumbel-argmax of scores[j][c] / T over the row's 16
// candidates, i.e. from q_j = softmax(scores[j] / T) on cand[j] and q_j = 0 on every other id. SparseQ is that row;
// a candidate whose score is -inf or NaN has q = 0 (the walk never picks it). The acceptance never reads it (the
// target's draw decides); the round's draft count does (a draft's probability, server::dflash_stop and the
// confidence cut).
struct SparseQ {
  static constexpr uint32_t kMax = 16;
  uint32_t n = 0;
  uint32_t ids[kMax] = {};
  double probs[kMax] = {};
  double prob(uint32_t id) const;   // q(id): 0 off the candidates
};
SparseQ dflash_q(const uint32_t* cand, const float* scores, uint32_t n, float temperature);
// DSpine's row: its walk draws from softmax(score / rms / T) (df_select.cl DSPINE; rms the row's, DFlashDraftOut::
// pair_rms - the raw row's scores are ~rms times its logits), so q is dflash_q over score / rms.
SparseQ dflash_q(const uint32_t* cand, const float* scores, float rms, uint32_t n, float temperature);
// The temperature the drafter's walk samples at for a sampled request: filter_probs' (T <= 0 is 1.0), so q's
// sharpness follows the request's p.
float dflash_temperature(const Sampling& s);

// --- a draft tree (DSpine's best-first tree, runtime/draft_tree.h) --------------
//
// accept_sampled down a tree: rows [0, rows) of the verify, row 0 the anchor, row r's node `id[r]` a child of row
// parent[r] < r. At a row of depth d the target draws at n.at(d); the child holding that id (the first in row order) is
// taken, else the walk ends with that id as the next token. Returns the accepted path's rows (path[0] = 0) and the next
// token: the ids the plain steps draw at the same positions.
struct TreeAcceptResult {
  std::vector<uint8_t> path;
  uint32_t next_token;
};
// With a penalty, `x` is the pending id: row r's penalty covers s.seen, x and the ids on its path (its own last) - a
// plain step's at that node. Without one the rows are filtered as they are.
TreeAcceptResult accept_sampled_tree(const float* p_rows /*[rows][row_stride]*/, uint32_t rows, const uint8_t* parent,
                                     const uint32_t* id, uint32_t vocab_used, size_t row_stride, const Sampling& s,
                                     Noise n, uint32_t x);
TreeAcceptResult accept_sampled_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                     uint32_t vocab_used, const Sampling& s, Noise n);
// ... under top_rows_usable: row r's penalty as the whole rows' form puts it (x, then its path), a row its candidates
// cannot decide read whole through `whole`.
TreeAcceptResult accept_sampled_tree(const TopRows& p, uint32_t rows, const uint8_t* parent, const uint32_t* id,
                                     uint32_t vocab_used, const Sampling& s, Noise n, uint32_t x, WholeRow whole);

}  // namespace server
