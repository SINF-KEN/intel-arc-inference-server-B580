#pragma once
// Inkling 2 Mini behind b70-serve - runtime::inkling2::Engine as a server::EngineIface. b70-serve
// instantiates it over the engine (one card; `replica` one a card); it is a template so a test can run it over another
// engine with the same calls. This header names no Level Zero type.
//
// What it forwards:
//   - set_media: the request's images, rows the engine's prompt passes copy over the image tokens' embeddings;
//   - prefill / step / reset / pos / max_len: the engine's prefill (4096-row chunks, the planned width) and its
//     one-row verify + commit. Greedy is the device argmax over the live vocabulary (200058 ids: the head's six
//     padding rows are never ranked); sampled reads the step's logits row (the release's softcap applied, as
//     read_logits returns it) and draws on the host (server::filter_probs), the drawn id the next one fed;
//   - the first id after a prefill or ingest is settled from the prompt's last logits row: kept (greedy) or drawn
//     (sampled), once a request, by whichever call reads it first - pending_id() too;
//   - the DSpark drafter (`spec_k` > 0, the checkpoint's mtp.safetensors): step_many proposes K drafts from the
//     pending id (Engine::propose, greedy over the drafter's Markov head), verifies them at K + 1 rows and keeps the
//     longest agreeing prefix (greedy) or, sampled, the target's own draws at the rows (server::accept_sampled: the ids
//     the plain steps draw there). The commit is deferred to the next call that touches the engine, so
//     truncate_to may keep fewer;
//   - the DFlash 2 drafter (`--spec dflash`): the same round over its draft pass, with two differences. Of the K
//     drafts the window asked for, the round verifies the count with the most expected ids per cost (server::dflash_stop,
//     a count priced at the cheapest verify of at least its rows): draft j's odds of
//     being kept are its selector probability (softmax of its 16 scores at the walk's temperature, T 1 for greedy)
//     calibrated at its position by the drafts verified so far (server::DraftCalib, one per engine), their running
//     product the odds the first j are all kept, the cost the model's round costs at the position (set_live_costs:
//     server::LiveCost, the table by depth) - so an unsure stretch costs fewer verify rows where rows are dear, and
//     few are cut where they are cheap (drafted()
//     says how many were verified).
//     A sampled request's walk draws its drafts from that softmax with the request's key (the target's noise at the
//     same rows) and keeps them by server::accept_sampled: the plain steps' ids whatever the drafter proposes;
//   - prompt lookup inside it (dflash_window(): the drafter's window): step_drafts_or_many verifies the
//     matcher's drafts through the same verify rows (up to 7: Inkling's verify lists hold 8 rows, so no wide lookup
//     verify), the drafter's draft pass skipped - its context projection runs on every commit, whoever proposed;
//   - the prefix cache: the engine's snapshot calls (Engine::state_bytes ... load_kv), keyed by Inkling's own
//     root (kInkling2StoreKey, the int8 cache another key) and the drafter; head image: the prompt's last
//     logits row and its first id, so a whole repeated prompt is restored with nothing to prefill.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <memory>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/round_times.h"
#include "common/round_parts.h"
#include "runtime/dflash/dflash_control.h"   // DFlashDraftOut: a plain struct
#include "runtime/prefill_chunks.h"   // kRestoreGrid (header-only)
#include "server/adaptive_k.h"
#include "server/deps.h"
#include "server/dflash2_calib_seed.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace cli::inkling2 {

// The prefix cache's root for Inkling (PrefixCache's kv_form): "INKLING\0", the int8 cache "INKLING\1". Qwen3.8
// keeps 0 / 1 and Kolibri "KOLIBRI\0", so no chain crosses models or KV forms.
inline constexpr uint64_t kInkling2StoreKey = 0x494E4B4C494E4700ull;
// The DFlash 2 drafter's repositories, in b70-serve's --spec auto order: our packed int4 export (L2) when it
// is downloaded, else the bf16 release (its linears int8 at load).
inline constexpr const char* kDflashInt4Repo = "urakozz/Inkling-2-Mini-DFlash2-W4A16-g64-AutoRound";
inline constexpr const char* kDflashRepo = "incoai/Inkling-2-Mini-DFlash2";

template <class Engine>
struct Inkling2EngineAdapterT : server::EngineIface {
  static constexpr uint32_t kMaxK = 7;   // the verify lists' 8 rows - 1
  // `vocab_used`: the tokenizer's id count (200058 = the head's live rows). `spec_k`: the deepest DSpark K
  // (--spec-max, 1..7; 0 = the drafter off); `chunk` the prefill's planned chunk width; `lookup`: prompt lookup inside
  // the drafter (dflash_window()).
  Inkling2EngineAdapterT(Engine& engine, uint32_t vocab_used, uint32_t chunk, uint32_t spec_k, bool lookup)
      : eng(engine), vocab_used_(vocab_used), chunk_(chunk), host_logits_(vocab_used),
        spec_logits_(size_t(kMaxK + 1) * vocab_used), k_(spec_k), lookup_(lookup) {
    if (k_ > kMaxK) throw std::runtime_error("--spec-max " + std::to_string(k_) + ": Inkling's drafter verifies 1..7");
    if (k_ > 0 && !eng.drafter()) throw std::runtime_error("Inkling's drafter is not loaded (mtp.safetensors)");
  }

  // The round costs the DFlash 2 round's stop reads (server::LiveCost: the model's table); none: every draft the
  // window asked for is verified.
  void set_live_costs(server::LiveCost* live) { live_ = live; }

  // POST /v1/control/reconfigure: the drafter on (K) or off (0) between requests; lookup only beside it.
  void set_spec(uint32_t k, bool lookup) {
    if (k > kMaxK || (k > 0 && !eng.drafter())) throw std::runtime_error("Inkling's drafter: K is 0..7, loaded at start");
    flush_commit();
    k_ = k;
    lookup_ = lookup && k > 0;
  }

  void reset() override {
    pending_ = false;
    eng.reset();
    fresh_ = false;
    masked_ = nullptr;
  }

  // The request's images (the engine's set_media: rows over the image tokens' embeddings; reset() keeps them).
  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  void prefill(const std::vector<uint32_t>& ids) override {
    prefill_begin();
    if constexpr (requires { eng.chunk_rows(ids.size()); })   // tp: the prompt's chunk up to the planned width
      prefill_end(eng.prefill(ids, std::min(chunk_, eng.chunk_rows(ids.size()))));
    else
      prefill_end(eng.prefill(ids, chunk_));
  }
  // prefill()'s bookkeeping around the engine's prompt pass, apart: cli::SlotsEngine runs several requests' chunks as
  // one pass (Engine::prefill_runs) between them; `first` the head's id.
  void prefill_begin() {
    report();
    flush_commit();
    key_set_ = false;
    masked_ = nullptr;
  }
  void prefill_end(uint32_t first) {
    next_ = first;
    fresh_ = true;
    head_host_ = false;
    row_ = Row::Prompt;
    gen_start_ = std::chrono::steady_clock::now();
  }

  uint32_t step(const server::Sampling& sampling) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t id = next_;
    row_ = Row::Settled;
    if (sampling.greedy && !masked_) {
      next_ = eng.append(id);   // the greedy plain step (its candidate head), committed in the same submission
    } else if (sampling.greedy) {   // a masked request: the full head, its row read before the commit ends it
      next_ = unbanned(eng.verify({&id, 1})[0], 0);
      eng.commit(1);
    } else {
      eng.verify({&id, 1});
      const uint32_t at = eng.position();   // the verified row's: id's position
      if (const auto top = read_top(sampling, 1, 0)) {   // the row as candidates where the filter allows
        seed_key(sampling);
        const auto whole = [&](uint32_t) {
          eng.read_logits(0, host_logits_);
          return static_cast<const float*>(host_logits_.data());
        };
        next_ = server::draw(*top, 0, vocab_used_, sampling, noise(at), {&id, 1}, whole);
      } else {
        eng.read_logits(0, host_logits_);
        next_ = draw(sampling, host_logits_.data(), at, {&id, 1});
      }
      eng.commit(1);
    }
    ++gen_tokens_;
    return id;
  }

  uint32_t max_len() override { return eng.max_len(); }
  bool state_lost() override {
    if constexpr (requires { eng.state_lost(0u); }) return eng.state_lost(0);   // the two-card engines, one request
    else return false;
  }
  uint32_t pos() override { return pending_ ? pending_pos_ + pending_j_ + 1 : eng.position(); }
  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (pending_) return pending_next_;
    settle_first(sampling);
    return next_;
  }

  // --- the DSpark drafter ----------------------------------------------------------------------------------------
  uint32_t mtp_k() override { return k_; }

  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t n = eng.position();
    uint32_t k = std::min({k_req, k_, room()});
    verified_ = k;
    if (k == 0) {
      ++iters_at_k_[0];
      return {step(sampling)};
    }
    if (!eng.dflash()) {
      ++iters_at_k_[k];
      rt_.begin();
      const auto proposed = eng.propose(next_, k);
      rt_.drafted();
      return verify_run(sampling, n, std::vector<uint32_t>(proposed.begin(), proposed.end()));
    }
    float T = 0.f;
    uint64_t seed = 0;
    if (!sampling.greedy) {   // the walk's noise: the request's key (verify_run's draws at the same rows)
      seed_key(sampling);
      T = server::dflash_temperature(sampling);
      seed = key_;
    }
    rt_.begin();
    const auto proposed = eng.propose(next_, k, T, seed);
    const runtime::dflash::DFlashDraftOut& o = eng.draft_out();
    float p[kMaxK];
    for (uint32_t j = 0; j < k; ++j)
      p[j] = float(server::dflash_q(o.cand[j], o.scores[j], runtime::dflash::DFlashDraftOut::kTopK, T > 0.f ? T : 1.f)
                       .prob(proposed[j]));
    if (live_) k = server::dflash_stop(calib_, live_->at(n), p, k);   // the best K <= k
    verified_ = k;
    ++iters_at_k_[k];
    rt_.drafted();
    auto out = verify_run(sampling, n, std::vector<uint32_t>(proposed.begin(), proposed.begin() + k));
    const uint32_t kept = uint32_t(out.size() - 1);
    for (uint32_t j = 0; j < k && j <= kept; ++j) calib_.observe(j, p[j], j < kept);   // up to the first rejection
    return out;
  }
  uint32_t drafted(uint32_t k) override { return std::min(k, verified_); }

  void truncate_to(uint32_t p) override {
    if (!pending_) {
      if (p == eng.position()) return;
      throw std::logic_error("Inkling2EngineAdapter::truncate_to: no speculative run to shorten");
    }
    if (p < pending_pos_ + 1 || p > pending_pos_ + pending_j_ + 1)
      throw std::logic_error("Inkling2EngineAdapter::truncate_to: pos " + std::to_string(p) + " is outside the last run");
    const uint32_t m = p - pending_pos_ - 1;
    gen_tokens_ -= pending_j_ - m;
    pending_ = false;
    next_ = m < pending_j_ ? unbanned(pending_drafts_[m], m) : unbanned(pending_next_, pending_j_);
    eng.commit(m + 1);
    row_ = Row::Settled;
  }

  bool has_pending() const { return pending_; }   // a run's commit is deferred
  void flush_commit() {
    if (!pending_) return;
    const common::RoundCommit commit_part;
    pending_ = false;
    next_ = unbanned(pending_next_, pending_j_);
    eng.commit(pending_j_ + 1);
    row_ = Row::Settled;
  }

  // EngineIface::redraw_banned: the pending id - a deferred run's next id (verify row pending_j_), else the prompt's -
  // redrawn from its own logits row with the mask when banned. The engine reads a verify's rows only until their
  // commit, so from the first call on the request's mask is kept and a step's, truncate_to's or a commit's id is
  // redrawn before the commit (unbanned); its greedy steps run the full head (the candidate head writes no rows), so
  // the request keeps the device path and its drafter.
  bool redraws_banned() override { return true; }
  void redraw_banned(const server::Sampling& masked) override {
    if (masked_ == nullptr) {   // the request's mask, held here: a commit after the request has ended still reads it
      mask_ids_ = *masked.banned;
      mask_ = masked;
      mask_.banned = &mask_ids_;
      masked_ = &mask_;
    }
    if (pending_) {
      pending_next_ = unbanned(pending_next_, pending_j_);
      return;
    }
    if (row_ == Row::Settled || std::ranges::find(mask_ids_, next_) == mask_ids_.end()) return;
    if (row_ == Row::Prompt) eng.read_prefill_logits(host_logits_);
    next_ = server::draw(server::filter_probs(host_logits_.data(), vocab_used_, mask_), noise(pos() - 1));
  }
  // `id` at pending row `r` of the last verify: the row's masked argmax when the request's mask bans it
  uint32_t unbanned(uint32_t id, uint32_t r) {
    if (masked_ == nullptr || std::ranges::find(*masked_->banned, id) == masked_->banned->end()) return id;
    eng.read_logits(r, host_logits_);
    return server::draw(server::filter_probs(host_logits_.data(), vocab_used_, *masked_), noise(eng.position() + r));
  }

  // prompt lookup inside the drafter.
  uint32_t dflash_window() override { return lookup_ && k_ > 0 ? kLookupWindow : 0; }
  uint32_t drafter_ring() override { return k_ > 0 ? kLookupWindow : 0; }
  std::vector<uint32_t> step_drafts_or_many(const server::Sampling& sampling, uint32_t k_draft,
                                            const Proposer& propose) override {
    flush_commit();
    settle_first(sampling);
    std::vector<uint32_t> d = propose(next_);
    if (d.empty()) return step_many(sampling, k_draft);
    verified_ = 0;   // the proposer's drafts, not the drafter's
    d.resize(std::min<size_t>(d.size(), std::min(kMaxK, room())));
    ++lookup_iters_;
    if (d.empty()) return {step(sampling)};
    rt_.begin();
    rt_.drafted();
    return verify_run(sampling, eng.position(), d);
  }

  uint64_t drafter_key() override {
    if (!eng.drafter()) return 0;
    if (!eng.dflash()) return kDrafterKey;
    const uint64_t packed = eng.packed_draft_key();
    return packed ? packed : kDflashKey;
  }

  // --- the prefix cache --------------------------------------------------------------------------------------------
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return runtime::kRestoreGrid; }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override { return kInkling2StoreKey | (eng.kv8() ? 1 : 0); }
  void save_state(void* host) override {
    flush_commit();
    eng.save_state(host);
  }
  void load_state(const void* host, uint32_t p) override {
    pending_ = false;
    eng.load_state(host, p);
    fresh_ = false;
    masked_ = nullptr;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override {
    flush_commit();
    eng.save_kv(b, e, host);
  }
  void load_kv(uint32_t b, uint32_t e, const void* host) override { eng.load_kv(b, e, host); }
  bool snap_beside(bool on) override {
    eng.snap_beside(on);
    return true;
  }
  void snap_beside_wait() override { eng.snap_beside_wait(); }
  bool snap_beside_done() override { return eng.snap_beside_done(); }
  // the prompt's last logits row (fp32, the live vocabulary, softcapped) and its first id, read once
  // the prefill that ends the prompt has chosen it.
  size_t head_bytes() override { return size_t(vocab_used_) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<std::byte*>(host);
    eng.read_prefill_logits({reinterpret_cast<float*>(h), vocab_used_});
    const uint32_t id = eng.head_id();
    std::memcpy(h + size_t(vocab_used_) * sizeof(float), &id, sizeof(id));
  }
  void load_head(const void* host) override {
    report();
    key_set_ = false;
    const auto* h = static_cast<const std::byte*>(host);
    std::memcpy(host_logits_.data(), h, size_t(vocab_used_) * sizeof(float));
    std::memcpy(&next_, h + size_t(vocab_used_) * sizeof(float), sizeof(next_));
    fresh_ = head_host_ = true;
    row_ = Row::Host;
    masked_ = nullptr;
    gen_start_ = std::chrono::steady_clock::now();
  }
  // --prefix-split-last: the last prompt id through one decode replay.
  void ingest(const std::vector<uint32_t>& ids) override {
    flush_commit();
    key_set_ = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      next_ = eng.verify({&ids[i], 1})[0];
      if (i + 1 == ids.size()) eng.read_logits(0, host_logits_);
      eng.commit(1);
    }
    fresh_ = head_host_ = true;
    row_ = Row::Host;
  }

  void report() {
    if (iters_ > 0 || lookup_iters_ > 0) {
      std::print(stderr, "dspark: K {:d}, {:d} iterations ({:d} prompt lookup), {:d}/{:d} drafts accepted ({:.3f}), "
                 "{:.3f} ids a verify, iterations at K 0..7:", k_, (unsigned long long)iters_,
                 (unsigned long long)lookup_iters_, (unsigned long long)accepted_, (unsigned long long)drafted_,
                 drafted_ ? double(accepted_) / double(drafted_) : 0.0,
                 iters_ ? 1.0 + double(accepted_) / double(iters_) : 0.0);
      for (uint32_t k = 0; k <= kMaxK; ++k) std::print(stderr, "{}{:d}", k ? "/" : " ", (unsigned long long)iters_at_k_[k]);
      rt_.print();
      std::print(stderr, "\n");
    }
    rt_ = {};
    iters_ = lookup_iters_ = accepted_ = drafted_ = 0;
    for (auto& c : iters_at_k_) c = 0;
    if (gen_tokens_ == 0) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_start_).count();
    std::print(stderr, "gen: {:d} tokens, {:.3f} ms, {:.4f} ms/token\n", gen_tokens_, ms, ms / gen_tokens_);
    std::fflush(stderr);
    gen_tokens_ = 0;
  }

  uint64_t spec_iterations() const { return iters_; }   // tests
  uint64_t spec_accepted() const { return accepted_; }

  // Several requests (cli::SlotsEngineT over the engine's pool form): the request's first id settled from the prompt's
  // last row now - another request's step rewrites that row before this one's first step; its key, taken as its own
  // steps take it; a row step's round counted as its own; the pending id after the batched engine committed its run.
  void sample_first(const server::Sampling& sampling) { settle_first(sampling); }
  void seed_key(const server::Sampling& sampling) {
    if (!key_set_) {
      key_ = server::noise_key(sampling);
      key_set_ = true;
    }
  }
  uint64_t key() const { return key_; }
  // the request's noise at a row's position (server::Noise)
  server::Noise noise(uint32_t pos) const { return {key_, pos}; }
  void count_round(uint32_t k, uint32_t accepted, uint32_t ids) {
    ++iters_at_k_[k];
    if (k > 0) {
      ++iters_;
      drafted_ += k;
      accepted_ += accepted;
    }
    gen_tokens_ += ids;
  }
  // A sampled acceptance's p rows [row0, row0 + rows) of the last verify or row step as candidates (server::TopRows:
  // each row's best kTopLogits ids and their capped logits, 0.5 KB a row read back instead of ~0.8 MB) where the engine
  // reads them and the request's filter allows (server::top_rows_usable: top-k at most kTopLogits, no penalty or one
  // that only lowers logits - a row its candidates cannot decide is then read whole); nullopt: the caller reads the
  // whole rows.
  std::optional<server::TopRows> read_top(const server::Sampling& sampling, uint32_t rows, uint32_t row0) {
    if constexpr (requires { eng.read_top_logits(0u, 1u, (uint32_t*)nullptr, (float*)nullptr); }) {
      const uint32_t w = eng.top_logits_width(vocab_used_);
      if (w == 0 || !server::top_rows_usable(sampling, Engine::kTopLogits)) return std::nullopt;
      top_ids_.resize(size_t(rows) * w);
      top_logits_.resize(size_t(rows) * w);
      eng.read_top_logits(row0, rows, top_ids_.data(), top_logits_.data());
      return server::TopRows{top_ids_.data(), top_logits_.data(), w, Engine::kTopLogits};
    }
    (void)sampling, (void)rows, (void)row0;
    return std::nullopt;
  }

  void resume(uint32_t next) {
    pending_ = false;
    fresh_ = false;
    next_ = next;   // cli::SlotsEngineT redraws a row step's banned id from the step's rows before it lands here
  }

  Engine& eng;

 private:
  // The drafter's window reach (its two window layers; prompt lookup's ENTER rule wants a source older than it).
  static constexpr uint32_t kLookupWindow = 1024;
  static constexpr uint64_t kDrafterKey = 0x494E4B4453504B31ull;   // "INKDSPK1": the checkpoint's own drafter
  static constexpr uint64_t kDflashKey = 0x494E4B4446324231ull;    // "INKDF2B1": the DFlash 2 release loaded as int8

  // The drafts a verify may add here: the context left after the pending id, at most kMaxK (several requests: within
  // the pages the request holds, the engine's max_verify_k).
  uint32_t room() const {
    const uint32_t left = eng.max_len() - eng.position();
    const uint32_t r = left > 1 ? std::min(kMaxK, left - 1) : 0;
    return std::min(r, eng.max_verify_k());
  }

  // the draw from `row`, the logits at position `at`
  uint32_t draw(const server::Sampling& sampling, const float* row, uint32_t at, std::span<const uint32_t> tail = {}) {
    seed_key(sampling);
    return server::draw(server::filter_probs(row, vocab_used_, sampling, tail), noise(at));
  }

  // The first id after a prefill / ingest / head restore: the prompt's last row, kept (greedy: the device argmax)
  // or drawn. `head_host_`: that row is in host_logits_ already; else it is the head's row 0 (read_prefill_logits'),
  // read as candidates where read_top reads them.
  void settle_first(const server::Sampling& sampling) {
    if (!fresh_) return;
    fresh_ = false;
    if (sampling.greedy) return;
    if (!std::exchange(head_host_, false)) {
      if (const auto top = read_top(sampling, 1, 0)) {
        seed_key(sampling);
        const auto whole = [&](uint32_t) {
          eng.read_prefill_logits(host_logits_);
          return static_cast<const float*>(host_logits_.data());
        };
        next_ = server::draw(*top, 0, vocab_used_, sampling, noise(eng.position() - 1), {}, whole);
        return;
      }
      eng.read_prefill_logits(host_logits_);
    }
    next_ = draw(sampling, host_logits_.data(), eng.position() - 1);
  }

  // x = next_ and `drafts` verified at positions n .. n + k; the commit deferred. Sampled: the target's draws at the
  // rows, whoever proposed the drafts.
  std::vector<uint32_t> verify_run(const server::Sampling& sampling, uint32_t n, const std::vector<uint32_t>& drafts) {
    const uint32_t k = uint32_t(drafts.size()), x = next_;
    std::vector<uint32_t> rows{x};
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    // greedy: the plain step's candidate head (the same pick whenever the full head's winner is among its candidates);
    // tp's head is split across the cards, whole.
    std::span<const uint32_t> pred;
    if constexpr (requires { eng.verify(rows, true); })
      pred = eng.verify(rows, sampling.greedy && !masked_);
    else
      pred = eng.verify(rows);
    rt_.verified(k + 1);
    server::AcceptResult a{};
    if (sampling.greedy) {
      a = server::accept_greedy(pred.data(), drafts.data(), k);
    } else {
      seed_key(sampling);
      if (const auto top = read_top(sampling, k + 1, 0)) {
        const auto whole = [&](uint32_t r) {
          float* row = spec_logits_.data() + size_t(r) * vocab_used_;
          eng.read_logits(r, {row, vocab_used_});
          return static_cast<const float*>(row);
        };
        a = server::accept_sampled(*top, drafts.data(), k, vocab_used_, sampling, noise(n), rows, whole);
      } else {
        for (uint32_t r = 0; r <= k; ++r)
          eng.read_logits(r, {spec_logits_.data() + size_t(r) * vocab_used_, vocab_used_});
        a = server::accept_sampled(spec_logits_.data(), drafts.data(), k, vocab_used_, vocab_used_, sampling, noise(n),
                                   rows);
      }
    }
    rt_.checked();
    pending_ = true;
    pending_pos_ = n;
    pending_j_ = a.accepted;
    pending_next_ = a.next_token;
    pending_drafts_ = drafts;
    ++iters_;
    drafted_ += k;
    accepted_ += a.accepted;
    std::vector<uint32_t> out{x};
    out.insert(out.end(), drafts.begin(), drafts.begin() + a.accepted);
    gen_tokens_ += uint32_t(out.size());
    return out;
  }

  uint32_t vocab_used_, chunk_;
  std::vector<float> host_logits_, spec_logits_;
  std::vector<uint32_t> top_ids_;   // read_top's candidate rows
  std::vector<float> top_logits_;
  uint64_t key_ = 0;   // the request's noise key (seed_key)
  bool key_set_ = false;
  uint32_t next_ = 0;         // the pending id: what the next step returns
  bool fresh_ = false;        // a prefill / ingest / head restore left next_; its row not yet settled
  bool head_host_ = false;    // host_logits_ holds that row
  // with no deferred run, where the pending id's logits row is (redraw_banned): the prompt pass's head
  // (read_prefill_logits), host_logits_ (an ingest or head restore), or none: a step settled it with the mask
  enum class Row : uint8_t { Prompt, Host, Settled };
  Row row_ = Row::Prompt;
  // the request's mask (redraw_banned; a copy, kept until the next request): its greedy steps run the full head
  const server::Sampling* masked_ = nullptr;
  server::Sampling mask_;
  std::vector<uint32_t> mask_ids_;
  uint32_t gen_tokens_ = 0;
  std::chrono::steady_clock::time_point gen_start_{};
  uint32_t k_;
  uint32_t verified_ = 0;     // the drafts the last step_many verified
  server::LiveCost* live_ = nullptr;   // set_live_costs
  // The selector's probabilities against the drafts kept, by position. The DFlash 2 drafter starts from the
  // per-(position, bin) rates of kDflash2CalibSeed as its prior at weight 100, not the stated probability.
  server::DraftCalib calib_{server::kDflash2CalibSeed, 100.0};
  bool lookup_;
  bool pending_ = false;      // a run's commit is deferred
  uint32_t pending_pos_ = 0, pending_j_ = 0, pending_next_ = 0;
  std::vector<uint32_t> pending_drafts_;
  uint64_t iters_ = 0, lookup_iters_ = 0, drafted_ = 0, accepted_ = 0;
  uint64_t iters_at_k_[kMaxK + 1] = {};
  RoundTimes rt_;   // the rounds' parts since the last report (a lookup round's drafts, the host's, before it)
};

}  // namespace cli::inkling2
