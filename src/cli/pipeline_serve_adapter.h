#pragma once
// An engine with host-side calls (runtime::TpEngine, Qwen4ExpEngine, Qwen4ExpTpEngine) as a server::EngineIface, the
// counterpart of EngineAdapter (src/cli/serve_adapters.h); a template, so host tests run the SAME adapter over a
// device-free fake. This header names no Level Zero type.
//
// It is EngineAdapter's logic, line for line, over the engine's host-side calls instead of a Control pointer and an
// immediate list:
//   - prefill / step / reset / pos / max_len: the engine's (greedy = its argmax; sampled = its logits row read back
//     and filtered by server::filter_probs, the drawn id written with set_token);
//   - prefix cache: the engine's snapshots, in the ONE-CARD host layouts (with MTP the head's hidden row and KV layer
//     too), so the store keys them exactly as EngineAdapter does - kv_form() 0 (bf16) / 1 (int8). The block hook on
//     the prefill (from the shadows mid-prompt), ingest for --prefix-split-last;
//   - MTP (`--spec mtp`): draft, verify, the host's acceptance (greedy argmax match; sampled: server::accept_sampled
//     over the p rows of the verify, the drafts drawn from the head's rows with the same noise), the commit deferred exactly as EngineAdapter
//     defers it (truncate_to commits fewer);
//   - external prompt lookup: the proposer's drafts written (set_draft_input), the same verify lists,
//     server::accept_sampled;
//   - a DFlash drafter (`--spec dflash`, engines with the tap drafter's calls): draft_tap (the drafter's block, its
//     sparse q in the readback), the tap verify lists, the host's acceptance (greedy argmax match; sampled:
//     server::accept_sampled) - EngineAdapter::step_dflash line for line; the commit replays the drafter's
//     projection; the snapshots carry its ring and the store keys it (drafter_key).
//
// The engine's interface (what this calls; the engines above and the test's fake):
//   reset, prefill(ids), ingest(ids), generate(1), pos, max_len, kBlock, kMaxDraft,
//   state_bytes, kv_bytes(n), kv_cache, save_state, load_state, save_kv, load_kv,
//   pending, set_token(id), read_logits_into(host, rows),
//   read_draft_logits_into(host, i), host_rows(floats), mtp, max_verify_k, draft(k, pick),
//   draft_ids, verify(k), verify_ids, commit(j, t), set_draft_input(i, id); max_draft, draft_tap(k, T,
//   seed), tap_samples, drafter_key.
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <optional>
#include <print>
#include <random>
#include <span>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <utility>
#include <vector>

#include "runtime/buffer_sizes.h"   // runtime::KvCache (device-free)
#include "runtime/dflash/dflash_control.h"   // DFlashDraftOut (a plain struct)
#include "runtime/prefill_chunks.h"   // kRestoreGrid (header-only)
#include "runtime/prefill/attn.h"   // prefill_grid
#include "cli/round_times.h"
#include "common/round_parts.h"
#include "server/adaptive_k.h"
#include "server/deps.h"
#include "server/spec_accept.h"
#include "server/step_k.h"

namespace runtime {
class TpEngine;
}  // namespace runtime

namespace cli {
template <class E> class SlotsEngineT;   // cli/slots_engine.h
template <class E> struct SlotsTraits;
}

namespace cli::pp {

// whether an engine has the tap drafter's calls (runtime::TpEngine does; Qwen4ExpEngine and the
// test fake do not) - the DFlash path is compiled only for those that do.
template <class E, class = void>
struct HasTapDrafter : std::false_type {};
template <class E>
struct HasTapDrafter<E, std::void_t<decltype(std::declval<E&>().draft_tap(1u, 0.0f, uint64_t(0))),
                                    decltype(std::declval<const E&>().max_draft()),
                                    decltype(std::declval<const E&>().tap_samples()),
                                    decltype(std::declval<const E&>().drafter_key())>> : std::true_type {};

// engines whose draft lists can stop on the head's probability (runtime::TpEngine; both
// Qwen3.8-Flash-Next engines) - the per-step K is compiled only for those.
template <class E, class = void>
struct HasDraftProbs : std::false_type {};
template <class E>
struct HasDraftProbs<E, std::void_t<decltype(std::declval<const E&>().draft_probs())>> : std::true_type {};

// engines whose commit can defer the drafter's projection to the next submit (runtime::TpEngine) - the
// DFlash iteration's commit then rides with the next draft.
template <class E, class = void>
struct HasDeferredCommit : std::false_type {};
template <class E>
struct HasDeferredCommit<E, std::void_t<decltype(std::declval<E&>().commit(0u, 0u, true))>> : std::true_type {};

// engines whose drafter can verify prompt-lookup drafts on its tap lists (runtime::TpEngine, both Qwen4 engines) -
// prompt lookup inside DFlash is compiled only for those.
template <class E, class = void>
struct HasDrafterWindow : std::false_type {};
template <class E>
struct HasDrafterWindow<E, std::void_t<decltype(std::declval<const E&>().drafter_window())>> : std::true_type {};

// Engines with a 16-row verify list for prompt lookup's long runs (runtime::qwen4exp::Qwen4ExpEngine): lookup inside
// MTP (EngineAdapter's) runs on them, its long runs in that list.
template <class E, class = void>
struct HasWideList : std::false_type {};
template <class E>
struct HasWideList<E, std::void_t<decltype(std::declval<const E&>().max_wide_k())>> : std::true_type {};

// engines that read a sampled verify's candidate rows instead of the whole rows (both Qwen3.8-Flash-Next engines:
// read_top_logits_into) - the acceptance then runs on them (server::TopRows) where the request's filter allows.
template <class E, class = void>
struct HasTopLogits : std::false_type {};
template <class E>
struct HasTopLogits<E, std::void_t<decltype(std::declval<E&>().read_top_logits_into(nullptr, nullptr, 1u))>>
    : std::true_type {};
// ... and the MTP head's draft rows as candidates too (read_draft_top_logits_into).
template <class E, class = void>
struct HasDraftTop : std::false_type {};
template <class E>
struct HasDraftTop<E, std::void_t<decltype(std::declval<E&>().read_draft_top_logits_into(nullptr, nullptr, 0u))>>
    : std::true_type {};

template <class Engine>
struct PipelineEngineAdapterT : server::EngineIface {
  static constexpr bool kTap = HasTapDrafter<Engine>::value;

  // `vocab` (the sampler's mask: the tokenizer's count) and `V` (the logits row's width: the
  // model's whole vocabulary, model::Qwen35::kVocab). `mtp_k` > 0 needs the head loaded;
  // `lookup` verifies prompt-lookup drafts through the same verify lists.
  // `dflash`: draft with the engine's drafter on device 1, `mtp_k` its deepest K (--spec-max, 1..7; DSpine 1..15).
  // `dflash_lookup` (an engine with HasDrafterWindow): prompt lookup inside DFlash -
  // EngineAdapter::step_drafts_or_many line for line.
  PipelineEngineAdapterT(Engine& engine, uint32_t vocab, uint32_t V, uint32_t mtp_k = 0, bool lookup = false,
                         bool dflash = false, bool dflash_lookup = false)
      : eng(engine), vocab_used(vocab), V_(V), k_(mtp_k), lookup_(lookup), df_(dflash), dflash_lookup_(dflash_lookup) {
    if (dflash_lookup_ && (!df_ || !HasDrafterWindow<Engine>::value))
      throw std::runtime_error("prompt lookup inside DFlash: this engine's drafter does not verify lookup drafts");
    if (vocab_used == 0 || vocab_used > V_)
      throw std::runtime_error("PipelineEngineAdapter: vocab_used " + std::to_string(vocab_used) +
                               " is outside the logits row (" + std::to_string(V_) + ")");
    if (df_) {
      if (lookup_) throw std::runtime_error("the DFlash drafter and external prompt-lookup drafts are one proposer each; pick one");
      if constexpr (kTap) {
        if (eng.max_draft() == 0 || eng.mtp())
          throw std::runtime_error("--spec dflash: the pipeline was not built with a drafter");
        if (k_ == 0 || k_ > eng.max_draft())
          throw std::runtime_error("--spec-max " + std::to_string(k_) + ": the drafter verifies K in 1.." +
                                   std::to_string(eng.max_draft()));
      } else {
        throw std::runtime_error("--spec dflash: this engine has no tap drafter");
      }
    } else if (k_ > Engine::kMaxDraft) {
      throw std::runtime_error("--spec mtp " + std::to_string(k_) + ": K is 0..3");
    }
    if (k_ > 0 && !df_ && !eng.mtp()) throw std::runtime_error("--spec mtp needs the model's MTP head loaded");
    if (lookup_ && k_ > 0) throw std::runtime_error("external prompt-lookup drafts and the MTP head are one proposer each; pick one");
    if (lookup_ && !eng.mtp())
      throw std::runtime_error("external prompt-lookup drafts need the verify lists, which the pipeline captures "
                               "with the MTP head loaded; this model has none");
    // Pinned readback rows (EngineAdapter's): q [kMaxDraft][V], then p [kMaxDraft + 1][V]; DFlash's p rows
    // alone, up to [8][V] (its q is the 16-candidate readback).
    // With a 16-row list: a sampled lookup run reads its 16 rows of p.
    uint32_t n_rows = std::max<uint32_t>(2 * Engine::kMaxDraft + 1, kMaxIterK + 1);
    if constexpr (HasWideList<Engine>::value) n_rows = std::max<uint32_t>(n_rows, Engine::kWideK + 1);
    rows_ = eng.host_rows(size_t(n_rows) * V_);
  }

  // The deepest K any proposer runs (DFlash's 7) - the per-K counters' size.
  static constexpr uint32_t kMaxIterK = 15;   // a block of 16 (DSpine under tp): drafts 8..15 on the 16-row list

  // A sampled acceptance's p rows [0, rows) of the last verify as candidates (server::TopRows: each row's best
  // Engine::kTopLogits ids and their logits, ~0.5 KB a row read back instead of ~1 MB) where the engine reads them and
  // the request's filter allows (server::top_rows_usable: top-k at most kTopLogits, no penalty or one that only lowers
  // logits - a row its candidates cannot decide is then read whole, whole_row); nullopt: the caller reads the whole
  // rows.
  std::optional<server::TopRows> read_top(const server::Sampling& sampling, uint32_t rows) {
    if constexpr (HasTopLogits<Engine>::value) {
      const uint32_t w = eng.top_logits_width(vocab_used);
      if (w == 0 || !server::top_rows_usable(sampling, Engine::kTopLogits)) return std::nullopt;
      top_ids_.resize(size_t(rows) * w);
      top_logits_.resize(size_t(rows) * w);
      eng.read_top_logits_into(top_ids_.data(), top_logits_.data(), rows);
      return server::TopRows{top_ids_.data(), top_logits_.data(), w, Engine::kTopLogits};
    }
    (void)sampling, (void)rows;
    return std::nullopt;
  }
  // Row i of the last verify whole at row i of `p` where its candidates cannot decide it (server::WholeRow): the engine
  // reads a request's rows from its first, so rows [0, i] are read, once for the rows the acceptance visits after it.
  auto whole_row(float* p) {
    return [this, p, read = uint32_t(0)](uint32_t i) mutable {
      if (i >= read) {
        eng.read_logits_into(p, i + 1);
        read = i + 1;
      }
      return static_cast<const float*>(p + size_t(i) * V_);
    };
  }
  // The width of the MTP head's draft rows as candidates (read_draft_top) where the request reads the verify's rows as
  // candidates (read_top's rule), else 0: the drafts are drawn from the whole rows.
  uint32_t draft_top_width(const server::Sampling& sampling) {
    if constexpr (HasDraftTop<Engine>::value) {
      const uint32_t w = eng.top_logits_width(vocab_used);
      return w != 0 && server::top_rows_usable(sampling, Engine::kTopLogits) ? w : 0;
    }
    (void)sampling;
    return 0;
  }
  // draft i's head row as candidates at q_ids_ / q_logits_ row i (width w), the draw from it with verify row i's
  // noise (n: row 0's position), the penalty over `tail` (the pending id and the drafts before it); the head's row read
  // whole into `q` where its candidates cannot decide it
  uint32_t draft_from_top(const server::Sampling& sampling, uint32_t n, uint32_t i, uint32_t w,
                          std::span<const uint32_t> tail, float* q) {
    if constexpr (HasDraftTop<Engine>::value) {
      eng.read_draft_top_logits_into(q_ids_.data() + size_t(i) * w, q_logits_.data() + size_t(i) * w, i);
      const auto head_row = [&](uint32_t) {
        eng.read_draft_logits_into(q, i);
        return static_cast<const float*>(q);
      };
      return server::sample_draft(server::TopRows{q_ids_.data(), q_logits_.data(), w, Engine::kTopLogits}, i,
                                  vocab_used, sampling, noise(n), tail, head_row);
    }
    (void)sampling, (void)n, (void)i, (void)w, (void)tail, (void)q;
    throw std::logic_error("PipelineEngineAdapter: no candidate draft rows");
  }
  // The sampled acceptance over the last verify's rows [0, k] (row 0 at n) for drafts d_1..d_k after x: on the
  // candidates (read_top), else the whole rows read into `p`.
  server::AcceptResult accept_rows(const server::Sampling& sampling, uint32_t n, uint32_t x,
                                   const std::vector<uint32_t>& d, uint32_t k, float* p) {
    seed_key(sampling);
    std::vector<uint32_t> hist{x};
    hist.insert(hist.end(), d.begin(), d.begin() + k);
    if (const auto top = read_top(sampling, k + 1))
      return server::accept_sampled(*top, d.data(), k, vocab_used, sampling, noise(n), hist, whole_row(p));
    eng.read_logits_into(p, k + 1);
    return server::accept_sampled(p, d.data(), k, vocab_used, V_, sampling, noise(n), hist);
  }

  // b70-serve's reconfigure in place (cli/serve_reconfigure.h), between requests: the proposer this adapter was built
  // with at a K up to the one it was built with, or none (every argument 0 / false).
  void set_spec(uint32_t mtp_k, bool lookup, bool dflash, bool dflash_lookup) {
    k_ = mtp_k;
    lookup_ = lookup;
    df_ = dflash;
    dflash_lookup_ = dflash_lookup;
  }

  void reset() override {
    pending_ = false;   // the session is discarded; nothing to commit
    first_ = false;
    eng.reset();
  }
  // A request's images (runtime::TpEngine, runtime::qwen4exp::Qwen4ExpEngine / Qwen4ExpTpEngine); another engine
  // takes none.
  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override {
    if constexpr (requires { eng.set_media(m); })
      eng.set_media(std::move(m));
    else
      server::EngineIface::set_media(std::move(m));
  }
  void reset_to_load() override {
    pending_ = false;
    first_ = false;
    if constexpr (requires { eng.reset_to_load(); })
      eng.reset_to_load();
    else
      eng.reset();
  }

  // EngineAdapter's measurement lines: the previous request's, when the next one starts.
  void prefill(const std::vector<uint32_t>& ids) override {
    prefill_begin();
    eng.prefill(ids);
    prefill_end();
  }
  // prefill()'s bookkeeping around the engine's prompt pass, apart: cli::SlotsEngine runs several slots' chunks in
  // one call (TpEngine::prefill_runs) between them.
  void prefill_begin() { begin_request(); }
  void prefill_end() {
    row_ = 0;
    first_ = true;
    first_host_ = false;
    gen_start_ = std::chrono::steady_clock::now();
  }

  // A new request (prefill(), or load_head() in its place): the previous one's summary lines, the counters reset.
  void begin_request() {
    image_at_ = UINT32_MAX;
    key_set = false;   // a new request: its first sampled step takes its key (EngineAdapter's rule)
    if (gen_tokens_ > 0) {
      const double ms =
          std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_start_).count();
      std::print(stderr, "gen: {:d} tokens, {:.3f} ms, {:.4f} ms/token\n", gen_tokens_, ms, ms / gen_tokens_);
      std::fflush(stderr);
    }
    if ((k_ > 0 || lookup_) && (mtp_iters > 0 || lk_iters_ > 0)) {
      std::print(stderr,
                 "{}: K {:d}, {:d} iterations, {:d}/{:d} drafts accepted ({:.3f}), iterations at "
                 "K 0/1/2/3: {:d}/{:d}/{:d}/{:d}",
                 lookup_ ? "lookup" : df_ ? "dflash" : "mtp", lookup_ ? Engine::kMaxDraft : k_,
                 (unsigned long long)mtp_iters, (unsigned long long)mtp_accepted,
                 (unsigned long long)mtp_drafted,
                 mtp_drafted ? double(mtp_accepted) / double(mtp_drafted) : 0.0,
                 (unsigned long long)mtp_iters_at_k[0], (unsigned long long)mtp_iters_at_k[1],
                 (unsigned long long)mtp_iters_at_k[2], (unsigned long long)mtp_iters_at_k[3]);
      if (df_)   // K 4..7 as well
        std::print(stderr, ", K 4/5/6/7: {:d}/{:d}/{:d}/{:d}", (unsigned long long)mtp_iters_at_k[4],
                   (unsigned long long)mtp_iters_at_k[5], (unsigned long long)mtp_iters_at_k[6],
                   (unsigned long long)mtp_iters_at_k[7]);
      if constexpr (kTap)
        if (df_ && eng.max_draft() > 7) {   // a block of 16's K 8..15
          std::print(stderr, ", K 8..15:");
          for (uint32_t k = 8; k <= kMaxIterK; ++k)
            std::print(stderr, "{}{:d}", k == 8 ? " " : "/", (unsigned long long)mtp_iters_at_k[k]);
        }
      if (df_) {   // per draft position: kept / verified (the earlier drafts kept), DFlash's acceptance by depth
        std::print(stderr, ", kept by draft position:");
        for (uint32_t i = 0; i < kMaxIterK && pos_tested_[i] > 0; ++i)
          std::print(stderr, " {:d}/{:d}", (unsigned long long)pos_kept_[i], (unsigned long long)pos_tested_[i]);
      }
      if (df_) rt_.print();
      if (dflash_lookup_ || lk_iters_ > 0)   // the lookup iterations (not in the counts above) and the ids they produced
        std::print(stderr, "; lookup: {:d} iterations ({:d} of them 16 rows wide), {:d}/{:d} drafts accepted, {:d} of "
                   "{:d} ids", (unsigned long long)lk_iters_, (unsigned long long)lk_wide_,
                   (unsigned long long)lk_accepted_, (unsigned long long)lk_drafted_, (unsigned long long)lk_ids_,
                   gen_tokens_);
      std::print(stderr, "\n");
    }
    mtp_iters = mtp_drafted = mtp_accepted = 0;
    lk_iters_ = lk_drafted_ = lk_accepted_ = lk_ids_ = lk_wide_ = 0;
    for (auto& n : mtp_iters_at_k) n = 0;
    for (uint32_t i = 0; i < kMaxIterK; ++i) pos_tested_[i] = pos_kept_[i] = 0;
    rt_ = {};
    gen_tokens_ = 0;
    flush_commit();
  }

  uint32_t step(const server::Sampling& sampling) override {
    sample_first(sampling);
    flush_commit();
    row_ = 0;
    const uint32_t id = eng.generate(1)[0];
    if (!sampling.greedy) sample_into_pending(sampling, false, {&id, 1});   // id: not yet in `seen`
    ++gen_tokens_;
    return id;
  }

  uint32_t max_len() override { return eng.max_len(); }
  bool state_lost() override {
    if constexpr (requires { eng.state_lost(0u); }) return eng.state_lost(0);   // the engine's one request
    else return false;
  }
  uint32_t pos() override { return pending_ ? pending_pos_ + pending_j_ + 1 : eng.pos(); }
  // EngineAdapter::pending_id - a deferred run's next id, else the engine's pending id (what step() and every
  // iteration below return first); a sampled request's first id is drawn here, as the call would draw it.
  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (pending_) return pending_next_;
    sample_first(sampling);
    return eng.pending();
  }

  // EngineIface::redraw_banned: the pending id - a deferred run's next id (verify row pending_j_), after truncate_to the
  // cut row's draft (verify row row_), else the last step's or the prompt's argmax (row 0, or the row load_head put
  // in place) - redrawn from its own logits row with the mask when banned: the masked argmax, committed with the run
  // or set as the engine's pending id. A greedy request with a ban keeps the device path and its drafter.
  bool redraws_banned() override { return true; }
  void redraw_banned(const server::Sampling& masked) override {
    const uint32_t id = pending_ ? pending_next_ : eng.pending();
    if (std::ranges::find(*masked.banned, id) == masked.banned->end()) return;
    const uint32_t row = pending_ ? pending_j_ : row_;
    const float* p = rows_ + size_t(Engine::kMaxDraft) * V_;   // load_head's row
    if (pending_ || image_at_ != pos()) {
      eng.read_logits_into(rows_, row + 1);
      p = rows_ + size_t(row) * V_;
    }
    first_ = first_host_ = false;
    const uint32_t x = server::draw(server::filter_probs(p, vocab_used, masked), noise(pos() - 1));
    if (pending_)
      pending_next_ = x;
    else
      eng.set_token(x);
  }

  // --- one speculative iteration (EngineAdapter::step_many) -------------------------
  uint32_t mtp_k() override { return k_; }

  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    sample_first(sampling);
    if constexpr (kTap) {
      if (df_) {   // the commit's projection rides with the next draft where it can
        flush_commit(HasDeferredCommit<Engine>::value);
        return step_dflash(sampling, k_req);
      }
    }
    flush_commit();
    const uint32_t k = std::min({k_req, k_, eng.max_verify_k()});
    ++mtp_iters_at_k[k];
    if (k == 0) return {step(sampling)};   // K = 0, or the last positions of max_len: plain
    const uint32_t n = eng.pos();
    const uint32_t x = eng.pending();
    server::AcceptResult a{};
    if (sampling.greedy) {
      eng.draft(k);
      eng.verify(k);
      pending_pos_ = n;
      a = server::accept_greedy(eng.verify_ids(), eng.draft_ids().data(), k);
    } else {
      seed_key(sampling);
      float* q = rows_;
      float* p = q + size_t(Engine::kMaxDraft) * V_;
      // draft i drawn from the head's row with verify row i's noise (at n + i), then the target's draws
      std::vector<uint32_t> hist{x};   // the pending id and the drafts so far: the repetition penalty's tail
      // the head's rows as candidates (512 B a draft instead of ~1 MB) where the verify's are read so too
      const uint32_t wq = draft_top_width(sampling);
      q_ids_.resize(size_t(k) * wq);
      q_logits_.resize(size_t(k) * wq);
      eng.draft(k, [&](uint32_t i) {
        if (wq != 0) {
          hist.push_back(draft_from_top(sampling, n, i, wq, hist, q + size_t(i) * V_));
          return hist.back();
        }
        eng.read_draft_logits_into(q + size_t(i) * V_, i);
        hist.push_back(server::sample_draft(q + size_t(i) * V_, vocab_used, sampling, noise(n + i), hist));
        return hist.back();
      });
      eng.verify(k);
      pending_pos_ = n;
      if (const auto top = read_top(sampling, k + 1)) {
        a = server::accept_sampled(*top, eng.draft_ids().data(), k, vocab_used, sampling, noise(n), hist,
                                   whole_row(p));
      } else {
        eng.read_logits_into(p, k + 1);
        a = server::accept_sampled(p, eng.draft_ids().data(), k, vocab_used, V_, sampling, noise(n), hist);
      }
    }
    return spec_run(n, x, k, a, eng.draft_ids());
  }

  // EngineAdapter::step_chosen - the head's drafts chosen one at a time, greedy.
  bool chooses_drafts() override {
    if constexpr (HasDraftProbs<Engine>::value) return !df_ && k_ > 0 && eng.draft_probs();
    return false;
  }
  std::vector<uint32_t> step_chosen(const server::Sampling& sampling, uint32_t k_req,
                                    const DraftChoice& choose) override {
    return step_chosen_or_store(sampling, k_req, choose, {}, [] {});
  }

  std::vector<uint32_t> step_chosen_or_store(const server::Sampling& sampling, uint32_t k_req,
      const DraftChoice& choose, const std::vector<uint32_t>& candidate, std::function_ref<void()> confirmed) {
    if constexpr (HasDraftProbs<Engine>::value) {
      if (!sampling.greedy) throw std::logic_error("PipelineEngineAdapterT::step_chosen: greedy requests only");
      flush_commit();
      const uint32_t k = std::min({k_req, k_, eng.max_verify_k()});
      if (k == 0) {
        ++mtp_iters_at_k[0];
        return {step(sampling)};
      }
      const uint32_t n = eng.pos();
      const uint32_t x = eng.pending();
      int v = -1;
      if (candidate.empty()) {
        eng.draft(k, {}, [&](uint32_t i, float p) {
          v = choose(i + 1, p);
          return v < 0;
        });
      } else if constexpr (HasWideList<Engine>::value) {
        float probs[Engine::kMaxDraft] = {};
        uint32_t asked = 0;
        bool agree = false;
        const uint32_t kd = std::max<uint32_t>(k, 2);
        eng.draft(kd, {}, [&](uint32_t i, float p) {
          probs[i] = p;
          const auto& d = eng.draft_ids();
          if (i == 0 && d[0] == candidate[0]) return true;
          if (i == 1 && d[0] == candidate[0] && d[1] == candidate[1]) {
            agree = true;
            return false;
          }
          for (; choose && asked <= i && asked < k && v < 0; ++asked) v = choose(asked + 1, probs[asked]);
          return v < 0 && i + 1 < kd;
        });
        if (agree) {
          confirmed();
          return lookup_run(sampling, x, candidate);
        }
      }
      const uint32_t kv = v < 0 ? std::min(k, static_cast<uint32_t>(eng.draft_ids().size())) : static_cast<uint32_t>(v);
      ++mtp_iters_at_k[kv];
      eng.verify(kv);
      pending_pos_ = n;
      const server::AcceptResult a = server::accept_greedy(eng.verify_ids(), eng.draft_ids().data(), kv);
      return spec_run(n, x, kv, a, eng.draft_ids());
    } else {
      (void)choose;
      (void)candidate;
      (void)confirmed;
      return step_many(sampling, k_req);   // chooses_drafts() is false: the server never calls this
    }
  }

  // The iteration's deferred commit and counters - an MTP or DFlash iteration's, or (`lookup`) a lookup run's: `drafts`'
  // first k are the run, its first a.accepted are kept. Returns x and the kept drafts.
  std::vector<uint32_t> spec_run(uint32_t n, uint32_t x, uint32_t k, const server::AcceptResult& a,
                                 const std::vector<uint32_t>& drafts, bool lookup = false) {
    pending_ = true;
    pending_pos_ = n;
    pending_j_ = a.accepted;
    pending_next_ = a.next_token;
    pending_drafts_.assign(drafts.begin(), drafts.begin() + k);
    std::vector<uint32_t> out{x};
    out.insert(out.end(), drafts.begin(), drafts.begin() + a.accepted);
    gen_tokens_ += static_cast<uint32_t>(out.size());
    if (lookup) {
      lk_drafted_ += k;
      lk_accepted_ += a.accepted;
      lk_ids_ += out.size();
      pending_lookup_ = true;   // a truncate_to of this run takes its dropped ids off lk_ids_
    } else {
      ++mtp_iters;
      mtp_drafted += k;
      mtp_accepted += a.accepted;
      for (uint32_t i = 0; i < k && i <= a.accepted; ++i) {
        ++pos_tested_[i];
        pos_kept_[i] += i < a.accepted;
      }
    }
    return out;
  }

  // --- one DFlash iteration across the split (EngineAdapter::step_dflash) ---------------------------
  // A member template, so an explicit instantiation of the adapter over an engine without a drafter
  // (tests/cli/qwen4exp_adapter_compile.cc) does not instantiate it.
  template <class E = Engine>
  std::vector<uint32_t> step_dflash(const server::Sampling& sampling, uint32_t k_req) {
    static_assert(HasTapDrafter<E>::value, "step_dflash needs an engine with a tap drafter");
    // with the stop (set_draft_stop) the round verifies the count of the k_req drafts with the most expected ids per
    // cost (stop_count); a one-request server asks the deepest block whenever the policy drafts at all
    // (drafts_deepest), a lone row beside several requests' rows its policy's K (the scheduler's checks)
    uint32_t k = std::min({k_req, k_, eng.max_verify_k()});
    if (!sampling.greedy && !eng.tap_samples()) k = 0;   // a v1 drafter drafts greedily only
    verified_ = k;
    if (k == 0) {
      ++mtp_iters_at_k[0];
      return {step(sampling)};
    }
    const uint32_t n = eng.pos();
    const uint32_t x = eng.pending();
    server::AcceptResult a{};
    std::vector<uint32_t> drafts;
    // the readback is read after verify(k) - under TP the drafter's tails (the selector) ride with it.
    // The draft pass and the verify are two calls here.
    float p[kMaxIterK];
    rt_.begin();
    if (sampling.greedy) {
      const runtime::dflash::DFlashDraftOut& o = eng.draft_tap(k, 0.0f, 0);
      k = stop_count(n, o, k, 1.0f, p);
      rt_.drafted();
      eng.verify(k);
      rt_.verified(k + 1);
      pending_pos_ = n;
      for (uint32_t j = 0; j < k; ++j) drafts.push_back(o.id(j));
      a = server::accept_greedy(eng.verify_ids(), drafts.data(), k);
    } else {
      // EngineAdapter::dflash_sampled's keying: the walk's Gumbel noise is the request's key, then the target draws
      seed_key(sampling);
      const float T = server::dflash_temperature(sampling);
      const runtime::dflash::DFlashDraftOut& o = eng.draft_tap(k, T, key_);
      k = stop_count(n, o, k, T, p);
      rt_.drafted();
      eng.verify(k);
      rt_.verified(k + 1);
      pending_pos_ = n;
      for (uint32_t j = 0; j < k; ++j) drafts.push_back(o.id(j));
      a = accept_rows(sampling, n, x, drafts, k, rows_);
    }
    rt_.checked();
    if (stop_ && live_)   // the verified drafts up to the first rejection
      for (uint32_t j = 0; j < k && j <= a.accepted; ++j) calib_.observe(j, p[j], j < a.accepted);
    ++mtp_iters_at_k[k];
    return spec_run(n, x, k, a, drafts);
  }
  // Of the k drafts of `o`, the count to verify: without the stop all k; with it the count with the most expected ids
  // per cost (Inkling's DFlash 2 round) - draft j kept with its selector probability (softmax of its 16 scores at T)
  // calibrated at its position by the drafts verified so far (server::DraftCalib), their running product the odds the
  // first j are all kept, priced on the round costs (LiveCost: verify[j] + the draft pass).
  // p[j]: the selector probability of draft j (the calibration's input).
  uint32_t stop_count(uint32_t pos, const runtime::dflash::DFlashDraftOut& o, uint32_t k, float T, float* p) {
    if (!stop_ || live_ == nullptr) return k;
    for (uint32_t j = 0; j < k; ++j)
      p[j] = float(draft_q(o, j, T).prob(o.id(j)));
    verified_ = server::dflash_stop(calib_, live_->at(pos), p, k);
    return verified_;
  }
  // Row j's draft distribution at T over its 16 candidates (EngineAdapter::draft_q's rule): a block of 16's (DSpine's)
  // over score / rms, every other drafter's scores as read back.
  server::SparseQ draft_q(const runtime::dflash::DFlashDraftOut& o, uint32_t j, float T) const {
    constexpr uint32_t n = runtime::dflash::DFlashDraftOut::kTopK;
    if constexpr (requires { eng.tap_wide(); })
      if (eng.tap_wide()) return server::dflash_q(o.cand_row(j), o.scores_row(j), o.pair_rms[j], n, T);
    return server::dflash_q(o.cand_row(j), o.scores_row(j), n, T);
  }
  // the drafts the last round verified (the policy observes those)
  uint32_t drafted(uint32_t k) override { return df_ ? std::min(k, verified_) : k; }
  // the DFlash round's stop (stop_count) on or off, calibrated from `seed` (the model's drafter's measured rates)
  void set_draft_stop(bool on, const server::DraftCalib::SeedTable& seed) {
    stop_ = on;
    calib_ = server::DraftCalib{seed, 100.0};
  }
  bool drafts_deepest() override { return df_ && stop_; }

  // --- prompt lookup inside DFlash (EngineAdapter::step_drafts_or_many) ----------------
  // Lookup drafts d_1..d_k (k <= --spec-max and max_verify_k) go into both cards' cur_token[1..k] and through the tap
  // verify list (the drafter's draft list does not run); the commit replays the drafter's projection of the committed
  // rows, so the ring stays current and the exit to DFlash is warm. No drafts: one DFlash iteration.
  uint32_t dflash_window() override {
    if constexpr (HasDrafterWindow<Engine>::value) return dflash_lookup_ ? eng.drafter_window() : 0;
    return 0;
  }
  uint32_t drafter_ring() override {
    if constexpr (HasDrafterWindow<Engine>::value) return eng.drafter_window();
    return 0;
  }
  std::vector<uint32_t> step_drafts_or_many(const server::Sampling& sampling, uint32_t k_dflash,
                                            const Proposer& propose) override {
    if constexpr (HasDrafterWindow<Engine>::value && kTap) {
      if (!dflash_lookup_) throw std::logic_error("PipelineEngineAdapter::step_drafts_or_many without prompt lookup inside DFlash");
      sample_first(sampling);
      flush_commit(HasDeferredCommit<Engine>::value);
      const uint32_t x = eng.pending();
      const std::vector<uint32_t> d = propose(x);
      if (d.empty()) return step_dflash(sampling, k_dflash);
      const uint32_t k = std::min<uint32_t>({static_cast<uint32_t>(d.size()), k_, eng.max_verify_k()});
      ++lk_iters_;
      if (k == 0) {   // the last positions of max_len: one plain step
        ++lk_ids_;
        return {step(sampling)};
      }
      const uint32_t n = eng.pos();
      for (uint32_t i = 0; i < k; ++i) eng.set_draft_input(i, d[i]);
      eng.verify(k);
      pending_pos_ = n;
      server::AcceptResult a{};
      if (sampling.greedy) {
        a = server::accept_greedy(eng.verify_ids(), d.data(), k);
      } else {
        a = accept_rows(sampling, n, x, d, k, rows_);
      }
      return spec_run(n, x, k, a, d, true);
    } else {
      throw std::logic_error("PipelineEngineAdapter::step_drafts_or_many: no tap drafter");
    }
  }

  // --- prompt lookup inside MTP (EngineAdapter's): engines with a 16-row list ------------------------------------
  //
  // At pos = n with x_n pending: propose(x_n) (server::LookupInDFlash's hot-run policy over the server's matcher). A run
  // longer than the head's K goes to the 16-row list (15 drafts; a shorter run padded with its last draft, past what the
  // acceptance reads), a shorter one to the head's verify lists; the head's draft lists are not run and the verify
  // rewrites the head's KV and R as an MTP verify does. No drafts: one MTP iteration (step_chosen when the server
  // passes `choose`, step_many otherwise).
  bool mtp_lookup() override {
    if constexpr (HasWideList<Engine>::value) return !df_ && k_ > 0 && eng.wide_built();
    return false;
  }
  std::vector<uint32_t> step_drafts_or_chosen(const server::Sampling& sampling, uint32_t k_mtp,
                                              const Proposer& propose, const DraftChoice& choose) override {
    return step_drafts_or_confirmed(sampling, k_mtp, propose, choose, {});
  }
  uint32_t lookup_wide_k() override {
    if constexpr (HasWideList<Engine>::value) return mtp_lookup() ? Engine::kWideK : 0;
    return 0;
  }
  // A 16-row verify here costs ~4.4 plain steps and MTP keeps ~2.9 ids a plain step on tool calls, so a wide verify
  // pays from ~13 kept drafts: it needs and stays hot with 13, after two narrow lookup verifies in a row kept whole
  // (a lower bar slows tool calls).
  void lookup_policy(server::LookupInDFlashOptions& o) override {
    if constexpr (HasWideList<Engine>::value) {
      o.wide_keep = 13;
      o.wide_after = 2;
    }
  }
  // The costs (LiveCost, the model's table) the server prices a lookup verify with against the head's round: up to the
  // head's rows from the round table, the 16-row list from the wide widths' (RowCost).
  double round_cost(uint32_t pos, uint32_t k) override {
    if (live_ == nullptr) return 0;
    const server::MtpCost c = live_->at(pos);
    return k <= c.max_k() ? c.cost(k) : 0;
  }
  double verify_cost(uint32_t pos, uint32_t rows) override {
    if (live_ == nullptr || rows == 0) return 0;
    const server::MtpCost c = live_->at(pos);
    return rows <= c.verify.size() ? c.verify[rows - 1] : live_->row_cost(pos).verify(rows);
  }
  uint32_t lookup_cap(const server::Sampling& sampling) override {
    (void)sampling;
    if constexpr (HasWideList<Engine>::value) {
      const uint32_t mk = mtp_lookup() ? eng.max_wide_k() : 0;   // 0: no room for the list, lookup_run's own bound
      return mk == 0 ? UINT32_MAX : mk;
    }
    return UINT32_MAX;
  }
  std::vector<uint32_t> step_drafts_or_confirmed(const server::Sampling& sampling, uint32_t k_mtp,
                                                 const Proposer& propose, const DraftChoice& choose,
                                                 const LookupConfirm& confirm) override {
    if constexpr (HasWideList<Engine>::value && HasDraftProbs<Engine>::value) {
      if (!mtp_lookup()) throw std::logic_error("PipelineEngineAdapter::step_drafts_or_confirmed without the 16-row list");
      sample_first(sampling);
      flush_commit();
      const uint32_t x = eng.pending();
      const std::vector<uint32_t> d = propose(x);
      if (!d.empty()) return lookup_run(sampling, x, d);
      // Only store candidates use head confirmation here. Short prompt matches still use the usual head round.
      if (confirm.store_candidate && k_mtp > 0 && k_ >= 2 && eng.max_verify_k() >= 2) {
        const uint32_t cap = std::max(eng.max_wide_k(), std::min(k_, eng.max_verify_k()));
        const auto cand = confirm.store_candidate(cap);
        if (!cand.empty()) {
          if (sampling.greedy) return step_chosen_or_store(sampling, k_mtp, choose, cand, confirm.confirmed);
          eng.draft(2);
          if (eng.draft_ids()[0] == cand[0] && eng.draft_ids()[1] == cand[1]) {
            confirm.confirmed();
            return lookup_run(sampling, x, cand);
          }
        }
      }
      if (!choose) return step_many(sampling, k_mtp);
      return step_chosen(sampling, k_mtp, choose);
    } else {
      (void)sampling, (void)k_mtp, (void)propose, (void)choose, (void)confirm;
      throw std::logic_error("PipelineEngineAdapter::step_drafts_or_confirmed: no 16-row list");
    }
  }
  // One lookup iteration at pos = n, x_n pending, drafts `d`: more than the head's K into the 16-row list where it fits
  // here, else up to K into the head's lists; the host acceptance (greedy: argmax; sampled: the target's draws) and the
  // deferred commit. Returns x and the kept drafts (counted as lookup's).
  template <class E = Engine>
  std::vector<uint32_t> lookup_run(const server::Sampling& sampling, uint32_t x, const std::vector<uint32_t>& d) {
    const bool wide = d.size() > k_ && eng.max_wide_k() > 0;
    const uint32_t k = wide ? std::min<uint32_t>(static_cast<uint32_t>(d.size()), E::kWideK)
                            : std::min<uint32_t>({static_cast<uint32_t>(d.size()), k_, eng.max_verify_k()});
    ++lk_iters_;
    if (k == 0) {   // the last positions of max_len: one plain step
      ++lk_ids_;
      return {step(sampling)};
    }
    const uint32_t n = eng.pos();
    const uint32_t kl = wide ? E::kWideK : k;
    for (uint32_t i = 0; i < kl; ++i) eng.set_draft_input(i, d[std::min(i, k - 1)]);
    if (wide) ++lk_wide_;
    eng.verify(kl);
    pending_pos_ = n;
    server::AcceptResult a{};
    if (sampling.greedy) {
      a = server::accept_greedy(eng.verify_ids(), d.data(), k);
    } else {
      a = accept_rows(sampling, n, x, d, k, rows_);
    }
    return spec_run(n, x, k, a, d, true);
  }

  // --- drafts proposed outside the engine (EngineAdapter::step_drafts) ------------
  uint32_t verify_k() override { return lookup_ ? Engine::kMaxDraft : 0; }

  std::vector<uint32_t> step_drafts(const server::Sampling& sampling, const Proposer& propose) override {
    sample_first(sampling);
    flush_commit();
    const uint32_t x = eng.pending();
    const std::vector<uint32_t> d = propose(x);
    const uint32_t k = std::min<uint32_t>({static_cast<uint32_t>(d.size()), Engine::kMaxDraft,
                                           eng.max_verify_k()});
    ++mtp_iters_at_k[k];
    if (k == 0) return {step(sampling)};   // no match, or the last positions of max_len
    const uint32_t n = eng.pos();
    for (uint32_t i = 0; i < k; ++i) eng.set_draft_input(i, d[i]);
    eng.verify(k);
    pending_pos_ = n;
    server::AcceptResult a{};
    if (sampling.greedy) {
      a = server::accept_greedy(eng.verify_ids(), d.data(), k);
    } else {
      a = accept_rows(sampling, n, x, d, k, rows_ + size_t(Engine::kMaxDraft) * V_);
    }
    return spec_run(n, x, k, a, d);
  }

  // Keep x_n, d_1 .. d_m of the last iteration (EngineAdapter::truncate_to).
  void truncate_to(uint32_t p) override {
    if (!pending_) {
      if (p == eng.pos()) return;
      throw std::logic_error("PipelineEngineAdapter::truncate_to: no speculative run to shorten");
    }
    if (p < pending_pos_ + 1 || p > pending_pos_ + pending_j_ + 1)
      throw std::logic_error("PipelineEngineAdapter::truncate_to: pos " + std::to_string(p) +
                             " is outside the last run [" + std::to_string(pending_pos_ + 1) + ", " +
                             std::to_string(pending_pos_ + pending_j_ + 1) + "]");
    const uint32_t m = p - pending_pos_ - 1;
    row_ = m;
    gen_tokens_ -= pending_j_ - m;
    if (pending_lookup_) lk_ids_ -= pending_j_ - m;   // the lookup share counts kept ids only
    pending_ = false;
    pending_lookup_ = false;
    eng.commit(m, m < pending_j_ ? pending_drafts_[m] : pending_next_);
  }

  bool has_pending() const { return pending_; }   // a run's commit is deferred
  // `defer` (an engine with HasDeferredCommit): the drafter's projection stays pending for the next submit.
  void flush_commit(bool defer = false) {
    if (!pending_) return;
    const common::RoundCommit commit_part;
    pending_ = false;
    row_ = pending_j_;
    pending_lookup_ = false;
    if constexpr (HasDeferredCommit<Engine>::value)
      eng.commit(pending_j_, pending_next_, defer);
    else
      eng.commit(pending_j_, pending_next_);
  }

  // the round costs the DFlash stop prices at (server::LiveCost: the model's table), as EngineAdapter's
  void set_live_costs(server::LiveCost* live) { live_ = live; }

  void seed_key(const server::Sampling& sampling) {
    if (!key_set) {
      key_ = server::noise_key(sampling);
      key_set = true;
    }
  }
  // the request's noise at a row's position (server::Noise)
  server::Noise noise(uint32_t pos) const { return {key_, pos}; }

  // --- the snapshots, forwarded (a deferred commit first, as EngineAdapter) ---------
  uint32_t block() override { return Engine::kBlock; }
  // Qwen3.8's tp pass cuts at the grid point where prefill::prefill_grid holds (l0, or l0-int8 under --deterministic;
  // runtime/prefill_chunks.h): else its restores keep EngineIface's 1
  uint32_t restore_grid() override {
    if constexpr (std::is_same_v<Engine, runtime::TpEngine>)
      return runtime::prefill::prefill_grid(eng.prefill_backend()) ? runtime::kRestoreGrid : 1;
    return runtime::kRestoreGrid;
  }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override { return eng.kv_cache() == runtime::KvCache::Int8 ? 1 : 0; }
  uint64_t drafter_key() override {   // 0 without a drafter
    if constexpr (kTap) return eng.drafter_key();
    return 0;
  }
  void save_state(void* host) override {
    flush_commit();
    eng.save_state(host);
  }
  void load_state(const void* host, uint32_t p) override {
    pending_ = false;
    first_ = false;
    eng.load_state(host, p);
  }
  // EngineAdapter's: the prompt pass's last logits row (fp32, V) then the pending id - read in the prompt-end
  // hook, after both cards' halves merged (tp) have left both. load_head puts the id back
  // on every card and keeps the row on the host for sample_first. What MTP drafts from (the head's hidden row and KV
  // layer) and the DFlash drafter's ring are in the state and the KV already.
  size_t head_bytes() override { return size_t(V_) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<uint8_t*>(host);
    eng.read_logits_into(reinterpret_cast<float*>(h), 1);
    const uint32_t id = eng.pending();
    std::memcpy(h + size_t(V_) * sizeof(float), &id, sizeof(uint32_t));
  }
  void load_head(const void* host) override {
    begin_request();
    const auto* h = static_cast<const uint8_t*>(host);
    std::memcpy(rows_ + size_t(Engine::kMaxDraft) * V_, h, size_t(V_) * sizeof(float));   // sample_into_pending's row
    uint32_t id;
    std::memcpy(&id, h + size_t(V_) * sizeof(float), sizeof(uint32_t));
    eng.set_token(id);
    first_ = first_host_ = true;
    image_at_ = pos();
    gen_start_ = std::chrono::steady_clock::now();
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
  void ingest(const std::vector<uint32_t>& ids) override {
    key_set = false;
    flush_commit();
    eng.ingest(ids);
    row_ = 0;
    first_ = true;
    first_host_ = false;
  }

  // EngineAdapter::sample_first: after a prefill or ingest the pending id is the argmax of the prompt's last row, which
  // the engine leaves in its logits row (read_logits_into(host, 1)); a sampled request draws it from that row.
  // after load_head the row is already on the host (`first_host_`).
  void sample_first(const server::Sampling& sampling) {
    if (!first_) return;
    first_ = false;
    const bool host = std::exchange(first_host_, false);
    if (!sampling.greedy) sample_into_pending(sampling, host);
  }

  // The step's logits row (device 1's, at eng.pos() - 1: the prompt's last or the step's), filtered and drawn at its
  // position as EngineAdapter's sample(); the id replaces the argmax as the pending id on both devices. The key is
  // taken once per request. `host`: the row is in place already (load_head's). Read as candidates where read_top
  // reads them: the same id.
  void sample_into_pending(const server::Sampling& sampling, bool host = false, std::span<const uint32_t> tail = {}) {
    seed_key(sampling);
    const server::Noise n = noise(eng.pos() - 1);
    float* row = rows_ + size_t(Engine::kMaxDraft) * V_;
    if (!host)
      if (const auto top = read_top(sampling, 1)) {
        eng.set_token(server::draw(*top, 0, vocab_used, sampling, n, tail, whole_row(row)));
        return;
      }
    if (!host) eng.read_logits_into(row, 1);
    eng.set_token(server::draw(server::filter_probs(row, vocab_used, sampling, tail), n));
  }

  Engine& eng;
  uint32_t vocab_used;

 private:
  // the batched step over several slots reads and writes a slot's sampler and counters (EngineAdapter's are public)
  template <class E> friend class cli::SlotsEngineT;
  template <class E> friend struct cli::SlotsTraits;
  uint32_t V_;
  float* rows_ = nullptr;   // the engine's pinned rows: q [kMaxDraft][V] then p [kMaxDraft + 1][V]
  uint64_t key_ = 0;   // the request's noise key (seed_key)
  bool key_set = false;
  bool first_ = false;   // the pending id is still the prompt pass's argmax
  bool first_host_ = false;   // that row is in the sample row of rows_ (load_head)
  uint32_t image_at_ = UINT32_MAX;   // ... for the id pending at this position, drawn from it or not (redraw_banned)
  uint32_t gen_tokens_ = 0;
  std::chrono::steady_clock::time_point gen_start_{};
  uint32_t k_ = 0;
  bool lookup_ = false;
  bool df_ = false;   // step_many drafts with the engine's drafter
  bool dflash_lookup_ = false, pending_lookup_ = false;   // prompt lookup inside DFlash
  uint64_t lk_iters_ = 0, lk_drafted_ = 0, lk_accepted_ = 0, lk_ids_ = 0, lk_wide_ = 0;
  bool pending_ = false;
  uint32_t pending_pos_ = 0, pending_j_ = 0, pending_next_ = 0;
  uint32_t row_ = 0;   // with no deferred run: the last verify's or step's logits row of the pending id (redraw_banned)
  std::vector<uint32_t> pending_drafts_;
  std::vector<uint32_t> top_ids_;   // read_top's candidate rows
  std::vector<float> top_logits_;
  std::vector<uint32_t> q_ids_;     // the MTP head's draft rows as candidates (draft_from_top)
  std::vector<float> q_logits_;
  uint64_t mtp_iters = 0, mtp_drafted = 0, mtp_accepted = 0;
  uint64_t pos_tested_[kMaxIterK] = {}, pos_kept_[kMaxIterK] = {};   // since the last prefill, by draft position
  uint64_t mtp_iters_at_k[kMaxIterK + 1] = {};
  server::LiveCost* live_ = nullptr;                              // set_live_costs
  bool stop_ = false;                                             // set_draft_stop
  server::DraftCalib calib_;                                      // the stop's calibration (set_draft_stop's seed)
  uint32_t verified_ = 0;                                         // the last DFlash round's verified drafts
  RoundTimes rt_;                                                 // step_dflash's parts, since the last prefill
};

}  // namespace cli::pp
