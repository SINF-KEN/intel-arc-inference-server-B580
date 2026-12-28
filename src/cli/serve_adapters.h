#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <future>
#include <map>
#include <iterator>
#include <optional>
#include <print>
#include <stdexcept>
#include <utility>
#include <memory>
#include <span>
#include <string>
#include <string_view>
#include <vector>

#include "model/qwen35.h"
#include "runtime/draft_tree.h"
#include "runtime/engine.h"
#include "runtime/prefill_chunks.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/backend.h"
#include "cli/round_times.h"
#include "common/round_parts.h"
#include "server/adaptive_k.h"
#include "server/chat_qwen4.h"
#include "server/deps.h"
#include "server/grammar.h"
#include "server/prefix_cache.h"
#include "l0/memory.h"
#include "server/spec_accept.h"
#include "server/step_k.h"
#include "tokenizer/chat_template.h"
#include "tokenizer/streamer.h"
#include "tokenizer/tokenizer.h"

struct TokAdapter : server::TokIface {
  explicit TokAdapter(const std::string& json) : t(json), path_(json) {}

  std::vector<uint32_t> encode(std::string_view text) override { return t.encode(text, false); }
  std::vector<uint32_t> encode_prompt(std::string_view text) override { return t.encode_extending(text, memo); }
  std::vector<uint32_t> encode_pieces(const std::vector<server::PromptPiece>& pieces, bool reuse) override {
    return server::encode_pieces(t, pieces, reuse ? &piece_memo : nullptr);
  }
  std::string decode(const std::vector<uint32_t>& ids) override { return t.decode(ids, false); }

  struct S : server::StreamerIface {
    explicit S(const tok::Tokenizer& tokenizer) : st(tokenizer) {}

    std::string push(uint32_t id) override { return st.push(id); }
    std::string flush() override { return st.flush(); }

    tok::Streamer st;
  };

  std::unique_ptr<server::StreamerIface> streamer() override { return std::make_unique<S>(t); }
  uint32_t vocab_used() override { return t.vocab_size(); }
  // structured output's token table: a byte-level tokenizer's pieces mapped back to their bytes, its added tokens
  // markers (server::grammar::TokenTable::byte_level); null for any other tokenizer (the server reads decode()).
  std::shared_ptr<const server::grammar::TokenTable> token_table() override {
    std::ifstream in(path_);
    const nlohmann::json j = nlohmann::json::parse(in, nullptr, false);
    if (j.is_discarded()) return nullptr;
    return server::grammar::TokenTable::byte_level(j, t.vocab_size(), [&](uint32_t id) { return t.id_to_token(id); });
  }

  tok::Tokenizer t;
  std::string path_;
  tok::Tokenizer::Memo memo;   // the last prompt's
  server::PieceMemo piece_memo;   // the last prompt's pieces
};

struct TemplateAdapter : server::TemplateIface {
  explicit TemplateAdapter(const std::string& dir) : tmpl(dir) {}
  // the template from `file` ("" = the snapshot's own).
  TemplateAdapter(const std::string& dir, const std::string& file) : tmpl(dir, file) {}

  std::string render(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                     bool enable_thinking) override {
    return tmpl.render(messages, tools, enable_thinking);
  }
  // the request's chat_template_kwargs as template variables (Kolibri-1).
  std::string render_with_kwargs(const nlohmann::ordered_json& messages, const nlohmann::ordered_json& tools,
                                 bool enable_thinking, const nlohmann::json& kwargs) override {
    return tmpl.render(messages, tools, enable_thinking, kwargs);
  }

  chat::Template tmpl;
};

// A chat format that builds its prompt without a Jinja template (Qwen4: server/chat_qwen4.h; Muse: server/chat_muse.h):
// the snapshot's template is not loaded and the server never renders through Minja.
struct NoTemplate : server::TemplateIface {
  std::string render(const nlohmann::ordered_json&, const nlohmann::ordered_json&, bool) override {
    throw std::logic_error("this chat format renders without a chat template");
  }
};

// Host sampling: temperature/top-k/top-p over one
// replay's logits row, keyed and reproducible. The filter (top-k, softmax at
// temperature, top-p, the `vocab_used` mask) is `server::filter_probs`
// (src/server/spec_accept.h), shared with the speculative acceptance rule
// so its rows are filtered exactly as this row is; the draw is the keyed one
// at the row's position (server::draw).
inline uint32_t sample(const float* logits, uint32_t vocab_used, const server::Sampling& s, server::Noise n,
                       std::span<const uint32_t> tail = {}) {
  return server::draw(server::filter_probs(logits, vocab_used, s, tail), n);
}

struct EngineAdapter : server::EngineIface {
  // `imm` and `host_logits` are created ONCE here, not per token: the immediate command list and the readback buffer are reused
  // across every sampled step for the life of the adapter.
  // `mtp_k` > 0 (`b70-serve --spec mtp`) needs an engine with the head loaded.
  // `lookup` (no b70-serve flag selects it now) verifies the server's prompt-lookup drafts
  // through the same verify lists, which the engine captures only with the head loaded.
  // `dflash` (`b70-serve --spec dflash`): draft with the drafter the engine was built with (attached -
  // runtime::Engine::tap_drafter()), `mtp_k` its deepest K (--spec-max, 1..7): step_many() then drafts with it
  // instead of the MTP head - the server's loop, the AdaptiveK policy and truncate_to() are the same. Through the
  // runtime::TapDrafter interface, so this header links nothing of the drafter's.
  // `dflash_lookup` (on under `--spec dflash`): with `dflash`, step_drafts_or_many() on - prompt
  // lookup inside DFlash (server::LookupInDFlash decides; the lookup drafts go through the tap verify list).
  explicit EngineAdapter(runtime::Engine& engine, uint32_t vocab, uint32_t mtp_k = 0,
                         bool lookup = false, bool dflash = false, bool dflash_lookup = false)
      : eng(engine),
        vocab_used(vocab),
        imm(l0::CmdList::immediate(engine.context())),
        host_logits(model::Qwen35::kVocab),
        k_(mtp_k),
        lookup_(lookup),
        df_(dflash ? engine.tap_drafter() : nullptr),
        dflash_lookup_(dflash_lookup) {
    if (dflash_lookup && !dflash) throw std::runtime_error("prompt lookup inside DFlash needs the DFlash drafter");
    if (dflash) {
      if (lookup_) throw std::runtime_error("the DFlash drafter and external prompt-lookup drafts are one proposer each; pick one");
      if (!df_) throw std::runtime_error("--spec dflash: the engine was not built with a drafter");
      if (k_ == 0 || k_ > eng.max_draft())
        throw std::runtime_error("--spec-max " + std::to_string(k_) + ": the drafter verifies K in 1.." +
                                 std::to_string(eng.max_draft()));
    } else if (k_ > runtime::Engine::kMaxDraft) {
      throw std::runtime_error("--spec mtp " + std::to_string(k_) + ": K is 0..3");
    }
    if (k_ > 0 && !df_ && !eng.mtp()) throw std::runtime_error("--spec mtp needs the model's MTP head loaded");
    if (lookup_ && k_ > 0) throw std::runtime_error("external prompt-lookup drafts and the MTP head are one proposer each; pick one");
    // A model without an MTP head has no verify lists.
    if (lookup_ && !eng.mtp())
      throw std::runtime_error("external prompt-lookup drafts need the verify lists, which runtime::Engine "
                               "captures with the MTP head loaded (Qwen3.8); this model has none");
    if (k_ > 0 || lookup_) {
      // Pinned readback rows (pageable costs 2.5x): q [K][V], p [K+1][V] - MTP and lookup at
      // kMaxDraft (3); DFlash's p rows alone, up to [8][V] (its q is the 16-candidate readback).
      spec_logits_ = std::make_unique<l0::Mem>(
          engine.context(), l0::MemKind::Host,
          size_t(std::max<uint32_t>({2 * runtime::Engine::kMaxDraft + 1, kMaxIterK + 1,
                                     runtime::Engine::kWideK + 1})) *   // a wide lookup's p rows
              model::Qwen35::kVocab * sizeof(float));
    }
  }

  // The deepest K any proposer runs (a DFlash block of 16's 15) - the per-K counters' size.
  static constexpr uint32_t kMaxIterK = runtime::Engine::kWideK;

  // A sampled acceptance's p rows [0, rows) of the selected slot's last verify as candidates (server::TopRows: each
  // row's best Engine::kTopLogits ids and their logits, ~0.5 KB a row read back instead of ~1 MB) where the engine
  // reads them and the request's filter allows (server::top_rows_usable: top-k at most kTopLogits, no penalty or one
  // that only lowers logits - a row its candidates cannot decide is then read whole alone, verify_row); nullopt: the
  // caller reads the whole rows (pp::PipelineEngineAdapterT::read_top's rule).
  std::optional<server::TopRows> read_top(const server::Sampling& sampling, uint32_t rows) {
    const uint32_t w = eng.top_logits_width(vocab_used);
    if (w == 0 || !server::top_rows_usable(sampling, runtime::Engine::kTopLogits)) return std::nullopt;
    top_ids_.resize(size_t(rows) * w);
    top_logits_.resize(size_t(rows) * w);
    eng.read_top_logits_into(top_ids_.data(), top_logits_.data(), rows);
    return server::TopRows{top_ids_.data(), top_logits_.data(), w, runtime::Engine::kTopLogits};
  }
  // A row of the last verify read whole into row i of `p` where its candidates cannot decide it (server::WholeRow).
  auto verify_row(float* p) {
    return [this, p](uint32_t i) {
      constexpr size_t V = model::Qwen35::kVocab;
      imm.copy(p + i * V, eng.verify_logits_device() + i * V, V * sizeof(float));
      return static_cast<const float*>(p + i * V);
    };
  }
  // The sampled acceptance over the last verify's rows [0, k] (row 0 at n) for drafts d_1..d_k after x: on the
  // candidates (read_top), else the whole rows read into `p`.
  server::AcceptResult accept_rows(const server::Sampling& sampling, uint32_t n, uint32_t x,
                                   const std::vector<uint32_t>& d, uint32_t k, float* p) {
    seed_key(sampling);
    std::vector<uint32_t> hist{x};
    hist.insert(hist.end(), d.begin(), d.begin() + k);
    if (const auto top = read_top(sampling, k + 1))
      return server::accept_sampled(*top, d.data(), k, vocab_used, sampling, noise(n), hist, verify_row(p));
    constexpr size_t V = model::Qwen35::kVocab;
    imm.copy(p, eng.verify_logits_device(), (k + 1) * V * sizeof(float));
    return server::accept_sampled(p, d.data(), k, vocab_used, V, sampling, noise(n), hist);
  }

  // b70-serve's reconfigure in place (cli/serve_reconfigure.h), between requests: the proposer this adapter was built
  // with at a K up to the one it was built with, or none (every argument 0 / false).
  void set_spec(uint32_t mtp_k, bool lookup, bool dflash, bool dflash_lookup) {
    k_ = mtp_k;
    lookup_ = lookup;
    df_ = dflash ? eng.tap_drafter() : nullptr;
    dflash_lookup_ = dflash_lookup;
  }

  void reset() override {
    pending_ = pending_lookup_ = false;   // the session is discarded; nothing to commit
    first_row_ = nullptr;
    first_host_ = false;
    masked_ = false;
    eng.reset();
  }
  // A request's images (runtime::Engine::set_media; reset() keeps them).
  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  // measurement hook. `src/server` is protected (it has no
  // "generation finished" callback in Deps), so the only place left to time
  // just the generation loop -- prefill excluded, HTTP excluded -- is here,
  // where every request's `prefill()` and `step()` calls actually land. A
  // request's summary line is printed at the START of the NEXT request's
  // prefill() (the earliest point at which this adapter knows the previous
  // one's generation is over: nothing calls prefill() again until the
  // previous request's last step() has returned and a
  // new one has been accepted). One request is therefore always exactly one
  // line, delayed by one request -- the serve benchmark's host-sampling
  // measurement sends one trailing no-op request to flush the last line.
  void prefill(const std::vector<uint32_t>& ids) override {
    prefill_begin();
    eng.prefill(ids);
    prefill_end();
  }
  // prefill()'s bookkeeping around the engine's prompt pass, apart: cli::SlotsEngine runs several slots' chunks as
  // one pass (Engine::prefill_runs) between them.
  void prefill_begin() { begin_request(); }
  void prefill_end() {
    first_row_ = eng.prefill_scratch()->logits.ptr();   // the prompt pass's head writes its own row
    row_ = first_row_;
    gen_start_ = std::chrono::steady_clock::now();
  }

  // A new request (prefill(), or load_head() in its place): the previous one's summary lines, the counters reset.
  void begin_request() {
    key_set = false;   // a new request: its first sampled step takes its key (seed_key)
    first_host_ = false;
    masked_ = false;
    if (gen_tokens_ > 0) {
      const double ms = std::chrono::duration<double, std::milli>(
                            std::chrono::steady_clock::now() - gen_start_)
                            .count();
      std::print(stderr, "gen: {:d} tokens, {:.3f} ms, {:.4f} ms/token\n", gen_tokens_, ms,
                 ms / gen_tokens_);
      std::fflush(stderr);
    }
    if ((k_ > 0 || lookup_) && (mtp_iters > 0 || lk_iters_ > 0)) {
      std::print(stderr,
                 "{}: K {:d}, {:d} iterations, {:d}/{:d} drafts accepted ({:.3f}), iterations at "
                 "K 0/1/2/3: {:d}/{:d}/{:d}/{:d}",
                 lookup_ ? "lookup" : df_ ? "dflash" : "mtp", lookup_ ? runtime::Engine::kMaxDraft : k_,
                 (unsigned long long)mtp_iters, (unsigned long long)mtp_accepted,
                 (unsigned long long)mtp_drafted,
                 mtp_drafted ? double(mtp_accepted) / double(mtp_drafted) : 0.0,
                 (unsigned long long)mtp_iters_at_k[0], (unsigned long long)mtp_iters_at_k[1],
                 (unsigned long long)mtp_iters_at_k[2], (unsigned long long)mtp_iters_at_k[3]);
      if (df_)   // K 4..7 as well
        std::print(stderr, ", K 4/5/6/7: {:d}/{:d}/{:d}/{:d}", (unsigned long long)mtp_iters_at_k[4],
                   (unsigned long long)mtp_iters_at_k[5], (unsigned long long)mtp_iters_at_k[6],
                   (unsigned long long)mtp_iters_at_k[7]);
      if (df_ && eng.max_draft() > 7) {   // a block of 16's K 8..15
        std::print(stderr, ", K 8..15:");
        for (uint32_t k = 8; k <= kMaxIterK; ++k)
          std::print(stderr, "{}{:d}", k == 8 ? " " : "/", (unsigned long long)mtp_iters_at_k[k]);
      }
      if (tree_rounds_) std::print(stderr, ", draft trees {:d}", (unsigned long long)tree_rounds_);
      // the lookup iterations (not in the counts above) and the ids they produced
      if (df_) rt_.print();
      if (dflash_lookup_ || lk_iters_ > 0)
        std::print(stderr, "; lookup: {:d} iterations, {:d}/{:d} drafts accepted, {:d} of {:d} ids",
                   (unsigned long long)lk_iters_, (unsigned long long)lk_accepted_,
                   (unsigned long long)lk_drafted_, (unsigned long long)lk_ids_, gen_tokens_);
      if (lk_wide_ + lk_deep_ + lk_deep64_ > 0)
        std::print(stderr, ", {:d} of them 16 rows wide, {:d} of them 32, {:d} of them 64, {:d} entered on the head's "
                   "confirmation", (unsigned long long)lk_wide_, (unsigned long long)lk_deep_,
                   (unsigned long long)lk_deep64_, (unsigned long long)lk_confirmed_);
      std::print(stderr, "\n");
    }
    mtp_iters = mtp_drafted = mtp_accepted = 0;
    lk_iters_ = lk_drafted_ = lk_accepted_ = lk_ids_ = lk_wide_ = lk_deep_ = lk_deep64_ = lk_confirmed_ = 0;
    for (auto& n : mtp_iters_at_k) n = 0;
    rt_ = {};
    gen_tokens_ = 0;
    flush_commit();
  }

  uint32_t step(const server::Sampling& sampling) override {
    sample_first(sampling);
    flush_commit();
    const uint32_t id = eng.generate(1)[0];
    row_ = eng.buffers().logits.ptr();
    if (!sampling.greedy) sample_into_control(sampling, eng.buffers().logits.ptr(), {&id, 1});   // id: not yet in `seen`
    ++gen_tokens_;
    return id;
  }

  uint32_t max_len() override { return eng.max_len(); }
  uint32_t pos() override { return pending_ ? pending_pos_ + pending_j_ + 1 : eng.pos(); }
  // a deferred run's next id, else cur_token[0] - what step() and every iteration below read as x.
  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (pending_) return pending_next_;
    sample_first(sampling);
    return eng.control()->cur_token[0];
  }

  // --- one speculative iteration ------------------
  //
  // At pos = n with x_n pending: draft(k) -> verify(k) -> accept on the host. Returns
  // x_n, d_1 .. d_j. The commit (pos = n + j + 1, pending = next) is DEFERRED to the
  // next call that touches the engine, so that truncate_to() can still commit fewer
  // (the verify rows' GDN slots and hidden rows stay valid until the next verify).
  uint32_t mtp_k() override { return k_; }

  // `k_req`: the iteration's K, <= mtp_k(); `--spec mtp` varies it per
  // iteration, 0 is one plain step.
  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    sample_first(sampling);
    if (df_) return step_dflash(sampling, k_req);
    flush_commit();
    const uint32_t k = std::min({k_req, k_, eng.max_verify_k()});
    ++mtp_iters_at_k[k];
    if (k == 0) return {step(sampling)};   // K = 0, or the last positions of max_len: plain
    const uint32_t n = eng.pos();
    auto* control = eng.control();
    const uint32_t x = control->cur_token[0];
    server::AcceptResult a{};
    constexpr size_t V = model::Qwen35::kVocab;
    if (sampling.greedy) {
      eng.draft(k);
      eng.verify(k);
      pending_pos_ = n;
      a = server::accept_greedy(eng.verify_ids(), eng.draft_ids().data(), k);
    } else {
      seed_key(sampling);
      float* q = spec_logits_->as<float>();
      float* p = q + runtime::Engine::kMaxDraft * V;
      // draft i drawn from the head's row with verify row i's noise (at n + i), then the target's draws
      std::vector<uint32_t> hist{x};   // the pending id and the drafts so far: what the penalty adds to the seen ids
      // the head's rows as candidates (512 B a draft instead of ~1 MB) where the verify's are read so too
      const uint32_t wq =
          server::top_rows_usable(sampling, runtime::Engine::kTopLogits) ? eng.top_logits_width(vocab_used) : 0;
      q_ids_.resize(size_t(k) * wq);
      q_logits_.resize(size_t(k) * wq);
      const server::TopRows tq{q_ids_.data(), q_logits_.data(), wq, runtime::Engine::kTopLogits};
      eng.draft(k, [&](uint32_t i) {
        if (wq != 0) {
          eng.read_draft_top_logits_into(q_ids_.data() + size_t(i) * wq, q_logits_.data() + size_t(i) * wq, i);
          const auto head_row = [&](uint32_t) {   // the head's row whole where its candidates cannot decide it
            imm.copy(q + i * V, eng.mtp_logits_device() + i * V, V * sizeof(float));
            return static_cast<const float*>(q + i * V);
          };
          hist.push_back(server::sample_draft(tq, i, vocab_used, sampling, noise(n), hist, head_row));
          return hist.back();
        }
        imm.copy(q + i * V, eng.mtp_logits_device() + i * V, V * sizeof(float));
        hist.push_back(server::sample_draft(q + i * V, vocab_used, sampling, noise(n + i), hist));
        return hist.back();
      });
      eng.verify(k);
      pending_pos_ = n;
      if (const auto top = read_top(sampling, k + 1)) {
        a = server::accept_sampled(*top, eng.draft_ids().data(), k, vocab_used, sampling, noise(n), hist,
                                   verify_row(p));
      } else {
        imm.copy(p, eng.verify_logits_device(), (k + 1) * V * sizeof(float));
        a = server::accept_sampled(p, eng.draft_ids().data(), k, vocab_used, V, sampling, noise(n), hist);
      }
    }
    return spec_run(n, x, k, a, eng.draft_ids());
  }

  // the MTP head's drafts chosen one at a time (EngineIface::step_chosen), greedy - the draft lists with
  // the probability (runtime::Engine::draft's `more`).
  bool chooses_drafts() override { return !df_ && k_ > 0 && eng.draft_probs(); }
  std::vector<uint32_t> step_chosen(const server::Sampling& sampling, uint32_t k_req,
                                    const DraftChoice& choose) override {
    if (!sampling.greedy) throw std::logic_error("EngineAdapter::step_chosen: greedy requests only");
    eng.greedy_head(!masked_);
    flush_commit();
    const uint32_t k = std::min({k_req, k_, eng.max_verify_k()});
    if (k == 0) {
      ++mtp_iters_at_k[0];
      return {step(sampling)};
    }
    const uint32_t n = eng.pos();
    const uint32_t x = eng.control()->cur_token[0];
    int v = -1;
    eng.draft(k, {}, [&](uint32_t i, float p) {
      v = choose(i + 1, p);
      return v < 0;
    });
    const uint32_t kv = v < 0 ? static_cast<uint32_t>(eng.draft_ids().size()) : static_cast<uint32_t>(v);
    ++mtp_iters_at_k[kv];
    eng.verify(kv);
    pending_pos_ = n;
    const server::AcceptResult a = server::accept_greedy(eng.verify_ids(), eng.draft_ids().data(), kv);
    return spec_run(n, x, kv, a, eng.draft_ids());
  }

  // The iteration's deferred commit and counters - an MTP or DFlash iteration's, or (`lookup`) a lookup run's: `drafts`'
  // first k are the run, its first a.accepted are kept. Returns x and the kept drafts.
  std::vector<uint32_t> spec_run(uint32_t n, uint32_t x, uint32_t k, const server::AcceptResult& a,
                                 const std::vector<uint32_t>& drafts, bool lookup = false) {
    pending_path_.clear();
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
    }
    return out;
  }

  // --- one DFlash iteration (step_many with the drafter) ------------------------------
  //
  // At pos = n with x_n pending: the drafter's draft list (K drafts into cur_token[1..K], greedy at T = 0 or
  // Gumbel at the request's temperature) -> verify(K) -> accept on the host: greedy, the longest prefix the
  // target's argmax agrees with (output == plain decode); sampled, the target's own draws at the rows
  // (server::accept_sampled: the ids plain steps draw there, distributed as the target's filtered p). The commit is deferred exactly as MTP's
  // (truncate_to may commit fewer) - and it replays the drafter's projection of the committed rows. A v1 drafter
  // (greedy only) serves a sampled request with plain steps.
  std::vector<uint32_t> step_dflash(const server::Sampling& sampling, uint32_t k_req) {
    flush_commit(true);
    uint32_t k = std::min({k_req, k_, eng.max_verify_k()});
    if (!sampling.greedy && !df_->samples()) k = 0;
    verified_ = k;
    if (stop_ && live_ && k > 0) return step_dflash_stopped(sampling, k, true);
    // a K the 16-row list verifies, where the engine holds the tree list (DSpine): the draft on its own, then a tree or
    // the chain (tree_round)
    if (live_ && eng.tree_built() && k >= runtime::DecodeBuffers::kM) return step_dflash_stopped(sampling, k, false);
    ++mtp_iters_at_k[k];
    if (k == 0) return {step(sampling)};
    const uint32_t n = eng.pos();
    auto* control = eng.control();
    const uint32_t x = control->cur_token[0];
    server::AcceptResult a{};
    std::vector<uint32_t> drafts;
    // The drafter's draft pass and the verify are one submission (the verify rides inside draft_with): the round
    // times count both as the verify.
    rt_.begin();
    rt_.drafted();
    if (sampling.greedy) {
      const runtime::dflash::DFlashDraftOut& o =
          df_->draft_with([&](l0::CmdList& list) { eng.verify(k, &list); }, k, 0.0f, 0);
      rt_.verified(k + 1);
      for (uint32_t j = 0; j < k; ++j) drafts.push_back(o.id(j));
      a = server::accept_greedy(eng.verify_ids(), drafts.data(), k);
    } else {
      a = dflash_sampled(sampling, n, x, k, drafts);
    }
    rt_.checked();
    pending_pos_ = n;
    return spec_run(n, x, k, a, drafts);
  }

  // Row j's draft distribution at T over its 16 candidates (server::dflash_q): DSpine's scores are in the raw row's
  // units, its walk draws from softmax(score / rms / T) (df_select.cl DSPINE, DFlashDraftOut::pair_rms), so its q is
  // taken over score / rms; every other drafter's scores as read back.
  server::SparseQ draft_q(const runtime::dflash::DFlashDraftOut& o, uint32_t j, float T) const {
    constexpr uint32_t n = runtime::dflash::DFlashDraftOut::kTopK;
    return df_->wide_block() ? server::dflash_q(o.cand_row(j), o.scores_row(j), o.pair_rms[j], n, T)
                             : server::dflash_q(o.cand_row(j), o.scores_row(j), n, T);
  }

  // The sampled half: the request's key keys the drafter's Gumbel walk (df_select.cl's murmur3 keying: draft j with
  // verify row j's noise), then the target's own draws at the rows (server::accept_sampled): the ids a plain step
  // draws there, whatever the walk drew.
  server::AcceptResult dflash_sampled(const server::Sampling& sampling, uint32_t n, uint32_t x, uint32_t k,
                                       std::vector<uint32_t>& drafts) {
    seed_key(sampling);
    const float T = server::dflash_temperature(sampling);
    const runtime::dflash::DFlashDraftOut& o =
        df_->draft_with([&](l0::CmdList& list) { eng.verify(k, &list); }, k, T, key_);
    rt_.verified(k + 1);
    for (uint32_t j = 0; j < k; ++j) drafts.push_back(o.id(j));
    return accept_rows(sampling, n, x, drafts, k, spec_logits_->as<float>());
  }

  // With the stop (set_draft_stop) the round is two submissions: the draft pass on its own (the pending projection in
  // the same submission, Engine::replay_aux), then of its k drafts the count with the most expected ids per cost
  // verified (server::dflash_stop, as PipelineEngineAdapterT::stop_count): draft j kept with its selector probability
  // (softmax of its 16 scores at the walk's temperature, T 1 greedy) calibrated at its position by the drafts verified
  // so far, priced on the round costs (set_live_costs). Without it (`stop` false) the same two submissions verify all k
  // drafts or a tree.
  std::vector<uint32_t> step_dflash_stopped(const server::Sampling& sampling, uint32_t k, bool stop) {
    const uint32_t n = eng.pos();
    const uint32_t x = eng.control()->cur_token[0];
    float T = 0.0f;
    uint64_t seed = 0;
    if (!sampling.greedy) {   // dflash_sampled's keying
      seed_key(sampling);
      seed = key_;
      T = server::dflash_temperature(sampling);
    }
    rt_.begin();
    const runtime::dflash::DFlashDraftOut& o = df_->draft(eng, k, T, seed);
    const uint32_t drafted = k;
    float p[kMaxIterK];
    for (uint32_t j = 0; j < k; ++j) p[j] = float(draft_q(o, j, T > 0 ? T : 1.0f).prob(o.id(j)));
    const server::MtpCost cost = live_->at(n);
    if (stop) k = verified_ = server::dflash_stop(calib_, cost, p, k);
    if (eng.tree_built() && eng.max_verify_k() >= runtime::Engine::kWideK && drafted >= 2)
      if (auto ids = tree_round(sampling, o, n, x, k, drafted, cost)) return *ids;
    ++mtp_iters_at_k[k];
    std::vector<uint32_t> drafts;
    for (uint32_t j = 0; j < k; ++j) drafts.push_back(o.id(j));
    rt_.drafted();
    eng.verify(k);
    rt_.verified(k + 1);
    pending_pos_ = n;
    server::AcceptResult a{};
    if (sampling.greedy)
      a = server::accept_greedy(eng.verify_ids(), drafts.data(), k);
    else
      a = accept_rows(sampling, n, x, drafts, k, spec_logits_->as<float>());
    rt_.checked();
    if (stop)
      for (uint32_t j = 0; j < k && j <= a.accepted; ++j) calib_.observe(j, p[j], j < a.accepted);   // to the first rejection
    return spec_run(n, x, k, a, drafts);
  }
  // A draft tree in place of the chain (where the engine holds the tree list: DSpine): a best-first tree of 15 nodes
  // from the draft's pairwise table (runtime/draft_tree.h) when its expected ids a round cost beat the chain's of k -
  // both by the drafter's own probabilities (the chain: 1 + its picks' cumulative probabilities), both rounds priced on
  // the round costs (the 16-row list and the tree's own work against k + 1 rows, the same draft). Greedy, the accepted
  // path's ids are the target's argmax down the tree; sampled, the tree's nodes are fixed before the target's rows
  // (the pairwise table's best-first nodes, whatever the walk drew), and the path follows the
  // target's own draws (server::accept_sampled_tree: the ids the plain steps draw). The commit (deferred as the chain's)
  // moves the path's rows to the chain's places. Empty: the chain.
  std::optional<std::vector<uint32_t>> tree_round(const server::Sampling& sampling,
                                                  const runtime::dflash::DFlashDraftOut& o, uint32_t n, uint32_t x,
                                                  uint32_t k, uint32_t drafted, const server::MtpCost& cost) {
    const uint32_t rows = runtime::DecodeScratchDims::kWideM;
    if (cost.verify.size() < rows || cost.draft.size() < drafted) return std::nullopt;
    double chain = 1.0, cum = 0.0, lp[16];
    for (uint32_t j = 0, s = 0; j < k; s = o.chosen_at(j), ++j) {
      runtime::draft_row_logp(o, j, s, lp);
      cum += lp[o.chosen_at(j)];
      chain += std::exp(cum);
    }
    const runtime::DraftTree t = runtime::draft_tree(o, rows - 1, drafted);
    const double draft = cost.draft[drafted - 1];
    if (runtime::tree_expected(t) / (cost.verify[rows - 1] + server::MtpCost::kDSpineTree + draft) <=
        chain / (cost.verify[k] + draft))
      return std::nullopt;
    runtime::tree_desc(eng.control()->tree, t);
    for (uint32_t r = 1; r < rows; ++r) eng.control()->wide_cur[r] = r < t.rows ? t.id[r] : x;
    rt_.drafted();
    eng.verify_tree();
    rt_.verified(rows);
    std::vector<uint8_t> path;
    uint32_t next = 0;
    if (sampling.greedy) {
      path = runtime::tree_accept(t, eng.verify_ids());
      next = eng.verify_ids()[path.back()];
    } else {
      server::TreeAcceptResult r;
      if (const auto top = read_top(sampling, t.rows)) {
        r = server::accept_sampled_tree(*top, t.rows, t.parent, t.id, vocab_used, sampling, noise(n), x,
                                        verify_row(spec_logits_->as<float>()));
      } else {
        constexpr size_t V = model::Qwen35::kVocab;
        float* pl = spec_logits_->as<float>();
        imm.copy(pl, eng.verify_logits_device(), t.rows * V * sizeof(float));
        r = server::accept_sampled_tree(pl, t.rows, t.parent, t.id, vocab_used, V, sampling, noise(n), x);
      }
      path = std::move(r.path);
      next = r.next_token;
    }
    std::vector<uint32_t> drafts;
    for (size_t d = 1; d < path.size(); ++d) drafts.push_back(t.id[path[d]]);
    const server::AcceptResult a{uint32_t(drafts.size()), next};
    rt_.checked();
    ++tree_rounds_;
    std::vector<uint32_t> out = spec_run(n, x, uint32_t(drafts.size()), a, drafts);
    mtp_drafted += t.rows - 1 - drafts.size();   // spec_run counted the path; the tree drafted every node
    pending_path_ = path;
    return out;
  }
  // the drafts the last round verified (the policy observes those)
  uint32_t drafted(uint32_t k) override { return df_ && stop_ ? std::min(k, verified_) : k; }
  // the DFlash round's stop (step_dflash_stopped) on or off, calibrated from `seed` (the model's drafter's measured rates)
  void set_draft_stop(bool on, const server::DraftCalib::SeedTable& seed) {
    stop_ = on;
    calib_ = server::DraftCalib{seed, 100.0};
  }
  bool drafts_deepest() override { return df_ && stop_; }

  // --- one iteration over drafts proposed outside the engine (prompt lookup) -----
  //
  // At pos = n with x_n pending: propose(x_n) -> d_1..d_k written to cur_token[1..k] (the
  // verify list's inputs; Engine::draft writes the same slots) -> verify(k) -> accept on the
  // host (greedy: argmax; sampled: the target's draws) -> the commit deferred as above.
  uint32_t verify_k() override { return lookup_ ? runtime::Engine::kMaxDraft : 0; }

  std::vector<uint32_t> step_drafts(const server::Sampling& sampling,
                                    const Proposer& propose) override {
    sample_first(sampling);
    flush_commit();
    auto* control = eng.control();
    const uint32_t x = control->cur_token[0];
    const std::vector<uint32_t> d = propose(x);
    const uint32_t k = std::min<uint32_t>({static_cast<uint32_t>(d.size()),
                                           runtime::Engine::kMaxDraft, eng.max_verify_k()});
    ++mtp_iters_at_k[k];
    if (k == 0) return {step(sampling)};   // no match, or the last positions of max_len
    const uint32_t n = eng.pos();
    for (uint32_t i = 0; i < k; ++i) control->cur_token[1 + i] = d[i];
    eng.verify(k);
    pending_pos_ = n;
    server::AcceptResult a{};
    if (sampling.greedy) {
      a = server::accept_greedy(eng.verify_ids(), d.data(), k);
    } else {
      a = accept_rows(sampling, n, x, d, k, spec_logits_->as<float>() + runtime::Engine::kMaxDraft * model::Qwen35::kVocab);
    }
    return spec_run(n, x, k, a, d);
  }

  // --- prompt lookup inside DFlash (prompt lookup inside DFlash) --------------------------
  //
  // At pos = n with x_n pending: propose(x_n) (server::LookupInDFlash over the server's matcher). Lookup drafts
  // d_1..d_k (k <= --spec-max, the engine's max_verify_k) go into cur_token[1..k] - the drafter's draft list is NOT
  // run - and through the TAP verify list (Engine::verify(k) with a drafter), then the host acceptance (greedy: argmax;
  // sampled: the target's draws, server::accept_sampled) and the deferred commit, whose Engine::commit replays the
  // drafter's projection of the committed rows exactly as after a DFlash iteration: the ring stays current and the exit
  // to DFlash is warm. No drafts: one DFlash iteration at k (step_dflash). The verify list's GEMM / attention binding
  // is the engine's (the M >= 2 lists are rebound there; nothing here depends on which kernels they bind).
  uint32_t dflash_window() override { return dflash_lookup_ ? df_->window() : 0; }
  uint32_t drafter_ring() override { return df_ ? df_->window() : 0; }

  std::vector<uint32_t> step_drafts_or_many(const server::Sampling& sampling, uint32_t k_dflash,
                                            const Proposer& propose) override {
    if (!dflash_lookup_) throw std::logic_error("EngineAdapter::step_drafts_or_many without prompt lookup inside DFlash");
    sample_first(sampling);
    flush_commit();
    auto* control = eng.control();
    const uint32_t x = control->cur_token[0];
    const std::vector<uint32_t> d = propose(x);
    if (d.empty()) return step_dflash(sampling, k_dflash);
    return lookup_run(sampling, x, d);
  }

  // --- prompt lookup inside MTP (under `--spec auto` / `mtp`) ----------------------------------------------
  //
  // step_drafts_or_many's lookup iteration on the MTP head's verify lists (M <= kMaxDraft + 1 = 4: K <= 3 lookup
  // drafts, the head's --spec-max): the head's draft lists are not run, the verify rewrites the head's KV and hidden
  // at n-1 .. n+k-1 as an MTP verify does, so the next MTP iteration drafts from the same state as after an MTP
  // iteration that kept the same ids. No drafts: one MTP iteration - step_chosen (the per-step choice) when the server
  // passes `choose`, step_many otherwise.
  bool mtp_lookup() override { return !df_ && k_ > 0; }

  std::vector<uint32_t> step_drafts_or_chosen(const server::Sampling& sampling, uint32_t k_mtp,
                                              const Proposer& propose, const DraftChoice& choose) override {
    return step_drafts_or_confirmed(sampling, k_mtp, propose, choose, {});
  }

  // lookup runs of up to 15 drafts in the engine's wide verify list (runtime::Engine::kWideK), and
  // lookup entered on a short match the head confirms (EngineIface::step_drafts_or_confirmed): with a candidate, the
  // head drafts as step_chosen does but its first two drafts are compared with the candidate before `choose` answers
  // (the answers are then given in order, only when the drafts disagree); agreement verifies the candidate.
  uint32_t lookup_wide_k() override { return mtp_lookup() && eng.wide_built() ? runtime::Engine::kWideK : 0; }
  // the widest list (32 or 64 rows), unless B70_SPEC_LOOKUP_ROWS keeps the runs narrower (Engine::widest_k).
  uint32_t lookup_deep_k() override {
    return mtp_lookup() && eng.widest_k() > runtime::Engine::kWideK ? eng.widest_k() : 0;
  }

  uint32_t lookup_cap(const server::Sampling& sampling) override {
    if (!mtp_lookup() || !eng.wide_built()) return UINT32_MAX;
    const uint32_t mk = eng.max_wide_k();   // 0 (no room for a wide list): lookup_run's own bound
    return mk == 0 ? UINT32_MAX : sampling.greedy && !masked_ ? mk : std::min(mk, runtime::Engine::kWideK);
  }

  std::vector<uint32_t> step_drafts_or_confirmed(const server::Sampling& sampling, uint32_t k_mtp,
                                                 const Proposer& propose, const DraftChoice& choose,
                                                 const LookupConfirm& confirm) override {
    if (!mtp_lookup()) throw std::logic_error("EngineAdapter::step_drafts_or_confirmed without the MTP head");
    sample_first(sampling);
    flush_commit();
    const uint32_t x = eng.control()->cur_token[0];
    const std::vector<uint32_t> d = propose(x);
    if (!d.empty()) return lookup_run(sampling, x, d);
    const uint32_t k = std::min({k_mtp, k_, eng.max_verify_k()});
    if (!choose && !sampling.greedy) {
      if (confirm.store_candidate && k > 0 && k_ >= 2 && eng.max_verify_k() >= 2) {
        const auto cand = confirm.store_candidate(std::max(eng.max_wide_k(), k));
        if (!cand.empty()) {
          eng.draft(2);
          if (eng.draft_ids()[0] == cand[0] && eng.draft_ids()[1] == cand[1]) {
            ++lk_confirmed_;
            confirm.confirmed();
            return lookup_run(sampling, x, cand);
          }
        }
      }
      return step_many(sampling, k_mtp);
    }
    std::vector<uint32_t> cand;
    if (k > 0 && k_ >= 2 && eng.max_verify_k() >= 2) {
      if (choose && confirm.candidate && eng.max_wide_k() > 0) cand = confirm.candidate();
      if (cand.empty() && confirm.store_candidate)
        cand = confirm.store_candidate(std::max(eng.max_wide_k(), k));
    }
    if (cand.empty())
      return choose ? step_chosen(sampling, k_mtp, choose) : step_many(sampling, k_mtp);
    // step_chosen with the comparison first: up to max(k, 2) drafts; `choose` answers in order for the drafts it covers
    // (j <= k), deferred past the first while the head agrees with the candidate.
    const uint32_t n = eng.pos();
    const uint32_t kd = std::max<uint32_t>(k, 2);
    float p[runtime::Engine::kMaxDraft] = {};
    int v = -1;
    uint32_t asked = 0;
    bool agree = false;
    eng.draft(kd, {}, [&](uint32_t i, float pi) {
      p[i] = pi;
      const std::vector<uint32_t>& dr = eng.draft_ids();
      if (i == 0 && dr[0] == cand[0]) return true;   // the second draft decides
      if (i == 1 && dr[0] == cand[0] && dr[1] == cand[1]) {
        agree = true;
        return false;
      }
      for (; choose && asked <= i && asked < k && v < 0; ++asked) v = choose(asked + 1, p[asked]);
      return v < 0 && i + 1 < kd;
    });
    if (agree) {
      ++lk_confirmed_;
      confirm.confirmed();
      return lookup_run(sampling, x, cand);
    }
    const uint32_t kv = v < 0 ? std::min<uint32_t>(k, static_cast<uint32_t>(eng.draft_ids().size()))
                              : static_cast<uint32_t>(v);
    ++mtp_iters_at_k[kv];
    eng.verify(kv);
    pending_pos_ = n;
    const server::AcceptResult a = server::accept_greedy(eng.verify_ids(), eng.draft_ids().data(), kv);
    return spec_run(n, x, kv, a, eng.draft_ids());
  }

  // One lookup iteration at pos = n, x_n pending, drafts `d` (the proposer's): d_1..d_k (k <= --spec-max, the
  // engine's max_verify_k) into cur_token[1..k], the verify, the host acceptance (greedy: argmax; sampled: the
  // point-mass rule) and the deferred commit; returns x and the kept drafts (counted as lookup's, lk_*).
  std::vector<uint32_t> lookup_run(const server::Sampling& sampling, uint32_t x, const std::vector<uint32_t>& d) {
    auto* control = eng.control();
    // more drafts than the head's lists take go to the wide list (15 rows of drafts; a shorter run is
    // padded with its last draft - the padding sits past the drafts the acceptance reads, so it never changes a kept
    // id or the row after them). More than 15 go to the narrowest of the 32- and 64-row lists that holds
    // them and that Engine::max_wide_k allows at this position (greedy requests: a sampled one reads every row's
    // logits back, and its readback holds 16 rows).
    const bool wide = d.size() > k_ && eng.max_wide_k() > 0;
    const uint32_t mk = sampling.greedy && !masked_ ? eng.max_wide_k() : runtime::Engine::kWideK;
    const uint32_t kl = d.size() > runtime::Engine::kDeepK32 && mk == runtime::Engine::kDeepK64 ? runtime::Engine::kDeepK64
                        : d.size() > runtime::Engine::kWideK && mk >= runtime::Engine::kDeepK32 ? runtime::Engine::kDeepK32
                                                                                                : runtime::Engine::kWideK;
    const uint32_t k = wide ? std::min<uint32_t>(static_cast<uint32_t>(d.size()), kl)
                            : std::min<uint32_t>({static_cast<uint32_t>(d.size()), k_, eng.max_verify_k()});
    ++lk_iters_;
    if (k == 0) {   // the last positions of max_len: one plain step
      ++lk_ids_;
      return {step(sampling)};
    }
    const uint32_t n = eng.pos();
    if (wide) {
      uint32_t* const cur = kl == runtime::Engine::kWideK ? control->wide_cur : control->deep_cur;
      for (uint32_t i = 0; i < kl; ++i) cur[1 + i] = d[std::min(i, k - 1)];
      eng.verify(kl);
      ++(kl == runtime::Engine::kWideK ? lk_wide_ : kl == runtime::Engine::kDeepK32 ? lk_deep_ : lk_deep64_);
    } else {
      for (uint32_t i = 0; i < k; ++i) control->cur_token[1 + i] = d[i];
      eng.verify(k);
    }
    pending_pos_ = n;
    server::AcceptResult a{};
    if (sampling.greedy) {
      a = server::accept_greedy(eng.verify_ids(), d.data(), k);
    } else {
      a = accept_rows(sampling, n, x, d, k, spec_logits_->as<float>());   // p rows 0..k (k + 1 <= 16: the readback's room)
    }
    return spec_run(n, x, k, a, d, true);
  }

  // Keep x_n, d_1 .. d_m of the last iteration (pos = n + m + 1), pending d_{m+1} (or the
  // accepted run's next id when m = j): the session is what m + 1 plain steps leave.
  void truncate_to(uint32_t p) override {
    eng.flush_projection();
    if (!pending_) {
      if (p == eng.pos()) return;
      throw std::logic_error("EngineAdapter::truncate_to: no speculative run to shorten");
    }
    if (p < pending_pos_ + 1 || p > pending_pos_ + pending_j_ + 1)
      throw std::logic_error("EngineAdapter::truncate_to: pos " + std::to_string(p) +
                             " is outside the last run [" + std::to_string(pending_pos_ + 1) +
                             ", " + std::to_string(pending_pos_ + pending_j_ + 1) + "]");
    const uint32_t m = p - pending_pos_ - 1;
    gen_tokens_ -= pending_j_ - m;
    if (pending_lookup_) lk_ids_ -= pending_j_ - m;   // the lookup share counts kept ids only
    pending_ = false;
    pending_lookup_ = false;
    row_ = verify_row(pending_path_.empty() ? m : pending_path_[m]);
    if (!pending_path_.empty())
      eng.commit_tree({pending_path_.begin(), pending_path_.begin() + m + 1}, m < pending_j_ ? pending_drafts_[m] : pending_next_);
    else
      eng.commit(m, m < pending_j_ ? pending_drafts_[m] : pending_next_);
    pending_path_.clear();
  }

  void flush_commit(bool defer_projection = false) {
    const common::RoundCommit commit_part;
    if (pending_) {
      row_ = verify_row(pending_path_.empty() ? pending_j_ : pending_path_.back());
      pending_ = false;
      pending_lookup_ = false;
      if (!pending_path_.empty())
        eng.commit_tree(pending_path_, pending_next_, defer_projection);
      else
        eng.commit(pending_j_, pending_next_, defer_projection);
      pending_path_.clear();
    }
    if (!defer_projection) eng.flush_projection();
  }

  // EngineIface::redraw_banned: the pending id - a deferred run's next id (its verify row, or the tree path's last), after
  // truncate_to the cut row's draft, else the last step's or the prompt's (row_) - redrawn from its own logits row with
  // the mask when banned. From the first call on, the request's verifies run the full head (the candidate pass writes
  // 2-bit scores) and its lookup runs stay within the rows a sampled request reads, so a greedy request with a ban
  // keeps the device path and its drafter.
  bool redraws_banned() override { return true; }
  void redraw_banned(const server::Sampling& masked) override {
    masked_ = true;
    uint32_t& id = pending_ ? pending_next_ : eng.control()->cur_token[0];
    if (std::ranges::find(*masked.banned, id) == masked.banned->end()) return;
    const void* row = pending_ ? verify_row(pending_path_.empty() ? pending_j_ : pending_path_.back()) : row_;
    if (row != nullptr) imm.copy(host_logits.data(), row, model::Qwen35::kVocab * sizeof(float));
    id = server::draw(server::filter_probs(host_logits.data(), vocab_used, masked), noise(pos() - 1));
  }
  const void* verify_row(uint32_t r) const { return eng.verify_logits_device() + size_t(r) * model::Qwen35::kVocab; }

  // the round costs the DFlash stop prices at (server::LiveCost: the model's table)
  void set_live_costs(server::LiveCost* live) { live_ = live; }

  void seed_key(const server::Sampling& sampling) {
    if (!key_set) {
      key_ = server::noise_key(sampling);
      key_set = true;
    }
  }
  // the request's noise at a row's position (server::Noise)
  server::Noise noise(uint32_t pos) const { return {key_, pos}; }

  // snapshot calls, forwarded. With MTP a
  // speculative run's commit may still be deferred: a save or a replay commits it first
  // (the request-end snapshot follows a run the server kept whole), a restore discards it
  // as reset() does.
  uint32_t block() override { return runtime::Engine::kBlock; }
  // the 64-grid where Engine::prefill cuts there (prefill::prefill_grid: l0, or l0-int8 under --deterministic), else
  // EngineIface's 1
  uint32_t restore_grid() override {
    return runtime::prefill::prefill_grid(eng.prefill_backend()) ? runtime::kRestoreGrid : 1;
  }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override { return eng.kv_cache() == runtime::KvCache::Int8 ? 1 : 0; }
  // the engine's drafter (its ring rides in save_state), 0 without one.
  uint64_t drafter_key() override { return eng.tap_drafter() ? eng.tap_drafter()->key() : 0; }
  void save_state(void* host) override {
    flush_commit();
    eng.save_state(host);
  }
  void load_state(const void* host, uint32_t p) override {
    pending_ = pending_lookup_ = false;
    first_row_ = nullptr;
    first_host_ = false;
    masked_ = false;
    eng.load_state(host, p);
  }
  // the prompt pass's last logits row (fp32, kVocab) then cur_token[0] - read in the prompt-end hook, where
  // the prefill has left both. load_head puts the id back and keeps the row on the host for sample_first.
  size_t head_bytes() override { return size_t(model::Qwen35::kVocab) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<uint8_t*>(host);
    imm.copy(h, eng.prefill_scratch()->logits.ptr(), size_t(model::Qwen35::kVocab) * sizeof(float));
    std::memcpy(h + size_t(model::Qwen35::kVocab) * sizeof(float), &eng.control()->cur_token[0], sizeof(uint32_t));
  }
  void load_head(const void* host) override {
    begin_request();
    const auto* h = static_cast<const uint8_t*>(host);
    std::memcpy(host_logits.data(), h, size_t(model::Qwen35::kVocab) * sizeof(float));
    std::memcpy(&eng.control()->cur_token[0], h + size_t(model::Qwen35::kVocab) * sizeof(float), sizeof(uint32_t));
    first_host_ = true;
    row_ = nullptr;   // host_logits holds it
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
    first_host_ = false;
    flush_commit();
    eng.ingest(ids);
    first_row_ = eng.buffers().logits.ptr();   // the decode replay's row
    row_ = first_row_;
  }

  // The first id after a prefill or ingest: the prompt pass left the argmax of its last row in cur_token[0]. A
  // sampled request draws it from that row instead (`first_row_`: the prefill's own logits, or the replay's after an
  // ingest), before pending_id() or the first step reads it - so sampling applies from the first generated id on.
  // after load_head the row is already on the host (`first_host_`).
  void sample_first(const server::Sampling& sampling) {
    eng.greedy_head(sampling.greedy && !masked_);   // a greedy request needs only the verify rows' argmax
    if (first_host_) {
      first_host_ = false;
      if (!sampling.greedy) {
        seed_key(sampling);
        eng.control()->cur_token[0] = sample(host_logits.data(), vocab_used, sampling, noise(eng.pos() - 1));
      }
      return;
    }
    if (!first_row_) return;
    const void* row = first_row_;
    first_row_ = nullptr;
    if (!sampling.greedy) sample_into_control(sampling, row);
  }

  // Reads back the replay's fp32 logits row (`eng.buffers().logits`, [1][
  // model::Qwen35::kVocab] = 993 KB), samples over the first `vocab_used` of
  // them, and writes the sampled id into `cur_token[0]` -- exactly the ingest
  // protocol `Control` already supports -- so the NEXT
  // `generate(1)` embeds it and returns it as the following step's pending
  // id. `generate(1)` above already returned the id the *previous* step
  // sampled; this call replaces the argmax the device just wrote for the
  // step after this one.
  //
  // The key is taken once per REQUEST, lazily, on the request's first sampled token: the request's `seed` if it gave
  // one, else a random one (server::noise_key). prefill() and ingest() re-arm it - every request begins with one of
  // them and nothing calls them mid-generation - so the same seeded request draws the
  // same ids however long the server has run, and an unseeded one never reuses an earlier request's key. The row is
  // the one at eng.pos() - 1 (the prompt's last, or the step's), drawn at that position.
  //
  // Where the request's filter is exact on them (read_top's rule) only the row's best kTopLogits ids and logits are
  // read back (0.5 KB), and the same id is drawn from them.
  void sample_into_control(const server::Sampling& sampling, const void* row, std::span<const uint32_t> tail = {}) {
    seed_key(sampling);
    const server::Noise n = noise(eng.pos() - 1);
    if (server::top_rows_usable(sampling, runtime::Engine::kTopLogits))
      if (const uint32_t w = eng.top_logits_width(vocab_used)) {
        top_ids_.resize(w);
        top_logits_.resize(w);
        eng.read_top_logits_at(static_cast<const float*>(row), 1, top_ids_.data(), top_logits_.data());
        const auto whole = [&](uint32_t) {
          imm.copy(host_logits.data(), row, model::Qwen35::kVocab * sizeof(float));
          return static_cast<const float*>(host_logits.data());
        };
        eng.control()->cur_token[0] = server::draw(
            server::TopRows{top_ids_.data(), top_logits_.data(), w, runtime::Engine::kTopLogits}, 0, vocab_used,
            sampling, n, tail, whole);
        return;
      }
    imm.copy(host_logits.data(), row, model::Qwen35::kVocab * sizeof(float));
    const uint32_t id = sample(host_logits.data(), vocab_used, sampling, n, tail);
    eng.control()->cur_token[0] = id;
  }

  runtime::Engine& eng;
  uint32_t vocab_used;
  l0::CmdList imm;
  std::vector<float> host_logits;
  uint64_t key_ = 0;     // the request's noise key (seed_key)
  bool key_set = false;
  const void* first_row_ = nullptr;   // the last prompt row's logits while the first id is the prompt pass's argmax
  // with no deferred run, the pending id's logits row on the device (redraw_banned); null: host_logits (load_head)
  const void* row_ = nullptr;
  bool masked_ = false;   // the request redraws banned ids (redraw_banned): its verifies run the full head
  bool first_host_ = false;           // that row is in host_logits (load_head)
  uint32_t gen_tokens_ = 0;
  std::chrono::steady_clock::time_point gen_start_{};
  // Speculative decoding.
  uint32_t k_ = 0;
  bool lookup_ = false;                    // step_drafts() on
  runtime::TapDrafter* df_ = nullptr;   // step_many() drafts with it (the engine's drafter)
  bool dflash_lookup_ = false;          // step_drafts_or_many() on
  bool stop_ = false;                   // set_draft_stop
  uint32_t verified_ = 0;               // the drafts the last DFlash round verified
  server::DraftCalib calib_;            // the stop's calibration (set_draft_stop's seed)
  bool pending_lookup_ = false;         // the pending run was a lookup verify
  uint64_t lk_iters_ = 0, lk_drafted_ = 0, lk_accepted_ = 0, lk_ids_ = 0;   // since the last prefill
  uint64_t lk_wide_ = 0, lk_confirmed_ = 0;   // lookup iterations on the wide list, entered confirmed
  uint64_t lk_deep_ = 0;                      // lookup iterations on the 32-row list
  uint64_t lk_deep64_ = 0;                    // on the 64-row list
  std::unique_ptr<l0::Mem> spec_logits_;   // pinned q rows then p rows, MTP and lookup
  std::vector<uint32_t> top_ids_;   // read_top's candidate rows
  std::vector<float> top_logits_;
  std::vector<uint32_t> q_ids_;     // the MTP head's draft rows as candidates (read_draft_top_logits_into)
  std::vector<float> q_logits_;
  bool pending_ = false;
  uint32_t pending_pos_ = 0, pending_j_ = 0, pending_next_ = 0;
  std::vector<uint32_t> pending_drafts_;
  std::vector<uint8_t> pending_path_;   // a draft tree's committed path (tree_round), empty after a chain
  uint64_t tree_rounds_ = 0;
  uint64_t mtp_iters = 0, mtp_drafted = 0, mtp_accepted = 0;   // since the last prefill
  uint64_t mtp_iters_at_k[kMaxIterK + 1] = {};  // step_many calls per K
  cli::RoundTimes rt_;                           // step_dflash's parts, since the last prefill
  server::LiveCost* live_ = nullptr;   // set_live_costs
};

// the prefix cache's pinned host memory. l0::MemKind::HostLocked allocations of the
// whole budget at server start (~100 ms per GiB to allocate, too slow
// per entry), carved first-fit in 64 KiB units with coalescing frees. Host-resident and
// device-visible, so the engine's snapshot copies run at 12-14 GB/s.
//
// The budget is kPiece allocations, not one. On two cards the runtime gives the
// second card a dma-buf import of the first card's allocation and maps it there at the first
// copy that needs it. The kernel builds that mapping from one scatterlist segment per
// physically contiguous run (up to 4 GiB each) and the IOMMU pads a segment that would cross
// a 4 GiB boundary of the mapping; when two long runs sit there, the padding overflows the
// 32-bit segment length, the map fails, xe reports EBUSY and the runtime retries the bind
// forever. An allocation of at most 4 GiB never crosses such a boundary.
//
// A piece without allocations goes back to the system when the machine is short of memory (PrefixCache::ease) and is
// taken again later, each on a thread of its own: 2 GiB take the system a while, and the requests go on meanwhile.
struct PinnedAlloc : server::HostAlloc {
  static constexpr size_t kUnit = size_t(64) << 10;
  static constexpr size_t kPiece = size_t(2) << 30;
  // Piece i's free space is keyed from i * kStride: the unit between pieces is never free, so a
  // coalescing free never joins two pieces.
  static constexpr size_t kStride = kPiece + kUnit;
  PinnedAlloc(l0::Context& ctx, size_t bytes) : ctx_(ctx) {
    for (size_t left = bytes / kUnit * kUnit; left > 0;) {
      const size_t n = left < kPiece ? left : kPiece;
      free_[pieces_.size() * kStride] = n;
      pieces_.push_back({std::make_unique<l0::Mem>(ctx, l0::MemKind::HostLocked, n, kUnit), n, 0});
      bytes_ += n;
      left -= n;
    }
  }
  size_t size() const { return bytes_; }
  void* alloc(size_t bytes) override {
    const size_t n = (bytes + kUnit - 1) / kUnit * kUnit;
    for (auto it = free_.begin(); it != free_.end(); ++it) {
      if (it->second < n) continue;
      const size_t off = it->first, len = it->second;
      free_.erase(it);
      if (len > n) free_[off + n] = len - n;
      Piece& p = pieces_[off / kStride];
      ++p.live;
      return p.mem->as<uint8_t>() + off % kStride;
    }
    return nullptr;
  }
  void free(void* p, size_t bytes) override {
    const size_t n = (bytes + kUnit - 1) / kUnit * kUnit;
    const size_t i = region_of(p);
    --pieces_[i].live;
    size_t off = i * kStride + size_t(static_cast<uint8_t*>(p) - pieces_[i].mem->as<uint8_t>()), len = n;
    auto next = free_.lower_bound(off);
    if (next != free_.end() && next->first == off + len) {
      len += next->second;
      next = free_.erase(next);
    }
    if (next != free_.begin()) {
      auto prev = std::prev(next);
      if (prev->first + prev->second == off) {
        off = prev->first;
        len += prev->second;
        free_.erase(prev);
      }
    }
    free_[off] = len;
  }

  size_t regions() const override { return pieces_.size(); }
  size_t held_bytes() const override { return bytes_; }
  size_t region_of(const void* p) const override {
    const auto* q = static_cast<const uint8_t*>(p);
    size_t i = 0;
    while (!pieces_[i].mem || q < pieces_[i].mem->as<uint8_t>() || q >= pieces_[i].mem->as<uint8_t>() + pieces_[i].bytes) ++i;
    return i;
  }
  size_t region_live(size_t r) const override { return pieces_[r].live; }
  size_t region_bytes(size_t r) const override { return pieces_[r].mem ? pieces_[r].bytes : 0; }
  void give_back(size_t r) override {
    free_.erase(r * kStride);
    bytes_ -= pieces_[r].bytes;
    move_ = std::async(std::launch::async, [m = std::move(pieces_[r].mem)]() mutable {
      m.reset();
      return std::unique_ptr<l0::Mem>();
    });
  }
  bool take_back() override {
    if (moving()) return false;
    if (move_.valid()) {   // the piece asked for before, or none after a give_back or a refusal
      std::unique_ptr<l0::Mem> m = move_.get();
      if (m) {
        pieces_[coming_].mem = std::move(m);
        bytes_ += pieces_[coming_].bytes;
        free_[coming_ * kStride] = pieces_[coming_].bytes;
        return true;
      }
    }
    for (coming_ = 0; coming_ < pieces_.size() && pieces_[coming_].mem; ++coming_) {
    }
    if (coming_ == pieces_.size()) return false;
    move_ = std::async(std::launch::async, [this, n = pieces_[coming_].bytes]() -> std::unique_ptr<l0::Mem> {
      try {
        return std::make_unique<l0::Mem>(ctx_, l0::MemKind::HostLocked, n, kUnit);
      } catch (const std::exception&) {   // the system has none after all
        return nullptr;
      }
    });
    return false;
  }
  bool moving() override {
    return move_.valid() && move_.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
  }

 private:
  struct Piece {
    std::unique_ptr<l0::Mem> mem;   // null: given back
    size_t bytes = 0, live = 0;     // its size, its allocations
  };
  l0::Context& ctx_;
  std::vector<Piece> pieces_;
  size_t bytes_ = 0;                // of the pieces held
  std::map<size_t, size_t> free_;   // offset (piece i's from i * kStride) -> length
  std::future<std::unique_ptr<l0::Mem>> move_;   // a piece on its way back to the system, or coming
  size_t coming_ = 0;               // the piece take_back() asked for
};
