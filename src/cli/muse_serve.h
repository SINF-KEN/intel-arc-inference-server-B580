#pragma once
// Muse Glimmer 1.5 behind b70-serve - runtime::muse::MuseEngine as a server::EngineIface.
// Pure header (no Level Zero types named) so host tests and b70-serve share the same adapter.
#include <algorithm>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <memory>
#include <numeric>
#include <optional>
#include <print>
#include <span>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "cli/behind_rule.h"
#include "cli/round_times.h"
#include "cli/spec_round.h"
#include "loader/loader.h"
#include "loader/snapshot.h"
#include "model/muse15.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/draft_deeper.h"
#include "runtime/draft_tree.h"
#include "runtime/kv_pool.h"
#include "runtime/muse/muse_sizes.h"
#include "runtime/prefill_chunks.h"
#include "server/batch_engine.h"
#include "server/deps.h"
#include "server/draft_round.h"
#include "server/spec_accept.h"

namespace cli::muse {

inline constexpr uint64_t kMuse15StoreKey = 0x4D555345'31350000ull;
inline constexpr const char* kDflashRepo = "meta-models/Muse-Glimmer-1.5-30B-INT4-assistant";

inline bool is_muse15(const std::string& path) {
  try {
    const auto dir = loader::resolve_snapshot(path);
    return model::is_muse15_model_type(loader::model_type_of(loader::read_json(dir + "config.json")));
  } catch (const std::exception&) {
    return false;
  }
}

// What Muse Glimmer 1.5's steps take, ms, on one card and on each of two (muse_verify_rows_bitwise_test --time, l0-int8): the
// planner's start, by context depth: lists of 1 to 32 rows, one request's draft pass, the shared pass of 16 and 32 rows.
// one_launch: the shared pass of 32 rows where the drafter's linears take its rows in one launch
// (MuseDFlash::linear_rows), 8 requests at 3 drafts each: 7.92 ms 4,096 deep and 8.11 at 32,768 on one card (10.73 and
// 10.75 in two launches of 16), 5.37 and 5.44 on each of two (6.80 and 6.92).
inline server::StepFigures step_figures(bool tp, bool one_launch = false) {
  if (one_launch) {
    server::StepFigures f = step_figures(tp);
    for (auto& at : f.at) at.shared[5] = tp ? (at.depth <= 4096 ? 5.37 : 5.44) : (at.depth <= 4096 ? 7.92 : 8.11);
    return f;
  }
  if (tp)
    return {{{4096, {16.37, 16.8, 17.3, 18.3, 21.6, 30.1}, 3.56, {0, 0, 0, 0, 4.0, 7.0}},
             {32768, {16.87, 17.3, 17.8, 19.2, 23.0, 35.1}, 3.56, {0, 0, 0, 0, 4.0, 7.1}},
             {131072, {18.82, 19.1, 18.9, 21.0, 26.2, 48.1}, 3.59, {0, 0, 0, 0, 4.1, 7.1}},
             {262144, {21.09, 21.3, 20.2, 23.1, 30.3, 65.4}, 3.59, {0, 0, 0, 0, 4.1, 7.1}}}};
  return {{{4096, {28.2, 28.5, 28.9, 30.2, 33.8, 43.5}, 5.21, {0, 0, 0, 0, 5.6, 10.4}},
           {32768, {28.72, 29.1, 29.9, 31.9, 36.9, 54.9}, 5.23, {0, 0, 0, 0, 5.7, 10.5}},
           {131072, {30.86, 31.1, 32.1, 35.5, 43.5, 83.4}, 5.23, {0, 0, 0, 0, 5.7, 10.4}},
           {262144, {33.75, 33.8, 35.1, 40.4, 52.6, 121.0}, 5.23, {0, 0, 0, 0, 5.7, 10.4}}}};
}
// Whether rounds may verify draft trees: the build has their kernels, and B70_DFLASH_TREE is not off.
template <class Engine>
bool drafts_trees(const Engine& eng) {
  return (eng.takes_trees(8) || eng.takes_trees(16)) && trees_on();
}
// The planner of a server's rounds on this engine, one for all its requests. It learns: a verify row has the plain step's
// bits on every list.
template <class Engine>
server::RoundPlanner round_planner(const Engine& eng) {
  return {step_figures(eng.is_tp(), eng.draft_one_launch()),
          [&eng, trees = drafts_trees(eng)](uint32_t rows, bool tree) -> uint32_t {
            if (rows == 1 && !tree) return 1;
            for (uint32_t m = tree ? 8 : 2; m <= eng.max_rows(); m *= 2)
              if (rows <= m && (!tree || (trees && eng.takes_trees(m)))) return m;
            return 0;
          },
          /*learns=*/true};
}

// The rows of the engine's last step or verify as a sampled request reads them: each row's candidates where the build
// holds the kernel and the request's sampling is decided on them (server::top_rows_usable), else whole.
template <class Engine>
class SampledRows {
 public:
  SampledRows(Engine& engine, uint32_t vocab) : eng_(engine), vocab_(vocab) {}
  // before a step: whether a request of it will read candidates
  void expect(bool some) { eng_.rows_top(some); }
  bool takes(const server::Sampling& s) const {
    return !s.greedy && eng_.top_width() != 0 && server::top_rows_usable(s, Engine::kTopLogits);
  }
  // server::accept_sampled over the step's rows from r0 on: `run` the pending id and its drafts, at `n`'s positions
  server::AcceptResult accept(const server::Sampling& s, uint32_t r0, std::span<const uint32_t> run, server::Noise n) {
    const uint32_t rows = uint32_t(run.size());
    return over(
        s, r0, rows,
        [&](const server::TopRows& top, server::WholeRow whole) {
          return server::accept_sampled(top, run.data() + 1, rows - 1, vocab_, s, n, run, whole);
        },
        [&](const float* all) {
          return server::accept_sampled(all, run.data() + 1, rows - 1, vocab_, vocab_, s, n, run);
        });
  }
  // The kept path of a tree whose rows start at r0, and the id after it: the target's argmax down the tree (`argmax` of
  // its rows) for a greedy request, its draws (server::accept_sampled_tree) for a sampled one.
  server::TreeAcceptResult accept_tree(const server::Sampling& s, uint32_t r0, const runtime::DraftTree& t,
                                       const uint32_t* argmax, server::Noise n) {
    if (s.greedy) {
      std::vector<uint8_t> path = runtime::tree_accept(t, argmax);
      const uint32_t next = argmax[path.back()];
      return {std::move(path), next};
    }
    return over(
        s, r0, t.rows,
        [&](const server::TopRows& top, server::WholeRow whole) {
          return server::accept_sampled_tree(top, t.rows, t.parent, t.id, vocab_, s, n, t.id[0], whole);
        },
        [&](const float* all) {
          return server::accept_sampled_tree(all, t.rows, t.parent, t.id, vocab_, vocab_, s, n, t.id[0]);
        });
  }

 private:
  // Rows [r0, r0 + rows) as `s` reads them: by_top their candidates with a way to one whole row, or by_row all of them.
  template <class ByTop, class ByRow>
  auto over(const server::Sampling& s, uint32_t r0, uint32_t rows, ByTop&& by_top, ByRow&& by_row) {
    const uint32_t w = eng_.top_width();
    if (whole_.size() < size_t(rows) * vocab_) whole_.resize(size_t(rows) * vocab_);
    if (takes(s)) {
      ids_.resize(size_t(rows) * w);
      logits_.resize(ids_.size());
      if (eng_.read_top_rows(r0, rows, ids_.data(), logits_.data()))
        return by_top(server::TopRows{ids_.data(), logits_.data(), w, Engine::kTopLogits}, [&](uint32_t i) {
          float* row = whole_.data() + size_t(i) * vocab_;
          eng_.read_rows(r0 + i, 1, row);
          return static_cast<const float*>(row);
        });
    }
    eng_.read_rows(r0, rows, whole_.data());
    return by_row(whole_.data());
  }

  Engine& eng_;
  uint32_t vocab_;
  std::vector<uint32_t> ids_;
  std::vector<float> logits_, whole_;
};

template <class Engine>
struct MuseEngineAdapterT : server::EngineIface {
  static constexpr uint32_t kMaxK = 15;   // 16-row DFlash 2 block: 1 anchor + up to 15 drafts
  static constexpr uint32_t kLookupWindow = runtime::muse::kDflashRing;   // 2048-token DFlash ring

  MuseEngineAdapterT(Engine& engine, uint32_t vocab, uint32_t spec_k = 0)
      : eng(engine), vocab_(vocab), host_logits_(vocab), rows_(engine, vocab), k_(spec_k) {
    if (k_ > kMaxK)
      throw std::runtime_error("--spec-max " + std::to_string(k_) + ": Muse Glimmer 1.5's DFlash 2 drafter verifies 1..15");
    if (k_ > 0 && !eng.drafter())
      throw std::runtime_error("Muse Glimmer 1.5 DFlash 2 drafter is not loaded");
  }

  // What of a round's drafts is verified (server/round_planner.h); without one every draft asked for is, as a chain.
  // `deepest`: a drafting round proposes the deepest block whatever K the policy asks - a one-request server's rule
  // (drafts_deepest). The scheduler of several requests holds a row to the K it asked for.
  void set_planner(server::RoundPlanner* planner, bool deepest = true) {
    planner_ = planner;
    deepest_ = planner && deepest;
  }
  void set_lookup(bool on) { lookup_ = on; }

  void reset() override {
    pending_ = false;
    eng.reset();
    fresh_ = false;
    head_host_ = false;
    key_set_ = false;
  }

  void set_media(std::shared_ptr<const runtime::PromptMedia> m) override { eng.set_media(std::move(m)); }

  void prefill(const std::vector<uint32_t>& ids) override {
    prompt_begins();
    prompt_read(eng.prefill(ids));
  }
  // The prompt pass run by the caller (a pass over several requests): before it, and after the head that ends the prompt.
  void prompt_begins() {
    report();
    flush_commit();
    key_set_ = false;
  }
  void prompt_read(uint32_t next) {
    next_ = next;
    fresh_ = true;
    head_host_ = false;
    gen_start_ = std::chrono::steady_clock::now();
  }

  std::optional<uint32_t> pending_id(const server::Sampling& sampling) override {
    if (pending_) return pending_next_;
    settle_first(sampling);
    return next_;
  }

  uint32_t step(const server::Sampling& sampling) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t id = next_;
    const uint32_t at = eng.position();
    if (at < eng.max_len()) {
      rows_.expect(rows_.takes(sampling));
      next_ = eng.step(id, at);
      if (!sampling.greedy) {
        seed_key(sampling);
        next_ = rows_.accept(sampling, 0, {&id, 1}, noise(at)).next_token;
      }
    }
    ++gen_tokens_;
    return id;
  }

  void ingest(const std::vector<uint32_t>& ids) override {
    flush_commit();
    key_set_ = false;
    for (size_t i = 0; i < ids.size(); ++i) {
      next_ = eng.step(ids[i], eng.position());
      if (i + 1 == ids.size()) eng.read_logits(host_logits_);
    }
    fresh_ = true;
    head_host_ = true;
  }

  uint32_t max_len() override { return eng.max_len(); }
  bool state_lost() override {
    if constexpr (requires { eng.state_lost(0u); }) return eng.state_lost(0);   // the two-card engines, one request
    else return false;
  }
  uint32_t pos() override { return pending_ ? pending_pos_ + pending_j_ + 1 : eng.position(); }

  // --- DFlash 2 speculative decoding ---
  uint32_t mtp_k() override { return k_; }
  // Where a round proposes the deepest block (set_planner), the drafts verified may exceed the K asked.
  uint32_t drafted(uint32_t k) override { return planner_ ? verified_ : std::min(k, verified_); }
  bool drafts_deepest() override { return k_ > 0 && deepest_; }
  uint32_t dflash_window() override { return lookup_ && k_ > 0 ? kLookupWindow : 0; }
  uint32_t drafter_ring() override { return k_ > 0 ? kLookupWindow : 0; }
  uint64_t drafter_key() override { return eng.drafter_key(); }

  std::vector<uint32_t> step_drafts_or_many(const server::Sampling& sampling, uint32_t k_draft,
                                            const Proposer& propose) override {
    flush_commit();
    settle_first(sampling);
    std::vector<uint32_t> d = propose(next_);
    if (d.empty()) return step_many(sampling, k_draft);
    verified_ = 0;
    const uint32_t n = eng.position();
    const uint32_t left = eng.max_len() > n ? eng.max_len() - n : 0;
    const uint32_t room = left > 1 ? std::min(kMaxK, left - 1) : 0;
    if (d.size() > room) d.resize(room);
    if (d.empty()) return {step(sampling)};
    ++lookup_iters_;
    rt_.begin();
    rt_.drafted();
    return verify_run(sampling, n, std::move(d), /*from_dflash=*/false);
  }

  std::vector<uint32_t> step_many(const server::Sampling& sampling, uint32_t k_req) override {
    flush_commit();
    settle_first(sampling);
    const uint32_t n = eng.position();
    const uint32_t left = eng.max_len() > n ? eng.max_len() - n : 0;
    const uint32_t room = left > 1 ? std::min(kMaxK, left - 1) : 0;
    // The planner verifies what of the block is likely to be kept, so a one-request server drafts the deepest one.
    if (deepest_ && k_req > 0) k_req = k_;
    uint32_t k = std::min({k_req, k_, room});
    if (k > 0 && planner_ && !planner_->drafts(1, n)) k = 0;
    verified_ = k;
    if (k == 0) {
      ++iters_at_k_[0];
      const Clock::time_point t = Clock::now();
      const uint32_t id = step(sampling);
      if (planner_) planner_->costs.timed(server::Step::Chain, 1, 1, n, ms_since(t));
      return {id};
    }
    const float T = draft_temperature(sampling);
    uint64_t seed = 0;
    if (!sampling.greedy) {
      seed_key(sampling);
      seed = key_;
    }
    rt_.begin();
    const Clock::time_point begun = Clock::now();
    const runtime::dflash::DFlashDraftOut& o = eng.propose(next_, k, T, seed);
    const double drafting = ms_since(begun);
    rt_.drafted();
    if (!planner_) {
      std::vector<uint32_t> drafts(k);
      for (uint32_t j = 0; j < k; ++j) drafts[j] = o.id(j);
      return verify_run(sampling, n, std::move(drafts), /*from_dflash=*/true);
    }
    planner_->costs.timed(server::Step::Draft, 1, 1, n, drafting);
    const Clock::time_point planned = Clock::now();
    server::DraftRound round(*planner_, {0});
    round.drafted(0, o, eng.draft_pairs(), k, tree_room(eng, eng.active_slot(), n, k, room), T, noise(n));
    const server::RoundPlanner::Plan& plan = round.plan(kMaxK + 1, n, drafting);
    verified_ = round.depth(0);
    const bool tree = round.trees();
    if (round.rows(0) == 1) {
      ++iters_at_k_[0];
      const uint32_t id = step(sampling);
      planner_->costs.timed(server::Step::Chain, 1, 1, n, ms_since(planned));
      planner_->wrote(1, n, 1, ms_since(begun));
      return {id};
    }
    rows_.expect(rows_.takes(sampling));
    std::vector<typename Engine::RowRun> run{{eng.active_slot(), round.ids(0, next_), {}}};
    if (tree) run[0].parent = round.parent(0);
    const std::vector<uint32_t> pred = eng.verify_rows(run);
    planner_->costs.timed(round.step(), round.list(), 1, n, ms_since(planned));
    rt_.verified(round.rows(0));
    server::TreeAcceptResult a = rows_.accept_tree(sampling, 0, round.tree(0), pred.data(), noise(n));
    rt_.checked();
    tree_iters_ += tree;
    std::vector<uint32_t> kept = round.kept(0, a.path);
    planner_->wrote(1, n, uint32_t(kept.size()) + 1, ms_since(begun));
    pending_path_ = tree ? std::move(a.path) : std::vector<uint8_t>{};
    const uint32_t accepted = uint32_t(kept.size());
    return verified_run(next_, n, plan.n[0], {accepted, a.next_token}, std::move(kept), /*from_dflash=*/true);
  }

  void truncate_to(uint32_t p) override {
    if (!pending_) {
      if (p == eng.position()) return;
      throw std::logic_error("MuseEngineAdapter::truncate_to: no speculative run to shorten");
    }
    if (p < pending_pos_ + 1 || p > pending_pos_ + pending_j_ + 1)
      throw std::logic_error("MuseEngineAdapter::truncate_to: pos " + std::to_string(p) + " is outside the last run");
    const uint32_t m = p - pending_pos_ - 1;
    gen_tokens_ -= pending_j_ - m;
    pending_ = false;
    commit(m + 1);
    next_ = m < pending_j_ ? pending_drafts_[m] : pending_next_;
  }

  void flush_commit() {
    if (!pending_) return;
    pending_ = false;
    commit(pending_j_ + 1);
    next_ = pending_next_;
  }

  // --- prefix cache snapshots ---
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return eng.restore_grid_on() ? runtime::kRestoreGrid : 1; }
  size_t state_bytes() override { return eng.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng.kv_bytes(n); }
  uint64_t kv_form() override {
    return kMuse15StoreKey | (eng.pf_w4a8() ? 1ull : 0ull) | (eng.is_tp() ? 2ull : 0ull);
  }
  void save_state(void* host) override {
    flush_commit();
    eng.save_state(host);
  }
  void load_state(const void* host, uint32_t p) override {
    pending_ = false;
    eng.load_state(host, p);
    fresh_ = false;
    head_host_ = false;
  }
  void save_kv(uint32_t b, uint32_t e, void* host) override {
    flush_commit();
    eng.save_kv(b, e, host);
  }
  void load_kv(uint32_t b, uint32_t e, const void* host) override { eng.load_kv(b, e, host); }
  size_t head_bytes() override { return size_t(vocab_) * sizeof(float) + sizeof(uint32_t); }
  void save_head(void* host) override {
    auto* h = static_cast<std::byte*>(host);
    eng.read_logits({reinterpret_cast<float*>(h), vocab_});
    const uint32_t id = eng.head_id();
    std::memcpy(h + size_t(vocab_) * sizeof(float), &id, sizeof(id));
  }
  void load_head(const void* host) override {
    report();
    key_set_ = false;
    const auto* h = static_cast<const std::byte*>(host);
    std::memcpy(host_logits_.data(), h, size_t(vocab_) * sizeof(float));
    std::memcpy(&next_, h + size_t(vocab_) * sizeof(float), sizeof(next_));
    fresh_ = true;
    head_host_ = true;
    gen_start_ = std::chrono::steady_clock::now();
  }

  void report() {
    if (iters_ > 0 || lookup_iters_ > 0) {
      std::print(stderr, "dflash: K <= {:d}, {:d} iterations, {:d}/{:d} drafts accepted ({:.3f}), {:.3f} ids/verify",
                 k_, (unsigned long long)iters_, (unsigned long long)accepted_, (unsigned long long)drafted_,
                 drafted_ ? double(accepted_) / double(drafted_) : 0.0,
                 iters_ ? 1.0 + double(accepted_) / double(iters_) : 0.0);
      if (tree_iters_ > 0) std::print(stderr, ", {:d} of a draft tree", (unsigned long long)tree_iters_);
      if (lookup_iters_ > 0) std::print(stderr, ", {:d} lookup rounds", (unsigned long long)lookup_iters_);
      rt_.print();
      std::print(stderr, "\n");
    }
    rt_ = {};
    iters_ = accepted_ = drafted_ = lookup_iters_ = tree_iters_ = 0;
    for (auto& c : iters_at_k_) c = 0;
    if (gen_tokens_ == 0) return;
    const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - gen_start_).count();
    std::print(stderr, "gen: {:d} tokens, {:.3f} ms, {:.4f} ms/token ({:.2f} t/s)\n", gen_tokens_, ms,
               ms / gen_tokens_, ms > 0.0 ? double(gen_tokens_) * 1000.0 / ms : 0.0);
    std::fflush(stderr);
    gen_tokens_ = 0;
  }

  void set_pending_next(uint32_t id) {
    next_ = id;
    fresh_ = false;
    head_host_ = false;
  }
  uint32_t next_token() const { return next_; }
  void note_gen(uint32_t n) { gen_tokens_ += n; }
  void note_spec(uint32_t k, uint32_t accepted, uint32_t emitted, bool tree = false) {
    tree_iters_ += tree;
    if (k > 0) {
      ++iters_;
      ++iters_at_k_[k];
      drafted_ += k;
      accepted_ += accepted;
    }
    gen_tokens_ += emitted;
  }
  void prepare_key(const server::Sampling& sampling) { seed_key(sampling); }
  uint64_t request_key() const { return key_; }
  server::Noise noise_at(uint32_t pos) const { return noise(pos); }
  bool has_pending() const { return pending_; }

  Engine& eng;

 private:
  std::vector<uint32_t> verify_run(const server::Sampling& sampling, uint32_t n, std::vector<uint32_t> drafts,
                                   bool from_dflash) {
    const uint32_t x = next_;
    const uint32_t k = uint32_t(drafts.size());
    std::vector<uint32_t> rows;
    rows.reserve(size_t(k) + 1);
    rows.push_back(x);
    rows.insert(rows.end(), drafts.begin(), drafts.end());
    server::AcceptResult a{};
    rows_.expect(rows_.takes(sampling));
    const std::vector<uint32_t> pred = eng.verify_spec_greedy(rows);
    rt_.verified(k + 1);
    if (sampling.greedy) {
      a = server::accept_greedy(pred.data(), drafts.data(), k);
    } else {
      seed_key(sampling);
      a = rows_.accept(sampling, 0, rows, noise(n));
    }
    rt_.checked();
    pending_path_.clear();
    return verified_run(x, n, k, a, std::move(drafts), from_dflash);
  }

  // The state after a verify at n of k drafts or nodes: `drafts` begins with the kept ones.
  std::vector<uint32_t> verified_run(uint32_t x, uint32_t n, uint32_t k, const server::AcceptResult& a,
                                     std::vector<uint32_t> drafts, bool from_dflash) {
    pending_ = true;
    pending_pos_ = n;
    pending_j_ = a.accepted;
    pending_next_ = a.next_token;
    pending_drafts_ = std::move(drafts);
    if (from_dflash) {
      ++iters_;
      ++iters_at_k_[k];
      drafted_ += k;
      accepted_ += a.accepted;
    }
    std::vector<uint32_t> out;
    out.reserve(size_t(a.accepted) + 1);
    out.push_back(x);
    out.insert(out.end(), pending_drafts_.begin(), pending_drafts_.begin() + a.accepted);
    gen_tokens_ += uint32_t(out.size());
    return out;
  }

  // the first `rows` rows of the last run: a chain's, or those on a tree's kept path
  void commit(uint32_t rows) {
    if (pending_path_.empty()) {
      eng.commit_rows({{eng.active_slot(), rows, 0}});
      return;
    }
    pending_path_.resize(rows);
    eng.commit_rows({{eng.active_slot(), rows, 0, std::exchange(pending_path_, {})}});
  }

  using Clock = std::chrono::steady_clock;
  static double ms_since(Clock::time_point t) { return std::chrono::duration<double, std::milli>(Clock::now() - t).count(); }

  void seed_key(const server::Sampling& sampling) {
    if (!key_set_) {
      key_ = server::noise_key(sampling);
      key_set_ = true;
    }
  }

  server::Noise noise(uint32_t pos) const { return {key_, pos}; }

  uint32_t draw(const server::Sampling& sampling, const float* row, uint32_t at,
                std::span<const uint32_t> tail = {}) {
    seed_key(sampling);
    return server::draw(server::filter_probs(row, vocab_, sampling, tail), noise(at));
  }

  void settle_first(const server::Sampling& sampling) {
    if (!fresh_) return;
    fresh_ = false;
    if (sampling.greedy) return;
    if (!head_host_) eng.read_logits(host_logits_);
    head_host_ = false;
    const uint32_t at = eng.position() ? eng.position() - 1 : 0;
    next_ = draw(sampling, host_logits_.data(), at);
  }

  uint32_t vocab_;
  std::vector<float> host_logits_;
  SampledRows<Engine> rows_;
  uint64_t key_ = 0;
  bool key_set_ = false;
  uint32_t next_ = 0;
  bool fresh_ = false;
  bool head_host_ = false;
  uint32_t k_ = 0;
  uint32_t verified_ = 0;
  server::RoundPlanner* planner_ = nullptr;
  bool deepest_ = false;
  bool lookup_ = false;
  bool pending_ = false;
  uint32_t pending_pos_ = 0, pending_j_ = 0, pending_next_ = 0;
  std::vector<uint32_t> pending_drafts_;
  std::vector<uint8_t> pending_path_;   // the kept path's rows after a draft tree, empty after a chain
  uint32_t gen_tokens_ = 0;
  std::chrono::steady_clock::time_point gen_start_{};
  uint64_t iters_ = 0, drafted_ = 0, accepted_ = 0, lookup_iters_ = 0, tree_iters_ = 0;
  uint64_t iters_at_k_[kMaxK + 1] = {};
  RoundTimes rt_;
};

// What the scheduler asks MuseSlotsEngineT about its prompt calls. `e`: the engine, or a test's values in its place
// (tests/cli/prompt_calls_test.cc). A call's prompts share one pass and pay its fixed cost once: on two cards 24 new ids
// take 48 ms to read, and so do 51.
template <class Engine>
struct MusePromptCalls {
  // On two cards a call spans two blocks, so its two chunks in flight are a block each: every chunk unpacks the context's
  // keys and values once, and calls of one block in two halves take 38 ms longer each over 31k ids. Without the restore grid
  // the prompt's last block end is a snapshot point too: a next turn restarts at most a block back.
  static uint32_t cut(const auto& e, uint32_t pos, uint32_t remaining, bool hooked) {
    const bool grid = e.restore_grid_on();
    return runtime::prefill_chunk_rows(pos, remaining, Engine::kPfC, hooked, Engine::kBlock,
                                       /*wide_stride=*/e.is_tp(), /*tail=*/grid ? 0 : 1, grid);
  }
  // Beside decoding requests a call reads this many rows and ends at a multiple of 64 positions: a row's bits depend on
  // its position alone, but for l0-int8's split attention, which no chunk above split_rows() takes. One card's `l0` pass
  // reads 256 rows in 200 to 230 ms up to 32k ids, 80 % of its widest calls' speed; past 448 it unpacks each weight
  // first, and 512 rows take twice as long. The others read 512 in 160 to 270 ms.
  static uint32_t cut_rows(const auto& e) { return e.pf_w4a8() || e.is_tp() ? 512 : 256; }
  static uint32_t min_pass_rows(const auto& e) {
    return e.pf_w4a8() && !e.restore_grid_on() ? runtime::muse::split_rows(e.is_tp() ? 2 : 1) + runtime::kRestoreGrid : 0;
  }
};

// Several requests on one Muse Glimmer 1.5 engine (b70-serve --max-num-seqs, up to runtime::muse::max_seqs), their global
// layers' K/V on its page pool:
// - A lone active row delegates to its slot's MuseEngineAdapterT (the ids of --max-num-seqs 1, at most the K asked).
// - Multiple active rows pack into ONE MuseEngine::verify_rows pass (M in {2, 4, 8, 16}), reading the 13.67 GB weights
//   once across all concurrent requests (plain batched decode or batched DFlash 2, row_budget; 32 rows where the build
//   holds the linears' forms for them).
template <class Engine>
class MuseSlotsEngineT final : public server::BatchEngineIface {
 public:
  using Adapter = MuseEngineAdapterT<Engine>;

  MuseSlotsEngineT(Engine& engine, uint32_t vocab, uint32_t spec_k, bool hooked)
      : eng_(engine), rows_(engine, vocab), spec_k_(spec_k), hooked_(hooked), bpend_(engine.slots()),
        saving_(engine.slots(), false),
        state_saving_(engine.slots(), false) {
    adapters_.reserve(engine.slots());
    for (uint32_t s = 0; s < engine.slots(); ++s)
      adapters_.push_back(std::make_unique<Adapter>(engine, vocab, spec_k));
  }

  Adapter& adapter(uint32_t slot) { return *adapters_.at(slot); }
  // What of the requests' drafts a step verifies, a lone request's too; without one every draft dealt is. An engine
  // of one request drafts its deepest block.
  void set_planner(server::RoundPlanner* planner) {
    for (auto& a : adapters_) a->set_planner(planner, /*deepest=*/slots() == 1);
    planner_ = planner;
  }

  // Prompt lookup inside the drafter: on an engine of one request (a step of several verifies the drafter's drafts).
  void set_lookup(bool on) {
    if (slots() == 1) adapters_[0]->set_lookup(on);
  }
  uint32_t dflash_window() override { return slots() == 1 ? adapters_[0]->dflash_window() : 0; }
  uint32_t drafter_ring() override { return adapters_[0]->drafter_ring(); }
  bool drafts_deepest() override { return planner_ != nullptr; }

  uint32_t slots() override { return eng_.slots(); }
  uint32_t max_len() override { return eng_.max_len(); }
  uint32_t slot_max_len(uint32_t) override { return eng_.max_len(); }
  uint32_t kv_pool_pages() override { return eng_.kv_pool_pages(); }
  uint32_t pages_free() override { return eng_.pages_free(); }
  uint32_t pages_held(uint32_t slot) override { return eng_.pages_held(slot); }
  bool take_pages(uint32_t slot, uint32_t upto) override { return eng_.take_pages(slot, upto); }
  bool keep_pages(uint32_t slot, uint32_t upto) override {
    saved(slot);   // the copies of its last snapshot read the rows
    flush_slot(slot);
    eng_.select_slot(slot);
    eng_.keep_pages(upto);
    return true;
  }
  bool share_page(uint32_t slot, uint32_t index, uint32_t from) override {
    // A page is shared whole. The donor's last run is committed first: its position is then past the run's rows, which
    // the private copy a later write makes of the page copies with those below the position, and a kept tree path's
    // rows are moved to their places (draft_end). The request the restore works on is selected again.
    if (bpend_[from].on ? !bpend_[from].made : adapters_[from]->has_pending()) {
      flush_slot(from);
      draft_end();
      eng_.select_slot(slot);
    }
    return eng_.share_page(slot, index, from);
  }
  bool borrow_pages(uint32_t) override { return eng_.borrow_pages(); }
  bool give_back_pages(uint32_t) override { return eng_.give_back_pages(); }
  uint32_t pages_borrowed(uint32_t) override { return eng_.pages_borrowed(); }
  uint32_t kv_pool_ceiling(uint32_t) override { return eng_.kv_pool_ceiling(); }
  uint32_t pages_in_last(uint32_t slot) override { return eng_.pages_in_last(slot); }
  const char* pool_lender() override { return "the prompt pass's weight copies"; }

  uint32_t pos(uint32_t slot) override {
    if (bpend_[slot].on) return bpend_[slot].pos + bpend_[slot].accepted + 1;
    eng_.select_slot(slot);
    return adapters_[slot]->pos();
  }

  bool state_lost(uint32_t slot) override {
    if constexpr (requires { eng_.state_lost(slot); }) return eng_.state_lost(slot);
    else return false;
  }
  void reset(uint32_t slot) override {
    saved(slot);
    bpend_[slot].on = false;
    try {
      draft_end();
    } catch (const std::exception&) {   // the draft's requests have no valid state: the call that next needs one says so
    }
    std::erase_if(ahead_, [&](const Ahead& a) { return a.slot == slot; });
    eng_.select_slot(slot);
    adapters_[slot]->reset();
  }

  // every slot emptied, then the memory the pool grew into back with the prompt pass's weight copies
  void reset_to_load() override {
    for (uint32_t s = 0; s < slots(); ++s) reset(s);
    while (eng_.give_back_pages()) {
    }
  }

  void set_media(uint32_t slot, std::shared_ptr<const runtime::PromptMedia> m) override {
    eng_.select_slot(slot);
    adapters_[slot]->set_media(std::move(m));
  }

  void set_hooked(bool on) override { hooked_ = on; }

  using Calls = MusePromptCalls<Engine>;
  uint32_t prefill_cut(uint32_t, uint32_t pos, uint32_t remaining) override {
    return Calls::cut(eng_, pos, remaining, hooked_);
  }
  bool walks_on() override { return eng_.is_tp(); }   // two cards' chunks run into each other
  bool pass_snaps() override { return true; }
  void snap_view(uint32_t slot, bool on) override {
    eng_.select_slot(slot);
    eng_.snap_view(on);
  }
  uint32_t cut_rows() override { return Calls::cut_rows(eng_); }
  uint32_t min_pass_rows() override { return Calls::min_pass_rows(eng_); }
  uint32_t pass_rows() override { return Engine::kPfC; }

  void prefill(const std::vector<Chunk>& chunks) override {
    ways_.beside();
    flush_all();
    std::vector<typename Engine::PromptRun> runs;
    for (const Chunk& ch : chunks) {
      state_saved(ch.slot);
      if (ch.replay) continue;
      eng_.select_slot(ch.slot);
      adapters_[ch.slot]->prompt_begins();
      runs.push_back({ch.slot, {ch.ids, ch.n}, ch.cut_end, ch.reach, ch.last, ch.snap, ch.walk});
    }
    // a walk may end before its chunk does: no head then
    const uint32_t walk_to = !chunks.empty() && chunks[0].walk ? eng_.position_of(chunks[0].slot) + chunks[0].n : 0;
    if (!runs.empty()) eng_.prefill_runs(runs);
    for (const Chunk& ch : chunks) {
      if (ch.replay) {
        eng_.select_slot(ch.slot);
        adapters_[ch.slot]->ingest({ch.ids, ch.ids + ch.n});
      } else if (ch.last && ch.walk && eng_.position_of(ch.slot) != walk_to) {
        continue;
      } else if (ch.last) {
        adapters_[ch.slot]->prompt_read(eng_.prefill_head(ch.slot));
        if (ch.head) adapters_[ch.slot]->save_head(ch.head);
      }
      if (ch.last && ch.sampling) (void)adapters_[ch.slot]->pending_id(*ch.sampling);
    }
  }

  std::optional<uint32_t> pending_id(uint32_t slot, const server::Sampling& sampling) override {
    if (bpend_[slot].on) return bpend_[slot].next_id;
    eng_.select_slot(slot);
    return adapters_[slot]->pending_id(sampling);
  }

  std::vector<uint32_t> step_batch(const std::vector<Row>& rows) override {
    for (const Row& r : rows) state_saved(r.slot);
    flush_all();
    if (rows.empty()) return {};
    ways_.beside();
    if (rows.size() == 1) {
      eng_.select_slot(rows[0].slot);
      return {adapters_[rows[0].slot]->step(*rows[0].sampling)};
    }
    std::vector<uint32_t> emitted;
    emitted.reserve(rows.size());
    std::vector<typename Engine::RowRun> runs;
    runs.reserve(rows.size());
    std::vector<uint32_t> run_pos, run_row;
    bool top = false;   // a request of the step reads its rows' candidates
    for (size_t i = 0; i < rows.size(); ++i) {
      const uint32_t s = rows[i].slot;
      eng_.select_slot(s);
      const uint32_t id = *adapters_[s]->pending_id(*rows[i].sampling);
      emitted.push_back(id);
      const uint32_t at = eng_.position_of(s);
      if (at < eng_.max_len()) {
        run_row.push_back(uint32_t(i));
        run_pos.push_back(at);
        runs.push_back({s, {id}});
        top = top || rows_.takes(*rows[i].sampling);
      } else {
        adapters_[s]->note_gen(1);
      }
    }
    if (!runs.empty()) {
      rows_.expect(top);
      const Clock::time_point t = Clock::now();
      const std::vector<uint32_t> argmax = eng_.verify_rows(runs);
      const uint32_t n = uint32_t(runs.size());
      if (planner_)
        planner_->costs.timed(server::Step::Chain, std::bit_ceil(n), n,
                              uint32_t(std::accumulate(run_pos.begin(), run_pos.end(), uint64_t(0)) / n),
                              ms_between(t, Clock::now()));
      std::vector<typename Engine::CommitRun> keep;
      for (uint32_t r = 0; r < uint32_t(runs.size()); ++r) keep.push_back({runs[r].slot, 1, r});
      eng_.commit_rows(keep);
      for (uint32_t r = 0; r < uint32_t(runs.size()); ++r) {
        const uint32_t i = run_row[r];
        const uint32_t s = rows[i].slot;
        const uint32_t id = emitted[i];
        uint32_t nxt = argmax[r];
        if (!rows[i].sampling->greedy) {
          adapters_[s]->prepare_key(*rows[i].sampling);
          nxt = rows_.accept(*rows[i].sampling, r, {&id, 1}, adapters_[s]->noise_at(run_pos[r])).next_token;
        }
        adapters_[s]->set_pending_next(nxt);
        adapters_[s]->note_gen(1);
      }
    }
    return emitted;
  }

  uint32_t spec_k() override { return spec_k_; }
  // a request drafts as deep as the pass goes, and the planner decides what is verified
  // The shared draft pass packs the requests' rows into 8-row blocks: two requests take one each (up to 7 drafts), more
  // share them in pairs (3 drafts each), so four draft and verify in 16 rows and eight in 32. Without the shared pass
  // each request's drafts cost a pass of their own and plain rows win from 7 requests on one card and 6 on two; without
  // the 32-row list four are the most that draft 3 each. Nine to sixteen requests draft in one pass over all of them
  // where the engine has it, one draft each and deeper while the 32 rows hold them (deal_drafts); where it has none
  // they take a row each: two draft passes for one draft each and a 32-row list take longer an id.
  static constexpr uint32_t kDraftRequestsOne = 6, kDraftRequestsTp = 5, kPassRequests = 8;
  uint32_t row_budget(uint32_t active) override {
    if (spec_k_ == 0 || active < 2) return 0;
    if (active > kPassRequests)
      return 2 * active <= eng_.max_rows() && eng_.draft_pass_rows(std::vector<uint32_t>(active, 1)) != 0 ? 32u : active;
    const uint32_t rows = active == 2 ? 16u : 4 * active;
    if (rows <= eng_.max_rows() && eng_.draft_pass_rows(std::vector<uint32_t>(active, rows / active - 1)) != 0) return rows;
    return active > (eng_.is_tp() ? kDraftRequestsTp : kDraftRequestsOne) ? active : 16u;   // active: none left to draft
  }

  std::vector<std::vector<uint32_t>> step_spec(const std::vector<SpecRow>& rows) override {
    for (const SpecRow& r : rows) state_saved(r.slot);
    const Clock::time_point begun = Clock::now();
    draft_end();   // the drafts made ahead of this step, where its requests took them (ahead_of)
    const std::optional<bool> asked = std::exchange(next_drafts_, std::nullopt);
    flush_all();
    if (rows.empty()) return {};
    if (rows.size() == 1) {
      ways_.beside();
      eng_.select_slot(rows[0].slot);
      ahead_.clear();
      Adapter& a = *adapters_[rows[0].slot];
      const bool looks = rows[0].dflash_lookup && rows[0].propose != nullptr;
      if (rows[0].lookup_cap) *rows[0].lookup_cap = a.lookup_cap(*rows[0].sampling);
      auto run = looks ? a.step_drafts_or_many(*rows[0].sampling, rows[0].k, *rows[0].propose)
                       : a.step_many(*rows[0].sampling, rows[0].k);
      if (rows[0].drafted) *rows[0].drafted = a.drafted(rows[0].k);
      return {std::move(run)};
    }
    const uint32_t N = uint32_t(rows.size());
    std::vector<uint32_t> xs(N), ks(N, 0), at(N);   // each request's pending id, its drafts, its position
    uint32_t live = 0;
    uint64_t sum = 0;
    bool ahead = false;   // the step's drafts are made
    for (uint32_t i = 0; i < N; ++i) {
      const uint32_t s = rows[i].slot;
      eng_.select_slot(s);
      xs[i] = *adapters_[s]->pending_id(*rows[i].sampling);
      at[i] = eng_.position_of(s);
      if (at[i] >= eng_.max_len()) continue;
      ++live;
      sum += at[i];
      ahead = ahead || (rows[i].k > 0 && ahead_of(s, at[i], xs[i]));
    }
    const uint32_t depth = live ? uint32_t(sum / live) : 0;
    const bool drafting = live > 0 && std::ranges::any_of(rows, [](const SpecRow& r) { return r.k > 0; });
    if (drafting && (asked ? *asked : drafts_pay(live, depth))) deal_drafts(rows, at, live, ks);
    const std::vector<uint32_t> dealt = ks;
    for (uint32_t i = 0; ahead && i < N; ++i) {   // a request without one joined the step or had its run cut: none this once
      const Ahead* made = ahead_of(rows[i].slot, at[i], xs[i]);
      ks[i] = made ? std::min(ks[i], made->k) : 0;
    }
    std::vector<typename Engine::DraftRun> to_draft;
    for (uint32_t i = 0; i < N; ++i) {
      if (rows[i].drafted) *rows[i].drafted = ks[i];
      if (ks[i] == 0) continue;
      to_draft.push_back(draft_run(rows[i], xs[i], ks[i]));
    }
    server::RoundPlanner& planner = planner_ ? *planner_ : every_draft();
    std::vector<uint32_t> slots;
    for (const SpecRow& r : rows) slots.push_back(r.slot);
    server::DraftRound round(planner, slots);
    const auto take = [&](const typename Engine::DraftRun& d, const auto& o, const auto& pairs) {
      const uint32_t i = uint32_t(std::ranges::find(rows, d.slot, &SpecRow::slot) - rows.begin());
      const uint32_t room = std::min(Adapter::kMaxK, eng_.max_len() - at[i] - 1);
      round.drafted(i, o, pairs, d.k, tree_room(eng_, d.slot, at[i], d.k, room), d.temperature,
                    adapters_[d.slot]->noise_at(at[i]));
    };
    if (!ahead) draft_all(to_draft, live, depth, take);
    else
      for (const typename Engine::DraftRun& d : to_draft) take(d, eng_.slot_draft(d.slot), eng_.slot_pairs(d.slot));
    ahead_.clear();
    const Clock::time_point drafted = Clock::now();
    std::vector<std::vector<uint32_t>> out(N);
    std::vector<typename Engine::RowRun> runs;
    std::vector<uint32_t> run_of;   // a run's request
    if (live > 0) round.plan(eng_.max_rows(), depth, ms_between(begun, drafted));
    const bool trees = round.trees();
    bool top = false;   // a request of the step reads its rows' candidates
    for (uint32_t i = 0; i < N; ++i) {
      if (at[i] >= eng_.max_len()) {
        out[i] = {xs[i]};
        adapters_[rows[i].slot]->note_gen(1);
        continue;
      }
      runs.push_back({rows[i].slot, round.ids(i, xs[i]), {}});
      if (trees) runs.back().parent = round.parent(i);
      run_of.push_back(i);
      top = top || rows_.takes(*rows[i].sampling);
      if (rows[i].drafted) *rows[i].drafted = round.depth(i);
    }
    if (runs.empty()) return out;
    rows_.expect(top);
    std::vector<typename Engine::DraftRun> next = ask_behind(rows, dealt, at, round, live, depth);
    const struct Held {   // a step that ends here with an error leaves no draft waiting on the cards
      Engine& e;
      ~Held() {
        try {
          if (e.draft_shut()) e.draft_drop();
        } catch (...) {   // the error that ended the step is the one thrown
        }
      }
    } held{eng_};
    const std::vector<uint32_t> argmax = eng_.verify_rows(runs);
    if (planner_)
      planner_->costs.timed(round.step(), round.list(), live, depth, ms_between(drafted, Clock::now()));
    uint32_t ro = 0, wrote = 0;
    for (size_t ri = 0; ri < runs.size(); ++ri) {
      const uint32_t i = run_of[ri], s = rows[i].slot, n = at[i];
      if (!rows[i].sampling->greedy) adapters_[s]->prepare_key(*rows[i].sampling);
      server::TreeAcceptResult a =
          rows_.accept_tree(*rows[i].sampling, ro, round.tree(i), argmax.data() + ro, adapters_[s]->noise_at(n));
      std::vector<uint32_t> kept = round.kept(i, a.path);
      const uint32_t j = uint32_t(kept.size());
      out[i] = {xs[i]};
      out[i].insert(out[i].end(), kept.begin(), kept.end());
      adapters_[s]->note_spec(round.rows(i) - 1, j, j + 1, trees);
      bpend_[s] = BatchedPend{true, false, n, j, ro, a.next_token, std::move(kept),
                              trees ? std::move(a.path) : std::vector<uint8_t>{}};
      ro += round.rows(i);
      wrote += j + 1;
    }
    if (eng_.draft_shut()) go_behind(std::move(next));
    if (planner_ && !to_draft.empty()) planner_->wrote(live, depth, wrote, ms_between(begun, Clock::now()));
    ways_.wrote(N, wrote);
    return out;
  }

  void truncate_to(uint32_t slot, uint32_t p) override {
    if (bpend_[slot].on) {
      BatchedPend bp = std::move(bpend_[slot]);
      bpend_[slot].on = false;
      if (p < bp.pos + 1 || p > bp.pos + bp.accepted + 1)
        throw std::logic_error("MuseSlotsEngine::truncate_to: pos outside last run");
      const uint32_t m = p - bp.pos - 1;
      if (!bp.made) eng_.commit_rows({bp.commit(slot, m + 1)});
      else if (m < bp.accepted) eng_.recommit(slot, bp.accepted - m);
      adapters_[slot]->set_pending_next(m < bp.accepted ? bp.drafts[m] : bp.next_id);
      return;
    }
    eng_.select_slot(slot);
    adapters_[slot]->truncate_to(p);
  }

  // --- Prefix cache snapshots per slot ---
  uint32_t block() override { return Engine::kBlock; }
  uint32_t restore_grid() override { return eng_.restore_grid_on() ? runtime::kRestoreGrid : 1; }
  size_t state_bytes() override { return eng_.state_bytes(); }
  size_t kv_bytes(uint32_t n) override { return eng_.kv_bytes(n); }
  uint64_t kv_form() override {
    return kMuse15StoreKey | (eng_.pf_w4a8() ? 1ull : 0ull) | (eng_.is_tp() ? 2ull : 0ull);
  }
  uint64_t drafter_key() override { return eng_.drafter_key(); }
  size_t head_bytes() override { return adapters_[0]->head_bytes(); }
  void load_head(uint32_t slot, const void* host, const server::Sampling& sampling, const server::Sampling*) override {
    eng_.select_slot(slot);
    adapters_[slot]->load_head(host);
    (void)adapters_[slot]->pending_id(sampling);
  }

  void save_state(uint32_t slot, void* host) override {
    saving_.at(slot) = saving_[slot] || beside_;
    state_saving_.at(slot) = state_saving_[slot] || beside_;
    flush_slot(slot);
    ways_.beside();
    eng_.select_slot(slot);
    adapters_[slot]->save_state(host);
  }
  void load_state(uint32_t slot, const void* host, uint32_t pos) override {
    saved(slot);
    bpend_[slot].on = false;
    ways_.beside();
    eng_.select_slot(slot);
    adapters_[slot]->load_state(host, pos);
  }
  void save_kv(uint32_t slot, uint32_t b, uint32_t e, void* host) override {
    saving_.at(slot) = saving_[slot] || beside_;
    flush_slot(slot);
    draft_end();   // a kept tree path's rows move into the pages as the draft behind its step starts
    ways_.beside();
    eng_.select_slot(slot);
    adapters_[slot]->save_kv(b, e, host);
  }
  void load_kv(uint32_t slot, uint32_t b, uint32_t e, const void* host) override {
    saved(slot);
    draft_end();
    ways_.beside();
    eng_.select_slot(slot);
    adapters_[slot]->load_kv(b, e, host);
  }
  bool snap_beside(bool on) override {
    eng_.snap_beside(on);
    beside_ = on;
    return true;
  }
  void snap_beside_wait() override {
    eng_.snap_beside_wait();
    saving_.assign(saving_.size(), false);
    state_saving_ = saving_;
  }
  bool snap_beside_done() override { return eng_.snap_beside_done(); }

 private:
  // Before a call that changes `slot`: its snapshot's copies have read it.
  void saved(uint32_t slot) {
    if (saving_.at(slot)) snap_beside_wait();
  }
  // Before a prompt call or a step of `slot`: it writes the state and K/V rows after the saved ones.
  void state_saved(uint32_t slot) {
    if (!state_saving_.at(slot)) return;
    eng_.snap_state_wait();
    state_saving_.assign(state_saving_.size(), false);
  }
  using Clock = std::chrono::steady_clock;
  static double ms_between(Clock::time_point a, Clock::time_point b) {
    return std::chrono::duration<double, std::milli>(b - a).count();
  }

  // Whether the round drafts: not where the planner finds plain steps faster. Asked once a round (it counts them).
  bool drafts_pay(uint32_t live, uint32_t depth) { return !planner_ || planner_->drafts(live, depth); }
  // Each request's drafts for the pass: an even share of the budget's rows, each up to the K the scheduler asks.
  void deal_drafts(const std::vector<SpecRow>& rows, const std::vector<uint32_t>& at, uint32_t live,
                   std::vector<uint32_t>& ks) {
    const uint32_t budget = std::max(16u, row_budget(uint32_t(rows.size())));
    uint32_t left = budget > live ? budget - live : 0u;
    // A request that drafts nothing (its last id) leaves its share to the others, and blocks deeper than the even deal's
    // do not pack into the shared pass: seven requests of 4 or 3 drafts would take a pass each, 25 ms for 7 on two cards.
    // More than eight: one draft each, then a draft more a request in turn while the rows and the pass take them.
    const bool many = live > kPassRequests;
    const uint32_t even = many ? 1u : live > 2 ? std::max(budget / live, 2u) - 1 : Adapter::kMaxK;
    std::vector<uint32_t> want;
    for (const SpecRow& r : rows)
      if (r.k > 0) want.push_back(std::min(r.k, even));
    const uint32_t most = want.size() > 1 && eng_.draft_pass_rows(want) != 0 ? even : Adapter::kMaxK;
    for (size_t i = 0; i < rows.size(); ++i) {
      if (at[i] >= eng_.max_len()) continue;
      const uint32_t room = std::min(Adapter::kMaxK, eng_.max_len() - at[i] - 1);
      ks[i] = std::min({rows[i].k, spec_k_, room, left, most});
      left -= ks[i];
    }
    for (bool grew = many; grew && left > 0;) {
      grew = false;
      for (size_t i = 0; i < rows.size() && left > 0; ++i) {
        if (ks[i] == 0 || ks[i] >= std::min({rows[i].k, spec_k_, Adapter::kMaxK, eng_.max_len() - at[i] - 1})) continue;
        ++ks[i];
        std::vector<uint32_t> n;
        for (const uint32_t k : ks)
          if (k > 0) n.push_back(k);
        if (eng_.draft_pass_rows(n) != 0) {
          --left;
          grew = true;
        } else {
          --ks[i];
        }
      }
    }
  }
  // Without a planner: one that finds every further draft worth its row.
  server::RoundPlanner& every_draft() {
    if (!every_draft_)
      every_draft_.emplace(server::StepFigures{{{0, {1, 1, 1, 1, 1, 1, 1}, 0, {}}}, 0, 0},
                           [this](uint32_t rows, bool tree) {
                             return tree || rows > eng_.max_rows() ? 0u : std::bit_ceil(std::max(rows, 2u));
                           },
                           /*learns=*/false);
    return *every_draft_;
  }

  struct BatchedPend {
    bool on = false;
    bool made = false;   // the engine has the commit already (the draft behind the verify started from it)
    uint32_t pos = 0;
    uint32_t accepted = 0;
    uint32_t row_off = 0;
    uint32_t next_id = 0;
    std::vector<uint32_t> drafts;
    std::vector<uint8_t> path;   // a draft tree's kept rows, empty after a chain
    // its first `rows` kept rows
    typename Engine::CommitRun commit(uint32_t slot, uint32_t rows) const {
      return {slot, rows, row_off, {path.begin(), path.begin() + (path.empty() ? 0 : rows)}};
    }
  };

  typename Engine::DraftRun draft_run(const SpecRow& r, uint32_t anchor, uint32_t k) {
    typename Engine::DraftRun d{r.slot, anchor, k};
    d.temperature = draft_temperature(*r.sampling);
    if (!r.sampling->greedy) {
      adapters_[r.slot]->prepare_key(*r.sampling);
      d.seed = adapters_[r.slot]->request_key();
    }
    return d;
  }

  // The next round's draft behind a step's verify (runtime/held_draft.h): the requests it drafts for, each from the
  // position and pending id its step left. The next step takes a request's drafts where those still hold.
  struct Ahead {
    uint32_t slot, k, pos, anchor;
  };
  const Ahead* ahead_of(uint32_t slot, uint32_t pos, uint32_t anchor) const {
    const auto a = std::ranges::find(ahead_, slot, &Ahead::slot);
    return a != ahead_.end() && a->pos == pos && a->anchor == anchor ? &*a : nullptr;
  }
  void draft_end() {
    try {
      eng_.draft_end();
    } catch (...) {
      ahead_.clear();
      throw;
    }
  }
  // Every request that goes on, at the K this step dealt it (none: one, for the round it tries again) and deeper where that
  // costs nothing (runtime::draft_deeper), within its context, where the engine takes them in one pass and the server's
  // rounds of their number go that way (ways_). The planner says whether the next step drafts at all, once for that step
  // (next_drafts_).
  std::vector<typename Engine::DraftRun> ask_behind(const std::vector<SpecRow>& rows, const std::vector<uint32_t>& dealt,
                                                    const std::vector<uint32_t>& at, const server::DraftRound& round,
                                                    uint32_t live, uint32_t depth) {
    const auto on = uint32_t(std::ranges::count(rows, false, &SpecRow::last));   // the requests that go on
    if (!ways_.is(ServedWays::Way::Behind, on) ||
        std::ranges::all_of(dealt, [](uint32_t k) { return k == 0; })) return {};
    next_drafts_ = drafts_pay(live, depth);
    if (!*next_drafts_) return {};
    for (const uint32_t least : {1u, 0u}) {   // with one draft for those that asked for none, else without them
      std::vector<typename Engine::DraftRun> next;
      std::vector<uint32_t> most;   // the drafts each of `next` can have
      for (uint32_t i = 0; i < rows.size(); ++i) {
        if (at[i] >= eng_.max_len()) continue;
        const uint32_t from = at[i] + round.depth(i) + 1;   // the furthest its next round starts
        const uint32_t deepest = std::min(spec_k_, eng_.max_len() > from + 1 ? eng_.max_len() - from - 1 : 0u);
        const uint32_t k = std::min(std::max(dealt[i], least), deepest);
        if (rows[i].last || k == 0) continue;
        next.push_back(draft_run(rows[i], 0, k));
        most.push_back(deepest);
      }
      runtime::draft_deeper(next, most, [&](const std::vector<typename Engine::DraftRun>& d) {
        std::vector<uint32_t> n;
        for (const auto& r : d) n.push_back(r.k);
        return n.empty() ? 0 : eng_.draft_pass_rows(n);
      });
      if (next.size() >= 2 && eng_.draft_behind(next)) return next;
    }
    return {};
  }
  // Every run of `next` committed as the step kept it, and their draft started from there.
  void go_behind(std::vector<typename Engine::DraftRun> next) {
    std::vector<typename Engine::CommitRun> keep;
    for (typename Engine::DraftRun& d : next) {
      BatchedPend& p = bpend_[d.slot];
      keep.push_back(p.commit(d.slot, p.accepted + 1));
      p.made = true;
      d.anchor = p.next_id;
      ahead_.push_back({d.slot, d.k, p.pos + p.accepted + 1, p.next_id});
    }
    eng_.commit_rows(keep);
    eng_.draft_go(next);
  }

  // Every request's drafts: one pass over all of them where their blocks fit it, else a pass a request. `take` reads a
  // request's drafts, and what scores them after any sender, before the next pass overwrites them.
  template <class F>
  void draft_all(const std::vector<typename Engine::DraftRun>& runs, uint32_t live, uint32_t depth, F&& take) {
    std::vector<uint32_t> ks;
    for (const auto& r : runs) ks.push_back(r.k);
    const uint32_t shared = runs.size() > 1 ? eng_.draft_pass_rows(ks) : 0;
    const auto timed = [&](server::Step s, uint32_t rows, Clock::time_point t) {
      if (planner_) planner_->costs.timed(s, rows, live, depth, ms_between(t, Clock::now()));
    };
    if (shared != 0) {
      const Clock::time_point t = Clock::now();
      eng_.draft_rows(runs);
      timed(server::Step::SharedDraft, shared, t);
      for (const auto& r : runs) take(r, eng_.slot_draft(r.slot), eng_.slot_pairs(r.slot));
      return;
    }
    for (const auto& r : runs) {
      eng_.select_slot(r.slot);
      const Clock::time_point t = Clock::now();
      const auto& o = eng_.propose(r.anchor, r.k, r.temperature, r.seed);
      timed(server::Step::Draft, 1, t);
      take(r, o, eng_.draft_pairs());
    }
  }

  void flush_slot(uint32_t s) {
    if (bpend_[s].on) {
      BatchedPend bp = std::move(bpend_[s]);
      bpend_[s].on = false;
      if (!bp.made) eng_.commit_rows({bp.commit(s, bp.accepted + 1)});
      adapters_[s]->set_pending_next(bp.next_id);
    } else if (adapters_[s]->has_pending()) {
      eng_.select_slot(s);
      adapters_[s]->flush_commit();
    }
  }

  void flush_all() {
    std::vector<typename Engine::CommitRun> keep;
    for (uint32_t s = 0; s < eng_.slots(); ++s)
      if (bpend_[s].on && !bpend_[s].made) keep.push_back(bpend_[s].commit(s, bpend_[s].accepted + 1));
    if (!keep.empty()) eng_.commit_rows(keep);
    for (uint32_t s = 0; s < eng_.slots(); ++s) {
      if (bpend_[s].on) {
        bpend_[s].on = false;
        adapters_[s]->set_pending_next(bpend_[s].next_id);
      } else {
        flush_slot(s);
      }
    }
  }

  Engine& eng_;
  // The ways of its rounds (server/round_ways.h): the draft behind the verify, from the model's rule.
  ServedWays ways_{server::RoundWays(
      {server::RoundWays::Table::of(
          [this](uint32_t n) { return (eng_.is_tp() ? kBehindMuse15.two_cards : kBehindMuse15.one_card).has(n); }, 2,
          eng_.slots())},
      ways_learn())};
  SampledRows<Engine> rows_;
  uint32_t spec_k_;
  bool hooked_;
  std::vector<std::unique_ptr<Adapter>> adapters_;
  std::vector<BatchedPend> bpend_;
  std::vector<Ahead> ahead_;   // the drafts made ahead of the next step
  std::optional<bool> next_drafts_;   // whether the next step drafts, where this one asked the planner
  bool beside_ = false;        // snap_beside
  std::vector<bool> saving_;   // the slots whose snapshot copies may still run
  std::vector<bool> state_saving_;   // of them those whose state's may
  server::RoundPlanner* planner_ = nullptr;             // set_planner
  std::optional<server::RoundPlanner> every_draft_;
};

}  // namespace cli::muse
