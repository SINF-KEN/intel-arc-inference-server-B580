#pragma once
// Requests one at a time on the path b70-serve runs them on - server::Scheduler over server::PrefixSlots over an engine's
// slot 0 - without HTTP, a tokenizer or a thread of the scheduler's own.
#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <utility>
#include <vector>

#include "check.h"
#include "server/scheduler.h"

struct RequestPath {
  struct Turn {
    std::vector<uint32_t> ids;
    std::vector<uint32_t> kept;   // the drafts each speculative iteration kept
    server::PrefixReport report;
  };
  // `budget` 0: no prefix cache, every request cold. `fixed_k`: the drafts of every iteration (0: the request's own
  // policy, or an engine without a proposer).
  RequestPath(server::BatchEngineIface& engine, size_t budget, server::HostAlloc* alloc, uint32_t fixed_k = 0) {
    engine.set_hooked(budget != 0);
    if (budget != 0) cache_.emplace(engine, budget, *alloc);
    server::SchedulerOptions o;
    o.spec_fixed_k = fixed_k;
    sched_.emplace(engine, o, cache_ ? &*cache_ : nullptr);
  }

  server::PrefixSlots& cache() { return *cache_; }
  // What the slot holds is no longer the last request's (another path ran on the engine): the next one restores from
  // the store.
  void lose_session() { cache_->fail(0); }

  // One request of `n` ids. `before(i)`: id i is known, the step that consumes it has not run.
  Turn turn(const std::vector<uint32_t>& prompt, uint32_t n, const std::function<void(size_t)>& before = {},
            bool split_last = false, const server::Sampling& sampling = {}) {
    Turn t;
    server::Finish fin;
    server::SchedRequest r;
    r.prompt = prompt;
    r.max_tokens = n;
    r.ignore_eos = true;
    r.split_last = split_last;
    r.sampling = sampling;
    r.on_token = [&](uint32_t id) {
      if (before) before(t.ids.size());
      t.ids.push_back(id);
      return true;
    };
    r.on_step = [&](uint32_t, uint32_t kept) { t.kept.push_back(kept); };
    r.on_done = [&](const server::Finish& f) { fin = f; };
    const auto job = sched_->submit(std::move(r));
    CHECK(job != nullptr);
    while (!job->finished()) CHECK(sched_->tick());
    if (fin.reason == server::Finish::Error) std::fprintf(stderr, "request failed: %s\n", fin.error.c_str());
    CHECK(fin.reason == server::Finish::Length);
    if (cache_) t.report = cache_->report(0);
    t.report.prefill_ms = fin.prefill_ms;
    return t;
  }

 private:
  std::optional<server::PrefixSlots> cache_;
  std::optional<server::Scheduler> sched_;
};
