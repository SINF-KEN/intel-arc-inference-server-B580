// Two tensor-parallel pairs behind cli::ReplicaEngine and server::Scheduler, both on cards 0 and 1 (one Level Zero
// context, a view of each card per pair): the stand-in for four cards on a two-card machine. The same greedy requests
// run alone through one pair, then one at a time through the router; every request's ids must be bitwise the single
// pair's, both pairs must serve, and one request must leave the second pair idle. Two cards visible with peer access
// both ways and the checkpoint (argv[1]), else SKIP (77).
#include <cstdio>
#include <memory>
#include <string>
#include <vector>

#include "check.h"
#include "cli/replica_engine.h"
#include "cli/tp_pair.h"
#include "l0/context.h"
#include "runtime/memory_plan.h"
#include "server/scheduler.h"

namespace {

constexpr uint32_t kSlotsPerPair = 2, kMaxLen = 6144, kNew = 24;

struct Req {
  std::vector<uint32_t> prompt;
  std::vector<uint32_t> ids;
  server::Finish fin;
  int done = 0;
};

std::vector<uint32_t> prompt_of(uint32_t seed, size_t n, size_t shared = 0, uint32_t shared_seed = 0) {
  std::vector<uint32_t> p;
  uint64_t x = 0x9E3779B97F4A7C15ull * (seed + 1);
  for (size_t i = 0; i < n; ++i) {
    const uint64_t s = i < shared ? 0x9E3779B97F4A7C15ull * (shared_seed + 1) + i : x + i;
    p.push_back(1000 + uint32_t((s * 0xBF58476D1CE4E5B9ull >> 33) % 20000));
  }
  return p;
}

server::SchedRequest request(Req& r) {
  server::SchedRequest s;
  s.prompt = r.prompt;
  s.max_tokens = kNew;
  s.ignore_eos = true;
  s.on_token = [&r](uint32_t id) {
    r.ids.push_back(id);
    return true;
  };
  s.on_done = [&r](const server::Finish& f) {
    r.fin = f;
    ++r.done;
  };
  return s;
}

void drain(server::Scheduler& s) {
  long n = 0;
  while ((s.waiting() != 0 || s.active() != 0) && n++ < 100000000) s.tick();
  CHECK(s.waiting() == 0 && s.active() == 0);
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || l0::Context::gpu_count() < 2 || !l0::Context::peer_access(0, 1) || !l0::Context::peer_access(1, 0)) {
    std::printf("same_cards_replica_tp_test: needs the checkpoint and two GPUs with peer access - SKIP\n");
    return 77;
  }
  cli::TpServe a;
  a.snapshot_dir = argv[1];
  a.snapshot_dir += a.snapshot_dir.back() == '/' ? "" : "/";
  a.max_len_arg.is_auto = false;
  a.max_len_arg.value = kMaxLen;
  a.mem_reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  a.trained = 262144;
  a.max_num_seqs = kSlotsPerPair;
  a.backend = runtime::PrefillBackend::L0;
  constexpr uint32_t vocab_used = 248044;

  // the requests: cold prompts, two sharing a first 700 ids, and one longer than a chunk
  std::vector<Req> alone(4), routed(4);
  const std::vector<std::vector<uint32_t>> prompts = {prompt_of(1, 300), prompt_of(2, 1500, 700, 9),
                                                      prompt_of(3, 1900, 700, 9), prompt_of(4, 4200)};
  for (size_t i = 0; i < prompts.size(); ++i) alone[i].prompt = routed[i].prompt = prompts[i];

  l0::Context root(0u);
  l0::Context b0(root, 1u);   // pair 0: cards 0 and 1
  l0::Context a1(root, 0u);   // pair 1: the same cards
  l0::Context b1(root, 1u);
  server::SchedulerOptions so;
  so.eos_ids = {248046};

  {   // one pair, each request alone
    cli::TpPair pair(root, b0, a, vocab_used, false, "");
    CHECK(pair.slots_engine != nullptr);
    server::Scheduler sched(*pair.slots_engine, so);
    for (Req& r : alone) {
      CHECK(sched.submit(request(r)) != nullptr);
      drain(sched);
      CHECK_EQ(r.done, 1);
      CHECK_EQ(r.ids.size(), size_t(kNew));
    }
  }

  {   // two pairs behind the router
    cli::TpPair p0(root, b0, a, vocab_used, false, "pair 0: ");
    cli::TpPair p1(a1, b1, a, vocab_used, false, "pair 1: ");
    std::vector<cli::ReplicaEngine::Card> cards = {{nullptr, p0.engine->prefill_chunk_cap(), p0.slots_engine.get()},
                                                   {nullptr, p1.engine->prefill_chunk_cap(), p1.slots_engine.get()}};
    cli::ReplicaEngine router(cards, false, /*wide_stride=*/true);
    server::Scheduler sched(router, so);
    // One request at a time: a finished request's session keeps its pages, so the next cold prompt goes to the pair
    // with more free pages and the requests alternate over the pairs. (Two requests running at once cannot be
    // compared here: two pairs on the same two cards each park crossing kernels that spin for their partner on the
    // other card, and the pairs' kernels block one another there - with the spin limit raised the run hangs, with the
    // default it gives up and the ids differ. On four cards the pairs share no card.)
    uint32_t on[2] = {0, 0};
    for (size_t i = 0; i < routed.size(); ++i) {
      CHECK(sched.submit(request(routed[i])) != nullptr);
      drain(sched);
      CHECK_EQ(routed[i].done, 1);
      CHECK(routed[i].ids == alone[i].ids);
      ++on[uint32_t(routed[i].fin.slot) / kSlotsPerPair];
    }
    CHECK(on[0] > 0 && on[1] > 0);
    std::printf("two pairs: %u requests on pair 0, %u on pair 1, every id bitwise the single pair's\n", on[0], on[1]);

    // one request alone leaves the second pair idle
    Req one;
    one.prompt = prompts[0];
    CHECK(sched.submit(request(one)) != nullptr);
    drain(sched);
    CHECK_EQ(one.done, 1);
    CHECK(one.ids == alone[0].ids);
    CHECK_EQ(uint32_t(one.fin.slot) / kSlotsPerPair, 0u);
    std::printf("one request: pair 0 only, ids bitwise the single pair's\n");
  }
  std::printf("same_cards_replica_tp_test: passed\n");
  return 0;
}
