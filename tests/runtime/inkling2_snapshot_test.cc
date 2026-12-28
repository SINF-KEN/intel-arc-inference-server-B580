// Inkling 2 Mini's prefix-cache snapshots on the card, through the server's own path
// (server::Scheduler over PrefixSlots over cli::inkling2::Inkling2EngineAdapterT over runtime::inkling2::Engine):
//   inkling2_snapshot_test <snapshot> [kv8]
// For the plain decode and the drafted one (DSpark, K 7, greedy), each against the same request run cold (reset, one
// prefill) on the same engine, bitwise:
//   - a follow-up turn (the first turn's prompt + its output + new ids) restores the first turn's request-end snapshot;
//   - a prompt that keeps the first 4096 ids and changes the rest restores the mid-prompt snapshot at 4096;
//   - the same prompt again restores the whole of it (the head image, nothing prefilled);
//   - the first prompt whole and new ids after it (no answer between) restores its grid point, the last multiple of
//     64 inside it (its prompt-end snapshot, off the grid, serves the same prompt whole only);
//   - --prefix-split-last's form: the last prompt id through one decode replay; the same prompt again restores its
//     len - 1 snapshot and equals it;
//   - a prompt shorter than the window, again after a longer one filled the rings;
//   - a reset after a long session (25,000 ids), then a short prompt, equals that prompt right after the engine's start.
// First, outside the server's path: a 9,076-id prompt prefilled in two calls cut at its grid point (9,024), as the
// prefix cache's calls cut it, or off the grid (9,011, 9,053) equals one prefill - its last logits and first id bitwise.
// The int8 cache (`kv8`) runs the same with its own store key; `int8` the int8 prompt pass on it. No snapshot: SKIP (77).
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <string>
#include <vector>

#include "check.h"
#include "cli/inkling2_serve.h"
#include "l0/context.h"
#include "runtime/inkling2/inkling2_engine.h"
#include "runtime/prefill_chunks.h"
#include "server/engine_slots.h"
#include "server/prefix_cache.h"
#include "server/request_path.h"

namespace {

using Kind = server::PrefixCache::Plan::Kind;

struct MallocAlloc : server::HostAlloc {
  void* alloc(size_t bytes) override { return std::malloc(bytes); }
  void free(void* p, size_t) override { std::free(p); }
};

// A prompt of text-like ids: a 211-id phrase with drift, so the drafter and lookup accept some drafts.
std::vector<uint32_t> prompt_ids(uint32_t n, uint32_t seed) {
  std::vector<uint32_t> ids(n);
  for (uint32_t i = 0; i < n; ++i) ids[i] = 1000 + ((i % 211) * 7919u + (i / 997) * 31u + seed * 104729u) % 150000u;
  return ids;
}

struct Turn {
  std::vector<uint32_t> out;
  Kind kind;
  uint32_t restart;
};

Turn request(RequestPath& path, const std::vector<uint32_t>& prompt, uint32_t n, bool split_last = false) {
  RequestPath::Turn t = path.turn(prompt, n, {}, split_last);
  return {std::move(t.ids), t.report.kind, t.report.restart};
}

template <class Adapter>
int check_mode(Adapter& a, bool drafted, const char* label) {
  EngineSlots slots(a);
  if (!drafted) slots.propose = false;
  MallocAlloc alloc;
  RequestPath cached(slots, size_t(8) << 30, &alloc, 7);
  RequestPath uncached(slots, 0, nullptr, 7);
  constexpr uint32_t n = 48;
  // The cold run of the same request on the same engine; the cached session no longer holds what the engine holds.
  const auto cold_run = [&](const std::vector<uint32_t>& prompt) {
    Turn t = request(uncached, prompt, n);
    cached.lose_session();
    return t;
  };
  int bad = 0;
  const auto expect = [&](const char* what, const Turn& got, const Turn& want, Kind kind) {
    const bool ok = got.out == want.out && got.kind == kind;
    std::printf("%s %s: %s at %u, %zu ids %s\n", label, what, server::plan_kind_name(got.kind), got.restart,
                got.out.size(), ok ? "identical to the cold run" : "DIFFER");
    if (!ok) ++bad;
  };
  const std::vector<uint32_t> first = prompt_ids(5000, 1);
  const Turn t1 = request(cached, first, n);
  expect("first turn (cold, stored)", t1, cold_run(first), Kind::Cold);

  std::vector<uint32_t> second = first;
  second.insert(second.end(), t1.out.begin(), t1.out.end());
  const std::vector<uint32_t> more = prompt_ids(700, 2);
  second.insert(second.end(), more.begin(), more.end());
  expect("follow-up turn", request(cached, second, n), cold_run(second), Kind::Restore);

  std::vector<uint32_t> fork(first.begin(), first.begin() + 4096);
  const std::vector<uint32_t> tail = prompt_ids(1500, 3);
  fork.insert(fork.end(), tail.begin(), tail.end());
  const Turn tf = request(cached, fork, n);
  expect("fork after 4096", tf, cold_run(fork), Kind::Restore);
  if (tf.restart != 4096) {
    std::printf("%s fork after 4096: restarted at %u, not 4096\n", label, tf.restart);
    ++bad;
  }
  const Turn again = request(cached, first, n);
  expect("the same prompt again (head image)", again, t1, Kind::Restore);
  if (again.restart != first.size()) {
    std::printf("%s same prompt: restarted at %u, not its whole %zu\n", label, again.restart, first.size());
    ++bad;
  }
  std::vector<uint32_t> longer = first;
  longer.insert(longer.end(), more.begin(), more.end());
  const Turn tl = request(cached, longer, n);
  expect("the first prompt and more", tl, cold_run(longer), Kind::Restore);
  if (tl.restart != runtime::prefill_grid_point(first.size())) {
    std::printf("%s the first prompt and more: restarted at %u, not %zu\n", label, tl.restart,
                size_t(runtime::prefill_grid_point(first.size())));
    ++bad;
  }
  // --prefix-split-last: the prompt's last id replayed; its next turn restores the len - 1 snapshot.
  const std::vector<uint32_t> third = prompt_ids(3000, 4);
  const Turn s1 = request(cached, third, n, true);
  if (s1.kind != Kind::Cold) ++bad;
  cached.lose_session();   // the next request restores from the store, not from what the engine holds
  expect("split-last again", request(cached, third, n, true), s1, Kind::Restore);
  // A prompt shorter than the window, restored over the rings of a longer one: the slots of positions before 0 hold
  // that one's rows until the restore writes their zeros.
  const std::vector<uint32_t> brief = prompt_ids(600, 5);
  const Turn b1 = request(cached, brief, n);
  if (b1.kind != Kind::Cold) ++bad;
  (void)request(cached, first, n);
  expect("a prompt under the window again", request(cached, brief, n), b1, Kind::Restore);
  return bad;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !std::filesystem::exists(std::string(argv[1]) + "/config.json")) {
    std::printf("SKIP: no Inkling 2 Mini snapshot\n");
    return 77;
  }
  bool kv8 = false, int8_pass = false;
  std::string dflash;   // dflash=DIR: the DFlash 2 drafter in DSpark's place, one card
  for (int i = 2; i < argc; ++i) {
    int8_pass = int8_pass || std::string(argv[i]) == "int8";
    kv8 = kv8 || int8_pass || std::string(argv[i]) == "kv8";
    if (std::string_view(argv[i]).starts_with("dflash=")) dflash = argv[i] + 7;
  }
  const loader::Inkling2Checkpoint checkpoint(argv[1], dflash);
  CHECK(checkpoint.has_drafter());
  l0::Context ctx(0);
  const auto run = [&](auto& engine) {
    using Engine = std::remove_reference_t<decltype(engine)>;
    cli::inkling2::Inkling2EngineAdapterT<Engine> a(engine, model::Inkling2Desc::vocab_used,
                                                    runtime::inkling2::kPrefillRows, 7, false);
    std::printf("state %zu B, kv %zu B a position, kv form %016llx\n", a.state_bytes(), a.kv_bytes(1),
                (unsigned long long)a.kv_form());

    // The short prompt right after the engine's start, for the reset check.
    EngineSlots plain(a), with_drafts(a);
    plain.propose = false;
    RequestPath cold(plain, 0, nullptr), cold_drafted(with_drafts, 0, nullptr, 7);
    const std::vector<uint32_t> shortp = prompt_ids(600, 9);
    const Turn fresh = request(cold, shortp, 32);

    int bad = check_mode(a, false, "plain") + check_mode(a, true, "drafted");

    (void)request(cold_drafted, prompt_ids(25000, 7), 32);
    const Turn after = request(cold, shortp, 32);
    std::printf("reset after a 25,000-id session, then 600 ids: %s\n", after.out == fresh.out ? "identical" : "DIFFER");
    if (after.out != fresh.out) ++bad;
    CHECK_EQ(bad, 0);
  };
  runtime::inkling2::Engine engine(ctx, checkpoint, 32768, true, runtime::inkling2::kPrefillRows, kv8, int8_pass);
  {   // a prompt cut on and off the 64-grid against one prefill: logits and first id bitwise
    const std::vector<uint32_t> p = prompt_ids(9076, 5);
    const size_t g = p.size() / 64 * 64;
    std::vector<float> whole(model::Inkling2Desc::vocab_used), cut(whole.size());
    engine.reset();
    const uint32_t a = engine.prefill(p, runtime::inkling2::kPrefillRows);
    engine.read_prefill_logits(whole);
    engine.reset();
    (void)engine.prefill({p.data(), g}, runtime::inkling2::kPrefillRows);
    const uint32_t b = engine.prefill({p.data() + g, p.size() - g}, runtime::inkling2::kPrefillRows);
    engine.read_prefill_logits(cut);
    const bool same = a == b && std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0;
    std::printf("%zu ids cut at %zu against one prefill: first id %u / %u, logits %s\n", p.size(), g, a, b,
                same ? "bitwise" : "DIFFER");
    CHECK(same);
    for (const size_t x : {g - 13, g + 29}) {   // off the grid
      engine.reset();
      (void)engine.prefill({p.data(), x}, runtime::inkling2::kPrefillRows);
      const uint32_t c = engine.prefill({p.data() + x, p.size() - x}, runtime::inkling2::kPrefillRows);
      engine.read_prefill_logits(cut);
      const bool off = a == c && std::memcmp(whole.data(), cut.data(), whole.size() * sizeof(float)) == 0;
      std::printf("%zu ids cut at %zu (off the grid) against one prefill: first id %u / %u, logits %s\n", p.size(), x,
                  a, c, off ? "bitwise" : "DIFFER");
      CHECK(off);
    }
    engine.reset();
  }
  run(engine);
  std::printf("inkling2_snapshot_test OK (%s cache%s)\n", kv8 ? "int8" : "bf16", int8_pass ? ", int8 prompt pass" : "");
  return 0;
}
