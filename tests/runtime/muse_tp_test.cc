// Two-card Tensor Parallel (`--parallel tp`) end-to-end test for Muse Glimmer 1.5 (runtime::muse::MuseTpEngine):
//   1. Card 0 == Card 1 bitwise tap equality across all 53 residual tap points (embed + 52 layers).
//   2. Replay determinism + scratch poison invariance on decode and generate.
//   3. Multi-row verify (M = 2, 4, 8, 16) bitwise identical to M = 1 decode, plus multi-slot verify_rows.
//   4. 2-chunk-in-flight TP prefill consistency (single-chunk vs multi-chunk, bit for bit) + prefix-cache block-hook
//      snapshot/restore across the 2048-token sliding window boundary (bit-identical to cold prefill).
//   5. DFlash 2 TP drafter: greedy speculative decode is bit-identical to plain decode + snapshot/restore.
//   6. Calls that fail (a list left out of a step, a verify, a draft, a commit; a refused submit; waits that run out;
//      a throw inside the prompt walk): the request refused until its own reset() or load_state(), the one beside it
//      going on.
//   7. A prompt pass stopped by its hook (a cancelled request): restore without a reset, beside a second request; at
//      8192, where the rings wrap, when --max-len leaves room.
//   8. The bytes each card's engine allocated against the plan.
//
// Usage: muse_tp_test <muse_snapshot> [dflash_snapshot] [--l0|--l0-int8] [--no-deterministic] [--seqs N]
//                     [--max-len N]
// The defaults are l0-int8, deterministic, two requests, max_len 4096; what a default server runs is
// --l0 --no-deterministic --seqs 1 with the drafter (muse_tp_served_test, at --max-len 16384).
// Exits 77 (CTest skip) when < 2 P2P-capable GPUs or checkpoint is absent.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "l0/context.h"
#include "runtime/muse/muse_tp_engine.h"
#include "server/spec_accept.h"

namespace {

std::vector<uint32_t> make_prompt(uint32_t bos, uint32_t n) {
  static constexpr uint32_t kSeed[] = {200000, 128, 3842, 421, 9012, 55, 1984, 7731, 1024, 512, 333, 4444, 8192, 65};
  std::vector<uint32_t> ids(n);
  ids[0] = bos;
  for (uint32_t i = 1; i < n; ++i) ids[i] = kSeed[(i - 1) % (sizeof(kSeed) / sizeof(kSeed[0]))];
  return ids;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 2 || !argv[1][0] || !std::filesystem::exists(std::string(argv[1]) + "/config.json")) {
    std::fprintf(stderr, "muse_tp_test: skipped (no Muse snapshot)\n");
    return 77;
  }
  const std::string snap = argv[1];
  std::string dflash_snap;
  bool pf_w4a8 = true, deterministic = true;
  uint32_t seqs = 2, max_len = 4096;
  for (int i = 2; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "--l0")
      pf_w4a8 = false;
    else if (a == "--l0-int8")
      pf_w4a8 = true;
    else if (a == "--no-deterministic")
      deterministic = false;
    else if (a == "--seqs" && i + 1 < argc)
      seqs = uint32_t(std::stoul(argv[++i]));
    else if (a == "--max-len" && i + 1 < argc)
      max_len = uint32_t(std::stoul(argv[++i]));
    else if (!a.empty() && std::filesystem::exists(a + "/config.json"))
      dflash_snap = a;
  }

  const uint32_t ndev = l0::Context::gpu_count();
  if (ndev < 2) {
    std::fprintf(stderr, "muse_tp_test: skipped (only %u GPU visible, need 2)\n", ndev);
    return 77;
  }
  l0::Context d0(0);
  l0::Context d1(d0, 1);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::fprintf(stderr, "muse_tp_test: skipped (no P2P access between card 0 and card 1)\n");
    return 77;
  }

  const uint32_t kMaxLen = max_len, kSeqs = seqs;
  runtime::muse::MuseTpEngine eng(d0, d1, snap, kMaxLen, /*taps=*/true, pf_w4a8, deterministic, kSeqs);
  const bool two = eng.slots() > 1;   // a second request beside the first
  const auto throws = [](auto&& f) {
    try {
      f();
    } catch (const std::exception&) {
      return true;
    }
    return false;
  };
  const uint32_t bos = eng.desc().bos;
  const uint32_t V = eng.desc().vocab;
  std::printf("loaded MuseTpEngine (%s, %.2f s, %.2f GB/card)\n", pf_w4a8 ? "l0-int8" : "l0", eng.load_seconds(),
              double(eng.weight_bytes()) / 1e9);

  // 1. Card 0 == Card 1 bitwise residual taps across all 53 tap points + replay/poison determinism.
  {
    const std::vector<uint32_t> p = make_prompt(bos, 8);
    std::vector<uint32_t> out0;
    for (uint32_t i = 0; i < p.size(); ++i) out0.push_back(eng.step(p[i], i));
    const std::vector<uint16_t> t0 = eng.card(0).taps();
    const std::vector<uint16_t> t1 = eng.card(1).taps();
    CHECK_EQ(t0.size(), size_t(eng.desc().layers + 1) * eng.desc().hidden);
    CHECK(t0 == t1);
    const std::vector<float> l0 = eng.logits();
    std::vector<uint8_t> st0;
    eng.read_persistent_state(st0);

    eng.reset();
    eng.poison_scratch();
    std::vector<uint32_t> out1;
    for (uint32_t i = 0; i < p.size(); ++i) out1.push_back(eng.step(p[i], i));
    CHECK(out0 == out1);
    CHECK(eng.logits() == l0);
    std::vector<uint8_t> st1;
    eng.read_persistent_state(st1);
    CHECK(st0 == st1);
    std::printf("  [1] card0==card1 bitwise taps (%zu bf16s) + poison/replay determinism OK\n", t0.size());
  }

  // 2. Multi-row verify (M = 2, 4, 8, 16) bitwise identical to M = 1 decode + multi-slot verify_rows.
  {
    const std::vector<uint32_t> seq = make_prompt(bos, 20);
    eng.reset();
    std::vector<uint32_t> ref_ids;
    std::vector<std::vector<float>> ref_logits;
    for (uint32_t i = 0; i < seq.size(); ++i) {
      ref_ids.push_back(eng.step(seq[i], i));
      ref_logits.push_back(eng.logits());
    }
    for (uint32_t n : {2u, 4u, 8u, 16u}) {
      eng.reset();
      for (uint32_t i = 0; i < 4; ++i) (void)eng.step(seq[i], i);
      std::vector<uint32_t> batch(seq.begin() + 4, seq.begin() + 4 + n);
      const std::vector<uint32_t> gpred = eng.verify_spec_greedy(batch);
      CHECK_EQ(gpred.size(), size_t(n));
      for (uint32_t j = 0; j < n; ++j) CHECK_EQ(gpred[j], ref_ids[4 + j]);
      std::vector<float> vlog;
      eng.verify_spec(batch, vlog);
      for (uint32_t j = 0; j < n; ++j) {
        const float* row = vlog.data() + size_t(j) * V;
        CHECK(std::memcmp(row, ref_logits[4 + j].data(), size_t(V) * sizeof(float)) == 0);
      }
      eng.commit_spec(n);
      CHECK_EQ(eng.position(), 4u + n);
    }
    // Multi-slot verify_rows: slot 0 and slot 1 run in one pass and match their solo M=1 predictions bitwise.
    if (two) {
    const std::vector<uint32_t> p1 = {bos, 777, 888, 999, 111};
    eng.select_slot(1);
    eng.reset();
    std::vector<uint32_t> ref1;
    for (uint32_t i = 0; i < p1.size(); ++i) ref1.push_back(eng.step(p1[i], i));

    eng.select_slot(0);
    eng.reset();
    for (uint32_t i = 0; i < 4; ++i) (void)eng.step(seq[i], i);
    eng.select_slot(1);
    eng.reset();
    for (uint32_t i = 0; i < 3; ++i) (void)eng.step(p1[i], i);

    const std::vector<uint32_t> mixed = eng.verify_rows({{0, {seq[4], seq[5]}}, {1, {p1[3], p1[4]}}});
    CHECK_EQ(mixed.size(), size_t(4));
    CHECK_EQ(mixed[0], ref_ids[4]);
    CHECK_EQ(mixed[1], ref_ids[5]);
    CHECK_EQ(mixed[2], ref1[3]);
    CHECK_EQ(mixed[3], ref1[4]);
    eng.commit_rows({{0, 2, 0}, {1, 2, 2}});
    eng.select_slot(0);
    }
    std::printf("  [2] multi-row verify (M=2,4,8,16) + multi-slot verify_rows bitwise M=1 OK\n");
  }

  // 3. 2-chunk-in-flight TP prefill consistency + block_hook snapshot/restore across 2048-token sliding window.
  {
    const std::vector<uint32_t> p_short = make_prompt(bos, 256);
    eng.reset();
    const uint32_t id_1ch = eng.prefill(p_short, nullptr, nullptr, /*chunk_rows=*/256);
    const std::vector<float> log_1ch = eng.logits();
    const std::vector<uint32_t> gen_1ch = eng.generate(4);

    eng.reset();
    eng.poison_scratch();
    const uint32_t id_4ch = eng.prefill(p_short, nullptr, nullptr, /*chunk_rows=*/64);
    const std::vector<float> log_4ch = eng.logits();
    const std::vector<uint32_t> gen_4ch = eng.generate(4);
    // a row's bits do not depend on the chunk it is read in: one chunk of 256 rows against four of 64
    CHECK(std::memcmp(log_1ch.data(), log_4ch.data(), log_1ch.size() * sizeof(float)) == 0);
    CHECK_EQ(id_1ch, id_4ch);
    CHECK(gen_1ch == gen_4ch);

    // 2,304 tokens (2048 + 256): capture mid-prompt hook at 2048, restore, prefill tail, assert bit-identical!
    const std::vector<uint32_t> p_long = make_prompt(bos, 2304);
    std::vector<uint8_t> snap_state(eng.state_bytes());
    std::vector<uint8_t> snap_kv(eng.kv_bytes(2048));
    bool got_2048 = false;
    eng.reset();
    eng.set_block_hook([&](uint32_t end_pos, bool is_block) {
      if (end_pos == 2048 && is_block) {
        eng.save_state(snap_state.data());
        eng.save_kv(0, 2048, snap_kv.data());
        got_2048 = true;
      }
    });
    const uint32_t id_cold = eng.prefill(p_long, nullptr, nullptr, /*chunk_rows=*/1024);
    eng.set_block_hook(nullptr);
    CHECK(got_2048);
    const std::vector<float> log_cold = eng.logits();
    const std::vector<uint32_t> gen_cold = eng.generate(4);

    eng.reset();
    eng.poison_scratch();
    eng.load_state(snap_state.data(), 2048);
    eng.load_kv(0, 2048, snap_kv.data());
    const std::vector<uint32_t> tail(p_long.begin() + 2048, p_long.end());
    const uint32_t id_warm = eng.prefill(tail, nullptr, nullptr, /*chunk_rows=*/1024);
    const std::vector<float> log_warm = eng.logits();
    const std::vector<uint32_t> gen_warm = eng.generate(4);
    CHECK_EQ(id_cold, id_warm);
    CHECK(log_cold == log_warm);
    CHECK(gen_cold == gen_warm);
    std::printf("  [3] 2-chunk-in-flight prefill, chunks of 256 == 64 bitwise + 2048-block hook snapshot/restore "
                "bitwise OK\n");
  }

  // 4. DFlash 2 TP drafter: greedy speculative decode == plain decode bit-for-bit + snapshot/restore.
  if (!dflash_snap.empty()) {
    eng.attach_drafter(dflash_snap);
    const std::vector<uint32_t> p = make_prompt(bos, 128);
    eng.reset();
    const uint32_t first_plain = eng.prefill(p);
    std::vector<uint32_t> plain = {first_plain};
    for (uint32_t i = 0; i < 15; ++i) plain.push_back(eng.step(plain.back(), eng.position()));

    eng.reset();
    const uint32_t first_spec = eng.prefill(p);
    CHECK_EQ(first_spec, first_plain);
    std::vector<uint32_t> spec = {first_spec};
    uint32_t cur = first_spec;
    uint64_t proposed = 0, accepted = 0, rounds = 0;
    while (spec.size() < plain.size()) {
      const uint32_t remain = uint32_t(plain.size() - spec.size());
      const uint32_t k = std::min<uint32_t>(15u, remain);
      const auto& d_out = eng.propose(cur, k, 0.f, 0);
      std::vector<uint32_t> drafts(k), rows;
      rows.push_back(cur);
      for (uint32_t j = 0; j < k; ++j) {
        drafts[j] = d_out.id(j);
        rows.push_back(drafts[j]);
      }
      const std::vector<uint32_t> pred = eng.verify_spec_greedy(rows);
      const server::AcceptResult a = server::accept_greedy(pred.data(), drafts.data(), k);
      const uint32_t take = std::min<uint32_t>(a.accepted, remain - 1);
      eng.commit_spec(take + 1);
      for (uint32_t j = 0; j < take; ++j) spec.push_back(drafts[j]);
      cur = (take < a.accepted) ? drafts[take] : a.next_token;
      if (spec.size() < plain.size()) spec.push_back(cur);
      proposed += k;
      accepted += a.accepted;
      ++rounds;
    }
    CHECK(spec == plain);
    // Snapshot/restore of TP-sharded DFlash 2 KV rings must yield bit-identical draft proposals.
    std::vector<uint8_t> df_state(eng.state_bytes()), df_kv(eng.kv_bytes(eng.position()));
    const uint32_t df_pos = eng.position();
    eng.save_state(df_state.data());
    eng.save_kv(0, df_pos, df_kv.data());
    const auto d_before = eng.propose(cur, 15, 0.f, 0);
    std::vector<uint32_t> ids_before(15);
    for (uint32_t j = 0; j < 15; ++j) ids_before[j] = d_before.id(j);
    eng.reset();
    eng.poison_scratch();
    eng.load_state(df_state.data(), df_pos);
    eng.load_kv(0, df_pos, df_kv.data());
    const auto d_after = eng.propose(cur, 15, 0.f, 0);
    for (uint32_t j = 0; j < 15; ++j) CHECK_EQ(d_after.id(j), ids_before[j]);
    std::printf("  [4] DFlash 2 TP speculative decode == plain decode bitwise + ring snapshot/restore (%llu rounds, "
                "%llu/%llu accepted)\n",
                (unsigned long long)rounds, (unsigned long long)accepted, (unsigned long long)proposed);
  }

  // 5. Calls that fail, each on a request restored to the same state: a list left out of a plain step, of a verify,
  //    of a draft and of a commit; a submit refused on either card; a step whose wait ran out with its list still
  //    running; a prompt pass whose wait ran out; a throw inside the prompt walk. Each time the call throws, the
  //    request is refused (its saves too) until its own reset() or load_state(), the request beside it goes on with its
  //    own ids, and the restored or reset request then gives the ids of the run that never failed.
  {
    const std::vector<uint32_t> p = make_prompt(bos, 64);
    const std::vector<uint32_t> p_long = make_prompt(bos, 3072);
    const uint32_t P0 = uint32_t(p.size());
    std::vector<uint32_t> ref1;   // the request beside: its ids, a step after each failure
    uint32_t i1 = 0;
    if (two) {
      eng.select_slot(1);
      eng.reset();
      for (uint32_t i = 0; i < 16; ++i) ref1.push_back(eng.step(p[i + 1], i));
      eng.reset();
      eng.select_slot(0);
    }
    eng.select_slot(0);
    eng.reset();
    const uint32_t h0 = eng.prefill(p);
    std::vector<uint8_t> st(eng.state_bytes()), kv(eng.kv_bytes(P0)), tmp(eng.state_bytes());
    eng.save_state(st.data());
    eng.save_kv(0, P0, kv.data());
    const auto run4 = [&] {
      std::vector<uint32_t> out;
      for (uint32_t t = h0, i = 0; i < 4; ++i) out.push_back(t = eng.step(t, eng.position()));
      return out;
    };
    const std::vector<uint32_t> good = run4();
    uint32_t n_fail = 0;
    const auto failed = [&](const char* what, auto&& call) {
      CHECK(throws(call));
      CHECK(throws([&] { (void)eng.step(bos, eng.position()); }));
      CHECK(throws([&] { eng.save_state(tmp.data()); }));
      CHECK(throws([&] { eng.save_kv(0, 1, tmp.data()); }));
      eng.set_timeouts_ms(30000, 120000);
      if (two) {   // its state was not the failed call's: it goes on, the crossings restarted under it
        eng.select_slot(1);
        CHECK_EQ(eng.step(p[i1 + 1], i1), ref1[i1]);
        ++i1;
        eng.select_slot(0);
      }
      if (n_fail++ % 2 == 0) {   // a restore, with no reset between
        eng.load_state(st.data(), P0);
        eng.load_kv(0, P0, kv.data());
      } else {
        eng.reset();
        CHECK_EQ(eng.prefill(p), h0);
      }
      CHECK(run4() == good);
      std::printf("      %s: refused, then the unfailed run's ids\n", what);
    };
    failed("a step without card 1's list", [&] {
      eng.drop_next(1);
      (void)eng.step(good[3], eng.position());
    });
    failed("a verify without card 1's list", [&] {
      eng.drop_next(1);
      (void)eng.verify_spec_greedy({good[3], good[2], good[1]});
    });
    if (eng.has_drafter()) {
      failed("a draft without card 0's list", [&] {
        eng.drop_next(0);
        (void)eng.propose(good[3], 4, 0.f, 0);
      });
      failed("a commit without card 1's list", [&] {
        (void)eng.verify_spec_greedy({good[3], good[2]});
        eng.drop_next(1);
        eng.commit_spec(1);
      });
    }
    for (uint32_t r = 0; r < 2; ++r)
      failed(r == 0 ? "card 0's submit refused" : "card 1's submit refused", [&] {
        eng.refuse_next(r);
        (void)eng.step(good[3], eng.position());
      });
    failed("a step whose wait ran out, its list still running", [&] {
      eng.set_timeouts_ms(1, 120000);
      eng.drop_next(1);
      (void)eng.step(good[3], eng.position());
    });
    failed("a prompt pass whose wait ran out", [&] {
      eng.reset();
      eng.set_timeouts_ms(30000, 1);
      (void)eng.prefill(p_long, nullptr, nullptr, 1024);
    });
    // two chunks in flight: between two units (an odd count), after card 0's part of a unit (an even one), and inside
    // a part, where a kernel binary missing at its first use throws
    for (const auto& [parts, in_part] : {std::pair<uint32_t, bool>{121, false}, {240, false}, {181, true}}) {
      failed("a throw inside the prompt walk", [&] {
        eng.reset();
        eng.throw_in_walk(parts, in_part);
        try {
          (void)eng.prefill(p_long, nullptr, nullptr, 1024);
        } catch (...) {
          CHECK(eng.prompt_lists_idle());   // both cards came to rest before the error went on
          throw;
        }
      });
    }
    if (two) {
      // A row step refused before it runs (the failed step before it still running) names no request afterwards: the
      // next failed step of request 0 takes request 0's state alone, and request 1 goes on.
      eng.reset();
      CHECK_EQ(eng.prefill(p), h0);
      eng.set_timeouts_ms(1, 120000);
      eng.drop_next(1);
      CHECK(throws([&] { (void)eng.step(h0, eng.position()); }));
      const std::vector<runtime::muse::MuseTpEngine::RowRun> rows{{1, {p[i1 + 1]}}};
      const bool held = throws([&] { (void)eng.verify_rows(rows); });
      eng.set_timeouts_ms(30000, 120000);
      if (!held) {   // the row step ran: request 1 back where it stood
        eng.select_slot(1);
        eng.reset();
        for (uint32_t i = 0; i < i1; ++i) CHECK_EQ(eng.step(p[i + 1], i), ref1[i]);
        eng.select_slot(0);
      }
      eng.reset();
      CHECK_EQ(eng.prefill(p), h0);
      eng.drop_next(1);
      CHECK(throws([&] { (void)eng.step(h0, eng.position()); }));
      CHECK(throws([&] { (void)eng.step(h0, eng.position()); }));   // refused: the failed step was its own
      eng.select_slot(1);
      CHECK_EQ(eng.step(p[i1 + 1], i1), ref1[i1]);
      ++i1;
      eng.select_slot(0);
      eng.reset();
      CHECK_EQ(eng.prefill(p), h0);
      CHECK(run4() == good);
      std::printf("      a row step refused before it ran%s: the next failed step took its own request\n",
                  held ? "" : " (the failed step had ended, the row step ran)");
      eng.select_slot(1);
      eng.reset();
      eng.select_slot(0);
    }
    std::printf("  [5] %u failed calls: the request refused until its reset or restore, the other one going on OK\n",
                n_fail);
  }

  // 6. A prompt pass stopped by its hook at a snapshot point (a cancelled request), the chunk behind it in flight: the
  //    other request's ids stay its own, the stopped one is refused until its restore, which needs no reset and then
  //    gives the uncancelled run's logits and ids. Twice, so a second cancel meets the first's state. With room for
  //    it the snapshot point is 8192, where the sliding layers' rings wrap.
  {
    const uint32_t stop = kMaxLen >= 12288 ? 8192 : 2048;
    const std::vector<uint32_t> p = make_prompt(bos, stop + 1024);
    const std::vector<uint32_t> p1 = {bos, 777, 888, 999, 111};
    std::vector<uint32_t> ref1;
    if (two) {
      eng.select_slot(1);
      eng.reset();
      for (uint32_t i = 0; i < p1.size(); ++i) ref1.push_back(eng.step(p1[i], i));
      eng.reset();
      for (uint32_t i = 0; i < 3; ++i) (void)eng.step(p1[i], i);
    }

    eng.select_slot(0);
    eng.reset();
    const uint32_t id_cold = eng.prefill(p, nullptr, nullptr, /*chunk_rows=*/1024);
    const std::vector<float> log_cold = eng.logits();
    const std::vector<uint32_t> gen_cold = eng.generate(4);

    std::vector<uint8_t> snap_state(eng.state_bytes()), snap_kv(eng.kv_bytes(stop));
    struct Stop {};
    const std::vector<uint32_t> tail(p.begin() + stop, p.end());
    for (uint32_t round = 0; round < 2; ++round) {
      bool stopped = false;
      try {
        if (round == 0) {
          eng.reset();
          eng.set_block_hook([&](uint32_t end_pos, bool) {
            if (end_pos != stop) return;
            eng.save_state(snap_state.data());
            eng.save_kv(0, stop, snap_kv.data());
            throw Stop{};
          });
          (void)eng.prefill(p, nullptr, nullptr, 1024);
        } else {   // the restored request's own tail, cancelled at its first snapshot point
          eng.set_block_hook([&](uint32_t, bool) { throw Stop{}; });
          (void)eng.prefill(tail, nullptr, nullptr, 512);
        }
      } catch (const Stop&) {
        stopped = true;
      }
      CHECK(stopped);
      eng.set_block_hook(nullptr);
      CHECK(throws([&] { (void)eng.step(bos, eng.position()); }));
      if (two && round == 0) {
        eng.select_slot(1);   // the other request goes on beside the stopped one
        CHECK_EQ(eng.step(p1[3], 3), ref1[3]);
        eng.select_slot(0);
      }
      eng.load_state(snap_state.data(), stop);
      eng.load_kv(0, stop, snap_kv.data());
    }
    CHECK_EQ(eng.prefill(tail, nullptr, nullptr, 1024), id_cold);
    CHECK(eng.logits() == log_cold);
    CHECK(eng.generate(4) == gen_cold);
    if (two) {
      eng.select_slot(1);
      CHECK_EQ(eng.step(p1[4], 4), ref1[4]);
      eng.reset();
      eng.select_slot(0);
    }
    std::printf("  [6] a prompt pass stopped at %u: restore without a reset == the uncancelled run OK\n", stop);
  }

  // What each card's engine allocated against the plan: the planner counts every buffer but this engine's residual
  // taps and the l0 pass's weight copies, which take what the plan leaves.
  {
    namespace rm = runtime::muse;
    // One request without a drafter never verifies in a server, so the plan has no verify scratch; part 2 above does.
    const size_t plan = rm::sizes(eng.desc(), rm::whole_pool(kMaxLen, kSeqs), pf_w4a8, 2).total() +
                        (eng.has_drafter() ? rm::muse_dflash_bytes(eng.desc(), kSeqs, 2)
                         : kSeqs == 1      ? rm::verify_scratch_bytes(eng.desc(), 2)
                                           : 0);
    const size_t taps = size_t(eng.desc().layers + 1) * eng.desc().hidden * 2;
    for (uint32_t r = 0; r < 2; ++r) {
      const size_t used = eng.device_bytes(r) - eng.weight_copy_bytes(r);
      std::printf("  card %u: %.1f MB allocated beside %.1f MB of weight copies, %.1f MB planned\n", r,
                  double(used) / 1e6, double(eng.weight_copy_bytes(r)) / 1e6, double(plan + taps) / 1e6);
      CHECK(used <= plan + taps + (size_t(1) << 20));
    }
  }

  std::printf("muse_tp_test OK\n");
  return 0;
}
