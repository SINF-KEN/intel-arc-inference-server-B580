// Restores: Qwen4ExpEngine's prefix-cache snapshot
// calls on the card with a checkpoint - GPU only (labels checkpoint;qwen4exp). The synthetic checkpoints
// (make_synth.py: 4 real-width layers - three GDN, the PLE layer among them, one QSA) carry it; our export truncated
// at --layers 18 when present. The host side (the layouts, round trips across placements) is
// qwen4exp_snapshot_test's.
//
//   qwen4exp_snapshot_gpu_test <checkpoint> <ids> [layers:N] [int8] [mtp] [kv8] [ssd]
//
// `kv8`: the int8 KV cache (its scales ride the snapshots as their own runs) - every check the same.
//
// `ssd`: the PLE table's rows read from the drive - every check the same, then f: a prompt pass whose launch the driver
// refuses while the card's list waits for those rows. The prefill throws that error at once, a restore (b70-serve's
// next request) and a reset both continue bitwise the cold run, and the engine's destructor returns after another.
//
// `stuck`: f's refused launch, then a list the driver never reports ended (as a full card's): this program runs itself
// (`stuck-child`) and that process must end by itself, with code 1, within 90 s.
//
// `mtp`: the head loaded - the snapshots carry its open-block keys, R_{p-1}, its K / V and compressed keys
// (the head's last), every continuation runs draft / verify / commit at K = 2, and the head's R, K / V
// and keys of [0, pos - 1) are compared too.
//
// The prompt: <ids> cycled to kN = 5004 positions (3 chunks: the QSA selection is active past 2050); then 32 greedy
// ids. The block hook is set in every run, so every run's chunks end at the same block ends.
//   on one card:
//     0. state_bytes() / kv_bytes(n) are runtime::qwen4exp::state_snapshot_bytes / kv_snapshot_bytes;
//     a. restores at the BLOCK ENDS 2048 and 4096 and at the GRID POINT 4992 (the last multiple of 64 below kN; the
//        hook's own saves during the cold prefill): reset, load_kv(0, at) + load_state(at), prefill the tail, 32
//        greedy ids - the ids, the last logits, routes, selections, every layer's persistent bytes (KV, compressed
//        keys, tail rings, GDN states and conv rings, the PLE rings) and the PLE ids BITWISE the cold run's
//        (qwen4exp_rig::read_state);
//     e. a restore at a SHORTER PROMPT's grid point (b70-serve's prompt hit: a prompt of 3000 ids, its hook's save at
//        2944) and the tail prefilled from there - the 64-position sub-chunks of the tail fall as in the cold run, which
//        ran [2048, 4096) as one chunk: bitwise the cold run's;
//     b. restores at the REQUEST ENDS 2049, 2050, 2051 (the QSA cut), 2052 and 5000: a session that prefilled [0, at),
//        saved there and prefilled the rest, against a reset + restore + the same tail prefill - bitwise (against ONE
//        cold prefill of the whole prompt a split off the 64-row grid differs where GDN WY sub-chunks move, plan
//        21);
//     c. the history before 0: a restore at 1 (one id prefilled) continues bitwise (the PLE ids before 0 are EOS on
//        the host, the conv rows zeros).
// Exit 77 (SKIP) when the checkpoint is absent.

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <sys/wait.h>
#include <cstring>
#include <map>
#include <string>
#include <vector>

#include "check.h"
#include "contract_death.h"
#include "qwen4exp_rig.h"
#include "runtime/prefill_chunks.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/refuse_launch.h"

namespace {

namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kMaxLen = 8192, kN = 5004, kGen = 32;

struct Saved {
  std::vector<uint8_t> state, kv;   // the state at `at` and the blocks [0, at)
};

Saved save(rq::Qwen4ExpEngine& e) {
  Saved s;
  const uint32_t at = e.pos();
  s.state.resize(e.state_bytes());
  s.kv.resize(e.kv_bytes(at));
  e.save_state(s.state.data());
  e.save_kv(0, at, s.kv.data());
  return s;
}

void restore(rq::Qwen4ExpEngine& e, const Saved& s, uint32_t at) {
  e.load_kv(0, at, s.kv.data());
  e.load_state(s.state.data(), at);
  CHECK_EQ(e.pos(), at);
}

struct Out {
  Ids ids;
  qwen4exp_rig::State state;
  // with the MTP head: R_{pos-1}, the head's K / V of [0, pos - 1) and its compressed keys
  std::vector<uint16_t> R, hk, hv, hkeys;
};

// The continuation: kGen greedy ids - with the MTP head through draft / verify / commit at K = 2 (greedy
// acceptance), so the snapshots' head parts are exercised, not only carried.
Ids continue_ids(rq::Qwen4ExpEngine& e) {
  if (!e.mtp()) return e.generate(kGen);
  Ids out;
  while (out.size() < kGen) {
    const uint32_t k = std::min<uint32_t>(2, e.max_verify_k());
    if (k == 0) {
      out.push_back(e.generate(1)[0]);
      continue;
    }
    const uint32_t x = e.pending();
    e.draft(k);
    e.verify(k);
    uint32_t j = 0;
    while (j < k && e.draft_ids()[j] == e.verify_ids()[j]) ++j;
    out.push_back(x);
    for (uint32_t i = 0; i < j; ++i) out.push_back(e.draft_ids()[i]);
    e.commit(j, e.verify_ids()[j]);
  }
  out.resize(kGen);
  return out;
}

Out finish(rq::Qwen4ExpEngine& e) {
  Out o;
  o.ids = continue_ids(e);
  o.state = qwen4exp_rig::read_state(e);
  if (e.mtp()) {
    const uint32_t n = e.pos() - 1;   // the head holds [0, pos - 1)
    o.R = e.read_mtp_R();
    o.hk = e.read_mtp_kv(0, n, false);
    o.hv = e.read_mtp_kv(0, n, true);
    o.hkeys = e.read_mtp_idx_keys(0, n / 4);
  }
  return o;
}

Ids slice(const Ids& v, size_t a, size_t b) { return Ids(v.begin() + a, v.begin() + b); }

bool report(const std::string& what, const Out& got, const Out& want) {
  std::string diff = qwen4exp_rig::first_difference(got.state, want.state);
  if (diff.empty() && got.R != want.R) diff = "the head's R";
  if (diff.empty() && (got.hk != want.hk || got.hv != want.hv)) diff = "the head's K / V";
  if (diff.empty() && got.hkeys != want.hkeys) diff = "the head's compressed keys";
  const bool ok = got.ids == want.ids && diff.empty();
  std::printf("  %s: ids %s, state %s\n", what.c_str(), got.ids == want.ids ? "bitwise" : "DIFFER",
              diff.empty() ? "bitwise" : ("DIFFERS at " + diff).c_str());
  return ok;
}

// d's diagnostic: where two sessions at the same pos differ in what a session reads - per QSA layer the first K / V row
// and compressed-key block below pos, the tail ring's slots; per GDN layer the state and the conv ring's slots; the
// PLE layer's id / conv ring slots.
void print_state_diff(rq::Qwen4ExpEngine& e, const qwen4exp_rig::State& got, const qwen4exp_rig::State& want) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  const uint32_t pos = e.pos(), L = e.max_len();
  const auto first_row = [](const uint8_t* a, const uint8_t* b, size_t row, size_t n) -> int64_t {
    for (size_t i = 0; i < n; ++i)
      if (std::memcmp(a + i * row, b + i * row, row) != 0) return int64_t(i);
    return -1;
  };
  const auto slots = [](const uint8_t* a, const uint8_t* b, size_t row, size_t n) {
    std::string s;
    for (size_t i = 0; i < n; ++i)
      if (std::memcmp(a + i * row, b + i * row, row) != 0) s += " " + std::to_string(i);
    return s.empty() ? std::string(" none") : s;
  };
  for (uint32_t l = 0; l < d.layers; ++l) {
    const uint8_t* a = got.layers[l].data();
    const uint8_t* b = want.layers[l].data();
    if (d.is_qsa(l)) {
      const size_t row = size_t(d.kv_n()) * 2, kv = size_t(L) * row, kb = size_t(d.idx_dim) * 2, ks = rq::idx_key_slot_bytes(d);
      std::printf("     L%u QSA (pos %u): first K row differing %lld, V row %lld, key block %lld (of %u); tail slots"
                  " differing:%s\n", l, pos, (long long)first_row(a, b, row, pos), (long long)first_row(a + kv, b + kv, row, pos),
                  (long long)first_row(a + 2 * kv, b + 2 * kv, ks, pos / 4), pos / 4,
                  slots(a + 2 * kv + size_t(L / 4) * ks, b + 2 * kv + size_t(L / 4) * ks, kb, rq::kIdxTail).c_str());
    } else {
      const size_t S = rq::gdn_state_bytes_per_layer(d), R = rq::conv_ring_bytes_per_layer(d) / rq::kConvRing;
      std::printf("     L%u GDN: state %s; conv slots differing:%s (live: %u %u %u)\n", l,
                  std::memcmp(a, b, S) ? "DIFFERS" : "equal", slots(a + S, b + S, R, rq::kConvRing).c_str(),
                  (pos - 3) % rq::kConvRing, (pos - 2) % rq::kConvRing, (pos - 1) % rq::kConvRing);
    }
    if (l == d.ple_layer) {
      const size_t off = got.layers[l].size() - rq::ple_state_bytes(d), R = size_t(d.hc_n()) * 2;
      std::printf("     L%u PLE: id slots differing:%s; conv slots differing:%s (pos %% 16 = %u)\n", l,
                  slots(a + off, b + off, 4, rq::kPleRing).c_str(),
                  slots(a + off + rq::kPleConvOff, b + off + rq::kPleConvOff, R, rq::kPleRing).c_str(), pos % 16);
    }
  }
}

// f: the prompt's pass with its n-th launch behind the wait refused. True when prefill threw that error at once.
bool refused(rq::Qwen4ExpEngine& e, const Ids& prompt, int n) {
  e.reset();
  refuse_after = n;
  const auto t0 = std::chrono::steady_clock::now();
  std::string what;
  try {
    e.prefill(prompt);
  } catch (const std::exception& x) {
    what = x.what();
  }
  const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  const bool ok = refuse_after == 0 && what.find("0x70000003") != std::string::npos && s < 10.0;
  std::printf("  f. launch %d behind the wait refused: %s after %.2f s\n", n, what.empty() ? "NO ERROR" : what.c_str(), s);
  refuse_after = 0;
  return ok;
}

int run_default(rq::Qwen4ExpEngine& e, const Ids& prompt, bool ssd) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  bool ok = true;
  CHECK_EQ(e.state_bytes(), rq::state_snapshot_bytes(d, e.mtp()));
  CHECK_EQ(e.kv_bytes(4096), rq::kv_snapshot_bytes(d, 0, 4096, e.mtp()));
  std::printf("0. state %zu B, blocks %zu B a position (%u layers)\n", e.state_bytes(), e.kv_bytes(4) / 4, d.layers);

  // a. the block ends: the hook saves at 2048 and 4096 during the cold prefill.
  std::map<uint32_t, Saved> at_hook;
  e.set_block_hook([&](uint32_t end, bool) { at_hook[end] = save(e); });
  e.reset();
  e.prefill(prompt);
  CHECK(at_hook.count(4096) && at_hook.count(kN) && at_hook.count(2048) && at_hook.count(uint32_t(runtime::prefill_grid_point(kN))));
  const Out cold = finish(e);
  const std::map<uint32_t, Saved> cold_saves = at_hook;   // b / c below re-save at 2048 / 4096 from other chunkings
  for (uint32_t at : {2048u, 4096u, uint32_t(runtime::prefill_grid_point(kN))}) {
    e.reset();
    restore(e, at_hook.at(at), at);
    e.prefill(slice(prompt, at, kN));
    ok = report(std::string(at % 2048 ? "a. restore at the grid point " : "a. restore at the block end ") +
                    std::to_string(at),
                finish(e), cold) && ok;
  }

  // e. a shorter prompt's grid point: its prompt pass (hooked, as b70-serve's) saves there; the whole prompt's tail
  //    prefilled from it is the cold run's.
  {
    constexpr uint32_t kShort = 3000;
    const uint32_t kAt = uint32_t(runtime::prefill_grid_point(kShort));
    at_hook.clear();
    e.reset();
    e.prefill(slice(prompt, 0, kShort));
    CHECK(at_hook.count(kAt));
    e.reset();
    restore(e, at_hook.at(kAt), kAt);
    e.prefill(slice(prompt, kAt, kN));
    ok = report("e. restore at a " + std::to_string(kShort) + "-id prompt's grid point " + std::to_string(kAt),
                finish(e), cold) && ok;
  }

  // b / c. request ends: the uncached session (prefill to `at`, save, prefill the rest) against a restore.
  for (uint32_t at : {2049u, 2050u, 2051u, 2052u, 5000u, 1u}) {
    e.reset();
    e.prefill(slice(prompt, 0, at));
    const Saved s = save(e);
    e.prefill(slice(prompt, at, kN));
    const Out ref = finish(e);
    e.reset();
    restore(e, s, at);
    e.prefill(slice(prompt, at, kN));
    ok = report(std::string(at == 1 ? "c" : "b") + ". restore at the request end " + std::to_string(at), finish(e), ref) &&
         ok;
  }

  // d. b70-serve's case: a restore with NO reset, over the session of ANOTHER, longer prompt (the same
  //    ids to kDiverge, then others) - what the card holds past the restored position is that prompt's, not zeros.
  //    The continuation must still be the cold run's: the ids and the last logits, routes and selections bitwise.
  {
    constexpr uint32_t kDiverge = 942;   // the two prompts share 942 ids
    Ids other(kN + 11);
    for (uint32_t i = 0; i < other.size(); ++i)
      other[i] = i < kDiverge ? prompt[i] : prompt[(i * 7 + 3) % kN];
    for (uint32_t at : {2048u, 4096u}) {
      e.set_block_hook([](uint32_t, bool) {});   // the same chunk ends as the cold run's
      e.reset();
      e.prefill(other);
      (void)continue_ids(e);
      restore(e, cold_saves.at(at), at);   // no reset: the server's Restore
      e.prefill(slice(prompt, at, kN));
      const Ids ids = continue_ids(e);
      const qwen4exp_rig::State s = qwen4exp_rig::read_state(e);
      std::string diff;
      if (s.logits != cold.state.logits) diff = "logits";
      else if (s.routes != cold.state.routes) diff = "route rows";
      else if (s.selections != cold.state.selections) diff = "selections";
      else if (s.diag != cold.state.diag) diff = "the selection diagnostics";
      size_t first = 0;
      while (first < ids.size() && ids[first] == cold.ids[first]) ++first;
      std::printf("  d. restore at %u over another prompt's session (no reset): ids %s, last step %s\n", at,
                  ids == cold.ids ? "bitwise" : ("DIFFER from id " + std::to_string(first)).c_str(),
                  diff.empty() ? "bitwise" : ("DIFFERS at " + diff).c_str());
      ok = ids == cold.ids && diff.empty() && ok;
      if (!diff.empty() || ids != cold.ids) print_state_diff(e, s, cold.state);
    }
  }
  // f. the refused launches; then what the next request does: a restore without a reset (the state first, as
  //    server::PrefixSlots), or a cold prompt.
  for (int n : {1, 40}) {
    if (!ssd) break;
    e.set_block_hook([](uint32_t, bool) {});
    ok = refused(e, prompt, n) && ok;
    const Saved& s = cold_saves.at(2048);
    e.load_state(s.state.data(), 2048);
    e.load_kv(0, 2048, s.kv.data());
    e.prefill(slice(prompt, 2048, kN));
    ok = report("f. restore after it", finish(e), cold) && ok;
    ok = refused(e, prompt, n) && ok;
    e.reset();
    e.prefill(prompt);
    ok = report("f. cold prompt after it", finish(e), cold) && ok;
  }
  if (ssd) ok = refused(e, prompt, 1) && ok;   // main destroys the engine as this leaves it
  e.set_block_hook({});
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  const std::string last = argc > 3 ? argv[argc - 1] : "";
  if (last == "stuck") {
    std::string cmd;
    for (int i = 0; i + 1 < argc; ++i) cmd += "'" + std::string(argv[i]) + "' ";
    std::fflush(stdout);
    const auto t0 = std::chrono::steady_clock::now();
    const int st = std::system((cmd + "stuck-child").c_str());
    const double s = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    const int rc = WIFEXITED(st) ? WEXITSTATUS(st) : -1;
    if (rc == 77) return 77;
    std::printf("qwen4exp_snapshot_gpu_test: a list that never ends: exit code %d after %.1f s: %s\n", rc, s,
                rc == 1 && s < 90 ? "OK" : "FAILED");
    return rc == 1 && s < 90 ? 0 : 1;
  }
  std::string why;
  const std::string snapdir = qwen4exp_rig::qwen4exp_snapshot(argc > 1 ? argv[1] : "", &why);
  if (snapdir.empty()) {
    std::printf("SKIP: no Qwen3.8-Flash-Next checkpoint at '%s' (%s)\n", argc > 1 ? argv[1] : "", why.c_str());
    return 77;
  }
  qwen4exp_rig::Options o;
  o.max_len = kMaxLen;
  bool stuck = false;
  for (int i = 3; i < argc; ++i) {
    const std::string x = argv[i];
    if (x.rfind("layers:", 0) == 0) {
      o.layers = uint32_t(std::strtoul(x.c_str() + 7, nullptr, 10));
    } else if (x == "int8") {
      o.int8_head = true;
    } else if (x == "mtp") {
      o.mtp = true;
    } else if (x == "kv8") {
      o.kv8 = true;
    } else if (x == "stuck-child") {
      stuck = true;
    } else if (x == "ssd") {
      o.ple_ssd = true;
    } else {
      std::fprintf(stderr, "qwen4exp_snapshot_gpu_test: unknown flag %s (layers:N, int8, mtp, kv8, ssd)\n",
                   x.c_str());
      return 2;
    }
  }
  const model::Qwen4ExpDesc pre = loader::qwen4exp_checkpoint_desc(snapdir, o.layers);
  const Ids base = qwen4exp_rig::read_ids(argc > 2 ? argv[2] : "", pre.vocab);
  CHECK(!base.empty());
  Ids ids(kN);
  for (uint32_t i = 0; i < kN; ++i) ids[i] = base[i % base.size()];
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::build(rig, snapdir, o);
  rq::Qwen4ExpEngine& e = *rig.eng;
  std::printf("qwen4exp_snapshot_gpu_test: %u ids, %u layers\n", kN, e.model().desc.layers);
  if (stuck) {
    end_none = true;
    refuse_after = 40;
    bool threw = false;
    try {
      e.prefill(ids);
    } catch (const std::exception&) {
      threw = true;
    }
    CHECK(threw && never_ends);
    rig.eng.reset();
    std::printf("the engine's destructor returned\n");   // the parent wants code 1
    return 0;
  }
  // The restore's bound is a contract: a pos past max_len ends the process before any device work.
  CHECK(dies([&] { e.load_state(nullptr, e.max_len() + 1); }));
  std::printf("  load_state past max_len ends the process (a contract)\n");
  const int rc = run_default(e, ids, o.ple_ssd);
  const auto t0 = std::chrono::steady_clock::now();
  rig.eng.reset();
  std::printf("  the engine destroyed in %.2f s\n",
              std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  std::printf("qwen4exp_snapshot_gpu_test %s\n", rc == 0 ? "OK" : "FAILED");
  return rc;
}
