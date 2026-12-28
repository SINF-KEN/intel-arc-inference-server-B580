// MTP speculative decoding, the snapshots' restore and the server's calls under tensor parallelism over two
// B70s (runtime::TpEngine with the MTP head whole on each card).
//
//   one card   runtime::Engine on card 0 with the head (freed before the TP cards load): long32k[:6000] prefilled and
//              64 greedy ids (the cold run, each deciding row kept), and its snapshot at 4096 (save_state / save_kv:
//              the one-card host layouts, the head's hidden row and KV layer included).
//   plain      --parallel tp without the head (the folded crossing, kTpDefaultCrossing): per case, prefill and 64
//              greedy ids one replay at a time, each deciding row kept - the reference the bars judge against.
//   mtp        --parallel tp with the head:
//                M1  plain ids in the head's engine (ingest / generate run verify(0) + commit) against `plain` by the
//                    golden tie rule (greedy_tie.h) - the M = 1 verify list is the plain walk with the slot build;
//                M2  greedy speculative decoding at K = 1, 2, 3 (draft -> verify -> the longest agreeing prefix ->
//                    commit) against `plain`, graded by the spec judge (tests/server/spec_judge.h, N6: the tie rule,
//                    then the f32 judges of the first divergence's context - B70_DUMP_FORCED dumps it,
//                    tools/oracle/qwen_forced.py forced-qwen with QWEN_KEYS_RE='^tp_mtp_' makes it,
//                    B70_FORCED_JUDGE reads it - the bf16-unstable rule with plain TP's replayed row, the reviewed
//                    rows); without a judge the test ends SKIP (77) "awaiting", never PASS. One tag for every K (the
//                    contexts and their judges are shared). The acceptance (accepted / drafted) is printed;
//                T1  after each run both Controls agree and the head's hidden row and KV layer are bitwise between
//                    the cards (both run the same head on the same residual);
//                the gathers: every verify row's full row (read_logits_into, both halves) has the merged id as
//                    its argmax, and a draft picked by the gathered draft row's argmax (draft(k, pick)) is the merged
//                    draft;
//                S1  the block hook under TP: long32k[:6000] fires at 4096 (the pair stride) and at the end; the
//                    snapshot taken at 4096 restored (load_state / load_kv) and the rest prefilled gives the cold
//                    run's state, KV and 64 ids BITWISE;
//                S2  one card's snapshot at 4096 restored into TP, and TP's restored into one card (a fresh Engine,
//                    card 0, after the TP cards are freed): each run's 64 ids judged against that engine's own cold
//                    run by the spec judge (the snapshot carries the other engine's rounding);
//                T4  a verify step with card 1's list dropped throws within its bounds; reset() recovers and the
//                    prose case at K = 3 gives its ids again.
//
// argv: [1] the checkpoint; [2] the mode: "gate" (the above), or "cost <depth>" - the TP cost table at a depth
// (verify at M = 1..4 and drafts k = 1..3 in units of the K = 0 iteration, interleaved rounds, medians) - the AdaptiveK
// table MtpCost::tp_int8_head records. B70_KV_CACHE selects the KV form (tp_mtp_kv8_test). The int8 head. Exits 77
// (SKIP) with fewer than two GPUs or without peer access both ways.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "forced_judge.h"
#include "spec_judge.h"
#include "golden_common.h"
#include "greedy_tie.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/control.h"
#include "runtime/engine.h"
#include "runtime/prefill_chunks.h"
#include "runtime/tp_engine.h"

namespace {
constexpr uint32_t kMaxLen = 16384;
constexpr uint32_t kGen = 64;
constexpr uint32_t kSnap = 4096;   // a block hook's snapshot point (a block end)
constexpr loader::LmHeadForm kHead = loader::LmHeadForm::Int8;
constexpr uint32_t kV = model::Qwen35::kVocab, kUsed = model::Qwen35::kVocabUsed;

struct Case {
  std::string name;
  std::vector<uint32_t> ids;
};

struct Run {
  std::vector<uint32_t> ids;
  std::vector<std::vector<float>> rows;   // rows[i] decided ids[i] (rows[0]: the prefill's, not recorded)
  uint64_t drafted = 0, accepted = 0;
  std::vector<uint8_t> state, kv;
};

// The conv rings of a saved state (the one-card layout): each GDN layer's kRing places of `row` bytes, from `at` on.
struct ConvRings {
  static constexpr size_t kD = model::Qwen35::kGdnHeadDim, kRing = runtime::PersistentDims::kConvRing;
  const model::ModelDesc& d = model::qwen38();
  size_t at = size_t(d.gdn_layers) * d.gdn_v_heads * kD * kD * 4, row = size_t(d.gdn_conv_dim()) * 2;
  size_t end() const { return at + d.gdn_layers * kRing * row; }
  size_t place(size_t layer, size_t p) const { return at + (layer * kRing + p) * row; }
  // whether the row at `pos` reads place `p`: the three positions before it
  static bool read(uint32_t pos, size_t p) { return (pos - 1 - p) % kRing < 3; }
};

// The parts of two saved states (the one-card layout) that differ at position `pos`: the GDN states, the three rows of
// each layer's conv ring that the next row reads - a prompt chunk writes its last three rows only, so the other places
// hold what an earlier chunk's end left there - and the head's hidden row. Empty: the same state. The places not read that
// differ are printed.
std::string state_parts(const std::vector<uint8_t>& a, const std::vector<uint8_t>& b, uint32_t pos) {
  const ConvRings c;
  const size_t hidden = c.end();
  CHECK(a.size() == b.size() && a.size() == hidden + size_t(c.d.hidden) * 2);
  const auto same = [&](size_t at, size_t n) { return std::equal(a.begin() + long(at), a.begin() + long(at + n), b.begin() + long(at)); };
  std::string out;
  if (!same(0, c.at)) out += " the GDN states";
  uint32_t rows = 0;
  std::string unread;
  size_t bytes = 0;
  for (size_t p = 0; p < c.kRing; ++p) {
    size_t n = 0;
    for (size_t l = 0; l < c.d.gdn_layers; ++l) {
      if (c.read(pos, p)) rows += !same(c.place(l, p), c.row);
      else
        for (size_t i = c.place(l, p); i < c.place(l, p) + c.row; ++i) n += a[i] != b[i];
    }
    if (n != 0) unread += " " + std::to_string(p);
    bytes += n;
  }
  if (rows != 0) out += " " + std::to_string(rows) + " conv rows";
  if (!same(hidden, a.size() - hidden)) out += " the head's hidden row";
  if (bytes != 0)
    std::printf("the conv rings at %u: the next row reads the places %zu, %zu and %zu of %zu; different and not read: the "
                "places%s, %zu bytes in %u layers\n", pos, (pos - 3) % c.kRing, (pos - 2) % c.kRing, (pos - 1) % c.kRing,
                c.kRing, unread.c_str(), bytes, c.d.gdn_layers);
  return out;
}

std::vector<uint8_t> bytes_of(size_t n, const std::function<void(void*)>& save) {
  std::vector<uint8_t> v(n);
  save(v.data());
  return v;
}

std::vector<float> full_row(runtime::TpEngine& e, float* pinned, uint32_t m = 0) {
  e.read_logits_into(pinned, m + 1);
  return std::vector<float>(pinned + size_t(m) * kV, pinned + size_t(m + 1) * kV);
}

uint32_t argmax_of(const float* row) {
  uint32_t b = 0;
  for (uint32_t i = 1; i < kUsed; ++i)
    if (row[i] > row[b]) b = i;
  return b;
}

// Plain greedy ids one replay at a time, each deciding row kept (generate(1) runs verify(0) + commit with the head).
template <class E, class Row>
Run plain(E& e, const std::vector<uint32_t>& prompt, const Row& row) {
  Run r;
  e.reset();
  e.prefill(prompt);
  for (uint32_t i = 0; i < kGen; ++i) {
    r.rows.push_back(i == 0 ? std::vector<float>{} : row());
    r.ids.push_back(e.generate(1).at(0));
  }
  return r;
}

// Greedy speculative decoding at a fixed K (b70-decode's generate_mtp): exactly kGen ids.
Run speculative(runtime::TpEngine& e, uint32_t K, bool check_gathers, float* pinned, bool prefilled = false,
                const std::vector<uint32_t>& prompt = {}) {
  Run r;
  if (!prefilled) {
    e.reset();
    e.prefill(prompt);
  }
  while (r.ids.size() < kGen) {
    const uint32_t k = std::min(K, e.max_verify_k());
    const uint32_t x = e.pending();
    uint32_t j = 0;
    if (k == 0) {
      e.verify(0);
      e.commit(0, e.verify_ids()[0]);
    } else {
      if (check_gathers) {
        // The gathers on the draft rows: the gathered row's argmax is the merged draft.
        e.draft(k, [&](uint32_t i) {
          e.read_draft_logits_into(pinned, i);
          const uint32_t a = argmax_of(pinned);
          // the merged device winner (both head Controls' out_token before the pick)
          CHECK_EQ(a, e.mtp_buffers(0)->hctl.as<runtime::Control>()->out_token[0]);
          CHECK_EQ(a, e.mtp_buffers(1)->hctl.as<runtime::Control>()->out_token[0]);
          return a;
        });
      } else {
        e.draft(k);
      }
      e.verify(k);
      if (check_gathers) {   // The gathers on the verify rows
        e.read_logits_into(pinned, k + 1);
        for (uint32_t m = 0; m <= k; ++m) CHECK_EQ(argmax_of(pinned + size_t(m) * kV), e.verify_ids()[m]);
      }
      while (j < k && e.draft_ids()[j] == e.verify_ids()[j]) ++j;
      e.commit(j, e.verify_ids()[j]);
    }
    r.ids.push_back(x);
    for (uint32_t i = 0; i < j && r.ids.size() < kGen; ++i) r.ids.push_back(e.draft_ids()[i]);
    r.drafted += k;
    r.accepted += j;
  }
  r.ids.resize(kGen);
  return r;
}

// T1 after a run: one Control, and the head's hidden row and KV layer bitwise between the cards.
void t1(runtime::TpEngine& e, uint32_t pos) {
  const runtime::Control& a = e.control(0);
  const runtime::Control& b = e.control(1);
  CHECK_EQ(a.pos, b.pos);
  CHECK_EQ(a.cur_token[0], b.cur_token[0]);
  CHECK_EQ(a.gdn_live, b.gdn_live);
  const runtime::MtpBuffers* m0 = e.mtp_buffers(0);
  const runtime::MtpBuffers* m1 = e.mtp_buffers(1);
  l0::CmdList i0 = l0::CmdList::immediate(e.context(0));
  l0::CmdList i1 = l0::CmdList::immediate(e.context(1));
  std::vector<uint8_t> h0(m0->hh.size()), h1(m1->hh.size());
  const size_t row = size_t(e.model(0).desc->hidden) * 2;
  i0.copy(h0.data(), m0->hh.ptr(), row);
  i1.copy(h1.data(), m1->hh.ptr(), row);
  CHECK(std::memcmp(h0.data(), h1.data(), row) == 0);
  const size_t kvb = size_t(pos) * m0->kv_lay.row_bytes();   // the head layer's rows [0, pos)
  std::vector<uint8_t> k0(kvb), k1(kvb);
  i0.copy(k0.data(), m0->kv_k.ptr(), kvb);
  i1.copy(k1.data(), m1->kv_k.ptr(), kvb);
  CHECK(k0 == k1);
}

// MTP's ids against the plain reference by the spec judge (spec_judge.h's streams: the tie rule, the f32 judges of the
// first divergence's context, the bf16-unstable rule with `plain_row`, the reviewed rows; awaiting a judge is counted
// for spec_judge::exit_code).
bool judge(const std::string& what, const std::string& tag, const std::vector<uint32_t>& prompt, const Run& ref,
           const Run& got, const spec_judge::PlainRow& plain_row = {}) {
  std::vector<greedy_tie::RefStep> steps;
  for (const std::vector<float>& row : ref.rows)
    steps.push_back(row.empty() ? greedy_tie::RefStep{} : greedy_tie::ref_step(row.data(), kUsed));
  const spec_judge::StreamVerdict v =
      spec_judge::streams(golden::ForcedJudge{}, tag, prompt, ref.ids, steps, got.ids, kV, kUsed, plain_row);
  std::printf("%s: %s", what.c_str(), v.line().c_str());
  if (got.drafted) std::printf("; acceptance %.3f (%llu / %llu)", double(got.accepted) / double(got.drafted),
                               (unsigned long long)got.accepted, (unsigned long long)got.drafted);
  std::printf("\n");
  return v.pass;
}

// The bf16-unstable rule's plain row under TP: a replay of prompt + `generated` through the plain (M = 1) path - reset,
// prefill, one ingest a decoded id - and the gathered row (spec_plain_row.h's form). Clobbers the session.
spec_judge::PlainRow tp_plain_row(runtime::TpEngine& e, float* pinned, const std::vector<uint32_t>& prompt) {
  return [&e, pinned, prompt](const std::vector<uint32_t>& generated) {
    e.reset();
    e.prefill(prompt);
    for (uint32_t id : generated) e.ingest({id});
    std::printf("      (plain replay for the bf16-unstable rule: prompt %zu ids + %zu decoded)\n", prompt.size(),
                generated.size());
    return full_row(e, pinned);
  };
}

runtime::TpEngine make_tp(l0::Context& d0, l0::Context& d1, const std::string& ckpt, bool mtp, runtime::KvCache kv,
                          uint32_t max_len = kMaxLen) {
  const model::TpCrossing c = runtime::kTpDefaultCrossing;
  return runtime::TpEngine(d0, d1,
                           {loader::load_tp(d0, ckpt, {0, c}, max_len, kHead, mtp),
                            loader::load_tp(d1, ckpt, {1, c}, max_len, kHead, mtp)},
                           max_len, {}, kv);
}

// Diagnostic (`rows <K> [prompt]`): the verify rows teacher-forced on plain TP's own continuation - drafts set to the
// reference ids (set_draft_input), every row's gathered logits against the plain row that decided the same id, then
// commit(K) at the reference's id whatever the verify chose. Prints each row's max |logit difference| and whether its
// argmax agrees: rounding noise is small and flat; a wrong state shows as a jump that grows.
int rows_probe(l0::Context& d0, l0::Context& d1, const std::string& ckpt, uint32_t K, const std::string& prompt,
               runtime::KvCache kv) {
  const std::vector<uint32_t> ids = golden::read_ids(prompt);
  Run ref;
  {
    runtime::TpEngine e = make_tp(d0, d1, ckpt, false, kv);
    float* pinned = e.host_rows(size_t(4) * kV);
    ref = plain(e, ids, [&] { return full_row(e, pinned); });
  }
  runtime::TpEngine e = make_tp(d0, d1, ckpt, true, kv);
  float* pinned = e.host_rows(size_t(4) * kV);
  e.reset();
  e.prefill(ids);
  CHECK_EQ(e.pending(), ref.ids[0]);
  std::printf("rows probe: %s, K = %u, %s KV (row m of the verify at step i decides ref id i + 1 + m)\n", prompt.c_str(),
              K, runtime::kv_cache_name(kv));
  for (uint32_t i = 0; i + 1 + K < kGen;) {
    const uint32_t k = std::min(K, e.max_verify_k());
    for (uint32_t m = 0; m < k; ++m) e.set_draft_input(m, ref.ids[i + 1 + m]);
    const uint32_t p0 = e.pos();
    e.verify(k);
    e.read_logits_into(pinned, k + 1);
    for (uint32_t m = 0; m <= k; ++m) {
      const float* got = pinned + size_t(m) * kV;
      const std::vector<float>& want = ref.rows[i + 1 + m];
      double mx = 0;
      for (uint32_t v = 0; v < kUsed; ++v) mx = std::max(mx, double(std::fabs(got[v] - want[v])));
      const uint32_t a = argmax_of(got), b = argmax_of(want.data());
      std::printf("  step %2u row %u (pos %u): max |dlogit| %.4f, top logit %.4f vs %.4f, argmax %u %s ref %u\n", i, m,
                  p0 + m, mx, got[b], want[b], a, a == b ? "==" : "!=", b);
    }
    e.commit(k, ref.ids[i + 1 + k]);
    i += k + 1;
  }
  return 0;
}

// The same probe on one card (runtime::Engine with the head, card 0): its yardstick for the verify rows' drift.
int rows_probe_one(l0::Context& d0, const std::string& ckpt, uint32_t K, const std::string& prompt, runtime::KvCache kv) {
  const std::vector<uint32_t> ids = golden::read_ids(prompt);
  runtime::Engine e(d0, loader::load(d0, ckpt, kMaxLen, /*mtp=*/true, kHead), kMaxLen, false, kv);
  l0::CmdList imm = l0::CmdList::immediate(d0);
  std::vector<float> rows(size_t(4) * kV);
  const auto row = [&] {
    std::vector<float> r(kV);
    imm.copy(r.data(), e.buffers().logits.ptr(), r.size() * sizeof(float));
    return r;
  };
  const Run ref = plain(e, ids, row);
  e.reset();
  e.prefill(ids);
  std::printf("rows probe (one card): %s, K = %u, %s KV\n", prompt.c_str(), K, runtime::kv_cache_name(kv));
  for (uint32_t i = 0; i + 1 + K < kGen;) {
    const uint32_t k = std::min(K, e.max_verify_k());
    for (uint32_t m = 0; m < k; ++m) e.control()->cur_token[1 + m] = ref.ids[i + 1 + m];
    const uint32_t p0 = e.pos();
    e.verify(k);
    imm.copy(rows.data(), e.verify_logits_device(), size_t(k + 1) * kV * sizeof(float));
    for (uint32_t m = 0; m <= k; ++m) {
      const float* got = rows.data() + size_t(m) * kV;
      const std::vector<float>& want = ref.rows[i + 1 + m];
      double mx = 0;
      for (uint32_t v = 0; v < kUsed; ++v) mx = std::max(mx, double(std::fabs(got[v] - want[v])));
      const uint32_t a = argmax_of(got), b = argmax_of(want.data());
      std::printf("  step %2u row %u (pos %u): max |dlogit| %.4f, top logit %.4f vs %.4f, argmax %u %s ref %u\n", i, m,
                  p0 + m, mx, got[b], want[b], a, a == b ? "==" : "!=", b);
    }
    e.commit(k, ref.ids[i + 1 + k]);
    i += k + 1;
  }
  return 0;
}

double median(std::vector<double> v) {
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

// The TP cost table at `depth`: verify(k) + commit(0) at M = k + 1 and draft(k), interleaved rounds after a warm-up,
// in units of the K = 0 iteration (verify(0) + commit(0) - what a plain step costs with the head loaded).
int cost(l0::Context& d0, l0::Context& d1, const std::string& ckpt, uint32_t depth, runtime::KvCache kv) {
  const uint32_t len = std::max(32768u, (depth + 2048 + 255) / 256 * 256);
  runtime::TpEngine e = make_tp(d0, d1, ckpt, true, kv, len);
  const std::vector<uint32_t> prose = golden::read_ids("tests/golden/prompts/prose.ids");
  std::vector<uint32_t> ids;
  while (ids.size() < depth) ids.push_back(prose[ids.size() % prose.size()]);
  e.prefill(ids);
  using Clock = std::chrono::steady_clock;
  const auto ms = [](Clock::time_point t0) {
    return std::chrono::duration<double, std::milli>(Clock::now() - t0).count();
  };
  constexpr int kReps = 16, kRounds = 5;
  std::vector<double> v[4], d[3];
  for (int round = 0; round <= kRounds; ++round) {   // round 0 warms up
    for (uint32_t k = 0; k <= 3; ++k) {
      const auto t0 = Clock::now();
      for (int i = 0; i < kReps; ++i) {
        for (uint32_t m = 0; m < k; ++m) e.set_draft_input(m, e.pending());
        e.verify(k);
        e.commit(0, e.verify_ids()[0]);
      }
      if (round) v[k].push_back(ms(t0) / kReps);
    }
    for (uint32_t k = 1; k <= 3; ++k) {
      const auto t0 = Clock::now();
      for (int i = 0; i < kReps; ++i) e.draft(k);
      if (round) d[k - 1].push_back(ms(t0) / kReps);
    }
  }
  const double base = median(v[0]);
  std::printf("tp cost at depth %u (%s KV): K = 0 iteration %.3f ms (verify M = 1 + commit)\n", depth,
              runtime::kv_cache_name(kv), base);
  std::printf("  the cost table: verify=");
  for (uint32_t k = 0; k <= 3; ++k) std::printf("%s%.3f", k ? "," : "", median(v[k]) / base);
  std::printf(";draft=");
  for (uint32_t k = 0; k < 3; ++k) std::printf("%s%.3f", k ? "," : "", median(d[k]) / base);
  std::printf("\n  ms: verify");
  for (uint32_t k = 0; k <= 3; ++k) std::printf(" %.3f", median(v[k]));
  std::printf(", draft");
  for (uint32_t k = 0; k < 3; ++k) std::printf(" %.3f", median(d[k]));
  std::printf(" (medians of %d rounds of %d)\n", kRounds, kReps);
  return 0;
}
}  // namespace

int main(int argc, char** argv) {
  const std::string ckpt = argc > 1 ? argv[1] : "urakozz/Qwen3.8-27B-W4A16-g64-AutoRound-GPTQ";
  golden::load_end_of_turn(ckpt);
  const std::string mode = argc > 2 ? argv[2] : "gate";
  const runtime::KvCache kv = runtime::default_kv_cache();
  if (mode == "rows1") {   // one card: its own card (ZE_AFFINITY_MASK=N)
    l0::Context c0(0u);
    return rows_probe_one(c0, ckpt, argc > 3 ? uint32_t(std::atoi(argv[3])) : 3u,
                          argc > 4 ? argv[4] : "tests/golden/prompts/long.ids", kv);
  }
  const uint32_t gpus = l0::Context::gpu_count();
  if (gpus < 2) {
    std::printf("SKIP: --parallel tp needs two GPUs, Level Zero shows %u\n", gpus);
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::printf("SKIP: the cards cannot access each other's memory (zeDeviceCanAccessPeer)\n");
    return 77;
  }
  if (mode == "cost") {
    if (argc < 4) {
      std::fprintf(stderr, "usage: tp_mtp_test <ckpt> cost <depth>\n");
      return 2;
    }
    return cost(d0, d1, ckpt, uint32_t(std::atoi(argv[3])), kv);
  }
  if (mode == "rows")
    return rows_probe(d0, d1, ckpt, argc > 3 ? uint32_t(std::atoi(argv[3])) : 3u,
                      argc > 4 ? argv[4] : "tests/golden/prompts/long.ids", kv);
  const char* kvn = kv == runtime::KvCache::Int8 ? "kv8_" : "";
  std::vector<uint32_t> six = golden::read_ids("tests/golden/prompts/long32k.ids");
  six.resize(6000);
  const std::vector<Case> cases{{"prose", golden::read_ids("tests/golden/prompts/prose.ids")},
                                {"code", golden::read_ids("tests/golden/prompts/code.ids")},
                                {"long", golden::read_ids("tests/golden/prompts/long.ids")},
                                {"long32k[:6000]", six}};
  const std::vector<uint32_t> head4k(six.begin(), six.begin() + kSnap), rest(six.begin() + kSnap, six.end());

  // --- one card with the head, card 0: the cold run of long32k[:6000] and its snapshot at 4096 ------------------
  Run one_cold;
  std::vector<uint8_t> one_state, one_kv;
  const auto one_card = [&](const std::function<void(runtime::Engine&, const std::function<std::vector<float>()>&)>& f) {
    runtime::Engine e(d0, loader::load(d0, ckpt, kMaxLen, /*mtp=*/true, kHead), kMaxLen, false, kv);
    l0::CmdList imm = l0::CmdList::immediate(d0);
    const auto row = [&] {
      std::vector<float> r(kV);
      imm.copy(r.data(), e.buffers().logits.ptr(), r.size() * sizeof(float));
      return r;
    };
    f(e, row);
  };
  one_card([&](runtime::Engine& e, const std::function<std::vector<float>()>& row) {
    one_cold = plain(e, six, row);
    e.reset();
    e.prefill(head4k);
    one_state = bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); });
    one_kv = bytes_of(e.kv_bytes(kSnap), [&](void* h) { e.save_kv(0, kSnap, h); });
    std::printf("one card (card 0, the head loaded): long32k[:6000] cold, the snapshot at %u (%zu B state, %zu B KV)\n",
                kSnap, one_state.size(), one_kv.size());
  });

  // --- plain TP: the reference ------------------------------------------------------------------------------
  std::vector<Run> ref;
  {
    runtime::TpEngine e = make_tp(d0, d1, ckpt, false, kv);
    e.prepare_prefill();
    float* pinned = e.host_rows(size_t(4) * kV);
    for (const Case& c : cases) {
      ref.push_back(plain(e, c.ids, [&] { return full_row(e, pinned); }));
      std::printf("plain tp (no head): %s, %zu prompt ids + %u generated\n", c.name.c_str(), c.ids.size(), kGen);
    }
  }

  // --- TP with the head --------------------------------------------------------------------------------------
  bool ok = true;
  std::vector<uint8_t> tp_state, tp_kv;
  Run tp_cold;
  {
    runtime::TpEngine e = make_tp(d0, d1, ckpt, true, kv);
    e.prepare_prefill();
    CHECK(e.mtp());
    CHECK_EQ(e.verify_step(0, 1).kernel_count + e.verify_step(0, 1).folded_launches,
             runtime::tp_verify_launches(*e.model(0).desc) +
                 2 * size_t(e.model(0).desc->layers));   // one form at every row count: each layer's two sends their own
    std::printf("tp with the head: verify lists M = 1..4 (%u captured twice by depth), %zu launches each, draft lists "
                "%zu launches\n", e.verify_deep_lists(), e.verify_step(0, 1).kernel_count,
                e.draft_step(0, 0).kernel_count);
    for (uint32_t r = 0; r < 2; ++r) std::printf("tp: %s\n", e.memory_line(r).c_str());
    float* pinned = e.host_rows(size_t(4) * kV);
    std::vector<uint32_t> prose_k3;
    for (size_t i = 0; i < cases.size(); ++i) {
      const Case& c = cases[i];
      // M1: plain ids through the M = 1 verify list.
      const Run p = plain(e, c.ids, [&] { return full_row(e, pinned); });
      t1(e, e.pos());
      ok &= judge(c.name + ": M1 plain ids with the head vs plain tp", std::string("tp_mtp_") + kvn + "m1_" + c.name,
                  c.ids, ref[i], p, tp_plain_row(e, pinned, c.ids));
      // M2: K = 1, 2, 3 (K = 3 checks the gathers too).
      for (uint32_t K = 1; K <= 3; ++K) {
        const Run s = speculative(e, K, K == 3, pinned, false, c.ids);
        t1(e, e.pos());
        if (K == 3 && i == 0) prose_k3 = s.ids;
        ok &= judge(c.name + ": M2 speculative K = " + std::to_string(K) + " vs plain tp",
                    std::string("tp_mtp_") + kvn + "m2_" + c.name, c.ids, ref[i], s, tp_plain_row(e, pinned, c.ids));
      }
    }

    // S1: the block hook at the pair stride, the snapshot restored bitwise.
    std::vector<uint32_t> hook_ends;
    e.reset();
    e.set_block_hook([&](uint32_t end, bool block_end) {
      hook_ends.push_back(end);
      if (end == kSnap) {
        CHECK(block_end);
        tp_state = bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); });
        tp_kv = bytes_of(e.kv_bytes(kSnap), [&](void* h) { e.save_kv(0, kSnap, h); });
      }
    });
    e.prefill(six);
    e.set_block_hook({});
    // the pair stride (also the last block end), the restore point near the end, the end
    const auto near_end = uint32_t(runtime::prefill_grid_point(6000));
    CHECK(hook_ends == (std::vector<uint32_t>{kSnap, near_end, 6000u}));
    CHECK_EQ(tp_state.size(), one_state.size());   // the one-card host layouts
    CHECK_EQ(tp_kv.size(), one_kv.size());
    const std::vector<uint8_t> cold_state = bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); });
    const std::vector<uint8_t> cold_kv = bytes_of(e.kv_bytes(e.pos()), [&](void* h) { e.save_kv(0, e.pos(), h); });
    tp_cold = speculative(e, 3, false, pinned, true);
    const std::vector<uint8_t> cold_after = bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); });
    e.reset();
    e.load_state(tp_state.data(), kSnap);
    e.load_kv(0, kSnap, tp_kv.data());
    e.prefill(rest);
    const std::vector<uint8_t> st = bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); });
    const std::vector<uint8_t> kvr = bytes_of(e.kv_bytes(e.pos()), [&](void* h) { e.save_kv(0, e.pos(), h); });
    const Run warm = speculative(e, 3, false, pinned, true);
    // The places of the conv rings that are not read, overwritten in the snapshot: the same rest, ids and state. The 64
    // ids go once round the rings, so the state after them is compared whole.
    std::vector<uint8_t> pattern = tp_state;
    const ConvRings c;
    for (size_t l = 0; l < c.d.gdn_layers; ++l)
      for (size_t q = 0; q < c.kRing; ++q)
        if (!c.read(kSnap, q)) std::fill_n(pattern.begin() + long(c.place(l, q)), c.row, uint8_t(0x5A));
    e.reset();
    e.load_state(pattern.data(), kSnap);
    e.load_kv(0, kSnap, tp_kv.data());
    e.prefill(rest);
    const std::string pattern_parts =
        state_parts(bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); }), cold_state, 6000);
    const bool pattern_kv = bytes_of(e.kv_bytes(e.pos()), [&](void* h) { e.save_kv(0, e.pos(), h); }) == cold_kv;
    const Run over = speculative(e, 3, false, pinned, true);
    const bool after = bytes_of(e.state_bytes(), [&](void* h) { e.save_state(h); }) == cold_after;
    const bool unread = pattern_parts.empty() && pattern_kv && over.ids == tp_cold.ids && after;
    std::printf("S1: 0x5A in the %zu places of each conv ring not read at %u: state at 6000 %s%s, KV %s, 64 ids %s, the whole "
                "state after them (%u) %s\n", c.kRing - 3, kSnap, pattern_parts.empty() ? "bitwise" : "DIFFERS in",
                pattern_parts.c_str(), pattern_kv ? "bitwise" : "DIFFERS", over.ids == tp_cold.ids ? "identical" : "DIFFER",
                e.pos(), after ? "bitwise" : "DIFFERS");
    ok &= unread;
    const std::string parts = state_parts(st, cold_state, 6000);
    const bool s1 = parts.empty() && kvr == cold_kv && warm.ids == tp_cold.ids;
    std::printf("S1: the hook at %u, %u and %u; restored at %u and the rest prefilled: state %s%s, KV %s, 64 ids at "
                "K = 3 %s\n", hook_ends[0], hook_ends[1], hook_ends[2], kSnap, parts.empty() ? "bitwise" : "DIFFERS in", parts.c_str(),
                kvr == cold_kv ? "bitwise" : "DIFFERS", warm.ids == tp_cold.ids ? "identical" : "DIFFER");
    ok &= s1;

    // S2a: one card's snapshot into TP, judged against TP's own cold run (plain ids, rows kept).
    {
      const Run cold_rows = [&] {
        Run r;
        e.reset();
        e.prefill(six);
        for (uint32_t i = 0; i < kGen; ++i) {
          r.rows.push_back(i == 0 ? std::vector<float>{} : full_row(e, pinned));
          r.ids.push_back(e.generate(1).at(0));
        }
        return r;
      }();
      e.reset();
      e.load_state(one_state.data(), kSnap);
      e.load_kv(0, kSnap, one_kv.data());
      e.prefill(rest);
      Run w;
      for (uint32_t i = 0; i < kGen; ++i) w.ids.push_back(e.generate(1).at(0));
      ok &= judge("S2a: one card's snapshot restored into tp vs tp's cold run", std::string("tp_mtp_") + kvn + "s2a",
                  six, cold_rows, w);
    }

    // T4: a verify step with card 1's list dropped fails within its bounds; reset() recovers.
    {
      e.reset();
      e.prefill(cases[0].ids);
      e.generate(2);
      e.drop_next(1);
      const auto t0 = std::chrono::steady_clock::now();
      bool threw = false;
      try {
        e.verify(0);
      } catch (const std::exception& x) {
        threw = true;
        std::printf("T4: the dropped verify step threw in %.0f ms: %s\n",
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(), x.what());
      }
      CHECK(threw);
      e.reset();
      const Run again = speculative(e, 3, false, pinned, false, cases[0].ids);
      std::printf("T4: after reset() the prose case at K = 3 %s\n", again.ids == prose_k3 ? "gives its ids again" : "DIFFERS");
      ok &= again.ids == prose_k3;
    }
  }

  // S2b: TP's snapshot into one card (a fresh Engine on card 0), judged against one card's cold run.
  one_card([&](runtime::Engine& e, const std::function<std::vector<float>()>&) {
    e.reset();
    e.load_state(tp_state.data(), kSnap);
    e.load_kv(0, kSnap, tp_kv.data());
    e.prefill(rest);
    Run w;
    for (uint32_t i = 0; i < kGen; ++i) w.ids.push_back(e.generate(1).at(0));
    ok &= judge("S2b: tp's snapshot restored into one card vs one card's cold run", std::string("tp_mtp_") + kvn + "s2b",
                six, one_cold, w);
  });

  if (ok) std::printf("tp_mtp_test: OK (%s KV)\n", runtime::kv_cache_name(kv));
  return spec_judge::exit_code(ok, "tp_mtp_test");
}
