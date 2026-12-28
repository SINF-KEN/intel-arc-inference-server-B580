// DFlash 2 beside Qwen4-35B-A3B on one card or tp (RadixArk/Qwen4-35B-A3B-Dflash2, the bf16 release loaded as int8): the
// speculative run's greedy ids against the plain greedy run's - kGen ids after the same prompt, the plain run by the
// decode list (Qwen4ExpEngine::generate), the speculative one by drafter rounds (draft, verify, the accepted prefix,
// the commit: b70-serve's adapter's order) at K 3 (the 4-row verify lists) and at the deepest K (the 8-row ones). It
// prints the drafts accepted a round and fails under kMinKept. The verify rows run gemm_sm, so they are not bitwise the
// one-row steps; the bar is qwen4exp_mtp_test's for this model (N6 with its measured spread): the ids identical, or
// first apart where the speculative id is within 29 bf16 ulps of the plain row's top (bf16 rounding alone moves its
// fp32 top-8 that far) - after which the two continuations differ legitimately.
//   qwen4_moe_dflash_test <checkpoint> <drafter> <prompt.ids> [one|tp] [weights-cache-dir]
// one card by default; tp on two cards (the drafter's layers on card 0).
// The real checkpoint and drafter (the drafter taps target layers 19..35, so no synthetic checkpoint carries it), planned
// and loaded as b70-serve does (cli::qwen4exp::settle with the drafter, max_len 16384). SKIP 77 without the files.
#include <algorithm>
#include <array>
#include <cstdio>
#include <exception>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "cli/hardware_gate.h"
#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_dflash.h"
#include "loader/flash_next_dflash.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"
#include "server/greedy_tie.h"

namespace {
namespace rq = runtime::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kGen = 256;
constexpr double kTieUlps = 29.0;   // qwen4exp_mtp_test's set_bars for Qwen4-35B-A3B
// The drafts kept a round, at either K, below which the drafter is broken: greedy ids stay right whatever it drafts, so
// only its acceptance shows it. This prompt keeps 1.23 .. 1.58 a round at K 3 and 1.46 .. 2.08 at K 7.
constexpr double kMinKept = 0.8;
}  // namespace

template <class E>
int check(E& e, const Ids& prompt) {
  // the plain greedy run (generate's first id is the prompt's pending one)
  e.reset();
  e.prefill(prompt);
  const Ids plain = e.generate(kGen);

  bool ok = true;
  for (const uint32_t k : {std::min(3u, e.max_draft()), e.max_draft()}) {
    e.reset();
    e.prefill(prompt);
    Ids spec = {e.pending()};
    uint32_t rounds = 0, accepted = 0;
    while (spec.size() < kGen) {
      const uint32_t kk = std::min(k, e.max_verify_k());
      const runtime::dflash::DFlashDraftOut& o = e.draft_tap(kk, 0.0f, 0);
      e.verify(kk);
      const uint32_t* v = e.verify_ids();
      uint32_t j = 0;
      while (j < kk && o.ids[j] == v[j]) ++j;
      spec.insert(spec.end(), v, v + j + 1);
      e.commit(j, v[j], true);
      ++rounds;
      accepted += j;
    }
    spec.resize(kGen);
    uint32_t d = 0;
    while (d < kGen && spec[d] == plain[d]) ++d;
    std::printf("qwen4 moe dflash K %u: %u rounds, %.2f drafts accepted a round (%.2f ids a verify); ", k, rounds,
                double(accepted) / rounds, double(accepted + rounds) / rounds);
    if (double(accepted) / rounds < kMinKept) {
      std::printf("UNDER the floor of %.2f drafts a round; ", kMinKept);
      ok = false;
    }
    if (d == kGen) {
      std::printf("%u ids identical to the plain greedy run's\n", kGen);
      continue;
    }
    // the plain row that decided id d: prefill, then d plain steps
    e.reset();
    e.prefill(prompt);
    e.generate(d);
    const std::vector<float> row = e.read_logits();
    const greedy_tie::RefStep rs = greedy_tie::ref_step(row.data(), e.model().desc.vocab_used);
    uint32_t rank = 8;
    double gap = 0;
    greedy_tie::rank_of(rs, spec[d], &rank, &gap);
    const bool tie = rs.top1 == plain[d] && rank < 8 && gap <= kTieUlps;
    std::printf("apart from the plain run's at id %u (%u vs %u): rank %u in the plain row, %.2f bf16 ulps below its top "
                "- %s\n", d, spec[d], plain[d], rank, gap, tie ? "within the tie set" : "NOT a tie");
    ok = ok && tie;
  }
  std::printf("qwen4 moe dflash %s\n", ok ? "OK" : "FAILED");
  return ok ? 0 : 1;
}

int main(int argc, char** argv) {
  if (argc < 4) {
    std::fprintf(stderr, "usage: %s <checkpoint> <drafter> <prompt.ids> [one|tp] [weights-cache-dir]\n", argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  std::string why;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap.empty()) {
    std::printf("SKIP: %s\n", why.c_str());
    return 77;
  }
  if (cq::model_name(snap) != "Qwen4-35B-A3B") {
    std::printf("SKIP: %s is not Qwen4-35B-A3B\n", snap.c_str());
    return 77;
  }
  loader::DraftFormat f{};
  std::optional<loader::DFlashCheckpoint> ck;
  try {
    ck.emplace(loader::flash_next::open(argv[2], f));
  } catch (const std::exception& e) {
    std::printf("SKIP: the drafter: %s\n", e.what());
    return 77;
  }
  cq::DecodeArgs a;
  a.path = snap;
  const std::string mode = argc > 4 ? argv[4] : "one";
  CHECK(mode == "one" || mode == "tp");
  a.pipe.mode = mode == "tp" ? cli::Parallel::Tp : cli::Parallel::One;
  a.lm_head = loader::LmHeadForm::Int8;
  a.prefill = true;
  a.max_len = cli::MaxLenArg{false, 16384};
  if (argc > 5) a.weights_cache = argv[5];
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  const model::DFlashTargetShape shape{full.name, full.layers, full.hidden, full.vocab};
  loader::flash_next::check(*ck, shape);
  a.dflash = ck->desc();
  a.df_format = f;
  const Ids base = qwen4exp_rig::read_ids(argv[3], full.vocab);
  CHECK(base.size() >= 2000);
  const Ids prompt(base.begin(), base.begin() + 2000);
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  a.cards = mode == "one" ? 1 : cli::hardware_gate(cli::Parallel::Tp).cards;
  if (a.cards < 2 && mode != "one") {
    std::printf("SKIP: two cards\n");
    return 77;
  }
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = mode == "one" ? nullptr : std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get()};
  if (c1) ctx.push_back(c1.get());
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), (c1 ? c1 : c0)->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = loader::load_qwen4exp(
      ctx, a.path, s.max_len, s.placement, a.lm_head, 0, false, s.tier ? &*s.tier : nullptr,
      s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
  model.desc.seqs = s.desc.seqs;
  cq::Q4Drafter drafter(ctx, model, a.pipe.tp(),
                        loader::load_drafter(cq::Q4Drafter::card(ctx, a.pipe.tp()), argv[2], shape,
                                             *model.parts[0].embed, f),
                        s.max_len, ck->desc().max_k());
  std::printf("qwen4 moe dflash: %s, max_len %u, the drafter %s (%s)\n", mode.c_str(), s.max_len, argv[2],
              loader::draft_format_name(f));
  if (mode == "tp") {
    rq::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts, &drafter.d);
    drafter.attach(e, ctx, s.max_len);
    e.prepare_prefill();
    return check(e, prompt);
  }
  runtime::PipelineOptions opt;
  rq::Qwen4ExpEngine e(*c0, std::move(model), s.max_len, false, opt, {}, a.host_experts, &drafter.d);
  drafter.attach(e, ctx, s.max_len);
  e.prepare_prefill();
  return check(e, prompt);
}
