// A lone request's MTP rounds on the engine b70-serve --max-num-seqs N runs (one KV page pool above 1), timed by part:
// the model planned and loaded as b70-serve plans it (cli::qwen4exp::settle with the head, the prompt pass, the n-gram
// table on the drive, --weights-cache), request 0 prefills `prompt`, then `rounds` greedy rounds at K 3 after 20
// warm-up rounds - draft(3), verify(3), the accepted prefix, commit - each part's mean ms and the ids a round. Two
// runs, N 1 and N 4, split a served lone request's cost on the pool between the engine's rounds and the server's path.
//   qwen4exp_mtp_rounds <checkpoint> tp <seqs> <rounds> <weights-cache-dir> <prompt.ids> [K] [auto|gpu|cpu]
// (K 3 and --host-experts auto by default; --max-len auto, b70-serve's)
#include <chrono>
#include <cstdio>
#include <memory>

#include "check.h"
#include "cli/hardware_gate.h"
#include "cli/qwen4exp_decode.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"
#include "runtime/qwen4exp_rig.h"

namespace {
using Clock = std::chrono::steady_clock;

template <class E>
void rounds(E& e, uint32_t n, uint32_t K, const char* what) {
  double draft = 0, verify = 0, commit = 0, all = 0;
  uint32_t ids = 0;
  for (uint32_t r = 0; r < 20 + n; ++r) {
    const auto t0 = Clock::now();
    e.draft(K);
    const auto t1 = Clock::now();
    e.verify(K);
    const uint32_t* v = e.verify_ids();
    const auto t2 = Clock::now();
    uint32_t j = 0;
    while (j < K && j < e.draft_ids().size() && e.draft_ids()[j] == v[j]) ++j;
    e.commit(j, v[j]);
    const auto t3 = Clock::now();
    if (r < 20) continue;
    draft += std::chrono::duration<double, std::milli>(t1 - t0).count();
    verify += std::chrono::duration<double, std::milli>(t2 - t1).count();
    commit += std::chrono::duration<double, std::milli>(t3 - t2).count();
    all += std::chrono::duration<double, std::milli>(t3 - t0).count();
    ids += j + 1;
  }
  std::printf("%s: %u rounds, a round %.3f ms (draft %.3f, verify %.3f, commit %.3f), %.3f ids a round, %.2f t/s\n",
              what, n, all / n, draft / n, verify / n, commit / n, double(ids) / n, ids * 1000.0 / all);
}
}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::fprintf(stderr, "usage: %s <checkpoint> tp <seqs> <rounds> <weights-cache-dir> <prompt.ids>\n", argv[0]);
    return 2;
  }
  namespace cq = cli::qwen4exp;
  const std::string snap = qwen4exp_rig::qwen4exp_snapshot(argv[1]);
  if (snap.empty()) return 77;
  const std::string mode = argv[2];
  CHECK(mode == "tp");
  cq::DecodeArgs a;
  a.path = snap;
  a.pipe.mode = cli::Parallel::Tp;
  a.parallel_given = true;
  a.lm_head = loader::LmHeadForm::Int8;
  a.load_mtp = true;
  a.prefill = true;
  a.seqs = uint32_t(std::stoul(argv[3]));
  a.weights_cache = argv[5];
  a.max_len = cli::MaxLenArg{};   // auto: the context b70-serve plans
  const uint32_t K = argc > 7 ? uint32_t(std::stoul(argv[7])) : 3;
  if (argc > 8) a.host_experts = cq::host_experts_mode(argv[8]);
  const uint32_t n = uint32_t(std::stoul(argv[4]));
  const model::Qwen4ExpDesc full = cq::checkpoint_desc(a.path, a.kv8, a.pf_int8());
  const std::vector<uint32_t> prompt = qwen4exp_rig::read_ids(argv[6], full.vocab);
  CHECK(!prompt.empty());
  const loader::Q4PleHost ple(loader::q4_ple_dir(snap));
  a.cards = cli::hardware_gate(cli::Parallel::Tp).cards;
  auto c0 = std::make_unique<l0::Context>(0u);
  auto c1 = std::make_unique<l0::Context>(*c0, 1u);
  std::vector<l0::Context*> ctx = {c0.get(), c1.get()};
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c1->memory_bytes()};
  const cq::Settled s = cq::settle(full, a, dev, a.path, &ple);
  loader::Q4LoadedModel model = loader::load_qwen4exp(
      ctx, a.path, s.max_len, s.placement, a.lm_head, 0, true, s.tier ? &*s.tier : nullptr,
      s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache);
  model.desc.seqs = s.desc.seqs;
  const std::string what = mode + " --max-num-seqs " + std::to_string(a.seqs) + ", max_len " + std::to_string(s.max_len) +
                           ", K " + std::to_string(K);
  runtime::qwen4exp::Qwen4ExpTpEngine e(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts);
  e.prepare_prefill();
  e.read_host_experts();
  e.prefill(prompt);
  rounds(e, n, K, what.c_str());
  return 0;
}
