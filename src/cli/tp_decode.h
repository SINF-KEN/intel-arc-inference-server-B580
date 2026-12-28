#pragma once
// `b70-decode --parallel tp` - Qwen3.8 with every layer split over two B70s (runtime::TpEngine).
// b70_decode.cc validates every flag first (cli/pipeline_args.h check_tp) and hands over here before it opens a
// device:
//
//   1. both cards in one Level Zero context (GPUs 0 and 1 of what the driver shows) and peer access both ways -
//      refused before any weight is read (T4);
//   2. each card loads its own slice straight from the checkpoint (loader::load_tp; no whole-model load first),
//      at the asked max_len, or at a small one under --max-len auto;
//   3. --max-len auto: the largest length both cards fit (runtime::tp_max_len_that_fits over the loaded bytes),
//      then both RoPE tables re-tabled; an explicit length is held to each card's plan;
//   4. the prompt by decode replays, or (--prefill / --bench --prefill-length) by TpEngine::prefill - the
//      wavefront of both cards' prefill walks with the crossings on the copy engines; then generate (--ids) or time
//      --tg ids (--bench; with --prefill-length the pp row too, one card's columns);
//   5. --spec mtp / auto (--ids): the MTP head loaded whole on each card, planned on each, and the ids by
//      b70-decode's greedy speculative loop (generate_mtp over TpEngine's draft / verify / commit).
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <functional>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/ids_before_bench.h"
#include "cli/max_len.h"
#include "cli/pipeline_args.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "loader/trained_context.h"
#include "runtime/memory_plan.h"
#include "runtime/vram_bars.h"
#include "runtime/tp_engine.h"
#include "runtime/tp_plan.h"

namespace cli {

struct TpDecodeArgs {
  std::string path;
  std::vector<uint32_t> ids;   // the prompt (--ids) or the synthetic depth (--bench)
  bool bench = false;
  uint32_t n = 0, depth = 0, tg = 0;
  MaxLenArg max_len;
  uint32_t trained = 0;        // config.json's context, read before the load for auto
  size_t reserve = 0;
  loader::LmHeadForm lm_head = loader::LmHeadForm::Int8;
  runtime::KvCache kv = runtime::KvCache::Bf16;
  std::function<void(uint32_t)> check_len;   // b70-decode's prompt + n <= max_len bound
  model::TpCrossing crossing = runtime::kTpDefaultCrossing;
  runtime::PrefillBackend backend = runtime::PrefillBackend::L0;
  bool prefill = false;         // the prompt by prefill
  bool bench_prefill = false;   // --prefill-length: print the pp row
  std::vector<uint32_t> lengths;   // --prefill-length a,b,...: each length timed on this load (ids holds the largest)
  uint32_t chunk = 0;           // --prefill-chunk (0: the cap)
  bool mtp = false;             // --spec mtp / auto
  std::vector<uint32_t> ids_first;   // --ids beside --bench: the prompt run first (cli/ids_before_bench.h)
  bool ids_first_prefill = false;    // ... through the prefill (--prefill)
  std::function<int(runtime::TpEngine&)> run_mtp;   // b70_decode.cc's generate_mtp
};

template <class Redirect>
int run_tp_decode(const TpDecodeArgs& a) {
  require_two_devices_for_tp(l0::Context::gpu_count());
  l0::Context d0(cli::active_pair[0]);
  l0::Context d1(d0, cli::active_pair[1]);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0))
    throw std::runtime_error(
        "--parallel tp: the cards cannot access each other's memory (zeDeviceCanAccessPeer 0 -> 1 and 1 -> 0), and "
        "every crossing writes the other card's VRAM. Peer access needs the P2P-capable kernel and both cards under "
        "one root complex (docs/01-hardware.md)");

  // the prefill's chunk cap (2048, the one --prefill-chunk asks for, or the planner's pick below) is planned on each card.
  runtime::PrefillPath path;
  path.prefill = a.prefill;
  path.backend = a.backend;
  const uint32_t load_len = cli::load_len(a.max_len, a.trained);
  std::array<loader::LoadedModel, 2> cards = [&] {
    Redirect redirect;
    return std::array<loader::LoadedModel, 2>{
        loader::load_tp(d0, a.path, loader::TpSlice{0, a.crossing}, load_len, a.lm_head, a.mtp),
        loader::load_tp(d1, a.path, loader::TpSlice{1, a.crossing}, load_len, a.lm_head, a.mtp)};
  }();
  const model::ModelDesc& card = *cards[0].desc;
  path.chunk_cap = a.chunk != 0 ? runtime::prefill_chunk_cap_for(a.chunk, card) : runtime::PrefillScratchDims::kCDefault;
  const std::array<size_t, 2> weights{cards[0].report.total() - cards[0].report.rope_bytes,
                                      cards[1].report.total() - cards[1].report.rope_bytes};
  const std::array<size_t, 2> dev{d0.memory_bytes(), d1.memory_bytes()};
  uint32_t len = a.max_len.value;
  // nothing asked: an explicit --max-len takes the widest chunk both cards hold beside it, as b70-serve's one request does
  if (a.chunk == 0 && a.prefill && !a.max_len.is_auto)
    path.chunk_cap = runtime::tp_chunk_cap_that_fits(card, a.crossing, len, weights, dev, a.reserve, a.kv, path, a.mtp);
  if (a.max_len.is_auto) {
    len = runtime::tp_max_len_that_fits(card, a.crossing, weights, dev, a.reserve, cards[0].trained_max_len, a.kv,
                                        path, a.mtp);
    if (len == 0)
      throw std::runtime_error("--parallel tp --max-len auto: not even " + std::to_string(runtime::kMinAutoMaxLen) +
                               " positions fit both cards beside the weights");
    for (uint32_t r = 0; r < 2; ++r) loader::set_max_len(r == 0 ? d0 : d1, cards[r], len);
  } else {
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::MemoryPlan p = runtime::tp_card_plan(card, a.crossing, len, weights[r], a.kv, path, a.mtp);
      if (p.total() + a.reserve > dev[r])
        throw std::runtime_error("--parallel tp --max-len " + std::to_string(len) + " does not fit card " +
                                 std::to_string(r) + ": " + runtime::describe(p, dev[r], a.reserve) +
                                 " - --max-len auto gives the largest that fits");
    }
  }
  std::array<size_t, 2> spare{};   // what the plan leaves free: the prompt pass's resident slabs
  for (uint32_t r = 0; r < 2; ++r) {
    const runtime::MemoryPlan p = runtime::tp_card_plan(card, a.crossing, len, weights[r], a.kv, path, a.mtp);
    std::print(stderr, "{}", runtime::vram_block({runtime::vram_parts(p, runtime::vram_state_name(p), "DFlash drafter"),
                                                  a.reserve, dev[r]},
                                                 r, 2, runtime::vram_utf8()));
    spare[r] = p.total() + a.reserve < dev[r] ? dev[r] - p.total() - a.reserve : 0;
  }
  a.check_len(len);

  runtime::TpEngine eng(d0, d1, std::move(cards), len, {}, a.kv);
  std::print(stderr,
             "engine: --parallel tp, crossing {}; {:d} launches a card ({:d} modules / {:d}), max_len {:d}, kv cache {}{}\n",
             model::tp_crossing_name(eng.crossing()), eng.step(0).kernel_count, eng.step(0).modules.size(),
             eng.step(1).modules.size(), eng.max_len(), runtime::kv_cache_name(eng.kv_cache()),
             eng.mtp() ? ", MTP head on both cards (verify lists M = 1..4, draft lists on each card's vocabulary half)"
                       : "");
  if (a.prefill) {   // outside the timed window, as one card's prepare_prefill
    eng.set_prefill_backend(a.backend);
    eng.set_prefill_chunk_cap(path.chunk_cap);
    eng.set_prefill_resident_budget(spare);
    eng.prepare_prefill();
    std::print(stderr, "prefill backend: {}, chunk cap {:d}, crossings {}\n",
               runtime::prefill_backend_name(eng.prefill_backend()), eng.prefill_chunk_cap(),
               eng.prefill_overlaps() ? "on the copy engines (the wavefront)" : "on the compute lists (no overlap)");
    std::print(stderr, "prefill: resident {} slabs {:.3f} / {:.3f} GB (card 0 / 1, the memory the plan leaves free)\n",
               eng.prefill_backend() == runtime::PrefillBackend::L0Int8 ? "int8 linear" : "bf16 mixer",
               eng.prefill_resident_bytes(0) / 1e9, eng.prefill_resident_bytes(1) / 1e9);
    notice_int8_prefill(eng.prefill_backend(), "Qwen3.8-27B");
  }
  for (uint32_t r = 0; r < 2; ++r) std::print(stderr, "{}\n", eng.memory_line(r).c_str());
  if (!a.ids_first.empty()) ids_before_bench(eng, a.ids_first, a.n, a.ids_first_prefill, a.bench_prefill, a.chunk);

  // the run's own prompt: prefilled under --prefill (--ids) or --prefill-length (--bench)
  const bool prefill = a.bench ? a.bench_prefill : a.prefill;
  // --prefill-length a,b,...: every length on this load, in the order given, each from the loaded state (reset
  // between them, as --ids beside --bench)
  const std::vector<uint32_t> lens = a.lengths.size() > 1 ? a.lengths : std::vector<uint32_t>{uint32_t(a.ids.size())};
  if (a.bench && a.bench_prefill)
    warm_prompt_pass(eng, std::vector<uint32_t>(a.ids.begin(), a.ids.begin() + lens[0]), a.chunk, a.tg);
  for (size_t li = 0; li < lens.size(); ++li) {
    if (li) eng.reset();
    const std::vector<uint32_t> run(a.ids.begin(), a.ids.begin() + lens[li]);
    const uint32_t len = lens[li];
    const size_t launches0 = eng.prefill_launches();
    const auto t0 = std::chrono::steady_clock::now();
    if (prefill) eng.prefill(run, a.chunk);
    else eng.ingest(run);
    const double ingest_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (prefill)
      std::print(stderr,
                 "pp: {:d} ids in {:.1f} ms ({:.2f} t/s) -- both cards, first prefill launch to the first generated id in "
                 "cur_token; chunk {:d}, {:d} L0 launches (both cards), pos {:d}\n",
                 run.size(), ingest_ms, ingest_ms > 0.0 ? double(run.size()) * 1000.0 / ingest_ms : 0.0,
                 a.chunk ? a.chunk : eng.prefill_chunk_cap(), eng.prefill_launches() - launches0, eng.pos());
    else
      std::print(stderr, "ingest: {:d} ids in {:.1f} ms ({:.2f} ms/token), pos {:d}\n", run.size(), ingest_ms,
                 run.empty() ? 0.0 : ingest_ms / double(run.size()), eng.pos());
    const auto report = [&](uint32_t n) {
      std::print(stderr, "generate: {:d} ids, {:.2f} t/s, {:.2f} ms/token ({:.1f}% of it inside the fences)\n", n,
                 eng.last_tok_per_s(), n ? eng.last_gen_ms() / n : 0.0,
                 eng.last_gen_ms() > 0.0 ? 100.0 * eng.last_fence_ms() / eng.last_gen_ms() : 0.0);
    };
    if (!a.bench && a.mtp) return a.run_mtp(eng);
    if (!a.bench) {
      eng.generate(a.n, [](uint32_t id) {
        std::print("{:d}\n", id);
        std::fflush(stdout);
      });
      report(a.n);
      return 0;
    }
    eng.generate(a.tg);
    report(a.tg);
    const char* sha = std::getenv("B70_GIT_SHA");
    if (sha == nullptr || *sha == '\0') sha = "unknown";
    // The single-card row's columns; the tag names the configuration, so interleaved arms sort apart.
    const std::string tags = std::string(a.lm_head == loader::LmHeadForm::Int8 ? " int8-head" : "") +
                             (a.kv == runtime::KvCache::Int8 ? " int8-kv" : "") + " tp2-" +
                             model::tp_crossing_name(eng.crossing());
    std::print("| b70-decode {}{} | {:d} | {:d} | {:.2f} | {:.2f} |\n", sha, tags.c_str(), len, a.tg, eng.last_tok_per_s(),
               eng.last_gen_ms() / double(a.tg));
    if (a.bench_prefill)   // one card's pp row, the configuration in the tag
      std::print("| b70-decode {}{} {} pp | {:d} | {:d} | {:.1f} | {:.2f} |\n", sha, tags.c_str(),
                 runtime::prefill_backend_name(a.backend), len, a.chunk ? a.chunk : eng.prefill_chunk_cap(), ingest_ms,
                 ingest_ms > 0.0 ? double(run.size()) * 1000.0 / ingest_ms : 0.0);
    std::print(stderr,
               "(measured, one run. The recorded figure is the median of three on an idle machine, interleaved with\n"
               " the one-card row.)\n");
  }
  return 0;
}

}  // namespace cli
