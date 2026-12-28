#pragma once
// One tensor-parallel pair of cards serving Qwen3.8: both cards' slices loaded, the context and KV pool planned on
// both, runtime::TpEngine over them (with the split DFlash drafter when asked) and the slots engine over its requests.
// b70-serve --parallel tp builds one; --parallel replica-tp builds two behind cli::ReplicaEngine.
#include <array>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <vector>

#include "cli/dflash_args.h"
#include "cli/max_len.h"
#include "cli/pipeline_serve_adapter.h"
#include "cli/slots_engine.h"
#include "cli/stdout_to_stderr.h"
#include "cli/tp_dflash.h"
#include "cli/tp_pair_plan.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/dflash/tp_dflash_drafter.h"
#include "runtime/tp_engine.h"
#include "runtime/tp_plan.h"
#include "runtime/vram_bars.h"

namespace cli {

// --vision on the Qwen3.8 serve path: the checkpoint whose tower and image processor run (empty: no images),
// the largest and the smallest image, and the tower's bytes on card 0 (cli::VisionSide::planned_bytes) - kept off
// card 0 by every plan.
struct QwenVision {
  std::string dir;
  uint32_t max_pixels = 0, min_pixels = 0;   // 0: the checkpoint's own smallest image
  size_t bytes = 0;
};

struct TpServe {
  QwenVision vision;   // the tower on the pair's first card (bytes 0: none there)
  runtime::PrefillBackend backend = runtime::PrefillBackend::L0;
  std::string snapshot_dir;
  cli::MaxLenArg max_len_arg;
  size_t mem_reserve = 0;
  runtime::KvCache kv_cache = runtime::KvCache::Bf16;
  loader::LmHeadForm lm_head = loader::LmHeadForm::Int8;
  uint32_t mtp_k = 0;
  bool mtp_auto = false;
  bool prefix_auto = true;
  uint32_t prefix_cache_gb = 0;
  uint32_t trained = 0;
  std::vector<uint32_t> eos;
  std::string auto_why;   // " (auto)" when --parallel auto chose the mode, printed
  cli::dflash::Args dflash;   // --spec dflash, the drafter split over both cards
  bool dflash_lookup = false;   // lookup inside DFlash (policy under TP)
  uint32_t max_num_seqs = 1;    // above 1: the requests on one KV page pool over both cards
  uint32_t pp_asked = 0;        // --prefill-chunk's rows, 0 for auto
  bool deterministic = runtime::TpOptions{}.deterministic;   // one kernel form at every row count (TpOptions)
};

struct TpPair {
  uint32_t len = 0;
  runtime::PoolShape pool;
  std::string layout;
  const model::ModelDesc* card = nullptr;
  std::unique_ptr<runtime::dflash::TpDFlashDrafter> drafter;   // outlives the engine
  std::unique_ptr<runtime::TpEngine> engine;
  std::unique_ptr<cli::TpSlotsEngine> slots_engine;

  // `d0` and `d1`: the pair's cards (peer access both ways, checked here). `vocab_used`: the tokenizer's; `hooked`: the
  // prefix cache is on; `tag`: said before the pair's own lines ("" for the only pair).
  TpPair(l0::Context& d0, l0::Context& d1, const TpServe& a, uint32_t vocab_used, bool hooked,
         const std::string& tag) {
    if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0))
      throw std::runtime_error(
          "--parallel tp: the cards cannot access each other's memory (zeDeviceCanAccessPeer 0 -> 1 and 1 -> 0), and "
          "every crossing writes the other card's VRAM. Peer access needs the P2P-capable kernel and both cards under "
          "one root complex (docs/01-hardware.md)");
    const bool head = a.mtp_k > 0;
    const model::TpCrossing crossing = runtime::kTpDefaultCrossing;
    std::array<loader::LoadedModel, 2> cards = [&] {
      StdoutToStderr redirect;
      const uint32_t load_len = cli::load_len(a.max_len_arg, a.trained);
      return std::array<loader::LoadedModel, 2>{
          loader::load_tp(d0, a.snapshot_dir, loader::TpSlice{0, crossing}, load_len, a.lm_head, head),
          loader::load_tp(d1, a.snapshot_dir, loader::TpSlice{1, crossing}, load_len, a.lm_head, head)};
    }();
    for (loader::LoadedModel& c : cards) c.mrope = mrope_builds(a.vision.dir);   // --vision: the M-RoPE writers
    card = cards[0].desc;
    const std::array<size_t, 2> weights{cards[0].report.total() - cards[0].report.rope_bytes,
                                        cards[1].report.total() - cards[1].report.rope_bytes};
    const std::array<size_t, 2> card_bytes{d0.memory_bytes(), d1.memory_bytes()};
    // the drafter's halves beside the cards' slices, planned with them.
    std::unique_ptr<cli::dflash::TpLoaded> halves;
    if (a.dflash.on) {
      StdoutToStderr redirect;
      halves = std::make_unique<cli::dflash::TpLoaded>(cli::dflash::load_tp({&d0, &d1}, a.dflash, cards));
    }
    const runtime::DrafterPlan drafter_plan = halves ? halves->plan : runtime::DrafterPlan{};
    // the context or the requests' pool, and the prompt pass's chunk, with the vision tower off d0
    // (cli::served_tp_pair)
    const TpPairPlan planned =
        served_tp_pair(*card, crossing, weights, card_bytes, a.mem_reserve, cards[0].trained_max_len, a.max_len_arg,
                       a.max_num_seqs, a.pp_asked, a.kv_cache, a.backend, head, drafter_plan, a.vision.bytes);
    len = planned.len;
    pool = planned.pool;
    const runtime::PrefillPath& path = planned.path;
    if (pool.pages != 0) {
      std::print(stderr, "{}kv pool: {:d} pages of {:d} ({:d} tokens, half the kv heads on each card) shared by {:d} "
                         "requests; one request up to {:d}{}\n",
                 tag, pool.pages, runtime::kKvPage, pool.positions(), a.max_num_seqs, pool.cap,
                 a.max_len_arg.is_auto ? "" : " (--max-len)");
      for (uint32_t r = 0; r < 2; ++r) loader::set_max_len(r == 0 ? d0 : d1, cards[r], len, pool.cap);
    } else if (a.max_len_arg.is_auto) {
      std::print(stderr,
                 "max_len: auto -> {:d} (the largest multiple of {:d} that fits BOTH cards, {:.3f} and {:.3f} GB, with "
                 "a {:.3f} GB reserve each; trained context {:d})\n",
                 len, runtime::kMaxLenQuantum, card_bytes[0] / 1e9, card_bytes[1] / 1e9, a.mem_reserve / 1e9,
                 cards[0].trained_max_len);
      if (a.vision.bytes != 0)
        std::print(stderr, "max_len: card 0 keeps {:.3f} GB more for the vision tower\n", a.vision.bytes / 1e9);
      for (uint32_t r = 0; r < 2; ++r) loader::set_max_len(r == 0 ? d0 : d1, cards[r], len);
    }
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::MemoryPlan p =
          pool.pages != 0
              ? runtime::tp_plan_pool(*card, crossing, pool, weights[r], a.kv_cache, path, head, drafter_plan)
              : runtime::tp_card_plan(*card, crossing, len, weights[r], a.kv_cache, path, head, drafter_plan);
      std::print(stderr, "{}", runtime::vram_block({runtime::vram_parts(p, runtime::vram_state_name(p), "DFlash drafter"),
                                                    a.mem_reserve + (r == 0 ? a.vision.bytes : 0), card_bytes[r]},
                                                   r, 2, runtime::vram_utf8()));
    }
    if (halves)
      drafter = std::make_unique<runtime::dflash::TpDFlashDrafter>(
          std::array<l0::Context*, 2>{&d0, &d1}, std::move(halves->halves), len, a.dflash.max_k,
          runtime::CaptureOptions{}, pool.pages != 0 ? a.max_num_seqs : 1);
    engine = std::make_unique<runtime::TpEngine>(
        d0, d1, std::move(cards), len, runtime::TpOptions{.deterministic = a.deterministic}, a.kv_cache,
        drafter.get(),
        pool.pages != 0 ? std::vector<uint32_t>(a.max_num_seqs, pool.cap) : std::vector<uint32_t>{}, pool.pages);
    if (drafter) drafter->attach(*engine);
    layout = pool.pages != 0 ? std::to_string(pool.seqs) + " sharing " + std::to_string(pool.pages) +
                                   " KV pages, one up to " + std::to_string(pool.cap)
                             : std::to_string(len);
    if (pool.pages != 0)
      std::print(stderr, "{}slots: {:d} ({}) - several requests at once over both cards; the lists captured in {:.0f} ms\n",
                 tag, engine->slots(), layout.c_str(), engine->capture_ms());
    engine->set_prefill_backend(a.backend);
    engine->set_prefill_chunk_cap(path.chunk_cap);
    engine->set_prefill_resident_budget(planned.spare);
    engine->prepare_prefill();   // the two cards' prefill scratch, crossings and head rows at load, not in a request
    for (uint32_t r = 0; r < 2; ++r) std::print(stderr, "{}\n", engine->memory_line(r).c_str());
    // DSpine's 15 drafts need its 16-row list, built beside one request: beside several, the 8-row lists' 7
    const uint32_t k = a.dflash.on ? std::min(a.dflash.max_k, engine->max_draft()) : a.mtp_k;
    // the scheduler's engine: a tp adapter per slot, the row lists for a step of several requests, as one card's slots
    slots_engine = std::make_unique<cli::TpSlotsEngine>(*engine, vocab_used, k, a.dflash_lookup && engine->slots() == 1,
                                                        hooked, runtime::TpEngine::kMaxRows, a.dflash.on);
  }
};

}  // namespace cli
