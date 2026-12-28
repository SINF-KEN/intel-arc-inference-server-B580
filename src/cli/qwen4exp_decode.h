#pragma once
// b70-decode's Qwen3.8-Flash-Next path (and the Qwen4 family's: Qwen4-27B, Qwen4-35B-A3B) - the CLI dispatches on
// config.json's model_type (loader::is_qwen4exp_checkpoint: qwen4_exp, qwen4_moe, qwen4 and their _text forms) and
// runs runtime::qwen4exp::Qwen4ExpEngine on one card or runtime::qwen4exp::Qwen4ExpTpEngine on two. `--ids` and `--bench`
// exactly as the other paths print them (ids on stdout, one per line; the bench row on stdout); the prompt goes through
// the decode list one replay per id, or
// (--prefill / --prefill-length) through Qwen4ExpEngine::prefill in chunks.
//
//   --layers N|auto    the development mode - load only layers [0, N) of the checkpoint, then the final
//                      mixer and the head; `auto` is the planner's largest N that fits
//                      (runtime::qwen4exp::layers_that_fit). Without it the whole model loads with the expert tier
//                      (settle) - 512 experts x 48 layers do not fit two B70s, so each card keeps
//                      the most-routed experts its VRAM holds and the kernels read the rest from pinned host memory
//   the PLE int8 file  <snapshot>-ple-int8/, beside the checkpoint (loader::q4_ple_dir; no flag)
//   --parallel auto|1|tp   auto (the default): tp on two visible cards for the whole model with the int8 head, else
//                      one card (the --layers development mode, --dump-taps) - Qwen3.8-Flash-Next always tp, refused
//                      on one card (is_flash_next); 1; tp:
//                      tensor parallel - each card holds half of every layer (runtime::qwen4exp::Qwen4ExpTpEngine), the
//                      two all-reduces a layer over P2P;
//   --lm-head bf16|int8 (bf16 by default, as b70-decode's other paths), --max-len N|auto (<= the trained 262144)
// the prompt through Qwen4ExpEngine::prefill in chunks:
//   --prefill          (--ids) the prompt prefilled, then --n greedy ids
//   --prefill-length N (--bench) depth N prefilled and timed (the pp row), then --tg decoded
//   --prefill-chunk C  the chunk width (the default: by the prompt's length on the planner's 2048 or 4096 rows,
//                      runtime::qwen4exp::pf_chunk_choice, Qwen4ExpEngine::prefill_chunk; a C past 2048 plans its
//                      scratch, runtime::qwen4exp::pf_wide_rows)
//   --prefill-backend l0|l0-int8  l0 (the default); l0-int8 (opt-in): the four int4 dense linears on the rotated
//                      int8 walk (Qwen4ExpDesc::pf_int8), the experts and the rest as l0
// A prefilling run plans the prefill scratch into --layers auto, --max-len auto and the fit.
//   --kv-cache bf16|int8|int4  int4 uses the rotated cache path with packed K and V on Qwen4-35B-A3B.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <memory>
#include <optional>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "cli/bench_prompt.h"
#include "cli/flags.h"
#include "cli/hardware_gate.h"
#include "cli/ids_before_bench.h"
#include "cli/max_len.h"
#include "cli/parallel_auto.h"
#include "cli/pipeline_args.h"
#include "cli/tap_dump.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "l0/context.h"
#include "loader/lm_head_int8.h"
#include "loader/qwen4exp_layout.h"
#include "loader/qwen4exp_loader.h"
#include "loader/qwen4exp_repack.h"
#include "loader/snapshot.h"
#include "model/dflash.h"
#include "model/qwen4exp.h"
#include "runtime/vram_bars.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill_backend.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"

namespace cli::qwen4exp {

// The bench prompt, cycled to --depth: the first 42 ids of tests/golden/prompts/q4exp_short.ids (prose.txt through
// the original's tokenizer - Qwen3.8's committed ids re-encode identically).
inline constexpr uint32_t kQwen4ExpBenchPrompt[] = {
    760,   72103, 506,   37119, 557,  11012, 3213, 310,   6512, 279,   61789, 272,  1072, 2272,
    279,   197616, 2271, 13,    469,  68042, 29123, 7247, 383,  279,   1387,  12615, 1345, 279,
    49813, 78911, 1141,  20459, 13,   3113,  7840, 279,  2981, 1000,  381,   16850, 1495, 13};


// True when `path` resolves to a snapshot whose config.json says model_type qwen4_exp (or qwen4_exp_text). A path
// that does not resolve is not this family: the caller's own flow then reports it.
inline bool is_qwen4exp(const std::string& path) {
  try {
    return loader::is_qwen4exp_checkpoint(loader::resolve_snapshot(path));
  } catch (const std::exception&) {
    return false;
  }
}

// The family member's name in a refusal, from config.json's model_type: Qwen4-27B (qwen4), Qwen4-35B-A3B (qwen4_moe),
// else Qwen3.8-Flash-Next (model::q4_model_name names a read descriptor).
inline std::string model_name(const std::string& path) {
  try {
    const std::string t = loader::model_type_of(loader::read_json(loader::resolve_snapshot(path) + "config.json"));
    if (t == "qwen4" || t == "qwen4_text") return "Qwen4-27B";
    if (t == "qwen4_moe" || t == "qwen4_moe_text") return "Qwen4-35B-A3B";
  } catch (const std::exception&) {
  }
  return "Qwen3.8-Flash-Next";
}

// Qwen3.8-Flash-Next (model_type qwen4_exp) runs on two cards a model instance: --parallel tp, or b70-serve's
// replica-tp (two tp pairs on four cards). On one card the whole model keeps 28.3 GB of its weights on the card and
// 39 GB of experts in host memory, and that start ends in ZE_RESULT_ERROR_DEVICE_LOST right after the load - so one
// card, replica (the model on each card) and the one-card-only flags are refused before any device opens.
inline bool is_flash_next(const std::string& path) {
  return is_qwen4exp(path) && model_name(path) == "Qwen3.8-Flash-Next";
}
inline constexpr const char* kFlashNextTwoCards = "Qwen3.8-Flash-Next runs on two cards: use --parallel tp";

struct DecodeArgs {
  std::string path, ids_path;
  uint32_t n = 0, depth = 4096, tg = 256;
  bool bench = false;
  MaxLenArg max_len{false, 16384};
  size_t reserve = 0;
  size_t vision_bytes = 0;      // the vision tower on device 0, weights + scratch (runtime::less_vision)
  size_t card_bytes = 0;        // the smallest visible card's memory (cli::hardware_gate): the fit checks before a device opens
  uint32_t cards = 1;           // the visible cards (cli::hardware_gate): --parallel auto's choice (run_decode)
  size_t prefix_bytes = 0;     // b70-serve's explicit --prefix-cache-gb: pinned host memory settle keeps for it (auto
                                // sizes itself after the load from what is left)
  loader::LmHeadForm lm_head = loader::LmHeadForm::Checkpoint;
  uint32_t layers = 0;          // --layers N (0: not given)
  bool layers_auto = false;     // --layers auto
  PipelineArgs pipe;            // the mode as parsed
  bool parallel_given = false;
  // --prefill (--ids), --prefill-length N (--bench at depth N: the pp row), --prefill-chunk C (0 = the planner's),
  // --prefill-backend as parsed (l0 only). `pp_lengths`: --prefill-length a,b,... (depth = the largest), each length
  // timed on the one load from the loaded state.
  bool prefill = false, pp = false, pp_backend_given = false;
  std::vector<uint32_t> pp_lengths;
  uint32_t pp_chunk = 0;
  runtime::PrefillBackend pp_backend = runtime::PrefillBackend::L0;
  // What else was asked for, for the refusals.
  bool mtp = false, kv8 = false, kv4 = false, profile = false;
  const char* kv_name() const { return kv4 ? "int4" : kv8 ? "int8" : "bf16"; }
  // b70-serve's --spec mtp / --spec loads the MTP head - the planner (settle) then carries its weights, its
  // buffers and the verify rows (runtime::qwen4exp::plan(..., mtp)). b70-decode never sets it.
  bool load_mtp = false;
  // b70-serve --spec dflash: the DFlash 2 drafter's descriptor and load format - the planner (settle) carries its
  // weights, buffers and prompt tap staging on the last device in place of the head (runtime::qwen4exp::plan(..., dflash)).
  std::optional<model::DFlashDesc> dflash;
  loader::DraftFormat df_format = loader::DraftFormat::Int4G64;
  // --dump-taps OUT[,OUT...] with --ids IN[,IN...] (one or two cards, the prompt pass on): dump_taps' files.
  std::string dump_taps;
  // --host-experts (runtime::qwen4exp::CpuExperts): auto = Adaptive, gpu = Off, cpu = All; `host_experts_given`:
  // named on the command line (an explicit gpu / cpu where it cannot apply is refused or noted; auto is silent).
  runtime::qwen4exp::CpuExperts::Mode host_experts = runtime::qwen4exp::CpuExperts::Mode::Adaptive;
  bool host_experts_given = false;
  // --n-gram-location: where the PLE table's q rows are kept (settle resolves auto).
  // The names are --n-gram-location's spellings, what each does as its refusal lists it.
  enum class PleTable {
    Ssd [[=common::Name("ssd", "the n-gram table's rows read from the drive as each step needs them")]],
    Ram [[=common::Name("ram", "pinned in host memory")]],
    Auto [[=common::Name("auto", "ram when host memory holds the table, else ssd")]],
  } ple_table = PleTable::Ssd;
  std::string weights_cache;    // --weights-cache DIR (empty: off; loader/weights_cache.h)
  // b70-serve --max-num-seqs: the requests whose state each card holds (Qwen4ExpDesc::seqs) - settle plans each one's
  // state and scratch and, above 1, the KV page pool of every request's pages at max_len, so the experts kept resident
  // and --max-len auto are those that leave room for them.
  uint32_t seqs = 1;
  bool int8_head() const { return lm_head == loader::LmHeadForm::Int8; }
  bool prefills() const { return prefill || pp; }
  bool pf_int8() const { return pp_backend == runtime::PrefillBackend::L0Int8; }
};

inline uint32_t devices_of(const DecodeArgs& a) { return a.pipe.tp() ? 2u : 1u; }

// --parallel auto's inputs (cli/parallel_auto.h): the family's models, and what runs on one card alone.
inline const ParallelModel& parallel_model(const std::string& path) {
  return is_flash_next(path) ? kParallelFlashNext : kParallelQwen4;
}
inline std::string one_card_only(const DecodeArgs& a) {
  if (a.layers != 0 || a.layers_auto) return "--layers loads a part of the model on one card";
  if (!a.dump_taps.empty()) return "--dump-taps reads one card's rows";
  if (!a.int8_head()) return "two cards split the int8 head only";
  return "";
}

// Every refusal that needs no device and no tensor - in this order, each by name (tests/CMakeLists.txt's
// cli_reject_qwen4exp_*).
// --host-experts auto|gpu|cpu; anything else refused.
// (the flags themselves are enum-typed: cli/flags.h parses and refuses them; this one is for a value from elsewhere)
inline runtime::qwen4exp::CpuExperts::Mode host_experts_mode(const std::string& v) {
  return flags::parse_enum<runtime::qwen4exp::CpuExperts::Mode>("--host-experts", v);
}
// --n-gram-location, or --ple-table (its other spelling) when only that is given.
inline const flags::Arg<DecodeArgs::PleTable>& n_gram_location(const flags::Arg<DecodeArgs::PleTable>& loc,
                                                               const flags::Arg<DecodeArgs::PleTable>& old) {
  return old.given && !loc.given ? old : loc;
}
inline std::string ple_table_refusal(const std::string& v) {
  return "--n-gram-location " + v + " is for Qwen3.8-Flash-Next and Qwen4-35B-A3B, which have a per-layer n-gram "
         "table; this model has none - drop --n-gram-location";
}
// An explicit --host-experts gpu / cpu on any other model: refused before the device (auto is silent there).
inline std::string host_experts_refusal(const std::string& v) {
  return "--host-experts " + v + " is for Qwen3.8-Flash-Next and Qwen4-35B-A3B, whose experts that do not fit "
         "the cards sit in host memory; this model keeps every weight on the cards - drop --host-experts";
}
inline void check_args(const DecodeArgs& a) {
  if (is_flash_next(a.path)) {
    if (a.pipe.mode == Parallel::One || a.pipe.replica())
      throw std::runtime_error(std::string("--parallel ") + common::enum_name(a.pipe.mode) + " puts the model on one "
                               "card - " + kFlashNextTwoCards);
    if (!a.dump_taps.empty())
      throw std::runtime_error(std::string("--dump-taps needs a model on one card - ") + kFlashNextTwoCards);
    if (a.layers_auto)
      throw std::runtime_error(std::string("--layers auto plans one card - ") + kFlashNextTwoCards + " --layers N");
  }
  if (a.mtp)
    throw std::runtime_error("b70-decode runs " + model_name(a.path) + " plain: its MTP head is served by b70-serve "
                             "--spec mtp and measured by qwen4exp_mtp_test - drop --spec mtp");
  if (a.profile)
    throw std::runtime_error("--profile is not built for " + model_name(a.path) + " (--bench times it)");
  if (!a.dump_taps.empty() && (a.bench || a.pipe.tp() || a.n == 0))
    throw std::runtime_error("--dump-taps takes --ids and --n on one card");
  if (a.pipe.tp() && !a.int8_head())
    throw std::runtime_error("--parallel tp splits the int8 lm_head by vocabulary between the cards: add --lm-head int8");
}

inline model::Qwen4ExpDesc checkpoint_desc(const std::string& snapshot, bool kv8, bool pf_int8, bool kv4 = false) {
  const std::string dir = loader::resolve_snapshot(snapshot);
  (void)loader::check_qwen4exp_checkpoint_config(loader::read_json(dir + "config.json"));
  return loader::qwen4exp_checkpoint_desc(dir, 0, kv8, pf_int8, kv4);
}

inline void check_checkpoint_args(const DecodeArgs& a, const model::Qwen4ExpDesc& d) {
  if (a.pipe.tp() && a.layers_auto)
    throw std::runtime_error("--layers auto is not planned under --parallel tp: --layers N");
  if (a.layers > d.layers)
    throw std::runtime_error("--layers " + std::to_string(a.layers) + " exceeds the checkpoint's " +
                             std::to_string(d.layers));
  if (!a.max_len.is_auto && a.max_len.value > d.trained_max_len)
    throw std::runtime_error("--max-len " + std::to_string(a.max_len.value) +
                             " exceeds " + model::q4_model_name(d) + "'s trained context " +
                             std::to_string(d.trained_max_len));
}

inline std::vector<uint32_t> read_ids(const std::string& path, uint32_t vocab, const std::string& model) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open --ids file '" + path + "'");
  std::vector<uint32_t> ids;
  std::string w;
  while (f >> w) {
    if (w.empty() || w.find_first_not_of("0123456789") != std::string::npos || w.size() > 10)
      throw std::runtime_error("--ids file '" + path + "' is not whitespace-separated ids");
    const unsigned long long v = std::stoull(w);
    if (v >= vocab)
      throw std::runtime_error("--ids file '" + path + "': id " + w + " is outside " + model + "'s vocabulary (" +
                               std::to_string(vocab) + " rows)");
    ids.push_back(uint32_t(v));
  }
  if (ids.empty()) throw std::runtime_error("--ids file '" + path + "' is empty");
  return ids;
}

struct Settled {
  model::Qwen4ExpDesc desc;   // the truncated descriptor
  model::Q4Placement placement;
  uint32_t max_len = 0;
  std::optional<runtime::qwen4exp::ExpertTier> tier;   // the whole model's (load_qwen4exp's tier); with --layers N
                                                       // none: every expert resident (or B70_Q4_RESIDENT's, the loader)
  std::optional<runtime::qwen4exp::ExpertTier> tier1;  // --parallel tp: card 1's (`tier` is card 0's)
  uint32_t pf_rows = runtime::qwen4exp::kPfC;          // the prefill scratch's chunk rows (runtime::qwen4exp::pf_chunk_choice)
  std::array<size_t, model::kQ4TpCards> mixer_slab_bytes{}, hc_slab_bytes{};
  // the slab bytes taken off each card before the experts, context and pool were planned (slabs_kept); zero: the
  // slabs only where the plan leaves room after them, else the prompt pass dequantises them every call
  std::array<size_t, model::kQ4TpCards> slabs_held{};
  bool ple_ssd = false;                                // --n-gram-location resolved: the q rows read from the SSD
};

// The whole model's --max-len auto (speed first with a 65536 floor): each GB of
// context is a GB of experts out of VRAM, so the largest of 65536 / 131072 / 262144 whose projected decode stays within
// 1 % of 65536's (runtime::qwen4exp::tier_decode_ms, derived), never below 65536.
inline constexpr uint32_t kWholeMinLen = 65536;
inline constexpr double kWholeAutoSlack = 1.01;
using runtime::qwen4exp::tier_decode_ms;

// An asked --prefill-chunk's scratch rows (refused past the widest the shape set is built at), and the line that says so.
inline uint32_t asked_pf_rows(uint32_t chunk, uint32_t widest) {
  const uint32_t rows = runtime::qwen4exp::pf_asked_rows(chunk, widest);
  std::print(stderr, "prefill chunk: {:d} rows (--prefill-chunk; the scratch is planned at {:d} rows)\n", chunk, rows);
  return rows;
}

// The prefill chunk's line: what the 4096-row chunk's scratch keeps from the experts and the projected decode either way.
inline void print_pf_rows(const runtime::qwen4exp::PfChunkChoice& c) {
  size_t held = 0, grow = 0;
  for (size_t i = 0; i < c.held.size(); ++i) {
    held = std::max(held, c.held[i]);
    grow = std::max(grow, c.grow[i]);
  }
  std::print(stderr, "prefill chunk: {:d} rows (the {:d}-row chunk's scratch takes {:.3f} GB a card from the experts over the {:d}-row one's, "
             "{:.3f} GB of it while decoding - the rest is lent back between prompts; projected decode {:.2f} -> {:.2f} ms "
             "a token, {} {:.0f}%{})\n", c.rows, c.wide, grow / 1e9, c.narrow, held / 1e9, c.ms_narrow, c.ms_wide,
             c.ms_wide <= c.ms_narrow * (1.0 + runtime::qwen4exp::kPfWideDecodeBar) ? "within" : "over",
             100 * runtime::qwen4exp::kPfWideDecodeBar, c.grow[1] > 0 ? "; two cards take it whenever both keep an expert cache" : "");
}

// The layer count, placement and max_len for this run, from the planner (before the load: each layer goes straight
// onto its device). `full` is the checkpoint's descriptor (all its layers). Prints the choice and the plan.
// Without --layers the whole model loads with the expert tier: each card's VRAM left after the rest of the plan holds
// the most-routed experts (the routing profile in or beside the snapshot, else id order), the rest pinned host memory.
// B70_Q4_RESIDENT (a test placement, runtime::qwen4exp::fill_tier) forces the residents at any layer count.
// Host memory: the PLE table, the experts' host mirrors and an explicit prefix cache are pinned
// beside the cards - they must fit MemAvailable less the margin (loader::check_q4_host_fit) before anything is pinned;
// the whole model's --max-len auto stops at the first length whose mirrors would not. `avail`: MemAvailable (a test
// gives its own).
// The prompt pass's mixer and hyper-connection slabs (bf16, or the int8 pass's columns) stay resident on the whole
// model when they move no routed expert: with their bytes off every card, every routed expert still fits the cards at
// the context the plan starts from (--max-len auto's floor 65536, or the explicit --max-len; slabs_kept). Then the
// experts, the context and the pool are planned on what they leave (auto's context may come out shorter); otherwise
// the slabs are kept only where the plan leaves room after everything else, and every prompt call dequantises them.
// (Without them held, several requests' KV pool would grow into that room and slow every prompt sent beside decode.)
inline Settled settle(const model::Qwen4ExpDesc& checkpoint, const DecodeArgs& a,
                      const std::array<size_t, model::kQ4TpCards>& card_bytes, const std::string& snapshot,
                      const loader::Q4PleHost* ple_host,   // nullptr: a model without a PLE layer
                      size_t avail = loader::q4_mem_available()) {
  namespace rq = runtime::qwen4exp;
  // the vision tower sits on device 0 (the embedding's): everything below plans against what it leaves
  const std::array<size_t, model::kQ4TpCards> dev = runtime::less_vision(card_bytes, a.vision_bytes);
  // One card past 4 requests at a --max-len whose bf16 KV cache leaves the card short of every routed expert runs with
  // the int8 KV cache only (the trained 1M: with the MTP head it does not fit at all - 32.0 GB of the card's 32.5 before
  // the reserve - and with the drafter it moves experts to host memory): the refusal names it
  const bool kv_bound = !a.pipe.tp() && !a.kv8 && !a.max_len.is_auto && a.seqs > rq::kWideRows / rq::kVerifyRows;
  const auto kv_refusal = [&](const std::string& why) {
    return std::runtime_error(std::format("--max-len {:d} with {:d} requests on one card does not fit with the bf16 KV "
                                          "cache: add --kv-cache int8, or lower --max-num-seqs - {}{}",
                                          a.max_len.value, a.seqs, why, tower_note(a.vision_bytes)));
  };
  // a plan that does not fit what the tower leaves: the refusal says where the tower's bytes went
  const auto require_fits = [&](const std::vector<rq::DevicePlan>& pl) {
    try {
      rq::require_fits(pl, dev, a.reserve);
    } catch (const std::runtime_error& e) {
      if (kv_bound) throw kv_refusal(e.what());
      throw std::runtime_error(e.what() + tower_note(a.vision_bytes));
    }
  };
  model::Qwen4ExpDesc full = checkpoint;
  full.seqs = a.seqs;
  const bool int8 = a.int8_head(), pf = a.prefills();   // the prefill scratch planned
  // the widest prompt-pass scratch this model's shape set is built at: no wider chunk is planned
  const bool ple_bf16 = ple_host && ple_host->scale() == loader::Q4PleScale::Bf16;
  const uint32_t widest = rq::pf_widest_built(full, a.pipe.tp(), ple_bf16,
                                              [](const std::string& v) { return std::ifstream(kernels::path(v)).good(); });
  const bool hd = a.load_mtp;                            // the MTP head planned
  const model::DFlashDesc* df = a.dflash ? &*a.dflash : nullptr;   // or the drafter
  const loader::DraftFormat dff = a.df_format;
  const uint32_t devs = devices_of(a), cap = full.trained_max_len;
  const size_t ple_ram = ple_host ? loader::q4_ple_pinned_bytes(*ple_host, false) : 0,
               ple_ssd = ple_host ? loader::q4_ple_pinned_bytes(*ple_host, true) : 0;
  // the --max-len search counts the table as `ram` pins it (auto keeps ram's plan; ssd its own); host_line decides auto
  size_t ple = a.ple_table == DecodeArgs::PleTable::Ssd ? ple_ssd : ple_ram;
  Settled s;
  // what the experts, the context and the pool are planned on: the cards less the prompt pass's slabs while settle
  // keeps them resident (s.slabs_held), else `dev`; the slabs and the final fit are placed on `dev`
  std::array<size_t, model::kQ4TpCards> plan_dev = dev;
  const auto hold_slabs = [&](const std::vector<rq::DevicePlan>& pl, const model::Q4Placement& placement) {
    s.slabs_held = rq::resident_slab_bytes(s.desc, placement, pl);
    for (size_t i = 0; i < dev.size(); ++i) plan_dev[i] = dev[i] - std::min(dev[i], s.slabs_held[i]);
  };
  const auto drop_slabs = [&] {
    s.slabs_held = {};
    plan_dev = dev;
  };
  const auto slabs_line = [&](bool kept, uint32_t len) {
    if (kept)
      std::print(stderr, "prefill: the mixer and hyper-connection slabs stay resident ({:.3f} GB on card 0{}): at "
                 "context {:d} every routed expert stays on the cards beside them, and the rest is planned on what they "
                 "leave\n", s.slabs_held[0] / 1e9,
                 s.slabs_held[1] ? std::format(", {:.3f} on card 1", s.slabs_held[1] / 1e9) : std::string(), len);
    else
      std::print(stderr, "prefill: the mixer and hyper-connection slabs are dequantised every prompt call where the "
                 "plan leaves no room for them: resident, at context {:d} they would move routed experts off the cards\n",
                 len);
  };
  // `note`: what the experts' figure leaves out (the --layers path: a B70_Q4_RESIDENT tier is the loader's); `embed`:
  // the embedding table's bytes (host RAM in every placement).
  const auto host_line = [&](size_t mirror, const char* note = "", size_t embed = 0) {
    std::string why;
    if (!ple_host) {   // no n-gram table to place
      s.ple_ssd = false;
    } else if (a.ple_table == DecodeArgs::PleTable::Auto) {   // ram when host memory holds the table, else its rows off the SSD
      std::string dev;
      const bool rot = loader::q4_ple_rotational(ple_host->q_path(0), &dev);
      if (loader::q4_host_fits(ple_ram + mirror + embed + a.prefix_bytes, avail)) {
        why = " (--n-gram-location auto -> ram: host memory holds the table)";
      } else if (rot) {
        throw std::runtime_error(std::format(
            "the n-gram table ({:.3f} GB) + experts {:.3f} GB + the prefix cache {:.3f} GB do not fit MemAvailable {:.3f} GB "
            "less {} GiB, and --n-gram-location ssd cannot read the table from {} ({}, a rotational disk): copy the model to "
            "an SSD, or free host memory", ple_ram / 1e9, mirror / 1e9, a.prefix_bytes / 1e9, avail / 1e9,
            loader::q4_host_margin_bytes(avail) >> 30, ple_host->dir, dev));
      } else {
        s.ple_ssd = true;
        ple = ple_ssd;
        why = " (--n-gram-location auto -> ssd: host memory does not hold the table; its rows are read from the drive)";
      }
    } else {
      s.ple_ssd = a.ple_table == DecodeArgs::PleTable::Ssd;
    }
    loader::check_q4_host_fit(ple, mirror + embed, a.prefix_bytes, avail);
    std::print(stderr, "host: pinned {:.3f} GB (the n-gram table {:.3f}{} + experts {:.3f}{}{} + the prefix cache {:.3f}) of "
               "MemAvailable {:.3f} GB, {} GiB kept{}\n", (ple + mirror + embed + a.prefix_bytes) / 1e9, ple / 1e9,
               s.ple_ssd ? ": its scales and the row cache, the rows on the drive" : "", mirror / 1e9, note,
               embed ? std::format(" + the embedding {:.3f}", embed / 1e9) : std::string(), a.prefix_bytes / 1e9,
               avail / 1e9, loader::q4_host_margin_bytes(avail) >> 30, why);
  };
  // The startup chart: one VRAM block per card from the plan, then the host memory pinned (zero parts left out).
  const auto bars = [&](const std::vector<rq::DevicePlan>& pl, size_t experts) {
    for (const rq::DevicePlan& dp : pl) {
      const runtime::VramCard c{runtime::vram_parts(dp, dp.mtp ? "MTP head" : "decode state", "drafter"),
                                a.reserve + (dp.device == 0 ? a.vision_bytes : 0), card_bytes[dp.device]};
      std::print(stderr, "{}", runtime::vram_block(c, dp.device, uint32_t(pl.size()), runtime::vram_utf8()));
    }
    std::print(stderr, "{}", runtime::vram_host_line({{"experts", experts}, {"n-gram table", ple},
                                                      {"embedding", loader::q4_embed_bytes(s.desc)}}));
  };
  const auto mixer_slabs = [&](std::vector<rq::DevicePlan>& pl, const model::Q4Placement& placement) {
    s.mixer_slab_bytes = rq::reserve_mixer_slabs(s.desc, placement, pl, dev, a.reserve);
    for (const rq::DevicePlan& dp : pl)
      if (s.mixer_slab_bytes[dp.device])
        std::print(stderr, "card {:d}: resident {} mixer slabs {:.3f} GB at context {:d}\n",
                   dp.device, s.desc.pf_int8 ? "int8" : "bf16", s.mixer_slab_bytes[dp.device] / 1e9, s.max_len);
    s.hc_slab_bytes = rq::reserve_hc_slabs(s.desc, placement, pl, dev, a.reserve);
    for (const rq::DevicePlan& dp : pl)
      if (const size_t bytes = s.hc_slab_bytes[dp.device]) {
        const size_t bf16 = rq::hc_slab_plan(s.desc, dp.first, dp.end, false).bytes;
        std::print(stderr, "card {:d}: resident {} hyper-connection slabs {:.3f} GB at context {:d}\n",
                   dp.device, bytes > bf16 ? "bf16 and int8" : "bf16", bytes / 1e9, s.max_len);
      }
  };
  // Several requests beside an expert cache: the segments the KV page pool may borrow from it (rq::elastic_plan: down
  // to the cache's floor, no more than every request at the cap needs), fewer while host memory would not hold the
  // experts the smaller tier leaves there (`host(b)`: the pinned bytes at budget b); returns the budget less them.
  const auto elastic = [&](const rq::ExpertBudget& b0, const rq::PoolSeg& seg, const auto& host) {
    if (seg.pages == 0) return b0;
    const uint32_t base = rq::pool_pages(s.desc, s.max_len), all = s.desc.seqs * runtime::kv_pages(s.max_len);
    const uint32_t want = all > base ? all - base : 0;
    const rq::ElasticPlan ep = rq::elastic_plan(b0, seg.bytes, (want + seg.pages - 1) / seg.pages);
    uint32_t lo = 0, hi = ep.segments;   // the most that host memory holds (it holds fewer no worse)
    while (lo < hi) {
      const uint32_t mid = (lo + hi + 1) / 2;
      if (loader::q4_host_fits(host(rq::with_elastic(b0, seg.bytes, mid)), avail)) lo = mid;
      else hi = mid - 1;
    }
    s.desc.pool_borrow = lo;
    std::print(stderr, "kv pool: {:d} pages of {:d} positions, growing into the expert cache by up to {:d} segments of "
               "{:d} pages ({:.3f} GB a segment on card 0{}) to {:d} pages when no idle session is left to evict; the "
               "cache keeps {:.3f} GB{}{}\n", base, runtime::kKvPage, lo, seg.pages, seg.bytes[0] / 1e9,
               b0.devices > 1 ? std::format(", {:.3f} on card 1", seg.bytes[1] / 1e9) : std::string(),
               rq::pool_ceiling(s.desc, s.max_len), ep.floor[0] / 1e9,
               b0.devices > 1 ? std::format(" / {:.3f}", ep.floor[1] / 1e9) : std::string(),
               lo < ep.segments ? std::format(" (host memory holds the experts of {:d} of the {:d} the cache allows)",
                                              lo, ep.segments) : std::string());
    return lo ? rq::with_elastic(b0, seg.bytes, lo) : b0;
  };
  if (a.pipe.tp()) {   // every layer's half on each card, the embedding in host RAM (both cards read it)
    s.desc = a.layers ? rq::truncated(full, a.layers) : full;
    const model::Qwen4ExpDesc& d = s.desc;
    const bool whole = d.layers == full.layers;
    s.placement = model::Q4Placement::tp2(d, model::Q4TpEnds::Split);
    const char* forced = std::getenv("B70_Q4_RESIDENT");
    // several requests beside the expert cache: the pool's pages in whole segments, so it can grow into the cache
    const rq::PoolSeg seg = whole && !forced && rq::pooled(d) ? rq::pool_seg(d, true, hd) : rq::PoolSeg{};
    s.desc.pool_seg = seg.pages;
    const model::Qwen4ExpDesc card = model::q4_tp_card(d, 0);
    std::string prof_path;
    const std::vector<uint32_t> prof = whole ? loader::load_q4_profile(snapshot, full, &prof_path) : std::vector<uint32_t>{};
    const auto budget = [&](uint32_t len, uint32_t rows = rq::kPfC) {
      return rq::tp_expert_budget(d, s.placement, len, int8, hd, pf, plan_dev, a.reserve, rows, df, dff);
    };
    const auto tier = [&](const rq::ExpertBudget& b, uint32_t r) {
      return rq::tp_fill_tier(d, b, r, prof.empty() ? nullptr : &prof, forced ? forced : "");
    };
    const uint32_t pref = pf && widest >= rq::kPfCWide ? rq::kPfCWide : rq::kPfC;   // the chunk the plan prefers
    // the slabs resident at `len` (settle's rule): with them off the cards every routed expert half still fits both
    // cards at len beside the scratch of the chunk the plan prefers (rq::all_resident)
    const auto slabs_kept = [&](uint32_t len) {
      if (!pf || !whole || forced) return false;
      hold_slabs(rq::tp_plan(d, s.placement, len, int8, hd, false, pf, rq::kPfC, df, dff), s.placement);
      bool kept = false;
      try {
        kept = rq::all_resident(d, budget(len, pref), true);
      } catch (const std::exception&) {   // the plan does not fit with them
      }
      if (!kept) drop_slabs();
      slabs_line(kept, len);
      return kept;
    };
    if (!a.max_len.is_auto) {
      s.max_len = a.max_len.value;
      slabs_kept(s.max_len);
    } else if (whole) {   // the whole model's rule: the longest whose projected decode stays within 1 % of 65536's
      const rq::ExpertBudget b0 = budget(kWholeMinLen);
      const double t0 = tier_decode_ms(b0, tier(b0, 0), prof);
      slabs_kept(kWholeMinLen);   // the walk below then plans on what they leave, against t0 without them
      s.max_len = kWholeMinLen;
      std::string tried;
      // and, when every routed expert fits the cards at 65536, no longer than keeps them all there while decoding at
      // the chunk the plan prefers, or 65536 where only the narrow chunk does (rq::auto_resident_len)
      const uint32_t resident = forced ? 0 : rq::auto_resident_len(d, kWholeMinLen, cap, pref, budget, true);
      for (uint32_t len = kWholeMinLen; len <= cap; len *= 2) {
        if (resident && len > resident) {
          tried += std::format("{}{:d}: experts off the cards", tried.empty() ? "" : ", ", len);
          break;
        }
        const rq::ExpertBudget b = budget(len);
        if (b.cache[0] == 0 || b.cache[1] == 0) break;
        const rq::ExpertTier ta = tier(b, 0), tb = tier(b, 1);
        if (!loader::q4_host_fits(ple + ta.host_bytes(card) + tb.host_bytes(card) + loader::q4_embed_bytes(d) +
                                  a.prefix_bytes, avail)) {
          tried += std::format("{}{:d}: host memory", tried.empty() ? "" : ", ", len);
          break;
        }
        const double ms = tier_decode_ms(b, ta, prof);
        tried += std::format("{}{:d}: {:.2f} ms", tried.empty() ? "" : ", ", len, ms);
        if (ms > kWholeAutoSlack * t0) break;
        s.max_len = len;
      }
      std::print(stderr, "max_len: auto -> {:d} (the longest whose projected decode stays within 1% of {:d}'s, never below "
                 "it; derived ms a token: {})\n", s.max_len, kWholeMinLen, tried.c_str());
    } else {
      s.max_len = runtime::kMinAutoMaxLen;
      std::print(stderr, "max_len: auto -> {:d} (--layers N under --parallel tp)\n", s.max_len);
    }
    if (pf && (whole || forced) && widest >= rq::kPfCWide) {   // the wide chunk when decode keeps its residents
      // (pf_chunk_choice) and host memory
      // holds the experts it moves off the cards (kPfCMax where every expert stays resident, kPfCLong, else kPfCWide)
      const rq::PfChunkChoice c = rq::tp_chunk_choice(
          d, s.max_len, [&](uint32_t rows) { return budget(s.max_len, rows); },
          [&](const rq::ExpertBudget& bw) {
            return loader::q4_host_fits(ple + tier(bw, 0).host_bytes(card) + tier(bw, 1).host_bytes(card) +
                                        loader::q4_embed_bytes(d) + a.prefix_bytes, avail);
          },
          prof.empty() ? nullptr : &prof, widest,
          [&](uint32_t rows) {   // the resident mixer and hyper-connection slabs the plan at `rows` keeps
            std::vector<rq::DevicePlan> pl = rq::tp_plan(d, s.placement, s.max_len, int8, hd, false, pf, rows, df, dff);
            size_t bytes = 0;
            for (const size_t b : rq::reserve_mixer_slabs(d, s.placement, pl, dev, a.reserve)) bytes += b;
            for (const size_t b : rq::reserve_hc_slabs(d, s.placement, pl, dev, a.reserve)) bytes += b;
            return bytes;
          });
      s.pf_rows = c.rows;
      print_pf_rows(c);
    } else if (pf && widest >= rq::kPfCWide &&
               rq::fits(rq::tp_plan(d, s.placement, s.max_len, int8, hd, false, pf, rq::kPfCWide, df, dff), dev,
                              a.reserve)) {
      s.pf_rows = rq::kPfCWide;   // every expert resident either way: the wide chunk when its plan fits
    }
    if (a.pp_chunk != 0) s.pf_rows = asked_pf_rows(a.pp_chunk, widest);
    const rq::ExpertBudget b = elastic(budget(s.max_len, s.pf_rows), seg, [&](const rq::ExpertBudget& be) {
      return ple + tier(be, 0).host_bytes(card) + tier(be, 1).host_bytes(card) + loader::q4_embed_bytes(d) +
             a.prefix_bytes;
    });
    if (whole || forced) {
      s.tier = tier(b, 0);
      s.tier1 = tier(b, 1);
    }
    // the int8 export's experts: every one resident at decode (the CPU route computes int4 only; a test placement may
    // still force some into host memory, read through the table)
    if (s.tier && !forced && d.forms.int8() && !(s.tier->all() && s.tier1->all()))
      throw std::runtime_error(std::format(
          "max_len {:d}: not every int8 routed expert half fits the cards beside the rest of the plan (resident f "
          "{:.4f} / {:.4f}), and int8 experts stay in VRAM at decode - use a shorter --max-len or --max-len auto",
          s.max_len, rq::tp_card_f(b, 0), rq::tp_card_f(b, 1)));
    std::vector<rq::DevicePlan> pl = rq::tp_plan(d, s.placement, s.max_len, int8, hd, false, pf, s.pf_rows, df, dff);
    for (rq::DevicePlan& dp : pl) dp.kv += b.elastic[dp.device];   // the pool's segments, in the expert cache at rest
    if (s.tier) {   // each card's plan with its tier must fit what the tower leaves: an explicit --max-len or more
                    // requests can leave a card no expert cache, and the budget then clamps it to 0
      std::vector<rq::DevicePlan> fit = pl;
      for (uint32_t r = 0; r < model::kQ4TpCards; ++r) {
        std::vector<rq::DevicePlan> c{pl[r]};
        rq::apply_tier(c, model::q4_tp_card(d, r), r == 0 ? *s.tier : *s.tier1);
        fit[r] = c[0];
      }
      require_fits(fit);
    }
    mixer_slabs(pl, s.placement);
    if (!s.tier) require_fits(pl);   // every expert resident: the whole plan must fit
    const size_t mirror = s.tier ? s.tier->host_bytes(card) + s.tier1->host_bytes(card) : 0;
    std::print(stderr, "layers: {} {:d}, each card half of every layer (--parallel tp); max_len {:d}\n",
               whole ? "all" : "the first", d.layers, s.max_len);
    if (s.tier)
      std::print(stderr, "experts: {}{}; resident a card: f {:.4f} / {:.4f} (cache {:.3f} / {:.3f} GB)\n",
                 s.tier->source.c_str(), prof.empty() ? "" : (" (" + prof_path + ")").c_str(), rq::tp_card_f(b, 0),
                 rq::tp_card_f(b, 1), b.cache[0] / 1e9, b.cache[1] / 1e9);
    host_line(mirror, "", loader::q4_embed_bytes(d));
    for (const rq::DevicePlan& dp : pl)
      std::print(stderr, "card {:d}: weights {:.3f} GB with every expert half resident, kv {:.3f}, state + scratch + crossings "
                 "{:.3f}, prefill {:.3f}\n", dp.device, dp.weights / 1e9, dp.kv / 1e9, dp.decode_state / 1e9,
                 (dp.prefill_scratch + (s.tier ? 2 * b.ring[dp.device] : 0)) / 1e9);
    return s;
  }
  if (a.layers == 0 && !a.layers_auto) {   // the whole model
    const char* forced = std::getenv("B70_Q4_RESIDENT");
    s.desc = full;
    const model::Qwen4ExpDesc& d = s.desc;
    // several requests beside the expert cache: the pool's pages in whole segments, so it can grow into the cache
    const rq::PoolSeg seg = !forced && rq::pooled(d) ? rq::pool_seg(d, false, hd) : rq::PoolSeg{};
    s.desc.pool_seg = seg.pages;
    std::string prof_path;
    const std::vector<uint32_t> prof = loader::load_q4_profile(snapshot, full, &prof_path);
    const auto place = [&](uint32_t) { return model::Q4Placement::one(d); };
    const auto tier_at = [&](uint32_t len, rq::ExpertBudget* out = nullptr, uint32_t rows = rq::kPfC) {
      const rq::ExpertBudget b = rq::expert_budget(d, place(len), len, int8, hd, pf, plan_dev, a.reserve, rows, df, dff);
      if (out) *out = b;
      return rq::fill_tier(d, b, prof.empty() ? nullptr : &prof, forced ? forced : "");
    };
    const bool cpu = a.host_experts != runtime::qwen4exp::CpuExperts::Mode::Off;   // the CPU takes a share of the misses
    const uint32_t pref = pf && widest >= rq::kPfCWide ? rq::kPfCWide : rq::kPfC;   // the chunk the plan prefers
    const auto resident_at = [&](uint32_t len, uint32_t rows) {
      return rq::expert_budget(d, place(len), len, int8, hd, pf, plan_dev, a.reserve, rows, df, dff);
    };
    // the slabs resident at `len` (settle's rule): with them off the card every routed expert still fits it at len
    // beside the scratch of the chunk the plan prefers (rq::all_resident)
    const auto slabs_kept = [&](uint32_t len) {
      if (!pf || forced) return false;
      hold_slabs(rq::plan(d, place(len), len, int8, hd, false, pf, rq::kPfC, df, dff), place(len));
      bool kept = false;
      try {
        kept = rq::all_resident(d, resident_at(len, pref), false);
      } catch (const std::exception&) {   // the plan does not fit with them
      }
      if (!kept) drop_slabs();
      slabs_line(kept, len);
      return kept;
    };
    if (a.max_len.is_auto) {
      rq::ExpertBudget b;
      const double t0 = tier_decode_ms(b, tier_at(kWholeMinLen, &b), prof, cpu);
      slabs_kept(kWholeMinLen);   // the walk below then plans on what they leave, against t0 without them
      s.max_len = kWholeMinLen;
      std::string tried;
      // and, when every routed expert fits the cards at 65536, no longer than keeps them all there while decoding at
      // the chunk the plan prefers, or 65536 where only the narrow chunk does (rq::auto_resident_len)
      const uint32_t resident = forced ? 0 : rq::auto_resident_len(d, kWholeMinLen, cap, pref, resident_at, false);
      for (uint32_t len = kWholeMinLen; len <= cap; len *= 2) {
        if (resident && len > resident) {
          tried += std::format("{}{:d}: experts off the cards", tried.empty() ? "" : ", ", len);
          break;
        }
        const rq::ExpertTier t = tier_at(len, &b);
        std::vector<rq::DevicePlan> pl = rq::plan(d, place(len), len, int8, hd, false, pf, rq::kPfC, df, dff);
        rq::apply_tier(pl, d, t);
        if (!rq::fits(pl, plan_dev, a.reserve)) break;
        if (!loader::q4_host_fits(ple + t.host_bytes(d) + loader::q4_embed_bytes(d) + a.prefix_bytes, avail)) {
          tried += std::format("{}{:d}: host memory", tried.empty() ? "" : ", ", len);
          break;
        }
        const double ms = tier_decode_ms(b, t, prof, cpu);
        tried += std::format("{}{:d}: {:.2f} ms", tried.empty() ? "" : ", ", len, ms);
        if (ms > kWholeAutoSlack * t0) break;
        s.max_len = len;
      }
      std::print(stderr, "max_len: auto -> {:d} (the longest whose projected decode stays within 1% of {:d}'s, never below "
                 "it; derived ms a token: {})\n", s.max_len, kWholeMinLen, tried.c_str());
    } else {
      s.max_len = a.max_len.value;
      slabs_kept(s.max_len);
    }
    s.placement = place(s.max_len);
    std::print(stderr, "layers: all {:d} (the routed experts that do not fit the card in pinned host memory); max_len {:d}\n",
               d.layers, s.max_len);
    // the 4096-row chunk when decode keeps its residents (pf_chunk_choice)
    if (pf && widest >= rq::kPfCWide) {
      const auto at = [&](uint32_t rows) {
        return rq::expert_budget(d, s.placement, s.max_len, int8, hd, pf, plan_dev, a.reserve, rows, df, dff);
      };
      // the int8 pass's 8192-row scratch for long prompts, when it leaves the resident slabs; the bf16 pass keeps 4096
      const auto slabs = [&](uint32_t rows) {
        std::vector<rq::DevicePlan> pl = rq::plan(d, s.placement, s.max_len, int8, hd, false, pf, rows, df, dff);
        rq::apply_tier(pl, d, tier_at(s.max_len, nullptr, rows));
        size_t bytes = 0;
        for (const size_t b : rq::reserve_mixer_slabs(d, s.placement, pl, dev, a.reserve)) bytes += b;
        for (const size_t b : rq::reserve_hc_slabs(d, s.placement, pl, dev, a.reserve)) bytes += b;
        return bytes;
      };
      const rq::PfChunkChoice c = rq::one_card_chunk_choice(d, at, prof.empty() ? nullptr : &prof,
                                                            a.host_experts != runtime::qwen4exp::CpuExperts::Mode::Off, widest,
                                                            a.pf_int8(), slabs);
      s.pf_rows = c.rows;
      print_pf_rows(c);
    }
    if (a.pp_chunk != 0) s.pf_rows = asked_pf_rows(a.pp_chunk, widest);
    const rq::ExpertBudget b0 =
        rq::expert_budget(d, s.placement, s.max_len, int8, hd, pf, plan_dev, a.reserve, s.pf_rows, df, dff);
    const rq::ExpertBudget b = elastic(b0, seg, [&](const rq::ExpertBudget& be) {
      return ple + rq::fill_tier(d, be, prof.empty() ? nullptr : &prof, "").host_bytes(d) + loader::q4_embed_bytes(d) +
             a.prefix_bytes;
    });
    s.tier = rq::fill_tier(d, b, prof.empty() ? nullptr : &prof, forced ? forced : "");
    if (kv_bound && !forced && s.tier->host_bytes(d) != 0)
      throw kv_refusal(std::format("{:.3f} GB of routed experts would move to host memory", s.tier->host_bytes(d) / 1e9));
    std::print(stderr, "experts: {}{}\n", s.tier->source.c_str(),
               prof.empty() ? "" : (" (" + prof_path + ")").c_str());
    std::vector<rq::DevicePlan> pl = rq::plan(d, s.placement, s.max_len, int8, hd, false, pf, s.pf_rows, df, dff);
    pl[0].kv += b.elastic[0];   // the pool's segments, in the expert cache at rest
    rq::apply_tier(pl, d, *s.tier);
    mixer_slabs(pl, s.placement);
    require_fits(pl);
    host_line(s.tier->host_bytes(d), "", loader::q4_embed_bytes(d));
    std::print(stderr, "{}\n", rq::describe(pl, s.placement, s.max_len, dev, a.reserve).c_str());
    bars(pl, s.tier->host_bytes(d));
    return s;
  }
  uint32_t layers = a.layers;
  if (a.layers_auto) {
    const uint32_t len = a.max_len.is_auto ? runtime::kMinAutoMaxLen : a.max_len.value;
    layers = rq::layers_that_fit(full, len, int8, hd, dev[0], a.reserve, pf);
    if (layers == 0)
      throw std::runtime_error("--layers auto: not even " + std::to_string(rq::min_layers(full)) + " layers fit " +
                               std::to_string(devs) + " card(s) at max_len " + std::to_string(len));
    std::print(stderr, "layers: auto -> {:d} of {:d} (the largest N whose truncated model fits {:d} card(s) at max_len {:d} "
               "with a {:.3f} GB reserve)\n", layers, full.layers, devs, len, a.reserve / 1e9);
  }
  s.desc = rq::truncated(full, layers);
  const model::Qwen4ExpDesc& d = s.desc;
  const model::Q4Placement p = model::Q4Placement::one(d);
  uint32_t len = a.max_len.value;
  if (a.max_len.is_auto) {
    len = rq::max_len_that_fits(d, p, int8, hd, dev, a.reserve, cap, pf);
    if (len == 0)
      throw std::runtime_error("--max-len auto: not even " + std::to_string(runtime::kMinAutoMaxLen) + " positions fit - " +
                               rq::describe(rq::plan(d, p, runtime::kMinAutoMaxLen, int8, hd, false, pf), p,
                                            runtime::kMinAutoMaxLen, dev, a.reserve));
    std::print(stderr, "max_len: auto -> {:d} (the largest multiple of {:d} that fits every card with a {:.3f} GB "
               "reserve; trained context {:d})\n", len, runtime::kMaxLenQuantum, a.reserve / 1e9, cap);
  } else {
    std::print(stderr, "max_len: {:d} (--max-len)\n", len);
  }
  // every expert resident (B70_Q4_RESIDENT aside): the 4096-row chunk when its plan fits
  if (pf && widest >= rq::kPfCWide && rq::fits(rq::plan(d, p, len, int8, hd, false, pf, rq::kPfCWide), dev, a.reserve))
    s.pf_rows = rq::kPfCWide;
  if (a.pp_chunk != 0) s.pf_rows = asked_pf_rows(a.pp_chunk, widest);
  std::vector<rq::DevicePlan> pl = rq::plan(d, p, len, int8, hd, false, pf, s.pf_rows);
  s.max_len = len;
  mixer_slabs(pl, p);
  require_fits(pl);
  const char* forced_l = std::getenv("B70_Q4_RESIDENT");
  host_line(0, forced_l && *forced_l ? " (B70_Q4_RESIDENT's mirrors are checked at load)" : "", loader::q4_embed_bytes(d));
  std::print(stderr, "{}\n", rq::describe(pl, p, len, dev, a.reserve).c_str());
  bars(pl, 0);
  s.placement = p;
  return s;
}

// after the timed steps (--bench) or the printed ids (--ids), up to kMissSamples more one at a
// time (`room` positions left), each step's routed experts read from host memory counted (`misses`: per card under
// tp, `cards` of them) - "misses a token". Off the timed path.
inline constexpr uint32_t kMissSamples = 16;
template <class Step, class Misses>
void print_misses(uint32_t room, Step step, Misses misses, uint32_t cards) {
  const uint32_t n = std::min(kMissSamples, room);
  std::array<uint64_t, 2> sum{};
  for (uint32_t i = 0; i < n; ++i) {
    step();
    const std::array<uint32_t, 2> m = misses();
    sum[0] += m[0];
    sum[1] += m[1];
  }
  if (n == 0) return;
  if (cards == 1)
    std::print(stderr, "misses: {:.2f} routed experts a token read from host memory ({:d} sampled steps after the timed "
               "ones)\n", double(sum[0]) / n, n);
  else
    std::print(stderr, "misses: {:.2f} / {:.2f} routed expert halves a token read from host memory, card 0 / card 1 "
               "({:d} sampled steps after the timed ones)\n", double(sum[0]) / n, double(sum[1]) / n, n);
}

// The first steps' times after the prompt (--bench, one stderr line): the steps the copy into the idle prefill scratch
// runs beside (Q4LendState), each the time from the previous id (the first from generate's start).
struct FirstSteps {
  std::array<double, 16> ms{};
  uint32_t n = 0;
  std::chrono::steady_clock::time_point last = std::chrono::steady_clock::now();
  void tick() {
    const auto now = std::chrono::steady_clock::now();
    if (n < ms.size()) ms[n++] = std::chrono::duration<double, std::milli>(now - last).count();
    last = now;
  }
  void print() const {
    std::string s;
    for (uint32_t i = 0; i < n; ++i) s += std::format(" {:.2f}", ms[i]);
    std::print(stderr, "first steps (ms):{}\n", s);
  }
};

// --n-gram-location ssd: the reader's counters and the check of every step's ids (the host's, which it read, against the
// card's ids_out); a step whose ids differ fails the run.
template <class Engine>
void ple_report(const Engine& eng) {
  if (!eng.model().ple_reader) return;
  const auto [checked, bad] = eng.ple_id_checks();
  std::print(stderr, "{}; n-gram ids: the host's equal the card's at {:d} of {:d} steps\n", eng.model().ple_reader->line(),
             checked - bad, checked);
  if (bad) throw std::runtime_error("--n-gram-location ssd: " + std::to_string(bad) +
                                    " steps read other n-gram table rows than the card's ids");
}

// "a,b,c" -> {a, b, c}.
inline std::vector<std::string> split_list(const std::string& s) {
  std::vector<std::string> out;
  for (size_t at = 0;;) {
    const size_t comma = s.find(',', at);
    out.push_back(s.substr(at, comma - at));
    if (comma == std::string::npos) return out;
    at = comma + 1;
  }
}

// --dump-taps (cli/tap_dump.h's file, one a --ids file, the engine reset between them): the prompt up to its last
// 2048 ids by the prompt pass, then one decode replay a position for the rest of the prompt and --n greedy ids. Per
// replay the DFlash 2 drafter's debug taps: Qwen4-35B-A3B reads the next layer's attention input; Flash-Next
// takes the mean of H's four streams after the tap layer (fp32 sum, one bf16 rounding). Also keep the head's
// top 64 and log-sum-exp on the prompt's last row and every generated row.
inline int dump_taps(runtime::qwen4exp::Qwen4ExpEngine& eng, const DecodeArgs& a, uint32_t chunk) {
  const model::Qwen4ExpDesc& d = eng.model().desc;
  const bool at_read = d.model_type == "qwen4_moe";
  const auto& layers = at_read ? model::kQwen4MoeDflashTaps : model::kFlashNextDflashTaps;
  const std::vector<std::string> ins = split_list(a.ids_path), outs = split_list(a.dump_taps);
  std::vector<float> logits(d.vocab);
  for (size_t s = 0; s < ins.size(); ++s) {
    const auto t0 = std::chrono::steady_clock::now();
    const std::vector<uint32_t> prompt = read_ids(ins[s], d.vocab, model::q4_model_name(d));
    const auto np = uint32_t(prompt.size());
    TapDump dump(np, a.n, d.hidden, d.vocab_used, layers);
    dump.ids.assign(prompt.begin(), prompt.end());
    eng.reset();
    if (dump.tap_from) eng.prefill(std::vector<uint32_t>(prompt.begin(), prompt.begin() + dump.tap_from), chunk);
    uint32_t next = 0;
    for (uint32_t row = 0; row < dump.rows; ++row) {
      const uint32_t p = dump.tap_from + row;
      const uint32_t id = p < np ? prompt[p] : next;
      if (p >= np) dump.ids.push_back(int32_t(id));
      eng.ingest({id});
      if (at_read) {
        const auto taps = eng.read_debug_dflash();
        for (size_t t = 0; t < layers.size(); ++t)
          std::copy_n(taps.data() + t * d.hidden, d.hidden, dump.taps[t].data() + size_t(row) * d.hidden);
      } else {
        const std::vector<uint16_t> H = eng.read_debug_H();
        for (size_t t = 0; t < layers.size(); ++t) {
          const uint16_t* h = H.data() + size_t(layers[t]) * d.hc_n();
          uint16_t* out = dump.taps[t].data() + size_t(row) * d.hidden;
          for (uint32_t c = 0; c < d.hidden; ++c) {
            float sum = 0.f;
            for (uint32_t k = 0; k < d.hc; ++k) sum += common::bf16_to_f32(h[size_t(k) * d.hidden + c]);
            out[c] = common::f32_to_bf16(sum / float(d.hc));
          }
        }
      }
      next = eng.pending();
      if (p + 1 >= np) {
        eng.read_logits_into(logits.data());
        dump.head(row, logits.data());
        dump.greedy[row] = int32_t(next);
      }
    }
    dump.snapshot = a.path;
    dump.kv = a.kv_name();
    dump.write(outs[s]);
    std::print(stderr, "{} tap dump {}: {:d} prompt ids (taps from {:d}), {:d} generated, {:.0f} s\n",
               model_name(a.path), outs[s], np, dump.tap_from, a.n,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
  }
  return 0;
}

// The loader prints its report to stdout (its convention); `Redirect` is the caller's StdoutToStderr so the report
// joins the diagnostics on stderr.
template <class Redirect>
int run_decode_tp(const DecodeArgs& a, const model::Qwen4ExpDesc& full, bool gated);

template <class Redirect>
int run_decode(DecodeArgs a) {
  check_args(a);   // before any tensor is read
  const model::Qwen4ExpDesc full = checkpoint_desc(a.path, a.kv8, a.pf_int8(), a.kv4);
  check_checkpoint_args(a, full);
  bool gated = false;
  const bool flash_next = is_flash_next(a.path);
  if (!a.parallel_given) {
    const std::string one_card = one_card_only(a);
    std::string no_peer;
    if (flash_next || one_card.empty()) {
      const Hardware hw = hardware_gate(Parallel::Auto);
      a.cards = hw.cards;
      no_peer = hw.no_peer;
      gated = true;
    }
    if (flash_next && a.cards < 2)
      throw std::runtime_error(std::string(kFlashNextTwoCards) + " (" + (no_peer.empty() ? "one card visible" : no_peer) + ")");
    a.pipe.mode = resolve_parallel(Parallel::Auto, parallel_model(a.path), a.cards, 1, no_peer, one_card);
  }
  if (full.forms.int8() && !a.pipe.tp())   // (the loader's refusal, before any device)
    throw std::runtime_error(std::format("{}: the int8 (W8A16) export's weights are {:.1f} GB, more than one 32 GB card "
                                         "holds - run it on two cards (--parallel tp) or four (--parallel replica-tp)",
                                         model::q4_model_name(full),
                                         loader::q4_device_weight_bytes(full, model::Q4Placement::one(full), 0, true,
                                                                        false) / 1e9));
  if (full.forms.any_int3() && !a.pipe.tp())
    throw std::runtime_error(model::q4_model_name(full) + "'s routed experts are int3: they run under --parallel tp only "
                             "(the int3 export does not fit one 32 GB card with every expert resident, and the CPU "
                             "route computes int4 experts only)");
  if (a.pipe.tp()) return run_decode_tp<Redirect>(a, full, gated);
  std::vector<uint32_t> ids, first;   // first: --ids beside --bench, run before the bench (cli/ids_before_bench.h)
  if (!a.dump_taps.empty()) {   // the longest prompt for the checks below
    if (full.model_type != "qwen4_moe" && full.model_type != "qwen4_exp")
      throw std::runtime_error("--dump-taps needs a Qwen4-35B-A3B or Qwen3.8-Flash-Next checkpoint");
    const auto& layers = full.model_type == "qwen4_moe" ? model::kQwen4MoeDflashTaps : model::kFlashNextDflashTaps;
    // Qwen4-35B-A3B reads a tap at the next layer's attention input, so it needs one layer more than the last tap
    if (a.layers_auto || (a.layers && a.layers <= layers.back() + (full.model_type == "qwen4_moe")))
      throw std::runtime_error("--dump-taps needs all the drafter's tap layers; drop --layers");
    a.reserve += runtime::qwen4exp::tap_bytes(full);
    if (split_list(a.ids_path).size() != split_list(a.dump_taps).size())
      throw std::runtime_error("--dump-taps names one output file a --ids file");
    for (const std::string& in : split_list(a.ids_path))
      if (std::vector<uint32_t> v = read_ids(in, full.vocab, model::q4_model_name(full)); v.size() > ids.size())
        ids = std::move(v);
  } else if (!a.bench) {
    ids = read_ids(a.ids_path, full.vocab, model::q4_model_name(full));
  } else {
    ids = cli::bench_ids(a.depth, kQwen4ExpBenchPrompt, full.vocab);
    if (!a.ids_path.empty()) first = read_ids(a.ids_path, full.vocab, model::q4_model_name(full));
  }
  const uint32_t after = a.bench ? a.tg : a.n;
  const size_t need = std::max(ids.size() + after, first.size() + a.n);
  if (!a.max_len.is_auto && need > a.max_len.value)
    throw std::runtime_error("the prompt / --depth plus " + std::to_string(after) + " generated ids exceeds --max-len " +
                             std::to_string(a.max_len.value));
  std::optional<loader::Q4PleHost> ple;   // the n-gram table's files (a model with a PLE layer)
  if (full.has_ple()) ple.emplace(loader::q4_ple_dir(loader::resolve_snapshot(a.path)));
  if (!gated) a.cards = hardware_gate(a.pipe.mode).cards;
  std::unique_ptr<l0::Context> c0 = std::make_unique<l0::Context>(cli::active_pair[0]);
  std::vector<l0::Context*> ctx = {c0.get()};
  std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c0->memory_bytes()};
  const Settled s = settle(full, a, dev, a.path, ple ? &*ple : nullptr);
  if (need > s.max_len)
    throw std::runtime_error("the prompt / --depth plus " + std::to_string(after) + " generated ids exceeds max_len " +
                             std::to_string(s.max_len));
  loader::Q4LoadedModel model = [&] {
    Redirect redirect;
    return loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head,
                                 s.desc.layers == full.layers ? 0 : s.desc.layers, false, s.tier ? &*s.tier : nullptr,
                                 nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache, nullptr, a.kv4);
  }();
  model.mixer_slab_bytes = s.mixer_slab_bytes;
  model.hc_slab_bytes = s.hc_slab_bytes;
  model.desc.seqs = s.desc.seqs;   // --max-num-seqs: the requests' state the plan counted
  model.desc.pool_seg = s.desc.pool_seg;   // the pool's growth into the expert cache the plan made room for
  model.desc.pool_borrow = s.desc.pool_borrow;
  if (model.desc.layers < model.checkpoint_layers)
    std::print(stderr, "layers: {:d} of the checkpoint's {:d} (--layers: development mode; the final mixer reads layer "
               "{:d}'s H)\n", model.desc.layers, model.checkpoint_layers, model.desc.layers - 1);
  runtime::PipelineOptions opt;
  runtime::qwen4exp::Qwen4ExpEngine eng(*ctx.front(), std::move(model), s.max_len, /*debug_tap=*/!a.dump_taps.empty(), opt,
                                        {}, a.host_experts);
  eng.check_ple_ids(!a.bench);   // a small copy a step: off the timed bench
  std::print(stderr, "engine: {}, {:d} launches a token (flash attention), "
             "max_len {:d}; the n-gram table's {:d} host pages read back by the device; {:d} expert block words read "
             "back through the tables ({:.1f} ms)\n", model_name(a.path),
             eng.launches(), eng.max_len(), eng.ple_pages_checked(),
             eng.expert_words_checked(), eng.model().expert_check_ms);
  // the prefill setup (every device's scratch, Context, the prefill hand-off, the binaries' check) happens
  // here, outside the timed window, which is then the whole prefill() call: first launch to the first generated id in
  // cur_token (argmax_stage2 is its last launch).
  const uint32_t chunk = a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(ids.size());
  if (a.prefills()) {
    eng.prepare_prefill();
    size_t launches = runtime::qwen4exp::prefill_chunk_launches(eng.model().desc, eng.model().placement, 0, chunk,
                                                               false, false, /*fold_moe=*/true);
    for (const loader::Q4DevicePart& part : eng.model().parts)
      if (part.mixer_slab)
        launches -= runtime::qwen4exp::mixer_slab_plan(eng.model().desc, part.first, part.end, chunk).launches;
    for (const loader::Q4DevicePart& part : eng.model().parts)
      if (part.hc_slab)
        launches -= runtime::qwen4exp::hc_resident_launches(eng.model().desc, part.first, part.end,
                                                            chunk > runtime::prefill::kPfSmallMaxRows, part.hc_slabs_int8,
                                                            chunk <= runtime::qwen4exp::kPfShortRows);
    std::print(stderr, "prefill: {} backend, chunk {:d}, flash attention, {:d} launches for a chunk of {:d} at "
               "pos 0 (one card; they depend on its dense / sparse rows) + {:d} for the head\n",
               a.pf_int8() ? "l0-int8" : "l0", chunk, launches, chunk, runtime::qwen4exp::kPrefillHeadLaunches);
  }
  std::print(stderr, "{}\n", eng.memory_line().c_str());
  if (!a.dump_taps.empty()) return dump_taps(eng, a, chunk);
  if (!first.empty()) {   // the ids with the PLE id check on, as --ids runs them
    eng.check_ple_ids(true);
    ids_before_bench(eng, first, a.n, a.prefill, a.pp, a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(first.size()));
    eng.check_ple_ids(false);
  }
  const bool prefill = a.bench ? a.pp : a.prefill;   // the run's own prompt
  // --prefill-length a,b,...: every length on this load, each from the loaded state (reset_to_load between them)
  const std::vector<uint32_t> lens = a.pp_lengths.size() > 1 ? a.pp_lengths : std::vector<uint32_t>{uint32_t(ids.size())};
  if (a.bench && a.pp)
    warm_prompt_pass(eng, std::vector<uint32_t>(ids.begin(), ids.begin() + lens[0]),
                     a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(lens[0]), a.tg);
  for (size_t li = 0; li < lens.size(); ++li) {
    const uint32_t len = lens[li];
    if (li) eng.reset_to_load();
    const std::vector<uint32_t> run(ids.begin(), ids.begin() + len);
    const uint32_t run_chunk = a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(len);
    const size_t launches0 = eng.prefill_launches();
    runtime::prefill::profile_reset();
    const auto t0 = std::chrono::steady_clock::now();
    if (prefill)
      eng.prefill(run, run_chunk);
    else
      eng.ingest(run);
    const double ingest_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (prefill) runtime::prefill::profile_report(a.pp ? "--prefill-length" : "--prefill", ingest_ms);   // B70_PREFILL_PROFILE
    if (prefill)
      std::print(stderr, "{}: {:d} ids in {:.1f} ms ({:.2f} t/s) - device-side, loader excluded, first prefill launch to the "
                 "first generated id; chunk {:d}, {:d} L0 launches, pos {:d}\n", a.pp ? "pp" : "prefill", run.size(), ingest_ms,
                 ingest_ms > 0.0 ? double(run.size()) * 1000.0 / ingest_ms : 0.0, run_chunk,
                 eng.prefill_launches() - launches0, eng.pos());
    else
      std::print(stderr, "ingest: {:d} ids in {:.1f} ms ({:.2f} ms/token, one decode replay per id), pos {:d}\n", run.size(),
                 ingest_ms, ingest_ms / double(run.size()), eng.pos());
    const uint32_t n = a.bench ? a.tg : a.n;
    std::ofstream logits;
    if (const char* path = std::getenv("B70_Q4_LOGITS"); path && *path) {
      logits.exceptions(std::ios::failbit | std::ios::badbit);
      logits.open(path, std::ios::binary | std::ios::noreplace);
    }
    const char* dump_routes = std::getenv("B70_DUMP_ROUTES");
    const auto& rd = eng.model().desc;
    std::vector<uint32_t> route_counts;
    if (dump_routes && *dump_routes) route_counts.assign(size_t(rd.layers) * rd.experts, 0);
    FirstSteps steps;
    eng.generate(n, [&](uint32_t id) {
      steps.tick();
      if (logits.is_open()) {
        const auto row = eng.read_logits();
        logits.write(reinterpret_cast<const char*>(row.data()), row.size() * sizeof(float));
      }
      if (!route_counts.empty()) {
        const std::vector<uint32_t> r = eng.read_routes();
        const size_t stride = r.size() / rd.layers;
        for (uint32_t l = 0; l < rd.layers; ++l)
          for (uint32_t k = 0; k < rd.top_k; ++k)
            route_counts[size_t(l) * rd.experts + r[size_t(l) * stride + k]]++;
      }
      if (a.bench) return;
      std::print("{:d}\n", id);
      std::fflush(stdout);
    });
    if (a.bench) steps.print();
    if (!route_counts.empty()) {
      FILE* rf = std::fopen(dump_routes, "wb");
      if (rf) { std::fwrite(route_counts.data(), 4, route_counts.size(), rf); std::fclose(rf); }
    }
    std::print(stderr, "generate: {:d} ids, {:.2f} t/s, {:.2f} ms/token ({:.1f}% of it inside the fence)\n", n,
               eng.last_tok_per_s(), n ? eng.last_gen_ms() / n : 0.0,
               eng.last_gen_ms() > 0.0 ? 100.0 * eng.last_fence_ms() / eng.last_gen_ms() : 0.0);
    ple_report(eng);
    if (!a.bench) {
      print_misses(eng.max_len() - eng.pos(), [&] { eng.generate(1); },
                   [&] { return std::array{eng.read_step_misses(), 0u}; }, 1);
      return 0;
    }
    // Probes only: B70_Q4_PROFILE=R prints each launch's mean device time over R profiled replays after the bench.
    if (const char* pr = std::getenv("B70_Q4_PROFILE"); pr != nullptr && *pr != '\0') {
      const std::vector<double> us = eng.profile_decode(uint32_t(std::stoul(pr)));
      double sum = 0.0;
      for (size_t i = 0; i < us.size(); ++i) {
        std::print(stderr, "prof {:d} {} {:.3f}\n", i, eng.step().labels[i], us[i]);
        sum += us[i];
      }
      std::print(stderr, "prof sum {:.3f} us over {:d} launches\n", sum, us.size());
    }
    const double ms_per_token = eng.last_gen_ms() / double(a.tg);
    const double gb = double(eng.model().read_per_token) / 1e9;
    std::print(stderr, "  MBU: {:.2f} t/s x {:.3f} GB = {:.0f} GB/s (W = this load's derived read/token: both HCs, the "
               "mixers, the top-10 + shared experts, the routers, the head; the 16 PLE rows from host memory apart); {:d} "
               "launches/token\n", eng.last_tok_per_s(), gb, eng.last_tok_per_s() * gb, eng.launches());
    const char* sha = std::getenv("B70_GIT_SHA");
    if (sha == nullptr || *sha == '\0') sha = "unknown";
    std::print("| b70-decode {} qwen4exp L{:d}{}{} {}{} | {:d} | {:d} | {:.2f} | {:.2f} |\n", sha, eng.model().desc.layers,
               a.int8_head() ? " int8-head" : "",
               eng.model().desc.forms.dense == model::Q4Form::Bf16 ? " bf16-dense" : "",
               "flash", "", len, a.tg, eng.last_tok_per_s(), ms_per_token);
    // the prompt pass's row, a second line as the Kolibri / Qwen paths print it (depth, chunk, ms, t/s).
    if (a.pp)
      std::print("| b70-decode {} qwen4exp L{:d}{}{} {}{} l0 pp | {:d} | {:d} | {:.1f} | {:.2f} |\n", sha, eng.model().desc.layers,
                 a.int8_head() ? " int8-head" : "", eng.model().desc.forms.dense == model::Q4Form::Bf16 ? " bf16-dense" : "",
                 "flash", "", len, run_chunk,
                 ingest_ms, ingest_ms > 0.0 ? double(run.size()) * 1000.0 / ingest_ms : 0.0);
    print_misses(eng.max_len() - eng.pos(), [&] { eng.generate(1); },
                 [&] { return std::array{eng.read_step_misses(), 0u}; }, 1);
  }
  return 0;
}


// b70-decode --parallel tp - run_decode's flow over runtime::qwen4exp::Qwen4ExpTpEngine (both cards in one
// context with peer access, the tp placement and each card's tier from settle, the load, the prompt fed or prefilled,
// greedy decode, the bench rows).
template <class Redirect>
int run_decode_tp(const DecodeArgs& a, const model::Qwen4ExpDesc& full, bool gated) {
  std::vector<uint32_t> ids, first;   // first: --ids beside --bench, run before the bench (cli/ids_before_bench.h)
  if (!a.bench) {
    ids = read_ids(a.ids_path, full.vocab, model::q4_model_name(full));
  } else {
    ids = cli::bench_ids(a.depth, kQwen4ExpBenchPrompt, full.vocab);
    if (!a.ids_path.empty()) first = read_ids(a.ids_path, full.vocab, model::q4_model_name(full));
  }
  const uint32_t after = a.bench ? a.tg : a.n;
  const size_t need = std::max(ids.size() + after, first.size() + a.n);
  if (!a.max_len.is_auto && need > a.max_len.value)
    throw std::runtime_error("the prompt / --depth plus " + std::to_string(after) + " generated ids exceeds max_len " +
                             std::to_string(a.max_len.value));
  std::optional<loader::Q4PleHost> ple;   // the n-gram table's files (a model with a PLE layer)
  if (full.has_ple()) ple.emplace(loader::q4_ple_dir(loader::resolve_snapshot(a.path)));
  const uint32_t tp_cards = gated ? a.cards : hardware_gate(a.pipe.mode).cards;
  require_two_devices_for_tp(tp_cards);
  require_not_four_for_tp(tp_cards);
  std::unique_ptr<l0::Context> c0 = std::make_unique<l0::Context>(cli::active_pair[0]);
  std::unique_ptr<l0::Context> c1 = std::make_unique<l0::Context>(*c0, cli::active_pair[1]);
  std::vector<l0::Context*> ctx = {c0.get(), c1.get()};
  const std::array<size_t, model::kQ4TpCards> dev{c0->memory_bytes(), c1->memory_bytes()};
  const Settled s = settle(full, a, dev, a.path, ple ? &*ple : nullptr);
  if (need > s.max_len)
    throw std::runtime_error("the prompt / --depth plus " + std::to_string(after) + " generated ids exceeds max_len " +
                             std::to_string(s.max_len));
  loader::Q4LoadedModel model = [&] {
    Redirect redirect;
    return loader::load_qwen4exp(ctx, a.path, s.max_len, s.placement, a.lm_head,
                                 s.desc.layers == full.layers ? 0 : s.desc.layers, false, s.tier ? &*s.tier : nullptr,
                                 s.tier1 ? &*s.tier1 : nullptr, s.pf_rows, a.kv8, s.ple_ssd, a.pf_int8(), a.weights_cache, nullptr, a.kv4);
  }();
  model.mixer_slab_bytes = s.mixer_slab_bytes;
  model.hc_slab_bytes = s.hc_slab_bytes;
  model.desc.seqs = s.desc.seqs;   // --max-num-seqs: the requests' state the plan counted
  model.desc.pool_seg = s.desc.pool_seg;   // the pool's growth into the expert cache the plan made room for
  model.desc.pool_borrow = s.desc.pool_borrow;
  runtime::qwen4exp::Qwen4ExpTpEngine eng(*c0, *c1, std::move(model), s.max_len, {}, a.host_experts);
  eng.check_ple_ids(!a.bench);   // a small copy a step: off the timed bench
  std::print(stderr, "engine: {}, --parallel tp, {:d} launches a token a card, max_len {:d}; {:d} expert "
             "block words read back through the tables\n", model_name(a.path), eng.launches(0), eng.max_len(), eng.expert_words_checked());
  const uint32_t chunk = a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(ids.size());
  if (a.prefills()) {
    eng.prepare_prefill();
    std::print(stderr, "prefill: {} backend, chunk {:d}, each chunk on both cards with two crossings a layer + {:d} "
               "launches a card for the head\n", a.pf_int8() ? "l0-int8" : "l0", chunk,
               runtime::qwen4exp::kPrefillHeadLaunches);
  }
  if (!first.empty()) {   // the ids with the PLE id check on, as --ids runs them
    eng.check_ple_ids(true);
    ids_before_bench(eng, first, a.n, a.prefill, a.pp, a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(first.size()));
    eng.check_ple_ids(false);
  }
  const bool prefill = a.bench ? a.pp : a.prefill;   // the run's own prompt
  // --prefill-length a,b,...: every length on this load, each from the loaded state (reset_to_load between them)
  const std::vector<uint32_t> lens = a.pp_lengths.size() > 1 ? a.pp_lengths : std::vector<uint32_t>{uint32_t(ids.size())};
  if (a.bench && a.pp)
    warm_prompt_pass(eng, std::vector<uint32_t>(ids.begin(), ids.begin() + lens[0]),
                     a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(lens[0]), a.tg);
  for (size_t li = 0; li < lens.size(); ++li) {
    const uint32_t len = lens[li];
    if (li) eng.reset_to_load();
    const std::vector<uint32_t> run(ids.begin(), ids.begin() + len);
    const uint32_t run_chunk = a.pp_chunk ? a.pp_chunk : eng.prefill_chunk(len);
    const size_t launches0 = eng.prefill_launches();
    const auto t0 = std::chrono::steady_clock::now();
    if (prefill)
      eng.prefill(run, run_chunk);
    else
      eng.ingest(run);
    const double ingest_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    if (prefill)
      std::print(stderr, "{}: {:d} ids in {:.1f} ms ({:.2f} t/s) - first prefill launch to the first generated id; chunk "
                 "{:d}, {:d} L0 launches, pos {:d}\n", a.pp ? "pp" : "prefill", run.size(), ingest_ms,
                 ingest_ms > 0.0 ? double(run.size()) * 1000.0 / ingest_ms : 0.0, run_chunk,
                 eng.prefill_launches() - launches0, eng.pos());
    else
      std::print(stderr, "ingest: {:d} ids in {:.1f} ms ({:.2f} ms/token, one decode replay per id), pos {:d}\n",
                 run.size(), ingest_ms, ingest_ms / double(run.size()), eng.pos());
    const uint32_t n = a.bench ? a.tg : a.n;
    FirstSteps steps;
    eng.generate(n, [&](uint32_t id) {
      steps.tick();
      if (a.bench) return;
      std::print("{:d}\n", id);
      std::fflush(stdout);
    });
    if (a.bench) steps.print();
    std::print(stderr, "generate: {:d} ids, {:.2f} t/s, {:.2f} ms/token\n", n, eng.last_tok_per_s(),
               n ? eng.last_gen_ms() / n : 0.0);
    ple_report(eng);
    if (!a.bench) {
      print_misses(eng.max_len() - eng.pos(), [&] { eng.generate(1); },
                   [&] { return std::array{eng.read_step_misses(0), eng.read_step_misses(1)}; }, 2);
      return 0;
    }
    // Probes only: B70_Q4_PROFILE=R - each card's plain step with a timestamp event a launch, replayed R times; the
    // device time summed by kernel entry and variant, the largest first, against the measured step.
    if (const char* pr = std::getenv("B70_Q4_PROFILE"); pr != nullptr && *pr != '\0') {
      const uint32_t R = uint32_t(std::stoul(pr));
      for (uint32_t card = 0; card < 2; ++card) {
        const std::vector<double> us = eng.profile_decode(card, R);
        const std::vector<std::string>& lab = eng.step(card).labels;
        std::vector<std::pair<std::string, std::pair<double, uint32_t>>> by;
        double total = 0.0;
        for (size_t i = 0; i < us.size(); ++i) {
          const std::string& l = lab[i];
          const size_t p = l.find(' ');
          const std::string key = p == std::string::npos ? l : l.substr(p + 1);
          auto it = std::find_if(by.begin(), by.end(), [&](const auto& e) { return e.first == key; });
          if (it == by.end()) by.push_back({key, {0.0, 0u}}), it = by.end() - 1;
          it->second.first += us[i];
          ++it->second.second;
          total += us[i];
        }
        std::sort(by.begin(), by.end(), [](const auto& x, const auto& y) { return x.second.first > y.second.first; });
        std::print(stderr, "prof card {:d}: {:d} launches, device time {:.1f} us of the measured {:.1f} us step ({:.1f} %), "
                   "{:d} replays\n", card, us.size(), total, 1000.0 * eng.last_gen_ms() / double(a.tg),
                   100.0 * total / (1000.0 * eng.last_gen_ms() / double(a.tg)), R);
        for (const auto& e : by)
          std::print(stderr, "prof card {:d}  {:8.1f} us  {:4d} x  {}\n", card, e.second.first, e.second.second, e.first);
      }
    }
    const char* sha = std::getenv("B70_GIT_SHA");
    if (sha == nullptr || *sha == '\0') sha = "unknown";
    std::print("| b70-decode {} qwen4exp L{:d}{} flash tp2 | {:d} | {:d} | {:.2f} | {:.2f} |\n", sha,
               eng.model().desc.layers, a.int8_head() ? " int8-head" : "", len, a.tg, eng.last_tok_per_s(),
               eng.last_gen_ms() / double(a.tg));
    if (a.pp)
      std::print("| b70-decode {} qwen4exp L{:d}{} flash tp2 l0 pp | {:d} | {:d} | {:.1f} | {:.2f} |\n", sha,
                 eng.model().desc.layers, a.int8_head() ? " int8-head" : "", len, run_chunk, ingest_ms,
                 ingest_ms > 0.0 ? double(run.size()) * 1000.0 / ingest_ms : 0.0);
    print_misses(eng.max_len() - eng.pos(), [&] { eng.generate(1); },
                 [&] { return std::array{eng.read_step_misses(0), eng.read_step_misses(1)}; }, 2);
  }
  return 0;
}

}  // namespace cli::qwen4exp
