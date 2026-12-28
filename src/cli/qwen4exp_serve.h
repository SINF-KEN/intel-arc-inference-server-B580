#pragma once
// b70-serve's Qwen3.8-Flash-Next path (model_type qwen4_exp) - what the dispatch reads and refuses
// before the device; the body (settle, load, engine, adapter, options, listen) is b70_serve.cc's serve_qwen4exp, over
// these. The request path is the Qwen family's (cli/qwen4exp_chat.h: ChatFormat Qwen, XML tool
// calls, reasoning on "<think>\n", EOS and sampling defaults from generation_config.json); the engine is
// runtime::qwen4exp::Qwen4ExpEngine behind cli::pp::PipelineEngineAdapterT (src/cli/pipeline_serve_adapter.h:
// EngineAdapter's logic over the engine's host calls - no third copy of the speculative loop), on one card (the Qwen4
// family; Qwen3.8-Flash-Next is refused there, is_flash_next), or runtime::qwen4exp::Qwen4ExpTpEngine on two.
//
//   --layers N|auto        b70-decode's development mode; without it the whole model is served with the expert tier
//                          (cli/qwen4exp_decode.h settle: the experts that do not fit the cards in pinned host memory)
//   the PLE int8 file      <snapshot>-ple-int8/, beside the checkpoint (no flag)
//   the tokenizer          the snapshot's tokenizer.json, held to the original's (Qwen/Qwen3.8-Flash-Next): the
//                          original's split regex adds \p{M} (Qwen3.8's file has none) - a snapshot tokenizer.json
//                          without \p{M} in its pre-tokenizer is refused (check_tokenizer)
//   --parallel auto|1|tp|replica|replica-tp, --max-len N|auto   as b70-decode
//   the lm_head            int8, as every served model
//   --spec mtp|lookup      the MTP head (draft / verify / commit through the adapter, a fixed K = --spec-max
//                          (1..3, default 3); lookup's drafts through the same verify lists); the planner carries the
//                          head's weights and buffers; --spec auto is the head, or the DFlash 2 drafter where it serves
//                          faster (auto_keeps_head)
//   --spec dflash          the DFlash 2 drafter in place of the head, on --parallel tp (with
//                          --max-num-seqs a drafter session a request, its ring, taps and lists, the scratch shared):
//                          our packed int4 export from the HF cache, else the bf16 release (int8 at load), unless
//                          --draft-model names one; K <= --spec-max (1..7) drafts a round from one drafter pass (the
//                          4-row verify lists, then the 8-row ones), the 2-bit copy of
//                          the int8 head pre-selecting 64 candidates a row; the planner carries the drafter's weights,
//                          buffers and prompt tap staging on the last device (under tp card 1, with the whole int8
//                          head the drafter reads). Qwen4-35B-A3B: the same order (our int4 export, else
//                          incoai/Qwen4-35B-A3B-DFlash2 int8 at load) on one card, tp and
//                          replica (a drafter a card), with --max-num-seqs a drafter session a request (one card
//                          and replica: a step of several requests one batched draft of their blocks and one verify
//                          over their rows: two requests K <= 7 each, more K <= 3)
//   --kv-cache int8        the QSA layers' KV (and the head's) rotated int8 with fp16 scales
//   --max-num-seqs N       several requests on --parallel 1 (up to 8) or tp (up to 16; auto picks tp then): their KV on
//   one page pool a
//                          card (Qwen4ExpDesc::seqs, planned: every request's pages at the cap), each request its own
//                          state, lists and MTP or drafter session; its calls on its own thread (Qwen4ExpEngine / Qwen4ExpTpEngine::bind)
//                          behind cli::ReplicaEngine and server::Scheduler - the requests take turns a step at a time;
//                          a prefill holds the other requests' steps back a chunk (one card) or a group (tp);
//                          --parallel replica: the model on each card,
//                          its own engine with half the requests on its own pool, up to 16; replica-tp up to 32
//                          (check_seqs)
//   the prefix cache       the existing flags (--prefix-cache-gb, --prefix-split-last): kv_form 0 (bf16) / 1 (int8); the
//                          snapshots are runtime/qwen4exp/qwen4exp_sizes.h's (GDN, PLE and indexer state; KV and
//                          compressed-key blocks; with the head its tail, R, KV and keys)
// Refused before the device, each by name (the adaptive K waits for full-model cost numbers: cli::resolve_spec
// gives this family a fixed K; --prefill-backend l0-int8 runs beside --kv-cache int8).
#include <cstdint>
#include <fstream>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

#include <nlohmann/json.hpp>

#include "cli/dflash_args.h"
#include "cli/qwen4exp_chat.h"
#include "cli/qwen4exp_decode.h"
#include "cli/spec_args.h"
#include "loader/snapshot.h"

namespace cli::qwen4exp {

// The DFlash 2 drafter `--spec dflash` takes from the HF cache when --draft-model is not given: Qwen3.8-Flash-Next's -
// our packed int4 export, else the release it was made from (int8 at load); Qwen4-35B-A3B's the same.
inline constexpr const char* kPackedDrafter = "urakozz/Qwen3.8-Flash-Next-DFlash2-W4A16-g64-AutoRound";
inline constexpr const char* kBf16Drafter = "incoai/Qwen3.8-Flash-Next-DFlash2";
inline constexpr const char* kQwen4MoePackedDrafter = "urakozz/Qwen4-35B-A3B-DFlash2-W4A16-g64-AutoRound";
inline constexpr const char* kQwen4MoeDrafter = "incoai/Qwen4-35B-A3B-DFlash2";
// `model` (model_name's) has a DFlash 2 drafter the engine is built for.
inline bool has_drafter(const std::string& model) {
  return model == "Qwen3.8-Flash-Next" || model == "Qwen4-35B-A3B";
}
// the repo `hf download` fetches for `model`'s drafter
inline const char* drafter_repo(const std::string& model) {
  return model == "Qwen4-35B-A3B" ? kQwen4MoePackedDrafter : kPackedDrafter;
}
// `model`'s first drafter in the HF cache, or "" when none is.
inline std::string cached_drafter(const std::string& model) {
  const std::vector<const char*> repos =
      model == "Qwen4-35B-A3B" ? std::vector<const char*>{kQwen4MoePackedDrafter, kQwen4MoeDrafter}
                               : std::vector<const char*>{kPackedDrafter, kBf16Drafter};
  for (const char* repo : repos) {
    try {
      loader::resolve_snapshot(repo);
      return repo;
    } catch (const std::runtime_error&) {
    }
  }
  return "";
}

// --spec dflash's requests a card: Qwen4-35B-A3B's and Qwen3.8-Flash-Next's engines draft up to kMaxSeqsCard (one
// card beside its 32-row verify list, and each card of replica, which only balances requests over one-card engines;
// two cards' 16 under tp and each replica-tp pair beside the 64-row list); the other models up to `slots`
// (cli/dflash_args.h kDflashSlots).
inline uint32_t dflash_slots(const std::string& model, Parallel, uint32_t slots) {
  return model == "Qwen4-35B-A3B" || model == "Qwen3.8-Flash-Next" ? runtime::qwen4exp::kMaxSeqsCard : slots;
}

// b70-serve's --spec auto: the DFlash 2 drafter (`drafter`, what cached_drafter(model) found; empty: none) where it
// serves faster than the head - Qwen3.8-Flash-Next's on --parallel tp (with --max-num-seqs a drafter session a
// request, up to 16 requests their steps one batched draft a group and one verify); Qwen4-35B-A3B's with one request a card on one card, tp and
// replica, and with several requests in every mode (up to 16 on two cards), their steps one batched draft and one
// verify. `mode` the parallel mode the
// server runs (--parallel auto resolved), `per_card` the requests a card serves at once (tp: half the requests, the
// two groups of drafter sessions), `slots` what a card serves with the drafter (dflash_slots): more keep
// the head, which serves them, where --spec dflash would refuse to start. "" when auto takes the drafter, else why it
// keeps the head.
inline std::string auto_keeps_head(const std::string& drafter, Parallel mode, uint32_t per_card, uint32_t slots,
                                   const std::string& model = "Qwen3.8-Flash-Next") {
  if (model != "Qwen4-35B-A3B" && mode != Parallel::Tp) {
    return "the head is faster on one card";
  }
  if (std::string why = dflash_slots_exceeded(per_card, slots); !why.empty()) return why;
  if (drafter.empty())
    return std::string("no DFlash 2 drafter in the HF cache; hf download ") + drafter_repo(model) + " adds it";
  return "";
}

struct ServeArgs {
  std::string snapshot_dir;
  DecodeArgs args;                       // the planner's and the refusals' inputs (prefill on, lm_head int8)
  uint32_t mtp_k = 0;                    // --spec mtp's fixed K (0: no head)
  cli::dflash::Args dflash;              // --spec dflash: the drafter's snapshot, its form and the deepest K
  bool spec_lookup = false;
  bool prefix_auto = true;
  uint32_t prefix_cache_gb = 0;
  std::string vision_dir;                // --vision: the checkpoint whose tower and image processor run (empty: none)
  uint32_t vision_max_pixels = 0;        // --vision-max-pixels
  uint32_t vision_min_pixels = 0;        // --vision-min-pixels (0: the checkpoint's own)
  bool loads_head() const { return mtp_k > 0 || spec_lookup; }
};

// --max-num-seqs above 1: 8 requests a card - up to runtime::qwen4exp::kMaxSeqsCard on --parallel 1, kMaxSeqs (16) on
// tp (or auto), their KV on one page pool a card; replica up to 16, half on each card's engine (its own pool);
// replica-tp up to 2 kMaxSeqs, half on each pair
// (tests/CMakeLists.txt's cli_reject_serve_qwen4exp_seqs_*).
inline void check_seqs(const PipelineArgs& p, uint32_t n, const std::string& model) {
  if (p.pairs()) {   // two pairs of cards, each as many as one pair runs on two cards
    if (n > 2 * runtime::qwen4exp::kMaxSeqs)
      throw std::runtime_error("--max-num-seqs " + std::to_string(n) + ": --parallel replica-tp runs at "
                               "most " + std::to_string(2 * runtime::qwen4exp::kMaxSeqs) + " " + model +
                               " requests (" + std::to_string(runtime::qwen4exp::kMaxSeqs) + " a pair)");
    return;
  }
  if (p.replica()) {
    if (n > 2 * runtime::qwen4exp::kMaxSeqsCard)
      throw std::runtime_error("--max-num-seqs " + std::to_string(n) + ": --parallel replica runs at most " +
                               std::to_string(2 * runtime::qwen4exp::kMaxSeqsCard) + " " + model + " requests (" +
                               std::to_string(runtime::qwen4exp::kMaxSeqsCard) + " a card)");
    return;
  }
  const bool two = p.tp() || p.mode == Parallel::Auto;   // auto with several requests is tp on two cards
  const uint32_t most = two ? runtime::qwen4exp::kMaxSeqs : runtime::qwen4exp::kMaxSeqsCard;
  if (n > most)
    throw std::runtime_error("--max-num-seqs " + std::to_string(n) + ": " + model + " runs at most " +
                             std::to_string(most) + " requests at once " +
                             (two ? "on two cards (tp)"
                                  : "on one card (" + std::to_string(runtime::qwen4exp::kMaxSeqs) + " on two: tp)"));
}

// Every refusal that needs no device and no tensor, in this order (tests/CMakeLists.txt's cli_reject_serve_qwen4exp_*).
inline void check_serve(const ServeArgs& s) {
  if (s.mtp_k > runtime::qwen4exp::kMaxDraft)
    throw std::runtime_error("--spec-max " + std::to_string(s.mtp_k) + ": " + model_name(s.args.path) +
                             " verifies at M <= 4 (K 1..3)");
  DecodeArgs a = s.args;   // b70-decode's refusals: the prefill backends, the --parallel sub-flags
  a.mtp = false;
  a.profile = false;
  check_args(a);
}

// True when a JSON value (recursively) holds a string containing \p{M} - the original's split regex (finding 3).
inline bool holds_mark_class(const nlohmann::json& v) {
  if (v.is_string()) return v.get<std::string>().find("\\p{M}") != std::string::npos;
  if (v.is_object() || v.is_array())
    for (const auto& e : v)
      if (holds_mark_class(e)) return true;
  return false;
}

// The served tokenizer.json must be Qwen3.8-Flash-Next's own (its pre-tokenizer's split regex keeps combining marks
// with their letters, \p{M}); Qwen3.8's file encodes Devanagari, Thai and Arabic text
// differently (tests/tokenizer/qwen4exp_tokenizer.json, cases_qwen38_differs). Throws naming the fix.
inline void check_tokenizer(const std::string& path) {
  std::ifstream f(path);
  if (!f) throw std::runtime_error("cannot open '" + path + "' (Qwen3.8-Flash-Next's tokenizer.json, in the snapshot)");
  const nlohmann::json j = nlohmann::json::parse(f, nullptr, /*allow_exceptions=*/false);
  if (!j.is_object() || !j.contains("pre_tokenizer"))
    throw std::runtime_error("'" + path + "' is not a tokenizer.json with a pre_tokenizer");
  if (!holds_mark_class(j.at("pre_tokenizer")))
    throw std::runtime_error("'" + path + "' splits without \\p{M}: it is Qwen3.8's tokenizer.json, not "
                             "Qwen3.8-Flash-Next's - the original's split regex keeps combining marks with their "
                             "letters. Serve a snapshot that ships Qwen/Qwen3.8-Flash-Next's tokenizer.json");
}

}  // namespace cli::qwen4exp
