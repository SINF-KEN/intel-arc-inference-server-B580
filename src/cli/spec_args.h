#pragma once
// `--spec auto|off|mtp|dflash` and its one cap, `--spec-max K` - the speculative proposer
// (one per server), shared by b70-serve and b70-decode.
//
//   auto           MTP with an adaptive K on the Qwen family (Qwen3.8 - an MTP head and its
//                  cost table) and on Qwen3.8-Flash-Next (its own cost table);
//                  b70-serve's Qwen3.8 takes the DFlash 2 drafter instead when it is in the HF cache and a card
//                  serves at most its slots (auto_keeps_mtp below), as Inkling's auto does.
//                  b70-serve's default; b70-decode's is off (its auto
//                  is the MTP rule; Qwen3.8-Flash-Next decodes plain there).
//   off            no proposer.
//   mtp            the checkpoint's MTP head: K <= --spec-max (1..3, default 3) per iteration, chosen per request
//                  from its own acceptance (the Qwen family and Qwen3.8-Flash-Next).
//   dflash         the DFlash drafter (Qwen3.8: --draft-model PATH, required: no default
//                  drafter, cli/dflash_args.h check_flags says which two): K <= --spec-max (1..15 up to the
//                  drafter's block less one; default that: 7 for DFlash 2, 15 for DSpine) drafts a block. Qwen3.8-Flash-Next: its DFlash 2 drafter from the HF cache unless
//                  --draft-model names one (cli/qwen4exp_serve.h), the same K.
//                  b70-serve on one card folds prompt lookup into it, as it does
//                  into the MTP head: prompt lookup is on inside every proposer, with no value or switch of its own.

#include <cstdint>
#include <stdexcept>
#include <string>

namespace cli {

// "auto" | "off" | "mtp" | "dflash"; anything else throws naming them.
inline std::string parse_spec(const std::string& v) {
  if (v == "auto" || v == "off" || v == "mtp" || v == "dflash") return v;
  throw std::runtime_error("--spec expects auto, off, mtp or dflash, got '" + v + "'");
}

enum class SpecKind { Off, Mtp, DFlash };

struct Spec {
  SpecKind kind = SpecKind::Off;
  uint32_t max_k = 0;      // the cap: the head's / lookup's / the drafter's drafts per iteration at most
  bool adaptive = false;   // K per iteration from the request's acceptance (AdaptiveK); else K = max_k
};

// Every model served here has an MTP head and a drafter (Qwen3.8, the Qwen4 family), so --spec auto is the head.
inline Spec resolve_spec(const std::string& arg, bool have_max, uint32_t max, bool have_draft_model) {
  std::string v = arg;
  if (v == "auto") v = "mtp";
  const bool dflash = v == "dflash";
  if (have_draft_model && !dflash) throw std::runtime_error("--draft-model needs --spec dflash");
  Spec s;
  if (v == "off") {
    if (have_max) throw std::runtime_error("--spec-max caps a proposer's drafts; --spec off has none");
    return s;
  }
  if (dflash) {
    if (have_max && (max == 0 || max > 15))   // the drafter holds it to its block: 7 for a block of 8, 15 for 16
      throw std::runtime_error("--spec-max with --spec " + v + " expects 1..15 (the drafter's block less one: 7 for "
                               "DFlash 2's 8, 15 for DSpine's 16)");
    s.kind = SpecKind::DFlash;
    s.max_k = have_max ? max : 7;
    s.adaptive = true;
    return s;
  }
  if (have_max && (max == 0 || max > 3))
    throw std::runtime_error("--spec-max with --spec " + v + " expects 1..3 (the verify lists' M <= 4)");
  s.max_k = have_max ? max : 3;
  s.kind = SpecKind::Mtp;
  s.adaptive = true;
  return s;
}

// --spec auto's limit on every model where it can pick a DFlash drafter: `per_card` requests a card at once against
// the `slots` a card serves with the drafter (cli/dflash_args.h kDflashSlots), where --spec dflash refuses to start.
// "" when they fit, else why auto keeps the MTP head.
inline std::string dflash_slots_exceeded(uint32_t per_card, uint32_t slots) {
  if (per_card <= slots) return "";
  return "--max-num-seqs gives a card " + std::to_string(per_card) + " requests at once; the DFlash 2 drafter serves " +
         "up to " + std::to_string(slots);
}

// b70-serve's --spec auto on Qwen3.8: `drafter` is the DFlash 2 drafter's
// repo found in the HF cache (empty: none), `per_card` the requests a card (a pair of cards, on four) serves at once, `slots` what a card serves
// with the drafter (cli/dflash_args.h kDflashSlots). "" when auto takes the drafter, else why it keeps the MTP head.
inline std::string auto_keeps_mtp(const std::string& drafter, uint32_t per_card, uint32_t slots) {
  if (drafter.empty())
    return "no DFlash 2 drafter in the HF cache; hf download urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound adds it";
  return dflash_slots_exceeded(per_card, slots);
}

}  // namespace cli
