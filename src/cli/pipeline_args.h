#pragma once
// The parallel mode, shared by b70-serve and b70-decode, as device-free parsing and refusals
// (tests/cli/pipeline_args_test.cc runs them on any host):
//
//   --parallel auto|1|tp|replica|replica-tp
//                               auto (default): tensor parallel on two usable cards where the model
//                               runs on two, else one card (cli/parallel_auto.h); 1: one card.
//                               tp: tensor parallel, every layer's linears
//                               split over GPUs 0 and 1 (half the heads, half the MLP, half the
//                               head's vocabulary a card), the two halves added after each layer
//                               by P2P writes; needs peer access both ways. Prefill by the
//                               wavefront, --spec mtp / auto / lookup with the MTP head whole
//                               on each card, b70-serve with the prefix cache.
//                               replica (b70-serve): the model on both cards, one engine each, two
//                               requests served at once (each bitwise what it is alone on its card);
//                               b70-decode refuses it by name, one visible card is refused.
//                               replica-tp (b70-serve, four cards): two tp pairs behind one router.
//   --max-num-seqs N            b70-serve: requests at once (check_max_num_seqs below).
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cli/flags.h"
#include "cli/pcie_link.h"

#include "runtime/buffer_sizes.h"
#include "runtime/prefill_backend.h"

namespace cli {

// The parallel mode as given (the names are --parallel's spellings). Replica is one engine per card (b70-serve);
// ReplicaTp is four cards as two pairs behind one router, each pair running the model tensor parallel (b70-serve).
enum class Parallel {
  Auto [[=common::Name("auto")]],
  One [[=common::Name("1")]],
  Tp [[=common::Name("tp")]],
  Replica [[=common::Name("replica")]],
  ReplicaTp [[=common::Name("replica-tp")]],
};
// The refused spellings of --parallel, before the list of what it takes (cli::flags::parse_enum).
inline void refuse_value(Parallel, const std::string&, const std::string& v) {
  if (v == "pp" || v == "replica-pp")
    throw std::runtime_error("--parallel " + v + " is not supported - use tp, replica or replica-tp");
}

struct PipelineArgs {
  Parallel mode = Parallel::Auto;
  bool replica() const { return mode == Parallel::Replica; }
  bool tp() const { return mode == Parallel::Tp; }
  bool pairs() const { return mode == Parallel::ReplicaTp; }   // two pairs of cards
  // The mode was named - each family's default applies otherwise.
  bool given() const { return mode != Parallel::Auto; }
};

inline void parse_parallel(const std::string& v, PipelineArgs& a) {
  a.mode = flags::parse_enum<Parallel>("--parallel", v);
}

// --parallel tp's refusals that need no device. What does not run under tensor parallel is refused
// by name, with the plan that builds it (or why not).
struct TpContext {
  // A drafter the caller does not serve under TP: b70-decode's --spec dflash (b70-serve
  // --parallel tp serves the split drafter, with prompt lookup inside it).
  bool dflash = false;
  bool profile = false;        // --profile
};
inline void check_tp(const PipelineArgs& a, const TpContext& c) {
  if (!a.tp()) return;
  if (c.dflash)
    throw std::runtime_error("b70-decode --parallel tp drafts with the MTP head only - b70-serve --parallel tp --spec "
                             "dflash serves the drafter split over both cards");
  if (c.profile) throw std::runtime_error("--profile instruments one device's list; it has no --parallel tp");
}
// b70-serve --parallel tp's model, by config.json's architecture before any device (Qwen3.8 only: its per-card
// descriptor is the one built, model::tp_card_desc).
inline void check_tp_model(const std::string& architecture, const std::string& model) {
  if (architecture == "Qwen3_5ForConditionalGeneration") return;
  throw std::runtime_error("--parallel tp does not run this model: " +
                           (model.empty() ? std::string("this checkpoint (no readable config.json)") : model) +
                           " runs --parallel auto or 1");
}
// Two cards visible, before anything is loaded (peer access both ways is checked on the opened devices).
inline void require_two_devices_for_tp(uint32_t gpus) {
  if (gpus < 2)
    throw std::runtime_error("--parallel tp needs two GPUs and Level Zero shows " + std::to_string(gpus) +
                             " - is ZE_AFFINITY_MASK hiding the second card (docs/01-hardware.md)?");
}

// --parallel tp across four visible cards is refused (the model runs on one pair: --parallel replica-tp uses all
// four); the text names PCIe 3.0 when the cards' slots train at 8 GT/s (cli/pcie_link.h).
inline void require_not_four_for_tp(uint32_t gpus) {
  if (gpus == 4) throw std::runtime_error(tp_four_cards_message(slowest_card_link_gts()));
}

// Four cards make two pairs behind one router, any other count one; a request count splits over the pairs.
inline uint32_t pair_count(uint32_t cards) { return cards == 4 ? 2u : 1u; }
inline uint32_t per_pair_requests(uint32_t n, uint32_t pairs) { return (n + pairs - 1) / pairs; }

// --parallel replica-tp: four visible cards, before anything is loaded.
inline void require_four_devices_for_pairs(uint32_t cards) {
  if (cards != 4)
    throw std::runtime_error("--parallel replica-tp runs two pairs of cards and needs four GPUs; " +
                             std::to_string(cards) + " usable - --parallel auto picks the mode for them");
}

// --parallel replica's refusals that need no device.
// The architectures (config.json's architectures[0]) with sequence slots - several requests on one card - and with
// a replica engine: runtime::Engine's models, one engine per card.
inline bool slots_architecture(const std::string& architecture) {
  return architecture == "Qwen3_5ForConditionalGeneration";   // Qwen3.8 (model::qwen38)
}
inline bool replica_architecture(const std::string& architecture) { return slots_architecture(architecture); }
// `model` names the checkpoint in the refusal ("" when its config.json could not be read).
inline void check_replica_model(const std::string& architecture, const std::string& model) {
  if (replica_architecture(architecture)) return;
  throw std::runtime_error("--parallel replica does not run this model: " +
                           (model.empty() ? std::string("this checkpoint (no readable config.json)") : model) +
                           " has no replica engine - --parallel auto, 1 or tp");
}
// b70-decode runs one sequence: two requests at once is the server's.
inline void refuse_replica_in_decode(const PipelineArgs& a) {
  if (a.replica())
    throw std::runtime_error("--parallel replica is b70-serve's (two requests at once, one engine per card); "
                             "b70-decode runs one sequence - --parallel auto, 1 or tp");
}
// Two cards visible (no peer access needed: the engines share nothing on the devices).
inline void require_two_devices_for_replica(uint32_t gpus) {
  if (gpus < 2)
    throw std::runtime_error("--parallel replica needs two GPUs (one engine per card) and Level Zero shows " +
                             std::to_string(gpus) +
                             " - is ZE_AFFINITY_MASK hiding the second card (docs/01-hardware.md)?");
}

// --max-num-seqs N (vLLM's flag, the same meaning): how many requests run at once - the user's
// choice, and the context follows (the KV page pool, shared by the requests: cli::settle_pool). N = 1 (the default): one slot.
// N > 1: two cards run tp, one card its slots; replica, each card its slots (card 0 the odd one), only when asked; at most kSlotsPerCard slots a card. Several slots a card are Qwen3.8's
// (b70_serve.cc refuses the others by config.json). --parallel tp takes up to kTpSlots: one model copy over
// both cards, the requests on one KV page pool split by heads over them (Qwen3.8).
inline constexpr uint32_t kSlotsPerCard = runtime::SlotDims::kMaxSeqs;
inline constexpr uint32_t kTpSlots = runtime::SlotDims::kMaxTpSeqs;
inline void check_slot_limit(const PipelineArgs& a, uint32_t n, uint32_t cards) {
  if (a.mode == Parallel::ReplicaTp) {
    if (n > 2 * kTpSlots)
      throw std::runtime_error("--max-num-seqs " + std::to_string(n) + ": --parallel replica-tp runs at most " +
                               std::to_string(2 * kTpSlots) + " requests at once (" + std::to_string(kTpSlots) +
                               " a pair)");
    return;
  }
  if (a.tp()) {
    if (n > kTpSlots)
      throw std::runtime_error("--max-num-seqs " + std::to_string(n) + ": --parallel tp runs at most " +
                               std::to_string(kTpSlots) + " requests at once");
    return;
  }
  const uint32_t limit = a.replica() ? 2 * kSlotsPerCard : kSlotsPerCard;
  if (n > limit)
    throw std::runtime_error("--max-num-seqs " + std::to_string(n) + ": " +
                             (a.replica() ? std::string("two cards run") : std::string("one card runs")) + " at most " +
                             std::to_string(limit) + " requests at once (" + std::to_string(kSlotsPerCard) +
                             " slots a card)" +
                             (!a.replica() && cards >= 2 ? "; --parallel tp runs up to " + std::to_string(kTpSlots) +
                                                               " on two, replica " + std::to_string(2 * kSlotsPerCard)
                                                         : std::string()));
}
// Before the device: --parallel tp takes 1 to kTpSlots; replica runs a request on each card,
// so N is 2 to 16 there and 2 (one slot a card) when not given. Returns N.
inline uint32_t check_max_num_seqs(const PipelineArgs& a, uint32_t n, bool given) {
  if (a.mode == Parallel::ReplicaTp) {   // one request keeps the second pair idle
    check_slot_limit(a, n, 4);
    return n;
  }
  if (a.replica()) {
    if (!given) return 2;
    if (n < 2)
      throw std::runtime_error("--parallel replica runs a request on each card: --max-num-seqs 2 to " +
                               std::to_string(2 * kSlotsPerCard) +
                               " (2: one full-context slot a card); one request at a time is --parallel auto");
    check_slot_limit(a, n, 2);
  }
  if (n <= 1) return n;
  if (a.tp()) check_slot_limit(a, n, 2);
  return n;
}
}  // namespace cli
