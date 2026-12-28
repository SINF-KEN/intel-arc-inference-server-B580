#pragma once
// `--spec dflash` - speculative decoding with a DFlash drafter - for b70-serve and b70-decode
// (--ids), the Qwen3.5 family's engine (runtime::Engine). The flags (cli/spec_args.h has --spec itself):
//
//   --spec dflash          the proposer is the drafter (one per server; the MTP head is not
//                          loaded)
//   --draft-model PATH     the drafter, required (it takes VRAM from the context, so
//                          the model is a deliberate choice, no default): a snapshot directory or a repo id in the
//                          HF cache - urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound (our AutoRound int4 export of
//                          z-lab's drafter) or z-lab/Qwen3.8-27B-DFlash2 (loads as int8 at load); never downloaded
//                          here
//   --spec-max K           the deepest block, 1..15 up to the drafter's block less one (default: that - 7 for DFlash
//                          2's block of 8, 15 for DSpine's 16)
// The drafter's linears are int4 g64 for an AutoRound int4 export, the default (its own packed linears,
// resolve_format), else int8 (per-row RTN at load; Args::format is the tests' seam).
// Its AdaptiveK cost table is MtpCost::dflash's.
//
// What is refused by the loader / the capture (with the reason): a target the drafter is not trained for
// (model::check_dflash_target), an int4 lm_head (the draft head reads int8 or bf16 rows).
#include <algorithm>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <stdexcept>
#include <string>
#include <utility>

#include "l0/context.h"
#include "loader/dflash_layout.h"
#include "loader/dflash_loader.h"
#include "loader/dflash_repack.h"
#include "loader/lm_head_int8.h"
#include "loader/loader.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_drafter.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill_backend.h"
#include "server/adaptive_k.h"

namespace cli::dflash {

// Our packed int4 drafter (the probes name it; check_flags' message offers it).
inline constexpr const char* kPackedDrafter = "urakozz/Qwen3.8-27B-DFlash2-W4A16-g64-AutoRound";
// The bf16 release it was exported from (loads as int8); b70-serve's --spec auto takes it when the packed one is not
// in the HF cache.
inline constexpr const char* kBf16Drafter = "z-lab/Qwen3.8-27B-DFlash2";
// the requests at once a card serves with --spec dflash (its sequence slots, one batched draft for the
// active ones).
inline constexpr uint32_t kDflashSlots = 4;

struct Args {
  bool on = false;
  std::string model;
  loader::DraftFormat format = loader::DraftFormat::Int8;
  uint32_t max_k = 7;
  bool have_model = false;
  bool have_max = false;   // --spec-max given; else resolve_format sets the drafter's block less one
  bool dspine = false;     // the drafter's block of 16 (resolve_format)
};

// The per-round stop (server::dflash_stop) calibrates DFlash 2's 7 positions from its seed; a block of 16 is
// cut by the AdaptiveK policy alone.
inline bool draft_stop(const Args& a) {
  return a.on && !a.dspine;
}

// --draft-model belongs to --spec dflash, and Qwen3.8's --spec dflash needs it (no default drafter).
inline void check_flags(const Args& a) {
  if (!a.on && a.have_model) throw std::runtime_error("--draft-model needs --spec dflash");
  if (a.on && !a.have_model)
    throw std::runtime_error(std::string("--spec dflash needs --draft-model (the drafter's weights take "
                                         "memory from the context, so the model is your choice): --draft-model ") +
                             kPackedDrafter + " (our packed int4 drafter, 1.21 GB)");
  if (a.on && (a.max_k == 0 || a.max_k > 15))
    throw std::runtime_error("--spec-max with --spec dflash expects 1..15 (the drafter's block less one)");
}

// The drafter's form from its checkpoint: an AutoRound int4 export (loader::DFlashCheckpoint::packed) loads its own
// packed linears as int4 g64; a bf16 drafter keeps Args::format. Before cost() and the planner read the format.
inline void resolve_format(Args& a, const model::ModelDesc* target = nullptr) {
  if (!a.on) return;
  const loader::DFlashCheckpoint ck(a.model);
  if (ck.packed()) a.format = loader::DraftFormat::Int4G64;
  a.dspine = ck.desc().dspine();
  if (!a.have_max) a.max_k = std::max(a.max_k, ck.desc().max_k());
  if (!target) return;
  ck.check_target(*target, target->shape(model::LinearId::LmHead).N);
  if (a.max_k > ck.desc().max_k())
    throw std::runtime_error("--spec-max " + std::to_string(a.max_k) + " exceeds the drafter's block (" +
                             std::to_string(ck.desc().max_k()) + " drafts)");
}

// int8 heads use the 2-bit candidate head with exact rescore.
inline bool candidate_head(bool int8_head) {
  return int8_head;
}

// The AdaptiveK cost table for the head and drafter forms; `tp`: --parallel tp's (the drafter split over both cards,
// the int8 head's halves).
inline server::MtpCost cost(const Args& a, loader::LmHeadForm head, bool tp = false) {
  const bool i8h = head == loader::LmHeadForm::Int8;
  const unsigned format = a.format == loader::DraftFormat::Int4G64 ? 2u : a.format == loader::DraftFormat::Int8 ? 1u : 0u;
  server::MtpCost c = tp ? (a.dspine ? server::MtpCost::tp_dspine() : server::MtpCost::tp_dflash())
                         : a.dspine ? server::MtpCost::dspine() : server::MtpCost::dflash(i8h, format, candidate_head(i8h));
  if (c.max_k() < a.max_k)
    throw std::runtime_error("the drafter's cost table covers K up to " + std::to_string(c.max_k()) +
                             ", below --spec-max " + std::to_string(a.max_k));
  return c;
}

// The drafter's weights beside the loaded target, the head rows its draft list reads, and its planner term
// (runtime::dflash::drafter_plan: weights and buffers; the plan adds the engine's verify slots and prefill taps).
struct Loaded {
  loader::DFlashWeights w;
  uint32_t head_rows = 0;
  runtime::DrafterPlan plan;
};
// two cards: the planner's term before the drafter is loaded - read off its checkpoint (config.json, the
// shards' shapes) against the WHOLE target as loaded on device 0, so the split and max_len account for it; the
// weights are then loaded onto device 1 beside the stage model (load(), below).
inline runtime::DrafterPlan plan_only(const Args& a, const loader::LoadedModel& target) {
  const loader::DFlashCheckpoint ck(a.model);
  const loader::DeviceWeight& head = target.linears.at({loader::kTopLevel, model::LinearId::LmHead});
  ck.check_target(*target.desc, head.shape.N);
  if (a.max_k > ck.desc().max_k())
    throw std::runtime_error("--spec-max " + std::to_string(a.max_k) + " exceeds the drafter's block (" +
                             std::to_string(ck.desc().max_k()) + " drafts)");
  const bool candidate = candidate_head(head.kind == model::WeightKind::Int8);
  return runtime::dflash::drafter_plan(ck.desc(), ck.target_hidden(), head.shape.N, a.format, candidate);
}

inline Loaded load(l0::Context& ctx, const Args& a, const loader::LoadedModel& target) {
  const loader::DeviceWeight& head = target.linears.at({loader::kTopLevel, model::LinearId::LmHead});
  const bool candidate = candidate_head(head.kind == model::WeightKind::Int8);
  Loaded l{loader::load_drafter(ctx, a.model, target, a.format, 0, candidate), head.shape.N, {}};
  l.plan = runtime::dflash::drafter_plan(l.w.desc, l.w.target_hidden, l.head_rows, a.format, candidate);
  if (a.max_k > l.w.desc.max_k())
    throw std::runtime_error("--spec-max " + std::to_string(a.max_k) + " exceeds the drafter's block (" +
                             std::to_string(l.w.desc.max_k()) + " drafts)");
  return l;
}

// with the MTP head (`mtp_on`) over Qwen3.8's int8 head on one card, the head's 2-bit copy the
// greedy verify lists scan for candidates (loader::LoadedModel::cand_head), built before the plan so its bytes are in
// the model's total. A DFlash drafter brings its own (runtime::TapDrafter::candidate_head2); nothing to do then.
inline void main_candidate_head(l0::Context& ctx, loader::LoadedModel& m, bool mtp_on) {
  const loader::DeviceWeight& lm = m.linears.at({loader::kTopLevel, model::LinearId::LmHead});
  if (!mtp_on || lm.kind != model::WeightKind::Int8 || (lm.shape.K != 5120 && lm.shape.K != 2048) ||
      lm.shape.N != model::Qwen35::kVocab)
    return;
  const auto t0 = std::chrono::steady_clock::now();
  m.cand_head = loader::candidate_head2(ctx, lm, m.report.cand_head_bytes);
  std::fprintf(stderr, "greedy candidate head: int2 g64 copy of the int8 head, top 64 rescored exactly, %zu B, %.1f s\n",
               m.report.cand_head_bytes,
               std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count());
}

}  // namespace cli::dflash
