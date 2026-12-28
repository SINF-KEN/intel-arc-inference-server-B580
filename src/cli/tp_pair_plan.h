#pragma once
// What a tensor-parallel pair of cards plans for Qwen3.8 (cli::TpPair, b70-serve --parallel tp and each pair of
// --parallel replica-tp), device-free: from the loaded slices' bytes and the cards' memory, so qwen_vision_plan_test
// runs the same code. The vision tower (--vision) sits on the pair's first card: its bytes come off that card's
// memory before anything is planned (runtime::less_vision).
#include <algorithm>
#include <array>
#include <cstdint>
#include <stdexcept>
#include <string>

#include "cli/max_len.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/tp_plan.h"

namespace cli {

// The vision tower's bytes on engine `i` of a mode (--parallel replica's card i, replica-tp's pair i): the first runs
// it - on its first card - and the others plan the text alone.
inline size_t tower_bytes_on(uint32_t i, size_t vision_bytes) { return i == 0 ? vision_bytes : 0; }

// Whether b70-serve's engines bind the M-RoPE builds (loader::LoadedModel::mrope, Qwen4ExpDesc::mrope): only with a
// tower loaded. `vision_dir`: the checkpoint whose tower runs, empty without --vision (its default, off) - the plain
// builds then, whose kernels read no rope shift from the control block (runtime::Control::rope_shift).
inline bool mrope_builds(const std::string& vision_dir) { return !vision_dir.empty(); }

struct TpPairPlan {
  uint32_t len = 0;              // the engine's max_len: one request's context, or the pool's positions
  runtime::PoolShape pool;       // --max-num-seqs above 1: the requests' KV page pool over both cards (pages 0: one)
  runtime::PrefillPath path;     // the prompt pass at the chunk cap the engine runs
  std::array<size_t, 2> dev{};   // what each card's plan fits: card 0's memory less the vision tower
  std::array<size_t, 2> spare{};   // what each card's plan leaves free there: the prompt pass's resident slabs
};

// `card`: a card's descriptor (both alike); `weights`: each card's loaded slice without the RoPE table;
// `card_bytes`: each card's memory; `trained`: config.json's context; `seqs`: the pair's requests; `pp_asked`:
// --prefill-chunk's rows (0: auto); `mtp`: the MTP head loaded; `drafter`: a card's half of the DFlash drafter;
// `vision_bytes`: the tower on card 0 (0: none there). Throws what does not fit, naming what does.
inline TpPairPlan served_tp_pair(const model::ModelDesc& card, model::TpCrossing crossing,
                                 const std::array<size_t, 2>& weights, const std::array<size_t, 2>& card_bytes,
                                 size_t reserve, uint32_t trained, const MaxLenArg& a, uint32_t seqs,
                                 uint32_t pp_asked, runtime::KvCache kv, runtime::PrefillBackend backend, bool mtp,
                                 const runtime::DrafterPlan& drafter, size_t vision_bytes) {
  TpPairPlan t;
  t.path.prefill = true;   // every request prefills, with flash attention
  t.path.backend = backend;
  // card 0 may also run the vision tower: the plans below fit what it leaves
  t.dev = runtime::less_vision(card_bytes, vision_bytes);
  t.len = a.value;
  // the prefill chunk a card: one request at 4096 rows - --max-len auto sizes the context for them, an explicit
  // --max-len takes them when both cards hold them beside it; several
  // requests keep 2048, since a pair stalls every decoding request and a 4096-row pair stalls them twice as long.
  if (pp_asked != 0)
    t.path.chunk_cap = runtime::prefill_chunk_cap_for(pp_asked, card);
  else if (seqs == 1)
    t.path.chunk_cap = a.is_auto ? runtime::PrefillScratchDims::kCMax
                                 : runtime::tp_chunk_cap_that_fits(card, crossing, t.len, weights, t.dev, reserve, kv,
                                                                   t.path, mtp, drafter);
  // --max-num-seqs N > 1: N requests on one KV page pool split over both cards (runtime::tp_pool_that_fits: the most
  // pages both cards hold beside N requests' state; a request up to the trained context or --max-len).
  if (seqs > 1) {
    const uint32_t limit = a.is_auto ? trained : a.value;
    const std::string beside = " with --parallel tp --max-num-seqs " + std::to_string(seqs);
    t.pool = runtime::tp_pool_that_fits(card, crossing, seqs, weights, t.dev, reserve, limit, kv, t.path, mtp, drafter);
    if (t.pool.pages == 0)
      throw std::runtime_error("not even " + std::to_string(std::min(runtime::kMinAutoMaxLen, limit)) +
                               " positions of KV fit both cards" + beside + " - a smaller --max-num-seqs" +
                               (vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
    if (!a.is_auto && t.pool.cap < a.value)
      throw std::runtime_error("--max-len " + std::to_string(a.value) + " does not fit" + beside +
                               ": the KV both cards leave beside the requests' state holds " +
                               std::to_string(t.pool.positions()) + " positions. --max-len auto, at most " +
                               std::to_string(t.pool.cap) + ", or a smaller --max-num-seqs" +
                               (vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
    t.len = uint32_t(t.pool.positions());
  } else if (a.is_auto) {
    t.len = runtime::tp_max_len_that_fits(card, crossing, weights, t.dev, reserve, trained, kv, t.path, mtp, drafter);
    if (t.len == 0)
      throw std::runtime_error("--parallel tp --max-len auto: not even " + std::to_string(runtime::kMinAutoMaxLen) +
                               " positions fit both cards beside the weights" +
                               (vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
  } else {
    for (uint32_t r = 0; r < 2; ++r) {
      const runtime::MemoryPlan p = runtime::tp_card_plan(card, crossing, t.len, weights[r], kv, t.path, mtp, drafter);
      if (p.total() + reserve > t.dev[r])
        throw std::runtime_error("--parallel tp --max-len " + std::to_string(t.len) + " does not fit card " +
                                 std::to_string(r) + ": " + runtime::describe(p, t.dev[r], reserve) +
                                 " - --max-len auto gives the largest that fits" +
                                 (r == 0 && vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {
    const runtime::MemoryPlan p =
        t.pool.pages != 0 ? runtime::tp_plan_pool(card, crossing, t.pool, weights[r], kv, t.path, mtp, drafter)
                          : runtime::tp_card_plan(card, crossing, t.len, weights[r], kv, t.path, mtp, drafter);
    t.spare[r] = p.total() + reserve < t.dev[r] ? t.dev[r] - p.total() - reserve : 0;
  }
  return t;
}

}  // namespace cli
