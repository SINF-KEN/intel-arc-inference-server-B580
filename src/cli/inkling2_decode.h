#pragma once
#include <algorithm>
#include <format>
#include <print>
#include <string>
#include <string_view>
#include "cli/max_len.h"
#include "runtime/inkling2/inkling2_sizes.h"

namespace cli::inkling2 {

// The flags a refused context's message names: the smaller cache, and both cards with it.
inline constexpr std::string_view kInt8CacheFlag = "--kv-cache int8", kTwoCardFlags = "--parallel tp --kv-cache int8";

inline bool is_inkling2(const std::string& path) {
  try {
    const auto dir = loader::resolve_snapshot(path);
    return model::is_inkling2_model_type(loader::model_type_of(loader::read_json(dir + "config.json")));
  } catch (const std::exception&) {
    return false;   // the chosen loader reports a bad path or config
  }
}

using cli::tower_note;   // (cli/max_len.h: the Qwen family's refusals say it too)

// The refusal for a --max-len one card cannot hold: what fits, and with the bf16 cache whether the int8 one would.
inline std::string no_fit(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& w, size_t capacity,
                          size_t reserve, bool draft, uint32_t chunk, uint32_t length, bool kv8,
                          bool int8_pass = false) {
  const uint32_t bf16 = runtime::inkling2::max_len_that_fits(d, w, capacity, reserve, draft, chunk, false);
  const uint32_t int8 = runtime::inkling2::max_len_that_fits(d, w, capacity, reserve, draft, chunk, true, int8_pass);
  std::string msg = "Inkling does not fit one card at --max-len " + std::to_string(length) + " with the " +
                    (kv8 ? "int8" : "bf16") + " KV cache. ";
  if (!kv8 && int8 >= length)
    return msg + "Add " + std::string(kInt8CacheFlag) + " (it holds up to " + std::to_string(int8) +
           " positions) or use --max-len " +
           std::to_string(bf16) + " or less.";
  return msg + "Use --max-len auto or at most " + std::to_string(kv8 ? int8 : bf16) + ".";
}

// The served context on one card of `capacity` bytes: --max-len auto the planner's largest fit
// (at most the trained context), an explicit one checked; what does not fit is refused with what does. `replica`
// plans this on each card. `int8_pass`: the int8 prompt pass (on the int8 cache). `vision_bytes`: the vision tower's
// weights and scratch on this card (the embedding's, where an image is encoded; 0: none) - held like the reserve.
inline uint32_t served_max_len(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& w, size_t capacity,
                               size_t reserve, MaxLenArg length, bool draft, uint32_t chunk, bool kv8,
                               bool int8_pass = false, size_t vision_bytes = 0) {
  reserve += vision_bytes;   // (no_fit and the check below plan against what the tower leaves)
  uint32_t len = length.value;
  if (length.is_auto)
    len = std::min(model::Inkling2Desc::trained_max_len,
                   runtime::inkling2::max_len_that_fits(d, w, capacity, reserve, draft, chunk, kv8, int8_pass));
  if (len == 0 || capacity <= reserve ||
      runtime::inkling2::sizes(d, w, len, draft, chunk, kv8, int8_pass).memory().total() > capacity - reserve)
    throw std::runtime_error(no_fit(d, w, capacity, reserve, draft, chunk, len ? len : length.value, kv8, int8_pass) +
                             tower_note(vision_bytes));
  return len;
}

// --max-num-seqs N (Inkling's limits, before the device): one card up to kMaxSeqs requests (each beyond the first
// costs ~0.7 GB of window rings, and a step carries up to kStepRows rows), `replica` 2..2 kMaxSeqs (a pool a card; 2 is one
// request a card), `tp` up to kMaxTpSeqs on one pool over both cards. Several
// requests draft with the DFlash 2 drafter (or none): DSpark (`--spec mtp`) keeps one request.
inline void check_seqs(const std::string& parallel, uint32_t seqs, const std::string& spec) {
  namespace ri = runtime::inkling2;
  const std::string n = "--max-num-seqs " + std::to_string(seqs) + ": ";
  // a pair's requests share its KV page pool (served_tp_pool: two or more), so one a pair is not a replica-tp plan
  if (parallel == "replica-tp" && seqs < 3)
    throw std::runtime_error(n + "--parallel replica-tp serves each pair's requests on its KV page pool, two or more a "
                             "pair, so 3 to " + std::to_string(2 * ri::kMaxTpSeqs) + " requests; for " +
                             std::to_string(seqs) + ", --parallel tp or replica");
  if (seqs <= 1) return;
  if (parallel == "tp" && seqs > ri::kMaxTpSeqs)
    throw std::runtime_error(n + "--parallel tp serves at most " + std::to_string(ri::kMaxTpSeqs) +
                             " requests at once");
  if (parallel == "replica" && seqs > 2 * ri::kMaxSeqs)
    throw std::runtime_error(n + "--parallel replica serves at most " + std::to_string(2 * ri::kMaxSeqs) +
                             " requests at once (" + std::to_string(ri::kMaxSeqs) + " a card)");
  if (parallel == "1" && seqs > ri::kMaxSeqs)
    throw std::runtime_error(n + "one card serves at most " + std::to_string(ri::kMaxSeqs) + " requests at once (each "
                             "beyond the first holds 0.7 GB of window rings); two cards serve up to " +
                             std::to_string(2 * ri::kMaxSeqs) + " (--parallel replica or tp)");
  if (spec == "mtp")
    throw std::runtime_error(n + "the DSpark drafter (--spec mtp) serves one request at a time; several requests draft "
                             "with the DFlash 2 drafter (--spec dflash or auto) or none (--spec off)");
}

// The KV page pool of `seqs` requests on one card of `capacity` bytes (each card under `replica`): --max-len auto lets
// one request grow to the whole pool (up to the trained context), an explicit --max-len is each request's cap, and a
// cap the pool cannot give one request is refused with what does: the int8 cache's reach, or tp's with it.
// `vision_bytes` as served_max_len's.
inline runtime::PoolShape served_pool(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& w,
                                      size_t capacity, size_t reserve, MaxLenArg length, uint32_t seqs, bool draft,
                                      uint32_t chunk, bool kv8, bool int8_pass = false, size_t vision_bytes = 0) {
  namespace ri = runtime::inkling2;
  reserve += vision_bytes;
  const uint32_t limit = length.is_auto ? model::Inkling2Desc::trained_max_len : length.value;
  const auto pool = ri::pool_that_fits(d, w, seqs, capacity, reserve, limit, draft, chunk, kv8, int8_pass);
  if (pool.pages != 0 && (length.is_auto || pool.cap >= length.value)) return pool;
  std::string msg = "Inkling with " + std::to_string(seqs) + " requests on one card cannot hold one request of " +
                    std::to_string(length.value) + " positions with the " + (kv8 ? "int8" : "bf16") +
                    " KV cache (its pool: " + std::to_string(pool.cap) + "). ";
  if (!kv8) {
    const auto int8 = ri::pool_that_fits(d, w, seqs, capacity, reserve, limit, draft, chunk, true, int8_pass);
    if (int8.pages != 0 && int8.cap >= length.value)
      throw std::runtime_error(msg + "Add " + std::string(kInt8CacheFlag) + " (one request up to " +
                               std::to_string(int8.cap) +
                               ") or use --max-len " + std::to_string(pool.cap) + " or less." +
                               tower_note(vision_bytes));
  }
  const uint32_t tp_seqs = std::min(seqs, ri::kMaxTpSeqs);
  const auto tp = ri::tp_pool_that_fits(d, w, tp_seqs, capacity, reserve - vision_bytes, limit, draft, chunk, true,
                                        int8_pass, vision_bytes);
  if (tp.pages != 0 && tp.cap >= length.value)
    msg += "Two cards hold it: " + std::string(kTwoCardFlags) + " (one request up to " + std::to_string(tp.cap) + "). ";
  throw std::runtime_error(msg + "Use --max-len auto or at most " + std::to_string(pool.cap) + "." +
                           tower_note(vision_bytes));
}

// `--parallel tp`'s pool of `seqs` requests split by heads over both cards (`capacity`: the smaller card's).
// `vision_bytes`: the tower on card 0, which leaves it less of the pool.
inline runtime::PoolShape served_tp_pool(const model::Inkling2Desc& d, const loader::Inkling2WeightLayout& w,
                                         size_t capacity, size_t reserve, MaxLenArg length, uint32_t seqs, bool draft,
                                         uint32_t chunk, bool kv8, bool int8_pass = false, size_t vision_bytes = 0) {
  namespace ri = runtime::inkling2;
  const uint32_t limit = length.is_auto ? model::Inkling2Desc::trained_max_len : length.value;
  const auto pool =
      ri::tp_pool_that_fits(d, w, seqs, capacity, reserve, limit, draft, chunk, kv8, int8_pass, vision_bytes);
  if (pool.pages != 0 && (length.is_auto || pool.cap >= length.value)) return pool;
  std::string msg = "Inkling with " + std::to_string(seqs) + " requests on two cards (tp) cannot hold one request of " +
                    std::to_string(length.value) + " positions with the " + (kv8 ? "int8" : "bf16") +
                    " KV cache (its pool: " + std::to_string(pool.cap) + "). ";
  if (!kv8) {
    const auto int8 =
        ri::tp_pool_that_fits(d, w, seqs, capacity, reserve, limit, draft, chunk, true, int8_pass, vision_bytes);
    if (int8.pages != 0 && int8.cap >= length.value)
      throw std::runtime_error(msg + "Add " + std::string(kInt8CacheFlag) + " (one request up to " +
                               std::to_string(int8.cap) +
                               ") or use --max-len " + std::to_string(pool.cap) + " or less." +
                               tower_note(vision_bytes));
  }
  throw std::runtime_error(msg + "Use --max-len auto or at most " + std::to_string(pool.cap) + "." +
                           tower_note(vision_bytes));
}

// tp: both cards' plans under `--parallel tp`.
inline int plan(const std::string& path, MaxLenArg length, const std::string& spec, bool kv8, bool tp) {
  if (spec != "auto" && spec != "off" && spec != "mtp")
    throw std::runtime_error("Inkling --plan accepts --spec auto, mtp or off");
  const loader::Inkling2Checkpoint checkpoint(path);
  const auto& d = checkpoint.desc();
  const auto& w = checkpoint.layout();
  const bool draft = spec != "off" && checkpoint.has_drafter();
  constexpr size_t capacity = 32'000'000'000ull;
  constexpr size_t reserve = size_t(runtime::kDefaultReserveGb * 1e9);
  if (tp) {
    // A card holds half of every visit's heads and of every expert and half of the drafter (its layers, its head and
    // fold's rows), the rest of the walk and the head whole; two all-reduces a visit (96 a token), 13 a draft pass.
    if (length.is_auto) length.value = runtime::inkling2::tp_max_len_that_fits(d, w, capacity, reserve, draft, 0, kv8);
    const auto cards = runtime::inkling2::tp_sizes(d, w, std::max(length.value, 1u), draft, 0, kv8);
    if (length.value == 0 || cards[0].memory().total() > capacity - reserve ||
        cards[1].memory().total() > capacity - reserve)
      throw std::runtime_error("Inkling does not fit two 32 GB cards at this --max-len. Use --max-len auto.");
    std::println("Inkling 2 Mini on two cards (tp: half of every visit's heads and experts a card), max_len {}, "
                 "drafter {} (split over both cards), KV cache {}, 96 all-reduces a token",
                 length.value, draft ? "on" : "off", kv8 ? "int8 (the full-attention visits)" : "bf16");
    for (uint32_t i = 0; i < 2; ++i)
      std::println("{}", runtime::format_memory(("card " + std::to_string(i) + ", 32 GB estimate").c_str(),
                                                cards[i].memory(), capacity));
    return 0;
  }
  if (length.is_auto)
    length.value = runtime::inkling2::max_len_that_fits(d, w, capacity, reserve, draft, 0, kv8);
  if (length.value == 0)
    throw std::runtime_error("Inkling cannot fit the minimum context on one 32 GB card");
  const auto m = runtime::inkling2::sizes(d, w, length.value, draft, 0, kv8).memory();
  if (m.total() > capacity - reserve) throw std::runtime_error(no_fit(d, w, capacity, reserve, draft, 0, length.value, kv8));
  std::println("Inkling 2 Mini, max_len {}, drafter {}, KV cache {}", length.value, draft ? "on" : "off",
               kv8 ? "int8 (the full-attention visits)" : "bf16");
  std::println("{}", runtime::format_memory("32 GB card estimate", m, capacity));
  return 0;
}

}  // namespace cli::inkling2
