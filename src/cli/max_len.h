#pragma once
// `--max-len auto|N`, shared by b70-serve and b70-decode
// The order is forced by what each step needs:
//
//   1. parse                 before the device: "auto" or a positive integer
//   2. check_before_load     config.json's max_position_embeddings bounds an explicit N
//                            (and the 256 grid, for a CLI that prefills); auto needs it
//   3. load_len              auto loads at a small max_len - the RoPE table is the only
//                            thing load() sizes by it - because the plan needs the
//                            loaded bytes and load() needs a max_len
//   4. settle                after load, before the Engine: auto plans the largest
//                            max_len that fits and re-tables the model
//                            (loader::set_max_len); an explicit N is held to the same
//                            plan and refused with its breakdown instead of failing in
//                            an allocation later
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <format>
#include <fstream>
#include <print>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#include "kernels/kernels.h"
#include "l0/context.h"
#include "loader/loader.h"
#include "model/model_desc.h"
#include "runtime/buffers.h"
#include "runtime/capture.h"
#include "runtime/memory_plan.h"
#include "runtime/vram_bars.h"

namespace cli {

struct MaxLenArg {
  bool is_auto = true;
  uint32_t value = 0;   // the explicit N; 0 with is_auto
};

inline MaxLenArg parse_max_len(const std::string& v) {
  if (v == "auto") return {true, 0};
  if (v.empty() || v.find_first_not_of("0123456789") != std::string::npos || v.size() > 10)
    throw std::runtime_error("--max-len expects auto or a positive integer, got '" + v + "'");
  const unsigned long long n = std::stoull(v);
  if (n > 0xFFFFFFFFull) throw std::runtime_error("--max-len is out of range: " + v);
  if (n == 0) throw std::runtime_error("--max-len 0 is not a model length");
  return {false, static_cast<uint32_t>(n)};
}

// Step 2. `trained` is loader::trained_context(snapshot) (0 = not declared).
// `require_quantum`: the CLI prefills, and the L0 prefill backends need max_len % 256
// - refused here rather than at the first request.
inline void check_before_load(const MaxLenArg& a, uint32_t trained, bool require_quantum) {
  if (a.is_auto) {
    if (trained == 0)
      throw std::runtime_error("--max-len auto plans under config.json's max_position_embeddings,"
                               " and this checkpoint declares none: give --max-len N");
    return;
  }
  if (trained != 0 && a.value > trained)
    throw std::runtime_error("--max-len " + std::to_string(a.value) + " exceeds the trained context " +
                             std::to_string(trained) + " (config.json max_position_embeddings)");
  if (require_quantum && a.value % runtime::kMaxLenQuantum != 0)
    throw std::runtime_error("--max-len " + std::to_string(a.value) + " is not a multiple of " +
                             std::to_string(runtime::kMaxLenQuantum) +
                             " (the L0 prefill backends' grid)");
}

// Step 3: the max_len to hand loader::load().
inline uint32_t load_len(const MaxLenArg& a, uint32_t trained) {
  if (!a.is_auto) return a.value;
  return trained != 0 && trained < runtime::kMinAutoMaxLen ? trained : runtime::kMinAutoMaxLen;
}

// What the engine's prefill will allocate (runtime::PrefillPath): `prefill` false for a
// decode-only b70-decode run; the backend the engine will run (set_prefill_backend, else
// the default, l0).
inline runtime::PrefillPath prefill_path(bool prefill, runtime::PrefillBackend backend) {
  return {prefill, backend};
}

// On a dense model l0-int8 runs on the int8 context - its attention scores read the int8 keys - so it turns
// `--kv-cache int8` on and refuses an explicit bf16. `dense`: the checkpoint is not a MoE model
// (cli::int8_context_model). Returns the KV cache form to run.
inline runtime::KvCache int8_pass_kv(runtime::PrefillBackend backend, bool dense, const std::string& kv_cache_flag,
                                     runtime::KvCache kv) {
  if (backend != runtime::PrefillBackend::L0Int8 || !dense) return kv;
  if (!kv_cache_flag.empty() && runtime::parse_kv_cache(kv_cache_flag.c_str()) != runtime::KvCache::Int8)
    throw std::runtime_error("--prefill-backend l0-int8 runs on the int8 context (its attention reads the int8 KV "
                             "cache); drop --kv-cache bf16, or use the bf16 prompt pass (--prefill-backend l0)");
  return runtime::KvCache::Int8;
}

// A MoE model's l0-int8 (W4A8 experts) beside the int8 KV cache compounds two roundings, which changes tool calls that
// copy exact text from a long prompt - so it is refused there.
inline void check_int8_prefill_kv8(runtime::PrefillBackend backend, runtime::KvCache kv, bool dense) {
  if (backend == runtime::PrefillBackend::L0Int8 && kv == runtime::KvCache::Int8 && !dense)
    throw std::runtime_error("--prefill-backend l0-int8 does not run with --kv-cache int8 on this model: the two "
                             "roundings together change tool calls that copy exact text from a long prompt; use the "
                             "bf16 prompt pass (--prefill-backend l0) or the bf16 cache");
}

// The startup notice while the int8 prompt pass is on, for each model: its speed against the bf16 pass (docs/benchmarks.md)
// and what it changes. The copies: 12 tool calls a model that write about 500 ids of a file back from prompts of 3k to
// 32k ids, on two cards, counted over the ids the bf16 pass copies right. The line ranges: 48 calls more on prompts of 8k
// ids, read to the end of the first line they copy.
inline std::string int8_prefill_text(std::string_view model) {
  struct Int8Pass {
    std::string_view model, faster, copies;
  };
  static constexpr Int8Pass kModels[] = {
      {"Qwen3.8-27B", "62 to 76 %", "of 6,504 ids copied from a file into tool calls it got 1 wrong, the first space of a copy"},
      {"Qwen4-35B-A3B", "16 to 22 %", "of 6,505 ids copied from a file into tool calls it got none wrong"},
      {"Qwen3.8-Flash-Next", "22 to 26 %",
       "of 6,499 ids copied from a file into tool calls it got 2 wrong, the start of one copy and one digit of a hash; asked for "
       "48 line ranges of a file, it began at the right line in 31 calls, as many as the bf16 pass"},
      {"Inkling 2 Mini", "3 to 34 %", "of 6,170 ids copied from a file into tool calls it got none wrong"},
      {"Muse Glimmer 1.5", "47 to 92 %", "of 5,035 ids copied from a file into tool calls it got 1 wrong, which ends a copy early"},
  };
  Int8Pass at{model, "", "what it changes is not measured"};
  for (const Int8Pass& m : kModels)
    if (m.model == model) at = m;
  return std::format("the int8 prompt pass is on: it reads prompts {}{}faster than the bf16 pass and is less exact. On {} {}. "
                     "For full quality, use the default bf16 pass (--prefill-backend l0)", at.faster,
                     at.faster.empty() ? "" : " ", model, at.copies);
}
// Printed once, with the startup lines.
inline void notice_int8_prefill(runtime::PrefillBackend backend, std::string_view model) {
  if (backend == runtime::PrefillBackend::L0Int8) std::print(stderr, "{}\n", int8_prefill_text(model));
}

// `--kv-cache bf16|int8` (default runtime::default_kv_cache(): B70_KV_CACHE, unset
// = bf16). int8 decodes through attention v2's kv8 twin and prefills through the flash
// attention.
inline runtime::KvCache parse_kv_cache_arg(const std::string& v) {
  return runtime::parse_kv_cache(v.c_str());
}

// What a refusal adds when the vision tower takes `vision_bytes` of card 0: where some of the context went.
inline std::string tower_note(size_t vision_bytes) {
  if (vision_bytes == 0) return "";
  return " The vision tower holds " + std::format("{:.2f}", double(vision_bytes) / 1e9) +
         " GB of card 0; --vision off gives it back.";
}

// Step 4's plan, device-free (settle's; qwen_vision_plan_test runs it): the max_len a card serves beside `weights`
// (the loaded bytes without the RoPE table) on `device` bytes - auto the largest that fits up to `trained`, an
// explicit one held to the same plan and refused with its breakdown. `vision_bytes`: the vision tower on this card
// (--vision; 0 on a card without it), held like the reserve.
inline uint32_t served_max_len(const model::ModelDesc& d, bool mtp, size_t weights, size_t device, size_t reserve_bytes,
                               uint32_t trained, const MaxLenArg& a, const runtime::PrefillPath& path,
                               runtime::KvCache kv, const runtime::DrafterPlan& drafter, size_t vision_bytes = 0) {
  reserve_bytes += vision_bytes;
  if (a.is_auto) {
    const uint32_t fit = runtime::max_len_that_fits(d, mtp, weights, device, reserve_bytes, trained, path, kv, drafter);
    if (fit == 0)
      throw std::runtime_error(
          "--max-len auto: not even " + std::to_string(runtime::kMinAutoMaxLen) +
          " positions fit - " +
          runtime::describe(runtime::plan(d, runtime::kMinAutoMaxLen, mtp, weights, path, kv, drafter),
                            device, reserve_bytes) + tower_note(vision_bytes));
    return fit;
  }
  const runtime::MemoryPlan p = runtime::plan(d, a.value, mtp, weights, path, kv, drafter);
  if (p.total() + reserve_bytes > device) {
    const uint32_t cap = trained != 0 ? trained : a.value;
    const uint32_t fit =
        cap < runtime::kMaxLenQuantum
            ? 0
            : runtime::max_len_that_fits(d, mtp, weights, device, reserve_bytes, cap, path, kv, drafter);
    throw std::runtime_error(
        "--max-len " + std::to_string(a.value) + " does not fit: " +
        runtime::describe(p, device, reserve_bytes) + ". The largest that fits is " +
        std::to_string(fit) + " (--max-len auto)" + (vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
  }
  return a.value;
}

// Step 4. Returns the max_len the Engine is built with; `m` is re-tabled to it for auto.
// Prints the choice and the plan's breakdown to stderr. `kv`: the KV cache's
// form - its KV term (and the MTP head's) is planned in it, so int8 roughly doubles what
// auto can give the context. `drafter` (`--spec dflash`): the DFlash drafter's
// term (runtime::dflash::drafter_plan - its weights and buffers, and the engine's verify
// slots and prefill taps for it); empty without one. `vision_bytes` as served_max_len's.
inline uint32_t settle(l0::Context& ctx, loader::LoadedModel& m, const MaxLenArg& a,
                       size_t reserve_bytes, const runtime::PrefillPath& path,
                       runtime::KvCache kv = runtime::default_kv_cache(),
                       const runtime::DrafterPlan& drafter = {}, size_t vision_bytes = 0) {
  const model::ModelDesc& d = *m.desc;
  const bool mtp = m.mtp != nullptr;
  const size_t weights = m.report.total() - m.report.rope_bytes;
  const size_t device = ctx.memory_bytes();
  const double gb = 1e9;
  const uint32_t len =
      served_max_len(d, mtp, weights, device, reserve_bytes, m.trained_max_len, a, path, kv, drafter, vision_bytes);
  reserve_bytes += vision_bytes;
  if (a.is_auto) {
    loader::set_max_len(ctx, m, len);
    std::print(stderr,
               "max_len: auto -> {:d} (the largest multiple of {:d} that fits {:.3f} GB with a {:.3f} GB"
               " reserve; trained context {:d})\n",
               len, runtime::kMaxLenQuantum, device / gb, reserve_bytes / gb, m.trained_max_len);
  } else {
    std::print(stderr, "max_len: {:d} (--max-len)\n", len);
  }
  std::print(stderr, "{}\n",
             runtime::describe(runtime::plan(d, len, mtp, weights, path, kv, drafter), device,
                               reserve_bytes)
                 .c_str());
  return len;
}

// settle_pool's plan, device-free (as served_max_len): the KV page pool `seqs` > 1 requests share on a card -
// runtime::pool_that_fits up to the trained context (auto) or the explicit --max-len, refused when not even the
// smallest pool fits or the pool cannot hold one request of the explicit length.
inline runtime::PoolShape served_pool(const model::ModelDesc& d, uint32_t seqs, bool mtp, size_t weights, size_t device,
                                      size_t reserve_bytes, uint32_t trained, const MaxLenArg& a,
                                      const runtime::PrefillPath& path, runtime::KvCache kv,
                                      const runtime::DrafterPlan& drafter, size_t vision_bytes = 0) {
  reserve_bytes += vision_bytes;
  const uint32_t limit = a.is_auto ? trained : a.value;   // check_before_load: auto has a trained context
  const std::string beside = " with --max-num-seqs " + std::to_string(seqs);
  const runtime::PoolShape s =
      runtime::pool_that_fits(d, seqs, mtp, weights, device, reserve_bytes, limit, path, kv, drafter);
  if (s.pages == 0) {
    const uint32_t least = std::min(runtime::kMinAutoMaxLen, limit / runtime::kMaxLenQuantum * runtime::kMaxLenQuantum);
    throw std::runtime_error(
        "not even " + std::to_string(least) + " positions of KV fit" + beside + " - " +
        runtime::describe(runtime::plan_pool(d, {seqs, runtime::kv_pages(least), least}, mtp, weights, path, kv, drafter),
                          device, reserve_bytes) +
        ". A smaller --max-num-seqs" + (vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
  }
  if (!a.is_auto && s.cap < a.value)
    throw std::runtime_error("--max-len " + std::to_string(a.value) + " does not fit" + beside + ": the KV left beside " +
                             std::to_string(seqs) + " requests' state holds " + std::to_string(s.positions()) +
                             " positions. --max-len auto, at most " + std::to_string(s.cap) +
                             ", or a smaller --max-num-seqs" +
                             (vision_bytes != 0 ? "." + tower_note(vision_bytes) : ""));
  return s;
}

// Step 4 under --max-num-seqs with the KV page pool: a card's `seqs` > 1 sequences share the pages left
// beside their fixed state (runtime::pool_that_fits). --max-len auto lets one request use the whole pool (up to the
// trained context); an explicit --max-len L caps a request at L and is refused when the pool cannot hold one request
// of L. `m` is re-tabled at the pool's positions (runtime::Engine's max_len; every sequence counts from 0 up to the
// cap). Prints the pool's line and the plan's breakdown like settle().
inline runtime::PoolShape settle_pool(l0::Context& ctx, loader::LoadedModel& m, const MaxLenArg& a, uint32_t seqs,
                                      size_t reserve_bytes, const runtime::PrefillPath& path, runtime::KvCache kv,
                                      const runtime::DrafterPlan& drafter = {}, size_t vision_bytes = 0) {
  const model::ModelDesc& d = *m.desc;
  const bool mtp = m.mtp != nullptr;
  const size_t weights = m.report.total() - m.report.rope_bytes;
  const size_t device = ctx.memory_bytes();
  const runtime::PoolShape s = served_pool(d, seqs, mtp, weights, device, reserve_bytes, m.trained_max_len, a, path,
                                           kv, drafter, vision_bytes);
  std::print(stderr, "kv pool: {:d} pages of {:d} ({:d} tokens) shared by {:d} requests; one request up to {:d}{}\n",
             s.pages, runtime::kKvPage, s.positions(), seqs, s.cap, a.is_auto ? "" : " (--max-len)");
  loader::set_max_len(ctx, m, uint32_t(s.positions()), s.cap);   // the engine's max_len: the pool; a request <= the cap
  std::print(stderr, "{}\n",
             runtime::describe(runtime::plan_pool(d, s, mtp, weights, path, kv, drafter), device,
                               reserve_bytes + vision_bytes).c_str());
  return s;
}

// the prefill chunk cap (2048, 4096, 8192 or 16384), in two steps around settle().
//
//   asked = runtime::prefill_chunk_cap_for(--prefill-chunk C, desc)   0 when no C was given;
//                                                                     refuses C > 16384
//   path.chunk_cap = planned_chunk_cap(asked)    what settle() plans max_len at
//   max_len = settle(..., path, ...)
//   cap = settle_chunk_cap(..., max_len, path, ..., asked)   what the engine is given
//
// An asked cap (b70-decode's --prefill-chunk) is planned and kept as it is: an explicit 4096
// shortens what auto gives the context. With nothing asked, every model plans context first
// - max_len (and every request slot) is planned
// at 2048 and 4096 is taken only when the plan at those lengths has room for it
// (runtime::prefill_chunk_cap_that_fits, or runtime::plan_pool beside --max-num-seqs). Qwen3.8's
// hooked prefill runs its chunks to the prompt's end on both prompt passes (runtime/prefill_chunks.h),
// so on one card a prefix-cache hit after a turn restarts at most one chunk back (4095 rows at 4096). There is no
// environment variable for it: the engine side chooses. On the int8 pass an explicit --max-len takes 8192 or 16384
// rows where kWideSlabRoom stays free (runtime::prefill_chunk_cap_that_fits, tp_chunk_cap_that_fits).
//
// --max-len auto on one card is the exception, on either prompt pass (l0, l0-int8): it plans at 4096 (the
// three-argument form below), whose prompts are faster, for a shorter context. An explicit --max-len N keeps the
// context first: 4096 only when it fits beside N. Kolibri-1 and Flash-Next settle elsewhere. Qwen3.8's two-card
// servers plan 4096 too for one request (b70_serve.cc; tp keeps the full 262,144 context at it, tp_plan_test).
// Both passes run the 4096-row chunks to a prompt's end: the int8 pass's weights are requantised once a chunk.
inline uint32_t planned_chunk_cap(uint32_t asked) {
  return asked != 0 ? asked : runtime::PrefillScratchDims::kCDefault;
}
// The same, with the model checked (an asked cap was checked by prefill_chunk_cap_for already;
// the default 2048 every model runs).
inline uint32_t planned_chunk_cap(uint32_t asked, const model::ModelDesc& d) {
  const uint32_t cap = planned_chunk_cap(asked);
  runtime::check_prefill_chunk_cap(d, cap);
  return cap;
}
// The same for a one-card settle (one engine, its slots or its page pool; b70-serve, --parallel replica's cards,
// b70-decode): `a` decides the rule above, on either prompt pass.
inline uint32_t planned_chunk_cap(uint32_t asked, const model::ModelDesc& d, const MaxLenArg& a) {
  if (asked != 0 || !a.is_auto) return planned_chunk_cap(asked, d);
  runtime::check_prefill_chunk_cap(d, runtime::PrefillScratchDims::kCMax);
  return runtime::PrefillScratchDims::kCMax;
}
// settle_chunk_cap's choice, device-free (as served_max_len): the chunk cap the engine runs at `max_len` (one
// request's, or the pool's positions beside `pool`) - an asked one as it is, else the widest whose plan fits beside the
// reserve and `vision_bytes`.
inline uint32_t served_chunk_cap(const model::ModelDesc& d, bool mtp, size_t weights, size_t device,
                                 size_t reserve_bytes, uint32_t max_len, const runtime::PrefillPath& path,
                                 runtime::KvCache kv, const runtime::DrafterPlan& drafter, uint32_t asked,
                                 const runtime::PoolShape* pool = nullptr, size_t vision_bytes = 0) {
  if (!path.prefill || asked != 0) return path.chunk_cap;
  reserve_bytes += vision_bytes;
  if (!pool)
    return runtime::prefill_chunk_cap_that_fits(d, mtp, weights, device, reserve_bytes, max_len, path, kv, drafter);
  runtime::PrefillPath wide = path;   // the sequences' plan, not one request's alone
  wide.chunk_cap = runtime::PrefillScratchDims::kCMax;
  return runtime::plan_pool(d, *pool, mtp, weights, wide, kv, drafter).total() + reserve_bytes <= device
             ? runtime::PrefillScratchDims::kCMax
             : runtime::PrefillScratchDims::kCDefault;
}

// The device memory the plan at `at`'s chunk cap leaves free on `device` beside the reserve and the vision tower's
// `vision_bytes` (device-free, as served_chunk_cap): the prompt pass's resident slabs' budget
// (Engine::set_prefill_resident_budget). `max_len` and `pool` as served_chunk_cap's.
inline size_t served_spare(const model::ModelDesc& d, bool mtp, size_t weights, size_t device, size_t reserve_bytes,
                           uint32_t max_len, const runtime::PrefillPath& at, runtime::KvCache kv,
                           const runtime::DrafterPlan& drafter, const runtime::PoolShape* pool = nullptr,
                           size_t vision_bytes = 0) {
  const runtime::MemoryPlan p = pool ? runtime::plan_pool(d, *pool, mtp, weights, at, kv, drafter)
                                     : runtime::plan(d, max_len, mtp, weights, at, kv, drafter);
  const size_t used = p.total() + reserve_bytes + vision_bytes;
  return used < device ? device - used : 0;
}

// `max_len`: one request's, as settle() gave it (the pool's positions beside `pool`).
// Prints the card's VRAM chart (runtime/vram_bars.h) at the cap chosen; `card` of `cards` names it (--parallel replica
// settles each card on its own).
// Returns `path` at the cap chosen: the engine is given it (set_prefill_chunk_cap).
// `pool`: the KV page pool settle_pool gave (--max-num-seqs N) - every plan here is then plan_pool's at it.
// `spare`: set to the device memory the plan at the cap chosen leaves free (Engine::set_prefill_resident_budget).
// `vision_bytes` as served_max_len's.
inline runtime::PrefillPath settle_chunk_cap(l0::Context& ctx, const loader::LoadedModel& m,
                                             uint32_t max_len, size_t reserve_bytes,
                                             const runtime::PrefillPath& path, runtime::KvCache kv,
                                             const runtime::DrafterPlan& drafter, uint32_t asked, uint32_t card = 0,
                                             uint32_t cards = 1, const runtime::PoolShape* pool = nullptr,
                                             size_t* spare = nullptr, size_t vision_bytes = 0) {
  const size_t weights = m.report.total() - m.report.rope_bytes;
  const uint32_t cap = served_chunk_cap(*m.desc, m.mtp != nullptr, weights, ctx.memory_bytes(), reserve_bytes, max_len,
                                        path, kv, drafter, asked, pool, vision_bytes);
  const char* why = asked != 0 ? "--prefill-chunk" : nullptr;
  if (path.prefill && why == nullptr) {
    // planned_chunk_cap's rule for auto: the context was sized for 4096 (so it fits), and the line says so.
    const bool sized = path.chunk_cap == runtime::PrefillScratchDims::kCMax;
    why = sized ? path.backend == runtime::PrefillBackend::L0Int8
                      ? "the context was sized for 4096-row chunks, the faster prompt pass; an explicit --max-len "
                        "gives the longer context"
                      : "the context was sized for 4096-row chunks, the faster prompt pass; --prefill-backend l0-int8 "
                        "(the int8 cache) or two cards give the longer context"
          : cap >= runtime::PrefillScratchDims::kCMax ? "the plan at this max_len has room for it"
                                                      : "4096 would not fit beside this max_len";
  }
  if (path.prefill && why) std::print(stderr, "prefill chunk cap: {:d} ({})\n", cap, why);   // the default says nothing
  runtime::PrefillPath at = path;
  at.chunk_cap = cap;
  const runtime::MemoryPlan p = pool ? runtime::plan_pool(*m.desc, *pool, m.mtp != nullptr, weights, at, kv, drafter)
                                     : runtime::plan(*m.desc, max_len, m.mtp != nullptr, weights, at, kv, drafter);
  std::print(stderr, "{}",
             runtime::vram_block({runtime::vram_parts(p, runtime::vram_state_name(p), "DFlash drafter"),
                                  reserve_bytes + vision_bytes, ctx.memory_bytes()},
                                 card, cards, runtime::vram_utf8()));
  if (spare)
    *spare = served_spare(*m.desc, m.mtp != nullptr, weights, ctx.memory_bytes(), reserve_bytes, max_len, at, kv,
                          drafter, pool, vision_bytes);
  return at;
}

}  // namespace cli
