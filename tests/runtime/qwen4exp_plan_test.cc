// Qwen3.8-Flash-Next's memory plan as device-free arithmetic (runtime/qwen4exp/
// qwen4exp_sizes.h). Host only. Every number is DERIVED from the descriptor and the loader's formulas
// (loader/qwen4exp_layout.h); the test asserts the formulas and prints the values:
//
//   1. the persistent sizes: KV + indexer keys a position, the GDN state of 36 layers, a 262144-position plan,
//      the PLE state on the PLE layer's device only, empty groups one line;
//   2. layers_that_fit at 32768 / 131072 with the int8 head, one 32.53 GB card
//      and the default reserve: N fits and N + 1 does not;
//   3. require_fits: the full model refused on one card naming the tier plan, --layers 38 refused on
//      one card naming its bytes, the synthetic's N = 4 planned on one card;
//   5. max_len_that_fits, describe's text, the host PLE table's bytes;
//   6. The decode list's launch counts (791 at 48 layers on one card, the
//      injected run, the synthetic's 75), the decode scratch at 262144 (the score row is the term that scales),
//      the plan with the scratch at --layers 18 at 32768, the full model refused;
//   7. The routed-expert budget (expert_budget) - for the published 48 layers, one 32.53 GB
//      card, the default reserve, the int8 head, max_len 4096 / 32768 / 131072 / 262144,
//      with and without the MTP head and the prefill scratch: non_routed + the device's routed blocks == plan()'s
//      total byte for byte, cache = capacity - reserve - non_routed (0 below), f = min(1, sum(cache) / routed_total).
//      Every case prints `budget-json {...}`; `--budget-json FILE` also writes them to FILE, one a line (the
//      projection's input, tools/oracle/offload_curve.py project).
//   8. The tensor-parallel form (q4_tp_card, tp_plan, tp_expert_budget) - each card's layer bytes
//      the one-card layer's with every split part halved (the hyper-connections, router, indexer, small blocks and PLE
//      whole), a token's reads a card (D, R) against the derivation (2.53 / 0.627 GB), and for both replication forms
//      (the MTP head on both cards; the head on card 1 - the embedding in host RAM either way) at the bench's and
//      the server's configurations: each card's plan, cache, resident count a layer and f, the pinned total.
//   9. The 4096-row prefill scratch's cost (pf_chunk_choice) - one card and tp at the default settings.
//   10. The DFlash drafter's rows under --spec dflash - one card and tp: the plan carries
//       the drafter's weights and buffers (not the MTP head's) and the 8-row lists' verify rows, the total is the sum
//       of the parts it lists, and the
//       expert budget's cache on the drafter's card drops by them (f and the experts that fit before / after).
//   11. Startup's planning at every prompt-pass scratch: one card (one_card_chunk_choice, 8192 rows on the int8 pass
//       only) and tp, --prefill-backend l0 and l0-int8 crossed with
//       --kv-cache bf16 and int8, max_len 65536 / 98304 / 131072, plain and with the MTP head - b70-decode / b70-serve's
//       chunk choice (tp_chunk_choice, the 8192-row budget up to 98304 when host memory holds its tier, else
//       the 4096-row one) and the plan and budget at the rows it picks,
//       and at every wide scratch a --prefill-chunk can ask for; none may throw.
//   12. The read ahead: one card and tp, both passes and KV forms, 65536 and 131072, the MTP head or the DFlash
//       drafter - its two buffers hold each device's misses a layer under the tier at the rows startup picks, and the
//       plan with that tier fits.
//   13. The prompt pass's widths a shape set is built at: no chunk wider than the widest whose binaries exist.
//   14. Several requests on the KV page pool (--max-num-seqs 2..16): the pool's pages and bytes on each device (every
//       request's K / V, scales and keys at the cap, the table), a request's own state, the plan's kv the pool's plus
//       each request's tails; paged_kv_runs over a scattered table (every piece inside one page, the host order and
//       bytes kv_runs'); and every mode the requests run in - one card (the arithmetic only: Flash-Next never fits
//       one) and tp - crossed with l0 / l0-int8, kv bf16 / int8, the MTP head or the DFlash drafter, at 2 and 4
//       requests, at 65536 and the longest --max-len auto keeps an expert cache on every card at: the plan with the
//       tier fits, none refuses to start; with the drafter its term is one request's plus a session a further request
//       and the row tables (dflash_seqs_bytes, on the drafter's card; under tp on card 0, beside its layers).
//   15. A model without a PLE layer (q4d's widths: HC low rank 640, the trained 1M): every pass and mode, 1, 4, 8 and 16
//       requests, at 65536, the longest --max-len auto's plan fits the cards at and the trained 1M: no PLE bytes, and
//       the prompt pass's down pitch and hyper-connection slabs at the 656 down rows.
//   16. Qwen4-35B-A3B from its config (q4m's widths): one card and tp x l0 / l0-int8 x kv bf16 / int8 x 1, 2, 4 and (tp) 8
//       requests with the MTP head, at 65536 and the longest auto keeps an expert cache at (up to the trained 1M): the
//       plan builds, the pool holds a request's KV at the cap, and with the tier it fits; with its DFlash 2 drafter the
//       same, and with several requests on one card the shared 16 rows' stage (Qwen4ExpEngine::build_rows), on
//       tp the row cards (Qwen4ExpTpEngine::build_rows); under tp the prompt pass's rows startup picks (the 8192-row
//       scratch up to 98304) fit with every routed expert still on the cards.
//   17. The vision tower's bytes on device 0 under Qwen4-35B-A3B's plan; under tp the prompt pass's rows startup picks
//       fit what the tower leaves.
//   18. The same for Flash-Next (out_hidden 2560): one card (--layers auto) and tp x l0 / l0-int8 x kv bf16 / int8 x
//       the MTP head or the DFlash drafter x 1, 2, 4, 8 and 16 requests (tp) at 65536 and the longest context that
//       keeps every card an expert cache: the tower's bytes come off device 0, every plan builds and fits what is left
//       (under tp at the prompt pass's rows startup picks too), the tier sized without the tower would not fit; the
//       experts moved to the host tier, the projected decode and the context lost are printed per mode.
//   In 17 and 18, b70-serve's own planner too (cli::qwen4exp::settle, the tower's bytes in DecodeArgs::vision_bytes as
//   b70-serve sets them; one card's whole model and --layers auto, tp) at --max-len auto and 65536, with the tower and
//   without: the plan it settles with the tower - context, prompt rows, layers, expert tiers - fits the cards with
//   the tower's bytes off device 0, and the one it settles without does not fit there wherever the tower moved
//   experts, rows or context (printed: how often). Under tp with card 0 19.5 GB smaller: the longest explicit
//   --max-len settled without the tower, where the tower shortens it, is refused with the tower before the load.
//   And at the flags left at their defaults there (one and two requests, the l0 pass): --max-len 262144 (started with
//   the tower or refused naming it), tp on cards 4 GB apart, --prefill-chunk 2048 and 4096, towers of 0.6 and 3 GB;
//   the plans whose tier keeps no routed expert on a card (the expert cache clamped to 0) are counted.
//   19. Several requests' prompt runs in one tp call (tp_pass_parts, Qwen4ExpTpEngine::prefill_runs' passes): every
//       part starts on the 64-position grid and ends on it or at its run's end, the parts cover each run in order and
//       fill each pass from row 0 up to its rows; a run that crosses a pass splits at the last grid point that fits
//       (3000 + 3000 rows in 4096-row passes: 1088 of the second run in the first pass, not 1096), at its snapshot
//       point inside a pass, and runs that need more than the passes are refused; 2000 calls of 2-8 runs at grid
//       starts whose rows are within the room the scheduler leaves (passes x rows less 64 a crossing) all fit.
//   16 also settles the prompt pass's resident slabs as b70-serve does (slab_case): every mode, pass, KV form, 1 and
//       the most requests (and tp's 8), the MTP head or the DFlash 2 drafter, at --max-len auto and the trained 1M - held only with
//       every routed expert on the cards and then reserved whole, the plan with its slabs fits, auto at or above
//       65536; and both sides of the rule on smaller cards (held on the smallest that keeps them, at 65536; 64 MB
//       less, auto settles without holding them, every expert still resident).
//   20. The KV page pool's growth into the expert cache (elastic_case: b70-serve's settle with the MTP head) -
//       Qwen4-35B-A3B one card and tp, Flash-Next tp, l0 / l0-int8 x kv bf16 / int8 x 1 to 16 requests at --max-len auto
//       and 65536: one request keeps a fixed pool; several get whole segments of 16 pages, borrowable down to each
//       card's floor and never past every request at the cap, and the plan with the segments fits.
//   21. Flash-Next with int3 experts and its DFlash 2 drafter under tp, l0 / l0-int8 x kv bf16 / int8, one request:
//       --max-len auto keeps every routed expert on the cards, 65536 with the bf16 KV cache.
#include <fcntl.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <format>
#include <fstream>
#include <optional>
#include <set>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

#include "check.h"
#include "fp32_operands_env.h"
#include "contract_death.h"
#include "cli/pipeline_args.h"
#include "cli/qwen4exp_decode.h"
#include "cli/qwen4exp_serve.h"
#include "common/json.h"
#include "kernels/qwen4exp_kernels.h"
#include "loader/dflash_layout.h"
#include "loader/qwen4exp_layout.h"
#include "model/dflash.h"
#include "model/qwen4exp.h"
#include "runtime/control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/vision/vision_tower.h"

namespace {

namespace rq = runtime::qwen4exp;
using model::Q4Placement;
using model::Qwen4ExpDesc;

constexpr size_t kCard = 32530000000ull;   // memory_line()'s device total
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);

template <class F>
void throws_naming(const std::string& what, F fn) {
  bool ok = false;
  try {
    fn();
  } catch (const std::exception& e) {
    ok = std::string(e.what()).find(what) != std::string::npos;
    if (!ok) std::fprintf(stderr, "threw, but without '%s': %s\n", what.c_str(), e.what());
  }
  if (!ok) std::fprintf(stderr, "expected a refusal naming '%s'\n", what.c_str());
  CHECK(ok);
}

// Flash-Next's DFlash 2 drafter (its config.json's shape), held to model::check_flash_next_dflash.
model::DFlashDesc flash_next_drafter(const Qwen4ExpDesc& d) {
  model::DFlashDesc dd;
  dd.version = 2;
  dd.layers = 5;
  dd.hidden = d.hidden;
  dd.q_heads = 32;
  dd.kv_heads = 8;
  dd.head_dim = 128;
  dd.inter = 7680;
  dd.vocab = d.vocab;
  dd.block = 8;
  dd.mask_id = 248077;
  dd.num_target_layers = d.layers;
  dd.taps = {5, 15, 25, 35, 45};
  dd.window.assign(5, 2048);
  dd.causal.assign(5, false);
  dd.conv_group = 16;
  dd.conv_taps = 2;
  dd.sel_rank = 256;
  dd.sel_top_k = 16;
  dd.eps = 1e-6f;
  dd.theta = 1e4;
  model::check_flash_next_dflash(dd);
  return dd;
}

// The Kv group's bytes of a sizes struct (gpu_state's grouping, as the plan adds them).
template <class S>
size_t gs_kv(const S& s) {
  return runtime::gpu_state::bytes(s, runtime::gpu_state::Group::Kv);
}

// A tp plan's bytes on each card of one more card at a request's 16 rows beside the drafter (a request's own, or a
// row card: Qwen4ExpTpEngine::build_rows): its scratch, state and crossings - the plan `pd` of d.seqs requests against
// d.seqs - 1, the page table's row out.
std::array<size_t, model::kQ4TpCards> tp_card_bytes(const Qwen4ExpDesc& d, const Q4Placement& pl, uint32_t L,
                                                     const model::DFlashDesc* df, loader::DraftFormat f,
                                                     const std::vector<rq::DevicePlan>& pd) {
  Qwen4ExpDesc fewer = d;
  fewer.seqs = d.seqs - 1;
  const std::vector<rq::DevicePlan> p = rq::tp_plan(fewer, pl, L, true, false, false, true, rq::kPfC, df, f);
  std::array<size_t, model::kQ4TpCards> out{};
  for (uint32_t r = 0; r < model::kQ4TpCards; ++r) {
    const Qwen4ExpDesc c = model::q4_tp_card(d, r);
    const size_t table = rq::pool_sizes(c, Q4Placement::one(c), L).page_table / d.seqs;
    out[r] = pd[r].scratch + pd[r].state + pd[r].link - p[r].scratch - p[r].state - p[r].link - table;
  }
  return out;
}

// Whether N layers fit one card (the brute force layers_that_fit must agree with).
bool any_fit(const Qwen4ExpDesc& d, uint32_t n, uint32_t max_len, bool mtp) {
  const Qwen4ExpDesc t = rq::truncated(d, n);
  const std::array<size_t, model::kQ4TpCards> caps = {kCard, kCard};
  return rq::fits(rq::plan(t, Q4Placement::one(t), max_len, true, mtp), caps, kReserve);
}

// The bytes of the mixer and hyper-connection slabs one card's plan at `rows` keeps resident (cli/qwen4exp_decode.h's
// slab count for one_card_chunk_choice).
size_t one_card_slabs(const Qwen4ExpDesc& d, const Q4Placement& pl, uint32_t max_len, bool mtp, uint32_t rows,
                      const model::DFlashDesc* df = nullptr, loader::DraftFormat format = loader::DraftFormat::Int8) {
  const std::array<size_t, model::kQ4TpCards> caps = {kCard, kCard};
  std::vector<rq::DevicePlan> p = rq::plan(d, pl, max_len, true, mtp, false, true, rows, df, format);
  rq::apply_tier(p, d, rq::fill_tier(d, rq::expert_budget(d, pl, max_len, true, mtp, true, caps, kReserve, rows, df, format),
                                     nullptr));
  size_t bytes = 0;
  for (const size_t b : rq::reserve_mixer_slabs(d, pl, p, caps, kReserve)) bytes += b;
  for (const size_t b : rq::reserve_hc_slabs(d, pl, p, caps, kReserve)) bytes += b;
  return bytes;
}

// tp's prompt-pass rows at `max_len` with the shape set built up to 8192 rows (cli/qwen4exp_decode.h's tp_chunk_choice,
// host memory holding any tier): the plan at those rows with each card's tier fits, and a plan that keeps every routed
// expert on the cards at kPfC still does at them. The rows it picks. `caps`: the cards' bytes (card 0's less a vision
// tower's).
uint32_t tp_rows_fit(const Qwen4ExpDesc& d, uint32_t max_len, bool mtp, const model::DFlashDesc* df,
                     loader::DraftFormat format,
                     const std::array<size_t, model::kQ4TpCards>& caps = {kCard, kCard}) {
  const Q4Placement pl = Q4Placement::tp2(d, model::Q4TpEnds::Split);
  const auto at = [&](uint32_t rows) {
    return rq::tp_expert_budget(d, pl, max_len, true, mtp, true, caps, kReserve, rows, df, format);
  };
  const uint32_t rows =
      rq::tp_chunk_choice(d, max_len, at, [](const rq::ExpertBudget&) { return true; }, nullptr, rq::kPfCLong).rows;
  CHECK(rows == rq::kPfC || rows == rq::kPfCWide || (rows == rq::kPfCLong && max_len <= rq::kPfCLongMaxLen));
  const rq::ExpertBudget b = at(rows);
  const std::vector<rq::DevicePlan> pd = rq::tp_plan(d, pl, max_len, true, mtp, false, true, rows, df, format);
  std::vector<rq::DevicePlan> fit;
  for (uint32_t r = 0; r < 2; ++r) {
    std::vector<rq::DevicePlan> c{pd[r]};
    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
    fit.push_back(c[0]);
  }
  CHECK(rq::fits(fit, caps, kReserve));
  if (rq::all_resident(d, at(rq::kPfC), true)) CHECK(rq::all_resident(d, b, true));
  return rows;
}

// b70-serve's planner (cli::qwen4exp::settle) for `d` (its pass, KV form and requests set) with the tower's `vision`
// bytes and without: tp or one card (`layers_auto`: --layers auto, else the whole model), at `len`, with the MTP head
// or the drafter `df`. The plan settled with the tower, rebuilt from what settle chose (context, prompt rows, layers,
// expert tiers), fits the cards less the tower on device 0; `moved` counts the plans settled without the tower that
// would not. Host memory is given as 1 TB: this machine's MemAvailable decides nothing. settle's startup lines go to
// /dev/null.
struct CliTower {
  size_t plans = 0, moved = 0;
  size_t refused = 0;      // refused beside the tower where it started without (TowerAsk::may_refuse), naming it
  size_t zero_cache = 0;   // plans whose expert tier keeps no routed expert on a card
  size_t refused_without = 0;   // TowerAsk::may_refuse asks refused without the tower too
  size_t unbuilt = 0;   // --prefill-chunk asks past the widest built, refused naming it
};
// The flags a cli_tower call varies beyond b70-serve's defaults: the cards' memory, --prefill-chunk, and whether the
// plan may be refused beside the tower (an explicit --max-len it no longer holds).
struct TowerAsk {
  std::array<size_t, model::kQ4TpCards> caps{kCard, kCard};
  uint32_t pp_chunk = 0;
  bool may_refuse = false;
};
// b70-serve's DecodeArgs for `d` (its pass, KV form and requests): tp or one card, --layers auto or the whole model,
// at `len`, with the MTP head or the drafter `df`.
cli::qwen4exp::DecodeArgs serve_args(const Qwen4ExpDesc& d, bool tp, bool layers_auto, cli::MaxLenArg len, bool mtp,
                                     const model::DFlashDesc* df) {
  cli::qwen4exp::DecodeArgs a;
  a.max_len = len;
  a.reserve = kReserve;
  a.lm_head = loader::LmHeadForm::Int8;
  a.pipe.mode = tp ? cli::Parallel::Tp : cli::Parallel::One;
  a.layers_auto = layers_auto;
  a.prefill = true;
  a.load_mtp = mtp;
  if (df) a.dflash = *df;
  a.seqs = d.seqs;
  a.kv8 = d.kv8;
  a.pp_backend = d.pf_int8 ? runtime::PrefillBackend::L0Int8 : runtime::PrefillBackend::L0;
  return a;
}
// cli::qwen4exp::settle on `caps` with 1 TB of host memory (this machine's MemAvailable decides nothing),
// its startup lines to /dev/null; a refusal is rethrown.
cli::qwen4exp::Settled settle_quiet(const Qwen4ExpDesc& d, const cli::qwen4exp::DecodeArgs& a,
                                    const std::string& snapshot,
                                    const std::array<size_t, model::kQ4TpCards>& caps = {kCard, kCard}) {
  std::fflush(stderr);
  const int saved = ::dup(2), null = ::open("/dev/null", O_WRONLY);
  ::dup2(null, 2);
  const auto restore = [&] {
    std::fflush(stderr);
    ::dup2(saved, 2);
    ::close(saved);
    ::close(null);
  };
  try {
    cli::qwen4exp::Settled r = cli::qwen4exp::settle(d, a, caps, snapshot, nullptr, size_t(1) << 40);
    restore();
    return r;
  } catch (...) {
    restore();
    throw;
  }
}
void cli_tower(CliTower& st, const Qwen4ExpDesc& d, bool tp, bool layers_auto, cli::MaxLenArg len, bool mtp,
               const model::DFlashDesc* df, size_t vision, const std::string& snapshot, const TowerAsk& ask = {}) {
  cli::qwen4exp::DecodeArgs a = serve_args(d, tp, layers_auto, len, mtp, df);
  a.pp_chunk = ask.pp_chunk;
  const std::array<size_t, model::kQ4TpCards> caps = ask.caps, less = runtime::less_vision(caps, vision);
  // a --prefill-chunk wider than this build's prompt-pass binaries (none in a B70_DEVICE_KERNELS=OFF build) is refused
  // naming the widest built, with the tower or without: settle reads the same files
  const uint32_t widest = rq::pf_widest_built(d, tp, false, [](const std::string& v) {
    return std::ifstream(kernels::path(v)).good();
  });
  if (ask.pp_chunk != 0 && rq::pf_wide_rows(ask.pp_chunk) > widest) {
    a.vision_bytes = vision;
    try {
      settle_quiet(d, a, snapshot, caps);
      CHECK(false);
    } catch (const std::exception& e) {
      CHECK(std::string(e.what()).find(std::format("binaries are built up to {:d} rows", widest)) != std::string::npos);
    }
    ++st.unbuilt;
    return;
  }
  if (ask.may_refuse) {   // starts without the tower: with it, it starts (and is checked below) or names the tower
    try {
      settle_quiet(d, a, snapshot, caps);
    } catch (const std::exception&) {
      ++st.refused_without;
      return;
    }
    a.vision_bytes = vision;
    try {
      settle_quiet(d, a, snapshot, caps);
    } catch (const std::exception& e) {
      if (std::string(e.what()).find("The vision tower holds") == std::string::npos)
        std::fprintf(stderr, "refused beside the tower without naming it (%s, %u request(s)): %s\n",
                     tp ? "tp" : "one card", d.seqs, e.what());
      CHECK(std::string(e.what()).find("The vision tower holds") != std::string::npos);
      ++st.refused;
      return;
    }
  }
  const auto fits_less = [&](size_t bytes) {
    a.vision_bytes = bytes;
    const cli::qwen4exp::Settled s = [&] {
      try {
        return settle_quiet(d, a, snapshot, caps);
      } catch (const std::exception& e) {
        std::fprintf(stderr, "settle refused (%s, %s, %u request(s), tower %zu B): %s\n", tp ? "tp" : "one card",
                     layers_auto ? "--layers auto" : "the whole model", d.seqs, bytes, e.what());
        std::exit(1);
      }
    }();
    std::vector<rq::DevicePlan> pl =
        tp ? rq::tp_plan(s.desc, s.placement, s.max_len, true, mtp, false, true, s.pf_rows, df, a.df_format)
           : rq::plan(s.desc, s.placement, s.max_len, true, mtp, false, true, s.pf_rows, df, a.df_format);
    if (s.desc.pool_borrow != 0)   // the KV pool's segments, out of the expert cache
      for (rq::DevicePlan& p : pl) p.kv += size_t(s.desc.pool_borrow) * rq::pool_seg(s.desc, tp, mtp).bytes[p.device];
    if (s.tier && tp)
      for (uint32_t r = 0; r < 2; ++r) {
        std::vector<rq::DevicePlan> c{pl[r]};
        rq::apply_tier(c, model::q4_tp_card(s.desc, r), r == 0 ? *s.tier : *s.tier1);
        pl[r] = c[0];
      }
    else if (s.tier)
      rq::apply_tier(pl, s.desc, *s.tier);
    return rq::fits(pl, less, kReserve);
  };
  const bool fits = fits_less(vision);
  {   // a plan whose tier keeps no routed expert on a card (the expert cache clamped to 0) still fits beside the tower
    a.vision_bytes = vision;
    const cli::qwen4exp::Settled s = settle_quiet(d, a, snapshot, caps);
    for (const auto* t : {s.tier ? &*s.tier : nullptr, s.tier1 ? &*s.tier1 : nullptr}) {
      if (!t) continue;
      uint32_t kept = 0;
      for (uint32_t l = 0; l < t->layers; ++l) kept += t->n_vram(l);
      st.zero_cache += kept == 0;
    }
  }
  if (!fits)
    std::fprintf(stderr, "settled with the tower, does not fit beside it: %s, %s, %u request(s), %s, %s, %s, "
                 "--max-len %s\n",
                 tp ? "tp" : "one card", layers_auto ? "--layers auto" : "the whole model", d.seqs,
                 d.pf_int8 ? "l0-int8" : "l0", d.kv8 ? "kv int8" : "kv bf16", df ? "DFlash" : mtp ? "MTP" : "-",
                 len.is_auto ? "auto" : std::to_string(len.value).c_str());
  CHECK(fits);
  st.moved += !fits_less(0);
  ++st.plans;
}

// b70-serve's planner with the tower at the flags the sections leave at their defaults: --max-len 262144 (where it
// starts without the tower it starts with it or is refused naming it), cards 4 GB apart (either the smaller),
// --prefill-chunk 2048 and 4096 at 65536, and towers of 0.6 and 3 GB (a smaller and a larger --vision-max-pixels).
void tower_flags(CliTower& st, const Qwen4ExpDesc& d, bool tp, bool mtp, const model::DFlashDesc* df, size_t vision,
                 const std::string& snapshot) {
  const cli::MaxLenArg automatic{true, 0}, at64k{false, 65536};
  for (const size_t less : {size_t(0), size_t(16000000000), size_t(20000000000)})   // and card 0 smaller: the tier
    cli_tower(st, d, tp, false, cli::MaxLenArg{false, 262144}, mtp, df, vision, snapshot,
              TowerAsk{.caps = {kCard - less, kCard}, .may_refuse = true});
  for (const std::array<size_t, model::kQ4TpCards> caps :
       {std::array<size_t, model::kQ4TpCards>{kCard - 4000000000ull, kCard},
        std::array<size_t, model::kQ4TpCards>{kCard, kCard - 4000000000ull}})
    if (tp) cli_tower(st, d, tp, false, automatic, mtp, df, vision, snapshot, TowerAsk{.caps = caps});
  for (const uint32_t chunk : {2048u, 4096u})
    cli_tower(st, d, tp, false, at64k, mtp, df, vision, snapshot, TowerAsk{.pp_chunk = chunk});
  for (const size_t v : {size_t(600000000), size_t(3000000000)})
    cli_tower(st, d, tp, false, automatic, mtp, df, v, snapshot);
}

// b70-serve's planner under tp at an explicit --max-len, card 0 (the tower's) 19.5 GB smaller than card 1: the longest
// --max-len (steps of 4096) it settles without the tower's `vision` bytes, and with them. Where the tower shortens it,
// that length is refused with the tower before the load, naming the tower - never planned over what card 0 holds
// beside it. Two 32.53 GB cards keep both an expert cache at every --max-len up to the trained context (1 to 8
// requests, both models), so only a smaller card 0 reaches the refusal. Returns the positions the tower takes.
uint32_t tp_refused_beside_tower(const Qwen4ExpDesc& d, bool mtp, const model::DFlashDesc* df, size_t vision,
                                 const std::string& snapshot) {
  const std::array<size_t, model::kQ4TpCards> caps{kCard - 19500000000ull, kCard};
  cli::qwen4exp::DecodeArgs a = serve_args(d, true, false, cli::MaxLenArg{false, 65536}, mtp, df);
  const auto settles = [&](uint32_t len, size_t bytes) {
    a.max_len = cli::MaxLenArg{false, len};
    a.vision_bytes = bytes;
    try {
      settle_quiet(d, a, snapshot, caps);
      return true;
    } catch (const std::exception&) {
      return false;
    }
  };
  const auto longest = [&](size_t bytes) {
    uint32_t lo = 65536 / 4096, hi = d.trained_max_len / 4096 + 1;   // settles at lo * 4096, not at hi * 4096
    CHECK(settles(lo * 4096, bytes));
    while (hi - lo > 1) {
      const uint32_t mid = (lo + hi) / 2;
      (settles(mid * 4096, bytes) ? lo : hi) = mid;
    }
    return lo * 4096;
  };
  const uint32_t without = longest(0), with = longest(vision);
  CHECK(with <= without);
  if (with < without) {
    a.max_len = cli::MaxLenArg{false, without};
    a.vision_bytes = vision;
    throws_naming("The vision tower holds", [&] { settle_quiet(d, a, snapshot, caps); });
  }
  return without - with;
}

}  // namespace


// The KV page pool's growth into the expert cache as b70-serve settles it (cli::qwen4exp::settle, the MTP head): one
// request keeps a fixed pool; several get the pool's pages in whole segments (runtime::seg_pages over every device's
// slices) and up to pool_borrow of them out of the expert cache - never past every request's KV at the cap, never
// taking a card's cache below its floor (rq::elastic_plan of the budget before the segments), and the plan with the
// smaller tier and the segments still fits the cards.
struct ElasticStat {
  size_t cases = 0, growing = 0;
  uint32_t most = 0;   // the most segments any case may borrow
};
void elastic_case(ElasticStat& st, const Qwen4ExpDesc& d0, bool tp, bool i8, bool kv8, uint32_t n, cli::MaxLenArg len,
                  const std::string& snapshot) {
  Qwen4ExpDesc d = d0;
  d.kv8 = kv8;
  d.pf_int8 = i8;
  d.seqs = n;
  const std::string what = std::format("{} {}, {}, kv {}, {} request(s), --max-len {}", d.name, tp ? "tp" : "one card",
                                       i8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", n,
                                       len.is_auto ? "auto" : std::to_string(len.value));
  const cli::qwen4exp::DecodeArgs a = serve_args(d, tp, false, len, true, nullptr);
  std::optional<cli::qwen4exp::Settled> got;
  try {
    got = settle_quiet(d, a, snapshot);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "settle refused (%s): %s\n", what.c_str(), e.what());
    CHECK(false);
    return;
  }
  const cli::qwen4exp::Settled& s = *got;
  ++st.cases;
  if (n == 1) {
    CHECK_EQ(s.desc.pool_seg, 0u);
    CHECK_EQ(s.desc.pool_borrow, 0u);
    return;
  }
  const rq::PoolSeg seg = rq::pool_seg(s.desc, tp, true);
  CHECK_EQ(s.desc.pool_seg, seg.pages);
  CHECK(seg.pages == 16u);   // the B70's 64 KiB / 2 MiB pages over these widths
  const uint32_t base = rq::pool_pages(s.desc, s.max_len), cap = runtime::kv_pages(s.max_len);
  CHECK(base % seg.pages == 0 && base >= cap && base < cap + seg.pages);
  const uint32_t ceiling = rq::pool_ceiling(s.desc, s.max_len);
  CHECK(ceiling < std::max(base, n * cap) + seg.pages);   // never past every request at the cap
  // the pool and the experts are planned beside the prompt pass's slabs where settle keeps them resident
  const std::array<size_t, model::kQ4TpCards> caps = {kCard - s.slabs_held[0], kCard - s.slabs_held[1]};
  const rq::ExpertBudget b0 =
      tp ? rq::tp_expert_budget(s.desc, s.placement, s.max_len, true, true, true, caps, kReserve, s.pf_rows)
         : rq::expert_budget(s.desc, s.placement, s.max_len, true, true, true, caps, kReserve, s.pf_rows);
  const rq::ElasticPlan ep = rq::elastic_plan(b0, seg.bytes, (n * cap - std::min(n * cap, base) + seg.pages - 1) / seg.pages);
  CHECK_EQ(s.desc.pool_borrow, ep.segments);   // 1 TB of host memory: the cache alone decides
  for (uint32_t r = 0; r < b0.devices; ++r)
    CHECK(b0.cache[r] + 2 * b0.ring[r] >= ep.floor[r] + size_t(ep.segments) * seg.bytes[r]);
  std::vector<rq::DevicePlan> pl = tp ? rq::tp_plan(s.desc, s.placement, s.max_len, true, true, false, true, s.pf_rows)
                                      : rq::plan(s.desc, s.placement, s.max_len, true, true, false, true, s.pf_rows);
  for (rq::DevicePlan& p : pl) p.kv += size_t(s.desc.pool_borrow) * seg.bytes[p.device];
  if (tp)
    for (uint32_t r = 0; r < 2; ++r) {
      std::vector<rq::DevicePlan> c{pl[r]};
      rq::apply_tier(c, model::q4_tp_card(s.desc, r), r == 0 ? *s.tier : *s.tier1);
      pl[r] = c[0];
    }
  else
    rq::apply_tier(pl, s.desc, *s.tier);
  CHECK(rq::fits(pl, caps, kReserve));
  st.growing += s.desc.pool_borrow > 0;
  st.most = std::max(st.most, s.desc.pool_borrow);
  std::printf("%s: max_len %u, the pool %u pages, up to %u segments of %u (%.3f GB a segment on card 0) to %u; the "
              "cache keeps %.3f GB\n", what.c_str(), s.max_len, base, s.desc.pool_borrow, seg.pages,
              seg.bytes[0] / 1e9, ceiling, ep.floor[0] / 1e9);
}

// The prompt pass's resident slabs as b70-serve settles them (cli::qwen4exp::settle, the MTP head or the drafter `df`)
// on cards of `caps`: held (slabs_held) only with every routed expert on the cards, then reserved whole on every
// device (the mixer and hyper-connection slabs, resident_slab_bytes); otherwise only what the plan leaves room for.
// Either way the plan settled - context, prompt rows, the pool's segments, the expert tiers - fits the cards with the
// slabs it reserved, and --max-len auto stays at or above 65536. Returns what settle chose.
struct SlabStat {
  size_t cases = 0, kept = 0;
};
// `refused` given: a refusal is returned there (its line printed) instead of failing the test.
cli::qwen4exp::Settled slab_case(SlabStat& st, const Qwen4ExpDesc& d, bool tp, cli::MaxLenArg len, bool mtp,
                                 const model::DFlashDesc* df, const std::string& snapshot,
                                 const std::array<size_t, model::kQ4TpCards>& caps = {kCard, kCard},
                                 std::string* refused = nullptr) {
  const cli::qwen4exp::DecodeArgs a = serve_args(d, tp, false, len, mtp, df);
  const std::string what = std::format("{} {}, {}, kv {}, {} request(s), {}, --max-len {}, cards {:.2f} GB", d.name,
                                       tp ? "tp" : "one card", d.pf_int8 ? "l0-int8" : "l0", d.kv8 ? "int8" : "bf16",
                                       d.seqs, df ? "DFlash" : mtp ? "MTP" : "-",
                                       len.is_auto ? "auto" : std::to_string(len.value), caps[0] / 1e9);
  std::optional<cli::qwen4exp::Settled> got;
  try {
    got = settle_quiet(d, a, snapshot, caps);
  } catch (const std::exception& e) {
    std::fprintf(stderr, "settle refused (%s): %s\n", what.c_str(), e.what());
    if (!refused) std::exit(1);
    *refused = e.what();
    return {};
  }
  const cli::qwen4exp::Settled& s = *got;
  if (len.is_auto) CHECK(s.max_len >= 65536u);
  std::vector<rq::DevicePlan> pl =
      tp ? rq::tp_plan(s.desc, s.placement, s.max_len, true, mtp, false, true, s.pf_rows, df, a.df_format)
         : rq::plan(s.desc, s.placement, s.max_len, true, mtp, false, true, s.pf_rows, df, a.df_format);
  const std::array<size_t, model::kQ4TpCards> full = rq::resident_slab_bytes(s.desc, s.placement, pl);
  if (s.desc.pool_borrow != 0)   // the KV pool's segments, out of the expert cache
    for (rq::DevicePlan& p : pl) p.kv += size_t(s.desc.pool_borrow) * rq::pool_seg(s.desc, tp, mtp).bytes[p.device];
  size_t host = 0;
  for (uint32_t r = 0; r < pl.size(); ++r) {
    const Qwen4ExpDesc card = tp ? model::q4_tp_card(s.desc, r) : s.desc;
    const rq::ExpertTier& t = r == 0 ? *s.tier : *s.tier1;
    std::vector<rq::DevicePlan> c{pl[r]};
    rq::apply_tier(c, card, t);
    pl[r] = c[0];
    host += t.host_bytes(card);
  }
  const bool held = s.slabs_held[0] != 0;
  for (uint32_t r = 0; r < pl.size(); ++r) {
    const size_t reserved = s.mixer_slab_bytes[r] + s.hc_slab_bytes[r];
    CHECK(full[r] > 0);
    if (held) {   // every routed expert resident, the slabs whole beside them
      CHECK_EQ(s.slabs_held[r], full[r]);
      CHECK_EQ(reserved, full[r]);
    } else {
      CHECK_EQ(s.slabs_held[r], size_t(0));
    }
    pl[r].prefill_scratch += reserved;
  }
  if (held) CHECK_EQ(host, size_t(0));
  {
    uint32_t vram = ~0u;   // the fewest experts a layer resident on any card
    for (uint32_t r = 0; r < pl.size(); ++r) vram = std::min(vram, (r == 0 ? *s.tier : *s.tier1).n_vram(0));
    std::printf("settled: %s -> --max-len %u, chunk %u, %s (%u experts a layer resident, %.3f GB of experts in host "
                "memory), the pool borrows up to %u segments\n", what.c_str(), s.max_len, s.pf_rows,
                host == 0 ? "every expert resident" : "experts on the host", vram, host / 1e9, s.desc.pool_borrow);
  }
  if (!rq::fits(pl, caps, kReserve)) std::fprintf(stderr, "does not fit with its slabs: %s\n", what.c_str());
  CHECK(rq::fits(pl, caps, kReserve));
  ++st.cases;
  st.kept += held;
  return s;
}

namespace {
// tp's partial sums as int8 rows: on every chunk of Qwen4-35B-A3B's l0-int8 pass, on none of l0's or Flash-Next's,
// whatever the KV form; under the switch on every chunk of either model's l0-int8 pass and on l0's past 1024 rows;
// a fold slot holds the halves, the int8 rows, their scales and the sum apart; the binaries are bound
void check_i8_sums(const Qwen4ExpDesc& base) {
  for (const bool int8 : {false, true})
    for (const bool kv8 : {false, true})
      for (const uint32_t rows : {rq::kPfC, rq::kPfCWide, 8192u, rq::kPfCMax}) {
        Qwen4ExpDesc d = base;
        d.pf_int8 = int8;
        d.kv8 = kv8;
        const bool on = int8 && d.experts == 256;
        for (const uint32_t C : {1u, 160u, 1024u, 1025u, rows}) {
          CHECK_EQ(rq::tp_i8_sums(d, C), on);
          CHECK_EQ(rq::tp_i8_sums(model::q4_tp_card(d, 1), C), on);
          CHECK_EQ(rq::tp_i8_sum_launches(d, C), on ? size_t(4) * d.layers : 0);
          runtime::prefill::testing::set_tp_i8_sums(1);
          CHECK_EQ(rq::tp_i8_sums(d, C), int8 || C > 1024);
          runtime::prefill::testing::set_tp_i8_sums(0);
          CHECK(!rq::tp_i8_sums(d, C));
          runtime::prefill::testing::set_tp_i8_sums(-1);
        }
        const rq::TpI8Slot z = rq::tp_i8_slot(d, rows);
        const size_t row = size_t(rows) * d.hidden;
        const size_t slot = rq::tp_pf_dev_sizes(d, rows, false).fold / (rq::kTpPfChunks * 2);
        CHECK(z.half[0] == 0 && z.half[1] == 2 * row);   // where the bf16 halves lie without them
        CHECK(z.q[0] >= z.half[1] + 2 * row && z.q[1] >= z.q[0] + row && z.s[0] >= z.q[1] + row &&
              z.s[1] >= z.s[0] + row / 16 && slot >= z.s[1] + row / 16);
        const std::vector<std::string> v = kernels::qwen4exp::tp_prefill_variants(d, true, rows);
        CHECK(std::count(v.begin(), v.end(), kernels::pf_tp_i8_variant(d.hidden)) == 1);
      }
}
}  // namespace

int main(int argc, char** argv) {
  fp32_operands_from_env();   // the *_fp32_operands twin: the fp32 forms' plans
  const char* budget_path = nullptr;
  for (int i = 1; i < argc; ++i) {
    if (std::strcmp(argv[i], "--budget-json") == 0 && i + 1 < argc) {
      budget_path = argv[++i];
    } else {
      std::fprintf(stderr, "usage: qwen4exp_plan_test [--budget-json FILE]\n");
      return 2;
    }
  }
  // the row lists' scoring launch: just the work-groups that hold a complete block of a row that ends at `end`
  // (q4_qsa.cl's n = (pos + m + 1) / BLK, a work-group kScoreWg blocks), at least one; a list's reach covers every end
  for (uint32_t end : {1u, 3u, 4u, 1023u, 1024u, 1027u, 1028u, 2048u, 2052u, 65536u, 65537u, 262143u, 1048576u}) {
    namespace kq = kernels::qwen4exp;
    uint32_t groups = 0;
    while (groups * kq::kScoreWg < end / kq::kBlock) ++groups;
    CHECK_EQ(kq::score_groups(end), std::max(groups, 1u));
    const uint32_t reach = runtime::qwen4exp::rows_reach(runtime::qwen4exp::kRowsReach, end, 1048576);
    CHECK(reach >= end && kq::score_groups(reach) >= kq::score_groups(end) &&
          reach < 2 * std::max(end, runtime::qwen4exp::kRowsReach));
  }
  {   // a list is captured again past its reach, and once a long request has been gone for kShallowSteps steps
    namespace rq = runtime::qwen4exp;
    struct {
      uint32_t reach, shallow;
    } list{rq::kRowsReach, 0};
    const auto step = [&](uint32_t end) { return rq::list_reach(list, rq::kRowsReach, end, 1048576); };
    CHECK_EQ(rq::rows_reach(rq::kRowsReach, 5000, 8192), 8192u);
    CHECK_EQ(step(rq::kRowsReach), 0u);
    CHECK_EQ(step(300000), 524288u);
    list = {524288, 0};
    CHECK_EQ(step(140000), 0u);   // half of it is needed
    for (uint32_t i = 0; i + 1 < rq::kShallowSteps; ++i) CHECK_EQ(step(9000), 0u);
    CHECK_EQ(step(500000), 0u);   // the long request again: the count starts over
    for (uint32_t i = 0; i + 1 < rq::kShallowSteps; ++i) CHECK_EQ(step(9000), 0u);
    CHECK_EQ(step(9000), rq::kRowsReach);
  }
  const Qwen4ExpDesc& ours = model::qwen4exp();
  const std::array<size_t, model::kQ4TpCards> caps = {kCard, kCard};
  // a snapshot directory for b70-serve's planner (sections 17 and 18): it holds no routing profile, so settle fills
  // the expert tiers in id order
  const std::string snapshot =
      (std::filesystem::temp_directory_path() / ("qwen4exp_plan_" + std::to_string(::getpid()))).string() + "/";
  std::filesystem::create_directories(snapshot);
  std::ofstream(snapshot + "config.json") << "{}";

  // --- 1. the persistent sizes ---------------------------------------------------------------------------
  CHECK_EQ(rq::kv_bytes_per_pos(ours), size_t(12) * (2 * 512 * 2 + (128 / 2 + 8) / 4));
  CHECK_EQ(rq::kv_bytes_per_pos(ours), size_t(24792));
  CHECK_EQ(rq::gdn_state_bytes_per_layer(ours), size_t(48) * 128 * 128 * 4);
  CHECK_EQ(rq::conv_ring_bytes_per_layer(ours), size_t(32) * 10240 * 2);   // 32 deep
  CHECK_EQ(rq::ple_state_bytes(ours), size_t(64) + size_t(16) * 10240 * 2);   // the 16-slot id and conv rings
  {
    const uint32_t L = 262144;
    const rq::PersistentSizes ps = rq::persistent_sizes(ours, Q4Placement::one(ours), L);
    CHECK_EQ(ps.gdn_state, size_t(36) * rq::gdn_state_bytes_per_layer(ours));   // 113.2 MB
    CHECK_EQ(ps.kv, size_t(12) * L * 2048);
    CHECK_EQ(ps.idx_keys, size_t(12) * (L / 4) * 72);
    CHECK_EQ(ps.kv + ps.idx_keys, rq::kv_bytes_per_pos(ours) * L);           // ~6.6 GB
    CHECK_EQ(ps.ple, rq::ple_state_bytes(ours));
    CHECK_EQ(ps.control, sizeof(runtime::Control));
    std::printf("persistent at 262144 (one card): KV + indexer keys %zu B (%.3f GB), GDN state %zu B (%.1f MB), "
                "conv rings %zu B, PLE state %zu B\n", ps.kv_total(), ps.kv_total() / 1e9, ps.gdn_state,
                ps.gdn_state / 1e6, ps.conv_ring, ps.ple);
  }

  // --- 2. N per card ---------------------------------------------------------------------------------------
  uint32_t n_ours_1 = 0;
  for (const Qwen4ExpDesc* d : {&ours})
    for (uint32_t L : {32768u, 131072u}) {
      const uint32_t n = rq::layers_that_fit(*d, L, true, false, kCard, kReserve);
      CHECK(n >= 4 && n < 48);
      CHECK(any_fit(*d, n, L, false));
      CHECK(!any_fit(*d, n + 1, L, false));
      const Qwen4ExpDesc t = rq::truncated(*d, n);
      const Q4Placement pl = rq::placement_for(t, 1);
      const std::vector<rq::DevicePlan> p = rq::plan(t, pl, L, true, false);
      CHECK(rq::fits(p, caps, kReserve));
      rq::require_fits(p, caps, kReserve);
      const uint32_t n_mtp = rq::layers_that_fit(*d, L, true, true, kCard, kReserve);
      CHECK(n_mtp <= n && any_fit(*d, n_mtp, L, true) && !any_fit(*d, n_mtp + 1, L, true));
      std::printf("layers_that_fit (int8 head, max_len %u, one card of %.2f GB, reserve %.1f GB): N = %u "
                  "(%u with the MTP head)\n  %s\n",
                  L, kCard / 1e9, kReserve / 1e9, n, n_mtp, rq::describe(p, pl, L, caps, kReserve).c_str());
      if (L == 32768) n_ours_1 = n;
    }
  throws_naming("a --layers N plan is one card's", [&] { rq::placement_for(ours, 2); });

  // --- 3. the refusals --------------------------------------------------------------------------------------
  for (const Qwen4ExpDesc* d : {&ours}) {
    const std::vector<rq::DevicePlan> full = rq::plan(*d, Q4Placement::one(*d), 32768, true, false);
    CHECK(full[0].whole && !rq::fits(full, caps, kReserve));
    throws_naming("its routed experts partly in host memory", [&] { rq::require_fits(full, caps, kReserve); });
    throws_naming(std::to_string(kCard) + " B", [&] { rq::require_fits(full, caps, kReserve); });
  }
  // the expert tier - the whole model on one card with the budget's fill fits (the arenas within its cache: the same
  // count a layer), the planned weights less the host experts; the fill takes the
  // top n by the profile (ties to the lower id) or by id; the forced placements; a model that does not fit even with
  // every expert on host is refused naming the host bytes.
  {
    const size_t eb = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    const Q4Placement p1 = Q4Placement::one(ours);
    const rq::ExpertBudget b = rq::expert_budget(ours, p1, 32768, true, true, true, caps, kReserve);
    std::vector<uint32_t> prof(size_t(ours.layers) * ours.experts, 7);
    for (uint32_t l = 0; l < ours.layers; ++l) prof[size_t(l) * ours.experts + 500] = 9;   // expert 500 the most routed
    const rq::ExpertTier t = rq::fill_tier(ours, b, &prof);
    std::vector<rq::DevicePlan> pl = rq::plan(ours, p1, 32768, true, true, false, true);
    const size_t w0 = pl[0].weights;
    rq::apply_tier(pl, ours, t);
    CHECK(rq::fits(pl, caps, kReserve) && !t.all());
    for (uint32_t dev = 0; dev < p1.devices; ++dev) {
      const uint32_t n = t.n_vram(b.first[dev]);
      CHECK_EQ(size_t(n), b.cache[dev] / (size_t(b.end[dev] - b.first[dev]) * eb));
      for (uint32_t l = b.first[dev]; l < b.end[dev]; ++l) {
        CHECK_EQ(t.n_vram(l), n);
        CHECK(t.resident(l, 500) && t.resident(l, 0) && t.resident(l, n - 2) && !t.resident(l, n - 1));
      }
      CHECK_EQ(pl[dev].host_experts, size_t(pl[dev].routed_experts - pl[dev].vram_experts) * eb);
    }
    CHECK_EQ(w0 - pl[0].weights, pl[0].host_experts);
    CHECK_EQ(pl[0].host_experts, t.host_bytes(ours));
    // A device's spare regions never borrow a different device's experts or repeat an earlier copy.
    rq::ExpertTier spare;
    spare.layers = 3;
    spare.experts = 4;
    spare.rank = {0, 1, 2, 3, 0, 2, 1, 3, 3, 2, 1, 0};
    spare.vram = {1, 0, 0, 0, 1, 0, 0, 0, 0, 0, 0, 1};
    std::vector<uint8_t> placed(8);
    placed[2] = 1;
    CHECK(spare.lend_order(1, 2, placed) == std::vector<uint32_t>({1, 6, 3, 5, 4}));
    spare.lend_counts = {99, 98, 97, 96, 12, 4, 7, 1, 2, 4, 5, 11};
    CHECK(spare.lend_order(1, 2, placed) == std::vector<uint32_t>({6, 1, 5, 4, 3}));
    // B70_Q4_LEND validation and frequency-ranked spare ordering on one card and tp.
    {
      struct EnvGuard {
        const char* name;
        std::string prev;
        bool had = false;
        explicit EnvGuard(const char* n) : name(n) {
          if (const char* v = std::getenv(n)) {
            had = true;
            prev = v;
          }
        }
        ~EnvGuard() {
          if (had) ::setenv(name, prev.c_str(), 1);
          else ::unsetenv(name);
        }
      } guard("B70_Q4_LEND");
      ::setenv("B70_Q4_LEND", "bogus", 1);
      throws_naming("B70_Q4_LEND expects frequency", [&] { rq::fill_tier(ours, b, &prof); });
      throws_naming("B70_Q4_LEND expects frequency", [&] { rq::fill_tier(ours, b, nullptr); });
      throws_naming("B70_Q4_LEND expects frequency", [&] { rq::fill_tier(ours, b, nullptr, "all"); });
      ::setenv("B70_Q4_LEND", "frequency", 1);
      const uint32_t spare_e = ours.experts - 1;
      CHECK(!t.resident(3, spare_e));
      std::vector<uint32_t> skewed(size_t(ours.layers) * ours.experts, 1);
      for (uint32_t l = 0; l < ours.layers; ++l)
        for (uint32_t e = 0; e < ours.experts; ++e)
          if (t.resident(l, e)) skewed[size_t(l) * ours.experts + e] = 10;
      skewed[size_t(3) * ours.experts + spare_e] = 5;
      const rq::ExpertTier tf = rq::fill_tier(ours, b, &skewed);
      CHECK(tf.vram == t.vram && tf.lend_counts == skewed);
      const std::vector<uint8_t> none_placed(size_t(ours.layers) * ours.experts, 0);
      const auto ord = tf.lend_order(0, ours.layers, none_placed);
      CHECK(!ord.empty() && ord[0] == uint32_t(3) * ours.experts + spare_e);
      const Q4Placement ptp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
      const rq::ExpertBudget btp = rq::tp_expert_budget(ours, ptp, 65536, true, true, true, caps, kReserve);
      for (uint32_t r = 0; r < 2; ++r) {
        const rq::ExpertTier base_r = rq::tp_fill_tier(ours, btp, r, nullptr);
        CHECK(!base_r.all() && !base_r.resident(3, spare_e) && base_r.lend_counts.empty());
        std::vector<uint32_t> tp_skewed(size_t(ours.layers) * ours.experts, 1);
        for (uint32_t l = 0; l < ours.layers; ++l)
          for (uint32_t e = 0; e < ours.experts; ++e)
            if (base_r.resident(l, e)) tp_skewed[size_t(l) * ours.experts + e] = 10;
        tp_skewed[size_t(3) * ours.experts + spare_e] = 5;
        const rq::ExpertTier tr = rq::tp_fill_tier(ours, btp, r, &tp_skewed);
        CHECK(tr.vram == base_r.vram && tr.lend_counts == tp_skewed);
        const auto tord = tr.lend_order(0, ours.layers, none_placed);
        CHECK(!tord.empty() && tord[0] == uint32_t(3) * ours.experts + spare_e);
      }
      ::unsetenv("B70_Q4_LEND");
    }
    const rq::ExpertTier byid = rq::fill_tier(ours, b, nullptr);
    CHECK(byid.resident(3, 0) && !byid.resident(3, ours.experts - 1) && byid.n_vram(3) == t.n_vram(3));
    CHECK(rq::fill_tier(ours, b, nullptr, "all").all() && rq::fill_tier(ours, b, nullptr, "none").host_bytes(ours) ==
                                                          size_t(ours.layers) * ours.experts * eb);
    const rq::ExpertTier r1 = rq::fill_tier(ours, b, nullptr, "random:0.5:7"), r2 = rq::fill_tier(ours, b, nullptr, "random:0.5:7");
    CHECK(r1.vram == r2.vram && r1.n_vram(0) == ours.experts / 2 && r1.vram != rq::fill_tier(ours, b, nullptr, "random:0.5:8").vram);
    const rq::ExpertTier adv = rq::fill_tier(ours, b, &prof, "adversarial");
    CHECK(!adv.resident(0, 500) && adv.n_vram(0) == t.n_vram(0));
    throws_naming("all, none, random", [&] { rq::fill_tier(ours, b, nullptr, "half"); });
    std::vector<rq::DevicePlan> tiny = rq::plan(ours, p1, 32768, true, true, false, true);
    rq::apply_tier(tiny, ours, rq::fill_tier(ours, b, nullptr, "none"));
    const std::array<size_t, model::kQ4TpCards> small = {size_t(4e9), size_t(4e9)};
    throws_naming("routed experts in pinned host memory", [&] { rq::require_fits(tiny, small, kReserve); });
    std::printf("the whole model with the tier at 32768 on one card: %u / %u experts a layer resident (f %.3f), "
                "%.2f GB pinned\n", t.n_vram(0), t.n_vram(47), 1.0 - double(t.host_bytes(ours)) / (48.0 * 512 * eb),
                t.host_bytes(ours) / 1e9);
  }
  {
    const Qwen4ExpDesc t38 = rq::truncated(ours, 38);
    const std::vector<rq::DevicePlan> p = rq::plan(t38, Q4Placement::one(t38), 32768, true, false);
    CHECK(!p[0].whole);
    throws_naming("layers [0, 38)", [&] { rq::require_fits(p, caps, kReserve); });
    throws_naming(std::to_string(p[0].total()) + " B", [&] { rq::require_fits(p, caps, kReserve); });
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);   // the synthetic checkpoints
    for (const Qwen4ExpDesc* d : {&t4}) {
      const std::vector<rq::DevicePlan> p4 = rq::plan(*d, Q4Placement::one(*d), 32768, true, true);
      rq::require_fits(p4, caps, kReserve);
      CHECK_EQ(rq::max_len_that_fits(*d, Q4Placement::one(*d), true, true, caps, kReserve), 262144u);
      std::printf("the synthetic (4 layers, ours, MTP): %s\n", rq::describe(p4, Q4Placement::one(*d), 32768, caps, kReserve).c_str());
    }
    throws_naming("--layers 1", [&] { rq::truncated(ours, 1); });
    throws_naming("--layers 49", [&] { rq::truncated(ours, 49); });
  }

  // --- 5. max_len_that_fits, describe, the host table --------------------------------------------------------
  {
    const Qwen4ExpDesc t = rq::truncated(ours, n_ours_1);
    const uint32_t len = rq::max_len_that_fits(t, Q4Placement::one(t), true, false, caps, kReserve);
    CHECK(len >= 32768 && len % runtime::kMaxLenQuantum == 0);
    CHECK(rq::fits(rq::plan(t, Q4Placement::one(t), len, true, false), caps, kReserve));
    if (len < 262144) CHECK(!rq::fits(rq::plan(t, Q4Placement::one(t), len + runtime::kMaxLenQuantum, true, false), caps, kReserve));
    const std::string s = rq::describe(rq::plan(t, Q4Placement::one(t), len, true, false), Q4Placement::one(t), len, caps, kReserve);
    CHECK(s.find("plan at max_len " + std::to_string(len) + " (one card, layers [0, " + std::to_string(n_ours_1) + "))") == 0);
    CHECK(s.find("device 0") != std::string::npos && s.find("weights") != std::string::npos);
    std::printf("max_len_that_fits (%u layers, one card): %u\n", n_ours_1, len);
  }
  const size_t b16 = rq::host_ple_bytes(ours, loader::Q4PleScale::Bf16), f32 = rq::host_ple_bytes(ours, loader::Q4PleScale::F32);
  CHECK_EQ(b16, size_t(320001446) * (160 + 2));
  CHECK_EQ(f32, size_t(320001446) * (160 + 4));
  // --- 6. The decode list --------------------------------------------------------------------------
  {
    const Q4Placement one = Q4Placement::one(ours);
    CHECK_EQ(rq::decode_launches(ours, one), size_t(1 + 36 * 15 + 12 * 20 + 4 + 6));
    CHECK_EQ(rq::decode_launches(ours, one), size_t(791));
    CHECK_EQ(rq::decode_launches(ours, one, true), size_t(791 - 36));   // injected: no score / cand / select
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::one(t4)), size_t(1 + 3 * 15 + 20 + 4 + 6));
    CHECK_EQ(rq::decode_launches(t4, Q4Placement::one(t4)), size_t(76));
    // the scratch: the score row [M][max_len / 4] fp32 is the term that scales
    const rq::ScratchSizes s32 = rq::scratch_sizes(ours, 32768), s256 = rq::scratch_sizes(ours, 262144);
    CHECK_EQ(s256.scores, size_t(65536 + kernels::qwen4exp::kSelCandRow) * 4);
    CHECK_EQ(s256.total() - s32.total(), s256.scores - s32.scores);
    CHECK_EQ(s256.list, size_t(12) * rq::kListRow * 4);
    CHECK_EQ(s256.partials, size_t(2) * 13312 * 4);   // q||gate||k||v S2 is the widest
    // the plan with the scratch: --layers 18 on one card at 32768 fits, 48 refused
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18);
    CHECK(rq::fits(rq::plan(i18, Q4Placement::one(i18), 32768, true, false), caps, kReserve));
    throws_naming("its routed experts partly in host memory",
                  [&] { rq::require_fits(rq::plan(ours, Q4Placement::one(ours), 32768, true, false), caps, kReserve); });
    const std::vector<rq::DevicePlan> pd = rq::plan(i18, Q4Placement::one(i18), 32768, true, false, true);
    CHECK_EQ(pd[0].scratch, rq::scratch_sizes(i18, 32768).total() + rq::tap_bytes(i18));
    std::printf("decode: %zu launches a token at 48 layers on one card, %zu injected, 75 at --layers 4; decode "
                "scratch %zu B at 32768, %zu B at 262144; --layers 18 at 32768 fits one card\n",
                rq::decode_launches(ours, one), rq::decode_launches(ours, one, true), s32.total(), s256.total());
  }
  // --- 7. The prefill chunk --------------------------------------------------------------------------
  {
    // the launches per chunk (the formula, asserted; printed): a gated residual 4, a GDN layer 84, a QSA layer 73 +
    // score / select (sparse rows) + flash (dense rows) + sparse (sparse rows), the PLE layer + 31, device 0 + 1
    // phase 2: gdn_chunk_q4_launches() is 9 (conv + l2norm in one launch): 6 (the intra-chunk stages in one
    // launch). The MoE block: 9 (router,
    // route, the sort's three launches, gather, one fused GEMM a projection, combine; our int4 shared expert);
    // the router and a||b are a slab re-lay + pf_gemm each - the MoE 10, a||b 2
    const size_t moe = 10;
    // a gated residual: combine, the down slab + pf_gemm, q4_hc_up_act, then past 1024 rows the up linear in one slab
    // + pf_gemm with the fin in its epilogue, at most 1024 rows (hc_short) its 10 slabs + pf_gemm and q4_hc_up_fin
    const size_t hc = 1 + 2 + 1 + 2, hc_short = 1 + 2 + 1 + 20 + 1;
    // the GDN chain in calls of gdn_call_rows rows: 256 at 48 v heads (8 calls at 2048 rows, 2 at 300), 512 at
    // Qwen4-35B-A3B's 32, 1024 on its tp card (16), one call on Flash-Next's tp card (24)
    const size_t calls = 2048 / 256, calls_short = 2;
    const size_t gdn = 2 * hc + 32 + 2 + calls * rq::gdn_chunk_q4_launches() + 6 + moe,
                 qsa = 2 * hc + 26 + 2 + 3 + 1 + 6 + moe, ple = 1 + 1 + 26 + 3;
    const size_t gdn_short = gdn + 2 * (hc_short - hc) - (calls - calls_short) * rq::gdn_chunk_q4_launches(),
                 qsa_short = qsa + 2 * (hc_short - hc);
    // at most kPfShortRows rows each int4 mixer linear is one pf_gemm_q4 launch: qkv||z 32 -> 1, q||gate||k||v
    // 26 -> 1, the out linears 6 -> 1
    CHECK(rq::pf_q4_direct(ours, model::Q4LinearId::GdnQkvz, 192) && !rq::pf_q4_direct(ours, model::Q4LinearId::GdnQkvz, 193));
    // and the hyper-connections on their resident bf16 slabs: each block's down slab and the up's 10 slab + GEMM pairs
    // become the down's GEMM and one up GEMM (20 launches fewer a block), none past kPfShortRows
    CHECK_EQ(rq::hc_resident_launches(ours, 0, 4, false, false, true), size_t(4 * 2 * 20));
    CHECK_EQ(rq::hc_resident_launches(ours, 0, 4, false, false, false), size_t(0));
    CHECK_EQ(rq::prefill_chunk_launches(ours, Q4Placement::one(ours), 4096, 192),
             rq::prefill_chunk_launches(ours, Q4Placement::one(ours), 4096, 193) - 36 * (31 + 5) - 12 * (25 + 5));
    CHECK_EQ(rq::gdn_chunk_q4_launches(), size_t(6));
    CHECK_EQ(rq::gdn_call_rows(48), 256u);
    CHECK_EQ(gdn, size_t(62) + calls * rq::gdn_chunk_q4_launches());
    CHECK_EQ(rq::gdn_rows_launches(32, 4096), size_t(8 * 6));
    CHECK_EQ(rq::gdn_rows_launches(16, 3919), size_t(4 * 6));
    CHECK_EQ(rq::gdn_rows_launches(16, 1024), size_t(6));
    CHECK_EQ(rq::gdn_rows_launches(24, 8192), size_t(6));
    CHECK_EQ(qsa, size_t(60));
    CHECK_EQ(rq::pf_batches_gu(ours), 7u);
    CHECK_EQ(rq::pf_batches_dn(ours), 4u);
    CHECK_EQ(rq::pf_batch_blocks_gu(ours), 81u);
    CHECK_EQ(rq::pf_batch_blocks_dn(ours), 163u);
    CHECK_EQ(rq::pf_tiles(ours, rq::kPfC), 1200u);
    // the tap staging of a call's prompts: every run its drafter's window before its grid point and the rows from there
    // to its end, at every place of the end on the grid
    for (const uint32_t seqs : {1u, 2u, 4u, 8u, 16u})
      for (uint32_t end = 40000; end < 40000 + runtime::kRestoreGrid; ++end) {
        const uint32_t run = uint32_t(end - (runtime::prefill_grid_point(end) - 2048));
        CHECK(rq::df_staging_rows(2048, seqs, 65536) >= seqs * run);
      }
    CHECK_EQ(rq::df_staging_rows(2048, 1, 2048), 2048u);
    CHECK_EQ(rq::df_staging_rows(2048, 16, 16384), 16384u);   // never more than the call's rows
    // the sets that take the second binaries: short first chunks and deep ones of the kPfC walk, no wider walk
    CHECK(!rq::tp_short_set(2048, 0, 2048) && !rq::tp_short_set(2048, 7168, 1024));
    CHECK(rq::tp_short_set(2048, 3328, 768) && rq::tp_short_set(2048, 0, 1023) && rq::tp_short_set(2048, 16384, 2048));
    CHECK(!rq::tp_short_set(4096, 16384, 512) && !rq::tp_short_set(16384, 65536, 16384));
    CHECK_EQ(rq::pf_dense_rows(0, 2048), 2048u);
    CHECK_EQ(rq::pf_dense_rows(1000, 2048), 1051u);
    CHECK_EQ(rq::pf_dense_rows(2000, 2048), 51u);
    CHECK_EQ(rq::pf_dense_rows(2048, 2048), 3u);
    CHECK_EQ(rq::pf_dense_rows(4096, 2048), 0u);
    CHECK_EQ(rq::pf_dense_rows(2048, 2), 2u);
    const Qwen4ExpDesc t4 = rq::truncated(ours, 4);
    const Q4Placement one4 = Q4Placement::one(t4);
    struct Case { uint32_t pos, C; size_t want; const char* what; };
    for (const Case c : {Case{0, 2048, 1 + 3 * gdn + qsa + 1 + ple, "pos 0 (all dense)"},
                         Case{2048, 2048, 1 + 3 * gdn + qsa + 4 + ple, "pos 2048 (3 dense, 2045 sparse)"},
                         Case{4096, 2048, 1 + 3 * gdn + qsa + 3 + ple, "pos 4096 (all sparse)"},
                         Case{2000, 300, 1 + 3 * gdn_short + qsa_short + 4 + ple, "pos 2000 (51 dense of 300)"}}) {
      const size_t n = rq::prefill_chunk_launches(t4, one4, c.pos, c.C);
      CHECK_EQ(n, c.want - 2 - (c.C >= kernels::pf_moe::kQ4AixMinRows ? 4 : 0));   // the _AIX gate||up: no gather a layer
      std::printf("prefill: --layers 4 chunk at %s: %zu launches\n", c.what, n);
    }
    CHECK_EQ(rq::prefill_chunk_launches(t4, one4, 4096, 2048, true), 1 + 3 * gdn + qsa + 1 + ple - 6);   // injected
    const Q4Placement one48 = Q4Placement::one(ours);
    const size_t n48_0 = rq::prefill_chunk_launches(ours, one48, 0, 2048), n48_s = rq::prefill_chunk_launches(ours, one48, 4096, 2048);
    CHECK_EQ(n48_0, 1 + 36 * gdn + 12 * (qsa + 1) + ple - 94);
    CHECK_EQ(n48_s, 1 + 36 * gdn + 12 * (qsa + 3) + ple - 94);
    // below kQ4AixMinRows rows the gather stays: a launch a layer more
    CHECK_EQ(rq::prefill_chunk_launches(ours, one48, 0, 2047), rq::prefill_chunk_launches(ours, one48, 0, 2048) + 48);
    // a short chunk deep in the cache takes the deep select (one launch more a QSA layer); a wide one does not
    const uint32_t deep = 4 * kernels::qwen4exp::kSelDeep;
    CHECK_EQ(rq::prefill_chunk_launches(ours, one48, deep, 16), rq::prefill_chunk_launches(ours, one48, 4096, 16) + 12);
    CHECK_EQ(rq::prefill_chunk_launches(ours, one48, deep, 128), rq::prefill_chunk_launches(ours, one48, 4096, 128));
    // the scratch: the score rows [kPfC][max_len / 4] fp32 are the term that scales
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18);
    const rq::PrefillSizes p32 = rq::prefill_sizes(i18, 32768), p128 = rq::prefill_sizes(i18, 131072);
    CHECK_EQ(p128.scores, (size_t(2048) * 32768 + kernels::qwen4exp::kPfSelDeepRows * kernels::qwen4exp::kSelCandRow) * 4);
    CHECK_EQ(p128.total() - p32.total(), p128.scores - p32.scores);
    // one gate||up block (lent memory, no chunk writes it), the mw sort's counts and items
    CHECK_EQ(p32.w, rq::pf_block_gu_bytes(i18));
    CHECK_EQ(p32.cnt, size_t(32) * 512 * 4);
    CHECK_EQ(rq::pf_items(i18, 2048), uint32_t(856));   // (20480 + 512 x 63) / 64 + 32
    CHECK_EQ(p32.items, size_t(856) * 16);
    CHECK_EQ(p32.lists, size_t(4) * 2048 * rq::kListRow * 4);   // --layers 18: QSA layers 3, 7, 11, 15
    CHECK_EQ(p32.gdn, rq::gdn_scratch_sizes(i18, rq::kPfC).total());
    CHECK_EQ(rq::gdn_scratch_sizes(i18, rq::kPfC).A, size_t(0));
    CHECK(p32.gdn < rq::gdn_scratch_sizes(rq::kPfC).total());
    // Right-sized GDN scratch caps rows at gdn_call_rows() and drops unused A across 1-card and tp shapes.
    const Qwen4ExpDesc ours_tp = model::q4_tp_card(ours, 0);
    CHECK_EQ(rq::gdn_scratch_sizes(ours, rq::kPfC).total(), rq::gdn_scratch_sizes(ours, rq::kPfCWide).total());
    CHECK(rq::gdn_scratch_sizes(ours_tp, rq::kPfC).total() < rq::gdn_scratch_sizes(rq::kPfC).total());
    CHECK(rq::gdn_scratch_sizes(ours_tp, rq::kPfCShort).total() < rq::gdn_scratch_sizes(ours_tp, rq::kPfC).total());
    // Keep the original bounds on the rest of the plan after removing the unused GDN rows.
    const size_t saved = rq::gdn_scratch_sizes(rq::kPfC).total() - p32.gdn;
    CHECK(p32.total() > size_t(0.6e9) && p32.total() + saved > size_t(0.8e9));
    CHECK(p128.total() + saved < size_t(2.2e9));
    // the plan with prefill (32768): the prefill scratch is planned; the N that fit
    const std::vector<rq::DevicePlan> pp = rq::plan(i18, Q4Placement::one(i18), 32768, true, false, false, true);
    CHECK_EQ(pp[0].prefill_scratch, p32.total() + rq::pf_ring_bytes(i18, 0));   // + the read ahead's rows (the buffers
                                                                               // come with the tier: apply_tier)
    // a tp pair reads through the read ahead when its rows together reach kPfRingMinRows (a chunk alone: its own)
    CHECK_EQ(rq::prefill_state(i18, 32768), p32.total() + rq::pf_ring_bytes(i18, 0));
    CHECK(rq::pf_ring_staged(2048, 2048) && rq::pf_ring_staged(2048, 0) && rq::pf_ring_staged(640, 640));
    CHECK(!rq::pf_ring_staged(1279, 0) && !rq::pf_ring_staged(640, 639) && !rq::pf_ring_staged(64, 64));
    const uint32_t n1d = rq::layers_that_fit(ours, 32768, true, false, kCard, kReserve, false);
    const uint32_t n1p = rq::layers_that_fit(ours, 32768, true, false, kCard, kReserve, true);
    CHECK(n1p >= 1 && n1p <= n1d);
    const Qwen4ExpDesc t1p = rq::truncated(ours, n1p);
    CHECK(rq::fits(rq::plan(t1p, Q4Placement::one(t1p), 32768, true, false, false, true), caps, kReserve));
    // --max-len auto with prefill planned at --layers 18: the length that fits (0 if none)
    const uint32_t len_d = rq::max_len_that_fits(i18, Q4Placement::one(i18), true, false, caps, kReserve, 0, false);
    const uint32_t len_p = rq::max_len_that_fits(i18, Q4Placement::one(i18), true, false, caps, kReserve, 0, true);
    CHECK(len_p <= len_d);
    std::printf("prefill: 48 layers one card %zu launches a chunk at pos 0, %zu all sparse; prefill scratch "
                "--layers 18: %zu B at 32768 (scores %zu, weight batch %zu, xg %zu, GDN %zu, lists %zu), %zu B at 131072\n",
                n48_0, n48_s, p32.total(), p32.scores, p32.w, p32.xg, p32.gdn, p32.lists, p128.total());
    std::printf("prefill: at 32768 with the int8 head: layers_that_fit one card %u decode-only / %u with "
                "prefill; max_len auto --layers 18 one card %u decode-only / %u with prefill\n", n1d, n1p, len_d,
                len_p);
  }
  // --- 7. The routed-expert budget ------------------------------------------------------------------
  double f_ours_32k = 0;
  {
    std::FILE* out = budget_path ? std::fopen(budget_path, "w") : nullptr;
    if (budget_path && !out) {
      std::fprintf(stderr, "qwen4exp_plan_test: cannot write %s\n", budget_path);
      return 1;
    }
    const size_t block = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    CHECK_EQ(block, size_t(1740800) + 870400);
    CHECK_EQ(loader::q4_layer_bytes(ours, 0).experts(), size_t(1336934400));
    size_t lines = 0;
    for (const Qwen4ExpDesc* d : {&ours})
      for (uint32_t devices : {1u})
        for (uint32_t L : {4096u, 32768u, 131072u, 262144u})
          for (bool mtp : {false, true})
            for (bool prefill : {false, true}) {
              const Q4Placement pl = Q4Placement::one(*d);
              const std::vector<rq::DevicePlan> p = rq::plan(*d, pl, L, true, mtp, false, prefill);
              const rq::ExpertBudget b = rq::expert_budget(*d, pl, L, true, mtp, prefill, caps, kReserve);
              CHECK(b.max_len == L && b.devices == devices && b.mtp == mtp && b.prefill == prefill && b.int8_head);
              CHECK_EQ(b.routed_total, size_t(d->layers) * d->experts * block);
              size_t sum_cache = 0;
              for (uint32_t dev = 0; dev < devices; ++dev) {
                size_t routed = 0;
                for (uint32_t l = 0; l < pl.layers; ++l)
                  routed += size_t(d->experts) * (loader::q4_gate_up_block_bytes(*d) + loader::q4_down_block_bytes(*d));
                CHECK_EQ(b.first[dev], 0u);
                CHECK_EQ(b.end[dev], pl.layers);
                CHECK_EQ(b.non_routed[dev] + routed, p[dev].total());   // byte for byte
                const size_t used = b.non_routed[dev] + kReserve + 2 * b.ring[dev];   // with prefill the read ahead
                CHECK_EQ(b.cache[dev], used >= caps[dev] ? size_t(0) : caps[dev] - used);
                if (prefill) {   // its buffers: one layer's misses at the count a layer, the largest that leaves room
                  const size_t x = b.expert_bytes, Lh = pl.layers, n = b.cache[dev] / (Lh * x);
                  CHECK_EQ(b.ring[dev], (d->experts - n) * x);
                  CHECK(n == d->experts || (Lh * (n + 1) + 2 * (d->experts - n - 1)) * x > b.cache[dev] + 2 * b.ring[dev]);
                } else {
                  CHECK_EQ(b.ring[dev], size_t(0));
                }
                sum_cache += b.cache[dev];
              }
              for (uint32_t dev = devices; dev < model::kQ4TpCards; ++dev)
                CHECK(b.cache[dev] == 0 && b.non_routed[dev] == 0);
              const double f = std::min(1.0, double(sum_cache) / double(b.routed_total));
              CHECK_NEAR(b.f(), f, 1e-12);
              CHECK(b.f() > 0 && b.f() < 1);   // the full model does not fit one card whole
              const std::string j = rq::budget_json(b);
              CHECK(j.front() == '{' && j.back() == '}' && j.find('\n') == std::string::npos);
              CHECK(j.find("\"max_len\":" + std::to_string(L) + ",") != std::string::npos);
              CHECK(j.find("\"devices\":" + std::to_string(devices) + ",") != std::string::npos);
              CHECK(j.find("\"dense\":\"int4\"") != std::string::npos);
              CHECK(j.find("\"cache\":[") != std::string::npos && j.find("\"f\":") != std::string::npos);
              std::printf("budget-json %s\n", j.c_str());
              if (out) std::fprintf(out, "%s\n", j.c_str());
              ++lines;
              if (L == 32768 && mtp && prefill) f_ours_32k = b.f();
            }
    CHECK_EQ(lines, size_t(16));
    // The per-token byte model the projection reads (D and R; table): R = 48 x 10 experts,
    // R + D = every layer's read per token + the final mixer + the int8 lm_head; ours ~3.712 GB of D.
    for (const Qwen4ExpDesc* d : {&ours}) {
      const rq::ExpertBudget b = rq::expert_budget(*d, Q4Placement::one(*d), 32768, true, true, true, caps, kReserve);
      size_t reads = 0;
      for (uint32_t l = 0; l < d->layers; ++l) reads += loader::q4_layer_read_per_token(*d, l);
      CHECK_EQ(b.read_routed, size_t(48) * 10 * block);
      CHECK_EQ(b.read_non_routed + b.read_routed,
               reads + loader::q4_final_mixer_bytes(*d) + loader::q4_lm_head_bytes(*d, true));
      CHECK(b.read_mtp_step > loader::q4_lm_head_bytes(*d, true) && b.read_mtp_step < loader::q4_mtp_bytes(*d) +
                                                                                       loader::q4_lm_head_bytes(*d, true));
      std::printf("offload: per decode token: R %.3f GB, D %.3f GB (derived: 1.253 / 3.712), an MTP "
                  "draft step %.3f GB\n", b.read_routed / 1e9,
                  b.read_non_routed / 1e9, b.read_mtp_step / 1e9);
    }
    // Monotone in max_len: every term of the plan is non-decreasing, so the cache is not increasing.
    for (bool mtp : {false, true}) {
      const auto f_at = [&](uint32_t L) {
        return rq::expert_budget(ours, Q4Placement::one(ours), L, true, mtp, true, caps, kReserve).f();
      };
      CHECK(f_at(4096) >= f_at(32768) && f_at(32768) >= f_at(131072) && f_at(131072) >= f_at(262144));
    }
    if (out) std::fclose(out);
    std::printf("offload: f (ours, one card, 32768, int8 head + MTP head + prefill scratch) = %.4f%s%s\n", f_ours_32k,
                budget_path ? "; budget lines -> " : "", budget_path ? budget_path : "");
  }
  // --- 8. Tensor parallel ---------------------------------------------------------------
  {
    const Qwen4ExpDesc c0 = model::q4_tp_card(ours, 0), c1 = model::q4_tp_card(ours, 1);
    CHECK_EQ(c0.qkvz_n(), 8192u);
    CHECK_EQ(c0.qkvg_n(), 6656u);
    CHECK_EQ(c0.conv_rows(), 5120u);
    CHECK_EQ(c0.gdn_z_n(), 3072u);
    CHECK_EQ(c0.q_n(), 3072u);
    CHECK_EQ(c0.vocab, 124160u);
    CHECK_EQ(c0.vocab_used + c1.vocab_used, ours.vocab_used);
    CHECK_EQ(loader::q4_gate_up_block_bytes(c0) + loader::q4_down_block_bytes(c0), size_t(1305600));
    for (uint32_t l : {0u, 1u, 3u}) {   // a GDN layer, the PLE layer, a QSA layer
      const loader::Q4LayerBytes o = loader::q4_layer_bytes(ours, l), h = loader::q4_layer_bytes(c0, l);
      CHECK_EQ(h.hc_attn + h.hc_mlp + h.router + h.qsa_idx + h.qsa_small + h.ple,
               o.hc_attn + o.hc_mlp + o.router + o.qsa_idx + o.qsa_small + o.ple);
      CHECK_EQ(2 * h.experts(), o.experts());
      CHECK_EQ(2 * h.shared(), o.shared());
      CHECK_EQ(2 * (h.gdn_qkvz + h.gdn_out + h.qsa_qkvg + h.qsa_o), o.gdn_qkvz + o.gdn_out + o.qsa_qkvg + o.qsa_o);
      CHECK_EQ(h.gdn_ab, o.gdn_ab);   // a||b: both cards' 96 real columns of 128, as one card
    }
    CHECK(dies([&] { rq::tp_plan(ours, Q4Placement::one(ours), 16384, true, false); }));   // not the tp form
    const rq::ExpertBudget one = rq::expert_budget(ours, Q4Placement::one(ours), 16384, true, false, true, caps, kReserve);
    const rq::ExpertBudget t0 = rq::tp_expert_budget(ours, Q4Placement::tp2(ours, model::Q4TpEnds::Split), 16384, true,
                                                     false, true, caps, kReserve);
    CHECK_EQ(2 * t0.read_routed, one.read_routed);
    std::printf("tp plan: a card's reads a token: D %.3f GB (derivation 2.53: the hyper-connections 1.29 whole + "
                "half of the rest - it halved the router, indexer and PLE projections, which stay whole), R %.3f GB "
                "(0.627); one card's D %.3f, R %.3f\n", t0.read_non_routed / 1e9, t0.read_routed / 1e9,
                one.read_non_routed / 1e9, one.read_routed / 1e9);
    struct Cfg {
      const char* what;
      uint32_t max_len;
      bool mtp, prefill;
    };
    const double ple = rq::host_ple_bytes(ours, loader::Q4PleScale::Bf16);
    for (const Cfg& g : {Cfg{"b70-decode (16384, plain, prefill)", 16384, false, true},
                         Cfg{"b70-serve (65536, the MTP head, prefill)", 65536, true, true}}) {
      std::printf("tp plan: %s\n", g.what);
      for (model::Q4TpEnds e : {model::Q4TpEnds::Both, model::Q4TpEnds::Split}) {
        const Q4Placement tp = Q4Placement::tp2(ours, e);
        const std::vector<rq::DevicePlan> pl = rq::tp_plan(ours, tp, g.max_len, true, g.mtp, false, g.prefill);
        const rq::ExpertBudget b = rq::tp_expert_budget(ours, tp, g.max_len, true, g.mtp, g.prefill, caps, kReserve);
        size_t host = 0;
        for (uint32_t r = 0; r < 2; ++r) {
          const size_t routed = size_t(48) * 512 * b.expert_bytes;
          CHECK_EQ(b.non_routed[r] + routed, pl[r].total());
          const uint32_t n = uint32_t(rq::tp_card_f(b, r) * 512 + 0.5);
          host += size_t(48) * (512 - n) * b.expert_bytes;
          std::printf("tp plan:   tp ends %s card %u: weights %.3f GB (non-routed %.3f), kv %.3f, state+scratch+link "
                      "%.3f, prefill %.3f; cache %.3f GB -> %u experts a layer, f %.4f\n", model::q4_tp_ends_name(e), r,
                      pl[r].weights / 1e9, (pl[r].weights - routed) / 1e9, pl[r].kv / 1e9, pl[r].decode_state / 1e9,
                      pl[r].prefill_scratch / 1e9, b.cache[r] / 1e9, n, rq::tp_card_f(b, r));
        }
        std::printf("tp plan:   tp ends %s: pinned %.2f GB (the PLE table %.2f + both cards' host halves %.2f)\n",
                    model::q4_tp_ends_name(e), (ple + host) / 1e9, ple / 1e9, host / 1e9);
      }
    }
  }
  // l0-int8's split chunks: where a card's a||b rows land in the chunk's x rows (tp_ab_at: [C][kPfAbPitch] fp32, the GEMM's
  // rows padded to 256) is inside the peer's rows of the fin's fp32 x, at every chunk length of every width (with the
  // mixer's operands from bf16 - B70_FP32_OPS - x itself crosses)
  for (const uint32_t hidden : {ours.hidden, 2048u}) {   // Flash-Next's, Qwen4-35B-A3B's
    Qwen4ExpDesc d = ours;
    d.pf_int8 = true;
    d.hidden = hidden;
    if (!rq::pf_fp32(d, runtime::prefill::kQ4MixerX)) continue;
    for (const uint32_t R : {rq::kPfC, rq::kPfCWide, rq::kPfCLong, rq::kPfCMax}) {
      const size_t xf = rq::pf_x_rows(d, R).xf, row = size_t(hidden) * 4;
      for (uint32_t C = runtime::prefill::kPfSmallMaxRows + 1; C <= R; ++C) {
        const uint32_t cut = rq::tp_rows_cut(C);
        for (uint32_t r = 0; r < 2; ++r) {
          const size_t at = rq::tp_ab_at(d, R, C, r) - xf;
          const size_t end = at + size_t(runtime::prefill::pad256(C)) * kernels::qwen4exp::kPfAbPitch * 4;
          CHECK(at >= (r == 0 ? cut : 0) * row && end <= (r == 0 ? R : cut) * row);
        }
      }
    }
  }
  // A chunk whose selection the two cards split: the rows a card selected and the rows its peer did are the chunk's, each
  // once, and the attention's launches over their sparse rows are the ones tp_packed_launches plans (q4_qsa_pack,
  // q4_qsa_unpack and every attention launch past the first), the same on both cards.
  {
    uint32_t qsa = 0, split = 0;
    for (uint32_t l = 0; l < ours.layers; ++l) qsa += ours.is_qsa(l) ? 1 : 0;
    for (const uint32_t pos : {0u, 1024u, 2048u, 4096u, rq::kTpSplitFrom, 131072u, 262144u - rq::kPfCMax})
      for (uint32_t C = 1; C <= rq::kPfCMax; C += C < 4200 ? 1 : 509) {
        if (!rq::tp_split_rows(pos, C)) {
          CHECK_EQ(rq::tp_packed_launches(ours, pos, C), size_t(0));
          continue;
        }
        ++split;
        const uint32_t dense = rq::pf_dense_rows(pos, C);
        for (uint32_t r = 0; r < 2; ++r) {
          const auto mine = rq::tp_selected_rows(C, r), peer = rq::tp_selected_rows(C, 1 - r);
          CHECK((r == 0 ? mine : peer).first == 0 && (r == 0 ? mine : peer).second == (r == 0 ? peer : mine).first &&
                (r == 0 ? peer : mine).second == C);
          const size_t launches = (std::max(mine.first, dense) < mine.second ? 1 : 0) +
                                  (std::max(peer.first, dense) < peer.second ? 1 : 0);
          CHECK(launches >= 1);
          CHECK_EQ(rq::tp_packed_launches(ours, pos, C), qsa * (1 + launches));
        }
      }
    CHECK(split > 0);
  }
  // --- 9. The prompt pass's chunk rows (pf_chunk_choice) ----------------------------------------------------
  // The 4096-row scratch against the 2048-row one at the default settings (the int8 head, the MTP head, the default
  // reserve, 32.53 GB cards) - the whole model one card and tp (the embedding in host RAM):
  // what it adds to each card's plan (the prompt pass's experts), what of that decode keeps out of the experts' reach,
  // the projected decode either way and the rule's pick, with the routes uniform (no profile here: the test machine's profile,
  // beside the checkpoint, decides at load). --layers 18 on one card (every expert resident): the wide chunk.
  {
    const size_t xb = loader::q4_gate_up_block_bytes(ours) + loader::q4_down_block_bytes(ours);
    for (uint32_t L : {32768u, 65536u, 131072u}) {
      const rq::PrefillSizes n = rq::prefill_sizes(ours, L), w = rq::prefill_sizes(ours, L, rq::kPfCWide);
      CHECK(w.total() > n.total() && w.slab == n.slab && w.w == n.w && w.scores + size_t(kernels::qwen4exp::kPfSelDeepRows) * kernels::qwen4exp::kSelCandRow * 4 == 2 * n.scores && w.lists == 2 * n.lists);
      CHECK_EQ(rq::pf_lend_bytes(ours, L, rq::kPfC, nullptr, size_t(1) << 28),
               n.xg + n.w + n.h + n.partials + n.slab + n.gdn + n.o + n.q16 + n.attn_out + n.idx_f32 + n.xn + n.x +
                   n.down_f32 + n.y + (size_t(2) << 28));
      struct Form {
        const char* what;
        Q4Placement pl;
        bool tp;
      };
      for (const Form& f : {Form{"one card", Q4Placement::one(ours), false},
                            Form{"tp", Q4Placement::tp2(ours, model::Q4TpEnds::Split), true}}) {
        if (f.tp && L > 65536) continue;
        const auto at = [&](uint32_t rows) {
          return f.tp ? rq::tp_expert_budget(ours, f.pl, L, true, true, true, caps, kReserve, rows)
                      : rq::expert_budget(ours, f.pl, L, true, true, true, caps, kReserve, rows);
        };
        const rq::ExpertBudget bn = at(rq::kPfC), bw = at(rq::kPfCWide);
        CHECK(bn.pf_rows == rq::kPfC && bw.pf_rows == rq::kPfCWide);
        const rq::PfChunkChoice c = rq::pf_chunk_choice(ours, bn, bw, nullptr, f.tp);
        const size_t eb = f.tp ? bn.expert_bytes : xb;
        for (uint32_t i = 0; i < bn.devices; ++i) {
          CHECK(c.grow[i] > c.held[i] && c.held[i] > 0);
          std::printf("wide scratch: %s at %u, card %u: the 4096-row scratch adds %.3f GB (%zu experts%s of %zu cached), decode "
                      "keeps %.3f GB of it (%zu)\n", f.what, L, i, c.grow[i] / 1e9, c.grow[i] / eb, f.tp ? " halves" : "",
                      bn.cache[i] / eb, c.held[i] / 1e9, c.held[i] / eb);
        }
        std::printf("wide scratch: %s at %u: projected decode %.3f -> %.3f ms a token (%+.2f %%, uniform routes): %u rows\n",
                    f.what, L, c.ms_narrow, c.ms_wide, 100 * (c.ms_wide / c.ms_narrow - 1), c.rows);
        if (f.tp) CHECK_EQ(c.rows, rq::kPfCWide);   // tp: the wide chunk at every length
      }
    }
    const Qwen4ExpDesc i18 = rq::truncated(ours, 18);
    const Q4Placement p18 = Q4Placement::one(i18);
    const rq::PfChunkChoice c18 =
        rq::pf_chunk_choice(i18, rq::expert_budget(i18, p18, 32768, true, false, true, caps, kReserve),
                            rq::expert_budget(i18, p18, 32768, true, false, true, caps, kReserve, rq::kPfCWide), nullptr,
                            false);
    CHECK_EQ(c18.rows, rq::kPfCWide);
    CHECK(rq::fits(rq::plan(i18, p18, 32768, true, false, false, true, rq::kPfCWide), caps, kReserve));
    // --layers 18 (every expert resident): the int8 pass's 8192-row scratch where it leaves the resident slabs - a short
    // context does, the 4096-row one's at 524288 does not - and the bf16 pass's 4096
    for (const bool pf_int8 : {false, true})
      for (const uint32_t L : {32768u, 65536u, 524288u}) {
        Qwen4ExpDesc t = i18;
        t.pf_int8 = pf_int8;
        const auto at = [&](uint32_t rows) { return rq::expert_budget(t, p18, L, true, false, true, caps, kReserve, rows); };
        const auto slabs = [&](uint32_t rows) { return one_card_slabs(t, p18, L, false, rows); };
        const rq::PfChunkChoice c = rq::one_card_chunk_choice(t, at, nullptr, false, rq::kPfCMax, pf_int8, slabs);
        std::printf("--layers 18 one card %s at %u: chunk %u (slabs %zu / %zu bytes at 8192 / 4096 rows)\n",
                    pf_int8 ? "l0-int8" : "l0", L, c.rows, slabs(rq::kPfCLong), slabs(rq::kPfCWide));
        if (!pf_int8) CHECK(c.rows <= rq::kPfCWide);
        else CHECK_EQ(c.rows == rq::kPfCLong, slabs(rq::kPfCLong) >= slabs(rq::kPfCWide) && c.ms_wide <= c.ms_narrow * 1.01 && c.rows != rq::kPfCWide);
      }
    std::printf("wide scratch: --layers 18 one card at 32768 (every expert resident): %u rows, the scratch +%.3f GB\n", c18.rows,
                c18.grow[0] / 1e9);
  }
  // --- 10. The DFlash drafter's rows (--spec dflash) --------------------------------------
  {
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i8 = loader::DraftFormat::Int8;
    const uint32_t L = 32768;
    // the drafter's weights and the 2-bit copy of the int8 head (runtime::dflash::drafter_plan's candidate term)
    const size_t weights = runtime::dflash::drafter_plan(dd, ours.hidden, ours.vocab, i8, true).weights;
    const size_t want = rq::dflash_plan_bytes(dd, ours.hidden, ours.vocab, L, i8);
    CHECK(want > weights);
    const size_t verify_extra =
        rq::scratch_sizes(ours, L, rq::kDfRows).total() -
        rq::scratch_sizes(ours, L, rq::kM).total();
    // one card: the drafter's bytes in `drafter`, the head's not in `weights`, the total the sum of its parts
    const auto p0 = rq::plan(ours, Q4Placement::one(ours), L, true, false);
    const auto pm = rq::plan(ours, Q4Placement::one(ours), L, true, true);
    const auto pd = rq::plan(ours, Q4Placement::one(ours), L, true, false, false, false, rq::kPfC, &dd, i8);
    CHECK(pd[0].dflash && !pd[0].mtp && pd[0].drafter == want);
    CHECK_EQ(pd[0].weights, p0[0].weights);      // the MTP head is not loaded under --spec dflash
    CHECK(pd[0].weights != pm[0].weights);
    CHECK_EQ(pd[0].scratch - p0[0].scratch, verify_extra);   // the verify rows: the 8-row lists'
    const rq::VerifySizes vs = rq::verify_sizes(ours, Q4Placement::one(ours), rq::kDfRows);
    CHECK_EQ(pd[0].state - p0[0].state, vs.gdn_pend + vs.ple_gated + vs.ple_gn + vs.wide_idx);
    CHECK_EQ(pd[0].total(),
             pd[0].model + pd[0].kv + pd[0].decode_state + pd[0].prefill_scratch + pd[0].int8 + pd[0].drafter);
    // the expert budget: the drafter's bytes and the verify rows lower the cache, so fewer experts fit
    const size_t extra = pd[0].total() - p0[0].total();
    const auto b0 = rq::expert_budget(ours, Q4Placement::one(ours), L, true, false, false, caps, kReserve);
    const auto bd = rq::expert_budget(ours, Q4Placement::one(ours), L, true, false, false, caps, kReserve, rq::kPfC, &dd, i8);
    CHECK_EQ(bd.cache[0], b0.cache[0] >= extra ? b0.cache[0] - extra : 0);
    CHECK(bd.f() <= b0.f() + 1e-12);
    // tp: the drafter split - its layers, ring and buffers on card 0, the int8 head, the selector, the vocabulary
    // halves' rows and the staging on card 1; the two cards' terms add up to the whole drafter beside the whole head
    // and card 1's half of the 2-bit copy with its rows, and card 0's window staging (its rows under the gated
    // residuals' row split)
    {
      const Q4Placement tp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
      const auto pt = rq::tp_plan(ours, tp, L, true, false, false, false, rq::kPfC, &dd, i8);
      const size_t head = rq::tp_drafter_split_head_bytes(dd, ours.hidden, ours.vocab, L, i8),
                   halves = rq::tp_drafter_halves_bytes(dd, ours.hidden, ours.vocab, L, i8);
      CHECK(pt[0].dflash && pt[1].dflash && head > 0);
      CHECK(halves > size_t(124160 / 16) * (ours.hidden / 64) * 72 * 4);
      const uint32_t taps = uint32_t(dd.taps.size()), w = dd.max_window();
      const size_t staging = rq::df_staging_bytes(ours.hidden, taps, rq::df_staging_rows(w, 1, rq::kTpPfChunks * rq::kPfC));
      CHECK_EQ(pt[0].drafter + pt[1].drafter, want - rq::df_staging_bytes(ours.hidden, taps, w) +
                                                  rq::tp_drafter_head_bytes(ours) + halves + 2 * staging);
      CHECK(pt[0].drafter > pt[1].drafter - rq::tp_drafter_head_bytes(ours));
      std::printf("dflash tp: card 0 %.3f GB (the layers), card 1 %.3f GB (the int8 head %.3f + the head side %.3f + "
                  "the staging)\n", pt[0].drafter / 1e9, pt[1].drafter / 1e9, rq::tp_drafter_head_bytes(ours) / 1e9,
                  head / 1e9);
    }
    std::printf("dflash (--spec dflash, int8 linears): weights %.3f GB + buffers %.3f GB = %.3f GB on the last device; "
                "one card experts that fit %zu -> %zu (f %.4f -> %.4f), total %.3f GB\n",
                weights / 1e9, (want - weights) / 1e9, want / 1e9, b0.cache[0] / b0.expert_bytes,
                bd.cache[0] / bd.expert_bytes, b0.f(), bd.f(), pd[0].total() / 1e9);
  }
  // --- 11. Startup's planning at every prompt-pass scratch ------------------------------------------------
  // the calls cli/qwen4exp_decode.h makes before a load (host memory and the routing profile aside: every wide
  // candidate is tried), then the plan and budget at every scratch width
  {
    const Q4Placement tp = Q4Placement::tp2(ours, model::Q4TpEnds::Split);
    size_t cases = 0;
    for (const bool pf_int8 : {false, true})
      for (const bool kv8 : {false, true})
        for (const uint32_t L : {65536u, 98304u, 131072u})
          for (const bool mtp : {false, true}) {
            Qwen4ExpDesc d = ours;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            const std::string what = std::string(pf_int8 ? "l0-int8" : "l0") + (kv8 ? ", kv int8" : ", kv bf16") +
                                     " at " + std::to_string(L) + (mtp ? ", MTP" : "");
            const auto tp_at = [&](uint32_t rows) {
              return rq::tp_expert_budget(d, tp, L, true, mtp, true, caps, kReserve, rows);
            };
            try {
              // tp's chunk choice, host memory holding the long scratch's tier or not
              for (const bool host : {true, false}) {
                const auto fits = [&](const rq::ExpertBudget&) { return host; };
                const rq::PfChunkChoice ct = rq::tp_chunk_choice(d, L, tp_at, fits, nullptr);
                (void)rq::tp_plan(d, tp, L, true, mtp, false, true, ct.rows);
                (void)tp_at(ct.rows);
                CHECK(ct.wide == (host && L <= rq::kPfCLongMaxLen ? rq::kPfCLong : rq::kPfCWide) ||
                      (host && ct.wide == rq::kPfCMax));
                if (ct.rows == rq::kPfCMax) {   // 16384 rows: every expert resident, decode level
                  CHECK(host && rq::all_resident(d, tp_at(rq::kPfCMax), true));
                  CHECK(ct.ms_wide <= ct.ms_narrow * (1.0 + rq::kPfWideDecodeBar));
                }
                // a shape set built up to 8192 rows plans no wider
                CHECK(rq::tp_chunk_choice(d, L, tp_at, fits, nullptr, rq::kPfCLong).rows <= rq::kPfCLong);
              }
              for (const uint32_t rows : {rq::kPfC, rq::kPfCWide, 8192u, rq::kPfCMax}) {   // every --prefill-chunk width
                CHECK_EQ(rq::pf_wide_rows(rows), rows);
                (void)rq::tp_plan(d, tp, L, true, mtp, false, true, rows);
                (void)tp_at(rows);
              }
              // one card's chunk choice: 8192 rows only on the int8 pass, the plan at its rows built
              {
                const Q4Placement one = Q4Placement::one(d);
                const auto one_at = [&](uint32_t rows) {
                  return rq::expert_budget(d, one, L, true, mtp, true, caps, kReserve, rows);
                };
                const auto slabs = [&](uint32_t rows) { return one_card_slabs(d, one, L, mtp, rows); };
                const rq::PfChunkChoice c1 = rq::one_card_chunk_choice(d, one_at, nullptr, false, rq::kPfCMax, pf_int8, slabs);
                CHECK(c1.rows == rq::kPfC || c1.rows == rq::kPfCWide || (pf_int8 && c1.rows == rq::kPfCLong));
                CHECK(rq::one_card_chunk_choice(d, one_at, nullptr, false, rq::kPfCWide, pf_int8, slabs).rows <= rq::kPfCWide);
                if (c1.rows == rq::kPfCLong) CHECK(slabs(rq::kPfCLong) >= slabs(rq::kPfCWide));
                (void)rq::plan(d, one, L, true, mtp, false, true, c1.rows);
                CHECK_EQ(one_at(c1.rows).pf_rows, c1.rows);
                if (c1.rows == rq::kPfCLong) CHECK(c1.ms_wide <= c1.ms_narrow * (1.0 + rq::kPfWideDecodeBar));
                std::printf("one card %s: chunk %u\n", what.c_str(), c1.rows);
              }
              ++cases;
            } catch (const std::exception& e) {
              std::fprintf(stderr, "startup planning refused (%s): %s\n", what.c_str(), e.what());
              CHECK(false);
            }
          }
    std::printf("startup planning: %zu configurations (tp, l0 / l0-int8, kv bf16 / int8, 65536-131072, MTP off / on) "
                "plan at every scratch width\n", cases);
  }
  // --- 12. The read ahead holds every miss ----------------------------------------------------------------
  // one card and tp, l0 / l0-int8, kv bf16 / int8, the default and the largest context, the MTP head or the DFlash
  // drafter (int4, b70-serve's): at the chunk rows startup picks, the budget's ring is each device's misses a layer
  // under the tier it fills (no expert read in place by a staged chunk) and the plan with that tier fits
  {
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    size_t cases = 0;
    for (const char* mode : {"one card", "tp"})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t L : {65536u, 131072u})
            for (const bool dflash : {false, true}) {
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              const bool tp = std::strcmp(mode, "tp") == 0;
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const std::string what = std::string(mode) + (pf_int8 ? ", l0-int8" : ", l0") +
                                       (kv8 ? ", kv int8" : ", kv bf16") + " at " + std::to_string(L) +
                                       (dflash ? ", DFlash" : ", MTP");
              try {
                const Q4Placement pl = tp ? Q4Placement::tp2(d, model::Q4TpEnds::Split) : Q4Placement::one(d);
                const auto at = [&](uint32_t rows) {
                  return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4)
                            : rq::expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4);
                };
                const uint32_t rows =
                    !tp ? rq::one_card_chunk_choice(d, at, nullptr, false, rq::kPfCMax, pf_int8,
                                                    [&](uint32_t r) { return one_card_slabs(d, pl, L, mtp, r, df, i4); }).rows
                        : rq::tp_chunk_choice(d, L, at, [](const rq::ExpertBudget&) { return true; }, nullptr)
                              .rows;
                const rq::ExpertBudget b = at(rows);
                std::string line;
                if (tp) {
                  const std::vector<rq::DevicePlan> pd = rq::tp_plan(d, pl, L, true, mtp, false, true, rows, df, i4);
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    const Qwen4ExpDesc card = model::q4_tp_card(d, r);
                    const rq::ExpertTier t = rq::tp_fill_tier(d, b, r, nullptr);
                    CHECK_EQ(b.ring[r], rq::pf_ring_buffer(card, t.n_vram(0)));
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, card, t);
                    CHECK_EQ(c[0].prefill_scratch, pd[r].prefill_scratch + 2 * b.ring[r]);
                    fit.push_back(c[0]);
                    line += std::format(" card {}: {} halves a layer resident, ring {:.0f} MiB;", r, t.n_vram(0),
                                        b.ring[r] / 1048576.0);
                  }
                  CHECK(rq::fits(fit, caps, kReserve));
                } else {
                  std::vector<rq::DevicePlan> pd = rq::plan(d, pl, L, true, mtp, false, true, rows, df, i4);
                  const rq::ExpertTier t = rq::fill_tier(d, b, nullptr);
                  rq::apply_tier(pd, d, t);
                  for (uint32_t dev = 0; dev < pl.devices; ++dev) {
                    CHECK_EQ(b.ring[dev], rq::pf_ring_buffer(d, t.n_vram(0)));
                    line += std::format(" device {}: {} experts a layer resident, ring {:.0f} MiB;", dev, t.n_vram(0),
                                        b.ring[dev] / 1048576.0);
                  }
                  CHECK(rq::fits(pd, caps, kReserve));
                }
                std::printf("read ahead: %s, %u rows:%s\n", what.c_str(), rows, line.c_str());
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "read ahead planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
    std::printf("read ahead: %zu configurations, every staged miss in the read ahead\n", cases);
  }

  // --- 12b. An int3 export (routed experts int3, every layer or the first half: a partial export) under tp --------------
  // l0 / l0-int8, kv bf16 / int8, MTP, at the default context, at --max-len auto and at the trained context (262144):
  // b70-serve's planner (cli::qwen4exp::settle) starts at each. The fill takes the int3 layers whole first; where the
  // context or a wider prompt chunk leaves some int3 expert halves in host memory, the cards read them through the
  // table (the CPU route computes int4 only) and the idle prefill scratch is lent to them as to int4 ones.
  {
    size_t cases = 0;
    for (const bool partial : {false, true})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const cli::MaxLenArg len :
               {cli::MaxLenArg{false, 65536}, cli::MaxLenArg{true, 0}, cli::MaxLenArg{false, 262144}}) {
            Qwen4ExpDesc d = ours;
            d.forms.routed_bits.assign(d.layers, 3);
            if (partial) std::fill(d.forms.routed_bits.begin() + d.layers / 2, d.forms.routed_bits.end(), 4);
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            const std::string ls = len.is_auto ? "auto" : std::to_string(len.value);
            const cli::qwen4exp::DecodeArgs a = serve_args(d, true, false, len, true, nullptr);
            cli::qwen4exp::Settled st;
            try {
              st = settle_quiet(d, a, snapshot);
            } catch (const std::exception& e) {
              std::fprintf(stderr, "int3 tp (%s, %s, %s, --max-len %s) refused: %s\n", partial ? "first half int3" : "every layer int3",
                           pf_int8 ? "l0-int8" : "l0", kv8 ? "kv int8" : "kv bf16", ls.c_str(), e.what());
              CHECK(false);
              continue;
            }
            CHECK(st.tier && st.tier1);
            uint32_t int3_off = 0, int4_kept = 0;
            for (const rq::ExpertTier* t : {&*st.tier, &*st.tier1})
              for (uint32_t l = 0; l < t->layers; ++l) {
                if (d.forms.int3(l)) int3_off += t->experts - t->n_vram(l);
                else int4_kept += t->n_vram(l);
              }
            std::printf("int3 tp (%s, %s, %s, --max-len %s): max_len %u, %u rows, routed experts %.2f GB, int3 halves "
                        "off the cards %u, int4 halves on them %u\n", partial ? "first half int3" : "every layer int3",
                        pf_int8 ? "l0-int8" : "l0", kv8 ? "kv int8" : "kv bf16", ls.c_str(), st.max_len,
                        st.pf_rows, loader::q4_routed_bytes(d) / 1e9, int3_off, int4_kept);
            if (len.is_auto) CHECK(st.max_len >= 65536u);
            else CHECK_EQ(st.max_len, len.value);
            if (!partial && !len.is_auto && len.value == 262144) CHECK(int3_off > 0u);   // the context takes VRAM from experts
            ++cases;
          }
    std::printf("int3 tp planning: %zu configurations\n", cases);
    // a tp card's prompt chunk with layers 0-11 int3 (the partial export's): an int3 layer adds q4_rot_x and q4_rot_h
    // (l0), and the rotated rows' quantiser and pf_moe_i8_hquant (l0-int8) - the count tp_end checks the chunk against
    // (under q4_int3: two, q4_rot_x_quant and q4_rot_h_quant)
    for (const bool pf_int8 : {false, true}) {
      Qwen4ExpDesc d = ours;
      d.pf_int8 = pf_int8;
      const Qwen4ExpDesc c4 = model::q4_tp_card(d, 0);
      d.forms.routed_bits.assign(d.layers, 4);
      std::fill(d.forms.routed_bits.begin(), d.forms.routed_bits.begin() + 12, 3);
      const Qwen4ExpDesc c3 = model::q4_tp_card(d, 0);
      for (const uint32_t C : {2048u, 4096u})
        CHECK_EQ(rq::prefill_device_launches(c3, Q4Placement::one(c3), 0, 0, C, false, false, false),
                 rq::prefill_device_launches(c4, Q4Placement::one(c4), 0, 0, C, false, false, false) +
                     12 * (pf_int8 ? (rq::pf_fp32(c3, runtime::prefill::kQ4Int3) ? 2 : 4) : 2));
    }
  }

  // --- 12c. The int3 layers' MoE block in two parts on a tp card -----------------------------------------------
  {
    // the rows kept between them lie past what the other chunks' gated residuals write in xg ([rows][hc_n] fp32), apart
    // from each other and inside xg, on both passes and caches
    for (const bool partial : {false, true})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t rows : {rq::kPfC, rq::kPfCWide, 8192u}) {
            Qwen4ExpDesc d = ours;
            d.forms.routed_bits.assign(d.layers, 3);
            if (partial) std::fill(d.forms.routed_bits.begin() + d.layers / 2, d.forms.routed_bits.end(), 4);
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            const Qwen4ExpDesc c = model::q4_tp_card(d, 1);
            const rq::PfRotKeep k = rq::pf_rot_keep(c, rows);
            const size_t T = size_t(rq::pf_tiles(c, rows)) * rq::kPfTm;
            CHECK(rq::pf_rot_two_parts(c, rows));
            CHECK(k.h >= size_t(rows) * c.hc_n() * 4 && k.h % 64 == 0 && k.hq % 64 == 0 && k.send % 64 == 0);
            CHECK(k.hq - k.h == T * c.moe_inter * (rq::pf_fp32(c, runtime::prefill::kQ4Int3) ? 4 : 2));
            CHECK(k.send - k.hq == (pf_int8 ? T * (c.moe_inter + c.moe_inter / 64 * 4) : 0));
            CHECK(k.end == k.send + T * 64 * 4 && k.end <= rq::prefill_sizes(c, 262144, rows).xg);
            CHECK(rq::pf_routed_rows(c, rows) >= rows * c.top_k && rq::pf_routed_rows(c, rows) + rows <= T);
            CHECK(rq::tp_pf_dev_sizes(d, rows, false).rot_box / rq::kTpPfChunks >=
                  size_t(rq::pf_routed_rows(c, rows)) * 64 * 4);
          }
  }

  // --- 13. The prompt pass's widths a shape set is built at (pf_widest_built, pf_asked_rows) ----------------------------
  // the planner (cli/qwen4exp_decode.h) picks no chunk wider than the widest whose binaries exist: here `built` is the
  // names of the widths listed, Flash-Next at all four, q4m at 2048 and 4096
  {
    namespace kq = kernels::qwen4exp;
    const auto names_at = [](const Qwen4ExpDesc& d, bool tp, std::vector<uint32_t> widths) {
      std::set<std::string> n;
      for (const uint32_t w : widths) {
        for (const std::string& v : tp ? kq::tp_prefill_variants(d, true, w) : kq::prefill_variants(d, true, w)) n.insert(v);
        n.insert(kq::pf_ple_gather_variant(true, w, true, kq::shapes(d)));   // the staged gather (--n-gram-location ssd)
      }
      return n;
    };
    const auto widest = [](const Qwen4ExpDesc& d, bool tp, const std::set<std::string>& n) {
      return rq::pf_widest_built(d, tp, true, [&](const std::string& v) { return n.count(v) != 0; });
    };
    const Qwen4ExpDesc fn = model::qwen4exp();
    CHECK_EQ(widest(fn, false, names_at(fn, false, {2048, 4096, 8192, 16384})), rq::kPfCMax);
    CHECK_EQ(widest(fn, true, names_at(fn, true, {2048, 4096, 8192})), 8192u);
    Qwen4ExpDesc g2 = fn;   // q4m's widths (kq::kQwen4Moe)
    g2.hidden = 2048;
    g2.hc_low = 256;
    g2.q_heads = 16;
    g2.gdn_k_heads = 16;
    g2.gdn_v_heads = 32;
    g2.experts = 256;
    g2.top_k = 8;
    g2.moe_inter = g2.shared_inter = 512;
    g2.ple_dim = 128;
    CHECK(kq::shapes_of(g2) == &kq::kQwen4Moe);
    check_i8_sums(fn);
    check_i8_sums(g2);
    CHECK_EQ(widest(g2, false, names_at(g2, false, {2048})), rq::kPfC);
    CHECK_EQ(widest(g2, false, names_at(g2, false, {2048, 4096})), rq::kPfCWide);
    std::set<std::string> gap = names_at(g2, false, {2048, 4096, 8192});   // one 4096-row binary missing: 2048
    for (const std::string& v : kq::prefill_variants(g2, true, rq::kPfCWide))
      if (!names_at(g2, false, {2048}).count(v)) {
        gap.erase(v);
        break;
      }
    CHECK_EQ(widest(g2, false, gap), rq::kPfC);
    std::set<std::string> no_st = names_at(g2, false, {2048, 4096});   // the 4096-row staged gather missing: 2048
    no_st.erase(kq::pf_ple_gather_variant(true, rq::kPfCWide, true, kq::kQwen4Moe));
    CHECK_EQ(widest(g2, false, no_st), rq::kPfC);
    CHECK_EQ(rq::pf_asked_rows(3000, rq::kPfCWide), rq::kPfCWide);
    CHECK_EQ(rq::pf_asked_rows(5000, rq::kPfCMax), 8192u);
    throws_naming("built up to 4096 rows", [] { rq::pf_asked_rows(5000, rq::kPfCWide); });
    std::printf("prompt-pass widths: Flash-Next up to %u rows (tp 8192), q4m up to the widest built\n",
                rq::kPfCMax);
  }
  // --- 14. Several requests on the KV page pool ---------------------------------------------------------------
  {
    // the pool on each device: one request's K / V, scales and keys at the cap, shared page by page
    for (const bool kv8 : {false, true})
      for (const uint32_t n : {2u, 4u, 8u, 16u}) {
        Qwen4ExpDesc one = ours, pooled = ours;
        one.kv8 = pooled.kv8 = kv8;
        pooled.seqs = n;
        const uint32_t L = 65536;
        const Q4Placement p1 = Q4Placement::one(ours);
        CHECK(rq::pooled(pooled) && !rq::pooled(one));
        CHECK_EQ(rq::pool_pages(pooled, L), runtime::kv_pages(L));
        {   // a descriptor's own pool size (qwen4exp_pool_test's: every request at the cap)
          Qwen4ExpDesc wide = pooled;
          wide.pool_pages = n * runtime::kv_pages(L);
          CHECK_EQ(rq::pool_pages(wide, L), n * runtime::kv_pages(L));
        }
        CHECK_EQ(rq::pool_pages(one, L), 0u);
        CHECK_EQ(rq::pool_rows(pooled, L), L);
        {
          const rq::PoolSizes ps = rq::pool_sizes(pooled, p1, L, &pooled);
          const rq::PersistentSizes flat = rq::persistent_sizes(one, p1, L), own = rq::persistent_sizes(pooled, p1, L);
          CHECK_EQ(ps.kv, flat.kv);
          CHECK_EQ(ps.kv_scale, flat.kv_scale);
          CHECK_EQ(ps.idx_keys, flat.idx_keys);
          CHECK(own.kv == 64 && own.kv_scale == 64 && own.idx_keys == 64);   // a request's own: one line each
          CHECK_EQ(own.idx_tail, flat.idx_tail);
          CHECK_EQ(own.state(), flat.state());
          CHECK_EQ(ps.page_table, size_t(n) * runtime::kv_pages(L) * 4);
          const rq::MtpSizes mf = rq::mtp_sizes(one, L, rq::kWideRows), mp = rq::mtp_sizes(pooled, L, rq::kWideRows);
          CHECK_EQ(ps.mtp_kv, mf.kv);
          CHECK_EQ(ps.mtp_idx_keys, mf.idx_keys);
          CHECK(mp.kv == 64 && mp.idx_keys == 64 && mp.hh == mf.hh);
          // the plan without the head (its verify over several requests is a stage of its own): the pool once,
          // every request's own (its tails, state, scratch) n times
          const rq::PoolSizes pn = rq::pool_sizes(pooled, p1, L);
          const rq::DevicePlan a = rq::plan(one, p1, L, true, false)[0], b = rq::plan(pooled, p1, L, true, false)[0];
          CHECK_EQ(b.state, n * a.state + pn.page_table);
          CHECK_EQ(b.scratch, n * a.scratch);
          CHECK_EQ(b.kv, n * own.kv_total() + gs_kv(pn));
        }
        throws_naming("at most " + std::to_string(rq::kMaxSeqs), [&] {
          Qwen4ExpDesc five = pooled;
          five.seqs = rq::kMaxSeqs + 1;
          (void)rq::pool_sizes(five, p1, L);
        });
      }
    // the snapshot runs through a scattered table: the bytes and host order of kv_runs, each piece inside its page
    {
      Qwen4ExpDesc d = ours;
      d.seqs = 2;
      const uint32_t L = 8192, rows = rq::pool_rows(d, L);   // 8 pages
      const Q4Placement one = Q4Placement::one(d);
      const std::vector<uint32_t> table = {5, 2, 7, 0};      // the request's positions [0, 8192)
      for (const auto& [b, e] : std::vector<std::pair<uint32_t, uint32_t>>{{0, 8192}, {2048, 6000}, {100, 104}, {0, 0}}) {
        const std::vector<rq::SnapRun> flat = rq::kv_runs(d, one, rows, b, e, true);
        const std::vector<rq::SnapRun> pg = rq::paged_kv_runs(d, one, rows, b, e, true, table);
        size_t fb = 0, pb = 0;
        for (const rq::SnapRun& r : flat) fb += r.bytes;
        for (const rq::SnapRun& r : pg) pb += r.bytes;
        CHECK_EQ(fb, pb);
        CHECK_EQ(pb, rq::kv_snapshot_bytes(d, b, e, true));
        size_t at = 0;   // the pieces in kv_runs' order: each tensor's run cut, never reordered
        for (const rq::SnapRun& r : flat) {
          size_t got = 0;
          while (got < r.bytes) {
            CHECK(at < pg.size() && pg[at].tensor == r.tensor);
            got += pg[at++].bytes;
          }
          CHECK_EQ(got, r.bytes);
        }
      }
    }
    // every mode, pass, KV form and proposer at 2, 4, 8 and 16 requests, the int4 export and the int3 one (every routed
    // expert int3; one request is 12b's): the default and the longest auto keeps
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    size_t cases = 0;
    for (const bool int3 : {false, true})
    for (const char* mode : {"one card", "tp"})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const bool dflash : {false, true})
            for (const uint32_t n : {2u, 4u, 8u, 16u}) {
              Qwen4ExpDesc d = ours;
              if (int3) d.forms.routed_bits.assign(d.layers, 3);
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const bool tp = std::strcmp(mode, "tp") == 0, one = !tp;
              if (n > rq::max_seqs(one ? 1 : 2)) continue;   // 8 a card
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const auto place = [&](uint32_t) {
                return tp ? Q4Placement::tp2(d, model::Q4TpEnds::Split) : Q4Placement::one(d);
              };
              const auto at = [&](const Q4Placement& pl, uint32_t L, uint32_t rows) {
                return tp ? rq::tp_expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4)
                          : rq::expert_budget(d, pl, L, true, mtp, true, caps, kReserve, rows, df, i4);
              };
              // the longest of 65536 / 131072 / 262144 that keeps every card an expert cache (settle's walk)
              uint32_t longest = 65536;
              for (uint32_t L = 131072; L <= d.trained_max_len && !one; L *= 2) {
                const rq::ExpertBudget b = at(place(L), L, rq::kPfC);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
                longest = L;
              }
              for (const uint32_t L : {65536u, longest}) {
                const std::string what = std::format("{}{} requests, {}, {}, kv {}, {} at {}", int3 ? "int3, " : "", n, mode,
                                                     pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                                     dflash ? "DFlash" : "MTP", L);
                try {
                  const Q4Placement pl = place(L);
                  const std::vector<rq::DevicePlan> pd =
                      tp ? rq::tp_plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4)
                         : rq::plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4);
                  // the pool on every device: one request's KV at the cap
                  for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                    const Qwen4ExpDesc c = tp ? model::q4_tp_card(d, dev) : d;
                    const Q4Placement pc = tp ? Q4Placement::one(c) : pl;
                    const bool head = mtp && pl.holds_mtp(dev);
                    const rq::PoolSizes ps = rq::pool_sizes(c, pc, L, head ? &d : nullptr);
                    CHECK(pd[dev].kv >= ps.kv + ps.idx_keys + (head ? ps.mtp_kv : 0));
                    // an idle request's own buffers (Qwen4ExpBuffers::lend_regions) hold experts for the tier: at
                    // least one whole expert (both blocks) a device, at the card's widths
                    const rq::PersistentSizes own = rq::persistent_sizes(c, pc, L);
                    const rq::ScratchSizes sc = rq::scratch_sizes(c, L, rq::kWideRows);
                    const rq::VerifySizes vs = rq::verify_sizes(c, pc, rq::kWideRows);
                    const size_t lend = own.gdn_state + own.conv_ring + sc.H + sc.xn + sc.x + sc.partials + sc.down_f32 +
                                        sc.inj + sc.ab + sc.gdn_o + sc.idx_f32 + sc.idx_q + sc.scores + sc.attn_q +
                                        sc.attn_gate + sc.attn_part + sc.attn_out + sc.moe_h + sc.y + sc.ple_e +
                                        sc.ple_kv + vs.gdn_pend + vs.wide_idx + vs.ple_gated + vs.ple_gn;
                    CHECK(lend >= loader::q4_gate_up_block_bytes(c) + loader::q4_down_block_bytes(c));
                  }
                  if (dflash) {   // the drafter: one request's term, a session a further request, the row tables,
                                  // the prompt tap staging for a call's passes (one card one, tp kTpPfChunks)
                    Qwen4ExpDesc d1 = d;
                    d1.seqs = 1;
                    const std::vector<rq::DevicePlan> p1 =
                        tp ? rq::tp_plan(d1, pl, L, true, false, false, true, rq::kPfC, df, i4)
                           : rq::plan(d1, pl, L, true, false, false, true, rq::kPfC, df, i4);
                    const size_t more = rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n);
                    CHECK(more > rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n - 1));
                    if (n > 8) {   // the tables: the draft's at sixteen blocks, the rows projection's two at eight each
                      const runtime::dflash::DFlashSizes one1 =
                          runtime::dflash::sizes(dd, d.hidden, d.vocab, L, i4, true);
                      const runtime::dflash::RowsSizes r = runtime::dflash::rows_sizes(one1, n);
                      CHECK_EQ(r.seqs, size_t(768));
                      CHECK_EQ(r.proj_seqs, size_t(1024));
                      CHECK_EQ(rq::dflash_seqs_bytes(dd, d.hidden, d.vocab, L, i4, n),
                               (n - 1) * one1.SessionSizes::total() + r.seqs + r.proj_seqs + r.rows_taps);
                    }
                    size_t got = 0, alone = 0;
                    for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                      CHECK(pd[dev].drafter >= p1[dev].drafter);   // no card's share shrinks
                      got += pd[dev].drafter;
                      alone += p1[dev].drafter;
                    }
                    const uint32_t taps = uint32_t(dd.taps.size()), w = dd.max_window(),
                                   call = (tp ? rq::kTpPfChunks : 1) * rq::kPfC;
                    const size_t staged = rq::df_staging_bytes(d.hidden, taps, rq::df_staging_rows(w, n, call)) -
                                          rq::df_staging_bytes(d.hidden, taps, rq::df_staging_rows(w, 1, call));
                    // the draft scratch at the batched pass's rows (four blocks, eight past four requests)
                    const uint32_t rows = rq::df_draft_rows(d, i4);
                    CHECK_EQ(rows, n > 4 ? 64u : 32u);
                    const size_t wide = rq::dflash_plan_bytes(dd, d.hidden, d.vocab, L, i4, rows) -
                                        rq::dflash_plan_bytes(dd, d.hidden, d.vocab, L, i4, 8);
                    // (under tp the head side's buffers grow with the rows too: tp_drafter_halves_bytes)
                    CHECK(got >= alone + more + staged + wide);
                    if (rows == 8) CHECK_EQ(got, alone + more + staged);
                    // the sessions beside the layers on card 0, the staging on card 1
                    if (tp) CHECK(pd[1].drafter >= p1[1].drafter + staged);
                    if (tp && rows == 8) CHECK_EQ(pd[1].drafter, p1[1].drafter + staged);
                    // tp: a group's row card at 16 rows (past 4 requests two groups and the 32-row list's card; past
                    // 8 the 64-row list's card and one row card at 16 rows for the steps of 2..4 requests) beside
                    // every request's
                    if (tp)
                      for (const rq::DevicePlan& p : pd) {
                        const Qwen4ExpDesc c = model::q4_tp_card(d, p.device);
                        const size_t s16 = rq::scratch_sizes(c, L, rq::kWideRows).total(),
                                     s32 = rq::scratch_sizes(c, L, rq::kTpRows).total(),
                                     s64 = rq::scratch_sizes(c, L, rq::kTpRows64).total();
                        CHECK(p.scratch >=
                              (n > 8 ? (n + 1) * s16 + s64 : (n + (n > 4 ? 2 : 1)) * s16 + (n > 4 ? s32 : 0)));
                      }
                    if (tp && n > 8) {   // the 16-row row card's bytes
                      const auto row = tp_card_bytes(d, pl, L, df, i4, pd);
                      for (uint32_t r = 0; r < 2; ++r)
                        CHECK(row[r] >= rq::scratch_sizes(model::q4_tp_card(d, r), L, rq::kWideRows).total());
                      std::printf("pool: %s - the 16-row row card %.3f / %.3f GB (card 0 / 1)\n", what.c_str(),
                                  row[0] / 1e9, row[1] / 1e9);
                    }
                  }
                  if (tp) {   // with the tier the plan fits both cards
                    const rq::ExpertBudget b = at(pl, L, rq::kPfC);
                    std::vector<rq::DevicePlan> fit;
                    for (uint32_t r = 0; r < 2; ++r) {
                      std::vector<rq::DevicePlan> c{pd[r]};
                      rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                      fit.push_back(c[0]);
                    }
                    CHECK(rq::fits(fit, caps, kReserve));
                    std::printf("pool: %s - f %.4f, the pool %.3f GB a card\n", what.c_str(), b.f(),
                                pd[0].kv / 1e9);
                  }
                  ++cases;
                } catch (const std::exception& e) {
                  std::fprintf(stderr, "pool planning refused (%s): %s\n", what.c_str(), e.what());
                  CHECK(false);
                }
              }
            }
    std::printf("pool: %zu configurations (int4 / int3 experts; one card, tp; l0 / l0-int8; kv bf16 / int8; MTP / "
                "DFlash; 2, 4, 8 and 16 requests; 65536 and the longest auto) planned\n", cases);
  }
  // --- 15. A model without a PLE layer (the dense Qwen4: q4d's widths) - every pass and mode, no PLE bytes -----------
  {
    Qwen4ExpDesc q = ours;
    q.model_type = "qwen4";
    q.name = "qwen4-27b";
    q.layers = 64;
    q.hidden = 5120;
    q.hc_low = 640;
    q.trained_max_len = 1048576;
    q.q_heads = 24;
    q.kv_heads = 4;
    q.gdn_k_heads = 16;
    q.gdn_v_heads = 48;
    q.idx_heads = 16;
    q.idx_dim = 256;
    q.experts = q.top_k = q.moe_inter = q.shared_inter = 0;
    q.dense_inter = 17408;
    q.dense_gu_s = 8;
    q.dense_dn_s = 4;
    q.gate_silu = true;
    q.ple_layer = Qwen4ExpDesc::kNoPle;
    q.ngram = q.ple_heads = q.ple_dim = q.ple_conv_taps = q.ple_dilation = q.ple_eos = q.ple_pad = 0;
    q.ple_base = q.ple_seed = 0;
    q.qsa_layer.clear();
    for (uint32_t l = 0; l < q.layers; ++l) q.qsa_layer.push_back(l % 4 == 3);
    CHECK(!q.has_ple() && rq::min_layers(q) == 1 && rq::min_layers(ours) == 2 && rq::truncated(q, 1).layers == 1);
    CHECK_EQ(rq::host_ple_bytes(q, loader::Q4PleScale::Bf16), size_t(0));
    for (uint32_t l = 0; l < q.layers; ++l) CHECK_EQ(loader::q4_layer_bytes(q, l).ple, size_t(0));
    // the low rank's 640 down rows and 4 inject rows pad to 656: the prompt pass's down_f32 at pitch 768 a row, and a
    // block's resident slabs the down's 20480 x 768 and the up's 1280 x 20480 bf16 (+ the int8 copy, 20480 x (640 + 4))
    CHECK(q.hc_down_rows() == 656 && kernels::qwen4exp::shapes_of(q) == &kernels::qwen4exp::kQwen4Dense);
    CHECK_EQ(rq::prefill_sizes(q, 65536, rq::kPfC).down_f32, size_t(rq::kPfC) * 768 * 4);
    CHECK_EQ(rq::hc_slab_plan(q, 0, 1, false).bytes, size_t(2) * 20480 * (768 + 1280) * 2);
    {
      Qwen4ExpDesc q8 = q;
      q8.pf_int8 = true;
      CHECK_EQ(rq::hc_slab_plan(q8, 0, 1).bytes, size_t(2) * (size_t(20480) * (768 + 1280) * 2 + size_t(20480) * 644));
    }
    uint32_t plans = 0;
    for (const bool kv8 : {false, true})
      for (const bool i8 : {false, true})
        for (const uint32_t n : {1u, 4u, 8u, 16u})
          for (const int mode : {0, 2}) {   // one card, tp
            if (n > rq::max_seqs(mode == 0 ? 1 : 2)) continue;   // 8 a card
            Qwen4ExpDesc d = q;
            d.kv8 = kv8;
            d.pf_int8 = i8;
            d.seqs = n;
            const Q4Placement pl = mode == 0 ? Q4Placement::one(d) : Q4Placement::tp2(d, model::Q4TpEnds::Split);
            const auto plan_at = [&](uint32_t L) {
              return mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
            };
            // --max-len auto's walk on a dense model (no expert tier): the longest whose plan fits the cards, doubling
            // from 65536 up to the trained 1M
            const std::array<size_t, model::kQ4TpCards> caps = {kCard, kCard};
            uint32_t longest = 0;
            for (uint32_t L = 65536; L <= d.trained_max_len && rq::fits(plan_at(L), caps, kReserve); L *= 2)
              longest = L;
            std::printf("q4d %s, %u request(s), %s, kv %s: --max-len auto's plan fits up to %u\n",
                        mode == 0 ? "one card" : "tp", n, i8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", longest);
            for (const uint32_t L : {65536u, longest, d.trained_max_len}) {   // the auto floor, auto's, the trained 1M
              if (L == 0) continue;
              const std::vector<rq::DevicePlan> p = plan_at(L);
              CHECK_EQ(p.size(), size_t(mode == 0 ? 1 : 2));
              for (uint32_t dev = 0; dev < pl.devices; ++dev) {
                const Qwen4ExpDesc c = mode == 2 ? model::q4_tp_card(d, dev) : d;
                CHECK_EQ(rq::persistent_sizes(c, mode == 2 ? Q4Placement::one(c) : pl, L).ple,
                         size_t(64));   // an empty group's one line
                const rq::ScratchSizes ss = rq::scratch_sizes(c, L, rq::kM);
                for (const size_t b : {ss.ple_e, ss.ple_kv, ss.ple_ids, ss.ple_consts}) CHECK_EQ(b, size_t(64));   // one line each
              }
              ++plans;
            }
          }
    std::printf("no PLE layer (q4d's widths, 64 layers, HC low rank 640): %u plans (one card / tp x bf16 / int8 KV x "
                "l0 / l0-int8 x 1 / 4 / 8 / 16 requests x 65536 / auto's longest / 1048576) with no PLE bytes\n", plans);
  }
  // --- 16. Qwen4-35B-A3B (q4m's widths, from its config) - every mode, pass and KV form, 1 / 2 / 4 requests -----------
  // at the auto floor (65536) and the longest context that keeps every card an expert cache, up to the trained 1M: the
  // plan builds, the pool holds one request's KV at the cap on each device, and with the tier it fits the cards
  {
    std::string types;
    for (uint32_t l = 0; l < 40; ++l) types += std::string(l ? "," : "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
    const std::string cfg =
        R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"hc_count":4,)"
        R"("hc_lowrank":256,"vocab_size":248320,"max_position_embeddings":1048576,"linear_num_key_heads":16,)"
        R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
        R"("num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_head_dim":128,)"
        R"("indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"hidden_act":"silu",)"
        R"("output_gate_type":"sigmoid","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
        R"("shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,)"
        R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"make_ngram_vocab_size_divisible_by":512,)"
        R"("ngram_vocab_size_base":10000000,"eos_token_id":248044,"mtp_num_hidden_layers":1,"num_hidden_layers":40,)"
        R"("rms_norm_eps":1e-06,"full_attention_interval":4,"rope_parameters":{"partial_rotary_factor":0.25,)"
        R"("rope_theta":10000000,"rope_type":"default"},"layer_types":[)" + types + "]}}";
    const Qwen4ExpDesc m = model::qwen4exp_desc(common::json::parse(cfg), ours.forms);
    CHECK(m.name == "qwen4-35b-a3b" && m.layers == 40 && m.trained_max_len == 1048576u);
    CHECK(kernels::qwen4exp::shapes_of(m) == &kernels::qwen4exp::kQwen4Moe);
    size_t cases = 0;
    uint32_t longest_seen = 0;
    for (const int mode : {0, 2})   // one card, tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u, 8u, 16u}) {
            if (n > rq::max_seqs(mode == 0 ? 1 : 2)) continue;   // 8 a card
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const auto place = [&](uint32_t) {
              return mode == 2 ? Q4Placement::tp2(d, model::Q4TpEnds::Split) : Q4Placement::one(d);
            };
            const auto budget = [&](const Q4Placement& pl, uint32_t L) {
              return mode == 2 ? rq::tp_expert_budget(d, pl, L, true, true, true, caps, kReserve)
                               : rq::expert_budget(d, pl, L, true, true, true, caps, kReserve);
            };
            uint32_t longest = 65536;
            for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
              try {
                const rq::ExpertBudget b = budget(place(L), L);
                if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
              } catch (const std::exception&) {
                break;
              }
              longest = L;
            }
            longest_seen = std::max(longest_seen, longest);
            // --max-len auto keeps every routed expert on the cards (a host expert on PCIe 3.0 costs far more than
            // auto's 1 % slack): the residency bound reaches the floor, and at it the chunk the plan takes leaves no
            // expert in host memory (tp with 4 requests at 1M left 80 expert halves of card 1 there)
            {
              const auto at_rows = [&](uint32_t L, uint32_t rows) {
                return mode == 2 ? rq::tp_expert_budget(d, place(L), L, true, true, true, caps, kReserve, rows)
                                 : rq::expert_budget(d, place(L), L, true, true, true, caps, kReserve, rows);
              };
              const uint32_t R = rq::auto_resident_len(d, 65536, d.trained_max_len, rq::kPfCWide, at_rows, mode == 2);
              CHECK(R >= 65536u);
              const rq::PfChunkChoice ch =
                  mode == 2 ? rq::tp_chunk_choice(d, R, [&](uint32_t rows) { return at_rows(R, rows); },
                                                  [](const rq::ExpertBudget&) { return true; }, nullptr, rq::kPfCLong)
                            : rq::one_card_chunk_choice(d, [&](uint32_t rows) { return at_rows(R, rows); }, nullptr, false,
                                                        rq::kPfCMax, pf_int8,
                                                        [&](uint32_t rows) { return one_card_slabs(d, place(R), R, true, rows); });
              // tp the long scratch up to kPfCLongMaxLen when it keeps them all, one card the int8 pass's
              CHECK(ch.rows == rq::kPfCWide || (mode == 2 && R <= rq::kPfCLongMaxLen && ch.rows == rq::kPfCLong) ||
                    (mode == 0 && pf_int8 && ch.rows == rq::kPfCLong));
              CHECK(rq::all_resident(d, at_rows(R, ch.rows), mode == 2));
              if (R < d.trained_max_len) CHECK(!rq::all_resident(d, at_rows(2 * R, rq::kPfCWide), mode == 2));
              if (mode == 0)   // the int8 pass's 8192 rows where the resident slabs survive them, a shorter context than R's
                for (const uint32_t L : {65536u, 131072u, 262144u, R}) {
                  if (L > R) continue;
                  const rq::PfChunkChoice cl = rq::one_card_chunk_choice(
                      d, [&](uint32_t rows) { return at_rows(L, rows); }, nullptr, false, rq::kPfCMax, pf_int8,
                      [&](uint32_t rows) { return one_card_slabs(d, place(L), L, true, rows); });
                  CHECK(pf_int8 || cl.rows <= rq::kPfCWide);
                  if (pf_int8 && kv8 && n == 1 && (L == 65536 || L == 131072)) CHECK_EQ(cl.rows, rq::kPfCLong);
                  if (pf_int8 && kv8 && n == 1 && L == 524288) CHECK_EQ(cl.rows, rq::kPfCWide);   // --max-len auto's pick
                  std::printf("one card chunk: Qwen4-35B-A3B %u request(s), %s, kv %s at %u: %u rows\n", n,
                              pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", L, cl.rows);
                }
              std::printf("auto residency: Qwen4-35B-A3B %s, %u request(s), %s, kv %s: every expert resident up to %u "
                          "(chunk %u)\n", mode == 0 ? "one card" : "tp", n,
                          pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", R, ch.rows);
            }
            for (const uint32_t L : {65536u, longest}) {
              const char* mn = mode == 0 ? "one card" : "tp";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, MTP at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", L);
              try {
                const Q4Placement pl = place(L);
                const std::vector<rq::DevicePlan> pd =
                    mode == 2 ? rq::tp_plan(d, pl, L, true, true, false, true) : rq::plan(d, pl, L, true, true, false, true);
                CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                if (n > 1)
                  for (uint32_t dev = 0; dev < pd.size(); ++dev) {
                    const Qwen4ExpDesc c = mode == 2 ? model::q4_tp_card(d, dev) : d;
                    const Q4Placement pc = mode == 2 ? Q4Placement::one(c) : pl;
                    const bool head = mode == 2 ? pl.holds_mtp(dev) : dev + 1 == pl.devices;
                    const rq::PoolSizes ps = rq::pool_sizes(c, pc, L, head ? &d : nullptr);
                    CHECK(pd[dev].kv >= ps.kv + ps.idx_keys + (head ? ps.mtp_kv : 0));
                  }
                if (n > 1 && mode == 0) {   // one card: every request's scratch and the shared 16 rows' stage's
                                            // (Qwen4ExpEngine::build_rows: b70-serve and qwen4exp_mtp_test's seqs build it)
                  Qwen4ExpDesc d1 = d;
                  d1.seqs = 1;
                  CHECK_EQ(pd[0].scratch, n * rq::plan(d1, pl, L, true, true, false, true)[0].scratch +
                                              (n > 4 ? 2 : 1) * rq::scratch_sizes(d, L, rq::kWideRows).total());
                }
                const rq::ExpertBudget b = budget(pl, L);
                std::vector<rq::DevicePlan> fit;
                if (mode == 2) {
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                } else {
                  fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                }
                CHECK(rq::fits(fit, caps, kReserve));
                if (mode == 2)   // the prompt pass's rows startup picks (8192 up to kPfCLongMaxLen when they fit)
                  std::printf("%s: chunk %u\n", what.c_str(), tp_rows_fit(d, L, true, nullptr, loader::DraftFormat::Int8));
                const auto before = fit;
                const auto slab_bytes = rq::reserve_mixer_slabs(d, pl, fit, caps, kReserve);
                CHECK(rq::fits(fit, caps, kReserve));
                for (uint32_t dev = 0; dev < fit.size(); ++dev) {
                  CHECK_EQ(fit[dev].prefill_scratch - before[dev].prefill_scratch, slab_bytes[dev]);
                  CHECK_EQ(fit[dev].kv, before[dev].kv);
                  CHECK_EQ(fit[dev].weights, before[dev].weights);
                  const auto card = mode == 2 ? model::q4_tp_card(d, dev) : d;
                  const size_t want = rq::mixer_slab_plan(card, fit[dev].first, fit[dev].end).bytes;
                  CHECK(slab_bytes[dev] == 0 || slab_bytes[dev] == want);
                }
                if (n == 1 && mode == 0 && L == 65536) {
                  std::printf("one card at 65536 (%s): mixer slabs %zu bytes\n", pf_int8 ? "l0-int8" : "l0", slab_bytes[0]);
                  CHECK_EQ(slab_bytes[0], pf_int8 ? size_t(1279262720) : size_t(2558525440));
                }
                // the hyper-connection slabs after them: only where the plan leaves room, never moving the rest
                const auto with_mixer = fit;
                const auto hc_bytes = rq::reserve_hc_slabs(d, pl, fit, caps, kReserve);
                CHECK(rq::fits(fit, caps, kReserve));
                for (uint32_t dev = 0; dev < fit.size(); ++dev) {
                  CHECK_EQ(fit[dev].prefill_scratch - with_mixer[dev].prefill_scratch, hc_bytes[dev]);
                  CHECK_EQ(fit[dev].kv, with_mixer[dev].kv);
                  const auto card = mode == 2 ? model::q4_tp_card(d, dev) : d;
                  if (pf_int8) {
                    namespace kq = kernels::qwen4exp;
                    const auto variants = kq::pf_int8_variants(card, kq::shapes(d));
                    CHECK(std::find(variants.begin(), variants.end(), kq::pf_hcfin_i8_variant(card.hidden)) !=
                          variants.end());
                  }
                  const size_t full = rq::hc_slab_plan(card, fit[dev].first, fit[dev].end).bytes;
                  const size_t bf16 = rq::hc_slab_plan(card, fit[dev].first, fit[dev].end, false).bytes;
                  const size_t base = with_mixer[dev].total() + kReserve;
                  const size_t expected = base + full <= caps[dev] ? full : base + bf16 <= caps[dev] ? bf16 : 0;
                  CHECK_EQ(hc_bytes[dev], expected);
                }
                if (n == 1 && mode == 0 && L == 65536) std::printf("one card at 65536 (%s): hyper-connection slabs %zu bytes\n",
                                                                   pf_int8 ? "l0-int8" : "l0", hc_bytes[0]);
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B: %zu configurations (one card, tp; l0 / l0-int8; kv bf16 / int8; 1, 2, 4, 8 and 16 "
                "requests; 65536 and the longest auto, up to %u) planned and fit\n", cases, longest_seen);
    // four cards (--parallel replica-tp): N requests as two pairs, a pair planned as tp for ceil(N / 2) - the 1, 2,
    // 4, 8 and 16 above, so every N in {1, 2, 4, 8, 16, 32} is a planned configuration; N = 1 keeps the second pair idle
    // and 33 are refused (cli::qwen4exp::check_seqs, b70-serve's limit for this family)
    {
      cli::PipelineArgs args;
      cli::parse_parallel("replica-tp", args);
      for (const uint32_t total : {1u, 2u, 4u, 8u, 16u, 2 * rq::kMaxSeqs}) {
        cli::qwen4exp::check_seqs(args, total, "Qwen4-35B-A3B");
        const uint32_t per_pair = cli::per_pair_requests(total, cli::pair_count(4));
        CHECK(per_pair == 1 || per_pair == 2 || per_pair == 4 || per_pair == 8 || per_pair == 16);
        CHECK(per_pair <= rq::max_seqs(2));
      }
    }
    {
      cli::PipelineArgs args;
      cli::parse_parallel("replica-tp", args);
      bool refused = false;
      try {
        cli::qwen4exp::check_seqs(args, 2 * rq::kMaxSeqs + 1, "Qwen4-35B-A3B");
      } catch (const std::runtime_error&) {
        refused = true;
      }
      CHECK(refused);
    }
    // --parallel replica --max-num-seqs 16: 8 requests on each card's one-card engine, planned as one card at 8 above
    // (the drafter's cases below); the requests are accepted, --spec auto takes the drafter, and --spec dflash
    // serves them; tp too (16 requests on tp: the 64-row list beside the drafter).
    {
      cli::PipelineArgs args;
      cli::parse_parallel("replica", args);
      cli::qwen4exp::check_seqs(args, 16, "Qwen4-35B-A3B");
      const uint32_t slots = cli::qwen4exp::dflash_slots("Qwen4-35B-A3B", cli::Parallel::Replica,
                                                         cli::dflash::kDflashSlots);
      CHECK_EQ(slots, rq::kMaxSeqsCard);
      CHECK(cli::qwen4exp::auto_keeps_head("drafter", cli::Parallel::Replica, 8, slots, "Qwen4-35B-A3B").empty());
      CHECK(cli::qwen4exp::auto_keeps_head("drafter", cli::Parallel::One, 8,
                                           cli::qwen4exp::dflash_slots("Qwen4-35B-A3B", cli::Parallel::One,
                                                                       cli::dflash::kDflashSlots),
                                           "Qwen4-35B-A3B")
                .empty());
      for (const char* m : {"Qwen4-35B-A3B", "Qwen3.8-Flash-Next"})
        CHECK(cli::qwen4exp::auto_keeps_head(
                  "drafter", cli::Parallel::Tp, 8,
                  cli::qwen4exp::dflash_slots(m, cli::Parallel::Tp, cli::dflash::kDflashSlots), m)
                  .empty());
    }
    // Both drafter formats on one card and tp, with 1 to 16 requests. Each prefill backend and KV format
    // fits at 65536 and the longest context the planner finds, including the drafter's session allocations.
    model::DFlashDesc qd;
    qd.version = 2;
    qd.layers = 5;
    qd.hidden = 2048;
    qd.q_heads = 16;
    qd.kv_heads = 2;
    qd.head_dim = 128;
    qd.inter = 6144;
    qd.vocab = 248320;
    qd.block = 8;
    qd.mask_id = 248077;
    qd.taps = {19, 23, 27, 31, 35};
    qd.window.assign(5, 2048);
    qd.causal.assign(5, true);
    qd.conv_group = 16;
    qd.conv_taps = 2;
    qd.sel_rank = 256;
    qd.sel_top_k = 16;
    qd.eps = 1e-6f;
    qd.theta = 1e7;
    model::check_qwen4_moe_dflash(qd);
    model::check_dflash_target(qd, {m.name, m.layers, m.hidden, m.vocab});
    size_t df_cases = 0;
    for (const loader::DraftFormat format : {loader::DraftFormat::Int8, loader::DraftFormat::Int4G64}) {
      for (const int mode : {0, 2})   // one card, tp
        for (const bool pf_int8 : {false, true})
          for (const bool kv8 : {false, true})
            for (const uint32_t n : {1u, 2u, 4u, 8u, 16u}) {
              if (n > rq::max_seqs(mode == 0 ? 1 : 2)) continue;   // 8 a card
              Qwen4ExpDesc d = m;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const bool tp = mode == 2;
              const auto place = [&](uint32_t) {
                return tp ? Q4Placement::tp2(d, model::Q4TpEnds::Split) : Q4Placement::one(d);
              };
              const auto budget = [&](const Q4Placement& pl, uint32_t L) {
                return tp ? rq::tp_expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfC, &qd, format)
                          : rq::expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfC, &qd, format);
              };
              uint32_t longest = 65536;
              for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
                try {
                  const rq::ExpertBudget b = budget(place(L), L);
                  if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
                } catch (const std::exception&) {
                  break;
                }
                longest = L;
              }
              for (const uint32_t L : {65536u, longest}) {
                const char* mn = mode == 0 ? "one card" : "tp";
                const std::string what =
                    std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, {} drafter at {}", n, mn,
                                pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                format == loader::DraftFormat::Int4G64 ? "int4" : "int8", L);
                try {
                  const Q4Placement pl = place(L);
                  const std::vector<rq::DevicePlan> pd =
                      tp ? rq::tp_plan(d, pl, L, true, false, false, true, rq::kPfC, &qd, format)
                         : rq::plan(d, pl, L, true, false, false, true, rq::kPfC, &qd, format);
                  CHECK_EQ(pd.size(), size_t(mode == 0 ? 1 : 2));
                  size_t drafter = 0;
                  for (const rq::DevicePlan& p : pd) {
                    CHECK(!p.mtp);
                    drafter += p.drafter;
                  }
                  // the draft scratch at the batched pass's rows: the int4 drafter's four blocks beside several,
                  // eight past four requests
                  const uint32_t rows = rq::df_draft_rows(d, format);
                  CHECK_EQ(rows, n > 4 && format == loader::DraftFormat::Int4G64 ? 64u
                                 : n > 1 && format == loader::DraftFormat::Int4G64 ? 32u
                                                                                   : 8u);
                  CHECK(drafter >= rq::dflash_plan_bytes(qd, d.hidden, d.vocab, L, format, rows) +
                                       (n > 1 ? rq::dflash_seqs_bytes(qd, d.hidden, d.vocab, L, format, n) : 0));
                  if (n > 8) {   // the tables: the draft's at sixteen blocks, the rows projection's two at eight each
                    const runtime::dflash::DFlashSizes one1 =
                        runtime::dflash::sizes(qd, d.hidden, d.vocab, L, format, true);
                    const runtime::dflash::RowsSizes r = runtime::dflash::rows_sizes(one1, n);
                    CHECK_EQ(r.seqs, size_t(768));
                    CHECK_EQ(r.proj_seqs, size_t(1024));
                    CHECK_EQ(rq::dflash_seqs_bytes(qd, d.hidden, d.vocab, L, format, n),
                             (n - 1) * one1.SessionSizes::total() + r.seqs + r.proj_seqs + r.rows_taps);
                  }
                  if (n > 1 && !tp)   // one card: a group's shared 16 rows' stage beside every request's 8 rows
                                      // (past 4 requests two groups and the 32-row list's stage)
                    for (const rq::DevicePlan& p : pd)
                      CHECK(p.scratch >= n * rq::scratch_sizes(d, L, rq::kDfRows).total() +
                                             (n > 4 ? 2 : 1) * rq::scratch_sizes(d, L, rq::kWideRows).total() +
                                             (n > 4 ? rq::scratch_sizes(d, L, rq::kTpRows).total() : 0));
                  // tp: a group's row card at 16 rows (past 4 requests two groups and the 32-row list's card; past 8
                  // the 64-row list's card and one row card at 16 rows for the steps of 2..4 requests) beside every
                  // request's
                  if (n > 1 && tp)
                    for (const rq::DevicePlan& p : pd) {
                      const Qwen4ExpDesc c = model::q4_tp_card(d, p.device);
                      const size_t s16 = rq::scratch_sizes(c, L, rq::kWideRows).total(),
                                   s32 = rq::scratch_sizes(c, L, rq::kTpRows).total(),
                                   s64 = rq::scratch_sizes(c, L, rq::kTpRows64).total();
                      CHECK(p.scratch >=
                            (n > 8 ? (n + 1) * s16 + s64 : (n + (n > 4 ? 2 : 1)) * s16 + (n > 4 ? s32 : 0)));
                    }
                  if (tp && n > 8) {   // the 16-row row card's bytes
                    const auto row = tp_card_bytes(d, pl, L, &qd, format, pd);
                    for (uint32_t r = 0; r < 2; ++r)
                      CHECK(row[r] >= rq::scratch_sizes(model::q4_tp_card(d, r), L, rq::kWideRows).total());
                    std::printf("%s: the 16-row row card %.3f / %.3f GB (card 0 / 1)\n", what.c_str(), row[0] / 1e9,
                                row[1] / 1e9);
                  }
                  const rq::ExpertBudget b = budget(pl, L);
                  std::vector<rq::DevicePlan> fit;
                  if (tp) {
                    for (uint32_t r = 0; r < 2; ++r) {
                      std::vector<rq::DevicePlan> c{pd[r]};
                      rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                      fit.push_back(c[0]);
                    }
                  } else {
                    fit = pd;
                    rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                  }
                  CHECK(rq::fits(fit, caps, kReserve));
                  if (tp) std::printf("%s: chunk %u\n", what.c_str(), tp_rows_fit(d, L, false, &qd, format));
                  ++df_cases;
                } catch (const std::exception& e) {
                  std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                  CHECK(false);
                }
              }
            }
    }
    std::printf("Qwen4-35B-A3B with its DFlash 2 drafter: %zu configurations (one card, tp; l0 / l0-int8; kv bf16 / "
                "int8; int8 and int4 drafters; 1, 2, 4, 8 and 16 requests; 65536 and the longest auto) planned and fit\n",
                df_cases);
    // the pool's growth into the expert cache (elastic_case), every mode, pass and KV form
    ElasticStat es;
    for (const bool tp : {false, true})
      for (const bool i8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 4u, 8u, 16u}) {
            if (n > rq::max_seqs(tp ? 2 : 1)) continue;
            for (const cli::MaxLenArg len : {cli::MaxLenArg{true, 0}, cli::MaxLenArg{false, 65536}})
              elastic_case(es, m, tp, i8, kv8, n, len, snapshot);
          }
    std::printf("Qwen4-35B-A3B's KV pool growing into the expert cache: %zu plans (one card, tp; l0 / l0-int8; kv bf16 "
                "/ int8; 1, 4, 8 and 16 requests; --max-len auto and 65536), %zu of them may borrow, up to %u segments\n",
                es.cases, es.growing, es.most);
    // the prompt pass's resident slabs (slab_case): every mode, pass and KV form, 1 and the most requests (and tp's 8,
    // the most with the drafter's row cards), the MTP head and the DFlash 2 drafter, at --max-len auto (the default)
    // and the trained 1M (the largest): on two 32.53 GB cards auto keeps them resident everywhere; at 1M they stay
    // resident only where every routed expert still fits
    SlabStat ss;
    for (const bool tp : {false, true})
      for (const bool i8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, rq::kMaxSeqsCard, rq::kMaxSeqs})
            for (const bool drafter : {false, true}) {
              if (n > rq::max_seqs(tp ? 2 : 1)) continue;

              Qwen4ExpDesc d = m;
              d.pf_int8 = i8;
              d.kv8 = kv8;
              d.seqs = n;
              const cli::qwen4exp::Settled at = slab_case(ss, d, tp, cli::MaxLenArg{true, 0}, !drafter,
                                                          drafter ? &qd : nullptr, snapshot);
              CHECK(at.slabs_held[0] != 0);
              // one card past 4 requests at the trained 1M with bf16 KV leaves the card short of every routed expert
              // (MTP: 32.008 GB of the card's 32.53 before the default reserve; the drafter: experts to host memory):
              // refused with a line that names --kv-cache int8, the MTP head and the drafter alike; with int8 KV every
              // case starts (any other refusal stops the test)
              const bool bf16_bound = !tp && n > 4 && !kv8;
              std::string refused;
              const cli::qwen4exp::Settled top =
                  slab_case(ss, d, tp, cli::MaxLenArg{false, d.trained_max_len}, !drafter, drafter ? &qd : nullptr,
                            snapshot, {kCard, kCard}, bf16_bound ? &refused : nullptr);
              CHECK_EQ(!refused.empty(), bf16_bound);
              // and the context auto settled at, asked for: every expert stays resident, so it starts
              if (bf16_bound)
                slab_case(ss, d, tp, cli::MaxLenArg{false, at.max_len}, !drafter, drafter ? &qd : nullptr, snapshot);
              if (!refused.empty()) {
                CHECK(refused.find("does not fit with the bf16 KV cache: add --kv-cache int8, or lower "
                                   "--max-num-seqs") != std::string::npos);
                std::printf("one card past 4 requests: Qwen4-35B-A3B %s, kv bf16, %u requests, %s at %u refused: "
                            "%.120s\n", i8 ? "l0-int8" : "l0", n, drafter ? "DFlash" : "MTP", d.trained_max_len,
                            refused.c_str());
              }
              std::printf("resident slabs: Qwen4-35B-A3B %s, %s, kv %s, %u request(s), %s: --max-len auto -> %u with "
                          "%.3f GB a card held; at %u %s\n", tp ? "tp" : "one card", i8 ? "l0-int8" : "l0",
                          kv8 ? "int8" : "bf16", n, drafter ? "DFlash" : "MTP", at.max_len, at.slabs_held[0] / 1e9,
                          d.trained_max_len, !refused.empty() ? "refused" : top.slabs_held[0] ? "held" : "dequantised a call");
            }
    // both sides of the rule on smaller cards: the smallest card (64 MB steps) on which auto keeps the slabs holds
    // them at 65536 with every expert resident; 64 MB less, every expert stays resident without them, auto still
    // settles at 65536 or more, and the slabs are not held (only what the plan leaves room for)
    for (const bool tp : {false, true})
      for (const bool i8 : {false, true}) {
        Qwen4ExpDesc d = m;
        d.pf_int8 = i8;
        const cli::MaxLenArg automatic{true, 0};
        const auto kept_on = [&](size_t card) {
          return slab_case(ss, d, tp, automatic, true, nullptr, snapshot, {card, card}).slabs_held[0] != 0;
        };
        constexpr size_t kStep = size_t(64) << 20;
        size_t lo = tp ? 14000000000ull : 24000000000ull, hi = kCard;   // not kept at lo, kept at hi
        CHECK(!kept_on(lo) && kept_on(hi));
        while (hi - lo > kStep) {
          const size_t mid = lo + (hi - lo) / 2;
          (kept_on(mid) ? hi : lo) = mid;
        }
        const cli::qwen4exp::Settled yes = slab_case(ss, d, tp, automatic, true, nullptr, snapshot, {hi, hi});
        const cli::qwen4exp::Settled no = slab_case(ss, d, tp, automatic, true, nullptr, snapshot, {hi - kStep, hi - kStep});
        CHECK(yes.slabs_held[0] != 0 && yes.max_len == 65536u);
        CHECK(no.slabs_held[0] == 0 && no.max_len >= 65536u);
        CHECK_EQ(no.tier->host_bytes(tp ? model::q4_tp_card(no.desc, 0) : no.desc), size_t(0));
        std::printf("resident slabs: Qwen4-35B-A3B %s, %s: held from %.3f GB cards (auto -> %u); on %.3f GB cards "
                    "dequantised a call (auto -> %u, %.3f GB of them resident where the plan leaves room)\n",
                    tp ? "tp" : "one card", i8 ? "l0-int8" : "l0", hi / 1e9, yes.max_len, (hi - kStep) / 1e9,
                    no.max_len, (no.mixer_slab_bytes[0] + no.hc_slab_bytes[0]) / 1e9);
      }
    std::printf("Qwen4-35B-A3B's resident prompt-pass slabs: %zu plans settled, %zu of them hold the slabs\n", ss.cases,
                ss.kept);

    // The W8A16 export (every quantised linear int8 g64): tp only (one pair, or each pair of --parallel replica-tp,
    // planned as tp for its share above) - l0 / l0-int8 x kv bf16 / int8 x 1, 2, 4, 8 and 16 requests x the MTP head or
    // the int4 DFlash drafter, at the auto floor and at --max-len auto's longest all-resident context: every routed
    // expert half on the cards there (b70-decode / b70-serve refuse an int8 export that leaves one in host memory: the
    // CPU route and the host table compute int4 blocks), the plan at the rows startup picks fits; the card's lists name
    // the layout-4 linears and the _X8 experts; one card does not hold the weights
    {
      model::Q4Forms f8 = ours.forms;
      f8.bits = 8;
      const Qwen4ExpDesc m8 = model::qwen4exp_desc(common::json::parse(cfg), f8);
      CHECK(m8.linear(model::Q4LinearId::GdnQkvz).shape.layout == 4);
      CHECK(model::q4_tp_card(m8, 1).linear(model::Q4LinearId::QsaO).shape.layout == 4);
      CHECK(!rq::pf_q4_direct(m8, model::Q4LinearId::GdnQkvz, 103));   // int8 words: the slab walk at every row count
      const size_t w8 = loader::q4_device_weight_bytes(m8, Q4Placement::one(m8), 0, true, false);
      std::printf("W8A16: %.2f GB of weights on one card (int4 export %.2f GB), routed experts %.2f GB\n", w8 / 1e9,
                  loader::q4_device_weight_bytes(m, Q4Placement::one(m), 0, true, false) / 1e9,
                  loader::q4_routed_bytes(m8) / 1e9);
      CHECK(w8 > kCard);
      {
        namespace kq = kernels::qwen4exp;
        const std::vector<std::string> dec = kq::tp_decode_variants(m8, 0, false, 1, false),
                                       ver = kq::tp_decode_variants(m8, 1, false, 4, true),
                                       wide = kq::tp_wide_variants(model::q4_tp_card(m8, 0), 0, false, kq::kWideRows, kq::kQwen4Moe),
                                       deep = kq::tp_wide_variants(model::q4_tp_card(m8, 0), 0, false, kq::kTpRows64, kq::kQwen4Moe),
                                       pf = kq::tp_prefill_variants(m8),
                                       p8 = kq::pf_int8_variants(model::q4_tp_card(m8, 0), kq::shapes(m8));
        const auto has = [](const std::vector<std::string>& v, const std::string& n) {
          return std::find(v.begin(), v.end(), n) != v.end();
        };
        const auto any_with = [](const std::vector<std::string>& v, const char* part) {
          return std::any_of(v.begin(), v.end(), [&](const std::string& n) { return n.find(part) != std::string::npos; });
        };
        CHECK(has(dec, "gemm_sm_M1_K2048_N6144_S1_L4_g256") && has(dec, "gemm_sm_M1_K2048_N2048_S1_L4_wg_tp"));
        CHECK(has(ver, "gemm_sm_M4_K2048_N4608_S2_L4_g256"));
        for (const auto* v : {&dec, &ver, &wide, &deep, &pf})
          for (const std::string& n : *v) {
            if (n.starts_with("q4_moe_M") || n.starts_with("pf_moe_q4gemm_")) CHECK(n.ends_with("_X8"));
            // the int8 head (gemm_sm_i8w) is the int4 export's too
            if ((n.starts_with("gemv_M") || (n.starts_with("gemm_sm") && !n.starts_with("gemm_sm_i8w"))) &&
                n.find("_L4") == std::string::npos) {
              std::fprintf(stderr, "W8A16 tp card: %s is not a layout-4 build\n", n.c_str());
              CHECK(false);
            }
          }
        CHECK(any_with(dec, "_X8") && any_with(wide, "_X8") && any_with(deep, "_X8") && any_with(pf, "_X8"));
        CHECK(has(deep, "gemm_sm_wide_M64_K2048_N6144_S1_L4_rc32_pf1_g256"));
        CHECK(has(wide, "gemm_sm_M16_K2048_N6144_S1_L4_g256") && has(wide, "gemm_sm_M16_K2048_N2048_S1_L4_wg_tp"));
        CHECK(has(p8, "pf_requant_rot_L4") && any_with(p8, "pf_moe_i8gu_") && !any_with(p8, "pf_requant_rot_L0"));
        for (const std::string& n : p8)
          if (n.starts_with("pf_moe_i8gu_") || n.starts_with("pf_moe_i8dn_")) CHECK(n.ends_with("_X8"));
      }
      model::DFlashDesc qd4 = qd;
      size_t w8_cases = 0;
      for (const bool dflash : {false, true})
        for (const bool pf_int8 : {false, true})
          for (const bool kv8 : {false, true})
            for (const uint32_t n : {1u, 2u, 4u, 8u, 16u}) {
              Qwen4ExpDesc d = m8;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const model::DFlashDesc* df = dflash ? &qd4 : nullptr;
              const loader::DraftFormat format = loader::DraftFormat::Int4G64;
              const auto at_rows = [&](uint32_t L, uint32_t rows) {
                return rq::tp_expert_budget(d, Q4Placement::tp2(d, model::Q4TpEnds::Split), L, true, !dflash, true,
                                            caps, kReserve, rows, df, format);
              };
              const uint32_t R = rq::auto_resident_len(d, 65536, d.trained_max_len, rq::kPfCWide, at_rows, true);
              CHECK(R >= 65536u);
              for (const uint32_t L : {65536u, R}) {
                const std::string what = std::format("Qwen4-35B-A3B W8A16 tp {} request(s), {}, kv {}, {} at {}", n,
                                                     pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                                     dflash ? "int4 DFlash drafter" : "MTP", L);
                try {
                  const uint32_t rows = tp_rows_fit(d, L, !dflash, df, format);
                  const bool resident = rq::all_resident(d, at_rows(L, rows), true);
                  std::printf("%s: chunk %u, %s\n", what.c_str(), rows, resident ? "all resident" : "NOT all resident");
                  CHECK(resident);
                  ++w8_cases;
                } catch (const std::exception& e) {
                  std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                  CHECK(false);
                }
              }
            }
      std::printf("Qwen4-35B-A3B W8A16: %zu tp configurations (l0 / l0-int8; kv bf16 / int8; MTP / int4 DFlash; 1, 2, "
                  "4, 8 and 16 requests; 65536 and the longest all-resident auto) planned and fit\n", w8_cases);
    }
  }
  // --- 17. The vision tower's bytes on device 0 (Qwen4-35B-A3B's images) - every mode, pass and KV form ---------------
  // 1.2 GB (the tower's weights + scratch) come off device 0 (runtime::less_vision) before the KV, the expert cache and
  // the prompt scratch are sized: at 65536 and at the longest context that still keeps every card an expert cache the
  // plan builds and fits. The longest context without the tower can lose positions to it; the planner's own search
  // gives how many, per mode (the largest loss over the combinations)
  {
    std::string types;
    for (uint32_t l = 0; l < 40; ++l) types += std::string(l ? ",": "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
    const std::string cfg =
        R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"hc_count":4,)"
        R"("hc_lowrank":256,"vocab_size":248320,"max_position_embeddings":1048576,"linear_num_key_heads":16,)"
        R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
        R"("num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_head_dim":128,)"
        R"("indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"hidden_act":"silu",)"
        R"("output_gate_type":"sigmoid","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
        R"("shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,)"
        R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"make_ngram_vocab_size_divisible_by":512,)"
        R"("ngram_vocab_size_base":10000000,"eos_token_id":248044,"mtp_num_hidden_layers":1,"num_hidden_layers":40,)"
        R"("rms_norm_eps":1e-06,"full_attention_interval":4,"rope_parameters":{"partial_rotary_factor":0.25,)"
        R"("rope_theta":10000000,"rope_type":"default"},"layer_types":[)" + types + "]}}";
    const Qwen4ExpDesc m = model::qwen4exp_desc(common::json::parse(cfg), ours.forms);
    constexpr size_t kVision = 1200000000ull;
    const std::array<size_t, model::kQ4TpCards> vcaps = runtime::less_vision(caps, kVision);
    CHECK_EQ(vcaps[0], caps[0] - kVision);
    CHECK_EQ(vcaps[1], caps[1]);
    CHECK_EQ(runtime::less_vision(caps, caps[0] + 1)[0], size_t(0));
    size_t cases = 0;
    CliTower served;   // b70-serve's planner with the tower (cli_tower)
    size_t refused = 0;   // explicit contexts refused beside the tower under tp (tp_refused_beside_tower)
    size_t flag_cases = 0;   // combinations tower_flags planned
    uint32_t lost_seen[2] = {0, 0};   // the most positions the tower costs, one card and tp
    uint32_t lost_least[2] = {~0u, ~0u};   // the fewest
    uint32_t auto_cases = 0, auto_cut = 0, auto_lost = 0;   // --max-len auto, one card
    uint32_t longest_seen = 0;
    for (const bool tp : {false, true})
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t n : {1u, 2u, 4u, 8u, 16u}) {
            if (n > rq::max_seqs(tp ? 2 : 1)) continue;
            Qwen4ExpDesc d = m;
            d.pf_int8 = pf_int8;
            d.kv8 = kv8;
            d.seqs = n;
            const Q4Placement place = tp ? Q4Placement::tp2(d, model::Q4TpEnds::Split) : Q4Placement::one(d);
            const auto budget = [&](const Q4Placement& pl, uint32_t L, size_t vision) {
              const auto c = runtime::less_vision(caps, vision);
              return tp ? rq::tp_expert_budget(d, pl, L, true, true, true, c, kReserve)
                        : rq::expert_budget(d, pl, L, true, true, true, c, kReserve);
            };
            const auto longest_at = [&](size_t vision) {
              uint32_t longest = 65536;
              for (uint32_t L = 131072; L <= d.trained_max_len; L *= 2) {
                try {
                  const rq::ExpertBudget b = budget(place, L, vision);
                  if (b.cache[0] == 0 || (b.devices == 2 && b.cache[1] == 0)) break;
                } catch (const std::exception&) {
                  break;
                }
                longest = L;
              }
              return longest;
            };
            const uint32_t without = longest_at(0), with = longest_at(kVision);
            longest_seen = std::max(longest_seen, without);
            // the exact longest context (steps of 4096) that keeps every card an expert cache, with and without the tower
            const auto exact = [&](size_t vision) {
              const auto ok = [&](uint32_t L) {
                try {
                  const rq::ExpertBudget b = budget(place, L, vision);
                  return b.cache[0] != 0 && (b.devices != 2 || b.cache[1] != 0);
                } catch (const std::exception&) {
                  return false;
                }
              };
              uint32_t lo = 65536 / 4096, hi = d.trained_max_len / 4096 + 1;   // ok(lo * 4096), not ok(hi * 4096)
              while (hi - lo > 1) {
                const uint32_t mid = (lo + hi) / 2;
                (ok(mid * 4096) ? lo : hi) = mid;
              }
              return lo * 4096;
            };
            const uint32_t lost = exact(0) - exact(kVision);
            // an explicit --max-len that does not fit beside the tower: refused up front under tp
            if (tp) refused += tp_refused_beside_tower(d, true, nullptr, kVision, snapshot) > 0;
            lost_seen[tp] = std::max(lost_seen[tp], lost);
            lost_least[tp] = std::min(lost_least[tp], lost);
            // b70-serve's --max-len auto (cli::qwen4exp::settle's rule, one card): the longest of 65536 * 2^k whose
            // plan fits and whose projected decode stays within 1% of 65536's, with and without the tower
            if (!tp) {
              const auto auto_len = [&](size_t vision) {
                const auto c = runtime::less_vision(caps, vision);
                const std::vector<uint32_t> none;
                const auto tier_at = [&](uint32_t L, rq::ExpertBudget& b) {
                  b = rq::expert_budget(d, place, L, true, true, true, c, kReserve);
                  return rq::fill_tier(d, b, nullptr);
                };
                rq::ExpertBudget b;
                const rq::ExpertTier first = tier_at(65536, b);
                const double t0 = rq::tier_decode_ms(b, first, none, false);
                uint32_t best = 65536;
                for (uint32_t L = 65536; L <= d.trained_max_len; L *= 2) {
                  const rq::ExpertTier t = tier_at(L, b);
                  std::vector<rq::DevicePlan> pl = rq::plan(d, place, L, true, true, false, true);
                  rq::apply_tier(pl, d, t);
                  if (!rq::fits(pl, c, kReserve) || rq::tier_decode_ms(b, t, none, false) > 1.01 * t0) break;
                  best = L;
                }
                return best;
              };
              const uint32_t a0 = auto_len(0), a1 = auto_len(kVision);
              auto_cases += 1;
              auto_cut += a1 < a0;
              auto_lost = std::max(auto_lost, a0 - a1);
            }
            for (const uint32_t L : {0u, 65536u, with}) {   // 0: --max-len auto
              // one card past 4 requests with the bf16 KV cache: a --max-len that moves experts to host memory is
              // refused, naming --kv-cache int8
              if (!tp && n > 4 && !kv8 && L != 0) {
                cli::qwen4exp::DecodeArgs a = serve_args(d, false, false, cli::MaxLenArg{false, L}, true, nullptr);
                a.vision_bytes = kVision;
                try {
                  settle_quiet(d, a, snapshot, {kCard, kCard});
                } catch (const std::exception& e) {
                  CHECK(std::string(e.what()).find("add --kv-cache int8") != std::string::npos);
                  continue;
                }
              }
              cli_tower(served, d, tp, false, cli::MaxLenArg{L == 0, L}, true, nullptr, kVision, snapshot);
            }
            if (!pf_int8 && n <= 2) {   // the flags above left at b70-serve's defaults (tower_flags)
              tower_flags(served, d, tp, true, nullptr, kVision, snapshot);
              ++flag_cases;
            }
            for (const uint32_t L : {65536u, with}) {
              const char* mn = tp ? "tp" : "one card";
              const std::string what = std::format("Qwen4-35B-A3B {} request(s), {}, {}, kv {}, tower {} B, at {}", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16", kVision, L);
              try {
                const std::vector<rq::DevicePlan> pd = tp ? rq::tp_plan(d, place, L, true, true, false, true)
                                                          : rq::plan(d, place, L, true, true, false, true);
                CHECK_EQ(pd.size(), size_t(tp ? 2 : 1));
                const rq::ExpertBudget b = budget(place, L, kVision);
                if (tp) {
                  std::vector<rq::DevicePlan> fit;
                  for (uint32_t r = 0; r < 2; ++r) {
                    std::vector<rq::DevicePlan> c{pd[r]};
                    rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, b, r, nullptr));
                    fit.push_back(c[0]);
                  }
                  CHECK(rq::fits(fit, vcaps, kReserve));
                  tp_rows_fit(d, L, true, nullptr, loader::DraftFormat::Int8, vcaps);   // the rows startup picks
                } else {
                  std::vector<rq::DevicePlan> fit = pd;
                  rq::apply_tier(fit, d, rq::fill_tier(d, b, nullptr));
                  CHECK(rq::fits(fit, vcaps, kReserve));
                }
                ++cases;
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
          }
    std::printf("Qwen4-35B-A3B with 1.2 GB of vision tower on device 0: %zu configurations planned and fit; the longest "
                "context that keeps every card an expert cache (up to %u) loses %u to %u positions on one card, %u to %u under "
                "tp (over the pass, KV form and request count)\n",
                cases, longest_seen, lost_least[0], lost_seen[0], lost_least[1], lost_seen[1]);
    std::printf("  --max-len auto (the longest of 65536 * 2^k whose plan fits and whose projected decode stays within 1%% of "
                "65536's): the tower shortens it in %u of %u combinations on one card (by up to %u positions)\n",
                auto_cut, auto_cases, auto_lost);
    std::printf("  b70-serve's planner (cli::qwen4exp::settle, one card and tp, --max-len auto, 65536 and the longest "
                "above): %zu plans fit with the tower off device 0; %zu of the plans settled without it would not fit "
                "there\n", served.plans, served.moved);
    std::printf("  tp, card 0 19.5 GB smaller: the longest explicit --max-len settled without the tower is refused beside "
                "it in %zu combinations\n", refused);
    std::printf("  at --max-len 262144, cards 4 GB apart, --prefill-chunk 2048 / 4096 and towers of 0.6 / 3 GB (%zu "
                "combinations): every plan fits beside the tower, 262144 refused naming it in %zu; %zu plans keep no "
                "routed expert on a card; %zu refused without the tower too; %zu --prefill-chunk asks past the "
                "widest built binaries refused naming it\n", flag_cases, served.refused, served.zero_cache,
                served.refused_without, served.unbuilt);
    CHECK(served.moved > 0 && refused > 0 && flag_cases > 0);
  }
  // --- 18. The vision tower's bytes on device 0 (Flash-Next's images) - every mode, pass, KV form, proposer ----------
  // The tower is the same one as Qwen4-35B-A3B's at Flash-Next's text width (out_hidden 2560) and --vision-max-pixels'
  // default 4,194,304 pixels: its weights + scratch come off device 0 (runtime::less_vision) before the KV, the expert
  // tier and the prompt scratch are sized. The whole model (tp) with its routed experts partly in host memory: the
  // tower's VRAM moves experts to the host tier, and the longest context that keeps every card an expert cache can
  // shrink. One card (--layers auto) has every expert resident: the tower takes layers. The default (65536) and the
  // longest context, with the MTP head and the DFlash drafter, 1 / 2 / 4 requests (tp), l0 / l0-int8, kv bf16 / int8:
  // every plan builds and fits what the tower leaves.
  {
    runtime::vision::VisionDesc vd;
    vd.out_hidden = ours.hidden;
    const uint32_t patches = 4194304 / (vd.patch * vd.patch);
    const size_t kTower = runtime::vision::weight_bytes(vd) + runtime::vision::scratch_bytes(vd, patches);
    const std::array<size_t, model::kQ4TpCards> vcaps = runtime::less_vision(caps, kTower);
    CHECK(vcaps[0] == caps[0] - kTower && vcaps[1] == caps[1] && kTower > 1000000000ull && kTower < 2000000000ull);
    const model::DFlashDesc dd = flash_next_drafter(ours);
    const loader::DraftFormat i4 = loader::DraftFormat::Int4G64;
    // per mode (one card, tp), over the pass, KV form, request count and proposer: the experts a layer on card 0 /
    // card 1 the tower moves to the host tier (the largest, at 65536 and at the longest), the projected decode it adds
    // (ms a token), the longest context's loss, --max-len auto's, and (one card) the layers and context it takes; the
    // plain run's (l0, kv bf16, one request, MTP) residents a layer and decode, without the tower and with it
    struct Stat {
      uint32_t moved[2][2] = {{0, 0}, {0, 0}}, lost_lo = ~0u, lost_hi = 0, auto_cut = 0, auto_cases = 0, auto_lost = 0;
      double ms_add[2] = {0, 0};
      uint32_t n_without = 0, n_with = 0, len_lost = 0, layers_cut = 0, layers_lost = 0;
      size_t cases = 0;
      uint32_t plain_n[2] = {0, 0}, plain_len[2] = {0, 0}, plain_r[2][2][2] = {};   // [without, with]; [at][card][..]
      double plain_ms[2][2] = {};                                                    // [at][without, with]
    } st[2];
    CliTower served;   // b70-serve's planner with the tower (cli_tower)
    size_t refused = 0;   // explicit contexts refused beside the tower under tp (tp_refused_beside_tower)
    size_t flag_cases = 0;   // combinations tower_flags planned
    for (const int mode : {0, 1})   // 0 one card (--layers auto), 1 tp
      for (const bool pf_int8 : {false, true})
        for (const bool kv8 : {false, true})
          for (const bool dflash : {false, true})
            for (const uint32_t n : {1u, 2u, 4u, 8u, rq::kMaxSeqs}) {
              if (mode == 0 && n > 1) continue;   // --max-num-seqs above 1 is tp
              Qwen4ExpDesc d = ours;
              d.pf_int8 = pf_int8;
              d.kv8 = kv8;
              d.seqs = n;
              const bool mtp = !dflash;
              const model::DFlashDesc* df = dflash ? &dd : nullptr;
              const char* mn = mode == 0 ? "one card" : "tp";
              const std::string what = std::format("{} request(s), {}, {}, kv {}, {}, tower {} B", n, mn,
                                                   pf_int8 ? "l0-int8" : "l0", kv8 ? "int8" : "bf16",
                                                   dflash ? "DFlash" : "MTP", kTower);
              Stat& s = st[mode];
              for (const cli::MaxLenArg len : {cli::MaxLenArg{true, 0}, cli::MaxLenArg{false, 65536}}) {
                cli_tower(served, d, mode == 1, false, len, mtp, df, kTower, snapshot);   // the whole model
                // --layers auto, the development mode: settle plans its layers with the MTP head only (no drafter term)
                if (mode == 0 && mtp) cli_tower(served, d, false, true, len, mtp, df, kTower, snapshot);
              }
              if (!pf_int8 && n <= 2) {   // the flags above left at b70-serve's defaults (tower_flags)
                tower_flags(served, d, mode == 1, mtp, df, kTower, snapshot);
                ++flag_cases;
              }
              try {
                if (mode == 0) {   // --layers auto's N at the smallest auto context, then --max-len auto for it
                  const auto layers_at = [&](size_t vision) {
                    const size_t card = runtime::less_vision(caps, vision)[0];
                    return rq::layers_that_fit(d, runtime::kMinAutoMaxLen, true, mtp, card, kReserve, true, df, i4);
                  };
                  const uint32_t n0 = layers_at(0), n1 = layers_at(kTower);
                  CHECK(n1 > 0 && n1 <= n0);
                  const auto longest = [&](uint32_t layers, const std::array<size_t, model::kQ4TpCards>& c) {
                    const Qwen4ExpDesc t = rq::truncated(d, layers);
                    return rq::max_len_that_fits(t, Q4Placement::one(t), true, mtp, c, kReserve, d.trained_max_len,
                                                 true, df, i4);
                  };
                  const uint32_t len0 = longest(n0, caps), len1 = longest(n1, vcaps);
                  CHECK(len1 > 0);
                  const auto one_card_plan = [&](const Qwen4ExpDesc& t, uint32_t L) {
                    return rq::plan(t, Q4Placement::one(t), L, true, mtp, false, true, rq::kPfC, df, i4);
                  };
                  for (const uint32_t L : {std::min(65536u, len1), len1})
                    CHECK(rq::fits(one_card_plan(rq::truncated(d, n1), L), vcaps, kReserve));
                  if (n1 < d.layers) {   // n1 is the largest N that fits what the tower leaves
                    const Qwen4ExpDesc more = rq::truncated(d, n1 + 1);
                    CHECK(!rq::fits(one_card_plan(more, runtime::kMinAutoMaxLen), vcaps, kReserve));
                  }
                  if (n1 < n0) {   // the N that fit without the tower is refused naming its layers
                    const Qwen4ExpDesc t0 = rq::truncated(d, n0);
                    throws_naming("layers [0, " + std::to_string(n0) + ")", [&] {
                      rq::require_fits(one_card_plan(t0, runtime::kMinAutoMaxLen), vcaps, kReserve);
                    });
                  }
                  ++s.cases;
                  if (!pf_int8 && !kv8 && mtp) {
                    s.plain_n[0] = n0;
                    s.plain_n[1] = n1;
                    s.plain_len[0] = len0;
                    s.plain_len[1] = len1;
                  }
                  s.layers_cut += n1 < n0;
                  s.layers_lost = std::max(s.layers_lost, n0 - n1);
                  s.len_lost = std::max(s.len_lost, len0 > len1 ? len0 - len1 : 0u);
                  s.n_without = std::max(s.n_without, n0);
                  s.n_with = std::max(s.n_with, n1);
                  continue;
                }
                const Q4Placement pl = Q4Placement::tp2(d, model::Q4TpEnds::Split);
                const auto budget = [&](uint32_t L, size_t vision) {
                  return rq::tp_expert_budget(d, pl, L, true, mtp, true, runtime::less_vision(caps, vision), kReserve,
                                              rq::kPfC, df, i4);
                };
                const auto tier = [&](const rq::ExpertBudget& b, uint32_t card) {
                  return rq::tp_fill_tier(d, b, card, nullptr);
                };
                const auto has_cache = [&](const rq::ExpertBudget& b) {
                  return b.cache[0] != 0 && (b.devices != 2 || b.cache[1] != 0);
                };
                // the longest context (steps of 4096, up to the trained 262144) that keeps every card an expert cache
                const auto exact = [&](size_t vision) {
                  const auto ok = [&](uint32_t L) {
                    try {
                      return has_cache(budget(L, vision));
                    } catch (const std::exception&) {
                      return false;
                    }
                  };
                  uint32_t lo = 65536 / 4096, hi = d.trained_max_len / 4096 + 1;
                  while (hi - lo > 1) {
                    const uint32_t mid = (lo + hi) / 2;
                    (ok(mid * 4096) ? lo : hi) = mid;
                  }
                  return lo * 4096;
                };
                const uint32_t lost = exact(0) - exact(kTower);
                // an explicit --max-len that does not fit beside the tower: refused up front
                refused += tp_refused_beside_tower(d, mtp, df, kTower, snapshot) > 0;
                s.lost_lo = std::min(s.lost_lo, lost);
                s.lost_hi = std::max(s.lost_hi, lost);
                // --max-len auto (settle's rule, host memory aside): the longest of 65536 * 2^k that keeps every card
                // an expert cache and whose projected decode stays within 1% of 65536's
                const auto auto_len = [&](size_t vision) {
                  const std::vector<uint32_t> none;
                  rq::ExpertBudget b = budget(65536, vision);
                  const double t0 = rq::tier_decode_ms(b, tier(b, 0), none, false);
                  uint32_t best = 65536;
                  for (uint32_t L = 65536; L <= d.trained_max_len; L *= 2) {
                    b = budget(L, vision);
                    if (!has_cache(b) || rq::tier_decode_ms(b, tier(b, 0), none, false) > 1.01 * t0) break;
                    best = L;
                  }
                  return best;
                };
                const uint32_t a0 = auto_len(0), a1 = auto_len(kTower);
                ++s.auto_cases;
                s.auto_cut += a1 < a0;
                s.auto_lost = std::max(s.auto_lost, a0 - a1);
                const uint32_t with = exact(kTower);
                uint32_t li = 0;
                for (const uint32_t L : {65536u, with}) {
                  const std::vector<rq::DevicePlan> pd =
                      rq::tp_plan(d, pl, L, true, mtp, false, true, rq::kPfC, df, i4);
                  CHECK_EQ(pd.size(), size_t(2));
                  const rq::ExpertBudget b = budget(L, kTower), b0 = budget(L, 0);
                  CHECK_EQ(b.capacity[0], caps[0] - kTower);
                  CHECK_EQ(b.capacity[1], caps[1]);
                  CHECK(has_cache(b));
                  // with the tower the tier fits the cards; the tier sized without it (the same placement) does not
                  const auto apply = [&](const rq::ExpertBudget& bb) {
                    std::vector<rq::DevicePlan> fit = pd;
                    for (uint32_t r = 0; r < 2; ++r) {
                      std::vector<rq::DevicePlan> c{pd[r]};
                      rq::apply_tier(c, model::q4_tp_card(d, r), rq::tp_fill_tier(d, bb, r, nullptr));
                      fit[r] = c[0];
                    }
                    return fit;
                  };
                  CHECK(rq::fits(apply(b), vcaps, kReserve));
                  if (b0.cache[0] > 0) CHECK(!rq::fits(apply(b0), vcaps, kReserve));
                  tp_rows_fit(d, L, mtp, df, i4, vcaps);   // the prompt pass's rows startup picks
                  // the experts a layer resident on each card without the tower and with it
                  const std::vector<uint32_t> none;
                  for (uint32_t card = 0; card < 2; ++card) {
                    const uint32_t r0 = tier(b0, card).n_vram(0);
                    const uint32_t r1 = tier(b, card).n_vram(0);
                    s.moved[li][card] = std::max(s.moved[li][card], r0 > r1 ? r0 - r1 : 0u);
                    if (!pf_int8 && !kv8 && mtp && n == 1) {
                      s.plain_r[li][card][0] = r0;
                      s.plain_r[li][card][1] = r1;
                    }
                  }
                  const double ms0 = rq::tier_decode_ms(b0, tier(b0, 0), none, false);
                  const double ms1 = rq::tier_decode_ms(b, tier(b, 0), none, false);
                  s.ms_add[li] = std::max(s.ms_add[li], ms1 - ms0);
                  if (!pf_int8 && !kv8 && mtp && n == 1) {
                    s.plain_ms[li][0] = ms0;
                    s.plain_ms[li][1] = ms1;
                  }
                  ++li;
                  ++s.cases;
                }
              } catch (const std::exception& e) {
                std::fprintf(stderr, "planning refused (%s): %s\n", what.c_str(), e.what());
                CHECK(false);
              }
            }
    std::printf("Flash-Next with the vision tower (%zu B: weights %zu + scratch %zu at %u patches) on device 0:\n",
                kTower, runtime::vision::weight_bytes(vd), runtime::vision::scratch_bytes(vd, patches), patches);
    std::printf("  one card, --layers auto at %u: %u layers without it, %u with (fewer in %u of %zu runs, by up "
                "to %u); --max-len auto for the layers: %u -> %u positions (l0, kv bf16, MTP), up to %u shorter\n",
                runtime::kMinAutoMaxLen, st[0].plain_n[0], st[0].plain_n[1], st[0].layers_cut, st[0].cases,
                st[0].layers_lost, st[0].plain_len[0], st[0].plain_len[1], st[0].len_lost);
    const Stat& s = st[1];
    std::printf("  tp: %zu plans fit; experts a layer moved to the host tier (most over the combinations, card 0 / "
                "card 1): %u / %u at 65536, %u / %u at the longest; projected decode +%.2f / +%.2f ms a token\n",
                s.cases, s.moved[0][0], s.moved[0][1], s.moved[1][0], s.moved[1][1], s.ms_add[0], s.ms_add[1]);
    for (const uint32_t li : {0u, 1u})
      std::printf("      l0, kv bf16, 1 request, MTP, at %s: experts a layer resident %u -> %u on card 0, %u -> %u "
                  "on card 1; projected decode %.2f -> %.2f ms a token\n", li ? "the longest" : "65536",
                  s.plain_r[li][0][0], s.plain_r[li][0][1], s.plain_r[li][1][0], s.plain_r[li][1][1],
                  s.plain_ms[li][0], s.plain_ms[li][1]);
    std::printf("      the longest context that keeps every card an expert cache loses %u to %u positions; "
                "--max-len auto is shorter in %u of %u combinations (by up to %u)\n", s.lost_lo, s.lost_hi,
                s.auto_cut, s.auto_cases, s.auto_lost);
    std::printf("  b70-serve's planner (cli::qwen4exp::settle; one card's whole model and --layers auto, tp; --max-len "
                "auto and 65536): %zu plans fit with the tower off device 0; %zu of the plans settled without it would "
                "not fit there\n", served.plans, served.moved);
    std::printf("  tp, card 0 19.5 GB smaller: the longest explicit --max-len settled without the tower is refused beside "
                "it in %zu combinations\n", refused);
    std::printf("  at --max-len 262144, cards 4 GB apart, --prefill-chunk 2048 / 4096 and towers of 0.6 / 3 GB (%zu "
                "combinations): every plan fits beside the tower, 262144 refused naming it in %zu; %zu plans keep no "
                "routed expert on a card; %zu refused without the tower too; %zu --prefill-chunk asks past the "
                "widest built binaries refused naming it\n", flag_cases, served.refused, served.zero_cache,
                served.refused_without, served.unbuilt);
    CHECK(served.moved > 0 && refused > 0 && flag_cases > 0);
  }
  // --- 19. Several requests' prompt runs in one tp call: the passes cut on the 64-position grid -----------------------
  {
    // every part on the grid (or at its run's end), each run covered in order, each pass filled from row 0
    const auto check_parts = [](std::span<const rq::TpPassRun> runs, const std::vector<std::vector<rq::TpPassPart>>& pp,
                                uint32_t cap) {
      std::vector<uint32_t> at(runs.size());
      for (size_t k = 0; k < runs.size(); ++k) at[k] = runs[k].pos;
      for (const std::vector<rq::TpPassPart>& pass : pp) {
        uint32_t row = 0;
        for (const rq::TpPassPart& t : pass) {
          const rq::TpPassRun& r = runs[t.k];
          CHECK(t.rows > 0 && t.row0 == row && t.pos == at[t.k]);
          CHECK_EQ(t.pos % rq::kGdnChunk, 0U);
          CHECK((t.pos + t.rows) % rq::kGdnChunk == 0 || t.pos + t.rows == r.pos + r.n);
          row += t.rows;
          at[t.k] += t.rows;
        }
        CHECK(row <= cap);
      }
      for (size_t k = 0; k < runs.size(); ++k) CHECK_EQ(at[k], runs[k].pos + runs[k].n);
    };
    {   // eight prompts as a served burst sends them: short completions and long tool-call conversations
      const std::vector<rq::TpPassRun> runs{{0, 45, 0},    {0, 2100, 0}, {0, 60, 0},   {0, 1700, 0},
                                            {0, 2500, 0},  {0, 50, 0},   {0, 1300, 0}, {0, 2300, 0}};
      const auto pp = rq::tp_pass_parts(runs, 4096, rq::kTpPfChunks);
      CHECK_EQ(pp.size(), size_t(3));
      check_parts(runs, pp, 4096);
      size_t split = 0;
      for (const auto& pass : pp)
        for (const rq::TpPassPart& t : pass) split += t.rows != runs[t.k].n;
      CHECK(split > 0);
    }
    {   // the crossing: 1088 of the second run's rows in the first pass (the last grid point inside its 1096), 1912 in
        // the next
      const std::vector<rq::TpPassRun> runs{{0, 3000, 0}, {0, 3000, 0}};
      const auto pp = rq::tp_pass_parts(runs, 4096, rq::kTpPfChunks);
      CHECK_EQ(pp.size(), size_t(2));
      CHECK(pp[0].size() == 2 && pp[0][1].k == 1 && pp[0][1].pos == 0 && pp[0][1].rows == 1088 && pp[0][1].row0 == 3000);
      CHECK(pp[1].size() == 1 && pp[1][0].k == 1 && pp[1][0].pos == 1088 && pp[1][0].rows == 1912 && pp[1][0].row0 == 0);
      check_parts(runs, pp, 4096);
      // a run deeper in its prompt crosses on its positions' grid: from position 2048, 1088 rows, then from 3136
      const std::vector<rq::TpPassRun> deep{{0, 3000, 0}, {2048, 3000, 0}};
      const auto pd = rq::tp_pass_parts(deep, 4096, rq::kTpPfChunks);
      CHECK(pd.size() == 2 && pd[0][1].pos == 2048 && pd[0][1].rows == 1088 && pd[1][0].pos == 3136);
      check_parts(deep, pd, 4096);
    }
    {   // a snapshot point inside a pass: two parts there, the pass not cut
      const std::vector<rq::TpPassRun> runs{{0, 500, 0}, {0, 3000, 2944}};
      const auto pp = rq::tp_pass_parts(runs, 4096, rq::kTpPfChunks);
      CHECK(pp.size() == 1 && pp[0].size() == 3 && pp[0][1].rows == 2944 && pp[0][2].pos == 2944 && pp[0][2].row0 == 3444);
      check_parts(runs, pp, 4096);
    }
    {   // 8192 rows in two 4096-row passes, the crossing off the grid: the 64-row rounding leaves no room, refused
      const std::vector<rq::TpPassRun> runs{{0, 4000, 0}, {0, 4192, 0}};
      CHECK(rq::tp_pass_parts(runs, 4096, 2).empty());
      CHECK_EQ(rq::tp_pass_parts(runs, 4096, 3).size(), size_t(3));
    }
    // the scheduler's room (passes x rows less kGdnChunk a crossing): every call of 2-8 runs at grid starts fits
    uint64_t x = 0x9E3779B97F4A7C15ull;
    const auto next = [&x](uint32_t n) {
      x ^= x << 13;
      x ^= x >> 7;
      x ^= x << 17;
      return uint32_t(x % n);
    };
    for (uint32_t trial = 0; trial < 2000; ++trial) {
      const uint32_t cap = trial % 2 ? 4096 : 8192, K = 2 + next(7);
      const uint32_t room = rq::kTpPfChunks * cap - (rq::kTpPfChunks - 1) * rq::kGdnChunk;
      std::vector<rq::TpPassRun> runs(K);
      uint32_t total = 0;
      for (rq::TpPassRun& r : runs) {
        r = {next(512) * rq::kGdnChunk, 1 + next(room / K), 0};
        total += r.n;
      }
      CHECK(total <= room);
      const auto pp = rq::tp_pass_parts(runs, cap, rq::kTpPfChunks);
      CHECK(!pp.empty() && pp.size() <= rq::kTpPfChunks);
      check_parts(runs, pp, cap);
    }
    std::printf("tp passes of several prompt runs: every part on the 64-position grid or at its run's end; a crossing "
                "at the last grid point that fits (1088 of 1096 rows), a snapshot point split inside its pass, 8192 "
                "rows that need a third pass refused at two; 2000 calls within the scheduler's room all fit\n");
  }
  // --- 20. Flash-Next's KV pool growing into the expert cache (elastic_case) under tp, every pass and KV form, 1, 2
  // and 8 requests, at --max-len auto and 65536 ---------------------------------------------------------------------
  {
    ElasticStat es;
    for (const bool i8 : {false, true})
      for (const bool kv8 : {false, true})
        for (const uint32_t n : {1u, 2u, 8u})
          for (const cli::MaxLenArg len : {cli::MaxLenArg{true, 0}, cli::MaxLenArg{false, 65536}})
            elastic_case(es, ours, true, i8, kv8, n, len, snapshot);
    CHECK(es.growing > 0);   // the tier's cache leaves room past its floor
    std::printf("Flash-Next's KV pool growing into the expert cache under tp: %zu plans, %zu of them may borrow, up to "
                "%u segments\n", es.cases, es.growing, es.most);
  }
  // --- 21. Flash-Next with int3 experts and its DFlash 2 drafter under tp, one request: --max-len auto keeps
  // every routed expert on the cards - 64k with the bf16 KV cache, where the default pass takes its 4096-row chunk ------
  {
    constexpr size_t kB70 = 33557000000ull;   // what Level Zero reports for an Arc Pro B70
    SlabStat st;
    Qwen4ExpDesc d = ours;
    d.forms.routed_bits.assign(d.layers, 3);
    const model::DFlashDesc drafter = flash_next_drafter(d);
    // the length and the chunk are those of a build with the 4096-row prompt binaries (none in a B70_DEVICE_KERNELS=OFF one)
    const bool wide = rq::pf_widest_built(d, true, false, [](const std::string& v) {
      return std::ifstream(kernels::path(v)).good();
    }) >= rq::kPfCWide;
    for (const bool i8 : {false, true})
      for (const bool kv8 : {false, true}) {
        d.pf_int8 = i8;
        d.kv8 = kv8;
        const cli::qwen4exp::Settled s =
            slab_case(st, d, true, cli::MaxLenArg{true, 0}, false, &drafter, snapshot, {kB70, kB70});
        CHECK(s.tier->all() && s.tier1->all());
        if (wide && !kv8) CHECK_EQ(s.max_len, 65536u);
        if (wide && !kv8 && !i8) CHECK_EQ(s.pf_rows, rq::kPfCWide);
      }
    std::printf("Flash-Next, int3 experts, tp, --max-len auto: every expert resident in %zu plans\n", st.cases);
    // where only the 2048-row chunk leaves the experts there at 64k, that bounds one request's context alone: several
    // requests share a pool that grows into the expert cache instead
    d.pf_int8 = d.kv8 = false;
    constexpr size_t kLess = kB70 - 550000000ull;   // short of the 4096-row chunk's scratch at 64k (after GDN scratch reduction)
    for (const uint32_t n : {1u, 2u, 4u, 8u, 16u}) {
      d.seqs = n;
      const auto at = [&](uint32_t len, uint32_t rows) {
        return rq::tp_expert_budget(d, Q4Placement::tp2(d, model::Q4TpEnds::Split), len, true, false, true,
                                    {kLess, kLess}, kReserve, rows, &drafter, loader::DraftFormat::Int4G64);
      };
      const uint32_t R = rq::auto_resident_len(d, 65536, d.trained_max_len, rq::kPfCWide, at, true);
      const bool wide_fits = rq::all_resident(d, at(65536, rq::kPfCWide), true);
      std::printf("Flash-Next, int3 experts, tp, %u request(s): bounded to %u by the experts\n", n, R);
      if (n == 1) CHECK(!wide_fits && R == 65536u);
      CHECK(n == 1 || wide_fits || R == 0);
    }
  }
  std::filesystem::remove_all(snapshot);
  std::printf("qwen4exp_plan_test OK: N at 32768 = %u on one card; the host PLE table "
              "%zu B (%.2f GB, bf16 scales) / %zu B (%.2f GB, f32); the full model refused without the expert tier\n",
              n_ours_1, b16, b16 / 1e9, f32, f32 / 1e9);
  {
    struct EnvGuard {
      std::string prev;
      bool had = false;
      EnvGuard() {
        if (const char* v = std::getenv("B70_PREFILL_LAYER_SLICE")) {
          had = true;
          prev = v;
        }
      }
      ~EnvGuard() {
        if (had) setenv("B70_PREFILL_LAYER_SLICE", prev.c_str(), 1);
        else unsetenv("B70_PREFILL_LAYER_SLICE");
      }
    } guard;
    unsetenv("B70_PREFILL_LAYER_SLICE");
    if (rq::prefill_layer_slice() != 0) return 1;
    setenv("B70_PREFILL_LAYER_SLICE", "8", 1);
    if (rq::prefill_layer_slice() != 8) return 1;
    for (const char* bad : {"foo", "256", "-1", "8x"}) {
      setenv("B70_PREFILL_LAYER_SLICE", bad, 1);
      bool threw = false;
      try {
        (void)rq::prefill_layer_slice();
      } catch (const std::invalid_argument&) {
        threw = true;
      }
      if (!threw) {
        std::fprintf(stderr, "FAIL: B70_PREFILL_LAYER_SLICE=%s was not rejected\n", bad);
        return 1;
      }
    }
  }
  {
    // Multi-snapshot TpPassRun splits one run at all ordered snapshot points inside a single pass.
    std::array<rq::TpPassRun, 1> runs{};
    runs[0].pos = 2048;
    runs[0].n = 1726;
    runs[0].snaps = {2560, 3072, 3584, 3712};
    runs[0].n_snaps = 4;
    const auto pp = rq::tp_pass_parts(runs, 2048, rq::kTpPfChunks);
    if (pp.size() != 1 || pp[0].size() != 5 || pp[0][0].pos != 2048 || pp[0][0].rows != 512 ||
        pp[0][1].pos != 2560 || pp[0][2].pos != 3072 || pp[0][3].pos != 3584 || pp[0][4].pos != 3712 ||
        pp[0][4].rows != 62) {
      std::fprintf(stderr, "FAIL: multi-snap tp_pass_parts split mismatch\n");
      return 1;
    }
  }
  {
    // Non-uniform per-layer permanent expert quotas (B70_Q4_NONUNIFORM=1) fit every 1-card and tp mode
    // (l0 / l0-int8, bf16 / int8 KV) at default and max context while shifting permanent slots to skewed layers.
    struct EnvGuard {
      bool had = false;
      std::string prev;
      EnvGuard() {
        if (const char* v = std::getenv("B70_Q4_NONUNIFORM")) {
          had = true;
          prev = v;
        }
      }
      ~EnvGuard() {
        if (had) setenv("B70_Q4_NONUNIFORM", prev.c_str(), 1);
        else unsetenv("B70_Q4_NONUNIFORM");
      }
    } guard;
    // Skewed profile: even layers concentrate on top 32 experts; odd layers are flat across top 180.
    std::vector<uint32_t> skewed(size_t(ours.layers) * ours.experts, 1u);
    for (uint32_t l = 0; l < ours.layers; ++l) {
      for (uint32_t e = 0; e < ours.experts; ++e) {
        if ((l & 1u) == 0) skewed[size_t(l) * ours.experts + e] = e < 32 ? 1000u : 1u;
        else skewed[size_t(l) * ours.experts + e] = e < 480 ? 200u : 1u;
      }
    }
    setenv("B70_Q4_NONUNIFORM", "2", 1);
    bool threw = false;
    try {
      const rq::ExpertBudget b = rq::expert_budget(ours, Q4Placement::one(ours), 16384, true, false, true, caps, kReserve);
      (void)rq::fill_tier(ours, b, &skewed);
    } catch (const std::invalid_argument&) {
      threw = true;
    }
    CHECK(threw);
    setenv("B70_Q4_NONUNIFORM", "1", 1);
    for (const bool pf_int8 : {false, true}) {
      for (const bool kv8 : {false, true}) {
        Qwen4ExpDesc d = ours;
        d.pf_int8 = pf_int8;
        d.kv8 = kv8;
        for (const uint32_t L : {16384u, 65536u}) {
          // One card
          {
            const Q4Placement pl = Q4Placement::one(d);
            const rq::ExpertBudget b = rq::expert_budget(d, pl, L, true, false, true, caps, kReserve);
            const rq::ExpertTier t = rq::fill_tier(d, b, &skewed);
            std::vector<rq::DevicePlan> dp = rq::plan(d, pl, L, true, false, false, true);
            rq::apply_tier(dp, d, t);
            CHECK(rq::fits(dp, caps, kReserve));
            CHECK(t.n_vram(1) > t.n_vram(0));
            const rq::ExpertBudget bw = rq::expert_budget(d, pl, L, true, false, true, caps, kReserve, rq::kPfCWide);
            const rq::PfChunkChoice ch = rq::pf_chunk_choice(d, b, bw, &skewed, false);
            CHECK(ch.rows == rq::kPfC || ch.rows == rq::kPfCWide);
            CHECK(ch.ms_wide >= ch.ms_narrow);
          }
          // Tensor parallel
          {
            const Q4Placement tp = Q4Placement::tp2(d, model::Q4TpEnds::Split);
            const rq::ExpertBudget b = rq::tp_expert_budget(d, tp, L, true, false, true, caps, kReserve);
            std::vector<rq::DevicePlan> dp = rq::tp_plan(d, tp, L, true, false, false, true);
            for (uint32_t r = 0; r < 2; ++r) {
              const rq::ExpertTier t = rq::tp_fill_tier(d, b, r, &skewed);
              std::vector<rq::DevicePlan> one_dp = {dp[r]};
              rq::apply_tier(one_dp, model::q4_tp_card(d, r), t);
              CHECK(one_dp[0].total() + kReserve <= caps[r]);
              CHECK(t.n_vram(1) > t.n_vram(0));
            }
            const rq::ExpertBudget bw = rq::tp_expert_budget(d, tp, L, true, false, true, caps, kReserve, rq::kPfCWide);
            const rq::PfChunkChoice ch = rq::pf_chunk_choice(d, b, bw, &skewed, true);
            CHECK_EQ(ch.rows, rq::kPfCWide);
          }
        }
      }
    }
    // Constrained single-card VRAM (12.55 GB, Qwen4-35B-A3B shape) with a skewed profile:
    // non-uniform quotas must not flip 2048 -> 4096 rows by masking permanent-tier loss behind lent scratch.
    {
      std::string types;
      for (uint32_t l = 0; l < 40; ++l)
        types += std::string(l ? "," : "") + (l % 4 == 3 ? "\"full_attention\"" : "\"linear_attention\"");
      const std::string cfg =
          R"({"architectures":["Qwen4MoeForConditionalGeneration"],"model_type":"qwen4_moe","text_config":{"model_type":"qwen4_moe_text","hidden_size":2048,"hc_count":4,)"
          R"("hc_lowrank":256,"vocab_size":248320,"max_position_embeddings":1048576,"linear_num_key_heads":16,)"
          R"("linear_num_value_heads":32,"linear_key_head_dim":128,"linear_value_head_dim":128,"linear_conv_kernel_dim":4,)"
          R"("num_attention_heads":16,"num_key_value_heads":2,"head_dim":256,"indexer_n_heads":4,"indexer_head_dim":128,)"
          R"("indexer_budget":2048,"indexer_compress_ratio":4,"indexer_kv_heads":1,"hidden_act":"silu",)"
          R"("output_gate_type":"sigmoid","num_experts":256,"num_experts_per_tok":8,"moe_intermediate_size":512,)"
          R"("shared_expert_intermediate_size":512,"ple_layer_ids":[2],"ngram_size":3,"heads_per_ngram":8,)"
          R"("ple_embed_dim":2048,"ple_conv_kernel_size":4,"make_ngram_vocab_size_divisible_by":512,)"
          R"("ngram_vocab_size_base":10000000,"eos_token_id":248044,"mtp_num_hidden_layers":1,"num_hidden_layers":40,)"
          R"("rms_norm_eps":1e-06,"full_attention_interval":4,"rope_parameters":{"partial_rotary_factor":0.25,)"
          R"("rope_theta":10000000,"rope_type":"default"},"layer_types":[)" + types + "]}}";
      Qwen4ExpDesc q35 = model::qwen4exp_desc(common::json::parse(cfg), ours.forms);
      q35.pf_int8 = true;
      q35.kv8 = true;
      {
        auto packed = q35;
        packed.kv4 = true;
        CHECK_EQ(rq::kv_row_bytes(packed), 256u);
        CHECK_EQ(rq::kv_scale_row_bytes(packed), 4u);
        CHECK_EQ(rq::kv_bytes_per_pos(q35), 10500u);
        CHECK_EQ(rq::kv_bytes_per_pos(packed), 5380u);
        const auto placement = Q4Placement::one(packed);
        const auto slices = rq::pool_page_bytes(packed, placement);
        CHECK_EQ(slices.size(), 50u);
        CHECK_EQ(slices[0], 256u * runtime::kKvPage);
        CHECK_EQ(slices[1], slices[0]);
        CHECK_EQ(slices[2], 4u * runtime::kKvPage);
        CHECK_EQ(slices[3], slices[2]);
        CHECK_EQ(rq::kv_snapshot_bytes(packed, 0, 16384, false), 5380u * 16384);
        CHECK_EQ(rq::kv_snapshot_bytes(packed, 4, 9, true), 11u * (5 * 520 + 72));
        CHECK_EQ(rq::state_snapshot_bytes(q35, true), rq::state_snapshot_bytes(packed, true));
      }
      const Q4Placement one = Q4Placement::one(q35);
      std::array<size_t, model::kQ4TpCards> b580_caps{};
      b580_caps[0] = 12553000000ull;
      constexpr size_t kB580Reserve = 1000000000ull;
      std::vector<uint32_t> narrow_skew(size_t(q35.layers) * q35.experts, 1u);
      for (uint32_t l = 0; l < q35.layers; ++l) {
        const uint32_t hot = (l & 1u) ? 160u : 100u;
        for (uint32_t e = 0; e < q35.experts; ++e)
          narrow_skew[size_t(l) * q35.experts + e] = e < hot ? (2000u - e * 10u) : 5u;
      }
      const rq::ExpertBudget bn = rq::expert_budget(q35, one, 24576, true, false, true, b580_caps, kB580Reserve, rq::kPfC);
      const rq::ExpertBudget bw = rq::expert_budget(q35, one, 24576, true, false, true, b580_caps, kB580Reserve, rq::kPfCWide);
      const rq::PfChunkChoice ch = rq::pf_chunk_choice(q35, bn, bw, &narrow_skew, false);
      CHECK_EQ(ch.rows, rq::kPfC);
      CHECK(ch.ms_wide > ch.ms_narrow * (1.0 + rq::kPfWideDecodeBar));
    }
    unsetenv("B70_Q4_NONUNIFORM");
    std::printf("non-uniform permanent quotas: one card and tp fit l0/l0-int8 x bf16/int8 at 16k and 64k OK\n");
  }
  return 0;
}
