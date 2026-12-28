// host only: the arithmetic the DFlash engine loop rests on, without a device.
//
//   1. tap_sites: Qwen3.8's drafter taps the outputs of layers 5 / 19 / 33 / 47 / 61 (vLLM's
//      target_layer_id i -> aux index i + 1), so the verify list copies them after the input fold of layers
//      6 / 20 / 34 / 48 / 62; a tap of the last layer goes to the final norm's fold (site = layers); an empty,
//      unordered, repeated or out-of-range list is refused.
//   2. TapVerifyDims: 7 extra GDN slots of one gdn_state each (8 x 151 MB in all on Qwen3.8, slot 0 being
//      gdn_state) and the prefill staging [kC][taps][hidden] bf16.
//   3. The planner counts the drafter's verify slots - on Qwen3.8's pending rows only a snapshot's staging (the GDN
//      state, the conv ring and the drafter's ring) - and prefill taps.
//   4. The adaptive-K cost row: MtpCost::dflash - verify to M = 8, a draft row flat in K
//      - parses back from --spec-cost's syntax, and AdaptiveK over it picks K = 7 on agentic-tool-call acceptance
//      (0.95, DFlash's A4), stays shallow on prose (0.5) and plain on noise (0.1).
#include <cmath>
#include <cstdio>
#include <print>
#include <stdexcept>
#include <vector>

#include "check.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"
#include "server/adaptive_k.h"
#include "cli/dflash_args.h"

namespace {

void tap_sites_case() {
  const model::ModelDesc& d = model::qwen38();
  const std::vector<std::vector<uint32_t>> s = runtime::tap_sites(d, {5, 19, 33, 47, 61});
  CHECK(s.size() == size_t(d.layers) + 1);
  size_t n = 0;
  for (uint32_t site = 0; site <= d.layers; ++site) {
    n += s[site].size();
    const int want = site == 6 ? 0 : site == 20 ? 1 : site == 34 ? 2 : site == 48 ? 3 : site == 62 ? 4 : -1;
    if (want < 0) {
      CHECK(s[site].empty());
    } else {
      CHECK(s[site].size() == 1 && s[site][0] == uint32_t(want));
    }
  }
  CHECK(n == 5);
  // The last layer's output: the final norm's fold (site = layers); layer 0's output: layer 1's input fold.
  const auto last = runtime::tap_sites(d, {0, d.layers - 1});
  CHECK(last[1].size() == 1 && last[1][0] == 0);
  CHECK(last[d.layers].size() == 1 && last[d.layers][0] == 1);
  int refused = 0;
  for (const std::vector<uint32_t>& bad : std::vector<std::vector<uint32_t>>{
           {}, {19, 5}, {5, 5}, {5, d.layers}, {d.layers + 3}}) {
    try {
      (void)runtime::tap_sites(d, bad);
    } catch (const std::invalid_argument&) {
      ++refused;
    }
  }
  CHECK(refused == 5);
  std::print("tap_sites: Qwen3.8's taps 5/19/33/47/61 at the input folds of 6/20/34/48/62, 5 bad lists refused\n");
}

void dims_case() {
  const model::ModelDesc& d = model::qwen38();
  CHECK(runtime::TapVerifyDims::kSlots == 8);
  // One slot: 48 GDN layers x 48 v-heads x 128 x 128 fp32 = 150,994,944 B (MtpDims' slot).
  CHECK(runtime::TapVerifyDims::gdn_spec_bytes(d) == size_t(7) * 150994944u);
  CHECK(runtime::TapVerifyDims::gdn_spec_bytes(d) ==
        runtime::MtpDims::sizes(16384, d, runtime::KvCache::Bf16, 8).gdn_spec);
  CHECK(runtime::TapVerifyDims::prefill_taps_bytes(d, 5, runtime::PrefillScratchDims::kCDefault) == size_t(2048) * 5 * 5120 * 2);
  std::print("TapVerifyDims: 7 slots {:d} B, prefill taps {:d} B\n", runtime::TapVerifyDims::gdn_spec_bytes(d),
             runtime::TapVerifyDims::prefill_taps_bytes(d, 5, runtime::PrefillScratchDims::kCDefault));
}

void plan_case() {
  const model::ModelDesc& d = model::qwen38();
  runtime::DrafterPlan dr;
  dr.weights = 2'053'464'064;   // DFlash's int8 drafter
  dr.fixed = 53'000'000;
  dr.per_position = 512;
  dr.n_taps = 5;
  const runtime::MemoryPlan with = runtime::plan(d, 32768, false, 17'000'000'000ull, {},
                                                 runtime::KvCache::Bf16, dr);
  const runtime::PersistentSizes ps = runtime::PersistentDims::sizes(0, d);
  CHECK(runtime::EngineDims::deferred(d) && with.drafter_slots == ps.gdn_state + ps.conv_ring + dr.ring(32768));
  // one sequence with a drafter on Qwen3.8's shapes makes the deferred GDN rows (Engine::own_.gdn_pend) -
  // planned now (103,022,592 B; plan() left them out before), without the head's deep chain scratch.
  CHECK(with.deep == 2 * runtime::MtpDims::kGdnPendParity && with.deep == size_t{103022592});
  // several sequences beside a drafter each keep their committed rows pending.
  CHECK(runtime::plan_pool(d, {2, 32, 32768}, false, 17'000'000'000ull, {}, runtime::KvCache::Bf16, dr).deep ==
        runtime::EngineDims::sizes(d, runtime::KvCache::Bf16, 2, false, true).gdn_pend);
  const runtime::MemoryPlan decode_only = runtime::plan(d, 32768, false, 17'000'000'000ull,
                                                        runtime::PrefillPath{false}, runtime::KvCache::Bf16, dr);
  CHECK(decode_only.drafter_taps == 0 && with.drafter_taps == runtime::TapVerifyDims::prefill_taps_bytes(d, 5, runtime::PrefillScratchDims::kCDefault));
  std::print("plan with a drafter at 32768: {}\n", runtime::describe(with, 32'530'000'000ull, 1'500'000'000ull).c_str());
}

void head_policy_case() {
  CHECK(cli::dflash::candidate_head(true));
  CHECK(!cli::dflash::candidate_head(false));
  CHECK(cli::dflash::Args{}.format == loader::DraftFormat::Int8);
  const auto full = server::MtpCost::dflash(true, true);
  CHECK(cli::dflash::cost({}, loader::LmHeadForm::Int8).draft[0] < full.draft[0]);
  cli::dflash::Args int4;
  int4.format = loader::DraftFormat::Int4G64;
  CHECK(cli::dflash::cost(int4, loader::LmHeadForm::Int8).draft[0] <
        cli::dflash::cost({}, loader::LmHeadForm::Int8).draft[0]);
  // --parallel tp: DFlash 2 its 7 on tp's table; DSpine K up to 15 (the 16-row tap list), not capped at tp's 7
  CHECK(cli::dflash::cost(int4, loader::LmHeadForm::Int8, true).verify[7] == server::MtpCost::tp_dflash().verify[7]);
  cli::dflash::Args spine = int4;
  spine.dspine = true;
  spine.max_k = 15;
  CHECK(cli::dflash::cost(spine, loader::LmHeadForm::Int8, true).max_k() == 15);
}

void cost_case() {
  using server::MtpCost;
  const MtpCost c = MtpCost::dflash(/*int8_head=*/true, /*int8_drafter=*/true);
  CHECK(c.verify.size() == 8 && c.draft.size() == 7 && c.max_k() == 7);
  for (size_t i = 1; i < c.verify.size(); ++i) CHECK(c.verify[i] > c.verify[i - 1]);
  for (double x : c.draft) CHECK(x == c.draft[0]);   // flat in K: one pass drafts the block
  CHECK(std::fabs(c.draft[0] - (MtpCost::kDFlashDrafterInt8 + MtpCost::kDFlashHeadInt8)) < 1e-12);
  const MtpCost b = MtpCost::dflash(false, false);
  CHECK(b.draft[0] > c.draft[0] && b.verify[7] < c.verify[7] + 0.2);
  // the policy over it
  auto run = [&](double alpha) {
    server::AdaptiveKOptions o;
    o.max_k = 7;
    o.cost = c;
    server::AdaptiveK k(o);
    uint64_t x = 88172645463325252ull;
    for (int it = 0; it < 400; ++it) {
      const uint32_t want = k.next();
      uint32_t j = 0;
      while (j < want) {
        x ^= x << 13, x ^= x >> 7, x ^= x << 17;
        if (double(x % 1000000) / 1e6 >= alpha) break;
        ++j;
      }
      k.observe(want, j);
    }
    return k.current();
  };
  const uint32_t hi = run(0.95), mid = run(0.5), lo = run(0.1);
  std::print("adaptive K over MtpCost::dflash (int8 head, int8 drafter): alpha 0.95 -> K {:d}, 0.5 -> K {:d}, "
             "0.1 -> K {:d}; draft row {:.3f}\n", hi, mid, lo, c.draft[0]);
  // The cost table keeps the widest block worthwhile at high acceptance.
  CHECK(hi == 6 || hi == 7);
  CHECK(c.verify[7] == 1.246703 && c.verify[4] == 1.170806);
  CHECK(mid >= 1 && mid <= 4);
  CHECK(lo == 0);
}

}  // namespace

int main() {
  tap_sites_case();
  dims_case();
  plan_case();
  cost_case();
  head_policy_case();
  std::print("dflash_engine_host_test OK\n");
  return 0;
}
