// max_len auto: the memory planner, on the host. No device, no
// checkpoint: the buffer sizes are runtime/buffer_sizes.h's functions - the ones the
// allocations are made from - and the weights and the device total come in as
// numbers. tests/runtime/memory_plan_box_test.cc holds the plan against the card.
//
// Three things are pinned here:
//   1. the sizes reproduce buffers_test's hand-computed table byte for byte (the
//      device test pins the same numbers against real allocations);
//   2. the plan reproduces measured 131072 line wherever the formula
//      covers it - KV, decode state, prefill scratch and int8 exactly, the model as
//      the measured load total with its RoPE table re-sized;
//   3. max_len_that_fits's contract: a multiple of 256, at most the cap, fits with the
//      reserve, and one more quantum does not.
// It also prints the derived auto lengths the README quotes.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include "check.h"
#include "contract_death.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill/bf16_plan.h"
#include "runtime/prefill/fp32_operands.h"

namespace {
using runtime::PrefillBackend;

// The measured Qwen3.8 load (docs/13-loader.md's printout, bf16 lm_head, max_len
// 16384): total 18,086,971,392 B of which the RoPE table is 4,194,304 (16384 x 256).
constexpr size_t kQwenBf16Weights = 18086971392ull - 4194304ull;            // 18,082,777,088
// The int8 head in place of the bf16 one: 5120 x 248320 int8 + 248320 fp32
// scales (loader::lm_head_int8_bytes) for 2,542,796,800 B of bf16. Derived.
constexpr size_t kLmBf16 = 2542796800ull, kLmInt8 = 1271398400ull + 993280ull;
constexpr size_t kQwenInt8Weights = kQwenBf16Weights - kLmBf16 + kLmInt8;  // 16,812,371,968
// The MTP head's device bytes (loader.cc load_mtp): 424,673,280 bf16 weight elements
// (fc, qkv, o, gate||up, down at mtp_intermediate 17408) + five fp32 norms + the FA
// block. Derived; Qwen3.8's.
constexpr size_t kMtpWeights = 424673280ull * 2 + 5ull * 5120 * 4 + 2048;  // 849,451,008
// The device total memory_line() printed: 32.530 GB (rounded there,
// so +-0.5 MB here).
constexpr size_t kDevice = 32530000000ull;
constexpr size_t kReserve = size_t(runtime::kDefaultReserveGb * 1e9);
constexpr uint32_t kTrained = 262144;   // max_position_embeddings, Qwen3.8

void check_sizes_qwen38() {
  const model::ModelDesc& q = model::qwen38();
  // buffers_test's tables at max_len 16384, every field.
  const runtime::PersistentSizes p = runtime::PersistentDims::sizes(16384, q);
  // the conv ring 32 deep, the scratch 16 rows (twice every row term below). Control 832 B.
  CHECK_EQ(p.control, size_t{832});
  CHECK_EQ(p.gdn_state, size_t{150994944});
  CHECK_EQ(p.conv_ring, size_t{31457280});
  CHECK_EQ(p.kv_k, size_t{536870912});
  CHECK_EQ(p.kv_v, size_t{536870912});
  CHECK_EQ(p.total(), size_t{1240465600 + 640 + 15728640});
  // Decode attention v2's attn_part: [24][32][16][258] fp32 whatever max_len is, 12,681,216 B (16 rows;
  // 64 only on an engine that builds the deep verify lists, DecodeScratchDims::rows)
  // (the removed v1 strided every 64-position block: 50,724,864 B at 16384, at 8 rows).
  const runtime::DecodeScratchSizes d = runtime::DecodeScratchDims::sizes(16384, q);
  CHECK_EQ(d.partials, size_t{2} * 8912896);
  CHECK_EQ(d.logits, size_t{2} * 7946240);
  CHECK_EQ(d.total(), size_t{2} * (68652864 - 50724864 + 6340608));
  CHECK_EQ(runtime::DecodeScratchDims::sizes(16384, q, 64).total(), size_t{8} * (68652864 - 50724864 + 6340608));
  CHECK_EQ(runtime::DecodeScratchDims::rows(q, true, runtime::KvCache::Bf16, 1), 64u);
  CHECK_EQ(runtime::DecodeScratchDims::rows(q, true, runtime::KvCache::Int8, 1), 16u);
  CHECK_EQ(runtime::DecodeScratchDims::rows(q, true, runtime::KvCache::Bf16, 2), 32u);
  CHECK_EQ(runtime::DecodeScratchDims::rows(q, false, runtime::KvCache::Int8, 4), 16u);
  CHECK_EQ(runtime::DecodeScratchDims::rows(q, false, runtime::KvCache::Bf16, 1), 16u);
  // 128k: KV 8,589,934,592.
  CHECK_EQ(runtime::PersistentDims::sizes(131072, q).kv_k * 2, size_t{8589934592ull});
  for (uint32_t L : {4096u, 16384u, 131072u, 262144u})
    CHECK_EQ(runtime::DecodeScratchDims::sizes(L, q).attn_part, size_t{24} * 32 * 16 * 258 * 4);
  const runtime::PrefillScratchSizes s = runtime::PrefillScratchDims::sizes(16384, q, runtime::PrefillScratchDims::kCDefault);
  // ab_out at the a||b GEMM's pitch 256: 2048 x 256 x 4 B (1,048,576 B over the GEMV's 128 columns).
  CHECK_EQ(s.ab_out, size_t{2048} * 256 * 4);
  CHECK_EQ(s.eager(), size_t{700563352});
  CHECK_EQ(runtime::PrefillScratchDims::sizes(131072, q, runtime::PrefillScratchDims::kCDefault).eager(), size_t{700563352});
  CHECK_EQ(s.slab, size_t{35651584});
  CHECK_EQ(s.pf_s, size_t{805306368});
  CHECK_EQ(s.pf_p, size_t{402653184});
  CHECK_EQ(s.pf_q + s.pf_attn + s.pf_s + s.pf_p + s.pf_o + s.pf_rowsum, size_t{1308819456});
  const runtime::MtpSizes m = runtime::MtpDims::sizes(16384, q);
  CHECK_EQ(m.gdn_spec, size_t{3} * 150994944);
  CHECK_EQ(m.kv_k, size_t{33554432});
  // hh at 64 + 1 rows, hctl 832 B; the deferred GDN rows and the deep lists' chain scratch are Engine's own
  // (EngineSizes, no longer a `deep` term of MtpSizes without an MtpBuffers member)
  CHECK_EQ(m.total(), size_t{523176128 + 81920 + 491520 + 640});
  const runtime::EngineSizes e = runtime::EngineDims::sizes(q, runtime::KvCache::Bf16, 1, true, false);
  CHECK_EQ(e.gdn_pend + e.gdn_x + e.conv_x, size_t{103022592 + 150994944 + 47185920});
  // Qwen3.8's lists keep the rows pending: the engine's head buffers hold no GDN slot, and a snapshot stages in
  // EngineSizes::snap_stage - the GDN state, the conv ring, hh row 0 and the head's KV row (K and V; bf16 2 x 2048 B,
  // int8 2 x 1032 B), whatever the sequences.
  CHECK(runtime::EngineDims::deferred(q));
  CHECK_EQ(runtime::MtpDims::sizes(16384, q, runtime::KvCache::Bf16, 4, 1, true).gdn_spec, size_t{0});
  CHECK_EQ(runtime::MtpDims::sizes(16384, q, runtime::KvCache::Bf16, 4, 1, true).total(), m.total() - m.gdn_spec);
  CHECK_EQ(runtime::MtpDims::sizes(16384, q, runtime::KvCache::Bf16, 4, 3, true).gdn_spec, size_t{0});
  CHECK_EQ(e.snap_stage, size_t{150994944 + 31457280 + 10240 + 4096});   // 182,466,560
  CHECK_EQ(runtime::EngineDims::sizes(q, runtime::KvCache::Int8, 4, true, false).snap_stage,
           size_t{150994944 + 31457280 + 10240 + 2064});
  CHECK_EQ(runtime::EngineDims::sizes(q, runtime::KvCache::Bf16, 1, false, false).snap_stage, size_t{0});
  CHECK_EQ(runtime::EngineDims::sizes(q, runtime::KvCache::Bf16, 1, false, true).snap_stage, size_t{0});
  // probe_mtp_steps' 8-slot buffer (verify M = 5..8) - 7 gdn_state copies, the
  // rest as at 4 slots; the default stays the 4 slots above, and [4, 8] is the range.
  const runtime::MtpSizes m8 = runtime::MtpDims::sizes(16384, q, runtime::KvCache::Bf16, 8);
  CHECK_EQ(m8.gdn_spec, size_t{7} * 150994944);
  CHECK_EQ(m8.total() - m8.gdn_spec, m.total() - m.gdn_spec);
  for (uint32_t bad : {3u, 9u}) CHECK(dies([&] { runtime::MtpDims::sizes(16384, q, runtime::KvCache::Bf16, bad); }));
  // (kC + 1) x 5120 x 2 B.
  CHECK_EQ(runtime::mtp_prefill_hidden_bytes(q, runtime::PrefillScratchDims::kCDefault), size_t{2049} * 5120 * 2);
  // Int8State: xq 2048 x 17408 + xs 2048 x 4 + w8 (17408 / 4) x 1024 x 4, and the
  // column scales: 2 x 4 B x the N of every h8 linear - the MLP's gate||up 34816 and down
  // 5120 in each of the 64 layers, and (every prompt linear) the 48 GDN layers' qkv||z 16384 and out_proj
  // 5120, the 16 FA layers' q||k||v 14336 and o_proj 5120.
  CHECK_EQ(runtime::int8_scratch_sizes(17408, runtime::PrefillScratchDims::kCDefault).total(), size_t{35651584 + 8192 + 17825792});
  CHECK_EQ(runtime::int8_scale_bytes(q),
           size_t{8} * (64 * (34816 + 5120) + 48 * (16384 + 5120) + 16 * (14336 + 5120)));
  // = 84,680,704 B, measured "int8 0.085 GB" with all four int4 linears h8.
  CHECK_EQ(runtime::int8_scratch_sizes(17408, runtime::PrefillScratchDims::kCDefault).total() + runtime::int8_scale_bytes(q),
           size_t{84680704});
}

// measured on the card at 131072 (bf16 head, l0-int8, no MTP, before the
// first prefill): "memory: model 18.116 GB, kv 8.590 GB, decode state 0.590 GB,
// prefill scratch 0.700 GB, int8 0.085 GB, total 28.081 GB of 32.530 GB".
void check_spec6_line() {
  // Measured before decode attention v2, with decode attention v1's attn_part (405,798,912 B at 131072, decode
  // state 0.590 GB, total 28.081 GB); v1 is gone (zero-config cleanup), so the plan is v2's: the
  // same engine with 0.399 GB less decode state.
  const runtime::PrefillPath i8{true, PrefillBackend::L0Int8};   // measured on l0-int8, then the default
  // measured with the down's operand from bf16 rows (B70_FP32_OPS=none: no fp32 SwiGLU rows in the int8 term)
  runtime::prefill::testing::set_fp32_ops(0);
  const runtime::MemoryPlan p = runtime::plan(model::qwen38(), 131072, false, kQwenBf16Weights, i8);
  runtime::prefill::testing::set_fp32_ops(runtime::prefill::kFp32OpsDefaults);
  CHECK_EQ(runtime::plan(model::qwen38(), 131072, false, kQwenBf16Weights).decode_state,
           size_t{590450624} - 405798912 + 6340608 + 39997376 + 576);   // + the ring and 16-row scratch (
                                                                        // 28), Control 832 B
  CHECK_EQ(p.rope, size_t{131072} * 256);
  CHECK_EQ(p.model, size_t{18116331520ull});   // the 16384 load re-tabled to 131072
  CHECK_EQ(p.kv, size_t{8589934592ull});
  // gdn_state + conv_ring + control + DecodeScratch with v2's attn_part.
  CHECK_EQ(p.decode_state, size_t{150994944 + 31457280 + 832} + 2 * (68652864 - 50724864 + 6340608));
  CHECK_EQ(p.decode_state, size_t{230990272});
  // l0-int8's short chunks walk the slab (lazy) - prefill scratch 0.700 -> 0.735 GB against the measured
  // line; int8 0.085 GB as measured (every prompt linear's column scales).
  // + a pass's 8 head rows and the split flash's partials (64 spans x 24 q-heads x 128 rows x 258 floats)
  CHECK_EQ(p.prefill_scratch, size_t{700563352} + 35651584 + 125829120 + 8 * 5120 * 2 + 202899456);
  // flash attention, no MTP: the slab, a||b's GEMM slabs and the split's partials
  CHECK_EQ(p.prefill_lazy, size_t{35651584} + 125829120 + 202899456);
  CHECK_EQ(p.int8, size_t{84680704});
  const std::string line = runtime::format_memory("memory", p, kDevice);
  std::printf("%s\n", line.c_str());
  CHECK(line ==
        "memory: model 18.116 GB, kv 8.590 GB, decode state 0.231 GB, prefill scratch 1.065 GB,"
        " int8 0.085 GB, total 28.087 GB of 32.530 GB");   // + a||b's GEMM slabs 0.126 GB, ab_out at pitch 256   // no MTP: no deep verify list, a 16-row scratch
}

void check_paths() {
  const model::ModelDesc& q = model::qwen38();
  const runtime::PrefillScratchSizes s = runtime::PrefillScratchDims::sizes(65536, q, runtime::PrefillScratchDims::kCDefault);
  const runtime::MemoryPlan base = runtime::plan(q, 65536, false, kQwenInt8Weights);
  // MTP: the head's buffers and prefill hidden rows in decode state, and the L0 slab
  // (step_mtp_kv's bf16 linears) on l0-int8. The head's weights are the caller's.
  const runtime::MemoryPlan mtp = runtime::plan(q, 65536, true, kQwenInt8Weights + kMtpWeights);
  // no GDN slots (the lists keep the rows pending); one snapshot staging instead (EngineSizes::snap_stage)
  CHECK_EQ(mtp.mtp_buffers, runtime::MtpDims::sizes(65536, q).total() - size_t{3} * 150994944);
  const size_t stage = runtime::EngineDims::sizes(q, runtime::default_kv_cache(), 1, true, false).snap_stage;
  // + a prompt pass's further runs' rows 0 (runtime::kMaxPassRuns - 1)
  CHECK_EQ(mtp.mtp_hidden, runtime::mtp_prefill_hidden_bytes(q, runtime::PrefillScratchDims::kCDefault) +
                               (runtime::kMaxPassRuns - 1) * size_t{q.hidden} * 2);
  // with the head on bf16 KV the decode scratch holds the deep verify lists' 64 rows, not 16.
  CHECK_EQ(mtp.deep, size_t{103022592 + 150994944 + 47185920});   // Engine's, with the head
  // + the verify lists' head choice word (64 B, EngineSizes::head_gate) and the snapshot staging
  CHECK_EQ(mtp.decode_state, base.decode_state + mtp.mtp_buffers + mtp.mtp_hidden + mtp.deep + 64 + stage +
                                 runtime::DecodeScratchDims::sizes(65536, q, 64).total() -
                                 runtime::DecodeScratchDims::sizes(65536, q).total());
  CHECK_EQ(mtp.prefill_lazy, s.slab + runtime::route_slab_bytes(q, 0, q.layers) + s.pf_split);
  CHECK_EQ(mtp.model, base.model + kMtpWeights);
  // l0: the slab always, no Int8State.
  runtime::PrefillPath l0{true, PrefillBackend::L0};
  const runtime::MemoryPlan pl0 = runtime::plan(q, 65536, false, kQwenInt8Weights, l0);
  CHECK_EQ(pl0.prefill_lazy, s.slab + runtime::route_slab_bytes(q, 0, q.layers) + s.pf_split);
  CHECK_EQ(s.pf_split, size_t{101449728});   // the split flash's partials: 32 spans at 65536
  CHECK_EQ(pl0.int8, size_t{0});
  // Decode only: no prefill scratch, no int8, no MTP hidden rows.
  runtime::PrefillPath none{false, PrefillBackend::L0Int8};
  const runtime::MemoryPlan pd = runtime::plan(q, 65536, true, kQwenInt8Weights + kMtpWeights, none);
  CHECK_EQ(pd.prefill_scratch, size_t{0});
  CHECK_EQ(pd.int8, size_t{0});
  CHECK_EQ(pd.mtp_hidden, size_t{0});
}

// The contract, checked from the outside with plan() itself.
uint32_t check_fit(const model::ModelDesc& d, bool mtp, size_t weights, const char* what,
                   const runtime::PrefillPath& path = {}) {
  const uint32_t L = runtime::max_len_that_fits(d, mtp, weights, kDevice, kReserve, kTrained, path);
  CHECK(L != 0);
  CHECK_EQ(L % runtime::kMaxLenQuantum, 0u);
  CHECK(L <= kTrained);
  const runtime::MemoryPlan p = runtime::plan(d, L, mtp, weights, path);
  CHECK(p.total() + kReserve <= kDevice);
  if (L < kTrained)
    CHECK(runtime::plan(d, L + runtime::kMaxLenQuantum, mtp, weights, path).total() + kReserve >
          kDevice);
  std::printf("auto %-30s -> max_len %6u  (%s)\n", what, L,
              runtime::describe(p, kDevice, kReserve).c_str());
  return L;
}

void check_max_len_that_fits() {
  const model::ModelDesc& q = model::qwen38();
  const uint32_t q8 = check_fit(q, false, kQwenInt8Weights, "qwen3.8 int8 head");
  const uint32_t q8m = check_fit(q, true, kQwenInt8Weights + kMtpWeights, "qwen3.8 int8 head + MTP");
  const uint32_t qb = check_fit(q, false, kQwenBf16Weights, "qwen3.8 bf16 head");
  CHECK(q8m < q8 && qb < q8);
  // Every one of them is above 128k but below the trained 262144 on one card.
  CHECK(q8 > 131072 && q8 < kTrained);

  // A huge card: the trained context caps it, rounded down to the quantum.
  CHECK_EQ(runtime::max_len_that_fits(q, false, kQwenInt8Weights, size_t{1} << 40, kReserve, kTrained),
           kTrained);
  CHECK_EQ(runtime::max_len_that_fits(q, false, kQwenInt8Weights, size_t{1} << 40, kReserve, 40000),
           39936u);
  // Weights alone over the budget: 0, not some tiny context.
  CHECK_EQ(runtime::max_len_that_fits(q, false, size_t{31} * 1000000000, kDevice, kReserve, kTrained),
           0u);
  // The reserve is honoured: a bigger reserve, a shorter context.
  CHECK(runtime::max_len_that_fits(q, false, kQwenInt8Weights, kDevice, size_t{3} * 1000000000,
                                   kTrained) < q8);
  // A cap below one quantum is a caller error.
  bool threw = false;
  try {
    runtime::max_len_that_fits(q, false, kQwenInt8Weights, kDevice, kReserve, 100);
  } catch (const std::invalid_argument&) {
    threw = true;
  }
  CHECK(threw);
  // A trained context under 4096 still gets planned (the floor is min(4096, cap)).
  CHECK_EQ(runtime::max_len_that_fits(q, false, kQwenInt8Weights, kDevice, kReserve, 2048), 2048u);
}

// `--kv-cache int8`: the KV term follows the cache's form. One position of one
// FA layer is 4 kv-heads x (256 int8 + one fp16 scale) = 1032 B for K and as much for V,
// against 2048 + 2048 at bf16: 32 KiB + 256 B per position on Qwen3.8 (16 layers).
// The scales follow every layer's rows in the same allocation.
void check_kv_int8() {
  using runtime::KvCache;
  const model::ModelDesc& q = model::qwen38();
  // bf16 is the allocation it always was, whatever B70_KV_CACHE says when it is explicit.
  CHECK_EQ(runtime::PersistentDims::sizes(16384, q, KvCache::Bf16).kv_k, size_t{536870912});
  const runtime::PersistentSizes p8 = runtime::PersistentDims::sizes(16384, q, KvCache::Int8);
  CHECK_EQ(p8.kv_k, size_t{16} * 16384 * 4 * (256 + 2));   // 270,532,608
  CHECK_EQ(p8.kv_v, p8.kv_k);
  CHECK_EQ(p8.total() - p8.kv_k - p8.kv_v,
           runtime::PersistentDims::sizes(16384, q, KvCache::Bf16).total() - 2 * size_t{536870912});
  CHECK_EQ(runtime::PersistentDims::sizes(1, q, KvCache::Int8).kv_k * 2, size_t{32} * 1024 + 256);
  // 262144 (the trained context) at int8: 8,657,043,456 B - 0.8 % over bf16 at 131072.
  CHECK_EQ(runtime::PersistentDims::sizes(262144, q, KvCache::Int8).kv_k * 2, size_t{8657043456ull});
  // The MTP head's one layer in the same form.
  CHECK_EQ(runtime::MtpDims::sizes(16384, q, KvCache::Int8).kv_k, size_t{16384} * 1032);
  CHECK_EQ(runtime::MtpDims::sizes(16384, q, KvCache::Int8).total(),
           runtime::MtpDims::sizes(16384, q, KvCache::Bf16).total() - 2 * size_t{16384} * (2048 - 1032));
  // no deep lists' chain scratch over int8 KV (Engine's: EngineSizes), and the staging's head KV row at 1032 B, not
  // 2048
  CHECK_EQ(runtime::EngineDims::sizes(q, KvCache::Int8, 1, true, false).total(),
           runtime::EngineDims::sizes(q, KvCache::Bf16, 1, true, false).total() - size_t{150994944 + 47185920} -
               2 * (2048 - 1032));

  // The layout: rows where they always were, then every layer's scales.
  const runtime::KvLayout l8 = runtime::kv_layout(16384, q, q.fa_layers, KvCache::Int8);
  const runtime::KvLayout l16 = runtime::kv_layout(16384, q, q.fa_layers, KvCache::Bf16);
  CHECK_EQ(l16.bytes(), size_t{536870912});
  CHECK_EQ(l16.rows_offset(3), size_t{3} * 16384 * 2048);
  CHECK_EQ(l16.scale_row_bytes(), size_t{0});
  CHECK_EQ(l8.row_bytes(), size_t{1024});
  CHECK_EQ(l8.scale_row_bytes(), size_t{8});
  CHECK_EQ(l8.pos_bytes(), size_t{1032});
  CHECK_EQ(l8.rows_offset(15) + l8.layer_rows(), l8.scales_offset(0));
  CHECK_EQ(l8.scales_offset(0), size_t{16} * 16384 * 1024);
  CHECK_EQ(l8.scales_offset(15) + l8.layer_scales(), l8.bytes());
  CHECK_EQ(l8.bytes(), p8.kv_k);
  {
    char k[1], v[1];
    const runtime::KvLayer L = l8.layer(k, v, 2);
    CHECK(L.int8());
    CHECK_EQ(static_cast<char*>(L.k) - k, std::ptrdiff_t(2 * 16384 * 1024));
    CHECK_EQ(static_cast<char*>(L.vs) - v, std::ptrdiff_t(16 * 16384 * 1024 + 2 * 16384 * 8));
    CHECK(!l16.layer(k, v, 2).int8());
  }

  // The int8 prefill also widens one layer's raw K/V values exactly into bf16 scratch.
  const runtime::MemoryPlan b16 = runtime::plan(q, 131072, true, kQwenInt8Weights + kMtpWeights, {},
                                                KvCache::Bf16);
  const runtime::MemoryPlan b8 = runtime::plan(q, 131072, true, kQwenInt8Weights + kMtpWeights, {},
                                               KvCache::Int8);
  CHECK_EQ(b16.kv, size_t{8589934592ull});
  CHECK_EQ(b8.kv, size_t{131072} * 33024);
  CHECK_EQ(b16.mtp_buffers - b8.mtp_buffers, size_t{2} * 131072 * (2048 - 1032));
  CHECK_EQ(b16.deep - b8.deep, size_t{150994944 + 47185920});   // the deep lists' scratch at bf16
  CHECK_EQ(b16.model, b8.model);
  CHECK_EQ(b8.prefill_scratch - b16.prefill_scratch, size_t{131072} * 4 * 256 * 2 * 2);
  CHECK_EQ(b8.prefill_lazy - b16.prefill_lazy, size_t{536870912});
  runtime::PrefillPath decode_only;
  decode_only.prefill = false;
  CHECK_EQ(runtime::plan(q, 131072, false, kQwenInt8Weights, decode_only, KvCache::Int8).prefill_scratch,
           size_t{0});
  CHECK_EQ(b16.int8, b8.int8);
  CHECK(runtime::describe(b8, kDevice, kReserve).find(", int8 KV cache)") != std::string::npos);
  CHECK(runtime::describe(b16, kDevice, kReserve).find("int8 KV") == std::string::npos);

  // B70_KV_CACHE sets the default.
  setenv("B70_KV_CACHE", "int8", 1);
  CHECK(runtime::default_kv_cache() == KvCache::Int8);
  CHECK_EQ(runtime::PersistentDims::sizes(16384, q).kv_k, p8.kv_k);
  CHECK_EQ(runtime::plan(q, 131072, true, kQwenInt8Weights + kMtpWeights).kv, b8.kv);
  setenv("B70_KV_CACHE", "bf16", 1);
  CHECK(runtime::default_kv_cache() == KvCache::Bf16);
  unsetenv("B70_KV_CACHE");
  CHECK(runtime::default_kv_cache() == KvCache::Bf16);
  CHECK(runtime::parse_kv_cache("int8") == KvCache::Int8);
  bool threw = false;
  try {
    runtime::parse_kv_cache("fp8");
  } catch (const std::runtime_error&) {
    threw = true;
  }
  CHECK(threw);

  // --max-len auto with the int8 cache: the derived lengths the README quotes. Qwen3.8
  // reaches its trained 262144 on one card with or without MTP; each is at least the bf16
  // length, and the contract (fits, the next quantum does not) holds as for bf16.
  struct Row {
    const model::ModelDesc* d;
    bool mtp;
    size_t w;
    const char* what;
  };
  const Row rows[] = {
      {&q, false, kQwenInt8Weights, "qwen3.8 int8 head"},
      {&q, true, kQwenInt8Weights + kMtpWeights, "qwen3.8 int8 head + MTP"},
      {&q, false, kQwenBf16Weights, "qwen3.8 bf16 head"},
      {&q, true, kQwenBf16Weights + kMtpWeights, "qwen3.8 bf16 head + MTP"},
  };
  for (const Row& r : rows) {
    const uint32_t l16 = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, {}, KvCache::Bf16);
    const uint32_t l8 = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, {}, KvCache::Int8);
    CHECK(l8 >= l16 && l8 % runtime::kMaxLenQuantum == 0 && l8 <= kTrained);
    const runtime::MemoryPlan p = runtime::plan(*r.d, l8, r.mtp, r.w, {}, KvCache::Int8);
    CHECK(p.total() + kReserve <= kDevice);
    if (l8 < kTrained)
      CHECK(runtime::plan(*r.d, l8 + runtime::kMaxLenQuantum, r.mtp, r.w, {}, KvCache::Int8)
                    .total() + kReserve > kDevice);
    std::printf("auto --kv-cache int8 %-26s -> max_len %6u (bf16 KV: %6u)  (%s)\n", r.what, l8,
                l16, runtime::describe(p, kDevice, kReserve).c_str());
    if (r.d == &q) CHECK_EQ(l8, kTrained);
  }
}
// the prefill chunk cap (2048 or 4096) as a session value. Every row of the 4096
// table recomputed from model::Qwen35 (not doubled - A13's rule); the 2048 table unchanged.
//
//   ids          4096 x 4 B                                    =        16,384
//   resid        4096 x 5120 x 2 B                             =    41,943,040
//   x            4096 x 17408 x 2 B                            =   142,606,336
//   partials     4096 x 34816 x 4 B                            =   570,425,344
//   ab_out       4096 x 256 x 4 B   (a||b's dense GEMM rows)   =     4,194,304
//   norm_sumsq   20 x 4096 x 4 B                               =       327,680
//   gdn_o        4096 x 48 x 128 x 4 B                         =   100,663,296
//   mixer_out    4096 x 6144 x 2 B                             =    50,331,648
//   logits       1 x 248320 x 4 B   (last position only)       =       993,280
//   argmax_part  1 x 243 x 2 x 4 B                             =         1,944
//   gdn_xb       4096 x 10240 x 2 B                            =    83,886,080
//   gdn_seed     3 x 10240 x 2 B                               =        61,440
//   gdn_g        4096 x 48 x 4 B                               =       786,432
//   gdn_beta     4096 x 48 x 4 B                               =       786,432
//   gdn_A        (4096 / 64 = 64) x 48 x 64 x 64 x 4 B         =    50,331,648
//   gdn_A2       same                                          =    50,331,648
//   gdn_w        4096 x 48 x 128 x 2 B                         =    50,331,648
//   gdn_u        same                                          =    50,331,648
//   pf_q         4096 x 24 x 256 x 2 B                         =    50,331,648
//   pf_attn      same                                          =    50,331,648
//   pf_o         24 x 4096 x 256 x 4 B                         =   100,663,296
//   pf_rowsum    24 x 4096 x 4 B                               =       393,216
//                                                        total = 1,400,070,040
// Cross-check: the three rows that do not scale (logits, argmax_part, gdn_seed) are
// 1,056,664 B, so 2 x (700,563,352 - 1,056,664) + 1,056,664 = 1,400,070,040 (+699,506,688).
void check_chunk_cap() {
  using D = runtime::PrefillScratchDims;
  const model::ModelDesc& q = model::qwen38();
  CHECK_EQ(D::kCDefault, 2048u);
  CHECK_EQ(D::kCMax, 4096u);
  const runtime::PrefillScratchSizes s = D::sizes(16384, q, 4096);
  CHECK_EQ(s.ids, size_t{16384});
  CHECK_EQ(s.resid, size_t{41943040});
  CHECK_EQ(s.x, size_t{142606336});
  CHECK_EQ(s.partials, size_t{570425344});
  CHECK_EQ(s.ab_out, size_t{4194304});
  CHECK_EQ(s.norm_sumsq, size_t{327680});
  CHECK_EQ(s.gdn_o, size_t{100663296});
  CHECK_EQ(s.mixer_out, size_t{50331648});
  CHECK_EQ(s.logits, size_t{993280});
  CHECK_EQ(s.argmax_part, size_t{1944});
  CHECK_EQ(s.gdn_xb, size_t{83886080});
  CHECK_EQ(s.gdn_seed, size_t{61440});
  CHECK_EQ(s.gdn_g, size_t{786432});
  CHECK_EQ(s.gdn_beta, size_t{786432});
  CHECK_EQ(s.gdn_A, size_t{50331648});
  CHECK_EQ(s.gdn_A2, size_t{50331648});
  CHECK_EQ(s.gdn_w, size_t{50331648});
  CHECK_EQ(s.gdn_u, size_t{50331648});
  CHECK_EQ(s.pf_q, size_t{50331648});
  CHECK_EQ(s.pf_attn, size_t{50331648});
  CHECK_EQ(s.pf_o, size_t{100663296});
  CHECK_EQ(s.pf_rowsum, size_t{393216});
  CHECK_EQ(s.eager(), size_t{1400070040});
  CHECK_EQ(s.eager() - D::sizes(16384, q, 2048).eager(), size_t{699506688});
  CHECK_EQ(D::sizes(16384, q, 2048).eager(), size_t{700563352});   // the 2048 table (ab_out at pitch 256)
  CHECK_EQ(s.slab, size_t{35651584});                               // one slab: no row count in it
  CHECK_EQ(s.pf_s, size_t{2} * 805306368);                          // 6 x 4096 x 16384 x 4 B
  CHECK_EQ(s.pf_p, size_t{2} * 402653184);
  // Beside it: MTP's prefill hidden rows (C + 1) x 5120 x 2 B; Int8State's xq C x 17408 and
  // xs C x 4 (w8 is one slab); DFlash's tap staging C x taps x 5120 x 2 B.
  CHECK_EQ(runtime::mtp_prefill_hidden_bytes(q, 4096), size_t{4097} * 5120 * 2);
  CHECK_EQ(runtime::mtp_prefill_hidden_bytes(q, 2048), size_t{2049} * 5120 * 2);
  CHECK_EQ(runtime::int8_scratch_sizes(17408, 4096).total(), size_t{71303168 + 16384 + 17825792});
  CHECK_EQ(runtime::int8_scratch_sizes(17408, 2048).total(), size_t{35651584 + 8192 + 17825792});
  CHECK_EQ(runtime::TapVerifyDims::prefill_taps_bytes(q, 5, 4096), size_t{4096} * 5 * 5120 * 2);

  // Refusals: a cap is 2048 or 4096.
  auto throws = [](auto&& f, const char* needle) {
    try {
      f();
    } catch (const std::invalid_argument& e) {
      if (needle && std::string(e.what()).find(needle) == std::string::npos) {
        std::printf("message '%s' lacks '%s'\n", e.what(), needle);
        return false;
      }
      return true;
    }
    return false;
  };
  for (uint32_t bad : {0u, 1024u, 3072u, 32768u})
    CHECK(throws([&] { D::sizes(16384, q, bad); }, nullptr));
  runtime::check_prefill_chunk_cap(q, 4096);
  runtime::check_prefill_chunk_cap(q, 8192);
  runtime::check_prefill_chunk_cap(q, 16384);
  // A --prefill-chunk width to the cap it needs: 0 = none asked; up to 2048 -> 2048; up to
  // 4096 -> 4096; up to 8192 -> 8192; up to 16384 -> 16384; above, refused.
  CHECK_EQ(runtime::prefill_chunk_cap_for(0, q), 0u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(16, q), 2048u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(2048, q), 2048u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(2049, q), 4096u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(4096, q), 4096u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(4097, q), 8192u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(8192, q), 8192u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(8193, q), 16384u);
  CHECK_EQ(runtime::prefill_chunk_cap_for(16384, q), 16384u);
  CHECK(throws([&] { runtime::prefill_chunk_cap_for(16385, q); }, "16384"));
  // The engines' default cap: 2048, read from no environment variable;
  // only the test seam moves it (tests/chunk_cap_arg.h), and only to a cap.
  CHECK_EQ(runtime::default_prefill_chunk_cap(), 2048u);
  runtime::testing::set_default_prefill_chunk_cap(4096);
  CHECK_EQ(runtime::default_prefill_chunk_cap(), 4096u);
  CHECK(throws([] { runtime::testing::set_default_prefill_chunk_cap(3000); }, "3000"));
  runtime::testing::set_default_prefill_chunk_cap(2048);
  CHECK_EQ(runtime::default_prefill_chunk_cap(), 2048u);

  // The planner's prefill term at both caps: l0-int8 with MTP, one DFlash-sized tap count.
  const runtime::PrefillPath i8c2{true, PrefillBackend::L0Int8, 2048};
  const runtime::PrefillPath i8c4{true, PrefillBackend::L0Int8, 4096};
  const size_t w = kQwenInt8Weights + kMtpWeights;
  const runtime::MemoryPlan p2 = runtime::plan(q, 65536, true, w, i8c2);
  const runtime::MemoryPlan p4 = runtime::plan(q, 65536, true, w, i8c4);
  // and the down's fp32 SwiGLU rows (q38_down, on by default; none under B70_FP32_OPS=none): 2048 rows x 17408 more
  const size_t down = runtime::prefill::fp32_down() ? size_t{2048} * 17408 * 4 : 0;
  CHECK_EQ(p4.prefill_scratch - p2.prefill_scratch, size_t{699506688});
  CHECK_EQ(p4.int8 - p2.int8, size_t{35659776} + down);
  CHECK_EQ(p4.mtp_hidden - p2.mtp_hidden, size_t{20971520});
  CHECK_EQ(p4.kv, p2.kv);
  CHECK_EQ(p4.total() - p2.total(), size_t{699506688 + 35659776 + 20971520} + down);   // ~0.756 GB (+0.143)
  CHECK_EQ(runtime::plan(q, 65536, true, w, runtime::PrefillPath{true, PrefillBackend::L0Int8}).total(),
           p2.total());                                                         // the default is 2048
  runtime::DrafterPlan dr;
  dr.weights = 1;
  dr.n_taps = 5;
  CHECK_EQ(runtime::plan(q, 65536, false, kQwenInt8Weights, i8c4, runtime::KvCache::Bf16, dr).drafter_taps -
               runtime::plan(q, 65536, false, kQwenInt8Weights, i8c2, runtime::KvCache::Bf16, dr).drafter_taps,
           size_t{104857600});

  // Ruling (i), context first: --max-len auto plans at 2048, and 4096 is taken only
  // when the plan at the session's max_len has room for it anyway.
  struct Row {
    const model::ModelDesc* d;
    bool mtp;
    size_t w;
    runtime::KvCache kv;
    const char* what;
  };
  const Row rows[] = {
      {&q, true, kQwenInt8Weights + kMtpWeights, runtime::KvCache::Bf16, "qwen3.8 + MTP, bf16 KV"},
      {&q, false, kQwenInt8Weights, runtime::KvCache::Int8, "qwen3.8, int8 KV"},
      {&q, true, kQwenInt8Weights + kMtpWeights, runtime::KvCache::Int8, "qwen3.8 + MTP, int8 KV"},
  };
  for (const Row& r : rows)
    for (PrefillBackend b : {PrefillBackend::L0, PrefillBackend::L0Int8}) {
      const runtime::PrefillPath path{true, b, 2048};
      const uint32_t L = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, path, r.kv);
      CHECK(L != 0);
      const uint32_t cap =
          runtime::prefill_chunk_cap_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, L, path, r.kv);
      runtime::PrefillPath at = path;
      at.chunk_cap = cap;
      // Whatever the rule picks, the session's max_len still fits with its reserve.
      CHECK(runtime::plan(*r.d, L, r.mtp, r.w, at, r.kv).total() + kReserve <= kDevice);
      // Below the trained context, auto leaves less than one quantum of slack: 2048.
      if (L < kTrained) CHECK_EQ(cap, 2048u);
      // 4096 exactly when its plan fits.
      at.chunk_cap = 4096;
      CHECK_EQ(cap == 4096u, runtime::plan(*r.d, L, r.mtp, r.w, at, r.kv).total() + kReserve <= kDevice);
      std::printf("chunk cap %-26s %-7s auto max_len %6u -> cap %u\n", r.what,
                  b == PrefillBackend::L0 ? "l0" : "l0-int8", L, cap);
      // An explicit --max-len well below auto: 4096 on the bf16 pass; the int8 pass takes the widest cap that leaves
      // kWideSlabRoom beside its plan.
      const uint32_t below = runtime::prefill_chunk_cap_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, 65536, path, r.kv);
      if (b == PrefillBackend::L0) {
        CHECK_EQ(below, 4096u);
      } else {
        uint32_t expected = 4096;
        for (const uint32_t wide : {16384u, 8192u}) {
          at.chunk_cap = wide;
          if (expected == 4096 &&
              runtime::plan(*r.d, 65536, r.mtp, r.w, at, r.kv).total() + kReserve + runtime::kWideSlabRoom <= kDevice)
            expected = wide;
        }
        CHECK_EQ(below, expected);
        std::printf("explicit 65536, %s: cap %u\n", r.what, below);
      }
    }

  // The 2026-11-24 decision (cli::planned_chunk_cap): --max-len auto on the bf16 prompt pass plans at 4096 - a shorter
  // auto context below the trained one, and the chunk cap chosen at it is 4096.
  for (const Row& r : rows) {
    const runtime::PrefillPath at2{true, PrefillBackend::L0, 2048}, at4{true, PrefillBackend::L0, 4096};
    const uint32_t L2 = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, at2, r.kv);
    const uint32_t L4 = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, at4, r.kv);
    CHECK(L4 != 0 && L4 <= L2);
    if (L2 < kTrained) CHECK(L4 < L2);
    CHECK_EQ(runtime::prefill_chunk_cap_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, L4, at4, r.kv), 4096u);
    std::printf("auto at 4096 %-26s l0      max_len %6u (at 2048: %6u)\n", r.what, L4, L2);
  }

  // The int8 prompt pass under auto plans at 4096 the same way (cli::planned_chunk_cap): every row, with and
  // without a drafter, one request and a page pool of four; and the largest context stays reachable - an
  // explicit --max-len at the trained context plans at the cap that fits beside it wherever the auto context
  // at 2048 reaches it.
  runtime::DrafterPlan draft;   // a stand-in near the int8 DFlash drafter's term (dflash_plan_test has the real one)
  draft.weights = 1'000'000'000ull;
  draft.fixed = 60'000'000ull;
  draft.per_position = 512;
  draft.n_taps = 5;
  const runtime::DrafterPlan* const drafters[] = {nullptr, &draft};
  for (const Row& r : rows)
    for (const runtime::DrafterPlan* dr : drafters) {
      if (r.kv != runtime::KvCache::Int8) continue;   // the int8 pass runs the int8 cache
      if (dr && r.mtp) continue;                      // a drafter replaces the MTP head
      const runtime::DrafterPlan with = dr ? *dr : runtime::DrafterPlan{};
      const runtime::PrefillPath at2{true, PrefillBackend::L0Int8, 2048}, at4{true, PrefillBackend::L0Int8, 4096};
      const uint32_t L2 = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, at2, r.kv, with);
      const uint32_t L4 = runtime::max_len_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, at4, r.kv, with);
      CHECK(L4 >= runtime::kMinAutoMaxLen && L4 <= L2);
      CHECK_EQ(runtime::prefill_chunk_cap_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, L4, at4, r.kv, with),
               4096u);
      const runtime::PoolShape pool =
          runtime::pool_that_fits(*r.d, 4, r.mtp, r.w, kDevice, kReserve, kTrained, at4, r.kv, with);
      CHECK(pool.pages != 0);
      CHECK(runtime::plan_pool(*r.d, pool, r.mtp, r.w, at4, r.kv, with).total() + kReserve <= kDevice);
      if (L2 == kTrained) {   // the full context: an explicit --max-len, at the cap that fits beside it
        const uint32_t cap =
            runtime::prefill_chunk_cap_that_fits(*r.d, r.mtp, r.w, kDevice, kReserve, kTrained, at2, r.kv, with);
        runtime::PrefillPath at = at2;
        at.chunk_cap = cap;
        CHECK(runtime::plan(*r.d, kTrained, r.mtp, r.w, at, r.kv, with).total() + kReserve <= kDevice);
      }
      std::printf("auto at 4096 %-26s l0-int8%s max_len %6u (at 2048: %6u), pool of 4 up to %6u\n", r.what,
                  dr ? " + drafter" : "", L4, L2, pool.cap);
    }
}

void check_bf16_stream() {
  using runtime::prefill::bf16_plan;
  constexpr size_t gib = size_t(1) << 30;
  const auto base = bf16_plan(0, 262144, 12 * gib, 28 * gib);
  CHECK_EQ(base.max_len, 16384u);
  CHECK_EQ(base.fixed + base.gpu_budget, 11 * gib);
  CHECK_EQ(base.host_budget, 24 * gib + (512u << 20));
  const auto ov = bf16_plan(0, 262144, 12 * gib, 28 * gib, false, true);
  CHECK_EQ(ov.max_len, 16384u);
  CHECK_EQ(ov.fixed + ov.gpu_budget, 11 * gib);
  CHECK(ov.gpu_budget > base.gpu_budget);
  const auto spec = bf16_plan(0, 262144, 12 * gib, 28 * gib, true);
  CHECK_EQ(spec.max_len, 16384u);
  CHECK(spec.fixed > base.fixed && spec.host_budget < base.host_budget);
  const auto spec_ov = bf16_plan(0, 262144, 12 * gib, 28 * gib, true, true);
  CHECK_EQ(spec_ov.max_len, 16384u);
  CHECK(spec_ov.fixed > ov.fixed && spec_ov.gpu_budget > spec.gpu_budget);
  const auto full = bf16_plan(262144, 262144, 32 * gib, 3 * gib);
  CHECK_EQ(full.host_budget, 0u);
  CHECK_EQ(full.fixed - base.fixed, size_t(262144 - 16384) * (65536 + 256));
  const auto full_ov = bf16_plan(262144, 262144, 32 * gib, 3 * gib, false, true);
  CHECK_EQ(full_ov.host_budget, 0u);
  CHECK_EQ(full_ov.fixed - ov.fixed, size_t(262144 - 16384) * (65536 + 256));
  // 32 GiB Arc Pro B70: default auto context (16384) and full trained context with MTP + overlap.
  for (bool with_spec : {false, true}) {
    for (bool overlap : {false, true}) {
      const auto b70 = bf16_plan(0, 262144, 32 * gib, 28 * gib, with_spec, overlap);
      CHECK_EQ(b70.max_len, 16384u);
      CHECK_EQ(b70.fixed + b70.gpu_budget, 31 * gib);
      CHECK(b70.gpu_budget > 20 * gib);
    }
  }
  const auto b70_full_spec = bf16_plan(262144, 262144, 32 * gib, 28 * gib, true, true);
  CHECK_EQ(b70_full_spec.max_len, 262144u);
  CHECK_EQ(b70_full_spec.fixed + b70_full_spec.gpu_budget, 31 * gib);
  bool refused = false;
  try {
    (void)bf16_plan(262144, 262144, 12 * gib, 28 * gib);
  } catch (const std::runtime_error&) {
    refused = true;
  }
  CHECK(refused);
}
}  // namespace

int main() {
  check_bf16_stream();
  check_chunk_cap();
  check_sizes_qwen38();
  check_spec6_line();
  check_paths();
  check_max_len_that_fits();
  check_kv_int8();
  std::puts("memory_plan_test OK");
  return 0;
}
