// A tensor-parallel card's descriptor, plan and kernel names - host only.
//
//   desc    model::tp_card_desc(qwen38, crossing) against the per-card table: heads, widths, every
//           linear's K / N / S / layout (the row-parallel S halved under slices, kept under folded), a||b's padding,
//           the head's 124160 rows, the small blocks' offsets (gdn_step's NEGA_OFF / DTBIAS_OFF in the CMake block),
//           the suffixes that name the per-card binaries; another architecture refused by name.
//   plan    a card's KV and GDN state are half one card's at every max_len and KV form; the crossing's bytes; the
//           list's launches (774 + 128); --max-len auto under TP is limited by the tighter card.
//   names   kernels::tp_cross_variant / tp_argmax_variant: the CMake block's names.
#include <array>
#include <vector>
#include <cstddef>
#include <cstdio>
#include <functional>
#include <stdexcept>
#include <string>

#include "check.h"
#include "contract_death.h"
#include "kernels/tp_kernels.h"
#include "model/model_desc.h"
#include "runtime/buffer_sizes.h"
#include "runtime/control.h"
#include "runtime/memory_plan.h"
#include "runtime/prefill_chunks.h"
#include "runtime/tp_plan.h"
#include "runtime/tp_protocol.h"

namespace {
using model::LinearId;

void check_shape(const model::ModelDesc& d, LinearId id, uint32_t K, uint32_t N, uint32_t S, uint32_t L) {
  const model::GemvShape& s = d.shape(id);
  if (s.K != K || s.N != N || s.S != S || s.layout != L)
    std::fprintf(stderr, "%s linear %d: %u x %u S%u L%u, want %u x %u S%u L%u\n", d.name.c_str(), int(id), s.K, s.N,
                 s.S, s.layout, K, N, S, L);
  CHECK(s.K == K && s.N == N && s.S == S && s.layout == L);
}

bool throws(const std::function<void()>& f, const char* what) {
  try {
    f();
  } catch (const std::exception& e) {
    return std::string(e.what()).find(what) != std::string::npos;
  }
  return false;
}
}  // namespace

// where a TP prefill cuts a prompt (runtime::tp_prefill_chunks) and its prefill plan.
void check_prefill() {
  using C = std::vector<std::array<uint32_t, 2>>;
  CHECK(runtime::tp_prefill_chunks(0, 2048, 2048) == (C{{0, 1024}, {1024, 1024}}));
  CHECK(runtime::tp_prefill_chunks(0, 16384, 2048).size() == 8);
  for (const auto& c : runtime::tp_prefill_chunks(0, 16384, 2048)) CHECK_EQ(c[1], 2048u);
  CHECK(runtime::tp_prefill_chunks(0, 2820, 2048) == (C{{0, 1472}, {1472, 1348}}));
  CHECK(runtime::tp_prefill_chunks(0, 2820, 1024) == (C{{0, 1024}, {1024, 1024}, {2048, 448}, {2496, 324}}));
  CHECK(runtime::tp_prefill_chunks(0, 6000, 2048) == (C{{0, 2048}, {2048, 2048}, {4096, 960}, {5056, 944}}));
  CHECK(runtime::tp_prefill_chunks(100, 42, 2048) == (C{{100, 42}}));    // one chunk: no pair
  CHECK(runtime::tp_prefill_chunks(7, 100, 2048) == (C{{7, 64}, {71, 36}}));
  // with the hook (block 2048) and the tail (6144), pairs end on 4096 multiples before the tail's start
  // ((end - 6144) rounded down to 2048) and on every 2048 multiple in it - two 1024-row chunks a pair.
  {
    const auto ch = runtime::tp_prefill_chunks(0, 20000, 2048, 2048, 6144);   // the tail from 12288
    std::vector<uint32_t> ends;
    for (size_t j = 0; j < ch.size(); j += 2) ends.push_back(ch[std::min(j + 1, ch.size() - 1)][0] +
                                                             ch[std::min(j + 1, ch.size() - 1)][1]);
    CHECK(ends == (std::vector<uint32_t>{4096, 8192, 12288, 14336, 16384, 18432, 20000}));
    CHECK(ch[6] == (std::array<uint32_t, 2>{12288, 1024}));
    CHECK(ch[7] == (std::array<uint32_t, 2>{13312, 1024}));
    CHECK(ch[0] == (std::array<uint32_t, 2>{0, 2048}));
  }
  CHECK(runtime::tp_prefill_chunks(0, 10000, 2048, 2048, 6144) ==   // the tail from 2048: one 2048-row pair first
        (C{{0, 1024}, {1024, 1024}, {2048, 1024}, {3072, 1024}, {4096, 1024}, {5120, 1024}, {6144, 1024}, {7168, 1024},
           {8192, 960}, {9152, 848}}));
  CHECK(runtime::tp_prefill_chunks(0, 6000, 2048, 2048, 6144) ==   // short: all tail
        (C{{0, 1024}, {1024, 1024}, {2048, 1024}, {3072, 1024}, {4096, 960}, {5056, 944}}));
  CHECK(runtime::tp_prefill_chunks(4096, 1904, 2048, 2048, 6144) == (C{{4096, 960}, {5056, 944}}));   // a restore's rest
  CHECK(runtime::tp_prefill_chunks(0, 6000, 2048, 2048) ==   // no tail: the 4096 stride
        (C{{0, 2048}, {2048, 2048}, {4096, 960}, {5056, 944}}));
  CHECK(runtime::tp_prefill_chunks(0, 7000, 2048, 2048, 1) ==   // TpEngine's: the stride, then the last block end
        (C{{0, 2048}, {2048, 2048}, {4096, 1024}, {5120, 1024}, {6144, 448}, {6592, 408}}));
  // `grid` (--deterministic): also the prompt's grid point (the last multiple of 64 at least 8 before its end), the
  // rows after it a chunk alone
  {
    const auto ch = runtime::tp_prefill_chunks(0, 20000, 2048, 2048, 6144, true);
    std::vector<uint32_t> ends;
    for (size_t j = 0; j < ch.size(); j += 2) ends.push_back(ch[std::min(j + 1, ch.size() - 1)][0] +
                                                             ch[std::min(j + 1, ch.size() - 1)][1]);
    CHECK(ends == (std::vector<uint32_t>{4096, 8192, 12288, 14336, 16384, 18432, 19968, 20000}));
  }
  CHECK(runtime::tp_prefill_chunks(0, 10000, 2048, 2048, 6144, true) ==
        (C{{0, 1024}, {1024, 1024}, {2048, 1024}, {3072, 1024}, {4096, 1024}, {5120, 1024}, {6144, 1024}, {7168, 1024},
           {8192, 896}, {9088, 896}, {9984, 16}}));
  CHECK(runtime::tp_prefill_chunks(0, 6000, 2048, 2048, 6144, true) ==
        (C{{0, 1024}, {1024, 1024}, {2048, 1024}, {3072, 1024}, {4096, 960}, {5056, 896}, {5952, 48}}));
  CHECK(runtime::tp_prefill_chunks(4096, 1904, 2048, 2048, 6144, true) == (C{{4096, 960}, {5056, 896}, {5952, 48}}));
  CHECK(runtime::tp_prefill_chunks(0, 6000, 2048, 2048, 0, true) ==
        (C{{0, 2048}, {2048, 2048}, {4096, 960}, {5056, 896}, {5952, 48}}));
  CHECK(runtime::tp_prefill_chunks(0, 7000, 2048, 2048, 1, true) ==   // TpEngine's: the last block end, then the grid point
        (C{{0, 2048}, {2048, 2048}, {4096, 1024}, {5120, 1024}, {6144, 448}, {6592, 384}, {6976, 24}}));
  CHECK(dies([] { runtime::tp_prefill_chunks(0, 10, 1000); }));   // a chunk off the 64-grid
  // The prefill plan: the one-card scratch term at the card's shapes plus the TP buffers (one 2048-row residual,
  // two own halves in fp32 and their bf16 copies, four bf16 landing slots: 2048 x 5120 x 22 B), and auto gives a
  // shorter context with it.
  const model::ModelDesc& d = model::tp_card_desc(model::qwen38(), model::TpCrossing::Folded);
  CHECK_EQ(runtime::tp_prefill_extra_bytes(d, 2048), size_t(2048) * 5120 * 22);
  runtime::PrefillPath pf;
  const runtime::MemoryPlan with = runtime::tp_card_plan(d, model::TpCrossing::Folded, 32768, size_t(10) << 30,
                                                         runtime::KvCache::Bf16, pf);
  const runtime::MemoryPlan without = runtime::tp_card_plan(d, model::TpCrossing::Folded, 32768, size_t(10) << 30);
  CHECK(with.prefill_scratch > without.prefill_scratch + runtime::tp_prefill_extra_bytes(d, 2048) / 2);
  CHECK_EQ(without.prefill_scratch, size_t(0));
  const std::array<size_t, 2> w{size_t(10) << 30, size_t(10) << 30}, dev{size_t(16) << 30, size_t(16) << 30};   // below the 262144 cap
  CHECK(runtime::tp_max_len_that_fits(d, model::TpCrossing::Folded, w, dev, 0, 262144, runtime::KvCache::Bf16, pf) <
        runtime::tp_max_len_that_fits(d, model::TpCrossing::Folded, w, dev, 0, 262144));
  // The int8 KV widening exists at the card's 12 / 2 heads (PrefillScratch::kv8_raw_buffer).
  CHECK(runtime::PrefillScratchDims::sizes(32768, d, 2048).kv8_raw == size_t(32768) * 512 * 2 * 2);
}

int main() {
  check_prefill();
  const model::ModelDesc& one = model::qwen38();
  for (model::TpCrossing c : {model::TpCrossing::Slices, model::TpCrossing::Folded}) {
    const model::ModelDesc& d = model::tp_card_desc(one, c);
    CHECK(&d == &model::tp_card_desc(one, c));   // a process-lifetime singleton
    const uint32_t rs = c == model::TpCrossing::Slices ? 2 : 4;   // the row-parallel S
    CHECK_EQ(d.layers, 64u);
    CHECK_EQ(d.gdn_layers, 48u);
    CHECK_EQ(d.fa_layers, 16u);
    CHECK_EQ(d.hidden, 5120u);
    CHECK_EQ(d.gdn_k_heads, 8u);
    CHECK_EQ(d.gdn_v_heads, 24u);
    CHECK_EQ(d.fa_q_heads, 12u);
    CHECK_EQ(d.fa_kv_heads, 2u);
    CHECK_EQ(d.intermediate, 8704u);
    CHECK_EQ(d.mtp_intermediate, 0u);
    CHECK(d.doc_w == 0);
    CHECK_EQ(d.vocab_used, one.vocab_used);
    check_shape(d, LinearId::QkvZ, 5120, 8192, 1, 1);    // q 1024 | k 1024 | v 3072 | z 3072
    check_shape(d, LinearId::AB, 5120, 128, 1, 0);
    CHECK_EQ(d.linear(LinearId::AB).pad_n, 48u);         // 24 a + 24 b, zero-padded to 128 as one card's 96
    check_shape(d, LinearId::OutProj, 3072, 5120, rs, 0);
    check_shape(d, LinearId::GateUp, 5120, 17408, 8, 0);
    check_shape(d, LinearId::Down, 8704, 5120, rs, 0);
    check_shape(d, LinearId::Qkv, 5120, 7168, 2, 0);     // q||gate 6144 | k 512 | v 512
    check_shape(d, LinearId::OProj, 3072, 5120, rs, 0);
    CHECK_EQ(d.lm_head(model::WeightKind::Int8).shape.N, 124160u);
    CHECK_EQ(d.lm_head(model::WeightKind::Int4).shape.N, 124160u);
    CHECK_EQ(d.ffn_fold_s(), rs);
    // Every row-parallel slice is the one-card slice length (the slices form's bitwise premise).
    if (c == model::TpCrossing::Slices)
      for (LinearId id : {LinearId::OutProj, LinearId::OProj, LinearId::Down})
        CHECK_EQ(d.shape(id).K / d.shape(id).S, one.shape(id).K / one.shape(id).S);
    const loader::SmallLayout sl = d.small_layout();
    CHECK_EQ(sl.gdn_off_nega, size_t(81920));    // NEGA_OFF 20480 floats
    CHECK_EQ(sl.gdn_off_dtbias, size_t(82016));  // DTBIAS_OFF 20504 floats
    CHECK_EQ(d.gdn_suffix(), std::string("_GK8V24"));
    CHECK_EQ(d.fa_suffix(), std::string("_Q12KV2"));
    CHECK_EQ(d.intermediate_suffix(), std::string("_I8704"));
    CHECK_EQ(d.hidden_suffix(), std::string());

    // The plan: half the per-position KV and half the GDN state at every length and form.
    for (runtime::KvCache kv : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
      for (uint32_t len : {4096u, 16384u, 131072u}) {
        const runtime::PersistentSizes p1 = runtime::PersistentDims::sizes(len, one, kv);
        const runtime::PersistentSizes pc = runtime::PersistentDims::sizes(len, d, kv);
        CHECK_EQ(2 * pc.kv_k, p1.kv_k);
        CHECK_EQ(2 * pc.gdn_state, p1.gdn_state);
        CHECK_EQ(2 * pc.conv_ring, p1.conv_ring);
        const runtime::MemoryPlan mp = runtime::tp_card_plan(d, c, len, size_t(11e9), kv);
        CHECK_EQ(mp.kv, pc.kv_k + pc.kv_v);
        CHECK(mp.decode_state > runtime::tp_crossing_bytes(d, c));
      }
    // a drafter's prefill tap staging on a card is its window's rows (TpPfCard::df_taps) and the wide projection's
    // padding to 256, not a chunk's.
    {
      runtime::DrafterPlan dr;
      dr.weights = 1;
      dr.n_taps = 5;
      dr.window = 4096;
      const runtime::MemoryPlan mp = runtime::tp_card_plan(d, c, 16384, size_t(11e9), runtime::KvCache::Bf16,
                                                           runtime::PrefillPath{}, false, dr);
      CHECK_EQ(mp.drafter_taps, runtime::TapVerifyDims::prefill_taps_bytes(d, 5, 4096) +
                                     size_t(runtime::kRestoreGrid + runtime::kGridMargin + 255) * 5 * d.hidden * 2);
    }
    const runtime::tp::Layout L = runtime::tp::layout(d, c);
    CHECK_EQ(L.s_msg, c == model::TpCrossing::Slices ? 2u : 1u);
    std::printf("%s: crossing %zu B a card (landing %zu B)\n", d.name.c_str(), runtime::tp_crossing_bytes(d, c),
                L.total_bytes());
    // --max-len auto: the tighter card decides.
    const std::array<size_t, 2> w{size_t(11e9), size_t(11e9)};
    const uint32_t both = runtime::tp_max_len_that_fits(d, c, w, {size_t(32e9), size_t(32e9)}, size_t(1.5e9), 262144);
    const uint32_t tight =
        runtime::tp_max_len_that_fits(d, c, w, {size_t(32e9), size_t(24e9)}, size_t(1.5e9), 262144);
    CHECK(both >= tight && tight > 0);
    CHECK_EQ(runtime::tp_max_len_that_fits(d, c, {size_t(31e9), size_t(11e9)}, {size_t(32e9), size_t(32e9)},
                                           size_t(1.5e9), 262144),
             0u);
    std::printf("%s: --max-len auto at 11 GB of weights a card: %u (32 + 32 GB), %u (32 + 24 GB)\n", d.name.c_str(),
                both, tight);
  }
  CHECK(throws([] {
          model::ModelDesc other = model::qwen38();
          other.architecture = "LlamaForCausalLM";
          model::tp_card_desc(other, model::TpCrossing::Slices);
        }, "built for Qwen3.8 only"));

  // The binaries the CMake block builds.
  CHECK_EQ(kernels::tp_cross_variant(1, 5120, 20, 2, false, 0), std::string("tp_cross_M1_K5120_G20_S2_X_R0"));
  CHECK_EQ(kernels::tp_cross_variant(1, 5120, 20, 4, true, 1), std::string("tp_cross_M1_K5120_G20_S4_F_R1"));
  CHECK_EQ(kernels::tp_argmax_variant(1, 124160, 123917, 124160), std::string("tp_argmax_M1_N124160_U123917_B124160"));
  CHECK_EQ(kernels::kCtrlOutValue * 4, uint32_t(offsetof(runtime::Control, out_value)));
  CHECK_EQ(runtime::tp::kMRows, kernels::kTpMRows);
  CHECK_EQ(runtime::tp::kFoldG, runtime::DecodeScratchDims::kNormGroups);
  std::printf("tp_desc_test: OK\n");
  return 0;
}
