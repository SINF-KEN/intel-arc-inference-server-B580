#include "runtime/prefill/gdn.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <filesystem>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/prefill/pf_kernels.h"
#include "loader/loader.h"
#include "loader/small_layout.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill/fp32_operands.h"

// The ten launches of one GDN layer's chunk, in order. Every one takes `C` as a
// RUNTIME argument, so one binary set serves every chunk width `--prefill-chunk` can
// ask for (interfaces.md, "Layout conventions").
//
// **Ordering is the Context's list and nothing else.** Launch 2 reads
// the ring slots launch 1 lifted; launch 3 rewrites `xb` in place after launch
// 2 wrote it; launch 6 overwrites `A` with `T` and launch 7 reads that `T`;
// launch 9 reads launches 7 and 8's outputs and is the only writer of
// `gdn_state`. No events, no fences: `context.cc` puts a barrier between two
// launches and `tests/prefill/context_test.cc`'s launch chain is the empirical
// check on that guarantee.
//
// **Note.** Launches 5, 7, 8 and the two contractions inside 9
// are 64x128x128-shaped per head and are plain vector code here. a later step MAY route
// 5, 7 and 8 through `gemm_bf16` - "goes through the interface
// where the shape suits DPAS, plain vector code where it does not". **Launch 6,
// the triangular solve, stays vector code**: it is inherently sequential in `i`
// and has no DPAS shape. Any such reroute changes the reduction order and
// therefore the band `tests/prefill/gdn_chunk_test.cc` records, so it is a
// re-measure, not a refactor.
namespace runtime::prefill {
namespace {
// the conv channels and head counts are the descriptor's
// (PrefillScratch::desc()): conv rows 10240 on Qwen3.8 (40 work-groups of 256),
// 16 k-heads, 48 v-heads.
constexpr uint32_t kConvWg = 256;                      // pf_gdn_conv's channels per work-group
constexpr uint32_t kStateColChunks = 4;                // gdn_step.cl's grid.y

// `pf_gdn_conv`'s position range is blocked, and this is the only
// place the block count is decided. The kernel derives its own block WIDTH from
// `get_num_groups(1)` rather than sharing this literal, so the two cannot
// disagree about coverage; what this number buys is the grid. 128 positions per
// block puts C = 2048 at 16 blocks = 640 work-groups = 10,240 threads (5 waves
// of the 2048-slot machine, ~640 KB of loads in flight against the ~295 KB
// Little's law asks for at 590 GB/s) while the three-position halo each block
// re-reads stays at 2.3% of the block's work.
constexpr uint32_t kConvBlock = 128;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::prefill::gdn_chunk: " + what);
}

// probes only: B70_PF_GDN_DUMP=<dir> writes the intra-chunk stages' REAL inputs - the
// l2normed xb [C][conv rows] bf16, g_cum and beta [C][v-heads] fp32 - of the process's gdn_chunk calls
// 0, 9 and 21 as <dir>/gdn<call>_{xb,g,beta}.bin and
// a one-line <dir>/gdn<call>.txt (C, k-heads, v-heads, conv rows). It waits on the host: never in a timed run.
void dump_gdn_inputs(Context& cx, const PrefillScratch& s, uint32_t C) {
  static const char* const dir = std::getenv("B70_PF_GDN_DUMP");
  static std::atomic<uint32_t> calls{0};
  if (dir == nullptr) return;
  const uint32_t call = calls++;
  if (call != 0 && call != 9 && call != 21) return;
  const model::ModelDesc& d = s.desc();
  const size_t nxb = size_t(C) * d.gdn_conv_dim() * 2, ng = size_t(C) * d.gdn_v_heads * 4;
  std::vector<uint8_t> xb(nxb), g(ng), beta(ng);
  cx.wait();
  cx.copy(xb.data(), s.gdn_xb.ptr(), nxb);
  cx.copy(g.data(), s.gdn_g.ptr(), ng);
  cx.copy(beta.data(), s.gdn_beta.ptr(), ng);
  cx.wait();
  const std::string base = std::string(dir) + "/gdn" + std::to_string(call);
  for (const auto& [name, v] : {std::pair<const char*, std::vector<uint8_t>*>{"_xb.bin", &xb},
                                {"_g.bin", &g}, {"_beta.bin", &beta}}) {
    FILE* f = std::fopen((base + name).c_str(), "wb");
    require(f != nullptr && std::fwrite(v->data(), 1, v->size(), f) == v->size(), "B70_PF_GDN_DUMP: write " + base + name);
    std::fclose(f);
  }
  FILE* f = std::fopen((base + ".txt").c_str(), "w");
  require(f != nullptr, "B70_PF_GDN_DUMP: write " + base + ".txt");
  std::print(f, "{:d} {:d} {:d} {:d}\n", C, d.gdn_k_heads, d.gdn_v_heads, d.gdn_conv_dim());
  std::fclose(f);
}

}  // namespace

// The scan entry the walk binds.
static const char* gdn_scan_entry() {
  static const char* const entry = [] {
    // The split scan: S, D and A2 as hi / lo bf16 limbs on the DPAS (pf_gdn_scan.cl entry (3)). It is judged, not
    // bitwise the vector scan: `vn` inside the A2 term is a single BF16 operand. The vector entry (`pf_gdn_scan`) is
    // compiled in the same binary for the tests; the walk does not bind it.
    return "pf_gdn_scan_dpas_split";
  }();
  return entry;
}

// The A2 entry the scan's input is made by. `pf_gdn_scan_dpas_split` reads A2 as
// the packed hi / lo bf16 words `pf_gdn_A2_hilo` writes (runtime/prefill/gdn_a2_pack.h), not as
// `pf_gdn_A2`'s fp32 tile, so the two names move together; qwen4exp's walk binds both through gdn.h.
static const char* gdn_a2_entry() { return "pf_gdn_A2_hilo"; }

// The entry the last scan launch was built with; see gdn.h for why it exists.
// Written by `gdn_chunk` below, read by the gate/determinism/consistency/replay
// tests so a selector run carries its own dispatch evidence. Atomic: two engines
// (b70-serve --parallel replica, one per card) prefill at once on their own threads; every
// writer stores the same entry, so the value read is unchanged.
static std::atomic<const char*> g_scan_launched{nullptr};

// Qwen3.8 on one card (the reference 16 / 48 heads) runs the bundled GDN forms: the conv +
// l2norm as one launch (pf_gdn_front_PL), the scan writing o as bf16 words (pf_gdn_scan_OB) and the sub-group head
// reading them (pf_gated_head_OB), and pf_gdn_wu staging vb / kb as bf16 words (pf_gdn_wy_WB). A tensor-parallel
// card runs the same forms at its 8 / 24 heads, but for its scan (tp_scan_v16).
static bool dense_bundle(const model::ModelDesc& d) { return runtime::prefill_gdn_bundle(d); }
// Qwen3.8's tensor-parallel card (8 / 24 heads): the scan at 16 state columns a work-group (_OB_V16: 192 work-groups a
// chunk, 96 left part of the card idle) on the one-card scan's bf16 o, which the sub-group head reads (_OB) - bitwise
// the plain scan and head.
static bool tp_scan_v16(const model::ModelDesc& d) {
  return d.gdn_k_heads * 2 == kernels::kRefGdnKHeads && d.gdn_v_heads * 2 == kernels::kRefGdnVHeads;
}
// Qwen3.8's one-card walk (16 / 48 heads) and its tp card (8 / 24) bind launches 5-8 as one (pf_gdn_intra) on both
// backends.
static bool intra_one_launch(const model::ModelDesc& d, bool one_card) {
  return dense_bundle(d) && (one_card || tp_scan_v16(d));
}
size_t gdn_chunk_launches(const model::ModelDesc& d, bool one_card) {
  return kGdnChunkLaunches - (dense_bundle(d) ? 1 : 0) - (intra_one_launch(d, one_card) ? 3 : 0);
}
uint32_t gdn_call_rows(const model::ModelDesc& d, bool one_card) {
  return tp_scan_v16(d) ? 1024 : intra_one_launch(d, one_card) ? 256 : PrefillScratchDims::kCMax;
}
size_t gdn_rows_launches(const model::ModelDesc& d, bool one_card, uint32_t C) {
  const uint32_t w = gdn_call_rows(d, one_card);
  return gdn_chunk_launches(d, one_card) * ((C + w - 1) / w);
}
bool ab_on_gemm(const model::ModelDesc& d) { return runtime::prefill_ab_on_gemm(d); }
void make_route_slabs(Context& cx, KernelCache& kc, PrefillScratch& s, const loader::LoadedModel& m, uint32_t first,
                      uint32_t last) {
  const model::ModelDesc& d = *m.desc;
  if (!ab_on_gemm(d)) return;
  for (const model::LayerDesc& L : d.layer_descs()) {
    if (L.index < first || L.index >= last || L.kind != model::LayerKind::GDN) continue;
    const loader::DeviceWeight& ab = loader::prefill_ab(m, L.index);
    tiled_slab(cx, kc, s, ab.mem.ptr(), ab.shape.N, d.hidden);
  }
}
bool qkvz_bf16(const model::ModelDesc& d, uint32_t C) {
  return dense_bundle(d) && C > kPfSmallMaxRows;
}

const char* gdn_scan_entry_name() { return gdn_scan_entry(); }
const char* gdn_scan_launched_entry() { return g_scan_launched.load(); }

// The solve: `pf_gdn_solve`. The register entry (`pf_gdn_solve_register`, bit-identical
// by construction) is compiled in the same binary for gdn_wy_test, unbound.
static const char* gdn_solve_entry() { return "pf_gdn_solve"; }

bool gdn_head_had(const model::ModelDesc& d) { return dense_bundle(d); }

std::string gdn_intra_variant(const std::string& dir, uint32_t k_heads, uint32_t v_heads, bool own) {
  const std::string v = kernels::pf_gdn_intra_variant(k_heads, v_heads);
  return own && std::filesystem::exists(kernels::variant_path(dir, v + "_I8")) ? v + "_I8" : v;
}

void gdn_calls(Context& cx, KernelCache& kc, PrefillScratch& s, std::span<const GdnCall> calls, float* gdn_state,
               uint16_t* conv_ring, const void* small, bool partials_bf16, bool one_card, const float* had_sgn) {
  require(!partials_bf16 || dense_bundle(s.desc()),
          "bf16 qkv||z partials are read by pf_gdn_front: Qwen3.8's heads");
  for (const GdnCall& c : calls) {
    require(c.C > 0, "C must be > 0");
    require(c.C <= s.chunk_cap(),
            "C = " + std::to_string(c.C) + " exceeds the scratch's chunk cap " +
                std::to_string(s.chunk_cap()) + " - the scratch is sized for it");
  }
  const char* const scan_entry = gdn_scan_entry();
  const char* const solve_entry = gdn_solve_entry();

  const model::ModelDesc& d = s.desc();
  const uint32_t heads = d.gdn_v_heads;                 // 48 on Qwen3.8
  const uint32_t k_heads = d.gdn_k_heads;               // 16
  require(d.gdn_conv_dim() % kConvWg == 0, "the conv channels are not whole work-groups");
  const uint32_t conv_groups = d.gdn_conv_dim() / kConvWg;   // 40 on Qwen3.8
  const void* gated_w =
      static_cast<const uint8_t*>(small) + d.small_layout().gdn_off_gated_norm;

  void* p_xb = s.gdn_xb.ptr();
  void* p_seed = s.gdn_seed.ptr();
  void* p_g = s.gdn_g.ptr();
  void* p_beta = s.gdn_beta.ptr();
  void* p_A = s.gdn_A.ptr();
  void* p_A2 = s.gdn_A2.ptr();
  void* p_w = s.gdn_w.ptr();
  void* p_u = s.gdn_u.ptr();
  void* p_o = s.gdn_o.ptr();

  const std::string conv = kernels::pf_gdn_conv_variant(k_heads, heads);
  const bool dense = dense_bundle(d);
  const std::string wy = kernels::pf_gdn_wy_variant(k_heads, heads) + (dense ? "_WB" : "");
  const bool v16 = tp_scan_v16(d);
  const std::string scan = kernels::pf_gdn_scan_variant(k_heads, heads) + (v16 ? "_OB_V16" : dense ? "_OB" : "");
  const auto chunks = [](const GdnCall& c) {
    return (c.C + PrefillScratch::kGdnChunk - 1) / PrefillScratch::kGdnChunk;
  };

  const auto seed = [&](const GdnCall& c) {
    //  1 - lift the ring's three older slots (pos-3..pos-1) into a flat seed.
    cx.launch(kc(conv, "pf_gdn_seed"), conv_groups, 1, 1,
              {PtrArg(conv_ring), PtrArg(p_seed), arg_val(c.pos)});
    profile_wait(cx, Phase::kGdnSeed);
  };
  const auto front = [&](const GdnCall& c) {
    if (dense) {
      //  2-3 - the conv1d + SiLU and the q / k l2norm in one launch (pf_gdn_front.cl),
      //      bitwise the pair below; FB = 32 positions a work-group.
      const std::string front =
          kernels::pf_gdn_front_variant(k_heads, heads) + (!partials_bf16 ? "_PL" : v16 ? "_PL_PB" : "_PB");
      cx.launch(kc(front, "pf_gdn_front"), conv_groups, (c.C + 31) / 32, 1,
                {PtrArg(c.qkvz), PtrArg(p_seed), PtrArg(small), PtrArg(p_xb), PtrArg(conv_ring),
                 arg_val(c.pos), arg_val(c.C)});
      profile_wait(cx, Phase::kGdnConv);
    } else {
      //  2 - the batched conv1d + SiLU over the chunk, and the ring writeback.
      //      Grid.y is A27's position blocking; grid.x and the work-group are
      //      unchanged.
      const uint32_t conv_blocks = (c.C + kConvBlock - 1) / kConvBlock;
      cx.launch(kc(conv, "pf_gdn_conv"), conv_groups, conv_blocks, 1,
                {PtrArg(c.qkvz), PtrArg(p_seed), PtrArg(small), PtrArg(p_xb),
                 PtrArg(conv_ring), arg_val(c.pos), arg_val(c.C)});
      profile_wait(cx, Phase::kGdnConv);
      //  3 - l2norm q and k in place.
      cx.launch(kc(conv, "pf_gdn_l2norm"), 2 * k_heads, c.C, 1, {PtrArg(p_xb), arg_val(c.C)});
      profile_wait(cx, Phase::kGdnL2);
    }
  };
  const auto gate = [&](const GdnCall& c) {
    //  4 - head scalars and the intra-chunk cumulative gate.
    const std::string gate = ab_on_gemm(d)
                                 ? kernels::pf_gdn_gate_gemm_variant(k_heads, heads, kernels::pf_route_slab_pitch(
                                                                                         d.shape(model::LinearId::AB).N))
                                 : conv;
    cx.launch(kc(gate, "pf_gdn_gate"), heads, chunks(c), 1,
              {PtrArg(c.ab), PtrArg(small), PtrArg(p_g), PtrArg(p_beta), arg_val(c.C)});
    profile_wait(cx, Phase::kGdnGate);
  };
  const auto intra = [&](const GdnCall& c) {
    if (intra_one_launch(d, one_card)) {
      //  5-8 - A, T, w / u and A2 in one launch: pf_gdn_intra.cl, one work-group per
      //      (v-head, sub-chunk), the scan's inputs in its layouts. Judged, not bitwise: DPAS dots, a blocked
      //      solve, T as hi / lo limbs (Q1-Q4 bf16 as before). Qwen3.8: the one-card walk
      //      at 16 / 48 heads and the tp card at 8 / 24, on both backends (INTRA_WU2).
      cx.launch(kc(gdn_intra_variant(d, had_sgn != nullptr), "pf_gdn_intra"), heads, chunks(c), 1,
                {PtrArg(p_xb), PtrArg(p_g), PtrArg(p_beta), PtrArg(p_w), PtrArg(p_u), PtrArg(p_A2),
                 arg_val(c.C)});
      profile_wait(cx, Phase::kGdnWu);
    } else {
      //  5 - A = beta_i (k_i . k_j) exp(gc_i - gc_j), i > j. Grid.z is A28's
      //      quadrant split, as step 8's.
      cx.launch(kc(wy, "pf_gdn_A"), heads, chunks(c), 4,
                {PtrArg(p_xb), PtrArg(p_g), PtrArg(p_beta), PtrArg(p_A), arg_val(c.C)});
      profile_wait(cx, Phase::kGdnA);
      //  6 - T = (I + A)^-1, IN PLACE over A. **`(I + A)`, not `(I - A)`**: FLA
      //      negates A at staging (solve_tril.py:82), which `pf_gdn_wy.cl`'s entry
      //      (3) derives at length and `gdn_wy_test`'s case 2 checks as an
      //      identity.
      cx.launch(kc(wy, solve_entry), heads, chunks(c), 1, {PtrArg(p_A), arg_val(c.C)});
      profile_wait(cx, Phase::kGdnSolve);
      //  7 - vb/kb, then u = T vb and w = T kb. Grid.z is the column split: a
      //      work-group owns 64 of the 128 output columns, which is what lets the
      //      operands be staged fp32 in the same SLM budget class.
      cx.launch(kc(wy, "pf_gdn_wu"), heads, chunks(c), 2,
                {PtrArg(p_xb), PtrArg(p_A), PtrArg(p_g), PtrArg(p_beta), PtrArg(p_w), PtrArg(p_u),
                 arg_val(c.C)});
      profile_wait(cx, Phase::kGdnWu);
      //  8 - A2 = (q_i . k_j) exp(gc_i - gc_j), j <= i. NOTE the diagonal.
      //      Grid.z is the quadrant split: a work-group owns a 32 x 32 block of
      //      the 64 x 64 tile, which is what lets both operands be staged fp32 in
      //      32,768 B = four resident work-groups per Xe-core. Written as the
      //      scan's packed hi / lo bf16 words, not as fp32.
      cx.launch(kc(wy, gdn_a2_entry()), heads, chunks(c), 4,
                {PtrArg(p_xb), PtrArg(p_g), PtrArg(p_A2), arg_val(c.C)});
      profile_wait(cx, Phase::kGdnA2);
    }
  };
  const auto scan_state = [&](const GdnCall& c) {
    //  9 - the sequential chunk-to-chunk state scan; the only writer of gdn_state.
    cx.launch(kc(scan, scan_entry), heads, v16 ? 2 * kStateColChunks : kStateColChunks, 1,
              {PtrArg(p_xb), PtrArg(p_w), PtrArg(p_u), PtrArg(p_A2), PtrArg(p_g),
               PtrArg(gdn_state), PtrArg(p_o), arg_val(c.C)});
    g_scan_launched.store(scan_entry);     // the dispatch proof, after the append
    profile_wait(cx, Phase::kGdnScan);
  };
  const auto gated_head = [&](const GdnCall& c) {
    // 10 - the gated head. It belongs to the mixer, not to the caller. Qwen3.8's one-card walk and its tp card run
    //      one sub-group a (position, head), 8 heads a work-group, on the bf16 o the scan wrote (pf_gated_head.cl).
    //      The int8 pass: pf_gated_head_had, a position's heads a work-group, the row rotated and quantised into xq / xs.
    require(!c.xq || (dense && had_sgn && c.xs), "the int8 head is the sub-group form's, with its signs and scales");
    const std::string head = kernels::pf_gated_head_variant(k_heads, heads) + (partials_bf16 ? "_PB" : "_OB");
    if (c.xq)
      cx.launch(kc.get(kernels::fp32_form(head, fp32_operands()), "pf_gated_head_had"), 1, c.C, 1,
                {PtrArg(c.qkvz), PtrArg(p_o), PtrArg(gated_w), PtrArg(had_sgn), PtrArg(c.xq), PtrArg(c.xs)});
    else if (dense)
      cx.launch(kc.get(head, "pf_gated_head_sg"), heads / 8, c.C, 1,
                {PtrArg(c.qkvz), PtrArg(p_o), PtrArg(gated_w), PtrArg(c.y), arg_val(c.C)});
    else
      cx.launch(kc.get(kernels::pf_gated_head_variant(k_heads, heads), "pf_gated_head"), heads, c.C, 1,
                {PtrArg(c.qkvz), PtrArg(p_o), PtrArg(gated_w), PtrArg(c.y), arg_val(c.C)});
    profile_wait(cx, Phase::kGdnHead);
  };

  if (!dense || !intra_one_launch(d, one_card)) {   // the stages of several launches: each after the one before
    for (const GdnCall& c : calls) {
      seed(c);
      front(c);
      gate(c);
      dump_gdn_inputs(cx, s, c.C);
      intra(c);
      scan_state(c);
      gated_head(c);
    }
    return;
  }
  // The next call's seed reads the ring this call's front wrote, and may overwrite the seed rows from then on; its front
  // and gate may overwrite xb, g and beta once this call's scan, their last reader, is done. So those three run beside
  // this call's intra and head, which touch none of what they write. The groups hold launches of one register count
  // only (the scan's may differ): between two counts the card drains, and nothing overlaps.
  if (calls.empty()) return;
  seed(calls[0]);
  cx.group({small}, [&] {
    front(calls[0]);
    gate(calls[0]);
  });
  for (size_t i = 0; i < calls.size(); ++i) {
    const GdnCall* next = i + 1 < calls.size() ? &calls[i + 1] : nullptr;
    dump_gdn_inputs(cx, s, calls[i].C);
    cx.group({}, [&] {
      intra(calls[i]);
      if (next) seed(*next);
    });
    scan_state(calls[i]);
    cx.group({small}, [&] {
      gated_head(calls[i]);
      if (next) {
        front(*next);
        gate(*next);
      }
    });
  }
}

void gdn_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t pos, uint32_t C,
               const void* qkvz_partials, const float* ab_out, float* gdn_state,
               uint16_t* conv_ring, const void* small, uint16_t* y, bool partials_bf16, bool one_card,
               const float* had_sgn, void* xq, float* xs) {
  const GdnCall c{pos, C, qkvz_partials, ab_out, y, xq, xs};
  gdn_calls(cx, kc, s, {&c, 1}, gdn_state, conv_ring, small, partials_bf16, one_card, had_sgn);
}

}  // namespace runtime::prefill
