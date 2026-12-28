// `runtime::prefill::gdn_chunk` - the WY-representation chunked gated delta
// rule, end to end. One synthetic GDN layer, no checkpoint.
//
// 48 layers of a recurrence rounded differently from decode's: TOKENS gate and
// TENSORS diagnose, so cases 1-3 below RECORD a band and fail only on a
// non-finite value or a max relative difference above 2.5e-1 - a loose tripwire
// whose job is to catch a transcription error, not to grade rounding. Cases 4-6
// are hard, bit-exact structural bars.
//
//
//   1. 4096 positions vs the CPU fp32 RECURRENT reference (`gdn_ref::step`
//      4096 times): `gdn_state`, `gdn_o` and `y` max/mean relative difference.
//   2. the same 4096 positions vs **decode's own `gdn_step_M1` +
//      `prep_gated_head_M1` run 4096 times on the DEVICE** - the
//      self-consistency oracle. Printed beside case 1, this is what separates
//      chunked-vs-recurrent rounding from host-vs-device rounding.
//   3. `C = 1` x 4096 vs that same device walk: the degenerate path, where the
//      chunk algebra collapses (A empty, T = I, u = vb, w = kb, A2 one diagonal
//      entry) and only Q1/Q2's two bf16 roundings remain.
//   4. multi-chunk == single-chunk: 2048 in one call vs 2 x 1024 vs 32 x 64 -
//      `gdn_state` and `conv_ring` BIT-IDENTICAL across all three.
//   5. the 64-boundary inside a call: C = 100 vs 64 + 36 - bit-identical.
//   6. determinism: the same call twice from a zeroed state - `gdn_state`,
//      `conv_ring`, `gdn_o` and `y` all bit-identical. No fp atomic exists in
//      any of the ten kernels; this is the standing proof.
//   7. the packed-A2 walk against the fp32-A2 / staged-scan pair, BIT-IDENTICAL.
//   8. the walk on the qkv||z partials as bf16 words (the _PB front and head, a chunk past
//      kPfSmallMaxRows rows) against the walk on fp32 - BIT-IDENTICAL.
//      After every `gdn_chunk` call of several walks (2 x 2048, one call of 100,
//      37 and 1, 200 as 77 + 77 + 46), `pf_gdn_A2`'s fp32 tile is made from the
//      same scratch and packed on the host (runtime/prefill/gdn_a2_pack.h): every
//      packed word equals `pf_gdn_A2_hilo`'s; then `pf_gdn_scan_dpas_split_staged`
//      runs on that fp32 tile from the call's starting state: every `gdn_state`
//      and `gdn_o` word equals the walk's.
//
// **kC is the chunk cap: 2048 by default, so "C = 4096 in
// one call" is not legal there** - `gdn_chunk` throws above the scratch's chunk cap. The
// 4096-position bars are then run as 2 x 2048, which also folds the chunk-boundary carry
// into the headline comparison; case 4's ladder moves to 2048 / 1024 / 64. with
// --chunk-cap 4096 (tests/chunk_cap_arg.h) the scratch holds 4096 rows and the bars run as ONE call.
#include <algorithm>
#include "chunk_cap_arg.h"
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "gdn_ref.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "loader/small_layout.h"
#include "model/model_desc.h"
#include "prefill/pf_harness.h"
#include "prep_ref.h"
#include "runtime/buffers.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gdn_a2_pack.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/kernels.h"

namespace {
using runtime::prefill::arg_val;
using runtime::prefill::PtrArg;
namespace G = gdn_ref;

constexpr uint32_t kPositions = 4096;                 // the plan's bar
uint32_t kC = 2048;   // the chunk cap: 2048, or 4096 under --chunk-cap 4096 (set first in main)
// The a||b row pitch gdn_chunk's pf_gdn_gate reads: the dense GEMM's pf_route_slab_pitch(128) = 256 on Qwen3.8
// (runtime::prefill::ab_on_gemm), where decode's gdn_step and the CPU reference read kAbStride = 128. Set in main.
uint32_t kAbWalk = G::kAbStride;
constexpr uint32_t kStateElems = G::kHeads * G::kDim * G::kDim;   // 48*128*128
constexpr uint32_t kRingElems = G::kRing * G::kConvRows;
constexpr uint32_t kMixerN = G::kHeads * G::kDim;                 // 6144
// The GDN small block: fp32 conv/negA/dt_bias, then the gated norm's 128 bf16
// at loader::kQwen38Small.gdn_off_gated_norm. Held as floats so the offsets are the loader's.
constexpr size_t kSmallFloats = loader::kQwen38Small.gdn_block_bytes / 4;       // 41120

// RMS-floored relative difference: `|got - ref| / max(|ref|, rms)`. The floor is
// what makes "max relative difference" meaningful on a 786,432-element state
// whose smallest entries are ~0; it is the device attn_test.cc uses.
struct Band {
  double max_rel = 0.0, mean_rel = 0.0, rms = 0.0;
  double worst_ref = 0.0, worst_got = 0.0;
  size_t worst = 0, over_1e2 = 0, n = 0;
};

Band band(const std::vector<float>& got, const std::vector<float>& ref) {
  CHECK_EQ(got.size(), ref.size());
  double ss = 0;
  for (float v : ref) ss += double(v) * v;
  Band b;
  b.rms = std::sqrt(ss / double(ref.size()));
  const double floor = b.rms > 0 ? b.rms : 1.0;
  double sum = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    CHECK(std::isfinite(got[i]));
    const double den = std::max(std::fabs(double(ref[i])), floor);
    const double r = std::fabs(double(got[i] - ref[i])) / den;
    sum += r;
    if (r > 1e-2) ++b.over_1e2;
    if (r > b.max_rel) {
      b.max_rel = r;
      b.worst = i;
      b.worst_ref = ref[i];
      b.worst_got = got[i];
    }
  }
  b.mean_rel = sum / double(ref.size());
  b.n = ref.size();
  return b;
}

// The three ring slots a walk ending at `end` leaves LIVE - the only ones the
// next chunk's seed, or a resumed decode step, reads. `pf_gdn_conv` writes
// exactly these and leaves the other 13 holding whatever an earlier chunk put
// there, so comparing the whole ring across two chunkings is comparing dead
// state: at C = 100 one call writes slots 1,2,3 while 64 + 36 also leaves
// 13,14,15 from the first sub-chunk. Nothing reads those, and the state /
// gdn_o equality in the same case is what proves it.
bool live_slots_equal(const std::vector<uint16_t>& a, const std::vector<uint16_t>& b,
                      uint32_t end) {
  for (uint32_t t = 0; t < 3 && t < end; ++t) {
    const size_t off = size_t((end - 1 - t) % G::kRing) * G::kConvRows;
    if (std::memcmp(a.data() + off, b.data() + off, G::kConvRows * 2) != 0) return false;
  }
  return true;
}

std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = G::f32(v[i]);
  return f;
}

void report(const char* what, const Band& b) {
  std::printf("    %-10s max rel %.3e  mean rel %.3e  (rms %.3e; worst at %zu: ref %.6e "
              "got %.6e, |ref|/rms %.3f; %zu of %zu over 1e-2)\n",
              what, b.max_rel, b.mean_rel, b.rms, b.worst, b.worst_ref, b.worst_got,
              b.rms > 0 ? std::fabs(b.worst_ref) / b.rms : 0.0, b.over_1e2, b.n);
  // The tripwire: it fires on a transcription error, never as a grade. The worst of the nine figures is 9.567e-02;
  // with the (I + A) sign of the triangular solve wrong, case 1's state reads 7.953e+02 and its mean 1.372e+00. The
  // bar sits 2.6x above the first and 3200x below the second.
  CHECK(b.max_rel < 2.5e-1);
}

struct Dev {
  l0::Context ctx{0};
  runtime::prefill::Context cx{ctx};
  runtime::prefill::KernelCache kc{ctx};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
};

struct Fixture {
  std::vector<float> qkvz, ab, small;
  std::vector<uint16_t> gated_w;
};

// A gate in the LONG-MEMORY regime the real checkpoint is in
// (negA in [-4,-1], dt_bias = -4 => decay ~ 0.92..0.99), not a degenerate one
// where the state resets every position and every path agrees trivially.
Fixture make_fixture() {
  std::mt19937 rng(0x6d31u);
  std::normal_distribution<float> q(0.0f, 0.5f), a(0.0f, 1.0f), conv(0.0f, 0.5f);
  std::uniform_real_distribution<float> negA(-4.0f, -1.0f);
  std::uniform_real_distribution<float> gw(0.5f, 1.5f);
  Fixture f;
  f.qkvz.resize(size_t(kPositions) * G::kQkvzN);
  for (auto& e : f.qkvz) e = q(rng);
  f.ab.assign(size_t(kPositions) * G::kAbStride, 0.0f);
  for (uint32_t m = 0; m < kPositions; ++m)
    for (uint32_t h = 0; h < 2 * G::kHeads; ++h) f.ab[size_t(m) * G::kAbStride + h] = a(rng);
  f.small.assign(kSmallFloats, 0.0f);
  for (size_t i = 0; i < size_t(G::kConvRows) * G::kConvTaps; ++i) f.small[i] = conv(rng);
  for (uint32_t h = 0; h < G::kHeads; ++h) {
    f.small[G::kNegAOff + h] = negA(rng);
    f.small[G::kDtBiasOff + h] = -4.0f;
  }
  f.gated_w.resize(G::kDim);
  uint16_t* gwp = reinterpret_cast<uint16_t*>(f.small.data()) + loader::kQwen38Small.gdn_off_gated_norm / 2;
  for (uint32_t i = 0; i < G::kDim; ++i) {
    f.gated_w[i] = G::rne(gw(rng));
    gwp[i] = f.gated_w[i];
  }
  return f;
}

// The launches one gdn_chunk call appends: nine on the four intra-chunk launches (Qwen3.8's conv + l2norm run as
// one), six on the one-card walk's one-launch pf_gdn_intra.
size_t walk_launches(const runtime::PrefillScratch& s, bool one_card) {
  return runtime::prefill::gdn_chunk_launches(s.desc(), one_card);
}

// Qwen3.8's walk writes o as the bf16 word the gated head rounds it to (pf_gdn_scan_OB): its words widened, and
// a plain scan's fp32 o rounded the same way for the bitwise comparisons.
std::vector<float> read_walk_o(Dev& d, const runtime::PrefillScratch& s, uint32_t C) {
  std::vector<uint16_t> w(size_t(C) * kMixerN);
  d.imm.copy(w.data(), s.gdn_o.ptr(), w.size() * 2);
  std::vector<float> o(w.size());
  for (size_t e = 0; e < w.size(); ++e) o[e] = common::bf16_to_f32(w[e]);
  return o;
}
std::vector<float> as_bf16(std::vector<float> o) {
  for (float& v : o) v = common::bf16_to_f32(common::f32_to_bf16(v));
  return o;
}

// One `gdn_chunk` walk of `kPositions` positions in chunks of `width`, from a
// zeroed state and ring, as the one-card walk binds it (pf_gdn_intra). Returns state, ring, o and y for the whole
// walk.
struct Walk {
  std::vector<float> state, o;
  std::vector<uint16_t> ring, y;
  size_t launches = 0;
};

Walk run_chunked(Dev& d, runtime::PrefillScratch& s, l0::Mem& d_qkvz,
                 l0::Mem& d_ab, l0::Mem& d_small, l0::Mem& d_state, l0::Mem& d_ring,
                 l0::Mem& d_y, uint32_t positions, uint32_t width, const l0::Mem* qkvz_b16 = nullptr) {
  d.imm.fill(d_state.ptr(), 0u, d_state.size());
  d.imm.fill(d_ring.ptr(), 0u, d_ring.size());
  Walk r;
  r.state.resize(kStateElems);
  r.ring.resize(kRingElems);
  r.o.assign(size_t(positions) * kMixerN, 0.0f);
  r.y.assign(size_t(positions) * kMixerN, 0);
  d.cx.reset_launches();
  for (uint32_t p = 0; p < positions; p += width) {
    const uint32_t C = std::min(width, positions - p);
    // qkvz_b16: the partials as bf16 words (the GEMM's bf16 C), read by the _PB front and head
    const void* qkvz = qkvz_b16 ? static_cast<const void*>(static_cast<const uint16_t*>(qkvz_b16->ptr()) +
                                                           size_t(p) * G::kQkvzN)
                                : static_cast<const void*>(static_cast<const float*>(d_qkvz.ptr()) +
                                                           size_t(p) * G::kQkvzN);
    runtime::prefill::gdn_chunk(
        d.cx, d.kc, s, p, C, qkvz,
        static_cast<const float*>(d_ab.ptr()) + size_t(p) * kAbWalk,
        d_state.as<float>(), d_ring.as<uint16_t>(), d_small.ptr(), d_y.as<uint16_t>(), qkvz_b16 != nullptr, true);
    d.cx.wait();
    // gdn_o and y are per-chunk scratch; harvest before the next call.
    const std::vector<float> o = read_walk_o(d, s, C);
    std::copy(o.begin(), o.end(), r.o.begin() + size_t(p) * kMixerN);
    d.imm.copy(r.y.data() + size_t(p) * kMixerN, d_y.ptr(), size_t(C) * kMixerN * 2);
  }
  r.launches = d.cx.launches();
  d.imm.copy(r.state.data(), d_state.ptr(), d_state.size());
  d.imm.copy(r.ring.data(), d_ring.ptr(), d_ring.size());
  return r;
}

struct ScanOutput {
  std::vector<float> state, o;
};

ScanOutput run_direct_scan(Dev& d, runtime::PrefillScratch& s, l0::Mem& state,
                           uint32_t C, const char* entry) {
  l0::Mem o(d.ctx, l0::MemKind::Device, size_t(C) * kMixerN * sizeof(float));
  d.imm.fill(o.ptr(), 0x7fc00000u, o.size());
  d.cx.launch(d.kc(kernels::pf_gdn_scan_variant(), entry), G::kHeads, 4, 1,
              {PtrArg(s.gdn_xb.ptr()), PtrArg(s.gdn_w.ptr()), PtrArg(s.gdn_u.ptr()),
               PtrArg(s.gdn_A2.ptr()), PtrArg(s.gdn_g.ptr()), PtrArg(state.ptr()), PtrArg(o.ptr()),
               arg_val(C)});
  d.cx.wait();
  ScanOutput out{std::vector<float>(kStateElems), std::vector<float>(size_t(C) * kMixerN)};
  d.imm.copy(out.state.data(), state.ptr(), state.size());
  d.imm.copy(out.o.data(), o.ptr(), o.size());
  return out;
}

// Case 7's walk: `positions` in calls of `width`, each call checked against the earlier pair.
// Returns the number of words compared.
size_t check_vs_staged(Dev& d, runtime::PrefillScratch& s, l0::Mem& d_qkvz, l0::Mem& d_ab,
                       l0::Mem& d_small, l0::Mem& d_state, l0::Mem& d_ring, l0::Mem& d_y,
                       uint32_t positions, uint32_t width) {
  d.imm.fill(d_state.ptr(), 0u, d_state.size());
  d.imm.fill(d_ring.ptr(), 0u, d_ring.size());
  l0::Mem pre(d.ctx, l0::MemKind::Device, d_state.size());
  const uint32_t max_nch = (kC + 63) / 64;
  l0::Mem a2f(d.ctx, l0::MemKind::Device, size_t(max_nch) * G::kHeads * 64 * 64 * 4);
  l0::Mem o2(d.ctx, l0::MemKind::Device, size_t(kC) * kMixerN * 4);
  size_t words = 0;
  for (uint32_t p = 0; p < positions; p += width) {
    const uint32_t C = std::min(width, positions - p), nch = (C + 63) / 64;
    const size_t tiles = size_t(nch) * G::kHeads;
    d.imm.copy(pre.ptr(), d_state.ptr(), d_state.size());
    runtime::prefill::gdn_chunk(
        d.cx, d.kc, s, p, C, static_cast<const float*>(d_qkvz.ptr()) + size_t(p) * G::kQkvzN,
        static_cast<const float*>(d_ab.ptr()) + size_t(p) * kAbWalk, d_state.as<float>(),
        d_ring.as<uint16_t>(), d_small.ptr(), d_y.as<uint16_t>());
    d.cx.wait();
    // The intermediate: pf_gdn_A2's fp32 tile from the call's own xb and gate, packed here.
    d.cx.launch(d.kc(kernels::pf_gdn_wy_variant(), "pf_gdn_A2"), G::kHeads, nch, 4,
                {PtrArg(s.gdn_xb.ptr()), PtrArg(s.gdn_g.ptr()), PtrArg(a2f.ptr()), arg_val(C)});
    d.cx.launch(d.kc(kernels::pf_gdn_scan_variant(), "pf_gdn_scan_dpas_split_staged"),
                G::kHeads, 4, 1,
                {PtrArg(s.gdn_xb.ptr()), PtrArg(s.gdn_w.ptr()), PtrArg(s.gdn_u.ptr()),
                 PtrArg(a2f.ptr()), PtrArg(s.gdn_g.ptr()), PtrArg(pre.ptr()), PtrArg(o2.ptr()),
                 arg_val(C)});
    d.cx.wait();
    std::vector<float> a2(tiles * 64 * 64);
    std::vector<uint32_t> want(tiles * runtime::prefill::kA2HlWords), got(want.size());
    d.imm.copy(a2.data(), a2f.ptr(), a2.size() * 4);
    d.imm.copy(got.data(), s.gdn_A2.ptr(), got.size() * 4);
    runtime::prefill::pack_a2_hilo(a2.data(), tiles, want.data());
    CHECK(std::memcmp(got.data(), want.data(), got.size() * 4) == 0);
    std::vector<float> st_got(kStateElems), st_ref(kStateElems);
    std::vector<float> o_got(size_t(C) * kMixerN), o_ref(o_got.size());
    d.imm.copy(st_got.data(), d_state.ptr(), d_state.size());
    d.imm.copy(st_ref.data(), pre.ptr(), pre.size());
    o_got = read_walk_o(d, s, C);
    d.imm.copy(o_ref.data(), o2.ptr(), o_ref.size() * 4);
    o_ref = as_bf16(o_ref);
    CHECK(std::memcmp(st_got.data(), st_ref.data(), st_got.size() * 4) == 0);
    CHECK(std::memcmp(o_got.data(), o_ref.data(), o_got.size() * 4) == 0);
    for (float v : st_got) CHECK(std::isfinite(v));
    words += got.size() + st_got.size() + o_got.size();
  }
  return words;
}

void check_selected_dispatch(Dev& d, runtime::PrefillScratch& s, l0::Mem& d_qkvz,
                             l0::Mem& d_ab, l0::Mem& d_small, l0::Mem& d_state,
                             l0::Mem& d_ring, l0::Mem& d_y, const char* selected,
                             const char* opposite) {
  // A nonzero state makes S's low chain live.  The normal fixture makes D's
  // residual live; a hard-wired vector dispatch cannot match the split entry.
  // (`s.gdn_A2` holds the packed hi / lo words, which the
  // vector entry reads as fp32 tiles: it differs all the more.)
  constexpr uint32_t C = 64;
  std::vector<float> initial(kStateElems, 1.0f + 0x1p-8f);
  d.imm.copy(d_state.ptr(), initial.data(), d_state.size());
  d.imm.fill(d_ring.ptr(), 0u, d_ring.size());
  l0::Mem expected_state = pf_harness::upload(d.ctx, d.imm, initial);
  l0::Mem opposite_state = pf_harness::upload(d.ctx, d.imm, initial);

  d.cx.reset_launches();
  runtime::prefill::gdn_chunk(d.cx, d.kc, s, 0, C, d_qkvz.as<float>(), d_ab.as<float>(),
                              d_state.as<float>(), d_ring.as<uint16_t>(), d_small.ptr(),
                              d_y.as<uint16_t>());
  d.cx.wait();
  CHECK_EQ(d.cx.launches(), walk_launches(s, false));
  ScanOutput actual{std::vector<float>(kStateElems), read_walk_o(d, s, C)};
  d.imm.copy(actual.state.data(), d_state.ptr(), d_state.size());

  ScanOutput expected = run_direct_scan(d, s, expected_state, C, selected);
  ScanOutput other = run_direct_scan(d, s, opposite_state, C, opposite);
  expected.o = as_bf16(expected.o);
  other.o = as_bf16(other.o);
  CHECK(std::memcmp(actual.state.data(), expected.state.data(), d_state.size()) == 0);
  CHECK(std::memcmp(actual.o.data(), expected.o.data(), actual.o.size() * sizeof(float)) == 0);
  CHECK(std::memcmp(actual.state.data(), other.state.data(), d_state.size()) != 0 ||
        std::memcmp(actual.o.data(), other.o.data(), actual.o.size() * sizeof(float)) != 0);
  std::printf("selector dispatch: gdn_chunk == %s and differs from %s\n", selected, opposite);
}

// Stage S4's dispatch proof. **The scan's trick above cannot be reused here**:
// `pf_gdn_solve` and `pf_gdn_solve_register` are bit-identical by construction,
// so comparing `gdn_state`/`gdn_o` against a direct launch of either entry
// passes whichever one `gdn_chunk` actually ran. The observable that does
// distinguish them is which kernel the cache was made to build, and
// `KernelCache::kernels()` reports exactly that without a test-only resolver
// being exposed from `gdn.cc`.
//
// After a real `gdn_chunk` call the SELECTED entry is in the cache, so asking
// for it again adds nothing; the OPPOSITE entry was never built, so asking for
// it adds exactly one. Hard-wiring the register selector back to `pf_gdn_solve`
// inverts both counts and fails here. The launch count is asserted in the same
// call, so cache observation cannot hide a change to the launch contract.
void check_solve_dispatch(Dev& d, runtime::PrefillScratch& s, l0::Mem& d_qkvz,
                          l0::Mem& d_ab, l0::Mem& d_small, l0::Mem& d_state,
                          l0::Mem& d_ring, l0::Mem& d_y, const char* selected,
                          const char* opposite) {
  constexpr uint32_t C = 64;
  d.imm.fill(d_state.ptr(), 0u, d_state.size());
  d.imm.fill(d_ring.ptr(), 0u, d_ring.size());
  // Nothing may have touched the cache before this call, or "already present"
  // would not mean "this call built it".
  CHECK_EQ(d.kc.kernels(), size_t(0));

  d.cx.reset_launches();
  runtime::prefill::gdn_chunk(d.cx, d.kc, s, 0, C, d_qkvz.as<float>(), d_ab.as<float>(),
                              d_state.as<float>(), d_ring.as<uint16_t>(), d_small.ptr(),
                              d_y.as<uint16_t>());
  d.cx.wait();
  CHECK_EQ(d.cx.launches(), walk_launches(s, false));
  const size_t built = d.kc.kernels();
  CHECK_EQ(built, walk_launches(s, false));

  d.kc.get(kernels::pf_gdn_wy_variant() + "_WB", selected);   // the walk's (pf_gdn_wy_WB)
  CHECK_EQ(d.kc.kernels(), built);            // the call already built it
  d.kc.get(kernels::pf_gdn_wy_variant() + "_WB", opposite);
  CHECK_EQ(d.kc.kernels(), built + 1);        // the call never built it
  std::printf("solve dispatch: gdn_chunk built %s (cache %zu -> %zu) and not %s "
              "(%zu -> %zu); %zu launches\n",
              selected, built, built, opposite, built, built + 1,
              walk_launches(s, false));
}

// `--slices`: the walk as the prompt pass binds it (bf16 qkv||z words past kPfSmallMaxRows rows, a||b at the dense
// GEMM's pitch, pf_gdn_intra) - one card at 16 / 48 heads and a tensor-parallel card at 8 / 24 - over C rows in one call against the same rows in calls of `width` (the qkv||z,
// a||b and y rows and the position offset a call, the scratch reused): each sliced walk's state and y BITWISE the one
// call's, then the time of each as interleaved pairs after a warm-up, the median of 15.
bool slices(Dev& dv) {
  bool ok = true;
  const model::ModelDesc& one = model::qwen38();
  for (const bool one_card : {true, false}) {
    const model::ModelDesc& d = one_card ? one : model::tp_card_desc(one, model::TpCrossing::Slices);
    const uint32_t cap = runtime::PrefillScratchDims::kCMax;
    runtime::PrefillScratch s(dv.ctx, 16384, d, cap);
    const uint32_t V = d.gdn_v_heads, conv = d.gdn_conv_dim(), mix = V * G::kDim;
    const uint32_t qkvz_n = d.shape(model::LinearId::QkvZ).N, ab_n = d.shape(model::LinearId::AB).N;
    const uint32_t ab_pitch = runtime::prefill::ab_on_gemm(d) ? kernels::pf_route_slab_pitch(ab_n) : ab_n;
    const loader::SmallLayout lay = d.small_layout();
    std::mt19937 rng(0x51ce + V);
    std::normal_distribution<float> q(0.0f, 0.5f), a(0.0f, 1.0f), cw(0.0f, 0.5f);
    std::uniform_real_distribution<float> negA(-4.0f, -1.0f), gw(0.5f, 1.5f);
    std::vector<float> qkvz(size_t(cap) * qkvz_n), ab(size_t(cap) * ab_pitch, 0.0f), small(lay.gdn_block_bytes / 4, 0.0f);
    for (float& v : qkvz) v = q(rng);
    std::vector<uint16_t> qkvz16(qkvz.size());
    for (size_t i = 0; i < qkvz.size(); ++i) qkvz16[i] = common::f32_to_bf16(qkvz[i]);
    for (uint32_t m = 0; m < cap; ++m)
      for (uint32_t h = 0; h < 2 * V; ++h) ab[size_t(m) * ab_pitch + h] = a(rng);
    for (size_t i = 0; i < size_t(conv) * G::kConvTaps; ++i) small[lay.gdn_off_conv / 4 + i] = cw(rng);
    for (uint32_t h = 0; h < V; ++h) {
      small[lay.gdn_off_nega / 4 + h] = negA(rng);
      small[lay.gdn_off_dtbias / 4 + h] = -4.0f;
    }
    uint16_t* gwp = reinterpret_cast<uint16_t*>(small.data()) + lay.gdn_off_gated_norm / 2;
    for (uint32_t i = 0; i < G::kDim; ++i) gwp[i] = common::f32_to_bf16(gw(rng));
    l0::Mem dq = pf_harness::upload(dv.ctx, dv.imm, qkvz), dq16 = pf_harness::upload(dv.ctx, dv.imm, qkvz16),
            da = pf_harness::upload(dv.ctx, dv.imm, ab), ds = pf_harness::upload(dv.ctx, dv.imm, small);
    const size_t state_bytes = size_t(V) * G::kDim * G::kDim * 4,
                 ring_bytes = size_t(runtime::PersistentBuffers::kConvRing) * conv * 2;
    l0::Mem st(dv.ctx, l0::MemKind::Device, state_bytes), s0(dv.ctx, l0::MemKind::Device, state_bytes),
        rg(dv.ctx, l0::MemKind::Device, ring_bytes), r0(dv.ctx, l0::MemKind::Device, ring_bytes),
        y(dv.ctx, l0::MemKind::Device, size_t(cap) * mix * 2), stamps(dv.ctx, l0::MemKind::Host, 64);
    dv.imm.fill(s0.ptr(), 0u, state_bytes);
    dv.imm.fill(r0.ptr(), 0u, ring_bytes);
    uint64_t* stamp = stamps.as<uint64_t>();
    const auto walk = [&](uint32_t C, uint32_t width) {
      const bool zb = runtime::prefill::qkvz_bf16(d, C);
      for (uint32_t p = 0; p < C; p += width) {
        const void* z = zb ? static_cast<const void*>(dq16.as<uint16_t>() + size_t(p) * qkvz_n)
                           : static_cast<const void*>(dq.as<float>() + size_t(p) * qkvz_n);
        runtime::prefill::gdn_chunk(dv.cx, dv.kc, s, p, std::min(width, C - p), z,
                                    da.as<float>() + size_t(p) * ab_pitch, st.as<float>(), rg.as<uint16_t>(), ds.ptr(),
                                    y.as<uint16_t>() + size_t(p) * mix, zb, one_card);
      }
    };
    const auto timed = [&](uint32_t C, uint32_t width) {
      dv.cx.copy(st.ptr(), s0.ptr(), state_bytes);
      dv.cx.copy(rg.ptr(), r0.ptr(), ring_bytes);
      dv.cx.timestamp(stamp);
      walk(C, width);
      dv.cx.timestamp(stamp + 1);
      dv.cx.wait();
      return dv.cx.timestamp_ms(stamp[0], stamp[1]);
    };
    const auto result = [&](uint32_t C, uint32_t width) {
      timed(C, width);
      std::vector<float> sv(state_bytes / 4);
      std::vector<uint16_t> yv(size_t(C) * mix);
      dv.imm.copy(sv.data(), st.ptr(), state_bytes);
      dv.imm.copy(yv.data(), y.ptr(), yv.size() * 2);
      return std::pair{sv, yv};
    };
    for (uint32_t C : {2048u, 4096u}) {
      const auto ref = result(C, C);
      for (uint32_t width : {256u, 512u, 1024u, 2048u}) {
        if (width >= C) continue;
        const bool bit = result(C, width) == ref;
        ok = ok && bit;
        for (int r = 0; r < 3; ++r) { timed(C, C); timed(C, width); }
        std::vector<double> to, ts;
        for (int r = 0; r < 15; ++r) {
          if (r % 2) { ts.push_back(timed(C, width)); to.push_back(timed(C, C)); }
          else { to.push_back(timed(C, C)); ts.push_back(timed(C, width)); }
        }
        std::sort(to.begin(), to.end());
        std::sort(ts.begin(), ts.end());
        std::printf("  slices Qwen3.8 %-8s %u / %u heads C %u: one %.4f ms, %4u-row %.4f ms (x%.3f) %s\n",
                    one_card ? "one card" : "tp card", d.gdn_k_heads, V, C, to[7], width, ts[7], ts[7] / to[7],
                    bit ? "bitwise" : "DIFFER");
      }
    }
  }
  return ok;
}

}  // namespace

int main(int argc, char** argv) {
  kC = b70test::take_chunk_cap_arg(argc, argv);   // --chunk-cap 4096 (the test seam)
  Dev d;
  std::printf("device: %s\n", d.ctx.name().c_str());
  if (argc == 2 && std::string(argv[1]) == "--slices") {
    const bool ok = slices(d);
    std::printf("gdn_chunk_test --slices %s\n", ok ? "OK" : "FAIL");
    return ok ? 0 : 1;
  }
  const Fixture f = make_fixture();

  runtime::PrefillScratch s(d.ctx, 16384, model::qwen38(), kC);
  if (runtime::prefill::ab_on_gemm(s.desc()))
    kAbWalk = kernels::pf_route_slab_pitch(s.desc().shape(model::LinearId::AB).N);
  // The walks read the same a||b rows at gdn_chunk's pitch (d_ab); decode's oracle at kAbStride (d_ab_step).
  std::vector<float> ab_walk(size_t(kPositions) * kAbWalk, 0.0f);
  for (uint32_t m = 0; m < kPositions; ++m)
    std::copy_n(f.ab.data() + size_t(m) * G::kAbStride, G::kAbStride, ab_walk.data() + size_t(m) * kAbWalk);
  l0::Mem d_qkvz = pf_harness::upload(d.ctx, d.imm, f.qkvz);
  l0::Mem d_ab = pf_harness::upload(d.ctx, d.imm, ab_walk);
  l0::Mem d_ab_step = pf_harness::upload(d.ctx, d.imm, f.ab);
  l0::Mem d_small = pf_harness::upload(d.ctx, d.imm, f.small);
  l0::Mem d_state(d.ctx, l0::MemKind::Device, size_t(kStateElems) * 4);
  l0::Mem d_ring(d.ctx, l0::MemKind::Device, size_t(kRingElems) * 2);
  l0::Mem d_y(d.ctx, l0::MemKind::Device, size_t(kC) * kMixerN * 2);

  // The walk's entries:
  // the split scan, and the vector solve.
  if (argc == 2 && std::string(argv[1]) == "--dispatch-split") {
    check_selected_dispatch(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y,
                            "pf_gdn_scan_dpas_split", "pf_gdn_scan");
    return 0;
  }
  if (argc == 2 && std::string(argv[1]) == "--dispatch-solve-vector") {
    check_solve_dispatch(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, "pf_gdn_solve",
                         "pf_gdn_solve_register");
    return 0;
  }
  CHECK_EQ(argc, 1);

  // --- the chunked walk: 4096 positions as 2 x 2048 -------------------------
  const Walk got = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y,
                               kPositions, kC);
  // The band below is graded against a selector-dependent kernel, so the run
  // says which one it launched.
  CHECK(runtime::prefill::gdn_scan_launched_entry() != nullptr);
  std::printf("scan entry: LAUNCHED %s\n", runtime::prefill::gdn_scan_launched_entry());
  // 2 x 2048 at the default cap, ONE call at cap 4096.
  const uint32_t n_calls = (kPositions + kC - 1) / kC;
  CHECK_EQ(got.launches, n_calls * walk_launches(s, true));
  std::printf("launches: %zu for %u chunk(s) of %u (%zu per gdn_chunk, the head included)\n",
              got.launches, n_calls, kC, walk_launches(s, true));

  // --- 1. vs the CPU fp32 recurrent reference -------------------------------
  {
    std::vector<float> state(kStateElems, 0.0f), o(size_t(kPositions) * kMixerN);
    std::vector<uint16_t> ring(kRingElems, 0), y(size_t(kPositions) * kMixerN);
    for (uint32_t p = 0; p < kPositions; ++p)
      G::step(p, 1, 1, f.qkvz.data() + size_t(p) * G::kQkvzN,
              f.ab.data() + size_t(p) * G::kAbStride, f.small.data(), ring.data(),
              state.data(), o.data() + size_t(p) * kMixerN);
    prep_ref::gated_head(f.qkvz.data(), o.data(), f.gated_w.data(), y.data(), kPositions);
    std::puts("case 1: 4096 positions, chunked (2 x 2048) vs the CPU fp32 RECURRENT reference");
    report("gdn_state", band(got.state, state));
    report("gdn_o", band(got.o, o));
    report("y", band(widen(got.y), widen(y)));
    // The ring is the conv's input sequence, which the chunked form reproduces
    // exactly: bit-exact on the three live slots.
    for (uint32_t t = 0; t < 3; ++t) {
      const size_t off = size_t((kPositions - 1 - t) % G::kRing) * G::kConvRows;
      CHECK(std::memcmp(got.ring.data() + off, ring.data() + off, G::kConvRows * 2) == 0);
    }
    std::puts("    conv_ring live slots bit-exact");
  }

  // --- the device oracle: decode's own gdn_step, 4096 times ------------------
  std::vector<float> dev_state(kStateElems), dev_o(size_t(kPositions) * kMixerN);
  std::vector<uint16_t> dev_y(size_t(kPositions) * kMixerN);
  {
    l0::Mem ctrl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
    l0::Mem st(d.ctx, l0::MemKind::Device, size_t(kStateElems) * 4);
    l0::Mem rg(d.ctx, l0::MemKind::Device, size_t(kRingElems) * 2);
    l0::Mem o1(d.ctx, l0::MemKind::Device, size_t(kMixerN) * 4);
    l0::Mem y1(d.ctx, l0::MemKind::Device, size_t(kMixerN) * 2);
    d.imm.fill(st.ptr(), 0u, st.size());
    d.imm.fill(rg.ptr(), 0u, rg.size());
    runtime::Control* c = ctrl.as<runtime::Control>();
    *c = runtime::Control{};
    c->n_active = 1;

    l0::Module m_gdn(d.ctx, kernels::path(kernels::gdn_step_variant(1)));
    l0::Kernel k_gdn = m_gdn.kernel("gdn_step");
    l0::Module m_gh(d.ctx, kernels::path(kernels::prep_gated_head_variant(1)));
    l0::Kernel k_gh = m_gh.kernel("prep_gated_head");
    const void* gated_w_dev =
        static_cast<const uint8_t*>(d_small.ptr()) + loader::kQwen38Small.gdn_off_gated_norm;

    for (uint32_t p = 0; p < kPositions; ++p) {
      c->pos = p;
      const void* qrow = static_cast<const float*>(d_qkvz.ptr()) + size_t(p) * G::kQkvzN;
      const void* arow = static_cast<const float*>(d_ab_step.ptr()) + size_t(p) * G::kAbStride;
      d.cx.launch(k_gdn, G::kHeads, G::kChunks, 1,
                  {PtrArg(ctrl.ptr()), PtrArg(qrow), PtrArg(arow), PtrArg(d_small.ptr()),
                   PtrArg(rg.ptr()), PtrArg(st.ptr()), PtrArg(o1.ptr())});
      d.cx.launch(k_gh, G::kHeads, 1, 1,
                  {PtrArg(qrow), PtrArg(o1.ptr()), PtrArg(gated_w_dev), PtrArg(y1.ptr())});
      d.cx.wait();
      d.imm.copy(dev_o.data() + size_t(p) * kMixerN, o1.ptr(), size_t(kMixerN) * 4);
      d.imm.copy(dev_y.data() + size_t(p) * kMixerN, y1.ptr(), size_t(kMixerN) * 2);
    }
    d.imm.copy(dev_state.data(), st.ptr(), st.size());
  }

  // --- 2. vs that oracle -----------------------------------------------------
  std::puts("case 2: the same 4096, chunked (2 x 2048) vs DEVICE gdn_step x 4096 "
            "(the self-consistency oracle)");
  report("gdn_state", band(got.state, dev_state));
  report("gdn_o", band(got.o, dev_o));
  report("y", band(widen(got.y), widen(dev_y)));

  // --- 3. C = 1 collapses to the recurrence ---------------------------------
  {
    const Walk one =
        run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, kPositions, 1);
    CHECK_EQ(one.launches, size_t(kPositions) * walk_launches(s, true));
    std::puts("case 3: C = 1 x 4096 vs DEVICE gdn_step x 4096 (the degenerate path)");
    report("gdn_state", band(one.state, dev_state));
    report("gdn_o", band(one.o, dev_o));
    for (uint32_t t = 0; t < 3; ++t) {
      const size_t off = size_t((kPositions - 1 - t) % G::kRing) * G::kConvRows;
      CHECK(std::memcmp(one.ring.data() + off, got.ring.data() + off, G::kConvRows * 2) == 0);
    }
    std::puts("    conv_ring live slots bit-exact vs the 2 x 2048 walk");
  }

  // --- 4. multi-chunk == single-chunk ---------------------------------------
  {
    const Walk a = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, kC, kC);
    const Walk b = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, kC, 1024);
    const Walk c = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, kC, 64);
    CHECK(std::memcmp(a.state.data(), b.state.data(), a.state.size() * 4) == 0);
    CHECK(std::memcmp(a.state.data(), c.state.data(), a.state.size() * 4) == 0);
    CHECK(live_slots_equal(a.ring, b.ring, kC));
    CHECK(live_slots_equal(a.ring, c.ring, kC));
    CHECK(std::memcmp(a.o.data(), b.o.data(), a.o.size() * 4) == 0);
    CHECK(std::memcmp(a.o.data(), c.o.data(), a.o.size() * 4) == 0);
    CHECK(std::memcmp(a.y.data(), b.y.data(), a.y.size() * 2) == 0);
    CHECK(std::memcmp(a.y.data(), c.y.data(), a.y.size() * 2) == 0);
    std::printf("case 4: 2048 in one call == 2 x 1024 == 32 x 64, bit-identical "
                "(state, ring, gdn_o, y); launches %zu / %zu / %zu\n",
                a.launches, b.launches, c.launches);
  }

  // --- 5. the 64-boundary inside a call -------------------------------------
  {
    const Walk a = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, 100, 100);
    const Walk b = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, 100, 64);
    CHECK(std::memcmp(a.state.data(), b.state.data(), a.state.size() * 4) == 0);
    CHECK(live_slots_equal(a.ring, b.ring, 100));
    CHECK(std::memcmp(a.o.data(), b.o.data(), a.o.size() * 4) == 0);
    std::puts("case 5: C = 100 in one call == 64 + 36, bit-identical (state, ring, gdn_o)");
  }

  // --- 6. determinism --------------------------------------------------------
  {
    const Walk again = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y,
                                   kPositions, kC);
    CHECK(std::memcmp(again.state.data(), got.state.data(), got.state.size() * 4) == 0);
    CHECK(std::memcmp(again.ring.data(), got.ring.data(), got.ring.size() * 2) == 0);
    // Determinism compares the WHOLE ring: the two runs are the same chunking
    // from the same zeroed state, so even the dead slots must agree bit for bit.
    CHECK(std::memcmp(again.o.data(), got.o.data(), got.o.size() * 4) == 0);
    CHECK(std::memcmp(again.y.data(), got.y.data(), got.y.size() * 2) == 0);
    std::puts("case 6: the 2 x 2048 walk twice from a zeroed state - gdn_state, conv_ring, "
              "gdn_o and y all bit-identical");
  }

  // --- 7. the earlier A2 / scan pair, bitwise ---------------------------------
  {
    struct Shape { uint32_t positions, width; };
    const Shape shapes[] = {{kPositions, kC}, {100, 100}, {37, 37}, {1, 1}, {200, 77}};
    size_t words = 0;
    for (const Shape& sh : shapes)
      words += check_vs_staged(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, sh.positions,
                               sh.width);
    std::printf("case 7: pf_gdn_A2_hilo + pf_gdn_scan_dpas_split == pf_gdn_A2 (packed on the host) "
                "+ pf_gdn_scan_dpas_split_staged, bit-identical (packed A2, gdn_state, gdn_o; "
                "%zu words over 5 walks)\n", words);
  }

  // --- 8. the qkv||z partials as bf16 words (a chunk past kPfSmallMaxRows) ------
  {
    std::vector<uint16_t> b16(f.qkvz.size());
    for (size_t i = 0; i < b16.size(); ++i) b16[i] = common::f32_to_bf16(f.qkvz[i]);
    l0::Mem d_qkvz_b16 = pf_harness::upload(d.ctx, d.imm, b16);
    CHECK(runtime::prefill::qkvz_bf16(s.desc(), kC));
    const Walk a = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, kC, kC);
    const Walk b = run_chunked(d, s, d_qkvz, d_ab, d_small, d_state, d_ring, d_y, kC, kC, &d_qkvz_b16);
    CHECK(std::memcmp(a.state.data(), b.state.data(), a.state.size() * 4) == 0);
    CHECK(std::memcmp(a.ring.data(), b.ring.data(), a.ring.size() * 2) == 0);
    CHECK(std::memcmp(a.o.data(), b.o.data(), a.o.size() * 4) == 0);
    CHECK(std::memcmp(a.y.data(), b.y.data(), a.y.size() * 2) == 0);
    std::printf("case 8: %u positions on bf16 qkv||z partials (_PB front and head) == on fp32, bit-identical "
                "(state, ring, gdn_o, y)\n", kC);
  }

  // --- the guard rails -------------------------------------------------------
  {
    bool threw = false;
    try {
      runtime::prefill::gdn_chunk(d.cx, d.kc, s, 0, kC + 1, d_qkvz.as<float>(),
                                  d_ab.as<float>(), d_state.as<float>(),
                                  d_ring.as<uint16_t>(), d_small.ptr(), d_y.as<uint16_t>());
    } catch (const std::exception& e) {
      threw = true;
      std::printf("expected throw: %s\n", e.what());
    }
    CHECK(threw);
  }

  std::puts("gdn_chunk_test OK");
  return 0;
}
