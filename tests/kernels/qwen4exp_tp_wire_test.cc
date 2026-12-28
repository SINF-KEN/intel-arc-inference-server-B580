// Qwen3.8-Flash-Next tp decode's out_proj / o_proj crossing with the send folded into the gemv
// (gemv_M<M>_K3072_N2560_S4_L0_TP + tp_cross_..._S4_..._sum_W64) is BITWISE the unfused path (the plain gemv, tp_send,
// tp_cross_..._sum) on one card: two "cards" A (rank 0) and B (rank 1) on the same device, each its own random int4
// weights and rows, each sending into the other's landing buffer (the fake peer). Per side, after each of two replays
// (call 1 slot 1, call 2 slot 0): the buffer [4][M][2560] byte-identical fused against unfused (slice 0 the sum, slices
// 1..3 the gemv's own partials - TP_SUM 1 writes slice 0 only, the combine _S1 reads only it), A's sum (slice 0)
// byte-identical to B's (card 0's part first on both), the landing's data words
// identical, the state words clear and every fused counter at the call number (rows M .. 7 kept level). The fused
// landing is sized by the host's tp::Layout at kTpOutFoldG, as Qwen4ExpTpEngine sizes it.
// At S4 a card (S8 on one card) the sum is judged against the S2 split's - the S2 plain gemv's slices
// summed on the host in tp_sum's order (card 0's two, then card 1's two) - both against
// the fp64 sum of the two cards' products, held to gemv_test's tolerance.
// `--bench` (M 1): the fused step (both sides' send-folded gemv and wired tp_sum) at S2 against S4, and one card's
// out_proj gemv at S4 (Kolibri's build, when present) against S8, interleaved pairs after a warm-up pair.
// Arguments: the M values to run (1 always built; 2..4 with B70_MTP). Needs a B70, no checkpoint; exit 77 without one.
// `--wide <ref dir> [q4m|flash-next]` (two cards): the wide lists' send-folded out_proj + tp_sum _W32 against another
// build's kernels - wide() below.
// `--wide-tail [q4m|flash-next]` (two cards): tp_sum with the next combine and norm (_W32_HCT) bitwise tp_sum _W32 +
// q4_hc_combine_norm _S1 - wide_tail() below.
// `--stress <seconds>` (two cards): the fused crossing between the cards as the tp verify lists run it - a list a card
// of 64 send-folded gemv + wired tp_sum pairs, M cycling through the built 1..4 (a send work-group stamps M rows),
// replayed on both cards beside 32 MiB copies on each, until `seconds` pass. Each failed list is printed with its
// state words and its chunk's row, and both sides reset. Exit 1 on any failed list (a stamp line that reached the
// reader after its flag: the rows a work-group's other sub-groups stamped); exit 77 with one card.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <memory>
#include <random>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/int4.h"
#include "kernels/gemv_harness.h"   // tests/kernels: run_gemv, time_list
#include "kernels/gemv_ref.h"       // tests/kernels: random_bf16
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/control.h"
#include "runtime/tp_protocol.h"

namespace {
namespace qk = kernels::qwen4exp;
namespace tp = runtime::tp;
constexpr uint32_t kK = 3072, kN = qk::kHidden, kS = qk::kTpOutS, kSpin = 1u << 22;

int failures = 0;
void report(const std::string& what, bool ok) {
  std::printf("  %s%s\n", ok ? "" : "FAIL ", what.c_str());
  if (!ok) ++failures;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, v.size() * sizeof(T));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
    l0::Mem m(ctx, kind, bytes, 4096);
    imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  std::vector<uint32_t> read(const l0::Mem& m) {
    std::vector<uint32_t> v(m.size() / 4);
    imm.copy(v.data(), m.ptr(), m.size());
    return v;
  }
};

// One side's (card's) buffers for one path: its partials (summed in place), the landing the PEER writes, the send's
// and the sum's counters, the state words.
struct Side {
  l0::Mem part, land, sctr, fctr, state;
  Side(Dev& d, uint32_t M, const tp::Layout& L)
      : part(d.zeros(size_t(kS) * M * kN * 4)),
        land(d.zeros(L.total_bytes())),
        sctr(d.zeros(L.counter_bytes())),
        fctr(d.zeros(L.counter_bytes())),
        state(d.zeros(tp::kStateWords * 4, l0::MemKind::Shared)) {}
};

struct Weights {
  l0::Mem w, sc, x;
};

void set_gemv(l0::Kernel& k, const Weights& W, const Side& me) {
  k.group_size(64);
  k.arg_ptr(0, W.w.ptr());
  k.arg_ptr(1, W.sc.ptr());
  k.arg_ptr(2, W.x.ptr());
  k.arg_ptr(3, me.part.ptr());
}
void set_sum(l0::Kernel& k, const Side& me) {
  k.group_size(qk::kTpWg);
  k.arg_ptr(0, me.part.ptr());
  k.arg_ptr(1, me.land.ptr());
  k.arg_ptr(2, me.part.ptr());
  k.arg_ptr(3, me.fctr.ptr());
  k.arg_ptr(4, me.state.ptr());
  k.arg<uint32_t>(5, kSpin);
}

// the S4 split's sum (`sum`, slice 0 of A's buffer as bits) and the S2 split's against the fp64 sum.
void judge_split(Dev& d, uint32_t M, const std::vector<Weights>& W, const std::vector<common::Int4Gptq>& G,
                 const std::vector<std::vector<uint16_t>>& X, const std::vector<uint32_t>& sum) {
  constexpr uint32_t kOldS = 2;
  l0::Module om(d.ctx, kernels::path(kernels::gemv_variant(M, kK, kN, kOldS, 0)));
  l0::Kernel ok(om, "gemv");
  std::vector<float> slices[2];
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Mem out = d.zeros(size_t(kOldS) * M * kN * 4);
    ok.group_size(64);
    ok.arg_ptr(0, W[r].w.ptr());
    ok.arg_ptr(1, W[r].sc.ptr());
    ok.arg_ptr(2, W[r].x.ptr());
    ok.arg_ptr(3, out.ptr());
    l0::CmdList list = l0::CmdList::regular(d.ctx);
    list.launch(ok, kN / 64, kOldS);
    list.close();
    d.q.execute(list, &d.f);
    d.f.wait();
    slices[r].resize(size_t(kOldS) * M * kN);
    d.imm.copy(slices[r].data(), out.ptr(), slices[r].size() * 4);
  }
  double err_new = 0, err_old = 0, mx = 0;
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t n = 0; n < kN; ++n) {
      double ref = 0;
      for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t k = 0; k < kK; ++k)
          ref += double(common::bf16_to_f32(X[r][size_t(m) * kK + k])) * double(G[r].at(k, n));
      float old = 0.f;   // tp_sum's chain over the S2 slices: card 0's, then card 1's
      for (uint32_t r = 0; r < 2; ++r)
        for (uint32_t s = 0; s < kOldS; ++s) old += slices[r][(size_t(s) * M + m) * kN + n];
      float now;
      std::memcpy(&now, &sum[size_t(m) * kN + n], 4);
      err_new = std::max(err_new, std::fabs(double(now) - ref));
      err_old = std::max(err_old, std::fabs(double(old) - ref));
      mx = std::max(mx, std::fabs(ref));
    }
  const double tol = 1e-4 * mx + 1e-5;   // gemv_test's
  char buf[160];
  std::snprintf(buf, sizeof buf, "the S%u split's sum vs fp64: max abs err %.3g (the S2 split's %.3g, tol %.3g)", kS,
                err_new, err_old, tol);
  report(buf, err_new <= tol && err_old <= tol);
}

void run_m(Dev& d, uint32_t M) {
  std::printf("M %u\n", M);
  std::vector<Weights> W;
  W.reserve(2);
  std::vector<common::Int4Gptq> G;
  std::vector<std::vector<uint16_t>> X;
  for (uint32_t r = 0; r < 2; ++r) {
    G.push_back(common::Int4Gptq::random(kK, kN, 100 * M + r));
    std::vector<uint16_t> x(size_t(M) * kK);
    std::mt19937 rng(200 * M + r);
    std::uniform_real_distribution<float> xd(-1.f, 1.f);
    for (auto& v : x) v = common::f32_to_bf16(xd(rng));
    X.push_back(x);
    W.push_back(Weights{d.up(G[r].qweight), d.up(G[r].scales), d.up(x)});
  }
  const tp::Layout lc{kN, kS, tp::kFoldG}, lf{kN, kS, qk::kTpOutFoldG};
  Side c[2] = {Side(d, M, lc), Side(d, M, lc)}, f[2] = {Side(d, M, lf), Side(d, M, lf)};

  l0::Module gm(d.ctx, kernels::path(kernels::gemv_variant(M, kK, kN, kS, 0)));
  l0::Module gtm(d.ctx, kernels::path(qk::tp_out_gemv_variant(M, kK)));
  std::vector<std::unique_ptr<l0::Module>> sm, swm;
  for (uint32_t r = 0; r < 2; ++r) {
    sm.push_back(std::make_unique<l0::Module>(d.ctx, kernels::path(qk::tp_sum_variant(r, M))));
    swm.push_back(std::make_unique<l0::Module>(d.ctx, kernels::path(qk::tp_sum_variant(r, M, true))));
  }
  std::vector<std::unique_ptr<l0::Kernel>> ks;
  const auto mk = [&](l0::Module& m, const char* e) -> l0::Kernel& {
    ks.push_back(std::make_unique<l0::Kernel>(m, e));
    return *ks.back();
  };
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  // unfused: gemv, tp_send into the peer's landing (both sides), then each side's tp_sum
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Kernel& g = mk(gm, "gemv");
    set_gemv(g, W[r], c[r]);
    list.launch(g, kN / 64, kS);
    l0::Kernel& s = mk(*sm[r], "tp_send");
    s.group_size(qk::kTpWg);
    s.arg_ptr(0, c[r].part.ptr());
    s.arg_ptr(1, c[1 - r].land.ptr());
    s.arg_ptr(2, c[r].sctr.ptr());
    s.arg_ptr(3, c[r].part.ptr());
    list.launch(s, qk::kTpFoldG, M);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Kernel& s = mk(*sm[r], "tp_sum");
    set_sum(s, c[r]);
    list.launch(s, qk::kTpFoldG, M);
  }
  // fused: the send-folded gemv (both sides), then each side's wired tp_sum
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Kernel& g = mk(gtm, "gemv");
    set_gemv(g, W[r], f[r]);
    g.arg_ptr(4, f[1 - r].land.ptr());
    g.arg_ptr(5, f[r].sctr.ptr());
    list.launch(g, kN / 64, kS);
  }
  for (uint32_t r = 0; r < 2; ++r) {
    l0::Kernel& s = mk(*swm[r], "tp_sum");
    set_sum(s, f[r]);
    list.launch(s, qk::kTpFoldG, M);
  }
  list.close();

  for (uint32_t call = 1; call <= 2; ++call) {
    d.q.execute(list, &d.f);
    d.f.wait();
    const std::string at = "call " + std::to_string(call) + ": ";
    const uint32_t slot = call & 1u;
    std::vector<uint32_t> pc[2], pf[2];
    for (uint32_t r = 0; r < 2; ++r) {
      pc[r] = d.read(c[r].part);
      pf[r] = d.read(f[r].part);
      const std::vector<uint32_t> lcw = d.read(c[r].land), lfw = d.read(f[r].land);
      const size_t dw = size_t(kS) * M * kN;   // the call's [S][M][N] in the slot
      const bool land_same = std::equal(lcw.begin() + lc.data(slot), lcw.begin() + lc.data(slot) + dw,
                                        lfw.begin() + lf.data(slot));
      const std::string side = std::string(r ? "B (rank 1)" : "A (rank 0)");
      const bool written = std::any_of(pf[r].begin(), pf[r].begin() + size_t(M) * kN, [](uint32_t v) { return v != 0; });
      report(at + side + ": sum bitwise the unfused path", pc[r] == pf[r] && written);
      report(at + side + ": landing data words bitwise", land_same);
      const std::vector<uint32_t> stc = d.read(c[r].state), stf = d.read(f[r].state);
      report(at + side + ": no wait failed",
             std::all_of(stc.begin(), stc.end(), [](uint32_t v) { return v == 0; }) &&
                 std::all_of(stf.begin(), stf.end(), [](uint32_t v) { return v == 0; }));
      const std::vector<uint32_t> sc = d.read(f[r].sctr), fc = d.read(f[r].fctr);
      report(at + side + ": every fused counter (" + std::to_string(lf.chunks()) + ") at the call",
             std::all_of(sc.begin(), sc.end(), [&](uint32_t v) { return v == call; }) &&
                 std::all_of(fc.begin(), fc.end(), [&](uint32_t v) { return v == call; }));
    }
    const size_t row = size_t(M) * kN;   // slice 0: the sum
    report(at + "A's sum bitwise B's", std::equal(pf[0].begin(), pf[0].begin() + row, pf[1].begin()));
    if (call == 2) judge_split(d, M, W, G, X, pf[0]);
  }
}
// --bench: microseconds a fused out_proj step (both sides' gemv _TP, then both wired tp_sum) at split S, M 1, over enough
// weight copies a side that a cycle misses the 24 MB L2 (gemv_harness's rule).
double fused_us(Dev& d, uint32_t S, const std::vector<Weights>& W) {
  const tp::Layout lf{kN, S, kN / 64 * S};
  const uint32_t nb = uint32_t(W.size() / 2), steps = 40;
  std::vector<std::unique_ptr<Side>> f;   // its partials sized at kS slices: room for S <= kS
  for (uint32_t r = 0; r < 2; ++r) f.push_back(std::make_unique<Side>(d, 1, lf));
  l0::Module gtm(d.ctx, kernels::path(kernels::gemv_variant(1, kK, kN, S, 0) + "_TP"));
  const std::string sum = "tp_cross_M1_K" + std::to_string(kN) + "_G" + std::to_string(qk::kTpFoldG) + "_S" +
                          std::to_string(S) + "_X_R";
  l0::Module s0(d.ctx, kernels::path(sum + "0_sum_W64")), s1(d.ctx, kernels::path(sum + "1_sum_W64"));
  l0::Kernel g(gtm, "gemv"), t0(s0, "tp_sum"), t1(s1, "tp_sum");
  l0::Kernel* t[2] = {&t0, &t1};
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  for (uint32_t i = 0; i < steps; ++i) {
    for (uint32_t r = 0; r < 2; ++r) {
      set_gemv(g, W[(i % nb) * 2 + r], *f[r]);
      g.arg_ptr(4, f[1 - r]->land.ptr());
      g.arg_ptr(5, f[r]->sctr.ptr());
      list.launch(g, kN / 64, S);
    }
    for (uint32_t r = 0; r < 2; ++r) {
      set_sum(*t[r], *f[r]);
      list.launch(*t[r], qk::kTpFoldG, 1);
    }
  }
  list.close();
  const double us = time_list(d.q, d.f, list, int(steps));
  for (uint32_t r = 0; r < 2; ++r) {
    const std::vector<uint32_t> st = d.read(f[r]->state);
    report("bench S" + std::to_string(S) + ": no wait failed", std::all_of(st.begin(), st.end(), [](uint32_t v) { return v == 0; }));
  }
  return us;
}

void bench(Dev& d) {
  std::printf("bench (M 1, interleaved pairs after a warm-up pair)\n");
  const uint32_t nb = (72u << 20) / (2 * kK / 8 * kN * 4) + 1;
  std::vector<Weights> W;
  W.reserve(2 * nb);
  for (uint32_t i = 0; i < 2 * nb; ++i) {
    const common::Int4Gptq g = common::Int4Gptq::random(kK, kN, 300 + i);
    W.push_back(Weights{d.up(g.qweight), d.up(g.scales), d.up(random_bf16(kK, 400 + i))});
  }
  double a = 0, b = 0;
  for (int pass = 0; pass < 3; ++pass) {
    const double o = fused_us(d, 2, W), n = fused_us(d, kS, W);
    if (pass == 0) continue;
    a += o / 2;
    b += n / 2;
    std::printf("  pair %d: fused step S2 %.2f us, S%u %.2f us\n", pass, o, kS, n);
  }
  std::printf("  fused step (2 gemv _TP + 2 tp_sum, one device): S2 %.2f us, S%u %.2f us, ratio %.3f\n", a, kS, b, b / a);
  const std::string old1 = kernels::gemv_variant(1, 6144, kN, 4, 0);
  if (!std::ifstream(kernels::path(old1)).good()) {
    std::printf("  one card's out_proj: %s is not built (Kolibri's), no pair\n", old1.c_str());
    return;
  }
  const common::Int4Gptq w = common::Int4Gptq::random(6144, kN, 7);
  const std::vector<uint16_t> x = random_bf16(6144, 8);
  a = b = 0;
  for (int pass = 0; pass < 3; ++pass) {
    const double o = run_gemv(d.ctx, d.q, d.f, w, x, {1, 6144, kN, 4, 0}, 40).us_per_launch;
    const double n = run_gemv(d.ctx, d.q, d.f, w, x, {1, 6144, kN, 8, 0}, 40).us_per_launch;
    if (pass == 0) continue;
    a += o / 2;
    b += n / 2;
  }
  std::printf("  one card's out_proj gemv 6144 x 2560: S4 %.2f us, S8 %.2f us, ratio %.3f\n", a, b, b / a);
}
struct StressCard {
  StressCard(l0::Context& c, uint32_t rank, const tp::Layout& L)
      : ctx(c),
        q(c),
        f(q),
        lq(c),
        lf(lq),
        imm(l0::CmdList::immediate(c)),
        part(c, l0::MemKind::Device, size_t(kS) * 4 * kN * 4),
        land(c, l0::MemKind::Device, L.total_bytes(), 4096),
        sctr(c, l0::MemKind::Device, L.counter_bytes()),
        fctr(c, l0::MemKind::Device, L.counter_bytes()),
        state(c, l0::MemKind::Shared, tp::kStateWords * 4),
        load_src(c, l0::MemKind::Device, size_t(32) << 20),
        load_dst(c, l0::MemKind::Device, size_t(32) << 20) {
    const common::Int4Gptq g = common::Int4Gptq::random(kK, kN, 300 + rank);
    std::vector<uint16_t> x(size_t(4) * kK);
    std::mt19937 rng(400 + rank);
    std::uniform_real_distribution<float> xd(-1.f, 1.f);
    for (auto& v : x) v = common::f32_to_bf16(xd(rng));
    w = std::make_unique<l0::Mem>(c, l0::MemKind::Device, g.qweight.size() * sizeof(g.qweight[0]));
    sc = std::make_unique<l0::Mem>(c, l0::MemKind::Device, g.scales.size() * sizeof(g.scales[0]));
    xm = std::make_unique<l0::Mem>(c, l0::MemKind::Device, x.size() * 2);
    imm.copy(w->ptr(), g.qweight.data(), w->size());
    imm.copy(sc->ptr(), g.scales.data(), sc->size());
    imm.copy(xm->ptr(), x.data(), xm->size());
    reset();
  }
  void reset() {
    imm.fill(land.ptr(), 0u, land.size());
    imm.fill(sctr.ptr(), 0u, sctr.size());
    imm.fill(fctr.ptr(), 0u, fctr.size());
    std::memset(state.ptr(), 0, state.size());
  }
  l0::Context& ctx;
  l0::Queue q;
  l0::Fence f;
  l0::Queue lq;
  l0::Fence lf;
  l0::CmdList imm;
  l0::Mem part, land, sctr, fctr, state, load_src, load_dst;
  std::unique_ptr<l0::Mem> w, sc, xm;
  std::vector<std::unique_ptr<l0::Module>> mods;
  std::vector<std::unique_ptr<l0::Kernel>> ks;
  std::unique_ptr<l0::CmdList> list, load;
};

int stress(double seconds) {
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  if (!d0.can_access_peer(d1) || !d1.can_access_peer(d0)) {
    std::printf("SKIP: no peer access both ways\n");
    return 77;
  }
  std::vector<uint32_t> ms;
  for (uint32_t M = 1; M <= 4; ++M)
    if (std::ifstream(kernels::path(qk::tp_out_gemv_variant(M, kK))).good()) ms.push_back(M);
  const tp::Layout lf{kN, kS, qk::kTpOutFoldG};
  std::unique_ptr<StressCard> c[2] = {std::make_unique<StressCard>(d0, 0u, lf), std::make_unique<StressCard>(d1, 1u, lf)};
  constexpr uint32_t kPairs = 64;
  for (uint32_t r = 0; r < 2; ++r) {
    StressCard& me = *c[r];
    std::vector<l0::Kernel*> g, t;
    for (uint32_t M : ms) {
      me.mods.push_back(std::make_unique<l0::Module>(me.ctx, kernels::path(qk::tp_out_gemv_variant(M, kK))));
      me.ks.push_back(std::make_unique<l0::Kernel>(*me.mods.back(), "gemv"));
      l0::Kernel& k = *me.ks.back();
      k.group_size(64);
      k.arg_ptr(0, me.w->ptr());
      k.arg_ptr(1, me.sc->ptr());
      k.arg_ptr(2, me.xm->ptr());
      k.arg_ptr(3, me.part.ptr());
      k.arg_ptr(4, c[1 - r]->land.ptr());
      k.arg_ptr(5, me.sctr.ptr());
      g.push_back(&k);
      me.mods.push_back(std::make_unique<l0::Module>(me.ctx, kernels::path(qk::tp_sum_variant(r, M, true))));
      me.ks.push_back(std::make_unique<l0::Kernel>(*me.mods.back(), "tp_sum"));
      l0::Kernel& s = *me.ks.back();
      s.group_size(qk::kTpWg);
      s.arg_ptr(0, me.part.ptr());
      s.arg_ptr(1, me.land.ptr());
      s.arg_ptr(2, me.part.ptr());
      s.arg_ptr(3, me.fctr.ptr());
      s.arg_ptr(4, me.state.ptr());
      s.arg<uint32_t>(5, kSpin);
      t.push_back(&s);
    }
    me.list = std::make_unique<l0::CmdList>(l0::CmdList::regular(me.ctx));
    for (uint32_t i = 0; i < kPairs; ++i) {   // M in a fixed mixed order: the verify lists of every K
      const uint32_t j = (i * 7 + i / ms.size()) % ms.size();
      me.list->launch(*g[j], kN / 64, kS);
      me.list->launch(*t[j], qk::kTpFoldG, ms[j]);
    }
    me.list->close();
    me.load = std::make_unique<l0::CmdList>(l0::CmdList::regular(me.ctx));
    for (uint32_t i = 0; i < 16; ++i) me.load->copy(me.load_dst.ptr(), me.load_src.ptr(), me.load_src.size());
    me.load->close();
  }
  uint64_t lists = 0, fails = 0, at_row[8] = {};
  const auto t0 = std::chrono::steady_clock::now();
  while (std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() < seconds) {
    for (auto& s : c) s->lq.execute(*s->load, &s->lf);
    for (auto& s : c) s->q.execute(*s->list, &s->f);
    for (auto& s : c)
      if (!s->f.wait_for(uint64_t(60) * 1000000000ull) || !s->lf.wait_for(uint64_t(60) * 1000000000ull)) {
        std::printf("FAIL list %llu: a card's lists did not finish within 60 s\n", (unsigned long long)lists);
        return 1;
      }
    bool ok = true;
    for (uint32_t r = 0; r < 2; ++r) {
      const uint32_t* st = c[r]->state.as<uint32_t>();
      if (st[tp::kStatus] == 0u) continue;
      ok = false;
      ++at_row[st[tp::kChunk] % 8];
      const std::string late = st[tp::kLate] == 0u    ? "-"
                               : st[tp::kLate] == ~0u ? "never (lost)"
                                                       : std::to_string(st[tp::kLate] - 1u) + " loads";
      std::printf("FAIL list %llu card %u: status %u (1 timeout, 2 stale), call %u, chunk %u (row %u), flag %u, "
                  "trailer %u, %u failed chunk(s), trailer arrived late: %s\n",
                  (unsigned long long)lists, r, st[tp::kStatus], st[tp::kWant], st[tp::kChunk], st[tp::kChunk] % 8,
                  st[tp::kFlag], st[tp::kStamp], st[tp::kFailed], late.c_str());
    }
    if (!ok) {
      ++fails;
      for (auto& s : c) s->reset();
    }
    ++lists;
  }
  std::printf("STRESS %llu of %llu lists failed (%llu crossings, %u a list, M", (unsigned long long)fails,
              (unsigned long long)lists, (unsigned long long)(lists * kPairs), kPairs);
  for (uint32_t M : ms) std::printf(" %u", M);
  std::printf("); failed chunks by row:");
  for (uint32_t m = 0; m < 4; ++m) std::printf(" %llu", (unsigned long long)at_row[m]);
  std::printf("; stamps read late and then the call (since the last reset): %u / %u\n",
              c[0]->state.as<uint32_t>()[tp::kLateRead], c[1]->state.as<uint32_t>()[tp::kLateRead]);
  return fails ? 1 : 0;
}
// --wide <ref dir> [q4m|flash-next] (two cards): the wide lists' out_proj crossing - gemm_sm's send-folded build
// (tp_wide_out_variant, its chunk a work-group's 32 columns) + tp_sum _W32 at 8 and 16 rows, each card a list of 40
// pairs (a weight copy a pair: past the L2), this build's kernels against the same-named ones in `ref dir`. Each arm on
// its own landings and counters: the sums bitwise between the arms on both cards and no wait failed; then the list
// timed both cards at once, 3 warm-up replays and 3 rounds of 20 replays A / B interleaved, the median round in us a
// pair.
int wide(const std::string& ref, const std::string& set) {
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  const qk::Q4Shapes& sh = set == "flash-next" ? qk::kFlashNext : qk::kQwen4Moe;
  const uint32_t K = sh.z_n() / 2, N = sh.hidden, kPairs = 40;
  const tp::Layout lw{N, 1, N / 32, 16};
  struct Card {
    explicit Card(l0::Context& c) : ctx(c) {}
    l0::Context& ctx;
    l0::Queue q{ctx};
    l0::Fence f{q};
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    std::vector<std::unique_ptr<l0::Mem>> w, sc;
    std::unique_ptr<l0::Mem> x, out[2], land[2], sctr[2], fctr[2], state[2];
    std::vector<std::unique_ptr<l0::Module>> mods;
    std::vector<std::unique_ptr<l0::Kernel>> ks;
    std::unique_ptr<l0::CmdList> list[2];
    l0::Mem& dev(std::unique_ptr<l0::Mem>& m, size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
      m = std::make_unique<l0::Mem>(ctx, kind, bytes, 4096);
      if (kind == l0::MemKind::Shared) std::memset(m->ptr(), 0, bytes);
      else imm.fill(m->ptr(), 0u, bytes);
      return *m;
    }
  };
  std::unique_ptr<Card> c[2] = {std::make_unique<Card>(d0), std::make_unique<Card>(d1)};
  for (uint32_t r = 0; r < 2; ++r) {
    Card& me = *c[r];
    for (uint32_t i = 0; i < kPairs; ++i) {
      const common::Int4Gptq g = common::Int4Gptq::random(K, N, 500 + 2 * i + r);
      me.w.push_back(std::make_unique<l0::Mem>(me.ctx, l0::MemKind::Device, g.qweight.size() * 4));
      me.sc.push_back(std::make_unique<l0::Mem>(me.ctx, l0::MemKind::Device, g.scales.size() * 2));
      me.imm.copy(me.w.back()->ptr(), g.qweight.data(), me.w.back()->size());
      me.imm.copy(me.sc.back()->ptr(), g.scales.data(), me.sc.back()->size());
    }
    const std::vector<uint16_t> x = random_bf16(16 * K, 600 + r);
    me.x = std::make_unique<l0::Mem>(me.ctx, l0::MemKind::Device, x.size() * 2);
    me.imm.copy(me.x->ptr(), x.data(), me.x->size());
  }
  const kernels::SmallMTuning& t = *kernels::small_m_tuning(K, N, qk::kTpOutS, 0);
  int rc = 0;
  for (uint32_t M : {8u, 16u}) {
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t a = 0; a < 2; ++a) {   // a 0: ref, 1: this build
        Card& me = *c[r];
        me.dev(me.out[a], size_t(16) * N * 4);
        me.dev(me.land[a], lw.total_bytes());
        me.dev(me.sctr[a], lw.counter_bytes());
        me.dev(me.fctr[a], lw.counter_bytes());
        me.dev(me.state[a], tp::kStateWords * 4, l0::MemKind::Shared);
      }
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t a = 0; a < 2; ++a) {
        Card& me = *c[r];
        const std::string dir = a ? kernels::kernel_dir() : ref;
        me.mods.push_back(std::make_unique<l0::Module>(me.ctx, dir + "/" + qk::tp_wide_out_variant(K, M, sh) + ".bin"));
        me.ks.push_back(std::make_unique<l0::Kernel>(*me.mods.back(), kernels::gemm_sm_entry(t)));
        l0::Kernel& g = *me.ks.back();
        me.mods.push_back(std::make_unique<l0::Module>(me.ctx, dir + "/" + qk::tp_wide_sum_variant(r, M, sh) + ".bin"));
        me.ks.push_back(std::make_unique<l0::Kernel>(*me.mods.back(), "tp_sum"));
        l0::Kernel& s = *me.ks.back();
        g.group_size(kernels::gemm_sm_wg_size(t));
        s.group_size(qk::kTpWg);
        s.arg_ptr(0, me.out[a]->ptr());
        s.arg_ptr(1, me.land[a]->ptr());
        s.arg_ptr(2, me.out[a]->ptr());
        s.arg_ptr(3, me.fctr[a]->ptr());
        s.arg_ptr(4, me.state[a]->ptr());
        s.arg<uint32_t>(5, kSpin);
        me.list[a] = std::make_unique<l0::CmdList>(l0::CmdList::regular(me.ctx));
        for (uint32_t i = 0; i < kPairs; ++i) {
          g.arg_ptr(0, me.w[i]->ptr());
          g.arg_ptr(1, me.sc[i]->ptr());
          g.arg_ptr(2, me.x->ptr());
          g.arg_ptr(3, me.out[a]->ptr());
          g.arg_ptr(4, c[1 - r]->land[a]->ptr());
          g.arg_ptr(5, me.sctr[a]->ptr());
          me.list[a]->launch(g, N / kernels::gemm_sm_cols(t), kernels::gemm_sm_grid_y(t));
          me.list[a]->launch(s, qk::tp_fold_g(sh), M);
        }
        me.list[a]->close();
      }
    const auto run = [&](uint32_t a) {
      const auto t0 = std::chrono::steady_clock::now();
      for (auto& me : c) me->q.execute(*me->list[a], &me->f);
      for (auto& me : c)
        if (!me->f.wait_for(uint64_t(60) * 1000000000ull)) {
          std::printf("FAIL: a card's list did not finish within 60 s\n");
          std::exit(1);
        }
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / kPairs;
    };
    run(0);
    run(1);
    bool same = true, clear = true;
    for (auto& me : c) {
      std::vector<uint32_t> o[2];
      for (uint32_t a = 0; a < 2; ++a) {
        o[a].resize(size_t(M) * N);
        me->imm.copy(o[a].data(), me->out[a]->ptr(), o[a].size() * 4);
        const uint32_t* st = me->state[a]->as<uint32_t>();
        clear = clear && std::all_of(st, st + tp::kStateWords, [](uint32_t v) { return v == 0; });
      }
      same = same && o[0] == o[1];
    }
    report(sh.name + std::string(" M ") + std::to_string(M) + ": the sums bitwise " + ref + "'s on both cards", same);
    report(sh.name + std::string(" M ") + std::to_string(M) + ": no wait failed", clear);
    if (!same || !clear) rc = 1;
    for (int w = 0; w < 3; ++w) {
      run(0);
      run(1);
    }
    std::vector<double> ra, rb;
    for (int round = 0; round < 3; ++round) {
      std::vector<double> ta, tb;
      for (int i = 0; i < 20; ++i) {
        ta.push_back(run(0));
        tb.push_back(run(1));
      }
      std::sort(ta.begin(), ta.end());
      std::sort(tb.begin(), tb.end());
      ra.push_back(ta[10]);
      rb.push_back(tb[10]);
    }
    std::sort(ra.begin(), ra.end());
    std::sort(rb.begin(), rb.end());
    std::printf("  time %s M %u: ref %.2f us, this build %.2f us a send-folded out_proj + tp_sum (x%.3f)\n", sh.name, M,
                ra[1], rb[1], rb[1] / ra[1]);
    for (auto& me : c) {
      me->ks.clear();
      me->mods.clear();
    }
  }
  return rc || failures ? 1 : 0;
}

// tp_sum with the next gated residual's combine and norm in its launch (tp.cl HC_TAIL, _W32_HCT) against the two
// launches it replaces, tp_sum _W32 + q4_hc_combine_norm _S1, at 5..8 and 16 rows where built: on each card the
// send-folded out_proj into the peer's landing, then each path on its own landing, counters, H and xn from the same
// partials, H, inject weights and norm (n_active M). H and xn bitwise between the paths on both cards, no wait failed.
int wide_tail(const std::string& set) {
  if (l0::Context::gpu_count() < 2) {
    std::printf("SKIP: two GPUs needed\n");
    return 77;
  }
  l0::Context d0(0u);
  l0::Context d1(d0, 1u);
  const qk::Q4Shapes& sh = set == "flash-next" ? qk::kFlashNext : qk::kQwen4Moe;
  const uint32_t K = sh.z_n() / 2, N = sh.hidden, HCN = sh.hc_n();
  const tp::Layout lw{N, 1, N / 32, 16};
  const auto bf16_f32 = [](const std::vector<uint16_t>& b) {
    std::vector<float> f(b.size());
    for (size_t i = 0; i < b.size(); ++i) f[i] = common::bf16_to_f32(b[i]);
    return f;
  };
  struct Card {
    explicit Card(l0::Context& c) : ctx(c) {}
    l0::Context& ctx;
    l0::Queue q{ctx};
    l0::Fence f{q};
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    std::unique_ptr<l0::Mem> w, sc, x, inj, nw, out[2], land[2], sctr[2], fctr[2], state[2], H[2], xn[2], ctrl[2];
    std::vector<std::unique_ptr<l0::Module>> mods;
    std::vector<std::unique_ptr<l0::Kernel>> ks;
    std::unique_ptr<l0::CmdList> list[2];
    l0::Mem& dev(std::unique_ptr<l0::Mem>& m, size_t bytes, l0::MemKind kind = l0::MemKind::Device) {
      m = std::make_unique<l0::Mem>(ctx, kind, bytes, 4096);
      if (kind == l0::MemKind::Shared) std::memset(m->ptr(), 0, bytes);
      else imm.fill(m->ptr(), 0u, bytes);
      return *m;
    }
    void up(std::unique_ptr<l0::Mem>& m, const void* data, size_t bytes) {
      m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
      imm.copy(m->ptr(), data, bytes);
    }
    l0::Kernel& kernel(const std::string& variant, const char* entry, uint32_t wg) {
      mods.push_back(std::make_unique<l0::Module>(ctx, kernels::path(variant)));
      ks.push_back(std::make_unique<l0::Kernel>(*mods.back(), entry));
      ks.back()->group_size(wg);
      return *ks.back();
    }
  };
  std::unique_ptr<Card> c[2] = {std::make_unique<Card>(d0), std::make_unique<Card>(d1)};
  for (uint32_t r = 0; r < 2; ++r) {
    Card& me = *c[r];
    const common::Int4Gptq g = common::Int4Gptq::random(K, N, 700 + r);
    const std::vector<uint16_t> x = random_bf16(16 * K, 710 + r);
    const std::vector<float> inj = bf16_f32(random_bf16(16 * 4, 720 + r, 0.25f, 2.f)),
                             nw = bf16_f32(random_bf16(HCN, 730 + r, 0.5f, 1.5f));
    me.up(me.w, g.qweight.data(), g.qweight.size() * 4);
    me.up(me.sc, g.scales.data(), g.scales.size() * 2);
    me.up(me.x, x.data(), x.size() * 2);
    me.up(me.inj, inj.data(), inj.size() * 4);
    me.up(me.nw, nw.data(), nw.size() * 4);
  }
  const kernels::SmallMTuning& t = *kernels::small_m_tuning(K, N, qk::kTpOutS, 0);
  int rc = 0;
  for (uint32_t M : {5u, 6u, 7u, 8u, 16u}) {
    const std::string cv = qk::hc_combine_norm_variant(M, qk::HcSrc::Slices, 1, true, sh);
    bool built = std::ifstream(kernels::path(qk::tp_wide_out_variant(K, M, sh))).good() &&
                 std::ifstream(kernels::path(cv)).good();
    for (uint32_t r = 0; r < 2; ++r)
      built = built && std::ifstream(kernels::path(qk::tp_wide_sum_tail_variant(r, M, sh))).good() &&
              std::ifstream(kernels::path(qk::tp_wide_sum_variant(r, M, sh))).good();
    if (!built) {
      std::printf("%s M %u: the tail not built, skipped\n", sh.name, M);
      continue;
    }
    for (uint32_t r = 0; r < 2; ++r) {
      Card& me = *c[r];
      const std::vector<uint16_t> H0 = random_bf16(size_t(M) * HCN, 740 + 2 * M + r, -2.f, 2.f);
      for (uint32_t a = 0; a < 2; ++a) {   // a 0: tp_sum + the combine, 1: the tail
        me.dev(me.out[a], size_t(16) * N * 4);
        me.dev(me.land[a], lw.total_bytes());
        me.dev(me.sctr[a], lw.counter_bytes());
        me.dev(me.fctr[a], lw.counter_bytes());
        me.dev(me.state[a], tp::kStateWords * 4, l0::MemKind::Shared);
        me.dev(me.xn[a], size_t(M) * HCN * 2);
        me.dev(me.ctrl[a], sizeof(runtime::Control), l0::MemKind::Shared).as<runtime::Control>()->n_active = M;
        me.up(me.H[a], H0.data(), H0.size() * 2);
      }
    }
    for (uint32_t r = 0; r < 2; ++r)
      for (uint32_t a = 0; a < 2; ++a) {
        Card& me = *c[r];
        l0::Kernel& g = me.kernel(qk::tp_wide_out_variant(K, M, sh), kernels::gemm_sm_entry(t),
                                  kernels::gemm_sm_wg_size(t));
        g.arg_ptr(0, me.w->ptr());
        g.arg_ptr(1, me.sc->ptr());
        g.arg_ptr(2, me.x->ptr());
        g.arg_ptr(3, me.out[a]->ptr());
        g.arg_ptr(4, c[1 - r]->land[a]->ptr());
        g.arg_ptr(5, me.sctr[a]->ptr());
        me.list[a] = std::make_unique<l0::CmdList>(l0::CmdList::regular(me.ctx));
        me.list[a]->launch(g, N / kernels::gemm_sm_cols(t), kernels::gemm_sm_grid_y(t));
        l0::Kernel& s = a ? me.kernel(qk::tp_wide_sum_tail_variant(r, M, sh), "tp_sum", qk::kHcTailWg)
                          : me.kernel(qk::tp_wide_sum_variant(r, M, sh), "tp_sum", qk::kTpWg);
        uint32_t i = 0;
        s.arg_ptr(i++, me.out[a]->ptr());
        s.arg_ptr(i++, me.land[a]->ptr());
        if (!a) s.arg_ptr(i++, me.out[a]->ptr());
        s.arg_ptr(i++, me.fctr[a]->ptr());
        s.arg_ptr(i++, me.state[a]->ptr());
        s.arg<uint32_t>(i++, kSpin);
        if (a) {
          s.arg_ptr(i++, me.ctrl[a]->ptr());
          s.arg_ptr(i++, me.H[a]->ptr());
          s.arg_ptr(i++, me.inj->ptr());
          s.arg_ptr(i++, me.nw->ptr());
          s.arg_ptr(i++, me.xn[a]->ptr());
          me.list[a]->launch(s, 1, M);
        } else {
          me.list[a]->launch(s, qk::tp_fold_g(sh), M);
          l0::Kernel& k = me.kernel(cv, "q4_hc_combine_norm", qk::kHcWg);
          k.arg_ptr(0, me.ctrl[a]->ptr());
          k.arg_ptr(1, me.H[a]->ptr());
          k.arg_ptr(2, me.out[a]->ptr());
          k.arg_ptr(3, me.inj->ptr());
          k.arg_ptr(4, me.nw->ptr());
          k.arg_ptr(5, me.xn[a]->ptr());
          me.list[a]->launch(k, sh.hc, M);
        }
        me.list[a]->close();
      }
    for (uint32_t a = 0; a < 2; ++a) {
      for (auto& me : c) me->q.execute(*me->list[a], &me->f);
      for (auto& me : c)
        if (!me->f.wait_for(uint64_t(60) * 1000000000ull)) {
          std::printf("FAIL: a card's list did not finish within 60 s\n");
          std::exit(1);
        }
    }
    for (uint32_t r = 0; r < 2; ++r) {
      Card& me = *c[r];
      bool clear = true;
      std::vector<uint16_t> h[2], x[2];
      for (uint32_t a = 0; a < 2; ++a) {
        h[a].resize(size_t(M) * HCN);
        x[a].resize(size_t(M) * HCN);
        me.imm.copy(h[a].data(), me.H[a]->ptr(), h[a].size() * 2);
        me.imm.copy(x[a].data(), me.xn[a]->ptr(), x[a].size() * 2);
        const uint32_t* st = me.state[a]->as<uint32_t>();
        clear = clear && std::all_of(st, st + tp::kStateWords, [](uint32_t v) { return v == 0; });
      }
      const std::string at = sh.name + std::string(" M ") + std::to_string(M) + " card " + std::to_string(r);
      report(at + ": " + qk::tp_wide_sum_tail_variant(r, M, sh) + " H bitwise tp_sum + " + cv, h[0] == h[1]);
      report(at + ": " + qk::tp_wide_sum_tail_variant(r, M, sh) + " xn bitwise tp_sum + " + cv, x[0] == x[1]);
      report(at + ": no wait failed", clear);
      if (h[0] != h[1] || x[0] != x[1] || !clear) rc = 1;
    }
    for (auto& me : c) {
      me->list[0].reset();
      me->list[1].reset();
      me->ks.clear();
      me->mods.clear();
    }
  }
  return rc || failures ? 1 : 0;
}
}  // namespace

int main(int argc, char** argv) {
  if (argc > 2 && std::string(argv[1]) == "--stress") return stress(std::atof(argv[2]));
  if (argc > 2 && std::string(argv[1]) == "--wide") return wide(argv[2], argc > 3 ? argv[3] : "q4m");
  if (argc > 1 && std::string(argv[1]) == "--wide-tail") return wide_tail(argc > 2 ? argv[2] : "q4m");
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  Dev d;
  for (int i = 1; i < argc; ++i) {
    if (std::string(argv[i]) == "--bench") bench(d);
    else run_m(d, uint32_t(std::atoi(argv[i])));
  }
  std::printf("qwen4exp_tp_wire_test: %s\n", failures ? "FAIL" : "PASS");
  return failures ? 1 : 0;
}
