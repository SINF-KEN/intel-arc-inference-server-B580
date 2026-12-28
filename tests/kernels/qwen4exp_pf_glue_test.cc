// Qwen3.8-Flash-Next's MoE prompt-pass glue against the plain forms, on the
// card with synthetic data (no checkpoint):
//   1. route    the prefill's q4_route (_P768, ROUTE_SG: one sub-group a token) against decode's binary (the 256-lane
//               form) on the same logits - every word of every route row (ids, order, weights, the shared gate, the
//               two diagnostics) at C 2048 and 37; the rows: random, four-level logits (128-way ties), all equal,
//               fifteen equal maxima across lanes and registers (the rank-9 / rank-10 boundary inside a tie), three
//               live experts (the other slots p = 0 ties); the pad columns past the router's 528 are NaN.
//               `--glue-against <dir>`: the _P route of another kernel dir against this build's at C 2048 / 4096 /
//               8192, q4m's and Flash-Next's shapes, byte-equal plus this build's _P against its decode binary, the
//               arms timed interleaved (A B A B ..., medians of 15 pairs; --same 1: the identical-binary row)
//   2. gather   q4_pf_gather_routed + the _SHX gate||up (the shared expert's rows from x) against q4_pf_gather + the
//               plain binary, after pf_moe_sort_mw over the routes of 1: every routed row of xg (the shared rows of
//               the new xg stay poisoned) and every row of h up to the shared expert's last token - one card's 2560 x
//               1280 and a tp card's 2560 x 640, direct and _TBL (ids divisible by 5 in pinned host memory)
//   3. combine  q4_pf_moe_combine (16-byte pieces) and q4_pf_moe_combine_tp (a tp card's) against the one-column
//               builds (_C1): every output word
//   4. plan     the direct expert GEMMs (part 2's _SHX gate||up, one card's bf16 down 640 x 2560 and a tp
//               card's down 320 x 2560; the _TBL ones keep the register double buffer) on the spill-free register plan
//               against their _DB twins (the register double buffer) on the same inputs: every output word
// The builds' spill sizes are printed (spill 0 required of the new route, gather and combines and of the four direct
// expert GEMMs; the plain gate||up, the _TBL ones and the _DB twins spill). `--time` adds each kernel's
// time old against new at C 2048 (interleaved pairs after a warm-up round). `--q4m` alone: the one-card expert GEMMs
// at 4096 rows, Qwen4-35B-A3B's and Flash-Next's, against their _CVT0 builds (q4m below). `--tp-aix` alone:
// Qwen4-35B-A3B's tp card gate||up, the _AIX binary against the gather + _SHX at 2048, 4096 and 8192 rows (tp_aix below).
// `--moe-i8-x3 [--time]` alone: an int3 layer's int8 experts on a Flash-Next tp card against the int4 forms (moe_i8_x3
// below).
// `--x3-against <i8|q4gemm>` alone: the extra forms of an int3 layer's prompt-pass experts against the plain _X3
// binaries, bitwise and timed (x3_against below).
// `--form-against` alone: the extra forms of the l0 pass's int4 expert GEMMs against the plain binaries, bitwise and
// timed (form_against below).
// `--glue-form-against` alone: the extra forms of the sort's scatter, the routed gather and a tp card's combine against
// the plain binaries, bitwise and timed (glue_form_against below).
// `--had-f32 [--time]` alone: Qwen3.8's GDN head and attention gates (one card, a tp card; both KV forms) in the int8
// prompt pass's fp32-operand forms (runtime/prefill/fp32_operands.h): the _F32_DUMP binary's fp32 product rounds to
// the bf16 head's / gate's rows, its words and scales are tests/kernels/rotq_ref.h's of that product, the _F32 binary
// writes the same bytes; the bf16 fused forms against head / gate + pf_quant_had as in --had (head_f32, gate_f32).
// Needs a B70; exit 77 (SKIP) without a GPU.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <functional>
#include <limits>
#include <memory>
#include <numeric>
#include <random>
#include <string>
#include <tuple>
#include <vector>

#include "check.h"
#include "kernels/rotq_ref.h"
#include "common/bf16.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "pf_moe_ref.h"
#include "runtime/prefill/int8_signs.h"

namespace {
namespace qk = kernels::qwen4exp;
constexpr uint32_t kD = qk::kHidden, kE = qk::kExperts, kK = qk::kTopK, kRw = qk::route::kWords, kC = qk::kPfC;
constexpr uint32_t kTm = qk::kPfTm, kMi = kernels::pf_moe::kItemM, kLd = qk::kPfRouterPitch, kRn = qk::kRouterN;
constexpr uint32_t kPool = 32, kHostPool = 8;   // distinct VRAM / host blocks behind the 512 ids

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  template <class T>
  l0::Mem up(const std::vector<T>& v, l0::MemKind kind = l0::MemKind::Device) {
    l0::Mem m(ctx, kind, v.size() * sizeof(T));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem filled(size_t bytes, uint32_t pattern) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), pattern, bytes);
    return m;
  }
  template <class T>
  std::vector<T> read(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  // the SiLU table the SILU_SIG binaries read (their last argument), written by pf_gemm.cl's pf_silu_table
  std::unique_ptr<l0::Mem> sig_;
  const void* sig() {
    if (!sig_) {
      sig_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(65536) * 2);
      l0::Module m(ctx, kernels::path(kernels::pf_gemm_silu_variant()));
      l0::Kernel k(m, "pf_silu_table");
      k.group_size(256);
      k.arg_ptr(0, sig_->ptr());
      run([&](l0::CmdList& l) { l.launch(k, 65536 / 256); });
    }
    return sig_->ptr();
  }
  // `add` appends one launch; run it once and wait.
  void run(const std::function<void(l0::CmdList&)>& add) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    add(list);
    list.close();
    q.execute(list, &f);
    f.wait();
  }
  // The median over `reps` executions of a list of 20 back-to-back launches, in us a launch.
  double time(const std::function<void(l0::CmdList&)>& add, int reps = 9) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    for (int i = 0; i < 20; ++i) add(list);
    list.close();
    std::vector<double> t;
    for (int r = 0; r < reps; ++r) {
      const auto t0 = std::chrono::steady_clock::now();
      q.execute(list, &f);
      f.wait();
      t.push_back(std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 20);
    }
    std::sort(t.begin(), t.end());
    return t[t.size() / 2];
  }
  // A and B timed in turn (A B, B A, A B ...: lists of 10 launches, three warm-up pairs, then `pairs` pairs); the
  // medians in us a launch and the median of the pairs' B / A.
  struct Pair {
    double a, b, ratio;
  };
  Pair time_pair(const std::function<void(l0::CmdList&)>& add_a, const std::function<void(l0::CmdList&)>& add_b,
                 int pairs = 15) {
    l0::CmdList la = l0::CmdList::regular(ctx), lb = l0::CmdList::regular(ctx);
    for (int i = 0; i < 10; ++i) {
      add_a(la);
      add_b(lb);
    }
    la.close();
    lb.close();
    const auto one = [&](l0::CmdList& l) {
      const auto t0 = std::chrono::steady_clock::now();
      q.execute(l, &f);
      f.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / 10;
    };
    std::vector<double> ta, tb, tr;
    for (int p = 0; p < 3 + pairs; ++p) {
      double x, y;
      if (p % 2 == 0) {
        x = one(la);
        y = one(lb);
      } else {
        y = one(lb);
        x = one(la);
      }
      if (p < 3) continue;
      ta.push_back(x);
      tb.push_back(y);
      tr.push_back(y / x);
    }
    const auto med = [](std::vector<double>& v) {
      std::sort(v.begin(), v.end());
      return v[v.size() / 2];
    };
    return {med(ta), med(tb), med(tr)};
  }
};

// One kernel of one binary, its group size set.
struct K {
  l0::Module mod;
  l0::Kernel k;
  // wg 0: the binary's required size; file: a binary by its path in place of the variant's
  K(Dev& d, const std::string& variant, const char* entry, uint32_t wg, const std::string& file = "")
      : mod(d.ctx, file.empty() ? kernels::path(variant) : file), k(mod, entry) {
    if (wg == 0) {
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(k.handle(), &kp);
      wg = kp.requiredGroupSizeX;
    }
    k.group_size(wg);
  }
  uint32_t spill() const {
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.handle(), &pr);
    return pr.spillMemSize;
  }
  uint32_t priv() const {
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.handle(), &pr);
    return pr.privateMemSize;
  }
};

// Old against new: interleaved pairs, the first round a warm-up.
void time_pair(Dev& d, const char* what, const std::function<void(l0::CmdList&)>& a,
               const std::function<void(l0::CmdList&)>& b) {
  double ta = 0, tb = 0;
  for (int r = 0; r < 3; ++r) {
    const double x = d.time(a), y = d.time(b);
    if (r > 0) {
      ta += x / 2;
      tb += y / 2;
    }
  }
  std::printf("  time %-44s old %8.1f us, new %8.1f us (x%.3f)\n", what, ta, tb, tb / ta);
}

std::vector<uint32_t> random_blocks(size_t words, uint32_t seed) {
  std::vector<uint32_t> v(words);
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> sd(0.01f, 0.05f);
  for (size_t t = 0; t < words / 136; ++t) {
    uint32_t* tile = v.data() + t * 136;
    for (int i = 0; i < 128; ++i) tile[i] = rng();
    for (int i = 0; i < 8; ++i)
      tile[128 + i] = uint32_t(common::f32_to_f16(sd(rng))) | (uint32_t(common::f32_to_f16(sd(rng))) << 16);
  }
  return v;
}
std::vector<uint16_t> random_bf16(size_t n, float lo, float hi, uint32_t seed) {
  std::mt19937 rng(seed);
  std::uniform_real_distribution<float> d(lo, hi);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = common::f32_to_bf16(d(rng));
  return v;
}
uint32_t tmax_of(uint32_t C) { return (C * kK + kE * (kTm - 1)) / kTm + (C + kTm - 1) / kTm; }
uint32_t items_of(uint32_t C) { return (C * kK + kE * (kMi - 1)) / kMi + (C + kMi - 1) / kMi; }

std::vector<std::string> split_csv(const std::string& v, char c = ',') {
  std::vector<std::string> out;
  for (size_t a = 0, b; a <= v.size(); a = b + 1) {
    b = v.find(c, a);
    if (b == std::string::npos) b = v.size();
    out.push_back(v.substr(a, b - a));
  }
  return out;
}

// ---- 1. the route ------------------------------------------------------------------------------------------------
// Logits [kC][kLd] (the router GEMM's pitch: columns 0..511 the experts, 512 the shared gate, 513..527 zero, the rest
// NaN) by row kind m % 8.
std::vector<float> logits_rows() {
  std::mt19937 rng(77);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  std::vector<float> lg(size_t(kC) * kLd, std::numeric_limits<float>::quiet_NaN());
  for (uint32_t m = 0; m < kC; ++m) {
    float* r = lg.data() + size_t(m) * kLd;
    for (uint32_t e = 0; e < kE; ++e) r[e] = u(rng);
    switch (m % 8) {
      case 4:   // four levels: 128-way ties
        for (uint32_t e = 0; e < kE; ++e) r[e] = 0.5f * float(rng() % 4);
        break;
      case 5:   // all equal: ids 0..9
        for (uint32_t e = 0; e < kE; ++e) r[e] = 1.0f;
        break;
      case 6: {   // fifteen equal maxima over lanes and registers, a rotating set
        const uint32_t s = m % 13;
        for (uint32_t i = 0; i < 15; ++i) r[(s + 37 * i + 16 * (i % 3)) % kE] = 6.0f;
        break;
      }
      case 7:   // three live experts: slots 3..10 are p = 0 ties
        for (uint32_t e = 0; e < kE; ++e) r[e] = -200.0f;
        r[(m * 7) % kE] = 5.0f;
        r[(m * 7 + 100) % kE] = 4.0f;
        r[(m * 7 + 301) % kE] = 5.0f;
        break;
      default:
        break;
    }
    r[kE] = u(rng);
    for (uint32_t n = kE + 1; n < kRn; ++n) r[n] = 0.0f;
  }
  return lg;
}

std::vector<uint32_t> route(Dev& d, bool timing) {
  const std::vector<float> lg = logits_rows();
  std::vector<float> compact(size_t(kC) * kRn);
  for (uint32_t m = 0; m < kC; ++m) std::copy_n(lg.begin() + size_t(m) * kLd, kRn, compact.begin() + size_t(m) * kRn);
  l0::Mem lp = d.up(lg), lc = d.up(compact), ra = d.filled(size_t(kC) * kRw * 4, 0xDEADBEEFu),
          rb = d.filled(size_t(kC) * kRw * 4, 0xDEADBEEFu);
  K nw(d, qk::pf_route_gemm_variant(), "q4_route", 16), old(d, qk::route_variant(1), "q4_route", qk::kRouteLanes);
  nw.k.arg_ptr(0, lp.ptr());
  nw.k.arg_ptr(1, ra.ptr());
  old.k.arg_ptr(0, lc.ptr());
  old.k.arg_ptr(1, rb.ptr());
  for (uint32_t C : {37u, kC}) {
    d.run([&](l0::CmdList& l) { l.launch(nw.k, 1, C); });
    d.run([&](l0::CmdList& l) { l.launch(old.k, 1, C); });
    const std::vector<uint32_t> a = d.read<uint32_t>(ra, size_t(C) * kRw), b = d.read<uint32_t>(rb, size_t(C) * kRw);
    size_t bad = 0, kinds[8] = {};
    for (uint32_t m = 0; m < C; ++m)
      if (std::memcmp(&a[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) {
        ++bad;
        ++kinds[m % 8];
      }
    std::printf("1. route C %u: %zu of %u rows differ from decode's (by kind 0..7: %zu %zu %zu %zu %zu %zu %zu %zu)\n", C,
                bad, C, kinds[0], kinds[1], kinds[2], kinds[3], kinds[4], kinds[5], kinds[6], kinds[7]);
    CHECK_EQ(bad, size_t(0));
    // not trivially: the all-equal row took ids 0..9, the weights are written
    for (uint32_t k = 0; k < kK; ++k) CHECK_EQ(a[size_t(5) * kRw + qk::route::kIds + k], k);
    CHECK(a[qk::route::kWeights] != 0u);
  }
  std::printf("   q4_route _P768 (one sub-group): spill %u B, private %u B\n", nw.spill(), nw.priv());
  CHECK_EQ(nw.spill(), 0u);
  if (timing)
    time_pair(d, "q4_route C 2048 (256 lanes -> one sub-group)", [&](l0::CmdList& l) { l.launch(old.k, 1, kC); },
              [&](l0::CmdList& l) { l.launch(nw.k, 1, kC); });
  return d.read<uint32_t>(ra, size_t(kC) * kRw);
}

// ---- --glue-against --------------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --glue-against <kernel dir> [--rows 2048,4096,8192] [--shapes q4m,fn] [--same 1]
// The prefill's q4_route (_P<pitch>, the walk's binary) of another kernel directory (A: main's) against this build's
// (B), no model load: at C rows for each shape set (q4m: Qwen4-35B-A3B's 256 experts top 8, pitch 512; fn: Flash-Next's
// 512 top 10, pitch 768) every word of every route row (ids, order, weights, the shared gate, the two diagnostics)
// byte-equal, and this build's _P against its own decode binary on the same logits (the prompt pass and decode route
// identically). The two arms are then timed interleaved in one process (A B, B A ...: medians of 15 pairs after a
// warm-up, as --moe-i8-against). --same 1 runs A with B's binary from this tree's kernel dir: the identical-binary
// reading, 1.00 within 1 %.
struct GlueOpts {
  std::string a_dir;
  bool same = false;
};
void glue_against(Dev& d, const GlueOpts& o, const qk::Q4Shapes& sh, uint32_t C) {
  const uint32_t E = sh.experts, RN = qk::router_n(sh), P = kernels::pf_route_slab_pitch(RN);
  std::mt19937 rng(77 + C);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  std::vector<float> lg(size_t(C) * P, std::numeric_limits<float>::quiet_NaN());
  for (uint32_t m = 0; m < C; ++m) {
    float* r = lg.data() + size_t(m) * P;
    for (uint32_t e = 0; e < E; ++e) r[e] = u(rng);
    switch (m % 8) {
      case 4:   // four levels: 128-way ties
        for (uint32_t e = 0; e < E; ++e) r[e] = 0.5f * float(rng() % 4);
        break;
      case 5:   // all equal
        for (uint32_t e = 0; e < E; ++e) r[e] = 1.0f;
        break;
      case 6: {   // fifteen equal maxima over lanes and registers, a rotating set
        const uint32_t s = m % 13;
        for (uint32_t i = 0; i < 15; ++i) r[(s + 37 * i + 16 * (i % 3)) % E] = 6.0f;
        break;
      }
      case 7:   // three live experts: the other slots are p = 0 ties
        for (uint32_t e = 0; e < E; ++e) r[e] = -200.0f;
        r[(m * 7) % E] = 5.0f;
        r[(m * 7 + 100) % E] = 4.0f;
        r[(m * 7 + 301) % E] = 5.0f;
        break;
      default:
        break;
    }
    r[E] = u(rng);
    for (uint32_t n = E + 1; n < RN; ++n) r[n] = 0.0f;
  }
  std::vector<float> compact(size_t(C) * RN);
  for (uint32_t m = 0; m < C; ++m) std::copy_n(lg.begin() + size_t(m) * P, RN, compact.begin() + size_t(m) * RN);
  const l0::Mem lp = d.up(lg), lc = d.up(compact), ra = d.filled(size_t(C) * kRw * 4, 0xDEADBEEFu),
                rb = d.filled(size_t(C) * kRw * 4, 0xDEADBEEFu), rd = d.filled(size_t(C) * kRw * 4, 0xDEADBEEFu);
  const std::string pv = qk::pf_route_gemm_variant(sh), dv = qk::route_variant(1, sh);
  const std::string ap = o.same ? kernels::path(pv) : o.a_dir + "/" + pv + ".bin";
  l0::Module ma(d.ctx, ap), mb(d.ctx, kernels::path(pv)), md(d.ctx, kernels::path(dv));
  l0::Kernel ka(ma, "q4_route"), kb(mb, "q4_route"), kd(md, "q4_route");
  ka.arg_ptr(0, lp.ptr());
  ka.arg_ptr(1, ra.ptr());
  kb.arg_ptr(0, lp.ptr());
  kb.arg_ptr(1, rb.ptr());
  kd.arg_ptr(0, lc.ptr());
  kd.arg_ptr(1, rd.ptr());
  for (l0::Kernel* k : {&ka, &kb, &kd}) {   // the walk launches by the kernel's own reqd_work_group_size
    ze_kernel_properties_t pr{};
    pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k->handle(), &pr);
    k->group_size(pr.requiredGroupSizeX, pr.requiredGroupSizeY, pr.requiredGroupSizeZ);
  }
  d.run([&](l0::CmdList& l) { l.launch(ka, 1, C); });
  d.run([&](l0::CmdList& l) { l.launch(kb, 1, C); });
  d.run([&](l0::CmdList& l) { l.launch(kd, 1, C); });
  const std::vector<uint32_t> a = d.read<uint32_t>(ra, size_t(C) * kRw), b = d.read<uint32_t>(rb, size_t(C) * kRw),
                              dc = d.read<uint32_t>(rd, size_t(C) * kRw);
  size_t bad = 0, bad_d = 0;
  for (uint32_t m = 0; m < C; ++m) {
    if (std::memcmp(&a[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) ++bad;
    if (std::memcmp(&dc[size_t(m) * kRw], &b[size_t(m) * kRw], kRw * 4) != 0) ++bad_d;
  }
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(bad_d, size_t(0));
  const Dev::Pair p = d.time_pair([&](l0::CmdList& l) { l.launch(ka, 1, C); }, [&](l0::CmdList& l) { l.launch(kb, 1, C); });
  std::printf("%s C %u: %zu rows differ from %s, %zu from decode's; q4_route %.1f -> %.1f us (%.3fx)\n", sh.name, C, bad,
              o.same ? "itself (--same)" : "the against dir", bad_d, p.a, p.b, p.ratio);
}

int glue_against(Dev& d, const GlueOpts& o, const std::vector<uint32_t>& rows, const std::vector<std::string>& shapes) {
  const auto want = [&](const char* n) { return std::find(shapes.begin(), shapes.end(), n) != shapes.end(); };
  for (const uint32_t C : rows) {
    if (want("q4m")) glue_against(d, o, qk::kQwen4Moe, C);
    if (want("fn")) glue_against(d, o, qk::kFlashNext, C);
  }
  std::printf("qwen4exp_pf_glue_test --glue-against OK\n");
  return 0;
}

// ---- --glue-form-against ---------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --glue-form-against [--rows 1,37,63,64,65,2048,4096] [--shapes fn,q4m] [--same 1] [--b-dir D]
//     [--time-from 2048] [--pairs 15]
// The extra forms of the MoE glue - the sort's pf_moe_scatter, q4_pf_gather_routed and a tp card's
// q4_pf_moe_combine_tp (extra_<variant>.bin) - against the plain binaries, both loaded
// in one process, at C rows of Flash-Next's (fn) and Qwen4-35B-A3B's (q4m) shapes. The routes: random top-k, and
// skewed (all but one of a token's experts from top_k + 2 hot ones); the plain histogram and scan make the inputs.
// Every output buffer is filled with a poison word first and compared over its whole length, and what lies past the
// plain kernel's own output (the shared expert's rows of xg, the tokens past C, the rows past the chunk's tiles) must
// still hold it. From --time-from rows each kernel is timed A (plain) B (form), B A ... (medians of --pairs pairs
// after a warm-up). --same 1 runs B on A's binary: the identical-binary row, 1.00 within 1 %. --b-dir takes the forms
// from another directory: <D>/extra_<variant>.bin, else <D>/<variant>.bin (a form built by hand with other defines).
// A variant without a form prints "no form"; exit 77 where none of the asked shapes' has one.
struct GlueFormOpts {
  std::string b_dir;   // empty: this build's kernel dir
  bool same = false;
  uint32_t time_from = 2048;
  int pairs = 15;
};
// B's binaries of one shape's three kernels, empty where a variant has none
struct GlueForms {
  std::string scatter, gather, combine;
};
void glue_form_against(Dev& d, const GlueFormOpts& o, const GlueForms& fm, const qk::Q4Shapes& sh, uint32_t C, bool skew) {
  constexpr uint32_t kPoison = 0xA5A5A5A5u, kPast = 3;   // kPast: the combine's token groups launched past C
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden;
  const moe_ref::Shape ms{E, TK, D, sh.inter, qk::router_n(sh)};
  const uint32_t T = pf_moe_ref::tmax(ms, C), R = T * kTm, ib = pf_moe_ref::items_bound(ms, C, kMi), nblk = (C + 63) / 64;
  const auto pub = [](const std::string& v) { return kernels::kernel_dir() + "/" + v + ".bin"; };
  std::mt19937 rng(2 * C + skew);

  // the route rows: words no kernel here reads hold junk
  std::uniform_real_distribution<float> uw(0.01f, 0.4f);
  std::vector<uint32_t> routes(size_t(C) * kRw), ids(E), hot(TK + 2);
  for (uint32_t& w : routes) w = rng();
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t j = 0; j < TK + 2; ++j) hot[j] = j % 2 ? (hot[j - 1] + E / 2) % E : (37 * j + 3) % E;   // 512: a lane's two
  for (uint32_t t = 0; t < C; ++t) {
    uint32_t* r = routes.data() + size_t(t) * kRw;
    uint32_t* id = r + qk::route::kIds;
    if (skew) {
      std::shuffle(hot.begin(), hot.end(), rng);
      std::copy_n(hot.begin(), TK, id);
      do id[t % TK] = rng() % E;
      while (std::find(hot.begin(), hot.end(), id[t % TK]) != hot.end());
    } else {
      std::shuffle(ids.begin(), ids.end(), rng);
      std::copy_n(ids.begin(), TK, id);
      if (t % 50 == 36) id[3] = E + 5;   // past the last expert: clamped to it
    }
    // three weights a token over its slots and gate, so equal products cancel; every other token's keep more bits than
    // the router's bf16, so a product is rounded
    float w3[3];
    for (float& w : w3) w = t % 2 ? uw(rng) : common::bf16_to_f32(common::f32_to_bf16(uw(rng)));
    for (uint32_t k = 0; k < TK; ++k) std::memcpy(&r[qk::route::kWeights + k], &w3[rng() % 3], 4);
    std::memcpy(&r[qk::route::kSharedGate], &w3[rng() % 3], 4);
  }
  const l0::Mem rt = d.up(routes);

  // one output buffer of the two arms; the plain kernel writes nothing past `written` bytes
  struct Out {
    const l0::Mem* m;   // [2]
    size_t written;
  };
  const auto against = [&](const char* entry, const std::string& v, const std::string& form, uint32_t gx, uint32_t gy,
                           const std::function<void(l0::Kernel&, int)>& bind, const std::vector<Out>& outs) {
    K a(d, v, entry, 0, pub(v)), b(d, v, entry, 0, form);
    bind(a.k, 0);
    bind(b.k, 1);
    const auto la = [&](l0::CmdList& l) { l.launch(a.k, gx, gy); };
    const auto lb = [&](l0::CmdList& l) { l.launch(b.k, gx, gy); };
    d.run(la);
    d.run(lb);
    size_t bytes = 0, differ = 0, first = 0, spoilt = 0, set = 0;
    for (const Out& u : outs) {
      const std::vector<uint8_t> p = d.read<uint8_t>(u.m[0], u.m[0].size()), q = d.read<uint8_t>(u.m[1], u.m[1].size());
      for (size_t i = 0; i < p.size(); ++i) {
        if (p[i] != q[i] && differ++ == 0) first = bytes + i;
        if (i < u.written) set += p[i] != 0xA5;
        else spoilt += p[i] != 0xA5;
      }
      bytes += p.size();
    }
    std::printf("%s %s C %u %s [%s]%s: %zu of %zu bytes differ", sh.name, skew ? "skewed" : "random", C, entry,
                form.substr(form.rfind('/') + 1).c_str(), o.same ? " same binary" : "", differ, bytes);
    if (differ) std::printf(" (the first at byte %zu)", first);
    if (C >= o.time_from) {
      bind(b.k, 0);   // both arms on A's buffers: where a buffer lies alone moves the same binary's time
      const Dev::Pair t = d.time_pair(la, lb, o.pairs);
      std::printf("; %.1f -> %.1f us (%.4fx)", t.a, t.b, t.ratio);
    }
    std::printf("; spill %u -> %u B\n", a.spill(), b.spill());
    CHECK_EQ(differ, size_t(0));
    CHECK_EQ(spoilt, size_t(0));
    CHECK(set != 0);
  };

  // the sort: the plain histogram and scan, whose padding and shared rows both arms' row_tok start from
  const std::string sv = kernels::pf_moe_sort_mw_variant(E, TK);
  const l0::Mem cnt = d.filled(size_t(nblk) * E * 4, kPoison), hdr = d.filled(qk::pf_hdr::words() * 4, kPoison),
                tiles = d.filled(size_t(T) * 8, kPoison), items = d.filled(size_t(ib) * 16, kPoison);
  const l0::Mem row_tok[2] = {d.filled(size_t(R) * 4, kPoison), d.filled(size_t(R) * 4, kPoison)};
  const l0::Mem pair_row[2] = {d.filled(size_t(nblk) * 64 * TK * 4, kPoison), d.filled(size_t(nblk) * 64 * TK * 4, kPoison)};
  K hist(d, sv, "pf_moe_hist", 0, pub(sv)), scan(d, sv, "pf_moe_scan", 0, pub(sv)), scat(d, sv, "pf_moe_scatter", 0, pub(sv));
  hist.k.arg_ptr(0, rt.ptr());
  hist.k.arg_ptr(1, cnt.ptr());
  hist.k.arg(2, C);
  const void* sa[5] = {cnt.ptr(), hdr.ptr(), tiles.ptr(), row_tok[0].ptr(), items.ptr()};
  for (uint32_t i = 0; i < 5; ++i) scan.k.arg_ptr(i, sa[i]);
  scan.k.arg(5, C);
  scan.k.arg(6, T);
  scan.k.arg(7, ib);
  const auto bind_scatter = [&](l0::Kernel& k, int a) {
    const void* p[4] = {rt.ptr(), cnt.ptr(), row_tok[a].ptr(), pair_row[a].ptr()};
    for (uint32_t i = 0; i < 4; ++i) k.arg_ptr(i, p[i]);
    k.arg(4, C);
  };
  d.run([&](l0::CmdList& l) {
    l.launch(hist.k, nblk);
    l.launch(scan.k, 1);
  });
  d.imm.copy(row_tok[1].ptr(), row_tok[0].ptr(), row_tok[0].size());
  bind_scatter(scat.k, 0);
  d.run([&](l0::CmdList& l) { l.launch(scat.k, nblk); });
  const std::vector<uint32_t> h = d.read<uint32_t>(hdr, qk::pf_hdr::words());
  const uint32_t Rs = h[qk::pf_hdr::kSharedRow];
  CHECK_EQ(h[qk::pf_hdr::kC], C);
  CHECK(Rs + C <= R);
  if (!fm.scatter.empty())
    against("pf_moe_scatter", sv, fm.scatter, nblk, 1, bind_scatter,
            {{row_tok, size_t(h[qk::pf_hdr::kRows]) * 4}, {pair_row, size_t(C) * TK * 4}});

  if (!fm.gather.empty()) {   // any words: a copy
    std::vector<uint32_t> xh(size_t(C) * D / 2);
    for (uint32_t& w : xh) w = rng();
    const l0::Mem x = d.up(xh);
    const l0::Mem xg[2] = {d.filled(size_t(R) * D * 2, kPoison), d.filled(size_t(R) * D * 2, kPoison)};
    against("q4_pf_gather_routed", qk::pf_moe_variant(sh), fm.gather, R, 1,
            [&](l0::Kernel& k, int a) {
              const void* p[4] = {x.ptr(), hdr.ptr(), row_tok[0].ptr(), xg[a].ptr()};
              for (uint32_t i = 0; i < 4; ++i) k.arg_ptr(i, p[i]);
            },
            {{xg, size_t(Rs) * D * 2}});
  }

  if (!fm.combine.empty()) {
    // The down's rows: a quarter of the words +-2^20, the rest in [-1, 1), so a column's sum depends on the order of its
    // terms; every 97th column all -0 (the sum from +0 gives +0), the next one subnormal.
    std::vector<uint16_t> yh(size_t(R) * D);
    for (size_t i = 0; i < yh.size(); ++i) {
      const uint32_t u = rng(), c = uint32_t(i % D) % 97;
      yh[i] = c == 5          ? uint16_t(0x8000)
              : c == 6        ? uint16_t(u & 0x807Fu)
              : (u >> 30) == 0 ? uint16_t(u & 1u ? 0xC980 : 0x4980)
                              : common::f32_to_bf16(float(int32_t(u << 2)) * 0x1p-31f);
    }
    // the inputs tell an order apart: columns of the first tokens whose sum changes when the terms are added backwards
    const std::vector<uint32_t> pr = d.read<uint32_t>(pair_row[0], size_t(C) * TK);
    size_t turned = 0;
    for (uint32_t t = 0; t < std::min(C, 16u); ++t)
      for (uint32_t n = 0; n < D; ++n) {
        const auto term = [&](uint32_t k) {   // k TK: the shared expert's
          float w;
          std::memcpy(&w, &routes[size_t(t) * kRw + (k < TK ? qk::route::kWeights + k : qk::route::kSharedGate)], 4);
          return common::bf16_to_f32(yh[size_t(k < TK ? pr[size_t(t) * TK + k] : Rs + t) * D + n]) * w;
        };
        float up = 0.0f, down = 0.0f;
        for (uint32_t k = 0; k <= TK; ++k) {
          up += term(k);
          down += term(TK - k);
        }
        turned += common::f32_to_bf16(up) != common::f32_to_bf16(down);
      }
    CHECK(turned != 0);
    const l0::Mem y = d.up(yh);
    const l0::Mem out[2] = {d.filled(size_t(C + kPast) * D * 2, kPoison), d.filled(size_t(C + kPast) * D * 2, kPoison)};
    against("q4_pf_moe_combine_tp", qk::tp_pf_combine_variant(sh), fm.combine, D / qk::kPfCombineCols, C + kPast,
            [&](l0::Kernel& k, int a) {
              const void* p[5] = {rt.ptr(), hdr.ptr(), pair_row[0].ptr(), y.ptr(), out[a].ptr()};
              for (uint32_t i = 0; i < 5; ++i) k.arg_ptr(i, p[i]);
              k.arg(5, C);
            },
            {{out, size_t(C) * D * 2}});
  }
}

int glue_form_against(Dev& d, const GlueFormOpts& o, const std::vector<uint32_t>& rows, const std::vector<std::string>& shapes) {
  const std::string& dir = kernels::kernel_dir();
  const auto there = [](const std::string& f) { return std::ifstream(f).good(); };
  const auto form = [&](const std::string& v) -> std::string {
    const std::string at = (o.b_dir.empty() ? dir : o.b_dir) + "/", own = dir + "/" + v + ".bin";
    if (there(own)) {
      if (o.same) return own;
      if (there(at + "extra_" + v + ".bin")) return at + "extra_" + v + ".bin";
      if (!o.b_dir.empty() && there(at + v + ".bin")) return at + v + ".bin";
    }
    std::printf("%s: no form\n", v.c_str());
    return "";
  };
  bool ran = false;
  for (const auto& [name, sh] : {std::pair{"fn", &qk::kFlashNext}, std::pair{"q4m", &qk::kQwen4Moe}}) {
    if (std::find(shapes.begin(), shapes.end(), name) == shapes.end()) continue;
    const GlueForms fm{form(kernels::pf_moe_sort_mw_variant(sh->experts, sh->top_k)), form(qk::pf_moe_variant(*sh)),
                       form(qk::tp_pf_combine_variant(*sh))};
    if (fm.scatter.empty() && fm.gather.empty() && fm.combine.empty()) continue;
    ran = true;
    for (const uint32_t C : rows)
      for (const bool skew : {false, true}) glue_form_against(d, o, fm, *sh, C, skew);
  }
  if (!ran) {
    std::printf("SKIP: no extra form of the MoE glue is built for these shapes\n");
    return 77;
  }
  std::printf("qwen4exp_pf_glue_test --glue-form-against OK\n");
  return 0;
}

// ---- 2. the gather and the gate||up ------------------------------------------------------------------------------
// One shape's expert weights (K x N): the 512 ids' blocks direct (every id its own copy of a pool block) and as the
// table row (u64 [512]; ids divisible by 5 in pinned host memory), the shared expert's int4 block.
struct Weights {
  size_t blk;   // u32 words of one expert's block
  l0::Mem all, pool, host, table, shared;
  Weights(Dev& d, uint32_t K, uint32_t N, uint32_t seed)
      : blk(size_t(N / 16) * (K / 64) * 136),
        all(d.ctx, l0::MemKind::Device, blk * kE * 4),
        pool(d.up(random_blocks(blk * kPool, seed))),
        host(d.up(random_blocks(blk * kHostPool, seed + 1), l0::MemKind::Host)),
        table(d.ctx, l0::MemKind::Device, kE * 8),
        shared(d.up(random_blocks(blk, seed + 2))) {
    std::vector<uint64_t> row(kE);
    const auto at = [](const l0::Mem& m, size_t words) { return static_cast<const uint8_t*>(m.ptr()) + words * 4; };
    for (uint32_t e = 0; e < kE; ++e) {
      const uint8_t* g = e % 5 == 0 ? at(host, blk * (e / 5 % kHostPool)) : at(pool, blk * (e % kPool));
      row[e] = reinterpret_cast<uint64_t>(g);
      d.imm.copy(const_cast<uint8_t*>(at(all, blk * e)), g, blk * 4);
    }
    d.imm.copy(table.ptr(), row.data(), row.size() * 8);
  }
  const void* w(bool tbl) const { return tbl ? table.ptr() : all.ptr(); }
};

struct Sorted {
  l0::Mem hdr, tiles, row_tok, pair_row, items;
  std::vector<uint32_t> h;   // the header
};
Sorted sort(Dev& d, const l0::Mem& rt, uint32_t C) {
  const uint32_t T = tmax_of(C), ib = items_of(C), nblk = (C + 63) / 64;
  Sorted s{d.filled(qk::pf_hdr::words() * 4, 0u), d.filled(size_t(T) * 8, 0u), d.filled(size_t(T) * kTm * 4, 0u),
           d.filled(size_t(C) * kK * 4, 0u), d.filled(size_t(ib) * 16, 0u), {}};
  l0::Mem cnt = d.filled(size_t(nblk) * kE * 4, 0u);
  const std::string sv = kernels::pf_moe_sort_mw_variant(kE, kK);
  K hist(d, sv, "pf_moe_hist", 256), scan(d, sv, "pf_moe_scan", 256), scat(d, sv, "pf_moe_scatter", 256);
  hist.k.arg_ptr(0, rt.ptr());
  hist.k.arg_ptr(1, cnt.ptr());
  hist.k.arg(2, C);
  const void* sa[5] = {cnt.ptr(), s.hdr.ptr(), s.tiles.ptr(), s.row_tok.ptr(), s.items.ptr()};
  for (uint32_t i = 0; i < 5; ++i) scan.k.arg_ptr(i, sa[i]);
  scan.k.arg(5, C);
  scan.k.arg(6, T);
  scan.k.arg(7, ib);
  const void* ca[4] = {rt.ptr(), cnt.ptr(), s.row_tok.ptr(), s.pair_row.ptr()};
  for (uint32_t i = 0; i < 4; ++i) scat.k.arg_ptr(i, ca[i]);
  scat.k.arg(4, C);
  d.run([&](l0::CmdList& l) {
    l.launch(hist.k, nblk);
    l.launch(scan.k, 1);
    l.launch(scat.k, nblk);
  });
  s.h = d.read<uint32_t>(s.hdr, qk::pf_hdr::words());
  return s;
}

void gather_gate_up(Dev& d, const Sorted& s, const l0::Mem& x, bool timing) {
  const uint32_t C = kC, T = tmax_of(C), R = T * kTm, ib = items_of(C), Rs = s.h[qk::pf_hdr::kSharedRow];
  CHECK_EQ(s.h[qk::pf_hdr::kC], C);
  const std::string pv = qk::pf_moe_variant();
  K g_old(d, pv, "q4_pf_gather", qk::kPfGatherWg), g_new(d, pv, "q4_pf_gather_routed", qk::kPfGatherWg);
  l0::Mem xa = d.filled(size_t(R) * kD * 2, 0u), xb = d.filled(size_t(R) * kD * 2, 0x7FC07FC0u);
  for (K* g : {&g_old, &g_new}) {
    g->k.arg_ptr(0, x.ptr());
    g->k.arg_ptr(1, s.hdr.ptr());
    g->k.arg_ptr(2, s.row_tok.ptr());
  }
  g_old.k.arg_ptr(3, xa.ptr());
  g_new.k.arg_ptr(3, xb.ptr());
  d.run([&](l0::CmdList& l) { l.launch(g_old.k, R); });
  d.run([&](l0::CmdList& l) { l.launch(g_new.k, R); });
  {
    const std::vector<uint16_t> a = d.read<uint16_t>(xa, size_t(R) * kD), b = d.read<uint16_t>(xb, size_t(R) * kD);
    CHECK(std::memcmp(a.data(), b.data(), size_t(Rs) * kD * 2) == 0);
    size_t poisoned = 0;
    for (size_t i = size_t(Rs) * kD; i < size_t(Rs + C) * kD; ++i) poisoned += b[i] == 0x7FC0;
    std::printf("2. gather C %u: the routed rows 0..%u bitwise q4_pf_gather's, the shared rows untouched (%s)\n", C, Rs - 1,
                poisoned == size_t(C) * kD ? "poison kept" : "WRITTEN");
    CHECK_EQ(poisoned, size_t(C) * kD);
  }
  for (bool tp : {false, true}) {
    const uint32_t inter = tp ? qk::kTpInter : qk::kInter, NG = 2 * inter, wgn = tp ? qk::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
    const Weights W(d, kD, NG, tp ? 300 : 200);
    for (bool tbl : {false, true}) {
      const std::string vo = kernels::pf_moe_q4gemm_variant(kD, NG, true, tbl);
      const std::string vn = tp ? qk::tp_pf_moe_gu_variant(tbl) : qk::pf_moe_gu_variant(tbl);
      // the work-group: 16 x WGN lanes, WGN = the columns a work-group / 32 (NB 2 atoms of 16 columns a sub-group)
      K o(d, vo, "pf_moe_q4gemm", wgn / 2), n(d, vn, "pf_moe_q4gemm", wgn / 2);
      if (tbl) {
        o.k.indirect_host();
        n.k.indirect_host();
      }
      l0::Mem ha = d.filled(size_t(R) * inter * 2, 0u), hb = d.filled(size_t(R) * inter * 2, 0u);
      const void* oa[5] = {s.items.ptr(), xa.ptr(), W.w(tbl), W.shared.ptr(), ha.ptr()};
      const void* na[8] = {s.items.ptr(), xb.ptr(), W.w(tbl), W.shared.ptr(), hb.ptr(), x.ptr(), s.hdr.ptr(), d.sig()};
      for (uint32_t i = 0; i < 5; ++i) o.k.arg_ptr(i, oa[i]);
      for (uint32_t i = 0; i < 8; ++i) n.k.arg_ptr(i, na[i]);
      d.run([&](l0::CmdList& l) { l.launch(o.k, NG / wgn, ib); });
      d.run([&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(Rs + C) * inter),
                                  b = d.read<uint16_t>(hb, size_t(Rs + C) * inter);
      size_t bad = 0;
      for (size_t r = 0; r < size_t(Rs) + C; ++r) bad += std::memcmp(&a[r * inter], &b[r * inter], inter * 2) != 0;
      const bool written = std::any_of(a.begin() + size_t(Rs) * inter, a.end(), [](uint16_t v) { return v != 0; });
      std::printf("   %s: %zu of %u rows (routed + the shared expert's %u tokens) differ from %s; spill %u B (old %u B)\n",
                  vn.c_str(), bad, Rs + C, C, vo.c_str(), n.spill(), o.spill());
      CHECK_EQ(bad, size_t(0));
      CHECK(written);
      // (the plain binaries spill - 256 GRF, IGC's retry; the _SHX ones are timed against them below)
      const std::string card = std::string(tp ? "tp card" : "one card") + (tbl ? " _TBL" : "");
      if (timing)
        time_pair(d, (card + " gate||up (_SHX)").c_str(), [&](l0::CmdList& l) { l.launch(o.k, NG / wgn, ib); },
                  [&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      // 4. the register plan (direct only): the _SHX binary against its _DB twin, the same arguments
      if (!tbl) {
        K db(d, vn + "_DB", "pf_moe_q4gemm", wgn / 2);
        l0::Mem hc = d.filled(size_t(R) * inter * 2, 0u);
        for (uint32_t i = 0; i < 8; ++i) db.k.arg_ptr(i, i == 4 ? hc.ptr() : na[i]);
        d.run([&](l0::CmdList& l) { l.launch(db.k, NG / wgn, ib); });
        const std::vector<uint16_t> c = d.read<uint16_t>(hc, size_t(R) * inter),
                                    bn = d.read<uint16_t>(hb, size_t(R) * inter);
        size_t bad_db = 0;
        for (size_t i = 0; i < c.size(); ++i) bad_db += c[i] != bn[i];
        std::printf("4. %s: %zu of %zu words differ from the _DB twin; spill %u B (_DB %u B)\n", vn.c_str(), bad_db,
                    c.size(), n.spill(), db.spill());
        CHECK_EQ(bad_db, size_t(0));
        CHECK_EQ(n.spill(), 0u);
        if (timing)
          time_pair(d, (card + " gate||up register plan").c_str(),
                    [&](l0::CmdList& l) { l.launch(db.k, NG / wgn, ib); },
                    [&](l0::CmdList& l) { l.launch(n.k, NG / wgn, ib); });
      }
      // the _AIX binary (one card only): every row from x through row_tok, no gather; the whole h bitwise the gathered form
      if (!tp) {
        K ix(d, vo + "_AIX", "pf_moe_q4gemm", 128);
        if (tbl) ix.k.indirect_host();
        l0::Mem hi = d.filled(size_t(R) * inter * 2, 0u);
        const void* ia[7] = {s.items.ptr(), x.ptr(), W.w(tbl), W.shared.ptr(), hi.ptr(), s.row_tok.ptr(), d.sig()};
        for (uint32_t i = 0; i < 7; ++i) ix.k.arg_ptr(i, ia[i]);
        d.run([&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
        const std::vector<uint16_t> c = d.read<uint16_t>(hi, size_t(Rs + C) * inter);
        size_t bad_ix = 0;
        for (size_t r = 0; r < size_t(Rs) + C; ++r) bad_ix += std::memcmp(&a[r * inter], &c[r * inter], inter * 2) != 0;
        std::printf("   %s_AIX: %zu of %u rows differ from %s; spill %u B\n", vo.c_str(), bad_ix, Rs + C, vo.c_str(), ix.spill());
        CHECK_EQ(bad_ix, size_t(0));
        if (timing) {
          time_pair(d, (card + " gather + _SHX vs _AIX").c_str(),
                    [&](l0::CmdList& l) {
                      if (!tbl) l.launch(g_new.k, R);
                      l.launch(n.k, NG / wgn, ib);
                    },
                    [&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
        }
      }
      if (timing && !tbl) {
        const std::string what = card + " gather + gate||up";
        time_pair(d, what.c_str(),
                  [&](l0::CmdList& l) {
                    l.launch(g_old.k, R);
                    l.launch(o.k, NG / wgn, ib);
                  },
                  [&](l0::CmdList& l) {
                    l.launch(g_new.k, R);
                    l.launch(n.k, NG / wgn, ib);
                  });
      }
    }
  }
  std::printf("   q4_pf_gather_routed: spill %u B\n", g_new.spill());
  CHECK_EQ(g_new.spill(), 0u);
  if (timing)
    time_pair(d, "gather C 2048 (all rows -> routed rows)", [&](l0::CmdList& l) { l.launch(g_old.k, R); },
              [&](l0::CmdList& l) { l.launch(g_new.k, R); });
}

// The _AIX gate||up at the wide chunk (4096 rows: the routes and x of the 2048 repeated), direct experts: the gathered
// form's h on every row bitwise, and the gather + _SHX against it.
void gate_up_wide(Dev& d, const std::vector<uint32_t>& routes, const std::vector<uint16_t>& xh) {
  constexpr uint32_t C = 2 * kC;
  const uint32_t T = tmax_of(C), R = T * kTm, ib = items_of(C), NG = 2 * qk::kInter, wgn = kernels::pf_moe::kQ4WgN;
  std::vector<uint32_t> r2(routes);
  r2.insert(r2.end(), routes.begin(), routes.end());
  std::vector<uint16_t> x2(xh);
  x2.insert(x2.end(), xh.begin(), xh.end());
  const l0::Mem rt = d.up(r2), x = d.up(x2);
  const Sorted s = sort(d, rt, C);
  const Weights W(d, kD, NG, 200);
  const std::string pv = qk::pf_moe_variant();
  K g(d, pv, "q4_pf_gather_routed", qk::kPfGatherWg), gu(d, qk::pf_moe_gu_variant(false), "pf_moe_q4gemm", wgn / 2),
      ix(d, kernels::pf_moe_q4gemm_variant(kD, NG, true, false) + "_AIX", "pf_moe_q4gemm", 128);
  l0::Mem xg = d.filled(size_t(R) * kD * 2, 0u), ha = d.filled(size_t(R) * qk::kInter * 2, 0u),
          hb = d.filled(size_t(R) * qk::kInter * 2, 0u);
  g.k.arg_ptr(0, x.ptr());
  g.k.arg_ptr(1, s.hdr.ptr());
  g.k.arg_ptr(2, s.row_tok.ptr());
  g.k.arg_ptr(3, xg.ptr());
  const void* na[8] = {s.items.ptr(), xg.ptr(), W.w(false), W.shared.ptr(), ha.ptr(), x.ptr(), s.hdr.ptr(), d.sig()};
  for (uint32_t i = 0; i < 8; ++i) gu.k.arg_ptr(i, na[i]);
  const void* ia[7] = {s.items.ptr(), x.ptr(), W.w(false), W.shared.ptr(), hb.ptr(), s.row_tok.ptr(), d.sig()};
  for (uint32_t i = 0; i < 7; ++i) ix.k.arg_ptr(i, ia[i]);
  d.run([&](l0::CmdList& l) {
    l.launch(g.k, R);
    l.launch(gu.k, NG / wgn, ib);
  });
  d.run([&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
  const uint32_t Rs = s.h[qk::pf_hdr::kSharedRow], inter = qk::kInter;
  const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(Rs + C) * inter), b = d.read<uint16_t>(hb, size_t(Rs + C) * inter);
  size_t bad = 0;
  for (size_t r = 0; r < size_t(Rs) + C; ++r) bad += std::memcmp(&a[r * inter], &b[r * inter], inter * 2) != 0;
  std::printf("   _AIX at C %u: %zu of %u rows differ from the gathered form\n", C, bad, Rs + C);
  CHECK_EQ(bad, size_t(0));
  time_pair(d, "one card C 4096 gather + _SHX vs _AIX",
            [&](l0::CmdList& l) {
              l.launch(g.k, R);
              l.launch(gu.k, NG / wgn, ib);
            },
            [&](l0::CmdList& l) { l.launch(ix.k, NG / 256, ib); });
}

// ---- 3. the combines ---------------------------------------------------------------------------------------------
void combines(Dev& d, const l0::Mem& rt, const Sorted& s, bool timing) {
  const uint32_t C = kC, R = tmax_of(C) * kTm;
  {
    const l0::Mem y = d.up(random_bf16(size_t(R) * kD, -1.f, 1.f, 400));
    l0::Mem oa = d.filled(size_t(C) * kD * 2, 0u), ob = d.filled(size_t(C) * kD * 2, 0u);
    K o(d, qk::pf_moe_variant() + "_C1", "q4_pf_moe_combine", 256), n(d, qk::pf_moe_variant(), "q4_pf_moe_combine", 64);
    for (K* k : {&o, &n}) {
      k->k.arg_ptr(0, rt.ptr());
      k->k.arg_ptr(1, s.hdr.ptr());
      k->k.arg_ptr(2, s.pair_row.ptr());
      k->k.arg_ptr(3, y.ptr());
      k->k.arg(5, C);
    }
    o.k.arg_ptr(4, oa.ptr());
    n.k.arg_ptr(4, ob.ptr());
    d.run([&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); });
    d.run([&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
    const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * kD), b = d.read<uint16_t>(ob, size_t(C) * kD);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    std::printf("3. q4_pf_moe_combine C %u: %zu of %zu words differ from the one-column form; spill %u B\n", C, bad,
                a.size(), n.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
    CHECK_EQ(n.spill(), 0u);
    if (timing)
      time_pair(d, "q4_pf_moe_combine C 2048", [&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); },
                [&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
  }
  {
    const l0::Mem y = d.up(random_bf16(size_t(R) * kD, -3.f, 3.f, 500));
    l0::Mem oa = d.filled(size_t(C) * kD * 2, 0u), ob = d.filled(size_t(C) * kD * 2, 0u);
    K o(d, qk::tp_pf_combine_variant() + "_C1", "q4_pf_moe_combine_tp", 256),
        n(d, qk::tp_pf_combine_variant(), "q4_pf_moe_combine_tp", 64);
    for (K* k : {&o, &n}) {
      k->k.arg_ptr(0, rt.ptr());
      k->k.arg_ptr(1, s.hdr.ptr());
      k->k.arg_ptr(2, s.pair_row.ptr());
      k->k.arg_ptr(3, y.ptr());
      k->k.arg(5, C);
    }
    o.k.arg_ptr(4, oa.ptr());
    n.k.arg_ptr(4, ob.ptr());
    d.run([&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); });
    d.run([&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
    const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * kD), b = d.read<uint16_t>(ob, size_t(C) * kD);
    size_t bad = 0;
    for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
    std::printf("   q4_pf_moe_combine_tp C %u: %zu of %zu words differ from the one-column form; spill %u B\n", C, bad,
                a.size(), n.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
    CHECK_EQ(n.spill(), 0u);
    if (timing)
      time_pair(d, "q4_pf_moe_combine_tp C 2048 (tp card)", [&](l0::CmdList& l) { l.launch(o.k, kD / 256, C); },
                [&](l0::CmdList& l) { l.launch(n.k, kD / qk::kPfCombineCols, C); });
  }
}

// ---- 4. the downs on the register plan -----------------------------------------------------------------------------
// One card's bf16 down 640 x 2560 and a tp card's 320 x 2560 (direct) against their _DB twins over the same
// h rows (random bf16; every sorted row of the chunk) - every output word.
void downs(Dev& d, const Sorted& s, bool timing) {
  const uint32_t C = kC, R = tmax_of(C) * kTm, ib = items_of(C), wgn = kernels::pf_moe::kQ4WgN;
  for (bool tp : {false, true}) {
    const uint32_t inter = tp ? qk::kTpInter : qk::kInter, ob = 2;
    const Weights W(d, inter, kD, tp ? 310 : 210);
    const l0::Mem h = d.up(random_bf16(size_t(R) * inter, -1.f, 1.f, tp ? 710 : 700));
    {
      const std::string vn = tp ? qk::tp_pf_moe_dn_variant(false) : kernels::pf_moe_q4gemm_variant(inter, kD, false);
      K o(d, vn + "_DB", "pf_moe_q4gemm", wgn / 2), n(d, vn, "pf_moe_q4gemm", wgn / 2);
      l0::Mem ya = d.filled(size_t(R) * kD * ob, 0u), yb = d.filled(size_t(R) * kD * ob, 0u);
      const void* args[4] = {s.items.ptr(), h.ptr(), W.w(false), W.shared.ptr()};
      for (uint32_t i = 0; i < 4; ++i) {
        o.k.arg_ptr(i, args[i]);
        n.k.arg_ptr(i, args[i]);
      }
      o.k.arg_ptr(4, ya.ptr());
      n.k.arg_ptr(4, yb.ptr());
      d.run([&](l0::CmdList& l) { l.launch(o.k, kD / wgn, ib); });
      d.run([&](l0::CmdList& l) { l.launch(n.k, kD / wgn, ib); });
      const std::vector<uint32_t> a = d.read<uint32_t>(ya, size_t(R) * kD * ob / 4),
                                  b = d.read<uint32_t>(yb, size_t(R) * kD * ob / 4);
      size_t bad = 0;
      for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
      std::printf("4. %s: %zu of %zu words differ from the _DB twin; spill %u B (_DB %u B)\n", vn.c_str(), bad, a.size(),
                  n.spill(), o.spill());
      CHECK_EQ(bad, size_t(0));
      CHECK(std::any_of(a.begin(), a.end(), [](uint32_t v) { return v != 0; }));
      CHECK_EQ(n.spill(), 0u);
      if (timing) {
        const std::string what = std::string(tp ? "tp card" : "one card") + " down register plan";
        time_pair(d, what.c_str(), [&](l0::CmdList& l) { l.launch(o.k, kD / wgn, ib); },
                  [&](l0::CmdList& l) { l.launch(n.k, kD / wgn, ib); });
      }
    }
  }
}
// ---- --q4m ------------------------------------------------------------------------------------------------------
// The one-card expert GEMMs at a 4096-row chunk, Qwen4-35B-A3B's (hidden 2048, inter 512, 256 experts top 8) and
// Flash-Next's (2560, 640, 512 top 10), each with its shared expert: the bound gate||up (_AIX) and down against their
// _CVT0 builds (pf_moe_q4gemm.cl Q4_CVT 0, the other int4 conversion) on the same random int4 blocks and bf16
// rows - every output word, and the time (A then B, twice), TFLOP/s over the useful rows. Routes: random top-k, then
// even (token t's slot j to expert (k t + j) mod E: Qwen4-35B-A3B's 128 rows an expert, no padded row); the host sort's
// 64-row items.
void q4m(Dev& d, const moe_ref::Shape& sh, uint32_t gu_wg, bool even) {
  constexpr uint32_t C = 4096;
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    if (!even) std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j)
      routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = even ? (TK * t + j) % E : ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  uint32_t computed = 0, half = 0;
  for (size_t j = 0; j < it.size(); j += 4) {
    computed += it[j + 2];
    half += it[j + 2] == 32;
  }
  const double useful = double(C) * (TK + 1);
  std::printf("hidden %u, inter %u, %u experts top %u, C %u, %s routes: %.0f useful rows, %u computed, %zu items (%u "
              "of 32 rows)\n", D, I, E, TK, C, even ? "even" : "random", useful, computed, it.size() / 4, half);
  const uint32_t rows = st.rows_used(), n_it = uint32_t(it.size() / 4);
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43)), h = d.up(random_bf16(size_t(rows) * I, -1.0f, 1.0f, 44));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  l0::Mem oa = d.filled(size_t(rows) * D * 2, 0u), ob = d.filled(size_t(rows) * D * 2, 0u);
  for (const bool gu : {true, false}) {
    const std::string v = gu ? kernels::pf_moe_q4gemm_variant(D, NG, true) + "_AIX" : kernels::pf_moe_q4gemm_variant(I, D, false);
    const uint32_t wg = gu ? gu_wg : 128, gx = gu ? NG / (2 * gu_wg) : D / 256, K_ = gu ? D : I, N_ = gu ? NG : D;
    K a(d, v + "_CVT0", "pf_moe_q4gemm", wg), b(d, v, "pf_moe_q4gemm", wg);
    for (K* k : {&a, &b}) {
      const l0::Mem& out = k == &a ? oa : ob;
      if (gu) {
        const void* arg[] = {items.ptr(), x.ptr(), wgu.ptr(), wgu.as<uint32_t>() + E * sh.gate_up_words(), out.ptr(),
                             row_tok.ptr(), d.sig()};
        for (uint32_t i = 0; i < std::size(arg); ++i) k->k.arg_ptr(i, arg[i]);
      } else {
        const void* arg[] = {items.ptr(), h.ptr(), wdn.ptr(), wdn.as<uint32_t>() + E * sh.down_words(), out.ptr()};
        for (uint32_t i = 0; i < std::size(arg); ++i) k->k.arg_ptr(i, arg[i]);
      }
    }
    d.run([&](l0::CmdList& l) { l.launch(a.k, gx, n_it); });
    d.run([&](l0::CmdList& l) { l.launch(b.k, gx, n_it); });
    const size_t n = size_t(rows) * (gu ? I : D);
    const std::vector<uint16_t> va = d.read<uint16_t>(oa, n), vb = d.read<uint16_t>(ob, n);
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i) bad += va[i] != vb[i];
    double ta = 0, tb = 0;
    for (int r = 0; r < 2; ++r) {
      ta += d.time([&](l0::CmdList& l) { l.launch(a.k, gx, n_it); }) / 2;
      tb += d.time([&](l0::CmdList& l) { l.launch(b.k, gx, n_it); }) / 2;
    }
    const auto tf = [&](double us) { return useful * K_ * N_ * 2 / (us * 1e-6) / 1e12; };
    std::printf("  %-40s %7.1f us (%5.1f TFLOP/s) against _CVT0 %7.1f us (%5.1f): x%.3f; %zu of %zu words differ; "
                "spill %u B\n", v.c_str(), tb, tf(tb), ta, tf(ta), tb / ta, bad, n, b.spill());
    CHECK_EQ(bad, size_t(0));
  }
}

// ---- --moe-i8 ---------------------------------------------------------------------------------------------------
// The int8 pass's experts on the int8 DPAS (pf_moe_i8.cl) against the bf16 pass's, through the expert tier's table
// row, random top-k routes, at C rows: A the bf16 gate||up (from kQ4AixMinRows rows the walk's _AIX binary where it
// is built, else q4_pf_gather_routed + the _SHX binary) and down; B pf_moe_i8_quant + pf_moe_i8_gu writing bf16 h +
// the bf16 down; C pf_moe_i8_quant + pf_moe_i8_gu writing int8 h + pf_moe_i8_dn. The time of each sequence (interleaved
// pairs after a warm-up round), and B's and C's down rows against A's: the median and worst row cosine, the relL2.
// A tp card's down runs over every row here (the walk's combine down past 1024 rows is the same in A and C).
void moe_i8(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tp) {
  if (tp) sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)   // the scan pads NONE to a multiple of WGM (the i8 kernels pair items)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), RT = T * kTm, rows = st.rows_used();
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  std::vector<uint64_t> rg(E), rd(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
    rd[e] = reinterpret_cast<uint64_t>(wdn.as<uint32_t>() + size_t(e) * sh.down_words());
  }
  const l0::Mem tg = d.up(rg), td = d.up(rd);
  const void* gsh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  const void* dsh = wdn.as<uint32_t>() + size_t(E) * sh.down_words();
  l0::Mem xq = d.filled(size_t(C) * (D + G * 4), 0u), xg = d.filled(size_t(RT) * D * 2, 0u),
          h = d.filled(size_t(RT) * I * 2, 0u), hq = d.filled(size_t(RT) * I + size_t(RT) * (I / 64) * 4, 0u);
  l0::Mem ya = d.filled(size_t(RT) * D * 2, 0u), yb = d.filled(size_t(RT) * D * 2, 0u), yc = d.filled(size_t(RT) * D * 2, 0u);
  void* xs = xq.as<uint8_t>() + size_t(C) * D;
  void* hs = hq.as<uint8_t>() + size_t(RT) * I;
  const bool aix = C >= kernels::pf_moe::kQ4AixMinRows && (tp ? qk::tp_pf_moe_gu_aix(qs) : qk::pf_moe_gu_aix(qs));
  const uint32_t wgn = tp ? qk::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
  const uint32_t aix_cols = tp ? qk::tp_pf_moe_gu_aix_cols(qs) : qk::pf_moe_gu_aix_cols(qs);
  const uint32_t i8wgm = 1, i8wgn = qk::pf_moe_i8_gu_cols(E, NG) / 32;   // the gate||up's geometry (the walk's)
  const uint32_t dnwgm = qk::kPfMoeI8Wgm, dnwgn = qk::kPfMoeI8DnCols / 32;   // the down's
  const std::string sfx = "_K" + std::to_string(D) + "_N" + std::to_string(NG) + "_TBL";
  K quant(d, "pf_moe_i8gu" + sfx, "pf_moe_i8_quant", 64),
      gat(d, qk::pf_moe_variant(qs), "q4_pf_gather_routed", 64),
      gu(d, aix ? (tp ? qk::tp_pf_moe_gu_aix_variant(true, qs) : qk::pf_moe_gu_aix_variant(true, qs))
                : (tp ? qk::tp_pf_moe_gu_variant(true, qs) : qk::pf_moe_gu_variant(true, qs)),
         "pf_moe_q4gemm", aix ? aix_cols / 2 : wgn / 2),
      dn(d, tp ? qk::tp_pf_moe_dn_variant(true, qs) : kernels::pf_moe_q4gemm_variant(I, D, false, true), "pf_moe_q4gemm",
         128),
      gb(d, "pf_moe_i8gu" + sfx, "pf_moe_i8_gu", 0),   // WGR row sub-groups a column block where it has them
      gc(d, "pf_moe_i8gu" + sfx, "pf_moe_i8_gu", 0),
      dc(d, "pf_moe_i8dn_K" + std::to_string(I) + "_N" + std::to_string(D) + "_TBL", "pf_moe_i8_dn", 0);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(quant, {x.ptr(), xq.ptr(), xs});
  quant.k.arg(3, C);
  args(gat, {x.ptr(), hdr.ptr(), row_tok.ptr(), xg.ptr()});
  if (aix)
    args(gu, {items.ptr(), x.ptr(), tg.ptr(), gsh, h.ptr(), row_tok.ptr(), d.sig()});
  else
    args(gu, {items.ptr(), xg.ptr(), tg.ptr(), gsh, h.ptr(), x.ptr(), hdr.ptr(), d.sig()});
  args(dn, {items.ptr(), h.ptr(), td.ptr(), dsh, ya.ptr()});
  for (K* k : {&gb, &gc}) {
    args(*k, {items.ptr(), xq.ptr(), xs, tg.ptr(), gsh, h.ptr(), hq.ptr(), hs, row_tok.ptr()});
    k->k.arg(9, k == &gb ? 2u : 0u);
    k->k.arg_ptr(10, d.sig());
  }
  args(dc, {items.ptr(), hq.ptr(), hs, td.ptr(), dsh, yc.ptr()});
  for (K* k : {&gu, &dn, &gb, &gc, &dc}) k->k.indirect_host();
  const uint32_t gx = aix ? NG / aix_cols : NG / wgn;
  const auto a_gu = [&](l0::CmdList& l) {
    if (!aix) l.launch(gat.k, T * kTm);
    l.launch(gu.k, gx, n_it);
  };
  const auto a_dn = [&](l0::CmdList& l) { l.launch(dn.k, D / 256, n_it); };
  const uint32_t i8y = (n_it + i8wgm - 1) / i8wgm;   // the gate||up's grid y: items / its WGM
  const uint32_t dny = (n_it + dnwgm - 1) / dnwgm;   // the down's grid y: items / its WGM
  const auto b_gu = [&](l0::CmdList& l) {
    l.launch(quant.k, (C + 3) / 4);
    l.launch(gb.k, NG / (32 * i8wgn), i8y);
  };
  const auto c_gu = [&](l0::CmdList& l) {
    l.launch(quant.k, (C + 3) / 4);
    l.launch(gc.k, NG / (32 * i8wgn), i8y);
  };
  const auto c_dn = [&](l0::CmdList& l) { l.launch(dc.k, D / (32 * dnwgn), dny); };
  d.run([&](l0::CmdList& l) { a_gu(l); a_dn(l); });
  const std::vector<uint16_t> va = d.read<uint16_t>(ya, size_t(RT) * D);
  d.run([&](l0::CmdList& l) { b_gu(l); });
  dn.k.arg_ptr(4, yb.ptr());
  d.run([&](l0::CmdList& l) { a_dn(l); });
  dn.k.arg_ptr(4, ya.ptr());
  const std::vector<uint16_t> vb = d.read<uint16_t>(yb, size_t(RT) * D);
  d.run([&](l0::CmdList& l) { c_gu(l); c_dn(l); });
  const std::vector<uint16_t> vc = d.read<uint16_t>(yc, size_t(RT) * D);
  const auto cmp = [&](const std::vector<uint16_t>& v, double& med, double& worst, double& rel) {
    std::vector<double> cs;
    double num = 0, den = 0;
    for (uint32_t r = 0; r < rows; ++r) {
      if (st.row_tok[r] == pf_moe_ref::kNone) continue;
      double ab = 0, aa = 0, bb = 0;
      for (uint32_t c = 0; c < D; ++c) {
        const double p = common::bf16_to_f32(va[size_t(r) * D + c]), q = common::bf16_to_f32(v[size_t(r) * D + c]);
        ab += p * q;
        aa += p * p;
        bb += q * q;
        num += (p - q) * (p - q);
      }
      den += aa;
      if (aa > 0 && bb > 0) cs.push_back(ab / std::sqrt(aa * bb));
    }
    std::sort(cs.begin(), cs.end());
    med = cs.empty() ? 0 : cs[cs.size() / 2];
    worst = cs.empty() ? 0 : cs.front();
    rel = den > 0 ? std::sqrt(num / den) : 0;
  };
  double mb, wb, rb, mc, wc, rc;
  cmp(vb, mb, wb, rb);
  cmp(vc, mc, wc, rc);
  std::printf("%s%s C %u (%u items, %s): B int8 gate||up, bf16 h: row cosine median %.6f worst %.6f relL2 %.4f; "
              "C int8 h + int8 down: median %.6f worst %.6f relL2 %.4f; spill gu %u dn %u B\n",
              qs.name, tp ? " tp card" : "", C, n_it, aix ? "_AIX" : "gather + _SHX", mb, wb, rb, mc, wc, rc,
              gc.spill(), dc.spill());
  CHECK(mc > 0.99);
  time_pair(d, "gate||up: bf16 (A) against int8, bf16 h (B)", a_gu, b_gu);
  time_pair(d, "gate||up: bf16 (A) against int8, int8 h (C)", a_gu, c_gu);
  time_pair(d, "down: bf16 (A) against int8 (C)", a_dn, c_dn);
  time_pair(d, "gate||up + down: A against C", [&](l0::CmdList& l) { a_gu(l); a_dn(l); },
            [&](l0::CmdList& l) { c_gu(l); c_dn(l); });
  std::printf("    pf_moe_i8_quant %8.1f us\n", d.time([&](l0::CmdList& l) { l.launch(quant.k, (C + 3) / 4); }));
}

// ---- --moe-i8-x3 ------------------------------------------------------------------------------------------------
// An int3 layer's int8 experts (pf_moe_i8.cl EXP_BITS 3, the _X3 binaries of a tp card: Flash-Next's 2560 x 640 and
// 320 x 2560) against the int4 forms, direct and _TBL, random top-k routes at C rows. The routed blocks are int4
// blocks whose nibbles are all code + 4 and the same tiles as int3 (the planes q4_exp3.h reads, the scales unchanged);
// the shared block int4 in both. x_rot is a second random x (the rotation itself is checked in qwen4exp_kernels_test):
//   gate||up  _X3 (xq of x, xqr of x_rot, bf16 h every row) against the int4 binary's bf16 h, a routed item's rows
//             over x_rot's int8, the shared item's over x's - every word
//   hquant    pf_moe_i8_hquant of that h against the int4 gate||up's own int8 epilogue (hq and the hs scales) over
//             the same rows - every byte and scale
//   down      _X3 against the int4 binary over the same int8 h - every word
// `time` adds each kernel's time, int4 (old) against int3 (new), and pf_moe_i8_hquant's.
void i8x3_tile3s(const uint32_t* b4, size_t n, uint32_t* b3) {   // b3 zeroed, n tiles
  for (size_t t = 0; t < n; ++t) {
    const uint32_t* s = b4 + t * 136;
    uint32_t* o = b3 + t * 104;
    for (uint32_t lane = 0; lane < 16; ++lane)
      for (uint32_t j = 0; j < 8; ++j)
        for (uint32_t p = 0; p < 8; ++p) {
          const uint32_t code = ((s[j * 16 + lane] >> (4 * p)) & 15u) - 4u;
          o[(j / 2) * 16 + lane] |= (code & 3u) << (4 * p + 2 * (j % 2));
          o[64 + (j / 4) * 16 + lane] |= (code >> 2) << (4 * p + j % 4);
        }
    std::copy(s + 128, s + 136, o + 96);
  }
}
void moe_i8_x3(Dev& d, uint32_t C, bool time) {
  moe_ref::Shape sh{kE, kK, kD, qk::tp_inter(qk::kFlashNext), kRn};
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64, HG = I / 64;
  std::mt19937 rng(C + 7);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), RT = pf_moe_ref::tmax(sh, C) * kTm;
  std::vector<int8_t> kind(RT, -1);   // a row's item: 1 the shared expert's, 0 a routed one's, -1 none
  for (uint32_t i = 0; i < n_it; ++i)
    if (it[4 * i] != pf_moe_ref::kNone)
      for (uint32_t r = 0; r < it[4 * i + 2]; ++r) kind[it[4 * i + 1] + r] = it[4 * i] == E ? 1 : 0;
  const size_t gw = sh.gate_up_words(), dw = sh.down_words(), gw3 = gw / 136 * 104, dw3 = dw / 136 * 104;
  std::vector<uint32_t> g4 = random_blocks(gw * (E + 1), 4201), d4 = random_blocks(dw * (E + 1), 4202);
  for (std::vector<uint32_t>* v : {&g4, &d4})   // the routed blocks' nibbles code + 4 (code 0 .. 7)
    for (size_t t = 0; t < (v == &g4 ? gw : dw) * E / 136; ++t)
      for (int i = 0; i < 128; ++i) (*v)[t * 136 + i] = ((*v)[t * 136 + i] & 0x77777777u) + 0x44444444u;
  std::vector<uint32_t> g3(gw3 * E, 0u), d3(dw3 * E, 0u);
  i8x3_tile3s(g4.data(), gw * E / 136, g3.data());
  i8x3_tile3s(d4.data(), dw * E / 136, d3.data());
  const l0::Mem wg4 = d.up(g4), wd4 = d.up(d4), wg3 = d.up(g3), wd3 = d.up(d3);
  std::vector<uint64_t> rg4(E), rd4(E), rg3(E), rd3(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg4[e] = reinterpret_cast<uint64_t>(wg4.as<uint32_t>() + e * gw);
    rd4[e] = reinterpret_cast<uint64_t>(wd4.as<uint32_t>() + e * dw);
    rg3[e] = reinterpret_cast<uint64_t>(wg3.as<uint32_t>() + e * gw3);
    rd3[e] = reinterpret_cast<uint64_t>(wd3.as<uint32_t>() + e * dw3);
  }
  const l0::Mem tg4 = d.up(rg4), td4 = d.up(rd4), tg3 = d.up(rg3), td3 = d.up(rd3);
  const void* gsh = wg4.as<uint32_t>() + E * gw;
  const void* dsh = wd4.as<uint32_t>() + E * dw;
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 44)), xr = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 45));
  const size_t xqb = size_t(C) * (D + G * 4), hqb = size_t(RT) * (I + HG * 4);
  l0::Mem xq = d.filled(xqb, 0u), xqr = d.filled(xqb, 0u);
  l0::Mem h3 = d.filled(size_t(RT) * I * 2, 0u), ha = d.filled(size_t(RT) * I * 2, 0u), hb = d.filled(size_t(RT) * I * 2, 0u);
  l0::Mem hq3 = d.filled(hqb, 0u), hqa = d.filled(hqb, 0u), hqb_ = d.filled(hqb, 0u);
  l0::Mem y3 = d.filled(size_t(RT) * D * 2, 0u), y4 = d.filled(size_t(RT) * D * 2, 0u);
  const auto xs = [&](l0::Mem& m) { return static_cast<void*>(m.as<uint8_t>() + size_t(C) * D); };
  const auto hs = [&](l0::Mem& m) { return static_cast<void*>(m.as<uint8_t>() + size_t(RT) * I); };
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  for (const bool tbl : {false, true}) {
    const std::string t = tbl ? "_TBL" : "";
    const std::string gv = "pf_moe_i8gu_K" + std::to_string(D) + "_N" + std::to_string(NG) + t,
                      dv = "pf_moe_i8dn_K" + std::to_string(I) + "_N" + std::to_string(D) + t;
    K quant(d, gv, "pf_moe_i8_quant", 64), g4k(d, gv, "pf_moe_i8_gu", 0), d4k(d, dv, "pf_moe_i8_dn", 0),
        g3k(d, gv + "_X3", "pf_moe_i8_gu", 0), d3k(d, dv + "_X3", "pf_moe_i8_dn", 0),
        hqk(d, gv + "_X3", "pf_moe_i8_hquant", 64);
    const void* W4g = tbl ? tg4.ptr() : wg4.ptr();
    const void* W4d = tbl ? td4.ptr() : wd4.ptr();
    const void* W3g = tbl ? tg3.ptr() : wg3.ptr();
    const void* W3d = tbl ? td3.ptr() : wd3.ptr();
    for (K* k : {&g4k, &d4k, &g3k, &d3k}) k->k.indirect_host();
    const uint32_t gx = NG / qk::pf_moe_i8_gu_cols(E, NG), dx = D / qk::kPfMoeI8DnCols, dy = n_it / qk::kPfMoeI8Wgm;
    const auto q = [&](const l0::Mem& in, l0::Mem& out) {
      args(quant, {in.ptr(), out.ptr(), xs(out)});
      quant.k.arg(3, C);
      d.run([&](l0::CmdList& l) { l.launch(quant.k, (C + 3) / 4); });
    };
    q(x, xq);
    q(xr, xqr);
    // the int4 gate||up over one set of rows: bf16 h (bf16_rows 2) into hh, its own int8 h (0) into hqq
    const auto gu4 = [&](l0::Mem& rows_q, l0::Mem& hh, l0::Mem& hqq) {
      for (const uint32_t mode : {2u, 0u}) {
        args(g4k, {items.ptr(), rows_q.ptr(), xs(rows_q), W4g, gsh, hh.ptr(), hqq.ptr(), hs(hqq), row_tok.ptr()});
        g4k.k.arg(9, mode);
        g4k.k.arg_ptr(10, d.sig());
        d.run([&](l0::CmdList& l) { l.launch(g4k.k, gx, n_it); });
      }
    };
    gu4(xqr, ha, hqa);    // a routed item's rows
    gu4(xq, hb, hqb_);    // the shared item's
    args(g3k, {items.ptr(), xq.ptr(), xs(xq), W3g, gsh, h3.ptr(), hq3.ptr(), hs(hq3), row_tok.ptr()});
    g3k.k.arg(9, 2u);
    g3k.k.arg_ptr(10, d.sig());
    g3k.k.arg_ptr(11, xqr.ptr());
    g3k.k.arg_ptr(12, xs(xqr));
    args(hqk, {h3.ptr(), hq3.ptr(), hs(hq3)});
    hqk.k.arg(3, RT);
    d.run([&](l0::CmdList& l) { l.launch(g3k.k, gx, n_it); });
    d.run([&](l0::CmdList& l) { l.launch(hqk.k, (RT + 3) / 4); });
    const std::vector<uint16_t> v3 = d.read<uint16_t>(h3, size_t(RT) * I), va = d.read<uint16_t>(ha, size_t(RT) * I),
                                vb = d.read<uint16_t>(hb, size_t(RT) * I);
    const std::vector<uint8_t> q3 = d.read<uint8_t>(hq3, hqb), qa = d.read<uint8_t>(hqa, hqb), qb = d.read<uint8_t>(hqb_, hqb);
    size_t bad_h = 0, bad_q = 0, bad_s = 0, n_rows = 0;
    for (uint32_t r = 0; r < RT; ++r) {
      if (kind[r] < 0) continue;
      ++n_rows;
      const std::vector<uint16_t>& vr = kind[r] ? vb : va;
      const std::vector<uint8_t>& qr = kind[r] ? qb : qa;
      for (uint32_t c = 0; c < I; ++c) {
        bad_h += v3[size_t(r) * I + c] != vr[size_t(r) * I + c];
        bad_q += q3[size_t(r) * I + c] != qr[size_t(r) * I + c];
      }
      for (uint32_t g = 0; g < HG; ++g) {
        const size_t o = size_t(RT) * I + ((size_t(r / 8) * HG + g) * 8 + r % 8) * 4;
        bad_s += std::memcmp(&q3[o], &qr[o], 4) != 0;
      }
    }
    // the down over the int3 path's int8 h, both forms
    args(d4k, {items.ptr(), hq3.ptr(), hs(hq3), W4d, dsh, y4.ptr()});
    args(d3k, {items.ptr(), hq3.ptr(), hs(hq3), W3d, dsh, y3.ptr()});
    d.run([&](l0::CmdList& l) { l.launch(d4k.k, dx, dy); });
    d.run([&](l0::CmdList& l) { l.launch(d3k.k, dx, dy); });
    const std::vector<uint16_t> o4 = d.read<uint16_t>(y4, size_t(RT) * D), o3 = d.read<uint16_t>(y3, size_t(RT) * D);
    size_t bad_y = 0;
    for (uint32_t r = 0; r < RT; ++r)
      if (kind[r] >= 0)
        for (uint32_t c = 0; c < D; ++c) bad_y += o3[size_t(r) * D + c] != o4[size_t(r) * D + c];
    std::printf("Flash-Next tp card int3 int8 experts%s C %u (%u items, %zu rows): gate||up h %zu, hquant hq %zu hs %zu, "
                "down %zu words differ; spill gu %u dn %u B\n",
                tbl ? " _TBL" : "", C, n_it, n_rows, bad_h, bad_q, bad_s, bad_y, g3k.spill(), d3k.spill());
    CHECK_EQ(bad_h, size_t(0));
    CHECK_EQ(bad_q, size_t(0));
    CHECK_EQ(bad_s, size_t(0));
    CHECK_EQ(bad_y, size_t(0));
    if (time) {
      // the int4 epilogue's int8 h against the int3 layer's bf16 h + pf_moe_i8_hquant (the rotation between not timed)
      g4k.k.arg(9, 0u);
      time_pair(d, "gate||up: int4 int8 h (old) against int3 bf16 h + hquant (new)",
                [&](l0::CmdList& l) { l.launch(g4k.k, gx, n_it); },
                [&](l0::CmdList& l) {
                  l.launch(g3k.k, gx, n_it);
                  l.launch(hqk.k, (RT + 3) / 4);
                });
      time_pair(d, "down: int4 (old) against int3 (new)", [&](l0::CmdList& l) { l.launch(d4k.k, dx, dy); },
                [&](l0::CmdList& l) { l.launch(d3k.k, dx, dy); });
      std::printf("    pf_moe_i8_hquant %8.1f us\n", d.time([&](l0::CmdList& l) { l.launch(hqk.k, (RT + 3) / 4); }));
    }
  }
}

// ---- --x3-against ----------------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --x3-against <i8|q4gemm> [--rows 512,2048,8192] [--same 1]
// The extra forms of an int3 layer's prompt-pass experts on a Flash-Next tp card (extra_<variant>.bin)
// against the plain _X3 binaries, both loaded in one process: i8 the int8 pass's
// pf_moe_i8gu_K2560_N640[_TBL]_X3 (bf16 h and int8 h) and pf_moe_i8dn_K320_N2560[_TBL]_X3; q4gemm the l0 pass's
// pf_moe_q4gemm_K2560_N640_SILU[_TBL]_SHX_X3 and pf_moe_q4gemm_K320_N2560[_TBL]_X3. Random top-k routes at C rows,
// the routed blocks int3 (as --moe-i8-x3), the shared one int4: every byte of every output buffer equal, then each
// kernel timed A (plain) B (form), B A ... (medians of 15 pairs after a warm-up). --same 1 runs B on A's binary: the
// identical-binary row, 1.00 within 1 %. A variant without a form runs its plain binary on both arms ("no form");
// exit 77 where neither of a pair has one.
int x3_against(Dev& d, bool q4, uint32_t C, bool same) {
  moe_ref::Shape sh{kE, kK, kD, qk::tp_inter(qk::kFlashNext), kRn};
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64, HG = I / 64;
  std::mt19937 rng(C + 11);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), RT = pf_moe_ref::tmax(sh, C) * kTm;
  const size_t gw = sh.gate_up_words(), dw = sh.down_words(), gw3 = gw / 136 * 104, dw3 = dw / 136 * 104;
  std::vector<uint32_t> g4 = random_blocks(gw * (E + 1), 4301), d4 = random_blocks(dw * (E + 1), 4302);
  for (std::vector<uint32_t>* v : {&g4, &d4})   // the routed blocks' nibbles code + 4 (code 0 .. 7)
    for (size_t t = 0; t < (v == &g4 ? gw : dw) * E / 136; ++t)
      for (int i = 0; i < 128; ++i) (*v)[t * 136 + i] = ((*v)[t * 136 + i] & 0x77777777u) + 0x44444444u;
  std::vector<uint32_t> g3(gw3 * E, 0u), d3(dw3 * E, 0u);
  i8x3_tile3s(g4.data(), gw * E / 136, g3.data());
  i8x3_tile3s(d4.data(), dw * E / 136, d3.data());
  const l0::Mem wg4 = d.up(g4), wd4 = d.up(d4), wg3 = d.up(g3), wd3 = d.up(d3);
  std::vector<uint64_t> rg3(E), rd3(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg3[e] = reinterpret_cast<uint64_t>(wg3.as<uint32_t>() + e * gw3);
    rd3[e] = reinterpret_cast<uint64_t>(wd3.as<uint32_t>() + e * dw3);
  }
  const l0::Mem tg3 = d.up(rg3), td3 = d.up(rd3);
  const void* gsh = wg4.as<uint32_t>() + E * gw;
  const void* dsh = wd4.as<uint32_t>() + E * dw;
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 46)), xr = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 47));
  const auto cmp = [&](const l0::Mem& a, const l0::Mem& b) {
    const std::vector<uint8_t> p = d.read<uint8_t>(a, a.size()), q = d.read<uint8_t>(b, b.size());
    size_t n = 0;
    for (size_t i = 0; i < p.size(); ++i) n += p[i] != q[i];
    return n;
  };
  const auto written = [&](const l0::Mem& a) {   // a buffer the kernel wrote (filled with 0 before)
    const std::vector<uint8_t> p = d.read<uint8_t>(a, a.size());
    return std::any_of(p.begin(), p.end(), [](uint8_t b) { return b != 0; });
  };
  const auto group_x = [](K& k, uint32_t N) {   // N / (2 x the work-group's lanes) groups
    ze_kernel_properties_t kp{};
    kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
    zeKernelGetProperties(k.k.handle(), &kp);
    return N / (2 * kp.requiredGroupSizeX);
  };
  for (const bool tbl : {false, true}) {
    const std::string t = tbl ? "_TBL" : "";
    const std::string gv = q4 ? "pf_moe_q4gemm_K2560_N640_SILU" + t + "_SHX_X3" : "pf_moe_i8gu_K2560_N640" + t + "_X3",
                      dv = q4 ? "pf_moe_q4gemm_K320_N2560" + t + "_X3" : "pf_moe_i8dn_K320_N2560" + t + "_X3";
    const std::string& dir = kernels::kernel_dir();
    const auto has = [&](const std::string& v) { return std::ifstream(dir + "/extra_" + v + ".bin").good(); };
    if (!has(gv) && !has(dv)) {
      std::printf("SKIP: neither extra_%s.bin nor extra_%s.bin is built\n", gv.c_str(), dv.c_str());
      return 77;
    }
    // B a variant's form where it has one (a variant without reads its plain binary twice: its row 1.00)
    const auto file = [&](const std::string& v, int a) {
      return dir + "/" + (a == 1 && !same && has(v) ? "extra_" : "") + v + ".bin";
    };
    const char* gf = !same && has(gv) ? "" : " (no form)";
    const char* df = !same && has(dv) ? "" : " (no form)";
    const char* ge = q4 ? "pf_moe_q4gemm" : "pf_moe_i8_gu";
    const char* de = q4 ? "pf_moe_q4gemm" : "pf_moe_i8_dn";
    K gk[2] = {K(d, gv, ge, 0, file(gv, 0)), K(d, gv, ge, 0, file(gv, 1))};
    K dk[2] = {K(d, dv, de, 0, file(dv, 0)), K(d, dv, de, 0, file(dv, 1))};
    for (int a = 0; a < 2; ++a) {
      gk[a].k.indirect_host();
      dk[a].k.indirect_host();
    }
    // the int8 forms' grids as --moe-i8-x3's (row and item sub-groups a work-group); a q4gemm sub-group 32 columns
    const uint32_t gx = q4 ? group_x(gk[0], NG) : NG / qk::pf_moe_i8_gu_cols(E, NG),
                   dx = q4 ? group_x(dk[0], D) : D / qk::kPfMoeI8DnCols;
    const void* W3g = tbl ? tg3.ptr() : wg3.ptr();
    const void* W3d = tbl ? td3.ptr() : wd3.ptr();
    size_t differ = 0;
    if (q4) {
      // gate||up: the routed rows from xg (the gather's, x_rot's), the shared expert's from x through hdr; down over h
      const l0::Mem xg = d.up(random_bf16(size_t(RT) * D, -1.0f, 1.0f, 48)), h = d.up(random_bf16(size_t(RT) * I, -1.0f, 1.0f, 49));
      l0::Mem ho[2] = {d.filled(size_t(RT) * I * 2, 0u), d.filled(size_t(RT) * I * 2, 0u)},
              yo[2] = {d.filled(size_t(RT) * D * 2, 0u), d.filled(size_t(RT) * D * 2, 0u)};
      for (int a = 0; a < 2; ++a) {
        const void* ga[8] = {items.ptr(), xg.ptr(), W3g, gsh, ho[a].ptr(), x.ptr(), hdr.ptr(), d.sig()};
        for (uint32_t i = 0; i < 8; ++i) gk[a].k.arg_ptr(i, ga[i]);
        const void* da[5] = {items.ptr(), h.ptr(), W3d, dsh, yo[a].ptr()};
        for (uint32_t i = 0; i < 5; ++i) dk[a].k.arg_ptr(i, da[i]);
        d.run([&](l0::CmdList& l) {
          l.launch(gk[a].k, gx, n_it);
          l.launch(dk[a].k, dx, n_it);
        });
      }
      differ = cmp(ho[0], ho[1]) + cmp(yo[0], yo[1]);
      CHECK(written(ho[0]) && written(yo[0]));
      const Dev::Pair pg = d.time_pair([&](l0::CmdList& l) { l.launch(gk[0].k, gx, n_it); },
                                       [&](l0::CmdList& l) { l.launch(gk[1].k, gx, n_it); });
      const Dev::Pair pd = d.time_pair([&](l0::CmdList& l) { l.launch(dk[0].k, dx, n_it); },
                                       [&](l0::CmdList& l) { l.launch(dk[1].k, dx, n_it); });
      std::printf("q4gemm _X3%s C %u (%u items)%s: %zu bytes differ (h, down); gate||up%s %.1f -> %.1f us (%.3fx), "
                  "down%s %.1f -> %.1f us (%.3fx); spill gu %u -> %u, dn %u -> %u B\n",
                  t.c_str(), C, n_it, same ? " same binary" : "", differ, gf, pg.a, pg.b, pg.ratio, df, pd.a, pd.b,
                  pd.ratio, gk[0].spill(), gk[1].spill(), dk[0].spill(), dk[1].spill());
    } else {
      K quant(d, gv, "pf_moe_i8_quant", 64, file(gv, 0));
      const size_t xqb = size_t(C) * (D + G * 4), hqb = size_t(RT) * (I + HG * 4);
      l0::Mem xq = d.filled(xqb, 0u), xqr = d.filled(xqb, 0u);
      const auto xs = [&](l0::Mem& m) { return static_cast<void*>(m.as<uint8_t>() + size_t(C) * D); };
      const auto hs = [&](l0::Mem& m) { return static_cast<void*>(m.as<uint8_t>() + size_t(RT) * I); };
      for (l0::Mem* m : {&xq, &xqr}) {
        quant.k.arg_ptr(0, (m == &xq ? x : xr).ptr());
        quant.k.arg_ptr(1, m->ptr());
        quant.k.arg_ptr(2, xs(*m));
        quant.k.arg(3, C);
        d.run([&](l0::CmdList& l) { l.launch(quant.k, (C + 3) / 4); });
      }
      l0::Mem ho[2] = {d.filled(size_t(RT) * I * 2, 0u), d.filled(size_t(RT) * I * 2, 0u)},
              hq[2] = {d.filled(hqb, 0u), d.filled(hqb, 0u)},
              yo[2] = {d.filled(size_t(RT) * D * 2, 0u), d.filled(size_t(RT) * D * 2, 0u)};
      for (int a = 0; a < 2; ++a) {
        const void* ga[9] = {items.ptr(), xq.ptr(), xs(xq), W3g, gsh, ho[a].ptr(), hq[a].ptr(), hs(hq[a]), row_tok.ptr()};
        for (uint32_t i = 0; i < 9; ++i) gk[a].k.arg_ptr(i, ga[i]);
        gk[a].k.arg_ptr(10, d.sig());
        gk[a].k.arg_ptr(11, xqr.ptr());
        gk[a].k.arg_ptr(12, xs(xqr));
        for (const uint32_t mode : {0u, 2u}) {   // int8 h and its scales, then bf16 h (an int3 layer's)
          gk[a].k.arg(9, mode);
          d.run([&](l0::CmdList& l) { l.launch(gk[a].k, gx, n_it); });
        }
      }
      // the down over arm A's int8 h, both arms
      for (int a = 0; a < 2; ++a) {
        const void* da[6] = {items.ptr(), hq[0].ptr(), hs(hq[0]), W3d, dsh, yo[a].ptr()};
        for (uint32_t i = 0; i < 6; ++i) dk[a].k.arg_ptr(i, da[i]);
        d.run([&](l0::CmdList& l) { l.launch(dk[a].k, dx, n_it / qk::kPfMoeI8Wgm); });
      }
      differ = cmp(ho[0], ho[1]) + cmp(hq[0], hq[1]) + cmp(yo[0], yo[1]);
      CHECK(written(ho[0]) && written(hq[0]) && written(yo[0]));
      const Dev::Pair pg = d.time_pair([&](l0::CmdList& l) { l.launch(gk[0].k, gx, n_it); },
                                       [&](l0::CmdList& l) { l.launch(gk[1].k, gx, n_it); });
      const Dev::Pair pd = d.time_pair([&](l0::CmdList& l) { l.launch(dk[0].k, dx, n_it / qk::kPfMoeI8Wgm); },
                                       [&](l0::CmdList& l) { l.launch(dk[1].k, dx, n_it / qk::kPfMoeI8Wgm); });
      std::printf("i8 _X3%s C %u (%u items)%s: %zu bytes differ (bf16 h, int8 h + hs, down); gate||up%s %.1f -> %.1f "
                  "us (%.3fx), down%s %.1f -> %.1f us (%.3fx); spill gu %u -> %u, dn %u -> %u B\n",
                  t.c_str(), C, n_it, same ? " same binary" : "", differ, gf, pg.a, pg.b, pg.ratio, df, pd.a, pd.b,
                  pd.ratio, gk[0].spill(), gk[1].spill(), dk[0].spill(), dk[1].spill());
    }
    CHECK_EQ(differ, size_t(0));
  }
  return 0;
}

// ---- --form-against --------------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --form-against [--rows 2048,4096,8192] [--shapes q4m,fn,q4m-tp,fn-tp] [--same 1] [--b-dir D]
// The extra forms of the l0 pass's int4 expert GEMMs (extra_<variant>.bin) against
// the plain binaries, both loaded in one process: the gate||up (_SHX: the routed rows gathered, the shared expert's
// from x; _AIX where the shape has it: every row from x through the sort's row table) and the down, direct and _TBL,
// one card's and a tp card's shapes. Random top-k routes at C rows: every byte of the output buffer equal, then the
// kernel timed A (plain) B (form), B A ... (medians of 15 pairs after a warm-up). --same 1 runs B on A's binary: the
// identical-binary row, 1.00 within 1 %. --b-dir takes the forms from another directory (<D>/<variant>.bin: a form
// built by hand with other defines). A variant without a form is left out (run with --same 1); exit 77 where no
// variant of the asked shapes has one.
int form_against(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tp, bool same,
                 const std::string& b_dir) {
  if (tp) sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I;
  std::mt19937 rng(C + 23);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_it = uint32_t(it.size() / 4), RT = pf_moe_ref::tmax(sh, C) * kTm;
  const size_t gw = sh.gate_up_words(), dw = sh.down_words();
  const l0::Mem wgu = d.up(random_blocks(gw * (E + 1), 4097)), wdn = d.up(random_blocks(dw * (E + 1), 4098));
  std::vector<uint64_t> rg(E), rd(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * gw);
    rd[e] = reinterpret_cast<uint64_t>(wdn.as<uint32_t>() + size_t(e) * dw);
  }
  const l0::Mem tg = d.up(rg), td = d.up(rd);
  const void* gsh = wgu.as<uint32_t>() + size_t(E) * gw;
  const void* dsh = wdn.as<uint32_t>() + size_t(E) * dw;
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43)), xg = d.up(random_bf16(size_t(RT) * D, -1.0f, 1.0f, 48)),
                h = d.up(random_bf16(size_t(RT) * I, -1.0f, 1.0f, 44));
  const std::string& dir = kernels::kernel_dir();
  int ran = 0;
  for (const bool tbl : {false, true}) {
    const std::string g = kernels::pf_moe_q4gemm_variant(D, NG, true, tbl), dn = kernels::pf_moe_q4gemm_variant(I, D, false, tbl);
    const std::pair<std::string, int> vs[3] = {{g + "_SHX", 0}, {g + "_AIX", 1}, {dn, 2}};   // 2: the down
    for (const auto& [v, kind] : vs) {
      const std::string pub = dir + "/" + v + ".bin",
                        form = b_dir.empty() ? dir + "/extra_" + v + ".bin" : b_dir + "/" + v + ".bin";
      if (!std::ifstream(pub).good()) continue;   // a variant this shape does not have
      if (!same && !std::ifstream(form).good()) continue;
      K ka(d, v, "pf_moe_q4gemm", 0, pub), kb(d, v, "pf_moe_q4gemm", 0, same ? pub : form);
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(ka.k.handle(), &kp);
      const uint32_t N = kind == 2 ? D : NG, gx = N / (2 * kp.requiredGroupSizeX);   // a sub-group 32 columns
      const size_t ob = size_t(RT) * (kind == 2 ? D : I) * 2;
      l0::Mem o[2] = {d.filled(ob, 0u), d.filled(ob, 0u)};
      K* ks[2] = {&ka, &kb};
      for (int a = 0; a < 2; ++a) {
        l0::Kernel& k = ks[a]->k;
        if (kind == 0) {
          const void* arg[8] = {items.ptr(), xg.ptr(), tbl ? tg.ptr() : wgu.ptr(), gsh, o[a].ptr(), x.ptr(), hdr.ptr(), d.sig()};
          for (uint32_t i = 0; i < 8; ++i) k.arg_ptr(i, arg[i]);
        } else if (kind == 1) {
          const void* arg[7] = {items.ptr(), x.ptr(), tbl ? tg.ptr() : wgu.ptr(), gsh, o[a].ptr(), row_tok.ptr(), d.sig()};
          for (uint32_t i = 0; i < 7; ++i) k.arg_ptr(i, arg[i]);
        } else {
          const void* arg[5] = {items.ptr(), h.ptr(), tbl ? td.ptr() : wdn.ptr(), dsh, o[a].ptr()};
          for (uint32_t i = 0; i < 5; ++i) k.arg_ptr(i, arg[i]);
        }
        k.indirect_host();
        d.run([&](l0::CmdList& l) { l.launch(k, gx, n_it); });
      }
      const std::vector<uint8_t> p = d.read<uint8_t>(o[0], ob), q = d.read<uint8_t>(o[1], ob);
      size_t differ = 0;
      for (size_t i = 0; i < ob; ++i) differ += p[i] != q[i];
      CHECK(std::any_of(p.begin(), p.end(), [](uint8_t b) { return b != 0; }));
      const Dev::Pair t = d.time_pair([&](l0::CmdList& l) { l.launch(ka.k, gx, n_it); },
                                      [&](l0::CmdList& l) { l.launch(kb.k, gx, n_it); });
      std::printf("%s%s %s C %u (%u items)%s: %zu bytes differ; %.1f -> %.1f us (%.3fx); spill %u -> %u B\n", qs.name,
                  tp ? " tp card" : "", v.c_str(), C, n_it, same ? " same binary" : "", differ, t.a, t.b, t.ratio,
                  ka.spill(), kb.spill());
      CHECK_EQ(differ, size_t(0));
      ++ran;
    }
  }
  return ran ? 0 : 77;
}

// ---- --moe-i8-against -------------------------------------------------------------------------------------------
// qwen4exp_pf_glue_test --moe-i8-against <kernel dir> [--rows 2048,4096,8192] [--shapes q4m,fn,q4m-tp,fn-tp]
//     [--b-dir D] [--a-geom GWGMxGWGNxDWGMxDWGN] [--b-geom ...] [--same 1] [--check 0]
// The int8 experts (pf_moe_i8.cl) of another kernel directory (A: main's binaries) against this
// build's (B), no model load: at C rows, one card's and a tp card's shapes, the int8 h and scales (hq, hs), the bf16 h
// and the down rows must be byte-equal over the sort's item list and over the same list without its last item (the
// other parity of the count: a pair of items whose second is NONE), the quant's xq and xs byte-equal, and the quant,
// the gate||up and the down are timed in turn
// (A B, B A ...: medians of 15 pairs after a warm-up, the median pair's B / A). --b-dir takes B's binaries from
// another directory where it has them (an ablation's), --a-geom / --b-geom set a grid geometry (the gate||up's and
// the down's row and column sub-groups a work-group), --same runs A with B's, --check 0 skips the byte check. A is
// this tree's own kernel dir with --same 1: the identical-binary reading, 1.00 within 1 %. The items are padded with
// NONE to a multiple of kPfMoeI8Wgm as the scan does.
// An arm's grid geometry: the gate||up's and the down's row sub-groups (WGM) and column sub-groups (WGN) a work-group.
// The gate||up's work-group size is its binary's own (WGR row sub-groups an item where it has them).
struct I8Geom {
  uint32_t gwgm, gwgn, dwgm, dwgn;
};
struct I8Opts {
  std::string a_dir, b_dir;   // b_dir empty: this tree's kernels
  bool a_geom_set = false, b_geom_set = false, check = true, same = false;   // same: A runs B's geometry
  I8Geom a_geom{}, b_geom{};
};
void moe_i8_against(Dev& d, const I8Opts& o, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tp) {
  const std::string& dir = o.a_dir;
  if (tp) sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_raw = uint32_t(it.size() / 4);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), RT = T * kTm;
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097)),
                wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4098));
  std::vector<uint64_t> rg(E), rd(E);
  for (uint32_t e = 0; e < E; ++e) {
    rg[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
    rd[e] = reinterpret_cast<uint64_t>(wdn.as<uint32_t>() + size_t(e) * sh.down_words());
  }
  const l0::Mem tg = d.up(rg), td = d.up(rd);
  const void* gsh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  const void* dsh = wdn.as<uint32_t>() + size_t(E) * sh.down_words();
  l0::Mem xq = d.filled(size_t(C) * (D + G * 4), 0u), h[2] = {d.filled(size_t(RT) * I * 2, 0u), d.filled(size_t(RT) * I * 2, 0u)},
          hq[2] = {d.filled(size_t(RT) * I + size_t(RT) * (I / 64) * 4, 0u),
                   d.filled(size_t(RT) * I + size_t(RT) * (I / 64) * 4, 0u)},
          yc[2] = {d.filled(size_t(RT) * D * 2, 0u), d.filled(size_t(RT) * D * 2, 0u)};
  void* xs = xq.as<uint8_t>() + size_t(C) * D;
  void* hs[2] = {hq[0].as<uint8_t>() + size_t(RT) * I, hq[1].as<uint8_t>() + size_t(RT) * I};
  const std::string gv = "pf_moe_i8gu_K" + std::to_string(D) + "_N" + std::to_string(NG) + "_TBL";
  const std::string dv = "pf_moe_i8dn_K" + std::to_string(I) + "_N" + std::to_string(D) + "_TBL";
  // the grid geometry of qwen4exp_kernels.h and src/kernels/CMakeLists.txt, both arms' unless --a-geom / --b-geom
  // name another: a geometry other than its binary's launches past its columns and loses the device
  const I8Geom g{1u, qk::pf_moe_i8_gu_cols(E, NG) / 32, qk::kPfMoeI8Wgm, qk::kPfMoeI8DnCols / 32};
  const I8Geom gb = o.b_geom_set ? o.b_geom : g;
  const I8Geom ga = o.same ? gb : o.a_geom_set ? o.a_geom : g;
  const auto bin = [&](const std::string& v, const std::string& from) {   // another dir's binary where it has one
    const std::string f = from + "/" + v + ".bin";
    return from.empty() || !std::ifstream(f).good() ? kernels::path(v) : f;
  };
  l0::Module ma(d.ctx, dir + "/" + gv + ".bin"), mb(d.ctx, bin(gv, o.b_dir));
  l0::Module da(d.ctx, dir + "/" + dv + ".bin"), db(d.ctx, bin(dv, o.b_dir));
  l0::Module qm(d.ctx, kernels::path(gv));
  l0::Kernel qb(qm, "pf_moe_i8_quant");
  qb.group_size(64);
  qb.arg_ptr(0, x.ptr()); qb.arg_ptr(1, xq.ptr()); qb.arg_ptr(2, xs); qb.arg(3, C);
  // the against dir's quant into its own xq/xs, to compare its bytes with this build's (under --same both arms run
  // this build's binary into the same buffer: the identical-binary timing row)
  l0::Mem xqa = d.filled(size_t(C) * (D + G * 4), 0u);
  void* xsa = xqa.as<uint8_t>() + size_t(C) * D;
  l0::Module qma(d.ctx, o.same ? kernels::path(gv) : dir + "/" + gv + ".bin");
  l0::Kernel qa(qma, "pf_moe_i8_quant");
  qa.group_size(64);
  qa.arg_ptr(0, x.ptr());
  qa.arg_ptr(1, o.same ? xq.ptr() : xqa.ptr());
  qa.arg_ptr(2, o.same ? xs : xsa);
  qa.arg(3, C);
  // arm 0 the against dir, arm 1 this build
  struct Arm {
    std::vector<l0::Kernel> gu;   // [0] int8 h, [1] bf16 h
    l0::Kernel dn;
    uint32_t gx, gy, dx, dy;
  };
  std::vector<Arm> arms;
  for (int a = 0; a < 2; ++a) {
    l0::Module& gm = a == 0 ? ma : mb;
    l0::Module& dm = a == 0 ? da : db;
    const I8Geom& g = a == 0 ? ga : gb;
    const uint32_t gwgm = g.gwgm, gwgn = g.gwgn, dwgm = g.dwgm, dwgn = g.dwgn;
    Arm ar{{}, l0::Kernel(dm, "pf_moe_i8_dn"), NG / (32 * gwgn), (n_it + gwgm - 1) / gwgm, D / (32 * dwgn),
           (n_it + dwgm - 1) / dwgm};
    for (uint32_t f = 0; f < 2; ++f) {
      ar.gu.emplace_back(gm, "pf_moe_i8_gu");
      l0::Kernel& k = ar.gu.back();
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(k.handle(), &kp);
      k.group_size(kp.requiredGroupSizeX);
      k.arg_ptr(0, items.ptr()); k.arg_ptr(1, xq.ptr()); k.arg_ptr(2, xs); k.arg_ptr(3, tg.ptr());
      k.arg_ptr(4, gsh); k.arg_ptr(5, h[a].ptr()); k.arg_ptr(6, hq[a].ptr()); k.arg_ptr(7, hs[a]);
      k.arg_ptr(8, row_tok.ptr()); k.arg(9, f == 0 ? 0u : 2u);   // int8 h, then bf16 h
      k.arg_ptr(10, d.sig());
      k.indirect_host();
    }
    {   // the down's binary's own work-group size (WGR row sub-groups an item where it has them)
      ze_kernel_properties_t kp{};
      kp.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
      zeKernelGetProperties(ar.dn.handle(), &kp);
      ar.dn.group_size(kp.requiredGroupSizeX);
    }
    ar.dn.arg_ptr(0, items.ptr()); ar.dn.arg_ptr(1, hq[a].ptr()); ar.dn.arg_ptr(2, hs[a]);
    ar.dn.arg_ptr(3, td.ptr()); ar.dn.arg_ptr(4, dsh); ar.dn.arg_ptr(5, yc[a].ptr());
    ar.dn.indirect_host();
    arms.push_back(std::move(ar));
  }
  d.run([&](l0::CmdList& l) { l.launch(qb, (C + 3) / 4); });
  d.run([&](l0::CmdList& l) { l.launch(qa, (C + 3) / 4); });
  const auto cmp = [&](const l0::Mem& x, const l0::Mem& y) {
    const std::vector<uint8_t> p = d.read<uint8_t>(x, x.size()), q = d.read<uint8_t>(y, y.size());
    size_t n = 0;
    for (size_t i = 0; i < p.size(); ++i) n += p[i] != q[i];
    return n;
  };
  // both arms over the item list as the sort writes it, then over the list without its last item (the other
  // parity: a pair whose second item is NONE - the tail of an odd count - reads no table row)
  size_t differ = 0;
  for (int v = 0; v < 2; ++v) {
    if (v == 1) {
      for (int w = 0; w < 4; ++w) it[4 * (n_raw - 1) + w] = pf_moe_ref::kNone;
      d.imm.copy(items.ptr(), it.data(), it.size() * sizeof(uint32_t));
    }
    for (int a = 0; a < 2; ++a)
      for (uint32_t f = 0; f < 2; ++f)
        d.run([&](l0::CmdList& l) {
          l.launch(arms[a].gu[f], arms[a].gx, arms[a].gy);
          if (f == 0) l.launch(arms[a].dn, arms[a].dx, arms[a].dy);
        });
    differ += cmp(hq[0], hq[1]) + cmp(h[0], h[1]) + cmp(yc[0], yc[1]);   // hq and hs (hs at its tail)
  }
  const size_t qdiffer = o.same ? size_t(0) : cmp(xq, xqa);   // xq and xs (xs at its tail): the quant's bytes
  if (o.check) {
    CHECK_EQ(differ, size_t(0));
    CHECK_EQ(qdiffer, size_t(0));
  }
  const Dev::Pair pq = d.time_pair([&](l0::CmdList& l) { l.launch(qa, (C + 3) / 4); },
                                  [&](l0::CmdList& l) { l.launch(qb, (C + 3) / 4); });
  const Dev::Pair pg = d.time_pair([&](l0::CmdList& l) { l.launch(arms[0].gu[0], arms[0].gx, arms[0].gy); },
                                   [&](l0::CmdList& l) { l.launch(arms[1].gu[0], arms[1].gx, arms[1].gy); });
  const Dev::Pair pd = d.time_pair([&](l0::CmdList& l) { l.launch(arms[0].dn, arms[0].dx, arms[0].dy); },
                                   [&](l0::CmdList& l) { l.launch(arms[1].dn, arms[1].dx, arms[1].dy); });
  std::printf("%s%s C %u (%u items): %zu bytes differ (hq+hs, h, down, both parities), %zu (quant xq+xs); quant %.1f -> %.1f us "
              "(%.3fx); gate||up %.1f -> %.1f us (%.3fx), down %.1f -> %.1f us (%.3fx)\n",
              qs.name, tp ? " tp card" : "", C, n_raw, differ, qdiffer, pq.a, pq.b, pq.ratio, pg.a, pg.b, pg.ratio, pd.a,
              pd.b, pd.ratio);
}

int moe_i8_against(Dev& d, const I8Opts& o, const std::vector<uint32_t>& rows, const std::vector<std::string>& shapes) {
  const auto want = [&](const char* n) { return std::find(shapes.begin(), shapes.end(), n) != shapes.end(); };
  for (const bool tp : {false, true})
    for (const uint32_t C : rows) {
      if (want(tp ? "q4m-tp" : "q4m")) moe_i8_against(d, o, moe_ref::e256_shape(), qk::kQwen4Moe, C, tp);
      if (want(tp ? "fn-tp" : "fn")) moe_i8_against(d, o, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C, tp);
    }
  std::printf("qwen4exp_pf_glue_test --moe-i8-against OK\n");
  return 0;
}

// ---- --tp-aix ---------------------------------------------------------------------------------------------------
// Qwen4-35B-A3B's tp card gate||up at C rows, random top-k routes: q4_pf_gather_routed + the _SHX binary against the
// _AIX one (every row read from x through row_tok, all 512 columns a work-group) - every output word of the routed and
// shared rows, and the time (interleaved pairs after a warm-up round). `tbl` the expert tier's table form, its rows in
// VRAM here.
void tp_aix(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C, bool tbl) {
  sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, wgn = qk::kTpPfGuWgN;
  std::mt19937 rng(C);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), rows = st.rows_used();
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok), hdr = d.up(st.hdr);
  const l0::Mem x = d.up(random_bf16(size_t(C) * D, -1.0f, 1.0f, 43));
  const l0::Mem wgu = d.up(random_blocks(sh.gate_up_words() * (E + 1), 4097));
  std::vector<uint64_t> row(E);
  for (uint32_t e = 0; e < E; ++e)
    row[e] = reinterpret_cast<uint64_t>(wgu.as<uint32_t>() + size_t(e) * sh.gate_up_words());
  const l0::Mem table = d.up(row);
  const void* w = tbl ? table.ptr() : wgu.ptr();
  const void* w_sh = wgu.as<uint32_t>() + size_t(E) * sh.gate_up_words();
  l0::Mem xg = d.filled(size_t(T) * kTm * D * 2, 0u), ha = d.filled(size_t(T) * kTm * I * 2, 0u);
  K gat(d, qk::pf_moe_variant(qs), "q4_pf_gather_routed", 64), shx(d, qk::tp_pf_moe_gu_variant(tbl, qs), "pf_moe_q4gemm", wgn / 2);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(gat, {x.ptr(), hdr.ptr(), row_tok.ptr(), xg.ptr()});
  args(shx, {items.ptr(), xg.ptr(), w, w_sh, ha.ptr(), x.ptr(), hdr.ptr(), d.sig()});
  if (tbl) shx.k.indirect_host();
  const auto old = [&](l0::CmdList& l) {
    l.launch(gat.k, T * kTm);
    l.launch(shx.k, NG / wgn, n_it);
  };
  d.run(old);
  const std::vector<uint16_t> a = d.read<uint16_t>(ha, size_t(rows) * I);
  std::printf("%s tp card C %u (%u items): gather + _SHX against _AIX\n", qs.name, C, n_it);
  const std::string v = qk::tp_pf_moe_gu_aix_variant(tbl, qs);
  l0::Mem hb = d.filled(size_t(T) * kTm * I * 2, 0u);
  K ix(d, v, "pf_moe_q4gemm", qk::tp_pf_moe_gu_aix_cols(qs) / 2);
  args(ix, {items.ptr(), x.ptr(), w, w_sh, hb.ptr(), row_tok.ptr(), d.sig()});
  if (tbl) ix.k.indirect_host();
  const auto nw = [&](l0::CmdList& l) { l.launch(ix.k, NG / qk::tp_pf_moe_gu_aix_cols(qs), n_it); };
  d.run(nw);
  const std::vector<uint16_t> b = d.read<uint16_t>(hb, size_t(rows) * I);
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  std::printf("   %s: %zu of %zu words differ from the gathered form; spill %u B\n", v.c_str(), bad, a.size(),
              ix.spill());
  CHECK_EQ(bad, size_t(0));
  time_pair(d, v.c_str(), old, nw);
}

// --tp-combine: a tp card's down + q4_pf_moe_combine_tp against the down over the routed rows only (no W_sh) + the
// shared expert's down with the combine as its epilogue (pf_moe_q4gemm _CMB) - every output word, then each launch
// timed alone and the two pairs against each other.
void tp_combine(Dev& d, moe_ref::Shape sh, const qk::Q4Shapes& qs, uint32_t C) {
  sh.inter = qk::tp_inter(qs);
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, wgn = kernels::pf_moe::kQ4WgN;
  std::mt19937 rng(C + 7);
  std::uniform_real_distribution<float> uw(0.0f, 0.3f);
  std::vector<uint32_t> ids(E), routes(size_t(C) * qk::route::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    uint32_t* r = routes.data() + size_t(t) * qk::route::kWords;
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) {
      r[qk::route::kIds + j] = ids[j];
      const float w = common::bf16_to_f32(common::f32_to_bf16(uw(rng)));
      std::memcpy(&r[qk::route::kWeights + j], &w, 4);
    }
    const float sg = common::bf16_to_f32(common::f32_to_bf16(uw(rng) * 3.0f));
    std::memcpy(&r[qk::route::kSharedGate], &sg, 4);
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  const std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  const uint32_t n_it = uint32_t(it.size() / 4), T = pf_moe_ref::tmax(sh, C), n_sh = (C + kMi - 1) / kMi;
  const l0::Mem items = d.up(it), hdr = d.up(st.hdr), pair_row = d.up(st.pair_row), rt = d.up(routes);
  const l0::Mem h = d.up(random_bf16(size_t(T) * kTm * I, -1.0f, 1.0f, 44));
  const l0::Mem wdn = d.up(random_blocks(sh.down_words() * (E + 1), 4099));
  const void* w_sh = wdn.as<uint32_t>() + size_t(E) * sh.down_words();
  l0::Mem y = d.filled(size_t(T) * kTm * D * 2, 0u), oa = d.filled(size_t(C) * D * 2, 0u),
          ob = d.filled(size_t(C) * D * 2, 0u);
  K dn(d, qk::tp_pf_moe_dn_variant(false, qs), "pf_moe_q4gemm", wgn / 2),
      dr(d, qk::tp_pf_moe_dn_variant(false, qs), "pf_moe_q4gemm", wgn / 2),
      cb(d, qk::tp_pf_combine_variant(qs), "q4_pf_moe_combine_tp", 64),
      cm(d, qk::tp_pf_moe_dn_variant(false, qs) + "_CMB", "pf_moe_q4gemm", wgn / 2);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  args(dn, {items.ptr(), h.ptr(), wdn.ptr(), w_sh, y.ptr()});
  args(dr, {items.ptr(), h.ptr(), wdn.ptr(), nullptr, y.ptr()});
  args(cb, {rt.ptr(), hdr.ptr(), pair_row.ptr(), y.ptr(), oa.ptr()});
  cb.k.arg(5, C);
  args(cm, {items.ptr(), h.ptr(), wdn.ptr(), w_sh, ob.ptr(), hdr.ptr(), rt.ptr(), pair_row.ptr(), y.ptr()});
  const auto l_dn = [&](l0::CmdList& l) { l.launch(dn.k, D / wgn, n_it); };
  const auto l_dr = [&](l0::CmdList& l) { l.launch(dr.k, D / wgn, n_it); };
  const auto l_cb = [&](l0::CmdList& l) { l.launch(cb.k, D / qk::kPfCombineCols, C); };
  const auto l_cm = [&](l0::CmdList& l) { l.launch(cm.k, D / wgn, n_sh); };
  const auto old = [&](l0::CmdList& l) {
    l_dn(l);
    l_cb(l);
  };
  const auto nw = [&](l0::CmdList& l) {
    l_dr(l);
    l_cm(l);
  };
  d.run(old);
  d.run(nw);
  const std::vector<uint16_t> a = d.read<uint16_t>(oa, size_t(C) * D), b = d.read<uint16_t>(ob, size_t(C) * D);
  size_t bad = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  std::printf("%s tp card C %u (%u items, %u shared): down + combine_tp against routed down + _CMB: %zu of %zu words "
              "differ; _CMB spill %u B\n",
              qs.name, C, n_it, n_sh, bad, a.size(), cm.spill());
  CHECK_EQ(bad, size_t(0));
  CHECK(std::any_of(a.begin(), a.end(), [](uint16_t v) { return v != 0; }));
  for (int r = 0; r < 2; ++r) {   // the first round a warm-up
    const double t_dn = d.time(l_dn), t_dr = d.time(l_dr), t_cb = d.time(l_cb), t_cm = d.time(l_cm);
    if (r)
      std::printf("  alone: down %.1f us, routed down %.1f, combine_tp %.1f, _CMB %.1f\n", t_dn, t_dr, t_cb, t_cm);
  }
  time_pair(d, "down + combine_tp -> routed down + _CMB", old, nw);
}

// The int8 prompt pass's GDN head ending in the rotation and quantisation (pf_gated_head_had) against the head's bf16
// rows and pf_quant_had over them, as the GDN walk runs them: C rows in calls of w (each call's head, then one quant
// over the C rows; or each call's pf_gated_head_had) at the card's v heads (one card, or a tp card's half), the qkv||z
// partials as bf16 words (_PB) - every int8 word and scale. `timing`: the walk's launches, separate against fused
// (interleaved pairs after a warm-up round).
void had_fold(Dev& d, const qk::Q4Shapes& sh, bool tp, uint32_t C, uint32_t w, bool timing) {
  const uint32_t gk = tp ? sh.gdn_k_heads / 2 : sh.gdn_k_heads, gv = tp ? sh.gdn_v_heads / 2 : sh.gdn_v_heads;
  const uint32_t kw = gv * 128, qkvz_n = (2 * gk + 2 * gv) * 128, nblk = kw / 1024;
  const std::string hv = kernels::pf_gated_head_variant(gk, gv) + (sh.gate_silu ? "_OB" : "_SIG_OB") + "_PB";
  const l0::Mem qkvz = d.up(random_bf16(size_t(C) * qkvz_n, -3.f, 3.f, 700)),
                o = d.up(random_bf16(size_t(C) * kw, -2.f, 2.f, 701)), gw = d.up(random_bf16(128, 0.5f, 1.5f, 702)),
                sgn = d.up(runtime::prefill::int8_signs(kw));
  l0::Mem y = d.filled(size_t(C) * kw * 2, 0u), xa = d.filled(size_t(C) * kw, 0u), sa = d.filled(size_t(C) * 4, 0u),
          xb = d.filled(size_t(C) * kw, 0u), sb = d.filled(size_t(C) * 4, 0u);
  K head(d, hv, "pf_gated_head_sg", 128), quant(d, kernels::pf_quant_had_variant(kw), "pf_quant_had", 16 * nblk),
      had(d, hv, "pf_gated_head_had", 16 * nblk);
  const auto at = [](const l0::Mem& m, size_t off) { return static_cast<const uint8_t*>(m.ptr()) + off; };
  quant.k.arg_ptr(0, y.ptr());
  quant.k.arg_ptr(1, sgn.ptr());
  quant.k.arg_ptr(2, xa.ptr());
  quant.k.arg_ptr(3, sa.ptr());
  quant.k.arg(4, kw);
  const auto old = [&](l0::CmdList& l) {
    for (uint32_t p = 0; p < C; p += w) {
      const uint32_t n = std::min(w, C - p);
      head.k.arg_ptr(0, at(qkvz, size_t(p) * qkvz_n * 2));
      head.k.arg_ptr(1, at(o, size_t(p) * kw * 2));
      head.k.arg_ptr(2, gw.ptr());
      head.k.arg_ptr(3, at(y, size_t(p) * kw * 2));
      head.k.arg(4, n);
      l.launch(head.k, gv / 8, n);
    }
    l.launch(quant.k, C);
  };
  const auto nw = [&](l0::CmdList& l) {
    for (uint32_t p = 0; p < C; p += w) {
      const uint32_t n = std::min(w, C - p);
      had.k.arg_ptr(0, at(qkvz, size_t(p) * qkvz_n * 2));
      had.k.arg_ptr(1, at(o, size_t(p) * kw * 2));
      had.k.arg_ptr(2, gw.ptr());
      had.k.arg_ptr(3, sgn.ptr());
      had.k.arg_ptr(4, at(xb, size_t(p) * kw));
      had.k.arg_ptr(5, at(sb, size_t(p) * 4));
      l.launch(had.k, 1, n);
    }
  };
  d.run(old);
  d.run(nw);
  const std::vector<uint8_t> a = d.read<uint8_t>(xa, size_t(C) * kw), b = d.read<uint8_t>(xb, size_t(C) * kw);
  const std::vector<uint32_t> as = d.read<uint32_t>(sa, C), bs = d.read<uint32_t>(sb, C);
  size_t bad = 0, bad_s = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  for (uint32_t m = 0; m < C; ++m) bad_s += as[m] != bs[m];
  std::printf("had %s %s C %u in %u-row calls (%s, K %u): %zu of %zu int8 words, %zu of %u scales differ; spill %u B\n",
              sh.name, tp ? "tp card" : "one card", C, w, hv.c_str(), kw, bad, a.size(), bad_s, C, had.spill());
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(bad_s, size_t(0));
  CHECK(std::any_of(as.begin(), as.end(), [](uint32_t v) { return v != 0; }));
  CHECK_EQ(had.spill(), 0u);
  if (timing)
    time_pair(d, ("head + quant -> head_had " + std::string(sh.name) + (tp ? " tp " : " ") + std::to_string(C) + "/" +
                  std::to_string(w)).c_str(), old, nw);
}

// The int8 prompt pass's attention gate ending in the rotation and quantisation (pf_attn_gate_had, over the int8
// cache pf_attn_gate_kv8_had) against the gate's bf16 rows and pf_quant_had over them: every int8 word and scale of
// C rows at the card's q heads (one card, or a tp card's half). `timing`: the two launches against the one.
void gate_fold(Dev& d, const qk::Q4Shapes& sh, bool tp, bool kv8, uint32_t C, bool timing) {
  const uint32_t qh = tp ? sh.q_heads / 2 : sh.q_heads, kvh = tp ? std::max(1u, sh.kv_heads / 2) : sh.kv_heads;
  const uint32_t kw = qh * 256, qkv_n = (2 * qh + 2 * kvh) * 256, nblk = kw / 1024;
  const std::string base = tp ? qk::tp_pf_gate_variant(sh) : qk::pf_gate_q4_variant(sh);
  const std::string gv = kv8 ? qk::kv8_variant(base) : base;
  std::vector<float> of(size_t(qh) * C * 256), pf(size_t(C) * qkv_n);
  std::mt19937 rng(800);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  for (float& v : of) v = u(rng);
  for (float& v : pf) v = u(rng);
  const l0::Mem o = d.up(of), part = d.up(pf), sgn = d.up(runtime::prefill::int8_signs(kw));
  l0::Mem y = d.filled(size_t(C) * kw * 2, 0u), xa = d.filled(size_t(C) * kw, 0u), sa = d.filled(size_t(C) * 4, 0u),
          xb = d.filled(size_t(C) * kw, 0u), sb = d.filled(size_t(C) * 4, 0u);
  K gate(d, gv, kv8 ? "pf_attn_gate_kv8" : "pf_attn_gate", kv8 ? kernels::kPfGateWg : 256u),
      quant(d, kernels::pf_quant_had_variant(kw), "pf_quant_had", 16 * nblk),
      had(d, gv, kv8 ? "pf_attn_gate_kv8_had" : "pf_attn_gate_had", 16 * nblk);
  gate.k.arg_ptr(0, o.ptr());
  gate.k.arg_ptr(1, part.ptr());
  gate.k.arg_ptr(2, y.ptr());
  gate.k.arg(3, C * 256);
  quant.k.arg_ptr(0, y.ptr());
  quant.k.arg_ptr(1, sgn.ptr());
  quant.k.arg_ptr(2, xa.ptr());
  quant.k.arg_ptr(3, sa.ptr());
  quant.k.arg(4, kw);
  had.k.arg_ptr(0, o.ptr());
  had.k.arg_ptr(1, part.ptr());
  had.k.arg_ptr(2, sgn.ptr());
  had.k.arg_ptr(3, xb.ptr());
  had.k.arg_ptr(4, sb.ptr());
  had.k.arg(5, C * 256);
  const auto old = [&](l0::CmdList& l) {
    l.launch(gate.k, qh, C);
    l.launch(quant.k, C);
  };
  const auto nw = [&](l0::CmdList& l) { l.launch(had.k, 1, C); };
  d.run(old);
  d.run(nw);
  const std::vector<uint8_t> a = d.read<uint8_t>(xa, size_t(C) * kw), b = d.read<uint8_t>(xb, size_t(C) * kw);
  const std::vector<uint32_t> as = d.read<uint32_t>(sa, C), bs = d.read<uint32_t>(sb, C);
  size_t bad = 0, bad_s = 0;
  for (size_t i = 0; i < a.size(); ++i) bad += a[i] != b[i];
  for (uint32_t m = 0; m < C; ++m) bad_s += as[m] != bs[m];
  std::printf("gate %s %s%s C %u (%s, K %u): %zu of %zu int8 words, %zu of %u scales differ; spill %u B\n", sh.name,
              tp ? "tp card" : "one card", kv8 ? " int8 KV" : "", C, gv.c_str(), kw, bad, a.size(), bad_s, C,
              had.spill());
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(bad_s, size_t(0));
  CHECK(std::any_of(as.begin(), as.end(), [](uint32_t v) { return v != 0; }));
  CHECK_EQ(had.spill(), 0u);
  if (timing)
    time_pair(d, ("gate + quant -> gate_had " + std::string(sh.name) + (tp ? " tp" : "") + (kv8 ? " kv8 " : " ") +
                  std::to_string(C)).c_str(), old, nw);
}
// The fp32 forms' checks of one product set (head_f32, gate_f32): (a) `dump` rounds to the bf16 rows `y`, (b) the int8
// words / scales q / s are rotq_ref's of `dump`; the words moved from the bf16 fused form's (q0) counted.
size_t f32_check(uint32_t C, uint32_t kw, const std::vector<float>& dump, const std::vector<uint16_t>& y,
                 const std::vector<float>& sg, const std::vector<uint8_t>& q, const std::vector<uint32_t>& s,
                 const std::vector<uint8_t>& q0, size_t& moved) {
  size_t bad = 0;
  std::vector<int8_t> rq(kw);
  for (uint32_t m = 0; m < C; ++m) {
    const float* f = dump.data() + size_t(m) * kw;
    for (uint32_t k = 0; k < kw; ++k) bad += common::f32_to_bf16(f[k]) != y[size_t(m) * kw + k];
    const float rs = rotq_ref::dense_row(f, kw, kw, 1024, 1.0f / 32, sg.data(), rq.data());
    bad += std::memcmp(&rs, &s[m], 4) != 0;
    for (uint32_t k = 0; k < kw; ++k) bad += uint8_t(rq[k]) != q[size_t(m) * kw + k];
  }
  moved = 0;
  for (size_t i = 0; i < q.size(); ++i) moved += q[i] != q0[i];
  return bad;
}

// Qwen3.8's GDN head (`hv`: pf_gated_head[_GK8V24] + _OB (fp32 qkv||z partials) or _PB (bf16)) at gk / gv heads:
// pf_gated_head_sg's bf16 rows + pf_quant_had, the bf16 fused pf_gated_head_had (bitwise the pair), and its fp32 form
// (_F32_DUMP, _F32) over C rows in one call.
void head_f32(Dev& d, uint32_t gk, uint32_t gv, const std::string& hv, bool pb, uint32_t C, bool timing) {
  const uint32_t kw = gv * 128, qkvz_n = (2 * gk + 2 * gv) * 128, nblk = kw / 1024;
  std::vector<float> pf(size_t(C) * qkvz_n);
  std::mt19937 rng(710 + C);
  std::uniform_real_distribution<float> u(-3.f, 3.f);
  for (float& v : pf) v = u(rng);
  std::vector<uint16_t> pbw(pf.size());
  for (size_t i = 0; i < pf.size(); ++i) pbw[i] = common::f32_to_bf16(pf[i]);
  // the _SIG_OB_PB forms build no _DUMP: theirs is the _SIG_OB form's over the same bf16 values held fp32
  const bool ob_dump = hv.size() > 6 && hv.compare(hv.size() - 6, 6, "_OB_PB") == 0;
  std::vector<float> pbf(ob_dump ? pf.size() : 0);
  for (size_t i = 0; i < pbf.size(); ++i) pbf[i] = common::bf16_to_f32(pbw[i]);
  const std::vector<float> sg = runtime::prefill::int8_signs(kw);
  const l0::Mem qkvzd = d.up(ob_dump ? pbf : std::vector<float>(1));
  const l0::Mem qkvz = pb ? d.up(pbw) : d.up(pf), o = d.up(random_bf16(size_t(C) * kw, -2.f, 2.f, 711)),
                gw = d.up(random_bf16(128, 0.5f, 1.5f, 712)), sgn = d.up(sg);
  l0::Mem y = d.filled(size_t(C) * kw * 2, 0u), dump = d.filled(size_t(C) * kw * 4, 0u);
  l0::Mem xq[4] = {d.filled(size_t(C) * kw, 0u), d.filled(size_t(C) * kw, 0u), d.filled(size_t(C) * kw, 0u),
                   d.filled(size_t(C) * kw, 0u)};
  l0::Mem xs[4] = {d.filled(size_t(C) * 4, 0u), d.filled(size_t(C) * 4, 0u), d.filled(size_t(C) * 4, 0u),
                   d.filled(size_t(C) * 4, 0u)};
  K head(d, hv, "pf_gated_head_sg", 128), quant(d, kernels::pf_quant_had_variant(kw), "pf_quant_had", 16 * nblk),
      had(d, hv, "pf_gated_head_had", 16 * nblk),
      hd(d, kernels::fp32_form(ob_dump ? hv.substr(0, hv.size() - 3) : hv, true) + "_DUMP", "pf_gated_head_had",
         16 * nblk),
      hf(d, kernels::fp32_form(hv, true), "pf_gated_head_had", 16 * nblk);
  head.k.arg_ptr(0, qkvz.ptr());
  head.k.arg_ptr(1, o.ptr());
  head.k.arg_ptr(2, gw.ptr());
  head.k.arg_ptr(3, y.ptr());
  head.k.arg(4, C);
  quant.k.arg_ptr(0, y.ptr());
  quant.k.arg_ptr(1, sgn.ptr());
  quant.k.arg_ptr(2, xq[0].ptr());
  quant.k.arg_ptr(3, xs[0].ptr());
  quant.k.arg(4, kw);
  int i = 1;
  for (K* k : {&had, &hd, &hf}) {
    k->k.arg_ptr(0, k == &hd && ob_dump ? qkvzd.ptr() : qkvz.ptr());
    k->k.arg_ptr(1, o.ptr());
    k->k.arg_ptr(2, gw.ptr());
    k->k.arg_ptr(3, sgn.ptr());
    k->k.arg_ptr(4, xq[i].ptr());
    k->k.arg_ptr(5, xs[i].ptr());
    if (k == &hd) k->k.arg_ptr(6, dump.ptr());
    ++i;
  }
  d.run([&](l0::CmdList& l) {
    l.launch(head.k, gv / 8, C);
    l.launch(quant.k, C);
    l.launch(had.k, 1, C);
    l.launch(hd.k, 1, C);
    l.launch(hf.k, 1, C);
  });
  std::vector<uint8_t> q[4];
  std::vector<uint32_t> sc[4];
  for (int j = 0; j < 4; ++j) {
    q[j] = d.read<uint8_t>(xq[j], size_t(C) * kw);
    sc[j] = d.read<uint32_t>(xs[j], C);
  }
  const std::vector<float> df = d.read<float>(dump, size_t(C) * kw);
  const std::vector<uint16_t> yb = d.read<uint16_t>(y, size_t(C) * kw);
  size_t moved = 0;
  const size_t bad = f32_check(C, kw, df, yb, sg, q[2], sc[2], q[1], moved);
  const size_t main_bad = (q[1] != q[0]) + (sc[1] != sc[0]), prod_bad = (q[3] != q[2]) + (sc[3] != sc[2]);
  std::printf("head %s C %u (K %u): bf16 fused against head + quant %zu differ; _F32_DUMP %zu mismatches against the "
              "bf16 rows and rotq_ref, _F32 against _DUMP %zu differ; %zu of %zu words moved; spill %u / %u B\n",
              hv.c_str(), C, kw, main_bad, bad, prod_bad, moved, q[0].size(), had.spill(), hf.spill());
  CHECK_EQ(main_bad, size_t(0));
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(prod_bad, size_t(0));
  CHECK(std::any_of(sc[2].begin(), sc[2].end(), [](uint32_t v) { return v != 0; }));
  CHECK_EQ(hf.spill(), 0u);
  if (timing) {
    const Dev::Pair t = d.time_pair([&](l0::CmdList& l) { l.launch(had.k, 1, C); },
                                    [&](l0::CmdList& l) { l.launch(hf.k, 1, C); });
    std::printf("  time head %s C %u: pf_gated_head_had %.1f us, _F32 %.1f us (x%.3f)\n", hv.c_str(), C, t.a, t.b,
                t.ratio);
  }
}

// Qwen3.8's attention gate (`gv`: pf_attn[_Q12KV2] or pf_attn_gate_kv8[_Q12KV2]) at qh / kvh heads, as head_f32.
void gate_f32(Dev& d, uint32_t qh, uint32_t kvh, const std::string& gv, bool kv8, uint32_t C, bool timing) {
  const uint32_t kw = qh * 256, qkv_n = (2 * qh + 2 * kvh) * 256, nblk = kw / 1024;
  std::vector<float> of(size_t(qh) * C * 256), pf(size_t(C) * qkv_n);
  std::mt19937 rng(810 + C);
  std::uniform_real_distribution<float> u(-4.f, 4.f);
  for (float& v : of) v = u(rng);
  for (float& v : pf) v = u(rng);
  const std::vector<float> sg = runtime::prefill::int8_signs(kw);
  const l0::Mem o = d.up(of), part = d.up(pf), sgn = d.up(sg);
  l0::Mem y = d.filled(size_t(C) * kw * 2, 0u), dump = d.filled(size_t(C) * kw * 4, 0u);
  l0::Mem xq[4] = {d.filled(size_t(C) * kw, 0u), d.filled(size_t(C) * kw, 0u), d.filled(size_t(C) * kw, 0u),
                   d.filled(size_t(C) * kw, 0u)};
  l0::Mem xs[4] = {d.filled(size_t(C) * 4, 0u), d.filled(size_t(C) * 4, 0u), d.filled(size_t(C) * 4, 0u),
                   d.filled(size_t(C) * 4, 0u)};
  const char* had_e = kv8 ? "pf_attn_gate_kv8_had" : "pf_attn_gate_had";
  K gate(d, gv, kv8 ? "pf_attn_gate_kv8" : "pf_attn_gate", kv8 ? kernels::kPfGateWg : 256u),
      quant(d, kernels::pf_quant_had_variant(kw), "pf_quant_had", 16 * nblk), had(d, gv, had_e, 16 * nblk),
      hd(d, kernels::fp32_form(gv, true) + "_DUMP", had_e, 16 * nblk), hf(d, kernels::fp32_form(gv, true), had_e, 16 * nblk);
  gate.k.arg_ptr(0, o.ptr());
  gate.k.arg_ptr(1, part.ptr());
  gate.k.arg_ptr(2, y.ptr());
  gate.k.arg(3, C * 256);
  quant.k.arg_ptr(0, y.ptr());
  quant.k.arg_ptr(1, sgn.ptr());
  quant.k.arg_ptr(2, xq[0].ptr());
  quant.k.arg_ptr(3, xs[0].ptr());
  quant.k.arg(4, kw);
  int i = 1;
  for (K* k : {&had, &hd, &hf}) {
    k->k.arg_ptr(0, o.ptr());
    k->k.arg_ptr(1, part.ptr());
    k->k.arg_ptr(2, sgn.ptr());
    k->k.arg_ptr(3, xq[i].ptr());
    k->k.arg_ptr(4, xs[i].ptr());
    k->k.arg(5, C * 256);
    if (k == &hd) k->k.arg_ptr(6, dump.ptr());
    ++i;
  }
  d.run([&](l0::CmdList& l) {
    l.launch(gate.k, qh, C);
    l.launch(quant.k, C);
    l.launch(had.k, 1, C);
    l.launch(hd.k, 1, C);
    l.launch(hf.k, 1, C);
  });
  std::vector<uint8_t> q[4];
  std::vector<uint32_t> sc[4];
  for (int j = 0; j < 4; ++j) {
    q[j] = d.read<uint8_t>(xq[j], size_t(C) * kw);
    sc[j] = d.read<uint32_t>(xs[j], C);
  }
  const std::vector<float> df = d.read<float>(dump, size_t(C) * kw);
  const std::vector<uint16_t> yb = d.read<uint16_t>(y, size_t(C) * kw);
  size_t moved = 0;
  const size_t bad = f32_check(C, kw, df, yb, sg, q[2], sc[2], q[1], moved);
  const size_t main_bad = (q[1] != q[0]) + (sc[1] != sc[0]), prod_bad = (q[3] != q[2]) + (sc[3] != sc[2]);
  std::printf("gate %s C %u (K %u): bf16 fused against gate + quant %zu differ; _F32_DUMP %zu mismatches against the "
              "bf16 rows and rotq_ref, _F32 against _DUMP %zu differ; %zu of %zu words moved; spill %u / %u B\n",
              gv.c_str(), C, kw, main_bad, bad, prod_bad, moved, q[0].size(), had.spill(), hf.spill());
  CHECK_EQ(main_bad, size_t(0));
  CHECK_EQ(bad, size_t(0));
  CHECK_EQ(prod_bad, size_t(0));
  CHECK(std::any_of(sc[2].begin(), sc[2].end(), [](uint32_t v) { return v != 0; }));
  CHECK_EQ(hf.spill(), 0u);
  if (timing) {
    const Dev::Pair t = d.time_pair([&](l0::CmdList& l) { l.launch(had.k, 1, C); },
                                    [&](l0::CmdList& l) { l.launch(hf.k, 1, C); });
    std::printf("  time gate %s C %u: %s %.1f us, _F32 %.1f us (x%.3f)\n", gv.c_str(), C, had_e, t.a, t.b, t.ratio);
  }
}

// ---- --fp32-ops: the experts' operands from fp32 (pf_moe_i8.cl QUANT_F32 / H_F32, q4_exp_rot.cl ROT_Q64) ----------
// One gate||up binary set (`gv`: pf_moe_i8gu_K<D>_N<NG>[_TBL][_X3]) at C rows, random top-k routes, against
// tests/kernels/rotq_ref.h:
//   quant     pf_moe_i8_quant _F32 over fp32 rows: words and scales quant_g64's of each row
//   int4      (no _X3) gate||up _F32_DUMP int8 h (bf16_rows 0): the dumped fp32 h rounds to the bf16 form's h
//             (bf16_rows 2) on every routed and shared row; its words and scales quant_g64's of that h; _F32 the
//             same bytes; bf16_rows 1 the shared rows' bf16 h the bf16 form's
//   _X3       gate||up _F32[_DUMP] at bf16_rows 2: a routed row's fp32 h rounds to the _X3 form's bf16 h; a shared
//             row's int8 h quant_g64's of its dumped h, which rounds to the _X3 form's; q4_rot_x_quant of fp32 rows
//             the H_128 x kInt3Scale rotation then quant_g64
// Every live row, spill 0. `time`: the bf16 x quantiser against _F32's, the int8-h gate||up against _F32's (and the
// _X3 form + pf_moe_i8_hquant against _F32 alone).
void moe_f32(Dev& d, const std::string& gv, moe_ref::Shape sh, uint32_t C, bool x3, bool time) {
  if (!std::ifstream(kernels::path(gv + "_F32")).good()) {   // a shape set this build leaves out
    std::printf("%s_F32: not built, skipped\n", gv.c_str());
    return;
  }
  const uint32_t E = sh.experts, TK = sh.top_k, D = sh.hidden, I = sh.inter, NG = 2 * I, G = D / 64, HG = I / 64;
  std::mt19937 rng(C + 17);
  std::vector<uint32_t> ids(E), routes(size_t(C) * moe_ref::kWords, 0);
  std::iota(ids.begin(), ids.end(), 0u);
  for (uint32_t t = 0; t < C; ++t) {
    std::shuffle(ids.begin(), ids.end(), rng);
    for (uint32_t j = 0; j < TK; ++j) routes[size_t(t) * moe_ref::kWords + moe_ref::kIds + j] = ids[j];
  }
  const pf_moe_ref::Sorted st = pf_moe_ref::sort(routes.data(), C, sh);
  std::vector<uint32_t> it = pf_moe_ref::items(st, sh, C, kMi);
  while ((it.size() / 4) % qk::kPfMoeI8Wgm != 0)
    for (int w = 0; w < 4; ++w) it.push_back(pf_moe_ref::kNone);
  const uint32_t n_it = uint32_t(it.size() / 4), RT = pf_moe_ref::tmax(sh, C) * kTm;
  std::vector<int8_t> kind(RT, -1);   // 1 the shared expert's row, 0 a routed one's, -1 none
  for (uint32_t i = 0; i < n_it; ++i)
    if (it[4 * i] != pf_moe_ref::kNone)
      for (uint32_t r = 0; r < it[4 * i + 2]; ++r) kind[it[4 * i + 1] + r] = it[4 * i] == E ? 1 : 0;
  const bool tbl = gv.find("_TBL") != std::string::npos;
  const size_t gw = sh.gate_up_words(), gw3 = gw / 136 * 104;
  std::vector<uint32_t> g4 = random_blocks(gw * (E + 1), 4301);
  if (x3)
    for (size_t t = 0; t < gw * E / 136; ++t)
      for (int i = 0; i < 128; ++i) g4[t * 136 + i] = (g4[t * 136 + i] & 0x77777777u) + 0x44444444u;
  std::vector<uint32_t> g3(x3 ? gw3 * E : 1, 0u);
  if (x3) i8x3_tile3s(g4.data(), gw * E / 136, g3.data());
  const l0::Mem wg4 = d.up(g4), wg3 = d.up(g3);
  std::vector<uint64_t> rg(E);
  for (uint32_t e = 0; e < E; ++e)
    rg[e] = reinterpret_cast<uint64_t>(x3 ? wg3.as<uint32_t>() + e * gw3 : wg4.as<uint32_t>() + e * gw);
  const l0::Mem tgm = d.up(rg);
  const void* W = tbl ? tgm.ptr() : (x3 ? wg3.ptr() : wg4.ptr());
  const void* gsh = wg4.as<uint32_t>() + E * gw;
  const l0::Mem items = d.up(it), row_tok = d.up(st.row_tok);
  std::vector<float> xf(size_t(C) * D), xrf(size_t(C) * D);
  std::uniform_real_distribution<float> u(-1.5f, 1.5f);
  for (float& v : xf) v = u(rng);
  for (float& v : xrf) v = u(rng);
  std::vector<uint16_t> xb(xf.size());
  for (size_t i = 0; i < xf.size(); ++i) xb[i] = common::f32_to_bf16(xf[i]);
  const l0::Mem x = d.up(xf), xbm = d.up(xb), xr = d.up(xrf);
  const size_t xqb = size_t(C) * (D + G * 4), hqb = size_t(RT) * (I + HG * 4);
  l0::Mem xq = d.filled(xqb, 0u), xq0 = d.filled(xqb, 0u), xqr = d.filled(xqb, 0u);
  l0::Mem h0 = d.filled(size_t(RT) * I * 2, 0u), h1 = d.filled(size_t(RT) * I * 4, 0u), h2 = d.filled(size_t(RT) * I * 4, 0u);
  l0::Mem hq0 = d.filled(hqb, 0u), hqd = d.filled(hqb, 0u), hqf = d.filled(hqb, 0u), dump = d.filled(size_t(RT) * I * 4, 0u);
  const auto xs = [&](l0::Mem& m) { return static_cast<void*>(m.as<uint8_t>() + size_t(C) * D); };
  const auto hs = [&](l0::Mem& m) { return static_cast<void*>(m.as<uint8_t>() + size_t(RT) * I); };
  const std::string base = x3 ? gv.substr(0, gv.size() - 3) : gv;   // the int4 binary of the _X3 one's set
  K q0(d, base, "pf_moe_i8_quant", 64), qf(d, kernels::fp32_form(base, true), "pf_moe_i8_quant", 64),
      g0(d, gv, "pf_moe_i8_gu", 0), gd(d, gv + "_F32_DUMP", "pf_moe_i8_gu", 0), gf(d, gv + "_F32", "pf_moe_i8_gu", 0);
  const auto args = [](K& k, std::initializer_list<const void*> a) {
    uint32_t i = 0;
    for (const void* p : a) k.k.arg_ptr(i++, p);
  };
  for (K* k : {&g0, &gd, &gf}) k->k.indirect_host();
  args(q0, {xbm.ptr(), xq0.ptr(), xs(xq0)});
  q0.k.arg(3, C);
  args(qf, {x.ptr(), xq.ptr(), xs(xq)});
  qf.k.arg(3, C);
  d.run([&](l0::CmdList& l) { l.launch(q0.k, (C + 3) / 4); l.launch(qf.k, (C + 3) / 4); });
  if (x3) {   // xqr: the rotated rows' int8 by q4_rot_x_quant from fp32
    K rq(d, qk::rot_x_quant_variant(D == 2560 ? qk::kFlashNext : qk::kQwen4Moe), "q4_rot_x_quant", 16);
    args(rq, {xr.ptr(), xqr.ptr(), xs(xqr)});
    d.run([&](l0::CmdList& l) { l.launch(rq.k, D / 128, C); });
    const std::vector<uint8_t> got = d.read<uint8_t>(xqr, xqb);
    size_t bad = 0;
    std::vector<int8_t> q(D);
    std::vector<float> sc(G);
    for (uint32_t t = 0; t < C; ++t) {
      std::vector<float> row(xrf.begin() + size_t(t) * D, xrf.begin() + size_t(t + 1) * D);
      rotq_ref::rotate(row, 128, rotq_ref::kInt3Scale, nullptr);
      rotq_ref::quant_g64(row, q.data(), sc.data());
      for (uint32_t k = 0; k < D; ++k) bad += uint8_t(q[k]) != got[size_t(t) * D + k];
      bad += std::memcmp(sc.data(), got.data() + size_t(C) * D + size_t(t) * G * 4, G * 4) != 0;
    }
    std::printf("q4_rot_x_quant D %u C %u: %zu words / row scales differ from rotq_ref; spill %u B\n", D, C, bad,
                rq.spill());
    CHECK_EQ(bad, size_t(0));
    CHECK_EQ(rq.spill(), 0u);
  }
  {   // the quantiser from fp32
    const std::vector<uint8_t> got = d.read<uint8_t>(xq, xqb);
    size_t bad = 0;
    std::vector<int8_t> q(D);
    std::vector<float> sc(G);
    for (uint32_t t = 0; t < C; ++t) {
      rotq_ref::quant_g64(std::vector<float>(xf.begin() + size_t(t) * D, xf.begin() + size_t(t + 1) * D), q.data(),
                          sc.data());
      for (uint32_t k = 0; k < D; ++k) bad += uint8_t(q[k]) != got[size_t(t) * D + k];
      bad += std::memcmp(sc.data(), got.data() + size_t(C) * D + size_t(t) * G * 4, G * 4) != 0;
    }
    std::printf("pf_moe_i8_quant _F32 %s C %u: %zu words / row scales differ from quant_g64; spill %u B\n",
                base.c_str(), C, bad, qf.spill());
    CHECK_EQ(bad, size_t(0));
  }
  const auto gu = [&](K& k, l0::Mem& h, l0::Mem& hq, uint32_t mode, bool dmp) {
    args(k, {items.ptr(), xq.ptr(), xs(xq), W, gsh, h.ptr(), hq.ptr(), hs(hq), row_tok.ptr()});
    k.k.arg(9, mode);
    k.k.arg_ptr(10, d.sig());
    uint32_t a = 11;
    if (x3) {
      k.k.arg_ptr(a++, xqr.ptr());
      k.k.arg_ptr(a++, xs(xqr));
    }
    if (dmp) k.k.arg_ptr(a++, dump.ptr());
  };
  const uint32_t gx = NG / qk::pf_moe_i8_gu_cols(E, NG);
  gu(g0, h0, hq0, 2u, false);   // the bf16 form's h, every row
  d.run([&](l0::CmdList& l) { l.launch(g0.k, gx, n_it); });
  const std::vector<uint16_t> hb = d.read<uint16_t>(h0, size_t(RT) * I);
  const uint32_t mode = x3 ? 2u : 0u;
  gu(gd, h1, hqd, mode, true);
  gu(gf, h2, hqf, mode, false);
  d.run([&](l0::CmdList& l) { l.launch(gd.k, gx, n_it); l.launch(gf.k, gx, n_it); });
  const std::vector<float> df = d.read<float>(dump, size_t(RT) * I), f1 = d.read<float>(h1, size_t(RT) * I),
                           f2 = d.read<float>(h2, size_t(RT) * I);
  const std::vector<uint8_t> qd = d.read<uint8_t>(hqd, hqb), qff = d.read<uint8_t>(hqf, hqb);
  size_t bad_r = 0, bad_q = 0, n_rows = 0;
  std::vector<int8_t> q(I);
  std::vector<float> sc(HG);
  for (uint32_t r = 0; r < RT; ++r) {
    if (kind[r] < 0) continue;
    ++n_rows;
    const bool fp32_row = x3 && kind[r] == 0;   // an _X3 routed row: fp32 h out, no int8 epilogue
    const std::vector<float>& src = fp32_row ? f1 : df;
    for (uint32_t c = 0; c < I; ++c) bad_r += common::f32_to_bf16(src[size_t(r) * I + c]) != hb[size_t(r) * I + c];
    if (fp32_row) {
      bad_r += std::memcmp(&f1[size_t(r) * I], &f2[size_t(r) * I], size_t(I) * 4) != 0;
      continue;
    }
    rotq_ref::quant_g64(std::vector<float>(df.begin() + size_t(r) * I, df.begin() + size_t(r + 1) * I), q.data(),
                        sc.data());
    for (uint32_t c = 0; c < I; ++c) {
      bad_q += uint8_t(q[c]) != qd[size_t(r) * I + c];
      bad_q += qd[size_t(r) * I + c] != qff[size_t(r) * I + c];
    }
    for (uint32_t g = 0; g < HG; ++g) {
      const size_t o = size_t(RT) * I + ((size_t(r / 8) * HG + g) * 8 + r % 8) * 4;
      bad_q += std::memcmp(&sc[g], &qd[o], 4) != 0;
      bad_q += std::memcmp(&qd[o], &qff[o], 4) != 0;
    }
  }
  size_t bad_sh = 0;
  if (!x3) {   // bf16_rows 1: the shared rows' bf16 h
    l0::Mem hsh = d.filled(size_t(RT) * I * 2, 0u);
    gu(gf, hsh, hqf, 1u, false);
    d.run([&](l0::CmdList& l) { l.launch(gf.k, gx, n_it); });
    const std::vector<uint16_t> vs = d.read<uint16_t>(hsh, size_t(RT) * I);
    for (uint32_t r = 0; r < RT; ++r)
      if (kind[r] == 1)
        for (uint32_t c = 0; c < I; ++c) bad_sh += vs[size_t(r) * I + c] != hb[size_t(r) * I + c];
  }
  std::printf("%s _F32 C %u (%u items, %zu rows): h against the bf16 form %zu, int8 h / scales against quant_g64 and "
              "_DUMP %zu, shared bf16 rows %zu differ; spill %u B (the bf16-h form's %u B)\n",
              gv.c_str(), C, n_it, n_rows, bad_r, bad_q, bad_sh, gf.spill(), g0.spill());
  CHECK_EQ(bad_r + bad_q + bad_sh, size_t(0));
  CHECK_EQ(qf.spill(), 0u);
  if (time) {
    time_pair(d, "pf_moe_i8_quant: bf16 x against fp32 x", [&](l0::CmdList& l) { l.launch(q0.k, (C + 3) / 4); },
              [&](l0::CmdList& l) { l.launch(qf.k, (C + 3) / 4); });
    if (x3) {
      K hqk(d, gv, "pf_moe_i8_hquant", 64);
      args(hqk, {h0.ptr(), hq0.ptr(), hs(hq0)});
      hqk.k.arg(3, RT);
      time_pair(d, "gate||up: _X3 bf16 h + hquant against _F32", [&](l0::CmdList& l) {
        l.launch(g0.k, gx, n_it);
        l.launch(hqk.k, (RT + 3) / 4);
      }, [&](l0::CmdList& l) { l.launch(gf.k, gx, n_it); });
    } else {
      gu(g0, h0, hq0, 0u, false);
      gu(gf, h2, hqf, 0u, false);
      time_pair(d, "gate||up: int8 h against _F32's", [&](l0::CmdList& l) { l.launch(g0.k, gx, n_it); },
                [&](l0::CmdList& l) { l.launch(gf.k, gx, n_it); });
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  const bool timing = argc > 1 && std::string(argv[1]) == "--time";
  if (l0::Context::gpu_count() < 1) {
    std::printf("SKIP: no GPU\n");
    return 77;
  }
  Dev d;
  if (argc > 1 && std::string(argv[1]) == "--q4m") {
    for (const bool even : {false, true}) {
      q4m(d, moe_ref::e256_shape(), kernels::pf_moe::kQ4AixWgN / 2, even);
      q4m(d, {kE, kK, kD, qk::kInter, kRn}, kernels::pf_moe::kQ4WgN / 2, even);
    }
    std::printf("qwen4exp_pf_glue_test --q4m OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--tp-aix") {
    for (const uint32_t C : {2048u, 4096u, 8192u})
      for (const bool tbl : {false, true}) tp_aix(d, moe_ref::e256_shape(), qk::kQwen4Moe, C, tbl);
    std::printf("qwen4exp_pf_glue_test --tp-aix OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--tp-combine") {
    for (const uint32_t C : {8u, 37u, 124u, 256u, 512u, 1024u, 2048u, 4096u, 8192u}) {
      tp_combine(d, moe_ref::e256_shape(), qk::kQwen4Moe, C);
      tp_combine(d, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C);
    }
    std::printf("qwen4exp_pf_glue_test --tp-combine OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--fp32-ops") {
    const bool t = argc > 2 && std::string(argv[2]) == "--time";
    // the experts: q4m one card (2048 x 1024) and a tp card (2048 x 512), Flash-Next's (2560 x 1280, a tp card's
    // 2560 x 640, its int3 layers' _X3)
    const moe_ref::Shape q4m = moe_ref::e256_shape(), fn{kE, kK, kD, qk::kInter, kRn};
    for (const uint32_t C : {37u, 1024u, 4096u})
      for (const char* tb : {"", "_TBL"}) {
        moe_ref::Shape q4t = q4m, fnt = fn;
        q4t.inter = qk::tp_inter(qk::kQwen4Moe);
        fnt.inter = qk::tp_inter(qk::kFlashNext);
        moe_f32(d, std::string("pf_moe_i8gu_K2048_N1024") + tb, q4m, C, false, t);
        moe_f32(d, std::string("pf_moe_i8gu_K2048_N512") + tb, q4t, C, false, t);
        moe_f32(d, std::string("pf_moe_i8gu_K2560_N1280") + tb, fn, C, false, t);
        moe_f32(d, std::string("pf_moe_i8gu_K2560_N640") + tb, fnt, C, false, t);
        moe_f32(d, std::string("pf_moe_i8gu_K2560_N640") + tb + "_X3", fnt, C, true, t);
      }
    // the GDN head and the attention gate: q4m GDN 16 / 32 (a tp card 8 / 16), attention 16 / 2 (8 / 1);
    // Flash-Next GDN 16 / 48 (8 / 24), attention 24 / 2 (12 / 1); the sigmoid gate's forms
    const auto built = [](const std::string& v) {
      const bool b = std::ifstream(kernels::path(kernels::fp32_form(v, true))).good();
      if (!b) std::printf("%s: not built, skipped\n", kernels::fp32_form(v, true).c_str());
      return b;
    };
    for (const uint32_t C : {37u, 1024u, 4096u}) {
      for (const char* sfx : {"_SIG_OB", "_SIG_OB_PB"})
        for (const auto& [gk, gv, n] : {std::tuple{16u, 32u, "pf_gated_head_GK16V32"}, std::tuple{16u, 48u, "pf_gated_head"},
                                       std::tuple{8u, 16u, "pf_gated_head_GK8V16"}, std::tuple{8u, 24u, "pf_gated_head_GK8V24"}})
          if (built(n + std::string(sfx))) head_f32(d, gk, gv, n + std::string(sfx), sfx[7] == '_', C, t);
      for (const bool kv8 : {false, true}) {
        const std::string g = kv8 ? "pf_attn_gate_kv8" : "pf_attn";
        for (const auto& [qh, kvh, sfx] : {std::tuple{16u, 2u, "_Q16KV2"}, std::tuple{8u, 1u, "_Q8KV1"},
                                           std::tuple{24u, 2u, ""}, std::tuple{12u, 1u, "_Q12KV1"}})
          if (built(g + sfx)) gate_f32(d, qh, kvh, g + sfx, kv8, C, t);
      }
    }
    std::printf("qwen4exp_pf_glue_test --fp32-ops OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--had-f32") {
    const bool t = argc > 2 && std::string(argv[2]) == "--time";
    // Qwen3.8: GDN 16 / 48 heads (a tp card 8 / 24), attention 24 / 4 (12 / 2)
    for (const uint32_t C : {37u, 512u, 2048u, 2820u, 4096u, 8192u}) {
      for (const char* sfx : {"_OB", "_PB"}) head_f32(d, 16, 48, std::string("pf_gated_head") + sfx, sfx[1] == 'P', C, t);
      head_f32(d, 8, 24, "pf_gated_head_GK8V24_OB", false, C, t);
      gate_f32(d, 24, 4, "pf_attn", false, C, t);
      gate_f32(d, 24, 4, "pf_attn_gate_kv8", true, C, t);
      gate_f32(d, 12, 2, "pf_attn_Q12KV2", false, C, t);
      gate_f32(d, 12, 2, "pf_attn_gate_kv8_Q12KV2", true, C, t);
    }
    std::printf("qwen4exp_pf_glue_test --had-f32 OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--had") {
    const bool t = argc > 2 && std::string(argv[2]) == "--time";
    // the chunks the walks run (one card 4096; tp 2048 at a 4096-row prompt, 8192 past it) in their GDN calls
    for (const qk::Q4Shapes* sh : {&qk::kQwen4Moe, &qk::kFlashNext})
      for (const bool tp : {false, true}) {
        const uint32_t v = tp ? sh->gdn_v_heads / 2 : sh->gdn_v_heads;
        const uint32_t w = v == 48 ? 256 : v == 32 ? 512 : v == 16 ? 1024 : 8192;
        for (const uint32_t C : tp ? std::vector<uint32_t>{2048u, 8192u} : std::vector<uint32_t>{4096u})
          had_fold(d, *sh, tp, C, std::min(w, C), t);
      }
    for (const qk::Q4Shapes* sh : {&qk::kQwen4Moe, &qk::kFlashNext})
      for (const bool tp : {false, true})
        for (const bool kv8 : {false, true})
          for (const uint32_t C : tp ? std::vector<uint32_t>{2048u, 8192u} : std::vector<uint32_t>{4096u})
            gate_fold(d, *sh, tp, kv8, C, t);
    std::printf("qwen4exp_pf_glue_test --had OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--moe-i8") {
    for (const bool tp : {false, true})
      for (const uint32_t C : {512u, 1024u, 2048u, 4096u, 8192u}) {
        moe_i8(d, moe_ref::e256_shape(), qk::kQwen4Moe, C, tp);
        moe_i8(d, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C, tp);
      }
    std::printf("qwen4exp_pf_glue_test --moe-i8 OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--moe-i8-x3") {
    const bool t = argc > 2 && std::string(argv[2]) == "--time";
    for (const uint32_t C : {512u, 2048u, 8192u}) moe_i8_x3(d, C, t);
    std::printf("qwen4exp_pf_glue_test --moe-i8-x3 OK\n");
    return 0;
  }
  if (argc > 2 && std::string(argv[1]) == "--x3-against") {
    const bool q4 = std::string(argv[2]) == "q4gemm";
    std::vector<uint32_t> rows = {512, 2048, 8192};
    bool same = false;
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split_csv(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--same") same = v != "0";
    }
    for (const uint32_t C : rows)
      if (x3_against(d, q4, C, same) == 77) return 77;
    std::printf("qwen4exp_pf_glue_test --x3-against %s OK\n", argv[2]);
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--form-against") {
    std::vector<uint32_t> rows = {2048, 4096, 8192};
    std::vector<std::string> shapes = {"q4m", "fn", "q4m-tp", "fn-tp"};
    bool same = false;
    std::string b_dir;
    for (int i = 2; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split_csv(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--shapes") shapes = split_csv(v);
      else if (k == "--same") same = v != "0";
      else if (k == "--b-dir") b_dir = v;
    }
    const auto want = [&](const char* n) { return std::find(shapes.begin(), shapes.end(), n) != shapes.end(); };
    int ran = 0;
    for (const bool tp : {false, true})
      for (const uint32_t C : rows) {
        if (want(tp ? "q4m-tp" : "q4m")) ran += form_against(d, moe_ref::e256_shape(), qk::kQwen4Moe, C, tp, same, b_dir) == 0;
        if (want(tp ? "fn-tp" : "fn")) ran += form_against(d, {kE, kK, kD, qk::kInter, kRn}, qk::kFlashNext, C, tp, same, b_dir) == 0;
      }
    if (!ran) {
      std::printf("SKIP: no extra form of the l0 expert GEMMs is built for these shapes\n");
      return 77;
    }
    std::printf("qwen4exp_pf_glue_test --form-against OK\n");
    return 0;
  }
  if (argc > 1 && std::string(argv[1]) == "--glue-form-against") {
    GlueFormOpts o;
    std::vector<uint32_t> rows = {1, 37, 63, 64, 65, 2048, 4096};
    std::vector<std::string> shapes = {"fn", "q4m"};
    for (int i = 2; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split_csv(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--shapes") shapes = split_csv(v);
      else if (k == "--same") o.same = v != "0";
      else if (k == "--b-dir") o.b_dir = v;
      else if (k == "--time-from") o.time_from = uint32_t(std::stoul(v));
      else if (k == "--pairs") o.pairs = std::stoi(v);
    }
    return glue_form_against(d, o, rows, shapes);
  }
  if (argc > 2 && std::string(argv[1]) == "--glue-against") {
    GlueOpts o;
    o.a_dir = argv[2];
    std::vector<uint32_t> rows = {2048, 4096, 8192};
    std::vector<std::string> shapes = {"q4m", "fn"};
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split_csv(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--shapes") shapes = split_csv(v);
      else if (k == "--same") o.same = v != "0";
    }
    return glue_against(d, o, rows, shapes);
  }
  if (argc > 2 && std::string(argv[1]) == "--moe-i8-against") {
    const auto split = [](const std::string& v, char c = ',') { return split_csv(v, c); };
    const auto geom = [&](const std::string& v) {   // "1x20x1x8": gate||up WGM x WGN, down WGM x WGN
      const std::vector<std::string> p = split(v, 'x');
      return I8Geom{uint32_t(std::stoul(p[0])), uint32_t(std::stoul(p[1])), uint32_t(std::stoul(p[2])),
                    uint32_t(std::stoul(p[3]))};
    };
    I8Opts o;
    o.a_dir = argv[2];
    std::vector<uint32_t> rows = {2048, 4096, 8192};
    std::vector<std::string> shapes = {"q4m", "fn", "q4m-tp", "fn-tp"};
    for (int i = 3; i + 1 < argc; i += 2) {
      const std::string k = argv[i], v = argv[i + 1];
      if (k == "--rows") {
        rows.clear();
        for (const std::string& r : split(v)) rows.push_back(uint32_t(std::stoul(r)));
      } else if (k == "--shapes") shapes = split(v);
      else if (k == "--b-dir") o.b_dir = v;
      else if (k == "--a-geom") o.a_geom = geom(v), o.a_geom_set = true;
      else if (k == "--b-geom") o.b_geom = geom(v), o.b_geom_set = true;
      else if (k == "--check") o.check = v != "0";
      else if (k == "--same") o.same = v != "0";
    }
    return moe_i8_against(d, o, rows, shapes);
  }
  const std::vector<uint32_t> routes = route(d, timing);
  const l0::Mem rt = d.up(routes), x = d.up(random_bf16(size_t(kC) * kD, -0.5f, 0.5f, 600));
  const Sorted s = sort(d, rt, kC);
  gather_gate_up(d, s, x, timing);
  if (timing) gate_up_wide(d, routes, d.read<uint16_t>(x, size_t(kC) * kD));
  combines(d, rt, s, timing);
  downs(d, s, timing);
  std::printf("qwen4exp_pf_glue_test OK\n");
  return 0;
}
