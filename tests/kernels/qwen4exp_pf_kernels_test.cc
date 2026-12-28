// Qwen3.8-Flash-Next's prefill kernels on the card, at the real shapes, against
// tests/kernels/qwen4exp_pf_ref.h / qwen4exp_ref.h and against the dense prefill GEMMs the grouped ones are built
// from. Needs a B70, no checkpoint (synthetic weights). Every binary is one runtime/qwen4exp/qwen4exp_prefill.cc
// binds (kernels::qwen4exp names), plus pf_gemm_T0_SILU for the dense comparison.
//
//   1. the slabs: pf_dequant_slab at qkv||z 2560 x 16384 (whole slabs), pf_int4_slab at out / o 6144 x 2560
//      (the 512-column tail), q4_pf_bf16_slab at the HC down||inject 10240 x 336 (one 512-column slab, 176 zero
//      columns) exact; the HC down through pf_gemm_T0 at pitch 512 within cosine 0.99999 of fp64;
//   2. HC at M = 2048: combine _E / _S1 / _Y / _X / _Y_NN and the up-mix at pitch 512 bitwise q4ref's; the combines,
//      tp's folds and the _RS forms at every chunk width of the three shape sets;
//   3. the indexer over chunks (q4_qsa_prep _PF + q4_qsa_ring: q, the compressed keys, the tail ring == decode's) and
//      score + select at M = 2048 over a sparse chunk - bitwise; the deep select of 16-row chunks (q4_qsa_cand +
//      q4_qsa_select_cand) == q4_qsa_select across its threshold and at 1M;
//   4. the PLE over a chunk: q4_ple_gather _PF (the tables in device memory behind the pointer table) ids / rows,
//      and gate / conv / ring == q4pf::ple_chunk bitwise, through chunks 5, 16, 17, 40 at every chunk width, on
//      Flash-Next and Qwen4-35B-A3B; the staged rows' gathers, and those of 1..8 rows;
//   5. the router over the chunk (pf_ab_proj rows bitwise decode's gemv_bf16) and decode's q4_route on grid (1, C):
//      ids exact (q4ref::route over the device's logits);
//   6. the MoE block over C = 64: sort / gather exact; the dequantised blocks exact (block 512 the
//      shared expert in both forms); GROUPED == DENSE, bitwise, per (token, slot): gate||up (every batch) against
//      pf_gemm_T0_SILU, down against rne(pf_gemm_T0), for the busiest expert, expert 0 when routed and the shared
//      expert; the combine exactly q4pf's; the chunk REVERSED leaves every (token, slot)'s h and y and every token's
//      y bitwise; replay bitwise; and the sort at C = 2048 on the adversaries (all to 10 experts over 255 / 256 / 511,
//      the 1200-tile bound);
//   7. the attention: pf_flash_attn_Q24KV2 against fp64 causal on the dense rows of chunks (0,
//      2048) and (2000, 2048) (its 51 dense rows); q4_pf_sparse_attn against sparse_attn_fp64 (cosine >= 0.99999)
//      at chunk starts 2048 (rows 3..), 4096, 30000, 131072 and a 300-row tail; replay
//      bitwise; pf_attn_gate over the sparse O within 1 bf16 ulp of rne(rne(o) x sigmoid(gate)).
// --bench-hc (alone, timing only): the gated residual's GEMMs at a 4096-row chunk (bench_hc).
// --bench-hc-down / --bench-hc-seq (alone): the down's work-group heights over 1024..16384 rows (bench_hc_down); the
// l0-int8 gated residual over xn against the norm on load at 4096 and 8192 rows (bench_hc_seq).
// (gdn_chunk_q4 against decode's gdn_step + prep_gated_head_M1_SIG lives in tests/runtime/qwen4exp_prefill_test.cc's
// `gdn` mode: it needs the runtime's gdn_chunk_q4.)
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <span>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/repack.h"
#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "kernels/qwen4exp_pf_ref.h"
#include "kernels/qwen4exp_ref.h"
#include "kernels/rotq_ref.h"
#include "kernels/slab_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "loader/qwen4exp_ple_hash.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"

namespace {

namespace kq = kernels::qwen4exp;
namespace qr = q4ref;
namespace qp = q4pf;
using qr::f32;
using qr::rf;
using qr::rne;
using runtime::prefill::arg_val;
using runtime::prefill::KernelArg;
using runtime::prefill::PtrArg;

constexpr uint32_t kC = kq::kPfC;
const uint32_t H = kq::kHidden, HCN = kq::kHcN, HD = kq::kHd, QH = kq::kQHeads, KVH = kq::kKvHeads, QN = QH * HD,
               KVN = KVH * HD, I = kq::kInter;
constexpr uint32_t kListRow = kq::kListRow, kCountW = kq::kCountWord;

static_assert(kq::kPfC == qp::kC && kq::kPfTm == qp::kTm && kq::kPfKt == qp::kKt, "the prefill constants moved");
static_assert(kq::pf_hdr::words() == qp::hdr_words(), "the sort's header width moved");

struct Rng {
  uint64_t s;
  explicit Rng(uint64_t seed) : s(seed * 0x9E3779B97F4A7C15ull + 1) {}
  uint32_t u32() {
    s ^= s << 13;
    s ^= s >> 7;
    s ^= s << 17;
    return uint32_t(s >> 16);
  }
  float uni(float lo, float hi) { return lo + (hi - lo) * float(u32() & 0xFFFFFF) / float(0x1000000); }
};
std::vector<uint16_t> rbf16(size_t n, float lo, float hi, uint64_t seed) {
  Rng r(seed);
  std::vector<uint16_t> v(n);
  for (uint16_t& e : v) e = rne(r.uni(lo, hi));
  return v;
}
std::vector<float> rf32(size_t n, float lo, float hi, uint64_t seed) {
  Rng r(seed);
  std::vector<float> v(n);
  for (float& e : v) e = r.uni(lo, hi);
  return v;
}
std::vector<float> rbv(size_t n, float lo, float hi, uint64_t seed) {   // fp32 holding bf16 values
  std::vector<float> v = rf32(n, lo, hi, seed);
  for (float& e : v) e = rf(e);
  return v;
}
std::vector<uint32_t> rblocks(size_t words, uint64_t seed) {
  std::vector<uint32_t> v(words);
  Rng r(seed);
  for (size_t t = 0; t < words / 136; ++t) {
    uint32_t* tile = v.data() + t * 136;
    for (int i = 0; i < 128; ++i) tile[i] = r.u32();
    for (int i = 0; i < 8; ++i)
      tile[128 + i] = uint32_t(common::f32_to_f16(r.uni(0.01f, 0.05f))) |
                      (uint32_t(common::f32_to_f16(r.uni(0.01f, 0.05f))) << 16);
  }
  return v;
}
double cosine(const double* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += a[i] * b[i];
    aa += a[i] * a[i];
    bb += double(b[i]) * b[i];
  }
  return (aa == 0 && bb == 0) ? 1.0 : ab / std::sqrt(aa * bb);
}

struct Dev {
  l0::Context ctx{0};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  runtime::prefill::Context cx{ctx};
  runtime::prefill::KernelCache kc{ctx};
  l0::Mem ctrl{ctx, l0::MemKind::Shared, sizeof(runtime::Control)};
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 64));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(bytes, 64));
    imm.fill(m.ptr(), 0u, std::max<size_t>(bytes, 64));
    return m;
  }
  template <class T>
  std::vector<T> rd(const l0::Mem& m, size_t n, size_t off_elems = 0) {
    std::vector<T> v(n);
    imm.copy(v.data(), static_cast<const T*>(m.ptr()) + off_elems, n * sizeof(T));
    return v;
  }
  void set_ctl(uint32_t pos, uint32_t n) {
    std::memset(ctrl.ptr(), 0, ctrl.size());
    ctrl.as<runtime::Control>()->pos = pos;
    ctrl.as<runtime::Control>()->n_active = n;
  }
  void go(const std::string& v, const char* entry, uint32_t gx, uint32_t gy, uint32_t gz,
          std::initializer_list<KernelArg> args) {
    cx.launch(kc(v, entry), gx, gy, gz, args);
    cx.wait();
  }
};

std::vector<float> rope_table(uint32_t rows) {   // fp32 [rows][2][32] (the loader's form; any table serves)
  std::vector<float> t(size_t(rows) * 64);
  for (uint32_t p = 0; p < rows; ++p)
    for (uint32_t i = 0; i < 32; ++i) {
      const double a = double(p) * std::pow(1e7, -double(2 * i) / 64.0);
      t[size_t(p) * 64 + i] = float(std::cos(a));
      t[size_t(p) * 64 + 32 + i] = float(std::sin(a));
    }
  return t;
}

// ---- 1. the slabs ------------------------------------------------------------------------------------------------
uint32_t slab_width(uint32_t N, uint32_t n0) { return N - n0 >= kq::kPfSlab ? kq::kPfSlab : (N - n0 + 255) / 256 * 256; }

void slabs(Dev& dv) {
  // int4 layout 0: qkv||z whole slabs; out / o with the 512 tail; tp's halves of q||gate||k||v and out / o, and
  // Qwen4-35B-A3B's q||gate||k||v
  for (const auto& [K, N] : {std::pair{H, kq::kQkvzN}, {kq::kGdnZN, H}, {2560u, 6656u}, {3072u, 2560u}, {2048u, 4608u}}) {
    const bool tail = kq::pf_int4_slab_tail(N);
    Rng r(1 + K + N);
    std::vector<uint32_t> words(size_t(K / 8) * N);
    for (uint32_t& w : words) w = r.u32();
    std::vector<uint16_t> sc(size_t(K / 64) * N);
    for (uint16_t& s : sc) s = common::f32_to_f16(r.uni(0.01f, 0.05f));
    l0::Mem dw = dv.up(words), ds = dv.up(sc), slab = dv.zeros(size_t(K) * kq::kPfSlab * 2);
    for (uint32_t n0 = 0; n0 < N;) {
      const uint32_t ns = slab_width(N, n0);
      if (tail)
        dv.go(kq::pf_int4_slab_variant(K, N), "pf_int4_slab_dequant", ns / 16, K / 64, 1,
              {PtrArg(dw.ptr()), PtrArg(ds.ptr()), PtrArg(slab.ptr()), arg_val(n0), arg_val(ns)});
      else
        dv.go(kq::pf_int4_slab_variant(K, N), "pf_dequant_slab", ns / 16, K / 64, 1,
              {PtrArg(dw.ptr()), PtrArg(ds.ptr()), PtrArg(slab.ptr()), arg_val(n0)});
      if (tail || n0 == 0 || n0 + ns == N)
        CHECK(dv.rd<uint16_t>(slab, size_t(K) * ns) == slab_ref::dequant_slab(words.data(), sc.data(), K, N, n0, ns));
      n0 += ns;
    }
  }
  // the HC down||inject: one 512-wide bf16 slab (336 used), through pf_gemm_T0 at pitch 512
  const uint32_t K = HCN, N = kq::kHcDownN, C = 37, LD = kq::kPfHcDownLd;
  const std::vector<uint16_t> wr = rbf16(size_t(N) * K, -0.02f, 0.02f, 3);
  std::vector<uint16_t> wt(wr.size());
  common::repack_bf16_tiled(wr.data(), K, N, wt.data());
  const std::vector<uint16_t> x = rbf16(size_t(kC) * K, -1.f, 1.f, 4);
  l0::Mem dw = dv.up(wt), dx = dv.up(x), slab = dv.zeros(size_t(K) * LD * 2), part = dv.up(std::vector<float>(size_t(kC) * LD, 7.0f));
  dv.go(kq::pf_bf16_slab_variant(K, N), "kol_pf_bf16_slab", LD / 16, K / 8, 1,
        {PtrArg(dw.ptr()), PtrArg(slab.ptr()), arg_val(0u), arg_val(LD)});
  CHECK(dv.rd<uint16_t>(slab, size_t(K) * LD) == slab_ref::bf16_slab(wt.data(), K, N, 0, LD));
  const runtime::prefill::GemmBatch gb{C, K, LD, 1, K, LD, LD, 0, 0, 0};
  runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, dx.as<uint16_t>(), slab.as<uint16_t>(), part.as<float>(), false);
  dv.cx.wait();
  const std::vector<float> got = dv.rd<float>(part, size_t(C) * LD);
  double worst = 1.0;
  for (uint32_t m = 0; m < C; m += 6) {
    std::vector<double> want(N, 0.0);
    for (uint32_t n = 0; n < N; ++n)
      for (uint32_t k = 0; k < K; ++k) want[n] += double(f32(x[size_t(m) * K + k])) * f32(wr[size_t(n) * K + k]);
    worst = std::min(worst, cosine(want.data(), got.data() + size_t(m) * LD, N));
    for (uint32_t n = N; n < LD; ++n) CHECK_EQ(got[size_t(m) * LD + n], 0.0f);   // the padding columns: exact zeros
  }
  CHECK(worst >= 0.99999);
  std::printf("1. slabs exact (int4 qkv||z 2560 x 16384, int4 out / o 6144 x 2560 = 1024 + 1024 + 512, "
              "int4 2560 x 6656, 3072 x 2560, 2048 x 4608, bf16 HC down "
              "10240 x 336 in one 512 slab); the HC down through pf_gemm_T0 at pitch 512: rows worst cosine %.7f, the "
              "padding exact zeros\n", worst);
}

// ---- 2. the HC at M = 2048 ---------------------------------------------------------------------------------------
void hc(Dev& dv) {
  const uint32_t C = 37;
  const std::vector<uint16_t> H0 = rbf16(size_t(kC) * HCN, -2.f, 2.f, 10);
  const std::vector<float> w = rbv(HCN, 0.5f, 1.5f, 11);
  std::vector<float> inj(size_t(kC) * 4);
  for (size_t i = 0; i < inj.size(); ++i) inj[i] = rf(0.5f + 0.125f * float(i % 13));
  const std::vector<float> slices = rf32(size_t(kC) * H, -0.5f, 0.5f, 12);
  const std::vector<uint16_t> y = rbf16(size_t(kC) * H, -1.f, 1.f, 13);
  l0::Mem dw = dv.up(w), di = dv.up(inj), ds = dv.up(slices), dy = dv.up(y);
  dv.set_ctl(4000, C);
  struct V { kq::HcSrc src; bool norm; };
  for (const V v : {V{kq::HcSrc::Embed, true}, V{kq::HcSrc::Slices, true}, V{kq::HcSrc::Y, true}, V{kq::HcSrc::None, true},
                    V{kq::HcSrc::Y, false}}) {
    l0::Mem dh = dv.up(H0), dxn = dv.zeros(size_t(kC) * HCN * 2);
    const void* src = v.src == kq::HcSrc::Slices ? ds.ptr() : dy.ptr();
    dv.go(kq::pf_hc_combine_norm_variant(v.src, v.norm), "q4_hc_combine_norm", 4, C, 1,
          {PtrArg(dv.ctrl.ptr()), PtrArg(dh.ptr()), PtrArg(src), PtrArg(di.ptr()), PtrArg(dw.ptr()), PtrArg(dxn.ptr())});
    const std::vector<uint16_t> Hd = dv.rd<uint16_t>(dh, size_t(C) * HCN), xd = dv.rd<uint16_t>(dxn, size_t(C) * HCN);
    for (uint32_t m = 0; m < C; ++m) {
      std::vector<uint16_t> Hh(H0.begin() + size_t(m) * HCN, H0.begin() + size_t(m + 1) * HCN), xh(HCN, 0), ym(H);
      for (uint32_t k = 0; k < H; ++k) ym[k] = v.src == kq::HcSrc::Slices ? rne(slices[size_t(m) * H + k]) : y[size_t(m) * H + k];
      const qr::HcSrc hs = v.src == kq::HcSrc::Embed ? qr::HcSrc::Embed : v.src == kq::HcSrc::None ? qr::HcSrc::None : qr::HcSrc::Y;
      qr::hc_combine_norm(Hh.data(), hs, ym.data(), inj.data() + size_t(m) * 4, w.data(), v.norm ? xh.data() : nullptr);
      CHECK(std::equal(Hh.begin(), Hh.end(), Hd.begin() + size_t(m) * HCN));
      if (v.norm) CHECK(std::equal(xh.begin(), xh.end(), xd.begin() + size_t(m) * HCN));
    }
  }
  const std::vector<float> down = rf32(size_t(kC) * kq::kPfHcDownLd, -6.f, 6.f, 14);
  const std::vector<uint16_t> upw = rbf16(size_t(kq::kHcLow) * HCN, -0.15f, 0.15f, 15), xn = rbf16(size_t(kC) * HCN, -2.f, 2.f, 16);
  l0::Mem dd = dv.up(down), du = dv.up(upw), dxn = dv.up(xn), dx = dv.zeros(size_t(kC) * H * 2), dinj = dv.zeros(size_t(kC) * 16);
  dv.go(kq::pf_hc_up_mix_variant(kq::kPfC, false), "q4_hc_up_mix", H / kq::kPfHcUpCols, (C + kq::kPfHcUpRows - 1) / kq::kPfHcUpRows, 1,
        {PtrArg(dv.ctrl.ptr()), PtrArg(dd.ptr()), PtrArg(du.ptr()), PtrArg(dxn.ptr()), PtrArg(dx.ptr()), PtrArg(dinj.ptr())});
  const std::vector<uint16_t> xd = dv.rd<uint16_t>(dx, size_t(C) * H);
  const std::vector<float> id = dv.rd<float>(dinj, size_t(C) * 4);
  for (uint32_t m = 0; m < C; ++m) {
    std::vector<uint16_t> xh(H);
    float ih[4];
    qr::hc_up_mix(down.data() + size_t(m) * kq::kPfHcDownLd, true, upw.data(), xn.data() + size_t(m) * HCN, xh.data(), ih);
    CHECK(std::equal(xh.begin(), xh.end(), xd.begin() + size_t(m) * H));
    for (uint32_t s = 0; s < 4; ++s) CHECK_EQ(qr::as_u32(id[m * 4 + s]), qr::as_u32(ih[s]));
  }
  std::printf("2. the HC at M = %u over %u rows: combine _E / _S1 / _Y / _X / _Y_NN (H, xn) and the up-mix at pitch 512 "
              "(x, inj) bitwise q4ref's\n", kC, C);
}

// The combine at every chunk width and shape set: _E / _S1 / _X (and _Y / _Y_NN on a MoE set), tp's fold of two partials
// _S2 / _B2 (and _NN; its slices sit a chunk width apart), and the _RS forms (a row's four rstd in xn's place)
qr::Shape twin(const kq::Q4Shapes& s) {
  return {s.hidden, s.hc_low, s.q_heads, s.kv_heads, s.top_k, s.inter, s.ple_dim, s.gdn_k_heads, s.gdn_v_heads};
}
void hc_widths(Dev& dv) {
  const uint32_t C = 21;
  for (const kq::Q4Shapes* sh : {&kq::kFlashNext, &kq::kQwen4Moe, &kq::kQwen4Dense}) {
    const uint32_t D = sh->hidden, HN = sh->hc_n();
    const qr::Shape z = twin(*sh);
    const std::vector<uint16_t> H0 = rbf16(size_t(C) * HN, -2.f, 2.f, 17), y = rbf16(size_t(2) * C * D, -1.f, 1.f, 18);
    const std::vector<float> w = rbv(HN, 0.5f, 1.5f, 19), sl = rf32(size_t(2) * C * D, -0.5f, 0.5f, 20);
    std::vector<float> inj(size_t(C) * 4);
    for (size_t i = 0; i < inj.size(); ++i) inj[i] = rf(0.5f + 0.125f * float(i % 13));
    l0::Mem dw = dv.up(w), di = dv.up(inj);
    dv.set_ctl(4000, C);
    uint32_t n = 0;
    for (const uint32_t cap : {2048u, 4096u, 8192u, 16384u}) {
      struct V { kq::HcSrc src; uint32_t S; bool norm, rs; };
      std::vector<V> vs;
      for (const bool rs : {false, true}) {
        if (rs && !kq::pf_hc_norm_load(*sh)) continue;
        for (const V v : {V{kq::HcSrc::Embed, 1, true, rs}, V{kq::HcSrc::Slices, 1, true, rs}, V{kq::HcSrc::None, 1, true, rs}})
          vs.push_back(v);
        if (sh->dense) continue;
        for (const V v : {V{kq::HcSrc::Y, 1, true, rs}, V{kq::HcSrc::Slices, 2, true, rs}, V{kq::HcSrc::Halves, 2, true, rs}})
          vs.push_back(v);
        if (rs) continue;
        for (const V v : {V{kq::HcSrc::Y, 1, false, rs}, V{kq::HcSrc::Slices, 2, false, rs}, V{kq::HcSrc::Halves, 2, false, rs}})
          vs.push_back(v);
      }
      // both slices at the pitch of the chunk
      l0::Mem ds = dv.zeros(size_t(2) * cap * D * 4), dy = dv.zeros(size_t(2) * cap * D * 2);
      for (uint32_t q = 0; q < 2; ++q) {
        dv.imm.copy(ds.as<float>() + size_t(q) * cap * D, sl.data() + size_t(q) * C * D, size_t(C) * D * 4);
        dv.imm.copy(dy.as<uint16_t>() + size_t(q) * cap * D, y.data() + size_t(q) * C * D, size_t(C) * D * 2);
      }
      for (const V& v : vs) {
        l0::Mem dh = dv.up(H0), dxn = dv.zeros(size_t(C) * HN * 2);
        const std::string name = (v.S == 2 ? kq::tp_pf_fold_variant(v.norm, cap, v.src == kq::HcSrc::Halves, *sh)
                                           : kq::pf_hc_combine_norm_variant(v.src, v.norm, cap, *sh)) + (v.rs ? "_RS" : "");
        dv.go(name, "q4_hc_combine_norm", 4, C, 1,
              {PtrArg(dv.ctrl.ptr()), PtrArg(dh.ptr()), PtrArg(v.src == kq::HcSrc::Slices ? ds.ptr() : dy.ptr()), PtrArg(di.ptr()),
               PtrArg(dw.ptr()), PtrArg(dxn.ptr())});
        const std::vector<uint16_t> Hd = dv.rd<uint16_t>(dh, size_t(C) * HN), xd = dv.rd<uint16_t>(dxn, size_t(C) * HN);
        const std::vector<float> rd = dv.rd<float>(dxn, size_t(C) * 4);
        const qr::HcSrc hs = v.src == kq::HcSrc::Embed ? qr::HcSrc::Embed : v.src == kq::HcSrc::None ? qr::HcSrc::None : qr::HcSrc::Y;
        for (uint32_t m = 0; m < C; ++m) {
          std::vector<uint16_t> Hh(H0.begin() + size_t(m) * HN, H0.begin() + size_t(m + 1) * HN), xh(HN, 0), ym(D);
          for (uint32_t k = 0; k < D; ++k) {
            const size_t a = size_t(m) * D + k, b = a + size_t(C) * D;
            ym[k] = v.src == kq::HcSrc::Halves ? rne(f32(y[a]) + f32(y[b]))
                    : v.src != kq::HcSrc::Slices ? y[a]
                    : v.S == 2 ? rne(rf(sl[a]) + rf(sl[b])) : rne(sl[a]);
          }
          qr::hc_combine_norm(Hh.data(), hs, ym.data(), inj.data() + size_t(m) * 4, w.data(), v.norm && !v.rs ? xh.data() : nullptr, z);
          CHECK(std::equal(Hh.begin(), Hh.end(), Hd.begin() + size_t(m) * HN));
          if (v.rs) {
            std::vector<float> row(D);
            for (uint32_t s = 0; s < 4; ++s) {
              for (uint32_t k = 0; k < D; ++k) row[k] = f32(Hh[size_t(s) * D + k]);
              CHECK_EQ(qr::as_u32(rd[size_t(m) * 4 + s]), qr::as_u32(qr::rstd_tree(row.data(), D, 256)));
            }
          } else if (v.norm) {
            CHECK(std::equal(xh.begin(), xh.end(), xd.begin() + size_t(m) * HN));
          }
        }
        ++n;
      }
    }
    std::printf("2. the HC combine on %s at 2048 / 4096 / 8192 / 16384-row chunks: %u binaries bitwise q4ref's over %u rows\n",
                sh->name, n, C);
  }
}

// ---- 3. the indexer over chunks ------------------------------------------------------------------------------------
void indexer(Dev& dv) {
  const uint32_t LD = kq::kPfIdxLd, ML = 8192, stride = ML / 4;
  const std::vector<float> rope = rope_table(ML), small = rbv(768, 0.5f, 1.5f, 20);
  l0::Mem drope = dv.up(rope), dsmall = dv.up(small), tail = dv.zeros(8 * 128 * 2), keys = dv.zeros(size_t(stride) * 128 * 2),
          idx = dv.zeros(size_t(kC) * LD * 4), q = dv.zeros(size_t(kC) * 512 * 4);
  std::vector<uint16_t> tail_h(8 * 128, 0), keys_h(size_t(stride) * 128, 0);
  std::vector<float> q_last;
  uint32_t pos = 0;
  for (uint32_t C : {9u, 2048u, 1u, 2u, 300u, 2048u}) {   // ... 2060, 2360, 4408
    const std::vector<float> rows = rf32(size_t(C) * LD, -3.f, 3.f, 30 + pos);
    dv.imm.copy(idx.ptr(), rows.data(), rows.size() * 4);
    dv.set_ctl(pos, C);
    dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_prep", 5, C, 1,
          {PtrArg(dv.ctrl.ptr()), PtrArg(idx.ptr()), PtrArg(dsmall.ptr()), PtrArg(drope.ptr()), PtrArg(q.ptr()),
           PtrArg(tail.ptr()), PtrArg(keys.ptr())});
    dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_ring", 1, 8, 1, {PtrArg(dv.ctrl.ptr()), PtrArg(idx.ptr()), PtrArg(tail.ptr())});
    std::vector<float> qh(size_t(C) * 512);
    qp::qsa_prep_chunk(rows.data(), LD, pos, C, small.data() + 512, small.data() + 640, rope.data(), tail_h.data(), keys_h.data(),
                       qh.data());
    const std::vector<float> qd = dv.rd<float>(q, size_t(C) * 512);
    for (size_t i = 0; i < qh.size(); ++i) CHECK_EQ(qr::as_u32(qd[i]), qr::as_u32(qh[i]));
    CHECK(dv.rd<uint16_t>(tail, 8 * 128) == tail_h);
    CHECK(dv.rd<uint16_t>(keys, size_t(stride) * 128) == keys_h);
    q_last = qd;
    pos += C;
  }
  // score + select over the last chunk (positions 2360..4407: every row sparse) at M = 2048
  const uint32_t C = 2048, p0 = pos - C;
  l0::Mem sc = dv.zeros(size_t(C) * stride * 4), lists = dv.zeros(size_t(C) * kListRow * 4), diag = dv.zeros(size_t(C) * 8);
  dv.set_ctl(p0, C);
  dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_score", (stride + 255) / 256, kq::pf_score_groups(C), 1,
        {PtrArg(dv.ctrl.ptr()), PtrArg(q.ptr()), PtrArg(keys.ptr()), PtrArg(sc.ptr()), arg_val(stride)});
  dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_select", 1, C, 1,
        {PtrArg(dv.ctrl.ptr()), PtrArg(sc.ptr()), arg_val(stride), PtrArg(lists.ptr()), PtrArg(diag.ptr())});
  const std::vector<float> sd = dv.rd<float>(sc, size_t(C) * stride);
  const std::vector<uint32_t> ld = dv.rd<uint32_t>(lists, size_t(C) * kListRow);
  for (uint32_t m = 0; m < C; m += 7) {
    const uint32_t p = p0 + m, n = (p + 1) / 4;
    for (uint32_t b = 0; b < n; ++b)
      CHECK_EQ(qr::as_u32(sd[size_t(m) * stride + b]), qr::as_u32(qr::qsa_score(q_last.data() + size_t(m) * 512, keys_h.data() + size_t(b) * 128)));
    const qr::Selection sel = qr::qsa_select(sd.data() + size_t(m) * stride, p);
    CHECK_EQ(ld[size_t(m) * kListRow + kCountW], sel.count());
    CHECK(std::equal(sel.list.begin(), sel.list.end(), ld.begin() + size_t(m) * kListRow));
  }
  // the deep select of a short chunk (q4_qsa_cand + q4_qsa_select_cand) == q4_qsa_select, list and diag, over 16 rows
  // across its threshold (the first rows below kSelDeep blocks) and 16 rows at 1M; random and coarse (tied) scores
  for (const uint32_t n : {kq::kSelDeep + 2, 262144u})
    for (const bool coarse : {false, true}) {
      const uint32_t R = 16, st = n + 4, q0 = 4 * n - R;
      std::vector<float> s(size_t(R) * st);
      Rng r(60 + n + coarse);
      for (float& v : s) v = coarse ? 0.25f * float(r.u32() % 4096) : r.uni(0.f, 8.f);   // relu'd: never negative
      l0::Mem ds = dv.up(s), cand = dv.zeros(size_t(R) * kq::kSelCandRow * 4);
      std::vector<std::vector<uint32_t>> l(2);
      std::vector<std::vector<float>> g(2);
      for (const bool deep : {false, true}) {
        l0::Mem dl = dv.zeros(size_t(R) * kListRow * 4), dg = dv.zeros(size_t(R) * 8);
        dv.set_ctl(q0, R);
        if (deep) {
          dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_cand", kq::kSelG, R, 1,
                {PtrArg(dv.ctrl.ptr()), PtrArg(ds.ptr()), arg_val(st), PtrArg(cand.ptr())});
          dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_select_cand", 1, R, 1,
                {PtrArg(dv.ctrl.ptr()), PtrArg(ds.ptr()), arg_val(st), PtrArg(cand.ptr()), PtrArg(dl.ptr()),
                 PtrArg(dg.ptr())});
        } else {
          dv.go(kq::pf_qsa_variant(kq::kPfC, true), "q4_qsa_select", 1, R, 1,
                {PtrArg(dv.ctrl.ptr()), PtrArg(ds.ptr()), arg_val(st), PtrArg(dl.ptr()), PtrArg(dg.ptr())});
        }
        l[deep] = dv.rd<uint32_t>(dl, size_t(R) * kListRow);
        g[deep] = dv.rd<float>(dg, size_t(R) * 2);
      }
      CHECK(l[0] == l[1]);
      for (size_t i = 0; i < g[0].size(); ++i) CHECK_EQ(qr::as_u32(g[0][i]), qr::as_u32(g[1][i]));
      const qr::Selection sel = qr::qsa_select(s.data() + size_t(R - 1) * st, q0 + R - 1);
      CHECK_EQ(l[1][size_t(R - 1) * kListRow + kCountW], sel.count());
      CHECK(std::equal(sel.list.begin(), sel.list.end(), l[1].begin() + size_t(R - 1) * kListRow));
    }
  std::printf("3. the indexer over chunks 9, 2048, 1, 2, 300, 2048 (q, keys, the tail ring == decode's) and score + "
              "select at M = %u over 2360..4407: bitwise; the deep select of 16-row chunks == q4_qsa_select at %u "
              "and 262144 blocks\n", kC, kq::kSelDeep + 2);
}

// ---- 4. the PLE over a chunk -----------------------------------------------------------------------------------------
struct NGrams {   // 16 heads of a reduced-prime table (base 1000) in device memory behind the pointer table
  uint32_t dim;
  std::vector<uint64_t> sizes = loader::q4_ple_primes(1000, 16, 0), offs = loader::q4_ple_offsets(sizes);
  std::array<uint64_t, 3> mult = loader::q4_ple_multipliers(kq::kVocab, 3, 0, 1234);
  std::vector<std::vector<int8_t>> qh{16};
  std::vector<std::vector<uint16_t>> sh{16};
  std::vector<std::unique_ptr<l0::Mem>> qm, sm;
  std::unique_ptr<l0::Mem> ptrs, consts;
  NGrams(Dev& dv, uint32_t d) : dim(d) {
    std::vector<uint64_t> p(32), c(35);
    for (uint32_t h = 0; h < 16; ++h) {
      Rng r(40 + h);
      qh[h].resize(size_t(sizes[h]) * dim);
      for (int8_t& v : qh[h]) v = int8_t(int(r.u32() % 255) - 127);
      sh[h].resize(sizes[h]);
      for (uint16_t& v : sh[h]) v = rne(r.uni(0.001f, 0.05f));
      qm.push_back(std::make_unique<l0::Mem>(dv.up(qh[h])));
      sm.push_back(std::make_unique<l0::Mem>(dv.up(sh[h])));
      p[h] = reinterpret_cast<uint64_t>(qm.back()->ptr());
      p[16 + h] = reinterpret_cast<uint64_t>(sm.back()->ptr());
      c[3 + h] = sizes[h];
      c[19 + h] = offs[h];
    }
    for (uint32_t i = 0; i < 3; ++i) c[i] = mult[i];
    ptrs = std::make_unique<l0::Mem>(dv.up(p));
    consts = std::make_unique<l0::Mem>(dv.up(c));
  }
  std::array<uint64_t, 16> ids(const loader::Q4PleHistory& t) const { return loader::q4_ple_ids(t.t0, t.t1, t.t2, mult, sizes, offs); }
  const int8_t* row(uint32_t h, uint64_t id) const { return qh[h].data() + (id - offs[h]) * dim; }
  // the rows a host reads from the drive for the same ids: int8 [rows][16][dim]
  std::vector<int8_t> staged(const std::vector<loader::Q4PleHistory>& hs) const {
    std::vector<int8_t> v;
    for (const loader::Q4PleHistory& t : hs) {
      const std::array<uint64_t, 16> want = ids(t);
      for (uint32_t h = 0; h < 16; ++h) v.insert(v.end(), row(h, want[h]), row(h, want[h]) + dim);
    }
    return v;
  }
  void check(const std::vector<loader::Q4PleHistory>& hs, const std::vector<uint64_t>& got, const std::vector<uint16_t>& e) const {
    std::vector<uint16_t> want_e(dim);
    for (size_t m = 0; m < hs.size(); ++m) {
      const std::array<uint64_t, 16> want = ids(hs[m]);
      for (uint32_t h = 0; h < 16; ++h) {
        CHECK_EQ(got[m * 16 + h], want[h]);
        qr::ple_row(row(h, want[h]), f32(sh[h][want[h] - offs[h]]), want_e.data(), dim);
        CHECK(std::equal(want_e.begin(), want_e.end(), e.begin() + (m * 16 + h) * dim));
      }
    }
  }
};
void ple(Dev& dv, const kq::Q4Shapes& set) {
  const uint32_t D = set.hidden, HN = set.hc_n(), E = set.ple_e(), most = 40;
  const qr::Shape z = twin(set);
  const NGrams t(dv, set.ple_dim);
  l0::Mem e = dv.zeros(size_t(most) * E * 2), ids_out = dv.zeros(size_t(most) * 16 * 8), gated = dv.zeros(size_t(most) * HN * 2),
          gn = dv.zeros(size_t(most) * HN * 2), ids_buf = dv.zeros(size_t(most) * 4);
  std::vector<float> pw = rbv(size_t(3) * HN, 0.5f, 1.5f, 50);
  const std::vector<float> taps = rbv(size_t(HN) * 4, -0.5f, 0.5f, 51);
  pw.insert(pw.end(), taps.begin(), taps.end());
  l0::Mem dpw = dv.up(pw);
  std::vector<uint32_t> seq(78);
  {
    Rng r(52);
    for (uint32_t& v : seq) v = r.u32() % kq::kVocab;
    seq[4] = seq[21] = seq[22] = kq::kPleEos;
  }
  for (const uint32_t cap : {2048u, 4096u, 8192u, 16384u}) {
    l0::Mem idring = dv.zeros(16 * 4), ring = dv.zeros(size_t(16) * HN * 2);
    std::vector<uint16_t> ring_h(size_t(16) * HN, 0);
    std::vector<uint32_t> idr_h(16, 0);
    uint32_t pos = 0;
    for (uint32_t C : {5u, 16u, 17u, most}) {
      const std::vector<float> kv = rf32(size_t(C) * (HN + D), -2.f, 2.f, 60 + pos);
      const std::vector<uint16_t> H0 = rbf16(size_t(C) * HN, -2.f, 2.f, 70 + pos);
      l0::Mem dkv = dv.up(kv), dh = dv.up(H0);
      dv.imm.copy(ids_buf.ptr(), seq.data() + pos, size_t(C) * 4);
      dv.set_ctl(pos, C);
      const std::vector<loader::Q4PleHistory> hs = qp::ple_ids_chunk(seq.data() + pos, pos, C, idr_h.data());
      const l0::Mem stage = dv.up(t.staged(hs));
      for (const bool staged : {false, true}) {
        dv.imm.fill(e.ptr(), 0u, e.size());
        std::vector<KernelArg> args;
        const void* const p[8] = {dv.ctrl.ptr(), idring.ptr(), t.ptrs->ptr(), t.consts->ptr(), e.ptr(), ids_out.ptr(), ids_buf.ptr(), stage.ptr()};
        for (uint32_t i = 0; i < (staged ? 8u : 7u); ++i) args.push_back(KernelArg{&p[i], sizeof(void*)});
        dv.cx.launch(dv.kc(kq::pf_ple_gather_variant(true, cap, staged, set), "q4_ple_gather"), 16, C, 1, std::span<const KernelArg>(args));
        dv.cx.wait();
        t.check(hs, dv.rd<uint64_t>(ids_out, size_t(C) * 16), dv.rd<uint16_t>(e, size_t(C) * E));
      }
      const std::string v = kq::pf_ple_variant(cap, set);
      dv.go(v, "q4_pf_ple_gate", 4, C, 1,
            {PtrArg(dv.ctrl.ptr()), PtrArg(dkv.ptr()), PtrArg(dh.ptr()), PtrArg(dpw.ptr()), PtrArg(gated.ptr()), PtrArg(gn.ptr())});
      dv.go(v, "q4_pf_ple_conv", HN / 256, C, 1,
            {PtrArg(dv.ctrl.ptr()), PtrArg(gated.ptr()), PtrArg(gn.ptr()), PtrArg(ring.ptr()), PtrArg(dpw.ptr()), PtrArg(dh.ptr())});
      dv.go(v, "q4_pf_ple_ring", HN / 256, 16, 1,
            {PtrArg(dv.ctrl.ptr()), PtrArg(gn.ptr()), PtrArg(ids_buf.ptr()), PtrArg(ring.ptr()), PtrArg(idring.ptr())});
      std::vector<uint16_t> Hh = H0;
      qp::ple_chunk(Hh.data(), kv.data(), seq.data() + pos, pos, C, pw.data(), pw.data() + HN, pw.data() + 2 * HN, taps.data(),
                    ring_h.data(), idr_h.data(), z);
      CHECK(dv.rd<uint16_t>(dh, size_t(C) * HN) == Hh);
      CHECK(dv.rd<uint16_t>(ring, size_t(16) * HN) == ring_h);
      CHECK(dv.rd<uint32_t>(idring, 16) == idr_h);
      pos += C;
    }
  }
  // the decode and verify lists' gathers: 1..4 rows take their tokens from Control and write the id ring, 5..8 the chunk
  // form; the table's rows and the staged ones
  for (uint32_t M = 1; M <= 8; ++M)
    for (const bool staged : {false, true}) {
      const uint32_t pos = 30;
      std::vector<uint32_t> idr_h(16);
      for (uint32_t q = pos - 16; q < pos; ++q) idr_h[q % 16] = seq[q];
      l0::Mem idring = dv.up(idr_h);
      dv.set_ctl(pos, M);
      std::memcpy(dv.ctrl.as<runtime::Control>()->cur_token, seq.data() + pos, size_t(M) * 4);
      dv.imm.copy(ids_buf.ptr(), seq.data() + pos, size_t(M) * 4);
      const std::vector<loader::Q4PleHistory> hs = qp::ple_ids_chunk(seq.data() + pos, pos, M, idr_h.data());
      const l0::Mem stage = dv.up(t.staged(hs));
      dv.imm.fill(e.ptr(), 0u, e.size());
      const bool chunk = M > 4;
      std::vector<const void*> p = {dv.ctrl.ptr(), idring.ptr(), t.ptrs->ptr(), t.consts->ptr(), e.ptr(), ids_out.ptr()};
      if (chunk) p.push_back(ids_buf.ptr());
      if (staged) p.push_back(stage.ptr());
      std::vector<KernelArg> args;
      for (const void* const& a : p) args.push_back(KernelArg{&a, sizeof(void*)});
      dv.cx.launch(dv.kc(chunk ? kq::pf_ple_gather_variant(true, M, staged, set) : kq::ple_gather_variant(M, true, staged, set), "q4_ple_gather"),
                   16, M, 1, std::span<const KernelArg>(args));
      dv.cx.wait();
      t.check(hs, dv.rd<uint64_t>(ids_out, size_t(M) * 16), dv.rd<uint16_t>(e, size_t(M) * E));
      if (!chunk)
        for (uint32_t m = 0; m < M; ++m) idr_h[(pos + m) % 16] = seq[pos + m];
      CHECK(dv.rd<uint32_t>(idring, 16) == idr_h);
    }
  std::printf("4. the PLE on %s over chunks 5, 16, 17, 40 at 2048 / 4096 / 8192 / 16384 rows: the gather's ids and rows (the "
              "pointer table, the staged rows), gate / conv / ring == q4pf::ple_chunk - H and both rings bitwise; the gathers "
              "of 1..8 rows\n", set.name);
}

// ---- 5. the router -------------------------------------------------------------------------------------------------
std::vector<uint32_t> routers(Dev& dv, uint32_t C, const std::vector<uint16_t>& x) {
  const uint32_t RN = kq::kRouterN;
  std::vector<uint16_t> rows = rbf16(size_t(RN) * H, -0.05f, 0.05f, 80);
  std::fill(rows.begin() + size_t(kq::kExperts + 1) * H, rows.end(), uint16_t(0));
  std::vector<uint16_t> tiled(rows.size());
  common::repack_bf16_tiled(rows.data(), H, RN, tiled.data());
  l0::Mem dwr = dv.up(tiled), dx = dv.up(x), lg = dv.zeros(size_t(kC) * RN * 4), rt = dv.zeros(size_t(kC) * 32 * 4),
          one = dv.zeros(size_t(RN) * 4);
  dv.go(kq::pf_router_variant(), "pf_ab_proj", RN / 16, (C + 7) / 8, 1,
        {PtrArg(dwr.ptr()), PtrArg(dx.ptr()), PtrArg(lg.ptr()), arg_val(C)});
  const std::vector<float> logits = dv.rd<float>(lg, size_t(C) * RN);
  for (uint32_t m : {0u, C / 2, C - 1}) {
    l0::Mem xr = dv.up(std::vector<uint16_t>(x.begin() + size_t(m) * H, x.begin() + size_t(m + 1) * H));
    dv.go(kq::router_variant(), "gemv_bf16", RN / kernels::gemv_bf16_tiling(RN).cols, 1, 1,
          {PtrArg(dwr.ptr()), PtrArg(xr.ptr()), PtrArg(one.ptr())});
    const std::vector<float> dec = dv.rd<float>(one, RN);
    CHECK(std::equal(dec.begin(), dec.end(), logits.begin() + size_t(m) * RN));
  }
  dv.go(kq::route_variant(1), "q4_route", 1, C, 1, {PtrArg(lg.ptr()), PtrArg(rt.ptr())});
  const std::vector<uint32_t> out = dv.rd<uint32_t>(rt, size_t(C) * 32);
  for (uint32_t m = 0; m < C; ++m) {
    const std::vector<uint32_t> want = qr::route_row(qr::route(logits.data() + size_t(m) * RN));
    for (uint32_t j = 0; j < kq::kTopK; ++j) CHECK_EQ(out[size_t(m) * 32 + j], want[j]);
  }
  std::printf("5. router over %u rows: pf_ab_proj rows bitwise decode's gemv_bf16, decode's q4_route on grid (1, C): ids "
              "exact\n", C);
  return out;
}

// ---- 6. the MoE block ----------------------------------------------------------------------------------------------
struct Walked {
  std::vector<uint32_t> hdr, tiles, row_tok, pair_row;
  std::vector<uint16_t> xg, h, y, out;
};
struct MoeBufs {
  l0::Mem x, rt, hdr, tiles, row_tok, pair_row, xg, h, w, out, gu, dn, sgu, sdn;
};

Walked moe_walk(Dev& dv, MoeBufs& b, uint32_t C) {
  const uint32_t tmax = qp::tmax(C), B = kq::kExperts + 1;
  const uint32_t per_gu = uint32_t(kq::kPfBatchBytes / (size_t(H) * 2 * I * 2)), per_dn = uint32_t(kq::kPfBatchBytes / (size_t(I) * H * 2));
  const std::string v = kq::pf_moe_variant();
  dv.go(v, "q4_pf_sort", 1, 1, 1,
        {PtrArg(b.rt.ptr()), PtrArg(b.hdr.ptr()), PtrArg(b.tiles.ptr()), PtrArg(b.row_tok.ptr()), PtrArg(b.pair_row.ptr()),
         arg_val(C), arg_val(tmax)});
  dv.go(v, "q4_pf_gather", tmax * kq::kPfTm, 1, 1,
        {PtrArg(b.x.ptr()), PtrArg(b.hdr.ptr()), PtrArg(b.row_tok.ptr()), PtrArg(b.xg.ptr())});
  Walked w;
  w.hdr = dv.rd<uint32_t>(b.hdr, qp::hdr_words());
  w.tiles = dv.rd<uint32_t>(b.tiles, size_t(tmax) * 2);
  w.row_tok = dv.rd<uint32_t>(b.row_tok, size_t(tmax) * kq::kPfTm);
  w.pair_row = dv.rd<uint32_t>(b.pair_row, size_t(C) * kq::kTopK);
  w.xg = dv.rd<uint16_t>(b.xg, size_t(w.hdr[qp::kHdrRows]) * H);
  for (uint32_t b0 = 0; b0 < B; b0 += per_gu) {
    const uint32_t b1 = std::min(B, b0 + per_gu);
    dv.go(v, "q4_pf_dequant_gu", 2 * I / 16, H / 64, b1 - b0,
          {PtrArg(b.gu.ptr()), PtrArg(b.sgu.ptr()), PtrArg(b.hdr.ptr()), PtrArg(b.w.ptr()), arg_val(b0), arg_val(b1)});
    dv.go(kq::pf_gemm_gu_variant(), "pf_moe_gemm", tmax, 2 * I / 256, 1,
          {PtrArg(b.tiles.ptr()), PtrArg(b.xg.ptr()), PtrArg(nullptr), PtrArg(b.w.ptr()), PtrArg(nullptr), PtrArg(b.h.ptr()),
           arg_val(b0), arg_val(b1), arg_val(0u)});
  }
  w.h = dv.rd<uint16_t>(b.h, size_t(tmax) * kq::kPfTm * I);
  for (uint32_t b0 = 0; b0 < B; b0 += per_dn) {
    const uint32_t b1 = std::min(B, b0 + per_dn);
    dv.go(v, "q4_pf_dequant_dn", H / 16, I / 64, b1 - b0,
          {PtrArg(b.dn.ptr()), PtrArg(b.sdn.ptr()), PtrArg(b.hdr.ptr()), PtrArg(b.w.ptr()), arg_val(b0), arg_val(b1)});
    dv.go(kq::pf_gemm_dn_variant(), "pf_moe_gemm", tmax, H / 256, 1,
          {PtrArg(b.tiles.ptr()), PtrArg(b.h.ptr()), PtrArg(nullptr), PtrArg(b.w.ptr()), PtrArg(nullptr), PtrArg(b.xg.ptr()),
           arg_val(b0), arg_val(b1), arg_val(0u)});
  }
  w.y = dv.rd<uint16_t>(b.xg, size_t(tmax) * kq::kPfTm * H);
  dv.go(v, "q4_pf_moe_combine", H / kq::kPfCombineCols, C, 1,
        {PtrArg(b.rt.ptr()), PtrArg(b.hdr.ptr()), PtrArg(b.pair_row.ptr()), PtrArg(b.xg.ptr()), PtrArg(b.out.ptr()), arg_val(C)});
  w.out = dv.rd<uint16_t>(b.out, size_t(C) * H);
  return w;
}

void moe_block(Dev& dv, const std::vector<uint16_t>& x, const std::vector<uint32_t>& routes, uint32_t C) {
  const std::vector<uint32_t> gu = rblocks(qr::gate_up_block_words() * kq::kExperts, 90),
                              dn = rblocks(qr::down_block_words() * kq::kExperts, 91);
  const std::vector<uint32_t> sgu4 = rblocks(qr::gate_up_block_words(), 92), sdn4 = rblocks(qr::down_block_words(), 93);
  const uint32_t T = qp::tmax(kC), R = T * kq::kPfTm;
  {
    MoeBufs b{dv.up(x), dv.up(routes), dv.zeros(qp::hdr_words() * 4), dv.zeros(size_t(T) * 8), dv.zeros(size_t(R) * 4),
              dv.zeros(size_t(kC) * kq::kTopK * 4), dv.zeros(size_t(R) * H * 2), dv.zeros(size_t(R) * I * 2),
              dv.zeros(kq::kPfBatchBytes), dv.zeros(size_t(kC) * H * 2), dv.up(gu), dv.up(dn), dv.up(sgu4), dv.up(sdn4)};
    const uint32_t* s4g = sgu4.data();
    const uint32_t* s4d = sdn4.data();
    const Walked w = moe_walk(dv, b, C);
    const qp::Sorted st = qp::sort(routes.data(), C);
    CHECK(w.hdr == st.hdr);
    CHECK(std::equal(st.tiles.begin(), st.tiles.end(), w.tiles.begin()));
    CHECK(std::equal(st.row_tok.begin(), st.row_tok.begin() + st.rows_used(), w.row_tok.begin()));
    CHECK(w.pair_row == st.pair_row);
    CHECK(w.xg == qp::gather(st, x.data()));
    std::vector<uint32_t> load(kq::kExperts, 0);
    for (uint32_t t = 0; t < C; ++t)
      for (uint32_t j = 0; j < kq::kTopK; ++j) ++load[routes[size_t(t) * 32 + j]];
    const uint32_t busiest = uint32_t(std::max_element(load.begin(), load.end()) - load.begin());
    l0::Mem dx = dv.up(x), hd = dv.up(w.h);
    for (uint32_t e : {busiest, 0u, qp::kShared}) {
      if (e < kq::kExperts && load[e] == 0) continue;
      const std::vector<uint16_t> bgu = qp::dequant_gu(gu.data(), s4g, e);
      l0::Mem db = dv.up(bgu), xs = dv.zeros(size_t(kC) * I * 2);
      const runtime::prefill::GemmBatch gb{C, H, 2 * I, 1, H, 2 * I, 0, 0, 0, 0};
      runtime::prefill::gemm_l0_silu(dv.cx, dv.kc, gb, dx.as<uint16_t>(), db.as<uint16_t>(), xs.as<uint16_t>(), I);
      dv.cx.wait();
      const std::vector<uint16_t> dense = dv.rd<uint16_t>(xs, size_t(C) * I);
      for (uint32_t t = 0; t < C; ++t)
        for (uint32_t j = 0; j <= kq::kTopK; ++j) {
          const bool hit = j < kq::kTopK ? routes[size_t(t) * 32 + j] == e : e == qp::kShared;
          if (!hit) continue;
          const uint32_t r = j < kq::kTopK ? st.pair_row[size_t(t) * kq::kTopK + j] : st.shared_row() + t;
          CHECK(std::equal(dense.begin() + size_t(t) * I, dense.begin() + size_t(t + 1) * I, w.h.begin() + size_t(r) * I));
        }
      const std::vector<uint16_t> bdn = qp::dequant_dn(dn.data(), s4d, e);
      l0::Mem ddn = dv.up(bdn), yd = dv.zeros(size_t(R) * H * 4);
      const uint32_t rows = st.rows_used();
      const runtime::prefill::GemmBatch gd{rows, I, H, 1, I, H, H, 0, 0, 0};
      runtime::prefill::gemm_l0(dv.cx, dv.kc, gd, hd.as<uint16_t>(), ddn.as<uint16_t>(), yd.as<float>(), false);
      dv.cx.wait();
      const std::vector<float> yf = dv.rd<float>(yd, size_t(rows) * H);
      for (uint32_t tile = 0; tile < st.tiles_used; ++tile) {
        if (st.tiles[2 * tile] != e) continue;
        for (uint32_t i = 0; i < kq::kPfTm; ++i) {
          const uint32_t r = st.tiles[2 * tile + 1] + i;
          if (st.row_tok[r] == qp::kNone) continue;
          for (uint32_t n = 0; n < H; ++n) CHECK_EQ(w.y[size_t(r) * H + n], rne(yf[size_t(r) * H + n]));
        }
      }
    }
    std::vector<uint16_t> out_ref(size_t(C) * H);
    qp::combine(routes.data(), st, w.y.data(), out_ref.data(), C);
    CHECK(w.out == out_ref);
    // the chunk reversed
    std::vector<uint16_t> xr(x.size(), 0);
    std::vector<uint32_t> rtr(routes.size(), 0);
    for (uint32_t t = 0; t < C; ++t) {
      const uint32_t u = C - 1 - t;
      std::copy(x.begin() + size_t(t) * H, x.begin() + size_t(t + 1) * H, xr.begin() + size_t(u) * H);
      std::copy(routes.begin() + size_t(t) * 32, routes.begin() + size_t(t + 1) * 32, rtr.begin() + size_t(u) * 32);
    }
    dv.imm.copy(b.x.ptr(), xr.data(), xr.size() * 2);
    dv.imm.copy(b.rt.ptr(), rtr.data(), rtr.size() * 4);
    const Walked v = moe_walk(dv, b, C);
    for (uint32_t t = 0; t < C; ++t) {
      const uint32_t u = C - 1 - t;
      CHECK(std::equal(w.out.begin() + size_t(t) * H, w.out.begin() + size_t(t + 1) * H, v.out.begin() + size_t(u) * H));
      for (uint32_t j = 0; j < kq::kTopK; ++j) {
        const uint32_t ra = w.pair_row[size_t(t) * kq::kTopK + j], rb = v.pair_row[size_t(u) * kq::kTopK + j];
        CHECK(std::equal(w.h.begin() + size_t(ra) * I, w.h.begin() + size_t(ra + 1) * I, v.h.begin() + size_t(rb) * I));
        CHECK(std::equal(w.y.begin() + size_t(ra) * H, w.y.begin() + size_t(ra + 1) * H, v.y.begin() + size_t(rb) * H));
      }
    }
    // replay: the forward chunk again, bitwise
    dv.imm.copy(b.x.ptr(), x.data(), x.size() * 2);
    dv.imm.copy(b.rt.ptr(), routes.data(), routes.size() * 4);
    const Walked again = moe_walk(dv, b, C);
    CHECK(again.out == w.out && again.h == w.h && again.y == w.y);
    std::printf("6. MoE block over %u rows (int4 shared expert): sort / gather exact; grouped == dense bitwise (experts %u, 0, "
                "the shared block 512); combine exact; reversed chunk and replay bitwise\n",
                C, busiest);
  }
}

// The sort at C = 2048 on the adversaries: all to 10 experts (255 / 256 / 511), the 1200-tile bound.
void sort_adversaries(Dev& dv) {
  const uint32_t T = qp::tmax(kC), R = T * kq::kPfTm;
  for (int kind = 0; kind < 2; ++kind) {
    std::vector<uint32_t> list;
    if (kind == 0)
      for (uint32_t e : {511u, 0u, 256u, 255u, 1u, 127u, 254u, 257u, 383u, 510u}) list.insert(list.end(), kC, e);
    else
      for (uint32_t e = 0; e < kq::kExperts; ++e) list.insert(list.end(), e < 112 ? 65u : 33u, e);
    std::vector<uint32_t> rows(size_t(kC) * 32, 0);
    for (uint32_t t = 0; t < kC; ++t)
      for (uint32_t j = 0; j < kq::kTopK; ++j) rows[size_t(t) * 32 + j] = list[size_t(j) * kC + t];
    l0::Mem rt = dv.up(rows), hdr = dv.zeros(qp::hdr_words() * 4), tiles = dv.zeros(size_t(T) * 8), row_tok = dv.zeros(size_t(R) * 4),
            pair_row = dv.zeros(size_t(kC) * kq::kTopK * 4);
    dv.go(kq::pf_moe_variant(), "q4_pf_sort", 1, 1, 1,
          {PtrArg(rt.ptr()), PtrArg(hdr.ptr()), PtrArg(tiles.ptr()), PtrArg(row_tok.ptr()), PtrArg(pair_row.ptr()), arg_val(kC),
           arg_val(T)});
    const qp::Sorted st = qp::sort(rows.data(), kC);
    CHECK(dv.rd<uint32_t>(hdr, qp::hdr_words()) == st.hdr);
    CHECK(dv.rd<uint32_t>(tiles, size_t(T) * 2) == st.tiles);
    const std::vector<uint32_t> rtok = dv.rd<uint32_t>(row_tok, size_t(R));
    CHECK(std::equal(st.row_tok.begin(), st.row_tok.begin() + st.rows_used(), rtok.begin()));
    CHECK(dv.rd<uint32_t>(pair_row, size_t(kC) * kq::kTopK) == st.pair_row);
    if (kind == 1) CHECK_EQ(st.tiles_used, T);
  }
  std::printf("   sort at C %u: all to 10 experts (lanes 255 / 256 / 511) and the tile bound reached (%u tiles) exact\n", kC, T);
}

// ---- 7. the attention ----------------------------------------------------------------------------------------------
void attention(Dev& dv) {
  const uint32_t maxd = 131072 + 2048;
  const std::vector<uint16_t> kf = rbf16(size_t(maxd) * KVN, -1.f, 1.f, 100), vf = rbf16(size_t(maxd) * KVN, -1.f, 1.f, 101);
  l0::Mem dk = dv.up(kf), dvv = dv.up(vf);
  std::vector<float> qf = rbv(size_t(kC) * QN, -1.f, 1.f, 102);
  std::vector<uint16_t> qb(qf.size());
  for (size_t i = 0; i < qf.size(); ++i) qb[i] = rne(qf[i]);
  const std::vector<float> gate = rf32(size_t(kC) * kq::kQkvgN, -4.f, 4.f, 103);   // the qkv partials' gate columns
  l0::Mem dq = dv.up(qb), O = dv.zeros(size_t(QH) * kC * HD * 4), O2 = dv.zeros(size_t(QH) * kC * HD * 4),
          lists = dv.zeros(size_t(kC) * kListRow * 4), dgate = dv.up(gate), out = dv.zeros(size_t(kC) * QN * 2);
  double worst_dense = 1.0, worst_sparse = 1.0;
  int gate_ulps = 0;
  // dense rows: chunks (0, 2048) and (2000, 2048) (its 51 dense rows)
  for (const uint32_t pos : {0u, 2000u}) {
    const uint32_t nd = qp::dense_rows(pos, kC);
    dv.go(kq::pf_flash_q4_variant(), "pf_flash_attn", (nd + kq::kPfFlashRpw - 1) / kq::kPfFlashRpw, KVH,
          QH / KVH / kq::kPfFlashHpw, {PtrArg(dq.ptr()), PtrArg(dk.ptr()), PtrArg(dvv.ptr()), PtrArg(O.ptr()), arg_val(pos),
                                       arg_val(nd), arg_val(kC)});
    const std::vector<float> o = dv.rd<float>(O, size_t(QH) * kC * HD);
    for (uint32_t r : {0u, 1u, 7u, 23u, nd / 2, nd - 1}) {
      if (r >= nd) continue;
      std::vector<uint32_t> ident(pos + r + 1);
      for (uint32_t i = 0; i <= pos + r; ++i) ident[i] = i;
      for (uint32_t h = 0; h < QH; h += 5) {
        const std::vector<double> want = qr::qsa_attn_fp64(qf.data() + size_t(r) * QN, kf.data(), vf.data(), ident.data(),
                                                           pos + r + 1, h);
        worst_dense = std::min(worst_dense, cosine(want.data(), o.data() + (size_t(h) * kC + r) * HD, HD));
      }
    }
  }
  // sparse rows: chunk starts 2048 (rows 3..), 4096, 30000, 131072 and a 300-row tail
  struct Case { uint32_t pos, C; };
  for (const Case c : {Case{2048, 64}, Case{4096, 64}, Case{30000, 64}, Case{131072, 64}, Case{2048 + 2048, 300}}) {
    const uint32_t r0 = qp::dense_rows(c.pos, c.C);
    std::vector<uint32_t> lh(size_t(c.C) * kListRow, 0), counts(c.C, 0);
    Rng rr(110 + c.pos);
    for (uint32_t m = r0; m < c.C; ++m) {
      const uint32_t p = c.pos + m, n = (p + 1) / 4;
      std::vector<float> s(n);
      for (float& v : s) v = rf(rr.uni(0.f, 4.f));
      const qr::Selection sel = qr::qsa_select(s.data(), p);
      std::copy(sel.list.begin(), sel.list.end(), lh.begin() + size_t(m) * kListRow);
      lh[size_t(m) * kListRow + kCountW] = counts[m] = sel.count();
    }
    dv.imm.copy(lists.ptr(), lh.data(), lh.size() * 4);
    std::vector<double> o64(size_t(QH) * c.C * HD, 0.0);
    qp::sparse_attn_fp64(qf.data(), kf.data(), vf.data(), lh.data(), counts.data(), r0, c.C, o64.data());
    {
      dv.go(kq::pf_sparse_attn_variant(), "q4_pf_sparse_attn", c.C - r0, KVH, 1,
            {PtrArg(dq.ptr()), PtrArg(dk.ptr()), PtrArg(dvv.ptr()), PtrArg(lists.ptr()), PtrArg(O.ptr()), arg_val(r0),
             arg_val(kC)});
      const std::vector<float> o = dv.rd<float>(O, size_t(QH) * kC * HD);
      for (uint32_t m = r0; m < c.C; m += (c.C > 64 ? 13 : 3))
        for (uint32_t h = 0; h < QH; ++h) {
          std::vector<double> want(HD);
          for (uint32_t d = 0; d < HD; ++d) want[d] = o64[(size_t(h) * c.C + m) * HD + d];
          worst_sparse = std::min(worst_sparse, cosine(want.data(), o.data() + (size_t(h) * kC + m) * HD, HD));
        }
      if (c.pos == 4096) {   // replay bitwise; the gate over the sparse O
        dv.go(kq::pf_sparse_attn_variant(), "q4_pf_sparse_attn", c.C - r0, KVH, 1,
              {PtrArg(dq.ptr()), PtrArg(dk.ptr()), PtrArg(dvv.ptr()), PtrArg(lists.ptr()), PtrArg(O2.ptr()), arg_val(r0),
               arg_val(kC)});
        const std::vector<float> o2 = dv.rd<float>(O2, size_t(QH) * kC * HD);
        for (uint32_t h = 0; h < QH; ++h)
          for (uint32_t m = r0; m < c.C; ++m)
            CHECK(std::memcmp(o2.data() + (size_t(h) * kC + m) * HD, o.data() + (size_t(h) * kC + m) * HD, HD * 4) == 0);
        dv.go(kq::pf_gate_q4_variant(), "pf_attn_gate", QH, c.C, 1,
              {PtrArg(O.ptr()), PtrArg(dgate.ptr()), PtrArg(out.ptr()), arg_val(uint32_t(kC * HD))});
        const std::vector<uint16_t> g = dv.rd<uint16_t>(out, size_t(c.C) * QN);
        for (uint32_t m = r0; m < c.C; ++m)
          for (uint32_t h = 0; h < QH; ++h)
            for (uint32_t d = 0; d < HD; ++d) {
              const float gv = rf(gate[size_t(m) * kq::kQkvgN + size_t(h) * 2 * HD + HD + d]);
              const uint16_t want = rne(rf(o[(size_t(h) * kC + m) * HD + d]) * qr::sigmoid_t(gv));
              gate_ulps = std::max(gate_ulps, ulps16(g[size_t(m) * QN + h * HD + d], want));
            }
      }
    }
    std::printf("   chunk (%6u, %3u): %u dense row(s), sparse rows: flash worst %.7f vs fp64\n", c.pos, c.C, r0,
                worst_sparse);
  }
  CHECK(worst_dense >= 0.99999);
  CHECK(worst_sparse >= 0.99999);
  CHECK(gate_ulps <= 1);
  std::printf("7. attention: dense flash at 24 / 2 (rows <= 2050) worst cosine %.7f; the sparse flash over row lists at "
              "2048..133119 worst %.7f (bar 0.99999); replay "
              "bitwise; pf_attn_gate within %d bf16 ulp of rne(rne(o) x sigmoid(gate))\n",
              worst_dense, worst_sparse, gate_ulps);
}

// ---- --bench-hc --------------------------------------------------------------------------------------------------
// The prompt pass's gated-residual GEMMs at a 4096-row chunk (q4m and Flash-Next widths): the HC down||inject
// (pf_gemm_T0_R, K 4 x hidden, the 512-column slab) whole against K split over S work-group layers (and the 256 down
// columns alone), and the up-mix (pf_gemm_T0_HCFIN_R, K 2 x low hi||lo, against the hi slab alone); the up linear's
// k loop with fp32 out in bf16 against int8 (pf_gemm_i8: whole-K scales, and the per-group form pf_gemm_i8_G[N]) -
// R launches a round, 3 warm-up rounds, the median of 5 in us a launch.
double bench_us(Dev& dv, uint32_t R, const std::function<void()>& one) {
  for (int w = 0; w < 3; ++w) {
    for (uint32_t r = 0; r < R; ++r) one();
    dv.cx.wait();
  }
  std::vector<double> t;
  for (int round = 0; round < 5; ++round) {
    const auto t0 = std::chrono::steady_clock::now();
    for (uint32_t r = 0; r < R; ++r) one();
    dv.cx.wait();
    t.push_back(std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count() / R * 1e6);
  }
  std::sort(t.begin(), t.end());
  return t[t.size() / 2];
}

// int8 HC weights in the loader's form: int8 tiles {K, N} then fp16 scales [K / 32][N] (values for timing only)
std::vector<uint8_t> hc_i8_blob(uint32_t K, uint32_t N, uint64_t seed) {
  std::vector<uint8_t> b(size_t(K) * N + size_t(K / 32) * N * 2);
  Rng r(seed);
  for (size_t i = 0; i < size_t(K) * N; ++i) b[i] = uint8_t(r.u32());
  uint16_t* sc = reinterpret_cast<uint16_t*>(b.data() + size_t(K) * N);
  for (size_t i = 0; i < size_t(K / 32) * N; ++i) sc[i] = common::f32_to_f16(r.uni(0.001f, 0.003f));
  return b;
}

// One gated residual of the prompt pass at a 4096-row chunk, launch by launch as qwen4exp_prefill.cc's hc() binds them
// (the combine in its three folds: the MoE block's sorted rows _Y_MOE, a mixer's bf16 output _Y, fp32 slices _S1):
// microseconds a launch and what it moves (GB/s against the card's 638) or computes (TFLOP/s, the DPAS GEMMs).
void bench_hc_launches(Dev& dv) {
  constexpr uint32_t M = 4096, R = 20, LD = kq::kPfHcDownLd;
  dv.set_ctl(0, M);
  for (const kq::Q4Shapes* sh : {&kq::kQwen4Moe, &kq::kFlashNext}) {
    const uint32_t D = sh->hidden, HN = sh->hc_n(), LOW = sh->hc_low, DN = kq::hc_down_rows(*sh), K2 = 2 * LOW,
                   TK = sh->top_k;
    l0::Mem Hm = dv.up(rbf16(size_t(M) * HN, -2.f, 2.f, 910)), xn = dv.zeros(size_t(M) * HN * 2);
    l0::Mem y = dv.up(rbf16(size_t(M) * (TK + 1) * D, -1.f, 1.f, 911)), yf = dv.up(rf32(size_t(M) * D, -1.f, 1.f, 912));
    l0::Mem inj = dv.up(std::vector<float>(size_t(M) * 4, 0.75f)), nw = dv.up(rbv(HN, 0.5f, 1.5f, 913));
    std::vector<uint32_t> route(size_t(M) * 32, 0), pair(size_t(M) * TK), hdr(kq::pf_hdr::words(), 0);
    Rng rr(914);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < TK; ++k) {
        float wv = 0.1f;
        std::memcpy(&route[size_t(m) * 32 + 16 + k], &wv, 4);
        pair[size_t(m) * TK + k] = rr.u32() % (M * TK);   // the sorted rows: a token's TK rows scattered
      }
      float ws = 0.5f;
      std::memcpy(&route[size_t(m) * 32 + 26], &ws, 4);
    }
    hdr[kq::pf_hdr::kSharedRow] = M * TK;
    l0::Mem droute = dv.up(route), dpair = dv.up(pair), dhdr = dv.up(hdr);
    l0::Mem wdn = dv.up(hc_i8_blob(HN, DN, 915)), wup = dv.up(hc_i8_blob(LOW, HN, 916));
    l0::Mem slab = dv.zeros(size_t(HN) * LD * 2), dnf = dv.zeros(size_t(M) * LD * 4), h = dv.zeros(size_t(M) * K2 * 2);
    l0::Mem uslab = dv.zeros(size_t(K2) * HN * 2), xo = dv.zeros(size_t(M) * D * 2), injo = dv.zeros(size_t(M) * 16);
    l0::Mem sig = dv.up(std::vector<uint16_t>(65536, 0x3F00));
    const double hb = double(M) * HN * 2;   // one pass over H (or xn)
    struct Row { std::string what; double us, bytes, flop; };
    std::vector<Row> rows;
    const auto comb = [&](kq::HcSrc src, const void* s, const char* tag, double src_bytes) {
      const std::string v = kq::pf_hc_combine_norm_variant(src, true, M, *sh);
      rows.push_back({std::string("combine_norm ") + tag, bench_us(dv, R, [&] {
        dv.cx.launch(dv.kc(v, "q4_hc_combine_norm"), 4, M, 1,
                     {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(s), PtrArg(inj.ptr()), PtrArg(nw.ptr()),
                      PtrArg(xn.ptr())});
      }), 3 * hb + src_bytes, 0});
    };
    rows.push_back({"combine_norm _Y_MOE", bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc(kq::pf_hc_combine_norm_variant(kq::HcSrc::Y, true, M, *sh) + "_MOE", "q4_hc_combine_norm"), 1, M, 1,
                   {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()),
                    PtrArg(xn.ptr()), PtrArg(droute.ptr()), PtrArg(dhdr.ptr()), PtrArg(dpair.ptr())});
    }), 3 * hb + double(M) * (TK + 1) * D * 2 + double(M) * (128 + 4 * TK), 0});
    comb(kq::HcSrc::Y, y.ptr(), "_Y", double(M) * D * 2);
    comb(kq::HcSrc::Slices, yf.ptr(), "_S1", double(M) * D * 4);
    const std::string dslab = kq::pf_hc_slab_variant(*sh);
    rows.push_back({"down slab q4_hc_slab_i8", bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc(dslab, "q4_hc_slab_i8"), LD / 16, HN / 8, 1,
                   {PtrArg(wdn.ptr()), PtrArg(slab.ptr()), arg_val(0u), arg_val(LD)});
    }), double(HN) * DN * 1.0625 + double(HN) * LD * 2, 0});
    const uint64_t z = 0;
    if (kq::pf_hc_down_tail(*sh)) {   // the 256 down columns + the inject columns as the tail atom (hc()'s form)
      rows.push_back({"down GEMM " + kernels::pf_gemm_tail_variant() + " (N 256 + 16)", bench_us(dv, R, [&] {
        dv.cx.launch(dv.kc(kernels::pf_gemm_tail_variant(), "pf_gemm"), M / kernels::kPfGemmTailM, LOW / 256, 1,
                     {PtrArg(xn.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LOW),
                      arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
      }), hb + double(HN) * (LOW + 16) * 2 + double(M) * (LOW + 16) * 4, 2.0 * M * HN * (LOW + 16)});
    } else {
      const runtime::prefill::GemmBatch gb{M, HN, LD, 1, HN, LD, LD, 0, 0, 0};
      rows.push_back({"down GEMM pf_gemm_T0_R (N 512)", bench_us(dv, R, [&] {
        runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, xn.as<uint16_t>(), slab.as<uint16_t>(), dnf.as<float>(), false, true);
      }), hb + double(HN) * LD * 2 + double(M) * LD * 4, 2.0 * M * HN * LD});
    }
    const std::string ug = kq::pf_hc_up_gemm_variant(M, *sh);
    rows.push_back({"up act q4_hc_up_act", bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc(ug, "q4_hc_up_act"), M, 1, 1,
                   {PtrArg(dv.ctrl.ptr()), PtrArg(dnf.ptr()), PtrArg(h.ptr()), PtrArg(injo.ptr())});
    }), double(M) * (LOW + 4) * 4 + double(M) * K2 * 2 + double(M) * 16, 0});
    rows.push_back({"up slab q4_hc_up_slab_i8", bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc(ug, "q4_hc_up_slab_i8"), HN / 16, K2 / 8, 1,
                   {PtrArg(wup.ptr()), PtrArg(uslab.ptr()), arg_val(0u), arg_val(HN)});
    }), double(LOW) * HN * 1.0625 * 2 + double(K2) * HN * 2, 0});
    const std::string fin = kq::pf_hcfin_variant(true, *sh);
    rows.push_back({"up GEMM + fin " + fin, bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc(fin, "pf_gemm"), M / kernels::kPfGemmHcFinM, HN / runtime::prefill::kPfGemmTile, 1,
                   {PtrArg(h.ptr()), PtrArg(uslab.ptr()), PtrArg(xo.ptr()), arg_val(M), arg_val(K2), arg_val(HN),
                    arg_val(K2), arg_val(HN), arg_val(D), arg_val(z), arg_val(z), arg_val(z), PtrArg(xn.ptr()),
                    PtrArg(sig.ptr())});
    }), double(M) * K2 * 2 + double(K2) * HN * 2 + hb + double(M) * D * 2, 2.0 * M * K2 * HN});
    std::printf("bench-hc launches (%s, %u rows, hidden %u, K %u, down N %u in %u, up K %u):\n", sh->name, M, D, HN, DN, LD, K2);
    for (const Row& r : rows)
      std::printf("  %-44s %8.1f us  %7.1f MB  %6.1f GB/s (%4.1f %%)%s\n", r.what.c_str(), r.us, r.bytes / 1e6,
                  r.bytes / r.us / 1e3, 100.0 * r.bytes / r.us / 1e3 / 638.0,
                  r.flop ? (" " + std::to_string(r.flop / r.us / 1e6).substr(0, 5) + " TFLOP/s").c_str() : "");
  }
}

// The fused forms against hc()'s launches at a 4096-row chunk:
//   resident: the down and up GEMMs over bf16 slabs made at load (16 per buffer set, rotated: each read cold, as the
//     walk's 80 blocks are) against the slab kernels' launches each step and the GEMMs over the fresh slabs;
//   norm on load: the combine writing the rows' rstd (_RS) in place of xn, the down GEMM and the up-mix fin over H
//     normalising as they load (pf_gemm NORM_A) - against _Y / _Y_MOE, the down over xn and the fin over xn; and its
//     down_f32, x and H bitwise the xn path's.
void bench_hc_fused(Dev& dv) {
  constexpr uint32_t M = 4096, R = 20, LD = kq::kPfHcDownLd, NR = 16;
  dv.set_ctl(0, M);
  for (const kq::Q4Shapes* sh : {&kq::kQwen4Moe, &kq::kFlashNext}) {
    const uint32_t D = sh->hidden, HN = sh->hc_n(), LOW = sh->hc_low, K2 = 2 * LOW, TK = sh->top_k;
    const bool tail = kq::pf_hc_down_tail(*sh);
    const std::vector<uint16_t> H0 = rbf16(size_t(M) * HN, -2.f, 2.f, 920);
    l0::Mem Hm = dv.up(H0), xn = dv.zeros(size_t(M) * HN * 2), rs = dv.zeros(size_t(M) * 16);
    l0::Mem y = dv.up(rbf16(size_t(M) * (TK + 1) * D, -1.f, 1.f, 921));
    l0::Mem inj = dv.up(std::vector<float>(size_t(M) * 4, 0.75f)), nw = dv.up(rbv(HN, 0.5f, 1.5f, 922));
    std::vector<uint32_t> route(size_t(M) * 32, 0), pair(size_t(M) * TK), hdr(kq::pf_hdr::words(), 0);
    Rng rr(923);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < TK; ++k) {
        const float wv = 0.1f;
        std::memcpy(&route[size_t(m) * 32 + 16 + k], &wv, 4);
        pair[size_t(m) * TK + k] = rr.u32() % (M * TK);
      }
      const float ws = 0.5f;
      std::memcpy(&route[size_t(m) * 32 + 26], &ws, 4);
    }
    hdr[kq::pf_hdr::kSharedRow] = M * TK;
    l0::Mem droute = dv.up(route), dpair = dv.up(pair), dhdr = dv.up(hdr);
    l0::Mem wdn = dv.up(hc_i8_blob(HN, kq::hc_down_rows(*sh), 924)), wup = dv.up(hc_i8_blob(LOW, HN, 925));
    l0::Mem slab = dv.zeros(size_t(HN) * LD * 2), dnf = dv.zeros(size_t(M) * LD * 4), h = dv.zeros(size_t(M) * K2 * 2);
    l0::Mem uslab = dv.zeros(size_t(K2) * HN * 2), xo = dv.zeros(size_t(M) * D * 2), injo = dv.zeros(size_t(M) * 16);
    std::vector<uint16_t> sigt(65536);
    for (uint32_t i = 0; i < 65536; ++i) sigt[i] = rne(1.0f / (1.0f + std::exp(-f32(uint16_t(i)))));
    l0::Mem sig = dv.up(sigt);
    const std::string dslab = kq::pf_hc_slab_variant(*sh), ug = kq::pf_hc_up_gemm_variant(M, *sh);
    const std::string fin = kq::pf_hcfin_variant(true, *sh), D_ = std::to_string(D);
    const uint64_t z = 0;
    const auto dslab_go = [&](void* out) {
      dv.cx.launch(dv.kc(dslab, "q4_hc_slab_i8"), LD / 16, HN / 8, 1, {PtrArg(wdn.ptr()), PtrArg(out), arg_val(0u), arg_val(LD)});
    };
    const auto uslab_go = [&](void* out) {
      dv.cx.launch(dv.kc(ug, "q4_hc_up_slab_i8"), HN / 16, K2 / 8, 1, {PtrArg(wup.ptr()), PtrArg(out), arg_val(0u), arg_val(HN)});
    };
    // the down GEMM: A = xn (norm false) or H with the loaded norm
    const auto down_go = [&](const void* b, bool norm) {
      if (tail) {
        const std::string v = kernels::pf_gemm_tail_variant() + (norm ? "_NA" + D_ : "");
        if (norm)
          dv.cx.launch(dv.kc(v, "pf_gemm"), M / kernels::kPfGemmTailM, LOW / 256, 1,
                       {PtrArg(Hm.ptr()), PtrArg(b), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LOW), arg_val(HN),
                        arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z), PtrArg(rs.ptr()), PtrArg(nw.ptr())});
        else
          dv.cx.launch(dv.kc(v, "pf_gemm"), M / kernels::kPfGemmTailM, LOW / 256, 1,
                       {PtrArg(xn.ptr()), PtrArg(b), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LOW), arg_val(HN),
                        arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
      } else if (norm) {
        dv.cx.launch(dv.kc("pf_gemm_T0_R_NA" + D_, "pf_gemm"), M / 256, LD / 256, 1,
                     {PtrArg(Hm.ptr()), PtrArg(b), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LD), arg_val(HN),
                      arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z), PtrArg(rs.ptr()), PtrArg(nw.ptr())});
      } else {
        const runtime::prefill::GemmBatch gb{M, HN, LD, 1, HN, LD, LD, 0, 0, 0};
        runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, xn.as<uint16_t>(), static_cast<const uint16_t*>(b), dnf.as<float>(),
                                  false, true);
      }
    };
    const auto act_go = [&] {
      dv.cx.launch(dv.kc(ug, "q4_hc_up_act"), M, 1, 1, {PtrArg(dv.ctrl.ptr()), PtrArg(dnf.ptr()), PtrArg(h.ptr()), PtrArg(injo.ptr())});
    };
    const auto fin_go = [&](const void* b, bool norm) {
      if (norm)
        dv.cx.launch(dv.kc("pf_gemm_T0_HCFIN_R_NA" + D_, "pf_gemm"), M / kernels::kPfGemmHcFinM, HN / 256, 1,
                     {PtrArg(h.ptr()), PtrArg(b), PtrArg(xo.ptr()), arg_val(M), arg_val(K2), arg_val(HN), arg_val(K2),
                      arg_val(HN), arg_val(D), arg_val(z), arg_val(z), arg_val(z), PtrArg(Hm.ptr()), PtrArg(sig.ptr()),
                      PtrArg(rs.ptr()), PtrArg(nw.ptr())});
      else
        dv.cx.launch(dv.kc(fin, "pf_gemm"), M / kernels::kPfGemmHcFinM, HN / 256, 1,
                     {PtrArg(h.ptr()), PtrArg(b), PtrArg(xo.ptr()), arg_val(M), arg_val(K2), arg_val(HN), arg_val(K2),
                      arg_val(HN), arg_val(D), arg_val(z), arg_val(z), arg_val(z), PtrArg(xn.ptr()), PtrArg(sig.ptr())});
    };
    const auto comb_go = [&](bool moe, bool rsf) {
      const std::string v = kq::pf_hc_combine_norm_variant(kq::HcSrc::Y, true, M, *sh) + (moe ? "_MOE" : "") + (rsf ? "_RS" : "");
      void* o = rsf ? rs.ptr() : xn.ptr();
      if (moe)
        dv.cx.launch(dv.kc(v, "q4_hc_combine_norm"), 1, M, 1,
                     {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()), PtrArg(o),
                      PtrArg(droute.ptr()), PtrArg(dhdr.ptr()), PtrArg(dpair.ptr())});
      else
        dv.cx.launch(dv.kc(v, "q4_hc_combine_norm"), 4, M, 1,
                     {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()), PtrArg(o)});
    };

    // bitwise: one step each way from the same H (the _MOE fold and the _Y fold)
    dslab_go(slab.ptr());
    uslab_go(uslab.ptr());
    dv.cx.wait();
    for (const bool moe : {true, false}) {
      std::vector<float> dref, dnew;
      std::vector<uint16_t> xref, xnew, href, hnew;
      for (const bool norm : {false, true}) {
        dv.imm.copy(Hm.ptr(), H0.data(), H0.size() * 2);
        dv.imm.fill(dnf.ptr(), 0u, size_t(M) * LD * 4);
        comb_go(moe, norm);
        down_go(slab.ptr(), norm);
        act_go();
        fin_go(uslab.ptr(), norm);
        dv.cx.wait();
        (norm ? dnew : dref) = dv.rd<float>(dnf, size_t(M) * LD);
        (norm ? xnew : xref) = dv.rd<uint16_t>(xo, size_t(M) * D);
        (norm ? hnew : href) = dv.rd<uint16_t>(Hm, size_t(M) * HN);
      }
      size_t dd = 0;
      for (uint32_t m = 0; m < M; ++m)
        dd += std::memcmp(dref.data() + size_t(m) * LD, dnew.data() + size_t(m) * LD, size_t(LOW + 4) * 4) != 0;
      CHECK_EQ(dd, size_t(0));
      CHECK(xref == xnew);
      CHECK(href == hnew);
      std::printf("bench-hc fused (%s): norm on load %s: down rows differing %zu, x %s, H %s\n", sh->name,
                  moe ? "_Y_MOE" : "_Y", dd, xref == xnew ? "equal" : "DIFFERS", href == hnew ? "equal" : "DIFFERS");
    }

    // the tail-form down at 128 and at 64 rows a work-group (kernels::pf_gemm_tail_m) over the first `Mr` rows, H with
    // the norm on load and xn: the 64-row form's down and inject columns word for word the 128-row form's, and timed
    if (tail)
      for (const uint32_t Mr : {2048u, 4096u})
        for (const bool norm : {true, false}) {
          std::vector<float> c[2];
          double us[2];
          for (const uint32_t wm : {128u, 64u}) {
            const std::string v = kernels::pf_gemm_tail_variant(wm) + (norm ? "_NA" + D_ : "");
            const auto one = [&] {
              if (norm)
                dv.cx.launch(dv.kc(v, "pf_gemm"), Mr / wm, LOW / 256, 1,
                             {PtrArg(Hm.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(Mr), arg_val(HN),
                              arg_val(LOW), arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z),
                              PtrArg(rs.ptr()), PtrArg(nw.ptr())});
              else
                dv.cx.launch(dv.kc(v, "pf_gemm"), Mr / wm, LOW / 256, 1,
                             {PtrArg(xn.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(Mr), arg_val(HN),
                              arg_val(LOW), arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
            };
            dv.imm.fill(dnf.ptr(), 0u, size_t(M) * LD * 4);
            one();
            dv.cx.wait();
            c[wm == 64] = dv.rd<float>(dnf, size_t(Mr) * LD);
            us[wm == 64] = bench_us(dv, R, one);
          }
          size_t bad = 0;
          for (uint32_t m = 0; m < Mr; ++m)
            bad += std::memcmp(c[0].data() + size_t(m) * LD, c[1].data() + size_t(m) * LD, size_t(LOW + 4) * 4) != 0;
          CHECK_EQ(bad, size_t(0));
          std::printf("bench-hc fused (%s): down at %u rows (%s): 128-row work-groups %.1f us, 64-row %.1f us, rows "
                      "differing %zu\n", sh->name, Mr, norm ? "norm on load" : "xn", us[0], us[1], bad);
        }
    // the four launches at 2048 rows with the 64-row down: the norm on load against xn
    if (tail) {
      constexpr uint32_t Mr = 2048;
      const auto seq = [&](bool moe, bool norm) {
        const std::string cv = kq::pf_hc_combine_norm_variant(kq::HcSrc::Y, true, M, *sh) + (moe ? "_MOE" : "") +
                               (norm ? "_RS" : "");
        void* o = norm ? rs.ptr() : xn.ptr();
        if (moe)
          dv.cx.launch(dv.kc(cv, "q4_hc_combine_norm"), 1, Mr, 1,
                       {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()),
                        PtrArg(o), PtrArg(droute.ptr()), PtrArg(dhdr.ptr()), PtrArg(dpair.ptr())});
        else
          dv.cx.launch(dv.kc(cv, "q4_hc_combine_norm"), 4, Mr, 1,
                       {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()),
                        PtrArg(o)});
        if (norm)
          dv.cx.launch(dv.kc(kernels::pf_gemm_tail_variant(64) + "_NA" + D_, "pf_gemm"), Mr / 64, LOW / 256, 1,
                       {PtrArg(Hm.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(Mr), arg_val(HN), arg_val(LOW),
                        arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z), PtrArg(rs.ptr()),
                        PtrArg(nw.ptr())});
        else
          dv.cx.launch(dv.kc(kernels::pf_gemm_tail_variant(64), "pf_gemm"), Mr / 64, LOW / 256, 1,
                       {PtrArg(xn.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(Mr), arg_val(HN), arg_val(LOW),
                        arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
        dv.cx.launch(dv.kc(ug, "q4_hc_up_act"), Mr, 1, 1,
                     {PtrArg(dv.ctrl.ptr()), PtrArg(dnf.ptr()), PtrArg(h.ptr()), PtrArg(injo.ptr())});
        if (norm)
          dv.cx.launch(dv.kc("pf_gemm_T0_HCFIN_R_NA" + D_, "pf_gemm"), Mr / kernels::kPfGemmHcFinM, HN / 256, 1,
                       {PtrArg(h.ptr()), PtrArg(uslab.ptr()), PtrArg(xo.ptr()), arg_val(Mr), arg_val(K2), arg_val(HN),
                        arg_val(K2), arg_val(HN), arg_val(D), arg_val(z), arg_val(z), arg_val(z), PtrArg(Hm.ptr()),
                        PtrArg(sig.ptr()), PtrArg(rs.ptr()), PtrArg(nw.ptr())});
        else
          dv.cx.launch(dv.kc(fin, "pf_gemm"), Mr / kernels::kPfGemmHcFinM, HN / 256, 1,
                       {PtrArg(h.ptr()), PtrArg(uslab.ptr()), PtrArg(xo.ptr()), arg_val(Mr), arg_val(K2), arg_val(HN),
                        arg_val(K2), arg_val(HN), arg_val(D), arg_val(z), arg_val(z), arg_val(z), PtrArg(xn.ptr()),
                        PtrArg(sig.ptr())});
      };
      dv.set_ctl(0, Mr);
      for (const bool moe : {true, false})
        std::printf("bench-hc fused (%s): the four launches at %u rows, 64-row down (%s): norm on load %.1f us, xn "
                    "%.1f us\n", sh->name, Mr, moe ? "_Y_MOE" : "_Y", bench_us(dv, R, [&] { seq(moe, true); }),
                    bench_us(dv, R, [&] { seq(moe, false); }));
      dv.set_ctl(0, M);
    }

    // timing: the norm on load
    for (const bool moe : {true, false}) {
      const double c0 = bench_us(dv, R, [&] { comb_go(moe, false); }), c1 = bench_us(dv, R, [&] { comb_go(moe, true); });
      const double d0 = bench_us(dv, R, [&] { down_go(slab.ptr(), false); }), d1 = bench_us(dv, R, [&] { down_go(slab.ptr(), true); });
      const double f0 = bench_us(dv, R, [&] { fin_go(uslab.ptr(), false); }), f1 = bench_us(dv, R, [&] { fin_go(uslab.ptr(), true); });
      const double s0 = bench_us(dv, R, [&] { comb_go(moe, false); down_go(slab.ptr(), false); act_go(); fin_go(uslab.ptr(), false); });
      const double s1 = bench_us(dv, R, [&] { comb_go(moe, true); down_go(slab.ptr(), true); act_go(); fin_go(uslab.ptr(), true); });
      std::printf("bench-hc fused (%s): norm on load (%s): combine %.1f -> %.1f us, down %.1f -> %.1f, fin %.1f -> %.1f; "
                  "the four launches %.1f -> %.1f us (%.3fx)\n", sh->name, moe ? "_Y_MOE" : "_Y", c0, c1, d0, d1, f0, f1,
                  s0, s1, s1 / s0);
    }

    // timing: resident slabs (NR of each, rotated) against the per-step slab kernels
    l0::Mem rdn = dv.zeros(size_t(NR) * HN * LD * 2), rup = dv.zeros(size_t(NR) * K2 * HN * 2);
    for (uint32_t i = 0; i < NR; ++i) {
      dslab_go(static_cast<uint8_t*>(rdn.ptr()) + size_t(i) * HN * LD * 2);
      uslab_go(static_cast<uint8_t*>(rup.ptr()) + size_t(i) * K2 * HN * 2);
    }
    dv.cx.wait();
    uint32_t ri = 0;
    const double p0 = bench_us(dv, R, [&] {
      dslab_go(slab.ptr());
      down_go(slab.ptr(), false);
      act_go();
      uslab_go(uslab.ptr());
      fin_go(uslab.ptr(), false);
    });
    const double p1 = bench_us(dv, R, [&] {
      down_go(static_cast<uint8_t*>(rdn.ptr()) + size_t(ri) * HN * LD * 2, false);
      act_go();
      fin_go(static_cast<uint8_t*>(rup.ptr()) + size_t(ri) * K2 * HN * 2, false);
      ri = (ri + 1) % NR;
    });
    std::printf("bench-hc fused (%s): resident slabs: down slab + down + act + up slab + up %.1f us -> resident down + "
                "act + up %.1f us (%.3fx), %.1f MB a block\n", sh->name, p0, p1, p1 / p0,
                (double(HN) * LD + double(K2) * HN) * 2 / 1e6);
  }
}

// --bench-hc-seq (alone): the l0-int8 walk's gated residual at Qwen4-35B-A3B's widths past 4096 rows, launch by launch
// as hc() binds it on the resident int8 up slab - the combine, the down, q4_hc_up_act_i8 and pf_gemm_i8_HCFIN - in its
// two forms: the norm on load (_RS combine, the down and the fin over H) and over xn (the combine writes xn, the down
// and the fin read it), the latter with the down at 128 and at 64 rows a work-group. x, H and the down's sums compared
// word for word; interleaved triples x 3 after a warm-up. The 64-row down is faster alone (--bench-hc-down), not after
// its combine.
int bench_hc_seq(Dev& dv) {
  constexpr uint32_t R = 20, LD = kq::kPfHcDownLd;
  const kq::Q4Shapes& sh = kq::kQwen4Moe;
  const uint32_t D = sh.hidden, HN = sh.hc_n(), LOW = sh.hc_low, TK = sh.top_k, DN = kq::hc_down_rows(sh);
  for (const uint32_t M : {4096u, 8192u}) {
    dv.set_ctl(0, M);
    const std::vector<uint16_t> H0 = rbf16(size_t(M) * HN, -2.f, 2.f, 960);
    l0::Mem Hm = dv.up(H0), xn = dv.zeros(size_t(M) * HN * 2), rs = dv.zeros(size_t(M) * 16);
    l0::Mem y = dv.up(rbf16(size_t(M) * (TK + 1) * D, -1.f, 1.f, 961));
    l0::Mem inj = dv.up(std::vector<float>(size_t(M) * 4, 0.75f)), nw = dv.up(rbv(HN, 0.5f, 1.5f, 962));
    std::vector<uint32_t> route(size_t(M) * 32, 0), pair(size_t(M) * TK), hdr(kq::pf_hdr::words(), 0);
    Rng rr(963);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t k = 0; k < TK; ++k) {
        const float wv = 0.1f;
        std::memcpy(&route[size_t(m) * 32 + 16 + k], &wv, 4);
        pair[size_t(m) * TK + k] = rr.u32() % (M * TK);
      }
      const float ws = 0.5f;
      std::memcpy(&route[size_t(m) * 32 + 26], &ws, 4);
    }
    hdr[kq::pf_hdr::kSharedRow] = M * TK;
    l0::Mem droute = dv.up(route), dpair = dv.up(pair), dhdr = dv.up(hdr);
    l0::Mem wdn = dv.up(hc_i8_blob(HN, DN, 964)), slab = dv.zeros(size_t(HN) * LD * 2);
    std::vector<uint8_t> w8(size_t(LOW) * HN);
    Rng rw(965);
    for (uint8_t& e : w8) e = uint8_t(rw.u32());
    l0::Mem wup = dv.up(w8), wus = dv.up(rf32(HN, 0.001f, 0.003f, 966));
    l0::Mem dnf = dv.zeros(size_t(M) * LD * 4), hq = dv.zeros(size_t(M) * LOW), xs = dv.zeros(size_t(M) * 4);
    l0::Mem xo = dv.zeros(size_t(M) * D * 2), injo = dv.zeros(size_t(M) * 16);
    std::vector<uint16_t> sigt(65536);
    for (uint32_t i = 0; i < 65536; ++i) sigt[i] = rne(1.0f / (1.0f + std::exp(-f32(uint16_t(i)))));
    l0::Mem sig = dv.up(sigt);
    dv.cx.launch(dv.kc(kq::pf_hc_slab_variant(sh), "q4_hc_slab_i8"), LD / 16, HN / 8, 1,
                 {PtrArg(wdn.ptr()), PtrArg(slab.ptr()), arg_val(0u), arg_val(LD)});
    dv.cx.wait();
    const std::string ug = kq::pf_hc_up_gemm_variant(M, sh), Ds = std::to_string(D);
    const uint64_t z = 0;
    // wm: the down's work-group rows over xn
    const auto seq = [&](bool moe, bool na, uint32_t wm = 0) {
      if (!wm) wm = kernels::pf_gemm_tail_m(M);
      const std::string cv = kq::pf_hc_combine_norm_variant(kq::HcSrc::Y, true, M, sh) + (moe ? "_MOE" : "") + (na ? "_RS" : "");
      void* o = na ? rs.ptr() : xn.ptr();
      if (moe)
        dv.cx.launch(dv.kc(cv, "q4_hc_combine_norm"), 1, M, 1,
                     {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()),
                      PtrArg(o), PtrArg(droute.ptr()), PtrArg(dhdr.ptr()), PtrArg(dpair.ptr())});
      else
        dv.cx.launch(dv.kc(cv, "q4_hc_combine_norm"), 4, M, 1,
                     {PtrArg(dv.ctrl.ptr()), PtrArg(Hm.ptr()), PtrArg(y.ptr()), PtrArg(inj.ptr()), PtrArg(nw.ptr()),
                      PtrArg(o)});
      if (na)
        dv.cx.launch(dv.kc(kq::pf_hc_na_variant(false, sh), "pf_gemm"), M / kernels::kPfGemmTailM, LOW / 256, 1,
                     {PtrArg(Hm.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LOW),
                      arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z), PtrArg(rs.ptr()),
                      PtrArg(nw.ptr())});
      else
        dv.cx.launch(dv.kc(kernels::pf_gemm_tail_variant(wm), "pf_gemm"), M / wm, LOW / 256, 1,
                     {PtrArg(xn.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LOW),
                      arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
      dv.cx.launch(dv.kc(ug, "q4_hc_up_act_i8"), M, 1, 1,
                   {PtrArg(dv.ctrl.ptr()), PtrArg(dnf.ptr()), PtrArg(hq.ptr()), PtrArg(xs.ptr()), PtrArg(injo.ptr())});
      dv.cx.launch(dv.kc(kq::pf_hcfin_i8_variant(D), "pf_gemm_i8"), M / kernels::kPfGemmHcFinM, HN / 256, 1,
                   {PtrArg(hq.ptr()), PtrArg(xs.ptr()), PtrArg(wup.ptr()), PtrArg(wus.ptr()), PtrArg(xo.ptr()),
                    arg_val(M), arg_val(LOW), arg_val(HN), arg_val(LOW / 2), arg_val(HN), arg_val(D),
                    PtrArg(na ? Hm.ptr() : xn.ptr()), PtrArg(sig.ptr()), PtrArg(rs.ptr()), PtrArg(na ? nw.ptr() : nullptr)});
    };
    for (const bool moe : {true, false}) {
      std::vector<uint16_t> x[2], h[2];
      std::vector<float> d[2];
      for (const bool na : {true, false}) {
        dv.imm.copy(Hm.ptr(), H0.data(), H0.size() * 2);
        dv.imm.fill(dnf.ptr(), 0u, size_t(M) * LD * 4);
        seq(moe, na);
        dv.cx.wait();
        x[na] = dv.rd<uint16_t>(xo, size_t(M) * D);
        h[na] = dv.rd<uint16_t>(Hm, size_t(M) * HN);
        d[na] = dv.rd<float>(dnf, size_t(M) * LD);
      }
      size_t dd = 0;
      for (uint32_t m = 0; m < M; ++m)
        dd += std::memcmp(d[0].data() + size_t(m) * LD, d[1].data() + size_t(m) * LD, size_t(LOW + 4) * 4) != 0;
      CHECK_EQ(dd, size_t(0));
      CHECK(x[0] == x[1]);
      CHECK(h[0] == h[1]);
      std::vector<double> a, b, c;
      for (int p = 0; p < 3; ++p) {
        a.push_back(bench_us(dv, R, [&] { seq(moe, true); }));
        b.push_back(bench_us(dv, R, [&] { seq(moe, false, 128); }));
        c.push_back(bench_us(dv, R, [&] { seq(moe, false, 64); }));
      }
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      std::sort(c.begin(), c.end());
      std::printf("bench-hc-seq (%s, %u rows, %s): the norm on load %.1f us, over xn with the 128-row down %.1f us "
                  "(%.3fx), the 64-row down %.1f us (%.3fx); x, H and the down's sums equal\n", sh.name, M,
                  moe ? "_Y_MOE" : "_Y", a[1], b[1], b[1] / a[1], c[1], c[1] / a[1]);
    }
  }
  return 0;
}

// --bench-hc-down (alone): Qwen4-35B-A3B's tail-form down over xn at 128 and at 64 rows a work-group, 2048..16384 rows:
// the sums word for word, interleaved pairs x 3 after a warm-up. Alone the 64-row form is faster at most heights; after
// its combine it is not (--bench-hc-seq).
int bench_hc_down(Dev& dv) {
  constexpr uint32_t R = 20, LD = kq::kPfHcDownLd;
  const kq::Q4Shapes& sh = kq::kQwen4Moe;
  const uint32_t HN = sh.hc_n(), LOW = sh.hc_low, DN = kq::hc_down_rows(sh);
  constexpr uint32_t MX = 16384;
  l0::Mem xn = dv.up(rbf16(size_t(MX) * HN, -2.f, 2.f, 970)), wdn = dv.up(hc_i8_blob(HN, DN, 971));
  l0::Mem slab = dv.zeros(size_t(HN) * LD * 2), dnf = dv.zeros(size_t(MX) * LD * 4);
  dv.cx.launch(dv.kc(kq::pf_hc_slab_variant(sh), "q4_hc_slab_i8"), LD / 16, HN / 8, 1,
               {PtrArg(wdn.ptr()), PtrArg(slab.ptr()), arg_val(0u), arg_val(LD)});
  dv.cx.wait();
  const uint64_t z = 0;
  for (uint32_t M = 1024; M <= MX; M += 1024) {
    const auto go = [&](uint32_t wm) {
      dv.cx.launch(dv.kc(kernels::pf_gemm_tail_variant(wm), "pf_gemm"), M / wm, LOW / 256, 1,
                   {PtrArg(xn.ptr()), PtrArg(slab.ptr()), PtrArg(dnf.ptr()), arg_val(M), arg_val(HN), arg_val(LOW),
                    arg_val(HN), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
    };
    std::vector<float> c[2];
    for (const uint32_t wm : {128u, 64u}) {
      dv.imm.fill(dnf.ptr(), 0u, size_t(MX) * LD * 4);
      go(wm);
      dv.cx.wait();
      c[wm == 64] = dv.rd<float>(dnf, size_t(M) * LD);
    }
    size_t bad = 0;
    for (uint32_t m = 0; m < M; ++m)
      bad += std::memcmp(c[0].data() + size_t(m) * LD, c[1].data() + size_t(m) * LD, size_t(LOW + 4) * 4) != 0;
    CHECK_EQ(bad, size_t(0));
    std::vector<double> a, b;
    for (int p = 0; p < 3; ++p) {
      a.push_back(bench_us(dv, R, [&] { go(128); }));
      b.push_back(bench_us(dv, R, [&] { go(64); }));
    }
    std::sort(a.begin(), a.end());
    std::sort(b.begin(), b.end());
    std::printf("bench-hc-down (%s, %u rows, xn): 128-row work-groups %.1f us, 64-row %.1f us (%.3fx), rows differing "
                "%zu\n", sh.name, M, a[1], b[1], b[1] / a[1], bad);
  }
  // Qwen3.8-Flash-Next's 512-column slab: gemm_l0 (256-row work-groups) against pf_gemm_T0_R_M64
  {
    const kq::Q4Shapes& fn = kq::kFlashNext;
    const uint32_t FK = fn.hc_n();
    l0::Mem fx = dv.up(rbf16(size_t(MX) * FK, -2.f, 2.f, 972)), fw = dv.up(hc_i8_blob(FK, kq::hc_down_rows(fn), 973));
    l0::Mem fslab = dv.zeros(size_t(FK) * LD * 2);
    dv.cx.launch(dv.kc(kq::pf_hc_slab_variant(fn), "q4_hc_slab_i8"), LD / 16, FK / 8, 1,
                 {PtrArg(fw.ptr()), PtrArg(fslab.ptr()), arg_val(0u), arg_val(LD)});
    dv.cx.wait();
    for (uint32_t M = 1024; M <= MX; M += 1024) {
      const auto go = [&](bool m64) {
        if (m64)
          dv.cx.launch(dv.kc(kernels::pf_gemm_m64_variant(), "pf_gemm"), M / 64, LD / 256, 1,
                       {PtrArg(fx.ptr()), PtrArg(fslab.ptr()), PtrArg(dnf.ptr()), arg_val(M), arg_val(FK), arg_val(LD),
                        arg_val(FK), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
        else
          runtime::prefill::gemm_l0(dv.cx, dv.kc, runtime::prefill::GemmBatch{M, FK, LD, 1, FK, LD, LD, 0, 0, 0},
                                    fx.as<uint16_t>(), fslab.as<uint16_t>(), dnf.as<float>(), false, true);
      };
      std::vector<float> c[2];
      for (const bool m64 : {false, true}) {
        dv.imm.fill(dnf.ptr(), 0u, size_t(MX) * LD * 4);
        go(m64);
        dv.cx.wait();
        c[m64] = dv.rd<float>(dnf, size_t(M) * LD);
      }
      size_t bad = 0;
      for (uint32_t m = 0; m < M; ++m)
        bad += std::memcmp(c[0].data() + size_t(m) * LD, c[1].data() + size_t(m) * LD,
                           size_t(kq::hc_down_rows(fn)) * 4) != 0;
      CHECK_EQ(bad, size_t(0));
      std::vector<double> a, b;
      for (int p = 0; p < 3; ++p) {
        a.push_back(bench_us(dv, R, [&] { go(false); }));
        b.push_back(bench_us(dv, R, [&] { go(true); }));
      }
      std::sort(a.begin(), a.end());
      std::sort(b.begin(), b.end());
      std::printf("bench-hc-down (%s, %u rows, xn): the slab GEMM %.1f us, 64-row work-groups %.1f us (%.3fx), rows "
                  "differing %zu\n", fn.name, M, a[1], b[1], b[1] / a[1], bad);
    }
  }
  return 0;
}

int bench_hc(Dev& dv) {
  bench_hc_launches(dv);
  bench_hc_fused(dv);
  constexpr uint32_t M = 4096, R = 20, LD = kq::kPfHcDownLd;
  for (const kq::Q4Shapes* sh : {&kq::kQwen4Moe, &kq::kFlashNext}) {
    const uint32_t K = sh->hc_n();
    l0::Mem x = dv.up(rbf16(size_t(M) * K, -1.f, 1.f, 900)), slab = dv.up(rbf16(size_t(K) * LD, -0.02f, 0.02f, 901));
    l0::Mem part = dv.zeros(size_t(8) * M * LD * 4);
    const auto down = [&](uint32_t S, uint32_t N) {
      const runtime::prefill::GemmBatch gb{M, K / S, N, S, K, LD, LD, K / S, size_t(K / S) * LD, size_t(M) * LD};
      return bench_us(dv, R, [&] {
        runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, x.as<uint16_t>(), slab.as<uint16_t>(), part.as<float>(), false, true);
      });
    };
    const double d1 = down(1, LD);
    std::printf("bench-hc (%s): down K %u N %u (%u used): whole %.1f us", sh->name, K, LD, kq::hc_down_rows(*sh), d1);
    for (uint32_t S : {2u, 4u, 8u}) std::printf(", split %u %.1f us", S, down(S, LD));
    std::printf(", N 256 alone %.1f us\n", down(1, 256));
    const std::string fin = kq::pf_hcfin_variant(true, *sh);
    const uint32_t N = K;
    l0::Mem a = dv.up(rbf16(size_t(M) * 2 * sh->hc_low, -0.5f, 0.5f, 902));
    l0::Mem us = dv.up(rbf16(size_t(2) * sh->hc_low * N, -0.05f, 0.05f, 903)), xn = dv.up(rbf16(size_t(M) * N, -1.f, 1.f, 904));
    l0::Mem xo = dv.zeros(size_t(M) * sh->hidden * 2), sig = dv.zeros(size_t(65536) * 2);
    const auto up = [&](uint32_t Ku) {
      const uint64_t z = 0;
      return bench_us(dv, R, [&] {
        dv.cx.launch(dv.kc(fin, "pf_gemm"), M / kernels::kPfGemmHcFinM, N / runtime::prefill::kPfGemmTile, 1,
                     {PtrArg(a.ptr()), PtrArg(us.ptr()), PtrArg(xo.ptr()), arg_val(M), arg_val(Ku), arg_val(N),
                      arg_val(2 * sh->hc_low), arg_val(N), arg_val(sh->hidden), arg_val(z), arg_val(z), arg_val(z),
                      PtrArg(xn.ptr()), PtrArg(sig.ptr())});
      });
    };
    std::printf("bench-hc (%s): up %s K %u %.1f us, K %u (hi alone) %.1f us\n", sh->name, fin.c_str(), 2 * sh->hc_low,
                up(2 * sh->hc_low), sh->hc_low, up(sh->hc_low));
    for (uint32_t S : {2u, 4u}) std::printf("bench-hc (%s): down N 256 split %u %.1f us\n", sh->name, S, down(S, 256));
    // the up linear's k loop alone, fp32 out: bf16 pf_gemm_T0_R at K 2 x low / low against int8 pf_gemm_i8 at K low
    l0::Mem cf = dv.zeros(size_t(M) * N * 4), xs = dv.up(std::vector<float>(M, 0.01f)), ws = dv.up(std::vector<float>(N, 0.01f));
    const auto bf = [&](uint32_t Ku) {
      const runtime::prefill::GemmBatch gb{M, Ku, N, 1, 2 * sh->hc_low, N, N, 0, 0, 0};
      return bench_us(dv, R, [&] {
        runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, a.as<uint16_t>(), us.as<uint16_t>(), cf.as<float>(), false, true);
      });
    };
    const uint32_t Ki = sh->hc_low;
    const double i8 = bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc(kernels::pf_gemm_i8_variant(false), "pf_gemm_i8"), M / 256, N / kernels::kPfGemmI8WgN, 1,
                   {PtrArg(a.ptr()), PtrArg(xs.ptr()), PtrArg(us.ptr()), PtrArg(ws.ptr()), PtrArg(cf.ptr()), arg_val(M),
                    arg_val(Ki), arg_val(N), arg_val(Ki / 2), arg_val(N), arg_val(N)});
    });
    l0::Mem xg = dv.up(std::vector<float>(size_t(M) * Ki / 64, 0.01f)), wg = dv.up(std::vector<float>(size_t(Ki / 32) * N, 0.01f));
    const double i8g = bench_us(dv, R, [&] {
      dv.cx.launch(dv.kc("pf_gemm_i8_G", "pf_gemm_i8"), M / 256, N / kernels::kPfGemmI8WgN, 1,
                   {PtrArg(a.ptr()), PtrArg(xg.ptr()), PtrArg(us.ptr()), PtrArg(wg.ptr()), PtrArg(cf.ptr()), arg_val(M),
                    arg_val(Ki), arg_val(N), arg_val(Ki / 2), arg_val(N), arg_val(N)});
    });
    const double i8n = bench_us(dv, R, [&] {   // the 256 x 128 tile (no spills)
      dv.cx.launch(dv.kc("pf_gemm_i8_GN", "pf_gemm_i8"), M / 256, N / 128, 1,
                   {PtrArg(a.ptr()), PtrArg(xg.ptr()), PtrArg(us.ptr()), PtrArg(wg.ptr()), PtrArg(cf.ptr()), arg_val(M),
                    arg_val(Ki), arg_val(N), arg_val(Ki / 2), arg_val(N), arg_val(N)});
    });
    std::printf("bench-hc (%s): up linear fp32 out: bf16 K %u %.1f us, bf16 K %u %.1f us, int8 K %u %.1f us (whole-K "
                "scales), %.1f us (groups of 64 / 32), %.1f us (groups, 256 x 128 tile)\n",
                sh->name, 2 * sh->hc_low, bf(2 * sh->hc_low), sh->hc_low, bf(sh->hc_low), Ki, i8, i8g, i8n);
    // the down at 128 rows a work-group (pf_gemm_T0_R_M128: the slab's k order, so its sums bitwise): the whole slab,
    // and where the down columns fill whole 256-column tiles, those alone with the inject columns past them as the
    // last column block's tail atom (_T); each checked word for word against the slab's columns [0, down rows). Then
    // the slab kernel (q4_hc_slab_i8) at the slab's width against the down rows'.
    const uint32_t DR = kq::hc_down_rows(*sh), NT = sh->hc_low / 256 * 256;
    l0::Mem ref = dv.zeros(size_t(M) * LD * 4), c = dv.zeros(size_t(M) * LD * 4);
    runtime::prefill::gemm_l0(dv.cx, dv.kc, runtime::prefill::GemmBatch{M, K, LD, 1, K, LD, LD, 0, 0, 0},
                              x.as<uint16_t>(), slab.as<uint16_t>(), ref.as<float>(), false, true);
    dv.cx.wait();
    const std::vector<float> want = dv.rd<float>(ref, size_t(M) * LD);
    const auto m128 = [&](const char* v, uint32_t N, uint32_t ldb) {
      const uint64_t z = 0;
      const auto one = [&] {
        dv.cx.launch(dv.kc(v, "pf_gemm"), M / 128, N / 256, 1,
                     {PtrArg(x.ptr()), PtrArg(slab.ptr()), PtrArg(c.ptr()), arg_val(M), arg_val(K), arg_val(N),
                      arg_val(K), arg_val(ldb), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
      };
      dv.imm.fill(c.ptr(), 0u, c.size());
      one();
      dv.cx.wait();
      const std::vector<float> got = dv.rd<float>(c, size_t(M) * LD);
      size_t bad = 0;
      for (uint32_t m = 0; m < M; ++m)
        bad += std::memcmp(&got[size_t(m) * LD], &want[size_t(m) * LD], size_t(DR) * 4) != 0;
      const double us = bench_us(dv, R, one);
      std::printf("bench-hc (%s): down %s N %u ldb %u: %.1f us, rows differing in [0, %u): %zu\n", sh->name, v, N, ldb,
                  us, DR, ldb == LD ? bad : size_t(0));
      return us;
    };
    m128("pf_gemm_T0_R_M128", LD, LD);
    if (NT == sh->hc_low && DR <= NT + 16) {
      m128("pf_gemm_T0_R_M128", NT, LD);
      m128("pf_gemm_T0_R_M128_T2", NT, LD);
      // tp's 2048-row chunk splits by rows: 1024 a card, where the slab takes pf_gemm_small (gemm_l0)
      constexpr uint32_t Mh = 1024;
      const uint64_t z = 0;
      const double sm = bench_us(dv, R, [&] {
        runtime::prefill::gemm_l0(dv.cx, dv.kc, runtime::prefill::GemmBatch{Mh, K, LD, 1, K, LD, LD, 0, 0, 0},
                                  x.as<uint16_t>(), slab.as<uint16_t>(), c.as<float>(), false, false);
      });
      const double t2 = bench_us(dv, R, [&] {
        dv.cx.launch(dv.kc("pf_gemm_T0_R_M128_T2", "pf_gemm"), Mh / 128, NT / 256, 1,
                     {PtrArg(x.ptr()), PtrArg(slab.ptr()), PtrArg(c.ptr()), arg_val(Mh), arg_val(K), arg_val(NT),
                      arg_val(K), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
      });
      std::printf("bench-hc (%s): down at %u rows: the slab (pf_gemm_small) %.1f us, pf_gemm_T0_R_M128_T2 %.1f us\n",
                  sh->name, Mh, sm, t2);
    }
    // the slab's down at 128 and 64 rows a work-group (pf_gemm_T0_R_M128 / _M64) against the slab's pf_gemm (the
    // plain order at 2048 rows, raster past it, as the walk binds them), word for word in [0, down rows)
    if (NT != sh->hc_low)
      for (const uint32_t Mr : {2048u, 4096u}) {
        const uint64_t z = 0;
        const runtime::prefill::GemmBatch gb{Mr, K, LD, 1, K, LD, LD, 0, 0, 0};
        const auto slab_go = [&] {
          runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, x.as<uint16_t>(), slab.as<uint16_t>(), ref.as<float>(), false,
                                    Mr > 2048);
        };
        slab_go();
        dv.cx.wait();
        const std::vector<float> w = dv.rd<float>(ref, size_t(Mr) * LD);
        std::printf("bench-hc (%s): down at %u rows: the slab %.1f us", sh->name, Mr, bench_us(dv, R, slab_go));
        for (const uint32_t wm : {128u, 64u}) {
          const std::string v = "pf_gemm_T0_R_M" + std::to_string(wm);
          const auto one = [&] {
            dv.cx.launch(dv.kc(v, "pf_gemm"), Mr / wm, LD / 256, 1,
                         {PtrArg(x.ptr()), PtrArg(slab.ptr()), PtrArg(c.ptr()), arg_val(Mr), arg_val(K), arg_val(LD),
                          arg_val(K), arg_val(LD), arg_val(LD), arg_val(z), arg_val(z), arg_val(z)});
          };
          dv.imm.fill(c.ptr(), 0u, c.size());
          one();
          dv.cx.wait();
          const std::vector<float> got = dv.rd<float>(c, size_t(Mr) * LD);
          size_t bad = 0;
          for (uint32_t m = 0; m < Mr; ++m)
            bad += std::memcmp(&got[size_t(m) * LD], &w[size_t(m) * LD], size_t(DR) * 4) != 0;
          CHECK_EQ(bad, size_t(0));
          std::printf(", %s %.1f us (rows differing %zu)", v.c_str(), bench_us(dv, R, one), bad);
        }
        std::printf("\n");
      }
    l0::Mem w8 = dv.zeros(size_t(K) * DR + size_t(K / 32) * DR * 2), sl = dv.zeros(size_t(K) * LD * 2);
    for (uint32_t ns : {LD, DR})
      std::printf("bench-hc (%s): slab %s ns %u: %.1f us\n", sh->name, kq::pf_hc_slab_variant(*sh).c_str(), ns,
                  bench_us(dv, R, [&] {
                    dv.cx.launch(dv.kc(kq::pf_hc_slab_variant(*sh), "q4_hc_slab_i8"), ns / 16, K / 8, 1,
                                 {PtrArg(w8.ptr()), PtrArg(sl.ptr()), arg_val(0u), arg_val(ns)});
                  }));
  }
  return 0;
}

// --fp32-fin [--time] (alone): the hyper-connection fin's fp32-operand forms (runtime/prefill/fp32_operands.h) in each
// of its three binaries - pf_gemm_i8 HC8_FIN (the resident int8 up slab), pf_gemm HC_FIN (the bf16 slab; the NA form
// where the model folds the norm into the load) and q4_hc_up_fin (up to kPfSmallMaxRows rows) - against the form
// without them, the same random inputs: x's bf16 rows bitwise the plain form's in _F32 and _F32_Q64, the fp32 rows
// equal in both and each rounding to x's word, and _F32_Q64's int8 rows and scales tests/kernels/rotq_ref.h's
// quant_g64 of the fp32 row (pf_moe_i8_quant's layout), every row the binary writes. Spill 0. `--time`: the fin +
// pf_moe_i8_quant over x (main's experts' operand) against _F32_Q64 alone, and the fin + pf_quant_had over x (the
// mixer's) against _F32 + pf_quant_had _F32 over its fp32 rows - interleaved, medians.
uint32_t spill_of(Dev& dv, const std::string& v, const char* entry) {
  ze_kernel_properties_t pr{};
  pr.stype = ZE_STRUCTURE_TYPE_KERNEL_PROPERTIES;
  zeKernelGetProperties(dv.kc(v, entry).handle(), &pr);
  return pr.spillMemSize;
}
int fp32_fin(Dev& dv, bool timing) {
  constexpr uint32_t R = 20;
  for (const kq::Q4Shapes* sh : {&kq::kQwen4Moe, &kq::kFlashNext, &kq::kQwen4Dense}) {
    const uint32_t D = sh->hidden, HN = sh->hc_n(), LOW = sh->hc_low, G = D / 64, Kq = (D + 1023) / 1024 * 1024;
    std::vector<uint16_t> sigt(65536);
    for (uint32_t i = 0; i < 65536; ++i) sigt[i] = rne(1.0f / (1.0f + std::exp(-f32(uint16_t(i)))));
    const l0::Mem sig = dv.up(sigt);
    // forms: 0 pf_gemm_i8 HC8_FIN, 1 pf_gemm HC_FIN (_R), 2 its NA form, 3 q4_hc_up_fin, 4 the int8 form with the norm
    // in its load (H in xn's place, the rstd and the norm weights after); 5, 6, 7 form 3 at the wider chunks
    for (uint32_t f = 0; f < 8; ++f) {
      const uint32_t form = f > 4 ? 3 : f, cap = f > 4 ? kC << (f - 4) : kC;
      if ((form == 2 || form == 4) && !kq::pf_hc_norm_load(*sh)) continue;
      const bool i8 = form == 0 || form == 4;
      const uint32_t M = form == 3 ? 1000u : 4096u, Mp = (M + 255) / 256 * 256;
      dv.set_ctl(0, M);
      const uint32_t K = i8 ? LOW : 2 * LOW;
      const l0::Mem a = i8 ? dv.up(rf32(size_t(Mp) * K / 4, -1e30f, 1e30f, 1001))   // int8 words, any bits
                                  : dv.up(rbf16(size_t(Mp) * K, -1.f, 1.f, 1002));
      std::vector<uint8_t> w8(size_t(K) * HN);
      Rng rw(1003);
      for (uint8_t& e : w8) e = uint8_t(rw.u32());
      const l0::Mem w = i8 ? dv.up(w8) : dv.up(rbf16(size_t(K) * HN, -0.05f, 0.05f, 1004));
      const l0::Mem ws = dv.up(rf32(HN, 0.001f, 0.003f, 1005)), xs = dv.up(rf32(Mp, 0.01f, 0.02f, 1006));
      const l0::Mem xn = dv.up(rbf16(size_t(Mp) * HN, -2.f, 2.f, 1007)), rs = dv.up(rf32(size_t(Mp) * 4, 0.5f, 1.5f, 1008));
      const l0::Mem nw = dv.up(rf32(HN, 0.5f, 1.5f, 1009)), sums = dv.up(rf32(size_t(Mp) * HN, -4.f, 4.f, 1010));
      l0::Mem x = dv.zeros(size_t(Mp) * D * 2), xf = dv.zeros(size_t(Mp) * D * 4), gq = dv.zeros(size_t(Mp) * D),
              gs = dv.zeros(size_t(Mp) * G * 4);
      std::string v, entry;
      if (i8) v = kq::pf_hcfin_i8_variant(D), entry = "pf_gemm_i8";
      if (form == 1) v = kq::pf_hcfin_variant(true, *sh), entry = "pf_gemm";
      if (form == 2) v = kq::pf_hc_na_variant(true, *sh), entry = "pf_gemm";
      if (form == 3) v = kq::pf_hc_up_gemm_variant(cap, *sh), entry = "q4_hc_up_fin";
      // the argument values live in pv / uv (reserved: no reallocation) until the launch has copied them
      const auto fin = [&](const std::string& sfx) {
        std::vector<const void*> pv;
        std::vector<uint64_t> uv;
        std::vector<KernelArg> g;
        pv.reserve(24);
        uv.reserve(24);
        const auto P = [&](const void* p) {
          pv.push_back(p);
          g.push_back(KernelArg{&pv.back(), sizeof(const void*)});
        };
        const auto U = [&](uint32_t u) {
          uv.push_back(u);
          g.push_back(KernelArg{&uv.back(), 4});
        };
        const auto Z = [&] {
          uv.push_back(0);
          g.push_back(KernelArg{&uv.back(), 8});
        };
        if (i8) {
          for (const void* p : {a.ptr(), xs.ptr(), w.ptr(), ws.ptr(), x.ptr()}) P(p);
          for (uint32_t u : {Mp, K, HN, K / 2, HN, D}) U(u);
          for (const void* p : {xn.ptr(), sig.ptr(), form == 4 ? rs.ptr() : xn.ptr(), form == 4 ? nw.ptr() : nullptr})
            P(p);
        } else if (form == 3) {
          for (const void* p : {dv.ctrl.ptr(), sums.ptr(), xn.ptr(), x.ptr()}) P(p);
        } else {
          for (const void* p : {a.ptr(), w.ptr(), x.ptr()}) P(p);
          for (uint32_t u : {Mp, K, HN, K, HN, D}) U(u);
          Z();
          Z();
          Z();
          P(xn.ptr());
          P(sig.ptr());
          if (form == 2) {
            P(rs.ptr());
            P(nw.ptr());
          }
        }
        if (!sfx.empty()) P(xf.ptr());
        if (sfx == "_F32_Q64") {
          P(gq.ptr());
          P(gs.ptr());
        }
        l0::Kernel& k = dv.kc(v + sfx, entry.c_str());
        if (form == 3)
          dv.cx.launch(k, D / 64, M, 1, std::span<const KernelArg>(g));
        else
          dv.cx.launch(k, Mp / kernels::kPfGemmHcFinM, HN / 256, 1, std::span<const KernelArg>(g));
      };
      const uint32_t rows = form == 3 ? M : Mp;   // the rows the binary writes
      fin("");
      dv.cx.wait();
      const std::vector<uint16_t> x0 = dv.rd<uint16_t>(x, size_t(rows) * D);
      fin("_F32");
      dv.cx.wait();
      const std::vector<uint16_t> x1 = dv.rd<uint16_t>(x, size_t(rows) * D);
      const std::vector<float> f1 = dv.rd<float>(xf, size_t(rows) * D);
      dv.imm.fill(xf.ptr(), 0u, xf.size());
      fin("_F32_Q64");
      dv.cx.wait();
      const std::vector<uint16_t> x2 = dv.rd<uint16_t>(x, size_t(rows) * D);
      const std::vector<float> f2 = dv.rd<float>(xf, size_t(rows) * D);
      const std::vector<int8_t> q2 = dv.rd<int8_t>(gq, size_t(rows) * D);
      const std::vector<float> s2 = dv.rd<float>(gs, size_t(rows) * G);
      size_t bad_r = 0, bad_q = 0, bad_s = 0, finite = 0;
      std::vector<int8_t> q(D);
      std::vector<float> sc(G), row(D);
      for (uint32_t m = 0; m < rows; ++m) {
        for (uint32_t c = 0; c < D; ++c) {
          const size_t i = size_t(m) * D + c;
          bad_r += rne(f1[i]) != x0[i];
          finite += std::isfinite(f1[i]);
          row[c] = f2[i];
        }
        rotq_ref::quant_g64(row, q.data(), sc.data());
        for (uint32_t c = 0; c < D; ++c) bad_q += q[c] != q2[size_t(m) * D + c];
        for (uint32_t g = 0; g < G; ++g) bad_s += std::memcmp(&sc[g], &s2[size_t(m) * G + g], 4) != 0;
      }
      const uint32_t sp1 = spill_of(dv, v + "_F32", entry.c_str()), sp2 = spill_of(dv, v + "_F32_Q64", entry.c_str());
      std::printf("fp32-fin %s %s%s M %u: x %s / %s, xf equal %s, rne(xf) != x %zu, finite %zu of %zu, int8 %zu / scales "
                  "%zu differ from quant_g64; spill _F32 %u _F32_Q64 %u B\n",
                  sh->name, (v + "/" + entry).c_str(), form == 4 ? " (norm in the load)" : "", rows, x1 == x0 ? "equal" : "DIFFER", x2 == x0 ? "equal" : "DIFFER",
                  f1 == f2 ? "yes" : "NO", bad_r, finite, f1.size(), bad_q, bad_s, sp1, sp2);
      CHECK(x1 == x0 && x2 == x0 && f1 == f2);
      CHECK_EQ(bad_r + bad_q + bad_s, size_t(0));
      CHECK_EQ(sp1 + sp2, 0u);
      if (!timing || form == 2 || form == 3 || sh->dense) continue;
      // the experts' operand: main's fin + pf_moe_i8_quant over x against the fin's _F32_Q64; the mixer's: main's fin
      // + pf_quant_had over x against _F32 + pf_quant_had _F32 over xf
      const std::string mq = "pf_moe_i8gu_K" + std::to_string(D) + "_N" + std::to_string(2 * (sh == &kq::kFlashNext ? 640 : 512));
      const l0::Mem sg = dv.up(std::vector<float>(Kq, 1.0f)), hq = dv.zeros(size_t(Mp) * Kq), hs = dv.zeros(size_t(Mp) * G * 4);
      const auto moe_q = [&] {
        dv.cx.launch(dv.kc(mq, "pf_moe_i8_quant"), (Mp + 3) / 4, 1, 1,
                     {PtrArg(x.ptr()), PtrArg(hq.ptr()), PtrArg(hs.ptr()), arg_val(Mp)});
      };
      const auto had = [&](bool f32) {
        dv.cx.launch(dv.kc(kernels::fp32_form(kernels::pf_quant_had_variant(D), f32), "pf_quant_had"), Mp, 1, 1,
                     {PtrArg(f32 ? xf.ptr() : x.ptr()), PtrArg(sg.ptr()), PtrArg(hq.ptr()), PtrArg(hs.ptr()), arg_val(D)});
      };
      std::vector<double> e0, e1, m0, m1;
      for (int p = 0; p < 15; ++p) {
        e0.push_back(bench_us(dv, R, [&] { fin(""); moe_q(); }));
        e1.push_back(bench_us(dv, R, [&] { fin("_F32_Q64"); }));
        m0.push_back(bench_us(dv, R, [&] { fin(""); had(false); }));
        m1.push_back(bench_us(dv, R, [&] { fin("_F32"); had(true); }));
      }
      for (auto* t : {&e0, &e1, &m0, &m1}) std::sort(t->begin(), t->end());
      std::printf("fp32-fin time %s %s %u rows: experts' x fin + pf_moe_i8_quant %.1f -> _F32_Q64 %.1f us (x%.3f); "
                  "mixer's x fin + pf_quant_had %.1f -> _F32 + _F32 quant %.1f us (x%.3f)\n",
                  sh->name, v.c_str(), Mp, e0[7], e1[7], e1[7] / e0[7], m0[7], m1[7], m1[7] / m0[7]);
    }
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Dev dv;
  if (argc > 1 && std::string(argv[1]) == "--fp32-fin") return fp32_fin(dv, argc > 2 && std::string(argv[2]) == "--time");
  if (argc > 1 && std::string(argv[1]) == "--bench-hc") return bench_hc(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-hc-down") return bench_hc_down(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-hc-seq") return bench_hc_seq(dv);
  std::printf("qwen4exp_pf_kernels_test on %s\n", dv.ctx.name().c_str());
  slabs(dv);
  hc(dv);
  hc_widths(dv);
  indexer(dv);
  ple(dv, kq::kFlashNext);
  ple(dv, kq::kQwen4Moe);
  const uint32_t C = 64;
  const std::vector<uint16_t> x = rbf16(size_t(kC) * H, -0.2f, 0.2f, 120);
  const std::vector<uint32_t> routes = routers(dv, C, x);
  moe_block(dv, x, routes, C);
  sort_adversaries(dv);
  attention(dv);
  std::printf("qwen4exp_pf_kernels_test OK\n");
  return 0;
}
