// lfm3_kernels_test - LFM3's prompt-pass kernels (d1-Omni-2B's text model) on the card against their host twins
// (tests/kernels/lfm3_ref.h):
//   1. the norm and the sandwich at hidden 2048, eps 1e-5: pf_res_fold (SP0, _Z) + kol_norm_finish + kol_post_add,
//      residual, x, a and every chunk sum bit-exact;
//   2. the short convolution (lfm3_short_conv) over 300 rows: bit-exact;
//   3. the attention prep (kol_attn_prep LFM3) over 37 rows, both RoPE tables (full: zero-tail partial at theta 1e6;
//      sliding: whole head at 1e4) at positions to 4130: q (bf16), k, v bit-exact; the gate within one bf16 ulp
//      (OpenCL's `exp` is not the host's), the count printed;
//   4. the flash attention over the pass's own rows against fp64 (cosine >= 0.99999 a row and head): the full layer's
//      `set` mask (state 600 rows, three questions; and a state alone) in the 8-row form and the query-in-the-lane
//      forms (P hi + lo, one bf16 P; their cosine against the 8-row form printed), and the window of 256 over 1000
//      rows (the 8-row and the query-in-the-lane forms); the mask by its effect: a question's rows bitwise unchanged
//      when another question's K / V change, a state row changed; replay bitwise;
//   5. the slot head: pf_gemm_T1 of 5 rows against a [vocab][2048] table (the tied embedding's layout), every logit
//      within cosine 0.99999 of fp64 per row;
//   6. the fused norms, at 1 and 4 sub-groups a 1024-block: W8A8's ending in the rotation and quantisation,
//      pf_res_norm_quant (layer 0's norm) against pf_res_fold + kol_norm_finish + pf_quant_had and
//      pf_sandwich_norm_quant against pf_res_fold _Z + kol_post_add + kol_norm_finish + pf_quant_had (residual, int8
//      rows and row scales bit-exact); pf_sandwich_norm against pf_res_fold _Z + kol_post_add + kol_norm_finish
//      (residual and x bit-exact).
//   7. W8A8's conv ending in out_proj's quantiser: lfm3_short_conv_quant (1 and 4 sub-groups a 1024-block) against
//      lfm3_short_conv + pf_quant_had over 300 rows, int8 rows and row scales bit-exact.
// d1-Omni-2B's audio encoder and downsampler (tests/kernels/lfm3_ref.h's audio twins; the SiLU through the table the
// card writes, pf_silu_table, itself held to the host's SiLU within one bf16 ulp):
//   8. the 3x3 stride-2 convolutions (lfm3_audio_conv): conv_in over 128 mel bins (SiLU) and the depthwise ones over
//      64 and 32 bins, at 1, 7, 8, 999 and 2,100 input rows, bit-exact; at 2,100 rows two chunks (the second from its
//      halo row) give the whole run's bytes;
//   9. vis_epi's bias + SiLU form over 37 rows x 256 columns, and the short convolution at 768 channels and 3 taps
//      over 300 rows: bit-exact;
//  10. the attention prep at head 96 (kol_attn_prep LFM2) over 1, 125 and 7,500 rows: q, k, v bit-exact;
//  11. the window of 32 at head 96 (kol_pf_flash_attn LFM2) over 1, 31, 32, 33, 125 and 7,500 rows against fp64
//      (cosine >= 0.99999 a row and head; the walk's dot order and the card's `exp` have no host copy); bitwise: a
//      clip's first rows whatever its length, replay, and the window by its effect (a changed key moves the 32 rows
//      that see it and no other).
// --bench-norm-quant: 6's launches against the fused ones at 200 / 1k / 4k / 16k rows, interleaved after a warm-up.
// --bench-quant-fold: 7's launches against the fused one at 200 / 1k / 4k / 16k rows, interleaved after a warm-up.
// --bench-flash: the `set` forms at 1k / 4k / 16k rows (1 and 16 questions) and the sliding forms, interleaved after a
// warm-up.
// --bench-prep: the attention prep (bf16 store in) at 200 / 1k / 4k / 16k rows against its byte floor at 600 GB/s.
// --bench-linears: the bf16 layer linears over their whole N (the pass's gemm_l0 / gemm_l0_silu) as pf_gemm_small
// against pf_gemm at 64 to 1024 rows, interleaved after a warm-up.
// --bench-audio: 8-11's kernels at a downsampler chunk of 2,048 frames and at 125 / 750 / 7,500 rows (10 / 60 / 600 s
// of audio), the median of five rounds of twenty launches after a warm-up.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/lfm3_kernels.h"
#include "kernels/lfm3_ref.h"
#include "kernels/prep_ref.h"
#include "kernels/vision/vision_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/lfm3.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8_signs.h"
#include "runtime/prefill/kernels.h"

namespace {

namespace kl = kernels::lfm3;
namespace lr = lfm3_ref;
using lr::f32;
using lr::rf;
using lr::rne;
using runtime::prefill::arg_val;
using runtime::prefill::KernelArg;
using runtime::prefill::PtrArg;

constexpr uint32_t H = kl::kHidden, HD = kl::kHd, QH = kl::kQHeads, KVH = kl::kKvHeads, QN = QH * HD, KVN = KVH * HD,
                   G = kl::kG, M = kl::kRows;
static_assert(H == lr::kHidden && QH == lr::kQHeads && KVH == lr::kKvHeads && kl::kQkvN == lr::kQkvN &&
                  kl::kQkvLd == lr::kQkvLd && G == lr::kG,
              "kernels::lfm3 and lfm3_ref disagree");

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
// the W8A8 GEMM's bf16 store of fp32 sums (pf_gemm_i8_B16): rne of each
std::vector<uint16_t> to_bf16(const std::vector<float>& v) {
  std::vector<uint16_t> o(v.size());
  for (size_t i = 0; i < v.size(); ++i) o[i] = rne(v[i]);
  return o;
}
// the conv taps as the card holds them: [7][2048], tap-major (the host twin's [2048][7] transposed)
std::vector<float> tap_major(const std::vector<float>& t) {
  std::vector<float> o(t.size());
  for (uint32_t c = 0; c < H; ++c)
    for (uint32_t k = 0; k < kl::kTaps; ++k) o[size_t(k) * H + c] = t[size_t(c) * kl::kTaps + k];
  return o;
}
double cosine16(const std::vector<double>& a, const uint16_t* b) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < a.size(); ++i) {
    const double x = f32(b[i]);
    ab += a[i] * x;
    aa += a[i] * a[i];
    bb += x * x;
  }
  return (aa == 0 && bb == 0) ? 1.0 : ab / std::sqrt(aa * bb);
}

struct Dev {
  l0::Context ctx{0};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  runtime::prefill::Context cx{ctx};
  runtime::prefill::KernelCache kc{ctx};
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 4));
    imm.copy(m.ptr(), v.data(), v.size() * sizeof(T));
    return m;
  }
  l0::Mem zeros(size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.fill(m.ptr(), 0u, bytes);
    return m;
  }
  template <class T>
  std::vector<T> rd(const l0::Mem& m, size_t n) {
    std::vector<T> v(n);
    imm.copy(v.data(), m.ptr(), n * sizeof(T));
    return v;
  }
  void go(const std::string& v, const char* entry, uint32_t gx, uint32_t gy, uint32_t gz,
          std::initializer_list<KernelArg> args) {
    cx.launch(kc(v, entry), gx, gy, gz, args);
    cx.wait();
  }
};

// ---- 1. the norm and the sandwich ----------------------------------------------------------------
void norms(Dev& dv) {
  const uint32_t C = 37;
  std::vector<uint16_t> resid = rbf16(size_t(C) * H, -2.f, 2.f, 10);
  for (uint32_t k = 0; k < H / 2; ++k) resid[k] = rne(f32(resid[k]) * 0.01f);   // unequal chunks
  const std::vector<float> part = rf32(size_t(C) * H, -0.5f, 0.5f, 11);
  std::vector<float> w(H), w2(H);
  for (uint32_t k = 0; k < H; ++k) {
    w[k] = rf(0.3f + float(k % 11) * 0.1f);
    w2[k] = rf(1.5f + float(k % 7) * 0.2f);
  }
  l0::Mem dr = dv.up(resid), dp = dv.up(part), dw = dv.up(w), dw2 = dv.up(w2), ss = dv.zeros(size_t(G) * M * 4),
          xn = dv.zeros(size_t(C) * H * 2), a = dv.zeros(size_t(C) * H * 2), sa = dv.zeros(size_t(G) * M * 4);
  dv.go(kl::fold_variant(false), "pf_res_fold", G, C, 1,
        {PtrArg(dp.ptr()), PtrArg(dr.ptr()), PtrArg(ss.ptr()), arg_val(M)});
  dv.go(kl::norm_variant(), "kol_norm_finish", kl::kNormW, C, 1,
        {PtrArg(ss.ptr()), PtrArg(dr.ptr()), PtrArg(dw.ptr()), PtrArg(xn.ptr())});
  std::vector<uint16_t> r_ref = resid, x_ref(size_t(C) * H);
  std::vector<float> s_ref(size_t(G) * M, 0.0f), s_c(size_t(G) * C);
  prep_ref::res_fold(nullptr, r_ref.data(), s_c.data(), C, H, 0, G);
  for (uint32_t g = 0; g < G; ++g)
    for (uint32_t m = 0; m < C; ++m) s_ref[size_t(g) * M + m] = s_c[size_t(g) * C + m];
  lr::norm_finish(s_ref.data(), r_ref.data(), w.data(), x_ref.data(), C, M);
  CHECK(dv.rd<uint16_t>(xn, size_t(C) * H) == x_ref);
  // the sandwich: the mixer's slice -> a, Σa²; kol_post_add -> resid, Σ resid²
  dv.go(kl::fold_variant(true), "pf_res_fold", G, C, 1,
        {PtrArg(dp.ptr()), PtrArg(a.ptr()), PtrArg(sa.ptr()), arg_val(M)});
  dv.go(kl::post_add_variant(), "kol_post_add", G, C, 1,
        {PtrArg(sa.ptr()), PtrArg(a.ptr()), PtrArg(dw2.ptr()), PtrArg(dr.ptr()), PtrArg(ss.ptr())});
  std::vector<uint16_t> a_ref(size_t(C) * H);
  for (size_t i = 0; i < a_ref.size(); ++i) a_ref[i] = rne(part[i]);
  std::vector<float> sa_ref(size_t(G) * M, 0.0f), so_ref(size_t(G) * M, 0.0f);
  {
    std::vector<uint16_t> t = a_ref;
    prep_ref::res_fold(nullptr, t.data(), s_c.data(), C, H, 0, G);
    for (uint32_t g = 0; g < G; ++g)
      for (uint32_t m = 0; m < C; ++m) sa_ref[size_t(g) * M + m] = s_c[size_t(g) * C + m];
  }
  lr::post_add(sa_ref.data(), a_ref.data(), w2.data(), r_ref.data(), so_ref.data(), C, M);
  CHECK(dv.rd<uint16_t>(a, size_t(C) * H) == a_ref);
  CHECK(dv.rd<uint16_t>(dr, size_t(C) * H) == r_ref);
  const std::vector<float> sod = dv.rd<float>(ss, size_t(G) * M);
  for (uint32_t g = 0; g < G; ++g)
    for (uint32_t m = 0; m < C; ++m) CHECK_EQ(sod[size_t(g) * M + m], so_ref[size_t(g) * M + m]);
  std::printf("1. norm + sandwich at hidden 2048, eps 1e-5, %u rows: x, a, resid and the chunk sums bit-exact\n", C);
}

// ---- 2. the short convolution --------------------------------------------------------------------
void conv(Dev& dv) {
  const uint32_t C = 300;
  const std::vector<float> part = rf32(size_t(C) * 3 * H, -2.f, 2.f, 20);
  std::vector<float> taps = rf32(size_t(H) * kl::kTaps, -0.6f, 0.6f, 21);
  for (float& t : taps) t = rf(t);
  l0::Mem dp = dv.up(part), dt = dv.up(tap_major(taps)), y = dv.zeros(size_t(C) * H * 2);
  std::vector<uint16_t> want(size_t(C) * H);
  lr::short_conv(part.data(), taps.data(), want.data(), C);
  l0::Mem dpb = dv.up(to_bf16(part));
  for (bool b16 : {false, true}) {   // over the fp32 sums, and over the W8A8 GEMM's bf16 store of them
    dv.imm.fill(y.ptr(), 0u, y.size());
    dv.go(kl::conv_variant(b16), "lfm3_short_conv", H / kl::kConvWg, C, 1,
          {PtrArg((b16 ? dpb : dp).ptr()), PtrArg(dt.ptr()), PtrArg(y.ptr()), arg_val(C)});
    CHECK(dv.rd<uint16_t>(y, size_t(C) * H) == want);
  }
  std::printf("2. short convolution over %u rows x %u channels (7 taps, rows 0..5 with fewer), over fp32 sums and "
              "their bf16 store: bit-exact\n", C, H);
}

// ---- 3. the attention prep -----------------------------------------------------------------------
void attn_prep(Dev& dv) {
  const uint32_t C = 37;
  const model::Lfm3Desc d;
  l0::Mem ctrl(dv.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  std::vector<float> qkn(2 * HD);
  for (uint32_t i = 0; i < 2 * HD; ++i) qkn[i] = rf(0.8f + float(i % 13) * 0.03f);
  l0::Mem dq = dv.up(qkn);
  uint32_t gate_off = 0;
  for (int sliding = 1; sliding >= 0; --sliding) {
    for (uint32_t pos : {0u, 4093u}) {   // the table at rows pos .. pos + C - 1
      const std::vector<float> rope = model::lfm3_rope_table(d, sliding, pos + C);
      l0::Mem drope = dv.up(rope);
      std::memset(ctrl.ptr(), 0, ctrl.size());
      ctrl.as<runtime::Control>()->pos = pos;
      ctrl.as<runtime::Control>()->n_active = C;
      const std::vector<float> part = rf32(size_t(C) * kl::kQkvLd, -1.f, 1.f, 30 + pos + sliding);
      l0::Mem dp = dv.up(part), aq = dv.zeros(size_t(C) * QN * 2), kc = dv.zeros(size_t(pos + C) * KVN * 2),
              vc = dv.zeros(size_t(pos + C) * KVN * 2), gt = dv.zeros(size_t(C) * QH * 4);
      dv.go(kl::attn_prep_variant(false), "kol_attn_prep", 1, C, 1,
            {PtrArg(ctrl.ptr()), PtrArg(dp.ptr()), PtrArg(dq.ptr()), PtrArg(drope.ptr()), PtrArg(aq.ptr()),
             PtrArg(kc.ptr()), PtrArg(vc.ptr()), PtrArg(gt.ptr())});
      const std::vector<uint16_t> q = dv.rd<uint16_t>(aq, size_t(C) * QN);
      const std::vector<float> gate = dv.rd<float>(gt, size_t(C) * QH);
      const std::vector<uint16_t> k = dv.rd<uint16_t>(kc, size_t(pos + C) * KVN),
                                  v = dv.rd<uint16_t>(vc, size_t(pos + C) * KVN);
      {   // over the W8A8 GEMM's bf16 store of the sums: every output the fp32 form's bytes
        l0::Mem dpb = dv.up(to_bf16(part)), aq2 = dv.zeros(aq.size()), kc2 = dv.zeros(kc.size()),
                vc2 = dv.zeros(vc.size()), gt2 = dv.zeros(gt.size());
        dv.go(kl::attn_prep_variant(true), "kol_attn_prep", 1, C, 1,
              {PtrArg(ctrl.ptr()), PtrArg(dpb.ptr()), PtrArg(dq.ptr()), PtrArg(drope.ptr()), PtrArg(aq2.ptr()),
               PtrArg(kc2.ptr()), PtrArg(vc2.ptr()), PtrArg(gt2.ptr())});
        CHECK(dv.rd<uint16_t>(aq2, size_t(C) * QN) == q);
        CHECK(dv.rd<float>(gt2, size_t(C) * QH) == gate);
        CHECK(dv.rd<uint16_t>(kc2, size_t(pos + C) * KVN) == k);
        CHECK(dv.rd<uint16_t>(vc2, size_t(pos + C) * KVN) == v);
      }
      for (uint32_t m = 0; m < C; ++m) {
        const lr::Prep want = lr::attn_prep(part.data(), m, qkn.data(), rope.data() + size_t(pos + m) * HD);
        CHECK(to_bf16(want.q) == std::vector<uint16_t>(q.begin() + size_t(m) * QN, q.begin() + size_t(m + 1) * QN));
        CHECK(std::equal(want.k.begin(), want.k.end(), k.begin() + size_t(pos + m) * KVN));
        CHECK(std::equal(want.v.begin(), want.v.end(), v.begin() + size_t(pos + m) * KVN));
        for (uint32_t h = 0; h < QH; ++h) {
          const float g = gate[size_t(m) * QH + h], w = want.gate[h];
          gate_off += g != w;
          CHECK(std::fabs(g - w) <= std::fabs(w) * 0x1p-7f);
        }
      }
    }
  }
  std::printf("3. attention prep, %u rows at positions 0 and 4093, full (zero-tail RoPE) and sliding tables: q, k, v "
              "bit-exact; gate %u of %u one bf16 ulp off the host's exp; over the sums' bf16 store: every output equal\n", C, gate_off, 4 * C * QH);
}

// ---- 4. the flash attention ----------------------------------------------------------------------
struct Layout {
  uint32_t C, S;
  std::vector<uint32_t> span;   // [C][2]
};
Layout layout(uint32_t C, uint32_t S, std::vector<uint32_t> ends) {
  Layout l{C, S, std::vector<uint32_t>(size_t(C) * 2, 0)};
  uint32_t first = S;
  for (uint32_t e : ends) {
    for (uint32_t r = first; r < e; ++r) {
      l.span[2 * r] = first;
      l.span[2 * r + 1] = e;
    }
    first = e;
  }
  for (uint32_t r = 0; r < S; ++r) l.span[2 * r + 1] = C;
  return l;
}

// A flash form of a layer kind: its binary and rows a sub-group.
struct Form {
  std::string variant;
  uint32_t rpw;
  const char* name;
};
std::vector<Form> forms(bool sliding) {
  if (sliding)
    return {{kl::flash_variant(true), kl::kRpw, "window 256, 8-row"},
            {kl::flash_window_variant(), kl::kSetRpw, "window 256, query in the lane"}};
  return {{kl::flash_variant(false), kl::kRpw, "set, 8-row"},
          {kl::flash_set_variant(false), kl::kSetRpw, "set, query in the lane"},
          {kl::flash_set_variant(true), kl::kSetRpw, "set, query in the lane, one bf16 P"}};
}
void run_flash(Dev& dv, const Form& f, uint32_t C, uint32_t S, l0::Mem& q, l0::Mem& k, l0::Mem& v, l0::Mem& o,
               l0::Mem& span, l0::Mem& gate) {
  dv.cx.launch(dv.kc(f.variant, "kol_pf_flash_attn"), (C + f.rpw - 1) / f.rpw, KVH, QH / KVH / kl::kHpw,
               {PtrArg(q.ptr()), PtrArg(k.ptr()), PtrArg(v.ptr()), PtrArg(o.ptr()), arg_val(0u), arg_val(C),
                arg_val(S), PtrArg(span.ptr()), PtrArg(gate.ptr())});
}

void flash(Dev& dv) {
  const uint32_t Cmax = 1000;
  std::vector<uint16_t> kf = rbf16(size_t(Cmax) * KVN, -1.f, 1.f, 50), vf = rbf16(size_t(Cmax) * KVN, -1.f, 1.f, 51);
  std::vector<float> q = rf32(size_t(Cmax) * QN, -1.f, 1.f, 52);
  for (float& v : q) v = rf(v);
  std::vector<float> gate = rf32(size_t(Cmax) * QH, 0.05f, 1.f, 53);
  for (float& v : gate) v = rf(v);
  l0::Mem dq = dv.up(to_bf16(q)), dg = dv.up(gate), out = dv.zeros(size_t(Cmax) * QN * 2),
          out2 = dv.zeros(size_t(Cmax) * QN * 2);
  double worst = 1.0, worst_old = 1.0;
  struct Case {
    bool sliding;
    Layout lay;
  };
  const Case cases[] = {{false, layout(1000, 600, {700, 850, 1000})}, {false, layout(613, 613, {})},
                        {false, layout(77, 40, {41, 60, 77})},       {true, layout(1000, 0, {})},
                        {true, layout(200, 0, {})}};
  for (const Case& c : cases) {
    const uint32_t C = c.lay.C;
    l0::Mem dk = dv.up(kf), dvv = dv.up(vf), dspan = dv.up(c.lay.span);
    std::vector<uint16_t> old;   // the 8-row walk
    for (const Form& f : forms(c.sliding)) {
      auto run = [&](l0::Mem& o, l0::Mem& K, l0::Mem& V) {
        run_flash(dv, f, C, c.lay.S, dq, K, V, o, dspan, dg);
        dv.cx.wait();
      };
      run(out, dk, dvv);
      const std::vector<uint16_t> o = dv.rd<uint16_t>(out, size_t(C) * QN);
      double cw = 1.0;
      for (uint32_t t = 0; t < C; t += (t < 16 || t + 16 > C) ? 1 : 7)
        for (uint32_t h = 0; h < QH; h += 5) {
          const std::vector<double> want = lr::attention(q.data(), kf.data(), vf.data(), C, t, h, c.sliding,
                                                         kl::kWindow, c.lay.S, c.lay.span.data(), gate[t * QH + h]);
          cw = std::min(cw, cosine16(want, o.data() + (size_t(t) * QH + h) * HD));
        }
      worst = std::min(worst, cw);
      run(out2, dk, dvv);
      CHECK(dv.rd<uint16_t>(out2, size_t(C) * QN) == o);   // replay
      if (!c.sliding && c.lay.S < C) {
        // the mask by its effect: question 3's K / V changed - question 1's rows bitwise, row 0 (state) moves
        const uint32_t a = c.lay.span[2 * (C - 1)], b = C;
        std::vector<uint16_t> k2 = kf, v2 = vf;
        for (size_t i = size_t(a) * KVN; i < size_t(b) * KVN; ++i) {
          k2[i] = rne(-f32(k2[i]));
          v2[i] = rne(f32(v2[i]) * 0.5f);
        }
        l0::Mem dk2 = dv.up(k2), dv2 = dv.up(v2);
        run(out2, dk2, dv2);
        const std::vector<uint16_t> o2 = dv.rd<uint16_t>(out2, size_t(C) * QN);
        const uint32_t q1a = c.lay.S, q1b = c.lay.span[2 * c.lay.S + 1];
        CHECK(std::equal(o2.begin() + size_t(q1a) * QN, o2.begin() + size_t(q1b) * QN, o.begin() + size_t(q1a) * QN));
        CHECK(!std::equal(o2.begin(), o2.begin() + QN, o.begin()));
      }
      // against the 8-row form: every row and head's cosine, and the elements that differ
      double co = 1.0;
      size_t moved = 0;
      if (old.empty()) {
        old = o;
      } else {
        for (uint32_t t = 0; t < C; ++t)
          for (uint32_t h = 0; h < QH; ++h) {
            const size_t at = (size_t(t) * QH + h) * HD;
            std::vector<double> ref(HD);
            for (uint32_t d = 0; d < HD; ++d) ref[d] = f32(old[at + d]);
            co = std::min(co, cosine16(ref, o.data() + at));
          }
        for (size_t i = 0; i < o.size(); ++i) moved += o[i] != old[i];
        worst_old = std::min(worst_old, co);
      }
      std::printf("   %s C %4u state %4u: worst cosine %.7f vs fp64", f.name, C, c.lay.S, cw);
      if (co < 1.0 || moved != 0)
        std::printf(", %.7f vs the 8-row form (%zu of %zu elements differ)", co, moved, o.size());
      std::printf("\n");
    }
  }
  CHECK(worst >= 0.99999);
  std::printf("4. flash attention at GQA 4 over the pass's rows: `set` (state + questions, state alone; the 8-row form "
              "and the query-in-the-lane forms) and the window of 256: worst %.7f vs fp64 (bar 0.99999), %.7f between "
              "the `set` forms; another question's keys leave a question's rows bitwise; replay bitwise\n",
              worst, worst_old);
}

// ---- 5. the slot head ----------------------------------------------------------------------------
void head(Dev& dv) {
  const uint32_t V = 4096, R = 5;   // a [V][2048] table as the tied embedding lies; 5 slot rows
  const std::vector<uint16_t> e = rbf16(size_t(V) * H, -0.05f, 0.05f, 60), x = rbf16(size_t(256) * H, -2.f, 2.f, 61);
  l0::Mem de = dv.up(e), dx = dv.up(x), lg = dv.zeros(size_t(256) * V * 4);
  const runtime::prefill::GemmBatch gb{R, H, V, 1, H, H, V, 0, 0, 0};
  runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, dx.as<uint16_t>(), de.as<uint16_t>(), lg.as<float>(), true);
  dv.cx.wait();
  const std::vector<float> got = dv.rd<float>(lg, size_t(R) * V);
  double worst = 1.0;
  for (uint32_t r = 0; r < R; ++r) {
    double ab = 0, aa = 0, bb = 0;
    for (uint32_t v = 0; v < V; ++v) {
      double want = 0;
      for (uint32_t k = 0; k < H; ++k) want += double(f32(x[size_t(r) * H + k])) * f32(e[size_t(v) * H + k]);
      const double g = got[size_t(r) * V + v];
      ab += want * g;
      aa += want * want;
      bb += g * g;
    }
    worst = std::min(worst, ab / std::sqrt(aa * bb));
  }
  CHECK(worst >= 0.99999);
  std::printf("5. slot head: pf_gemm_T1 of %u rows against a [%u][2048] table, worst row cosine %.8f vs fp64\n", R, V,
              worst);
}

// ---- 6. W8A8's norm + rotation + quantisation ---------------------------------------------------------------
// Both walks over C rows: the launches the pass made before (`fused` false) or the fused one, leaving the residual in
// resid and the int8 rows in xq / xs.
struct NormQuant {
  uint32_t C;
  std::vector<uint16_t> resid0;
  std::vector<float> part, w_post, w_next;
  l0::Mem dp, dpb, dwp, dwn, sgn, resid, ss, sa, a, x, xq, xs;
  NormQuant(Dev& dv, uint32_t rows)
      : C(rows),
        resid0(rbf16(size_t(rows) * H, -2.f, 2.f, 60)),
        part(rf32(size_t(rows) * H, -3.f, 3.f, 61)),
        w_post(H),
        w_next(H),
        dp(dv.up(part)),
        dpb(dv.zeros(size_t(rows) * H * 2)),
        dwp(dv.zeros(H * 4)),
        dwn(dv.zeros(H * 4)),
        sgn(dv.up(runtime::prefill::int8_signs(H))),
        resid(dv.up(resid0)),
        ss(dv.zeros(size_t(G) * M * 4)),
        sa(dv.zeros(size_t(G) * M * 4)),
        a(dv.zeros(size_t(rows) * H * 2)),
        x(dv.zeros(size_t(rows) * H * 2)),
        xq(dv.zeros(size_t(rows) * H)),
        xs(dv.zeros(size_t(rows) * 4)) {
    for (uint32_t k = 0; k < H; ++k) {
      w_post[k] = rf(0.2f + float(k % 13) * 0.05f);
      w_next[k] = rf(0.6f + float(k % 9) * 0.15f);
    }
    for (uint32_t k = 0; k < H / 3; ++k) part[k] *= 1e-3f;   // unequal chunks
    dv.imm.copy(dp.ptr(), part.data(), part.size() * 4);
    const std::vector<uint16_t> pb = to_bf16(part);
    dv.imm.copy(dpb.ptr(), pb.data(), pb.size() * 2);
    dv.imm.copy(dwp.ptr(), w_post.data(), H * 4);
    dv.imm.copy(dwn.ptr(), w_next.data(), H * 4);
  }
  void reset(Dev& dv) { dv.imm.copy(resid.ptr(), resid0.data(), resid0.size() * 2); }
  // form 0: layer 0's norm over the residual as it is; 1: the sandwich (the sub-block's partials folded in first) +
  // norm, both rotated and quantised; 2: the sandwich + norm into bf16 x; 3: 2 over the partials' bf16 store (the
  // fused sandwiches of 1 and 3 read it, the launches they replace the fp32 partials). had_sg: the fused launch with
  // that many sub-groups a 1024-block, 0 the launches it replaces
  void walk(Dev& dv, int form, unsigned had_sg) {
    auto go = [&](const std::string& v, const char* e, uint32_t gx, std::initializer_list<KernelArg> args) {
      dv.cx.launch(dv.kc(v, e), gx, C, 1, args);
    };
    if (had_sg != 0) {
      if (form == 0)
        go(kl::norm_quant_variant(false, had_sg), "pf_res_norm_quant", 1,
           {PtrArg(dp.ptr()), PtrArg(resid.ptr()), PtrArg(dwn.ptr()), PtrArg(sgn.ptr()), PtrArg(xq.ptr()),
            PtrArg(xs.ptr()), arg_val(M)});
      else if (form == 1)
        go(kl::norm_quant_variant(true, had_sg), "pf_sandwich_norm_quant", 1,
           {PtrArg(dpb.ptr()), PtrArg(resid.ptr()), PtrArg(dwp.ptr()), PtrArg(dwn.ptr()), PtrArg(sgn.ptr()),
            PtrArg(xq.ptr()), PtrArg(xs.ptr())});
      else
        go(kl::sandwich_variant(had_sg, form == 3), "pf_sandwich_norm", 1,
           {PtrArg((form == 3 ? dpb : dp).ptr()), PtrArg(resid.ptr()), PtrArg(dwp.ptr()), PtrArg(dwn.ptr()), PtrArg(x.ptr())});
      return;
    }
    if (form != 0) {
      go(kl::fold_variant(true), "pf_res_fold", G, {PtrArg(dp.ptr()), PtrArg(a.ptr()), PtrArg(sa.ptr()), arg_val(M)});
      go(kl::post_add_variant(), "kol_post_add", G,
         {PtrArg(sa.ptr()), PtrArg(a.ptr()), PtrArg(dwp.ptr()), PtrArg(resid.ptr()), PtrArg(ss.ptr())});
    } else {
      go(kl::fold_variant(false), "pf_res_fold", G,
         {PtrArg(dp.ptr()), PtrArg(resid.ptr()), PtrArg(ss.ptr()), arg_val(M)});
    }
    go(kl::norm_variant(), "kol_norm_finish", kl::kNormW,
       {PtrArg(ss.ptr()), PtrArg(resid.ptr()), PtrArg(dwn.ptr()), PtrArg(x.ptr())});
    if (form < 2)
      dv.cx.launch(dv.kc(kl::quant_variant(H), "pf_quant_had"), C, 1, 1,
                   {PtrArg(x.ptr()), PtrArg(sgn.ptr()), PtrArg(xq.ptr()), PtrArg(xs.ptr()), arg_val(H)});
  }
};
const char* const kNormForms[] = {"layer 0 norm", "sandwich + norm", "bf16 sandwich + norm",
                                  "bf16 sandwich + norm, bf16 in"};

void norm_quant(Dev& dv) {
  const uint32_t C = 37;
  NormQuant nq(dv, C);
  for (int form = 0; form < 4; ++form) {
    std::vector<uint16_t> r[3], x[3];
    std::vector<int8_t> q[3];
    std::vector<float> sc[3];
    for (unsigned f = 0; f < 3; ++f) {   // the launches, then the fused one at 1 and 4 sub-groups a block
      nq.reset(dv);
      dv.imm.fill(nq.x.ptr(), 0u, nq.x.size());
      dv.imm.fill(nq.xq.ptr(), 0u, nq.xq.size());
      dv.imm.fill(nq.xs.ptr(), 0u, nq.xs.size());
      nq.walk(dv, form, f == 0 ? 0 : f == 1 ? 1 : 4);
      dv.cx.wait();
      r[f] = dv.rd<uint16_t>(nq.resid, size_t(C) * H);
      x[f] = dv.rd<uint16_t>(nq.x, size_t(C) * H);
      q[f] = dv.rd<int8_t>(nq.xq, size_t(C) * H);
      sc[f] = dv.rd<float>(nq.xs, C);
    }
    for (unsigned f = 1; f < 3; ++f) {
      CHECK(r[0] == r[f]);
      if (form >= 2) {
        CHECK(x[0] == x[f]);
        continue;
      }
      CHECK(q[0] == q[f]);
      for (uint32_t m = 0; m < C; ++m) CHECK_EQ(sc[0][m], sc[f][m]);
    }
    CHECK(form >= 2 || sc[0][0] > 0.f);
  }
  std::printf("6. W8A8 norm + rotation + quantisation, %u rows: layer 0's norm and the sandwich + norm fused (1 and 4 "
              "sub-groups a 1024-block), residual, int8 rows and scales bit-exact; the bf16 sandwich + norm fused "
              "(over fp32 partials and over their bf16 store), residual and x bit-exact\n", C);
}

// ---- 7. W8A8's conv ending in out_proj's quantiser ----------------------------------------------------------
// The short convolution into out_proj's operand: over C rows of in_proj's bf16 store, the conv + pf_quant_had
// (had_sg 0) or the fused launch at had_sg sub-groups a 1024-block, into xq / xs.
struct ConvQuant {
  uint32_t C;
  l0::Mem part, taps, sgn, y, xq, xs;
  ConvQuant(Dev& dv, uint32_t rows)
      : C(rows),
        part(dv.up(rbf16(size_t(rows) * 3 * H, -2.f, 2.f, 80))),
        taps(dv.zeros(size_t(H) * kl::kTaps * 4)),
        sgn(dv.up(runtime::prefill::int8_signs(H))),
        y(dv.zeros(size_t(rows) * H * 2)),
        xq(dv.zeros(size_t(rows) * H)),
        xs(dv.zeros(size_t(rows) * 4)) {
    std::vector<float> t = rf32(size_t(H) * kl::kTaps, -0.6f, 0.6f, 81);
    for (float& e : t) e = rf(e);
    dv.imm.copy(taps.ptr(), t.data(), t.size() * 4);
  }
  void walk(Dev& dv, unsigned had_sg) {
    if (had_sg != 0) {
      dv.cx.launch(dv.kc(kl::conv_quant_variant(had_sg), "lfm3_short_conv_quant"), 1, C, 1,
                   {PtrArg(part.ptr()), PtrArg(taps.ptr()), PtrArg(sgn.ptr()), PtrArg(xq.ptr()), PtrArg(xs.ptr())});
      return;
    }
    dv.cx.launch(dv.kc(kl::conv_variant(true), "lfm3_short_conv"), H / kl::kConvWg, C, 1,
                 {PtrArg(part.ptr()), PtrArg(taps.ptr()), PtrArg(y.ptr()), arg_val(C)});
    dv.cx.launch(dv.kc(kl::quant_variant(H), "pf_quant_had"), C, 1, 1,
                 {PtrArg(y.ptr()), PtrArg(sgn.ptr()), PtrArg(xq.ptr()), PtrArg(xs.ptr()), arg_val(H)});
  }
};
const unsigned kConvHs[] = {1, 4};

void quant_fold(Dev& dv) {
  const uint32_t C = 300;
  ConvQuant cq(dv, C);
  cq.walk(dv, 0);
  dv.cx.wait();
  const std::vector<int8_t> q0 = dv.rd<int8_t>(cq.xq, size_t(C) * H);
  const std::vector<float> s0 = dv.rd<float>(cq.xs, C);
  CHECK(s0[C - 1] > 0.f);
  for (unsigned hs : kConvHs) {
    dv.imm.fill(cq.xq.ptr(), 0u, cq.xq.size());
    dv.imm.fill(cq.xs.ptr(), 0u, cq.xs.size());
    cq.walk(dv, hs);
    dv.cx.wait();
    CHECK(dv.rd<int8_t>(cq.xq, size_t(C) * H) == q0);
    const std::vector<float> s1 = dv.rd<float>(cq.xs, C);
    for (uint32_t m = 0; m < C; ++m) CHECK_EQ(s0[m], s1[m]);
  }
  std::printf("7. W8A8 conv + rotation + quantisation over 300 rows, fused at 1 and 4 sub-groups a block: int8 rows "
              "and scales bit-exact\n");
}

// --bench-quant-fold: 7's launches against the fused one, the median of five rounds of N walks, interleaved after a
// warm-up.
int bench_quant_fold(Dev& dv) {
  const uint32_t N = 20, ROUNDS = 5;
  auto median = [&](std::vector<std::function<void()>> fs) {
    auto timed = [&](const std::function<void()>& f) {
      const auto t0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < N; ++i) f();
      dv.cx.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    };
    for (int w = 0; w < 3; ++w)
      for (auto& f : fs) timed(f);
    std::vector<std::vector<double>> t(fs.size());
    for (uint32_t r = 0; r < ROUNDS; ++r)
      for (size_t i = 0; i < fs.size(); ++i) t[i].push_back(timed(fs[i]));
    std::vector<double> med;
    for (auto& v : t) {
      std::sort(v.begin(), v.end());
      med.push_back(v[ROUNDS / 2]);
    }
    return med;
  };
  std::printf("| rows | producer | launches us | fused us |\n|---|---|---|---|\n");
  for (uint32_t C : {200u, 1024u, 4096u, 16384u}) {
    ConvQuant cq(dv, C);
    std::vector<std::function<void()>> fs = {[&] { cq.walk(dv, 0); }};
    for (unsigned hs : kConvHs) fs.push_back([&, hs] { cq.walk(dv, hs); });
    const std::vector<double> m = median(fs);
    std::printf("| %u | conv | %.1f | %.1f / %.1f (1 / 4 sub-groups a block) |\n", C, m[0], m[1], m[2]);
  }
  return 0;
}

int bench_norm_quant(Dev& dv) {
  const uint32_t N = 20, ROUNDS = 5;
  std::printf("| rows | form | launches us | fused us: 1 / 4 sub-groups a block |\n|---|---|---|---|\n");
  for (uint32_t C : {200u, 1024u, 4096u, 16384u}) {
    NormQuant nq(dv, C);
    for (int form = 0; form < 4; ++form) {
      auto timed = [&](unsigned f) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < N; ++i) nq.walk(dv, form, f == 0 ? 0 : f == 1 ? 1 : 4);
        dv.cx.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
      };
      for (int w = 0; w < 3; ++w)
        for (unsigned f = 0; f < 3; ++f) timed(f);
      std::vector<double> t[3];
      for (uint32_t i = 0; i < ROUNDS; ++i)
        for (unsigned f = 0; f < 3; ++f) t[f].push_back(timed(f));
      for (auto& v : t) std::sort(v.begin(), v.end());
      std::printf("| %u | %s | %.1f |", C, kNormForms[form], t[0][ROUNDS / 2]);
      for (unsigned f = 1; f < 3; ++f) std::printf(" %.1f", t[f][ROUNDS / 2]);
      std::printf(" |\n");
    }
  }
  return 0;
}

// --bench-flash: the `set` forms over d1's bench layout (1 and 16 questions of up to 32 tokens after the state) at
// 1k / 4k / 16k rows, interleaved after a warm-up, the median of five rounds of ten launches; TFLOP/s on the full
// square (S and P V: 8192 C^2 FLOP a layer, the budget's floor) against bf16 DPAS's 183.5.
int bench_flash(Dev& dv) {
  const uint32_t N = 10, ROUNDS = 5;
  const std::vector<Form> fs = forms(false);
  std::printf("| rows | questions | form | us a layer | TFLOP/s | %% of bf16 DPAS | vs the 8-row form |\n"
              "|---|---|---|---|---|---|---|\n");
  for (uint32_t C : {1024u, 4096u, 16384u}) {
    l0::Mem dq = dv.up(rbf16(size_t(C) * QN, -1.f, 1.f, 70)), dk = dv.up(rbf16(size_t(C) * KVN, -1.f, 1.f, 71)),
            dvv = dv.up(rbf16(size_t(C) * KVN, -1.f, 1.f, 72)), dg = dv.up(rf32(size_t(C) * QH, 0.05f, 1.f, 73)),
            out = dv.zeros(size_t(C) * QN * 2);
    for (uint32_t questions : {1u, 16u}) {
      const uint32_t qn = std::max(1u, std::min(32u, C / (2 * questions))), S = C - qn * questions;
      std::vector<uint32_t> ends;
      for (uint32_t i = 1; i <= questions; ++i) ends.push_back(S + qn * i);
      const Layout lay = layout(C, S, ends);
      l0::Mem dspan = dv.up(lay.span);
      auto timed = [&](const Form& f) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < N; ++i) run_flash(dv, f, C, S, dq, dk, dvv, out, dspan, dg);
        dv.cx.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
      };
      for (int w = 0; w < 3; ++w)
        for (const Form& f : fs) timed(f);
      std::vector<std::vector<double>> t(fs.size());
      for (uint32_t r = 0; r < ROUNDS; ++r)
        for (size_t i = 0; i < fs.size(); ++i) t[i].push_back(timed(fs[i]));
      std::vector<double> med;
      for (std::vector<double>& v : t) {
        std::sort(v.begin(), v.end());
        med.push_back(v[ROUNDS / 2]);
      }
      const double flop = 8192.0 * C * C;
      for (size_t i = 0; i < fs.size(); ++i) {
        const double tf = flop / med[i] * 1e-6;
        std::printf("| %u | %u | %s | %.1f | %.1f | %.0f %% | %+.1f %% |\n", C, questions, fs[i].name, med[i], tf,
                    tf / 183.5 * 100, (med[0] / med[i] - 1) * 100);
      }
    }
    // the sliding forms: TFLOP/s on the window's useful pairs (each row against its min(row + 1, 256) keys)
    const std::vector<Form> ws = forms(true);
    const Layout lay = layout(C, 0, {});
    l0::Mem dspan = dv.up(lay.span);
    std::vector<std::vector<double>> t(ws.size());
    auto timed = [&](const Form& f) {
      const auto t0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < N; ++i) run_flash(dv, f, C, 0, dq, dk, dvv, out, dspan, dg);
      dv.cx.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    };
    for (int w = 0; w < 3; ++w)
      for (const Form& f : ws) timed(f);
    for (uint32_t r = 0; r < ROUNDS; ++r)
      for (size_t i = 0; i < ws.size(); ++i) t[i].push_back(timed(ws[i]));
    double pairs = 0;
    for (uint32_t r = 0; r < C; ++r) pairs += std::min(r + 1, kl::kWindow);
    for (size_t i = 0; i < ws.size(); ++i) {
      std::sort(t[i].begin(), t[i].end());
      const double tf = 4.0 * QN * pairs / t[i][ROUNDS / 2] * 1e-6;
      std::printf("| %u | - | %s | %.1f | %.1f | %.0f %% | %+.1f %% |\n", C, ws[i].name, t[i][ROUNDS / 2], tf,
                  tf / 183.5 * 100, (t[0][ROUNDS / 2] / t[i][ROUNDS / 2] - 1) * 100);
    }
  }
  return 0;
}

// --bench-prep: the attention prep over the W8A8 GEMM's bf16 store, the median of five rounds of twenty launches after
// a warm-up, against its bytes (q||k||v||gate in at its pitch; q, k, v and the gates out) at 600 GB/s.
int bench_prep(Dev& dv) {
  const uint32_t N = 20, ROUNDS = 5;
  const model::Lfm3Desc d;
  l0::Mem dq = dv.up(std::vector<float>(2 * HD, 1.0f));
  l0::Mem ctrl(dv.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  std::printf("| rows | us a layer | byte floor us | %% of floor |\n|---|---|---|---|\n");
  for (uint32_t C : {200u, 1024u, 4096u, 16384u}) {
    std::memset(ctrl.ptr(), 0, ctrl.size());
    ctrl.as<runtime::Control>()->n_active = C;
    l0::Mem drope = dv.up(model::lfm3_rope_table(d, true, C)), dp = dv.up(rbf16(size_t(C) * kl::kQkvLd, -1.f, 1.f, 90)),
            aq = dv.zeros(size_t(C) * QN * 2), kc = dv.zeros(size_t(C) * KVN * 2), vc = dv.zeros(size_t(C) * KVN * 2),
            gt = dv.zeros(size_t(C) * QH * 4);
    auto timed = [&] {
      const auto t0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < N; ++i)
        dv.cx.launch(dv.kc(kl::attn_prep_variant(true), "kol_attn_prep"), 1, C, 1,
                     {PtrArg(ctrl.ptr()), PtrArg(dp.ptr()), PtrArg(dq.ptr()), PtrArg(drope.ptr()), PtrArg(aq.ptr()),
                      PtrArg(kc.ptr()), PtrArg(vc.ptr()), PtrArg(gt.ptr())});
      dv.cx.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    };
    for (int w = 0; w < 3; ++w) timed();
    std::vector<double> t;
    for (uint32_t r = 0; r < ROUNDS; ++r) t.push_back(timed());
    std::sort(t.begin(), t.end());
    const double fl = double(C) * (kl::kQkvLd * 2 + QN * 2 + 2 * KVN * 2 + QH * 4) / 600e3;
    std::printf("| %u | %.1f | %.1f | %.0f %% |\n", C, t[ROUNDS / 2], fl, fl / t[ROUNDS / 2] * 100);
  }
  return 0;
}

// --bench-linears: each bf16 layer linear of the pass (K -> its ld, gate||up with the SiLU epilogue) at C rows as
// pf_gemm_small (pf_small_tile's tile) and as pf_gemm (small_max 0), the median of five rounds of twenty launches
// after a warm-up, interleaved. The two forms are bitwise the same (pf_gemm_test), so the faster one is the pick.
int bench_linears(Dev& dv) {
  const uint32_t N = 20, ROUNDS = 5;
  struct Shape {
    const char* name;
    uint32_t K, ld;
    bool silu;
  };
  const Shape shapes[] = {{"conv in_proj", H, 6144, false},     {"q||k||v||gate", H, kl::kQkvLd, false},
                          {"out_proj / o_proj", H, H, false},   {"gate||up", H, 15360, true},
                          {"down", 7680, H, false}};
  std::printf("| rows | linear | pf_gemm_small us | pf_gemm us | pf_gemm / small |\n|---|---|---|---|---|\n");
  for (uint32_t C : {64u, 128u, 200u, 256u, 384u, 512u, 768u, 1024u}) {
    const uint32_t Cp = runtime::prefill::pad256(C);
    for (const Shape& sh : shapes) {
      l0::Mem a = dv.up(rbf16(size_t(Cp) * sh.K, -1.f, 1.f, 80)), w = dv.up(rbf16(size_t(sh.K) * sh.ld, -.05f, .05f, 81)),
              out = dv.zeros(size_t(Cp) * sh.ld * 4);
      const runtime::prefill::GemmBatch gb{C, sh.K, sh.ld, 1, sh.K, sh.ld, sh.silu ? 0 : sh.ld, 0, 0, 0};
      auto timed = [&](uint32_t small_max) {
        const auto t0 = std::chrono::steady_clock::now();
        for (uint32_t i = 0; i < N; ++i) {
          if (sh.silu)
            runtime::prefill::gemm_l0_silu(dv.cx, dv.kc, gb, a.as<uint16_t>(), w.as<uint16_t>(), out.as<uint16_t>(),
                                           sh.ld / 2, false, small_max);
          else
            runtime::prefill::gemm_l0(dv.cx, dv.kc, gb, a.as<uint16_t>(), w.as<uint16_t>(), out.as<float>(), false,
                                      false, false, small_max);
        }
        dv.cx.wait();
        return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
      };
      for (int r = 0; r < 3; ++r) {
        timed(runtime::prefill::kPfSmallMaxRows);
        timed(0);
      }
      std::vector<double> ts, tg;
      for (uint32_t r = 0; r < ROUNDS; ++r) {
        ts.push_back(timed(runtime::prefill::kPfSmallMaxRows));
        tg.push_back(timed(0));
      }
      std::sort(ts.begin(), ts.end());
      std::sort(tg.begin(), tg.end());
      std::printf("| %u | %s | %.1f | %.1f | %.2f |\n", C, sh.name, ts[ROUNDS / 2], tg[ROUNDS / 2],
                  tg[ROUNDS / 2] / ts[ROUNDS / 2]);
    }
  }
  return 0;
}

// ---- 8-11. d1-Omni-2B's audio encoder and downsampler ---------------------------------------------
namespace ka = kl::audio;
namespace la = lr::audio;
static_assert(ka::kHidden == la::kHidden && ka::kHd == la::kHd && ka::kQHeads == la::kQHeads &&
                  ka::kKvHeads == la::kKvHeads && ka::kQkvN == la::kQkvN && ka::kTaps == la::kTaps &&
                  ka::kWindow == la::kWindow,
              "kernels::lfm3::audio and lfm3_ref::audio disagree");
constexpr uint32_t AQN = ka::kQHeads * ka::kHd, AKVN = ka::kKvHeads * ka::kHd;

// The SiLU table the card writes (pf_silu_table): entry h = rne(h / (1 + exp(-h))) by the card's `exp`.
std::vector<uint16_t> silu_table(Dev& dv) {
  const uint16_t* t = dv.kc.silu_table(dv.cx);
  dv.cx.wait();
  std::vector<uint16_t> sig(65536);
  dv.imm.copy(sig.data(), t, sig.size() * 2);
  uint32_t off = 0;
  for (uint32_t h = 0; h < 65536; ++h) {
    const float x = f32(uint16_t(h));
    if (!std::isfinite(x)) continue;
    const uint16_t want = rne(x / (1.0f + std::exp(-x)));
    off += sig[h] != want;
    CHECK(ulps16(sig[h], want) <= 1);
  }
  std::printf("   the card's SiLU table: %u of 65536 entries one bf16 ulp off the host's exp\n", off);
  return sig;
}

// lfm3_audio_conv of `rows` output rows from the clip's row t0, `in` holding the clip's input rows from in0
std::vector<uint16_t> run_audio_conv(Dev& dv, bool dw, const std::vector<uint16_t>& in, l0::Mem& taps, l0::Mem& bias,
                                     uint32_t rows, uint32_t t0, uint32_t in0, uint32_t T, uint32_t F) {
  const size_t n = size_t(rows) * (F / 2) * ka::kConvCh;
  l0::Mem di = dv.up(in), out = dv.zeros(n * 2);
  dv.go(ka::conv_variant(dw), "lfm3_audio_conv", F / 2, rows, 1,
        {PtrArg(di.ptr()), PtrArg(taps.ptr()), PtrArg(bias.ptr()), PtrArg(out.ptr()), arg_val(t0), arg_val(in0),
         arg_val(T), arg_val(F)});
  return dv.rd<uint16_t>(out, n);
}

void audio_conv(Dev& dv, const std::vector<uint16_t>& silu) {
  const uint32_t CH = ka::kConvCh;
  std::vector<float> taps = rf32(size_t(9) * CH, -0.6f, 0.6f, 100), bias = rf32(CH, -0.5f, 0.5f, 101);
  for (float& t : taps) t = rf(t);
  for (float& b : bias) b = rf(b);
  l0::Mem dt = dv.up(taps), db = dv.up(bias);
  struct Form {
    bool dw;
    uint32_t F;
  };
  for (const Form f : {Form{false, ka::kMel}, Form{true, ka::kMel / 2}, Form{true, ka::kMel / 4}})
    for (uint32_t T : {1u, 7u, 8u, 999u, 2100u}) {
      const uint32_t in_ch = f.dw ? CH : 1, To = (T + 1) / 2;
      const size_t in_row = size_t(f.F) * in_ch, out_row = size_t(f.F / 2) * CH;
      const std::vector<uint16_t> in = rbf16(T * in_row, -2.f, 2.f, 110 + T + f.F);
      std::vector<uint16_t> want(To * out_row);
      la::conv(in.data(), taps.data(), bias.data(), want.data(), To, 0, 0, T, f.F, in_ch, CH,
               f.dw ? nullptr : silu.data());
      CHECK(run_audio_conv(dv, f.dw, in, dt, db, To, 0, 0, T, f.F) == want);
      if (T != 2100) continue;
      // two chunks at output row 512: the first given input rows 0 .. 1023 alone, the second from its halo row 1023
      const uint32_t cut = 512, halo = 2 * cut - 1;
      const std::vector<uint16_t> a(in.begin(), in.begin() + size_t(halo + 1) * in_row),
          b(in.begin() + size_t(halo) * in_row, in.end());
      CHECK(std::equal(want.begin(), want.begin() + size_t(cut) * out_row,
                       run_audio_conv(dv, f.dw, a, dt, db, cut, 0, 0, T, f.F).begin()));
      CHECK(std::equal(want.begin() + size_t(cut) * out_row, want.end(),
                       run_audio_conv(dv, f.dw, b, dt, db, To - cut, cut, halo, T, f.F).begin()));
    }
  std::printf("8. audio convolutions 3x3 stride 2, %u channels: conv_in (128 mel bins, SiLU) and depthwise (64 and 32 "
              "bins) at 1, 7, 8, 999 and 2100 input rows bit-exact; 2100 rows in two chunks: the whole run's bytes\n",
              CH);
}

void audio_epi_conv(Dev& dv, const std::vector<uint16_t>& silu) {
  {
    const uint32_t R = 37, N = ka::kConvCh, LDC = 512, LDY = 256;
    const std::vector<float> c = rf32(size_t(R) * LDC, -4.f, 4.f, 120);
    const std::vector<uint16_t> bias = rbf16(N, -1.f, 1.f, 121);
    l0::Mem dc = dv.up(c), db = dv.up(bias), y = dv.zeros(size_t(R) * LDY * 2);
    dv.go(kernels::vision::epi_variant(kernels::vision::Epi::BiasSilu), "vis_epi", R, 1, 1,
          {PtrArg(dc.ptr()), arg_val(LDC), PtrArg(db.ptr()), PtrArg(y.ptr()), arg_val(LDY), arg_val(N)});
    std::vector<uint16_t> want(size_t(R) * LDY, 0);
    la::epi_bias_silu(c.data(), LDC, bias.data(), want.data(), LDY, N, R, silu.data());
    CHECK(dv.rd<uint16_t>(y, size_t(R) * LDY) == want);
  }
  const uint32_t C = 300, K = ka::kHidden, T = ka::kTaps;
  const std::vector<float> part = rf32(size_t(C) * 3 * K, -2.f, 2.f, 122);
  std::vector<float> taps = rf32(size_t(K) * T, -0.6f, 0.6f, 123), tm(size_t(K) * T);
  for (float& t : taps) t = rf(t);
  for (uint32_t c = 0; c < K; ++c)
    for (uint32_t k = 0; k < T; ++k) tm[size_t(k) * K + c] = taps[size_t(c) * T + k];
  l0::Mem dp = dv.up(part), dt = dv.up(tm), y = dv.zeros(size_t(C) * K * 2);
  dv.go(ka::short_conv_variant(), "lfm3_short_conv", K / kl::kConvWg, C, 1,
        {PtrArg(dp.ptr()), PtrArg(dt.ptr()), PtrArg(y.ptr()), arg_val(C)});
  std::vector<uint16_t> want(size_t(C) * K);
  lr::short_conv(part.data(), taps.data(), want.data(), C, K, T);
  CHECK(dv.rd<uint16_t>(y, size_t(C) * K) == want);
  std::printf("9. vis_epi bias + SiLU over 37 rows x 256 columns; short convolution at %u channels, %u taps over %u "
              "rows: bit-exact\n", K, T, C);
}

// The encoder's RoPE table, [rows][2][48]: the whole head of 96 at theta 1e6, cos / sin rounded to bf16.
std::vector<float> audio_rope(uint32_t rows) {
  model::Lfm3Desc d;
  d.head_dim = ka::kHd;
  d.sliding_theta = 1e6;
  return model::lfm3_rope_table(d, true, rows);
}

void audio_attn_prep(Dev& dv) {
  const uint32_t HDA = ka::kHd;
  l0::Mem ctrl(dv.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  std::vector<float> qkn(2 * HDA);
  for (uint32_t i = 0; i < 2 * HDA; ++i) qkn[i] = rf(0.8f + float(i % 13) * 0.03f);
  l0::Mem dq = dv.up(qkn);
  for (uint32_t C : {1u, 125u, 7500u}) {
    const std::vector<float> rope = audio_rope(C);
    std::memset(ctrl.ptr(), 0, ctrl.size());
    ctrl.as<runtime::Control>()->n_active = C;
    const std::vector<float> part = rf32(size_t(C) * ka::kQkvN, -1.f, 1.f, 130 + C);
    l0::Mem dp = dv.up(part), drope = dv.up(rope), aq = dv.zeros(size_t(C) * AQN * 2),
            kc = dv.zeros(size_t(C) * AKVN * 2), vc = dv.zeros(size_t(C) * AKVN * 2);
    dv.go(ka::attn_prep_variant(), "kol_attn_prep", 1, C, 1,
          {PtrArg(ctrl.ptr()), PtrArg(dp.ptr()), PtrArg(dq.ptr()), PtrArg(drope.ptr()), PtrArg(aq.ptr()),
           PtrArg(kc.ptr()), PtrArg(vc.ptr())});
    const std::vector<uint16_t> q = dv.rd<uint16_t>(aq, size_t(C) * AQN), k = dv.rd<uint16_t>(kc, size_t(C) * AKVN),
                                v = dv.rd<uint16_t>(vc, size_t(C) * AKVN);
    for (uint32_t m = 0; m < C; ++m) {
      const la::Prep want = la::attn_prep(part.data(), m, qkn.data(), rope.data() + size_t(m) * HDA);
      CHECK(std::equal(want.q.begin(), want.q.end(), q.begin() + size_t(m) * AQN));
      CHECK(std::equal(want.k.begin(), want.k.end(), k.begin() + size_t(m) * AKVN));
      CHECK(std::equal(want.v.begin(), want.v.end(), v.begin() + size_t(m) * AKVN));
    }
  }
  std::printf("10. attention prep at head %u (8 / 4 heads, RoPE over the whole head with three roundings, no gate) "
              "over 1, 125 and 7500 rows: q, k, v bit-exact\n", HDA);
}

// The window flash over the first C rows of q / k / v
std::vector<uint16_t> run_audio_flash(Dev& dv, uint32_t C, const std::vector<uint16_t>& q,
                                      const std::vector<uint16_t>& k, const std::vector<uint16_t>& v) {
  auto first = [&](const std::vector<uint16_t>& x, size_t row) {
    return std::vector<uint16_t>(x.begin(), x.begin() + size_t(C) * row);
  };
  l0::Mem dq = dv.up(first(q, AQN)), dk = dv.up(first(k, AKVN)), dvv = dv.up(first(v, AKVN)),
          out = dv.zeros(size_t(C) * AQN * 2);
  dv.go(ka::flash_variant(), "kol_pf_flash_attn", (C + ka::kRpw - 1) / ka::kRpw, ka::kKvHeads,
        ka::kQHeads / ka::kKvHeads / ka::kHpw,
        {PtrArg(dq.ptr()), PtrArg(dk.ptr()), PtrArg(dvv.ptr()), PtrArg(out.ptr()), arg_val(0u), arg_val(C)});
  return dv.rd<uint16_t>(out, size_t(C) * AQN);
}

void audio_flash(Dev& dv) {
  const uint32_t Cmax = 7500, W = ka::kWindow, HDA = ka::kHd, QHA = ka::kQHeads;
  const std::vector<uint16_t> kf = rbf16(size_t(Cmax) * AKVN, -1.f, 1.f, 140),
                              vf = rbf16(size_t(Cmax) * AKVN, -1.f, 1.f, 141);
  std::vector<float> q = rf32(size_t(Cmax) * AQN, -1.f, 1.f, 142);
  for (float& x : q) x = rf(x);
  const std::vector<uint16_t> qb = to_bf16(q);
  const std::vector<uint16_t> full = run_audio_flash(dv, Cmax, qb, kf, vf);
  CHECK(run_audio_flash(dv, Cmax, qb, kf, vf) == full);   // replay
  double worst = 1.0;
  for (uint32_t C : {1u, 31u, 32u, 33u, 125u, Cmax}) {
    const std::vector<uint16_t> o = C == Cmax ? full : run_audio_flash(dv, C, qb, kf, vf);
    CHECK(std::equal(o.begin(), o.end(), full.begin()));   // a clip's first rows whatever its length
    for (uint32_t t = 0; t < C; t += (t < 2 * W || t + 2 * W > C) ? 1 : 61)
      for (uint32_t h = 0; h < QHA; ++h) {
        const std::vector<double> want =
            lr::attention(q.data(), kf.data(), vf.data(), C, t, h, true, W, 0, nullptr, 1.0f, QHA, ka::kKvHeads, HDA);
        worst = std::min(worst, cosine16(want, o.data() + (size_t(t) * QHA + h) * HDA));
      }
  }
  CHECK(worst >= 0.99999);
  // the window by its effect: key 1000 changed - rows 1000 .. 1031 move, every other row bitwise
  const uint32_t k0 = 1000;
  std::vector<uint16_t> k2 = kf, v2 = vf;
  for (size_t i = size_t(k0) * AKVN; i < size_t(k0 + 1) * AKVN; ++i) {
    k2[i] = rne(-f32(k2[i]));
    v2[i] = rne(f32(v2[i]) * 0.5f);
  }
  const std::vector<uint16_t> o2 = run_audio_flash(dv, Cmax, qb, k2, v2);
  CHECK(std::equal(o2.begin(), o2.begin() + size_t(k0) * AQN, full.begin()));
  CHECK(std::equal(o2.begin() + size_t(k0 + W) * AQN, o2.end(), full.begin() + size_t(k0 + W) * AQN));
  for (uint32_t t = k0; t < k0 + W; ++t)
    CHECK(!std::equal(o2.begin() + size_t(t) * AQN, o2.begin() + size_t(t + 1) * AQN, full.begin() + size_t(t) * AQN));
  std::printf("11. window flash at head %u, window %u, causal, no gate over 1, 31, 32, 33, 125 and 7500 rows: worst "
              "%.7f vs fp64 (bar 0.99999); a clip's first rows bitwise whatever its length; replay bitwise; a changed "
              "key moves the %u rows that see it and no other\n", HDA, W, worst, W);
}

// --bench-audio: each audio kernel, the median of five rounds of twenty launches after a warm-up.
int bench_audio(Dev& dv) {
  const uint32_t N = 20, ROUNDS = 5, CH = ka::kConvCh, K = ka::kHidden;
  auto timed = [&](const std::function<void()>& launch) {
    auto once = [&] {
      const auto t0 = std::chrono::steady_clock::now();
      for (uint32_t i = 0; i < N; ++i) launch();
      dv.cx.wait();
      return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - t0).count() / N;
    };
    for (int w = 0; w < 3; ++w) once();
    std::vector<double> t;
    for (uint32_t r = 0; r < ROUNDS; ++r) t.push_back(once());
    std::sort(t.begin(), t.end());
    return t[ROUNDS / 2];
  };
  std::printf("| kernel | rows | us a launch |\n|---|---|---|\n");
  {   // one downsampler chunk: 2,048 frames -> 1,024 -> 512 -> 256 rows
    l0::Mem dt = dv.up(rf32(size_t(9) * CH, -0.6f, 0.6f, 150)), db = dv.up(rf32(CH, -0.5f, 0.5f, 151)),
            y = dv.zeros(size_t(512) * 32 * CH * 2);
    uint32_t T = 2048, F = ka::kMel;
    std::vector<l0::Mem> maps;   // the features, then each convolution's map
    maps.push_back(dv.up(rbf16(size_t(T) * F, -2.f, 2.f, 152)));
    for (int stage = 0; stage < 3; ++stage) {
      maps.push_back(dv.zeros(size_t(T / 2) * (F / 2) * CH * 2));
      const double us = timed([&] {
        dv.cx.launch(dv.kc(ka::conv_variant(stage != 0), "lfm3_audio_conv"), F / 2, T / 2, 1,
                     {PtrArg(maps[stage].ptr()), PtrArg(dt.ptr()), PtrArg(db.ptr()), PtrArg(maps[stage + 1].ptr()),
                      arg_val(0u), arg_val(0u), arg_val(T), arg_val(F)});
      });
      std::printf("| %s | %u x %u | %.1f |\n", stage == 0 ? "conv_in" : stage == 1 ? "conv_mid" : "conv_end", T / 2,
                  F / 2, us);
      T /= 2;
      F /= 2;
    }
    l0::Mem c = dv.up(rf32(size_t(512) * 32 * CH, -4.f, 4.f, 153)), bb = dv.up(rbf16(CH, -1.f, 1.f, 154));
    for (uint32_t rows : {512u * 32u, 256u * 16u})   // lin_mid, lin_end
      std::printf("| vis_epi bias + SiLU | %u | %.1f |\n", rows, timed([&] {
        dv.cx.launch(dv.kc(kernels::vision::epi_variant(kernels::vision::Epi::BiasSilu), "vis_epi"), rows, 1, 1,
                     {PtrArg(c.ptr()), arg_val(CH), PtrArg(bb.ptr()), PtrArg(y.ptr()), arg_val(CH), arg_val(CH)});
      }));
  }
  l0::Mem ctrl(dv.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  l0::Mem dqn = dv.up(std::vector<float>(2 * ka::kHd, 1.0f)),
          dtap = dv.up(rf32(size_t(ka::kTaps) * K, -0.6f, 0.6f, 155));
  for (uint32_t C : {125u, 750u, 7500u}) {
    std::memset(ctrl.ptr(), 0, ctrl.size());
    ctrl.as<runtime::Control>()->n_active = C;
    l0::Mem part = dv.up(rf32(size_t(C) * 3 * K, -1.f, 1.f, 156)), y = dv.zeros(size_t(C) * K * 2),
            drope = dv.up(audio_rope(C)), aq = dv.zeros(size_t(C) * AQN * 2), kc = dv.zeros(size_t(C) * AKVN * 2),
            vc = dv.zeros(size_t(C) * AKVN * 2), out = dv.zeros(size_t(C) * AQN * 2);
    std::printf("| short conv, 3 taps | %u | %.1f |\n", C, timed([&] {
      dv.cx.launch(dv.kc(ka::short_conv_variant(), "lfm3_short_conv"), K / kl::kConvWg, C, 1,
                   {PtrArg(part.ptr()), PtrArg(dtap.ptr()), PtrArg(y.ptr()), arg_val(C)});
    }));
    std::printf("| attention prep | %u | %.1f |\n", C, timed([&] {
      dv.cx.launch(dv.kc(ka::attn_prep_variant(), "kol_attn_prep"), 1, C, 1,
                   {PtrArg(ctrl.ptr()), PtrArg(part.ptr()), PtrArg(dqn.ptr()), PtrArg(drope.ptr()), PtrArg(aq.ptr()),
                    PtrArg(kc.ptr()), PtrArg(vc.ptr())});
    }));
    std::printf("| window flash | %u | %.1f |\n", C, timed([&] {
      dv.cx.launch(dv.kc(ka::flash_variant(), "kol_pf_flash_attn"), (C + ka::kRpw - 1) / ka::kRpw, ka::kKvHeads,
                   ka::kQHeads / ka::kKvHeads / ka::kHpw,
                   {PtrArg(aq.ptr()), PtrArg(kc.ptr()), PtrArg(vc.ptr()), PtrArg(out.ptr()), arg_val(0u), arg_val(C)});
    }));
  }
  return 0;
}

}  // namespace

int main(int argc, char** argv) {
  Dev dv;
  std::printf("lfm3_kernels_test on %s\n", dv.ctx.name().c_str());
  if (argc > 1 && std::string(argv[1]) == "--bench-norm-quant") return bench_norm_quant(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-flash") return bench_flash(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-quant-fold") return bench_quant_fold(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-prep") return bench_prep(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-linears") return bench_linears(dv);
  if (argc > 1 && std::string(argv[1]) == "--bench-audio") return bench_audio(dv);
  norms(dv);
  conv(dv);
  attn_prep(dv);
  flash(dv);
  head(dv);
  norm_quant(dv);
  quant_fold(dv);
  const std::vector<uint16_t> silu = silu_table(dv);
  audio_conv(dv, silu);
  audio_epi_conv(dv, silu);
  audio_attn_prep(dv);
  audio_flash(dv);
  std::printf("lfm3_kernels_test OK\n");
  return 0;
}
