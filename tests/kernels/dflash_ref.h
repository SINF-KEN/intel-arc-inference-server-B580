#pragma once
// CPU twin of DFlash drafter kernels (src/kernels/dflash/df_*.cl) - the same op chains in the same orders,
// every function with a twin in a kernel; edit the two together. The semantics are tools/oracle/dflash_ref.py's (the
// reference gate); tests/kernels/dflash_ref_test.cc holds this twin to that reference's own outputs
// (tests/loader/dflash_ref_fixture.safetensors, tools/oracle/dflash_fixture.py) in fp32 mode, and the kernels to
// this twin (tests/kernels/dflash_kernels_test.cc on the card).
//
//   norm()          df_norm: Σx² as WG lanes (i = lane, lane + WG, ... ascending) then a pairwise tree, rstd =
//                   1 / sqrt(Σ / H + eps), h = (x · rstd) · w in fp32, x = bf16(h)
//   conv()          df_conv_prep / df_conv_add: out[r] = (base[0] + co[r][0][g]) x[r] + (base[1] + co[r][1][g]) x[r-1]
//                   (the second term only for r >= 1: one row of look-back inside the block), g = i / group
//   head_prep()     df_qkv_prep / df_ctx_store: a head's RMSNorm over head_dim (Σ² by a pairwise tree over the
//                   head_dim lanes) then neox RoPE from the table: y·cos - y'·sin (first half), y·cos + y'·sin
//   attention()     df_attn_part + df_attn_reduce: context keys in TGT blocks of PB ring offsets (offset t of block
//                   b is position p - RING + b·PB + t, visible to row r iff >= 0 and >= p + r - (WIN - 1)), each
//                   block's (m, l, acc) in ascending t; the reduce merges blocks ascending, then the block's own
//                   rows 0..K (non-causal), and divides once; every exp is attn_exp (df_exp), so it is bitwise
//   silu_mul()      df_silu_mul: g / (1 + exp(-g)) · u
//   bridge_*()      ds_bridge.cl (DSpine's code bridge): bridge_in (rms, bf16(x / (rms + eps))), bridge_codes (L2 to
//                   sqrt(code)), bridge_message (the gated message from row t - 1, row 0 from TSV), bridge_out
//                   (resid + rms · delta, then norm())
//   topk()          df_topk_stage1/2: the TOPK largest (value desc, then index asc) over indices < used, NaN never
//                   selected; values then · out_mult and, with a softcap, tanh(v / cap) · cap
//   select()        df_select: the walk - S[c] = unary[c] + Σ_r (pred[prev][r] · hid[r]) · succ[cand c][r] with the
//                   rank summed in TOPK x QS lane slices then the QS partials ascending; argmax (ties: lower c) or
//                   Gumbel-argmax: x = S / T - log(-log1p(-u)), u = murmur3(seed, p + j + 2^30, cand id) in fp32
//   dspine_scores() df_select's DSPINE build: S[c] = unary[c] + rms · Σ_r sigmoid(q + G[prev] + bias)[r] · V[prev][r]
//                   · TG[cand c][r], the rank in TOPK x QS lane slices as select(); the pick is choose()'s
//   gemv_*()        the reused GEMVs' arithmetic: gemv_i8w (Σ q·x ascending, then · s), gemv_bf16 (Σ w·x
//                   ascending; KSPLIT slices merged by the fixed pairwise tree), gemv_int4 (int4 g64 arm:
//                   gemv.cl at S 1 - per 64-k group eight 8-k dots summed in order, the group's sum x its f16 scale,
//                   groups ascending)
//
// draft() chains them in the capture's order (runtime/dflash/dflash_capture.cc) over host copies of the weights in
// their device forms; with Numerics::Reference every activation stays fp32 and the GEMVs are fp32 dot products over
// the widened bf16 weights - dflash_ref.py's arithmetic up to summation order and the attention's exp (attn_exp, within
// 2 fp32 ulps of torch's).
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <mdspan>
#include <string>
#include <thread>
#include <vector>

#include "common/bf16.h"
#include "kernels/dflash_dims.h"
#include "loader/lm_head_int8.h"

// No fma contraction in the twin. clang honours the ISO pragma; g++ does not know it (an
// error under -Werror=unknown-pragmas) and needs none: the tree builds in ISO mode
// (CMAKE_CXX_EXTENSIONS OFF -> -std=c++17), where g++'s default is -ffp-contract=off.
#if defined(__clang__)
#pragma STDC FP_CONTRACT OFF
#endif

namespace dfref {

inline uint16_t rne(float f) {
  if (std::isnan(f)) return 0x7FC0;
  return common::f32_to_bf16(f);
}
inline float bf(uint16_t h) { return common::bf16_to_f32(h); }
inline float rf(float f) { return bf(rne(f)); }

constexpr uint32_t kNoIdx = 0x7FFFFFFFu;
constexpr uint32_t kDraftNoiseSalt = 1u << 30;

// attn_exp - df_attn.cl's df_exp, the attention's softmax exp: Cephes' expf (n = rint(x · log2 e), a
// two-constant Cody-Waite reduction, a degree-5 polynomial, the 2^n scale by the exponent field) from + - · only, so
// the kernel and this twin are bitwise. The device's `exp` is not libm's (they differ by 1-2 fp32 ulps on about half
// of the arguments), and an attention output that cancels toward 0 would carry that into tens of bf16 ulps. Domain: the
// softmax's x <= 0 (larger x are handled to 88); below -86 it returns 0 (exp(-86) = 4.4e-38 - the result stays a
// normal float, so no denormal behaviour enters); NaN passes through. Within 2 fp32 ulps of exp (dflash_ref_test).
inline float attn_exp(float x) {
  if (x != x) return x;
  if (x < -86.0f) return 0.0f;
  if (x > 88.0f) return INFINITY;
  const float n = std::nearbyint(x * 1.44269504088896341f);
  const float r = (x - n * 0.693359375f) - n * -2.12194440e-4f;
  float p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  const float y = p * (r * r) + r + 1.0f;
  const uint32_t sb = uint32_t(int32_t(n) + 127) << 23;
  float scale;
  std::memcpy(&scale, &sb, sizeof scale);
  return y * scale;
}

// The work-group sizes the kernels reduce with (src/kernels/dflash/*.cl), which fix the summation trees.
constexpr uint32_t kNormWg = 256;

// Σ x² as df_norm forms it: lane l sums x[i]^2 for i = l, l + wg, ... ascending, then strides wg/2 .. 1.
inline float wg_sumsq(const float* x, uint32_t n, uint32_t wg) {
  std::vector<float> s(wg, 0.0f);
  for (uint32_t l = 0; l < wg; ++l) {
    float a = 0.0f;
    for (uint32_t i = l; i < n; i += wg) a = a + x[i] * x[i];
    s[l] = a;
  }
  for (uint32_t stride = wg / 2; stride > 0; stride >>= 1)
    for (uint32_t l = 0; l < stride; ++l) s[l] = s[l] + s[l + stride];
  return s[0];
}

// df_norm, one row.
inline void norm(const float* src, const float* w, uint32_t H, float eps, float* h, uint16_t* x) {
  const float ss = wg_sumsq(src, H, kNormWg);
  const float rstd = 1.0f / std::sqrt(ss / float(H) + eps);
  for (uint32_t i = 0; i < H; ++i) {
    const float v = (src[i] * rstd) * w[i];
    if (h) h[i] = v;
    if (x) x[i] = rne(v);
  }
}

// The DSpine code bridge (ds_bridge.cl), one row each except bridge_message. Σx² as wg_sumsq; sigmoid through
// silu_exp's exp (the device's exp is within a bf16 ulp of it).
// ds_bridge_in: rms = sqrt(max(Σx² / H, FLT_MIN)), xn = bf16(x / (rms + beps)); returns rms.
inline float bridge_in(const float* x, uint32_t H, float beps, uint16_t* xn) {
  const float rms = std::sqrt(std::max(wg_sumsq(x, H, kNormWg) / float(H), 1.17549435e-38f));
  const float d = rms + beps;
  for (uint32_t i = 0; i < H; ++i) xn[i] = rne(x[i] / d);
  return rms;
}
// ds_codes: codes = bf16(sqrt(code) · p / (||p|| + beps)).
inline void bridge_codes(const float* p, uint32_t code, float beps, uint16_t* codes) {
  const float d = std::sqrt(wg_sumsq(p, code, kNormWg)) + beps;
  const float scale = std::sqrt(float(code));
  for (uint32_t i = 0; i < code; ++i) codes[i] = rne(scale * p[i] / d);
}
// ds_message over rows [0, rows): packed [rows][3 rank] (q | s | v), tsv_anchor the anchor's TSV row (s | v), msg
// [rows][rank]; row 0 zero, row t >= 1 bf16(sigmoid((q[t] + s[t - 1]) + bias) · v[t - 1]) on bf16-rounded packed.
inline float (*sigmoid_exp)(float) = [](float x) { return std::exp(x); };
inline void bridge_message(const float* packed, const uint16_t* tsv_anchor, const float* bias, uint32_t rows,
                           uint32_t rank, uint16_t* msg) {
  const std::mdspan pk(packed, rows, 3 * rank);
  const std::mdspan out(msg, rows, rank);
  for (uint32_t j = 0; j < rank; ++j) msg[j] = 0;
  for (uint32_t t = 1; t < rows; ++t)
    for (uint32_t j = 0; j < rank; ++j) {
      const float s = t == 1 ? bf(tsv_anchor[j]) : rf(pk[t - 1, rank + j]);
      const float v = t == 1 ? bf(tsv_anchor[rank + j]) : rf(pk[t - 1, 2 * rank + j]);
      const float q = rf(pk[t, j]);
      const float g = 1.0f / (1.0f + sigmoid_exp(-((q + s) + bias[j])));
      out[t, j] = rne(g * v);
    }
}
// ds_bridge_out, row r: resid += rms · delta (r >= 1), then df_norm with the next norm's weight.
inline void bridge_out(float* resid, const float* delta, float rms, uint32_t r, const float* w, uint32_t H, float eps,
                       float* h, uint16_t* x) {
  if (r != 0)
    for (uint32_t i = 0; i < H; ++i) resid[i] = resid[i] + rms * delta[i];
  norm(resid, w, H, eps, h, x);
}

// df_conv_prep / df_conv_add on rows [0, rows): co row r holds [side][tap][groups]; `co_side` points at side s of row
// 0 (co + s · taps · groups) and rows are `co_stride` floats apart; base is [tap][H] for that side.
inline void conv(const float* src, const float* co_side, uint32_t co_stride, const float* base, uint32_t rows,
                 uint32_t H, uint32_t group, uint32_t taps, float* out) {
  const uint32_t G = H / group;
  const std::mdspan x(src, rows, H);
  const std::mdspan y(out, rows, H);
  const std::mdspan bs(base, taps, H);
  for (uint32_t r = 0; r < rows; ++r)
    for (uint32_t i = 0; i < H; ++i) {
      const uint32_t g = i / group;
      float o = (base[i] + co_side[size_t(r) * co_stride + g]) * x[r, i];
      for (uint32_t t = 1; t < taps; ++t)
        if (r >= t) o = o + (bs[t, i] + co_side[size_t(r) * co_stride + size_t(t) * G + g]) * x[r - t, i];
      y[r, i] = o;
    }
}

// RoPE table [pos][2][hd/2] (cos, sin): angle = pos · theta^(-2j/hd) in double, rounded to fp32 - dflash_ref.rope().
inline std::vector<float> rope_table(double theta, uint32_t hd, uint32_t rows) {
  const uint32_t half = hd / 2;
  std::vector<float> t(size_t(rows) * hd);
  const std::mdspan tv(t.data(), rows, hd);
  for (uint32_t p = 0; p < rows; ++p)
    for (uint32_t j = 0; j < half; ++j) {
      const double inv = 1.0 / std::pow(theta, double(2 * j) / double(hd));
      const double a = double(p) * inv;
      tv[p, j] = float(std::cos(a));
      tv[p, half + j] = float(std::sin(a));
    }
  return t;
}

// One head: RMSNorm over hd (Σ² by the hd-lane tree), then neox RoPE at `pos` from the table (rope == nullptr: none).
inline void head_prep(const float* x, const float* w, uint32_t hd, float eps, const float* rope, uint32_t pos,
                      float* out) {
  std::vector<float> s(hd), y(hd);
  for (uint32_t i = 0; i < hd; ++i) s[i] = x[i] * x[i];
  for (uint32_t stride = hd / 2; stride > 0; stride >>= 1)
    for (uint32_t l = 0; l < stride; ++l) s[l] = s[l] + s[l + stride];
  const float rstd = 1.0f / std::sqrt(s[0] / float(hd) + eps);
  for (uint32_t i = 0; i < hd; ++i) y[i] = (x[i] * rstd) * w[i];
  if (!rope) {
    std::copy(y.begin(), y.end(), out);
    return;
  }
  const uint32_t half = hd / 2;
  const float* c = rope + size_t(pos) * hd;
  for (uint32_t i = 0; i < hd; ++i) {
    const uint32_t j = i % half;
    out[i] = i < half ? y[i] * c[j] - y[i + half] * c[half + j] : y[i] * c[j] + y[i - half] * c[half + j];
  }
}

// The attention's geometry.
struct AttnDims {
  uint32_t NH, NKV, HD, M, RING, WIN, PB;   // PB: ring offsets per context block (TGT = RING / PB)
  float scale;
  uint32_t tgt() const { return RING / PB; }
  uint32_t g() const { return NH / NKV; }
};

// df_attn_part + df_attn_reduce for one layer. q [M][NH][HD], kb / vb [M][NKV][HD] (fp32), ring_k / ring_v
// [RING][NKV][HD] (floats - the device's bf16 rows widened), anchor position p, K drafts (rows 0..K valid; rows past K
// are zero). Output out [M][NH·HD] fp32 (the kernel rounds it to bf16).
// df_attn_dpas.cl's order for a block's partial (dpas_ks > 0: its KS). q and p as three bf16
// terms (hi, mid, lo); a DPAS step sums its 16 products exactly (in double here) and adds them to the fp32 accumulator
// once, the terms in the order hi, mid, lo; a dot product walks the dim atoms ascending, P V the slice's key atoms;
// l is each lane's (key mod 16) sum over the slice's atoms, the lanes then summed in order, and the KS slices' l and
// acc added to slice 0's in slice order. The device's in-step rounding and its sub-group reduction order are the
// hardware's, so this twin is close to the kernel, not bitwise.
inline void split3_f(float x, float t[3]) {
  t[0] = common::bf16_to_f32(common::f32_to_bf16(x));
  const float r1 = x - t[0];
  t[1] = common::bf16_to_f32(common::f32_to_bf16(r1));
  t[2] = common::bf16_to_f32(common::f32_to_bf16(r1 - t[1]));
}
// q's device image for the DPAS part's ring forms: the fp32 rows [M][NH][HD], then df_qkv_prep's split of them
// (df_prep.cl: bf16 hi, mid, lo [M / 8][NH][HD / 16][3][8][16]) - the floats a q buffer is uploaded from.
inline std::vector<float> q_image(const std::vector<float>& q, uint32_t M, uint32_t NH, uint32_t HD) {
  std::vector<uint16_t> split(q.size() * 3);
  const std::mdspan qv(q.data(), M, NH, HD);
  for (uint32_t r = 0; r < M; ++r)
    for (uint32_t h = 0; h < NH; ++h)
      for (uint32_t d = 0; d < HD; ++d) {
        const float x = qv[r, h, d];
        const uint16_t hi = rne(x);
        const float r1 = x - bf(hi);
        const uint16_t mid = rne(r1);
        const size_t at = (((size_t(r / 8) * NH + h) * (HD / 16) + d / 16) * 3 * 8 + r % 8) * 16 + d % 16;
        split[at] = hi;
        split[at + 8 * 16] = mid;
        split[at + 2 * 8 * 16] = rne(r1 - bf(mid));
      }
  std::vector<float> img(q.size() + split.size() / 2);
  std::copy(q.begin(), q.end(), img.begin());
  std::memcpy(img.data() + q.size(), split.data(), split.size() * 2);
  return img;
}
inline void dpas_block(const AttnDims& a, const float* qr, const float* ring_k, const float* ring_v, uint32_t p,
                       uint32_t r, uint32_t K, uint32_t kvh, uint32_t b, uint32_t ks,
                       const std::function<float(float)>& expf_, float& m_out, float& l_out, float* acc_out) {
  const uint32_t HD = a.HD, KA = a.PB / 16, KPS = KA / ks;
  std::vector<float> qt_data(size_t(3) * HD);
  const std::mdspan qt(qt_data.data(), HD, 3);
  const std::mdspan rk(ring_k, a.RING, a.NKV, HD), rv(ring_v, a.RING, a.NKV, HD);
  for (uint32_t i = 0; i < HD; ++i) split3_f(qr[i], &qt[i, 0]);
  std::vector<float> s(a.PB, -INFINITY);
  for (uint32_t t = 0; t < a.PB; ++t) {
    const uint32_t off = b * a.PB + t;
    const int64_t pos = int64_t(p) - int64_t(a.RING) + off;
    const int64_t lo = int64_t(p) + r - int64_t(a.WIN - 1);
    const uint32_t slot = uint32_t((uint64_t(p) + off) % a.RING);
    const float* k = &rk[slot, kvh, 0];
    float acc = 0.0f;
    for (uint32_t at = 0; at < HD / 16; ++at)
      for (uint32_t term = 0; term < 3; ++term) {
        double step = 0;
        for (uint32_t i = at * 16; i < at * 16 + 16; ++i) step += double(qt[i, term]) * double(k[i]);
        acc = float(double(acc) + step);
      }
    if (pos >= 0 && pos >= lo && r <= K) s[t] = acc * a.scale;
  }
  float m = -INFINITY;
  for (uint32_t t = 0; t < a.PB; ++t) m = std::fmax(m, s[t]);
  std::vector<float> e(a.PB, 0.0f);
  for (uint32_t t = 0; t < a.PB; ++t) e[t] = (m == -INFINITY || s[t] == -INFINITY) ? 0.0f : expf_(s[t] - m);
  float l = 0.0f;
  std::vector<float> acc(HD, 0.0f), sacc(HD);
  for (uint32_t sl = 0; sl < ks; ++sl) {
    float lane[16] = {};
    std::fill(sacc.begin(), sacc.end(), 0.0f);
    for (uint32_t ka = sl * KPS; ka < (sl + 1) * KPS; ++ka) {
      float pt[16][3];
      for (uint32_t j = 0; j < 16; ++j) {
        lane[j] += e[ka * 16 + j];
        split3_f(e[ka * 16 + j], pt[j]);
      }
      for (uint32_t d = 0; d < HD; ++d)
        for (uint32_t term = 0; term < 3; ++term) {
          double step = 0;
          for (uint32_t j = 0; j < 16; ++j) {
            const uint32_t slot = uint32_t((uint64_t(p) + b * a.PB + ka * 16 + j) % a.RING);
            step += double(pt[j][term]) * double(rv[slot, kvh, d]);
          }
          sacc[d] = float(double(sacc[d]) + step);
        }
    }
    float ls = 0.0f;
    for (uint32_t j = 0; j < 16; ++j) ls += lane[j];
    l = sl ? l + ls : ls;
    for (uint32_t d = 0; d < HD; ++d) acc[d] = sl ? acc[d] + sacc[d] : sacc[d];
  }
  m_out = m;
  l_out = l;
  std::copy(acc.begin(), acc.end(), acc_out);
}

inline void attention(const AttnDims& a, const float* q, const float* kb, const float* vb, const float* ring_k,
                      const float* ring_v, uint32_t p, uint32_t K, bool causal, float* out,
                      const std::function<float(float)>& expf_ = attn_exp, uint32_t dpas_ks = 0) {
  const uint32_t HD = a.HD, G = a.g();
  std::fill(out, out + size_t(a.M) * a.NH * HD, 0.0f);
  const std::mdspan qv(q, a.M, a.NH, HD);
  const std::mdspan o(out, a.M, a.NH, HD);
  const std::mdspan kv(kb, a.M, a.NKV, HD), vv(vb, a.M, a.NKV, HD);
  const std::mdspan rk(ring_k, a.RING, a.NKV, HD), rv(ring_v, a.RING, a.NKV, HD);
  for (uint32_t h = 0; h < a.NH; ++h) {
    const uint32_t kvh = h / G;
    for (uint32_t r = 0; r < a.M && r <= K; ++r) {
      const float* qr = &qv[r, h, 0];
      // the blocks' partials
      std::vector<float> bm(a.tgt()), bl(a.tgt()), bacc_data(size_t(a.tgt()) * HD, 0.0f);
      const std::mdspan bacc(bacc_data.data(), a.tgt(), HD);
      for (uint32_t b = 0; b < a.tgt(); ++b) {
        if (dpas_ks) {
          dpas_block(a, qr, ring_k, ring_v, p, r, K, kvh, b, dpas_ks, expf_, bm[b], bl[b], &bacc[b, 0]);
          continue;
        }
        std::vector<float> s(a.PB, -INFINITY);
        for (uint32_t t = 0; t < a.PB; ++t) {
          const uint32_t off = b * a.PB + t;
          const int64_t pos = int64_t(p) - int64_t(a.RING) + off;
          const int64_t lo = int64_t(p) + r - int64_t(a.WIN - 1);
          if (pos < 0 || pos < lo) continue;
          const uint32_t slot = uint32_t((uint64_t(p) + off) % a.RING);
          const float* k = &rk[slot, kvh, 0];
          float d = 0.0f;
          for (uint32_t i = 0; i < HD; ++i) d = d + qr[i] * k[i];
          s[t] = d * a.scale;
        }
        float m = -INFINITY;
        for (uint32_t t = 0; t < a.PB; ++t) m = std::fmax(m, s[t]);
        float l = 0.0f;
        std::vector<float> e(a.PB, 0.0f);
        if (m != -INFINITY)
          for (uint32_t t = 0; t < a.PB; ++t) {
            e[t] = s[t] == -INFINITY ? 0.0f : expf_(s[t] - m);
            l = l + e[t];
          }
        for (uint32_t d = 0; d < HD; ++d) {
          float acc = 0.0f;
          for (uint32_t t = 0; t < a.PB; ++t) {
            if (e[t] == 0.0f) continue;
            const uint32_t slot = uint32_t((uint64_t(p) + b * a.PB + t) % a.RING);
            acc = acc + e[t] * rv[slot, kvh, d];
          }
          bacc[b, d] = acc;
        }
        bm[b] = m;
        bl[b] = l;
      }
      // the block's own rows
      std::vector<float> sb(a.M, -INFINITY);
      for (uint32_t j = 0; j < a.M && j <= K; ++j) {
        if (causal && j > r) continue;
        const float* k = &kv[j, kvh, 0];
        float d = 0.0f;
        for (uint32_t i = 0; i < HD; ++i) d = d + qr[i] * k[i];
        sb[j] = d * a.scale;
      }
      float m = -INFINITY;
      for (uint32_t b = 0; b < a.tgt(); ++b) m = std::fmax(m, bm[b]);
      for (uint32_t j = 0; j < a.M; ++j) m = std::fmax(m, sb[j]);
      float l = 0.0f;
      std::vector<float> wb(a.tgt(), 0.0f), wj(a.M, 0.0f);
      for (uint32_t b = 0; b < a.tgt(); ++b) {
        wb[b] = bm[b] == -INFINITY ? 0.0f : expf_(bm[b] - m);
        l = l + bl[b] * wb[b];
      }
      for (uint32_t j = 0; j < a.M; ++j) {
        wj[j] = sb[j] == -INFINITY ? 0.0f : expf_(sb[j] - m);
        l = l + wj[j];
      }
      for (uint32_t d = 0; d < HD; ++d) {
        float acc = 0.0f;
        for (uint32_t b = 0; b < a.tgt(); ++b) acc = acc + bacc[b, d] * wb[b];
        for (uint32_t j = 0; j < a.M; ++j)
          if (wj[j] != 0.0f) acc = acc + wj[j] * vv[j, kvh, d];
        o[r, h, d] = acc / l;
      }
    }
  }
}

// The exp the twin's SiLU uses (a test may swap it to price another implementation's ulps; default libm's expf).
inline float (*silu_exp)(float) = [](float x) { return std::exp(x); };
inline float silu_mul(float g, float u) { return g / (1.0f + silu_exp(-g)) * u; }

struct Cand {
  float v;
  uint32_t i;
};
inline bool better(const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.i < b.i); }

// The TOPK best of logits[0, used) (NaN never selected), then scaled / capped.
inline std::vector<Cand> topk(const float* logits, uint32_t used, uint32_t k, float mult, float softcap) {
  std::vector<Cand> c;
  for (uint32_t i = 0; i < used; ++i)
    if (!std::isnan(logits[i])) c.push_back({logits[i], i});
  std::sort(c.begin(), c.end(), better);
  c.resize(std::min<size_t>(c.size(), k));
  for (Cand& x : c) {
    float v = x.v * mult;
    if (softcap > 0.0f) v = std::tanh(v / softcap) * softcap;
    x.v = v;
  }
  while (c.size() < k) c.push_back({-INFINITY, kNoIdx});
  return c;
}

// murmur3 as vLLM's gumbel.py (dflash_ref.murmur3_uniform32): the uniform for (seed, pos, key) in fp32.
inline uint32_t rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
inline uint32_t mm_mix(uint32_t h, uint32_t key) {
  key *= 0xCC9E2D51u;
  key = rotl32(key, 15);
  key *= 0x1B873593u;
  h ^= key;
  h = rotl32(h, 13);
  return h * 5u + 0xE6546B64u;
}
inline float murmur3_uniform(uint64_t seed, uint32_t pos, uint32_t key) {
  uint32_t h = 0;
  h = mm_mix(h, uint32_t(seed));
  h = mm_mix(h, uint32_t(seed >> 32));
  h = mm_mix(h, pos);
  h = mm_mix(h, key);
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return float(h >> 16) * 0x1p-16f + (float(h & 0xFFFFu) + 0.5f) * 0x1p-32f;
}

// One step of the walk's choice: argmax at T = 0 (ties: lower index; NaN never wins), else Gumbel-argmax.
inline uint32_t choose(const float* s, const uint32_t* cand, uint32_t k, float T, uint64_t seed, uint32_t pos) {
  uint32_t best = 0;
  float bv = -INFINITY;
  bool any = false;
  for (uint32_t c = 0; c < k; ++c) {
    float x = s[c];
    if (T != 0.0f) {
      const float u = murmur3_uniform(seed, pos + kDraftNoiseSalt, cand[c]);
      x = x / T - std::log(-std::log1p(-u));
    }
    if (!any ? !std::isnan(x) : x > bv) {
      bv = x;
      best = c;
      any = true;
    }
  }
  return best;
}

// df_select's edge score for one (row, predecessor id) over the TOPK candidates: P[r] = pred[prev][r] · hid[r],
// S[c] = unary[c] + Σ_q (Σ_{r in slice q} P[r] · succ[cand c][r]) with QS slices of rank / QS, ascending.
inline void edge_scores(const uint16_t* pred, const uint16_t* succ, uint32_t rank, uint32_t qs, uint32_t prev,
                        const float* hid, const uint32_t* cand, const float* unary, uint32_t k, float* s) {
  const uint32_t per = rank / qs;
  for (uint32_t c = 0; c < k; ++c) {
    float tot = 0.0f;
    for (uint32_t q = 0; q < qs; ++q) {
      float part = 0.0f;
      for (uint32_t r = q * per; r < (q + 1) * per; ++r) {
        const float P = bf(pred[size_t(prev) * rank + r]) * hid[r];
        part = part + P * (cand[c] == kNoIdx ? 0.0f : bf(succ[size_t(cand[c]) * rank + r]));
      }
      tot = tot + part;
    }
    s[c] = unary[c] + tot;
  }
}

// df_select's DSPINE build, one row: m[r] = sigmoid((bf16(q[r]) + G[prev][r]) + bias[r]) · V[prev][r] (G | V = TSV's
// row), S[c] = unary[c] + rms · Σ_q (Σ_{r in slice q} m[r] · TG[cand c][r]) with QS slices of rank / QS, ascending.
inline void dspine_scores(const uint16_t* tsv, const uint16_t* tg, uint32_t rank, uint32_t qs, uint32_t prev,
                          const float* q, const float* bias, float rms, const uint32_t* cand, const float* unary,
                          uint32_t k, float* s) {
  const uint32_t per = rank / qs;
  std::vector<float> m(rank);
  for (uint32_t r = 0; r < rank; ++r) {
    const float g = 1.0f / (1.0f + sigmoid_exp(-((rf(q[r]) + bf(tsv[size_t(prev) * 2 * rank + r])) + bias[r])));
    m[r] = g * bf(tsv[size_t(prev) * 2 * rank + rank + r]);
  }
  for (uint32_t c = 0; c < k; ++c) {
    float tot = 0.0f;
    for (uint32_t qq = 0; qq < qs; ++qq) {
      float part = 0.0f;
      for (uint32_t r = qq * per; r < (qq + 1) * per; ++r) part = part + m[r] * bf(tg[size_t(cand[c]) * rank + r]);
      tot = tot + part;
    }
    s[c] = unary[c] + rms * tot;
  }
}

// --- the reused GEMVs' arithmetic (x bf16 [M][K] row-major, weights in the device forms) -----------------------------
// The loader's int8 order: k-major at an output head's width, n-major for the drafter's linears.
inline size_t i8_index(uint32_t K, uint32_t N, uint32_t k, uint32_t n) {
  return loader::int8_tiled_index(K, N, k, n);
}
inline size_t bf16_tiled_index(uint32_t K, uint32_t k, uint32_t n) {
  return ((size_t(n / 16) * (K / 8) + k / 8) * 8 + k % 8) * 16 + n % 16;
}
// The twin's GEMV threads (a test at the real shapes raises it; every output column is one thread's, so the result
// does not depend on it).
inline unsigned threads = 1;
template <class F>
inline void parallel_cols(uint32_t N, F f) {
  const unsigned T = std::max(1u, std::min(threads, N));
  if (T == 1) {
    f(0u, N);
    return;
  }
  std::vector<std::thread> pool;
  for (unsigned t = 0; t < T; ++t)
    pool.emplace_back([&, t] { f(uint32_t(uint64_t(N) * t / T), uint32_t(uint64_t(N) * (t + 1) / T)); });
  for (std::thread& th : pool) th.join();
}

inline void gemv_i8w(const int8_t* q, const float* scales, uint32_t K, uint32_t N, const uint16_t* x, uint32_t M,
                     float* out) {
  std::vector<float> xf(size_t(M) * K);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf(x[i]);
  const std::mdspan xm(xf.data(), M, K), y(out, M, N);
  parallel_cols(N, [&](uint32_t n0, uint32_t n1) {
    for (uint32_t n = n0; n < n1; ++n) {
      std::vector<size_t> at(K / 16);   // each 16-k step's offset of column n (the loader's order, blocked k-major too)
      for (uint32_t k16 = 0; k16 < K / 16; ++k16) at[k16] = i8_index(K, N, k16 * 16, n);
      for (uint32_t m = 0; m < M; ++m) {
        const float* xr = &xm[m, 0];
        float a = 0.0f;
        for (uint32_t k = 0; k < K; ++k) a = a + float(q[at[k / 16] + (k % 16) * 16]) * xr[k];
        y[m, n] = a * scales[n];
      }
    }
  });
}
// C3: exact int8 rows, 16 interleaved dot slices (slice l: k = l, l + 16, ... ascending) summed in slice order, then
// the best 16 real ids (before logit processing).
// w: the head's N rows (the loader's order at width N); ids at or past `used` are never gathered.
inline std::vector<Cand> rerank_candidates(const int8_t* w, const float* scales, uint32_t K, uint32_t N,
                                           uint32_t used, const uint16_t* x, const uint32_t* ids, float mult,
                                           float cap, unsigned count = 64) {
  std::vector<Cand> scores;
  for (unsigned c = 0; c < count; ++c) {
    const uint32_t id = ids[c];
    if (id >= used) continue;
    float sum = 0;
    for (unsigned s = 0; s < 16; ++s) {
      float a = 0;
      for (unsigned k = s; k < K; k += 16) a = a + float(w[i8_index(K, N, k, id)]) * bf(x[k]);
      sum = sum + a;
    }
    const float v = sum * scales[id];
    if (!std::isnan(v)) scores.push_back({v, id});
  }
  std::sort(scores.begin(), scores.end(), better);
  scores.resize(std::min<size_t>(16, scores.size()));
  for (auto& c : scores) {
    c.v *= mult;
    if (cap > 0) c.v = std::tanh(c.v / cap) * cap;
  }
  while (scores.size() < 16) scores.push_back({-INFINITY, kNoIdx});
  return scores;
}

inline void gemv_bf16(const uint16_t* w, uint32_t K, uint32_t N, uint32_t ksplit, const uint16_t* x, uint32_t M,
                      float* out) {
  const uint32_t k8_per = K / 8 / ksplit;
  std::vector<float> xf(size_t(M) * K);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf(x[i]);
  const std::mdspan xm(xf.data(), M, K), y(out, M, N);
  parallel_cols(N, [&](uint32_t n0, uint32_t n1) {
    std::vector<float> red(ksplit);
    for (uint32_t n = n0; n < n1; ++n) {
      const uint16_t* col = w + size_t(n / 16) * (K / 8) * 128 + n % 16;   // + (k / 8) 128 + (k % 8) 16
      for (uint32_t m = 0; m < M; ++m) {
        const float* xr = &xm[m, 0];
        for (uint32_t qq = 0; qq < ksplit; ++qq) {
          float a = 0.0f;
          for (uint32_t k = qq * k8_per * 8; k < (qq + 1) * k8_per * 8; ++k)
            a = a + bf(col[size_t(k / 8) * 128 + (k % 8) * 16]) * xr[k];
          red[qq] = a;
        }
        for (uint32_t stride = ksplit / 2; stride > 0; stride >>= 1)
          for (uint32_t qq = 0; qq < stride; ++qq) red[qq] = red[qq] + red[qq + stride];
        y[m, n] = red[0];
      }
    }
  });
}

// gemv.cl (int4 g64, LAYOUT 1 or 0 - the same sums), ascending slices folded in the consumer: qweight [K/8][N] (word (r, n)
// holds k = 8r .. 8r + 7, k = 8r lowest) and f16 scales [K/64][N] - loader::rtn_int4_g64's output.
inline void gemv_int4(const uint32_t* qw, const uint16_t* scales, uint32_t K, uint32_t N, const uint16_t* x,
                      uint32_t M, float* out, uint32_t slices = 1, bool contracted = false) {
  std::vector<float> xf(size_t(M) * K);
  for (size_t i = 0; i < xf.size(); ++i) xf[i] = bf(x[i]);
  const std::mdspan xm(xf.data(), M, K), y(out, M, N);
  const std::mdspan qm(qw, K / 8, N);
  const std::mdspan sm(scales, K / 64, N);
  parallel_cols(N, [&](uint32_t n0, uint32_t n1) {
    for (uint32_t n = n0; n < n1; ++n)
      for (uint32_t m = 0; m < M; ++m) {
        const float* xr = &xm[m, 0];
        float sum = 0.0f;
        for (uint32_t s = 0; s < slices; ++s) {
          float acc = 0.0f;
          for (uint32_t g = s * (K / 64 / slices); g < (s + 1) * (K / 64 / slices); ++g) {
            float gacc = 0.0f;
            for (uint32_t j = 0; j < 8; ++j) {
              const uint32_t word = qm[g * 8 + j, n];
              float a = 0.0f;
              for (uint32_t t = 0; t < 8; ++t)
                a = a + float(int((word >> (4 * t)) & 0xFu) - 8) * xr[g * 64 + j * 8 + t];
              gacc = gacc + a;
            }
            const float scale = common::f16_to_f32(sm[g, n]);
            acc = contracted ? std::fma(gacc, scale, acc) : acc + gacc * scale;
          }
          sum = sum + acc;
        }
        y[m, n] = sum;
      }
  });
}

// --- the whole drafter --------------------------------------------------------------------------------------------
enum class Numerics { Engine, Reference };

struct Dims {
  uint32_t version = 2, layers = 0, H = 0, NH = 0, NKV = 0, HD = 0, I = 0;
  uint32_t V = 0, used = 0, M = 8, ring = 0, win = 0, pb = 0, taps = 0, th = 0;
  uint32_t group = 0, ctaps = 0, rank = 0, topk = 16, qs = 16;
  float eps = 1e-6f, in_scale = 1.0f, out_mult = 1.0f, softcap = 0.0f, scale = 0.0f;
  double theta = 1e6;
  bool causal = false;
  uint32_t attn_ks = 0;   // 0 the scalar attention part; > 0 df_attn_dpas.cl's order at that KS (Engine)
  // DSpine: the code bridge after every layer (code width, rank, its eps) and the serial walk over the head's top 16
  bool dspine = false;
  uint32_t code = 0;
  float beps = 1e-6f;
  uint32_t qn() const { return NH * HD; }
  uint32_t kvn() const { return NKV * HD; }
  uint32_t qkvn() const { return qn() + 2 * kvn(); }
  uint32_t groups() const { return group ? H / group : 0; }
  uint32_t kpn() const { return 2 * ctaps * groups(); }
  uint32_t fck() const { return taps * th; }
  AttnDims attn() const { return {NH, NKV, HD, M, ring, win, pb, scale}; }
};

// A linear in either device form (one of bf16 / i8 non-empty) or, for Numerics::Reference, row-major fp32 [N][K].
struct Lin {
  uint32_t K = 0, N = 0, ksplit = 1, slices = 1;
  bool contracted = false;   // the Qwen int4 GEMV contracts group x scale + accumulator
  std::vector<uint16_t> bf16;
  std::vector<int8_t> i8;
  std::vector<float> scales;
  std::vector<float> f32;   // row-major [N][K] (Reference)
  std::vector<uint32_t> q4; // int4 g64 qweight [K/8][N] + f16 scales [K/64][N] (gemv_int4)
  std::vector<uint16_t> s4;
  // y [M][N] = W x for M rows; xb the bf16 rows (Engine), xf the fp32 rows (Reference).
  void apply(const uint16_t* xb, const float* xf, uint32_t M, float* y, uint32_t split_override = 0) const {
    if (!f32.empty()) {
      const std::mdspan w(f32.data(), N, K);
      const std::mdspan x(xf, M, K);
      const std::mdspan out(y, M, N);
      parallel_cols(N, [&](uint32_t n0, uint32_t n1) {
        for (uint32_t m = 0; m < M; ++m)
          for (uint32_t n = n0; n < n1; ++n) {
            float a = 0.0f;
            for (uint32_t k = 0; k < K; ++k) a = a + w[n, k] * x[m, k];
            out[m, n] = a;
          }
      });
    } else if (!i8.empty()) {
      gemv_i8w(i8.data(), scales.data(), K, N, xb, M, y);
    } else if (!q4.empty()) {
      gemv_int4(q4.data(), s4.data(), K, N, xb, M, y, split_override ? split_override : slices, contracted);
    } else {
      gemv_bf16(bf16.data(), K, N, ksplit, xb, M, y);
    }
  }
};

struct Layer {
  Lin qkv, o, gate_up, down, akp, mkp;
  std::vector<float> in_norm, post_norm, q_norm, k_norm;
  std::vector<float> conv_base;   // [attn, mlp][side][tap][H]
};

struct Weights {
  Dims d;
  Lin fc, sel, head;              // head: the target's lm_head ([V][H])
  std::vector<Layer> layers;
  std::vector<float> hidden_norm, final_norm, mask_row;
  std::vector<uint16_t> embed;    // the target's bf16 [V][H]
  std::vector<uint16_t> pred, succ;
  // DSpine: per layer the bridge's read (H -> code) and write (rank -> H), the packed gate || predecessor_gate || prev
  // (code -> 3 rank), the gate's bias, the serial tables TG [V][rank] and TSV [V][2 rank]
  std::vector<Lin> bread, bwrite;
  Lin bpacked;
  std::vector<float> bbias;
  std::vector<uint16_t> tg, tsv;
};

// The drafter's per-layer context ring, positions at slot pos % ring (floats: bf16-widened under Engine).
struct Ring {
  std::vector<float> k, v;   // [layers][ring][NKV][HD]
};

inline Ring make_ring(const Dims& d) {
  Ring r;
  r.k.assign(size_t(d.layers) * d.ring * d.kvn(), 0.0f);
  r.v.assign(r.k.size(), 0.0f);
  return r;
}

// The context projection of `n` tap rows (bf16 [n][taps·th]) at positions pos0 .. pos0 + n - 1 into the ring.
inline void project(const Weights& w, Numerics nm, const uint16_t* taps, uint32_t n, uint32_t pos0,
                    const std::vector<float>& rope, Ring& ring) {
  const Dims& d = w.d;
  std::vector<float> tf(size_t(n) * d.fck());
  for (size_t i = 0; i < tf.size(); ++i) tf[i] = bf(taps[i]);
  std::vector<float> f(size_t(n) * d.H), h(size_t(n) * d.H);
  std::vector<uint16_t> x(size_t(n) * d.H);
  w.fc.apply(taps, tf.data(), n, f.data());
  for (uint32_t r = 0; r < n; ++r)
    norm(&f[size_t(r) * d.H], w.hidden_norm.data(), d.H, d.eps, &h[size_t(r) * d.H], &x[size_t(r) * d.H]);
  const bool eng = nm == Numerics::Engine;
  for (uint32_t l = 0; l < d.layers; ++l) {
    std::vector<float> qkv(size_t(n) * d.qkvn());
    w.layers[l].qkv.apply(x.data(), h.data(), n, qkv.data(),
                          kernels::dflash::int4_slices(d.H, 2 * d.kvn()));   // the k||v rows are the q||k||v rows [qn, qkvn)
    for (uint32_t r = 0; r < n; ++r) {
      const uint32_t pos = pos0 + r, slot = pos % d.ring;
      for (uint32_t kh = 0; kh < d.NKV; ++kh) {
        float* kd = &ring.k[((size_t(l) * d.ring + slot) * d.NKV + kh) * d.HD];
        float* vd = &ring.v[((size_t(l) * d.ring + slot) * d.NKV + kh) * d.HD];
        head_prep(&qkv[size_t(r) * d.qkvn() + d.qn() + kh * d.HD], w.layers[l].k_norm.data(), d.HD, d.eps,
                  rope.data(), pos, kd);
        const float* vs = &qkv[size_t(r) * d.qkvn() + d.qn() + d.kvn() + kh * d.HD];
        for (uint32_t i = 0; i < d.HD; ++i) {
          vd[i] = eng ? rf(vs[i]) : vs[i];
          if (eng) kd[i] = rf(kd[i]);
        }
      }
    }
  }
}

struct DraftOut {
  std::vector<float> hidden;            // [M][H] the final-norm rows (fp32)
  std::vector<uint32_t> cand;           // [K][topk]
  std::vector<float> unary, scores;     // [K][topk] (DSpine's unary: the walk's base logits)
  std::vector<uint32_t> chosen, ids;    // [K]
};

// One draft block at anchor `anchor_id`, position p, K drafts, over the ring.
inline DraftOut draft(const Weights& w, Numerics nm, const Ring& ring, const std::vector<float>& rope,
                      uint32_t anchor_id, uint32_t p, uint32_t K, float T = 0.0f, uint64_t seed = 0) {
  const Dims& d = w.d;
  const bool eng = nm == Numerics::Engine, v2 = d.version == 2;
  const uint32_t M = d.M, H = d.H;
  std::vector<float> resid(size_t(M) * H), h(size_t(M) * H), xf(size_t(M) * H);
  std::vector<uint16_t> x(size_t(M) * H);
  for (uint32_t r = 0; r < M; ++r)
    for (uint32_t i = 0; i < H; ++i)
      resid[size_t(r) * H + i] = (r == 0 ? bf(w.embed[size_t(anchor_id) * H + i]) : w.mask_row[i]) * d.in_scale;
  // A GEMV input: the rows as bf16 (Engine) / fp32 (Reference).
  auto as_input = [&](const std::vector<float>& src, uint32_t width, std::vector<uint16_t>& xb) {
    xb.resize(src.size());
    for (size_t i = 0; i < src.size(); ++i) xb[i] = rne(src[i]);
    (void)width;
  };
  auto norm_rows = [&](const std::vector<float>& src, const std::vector<float>& wt) {
    for (uint32_t r = 0; r < M; ++r) norm(&src[size_t(r) * H], wt.data(), H, d.eps, &h[size_t(r) * H], &x[size_t(r) * H]);
  };
  const AttnDims ad = d.attn();
  std::vector<float> co, tmp, qkv(size_t(M) * d.qkvn()), q(size_t(M) * d.qn()), kb(size_t(M) * d.kvn()),
      vb(size_t(M) * d.kvn()), ao(size_t(M) * d.qn()), oo(size_t(M) * H), gu(size_t(M) * 2 * d.I),
      a(size_t(M) * d.I), dn(size_t(M) * H);
  std::vector<uint16_t> xb;
  std::vector<float> ring_k_l, ring_v_l;
  std::vector<float> rms(M), packed, raw;   // DSpine: the last bridge's rms and packed rows, its raw rows x norm_w
  for (uint32_t l = 0; l < d.layers; ++l) {
    const Layer& L = w.layers[l];
    // attention sub-block (DSpine: a later layer's input norm is the previous bridge's)
    if (!d.dspine || l == 0) norm_rows(resid, L.in_norm);
    std::vector<float> cin = h;   // the conv's / q||k||v's input (fp32)
    if (v2) {
      co.assign(size_t(M) * d.kpn(), 0.0f);
      L.akp.apply(x.data(), h.data(), M, co.data());
      tmp.assign(size_t(M) * H, 0.0f);
      conv(h.data(), co.data(), d.kpn(), &L.conv_base[(0 * 2 + 0) * size_t(d.ctaps) * H], M, H, d.group, d.ctaps,
           tmp.data());
      cin = tmp;
    }
    as_input(cin, H, xb);
    L.qkv.apply(xb.data(), cin.data(), M, qkv.data());
    for (uint32_t r = 0; r < M; ++r) {
      for (uint32_t hh = 0; hh < d.NH; ++hh)
        head_prep(&qkv[size_t(r) * d.qkvn() + hh * d.HD], L.q_norm.data(), d.HD, d.eps, rope.data(), p + r,
                  &q[(size_t(r) * d.NH + hh) * d.HD]);
      for (uint32_t kh = 0; kh < d.NKV; ++kh) {
        head_prep(&qkv[size_t(r) * d.qkvn() + d.qn() + kh * d.HD], L.k_norm.data(), d.HD, d.eps, rope.data(), p + r,
                  &kb[(size_t(r) * d.NKV + kh) * d.HD]);
        std::memcpy(&vb[(size_t(r) * d.NKV + kh) * d.HD], &qkv[size_t(r) * d.qkvn() + d.qn() + d.kvn() + kh * d.HD],
                    d.HD * 4);
      }
    }
    const size_t lay = size_t(d.ring) * d.kvn();
    attention(ad, q.data(), kb.data(), vb.data(), &ring.k[l * lay], &ring.v[l * lay], p, K, d.causal, ao.data(),
              attn_exp, eng ? d.attn_ks : 0);
    as_input(ao, d.qn(), xb);
    L.o.apply(xb.data(), ao.data(), M, oo.data());
    if (v2) {
      tmp.assign(size_t(M) * H, 0.0f);
      conv(oo.data(), co.data() + size_t(d.ctaps) * d.groups(), d.kpn(), &L.conv_base[(0 * 2 + 1) * size_t(d.ctaps) * H],
           M, H, d.group, d.ctaps, tmp.data());
      for (size_t i = 0; i < resid.size(); ++i) resid[i] = resid[i] + tmp[i];
    } else {
      for (size_t i = 0; i < resid.size(); ++i) resid[i] = resid[i] + oo[i];
    }
    // MLP sub-block
    norm_rows(resid, L.post_norm);
    cin = h;
    if (v2) {
      co.assign(size_t(M) * d.kpn(), 0.0f);
      L.mkp.apply(x.data(), h.data(), M, co.data());
      tmp.assign(size_t(M) * H, 0.0f);
      conv(h.data(), co.data(), d.kpn(), &L.conv_base[(1 * 2 + 0) * size_t(d.ctaps) * H], M, H, d.group, d.ctaps,
           tmp.data());
      cin = tmp;
    }
    as_input(cin, H, xb);
    L.gate_up.apply(xb.data(), cin.data(), M, gu.data());
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t i = 0; i < d.I; ++i)
        a[size_t(r) * d.I + i] = silu_mul(gu[size_t(r) * 2 * d.I + i], gu[size_t(r) * 2 * d.I + d.I + i]);
    as_input(a, d.I, xb);
    L.down.apply(xb.data(), a.data(), M, dn.data());
    if (v2) {
      tmp.assign(size_t(M) * H, 0.0f);
      conv(dn.data(), co.data() + size_t(d.ctaps) * d.groups(), d.kpn(), &L.conv_base[(1 * 2 + 1) * size_t(d.ctaps) * H],
           M, H, d.group, d.ctaps, tmp.data());
      for (size_t i = 0; i < resid.size(); ++i) resid[i] = resid[i] + tmp[i];
    } else {
      for (size_t i = 0; i < resid.size(); ++i) resid[i] = resid[i] + dn[i];
    }
    if (d.dspine) {   // ds_bridge.cl's chain on resid's raw rows
      const uint32_t C = d.code, R3 = 3 * d.rank;
      std::vector<uint16_t> xn(size_t(M) * H), codes(size_t(M) * C), msg(size_t(M) * d.rank);
      for (uint32_t r = 0; r < M; ++r) rms[r] = bridge_in(&resid[size_t(r) * H], H, d.beps, &xn[size_t(r) * H]);
      if (l + 1 == d.layers) {   // ds_base: the raw rows x the final norm's weight (Reference: fp32)
        raw.resize(size_t(M) * H);
        for (uint32_t r = 0; r < M; ++r)
          for (uint32_t i = 0; i < H; ++i) {
            const float v = resid[size_t(r) * H + i] * w.final_norm[i];
            raw[size_t(r) * H + i] = eng ? rf(v) : v;
          }
      }
      auto widen = [](const std::vector<uint16_t>& b) {
        std::vector<float> f(b.size());
        for (size_t i = 0; i < b.size(); ++i) f[i] = bf(b[i]);
        return f;
      };
      std::vector<float> proj(size_t(M) * C), delta(size_t(M) * H);
      const std::vector<float> xnf = widen(xn);
      w.bread[l].apply(xn.data(), xnf.data(), M, proj.data());
      for (uint32_t r = 0; r < M; ++r) bridge_codes(&proj[size_t(r) * C], C, d.beps, &codes[size_t(r) * C]);
      packed.assign(size_t(M) * R3, 0.0f);
      const std::vector<float> cf = widen(codes);
      w.bpacked.apply(codes.data(), cf.data(), M, packed.data());
      bridge_message(packed.data(), &w.tsv[size_t(anchor_id) * 2 * d.rank], w.bbias.data(), M, d.rank, msg.data());
      const std::vector<float> mf = widen(msg);
      w.bwrite[l].apply(msg.data(), mf.data(), M, delta.data());
      const std::vector<float>& nw = l + 1 == d.layers ? w.final_norm : w.layers[l + 1].in_norm;
      for (uint32_t r = 0; r < M; ++r)
        bridge_out(&resid[size_t(r) * H], &delta[size_t(r) * H], rms[r], r, nw.data(), H, d.eps, &h[size_t(r) * H],
                   &x[size_t(r) * H]);
    }
    (void)eng;
  }
  if (!d.dspine) norm_rows(resid, w.final_norm);
  DraftOut out;
  out.hidden = h;
  // the head over rows 1..K (the engine runs rows 1..M-1; rows past K are never read)
  const uint32_t R = M - 1;
  std::vector<float> logits(size_t(R) * w.head.N);
  std::vector<float> hrows(h.begin() + H, h.end());
  w.head.apply(x.data() + H, hrows.data(), R, logits.data());
  std::vector<float> hid;
  if (v2) {
    hid.assign(size_t(M) * d.rank, 0.0f);
    w.sel.apply(x.data(), h.data(), M, hid.data());
  }
  uint32_t prev = anchor_id;
  for (uint32_t j = 0; j < K; ++j) {
    const std::vector<Cand> c = topk(&logits[size_t(j) * w.head.N], d.used, d.topk, d.out_mult, d.softcap);
    std::vector<uint32_t> cid(d.topk);
    std::vector<float> un(d.topk), s(d.topk);
    for (uint32_t i = 0; i < d.topk; ++i) {
      cid[i] = c[i].i;
      un[i] = c[i].v;
    }
    if (d.dspine) {   // the base logits: the candidates' head rows against raw x norm_w (df_rerank's order)
      for (uint32_t i = 0; i < d.topk; ++i) {
        const float* xr = &raw[size_t(1 + j) * H];
        float v = 0.0f;
        if (!w.head.f32.empty()) {
          for (uint32_t k = 0; k < H; ++k) v = v + w.head.f32[size_t(cid[i]) * H + k] * xr[k];
        } else {
          for (unsigned q = 0; q < 16; ++q) {
            float a = 0;
            for (uint32_t k = q; k < H; k += 16) a = a + float(w.head.i8[i8_index(H, w.head.N, k, cid[i])]) * xr[k];
            v = v + a;
          }
          v = v * w.head.scales[cid[i]];
        }
        un[i] = v;
      }
      dspine_scores(w.tsv.data(), w.tg.data(), d.rank, d.qs, prev, &packed[size_t(1 + j) * 3 * d.rank], w.bbias.data(),
                    rms[1 + j], cid.data(), un.data(), d.topk, s.data());
    } else if (v2) {
      edge_scores(w.pred.data(), w.succ.data(), d.rank, d.qs, prev, &hid[size_t(1 + j) * d.rank], cid.data(),
                  un.data(), d.topk, s.data());
    } else {
      s = un;
    }
    const uint32_t ch = choose(s.data(), cid.data(), d.topk, v2 || d.dspine ? T : 0.0f, seed, p + j);
    out.cand.insert(out.cand.end(), cid.begin(), cid.end());
    out.unary.insert(out.unary.end(), un.begin(), un.end());
    out.scores.insert(out.scores.end(), s.begin(), s.end());
    out.chosen.push_back(ch);
    out.ids.push_back(cid[ch]);
    prev = cid[ch];
  }
  return out;
}

// Cosine of two equal-length vectors (fp64).
inline double cosine(const float* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return aa == 0 && bb == 0 ? 1.0 : ab / std::sqrt(aa * bb);
}

}  // namespace dfref
