// pf_gemm (our DPAS GEMM on the L0 list) against a HOST fp64 reference at every shape the
// prefill walk will hand it. Only the LOGICAL rectangle (rows < M, cols < N) is
// compared: pf_gemm computes 256-padded rows and columns that the walk never reads. P·V's
// device K is the 256-padded depth; the extra P columns are exact +0.0 and add nothing.
//
// **The tolerance, derived.** bf16 x bf16 products are exact in fp32 (8-bit significands), so
// the device's only error is the fp32 accumulation of K exact products, in whatever order the
// DPAS walk takes. For ANY summation order that error is at most gamma_(K-1) x S, S = sum |a b|
// over the element's K terms (Higham, Accuracy and Stability §4.2), i.e. at most about K u S
// with u = 2^-24, and u S <= ulp32(S). The reference's own error (fp64 sums of the same exact
// products) is below 2^-40 S and is ignored. So, per element:
//   max-ulp  |got - ref| / ulp32(S) <= K                              (the worst case; gated)
// and over each case's compared rectangle:
//   cosine(got, ref) >= 0.999999                                       (gated)
// The cosine bar sits far outside the error's expected size - a random-walk accumulation
// error is ~sqrt(K) u relative, so 1 - cos ~ K u^2 < 1e-10 here - and far inside what a
// layout, offset or stride bug produces (cos near 0). The observed max-ulp is printed for the
// record. The host reference runs on a row sample of the big shapes (`sample_rows`: both
// ends of every 64-row block, so every 256-row tile boundary is in it) and every column.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "kernels/prefill/pf_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"

namespace {
using runtime::prefill::GemmBatch;
using runtime::prefill::pad256;
constexpr uint32_t kSlab = 1024, kHd = 256, kMaxLen = 16384, kGroup = 6;
constexpr size_t kStage = 64ul << 20;

std::vector<uint16_t> random_bf16(size_t n, uint32_t seed) {   // incompressible, magnitude in [1, 2), random sign
  std::mt19937 rng(seed);
  std::vector<uint16_t> v(n);
  for (auto& e : v) e = uint16_t(0x3F80u | (rng() & 0x007Fu)) ^ uint16_t((rng() & 1u) << 15);
  return v;
}
l0::Mem upload(l0::Context& ctx, const std::vector<uint16_t>& h) {
  l0::Mem m(ctx, l0::MemKind::Device, h.size() * 2);
  l0::CmdList::immediate(ctx).copy(m.ptr(), h.data(), h.size() * 2);
  return m;
}
std::vector<uint16_t> download16(l0::Context& ctx, const void* src, size_t elems) {
  std::vector<uint16_t> out(elems);
  l0::Mem stage(ctx, l0::MemKind::Host, std::min(kStage, elems * 2));
  for (size_t off = 0; off < elems * 2; off += kStage) {
    const size_t now = std::min(kStage, elems * 2 - off);
    l0::CmdList::immediate(ctx).copy(stage.ptr(), static_cast<const char*>(src) + off, now);
    std::memcpy(reinterpret_cast<char*>(out.data()) + off, stage.ptr(), now);
  }
  return out;
}
std::vector<float> download(l0::Context& ctx, const void* src, size_t elems) {
  std::vector<float> out(elems);
  l0::Mem stage(ctx, l0::MemKind::Host, std::min(kStage, elems * 4));
  for (size_t off = 0; off < elems * 4; off += kStage) {
    const size_t now = std::min(kStage, elems * 4 - off);
    l0::CmdList::immediate(ctx).copy(stage.ptr(), static_cast<const char*>(src) + off, now);
    std::memcpy(reinterpret_cast<char*>(out.data()) + off, stage.ptr(), now);
  }
  return out;
}
bool zero_either_sign(float v) {
  uint32_t u;
  std::memcpy(&u, &v, 4);
  return (u & 0x7FFFFFFFu) == 0;
}
// got[l][m][n] at got_index vs ref at ref_index over the logical rectangle.
struct Diff { size_t words = 0, sign_zero = 0, first = size_t(-1); };
Diff compare(const std::vector<float>& got, const std::vector<float>& ref, uint32_t L, uint32_t M,
             uint32_t N, size_t got_l, size_t got_m, size_t ref_l, size_t ref_m) {
  Diff d;
  for (uint32_t l = 0; l < L; ++l)
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t n = 0; n < N; ++n) {
        const size_t gi = l * got_l + size_t(m) * got_m + n, ri = l * ref_l + size_t(m) * ref_m + n;
        if (std::memcmp(&got[gi], &ref[ri], 4) == 0) continue;
        if (zero_either_sign(got[gi]) && zero_either_sign(ref[ri])) { ++d.sign_zero; continue; }
        if (d.words++ == 0) d.first = gi;
      }
  return d;
}
// The host reference's verdict for one case (see the file header's tolerance).
constexpr double kCosBar = 0.999999;
struct Tol {
  double dot = 0, g2 = 0, r2 = 0, max_ulp = 0;
  size_t n = 0;
  void add(float got, double ref, double S) {
    const double ulp = S > 0 ? std::ldexp(1.0, std::ilogb(S) - 23) : std::ldexp(1.0, -149);
    max_ulp = std::max(max_ulp, std::fabs(double(got) - ref) / ulp);
    dot += double(got) * ref;
    g2 += double(got) * double(got);
    r2 += ref * ref;
    ++n;
  }
};
void verdict(const char* what, const Tol& t, uint32_t K) {
  const double cos = t.dot / std::sqrt(t.g2 * t.r2);
  const bool ok = std::isfinite(cos) && cos >= kCosBar && t.max_ulp <= double(K);
  std::printf("  %-44s %s (cos %.9f, max %.1f ulp of sum|ab|, bar %u; %zu words)\n", what,
              ok ? "within" : "**OUTSIDE**", cos, t.max_ulp, K, t.n);
  CHECK(ok);
}
float f32(uint16_t h) { return common::bf16_to_f32(h); }
// Both ends of every 64-row block, and the last row: every 256-row tile boundary of pf_gemm is
// sampled. All rows when there are at most 64.
std::vector<uint32_t> sample_rows(uint32_t M) {
  std::vector<uint32_t> r;
  for (uint32_t m = 0; m < M; ++m)
    if (M <= 64 || m % 64 == 0 || m % 64 == 63 || m == M - 1) r.push_back(m);
  return r;
}

struct Dev {
  l0::Context ctx{0};
  runtime::prefill::Context cx{ctx};
  runtime::prefill::KernelCache kc{ctx};
};

// (a) one 1024-column slab of an int4 linear, written into a full-width C at column n0.
void slab_case(Dev& d, uint32_t M, uint32_t K, uint32_t Nfull) {
  const uint32_t Mp = pad256(M), n0 = kSlab;   // the SECOND slab: exercises the C offset
  const std::vector<uint16_t> a = random_bf16(size_t(Mp) * K, 11 + M + K);
  const std::vector<uint16_t> slab = random_bf16(size_t(K) * kSlab, 13 + Nfull);
  l0::Mem A = upload(d.ctx, a), B = upload(d.ctx, slab);
  l0::Mem Cpf(d.ctx, l0::MemKind::Device, size_t(Mp) * Nfull * 4);
  const GemmBatch pf{M, K, kSlab, 1, K, kSlab, Nfull, 0, 0, 0};
  runtime::prefill::gemm_l0(d.cx, d.kc, pf, A.as<uint16_t>(), B.as<uint16_t>(),
                            Cpf.as<float>() + n0, false);
  d.cx.wait();
  const std::vector<float> got = download(d.ctx, Cpf.ptr(), size_t(Mp) * Nfull);
  Tol t;
  std::vector<double> ref(kSlab), S(kSlab);
  for (uint32_t m : sample_rows(M)) {
    std::fill(ref.begin(), ref.end(), 0.0);
    std::fill(S.begin(), S.end(), 0.0);
    for (uint32_t k = 0; k < K; ++k) {
      const double av = f32(a[size_t(m) * K + k]);
      const uint16_t* b = &slab[size_t(k) * kSlab];
      for (uint32_t n = 0; n < kSlab; ++n) {
        const double p = av * f32(b[n]);
        ref[n] += p;
        S[n] += std::fabs(p);
      }
    }
    for (uint32_t n = 0; n < kSlab; ++n) t.add(got[size_t(m) * Nfull + n0 + n], ref[n], S[n]);
  }
  char name[96];
  std::snprintf(name, sizeof name, "slab M=%u K=%u N=%u @n0=%u", M, K, Nfull, n0);
  verdict(name, t, K);
}

// (d) The gate||up slab walk with `pf_silu_mul` fused into each slab
// GEMM's epilogue, against the unfused pair -- the same GEMM into fp32 `partials` followed
// by `pf_silu_mul` -- on the SAME operands. Device against device, and bitwise: a host
// reference would be grading the device's `exp` as well, which is not what is in question.
void silu_case(Dev& d, uint32_t M) {
  constexpr uint32_t kK = 5120, kN = 34816, kX = kN / 2;   // gate||up's own shape
  constexpr uint32_t kSiluChunk = 4096;
  const uint32_t Mp = pad256(M);
  const std::vector<uint16_t> a = random_bf16(size_t(Mp) * kK, 41 + M);
  // TWO slabs behind one [K][2048] buffer, alternated by slab index: B must not repeat
  // with a period the x-column mapping could hide an offset error inside.
  const std::vector<uint16_t> bb = random_bf16(size_t(kK) * 2 * kSlab, 43 + M);
  l0::Mem A = upload(d.ctx, a), B = upload(d.ctx, bb);
  l0::Mem Part(d.ctx, l0::MemKind::Device, size_t(Mp) * kN * 4);
  l0::Mem Xfused(d.ctx, l0::MemKind::Device, size_t(Mp) * kX * 2);
  l0::Mem Xref(d.ctx, l0::MemKind::Device, size_t(Mp) * kX * 2);
  for (uint32_t n0 = 0; n0 < kN; n0 += kSlab) {
    const uint16_t* bp = B.as<uint16_t>() + ((n0 / kSlab) & 1u) * kSlab;
    const GemmBatch plain{M, kK, kSlab, 1, kK, 2 * kSlab, kN, 0, 0, 0};
    runtime::prefill::gemm_l0(d.cx, d.kc, plain, A.as<uint16_t>(), bp,
                              Part.as<float>() + n0, false);
    const GemmBatch fused{M, kK, kSlab, 1, kK, 2 * kSlab, 0, 0, 0, 0};
    runtime::prefill::gemm_l0_silu(d.cx, d.kc, fused, A.as<uint16_t>(), bp,
                                   Xfused.as<uint16_t>() + n0 / 2, kX);
  }
  d.cx.launch(d.kc(kernels::pf_silu_mul_variant(kX), "pf_silu_mul"),
              (kX + kSiluChunk - 1) / kSiluChunk, M, 1,
              {runtime::prefill::PtrArg(Part.ptr()), runtime::prefill::PtrArg(Xref.ptr()),
               runtime::prefill::arg_val(M)});
  d.cx.wait();

  // Rows [M, pad256(M)) only exist on the fused side -- pf_silu_mul's grid is M rows --
  // and the walk never reads them, so the comparison is the logical rectangle.
  const std::vector<uint16_t> got = download16(d.ctx, Xfused.ptr(), size_t(Mp) * kX);
  const std::vector<uint16_t> want = download16(d.ctx, Xref.ptr(), size_t(Mp) * kX);
  size_t words = 0, first = size_t(-1);
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t k = 0; k < kX; ++k) {
      const size_t i = size_t(m) * kX + k;
      if (got[i] != want[i] && words++ == 0) first = i;
    }
  std::printf("  %-44s %s (%zu words differ, first %zu)\n",
              ("silu-fused gate||up M=" + std::to_string(M)).c_str(),
              words == 0 ? "bitwise" : "**DIFFERS**", words, first);
  CHECK_EQ(words, size_t(0));
}

// (e) gemm_l0 / gemm_l0_silu hand an untransposed one-batch GEMM of M <=
// kPfSmallMaxRows rows to pf_gemm_small (pf_small_tile), which must be pf_gemm bit for bit over
// the M rows - the same DPAS chain per accumulator. pf_gemm launched directly is the reference;
// two slabs (the second at a column offset) of a full-width output.
void small_case(Dev& d, uint32_t M, uint32_t K, bool silu) {
  using runtime::prefill::arg_val;
  using runtime::prefill::PtrArg;
  constexpr uint32_t kN = 2 * kSlab;
  const uint32_t Mp = pad256(M), ldc = silu ? kN / 2 : kN;
  const std::vector<uint16_t> a = random_bf16(size_t(Mp) * K, 51 + M + K);
  const std::vector<uint16_t> bb = random_bf16(size_t(K) * kN, 53 + M);
  l0::Mem A = upload(d.ctx, a), B = upload(d.ctx, bb);
  const size_t out_bytes = size_t(Mp) * ldc * (silu ? 2 : 4);
  l0::Mem Csm(d.ctx, l0::MemKind::Device, out_bytes), Cbig(d.ctx, l0::MemKind::Device, out_bytes);
  l0::Kernel& big = d.kc(silu ? kernels::pf_gemm_silu_variant() : kernels::pf_gemm_variant(false), "pf_gemm");
  for (uint32_t n0 = 0; n0 < kN; n0 += kSlab) {
    const uint16_t* bp = B.as<uint16_t>() + n0;   // [K][kN], the slab at column n0, ldb kN
    char* cs = static_cast<char*>(Csm.ptr()) + size_t(silu ? n0 / 2 * 2 : n0 * 4);
    char* cb = static_cast<char*>(Cbig.ptr()) + size_t(silu ? n0 / 2 * 2 : n0 * 4);
    const GemmBatch b{M, K, kSlab, 1, K, kN, silu ? 0u : kN, 0, 0, 0};
    if (silu)
      runtime::prefill::gemm_l0_silu(d.cx, d.kc, b, A.as<uint16_t>(), bp, reinterpret_cast<uint16_t*>(cs), ldc);
    else
      runtime::prefill::gemm_l0(d.cx, d.kc, b, A.as<uint16_t>(), bp, reinterpret_cast<float*>(cs), false);
    const uint32_t lda = K, ldb = kN;
    const uint64_t z = 0;
    if (silu)
      d.cx.launch(big, Mp / 256, kSlab / 256, 1,
                  {PtrArg(A.ptr()), PtrArg(bp), PtrArg(cb), arg_val(Mp), arg_val(K), arg_val(kSlab),
                   arg_val(lda), arg_val(ldb), arg_val(ldc), arg_val(z), arg_val(z), arg_val(z),
                   PtrArg(d.kc.silu_table(d.cx))});
    else
      d.cx.launch(big, Mp / 256, kSlab / 256, 1,
                  {PtrArg(A.ptr()), PtrArg(bp), PtrArg(cb), arg_val(Mp), arg_val(K), arg_val(kSlab),
                   arg_val(lda), arg_val(ldb), arg_val(ldc), arg_val(z), arg_val(z), arg_val(z)});
  }
  d.cx.wait();
  const size_t words = size_t(M) * ldc * (silu ? 2 : 4) / 4;
  const std::vector<float> got = download(d.ctx, Csm.ptr(), words), want = download(d.ctx, Cbig.ptr(), words);
  const size_t differ = std::memcmp(got.data(), want.data(), words * 4) == 0 ? 0 : [&] {
    size_t n = 0;
    for (size_t i = 0; i < words; ++i) n += std::memcmp(&got[i], &want[i], 4) != 0;
    return n;
  }();
  const runtime::prefill::PfSmallTile* t = runtime::prefill::pf_small_tile(M);
  char name[96];
  std::snprintf(name, sizeof name, "%s M=%u K=%u (tile %s)", silu ? "silu " : "plain", M, K,
                t ? kernels::pf_gemm_small_variant(t->na, t->nb, t->sn, silu).c_str() : "pf_gemm");
  std::printf("  %-60s %s (%zu of %zu words differ)\n", name, differ == 0 ? "bitwise" : "**DIFFERS**",
              differ, words);
  CHECK_EQ(differ, size_t(0));
}

// (f) an int4 linear of M <= kPfQ4MaxRows rows (kPfQ4SiluMaxRows with gate||up's
// SiLU epilogue) runs as pf_gemm_q4 (pf_q4_tile) - the int4 words converted in registers, one
// launch over the whole N - which must be the slab walk (pf_dequant_slab + gemm_l0 per 1024
// columns, linear_l0's) bit for bit over the M rows. Random words (every nibble) and positive f16
// scales, at Qwen3.8's (K, N, layout).
uint16_t f16_bits(float f) {   // positive normal values only (the scales)
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return uint16_t(((int((u >> 23) & 0xFF) - 112) << 10) | ((u >> 13) & 0x3FF));
}
void q4_case(Dev& d, uint32_t M, uint32_t K, uint32_t N, uint32_t layout, bool silu) {
  using runtime::prefill::arg_val;
  using runtime::prefill::PtrArg;
  const runtime::prefill::PfSmallTile* t = runtime::prefill::pf_q4_tile(M, silu);
  CHECK(t != nullptr);
  std::mt19937 rng(61 + M + K + N + layout);
  std::uniform_real_distribution<float> su(0.005f, 0.02f);
  const size_t w_u32 = layout == 0 ? size_t(K / 8) * N : size_t(N / 16) * (K / 64) * 136;
  std::vector<uint32_t> w(w_u32);
  for (uint32_t& v : w) v = rng();
  if (layout == 1)   // each tile's last 8 words are its 16 columns' f16 scales
    for (size_t i = 0; i < w_u32 / 136; ++i)
      for (uint32_t j = 0; j < 8; ++j)
        w[i * 136 + 128 + j] = uint32_t(f16_bits(su(rng))) | (uint32_t(f16_bits(su(rng))) << 16);
  std::vector<uint16_t> sc(layout == 0 ? size_t(K / 64) * N : 32);
  for (uint16_t& v : sc) v = f16_bits(su(rng));
  const uint32_t Mp = pad256(M), ldc = silu ? N / 2 : N;
  const std::vector<uint16_t> a = random_bf16(size_t(Mp) * K, 63 + M + K);
  l0::Mem A = upload(d.ctx, a), S = upload(d.ctx, sc), Slab(d.ctx, l0::MemKind::Device, size_t(K) * kSlab * 2);
  l0::Mem W(d.ctx, l0::MemKind::Device, w.size() * 4);
  l0::CmdList::immediate(d.ctx).copy(W.ptr(), w.data(), w.size() * 4);
  const size_t out_bytes = size_t(Mp) * ldc * (silu ? 2 : 4);
  l0::Mem Cq(d.ctx, l0::MemKind::Device, out_bytes), Cw(d.ctx, l0::MemKind::Device, out_bytes);
  const void* scales = layout == 0 ? S.ptr() : nullptr;
  l0::Kernel& dq = d.kc(kernels::pf_dequant_slab_variant(K, N, layout), "pf_dequant_slab");
  for (uint32_t n0 = 0; n0 < N; n0 += kSlab) {   // linear_l0's walk
    d.cx.launch(dq, kSlab / 16, K / 64, 1, {PtrArg(W.ptr()), PtrArg(scales), PtrArg(Slab.ptr()), arg_val(n0)});
    if (silu) {
      const GemmBatch b{M, K, kSlab, 1, K, kSlab, 0, 0, 0, 0};
      runtime::prefill::gemm_l0_silu(d.cx, d.kc, b, A.as<uint16_t>(), Slab.as<uint16_t>(),
                                     Cw.as<uint16_t>() + n0 / 2, ldc);
    } else {
      const GemmBatch b{M, K, kSlab, 1, K, kSlab, N, 0, 0, 0};
      runtime::prefill::gemm_l0(d.cx, d.kc, b, A.as<uint16_t>(), Slab.as<uint16_t>(), Cw.as<float>() + n0, false);
    }
  }
  runtime::prefill::gemm_q4(d.cx, d.kc, *t, layout, silu, M, K, N, A.as<uint16_t>(), K, W.ptr(), scales,
                            Cq.ptr(), ldc);
  d.cx.wait();
  const size_t words = size_t(M) * ldc * (silu ? 2 : 4) / 4;
  const std::vector<float> got = download(d.ctx, Cq.ptr(), words), want = download(d.ctx, Cw.ptr(), words);
  const size_t differ = std::memcmp(got.data(), want.data(), words * 4) == 0 ? 0 : [&] {
    size_t n = 0;
    for (size_t i = 0; i < words; ++i) n += std::memcmp(&got[i], &want[i], 4) != 0;
    return n;
  }();
  const std::string variant = silu && t->nb == 1
                                  ? kernels::pf_gemm_q4_slm_variant(t->na, t->sn)
                                  : kernels::pf_gemm_q4_variant(t->na, t->nb, t->sn, layout, silu);
  char name[144];
  std::snprintf(name, sizeof name, "%s M=%u K=%u N=%u L%u (%s)", silu ? "silu " : "plain", M, K, N, layout,
                variant.c_str());
  std::printf("  %-64s %s (%zu of %zu words differ)\n", name, differ == 0 ? "bitwise" : "**DIFFERS**",
              differ, words);
  CHECK_EQ(differ, size_t(0));
}

// (b) Q·K^T: 6 q-heads of kv group 1 against the K cache in place (transB), N = depth.
// (c) P·V: the same group's P against the V cache, K = depth (pf: padded to 256).
void attention_case(Dev& d, uint32_t C, uint32_t depth) {
  const uint32_t Mp = pad256(C), npad256 = pad256(depth);
  const uint32_t j = 1;      // kv group 1: a non-zero base offset on every operand
  const std::vector<uint16_t> q = random_bf16(size_t(Mp) * 24 * kHd, 21 + C + depth);
  const std::vector<uint16_t> kc = random_bf16(size_t(kMaxLen) * 4 * kHd, 23 + depth);
  const std::vector<uint16_t> vc = random_bf16(size_t(kMaxLen) * 4 * kHd, 29 + depth);
  std::vector<uint16_t> p = random_bf16(size_t(kGroup) * Mp * kMaxLen, 31 + C + depth);
  for (uint32_t l = 0; l < kGroup; ++l)          // P beyond the depth is exact +0.0
    for (uint32_t m = 0; m < Mp; ++m)
      std::fill(p.begin() + (size_t(l) * Mp + m) * kMaxLen + depth,
                p.begin() + (size_t(l) * Mp + m) * kMaxLen + kMaxLen, uint16_t(0));
  l0::Mem Q = upload(d.ctx, q), KC = upload(d.ctx, kc), VC = upload(d.ctx, vc), P = upload(d.ctx, p);
  const size_t s_pf = size_t(Mp) * kMaxLen;
  l0::Mem Spf(d.ctx, l0::MemKind::Device, size_t(kGroup) * s_pf * 4);
  const size_t o_pf = size_t(Mp) * kHd;
  l0::Mem Opf(d.ctx, l0::MemKind::Device, size_t(kGroup) * o_pf * 4);
  const uint16_t* qb = Q.as<uint16_t>() + size_t(j) * kGroup * kHd;
  const uint16_t* kb = KC.as<uint16_t>() + size_t(j) * kHd;
  const uint16_t* vb = VC.as<uint16_t>() + size_t(j) * kHd;

  GemmBatch qk_pf{C, kHd, depth, kGroup, 24 * kHd, 4 * kHd, kMaxLen, kHd, 0, s_pf};
  runtime::prefill::gemm_l0(d.cx, d.kc, qk_pf, qb, kb, Spf.as<float>(), true);
  GemmBatch pv_pf{C, npad256, kHd, kGroup, kMaxLen, 4 * kHd, kHd, s_pf, 0, o_pf};
  runtime::prefill::gemm_l0(d.cx, d.kc, pv_pf, P.as<uint16_t>(), vb, Opf.as<float>(), false);
  d.cx.wait();

  // The host reference over the same host operands: q row m of head l is
  // q[m][j*6 + l][:], the K / V cache row n of kv-head j is cache[n][j][:].
  const std::vector<float> s_got = download(d.ctx, Spf.ptr(), size_t(kGroup) * s_pf);
  const std::vector<float> o_got = download(d.ctx, Opf.ptr(), size_t(kGroup) * o_pf);
  Tol tq, tp;
  std::vector<double> ref(kHd), S(kHd);
  for (uint32_t l = 0; l < kGroup; ++l)
    for (uint32_t m : sample_rows(C)) {
      const uint16_t* qr = &q[size_t(m) * 24 * kHd + (size_t(j) * kGroup + l) * kHd];
      for (uint32_t n = 0; n < depth; ++n) {
        const uint16_t* kr = &kc[(size_t(n) * 4 + j) * kHd];
        double r = 0, s = 0;
        for (uint32_t e = 0; e < kHd; ++e) {
          const double x = double(f32(qr[e])) * f32(kr[e]);
          r += x;
          s += std::fabs(x);
        }
        tq.add(s_got[l * s_pf + size_t(m) * kMaxLen + n], r, s);
      }
      std::fill(ref.begin(), ref.end(), 0.0);
      std::fill(S.begin(), S.end(), 0.0);
      const uint16_t* pr = &p[(size_t(l) * Mp + m) * kMaxLen];
      for (uint32_t n = 0; n < depth; ++n) {
        const double pv = f32(pr[n]);
        const uint16_t* vr = &vc[(size_t(n) * 4 + j) * kHd];
        for (uint32_t e = 0; e < kHd; ++e) {
          const double x = pv * f32(vr[e]);
          ref[e] += x;
          S[e] += std::fabs(x);
        }
      }
      for (uint32_t e = 0; e < kHd; ++e) tp.add(o_got[l * o_pf + size_t(m) * kHd + e], ref[e], S[e]);
    }
  char name[96];
  std::snprintf(name, sizeof name, "QK^T C=%u depth=%u (transB)", C, depth);
  verdict(name, tq, kHd);
  std::snprintf(name, sizeof name, "PV   C=%u depth=%u (K padded %u)", C, depth, npad256);
  verdict(name, tp, npad256);

  // Determinism: the same launch twice is bitwise, for BOTH variants -- pf_gemm_T1
  // (transB, QK^T above) and pf_gemm_T0 (untransposed, every linear and this P·V call).
  // Each check is restricted to the rectangle gemm_l0 actually writes, never to the
  // full pitched buffer: an unwritten tail holds each allocation's own unrelated
  // leftover device memory, not kernel output, and comparing past what either launch
  // wrote would memcmp that leftover instead.

  // T1: Mp rows x npad256 columns per batch entry (qk_pf's N is padded to npad256, same
  // as PV's K padding above); ldc = kMaxLen leaves every column beyond npad256 untouched.
  l0::Mem S2(d.ctx, l0::MemKind::Device, size_t(kGroup) * s_pf * 4);
  runtime::prefill::gemm_l0(d.cx, d.kc, qk_pf, qb, kb, S2.as<float>(), true);
  d.cx.wait();
  const std::vector<float> s1 = download(d.ctx, Spf.ptr(), size_t(kGroup) * s_pf);
  const std::vector<float> s2 = download(d.ctx, S2.ptr(), size_t(kGroup) * s_pf);
  const Diff dd = compare(s1, s2, kGroup, Mp, npad256, s_pf, kMaxLen, s_pf, kMaxLen);
  CHECK_EQ(dd.words, size_t(0));
  CHECK_EQ(dd.sign_zero, size_t(0));

  // T0: Mp rows x kHd columns per batch entry, pitch kHd -- pv_pf's N = kHd is already a
  // multiple of 256, so gemm_l0 does not pad it and this is exactly Opf's full extent.
  l0::Mem O2(d.ctx, l0::MemKind::Device, size_t(kGroup) * o_pf * 4);
  runtime::prefill::gemm_l0(d.cx, d.kc, pv_pf, P.as<uint16_t>(), vb, O2.as<float>(), false);
  d.cx.wait();
  const std::vector<float> o1 = download(d.ctx, Opf.ptr(), size_t(kGroup) * o_pf);
  const std::vector<float> o2 = download(d.ctx, O2.ptr(), size_t(kGroup) * o_pf);
  const Diff od = compare(o1, o2, kGroup, Mp, kHd, o_pf, kHd, o_pf, kHd);
  CHECK_EQ(od.words, size_t(0));
  CHECK_EQ(od.sign_zero, size_t(0));
}
}  // namespace

int main() {
  Dev d;
  // The gate||up fused path above 192 rows retains every slab-walk word,
  // including partial row tiles and the 320-row endpoint. Larger chunks keep the slab.
  std::puts("pf_gemm_q4's 193-320-row SiLU range vs the slab walk, bitwise:");
  for (uint32_t M : {300u, 193u, 224u, 237u, 240u, 241u, 248u, 250u, 256u, 257u, 288u, 319u, 320u})
    q4_case(d, M, 5120, 34816, 0, true);
  for (uint32_t M : {321u, 352u, 384u}) CHECK(runtime::prefill::pf_q4_tile(M, true) == nullptr);
  std::puts("pf_gemm vs a host fp64 reference over the logical rectangle (cos and max-ulp bars):");
  // The brief's heterogeneous braced list of pairs will not deduce
  // under -Werror, so this is a typed array of the same five cells instead.
  const std::pair<uint32_t, uint32_t> shapes[] = {{5120, 16384}, {6144, 5120}, {5120, 34816},
                                                   {17408, 5120}, {5120, 14336}};
  for (const auto& [K, N] : shapes)
    for (uint32_t M : {2048u, 772u, 40u}) slab_case(d, M, K, N);
  for (uint32_t depth : {64u, 1000u, 4096u, 16384u})
    for (uint32_t C : {2048u, 40u}) attention_case(d, C, depth);
  std::puts("pf_gemm's fused SiLU epilogue vs the GEMM + pf_silu_mul pair, bitwise:");
  for (uint32_t M : {2048u, 772u}) silu_case(d, M);
  std::puts("pf_gemm_small (gemm_l0 at M <= kPfSmallMaxRows) vs pf_gemm, bitwise over the M rows:");
  for (uint32_t M : {1u, 16u, 54u, 256u, 772u, 896u, 897u, 1024u, 1025u})
    for (bool silu : {false, true}) small_case(d, M, 5120, silu);
  for (uint32_t M : {9u, 200u, 1000u}) small_case(d, M, 17408, false);
  small_case(d, 1024, 10240, false);   // Flash-Next's HC down||inject at half a chunk (its rows split over two cards)
  std::puts("pf_gemm_q4 (linear_l0 at M <= kPfQ4MaxRows) vs the slab walk, bitwise over the M rows:");
  for (uint32_t M : {1u, 8u, 9u, 32u, 33u, 54u, 128u, 192u, 384u}) {
    q4_case(d, M, 5120, 34816, 0, false);
    q4_case(d, M, 5120, 16384, 1, false);
  }
  for (uint32_t M : {1u, 16u, 200u}) q4_case(d, M, 17408, 5120, 0, false);
  for (uint32_t M : {1u, 8u, 9u, 54u, 192u}) q4_case(d, M, 5120, 34816, 0, true);
  // Qwen4-35B-A3B's and Flash-Next's mixer linears (one card, a tp card), which a short prompt chunk runs as pf_gemm_q4
  // (runtime::qwen4exp::pf_q4_direct), and the hyper-connections' K (the up's 512 / 640, the down's 8192) on
  // pf_gemm_small at a short chunk's rows
  const std::pair<uint32_t, uint32_t> mixers[] = {{2048, 12288}, {2048, 9216}, {4096, 2048}, {2048, 6144},
                                                  {2048, 2048},  {2560, 16384}, {2560, 13312}, {2560, 8192},
                                                  {3072, 5120}};
  for (const auto& [K, N] : mixers)
    for (uint32_t M : {33u, 64u, 103u, 128u, 192u, 256u, 384u}) q4_case(d, M, K, N, 0, false);
  for (uint32_t K : {512u, 640u, 8192u})
    for (uint32_t M : {16u, 48u, 80u, 103u, 256u}) small_case(d, M, K, false);
  std::puts("pf_gemm_test OK");
  return 0;
}
