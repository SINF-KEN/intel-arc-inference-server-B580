// Muse Glimmer 1.5's linears on the card against the release's weight format (common/fq4.h Fq4Packed: the packed
// 4-bit codes, w = bf16((q + offset) x scale) a group of 256), through the loader's device layout
// (loader::muse_repack_rows), at every shape the engines launch on one card and on a card of two:
//
//   muse_sm_fq4        the plain step, the verify lists and the drafter (four builds: the K split of 3 or 4, the form
//                      for up to 8 rows and the one for more)
//   muse_sm_bf16       the drafter's bf16 projections (K 6656, N 1664 and 256)
//   muse_pf_gemm_fq4   `l0` chunks of up to 320 rows
//   muse_dequant       the bf16 weights of the longer `l0` chunks' GEMM
//   muse_pf_gemm_w4a8  `l0-int8`
//
// Two kinds of input take the fp32 accumulation's order out of the result, so the bytes are fixed:
//   - one value a row: every other activation is 0, so the output is one weight times one activation, exact in fp32.
//     That reads each weight out through the kernel: its code's nibble, its group's scale and offset (the smallest
//     and the largest fp16 scales and offsets outside [-15, 0] among them) and its rounding to bf16, at the first and
//     last k, around every group edge and around the kernel's K splits.
//   - whole numbers: codes with whole offsets and power-of-two scales against small whole activations. Every partial
//     sum is an integer below 2^24 (certified per output by muse_kref's dot rule on the host), so any order gives the
//     same fp32 word and a dropped or doubled k shows.
// muse_pf_gemm_w4a8 is the opt-in pass that sums codes as integers and scales a group once: on whole numbers it is
// exact too; on a checkpoint's fractional offsets its output is held to the real value within the rounding its
// operations can make, (2 G + 3) x 2^-24 of the sum of the groups' terms (G groups: one rounded (o + 8) x s and two
// fused multiply-adds a group, one multiply by the row scale), then one rounding to bf16.
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/muse_kref.h"
#include "loader/muse15_layout.h"
#include "loader/muse15_repack.h"

namespace {
using namespace muse_kref;
constexpr uint8_t kFill = 0xA5;
std::mt19937 rng(2407);

// A linear in the release's layout: codes [N][K/2] u8, fp16 scale and offset [N][K/256].
struct Src {
  uint32_t K, N;
  bool whole;   // whole offsets and power-of-two scales
  std::vector<uint8_t> codes;
  std::vector<uint16_t> scale, offset;
  common::Fq4Packed view() const { return {K, N, codes.data(), scale.data(), offset.data()}; }
  // (q + o) x s as an integer (a whole linear only)
  int whole_at(uint32_t n, uint32_t k) const {
    const size_t g = size_t(n) * (K / 256) + k / 256;
    return int((float(view().code(n, k)) + f16_to_f32(offset[g])) * f16_to_f32(scale[g]));
  }
};
Src make_src(uint32_t K, uint32_t N, bool whole) {
  Src s{K, N, whole, std::vector<uint8_t>(size_t(N) * K / 2), {}, {}};
  std::mt19937_64 r64(rng());
  for (size_t i = 0; i < s.codes.size(); i += 8) {
    const uint64_t r = r64();
    std::memcpy(&s.codes[i], &r, std::min<size_t>(8, s.codes.size() - i));
  }
  std::uniform_real_distribution<float> sc(2e-3f, 2e-2f), of(-15.0f, 0.0f);
  const uint32_t G = K / 256;
  s.scale.resize(size_t(N) * G);
  s.offset.resize(s.scale.size());
  for (uint32_t n = 0; n < N; ++n)
    for (uint32_t g = 0; g < G; ++g) {
      const size_t i = size_t(n) * G + g;
      if (whole) {
        s.scale[i] = f32_to_f16_rne((n + g) % 3 ? 1.0f : 2.0f);
        s.offset[i] = f32_to_f16_rne((n + 2 * g) % 5 ? -8.0f : -7.0f);
        continue;
      }
      s.scale[i] = f32_to_f16_rne(sc(r64));
      s.offset[i] = f32_to_f16_rne(of(r64));
      switch ((n * 7 + g) % 61) {   // the format's edges, in some groups of every column block
        case 0: s.scale[i] = 0x0001; break;                     // 2^-24, the smallest scale
        case 1: s.scale[i] = 0x7BFF; break;                     // 65504, the largest
        case 2: s.offset[i] = 0; break;
        case 3: s.offset[i] = f32_to_f16_rne(-15.0f); break;
        case 4: s.offset[i] = f32_to_f16_rne(3.25f); break;     // outside [-15, 0]
        case 5: s.offset[i] = f32_to_f16_rne(-100.5f); break;
        default: break;
      }
    }
  return s;
}
struct OnCard {
  void *codes, *scale, *offset;
};
OnCard upload(Dev& dev, const Src& s) {
  loader::MuseHostLinear lin;
  loader::muse_linear_init(s.K, s.N, lin);
  loader::muse_repack_rows(s.view(), s.N, 0, lin);
  return {dev.up(lin.codes), dev.up(lin.scale), dev.up(lin.offset)};
}
// The k of the one-value rows: the first and last, around every 8 / 16 / 32 / 64 / 128 / 256 edge near both ends and
// the middle, around the splits of K in 3 and in 4 parts of 128-k pairs, and some drawn.
std::vector<uint32_t> probe_ks(uint32_t K, size_t want) {
  std::vector<uint32_t> ks = {0, 1, 7, 8, 15, 16, 31, 32, 63, 64, 127, 128, 255, 256, 257, 511, 512};
  for (uint32_t e : {8u, 16u, 32u, 64u, 128u, 256u}) {
    ks.push_back(K - e - 1);
    ks.push_back(K - e);
    ks.push_back(K / 2 / e * e - 1);
    ks.push_back(K / 2 / e * e);
  }
  ks.push_back(K - 1);
  const uint32_t pairs = K / 128;
  for (uint32_t parts : {3u, 4u})
    for (uint32_t i = 1; i < parts; ++i) {
      ks.push_back(pairs * i / parts * 128 - 1);
      ks.push_back(pairs * i / parts * 128);
    }
  while (ks.size() < want) ks.push_back(rng() % K);
  return ks;
}
// The one value a row holds: bf16 words of both signs and far-apart exponents.
float probe_value(size_t i) {
  static const uint16_t w[] = {0x3F80, 0xBF00, 0x40FF, 0x3580, 0xC700, 0x3E55, 0xBDAA, 0x4148};
  return bf16_to_f32(w[i % 8]);
}
// Columns for the dense checks: at most about `most`, an odd step so every lane of a column block is met.
std::vector<uint32_t> some_columns(uint32_t N, uint32_t most) {
  const uint32_t step = std::max(1u, N / most) | 1u;
  std::vector<uint32_t> c;
  for (uint32_t n = 0; n < N; n += step) c.push_back(n);
  if (c.back() != N - 1) c.push_back(N - 1);
  return c;
}

// ---------------------------------------------------------------------------------------------------------------

struct SmShape {
  uint32_t K, N;
  bool ks3;
  const char* name;
};
l0::Kernel sm_kernel(l0::Module& m8, l0::Module& m16, const SmShape& sh, const OnCard& w, void* x, void* c,
                     uint32_t M) {
  l0::Kernel k = (M <= 8 ? m8 : m16).kernel("muse_sm_fq4");
  k.group_size(sh.ks3 ? 48u : 64u);
  k.arg_ptr(0, x);
  k.arg_ptr(1, w.codes);
  k.arg_ptr(2, w.scale);
  k.arg_ptr(3, w.offset);
  k.arg_ptr(4, c);
  k.arg(5, M);
  k.arg(6, sh.K);
  k.arg(7, sh.N);
  k.arg(8, uint32_t(0));
  k.arg(9, sh.N);
  return k;
}
void sm_fq4(Dev& dev, const SmShape& sh, Tally& t) {
  const std::string tag = std::string("muse_sm_fq4 ") + sh.name;
  l0::Module m8(dev.ctx, kernels::path(sh.ks3 ? "muse_sm_fq4_KS3_M8" : "muse_sm_fq4_M8"));
  l0::Module m16(dev.ctx, kernels::path(sh.ks3 ? "muse_sm_fq4_KS3_M16" : "muse_sm_fq4"));
  void* d_x = dev.alloc(size_t(16) * sh.K * 2);
  void* d_c = dev.alloc(size_t(16) * sh.N * 4);
  {
    // one value a row, lists of every size the engine's two forms take
    const Src src = make_src(sh.K, sh.N, false);
    const OnCard w = upload(dev, src);
    const common::Fq4Packed f = src.view();
    const std::vector<uint32_t> ks = probe_ks(sh.K, 80);
    size_t at = 0, bad = 0, total = 0;
    for (const uint32_t M : {16u, 16u, 16u, 8u, 8u, 1u, 2u, 3u, 5u, 9u, 13u, 16u}) {
      std::vector<uint16_t> x(size_t(M) * sh.K, 0);
      std::vector<uint32_t> k_of(M);
      std::vector<float> v_of(M);
      for (uint32_t r = 0; r < M; ++r, ++at) {
        k_of[r] = ks[at % ks.size()];
        v_of[r] = probe_value(at);
        x[size_t(r) * sh.K + k_of[r]] = f32_to_bf16(v_of[r]);
      }
      dev.put(d_x, x);
      dev.imm.fill(d_c, 0xA5A5A5A5u, size_t(16) * sh.N * 4);
      l0::Kernel k = sm_kernel(m8, m16, sh, w, d_x, d_c, M);
      dev.run(k, sh.N / 16);
      const auto got = dev.down<float>(d_c, size_t(M) * sh.N);
      for (uint32_t r = 0; r < M; ++r)
        for (uint32_t n = 0; n < sh.N; ++n) {
          const float want = bf16_to_f32(f.bf16_at(n, k_of[r])) * v_of[r];
          if (got[size_t(r) * sh.N + n] != want && bad++ < 4)
            std::fprintf(stderr, "%s: %u rows, k %u, column %u: card %.9g, the weight gives %.9g\n", tag.c_str(), M,
                         k_of[r], n, double(got[size_t(r) * sh.N + n]), double(want));
        }
      total += size_t(M) * sh.N;
    }
    t.fail(tag + " one value a row", bad, total);
    dev.release();
    d_x = dev.alloc(size_t(16) * sh.K * 2);
    d_c = dev.alloc(size_t(16) * sh.N * 4);
  }
  if (sh.N > 50000) return;   // the head's columns are the other linears' kernel at the same K
  {
    // whole numbers: 16 rows of activations c x 2^e, |c| <= 31
    const Src src = make_src(sh.K, sh.N, true);
    const OnCard w = upload(dev, src);
    std::uniform_int_distribution<int> uc(-31, 31);
    std::vector<int8_t> c(size_t(16) * sh.K);
    for (auto& v : c) v = int8_t(uc(rng));
    std::vector<uint16_t> x(c.size());
    for (uint32_t r = 0; r < 16; ++r)
      for (uint32_t k = 0; k < sh.K; ++k)
        x[size_t(r) * sh.K + k] = f32_to_bf16(std::ldexp(float(c[size_t(r) * sh.K + k]), int(r % 5) - 2));
    const std::vector<uint32_t> cols = some_columns(sh.N, 1024);
    std::vector<std::vector<int>> wi(cols.size(), std::vector<int>(sh.K));
    for (size_t j = 0; j < cols.size(); ++j)
      for (uint32_t k = 0; k < sh.K; ++k) wi[j][k] = src.whole_at(cols[j], k);
    size_t bad = 0, total = 0, sure = 0;
    for (const uint32_t M : {16u, 9u, 8u, 5u, 1u}) {
      dev.put(d_x, std::vector<uint16_t>(x.begin(), x.begin() + size_t(M) * sh.K));
      l0::Kernel k = sm_kernel(m8, m16, sh, w, d_x, d_c, M);
      dev.run(k, sh.N / 16);
      const auto got = dev.down<float>(d_c, size_t(M) * sh.N);
      for (uint32_t r = 0; r < M; ++r)
        for (size_t j = 0; j < cols.size(); ++j) {
          long long sum = 0, sum_abs = 0;
          for (uint32_t k = 0; k < sh.K; ++k) {
            const int p = int(c[size_t(r) * sh.K + k]) * wi[j][k];
            sum += p;
            sum_abs += std::abs(p);
          }
          ++total;
          if (sum_abs >= (1 << 24)) continue;   // not certified: some order could round
          ++sure;
          const float want = std::ldexp(float(sum), int(r % 5) - 2);
          if (got[size_t(r) * sh.N + cols[j]] != want && bad++ < 4)
            std::fprintf(stderr, "%s: %u rows, row %u, column %u: card %.9g, the sum is %.9g\n", tag.c_str(), M, r,
                         cols[j], double(got[size_t(r) * sh.N + cols[j]]), double(want));
        }
    }
    std::printf("%s: %zu of %zu whole-number outputs certified exact\n", tag.c_str(), sure, total);
    CHECK(sure * 10 >= total * 9);
    t.fail(tag + " whole numbers", bad, sure);
    dev.release();
  }
}

// The drafter's bf16 projections: B bf16 [K][N].
void sm_bf16(Dev& dev, uint32_t K, uint32_t N, Tally& t) {
  const std::string tag = "muse_sm_bf16 N " + std::to_string(N);
  l0::Module mod(dev.ctx, kernels::path("muse_sm_fq4"));
  std::vector<uint16_t> b(size_t(K) * N);
  std::normal_distribution<float> nd(0.0f, 0.05f);
  for (size_t i = 0; i < b.size(); ++i) b[i] = i < 65536 ? f32_to_bf16(nd(rng)) : uint16_t(b[i - 65536] ^ 0x8000);
  void* d_b = dev.up(b);
  void* d_x = dev.alloc(size_t(16) * K * 2);
  void* d_c = dev.alloc(size_t(16) * N * 4);
  auto run = [&](const std::vector<uint16_t>& x, uint32_t M, void* bw) {
    dev.put(d_x, x);
    dev.imm.fill(d_c, 0xA5A5A5A5u, size_t(16) * N * 4);
    l0::Kernel k = mod.kernel("muse_sm_bf16");
    k.group_size(64);
    k.arg_ptr(0, d_x);
    k.arg_ptr(1, bw);
    k.arg_ptr(2, d_c);
    k.arg(3, M);
    k.arg(4, K);
    k.arg(5, N);
    dev.run(k, N / 16);
    return dev.down<float>(d_c, size_t(M) * N);
  };
  const std::vector<uint32_t> ks = probe_ks(K, 64);
  size_t at = 0, bad = 0, total = 0;
  for (const uint32_t M : {16u, 16u, 16u, 8u, 9u, 7u, 1u, 2u}) {
    std::vector<uint16_t> x(size_t(M) * K, 0);
    std::vector<uint32_t> k_of(M);
    std::vector<float> v_of(M);
    for (uint32_t r = 0; r < M; ++r, ++at) {
      k_of[r] = ks[at % ks.size()];
      v_of[r] = probe_value(at);
      x[size_t(r) * K + k_of[r]] = f32_to_bf16(v_of[r]);
    }
    const auto got = run(x, M, d_b);
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t n = 0; n < N; ++n)
        bad += got[size_t(r) * N + n] != bf16_to_f32(b[size_t(k_of[r]) * N + n]) * v_of[r];
    total += size_t(M) * N;
  }
  t.fail(tag + " one value a row", bad, total);
  // whole numbers on both sides
  std::uniform_int_distribution<int> uw(-8, 8), uc(-31, 31);
  std::vector<int> wi(size_t(K) * N), ci(size_t(16) * K);
  std::vector<uint16_t> bw(wi.size()), x(ci.size());
  for (size_t i = 0; i < wi.size(); ++i) {
    wi[i] = uw(rng);
    bw[i] = f32_to_bf16(float(wi[i]));
  }
  for (size_t i = 0; i < ci.size(); ++i) {
    ci[i] = uc(rng);
    x[i] = f32_to_bf16(float(ci[i]));
  }
  void* d_bw = dev.up(bw);
  bad = total = 0;
  for (const uint32_t M : {16u, 9u, 8u, 1u}) {
    const auto got = run(std::vector<uint16_t>(x.begin(), x.begin() + size_t(M) * K), M, d_bw);
    for (uint32_t r = 0; r < M; ++r)
      for (uint32_t n = 0; n < N; ++n) {
        long long sum = 0, sum_abs = 0;
        for (uint32_t k = 0; k < K; ++k) {
          const int p = ci[size_t(r) * K + k] * wi[size_t(k) * N + n];
          sum += p;
          sum_abs += std::abs(p);
        }
        CHECK(sum_abs < (1 << 24));
        bad += got[size_t(r) * N + n] != float(sum);
        ++total;
      }
  }
  t.fail(tag + " whole numbers", bad, total);
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------

struct PfShape {
  uint32_t K, N;
  const char* name;
};
void pf_gemm_fq4(Dev& dev, const PfShape& sh, Tally& t) {
  const std::string tag = std::string("muse_pf_gemm_fq4 ") + sh.name;
  l0::Module mod(dev.ctx, kernels::path("muse_pf_gemm_fq4_A8_B1_S4"));
  auto run = [&](const std::vector<uint16_t>& x, uint32_t M, const OnCard& w) {
    void* d_c = dev.filled(size_t(M) * sh.N * 2, kFill);
    l0::Kernel k = mod.kernel("muse_pf_gemm_fq4");
    k.group_size(64);
    k.arg_ptr(0, dev.up(x));
    k.arg_ptr(1, w.codes);
    k.arg_ptr(2, w.scale);
    k.arg_ptr(3, w.offset);
    k.arg_ptr(4, d_c);
    k.arg(5, M);
    k.arg(6, sh.K);
    k.arg(7, sh.N);
    k.arg(8, sh.K);
    k.arg(9, sh.N);
    dev.run(k, (M + 63) / 64, sh.N / 64);
    return dev.down<uint16_t>(d_c, size_t(M) * sh.N);
  };
  {
    const Src src = make_src(sh.K, sh.N, false);
    const OnCard w = upload(dev, src);
    const common::Fq4Packed f = src.view();
    size_t bad = 0, total = 0;
    // whole work-groups of 64 rows, as the engine launches a chunk, and a last one that is not full
    for (const uint32_t M : {64u, 128u, 192u, 256u, 320u, 384u, 448u, 512u, 200u, 300u, 450u}) {
      const std::vector<uint32_t> ks = probe_ks(sh.K, M);
      std::vector<uint16_t> x(size_t(M) * sh.K, 0);
      for (uint32_t r = 0; r < M; ++r) x[size_t(r) * sh.K + ks[r]] = f32_to_bf16(probe_value(r));
      const auto got = run(x, M, w);
      for (uint32_t r = 0; r < M; ++r)
        for (uint32_t n = 0; n < sh.N; ++n) {
          const uint16_t want = f32_to_bf16(bf16_to_f32(f.bf16_at(n, ks[r])) * probe_value(r));
          const uint16_t g = got[size_t(r) * sh.N + n];
          bad += !(g == want || ((g | want) & 0x7FFF) == 0);
        }
      total += size_t(M) * sh.N;
    }
    t.fail(tag + " one value a row", bad, total);
    dev.release();
  }
  {
    const Src src = make_src(sh.K, sh.N, true);
    const OnCard w = upload(dev, src);
    std::uniform_int_distribution<int> uc(-31, 31);
    size_t bad = 0, sure = 0, all = 0;
    for (const uint32_t M : {64u, 320u, 512u}) {
      std::vector<int8_t> c(size_t(M) * sh.K);
      for (auto& v : c) v = int8_t(uc(rng));
      std::vector<uint16_t> x(c.size());
      for (size_t i = 0; i < c.size(); ++i) x[i] = f32_to_bf16(float(c[i]));
      const auto got = run(x, M, w);
      const std::vector<uint32_t> cols = some_columns(sh.N, 256);
      all += cols.size() * M;
      for (uint32_t n : cols) {
        std::vector<int> wi(sh.K);
        for (uint32_t k = 0; k < sh.K; ++k) wi[k] = src.whole_at(n, k);
        for (uint32_t r = 0; r < M; ++r) {
          long long sum = 0, sum_abs = 0;
          for (uint32_t k = 0; k < sh.K; ++k) {
            const int p = int(c[size_t(r) * sh.K + k]) * wi[k];
            sum += p;
            sum_abs += std::abs(p);
          }
          if (sum_abs >= (1 << 24)) continue;
          ++sure;
          const uint16_t want = f32_to_bf16(float(sum)), g = got[size_t(r) * sh.N + n];
          bad += !(g == want || ((g | want) & 0x7FFF) == 0);
        }
      }
    }
    CHECK(sure * 10 >= all * 9);
    t.fail(tag + " whole numbers", bad, sure);
    dev.release();
  }
}

// muse_dequant: every weight of the linear as bf16 [K][N].
void dequant(Dev& dev, const PfShape& sh, const char* bin, Tally& t) {
  const Src src = make_src(sh.K, sh.N, false);
  const OnCard w = upload(dev, src);
  const common::Fq4Packed f = src.view();
  void* d_w = dev.filled(size_t(sh.K) * sh.N * 2 + 64, kFill);
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Kernel k = mod.kernel("muse_dequant");
  k.group_size(256);
  k.arg_ptr(0, w.codes);
  k.arg_ptr(1, w.scale);
  k.arg_ptr(2, w.offset);
  k.arg_ptr(3, d_w);
  k.arg(4, sh.K);
  k.arg(5, sh.N);
  dev.run(k, sh.N / 256, sh.K / 8);
  const auto got = dev.down<uint16_t>(d_w, size_t(sh.K) * sh.N + 32);
  size_t bad = 0;
  for (uint32_t kk = 0; kk < sh.K; ++kk)
    for (uint32_t n = 0; n < sh.N; ++n) {
      const uint16_t want = f.bf16_at(n, kk), g = got[size_t(kk) * sh.N + n];
      bad += !(g == want || ((g | want) & 0x7FFF) == 0);
    }
  for (size_t i = size_t(sh.K) * sh.N; i < got.size(); ++i) bad += got[i] != 0xA5A5;
  t.fail(std::string("muse_dequant ") + sh.name, bad, size_t(sh.K) * sh.N);
  dev.release();
}

// The int8 pass: codes int8 [M][K], the row scale xs [M], each group's sum of codes xsum [K/256][M].
void pf_gemm_w4a8(Dev& dev, const PfShape& sh, uint32_t M, bool whole, Tally& t) {
  const std::string tag = std::string("muse_pf_gemm_w4a8 ") + sh.name + ", " + std::to_string(M) + " rows" +
                          (whole ? ", whole numbers" : "");
  const uint32_t G = sh.K / 256;
  const Src src = make_src(sh.K, sh.N, whole);
  const OnCard w = upload(dev, src);
  const common::Fq4Packed f = src.view();
  // rows: the first 32 dense (every code drawn), the rest one code a row
  const uint32_t dense = std::min(M, 32u);
  const std::vector<uint32_t> ks = probe_ks(sh.K, M);
  std::vector<int8_t> c(size_t(M) * sh.K, 0);
  std::uniform_int_distribution<int> uc(whole ? -15 : -127, whole ? 15 : 127);
  for (size_t i = 0; i < size_t(dense) * sh.K; ++i) c[i] = int8_t(uc(rng));
  const int ones[6] = {127, -127, 1, -1, 64, -3};
  for (uint32_t m = dense; m < M; ++m) c[size_t(m) * sh.K + ks[m]] = int8_t(ones[m % 6]);
  std::vector<float> xs(M), xsum(size_t(G) * M, 0.0f);
  std::uniform_real_distribution<float> us(1e-3f, 5e-2f);
  for (uint32_t m = 0; m < M; ++m) {
    xs[m] = whole ? 0x1p-7f : f16r(us(rng));   // an activation scale is an fp16 value
    for (uint32_t g = 0; g < G; ++g) {
      int s = 0;
      for (uint32_t j = 0; j < 256; ++j) s += c[size_t(m) * sh.K + g * 256 + j];
      xsum[size_t(g) * M + m] = float(s);
    }
  }
  void* d_c = dev.filled(size_t(M) * sh.N * 2, kFill);
  l0::Module mod(dev.ctx, kernels::path("muse_pf_gemm_w4a8_RG8"));
  l0::Kernel k = mod.kernel("muse_pf_gemm_w4a8");
  k.group_size(512);
  k.arg_ptr(0, dev.up(c));
  k.arg_ptr(1, dev.up(xs));
  k.arg_ptr(2, dev.up(xsum));
  k.arg_ptr(3, w.codes);
  k.arg_ptr(4, w.scale);
  k.arg_ptr(5, w.offset);
  k.arg_ptr(6, d_c);
  k.arg(7, M);
  k.arg(8, sh.K);
  k.arg(9, sh.N);
  k.arg(10, sh.N);
  dev.run(k, M / 128, sh.N / 256);
  const auto got = dev.down<uint16_t>(d_c, size_t(M) * sh.N);
  // one output: the real value sum_g (sum_k c q + o sum_k c) s, and the sum of the groups' terms as the kernel forms
  // them, |xsum (o + 8) s| + |(sum_k c (q - 8)) s|
  auto key = [](uint16_t v) { return (v & 0x8000) ? -int(v & 0x7FFF) : int(v); };
  size_t bad = 0, total = 0;
  auto check = [&](uint32_t m, uint32_t n, double value, double terms) {
    const uint16_t g = got[size_t(m) * sh.N + n];
    ++total;
    bool ok;
    if (whole) {
      // every term is a whole number; under 2^24 in all, the fp32 sum is exact and so is the power-of-two row scale
      if (terms >= 16777216.0) return;
      const uint16_t want = f32_to_bf16(float(value) * xs[m]);
      ok = g == want || ((g | want) & 0x7FFF) == 0;
    } else {
      const double e = double(2 * G + 3) * 0x1p-24 * terms * xs[m], v = value * xs[m];
      ok = key(bf16_of(v - e)) <= key(g) && key(g) <= key(bf16_of(v + e));
    }
    if (!ok && bad++ < 4)
      std::fprintf(stderr, "%s: row %u, column %u: card 0x%04X, the value is %.9g\n", tag.c_str(), m, n, g,
                   value * xs[m]);
  };
  const std::vector<uint32_t> cols = some_columns(sh.N, 512);
  for (uint32_t n : cols) {
    std::vector<int> q(sh.K);
    for (uint32_t kk = 0; kk < sh.K; ++kk) q[kk] = int(f.code(n, kk));
    for (uint32_t m = 0; m < dense; ++m) {
      double value = 0, terms = 0;
      for (uint32_t g = 0; g < G; ++g) {
        long long dq = 0, sc = 0;
        for (uint32_t j = 0; j < 256; ++j) {
          const int cv = c[size_t(m) * sh.K + g * 256 + j];
          dq += cv * q[g * 256 + j];
          sc += cv;
        }
        const double s = f16_to_f32(src.scale[size_t(n) * G + g]), o = f16_to_f32(src.offset[size_t(n) * G + g]);
        value += (double(dq) + o * double(sc)) * s;
        terms += std::fabs(double(sc) * (o + 8.0) * s) + std::fabs(double(dq - 8 * sc) * s);
      }
      check(m, n, value, terms);
    }
  }
  for (uint32_t m = dense; m < M; ++m) {
    const uint32_t kk = ks[m], g = kk / 256;
    const double cv = ones[m % 6];
    for (uint32_t n = 0; n < sh.N; ++n) {
      const double s = f16_to_f32(src.scale[size_t(n) * G + g]), o = f16_to_f32(src.offset[size_t(n) * G + g]);
      const double q = f.code(n, kk);
      check(m, n, cv * (q + o) * s, std::fabs(cv * (o + 8.0) * s) + std::fabs(cv * (q - 8.0) * s));
    }
  }
  t.fail(tag, bad, total);
  dev.release();
}
}  // namespace

int main() {
  Dev dev;
  Tally t;
  // runtime::muse::MuseEngine::gemv's choice: the K split of 3 for q|k|v|g on one card and for down on a card of two
  const SmShape sm[] = {{6656, 8704, true, "q|k|v|g"},          {4096, 6656, false, "o_proj"},
                        {6656, 39936, false, "gate|up"},        {19968, 6656, false, "down"},
                        {6656, 202048, false, "lm_head"},       {6656, 4352, false, "q|k|v|g, 2 cards"},
                        {2048, 6656, false, "o_proj, 2 cards"}, {6656, 19968, false, "gate|up, 2 cards"},
                        {9984, 6656, true, "down, 2 cards"},    {6656, 101024, false, "lm_head, 2 cards"}};
  for (const SmShape& sh : sm) sm_fq4(dev, sh, t);
  sm_bf16(dev, 6656, 1664, t);
  sm_bf16(dev, 6656, 256, t);
  const PfShape pf[] = {{6656, 8704, "q|k|v|g"},          {4096, 6656, "o_proj"},
                        {6656, 39936, "gate|up"},         {19968, 6656, "down"},
                        {6656, 4352, "q|k|v|g, 2 cards"}, {2048, 6656, "o_proj, 2 cards"},
                        {6656, 19968, "gate|up, 2 cards"}, {9984, 6656, "down, 2 cards"}};
  for (const PfShape& sh : pf) {
    pf_gemm_fq4(dev, sh, t);
    pf_gemm_w4a8(dev, sh, 128, false, t);
    pf_gemm_w4a8(dev, sh, 128, true, t);
  }
  // more row tiles than one wave of the int8 GEMM's raster holds
  pf_gemm_w4a8(dev, pf[0], 1280, false, t);
  pf_gemm_w4a8(dev, pf[1], 1280, true, t);
  dequant(dev, pf[0], "muse_prep_M4096_W2048_R8192", t);
  dequant(dev, pf[1], "muse_prep_M4096_W2048_R8192", t);
  dequant(dev, pf[5], "muse_prep_M4096_W2048_R8192_TP", t);
  return finish(t, "muse_linear_exact_test");
}
