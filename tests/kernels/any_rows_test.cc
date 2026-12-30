// The kernels whose grid says how many rows they take, on a card against the host, with random weights:
//   1. linear/rows_tiles.cl: within the sum's own error of fp64; the same bits for a row in lists of 1 to 16 rows at any
//      place, and from E4M3 tiles as from bf16 ones that hold the same values; the unpacked matrix value by value
//   2. residual/streams.cl: every stream, read, rounded row, LayerNorm and squared ReLU bitwise the host's; the other
//      card's part from a mailbox and from a landed row
//   3. delta/product.cl: the convolution within a bf16 step (its exp), the walk of the rows bitwise the host's; rows of
//      two requests, a draft tree against its branches one by one, what a request keeps of a tree
//   4. sparse_attention/tokens.cl: the stored codes bitwise; the choice the host makes from the card's scores, with ties
//      at the cut, 2,048 positions and fewer; the read against fp64; a row alone and among sixteen the same bits
//   5. experts/latent.cl: the plan, every launch bitwise the host's, which is the CPU's; its share left out
//   6. experts/latent_prompt.cl behind the sort of a prompt's rows: a row's experts within rounding of 5's
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <set>
#include <string>
#include <vector>

#include "check.h"
#include "kernels/latent_ref.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/memory.h"
#include "model/mistral5/cpu_expert.h"
#include "mqb/blocks/row_words.h"
#include "mqb/prefill/context.h"
#include "mqb/prefill/kernels.h"

namespace {

using common::bf16_to_f32;
using common::f32_to_bf16;
using mqb::blocks::RowWords;
using mqb::prefill::arg_val;
using mqb::prefill::KernelArg;
using mqb::prefill::PtrArg;
std::mt19937 rng(5400);

float rf(float v) { return bf16_to_f32(f32_to_bf16(v)); }
std::vector<float> normal(size_t n, float sd) {
  std::normal_distribution<float> of(0.0f, sd);
  std::vector<float> v(n);
  for (float& x : v) x = of(rng);
  return v;
}
std::vector<uint16_t> normal16(size_t n, float sd) {
  std::vector<uint16_t> v(n);
  const std::vector<float> f = normal(n, sd);
  for (size_t i = 0; i < n; ++i) v[i] = f32_to_bf16(f[i]);
  return v;
}

struct Dev {
  l0::Context ctx{0};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  mqb::prefill::Context cx{ctx};
  mqb::prefill::KernelCache kc{ctx};
  template <class T>
  l0::Mem up(const std::vector<T>& v) {
    l0::Mem m(ctx, l0::MemKind::Device, std::max<size_t>(v.size() * sizeof(T), 64));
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
  void go(const std::string& v, const char* entry, uint32_t gx, uint32_t gy, std::initializer_list<KernelArg> args) {
    cx.launch(kc(v, entry), gx, gy, 1, args);
    cx.wait();
  }
};
PtrArg p(const l0::Mem& m) { return PtrArg(m.ptr()); }
PtrArg none() { return PtrArg(nullptr); }

template <class T>
void same(const char* what, const std::vector<T>& got, const std::vector<T>& want) {
  CHECK_EQ(got.size(), want.size());
  size_t off = 0, first = 0;
  for (size_t i = got.size(); i-- > 0;)
    if (std::memcmp(&got[i], &want[i], sizeof(T))) ++off, first = i;
  if (off) std::fprintf(stderr, "%s: %zu of %zu differ, the first at %zu: %.9g for %.9g\n", what, off, got.size(), first,
                        double(got[first]), double(want[first]));
  CHECK_EQ(off, 0u);
}

// A sub-group's sum of a value a lane, as the compiler builds it: halves added, sixteen to one.
float lanes16(const float* v) {
  float s[16];
  std::copy_n(v, 16, s);
  for (int n = 8; n > 0; n /= 2)
    for (int i = 0; i < n; ++i) s[i] += s[i + n];
  return s[0];
}

// ---- 1. the linears ------------------------------------------------------------------------------------------------
void linears(Dev& dv) {
  for (const auto& [K, N] : {std::pair{768u, 3072u}, std::pair{3072u, 512u}}) {
    ExpertFpMatrix w{common::ExpertFpFormat::Mxfp8, K, N, std::vector<uint32_t>(size_t(N / 16) * (K / 64) * 264)};
    for (size_t t = 0; t < w.words.size(); t += 264)
      for (unsigned i = 0; i < 264; ++i) {
        w.words[t + i] = i < 256 ? rng() : 0x70707070u + (rng() & 0x07070707u);
        if (i < 256)
          for (unsigned b = 0; b < 4; ++b)   // no code for infinity
            if ((w.words[t + i] >> (8 * b) & 127u) == 127u) w.words[t + i] ^= 1u << (8 * b);
      }
    std::vector<uint16_t> wide(size_t(N) * K);
    for (unsigned n = 0; n < N; ++n)
      for (unsigned k = 0; k < K; ++k) wide[size_t(n / 16) * K * 16 + k * 16 + n % 16] = w.block_bf16(n, k);
    const std::vector<uint16_t> x = normal16(16 * K, 1.0f);
    const l0::Mem w8 = dv.up(w.words), w16 = dv.up(wide);
    const auto run = [&](const char* name, const l0::Mem& m, uint32_t first, uint32_t rows) {
      const l0::Mem in = dv.up(std::vector<uint16_t>(x.begin() + first * K, x.begin() + (first + rows) * K));
      const l0::Mem out = dv.zeros(size_t(rows) * N * 4);
      dv.go(name, "linear_rows_tiles", N / 16, (rows + 7) / 8, {p(m), p(in), p(out), arg_val(rows), arg_val(K), arg_val(N), none(), arg_val(K)});
      return dv.rd<float>(out, size_t(rows) * N);
    };
    const std::vector<float> all = run("linear_rows_tiles_bf16", w16, 0, 16);
    same("the product from E4M3", run("linear_rows_tiles_fp8", w8, 0, 16), all);
    for (const auto& [first, rows] : {std::pair{0u, 1u}, std::pair{13u, 3u}, std::pair{5u, 11u}, std::pair{7u, 8u}})
      for (const bool fp8 : {false, true})
        same("a shorter list", fp8 ? run("linear_rows_tiles_fp8", w8, first, rows) : run("linear_rows_tiles_bf16", w16, first, rows),
             std::vector<float>(all.begin() + first * N, all.begin() + (first + rows) * N));
    double worst = 0;
    for (unsigned r = 0; r < 16; r += 5)
      for (unsigned n = 0; n < N; ++n) {
        double s = 0, a = 0;
        for (unsigned k = 0; k < K; ++k) {
          const double v = double(w.block_f32(n, k)) * bf16_to_f32(x[r * K + k]);
          s += v;
          a += std::fabs(v);
        }
        worst = std::max(worst, std::fabs(all[r * N + n] - s) / a);
      }
    CHECK(worst < 1e-6);
    const uint32_t n0 = N / 4, n = N / 2;
    const l0::Mem slab = dv.zeros(size_t(K) * n * 2);
    dv.go("linear_rows_tiles_fp8", "linear_rows_unpack", n / 16, K / 16, {p(w8), p(slab), arg_val(n0), arg_val(n), arg_val(K)});
    std::vector<uint16_t> want(size_t(K) * n);
    for (unsigned k = 0; k < K; ++k)
      for (unsigned c = 0; c < n; ++c) want[size_t(k) * n + c] = w.block_bf16(n0 + c, k);
    same("the unpacked matrix", dv.rd<uint16_t>(slab, want.size()), want);
    // int8 rows with a scale each: the sum of the same values, times the scale
    std::vector<int8_t> i8(size_t(N) * K);
    std::vector<uint16_t> as16(size_t(N) * K);
    for (unsigned n = 0; n < N; ++n)
      for (unsigned k = 0; k < K; ++k) {
        const int8_t v = int8_t(int(rng() % 255) - 127);
        i8[size_t(n / 16) * K * 16 + k * 16 + n % 16] = v;
        as16[size_t(n / 16) * K * 16 + k * 16 + n % 16] = f32_to_bf16(float(v));
      }
    const std::vector<float> scales = normal(N, 0.01f);
    const l0::Mem wi = dv.up(i8), wa = dv.up(as16), sc = dv.up(scales), in = dv.up(x), out = dv.zeros(size_t(16) * N * 4);
    dv.go("linear_rows_tiles_int8", "linear_rows_tiles", N / 16, 2, {p(wi), p(in), p(out), arg_val(16u), arg_val(K), arg_val(N), p(sc), arg_val(K)});
    // the same rows as a part of wider ones
    std::vector<uint16_t> padded(size_t(16) * 2 * K);
    for (unsigned m = 0; m < 16; ++m) std::copy_n(x.begin() + size_t(m) * K, K, padded.begin() + size_t(m) * 2 * K + K);
    const l0::Mem wd = dv.up(padded), out2 = dv.zeros(size_t(16) * N * 4);
    dv.go("linear_rows_tiles_int8", "linear_rows_tiles", N / 16, 2,
          {p(wi), PtrArg(wd.as<uint16_t>() + K), p(out2), arg_val(16u), arg_val(K), arg_val(N), p(sc), arg_val(2 * K)});
    std::vector<float> scaled = run("linear_rows_tiles_bf16", wa, 0, 16);
    for (size_t i = 0; i < scaled.size(); ++i) scaled[i] *= scales[i % N];
    same("the product from int8", dv.rd<float>(out, scaled.size()), scaled);
    same("the product over a part of wider rows", dv.rd<float>(out2, scaled.size()), scaled);
    std::printf("linear %u x %u: a row's bits the same in every list, E4M3 as bf16; %.2g of the terms' sum off fp64\n", K, N, worst);
  }
}

// ---- 2. the streams ------------------------------------------------------------------------------------------------
constexpr uint32_t kD = 3072;
// The sum over a row of a value a column: a lane's twelve, its sub-group's, then the sub-groups' in turn.
template <class F>
float row_sum(uint32_t d, F&& v) {
  const uint32_t each = d / 256;
  float t = 0;
  for (uint32_t sg = 0; sg < 16; ++sg) {
    float lane[16];
    for (uint32_t l = 0; l < 16; ++l) {
      lane[l] = 0;
      for (uint32_t i = 0; i < each; ++i) lane[l] += v(sg * each * 16 + i * 16 + l);
    }
    t += lanes16(lane);
  }
  return t;
}
std::vector<uint16_t> to_fp8(std::vector<uint16_t> v) {
  common::fp8_round_act(v.data(), uint32_t(v.size()));
  return v;
}
void streams(Dev& dv) {
  const std::string k = "residual_streams_D3072";
  constexpr uint32_t M = 5;
  const std::vector<uint16_t> embed = normal16(M * kD, 0.3f), start = normal16(M * 3 * kD, 0.8f);
  std::vector<float> part = normal(M * kD, 0.4f), part2 = normal(M * kD, 0.4f), other = normal(M * kD, 0.4f);
  const std::vector<float> gain{0.9f, 1.3f, 0.41f}, keep{0.8f, 1.0f, 0.63f}, mix_a{0.5f, 0.71f, 0.2f}, mix_b{0.33f, 0.1f, 0.9f};
  std::vector<float> norm_a = normal(kD, 0.2f), norm_b = normal(kD, 0.1f);
  for (float& v : norm_a) v += 1.0f;
  for (uint32_t c = 0; c < 64; ++c) part[c] = part2[c] = other[c] = 0.0f;
  enum Case { Embed, Own, Both, Landed, Mail, Read };
  for (const Case c : {Embed, Own, Both, Landed, Mail, Read}) {
    const l0::Mem s = dv.up(start), e = dv.up(embed), p1 = dv.up(part), p2 = dv.up(part2), g = dv.up(gain), kp = dv.up(keep),
                  ma = dv.up(mix_a), mb = dv.up(mix_b), na = dv.up(norm_a), nb = dv.up(norm_b), state = dv.zeros(4096),
                  raw_a = dv.zeros(M * kD * 2), fp8_a = dv.zeros(M * kD * 2), fp8_b = dv.zeros(M * kD * 2), sent = dv.zeros(M * kD * 4);
    std::vector<uint32_t> words(M * kD);
    for (size_t i = 0; i < words.size(); ++i) words[i] = ~std::bit_cast<uint32_t>(other[i]);
    std::vector<uint16_t> landed(M * kD);
    for (size_t i = 0; i < landed.size(); ++i) landed[i] = f32_to_bf16(other[i]);
    std::vector<uint16_t> own(M * kD);
    for (size_t i = 0; i < own.size(); ++i) own[i] = f32_to_bf16(part[i]);
    const l0::Mem box = dv.up(words), peer = dv.up(landed), mine = dv.up(own);
    const bool write = c != Embed && c != Read;
    dv.go(k, "residual_streams_step", 1, M,
          {p(s), c == Embed ? p(e) : none(), none(), write && c != Landed ? p(p1) : none(), c == Both || c == Mail ? p(p2) : none(),
           c == Mail ? p(sent) : none(), c == Mail ? p(box) : none(), p(state), arg_val(1000u), c == Landed ? p(mine) : none(), c == Landed ? p(peer) : none(),
           write ? p(g) : none(), write ? p(kp) : none(), p(ma), p(na), p(raw_a), p(fp8_a), p(mb), c == Own ? none() : p(nb),
           none(), p(fp8_b)});
    std::vector<uint16_t> want = start, raw(M * kD), rounded_a(M * kD), rounded_b(M * kD);
    std::vector<uint32_t> out(M * kD);
    for (uint32_t m = 0; m < M; ++m) {
      for (uint32_t i = 0; i < kD; ++i) {
        const size_t at = size_t(m) * kD + i;
        float u = part[at];
        if (c == Both || c == Mail) u += part2[at];
        out[at] = ~std::bit_cast<uint32_t>(u);
        if (c == Landed) u = rf(u) + bf16_to_f32(landed[at]);
        if (c == Mail) u += other[at];
        for (uint32_t q = 0; q < 3; ++q) {
          uint16_t& v = want[(size_t(m) * 3 + q) * kD + i];
          if (c == Embed) v = embed[at];
          if (write) v = f32_to_bf16(std::fma(rf(u), gain[q], bf16_to_f32(v) * keep[q]));
        }
      }
      const auto read = [&](const std::vector<float>& mix, const std::vector<float>& norm) {
        std::vector<float> v(kD);
        const uint16_t* r = want.data() + size_t(m) * 3 * kD;
        for (uint32_t i = 0; i < kD; ++i)
          v[i] = rf(std::fma(mix[2], bf16_to_f32(r[2 * kD + i]), std::fma(mix[1], bf16_to_f32(r[kD + i]), mix[0] * bf16_to_f32(r[i]))));
        const float inv = 1.0f / std::sqrt(row_sum(kD, [&](uint32_t i) { return v[i] * v[i]; }) / float(kD) + 1e-5f);
        std::vector<uint16_t> y(kD);
        for (uint32_t i = 0; i < kD; ++i) y[i] = f32_to_bf16(v[i] * inv * norm[i]);
        return y;
      };
      const std::vector<uint16_t> a = read(mix_a, norm_a), fa = to_fp8(a), fb = to_fp8(read(mix_b, norm_b));
      std::copy(a.begin(), a.end(), raw.begin() + m * kD);
      std::copy(fa.begin(), fa.end(), rounded_a.begin() + m * kD);
      if (c != Own) std::copy(fb.begin(), fb.end(), rounded_b.begin() + m * kD);
    }
    same("the streams", dv.rd<uint16_t>(s, want.size()), want);
    same("the read", dv.rd<uint16_t>(raw_a, raw.size()), raw);
    same("the read, rounded", dv.rd<uint16_t>(fp8_a, raw.size()), rounded_a);
    same("the second read", dv.rd<uint16_t>(fp8_b, raw.size()), rounded_b);
    if (c == Mail) {
      same("the words sent", dv.rd<uint32_t>(sent, out.size()), out);
      same("the box taken", dv.rd<uint32_t>(box, out.size()), std::vector<uint32_t>(out.size()));
      same("no time-out", dv.rd<uint32_t>(state, 16), std::vector<uint32_t>(16));
    }
  }
  const std::vector<float> weight = normal(kD, 0.5f), bias = normal(kD, 0.1f);
  const l0::Mem x = dv.up(start), w = dv.up(weight), b = dv.up(bias), y = dv.zeros(M * kD * 2);
  dv.go(k, "residual_streams_index_norm", 1, M, {p(x), p(w), p(b), p(y)});
  std::vector<uint16_t> want;
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<float> v(kD);
    for (uint32_t i = 0; i < kD; ++i) v[i] = bf16_to_f32(start[m * kD + i]);
    const float mean = row_sum(kD, [&](uint32_t i) { return v[i]; }) / float(kD);
    for (float& e : v) e -= mean;
    const float inv = 1.0f / std::sqrt(row_sum(kD, [&](uint32_t i) { return v[i] * v[i]; }) / float(kD) + 1e-6f);
    std::vector<uint16_t> r(kD);
    for (uint32_t i = 0; i < kD; ++i) r[i] = f32_to_bf16(std::fma(v[i] * inv, weight[i], bias[i]));
    r = to_fp8(r);
    want.insert(want.end(), r.begin(), r.end());
  }
  same("the LayerNorm", dv.rd<uint16_t>(y, want.size()), want);
  const uint32_t n = 2048;
  const std::vector<float> in = normal(size_t(M) * n, 9.0f);
  const l0::Mem from = dv.up(in), to = dv.zeros(size_t(M) * n * 2);
  dv.go(k, "residual_streams_relu2", n / 256, M, {p(from), p(to), arg_val(n)});
  std::vector<uint16_t> act(in.size());
  for (size_t i = 0; i < in.size(); ++i) {
    const float c = common::clamped_tanh(in[i]);
    act[i] = f32_to_bf16(c * c);
  }
  same("the squared ReLU", dv.rd<uint16_t>(to, act.size()), to_fp8(act));

  // the plain residual: a row of a table by its number, a sum behind it, two reads of it before it is rounded
  const std::vector<uint32_t> ids{4, 0, 2, 2, 1}, places{3, 4, 0, 1, 2};
  const l0::Mem table = dv.up(embed), id = dv.up(ids), at = dv.up(places), p1 = dv.up(part), p2 = dv.up(part2), na = dv.up(norm_a),
                nb = dv.up(norm_b), sum = dv.zeros(M * kD * 2), raw = dv.zeros(M * kD * 2), rounded = dv.zeros(M * kD * 2),
                other_raw = dv.zeros(M * kD * 2);
  for (const bool both : {true, false}) {
    dv.go(k, "residual_streams_plain", 1, M, {p(table), p(id), both ? p(p1) : none(), both ? p(p2) : none(), p(sum), arg_val(kD), p(na), p(raw), p(at),
                                  p(rounded), p(nb), p(other_raw)});
    std::vector<uint16_t> want_sum(M * kD), want_raw(M * kD), want_fp8(M * kD), want_other(M * kD);
    for (uint32_t m = 0; m < M; ++m) {
      std::vector<float> v(kD);
      for (uint32_t i = 0; i < kD; ++i) {
        v[i] = (both ? rf(part[m * kD + i] + part2[m * kD + i]) : 0.0f) + bf16_to_f32(embed[ids[m] * kD + i]);
        want_sum[m * kD + i] = f32_to_bf16(v[i]);
      }
      const float inv = 1.0f / std::sqrt(row_sum(kD, [&](uint32_t i) { return v[i] * v[i]; }) / float(kD) + 1e-5f);
      std::vector<uint16_t> a(kD);
      for (uint32_t i = 0; i < kD; ++i) {
        a[i] = f32_to_bf16(rf(v[i] * inv) * norm_a[i]);
        want_other[m * kD + i] = f32_to_bf16(rf(v[i] * inv) * norm_b[i]);
      }
      std::copy(a.begin(), a.end(), want_raw.begin() + places[m] * kD);
      a = to_fp8(a);
      std::copy(a.begin(), a.end(), want_fp8.begin() + m * kD);
    }
    same("the plain sum", dv.rd<uint16_t>(sum, want_sum.size()), want_sum);
    same("its read", dv.rd<uint16_t>(raw, want_raw.size()), want_raw);
    same("its read, rounded", dv.rd<uint16_t>(rounded, want_fp8.size()), want_fp8);
    same("its second read", dv.rd<uint16_t>(other_raw, want_other.size()), want_other);
  }
  dv.go(k, "residual_streams_sum", 1, M, {p(p1), p(p2), p(sum)});
  std::vector<uint16_t> added(M * kD);
  for (size_t i = 0; i < added.size(); ++i) added[i] = f32_to_bf16(part[i] + part2[i]);
  same("a sum of rows", dv.rd<uint16_t>(sum, added.size()), added);
  const std::vector<uint32_t> moves{2, 0, ~0u, 1, 4, 3};
  const l0::Mem mt = dv.up(moves);
  dv.go(k, "residual_streams_copy", 1, 3, {p(table), p(sum), p(mt)});
  std::copy_n(embed.begin() + 2 * kD, kD, added.begin());
  std::copy_n(embed.begin() + 4 * kD, kD, added.begin() + 3 * kD);
  same("copied rows", dv.rd<uint16_t>(sum, added.size()), added);
  std::printf("streams: writes, reads, norms and roundings bitwise\n");
}

// ---- 3. the gated delta --------------------------------------------------------------------------------------------
namespace delta {
constexpr uint32_t KD = 128, VD = 64, U = 3, RN = KD + U * (KD + VD);
float dot(const float* s, const float* k) {
  float lane[16];
  for (uint32_t l = 0; l < 16; ++l) {
    lane[l] = 0;
    for (uint32_t i = 0; i < KD / 16; ++i) lane[l] = std::fma(s[i * 16 + l], k[i * 16 + l], lane[l]);
  }
  return lanes16(lane);
}
// One token of one head: state s [VD][KD] onwards; out [VD].
void token(float* s, const uint16_t* row, const float* g, uint16_t* out) {
  std::vector<float> k(KD), q(KD);
  for (uint32_t i = 0; i < VD * KD; ++i) s[i] *= g[0];
  for (uint32_t u = 0; u < U; ++u) {
    for (uint32_t i = 0; i < KD; ++i) k[i] = bf16_to_f32(row[(1 + u) * KD + i]);
    for (uint32_t a = 0; a < VD; ++a) {
      const float e = (bf16_to_f32(row[(1 + U) * KD + u * VD + a]) - dot(s + a * KD, k.data())) * g[1 + u];
      for (uint32_t i = 0; i < KD; ++i) s[a * KD + i] = std::fma(e, k[i], s[a * KD + i]);
    }
  }
  if (!out) return;
  for (uint32_t i = 0; i < KD; ++i) q[i] = bf16_to_f32(row[i]) * 0.08838834764831845f;
  for (uint32_t a = 0; a < VD; ++a) out[a] = f32_to_bf16(dot(s + a * KD, q.data()));
}
struct Out {
  std::vector<uint16_t> mixed, out, to;
  std::vector<float> g;
};
struct Setup {
  std::vector<float> small, state;   // of two requests
  std::vector<uint16_t> kept;
};
struct Run {
  uint32_t first, rows, request, write;
};
}  // namespace delta

template <uint32_t H>
void deltas(Dev& dv) {
  using namespace delta;
  constexpr uint32_t CH = H * RN, YN = CH + H * VD, GN = H * (1 + U);
  const std::string kName = "delta_product_H" + std::to_string(H) + "_KD128_VD64_U3";
  Setup su;
  su.small = normal(size_t(CH) * 4, 0.5f);
  for (uint32_t h = 0; h < H; ++h) su.small.push_back(-std::exp(0.5f + 0.1f * float(h)));
  for (uint32_t h = 0; h < H; ++h) su.small.push_back(-4.0f + 0.2f * float(h));
  for (const float v : normal(H * VD, 0.2f)) su.small.push_back(1.0f + v);
  su.state = normal(size_t(2) * H * VD * KD, 0.3f);
  su.kept = normal16(size_t(2) * 3 * CH, 1.0f);
  const std::vector<float> y = normal(size_t(12) * YN, 1.0f), gates = normal(size_t(12) * GN, 1.0f);

  // `ids[i]`: which of the twelve random rows stands at place i
  const auto run = [&](const std::vector<RowWords>& words, const std::vector<Run>& runs, const std::vector<uint32_t>& ids,
                       const std::vector<uint8_t>* path, Setup& s) {
    const uint32_t n = uint32_t(words.size());
    std::vector<float> yy, gg;
    for (const uint32_t i : ids) {
      yy.insert(yy.end(), y.begin() + size_t(i) * YN, y.begin() + size_t(i + 1) * YN);
      gg.insert(gg.end(), gates.begin() + size_t(i) * GN, gates.begin() + size_t(i + 1) * GN);
    }
    const l0::Mem w = dv.up(words), r = dv.up(runs), ym = dv.up(yy), gm = dv.up(gg), sm = dv.up(s.small), kept = dv.up(s.kept),
                  state = dv.up(s.state), raw = dv.zeros(size_t(n) * CH * 2), mixed = dv.zeros(size_t(n) * H * RN * 2),
                  g = dv.zeros(size_t(n) * H * 16), out = dv.zeros(size_t(n) * H * VD * 2), to = dv.zeros(size_t(n) * H * VD * 2);
    dv.go(kName, "delta_product_rows", H, n, {p(w), p(ym), p(gm), p(sm), p(kept), p(raw), p(mixed), p(g)});
    const uint32_t nr = uint32_t(runs.size());
    if (!path) {
      dv.go(kName, "delta_product_scan", H, nr, {p(w), p(r), none(), p(mixed), p(g), p(state), p(out)});
      dv.go(kName, "delta_product_out", H, n, {p(out), p(ym), p(sm), p(to)});
      if (runs[0].write) dv.go(kName, "delta_product_tail", (CH + 255) / 256, nr, {p(w), p(r), none(), p(raw), p(kept)});
    } else {
      const l0::Mem pm = dv.up(*path);
      dv.go(kName, "delta_product_scan", H, nr, {p(w), p(r), p(pm), p(mixed), p(g), p(state), none()});
      dv.go(kName, "delta_product_tail", (CH + 255) / 256, nr, {p(w), p(r), p(pm), p(raw), p(kept)});
    }
    s.state = dv.rd<float>(state, s.state.size());
    s.kept = dv.rd<uint16_t>(kept, s.kept.size());
    return Out{dv.rd<uint16_t>(mixed, size_t(n) * H * RN), dv.rd<uint16_t>(out, size_t(n) * H * VD),
               dv.rd<uint16_t>(to, size_t(n) * H * VD), dv.rd<float>(g, size_t(n) * H * 4)};
  };
  // rows [first, first + n) of a request, one behind the other
  const auto chain = [](std::vector<RowWords>& words, uint32_t request, uint32_t n) {
    const uint32_t first = uint32_t(words.size());
    for (uint32_t i = 0; i < n; ++i) {
      RowWords w;
      w.request = request;
      w.parent = i ? first + i - 1 : RowWords::kNone;
      for (uint32_t b = 0; b < 3; ++b) w.back[b] = i > b ? first + i - 1 - b : RowWords::kKept | (2 - (b - i));
      words.push_back(w);
    }
  };

  // two requests, seven rows and five
  std::vector<RowWords> words;
  chain(words, 1, 7);
  chain(words, 0, 5);
  std::vector<uint32_t> ids(12);
  std::iota(ids.begin(), ids.end(), 0u);
  Setup s = su;
  const Out got = run(words, {{0, 7, 1, 1}, {7, 5, 0, 1}}, ids, nullptr, s);

  const float* const neg_a = su.small.data() + size_t(CH) * 4;
  int worst = 0;
  std::vector<uint16_t> tails = su.kept;
  const auto input = [&](uint32_t request, uint32_t first, int m, uint32_t c) {   // row m of a request's, before its first: kept
    return m < 0 ? su.kept[(size_t(request) * 3 + 3 + m) * CH + c] : f32_to_bf16(y[size_t(first + m) * YN + c]);
  };
  for (const auto& [request, first, n] : {std::tuple{1u, 0u, 7}, std::tuple{0u, 7u, 5}}) {
    for (int m = 0; m < n; ++m) {
      std::vector<float> mix(CH);
      for (uint32_t c = 0; c < CH; ++c) {
        float acc = 0;
        for (int j = 0; j < 4; ++j) acc += bf16_to_f32(input(request, first, m - 3 + j, c)) * su.small[size_t(c) * 4 + j];
        mix[c] = rf(acc / (1.0f + std::exp(-acc)));
      }
      for (uint32_t h = 0; h < H; ++h) {
        const uint16_t* r = got.mixed.data() + (size_t(first + m) * H + h) * RN;
        const auto unit = [&](const float* v, const uint16_t* at) {
          double len = 0;
          for (uint32_t i = 0; i < KD; ++i) len += double(v[i]) * v[i];
          for (uint32_t i = 0; i < KD; ++i)
            worst = std::max(worst, ulps16(f32_to_bf16(float(v[i] / std::sqrt(len + 1e-6))), at[i]));
        };
        unit(&mix[h * KD], r);
        for (uint32_t u = 0; u < U; ++u) unit(&mix[H * KD + (h * U + u) * KD], r + (1 + u) * KD);
        for (uint32_t i = 0; i < U * VD; ++i)
          worst = std::max(worst, ulps16(f32_to_bf16(mix[H * (1 + U) * KD + h * U * VD + i]), r[(1 + U) * KD + i]));
        const float* g = got.g.data() + (size_t(first + m) * H + h) * 4;
        const float* raw = gates.data() + size_t(first + m) * GN;
        const double t = double(raw[h]) + neg_a[H + h];
        CHECK_NEAR(g[0], std::exp(double(neg_a[h]) * std::log1p(std::exp(t))), 3e-6);
        for (uint32_t u = 0; u < U; ++u) CHECK_NEAR(g[1 + u], 1.0 / (1.0 + std::exp(-double(raw[H + h * U + u]))), 3e-7);
      }
    }
    for (int j = 0; j < 3; ++j)
      for (uint32_t c = 0; c < CH; ++c) tails[(size_t(request) * 3 + j) * CH + c] = input(request, first, n - 3 + j, c);
  }
  CHECK(worst <= 1);
  same("the kept rows", s.kept, tails);
  // the walk, from the card's own keys and gates
  std::vector<float> state = su.state;
  std::vector<uint16_t> out(got.out.size());
  for (const auto& [request, first, n] : {std::tuple{1u, 0u, 7u}, std::tuple{0u, 7u, 5u}})
    for (uint32_t m = first; m < first + n; ++m)
      for (uint32_t h = 0; h < H; ++h)
        token(state.data() + (size_t(request) * H + h) * VD * KD, got.mixed.data() + (size_t(m) * H + h) * RN,
              got.g.data() + (size_t(m) * H + h) * 4, out.data() + (size_t(m) * H + h) * VD);
  same("the walk's rows", got.out, out);
  same("the state", s.state, state);
  double off = 0;
  for (uint32_t m = 0; m < 12; ++m)
    for (uint32_t h = 0; h < H; ++h) {
      std::vector<double> v(VD);
      double ss = 0;
      for (uint32_t i = 0; i < VD; ++i) {
        const double gate = y[size_t(m) * YN + CH + h * VD + i];
        v[i] = bf16_to_f32(out[(size_t(m) * H + h) * VD + i]) * gate / (1 + std::exp(-gate));
        ss += v[i] * v[i];
      }
      for (uint32_t i = 0; i < VD; ++i) {
        const double want = v[i] / std::sqrt(ss / VD + 1e-5) * su.small[size_t(CH) * 4 + 2 * H + h * VD + i];
        off = std::max(off, double(ulps16(got.to[(size_t(m) * H + h) * VD + i], f32_to_bf16(float(want)))));
      }
    }
  CHECK(off <= 1);

  // a tree of request 0: 0 - 1 - 2, 0 - 3 - 4, 5 beside 0; each row the bits of its branch walked alone
  const std::vector<int> parent{-1, 0, 1, 0, 3, -1};
  std::vector<RowWords> tree;
  for (const int up : parent) {
    RowWords w;
    w.parent = up < 0 ? RowWords::kNone : uint32_t(up);
    int at = up, kept = 2;
    for (uint32_t& b : w.back) {
      b = at >= 0 ? uint32_t(at) : RowWords::kKept | uint32_t(kept--);
      if (at >= 0) at = parent[at];
    }
    tree.push_back(w);
  }
  ids.resize(parent.size());
  Setup ts = su;
  const Out all = run(tree, {{0, 6, 0, 0}}, ids, nullptr, ts);
  same("a tree leaves the state", ts.state, su.state);
  for (const std::vector<uint32_t>& branch : {std::vector<uint32_t>{0, 1, 2}, {0, 3, 4}, {5}}) {
    std::vector<RowWords> line;
    chain(line, 0, uint32_t(branch.size()));
    Setup ls = su;
    const Out one = run(line, {{0, uint32_t(branch.size()), 0, 1}}, branch, nullptr, ls);
    for (size_t i = 0; i < branch.size(); ++i)
      same("a tree's row", std::vector<uint16_t>(all.to.begin() + branch[i] * H * VD, all.to.begin() + (branch[i] + 1) * H * VD),
           std::vector<uint16_t>(one.to.begin() + i * H * VD, one.to.begin() + (i + 1) * H * VD));
    std::vector<uint8_t> path(64);
    std::copy(branch.begin(), branch.end(), path.begin());
    Setup ks = su;
    run(tree, {{0, uint32_t(branch.size()), 0, 1}}, ids, &path, ks);
    same("the state kept of a tree", ks.state, ls.state);
    same("the rows kept of a tree", ks.kept, ls.kept);
  }
  std::printf("delta: the walk bitwise over two requests, a tree and what is kept of it; the convolution within %d bf16 step\n", worst);
}

// ---- 4. the token attention ----------------------------------------------------------------------------------------
namespace token_at {
constexpr uint32_t QH = 16, HD = 256, IH = 4, ID = 128, TOP = 2048, YN = QH * HD + 2 * HD, KW = 144, LIST = TOP + 16,
                   PAGE = 2048;
constexpr const char* kName = "sparse_attention_tokens_fp8";
}  // namespace token_at

void token_attention(Dev& dv) {
  using namespace token_at;
  constexpr uint32_t kPages = 6, kCap = kPages * PAGE;
  // request 0 holds 9,000 positions on five pages in no order, request 1 has 700 on the sixth
  const std::vector<uint32_t> pages{4, 0, 5, 2, 1, 3};
  const uint32_t len[2] = {9000, 700}, first_page[2] = {0, 5};
  const l0::Mem pm = dv.up(pages), kv = dv.zeros(size_t(kCap) * 2 * HD), kvs = dv.zeros(size_t(kCap) * 4),
                keys = dv.zeros(size_t(kCap) * ID), ks = dv.zeros(kCap);
  std::vector<float> norm = normal(2 * ID, 0.2f);
  for (uint32_t i = 0; i < ID; ++i) norm[i] += 1.0f;
  const l0::Mem nm = dv.up(norm);

  std::map<std::pair<uint32_t, uint32_t>, std::vector<float>> k_of, v_of;   // what the pool holds, decoded by the twin
  const auto store = [&](const std::vector<RowWords>& words, std::vector<float> y, const std::vector<float>& kw, const std::vector<float>& iq,
                         bool check) {
    const uint32_t n = uint32_t(words.size());
    struct Asked {
      l0::Mem q, iq, iw;
    } a{dv.zeros(size_t(n) * QH * HD * 2), dv.zeros(size_t(n) * IH * ID * 2), dv.zeros(size_t(n) * IH * 4)};
    const l0::Mem w = dv.up(words), ym = dv.up(y), km = dv.up(kw), im = dv.up(iq);
    dv.go(kName, "sparse_attention_tokens_store", 1, n, {p(w), p(pm), p(ym), p(km), p(im), p(nm), p(kv), p(kvs), p(keys), p(ks), p(a.q), p(a.iq), p(a.iw)});
    for (uint32_t m = 0; m < n; ++m)
      for (uint32_t half = 0; half < 2; ++half) {
        std::vector<float> row(HD);
        for (uint32_t g = 0; g < 2; ++g) {
          float top = 0;
          const float* from = y.data() + size_t(m) * YN + QH * HD + half * HD + g * 128;
          for (uint32_t i = 0; i < 128; ++i) top = std::fmax(top, std::fabs(rf(from[i])));
          const float scale = common::fp8_row_scale(top);
          for (uint32_t i = 0; i < 128; ++i) row[g * 128 + i] = common::fp8_over(rf(from[i]), scale) * scale;
        }
        (half ? v_of : k_of)[{words[m].request, words[m].pos}] = row;
      }
    if (check) {
      const std::vector<uint8_t> codes = dv.rd<uint8_t>(kv, size_t(kCap) * 2 * HD), scales = dv.rd<uint8_t>(kvs, size_t(kCap) * 4);
      for (uint32_t m = 0; m < n; ++m) {
        const size_t at = size_t(pages[words[m].pages + words[m].pos / PAGE]) * PAGE + words[m].pos % PAGE;
        for (uint32_t i = 0; i < 2 * HD; ++i) {
          const float got = common::expert_fp_block_f32(common::ExpertFpFormat::Mxfp8, codes[at * 2 * HD + i], scales[at * 4 + i / 128]);
          const auto& kept = i < HD ? k_of : v_of;
          CHECK_EQ(got, kept.at({words[m].request, words[m].pos})[i % HD]);
        }
      }
      const std::vector<uint16_t> q = dv.rd<uint16_t>(a.q, size_t(n) * QH * HD), qi = dv.rd<uint16_t>(a.iq, size_t(n) * IH * ID);
      const std::vector<float> qw = dv.rd<float>(a.iw, size_t(n) * IH);
      for (uint32_t m = 0; m < n; ++m) {
        for (uint32_t i = 0; i < QH * HD; ++i) CHECK_EQ(q[size_t(m) * QH * HD + i], f32_to_bf16(y[size_t(m) * YN + i]));
        for (uint32_t h = 0; h < IH; ++h) {
          CHECK_EQ(qw[m * IH + h], rf(kw[size_t(m) * KW + ID + h]) * 0.044194173824159216f);
          float top = 0;
          const float* from = iq.data() + (size_t(m) * IH + h) * ID;
          for (uint32_t i = 0; i < ID; ++i) top = std::fmax(top, std::fabs(rf(from[i])));
          const float scale = common::fp8_row_scale(top);
          for (uint32_t i = 0; i < ID; ++i)
            CHECK_EQ(bf16_to_f32(qi[(size_t(m) * IH + h) * ID + i]), common::fp8_over(rf(from[i]), scale) * scale);
        }
      }
    }
    return a;
  };
  const auto row_at = [&](uint32_t request, uint32_t pos) {
    RowWords w;
    w.request = request;
    w.pos = pos;
    w.seen = pos + 1;
    w.pages = first_page[request];
    return w;
  };
  // the keys of a few hundred texts, so that many positions score the same
  const std::vector<float> texts = normal(size_t(300) * KW, 1.0f);
  for (uint32_t request = 0; request < 2; ++request)
    for (uint32_t at = 0; at < len[request]; at += 500) {
      std::vector<RowWords> words;
      const uint32_t n = std::min(500u, len[request] - at);
      std::vector<float> kw(size_t(n) * KW);
      for (uint32_t i = 0; i < n; ++i) {
        words.push_back(row_at(request, at + i));
        std::copy_n(texts.begin() + size_t(rng() % 300) * KW, KW, kw.begin() + size_t(i) * KW);
      }
      store(words, normal(size_t(n) * YN, 1.0f), kw, normal(size_t(n) * IH * ID, 1.0f), at == 0);
    }

  // the questions: twelve rows behind request 0's, the last four a tree's, and four of request 1
  std::vector<RowWords> words;
  for (uint32_t i = 0; i < 8; ++i) words.push_back(row_at(0, len[0] + i));
  for (uint32_t i = 0; i < 4; ++i) {   // siblings behind row 7
    RowWords w = row_at(0, len[0] + 8 + i);
    w.seen = len[0] + 8;
    w.mask[0] = 1u << i;
    words.push_back(w);
  }
  for (uint32_t i = 0; i < 4; ++i) words.push_back(row_at(1, len[1] + i));
  const uint32_t n = uint32_t(words.size()), stride = 12288;
  const std::vector<float> y = normal(size_t(n) * YN, 1.0f), iq = normal(size_t(n) * IH * ID, 1.0f);
  std::vector<float> kw = normal(size_t(n) * KW, 1.0f);
  struct Answer {
    std::vector<float> scores;
    std::vector<uint32_t> list;
    std::vector<uint16_t> out;
  };
  const auto ask = [&](uint32_t from, uint32_t rows, bool check) {
    const std::vector<RowWords> w(words.begin() + from, words.begin() + from + rows);
    const auto part = [&](const std::vector<float>& v, size_t each) {
      return std::vector<float>(v.begin() + from * each, v.begin() + (from + rows) * each);
    };
    const auto a = store(w, part(y, YN), part(kw, KW), part(iq, IH * ID), check);
    std::vector<uint32_t> groups;
    for (uint32_t i = 0; i < rows;) {
      uint32_t c = 1;
      while (i + c < rows && c < 16 && w[i + c].request == w[i].request) ++c;
      groups.insert(groups.end(), {i, c});
      i += c;
    }
    const l0::Mem wm = dv.up(w), gm = dv.up(groups), scores = dv.zeros(size_t(rows) * stride * 4), hist = dv.zeros(size_t(rows) * 3 * 2048 * 4),
                  counts = dv.zeros(size_t(rows) * (stride / 4096) * 8), list = dv.zeros(size_t(rows) * LIST * 4),
                  out = dv.zeros(size_t(rows) * QH * HD * 2);
    dv.go(kName, "sparse_attention_tokens_score", stride / 256, uint32_t(groups.size() / 2),
          {p(wm), p(pm), p(gm), p(a.iq), p(a.iw), p(keys), p(ks), p(scores), arg_val(stride), p(hist)});
    for (uint32_t pass = 0; pass < 3; ++pass)
      dv.go(kName, "sparse_attention_tokens_hist", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), arg_val(pass)});
    dv.go(kName, "sparse_attention_tokens_count", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts)});
    dv.go(kName, "sparse_attention_tokens_list", stride / 4096, rows, {p(wm), p(scores), arg_val(stride), p(hist), p(counts), p(list)});
    dv.go(kName, "sparse_attention_tokens_read", 1, rows, {p(wm), p(pm), p(a.q), p(list), p(kv), p(kvs), p(out)});
    return Answer{dv.rd<float>(scores, size_t(rows) * stride), dv.rd<uint32_t>(list, size_t(rows) * LIST),
                  dv.rd<uint16_t>(out, size_t(rows) * QH * HD)};
  };
  const Answer all = ask(0, n, true);
  uint32_t ties = 0;
  double worst = 1.0;
  for (uint32_t m = 0; m < n; ++m) {
    const RowWords& w = words[m];
    const float* s = all.scores.data() + size_t(m) * stride;
    const uint32_t end = w.pos + 1;
    std::vector<uint32_t> seen;
    for (uint32_t at = 0; at < end; ++at)
      if (at < w.seen || (w.mask[0] >> (at - w.seen) & 1u)) seen.push_back(at);
    if (end > TOP) {
      for (uint32_t at = 0; at < end; ++at) CHECK_EQ(std::isinf(s[at]), !std::binary_search(seen.begin(), seen.end(), at));
      std::stable_sort(seen.begin(), seen.end(), [&](uint32_t a, uint32_t b) { return s[a] > s[b]; });
      ties += s[seen[TOP - 1]] == s[seen[TOP]];
      seen.resize(TOP);
      std::sort(seen.begin(), seen.end());
    }
    const uint32_t* list = all.list.data() + size_t(m) * LIST;
    CHECK_EQ(list[TOP], seen.size());
    same("the chosen positions", std::vector<uint32_t>(list, list + seen.size()), seen);
    for (uint32_t h = 0; h < QH; h += 5) {
      std::vector<double> e(seen.size());
      double top = -INFINITY, total = 0;
      for (size_t i = 0; i < seen.size(); ++i) {
        const std::vector<float>& k = k_of[{w.request, seen[i]}];
        for (uint32_t c = 0; c < HD; ++c) e[i] += double(rf(y[size_t(m) * YN + h * HD + c])) * k[c] / 16.0;
        top = std::max(top, e[i]);
      }
      std::vector<double> acc(HD);
      for (size_t i = 0; i < seen.size(); ++i) {
        const double pr = std::exp(e[i] - top);
        total += pr;
        const std::vector<float>& v = v_of[{w.request, seen[i]}];
        for (uint32_t c = 0; c < HD; ++c) acc[c] += pr * v[c];
      }
      std::vector<uint16_t> want(HD);
      for (uint32_t c = 0; c < HD; ++c) want[c] = f32_to_bf16(float(acc[c] / total));
      double ab = 0, aa = 0, bb = 0;
      for (uint32_t c = 0; c < HD; ++c) {
        const double a = acc[c] / total, b = bf16_to_f32(all.out[(size_t(m) * QH + h) * HD + c]);
        ab += a * b;
        aa += a * a;
        bb += b * b;
      }
      worst = std::min(worst, ab / std::sqrt(aa * bb));
    }
  }
  CHECK(ties > 0);
  CHECK(worst > 0.999);   // E4M3's own rounding of the output is most of it
  for (const auto& [from, rows] : {std::pair{0u, 1u}, std::pair{7u, 1u}, std::pair{3u, 5u}, std::pair{12u, 4u}}) {
    const Answer some = ask(from, rows, false);
    for (uint32_t m = 0; m < rows; ++m)
      same("a shorter list's row", std::vector<uint16_t>(some.out.begin() + size_t(m) * QH * HD, some.out.begin() + size_t(m + 1) * QH * HD),
           std::vector<uint16_t>(all.out.begin() + size_t(from + m) * QH * HD, all.out.begin() + size_t(from + m + 1) * QH * HD));
  }
  // the kept path of the tree: rows 7, 9 and 11 of the list, a run of five from row 7 on
  {
    const std::vector<uint32_t> runs{7, 3, 0, 0, 0, 0, 0, 0};
    std::vector<uint8_t> path(128);
    path[1] = 2, path[2] = 4;
    ask(0, n, false);   // the rows written again
    const l0::Mem wm = dv.up(words), rm = dv.up(runs), pp = dv.up(path);
    dv.go(kName, "sparse_attention_tokens_keep", 1, 2, {p(wm), p(pm), p(rm), p(pp), p(kv), p(kvs), p(keys), p(ks)});
    const std::vector<uint8_t> codes = dv.rd<uint8_t>(kv, size_t(kCap) * 2 * HD), scales = dv.rd<uint8_t>(kvs, size_t(kCap) * 4);
    for (uint32_t d = 0; d < 3; ++d) {
      const uint32_t pos = len[0] + 7 + d, from = len[0] + 7 + path[d];
      const size_t at = size_t(pages[pos / PAGE]) * PAGE + pos % PAGE;
      for (uint32_t i = 0; i < 2 * HD; ++i) {
        const auto& kept = i < HD ? k_of : v_of;
        CHECK_EQ(common::expert_fp_block_f32(common::ExpertFpFormat::Mxfp8, codes[at * 2 * HD + i], scales[at * 4 + i / 128]),
                 kept.at({0, from})[i % HD]);
      }
    }
  }
  std::printf("token attention: the host's choice from the scores (%u rows with a tie at the cut), cosine %.6f to fp64 at least\n", ties, worst);
}

// ---- the best ids ---------------------------------------------------------------------------------------------------
template <uint32_t V>
void best_ids(Dev& dv) {
  constexpr uint32_t M = 5;
  const std::string binary = "head_rows_best_V" + std::to_string(V);
  std::vector<float> logits = normal(size_t(M) * V, 3.0f);
  logits[size_t(2) * V + 70000] = logits[size_t(2) * V + 999] = 40.0f;   // the lower of two
  const l0::Mem l = dv.up(logits), parts = dv.zeros(size_t(M) * V / 1024 * 16), out = dv.zeros(M * 16);
  dv.go(binary, "head_rows_best_parts", V / 1024, M, {p(l), p(parts), arg_val(1u)});
  dv.go(binary, "head_rows_best_rows", 1, M, {p(parts), p(out), arg_val(V)});
  const std::vector<uint32_t> got = dv.rd<uint32_t>(out, M * 4);
  for (uint32_t m = 0; m < M; ++m) {
    const auto row = logits.begin() + size_t(m) * V;
    const auto best = std::max_element(row, row + V);
    CHECK_EQ(got[m], V + uint32_t(best - row));
    CHECK_EQ(std::bit_cast<float>(got[M + m]), *best);
    double s = 0;
    for (auto v = row; v < row + V; ++v) s += std::exp(double(*v) - *best);
    CHECK_NEAR(std::bit_cast<float>(got[2 * M + 2 * m + 1]) / s, 1.0, 1e-5);
  }
  std::printf("best ids: %u rows, the lower of two equal ones, the softmax's normaliser\n", M);
}

// ---- 5. and 6. the experts -----------------------------------------------------------------------------------------
template <uint32_t I>
void experts(Dev& dv) {
  constexpr uint32_t E = 512, T = 10, L = latent_ref::kHidden, IN = E + L, RW = 32, SETS = 16, PAIRS = SETS + 4 * 640;
  constexpr uint32_t kMats = 24;   // different ones; an expert e reads the pair e % kMats
  std::vector<ExpertFpMatrix> up, down;
  std::vector<l0::Mem> mem;
  std::vector<uint64_t> table(2 * E);
  for (uint32_t i = 0; i < kMats; ++i) {
    up.push_back(latent_ref::matrix(L, I, rng));
    down.push_back(latent_ref::matrix(I, L, rng));
    for (const ExpertFpMatrix* m : {&up.back(), &down.back()}) {
      mem.push_back(dv.up(m->words));
      for (uint32_t e = i; e < E; e += kMats) table[(m == &down.back() ? E : 0) + e] = reinterpret_cast<uint64_t>(mem.back().ptr());
    }
  }
  const l0::Mem tm = dv.up(table);
  constexpr uint32_t M = 23;
  std::vector<float> y = normal(size_t(M) * IN, 1.0f), bias = normal(E, 0.05f), norm = normal(L, 0.1f);
  for (float& v : norm) v += 1.0f;
  for (uint32_t m = 0; m < M; ++m)   // some experts many rows go to, and equal logits at the cut
    for (uint32_t e = 0; e < 14; ++e) y[size_t(m) * IN + e * 3] = 4.0f;
  bias[6] = bias[9];
  const l0::Mem ym = dv.up(y), bm = dv.up(bias), nm = dv.up(norm);

  struct Out {
    std::vector<uint16_t> x, inner, sum;
    std::vector<uint32_t> route, plan;
    std::vector<float> parts;
  };
  const auto run = [&](uint32_t rows) {
    const std::string k = "experts_latent_E512_T10_L768_I" + std::to_string(I);
    const l0::Mem x = dv.zeros(size_t(rows) * L * 2), route = dv.zeros(rows * RW * 4), plan = dv.zeros((PAIRS + 640) * 4),
                  inner = dv.zeros(size_t(rows) * T * I * 2), parts = dv.zeros(size_t(rows) * T * L * 4), state = dv.zeros(4096),
                  sum = dv.zeros(size_t(rows) * L * 2);
    dv.go(k, "experts_latent_in", 1, rows, {p(ym), p(x)});
    dv.go(k, "experts_latent_route", 1, rows, {p(ym), p(bm), p(route)});
    dv.go(k, "experts_latent_plan", 1, rows, {p(route), p(plan)});
    dv.go(k, "experts_latent_up", I / 64, rows * T, {p(plan), p(x), p(tm), p(inner)});
    dv.go(k, "experts_latent_down", L / 32, rows * T, {p(plan), p(inner), PtrArg(tm.as<uint64_t>() + E), p(parts)});
    dv.go(k, "experts_latent_finish", 1, rows, {p(route), p(parts), none(), none(), p(state), arg_val(0u), arg_val(0u), p(nm), p(sum)});
    return Out{dv.rd<uint16_t>(x, size_t(rows) * L), dv.rd<uint16_t>(inner, size_t(rows) * T * I), dv.rd<uint16_t>(sum, size_t(rows) * L),
               dv.rd<uint32_t>(route, rows * RW), dv.rd<uint32_t>(plan, PAIRS + 640), dv.rd<float>(parts, size_t(rows) * T * L)};
  };
  const Out got = run(M);
  std::vector<uint16_t> x(size_t(M) * L);
  for (uint32_t m = 0; m < M; ++m)
    for (uint32_t c = 0; c < L; ++c) x[size_t(m) * L + c] = f32_to_bf16(y[size_t(m) * IN + E + c]);
  same("the experts' input", got.x, to_fp8(x));
  std::vector<uint32_t> order;   // the experts in the order they come up
  std::map<uint32_t, std::vector<uint32_t>> pairs;
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<double> key(E);
    for (uint32_t e = 0; e < E; ++e) key[e] = float(1.0f / (1.0f + std::exp(-y[size_t(m) * IN + e]))) + bias[e];
    std::vector<uint32_t> ids(E);
    std::iota(ids.begin(), ids.end(), 0u);
    std::stable_sort(ids.begin(), ids.end(), [&](uint32_t a, uint32_t b) { return key[a] > key[b]; });
    double sum = 0;
    for (uint32_t s = 0; s < T; ++s) sum += 1.0 / (1.0 + std::exp(-double(y[size_t(m) * IN + ids[s]])));
    for (uint32_t s = 0; s < T; ++s) {
      const uint32_t e = got.route[m * RW + s];
      CHECK_EQ(e, ids[s]);
      CHECK_NEAR(std::bit_cast<float>(got.route[m * RW + T + s]), 3.16 / (1.0 + std::exp(-double(y[size_t(m) * IN + e]))) / sum, 3e-7);
      if (pairs[e].empty()) order.push_back(e);
      pairs[e].push_back(m * T + s);
    }
  }
  CHECK_EQ(got.plan[0], order.size());
  uint32_t first = 0;
  for (size_t i = 0; i < order.size(); ++i) {
    const std::vector<uint32_t>& pr = pairs[order[i]];
    const uint32_t* s = got.plan.data() + SETS + 4 * i;
    CHECK(s[0] == order[i] && s[1] == first && s[2] == pr.size() && s[3] == 0);
    same("an expert's rows", std::vector<uint32_t>(got.plan.begin() + PAIRS + first, got.plan.begin() + PAIRS + first + pr.size()), pr);
    first += uint32_t(pr.size());
  }
  // every product, on the host's twin and on the CPU as it takes part
  std::vector<float> parts(got.parts.size());
  for (const uint32_t e : order)
    for (const uint32_t pair : pairs[e]) {
      const uint16_t* in = got.x.data() + size_t(pair / T) * L;
      if (pair < 3 * T)
        same("an inner row", std::vector<uint16_t>(got.inner.begin() + size_t(pair) * I, got.inner.begin() + size_t(pair + 1) * I),
             latent_ref::inner(up[e % kMats], in));
      mqb::experts::cpu::Job j;
      j.up = up[e % kMats].words.data();
      j.down = down[e % kMats].words.data();
      j.n = 1;
      j.x[0] = in;
      j.out[0] = parts.data() + size_t(pair) * L;
      model::mistral5::cpu_expert(I).run(&j, 1, nullptr, mqb::experts::cpu::Isa::Avx2);
    }
  same("the experts' sums", got.parts, parts);
  std::vector<uint16_t> want(size_t(M) * L);
  std::vector<float> total(size_t(M) * L);
  for (uint32_t m = 0; m < M; ++m) {
    std::vector<float> v(L);
    for (uint32_t c = 0; c < L; ++c) {
      float t = 0;
      for (uint32_t s = 0; s < T; ++s) t = std::fma(std::bit_cast<float>(got.route[m * RW + T + s]), parts[(size_t(m) * T + s) * L + c], t);
      total[size_t(m) * L + c] = t;
      v[c] = rf(t);
    }
    // a lane's three columns stand 256 apart
    float all = 0;
    for (uint32_t sg = 0; sg < 16; ++sg) {
      float lane[16];
      for (uint32_t l = 0; l < 16; ++l) {
        lane[l] = 0;
        for (uint32_t i = 0; i < L / 256; ++i) lane[l] += v[i * 256 + sg * 16 + l] * v[i * 256 + sg * 16 + l];
      }
      all += lanes16(lane);
    }
    const float inv = 1.0f / std::sqrt(all / float(L) + 1e-5f);
    for (uint32_t c = 0; c < L; ++c) want[size_t(m) * L + c] = f32_to_bf16(rf(v[c] * inv) * norm[c]);
  }
  same("the experts' row", got.sum, want);
  const Out one = run(1);
  same("a row alone", one.sum, std::vector<uint16_t>(want.begin(), want.begin() + L));

  // the CPU takes the first three distinct experts that lie in host memory; here: all of the first eight matrices
  {
    const std::string k = "experts_latent_E512_T10_L768_I" + std::to_string(I) + "_CPU";
    constexpr uint32_t R = 4;
    std::vector<uint64_t> at = table;
    const uint64_t host = 1ull << 40;
    for (uint32_t e = 0; e < E; ++e)
      if (e % kMats < 8) at[e] = host + e * 4096ull;
    std::vector<uint32_t> share(64, 0);
    for (uint32_t i = 0; i < 64; ++i) share[i] = std::min(i, 3u);
    std::vector<float> host_y(size_t(R) * T * L, 7.0f);
    const l0::Mem am = dv.up(at), sm = dv.up(share), hy = dv.up(host_y), x4 = dv.zeros(size_t(R) * L * 2), hx = dv.zeros(size_t(R) * L * 2),
                  route = dv.zeros(R * RW * 4), hr = dv.zeros(R * RW * 4), plan = dv.zeros((PAIRS + 640) * 4),
                  parts4 = dv.zeros(size_t(R) * T * L * 4), inner = dv.zeros(size_t(R) * T * I * 2);
    dv.go(k, "experts_latent_in", 1, R, {p(ym), p(x4)});
    dv.go(k, "experts_latent_route", 1, R, {p(ym), p(bm), p(route), p(x4), p(hx), p(hr)});
    dv.go(k, "experts_latent_plan", 1, R, {p(route), p(plan), p(am), arg_val(host), arg_val(uint64_t(E) * 4096), p(sm)});
    same("the CPU's rows", dv.rd<uint16_t>(hx, size_t(R) * L), std::vector<uint16_t>(got.x.begin(), got.x.begin() + size_t(R) * L));
    same("the CPU's route", dv.rd<uint32_t>(hr, R * RW), std::vector<uint32_t>(got.route.begin(), got.route.begin() + R * RW));
    const std::vector<uint32_t> pl = dv.rd<uint32_t>(plan, PAIRS + 640);
    uint32_t taken = 0;
    std::set<uint32_t> cpu;
    for (uint32_t i = 0; i < pl[0]; ++i) {
      const uint32_t* s = pl.data() + SETS + 4 * i;
      const bool mine = s[0] % kMats < 8 && taken < 3;
      CHECK_EQ(s[3], uint32_t(mine));
      if (mine) ++taken, cpu.insert(s[0]);
    }
    CHECK_EQ(taken, 3u);
    dv.go(k, "experts_latent_up", I / 64, R * T, {p(plan), p(x4), p(tm), p(inner)});
    dv.go(k, "experts_latent_down", L / 32, R * T, {p(plan), p(inner), PtrArg(tm.as<uint64_t>() + E), p(parts4), p(hy)});
    const std::vector<float> mixed = dv.rd<float>(parts4, size_t(R) * T * L);
    for (uint32_t pair = 0; pair < R * T; ++pair) {
      const bool mine = cpu.contains(got.route[pair / T * RW + pair % T]);
      for (uint32_t c = 0; c < L; ++c) CHECK_EQ(mixed[size_t(pair) * L + c], mine ? 7.0f : parts[size_t(pair) * L + c]);
    }
  }
  std::printf("experts: %zu distinct ones of %u rows, every launch bitwise the host's and the CPU's\n", order.size(), M);

  // 6. the same rows as a prompt's
  {
    const std::string k = "experts_latent_prompt_E512_T10_L768_I" + std::to_string(I), sort = "experts_prompt_sort_E512_T10";
    const uint32_t blocks = (M + 63) / 64, tmax = (M * T + E * 31) / 32 + (M + 31) / 32, items = (M * T + E * 63) / 64 + (M + 63) / 64;
    const l0::Mem route = dv.up(got.route), xm = dv.up(got.x), cnt = dv.zeros(size_t(blocks) * E * 4), hdr = dv.zeros((8 + E) * 4),
                  tiles = dv.zeros(size_t(tmax) * 8), row_tok = dv.zeros(size_t(tmax) * 32 * 4), it = dv.zeros(size_t(items) * 16),
                  pair_row = dv.zeros(size_t(M) * T * 4), inner = dv.zeros(size_t(tmax) * 32 * I * 2), out = dv.zeros(size_t(tmax) * 32 * L * 4),
                  part = dv.zeros(size_t(M) * L * 2), zero = dv.zeros(size_t(M) * L * 2), row = dv.zeros(size_t(M) * L * 2);
    dv.go(sort, "experts_prompt_sort_hist", blocks, 1, {p(route), p(cnt), arg_val(M)});
    dv.go(sort, "experts_prompt_sort_scan", 1, 1, {p(cnt), p(hdr), p(tiles), p(row_tok), p(it), arg_val(M), arg_val(tmax), arg_val(items)});
    dv.go(sort, "experts_prompt_sort_scatter", blocks, 1, {p(route), p(cnt), p(row_tok), p(pair_row), arg_val(M)});
    dv.go(k, "experts_latent_prompt_up", I / 128, items, {p(it), p(row_tok), p(xm), p(tm), p(inner)});
    dv.go(k, "experts_latent_prompt_down", L / 128, items, {p(it), p(inner), p(tm), p(out)});
    dv.go(k, "experts_latent_prompt_sum", 1, M, {p(route), p(pair_row), p(out), p(part)});
    const std::vector<uint16_t> pt = dv.rd<uint16_t>(part, size_t(M) * L);
    double worst = 0;
    for (uint32_t m = 0; m < M; ++m) {
      double err = 0, size = 0;
      for (uint32_t c = 0; c < L; ++c) {
        const double a = total[size_t(m) * L + c], b = bf16_to_f32(pt[size_t(m) * L + c]);
        err += (a - b) * (a - b);
        size += a * a;
      }
      worst = std::max(worst, std::sqrt(err / size));
    }
    CHECK(worst < 0.004);   // bf16's own rounding is 0.002
    for (const bool peer : {false, true}) {   // an empty part of the other card changes nothing
      dv.go(k, "experts_latent_prompt_norm", 1, M, {p(part), peer ? p(zero) : none(), p(nm), p(row)});
      const std::vector<uint16_t> r = dv.rd<uint16_t>(row, size_t(M) * L);
      double ab = 0, aa = 0, bb = 0;
      for (size_t i = 0; i < r.size(); ++i) {
        const double a = bf16_to_f32(want[i]), b = bf16_to_f32(r[i]);
        ab += a * b;
        aa += a * a;
        bb += b * b;
      }
      CHECK(ab / std::sqrt(aa * bb) > 0.99999);
    }
    std::printf("experts of a prompt: a row's sum %.2g off the step's\n", worst);
  }
}

}  // namespace

int main(int argc, char** argv) {
  const std::string only = argc > 1 ? argv[1] : "";
  Dev dv;
  const auto part = [&](const char* name, void (*fn)(Dev&)) {
    if (only.empty() || only == name) fn(dv);
  };
  part("linears", linears);
  part("streams", streams);
  part("deltas", deltas<12>);
  part("deltas", deltas<24>);
  part("tokens", token_attention);
  part("best", best_ids<131072>);
  part("best", best_ids<262144>);
  part("experts", experts<2048>);
  part("experts", experts<4096>);
  std::puts("any_rows_test: OK");
}
