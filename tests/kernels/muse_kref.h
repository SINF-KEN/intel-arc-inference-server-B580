#pragma once
// The host side of Muse Glimmer 1.5's kernel tests: the model's operations as the qat recipe of
// tools/oracle/muse_ref.py defines them (its docstring lists every rounding), with common/fq4.h for the quantised
// forms, and the inputs that let a kernel be held to them bit for bit.
//
// A kernel is free in two things the recipe does not fix: the order of an fp32 sum, and the last units of exp and
// tanh. The tests take both out of the result instead of copying them:
//   - sums: rows on a grid (every value k * 2^e with a small integer k), so every partial sum of the squares or the
//     products is an integer below 2^24 in units of one quantum and any order gives the same fp32 word. sum_sq() and
//     dot() return the sum and say whether it is exact in that sense. A row off the grid is held to the recipe for
//     some sum within the error any order can make (rstd_window, any_r): the bytes of the whole row must be the
//     recipe's for one such sum.
//   - exp and tanh: the value is computed in double, and bf16_decided() says whether its bf16 rounding is the same
//     over the whole error the function is allowed (kTransRel). A test draws its inputs again until every element is
//     decided, so the bytes are fixed.
// What is left is one IEEE fp32 operation after another in the recipe's order, written here from the recipe.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <numeric>
#include <random>
#include <string>
#include <vector>

#include "common/bf16.h"
#include "common/fq4.h"
#include "kernels/kernels.h"
#include "kernels/shape_suffix.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"

namespace muse_kref {

// config.json's text_config (MConfig in muse_ref.py)
constexpr uint32_t kHidden = 6656, kInter = 19968, kQHeads = 32, kKvHeads = 2, kHd = 128, kVocab = 202048;
constexpr uint32_t kWindow = 2048, kRing = 8192;
constexpr float kRmsEps = 1e-5f, kPostEps = 1e-8f, kQkScale = 3.87f;
constexpr float kOutMult = 0.19611613513818404f, kCap = 20.0f;
constexpr double kRopeTheta = 500000.0;

using common::bf16_to_f32;
using common::f16_to_f32;
using common::f32_to_bf16;
using common::f32_to_f16_rne;

inline float rf(float f) { return bf16_to_f32(f32_to_bf16(f)); }
inline float f16r(float f) { return f16_to_f32(f32_to_f16_rne(f)); }

// ---------------------------------------------------------------------------------------------------------------
// sums that do not depend on their order

// The exponent of x's lowest set bit (x finite, not 0).
inline int lsb_exp(float x) {
  uint32_t u;
  std::memcpy(&u, &x, 4);
  const int e = int((u >> 23) & 0xFF);
  uint32_t man = u & 0x7FFFFFu;
  if (e) man |= 0x800000u;
  return (e ? e : 1) - 150 + __builtin_ctz(man);
}
struct Sum {
  double v = 0;        // the sum (double holds it exactly for every input the tests make)
  bool exact = true;   // every fp32 partial sum in any order is exact, so `v` is the fp32 result
  float f() const { return float(v); }
};
// sum of |t_i| in units of 2^q below 2^24: every partial sum is an integer of at most 24 bits.
inline Sum certify(double sum, double sum_abs, int q, bool any) {
  return {sum, !any || std::ldexp(sum_abs, -q) < 16777216.0};
}
inline Sum sum_sq(const float* x, size_t n) {
  double s = 0;
  int q = 1 << 20;
  bool any = false;
  for (size_t i = 0; i < n; ++i)
    if (x[i] != 0.0f) {
      s += double(x[i]) * x[i];
      q = std::min(q, 2 * lsb_exp(x[i]));
      any = true;
    }
  return certify(s, s, q, any);
}
inline Sum sum_sq(const std::vector<float>& x) { return sum_sq(x.data(), x.size()); }
// sum of a[i] * b[i * stride_b]
inline Sum dot(const float* a, const float* b, size_t n, size_t stride_b = 1) {
  double s = 0, sa = 0;
  int q = 1 << 20;
  bool any = false;
  for (size_t i = 0; i < n; ++i) {
    const float y = b[i * stride_b];
    if (a[i] != 0.0f && y != 0.0f) {
      const double p = double(a[i]) * y;
      s += p;
      sa += std::fabs(p);
      q = std::min(q, lsb_exp(a[i]) + lsb_exp(y));
      any = true;
    }
  }
  return certify(s, sa, q, any);
}
// The largest k for a grid row of n values whose squares sum exactly: n * k^2 < 2^24, and k a bf16 mantissa.
inline int grid_kmax(size_t n) { return std::min(255, int(std::sqrt(16777215.0 / double(n)))); }
// n values k * 2^e, k uniform in [-kmax, kmax], as bf16 words.
inline std::vector<uint16_t> grid_row(std::mt19937& rng, size_t n, int e, int kmax) {
  std::uniform_int_distribution<int> d(-kmax, kmax);
  std::vector<uint16_t> v(n);
  for (auto& x : v) x = f32_to_bf16(std::ldexp(float(d(rng)), e));
  return v;
}
inline std::vector<float> widen(const uint16_t* b, size_t n) {
  std::vector<float> v(n);
  for (size_t i = 0; i < n; ++i) v[i] = bf16_to_f32(b[i]);
  return v;
}
inline std::vector<float> widen(const std::vector<uint16_t>& b) { return widen(b.data(), b.size()); }
inline std::vector<uint16_t> narrow(const std::vector<float>& f) {
  std::vector<uint16_t> v(f.size());
  for (size_t i = 0; i < f.size(); ++i) v[i] = f32_to_bf16(f[i]);
  return v;
}

// ---------------------------------------------------------------------------------------------------------------
// the recipe's operations

// F.rms_norm's factor in fp32: rsqrt(mean(x^2) + eps), torch's rsqrt being 1 / sqrt.
inline float rstd(float sum_squares, size_t n, float eps) { return 1.0f / std::sqrt(sum_squares / float(n) + eps); }
// A zero-centred gain as the recipe holds it: bf16(w + 1) in fp32. The final norm's plain gain is bf16(w).
inline float centred_gain(float w) { return rf(rf(w) + 1.0f); }
// A layer norm or the final norm of the bf16 row x: (x * r) * gain in fp32, rounded once. *exact says whether the
// result is free of the sum's order.
inline std::vector<float> norm_gain(const std::vector<float>& x, const float* gain, float eps, bool* exact) {
  const Sum s = sum_sq(x);
  *exact = *exact && s.exact;
  const float r = rstd(s.f(), x.size(), eps);
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = rf(x[i] * r * gain[i]);
  return y;
}
// A weightless norm (the embedding's, a q or k head's): x * r in fp32, rounded once.
inline std::vector<float> norm_plain(const std::vector<float>& x, float eps, bool* exact) {
  const Sum s = sum_sq(x);
  *exact = *exact && s.exact;
  const float r = rstd(s.f(), x.size(), eps);
  std::vector<float> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = rf(x[i] * r);
  return y;
}
// The F.rms_norm factors a kernel may hold for a row: the one value when the sum of squares is exact; otherwise every
// factor from a sum within the error of n - 1 fp32 additions of non-negative terms in any order, each term a rounded
// product: (n + 1) * 2^-24 relative, widened by one fp32 step each side.
struct RWin {
  float lo, hi;
};
inline RWin rstd_window(const Sum& s, size_t n, float eps) {
  if (s.exact) {
    const float r = rstd(s.f(), n, eps);
    return {r, r};
  }
  const double d = double(n + 1) * 0x1p-24;
  const float lo = rstd(float(s.v * (1 + d)), n, eps), hi = rstd(float(s.v * (1 - d)), n, eps);
  return {std::nextafter(lo, 0.0f), std::nextafter(hi, INFINITY)};
}
// Whether f(r) holds for some factor of the window (f compares a whole row's bytes).
template <class F>
inline bool any_r(RWin w, F&& f) {
  for (float r = w.lo;; r = std::nextafter(r, INFINITY)) {
    if (f(r)) return true;
    if (r >= w.hi) return false;
  }
}
// The int8 activation of a row of bf16 values (quantize_per_token_int8): what a linear reads, bf16(c * s).
struct Act {
  std::vector<int8_t> codes;
  uint16_t scale16 = 0;
  float scale() const { return f16_to_f32(scale16); }
};
inline Act act(const std::vector<uint16_t>& x) {
  Act a;
  a.codes.resize(x.size());
  a.scale16 = common::act_int8(x.data(), uint32_t(x.size()), a.codes.data());
  return a;
}
// What a linear reads for the row: bf16(c * s) as the oracle holds it (common::act_int8_value: a code of 0 keeps x's
// sign). zeros_equal() compares where only the value matters.
inline std::vector<uint16_t> act_values(const std::vector<uint16_t>& x) {
  const Act a = act(x);
  std::vector<uint16_t> v(x.size());
  for (size_t i = 0; i < x.size(); ++i) v[i] = common::act_int8_value(x[i], a.codes[i], a.scale16);
  return v;
}
inline std::vector<uint16_t> act_values(const std::vector<float>& x) { return act_values(narrow(x)); }
// RoPE's angle table of one position as the recipe builds it (rope_cos_sin): inv = 1 / theta^(2i / d) in fp32,
// f = float(pos) * inv, cos and sin in fp32: [64] cos then [64] sin. `cs_d` (optional) gets cos and sin of the same
// fp32 angle in double, for the tests that ask how far a table entry is from the correctly rounded one.
inline void rope_row(uint32_t pos, float* cs, double* cs_d = nullptr) {
  for (uint32_t i = 0; i < kHd / 2; ++i) {
    const float inv = 1.0f / std::pow(float(kRopeTheta), float(2 * i) / float(kHd));
    const float f = float(pos) * inv;
    cs[i] = std::cos(f);
    cs[kHd / 2 + i] = std::sin(f);
    if (cs_d) {
      cs_d[i] = std::cos(double(f));
      cs_d[kHd / 2 + i] = std::sin(double(f));
    }
  }
}
// apply_rope's qat branch on one head in the release's half-split order, with the table row the kernel is given:
// (x1 c - x2 s | x1 s + x2 c) in fp32, rounded once.
inline std::vector<float> rope_apply(const std::vector<float>& x, const float* cs) {
  std::vector<float> y(kHd);
  for (uint32_t i = 0; i < kHd / 2; ++i) {
    const float c = cs[i], s = cs[kHd / 2 + i], x1 = x[i], x2 = x[kHd / 2 + i];
    y[i] = rf(x1 * c - x2 * s);
    y[kHd / 2 + i] = rf(x1 * s + x2 * c);
  }
  return y;
}

// ---------------------------------------------------------------------------------------------------------------
// exp and tanh

// The relative error allowed to a kernel's fp32 chain around one exp or tanh: OpenCL gives exp 3 ulp and tanh 5 ulp;
// the divide, add and multiplies around them add under 3 more. 8 ulp of fp32 = 2^-20.
constexpr double kTransRel = 0x1p-20;
// Round a positive or negative double to bf16, nearest even (normal range only: the callers stay far from 2^-126).
inline uint16_t bf16_of(double v) {
  if (v == 0) return std::signbit(v) ? 0x8000 : 0;
  int e;
  const double m = std::frexp(std::fabs(v), &e);          // [0.5, 1)
  double k = std::nearbyint(std::ldexp(m, 8));             // 128..256, ties to even
  if (k == 256) {
    k = 128;
    ++e;
  }
  const uint32_t exp = uint32_t(e - 1 + 127);
  return uint16_t((std::signbit(v) ? 0x8000u : 0u) | (exp << 7) | (uint32_t(k) & 0x7Fu));
}
// Whether every value within `rel` of v rounds to the same bf16 word; *out gets it.
inline bool bf16_decided(double v, uint16_t* out, double rel = kTransRel) {
  *out = bf16_of(v);
  if (v == 0) return true;
  if (std::fabs(v) < 0x1p-100) return false;
  return bf16_of(v * (1 - rel)) == *out && bf16_of(v * (1 + rel)) == *out;
}
inline double sigmoid_d(double x) { return 1.0 / (1.0 + std::exp(-x)); }

// ---------------------------------------------------------------------------------------------------------------
// the card

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence f{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  std::vector<l0::Mem> mems;
  void* alloc(size_t bytes) {
    mems.emplace_back(ctx, l0::MemKind::Device, std::max<size_t>(bytes, 64));
    return mems.back().ptr();
  }
  template <class T>
  void* up(const std::vector<T>& v) {
    void* p = alloc(v.size() * sizeof(T));
    if (!v.empty()) imm.copy(p, v.data(), v.size() * sizeof(T));
    return p;
  }
  template <class T>
  void put(void* p, const std::vector<T>& v) {
    if (!v.empty()) imm.copy(p, v.data(), v.size() * sizeof(T));
  }
  // `bytes` of `pattern` bytes: the tests fill outputs with 0xA5 so a word a kernel must write and does not shows.
  void* filled(size_t bytes, uint8_t pattern = 0) {
    std::vector<uint8_t> z(bytes, pattern);
    return up(z);
  }
  template <class T>
  std::vector<T> down(const void* p, size_t n) {
    std::vector<T> v(n);
    if (n) imm.copy(v.data(), p, n * sizeof(T));
    return v;
  }
  void run(l0::Kernel& k, uint32_t gx, uint32_t gy = 1, uint32_t gz = 1) {
    l0::CmdList list = l0::CmdList::regular(ctx);
    list.launch(k, gx, gy, gz);
    list.close();
    q.execute(list, &f);
    f.wait();
  }
  // Drop the buffers made so far (a test section's), keeping the device and what alloc_kept() made.
  void release() { mems.clear(); }
  std::vector<l0::Mem> kept;
  void* alloc_kept(size_t bytes) {
    kept.emplace_back(ctx, l0::MemKind::Device, std::max<size_t>(bytes, 64));
    return kept.back().ptr();
  }
};

// ---------------------------------------------------------------------------------------------------------------
// a global layer's cache in the pool's pages (kernels::kv_paged's builds)

constexpr uint32_t kPage = kernels::kKvPage;

// The page table of a few slots, `per` entries each, and the pool behind it. The held pages lie in shuffled order, so two
// slots' pages interleave; an entry that holds no page names a page of the pool nobody holds.
struct PageMap {
  struct Held {
    uint32_t slot, index, page;
  };
  std::vector<uint32_t> table;
  std::vector<Held> held;
  uint32_t first = 0, per = 0, pages = 0;   // the lists' slot 0 is the table's slot `first`
  size_t row(uint32_t slot, uint32_t pos) const {
    return size_t(table[size_t(first + slot) * per + pos / kPage]) * kPage + pos % kPage;
  }
  // a tensor of the flat cache - `slot_rows` rows of `row_bytes` a slot - in the pool; all ones where no key was
  void* copy(Dev& dev, const void* flat, size_t row_bytes, size_t slot_rows) const {
    const size_t bytes = size_t(pages) * kPage * row_bytes;
    void* p = dev.alloc(bytes);
    dev.imm.fill(p, 0xFFFFFFFFu, bytes);
    for (const Held& h : held) {
      const size_t at = size_t(h.index) * kPage, n = std::min<size_t>(kPage, slot_rows - at);
      dev.imm.copy(static_cast<char*>(p) + size_t(h.page) * kPage * row_bytes,
                   static_cast<const char*>(flat) + (size_t(h.slot) * slot_rows + at) * row_bytes, n * row_bytes);
    }
    return p;
  }
};
// `last`: each slot's last position, whose page is the last it holds.
inline PageMap page_map(std::mt19937& rng, const std::map<uint32_t, uint32_t>& last, uint32_t first, uint32_t per) {
  PageMap m;
  m.first = first;
  m.per = per;
  for (const auto& [slot, pos] : last)
    for (uint32_t i = 0; i <= pos / kPage; ++i) m.held.push_back({slot, i, 0});
  m.pages = uint32_t(m.held.size()) + 1;
  std::vector<uint32_t> order(m.pages);
  std::iota(order.begin(), order.end(), 0u);
  std::shuffle(order.begin(), order.end(), rng);
  if (order[0] == 0) std::swap(order[0], order.back());   // the first page is never where the flat cache has it
  m.table.assign(size_t(first + last.rbegin()->first + 1) * per, order.back());
  for (size_t i = 0; i < m.held.size(); ++i) {
    m.held[i].page = order[i];
    m.table[size_t(first + m.held[i].slot) * per + m.held[i].index] = order[i];
  }
  return m;
}
// The builds of a global layer's kernel, each held to the model and to the first one's bytes: flat and on the pool, at
// the register count it ships with and at the other one, `regs`.
struct Build {
  std::string sfx;
  bool paged;
};
inline std::vector<Build> global_builds(const std::string& regs) {
  return {{"", false}, {regs, false}, {kernels::kv_paged(""), true}, {kernels::kv_paged("") + regs, true}};
}

// ---------------------------------------------------------------------------------------------------------------
// comparing

struct Tally {
  size_t bad = 0, checks = 0;
  void fail(const std::string& what, size_t n, size_t of) {
    if (n) std::fprintf(stderr, "FAIL %s: %zu of %zu differ\n", what.c_str(), n, of);
    bad += n;
    ++checks;
  }
};
template <class T>
inline void same(Tally& t, const std::vector<T>& got, const std::vector<T>& want, const std::string& what) {
  size_t n = 0;
  for (size_t i = 0; i < want.size(); ++i)
    if (std::memcmp(&got[i], &want[i], sizeof(T)) != 0 && n++ < 4)
      std::fprintf(stderr, "%s[%zu]: card 0x%llX, host 0x%llX\n", what.c_str(), i,
                   (unsigned long long)(uint64_t(got[i]) & (sizeof(T) == 8 ? ~0ull : (1ull << (8 * sizeof(T))) - 1)),
                   (unsigned long long)(uint64_t(want[i]) & (sizeof(T) == 8 ? ~0ull : (1ull << (8 * sizeof(T))) - 1)));
  t.fail(what, n, want.size());
}
inline void same(Tally& t, const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
  size_t n = 0;
  for (size_t i = 0; i < want.size(); ++i)
    if (std::memcmp(&got[i], &want[i], 4) != 0 && n++ < 4)
      std::fprintf(stderr, "%s[%zu]: card %.9g, host %.9g\n", what.c_str(), i, double(got[i]), double(want[i]));
  t.fail(what, n, want.size());
}
// bf16 words equal, +0 and -0 taken as one value (an activation's zero: see act_values()).
inline void zeros_equal(Tally& t, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want,
                        const std::string& what) {
  size_t n = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const bool eq = got[i] == want[i] || ((got[i] | want[i]) & 0x7FFF) == 0;
    if (!eq && n++ < 4)
      std::fprintf(stderr, "%s[%zu]: card 0x%04X, host 0x%04X\n", what.c_str(), i, got[i], want[i]);
  }
  t.fail(what, n, want.size());
}
// Every word of [from, from + n) still holds the fill pattern: the kernel wrote nothing there.
inline void untouched(Tally& t, const std::vector<uint8_t>& got, size_t from, size_t n, uint8_t pattern,
                      const std::string& what) {
  size_t bad = 0;
  for (size_t i = from; i < from + n; ++i) bad += got[i] != pattern;
  t.fail(what + " (written outside its rows)", bad, n);
}
inline int finish(const Tally& t, const char* name) {
  if (t.bad) {
    std::fprintf(stderr, "%s: %zu values differ over %zu checks\n", name, t.bad, t.checks);
    return 1;
  }
  std::printf("%s OK (%zu checks)\n", name, t.checks);
  return 0;
}

}  // namespace muse_kref
