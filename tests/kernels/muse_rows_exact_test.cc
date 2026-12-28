// muse_prep.cl's row kernels on the card, each against the model's definition (tools/oracle/muse_ref.py's qat recipe
// through kernels/muse_kref.h and common/fq4.h), bit for bit, in every build the engine launches:
//
//   the plain step and the verify lists (1, 2, 4, 8, 16 rows; one card's widths and a card of two's):
//     muse_embed, muse_norm_q, muse_attn_prep (a sliding layer's ring, a global layer's 4-bit cache), muse_post_a,
//     muse_post_h, muse_post_norm_q, muse_swiglu_q_sg, muse_quant_row, muse_head, muse_sig_table, muse_silu_table
//   the prompt pass (chunks of 1, 15, 16, 17, 63, 64, 65, 320, 321 and 4,096 rows; `l0` and `l0-int8`):
//     muse_embed, muse_norm_q, muse_attn_prep, muse_attn_prep_sl, muse_gate_q_tab, muse_post_add_q,
//     muse_swiglu_q_tab
//
// A row's sum of squares is the one thing the recipe leaves to the kernel (its order). Rows on a grid make every order
// give the same fp32 sum, so their bytes are fixed; rows off the grid must equal the recipe for one sum within the
// error any order can make (muse_kref.h). The gate and SwiGLU read exp: their inputs are drawn so the bf16 result is
// the same over the whole error exp is allowed, or they go through the card's tables, which are checked entry by
// entry against double first. Only muse_head's fp32 logits (tanh, not rounded) carry a bound: 2^-20 relative.
//
// Inputs reach what prompts reach: all-zero rows, rows the norm's eps dominates, rows whose activation scale is the
// 2^-24 floor or a subnormal half, a zero span and the largest and smallest scales in a 4-bit K/V group, positions
// 0, 2,047 / 2,048, 8,191 / 8,192 (the ring's wrap inside a list or chunk) and 1,000,000, several requests' rows
// (per-row position and slot words), and lists with fewer active rows than the build holds.
//
// A global layer's muse_attn_prep runs flat and on the KV pool (page_map: pages in shuffled order, slots' pages
// interleaved, the 16th slot at 1,048,576 positions each), in builds of 128 and of 256 registers a thread; every build
// is held to the recipe, and to the shipped flat build's bytes.
//
//   muse_rows_exact_test [step|prompt]    (default: both)
#include <array>
#include <map>
#include <memory>

#include "check.h"
#include "kernels/muse_kref.h"

namespace {
using namespace muse_kref;

struct Widths {
  const char* sfx;   // the build suffix: "" one card, "_TP" a card of two
  uint32_t inter, qh, kvh, vocab;
  uint32_t qn() const { return qh * kHd; }
  uint32_t kvn() const { return kvh * kHd; }
  uint32_t qkvg() const { return 2 * qn() + 2 * kvn(); }
};
const Widths kOne{"", 19968, 32, 2, 202048}, kTwo{"_TP", 9984, 16, 1, 101024};
constexpr uint8_t kFill = 0xA5;
constexpr uint32_t kCtrlWords = 128, kCtrlRowPos = 64, kCtrlRowSlot = 80, kCtrlKvStride = 96;

std::mt19937 rng(1505);

enum Cls { kGrid, kGridBig, kGridSmall, kGridTiny, kZero, kSpike, kReal, kRealSmall, kNCls };
bool exact_cls(int c) { return c != kReal && c != kRealSmall; }
// A row of n bf16 values. The grid classes sum exactly in any order; kGridSmall and kGridTiny are rows the norm's eps
// dominates, kGridTiny's activation takes the 2^-24 scale floor.
std::vector<uint16_t> row_of(int c, size_t n) {
  const int km = grid_kmax(n);
  std::vector<uint16_t> v(n, 0);
  switch (c) {
    case kGrid: return grid_row(rng, n, -4, km);
    case kGridBig: return grid_row(rng, n, 20, km);
    case kGridSmall: return grid_row(rng, n, -14, km);
    case kGridTiny: return grid_row(rng, n, -30, km);
    case kZero:
      for (size_t i = 0; i < n; i += 3) v[i] = 0x8000;   // -0 among the zeros
      return v;
    case kSpike:
      v[rng() % (n - 1)] = f32_to_bf16(1.0f);
      v[n - 1] = f32_to_bf16(-0.75f);
      return v;
    default: {
      std::normal_distribution<float> nd(0.0f, c == kReal ? 1.0f : 1e-3f);
      for (auto& x : v) x = f32_to_bf16(nd(rng));
      return v;
    }
  }
}
// A row an activation reads with no norm before it (the gated attention output): the classes, with kGridBig's place
// taken by a row whose scale is near the largest fp16 (one value of -8e6: scale 62992) - above 65504 x 127 the
// format has no scale.
std::vector<uint16_t> act_row_of(int c, size_t n) {
  if (c != kGridBig) return row_of(c, n);
  std::vector<uint16_t> v = row_of(kReal, n);
  v[n / 3] = f32_to_bf16(-8.0e6f);
  return v;
}
// Row m's class in a launch of `rows` rows: every class in turn; past the first 24 rows only the exact ones (a row
// off the grid is searched over its window of sums).
int cls_at(uint32_t m, uint32_t shift) {
  const int c = int((m + shift) % kNCls);
  return m < 24 || exact_cls(c) ? c : int(kGrid + (m % 4));
}
// Zero-centred gains bf16(1 + w), with a zero and a negative one among them.
std::vector<float> gains(size_t n) {
  std::normal_distribution<float> nd(0.0f, 0.1f);
  std::vector<float> g(n);
  for (auto& x : g) x = centred_gain(nd(rng));
  g[5] = centred_gain(-1.0f);
  g[6] = centred_gain(-2.0f);
  return g;
}
template <class T>
std::vector<T> slice(const std::vector<T>& v, size_t off, size_t n) {
  return std::vector<T>(v.begin() + off, v.begin() + off + n);
}
template <class T>
size_t diff(const std::vector<T>& a, const std::vector<T>& b) {
  size_t n = a.size() == b.size() ? 0 : 1;
  for (size_t i = 0; i < std::min(a.size(), b.size()); ++i) n += std::memcmp(&a[i], &b[i], sizeof(T)) != 0;
  return n;
}
// One row of the int8 prompt pass: the codes, the scale (the fp16 value as fp32) and each 256-group's sum of codes.
struct I8Row {
  std::vector<int8_t> c;
  float s = 0;
  std::vector<float> sum;
};
size_t diff(const I8Row& a, const I8Row& b) { return diff(a.c, b.c) + (a.s != b.s) + diff(a.sum, b.sum); }
I8Row i8_of(const std::vector<uint16_t>& y) {
  const Act a = act(y);
  I8Row r{a.codes, a.scale(), std::vector<float>(y.size() / 256)};
  for (size_t g = 0; g < r.sum.size(); ++g) {
    int s = 0;
    for (size_t j = 0; j < 256; ++j) s += a.codes[g * 256 + j];
    r.sum[g] = float(s);
  }
  return r;
}
// The card's row is make(r) for some factor r of the window, every factor tried (a head of 128: under 70 factors); a
// failure counts the differences at its first factor.
template <class T, class F>
void some_r(Tally& t, RWin w, const T& got, F&& make, const std::string& what) {
  const bool ok = any_r(w, [&](float r) { return diff(make(r), got) == 0; });
  if (!ok)
    std::fprintf(stderr, "%s: no factor in [%.9g, %.9g] gives the card's row (%zu values differ at the first)\n",
                 what.c_str(), double(w.lo), double(w.hi), diff(make(w.lo), got));
  t.fail(what, ok ? 0 : 1, 1);
}
int key16(uint16_t v) { return (v & 0x8000) ? -int(v & 0x7FFF) : int(v); }
uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
float flt(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
int sign_of(float p) { return p > 0 ? 1 : p < 0 ? -1 : 0; }
// Narrows [a, b] (the bit patterns of positive fp32 factors, a <= b) to the factors r with val(k, r) == want(k) at
// every k < n. val(k, .) is monotone in r - rising where dir(k) > 0, falling where < 0, constant at 0 - because every
// rounding and clamp keeps the order; so each k allows one interval, found by bisection. False when none is left.
template <class Val, class Dir, class Want>
bool narrow_r(uint32_t& a, uint32_t& b, size_t n, Val&& val, Dir&& dir, Want&& want) {
  for (size_t k = 0; k < n; ++k) {
    const int d = dir(k), tgt = want(k);
    const int va = val(k, flt(a)), vb = val(k, flt(b));
    if (va == tgt && vb == tgt) continue;
    if (d == 0) return false;
    auto below = [&](int v) { return d > 0 ? v < tgt : v > tgt; };   // the factor is too small
    auto above = [&](int v) { return d > 0 ? v > tgt : v < tgt; };   // too large
    if (above(va) || below(vb)) return false;
    if (below(va)) {
      uint32_t lo = a, hi = b;   // val(lo) below, val(hi) not
      while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        (below(val(k, flt(mid))) ? lo : hi) = mid;
      }
      a = hi;
      if (above(val(k, flt(a)))) return false;
    }
    if (above(vb)) {
      uint32_t lo = a, hi = b;   // val(lo) not above, val(hi) above
      while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        (above(val(k, flt(mid))) ? hi : lo) = mid;
      }
      b = lo;
    }
  }
  return true;
}
// The card's row is bf16(out(k, r)) at every k for some factor r of the window (a grid row's window is one factor).
// out(k, .) rises with r where dir(k) > 0.
template <class Out, class Dir>
void row_some_r(Tally& t, RWin w, const std::vector<uint16_t>& got, Out&& out, Dir&& dir, const std::string& what) {
  uint32_t a = bits(w.lo), b = bits(w.hi);
  bool ok = narrow_r(
      a, b, got.size(), [&](size_t k, float r) { return key16(f32_to_bf16(out(k, r))); }, dir,
      [&](size_t k) { return key16(got[k]); });
  for (size_t k = 0; ok && k < got.size(); ++k) ok = f32_to_bf16(out(k, flt(a))) == got[k];
  if (!ok) {
    size_t n = 0;
    for (size_t k = 0; k < got.size(); ++k) n += f32_to_bf16(out(k, w.lo)) != got[k];
    std::fprintf(stderr, "%s: no factor in [%.9g, %.9g] gives the card's row (%zu values differ at the first)\n",
                 what.c_str(), double(w.lo), double(w.hi), n);
  }
  t.fail(what, ok ? 0 : 1, 1);
}
// The card's activation of the row y(., r) for some factor r of the window: bf16 values (got16) or the int8 pass's
// codes, scale and sums (got8). y(k, r) is the bf16-valued fp32 the activation reads, rising with r where
// dir(k) > 0. The scale follows the row's largest |y|, which rises with r too: the window is walked one scale at a
// time.
template <class Y, class Dir>
void act_some_r(Tally& t, RWin w, size_t n, Y&& y, Dir&& dir, const uint16_t* got16, const I8Row* got8,
                const std::string& what) {
  auto scale_of = [&](float r) {
    float am = 0;
    for (size_t k = 0; k < n; ++k) am = std::max(am, std::fabs(y(k, r)));
    return f16r(std::max(am * float(1.0 / 127.0), 0x1p-24f));
  };
  auto code = [](float v, float s) { return std::clamp(std::nearbyint(v / s), -127.0f, 127.0f); };
  auto row_at = [&](float r) {
    std::vector<uint16_t> v(n);
    for (size_t k = 0; k < n; ++k) v[k] = f32_to_bf16(y(k, r));
    return v;
  };
  auto equal_at = [&](float r) {
    return got8 ? diff(i8_of(row_at(r)), *got8) == 0
                : diff(act_values(row_at(r)), std::vector<uint16_t>(got16, got16 + n)) == 0;
  };
  bool ok = false;
  const uint32_t end = bits(w.hi);
  for (uint32_t a = bits(w.lo); !ok;) {
    const float s = scale_of(flt(a));
    uint32_t b = end;
    if (scale_of(flt(end)) != s) {
      uint32_t lo = a, hi = end;   // the last factor with this scale
      while (hi - lo > 1) {
        const uint32_t mid = lo + (hi - lo) / 2;
        (scale_of(flt(mid)) == s ? lo : hi) = mid;
      }
      b = lo;
    }
    uint32_t fa = a, fb = b;
    const bool hit =
        got8 ? got8->s == s && narrow_r(
                                   fa, fb, n, [&](size_t k, float r) { return int(code(y(k, r), s)); }, dir,
                                   [&](size_t k) { return int(got8->c[k]); })
             : narrow_r(
                   fa, fb, n, [&](size_t k, float r) { return key16(f32_to_bf16(code(y(k, r), s) * s)); }, dir,
                   [&](size_t k) { return key16(got16[k]); });
    ok = hit && equal_at(flt(fa));
    if (b == end) break;
    a = b + 1;
  }
  if (!ok)
    std::fprintf(stderr, "%s: no factor in [%.9g, %.9g] gives the card's activation\n", what.c_str(), double(w.lo),
                 double(w.hi));
  t.fail(what, ok ? 0 : 1, 1);
}
template <class T>
void exact(Tally& t, const T& got, const T& want, const std::string& what) {
  const size_t n = diff(got, want);
  if (n) std::fprintf(stderr, "%s: %zu values differ\n", what.c_str(), n);
  t.fail(what, n ? 1 : 0, 1);
}
// The int8 outputs of a prompt-pass row kernel, sized as the engine sizes them: codes [Mp][n], scales [Mp], group sums
// [n / 256][Mp], Mp the chunk rounded up to 128 rows.
struct I8Bufs {
  uint32_t Mp, n;
  void *xq, *xs, *xsum;
  I8Bufs(Dev& dev, uint32_t C, uint32_t n_)
      : Mp((C + 127) / 128 * 128),
        n(n_),
        xq(dev.filled(size_t(Mp) * n, kFill)),
        xs(dev.filled(size_t(Mp) * 4, kFill)),
        xsum(dev.filled(size_t(n / 256) * Mp * 4, kFill)) {}
  void bind(l0::Kernel& k, uint32_t at) const {
    k.arg_ptr(at, xq);
    k.arg_ptr(at + 1, xs);
    k.arg_ptr(at + 2, xsum);
    k.arg(at + 3, Mp);
  }
  // rows [0, C) as written, and the rest of every buffer still the fill pattern
  std::vector<I8Row> rows(Dev& dev, uint32_t C, Tally& t, const std::string& what) const {
    const auto q = dev.down<int8_t>(xq, size_t(Mp) * n);
    const auto s = dev.down<float>(xs, Mp);
    const auto u = dev.down<float>(xsum, size_t(n / 256) * Mp);
    std::vector<I8Row> out(C);
    for (uint32_t m = 0; m < C; ++m) {
      out[m] = {slice(q, size_t(m) * n, n), s[m], std::vector<float>(n / 256)};
      for (uint32_t g = 0; g < n / 256; ++g) out[m].sum[g] = u[size_t(g) * Mp + m];
    }
    size_t bad = 0;
    float pat;
    std::memset(&pat, kFill, 4);
    for (size_t i = size_t(C) * n; i < q.size(); ++i) bad += uint8_t(q[i]) != kFill;
    for (uint32_t m = C; m < Mp; ++m) {
      bad += std::memcmp(&s[m], &pat, 4) != 0;
      for (uint32_t g = 0; g < n / 256; ++g) bad += std::memcmp(&u[size_t(g) * Mp + m], &pat, 4) != 0;
    }
    t.fail(what + " (written past the chunk's rows)", bad, size_t(Mp - C) * n);
    return out;
  }
};

// ---------------------------------------------------------------------------------------------------------------
// the embedding: an int4 row (the release's layout), then the weightless norm

void embed(Dev& dev, l0::Module& mod, uint32_t rows, Tally& t, const std::string& tag) {
  const uint32_t R = 8, G = kHidden / 256;
  std::vector<uint8_t> codes(size_t(R) * kHidden / 2);
  for (auto& c : codes) c = uint8_t(rng());
  std::fill(codes.begin() + 1 * (kHidden / 2), codes.begin() + 2 * (kHidden / 2), 0x88);   // row 1: all zero
  std::fill(codes.begin() + 6 * (kHidden / 2), codes.begin() + 7 * (kHidden / 2), 0x88);   // row 6: one group lives
  for (uint32_t i = 7 * 128; i < 8 * 128; ++i) codes[6 * (kHidden / 2) + i] = uint8_t(rng());
  std::vector<uint16_t> sc(size_t(R) * G), of(sc.size());
  std::uniform_real_distribution<float> us(1e-3f, 2e-2f), uo(-15.0f, 0.0f);
  const float whole[3] = {-8.0f, -7.0f, -9.0f};
  for (uint32_t g = 0; g < G; ++g) {
    auto set = [&](uint32_t r, uint16_t s, uint16_t o) {
      sc[size_t(r) * G + g] = s;
      of[size_t(r) * G + g] = o;
    };
    set(0, f32_to_f16_rne(g % 2 ? 0x1p-5f : 0x1p-4f), f32_to_f16_rne(whole[g % 3]));   // a grid row
    set(1, f32_to_f16_rne(0x1p-5f), f32_to_f16_rne(-8.0f));
    set(2, f32_to_f16_rne(us(rng)), f32_to_f16_rne(uo(rng)));                           // as a checkpoint's
    set(3, 0x0001, f32_to_f16_rne(-7.5f));                                              // the smallest scale, 2^-24
    set(4, 0x7BFF, f32_to_f16_rne(uo(rng)));                                            // the largest, 65504
    set(5, f32_to_f16_rne(0x1p-10f), 0);
    set(6, f32_to_f16_rne(0x1p-5f), f32_to_f16_rne(-8.0f));
    set(7, f32_to_f16_rne(us(rng)), f32_to_f16_rne(uo(rng)));
  }
  const common::Fq4Packed emb{kHidden, R, codes.data(), sc.data(), of.data()};
  void* d_codes = dev.up(codes);
  void* d_sc = dev.up(sc);
  void* d_of = dev.up(of);
  for (uint32_t shift = 0; shift < (rows == 1 ? R : 1u); ++shift) {
    std::vector<uint32_t> ids(rows);
    for (uint32_t m = 0; m < rows; ++m) ids[m] = (m + shift) % R;
    void* d_h = dev.filled(size_t(rows) * kHidden * 2 + 64, kFill);
    l0::Kernel k = mod.kernel("muse_embed");
    k.group_size(512);
    k.arg_ptr(0, dev.up(ids));
    k.arg_ptr(1, d_codes);
    k.arg_ptr(2, d_sc);
    k.arg_ptr(3, d_of);
    k.arg_ptr(4, d_h);
    dev.run(k, 1, rows);
    const auto h = dev.down<uint16_t>(d_h, size_t(rows) * kHidden);
    for (uint32_t m = 0; m < rows; ++m) {
      std::vector<float> e(kHidden);
      for (uint32_t c = 0; c < kHidden; ++c) e[c] = bf16_to_f32(emb.bf16_at(ids[m], c));
      const Sum s = sum_sq(e);
      if (ids[m] == 0 || ids[m] == 1 || ids[m] == 3 || ids[m] == 5 || ids[m] == 6) CHECK(s.exact);
      row_some_r(t, rstd_window(s, kHidden, kRmsEps), slice(h, size_t(m) * kHidden, kHidden),
                 [&](size_t c, float r) { return e[c] * r; }, [&](size_t c) { return sign_of(e[c]); },
                 tag + " muse_embed id " + std::to_string(ids[m]));
    }
    untouched(t, dev.down<uint8_t>(d_h, size_t(rows) * kHidden * 2 + 64), size_t(rows) * kHidden * 2, 64, kFill,
              tag + " muse_embed");
  }
}

// ---------------------------------------------------------------------------------------------------------------
// a layer norm and its int8 activation

std::vector<uint16_t> norm_values(const std::vector<float>& x, const std::vector<float>& g, float r) {
  std::vector<uint16_t> y(x.size());
  for (size_t i = 0; i < x.size(); ++i) y[i] = f32_to_bf16(x[i] * r * g[i]);
  return y;
}
void norm_q(Dev& dev, l0::Module& mod, uint32_t rows, bool i8, Tally& t, const std::string& tag) {
  const std::vector<float> g = gains(kHidden);
  void* d_g = dev.up(g);
  for (uint32_t shift = 0; shift < (rows == 1 ? uint32_t(kNCls) : 1u); ++shift) {
    std::vector<uint16_t> h;
    for (uint32_t m = 0; m < rows; ++m) {
      const auto r = row_of(cls_at(m, shift), kHidden);
      h.insert(h.end(), r.begin(), r.end());
    }
    l0::Kernel k = mod.kernel("muse_norm_q");
    k.group_size(512);
    k.arg_ptr(0, dev.up(h));
    k.arg_ptr(1, d_g);
    std::vector<uint16_t> got16;
    std::vector<I8Row> got8;
    if (i8) {
      const I8Bufs b(dev, rows, kHidden);
      b.bind(k, 2);
      dev.run(k, 1, rows);
      got8 = b.rows(dev, rows, t, tag + " muse_norm_q");
    } else {
      void* d_xq = dev.filled(size_t(rows) * kHidden * 2, kFill);
      k.arg_ptr(2, d_xq);
      dev.run(k, 1, rows);
      got16 = dev.down<uint16_t>(d_xq, size_t(rows) * kHidden);
    }
    for (uint32_t m = 0; m < rows; ++m) {
      const std::vector<float> x = widen(h.data() + size_t(m) * kHidden, kHidden);
      const Sum s = sum_sq(x);
      if (exact_cls(cls_at(m, shift))) CHECK(s.exact);
      const RWin w = rstd_window(s, kHidden, kRmsEps);
      const std::string what = tag + " muse_norm_q class " + std::to_string(cls_at(m, shift));
      act_some_r(t, w, kHidden, [&](size_t c, float r) { return rf(x[c] * r * g[c]); },
                 [&](size_t c) { return sign_of(x[c] * g[c]); }, i8 ? nullptr : got16.data() + size_t(m) * kHidden,
                 i8 ? &got8[m] : nullptr, what);
    }
    dev.release();
    d_g = dev.up(g);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// q | k | v | g: the head norms, the query scale, RoPE into the ring or the 4-bit round trip into the cache

// The RoPE table as the engine holds it, fp32 [position][cos 64 | sin 64], rows uploaded as tests ask for them.
struct Rope {
  Dev& dev;
  uint32_t rows;
  void* ptr;
  std::map<uint32_t, std::array<float, kHd>> host;
  Rope(Dev& d, uint32_t rows_) : dev(d), rows(rows_), ptr(d.alloc_kept(size_t(rows_) * kHd * 4)) {}
  const float* row(uint32_t pos) {
    CHECK(pos < rows);
    auto it = host.find(pos);
    if (it == host.end()) {
      it = host.emplace(pos, std::array<float, kHd>{}).first;
      rope_row(pos, it->second.data());
      dev.imm.copy(static_cast<char*>(ptr) + size_t(pos) * kHd * 4, it->second.data(), kHd * 4);
    }
    return it->second.data();
  }
};

// A head of 128 linear outputs for q, k or v. `c` picks the kind: the row classes, and for V the groups a 4-bit
// cache meets: a zero span, a constant group, the largest scale (2^15) and values under the 2^-24 floor.
std::vector<float> head_of(int c, bool is_v, bool raw_fp32) {
  if (is_v && c == kGridBig) c = kGrid;   // a V group's scale is an fp16: its span stays under 15 x 65504
  std::vector<float> x = widen(row_of(c, kHd));
  if (raw_fp32 && !exact_cls(c)) {
    std::normal_distribution<float> nd(0.0f, 2.0f);   // a GEMM's fp32 output, rounded by the kernel
    for (auto& v : x) v = nd(rng);
  }
  // an fp32 linear output is a sum from +0: it has no -0
  if (raw_fp32)
    for (auto& v : x) v = v == 0.0f ? 0.0f : v;
  if (is_v) {
    for (uint32_t d = 32; d < 64; ++d) x[d] = 1.5f;                              // a constant group: span 0
    for (uint32_t d = 64; d < 96; ++d) x[d] = d % 2 ? 15.0f * 32768.0f : 0.0f;   // scale 2^15
    for (uint32_t d = 96; d < 128; ++d) x[d] = float(d % 7) * 0x1p-28f;          // under the floor
  }
  return x;
}
std::vector<uint16_t> unsigned_zero(std::vector<uint16_t> v, bool on) {
  if (on)
    for (auto& x : v) x = x == 0x8000 ? 0 : x;
  return v;
}
// One request row of a list: its position, its slot (several requests), and whether the list runs it.
struct PrepRow {
  uint32_t pos = 0, slot = 0;
  bool active = true;
};
// A kernel's builds (global_builds; a sliding layer's one).
struct Mod {
  Build build;
  std::unique_ptr<l0::Module> mod;
};
// The recipe rounds the linear's output once (rf of `part`), then each head as muse_ref.py's attn does. `first`: on the
// pool, the page table's slot of the list's slot 0.
void attn_prep(Dev& dev, std::vector<Mod>& mods, const Widths& W, bool sliding, bool part_bf16, const char* entry,
               const std::vector<PrepRow>& list, uint32_t kv_stride, Rope* rope, Tally& t, const std::string& list_tag,
               uint32_t first = 0) {
  const uint32_t rows = uint32_t(list.size()), QN = W.qn(), KVN = W.kvn(), N = W.qkvg();
  const bool sl_entry = std::string(entry) == "muse_attn_prep_sl";
  uint32_t n_act = 0, slots = 1;
  for (const PrepRow& r : list) {
    n_act += r.active;
    slots = std::max(slots, r.slot + 1);
  }
  std::vector<uint32_t> ctrl(kCtrlWords, 0);
  ctrl[0] = list[0].pos;
  ctrl[1] = n_act;
  if (kv_stride) {
    ctrl[kCtrlKvStride] = kv_stride;
    for (uint32_t m = 0; m < rows; ++m) {
      ctrl[kCtrlRowPos + m] = list[m].pos;
      ctrl[kCtrlRowSlot + m] = list[m].slot;
    }
  }
  std::vector<float> part(size_t(rows) * N);
  for (uint32_t m = 0; m < rows; ++m)
    for (uint32_t w = 0; w < 2 * W.qh + 2 * W.kvh; ++w) {
      const bool is_v = w >= W.qh + W.kvh && w < W.qh + 2 * W.kvh;
      int c = int((w + 3 * m) % kNCls);
      if (m >= 24 && !exact_cls(c)) c = int(kGrid + w % 4);
      const std::vector<float> x = head_of(c, is_v, !part_bf16);
      std::copy(x.begin(), x.end(), part.begin() + size_t(m) * N + size_t(w) * kHd);
    }
  void* d_ctrl = dev.up(ctrl);
  void* d_part = part_bf16 ? dev.up(narrow(part)) : dev.up(part);
  if (sliding)
    for (const PrepRow& r : list) rope->row(r.pos);
  PageMap pm;
  void *d_ctrl_pool = nullptr, *d_pages = nullptr;
  if (!sliding) {
    std::map<uint32_t, uint32_t> last;
    for (const PrepRow& r : list) last[r.slot] = std::max(last[r.slot], r.pos);
    CHECK(kv_stride % kPage == 0);
    pm = page_map(rng, last, first, kv_stride ? kv_stride / kPage : last[0] / kPage + 1);
    if (kv_stride)
      for (uint32_t m = 0; m < rows; ++m) ctrl[kCtrlRowSlot + m] += first;
    d_ctrl_pool = dev.up(ctrl);
    d_pages = dev.up(pm.table);
  }
  std::vector<uint32_t> bytes0;   // the first build's
  for (Mod& b : mods) {
    const bool paged = b.build.paged;
    const std::string tag = list_tag + b.build.sfx;
    // the cache: a sliding layer's ring bf16 [slot][RING][KV][128]; a global layer's packed rows by position
    uint32_t cache_rows = slots * kRing;
    if (paged) {
      cache_rows = pm.pages * kPage;
    } else if (!sliding) {
      cache_rows = 0;
      for (const PrepRow& r : list) cache_rows = std::max(cache_rows, r.slot * kv_stride + r.pos + 2);
    }
    const bool check_rest = sliding || cache_rows <= 20000;   // a 1,000,000-row cache is not read back whole
    const size_t k_bytes = sliding ? size_t(cache_rows) * KVN * 2 : size_t(cache_rows) * W.kvh * 16 * 4;
    const size_t so_bytes = size_t(cache_rows) * W.kvh * 8 * 4;
    void* d_k = check_rest ? dev.filled(k_bytes, kFill) : dev.alloc(k_bytes);
    void* d_v = check_rest ? dev.filled(k_bytes, kFill) : dev.alloc(k_bytes);
    void* d_so = sliding ? nullptr : (check_rest ? dev.filled(so_bytes, kFill) : dev.alloc(so_bytes));
    void* d_q = dev.filled(size_t(rows) * QN * 2, kFill);
    void* d_g = dev.filled(size_t(rows) * QN * 2, kFill);
    l0::Kernel k = b.mod->kernel(entry);
    k.group_size(128);
    k.arg_ptr(0, paged ? d_ctrl_pool : d_ctrl);
    uint32_t a = 1;
    k.arg_ptr(a++, d_part);
    if (!sl_entry) k.arg(a++, uint32_t(1));
    k.arg_ptr(a++, sliding ? rope->ptr : d_so);
    k.arg_ptr(a++, d_q);
    k.arg_ptr(a++, d_k);
    k.arg_ptr(a++, d_v);
    k.arg_ptr(a++, d_g);
    if (paged) k.arg_ptr(a++, d_pages);
    const uint32_t heads_all = 2 * W.qh + 2 * W.kvh;
    dev.run(k, sl_entry ? (heads_all + 3) / 4 : heads_all, rows);

    const auto gq = dev.down<uint16_t>(d_q, size_t(rows) * QN);
    const auto gg = dev.down<uint16_t>(d_g, size_t(rows) * QN);
    // a cache row as bf16 [KV][128]: the ring's row, or the packed row through the layout muse_attn_prep documents
    // (codes u32 [row][KV][16], eight 4-bit codes a word in dim order; {scale, offset} fp16 pairs u32 [row][KV][8],
    // four K groups - dims 16 j .. 16 j + 15 and 64 + 16 j .. - then four V groups of 32 dims): bf16((c + o) * s)
    auto cache_row = [&](void* d_c, size_t row, bool is_k) {
      if (sliding) return dev.down<uint16_t>(static_cast<char*>(d_c) + row * KVN * 2, KVN);
      const auto c = dev.down<uint32_t>(static_cast<char*>(d_c) + row * W.kvh * 16 * 4, W.kvh * 16);
      const auto so = dev.down<uint32_t>(static_cast<char*>(d_so) + row * W.kvh * 8 * 4, W.kvh * 8);
      std::vector<uint16_t> out(KVN);
      for (uint32_t j = 0; j < W.kvh; ++j)
        for (uint32_t d = 0; d < kHd; ++d) {
          const uint32_t grp = is_k ? (d % 64) / 16 : 4 + d / 32;
          const uint32_t w = so[j * 8 + grp];
          const float s = f16_to_f32(uint16_t(w & 0xFFFFu)), o = f16_to_f32(uint16_t(w >> 16));
          const uint32_t code = (c[j * 16 + d / 8] >> ((d % 8) * 4)) & 0xFu;
          out[j * kHd + d] = f32_to_bf16((float(code) + o) * s);
        }
      return out;
    };
    std::vector<size_t> written;
    std::vector<uint32_t> bytes;   // a global layer's outputs as written: q, the gate, each active row's cache words
    if (!sliding) {
      bytes = dev.down<uint32_t>(d_q, size_t(rows) * QN / 2);
      const auto g = dev.down<uint32_t>(d_g, size_t(rows) * QN / 2);
      bytes.insert(bytes.end(), g.begin(), g.end());
    }
    for (uint32_t m = 0; m < rows; ++m) {
      const PrepRow& r = list[m];
      const std::string what = tag + " " + entry + " pos " + std::to_string(r.pos) + " row " + std::to_string(m);
      if (!r.active) {
        // a row past the list's active count: nothing is stored for it
        exact(t, slice(gq, size_t(m) * QN, QN), std::vector<uint16_t>(QN, 0xA5A5), what + " q (inactive)");
        exact(t, slice(gg, size_t(m) * QN, QN), std::vector<uint16_t>(QN, 0xA5A5), what + " gate (inactive)");
        continue;
      }
      const size_t crow = sliding ? size_t(r.slot) * kRing + (r.pos & (kRing - 1))
                          : paged ? pm.row(r.slot, r.pos)
                                  : size_t(r.slot) * kv_stride + r.pos;
      written.push_back(crow);
      if (!sliding)
        for (const auto& [d_c, words] :
             {std::pair{d_k, W.kvh * 16}, std::pair{d_v, W.kvh * 16}, std::pair{d_so, W.kvh * 8}}) {
          const auto w = dev.down<uint32_t>(static_cast<char*>(d_c) + crow * words * 4, words);
          bytes.insert(bytes.end(), w.begin(), w.end());
        }
      const float* cs = sliding ? rope->row(r.pos) : nullptr;
      const std::vector<uint16_t> gk = cache_row(d_k, crow, true), gv = cache_row(d_v, crow, false);
      for (uint32_t w = 0; w < W.qh + W.kvh; ++w) {
        const bool is_q = w < W.qh;
        std::vector<float> x(kHd);
        for (uint32_t d = 0; d < kHd; ++d) x[d] = rf(part[size_t(m) * N + size_t(w) * kHd + d]);
        // a 4-bit group's zero has no sign to keep (min and max of +0 and -0): compared as one value
        const bool unsign = !is_q && !sliding;
        const std::vector<uint16_t> got = is_q ? slice(gq, (size_t(m) * W.qh + w) * kHd, kHd)
                                               : unsigned_zero(slice(gk, size_t(w - W.qh) * kHd, kHd), unsign);
        some_r(t, rstd_window(sum_sq(x), kHd, kRmsEps), got,
               [&](float rr) {
                 std::vector<float> y(kHd);
                 for (uint32_t d = 0; d < kHd; ++d) {
                   y[d] = rf(x[d] * rr);
                   if (is_q) y[d] = rf(y[d] * kQkScale);
                 }
                 if (cs) y = rope_apply(y, cs);
                 std::vector<uint16_t> out = narrow(y);
                 if (!is_q && !sliding) {
                   std::vector<uint16_t> qd(kHd);
                   common::kv_fq4_qdq_k(out.data(), kHd, qd.data());
                   out = unsigned_zero(qd, true);
                 }
                 return out;
               },
               what + (is_q ? " q head " : " k head ") + std::to_string(is_q ? w : w - W.qh));
      }
      std::vector<uint16_t> wv(KVN), wg(QN);
      for (uint32_t j = 0; j < W.kvh; ++j) {
        std::vector<uint16_t> v(kHd), qd(kHd);
        for (uint32_t d = 0; d < kHd; ++d)
          v[d] = f32_to_bf16(part[size_t(m) * N + size_t(W.qh + W.kvh + j) * kHd + d]);
        if (!sliding) {
          common::kv_fq4_qdq_v(v.data(), kHd, qd.data());
          v = qd;
        }
        std::copy(v.begin(), v.end(), wv.begin() + j * kHd);
      }
      for (uint32_t n = 0; n < QN; ++n) wg[n] = f32_to_bf16(part[size_t(m) * N + QN + 2 * KVN + n]);
      exact(t, unsigned_zero(gv, !sliding), unsigned_zero(wv, !sliding), what + " v");
      exact(t, slice(gg, size_t(m) * QN, QN), wg, what + " gate");
    }
    if (!sliding) {
      if (bytes0.empty())
        bytes0 = std::move(bytes);
      else
        same(t, bytes, bytes0, tag + " " + entry + " against the flat build");
    }
    if (check_rest) {
      // every cache row no active row of the list owns is as it was
      const size_t row_b = sliding ? size_t(KVN) * 2 : size_t(W.kvh) * 16 * 4;
      const auto ak = dev.down<uint8_t>(d_k, k_bytes), av = dev.down<uint8_t>(d_v, k_bytes);
      std::vector<uint8_t> mine(cache_rows, 0);
      for (size_t r : written) mine[r] = 1;
      size_t bad = 0;
      for (size_t r = 0; r < cache_rows; ++r) {
        if (mine[r]) continue;
        for (size_t i = r * row_b; i < (r + 1) * row_b; ++i) bad += (ak[i] != kFill) + (av[i] != kFill);
      }
      t.fail(tag + " " + entry + " (cache rows of other positions written)", bad, k_bytes * 2);
    }
  }
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// the post norm, the residual add, the next norm and its int8 activation

// Group sums whose total is exact in any order: each rounded to 2^-20 of the largest.
std::vector<float> summable(const std::vector<double>& v) {
  double top = 0;
  for (double x : v) top = std::max(top, x);
  std::vector<float> out(v.size(), 0.0f);
  if (top == 0) return out;
  const int q = std::ilogb(top) - 18;
  for (size_t i = 0; i < v.size(); ++i) out[i] = float(std::ldexp(std::nearbyint(std::ldexp(v[i], -q)), q));
  return out;
}
std::vector<uint16_t> add_values(const std::vector<float>& h, const std::vector<float>& a,
                                 const std::vector<float>& post, float ra) {
  std::vector<uint16_t> y(h.size());
  for (size_t i = 0; i < h.size(); ++i) y[i] = f32_to_bf16(h[i] + rf(a[i] * ra * post[i]));
  return y;
}
// The step's three kernels, each alone on inputs the host chooses, then in a row on the card's own.
void post_step(Dev& dev, l0::Module& mod, uint32_t M, Tally& t, const std::string& tag) {
  const uint32_t G = kHidden / 256;
  const std::vector<float> post = gains(kHidden), next = gains(kHidden);
  // --- muse_post_a: a = bf16(the linear's fp32 output), each 256-group's sum of a^2
  std::vector<float> part(size_t(M) * kHidden);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  for (uint32_t m = 0; m < M; ++m) {
    const int c = cls_at(m, M);
    const std::vector<float> x = widen(row_of(c, kHidden));
    for (uint32_t i = 0; i < kHidden; ++i) part[size_t(m) * kHidden + i] = exact_cls(c) ? x[i] : nd(rng);
  }
  void* d_part = dev.up(part);
  void* d_a = dev.filled(size_t(M) * kHidden * 2, kFill);
  void* d_ssa = dev.filled(size_t(M) * G * 4, kFill);
  {
    l0::Kernel k = mod.kernel("muse_post_a");
    k.group_size(256);
    k.arg_ptr(0, d_part);
    k.arg(1, uint32_t(1));
    k.arg_ptr(2, d_a);
    k.arg_ptr(3, d_ssa);
    dev.run(k, G, M);
  }
  const auto ga = dev.down<uint16_t>(d_a, size_t(M) * kHidden);
  const auto gssa = dev.down<float>(d_ssa, size_t(M) * G);
  exact(t, ga, narrow(part), tag + " muse_post_a a");
  // a group's sum: exact on the grid; off it within 257 * 2^-24 of the sum (256 rounded squares, 255 additions of
  // non-negative terms in any order)
  auto group_sums = [&](const std::vector<float>& x, const float* got, const std::string& what) {
    size_t bad = 0;
    for (uint32_t g = 0; g < G; ++g) {
      const Sum s = sum_sq(x.data() + size_t(g) * 256, 256);
      bad += s.exact ? got[g] != s.f() : std::fabs(double(got[g]) - s.v) > 257 * 0x1p-24 * s.v;
    }
    t.fail(what, bad, G);
  };
  for (uint32_t m = 0; m < M; ++m)
    group_sums(widen(ga.data() + size_t(m) * kHidden, kHidden), gssa.data() + size_t(m) * G,
               tag + " muse_post_a sums row " + std::to_string(m));

  // --- muse_post_h alone: the post norm from the given group sums, h += it; each group's sum of h^2 and the pair
  // (h, next) of the largest |h x next|
  std::vector<uint16_t> a_in, h_in;
  std::vector<float> ss_a(size_t(M) * G);
  for (uint32_t m = 0; m < M; ++m) {
    const auto ar = row_of(cls_at(m, M + 1), kHidden), hr = row_of(cls_at(m, M + 3), kHidden);
    a_in.insert(a_in.end(), ar.begin(), ar.end());
    h_in.insert(h_in.end(), hr.begin(), hr.end());
    const std::vector<float> ax = widen(ar);
    std::vector<double> sums(G);
    for (uint32_t g = 0; g < G; ++g) sums[g] = sum_sq(ax.data() + size_t(g) * 256, 256).v;
    const std::vector<float> s = summable(sums);
    std::copy(s.begin(), s.end(), ss_a.begin() + size_t(m) * G);
  }
  void* d_h = dev.up(h_in);
  void* d_post = dev.up(post);
  void* d_next = dev.up(next);
  void* d_ssh = dev.filled(size_t(M) * G * 4, kFill);
  void* d_mh = dev.filled(size_t(M) * G * 4, kFill);
  void* d_mn = dev.filled(size_t(M) * G * 4, kFill);
  auto run_post_h = [&](void* a, void* ssa, void* h) {
    l0::Kernel k = mod.kernel("muse_post_h");
    k.group_size(256);
    k.arg_ptr(0, a);
    k.arg_ptr(1, ssa);
    k.arg(2, G);
    k.arg_ptr(3, d_post);
    k.arg_ptr(4, h);
    k.arg_ptr(5, d_next);
    k.arg_ptr(6, d_ssh);
    k.arg_ptr(7, d_mh);
    k.arg_ptr(8, d_mn);
    dev.run(k, G, M);
  };
  run_post_h(dev.up(a_in), dev.up(ss_a), d_h);
  auto gh = dev.down<uint16_t>(d_h, size_t(M) * kHidden);
  auto gssh = dev.down<float>(d_ssh, size_t(M) * G);
  auto gmh = dev.down<float>(d_mh, size_t(M) * G);
  auto gmn = dev.down<float>(d_mn, size_t(M) * G);
  // the largest |h x next| of a group: both factors are bf16, so the product is exact in fp32
  auto pairs = [&](const std::vector<float>& hn, const float* mh, const float* mn, const std::string& what) {
    size_t bad = 0;
    for (uint32_t g = 0; g < G; ++g) {
      float best = 0;
      bool present = false;
      for (uint32_t i = g * 256; i < (g + 1) * 256; ++i) {
        best = std::max(best, std::fabs(hn[i] * next[i]));
        present = present || (hn[i] == mh[g] && next[i] == mn[g]);
      }
      bad += !(present && std::fabs(mh[g] * mn[g]) == best);
    }
    t.fail(what, bad, G);
  };
  for (uint32_t m = 0; m < M; ++m) {
    const std::string what = tag + " muse_post_h row " + std::to_string(m);
    Sum tot;
    for (uint32_t g = 0; g < G; ++g) tot.v += double(ss_a[size_t(m) * G + g]);
    const std::vector<uint16_t> want = add_values(widen(h_in.data() + size_t(m) * kHidden, kHidden),
                                                  widen(a_in.data() + size_t(m) * kHidden, kHidden), post,
                                                  rstd(tot.f(), kHidden, kPostEps));
    exact(t, slice(gh, size_t(m) * kHidden, kHidden), want, what + " h");
    const std::vector<float> hn = widen(want);
    group_sums(hn, gssh.data() + size_t(m) * G, what + " sums");
    pairs(hn, gmh.data() + size_t(m) * G, gmn.data() + size_t(m) * G, what + " largest pair");
  }

  // --- muse_post_norm_q alone: the next norm from the given group sums, and the int8 activation whose scale is the
  // row's largest |value|. The host hands it each group's true pair, so a scale that the pair does not give shows.
  std::vector<uint16_t> h2;
  std::vector<float> ss_h(size_t(M) * G), mh(size_t(M) * G), mn(size_t(M) * G);
  for (uint32_t m = 0; m < M; ++m) {
    const auto hr = row_of(cls_at(m, M + 5), kHidden);
    h2.insert(h2.end(), hr.begin(), hr.end());
    const std::vector<float> hx = widen(hr);
    std::vector<double> sums(G);
    for (uint32_t g = 0; g < G; ++g) {
      sums[g] = sum_sq(hx.data() + size_t(g) * 256, 256).v;
      float best = -1;
      for (uint32_t i = g * 256; i < (g + 1) * 256; ++i)
        if (std::fabs(hx[i] * next[i]) > best) {
          best = std::fabs(hx[i] * next[i]);
          mh[size_t(m) * G + g] = hx[i];
          mn[size_t(m) * G + g] = next[i];
        }
    }
    const std::vector<float> s = summable(sums);
    std::copy(s.begin(), s.end(), ss_h.begin() + size_t(m) * G);
  }
  void* d_xq = dev.filled(size_t(M) * kHidden * 2, kFill);
  auto run_norm_q = [&](void* h, void* ssh, void* pmh, void* pmn) {
    l0::Kernel k = mod.kernel("muse_post_norm_q");
    k.group_size(256);
    k.arg_ptr(0, h);
    k.arg_ptr(1, d_next);
    k.arg_ptr(2, ssh);
    k.arg_ptr(3, pmh);
    k.arg_ptr(4, pmn);
    k.arg(5, G);
    k.arg_ptr(6, d_xq);
    dev.run(k, G, M);
  };
  run_norm_q(dev.up(h2), dev.up(ss_h), dev.up(mh), dev.up(mn));
  auto gxq = dev.down<uint16_t>(d_xq, size_t(M) * kHidden);
  for (uint32_t m = 0; m < M; ++m) {
    Sum tot;
    for (uint32_t g = 0; g < G; ++g) tot.v += double(ss_h[size_t(m) * G + g]);
    exact(t, slice(gxq, size_t(m) * kHidden, kHidden),
          act_values(norm_values(widen(h2.data() + size_t(m) * kHidden, kHidden), next,
                                 rstd(tot.f(), kHidden, kRmsEps))),
          tag + " muse_post_norm_q row " + std::to_string(m));
  }

  // --- the three in a row, as the step runs them: the recipe's post norm + add + next norm + activation
  dev.put(d_h, h_in);
  run_post_h(d_a, d_ssa, d_h);
  run_norm_q(d_h, d_ssh, d_mh, d_mn);
  gh = dev.down<uint16_t>(d_h, size_t(M) * kHidden);
  gxq = dev.down<uint16_t>(d_xq, size_t(M) * kHidden);
  for (uint32_t m = 0; m < M; ++m) {
    const std::string what = tag + " post_a + post_h + post_norm_q row " + std::to_string(m);
    const std::vector<float> a = widen(ga.data() + size_t(m) * kHidden, kHidden);
    const std::vector<float> h = widen(h_in.data() + size_t(m) * kHidden, kHidden);
    row_some_r(t, rstd_window(sum_sq(a), kHidden, kPostEps), slice(gh, size_t(m) * kHidden, kHidden),
               [&](size_t c, float r) { return h[c] + rf(a[c] * r * post[c]); },
               [&](size_t c) { return sign_of(a[c] * post[c]); }, what + " h");
    const std::vector<float> hn = widen(gh.data() + size_t(m) * kHidden, kHidden);
    act_some_r(t, rstd_window(sum_sq(hn), kHidden, kRmsEps), kHidden,
               [&](size_t c, float r) { return rf(hn[c] * r * next[c]); },
               [&](size_t c) { return sign_of(hn[c] * next[c]); }, gxq.data() + size_t(m) * kHidden, nullptr,
               what + " activation");
  }
  dev.release();
}

// The prompt pass's one kernel for the same role: part bf16 [C][H] in, h updated, the activation out.
void post_add_q(Dev& dev, l0::Module& mod, uint32_t C, bool i8, Tally& t, const std::string& tag) {
  const std::vector<float> post = gains(kHidden), next = gains(kHidden);
  std::vector<uint16_t> part, h_in;
  for (uint32_t m = 0; m < C; ++m) {
    // past the first rows of a long chunk three rows in four add a zero output, so h stays on its grid and both
    // sums are exact; the fourth is searched over its window
    const auto pr = row_of(m >= 24 && m % 4 ? int(kZero) : cls_at(m, C), kHidden);
    const auto hr = row_of(cls_at(m, C + 2), kHidden);
    part.insert(part.end(), pr.begin(), pr.end());
    h_in.insert(h_in.end(), hr.begin(), hr.end());
  }
  void* d_h = dev.up(h_in);
  l0::Kernel k = mod.kernel("muse_post_add_q");
  k.group_size(512);
  k.arg_ptr(0, dev.up(part));
  k.arg(1, uint32_t(1));
  k.arg_ptr(2, dev.up(post));
  k.arg_ptr(3, d_h);
  k.arg_ptr(4, dev.up(next));
  std::vector<uint16_t> got16;
  std::vector<I8Row> got8;
  if (i8) {
    const I8Bufs b(dev, C, kHidden);
    b.bind(k, 5);
    dev.run(k, 1, C);
    got8 = b.rows(dev, C, t, tag + " muse_post_add_q");
  } else {
    void* d_xq = dev.filled(size_t(C) * kHidden * 2, kFill);
    k.arg_ptr(5, d_xq);
    dev.run(k, 1, C);
    got16 = dev.down<uint16_t>(d_xq, size_t(C) * kHidden);
  }
  const auto gh = dev.down<uint16_t>(d_h, size_t(C) * kHidden);
  for (uint32_t m = 0; m < C; ++m) {
    const std::string what = tag + " muse_post_add_q row " + std::to_string(m);
    const std::vector<float> a = widen(part.data() + size_t(m) * kHidden, kHidden);
    const std::vector<float> h = widen(h_in.data() + size_t(m) * kHidden, kHidden);
    row_some_r(t, rstd_window(sum_sq(a), kHidden, kPostEps), slice(gh, size_t(m) * kHidden, kHidden),
               [&](size_t c, float r) { return h[c] + rf(a[c] * r * post[c]); },
               [&](size_t c) { return sign_of(a[c] * post[c]); }, what + " h");
    const std::vector<float> hn = widen(gh.data() + size_t(m) * kHidden, kHidden);
    act_some_r(t, rstd_window(sum_sq(hn), kHidden, kRmsEps), kHidden,
               [&](size_t c, float r) { return rf(hn[c] * r * next[c]); },
               [&](size_t c) { return sign_of(hn[c] * next[c]); },
               i8 ? nullptr : got16.data() + size_t(m) * kHidden, i8 ? &got8[m] : nullptr, what + " activation");
  }
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// the tables, the gate, SwiGLU, the activation from given maxima, the head

// The bf16 word times 2^by (zero stays zero): a drawn row at another scale.
uint16_t scaled(uint16_t w, int by) { return (w & 0x7F80) ? uint16_t(w + (by << 7)) : w; }

// muse_sig_table: every bf16 x -> bf16(sigmoid(x)); muse_silu_table: x -> fp32 x * sigmoid(x).
struct Tables {
  std::vector<uint16_t> sig;
  std::vector<float> silu;
  void *d_sig, *d_silu;
};
Tables tables(Dev& dev, l0::Module& mod, Tally& t, const std::string& tag) {
  Tables T;
  T.d_sig = dev.alloc_kept(65536 * 2);
  T.d_silu = dev.alloc_kept(65536 * 4);
  l0::Kernel ks = mod.kernel("muse_sig_table"), kl = mod.kernel("muse_silu_table");
  ks.group_size(256);
  ks.arg_ptr(0, T.d_sig);
  dev.run(ks, 256, 1);
  kl.group_size(256);
  kl.arg_ptr(0, T.d_silu);
  dev.run(kl, 256, 1);
  T.sig = dev.down<uint16_t>(T.d_sig, 65536);
  T.silu = dev.down<float>(T.d_silu, 65536);
  size_t bad_sig = 0, bad_silu = 0, open = 0;
  for (uint32_t w = 0; w < 65536; ++w) {
    if ((w & 0x7F80) == 0x7F80) continue;   // inf and NaN: no activation is one
    const double x = bf16_to_f32(uint16_t(w)), sg = sigmoid_d(x), sl = x * sg;
    // sigmoid: the bf16 word where the rounding is decided, either neighbour where exp's error spans a tie; below
    // 2^-100 (x under about -69) any value that small
    uint16_t want = 0;
    if (sg < 0x1p-100) {
      bad_sig += !(bf16_to_f32(T.sig[w]) >= 0 && bf16_to_f32(T.sig[w]) < 0x1p-99f);
    } else if (bf16_decided(sg, &want)) {
      bad_sig += T.sig[w] != want;
    } else {
      ++open;
      bad_sig += ulps16(T.sig[w], want) > 1;
    }
    // x * sigmoid(x) in fp32: within the allowed error of exp and the two operations after it
    if (std::fabs(sl) < 0x1p-100)
      bad_silu += !(std::fabs(T.silu[w]) < 0x1p-99f);
    else
      bad_silu += !(std::fabs(double(T.silu[w]) - sl) <= kTransRel * std::fabs(sl));
  }
  std::printf("%s tables: %zu sigmoid entries where exp's error spans a bf16 tie\n", tag.c_str(), open);
  t.fail(tag + " muse_sig_table", bad_sig, 65536);
  t.fail(tag + " muse_silu_table", bad_silu, 65536);
  return T;
}

// o x sigmoid(g) in bf16 (the gate rounded, then the product), then the int8 activation: through the card's table.
void gate_q_tab(Dev& dev, l0::Module& mod, const Widths& W, const Tables& T, uint32_t C, bool i8, Tally& t,
                const std::string& tag) {
  const uint32_t QN = W.qn();
  std::vector<uint16_t> o, g(size_t(C) * QN);
  std::normal_distribution<float> nd(0.0f, 2.0f);
  for (uint32_t m = 0; m < C; ++m) {
    const auto r = act_row_of(int(m % kNCls), QN);
    o.insert(o.end(), r.begin(), r.end());
  }
  for (size_t i = 0; i < g.size(); ++i) g[i] = i < 65536 ? f32_to_bf16(nd(rng)) : scaled(g[i - 65536], int(i % 3) - 1);
  l0::Kernel k = mod.kernel("muse_gate_q_tab");
  k.group_size(512);
  k.arg_ptr(0, dev.up(o));
  k.arg_ptr(1, dev.up(g));
  k.arg_ptr(2, T.d_sig);
  std::vector<uint16_t> got16;
  std::vector<I8Row> got8;
  if (i8) {
    const I8Bufs b(dev, C, QN);
    b.bind(k, 3);
    dev.run(k, 1, C);
    got8 = b.rows(dev, C, t, tag + " muse_gate_q_tab");
  } else {
    void* d_xq = dev.filled(size_t(C) * QN * 2, kFill);
    k.arg_ptr(3, d_xq);
    dev.run(k, 1, C);
    got16 = dev.down<uint16_t>(d_xq, size_t(C) * QN);
  }
  size_t bad = 0;
  for (uint32_t m = 0; m < C; ++m) {
    std::vector<uint16_t> y(QN);
    for (uint32_t n = 0; n < QN; ++n)
      y[n] = f32_to_bf16(bf16_to_f32(T.sig[g[size_t(m) * QN + n]]) * bf16_to_f32(o[size_t(m) * QN + n]));
    bad += i8 ? diff(i8_of(y), got8[m]) != 0 : diff(act_values(y), slice(got16, size_t(m) * QN, QN)) != 0;
  }
  t.fail(tag + " muse_gate_q_tab", bad, C);
  dev.release();
}

// SwiGLU of gate | up, rounded once, then the int8 activation: through the card's table.
void swiglu_q_tab(Dev& dev, l0::Module& mod, const Widths& W, const Tables& T, uint32_t C, bool i8, Tally& t,
                  const std::string& tag) {
  const uint32_t I = W.inter;
  // 32 rows drawn, the rest of a long chunk the same rows rotated and at another scale
  const uint32_t base = std::min(C, 32u);
  std::vector<uint16_t> part(size_t(C) * 2 * I);
  std::normal_distribution<float> nd(0.0f, 1.5f);
  for (size_t i = 0; i < size_t(base) * 2 * I; ++i) part[i] = f32_to_bf16(nd(rng));
  if (base > 2) std::fill(part.begin() + 2 * size_t(2) * I, part.begin() + 3 * size_t(2) * I, 0);   // row 2: all zero
  for (uint32_t m = base; m < C; ++m) {
    const uint16_t* src = part.data() + size_t(m % base) * 2 * I;
    uint16_t* dst = part.data() + size_t(m) * 2 * I;
    const uint32_t rot = (m * 131u) % I;
    for (uint32_t i = 0; i < I; ++i) {
      dst[i] = scaled(src[(i + rot) % I], int(m % 5) - 2);
      dst[I + i] = scaled(src[I + (i + rot) % I], int(m % 3) - 1);
    }
  }
  l0::Kernel k = mod.kernel("muse_swiglu_q_tab");
  k.group_size(512);
  k.arg_ptr(0, dev.up(part));
  k.arg_ptr(1, T.d_silu);
  std::vector<uint16_t> got16;
  std::vector<I8Row> got8;
  if (i8) {
    const I8Bufs b(dev, C, I);
    b.bind(k, 2);
    dev.run(k, 1, C);
    got8 = b.rows(dev, C, t, tag + " muse_swiglu_q_tab");
  } else {
    void* d_xq = dev.filled(size_t(C) * I * 2, kFill);
    k.arg_ptr(2, d_xq);
    dev.run(k, 1, C);
    got16 = dev.down<uint16_t>(d_xq, size_t(C) * I);
  }
  size_t bad = 0;
  for (uint32_t m = 0; m < C; ++m) {
    const uint16_t* p = part.data() + size_t(m) * 2 * I;
    std::vector<uint16_t> y(I);
    for (uint32_t i = 0; i < I; ++i) y[i] = f32_to_bf16(T.silu[p[i]] * bf16_to_f32(p[I + i]));
    bad += i8 ? diff(i8_of(y), got8[m]) != 0 : diff(act_values(y), slice(got16, size_t(m) * I, I)) != 0;
  }
  t.fail(tag + " muse_swiglu_q_tab", bad, C);
  dev.release();
}

// The step's SwiGLU reads exp itself: gate | up fp32 [M][2 INTER], each pair drawn until the bf16 of
// g x sigmoid(g) x u is the same over the whole error exp is allowed, so the bytes are fixed.
void swiglu_q_sg(Dev& dev, l0::Module& mod, const Widths& W, uint32_t M, Tally& t, const std::string& tag) {
  const uint32_t I = W.inter;
  std::vector<float> part(size_t(M) * 2 * I);
  std::vector<uint16_t> want(size_t(M) * I);
  for (uint32_t m = 0; m < M; ++m) {
    const int c = int((m + M) % 4);   // usual, all zero, small, one large pair
    std::normal_distribution<float> nd(0.0f, c == 2 ? 1e-3f : 1.5f);
    for (uint32_t i = 0; i < I; ++i) {
      float g = 0, u = 0;
      uint16_t y = 0;
      for (int tries = 0;; ++tries) {
        g = c == 1 ? 0.0f : nd(rng);
        u = c == 1 ? 0.0f : nd(rng);
        if (c == 3 && i != 77) g = u = 0.0f;
        if (tries == 0) {   // the fixed pairs, kept when their rounding is decided
          if (c == 3 && i == 77) g = 30.0f, u = 1e4f;
          if (c == 0 && i == 5) g = -0.0f;
          if (c == 0 && i == 6) u = 0.0f;
          if (c == 0 && i == 7) g = -30.0f, u = 1e4f;
        }
        const double gb = rf(g), ub = rf(u);
        if (bf16_decided(gb * sigmoid_d(gb) * ub, &y)) break;
      }
      part[size_t(m) * 2 * I + i] = g;
      part[size_t(m) * 2 * I + I + i] = u;
      want[size_t(m) * I + i] = y;
    }
  }
  void* d_xq = dev.filled(size_t(M) * I * 2, kFill);
  l0::Kernel k = mod.kernel("muse_swiglu_q_sg");
  k.group_size(1024);
  k.arg_ptr(0, dev.up(part));
  k.arg_ptr(1, d_xq);
  dev.run(k, 1, M);
  const auto got = dev.down<uint16_t>(d_xq, size_t(M) * I);
  size_t bad = 0;
  // an activation's zero carries no sign the linear reads: g = -0 gives -0 x 0.5 x u on the card
  for (uint32_t m = 0; m < M; ++m) {
    const std::vector<uint16_t> w = act_values(slice(want, size_t(m) * I, I));
    for (uint32_t i = 0; i < I; ++i) {
      const uint16_t a = got[size_t(m) * I + i], b = w[i];
      bad += !(a == b || ((a | b) & 0x7FFF) == 0);
    }
  }
  t.fail(tag + " muse_swiglu_q_sg", bad, size_t(M) * I);
  dev.release();
}

// The int8 activation of a row from its groups' maxima, as the global layer's gated output takes it (64-wide groups).
void quant_row(Dev& dev, l0::Module& mod, const Widths& W, uint32_t M, Tally& t, const std::string& tag) {
  const uint32_t n = W.qn(), G = 2 * W.qh;
  std::vector<uint16_t> h;
  std::vector<float> amax(size_t(M) * G, 0.0f);
  for (uint32_t m = 0; m < M; ++m) {
    const auto r = act_row_of(int((m + M) % kNCls), n);
    h.insert(h.end(), r.begin(), r.end());
    for (uint32_t i = 0; i < n; ++i)
      amax[size_t(m) * G + i / 64] = std::max(amax[size_t(m) * G + i / 64], std::fabs(bf16_to_f32(r[i])));
  }
  void* d_xq = dev.filled(size_t(M) * n * 2, kFill);
  l0::Kernel k = mod.kernel("muse_quant_row");
  k.group_size(256);
  k.arg_ptr(0, dev.up(h));
  k.arg_ptr(1, dev.up(amax));
  k.arg(2, G);
  k.arg(3, n);
  k.arg_ptr(4, d_xq);
  dev.run(k, n / 256, M);
  const auto got = dev.down<uint16_t>(d_xq, size_t(M) * n);
  size_t bad = 0;
  for (uint32_t m = 0; m < M; ++m)
    bad += diff(act_values(slice(h, size_t(m) * n, n)), slice(got, size_t(m) * n, n)) != 0;
  t.fail(tag + " muse_quant_row", bad, M);
  dev.release();
}

// cap x tanh(logit x multiplier / cap) in fp32 on the bf16 logit. tanh is not rounded afterwards, so the bound is the
// error the chain is allowed: one multiply, one divide, tanh (5 ulp), one multiply - kTransRel of the value.
void head(Dev& dev, l0::Module& mod, const Widths& W, uint32_t M, Tally& t, const std::string& tag) {
  const uint32_t V = W.vocab;
  std::vector<float> part(size_t(M) * V);
  std::normal_distribution<float> nd(0.0f, 40.0f);
  for (size_t i = 0; i < part.size(); ++i) part[i] = i < 65536 ? nd(rng) : part[i - 65536] * (i % 2 ? 0.5f : -2.0f);
  for (uint32_t m = 0; m < M; ++m) {
    float* p = part.data() + size_t(m) * V;
    p[0] = 0.0f;
    p[1] = 1e4f;      // far past the cap
    p[2] = -1e4f;
    p[3] = 1e-6f;
    p[V - 1] = 101.0f;   // the last id
  }
  void* d_l = dev.filled((size_t(M) * V + 256) * 4, kFill);
  l0::Kernel k = mod.kernel("muse_head");
  k.group_size(256);
  k.arg_ptr(0, dev.up(part));
  k.arg(1, uint32_t(1));
  k.arg_ptr(2, d_l);
  dev.run(k, (V + 255) / 256, M);
  const auto got = dev.down<float>(d_l, size_t(M) * V);
  size_t bad = 0;
  double worst = 0;
  for (size_t i = 0; i < got.size(); ++i) {
    const double x = rf(part[i]);
    const double want = std::tanh(x * double(kOutMult) / double(kCap)) * double(kCap);
    const double err = std::fabs(double(got[i]) - want);
    if (want == 0) {
      bad += got[i] != 0.0f;
      continue;
    }
    worst = std::max(worst, err / std::fabs(want));
    bad += !(err <= kTransRel * std::fabs(want));
  }
  std::printf("%s muse_head: worst relative difference %.2e (bound %.2e)\n", tag.c_str(), worst, kTransRel);
  t.fail(tag + " muse_head", bad, got.size());
  untouched(t, dev.down<uint8_t>(d_l, (size_t(M) * V + 256) * 4), size_t(M) * V * 4, 256 * 4, kFill,
            tag + " muse_head");
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------

// The lists of a row count: consecutive rows from a position (one request), around the window's and the ring's
// edges and at 1,000,000.
std::vector<std::vector<PrepRow>> lists_of(uint32_t M, bool with_million) {
  std::vector<uint32_t> starts = {0, 2048 - M / 2, 8192 - M / 2};
  if (M == 1) starts.insert(starts.end(), {1u, 2047u, 8191u});
  if (with_million) starts.push_back(1000000);
  std::vector<std::vector<PrepRow>> out;
  for (uint32_t p0 : starts) {
    std::vector<PrepRow> l(M);
    for (uint32_t m = 0; m < M; ++m) l[m].pos = p0 + m;
    out.push_back(l);
  }
  return out;
}

std::vector<Mod> mods_of(Dev& dev, const std::string& name, const std::vector<Build>& builds) {
  std::vector<Mod> v;
  for (const Build& b : builds) v.push_back({b, std::make_unique<l0::Module>(dev.ctx, kernels::path(name + b.sfx))});
  return v;
}

void step_tests(Dev& dev, Tally& t) {
  Rope rope(dev, 1000000 + 16);
  for (const Widths* W : {&kOne, &kTwo}) {
    for (const uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
      const std::string ms = std::to_string(M);
      const std::string tag = std::string(W == &kOne ? "one card" : "card of two") + ", " + ms + " rows:";
      l0::Module sl(dev.ctx, kernels::path("muse_prep_M" + ms + "_W2048_R8192" + W->sfx));
      std::vector<Mod> sl1 = mods_of(dev, "muse_prep_M" + ms + "_W2048_R8192" + W->sfx, {{"", false}});
      std::vector<Mod> gl = mods_of(dev, "muse_prep_M" + ms + "_W0" + W->sfx, global_builds("_G256"));
      embed(dev, sl, M, t, tag);
      dev.release();
      norm_q(dev, sl, M, false, t, tag);
      for (const auto& l : lists_of(M, true))
        attn_prep(dev, sl1, *W, true, false, "muse_attn_prep", l, 0, &rope, t, tag);
      for (const auto& l : lists_of(M, M == 1 || M == 16))
        attn_prep(dev, gl, *W, false, false, "muse_attn_prep", l, 0, nullptr, t, tag);
      // several requests: every row its own position and slot, three slots
      {
        const uint32_t base[3] = {5, 8190, 2047};
        std::vector<PrepRow> l(M);
        for (uint32_t m = 0; m < M; ++m) l[m] = {base[m % 3] + m, m % 3, true};
        attn_prep(dev, sl1, *W, true, false, "muse_attn_prep", l, 10240, &rope, t, tag + " 3 requests,");
        attn_prep(dev, gl, *W, false, false, "muse_attn_prep", l, 10240, nullptr, t, tag + " 3 requests,");
      }
      // the 16th request's last positions of 1,048,576, the 15th's rows across its first page's edge beside them
      if (M == 1 || M == 16) {
        std::vector<PrepRow> l(M);
        for (uint32_t m = 0; m < M; ++m)
          l[m] = m < M / 2 ? PrepRow{2044 + m, 0, true} : PrepRow{1048576 - M + m, 1, true};
        attn_prep(dev, gl, *W, false, false, "muse_attn_prep", l, 1048576, nullptr, t, tag + " requests 15 and 16,",
                  14);
      }
      // fewer active rows than the build holds
      if (M > 1) {
        std::vector<PrepRow> l(M);
        for (uint32_t m = 0; m < M; ++m) l[m] = {8190 + m, 0, m + 1 < M};
        attn_prep(dev, sl1, *W, true, false, "muse_attn_prep", l, 0, &rope, t, tag + " one row idle,");
        attn_prep(dev, gl, *W, false, false, "muse_attn_prep", l, 0, nullptr, t, tag + " one row idle,");
      }
      post_step(dev, sl, M, t, tag);
      swiglu_q_sg(dev, sl, *W, M, t, tag);
      quant_row(dev, sl, *W, M, t, tag);
      head(dev, sl, *W, M, t, tag);
      if (M == 1) tables(dev, sl, t, tag);
    }
  }
}

void prompt_tests(Dev& dev, Tally& t) {
  Rope rope(dev, 8192 + 4096 + 16);
  for (const Widths* W : {&kOne, &kTwo}) {
    const std::string who = W == &kOne ? "one card" : "card of two";
    l0::Module sl(dev.ctx, kernels::path(std::string("muse_prep_M4096_W2048_R8192") + W->sfx));
    std::vector<Mod> sl1 = mods_of(dev, std::string("muse_prep_M4096_W2048_R8192") + W->sfx, {{"", false}});
    std::vector<Mod> i81 = mods_of(dev, std::string("muse_prep_M4096_I8") + W->sfx, {{"", false}});
    std::vector<Mod> gl = mods_of(dev, std::string("muse_prep_M4096_W0") + W->sfx, global_builds("_G256"));
    l0::Module i8(dev.ctx, kernels::path(std::string("muse_prep_M4096_I8") + W->sfx));
    const Tables T = tables(dev, sl, t, who + ", prompt pass:");
    for (const uint32_t C : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 320u, 321u, 4096u}) {
      const std::string tag = who + ", chunk of " + std::to_string(C) + ":";
      embed(dev, sl, C, t, tag);
      dev.release();
      norm_q(dev, sl, C, false, t, tag + " l0");
      norm_q(dev, i8, C, true, t, tag + " l0-int8");
      // the chunk ends past the ring's wrap, so its rows straddle 8,191 / 8,192 when it is long enough
      std::vector<PrepRow> l(C);
      const uint32_t p0 = C == 1 ? 8192 : 8192 - C / 2;
      for (uint32_t m = 0; m < C; ++m) l[m].pos = p0 + m;
      attn_prep(dev, sl1, *W, true, true, "muse_attn_prep", l, 0, &rope, t, tag + " l0");
      attn_prep(dev, i81, *W, true, true, "muse_attn_prep_sl", l, 0, &rope, t, tag + " l0-int8");
      attn_prep(dev, gl, *W, false, true, "muse_attn_prep", l, 0, nullptr, t, tag);
      if (C == 4096) {   // from the middle of a page into a third one
        for (uint32_t m = 0; m < C; ++m) l[m].pos = 3000 + m;
        attn_prep(dev, gl, *W, false, true, "muse_attn_prep", l, 0, nullptr, t, tag);
      }
      if (C == 1 || C == 17) {
        for (const uint32_t p : {0u, 2047u}) {
          for (uint32_t m = 0; m < C; ++m) l[m].pos = p + m;
          attn_prep(dev, sl1, *W, true, true, "muse_attn_prep", l, 0, &rope, t, tag + " l0");
          attn_prep(dev, i81, *W, true, true, "muse_attn_prep_sl", l, 0, &rope, t, tag + " l0-int8");
          attn_prep(dev, gl, *W, false, true, "muse_attn_prep", l, 0, nullptr, t, tag);
        }
      }
      gate_q_tab(dev, sl, *W, T, C, false, t, tag + " l0");
      gate_q_tab(dev, i8, *W, T, C, true, t, tag + " l0-int8");
      post_add_q(dev, sl, C, false, t, tag + " l0");
      post_add_q(dev, i8, C, true, t, tag + " l0-int8");
      swiglu_q_tab(dev, sl, *W, T, C, false, t, tag + " l0");
      swiglu_q_tab(dev, i8, *W, T, C, true, t, tag + " l0-int8");
    }
  }
}
}  // namespace

int main(int argc, char** argv) {
  const std::string which = argc > 1 ? argv[1] : "";
  if (!which.empty() && which != "step" && which != "prompt") {
    std::fprintf(stderr, "usage: muse_rows_exact_test [step|prompt]\n");
    return 2;
  }
  Dev dev;
  Tally t;
  if (which != "prompt") step_tests(dev, t);
  if (which != "step") prompt_tests(dev, t);
  return finish(t, "muse_rows_exact_test");
}
