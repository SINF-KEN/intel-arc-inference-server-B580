// Muse Glimmer 1.5's attention kernels on the card, held bit for bit to the model's attention (the qat recipe of
// tools/oracle/muse_ref.py: key j is visible to query i iff j <= i, and i - 2048 < j on a sliding layer; query head h
// reads KV head h // 16; a global layer's K and V are the 4-bit groups of common/fq4.h): the decode and verify entries
// (muse_attn_decode at 1, 2, 4, 8 and 16 rows, muse_attn_decode_shared, muse_attn_reduce_gate_q,
// muse_attn_reduce_gate_h2 + muse_quant_row) and the prompt pass (muse_kv_widen, muse_pf_flash_attn, its split form
// with muse_pf_attn_merge), at one card's widths and a card of two's, launched as runtime::muse::MuseEngine does.
//
// A softmax over random scores is only as exact as exp and the order of its sums. So the caches here are built for
// weights that no exp or sum order can move:
//   - the cache is zero but for a few planted keys. A planted K is 16 x level on the 8 dims of a "support" (16 supports
//     of 8 dims), a query is 32 on one support: its score with a key is 362 x the key's level on that support (in
//     nats), 0 with every other key. Levels are 1, 2, 3 and a tie level 271 above 3. exp of -271 is 0 in fp32, so the
//     weights are exactly 1 on the highest visible level and 0 elsewhere, and the output is that key's V word for
//     word: which key that is depends on the window, the causal bound, the ring row, the request's slot and the head
//     map, and nothing else.
//   - two keys with the same K on the tie level share the weight: the output is rne((v1 + v2) / 2), one fp32 add.
//   - a query of zeros scores 0 with every key: the output is the mean of every visible V. V is then on a grid
//     (k / 16, |k| <= 127), so the sum is exact in any order; where the key count is no power of two the kernel's
//     divide and a multiply by 1 / n may differ, and the word is required only where both give it (bf16_decided).
// Keys sit where a kernel could go wrong: positions 0, 1, 31, 32, 63, 64, the window's first key and the one before
// it, the last row's key and the ones after it (present in the cache, never visible), a block's and a tile's first
// and last key, ring rows 8191 and 0. A global layer's V groups also take the smallest and the largest fp16 scale, a
// subnormal one, a zero span and a zero group ("wild" caches).
//
// The decode outputs go through the gate (sigmoid from a draw whose bf16 rounding is decided, muse_kref.h) and the
// int8 activation, so they are compared after both; a global layer's gated bf16 output and its maxima are compared
// as well. Rows past the active count must not be written (sliding) or must be zero (global).
//
// A global layer's cache is read flat and through the KV pool's page table (page_map: pages in shuffled order, two
// slots' interleaved, slots up to the 16th at 1,048,576 positions each), in builds of 128 and of 256 registers a
// thread. Every build is held to the same words, and its partial results to the shipped flat build's, byte for byte.
// Rows end right before, on and after a page's edge, at depths where a block starts in one page and ends in the next.
//
// Last, random dense caches against a double softmax, within a bound from the kernels' operations (dense_check).
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <memory>
#include <random>
#include <set>
#include <string>
#include <utility>
#include <vector>

#include "check.h"
#include "kernels/muse_kref.h"

namespace {
using namespace muse_kref;

struct Shape {
  uint32_t qh, kvh, gtgt;   // query heads, KV heads, a global layer's key blocks
  const char* tag;          // in the attention binaries' names
  const char* tp;           // suffix of the muse_prep binaries
};
constexpr Shape kShapes[] = {{32, 2, 128, "Q32KV2", ""}, {16, 1, 128, "Q16KV1", "_TP"}};
constexpr uint32_t kGqa = 16, kSlTgt = 34, kNsup = 16, kTie = 4;
constexpr float kQAmp = 32.0f;
constexpr double kSscale = 0.08838834764831845;   // 128^-0.5

// K on a support's dims at a level: 0, 16, 32, 48, and 60 for the tie level (a 4-bit code of 4 x level, or 15, at
// scale 4 in a global layer's cache).
float kval(uint8_t l) { return l == kTie ? 60.0f : 16.0f * float(l); }
uint32_t kcode(uint8_t l) { return l == kTie ? 15u : 4u * l; }
uint32_t blk_keys(uint32_t len, uint32_t tgt) { return std::max(128u, ((len + tgt - 1u) / tgt + 31u) & ~31u); }
bool pow2(uint32_t n) { return (n & (n - 1u)) == 0; }

struct Mods {
  Dev& dev;
  std::map<std::string, std::unique_ptr<l0::Module>> m;
  l0::Kernel kernel(const std::string& bin, const char* name) {
    auto& p = m[bin];
    if (!p) p = std::make_unique<l0::Module>(dev.ctx, kernels::path(bin));
    return p->kernel(name);
  }
};

struct Stats {
  size_t exact = 0, near = 0, skipped = 0, lists = 0;
};

// A buffer of zeros with a few rows written: uploaded whole, or filled on the card and poked when it is large.
struct Image {
  size_t bytes = 0;
  std::vector<std::pair<size_t, std::vector<uint8_t>>> w;
  template <class T>
  void put(size_t off, const T* v, size_t n) {
    const uint8_t* b = reinterpret_cast<const uint8_t*>(v);
    w.emplace_back(off, std::vector<uint8_t>(b, b + n * sizeof(T)));
  }
  void* upload(Dev& d) const {
    const size_t sz = (bytes + 63) & ~size_t(63);
    if (sz <= (size_t(64) << 20)) {
      std::vector<uint8_t> h(sz, 0);
      for (const auto& [o, v] : w) std::memcpy(&h[o], v.data(), v.size());
      return d.up(h);
    }
    void* p = d.alloc(sz);
    d.imm.fill(p, 0u, sz);
    for (const auto& [o, v] : w) d.imm.copy(static_cast<char*>(p) + o, v.data(), v.size());
    return p;
  }
};
void* filled32(Dev& d, size_t bytes, uint32_t pattern) {
  const size_t sz = (bytes + 63) & ~size_t(63);
  void* p = d.alloc(sz);
  d.imm.fill(p, pattern, sz);
  return p;
}

// ---------------------------------------------------------------------------------------------------------------
// the planted cache of one KV head

struct Key {
  uint8_t lvl[kNsup] = {};                // K's level on each support
  bool wild = false;                      // V off the grid: not summed with more than one other key
  uint16_t v[kHd] = {};                   // V as the attention reads it
  uint32_t vcode[16] = {}, vso[4] = {};   // a global layer's packed V: 8 codes a word, {scale, offset} fp16 a group
};
using Cache = std::map<uint32_t, Key>;

void make_v(std::mt19937& rng, bool global, bool wild, Key& k) {
  k.wild = wild;
  std::normal_distribution<float> nd(0.f, 1.f);
  if (!global) {
    const int style = wild ? int(rng() % 5) : -1;
    for (uint32_t d = 0; d < kHd; ++d) {
      float x;
      switch (style) {
        case -1: x = std::ldexp(float(int(rng() % 255) - 127), -4); break;
        case 0: x = nd(rng); break;
        case 1: x = 1e-3f * nd(rng); break;
        case 2: x = 300.0f * nd(rng); break;
        case 3: x = 0.75f; break;
        default: x = d % 17 ? 0.0f : nd(rng);
      }
      k.v[d] = f32_to_bf16(x);
    }
    return;
  }
  std::uniform_real_distribution<float> uo(-15.f, 0.f);
  for (uint32_t g = 0; g < 4; ++g) {
    uint16_t s16 = 0, o16 = 0;
    bool zero_codes = false;
    switch (wild ? int(rng() % 6) : -1) {
      case -1:   // the grid: (c + o) / 16 with an integer o
        s16 = f32_to_f16_rne(0.0625f);
        o16 = f32_to_f16_rne(-float(rng() % 16));
        break;
      case 0:    // an ordinary trained-looking group
        s16 = f32_to_f16_rne(0.09f);
        o16 = f32_to_f16_rne(uo(rng));
        break;
      case 1:    // the scale floor 2^-24, the smallest fp16 subnormal
        s16 = 0x0001;
        o16 = f32_to_f16_rne(uo(rng));
        break;
      case 2:    // the largest fp16
        s16 = 0x7BFF;
        o16 = f32_to_f16_rne(uo(rng));
        break;
      case 3:    // a zero span of a positive value: codes 0, offset 15
        s16 = f32_to_f16_rne(0.0123f);
        o16 = f32_to_f16_rne(15.0f);
        zero_codes = true;
        break;
      case 4:    // a group of zeros: the floor, offset 0, codes 0
        s16 = 0x0001;
        zero_codes = true;
        break;
      default:   // a subnormal fp16 scale
        s16 = 0x0155;
        o16 = f32_to_f16_rne(-7.5f);
    }
    k.vso[g] = uint32_t(s16) | (uint32_t(o16) << 16);
    const float s = f16_to_f32(s16), o = f16_to_f32(o16);
    for (uint32_t i = 0; i < 32; ++i) {
      const uint32_t c = zero_codes ? 0u : uint32_t(rng() & 15u), d = 32 * g + i;
      k.vcode[d / 8] |= c << (4 * (d % 8));
      k.v[d] = f32_to_bf16((float(c) + o) * s);
    }
  }
}

// Keys for one KV head: a level-1 key on every support among `anchor` (positions every query row sees; `spread`: one
// support a position in turn, for rows that share no key), the positions of `cand` at levels 2 and 3 or with V only,
// a tied pair and three more keys with V only.
void fill_cache(std::mt19937& rng, Cache& c, bool global, bool wild, std::vector<uint32_t> cand,
                const std::vector<uint32_t>& anchor, bool spread) {
  auto key = [&](uint32_t p) -> Key& {
    auto [it, fresh] = c.try_emplace(p);
    if (fresh) make_v(rng, global, wild, it->second);
    return it->second;
  };
  if (spread) {
    for (size_t i = 0; i < anchor.size(); ++i) key(anchor[i]).lvl[i % kNsup] = 1;
  } else {
    for (uint32_t s = 0; s < kNsup; ++s) key(anchor[rng() % anchor.size()]).lvl[s] = 1;
  }
  // 32 of the candidates take a support each at level 2 or 3 (no two of them the same support and level); the others
  // carry V only
  std::shuffle(cand.begin(), cand.end(), rng);
  for (size_t i = 0; i < cand.size(); ++i) {
    Key& k = key(cand[i]);
    if (i < 2 * kNsup) k.lvl[i % kNsup] = std::max<uint8_t>(k.lvl[i % kNsup], uint8_t(2 + i / kNsup));
  }
  std::vector<uint32_t> free_pos;
  for (uint32_t p : anchor)
    if (!c.count(p) && std::find(free_pos.begin(), free_pos.end(), p) == free_pos.end()) free_pos.push_back(p);
  std::shuffle(free_pos.begin(), free_pos.end(), rng);
  const uint32_t tie_sup = rng() % kNsup;
  for (size_t i = 0; i < free_pos.size() && i < 5; ++i) {
    Key& k = key(free_pos[i]);
    if (i < 2 && free_pos.size() >= 2) k.lvl[tie_sup] = kTie;
  }
}

// The attention of a query on support `sup` (-1: a query of zeros) over keys lo..hi of `c`: [128] words, and for each
// 1 = this word, 0 = within one unit of it (a mean over a key count that is no power of two, at a tie of bf16), 2 =
// not fixed by the cache (a mean over off-grid V).
void attend(const Cache& c, int sup, uint32_t lo, uint32_t hi, uint16_t* w, uint8_t* dec) {
  uint8_t top = 0;
  const auto first = c.lower_bound(lo);
  if (sup >= 0)
    for (auto it = first; it != c.end() && it->first <= hi; ++it) top = std::max(top, it->second.lvl[sup]);
  std::vector<const Key*> set;
  bool wild = false;
  for (auto it = first; it != c.end() && it->first <= hi; ++it)
    if (top == 0 || it->second.lvl[sup] == top) {
      set.push_back(&it->second);
      wild = wild || it->second.wild;
    }
  const uint32_t n = top ? uint32_t(set.size()) : hi - lo + 1;
  // keys on one level of a support tie exactly: the query is zero on every other dim, so their scores are the same
  // sum of the same eight products
  if (n == 1 && set.size() == 1) {
    std::memcpy(w, set[0]->v, kHd * 2);
    std::memset(dec, 1, kHd);
    return;
  }
  for (uint32_t d = 0; d < kHd; ++d) {
    double sum = 0;
    if (set.size() <= 2) {   // one fp32 add, the same in either order
      float s = 0.0f;
      for (const Key* k : set) s += bf16_to_f32(k->v[d]);
      sum = s;
    } else if (wild) {
      w[d] = 0;
      dec[d] = 2;
      continue;
    } else {                 // grid values: exact in any order (a few hundred keys of at most 127 units)
      for (const Key* k : set) sum += bf16_to_f32(k->v[d]);
    }
    if (pow2(n)) {
      w[d] = bf16_of(sum / n);
      dec[d] = 1;
    } else {
      dec[d] = bf16_decided(sum / n, &w[d], 0x1p-21) ? 1 : 0;
    }
  }
}

void check_words(Tally& t, Stats& st, const std::vector<uint16_t>& got, const std::vector<uint16_t>& want,
                 const std::vector<uint8_t>& dec, const std::string& what) {
  size_t n = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    bool ok = true;
    if (dec[i] == 1) {
      ok = got[i] == want[i] || ((got[i] | want[i]) & 0x7FFF) == 0;
      ++st.exact;
    } else if (dec[i] == 0) {
      ok = ulps16(got[i], want[i]) <= 1;
      ++st.near;
    } else {
      ++st.skipped;
    }
    if (!ok && n++ < 4)
      std::fprintf(stderr, "%s[%zu]: card 0x%04X, host 0x%04X\n", what.c_str(), i, got[i], want[i]);
  }
  t.fail(what, n, want.size());
}

// A sliding layer's ring or a global layer's packed cache of `rows` rows for KV head j of `kvh`, as device images.
struct CacheImages {
  Image k, v, so;
};
void init_images(CacheImages& im, bool global, size_t rows, uint32_t kvh) {
  im.k.bytes = im.v.bytes = rows * kvh * (global ? 64 : kHd * 2);
  im.so.bytes = global ? rows * kvh * 32 : 0;
}
void plant(CacheImages& im, bool global, size_t row, uint32_t kvh, uint32_t j, const Key& key) {
  if (!global) {
    uint16_t kr[kHd];
    for (uint32_t d = 0; d < kHd; ++d) kr[d] = f32_to_bf16(kval(key.lvl[d / 8]));
    im.k.put((row * kvh + j) * kHd * 2, kr, kHd);
    im.v.put((row * kvh + j) * kHd * 2, key.v, kHd);
    return;
  }
  // word u of K holds dims 8u..8u+7, one support; every K group has scale 4, offset 0
  uint32_t kw[16], so[8];
  for (uint32_t u = 0; u < 16; ++u) kw[u] = kcode(key.lvl[u]) * 0x11111111u;
  for (uint32_t g = 0; g < 4; ++g) {
    so[g] = f32_to_f16_rne(4.0f);
    so[4 + g] = key.vso[g];
  }
  im.k.put((row * kvh + j) * 64, kw, 16);
  im.v.put((row * kvh + j) * 64, key.vcode, 16);
  im.so.put((row * kvh + j) * 32, so, 8);
}

void add_pos(std::set<uint32_t>& s, int64_t p, int64_t lo, int64_t hi) {
  if (p >= lo && p <= hi) s.insert(uint32_t(p));
}
// The anchors of a cache: the candidates every row sees, and a dozen more positions among [lo, hi].
std::vector<uint32_t> anchors_in(std::mt19937& rng, const std::set<uint32_t>& cand, uint32_t lo, uint32_t hi) {
  std::vector<uint32_t> a;
  for (uint32_t p : cand)
    if (p >= lo && p <= hi) a.push_back(p);
  for (int i = 0; i < 12; ++i) a.push_back(lo + rng() % (hi - lo + 1));
  return a;
}
// A query row's heads: head h on support (h + 3 row + seed) % 16, one head of zeros where the cache is on the grid.
void make_q(uint32_t row, uint32_t qh, bool wild, uint32_t seed, uint16_t* q, int* sup) {
  for (uint32_t h = 0; h < qh; ++h) {
    sup[h] = (!wild && h == (7 * row + 5) % qh) ? -1 : int((h + 3 * row + seed) % kNsup);
    for (uint32_t d = 0; d < kHd; ++d)
      q[h * kHd + d] = f32_to_bf16(sup[h] >= 0 && d / 8 == uint32_t(sup[h]) ? kQAmp : 0.0f);
  }
}

// ---------------------------------------------------------------------------------------------------------------
// decode and verify lists

struct Row {
  uint32_t pos, slot;
};
struct DecodeCase {
  const Shape* sh;
  bool sliding;
  uint32_t M;              // the binary's rows
  std::vector<Row> rows;   // the active rows
  bool by_row;             // the rows carry their positions and slots (several requests' lists)
  uint32_t stride;         // a request's rows in a global layer's cache, by_row only
  bool wild;
  uint32_t first = 0;      // on the pool: the page table's slot of the list's slot 0
};

void run_decode(Dev& dev, Mods& mods, Tally& t, Stats& st, const DecodeCase& dc, uint32_t seed) {
  const Shape& sh = *dc.sh;
  const uint32_t qh = sh.qh, kvh = sh.kvh, qn = qh * kHd, M = dc.M, n = uint32_t(dc.rows.size());
  const uint32_t tgt = dc.sliding ? kSlTgt : sh.gtgt;
  const bool global = !dc.sliding;
  std::mt19937 rng(seed);
  uint32_t slots = 1, last_pos = 0;
  for (const Row& r : dc.rows) {
    slots = std::max(slots, r.slot + 1);
    last_pos = std::max(last_pos, r.pos);
  }
  bool run_of_one = true;   // one request's rows at consecutive positions
  for (uint32_t m = 0; m < n; ++m)
    run_of_one = run_of_one && dc.rows[m].slot == dc.rows[0].slot && dc.rows[m].pos == dc.rows[0].pos + m;
  if (!dc.by_row) CHECK(run_of_one && dc.rows[0].slot == 0);
  const size_t slot_rows = dc.sliding ? kRing : (dc.by_row ? dc.stride : size_t(last_pos) + 3);
  std::vector<Cache> caches(size_t(slots) * kvh);
  CacheImages im;
  init_images(im, global, slot_rows * slots, kvh);
  for (uint32_t s = 0; s < slots; ++s) {
    int64_t p0 = -1, p1 = -1;
    for (const Row& r : dc.rows)
      if (r.slot == s) {
        p0 = p0 < 0 ? r.pos : std::min<int64_t>(p0, r.pos);
        p1 = std::max<int64_t>(p1, r.pos);
      }
    if (p0 < 0) continue;
    // a ring row holds one position: keys stay within the 8192 positions up to p1 + 2
    const int64_t floor = dc.sliding ? std::max<int64_t>(0, p1 + 3 - int64_t(kRing)) : 0;
    const int64_t top = dc.sliding ? p1 + 2 : std::min<int64_t>(p1 + 2, int64_t(slot_rows) - 1);
    const uint32_t seen_lo = dc.sliding && p1 >= 2047 ? uint32_t(p1 - 2047) : 0;   // [seen_lo, p0]: seen by every row
    std::set<uint32_t> cand;
    for (int64_t p : {int64_t(0), int64_t(1), int64_t(31), int64_t(32), int64_t(63), int64_t(64), int64_t(127),
                      int64_t(128), int64_t(8191), int64_t(8192), p0 - 2048, p0 - 2047, p0 - 2046, p1 - 2048,
                      p1 - 2047, p0 - 1, p1 + 1, p1 + 2, (p0 & ~int64_t(63)) - 1, p0 & ~int64_t(63),
                      (p0 & ~int64_t(31)) - 1, p0 & ~int64_t(31)})
      add_pos(cand, p, floor, top);
    for (const Row& r : dc.rows)
      if (r.slot == s) add_pos(cand, r.pos, floor, top);
    if (dc.sliding) {
      const int64_t b = (p0 >= 2047 ? p0 - 2047 : 0) & ~int64_t(63);   // the first row's first block
      for (int64_t p : {b, b + 63, b + 64}) add_pos(cand, p, floor, top);
    } else {
      const int64_t b = blk_keys(uint32_t(p0) + 1, tgt), last = (p0 / b) * b, page = p0 / kPage * kPage;
      for (int64_t p : {b - 1, b, 2 * b - 1, 2 * b, last - 1, last, page - 1, page, page / 2 / kPage * kPage - 1,
                        page / 2 / kPage * kPage})
        add_pos(cand, p, floor, top);
    }
    const std::vector<uint32_t> anchor = anchors_in(rng, cand, seen_lo, uint32_t(p0));
    for (uint32_t j = 0; j < kvh; ++j) {
      Cache& c = caches[size_t(s) * kvh + j];
      fill_cache(rng, c, global, dc.wild, std::vector<uint32_t>(cand.begin(), cand.end()), anchor, false);
      for (const auto& [p, key] : c)
        plant(im, global, size_t(s) * slot_rows + (dc.sliding ? p & (kRing - 1) : p), kvh, j, key);
    }
  }
  // the queries, the gate and what the model gives
  std::vector<uint16_t> q(size_t(M) * qn, 0x7FC0), g(size_t(M) * qn, 0), y(size_t(M) * qn, 0), xq(size_t(M) * qn, 0);
  std::vector<uint8_t> dec(size_t(M) * qn, 2), row_fixed(M, 0);
  std::normal_distribution<float> nd(0.f, 2.f);
  for (uint32_t m = 0; m < n; ++m) {
    const Row& r = dc.rows[m];
    std::vector<int> sup(qh);
    make_q(m, qh, dc.wild, seed, &q[size_t(m) * qn], sup.data());
    const uint32_t lo = dc.sliding && r.pos >= 2047 ? r.pos - 2047 : 0;
    bool fixed = true;
    for (uint32_t h = 0; h < qh; ++h) {
      uint16_t o[kHd];
      attend(caches[size_t(r.slot) * kvh + h / kGqa], sup[h], lo, r.pos, o, &dec[size_t(m) * qn + h * kHd]);
      for (uint32_t d = 0; d < kHd; ++d) {
        const size_t i = size_t(m) * qn + h * kHd + d;
        uint16_t sig;
        do {
          const uint32_t pick = rng() % 64;
          g[i] = f32_to_bf16(pick == 0 ? 40.0f : pick == 1 ? -40.0f : pick == 2 ? 0.0f : nd(rng));
        } while (!bf16_decided(sigmoid_d(double(bf16_to_f32(g[i]))), &sig));
        y[i] = f32_to_bf16(bf16_to_f32(sig) * bf16_to_f32(o[d]));   // o x sigmoid(g) in bf16
        fixed = fixed && dec[i] == 1;
      }
    }
    row_fixed[m] = fixed;
    if (fixed) {
      const std::vector<uint16_t> a =
          act_values(std::vector<uint16_t>(y.begin() + size_t(m) * qn, y.begin() + size_t(m + 1) * qn));
      std::copy(a.begin(), a.end(), xq.begin() + size_t(m) * qn);
    }
  }
  std::vector<uint32_t> ctrl(208, 0u);
  ctrl[0] = dc.by_row ? 0u : dc.rows[0].pos;
  ctrl[1] = n;
  if (dc.by_row) {
    for (uint32_t m = 0; m < M; ++m) {   // the rows past the list repeat its first row, as the engine fills them
      ctrl[64 + m] = dc.rows[m < n ? m : 0].pos;
      ctrl[80 + m] = dc.rows[m < n ? m : 0].slot;
    }
    ctrl[96] = dc.stride;
  }
  void* d_q = dev.up(q);
  void* d_g = dev.up(g);
  // the list's arguments that the cache's form decides: flat, and on the pool
  struct Args {
    void *ctrl, *k, *v, *so, *pages;
  } args[2] = {{dev.up(ctrl), im.k.upload(dev), im.v.upload(dev), global ? im.so.upload(dev) : nullptr, nullptr}, {}};
  if (global) {
    std::map<uint32_t, uint32_t> last;
    for (const Row& r : dc.rows) last[r.slot] = std::max(last[r.slot], r.pos);
    CHECK(!dc.by_row || dc.stride % kPage == 0);
    const PageMap pm = page_map(rng, last, dc.first, dc.by_row ? dc.stride / kPage : last_pos / kPage + 1);
    if (dc.by_row)
      for (uint32_t m = 0; m < M; ++m) ctrl[80 + m] += dc.first;
    const size_t kv_row = size_t(kvh) * 64, so_row = size_t(kvh) * 32;
    args[1] = {dev.up(ctrl), pm.copy(dev, args[0].k, kv_row, slot_rows), pm.copy(dev, args[0].v, kv_row, slot_rows),
               pm.copy(dev, args[0].so, so_row, slot_rows), dev.up(pm.table)};
  }
  const size_t acc_bytes = size_t(qh) * tgt * M * kHd * 4, ms_bytes = size_t(qh) * tgt * M * 8;
  const std::string base = "muse_attn_M" + std::to_string(M) + "_T" + std::to_string(tgt) + "_" + sh.tag +
                           (dc.sliding ? "_W2048_R8192" : "_F");
  const std::string prep = "muse_prep_M" + std::to_string(M) + "_W2048_R8192" + sh.tp;
  // muse_attn_decode_shared where the engine takes it: 4 or more rows of one request with one block length
  const bool can_share = global && M >= 4 && run_of_one &&
                         blk_keys(dc.rows[0].pos + 1, tgt) == blk_keys(dc.rows[n - 1].pos + 1, tgt);
  std::vector<Build> builds;
  if (global) builds = global_builds("_G128");
  else builds.push_back({"", false});
  for (int shared = 0; shared <= (can_share ? 1 : 0); ++shared) {
    std::vector<uint32_t> acc0, ms0;   // the first build's partial results
    for (const Build& build : builds) {
      const std::string bin = base + build.sfx;
      const Args& a = args[build.paged];
      // NaN where no block has been written: a reduce that reads a block its row does not have shows
      void* d_acc = filled32(dev, acc_bytes, 0xFFFFFFFFu);
      void* d_ms = filled32(dev, ms_bytes, 0xFFFFFFFFu);
      void* d_xq = dev.filled(size_t(M) * qn * 2, 0xA5);
      l0::Kernel kd = mods.kernel(bin, shared ? "muse_attn_decode_shared" : "muse_attn_decode");
      kd.group_size(shared ? 32u * M : 32u);
      kd.arg_ptr(0, a.ctrl);
      kd.arg_ptr(1, d_q);
      kd.arg_ptr(2, a.k);
      kd.arg_ptr(3, a.v);
      if (global) {
        kd.arg_ptr(4, a.so);
        kd.arg_ptr(5, d_acc);
        kd.arg_ptr(6, d_ms);
        if (build.paged) kd.arg_ptr(7, a.pages);
      } else {
        kd.arg_ptr(4, d_acc);
        kd.arg_ptr(5, d_ms);
      }
      dev.run(kd, kvh, tgt, shared ? 1u : M);
      char name[160];
      std::snprintf(name, sizeof name, "%s %s%s M %u rows %u pos %u%s%s%s", dc.sliding ? "sliding" : "global", sh.tag,
                    build.sfx.c_str(), M, n, dc.rows[0].pos, dc.by_row ? " by row" : "", shared ? " shared" : "",
                    dc.wild ? " wild" : "");
      if (global) {
        std::vector<uint32_t> acc = dev.down<uint32_t>(d_acc, acc_bytes / 4);
        std::vector<uint32_t> ms = dev.down<uint32_t>(d_ms, ms_bytes / 4);
        if (acc0.empty()) {
          acc0 = std::move(acc);
          ms0 = std::move(ms);
        } else {
          same(t, acc, acc0, std::string(name) + ": sums a block against the flat build's");
          same(t, ms, ms0, std::string(name) + ": maxima a block against the flat build's");
        }
      }
      std::vector<uint16_t> got_xq, want_xq;
      if (dc.sliding) {
        l0::Kernel kr = mods.kernel(bin, "muse_attn_reduce_gate_q");
        kr.group_size(qh * 32u);
        kr.arg_ptr(0, a.ctrl);
        kr.arg_ptr(1, d_acc);
        kr.arg_ptr(2, d_ms);
        kr.arg_ptr(3, d_g);
        kr.arg_ptr(4, d_xq);
        dev.run(kr, 1, M);
      } else {
        void* d_out = dev.filled(size_t(M) * qn * 2, 0xA5);
        void* d_am = dev.filled(size_t(M) * 2 * qh * 4, 0xA5);
        l0::Kernel kr = mods.kernel(bin, "muse_attn_reduce_gate_h2");
        kr.group_size(64);
        kr.arg_ptr(0, a.ctrl);
        kr.arg_ptr(1, d_acc);
        kr.arg_ptr(2, d_ms);
        kr.arg_ptr(3, d_g);
        kr.arg_ptr(4, d_out);
        kr.arg_ptr(5, d_am);
        dev.run(kr, 2 * qh, M);
        l0::Kernel kq = mods.kernel(prep, "muse_quant_row");
        kq.group_size(256);
        kq.arg_ptr(0, d_out);
        kq.arg_ptr(1, d_am);
        kq.arg(2, 2 * qh);
        kq.arg(3, qn);
        kq.arg_ptr(4, d_xq);
        dev.run(kq, qn / 256, M);
        // the gated output, word for word where the cache fixes it; zeros in the rows past the list
        const std::vector<uint16_t> out = dev.down<uint16_t>(d_out, size_t(M) * qn);
        std::vector<uint8_t> dd(dec);
        for (auto& x : dd) x = x == 1 ? 1 : 2;
        std::vector<uint16_t> yy(y);
        for (size_t i = size_t(n) * qn; i < size_t(M) * qn; ++i) {
          dd[i] = 1;
          yy[i] = 0;
        }
        check_words(t, st, out, yy, dd, std::string(name) + ": gated output");
        // each half head's largest |y|
        const std::vector<float> am = dev.down<float>(d_am, size_t(M) * 2 * qh);
        std::vector<float> got_am, want_am;
        for (uint32_t m = 0; m < M; ++m)
          for (uint32_t gi = 0; gi < 2 * qh; ++gi) {
            if (m < n && !row_fixed[m]) continue;
            float a = 0.0f;
            for (uint32_t d = 0; d < 64 && m < n; ++d)
              a = std::max(a, std::fabs(bf16_to_f32(y[size_t(m) * qn + gi * 64 + d])));
            got_am.push_back(am[size_t(m) * 2 * qh + gi]);
            want_am.push_back(a);
          }
        same(t, got_am, want_am, std::string(name) + ": maxima");
      }
      const std::vector<uint16_t> gx = dev.down<uint16_t>(d_xq, size_t(M) * qn);
      for (uint32_t m = 0; m < M; ++m) {
        if (m < n && !row_fixed[m]) {
          st.skipped += qn;
          continue;
        }
        for (uint32_t i = 0; i < qn; ++i) {
          got_xq.push_back(gx[size_t(m) * qn + i]);
          // past the list: a sliding layer's reduce writes nothing, a global layer's activation of zeros is zero
          want_xq.push_back(m < n ? xq[size_t(m) * qn + i] : uint16_t(dc.sliding ? 0xA5A5 : 0));
        }
      }
      st.exact += want_xq.size();
      zeros_equal(t, got_xq, want_xq, std::string(name) + ": int8 activation");
      ++st.lists;
    }
  }
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// the prompt pass

enum PfKind { kPfSliding, kPfGlobal, kPfSplit };

// The engine's split of a global layer's keys for a short chunk deep in the context.
void split_spans(uint32_t depth, uint32_t C, uint32_t* span, uint32_t* nsp) {
  const uint32_t tgt = std::clamp(256u / std::max(C, 1u), 2u, 16u);
  *span = ((depth + tgt - 1u) / tgt + 63u) / 64u * 64u;
  *nsp = (depth + *span - 1u) / *span;
}

struct PfBufs {
  void *q, *k, *v, *out;
};
// One chunk of C rows at pos, launched as the engine's prompt pass launches it; returns out [C][qh][128].
std::vector<uint16_t> launch_pf(Dev& dev, Mods& mods, const Shape& sh, PfKind kind, uint32_t pos, uint32_t C,
                                const PfBufs& b) {
  const uint32_t qh = sh.qh, kvh = sh.kvh, qn = qh * kHd, depth = pos + C;
  const std::string base = std::string("muse_pf_attn_") + sh.tag;
  if (kind == kPfSplit) {
    uint32_t span, nsp;
    split_spans(depth, C, &span, &nsp);
    void* d_op = filled32(dev, size_t(nsp) * C * qn * 4, 0xFFFFFFFFu);
    void* d_ml = filled32(dev, size_t(2) * nsp * C * qh * 4, 0xFFFFFFFFu);
    l0::Kernel fa = mods.kernel(base + "_F_SPLIT", "muse_pf_flash_attn");
    fa.group_size(64);
    fa.arg_ptr(0, b.q);
    fa.arg_ptr(1, b.k);
    fa.arg_ptr(2, b.v);
    fa.arg_ptr(3, d_op);
    fa.arg_ptr(4, d_ml);
    fa.arg(5, pos);
    fa.arg(6, C);
    fa.arg(7, span);
    dev.run(fa, (C + 1) / 2, kvh, nsp);
    l0::Kernel mg = mods.kernel(base + "_F_SPLIT", "muse_pf_attn_merge");
    mg.group_size(kHd);
    mg.arg_ptr(0, d_op);
    mg.arg_ptr(1, d_ml);
    mg.arg_ptr(2, b.out);
    mg.arg(3, pos);
    mg.arg(4, C);
    mg.arg(5, nsp);
    mg.arg(6, span);
    dev.run(mg, qh, C, 1);
  } else {
    // a global layer goes in launches of 256 rows, a sliding one whole
    const uint32_t sub = kind == kPfSliding ? C : 256u;
    for (uint32_t r0 = 0; r0 < C; r0 += sub) {
      const uint32_t rc = std::min(sub, C - r0);
      l0::Kernel fa = mods.kernel(base + (kind == kPfSliding ? "_W2048_R8192" : "_F"), "muse_pf_flash_attn");
      fa.group_size(64);
      fa.arg_ptr(0, static_cast<char*>(b.q) + size_t(r0) * qn * 2);
      fa.arg_ptr(1, b.k);
      fa.arg_ptr(2, b.v);
      fa.arg_ptr(3, static_cast<char*>(b.out) + size_t(r0) * qn * 2);
      fa.arg(4, pos + r0);
      fa.arg(5, rc);
      dev.run(fa, (rc + 1) / 2, kvh, 1);
    }
  }
  return dev.down<uint16_t>(b.out, size_t(C) * qn);
}

// A global layer's packed cache [depth] through muse_kv_widen: bf16 K and V [depth][kvh][128], with `pad` rows of
// 0xA5 behind them that the kernel must leave alone. A pool build takes the page table, `pages`.
void widen(Dev& dev, Mods& mods, const Shape& sh, void* d_k, void* d_v, void* d_so, uint32_t depth, void** wk,
           void** wv, size_t* pad_bytes, const std::string& sfx = "", void* pages = nullptr) {
  const size_t row = size_t(sh.kvh) * kHd * 2, rows = (size_t(depth) + 15) / 16 * 16 + 64;
  *pad_bytes = (rows - depth) * row;
  *wk = filled32(dev, rows * row, 0xA5A5A5A5u);
  *wv = filled32(dev, rows * row, 0xA5A5A5A5u);
  l0::Kernel wd = mods.kernel(std::string("muse_prep_M4096_W0") + sh.tp + sfx, "muse_kv_widen");
  wd.group_size(256);
  wd.arg_ptr(0, d_k);
  wd.arg_ptr(1, d_v);
  wd.arg_ptr(2, d_so);
  wd.arg_ptr(3, *wk);
  wd.arg_ptr(4, *wv);
  wd.arg(5, depth);
  if (pages) wd.arg_ptr(6, pages);
  dev.run(wd, (depth + 15) / 16, sh.kvh);
}

void run_pf(Dev& dev, Mods& mods, Tally& t, Stats& st, const Shape& sh, PfKind kind, uint32_t pos, uint32_t C,
            bool wild, uint32_t seed) {
  const uint32_t qh = sh.qh, kvh = sh.kvh, qn = qh * kHd, depth = pos + C;
  const bool sliding = kind == kPfSliding, global = !sliding;
  // rows more than a window apart share no key: one support a position in turn, V on the grid
  const bool spread = sliding && C > kWindow;
  if (spread) wild = false;
  std::mt19937 rng(seed);
  const int64_t P = pos, D = depth;
  const int64_t floor = sliding ? std::max<int64_t>(0, D + 1 - int64_t(kRing)) : 0, top = sliding ? D : D - 1;
  std::set<uint32_t> cand;
  for (int64_t p : {int64_t(0), int64_t(1), int64_t(63), int64_t(64), int64_t(255), int64_t(256), int64_t(8191),
                    int64_t(8192), P - 2048, P - 2047, P - 2046, P - 1, P, P + 1, D - 2, D - 1, D, D - 2049, D - 2048,
                    (P & ~int64_t(63)) - 1, P & ~int64_t(63), (D & ~int64_t(63)) - 1, D & ~int64_t(63), P + 255,
                    P + 256, P + int64_t(C) / 2})
    add_pos(cand, p, floor, top);
  if (kind == kPfSplit) {
    uint32_t span, nsp;
    split_spans(depth, C, &span, &nsp);
    for (uint32_t i = 1; i < nsp; ++i) {
      add_pos(cand, int64_t(i) * span - 1, floor, top);
      add_pos(cand, int64_t(i) * span, floor, top);
    }
  }
  const uint32_t first_key = uint32_t(std::max<int64_t>(floor, P - 2047));
  for (int i = 0; i < 24; ++i) cand.insert(first_key + rng() % (depth - first_key));
  std::vector<uint32_t> anchor;
  if (spread) {
    for (uint32_t p = first_key; p < depth; p += 61) anchor.push_back(p);
  } else {
    const uint32_t seen_lo = sliding && depth - 1 >= 2047 ? depth - 1 - 2047 : 0;   // [seen_lo, pos]: every row's
    anchor = anchors_in(rng, cand, seen_lo, pos);
  }
  std::vector<Cache> caches(kvh);
  CacheImages im;
  const size_t rows = sliding ? kRing : depth;
  init_images(im, global, rows, kvh);
  for (uint32_t j = 0; j < kvh; ++j) {
    fill_cache(rng, caches[j], global, wild, std::vector<uint32_t>(cand.begin(), cand.end()), anchor, spread);
    for (const auto& [p, key] : caches[j]) plant(im, global, sliding ? p & (kRing - 1) : p, kvh, j, key);
  }
  char name[160];
  std::snprintf(name, sizeof name, "prompt %s %s pos %u rows %u%s",
                kind == kPfSliding ? "sliding" : kind == kPfGlobal ? "global" : "global split", sh.tag, pos, C,
                wild ? " wild" : "");
  PfBufs b{};
  b.k = im.k.upload(dev);
  b.v = im.v.upload(dev);
  if (global) {
    void* d_so = im.so.upload(dev);
    const PageMap pm = page_map(rng, {{0u, depth - 1}}, 0, (depth - 1) / kPage + 1);
    void* const paged[3] = {pm.copy(dev, b.k, size_t(kvh) * 64, rows), pm.copy(dev, b.v, size_t(kvh) * 64, rows),
                            pm.copy(dev, d_so, size_t(kvh) * 32, rows)};
    void* d_pages = dev.up(pm.table);
    // the unpacked cache: every key's words, zeros where nothing is planted, nothing past the depth
    const size_t words = size_t(depth) * kvh * kHd;
    std::vector<uint16_t> want_k(words, 0), want_v(words, 0);
    for (uint32_t j = 0; j < kvh; ++j)
      for (const auto& [p, key] : caches[j])
        for (uint32_t d = 0; d < kHd; ++d) {
          // the format's value of a K code: (code + 0) x 4, rounded to bf16
          want_k[(size_t(p) * kvh + j) * kHd + d] = f32_to_bf16(float(kcode(key.lvl[d / 8])) * 4.0f);
          want_v[(size_t(p) * kvh + j) * kHd + d] = key.v[d];
        }
    void *wk = nullptr, *wv = nullptr;
    for (const Build& build : global_builds("_G256")) {
      size_t pad;
      if (build.paged)
        widen(dev, mods, sh, paged[0], paged[1], paged[2], depth, &wk, &wv, &pad, build.sfx, d_pages);
      else
        widen(dev, mods, sh, b.k, b.v, d_so, depth, &wk, &wv, &pad, build.sfx);
      const std::string what = std::string(name) + build.sfx;
      same(t, dev.down<uint16_t>(wk, words), want_k, what + ": widened K");
      same(t, dev.down<uint16_t>(wv, words), want_v, what + ": widened V");
      untouched(t, dev.down<uint8_t>(static_cast<char*>(wk) + words * 2, pad), 0, pad, 0xA5, what + ": widened K");
      untouched(t, dev.down<uint8_t>(static_cast<char*>(wv) + words * 2, pad), 0, pad, 0xA5, what + ": widened V");
      st.exact += 2 * words;
    }
    b.k = wk;
    b.v = wv;
  }
  std::vector<uint16_t> q(size_t(C) * qn), want(size_t(C) * qn);
  std::vector<uint8_t> dec(size_t(C) * qn);
  std::vector<int> sup(qh);
  for (uint32_t r = 0; r < C; ++r) {
    make_q(r, qh, wild, seed, &q[size_t(r) * qn], sup.data());
    const uint32_t hi = pos + r, lo = sliding && hi >= 2047 ? hi - 2047 : 0;
    for (uint32_t h = 0; h < qh; ++h)
      attend(caches[h / kGqa], sup[h], lo, hi, &want[size_t(r) * qn + h * kHd], &dec[size_t(r) * qn + h * kHd]);
  }
  b.q = dev.up(q);
  b.out = dev.filled(size_t(C) * qn * 2, 0xA5);
  check_words(t, st, launch_pf(dev, mods, sh, kind, pos, C, b), want, dec, name);
  ++st.lists;
  dev.release();
}

// ---------------------------------------------------------------------------------------------------------------
// random caches against a double softmax

// q [R][qh][128], dense K and V [rows][kvh][128] as the attention reads them (key p at row_of(p)), row r over keys
// lo[r]..hi[r], against the card's bf16 `got` [R][qh][128].
//
// The bound, from the kernels' operations. A score is 128 exact products of bf16 pairs added in fp32: its error is at
// most 128 x 2^-24 x sum |q_i k_i|, times 128^-0.5, plus 2^-23 |s| for the scaling: ds. A weight exp(s - m) then
// carries a relative error of 2 ds (s and m) plus 2^-20 (the subtractions and two exps of 3 units, the key's and its
// block's or span's in the merge): ep. The weight enters P x V as hi + lo bf16 halves, 2^-16 of it lost at most, while
// the normaliser adds the fp32 weight. The sums over n keys in fp32, with a rescale a tile and a merge of up to 512
// blocks, lose (n + 640) x 2^-24 each. The quotient of the two sums is therefore within
//   E = 2 ep + 2^-16 + 2 (n + 640) 2^-24
// of sum P |v| (the weighted sum of magnitudes; the output itself can cancel), and its bf16 rounding adds half a unit
// of the output.
template <class RowOf>
void dense_check(Tally& t, const std::string& what, const std::vector<uint16_t>& q, const std::vector<float>& kd,
                 const std::vector<float>& vd, const Shape& sh, uint32_t R, const std::vector<uint32_t>& lo,
                 const std::vector<uint32_t>& hi, RowOf row_of, const std::vector<uint16_t>& got) {
  const uint32_t qh = sh.qh, kvh = sh.kvh;
  size_t bad = 0;
  double worst = 0;
  for (uint32_t r = 0; r < R; ++r)
    for (uint32_t h = 0; h < qh; ++h) {
      const uint32_t j = h / kGqa, n = hi[r] - lo[r] + 1;
      float qf[kHd];
      for (uint32_t d = 0; d < kHd; ++d) qf[d] = bf16_to_f32(q[(size_t(r) * qh + h) * kHd + d]);
      std::vector<double> s(n);
      double mx = -1e300, ds = 0;
      for (uint32_t p = lo[r]; p <= hi[r]; ++p) {
        const float* kr = &kd[(size_t(row_of(p)) * kvh + j) * kHd];
        double a = 0, aa = 0;
        for (uint32_t d = 0; d < kHd; ++d) {
          const double x = double(qf[d]) * kr[d];
          a += x;
          aa += std::fabs(x);
        }
        s[p - lo[r]] = a * kSscale;
        mx = std::max(mx, a * kSscale);
        ds = std::max(ds, (128 * 0x1p-24 * aa) * kSscale + 0x1p-23 * std::fabs(a * kSscale));
      }
      double z = 0, o[kHd] = {}, ab[kHd] = {};
      for (uint32_t p = lo[r]; p <= hi[r]; ++p) {
        const double w = std::exp(s[p - lo[r]] - mx);
        z += w;
        const float* vr = &vd[(size_t(row_of(p)) * kvh + j) * kHd];
        for (uint32_t d = 0; d < kHd; ++d) {
          o[d] += w * vr[d];
          ab[d] += w * std::fabs(vr[d]);
        }
      }
      const double E = 2 * (2 * ds + 0x1p-20) + 0x1p-16 + 2 * (double(n) + 640) * 0x1p-24;
      for (uint32_t d = 0; d < kHd; ++d) {
        const double want = o[d] / z, gv = bf16_to_f32(got[(size_t(r) * qh + h) * kHd + d]);
        const double mag = std::max({std::fabs(want), std::fabs(gv), 0x1p-120});
        const double tol = 0.5 * std::ldexp(1.0, std::ilogb(mag) - 7) + E * ab[d] / z;
        const double ratio = std::fabs(gv - want) / tol;
        worst = std::max(worst, ratio);
        if (!(ratio <= 1.0) && bad++ < 4)
          std::fprintf(stderr, "%s row %u head %u dim %u: card %.8g, host %.8g, bound %.3g\n", what.c_str(), r, h, d,
                       gv, want, tol);
      }
    }
  std::printf("%s: worst difference %.2f of its bound\n", what.c_str(), worst);
  t.fail(what, bad, size_t(R) * qh * kHd);
}

// A dense random cache of `rows` keys: a sliding layer's bf16 rows or a global layer's packed groups (random codes,
// trained-looking scales and offsets), with the values the attention reads.
struct Dense {
  std::vector<float> k, v;
  void *d_k, *d_v, *d_so;
};
Dense dense_cache(Dev& dev, std::mt19937& rng, bool global, size_t rows, uint32_t kvh) {
  Dense c{std::vector<float>(rows * kvh * kHd), std::vector<float>(rows * kvh * kHd), nullptr, nullptr, nullptr};
  std::normal_distribution<float> nd(0.f, 1.f);
  if (!global) {
    std::vector<uint16_t> kb(c.k.size()), vb(c.v.size());
    for (size_t i = 0; i < kb.size(); ++i) {
      kb[i] = f32_to_bf16(nd(rng));
      vb[i] = f32_to_bf16(nd(rng));
      c.k[i] = bf16_to_f32(kb[i]);
      c.v[i] = bf16_to_f32(vb[i]);
    }
    c.d_k = dev.up(kb);
    c.d_v = dev.up(vb);
    return c;
  }
  std::uniform_real_distribution<float> us(0.04f, 0.14f), uo(-9.0f, -6.0f);
  std::vector<uint32_t> kc(rows * kvh * 16), vc(kc.size()), so(rows * kvh * 8);
  for (auto& x : kc) x = uint32_t(rng());
  for (auto& x : vc) x = uint32_t(rng());
  for (auto& x : so) x = uint32_t(f32_to_f16_rne(us(rng))) | (uint32_t(f32_to_f16_rne(uo(rng))) << 16);
  for (size_t rj = 0; rj < rows * kvh; ++rj)
    for (uint32_t d = 0; d < kHd; ++d) {
      // K's group of dim d: dims 16 g .. 16 g + 15 of either half; V's: 32 consecutive dims
      const uint32_t kso = so[rj * 8 + (d % 64) / 16], vso = so[rj * 8 + 4 + d / 32];
      const uint32_t kq = (kc[rj * 16 + d / 8] >> (4 * (d % 8))) & 15u;
      const uint32_t vq = (vc[rj * 16 + d / 8] >> (4 * (d % 8))) & 15u;
      c.k[rj * kHd + d] = rf((float(kq) + f16_to_f32(uint16_t(kso >> 16))) * f16_to_f32(uint16_t(kso)));
      c.v[rj * kHd + d] = rf((float(vq) + f16_to_f32(uint16_t(vso >> 16))) * f16_to_f32(uint16_t(vso)));
    }
  c.d_k = dev.up(kc);
  c.d_v = dev.up(vc);
  c.d_so = dev.up(so);
  return c;
}
std::vector<uint16_t> random_q(std::mt19937& rng, size_t n) {
  std::normal_distribution<float> nd(0.f, 4.f);   // a head norm times 3.87
  std::vector<uint16_t> q(n);
  for (auto& x : q) x = f32_to_bf16(nd(rng));
  return q;
}

// A global layer's decode list of M rows from pos (the shared entry where the engine takes it) through
// muse_attn_reduce_gate_h2 with the gate open (sigmoid(40) is 1 in bf16): its bf16 output is the attention's.
void random_decode(Dev& dev, Mods& mods, Tally& t, const Shape& sh, uint32_t M, uint32_t pos, uint32_t seed) {
  const uint32_t qh = sh.qh, kvh = sh.kvh, qn = qh * kHd, tgt = sh.gtgt;
  std::mt19937 rng(seed);
  Dense c = dense_cache(dev, rng, true, size_t(pos) + M, kvh);
  const std::vector<uint16_t> q = random_q(rng, size_t(M) * qn);
  uint16_t one;
  CHECK(bf16_decided(sigmoid_d(40.0), &one) && one == f32_to_bf16(1.0f));
  std::vector<uint32_t> ctrl(208, 0u);
  ctrl[0] = pos;
  ctrl[1] = M;
  void* d_ctrl = dev.up(ctrl);
  void* d_q = dev.up(q);
  void* d_g = dev.up(std::vector<uint16_t>(size_t(M) * qn, f32_to_bf16(40.0f)));
  const PageMap pm = page_map(rng, {{0u, pos + M - 1}}, 0, (pos + M - 1) / kPage + 1);
  void* const cache[2][3] = {{c.d_k, c.d_v, c.d_so},
                             {pm.copy(dev, c.d_k, size_t(kvh) * 64, size_t(pos) + M),
                              pm.copy(dev, c.d_v, size_t(kvh) * 64, size_t(pos) + M),
                              pm.copy(dev, c.d_so, size_t(kvh) * 32, size_t(pos) + M)}};
  void* d_pages = dev.up(pm.table);
  const std::string base = "muse_attn_M" + std::to_string(M) + "_T" + std::to_string(tgt) + "_" + sh.tag + "_F";
  const bool shared = M >= 4 && blk_keys(pos + 1, tgt) == blk_keys(pos + M, tgt);
  std::vector<uint16_t> out;   // the first build's
  for (const Build& build : global_builds("_G128")) {
    void* d_acc = filled32(dev, size_t(qh) * tgt * M * kHd * 4, 0xFFFFFFFFu);
    void* d_ms = filled32(dev, size_t(qh) * tgt * M * 8, 0xFFFFFFFFu);
    void* d_out = dev.filled(size_t(M) * qn * 2, 0xA5);
    void* d_am = dev.filled(size_t(M) * 2 * qh * 4, 0xA5);
    l0::Kernel kd = mods.kernel(base + build.sfx, shared ? "muse_attn_decode_shared" : "muse_attn_decode");
    kd.group_size(shared ? 32u * M : 32u);
    kd.arg_ptr(0, d_ctrl);
    kd.arg_ptr(1, d_q);
    for (uint32_t i = 0; i < 3; ++i) kd.arg_ptr(2 + i, cache[build.paged][i]);
    kd.arg_ptr(5, d_acc);
    kd.arg_ptr(6, d_ms);
    if (build.paged) kd.arg_ptr(7, d_pages);
    dev.run(kd, kvh, tgt, shared ? 1u : M);
    l0::Kernel kr = mods.kernel(base + build.sfx, "muse_attn_reduce_gate_h2");
    kr.group_size(64);
    kr.arg_ptr(0, d_ctrl);
    kr.arg_ptr(1, d_acc);
    kr.arg_ptr(2, d_ms);
    kr.arg_ptr(3, d_g);
    kr.arg_ptr(4, d_out);
    kr.arg_ptr(5, d_am);
    dev.run(kr, 2 * qh, M);
    std::vector<uint16_t> got = dev.down<uint16_t>(d_out, size_t(M) * qn);
    if (out.empty())
      out = std::move(got);
    else
      same(t, got, out, "random " + base + build.sfx + " pos " + std::to_string(pos) + " against the flat build");
  }
  std::vector<uint32_t> lo(M, 0), hi(M);
  for (uint32_t m = 0; m < M; ++m) hi[m] = pos + m;
  char name[120];
  std::snprintf(name, sizeof name, "random global %s M %u pos %u%s", sh.tag, M, pos, shared ? " shared" : "");
  dense_check(t, name, q, c.k, c.v, sh, M, lo, hi, [](uint32_t p) { return p; }, out);
  dev.release();
}

void random_pf(Dev& dev, Mods& mods, Tally& t, const Shape& sh, PfKind kind, uint32_t pos, uint32_t C,
               uint32_t seed) {
  const uint32_t qh = sh.qh, kvh = sh.kvh, qn = qh * kHd, depth = pos + C;
  const bool sliding = kind == kPfSliding;
  std::mt19937 rng(seed);
  Dense c = dense_cache(dev, rng, !sliding, sliding ? kRing : depth, kvh);
  const std::vector<uint16_t> q = random_q(rng, size_t(C) * qn);
  PfBufs b{dev.up(q), c.d_k, c.d_v, dev.filled(size_t(C) * qn * 2, 0xA5)};
  if (!sliding) {
    size_t pad;
    widen(dev, mods, sh, c.d_k, c.d_v, c.d_so, depth, &b.k, &b.v, &pad);
    Tally tw;
    same(tw, dev.down<uint16_t>(b.k, c.k.size()), narrow(c.k), "random cache: widened K");
    same(tw, dev.down<uint16_t>(b.v, c.v.size()), narrow(c.v), "random cache: widened V");
    t.bad += tw.bad;
    t.checks += tw.checks;
  }
  std::vector<uint32_t> lo(C), hi(C);
  for (uint32_t r = 0; r < C; ++r) {
    hi[r] = pos + r;
    lo[r] = sliding && hi[r] >= 2047 ? hi[r] - 2047 : 0;
  }
  char name[120];
  std::snprintf(name, sizeof name, "random prompt %s %s pos %u rows %u",
                kind == kPfSliding ? "sliding" : kind == kPfGlobal ? "global" : "global split", sh.tag, pos, C);
  const std::vector<uint16_t> got = launch_pf(dev, mods, sh, kind, pos, C, b);
  dense_check(t, name, q, c.k, c.v, sh, C, lo, hi,
              [sliding](uint32_t p) { return sliding ? p & (kRing - 1) : p; }, got);
  dev.release();
}

}  // namespace

int main() {
  Dev dev;
  Mods mods{dev, {}};
  Tally t;
  Stats st;
  uint32_t seed = 1;

  // --- decode and verify lists
  for (const Shape& sh : kShapes)
    for (const bool sliding : {true, false}) {
      // the plain step at every position named above
      for (const uint32_t P : {0u, 1u, 31u, 32u, 2046u, 2047u, 2048u, 2049u, 8191u, 8192u, 8193u, 1000000u})
        run_decode(dev, mods, t, st, {&sh, sliding, 1, {{P, 0}}, false, 0, (seed & 1) != 0}, seed), ++seed;
      // a global row's blocks of 160 and 192 keys, some across a page's edge, its last key before, on and after one
      if (!sliding)
        for (const uint32_t P : {4095u, 4096u, 18431u, 18432u, 20479u, 20480u, 20481u, 22527u, 22528u})
          run_decode(dev, mods, t, st, {&sh, false, 1, {{P, 0}}, false, 0, (seed & 1) != 0}, seed), ++seed;
      for (const uint32_t M : {2u, 4u, 8u, 16u}) {
        // a run of positions across each edge: every row active, the last one or more left out
        for (const uint32_t e : {0u, 31u, 2047u, 8191u, 18431u, 20479u, 22527u, 1000000u}) {
          if (!sliding && e == 1000000u && M != 16) continue;   // a million packed keys once a shape
          if (sliding && e > 8191u && e < 1000000u) continue;   // blocks across a page's edge: the global layers'
          const uint32_t P = e == 0 ? 0 : e - M + 1 + M / 2;
          std::vector<uint32_t> counts{M};
          if (e == 31 || e == 8191) counts.push_back(M - 1);
          if (e == 2047 && M >= 8) counts.push_back(M / 2 + 1);
          for (const uint32_t n : counts) {
            std::vector<Row> rows;
            for (uint32_t m = 0; m < n; ++m) rows.push_back({P + m, 0});
            run_decode(dev, mods, t, st, {&sh, sliding, M, rows, false, 0, (seed & 1) != 0}, seed), ++seed;
          }
        }
        // several requests' rows: three runs in three slots, in the order 1, 0, 2, each row with its own position
        for (const uint32_t n : {M, M - 1}) {
          const uint32_t start[3] = {2046, 8190, 0}, slot[3] = {1, 0, 2};
          std::vector<Row> rows;
          for (uint32_t m = 0; m < n; ++m) {
            const uint32_t run = m * 3 / n;
            rows.push_back({start[run] + (m - (run * n + 2) / 3), slot[run]});
          }
          run_decode(dev, mods, t, st, {&sh, sliding, M, rows, true, 10240, (seed & 1) != 0}, seed), ++seed;
        }
        // one request's run in slot 1 of 2, its rows with their positions: the shared entry behind a slot offset
        std::vector<Row> rows;
        for (uint32_t m = 0; m < M; ++m) rows.push_back({600 + m, 1});
        run_decode(dev, mods, t, st, {&sh, sliding, M, rows, true, 10240, false}, seed), ++seed;
      }
    }
  // the 16th request at the largest context, 1,048,576 positions: the page table's last entries, alone and beside the
  // 15th's first pages
  for (const Shape& sh : kShapes) {
    constexpr uint32_t kMost = 1048576;
    run_decode(dev, mods, t, st, {&sh, false, 1, {{kMost - 1, 0}}, true, kMost, false, 15}, seed), ++seed;
    std::vector<Row> run, two;
    for (uint32_t m = 0; m < 16; ++m) {
      run.push_back({kMost - 16 + m, 0});
      two.push_back(m < 8 ? Row{2044 + m, 0} : Row{kMost - 16 + m, 1});
    }
    run_decode(dev, mods, t, st, {&sh, false, 16, run, true, kMost, false, 15}, seed), ++seed;
    run_decode(dev, mods, t, st, {&sh, false, 16, two, true, kMost, false, 14}, seed), ++seed;
  }
  std::printf("decode: %zu lists, %zu values exact, %zu not fixed by the cache\n", st.lists, st.exact, st.skipped);
  const size_t decode_lists = st.lists;

  // --- the prompt pass
  struct Chunk {
    uint32_t pos, C;
  };
  for (const Shape& sh : kShapes) {
    for (const Chunk c : {Chunk{0, 1}, Chunk{0, 15}, Chunk{0, 16}, Chunk{0, 17}, Chunk{0, 63}, Chunk{0, 64},
                          Chunk{0, 65}, Chunk{0, 320}, Chunk{0, 321}, Chunk{0, 4096}, Chunk{2047, 1},
                          Chunk{2040, 17}, Chunk{2040, 64}, Chunk{1900, 321}, Chunk{8180, 17}, Chunk{8100, 320},
                          Chunk{4096, 4096}, Chunk{1000000, 65}, Chunk{999990, 321}})
      run_pf(dev, mods, t, st, sh, kPfSliding, c.pos, c.C, (seed & 1) != 0, seed), ++seed;
    for (const Chunk c : {Chunk{0, 1}, Chunk{0, 15}, Chunk{0, 16}, Chunk{0, 17}, Chunk{0, 63}, Chunk{0, 64},
                          Chunk{0, 65}, Chunk{0, 320}, Chunk{0, 321}, Chunk{0, 4096}, Chunk{1000, 17},
                          Chunk{1000, 321}, Chunk{2031, 17}, Chunk{2032, 17}, Chunk{3000, 4096}, Chunk{8100, 320},
                          Chunk{70000, 64}})
      run_pf(dev, mods, t, st, sh, kPfGlobal, c.pos, c.C, (seed & 1) != 0, seed), ++seed;
    // the split form where the engine takes it: at most 192 rows, 4,096 keys or more
    for (const Chunk c : {Chunk{4095, 1}, Chunk{4090, 15}, Chunk{5000, 16}, Chunk{5000, 17}, Chunk{8100, 63},
                          Chunk{8100, 64}, Chunk{9000, 65}, Chunk{4100, 192}, Chunk{70000, 16}})
      run_pf(dev, mods, t, st, sh, kPfSplit, c.pos, c.C, (seed & 1) != 0, seed), ++seed;
  }
  std::printf("prompt pass: %zu chunks; in all %zu values exact, %zu within one unit, %zu not fixed by the cache\n",
              st.lists - decode_lists, st.exact, st.near, st.skipped);
  // the caches are built so that nearly every value is fixed: a test that skips its values checks nothing
  CHECK(st.skipped * 50 < st.exact);

  // --- random caches against a double softmax
  random_decode(dev, mods, t, kShapes[0], 1, 3000, 101);
  random_decode(dev, mods, t, kShapes[0], 16, 2000, 102);
  random_decode(dev, mods, t, kShapes[1], 8, 2500, 103);
  random_decode(dev, mods, t, kShapes[0], 16, 22520, 109);
  random_decode(dev, mods, t, kShapes[1], 1, 20480, 110);
  random_pf(dev, mods, t, kShapes[0], kPfSliding, 8180, 17, 104);
  random_pf(dev, mods, t, kShapes[0], kPfGlobal, 1000, 17, 105);
  random_pf(dev, mods, t, kShapes[0], kPfSplit, 4500, 17, 106);
  random_pf(dev, mods, t, kShapes[1], kPfSliding, 3000, 9, 107);
  random_pf(dev, mods, t, kShapes[1], kPfSplit, 4200, 9, 108);

  return finish(t, "muse_attn_exact_test");
}
