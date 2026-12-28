// Muse Glimmer 1.5's two-card kernels on ONE card, the host playing the other card:
//
//   muse_post_a_tp      (muse_prep_M{1,2,4,8,16}_W2048_R8192_TP) decode's and verify's crossing of o_proj / down: each
//                       card rounds its partial row to bf16, sends it as packed pairs through the mailbox
//                       (src/kernels/tp_mail.h: a word is the value's bits inverted, 0 is empty), and both hold
//                       bf16(bf16(card 0's) + bf16(card 1's)). Run as card 0 and as card 1: the host writes the
//                       peer's words into the kernel's own box before the launch and reads the kernel's words out of
//                       the peer's box after it. Held bit for bit: the row, the words sent, the box left empty, the
//                       call counters, a clean state; the sums of squares bit for bit where the order is free of
//                       them (grid rows, or at most two values a work-group), else within the bound below.
//   muse_post_add_q_tp  (muse_prep_M4096_W2048_R8192_TP and muse_prep_M4096_I8_TP) the prompt pass's post norm,
//                       residual add, next norm and int8 activation over the two cards' bf16 partials, against the
//                       recipe (tools/oracle/muse_ref.py: norm, quant_act_int8) at chunks of 1 to 4,096 rows.
//   muse_post_row_tp, muse_post_row  the three launches muse_post_a(_tp), muse_post_h and muse_post_norm_q as one, where
//                       the build holds them: every word those three leave, on two cards and on one.
//   tp_argmax_stage1/2  (tp.cl at Muse's defines: muse_tp_argmax_B0 / _B101024 and the 16-row pair) a card's half of
//                       the vocabulary: the largest value, ties to the lower id, NaN never, the id offset by the
//                       half's first id, the value's bits beside it.
//
// Inputs that reach the edges: all-zero rows; a pair whose odd column is +0 or -0 beside a non-zero even column (its
// 32-bit word has a zero exponent field: a denormal when read as a float); pairs of NaN; the largest and the smallest
// normal bf16; sums that round to even; rows that cancel between the cards; rows far below each norm's eps.
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <limits>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "muse_kref.h"

namespace {
using namespace muse_kref;

constexpr uint32_t H = kHidden, G = H / 256, kRows = 16;
constexpr uint32_t kSlotWords = kRows * (H / 2);        // a slot of the box: 16 rows of packed pairs
constexpr uint32_t kBoxWords = 2 * kRows * H;           // the engine's allocation (runtime::muse::MuseEngine)
constexpr uint32_t kTimeout = 1;                        // runtime/tp_protocol.h's state words
enum : uint32_t { kStatus = 0, kChunk = 4, kFailed = 5, kStateWords = 8 };

// The mailbox word of a pair of bf16 values (tp_mail.h): the pair's bits inverted; the one pair whose inverse is 0
// goes as two canonical NaNs.
uint32_t mail_word(uint16_t even, uint16_t odd) {
  uint32_t p = uint32_t(even) | (uint32_t(odd) << 16);
  if (p == ~0u) p = 0x7FC07FC0u;
  return ~p;
}
bool is_nan16(uint16_t b) { return (b & 0x7F80) == 0x7F80 && (b & 0x7F) != 0; }
float nan_with(uint16_t top) {   // an fp32 NaN whose upper half is `top`
  const uint32_t u = uint32_t(top) << 16;
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}

// One pair of an edge row: the card's own two values and the peer's.
struct Edge {
  uint16_t own[2], peer[2];
  bool nan;
};
const Edge kEdges[] = {
    {{0x3FC0, 0x0000}, {0x0000, 0x0000}, false},   // 1.5 beside +0: the word's exponent field is 0
    {{0x3FC0, 0x8000}, {0x0000, 0x0000}, false},   // 1.5 beside -0
    {{0x8000, 0x4020}, {0x0000, 0x0000}, false},   // -0 beside 2.5
    {{0x0000, 0x0000}, {0x3FC0, 0x0000}, false},   // the same from the peer
    {{0x0000, 0x0000}, {0x3FC0, 0x8000}, false},
    {{0x4040, 0x0000}, {0xC040, 0x0000}, false},   // 3 and -3 cancel
    {{0x7F7F, 0xFF7F}, {0x0000, 0x0000}, false},   // the largest bf16, both signs
    {{0x0000, 0x0000}, {0x7F7F, 0xFF7F}, false},
    {{0x0080, 0x8080}, {0x0000, 0x0000}, false},   // the smallest normal bf16
    {{0x0000, 0x0000}, {0x0080, 0x8080}, false},
    {{0x3F80, 0x3F80}, {0x3B80, 0x3BC0}, false},   // 1 + 2^-8 ties to even (1), 1 + 1.5 * 2^-8 rounds up
    {{0xFFFF, 0xFFFF}, {0x3F80, 0x3F80}, true},    // a NaN pair of the card's own
    {{0x3F80, 0x3F80}, {0x7FC0, 0x7FC0}, true},    // the peer's NaN pair as it arrives
};
constexpr uint32_t kNEdges = sizeof(kEdges) / sizeof(kEdges[0]);
static_assert(kNEdges <= G, "an edge a work-group");
// edge i sits in work-group i, at a pair of its own
uint32_t edge_col(uint32_t i) { return 256 * i + 2 * ((37 * i + 5) % 128); }

struct Rows {
  uint32_t M = 0;
  std::vector<float> part;            // the card's fp32 partial [M][H]
  std::vector<uint16_t> peer;         // the peer's bf16 row [M][H]
  std::vector<uint8_t> nan;           // [M][H]: the sum is a NaN (its bits are not fixed)
};
// Row kinds by (m + call): edges, a grid row, a random row, zeros.
Rows make_rows(uint32_t M, uint32_t call, std::mt19937& rng) {
  Rows r;
  r.M = M;
  r.part.assign(size_t(M) * H, 0.0f);
  r.peer.assign(size_t(M) * H, 0);
  r.nan.assign(size_t(M) * H, 0);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  std::uniform_int_distribution<int> kd(-100, 100);
  for (uint32_t m = 0; m < M; ++m) {
    float* p = &r.part[size_t(m) * H];
    uint16_t* q = &r.peer[size_t(m) * H];
    switch ((m + call - 1) % 4) {
      case 0:
        for (uint32_t i = 0; i < kNEdges; ++i) {
          const uint32_t k = edge_col(i);
          for (uint32_t e = 0; e < 2; ++e) {
            p[k + e] = is_nan16(kEdges[i].own[e]) ? nan_with(kEdges[i].own[e]) : bf16_to_f32(kEdges[i].own[e]);
            q[k + e] = kEdges[i].peer[e];
            r.nan[size_t(m) * H + k + e] = kEdges[i].nan;
          }
        }
        break;
      case 1: {   // both cards on one grid: every sum of squares is free of its order
        const int e = -6 + 3 * int(m % 5);
        for (uint32_t k = 0; k < H; ++k) {
          p[k] = std::ldexp(float(kd(rng)), e);
          q[k] = f32_to_bf16(std::ldexp(float(kd(rng)), e));
        }
        break;
      }
      case 2:
        for (uint32_t k = 0; k < H; ++k) {
          p[k] = nd(rng);
          q[k] = f32_to_bf16(nd(rng));
        }
        break;
      default:   // zeros of both signs
        for (uint32_t k = 0; k < H; k += 3) p[k] = -0.0f;
        break;
    }
  }
  return r;
}

// muse_post_a_tp as card `rank` at M rows: two calls, the second into the other slot.
void post_a_tp(Dev& dev, Tally& t, uint32_t M, uint32_t rank) {
  const std::string bin = "muse_prep_M" + std::to_string(M) + "_W2048_R8192_TP";
  const std::string tag = "post_a_tp M " + std::to_string(M) + " card " + std::to_string(rank);
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Kernel k = mod.kernel("muse_post_a_tp");
  k.group_size(128);
  void* d_part = dev.alloc(size_t(M) * H * 4);
  void* d_land = dev.filled(size_t(kBoxWords) * 4);
  void* d_peer = dev.filled(size_t(kBoxWords) * 4);
  void* d_ctr = dev.filled(size_t(G) * kRows * 4);
  void* d_state = dev.filled(kStateWords * 4);
  void* d_a = dev.alloc(size_t(M + 1) * H * 2);
  void* d_ss = dev.alloc(size_t(M + 1) * G * 4);
  std::mt19937 rng(1000 * M + rank);
  std::vector<uint32_t> sent_before(kBoxWords, 0);
  for (uint32_t call = 1; call <= 2; ++call) {
    const std::string what = tag + " call " + std::to_string(call);
    const Rows r = make_rows(M, call, rng);
    const uint32_t slot = call & 1u;
    // the peer's words, as its kernel sends them
    std::vector<uint32_t> land(kBoxWords, 0);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t w = 0; w < H / 2; ++w)
        land[size_t(slot) * kSlotWords + size_t(m) * (H / 2) + w] =
            mail_word(r.peer[size_t(m) * H + 2 * w], r.peer[size_t(m) * H + 2 * w + 1]);
    dev.put(d_part, r.part);
    dev.put(d_land, land);
    dev.put(d_a, std::vector<uint8_t>(size_t(M + 1) * H * 2, 0xA5));
    dev.put(d_ss, std::vector<uint8_t>(size_t(M + 1) * G * 4, 0xA5));
    k.arg_ptr(0, d_part);
    k.arg(1, uint32_t(1));
    k.arg_ptr(2, d_peer);
    k.arg_ptr(3, d_land);
    k.arg_ptr(4, d_ctr);
    k.arg_ptr(5, d_state);
    k.arg(6, uint32_t(1) << 10);
    k.arg(7, rank);
    k.arg_ptr(8, d_a);
    k.arg_ptr(9, d_ss);
    dev.run(k, G, M);

    // the host's side: each card rounds its own row, then card 0's value first
    std::vector<uint16_t> own(size_t(M) * H), want(size_t(M) * H);
    for (size_t i = 0; i < want.size(); ++i) {
      own[i] = f32_to_bf16(r.part[i]);
      const float a = bf16_to_f32(own[i]), b = bf16_to_f32(r.peer[i]);
      want[i] = f32_to_bf16(rank == 0 ? a + b : b + a);
    }
    std::vector<uint16_t> got = dev.down<uint16_t>(d_a, size_t(M) * H);
    size_t nan_bad = 0;
    for (size_t i = 0; i < want.size(); ++i)
      if (r.nan[i]) {
        nan_bad += !is_nan16(got[i]);
        got[i] = want[i] = 0;
      }
    t.fail(what + ": a NaN from either card stays a NaN", nan_bad, 4);
    // the sum starts from +0, so two -0 give +0: a zero's sign carries no value
    zeros_equal(t, got, want, what + ": the row");
    untouched(t, dev.down<uint8_t>(d_a, size_t(M + 1) * H * 2), size_t(M) * H * 2, size_t(H) * 2, 0xA5,
              what + ": the row");

    // each work-group's sum of the row's squares
    const std::vector<float> ss = dev.down<float>(d_ss, size_t(M) * G);
    size_t ss_bad = 0, ss_exact = 0;
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t g = 0; g < G; ++g) {
        const size_t at = size_t(m) * H + size_t(g) * 256;
        std::vector<float> v = widen(&want[at], 256);
        std::vector<float> sq;
        bool nan = false;
        for (uint32_t i = 0; i < 256; ++i) {
          nan = nan || r.nan[at + i];
          if (v[i] != 0.0f) sq.push_back(v[i] * v[i]);
        }
        const float gv = ss[size_t(m) * G + g];
        bool ok;
        if (nan) {
          ok = std::isnan(gv);
        } else if (sq.size() <= 2) {   // one add of two squares has no order
          const float w = sq.empty() ? 0.0f : sq.size() == 1 ? sq[0] : sq[0] + sq[1];
          ok = std::memcmp(&gv, &w, 4) == 0;
          ++ss_exact;
        } else {
          const Sum s = sum_sq(v);
          if (s.exact) {
            const float w = s.f();
            ok = std::memcmp(&gv, &w, 4) == 0;
            ++ss_exact;
          } else {
            // 256 non-negative terms in any order: each of the 255 adds rounds by at most 2^-24 of a partial sum,
            // and no partial sum is above the total
            ok = std::fabs(double(gv) - s.v) <= 255 * 0x1p-24 * s.v;
          }
        }
        if (!ok && ss_bad++ < 4)
          std::fprintf(stderr, "%s: sum of squares, row %u group %u: card %.9g\n", what.c_str(), m, g, double(gv));
      }
    t.fail(what + ": sums of squares", ss_bad, size_t(M) * G);
    untouched(t, dev.down<uint8_t>(d_ss, size_t(M + 1) * G * 4), size_t(M) * G * 4, size_t(G) * 4, 0xA5,
              what + ": sums of squares");

    // what went to the peer: the card's own pairs in this call's slot, nothing else
    std::vector<uint32_t> sent = dev.down<uint32_t>(d_peer, kBoxWords), sent_want = sent_before;
    size_t sent_nan_bad = 0;
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t w = 0; w < H / 2; ++w) {
        const size_t at = size_t(slot) * kSlotWords + size_t(m) * (H / 2) + w, i = size_t(m) * H + 2 * w;
        sent_want[at] = mail_word(own[i], own[i + 1]);
        if (r.nan[i] && is_nan16(own[i])) {   // the card's own NaN pair: any two NaN words, never the empty word
          const uint32_t p = ~sent[at];
          sent_nan_bad += sent[at] == 0 || !is_nan16(uint16_t(p)) || !is_nan16(uint16_t(p >> 16));
          sent[at] = sent_want[at];
        }
      }
    t.fail(what + ": a NaN pair crosses as two NaNs", sent_nan_bad, 1);
    same(t, sent, sent_want, what + ": the words sent to the peer");
    sent_before = sent_want;
    same(t, dev.down<uint32_t>(d_land, kBoxWords), std::vector<uint32_t>(kBoxWords, 0), what + ": the box left empty");
    same(t, dev.down<uint32_t>(d_state, kStateWords), std::vector<uint32_t>(kStateWords, 0), what + ": the state");
    same(t, dev.down<uint32_t>(d_ctr, G * kRows), std::vector<uint32_t>(G * kRows, call), what + ": the call counters");
    std::printf("%s: %zu of %u sums of squares held bit for bit\n", what.c_str(), ss_exact, M * G);
  }
  dev.release();
}

// A peer that never sends: the wait is bounded, the failure is recorded once and the row is the card's own.
void post_a_tp_timeout(Dev& dev, Tally& t) {
  l0::Module mod(dev.ctx, kernels::path("muse_prep_M1_W2048_R8192_TP"));
  l0::Kernel k = mod.kernel("muse_post_a_tp");
  k.group_size(128);
  std::mt19937 rng(77);
  std::normal_distribution<float> nd(0.0f, 2.0f);
  std::vector<float> part(H);
  for (auto& v : part) v = nd(rng);
  void* d_land = dev.filled(size_t(kBoxWords) * 4);
  void* d_peer = dev.filled(size_t(kBoxWords) * 4);
  void* d_ctr = dev.filled(size_t(G) * kRows * 4);
  void* d_state = dev.filled(kStateWords * 4);
  void* d_a = dev.filled(size_t(H) * 2);
  void* d_ss = dev.filled(size_t(G) * 4);
  k.arg_ptr(0, dev.up(part));
  k.arg(1, uint32_t(1));
  k.arg_ptr(2, d_peer);
  k.arg_ptr(3, d_land);
  k.arg_ptr(4, d_ctr);
  k.arg_ptr(5, d_state);
  k.arg(6, uint32_t(8));
  k.arg(7, uint32_t(0));
  k.arg_ptr(8, d_a);
  k.arg_ptr(9, d_ss);
  dev.run(k, G, 1);
  const std::vector<uint32_t> st = dev.down<uint32_t>(d_state, kStateWords);
  t.fail("post_a_tp without a peer: status is the timeout", st[kStatus] != kTimeout, 1);
  t.fail("post_a_tp without a peer: failed chunks counted, the first one named",
         size_t(st[kFailed] == 0) + size_t(st[kChunk] >= G * kRows), 2);
  zeros_equal(t, dev.down<uint16_t>(d_a, H), narrow(part), "post_a_tp without a peer: the card's own row");
  dev.release();
}

// The post-add as one launch against its three, as card `rank` of two or on one card: random rows of several scales, a
// row of few magnitudes (many equal products h * next with other factors), a zero row, three calls in a row. A fourth
// call has pairs of the NaN whose bits are all ones on both cards and one in h, a fifth a word of the peer's that
// never comes.
void post_row(Dev& dev, Tally& t, uint32_t M, bool tp, uint32_t rank) {
  const std::string sfx = tp ? "_TP" : "", ms = std::to_string(M), bin = "muse_post_row_M" + ms + sfx;
  if (!std::filesystem::exists(kernels::path(bin))) return;
  const std::string tag = bin + " card " + std::to_string(rank);
  l0::Module mod(dev.ctx, kernels::path(bin)), old(dev.ctx, kernels::path("muse_prep_M" + ms + "_W2048_R8192" + sfx));
  l0::Kernel kr = mod.kernel(tp ? "muse_post_row_tp" : "muse_post_row");
  l0::Kernel ka = old.kernel(tp ? "muse_post_a_tp" : "muse_post_a"), kh = old.kernel("muse_post_h"),
             kn = old.kernel("muse_post_norm_q");
  std::mt19937 rng(31 * M + rank);
  std::normal_distribution<float> nd(0.0f, 1.0f);
  const float few[] = {0.5f, 1.0f, 2.0f, -0.5f, -1.0f, -2.0f};
  std::uniform_int_distribution<int> pick(0, 5);
  std::vector<float> post(H), next(H);
  for (uint32_t k = 0; k < H; ++k) {
    post[k] = 1.0f + 0.3f * nd(rng);
    next[k] = k % 2 ? 1.0f + 0.3f * nd(rng) : few[pick(rng)];
  }
  void *d_part = dev.alloc(size_t(M) * H * 4), *d_post = dev.up(post), *d_next = dev.up(next);
  struct Side {
    void *land, *peer, *ctr, *state, *h, *xq;
  };
  std::array<Side, 2> side;
  for (Side& s : side)
    s = {dev.filled(size_t(kBoxWords) * 4), dev.filled(size_t(kBoxWords) * 4), dev.filled(size_t(G) * kRows * 4),
         dev.filled(kStateWords * 4),       dev.alloc(size_t(M + 1) * H * 2),  dev.alloc(size_t(M + 1) * H * 2)};
  void *d_a = dev.alloc(size_t(M) * H * 2), *d_ssa = dev.alloc(size_t(M) * G * 4), *d_ssh = dev.alloc(size_t(M) * G * 4),
       *d_mh = dev.alloc(size_t(M) * G * 4), *d_mn = dev.alloc(size_t(M) * G * 4);
  const uint32_t calls = tp ? 5 : 4;
  for (uint32_t call = 1; call <= calls; ++call) {
    std::vector<float> part(size_t(M) * H);
    std::vector<uint16_t> peer(size_t(M) * H), h(size_t(M + 1) * H, 0xA5A5);
    for (uint32_t m = 0; m < M; ++m) {
      const uint32_t kind = (m + call) % 5;
      const float scale = std::ldexp(1.0f, -12 + 6 * int((m + call) % 4));
      for (uint32_t k = 0; k < H; ++k) {
        const size_t i = size_t(m) * H + k;
        part[i] = kind == 0 ? 0.0f : kind == 1 ? few[pick(rng)] : scale * nd(rng);
        peer[i] = kind == 0 ? 0 : f32_to_bf16(kind == 1 ? few[pick(rng)] : scale * nd(rng));
        h[i] = f32_to_bf16(kind == 1 ? few[pick(rng)] : 4.0f * nd(rng));
      }
    }
    if (call == 4) {
      const size_t last = size_t(M - 1) * H;
      for (const size_t i : {last + 6, last + 7}) part[i] = std::bit_cast<float>(0xFFFF0000u);
      for (const size_t i : {last + 700, last + 701}) peer[i] = 0xFFFF;
      h[300] = 0x7FC0;
    }
    std::vector<uint32_t> land(kBoxWords, 0);
    for (uint32_t m = 0; m < M; ++m)
      for (uint32_t w = 0; w < H / 2; ++w)
        land[size_t(call & 1u) * kSlotWords + size_t(m) * (H / 2) + w] =
            mail_word(peer[size_t(m) * H + 2 * w], peer[size_t(m) * H + 2 * w + 1]);
    if (call == 5) land[size_t(call & 1u) * kSlotWords + 3 * 128 + 77] = 0;   // row 0, chunk 3
    dev.put(d_part, part);
    for (const Side& s : side) {
      dev.put(s.land, land);
      dev.put(s.h, h);
      dev.put(s.xq, std::vector<uint8_t>(size_t(M + 1) * H * 2, 0xA5));
    }
    const auto mail = [&](l0::Kernel& k, uint32_t a, const Side& s) {
      k.arg_ptr(a++, s.peer);
      k.arg_ptr(a++, s.land);
      k.arg_ptr(a++, s.ctr);
      k.arg_ptr(a++, s.state);
      k.arg(a++, uint32_t(1) << 10);
      k.arg(a++, rank);
      return a;
    };
    ka.group_size(tp ? 128 : 256);
    ka.arg_ptr(0, d_part);
    ka.arg(1, uint32_t(1));
    uint32_t a = tp ? mail(ka, 2, side[0]) : 2;
    ka.arg_ptr(a++, d_a);
    ka.arg_ptr(a++, d_ssa);
    dev.run(ka, G, M);
    kh.group_size(256);
    a = 0;
    for (void* p : {d_a, d_ssa}) kh.arg_ptr(a++, p);
    kh.arg(a++, G);
    for (void* p : {d_post, side[0].h, d_next, d_ssh, d_mh, d_mn}) kh.arg_ptr(a++, p);
    dev.run(kh, G, M);
    kn.group_size(256);
    a = 0;
    for (void* p : {side[0].h, d_next, d_ssh, d_mh, d_mn}) kn.arg_ptr(a++, p);
    kn.arg(a++, G);
    kn.arg_ptr(a++, side[0].xq);
    dev.run(kn, G, M);

    kr.group_size(832);
    kr.arg_ptr(0, d_part);
    a = tp ? mail(kr, 1, side[1]) : 1;
    for (void* p : {d_post, side[1].h, d_next, side[1].xq}) kr.arg_ptr(a++, p);
    dev.run(kr, 1, M);

    const std::string what = tag + " call " + std::to_string(call);
    const auto equal = [&](void* Side::*p, size_t words, const char* name) {
      same(t, dev.down<uint32_t>(side[1].*p, words), dev.down<uint32_t>(side[0].*p, words), what + name);
    };
    equal(&Side::h, size_t(M + 1) * H / 2, ": h");
    equal(&Side::xq, size_t(M + 1) * H / 2, ": the next activation");
    equal(&Side::peer, kBoxWords, ": the words sent");
    equal(&Side::land, kBoxWords, ": the box left empty");
    equal(&Side::ctr, size_t(G) * kRows, ": the call counters");
    equal(&Side::state, kStateWords, ": the state");
    if (call == 5)
      t.fail(what + ": the missing word is a timeout", dev.down<uint32_t>(side[1].state, kStateWords)[kStatus] != kTimeout, 1);
  }
  dev.release();
}

// --- the prompt pass's post-add over two cards' partials -----------------------------------------------------------

struct PostRows {
  uint32_t C = 0;
  std::vector<uint16_t> p0, p1, h;     // [C][H]
};
// Row kinds by row: both partials and h on grids; partials that cancel; zeros; partials far below the post norm's
// eps with h near the next norm's.
PostRows post_rows(uint32_t C, std::mt19937& rng) {
  PostRows r;
  r.C = C;
  r.p0.assign(size_t(C) * H, 0);
  r.p1.assign(size_t(C) * H, 0);
  r.h.assign(size_t(C) * H, 0);
  const int km = grid_kmax(H);            // 50
  std::normal_distribution<float> nd(0.0f, 2.0f);
  for (uint32_t m = 0; m < C; ++m) {
    const size_t at = size_t(m) * H;
    auto set = [&](std::vector<uint16_t>& dst, const std::vector<uint16_t>& v) {
      std::copy(v.begin(), v.end(), dst.begin() + at);
    };
    switch (m % 4) {
      case 0:
        set(r.p0, grid_row(rng, H, -3, km / 2));
        set(r.p1, grid_row(rng, H, -3, km / 2));
        set(r.h, grid_row(rng, H, -4 + int(m / 4 % 4), km));
        break;
      case 1:
        for (uint32_t k = 0; k < H; ++k) {
          r.p0[at + k] = f32_to_bf16(nd(rng));
          r.p1[at + k] = r.p0[at + k] ^ 0x8000;
        }
        set(r.h, grid_row(rng, H, -8 - int(m / 4 % 6), km));   // mean square near the next norm's eps
        break;
      case 2:
        break;
      default:
        set(r.p1, grid_row(rng, H, -40, km));
        set(r.h, grid_row(rng, H, -13, km));
        break;
    }
  }
  return r;
}
struct PostWant {
  std::vector<uint16_t> h;      // the residual after the add
  std::vector<float> y;         // the next norm's output, bf16 values
  bool exact_h = true;          // free of the first sum's order
  bool exact_y = true;          // and of the second's
};
// The recipe on one row: a = bf16(p0 + p1), h += post_norm(a) (eps 1e-8), y = next_norm(h) (eps 1e-5).
PostWant post_row(const uint16_t* p0, const uint16_t* p1, const uint16_t* h, const float* post, const float* next) {
  PostWant w;
  std::vector<float> a(H);
  for (uint32_t k = 0; k < H; ++k) a[k] = rf(bf16_to_f32(p0[k]) + bf16_to_f32(p1[k]));
  const std::vector<float> an = norm_gain(a, post, kPostEps, &w.exact_h);
  std::vector<float> hn(H);
  for (uint32_t k = 0; k < H; ++k) hn[k] = rf(bf16_to_f32(h[k]) + an[k]);
  w.h = narrow(hn);
  w.exact_y = w.exact_h;
  w.y = norm_gain(hn, next, kRmsEps, &w.exact_y);
  return w;
}
std::vector<float> gains(std::mt19937& rng, bool zero) {
  std::normal_distribution<float> nd(0.0f, 0.2f);
  std::vector<float> g(H);
  for (auto& v : g) v = zero ? 0.0f : centred_gain(nd(rng));
  return g;
}

// Where the second sum of squares depends on its order (h after the add is off the grid), the next norm's factor
// can differ by the sum's rounding: under 6,656 adds of 2^-24 each, 2^-11 of the sum at the very most, half of that in
// the factor - less than half a bf16 step (2^-8), so a value of y moves by at most one bf16 step (2^-7 of itself), the
// row's largest value and so the scale s by 2^-7 + 2^-10, and a stored c * s by under |y' - y| + s / 2 + s' / 2:
// 127 s * 2^-7 + s < 2.1 s. In codes: at most 2 apart.
constexpr float kLooseSteps = 2.1f;

void post_add_q_tp(Dev& dev, Tally& t, bool i8, uint32_t C, bool zero_post) {
  const char* bin = i8 ? "muse_prep_M4096_I8_TP" : "muse_prep_M4096_W2048_R8192_TP";
  const std::string what = std::string("post_add_q_tp ") + (i8 ? "l0-int8" : "l0") + ", " + std::to_string(C) +
                           " rows" + (zero_post ? ", post gain 0" : "");
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Kernel k = mod.kernel("muse_post_add_q_tp");
  k.group_size(512);
  std::mt19937 rng(31 * C + (i8 ? 7 : 0) + (zero_post ? 1 : 0));
  const PostRows r = post_rows(C, rng);
  const std::vector<float> post = gains(rng, zero_post), next = gains(rng, false);
  const uint32_t Mp = (C + 127) / 128 * 128;
  // one more row of h and of the outputs than the chunk has: the kernel leaves it alone
  std::vector<uint16_t> h_in = r.h;
  h_in.resize(size_t(C + 1) * H, 0xA5A5);
  void* d_h = dev.up(h_in);
  void* d_xq = dev.filled(size_t(i8 ? Mp + 1 : C + 1) * H * (i8 ? 1 : 2), 0xA5);
  void* d_xs = dev.filled(size_t(Mp + 1) * 4, 0xA5);
  void* d_xsum = dev.filled(size_t(G) * Mp * 4, 0xA5);
  k.arg_ptr(0, dev.up(r.p0));
  k.arg_ptr(1, dev.up(r.p1));
  k.arg_ptr(2, dev.up(post));
  k.arg_ptr(3, d_h);
  k.arg_ptr(4, dev.up(next));
  k.arg_ptr(5, d_xq);
  if (i8) {
    k.arg_ptr(6, d_xs);
    k.arg_ptr(7, d_xsum);
    k.arg(8, Mp);
  }
  dev.run(k, 1, C);

  const std::vector<uint16_t> gh = dev.down<uint16_t>(d_h, size_t(C + 1) * H);
  std::vector<uint16_t> gq16;
  std::vector<int8_t> gq8;
  std::vector<float> gs, gsum;
  if (i8) {
    gq8 = dev.down<int8_t>(d_xq, size_t(Mp + 1) * H);
    gs = dev.down<float>(d_xs, Mp + 1);
    gsum = dev.down<float>(d_xsum, size_t(G) * Mp);
  } else {
    gq16 = dev.down<uint16_t>(d_xq, size_t(C + 1) * H);
  }
  size_t h_bad = 0, h_rows = 0, q_bad = 0, q_rows = 0, loose_bad = 0, scale_bad = 0, sum_bad = 0;
  for (uint32_t m = 0; m < C; ++m) {
    const size_t at = size_t(m) * H;
    const PostWant w = post_row(&r.p0[at], &r.p1[at], &r.h[at], post.data(), next.data());
    // every row's first sum is over a grid, zeros or a row the norm's gain removes
    if (!w.exact_h) {
      std::fprintf(stderr, "%s: row %u's partials are off the grid (the test's inputs)\n", what.c_str(), m);
      ++h_bad;
      continue;
    }
    ++h_rows;
    for (uint32_t c = 0; c < H; ++c)
      if (gh[at + c] != w.h[c] && h_bad++ < 4)
        std::fprintf(stderr, "%s: h[%u][%u] card 0x%04X, host 0x%04X\n", what.c_str(), m, c, gh[at + c], w.h[c]);
    const std::vector<uint16_t> yb = narrow(w.y);
    const Act a = act(yb);
    const float s = a.scale();
    if (w.exact_y) {
      ++q_rows;
      if (i8) {
        scale_bad += std::memcmp(&gs[m], &s, 4) != 0;
        for (uint32_t c = 0; c < H; ++c) q_bad += gq8[at + c] != a.codes[c];
        for (uint32_t g = 0; g < G; ++g) {
          int sum = 0;
          for (uint32_t c = 0; c < 256; ++c) sum += a.codes[g * 256 + c];
          sum_bad += gsum[size_t(g) * Mp + m] != float(sum);
        }
      } else {
        const std::vector<uint16_t> v = act_values(yb);
        for (uint32_t c = 0; c < H; ++c)
          if (gq16[at + c] != v[c] && q_bad++ < 4)
            std::fprintf(stderr, "%s: xq[%u][%u] card 0x%04X, host 0x%04X\n", what.c_str(), m, c, gq16[at + c], v[c]);
      }
    } else if (i8) {
      loose_bad += std::fabs(gs[m] - s) > 0x1p-6f * s;
      for (uint32_t c = 0; c < H; ++c) loose_bad += std::abs(int(gq8[at + c]) - int(a.codes[c])) > 2;
      // the sums are the card's own codes'
      for (uint32_t g = 0; g < G; ++g) {
        int sum = 0;
        for (uint32_t c = 0; c < 256; ++c) sum += gq8[at + g * 256 + c];
        sum_bad += gsum[size_t(g) * Mp + m] != float(sum);
      }
    } else {
      const std::vector<uint16_t> v = act_values(yb);
      for (uint32_t c = 0; c < H; ++c)
        loose_bad += std::fabs(bf16_to_f32(gq16[at + c]) - bf16_to_f32(v[c])) > kLooseSteps * s;
    }
  }
  t.fail(what + ": h", h_bad, size_t(C) * H);
  t.fail(what + ": the activation, rows free of the sums' order", q_bad, q_rows * H);
  t.fail(what + ": the activation, other rows within " + std::to_string(kLooseSteps) + " steps", loose_bad,
         size_t(C - q_rows) * H);
  size_t out_bad = 0;
  for (uint32_t c = 0; c < H; ++c) out_bad += gh[size_t(C) * H + c] != 0xA5A5;
  if (i8) {
    t.fail(what + ": the rows' scales", scale_bad, C);
    t.fail(what + ": the groups' code sums", sum_bad, size_t(C) * G);
    for (size_t i = size_t(Mp) * H; i < size_t(Mp + 1) * H; ++i) out_bad += uint8_t(gq8[i]) != 0xA5;
    // rows C .. Mp - 1 are the GEMM's padding: whatever they hold, the kernel wrote none of them
    for (size_t i = size_t(C) * H; i < size_t(Mp) * H; ++i) out_bad += uint8_t(gq8[i]) != 0xA5;
  } else {
    for (uint32_t c = 0; c < H; ++c) out_bad += gq16[size_t(C) * H + c] != 0xA5A5;
  }
  t.fail(what + ": nothing written past the chunk", out_bad, H);
  std::printf("%s: %zu of %u rows held bit for bit through the activation, h on %zu\n", what.c_str(), q_rows, C,
              h_rows);
  dev.release();
}

// --- a card's half of the argmax ----------------------------------------------------------------------------------

void tp_argmax(Dev& dev, Tally& t, bool wide, uint32_t base, uint32_t n) {
  constexpr uint32_t V = kVocab / 2, GR = (V + 1023) / 1024, kNoIdx = 0x7FFFFFFFu;
  const uint32_t cur = wide ? 32 : 2, out = wide ? 48 : 10, outv = wide ? 128 : 20;
  const std::string bin = std::string(wide ? "muse_tp_argmax_W16_B" : "muse_tp_argmax_B") + std::to_string(base);
  const std::string what = bin + ", " + std::to_string(n) + " rows";
  l0::Module mod(dev.ctx, kernels::path(bin));
  std::mt19937 rng(base + 17 * n);
  std::uniform_real_distribution<float> ud(-20.0f, 20.0f);
  std::vector<float> lg(size_t(n) * V);
  for (auto& v : lg) v = ud(rng);
  const float inf = std::numeric_limits<float>::infinity(), nan = std::numeric_limits<float>::quiet_NaN();
  for (uint32_t m = 0; m < n; ++m) {
    float* row = &lg[size_t(m) * V];
    switch (m % 6) {
      case 0: row[rng() % V] = 30.0f; break;                                   // one largest value
      case 1: row[70000] = row[1500] = row[90001] = 31.0f; break;              // a tie across work-groups
      case 2: row[2048 + 300] = row[2048 + 300 + 256] = row[2048 + 44] = 32.0f; break;   // inside one, one lane too
      case 3:                                                                  // NaN never wins
        row[0] = row[1023] = row[1024] = row[V - 1] = nan;
        row[4097] = 33.0f;
        break;
      case 4: std::fill(row, row + V, -inf); break;                            // nothing but -inf: the lowest id
      default:                                                                 // the half's last id
        row[V - 1] = 34.0f;
        row[0] = 33.5f;
        break;
    }
  }
  std::vector<uint32_t> ctrl(256, 0);
  ctrl[0] = 1000;   // the position
  ctrl[1] = n;      // the rows
  void* d_ctrl = dev.up(ctrl);
  void* d_part = dev.filled(size_t(n) * GR * 8);
  l0::Kernel k1 = mod.kernel("tp_argmax_stage1"), k2 = mod.kernel("tp_argmax_stage2");
  k1.group_size(256);
  k1.arg_ptr(0, dev.up(lg));
  k1.arg_ptr(1, d_part);
  dev.run(k1, GR, n);
  k2.group_size(256);
  k2.arg_ptr(0, d_ctrl);
  k2.arg_ptr(1, d_part);
  dev.run(k2, 1, 1);
  std::vector<uint32_t> want = ctrl;
  for (uint32_t m = 0; m < n; ++m) {
    float bv = -inf;
    uint32_t bi = kNoIdx;
    for (uint32_t i = 0; i < V; ++i) {
      const float v = lg[size_t(m) * V + i];
      if (v > bv || (v == bv && i < bi)) {
        bv = v;
        bi = i;
      }
    }
    want[out + m] = base + bi;
    std::memcpy(&want[outv + m], &bv, 4);
  }
  want[cur] = want[out + n - 1];
  want[0] = 1000 + n;
  same(t, dev.down<uint32_t>(d_ctrl, 256), want, what + ": the ids, the values and the control words");
  dev.release();
}

}  // namespace

int main() {
  Dev dev;
  Tally t;
  for (const uint32_t M : {1u, 2u, 4u, 8u, 16u})
    for (uint32_t rank = 0; rank < 2; ++rank) post_a_tp(dev, t, M, rank);
  post_a_tp_timeout(dev, t);
  for (const uint32_t M : {1u, 2u, 4u, 8u, 16u}) {
    post_row(dev, t, M, false, 0);
    for (uint32_t rank = 0; rank < 2; ++rank) post_row(dev, t, M, true, rank);
  }
  for (const bool i8 : {false, true}) {
    for (const uint32_t C : {1u, 15u, 16u, 17u, 63u, 64u, 65u, 320u, 321u, 4096u}) post_add_q_tp(dev, t, i8, C, false);
    for (const uint32_t C : {17u, 321u}) post_add_q_tp(dev, t, i8, C, true);
  }
  for (const uint32_t base : {0u, kVocab / 2}) {
    tp_argmax(dev, t, false, base, 1);
    tp_argmax(dev, t, false, base, 8);
    tp_argmax(dev, t, true, base, 9);
    tp_argmax(dev, t, true, base, 16);
  }
  return finish(t, "muse_tp_exact_test");
}
