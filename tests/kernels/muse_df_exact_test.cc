// Muse Glimmer 1.5's drafter (DFlash 2) kernels on one card, each against what it is defined to produce:
//
//   muse_df_embed         (muse_df_embed, muse_df_embed_TP) row 0 is the anchor's embedding row as the release stores
//                         it, bf16((q + offset) x scale) widened (common::Fq4Packed::bf16_at), rows 1..15 the mask row
//   muse_df_tap_copy      a residual row into its tap slot, nothing else written
//   muse_df_bf16_to_f32   every bf16 word widened
//   muse_df_mail_sum      two cards' o_proj / down rows: each rounds its own to bf16, sends it as packed pairs
//                         (src/kernels/tp_mail.h's words: the bits inverted, 0 empty) and both hold
//                         bf16(card 0's) + bf16(card 1's) in fp32. Run as card 0 and as card 1 with the host as the
//                         peer: the row, the words sent, the box left empty, the counters, a clean state
//   muse_df_topk_send     card 1's 15 x 16 (id, value) pairs as words in card 0's box
//   muse_df_topk_merge    card 0's pairs merged with them: the larger value first, an equal value to the lower id,
//                         padding (no id, -inf) last
//   df_topk_stage1/2      (muse_df_topk, muse_df_topk_B0, muse_df_topk_B101024) the 16 best of a row by the same
//                         order, NaN never, the id offset by the half's first id, padding not offset
//   df_select             (muse_df_select_M16) the selector walk over 15 draft rows: scores, picks (greedy: the lowest
//                         candidate among the largest, NaN never), the readback's rows 0..7 and 8..14, the drafts in
//                         the control block. Sampled picks are checked where the draw decides them.
//   df_norm               (muse_df_prep_M16, muse_df_prep_M16_TP) (x * rstd) * w in fp32 and its bf16 copy
//
// Every comparison is bit for bit. Where a kernel sums in an order of its own (df_norm's squares, df_select's rank),
// the inputs are on a grid (muse_kref.h), so the sum has one value in any order.
#include <algorithm>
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

constexpr uint32_t H = kHidden, G = H / 256, kRows = 16, kDraftRows = 15, kTopK = 16;
constexpr uint32_t kNoIdx = 0x7FFFFFFFu;
constexpr float kInf = std::numeric_limits<float>::infinity();
enum : uint32_t { kStateWords = 8 };

// tp_mail.h's word of a 32-bit value: its bits inverted; the one value whose inverse is 0 goes as two canonical NaNs.
uint32_t mail_u32(uint32_t v) { return v == ~0u ? ~0x7FC07FC0u : ~v; }
uint32_t mail_pair(uint16_t even, uint16_t odd) { return mail_u32(uint32_t(even) | (uint32_t(odd) << 16)); }
bool is_nan16(uint16_t b) { return (b & 0x7F80) == 0x7F80 && (b & 0x7F) != 0; }
uint32_t bits(float f) {
  uint32_t u;
  std::memcpy(&u, &f, 4);
  return u;
}
float from_bits(uint32_t u) {
  float f;
  std::memcpy(&f, &u, 4);
  return f;
}
// floats equal as values with every bit, +0 and -0 taken as one
size_t float_diffs(const std::vector<float>& got, const std::vector<float>& want, const std::string& what) {
  size_t n = 0;
  for (size_t i = 0; i < want.size(); ++i) {
    const bool eq = bits(got[i]) == bits(want[i]) || (got[i] == 0.0f && want[i] == 0.0f);
    if (!eq && n++ < 4)
      std::fprintf(stderr, "%s[%zu]: card %.9g, host %.9g\n", what.c_str(), i, double(got[i]), double(want[i]));
  }
  return n;
}

// --- muse_df_embed ------------------------------------------------------------------------------------------------

void df_embed(Dev& dev, Tally& t, const char* bin) {
  constexpr uint32_t kTokens = 64;   // the kernel has no vocabulary bound: a table of 64 rows, ids 0, 1 and the last
  std::mt19937 rng(11);
  std::vector<uint8_t> codes(size_t(kTokens) * H / 2);
  for (auto& c : codes) c = uint8_t(rng());
  std::vector<uint16_t> sc(size_t(kTokens) * G), of(sc.size());
  std::uniform_real_distribution<float> us(1e-3f, 2e-2f), uo(-15.0f, 0.0f);
  for (size_t i = 0; i < sc.size(); ++i) {
    sc[i] = f32_to_f16_rne(us(rng));
    of[i] = f32_to_f16_rne(uo(rng));
  }
  // every row's first groups: the smallest scale an fp16 holds (2^-24, a subnormal half), the largest, an offset
  // that makes a code exactly 0, offsets 0 and -15
  for (uint32_t r = 0; r < kTokens; ++r) {
    sc[size_t(r) * G + 0] = 0x0001;
    sc[size_t(r) * G + 1] = 0x7BFF;
    of[size_t(r) * G + 2] = f32_to_f16_rne(-8.0f);
    of[size_t(r) * G + 3] = f32_to_f16_rne(0.0f);
    of[size_t(r) * G + 4] = f32_to_f16_rne(-15.0f);
  }
  std::normal_distribution<float> nd(0.0f, 1.0f);
  std::vector<float> mask(H);
  for (auto& v : mask) v = nd(rng);
  mask[3] = -0.0f;
  const common::Fq4Packed emb{H, kTokens, codes.data(), sc.data(), of.data()};
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Kernel k = mod.kernel("muse_df_embed");
  k.group_size(256);
  void* d_ctrl = dev.filled(256 * 4);
  void* d_resid = dev.alloc(size_t(kRows + 1) * H * 4);
  k.arg_ptr(0, d_ctrl);
  k.arg_ptr(1, dev.up(codes));
  k.arg_ptr(2, dev.up(sc));
  k.arg_ptr(3, dev.up(of));
  k.arg_ptr(4, dev.up(mask));
  k.arg_ptr(5, d_resid);
  for (const uint32_t id : {0u, 1u, kTokens - 1}) {
    std::vector<uint32_t> ctrl(256, 0);
    ctrl[32] = id;   // the anchor: the wide control block's first id
    dev.put(d_ctrl, ctrl);
    dev.put(d_resid, std::vector<uint8_t>(size_t(kRows + 1) * H * 4, 0xA5));
    dev.run(k, 1, kRows);
    std::vector<float> want(size_t(kRows) * H);
    for (uint32_t c = 0; c < H; ++c) want[c] = bf16_to_f32(emb.bf16_at(id, c));
    for (uint32_t r = 1; r < kRows; ++r) std::copy(mask.begin(), mask.end(), want.begin() + size_t(r) * H);
    const std::string what = std::string(bin) + " muse_df_embed, id " + std::to_string(id);
    same(t, dev.down<float>(d_resid, size_t(kRows) * H), want, what);
    untouched(t, dev.down<uint8_t>(d_resid, size_t(kRows + 1) * H * 4), size_t(kRows) * H * 4, size_t(H) * 4, 0xA5,
              what);
  }
  dev.release();
}

// --- the two copies -----------------------------------------------------------------------------------------------

void df_copies(Dev& dev, Tally& t) {
  l0::Module mod(dev.ctx, kernels::path("muse_df_embed"));
  std::mt19937 rng(12);
  {
    l0::Kernel k = mod.kernel("muse_df_tap_copy");
    k.group_size(256);
    struct Case {
      uint32_t rows, tap, taps, row0;
    };
    for (const Case c : {Case{16, 0, 2, 0}, Case{3, 1, 2, 5}, Case{1, 2, 3, 0}}) {
      std::vector<uint16_t> src(size_t(c.rows) * H);
      for (auto& v : src) v = uint16_t(rng());
      const size_t dst_words = size_t(c.row0 + c.rows + 1) * c.taps * H;
      std::vector<uint16_t> want(dst_words, 0xA5A5);
      for (uint32_t r = 0; r < c.rows; ++r)
        std::copy(src.begin() + size_t(r) * H, src.begin() + size_t(r + 1) * H,
                  want.begin() + (size_t(c.row0 + r) * c.taps + c.tap) * H);
      void* d_dst = dev.filled(dst_words * 2, 0xA5);
      k.arg_ptr(0, dev.up(src));
      k.arg_ptr(1, d_dst);
      k.arg(2, c.tap);
      k.arg(3, c.taps);
      k.arg(4, c.row0);
      dev.run(k, (H + 255) / 256, c.rows);
      same(t, dev.down<uint16_t>(d_dst, dst_words), want,
           "muse_df_tap_copy, " + std::to_string(c.rows) + " rows into tap " + std::to_string(c.tap));
    }
  }
  {
    l0::Kernel k = mod.kernel("muse_df_bf16_to_f32");
    k.group_size(256);
    struct Case {
      uint32_t rows, N, n_off, ld;
    };
    // the first case holds every bf16 word once
    for (const Case c : {Case{1, 65536, 0, 65536}, Case{16, H, 0, H}, Case{5, 1024, 512, 8704}, Case{3, 300, 7, 320}}) {
      std::vector<uint16_t> src(size_t(c.rows) * c.ld);
      for (size_t i = 0; i < src.size(); ++i) src[i] = c.N == 65536 ? uint16_t(i) : uint16_t(rng());
      const size_t n = size_t(c.rows + 1) * c.N;
      std::vector<uint32_t> want(n, 0xA5A5A5A5u);
      for (uint32_t r = 0; r < c.rows; ++r)
        for (uint32_t i = 0; i < c.N; ++i)
          want[size_t(r) * c.N + i] = uint32_t(src[size_t(r) * c.ld + c.n_off + i]) << 16;
      void* d_dst = dev.filled(n * 4, 0xA5);
      k.arg_ptr(0, dev.up(src));
      k.arg_ptr(1, d_dst);
      k.arg(2, c.N);
      k.arg(3, c.n_off);
      k.arg(4, c.ld);
      dev.run(k, (c.N + 255) / 256, c.rows);
      // a NaN word widens to a NaN: its payload is not part of the result
      std::vector<uint32_t> got = dev.down<uint32_t>(d_dst, n);
      for (size_t i = 0; i < size_t(c.rows) * c.N; ++i)
        if (is_nan16(uint16_t(want[i] >> 16)) && std::isnan(from_bits(got[i]))) got[i] = want[i];
      same(t, got, want, "muse_df_bf16_to_f32, " + std::to_string(c.rows) + " rows of " + std::to_string(c.N));
    }
  }
  dev.release();
}

// --- muse_df_mail_sum ---------------------------------------------------------------------------------------------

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
    {{0x3F80, 0x3F80}, {0x3B80, 0x3BC0}, false},   // 1 + 2^-8 and 1 + 1.5 * 2^-8: fp32 holds both sums
    {{0xFFFF, 0xFFFF}, {0x3F80, 0x3F80}, true},    // a NaN pair of the card's own
    {{0x3F80, 0x3F80}, {0x7FC0, 0x7FC0}, true},    // the peer's NaN pair as it arrives
};
constexpr uint32_t kNEdges = sizeof(kEdges) / sizeof(kEdges[0]);
static_assert(kNEdges <= G, "an edge a work-group");

// `row`: the kernel that takes a row a work-group (skipped where the build does not hold it).
void df_mail_sum(Dev& dev, Tally& t, uint32_t rank, bool row = false) {
  const std::string bin = row ? "muse_df_sum_row_TP" : "muse_df_embed_TP", entry = row ? "muse_df_sum_row" : "muse_df_mail_sum";
  if (row && !std::filesystem::exists(kernels::path(bin))) return;
  constexpr uint32_t kSlotWords = kRows * (H / 2), kBoxWords = 2 * kSlotWords;   // runtime::muse::MuseDFlash's box
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Kernel k = mod.kernel(entry.c_str());
  k.group_size(row ? H / 8 : 128);
  void* d_part = dev.alloc(size_t(kRows) * H * 4);
  void* d_land = dev.filled(size_t(kBoxWords) * 4);
  void* d_peer = dev.filled(size_t(kBoxWords) * 4);
  void* d_ctr = dev.filled(size_t(G) * kRows * 4);
  void* d_state = dev.filled(kStateWords * 4);
  std::mt19937 rng(300 + rank);
  std::normal_distribution<float> nd(0.0f, 3.0f);
  std::uniform_int_distribution<int> kd(-100, 100);
  std::vector<uint32_t> sent_before(kBoxWords, 0);
  for (uint32_t call = 1; call <= 2; ++call) {
    const std::string what = entry + " card " + std::to_string(rank) + " call " + std::to_string(call);
    std::vector<float> part(size_t(kRows) * H, 0.0f);
    std::vector<uint16_t> peer(size_t(kRows) * H, 0);
    std::vector<uint8_t> nan(size_t(kRows) * H, 0);
    for (uint32_t m = 0; m < kRows; ++m) {
      float* p = &part[size_t(m) * H];
      uint16_t* q = &peer[size_t(m) * H];
      switch ((m + call) % 4) {
        case 0:
          for (uint32_t i = 0; i < kNEdges; ++i) {
            const uint32_t c = 256 * i + 2 * ((37 * i + 5) % 128);
            for (uint32_t e = 0; e < 2; ++e) {
              p[c + e] = is_nan16(kEdges[i].own[e]) ? from_bits(uint32_t(kEdges[i].own[e]) << 16)
                                                   : bf16_to_f32(kEdges[i].own[e]);
              q[c + e] = kEdges[i].peer[e];
              nan[size_t(m) * H + c + e] = kEdges[i].nan;
            }
          }
          break;
        case 1:
          for (uint32_t c = 0; c < H; ++c) {
            p[c] = std::ldexp(float(kd(rng)), -4);
            q[c] = f32_to_bf16(std::ldexp(float(kd(rng)), -4));
          }
          break;
        case 2:
          for (uint32_t c = 0; c < H; ++c) {
            p[c] = nd(rng);
            q[c] = f32_to_bf16(nd(rng));
          }
          break;
        default:   // zeros of both signs
          for (uint32_t c = 0; c < H; c += 3) p[c] = -0.0f;
          break;
      }
    }
    const uint32_t slot = call & 1u;
    std::vector<uint32_t> land(kBoxWords, 0);
    for (uint32_t m = 0; m < kRows; ++m)
      for (uint32_t w = 0; w < H / 2; ++w)
        land[size_t(slot) * kSlotWords + size_t(m) * (H / 2) + w] =
            mail_pair(peer[size_t(m) * H + 2 * w], peer[size_t(m) * H + 2 * w + 1]);
    dev.put(d_part, part);
    dev.put(d_land, land);
    k.arg_ptr(0, d_part);
    k.arg_ptr(1, d_peer);
    k.arg_ptr(2, d_land);
    k.arg_ptr(3, d_ctr);
    k.arg_ptr(4, d_state);
    k.arg(5, uint32_t(1) << 10);
    k.arg(6, rank);
    dev.run(k, row ? 1 : G, kRows);

    std::vector<uint16_t> own(part.size());
    std::vector<float> want(part.size());
    for (size_t i = 0; i < want.size(); ++i) {
      own[i] = f32_to_bf16(part[i]);
      const float a = bf16_to_f32(own[i]), b = bf16_to_f32(peer[i]);
      want[i] = rank == 0 ? a + b : b + a;
    }
    std::vector<float> got = dev.down<float>(d_part, part.size());
    size_t nan_bad = 0;
    for (size_t i = 0; i < want.size(); ++i)
      if (nan[i]) {
        nan_bad += !std::isnan(got[i]);
        got[i] = want[i] = 0.0f;
      }
    t.fail(what + ": a NaN from either card stays a NaN", nan_bad, 4);
    // the sum starts from +0, so two -0 give +0: a zero's sign carries no value
    t.fail(what + ": the rows", float_diffs(got, want, what), want.size());

    std::vector<uint32_t> sent = dev.down<uint32_t>(d_peer, kBoxWords), sent_want = sent_before;
    size_t sent_nan_bad = 0;
    for (uint32_t m = 0; m < kRows; ++m)
      for (uint32_t w = 0; w < H / 2; ++w) {
        const size_t at = size_t(slot) * kSlotWords + size_t(m) * (H / 2) + w, i = size_t(m) * H + 2 * w;
        sent_want[at] = mail_pair(own[i], own[i + 1]);
        if (nan[i] && is_nan16(own[i])) {   // the card's own NaN pair: any two NaN words, never the empty word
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
  }
  // a peer whose words never come: the state says so, a missing word counts as 0
  std::vector<float> part(size_t(kRows) * H);
  for (float& v : part) v = std::ldexp(float(kd(rng)), -4);
  dev.put(d_part, part);
  dev.run(k, row ? 1 : G, kRows);
  t.fail(entry + " without a peer: the status is a timeout", dev.down<uint32_t>(d_state, kStateWords)[0] != 1u, 1);
  t.fail(entry + " without a peer: the card's own rows",
         float_diffs(dev.down<float>(d_part, part.size()), part, entry + " without a peer"), part.size());
  dev.release();
}

// --- the candidates' order ----------------------------------------------------------------------------------------

struct Cand {
  float v;
  uint32_t id;
};
// df_topk.cl's order: a larger value wins, an equal value goes to the lower id.
bool better(const Cand& a, const Cand& b) { return a.v > b.v || (a.v == b.v && a.id < b.id); }

// Row j's 16 pairs of each card: sorted lists with ties inside and across the cards, short lists, empty ones.
void topk_lists(std::mt19937& rng, uint32_t j, uint32_t base, std::vector<Cand>& list) {
  std::uniform_int_distribution<int> vd(-40, 40);
  std::uniform_int_distribution<uint32_t> idd(0, kVocab / 2 - 1);
  const uint32_t n = j % 5 == 3 ? 5 : j % 5 == 4 ? (base ? 0u : 16u) : 16u;   // a short list; one card with none
  list.clear();
  while (list.size() < n) {
    // values on quarter steps so the two cards' lists share many; ids 0 and the half's last among them
    Cand c{0.25f * float(vd(rng)), base + (list.empty() ? 0u : list.size() == 1 ? kVocab / 2 - 1 : idd(rng))};
    if (j % 5 == 2 && list.size() < 3) c.v = -kInf;   // real candidates whose value is -inf
    bool dup = false;
    for (const Cand& o : list) dup = dup || o.id == c.id;
    if (!dup) list.push_back(c);
  }
  if (j == 0)
    for (Cand& c : list) c.v = 7.5f;   // every value equal on both cards: ids alone order them
  std::sort(list.begin(), list.end(), better);
  while (list.size() < kTopK) list.push_back({-kInf, kNoIdx});
}

void df_topk_cross(Dev& dev, Tally& t) {
  constexpr uint32_t kBox = 2 * kDraftRows * 32;   // two slots of 15 rows x (16 ids + 16 values)
  l0::Module mod(dev.ctx, kernels::path("muse_df_embed_TP"));
  l0::Kernel ks = mod.kernel("muse_df_topk_send"), km = mod.kernel("muse_df_topk_merge");
  ks.group_size(16);
  km.group_size(16);
  void* d_box0 = dev.filled(kBox * 4);          // card 0's box, as card 1 writes it
  void* d_ctr1 = dev.filled(kDraftRows * 4);
  void* d_box = dev.filled(kBox * 4);           // card 0's box, as card 0 reads it
  void* d_ctr0 = dev.filled(kDraftRows * 4);
  void* d_state = dev.filled(kStateWords * 4);
  void* d_c = dev.alloc(kDraftRows * kTopK * 4);
  void* d_u = dev.alloc(kDraftRows * kTopK * 4);
  std::mt19937 rng(21);
  std::vector<uint32_t> sent_want(kBox, 0);
  for (uint32_t call = 1; call <= 2; ++call) {
    const std::string what = "call " + std::to_string(call);
    std::vector<uint32_t> c0(kDraftRows * kTopK), c1(c0.size()), want_c(c0.size());
    std::vector<float> u0(c0.size()), u1(c0.size()), want_u(c0.size());
    for (uint32_t j = 0; j < kDraftRows; ++j) {
      std::vector<Cand> a, b;
      topk_lists(rng, j + 5 * (call - 1), 0, a);
      topk_lists(rng, j + 5 * (call - 1), kVocab / 2, b);
      std::vector<Cand> all;
      for (uint32_t i = 0; i < kTopK; ++i) {
        c0[j * kTopK + i] = a[i].id;
        u0[j * kTopK + i] = a[i].v;
        c1[j * kTopK + i] = b[i].id;
        u1[j * kTopK + i] = b[i].v;
        if (a[i].id != kNoIdx) all.push_back(a[i]);
        if (b[i].id != kNoIdx) all.push_back(b[i]);
      }
      std::sort(all.begin(), all.end(), better);
      while (all.size() < kTopK) all.push_back({-kInf, kNoIdx});
      for (uint32_t i = 0; i < kTopK; ++i) {
        want_c[j * kTopK + i] = all[i].id;
        want_u[j * kTopK + i] = all[i].v;
      }
    }
    const uint32_t slot = call & 1u;
    // card 1 sends
    ks.arg_ptr(0, dev.up(c1));
    ks.arg_ptr(1, dev.up(u1));
    ks.arg_ptr(2, d_box0);
    ks.arg_ptr(3, d_ctr1);
    dev.run(ks, kDraftRows);
    for (uint32_t j = 0; j < kDraftRows; ++j)
      for (uint32_t i = 0; i < kTopK; ++i) {
        const size_t at = size_t(slot) * kDraftRows * 32 + size_t(j) * 32 + i;
        sent_want[at] = mail_u32(c1[j * kTopK + i]);
        sent_want[at + 16] = mail_u32(bits(u1[j * kTopK + i]));
      }
    const std::vector<uint32_t> sent = dev.down<uint32_t>(d_box0, kBox);
    same(t, sent, sent_want, "muse_df_topk_send " + what + ": the words in card 0's box");
    same(t, dev.down<uint32_t>(d_ctr1, kDraftRows), std::vector<uint32_t>(kDraftRows, call),
         "muse_df_topk_send " + what + ": the call counters");
    // card 0 merges what arrived: this call's slot of the words the send kernel wrote
    std::vector<uint32_t> box(kBox, 0);
    std::copy(sent.begin() + size_t(slot) * kDraftRows * 32, sent.begin() + size_t(slot + 1) * kDraftRows * 32,
              box.begin() + size_t(slot) * kDraftRows * 32);
    dev.put(d_box, box);
    dev.put(d_c, c0);
    dev.put(d_u, u0);
    km.arg_ptr(0, d_c);
    km.arg_ptr(1, d_u);
    km.arg_ptr(2, d_box);
    km.arg_ptr(3, d_ctr0);
    km.arg_ptr(4, d_state);
    km.arg(5, uint32_t(1) << 10);
    dev.run(km, kDraftRows);
    same(t, dev.down<uint32_t>(d_c, c0.size()), want_c, "muse_df_topk_merge " + what + ": the ids");
    same(t, dev.down<float>(d_u, u0.size()), want_u, "muse_df_topk_merge " + what + ": the values");
    same(t, dev.down<uint32_t>(d_box, kBox), std::vector<uint32_t>(kBox, 0),
         "muse_df_topk_merge " + what + ": the box left empty");
    same(t, dev.down<uint32_t>(d_state, kStateWords), std::vector<uint32_t>(kStateWords, 0),
         "muse_df_topk_merge " + what + ": the state");
    same(t, dev.down<uint32_t>(d_ctr0, kDraftRows), std::vector<uint32_t>(kDraftRows, call),
         "muse_df_topk_merge " + what + ": the call counters");
  }
  dev.release();
}

// df_topk at Muse's builds: N rows of the head a draft row, the ids offset by `base`. With `first` (skipped where the
// build does not hold it) its df_candidate_select1 does the first stage: chunks of at least 16 candidates.
void df_topk(Dev& dev, Tally& t, const char* bin, uint32_t N, uint32_t base, const char* first = nullptr) {
  if (first && !std::filesystem::exists(kernels::path(first))) return;
  const uint32_t chunks = (N + 4095) / 4096, R = kDraftRows;
  std::mt19937 rng(N + base);
  std::uniform_real_distribution<float> ud(-10.0f, 10.0f);
  std::vector<float> lg(size_t(R) * N);
  for (auto& v : lg) v = ud(rng);
  const float nan = std::numeric_limits<float>::quiet_NaN();
  auto row = [&](uint32_t j) { return &lg[size_t(j) * N]; };
  row(0)[5] = row(0)[100000 % N] = row(0)[N - 300] = 50.0f;       // the top value three times, across chunks
  row(1)[N - 1] = 60.0f;                                          // the last id, in the last, shorter chunk
  row(1)[0] = 59.0f;
  row(2)[7] = row(2)[4096] = nan;                                 // NaN is never a candidate
  std::fill(row(3), row(3) + N, -kInf);                           // -inf everywhere but three places
  row(3)[9] = 1.0f;
  row(3)[19] = 2.0f;
  row(3)[N - 1] = 1.0f;
  for (uint32_t i = 0; i < N; i += 3) row(4)[i] = 9.5f;           // many equal values: the 16 lowest ids
  if (!first) {
    std::fill(row(5), row(5) + N, nan);                           // five candidates: the rest is padding
    for (const uint32_t i : {3u, 4100u, 50000u, N - 2, N - 4097}) row(5)[i] = float(i % 7);
    std::fill(row(6), row(6) + N, nan);                           // none
  }
  std::fill(row(7), row(7) + N, -kInf);                           // -inf only: ids 0..15
  for (uint32_t i = 0; i < 16; ++i) row(8)[4096 * 2 + 256 * i + 3] = 20.0f;   // sixteen equal in one lane of a chunk
  row(8)[4096 * 2 + 256 * 7 + 4] = 20.0f;
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Module mod1(dev.ctx, kernels::path(first ? first : bin));
  l0::Kernel k1 = mod1.kernel(first ? "df_candidate_select1" : "df_topk_stage1"), k2 = mod.kernel("df_topk_stage2");
  void* d_part = dev.filled(size_t(R) * chunks * kTopK * 8);
  void* d_c = dev.filled(R * kTopK * 4, 0xA5);
  void* d_u = dev.filled(R * kTopK * 4, 0xA5);
  k1.group_size(256);
  k1.arg_ptr(0, dev.up(lg));
  k1.arg_ptr(1, d_part);
  dev.run(k1, chunks, R);
  k2.group_size(256);
  k2.arg_ptr(0, d_part);
  k2.arg(1, 1.0f);   // the drafter's head: no multiplier, no cap
  k2.arg(2, 0.0f);
  k2.arg_ptr(3, d_c);
  k2.arg_ptr(4, d_u);
  dev.run(k2, R);
  std::vector<uint32_t> want_c(R * kTopK);
  std::vector<float> want_u(R * kTopK);
  for (uint32_t j = 0; j < R; ++j) {
    std::vector<Cand> c;
    for (uint32_t i = 0; i < N; ++i)
      if (!std::isnan(row(j)[i])) c.push_back({row(j)[i], i});
    const size_t keep = std::min<size_t>(c.size(), kTopK);
    std::partial_sort(c.begin(), c.begin() + keep, c.end(), better);
    c.resize(keep);
    while (c.size() < kTopK) c.push_back({-kInf, kNoIdx});
    for (uint32_t i = 0; i < kTopK; ++i) {
      want_c[j * kTopK + i] = c[i].id == kNoIdx ? kNoIdx : c[i].id + base;
      want_u[j * kTopK + i] = c[i].v;
    }
  }
  same(t, dev.down<uint32_t>(d_c, R * kTopK), want_c, std::string(first ? first : bin) + ": the ids");
  same(t, dev.down<float>(d_u, R * kTopK), want_u, std::string(first ? first : bin) + ": the values");
  dev.release();
}

// --- df_select at 16 rows -------------------------------------------------------------------------------------------

// The draw's uniform for (seed, position, id): MurmurHash3's 32-bit hash of the four words, the high and low halves
// of the hash as an fp32 in (0, 1) (df_select.cl's keying).
uint32_t rotl32(uint32_t v, int s) { return (v << s) | (v >> (32 - s)); }
float draw_uniform(uint32_t seed_lo, uint32_t seed_hi, uint32_t pos, uint32_t key) {
  uint32_t h = 0;
  for (uint32_t w : {seed_lo, seed_hi, pos, key}) {
    w *= 0xCC9E2D51u;
    w = rotl32(w, 15);
    w *= 0x1B873593u;
    h ^= w;
    h = rotl32(h, 13);
    h = h * 5u + 0xE6546B64u;
  }
  h ^= 16u;
  h ^= h >> 16;
  h *= 0x85EBCA6Bu;
  h ^= h >> 13;
  h *= 0xC2B2AE35u;
  h ^= h >> 16;
  return float(h >> 16) * 0x1p-16f + (float(h & 0xFFFFu) + 0.5f) * 0x1p-32f;
}

void df_select(Dev& dev, Tally& t) {
  constexpr uint32_t V = kVocab, RK = 256, kPool = 40, kPos = 3000, kAnchor = 101023;
  // the readback's words (runtime/dflash/dflash_control.h): rows 0..7, then rows 8..14 in its extension
  constexpr uint32_t kOutWords = 804 + 15 * 256 + 15;
  auto ids_at = [](uint32_t j) { return j < 8 ? 4 + j : 404 + (j - 8); };
  auto chosen_at = [](uint32_t j) { return j < 8 ? 12 + j : 412 + (j - 8); };
  auto cand_at = [](uint32_t j) { return j < 8 ? 20 + 16 * j : 420 + 16 * (j - 8); };
  auto unary_at = [](uint32_t j) { return j < 8 ? 148 + 16 * j : 548 + 16 * (j - 8); };
  auto scores_at = [](uint32_t j) { return j < 8 ? 276 + 16 * j : 676 + 16 * (j - 8); };
  std::mt19937 rng(41);
  // The codebooks hold rows only for a pool of ids (the first and last id, both sides of the halves' border, the
  // anchor): small integers over 32 in pred, small integers in succ and in the projection, so a score's 256 products
  // sum to the same fp32 in any order (at most 256 * 7 * 7 * 7 units of 1/32, far below 2^24).
  std::vector<uint32_t> pool = {0, 1, V - 1, V / 2 - 1, V / 2, kAnchor};
  while (pool.size() < kPool) {
    const uint32_t id = rng() % V;
    if (std::find(pool.begin(), pool.end(), id) == pool.end()) pool.push_back(id);
  }
  std::uniform_int_distribution<int> kd(-7, 7);
  std::vector<uint16_t> pred(size_t(V) * RK, 0), succ(size_t(V) * RK, 0);
  for (const uint32_t id : pool)
    for (uint32_t r = 0; r < RK; ++r) {
      pred[size_t(id) * RK + r] = f32_to_bf16(std::ldexp(float(kd(rng)), -5));
      succ[size_t(id) * RK + r] = f32_to_bf16(float(kd(rng)));
    }
  // two ids with one successor row: their scores tie when their head values do
  const uint32_t tie_a = pool[kPool - 1], tie_b = pool[kPool - 2];
  std::copy(succ.begin() + size_t(tie_a) * RK, succ.begin() + size_t(tie_a + 1) * RK,
            succ.begin() + size_t(tie_b) * RK);
  std::vector<float> hid(size_t(kRows) * RK);
  for (auto& v : hid) v = float(kd(rng));
  std::vector<uint32_t> cand(kDraftRows * kTopK);
  std::vector<float> unary(cand.size());
  std::uniform_int_distribution<int> ud(20, 60);
  for (uint32_t j = 0; j < kDraftRows; ++j) {
    std::vector<uint32_t> p(pool.begin(), pool.end() - 2);
    std::shuffle(p.begin(), p.end(), rng);
    for (uint32_t c = 0; c < kTopK; ++c) {
      cand[j * kTopK + c] = p[c];
      unary[j * kTopK + c] = 0.25f * float(ud(rng));
    }
  }
  // row 3: the two tied ids far above the rest, the later one first; row 5 and row 12: padding as the last candidate;
  // row 10: a NaN head value, which never wins; row 13: every score equal (the head values, no codebook rows)
  cand[3 * kTopK + 9] = tie_a;
  cand[3 * kTopK + 5] = tie_b;
  unary[3 * kTopK + 9] = unary[3 * kTopK + 5] = 4000.0f;
  for (const uint32_t j : {5u, 12u}) {
    cand[j * kTopK + 15] = kNoIdx;
    unary[j * kTopK + 15] = -kInf;
  }
  unary[10 * kTopK + 0] = std::numeric_limits<float>::quiet_NaN();
  for (uint32_t c = 0; c < kTopK; ++c) {
    cand[13 * kTopK + c] = V + 1 + c;   // past the codebooks: the correction is 0
    unary[13 * kTopK + c] = 3.0f;
  }
  // row 14 follows a pick that has no codebook row (row 13's): its predecessor term is 0 too

  l0::Module mod(dev.ctx, kernels::path("muse_df_select_M16"));
  l0::Kernel k = mod.kernel("df_select");
  k.group_size(256);
  void* d_ctrl = dev.filled(256 * 4);
  void* d_dctl = dev.filled(16 * 4);
  void* d_out = dev.filled(size_t(kOutWords) * 4);
  k.arg_ptr(0, d_ctrl);
  k.arg_ptr(1, d_dctl);
  k.arg_ptr(2, dev.up(cand));
  k.arg_ptr(3, dev.up(unary));
  k.arg_ptr(4, dev.up(hid));
  k.arg_ptr(5, dev.up(pred));
  k.arg_ptr(6, dev.up(succ));
  k.arg_ptr(7, d_out);

  // row j's scores after `prev`: head value + the rank's sum (0 when either id has no codebook row)
  auto scores = [&](uint32_t j, uint32_t prev, float* s) {
    for (uint32_t c = 0; c < kTopK; ++c) {
      const uint32_t id = cand[j * kTopK + c];
      double sum = 0;
      if (prev < V && id < V)
        for (uint32_t r = 0; r < RK; ++r)
          sum += double(bf16_to_f32(pred[size_t(prev) * RK + r])) * hid[size_t(j + 1) * RK + r] *
                 bf16_to_f32(succ[size_t(id) * RK + r]);
      s[c] = unary[j * kTopK + c] + float(sum);
    }
  };
  const uint32_t seed_lo = 0x9E3779B9u, seed_hi = 7;
  struct Run {
    uint32_t k_asked;
    float T;
  };
  for (const Run run : {Run{15, 0.0f}, Run{9, 0.0f}, Run{1, 0.0f}, Run{40, 0.0f}, Run{15, 0.7f}}) {
    const uint32_t K = std::min(run.k_asked, kDraftRows);   // the block has 15 draft rows
    const std::string what =
        "df_select at 16 rows, K " + std::to_string(run.k_asked) + ", T " + std::to_string(run.T);
    std::vector<uint32_t> ctrl(256, 0), dctl(16, 0);
    ctrl[0] = kPos;
    ctrl[32] = kAnchor;
    dctl[0] = run.k_asked;
    dctl[3] = bits(run.T);
    dctl[4] = seed_lo;
    dctl[5] = seed_hi;
    dev.put(d_ctrl, ctrl);
    dev.put(d_dctl, dctl);
    dev.put(d_out, std::vector<uint32_t>(kOutWords, 0));
    dev.run(k, 1);
    const std::vector<uint32_t> out = dev.down<uint32_t>(d_out, kOutWords);
    std::vector<uint32_t> want(kOutWords, 0), want_ctrl = ctrl;
    want[0] = K;
    want[1] = kAnchor;
    want[2] = kPos;
    uint32_t prev = kAnchor;
    size_t undecided = 0, pick_bad = 0;
    for (uint32_t j = 0; j < K; ++j) {
      float s[kTopK];
      scores(j, prev, s);
      // the pick: the lowest candidate holding the largest value that is not a NaN; candidate 0 when all are
      double x[kTopK];
      uint32_t best = 0;
      bool any = false;
      for (uint32_t c = 0; c < kTopK; ++c) {
        x[c] = s[c];
        if (run.T != 0.0f) {
          const float u = draw_uniform(seed_lo, seed_hi, kPos + j + (1u << 30), cand[j * kTopK + c]);
          x[c] = double(s[c] / run.T) - std::log(-std::log1p(-double(u)));
        }
        if (!std::isnan(x[c]) && (!any || x[c] > x[best])) {
          best = c;
          any = true;
        }
      }
      uint32_t pick = best;
      if (run.T != 0.0f) {
        // The card's fp32 log and log1p are within a few units of the last place and its sum rounds once more:
        // each x is within 2^-20 of its magnitude (muse_kref.h's allowance). A pick is fixed when the best x leads
        // every other by more than both errors; else either of the two is the card's to take.
        const uint32_t got = out[chosen_at(j)];
        bool decided = true;
        for (uint32_t c = 0; c < kTopK; ++c)
          if (c != best && !std::isnan(x[c]) && x[best] - x[c] <= kTransRel * (std::fabs(x[best]) + std::fabs(x[c])))
            decided = false;
        if (!decided) {
          ++undecided;
          if (got < kTopK && !std::isnan(x[got]) &&
              x[best] - x[got] <= kTransRel * (std::fabs(x[best]) + std::fabs(x[got])))
            pick = got;
          else
            ++pick_bad;
        }
      }
      const uint32_t id = cand[j * kTopK + pick];
      want[ids_at(j)] = id;
      want[chosen_at(j)] = pick;
      for (uint32_t c = 0; c < kTopK; ++c) {
        want[cand_at(j) + c] = cand[j * kTopK + c];
        want[unary_at(j) + c] = bits(unary[j * kTopK + c]);
        want[scores_at(j) + c] = bits(s[c]);
      }
      want_ctrl[32 + 1 + j] = id;               // the 16-row verify list's ids
      if (j < 7) want_ctrl[2 + 1 + j] = id;     // the 8-row lists'
      prev = id;
    }
    // a NaN score's bits are the card's: its payload is not part of the result
    std::vector<uint32_t> got = out;
    for (uint32_t j = 0; j < K; ++j)
      for (uint32_t c = 0; c < kTopK; ++c)
        if (std::isnan(from_bits(want[scores_at(j) + c])) && std::isnan(from_bits(got[scores_at(j) + c])))
          got[scores_at(j) + c] = want[scores_at(j) + c];
    t.fail(what + ": a pick outside the draw's ties", pick_bad, K);
    same(t, got, want, what + ": the readback");
    same(t, dev.down<uint32_t>(d_ctrl, 256), want_ctrl, what + ": the drafts in the control block");
    if (run.T != 0.0f) std::printf("%s: %zu of %u picks within the draw's error\n", what.c_str(), undecided, K);
  }
  dev.release();
}

// --- df_norm at Muse's width --------------------------------------------------------------------------------------

void df_norm(Dev& dev, Tally& t, const char* bin) {
  constexpr float kEps = 1e-5f;
  std::mt19937 rng(51);
  const int km = grid_kmax(H);
  std::vector<float> src(size_t(kRows) * H, 0.0f);
  // rows 0..13 on grids from 2^-20 (the mean square far below eps) to 2^6; row 14 zeros; row 15 one value
  for (uint32_t r = 0; r < 14; ++r) {
    const std::vector<float> g = widen(grid_row(rng, H, -20 + 2 * int(r), km));
    std::copy(g.begin(), g.end(), src.begin() + size_t(r) * H);
  }
  src[size_t(15) * H + H - 1] = -3.0f;
  std::normal_distribution<float> nd(1.0f, 0.3f);
  std::vector<float> w(H);
  for (auto& v : w) v = nd(rng);
  l0::Module mod(dev.ctx, kernels::path(bin));
  l0::Kernel k = mod.kernel("df_norm");
  k.group_size(256);
  void* d_h = dev.filled(size_t(kRows + 1) * H * 4, 0xA5);
  void* d_x = dev.filled(size_t(kRows + 1) * H * 2, 0xA5);
  k.arg_ptr(0, dev.up(src));
  k.arg_ptr(1, dev.up(w));
  k.arg_ptr(2, d_h);
  k.arg_ptr(3, d_x);
  dev.run(k, 1, kRows);
  std::vector<float> want_h(size_t(kRows) * H);
  std::vector<uint16_t> want_x(want_h.size());
  size_t off_grid = 0;
  for (uint32_t r = 0; r < kRows; ++r) {
    const Sum s = sum_sq(&src[size_t(r) * H], H);
    off_grid += !s.exact;
    const float rs = rstd(s.f(), H, kEps);
    for (uint32_t c = 0; c < H; ++c) {
      const float v = (src[size_t(r) * H + c] * rs) * w[c];
      want_h[size_t(r) * H + c] = v;
      want_x[size_t(r) * H + c] = f32_to_bf16(v);
    }
  }
  const std::string what = std::string(bin) + " df_norm";
  t.fail(what + ": the test's rows are on a grid", off_grid, kRows);
  same(t, dev.down<float>(d_h, want_h.size()), want_h, what + ": h");
  same(t, dev.down<uint16_t>(d_x, want_x.size()), want_x, what + ": its bf16 copy");
  untouched(t, dev.down<uint8_t>(d_h, size_t(kRows + 1) * H * 4), size_t(kRows) * H * 4, size_t(H) * 4, 0xA5, what);
  dev.release();
}

}  // namespace

int main() {
  Dev dev;
  Tally t;
  df_embed(dev, t, "muse_df_embed");
  df_embed(dev, t, "muse_df_embed_TP");
  df_copies(dev, t);
  for (uint32_t rank = 0; rank < 2; ++rank) df_mail_sum(dev, t, rank);
  for (uint32_t rank = 0; rank < 2; ++rank) df_mail_sum(dev, t, rank, /*row=*/true);
  df_topk_cross(dev, t);
  df_topk(dev, t, "muse_df_topk", kVocab, 0);
  df_topk(dev, t, "muse_df_topk_B0", kVocab / 2, 0);
  df_topk(dev, t, "muse_df_topk_B101024", kVocab / 2, kVocab / 2);
  df_topk(dev, t, "muse_df_topk", kVocab, 0, "muse_df_top16");
  df_topk(dev, t, "muse_df_topk_B101024", kVocab / 2, kVocab / 2, "muse_df_top16_TP");
  df_select(dev, t);
  df_norm(dev, t, "muse_df_prep_M16");
  df_norm(dev, t, "muse_df_prep_M16_TP");
  return finish(t, "muse_df_exact_test");
}
