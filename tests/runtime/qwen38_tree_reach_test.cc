// Qwen3.8's lists of draft trees, one card and a card of two (both cards' buffers have the same sizes and take the same
// tables), 8, 16 and 32 rows, 1 to 8 requests, both KV caches: every row of the buffers a tree kernel reads or writes,
// worked out from the row table and the trees' table as the kernels work it out, is inside its buffer and its own
// request's - the KV pages, the pending delta-net rows, the conv rings, the saved states, the drafter's taps - and the
// places the moves of kept paths take it from (KeptPaths::place) are the same ones. The drafter's projection takes the
// kept rows of every list, and the crossing's landing holds a list's rows. Host arithmetic only: which buffers a list
// binds is not in it.
#include <algorithm>
#include <array>
#include <compare>
#include <cstdint>
#include <cstdio>
#include <random>
#include <vector>

#include "check.h"
#include "kernels/kernels.h"
#include "kernels/tp_kernels.h"
#include "model/qwen35.h"
#include "runtime/batch_rows.h"
#include "runtime/buffer_sizes.h"
#include "runtime/dflash/dflash_rows.h"
#include "runtime/draft_tree.h"
#include "runtime/kept_paths.h"
#include "runtime/kv_pool.h"
#include "runtime/request_sets.h"
#include "runtime/tp_plan.h"
#include "runtime/tp_protocol.h"

namespace {
using runtime::KeptPaths;
using runtime::kKvPage;
using runtime::SlotDims;
using Dims = runtime::DecodeScratchDims;
namespace kd = kernels::dflash;
constexpr size_t kHead = 128, kTaps = 5;   // a delta-net head's values; the layers the drafter reads
constexpr uint32_t kPr = 64, kRing = 32;   // gdn_step.cl's PR and RING

// what the kernels' builds have baked in (src/kernels/CMakeLists.txt): bytes, but the rings' stride in ushorts
struct Baked {
  size_t parity, pend_seq, ring_slot;
};
constexpr Baked kOne{51511296, 103022592, 15728640}, kHalf{25755648, 51511296, 7864320};

struct Card {
  const model::ModelDesc& d;
  Baked k;
  uint32_t seqs, cap;
  runtime::KvLayout kv;
  runtime::KvPool pool;
  runtime::BatchLayout lay;
  std::vector<uint32_t> table;   // the device's: every request's region of kv_pages(cap) entries
  size_t pend, rings, taps, logits;
  KeptPaths::Rows rows;
  Card(const model::ModelDesc& desc, Baked b, uint32_t n, uint32_t len, uint32_t pages, runtime::KvCache form)
      : d(desc), k(b), seqs(n), cap(len), kv(runtime::kv_layout(pages * kKvPage, desc, desc.fa_layers, form)),
        pool(pages, n, runtime::kv_pages(len)) {
    lay.slots.assign(n, {len, false});
    const size_t ring = runtime::PersistentDims::sizes(0, d).conv_ring;
    pend = size_t(n) * 2 * kernels::gdn_pend_parity_bytes(d.gdn_layers, d.gdn_k_heads, d.gdn_v_heads);
    rings = SlotDims::sizes(d, n, false).rings;
    const size_t tap_row = kTaps * d.hidden * 2;
    taps = Dims::kWideRowsM * tap_row;
    logits = Dims::sizes(0, d, Dims::kWideRowsM).logits;
    rows = KeptPaths::rows_of(d, pend / n, ring, tap_row, kv);
  }
  void write() {
    table.assign(lay.total() / kKvPage, 0u);
    for (uint32_t s = 0; s < seqs; ++s)
      std::ranges::copy(pool.pages_of(s), table.begin() + lay.kv_base(s) / kKvPage);
  }
  uint32_t cache_row(uint32_t v) const {   // the kernels' ROW_OF
    CHECK(v / kKvPage < table.size());
    return table[v / kKvPage] * kKvPage + v % kKvPage;
  }
};

struct Run {
  uint32_t slot, pos, parity;
  std::vector<uint8_t> parent;
};
// bytes [at, at + n) of a buffer
struct Bytes {
  uint32_t buffer;
  uint64_t at, n;
  auto operator<=>(const Bytes&) const = default;
};

size_t check_list(Card& c, const std::vector<Run>& runs, std::mt19937& rng) {
  const model::ModelDesc& d = c.d;
  uint32_t M = 0;
  std::array<runtime::TreeRow, Dims::kWideRowsM> trees;
  runtime::RowRuns rr;
  for (const Run& r : runs) {
    const uint32_t n = uint32_t(r.parent.size());
    CHECK(c.pool.take(r.slot, r.pos + n));
    runtime::tree_rows(r.parent, &trees[M]);
    runtime::RowRun x;
    x.slot = x.src = r.slot;
    x.pos = r.pos;
    x.rows = n;
    x.dst.assign(n, r.slot);
    x.pend = r.parity << 8;
    x.tree = {&trees[M], n};
    rr.push_back(x);
    M += n;
  }
  c.write();
  const uint32_t W = M <= Dims::kM ? Dims::kM : M <= Dims::kWideM ? Dims::kWideM : Dims::kWideRowsM;
  runtime::tree_pad(trees.data(), M, W);
  const runtime::RowTable t = runtime::make_rows(c.lay, rr, /*deferred=*/true);
  CHECK_EQ(t.size(), size_t(M));

  const size_t kf = d.gdn_k_heads * kHead * 2, v = d.gdn_v_heads * kHead * 2, sc = d.gdn_v_heads * 8;
  const size_t pend_layer = kPr * (kf + v + sc), conv_row = size_t(d.gdn_conv_dim()) * 2;
  const size_t ring_layer = kRing * conv_row, ring = c.k.ring_slot * 2;
  std::vector<Bytes> wrote;
  std::vector<runtime::dflash::ProjBlock> kept;
  size_t places = 0;
  uint32_t states = 0;   // the saved states in use, up to here
  uint32_t row0 = 0;
  for (const Run& r : runs) {
    const uint32_t n = uint32_t(r.parent.size());
    const std::vector<uint32_t>& held = c.pool.pages_of(r.slot);
    const auto host_row = [&](uint32_t p) { return held.at(p / kKvPage) * kKvPage + p % kKvPage; };
    const uint32_t anchor = t[row0].pos, base = t[row0].kv_base, write_parity = r.parity ^ 1u;
    CHECK(anchor == r.pos && base % kKvPage == 0);
    // one part of a row: in the last delta-net layer too, inside the buffer, and where KeptPaths looks for it
    const auto part = [&](KeptPaths::Part p, uint32_t i, uint64_t at, size_t bytes, size_t layer, uint32_t layers,
                          uint64_t first, size_t size) {
      CHECK_EQ(at, first + KeptPaths::place(c.rows, p, r.slot, i, r.pos, row0, write_parity, host_row(r.pos + i)));
      CHECK(at + (layers - 1) * layer + bytes <= size);
      wrote.push_back({p, at, bytes});
      ++places;
    };
    uint32_t most = 0;   // the request's saved states
    for (uint32_t i = 0; i < n; ++i) {
      const runtime::BatchRow& b = t[row0 + i];
      const runtime::TreeRow& x = trees[row0 + i];
      CHECK(x.index == i && b.pos == anchor + x.depth && b.slot == r.slot && b.pos < c.cap);
      // its K and V (attn_prep: kv_base + position), and the keys it reads: before the anchor its request's own, then its path's
      const uint64_t own = c.cache_row(b.kv_base + b.pos);
      for (const auto p : {KeptPaths::kKv, KeptPaths::kKvScales}) {
        const size_t bytes = p == KeptPaths::kKv ? c.kv.row_bytes() : c.kv.scale_row_bytes();
        if (bytes == 0) continue;
        part(p, i, own * bytes, bytes, 0, 1, 0, size_t(c.kv.max_len) * bytes);
      }
      uint32_t a = i;
      for (uint32_t e = x.depth + 1; e-- > 0; a = r.parent[a]) CHECK(x.path[e] == a);
      for (uint32_t key = b.pos < 48 ? 0 : b.pos - 48; key <= b.pos; ++key) {
        const uint32_t pos = key < anchor ? key : anchor + x.path[key - anchor];
        CHECK(pos < anchor + n && c.cache_row(base + pos) == host_row(pos));
        ++places;
      }
      // the delta-net step: its inputs into the request's other parity, its conv input at the anchor's place + index
      const uint64_t pend = r.slot * c.k.pend_seq + write_parity * c.k.parity;
      part(KeptPaths::kPendK, i, pend + i * kf, kf, pend_layer, d.gdn_layers, 0, c.pend);
      part(KeptPaths::kPendV, i, pend + kPr * kf + i * v, v, pend_layer, d.gdn_layers, c.rows.pend_v(), c.pend);
      part(KeptPaths::kPendS, i, pend + kPr * (kf + v) + i * sc, sc, pend_layer, d.gdn_layers, c.rows.pend_s(), c.pend);
      const uint64_t conv = (b.pos - x.depth + i) % kRing * conv_row;
      if (r.slot == 0)
        part(KeptPaths::kRing, i, conv, conv_row, ring_layer, d.gdn_layers, 0, ring);
      else
        part(KeptPaths::kRings, i, (r.slot - 1) * ring + conv, conv_row, ring_layer, d.gdn_layers, 0, c.rings);
      for (uint32_t back = 1; back <= 3 && anchor >= back; ++back)   // the window before the anchor is not a row's place
        CHECK((anchor - back) % kRing != (anchor + i) % kRing);
      // its taps, a list row each
      part(KeptPaths::kTaps, i, (row0 + i) * c.rows.tap_row, c.rows.tap_row, 0, 1, 0, c.taps);
      CHECK(x.visit < n);
      for (const uint8_t s : {x.restore, x.save})
        if (s != TREE_NONE) most = std::max(most, s + 1u);
    }
    // the saved states: from row0 / 3 on, after the ones of the requests before it, inside the logits they lie in
    if (most > 0) {
      CHECK(row0 / 3 >= states && row0 / 3 + most <= W / 3);
      states = row0 / 3 + most;
      CHECK(states * size_t(d.gdn_v_heads) * kHead * kHead * 4 <= c.logits);
    }
    // a kept path: its rows go to places the same request's rows had
    std::vector<uint8_t> path{0};
    for (uint32_t i = 1; i < n; ++i)
      if (r.parent[i] == path.back() && rng() % 4) path.push_back(uint8_t(i));
    runtime::path_moves(path, [&](uint32_t from, uint32_t to) { CHECK(from < n && to < from); });
    kept.push_back({r.slot, row0, uint32_t(path.size()), r.pos});
    row0 += n;
  }
  // no byte of a part belongs to two rows
  std::ranges::sort(wrote);
  for (size_t i = 1; i < wrote.size(); ++i)
    CHECK(wrote[i].buffer != wrote[i - 1].buffer || wrote[i - 1].at + wrote[i - 1].n <= wrote[i].at);
  // the kept rows into the drafter's rings: the table of the narrowest projection that holds them (it refuses others)
  const uint32_t P = kept.back().row0 + kept.back().n <= kd::kM ? kd::kM : kd::kSeqsRows;
  const bool sets = c.seqs > kd::kSeqsWide;   // two cards, past eight requests: a list over the ones of the step
  const uint32_t blocks = sets ? kd::kSeqsWide : runtime::dflash::proj_blocks(c.seqs);
  std::array<std::vector<runtime::dflash::ProjBlock>, 2> parts;
  for (const auto& b : kept) parts[sets && kept.size() > blocks && b.z >= blocks].push_back(b);
  for (std::vector<runtime::dflash::ProjBlock>& part : parts) {
    if (part.empty()) continue;
    if (sets) {
      std::vector<uint32_t> of;
      for (const auto& b : part) of.push_back(b.z);
      runtime::RequestSets recorded(c.seqs, 1);
      recorded.place(0, of, blocks);
      for (auto& b : part) b.z = recorded.block(0, b.z);
    }
    std::vector<uint32_t> proj(runtime::dflash::seqs_table_words(P, blocks));
    runtime::dflash::fill_proj_table(proj.data(), P, blocks, part);
    for (const auto& b : part)
      for (uint32_t i = 0; i < b.n; ++i) CHECK(proj[b.row0 + i] == b.z && proj[P + 8 * b.z] == b.row0);
  }
  return places;
}

// The landing of a list of W rows on two cards: each row's part, its trailer and its flag of every chunk inside it, no two
// of them on one another, in both of its slots.
void check_landing(const model::ModelDesc& d) {
  using namespace runtime::tp;
  const Layout narrow = layout(d, model::TpCrossing::Folded);
  Layout wide = narrow;
  wide.mrows = kernels::kTpWideMRows;
  const runtime::TpCardSizes s = runtime::tp_card_sizes(d, narrow, true, false, 8, 8);
  for (const uint32_t W : {8u, 16u, 32u}) {
    const Layout& L = W == 8 ? narrow : wide;
    const size_t land = W == 8 ? s.land : s.land_w, ctr = W == 8 ? s.send_ctr : s.send_ctr_w;
    CHECK(W <= L.mrows && s.own >= size_t(W) * d.hidden * 4 && L.chunk_words() * L.fold_g >= d.hidden);
    std::vector<uint8_t> seen(land / 4, 0);
    const auto take = [&](size_t at, size_t n) {
      CHECK(at + n <= seen.size());
      for (size_t i = at; i < at + n; ++i) CHECK(++seen[i] == 1);
    };
    for (uint32_t slot = 0; slot < kSlots; ++slot) {
      for (uint32_t m = 0; m < W; ++m) take(L.data(slot) + size_t(m) * d.hidden, d.hidden);
      for (uint32_t g = 0; g < L.fold_g; ++g)
        for (uint32_t m = 0; m < W; ++m) {
          const uint32_t j = g * L.mrows + m;
          take(L.trailer(slot, j), kTrailerStride);
          take(L.flag(slot, j), kFlagStride);
          CHECK((size_t(j) + 1) * 4 <= ctr);
        }
    }
  }
}
}  // namespace

int main() {
  const model::ModelDesc &one = model::qwen38(), &half = model::tp_card_desc(one, model::TpCrossing::Folded);
  check_landing(half);
  std::mt19937 rng(7);
  size_t lists = 0, places = 0;
  for (const bool two : {false, true})
    for (uint32_t seqs = 1; seqs <= (two ? SlotDims::kMaxTpSeqs : SlotDims::kMaxSeqs); ++seqs) {
      // the tables of the row lists, each its own part of the controls
      if (seqs > 1) {
        const size_t trees = SlotDims::tree_table_at(seqs), bytes = Dims::kWideRowsM * sizeof(runtime::TreeRow);
        CHECK(SlotDims::rows_table_at(seqs) + Dims::kWideRowsM * sizeof(runtime::BatchRow) <= trees);
        CHECK(trees + bytes <= SlotDims::head_table_at(seqs) &&
              trees + bytes <= SlotDims::sizes(two ? half : one, seqs, false).controls);
      }
      for (const auto form : {runtime::KvCache::Bf16, runtime::KvCache::Int8})
        for (uint32_t round = 0; round < 250; ++round) {
          Card c(two ? half : one, two ? kHalf : kOne, seqs, 262144, 400, form);
          CHECK(c.rows.parity == c.k.parity && c.rows.pend_each == c.k.pend_seq && c.rows.ring_bytes == c.k.ring_slot * 2);
          // pages taken in turns and given back, so that a request's pages are not in order
          std::vector<uint32_t> at(seqs, 0);
          for (uint32_t k = 0; k < 3; ++k)
            for (uint32_t s = 0; s < seqs; ++s) {
              static constexpr uint32_t kAt[] = {0, 1, 2, 31, 610, 2032, 2040, 2047, 2048, 3000, 8180, 8191, 16372, 65000};
              if (rng() % 3 == 0) (void)c.pool.release(s, 0);
              at[s] = kAt[rng() % std::size(kAt)];
              CHECK(c.pool.take(s, at[s]));
            }
          std::vector<uint32_t> order(seqs);
          for (uint32_t s = 0; s < seqs; ++s) order[s] = s;
          std::ranges::shuffle(order, rng);   // a step's requests come in the scheduler's order
          std::vector<Run> runs;
          uint32_t left = round % 3 == 0 ? 8 : round % 3 == 1 ? 16 : 32;
          for (const uint32_t s : order) {
            if (left == 0 || (!runs.empty() && rng() % 5 == 0)) continue;
            const uint32_t n = std::min({1 + uint32_t(rng() % 16), left, Dims::kWideM});
            Run r{s, at[s], uint32_t(rng() % 2), std::vector<uint8_t>(n, 0)};
            const bool chain = rng() % 4 == 0;
            for (uint32_t i = 1; i < n; ++i) r.parent[i] = uint8_t(chain ? i - 1 : i - 1 - rng() % std::min(i, 4u));
            runs.push_back(r);
            left -= n;
          }
          places += check_list(c, runs, rng);
          ++lists;
        }
    }
  std::printf("%zu lists of trees, one card up to %u requests and two up to %u: %zu rows read or written, each inside its "
              "buffer and its request's\n", lists, SlotDims::kMaxSeqs, SlotDims::kMaxTpSeqs, places);
  CHECK(lists == size_t(SlotDims::kMaxSeqs + SlotDims::kMaxTpSeqs) * 2 * 250);
  return 0;
}
