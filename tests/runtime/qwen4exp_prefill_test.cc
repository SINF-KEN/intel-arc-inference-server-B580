// F4 on prefill, 2, 4, 5: Qwen4ExpEngine::prefill on the card with a checkpoint - GPU only
// (labels checkpoint;qwen4exp;prefill). The synthetic real-width checkpoints (tools/oracle/qwen4exp_ref.py
// synth-ckpt: 4 layers - 3 GDN incl. the PLE layer, 1 QSA) carry it before our export; the golden gate itself is
// qwen4exp_golden_test's `prefill` mode.
//
//   qwen4exp_prefill_test <checkpoint> <ids> [all | split | wide | gdn] [int8] [kv8] [l0-int8] [layers:N]
//   [judge:<file>]
//   (`kv8`: the int8 KV cache - every mode's checks the same)
//   (`l0-int8`: the int8 prompt pass - the bitwise checks the same, its distance to l0 is
//   qwen4exp_tp_prefill_test's)
//
// The prompt: <ids> cycled to kN = 4500 positions - three chunks at the default width: 0..2047 (all dense), 2048..4095
// (rows 2048..2050 dense, the rest sparse: straddling chunk) and 4096..4499 (all sparse, a 404-row
// tail) - any legal ids do for these gates (tests/golden/prompts/q4exp_4k.ids).
//
//   mode `all` (default):
//     1. the walk: every chunk's launches are prefill_chunk_launches(desc, placement, pos, C) (they depend on its dense
//        / sparse rows), the head's kPrefillHeadLaunches; the plan's prefill term (prefill_state) equals the
//        allocation;
//     2. F4, determinism, bitwise: two immediate prefills (reset between) leave the same state of every layer (KV, the compressed keys
//        and tail rings, the GDN state and conv rings, the PLE rings), the last chunk's route rows and selections, the
//        last logits and the first token - no sum is atomic, the sort is one work-group, the combine is decode's;
//     3. chunking: chunks of 64 against the default chunk - every layer's state, logits, the first token BITWISE (the
//        linears and the MoE are row-local, the flash tiles and the GDN's 64-row WY sub-chunks sit at absolute
//        multiples of 64, the indexer's blocks and rings are keyed to absolute positions); chunks of 16 printed (the
//        GDN's sub-chunks move: not asserted bitwise - "chunk 16 bitwise" assumed no GDN, recorded);
//     4. prefill against decode's M = 1 fill (ingest, one id per replay) of the same prompt, per
//        layer: K and V cosine per position (QSA), the compressed keys per block, the GDN state and conv ring, the PLE
//        conv ring - gated: every row of the first QSA layer >= 0.994 (state_ok), all rows' median
//        >= 0.9998, 1st percentile >= 0.99; the QSA tail rings' raw keys as cosine rows (a linear's output: the GEMM's
//        and the GEMV's sums round apart), the PLE id ring bitwise; the GDN conv rings' live slots only (pos - 3 ..
//        pos - 1: prefill writes a chunk's last three, decode every position - the rest is not state); printed per
//        layer;
//     5. routes and selections on the last chunk's rows, prefill against decode per position: the expert sets equal
//        except where decode's p10 - p11 is within kTieTol (or 0: undetermined); the selected block sets equal except
//        for rounding swaps - on the last QSA layer (whose block scores both sides keep) the row's scores agree to
//        cosine >= kScoreCos and every block prefill took instead lies within twice the row's largest score
//        difference below decode's cut (both run one select rule over their own scores: rounding moves the cut's
//        neighbours, nothing else can); other QSA layers by decode's 512th - 513th gap within kSelTol;
//     6. tokens: prefill + 32 greedy against ingest + 32 greedy, rule - every row whose decode-side top-2
//        gap is at least one bf16 ulp of the top logit agrees; teacher-forced on decode's;
//     7. the injected run chunked == whole, bitwise: a fixed valid selection (the last 512 complete blocks + the tail)
//        fed by set_prefill_injector, one call against chunks of 64.
//     **A truncated real checkpoint (`layers:N`):**
//     the model cut to N layers has near-flat logits and its sparse selections flip with rounding, so the same engine
//     moves as far between chunks of 16 and 2048 (step 3, rounding only) as between prefill and decode. Step 4's state
//     bars become that control's: each of the first QSA layer's worst, the median and p01 within 2x the control's
//     cosine distance; step 6 gates the last logits the same way (prefill vs decode within 2x
//     the control's distance) and prints the tokens; step 5's routing and selections are printed, not gated.
//     With judge:<file>, the relative count rule applies: f32-rejected routes on prefill
//     <= 1.2x decode's total over all prompt/generated layer-position decisions; prefill's accepted tokens >=
//     decode's. Both paths use golden's one-bf16-ulp token judge on the same teacher-forced continuation.
//     State, logits, route-set and selection distances are printed diagnostics, with no distance-ratio gate.
//     A paired v2 judge supplies a separate f32 companion for each path: engine expert sets/order replayed only
//     when the actual boundary swaps fit the f32 cut logit's one-bf16-ulp window. Every prompt/generated route is
//     checked against the capture; outside-window choices contribute to the rejected count and remain unforced.
//     Both companions use the original f32 continuation as their fixed teacher-forced context. Legacy v1 dumps
//     lack the complete count audit and cannot be used as a count judge; without a paired dump, A' remains.
//   mode `split`: the kN ids in ONE prefill against TWO calls split at 64, 2048, 2051, 4097 - every
//     layer's state, the last logits, the first token. Gated: the multiples of 64 bitwise, the others within the
//     split test's bars (logits cosine >= 0.9995, state rows: first QSA layer >= 0.994, median >= 0.9998, p01 >= 0.99)
//     - each printed as bitwise or not.
//   mode `wide` (one card): the 4096-row scratch (Q4LoadedModel::pf_rows = kPfCWide) - the walk's launches for
//     chunks 4096 + 404 and the plan's prefill term; the kN ids in chunks of 4096 (0..4095: the dense rows to 2050, the
//     rest sparse, in one chunk) against chunks of 2048 on the same scratch and against the 2048-row scratch's default
//     run: every layer's state, the logits, the first token and the last chunk's route rows BITWISE (the M = 4096 builds
//     only bound a launch's rows, the block-store slabs and pf_gemm_T0_R are bit-identical to the plain pair, and the
//     chunk ends sit at multiples of 64).
//   mode `gdn` (no checkpoint; argv[1] / argv[2] ignored): gdn_chunk_q4 (the six launches, pf_gated_head_SIG_OB) against
//     decode's gdn_step_M1 + prep_gated_head_M1_SIG over 2048 positions on the device - the self-consistency oracle
//     of (gdn_chunk_test's case 2; the band printed, a 2.5e-1 max-relative tripwire) - and 2048 in one
//     call against 32 x 64: state, ring and y BITWISE.
//   mode `gdn-pb` (no checkpoint): the qkv||z partials as bf16 (pf_gemm_T0_B16, the front / head _PB) against the
//     fp32 partials at one card's and a tp card's heads - the GEMM's words rne of its sums, gdn_chunk_q4's state,
//     ring and y BITWISE (2048 in one call, 1100 + 948).
//
// Exit 77 (SKIP) when the checkpoint is absent or does not fit.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <iterator>
#include <random>
#include <string>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "common/kv8.h"
#include "golden/forced_judge.h"
#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "loader/small_layout.h"
#include "qwen4exp_rig.h"
#include "runtime/qwen4exp_f32_judge.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"
#include "runtime/qwen4exp/qwen4exp_prefill_gdn.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace {

namespace rq = runtime::qwen4exp;
namespace kq = kernels::qwen4exp;
using Ids = std::vector<uint32_t>;
constexpr uint32_t kMaxLen = 8192, kN = 4500, kGen = 32;
constexpr float kTieTol = 1e-3f;   // decode's p10 - p11 below this: a routing near-tie
// A row's block scores, prefill vs decode, under the int4 Hadamard indexer.
constexpr double kScoreCos = 0.996;
constexpr float kSelTol = 1e-3f;   // decode's 512th - 513th block score below this: a selection near-tie

float bits(uint32_t w) {
  float f;
  std::memcpy(&f, &w, 4);
  return f;
}
double cos_bf16(const uint16_t* a, const uint16_t* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    const double x = common::bf16_to_f32(a[i]), y = common::bf16_to_f32(b[i]);
    ab += x * y;
    aa += x * x;
    bb += y * y;
  }
  if (aa == 0 && bb == 0) return 1.0;
  return (aa == 0 || bb == 0) ? 0.0 : ab / std::sqrt(aa * bb);   // one side zero: unlike (not 0 / 0)
}
// One compressed key's slot (nibbles [64], fp32 scales [2]: the Hadamard-rotated, int4-packed key) -> its idx_dim values,
// the rotation undone: the codes x their group scale, one more unscaled 128-point butterfly, / 128.
void unpack_key(const uint8_t* slot, const model::Qwen4ExpDesc& d, float* out) {
  float sc[2];
  std::memcpy(sc, slot + d.idx_dim / 2, sizeof(sc));
  for (uint32_t i = 0; i < d.idx_dim; ++i) {
    const int n = (slot[i / 2] >> (4 * (i & 1))) & 15;
    out[i] = float((n ^ 8) - 8) * sc[i / 64];
  }
  for (uint32_t h = 1; h < d.idx_dim; h <<= 1)
    for (uint32_t i = 0; i < d.idx_dim; ++i)
      if (!(i & h)) {
        const float a = out[i], c = out[i | h];
        out[i] = a + c;
        out[i | h] = a - c;
      }
  for (uint32_t i = 0; i < d.idx_dim; ++i) out[i] /= float(d.idx_dim);
}
double cos_f32(const float* a, const float* b, size_t n) {
  double ab = 0, aa = 0, bb = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
  }
  return (aa == 0 && bb == 0) ? 1.0 : ab / std::sqrt(aa * bb);
}

// What a prefill leaves that a gate compares: every layer's persistent bytes (read_layer_state), the logits and the
// first token, pos; with `last` the last chunk's route rows and selections.
struct Snap {
  uint32_t first_token = 0, pos = 0;
  std::vector<std::vector<uint8_t>> layers;
  std::vector<float> logits;
  std::vector<uint32_t> routes;
  std::vector<std::vector<uint32_t>> sel;   // per QSA layer
  bool state_equal(const Snap& o) const {
    return first_token == o.first_token && pos == o.pos && layers == o.layers && logits == o.logits;
  }
  bool operator==(const Snap& o) const { return state_equal(o) && routes == o.routes && sel == o.sel; }
};
Snap snap(rq::Qwen4ExpEngine& e, bool last) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  Snap s;
  const runtime::Control c = e.control();
  s.first_token = c.cur_token[0];
  s.pos = c.pos;
  for (uint32_t l = 0; l < d.layers; ++l) {
    s.layers.push_back(e.read_layer_state(l));
    if (d.is_qsa(l)) continue;
    // A GDN conv ring's live rows are positions pos - 3 .. pos - 1 (gdn_step's window; the prefix-cache snapshot
    // stores those three - qwen4exp_sizes.h). Prefill writes only a chunk's last three (pf_gdn_conv.cl: "slots this
    // chunk did not write ... nothing reads"), decode every position, so the other 13 slots hold whichever older
    // positions each path last wrote - not state: zeroed here on both sides.
    uint8_t* ring = s.layers.back().data() + rq::gdn_state_bytes_per_layer(d);
    const size_t slot = size_t(d.conv_rows()) * 2;
    for (uint32_t k = 0; k < rq::kConvRing; ++k) {
      bool live = false;
      for (uint32_t t = 1; t <= 3; ++t) live = live || (s.pos >= t && (s.pos - t) % rq::kConvRing == k);
      if (!live) std::memset(ring + k * slot, 0, slot);
    }
  }
  s.logits = e.read_logits();
  if (last) {
    s.routes = e.read_prefill_routes();
    for (uint32_t l = 0; l < d.layers; ++l)
      if (d.is_qsa(l)) s.sel.push_back(e.read_prefill_selection(l));
  }
  return s;
}

// Per-layer state comparison (bars): a QSA layer's K / V rows per position and its compressed keys
// per block; a GDN layer's state (per head) and conv ring (per slot); the PLE layer's conv ring (per slot) - each a
// cosine "row". The tail and id rings are compared bitwise apart.
struct StateCmp {
  double first_qsa_worst = 1, median = 1, p01 = 1, worst = 1;
  uint32_t worst_layer = 0, below99 = 0;
  bool rings_exact = true;                          // the PLE id ring (ids: exact on any path)
  uint32_t tail_words_differ = 0, tail_max_ulp = 0;   // the QSA tail rings (raw keys: a linear's rounding)
  std::vector<double> layer_worst, layer_median;
};
// A QSA layer's K (which 0) or V (1) row of position p as floats: bf16 values, or (d.kv8) the int8 codes x their fp16
// scales - the rotated basis, whose cosines are the original's (the rotation is orthogonal up to a power of two).
std::vector<float> kv_row(const model::Qwen4ExpDesc& d, const uint8_t* layer, uint32_t max_len, int which, uint32_t p) {
  std::vector<float> r(d.kv_n());
  const size_t row = rq::kv_row_bytes(d);
  const uint8_t* at = layer + (size_t(which) * max_len + p) * row;
  if (!d.kv8) {
    for (uint32_t i = 0; i < d.kv_n(); ++i) r[i] = common::bf16_to_f32(reinterpret_cast<const uint16_t*>(at)[i]);
    return r;
  }
  const auto* sc = reinterpret_cast<const uint16_t*>(layer + size_t(2) * max_len * row) +
                   (size_t(which) * max_len + p) * d.kv_heads;
  for (uint32_t i = 0; i < d.kv_n(); ++i) r[i] = common::kv8::dequant(int8_t(at[i]), sc[i / d.head_dim]);
  return r;
}
// The bytes of a QSA layer's K / V rows (and, d.kv8, their scales) at the head of read_layer_state's layout.
size_t kv_layer_bytes(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  return size_t(2) * max_len * (rq::kv_row_bytes(d) + rq::kv_scale_row_bytes(d));
}
// Positions [0, n)'s K (which 0) or V (1) rows in the model's basis: bf16 values, or (d.kv8) each head's de-quantised
// codes un-rotated (kv8.h) - what the f32 judge's reference state holds.
std::vector<float> kv_values(const model::Qwen4ExpDesc& d, const uint8_t* layer, uint32_t max_len, int which, uint32_t n) {
  std::vector<float> out(size_t(n) * d.kv_n());
  for (uint32_t p = 0; p < n; ++p) {
    std::vector<float> r = kv_row(d, layer, max_len, which, p);
    if (d.kv8)
      for (uint32_t h = 0; h < d.kv_heads; ++h) common::kv8::unrotate(&r[size_t(h) * d.head_dim], &r[size_t(h) * d.head_dim]);
    std::copy(r.begin(), r.end(), out.begin() + size_t(p) * d.kv_n());
  }
  return out;
}
StateCmp compare_state(const model::Qwen4ExpDesc& d, const Snap& a, const Snap& b, uint32_t n, uint32_t max_len) {
  StateCmp c;
  std::vector<double> all;
  bool first_qsa = true;
  for (uint32_t l = 0; l < d.layers; ++l) {
    const auto* A = reinterpret_cast<const uint16_t*>(a.layers[l].data());
    const auto* B = reinterpret_cast<const uint16_t*>(b.layers[l].data());
    std::vector<double> per;
    const auto add = [&](double v) {
      per.push_back(v);
      all.push_back(v);
      c.below99 += v < 0.99;
      if (v < c.worst) {
        c.worst = v;
        c.worst_layer = l;
      }
    };
    size_t off = 0;   // in bf16 elements
    if (d.is_qsa(l)) {
      const auto* la = a.layers[l].data();
      const auto* lb = b.layers[l].data();
      for (uint32_t p = 0; p < n; ++p) {
        double w = 1.0;
        for (int which = 0; which < 2; ++which) {
          const std::vector<float> x = kv_row(d, la, max_len, which, p), y = kv_row(d, lb, max_len, which, p);
          w = std::min(w, cos_f32(x.data(), y.data(), d.kv_n()));
        }
        add(w);
      }
      off = kv_layer_bytes(d, max_len) / 2;
      const size_t slot = rq::idx_key_slot_bytes(d);
      for (uint32_t blk = 0; blk < n / 4; ++blk) {   // the packed keys, unpacked, a cosine row a block
        std::vector<float> ka(d.idx_dim), kb(d.idx_dim);
        unpack_key(reinterpret_cast<const uint8_t*>(A + off) + blk * slot, d, ka.data());
        unpack_key(reinterpret_cast<const uint8_t*>(B + off) + blk * slot, d, kb.data());
        add(cos_f32(ka.data(), kb.data(), d.idx_dim));
      }
      off += size_t(max_len / d.idx_compress) * slot / 2;
      for (uint32_t k = 0; k < rq::kIdxTail; ++k) {   // the tail ring's raw keys, a cosine row a slot
        const uint16_t* ta = A + off + size_t(k) * d.idx_dim;
        const uint16_t* tb = B + off + size_t(k) * d.idx_dim;
        add(cos_bf16(ta, tb, d.idx_dim));
        for (uint32_t i = 0; i < d.idx_dim; ++i) {
          if (ta[i] == tb[i]) continue;
          ++c.tail_words_differ;
          const auto ord = [](uint16_t h) { return (h & 0x8000) ? -int(h & 0x7FFF) : int(h); };   // sign-magnitude
          c.tail_max_ulp = std::max(c.tail_max_ulp, uint32_t(std::abs(ord(ta[i]) - ord(tb[i]))));
        }
      }
      off += size_t(rq::kIdxTail) * d.idx_dim;
      if (first_qsa)
        for (double v : per) c.first_qsa_worst = std::min(c.first_qsa_worst, v);
      first_qsa = false;
    } else {
      const auto* sa = reinterpret_cast<const float*>(a.layers[l].data());
      const auto* sb = reinterpret_cast<const float*>(b.layers[l].data());
      const size_t head = size_t(d.gdn_head) * d.gdn_head;
      for (uint32_t h = 0; h < d.gdn_v_heads; ++h) add(cos_f32(sa + h * head, sb + h * head, head));
      off = rq::gdn_state_bytes_per_layer(d) / 2;
      for (uint32_t s = 0; s < rq::kConvRing; ++s)
        add(cos_bf16(A + off + size_t(s) * d.conv_rows(), B + off + size_t(s) * d.conv_rows(), d.conv_rows()));
      off += rq::conv_ring_bytes_per_layer(d) / 2;
    }
    if (l == d.ple_layer) {   // the PLE state: the id ring (exact), the conv ring (per slot)
      const auto* pa = reinterpret_cast<const uint8_t*>(A + off);
      const auto* pb = reinterpret_cast<const uint8_t*>(B + off);
      c.rings_exact = c.rings_exact && std::memcmp(pa, pb, rq::kPleRing * 4) == 0;
      const auto* ca = reinterpret_cast<const uint16_t*>(pa + rq::kPleConvOff);
      const auto* cb = reinterpret_cast<const uint16_t*>(pb + rq::kPleConvOff);
      for (uint32_t s = 0; s < rq::kPleRing; ++s) add(cos_bf16(ca + size_t(s) * d.hc_n(), cb + size_t(s) * d.hc_n(), d.hc_n()));
    }
    std::sort(per.begin(), per.end());
    c.layer_worst.push_back(per.empty() ? 1.0 : per.front());
    c.layer_median.push_back(per.empty() ? 1.0 : per[per.size() / 2]);
  }
  std::sort(all.begin(), all.end());
  c.median = all[all.size() / 2];
  c.p01 = all[all.size() / 100];
  return c;
}
// Where two snapshots differ, per layer and region (rows / blocks / slots / heads): the count and the first index - the
// diagnosis of a failed bitwise comparison.
void print_diffs(const model::Qwen4ExpDesc& d, const Snap& a, const Snap& b, uint32_t max_len) {
  const auto region = [](const char* what, uint32_t l, const uint8_t* A, const uint8_t* B, size_t unit, size_t units) {
    size_t n = 0, first = 0;
    for (size_t u = 0; u < units; ++u)
      if (std::memcmp(A + u * unit, B + u * unit, unit) != 0 && n++ == 0) first = u;
    if (n) std::printf("   L%u %s: %zu of %zu differ, the first %zu\n", l, what, n, units, first);
  };
  for (uint32_t l = 0; l < d.layers; ++l) {
    const uint8_t* A = a.layers[l].data();
    const uint8_t* B = b.layers[l].data();
    size_t off = 0;
    if (d.is_qsa(l)) {
      const size_t row = rq::kv_row_bytes(d), srow = rq::kv_scale_row_bytes(d);
      region("K rows", l, A, B, row, max_len);
      region("V rows", l, A + size_t(max_len) * row, B + size_t(max_len) * row, row, max_len);
      off = size_t(max_len) * row * 2;
      if (srow) {
        region("K scales", l, A + off, B + off, srow, max_len);
        region("V scales", l, A + off + size_t(max_len) * srow, B + off + size_t(max_len) * srow, srow, max_len);
        off += size_t(max_len) * srow * 2;
      }
      region("indexer key blocks", l, A + off, B + off, rq::idx_key_slot_bytes(d), max_len / d.idx_compress);
      off += size_t(max_len / d.idx_compress) * rq::idx_key_slot_bytes(d);
      region("tail slots", l, A + off, B + off, size_t(d.idx_dim) * 2, rq::kIdxTail);
      off += size_t(rq::kIdxTail) * d.idx_dim * 2;
    } else {
      const size_t head = size_t(d.gdn_head) * d.gdn_head * 4;
      region("GDN state heads", l, A, B, head, d.gdn_v_heads);
      off = rq::gdn_state_bytes_per_layer(d);
      region("conv ring slots (live)", l, A + off, B + off, size_t(d.conv_rows()) * 2, rq::kConvRing);
      off += rq::conv_ring_bytes_per_layer(d);
    }
    if (l == d.ple_layer) {
      region("PLE id ring slots", l, A + off, B + off, 4, rq::kPleRing);
      region("PLE conv ring slots", l, A + off + rq::kPleConvOff, B + off + rq::kPleConvOff, size_t(d.hc_n()) * 2,
             rq::kPleRing);
    }
  }
  if (a.logits != b.logits || a.first_token != b.first_token || a.pos != b.pos)
    std::printf("   logits %s, first token %u / %u, pos %u / %u\n", a.logits == b.logits ? "equal" : "differ", a.first_token,
                b.first_token, a.pos, b.pos);
}

// The first QSA layer's worst row >= 0.994: the int4 Hadamard indexer's unpacked keys'
// code flips put the worst row at 0.995122 against decode's fill and 0.996388 across a split on the ours synthetic.
bool state_ok(const StateCmp& c) { return c.first_qsa_worst >= 0.994 && c.median >= 0.9998 && c.p01 >= 0.99; }
void print_layers(const StateCmp& c) {
  std::printf("   per layer (worst / median):");
  for (size_t l = 0; l < c.layer_worst.size(); ++l) std::printf(" L%zu %.6f/%.7f", l, c.layer_worst[l], c.layer_median[l]);
  std::printf("\n");
}

const uint32_t* pf_route(const std::vector<uint32_t>& r, uint32_t l, uint32_t row) {
  return r.data() + rq::pf_route_at(l) / 4 + size_t(row) * rq::kRouteWords;
}

// A fixed valid selection for the injected run: identity below the cut, else the LAST 512 complete blocks + the tail.
void inject_rows(uint32_t pos, uint32_t rows, uint32_t* lists) {
  for (uint32_t m = 0; m < rows; ++m) {
    uint32_t* row = lists + size_t(m) * rq::kListRow;
    const uint32_t p = pos + m, n = (p + 1) / 4;
    uint32_t at = 0;
    if (n <= 512) {
      for (uint32_t q = 0; q <= p; ++q) row[at++] = q;
    } else {
      for (uint32_t b = n - 512; b < n; ++b)
        for (uint32_t j = 0; j < 4; ++j) row[at++] = b * 4 + j;
      for (uint32_t q = n * 4; q <= p; ++q) row[at++] = q;
    }
    row[rq::kCountWord] = at;
  }
}

// Within 2x the control's cosine distance (A', header).
bool near_control(double x, double control) { return 1 - x <= 2 * (1 - control) + 1e-9; }

struct F32Judge {
  golden::Golden file;
  bool paired;
  q4judge::RelativeCounts counts;
  uint32_t rows, row0, experts;
  std::vector<double> route_pf, route_dec, sel_pf, sel_dec;
  F32Judge(const std::string& path, const model::Qwen4ExpDesc& d, const Ids& prompt, bool int8_head)
      : file(path), paired(file.has("prefill.logits")), rows(uint32_t(prompt.size() - ((prompt.size() - 1) / rq::kPfC) * rq::kPfC)),
        row0(uint32_t(prompt.size()) - rows), experts(d.experts),
        route_pf(d.layers), route_dec(d.layers), sel_pf(d.layers), sel_dec(d.layers) {
    if (!paired) std::fprintf(stderr, "f32 count judge requires a paired v2 dump with complete route audits\n");
    CHECK(paired);
    const int32_t* spec = file.i32("state.spec", 9);
    CHECK_EQ(spec[0], 2);   // staging and legacy files cannot bypass the complete count audit
    CHECK_EQ(spec[1], 1);   // fp32 compute, not a bf16 dump widened to f32
    CHECK_EQ(spec[2], int32_t(d.layers));
    CHECK_EQ(spec[3], int32_t(prompt.size()));
    CHECK_EQ(spec[4], int32_t(prompt.size() - rows));
    CHECK_EQ(spec[5], int32_t(kGen));
    CHECK_EQ(spec[6], int32_t(int8_head));
    CHECK_EQ(spec[7], 1);   // the engine's int8 PLE table
    CHECK_EQ(spec[8], int32_t(d.vocab_used));
    const int32_t* ids = file.i32("prompt.ids", prompt.size());
    for (size_t i = 0; i < prompt.size(); ++i) CHECK_EQ(ids[i], int32_t(prompt[i]));
    CHECK_EQ(file.dim("logits", 2, 0), uint64_t(kGen + 1));
    CHECK_EQ(file.dim("logits", 2, 1), uint64_t(d.vocab));
    const auto validate_logits = [&](const std::string& name) {
      const float* lg = file.f32(name, size_t(kGen + 1) * d.vocab);
      for (uint32_t j = 0; j <= kGen; ++j)
        CHECK(q4judge::finite_reference(lg + size_t(j) * d.vocab, d.vocab_used));
    };
    validate_logits("logits");
    const int32_t* tokens = file.i32("tokens", kGen);
    for (uint32_t j = 0; j < kGen; ++j) {
      CHECK(tokens[j] >= 0 && uint32_t(tokens[j]) < d.vocab_used);
      const auto r = golden::judge_row(file.f32("logits", size_t(kGen + 1) * d.vocab) + size_t(j) * d.vocab,
                                       d.vocab, d.vocab_used);
      CHECK_EQ(uint32_t(tokens[j]), r.top);
    }
    if (paired) {
      for (const std::string mode : {"prefill", "decode"}) {
        CHECK_EQ(file.dim(mode + ".logits", 2, 0), uint64_t(kGen + 1));
        CHECK_EQ(file.dim(mode + ".logits", 2, 1), uint64_t(d.vocab));
        validate_logits(mode + ".logits");
        const int32_t* capture = file.i32(mode + ".engine.trace.spec", 10);
        const std::array<int32_t, 10> want{1, int32_t(d.layers), int32_t(prompt.size()), int32_t(kGen),
            int32_t(rq::kPfC), int32_t(kMaxLen), int32_t(int8_head), 1, int32_t(d.vocab_used), int32_t(d.vocab)};
        CHECK(std::equal(want.begin(), want.end(), capture));
        CHECK_EQ(*file.i32(mode + ".engine.trace.path", 1), mode == "prefill" ? 1 : 0);
        uint64_t exact = 0, ties = 0, bad = 0;
        for (uint32_t l = 0; l < d.layers; ++l) {
          const std::string b = mode + ".route.";
          const std::string ls = ".L" + std::to_string(l);
          const size_t count = prompt.size() + kGen;
          const int32_t* verdict = file.i32(b + "judge" + ls, count);
          const float* span = file.f32(b + "span" + ls, count);
          const float* ulp = file.f32(b + "ulp" + ls, count);
          const float* cut = file.f32(b + "cut" + ls, count);
          for (size_t p = 0; p < count; ++p) {
            CHECK(verdict[p] >= 0 && verdict[p] <= 2);
            CHECK(std::isfinite(span[p]) && std::isfinite(cut[p]));
            CHECK_EQ(double(ulp[p]), golden::bf16_ulp_at(cut[p]));
            if (verdict[p] == 0) { CHECK_EQ(span[p], 0.0f); ++exact; }
            else if (verdict[p] == 1) { CHECK(span[p] <= ulp[p]); ++ties; }
            else {
              CHECK(span[p] >= ulp[p]);   // saved f32 span can round down to the exact boundary
              if (++bad <= 8) std::printf("   f32 %s route REJECT L%u row %zu: span %.9g > ulp %.9g\n",
                                          mode.c_str(), l, p, double(span[p]), double(ulp[p]));
            }
          }
        }
        std::printf("f32 %s route alignment: %llu exact, %llu accepted near-ties, %llu rejected%s\n", mode.c_str(),
                    (unsigned long long)exact, (unsigned long long)ties, (unsigned long long)bad,
                    bad ? " - state distances are not an aligned-path attribution" : "");
        (mode == "prefill" ? counts.prefill_rejected : counts.decode_rejected) = bad;
      }
    }
    std::printf("f32 judge: %s (%u layers, %zu cycled prompt ids, last %u rows)\n", path.c_str(), d.layers,
                prompt.size(), rows);
  }
  std::string key(const char* mode, const std::string& name) const { return paired ? std::string(mode) + "." + name : name; }
  void trace(const char* mode, uint32_t l, uint32_t pos, const uint32_t* actual) const {
    if (!paired) return;
    const std::string name = key(mode, "engine.route.ids.L" + std::to_string(l));
    CHECK_EQ(file.dim(name, 2, 0), uint64_t(row0 + rows + kGen));
    CHECK_EQ(file.dim(name, 2, 1), uint64_t(kq::kTopK));
    const int32_t* expected = file.i32(name, size_t(row0 + rows + kGen) * kq::kTopK) + size_t(pos) * kq::kTopK;
    for (uint32_t k = 0; k < kq::kTopK; ++k) CHECK_EQ(actual[k], uint32_t(expected[k]));
  }
  void report(uint32_t l, const char* kind, double p, double d) const {
    std::printf("   f32 L%u %-10s distance prefill %.9g / decode %.9g (x%.5g, diagnostic)\n", l, kind, p, d,
                q4judge::ratio(p, d));
  }
  // One complete state kind per layer, in the same layout on all three paths.
  void state(const model::Qwen4ExpDesc& d, const Snap& pf, const Snap& dec, uint32_t max_len) const {
    for (uint32_t l = 0; l < d.layers; ++l) {
      const uint8_t* p = pf.layers[l].data();
      const uint8_t* v = dec.layers[l].data();
      size_t off = 0;
      // kv: 0 / 1 - a QSA layer's K / V rows in the original basis (kv_values: the int8 form un-rotated)
      const auto compare = [&](const char* kind, size_t elems, bool fp32 = false, bool packed = false, int kv = -1) {
        const std::string key = "state.L" + std::to_string(l) + "." + kind;
        const float* pr = file.f32(this->key("prefill", key), elems);
        const float* dr = file.f32(this->key("decode", key), elems);
        CHECK(q4judge::finite_reference(pr, elems));
        CHECK(q4judge::finite_reference(dr, elems));
        std::vector<float> pk, dk;   // `packed`: the blocks' packed keys, unpacked; `kv`: the rows as floats
        if (kv >= 0) {
          pk = kv_values(d, p, max_len, kv, uint32_t(elems / d.kv_n()));
          dk = kv_values(d, v, max_len, kv, uint32_t(elems / d.kv_n()));
        } else if (packed) {
          pk.resize(elems);
          dk.resize(elems);
          for (size_t blk = 0; blk < elems / d.idx_dim; ++blk) {
            unpack_key(p + off + blk * rq::idx_key_slot_bytes(d), d, pk.data() + blk * d.idx_dim);
            unpack_key(v + off + blk * rq::idx_key_slot_bytes(d), d, dk.data() + blk * d.idx_dim);
          }
        }
        q4judge::Cosine pc, dc;
        for (size_t i = 0; i < elems; ++i) {
          const double pv = packed || kv >= 0 ? pk[i] : fp32 ? reinterpret_cast<const float*>(p + off)[i]
                                 : common::bf16_to_f32(reinterpret_cast<const uint16_t*>(p + off)[i]);
          const double dv = packed || kv >= 0 ? dk[i] : fp32 ? reinterpret_cast<const float*>(v + off)[i]
                                 : common::bf16_to_f32(reinterpret_cast<const uint16_t*>(v + off)[i]);
          pc.add(pv, pr[i]);
          dc.add(dv, dr[i]);
        }
        report(l, kind, pc.distance(), dc.distance());
      };
      if (d.is_qsa(l)) {
        compare("k", size_t(pf.pos) * d.kv_n(), false, false, 0);
        compare("v", size_t(pf.pos) * d.kv_n(), false, false, 1);
        off += kv_layer_bytes(d, max_len);
        compare("ckeys", size_t(pf.pos / d.idx_compress) * d.idx_dim, false, true);
        off += size_t(max_len / d.idx_compress) * rq::idx_key_slot_bytes(d);
        compare("tail", size_t(rq::kIdxTail) * d.idx_dim);
        off += size_t(rq::kIdxTail) * d.idx_dim * 2;
      } else {
        compare("gdn", rq::gdn_state_bytes_per_layer(d) / 4, true);
        off += rq::gdn_state_bytes_per_layer(d);
        compare("conv", rq::conv_ring_bytes_per_layer(d) / 2);
        off += rq::conv_ring_bytes_per_layer(d);
      }
      if (l == d.ple_layer) {
        const int32_t* ids = file.i32(key("prefill", "state.L" + std::to_string(l) + ".ple_ids"), rq::kPleRing);
        for (uint32_t j = 0; j < rq::kPleRing; ++j) {
          CHECK_EQ(reinterpret_cast<const uint32_t*>(p + off)[j], uint32_t(ids[j]));
          CHECK_EQ(reinterpret_cast<const uint32_t*>(v + off)[j], uint32_t(ids[j]));
        }
        off += rq::kPleConvOff;
        compare("ple", size_t(rq::kPleRing) * d.hc_n());
      }
    }
    q4judge::Cosine pc, dc;
    const float* pr = file.f32(key("prefill", "logits"), size_t(kGen + 1) * d.vocab);
    const float* dr = file.f32(key("decode", "logits"), size_t(kGen + 1) * d.vocab);
    for (uint32_t i = 0; i < d.vocab_used; ++i) {
      pc.add(pf.logits[i], pr[i]);
      dc.add(dec.logits[i], dr[i]);
    }
    report(d.layers, "logits", pc.distance(), dc.distance());
  }
  void routes(uint32_t l, uint32_t r, const uint32_t* pf, const uint32_t* dec) {
    for (const char* mode : {"prefill", "decode"}) {
      const std::string name = key(mode, "route.ids.L" + std::to_string(l));
      CHECK_EQ(file.dim(name, 2, 0), uint64_t(rows));
      CHECK_EQ(file.dim(name, 2, 1), uint64_t(kq::kTopK));
      const int32_t* ref = file.i32(name, size_t(rows) * kq::kTopK) + size_t(r) * kq::kTopK;
      std::array<uint32_t, kq::kTopK> ids{};
      for (uint32_t i = 0; i < kq::kTopK; ++i) { CHECK(ref[i] >= 0); ids[i] = uint32_t(ref[i]); }
      CHECK(q4judge::valid_set(ids.data(), ids.size(), experts));
      (mode[0] == 'p' ? route_pf[l] : route_dec[l]) += q4judge::set_distance(mode[0] == 'p' ? pf : dec, ids.data(), ids.size()) / rows;
    }
  }
  void selections(uint32_t l, uint32_t r, const uint32_t* pf, const uint32_t* dec) {
    const std::string name = "qsa.sel.L" + std::to_string(l);
    std::array<uint32_t, kq::kTopBlocks> p{}, d{};
    for (uint32_t i = 0; i < kq::kTopBlocks; ++i) {
      p[i] = pf[4 * i] / 4;
      d[i] = dec[4 * i] / 4;
    }
    for (const char* mode : {"prefill", "decode"}) {
      const std::string k = key(mode, name);
      CHECK_EQ(file.dim(k, 2, 0), uint64_t(rows));
      CHECK_EQ(file.dim(k, 2, 1), uint64_t(kq::kTopBlocks));
      const int32_t* ref = file.i32(k, size_t(rows) * kq::kTopBlocks) + size_t(r) * kq::kTopBlocks;
      std::array<uint32_t, kq::kTopBlocks> ids{};
      for (uint32_t i = 0; i < kq::kTopBlocks; ++i) { CHECK(ref[i] >= 0); ids[i] = uint32_t(ref[i]); }
      CHECK(q4judge::valid_set(ids.data(), ids.size(), (row0 + r + 1) / 4));
      (mode[0] == 'p' ? sel_pf[l] : sel_dec[l]) += q4judge::set_distance(mode[0] == 'p' ? p.data() : d.data(), ids.data(), ids.size()) / rows;
    }
  }
  bool sets(const model::Qwen4ExpDesc& d) const {
    for (uint32_t l = 0; l < d.layers; ++l) {
      report(l, "routes", route_pf[l], route_dec[l]);
      if (d.is_qsa(l)) report(l, "selections", sel_pf[l], sel_dec[l]);
    }
    const bool ok = counts.routes_ok();
    std::printf("   f32 rejected-route count: prefill %llu / decode %llu (x%.5g, bar 1.2)%s\n",
                (unsigned long long)counts.prefill_rejected, (unsigned long long)counts.decode_rejected,
                q4judge::ratio(double(counts.prefill_rejected), double(counts.decode_rejected)),
                ok ? "" : "  ** FAIL **");
    return ok;
  }
  uint32_t tokens(rq::Qwen4ExpEngine& e, const char* path) const {
    const auto& d = e.model().desc;
    const int32_t* tok = file.i32("tokens", kGen);
    uint32_t accepted = 0, exact = 0;
    for (uint32_t j = 0; j < kGen; ++j) {
      const uint32_t id = e.control().cur_token[0];
      const float* ref = file.f32(key(path, "logits"), size_t(kGen + 1) * d.vocab) + size_t(j) * d.vocab;
      const auto jr = golden::judge_row(ref, d.vocab, d.vocab_used);
      const bool pass = jr.d.determined() ? id == jr.top : jr.d.contains(id);
      if (!pass) std::printf("   f32 %s row %u rejects id %u, top %u, gap %.4g bf16 ulp\n", path, j, id,
                             jr.top, (double(ref[jr.top]) - ref[id]) / jr.ulp);
      accepted += pass;
      exact += id == jr.top;
      e.ingest({uint32_t(tok[j])});
      if (paired) {
        const auto actual = e.read_routes();
        for (uint32_t l = 0; l < d.layers; ++l) trace(path, l, row0 + rows + j, actual.data() + size_t(l) * rq::kRouteWords);
      }
    }
    std::printf("6. f32 tokens %s: %u / %u accepted (one bf16 ulp), %u exact; teacher-forced on f32\n", path,
                accepted, kGen, exact);
    return accepted;
  }
};

int run_all(rq::Qwen4ExpEngine& e, const Ids& prompt, bool control_rule, F32Judge* judge) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  const uint32_t n = uint32_t(prompt.size());
  bool ok = true;

  // ---- 1. the walk and the plan --------------------------------------------------------------------------------
  e.prepare_prefill();
  const size_t l0 = e.prefill_launches();
  e.reset();
  e.prefill(prompt);
  size_t want = rq::kPrefillHeadLaunches;
  for (uint32_t p = 0; p < n; p += rq::kPfC)
    want += rq::prefill_chunk_launches(d, e.model().placement, p, std::min(rq::kPfC, n - p));
  CHECK_EQ(e.prefill_launches() - l0, want);
  CHECK_EQ(e.pos(), n);
  if (d.pf_int8)   // l0-int8: its walk state within pf_int8_bytes (the plan's bound)
    CHECK(e.memory_use().prefill_scratch <= rq::prefill_state(d, e.max_len()));
  else
    CHECK_EQ(e.memory_use().prefill_scratch, rq::prefill_state(d, e.max_len()));
  std::printf("1. walk: %zu launches for %u ids (chunks at 0 / 2048 / 4096: %zu / %zu / %zu) + %zu for the head; "
              "prefill scratch %.3f GB = the plan's\n%s\n", e.prefill_launches() - l0, n,
              rq::prefill_chunk_launches(d, e.model().placement, 0, rq::kPfC),
              rq::prefill_chunk_launches(d, e.model().placement, 2048, rq::kPfC),
              rq::prefill_chunk_launches(d, e.model().placement, 4096, n - 4096), rq::kPrefillHeadLaunches,
              rq::prefill_sizes(d, e.max_len()).total() / 1e9, e.memory_line().c_str());
  const Snap a = snap(e, true);
  const std::vector<float> pf_scores = e.read_prefill_last_qsa_scores();   // the last chunk's rows, the last QSA layer

  // ---- 2. determinism ----------------------------------------------------------------------------------------
  e.reset();
  e.prefill(prompt);
  const bool same = snap(e, true) == a;
  std::printf("2. F4: immediate twice %s\n", same ? "bitwise" : "DIFFERS");
  ok = ok && same;
  if (judge && judge->paired) {
    e.reset();
    for (uint32_t p = 0; p < n; p += rq::kPfC) {
      const uint32_t count = std::min(rq::kPfC, n - p);
      e.prefill(Ids(prompt.begin() + p, prompt.begin() + p + count));
      const auto actual = e.read_prefill_routes();
      for (uint32_t l = 0; l < d.layers; ++l)
        for (uint32_t r = 0; r < count; ++r) judge->trace("prefill", l, p + r, pf_route(actual, l, r));
    }
    CHECK(snap(e, true) == a);
    std::printf("   aligned capture: all %u prefill route rows match; chunk-call snapshot bitwise\n", n);
  }

  // ---- 3. chunking ------------------------------------------------------------------------------------------------
  StateCmp control;            // chunks of 16 against the default: A''s bars (header)
  double control_logits = 1;
  {
    e.reset();
    e.prefill(prompt, 64);
    const Snap s64 = snap(e, false);
    const bool c64 = s64.state_equal(a);
    if (!c64) print_diffs(d, a, s64, e.max_len());
    e.reset();
    e.prefill(prompt, 16);
    const Snap s16 = snap(e, false);
    const bool c16 = s16.state_equal(a);
    const StateCmp cmp = compare_state(d, a, s16, n, e.max_len());
    control = cmp;
    control_logits = cos_f32(a.logits.data(), s16.logits.data(), a.logits.size());
    std::printf("3. chunks of 64 vs %u: every layer's state, logits, first token %s; chunks of 16: %s (first QSA layer "
                "worst %.6f, median %.7f, p01 %.6f, logits cosine %.7f - the GDN's 64-row sub-chunks move with the chunk)\n",
                rq::kPfC, c64 ? "bitwise" : "DIFFER", c16 ? "bitwise" : "not bitwise", cmp.first_qsa_worst, cmp.median,
                cmp.p01, cos_f32(a.logits.data(), s16.logits.data(), a.logits.size()));
    ok = ok && c64;
  }

  // ---- 4 / 5. against decode's fill --------------------------------------------------------------------------------
  e.reset();
  const uint32_t lastd = n - ((n - 1) / rq::kPfC) * rq::kPfC;
  uint64_t rows = 0, exact = 0, near = 0, undet = 0, bad = 0, srows = 0, sexact = 0, snear = 0, sbad = 0;
  uint64_t swapped_max = 0, sprint = 0;
  double score_noise_max = 0, score_cos_min = 1, deficit_max = 0, deficit_ratio_max = 0;
  const uint32_t stride = e.max_len() / d.idx_compress;
  uint32_t last_qsa = d.layers;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) last_qsa = l;
  for (uint32_t p = 0; p < n; ++p) {
    e.ingest({prompt[p]});
    const auto dr = (p >= n - lastd || (judge && judge->paired)) ? e.read_routes() : std::vector<uint32_t>{};
    if (judge && judge->paired)
      for (uint32_t l = 0; l < d.layers; ++l) judge->trace("decode", l, p, dr.data() + size_t(l) * rq::kRouteWords);
    if (p < n - lastd) continue;
    const uint32_t r = p - (n - lastd);
    for (uint32_t l = 0; l < d.layers; ++l) {
      const uint32_t* drow = dr.data() + size_t(l) * rq::kRouteWords;
      const uint32_t* prow = pf_route(a.routes, l, r);
      if (judge) judge->routes(l, r, prow, drow);
      std::array<uint32_t, kq::kTopK> g{}, w{};   // (fixed arrays: gcc 15 flags the vector pair falsely, -Wfree-nonheap-object)
      std::copy_n(drow, kq::kTopK, g.begin());
      std::copy_n(prow, kq::kTopK, w.begin());
      std::sort(g.begin(), g.end());
      std::sort(w.begin(), w.end());
      ++rows;
      if (g == w) {
        ++exact;
        continue;
      }
      const float gap = bits(drow[kq::route::kP10]) - bits(drow[kq::route::kP11]);
      if (gap == 0.0f) ++undet;
      else if (gap <= kTieTol) ++near;
      else if (++bad <= 10) std::printf("   L%u row %u: expert sets differ beyond a near-tie (decode gap %.3e)\n", l, p, double(gap));
    }
    if (p > rq::kPfDenseLast) {   // the selections (rows with a cut)
      const std::vector<float> diag = e.read_selection_diag();
      const std::vector<float> dsc = e.read_last_qsa_scores();
      const uint32_t nblk = (p + 1) / 4;
      const float* psc = pf_scores.data() + size_t(r) * stride;
      double noise = 0;
      for (uint32_t b = 0; b < nblk; ++b) noise = std::max(noise, std::fabs(double(psc[b]) - dsc[b]));
      score_noise_max = std::max(score_noise_max, noise);
      const double row_cos = cos_f32(psc, dsc.data(), nblk);
      score_cos_min = std::min(score_cos_min, row_cos);
      for (uint32_t l = 0; l < d.layers; ++l) {
        if (!d.is_qsa(l)) continue;
        const uint32_t qi = d.qsa_before(l);
        const std::vector<uint32_t> ds = e.read_selection(l);
        const uint32_t* prow = a.sel[qi].data() + size_t(r) * rq::kListRow;
        if (judge) judge->selections(l, r, prow, ds.data());
        ++srows;
        const uint32_t cnt = ds.back();
        if (cnt == prow[rq::kCountWord] && std::equal(ds.begin(), ds.begin() + cnt, prow)) {
          ++sexact;
          continue;
        }
        const float T = diag[qi * 2], gap = T - diag[qi * 2 + 1];
        // the blocks prefill took that decode did not (the lists are ascending blocks x 4, then the tail)
        std::vector<uint32_t> pb, db;
        for (uint32_t k = 0; k < kq::kTopBlocks; ++k) {
          pb.push_back(prow[4 * k] / 4);
          db.push_back(ds[4 * k] / 4);
        }
        std::vector<uint32_t> in;
        std::set_difference(pb.begin(), pb.end(), db.begin(), db.end(), std::back_inserter(in));
        swapped_max = std::max<uint64_t>(swapped_max, in.size());
        double deficit = 0;
        if (l == last_qsa) {   // decode's scores of the swapped-in blocks against its cut
          for (uint32_t b : in) deficit = std::max(deficit, double(T) - dsc[b]);
          deficit_max = std::max(deficit_max, deficit);
          if (noise > 0) deficit_ratio_max = std::max(deficit_ratio_max, deficit / noise);
          if (++sprint <= 6)
            std::printf("   QSA L%u row %u: %zu block(s) swapped, decode gap %.3e, cut %.4f, deficit %.3e, row score noise "
                        "%.3e\n", l, p, in.size(), double(gap), double(T), deficit, noise);
        }
        // The last QSA layer (its scores are readable on both sides): a rounding swap when the row's scores agree to
        // the state bar (cosine >= kScoreCos) and every block prefill took instead is within twice the row's largest
        // score difference of decode's cut - both paths run the same select over their own scores, so a larger
        // deficit would be a wrong row or list, not rounding. Other QSA layers: decode's 512th - 513th gap rule.
        const bool rounding = l == last_qsa ? row_cos >= kScoreCos && deficit <= 2 * noise : gap <= kSelTol;
        if (rounding) ++snear;
        else if (++sbad <= 10) std::printf("   QSA L%u row %u: selection differs beyond a near-tie (gap %.3e)\n", l, p, double(gap));
      }
    }
  }
  const Snap dec = snap(e, false);
  const StateCmp sc = compare_state(d, a, dec, n, e.max_len());
  if (judge) judge->state(d, a, dec, e.max_len());
  const bool sok = (judge || (control_rule ? near_control(sc.first_qsa_worst, control.first_qsa_worst) &&
                                        near_control(sc.median, control.median) && near_control(sc.p01, control.p01)
                                  : state_ok(sc))) &&
                   sc.rings_exact;
  if (control_rule && !judge)
    std::printf("4. (A', a truncated checkpoint: the bars are 2x the chunk-16 control's distance - worst %.6f, median %.7f, "
                "p01 %.6f)\n", control.first_qsa_worst, control.median, control.p01);
  std::printf("4. prefill state vs decode's fill (%u positions x %u layers): first QSA layer's worst %.6f, median %.7f, p01 "
              "%.6f, %u rows < 0.99, worst %.4f (L%u); PLE id ring %s; tail rings %u words differ (max %u bf16 ulp)%s\n", n,
              d.layers, sc.first_qsa_worst, sc.median, sc.p01, sc.below99, sc.worst, sc.worst_layer,
              sc.rings_exact ? "bitwise" : "DIFFERS", sc.tail_words_differ, sc.tail_max_ulp,
              !sok ? "  ** FAIL **" : judge ? " (distances diagnostic)" : "");
  print_layers(sc);
  if (!sok) print_diffs(d, a, dec, e.max_len());
  std::printf("   the last QSA layer's block scores, prefill vs decode per row: cosine >= %.7f, max |diff| %.3e; selections: "
              "at most %llu block(s) swapped a row, decode's deficit of a swapped-in block <= %.3e (%.2f x the row's score "
              "noise)\n", score_cos_min, score_noise_max, (unsigned long long)swapped_max, deficit_max, deficit_ratio_max);
  std::printf("5. the last chunk's rows: routing %llu (row, layer) - %llu exact, %llu near-ties, %llu exact ties, %llu "
              "beyond; selections %llu (row, QSA layer) - %llu exact, %llu near-ties, %llu beyond%s\n",
              (unsigned long long)rows, (unsigned long long)exact, (unsigned long long)near, (unsigned long long)undet,
              (unsigned long long)bad, (unsigned long long)srows, (unsigned long long)sexact, (unsigned long long)snear,
              (unsigned long long)sbad, judge ? " (f32 distances below)" : bad == 0 && sbad == 0 ? "" : control_rule ? " (printed: A')" : "  ** FAIL **");
  const bool sets_ok = judge ? judge->sets(d) : control_rule || (bad == 0 && sbad == 0);
  ok = ok && sok && sets_ok;
  const double pf_dec_logits = cos_f32(a.logits.data(), dec.logits.data(), a.logits.size());

  // ---- 6. tokens, rule ----------------------------------------------------------------------------------
  if (judge) {
    judge->counts.decode_accepted = judge->tokens(e, "decode");
    e.reset();
    e.prefill(prompt);
    judge->counts.prefill_accepted = judge->tokens(e, "prefill");
    const bool tokens_ok = judge->counts.tokens_ok();
    std::printf("   f32 accepted-token count: prefill %u >= decode %u%s\n", judge->counts.prefill_accepted,
                judge->counts.decode_accepted, tokens_ok ? "" : "  ** FAIL **");
    ok = ok && judge->counts.passes();
  } else {
  std::vector<uint32_t> dtok(kGen);
  std::vector<bool> determined(kGen);
  for (uint32_t j = 0; j < kGen; ++j) {   // decode side: the state after ingest(prompt) is still there
    const std::vector<float> lg = e.read_logits();
    std::vector<float> s(lg.begin(), lg.begin() + d.vocab_used);
    std::partial_sort(s.begin(), s.begin() + 2, s.end(), std::greater<float>());
    const float ulp = std::fabs(common::bf16_to_f32(uint16_t(common::f32_to_bf16(s[0]) + 1)) - s[0]);
    determined[j] = s[0] - s[1] >= ulp;
    dtok[j] = e.control().cur_token[0];
    e.ingest({dtok[j]});
  }
  uint32_t agree = 0, det = 0, det_agree = 0;
  e.reset();
  e.prefill(prompt);
  for (uint32_t j = 0; j < kGen; ++j) {
    const uint32_t got = e.control().cur_token[0];
    agree += got == dtok[j];
    if (determined[j]) {
      ++det;
      det_agree += got == dtok[j];
    }
    e.ingest({dtok[j]});   // teacher-forced on decode's token
  }
  if (control_rule) {
    const bool lok = near_control(pf_dec_logits, control_logits);
    std::printf("6. tokens: %u / %u agree; %u / %u determined rows agree (printed: A'); the last logits, prefill vs decode, "
                "cosine %.7f against the chunk-16 control's %.7f%s\n", agree, kGen, det_agree, det, pf_dec_logits,
                control_logits, lok ? "" : "  ** FAIL **");
    ok = ok && lok;
  } else {
    std::printf("6. tokens: %u / %u agree; %u / %u determined rows agree%s\n", agree, kGen, det_agree, det,
                det_agree == det ? "" : "  ** FAIL **");
    ok = ok && det_agree == det;
  }

  }
  // ---- 7. the injected run: chunked == whole -------------------------------------------------------------------------
  {
    e.set_prefill_injector([](uint32_t, uint32_t pos, uint32_t rws, uint32_t* lists) { inject_rows(pos, rws, lists); });
    e.set_injected_selection(true);
    e.reset();
    e.prefill(prompt);
    const Snap w = snap(e, false);
    e.reset();
    e.prefill(prompt, 64);
    const Snap w64 = snap(e, false);
    const bool inj_ok = w64.state_equal(w);
    if (!inj_ok) print_diffs(d, w, w64, e.max_len());
    e.set_injected_selection(false);
    std::printf("7. the injected selection (the last 512 blocks + the tail): chunks of 64 == one call %s\n",
                inj_ok ? "bitwise" : "DIFFER");
    ok = ok && inj_ok;
  }
  return ok ? 0 : 1;
}

int run_split(rq::Qwen4ExpEngine& e, const Ids& prompt) {
  const model::Qwen4ExpDesc& d = e.model().desc;
  const uint32_t n = uint32_t(prompt.size());
  e.reset();
  e.prefill(prompt);
  const Snap whole = snap(e, false);
  bool ok = true;
  for (uint32_t s : {64u, 2048u, 2051u, 4097u}) {
    e.reset();
    e.prefill(Ids(prompt.begin(), prompt.begin() + s));
    e.prefill(Ids(prompt.begin() + s, prompt.end()));
    const Snap two = snap(e, false);
    const bool bitwise = two.state_equal(whole);
    const StateCmp c = compare_state(d, whole, two, n, e.max_len());
    const double lc = cos_f32(whole.logits.data(), two.logits.data(), whole.logits.size());
    const bool pass = s % 64 == 0 ? bitwise : (lc >= 0.9995 && state_ok(c));
    std::printf("split at %u: %s (logits cosine %.7f, state first QSA layer worst %.6f, median %.7f, p01 %.6f)%s\n", s,
                bitwise ? "bitwise" : "not bitwise", lc, c.first_qsa_worst, c.median, c.p01, pass ? "" : "  ** FAIL **");
    if (!bitwise && s % 64 == 0) print_diffs(d, whole, two, e.max_len());
    ok = ok && pass;
  }
  return ok ? 0 : 1;
}

int run_wide(const std::string& snap_dir, qwen4exp_rig::Options o, const Ids& prompt) {
  const uint32_t n = uint32_t(prompt.size()), last = n - rq::kPfCWide;   // the last chunk's rows either way (404)
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::build(rig, snap_dir, o);   // the 2048-row scratch
  rig.eng->reset();
  rig.eng->prefill(prompt);
  const Snap narrow = snap(*rig.eng, false);
  const std::vector<uint32_t> nr = rig.eng->read_prefill_routes();
  o.pf_rows = rq::kPfCWide;
  o.hc_slabs = true;   // the slabs made at load against the narrow run's unpacked a chunk: bitwise
  qwen4exp_rig::build(rig, snap_dir, o);
  rq::Qwen4ExpEngine& e = *rig.eng;
  const model::Qwen4ExpDesc& d = e.model().desc;
  e.prepare_prefill();
  const size_t l0 = e.prefill_launches();
  e.reset();
  e.prefill(prompt);   // chunks of 4096 and 404
  // the 4096-row chunk's two slab launches a hyper-connection read from the slabs made at load (the 404-row one's not)
  CHECK_EQ(e.prefill_launches() - l0, rq::prefill_chunk_launches(d, e.model().placement, 0, rq::kPfCWide) +
                                          rq::prefill_chunk_launches(d, e.model().placement, rq::kPfCWide, last) +
                                          rq::kPrefillHeadLaunches - rq::hc_slab_plan(d, 0, d.layers).launches);
  const size_t planned = rq::prefill_state(d, e.max_len(), rq::kPfCWide) + rq::hc_slab_plan(d, 0, d.layers).bytes;
  if (d.pf_int8)
    CHECK(e.memory_use().prefill_scratch <= planned);
  else
    CHECK_EQ(e.memory_use().prefill_scratch, planned);
  const Snap wide = snap(e, false);
  const std::vector<uint32_t> wr = e.read_prefill_routes();
  e.reset();
  e.prefill(prompt, rq::kPfC);
  const Snap wide2048 = snap(e, false);
  bool routes = true;
  for (uint32_t l = 0; l < d.layers; ++l)
    routes = routes && std::equal(nr.begin() + rq::pf_route_at(l) / 4,
                                  nr.begin() + rq::pf_route_at(l) / 4 + size_t(last) * rq::kRouteWords,
                                  wr.begin() + rq::pf_route_at(l, rq::kPfCWide) / 4);
  const bool same_scratch = wide.state_equal(wide2048), cross = wide.state_equal(narrow);
  std::printf("wide: the 4096-row scratch %.3f GB (the 2048-row %.3f), %zu launches for a 4096-row chunk at 0; chunks of 4096 "
              "vs 2048 on it: %s; vs the 2048-row scratch's run: %s, the last chunk's route rows %s\n",
              rq::prefill_sizes(d, e.max_len(), rq::kPfCWide).total() / 1e9, rq::prefill_sizes(d, e.max_len()).total() / 1e9,
              rq::prefill_chunk_launches(d, e.model().placement, 0, rq::kPfCWide), same_scratch ? "bitwise" : "DIFFER",
              cross ? "bitwise" : "DIFFER", routes ? "bitwise" : "DIFFER");
  if (!same_scratch) print_diffs(d, wide2048, wide, e.max_len());
  if (!cross) print_diffs(d, narrow, wide, e.max_len());
  return same_scratch && cross && routes ? 0 : 1;
}

// ---- mode gdn: gdn_chunk_q4 against decode's gdn_step + prep_gated_head _SIG ---------------------------------------------
struct Band {
  double max_rel = 0, mean_rel = 0;
};
Band band(const std::vector<float>& got, const std::vector<float>& ref) {
  double rms = 0;
  for (float r : ref) rms += double(r) * r;
  rms = std::sqrt(rms / double(ref.size()));
  Band b;
  double sum = 0;
  for (size_t i = 0; i < ref.size(); ++i) {
    CHECK(std::isfinite(got[i]));
    const double r = std::fabs(double(got[i]) - ref[i]) / std::max(std::fabs(double(ref[i])), rms);
    b.max_rel = std::max(b.max_rel, r);
    sum += r;
  }
  b.mean_rel = sum / double(ref.size());
  return b;
}
std::vector<float> widen(const std::vector<uint16_t>& v) {
  std::vector<float> f(v.size());
  for (size_t i = 0; i < v.size(); ++i) f[i] = common::bf16_to_f32(v[i]);
  return f;
}

int run_gdn() {
  constexpr uint32_t P = 2048, QKVZ = 16384, AB = 128, H = 48, MIX = 48 * 128, CONV = 10240;
  const size_t small_bytes = loader::kQwen38Small.gdn_block_bytes, state_elems = size_t(H) * 128 * 128;
  l0::Context ctx(0);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  std::printf("qwen4exp_prefill_test gdn on %s (scan entry %s)\n", ctx.name().c_str(), runtime::prefill::gdn_scan_entry_name());
  // the long-memory fixture of gdn_chunk_test (negA in [-4, -1], dt_bias -4)
  std::mt19937 rng(0x21d);
  std::normal_distribution<float> q(0.0f, 0.5f), a(0.0f, 1.0f), conv(0.0f, 0.5f);
  std::uniform_real_distribution<float> negA(-4.0f, -1.0f), gw(0.5f, 1.5f);
  std::vector<float> qkvz(size_t(P) * QKVZ), ab(size_t(P) * AB, 0.0f), small(small_bytes / 4, 0.0f);
  for (float& v : qkvz) v = q(rng);
  for (uint32_t m = 0; m < P; ++m)
    for (uint32_t h = 0; h < 2 * H; ++h) ab[size_t(m) * AB + h] = a(rng);
  for (size_t i = 0; i < size_t(CONV) * 4; ++i) small[i] = conv(rng);
  for (uint32_t h = 0; h < H; ++h) {
    small[loader::kQwen38Small.gdn_off_nega / 4 + h] = negA(rng);
    small[loader::kQwen38Small.gdn_off_dtbias / 4 + h] = -4.0f;
  }
  uint16_t* gwp = reinterpret_cast<uint16_t*>(small.data()) + loader::kQwen38Small.gdn_off_gated_norm / 2;
  for (uint32_t i = 0; i < 128; ++i) gwp[i] = common::f32_to_bf16(gw(rng));
  const auto up = [&](const void* p, size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.copy(m.ptr(), p, bytes);
    return m;
  };
  l0::Mem dq = up(qkvz.data(), qkvz.size() * 4), da = up(ab.data(), ab.size() * 4), ds = up(small.data(), small_bytes);
  l0::Mem st(ctx, l0::MemKind::Device, state_elems * 4), rg(ctx, l0::MemKind::Device, size_t(rq::kConvRing) * CONV * 2),
      y(ctx, l0::MemKind::Device, size_t(P) * MIX * 2);
  const rq::GdnScratchSizes gs = rq::gdn_scratch_sizes(rq::kPfC);
  l0::Mem scratch(ctx, l0::MemKind::Device, gs.total());
  const auto chunked = [&](uint32_t width, std::vector<float>& state, std::vector<uint16_t>& ring, std::vector<uint16_t>& ys) {
    imm.fill(st.ptr(), 0u, st.size());
    imm.fill(rg.ptr(), 0u, rg.size());
    ys.assign(size_t(P) * MIX, 0);
    for (uint32_t p = 0; p < P; p += width) {
      rq::GdnChunkBuffers b;
      b.qkvz = dq.as<float>() + size_t(p) * QKVZ;
      b.ab = da.as<float>() + size_t(p) * AB;
      b.state = st.as<float>();
      b.ring = rg.as<uint16_t>();
      b.small = ds.ptr();
      b.gated_norm_off = loader::kQwen38Small.gdn_off_gated_norm;
      b.y = y.as<uint16_t>();
      uint8_t* base = static_cast<uint8_t*>(scratch.ptr());
      size_t off = 0;
      b.xb = base + off; off += gs.xb;
      b.seed = base + off; off += gs.seed;
      b.g = base + off; off += gs.g;
      b.beta = base + off; off += gs.beta;
      b.A = base + off; off += gs.A;
      b.A2 = base + off; off += gs.A2;
      b.w = base + off; off += gs.w;
      b.u = base + off; off += gs.u;
      b.o = base + off;
      cx.reset_launches();
      rq::gdn_chunk_q4(cx, kc, b, p, std::min(width, P - p));
      CHECK_EQ(cx.launches(), rq::gdn_chunk_q4_launches());
      cx.wait();
      imm.copy(ys.data() + size_t(p) * MIX, y.ptr(), size_t(std::min(width, P - p)) * MIX * 2);
    }
    state.resize(state_elems);
    ring.resize(size_t(rq::kConvRing) * CONV);
    imm.copy(state.data(), st.ptr(), st.size());
    imm.copy(ring.data(), rg.ptr(), rg.size());
  };
  std::vector<float> s_one, s_64;
  std::vector<uint16_t> r_one, r_64, y_one, y_64;
  chunked(rq::kPfC, s_one, r_one, y_one);
  chunked(64, s_64, r_64, y_64);
  const bool bit = s_one == s_64 && r_one == r_64 && y_one == y_64;
  // the device oracle: decode's gdn_step_M1 + prep_gated_head_M1_SIG, 2048 times
  std::vector<float> dev_state(state_elems);
  std::vector<uint16_t> dev_y(size_t(P) * MIX);
  {
    l0::Mem ctrl(ctx, l0::MemKind::Shared, sizeof(runtime::Control));
    l0::Mem o1(ctx, l0::MemKind::Device, size_t(MIX) * 4), y1(ctx, l0::MemKind::Device, size_t(MIX) * 2);
    imm.fill(st.ptr(), 0u, st.size());
    imm.fill(rg.ptr(), 0u, rg.size());
    runtime::Control* c = ctrl.as<runtime::Control>();
    *c = runtime::Control{};
    c->n_active = 1;
    l0::Module m_gdn(ctx, kernels::path(kq::gdn_variant(1)));
    l0::Kernel k_gdn = m_gdn.kernel("gdn_step");
    l0::Module m_gh(ctx, kernels::path(kq::gated_head_q4_variant(1)));
    l0::Kernel k_gh = m_gh.kernel("prep_gated_head");
    const void* gw_dev = static_cast<const uint8_t*>(ds.ptr()) + loader::kQwen38Small.gdn_off_gated_norm;
    for (uint32_t p = 0; p < P; ++p) {
      c->pos = p;
      const void* qrow = dq.as<float>() + size_t(p) * QKVZ;
      const void* arow = da.as<float>() + size_t(p) * AB;
      cx.launch(k_gdn, H, 4, 1,
                {runtime::prefill::PtrArg(ctrl.ptr()), runtime::prefill::PtrArg(qrow), runtime::prefill::PtrArg(arow),
                 runtime::prefill::PtrArg(ds.ptr()), runtime::prefill::PtrArg(rg.ptr()), runtime::prefill::PtrArg(st.ptr()),
                 runtime::prefill::PtrArg(o1.ptr())});
      cx.launch(k_gh, H, 1, 1,
                {runtime::prefill::PtrArg(qrow), runtime::prefill::PtrArg(o1.ptr()), runtime::prefill::PtrArg(gw_dev),
                 runtime::prefill::PtrArg(y1.ptr())});
      cx.wait();
      imm.copy(dev_y.data() + size_t(p) * MIX, y1.ptr(), size_t(MIX) * 2);
    }
    imm.copy(dev_state.data(), st.ptr(), st.size());
  }
  const Band bs = band(s_one, dev_state), by = band(widen(y_one), widen(dev_y));
  std::printf("gdn: 2048 in one call vs 32 x 64: state, ring, y %s; vs decode's gdn_step + prep_gated_head _SIG x 2048 "
              "(the self-consistency oracle): state max rel %.3e mean %.3e, y max rel %.3e mean %.3e (tripwire 2.5e-1)\n",
              bit ? "bitwise" : "DIFFER", bs.max_rel, bs.mean_rel, by.max_rel, by.mean_rel);
  return bit && bs.max_rel < 2.5e-1 && by.max_rel < 2.5e-1 ? 0 : 1;
}

// ---- mode gdn-pb: the qkv||z partials as bf16 (pf_gemm_T0_B16, the front / head _PB) against the fp32 partials --------
// At one card's heads (16 / 48) and a tensor-parallel card's (8 / 24), the walk's form (a||b at pitch 256, the
// _AB256 gate): x [2048][2560] times the qkv||z slabs by gemm_l0 into fp32 partials and into bf16 ones - every word
// rne of its fp32 sum - then gdn_chunk_q4 over each, in one call and as 1100 + 948 rows (the 2D block read past a
// chunk's last row, the second chunk's seed from the ring): state, ring and y BITWISE.
int run_gdn_pb() {
  constexpr uint32_t P = 2048, K = 2560, NS = 1024, AB = kq::kPfAbPitch;
  l0::Context ctx(0);
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  runtime::prefill::Context cx(ctx);
  runtime::prefill::KernelCache kc(ctx);
  std::printf("qwen4exp_prefill_test gdn-pb on %s\n", ctx.name().c_str());
  const auto up = [&](const void* p, size_t bytes) {
    l0::Mem m(ctx, l0::MemKind::Device, bytes);
    imm.copy(m.ptr(), p, bytes);
    return m;
  };
  std::mt19937 rng(0x8b16);
  std::normal_distribution<float> xn(0.0f, 1.0f), wn(0.0f, 0.5f / std::sqrt(float(K))), a(0.0f, 1.0f), conv(0.0f, 0.5f);
  std::uniform_real_distribution<float> negA(-4.0f, -1.0f), gw(0.5f, 1.5f);
  std::vector<uint16_t> x(size_t(P) * K);
  for (uint16_t& v : x) v = common::f32_to_bf16(xn(rng));
  l0::Mem dx = up(x.data(), x.size() * 2);
  const rq::GdnScratchSizes gs = rq::gdn_scratch_sizes(rq::kPfC);
  l0::Mem scratch(ctx, l0::MemKind::Device, gs.total());
  bool ok = true;
  for (const uint32_t hk : {16u, kq::kTpGdnK}) {
    const uint32_t hv = hk == 16 ? kq::kGdnHeads : kq::kTpGdnV;
    const uint32_t conv_n = (2 * hk + hv) * 128, qkvz_n = conv_n + hv * 128, mix = hv * 128;
    const loader::SmallLayout sl = loader::make_small_layout(K, conv_n, hv);
    std::vector<uint16_t> w(size_t(qkvz_n) * K);   // the slabs, [qkvz_n / 1024][K][1024]
    for (uint16_t& v : w) v = common::f32_to_bf16(wn(rng));
    std::vector<float> ab(size_t(P) * AB, 0.0f), small(sl.gdn_block_bytes / 4, 0.0f);
    for (uint32_t m = 0; m < P; ++m)
      for (uint32_t h = 0; h < 2 * hv; ++h) ab[size_t(m) * AB + h] = a(rng);
    for (size_t i = 0; i < size_t(conv_n) * 4; ++i) small[i] = conv(rng);
    for (uint32_t h = 0; h < hv; ++h) {
      small[sl.gdn_off_nega / 4 + h] = negA(rng);
      small[sl.gdn_off_dtbias / 4 + h] = -4.0f;
    }
    uint16_t* gwp = reinterpret_cast<uint16_t*>(small.data()) + sl.gdn_off_gated_norm / 2;
    for (uint32_t i = 0; i < 128; ++i) gwp[i] = common::f32_to_bf16(gw(rng));
    l0::Mem dw = up(w.data(), w.size() * 2), da = up(ab.data(), ab.size() * 4), ds = up(small.data(), sl.gdn_block_bytes);
    l0::Mem c32(ctx, l0::MemKind::Device, size_t(P) * qkvz_n * 4), c16(ctx, l0::MemKind::Device, size_t(P) * qkvz_n * 2);
    for (uint32_t n0 = 0; n0 < qkvz_n; n0 += NS) {
      const runtime::prefill::GemmBatch gb{P, K, NS, 1, K, NS, qkvz_n, 0, 0, 0};
      const uint16_t* B = dw.as<uint16_t>() + size_t(n0) * K;
      runtime::prefill::gemm_l0(cx, kc, gb, dx.as<uint16_t>(), B, c32.as<float>() + n0, false);
      runtime::prefill::gemm_l0(cx, kc, gb, dx.as<uint16_t>(), B, reinterpret_cast<float*>(c16.as<uint16_t>() + n0), false,
                                false, /*bf16_c=*/true);
    }
    cx.wait();
    std::vector<float> h32(size_t(P) * qkvz_n);
    std::vector<uint16_t> h16(size_t(P) * qkvz_n);
    imm.copy(h32.data(), c32.ptr(), h32.size() * 4);
    imm.copy(h16.data(), c16.ptr(), h16.size() * 2);
    size_t dc = 0;
    for (size_t i = 0; i < h16.size(); ++i) dc += h16[i] != common::f32_to_bf16(h32[i]);
    std::printf("gdn-pb %u / %u heads: pf_gemm_T0_B16 vs rne(pf_gemm_T0) over [%u][%u]: %zu differing words\n", hk, hv, P,
                qkvz_n, dc);
    ok = ok && dc == 0;
    l0::Mem st(ctx, l0::MemKind::Device, size_t(hv) * 128 * 128 * 4),
        rg(ctx, l0::MemKind::Device, size_t(rq::kConvRing) * conv_n * 2), y(ctx, l0::MemKind::Device, size_t(P) * mix * 2);
    struct Out {
      std::vector<uint8_t> state, ring, y;
    };
    const auto chunked = [&](bool bf16, uint32_t width) {
      imm.fill(st.ptr(), 0u, st.size());
      imm.fill(rg.ptr(), 0u, rg.size());
      Out o;
      o.y.assign(size_t(P) * mix * 2, 0);
      for (uint32_t p = 0; p < P; p += width) {
        const uint32_t C = std::min(width, P - p);
        rq::GdnChunkBuffers b;
        b.k_heads = hk;
        b.v_heads = hv;
        b.qkvz = bf16 ? static_cast<const void*>(c16.as<uint16_t>() + size_t(p) * qkvz_n)
                      : static_cast<const void*>(c32.as<float>() + size_t(p) * qkvz_n);
        b.qkvz_bf16 = bf16;
        b.ab = da.as<float>() + size_t(p) * AB;
        b.ab_pitch = AB;
        b.state = st.as<float>();
        b.ring = rg.as<uint16_t>();
        b.small = ds.ptr();
        b.gated_norm_off = sl.gdn_off_gated_norm;
        b.y = y.as<uint16_t>();
        uint8_t* base = static_cast<uint8_t*>(scratch.ptr());
        size_t off = 0;
        b.xb = base + off; off += gs.xb;
        b.seed = base + off; off += gs.seed;
        b.g = base + off; off += gs.g;
        b.beta = base + off; off += gs.beta;
        b.A = base + off; off += gs.A;
        b.A2 = base + off; off += gs.A2;
        b.w = base + off; off += gs.w;
        b.u = base + off; off += gs.u;
        b.o = base + off;
        rq::gdn_chunk_q4(cx, kc, b, p, C);
        cx.wait();
        imm.copy(o.y.data() + size_t(p) * mix * 2, y.ptr(), size_t(C) * mix * 2);
      }
      o.state.resize(st.size());
      o.ring.resize(rg.size());
      imm.copy(o.state.data(), st.ptr(), st.size());
      imm.copy(o.ring.data(), rg.ptr(), rg.size());
      return o;
    };
    const auto differ = [](const std::vector<uint8_t>& u, const std::vector<uint8_t>& v) {
      size_t n = 0;
      for (size_t i = 0; i < u.size(); ++i) n += u[i] != v[i];
      return n;
    };
    for (const uint32_t width : {P, 1100u}) {
      const Out f = chunked(false, width), b = chunked(true, width);
      const size_t ds_ = differ(f.state, b.state), dr = differ(f.ring, b.ring), dy = differ(f.y, b.y);
      std::printf("gdn-pb %u / %u heads, chunks of %u: bf16 partials (_PB) vs fp32: state %zu, ring %zu, y %zu differing "
                  "bytes (of %zu, %zu, %zu)\n",
                  hk, hv, width, ds_, dr, dy, f.state.size(), f.ring.size(), f.y.size());
      ok = ok && ds_ == 0 && dr == 0 && dy == 0;
    }
  }
  std::printf("qwen4exp_prefill_test gdn-pb %s\n", ok ? "OK (bitwise)" : "FAILED");
  return ok ? 0 : 1;
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 3) {
    std::fprintf(stderr, "usage: %s <checkpoint> <ids> [all|split|wide|gdn|gdn-pb] [int8] [kv8] [l0-int8] [layers:N] [judge:<file>] [dump-routes:<file> [dump-chunks:N]]\n",
                 argv[0]);
    return 2;
  }
  std::string mode = "all";
  std::string judge_path;
  std::string dump_path;   // dump-routes:<file> - route dump (no gate runs)
  uint32_t dump_chunks = 2;   // dump-chunks:<n> - the dump's prompt, n chunks of kPfC
  qwen4exp_rig::Options o;
  o.max_len = kMaxLen;
  o.timeout_ms = 60000;
  for (int i = 3; i < argc; ++i) {
    const std::string a = argv[i];
    if (a == "all" || a == "split" || a == "wide" || a == "gdn" || a == "gdn-pb") mode = a;
    else if (a == "int8") o.int8_head = true;
    else if (a == "kv8") o.kv8 = true;
    else if (a == "l0-int8") o.pf_int8 = true;
    else if (a.rfind("layers:", 0) == 0) o.layers = uint32_t(std::strtoul(a.c_str() + 7, nullptr, 10));
    else if (a.rfind("judge:", 0) == 0) judge_path = a.substr(6);
    else if (a.rfind("dump-routes:", 0) == 0) dump_path = a.substr(12);
    else if (a.rfind("dump-chunks:", 0) == 0) dump_chunks = uint32_t(std::strtoul(a.c_str() + 12, nullptr, 10));
    else {
      std::fprintf(stderr, "qwen4exp_prefill_test: unknown argument %s\n", a.c_str());
      return 2;
    }
  }
  if (mode == "gdn") return run_gdn();
  if (mode == "gdn-pb") return run_gdn_pb();
  std::string why;
  const std::string snap_dir = qwen4exp_rig::qwen4exp_snapshot(argv[1], &why);
  if (snap_dir.empty()) {
    std::printf("SKIP: %s (the synthetic checkpoint: qwen4exp_oracle.sh synth-ckpt; our export and its PLE file)\n", why.c_str());
    return 77;
  }
  const Ids src = qwen4exp_rig::read_ids(argv[2], 248320);
  if (src.empty()) {
    std::printf("SKIP: no ids in %s\n", argv[2]);
    return 77;
  }
  Ids prompt(kN);
  for (uint32_t i = 0; i < kN; ++i) prompt[i] = src[i % src.size()];
  if (mode == "wide") {
    const int rc = run_wide(snap_dir, o, prompt);
    std::puts(rc == 0 ? "qwen4exp_prefill_test OK" : "qwen4exp_prefill_test FAILED");
    return rc;
  }
  if (!dump_path.empty()) o.max_len = std::max(o.max_len, dump_chunks * rq::kPfC);
  qwen4exp_rig::Rig rig;
  qwen4exp_rig::build(rig, snap_dir, o);
  std::printf("%s: %u layers, %s dense, flash attention, max_len %u; prompt %u ids\n",
              snap_dir.c_str(), rig.eng->model().desc.layers, model::q4_form_name(rig.eng->model().desc.forms.dense),
              rig.eng->max_len(), kN);
  if (!dump_path.empty()) {
    // every layer's route rows after a prefill of the first dump_chunks chunks of the ids (kPfC each), for
    // probe_moe_prefill / probe_fn_tp_moe: "B70ROUTE", u32 version 1, layers, tokens, words (32), then
    // [layers][tokens][32] u32
    auto& e = *rig.eng;
    const uint32_t L = e.model().desc.layers, n2 = dump_chunks * rq::kPfC;
    CHECK(src.size() >= n2);
    std::vector<uint32_t> rows(size_t(L) * n2 * rq::kRouteWords);
    e.reset();
    for (uint32_t c0 = 0; c0 < n2; c0 += rq::kPfC) {
      e.prefill(Ids(src.begin() + c0, src.begin() + c0 + rq::kPfC));
      const std::vector<uint32_t> r = e.read_prefill_routes();
      for (uint32_t l = 0; l < L; ++l)
        std::memcpy(rows.data() + (size_t(l) * n2 + c0) * rq::kRouteWords, r.data() + rq::pf_route_at(l) / 4,
                    size_t(rq::kPfC) * rq::kRouteWords * 4);
    }
    std::FILE* f = std::fopen(dump_path.c_str(), "wb");
    CHECK(f != nullptr);
    const uint32_t hdr[4] = {1, L, n2, rq::kRouteWords};
    CHECK(std::fwrite("B70ROUTE", 1, 8, f) == 8 && std::fwrite(hdr, 4, 4, f) == 4 &&
          std::fwrite(rows.data(), 4, rows.size(), f) == rows.size());
    std::fclose(f);
    const std::vector<float> lg = e.read_logits();   // and the last row's logits (an A/B compares both bitwise)
    std::FILE* fl = std::fopen((dump_path + ".logits").c_str(), "wb");
    CHECK(fl != nullptr && std::fwrite(lg.data(), 4, lg.size(), fl) == lg.size());
    std::fclose(fl);
    std::printf("dump-routes: %u layers x %u tokens (chunks of %u) -> %s\n", L, n2, rq::kPfC, dump_path.c_str());
    return 0;
  }
  std::unique_ptr<F32Judge> judge;
  if (!judge_path.empty()) {
    if (golden::exists(judge_path)) judge = std::make_unique<F32Judge>(judge_path, rig.eng->model().desc, prompt,
                                                                  rig.eng->model().int8_head);
    else std::printf("f32 judge absent (%s): A' applies\n", judge_path.c_str());
  }
  const int rc = mode == "split" ? run_split(*rig.eng, prompt) : run_all(*rig.eng, prompt, o.layers != 0, judge.get());
  std::puts(rc == 0 ? "qwen4exp_prefill_test OK" : "qwen4exp_prefill_test FAILED");
  return rc;
}
