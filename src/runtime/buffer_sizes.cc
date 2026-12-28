#include "runtime/buffer_sizes.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>
#include "kernels/batch_kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/shape_suffix.h"
#include "runtime/control.h"

// Every size here is derived from `model::Qwen35` (the shared head dims and
// vocab), the model descriptor (layer counts, intermediate, the GEMV
// table; hidden, the head counts and their derived widths) and `max_len`; the only
// literals are element sizes and the two shapes the kernels fix rather than
// the model (the attention partial's `+2` and argmax's chunk), both named.
// Sizes that disagree with the kernels are silent corruption on token 2 -
// tests/runtime/buffers_test.cc pins the totals with the arithmetic spelled
// out, so a change has to be argued for there. (Moved from buffers.cc unchanged by
// the max_len auto amendment: the constructors there allocate what these return.)
namespace runtime {
namespace {
using Q = model::Qwen35;

constexpr size_t kBf16 = 2, kFp32 = 4;

// the per-model widths are the descriptor's - desc.gdn_conv_dim() (GDN
// conv1d channels, 10240 on Qwen3.8), desc.gdn_value_dim() and desc.fa_value_dim()
// (6144 each on Qwen3.8), desc.hidden (5120), the head counts.

// `x` holds three things - prep's normed hidden row (K = hidden), the
// MTP head's two concatenated pre-fc norms ([M][2 x hidden], capture.cc's X stride)
// and SiLU(gate) x up ([M][intermediate]) - so it is the widest of them. On
// Qwen3.8 the MLP is (17408 > 10240), which is the size it
// has.
uint32_t x_width(const model::ModelDesc& d) { return std::max(d.intermediate, 2 * d.hidden); }
// Prefill's `mixer_out` is the out_proj / o_proj input (GDN value dim, FA value
// dim) AND, on the fused-SiLU path, the normed [C][hidden] rows (step.cc): 6144
// on Qwen3.8 (both value dims).
uint32_t mixer_width(const model::ModelDesc& d) {
  return std::max({d.gdn_value_dim(), d.fa_value_dim(), d.hidden});
}


// attn_decode writes a running (m, l) pair plus the head accumulator for each
// (q head, KV block, token); attn_reduce combines them.
constexpr uint32_t kAttnPartStride = Q::kFaHeadDim + 2;  // 258

// argmax_stage1 gives one work-group 1024 logits and writes one (max, index)
// pair per group.
constexpr uint32_t kArgmaxChunk = 1024;
constexpr uint32_t kArgmaxGroups = (Q::kVocab + kArgmaxChunk - 1) / kArgmaxChunk;  // 243

// `partials` is the S-split accumulator every int4 GEMV writes before its prep
// kernel sums it. It is the conservative max-S x max-N rectangle over the int4
// rows of the model table (Qwen3.8: [S_max=8][8][34816]), not the max of
// S*N: one buffer has to fit whichever row is running. The bf16 rows are
// excluded because they do not use it - a||b writes ab_out, lm_head writes
// logits directly.
//
// `rows` is DecodeScratch::kM for decode. The prefill path passes its own
// chunk width and **S = 1**: split-K exists to buy hardware
// threads at M = 1, and at M = C the M tile axis already saturates the grid,
// so an [S][C][N] rectangle at S = 8 would be 1.14 TB at C = 2048 for nothing.
size_t max_int4_n(const model::ModelDesc& desc) {
  uint32_t max_n = 0;
  for (uint32_t i = 0; i < static_cast<uint32_t>(model::LinearId::kCount); ++i) {
    const model::FusedLinear& fl = desc.linear(static_cast<model::LinearId>(i));
    if (fl.kind != model::WeightKind::Int4) continue;
    if (fl.shape.N > max_n) max_n = fl.shape.N;
  }
  return max_n;
}

size_t partials_bytes(const model::ModelDesc& desc, uint32_t rows) {
  uint32_t max_s = 1;
  for (uint32_t i = 0; i < static_cast<uint32_t>(model::LinearId::kCount); ++i) {
    const model::FusedLinear& fl = desc.linear(static_cast<model::LinearId>(i));
    if (fl.kind != model::WeightKind::Int4) continue;
    if (fl.shape.S > max_s) max_s = fl.shape.S;
  }
  return size_t{max_s} * rows * max_int4_n(desc) * kFp32;
}

// One GDN state slot: fp32 [gdn_layers][v-heads][128 k][128 v] (150.99 MB on Qwen3.8).
size_t gdn_state_bytes(const model::ModelDesc& desc) {
  return size_t{desc.gdn_layers} * desc.gdn_v_heads * Q::kGdnHeadDim * Q::kGdnHeadDim * kFp32;
}
}  // namespace

KvCache default_kv_cache() {
  const char* v = std::getenv("B70_KV_CACHE");
  if (v == nullptr || *v == '\0') return kDefaultKvCache;
  return parse_kv_cache(v);
}

KvCache parse_kv_cache(const char* v) {
  if (std::strcmp(v, "bf16") == 0) return KvCache::Bf16;
  if (std::strcmp(v, "int8") == 0) return KvCache::Int8;
  throw std::runtime_error(std::string("--kv-cache / B70_KV_CACHE ") + v +
                           ": expected bf16 or int8");
}

const char* kv_cache_name(KvCache kv) { return kv == KvCache::Int4 ? "int4" : kv == KvCache::Int8 ? "int8" : "bf16"; }

KvLayer KvLayout::layer(void* k_base, void* v_base, uint32_t l) const {
  auto at = [](void* base, size_t off) {
    return static_cast<void*>(static_cast<uint8_t*>(base) + off);
  };
  KvLayer r;
  r.k = at(k_base, rows_offset(l));
  r.v = at(v_base, rows_offset(l));
  if (form == KvCache::Int8) {
    r.ks = at(k_base, scales_offset(l));
    r.vs = at(v_base, scales_offset(l));
  }
  return r;
}

KvLayer KvLayout::at_base(KvLayer l, uint32_t base) const {
  if (base == 0) return l;
  auto at = [](void* p, size_t off) { return p ? static_cast<void*>(static_cast<uint8_t*>(p) + off) : nullptr; };
  l.k = at(l.k, size_t(base) * row_bytes());
  l.v = at(l.v, size_t(base) * row_bytes());
  l.ks = at(l.ks, size_t(base) * scale_row_bytes());
  l.vs = at(l.vs, size_t(base) * scale_row_bytes());
  return l;
}

// One K (or V) allocation of `layers` FA layers in the given form (KvLayout).
KvLayout kv_layout(uint32_t max_len, const model::ModelDesc& desc, uint32_t layers, KvCache kv) {
  KvLayout l;
  l.form = kv;
  l.max_len = max_len;
  l.kv_heads = desc.fa_kv_heads;
  l.head_dim = Q::kFaHeadDim;
  l.layers = layers;
  return l;
}

PersistentSizes PersistentDims::sizes(uint32_t max_len, const model::ModelDesc& desc,
                                      KvCache kv) {
  PersistentSizes s{};
  s.control = sizeof(Control);
  s.gdn_state = gdn_state_bytes(desc);
  s.conv_ring = size_t{desc.gdn_layers} * kConvRing * desc.gdn_conv_dim() * kBf16;
  // bf16 [fa_layers][max_len][kv-heads][256], or the int8 rows + fp16 scales.
  s.kv_k = kv_layout(max_len, desc, desc.fa_layers, kv).bytes();
  s.kv_v = s.kv_k;
  return s;
}

uint32_t DecodeScratchDims::rows(const model::ModelDesc& desc, bool mtp, KvCache kv, uint32_t seqs) {
  const bool qwen = desc.fa_q_heads == 24 && desc.fa_kv_heads == 4 && desc.gdn_layers == 48 &&
                    desc.gdn_k_heads == kernels::kRefGdnKHeads && desc.gdn_v_heads == kernels::kRefGdnVHeads;
  // the 16- and 32-row lists across sequences
  if (mtp && seqs > 1 && qwen) return kWideRowsM;
  return mtp && seqs == 1 && kv == KvCache::Bf16 && qwen ? kDeepM : kWideM;
}

DecodeScratchSizes DecodeScratchDims::sizes(uint32_t /*max_len*/, const model::ModelDesc& desc, uint32_t rows) {
  DecodeScratchSizes s{};
  s.resid = size_t{rows} * desc.hidden * kBf16;
  s.x = size_t{rows} * x_width(desc) * kBf16;
  s.partials = partials_bytes(desc, rows);
  s.ab_out = size_t{rows} * desc.shape(model::LinearId::AB).N * kFp32;
  // prep_res_fold's chunk sums-of-squares, one fp32 per (work-group,
  // token): 20 x 16 x 4 = 1280 B, one allocation reused by all 129 sites
  // because the list is in-order and each site's stage B consumes what its
  // own stage A wrote before the next site's stage A overwrites it.
  s.norm_sumsq = size_t{kNormGroups} * rows * kFp32;
  s.gdn_o = size_t{rows} * desc.gdn_value_dim() * kFp32;
  s.attn_q = size_t{rows} * desc.fa_value_dim() * kFp32;
  s.attn_gate = size_t{rows} * desc.fa_value_dim() * kFp32;
  // v2 never has more than kAttnV2Blocks per row, [q-heads][32][M][258], whatever max_len
  // is - 6.34 MB on Qwen3.8 (the removed v1 strided every block of the cache: 405.8 MB at
  // 131072).
  s.attn_part = size_t{desc.fa_q_heads} * kAttnV2Blocks * rows * kAttnPartStride * kFp32;
  s.attn_out = size_t{rows} * desc.fa_value_dim() * kBf16;
  s.logits = size_t{rows} * Q::kVocab * kFp32;
  s.argmax_part = size_t{rows} * kArgmaxGroups * 2 * kFp32;
  return s;
}

PrefillScratchSizes PrefillScratchDims::sizes(uint32_t max_len, const model::ModelDesc& desc,
                                              uint32_t chunk_cap) {
  check_prefill_chunk_cap(desc, chunk_cap);
  const uint32_t kC = chunk_cap;   // the rows of every per-chunk buffer below
  PrefillScratchSizes s{};
  s.ids = size_t{kC} * sizeof(uint32_t);
  s.resid = size_t{kC} * desc.hidden * kBf16;
  s.x = size_t{kC} * x_width(desc) * kBf16;
  // S = 1, so the rectangle is [C][max int4 N] and not
  // [S][C][N] - the sole reason a 2048-row chunk fits at all.
  s.partials = size_t{kC} * max_int4_n(desc) * kFp32;
  // Qwen3.8 on one card: the a||b's dense GEMM rows, fp32 [pad256(kC)][pf_route_slab_pitch(N)].
  s.ab_out = prefill_ab_on_gemm(desc)
                 ? size_t{kC + 255} / 256 * 256 * kernels::pf_route_slab_pitch(desc.shape(model::LinearId::AB).N) * kFp32
                 : size_t{kC} * desc.shape(model::LinearId::AB).N * kFp32;
  s.norm_sumsq = size_t{kNormGroups} * kC * kFp32;
  s.gdn_o = size_t{kC} * desc.gdn_value_dim() * kFp32;
  s.mixer_out = size_t{kC} * mixer_width(desc) * kBf16;
  // lm_head runs on the chunk's LAST position only, so one row.
  s.logits = size_t{Q::kVocab} * kFp32;
  s.argmax_part = size_t{kArgmaxGroups} * 2 * kFp32;
  s.gdn_xb = size_t{kC} * desc.gdn_conv_dim() * kBf16;
  s.gdn_seed = size_t{3} * desc.gdn_conv_dim() * kBf16;
  s.gdn_g = size_t{kC} * desc.gdn_v_heads * kFp32;
  s.gdn_beta = size_t{kC} * desc.gdn_v_heads * kFp32;
  s.gdn_A = size_t{kC / kGdnChunk} * desc.gdn_v_heads * kGdnChunk * kGdnChunk * kFp32;
  s.gdn_A2 = s.gdn_A;
  s.gdn_w = size_t{kC} * desc.gdn_value_dim() * kBf16;
  s.gdn_u = size_t{kC} * desc.gdn_value_dim() * kBf16;
  s.pf_q = size_t{kC} * desc.fa_value_dim() * kBf16;
  s.pf_attn = size_t{kC} * desc.fa_value_dim() * kBf16;
  s.pf_o = size_t{desc.fa_q_heads} * kC * Q::kFaHeadDim * kFp32;
  s.pf_rowsum = size_t{desc.fa_q_heads} * kC * kFp32;
  // The lazy buffers: the L0 slab [intermediate][1024] (one pf_gemm
  // slab of the widest K); the composed attention's S and P, [one GQA group][kC][max_len]
  // fp32 and bf16, int8 attention's exact raw K/V widening for one layer, and the split flash's partials.
  s.slab = size_t{desc.intermediate} * kernels::kPfSlabWidth * kBf16;
  s.pf_s = size_t{desc.fa_gqa()} * kC * max_len * kFp32;
  s.pf_p = size_t{desc.fa_gqa()} * kC * max_len * kBf16;
  // The int8 flash path's widening is built at Qwen3.8's heads and a tensor-parallel card's 12 / 2.
  // So is the split flash (prefill/attn.h flash_split_span): its unnormalised O [n][q-heads][c8][256], then m and l
  // [n][q-heads][c8] each, for the most spans a chunk at most max_len deep holds, (max_len - 1) / kFoldSpan + 1, at
  // kSplitMaxRows rows - Qwen3.8 one card 101 MB at 65536, 406 MB at 262144; a tp card half that.
  if ((desc.fa_q_heads == 24 && desc.fa_kv_heads == 4) || (desc.fa_q_heads == 12 && desc.fa_kv_heads == 2)) {
    s.kv8_raw = size_t{max_len} * desc.fa_kv_n() * kBf16 * 2;
    if (max_len != 0)
      s.pf_split = size_t{(max_len - 1) / kFoldSpan + 1} * desc.fa_q_heads * kSplitMaxRows * (Q::kFaHeadDim + 2) * kFp32;
  }
  return s;
}

MtpSizes MtpDims::sizes(uint32_t max_len, const model::ModelDesc& desc,
                       KvCache kv, uint32_t slots, uint32_t seqs, bool pending) {
  contract_assert(seqs <= SlotDims::kMaxTpSeqs);
  MtpSizes s{};
  s.hctl = sizeof(Control);
  // every further sequence's kSlots states after the first's slots - 1; none on the pending rows.
  if (!pending) s.gdn_spec = (size_t{slots - 1} + size_t{slots} * (seqs - 1)) * gdn_state_bytes(desc);
  s.kv_k = kv_layout(max_len, desc, 1, kv).bytes();   // the head's own (17th) KV layer
  s.kv_v = s.kv_k;
  s.hh = size_t{hh_rows(seqs)} * desc.hidden * kBf16;
  s.dh = size_t{desc.hidden} * kBf16;
  s.logits = size_t{kMaxK} * Q::kVocab * kFp32;
  return s;
}

MtpSizes MtpDims::tp_sizes(uint32_t max_len, const model::ModelDesc& card, const model::ModelDesc& head, KvCache kv,
                           uint32_t seqs) {
  // a tp card's lists keep every sequence's delta-net rows pending (TpEngine)
  MtpSizes s = sizes(max_len, card, kv, kSlots, seqs, true);
  s.kv_k = kv_layout(max_len, head, 1, kv).bytes();   // the head's layer at its own kv heads
  s.kv_v = s.kv_k;
  return s;
}

uint32_t MtpDims::hh_rows(uint32_t seqs) {
  const uint32_t one = DecodeScratchDims::kM + 1;
  // One sequence's rows reach the deep verify lists' 64 (the slots' layout keeps kM).
  return seqs <= 1 ? DecodeScratchDims::kDeepM + 1
                   : seqs * one + 2 * DecodeScratchDims::kWideRowsM + DecodeScratchDims::kM;
}

// --- SlotDims --------------------------------------------------------------------

namespace {
// runtime::BatchRowTable (batch_rows.h), and TreeRow (draft_tree.h) beside it: kWideRowsM rows of 32 B
constexpr size_t kCtl = sizeof(Control), kTable = size_t{DecodeScratchDims::kWideRowsM} * 32;
}  // namespace

SlotSizes SlotDims::sizes(const model::ModelDesc& desc, uint32_t seqs, bool mtp, uint32_t kv_pages) {
  SlotSizes s;
  if (seqs == 1 && kv_pages == 0) return s;
  const size_t more = seqs - 1;
  s.states = mtp ? 0 : more * gdn_state_bytes(desc);
  s.rings = more * PersistentDims::sizes(0, desc).conv_ring;
  s.controls = draft_table_at(seqs) + kTable;
  s.pages = size_t(kv_pages) * 4;
  return s;
}
// The controls block: [slot 1..seqs-1 Control][their head Control][rows][rows head][gather][draft head]
// [rows table][their trees' table][head table][draft table].
size_t SlotDims::control_at(uint32_t /*seqs*/, uint32_t seq) { return size_t(seq - 1) * kCtl; }
size_t SlotDims::head_control_at(uint32_t seqs, uint32_t seq) { return size_t(seqs - 1 + seq - 1) * kCtl; }
size_t SlotDims::rows_control_at(uint32_t seqs) { return size_t(2 * (seqs - 1)) * kCtl; }
size_t SlotDims::rows_head_control_at(uint32_t seqs) { return rows_control_at(seqs) + kCtl; }
size_t SlotDims::gather_control_at(uint32_t seqs) { return rows_control_at(seqs) + 2 * kCtl; }
size_t SlotDims::draft_control_at(uint32_t seqs) { return rows_control_at(seqs) + 3 * kCtl; }
size_t SlotDims::rows_table_at(uint32_t seqs) { return rows_control_at(seqs) + 4 * kCtl; }
size_t SlotDims::tree_table_at(uint32_t seqs) { return rows_table_at(seqs) + kTable; }
size_t SlotDims::head_table_at(uint32_t seqs) { return tree_table_at(seqs) + kTable; }
size_t SlotDims::draft_table_at(uint32_t seqs) { return head_table_at(seqs) + kTable; }

bool EngineDims::deferred(const model::ModelDesc& desc) {
  return desc.gdn_layers == 48 && desc.gdn_k_heads == kernels::kRefGdnKHeads &&
         desc.gdn_v_heads == kernels::kRefGdnVHeads;
}

EngineSizes EngineDims::sizes(const model::ModelDesc& desc, KvCache kv, uint32_t seqs, bool mtp,
                              bool drafter, bool debug_tap, size_t drafter_ring) {
  EngineSizes s;
  if (debug_tap) s.tap = size_t{desc.layers} * desc.hidden * kBf16;
  // The shapes kernels::gdn_defer_built names (engine.cc holds the parities equal to the kernels').
  const bool qwen = deferred(desc);
  // several sequences beside a drafter keep their committed rows pending (below), not in states. One sequence's
  // lists on the pending rows read no slot: what is left is save_state's staging (Engine::state_bytes), 0.224 GB with
  // DFlash 2 and 0.350 GB with DSpine in place of 1.057 GB.
  if (drafter && seqs == 1)
    s.df_slots = qwen ? gdn_state_bytes(desc) + PersistentDims::sizes(0, desc).conv_ring + drafter_ring
                      : TapVerifyDims::gdn_spec_bytes(desc);
  // every sequence's MTP lists on the pending rows read no GDN slot (MtpDims::sizes' `pending`): what is left of the
  // slots is one staging a mid-prompt snapshot shares - the GDN state, the conv ring and hh row 0
  // (Engine::state_bytes), then the head's KV row (K and V) that save_kv stages - 0.182 GB in place of 3 states a
  // sequence (0.453 GB one request, 1.812 GB four).
  if (mtp && qwen)
    s.snap_stage = gdn_state_bytes(desc) + PersistentDims::sizes(0, desc).conv_ring + size_t{desc.hidden} * kBf16 +
                   2 * kv_layout(1, desc, 1, kv).pos_bytes();
  if ((mtp || drafter) && desc.hidden == 5120 && desc.gdn_layers == 48) s.head_gate = 64;   // Qwen3.8
  // One sequence with a proposer; several with the MTP head or a drafter, each its
  // own pending rows (a lone request's verify lists the one-slot engine's), no deep lists.
  if (!(mtp || drafter)) return s;
  if (qwen) s.gdn_pend = size_t{seqs} * 2 * MtpDims::kGdnPendParity;
  if (seqs != 1) return s;
  if (qwen && mtp && kv == KvCache::Bf16) {
    s.gdn_x = gdn_state_bytes(desc);
    s.conv_x = size_t{desc.gdn_layers} * MtpDims::kGdnConvXLayer;
  }
  return s;
}

EnginePrefillSizes engine_prefill_sizes(const model::ModelDesc& desc, uint32_t chunk_cap, bool mtp, uint32_t n_taps) {
  EnginePrefillSizes s;
  const size_t row = size_t{desc.hidden} * kBf16;
  if (mtp)
    s.mtp_hid = mtp_prefill_hidden_bytes(desc, chunk_cap) + (kMaxPassParts - 1) * row;
  else
    s.head_rows = kMaxPassRuns * row;
  if (n_taps) s.df_taps = TapVerifyDims::prefill_taps_bytes(desc, n_taps, chunk_cap);
  return s;
}

size_t TapVerifyDims::gdn_spec_bytes(const model::ModelDesc& desc) {
  return size_t{kSlots - 1} * gdn_state_bytes(desc);
}

size_t TapVerifyDims::prefill_taps_bytes(const model::ModelDesc& desc, uint32_t n_taps, uint32_t chunk_cap) {
  check_prefill_chunk_cap(desc, chunk_cap);
  return size_t{chunk_cap} * n_taps * desc.hidden * kBf16;
}

std::vector<std::vector<uint32_t>> tap_sites(const model::ModelDesc& desc,
                                             const std::vector<uint32_t>& layers) {
  if (layers.empty()) throw std::invalid_argument("runtime::tap_sites: no tapped layer");
  std::vector<std::vector<uint32_t>> sites(size_t{desc.layers} + 1);
  for (size_t t = 0; t < layers.size(); ++t) {
    if (layers[t] >= desc.layers)
      throw std::invalid_argument("runtime::tap_sites: layer " + std::to_string(layers[t]) + " is not one of " +
                                  desc.name + "'s " + std::to_string(desc.layers));
    if (t > 0 && layers[t] <= layers[t - 1])
      throw std::invalid_argument("runtime::tap_sites: the tapped layers are not strictly ascending");
    sites[layers[t] + 1].push_back(static_cast<uint32_t>(t));
  }
  return sites;
}

size_t mtp_prefill_hidden_bytes(const model::ModelDesc& desc, uint32_t chunk_cap) {
  check_prefill_chunk_cap(desc, chunk_cap);
  return (size_t{chunk_cap} + 1) * desc.hidden * kBf16;
}

void check_prefill_chunk_cap(const model::ModelDesc& desc, uint32_t chunk_cap) {
  if (chunk_cap != PrefillScratchDims::kCDefault && chunk_cap != PrefillScratchDims::kCMax &&
      chunk_cap != PrefillScratchDims::kCLong && chunk_cap != PrefillScratchDims::kCHuge)
    throw std::invalid_argument("prefill chunk cap " + std::to_string(chunk_cap) + " is not 2048, 4096, 8192 or 16384");
  (void)desc;   // every model takes every cap
}

uint32_t prefill_chunk_cap_for(uint32_t chunk, const model::ModelDesc& desc) {
  if (chunk == 0) return 0;
  if (chunk > PrefillScratchDims::kCHuge)
    throw std::invalid_argument("--prefill-chunk " + std::to_string(chunk) + " exceeds the widest chunk, " +
                                std::to_string(PrefillScratchDims::kCHuge));
  const uint32_t cap = chunk > PrefillScratchDims::kCLong   ? PrefillScratchDims::kCHuge
                       : chunk > PrefillScratchDims::kCMax  ? PrefillScratchDims::kCLong
                       : chunk > PrefillScratchDims::kCDefault ? PrefillScratchDims::kCMax
                                                               : PrefillScratchDims::kCDefault;
  check_prefill_chunk_cap(desc, cap);
  return cap;
}

namespace {
uint32_t g_default_chunk_cap = PrefillScratchDims::kCDefault;   // moved only by testing::
}  // namespace

uint32_t default_prefill_chunk_cap() { return g_default_chunk_cap; }

namespace testing {
void set_default_prefill_chunk_cap(uint32_t cap) {
  if (cap != PrefillScratchDims::kCDefault && cap != PrefillScratchDims::kCMax)
    throw std::invalid_argument("runtime::testing::set_default_prefill_chunk_cap: " + std::to_string(cap) +
                                " is not a chunk cap (2048 or 4096)");
  g_default_chunk_cap = cap;
}
}  // namespace testing

Int8ScratchSizes int8_scratch_sizes(uint32_t max_k, uint32_t chunk_cap) {
  // 2048 / 4096: the one-card engine's chunk caps; 8192 / 16384: Flash-Next's wide prompt-pass scratches
  if (chunk_cap != 2048 && chunk_cap != 4096 && chunk_cap != 8192 && chunk_cap != 16384)
    throw std::invalid_argument("int8_scratch_sizes: chunk cap " + std::to_string(chunk_cap) +
                                " is not 2048, 4096, 8192 or 16384");
  Int8ScratchSizes s{};
  s.xq = size_t{chunk_cap} * max_k;                             // int8 [chunk_cap][max_k]
  s.xs = size_t{chunk_cap} * kFp32;                             // fp32 [chunk_cap]
  s.w8 = size_t{max_k / 4} * kernels::kPfSlabWidth * 4;         // u32 [max_k / 4][1024]
  return s;
}

size_t int8_scale_bytes(const model::ModelDesc& desc) {
  return int8_scale_bytes(desc, 0, desc.layers);
}

size_t int8_scale_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last) {
  size_t b = 0;
  for (const model::LayerDesc& ld : desc.layer_descs()) {
    if (ld.index < first || ld.index >= last) continue;
    for (const model::FusedLinear& fl : ld.linears)
      if (fl.kind == model::WeightKind::Int4) b += 2 * size_t{fl.shape.N} * kFp32;   // ws, 1/ws
  }
  return b;
}

uint32_t prefill_int8_max_k(const model::ModelDesc& desc) {
  return int8_padded_k(desc.intermediate);
}

bool prefill_gdn_bundle(const model::ModelDesc& desc) {
  const bool one = desc.gdn_k_heads == kernels::kRefGdnKHeads && desc.gdn_v_heads == kernels::kRefGdnVHeads;
  return one || (desc.gdn_k_heads * 2 == kernels::kRefGdnKHeads && desc.gdn_v_heads * 2 == kernels::kRefGdnVHeads);
}

bool prefill_ab_on_gemm(const model::ModelDesc& desc) {
  return prefill_gdn_bundle(desc);
}

size_t route_slab_bytes(const model::ModelDesc& desc, uint32_t first, uint32_t last) {
  if (!prefill_ab_on_gemm(desc)) return 0;
  const size_t ab = size_t{desc.hidden} * kernels::pf_route_slab_pitch(desc.shape(model::LinearId::AB).N) * kBf16;
  size_t b = 0;
  for (const model::LayerDesc& L : desc.layer_descs())
    if (L.index >= first && L.index < last && L.kind == model::LayerKind::GDN) b += ab;
  return b;
}

}  // namespace runtime
