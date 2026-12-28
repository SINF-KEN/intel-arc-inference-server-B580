#include "runtime/qwen4exp/qwen4exp_sizes.h"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <format>
#include <random>
#include <stdexcept>
#include <string_view>

#include "kernels/dflash_kernels.h"   // kTpVocabHalf
#include "runtime/prefill/fp32_operands.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "loader/qwen4exp_layout.h"
#include "runtime/control.h"
#include "runtime/kv_elastic.h"   // seg_pages
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/dflash/dflash_sizes.h"   // the drafter's buffers
#include "runtime/tp_protocol.h"   // tp::Layout (header-only)

namespace runtime::qwen4exp {
static_assert(kTpOutSlices == kernels::qwen4exp::kTpOutS, "the out crossing's landing holds the send-folded gemv's slices");
namespace {

constexpr size_t kLine = 64;   // an empty group's allocation
size_t line(size_t b) { return b ? b : kLine; }

// A sizes struct's members into the plan by their gpu_state groups.
template <class S>
void add_groups(DevicePlan& dp, const S& s) {
  dp.kv += gs::bytes(s, gs::Group::Kv);
  dp.state += gs::bytes(s, gs::Group::State);
  dp.scratch += gs::bytes(s, gs::Group::Scratch);
}

uint32_t count_qsa(const model::Qwen4ExpDesc& d, uint32_t first, uint32_t end) {
  uint32_t n = 0;
  for (uint32_t l = first; l < end; ++l) n += d.is_qsa(l) ? 1 : 0;
  return n;
}

std::string gb(size_t b) {
  std::string s;
  s = std::format("{:.3f} GB", double(b) / 1e9);
  return s;
}

}  // namespace

size_t gdn_state_bytes_per_layer(const model::Qwen4ExpDesc& d) {
  return size_t(d.gdn_v_heads) * d.gdn_head * d.gdn_head * 4;
}
size_t conv_ring_bytes_per_layer(const model::Qwen4ExpDesc& d) { return size_t(kConvRing) * d.conv_rows() * 2; }
size_t ple_state_bytes(const model::Qwen4ExpDesc& d) { return kPleConvOff + size_t(kPleRing) * d.hc_n() * 2; }

PersistentSizes persistent_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len) {
  const uint32_t qsa = count_qsa(d, 0, p.layers), gdn = p.layers - qsa;
  PersistentSizes s;
  s.control = sizeof(Control);
  // several requests: the K / V, scales and keys are the pool's (pool_sizes)
  const size_t own = pooled(d) ? 0 : qsa;
  s.kv = line(own * max_len * 2 * kv_row_bytes(d));
  s.kv_scale = line(own * max_len * 2 * kv_scale_row_bytes(d));
  s.idx_keys = line(own * (max_len / d.idx_compress) * idx_key_slot_bytes(d));
  s.idx_tail = line(size_t(qsa) * kIdxTail * d.idx_dim * 2);
  s.gdn_state = line(size_t(gdn) * gdn_state_bytes_per_layer(d));
  s.conv_ring = line(size_t(gdn) * conv_ring_bytes_per_layer(d));
  s.ple = line(d.has_ple() ? ple_state_bytes(d) : 0);
  return s;
}

size_t kv_bytes_per_pos(const model::Qwen4ExpDesc& d) {
  return size_t(d.qsa_before(d.layers)) *
         (size_t(2) * (kv_row_bytes(d) + kv_scale_row_bytes(d)) + idx_key_slot_bytes(d) / d.idx_compress);
}
size_t kv_row_bytes(const model::Qwen4ExpDesc& d) {
  return d.kv4 ? d.kv_n() / 2 : size_t(d.kv_n()) * (d.kv8 ? 1 : 2);
}
size_t kv_scale_row_bytes(const model::Qwen4ExpDesc& d) { return d.kv8 ? size_t(d.kv_heads) * 2 : 0; }
size_t idx_key_slot_bytes(const model::Qwen4ExpDesc& d) {
  return size_t(d.idx_dim) / 2 + 4 * (d.idx_dim / 64);   // the packed key: nibbles, then a group's fp32 scale a 64
                                                         // dims (q4_qsa.cl I4_KEY_BYTES: 72 at 128, 144 at 256)
}

size_t host_ple_bytes(const model::Qwen4ExpDesc& d, loader::Q4PleScale s) {
  if (!d.has_ple()) return 0;
  return loader::q4_ple_table_bytes(loader::q4_ple_primes(d.ple_base, d.ple_heads, 0), d.ple_dim, s);
}

// --- the decode list ----------------------------------------------------------------------------------
size_t partials_floats(const model::Qwen4ExpDesc& d, uint32_t rows) {
  size_t m = 0;
  for (model::Q4LinearId id : {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut, model::Q4LinearId::QsaQkvg,
                               model::Q4LinearId::QsaO}) {
    const model::Q4Linear l = d.linear(id);
    m = std::max(m, size_t(l.shape.S) * l.shape.N);
  }
  if (d.dense())   // the MLP's gate||up and down (the MTP head's bf16 rows write one slice of the same N)
    for (model::Q4LinearId id : {model::Q4LinearId::MlpGateUp, model::Q4LinearId::MlpDown}) {
      const model::Q4Linear l = d.linear(id);
      m = std::max(m, size_t(l.shape.S) * l.shape.N);
    }
  return m * rows;
}

ScratchSizes scratch_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  const size_t M = rows, qsa = std::max<uint32_t>(1u, d.qsa_before(d.layers));
  ScratchSizes s;
  s.H = M * d.hc_n() * 2;
  s.xn = M * d.hc_n() * 2;
  s.x = M * d.hidden * 2;
  s.partials = partials_floats(d, rows) * 4;
  s.down_f32 = M * d.hc_down_rows() * 4;
  s.inj = line(0);
  s.ab = M * model::Qwen4ExpDesc::kAbPaddedN * 4;
  s.gdn_o = M * d.gdn_v_heads * d.gdn_head * 4;
  s.idx_f32 = M * d.idx_n() * 4;
  s.idx_q = M * d.idx_heads * d.idx_dim * 4;
  s.scores = M * (max_len / d.idx_compress + kernels::qwen4exp::kSelCandRow) * 4;   // + the deep select's candidates
  s.list = qsa * M * kListRow * 4;
  s.diag = line(qsa * M * 2 * 4);
  s.attn_q = M * d.q_n() * 4;
  s.attn_gate = M * d.q_n() * 4;
  s.attn_part = size_t(d.q_heads) * kAttnTgt * M * kAttnPart * 4;
  s.attn_out = M * d.q_n() * 2;
  s.logits_r = M * d.router_n() * 4;
  s.routes = size_t(d.layers) * M * kRouteWords * 4;
  s.moe_h = d.dense() ? M * d.dense_inter * 2 : M * (d.top_k + 1) * d.moe_inter * 2;
  if (d.forms.any_int3()) s.moe_h += M * d.hidden * 2;   // the rotated gate||up input after the rows (x_rot_offset)
  s.y = M * d.hidden * 2;
  if (d.has_ple()) {   // a model without a PLE layer: none of its rows
    s.ple_e = M * d.ple_e() * 2;
    s.ple_kv = M * d.ple_kv_n() * 4;
    s.ple_ids = line(M * d.ple_heads * 8);
    s.ple_consts = line(size_t(kPleConsts) * 8);
  } else {   // one line each: a buffer is never allocated empty
    s.ple_e = s.ple_kv = s.ple_ids = s.ple_consts = line(0);
  }
  s.logits = M * d.vocab * 4;
  s.argmax_part = M * ((d.vocab + 1023) / 1024) * 2 * 4;
  return s;
}

size_t device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev,
                       bool injected) {
  model::validate(p, d);
  const size_t mlp = d.dense() ? 1 : 0;   // a dense MLP is one launch fewer than the MoE
  const size_t gdn = 15 - mlp, qsa = 20 - (injected ? 3 : 0) - mlp;
  size_t n = 0;
  if (dev == 0) n += 1;                                  // embed_gather
  for (uint32_t l = 0; l < p.layers; ++l) {
    n += d.is_qsa(l) ? qsa : gdn;
    if (l == d.ple_layer) n += 4;
  }
  if (dev + 1 == p.devices) n += 6;                      // the final mixer's 3, lm_head, argmax x 2
  return n;
}
size_t decode_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, bool injected) {
  size_t n = 0;
  for (uint32_t dev = 0; dev < p.devices; ++dev) n += device_launches(d, p, dev, injected);
  return n;
}

// --- the prefill chunk -----------------------------------------------------------------------------------
namespace {
constexpr uint32_t kPfHdrWords = (4 + 512 + 1 + 15) / 16 * 16;   // kernels::qwen4exp::pf_hdr::words()
}  // namespace

// phase 2: conv + l2norm in one launch; A / solve / W-U / A2 in one (pf_gdn_intra)
size_t gdn_chunk_q4_launches() { return kGdnChunkLaunches - 1 - 3; }
uint32_t gdn_call_rows(uint32_t v_heads) {
  return v_heads == 48 ? 256 : v_heads == 32 ? 512 : v_heads == 16 ? 1024 : kPfCMax;
}
size_t gdn_rows_launches(uint32_t v_heads, uint32_t C) {
  const uint32_t w = gdn_call_rows(v_heads);
  return gdn_chunk_q4_launches() * ((C + w - 1) / w);
}

GdnScratchSizes gdn_scratch_sizes(uint32_t C) {
  // Qwen3.8's GDN shape (the family's): 16 k / 48 v heads x 128, 10240 conv channels.
  constexpr uint32_t kVHeads = 48, kHd = 128, kConvDim = 10240;
  GdnScratchSizes s;
  const size_t nch = (C + kGdnChunk - 1) / kGdnChunk;
  s.xb = size_t(C) * kConvDim * 2;
  s.seed = size_t(3) * kConvDim * 2;
  s.g = size_t(C) * kVHeads * 4;
  s.beta = size_t(C) * kVHeads * 4;
  s.A2 = nch * kVHeads * kGdnChunk * kGdnChunk * 4;
  s.A = s.A2;
  s.w = size_t(C) * kVHeads * kHd * 2;
  s.u = s.w;
  s.o = size_t(C) * kVHeads * kHd * 4;
  return s;
}

GdnScratchSizes gdn_scratch_sizes(const model::Qwen4ExpDesc& d, uint32_t rows) {
  GdnScratchSizes s;
  if (d.gdn_v_heads == 0 || rows == 0) return s;
  const uint32_t C = std::min(rows, gdn_call_rows(d.gdn_v_heads));
  const size_t nch = (C + kGdnChunk - 1) / kGdnChunk;
  const size_t v_heads = d.gdn_v_heads, hd = d.gdn_head, conv_dim = d.conv_rows();
  s.xb = size_t(C) * conv_dim * 2;
  s.seed = size_t(3) * conv_dim * 2;
  s.g = size_t(C) * v_heads * 4;
  s.beta = size_t(C) * v_heads * 4;
  s.A = 0;   // pf_gdn_intra writes A2 directly; A is never read
  s.A2 = nch * v_heads * kGdnChunk * kGdnChunk * 4;
  s.w = size_t(C) * v_heads * hd * 2;
  s.u = s.w;
  s.o = size_t(C) * v_heads * hd * 4;
  return s;
}

uint32_t pf_tiles(const model::Qwen4ExpDesc& d, uint32_t C) {
  return (C * d.top_k + d.experts * (kPfTm - 1)) / kPfTm + (C + kPfTm - 1) / kPfTm;
}
uint32_t pf_items(const model::Qwen4ExpDesc& d, uint32_t C) {
  const uint32_t mi = kernels::pf_moe::kItemM;
  return (C * d.top_k + d.experts * (mi - 1)) / mi + (C + mi - 1) / mi;
}
// pf_items padded to a multiple of the int8 down's WGM: pf_moe_i8_dn pairs that many items a work-group (grid y
// items / WGM) and reads the padding, so the sort's ibound and the items buffer carry it (NONE items; the q4gemm
// launches read only the first pf_items).
uint32_t pf_items_padded(const model::Qwen4ExpDesc& d, uint32_t C) {
  const uint32_t ib = pf_items(d, C), wgm = kernels::qwen4exp::kPfMoeI8Wgm;
  return (ib + wgm - 1) / wgm * wgm;
}
size_t pf_block_gu_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.hidden) * 2 * d.moe_inter * 2; }
size_t pf_block_dn_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.moe_inter) * d.hidden * 2; }
uint32_t pf_batch_blocks_gu(const model::Qwen4ExpDesc& d) { return uint32_t(kPfBatchBytes / pf_block_gu_bytes(d)); }
uint32_t pf_batch_blocks_dn(const model::Qwen4ExpDesc& d) { return uint32_t(kPfBatchBytes / pf_block_dn_bytes(d)); }
uint32_t pf_batches_gu(const model::Qwen4ExpDesc& d) {
  const uint32_t per = pf_batch_blocks_gu(d);
  return (d.experts + 1 + per - 1) / per;
}
uint32_t pf_batches_dn(const model::Qwen4ExpDesc& d) {
  const uint32_t per = pf_batch_blocks_dn(d);
  return (d.experts + 1 + per - 1) / per;
}

PrefillSizes prefill_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  const size_t C = rows, T = pf_tiles(d, rows), R = T * kPfTm, qsa = std::max<uint32_t>(1u, d.qsa_before(d.layers));
  size_t pn = 0, kslab = 0;
  std::vector<model::Q4LinearId> ids = {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut,
                                        model::Q4LinearId::QsaQkvg, model::Q4LinearId::QsaO};
  if (d.dense()) ids.push_back(model::Q4LinearId::MlpDown);   // (gate||up writes h, not the partials)
  for (model::Q4LinearId id : ids) {
    const model::Q4Linear l = d.linear(id);
    pn = std::max<size_t>(pn, pf_ld(l.shape.N));
    kslab = std::max<size_t>(kslab, size_t(l.shape.K) * kPfSlab);
  }
  if (d.has_ple()) pn = std::max<size_t>(pn, pf_ld(d.ple_kv_n()));
  pn = std::max<size_t>(pn, size_t(d.hc) * d.hidden);   // the MTP head pass's fh rows (Qwen4-27B: past its linears)
  kslab = std::max<size_t>(kslab, size_t(d.hidden) * kPfSlab);                   // the indexer / PLE kv slabs
  kslab = std::max<size_t>(kslab, size_t(d.hc_n()) * pf_ld(d.hc_down_rows()));   // the HC down's one slab
  kslab = std::max<size_t>(kslab, size_t(2) * d.hc_low * d.hc_n());   // the HC up's (past 1024 rows)
  PrefillSizes s;
  s.ids = std::max(kPfDepth, kTpPfChunks) * C * 4;   // the chunks in flight (kPfDepth, tp's kTpPfChunks)
  s.H = C * d.hc_n() * 2;
  s.xn = C * d.hc_n() * 2;
  s.x = pf_x_rows(d, rows).bytes;
  s.down_f32 = C * pf_ld(d.hc_down_rows()) * 4;   // kernels::qwen4exp::pf_hc_down_ld: 512, 768 at q4d's 656 rows
  s.inj = C * d.hc * 4;
  s.partials = C * pn * 4;
  s.slab = kslab * 2;
  s.idx_f32 = C * pf_ld(d.idx_n()) * 4;
  s.idx_q = C * d.idx_heads * d.idx_dim * 4;
  s.scores = (C * (max_len / d.idx_compress) + std::min<size_t>(C, kernels::qwen4exp::kPfSelDeepRows) *
                                                    kernels::qwen4exp::kSelCandRow) * 4;   // + the deep select's
  s.lists = qsa * C * kListRow * 4;
  s.diag = qsa * C * 2 * 4;
  s.q16 = C * d.q_n() * 2;
  s.o = size_t(d.q_heads) * C * d.head_dim * 4;
  s.attn_out = C * d.q_n() * 2;
  s.ab = C * kernels::pf_route_slab_pitch(model::Qwen4ExpDesc::kAbPaddedN) * 4;   // the GEMM's rows, pitch 256
  s.gdn = line(gdn_scratch_sizes(d, rows).total());
  s.logits = C * kernels::pf_route_slab_pitch(d.router_n()) * 4;                  // ... and the router's, pitch 768
  s.routes = size_t(d.layers) * C * kRouteWords * 4;
  s.hdr = size_t(kPfHdrWords) * 4;
  s.tiles = T * 2 * 4;
  s.row_tok = R * 4;
  s.pair_row = line(C * d.top_k * 4);
  s.xg = std::max(R * d.hidden * 2, 2 * C * d.hc_n() * 2);   // also the PLE gate's gated / gn rows
  s.h = d.dense() ? C * d.dense_inter * 2 : R * d.moe_inter * 2;   // a dense MLP's h [C][I]
  // an int3 layer's SwiGLU rows fp32 under q4_int3 (the gate||up writes them, q4_rot_h_quant reads them)
  if (pf_fp32(d, prefill::kQ4Int3)) s.h = R * d.moe_inter * 4;
  s.y = C * d.hidden * 2;
  s.w = line(pf_block_gu_bytes(d));   // no chunk writes it; lent memory (lend_regions), the plan's bytes kept (a line without experts)
  s.ple_ids = line(C * d.ple_heads * 8);   // one line without a PLE layer
  s.cnt = line((C + 63) / 64 * d.experts * 4);
  s.items = size_t(pf_items_padded(d, rows)) * 16;
  return s;
}

bool pf_fp32(const model::Qwen4ExpDesc& d, uint32_t op, bool tp) {
  const bool by_default =
      !(tp && d.name == "qwen4-35b-a3b" && (op & (prefill::kQ4Head | prefill::kQ4Gate | prefill::kQ4ExpertH)));
  return d.pf_int8 && !d.dense() && (op != prefill::kQ4Int3 || d.forms.any_int3()) &&
         prefill::fp32_op(prefill::Fp32Op(op), by_default);
}

PfXRows pf_x_rows(const model::Qwen4ExpDesc& d, uint32_t rows) {
  const size_t R = rows, H = d.hidden;
  PfXRows x;
  x.bytes = R * H * 2;
  if (!pf_fp32(d, prefill::kQ4MixerX) && !pf_fp32(d, prefill::kQ4ExpertX) && !pf_fp32(d, prefill::kQ4Int3))
    return x;
  x.xf = x.bytes;
  x.q = x.xf + R * H * 4;
  x.s = x.q + R * std::max<size_t>(int8_padded_k(d.hidden), H);
  x.bytes = x.s + R * (H / 64) * 4;
  if (pf_fp32(d, prefill::kQ4Int3)) {
    x.qr = x.bytes;
    x.sr = x.qr + R * H;
    x.bytes = x.sr + R * (H / 64) * 4;
  }
  return x;
}

PfDevDeviceSizes pf_dev_sizes(const model::Qwen4ExpDesc& d, uint32_t rows, bool head) {
  PfDevDeviceSizes s;
  if (head) s.mtp_R = mtp_prefill_R_bytes(d, rows);
  return s;
}

bool pf_moe_aix(const model::Qwen4ExpDesc& d, uint32_t C) {
  return C >= kernels::pf_moe::kQ4AixMinRows && !kernels::qwen4exp::pf_moe_i8(d) &&
         ((d.experts == 256 && d.hidden == 2048 && d.moe_inter == 512) ||
          (d.experts == 512 && d.hidden == 2560 && d.moe_inter == 640) ||
          (d.experts == 256 && d.hidden == 2048 && d.moe_inter == 256));
}

bool pf_select_deep(uint32_t pos, uint32_t C) {
  return C <= kernels::qwen4exp::kPfSelDeepRows && (pos + C) / kernels::qwen4exp::kBlock >= kernels::qwen4exp::kSelDeep;
}

bool pf_q4_direct(const model::Qwen4ExpDesc& d, model::Q4LinearId id, uint32_t C) {
  const model::Q4Linear w = d.linear(id);
  const prefill::PfSmallTile* t = prefill::pf_q4_tile(C, false);
  return !d.pf_int8 && C <= kPfShortRows && t != nullptr && w.kind == model::WeightKind::Int4 && w.shape.layout == 0 &&
         w.shape.N % t->cols() == 0;
}

size_t prefill_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t pos,
                               uint32_t C, bool injected, bool mtp, bool fold_moe) {
  model::validate(p, d);
  const uint32_t dense = pf_dense_rows(pos, C), sparse = C - dense;
  const auto lin = [&](uint32_t N) { return size_t(2) * pf_slabs(N); };   // a slab kernel + pf_gemm per slab
  // an int4 linear: one pf_gemm_q4 where pf_q4_direct, else its slabs
  const auto lin4 = [&](model::Q4LinearId id, uint32_t N) { return pf_q4_direct(d, id, C) ? 1 : lin(N); };
  // the int4 dense linears in (qkv||z, q||gate||k||v): under l0-int8 one quantiser more (requant + pf_gemm_i8 a slab)
  const auto dense_lin = [&](model::Q4LinearId id, uint32_t N) { return lin4(id, N) + (d.pf_int8 ? 1 : 0); };
  // combine, the down slabs + pf_gemm, q4_hc_up_act, the up linear's hi||lo slabs + pf_gemm, q4_hc_up_fin (past
  // kPfSmallMaxRows rows one slab and the fin in the GEMM's epilogue)
  const size_t hc = 1 + lin(d.hc_down_rows()) + 1 + (C > prefill::kPfSmallMaxRows ? 2 : lin(d.hc_n()) + 1);
  // router, route, sort, gather, the batches' dequant + GEMM pairs, combine; the sort's three
  // launches, one fused GEMM a projection; the router and a||b are a slab re-lay + pf_gemm each (one
  // launch more than the GEMV)
  // A dense model: gate||up's slabs (pf_gemm with the SiLU epilogue) and down's (the int8 pass is not built for it).
  // (one card's int8 experts, and a q4m tp card's up to 1024 rows: the shared expert's bf16 down beside the int8 one)
  const bool shb = kernels::qwen4exp::pf_moe_i8_shared_bf16(d) ||
                   (kernels::qwen4exp::tp_pf_moe_i8_shared_bf16(d) && C <= prefill::kPfSmallMaxRows);
  const size_t moe = d.dense() ? lin(2 * d.dense_inter) + lin4(model::Q4LinearId::MlpDown, d.hidden) : 10 - (pf_moe_aix(d, C) ? 1 : 0) + (shb ? 1 : 0);
  // out_proj without a quantiser: under l0-int8 the GDN head writes its int8 rows (pf_gated_head_had)
  const size_t gdn =
      2 * hc + dense_lin(model::Q4LinearId::GdnQkvz, d.qkvz_n()) + 2 + gdn_rows_launches(d.gdn_v_heads, C) + lin4(model::Q4LinearId::GdnOut, d.linear(model::Q4LinearId::GdnOut).shape.N) + moe;
  // o_proj likewise: under l0-int8 the gate writes its int8 rows (pf_attn_gate_had)
  size_t qsa =
      2 * hc + dense_lin(model::Q4LinearId::QsaQkvg, d.qkvg_n()) + lin(d.idx_n()) + 3 + 1 + lin4(model::Q4LinearId::QsaO, d.linear(model::Q4LinearId::QsaO).shape.N) + moe;
  if (sparse > 0 && !injected) qsa += pf_select_deep(pos, C) ? 3 : 2;   // q4_qsa_score, the select's one or two
  if (dense > 0) qsa += 1;                        // pf_flash_attn
  if (sparse > 0) qsa += 1;                       // q4_pf_sparse_attn
  size_t n = 0;
  if (dev == 0) n += 1;                           // pf_embed_gather
  for (uint32_t l = 0; l < p.layers; ++l) {
    n += d.is_qsa(l) ? qsa : gdn;
    if (fold_moe && pf_fold_moe(d, l, p.layers)) --n;
    // an int3 layer (a tp card's): q4_rot_x and q4_rot_h, and the gather in place of the _AIX gate||up; under l0-int8
    // also the rotated rows' quantiser and pf_moe_i8_hquant, and no bf16 shared down
    // under q4_expert_x the experts' x quantiser (pf_moe_i8_quant) is the hyper-connection fin's epilogue: its
    // work-group holds a row's whole 64-column group
    if (pf_fp32(d, prefill::kQ4ExpertX) && kernels::qwen4exp::pf_moe_i8(d)) --n;
    // and under q4_int3 an int3 layer's four are two: q4_rot_x_quant rotates and quantises the fin's fp32 x (q4_rot_x
    // and the rotated rows' quantiser go), q4_rot_h_quant the SwiGLU's fp32 h (q4_rot_h and pf_moe_i8_hquant go)
    if (d.forms.int3(l))
      n += kernels::qwen4exp::pf_moe_i8(d) ? (pf_fp32(d, prefill::kQ4Int3) ? 2 : 4) - (shb ? 1 : 0)
                                           : 2 + (pf_moe_aix(d, C) ? 1 : 0);
    if (l == d.ple_layer) n += 1 + 1 + lin(d.ple_kv_n()) + 3;
  }
  if (mtp && dev + 1 == p.devices) n += mtp_prefill_launches(d, pos, C);   // the head's pass
  return n;
}
size_t prefill_chunk_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t pos, uint32_t C,
                              bool injected, bool mtp, bool fold_moe) {
  size_t n = 0;
  for (uint32_t dev = 0; dev < p.devices; ++dev) n += prefill_device_launches(d, p, dev, pos, C, injected, mtp, fold_moe);
  return n;
}
namespace {
constexpr model::Q4LinearId kMixerLinears[] = {model::Q4LinearId::GdnQkvz, model::Q4LinearId::GdnOut,
                                              model::Q4LinearId::QsaQkvg, model::Q4LinearId::QsaO};
}  // namespace
uint32_t pf_int8_max_k(const model::Qwen4ExpDesc& d) {
  uint32_t k = 0;
  for (model::Q4LinearId id : kMixerLinears) k = std::max(k, int8_padded_k(d.linear(id).shape.K));
  return k;
}
size_t pf_int8_bytes(const model::Qwen4ExpDesc& d, uint32_t rows) {
  if (!d.pf_int8) return 0;
  const Int8ScratchSizes sc = int8_scratch_sizes(pf_int8_max_k(d), rows);
  size_t b = sc.xq + sc.xs + sc.w8;
  std::vector<uint32_t> ks;
  for (model::Q4LinearId id : kMixerLinears) {
    const model::GemvShape sh = d.linear(id).shape;
    const bool qsa = id == model::Q4LinearId::QsaQkvg || id == model::Q4LinearId::QsaO;
    uint32_t layers = 0;
    for (uint32_t l = 0; l < d.layers; ++l) layers += d.is_qsa(l) == qsa;
    b += size_t(layers) * sh.N * 8;   // ws + inv, fp32
    const uint32_t kq = int8_padded_k(sh.K);
    if (std::find(ks.begin(), ks.end(), kq) == ks.end()) ks.push_back(kq);
  }
  for (uint32_t kq : ks) b += size_t(kq) * 4 + size_t(kq / 32) * 4;   // the signs, fp32 and bits
  return b;
}
size_t prefill_state(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  return prefill_sizes(d, max_len, rows).total() + pf_ring_bytes(d, 0) + pf_int8_bytes(d, rows);
}
size_t pf_ring_bytes(const model::Qwen4ExpDesc& d, size_t buffer) {
  return 2 * buffer + size_t(d.layers) * 2 * d.experts * 8;
}
size_t pf_ring_buffer(const model::Qwen4ExpDesc& card, uint32_t resident) {
  return size_t(card.experts - resident) * loader::q4_expert_bytes_max(card);
}

size_t dflash_plan_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows, uint32_t max_len,
                         loader::DraftFormat f, uint32_t rows) {
  return runtime::dflash::drafter_plan(d, target_hidden, head_rows, f, true).weights +
         runtime::dflash::sizes(d, target_hidden, head_rows, max_len, f, true, rows).total() +
         df_staging_bytes(target_hidden, uint32_t(d.taps.size()), d.max_window());
}

uint32_t df_draft_rows(const model::Qwen4ExpDesc& d, loader::DraftFormat f) {
  return d.seqs > 1 && rows_drafter(d) ? runtime::dflash::seqs_rows(f, true, d.seqs > kernels::dflash::kSeqs)
                                       : kernels::dflash::kM;
}

// a drafter session a request: every request of the pool has one (the buffers' row tables are sized for
// kernels::dflash::seqs_blocks blocks: past kSeqs kSeqsWide, past those kSeqsMost; a group of the drafter's sessions
// takes up to kSeqsWide)
static_assert(kMaxSeqsCard <= kernels::dflash::kSeqsWide, "a drafter session a request");
size_t dflash_seqs_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows, uint32_t max_len,
                         loader::DraftFormat f, uint32_t seqs) {
  if (seqs < 2) return 0;
  const DrafterPlan p = runtime::dflash::drafter_plan(d, target_hidden, head_rows, f, true);
  const runtime::dflash::DFlashSizes one = runtime::dflash::sizes(d, target_hidden, head_rows, max_len, f, true);
  return (seqs - 1) * p.session(max_len) + runtime::dflash::rows_sizes(one, seqs).total();
}

std::vector<DevicePlan> plan(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                             bool int8_head, bool mtp, bool debug_tap, bool prefill, uint32_t pf_rows,
                             const model::DFlashDesc* dflash, loader::DraftFormat df_format) {
  model::validate(p, d);
  std::vector<DevicePlan> out(p.devices);
  for (uint32_t dev = 0; dev < p.devices; ++dev) {
    DevicePlan& dp = out[dev];
    dp.device = dev;
    dp.first = 0;
    dp.end = p.layers;
    dp.mtp = mtp && dev + 1 == p.devices;
    dp.dflash = dflash && dev + 1 == p.devices;
    dp.whole = d.layers == model::qwen4exp().layers;
    dp.weights = loader::q4_device_weight_bytes(d, p, dev, int8_head, mtp && !dflash);
    dp.rope = loader::q4_device_has_qsa(d, p, dev, mtp) ? d.rope_table_bytes(max_len) : 0;
    dp.model = dp.weights + dp.rope;
    const PersistentSizes ps = persistent_sizes(d, p, max_len);
    dp.kv = ps.kv_total();
    dp.state = ps.state();
    // with the head, the scratch's verify rows, gdn_pend, the verify's PLE rows, the head's
    // buffers (the last device: its KV and keys go to `kv`) and the prefill's R rows.
    // with the drafter the verify rows are kDfRows (the 4-row lists and the 8-row ones); the head is not loaded,
    // and the drafter's weights and buffers (the ring, the taps' rows, the draft scratch) go into `drafter` on the
    // last device, beside the output head.
    const uint32_t rows = mtp ? kWideRows : dflash ? kDfRows : kM;
    dp.scratch = scratch_sizes(d, max_len, rows).total() + (debug_tap ? tap_bytes(d) : 0);
    if (mtp || dflash) {
      add_groups(dp, verify_sizes(d, p, rows));
      if (mtp && dev + 1 == p.devices) add_groups(dp, mtp_sizes(d, max_len, rows));
    }
    if (dp.dflash && dflash) {
      // the staging holds a prompt call's runs (df_staging_rows: a pass)
      const uint32_t taps = uint32_t(dflash->taps.size()), w = dflash->max_window();
      dp.drafter = dflash_plan_bytes(*dflash, d.hidden, d.vocab, max_len, df_format, df_draft_rows(d, df_format)) +
                   dflash_seqs_bytes(*dflash, d.hidden, d.vocab, max_len, df_format, d.seqs) +
                   df_staging_bytes(d.hidden, taps, df_staging_rows(w, d.seqs, pf_rows)) -
                   df_staging_bytes(d.hidden, taps, w);
    }
    // every request its own (Qwen4ExpEngine's seqs): the debug tap once
    const size_t tap = debug_tap ? tap_bytes(d) : 0;
    dp.kv *= d.seqs;
    dp.state *= d.seqs;
    dp.scratch = (dp.scratch - tap) * d.seqs + tap;
    // the verify over several requests (Qwen4ExpEngine::build_rows): one more stage at the 16 rows a group of up to 4
    // requests beside the head or the drafter (past 4 requests two groups), and past 4 beside the drafter the 32-row
    // list's stage (a step over both groups)
    if (d.seqs >= 2 && (mtp || dflash)) {
      const bool two = d.seqs * kVerifyRows > kWideRows;
      std::vector<uint32_t> stages(two ? 2 : 1, kWideRows);
      if (two && dflash) stages.push_back(kTpRows);
      for (const uint32_t rows : stages) {
        dp.kv += ps.kv_total();
        dp.state += ps.state();
        dp.scratch += scratch_sizes(d, max_len, rows).total();
        add_groups(dp, verify_sizes(d, p, rows));
      }
    }
    if (pooled(d)) add_groups(dp, pool_sizes(d, p, max_len, mtp && dev + 1 == p.devices ? &d : nullptr));
    dp.decode_state = dp.state + dp.scratch + dp.link;
    dp.prefill_scratch = prefill ? prefill_state(d, max_len, pf_rows) : 0;
    if (prefill && mtp && dev + 1 == p.devices) dp.prefill_scratch += pf_dev_sizes(d, pf_rows, true).mtp_R;
  }
  return out;
}

MixerSlabPlan mixer_slab_plan(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end, uint32_t C) {
  MixerSlabPlan result;
  if (card.forms.dense != model::Q4Form::Int4) return result;
  const uint32_t qa = count_qsa(card, first, end);
  for (const model::Q4LinearId id : kMixerLinears) {
    const bool qsa = id == model::Q4LinearId::QsaQkvg || id == model::Q4LinearId::QsaO;
    const uint32_t layers = qsa ? qa : end - first - qa;
    const model::GemvShape shape = card.linear(id).shape;
    // the int8 pass: each slab's rotated int8 columns (pf_requant_rot's [Kq / 4][slab] words, the slabs back to back)
    result.bytes += card.pf_int8 ? size_t(layers) * int8_padded_k(shape.K) * shape.N
                                 : size_t(layers) * shape.K * pf_ld(shape.N) * sizeof(uint16_t);
    if (!pf_q4_direct(card, id, C)) result.launches += size_t(layers) * pf_slabs(shape.N);
  }
  return result;
}

std::array<size_t, model::kQ4TpCards> reserve_mixer_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                 std::vector<DevicePlan>& plan,
                                                 const std::array<size_t, model::kQ4TpCards>& capacity, size_t reserve) {
  std::array<size_t, model::kQ4TpCards> bytes{};
  for (DevicePlan& dp : plan) {
    if (!dp.prefill_scratch) continue;
    const MixerSlabPlan slabs = p.tp ? mixer_slab_plan(model::q4_tp_card(d, dp.device), dp.first, dp.end)
                                    : mixer_slab_plan(d, dp.first, dp.end);
    if (dp.total() + reserve + slabs.bytes <= capacity[dp.device]) {
      dp.prefill_scratch += slabs.bytes;
      bytes[dp.device] = slabs.bytes;
    }
  }
  return bytes;
}

MixerSlabPlan hc_slab_plan(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end, bool requant) {
  size_t block = size_t(card.hc_n()) * (pf_ld(card.hc_down_rows()) + size_t(2) * card.hc_low) * 2;
  if (requant && card.pf_int8) block += size_t(card.hc_n()) * (card.hc_low + sizeof(float));
  return {size_t(end - first) * 2 * block, size_t(end - first) * 2 * 2};
}

size_t hc_resident_launches(const model::Qwen4ExpDesc& card, uint32_t first, uint32_t end, bool wide, bool int8,
                            bool short_rows) {
  if (wide) return hc_slab_plan(card, first, end).launches;
  if (!int8 && !short_rows) return 0;
  // (bf16: the down's slab launches, and the up's slab + pf_gemm pairs but one pf_gemm_small over the whole slab)
  return size_t(end - first) * 2 * (pf_slabs(card.hc_down_rows()) + size_t(2) * pf_slabs(card.hc_n()) - (int8 ? 0 : 1));
}

std::array<size_t, model::kQ4TpCards> reserve_hc_slabs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                              std::vector<DevicePlan>& plan,
                                              const std::array<size_t, model::kQ4TpCards>& capacity, size_t reserve) {
  std::array<size_t, model::kQ4TpCards> bytes{};
  for (DevicePlan& dp : plan) {
    if (!dp.prefill_scratch) continue;
    const model::Qwen4ExpDesc card = p.tp ? model::q4_tp_card(d, dp.device) : d;
    MixerSlabPlan slabs = hc_slab_plan(card, dp.first, dp.end);
    if (card.pf_int8 && dp.total() + reserve + slabs.bytes > capacity[dp.device])
      slabs = hc_slab_plan(card, dp.first, dp.end, false);
    if (dp.total() + reserve + slabs.bytes <= capacity[dp.device]) {
      dp.prefill_scratch += slabs.bytes;
      bytes[dp.device] = slabs.bytes;
    }
  }
  return bytes;
}

std::array<size_t, model::kQ4TpCards> resident_slab_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                                          const std::vector<DevicePlan>& plan) {
  std::array<size_t, model::kQ4TpCards> bytes{};
  for (const DevicePlan& dp : plan) {
    if (!dp.prefill_scratch) continue;
    const model::Qwen4ExpDesc card = p.tp ? model::q4_tp_card(d, dp.device) : d;
    bytes[dp.device] = mixer_slab_plan(card, dp.first, dp.end).bytes + hc_slab_plan(card, dp.first, dp.end).bytes;
  }
  return bytes;
}

bool fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve) {
  for (const DevicePlan& dp : p)
    if (dp.total() + reserve > device_bytes[dp.device]) return false;
  return true;
}

uint32_t min_layers(const model::Qwen4ExpDesc& d) { return d.has_ple() ? d.ple_layer + 1 : 1; }

model::Qwen4ExpDesc truncated(const model::Qwen4ExpDesc& d, uint32_t layers) {
  if (layers < min_layers(d) || layers > d.layers)
    throw std::invalid_argument("--layers " + std::to_string(layers) + ": " + d.name + " runs " +
                                std::to_string(min_layers(d)) + ".." + std::to_string(d.layers) + " layers" +
                                (d.has_ple() ? " (the PLE layer " + std::to_string(d.ple_layer) + " must be loaded)" : ""));
  model::Qwen4ExpDesc t = d;
  t.layers = layers;
  return t;
}

model::Q4Placement placement_for(const model::Qwen4ExpDesc& t, uint32_t devices) {
  if (devices != 1)
    throw std::invalid_argument("qwen4exp: " + std::to_string(devices) + " devices - a --layers N plan is one card's");
  return model::Q4Placement::one(t);
}

uint32_t layers_that_fit(const model::Qwen4ExpDesc& d, uint32_t max_len, bool int8_head, bool mtp, size_t device_bytes,
                         size_t reserve, bool prefill, const model::DFlashDesc* dflash, loader::DraftFormat df_format) {
  const std::array<size_t, model::kQ4TpCards> caps = {device_bytes, device_bytes};
  uint32_t best = 0;
  for (uint32_t n = min_layers(d); n <= d.layers; ++n) {
    const model::Qwen4ExpDesc t = truncated(d, n);
    if (fits(plan(t, placement_for(t, 1), max_len, int8_head, mtp, false, prefill, kPfC, dflash, df_format), caps, reserve))
      best = n;
  }
  return best;
}

uint32_t max_len_that_fits(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, bool int8_head, bool mtp,
                           const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve, uint32_t cap,
                           bool prefill, const model::DFlashDesc* dflash, loader::DraftFormat df_format) {
  if (cap == 0 || cap > d.trained_max_len) cap = d.trained_max_len;
  if (cap < kMaxLenQuantum)
    throw std::invalid_argument("qwen4exp::max_len_that_fits: the cap " + std::to_string(cap) + " is below one " +
                                std::to_string(kMaxLenQuantum) + "-position quantum");
  const auto ok = [&](uint32_t len) {
    return fits(plan(d, p, len, int8_head, mtp, false, prefill, kPfC, dflash, df_format), device_bytes, reserve);
  };
  // Every term is non-decreasing in max_len on every device: the quanta that fit are a prefix.
  uint32_t lo = std::min(kMinAutoMaxLen, cap) / kMaxLenQuantum, hi = cap / kMaxLenQuantum;
  if (!ok(lo * kMaxLenQuantum)) return 0;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (ok(mid * kMaxLenQuantum))
      lo = mid;
    else
      hi = mid - 1;
  }
  return lo * kMaxLenQuantum;
}

void require_fits(const std::vector<DevicePlan>& p, const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve) {
  if (fits(p, device_bytes, reserve)) return;
  size_t weights = 0, total = 0, caps = 0;
  std::string per;
  for (const DevicePlan& dp : p) {
    weights += dp.weights;
    total += dp.total();
    caps += device_bytes[dp.device];
    per += "; device " + std::to_string(dp.device) + " layers [" + std::to_string(dp.first) + ", " +
           std::to_string(dp.end) + "): " + std::to_string(dp.total()) + " B (" + gb(dp.total()) + ": weights " +
           gb(dp.weights) + ", KV " + gb(dp.kv) + ", state " + gb(dp.state) + ") + reserve " + gb(reserve) +
           " against " + std::to_string(device_bytes[dp.device]) + " B (" + gb(device_bytes[dp.device]) + ")";
  }
  size_t host = 0;
  for (const DevicePlan& dp : p) host += dp.host_experts;
  if (host != 0)
    throw std::runtime_error("Qwen3.8-Flash-Next does not fit " + std::to_string(p.size()) + " card(s) even with " +
                             gb(host) + " of routed experts in pinned host memory: the rest of the model, its KV and "
                             "scratch need more than the cards hold" + per + " - use a shorter --max-len");
  const std::string head =
      p.empty() || !p[0].whole
          ? "Qwen3.8-Flash-Next at layers [0, " + std::to_string(p.empty() ? 0 : p.back().end) + ") does not fit " +
                std::to_string(p.size()) + " card(s): " + std::to_string(total) + " B planned"
          : "Qwen3.8-Flash-Next holds " + gb(weights) + " of weights (" + std::to_string(weights) +
                " B) and " + std::to_string(p.size()) + " B70(s) " + gb(caps) +
                ": it runs whole only with its routed experts partly in host memory";
  throw std::runtime_error(head + per + " - use --layers N (the planner's N: runtime::qwen4exp::layers_that_fit), or "
                           "load the whole model, which keeps the experts that do not fit in host memory");
}

std::string describe(const std::vector<DevicePlan>& p, const model::Q4Placement& pl, uint32_t max_len,
                     const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve) {
  std::string out = std::format("plan at max_len {:d} (one card, layers [0, {:d})):", max_len, pl.layers);
  for (const DevicePlan& dp : p) {
    const std::string label = "\n  device " + std::to_string(dp.device);
    out += format_memory(label.c_str(), dp, device_bytes[dp.device]);
    std::string tail;
    tail = std::format("; + reserve {:.3f} GB = {:.3f} GB (weights {:.3f} GB{}, RoPE {:.3f} GB, KV + indexer "
      "keys {:.3f} GB, GDN / PLE state {:.3f} GB, decode scratch {:.3f} GB{})", reserve / 1e9,
      (dp.total() + reserve) / 1e9, dp.weights / 1e9,
      dp.mtp ? " with the MTP head" : dp.dflash ? " beside the DFlash drafter" : "", dp.rope / 1e9,
      dp.kv / 1e9, dp.state / 1e9, dp.scratch / 1e9,
      dp.drafter ? std::format(", drafter {:.3f} GB", dp.drafter / 1e9) : "");
    out += tail;
    if (dp.host_experts)
      out += std::format("; routed experts {:d} of {:d} in VRAM (f {:.3f}), {:.3f} GB in pinned host memory",
                         dp.vram_experts, dp.routed_experts, double(dp.vram_experts) / dp.routed_experts,
                         dp.host_experts / 1e9);
  }
  return out;
}

// --- the routed-expert budget ---------------------------------------------------------------------------
double ExpertBudget::f() const {
  if (routed_total == 0) return 0.0;
  size_t sum = 0;
  for (size_t c : cache) sum += c;
  return std::min(1.0, double(sum) / double(routed_total));
}

namespace {
// The prompt pass's read ahead out of device `dev`'s cache: two buffers of one layer's misses (pf_ring_buffer) at the
// largest count a layer n with layers x n + 2 x (experts - n) experts within it (none left: the cache is 0 and the
// buffers its whole misses - the plan with the tier does not fit). With int3 layers fill_tier's order: those whole,
// the int4 layers' count n the largest with the int3 layers, the int4 layers x n and the buffers of an int4 layer's
// misses within it; where none is, the uniform count above.
void ring_out_of_cache(ExpertBudget& b, uint32_t dev) {
  const size_t E = b.experts, x = b.expert_bytes, P = b.per_count[dev], P3 = b.per_count3[dev];
  if (P3 != 0 && P > P3) {
    const auto cost3 = [&](size_t n) { return E * P3 + (P - P3) * n + 2 * (E - n) * x; };
    if (cost3(0) <= b.cache[dev]) {
      size_t n = E;
      while (n > 0 && cost3(n) > b.cache[dev]) --n;
      b.ring[dev] = (E - n) * x;
      b.cache[dev] -= 2 * b.ring[dev];
      return;
    }
  }
  const auto cost = [&](size_t n) { return P * n + 2 * (E - n) * x; };
  size_t n = std::min(E, b.cache[dev] / P);   // the count without the buffers: at least the answer
  while (n > 0 && cost(n) > b.cache[dev]) --n;
  b.ring[dev] = (E - n) * x;
  b.cache[dev] = cost(n) > b.cache[dev] ? 0 : b.cache[dev] - 2 * b.ring[dev];
}
}  // namespace

ExpertBudget expert_budget(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                           bool int8_head, bool mtp, bool prefill,
                           const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve, uint32_t pf_rows,
                           const model::DFlashDesc* dflash, loader::DraftFormat df_format) {
  const std::vector<DevicePlan> dp = plan(d, p, max_len, int8_head, mtp, false, prefill, pf_rows, dflash, df_format);
  ExpertBudget b;
  b.max_len = max_len;
  b.pf_rows = pf_rows;
  b.devices = p.devices;
  b.mtp = mtp;
  b.prefill = prefill;
  b.int8_head = int8_head;
  b.forms = d.forms;
  b.reserve = reserve;
  b.layers = d.layers;
  b.experts = d.experts;
  b.expert_bytes = loader::q4_expert_bytes_max(d);   // the count a layer from the largest (an int3 layer's are smaller)
  b.routed_total = loader::q4_routed_bytes(d);
  b.top_k = d.top_k;
  b.read_routed = d.experts ? b.routed_total / d.experts * d.top_k : 0;
  size_t layer_reads = 0;
  for (uint32_t l = 0; l < d.layers; ++l) layer_reads += loader::q4_layer_read_per_token(d, l);
  const size_t head = loader::q4_final_mixer_bytes(d) + loader::q4_lm_head_bytes(d, int8_head);
  b.read_non_routed = layer_reads - b.read_routed + head;
  const loader::Q4LayerBytes mb = loader::q4_mtp_layer_bytes(d);
  b.read_mtp_step = mb.total() - mb.experts() + (d.experts ? mb.experts() / d.experts * d.top_k : 0) + loader::q4_mtp_fc_offsets(d).total +
                    head;
  for (uint32_t dev = 0; dev < p.devices; ++dev) {
    size_t routed = 0;
    for (uint32_t l = 0; l < p.layers; ++l) routed += loader::q4_layer_bytes(d, l).experts();
    const size_t total = dp[dev].total();
    if (routed > total) throw std::logic_error("qwen4exp::expert_budget: the routed blocks exceed the device's plan");
    b.capacity[dev] = device_bytes[dev];
    b.first[dev] = 0;
    b.end[dev] = p.layers;
    for (uint32_t l = 0; l < p.layers; ++l) {
      b.per_count[dev] += loader::q4_expert_bytes(d, l);
      if (d.forms.int3(l)) b.per_count3[dev] += loader::q4_expert_bytes(d, l);
    }
    b.non_routed[dev] = total - routed;
    const size_t used = b.non_routed[dev] + reserve;
    b.cache[dev] = used >= device_bytes[dev] ? 0 : device_bytes[dev] - used;
    if (prefill) ring_out_of_cache(b, dev);
  }
  return b;
}

std::string budget_json(const ExpertBudget& b) {
  const auto arr = [&](const auto& a) {
    std::string s = "[";
    for (uint32_t i = 0; i < b.devices; ++i) s += (i ? "," : "") + std::to_string(a[i]);
    return s + "]";
  };
  size_t sum = 0;
  for (uint32_t i = 0; i < b.devices; ++i) sum += b.cache[i];
  std::string f;
  f = std::format("{:.6f}", b.f());
  std::string s = "{\"max_len\":" + std::to_string(b.max_len) + ",\"devices\":" + std::to_string(b.devices) +
                  ",\"pf_rows\":" + std::to_string(b.pf_rows) +
                  ",\"mtp\":" + (b.mtp ? "true" : "false") + ",\"prefill\":" + (b.prefill ? "true" : "false") +
                  ",\"int8_head\":" + (b.int8_head ? "true" : "false") + ",\"dense\":\"" +
                  model::q4_form_name(b.forms.dense) + "\",\"shared\":\"" + model::q4_form_name(b.forms.shared) +
                  "\",\"mtp_experts\":\"" + model::q4_form_name(b.forms.mtp_experts) +
                  "\",\"layers\":" +
                  std::to_string(b.layers) + ",\"experts\":" + std::to_string(b.experts) + ",\"top_k\":" +
                  std::to_string(b.top_k) + ",\"expert_bytes\":" + std::to_string(b.expert_bytes) +
                  ",\"read_routed\":" + std::to_string(b.read_routed) + ",\"read_non_routed\":" +
                  std::to_string(b.read_non_routed) + ",\"read_mtp_step\":" + std::to_string(b.read_mtp_step) +
                  ",\"reserve\":" + std::to_string(b.reserve) +
                  ",\"capacity\":" + arr(b.capacity) + ",\"first\":" + arr(b.first) + ",\"end\":" + arr(b.end) +
                  ",\"non_routed\":" + arr(b.non_routed) + ",\"cache\":" + arr(b.cache) + ",\"cache_total\":" +
                  std::to_string(sum) + ",\"routed_total\":" + std::to_string(b.routed_total) + ",\"f\":" + f + "}";
  return s;
}

// --- the expert tier ---------------------------------------------------------------------------
uint32_t ExpertTier::n_vram(uint32_t l) const {
  uint32_t n = 0;
  for (uint32_t e = 0; e < experts; ++e) n += resident(l, e);
  return n;
}

// Local indices into placed. Restart the round robin at the first layer for each request's regions.
std::vector<uint32_t> ExpertTier::lend_order(uint32_t first, uint32_t n, const std::vector<uint8_t>& placed) const {
  std::vector<uint32_t> order;
  std::vector<uint32_t> next(n, 0);
  for (bool any = true; any;) {
    any = false;
    for (uint32_t i = 0; i < n; ++i) {
      while (next[i] < experts) {
        const uint32_t e = rank[size_t(first + i) * experts + next[i]++];
        const uint32_t j = i * experts + e;
        if (resident(first + i, e) || placed[j]) continue;
        order.push_back(j);
        any = true;
        break;
      }
    }
  }
  if (!lend_counts.empty()) {
    const uint32_t* c = lend_counts.data() + size_t(first) * experts;
    std::stable_sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) { return c[a] > c[b]; });
  }
  return order;
}

bool ExpertTier::all() const {
  return std::all_of(vram.begin(), vram.end(), [](uint8_t v) { return v != 0; });
}

size_t ExpertTier::host_bytes(const model::Qwen4ExpDesc& d) const {
  size_t n = 0;
  for (uint32_t l = 0; l < layers; ++l)
    for (uint32_t e = 0; e < experts; ++e) n += resident(l, e) ? 0 : loader::q4_expert_bytes(d, l);
  return n;
}

ExpertTier all_resident(const model::Qwen4ExpDesc& d) {
  ExpertTier t;
  t.layers = d.layers;
  t.experts = d.experts;
  t.vram.assign(size_t(d.layers) * d.experts, 1);
  t.source = "every expert resident";
  return t;
}

ExpertTier fill_tier(const model::Qwen4ExpDesc& d, const ExpertBudget& b, const std::vector<uint32_t>* counts,
                     const std::string& forced) {
  ExpertTier t;
  t.layers = d.layers;
  t.experts = d.experts;
  t.vram.assign(size_t(d.layers) * d.experts, 0);
  if (counts && counts->size() < size_t(d.layers) * d.experts)
    throw std::invalid_argument("qwen4exp::fill_tier: the profile has fewer than " + std::to_string(d.layers) + " x " +
                                std::to_string(d.experts) + " counts");
  // A layer's experts by descending profile count (ties to the lower id), or by id without a profile.
  const auto ranked = [&](uint32_t l) {
    std::vector<uint32_t> o(d.experts);
    for (uint32_t e = 0; e < d.experts; ++e) o[e] = e;
    if (counts) {
      const uint32_t* c = counts->data() + size_t(l) * d.experts;
      std::stable_sort(o.begin(), o.end(), [&](uint32_t x, uint32_t y) { return c[x] > c[y]; });
    }
    return o;
  };
  // The budget's count a layer: each device's cache over its layers, at most every expert (none without experts);
  // int3 layers every expert where the cache holds them all, the int4 layers the rest's count.
  const auto budget_n = [&](uint32_t l) {
    if (d.experts == 0) return 0u;
    for (uint32_t dev = 0; dev < b.devices; ++dev)
      if (l >= b.first[dev] && l < b.end[dev]) {
        const size_t all3 = size_t(d.experts) * b.per_count3[dev], per4 = b.per_count[dev] - b.per_count3[dev];
        if (all3 == 0 || b.cache[dev] < all3)
          return uint32_t(std::min<size_t>(d.experts, b.cache[dev] / b.per_count[dev]));
        if (d.forms.int3(l)) return d.experts;
        return per4 ? uint32_t(std::min<size_t>(d.experts, (b.cache[dev] - all3) / per4)) : 0u;
      }
    throw std::logic_error("qwen4exp::fill_tier: layer " + std::to_string(l) + " is on no device of the budget");
  };
  const auto take = [&](uint32_t l, const std::vector<uint32_t>& order, uint32_t n) {
    for (uint32_t i = 0; i < n; ++i) t.vram[size_t(l) * d.experts + order[i]] = 1;
  };
  const char* lend_env = std::getenv("B70_Q4_LEND");
  const bool lend_frequency = lend_env && *lend_env;
  if (lend_frequency && std::string_view(lend_env) != "frequency")
    throw std::invalid_argument("B70_Q4_LEND expects frequency");
  bool nonuniform = false;
  if (const char* nu_env = std::getenv("B70_Q4_NONUNIFORM"); nu_env && *nu_env) {
    if (std::string_view(nu_env) == "1") nonuniform = true;
    else if (std::string_view(nu_env) != "0")
      throw std::invalid_argument("B70_Q4_NONUNIFORM must be '0' or '1', got '" + std::string(nu_env) + "'");
  }
  if (forced.empty()) {
    t.rank.reserve(size_t(d.layers) * d.experts);
    std::vector<std::vector<uint32_t>> orders(d.layers);
    for (uint32_t l = 0; l < d.layers; ++l) {
      orders[l] = ranked(l);
      t.rank.insert(t.rank.end(), orders[l].begin(), orders[l].end());
    }
    bool used_nonuniform = false;
    uint32_t nu_min = d.experts, nu_max = 0;
    if (nonuniform && counts && d.experts > 0 && b.expert_bytes > 0) {
      std::vector<uint32_t> per_layer(d.layers, 0);
      for (uint32_t dev = 0; dev < b.devices; ++dev) {
        const size_t avail_total = b.cache[dev] + (b.prefill ? 2 * b.ring[dev] : 0);
        const size_t all3 = size_t(d.experts) * b.per_count3[dev];
        const bool keep3 = all3 > 0 && avail_total >= all3;
        std::vector<uint32_t> int4_layers;
        for (uint32_t l = b.first[dev]; l < b.end[dev]; ++l) {
          if (keep3 && d.forms.int3(l)) {
            per_layer[l] = d.experts;
          } else {
            int4_layers.push_back(l);
          }
        }
        if (int4_layers.empty()) continue;
        const uint32_t n_uni = budget_n(int4_layers[0]);
        for (uint32_t l : int4_layers) per_layer[l] = n_uni;
        if (int4_layers.size() <= 1 || n_uni == 0 || n_uni >= d.experts) continue;
        const size_t avail4 = keep3 ? (avail_total - all3) : avail_total;
        const size_t eb = b.expert_bytes;
        // Precompute descending normalized per-layer probabilities for exact constrained allocation.
        std::vector<std::vector<double>> probs(int4_layers.size(), std::vector<double>(d.experts, 0.0));
        for (size_t idx = 0; idx < int4_layers.size(); ++idx) {
          const uint32_t l = int4_layers[idx];
          const uint32_t* c = counts->data() + size_t(l) * d.experts;
          double sum = 0.0;
          for (uint32_t e = 0; e < d.experts; ++e) sum += double(c[e]);
          if (sum <= 0.0) sum = 1.0;
          for (uint32_t r = 0; r < d.experts; ++r) probs[idx][r] = double(c[orders[l][r]]) / sum;
        }
        const uint32_t min_lo = b.prefill ? std::max<uint32_t>(1u, n_uni / 2) : 1u;
        double best_hit = -1.0;
        std::vector<uint32_t> best_n(int4_layers.size(), n_uni);
        std::vector<std::pair<double, uint32_t>> rem;
        rem.reserve(int4_layers.size() * d.experts);
        for (uint32_t lo = n_uni; lo >= min_lo; --lo) {
          const size_t ring_bytes = b.prefill ? 2 * size_t(d.experts - lo) * eb : 0;
          if (ring_bytes > avail4) continue;
          const size_t perm_slots = std::min<size_t>(int4_layers.size() * d.experts, (avail4 - ring_bytes) / eb);
          if (perm_slots < int4_layers.size() * lo) continue;
          rem.clear();
          double hit = 0.0;
          std::vector<uint32_t> cand(int4_layers.size(), lo);
          for (size_t idx = 0; idx < int4_layers.size(); ++idx) {
            for (uint32_t r = 0; r < lo; ++r) hit += probs[idx][r];
            for (uint32_t r = lo; r < d.experts; ++r) rem.push_back({probs[idx][r], uint32_t(idx)});
          }
          const size_t extra = perm_slots - int4_layers.size() * lo;
          if (extra > 0 && extra < rem.size()) {
            std::partial_sort(rem.begin(), rem.begin() + extra, rem.end(), [](const auto& a, const auto& b) {
              if (a.first != b.first) return a.first > b.first;
              return a.second < b.second;
            });
          }
          for (size_t k = 0; k < extra && k < rem.size(); ++k) {
            hit += rem[k].first;
            ++cand[rem[k].second];
          }
          if (hit > best_hit + 1e-12) {
            best_hit = hit;
            best_n = std::move(cand);
          }
          if (lo == min_lo) break;
        }
        for (size_t idx = 0; idx < int4_layers.size(); ++idx) per_layer[int4_layers[idx]] = best_n[idx];
      }
      for (uint32_t l = 0; l < d.layers; ++l) {
        take(l, orders[l], per_layer[l]);
        nu_min = std::min(nu_min, per_layer[l]);
        nu_max = std::max(nu_max, per_layer[l]);
      }
      used_nonuniform = nu_min < nu_max;
    } else {
      for (uint32_t l = 0; l < d.layers; ++l) take(l, orders[l], budget_n(l));
    }
    if (used_nonuniform) {
      t.source = "the routing profile's most-routed experts, non-uniform across layers (" + std::to_string(nu_min) +
                 ".." + std::to_string(nu_max) + ")";
    } else {
      t.source = counts ? "the routing profile's most-routed experts, the same count a layer"
                        : "id order (no routing profile in or beside the snapshot)";
    }
    if (lend_frequency && counts) {
      t.lend_counts = *counts;
      t.source += ", spare slots by frequency across layers";
    }
  } else if (forced == "all" || forced == "none") {
    std::fill(t.vram.begin(), t.vram.end(), uint8_t(forced == "all"));
  } else if (forced == "adversarial") {
    for (uint32_t l = 0; l < d.layers; ++l) {
      std::vector<uint32_t> o = ranked(l);
      std::reverse(o.begin(), o.end());
      take(l, o, budget_n(l));
    }
  } else if (forced.rfind("random:", 0) == 0) {
    const size_t c = forced.find(':', 7);
    double f = -1;
    uint64_t seed = 0;
    try {
      f = std::stod(forced.substr(7, c - 7));
      seed = c == std::string::npos ? 0 : std::stoull(forced.substr(c + 1));
    } catch (const std::exception&) {
    }
    if (c == std::string::npos || !(f >= 0.0 && f <= 1.0))
      throw std::invalid_argument("B70_Q4_RESIDENT=" + forced + ": random:<fraction 0..1>:<seed>");
    for (uint32_t l = 0; l < d.layers; ++l) {
      std::vector<uint32_t> o(d.experts);
      for (uint32_t e = 0; e < d.experts; ++e) o[e] = e;
      std::mt19937_64 rng(seed * 1000003ull + l);
      for (uint32_t i = d.experts - 1; i > 0; --i) std::swap(o[i], o[uint32_t(rng() % (i + 1))]);
      take(l, o, uint32_t(std::lround(f * d.experts)));
    }
  } else {
    throw std::invalid_argument("B70_Q4_RESIDENT=" + forced + ": all, none, random:<fraction>:<seed> or adversarial");
  }
  if (!forced.empty()) t.source = "B70_Q4_RESIDENT=" + forced + " (a test placement)";
  return t;
}

double tier_decode_ms(const ExpertBudget& b, const ExpertTier& t, const std::vector<uint32_t>& prof, bool cpu) {
  double hit = 0, all = 0;
  for (uint32_t l = 0; l < t.layers; ++l)
    for (uint32_t e = 0; e < t.experts; ++e) {
      const double c = prof.empty() ? 1.0 : prof[size_t(l) * t.experts + e];
      all += c;
      hit += t.resident(l, e) ? c : 0.0;
    }
  const double h = all > 0 ? hit / all : 1.0, R = double(b.read_routed);
  const double host = kTierHostGbps + (cpu ? kTierCpuGbps : 0.0);
  return ((double(b.read_non_routed) + h * R) / kTierVramGbps + (1.0 - h) * R / host) / 1e6;
}

void apply_tier(std::vector<DevicePlan>& p, const model::Qwen4ExpDesc& d, const ExpertTier& t) {
  if (t.layers != d.layers || t.experts != d.experts)
    throw std::logic_error("qwen4exp::apply_tier: the tier is not this descriptor's layers x experts");
  for (DevicePlan& dp : p) {
    dp.vram_experts = dp.routed_experts = 0;
    dp.host_experts = 0;
    for (uint32_t l = dp.first; l < dp.end; ++l) {
      dp.vram_experts += t.n_vram(l);
      dp.routed_experts += d.experts;
      dp.host_experts += size_t(d.experts - t.n_vram(l)) * loader::q4_expert_bytes(d, l);
    }
    dp.weights -= dp.host_experts;
    dp.model -= dp.host_experts;
    if (dp.prefill_scratch > 0) {   // the read ahead's two buffers: the layer with the most misses
      uint32_t lo = d.experts;
      for (uint32_t l = dp.first; l < dp.end; ++l) lo = std::min(lo, t.n_vram(l));
      dp.prefill_scratch += 2 * pf_ring_buffer(d, lo);
    }
  }
}

// --- tensor parallel ---------------------------------------------------------------------------------
tp::Layout tp_moe_layout(const model::Qwen4ExpDesc& one) {
  const kernels::qwen4exp::Q4Shapes& sh = kernels::qwen4exp::shapes(one);
  if (one.dense()) return tp::Layout{one.hidden, kTpOutSlices, kernels::qwen4exp::tp_out_fold_g(sh)};
  return tp::Layout{one.hidden, one.top_k + 1, kernels::qwen4exp::tp_moe_fold_g(sh)};
}

tp::Layout tp_out_layout(const model::Qwen4ExpDesc& one) {
  return tp::Layout{one.hidden, 1, one.hidden / 32, kWideRows};
}

TpCardSizes tp_card_sizes(const model::Qwen4ExpDesc& one, bool mtp, bool draft_ctl, uint32_t rows) {
  // the card's two layouts: out_proj / o_proj's chunks are its gemm_sm's work-groups, the MoE's its down's
  const tp::Layout lo = tp_out_layout(one);
  const tp::Layout lm = tp_moe_layout(one);
  TpCardSizes s;
  s.land_o = lo.total_bytes();
  s.land_m = lm.total_bytes();
  s.ctr_so = s.ctr_fo = lo.counter_bytes();
  s.ctr_sm = s.ctr_fm = lm.counter_bytes();
  s.slots = size_t(one.top_k + 1) * (mtp ? kVerifyRows : 1) * one.hidden * 4;
  s.state = tp::kStateWords * 4;
  if (one.forms.any_int3())   // an int3 layer's SwiGLU rotation mailbox: 64 words a (row, routed slot), every list's rows
    s.rot_box = size_t(kernels::qwen4exp::kTpRows64) * one.top_k * 64 * 4;
  if (draft_ctl) s.dctl = sizeof(Control);
  if (mtp) {
    const tp::Layout low{one.hidden, 1, one.hidden / 32, rows};   // the send-folded one slice (kTpWideOutChunks)
    // the MoE crossing's box (q4_moe_finish_mail: routed || shared fp32 [rows][2][hidden]) in the landing's data words
    const tp::Layout lmw{2 * one.hidden, 1, 2 * one.hidden / 128, rows};   // routed || shared (kTpWideMoeFoldG)
    s.land_ow = low.total_bytes();
    s.land_mw = lmw.total_bytes();
    s.ctr_sow = s.ctr_fow = low.counter_bytes();
    s.ctr_smw = s.ctr_fmw = lmw.counter_bytes();
  }
  return s;
}

size_t tp_crossing_bytes(const model::Qwen4ExpDesc& one, bool mtp, bool draft_ctl, uint32_t rows) {
  return tp_card_sizes(one, mtp, draft_ctl, rows).total();
}

TpPfDevSizes tp_pf_dev_sizes(const model::Qwen4ExpDesc& one, uint32_t rows, bool head) {
  // kTpPfChunks chunks in flight - each its fold slots, every one past the first its residual rows, inject weights and
  // selection rows of one QSA layer (the indexer split by rows) and x rows (the gated residuals split by rows)
  TpPfDevSizes s;
  s.fold = size_t(kTpPfChunks) * 2 * 2 * rows * one.hidden * 4;
  s.yf = size_t(pf_tiles(one, rows)) * kPfTm * one.hidden * 2;   // the down's bf16 rows
  s.H1 = size_t(kTpPfChunks - 1) * rows * one.hc_n() * 2;
  s.inj1 = size_t(kTpPfChunks - 1) * rows * one.hc * 4;
  s.lists1 = size_t(kTpPfChunks - 1) * rows * kListRow * 4;
  s.packed = size_t(kTpPfChunks) * tp_packed_rows(rows) * kListPacked * 4;
  s.x1 = size_t(kTpPfChunks - 1) * pf_x_rows(one, rows).bytes;
  s.route_rows = size_t(kTpPfChunks) * rows * kRouteWords * 4;   // each chunk's landing route rows (Q4TpPrefill::routes)
  s.ple_ring = size_t(kTpPfChunks) * kPleRing * one.hc_n() * 2;   // each chunk's landing PLE conv ring (Q4TpPrefill::ple_ring)
  if (one.forms.any_int3())   // each chunk's SwiGLU rotation words from the peer (Q4TpPrefill::rot_box): 64 a routed row
    s.rot_box = size_t(kTpPfChunks) * pf_tiles(one, rows) * kPfTm * 64 * 4;
  if (head) {   // the head's pass on its card
    s.mtp_R = mtp_prefill_R_bytes(one, rows);
    s.mtp_part = size_t(rows) * pf_ld(one.qkvg_n()) * 4;
    s.mtp_q16 = size_t(rows) * one.q_n() * 2;
  }
  return s;
}

PfRotKeep pf_rot_keep(const model::Qwen4ExpDesc& card, uint32_t rows) {
  const size_t T = size_t(pf_tiles(card, rows)) * kPfTm, I = card.moe_inter;
  PfRotKeep k;
  k.h = size_t(rows) * card.hc_n() * 4;
  k.hq = k.h + T * I * (pf_fp32(card, prefill::kQ4Int3) ? 4 : 2);
  k.send = k.hq + (card.pf_int8 ? T * (I + I / 64 * 4) : 0);
  k.end = k.send + T * 64 * 4;
  return k;
}
bool pf_rot_two_parts(const model::Qwen4ExpDesc& card, uint32_t rows) {
  return card.forms.any_int3() && pf_rot_keep(card, rows).end <= prefill_sizes(card, kPfC, rows).xg;
}

bool tp_i8_sums(const model::Qwen4ExpDesc& d, uint32_t C) {
  return !d.dense() && kernels::qwen4exp::pf_moe_i8_built(d) && prefill::tp_i8_sums(d.pf_int8 && d.experts == 256) &&
         (d.pf_int8 || C > prefill::kPfSmallMaxRows);
}
TpI8Slot tp_i8_slot(const model::Qwen4ExpDesc& d, uint32_t rows) {
  const size_t v = size_t(rows) * d.hidden, s = v / prefill::kTpI8Group * 4;
  return {{0, 2 * v}, {4 * v, 5 * v}, {6 * v, 6 * v + s}};
}

size_t tp_prefill_bytes(const model::Qwen4ExpDesc& one, uint32_t rows) {
  return gs::bytes(tp_pf_dev_sizes(one, rows, false));
}

size_t tp_drafter_head_bytes(const model::Qwen4ExpDesc& one) { return loader::q4_lm_head_bytes(one, true); }

namespace {
// the split drafter's head side with its rows at `rows` (the block's kM; the batched pass's beside several requests)
size_t split_head_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows, uint32_t max_len,
                        loader::DraftFormat f, uint32_t rows) {
  const runtime::dflash::DFlashSizes z = runtime::dflash::sizes(d, target_hidden, head_rows, max_len, f, true, rows);
  return loader::dflash_weight_bytes(d, target_hidden, f).codebooks + loader::dflash_linear_bytes(d.hidden, d.sel_rank, f) +
         z.x + z.candidate + z.cand + z.unary + z.hid;
}
}  // namespace

size_t tp_drafter_split_head_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows,
                                   uint32_t max_len, loader::DraftFormat f) {
  return split_head_bytes(d, target_hidden, head_rows, max_len, f, kernels::dflash::kM);
}

size_t tp_drafter_halves_bytes(const model::DFlashDesc& d, uint32_t target_hidden, uint32_t head_rows,
                               uint32_t max_len, loader::DraftFormat f, uint32_t rows) {
  constexpr size_t N = kernels::dflash::kTpVocabHalf;
  const runtime::dflash::DFlashSizes z = runtime::dflash::sizes(d, target_hidden, head_rows, max_len, f, true, rows);
  return N / 16 * (target_hidden / 64) * 72 * 4 + z.logits / head_rows * N + z.tpart + 2 * (z.cand + z.unary);
}

std::vector<DevicePlan> tp_plan(const model::Qwen4ExpDesc& one, const model::Q4Placement& p, uint32_t max_len,
                                bool int8_head, bool mtp, bool debug_tap, bool prefill, uint32_t pf_rows,
                                const model::DFlashDesc* dflash, loader::DraftFormat df_format) {
  model::validate(p, one);
  std::vector<DevicePlan> out;
  for (uint32_t r = 0; r < model::kQ4TpCards; ++r) {
    const model::Qwen4ExpDesc c = model::q4_tp_card(one, r);
    const model::Q4Placement pc = model::Q4Placement::one(c);
    // one request's plan; several requests' terms below (each request its own card state, scratch, verify rows,
    // head buffers and crossings; the KV on the card's page pool)
    model::Qwen4ExpDesc c1 = c;
    c1.seqs = 1;
    DevicePlan dp = plan(c1, pc, max_len, int8_head, false, debug_tap, prefill, pf_rows)[0];
    dp.device = r;
    if (prefill) dp.prefill_scratch += tp_prefill_bytes(one, pf_rows);
    if (mtp || dflash) {
      // Both cards verify (their halves at M rows, the GDN pending rows, the PLE rows); the head's card adds the head
      // whole, card 1 beside the drafter the drafter and the whole int8 head it reads.
      const bool head = mtp && p.holds_mtp(r);
      if (dflash) {   // split: the layers, ring and buffers on card 0; the rerank's head, the selector and the
                      // prompt tap staging on card 1 (dflash::DFlashDrafter::attach_split, the tp prefill's taps);
                      // card 0 one request's staging too (its own rows under the gated residuals' row split)
        // (the staging holds a prompt call's runs: df_staging_rows, kTpPfChunks passes)
        const uint32_t taps = uint32_t(dflash->taps.size()), w = dflash->max_window();
        const uint32_t rows = df_draft_rows(one, df_format);   // the batched pass's rows on both cards
        const size_t head = split_head_bytes(*dflash, one.hidden, one.vocab, max_len, df_format, rows),
                     staged = df_staging_bytes(one.hidden, taps, df_staging_rows(w, one.seqs, kTpPfChunks * pf_rows)),
                     staged0 = df_staging_bytes(one.hidden, taps, df_staging_rows(w, 1, kTpPfChunks * pf_rows)) -
                               df_staging_bytes(one.hidden, taps, w);   // past the window dflash_plan_bytes counts
        // several requests: their sessions beside the layers on card 0 (the head side's rows are every session's)
        const size_t more = dflash_seqs_bytes(*dflash, one.hidden, one.vocab, max_len, df_format, one.seqs);
        // past the drafter's four-session lists two groups of requests draft at once: the second's own x and candidates
        const runtime::dflash::DFlashSizes z =
            runtime::dflash::sizes(*dflash, one.hidden, one.vocab, max_len, df_format, true, rows);
        const size_t second = one.seqs > kernels::dflash::kSeqs ? z.x + z.candidate : 0;
        dp.dflash = true;
        dp.drafter = r == 0 ? dflash_plan_bytes(*dflash, one.hidden, one.vocab, max_len, df_format, rows) - head + more +
                                  staged0
                            : tp_drafter_head_bytes(one) + head + second + staged +
                                  tp_drafter_halves_bytes(*dflash, one.hidden, one.vocab, max_len, df_format, rows);
      }
      dp.mtp = head;
      dp.scratch = scratch_sizes(head ? one : c, max_len, kWideRows).total() +
                   (debug_tap ? tap_bytes(c) : 0);
      add_groups(dp, verify_sizes(c, pc, kWideRows));
      if (head) {
        dp.weights += loader::q4_mtp_bytes(one);
        add_groups(dp, mtp_sizes(one, max_len, kWideRows));
        // the head pass's R rows, and its own rows at one card's widths: k||v columns / fh, q16
        if (prefill) {
          const TpPfDevSizes t = tp_pf_dev_sizes(one, pf_rows, true);
          dp.prefill_scratch += t.mtp_R + t.mtp_part + t.mtp_q16;
        }
      }
    }
    dp.model = dp.weights + dp.rope;
    dp.link = tp_crossing_bytes(one, mtp || dflash, mtp && r == 0);   // the verify rows' slots, card 0's draft Control
    if (pooled(one)) {
      // every request its own (the debug tap once); its contiguous K / V, scales and keys out, the card's pool in.
      // Beside the batched drafter a card more a group of up to 4 requests: the row card of the verify over several
      // requests (Qwen4ExpTpEngine::build_rows), a request's card at its 16 rows; past 4 requests one more, the 32-row
      // list's (its scratch, verify rows and crossings' landings at kTpRows rows). Past 8 requests the 64-row list's
      // card (kTpRows64 rows) and one row card at 16 rows for the steps of 2..4 requests.
      const bool head = mtp && p.holds_mtp(r);
      const size_t tap = debug_tap ? tap_bytes(c) : 0;
      const bool rows = dflash && rows_drafter(one);
      const bool wide = rows && one.seqs * kVerifyRows > kWideRows;
      const bool deep = rows && one.seqs * kVerifyRows > kTpRows;
      const uint32_t n = one.seqs + (rows ? (deep ? 2 : wide ? 3 : 1) : 0);
      const uint32_t cards32 = wide ? 1 : 0, all = deep ? kTpRows64 : kTpRows;
      // (the head's buffers above are already mtp_sizes' pool form: `one` holds several requests)
      const PersistentSizes flat = persistent_sizes(c1, pc, max_len), own = persistent_sizes(c, pc, max_len);
      dp.kv -= flat.kv_total() - own.kv_total();
      dp.kv *= n;
      dp.state *= n;
      dp.scratch = (dp.scratch - tap) * n + tap;
      dp.link *= n;
      for (uint32_t i = 0; i < cards32; ++i) {
        DevicePlan w32{}, w16{};
        add_groups(w32, verify_sizes(c, pc, all));
        add_groups(w16, verify_sizes(c, pc, kWideRows));
        dp.kv += w32.kv - w16.kv;
        dp.state += w32.state - w16.state;
        dp.scratch += w32.scratch - w16.scratch + scratch_sizes(c, max_len, all).total() -
                      scratch_sizes(c, max_len, kWideRows).total();
        dp.link += tp_crossing_bytes(one, true, false, all) - tp_crossing_bytes(one, true, false);
      }
      add_groups(dp, pool_sizes(c, pc, max_len, head ? &one : nullptr));
    }
    dp.decode_state = dp.state + dp.scratch + dp.link;
    out.push_back(dp);
  }
  return out;
}

ExpertBudget tp_expert_budget(const model::Qwen4ExpDesc& one, const model::Q4Placement& p, uint32_t max_len,
                              bool int8_head, bool mtp, bool prefill,
                              const std::array<size_t, model::kQ4TpCards>& device_bytes, size_t reserve, uint32_t pf_rows,
                              const model::DFlashDesc* dflash, loader::DraftFormat df_format) {
  const std::vector<DevicePlan> dp =
      tp_plan(one, p, max_len, int8_head, mtp, false, prefill, pf_rows, dflash, df_format);
  const model::Qwen4ExpDesc c = model::q4_tp_card(one, 0);
  ExpertBudget b;
  b.max_len = max_len;
  b.pf_rows = pf_rows;
  b.devices = model::kQ4TpCards;
  b.mtp = mtp;
  b.prefill = prefill;
  b.int8_head = int8_head;
  b.forms = one.forms;
  b.reserve = reserve;
  b.layers = one.layers;
  b.experts = one.experts;
  b.top_k = one.top_k;
  b.expert_bytes = loader::q4_expert_bytes_max(c);
  b.routed_total = size_t(model::kQ4TpCards) * loader::q4_routed_bytes(c);
  b.read_routed = one.experts ? loader::q4_routed_bytes(c) / one.experts * one.top_k : 0;
  size_t layer_reads = 0;
  for (uint32_t l = 0; l < one.layers; ++l) layer_reads += loader::q4_layer_read_per_token(c, l);
  b.read_non_routed = layer_reads - b.read_routed + loader::q4_final_mixer_bytes(c) + loader::q4_lm_head_bytes(c, int8_head);
  const loader::Q4LayerBytes mb = loader::q4_mtp_layer_bytes(one);
  b.read_mtp_step = mb.total() - mb.experts() + (one.experts ? mb.experts() / one.experts * one.top_k : 0) +
                    loader::q4_mtp_fc_offsets(one).total + loader::q4_final_mixer_bytes(one) +
                    loader::q4_lm_head_bytes(one, int8_head);
  size_t routed = 0;
  for (uint32_t l = 0; l < one.layers; ++l) routed += loader::q4_layer_bytes(c, l).experts();
  for (uint32_t r = 0; r < model::kQ4TpCards; ++r) {
    b.capacity[r] = device_bytes[r];
    b.first[r] = 0;
    b.end[r] = one.layers;
    for (uint32_t l = 0; l < one.layers; ++l) {
      b.per_count[r] += loader::q4_expert_bytes(c, l);
      if (c.forms.int3(l)) b.per_count3[r] += loader::q4_expert_bytes(c, l);
    }
    b.non_routed[r] = dp[r].total() - routed;
    const size_t used = b.non_routed[r] + reserve;
    b.cache[r] = used >= device_bytes[r] ? 0 : device_bytes[r] - used;
    if (prefill) ring_out_of_cache(b, r);
  }
  return b;
}

ExpertTier tp_fill_tier(const model::Qwen4ExpDesc& one, const ExpertBudget& b, uint32_t rank,
                        const std::vector<uint32_t>* counts, const std::string& forced) {
  ExpertBudget card = b;
  card.devices = 1;
  card.cache[0] = b.cache[rank];
  card.ring[0] = b.ring[rank];
  card.first[0] = 0;
  card.end[0] = one.layers;
  card.per_count[0] = b.per_count[rank];
  card.per_count3[0] = b.per_count3[rank];
  return fill_tier(one, card, counts, forced);
}

size_t tp_device_launches(const model::Qwen4ExpDesc& one) {
  size_t int3 = 0;   // an int3 layer's two rotations: q4_rot_x before the experts, q4_rot_h before their down
  for (uint32_t l = 0; l < one.layers; ++l) int3 += one.forms.int3(l) ? 2 : 0;
  return device_launches(one, model::Q4Placement::one(one), 0) + size_t(2) * one.layers + int3;
}

size_t tp_verify_launches(const model::Qwen4ExpDesc& one, uint32_t M, bool head) {
  return tp_device_launches(one) + (M > 1 ? 2 : 0) + (head ? 10 + M : 0);
}
size_t tp_wide_launches(const model::Qwen4ExpDesc& one, uint32_t M, bool head) {
  return tp_device_launches(one) + size_t(one.layers) + 1 + (head ? 10 + M : 0);
}

double tp_card_f(const ExpertBudget& b, uint32_t rank) {
  if (b.layers == 0 || b.experts == 0) return 0.0;
  const size_t n = std::min<size_t>(b.experts, b.cache[rank] / b.per_count[rank]);
  return double(n) / b.experts;
}

// --- the prompt pass's chunk rows ------------------------------------------------------------------------------
size_t pf_lend_bytes(const model::Qwen4ExpDesc& c, uint32_t max_len, uint32_t rows, const model::Qwen4ExpDesc* tp_one,
                     size_t ring) {
  const PrefillSizes s = prefill_sizes(c, max_len, rows);   // lend_regions' list (qwen4exp_prefill.cc)
  size_t b = s.xg + s.w + s.h + s.partials + s.slab + s.gdn + s.o + s.q16 + s.attn_out + s.idx_f32 + s.xn + s.x +
             s.down_f32 + s.y + 2 * ring;
  if (tp_one) {   // the chunks' fold slots and the down GEMM's rows (qwen4exp_tp_prefill.cc's lent regions)
    const TpPfDevSizes t = tp_pf_dev_sizes(*tp_one, rows, false);
    b += t.fold + t.yf;
    if (rows > kPfC) {   // and the prompt-only rows' tails past a kPfC-row walk's bytes
      const PrefillSizes n = prefill_sizes(c, max_len, kPfC);
      const TpPfDevSizes tn = tp_pf_dev_sizes(*tp_one, kPfC, false);
      b += (t.H1 - tn.H1) + (t.lists1 - tn.lists1) + (s.H - n.H) + (s.idx_q - n.idx_q) + (s.scores - n.scores) +
           (s.lists - n.lists) + (s.ab - n.ab) + (s.logits - n.logits);
    }
  } else if (rows > kPfC) {   // the prompt-only rows past a kPfC-row walk's bytes
    const PrefillSizes n = prefill_sizes(c, max_len, kPfC);
    b += (s.H - n.H) + (s.idx_q - n.idx_q) + (s.ab - n.ab) + (s.logits - n.logits);
  }
  return b;
}

uint32_t pf_widest_built(const model::Qwen4ExpDesc& d, bool tp, bool ple_bf16_scale,
                         std::function_ref<bool(const std::string&)> built) {
  namespace kq = kernels::qwen4exp;
  uint32_t widest = kPfC;
  for (const uint32_t w : {kPfCWide, uint32_t(8192), kPfCMax}) {
    std::vector<std::string> v =
        tp ? kq::tp_prefill_variants(d, ple_bf16_scale, w) : kq::prefill_variants(d, ple_bf16_scale, w);
    if (ple_bf16_scale) v.push_back(kq::pf_ple_gather_variant(true, w, true, kq::shapes(d)));   // --n-gram-location ssd
    if (!std::all_of(v.begin(), v.end(), built)) break;
    widest = w;
  }
  return widest;
}

uint32_t pf_asked_rows(uint32_t C, uint32_t widest) {
  const uint32_t rows = pf_wide_rows(C);
  if (rows > widest)
    throw std::runtime_error(std::format("--prefill-chunk {:d}: this model's prompt-pass binaries are built up to {:d} rows",
                                         C, widest));
  return rows;
}

bool all_resident(const model::Qwen4ExpDesc& d, const ExpertBudget& b, bool tp) {
  for (uint32_t i = 0; i < b.devices; ++i)
    if (b.cache[i] == 0) return false;
  if (!tp) return fill_tier(d, b, nullptr).host_bytes(d) == 0;
  for (uint32_t r = 0; r < b.devices; ++r)
    if (tp_fill_tier(d, b, r, nullptr).host_bytes(model::q4_tp_card(d, r)) != 0) return false;
  return true;
}

uint32_t auto_resident_len(const model::Qwen4ExpDesc& d, uint32_t floor, uint32_t cap, uint32_t rows,
                           std::function_ref<ExpertBudget(uint32_t len, uint32_t rows)> at, bool tp) {
  const auto resident = [&](uint32_t len, uint32_t r) {
    try {
      return all_resident(d, at(len, r), tp);
    } catch (const std::exception&) {   // the plan does not fit at all
      return false;
    }
  };
  uint32_t best = 0;
  for (uint32_t len = floor; len <= cap && resident(len, rows); len *= 2) best = len;
  if (best == 0 && d.seqs == 1 && rows > kPfC && resident(floor, kPfC)) best = floor;
  return best;
}

PfChunkChoice pf_chunk_choice(const model::Qwen4ExpDesc& d, const ExpertBudget& narrow, const ExpertBudget& wide,
                              const std::vector<uint32_t>* counts, bool tp, bool cpu) {
  const model::Qwen4ExpDesc c = tp ? model::q4_tp_card(d, 0) : d;
  const std::vector<uint32_t> none;
  const std::vector<uint32_t>& prof = counts ? *counts : none;
  // Project decode time from the actual permanent tier plus the scratch slots lent between prefills.
  // Permanent experts get full credit; volatile lent scratch experts get discounted credit so a wider
  // chunk cannot hide permanent-tier loss behind scratch capacity that prompts reclaim and refill.
  constexpr double kLendCredit = 0.85;
  const auto decode_ms = [&](const ExpertBudget& b) {
    const ExpertTier t = tp ? tp_fill_tier(d, b, 0, counts) : fill_tier(d, b, counts);
    size_t ring_bytes = 0;
    if (b.prefill && d.experts > 0) {
      uint32_t lo = d.experts;
      for (uint32_t l = b.first[0]; l < b.end[0]; ++l) lo = std::min(lo, t.n_vram(l));
      ring_bytes = pf_ring_buffer(c, lo);
    }
    const size_t n_layers = b.end[0] - b.first[0];
    std::vector<uint8_t> lent(size_t(t.layers) * t.experts, 0);
    if (b.cache[0] > 0 && b.expert_bytes > 0 && !t.rank.empty() && !c.forms.any_int3()) {
      const size_t lend_slots =
          pf_lend_bytes(c, b.max_len, b.pf_rows, tp ? &d : nullptr, ring_bytes) / b.expert_bytes;
      const std::vector<uint8_t> none_placed(n_layers * t.experts, 0);
      const std::vector<uint32_t> order = t.lend_order(b.first[0], uint32_t(n_layers), none_placed);
      const size_t take = std::min(lend_slots, order.size());
      for (size_t k = 0; k < take; ++k) {
        const uint32_t j = order[k];
        const uint32_t l = b.first[0] + j / t.experts, e = j % t.experts;
        lent[size_t(l) * t.experts + e] = 1;
      }
    }
    double hit = 0.0, all = 0.0;
    for (uint32_t l = 0; l < t.layers; ++l)
      for (uint32_t e = 0; e < t.experts; ++e) {
        const size_t idx = size_t(l) * t.experts + e;
        const double w = prof.empty() ? 1.0 : double(prof[idx]);
        all += w;
        if (t.resident(l, e)) hit += w;
        else if (lent[idx]) hit += w * kLendCredit;
      }
    const double h = all > 0.0 ? hit / all : 1.0, R = double(b.read_routed);
    const double host = kTierHostGbps + ((cpu && !tp) ? kTierCpuGbps : 0.0);
    return ((double(b.read_non_routed) + h * R) / kTierVramGbps + (1.0 - h) * R / host) / 1e6;
  };
  PfChunkChoice ch;
  ch.wide = wide.pf_rows;
  ch.narrow = narrow.pf_rows;
  ch.rows = narrow.pf_rows;
  ch.ms_narrow = decode_ms(narrow);
  ch.ms_wide = decode_ms(wide);
  bool room = true;
  for (uint32_t i = 0; i < narrow.devices; ++i) {
    const size_t lend_grow = pf_lend_bytes(c, narrow.max_len, wide.pf_rows, tp ? &d : nullptr, wide.ring[i]) -
                             pf_lend_bytes(c, narrow.max_len, narrow.pf_rows, tp ? &d : nullptr, narrow.ring[i]);
    ch.grow[i] = wide.non_routed[i] + 2 * wide.ring[i] - narrow.non_routed[i] - 2 * narrow.ring[i];
    ch.held[i] = ch.grow[i] - std::min(ch.grow[i], lend_grow);
    room = room && wide.cache[i] > 0;
  }
  // tp takes the wide chunk whenever every card keeps an expert cache (four chunks in flight
  // read the host experts' copies once a 16384 rows - a tp prompt of up to four 2048-row chunks
  // still walks 2048 rows, its tails lent); one card by the projection
  // and never the wide chunk that moves a routed expert off the cards when the narrow one keeps them all (a host
  // expert is read over PCIe 3.0, not VRAM; the projection above prices it far below its cost)
  const bool keeps = !all_resident(d, narrow, tp) || all_resident(d, wide, tp);
  ch.rows = room && keeps && (tp || ch.ms_wide <= ch.ms_narrow * (1.0 + kPfWideDecodeBar)) ? wide.pf_rows : narrow.pf_rows;
  return ch;
}

PfChunkChoice tp_chunk_choice(const model::Qwen4ExpDesc& d, uint32_t max_len,
                              std::function_ref<ExpertBudget(uint32_t rows)> at,
                              std::function_ref<bool(const ExpertBudget&)> host_fits,
                              const std::vector<uint32_t>* counts, uint32_t widest,
                              std::optional<std::function_ref<size_t(uint32_t rows)>> slab_bytes) {
  const ExpertBudget narrow = at(kPfC);
  if (widest >= kPfCMax)   // 16384 rows: only where every routed expert stays on the cards, decode level, the slabs kept
    if (const ExpertBudget b = at(kPfCMax); host_fits(b) && all_resident(d, b, true))
      if (const PfChunkChoice c = pf_chunk_choice(d, at(kPfCLong), b, counts, true);
          c.rows == kPfCMax && c.ms_wide <= c.ms_narrow * (1.0 + kPfWideDecodeBar) &&
          (!slab_bytes || (*slab_bytes)(kPfCMax) >= (*slab_bytes)(kPfCLong)))
        return c;
  if (max_len <= kPfCLongMaxLen && widest >= kPfCLong)
    if (const ExpertBudget b = at(kPfCLong); host_fits(b))
      if (const PfChunkChoice c = pf_chunk_choice(d, narrow, b, counts, true); c.rows == kPfCLong) return c;
  return pf_chunk_choice(d, narrow, at(kPfCWide), counts, true);
}

PfChunkChoice one_card_chunk_choice(const model::Qwen4ExpDesc& d, std::function_ref<ExpertBudget(uint32_t rows)> at,
                                    const std::vector<uint32_t>* counts, bool cpu, uint32_t widest, bool long_ok,
                                    std::function_ref<size_t(uint32_t rows)> slab_bytes) {
  const PfChunkChoice c = pf_chunk_choice(d, at(kPfC), at(kPfCWide), counts, false, cpu);
  if (long_ok && c.rows == kPfCWide && widest >= kPfCLong)
    if (const PfChunkChoice l = pf_chunk_choice(d, at(kPfCWide), at(kPfCLong), counts, false, cpu);
        l.rows == kPfCLong && slab_bytes(kPfCLong) >= slab_bytes(kPfCWide))
      return l;
  return c;
}

// --- the MTP head, the verify and draft lists ---------------------------------------------------------
MtpSizes mtp_sizes(const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows) {
  const size_t R = rows;
  MtpSizes s;
  s.hctl = sizeof(Control);
  // several requests: the head's K / V, scales and keys are the pool's (pool_sizes' mtp_*)
  const size_t own = pooled(d) ? 0 : max_len;
  s.kv = line(own * 2 * kv_row_bytes(d));
  s.kv_scale = line(own * 2 * kv_scale_row_bytes(d));
  s.idx_keys = line(own / d.idx_compress * idx_key_slot_bytes(d));
  s.idx_tail = size_t(kIdxTail) * d.idx_dim * 2;
  s.list = size_t(kListRow) * 4;
  s.diag = line(2 * 4);
  s.hh = (1 + R) * d.hc_n() * 2;
  s.xe = R * d.hidden * 2;
  s.xh = R * d.hc_n() * 2;
  s.fe = R * d.hidden * 4;
  s.fh = R * d.hc * d.hidden * 4;
  s.logits = size_t(kMaxDraft) * d.vocab * 4;
  s.routes = size_t(kMaxDraft) * kRouteWords * 4;   // draft step i's route row (the head's MoE)
  return s;
}

size_t gdn_pend_layer_bytes(const model::Qwen4ExpDesc& d) {
  return size_t{64} * (d.gdn_k_heads + d.gdn_v_heads) * d.gdn_head * 2 + size_t{64} * d.gdn_v_heads * 2 * 4;
}
size_t gdn_pend_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p) {
  const uint32_t gdn = p.layers - count_qsa(d, 0, p.layers);
  return line(size_t(gdn) * 2 * gdn_pend_layer_bytes(d));
}

size_t ple_verify_bytes(const model::Qwen4ExpDesc& d, uint32_t rows) {
  return d.has_ple() ? 2 * size_t(rows) * d.hc_n() * 2 : 0;
}

VerifySizes verify_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t rows) {
  VerifySizes s;
  s.gdn_pend = gdn_pend_bytes(d, p);
  s.ple_gated = s.ple_gn = ple_verify_bytes(d, rows) / 2;
  if (rows > kVerifyRows) s.wide_idx = size_t(count_qsa(d, 0, p.layers)) * rows * d.idx_n() * 4;
  return s;
}

uint32_t pool_pages(const model::Qwen4ExpDesc& d, uint32_t max_len) {
  if (!pooled(d)) return 0;
  if (d.pool_pages != 0) return d.pool_pages;
  const uint32_t seg = std::max<uint32_t>(d.pool_seg, 1);
  return (kv_pages(max_len) + seg - 1) / seg * seg;
}

PoolSizes pool_sizes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                     const model::Qwen4ExpDesc* head, uint32_t pages) {
  if (d.seqs > kMaxSeqs)
    throw std::invalid_argument("qwen4exp::pool_sizes: " + std::to_string(d.seqs) + " requests, at most " +
                                std::to_string(kMaxSeqs));
  const size_t rows = size_t(pages != 0 ? pages : pool_pages(d, max_len)) * kKvPage, qsa = count_qsa(d, 0, p.layers);
  PoolSizes s;
  s.kv = line(qsa * rows * 2 * kv_row_bytes(d));
  s.kv_scale = line(qsa * rows * 2 * kv_scale_row_bytes(d));
  s.idx_keys = line(qsa * (rows / d.idx_compress) * idx_key_slot_bytes(d));
  s.mtp_kv = line(head ? rows * 2 * kv_row_bytes(*head) : 0);
  s.mtp_kv_scale = line(head ? rows * 2 * kv_scale_row_bytes(*head) : 0);
  s.mtp_idx_keys = line(head ? rows / d.idx_compress * idx_key_slot_bytes(*head) : 0);
  s.page_table = size_t(d.seqs) * kv_pages(max_len) * 4;
  return s;
}

std::vector<size_t> pool_page_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p,
                                    const model::Qwen4ExpDesc* head) {
  std::vector<size_t> b;
  const auto kv = [&](const model::Qwen4ExpDesc& x) {
    b.push_back(size_t(kKvPage) * kv_row_bytes(x));   // K
    b.push_back(size_t(kKvPage) * kv_row_bytes(x));   // V
    if (kv_scale_row_bytes(x) != 0) {
      b.push_back(size_t(kKvPage) * kv_scale_row_bytes(x));
      b.push_back(size_t(kKvPage) * kv_scale_row_bytes(x));
    }
    b.push_back(size_t(kKvPage / d.idx_compress) * idx_key_slot_bytes(x));
  };
  for (uint32_t l = 0; l < p.layers; ++l)
    if (d.is_qsa(l)) kv(d);
  if (head) kv(*head);
  return b;
}

PoolSeg pool_seg(const model::Qwen4ExpDesc& d, bool tp, bool mtp) {
  std::array<std::vector<size_t>, model::kQ4TpCards> cards;
  std::vector<size_t> all;
  for (uint32_t r = 0; r < (tp ? model::kQ4TpCards : 1u); ++r) {
    const model::Qwen4ExpDesc c = tp ? model::q4_tp_card(d, r) : d;
    cards[r] = pool_page_bytes(c, model::Q4Placement::one(c), mtp && (!tp || r == 1) ? &d : nullptr);
    all.insert(all.end(), cards[r].begin(), cards[r].end());
  }
  PoolSeg s;
  s.pages = runtime::seg_pages(all, vm_page);
  for (uint32_t r = 0; r < model::kQ4TpCards; ++r)
    for (const size_t b : cards[r]) s.bytes[r] += b * s.pages;
  return s;
}

ElasticPlan elastic_plan(const ExpertBudget& b, const std::array<size_t, model::kQ4TpCards>& seg_bytes, uint32_t want) {
  ElasticPlan e;
  uint32_t n = want;
  const size_t x = b.expert_bytes, E = b.experts;
  for (uint32_t r = 0; r < b.devices; ++r) {
    if (seg_bytes[r] == 0) return {};
    const size_t pre = b.cache[r] + 2 * b.ring[r];   // the cache before the ring
    // every expert resident at this budget: the segments only take what is left over
    const bool all = b.ring[r] == 0 && b.cache[r] >= E * b.per_count[r];
    e.floor[r] = all ? E * b.per_count[r] : (b.prefill ? 2 : 1) * E * x;
    n = std::min<uint64_t>(n, pre > e.floor[r] ? (pre - e.floor[r]) / seg_bytes[r] : 0);
  }
  e.segments = n;
  for (uint32_t r = 0; r < b.devices; ++r) e.bytes[r] = size_t(n) * seg_bytes[r];
  return e;
}

ExpertBudget with_elastic(ExpertBudget b, const std::array<size_t, model::kQ4TpCards>& seg_bytes, uint32_t segments) {
  for (uint32_t r = 0; r < b.devices; ++r) {
    if (segments == 0) break;
    const size_t pre = b.cache[r] + 2 * b.ring[r];
    b.elastic[r] = size_t(segments) * seg_bytes[r];
    b.cache[r] = pre - b.elastic[r];
    b.ring[r] = 0;
    if (b.prefill) ring_out_of_cache(b, r);
  }
  return b;
}

size_t verify_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t M) {
  size_t n = device_launches(d, p, dev, false);
  if (M > 1 && d.has_ple()) n += 2;          // q4_pf_ple's three for the block
  if (dev + 1 == p.devices) n += 10 + M;     // the head's KV pass
  return n;
}
size_t verify_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t M) {
  size_t n = 0;
  for (uint32_t dev = 0; dev < p.devices; ++dev) n += verify_device_launches(d, p, dev, M);
  return n;
}
size_t wide_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, uint32_t M,
                            bool head) {
  size_t n = device_launches(d, p, dev, false) + 2 * p.layers;   // the MoE's plan and finish a layer
  if (d.has_ple()) n += 1;                                         // q4_pf_ple's gate and conv for the block
  if (head && dev + 1 == p.devices) n += 10 + M;                   // the head's KV pass
  return n;
}
size_t commit_device_launches(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t dev, bool head) {
  size_t n = count_qsa(d, 0, p.layers);
  if (d.has_ple()) n += 1;
  if (head && dev + 1 == p.devices) n += 1;
  return n;
}
// A dense head (the model's MLP kind): gate||up, prep_silu_mul, down for the router, q4_route and the MoE's two.
size_t draft_launches(bool select, bool dense_head) { return 29 + (select ? 3 : 0) - (dense_head ? 1 : 0); }
// The head's pass: combine; q4_mtp_norm, q4_mtp_fuse, the gated residual (4), pf_attn_prep, q4_qsa_prep and _ring; the
// slab + pf_gemm pairs of fc_embedding and fc_hidden (hidden columns each), the k||v columns and the indexer - 25 at
// Flash-Next's widths.
size_t mtp_prefill_launches(const model::Qwen4ExpDesc& d, uint32_t pos, uint32_t C) {
  if (mtp_prefill_rows(pos, C) == 0) return 1;
  const size_t slabs = 2 * 2 * pf_slabs(d.hidden) + 2 * pf_slabs(2 * d.kv_n()) + 2 * pf_slabs(d.idx_n());
  return 1 + 1 + 1 + 4 + 3 + slabs;
}

// --- prefix-cache snapshots ---------------------------------------------------------------------------
const char* snap_tensor_name(SnapTensor t) {
  const char* name = common::enum_name(t);
  return name ? name : "?";
}

namespace {
size_t key_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.idx_dim) * 2; }            // 256: a raw key (a block key: idx_key_slot_bytes)
size_t conv_row_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.conv_rows()) * 2; }   // 20,480
size_t ple_row_bytes(const model::Qwen4ExpDesc& d) { return size_t(d.hc_n()) * 2; }         // 20,480
// Layer l's index among the layers of its kind (QSA or GDN): its slice of the group.
uint32_t on_device_index(const model::Qwen4ExpDesc& d, uint32_t l) { return d.is_qsa(l) ? d.qsa_before(l) : d.gdn_before(l); }
uint32_t slot_of(int64_t q, uint32_t slots) { return uint32_t(((q % int64_t(slots)) + int64_t(slots)) % int64_t(slots)); }
// Ring rows of positions [q0, q1) of a `slots`-slot ring of `row`-byte rows at `base` (slot q % slots), split where
// the slots wrap; a position below 0 is a zero run of its own slot (so a load writes the host's bytes back there).
void ring_rows(std::vector<SnapRun>& runs, SnapTensor t, size_t base, size_t row, uint32_t slots,
               int64_t q0, int64_t q1) {
  for (int64_t q = q0; q < q1;) {
    const uint32_t slot = slot_of(q, slots);
    if (q < 0) {
      runs.push_back({t, base + size_t(slot) * row, row, true, false});
      ++q;
      continue;
    }
    const uint32_t n = uint32_t(std::min<int64_t>(q1 - q, int64_t(slots - slot)));
    runs.push_back({t, base + size_t(slot) * row, size_t(n) * row, false, false});
    q += n;
  }
}
// The open block's raw keys of positions [4 floor(o / 4), o) (slot q % kIdxTail), then pad rows to kSnapTailRows.
void tail_rows(std::vector<SnapRun>& runs, const model::Qwen4ExpDesc& d, SnapTensor t, size_t base,
               int64_t o) {
  const size_t row = key_bytes(d);
  const int64_t b = o <= 0 ? 0 : o / d.idx_compress * d.idx_compress;
  const uint32_t n = o <= 0 ? 0 : uint32_t(o - b);
  ring_rows(runs, t, base, row, kIdxTail, b, b + n);
  if (n < kSnapTailRows) runs.push_back({t, 0, size_t(kSnapTailRows - n) * row, false, true});
}
}  // namespace

size_t state_snapshot_bytes(const model::Qwen4ExpDesc& d, bool mtp) {
  const size_t gdn = d.gdn_before(d.layers), qsa = d.qsa_before(d.layers);
  size_t b = gdn * (gdn_state_bytes_per_layer(d) + size_t(d.conv_taps - 1) * conv_row_bytes(d));
  if (d.ple_layer < d.layers) b += 2 * 4 + size_t(d.ple_ring()) * ple_row_bytes(d);
  b += qsa * kSnapTailRows * key_bytes(d);
  if (mtp) b += kSnapTailRows * key_bytes(d) + size_t(d.hc_n()) * 2;
  return b;
}

size_t kv_snapshot_bytes(const model::Qwen4ExpDesc& d, uint32_t begin, uint32_t end, bool mtp) {
  const size_t layers = size_t(d.qsa_before(d.layers)) + (mtp ? 1 : 0);
  const size_t n = end - begin, blocks = end / d.idx_compress - begin / d.idx_compress;
  return layers * (n * 2 * (kv_row_bytes(d) + kv_scale_row_bytes(d)) + blocks * idx_key_slot_bytes(d));
}

std::vector<SnapRun> state_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t pos, bool mtp) {
  model::validate(p, d);
  std::vector<SnapRun> runs;
  const int64_t P = pos;
  // GDN states, layer order (a layer's whole state: one run).
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.is_qsa(l)) continue;
    runs.push_back({SnapTensor::GdnState, size_t(on_device_index(d, l)) * gdn_state_bytes_per_layer(d),
                    gdn_state_bytes_per_layer(d), false, false});
  }
  // Their conv rows p - 3 .. p - 1 (kConvRing slots: gdn_step's window).
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (d.is_qsa(l)) continue;
    ring_rows(runs, SnapTensor::ConvRing, size_t(on_device_index(d, l)) * conv_ring_bytes_per_layer(d),
              conv_row_bytes(d), kConvRing, P - int64_t(d.conv_taps - 1), P);
  }
  // The PLE layer: ids p - 1, p - 2 (that order), then its conv rows p - 9 .. p - 1.
  if (d.ple_layer < d.layers) {
    for (int64_t q : {P - 1, P - 2}) runs.push_back({SnapTensor::PleIds, size_t(slot_of(q, kPleRing)) * 4, 4, q < 0, false});
    ring_rows(runs, SnapTensor::PleRing, kPleConvOff, ple_row_bytes(d), kPleRing, P - int64_t(d.ple_ring()), P);
  }
  // QSA layers: the open block's raw keys.
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.is_qsa(l)) continue;
    tail_rows(runs, d, SnapTensor::IdxTail, size_t(on_device_index(d, l)) * kIdxTail * key_bytes(d), P);
  }
  if (mtp) {   // the head, one position behind; then R_{p-1}
    tail_rows(runs, d, SnapTensor::MtpIdxTail, 0, P - 1);
    runs.push_back({SnapTensor::MtpHidden, 0, size_t(d.hc_n()) * 2, false, false});
  }
  return runs;
}

std::vector<SnapRun> kv_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len,
                             uint32_t begin, uint32_t end, bool mtp) {
  model::validate(p, d);
  // TODO(gcc17): pre on this declaration crashes GCC 16.2 (gimple_add_tmp_var); recheck and move the checks to pre
  contract_assert(begin <= end && end <= max_len && begin % d.idx_compress == 0);
  std::vector<SnapRun> runs;
  if (begin == end) return runs;
  const size_t row = kv_row_bytes(d), rows = size_t(max_len) * row, n = end - begin;
  const uint32_t b0 = begin / d.idx_compress, b1 = end / d.idx_compress;
  for (uint32_t l = 0; l < d.layers; ++l) {
    if (!d.is_qsa(l)) continue;
    const size_t base = size_t(on_device_index(d, l)) * 2 * rows;
    runs.push_back({SnapTensor::Kv, base + size_t(begin) * row, n * row, false, false});          // K
    runs.push_back({SnapTensor::Kv, base + rows + size_t(begin) * row, n * row, false, false});   // V
  }
  const size_t srow = kv_scale_row_bytes(d), scales = size_t(max_len) * srow;
  if (srow != 0)   // int8 KV: each layer's K scales then its V scales, after every layer's rows
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (!d.is_qsa(l)) continue;
      const size_t base = size_t(on_device_index(d, l)) * 2 * scales;
      runs.push_back({SnapTensor::KvScale, base + size_t(begin) * srow, n * srow, false, false});
      runs.push_back({SnapTensor::KvScale, base + scales + size_t(begin) * srow, n * srow, false, false});
    }
  const size_t kb = idx_key_slot_bytes(d), keys = size_t(max_len / d.idx_compress) * kb;
  if (b1 > b0)
    for (uint32_t l = 0; l < d.layers; ++l) {
      if (!d.is_qsa(l)) continue;
      runs.push_back({SnapTensor::IdxKeys, size_t(on_device_index(d, l)) * keys + size_t(b0) * kb,
                      size_t(b1 - b0) * kb, false, false});
    }
  if (mtp) {   // the head's, last: K, V (int8: their scales), then its keys
    runs.push_back({SnapTensor::MtpKv, size_t(begin) * row, n * row, false, false});
    runs.push_back({SnapTensor::MtpKv, rows + size_t(begin) * row, n * row, false, false});
    if (srow != 0) {
      runs.push_back({SnapTensor::MtpKvScale, size_t(begin) * srow, n * srow, false, false});
      runs.push_back({SnapTensor::MtpKvScale, scales + size_t(begin) * srow, n * srow, false, false});
    }
    if (b1 > b0) runs.push_back({SnapTensor::MtpIdxKeys, size_t(b0) * kb, size_t(b1 - b0) * kb, false, false});
  }
  return runs;
}

std::vector<SnapRun> paged_kv_runs(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t rows,
                                   uint32_t begin, uint32_t end, bool mtp, const std::vector<uint32_t>& pages) {
  // TODO(gcc17): pre on this declaration crashes GCC 16.2 (gimple_add_tmp_var); recheck and move the checks to pre
  contract_assert(rows % kKvPage == 0 && kv_pages(end) <= pages.size());
  std::vector<SnapRun> out;
  for (const SnapRun& r : kv_runs(d, p, rows, begin, end, mtp)) {
    // the run's element (a row of K / V or scales, a block's key), its first logical index and its slice's base
    const bool keys = r.tensor == SnapTensor::IdxKeys || r.tensor == SnapTensor::MtpIdxKeys;
    const bool scales = r.tensor == SnapTensor::KvScale || r.tensor == SnapTensor::MtpKvScale;
    const size_t e = keys ? idx_key_slot_bytes(d) : scales ? kv_scale_row_bytes(d) : kv_row_bytes(d);
    const uint32_t first = keys ? begin / d.idx_compress : begin, unit = keys ? kKvPage / d.idx_compress : kKvPage;
    const size_t base = r.offset - size_t(first) * e, count = r.bytes / e;
    for (size_t i = first; i < first + count;) {
      const size_t n = std::min<size_t>(first + count - i, unit - i % unit);
      const size_t phys = size_t(pages[i / unit]) * unit + i % unit;
      out.push_back({r.tensor, base + phys * e, n * e, false, false});
      i += n;
    }
  }
  return out;
}

size_t snap_tensor_bytes(const model::Qwen4ExpDesc& d, const model::Q4Placement& p, uint32_t max_len, SnapTensor t) {
  const PersistentSizes s = persistent_sizes(d, p, max_len);
  switch (t) {
    case SnapTensor::Kv: return s.kv;
    case SnapTensor::IdxKeys: return s.idx_keys;
    case SnapTensor::IdxTail: return s.idx_tail;
    case SnapTensor::GdnState: return s.gdn_state;
    case SnapTensor::ConvRing: return s.conv_ring;
    case SnapTensor::PleIds:
    case SnapTensor::PleRing: return s.ple;
    case SnapTensor::MtpKv: return size_t(max_len) * 2 * kv_row_bytes(d);
    case SnapTensor::KvScale: return s.kv_scale;
    case SnapTensor::MtpKvScale: return mtp_sizes(d, max_len).kv_scale;
    case SnapTensor::MtpIdxKeys: return size_t(max_len / d.idx_compress) * idx_key_slot_bytes(d);
    case SnapTensor::MtpIdxTail: return size_t(kIdxTail) * key_bytes(d);
    case SnapTensor::MtpHidden: return size_t(d.hc_n()) * 2;
  }
  return 0;
}

}  // namespace runtime::qwen4exp
