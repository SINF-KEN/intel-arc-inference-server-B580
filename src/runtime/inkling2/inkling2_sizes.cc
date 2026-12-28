#include "runtime/inkling2/inkling2_sizes.h"

#include <algorithm>
#include <stdexcept>

#include "runtime/batch_rows.h"
#include "runtime/control.h"
#include "kernels/dflash_dims.h"
#include "runtime/dflash/dflash_control.h"
#include "runtime/dflash/dflash_sizes.h"
#include "runtime/inkling2/inkling2_prefill.h"
#include "runtime/inkling2/inkling2_tp_split.h"
#include "runtime/prefill/fp32_operands.h"
#include "runtime/tp_protocol.h"

namespace runtime::inkling2 {
namespace {
using D = model::Inkling2Desc;
using L = loader::Inkling2WeightLayout;
}  // namespace

MemoryComponents Sizes::memory() const {
  MemoryComponents m;
  m.model = weights.model + weights.layers + weights.prompt_int8 + weights.prompt_experts + weights.candidate_head;
  m.kv = gs::bytes(persistent, gs::Group::Kv);
  m.decode_state = gs::bytes(persistent, gs::Group::State) + gs::bytes(scratch) + gs::bytes(tp);
  m.prefill_scratch = gs::bytes(prefill) + gs::bytes(prefill_b) + shadow.snapshot_shadow;
  m.drafter = weights.draft + gs::bytes(draft);
  return m;
}

Sizes sizes(const D& d, const L& layout, uint32_t max_len, bool draft, uint32_t prefill_rows, bool kv8, bool int8_pass,
            const Tp& tp) {
  if (!max_len || max_len > D::trained_max_len)
    throw std::invalid_argument("Inkling --max-len must be within its trained context");
  if (draft && !layout.bytes[L::kDraft])
    throw std::invalid_argument("Inkling drafter weights are missing. Use --spec off or restore mtp.safetensors.");

  Sizes out;
  const bool dflash = d.draft.form == model::DFlashForm::Vllm;   // the DFlash 2 drafter, not DSpark
  if (prefill_rows) out.prefill = prefill_sizes(max_len, prefill_rows, draft, tp, dflash);
  size_t layer_bytes = 0;
  for (uint32_t l = 0; l < D::layers; ++l) layer_bytes += layout.bytes[L::kFirstLayer + l];
  out.weights = {layout.bytes[L::kModel], layer_bytes, draft ? layout.bytes[L::kDraft] : 0};
  out.weights.candidate_head = kCandidateHeadBytes;
  if (int8_pass && prefill_rows) {
    const size_t rows = (size_t(prefill_rows) + 255) / 256 * 256;   // the int8 GEMM's 256-row tiles
    out.weights.prompt_int8 = D::layers * int8_layer_bytes(tp);
    // under ink_mix / ink_ctrl the glue writes its three streams' rows (q, k, v inputs) one after the other
    const bool glue_q = fp32_op(prefill::kInkMix, tp) || fp32_op(prefill::kInkCtrl, tp);
    out.prefill.int8_rows = rows * (glue_q ? std::max<size_t>(D::q_n, 3 * D::hidden) : D::q_n);
    out.prefill.int8_scales = rows * (glue_q ? 3 : 1) * sizeof(float);
    // ink_wo: the flash's gated output as fp32 rows, the quantiser before wo reads them
    if (fp32_op(prefill::kInkWo, tp)) out.prefill.int8_f32 = rows * D::q_n * sizeof(float);
    if (tp.on()) {
      uint32_t fp4 = 0;
      for (uint32_t l = 0; l < D::layers; ++l) fp4 += d.expert_format[l] == common::ExpertFpFormat::Nvfp4;
      out.weights.prompt_experts = size_t(fp4) * D::experts * s4_expert_bytes(tp);
      out.prefill.int8_scales = rows * (D::hidden / 64) * sizeof(float);   // ink_quant_rot_g64's a 64-k group
    }
  }
  auto& p = out.persistent;
  const size_t kv_row = tp.kv_n() * 2;
  constexpr size_t conv_rows = (D::conv_taps - 1) * sizeof(float);
  p.control = sizeof(Control);
  p.full_k = p.full_v = size_t(d.full_visits) * max_len * (kv8 ? tp.kv_n() : kv_row);
  if (kv8) p.full_k_scale = p.full_v_scale = size_t(d.full_visits) * max_len * tp.kv_heads() * 2;
  p.ring_k = p.ring_v = size_t(d.window_visits) * kRing * kv_row;
  p.conv_k = p.conv_v = D::visit_count * tp.kv_n() * conv_rows;
  p.conv_attn = p.conv_mlp = D::visit_count * D::hidden * conv_rows;

  // The developer prompt path uses verify-width rows. Pending convolution
  // inputs are separate from the committed three-row histories.
  auto& s = out.scratch;
  constexpr size_t m = kRows;
  s.residual = m * D::hidden * 6 * 4;
  s.block_bank = m * D::hidden * (D::layers / D::block_layers + 1) * 4;
  s.messages = m * (D::core_end - D::core_start) * 4 * D::hidden * 4;
  s.controller = m * (D::hidden * 12 * sizeof(float) + 3 * D::controller_rank * sizeof(uint16_t));
  s.inputs = m * (3 * D::hidden + D::q_n) * 2;
  s.projections = m * (2 * tp.q_n() + 2 * tp.kv_n() + tp.rel_n() + 64) * 4;
  s.full_taps = m * 2 * 64 * 4;
  s.attention_parts = m * tp.q_heads() * kPartitions * (D::head_dim + 2) * 4;
  s.attn_output = m * tp.q_n() * 2;
  s.routes = D::visit_count * m * 32 * sizeof(uint32_t);
  s.expert_union = m * D::top_k * 2 * sizeof(uint32_t);
  s.expert_hidden = m * D::top_k * tp.inter() * 2;
  s.expert_output = m * D::top_k * D::hidden * 4;
  s.pending_conv = D::visit_count * m * 2 * (tp.kv_n() + D::hidden) * 4;
  s.logits = m * D::head_rows * 4;
  s.argmax_parts = m * ((D::head_rows + 1023) / 1024) * 2 * sizeof(uint32_t);
  s.step_io = sizeof(StepIo);
  if (draft) s.draft_taps = m * d.draft.taps.size() * D::hidden * 2;
  s.head_candidates = kCandidateParts + kCandidateIds + kCandidateWeights + kCandidateScales + kCandidateScores;
  if (tp.on()) {
    const runtime::tp::Layout cross{D::hidden, 1, kTpFoldG};
    out.tp = {cross.total_bytes(), cross.counter_bytes(), runtime::tp::kStateWords * sizeof(uint32_t),
              m * D::hidden * sizeof(float)};
  }
  if (draft && dflash) {
    // five rings of the last 2048 positions and no per-position cache (every layer slides); the block's
    // scratch in df_prep's form (dflash_capture.cc's): block_hidden holds resid and h (fp32), x and xa (bf16) and the
    // conv coefficients; block_projections the linears' fp32 outputs, q and the block's own k / v; context_mix the commit's
    // fc rows (fp32), their hidden_norm (bf16) and a layer's k / v; markov the selector's hidden projection, candidates,
    // unary logits and top-k parts; draft_logits the head over the 7 draft rows.
    namespace kd = kernels::dflash;
    const auto& f = d.draft;
    const auto sz = dflash::sizes(f, D::hidden, D::head_rows, max_len, layout.draft_format);
    const bool int4 = layout.draft_format == loader::DraftFormat::Int4G64;
    const uint32_t fc_slices = int4 ? kd::int4_slices(f.fc_k(D::hidden), f.hidden) : 1;
    const size_t H = f.hidden;
    const size_t R = m - 1, chunks = (D::head_rows + kd::kTopkChunk - 1) / kd::kTopkChunk;
    auto& x = out.draft;
    x.draft_control = sizeof(dflash::DFlashCtl) + sizeof(dflash::DFlashDraftOut);
    x.draft_ring_k = x.draft_ring_v = size_t(f.layers) * kDraftRing * f.kv_n() * 2;
    x.rope = f.head_dim / 2 * 4;   // inv_freq: df_prep / df_proj_wide compute the angles (ROPE_INV)
    x.block_hidden = sz.resid + sz.h + sz.x + sz.xa + sz.co;
    x.block_projections = sz.gout + sz.q + sz.kb + sz.vb;
    x.draft_parts = size_t(f.q_heads) * (kDraftRing / kd::kAttnPb) * m * (f.head_dim + 2) * 4;
    x.context_mix = m * H * (fc_slices * 4 + 2) + sz.kv / f.layers;
    x.markov = sz.hid + 2 * R * kd::kTopK * 4 + R * chunks * kd::kTopK * 2 * 4;
    x.draft_logits = R * D::head_rows * 4;
  } else if (draft) {
    const size_t draft_kv_row = tp.draft_kv_n() * 2;   // the card's heads of the drafter's caches
    auto& x = out.draft;
    x.draft_control = sizeof(dflash::DFlashCtl) + sizeof(dflash::DFlashDraftOut);
    x.draft_ring_k = x.draft_ring_v = 2 * kDraftRing * draft_kv_row;
    x.draft_tap = d.draft.taps.size() * D::hidden * 2;
    x.draft_full_k = x.draft_full_v = size_t(max_len) * draft_kv_row;
    x.rope = (size_t(max_len) + d.draft.block) * D::head_dim * 4;
    x.block_hidden = m * (D::hidden * 3 + D::draft_inter) * 4;
    x.block_projections = m * (D::q_n + 2 * D::kv_n + 2 * D::draft_inter) * 4;
    x.draft_parts = m * D::q_heads * kDraftPartitions * (D::head_dim + 2) * 4;
    x.context_mix = m * (D::hidden + 2 * D::kv_n) * 4;
    x.markov = (m * 3 + 3) * D::markov_rank * 4;
    x.draft_logits = (m + 2) * D::head_rows * 4;
  }
  if (prefill_rows) {   // tp: two images of the state buffers (Engine::shadow_image); one card: one of a snapshot's state
    const auto& x = out.draft;
    const size_t rings = tp.on() ? p.ring_k + p.ring_v : 2 * size_t(d.window_visits) * (D::window - 1) * kv_row;
    out.shadow.snapshot_shadow = (tp.on() ? 2 : 1) * (rings + p.conv_k + p.conv_v + p.conv_attn + p.conv_mlp +
                                                      x.draft_ring_k + x.draft_ring_v + x.draft_tap);
  }
  if (prefill_rows && tp.on()) out.prefill_b = out.prefill;
  return out;
}

std::array<Sizes, 2> tp_sizes(const D& d, const L& layout, uint32_t max_len, bool draft, uint32_t prefill_rows, bool kv8,
                              bool int8_pass) {
  std::array<Sizes, 2> out;
  for (uint32_t r = 0; r < 2; ++r)
    out[r] = sizes(d, tp_weights(d, layout, r).layout, max_len, draft, prefill_rows, kv8, int8_pass, Tp{r, 2});
  return out;
}

Sizes pool_sizes(const D& d, const L& layout, const PoolShape& pool, bool draft, uint32_t prefill_rows, bool kv8,
                 bool int8_pass, const Tp& tp) {
  Sizes out = sizes(d, layout, pool.cap, draft, prefill_rows, kv8, int8_pass, tp);
  const uint32_t n = pool.seqs;
  auto& p = out.persistent;
  const size_t full = d.full_visits, positions = pool.positions();
  p.full_k = p.full_v = full * positions * (kv8 ? tp.kv_n() : tp.kv_n() * 2);
  if (kv8) p.full_k_scale = p.full_v_scale = full * positions * tp.kv_heads() * 2;
  p.control = (n + 1) * sizeof(Control);   // a request's each, and the row step's
  p.ring_k *= n;
  p.ring_v *= n;
  p.conv_k *= n;
  p.conv_v *= n;
  p.conv_attn *= n;
  p.conv_mlp *= n;
  p.page_table = size_t(n) * kv_pages(pool.cap) * sizeof(uint32_t);
  p.row_table = sizeof(BatchRowTable);
  // the verify scratch a row (every term sizes() gives at kRows rows) at the row step's kStepRows
  auto& sc = out.scratch;
  for (size_t ScratchSizes::*f : {&ScratchSizes::residual, &ScratchSizes::block_bank, &ScratchSizes::messages,
                                  &ScratchSizes::controller, &ScratchSizes::inputs, &ScratchSizes::projections,
                                  &ScratchSizes::full_taps, &ScratchSizes::attention_parts, &ScratchSizes::attn_output,
                                  &ScratchSizes::routes, &ScratchSizes::expert_union, &ScratchSizes::expert_hidden,
                                  &ScratchSizes::expert_output, &ScratchSizes::pending_conv, &ScratchSizes::logits,
                                  &ScratchSizes::argmax_parts, &ScratchSizes::draft_taps})
    sc.*f = sc.*f / kRows * kStepRows;
  if (tp.on()) {   // the 16-row step's part, and its crossings' own landing and counters
    const runtime::tp::Layout wide{D::hidden, 1, kTpFoldG, kStepRows};
    out.tp.tp_part = out.tp.tp_part / kRows * kStepRows;
    out.tp.tp_landing_wide = wide.total_bytes();
    out.tp.tp_sum_ctr_wide = wide.counter_bytes();
  }
  // the row table's host image, the 16-row step's ids (Control::wide_cur / wide_out's images); the drafter's tables'
  // (the batched draft's and the rows commit's, one of each a group)
  sc.step_io = (n + 1) * sizeof(StepIo) + sizeof(BatchRowTable) + 2 * kStepRows * sizeof(uint32_t) +
               (draft ? seqs_tables(n) * kSeqsTableBytes : 0);
  if (draft) {
    namespace kd = kernels::dflash;
    auto& x = out.draft;
    const size_t R = kDraftSeqsRows - 1, chunks = (D::head_rows + kd::kTopkChunk - 1) / kd::kTopkChunk;
    const size_t hid = x.markov - 2 * (kRows - 1) * kd::kTopK * 4 - (kRows - 1) * chunks * kd::kTopK * 2 * 4;
    x.draft_control *= n;
    x.context_mix = x.context_mix / kRows * kStepRows;   // the rows commit's context over a row step's rows
    x.draft_ring_k *= n;
    x.draft_ring_v *= n;
    x.block_hidden *= kDraftSeqs;
    x.block_projections *= kDraftSeqs;
    x.draft_parts *= kDraftSeqs;
    x.markov = hid * kDraftSeqs + 2 * R * kd::kTopK * 4 + R * chunks * kd::kTopK * 2 * 4;
    x.draft_logits = R * D::head_rows * 4;
    x.seqs = seqs_tables(n) * kSeqsTableBytes;
    // the candidate head's chunk parts and candidates at the batched draft's rows (the verify's working set after)
    sc.head_candidates = std::max(sc.head_candidates, (kCandidateParts + kCandidateIds) / kRows * kDraftSeqsRows);
  }
  return out;
}

namespace {
// pool_that_fits' bisection: every term grows with the pages (the KV, and the cap-sized terms while the cap does).
template <class Fits>
PoolShape largest_pool(uint32_t seqs, uint32_t limit, Fits fits) {
  const uint32_t top = std::min(limit, D::trained_max_len) / kMaxLenQuantum * kMaxLenQuantum;
  const auto shape = [&](uint32_t pages) { return PoolShape{seqs, pages, std::min(pages * kKvPage, top)}; };
  uint32_t lo = kv_pages(std::min(kMinAutoMaxLen, top)), hi = seqs * kv_pages(top);
  if (!fits(shape(lo))) return {seqs, 0, 0};
  while (lo < hi) {   // invariant: lo fits
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (fits(shape(mid))) lo = mid;
    else hi = mid - 1;
  }
  return shape(lo);
}
}  // namespace

PoolShape pool_that_fits(const D& d, const L& layout, uint32_t seqs, size_t capacity, size_t reserve, uint32_t limit,
                         bool draft, uint32_t prefill_rows, bool kv8, bool int8_pass) {
  if (capacity < reserve) return {seqs, 0, 0};
  return largest_pool(seqs, limit, [&](const PoolShape& s) {
    return pool_sizes(d, layout, s, draft, prefill_rows, kv8, int8_pass).memory().total() <= capacity - reserve;
  });
}

PoolShape tp_pool_that_fits(const D& d, const L& layout, uint32_t seqs, size_t capacity, size_t reserve,
                            uint32_t limit, bool draft, uint32_t prefill_rows, bool kv8, bool int8_pass,
                            size_t vision_bytes) {
  if (capacity < reserve + vision_bytes) return {seqs, 0, 0};
  const std::array<L, 2> cards{tp_weights(d, layout, 0).layout, tp_weights(d, layout, 1).layout};
  return largest_pool(seqs, limit, [&](const PoolShape& s) {
    for (uint32_t r = 0; r < 2; ++r)
      if (pool_sizes(d, cards[r], s, draft, prefill_rows, kv8, int8_pass, Tp{r, 2}).memory().total() >
          capacity - reserve - (r == 0 ? vision_bytes : 0))
        return false;
    return true;
  });
}

namespace {
template <class Fits>
uint32_t longest(Fits fits) {
  uint32_t lo = kMinAutoMaxLen / kMaxLenQuantum, hi = D::trained_max_len / kMaxLenQuantum;
  if (!fits(lo)) return 0;
  while (lo < hi) {
    const uint32_t mid = lo + (hi - lo + 1) / 2;
    if (fits(mid)) lo = mid;
    else hi = mid - 1;
  }
  return lo * kMaxLenQuantum;
}
}  // namespace

uint32_t tp_max_len_that_fits(const D& d, const L& layout, size_t capacity, size_t reserve, bool draft,
                              uint32_t prefill_rows, bool kv8, bool int8_pass, size_t vision_bytes) {
  if (capacity < reserve + vision_bytes) return 0;
  const std::array<L, 2> cards{tp_weights(d, layout, 0).layout, tp_weights(d, layout, 1).layout};
  return longest([&](uint32_t pages) {
    for (uint32_t r = 0; r < 2; ++r)
      if (sizes(d, cards[r], pages * kMaxLenQuantum, draft, prefill_rows, kv8, int8_pass, Tp{r, 2}).memory().total() >
          capacity - reserve - (r == 0 ? vision_bytes : 0))
        return false;
    return true;
  });
}

uint32_t max_len_that_fits(const D& d, const L& layout, size_t capacity, size_t reserve, bool draft,
                           uint32_t prefill_rows, bool kv8, bool int8_pass) {
  if (capacity < reserve) return 0;
  return longest([&](uint32_t pages) {
    return sizes(d, layout, pages * kMaxLenQuantum, draft, prefill_rows, kv8, int8_pass).memory().total() <=
           capacity - reserve;
  });
}

}  // namespace runtime::inkling2
