#include "runtime/prefill/step.h"

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <stdexcept>
#include <string>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/tp_kernels.h"
#include "loader/small_layout.h"
#include "model/qwen35.h"
#include "runtime/buffer_sizes.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/bf16_stream.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/linear_l0.h"
#include "runtime/prefill/profile.h"

// The per-chunk walk: `capture.cc`'s decode order (`:472-591`), at runtime `M`,
// at S = 1, with the int4 GEMVs replaced by the slab walk of `linear_l0` or
// h8 walk, and the attention by `attn_chunk` (flash, or the composed path). Every launch is on the one in-order Level Zero list; the timed path has no
// host wait inside a chunk.
namespace runtime::prefill {
namespace {

using loader::DeviceWeight;
using loader::LoadedModel;
using model::LinearId;
using model::Qwen35;

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::prefill::step_chunk: " + what);
}

uint8_t* at(const l0::Mem& m, size_t off) {
  return static_cast<uint8_t*>(m.ptr()) + off;
}
const void* at_const(const l0::Mem& m, size_t off) {
  return static_cast<const uint8_t*>(m.ptr()) + off;
}

// One int4 linear on the prefill path -- THE seam. The l0 side is S2's
// slab walk; the l0-int8 side is h8 walk (quantiser, then requant + i8 GEMM per slab).
// `out`: the row-parallel linears' output buffer under tensor parallel (linear_l0's); null is partials.
// The mixer linears run on h8 like the MLP.
// `resid`: the linear folds its sums into the residual in the GEMM's store (resid_in_gemm says when).
// `quantised`: x's rows are the h8 walk's xq / xs already (the GDN head's pf_gated_head_had).
void pf_linear(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t l, LinearId id,
               const uint16_t* x, uint32_t M, PrefillBackend backend, Int8State* q, Bf16Stream* stream,
               float* out = nullptr, bool bf16_out = false, uint16_t* resid = nullptr, bool quantised = false,
               const float* xf = nullptr) {
  if (stream) {
    stream->linear(cx, kc, l, m.desc->linear(id), x, M, s.partials.as<float>());
    return;
  }
  const DeviceWeight& w = m.linears.at({l, id});
  if (backend == PrefillBackend::L0Int8) {
    linear_i8(cx, kc, s, *q, w, x, M, out, resid, bf16_out, quantised, xf);
    return;
  }
  contract_assert(!quantised && !xf);
  contract_assert(resid == nullptr);   // the slab walk keeps partials (resid_in_gemm)
  linear_l0(cx, kc, s, w, x, M, out, bf16_out);
}

// whether row-parallel linear `id` folds its sums into the residual in its GEMM's store - pf_gemm_i8 on the
// h8 path. The slab walk's pf_gemm keeps partials: the same fold in its store costs its 64-work-group launches more
// than it saves the norm.
bool resid_in_gemm(const model::ModelDesc&, LinearId, PrefillBackend backend) {
  return backend == PrefillBackend::L0Int8;
}
// whether the attention gate writes o_proj's int8 rows on the h8 path (pf_attn_gate_had: whole 1024-k rotation blocks,
// four heads of 256 a block); the GDN head writes out_proj's where gdn_head_had
bool gate_had(const model::ModelDesc& d, PrefillBackend backend) {
  return backend == PrefillBackend::L0Int8 && d.fa_q_heads % 4 == 0;
}

// The res_norm pair at `M` rows. `s_prev` is 0 for layer 0's leading norm --
// nothing has been written into `partials` yet -- and 1 everywhere else, because
// every producer on this path is S = 1.
//
// its two halves are also launched apart: pf_res_fold (resid += partials and the norm sums), then
// pf_norm_finish over the resid and those sums.
void pf_res_fold(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t s_prev,
                 const void* partials, void* resid, uint32_t M) {
  const uint32_t g = PrefillScratch::kNormGroups;
  cx.launch(kc(kernels::pf_res_fold_variant(s.desc().hidden, s_prev, g), "pf_res_fold"), g, M, 1,
            {PtrArg(partials), PtrArg(resid), PtrArg(s.norm_sumsq.ptr()), arg_val(M)});
}
void pf_norm_finish(Context& cx, KernelCache& kc, PrefillScratch& s, const void* norm_w,
                    void* resid, void* x, uint32_t M) {
  const uint32_t g = PrefillScratch::kNormGroups;
  cx.launch(kc(kernels::pf_norm_finish_variant(s.desc().hidden, g, g), "pf_norm_finish"), g, M, 1,
            {PtrArg(s.norm_sumsq.ptr()), PtrArg(resid), PtrArg(norm_w), PtrArg(x), arg_val(M)});
}
// `fused` false: the two launches whatever the model (step_head's one row and step_mtp_kv keep their counts).
void pf_res_norm(Context& cx, KernelCache& kc, PrefillScratch& s, uint32_t s_prev,
                 const void* norm_w, const void* partials, void* resid, void* x, uint32_t M,
                 bool fused = true) {
  if (fused) {
    // the pair in one launch (pf_norm_fused.cl), bitwise; no norm sums written.
    cx.launch(kc(kernels::pf_res_norm_variant(s.desc().hidden, s_prev, PrefillScratch::kNormGroups), "pf_res_norm"),
              1, M, 1, {PtrArg(partials), PtrArg(resid), PtrArg(norm_w), PtrArg(x), arg_val(M)});
    profile_wait(cx, Phase::kNorm);
    return;
  }
  pf_res_fold(cx, kc, s, s_prev, partials, resid, M);
  pf_norm_finish(cx, kc, s, norm_w, resid, x, M);
  profile_wait(cx, Phase::kNorm);
}
// pf_res_norm on l0-int8 where an int8 linear is the normed rows' only reader (the post-attention norm before
// gate||up): pf_res_norm_quant writes the rows' int8 words and scales into q's xq / xs - the bytes pf_quant_had makes
// of pf_res_norm's x - and no bf16 x. `f32`: its fp32 form rotates and quantises the norm's fp32 value (the input
// norm under fp32_fused_operands(), the post-attention norm under fp32_operands()); `x` (that form only: the input norm
// of a GDN layer, whose a||b reads bf16 rows) also gets pf_res_norm's x.
void pf_res_norm_i8(Context& cx, KernelCache& kc, PrefillScratch& s, Int8State& q, uint32_t s_prev,
                    const void* norm_w, uint32_t M, bool f32, void* x = nullptr) {
  const uint32_t H = s.desc().hidden;
  const std::string v = kernels::pf_res_norm_quant_variant(H, s_prev, PrefillScratch::kNormGroups);
  if (x) {
    contract_assert(fp32_fused_operands());
    cx.launch(kc(kernels::fp32_x_form(v), "pf_res_norm_quant"), 1, M, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()), PtrArg(norm_w), PtrArg(q.signs_f32(H).ptr()),
               PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), PtrArg(x), arg_val(M)});
  } else {
    cx.launch(kc(kernels::fp32_form(v, f32), "pf_res_norm_quant"), 1, M, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()), PtrArg(norm_w), PtrArg(q.signs_f32(H).ptr()),
               PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), arg_val(M)});
  }
  profile_wait(cx, Phase::kNorm);
}

// One run of the walk (step_pass's PassRun), its state, ring and KV range resolved: a sequence slot's (step.h,
// PrefillSlot), the buffers' own otherwise; a paged slot's layers are the whole cache, its rows found through its page
// table (kv_base moves no pointer then).
struct WalkRun {
  uint32_t row0, rows, pos;
  void* ctrl;
  uint8_t* gdn_base;
  uint8_t* ring_base;
  uint32_t kv_base;
  const void* pages;
  const PrefillTaps* taps;
  const uint32_t* rpos;   // the run's rotary positions (ChunkMedia::pos3), or null
  const std::function<void(uint32_t)>* state_at;   // PassRun::state_at
};
WalkRun walk_run(const PassRun& r, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem) {
  const PrefillSlot* slot = r.slot;
  const void* const pages = slot ? slot->pages : nullptr;
  return {r.row0,
          r.rows,
          r.pos,
          r.ctrl,
          static_cast<uint8_t*>(slot && slot->gdn_state ? slot->gdn_state : gdn_state_mem.ptr()),
          static_cast<uint8_t*>(slot && slot->conv_ring ? slot->conv_ring : conv_ring_mem.ptr()),
          slot && !pages ? slot->kv_base : 0,
          pages,
          r.taps,
          r.media ? r.media->pos3 : nullptr,
          r.state_at};
}

// After the embedding gather: the rows of every run's media over the pass's residual rows (row0 + chunk row) - the
// image tokens' embeddings, copied from the staged bf16 rows on the in-order list.
void inject_media_rows(Context& cx, void* resid, uint32_t hidden, std::span<const PassRun> runs) {
  const size_t row = size_t(hidden) * 2;
  for (const PassRun& r : runs) {
    if (!r.media || !r.media->rows) continue;
    for (const std::array<uint32_t, 2>& run : r.media->runs)
      cx.copy(static_cast<uint8_t*>(resid) + size_t(r.row0 + run[0]) * row,
              reinterpret_cast<const uint8_t*>(r.media->rows) + size_t(run[0]) * row, size_t(run[1]) * row);
  }
}

// A layer's mixer after its input norm (x holds the normed rows of every run): qkv||z, a||b, then each run's
// gdn_chunk on its row slice, and out_proj (GDN), or q||k||v, each run's attention, and o_proj (FA) - the linears over
// the pass's C rows, the row-parallel linear writing `out` (null: partials - TP unit passes its sub-chunk's own
// buffer). `gdn` / `fa` count the walk's GDN / FA layers and index their state slices.
void mixer_body(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, std::span<const WalkRun> runs,
                uint32_t C, const model::LayerDesc& L, const loader::SmallTensors& small, l0::Mem& kv_k_mem,
                l0::Mem& kv_v_mem, const KvLayout& kv, PrefillBackend backend, Int8State* q, uint32_t& gdn,
                uint32_t& fa, bool one_card, float* out = nullptr, uint16_t* resid = nullptr,
                bool x_quantised = false, bool out_bf16 = false, Bf16Stream* stream = nullptr, const GdnRecord* gdn_rec = nullptr) {
  // `x_quantised`: the input norm wrote qkv||z's / q||k||v's int8 rows (fp32_fused_operands()), x is read by a||b only
  const model::ModelDesc& d = *m.desc;
  const uint32_t l = L.index;
  const bool kv8 = kv.form == KvCache::Int8;
  const size_t gdn_state_stride =
      size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  const size_t conv_ring_stride = size_t(PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  if (L.kind == model::LayerKind::GDN) {
    const bool zb = !stream && qkvz_bf16(d, C);   // the partials as the bf16 words gdn_chunk's readers round them to
    pf_linear(cx, kc, s, m, l, LinearId::QkvZ, s.x.as<uint16_t>(), C, backend, q, stream, nullptr, zb, nullptr,
              x_quantised);
    float* ab = s.ab_out.as<float>();
    // a||b: the dense GEMM where ab_on_gemm says so, else a bf16 GEMV. The bf16
    // weight: the checkpoint's own, or an int4 a||b's copy the loader
    // dequantised with the prefill dequant's arithmetic (loader::prefill_ab).
    const DeviceWeight& abw = loader::prefill_ab(m, l);
    size_t ab_pitch = abw.shape.N;   // pf_ab_proj's [C][N]
    if (ab_on_gemm(d)) {   // the dense GEMM, rows at pitch 256
      tiled_gemm(cx, kc, tiled_slab(cx, kc, s, abw.mem.ptr(), abw.shape.N, d.hidden), abw.shape.N, d.hidden,
                 s.x.as<uint16_t>(), C, ab);
      ab_pitch = kernels::pf_route_slab_pitch(abw.shape.N);
    } else
      cx.launch(kc(kernels::pf_ab_proj_variant(d.hidden), "pf_ab_proj"), abw.shape.N / 16, (C + 7) / 8, 1,
                {PtrArg(abw.mem.ptr()), PtrArg(s.x.ptr()), PtrArg(s.ab_out.ptr()), arg_val(C)});
    profile_wait(cx, Phase::kAbGdn);
    // each run's rows of the three row-major operands: qkv||z's partials, a||b's rows and y (v-heads x 128 wide)
    const size_t zrow = size_t(d.shape(LinearId::QkvZ).N) * (zb ? 2 : 4);
    const size_t yrow = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim;
    if (gdn_rec) {
      contract_assert(size_t(C) * zrow <= gdn_rec->qkvz_layer_bytes &&
                      size_t(C) * ab_pitch * 4 <= gdn_rec->ab_layer_bytes);
      cx.copy(static_cast<uint8_t*>(gdn_rec->qkvz) + size_t(gdn) * gdn_rec->qkvz_layer_bytes,
              s.partials.ptr(), size_t(C) * zrow);
      cx.copy(static_cast<uint8_t*>(gdn_rec->ab) + size_t(gdn) * gdn_rec->ab_layer_bytes,
              ab, size_t(C) * ab_pitch * 4);
    }
    // each run in calls of at most gdn_call_rows rows. l0-int8: the head writes out_proj's int8 rows (gdn_head_had)
    const uint32_t w = gdn_call_rows(d, one_card);
    const bool had = backend == PrefillBackend::L0Int8 && gdn_head_had(d);
    const float* sgn = had ? q->signs_f32(uint32_t(yrow)).as<float>() : nullptr;
    std::vector<GdnCall> calls;
    for (const WalkRun& r : runs) {
      calls.clear();
      for (uint32_t p = 0; p < r.rows; p += w)
        calls.push_back({r.pos + p, std::min(w, r.rows - p),
                         static_cast<const uint8_t*>(s.partials.ptr()) + (r.row0 + p) * zrow,
                         ab + (r.row0 + p) * ab_pitch, s.mixer_out.as<uint16_t>() + (r.row0 + p) * yrow,
                         had ? at(q->xq(), (r.row0 + p) * yrow) : nullptr,
                         had ? q->xs().as<float>() + r.row0 + p : nullptr});
      gdn_calls(cx, kc, s, calls, reinterpret_cast<float*>(r.gdn_base + size_t(gdn) * gdn_state_stride),
                reinterpret_cast<uint16_t*>(r.ring_base + size_t(gdn) * conv_ring_stride), small.gdn.ptr(), zb, one_card,
                sgn);
      if (r.state_at) (*r.state_at)(gdn);
    }
    ++gdn;
    pf_linear(cx, kc, s, m, l, LinearId::OutProj, s.mixer_out.as<uint16_t>(), C, backend, q, stream, out, out_bf16, resid, had);
    return;
  }
  pf_linear(cx, kc, s, m, l, LinearId::Qkv, s.x.as<uint16_t>(), C, backend, q, stream, nullptr, false, nullptr,
            x_quantised);
  const size_t qrow = stream ? d.shape(LinearId::Qkv).N : m.linears.at({l, LinearId::Qkv}).shape.N;    // q||k||v's partials, fp32
  const size_t orow = size_t(d.fa_q_heads) * attn::kHeadDim;       // the gated output, bf16
  // l0-int8: the gate writes o_proj's int8 rows (gate_had)
  const bool had = gate_had(d, backend);
  const float* sgn = had ? q->signs_f32(uint32_t(orow)).as<float>() : nullptr;
  // `Control::{pos, n_active}` were set by the caller before this pass, one Control a run, and are what
  // `pf_attn_prep` reads; a run's rows are one attention pass, so nothing here re-writes them.
  for (const WalkRun& r : runs) {
    const KvLayer lay = kv.at_base(kv.layer(kv_k_mem.ptr(), kv_v_mem.ptr(), fa), r.kv_base);
    uint16_t* kk = static_cast<uint16_t*>(lay.k);
    uint16_t* vv = static_cast<uint16_t*>(lay.v);
    const float* qkv = s.partials.as<float>() + r.row0 * qrow;
    uint16_t* const o = s.mixer_out.as<uint16_t>() + r.row0 * orow;
    if (kv8) {   // the same three launches over the int8 cache
      attn_prep_chunk_kv8(cx, kc, s, r.rows, r.ctrl, qkv, small.gdn.as<float>(), m.rope.as<float>(), lay, r.pages,
                          kv8_int8_scores(d, backend, r.pos, r.rows), r.rpos);
      profile_wait(cx, Phase::kAttnPrep);
      attn_chunk_kv8(cx, kc, s, r.pos, r.rows, s.pf_q.as<uint16_t>(), lay, backend, r.pages);
      attn_gate_chunk_kv8(cx, kc, s, r.rows, attn_rows(r.rows, backend), qkv, o, sgn,
                          had ? at(q->xq(), r.row0 * orow) : nullptr, had ? q->xs().as<float>() + r.row0 : nullptr);
    } else {
      attn_prep_chunk(cx, kc, s, r.rows, r.ctrl, qkv, small.gdn.as<float>(), m.rope.as<float>(), kk, vv, r.pages, false,
                      r.rpos);
      profile_wait(cx, Phase::kAttnPrep);
      attn_chunk(cx, kc, s, r.pos, r.rows, s.pf_q.as<uint16_t>(), kk, vv, backend, r.pages);
      attn_gate_chunk(cx, kc, s, r.rows, attn_rows(r.rows, backend), qkv, o, sgn,
                      had ? at(q->xq(), r.row0 * orow) : nullptr, had ? q->xs().as<float>() + r.row0 : nullptr);
    }
    profile_wait(cx, Phase::kAttnGate);
  }
  ++fa;
  pf_linear(cx, kc, s, m, l, LinearId::OProj, s.mixer_out.as<uint16_t>(), C, backend, q, stream, out, out_bf16, resid, had);
}

// The MLP half after its post-attention norm (`mixer_out` holds the normed rows), identical in both layer kinds:
// gate||up with pf_silu_mul fused into its epilogue into x, then down into `out` (null: partials; as above).
//
// **The normed activations go to `mixer_out`, not `x`.** The fused gate||up GEMM reads its A
// operand row m at pitch 5120 and writes x row m at pitch I (17408 / 19456) in the SAME kernel, so the two cannot
// share a buffer: work-group 0's x rows would overwrite A rows the later work-groups have not read yet. (The unfused
// pair could share it, because the GEMM had fully retired before `pf_silu_mul` ran.) `mixer_out` is bf16
// [chunk_cap][6144] and its last reader -- out_proj / o_proj -- is three launches back, so it is free and large
// enough for [pad256(C)][5120]. pf_gemm_test holds it bitwise equal to the
// unfused pair. One launch pair per slab and NO `pf_silu_mul`: the
// epilogue writes x directly, so the fp32 [C][2 x I] `partials` rectangle -- the largest on the walk -- is neither
// written nor read back.
// `quantised`: the norm was pf_res_norm_i8, gate||up's int8 rows are in q's xq / xs already.
void mlp_body(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t l, uint32_t C,
              PrefillBackend backend, Int8State* q, float* out = nullptr, uint16_t* resid = nullptr,
              bool quantised = false, bool out_bf16 = false, Bf16Stream* stream = nullptr) {
  const model::ModelDesc& d = *m.desc;
  const void* const mlp_x = s.mixer_out.ptr();
  // fp32_down(): the SwiGLU's fp32 rows in Int8State, down's quantiser reads them (their row spans gate||up's
  // work-groups, so the rotation and quantisation cannot sit in its epilogue)
  float* const hf = !stream && backend == PrefillBackend::L0Int8 && fp32_down() ? q->f32_rows() : nullptr;
  if (stream) {
    stream->linear(cx, kc, l, d.linear(LinearId::GateUp), s.mixer_out.as<uint16_t>(), C, s.partials.as<float>());
    cx.launch(kc("pf_silu_mul_separate", "pf_silu_mul"), (d.intermediate + 4095) / 4096, C, 1,
              {PtrArg(s.partials.ptr()), PtrArg(s.x.ptr()), arg_val(C)});
  } else if (backend == PrefillBackend::L0Int8)
    linear_i8_silu(cx, kc, s, *q, m.linears.at({l, LinearId::GateUp}),
                   static_cast<const uint16_t*>(mlp_x), C, s.x.as<uint16_t>(),
                   d.intermediate, quantised, hf);
  else
    linear_l0_silu(cx, kc, s, m.linears.at({l, LinearId::GateUp}),
                   static_cast<const uint16_t*>(mlp_x), C, s.x.as<uint16_t>(),
                   d.intermediate);
  pf_linear(cx, kc, s, m, l, LinearId::Down, s.x.as<uint16_t>(), C, backend, q, stream, out, out_bf16, resid, false, hf);
}

// Every layer of one chunk (step_pass's walk). GDN / FA state slices count from 0 in `gdn_state_mem` / `kv`.
void walk_layers(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m,
                 std::span<const PassRun> pass, l0::Mem& gdn_state_mem,
                 l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem, l0::Mem& kv_v_mem, const KvLayout& kv,
                 PrefillBackend backend, Int8State* q, uint32_t& gdn, uint32_t& fa, Bf16Stream* stream,
                 const GdnRecord* gdn_rec = nullptr) {
  const model::ModelDesc& d = *m.desc;
  // every run's state, ring and KV range (step.h, PrefillSlot; the buffers' own for a run without a slot).
  std::vector<WalkRun> runs;
  runs.reserve(pass.size());
  for (const PassRun& r : pass) runs.push_back(walk_run(r, gdn_state_mem, conv_ring_mem));
  const uint32_t C = pass.back().row0 + pass.back().rows;   // the pass's rows
  // the previous layer's down folded its sums into resid in its store, so this layer's norm has nothing to
  // fold. The walk's last down keeps partials: the final norm and the MTP head read them as before.
  bool folded = false;
  for (const model::LayerDesc& L : d.layer_descs()) {
    const uint32_t l = L.index;
    const loader::SmallTensors& small = m.layer_small[l];
    const void* const in_norm = at_const(small.norms, s.desc().small_layout().norms_off_input);
    // the mixer linears follow the MLP's short-chunk rule - a short chunk's whole layer is l0's.
    const PrefillBackend mixer_b = dense_mlp_backend(backend, C);
    // S_PREV: nothing to fold before layer 0, or after a layer whose down folded into resid in its GEMM.
    // fp32_fused_operands(): the norm writes qkv||z's / q||k||v's int8 rows from its fp32 value (and GDN's bf16 x for
    // a||b)
    const bool in_q = mixer_b == PrefillBackend::L0Int8 && fp32_fused_operands();
    if (in_q)
      pf_res_norm_i8(cx, kc, s, *q, l == 0 || folded ? 0u : 1u, in_norm, C, true,
                     L.kind == model::LayerKind::GDN ? s.x.ptr() : nullptr);
    else
      pf_res_norm(cx, kc, s, l == 0 || folded ? 0u : 1u, in_norm, s.partials.ptr(),
                  s.resid.ptr(), s.x.ptr(), C);                     // x stride hidden
    // a drafter's taps of layer l - 1's output - each run's rows r0.. into its staging, one 2D copy
    // per tap (step.h, PrefillTaps).
    for (const WalkRun& r : runs) {
      const PrefillTaps* const taps = r.taps;
      if (!taps || taps->r0 >= r.rows) continue;
      const size_t row = size_t(d.hidden) * 2;
      for (uint32_t t : taps->sites->at(l))
        cx.copy_2d(static_cast<uint8_t*>(taps->dst) + t * row, size_t(taps->n_taps) * row,
                   at_const(s.resid, size_t(r.row0 + taps->r0) * row), row, row, r.rows - taps->r0);
    }

    const bool mix_fold =
        resid_in_gemm(d, L.kind == model::LayerKind::GDN ? LinearId::OutProj : LinearId::OProj, mixer_b);
    mixer_body(cx, kc, s, m, runs, C, L, small, kv_k_mem, kv_v_mem, kv, mixer_b, q, gdn, fa,
               true, nullptr,
               mix_fold ? s.resid.as<uint16_t>() : nullptr, in_q, false, stream, gdn_rec);

    // The MLP half (mlp_body has why its normed rows go to `mixer_out`). A short chunk's MLP on the bf16 walk
    // (step_tp_unit binds it the same way); on l0-int8 gate||up's int8 rows straight from the norm (its only reader).
    const PrefillBackend mlp_b = dense_mlp_backend(backend, C);
    const void* const post_norm = at_const(small.norms, s.desc().small_layout().norms_off_post);
    const bool quantised = mlp_b == PrefillBackend::L0Int8;
    if (quantised)
      pf_res_norm_i8(cx, kc, s, *q, mix_fold ? 0u : 1u, post_norm, C, fp32_operands());
    else
      pf_res_norm(cx, kc, s, mix_fold ? 0u : 1u, post_norm, s.partials.ptr(), s.resid.ptr(), s.mixer_out.ptr(),
                  C);   // stride hidden
    folded = l + 1 < d.layers && resid_in_gemm(d, LinearId::Down, mlp_b);
    mlp_body(cx, kc, s, m, l, C, mlp_b, q, nullptr, folded ? s.resid.as<uint16_t>() : nullptr, quantised, false, stream);
  }
}

}  // namespace

void step_pass(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t max_len,
               std::span<const PassRun> runs, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem,
               l0::Mem& kv_v_mem, const KvLayout& kv, PrefillBackend backend, Int8State* q,
               Bf16Stream* stream, const GdnRecord* gdn_rec) {
  // The per-layer slice strides, re-derived from the descriptor here rather
  // than shared with buffers.cc -- capture.cc's arrangement, and for its
  // reason: a divergence is then a contract violation below, not a
  // wrong KV slot at position 3000. The layer COUNTS and the head
  // counts and widths are the descriptor's.
  const model::ModelDesc& d = *m.desc;
  contract_assert(&s.desc() == &d);   // the prefill scratch sized for this model
  // One layer's rows: bf16, or int8 with the scales after every layer's rows.
  const bool kv8 = kv.form == KvCache::Int8;
  const size_t kv_stride = size_t(max_len) * d.fa_kv_heads * Qwen35::kFaHeadDim * (kv8 ? 1 : 2);
  const size_t gdn_state_stride =
      size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  // The conv channels (Qwen3.8: 10240 = (2 x 16 k-heads + 48 v-heads) x 128).
  const size_t conv_ring_stride = size_t(PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  contract_assert(kv.max_len == max_len && kv.layers == d.fa_layers && kv.layer_rows() == kv_stride);
  contract_assert(kv.bytes() == kv_k_mem.size());   // kv_k: stride x FA layers
  contract_assert(kv.bytes() == kv_v_mem.size());   // kv_v: stride x FA layers
  if (kv8) require_kv8_path(backend);
  contract_assert(gdn_state_stride * d.gdn_layers == gdn_state_mem.size());
  contract_assert(conv_ring_stride * d.gdn_layers == conv_ring_mem.size());
  if (const char* const why = pass_error(runs, max_len, d.layers)) require(false, why);
  const uint32_t C = runs.back().row0 + runs.back().rows;

  // embed: ids -> resid, bf16 [C][hidden].
  if (stream) stream->begin(cx, s, m.embed, C);
  else
    cx.launch(kc(kernels::pf_embed_gather_variant(s.desc().hidden), "pf_embed_gather"), 1, C, 1,
              {PtrArg(s.ids.ptr()), PtrArg(m.embed.ptr()), PtrArg(s.resid.ptr()), arg_val(C)});
  inject_media_rows(cx, s.resid.ptr(), d.hidden, runs);

  uint32_t gdn = 0, fa = 0;
  walk_layers(cx, kc, s, m, runs, gdn_state_mem, conv_ring_mem, kv_k_mem, kv_v_mem, kv, backend, q,
              gdn, fa, stream, gdn_rec);
  if (stream) stream->finish(cx);
  contract_assert(gdn == d.gdn_layers && fa == d.fa_layers);   // the layer table's GDN and FA layers
}

void replay_gdn_layers(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m,
                       uint32_t pos, uint32_t rows, const GdnRecord& rec,
                       l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem) {
  const model::ModelDesc& d = *m.desc;
  const size_t gdn_state_stride =
      size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  const size_t conv_ring_stride = size_t(PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  const uint32_t w = gdn_call_rows(d, true);
  const size_t zrow = size_t(d.shape(LinearId::QkvZ).N) * 4;
  const size_t ab_pitch = ab_on_gemm(d) ? kernels::pf_route_slab_pitch(d.shape(LinearId::AB).N)
                                        : d.shape(LinearId::AB).N;
  const size_t yrow = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim;
  uint32_t gdn = 0;
  for (const model::LayerDesc& L : d.layer_descs()) {
    if (L.kind != model::LayerKind::GDN) continue;
    const auto* qkvz = static_cast<const uint8_t*>(rec.qkvz) + size_t(gdn) * rec.qkvz_layer_bytes;
    const auto* ab = reinterpret_cast<const float*>(
        static_cast<const uint8_t*>(rec.ab) + size_t(gdn) * rec.ab_layer_bytes);
    auto* st = reinterpret_cast<float*>(gdn_state_mem.as<uint8_t>() + size_t(gdn) * gdn_state_stride);
    auto* ring = reinterpret_cast<uint16_t*>(conv_ring_mem.as<uint8_t>() + size_t(gdn) * conv_ring_stride);
    for (uint32_t p = 0; p < rows; p += w)
      gdn_chunk(cx, kc, s, pos + p, std::min(w, rows - p), qkvz + size_t(p) * zrow, ab + size_t(p) * ab_pitch,
                st, ring, m.layer_small[L.index].gdn.ptr(), s.mixer_out.as<uint16_t>() + size_t(p) * yrow,
                false, true, nullptr, nullptr, nullptr);
    ++gdn;
  }
  contract_assert(gdn == d.gdn_layers);
}

void step_chunk(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m,
                uint32_t max_len, void* ctrl, uint32_t pos, uint32_t C, l0::Mem& gdn_state_mem,
                l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem, l0::Mem& kv_v_mem,
                const KvLayout& kv, PrefillBackend backend, Int8State* q, const PrefillTaps* taps,
                const PrefillSlot* slot, const ChunkMedia* media) {
  const PassRun run{0, C, pos, ctrl, slot, taps, media};
  step_pass(cx, kc, s, m, max_len, {&run, 1}, gdn_state_mem, conv_ring_mem, kv_k_mem, kv_v_mem, kv, backend, q);
}

// --- tensor parallel, one card's chunk as units (step.h) ---------------------------------------------

namespace {
void require_tp(const PrefillScratch& s, const LoadedModel& m, const KvLayout& kv, uint32_t max_len,
                l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem, l0::Mem& kv_v_mem) {
  const model::ModelDesc& d = *m.desc;
  require(&s.desc() == &d, "the prefill scratch was sized for another model");
  require(attn_mode() == AttnMode::Flash, "a TP card runs the flash attention only");
  require(kv.max_len == max_len && kv.layers == d.fa_layers && kv.bytes() == kv_k_mem.size() &&
              kv.bytes() == kv_v_mem.size(),
          "the KV layout is not the card's " + std::to_string(d.fa_layers) + " FA layers at this max_len");
  const size_t gdn_state_stride = size_t(d.gdn_v_heads) * Qwen35::kGdnHeadDim * Qwen35::kGdnHeadDim * 4;
  const size_t conv_ring_stride = size_t(PersistentBuffers::kConvRing) * d.gdn_conv_dim() * 2;
  require(gdn_state_stride * d.gdn_layers == gdn_state_mem.size() &&
              conv_ring_stride * d.gdn_layers == conv_ring_mem.size(),
          "the GDN state / conv ring are not the card's " + std::to_string(d.gdn_layers) + " GDN layers");
}

// int8 halves: their fp32 sum into the partials (idle between two units), then the one-slice fold - the same chain.
void tp_fold(Context& cx, KernelCache& kc, PrefillScratch& s, const TpHalves& h, void* resid, uint32_t M) {
  const uint32_t g = PrefillScratch::kNormGroups;
  if (h.int8()) {
    require(s.partials.size() >= size_t(M) * s.desc().hidden * 4, "the partials do not hold the halves' sum");
    cx.launch(kc(kernels::pf_tp_i8_variant(s.desc().hidden, false, true), "pf_tp_sum_i8"),
              (M + kernels::kPfTpI8Rows - 1) / kernels::kPfTpI8Rows, 1, 1,
              {PtrArg(h.p[0]), PtrArg(h.s[0]), PtrArg(h.p[1]), PtrArg(h.s[1]), PtrArg(s.partials.ptr()), arg_val(M)});
    pf_res_fold(cx, kc, s, 1u, s.partials.ptr(), resid, M);
    return;
  }
  cx.launch(kc(kernels::pf_tp_res_fold_variant(s.desc().hidden, g), "pf_tp_res_fold"), g, M, 1,
            {PtrArg(h.p[0]), PtrArg(h.p[1]), PtrArg(resid), PtrArg(s.norm_sumsq.ptr()), arg_val(M)});
}
}  // namespace

void step_tp_unit(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t max_len,
                  void* ctrl, uint32_t pos, uint32_t C, uint32_t unit, l0::Mem& gdn_state_mem,
                  l0::Mem& conv_ring_mem, l0::Mem& kv_k_mem, l0::Mem& kv_v_mem, const KvLayout& kv,
                  const TpUnitIo& io, PrefillBackend backend, Int8State* q, const PrefillSlot* slot,
                  const ChunkMedia* media) {
  const PassRun run{0, C, pos, ctrl, slot, nullptr, media};
  step_tp_unit(cx, kc, s, m, max_len, {&run, 1}, unit, gdn_state_mem, conv_ring_mem, kv_k_mem, kv_v_mem, kv, io,
               backend, q);
}

void step_tp_unit(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t max_len,
                  std::span<const PassRun> runs, uint32_t unit, l0::Mem& gdn_state_mem, l0::Mem& conv_ring_mem,
                  l0::Mem& kv_k_mem, l0::Mem& kv_v_mem, const KvLayout& kv, const TpUnitIo& io,
                  PrefillBackend backend, Int8State* q) {
  require((q != nullptr) == (backend == PrefillBackend::L0Int8),
          "the int8 state must be given iff the backend is l0-int8");
  const model::ModelDesc& d = *m.desc;
  require(!runs.empty() && runs.front().row0 == 0, "a unit without runs");
  const uint32_t C = runs.back().row0 + runs.back().rows;
  require(C > 0 && C <= s.chunk_cap(),
          "C = " + std::to_string(C) + " is outside (0, " + std::to_string(s.chunk_cap()) + "], the scratch's chunk cap");
  for (size_t i = 0; i < runs.size(); ++i) {
    const PassRun& r = runs[i];
    require(r.rows > 0 && (i == 0 || r.row0 == runs[i - 1].row0 + runs[i - 1].rows), "the runs are not contiguous");
    // a slot's positions: its page table's with a KV page pool (PrefillSlot::positions), else max_len
    require(size_t(r.pos) + r.rows + (r.slot ? r.slot->kv_base : 0) <=
                size_t(r.slot && r.slot->positions ? r.slot->positions : max_len),
            "pos + C exceeds the slot's positions");
  }
  require(unit < 2 * d.layers, "unit " + std::to_string(unit) + " is not one of the " + std::to_string(2 * d.layers));
  require(io.resid && io.own && io.own_b && (unit == 0 ? io.ids != nullptr : bool(io.halves)),
          "a unit needs its residual and output rows, unit 0 its ids, every other unit the fold's two parts");
  if (unit == 0) require_tp(s, m, kv, max_len, gdn_state_mem, conv_ring_mem, kv_k_mem, kv_v_mem);
  const uint32_t l = unit / 2;
  const bool mixer = unit % 2 == 0;
  const loader::SmallTensors& small = m.layer_small[l];
  const auto& lay = s.desc().small_layout();
  void* const normed = mixer ? s.x.ptr() : s.mixer_out.ptr();   // walk_layers' destinations, pitch hidden
  const void* const norm_w = at_const(small.norms, mixer ? lay.norms_off_input : lay.norms_off_post);
  if (unit == 0) {
    cx.launch(kc(kernels::pf_embed_gather_variant(d.hidden), "pf_embed_gather"), 1, C, 1,
              {PtrArg(io.ids), PtrArg(m.embed.ptr()), PtrArg(io.resid), arg_val(C)});
    inject_media_rows(cx, io.resid, d.hidden, runs);
    pf_res_fold(cx, kc, s, 0u, nullptr, io.resid, C);   // layer 0's leading norm: nothing to fold
  } else {
    tp_fold(cx, kc, s, io.halves, io.resid, C);
  }
  // the row-parallel linear's output: the crossing's bf16 words from its own store, or fp32 for the caller's tp_pack
  const bool half_b = tp_half_bf16(C);
  float* const half = half_b ? reinterpret_cast<float*>(io.own_b) : io.own;
  // a short chunk's unit on the bf16 walk, as walk_layers binds it
  const PrefillBackend unit_b = dense_mlp_backend(backend, C);
  // on l0-int8 the MLP's norm writes gate||up's int8 rows (its only reader), as walk_layers' pf_res_norm_i8
  const bool quantised = !mixer && unit_b == PrefillBackend::L0Int8;
  // fp32_fused_operands(): the mixer's norm writes qkv||z's / q||k||v's int8 rows too (and a GDN layer's bf16 x for
  // a||b)
  const bool in_q = mixer && unit_b == PrefillBackend::L0Int8 && fp32_fused_operands();
  const bool gdn_unit = mixer && !d.is_fa(l);
  if (quantised || in_q) {
    const uint32_t H = d.hidden, G = PrefillScratch::kNormGroups;
    const std::string v = kernels::pf_norm_finish_quant_variant(H, G);
    if (in_q && gdn_unit)
      cx.launch(kc(kernels::fp32_x_form(v), "pf_norm_finish_quant"), 1, C, 1,
                {PtrArg(s.norm_sumsq.ptr()), PtrArg(io.resid), PtrArg(norm_w), PtrArg(q->signs_f32(H).ptr()),
                 PtrArg(q->xq().ptr()), PtrArg(q->xs().ptr()), PtrArg(normed), arg_val(C)});
    else
      cx.launch(kc(kernels::fp32_form(v, in_q || fp32_operands()), "pf_norm_finish_quant"), 1, C, 1,
                {PtrArg(s.norm_sumsq.ptr()), PtrArg(io.resid), PtrArg(norm_w), PtrArg(q->signs_f32(H).ptr()),
                 PtrArg(q->xq().ptr()), PtrArg(q->xs().ptr()), arg_val(C)});
  } else {
    pf_norm_finish(cx, kc, s, norm_w, io.resid, normed, C);
  }
  profile_wait(cx, Phase::kNorm);
  if (!mixer) {
    mlp_body(cx, kc, s, m, l, C, unit_b, q, half, nullptr, quantised, half_b);
    return;
  }
  // The layer's GDN / FA ordinal: its state slice.
  uint32_t gdn = 0, fa = 0;
  for (uint32_t i = 0; i < l; ++i) (d.is_fa(i) ? fa : gdn) += 1;
  const model::LayerDesc L{l, d.is_fa(l) ? model::LayerKind::FA : model::LayerKind::GDN, {}, {}};
  // each run's slot state, ring and KV pages (PrefillSlot); the buffers' own otherwise.
  std::vector<WalkRun> wr;
  wr.reserve(runs.size());
  for (const PassRun& r : runs) wr.push_back(walk_run(r, gdn_state_mem, conv_ring_mem));
  mixer_body(cx, kc, s, m, wr, C, L, small, kv_k_mem, kv_v_mem, kv, unit_b, q, gdn, fa, false, half, nullptr, in_q,
             half_b);
}

bool tp_half_bf16(uint32_t C) { return C > kPfSmallMaxRows; }

void tp_pack(Context& cx, KernelCache& kc, PrefillScratch& s, const float* own, uint16_t* out, uint32_t C) {
  const uint32_t H = s.desc().hidden;
  require(H % 256 == 0, "the hidden width is whole 256-wide work-groups");
  cx.launch(kc(kernels::pf_tp_res_fold_variant(H, PrefillScratch::kNormGroups), "pf_tp_pack_bf16"), H / 256, C, 1,
            {PtrArg(own), PtrArg(out)});
}

void tp_pack_i8(Context& cx, KernelCache& kc, PrefillScratch& s, const uint16_t* own_b, uint8_t* q, float* qs,
                uint32_t C) {
  cx.launch(kc(kernels::pf_tp_i8_variant(s.desc().hidden, false, true), "pf_tp_pack_i8"),
            (C + kernels::kPfTpI8Rows - 1) / kernels::kPfTpI8Rows, 1, 1,
            {PtrArg(own_b), PtrArg(q), PtrArg(qs), arg_val(C)});
}

void step_tp_head(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, void* ctrl,
                  const TpHalves& halves, void* resid_row, uint32_t vocab_used, uint32_t id_base,
                  const void* normed_row) {
  const DeviceWeight& lm = m.linears.at({loader::kTopLevel, LinearId::LmHead});
  require(lm.kind == model::WeightKind::Int8,
          "a TP card's head is the int8 vocabulary half (loader::load_tp, LmHeadForm::Int8)");
  if (!normed_row) {   // with the MTP head step_tp_final already folded and normed every row
    tp_fold(cx, kc, s, halves, resid_row, 1u);
    pf_norm_finish(cx, kc, s, m.final_norm.ptr(), resid_row, s.x.ptr(), 1u);
  }
  cx.launch(kc(kernels::gemv_i8w_variant(1, lm.shape.K, lm.shape.N), "gemv_i8w"),
            lm.shape.N / kernels::kGemvI8wCols, 1, 1,
            {PtrArg(lm.mem.ptr()), PtrArg(lm.scales->ptr()), PtrArg(normed_row ? normed_row : s.x.ptr()),
             PtrArg(s.logits.ptr())});
  // tp.cl's argmax over the card's half (capture.cc's Tp head): the winner's global id and its value into ctrl,
  // pos += n_active; the caller merges the two cards' winners (runtime::TpEngine).
  const uint32_t rows = lm.shape.N;
  const std::string v = kernels::tp_argmax_variant(1, rows, vocab_used, id_base);
  cx.launch(kc(v, "tp_argmax_stage1"), (rows + 1023) / 1024, 1, 1,
            {PtrArg(s.logits.ptr()), PtrArg(s.argmax_part.ptr())});
  cx.launch(kc(v, "tp_argmax_stage2"), 1, 1, 1, {PtrArg(ctrl), PtrArg(s.argmax_part.ptr())});
  profile_wait(cx, Phase::kHead);
}

void step_head_norm(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t row,
                    void* out) {
  // The final norm, ONE row. `sumsq[g * 1 + 0] == sumsq[g]`, which is exactly
  // what the M = 1 pair reads.
  pf_res_norm(cx, kc, s, 1u, m.final_norm.ptr(),
              at(s.partials, size_t(row) * s.desc().hidden * 4), at(s.resid, size_t(row) * s.desc().hidden * 2), out,
              1u, /*fused=*/false);
}

void step_head(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, void* ctrl,
               uint32_t last_row, const void* normed_row, const void* lm_packed) {
  // (skipped when step_mtp_kv already wrote it.)
  if (!normed_row) step_head_norm(cx, kc, s, m, last_row, at(s.x, size_t(last_row) * s.desc().hidden * 2));

  // lm_head at M = 1 through the EXISTING decode binary, chosen off the loaded
  // weight's kind exactly as capture.cc:625-631 chooses it. It writes straight
  // into `logits`: `gemv.cl`'s `out[(s*M + m)*N + n]` at S = 1, M = 1 IS the
  // [1][N] row `argmax_stage1` reads. **Not `dequant_to_bf16` + `gemm_bf16`**:
  // the lm_head's [5120][248320] bf16 expansion is 2.54 GB, seven times the
  // dequant scratch, for one row of output.
  const void* xrow = normed_row ? normed_row : at(s.x, size_t(last_row) * s.desc().hidden * 2);
  if (lm_packed) {
    const uint32_t V = Qwen35::kVocab, H = m.desc->hidden;
    cx.launch(kc("pf_unpack_bf16_3bit", "pf_gemv_bf16_3bit_m1"), (V + 7u) / 8u, 1, 1,
              {PtrArg(lm_packed), PtrArg(xrow), PtrArg(s.logits.ptr()), arg_val(V), arg_val(H)});
  } else {
    const DeviceWeight& lm = m.linears.at({loader::kTopLevel, LinearId::LmHead});
    if (lm.kind == model::WeightKind::Int4) {
      cx.launch(kc(kernels::gemv_variant(1, lm.shape.K, lm.shape.N, lm.shape.S, lm.shape.layout),
                   "gemv"),
                lm.shape.N / 64, lm.shape.S, 1,
                {PtrArg(lm.mem.ptr()),
                 PtrArg(lm.shape.layout == 0 ? lm.scales->ptr() : lm.mem.ptr()), PtrArg(xrow),
                 PtrArg(s.logits.ptr())});
    } else if (lm.kind == model::WeightKind::Int8) {
      // the int8 head, so the first generated token uses the same form as
      // every later one.
      cx.launch(kc(kernels::gemv_i8w_variant(1, lm.shape.K, lm.shape.N), "gemv_i8w"),
                lm.shape.N / kernels::kGemvI8wCols, 1, 1,
                {PtrArg(lm.mem.ptr()), PtrArg(lm.scales->ptr()), PtrArg(xrow),
                 PtrArg(s.logits.ptr())});
    } else {
      const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(lm.shape.N);
      cx.launch(kc(kernels::gemv_bf16_variant(1, lm.shape.K, lm.shape.N, t), "gemv_bf16"),
                lm.shape.N / t.cols, 1, 1,
                {PtrArg(lm.mem.ptr()), PtrArg(xrow), PtrArg(s.logits.ptr())});
    }
  }
  // The sampler, byte for byte decode's. `argmax_stage2` is the ONLY writer of
  // `pos` and `cur_token` and is therefore the last launch of the step: the
  // caller has set pos = base + L - 1 and n_active = 1, so stage 2 leaves
  // pos = base + L and the first generated id in cur_token[0] -- exactly what
  // the last ingest-by-decode replay would have left.
  cx.launch(kc(kernels::argmax_stage1_variant(1, m.desc->vocab_used), "argmax_stage1"), (Qwen35::kVocab + 1023) / 1024,
            1, 1, {PtrArg(s.logits.ptr()), PtrArg(s.argmax_part.ptr())});
  cx.launch(kc(kernels::argmax_stage2_variant(), "argmax_stage2"), 1, 1, 1,
            {PtrArg(ctrl), PtrArg(s.argmax_part.ptr())});
  profile_wait(cx, Phase::kHead);
}

// --- the MTP head's K/V during prefill --------------

namespace {
// One bf16 linear (the MTP head's; gemv_bf16's tiled layout) on pf_gemm: for each
// 1024-column slab in [n_begin, n_end), pf_bf16_slab untiles it into the slab buffer and
// pf_gemm multiplies x [M][K] (pitch K) by it into out + n0 (pitch ldc). linear_l0's
// walk with the dequant replaced by a copy.
void linear_bf16(Context& cx, KernelCache& kc, PrefillScratch& s, const DeviceWeight& w,
                 const uint16_t* x, uint32_t M, uint32_t n_begin, uint32_t n_end, float* out,
                 uint32_t ldc, l0::Mem* slab_override = nullptr) {
  const model::GemvShape& sh = w.shape;
  constexpr uint32_t kNs = kernels::kPfSlabWidth;
  require(w.kind == model::WeightKind::Bf16, "linear_bf16 on an int4 weight");
  require(n_begin % kNs == 0 && n_end % kNs == 0 && n_end <= sh.N, "slab range is not whole slabs");
  require(M > 0 && pad256(M) <= s.chunk_cap(), "M padded to 256 exceeds the scratch's chunk cap");
  l0::Mem& slab = slab_override ? *slab_override : s.slab_buffer();   // a TP card's head slab
  require(slab.size() >= size_t(sh.K) * kNs * 2, "the slab buffer is smaller than [K][1024]");
  l0::Kernel& un = kc(kernels::pf_bf16_slab_variant(sh.K), "pf_bf16_slab");
  for (uint32_t n0 = n_begin; n0 < n_end; n0 += kNs) {
    cx.launch(un, kNs / 16, sh.K / 8, 1, {PtrArg(w.mem.ptr()), PtrArg(slab.ptr()), arg_val(n0)});
    const GemmBatch b{M, sh.K, kNs, 1, sh.K, kNs, ldc, 0, 0, 0};
    gemm_l0(cx, kc, b, x, slab.as<uint16_t>(), out + n0, /*transB=*/false);
  }
}
}  // namespace

void step_mtp_norm(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, uint32_t row0,
                   uint32_t C, uint16_t* hid) {
  // the pair's one-launch form, bitwise.
  pf_res_norm(cx, kc, s, m.desc->ffn_fold_s() == 0 ? 0u : 1u, m.final_norm.ptr(),
              at(s.partials, size_t(row0) * m.desc->hidden * 4), at(s.resid, size_t(row0) * m.desc->hidden * 2),
              hid + m.desc->hidden, C);
}

void step_mtp_kv(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m,
                 void* hctl, uint32_t pos, uint32_t C, uint16_t* hid, const KvLayer& kv, const void* pages,
                 const uint32_t* ids, bool normed) {
  require(m.mtp != nullptr, "step_mtp_kv without the MTP head");
  require(C > 0 && C <= s.chunk_cap(), "C is outside (0, the scratch's chunk cap]");
  const loader::MtpHead& h = *m.mtp;
  const uint32_t H = m.desc->hidden, G = PrefillScratch::kNormGroups;
  // q||gate is [0, q_proj) and k||v [q_proj, qkv) (Qwen3.8 12288 / 14336); the
  // slab walk below starts at q_proj, a whole number of 1024-column slabs.
  const uint32_t kv_n0 = m.desc->fa_q_proj_n();
  require(kv_n0 % kernels::kPfSlabWidth == 0, "q_proj is not a whole number of slabs");
  // 1. The main model's final norm on every row (what decode's b.x holds after a
  //    step), into hid rows 1..C. step_head's own single-row norm is then skipped.
  if (!normed) step_mtp_norm(cx, kc, s, m, 0, C, hid);
  const uint32_t rows = mtp_kv_rows(pos, C);
  if (rows == 0) return;
  const uint32_t r0 = C - rows;   // 1 at pos 0 (no h_{-1}), else 0
  // 2-3. embed(ids[r0 + r]) and the two pre-fc norms into one [rows][2 x hidden] row of x, embed first, hidden
  //    second - one launch (pf_mtp_front), bitwise the gather and the two fold + finish pairs.
  cx.launch(kc(kernels::pf_mtp_front_variant(H, G), "pf_mtp_front"), 1, rows, 2,
            {PtrArg((ids ? ids : s.ids.as<uint32_t>()) + r0), PtrArg(m.embed.ptr()), PtrArg(hid + size_t(r0) * H),
             PtrArg(at_const(h.norms, loader::mtp_norm_off(*m.desc, loader::kMtpNormPreE))),
             PtrArg(at_const(h.norms, loader::mtp_norm_off(*m.desc, loader::kMtpNormPreH))), PtrArg(s.x.ptr()),
             arg_val(rows)});
  // 4. fc -> partials [rows][hidden]; the head's residual starts at fc's output
  //    (ZERO_RESID), input_layernorm -> x (pitch hidden) - fold + finish in one launch, bitwise.
  linear_bf16(cx, kc, s, h.fc, s.x.as<uint16_t>(), rows, 0, H, s.partials.as<float>(), H);
  cx.launch(kc(kernels::pf_res_norm_zero_variant(H, G), "pf_res_norm"), 1, rows, 1,
            {PtrArg(s.partials.ptr()), PtrArg(s.resid.ptr()),
             PtrArg(at_const(h.norms, loader::mtp_norm_off(*m.desc, loader::kMtpNormInput))), PtrArg(s.x.ptr()),
             arg_val(rows)});
  // 5. Only the k||v columns of q||k||v, then attn_prep writes K/V at hctl.pos + r - over the kv heads
  //    only (the q heads' rows would land in pf_q, which nothing reads).
  linear_bf16(cx, kc, s, h.qkv, s.x.as<uint16_t>(), rows, kv_n0, h.qkv.shape.N,
              s.partials.as<float>(), h.qkv.shape.N);
  if (kv.int8())   // the head's KV in the main cache's form
    attn_prep_chunk_kv8(cx, kc, s, rows, hctl, s.partials.as<float>(), h.fa.as<float>(),
                        m.rope.as<float>(), kv, pages);
  else
    attn_prep_chunk(cx, kc, s, rows, hctl, s.partials.as<float>(), h.fa.as<float>(),
                    m.rope.as<float>(), static_cast<uint16_t*>(kv.k), static_cast<uint16_t*>(kv.v), pages,
                    /*kv_only=*/true);
  profile_wait(cx, Phase::kMtpKv);
}

void step_tp_final(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m, const TpHalves& halves,
                   void* resid, uint16_t* hid, uint32_t C) {
  require(m.desc->ffn_fold_s() != 0, "a TP card's last unit ends in down's halves (a dense model)");
  require(C > 0 && C <= s.chunk_cap(), "C is outside (0, the scratch's chunk cap]");
  tp_fold(cx, kc, s, halves, resid, C);
  pf_norm_finish(cx, kc, s, m.final_norm.ptr(), resid, hid + m.desc->hidden, C);
  profile_wait(cx, Phase::kNorm);
}

void step_tp_mtp_kv(Context& cx, KernelCache& kc, PrefillScratch& s, const LoadedModel& m,
                    const model::ModelDesc& head, void* const* hctl, l0::Mem& slab, const uint32_t* ids, uint32_t pos,
                    uint32_t C, uint16_t* hid, const KvLayer& kv, const void* pages) {
  require(m.mtp != nullptr && head.hidden == m.desc->hidden,
          "step_tp_mtp_kv: a dense MTP head at the card's hidden");
  require(C > 0 && C <= s.chunk_cap(), "C is outside (0, the scratch's chunk cap]");
  const loader::MtpHead& h = *m.mtp;
  const uint32_t H = head.hidden, G = PrefillScratch::kNormGroups;
  const uint32_t kv_n0 = head.fa_q_proj_n();
  require(kv_n0 % kernels::kPfSlabWidth == 0, "q_proj is not a whole number of slabs");
  require(slab.size() >= size_t(h.fc.shape.K) * kernels::kPfSlabWidth * 2 &&
              slab.size() >= size_t(h.qkv.shape.K) * kernels::kPfSlabWidth * 2,
          "the head's slab is smaller than [K][1024] for fc / q||k||v");
  const uint32_t rows = mtp_kv_rows(pos, C), P = tp_mtp_kv_pass(s);
  if (rows == 0) return;
  // A pass's rows: pf_q holds pad(C) x the card's q heads x 256 bf16, the head writes 2x the card's heads a row.
  require(size_t(P) * head.fa_value_dim() <= size_t(s.chunk_cap()) * s.desc().fa_value_dim() &&
              size_t(P) * h.qkv.shape.N * 4 <= s.partials.size() &&
              size_t(P) * 2 * H * 2 <= s.x.size(),
          "a pass of the head does not fit the card's prefill scratch");
  const uint32_t r0 = C - rows;
  const std::string fold0 = kernels::pf_res_fold_variant(H, 0, G);
  const std::string cat = kernels::pf_norm_finish_strided_variant(H, G, G, 2 * H);
  for (uint32_t o = 0, p = 0; o < rows; o += P, ++p) {
    const uint32_t n = std::min(P, rows - o);
    auto fold_norm = [&](const std::string& fv, const std::string& nv, const void* partials, void* resid,
                         const void* w, void* out) {
      cx.launch(kc(fv, "pf_res_fold"), G, n, 1,
                {PtrArg(partials), PtrArg(resid), PtrArg(s.norm_sumsq.ptr()), arg_val(n)});
      cx.launch(kc(nv, "pf_norm_finish"), G, n, 1,
                {PtrArg(s.norm_sumsq.ptr()), PtrArg(resid), PtrArg(w), PtrArg(out), arg_val(n)});
    };
    // step_mtp_kv's 2-5 over rows r0 + o .. + n: embed, the two pre-fc norms, fc, input_layernorm, k||v, attn_prep.
    cx.launch(kc(kernels::pf_embed_gather_variant(H), "pf_embed_gather"), 1, n, 1,
              {PtrArg(ids + r0 + o), PtrArg(m.embed.ptr()), PtrArg(s.resid.ptr()), arg_val(n)});
    fold_norm(fold0, cat, s.partials.ptr(), s.resid.ptr(), at_const(h.norms, loader::mtp_norm_off(head, loader::kMtpNormPreE)),
              s.x.ptr());
    fold_norm(fold0, cat, s.partials.ptr(), hid + size_t(r0 + o) * H,
              at_const(h.norms, loader::mtp_norm_off(head, loader::kMtpNormPreH)), s.x.as<uint16_t>() + H);
    linear_bf16(cx, kc, s, h.fc, s.x.as<uint16_t>(), n, 0, H, s.partials.as<float>(), H, &slab);
    fold_norm(kernels::pf_res_fold_zero_variant(H, G), kernels::pf_norm_finish_variant(H, G, G), s.partials.ptr(),
              s.resid.ptr(), at_const(h.norms, loader::mtp_norm_off(head, loader::kMtpNormInput)), s.x.ptr());
    linear_bf16(cx, kc, s, h.qkv, s.x.as<uint16_t>(), n, kv_n0, h.qkv.shape.N, s.partials.as<float>(), h.qkv.shape.N,
                &slab);
    // attn_prep_chunk(_kv8) at the head's heads (24 q / 4 kv), the pass's own head Control.
    // a slot's paged KV: the writers' paged twins, the page table last.
    if (kv.int8() && pages)
      cx.launch(kc(kernels::kv_paged(kernels::pf_attn_prep_kv8_variant(head.fa_q_heads, head.fa_kv_heads)),
                   "attn_prep_kv8"),
                head.fa_q_heads + head.fa_kv_heads, n, 1,
                {PtrArg(hctl[p]), PtrArg(s.partials.ptr()), PtrArg(h.fa.ptr()), PtrArg(m.rope.ptr()),
                 PtrArg(s.pf_q.ptr()), PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(kv.ks), PtrArg(kv.vs),
                 PtrArg(pages)});
    else if (kv.int8())
      cx.launch(kc(kernels::pf_attn_prep_kv8_variant(head.fa_q_heads, head.fa_kv_heads), "attn_prep_kv8"),
                head.fa_q_heads + head.fa_kv_heads, n, 1,
                {PtrArg(hctl[p]), PtrArg(s.partials.ptr()), PtrArg(h.fa.ptr()), PtrArg(m.rope.ptr()),
                 PtrArg(s.pf_q.ptr()), PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(kv.ks), PtrArg(kv.vs)});
    else if (pages)
      cx.launch(kc(kernels::kv_paged(kernels::pf_attn_prep_q16_variant(head.fa_q_heads, head.fa_kv_heads)),
                   "pf_attn_prep"),
                head.fa_q_heads + head.fa_kv_heads, n, 1,
                {PtrArg(hctl[p]), PtrArg(s.partials.ptr()), PtrArg(h.fa.ptr()), PtrArg(m.rope.ptr()),
                 PtrArg(s.pf_q.ptr()), PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v), PtrArg(pages)});
    else
      cx.launch(kc(kernels::pf_attn_prep_q16_variant(head.fa_q_heads, head.fa_kv_heads), "pf_attn_prep"),
                head.fa_q_heads + head.fa_kv_heads, n, 1,
                {PtrArg(hctl[p]), PtrArg(s.partials.ptr()), PtrArg(h.fa.ptr()), PtrArg(m.rope.ptr()),
                 PtrArg(s.pf_q.ptr()), PtrArg(nullptr), PtrArg(kv.k), PtrArg(kv.v)});
  }
  profile_wait(cx, Phase::kAttnPrep);
}

// --- the launch arithmetic, derived from the walk above ---------------------
//
// Per layer, the launches that are not the four int4 linears': GDN 1 (res_norm: the fused pf_res_norm) + 1 (a||b) + gdn_chunk (9; 6 on Qwen3.8's one card) + 1 (res_norm) = 3 + gdn_chunk;
//   FA 1 + 1 (attn_prep) + the attention + 1 (attn_gate) + 1. Boundary: 1 (embed).
// `step_head` adds 5 once per prefill: 2 (final norm, the unfused pair) + 1 (lm_head) + 2 (argmax).
// L0: each int4 linear is 2 x (N / 1024) slab launches -- GDN: qkv||z 32 +
// out_proj 10 + gate||up 68 + down 10 = 120; FA: q||k||v 28 + o_proj 10 + 68 + 10 = 116
// (Qwen3.8; `slab_launches` reads the descriptor's rows). `pf_silu_mul` is fused into the gate||up GEMM's
// epilogue, so it adds nothing.
// L0: the composed attention issues QK^T per row block of 256 rows (P·V
// is not -- see attn.cc), so it is 4 x (2 + blocks) launches -- the one term that depends on C.
// L0: in Flash mode -- the default, `attn_mode()` -- attention is ONE
// `pf_flash_attn` launch per FA layer, so on Qwen3.8's one card a GDN layer is 129 and an FA layer 121 launches
// above 384 rows, a chunk 1 + 48 x 129 + 16 x 121 = 8129 (derived). The composed reference (a test's
// set_attn_mode_for_test) gives 945 at C = 64 and 8753 at C = 2048 (derived).
// L0: an int4 linear of C <= kPfQ4MaxRows rows (gate||up's SiLU form: C <=
// kPfQ4SiluMaxRows) is ONE pf_gemm_q4 launch instead of its slab walk (pf_q4_tile), so the count
// depends on C again: Flash, C <= 320: 1 + 48 x 13 + 16 x 9 = 769. The SLM
// gate/up epilogue keeps one launch at 193..320. At 321..384 gate||up returns to its 68 slab
// launches, 1 + 48 x 80 + 16 x 76 = 5057; above, 8129. l0-int8's h8 linears are its own walk
// (linear_i8: the quantiser, then as many 1024-column slabs a launch pair as the w8 slab holds - Qwen3.8's gate||up
// 1 + 2 x 12, down 1 + 2 x 5); a dense model's mixer linears are h8 walks too (linear_i8_launches
// at their shapes).
// a dense model's chunk of C <= kInt8Bf16MlpMaxRows runs every linear on the l0 walk, so l0-int8 counts as
// l0 there.
namespace {
// One int4 linear's launches on backend b at C rows: the slab walk's 2 x N / 1024, or 1 when L0
// runs it as pf_gemm_q4 (including SLM gate/up); an h8 linear is linear_i8's walk, its quantiser included, at the
// Int8State's max_k (prefill_int8_max_k).
size_t linear_launches(const model::ModelDesc& d, LinearId id, PrefillBackend b, uint32_t C) {
  if (b == PrefillBackend::L0Int8) return linear_i8_launches(d.shape(id), prefill_int8_max_k(d));
  if (pf_q4_tile(C, id == LinearId::GateUp) != nullptr) return 1;
  return 2 * size_t(d.shape(id).N / 1024);
}
// The launches of one layer kind's four int4 linears.
size_t slab_launches(const model::ModelDesc& d, model::LayerKind kind, PrefillBackend b, uint32_t C) {
  size_t n = 0;
  for (LinearId id : Qwen35::linear_order(kind))
    if (d.linear(id).kind == model::WeightKind::Int4) n += linear_launches(d, id, b, C);
  return n;
}
// A walk_layers pf_res_norm: one fused launch, every model (step_head's and step_mtp_kv's
// unfused pairs are counted there).
constexpr size_t kResNormLaunches = 1;
// `b` is the MLP's backend (dense_mlp_backend).
// l0-int8: gate||up without its quantiser (the post-attention norm writes its int8 rows, pf_res_norm_i8).
size_t gate_up_quant_saved(PrefillBackend b) { return b == PrefillBackend::L0Int8 ? 1 : 0; }
// l0-int8 under fp32_fused_operands(): qkv||z / q||k||v without their quantiser (the input norm writes their int8
// rows).
size_t mixer_quant_saved(PrefillBackend b) { return b == PrefillBackend::L0Int8 && fp32_fused_operands() ? 1 : 0; }
// l0-int8: out_proj without its quantiser where the GDN head writes its int8 rows (gdn_head_had).
size_t l0_gdn_layer_launches(const model::ModelDesc& d, PrefillBackend b, uint32_t C, bool one_card) {
  return kResNormLaunches + 1 + gdn_rows_launches(d, one_card, C) + kResNormLaunches +
         slab_launches(d, model::LayerKind::GDN, b, C) - (b == PrefillBackend::L0Int8 && gdn_head_had(d) ? 1 : 0) -
         gate_up_quant_saved(b) - mixer_quant_saved(b);
}
// l0-int8: o_proj without its quantiser where the gate writes its int8 rows (gate_had).
size_t l0_fa_layer_launches(const model::ModelDesc& d, PrefillBackend b, uint32_t C, uint32_t pos, KvCache kv, bool paged) {
  return kResNormLaunches + kAttnPrepLaunches + attn_chunk_launches(d, C, b, pos, kv, paged) +
         kAttnGateLaunches + kResNormLaunches + slab_launches(d, model::LayerKind::FA, b, C) - (gate_had(d, b) ? 1 : 0) -
         gate_up_quant_saved(b) - mixer_quant_saved(b);
}
}  // namespace
size_t step_chunk_launches(const model::ModelDesc& d, PrefillBackend b, uint32_t C, KvCache kv, uint32_t pos,
                           bool one_card, bool paged) {
  // An int8 split read in place widens nothing.
  const size_t widen = kv == KvCache::Int8 && !kv8_split_in_place(d, pos, C) ? d.fa_layers : 0;
  b = dense_mlp_backend(b, C);   // walk_layers' binding (step_tp_unit is not counted here)
  return 1 + d.gdn_layers * l0_gdn_layer_launches(d, b, C, one_card) +
         d.fa_layers * l0_fa_layer_launches(d, b, C, pos, kv, paged) + widen;
}
namespace {
// the launches a run of a pass appends on its own on one card: every GDN layer's gdn_chunk, every FA layer's prep,
// attention, gate and (int8) widening - the part of step_chunk_launches at (pos, C) a further run repeats.
size_t run_launches(const model::ModelDesc& d, PrefillBackend b, uint32_t pos, uint32_t C, KvCache kv, bool paged) {
  const size_t widen = kv == KvCache::Int8 && !kv8_split_in_place(d, pos, C) ? 1 : 0;
  const size_t attn =
      kAttnPrepLaunches + attn_chunk_launches(d, C, b, pos, kv, paged) + kAttnGateLaunches + widen;
  return d.gdn_layers * gdn_rows_launches(d, true, C) + d.fa_layers * attn;
}
}  // namespace

size_t step_pass_launches(const model::ModelDesc& d, PrefillBackend b,
                          std::span<const std::pair<uint32_t, uint32_t>> runs, KvCache kv, bool paged) {
  uint32_t C = 0;
  for (const auto& r : runs) C += r.second;
  size_t n = step_chunk_launches(d, b, C, kv, runs.front().first, true, paged) -
             run_launches(d, b, runs.front().first, C, kv, paged);
  for (const auto& [pos, rows] : runs) n += run_launches(d, b, pos, rows, kv, paged);
  return n;
}

}  // namespace runtime::prefill
