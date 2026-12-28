#include "runtime/buffers.h"

#include <cstddef>
#include <stdexcept>
#include "l0/cmdlist.h"
#include "runtime/control.h"

// Every size here comes from runtime/buffer_sizes.cc - the formulas, the model
// constants they read and the arithmetic tests/runtime/buffers_test.cc pins all live
// there (the memory planner adds up the same functions). What stays here
// is what is not a size: the memory kind of each allocation and the zero fills.
namespace runtime {

// --- PersistentBuffers -------------------------------------------------------

PersistentBuffers::PersistentBuffers(l0::Context& ctx, uint32_t max_len,
                                     const model::ModelDesc& desc, KvCache kv, l0::MemKind control_kind)
    : PersistentBuffers(ctx, max_len, sizes(max_len, desc, kv),
                        kv_layout(max_len, desc, desc.fa_layers, kv), control_kind) {}

PersistentBuffers::PersistentBuffers(l0::Context& ctx, uint32_t max_len, const PersistentSizes& s,
                                     const KvLayout& kv, l0::MemKind control_kind)
    : control(ctx, control_kind, s.control),
      gdn_state(ctx, l0::MemKind::Device, s.gdn_state),
      conv_ring(ctx, l0::MemKind::Device, s.conv_ring),
      kv_k(ctx, l0::MemKind::Device, s.kv_k),
      kv_v(ctx, l0::MemKind::Device, s.kv_v),
      max_len(max_len),
      kv_lay(kv) {
  // A run starts from an empty GDN state, an empty conv ring, an empty KV
  // cache and pos = 0. Scratch is written before it is read every token, so
  // it is left alone. The immediate list is synchronous: the fills have
  // landed when the constructor returns.
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
}

namespace {
// one K or V allocation of layout L at positions [0, end) of every layer, and at int8 their scales; the whole
// allocation, as before, once end reaches max_len.
void zero_kv(l0::CmdList& imm, l0::Mem& m, const KvLayout& L, uint32_t end) {
  if (end >= L.max_len) {
    imm.fill(m.ptr(), 0u, m.size());
    return;
  }
  if (end == 0) return;
  uint8_t* b = m.as<uint8_t>();
  for (uint32_t l = 0; l < L.layers; ++l) {
    imm.fill(b + L.rows_offset(l), 0u, size_t(end) * L.row_bytes());
    if (L.scale_row_bytes()) imm.fill(b + L.scales_offset(l), 0u, size_t(end) * L.scale_row_bytes());
  }
}
}  // namespace

void PersistentBuffers::zero(l0::CmdList& imm, uint32_t kv_end) {
  gs::zero<l0::Mem, PersistentSizes>(*this, [&](l0::Mem& m) {
    if (&m == &kv_k || &m == &kv_v)
      zero_kv(imm, m, kv_lay, kv_end);
    else
      imm.fill(m.ptr(), 0u, m.size());
  });
}

size_t PersistentBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, PersistentSizes>(*this); }

// --- DecodeScratch -----------------------------------------------------------

DecodeScratch::DecodeScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc, uint32_t rows)
    : DecodeScratch(ctx, sizes(max_len, desc, rows)) {}

DecodeScratch::DecodeScratch(l0::Context& ctx, const DecodeScratchSizes& s)
    : resid(ctx, l0::MemKind::Device, s.resid),
      x(ctx, l0::MemKind::Device, s.x),
      partials(ctx, l0::MemKind::Device, s.partials),
      ab_out(ctx, l0::MemKind::Device, s.ab_out),
      norm_sumsq(ctx, l0::MemKind::Device, s.norm_sumsq),
      gdn_o(ctx, l0::MemKind::Device, s.gdn_o),
      attn_q(ctx, l0::MemKind::Device, s.attn_q),
      attn_gate(ctx, l0::MemKind::Device, s.attn_gate),
      attn_part(ctx, l0::MemKind::Device, s.attn_part),
      attn_out(ctx, l0::MemKind::Device, s.attn_out),
      logits(ctx, l0::MemKind::Device, s.logits),
      argmax_part(ctx, l0::MemKind::Device, s.argmax_part) {}

size_t DecodeScratch::bytes() const { return gs::buffer_bytes<l0::Mem, DecodeScratchSizes>(*this); }

// --- PrefillScratch ----------------------------------------------------------

PrefillScratch::PrefillScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                               uint32_t chunk_cap, uint32_t kv8_len)
    : PrefillScratch(ctx, max_len, desc, chunk_cap, kv8_len, sizes(max_len, desc, chunk_cap)) {}

PrefillScratch::PrefillScratch(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                               uint32_t chunk_cap, uint32_t kv8_len, const PrefillScratchSizes& s)
    // `ids` is the one Host allocation: the host writes C ids per chunk and
    // the device gathers embeddings from them.
    : ids(ctx, l0::MemKind::Host, s.ids),
      resid(ctx, l0::MemKind::Device, s.resid),
      x(ctx, l0::MemKind::Device, s.x),
      partials(ctx, l0::MemKind::Device, s.partials),
      ab_out(ctx, l0::MemKind::Device, s.ab_out),
      norm_sumsq(ctx, l0::MemKind::Device, s.norm_sumsq),
      gdn_o(ctx, l0::MemKind::Device, s.gdn_o),
      mixer_out(ctx, l0::MemKind::Device, s.mixer_out),
      logits(ctx, l0::MemKind::Device, s.logits),
      argmax_part(ctx, l0::MemKind::Device, s.argmax_part),
      gdn_xb(ctx, l0::MemKind::Device, s.gdn_xb),
      gdn_seed(ctx, l0::MemKind::Device, s.gdn_seed),
      gdn_g(ctx, l0::MemKind::Device, s.gdn_g),
      gdn_beta(ctx, l0::MemKind::Device, s.gdn_beta),
      gdn_A(ctx, l0::MemKind::Device, s.gdn_A),
      gdn_A2(ctx, l0::MemKind::Device, s.gdn_A2),
      gdn_w(ctx, l0::MemKind::Device, s.gdn_w),
      gdn_u(ctx, l0::MemKind::Device, s.gdn_u),
      pf_q(ctx, l0::MemKind::Device, s.pf_q),
      pf_attn(ctx, l0::MemKind::Device, s.pf_attn),
      pf_o(ctx, l0::MemKind::Device, s.pf_o),
      pf_rowsum(ctx, l0::MemKind::Device, s.pf_rowsum),
      max_len(max_len),
      kv8_len(kv8_len ? kv8_len : max_len),
      ctx_(&ctx),
      desc_(&desc),
      chunk_cap_(chunk_cap) {
  // Nothing is zero-filled: no prefill kernel reads scratch it has not first
  // written, and the prefill determinism gate is the standing proof of that -
  // the same rule, and the same reason, Engine::reset() gives for decode.
}

size_t PrefillScratch::bytes() const { return gs::buffer_bytes<l0::Mem, PrefillScratchSizes>(*this); }

l0::Mem& PrefillScratch::slab_buffer() {
  if (!slab)
    slab = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, sizes(max_len, *desc_, chunk_cap_).slab);
  return *slab;
}
l0::Mem& PrefillScratch::pf_s_buffer() {
  if (!pf_s)
    pf_s = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, sizes(max_len, *desc_, chunk_cap_).pf_s);
  return *pf_s;
}
l0::Mem& PrefillScratch::pf_p_buffer() {
  if (!pf_p)
    pf_p = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, sizes(max_len, *desc_, chunk_cap_).pf_p);
  return *pf_p;
}
l0::Mem& PrefillScratch::kv8_raw_buffer() {
  if (!kv8_raw) {
    const size_t bytes = sizes(kv8_len, *desc_, chunk_cap_).kv8_raw;   // one sequence's positions
    if (bytes == 0) throw std::runtime_error("int8 raw prefill scratch requires 24 query / 4 KV heads (or a TP card's 12 / 2)");
    kv8_raw = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, bytes);
  }
  return *kv8_raw;
}
l0::Mem& PrefillScratch::pf_split_buffer() {
  if (!pf_split) {
    const size_t bytes = sizes(kv8_len, *desc_, chunk_cap_).pf_split;   // one sequence's depth
    if (bytes == 0) throw std::runtime_error("the split flash's scratch requires 24 query / 4 KV heads (or a TP card's 12 / 2)");
    pf_split = std::make_unique<l0::Mem>(*ctx_, l0::MemKind::Device, bytes);
  }
  return *pf_split;
}
l0::Mem& PrefillScratch::gemm_slab(const void* w, size_t bytes, bool& fresh) {
  auto it = gemm_slabs_.find(w);
  fresh = it == gemm_slabs_.end();
  if (fresh) it = gemm_slabs_.try_emplace(w, *ctx_, l0::MemKind::Device, bytes).first;
  if (it->second.size() != bytes) throw std::logic_error("runtime::PrefillScratch::gemm_slab: one weight, two sizes");
  return it->second;
}
const l0::Mem* PrefillScratch::resident_slabs(const void* w) const {
  const auto it = resident_.find(w);
  return it == resident_.end() ? nullptr : &it->second;
}
l0::Mem& PrefillScratch::make_resident_slabs(const void* w, size_t bytes) {
  return resident_.try_emplace(w, *ctx_, l0::MemKind::Device, bytes).first->second;
}
size_t PrefillScratch::resident_bytes() const {
  size_t b = 0;
  for (const auto& [w, m] : resident_) b += m.size();
  return b;
}
size_t PrefillScratch::lazy_bytes() const {
  size_t g = 0;
  for (const auto& [w, m] : gemm_slabs_) g += m.size();
  return gs::buffer_bytes<l0::Mem, PrefillLazySizes>(*this) + g;
}

// --- MtpBuffers -----------------------------------------------------

MtpBuffers::MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                       KvCache kv, uint32_t n_slots, uint32_t n_seqs, bool pending)
    : MtpBuffers(ctx, max_len, sizes(max_len, desc, kv, n_slots, n_seqs, pending),
                 kv_layout(max_len, desc, 1, kv), n_slots, n_seqs) {}

MtpBuffers::MtpBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& card,
                       const model::ModelDesc& head, KvCache kv, uint32_t n_seqs)
    : MtpBuffers(ctx, max_len, tp_sizes(max_len, card, head, kv, n_seqs), kv_layout(max_len, head, 1, kv), kSlots,
                 n_seqs) {}

MtpBuffers::MtpBuffers(l0::Context& ctx, uint32_t max_len, const MtpSizes& s,
                       const KvLayout& kv, uint32_t n_slots, uint32_t n_seqs)
    : hctl(ctx, l0::MemKind::Shared, s.hctl),
      gdn_spec(s.gdn_spec ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, s.gdn_spec) : nullptr),
      kv_k(ctx, l0::MemKind::Device, s.kv_k),
      kv_v(ctx, l0::MemKind::Device, s.kv_v),
      hh(ctx, l0::MemKind::Device, s.hh),
      dh(ctx, l0::MemKind::Device, s.dh),
      logits(ctx, l0::MemKind::Device, s.logits),
      max_len(max_len),
      kv_lay(kv),
      slots(n_slots),
      seqs(n_seqs) {
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
}

void MtpBuffers::zero(l0::CmdList& imm, uint32_t kv_end) {
  gs::zero<l0::Mem, MtpSizes>(*this, [&](l0::Mem& m) {
    if (&m == &kv_k || &m == &kv_v)
      zero_kv(imm, m, kv_lay, kv_end);
    else
      imm.fill(m.ptr(), 0u, m.size());
  });
}

size_t MtpBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, MtpSizes>(*this); }

// --- SlotBuffers --------------------------------------------------

SlotBuffers::SlotBuffers(l0::Context& ctx, const model::ModelDesc& desc, uint32_t n_seqs, bool mtp, uint32_t kv_pages)
    : states(SlotDims::sizes(desc, n_seqs, mtp).states
                 ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, SlotDims::sizes(desc, n_seqs, mtp).states)
                 : nullptr),
      rings(SlotDims::sizes(desc, n_seqs, mtp).rings
                ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, SlotDims::sizes(desc, n_seqs, mtp).rings)
                : nullptr),
      controls(ctx, l0::MemKind::Shared, SlotDims::sizes(desc, n_seqs, mtp, kv_pages).controls),
      pages(ctx, l0::MemKind::Device, SlotDims::sizes(desc, n_seqs, mtp, kv_pages).pages),
      seqs(n_seqs) {
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
}

size_t SlotBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, SlotSizes>(*this); }

void SlotBuffers::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, SlotSizes>(*this, [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });   // pages: kept
}

// --- EngineBuffers -------------------------------------------------

size_t EngineBuffers::bytes() const { return gs::buffer_bytes<l0::Mem, EngineSizes>(*this); }

void EngineBuffers::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, EngineSizes>(*this, [&](l0::Mem& m) { imm.fill(m.ptr(), 0u, m.size()); });
}

// --- DecodeBuffers, the view -------------------------------------------------

DecodeBuffers::DecodeBuffers(l0::Context& ctx, uint32_t max_len, const model::ModelDesc& desc,
                             KvCache kv)
    : own_p_(new PersistentBuffers(ctx, max_len, desc, kv)),
      own_s_(new DecodeScratch(ctx, max_len, desc)),
      control(own_p_->control),
      gdn_state(own_p_->gdn_state),
      conv_ring(own_p_->conv_ring),
      kv_k(own_p_->kv_k),
      kv_v(own_p_->kv_v),
      resid(own_s_->resid),
      x(own_s_->x),
      partials(own_s_->partials),
      ab_out(own_s_->ab_out),
      norm_sumsq(own_s_->norm_sumsq),
      gdn_o(own_s_->gdn_o),
      attn_q(own_s_->attn_q),
      attn_gate(own_s_->attn_gate),
      attn_part(own_s_->attn_part),
      attn_out(own_s_->attn_out),
      logits(own_s_->logits),
      argmax_part(own_s_->argmax_part),
      max_len(max_len),
      kv_lay(own_p_->kv_lay) {}

DecodeBuffers::DecodeBuffers(PersistentBuffers& p, DecodeScratch& s)
    : control(p.control),
      gdn_state(p.gdn_state),
      conv_ring(p.conv_ring),
      kv_k(p.kv_k),
      kv_v(p.kv_v),
      resid(s.resid),
      x(s.x),
      partials(s.partials),
      ab_out(s.ab_out),
      norm_sumsq(s.norm_sumsq),
      gdn_o(s.gdn_o),
      attn_q(s.attn_q),
      attn_gate(s.attn_gate),
      attn_part(s.attn_part),
      attn_out(s.attn_out),
      logits(s.logits),
      argmax_part(s.argmax_part),
      max_len(p.max_len),
      kv_lay(p.kv_lay) {}

size_t DecodeBuffers::persistent_bytes() const {
  return control.size() + gdn_state.size() + conv_ring.size() + kv_k.size() + kv_v.size();
}

size_t DecodeBuffers::scratch_bytes() const {
  return resid.size() + x.size() + partials.size() + ab_out.size() + norm_sumsq.size() +
         gdn_o.size() + attn_q.size() + attn_gate.size() + attn_part.size() + attn_out.size() +
         logits.size() + argmax_part.size();
}
}  // namespace runtime
