#include "runtime/dflash/dflash_buffers.h"

#include <cmath>
#include <cstring>

#include "kernels/dflash_dims.h"

namespace runtime::dflash {

namespace {
l0::Mem dev(l0::Context& ctx, size_t bytes) { return l0::Mem(ctx, l0::MemKind::Device, bytes); }
// A zero_on_reset buffer's fill: shared memory from the host, device memory on the list.
void fill(l0::CmdList& imm, l0::Mem& m) {
  if (m.kind() == l0::MemKind::Shared)
    std::memset(m.ptr(), 0, m.size());
  else
    imm.fill(m.ptr(), 0u, m.size());
}
}  // namespace

DFlashBuffers::DFlashBuffers(l0::Context& ctx, const model::DFlashDesc& d, uint32_t th, uint32_t rows, uint32_t ml,
                             loader::DraftFormat format, bool candidate_head, bool host_candidates, uint32_t dr,
                             bool hc)
    : desc(d),
      target_hidden(th),
      head_rows(rows),
      max_len(ml),
      draft_rows(dr),
      sz(sizes(d, th, rows, ml, format, candidate_head, dr)),
      dctl(ctx, hc ? l0::MemKind::Device : l0::MemKind::Shared, sz.dctl),
      out(ctx, hc ? l0::MemKind::Device : l0::MemKind::Shared, sz.out),
      host_copies(hc),
      dctl_host(hc ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.dctl) : nullptr),
      out_host(hc ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.out) : nullptr),
      rope(dev(ctx, sz.rope)),
      ring_k(dev(ctx, sz.ring_k)),
      ring_v(dev(ctx, sz.ring_v)),
      taps(dev(ctx, sz.taps)),
      resid(dev(ctx, sz.resid)),
      h(dev(ctx, sz.h)),
      x(dev(ctx, sz.x)),
      xa(dev(ctx, sz.xa)),
      gout(dev(ctx, sz.gout)),
      q(dev(ctx, sz.q)),
      kb(dev(ctx, sz.kb)),
      vb(dev(ctx, sz.vb)),
      part(dev(ctx, sz.part)),
      kv(dev(ctx, sz.kv)),
      logits(dev(ctx, sz.logits)),
      tpart(dev(ctx, sz.tpart)),
      cand(dev(ctx, sz.cand)),
      unary(dev(ctx, sz.unary)) {
  if (sz.co) co = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sz.co);
  if (sz.candidate) candidate = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sz.candidate);
  if (sz.rowsum) rowsum = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sz.rowsum);
  if (sz.hid) hid = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, sz.hid);
  for (auto [m, n] : {std::pair{&ds_raw, sz.ds_raw}, {&ds_packed, sz.ds_packed}, {&ds_rms, sz.ds_rms}, {&ds_base, sz.ds_base},
                      {&ds_tree, sz.ds_tree}})
    if (n) *m = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, n);
  if (host_candidates) {
    cand_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.cand);
    unary_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.unary);
    if (sz.ds_base) ds_base_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.ds_base);
  }
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
  const std::vector<float> t = rope_table(desc.theta, desc.head_dim, max_len + desc.block);
  imm.copy(rope.ptr(), t.data(), t.size() * 4);
}

DFlashSession::DFlashSession(l0::Context& ctx, const DFlashSizes& sz, bool hc)
    : dctl(ctx, hc ? l0::MemKind::Device : l0::MemKind::Shared, sz.dctl),
      out(ctx, hc ? l0::MemKind::Device : l0::MemKind::Shared, sz.out),
      ring_k(dev(ctx, sz.ring_k)),
      ring_v(dev(ctx, sz.ring_v)),
      taps(dev(ctx, sz.taps)),
      dctl_host(hc ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.dctl) : nullptr),
      out_host(hc ? std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.out) : nullptr) {
  l0::CmdList imm = l0::CmdList::immediate(ctx);
  zero(imm);
}

size_t DFlashSession::bytes() const { return gs::buffer_bytes<l0::Mem, SessionSizes>(*this); }

void DFlashSession::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, SessionSizes>(*this, [&](l0::Mem& m) { fill(imm, m); });
  for (l0::Mem* m : {dctl_host.get(), out_host.get()})
    if (m) std::memset(m->ptr(), 0, m->size());
}

void DFlashBuffers::add_sessions(l0::Context& ctx, uint32_t n) {
  while (sessions.size() + 1 < n) sessions.push_back(std::make_unique<DFlashSession>(ctx, sz, host_copies));
  if (n > 1 && !seqs) {
    const RowsSizes r = rows_sizes(sz, n);
    seqs = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, r.seqs);
    proj_seqs = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, r.proj_seqs);
    seqs_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, r.seqs);
    proj_seqs_host = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, r.proj_seqs);
    rows_taps = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, r.rows_taps);
    if (cand_host && n > kernels::dflash::kSeqs) {
      seqs_host1 = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, r.seqs);
      cand_host1 = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.cand);
      unary_host1 = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, sz.unary);
      for (l0::Mem* m : {seqs_host1.get(), cand_host1.get(), unary_host1.get()}) std::memset(m->ptr(), 0, m->size());
    }
    std::memset(seqs_host->ptr(), 0, r.seqs);
    std::memset(proj_seqs_host->ptr(), 0, r.proj_seqs);
    l0::CmdList imm = l0::CmdList::immediate(ctx);
    imm.fill(seqs->ptr(), 0u, seqs->size());
    imm.fill(proj_seqs->ptr(), 0u, proj_seqs->size());
    imm.fill(rows_taps->ptr(), 0u, rows_taps->size());
  }
}

DFlashBuffers::Session DFlashBuffers::session(uint32_t s) {
  if (s == 0) return {&dctl, &out, &ring_k, &ring_v, &taps, dctl_host.get(), out_host.get()};
  DFlashSession& x = *sessions.at(s - 1);
  return {&x.dctl, &x.out, &x.ring_k, &x.ring_v, &x.taps, x.dctl_host.get(), x.out_host.get()};
}

void DFlashBuffers::zero_session(l0::CmdList& imm, uint32_t s) {
  if (s == 0) {
    gs::zero<l0::Mem, SessionSizes>(*this, [&](l0::Mem& m) { fill(imm, m); });
    for (l0::Mem* m : {dctl_host.get(), out_host.get()})
      if (m) std::memset(m->ptr(), 0, m->size());
  } else
    sessions.at(s - 1)->zero(imm);
}

size_t DFlashBuffers::bytes() const {
  size_t b = gs::buffer_bytes<l0::Mem, SessionSizes, DFlashSizes, RowsSizes>(*this);
  for (const auto& s : sessions) b += s->bytes();
  return b;
}

// Every zero_on_reset buffer: the first session's and the draft list's scratch (not the RoPE table, a constant).
void DFlashBuffers::zero(l0::CmdList& imm) {
  gs::zero<l0::Mem, SessionSizes, DFlashSizes, RowsSizes>(*this, [&](l0::Mem& m) { fill(imm, m); });
  for (l0::Mem* m : {dctl_host.get(), out_host.get(), cand_host.get(), unary_host.get(), ds_base_host.get()})
    if (m) std::memset(m->ptr(), 0, m->size());
}

}  // namespace runtime::dflash
