// gdn_step's SPEC_SLOTS build - the MTP verify step's
// per-row GDN state.
//
// One synthetic GDN layer. The reference is the shipped M = 1 kernel run M times in a
// row (row m at pos + m, carrying the ring and the state); the candidate is
// gdn_step_slots_M<M> once over the M rows, reading the state from slot `live` and
// writing the state after row m into slot (live + m) % slots. Each written slot must equal
// the reference state after that row bitwise (the two do the same per-row arithmetic),
// gdn_o too, the conv ring must match, the slots not written must be untouched, and a
// second run must be bitwise identical. Cases: M = 1..4 over 4 slots (MTP's builds), live
// 0 and 3, and M = 1..8 over 8 slots (DFlash's gdn_step_slots_M<M>_N8), live 0 and 5 (the
// slot index wraps); pos 14 (the conv ring's position index wraps inside the rows at
// M >= 3). The M >= 2 builds batch the rows' l2norms (gdn_step.cl,
// NORMS_BATCHED) - this is their bitwise gate. --rows-tree: only the row lists' builds for draft trees (rows_tree_case).
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <optional>
#include <random>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "check.h"
#include "common/bf16.h"
#include "gdn_ref.h"
#include "kernels/kernels.h"
#include "l0/cmdlist.h"
#include "l0/context.h"
#include "l0/fence.h"
#include "l0/kernel.h"
#include "l0/memory.h"
#include "l0/module.h"
#include "l0/queue.h"
#include "runtime/batch_rows.h"
#include "runtime/control.h"
#include "runtime/draft_tree.h"
#include "runtime/tree_schedule.h"

namespace {
using gdn_ref::kAbStride;
using gdn_ref::kChunks;
// the DEFERRED builds: a work-item a state column, kernels::gdn_defer_cols columns a work-group (one card's 128, a tp
// card's 64); their _C64 twins at one card's heads keep 64 (grid (48, 2))
uint32_t defer_chunks(uint32_t heads) { return 128 / kernels::gdn_defer_cols(heads); }
constexpr uint32_t kC64Chunks = 2;
using gdn_ref::kConvRows;
using gdn_ref::kDim;
using gdn_ref::kHeads;
using gdn_ref::kQkvzN;
using gdn_ref::kRing;

constexpr size_t kSmallFloats = 164480 / 4;
constexpr size_t kStateElems = size_t(kHeads) * kDim * kDim;       // one layer
constexpr size_t kSlotStride = 48 * kStateElems;                    // SPEC_SLOT_STRIDE
constexpr size_t kRingElems = size_t(kRing) * kConvRows;
constexpr uint32_t kMaxSlots = 8;

std::vector<float> normal(size_t n, uint32_t seed, float sigma) {
  std::mt19937 rng(seed);
  std::normal_distribution<float> d(0.f, sigma);
  std::vector<float> v(n);
  for (auto& e : v) e = d(rng);
  return v;
}

struct Dev {
  l0::Context ctx{0};
  l0::Queue q{ctx};
  l0::Fence fence{q};
  l0::CmdList imm = l0::CmdList::immediate(ctx);
};

void run(Dev& d, l0::Kernel& k, uint32_t gx, uint32_t gy) {
  l0::CmdList list = l0::CmdList::regular(d.ctx);
  list.launch(k, gx, gy);
  list.close();
  d.q.execute(list, &d.fence);
  d.fence.wait();
}

double cosine(const float* a, const float* b, size_t n, double* max_abs) {
  double ab = 0, aa = 0, bb = 0;
  *max_abs = 0;
  for (size_t i = 0; i < n; ++i) {
    ab += double(a[i]) * b[i];
    aa += double(a[i]) * a[i];
    bb += double(b[i]) * b[i];
    *max_abs = std::fmax(*max_abs, std::fabs(double(a[i]) - b[i]));
  }
  return ab / std::sqrt(aa * bb);
}

void run_case(Dev& d, l0::Mem& spec, uint32_t M, uint32_t kSlots, uint32_t live, uint32_t pos, uint32_t seed) {
  std::vector<float> qkvz = normal(size_t(M) * kQkvzN, seed + 1, 1.f);
  std::vector<float> ab = normal(size_t(M) * kAbStride, seed + 2, 1.f);
  std::vector<float> small = normal(kSmallFloats, seed + 3, 0.3f);
  std::mt19937 rng(seed + 4);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f);
  for (uint32_t h = 0; h < kHeads; ++h) {
    small[gdn_ref::kNegAOff + h] = -std::exp(alog(rng));
    small[gdn_ref::kDtBiasOff + h] = dtb(rng);
  }
  std::vector<uint16_t> ring0(kRingElems);
  for (size_t i = 0; i < ring0.size(); ++i)
    ring0[i] = common::f32_to_bf16(float(int(i * 7919 % 4001) - 2000) / 1000.f);
  const std::vector<float> state0 = normal(kStateElems, seed + 6, 0.5f);

  l0::Mem ctrl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  l0::Mem qb(d.ctx, l0::MemKind::Device, qkvz.size() * 4), abb(d.ctx, l0::MemKind::Device, ab.size() * 4);
  l0::Mem sb(d.ctx, l0::MemKind::Device, small.size() * 4);
  l0::Mem rb(d.ctx, l0::MemKind::Device, kRingElems * 2), st(d.ctx, l0::MemKind::Device, kStateElems * 4);
  l0::Mem ob(d.ctx, l0::MemKind::Device, size_t(M) * kHeads * kDim * 4);
  d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
  runtime::Control* c = ctrl.as<runtime::Control>();

  // Reference: the shipped M = 1 kernel, row by row.
  l0::Module m1(d.ctx, kernels::path(kernels::gdn_step_variant(1)));
  l0::Kernel k1(m1, "gdn_step");
  k1.group_size(256);
  d.imm.copy(rb.ptr(), ring0.data(), kRingElems * 2);
  d.imm.copy(st.ptr(), state0.data(), kStateElems * 4);
  std::vector<std::vector<float>> ref_state(M, std::vector<float>(kStateElems));
  std::vector<float> ref_o(size_t(M) * kHeads * kDim);
  for (uint32_t m = 0; m < M; ++m) {
    *c = runtime::Control{};
    c->pos = pos + m;
    c->n_active = 1;
    d.imm.copy(qb.ptr(), qkvz.data() + size_t(m) * kQkvzN, size_t(kQkvzN) * 4);
    d.imm.copy(abb.ptr(), ab.data() + size_t(m) * kAbStride, size_t(kAbStride) * 4);
    k1.arg_ptr(0, ctrl.ptr());
    k1.arg_ptr(1, qb.ptr());
    k1.arg_ptr(2, abb.ptr());
    k1.arg_ptr(3, sb.ptr());
    k1.arg_ptr(4, rb.ptr());
    k1.arg_ptr(5, st.ptr());
    k1.arg_ptr(6, ob.ptr());
    run(d, k1, kHeads, kChunks);
    d.imm.copy(ref_state[m].data(), st.ptr(), kStateElems * 4);
    d.imm.copy(ref_o.data() + size_t(m) * kHeads * kDim, ob.ptr(), size_t(kHeads) * kDim * 4);
  }
  std::vector<uint16_t> ref_ring(kRingElems);
  d.imm.copy(ref_ring.data(), rb.ptr(), kRingElems * 2);

  // Candidate: the slots build over all M rows, state in slot `live`.
  l0::Module ms(d.ctx, kernels::path(kernels::gdn_step_slots_variant(M, 48, kernels::kRefGdnKHeads, kernels::kRefGdnVHeads, kSlots)));
  l0::Kernel ks(ms, "gdn_step");
  ks.group_size(256);
  auto slot = [&](uint32_t s) -> float* {
    return s == 0 ? st.as<float>() : spec.as<float>() + size_t(s - 1) * kSlotStride;
  };
  std::vector<std::vector<float>> got(2, std::vector<float>(size_t(kSlots) * kStateElems));
  std::vector<float> got_o(ref_o.size());
  std::vector<uint16_t> got_ring(kRingElems);
  const std::vector<float> sentinel(kStateElems, 12345.0f);
  for (int rep = 0; rep < 2; ++rep) {
    for (uint32_t s = 0; s < kSlots; ++s)
      d.imm.copy(slot(s), s == live ? state0.data() : sentinel.data(), kStateElems * 4);
    d.imm.copy(rb.ptr(), ring0.data(), kRingElems * 2);
    d.imm.copy(qb.ptr(), qkvz.data(), qkvz.size() * 4);
    d.imm.copy(abb.ptr(), ab.data(), ab.size() * 4);
    *c = runtime::Control{};
    c->pos = pos;
    c->n_active = M;
    c->gdn_live = live;
    ks.arg_ptr(0, ctrl.ptr());
    ks.arg_ptr(1, qb.ptr());
    ks.arg_ptr(2, abb.ptr());
    ks.arg_ptr(3, sb.ptr());
    ks.arg_ptr(4, rb.ptr());
    ks.arg_ptr(5, st.ptr());
    ks.arg_ptr(6, ob.ptr());
    ks.arg_ptr(7, spec.ptr());
    run(d, ks, kHeads, kChunks);
    for (uint32_t s = 0; s < kSlots; ++s)
      d.imm.copy(got[rep].data() + size_t(s) * kStateElems, slot(s), kStateElems * 4);
    if (rep == 0) {
      d.imm.copy(got_o.data(), ob.ptr(), got_o.size() * 4);
      d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
    }
  }
  CHECK(std::memcmp(got[0].data(), got[1].data(), got[0].size() * 4) == 0);
  CHECK(std::memcmp(got_ring.data(), ref_ring.data(), kRingElems * 2) == 0);
  double oma = 0;
  const double oc = cosine(got_o.data(), ref_o.data(), ref_o.size(), &oma);
  CHECK(std::memcmp(got_o.data(), ref_o.data(), ref_o.size() * 4) == 0);
  for (uint32_t m = 0; m < M; ++m) {
    const float* g = got[0].data() + size_t((live + m) % kSlots) * kStateElems;
    double ma = 0;
    const double cs = cosine(g, ref_state[m].data(), kStateElems, &ma);
    const bool bits = std::memcmp(g, ref_state[m].data(), kStateElems * 4) == 0;
    std::printf("  M=%u live=%u pos=%u row %u -> slot %u: cos %.9f max abs %.3e%s\n", M, live, pos,
                m, (live + m) % kSlots, cs, ma, bits ? " (bitwise)" : "");
    CHECK(bits);
  }
  // Slots the rows did not reach keep the sentinel.
  for (uint32_t s = 0; s < kSlots; ++s) {
    bool written = false;
    for (uint32_t m = 0; m < M; ++m) written |= (live + m) % kSlots == s;
    if (!written)
      CHECK(std::memcmp(got[0].data() + size_t(s) * kStateElems, sentinel.data(),
                        kStateElems * 4) == 0);
  }
  std::printf("gdn_step_slots M=%u slots=%u live=%u: gdn_o cos %.9f max abs %.3e, ring bitwise\n", M, kSlots,
              live, oc, oma);

  // verify-cost-m8: the DEFERRED build over the same M rows (parity 0 in, the rows' inputs to parity 1) - gdn_o and
  // the ring bitwise the reference's, the state untouched; then for every j the flush (gdn_step_defer_M1 at n_active
  // 0, rows 0..j pending in parity 1) from state0 - bitwise the reference state after row j.
  if (kSlots != 8 || live != 0) return;
  l0::Mem pend(d.ctx, l0::MemKind::Device, 2 * kernels::kGdnPendParityBytes);
  l0::Module md(d.ctx, kernels::path(kernels::gdn_step_defer_variant(M)));
  l0::Kernel kd(md, "gdn_step");
  kd.group_size(256);
  l0::Module mf(d.ctx, kernels::path(kernels::gdn_step_defer_variant(1)));
  l0::Kernel kf(mf, "gdn_step");
  kf.group_size(256);
  for (l0::Kernel* k : {&kd, &kf}) {
    k->arg_ptr(0, ctrl.ptr());
    k->arg_ptr(1, qb.ptr());
    k->arg_ptr(2, abb.ptr());
    k->arg_ptr(3, sb.ptr());
    k->arg_ptr(4, rb.ptr());
    k->arg_ptr(5, st.ptr());
    k->arg_ptr(6, ob.ptr());
    k->arg_ptr(7, pend.ptr());
  }
  d.imm.copy(st.ptr(), state0.data(), kStateElems * 4);
  d.imm.copy(rb.ptr(), ring0.data(), kRingElems * 2);
  d.imm.fill(ob.ptr(), 0u, ob.size());
  *c = runtime::Control{};
  c->pos = pos;
  c->n_active = M;
  run(d, kd, kHeads, defer_chunks(kHeads));
  std::vector<float> dst(kStateElems);
  d.imm.copy(dst.data(), st.ptr(), kStateElems * 4);
  d.imm.copy(got_o.data(), ob.ptr(), got_o.size() * 4);
  d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
  CHECK(std::memcmp(dst.data(), state0.data(), kStateElems * 4) == 0);
  CHECK(std::memcmp(got_o.data(), ref_o.data(), ref_o.size() * 4) == 0);
  CHECK(std::memcmp(got_ring.data(), ref_ring.data(), kRingElems * 2) == 0);
  for (uint32_t j = 0; j < M; ++j) {
    d.imm.copy(st.ptr(), state0.data(), kStateElems * 4);
    *c = runtime::Control{};
    c->pos = pos + j + 1;
    c->n_active = 0;
    c->gdn_pend = (j + 1) | (1u << 8);
    run(d, kf, kHeads, defer_chunks(kHeads));
    d.imm.copy(dst.data(), st.ptr(), kStateElems * 4);
    const bool bits = std::memcmp(dst.data(), ref_state[j].data(), kStateElems * 4) == 0;
    std::printf("  deferred M=%u: rows 0..%u replayed%s\n", M, j, bits ? " (bitwise)" : " - DIFFERS");
    CHECK(bits);
  }
  d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
  CHECK(std::memcmp(got_ring.data(), ref_ring.data(), kRingElems * 2) == 0);   // the flush writes no ring
  std::printf("gdn_step_defer M=%u: gdn_o, ring and every replayed state bitwise\n", M);
}
// The row lists' DEFERRED row builds (gdn_step_rows_defer_M8[_W32][_GK8V24], a work-item a state column, grid (heads,
// defer_chunks)) against a twin - the band-tree build (_BAND, grid (heads, 4)) at one card's 16 / 48 heads and a tp
// card's 8 / 24, or one card's 64-column build (_C64, grid (48, 2)). Both arms' prep launch (the wide build) is the
// column arm's _PREP binary, the band twin's own command line. The 8-row table:
// three sequences - slot 0 (state index 0) 3 rows at pos 14 (the ring index wraps) with 4 pending rows, slot 1 2 rows
// at 40 with none, slot 2 3 rows at 200 with 2 from parity 1. The wide build (its gdn_rows_prep launch first, grid z a
// sequence): a 16-row table of four sequences, 4 rows each at 14 / 40 / 200 / 77 with 4 / 0 / 2 / 3 pending rows, two
// chunks of 8. Both arms from the same states, rings and pending rows: gdn_o, the states, rings and both parities'
// pending rows bitwise; `bench`: then lists of 30 layers each arm (the same table, the replay every launch), 3 warm-up
// replays, 3 rounds of 20 A / B interleaved, the median round in us a layer.
void rows_case(Dev& d, const std::string& vc, const std::string& twin, uint32_t KH, uint32_t VH, size_t slot_stride,
               size_t ring_stride, size_t pend_seq, size_t pend_par, uint32_t nega_off, bool bench) {
  const bool wide = vc.find("_W32") != std::string::npos;
  const uint32_t NSEQ = wide ? 4 : 3;
  const std::vector<std::array<uint32_t, 3>> runs =   // rows, pos, pend
      wide ? std::vector<std::array<uint32_t, 3>>{{4, 14, 4}, {4, 40, 0}, {4, 200, 2 | (1u << 8)}, {4, 77, 3}}
           : std::vector<std::array<uint32_t, 3>>{{3, 14, 4}, {2, 40, 0}, {3, 200, 2 | (1u << 8)}};
  const uint32_t M = wide ? 16 : 8;
  const std::string vb = vc + twin;
  const uint32_t chunks_c = defer_chunks(VH), chunks_b = twin == "_BAND" ? kChunks : kC64Chunks;
  const uint32_t conv = (2 * KH + VH) * kDim, qn = conv + VH * kDim;
  const size_t state_n = size_t(VH) * kDim * kDim, ring_n = size_t(kRing) * conv, o_n = size_t(M) * VH * kDim,
               pend_layer = kernels::gdn_pend_layer_bytes(KH, VH);
  const std::vector<float> qkvz = normal(size_t(M) * qn, 701, 1.f), ab = normal(size_t(M) * kAbStride, 702, 1.f);
  std::vector<float> small = normal(kSmallFloats, 703, 0.3f);
  std::mt19937 rng(704);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f), u01(0.3f, 0.95f), uk(-0.2f, 0.2f);
  for (uint32_t h = 0; h < VH; ++h) {
    small[nega_off + h] = -std::exp(alog(rng));
    small[nega_off + VH + h] = dtb(rng);   // DTBIAS_OFF = NEGA_OFF + v-heads on both command lines
  }
  // a parity's layer slice: kf and v bf16, then {decay, beta} fp32
  std::vector<uint8_t> pend0(pend_layer);
  {
    uint16_t* u = reinterpret_cast<uint16_t*>(pend0.data());
    const size_t nu = size_t(64) * (KH + VH) * kDim;
    for (size_t i = 0; i < nu; ++i) u[i] = common::f32_to_bf16(uk(rng));
    float* f = reinterpret_cast<float*>(pend0.data() + nu * 2);
    for (size_t i = 0; i < size_t(64) * VH * 2; ++i) f[i] = u01(rng);
  }
  std::vector<std::vector<float>> states;
  std::vector<std::vector<uint16_t>> rings;
  for (uint32_t s = 0; s < NSEQ; ++s) {
    states.push_back(normal(state_n, 710 + s, 0.5f));
    std::vector<uint16_t> r(ring_n);
    for (size_t i = 0; i < r.size(); ++i) r[i] = common::f32_to_bf16(float(int((i + s) * 7919 % 4001) - 2000) / 1000.f);
    rings.push_back(std::move(r));
  }
  runtime::BatchRowTable table{};
  for (uint32_t s = 0, m = 0; s < NSEQ; ++s)
    for (uint32_t j = 0; j < runs[s][0]; ++j, ++m) {
      runtime::BatchRow& r = table.row[m];
      r.pos = runs[s][1] + j;
      r.src = r.dst = s;
      r.slot = s;
      r.pend = runs[s][2];
    }
  struct Arm {
    l0::Mem ctrl, st0, pool, ring0, rpool, pend, o, rows, prep;
  };
  // gdn_step.cl GDN_PREP's words: qf and kf [32][KHEADS][DIM], {decay, beta} [32][HEADS], v bf16 [32][HEADS][DIM]
  const size_t prep_b = (size_t(32) * (2 * KH * kDim + 2 * VH) + size_t(32) * VH * kDim / 2) * 4;
  const auto put = [&](l0::Mem& m, size_t off, const void* p, size_t n) {
    d.imm.copy(static_cast<uint8_t*>(m.ptr()) + off, p, n);
  };
  l0::Mem qb(d.ctx, l0::MemKind::Device, qkvz.size() * 4), abb(d.ctx, l0::MemKind::Device, ab.size() * 4),
      sb(d.ctx, l0::MemKind::Device, small.size() * 4);
  d.imm.copy(qb.ptr(), qkvz.data(), qkvz.size() * 4);
  d.imm.copy(abb.ptr(), ab.data(), ab.size() * 4);
  d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
  const auto make = [&]() {
    Arm a{l0::Mem(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
          l0::Mem(d.ctx, l0::MemKind::Device, state_n * 4),
          l0::Mem(d.ctx, l0::MemKind::Device, (NSEQ - 1) * slot_stride * 4),
          l0::Mem(d.ctx, l0::MemKind::Device, ring_n * 2),
          l0::Mem(d.ctx, l0::MemKind::Device, (NSEQ - 1) * ring_stride * 2),
          l0::Mem(d.ctx, l0::MemKind::Device, NSEQ * pend_seq),
          l0::Mem(d.ctx, l0::MemKind::Device, o_n * 4),
          l0::Mem(d.ctx, l0::MemKind::Shared, sizeof(table)),
          l0::Mem(d.ctx, l0::MemKind::Device, prep_b)};
    *a.ctrl.as<runtime::Control>() = runtime::Control{};
    a.ctrl.as<runtime::Control>()->n_active = M;
    std::memcpy(a.rows.ptr(), &table, sizeof(table));
    put(a.st0, 0, states[0].data(), state_n * 4);
    put(a.ring0, 0, rings[0].data(), ring_n * 2);
    for (uint32_t s = 1; s < NSEQ; ++s) {
      put(a.pool, (s - 1) * slot_stride * 4, states[s].data(), state_n * 4);
      put(a.rpool, (s - 1) * ring_stride * 2, rings[s].data(), ring_n * 2);
    }
    for (uint32_t s = 0; s < NSEQ; ++s)
      for (uint32_t par = 0; par < 2; ++par) put(a.pend, s * pend_seq + par * pend_par, pend0.data(), pend_layer);
    d.imm.fill(a.o.ptr(), 0u, o_n * 4);
    return a;
  };
  const auto kern = [&](l0::Module& mod, Arm& a) {
    l0::Kernel k(mod, "gdn_step");
    k.group_size(256);
    k.arg_ptr(0, a.ctrl.ptr());
    k.arg_ptr(1, qb.ptr());
    k.arg_ptr(2, abb.ptr());
    k.arg_ptr(3, sb.ptr());
    k.arg_ptr(4, a.ring0.ptr());
    k.arg_ptr(5, a.st0.ptr());
    k.arg_ptr(6, a.o.ptr());
    k.arg_ptr(7, a.pool.ptr());
    k.arg_ptr(8, a.rpool.ptr());
    k.arg_ptr(9, a.rows.ptr());
    k.arg_ptr(10, a.pend.ptr());
    if (wide) k.arg_ptr(11, a.prep.ptr());
    return k;
  };
  const auto prep = [&](l0::Module& mod, Arm& a) {
    l0::Kernel k(mod, "gdn_rows_prep");
    k.group_size(256);
    k.arg_ptr(0, a.ctrl.ptr());
    k.arg_ptr(1, qb.ptr());
    k.arg_ptr(2, abb.ptr());
    k.arg_ptr(3, sb.ptr());
    k.arg_ptr(4, a.ring0.ptr());
    k.arg_ptr(5, a.rpool.ptr());
    k.arg_ptr(6, a.rows.ptr());
    k.arg_ptr(7, a.prep.ptr());
    return k;
  };
  l0::Module mc(d.ctx, kernels::path(vc)), mb(d.ctx, kernels::path(vb)),
      mp(d.ctx, kernels::path(wide ? vc + "_PREP" : vb));   // the prep binary (kernels::gdn_rows_prep_variant)
  // a layer: the prep launch (wide), then the step over (heads, chunks, sequences)
  const auto layer = [&](l0::CmdList& l, std::vector<l0::Kernel>& keep, l0::Module& mod, Arm& a, uint32_t chunks) {
    if (wide) {
      keep.push_back(prep(mp, a));
      l.launch(keep.back(), KH, 32, 1);
    }
    keep.push_back(kern(mod, a));
    l.launch(keep.back(), VH, chunks, wide ? NSEQ : 1);
  };
  Arm A = make(), B = make();
  for (int arm = 0; arm < 2; ++arm) {
    std::vector<l0::Kernel> keep;
    keep.reserve(2);
    l0::CmdList l = l0::CmdList::regular(d.ctx);
    layer(l, keep, arm ? mb : mc, arm ? B : A, arm ? chunks_b : chunks_c);
    l.close();
    d.q.execute(l, &d.fence);
    d.fence.wait();
  }
  const auto same = [&](l0::Mem& a, l0::Mem& b, size_t off, size_t n) {
    std::vector<uint8_t> x(n), y(n);
    d.imm.copy(x.data(), static_cast<uint8_t*>(a.ptr()) + off, n);
    d.imm.copy(y.data(), static_cast<uint8_t*>(b.ptr()) + off, n);
    return x == y;
  };
  bool ok = same(A.o, B.o, 0, o_n * 4) && same(A.st0, B.st0, 0, state_n * 4) && same(A.ring0, B.ring0, 0, ring_n * 2);
  for (uint32_t s = 1; s < NSEQ; ++s)
    ok = ok && same(A.pool, B.pool, (s - 1) * slot_stride * 4, state_n * 4) &&
         same(A.rpool, B.rpool, (s - 1) * ring_stride * 2, ring_n * 2);
  for (uint32_t s = 0; s < NSEQ; ++s)
    for (uint32_t par = 0; par < 2; ++par) ok = ok && same(A.pend, B.pend, s * pend_seq + par * pend_par, pend_layer);
  std::vector<float> st1(state_n);
  d.imm.copy(st1.data(), A.st0.ptr(), state_n * 4);
  const bool replayed = st1 != states[0];   // slot 0's 4 pending rows went into its state
  std::printf("%s: %u sequences, %u rows, against %s: gdn_o, states, rings and pending rows %s%s\n", vc.c_str(), NSEQ,
              M, vb.c_str(), ok ? "bitwise" : "DIFFER", replayed ? "" : " (slot 0 not replayed)");
  CHECK(ok);
  CHECK(replayed);
  if (!bench) return;
  constexpr uint32_t L = 30, NR = 20, ROUNDS = 3;
  l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
  std::vector<l0::Kernel> ka, kb;
  ka.reserve(2 * L);
  kb.reserve(2 * L);
  for (uint32_t l = 0; l < L; ++l) layer(la, ka, mc, A, chunks_c), layer(lb, kb, mb, B, chunks_b);
  la.close();
  lb.close();
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.fence);
    d.fence.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  for (int i = 0; i < 3; ++i) replay(la), replay(lb);
  std::vector<double> ta, tb;
  for (uint32_t round = 0; round < ROUNDS; ++round) {
    double sa = 0, sb2 = 0;
    for (uint32_t i = 0; i < NR; ++i) sb2 += replay(lb), sa += replay(la);
    ta.push_back(sa / (NR * L) * 1e6);
    tb.push_back(sb2 / (NR * L) * 1e6);
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-rows %u / %u heads, %u sequences, %u rows%s: %s %.1f us, %s %.1f us a layer (%.2fx)\n", KH, VH,
              NSEQ, M, wide ? " (prep + step)" : "", vb.c_str(), tb[1], vc.c_str(), ta[1], tb[1] / ta[1]);
}
// The row lists' builds for draft trees (`vc` + _TREE; the wide list's prep twin too): two requests in one list, request 0
// with 4 pending rows at a position where the ring's index wraps. First chains given as trees against the chain build:
// gdn_o, the states, the rings and the pending rows bitwise. Then trees: every row's gdn_o, its pending rows and its conv
// input in the ring against the last row of a chain-build list that holds its path as a chain.
void rows_tree_case(Dev& d, const std::string& vc, uint32_t KH, uint32_t VH, size_t slot_stride, size_t ring_stride,
                    size_t pend_seq, size_t pend_par, uint32_t nega_off) {
  const bool wide = vc.find("_W32") != std::string::npos;
  if (!std::filesystem::exists(kernels::path(vc + "_TREE"))) {
    std::printf("%s_TREE: not in this build\n", vc.c_str());
    return;
  }
  const uint32_t M = wide ? 16 : 8, conv = (2 * KH + VH) * kDim, qn = conv + VH * kDim;
  const size_t state_n = size_t(VH) * kDim * kDim, ring_n = size_t(kRing) * conv, o_row = size_t(VH) * kDim,
               pend_layer = kernels::gdn_pend_layer_bytes(KH, VH);
  const std::vector<float> qkvz = normal(size_t(M) * qn, 801, 1.f), ab = normal(size_t(M) * kAbStride, 802, 1.f);
  std::vector<float> small = normal(kSmallFloats, 803, 0.3f);
  std::mt19937 rng(804);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f), u01(0.3f, 0.95f), uk(-0.2f, 0.2f);
  for (uint32_t h = 0; h < VH; ++h) {
    small[nega_off + h] = -std::exp(alog(rng));
    small[nega_off + VH + h] = dtb(rng);
  }
  std::vector<uint8_t> pend0(pend_layer);
  const size_t kfv = size_t(64) * (KH + VH) * kDim;   // bf16 words, then {decay, beta} fp32
  for (size_t i = 0; i < kfv; ++i) reinterpret_cast<uint16_t*>(pend0.data())[i] = common::f32_to_bf16(uk(rng));
  for (size_t i = 0; i < size_t(64) * VH * 2; ++i) reinterpret_cast<float*>(pend0.data() + kfv * 2)[i] = u01(rng);
  const uint32_t pos[2] = {14, 40}, pend_word[2] = {4, 0};
  std::vector<float> state[2] = {normal(state_n, 810, 0.5f), normal(state_n, 811, 0.5f)};
  std::vector<uint16_t> ring(ring_n);
  for (size_t i = 0; i < ring_n; ++i) ring[i] = common::f32_to_bf16(float(int(i * 7919 % 4001) - 2000) / 1000.f);

  struct Result {
    std::vector<float> o;
    std::vector<uint8_t> pend[2];
    std::vector<uint16_t> ring[2];
    std::vector<float> state[2];
  };
  // one list: request q's rows with these parents, list row r's inputs the case's row `input[r]`
  const auto run_list = [&](bool tree, const std::array<std::vector<uint8_t>, 2>& parents, const std::vector<uint32_t>& input) {
    const uint32_t n = uint32_t(input.size());
    std::vector<float> q(size_t(M) * qn, 0.f), a(size_t(M) * kAbStride, 0.f);
    for (uint32_t r = 0; r < n; ++r) {
      std::copy_n(&qkvz[size_t(input[r]) * qn], qn, &q[size_t(r) * qn]);
      std::copy_n(&ab[size_t(input[r]) * kAbStride], kAbStride, &a[size_t(r) * kAbStride]);
    }
    l0::Mem ctrl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control)), rows(d.ctx, l0::MemKind::Shared, sizeof(runtime::BatchRowTable)),
        table(d.ctx, l0::MemKind::Shared, 32 * sizeof(runtime::TreeRow)), qb(d.ctx, l0::MemKind::Device, q.size() * 4),
        abb(d.ctx, l0::MemKind::Device, a.size() * 4), sb(d.ctx, l0::MemKind::Device, small.size() * 4),
        st0(d.ctx, l0::MemKind::Device, state_n * 4), pool(d.ctx, l0::MemKind::Device, slot_stride * 4),
        ring0(d.ctx, l0::MemKind::Device, ring_n * 2), rpool(d.ctx, l0::MemKind::Device, ring_stride * 2),
        pend(d.ctx, l0::MemKind::Device, 2 * pend_seq), o(d.ctx, l0::MemKind::Device, size_t(M) * o_row * 4),
        words(d.ctx, l0::MemKind::Device, (size_t(32) * (2 * KH * kDim + 2 * VH) + size_t(32) * VH * kDim / 2) * 4),
        tree_x(d.ctx, l0::MemKind::Device, size_t(10) * state_n * 4);
    d.imm.copy(qb.ptr(), q.data(), q.size() * 4);
    d.imm.copy(abb.ptr(), a.data(), a.size() * 4);
    d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
    d.imm.copy(st0.ptr(), state[0].data(), state_n * 4);
    d.imm.copy(pool.ptr(), state[1].data(), state_n * 4);
    d.imm.copy(ring0.ptr(), ring.data(), ring_n * 2);
    d.imm.copy(rpool.ptr(), ring.data(), ring_n * 2);
    for (uint32_t s = 0; s < 2; ++s)
      for (uint32_t par = 0; par < 2; ++par)
        d.imm.copy(pend.as<uint8_t>() + s * pend_seq + par * pend_par, pend0.data(), pend_layer);
    d.imm.fill(o.ptr(), 0u, o.size());
    *ctrl.as<runtime::Control>() = runtime::Control{};
    ctrl.as<runtime::Control>()->n_active = n;
    auto* bt = rows.as<runtime::BatchRowTable>();
    auto* tt = table.as<runtime::TreeRow>();
    std::memset(rows.ptr(), 0, rows.size());
    uint32_t m = 0;
    for (uint32_t s = 0; s < 2; ++s) {
      if (parents[s].empty()) continue;
      runtime::tree_rows(parents[s], tt + m);
      for (uint32_t i = 0; i < parents[s].size(); ++i, ++m) {
        runtime::BatchRow& r = bt->row[m];
        r.pos = pos[s] + tt[m].depth;
        r.kv_base = i - tt[m].depth;
        r.src = r.dst = r.slot = s;
        r.pend = pend_word[s];
      }
    }
    runtime::tree_pad(tt, m, M);
    const std::string form = tree ? "_TREE" : "";
    std::optional<l0::Module> prep;
    std::vector<l0::Kernel> ks;
    ks.reserve(2);
    l0::CmdList l = l0::CmdList::regular(d.ctx);
    if (wide) {
      prep.emplace(d.ctx, kernels::path(vc + "_PREP" + form));
      l0::Kernel& k = ks.emplace_back(*prep, "gdn_rows_prep");
      k.group_size(256);
      const void* args[] = {ctrl.ptr(), qb.ptr(), abb.ptr(), sb.ptr(), ring0.ptr(), rpool.ptr(), rows.ptr(), words.ptr()};
      for (uint32_t i = 0; i < 8; ++i) k.arg_ptr(i, args[i]);
      if (tree) k.arg_ptr(8, table.ptr());
      l.launch(k, KH, 32, 1);
    }
    l0::Module step(d.ctx, kernels::path(vc + form));
    l0::Kernel& k = ks.emplace_back(step, "gdn_step");
    k.group_size(256);
    std::vector<const void*> args{ctrl.ptr(), qb.ptr(), abb.ptr(), sb.ptr(), ring0.ptr(), st0.ptr(), o.ptr(), pool.ptr(),
                                  rpool.ptr(), rows.ptr(), pend.ptr()};
    if (wide) args.push_back(words.ptr());
    if (tree) args.insert(args.end(), {tree_x.ptr(), table.ptr()});
    for (uint32_t i = 0; i < args.size(); ++i) k.arg_ptr(i, args[i]);
    l.launch(k, VH, defer_chunks(VH), wide ? 2 : 1);
    l.close();
    d.q.execute(l, &d.fence);
    d.fence.wait();
    Result r;
    r.o.resize(size_t(M) * o_row);
    d.imm.copy(r.o.data(), o.ptr(), r.o.size() * 4);
    for (uint32_t s = 0; s < 2; ++s) {
      r.pend[s].resize(pend_layer);   // the parity the list wrote
      d.imm.copy(r.pend[s].data(), pend.as<uint8_t>() + s * pend_seq + pend_par, pend_layer);
      r.ring[s].resize(ring_n);
      d.imm.copy(r.ring[s].data(), (s ? rpool : ring0).ptr(), ring_n * 2);
      r.state[s].resize(state_n);
      d.imm.copy(r.state[s].data(), (s ? pool : st0).ptr(), state_n * 4);
    }
    return r;
  };
  // a request's row i in the pending rows: kf, v, {decay, beta}
  const auto pending = [&](const std::vector<uint8_t>& p, uint32_t i) {
    std::vector<uint8_t> out;
    const size_t kf = KH * kDim * 2, v = VH * kDim * 2, sc = VH * 8;
    for (const auto& [off, b] : {std::pair<size_t, size_t>{0, kf}, {64 * kf, v}, {64 * (kf + v), sc}})
      out.insert(out.end(), p.begin() + off + i * b, p.begin() + off + (i + 1) * b);
    return out;
  };
  const auto seen = [&](const Result& r, uint32_t s, uint32_t list_row, uint32_t i) {
    std::vector<uint8_t> b(o_row * 4);
    std::memcpy(b.data(), &r.o[size_t(list_row) * o_row], b.size());
    const std::vector<uint8_t> p = pending(r.pend[s], i);
    b.insert(b.end(), p.begin(), p.end());
    const auto* c = reinterpret_cast<const uint8_t*>(&r.ring[s][size_t((pos[s] + i) % kRing) * conv]);
    b.insert(b.end(), c, c + conv * 2);
    return b;
  };
  std::vector<uint32_t> all(M);
  for (uint32_t r = 0; r < M; ++r) all[r] = r;
  {
    const std::array<std::vector<uint8_t>, 2> chains{runtime::chain_parents(M / 2), runtime::chain_parents(M / 2)};
    const Result t = run_list(true, chains, all), c = run_list(false, chains, all);
    CHECK(t.o == c.o);
    for (uint32_t s = 0; s < 2; ++s) CHECK(t.pend[s] == c.pend[s] && t.ring[s] == c.ring[s] && t.state[s] == c.state[s]);
  }
  uint32_t checked = 0;
  using P = std::array<std::vector<uint8_t>, 2>;
  const std::vector<P> cases =
      wide ? std::vector<P>{P{std::vector<uint8_t>{0, 0, 1, 2, 1, 0, 5, 6, 7, 5, 8, 10}, {0, 0, 0, 2}},
                            P{std::vector<uint8_t>{0, 0, 0, 0}, {0, 0, 1, 2, 3, 4, 5, 0, 7, 8, 1, 10}},
                            P{std::vector<uint8_t>{0, 0, 1, 2, 3, 4, 5, 0, 7, 8, 1, 10, 2, 12, 7, 14}, {}}}
           : std::vector<P>{P{std::vector<uint8_t>{0, 0, 1, 0, 3}, {0, 0, 0}}, P{std::vector<uint8_t>{0, 0, 1, 0, 3, 4, 3, 2}, {}}};
  for (const P& parents : cases) {
    const Result t = run_list(true, parents, all);
    uint32_t m0 = 0;
    for (uint32_t s = 0; s < 2; ++s) {
      const std::vector<uint8_t>& p = parents[s];
      for (uint32_t r = 0; r < p.size(); ++r) {
        std::vector<uint32_t> path;
        for (uint32_t x = r;; x = p[x]) {
          path.insert(path.begin(), m0 + x);
          if (x == 0) break;
        }
        P chain;
        chain[s] = runtime::chain_parents(uint32_t(path.size()));
        const uint32_t last = uint32_t(path.size()) - 1;
        const Result c = run_list(false, chain, path);
        std::vector<uint8_t> a = seen(t, s, m0 + r, r), b = seen(c, s, last, last);
        if (a != b) std::fprintf(stderr, "%s_TREE: request %u row %u of %zu differs\n", vc.c_str(), s, r, p.size());
        CHECK(a == b);
        CHECK(t.state[s] == c.state[s]);   // the committed rows replayed, no row of the list in it
        ++checked;
      }
      m0 += uint32_t(p.size());
    }
  }
  std::printf("%s_TREE: chains as trees, and %u rows of %zu lists of trees against their paths, bitwise\n", vc.c_str(), checked,
              cases.size());
}
// The 16-row DEFERRED step at any heads (gdn_step_defer_M16[_GK..][_G1]) against the 8-row one twice: rows 0..7 to parity 1,
// then rows 8..15, that launch replaying the first eight into the state. gdn_o over the 16 rows, the ring and the sixteen
// pending rows bitwise. `layers`: 48, or 1 (_G1: a layer's own buffer, 64 columns a work-group).
void defer_halves_case(Dev& d, uint32_t KH, uint32_t VH, uint32_t layers) {
  const uint32_t conv = (2 * KH + VH) * kDim, qn = conv + VH * kDim, nega_off = 4 * conv;
  const uint32_t chunks = layers == 1 ? kC64Chunks : defer_chunks(VH);
  const std::string g = layers == 1 ? "_G1" : "";
  const std::string v16 = kernels::gdn_step_defer_variant(16, 48, KH, VH) + g;
  const std::string v8 = kernels::gdn_step_defer_variant(8, 48, KH, VH) + g;
  const size_t state_n = size_t(VH) * kDim * kDim, ring_n = size_t(kRing) * conv, o_n = size_t(16) * VH * kDim,
               par = kernels::gdn_pend_parity_bytes(layers, KH, VH), kf = size_t(KH) * kDim * 2, vb = size_t(VH) * kDim * 2,
               sc = size_t(VH) * 2 * 4;
  const std::vector<float> qkvz = normal(size_t(16) * qn, 821, 1.f), ab = normal(size_t(16) * kAbStride, 822, 1.f);
  std::vector<float> small = normal(kSmallFloats, 823, 0.3f);
  std::mt19937 rng(824);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f);
  for (uint32_t h = 0; h < VH; ++h) {
    small[nega_off + h] = -std::exp(alog(rng));
    small[nega_off + VH + h] = dtb(rng);
  }
  std::vector<uint16_t> ring0(ring_n);
  for (size_t i = 0; i < ring0.size(); ++i) ring0[i] = common::f32_to_bf16(float(int(i * 7919 % 4001) - 2000) / 1000.f);
  const std::vector<float> state0 = normal(state_n, 825, 0.5f);
  l0::Mem qb(d.ctx, l0::MemKind::Device, qkvz.size() * 4), abb(d.ctx, l0::MemKind::Device, ab.size() * 4),
      sb(d.ctx, l0::MemKind::Device, small.size() * 4), ctrl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  d.imm.copy(qb.ptr(), qkvz.data(), qkvz.size() * 4);
  d.imm.copy(abb.ptr(), ab.data(), ab.size() * 4);
  d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
  std::vector<float> o[2];
  std::vector<uint16_t> ring[2];
  std::vector<uint8_t> pend[2];
  for (const bool halves : {false, true}) {
    const uint32_t M = halves ? 8 : 16;
    l0::Mem st(d.ctx, l0::MemKind::Device, state_n * 4), rb(d.ctx, l0::MemKind::Device, ring_n * 2),
        ob(d.ctx, l0::MemKind::Device, o_n * 4), pb(d.ctx, l0::MemKind::Device, 2 * par);
    d.imm.copy(st.ptr(), state0.data(), state_n * 4);
    d.imm.copy(rb.ptr(), ring0.data(), ring_n * 2);
    d.imm.fill(ob.ptr(), 0u, ob.size());
    d.imm.fill(pb.ptr(), 0u, pb.size());
    l0::Module mod(d.ctx, kernels::path(halves ? v8 : v16));
    for (uint32_t r0 = 0; r0 < 16; r0 += M) {
      runtime::Control* c = ctrl.as<runtime::Control>();
      *c = runtime::Control{};
      c->pos = 200 + r0;
      c->n_active = M;
      c->gdn_pend = r0 ? r0 | (1u << 8) : 0;
      l0::Kernel k(mod, "gdn_step");
      k.group_size(256);
      k.arg_ptr(0, ctrl.ptr());
      k.arg_ptr(1, qb.as<float>() + size_t(r0) * qn);
      k.arg_ptr(2, abb.as<float>() + size_t(r0) * kAbStride);
      k.arg_ptr(3, sb.ptr());
      k.arg_ptr(4, rb.ptr());
      k.arg_ptr(5, st.ptr());
      k.arg_ptr(6, ob.as<float>() + size_t(r0) * VH * kDim);
      k.arg_ptr(7, pb.ptr());
      run(d, k, VH, chunks);
    }
    o[halves].resize(o_n);
    ring[halves].resize(ring_n);
    d.imm.copy(o[halves].data(), ob.ptr(), o_n * 4);
    d.imm.copy(ring[halves].data(), rb.ptr(), ring_n * 2);
    // the sixteen rows of a pending layer: kf bf16 [64][k-heads][128], v bf16 [64][v-heads][128], {decay, beta} fp32
    // [64][v-heads]
    const auto rows = [&](uint32_t parity, uint32_t n) {
      size_t at = size_t(parity) * par;
      for (const size_t row : {kf, vb, sc}) {
        std::vector<uint8_t> b(row * n);
        d.imm.copy(b.data(), static_cast<const uint8_t*>(pb.ptr()) + at, b.size());
        pend[halves].insert(pend[halves].end(), b.begin(), b.end());
        at += row * 64;
      }
    };
    rows(1, M);
    if (halves) rows(0, 8);
  }
  std::vector<uint8_t> joined;   // each half's rows behind one another, as the 16-row build keeps them
  const size_t half = 8 * (kf + vb + sc);
  for (size_t at = 0; const size_t row : {kf, vb, sc}) {
    for (const size_t h : {size_t(0), half})
      joined.insert(joined.end(), pend[1].begin() + h + at, pend[1].begin() + h + at + 8 * row);
    at += 8 * row;
  }
  bool finite = true;
  for (const float x : o[0]) finite = finite && std::isfinite(x);
  const bool ok = std::memcmp(o[0].data(), o[1].data(), o_n * 4) == 0 && ring[0] == ring[1] && pend[0] == joined;
  std::printf("%s over 16 rows against %s twice: gdn_o, ring and pending rows %s\n", v16.c_str(), v8.c_str(),
              ok ? "bitwise" : "DIFFER");
  CHECK(ok && finite);
}

// The verify lists' DEFERRED build at one card's heads (gdn_step_defer_M<M>, grid (48, defer_chunks)) against its
// 64-column twin (_C64, grid (48, 2)) at M rows: both from the same Control (pos 200), ring, state and pending rows, a
// step that leaves M rows to parity 1 and then one that replays 4 of them: gdn_o, state, ring and both parities bitwise
// after each; `bench`: then lists of 30 layers (a state and a pending-row slice a layer, the replay every launch), 3
// warm-up replays, 3 rounds of 20 A / B interleaved, the median round in us a layer.
void defer_cols_case(Dev& d, uint32_t M, bool bench) {
  constexpr uint32_t L = 30, REP = 4;
  const std::string vc = kernels::gdn_step_defer_variant(M), vb = vc + "_C64";
  const std::vector<float> qkvz = normal(size_t(M) * kQkvzN, 801 + M, 1.f);
  const std::vector<float> ab = normal(size_t(M) * kAbStride, 802, 1.f);
  std::vector<float> small = normal(kSmallFloats, 803, 0.3f);
  std::mt19937 rng(804);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f);
  for (uint32_t h = 0; h < kHeads; ++h) {
    small[gdn_ref::kNegAOff + h] = -std::exp(alog(rng));
    small[gdn_ref::kDtBiasOff + h] = dtb(rng);
  }
  std::vector<uint16_t> ring0(kRingElems);
  for (size_t i = 0; i < ring0.size(); ++i) ring0[i] = common::f32_to_bf16(float(int(i * 7919 % 4001) - 2000) / 1000.f);
  const std::vector<float> state0 = normal(kStateElems, 805, 0.5f);
  const size_t o_n = size_t(M) * kHeads * kDim, pend_b = 2 * kernels::kGdnPendParityBytes;
  l0::Mem qb(d.ctx, l0::MemKind::Device, qkvz.size() * 4), abb(d.ctx, l0::MemKind::Device, ab.size() * 4),
      sb(d.ctx, l0::MemKind::Device, small.size() * 4);
  d.imm.copy(qb.ptr(), qkvz.data(), qkvz.size() * 4);
  d.imm.copy(abb.ptr(), ab.data(), ab.size() * 4);
  d.imm.copy(sb.ptr(), small.data(), small.size() * 4);
  struct Arm {
    l0::Mem ctrl, ring, pend, o;
    std::vector<l0::Mem> state;
  };
  const auto make = [&]() {
    Arm a{l0::Mem(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
          l0::Mem(d.ctx, l0::MemKind::Device, kRingElems * 2), l0::Mem(d.ctx, l0::MemKind::Device, pend_b),
          l0::Mem(d.ctx, l0::MemKind::Device, o_n * 4), {}};
    *a.ctrl.as<runtime::Control>() = runtime::Control{};
    a.ctrl.as<runtime::Control>()->pos = 200;
    a.ctrl.as<runtime::Control>()->n_active = M;
    d.imm.copy(a.ring.ptr(), ring0.data(), kRingElems * 2);
    d.imm.fill(a.pend.ptr(), 0u, pend_b);
    d.imm.fill(a.o.ptr(), 0u, o_n * 4);
    for (uint32_t l = 0; l < L; ++l) {
      a.state.emplace_back(d.ctx, l0::MemKind::Device, kStateElems * 4);
      d.imm.copy(a.state.back().ptr(), state0.data(), kStateElems * 4);
    }
    return a;
  };
  const auto kern = [&](l0::Module& mod, Arm& a, uint32_t l) {
    l0::Kernel k(mod, "gdn_step");
    k.group_size(256);
    k.arg_ptr(0, a.ctrl.ptr());
    k.arg_ptr(1, qb.ptr());
    k.arg_ptr(2, abb.ptr());
    k.arg_ptr(3, sb.ptr());
    k.arg_ptr(4, a.ring.ptr());
    k.arg_ptr(5, a.state[l].ptr());
    k.arg_ptr(6, a.o.ptr());
    k.arg_ptr(7, static_cast<uint8_t*>(a.pend.ptr()) + size_t(l) * kernels::kGdnPendLayerBytes);
    return k;
  };
  l0::Module mc(d.ctx, kernels::path(vc)), mb(d.ctx, kernels::path(vb));
  const uint32_t cc = defer_chunks(kHeads);
  Arm A = make(), B = make();
  const auto same = [&](l0::Mem& a, l0::Mem& b, size_t n) {
    std::vector<uint8_t> x(n), y(n);
    d.imm.copy(x.data(), a.ptr(), n);
    d.imm.copy(y.data(), b.ptr(), n);
    return x == y;
  };
  const auto same_all = [&]() {
    return same(A.o, B.o, o_n * 4) && same(A.state[0], B.state[0], kStateElems * 4) &&
           same(A.ring, B.ring, kRingElems * 2) && same(A.pend, B.pend, pend_b);
  };
  bool ok = true;
  for (int step = 0; step < 2; ++step) {   // M rows to parity 1, then a step replaying REP of them
    if (step == 1) A.ctrl.as<runtime::Control>()->gdn_pend = B.ctrl.as<runtime::Control>()->gdn_pend = REP | (1u << 8);
    l0::Kernel ka = kern(mc, A, 0), kb = kern(mb, B, 0);
    run(d, ka, kHeads, cc);
    run(d, kb, kHeads, kC64Chunks);
    ok = ok && same_all();
  }
  std::printf("%s (grid %u x %u) against %s (%u x %u), %u rows, %u replayed: gdn_o, state, ring and pending rows %s\n",
              vc.c_str(), kHeads, cc, vb.c_str(), kHeads, kC64Chunks, M, REP, ok ? "bitwise" : "DIFFER");
  CHECK(ok);
  if (!bench) return;
  constexpr uint32_t NR = 20, ROUNDS = 3;
  l0::CmdList la = l0::CmdList::regular(d.ctx), lb = l0::CmdList::regular(d.ctx);
  std::vector<l0::Kernel> ka, kb;
  ka.reserve(L);
  kb.reserve(L);
  for (uint32_t l = 0; l < L; ++l) {
    ka.push_back(kern(mc, A, l));
    la.launch(ka.back(), kHeads, cc, 1);
    kb.push_back(kern(mb, B, l));
    lb.launch(kb.back(), kHeads, kC64Chunks, 1);
  }
  la.close();
  lb.close();
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.fence);
    d.fence.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  for (int i = 0; i < 3; ++i) replay(la), replay(lb);
  std::vector<double> ta, tb;
  for (uint32_t round = 0; round < ROUNDS; ++round) {
    double sa = 0, sb2 = 0;
    for (uint32_t i = 0; i < NR; ++i) sb2 += replay(lb), sa += replay(la);
    ta.push_back(sa / (NR * L) * 1e6);
    tb.push_back(sb2 / (NR * L) * 1e6);
  }
  std::sort(ta.begin(), ta.end());
  std::sort(tb.begin(), tb.end());
  std::printf("bench-cols %u rows (%u replayed): %s %.1f us, %s %.1f us a layer (%.2fx)\n", M, REP, vb.c_str(), tb[1],
              vc.c_str(), ta[1], tb[1] / ta[1]);
}

// A draft tree in the 16-row list (gdn_step_defer_M16_TREE and its 64-column twin, gdn_step.cl TREE). parent[r - 1]
// for rows 1..n; its description (Control::tree): depths, ancestor masks and runtime::tree_schedule's order.
runtime::TreeDesc tree_desc(const std::vector<uint8_t>& parent) {
  runtime::TreeDesc t{};
  const uint32_t rows = uint32_t(parent.size()) + 1;
  t.rows = rows;
  t.anc[0] = 1;
  for (uint32_t r = 1; r < rows; ++r) {
    t.parent[r] = parent[r - 1];
    t.depth[r] = uint8_t(t.depth[parent[r - 1]] + 1);
    t.anc[r] = uint16_t(t.anc[parent[r - 1]] | (1u << r));
  }
  const std::vector<runtime::TreeStep> st = runtime::tree_schedule(parent);
  for (size_t i = 0; i < st.size(); ++i) {
    t.sched[i][0] = st[i].row;
    t.sched[i][1] = st[i].restore < 0 ? TREE_NONE : uint8_t(st[i].restore);
    t.sched[i][2] = st[i].save < 0 ? TREE_NONE : uint8_t(st[i].save);
  }
  return t;
}
std::vector<uint8_t> chain_parents(uint32_t nodes) {
  std::vector<uint8_t> p(nodes);
  for (uint32_t r = 1; r <= nodes; ++r) p[r - 1] = uint8_t(r - 1);
  return p;
}
uint32_t restores(const runtime::TreeDesc& t) {
  uint32_t n = 0;
  for (uint32_t s = 0; s < t.rows; ++s) n += t.sched[s][1] != TREE_NONE;
  return n;
}

struct TreeIn {
  std::vector<float> qkvz, ab, small, state0;
  std::vector<uint16_t> ring0;
  l0::Mem qb, abb, sb;
};
TreeIn tree_inputs(Dev& d, uint32_t seed) {
  constexpr uint32_t M = 16;
  TreeIn in{normal(size_t(M) * kQkvzN, seed + 1, 1.f), normal(size_t(M) * kAbStride, seed + 2, 1.f),
            normal(kSmallFloats, seed + 3, 0.3f), normal(kStateElems, seed + 6, 0.5f), std::vector<uint16_t>(kRingElems),
            l0::Mem(d.ctx, l0::MemKind::Device, size_t(M) * kQkvzN * 4),
            l0::Mem(d.ctx, l0::MemKind::Device, size_t(M) * kAbStride * 4),
            l0::Mem(d.ctx, l0::MemKind::Device, kSmallFloats * 4)};
  std::mt19937 rng(seed + 4);
  std::uniform_real_distribution<float> alog(-4.0f, 0.5f), dtb(-1.0f, 1.0f);
  for (uint32_t h = 0; h < kHeads; ++h) {
    in.small[gdn_ref::kNegAOff + h] = -std::exp(alog(rng));
    in.small[gdn_ref::kDtBiasOff + h] = dtb(rng);
  }
  for (size_t i = 0; i < in.ring0.size(); ++i)
    in.ring0[i] = common::f32_to_bf16(float(int(i * 7919 % 4001) - 2000) / 1000.f);
  d.imm.copy(in.qb.ptr(), in.qkvz.data(), in.qkvz.size() * 4);
  d.imm.copy(in.abb.ptr(), in.ab.data(), in.ab.size() * 4);
  d.imm.copy(in.sb.ptr(), in.small.data(), in.small.size() * 4);
  return in;
}

// --tree: every tree row against the shipped M = 1 kernel walking the row's path from the start state (row r of
// the path at pos + its depth): its gdn_o and its conv input (ring slot (pos + r) % 32 against the path's last slot)
// bitwise; its pending rows by replay - the path's rows copied to rows 0..d of a fresh pending buffer and replayed by
// the flush (gdn_step_defer_M1 at n_active 0) from the start state: bitwise the reference state after the row. Then a
// tree whose nodes are all the anchor's children reaches 14 restores, past the replay's worst 12.
void tree_case(Dev& d, const std::string& vt, uint32_t chunks, const std::vector<uint8_t>& parent,
               uint32_t pos, uint32_t seed) {
  constexpr uint32_t M = 16;
  const TreeIn in = [&] { return tree_inputs(d, seed); }();
  const runtime::TreeDesc td = tree_desc(parent);
  const uint32_t rows = td.rows;
  const size_t o_row = size_t(kHeads) * kDim, pend_b = 2 * kernels::kGdnPendParityBytes;
  l0::Mem ctrl(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
  l0::Mem rb(d.ctx, l0::MemKind::Device, kRingElems * 2), st(d.ctx, l0::MemKind::Device, kStateElems * 4);
  l0::Mem ob(d.ctx, l0::MemKind::Device, M * o_row * 4), pend(d.ctx, l0::MemKind::Device, pend_b);
  l0::Mem tx(d.ctx, l0::MemKind::Device, kernels::gdn_tree_scratch_bytes(kHeads));
  l0::Mem q1(d.ctx, l0::MemKind::Device, size_t(kQkvzN) * 4), a1(d.ctx, l0::MemKind::Device, size_t(kAbStride) * 4);
  runtime::Control* c = ctrl.as<runtime::Control>();

  // the reference: each row's path, row by row on the M = 1 kernel
  l0::Module m1(d.ctx, kernels::path(kernels::gdn_step_variant(1)));
  l0::Kernel k1(m1, "gdn_step");
  k1.group_size(256);
  std::vector<std::vector<float>> ref_state(rows, std::vector<float>(kStateElems));
  std::vector<float> ref_o(rows * o_row);
  std::vector<std::vector<uint16_t>> ref_conv(rows, std::vector<uint16_t>(kConvRows));
  std::vector<std::vector<uint8_t>> paths(rows);
  for (uint32_t m = 0; m < rows; ++m) {
    for (uint32_t r = m;; r = td.parent[r]) {
      paths[m].insert(paths[m].begin(), uint8_t(r));
      if (r == 0) break;
    }
    d.imm.copy(rb.ptr(), in.ring0.data(), kRingElems * 2);
    d.imm.copy(st.ptr(), in.state0.data(), kStateElems * 4);
    for (uint32_t i = 0; i < paths[m].size(); ++i) {
      const uint32_t r = paths[m][i];
      *c = runtime::Control{};
      c->pos = pos + i;
      c->n_active = 1;
      d.imm.copy(q1.ptr(), in.qkvz.data() + size_t(r) * kQkvzN, size_t(kQkvzN) * 4);
      d.imm.copy(a1.ptr(), in.ab.data() + size_t(r) * kAbStride, size_t(kAbStride) * 4);
      k1.arg_ptr(0, ctrl.ptr());
      k1.arg_ptr(1, q1.ptr());
      k1.arg_ptr(2, a1.ptr());
      k1.arg_ptr(3, in.sb.ptr());
      k1.arg_ptr(4, rb.ptr());
      k1.arg_ptr(5, st.ptr());
      k1.arg_ptr(6, ob.ptr());
      run(d, k1, kHeads, kChunks);
    }
    d.imm.copy(ref_state[m].data(), st.ptr(), kStateElems * 4);
    d.imm.copy(ref_o.data() + m * o_row, ob.ptr(), o_row * 4);
    d.imm.copy(ref_conv[m].data(),
               static_cast<uint16_t*>(rb.ptr()) + size_t((pos + td.depth[m]) % kRing) * kConvRows, kConvRows * 2);
  }

  // the candidate: the tree build over the 16 rows, no rows replayed
  l0::Module mt(d.ctx, kernels::path(vt));
  l0::Kernel kt(mt, "gdn_step");
  kt.group_size(256);
  const auto bind = [&](l0::Kernel& k, bool tree) {
    k.arg_ptr(0, ctrl.ptr());
    k.arg_ptr(1, in.qb.ptr());
    k.arg_ptr(2, in.abb.ptr());
    k.arg_ptr(3, in.sb.ptr());
    k.arg_ptr(4, rb.ptr());
    k.arg_ptr(5, st.ptr());
    k.arg_ptr(6, ob.ptr());
    k.arg_ptr(7, pend.ptr());
    if (tree) k.arg_ptr(8, tx.ptr());
  };
  bind(kt, true);
  d.imm.copy(rb.ptr(), in.ring0.data(), kRingElems * 2);
  d.imm.copy(st.ptr(), in.state0.data(), kStateElems * 4);
  d.imm.fill(ob.ptr(), 0u, ob.size());
  d.imm.fill(pend.ptr(), 0u, pend_b);
  *c = runtime::Control{};
  c->pos = pos;
  c->n_active = M;
  c->tree = td;
  run(d, kt, kHeads, chunks);
  std::vector<float> got_o(M * o_row), dst(kStateElems);
  std::vector<uint16_t> got_ring(kRingElems);
  std::vector<uint8_t> got_pend(pend_b);
  d.imm.copy(got_o.data(), ob.ptr(), got_o.size() * 4);
  d.imm.copy(got_ring.data(), rb.ptr(), kRingElems * 2);
  d.imm.copy(got_pend.data(), pend.ptr(), pend_b);
  d.imm.copy(dst.data(), st.ptr(), kStateElems * 4);
  CHECK(std::memcmp(dst.data(), in.state0.data(), kStateElems * 4) == 0);   // the state waits for the replay
  bool o_ok = true, ring_ok = true;
  for (uint32_t m = 0; m < rows; ++m) {
    o_ok = o_ok && std::memcmp(got_o.data() + m * o_row, ref_o.data() + m * o_row, o_row * 4) == 0;
    ring_ok = ring_ok && std::memcmp(got_ring.data() + size_t((pos + m) % kRing) * kConvRows, ref_conv[m].data(),
                                     kConvRows * 2) == 0;
  }
  // the pending rows by replay: the path's rows (kf, v, the head scalars; parity 1 of layer 0) at rows 0..d
  constexpr size_t kKf = size_t(16) * kDim * 2, kV = size_t(kHeads) * kDim * 2, kSc = size_t(kHeads) * 2 * 4;
  constexpr size_t kVOff = 64 * kKf, kScOff = 64 * (kKf + kV);
  l0::Module mf(d.ctx, kernels::path(kernels::gdn_step_defer_variant(1)));
  l0::Kernel kf(mf, "gdn_step");
  kf.group_size(256);
  bind(kf, false);
  bool pend_ok = true;
  std::vector<uint8_t> par(kernels::kGdnPendLayerBytes);
  const uint8_t* g1 = got_pend.data() + kernels::kGdnPendParityBytes;
  for (uint32_t m = 0; m < rows; ++m) {
    std::fill(par.begin(), par.end(), 0);
    for (uint32_t i = 0; i < paths[m].size(); ++i) {
      const uint32_t r = paths[m][i];
      std::memcpy(par.data() + i * kKf, g1 + r * kKf, kKf);
      std::memcpy(par.data() + kVOff + i * kV, g1 + kVOff + r * kV, kV);
      std::memcpy(par.data() + kScOff + i * kSc, g1 + kScOff + r * kSc, kSc);
    }
    d.imm.copy(static_cast<uint8_t*>(pend.ptr()) + kernels::kGdnPendParityBytes, par.data(), par.size());
    d.imm.copy(st.ptr(), in.state0.data(), kStateElems * 4);
    *c = runtime::Control{};
    c->pos = pos + uint32_t(paths[m].size());
    c->n_active = 0;
    c->gdn_pend = uint32_t(paths[m].size()) | (1u << 8);
    run(d, kf, kHeads, defer_chunks(kHeads));
    d.imm.copy(dst.data(), st.ptr(), kStateElems * 4);
    pend_ok = pend_ok && std::memcmp(dst.data(), ref_state[m].data(), kStateElems * 4) == 0;
  }
  uint32_t depth = 0;
  for (uint32_t m = 0; m < rows; ++m) depth = std::max<uint32_t>(depth, td.depth[m]);
  std::printf("%s: %u nodes (depth %u, %u restores), pos %u: gdn_o %s, conv inputs %s, every path's replayed state %s\n",
              vt.c_str(), rows - 1, depth, restores(td), pos, o_ok ? "bitwise" : "DIFFER", ring_ok ? "bitwise" : "DIFFER",
              pend_ok ? "bitwise" : "DIFFERS");
  CHECK(o_ok && ring_ok && pend_ok);
}

// A chain tree of 15 nodes against the chain build (vchain): both from the same Control (pos 200), ring, state and
// pending rows, a step that leaves 16 rows to parity 1 and one that replays 4 of them - gdn_o, state, ring and both
// parities bitwise after each.
void tree_chain_case(Dev& d, const std::string& vt, const std::string& vchain, uint32_t chunks) {
  constexpr uint32_t M = 16, REP = 4;
  const TreeIn in = [&] { return tree_inputs(d, 901); }();
  const size_t o_n = size_t(M) * kHeads * kDim, pend_b = 2 * kernels::kGdnPendParityBytes;
  struct Arm {
    l0::Mem ctrl, ring, pend, o, state;
  };
  const auto make = [&]() {
    Arm a{l0::Mem(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control)),
          l0::Mem(d.ctx, l0::MemKind::Device, kRingElems * 2), l0::Mem(d.ctx, l0::MemKind::Device, pend_b),
          l0::Mem(d.ctx, l0::MemKind::Device, o_n * 4), l0::Mem(d.ctx, l0::MemKind::Device, kStateElems * 4)};
    *a.ctrl.as<runtime::Control>() = runtime::Control{};
    a.ctrl.as<runtime::Control>()->pos = 200;
    a.ctrl.as<runtime::Control>()->n_active = M;
    d.imm.copy(a.ring.ptr(), in.ring0.data(), kRingElems * 2);
    d.imm.fill(a.pend.ptr(), 0u, pend_b);
    d.imm.fill(a.o.ptr(), 0u, o_n * 4);
    d.imm.copy(a.state.ptr(), in.state0.data(), kStateElems * 4);
    return a;
  };
  l0::Mem tx(d.ctx, l0::MemKind::Device, kernels::gdn_tree_scratch_bytes(kHeads));
  l0::Module mt(d.ctx, kernels::path(vt)), mc(d.ctx, kernels::path(vchain));
  Arm A = make(), B = make();
  A.ctrl.as<runtime::Control>()->tree = tree_desc(chain_parents(15));
  const auto kern = [&](l0::Module& mod, Arm& a, bool tree) {
    l0::Kernel k(mod, "gdn_step");
    k.group_size(256);
    k.arg_ptr(0, a.ctrl.ptr());
    k.arg_ptr(1, in.qb.ptr());
    k.arg_ptr(2, in.abb.ptr());
    k.arg_ptr(3, in.sb.ptr());
    k.arg_ptr(4, a.ring.ptr());
    k.arg_ptr(5, a.state.ptr());
    k.arg_ptr(6, a.o.ptr());
    k.arg_ptr(7, a.pend.ptr());
    if (tree) k.arg_ptr(8, tx.ptr());
    return k;
  };
  const auto same = [&](l0::Mem& a, l0::Mem& b, size_t n) {
    std::vector<uint8_t> x(n), y(n);
    d.imm.copy(x.data(), a.ptr(), n);
    d.imm.copy(y.data(), b.ptr(), n);
    return x == y;
  };
  bool ok = true;
  for (int step = 0; step < 2; ++step) {
    if (step == 1) A.ctrl.as<runtime::Control>()->gdn_pend = B.ctrl.as<runtime::Control>()->gdn_pend = REP | (1u << 8);
    l0::Kernel ka = kern(mt, A, true), kb = kern(mc, B, false);
    run(d, ka, kHeads, chunks);
    run(d, kb, kHeads, chunks);
    ok = ok && same(A.o, B.o, o_n * 4) && same(A.state, B.state, kStateElems * 4) &&
         same(A.ring, B.ring, kRingElems * 2) && same(A.pend, B.pend, pend_b);
  }
  std::printf("%s over a chain of 15 against %s, 16 rows then %u replayed: gdn_o, state, ring and pending rows %s\n",
              vt.c_str(), vchain.c_str(), REP, ok ? "bitwise" : "DIFFER");
  CHECK(ok);
}

// --bench-tree: lists of 30 layers (a state and a pending-row slice a layer, 4 rows replayed every launch, one
// scratch), the chain build and the tree build over the replay's shapes, 3 warm-up replays, 3 rounds of 20
// interleaved, the median round in us a layer.
void tree_bench(Dev& d, const std::string& vt, const std::string& vchain, uint32_t chunks) {
  constexpr uint32_t M = 16, L = 30, NR = 20, ROUNDS = 3;
  const TreeIn in = [&] { return tree_inputs(d, 950); }();
  // shapes: a chain of 15; 15 nodes with 2 restores (DSpine's mean 1.6); 15 at the anchor (14 restores, past the
  // replay's worst 12); 7 nodes with 1 restore (the mean 0.5's next whole), in the 16-row build at 8 rows
  std::vector<uint8_t> mean15 = chain_parents(13);
  mean15.push_back(0);
  mean15.push_back(1);
  const std::vector<uint8_t> star15(15, 0);
  std::vector<uint8_t> mean7 = chain_parents(6);
  mean7.push_back(0);
  struct Arm {
    std::string name;
    bool tree;
    runtime::TreeDesc td;
  };
  std::vector<Arm> arms = {{vchain, false, {}}, {"tree chain 15", true, tree_desc(chain_parents(15))},
                           {"tree 15, 2 restores", true, tree_desc(mean15)},
                           {"tree 15, 14 restores", true, tree_desc(star15)},
                           {"tree 7, 1 restore", true, tree_desc(mean7)}};
  l0::Module mt(d.ctx, kernels::path(vt)), mc(d.ctx, kernels::path(vchain));
  l0::Mem tx(d.ctx, l0::MemKind::Device, kernels::gdn_tree_scratch_bytes(kHeads));
  l0::Mem ring(d.ctx, l0::MemKind::Device, kRingElems * 2), o(d.ctx, l0::MemKind::Device, size_t(M) * kHeads * kDim * 4);
  l0::Mem pend(d.ctx, l0::MemKind::Device, 2 * kernels::kGdnPendParityBytes);
  d.imm.copy(ring.ptr(), in.ring0.data(), kRingElems * 2);
  d.imm.fill(pend.ptr(), 0u, pend.size());
  std::vector<l0::Mem> states;
  for (uint32_t l = 0; l < L; ++l) {
    states.emplace_back(d.ctx, l0::MemKind::Device, kStateElems * 4);
    d.imm.copy(states.back().ptr(), in.state0.data(), kStateElems * 4);
  }
  std::vector<l0::Mem> ctrls;
  std::vector<l0::CmdList> lists;
  std::vector<std::vector<l0::Kernel>> ks(arms.size());
  for (size_t a = 0; a < arms.size(); ++a) {
    ctrls.emplace_back(d.ctx, l0::MemKind::Shared, sizeof(runtime::Control));
    runtime::Control* c = ctrls.back().as<runtime::Control>();
    *c = runtime::Control{};
    c->pos = 200;
    c->n_active = M;
    c->gdn_pend = 4 | (1u << 8);
    if (arms[a].tree) c->tree = arms[a].td;
    lists.push_back(l0::CmdList::regular(d.ctx));
    ks[a].reserve(L);
    for (uint32_t l = 0; l < L; ++l) {
      ks[a].emplace_back(arms[a].tree ? mt : mc, "gdn_step");
      l0::Kernel& k = ks[a].back();
      k.group_size(256);
      k.arg_ptr(0, c);
      k.arg_ptr(1, in.qb.ptr());
      k.arg_ptr(2, in.abb.ptr());
      k.arg_ptr(3, in.sb.ptr());
      k.arg_ptr(4, ring.ptr());
      k.arg_ptr(5, states[l].ptr());
      k.arg_ptr(6, o.ptr());
      k.arg_ptr(7, static_cast<uint8_t*>(pend.ptr()) + size_t(l) * kernels::kGdnPendLayerBytes);
      if (arms[a].tree) k.arg_ptr(8, tx.ptr());
      lists.back().launch(k, kHeads, chunks, 1);
    }
    lists.back().close();
  }
  const auto replay = [&](l0::CmdList& l) {
    const auto t0 = std::chrono::steady_clock::now();
    d.q.execute(l, &d.fence);
    d.fence.wait();
    return std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
  };
  for (int i = 0; i < 3; ++i)
    for (auto& l : lists) replay(l);
  std::vector<std::vector<double>> t(arms.size());
  for (uint32_t round = 0; round < ROUNDS; ++round) {
    std::vector<double> sum(arms.size(), 0.0);
    for (uint32_t i = 0; i < NR; ++i)
      for (size_t a = 0; a < arms.size(); ++a) sum[a] += replay(lists[a]);
    for (size_t a = 0; a < arms.size(); ++a) t[a].push_back(sum[a] / (NR * L) * 1e6);
  }
  for (auto& v : t) std::sort(v.begin(), v.end());
  for (size_t a = 0; a < arms.size(); ++a)
    std::printf("bench-tree %s (4 replayed): %s %.1f us a layer (%+.1f us)\n", vt.c_str(), arms[a].name.c_str(), t[a][1],
                t[a][1] - t[0][1]);
}
}  // namespace

int main(int argc, char** argv) {
  const std::string arg = argc > 1 ? argv[1] : "";
  const bool bench = arg == "--bench-rows", cols = arg == "--bench-cols";
  Dev d;
  if (arg == "--tree" || arg == "--bench-tree") {   // a draft tree in the 16-row list, one card's two column forms
    for (const auto& [vt, vc, ch] : {std::tuple{std::string("gdn_step_defer_M16_TREE"), std::string("gdn_step_defer_M16"),
                                                defer_chunks(kHeads)},
                                     std::tuple{std::string("gdn_step_defer_M16_C64_TREE"),
                                                std::string("gdn_step_defer_M16_C64"), kC64Chunks}}) {
      if (arg == "--bench-tree") {
        tree_bench(d, vt, vc, ch);
        continue;
      }
      tree_chain_case(d, vt, vc, ch);
      std::mt19937 rng(77);
      for (uint32_t nodes : {7u, 15u, 15u, 15u}) {
        std::vector<uint8_t> parent(nodes);
        for (uint32_t r = 1; r <= nodes; ++r) parent[r - 1] = uint8_t(std::uniform_int_distribution<uint32_t>(0, r - 1)(rng));
        tree_case(d, vt, ch, parent, nodes == 7 ? 200u : 1u + rng() % 300, 500 + nodes + rng() % 100);
      }
      tree_case(d, vt, ch, std::vector<uint8_t>(15, 0), 1, 611);   // every node the anchor's: 14 restores, pos 1
    }
    if (arg == "--tree") std::puts("gdn_step_slots_test --tree OK");
    return 0;
  }
  if (!cols && !bench) {
    rows_tree_case(d, "gdn_step_rows_defer_M8", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960);
    rows_tree_case(d, "gdn_step_rows_defer_M8_GK8V24", 8, 24, 18874368, 7864320, 51511296, 25755648, 20480);
    rows_tree_case(d, "gdn_step_rows_defer_M8_W32", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960);
    rows_tree_case(d, "gdn_step_rows_defer_M8_W32_GK8V24", 8, 24, 18874368, 7864320, 51511296, 25755648, 20480);
    if (arg == "--rows-tree") {
      std::puts("gdn_step_slots_test --rows-tree OK");
      return 0;
    }
  }
  // the row lists' builds (one card's 16 / 48 heads, a tp card's 8 / 24): BR_GDN_QWEN / BR_GDN_TP's strides, PEND_SEQ
  // and PEND_PAR (src/kernels/CMakeLists.txt); one card's against their 64-column twins too (--bench-cols times those,
  // with the verify lists' build at 4, 8 and 16 rows)
  if (!cols) {
    rows_case(d, "gdn_step_rows_defer_M8", "_BAND", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960, bench);
    rows_case(d, "gdn_step_rows_defer_M8_GK8V24", "_BAND", 8, 24, 18874368, 7864320, 51511296, 25755648, 20480, bench);
    rows_case(d, "gdn_step_rows_defer_M8_W32", "_BAND", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960, bench);
    rows_case(d, "gdn_step_rows_defer_M8_W32_GK8V24", "_BAND", 8, 24, 18874368, 7864320, 51511296, 25755648, 20480,
              bench);
  }
  if (bench) return 0;
  rows_case(d, "gdn_step_rows_defer_M8", "_C64", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960, cols);
  rows_case(d, "gdn_step_rows_defer_M8_W32", "_C64", 16, 48, 37748736, 15728640, 103022592, 51511296, 40960, cols);
  for (uint32_t M : {4u, 8u, 16u}) defer_cols_case(d, M, cols);
  if (cols) return 0;
  // Qwen3.8 on one card and a tp card, then a layer of Flash-Next's and Qwen4-35B-A3B's lists on both
  for (const auto& [kh, vh, layers] : {std::tuple{16u, 48u, 48u}, {8u, 24u, 48u}, {16u, 48u, 1u}, {8u, 24u, 1u},
                                       {16u, 32u, 1u}, {8u, 16u, 1u}})
    defer_halves_case(d, kh, vh, layers);
  l0::Mem spec(d.ctx, l0::MemKind::Device, size_t(kMaxSlots - 1) * kSlotStride * 4);
  uint32_t seed = 100;
  for (uint32_t M = 1; M <= 4; ++M)
    for (uint32_t live : {0u, 3u}) run_case(d, spec, M, 4, live, 14, seed += 10);
  for (uint32_t M = 1; M <= 8; ++M)
    for (uint32_t live : {0u, 5u}) run_case(d, spec, M, 8, live, 14, seed += 10);
  std::puts("gdn_step_slots_test OK");
  return 0;
}
