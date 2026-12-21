// Qwen4ExpTpEngine::prefill and its accessors - compiled into b70_qwen4exp_prefill (the one-card
// engine's arrangement: qwen4exp_prefill_engine.cc), so a decode-only target links what it always linked.
//
// Each pair of chunks (the prompt's last may be one): the host (both cards' prefill
// lists idle) resets the pair's crossing events, writes each chunk's ids and Control (the card's, at pos / C) on each
// card, appends both cards' walks a unit at a time (prefill_pair_tp: Qwen3.8's wavefront - a chunk's crossing after
// unit u on the card's copy-engine list beside the other chunk's unit u; each wait appended after the signal it waits
// for), and waits on both with a bound. A pair's events and fold slots are free once both lists are idle. Without a
// copy-only queue group the crossings go on the compute lists (correct, no overlap). A card that does not finish in time:
// every event is host-signalled so both lists drain on whatever they hold, the engine throws naming the card, the chunk
// and each card's crossings sent, and stays failed until reset(). After the last chunk both cards run prefill_head_tp
// on its last row and the host merges the heads (the larger value, ties to card 0) as a decode step does.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <format>
#include <fstream>
#include <functional>
#include <map>
#include <print>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/error.h"
#include "l0/sync_event.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill_chunks.h"
#include "runtime/qwen4exp/qwen4exp_prefill.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"
#include "runtime/qwen4exp/qwen4exp_tp_card.h"
#include "runtime/qwen4exp/qwen4exp_tp_engine.h"

namespace runtime::qwen4exp {

struct Q4TpPrefillState {
  struct Dev {
    Dev(l0::Context& c, const model::Qwen4ExpDesc& card, const model::Qwen4ExpDesc& one, uint32_t max_len, uint32_t rows)
        : cx(c),
          kc(c),
          s(c, card, max_len, rows),
          fold(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).fold, 4096),
          yf(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).yf, 4096),
          H1(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).H1),
          inj1(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).inj1),
          lists1(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).lists1),
          packed(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).packed),
          x1(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).x1),
          route_rows(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).route_rows),
          ple_ring(c, l0::MemKind::Device, tp_pf_dev_sizes(one, rows, false).ple_ring),
          ctl(c, l0::MemKind::Host, kTpPfChunks * sizeof(Control)),
          rctl(c, l0::MemKind::Host, kTpPfChunks * sizeof(Control)),
          pctl(c, l0::MemKind::Host, kTpPfChunks * sizeof(Control)) {
      std::memset(ctl.ptr(), 0, ctl.size());
      std::memset(rctl.ptr(), 0, rctl.size());
      std::memset(pctl.ptr(), 0, pctl.size());
      if (const size_t n = tp_pf_dev_sizes(one, rows, false).rot_box) {   // zeroed once: every take zeroes its word
        rot_box = std::make_unique<l0::Mem>(c, l0::MemKind::Device, n, 4096);
        l0::Mem zero(c, l0::MemKind::Host, n);
        std::memset(zero.ptr(), 0, n);
        cx.copy(rot_box->ptr(), zero.ptr(), n);
        cx.wait();
      }
      if (const std::vector<l0::CopyEngine> ce = c.copy_engines(); !ce.empty()) {
        ze_command_queue_desc_t qd{};
        qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
        qd.ordinal = ce[0].ordinal;
        qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
        qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
        qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
        ZE_CHECK(zeCommandListCreateImmediate(c.handle(), c.device(), &qd, &bcs));
      }
    }
    ~Dev() {
      if (bcs) {
        zeCommandListHostSynchronize(bcs, UINT64_MAX);
        zeCommandListDestroy(bcs);
      }
    }
    // chunk h's slot k: fp32 [2 slices][rows][hidden]
    // chunk h's slot k at walk rows `rows`: fp32 [2 slices][rows][hidden]
    size_t slot_off(uint32_t h, uint32_t k, uint32_t rows) const { return (size_t(h) * 2 + k) * 2 * rows * hidden; }
    // with a vision tower (Qwen4ExpDesc::mrope), a request's images (qwen4exp_media.h), a chunk each outside the
    // device plan: the rotary positions written in host memory and copied before the walk to the device copy its preps
    // read (12 B a row: in the plan's reserve), the staged rows (lazy) and what the walk reads
    [[=gs::Outside("host memory: a chunk's rotary positions")]] std::unique_ptr<l0::Mem> pos3[kTpPfChunks];
    [[=gs::Outside("a chunk's rotary positions' device copy: 12 B a row, in the plan's reserve")]]
    std::unique_ptr<l0::Mem> pos3_dev[kTpPfChunks];
    [[=gs::Outside("host memory: a chunk's staged image rows")]] std::unique_ptr<l0::Mem> rows_stage[kTpPfChunks];
    Q4PfMedia media[kTpPfChunks];
    MediaRuns media_runs[kTpPfChunks];
    const Q4PfMedia* media_at(uint32_t h) const { return pos3[h] ? &media[h] : nullptr; }
    Control* ctl_at(uint32_t h) { return ctl.as<Control>() + h; }
    Control* rctl_at(uint32_t h) { return rctl.as<Control>() + h; }
    Control* pctl_at(uint32_t h) { return pctl.as<Control>() + h; }
    uint32_t* ids_at(uint32_t h) { return s.ids.as<uint32_t>() + size_t(h) * s.rows; }   // s.ids holds kTpPfChunks
    prefill::Context cx;
    prefill::KernelCache kc;
    Qwen4ExpPrefillScratch s;
    l0::Mem fold;       // fp32 [chunk][2 slots][2 slices][rows][hidden]
    l0::Mem yf;         // bf16 [tmax x 32][hidden]
    l0::Mem H1, inj1;   // chunk h > 0's residual rows and inject weights at h - 1 (the first's are s.H / s.inj)
    l0::Mem lists1;     // their selection rows of one QSA layer (the indexer split by rows; the first's: s.lists)
    l0::Mem packed;     // each chunk's selection rows as their blocks, crossing to the peer (Q4TpPrefill::packed)
    l0::Mem x1;         // their x rows (the first's: s.x)
    l0::Mem route_rows;   // each chunk's route rows from the peer (Q4TpPrefill::routes)
    l0::Mem ple_ring;     // each chunk's PLE conv ring from card 1 (Q4TpPrefill::ple_ring)
    l0::Mem ctl;        // host: each chunk's Control
    l0::Mem rctl;       // host: each chunk's row Control (the row split: this card's first row and rows)
    l0::Mem pctl;       // host: each chunk's PLE Control (the gated residuals' row split: this card's PLE rows)
    size_t hidden = 0;
    // each chunk's crossing state at the three walk widths: [0] kPfC rows, [1] kPfCWide (at most the scratch's), [2]
    // the scratch's (the same when equal)
    std::array<std::array<Q4TpPrefill, kTpPfChunks>, 3> tp;
    ze_command_list_handle_t bcs = nullptr;   // the copy engine's list (null: crossings on the compute list)
    // the MTP head's card: the head pass's R rows, its Control for the chunk (host), its own rows at one
    // card's widths (Qwen4ExpMtpPrefill::partials / q16)
    std::unique_ptr<l0::Mem> mtp_R, hctl, mtp_part, mtp_q16;
    std::unique_ptr<l0::Mem> rot_box;   // each chunk's SwiGLU rotation mailbox (int3 layers only)
    std::unique_ptr<Q4PfRingState> ring;   // the host-memory experts read ahead (null: no expert table)
    std::unique_ptr<Q4LendState> lend;     // the scratch lent to the tier between prefills (with the ring)
    std::unique_ptr<prefill::Int8State> i8;   // desc.pf_int8: the int8 walk's state at the card's shapes
  };
  static_assert(gs::buffers_problem<l0::Mem, Dev, TpPfDevSizes, TpPfHostSizes>().empty(),
                gs::buffers_problem<l0::Mem, Dev, TpPfDevSizes, TpPfHostSizes>());
  // [chunk][sent card 0 | sent card 1 | ready card 0 | ready card 1 | the same four of the row split's lists | x
  // ready, x sent, residual rows ready, residual rows sent, route rows ready, route rows sent, PLE ring ready, PLE ring
  // sent (the gated residuals split by rows), card 0 | card 1 each] [unit]
  static constexpr uint32_t kEvRows = 24;
  Q4TpPrefillState(l0::Context& d0, l0::Context& d1, uint32_t units)
      : ev(d0, {&d0, &d1}, kTpPfChunks * kEvRows * units), units(units) {}
  ~Q4TpPrefillState() {   // never free a scratch under a running list
    release();
    for (auto& d : dev)
      if (d) d->cx.wait_for(timeout_ns);
  }
  void release() {
    for (uint32_t i = 0; i < ev.size(); ++i) {
      try {
        ev.host_signal(i);
      } catch (...) {
      }
    }
  }
  void reset_events() {
    for (uint32_t i = 0; i < ev.size(); ++i) ev.host_reset(i);
    for (auto& d : dev)
      if (d && d->ring) d->ring->reset();
  }
  // A timed-out crossing can still have copies using its events on either card.
  bool pending = false;
  bool settle() {
    release();
    bool ok = true;
    pending = true;
    for (auto& d : dev) {
      ok = d->cx.wait_for(timeout_ns) && ok;
      if (d->bcs) ok = zeCommandListHostSynchronize(d->bcs, timeout_ns) == ZE_RESULT_SUCCESS && ok;
      if (d->ring) ok = zeCommandListHostSynchronize(d->ring->list, timeout_ns) == ZE_RESULT_SUCCESS && ok;
    }
    if (ok) {
      reset_events();
      pending = false;
    }
    return ok;
  }
  l0::SyncEventPool ev;
  uint32_t units;
  uint64_t timeout_ns = 0;
  std::unique_ptr<Dev> dev[2];   // declared after the events: the lists go before the events they name
  // with a block hook (host, lazy): the state at a snapshot point, save_state's image; a set has up to three points
  // (the tail's chunk start, the last block end, the grid point) and its hooks run beside the next set, which writes
  // the next three
  std::unique_ptr<l0::Mem> shadow[2 * kTpPfChunks];
  // prefill_runs' Controls a card (host, lazy): a part's and its head's a part
  [[=gs::Outside("host memory: the passes' parts' Controls")]] std::unique_ptr<l0::Mem> run_ctl[2];
};
// the state's own allocation, host memory outside the plan, written at a snapshot point before its hook reads it
struct TpPfStateSizes {
  [[=gs::scratch]] size_t shadow = 0;
};
static_assert(gs::buffers_problem<l0::Mem, Q4TpPrefillState, TpPfStateSizes>().empty(),
              gs::buffers_problem<l0::Mem, Q4TpPrefillState, TpPfStateSizes>());

namespace {
void destroy_tp_prefill(Q4TpPrefillState* p) { delete p; }
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::prefill: " + what);
}
}  // namespace

bool Qwen4ExpTpEngine::layer_sliced() const { return layer_slice_ > 0 && layer_slice_ < model_.desc.layers; }

void Qwen4ExpTpEngine::prepare_prefill() {
  if (pf_) return;
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t rows = model_.pf_rows;   // the planner's chunk rows (kPfC or kPfCWide)
  const bool ple16 = model_.ple.scale == loader::Q4PleScale::Bf16;
  std::vector<std::string> pv = kernels::qwen4exp::tp_prefill_variants(d, ple16, kPfC);   // a wider scratch walks
  for (const uint32_t w : {std::min(rows, kPfCWide), rows})                                // each width up to its own
    for (const std::string& v : kernels::qwen4exp::tp_prefill_variants(d, ple16, w)) pv.push_back(v);
  for (const std::string& v : kernels::qwen4exp::kv8_variants(pv, d.kv8))
    require(std::ifstream(kernels::path(v)).good(),
            v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON and B70_TP=ON");
  if (d.pf_int8)   // the int8 walk at the card's shapes
    for (const std::string& v : kernels::qwen4exp::pf_int8_variants(q().cards[0]->desc, kernels::qwen4exp::shapes(d)))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
  if (pooled(d))   // several requests: the walk's KV binaries are the paged twins
    for (const std::string& v : kernels::qwen4exp::pool_variants(d.kv8, true, mtp(), false, kernels::qwen4exp::shapes(d)))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
  auto* ps = new Q4TpPrefillState(q().cards[0]->ctx, q().cards[1]->ctx, 2 * d.layers);
  pf_ = std::unique_ptr<Q4TpPrefillState, void (*)(Q4TpPrefillState*)>(ps, &destroy_tp_prefill);
  ps->timeout_ns = uint64_t(opt_.timeout_ms) * 1000000ull;
  for (uint32_t r = 0; r < 2; ++r) {
    ps->dev[r] = std::make_unique<Q4TpPrefillState::Dev>(q().cards[r]->ctx, q().cards[r]->desc, d, max_len_, rows);
    ps->dev[r]->hidden = d.hidden;
    if (kernels::qwen4exp::shapes(d).mrope)   // every chunk's rotary positions, the index for a text request
      for (uint32_t h = 0; h < kTpPfChunks; ++h) {
        const size_t bytes = size_t(rows + 4 * (seqs() + 1)) * 3 * 4;   // a pass's runs start up to 3 early
        ps->dev[r]->pos3[h] = std::make_unique<l0::Mem>(q().cards[r]->ctx, l0::MemKind::Host, bytes);
        ps->dev[r]->pos3_dev[h] = std::make_unique<l0::Mem>(q().cards[r]->ctx, l0::MemKind::Device, bytes);
      }
    ps->dev[r]->cx.set_phase_waits(false);   // a wavefront: a phase wait would wait on the other card's unappended units
    ps->dev[r]->ring = make_pf_ring(q().cards[r]->ctx, model_.parts[r], q().cards[r]->desc);
    prepare_hc_slabs(q().cards[r]->ctx, ps->dev[r]->cx, ps->dev[r]->kc, model_.desc, model_.parts[r],
                     model_.hc_slab_bytes[r]);
    ps->dev[r]->kc.silu_table(ps->dev[r]->cx);   // the expert gate||up's SiLU table, written once outside any chunk
    if (d.pf_int8) {
      Q4TpPrefillState::Dev& D = *ps->dev[r];
      D.i8 = prepare_pf_int8(q().cards[r]->ctx, D.cx, D.kc, model_.parts[r], q().cards[r]->desc, rows);
      D.s.i8 = D.i8.get();
      require(D.i8->bytes() <= pf_int8_bytes(q().cards[r]->desc, rows), "card " + std::to_string(r) +
              "'s int8 walk state is more than the plan's (pf_int8_bytes)");
    }
    prepare_mixer_slabs(q().cards[r]->ctx, ps->dev[r]->cx, ps->dev[r]->kc, model_.parts[r], model_.mixer_slab_bytes[r],
                        ps->dev[r]->i8.get());
    require(ps->dev[r]->s.bytes() + gs::buffer_bytes<l0::Mem, TpPfDevSizes>(*ps->dev[r]) ==
                prefill_sizes(q().cards[r]->desc, max_len_, rows).total() + tp_prefill_bytes(d, rows),
            "card " + std::to_string(r) + "'s prefill allocation is not the plan's (prefill_sizes + tp_prefill_bytes)");
  }
  if (q().mtp) {   // the head's pass on card 1
    const kernels::qwen4exp::Q4Shapes& sh = kernels::qwen4exp::shapes(d);
    std::vector<std::string> mv = kernels::qwen4exp::mtp_prefill_variants(kPfC, sh);   // every walk width
    for (const uint32_t w : {std::min(rows, kPfCWide), rows})
      for (const std::string& v : kernels::qwen4exp::mtp_prefill_variants(w, sh)) mv.push_back(v);
    for (const std::string& v : kernels::qwen4exp::kv8_variants(mv, d.kv8))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + "): build with B70_MTP=ON");
    Q4TpPrefillState::Dev& D = *ps->dev[1];
    l0::Context& c1 = q().cards[1]->ctx;
    const TpPfDevSizes t = tp_pf_dev_sizes(d, rows, true);
    D.mtp_R = std::make_unique<l0::Mem>(c1, l0::MemKind::Device, t.mtp_R);
    D.hctl = std::make_unique<l0::Mem>(c1, l0::MemKind::Host, kTpPfChunks * sizeof(Control));
    D.mtp_part = std::make_unique<l0::Mem>(c1, l0::MemKind::Device, t.mtp_part);
    D.mtp_q16 = std::make_unique<l0::Mem>(c1, l0::MemKind::Device, t.mtp_q16);
  }
  const bool overlap = ps->dev[0]->bcs && ps->dev[1]->bcs;   // both cards' copy engines, or neither crosses there
  for (uint32_t r = 0; r < 2; ++r) {
    Q4TpPrefillState::Dev& D = *ps->dev[r];
    Q4TpPrefillState::Dev& P = *ps->dev[1 - r];
    for (uint32_t i = 0; i < 3 * kTpPfChunks; ++i) {   // chunk h at walk width w
      const uint32_t w = i / kTpPfChunks, h = i % kTpPfChunks;
      // the walk's rows: every per-chunk offset below at that pitch
      const uint32_t wr = w == 0 ? kPfC : w == 1 ? std::min(rows, kPfCWide) : rows;
      Q4TpPrefill& t = D.tp[w][h];
      t.rank = r;
      t.rows = wr;
      t.card = &q().cards[r]->desc;
      t.embed = q().cards[r]->binding.embed;
      if (model_.desc.has_ple()) t.ple_ptrs = r == 1 ? model_.ple_ptrs1->ptr() : model_.ple.ptrs->ptr();
      for (uint32_t k = 0; k < 2; ++k) {
        t.fold[k] = D.fold.as<float>() + D.slot_off(h, k, wr);
        t.peer_fold[k] = P.fold.as<float>() + P.slot_off(h, k, wr);
      }
      t.yf = D.yf.as<uint16_t>();
      if (D.rot_box) {
        const size_t box = D.rot_box->size() / kTpPfChunks / 4;   // a chunk's words
        t.rot_box = D.rot_box->as<uint32_t>() + h * box;
        t.peer_rot_box = P.rot_box->as<uint32_t>() + h * box;
        t.state = static_cast<uint32_t*>(q().cards[r]->state.ptr());
        t.spin_limit = opt_.spin_limit;
      }
      t.ev = &ps->ev;
      t.units = ps->units;
      t.ev_off = h * Q4TpPrefillState::kEvRows * ps->units;
      const auto own = [&](const l0::Mem& m, size_t n) -> void* {   // chunk h's own n bytes of m (h > 0)
        return h ? static_cast<uint8_t*>(m.ptr()) + (h - 1) * n : nullptr;
      };
      const size_t lrows = size_t(wr) * kListRow * 4;
      t.H = own(D.H1, size_t(wr) * d.hc_n() * 2);
      t.inj = own(D.inj1, size_t(wr) * d.hc * 4);
      t.bcs = overlap ? D.bcs : nullptr;
      t.rctl = D.rctl_at(h);
      t.lists = own(D.lists1, lrows);
      t.peer_lists = h ? own(P.lists1, lrows) : P.s.lists.ptr();
      t.packed = static_cast<uint8_t*>(D.packed.ptr()) + size_t(h) * tp_packed_rows(wr) * kListPacked * 4;
      const size_t xrows = pf_x_rows(d, wr).bytes;
      t.x = h ? own(D.x1, xrows) : D.s.x.ptr();
      t.peer_x = h ? own(P.x1, xrows) : P.s.x.ptr();
      t.peer_H = h ? own(P.H1, size_t(wr) * d.hc_n() * 2) : P.s.H.ptr();
      t.routes = static_cast<uint8_t*>(D.route_rows.ptr()) + size_t(h) * wr * kRouteWords * 4;
      t.peer_routes = static_cast<uint8_t*>(P.route_rows.ptr()) + size_t(h) * wr * kRouteWords * 4;
      t.pctl = D.pctl_at(h);
      t.ple_ring = static_cast<uint8_t*>(D.ple_ring.ptr()) + size_t(h) * kPleRing * d.hc_n() * 2;
      t.peer_ple_ring = static_cast<uint8_t*>(P.ple_ring.ptr()) + size_t(h) * kPleRing * d.hc_n() * 2;
    }
  }
  for (uint32_t r = 0; r < 2; ++r) {   // the lent experts: the scratch, the pair's own rows and the ring's buffers
    Q4TpPrefillState::Dev& D = *ps->dev[r];
    if (!D.ring) continue;
    // a scratch wider than kPfC rows: first the far tails - each buffer past what a kPfCWide-row walk writes (a
    // scratch wider than that) - then the tails, each buffer past what a kPfC-row walk writes up to the far tail (the
    // prompt-only rows' too: the residual and selection rows, the indexer's scores and queries, the router's and
    // a||b's sums, none read after the call) - then the rest as at kPfC (lend_tail_regions)
    const auto walk_bytes = [&](uint32_t w) -> std::vector<std::pair<const l0::Mem*, size_t>> {
      const PrefillSizes n = prefill_sizes(q().cards[r]->desc, max_len_, w);
      const TpPfDevSizes t = tp_pf_dev_sizes(d, w, false);
      return {{&D.s.xg, n.xg},     {&D.s.h, n.h},         {&D.s.partials, n.partials}, {&D.s.slab, n.slab},
              {&D.s.gdn, n.gdn},   {&D.s.o, n.o},         {&D.s.q16, n.q16},           {&D.s.attn_out, n.attn_out},
              {&D.s.idx_f32, n.idx_f32}, {&D.s.xn, n.xn}, {&D.s.x, n.x},               {&D.s.down_f32, n.down_f32},
              {&D.s.y, n.y},       {&D.fold, t.fold},     {&D.yf, t.yf},               {&D.H1, t.H1},
              {&D.lists1, t.lists1}, {&D.packed, t.packed}, {&D.x1, t.x1}, {&D.route_rows, t.route_rows},
              {&D.ple_ring, t.ple_ring}, {&D.s.H, n.H}, {&D.s.idx_q, n.idx_q},
              {&D.s.scores, n.scores}, {&D.s.lists, n.lists}, {&D.s.ab, n.ab},         {&D.s.logits, n.logits}};
    };
    const std::vector<std::pair<const l0::Mem*, size_t>> narrow = walk_bytes(kPfC), mid = walk_bytes(std::min(rows, kPfCWide));
    std::vector<Q4WalkBytes> bufs;
    for (size_t i = 0; i < narrow.size(); ++i) bufs.push_back({narrow[i].first, narrow[i].second, mid[i].second});
    std::vector<Q4LendState::Region> base = lend_regions(D.s, D.ring.get());
    for (const l0::Mem* m : {&D.fold, &D.yf, &D.x1}) base.push_back({m->ptr(), m->size()});
    const model::Qwen4ExpDesc& cd = q().cards[r]->desc;
    const PrefillSizes n256 = prefill_sizes(cd, max_len_, kPfCShort);
    const size_t rt256 = size_t(pf_tiles(cd, kPfCShort)) * kPfTm;
    const size_t part_i8 = size_t(kPfCShort) * (cd.hidden + cd.hidden / 64 * 4) +
                           rt256 * (cd.moe_inter + cd.moe_inter / 64 * 4) +
                           size_t(kPfCShort) * (cd.hidden + cd.hidden / 64 * 4);
    const std::vector<std::pair<const l0::Mem*, size_t>> short_bufs = {
        {&D.s.partials, std::max(n256.partials, part_i8)},
        {&D.s.xn, n256.xn},
        {&D.s.h, n256.h},
        {&D.s.q16, n256.q16},
        {&D.s.attn_out, n256.attn_out},
        {&D.s.idx_f32, n256.idx_f32},
        {&D.s.down_f32, n256.down_f32},
        {&D.s.y, std::max(n256.y, size_t(kPfCShort) * cd.ple_e() * 2)},
        {&D.s.gdn, n256.gdn},
        {&D.s.xg, std::max({n256.xg, size_t(kPfCShort) * cd.hc_n() * 4, rt256 * (cd.moe_inter + cd.moe_inter / 64 * 4)})},
        {&D.s.o, n256.o},
        {&D.s.x, n256.x},
    };
    const std::vector<Q4LendState::Region> rg =
        lend_short_tail_regions(short_bufs, lend_tail_regions(bufs, std::move(base)));
    // the card's KV pool segments while the expert cache holds them (Qwen4ExpPool's `elastic`)
    std::vector<std::vector<std::pair<void*, size_t>>> segs;
    const ElasticKv* e = pools_.empty() ? nullptr : pools_[r]->elastic.get();
    for (uint32_t j = 0; e && j < e->segments(); ++j) segs.push_back(e->segment_runs(j));
    D.lend = std::make_unique<Q4LendState>(q().cards[r]->ctx, model_.parts[r], q().cards[r]->desc, r ? model_.tier1 : model_.tier,
                                           rg, D.ring->list, segs, e ? e->borrowed() : 0);
    D.ring->plan_levels(D.lend->at);   // the read ahead copies only what the prompt's level leaves on the host
    if (e && e->segments() > 0)
      std::fprintf(stderr, "experts: card %u's KV pool segments (%u, %.3f GB) hold %u more experts' halves until the "
                   "pool borrows them\n", r, e->segments(), double(e->segments()) * e->segment_bytes() / 1e9,
                   D.lend->segment_experts());
    if (D.lend->experts() > 0) {
      const ExpertTier& t = r ? model_.tier1 : model_.tier;
      size_t res = 0;
      for (uint32_t l = 0; l < d.layers; ++l) res += t.n_vram(l);
      const double all = double(d.layers) * d.experts;
      std::fprintf(stderr, "experts: card %u lends its idle prefill scratch to %u more experts' halves between prefills "
                   "(resident f %.3f -> %.3f while decoding; %u of them stay through a prompt under %u ids, %u through "
                   "one of up to %u, %u through one under %u)\n", r, D.lend->experts(), res / all,
                   (res + D.lend->experts()) / all, D.lend->kept_experts(), kPfRingMinRows, D.lend->tail_experts(),
                   kTpPfChunks * kPfC, D.lend->far_experts(), kPfLongFrom);
    }
    // lent from the load on: a first prompt (and a decode before it) holds what every later one does
    D.lend->fill_now();
    if (pooled(d)) {   // several requests: each one's own buffers lent too while it is idle (all of them at the load)
      uint32_t more = 0;
      for (const std::unique_ptr<Seq>& sq : seqs_) {
        std::vector<Q4LendState::Region> rg;
        for (const auto& [ptr, bytes] : sq->cards[r]->buffers.lend_regions())
          rg.push_back(Q4LendState::Region{ptr, bytes});
        sq->lend_group.resize(2, kNoGroup);
        sq->lend_group[r] = D.lend->add_request(rg);
        if (sq.get() == &q()) continue;   // the selected request: its prompt runs next (prefill prepares the scratch)
        D.lend->lend_request(sq->lend_group[r]);
        sq->lent = true;
        more += D.lend->request_experts(sq->lend_group[r]);
      }
      std::fprintf(stderr, "experts: card %u lends each idle request's own buffers to %u more experts' halves in all "
                   "(%u requests; a request takes its own back at its first call)\n", r, more, uint32_t(seqs_.size()));
    }
    for (const std::unique_ptr<Seq>& sq : seqs_)   // every request's CPU copy of the rows
      if (sq->cpu) sq->cpu->set_rows(r, D.lend->rows());
  }
  pf_lend_ = [this, ps](bool wait) {
    if (in_prefill_yield_) return;
    for (uint32_t r = 0; r < 2; ++r)
      if (Q4LendState* L = ps->dev[r]->lend.get()) {
        if (wait ? L->finish() : L->lend()) {
          replan_levels(*L, *ps->dev[r]->ring);   // a segment's experts landed: the read ahead no longer copies them
          for (const std::unique_ptr<Seq>& sq : seqs_)   // every request's CPU copy of the rows
            if (sq->cpu) sq->cpu->set_rows(r, L->rows());
        }
      }
  };
  if (ps->dev[0]->lend && (ps->dev[0]->lend->dynamic_on() || ps->dev[0]->lend->decode_promote_on())) {
    pf_decode_route_ = [this, ps](uint32_t r, l0::CmdList& imm, const Qwen4ExpBuffers& bufs, uint32_t rows,
                                  uint32_t cut_rows) {
      Q4LendState* const L = ps->dev[r]->lend.get();
      if (!L || model_.desc.dense() || !L->sample_decode_step(rows)) return;
      const model::Qwen4ExpDesc& d = model_.desc;
      uint32_t live_rows = 0;
      for (uint32_t row = 0; row < rows; ++row)
        if (row >= 32 || (cut_rows & (1u << row)) == 0) ++live_rows;
      if (live_rows == 0) return;
      thread_local std::vector<uint32_t> buf;
      thread_local std::vector<uint32_t> counts;
      const size_t total_words = bufs.routes.size() / 4;
      buf.resize(total_words);
      counts.assign(size_t(d.layers) * d.experts, 0);
      imm.copy(buf.data(), bufs.routes.ptr(), total_words * 4);
      for (uint32_t l = 0; l < d.layers; ++l) {
        const size_t loff = bufs.route_off(l) / 4;
        uint32_t* lc = counts.data() + size_t(l) * d.experts;
        for (uint32_t row = 0; row < rows; ++row) {
          if (row < 32 && (cut_rows & (1u << row)) != 0) continue;
          const uint32_t* rw = buf.data() + loff + size_t(row) * kRouteWords + kernels::qwen4exp::route::kIds;
          for (uint32_t k = 0; k < d.top_k; ++k)
            if (rw[k] < d.experts) ++lc[rw[k]];
        }
      }
      L->observe_decode(counts, live_rows);
    };
  }
  pf_unlend_ = [this, ps] {   // as the load left them: every lent expert's row back, then the fill the load ran
    for (uint32_t r = 0; r < 2; ++r)
      if (Q4LendState* L = ps->dev[r]->lend.get()) {
        L->reset_to_load();
        if (ps->dev[r]->ring) replan_levels(*L, *ps->dev[r]->ring);
        L->reclaim(true, kPfCMax);
        L->fill_now();
        for (const std::unique_ptr<Seq>& sq : seqs_)   // every request's CPU copy of the rows
          if (sq->cpu) sq->cpu->set_rows(r, L->rows());
      }
  };
  pf_settle_ = [ps] { return ps->settle(); };
}

void Qwen4ExpTpEngine::claim() {
  if (!q().lent) return;
  const std::lock_guard running(run_mu_);
  for (uint32_t r = 0; r < 2; ++r) {
    if (q().lend_group[r] == kNoGroup) continue;
    Q4LendState& L = *pf_->dev[r]->lend;
    L.reclaim_request(q().lend_group[r]);
    Card& c = *q().cards[r];
    for (const auto& [ptr, bytes] : c.buffers.lend_regions()) c.imm.fill(ptr, 0, bytes);
    for (const std::unique_ptr<Seq>& sq : seqs_)   // every request's CPU copy of the rows
      if (sq->cpu) sq->cpu->set_rows(r, L.rows());
  }
  q().lent = false;
}

void Qwen4ExpTpEngine::lend_idle() {
  if (q().lent || q().lend_group.empty()) return;
  const std::lock_guard running(run_mu_);
  for (uint32_t r = 0; r < 2; ++r) {
    if (q().lend_group[r] == kNoGroup) continue;
    Q4LendState& L = *pf_->dev[r]->lend;
    L.lend_request(q().lend_group[r]);
    for (const std::unique_ptr<Seq>& sq : seqs_)
      if (sq->cpu) sq->cpu->set_rows(r, L.rows());
  }
  q().lent = true;
}

void Qwen4ExpTpEngine::quiesce(const char* what) {
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpTpEngine::") + what +
                             ": a prefill list is still running after " + std::to_string(opt_.timeout_ms) + " ms");
  const auto wait = [&](const std::unique_ptr<Card>& c) {
    if (!c || !c->pending) return;
    if (!c->fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
      throw std::runtime_error(std::string("runtime::qwen4exp::Qwen4ExpTpEngine::") + what +
                               ": a step is still running after " + std::to_string(opt_.timeout_ms) + " ms");
    c->pending = false;
  };
  for (const std::unique_ptr<Seq>& sq : seqs_)
    for (const auto& c : sq->cards) wait(c);
  for (const RowGroup* g : {&groups_[0], &groups_[1], &all_})
    for (const auto& c : g->cards) wait(c);
}

bool Qwen4ExpTpEngine::borrow_pages() {
  if (pools_.empty() || !pools_[0]->elastic) return false;
  const std::lock_guard running(run_mu_);
  const ElasticKv& e = *pools_[0]->elastic;
  if (e.borrowed() == e.segments()) return false;
  quiesce("borrow_pages");
  for (uint32_t r = 0; r < 2; ++r) {
    if (pf_)
      if (Q4LendState* L = pf_->dev[r]->lend.get()) {   // the segment's experts back to their mirrors
        L->unlend_segment(pools_[r]->elastic->next());
        replan_levels(*L, *pf_->dev[r]->ring);
        for (const std::unique_ptr<Seq>& sq : seqs_)   // every request's CPU copy of the rows
          if (sq->cpu) sq->cpu->set_rows(r, L->rows());
      }
    pools_[r]->borrow(q().cards[r]->imm);
  }
  const std::lock_guard lock(pool_mu_);
  pool_->grow(e.seg_pages());
  return true;
}

bool Qwen4ExpTpEngine::give_back_pages() {
  if (pools_.empty() || !pools_[0]->elastic || pools_[0]->elastic->borrowed() == 0) return false;
  const std::lock_guard running(run_mu_);
  quiesce("give_back_pages");
  const std::array<ElasticKv*, 2> cards{pools_[0]->elastic.get(), pools_[1]->elastic.get()};
  return give_back_segment(
      cards,
      [&] {
        const std::lock_guard lock(pool_mu_);
        return pool_->shrink(cards[0]->seg_pages());
      },
      [&](uint32_t r, uint32_t j) {   // its experts copied in beside the next steps; their rows once that has landed
        if (pf_)
          if (Q4LendState* L = pf_->dev[r]->lend.get()) L->lend_segment(j);
      });
}

double Qwen4ExpTpEngine::read_host_experts() {
  prepare_prefill();
  const auto t0 = std::chrono::steady_clock::now();
  for (auto& D : pf_->dev)
    if (D->ring) D->ring->read_all();
  for (auto& D : pf_->dev)
    if (D->ring) ZE_CHECK(zeCommandListHostSynchronize(D->ring->list, UINT64_MAX));
  // the read went through the read ahead's buffers, which hold experts lent since the load (the kept regions): every
  // copy outside the tails again, or those experts would be read from whatever the last layer's misses left there
  for (auto& D : pf_->dev)
    if (D->lend) {
      D->lend->reclaim(true, kPfC);
      D->lend->fill_now();
    }
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

size_t Qwen4ExpTpEngine::prefill_launches() const {
  return pf_ ? pf_->dev[0]->cx.launches() + pf_->dev[1]->cx.launches() : 0;
}

std::vector<uint32_t> Qwen4ExpTpEngine::read_prefill_routes() {
  require(bool(pf_), "read_prefill_routes before the first prefill");
  Q4TpPrefillState::Dev& D = *pf_->dev[0];
  require(D.cx.wait_for(pf_->timeout_ns), "card 0's prefill list is still running");
  std::vector<uint32_t> v(size_t(model_.desc.layers) * model_.pf_rows * kRouteWords);
  q().cards[0]->imm.copy(v.data(), D.s.routes.ptr(), v.size() * 4);
  return v;
}

// Each card's kernel time of the call against its wall: busy = the sum of its kernels' device times over the wall, the
// rest is the card waiting (for the other card's rows, its copy engine, the host experts' read ahead, the host).
// B70_PREFILL_PROFILE=2 adds the kernels by entry name, the largest first, each card's launches and ms.
void Qwen4ExpTpEngine::profile_report_tp(size_t ids, double wall_ms) {
  std::array<prefill::Context::LaunchMetrics, 2> m{pf_->dev[0]->cx.take_launch_metrics(),
                                                   pf_->dev[1]->cx.take_launch_metrics()};
  std::print(stderr, "tp prompt profile: {} ids in {:.1f} ms; card 0 kernels {:.1f} ms in {} launches (busy {:.1f} %), "
             "card 1 {:.1f} ms in {} launches (busy {:.1f} %)\n", ids, wall_ms, m[0].gpu_ms, m[0].launches,
             100.0 * m[0].gpu_ms / wall_ms, m[1].gpu_ms, m[1].launches, 100.0 * m[1].gpu_ms / wall_ms);
  if (m[0].each.empty()) return;
  std::map<std::string, std::array<std::pair<size_t, double>, 2>> by;
  for (uint32_t r = 0; r < 2; ++r)
    for (const auto& [name, ms] : m[r].each) {
      auto& e = by[name][r];
      ++e.first;
      e.second += ms;
    }
  std::vector<std::pair<std::string, std::array<std::pair<size_t, double>, 2>>> rows(by.begin(), by.end());
  std::sort(rows.begin(), rows.end(), [](const auto& a, const auto& b) {
    return a.second[0].second + a.second[1].second > b.second[0].second + b.second[1].second;
  });
  // the gaps: a card's idle between one launch's end and the next one's start, charged to the launch that waited (the
  // expert GEMM after a host experts' copy, the kernel after the other card's rows, ...); a gap across a timer wrap or
  // an overlap counts 0
  std::array<std::map<std::string, double>, 2> gap;
  std::array<double, 2> gaps{};
  for (uint32_t r = 0; r < 2; ++r)
    for (size_t i = 1; i < m[r].span.size(); ++i) {
      const double g = m[r].span[i].first - m[r].span[i - 1].second;
      if (g <= 0 || g > wall_ms) continue;
      gap[r][m[r].each[i].first] += g;
      gaps[r] += g;
    }
  std::print(stderr, "  card 0 ms  share  launches   idle before | card 1 ms  share  launches   idle before | kernel "
             "(idle between launches: card 0 {:.1f} ms, card 1 {:.1f} ms)\n", gaps[0], gaps[1]);
  for (const auto& [name, e] : rows)
    std::print(stderr, "  {:9.1f} {:5.1f} % {:8} {:9.1f} ms | {:9.1f} {:5.1f} % {:8} {:9.1f} ms | {}\n", e[0].second,
               100.0 * e[0].second / wall_ms, e[0].first, gap[0][name], e[1].second, 100.0 * e[1].second / wall_ms,
               e[1].first, gap[1][name], name);
}

uint32_t Qwen4ExpTpEngine::prefill_chunk(size_t n) const {
  static_assert(kTpPfChunks == 4, "pf_long_chunk's quarter is a chunk of the four in flight");
  // every routed expert on the cards: kPfCWide rows once the second chunk past kPfCWide is split by rows itself (more
  // than kPfSmallMaxRows rows) - two wide chunks in flight against three or four narrow ones (b70-decode --parallel
  // tp, Qwen4-35B-A3B, l0 ms: 5376 ids 497.5 -> 457.8, 6000 530.1 -> 490.0, 7168 689.9 -> 565.3, 8192 736.1 ->
  // 628.0); a shorter second chunk runs whole beside the first and loses (4608 ids 397.1 -> 429.3, one 4096-row chunk
  // alone 333.4 -> 420.7). Experts in host memory: up to kTpPfChunks x kPfC ids in kPfC rows, whose walk leaves the
  // lent tails in place (Qwen3.8-Flash-Next l0-int8 tp, 6000 ids 1,154.8 -> 1,241.7 ms in 4096 rows)
  if (asked_) return asked_;
  const bool resident = model_.tier.all() && model_.tier1.all();
  const size_t narrow = resident ? size_t(kPfCWide) + prefill::kPfSmallMaxRows : size_t(kTpPfChunks) * kPfC;
  if (n <= narrow || model_.pf_rows <= kPfC) return kPfC;
  return pf_long_chunk(n, model_.pf_rows);
}

void Qwen4ExpTpEngine::prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
  const model::Qwen4ExpDesc& d = model_.desc;
  if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
  require(!ids.empty(), "no ids");
  q().rows_at = kNoRows;   // its head's logits are its own cards'
  if (chunk == 0) chunk = prefill_chunk(ids.size());
  const uint32_t wide = chunk <= kPfC ? 0 : chunk <= kPfCWide ? 1 : 2;   // the walk width (Dev::tp)
  require(chunk <= model_.pf_rows, "chunk " + std::to_string(chunk) + " exceeds the prefill scratch's " +
                                       std::to_string(model_.pf_rows) + " rows");
  for (uint32_t id : ids) require(id < d.vocab, "id " + std::to_string(id) + " is outside the vocabulary");
  std::unique_lock running(run_mu_);   // another request's lists are not on the cards
  claim();
  const uint32_t base = q().cards[0]->ctl->pos;
  require(size_t(base) + ids.size() <= max_len_,
          "pos " + std::to_string(base) + " + " + std::to_string(ids.size()) + " ids exceeds max_len " +
              std::to_string(max_len_) + " - the KV, the indexer keys and the RoPE table stop there");
  // a prompt that ends its media: the steps after it rope their token at p + shift (Qwen4ExpEngine::prefill)
  const PromptMedia* const pm = q().media.get();
  require(!pm || base + ids.size() < pm->pos.size() ||
              media_decodable(pm, base + uint32_t(ids.size()), base + uint32_t(ids.size()), d.hidden),
          "the prompt ends inside an image's tokens: end it with text (the chat template's assistant turn)");
  for (uint32_t r = 0; r < 2; ++r) {   // no decode step in flight writes the state or the Control
    Card& c = *q().cards[r];
    if (c.pending && !c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
      fail("card " + std::to_string(r) + "'s last decode step is still running");
    c.pending = false;
  }
  // the prefill's GDN path reads gdn_state directly, so the rows a commit left are replayed into it first
  // a verify waiting for its commit is dropped (the prompt continues from pos).
  if (spec_on()) {
    flush_gdn();
    q().verify_k = kNoVerify;
  }
  flush_projection();   // the ring takes the prompt's rows after a commit's
  need_pages(base + uint32_t(ids.size()), "a prompt");   // several requests: the prompt's KV pages first
  prepare_prefill();
  Q4TpPrefillState& P = *pf_;
  if (P.pending && !P.settle()) fail("prefill queues are still running");
  // the walk's card descriptor is the selected request's (its buffers were built over that Card's copy; the state is
  // shared by every request)
  for (uint32_t r = 0; r < 2; ++r)
    for (auto& per_width : P.dev[r]->tp)
      for (Q4TpPrefill& t : per_width) t.card = &q().cards[r]->desc;
  // B70_PREFILL_PROFILE=1 or 2: every launch of this call timed on each card (no extra waits), reported at its end
  const bool profiled = prefill::profile_enabled();
  const auto t_call = std::chrono::steady_clock::now();
  if (profiled)
    for (auto& D : P.dev) {
      D->cx.wait_for(P.timeout_ns);
      (void)D->cx.take_launch_metrics();   // the setup's launches are not this call's
    }
  // the lent experts' rows back: this prefill overwrites the scratch - a prompt too short for the read ahead (no pair
  // reaches kPfRingMinRows) not its buffers, whose experts stay lent
  const bool staged = ids.size() >= kPfRingMinRows;
  std::array<Qwen4ExpMtpPrefill, kTpPfChunks> mp;   // the head's pass on card 1, a chunk each (qwen4exp_prefill.h)
  if (q().mtp)
    for (uint32_t h = 0; h < kTpPfChunks; ++h) {
      Q4TpPrefillState::Dev& D = *P.dev[1];
      mp[h].bufs = q().mtp.get();
      mp[h].R = D.mtp_R.get();   // one: the pair's passes run in order on card 1's list
      mp[h].embed = q().mtp_bind.embed;
      mp[h].hctl = D.hctl->as<Control>() + h;
      mp[h].partials = D.mtp_part.get();
      mp[h].q16 = D.mtp_q16.get();
    }
  const uint64_t tmo = P.timeout_ns;
  // A wait past 5 s says, every 5 s, where each card is: each chunk's crossings sent, the read ahead's layers staged
  // and released, and which of the card's lists are still running.
  const auto wait_logged = [&](uint32_t r, uint32_t pos, const char* what) {
    constexpr uint64_t kSlice = 5000000000ull;
    for (uint64_t waited = 0;;) {
      const uint64_t s = std::min(kSlice, tmo - waited);
      if (P.dev[r]->cx.wait_for(s)) {
        if (waited) std::fprintf(stderr, "prefill: card %u's %s at position %u finished after %.1f s\n", r, what, pos,
                                 double(waited + s) / 1e9);
        return true;
      }
      waited += s;
      std::string at;
      for (uint32_t c = 0; c < 2; ++c) {
        Q4TpPrefillState::Dev& D = *P.dev[c];
        uint32_t sent[kTpPfChunks] = {};
        for (uint32_t h = 0; h < kTpPfChunks; ++h)
          while (sent[h] < P.units && P.ev.signalled(h * Q4TpPrefillState::kEvRows * P.units + c * P.units + sent[h]))
            ++sent[h];
        uint32_t staged = 0, released = 0;
        if (D.ring)
          for (uint32_t i = 0; 2 * i + 1 < D.ring->ev->size(); ++i) {
            staged += D.ring->ev->signalled(2 * i);
            released += D.ring->ev->signalled(2 * i + 1);
          }
        const auto idle = [](ze_command_list_handle_t l) {
          return l == nullptr ? "-" : zeCommandListHostSynchronize(l, 0) == ZE_RESULT_SUCCESS ? "idle" : "running";
        };
        at += std::format("; card {}: sent {} / {} of {}, layers staged {} released {}, compute {}, crossing copies {}, "
                          "read ahead {}", c, sent[0], sent[kTpPfChunks - 1], P.units, staged, released,
                          D.cx.wait_for(0) ? "idle" : "running", idle(D.bcs), idle(D.ring ? D.ring->list : nullptr));
      }
      std::fprintf(stderr, "prefill: card %u's %s at position %u still running after %.0f s%s\n", r, what, pos,
                   double(waited) / 1e9, at.c_str());
      if (waited >= tmo) return false;
    }
  };
  const auto drain = [&](uint32_t pos, const char* what) {
    for (uint32_t r = 0; r < 2; ++r)
      if (!wait_logged(r, pos, what)) {
        std::string got;   // each card's crossings signalled so far
        for (uint32_t c = 0; c < 2; ++c) {
          uint32_t n = 0;
          while (n < P.units && P.ev.signalled(c * P.units + n)) ++n;
          got += (c ? ", card 1 " : " (crossings sent: card 0 ") + std::to_string(n) + " of " + std::to_string(P.units);
        }
        if (!P.settle()) fail("prefill queues did not drain after timeout");
        fail("card " + std::to_string(r) + "'s prefill " + what + " at position " + std::to_string(pos) +
             " did not finish within " + std::to_string(opt_.timeout_ms) + " ms" + got + ")");
      }
  };
  // prefix cache: with a block hook every chunk ends at a multiple of its stride (prefill_snapshot_point: an 8192-row
  // chunk's points are 8192 apart, no tail rule), at the prompt's last block end below its end, at its grid point
  // (prefill_grid_point), or at the prompt end. A set's snapshot points: its end where that is a block end before the
  // prompt's, and inside it the last block end (where a follow-up turn that leaves the prompt a few ids before its end
  // restarts), the grid point (a restore there continues as a cold pass) and the last chunk start at or below
  // kPrefillTail positions before the end (a turn that rewrites the last tool result). The walk copies the state
  // at each into a host shadow (shadow_copies: after the set, or inside it before each of the next chunk's units),
  // and the hooks run from the shadows beside the next set (the last set's beside the head), their KV copies on the
  // copy engine after that set's crossings: the cards do not wait for the store. The hook at the prompt's end runs
  // after the head as before.
  const bool hooked = static_cast<bool>(block_hook_);
  const uint32_t N = base + uint32_t(ids.size());
  const uint32_t last_end = hooked ? (N - 1) / kBlock * kBlock : 0;   // the prompt's last block end below N
  const auto chunk_rows = [&](uint32_t pos) {
    const uint32_t c = prefill_chunk_rows(pos, N - pos, chunk, hooked, kBlock, /*wide_stride=*/true, 0, true,
                                          /*sub_blocks=*/true, sub_block_);
    return pos < last_end ? std::min(c, last_end - pos) : c;
  };
  std::vector<uint32_t> all_pos, all_C;
  for (uint32_t p = base; p < N;) {
    const uint32_t c = chunk_rows(p);
    all_pos.push_back(p);
    all_C.push_back(c);
    p += c;
  }
  bool short_walk = !staged && !q().mtp && !drafter_ && ids.size() <= kPfCShort && all_C.size() <= 2;
  if (short_walk && all_C.size() == 2 && all_C[0] + ((all_C[1] + 7u) & ~7u) > kPfCShort) short_walk = false;
  for (uint32_t r = 0; r < 2; ++r)
    if (Q4LendState* L = P.dev[r]->lend.get()) {
      // the table's rows changed (the lent requests' rows stay laid over them)
      if (L->reclaim(staged, P.dev[r]->tp[wide][0].rows, short_walk))
        for (const std::unique_ptr<Seq>& sq : seqs_)   // every request's CPU copy of the rows
          if (sq->cpu) sq->cpu->set_rows(r, L->rows());
      P.dev[r]->ring->use_level(L->level_);   // its staged rows over the experts this prompt leaves lent
    }
  uint32_t tail_at = 0;   // the last chunk start at or below N - kPrefillTail (0: none)
  for (size_t j = 0; hooked && N > kPrefillTail && j < all_pos.size() && all_pos[j] <= N - kPrefillTail; ++j)
    if (all_pos[j] > base) tail_at = all_pos[j];
  // Per-chunk drafter tap start: rows needed by the earliest snapshot point at or after the chunk's end (or N).
  const size_t tap_row = drafter_ ? drafter_->tap_layers().size() * size_t(d.hidden) * 2 : 0;
  const uint32_t stage_cap = (drafter_ && tap_row > 0) ? std::min(df_staging_cap(), uint32_t(drafter_->window())) : 0u;
  std::vector<uint32_t> chunk_need_from(all_pos.size(), N);
  if (drafter_) {
    uint32_t ns = N;
    const int64_t w = int64_t(drafter_->window());
    for (size_t j = all_pos.size(); j-- > 0;) {
      const uint32_t c_end = all_pos[j] + all_C[j];
      if (hooked && c_end < N &&
          (c_end == tail_at || c_end == last_end ||
           prefill_hook_point(c_end, N, kBlock, true, /*sub_blocks=*/true, sub_block_)))
        ns = c_end;
      const int64_t need = std::max<int64_t>(int64_t(all_pos[j]), int64_t(ns) - w);
      chunk_need_from[j] = uint32_t(std::min<int64_t>(need, int64_t(c_end)));
    }
  }
  // `own`: the first rows card 0 tapped itself (the gated residuals split by rows), at the same rows of `staging0`
  const auto project = [&](const void* staging, const void* staging0, uint32_t at, uint32_t rows, uint32_t own) {
    Q4TpPrefillState::Dev& D = *P.dev[0];
    const auto df = df_use();   // the request's session
    flush_projection();
    const auto t0 = std::chrono::steady_clock::now();
    // into card 0's finished chunk scratch (its gathered MoE rows: the projection does not touch them), which holds the
    // rows padded to 256 the projection's GEMM reads
    uint8_t* const local = D.s.xg.as<uint8_t>();
    if (prefill_sizes(q().cards[0]->desc, max_len_, D.tp[wide][0].rows).xg < size_t(prefill::pad256(rows)) * tap_row)
      throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::prefill: the chunk scratch holds fewer than the "
                             "drafter's tapped rows");
    if (own) q().cards[0]->imm.copy(local, staging0, size_t(own) * tap_row);
    const size_t o = size_t(own) * tap_row, bytes = size_t(rows - own) * tap_row;   // card 1's rows
    const uint8_t* const src = static_cast<const uint8_t*>(staging) + o;
    if (ze_command_list_handle_t b = P.dev[1]->bcs; b && bytes) {   // card 1's copy engine writes into card 0's memory
      ZE_CHECK(zeCommandListAppendMemoryCopy(b, local + o, src, bytes, nullptr, 0, nullptr));
      if (zeCommandListHostSynchronize(b, tmo) != ZE_RESULT_SUCCESS)
        fail("card 1's copy of the drafter's taps did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
    } else if (bytes) {
      q().cards[0]->imm.copy(local + o, src, bytes);
    }
    const auto t1 = std::chrono::steady_clock::now();
    if (!q4_project_wide(*drafter_, D.cx, D.kc, D.s, q().cards[0]->desc, max_len_, D.tp[wide][0].rows, local, at, rows)) {
      drafter_project(local, at, rows);
      return;
    }
    if (!D.cx.wait_for(tmo))
      fail("card 0's drafter projection at " + std::to_string(at) + " did not finish within " +
           std::to_string(opt_.timeout_ms) + " ms");
    if (prefill::profile_enabled())   // B70_PREFILL_PROFILE: host-timed, as the replays' line
      std::print(stderr, "drafter projection: {} rows at pos {} at prefill width, {:.2f} ms (the copy from card 1 {:.2f})\n",
                 rows, at, std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count(),
                 std::chrono::duration<double, std::milli>(t1 - t0).count());
  };
  uint32_t last_C = 0, last_h = 0, last_R = 0, last_hc = 0;   // the last walk's rows and index, its last run's
  bool last_split = false;
  // --n-gram-location ssd: chunk j's PLE q rows read from the drive into slot j % 4 (host; both cards read it), the next pair's
  // while the cards run the current one (its slots are the pair before's, drained).
  constexpr uint32_t kPleSlots = 2 * kTpPfChunks;
  std::vector<uint32_t> ple_pos;   // every chunk's position (the loop's own chunking, ahead of it)
  for (size_t o = 0; q().ple && o < ids.size();) {
    ple_pos.push_back(base + uint32_t(o));
    o += chunk_rows(ple_pos.back());
  }
  if (q().ple && ple_chunks_.empty())
    for (uint32_t k = 0; k < kPleSlots; ++k)
      ple_chunks_.push_back(std::make_unique<l0::Mem>(q().cards[0]->ctx, l0::MemKind::Host,
                                                      size_t(model_.pf_rows) * Q4PleStage::row_bytes(d)));
  std::vector<uint64_t> ple_ticket(ple_pos.size(), 0);
  const auto ple_issue = [&](uint32_t j) {
    if (j >= ple_pos.size() || ple_ticket[j]) return;
    const uint32_t end = j + 1 < ple_pos.size() ? ple_pos[j + 1] : base + uint32_t(ids.size());
    ple_ticket[j] = q().ple->chunk(base, ids.data(), ple_pos[j], end - ple_pos[j], ple_chunks_[j % kPleSlots]->as<uint8_t>());
  };
  const struct PleDrain {   // every issued read collected, also when a pair throws
    Q4PleStage* ple;
    std::vector<uint64_t>& t;
    ~PleDrain() {
      for (uint64_t& k : t)
        if (k && k != ~0ull) try {
            ple->collect(k);
          } catch (...) {
          }
    }
  } ple_drain{q().ple.get(), ple_ticket};
  for (uint32_t j = 0; j < std::min<size_t>(kPleSlots, ple_pos.size()); ++j) ple_issue(j);
  uint32_t ple_j = 0;   // the pair's first chunk
  const size_t ring_at = state_snapshot_bytes(d, mtp());   // the drafter's ring in a shadow
  struct Snap {
    uint32_t at, h;   // the point; the chunk it starts (n: the set's end)
    uint8_t* sh;
    std::vector<ShadowCopy> sc;
  };
  uint32_t shadow_set = 0;   // snapshot points so far (a set's use the next three of six shadows)
  std::vector<std::pair<uint32_t, const uint8_t*>> hooks;   // the last set's points whose hooks have not run
  bool kv_queued = false;   // a hook's KV copies on the crossing lists
  // the pending hooks, beside the cards' work appended since: a hook that throws leaves the cards past its point, so
  // the engine is broken (reset() first) once both lists have drained
  const auto run_hooks = [&] {
    for (const auto& [at, sh] : std::exchange(hooks, {})) {
      for (auto& c : q().cards) {
        c->ctl->pos = at;
        c->ctl->n_active = 0;
      }
      pf_shadow_ = sh;
      if (P.dev[0]->bcs && P.dev[1]->bcs) {
        pf_kv_ = {P.dev[0]->bcs, P.dev[1]->bcs};
        kv_queued = true;
      }
      try {
        block_hook_(at, at % kBlock == 0);
      } catch (...) {
        pf_shadow_ = nullptr;
        pf_kv_ = {};
        q().broken = true;
        if (!P.settle()) fail("prefill queues did not drain after hook failure");
        throw;
      }
      pf_shadow_ = nullptr;
      pf_kv_ = {};
    }
  };
  // The grid tail - the chunk from the prompt's grid point to its end, at most 63 + kGridMargin rows - runs as a second run of the
  // chunk before it, the grid point's snapshot taken between the two runs (Q4TpChunk::before), not as a walk of its
  // own that reads every weight again for those rows; so it never leads a set.
  const uint32_t grid = hooked ? uint32_t(prefill_grid_point(N)) : 0;
  const auto grid_tail = [&](uint32_t p) { return hooked && p == grid && p > base && p < N; };
  bool yield_more = true;
  for (size_t idx = 0; idx < all_pos.size();) {
    uint32_t pos[kTpPfChunks], C[kTpPfChunks], n = 0;
    uint32_t set_taps = 0;
    for (; n < kTpPfChunks && idx + n < all_pos.size(); ++n) {
      const uint32_t p = all_pos[idx + n], c = all_C[idx + n];
      const uint32_t c_taps = drafter_ ? (p + c) - chunk_need_from[idx + n] : 0u;
      if (n > 0 && drafter_ && stage_cap > 0 && set_taps + c_taps > stage_cap) break;
      if (n > 0 && grid_tail(p + c)) {
        if (n + 1 == kTpPfChunks) break;   // it leads the next set, the tail beside it
        if (drafter_ && stage_cap > 0 && idx + n + 1 < all_pos.size()) {
          const uint32_t tail_taps = (all_pos[idx + n + 1] + all_C[idx + n + 1]) - chunk_need_from[idx + n + 1];
          if (set_taps + c_taps + tail_taps > stage_cap) break;
        }
      }
      pos[n] = p;
      C[n] = c;
      set_taps += c_taps;
    }
    // the walks: the chunks, the grid tail inside the one before it (wC its rows)
    const bool two_runs = n >= 2 && grid_tail(pos[n - 1]) && C[n - 2] + C[n - 1] <= P.dev[0]->tp[wide][n - 2].rows;
    const uint32_t nw = n - (two_runs ? 1 : 0);
    uint32_t wC[kTpPfChunks];
    std::copy(C, C + n, wC);
    if (two_runs) wC[nw - 1] += C[n - 1];
    P.reset_events();
    std::array<Q4PfTaps, kTpPfChunks> taps{}, taps0{};   // card 1's; card 0's own rows under the row split
    if (drafter_) {
      size_t off1 = 0;
      for (uint32_t h = 0; h < n; ++h) {
        Q4PfTaps& t = taps[h];
        t.r0 = chunk_need_from[idx + h] - pos[h];
        if (t.r0 < C[h]) {
          t.dst = df_staging_->as<uint8_t>() + off1 * tap_row;
          taps0[h] = t;
          taps0[h].dst = df_staging0_->as<uint8_t>() + off1 * tap_row;
          off1 += C[h] - t.r0;
        } else {
          taps0[h] = t;
        }
        t.stride = taps0[h].stride = uint32_t(drafter_->tap_layers().size()) * d.hidden;
        t.layers = taps0[h].layers = &drafter_->tap_layers();
      }
      contract_assert(stage_cap == 0 || off1 <= stage_cap);
    }
    std::array<std::array<Q4TpChunk, 2>, kTpPfChunks> k{};
    std::array<std::array<Q4PfRing, 2>, kTpPfChunks> rv{};   // the read ahead: chunk A copies the first layers, the last releases
    // a chunk alone, or a pair of short chunks, reads its experts in place (kPfRingMinRows): the ring copies the whole
    // mirror for every pair (16-row chunks: 375-456 ms a chunk through it against 82-144 alone)
    uint32_t rest = 0;   // the rows past the first chunk
    for (uint32_t h = 1; h < nw; ++h) rest += wC[h];
    const bool ring = nw >= 2 && pf_ring_staged(wC[0], rest);
    // the gated residuals split by rows, chunk by chunk (a set's short last chunk runs whole beside the others): no
    // head's pass (it reads every row's residual rows); the drafter's taps each card's own rows, card 0's into its own
    // staging. Where it pays (b70-decode --parallel tp, prefill_pair_tp's order: each chunk a stage behind the one
    // before): one chunk in flight (2048 rows: +2.7 %), two (4096 ids: Qwen4-35B-A3B +9.2 %), three and four with
    // every expert resident (Qwen4-35B-A3B 397.3 -> 361.5 ms at 4100 ids, 535.1 -> 493.6 at 6000, 993.5 -> 914.2 at
    // 12000, 2764.0 -> 2553.6 at 32768 in 4096-row chunks), with host experts read through the ring as well: three or
    // four 2048- or 4096-row chunks lost there when first split (6000 ids 1164.9 -> 1197.9 ms), before the read ahead
    // was fed at each block's start and the PLE, indexer and router rows were split; they pay now (Qwen3.8-Flash-Next
    // l0-int8 int8 KV: 6000 ids in 2048-row chunks 1153.9 -> 1067.9 ms, 12000 ids in 4096-row chunks 1912.0 -> 1837.7;
    // profiled at 6000, each card's idle before the gated residuals' combine 91 -> 28 ms).
    const uint32_t ys = (yield_more && pf_yield_ && layer_slice_ < model_.desc.layers) ? layer_slice_ : 0u;
    bool rsplit[kTpPfChunks] = {};   // a walk of two runs (or a layer-sliced walk) is not split (prefill_pair_tp)
    for (uint32_t h = 0; h < nw; ++h)
      rsplit[h] = ys == 0 && !q().mtp && !(two_runs && h + 1 == nw) && tp_rsplit_rows(wC[h]);
    // the layer copies in pieces on the crossing lists on the 8192-row walk and on a split set (Q4PfRing::defer;
    // measured there: Qwen3.8-Flash-Next l0-int8, 4100 ids split 1047.6 ms with the copies whole, 867.2 in pieces)
    const bool defer = P.dev[0]->bcs && P.dev[1]->bcs && (wC[0] >= kPfCLong || std::count(rsplit, rsplit + nw, true));
    for (uint32_t h = 0; h < nw; ++h)
      for (uint32_t r = 0; r < 2; ++r)
        if (P.dev[r]->ring && ring) rv[h][r] = P.dev[r]->ring->view(h == 0, h + 1 == nw, defer);
    const void* ple_rows[kTpPfChunks] = {};
    for (uint32_t h = 0; q().ple && h < n; ++h) {
      const uint32_t j = ple_j + h;
      if (ple_pos[j] != pos[h]) throw std::logic_error("runtime::qwen4exp::Qwen4ExpTpEngine::prefill: the PLE chunks moved");
      ple_issue(j);
      q().ple->collect(ple_ticket[j]);
      ple_ticket[j] = ~0ull;   // collected
      ple_rows[h] = ple_chunks_[j % kPleSlots]->ptr();
    }
    for (uint32_t h = 0; h < n; ++h) {
      for (uint32_t r = 0; r < 2; ++r) {
        Q4TpPrefillState::Dev& D = *P.dev[r];
        std::memcpy(D.ids_at(h), ids.data() + (pos[h] - base), size_t(C[h]) * 4);
        Control* c = D.ctl_at(h);
        *c = *q().cards[r]->ctl;
        c->pos = pos[h];
        c->n_active = C[h];
        if (D.pos3[h]) {
          const bool rows = pm && !pm->rows.empty();
          if (rows && !D.rows_stage[h])
            D.rows_stage[h] = std::make_unique<l0::Mem>(q().cards[r]->ctx, l0::MemKind::Host,
                                                        size_t(model_.pf_rows) * d.hidden * 2);
          fill_chunk_media(pm, pos[h], C[h], d.hidden, D.pos3[h]->as<uint32_t>(),
                           rows ? D.rows_stage[h]->as<uint16_t>() : nullptr, 0, D.media_runs[h]);
          D.cx.copy(D.pos3_dev[h]->ptr(), D.pos3[h]->ptr(), size_t(pos[h] % kMediaBlock + C[h]) * 3 * 4);
          D.media[h] = {D.pos3_dev[h]->as<uint32_t>(), rows ? D.rows_stage[h]->as<uint16_t>() : nullptr,
                        D.media_runs[h]};
        }
        Control* rc = D.rctl_at(h);   // the row split's: this card's rows of the chunk
        *rc = *c;
        rc->pos = pos[h] + (r == 1 ? tp_rows_cut(C[h]) : 0);
        rc->n_active = r == 1 ? C[h] - tp_rows_cut(C[h]) : tp_rows_cut(C[h]);
        if (rsplit[h]) {   // the row split's PLE rows
          Control* pc = D.pctl_at(h);
          *pc = *c;
          pc->pos = pos[h] + (r == 1 ? tp_ple_first(C[h]) : 0);
          pc->n_active = r == 1 ? C[h] - tp_ple_first(C[h]) : tp_rows_cut(C[h]);
        }
        k[h][r] = {&D.cx, &D.kc, &D.s, &model_.parts[r], &q().cards[r]->buffers, c, D.ids_at(h), &D.tp[wide][h],
                   q().mtp && r == 1 ? &mp[h] : nullptr, D.ring && ring ? &rv[h][r] : nullptr,
                   drafter_ && r == 1 ? &taps[h] : nullptr, ple_rows[h], false, D.media_at(h)};
      }
      if (q().mtp) {   // the head's pass covers positions pos - 1 .. pos + C - 2 (from 0 at pos 0)
        Control* hc = P.dev[1]->hctl->as<Control>() + h;
        *hc = *q().mtp->hctl.as<Control>();
        hc->pos = pos[h] == 0 ? 0 : pos[h] - 1;
        hc->n_active = mtp_prefill_rows(pos[h], C[h]);
      }
    }
    for (uint32_t h = 0; h < n; ++h) {
      for (uint32_t r = 0; r < 2; ++r) k[h][r].rsplit = rsplit[h];
      if (drafter_ && rsplit[h]) k[h][0].taps = &taps0[h];
    }
    last_split = rsplit[nw - 1];
    // the set's snapshot points: inside it (copied before the next chunk's units), then its end
    const uint32_t end = pos[n - 1] + C[n - 1];
    std::vector<Snap> snaps;
    for (uint32_t h = 1; hooked && h < n; ++h)
      if (pos[h] == tail_at || pos[h] == last_end || pos[h] == prefill_grid_point(N) ||
          is_tail_sub_block(pos[h], N, kBlock, runtime::kRestoreGrid, sub_block_))
        snaps.push_back({pos[h], h, nullptr, {}});
    if (hooked && end < N && prefill_hook_point(end, N, kBlock, true, /*sub_blocks=*/true, sub_block_))
      snaps.push_back({end, n, nullptr, {}});
    contract_assert(snaps.size() <= kTpPfChunks);
    for (uint32_t k = 0; k < snaps.size(); ++k) {
      std::unique_ptr<l0::Mem>& b = P.shadow[kTpPfChunks * shadow_set + k];
      if (!b) b = std::make_unique<l0::Mem>(q().cards[0]->ctx, l0::MemKind::Host, state_bytes());
      snaps[k].sh = b->as<uint8_t>();
      snaps[k].sc = shadow_copies(snaps[k].at);
    }
    shadow_set ^= 1u;   // alternate ping-pong shadow bank so pending async hooks are never overwritten
    const bool inside = !snaps.empty() && snaps.front().h < n;
    // the grid tail's walk: [the chunk before it, the tail] on each card, the ids back to back in the first one's slot,
    // the first run's own Control in its row split's slot (a walk of runs is not split), the walk's at the walk's rows;
    // the grid point's state copied before the tail's part of each layer
    std::array<std::array<Q4PfRun, 2>, 2> tail_runs{};
    if (two_runs) {
      const uint32_t h = nw - 1, t = n - 1;
      const Snap* at_grid = nullptr;
      for (const Snap& m : snaps)
        if (m.h == t) at_grid = &m;
      for (uint32_t r = 0; r < 2; ++r) {
        Q4TpPrefillState::Dev& D = *P.dev[r];
        std::memcpy(D.ids_at(h) + C[h], D.ids_at(t), size_t(C[t]) * 4);
        *D.rctl_at(h) = *D.ctl_at(h);
        D.ctl_at(h)->n_active = wC[h];
        const bool head = q().mtp && r == 1, tapped = drafter_ && r == 1;
        tail_runs[r][0] = {0,    pos[h], C[h], &q().cards[r]->buffers, D.rctl_at(h), D.ids_at(h),        ple_rows[h],
                           head ? &mp[h] : nullptr, tapped ? &taps[h] : nullptr, D.media_at(h)};
        tail_runs[r][1] = {C[h], pos[t], C[t], &q().cards[r]->buffers, D.ctl_at(t),  D.ids_at(h) + C[h], ple_rows[t],
                           head ? &mp[t] : nullptr, tapped ? &taps[t] : nullptr, D.media_at(t)};
        Q4TpChunk& kc = k[h][r];
        kc.taps = nullptr;   // each run's own
        kc.rsplit = false;
        kc.runs = tail_runs[r];
        if (at_grid)
          kc.before = [&P, at_grid, r](uint32_t run, uint32_t l, bool ple) {
            if (run == 1)
              for (const ShadowCopy& c : at_grid->sc)
                if (c.card == r && c.unit == 2 * l && c.ple == ple) P.dev[r]->cx.copy(at_grid->sh + c.at, c.dev, c.bytes);
          };
      }
    }
    const auto before = [&](uint32_t h, uint32_t r, uint32_t u, bool ple) {
      for (const Snap& m : snaps)
        if (m.h == h)
          for (const ShadowCopy& c : m.sc)
            if (c.card == r && c.unit == u && c.ple == ple) P.dev[r]->cx.copy(m.sh + c.at, c.dev, c.bytes);
    };
    std::function<void()> on_yield;
    if (ys > 0) {
      on_yield = [&] {
        if (!yield_more || !pf_yield_) return;
        for (uint32_t r = 0; r < 2; ++r)
          if (!P.dev[r]->cx.wait_for(tmo)) {
            fail("card " + std::to_string(r) + "'s prefill slice did not finish within " +
                 std::to_string(opt_.timeout_ms) + " ms");
          }
        const uint64_t s_ser = bound_serial_;
        const uint32_t s_seq = bound_seq_;
        const uint32_t s_cur = seq_;
        bound_serial_ = 0;
        in_prefill_yield_ = true;
        running.unlock();
        struct Relock {
          std::unique_lock<std::recursive_mutex>& lk;
          bool& yielding;
          uint64_t& ser;
          uint32_t& bseq;
          uint32_t& cur;
          uint64_t os;
          uint32_t ob;
          uint32_t oc;
          ~Relock() {
            lk.lock();
            yielding = false;
            ser = os;
            bseq = ob;
            cur = oc;
          }
        } guard{running, in_prefill_yield_, bound_serial_, bound_seq_, seq_, s_ser, s_seq, s_cur};
        yield_more = pf_yield_();
      };
    }
    try {
      prefill_pair_tp(model_, k, pos, wC, nw,
                      inside ? std::optional<std::function_ref<void(uint32_t, uint32_t, uint32_t, bool)>>(before)
                             : std::nullopt,
                      ys, on_yield);
    } catch (...) {   // a walk's own error (a missing binary, a shape check): release what waits, then throw
      q().broken = true;
      if (!P.settle()) fail("prefill queues did not drain after walk failure");
      throw;
    }
    if (!snaps.empty() && snaps.back().h == n)
      for (const ShadowCopy& c : snaps.back().sc) P.dev[c.card]->cx.copy(snaps.back().sh + c.at, c.dev, c.bytes);
    if (q().ple) {   // the next pair's rows while the cards run this one
      for (uint32_t h = 0; h < kTpPfChunks; ++h) ple_issue(ple_j + n + h);
    }
    ple_j += n;
    run_hooks();   // the previous set's, beside this one
    drain(pos[0], n >= 2 ? "pair" : "chunk");
    for (uint32_t h = 0; drafter_ && h <= n; ++h) {   // the chunks' tapped rows into the drafter's ring
      for (const Snap& m : snaps)
        if (m.h == h) {   // the ring at the snapshot point
          const auto df = df_use();
          flush_projection();
          drafter_->save_ring(q().cards[0]->imm, m.sh + ring_at);
        }
      if (h < n && taps[h].r0 < C[h])
        project(taps[h].dst, taps0[h].dst, pos[h] + taps[h].r0, C[h] - taps[h].r0,
                rsplit[h] && taps[h].r0 < tp_rows_cut(C[h]) ? tp_rows_cut(C[h]) - taps[h].r0 : 0);
    }
    for (const Snap& m : snaps) hooks.emplace_back(m.at, m.sh);
    idx += n;
    last_C = wC[nw - 1];
    last_h = nw - 1;
    last_R = C[n - 1];
    last_hc = n - 1;
  }
  if (q().ple) q().ple->note(base, ids.data(), uint32_t(ids.size()));
  if (q().mtp) {   // the head's Control as the last chunk left it
    const Control& h = *(P.dev[1]->hctl->as<Control>() + last_hc);
    q().mtp->hctl.as<Control>()->pos = h.pos;
    q().mtp->hctl.as<Control>()->n_active = h.n_active;
  }
  // The head on both cards: the last unit's fold slot holds the last row's two partials.
  for (uint32_t r = 0; r < 2; ++r) {
    q().cards[r]->ctl->pos = base + uint32_t(ids.size()) - 1;
    q().cards[r]->ctl->n_active = 1;
  }
  const uint32_t last_slot = (P.units - 1) & 1u;
  if (last_split) {   // card 1 folded the last row: its bf16 partial (the MoE's), residual row and inject weights to card 0's
    const Q4TpPrefill& t0 = P.dev[0]->tp[wide][last_h];
    const Q4TpPrefill& t1 = P.dev[1]->tp[wide][last_h];
    const size_t f = (size_t(t0.rows) + last_C - 1) * d.hidden;   // slice 1, the last row
    P.dev[0]->cx.copy(reinterpret_cast<uint16_t*>(t0.fold[last_slot]) + f,
                      reinterpret_cast<const uint16_t*>(t1.fold[last_slot]) + f, size_t(d.hidden) * 2);
    const size_t hr = size_t(last_C - 1) * d.hc_n() * 2, ir = size_t(last_C - 1) * d.hc * 4;
    P.dev[0]->cx.copy(static_cast<uint8_t*>(t0.H ? t0.H : P.dev[0]->s.H.ptr()) + hr,
                      static_cast<const uint8_t*>(t1.H ? t1.H : P.dev[1]->s.H.ptr()) + hr, size_t(d.hc_n()) * 2);
    P.dev[0]->cx.copy(static_cast<uint8_t*>(t0.inj ? t0.inj : P.dev[0]->s.inj.ptr()) + ir,
                      static_cast<const uint8_t*>(t1.inj ? t1.inj : P.dev[1]->s.inj.ptr()) + ir, size_t(d.hc) * 4);
  }
  for (auto& c : q().cards)   // the head pass reads and writes the card's Control (device memory): the host's in
    c->imm.copy(c->buffers.control.ptr(), c->ctl_host.ptr(), sizeof(Control));
  for (uint32_t r = 0; r < 2; ++r) {
    Q4TpPrefillState::Dev& D = *P.dev[r];
    const Q4TpPrefill& t = D.tp[wide][last_h];
    const void* R_last = q().mtp && r == 1 ? static_cast<const uint8_t*>(D.mtp_R->ptr()) + size_t(last_R) * d.hc_n() * 2
                                        : nullptr;   // the head's pass left the last run's last row in R row C
    prefill_head_tp(D.cx, D.kc, D.s, model_, model_.parts[r], q().cards[r]->buffers, last_C - 1, t.fold[last_slot], t.rows, r,
                    q().cards[r]->desc, t.H, t.inj, R_last);
  }
  run_hooks();   // the last set's, beside the head
  drain(base + uint32_t(ids.size()) - 1, "head");
  if (kv_queued)   // the hooks' KV copies behind the crossings
    for (auto& D : P.dev)
      if (zeCommandListHostSynchronize(D->bcs, tmo) != ZE_RESULT_SUCCESS)
        fail("a block hook's KV copies did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
  for (auto& c : q().cards) {   // and its outputs (the head's ids and values, the crossing state) back
    c->imm.copy(c->ctl_host.ptr(), c->buffers.control.ptr(), sizeof(Control));
    c->imm.copy(c->state_host.ptr(), c->state.ptr(), c->state.size());
  }
  moe_counts_flush();
  if (profiled) profile_report_tp(ids.size(), std::chrono::duration<double, std::milli>(
                                                  std::chrono::steady_clock::now() - t_call).count());
  merge_heads();
  if (hooked) {   // the prompt end, the first generated id pending
    const uint32_t end = base + uint32_t(ids.size());
    block_hook_(end, end % kBlock == 0);
  }
  for (uint32_t r = 0; r < 2; ++r) {   // the scratch is idle until the next prefill: lend it to the tier
    auto& D = P.dev[r];
    if (D->lend) {
      const bool changed = D->lend->retarget_routes(D->s, q().cards[r]->desc, D->tp[wide][last_h].rows, last_C, 384u);
      if (D->ring) replan_levels(*D->lend, *D->ring);
      if (changed) {
        for (const std::unique_ptr<Seq>& sq : seqs_)
          if (sq->cpu) sq->cpu->set_rows(r, D->lend->rows());
      }
      D->lend->fill();
    }
  }
}

void Qwen4ExpTpEngine::prefill_runs(std::span<const PrefillRunIn> runs, uint32_t pass_cap) {
  const model::Qwen4ExpDesc& d = model_.desc;
  const auto bad = [](const std::string& what) {
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::prefill_runs: " + what);
  };
  if (runs.empty() || runs.size() > seqs()) bad(std::to_string(runs.size()) + " runs");
  if (block_hook_) bad("a block hook is set (each run ends at its snapshot point; the caller stores after the call)");
  if (!pass_heads_.empty()) bad("the last call's heads have not all run (prefill_head)");
  const uint32_t K = uint32_t(runs.size()), cap = model_.pf_rows;
  uint32_t total = 0;
  for (uint32_t k = 0; k < K; ++k) {
    if (runs[k].slot >= seqs() || runs[k].n == 0 || !runs[k].ids) bad("a run's slot or ids");
    for (uint32_t j = 0; j < k; ++j)
      if (runs[j].slot == runs[k].slot) bad("slot " + std::to_string(runs[k].slot) + " has two runs");
    for (uint32_t i = 0; i < runs[k].n; ++i)
      if (runs[k].ids[i] >= d.vocab) bad("id " + std::to_string(runs[k].ids[i]) + " is outside the vocabulary");
    total += runs[k].n;
  }
  if (total > kTpPfChunks * cap)
    bad(std::to_string(total) + " rows exceed " + std::to_string(kTpPfChunks) + " passes of " + std::to_string(cap));
  // each run's calls act on its request: bound on this thread for the call, as bind() binds a request's own thread
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  const auto use = [&](uint32_t slot) {
    bound_serial_ = serial_;
    bound_seq_ = slot;
  };
  std::vector<std::vector<uint32_t>> run_snaps(K);
  for (uint32_t k = 0; k < K; ++k) {
    use(runs[k].slot);
    const uint32_t b = q().cards[0]->ctl->pos;
    const uint32_t ns = runs[k].n_snaps > 0 ? runs[k].n_snaps : (runs[k].snap != 0 ? 1u : 0u);
    if (ns > kMaxRunSnaps) bad("request " + std::to_string(runs[k].slot) + " has too many snapshot points");
    uint32_t prev_s = b;
    for (uint32_t s = 0; s < ns; ++s) {
      const uint32_t sp = runs[k].n_snaps > 0 ? runs[k].snaps[s] : runs[k].snap;
      if (sp <= prev_s || sp >= b + runs[k].n)
        bad("request " + std::to_string(runs[k].slot) + "'s snapshot point is not inside its run");
      run_snaps[k].push_back(sp);
      prev_s = sp;
    }
    q().snap_count = 0;
    q().snap_view_idx = UINT32_MAX;
  }
  if (K == 1 && run_snaps[0].size() <= 1) {
    use(runs[0].slot);
    const PrefillRunIn& r = runs[0];
    const uint32_t sp = run_snaps[0].empty() ? 0u : run_snaps[0][0];
    const uint32_t cut = sp ? sp - q().cards[0]->ctl->pos : r.n;
    const uint32_t chunk = pass_cap != 0 ? std::min(pass_cap, cap) : 0;   // a pass at most the scratch's rows
    prefill(std::vector<uint32_t>(r.ids, r.ids + cut), chunk);
    if (sp) {
      if (!q().snap_sh[0]) q().snap_sh[0] = std::make_unique<l0::Mem>(q().cards[0]->ctx, l0::MemKind::Host, state_bytes());
      save_state(q().snap_sh[0]->ptr());
      q().snap_at[0] = sp;
      q().snap_count = 1;
      prefill(std::vector<uint32_t>(r.ids + cut, r.ids + r.n), chunk);
    }
    if (r.last) pass_heads_.push_back({r.slot, 0, kHeadRan, 0});
    return;
  }
  std::unique_lock running(run_mu_);   // another request's lists are not on the cards
  std::vector<uint32_t> base(K);
  for (uint32_t k = 0; k < K; ++k) {   // every run checked before any takes pages, so a refused call holds none
    use(runs[k].slot);
    if (q().broken) throw std::runtime_error("tensor parallel: a crossing failed earlier in this session; reset() first");
    base[k] = q().cards[0]->ctl->pos;
    if (size_t(base[k]) + runs[k].n > max_len_)
      bad("pos " + std::to_string(base[k]) + " + " + std::to_string(runs[k].n) + " ids exceeds max_len " +
          std::to_string(max_len_));
    const PromptMedia* const pm = q().media.get();
    if (kernels::qwen4exp::shapes(d).mrope && pm && base[k] + runs[k].n >= pm->pos.size() &&
        !media_decodable(pm, base[k] + runs[k].n, base[k] + runs[k].n, d.hidden))
      bad("request " + std::to_string(runs[k].slot) + "'s prompt ends inside an image's tokens");
  }
  // The passes (tp_pass_parts): the runs in order, each pass up to cap rows, a run that does not fit split on the
  // 64-position grid, a run with a snapshot point also split there.
  using Part = TpPassPart;
  std::array<std::vector<Part>, kTpPfChunks> parts;
  uint32_t fill[kTpPfChunks] = {}, n = 0;
  {
    std::vector<TpPassRun> in(K);
    for (uint32_t k = 0; k < K; ++k) {
      in[k] = {base[k], runs[k].n, 0u, {}, uint32_t(run_snaps[k].size())};
      for (uint32_t s = 0; s < run_snaps[k].size(); ++s) in[k].snaps[s] = run_snaps[k][s];
    }
    std::vector<std::vector<Part>> pp = tp_pass_parts(in, pass_cap != 0 ? std::min(cap, pass_cap) : cap, kTpPfChunks);
    if (pp.empty())
      bad(std::to_string(total) + " rows cut on the 64-position grid do not fit " + std::to_string(kTpPfChunks) +
          " passes of " + std::to_string(cap));
    for (; n < pp.size(); ++n) {
      fill[n] = pp[n].back().row0 + pp[n].back().rows;
      parts[n] = std::move(pp[n]);
    }
  }
  for (uint32_t k = 0; k < K; ++k) {   // what prefill() does before its chunks, on the run's request
    use(runs[k].slot);
    q().rows_at = kNoRows;
    claim();
    for (uint32_t r = 0; r < 2; ++r) {
      Card& c = *q().cards[r];
      if (c.pending && !c.fence.wait_for(uint64_t(opt_.timeout_ms) * 1000000ull))
        fail("card " + std::to_string(r) + "'s last decode step is still running");
      c.pending = false;
    }
    if (spec_on()) {
      flush_gdn();
      q().verify_k = kNoVerify;
    }
    flush_projection();
    need_pages(base[k] + runs[k].n, "a prompt");
  }
  const uint32_t wmax = *std::max_element(fill, fill + n);
  const uint32_t wide = wmax <= kPfC ? 0 : wmax <= kPfCWide ? 1 : 2;
  prepare_prefill();
  Q4TpPrefillState& P = *pf_;
  if (P.pending && !P.settle()) fail("prefill queues are still running");
  const uint64_t tmo = P.timeout_ns;
  use(runs[0].slot);
  for (uint32_t r = 0; r < 2; ++r)   // the walk's card descriptor: the requests' (one copy a card)
    for (auto& per_width : P.dev[r]->tp)
      for (Q4TpPrefill& t : per_width) t.card = &q().cards[r]->desc;
  const bool staged = total >= kPfRingMinRows;
  bool parts_short = n == 1 && wmax <= kPfCShort;
  for (uint32_t h = 0; parts_short && h < n; ++h)
    for (const Part& p : parts[h])
      if (p.row0 + ((p.rows + 7u) & ~7u) > kPfCShort) parts_short = false;
  const bool short_walk = !staged && !q().mtp && !drafter_ && parts_short;
  for (uint32_t r = 0; r < 2; ++r)
    if (Q4LendState* L = P.dev[r]->lend.get()) {
      if (L->reclaim(staged, P.dev[r]->tp[wide][0].rows, short_walk))
        for (const std::unique_ptr<Seq>& sq : seqs_)
          if (sq->cpu) sq->cpu->set_rows(r, L->rows());
      P.dev[r]->ring->use_level(L->level_);
    }
  std::vector<Part> all;
  for (uint32_t h = 0; h < n; ++h) all.insert(all.end(), parts[h].begin(), parts[h].end());
  for (uint32_t r = 0; r < 2; ++r)
    if (!P.run_ctl[r])
      P.run_ctl[r] = std::make_unique<l0::Mem>(q().cards[r]->ctx, l0::MemKind::Host,
                                               2 * ((kMaxRunSnaps + 1) * size_t(seqs()) + kTpPfChunks) * sizeof(Control));
  // --n-gram-location ssd: each part's rows at its rows of its pass's slot (host; both cards read it)
  constexpr uint32_t kPleSlots = 2 * kTpPfChunks;
  if (q().ple && ple_chunks_.empty())
    for (uint32_t k = 0; k < kPleSlots; ++k)
      ple_chunks_.push_back(std::make_unique<l0::Mem>(q().cards[0]->ctx, l0::MemKind::Host,
                                                      size_t(model_.pf_rows) * Q4PleStage::row_bytes(d)));
  // the drafter (card 1): each run's rows inside its window of its end, staged run after run
  std::vector<uint32_t> df_from(K, 0), stage0(K, 0);
  const size_t tap_row = drafter_ ? drafter_->tap_layers().size() * size_t(d.hidden) * 2 : 0;
  if (drafter_) {
    const uint64_t w = drafter_->window();
    uint32_t at = 0;
    for (uint32_t k = 0; k < K; ++k) {
      const uint64_t end = uint64_t(base[k]) + runs[k].n;
      // a snapshot point's ring holds the window of the point
      const uint64_t to = !run_snaps[k].empty() ? run_snaps[k].front() : end;
      df_from[k] = uint32_t(to > w ? std::max<uint64_t>(base[k], to - w) : base[k]);
      stage0[k] = at;
      at += uint32_t(end - df_from[k]);
    }
    if (size_t(at) + 256 > df_staging_->size() / tap_row)
      bad("the runs' tapped rows (" + std::to_string(at) + ") exceed the drafter's staging");
  }
  P.reset_events();
  std::vector<Qwen4ExpMtpPrefill> mp(all.size());
  std::vector<Q4PfTaps> taps(all.size());
  std::array<std::array<std::vector<Q4PfRun>, 2>, kTpPfChunks> pr;
  // each part's images on each card: positions back to back in the pass's slot, rows at the part's rows
  std::vector<Q4PfMedia> pmedia(2 * all.size());
  std::vector<MediaRuns> pruns(pmedia.size());
  for (uint32_t h = 0, j = 0, pos_off = 0; h < n; ++h, pos_off = 0)
    for (const Part& t : parts[h]) {
      const PrefillRunIn& in = runs[t.k];
      use(in.slot);
      const void* ple = nullptr;
      if (q().ple) {
        uint8_t* dst = ple_chunks_[h]->as<uint8_t>() + size_t(t.row0) * Q4PleStage::row_bytes(d);
        q().ple->collect(q().ple->chunk(base[t.k], in.ids, t.pos, t.rows, dst));
        ple = dst;
      }
      Q4PfTaps* tp = nullptr;
      if (drafter_ && t.pos + t.rows > df_from[t.k]) {
        Q4PfTaps& x = taps[j];
        x.r0 = df_from[t.k] > t.pos ? df_from[t.k] - t.pos : 0;
        x.dst = df_staging_->as<uint8_t>() + (size_t(stage0[t.k]) + t.pos + x.r0 - df_from[t.k]) * tap_row;
        x.stride = uint32_t(drafter_->tap_layers().size()) * d.hidden;
        x.layers = &drafter_->tap_layers();
        tp = &x;
      }
      if (q().mtp) {   // the head's pass covers positions pos - 1 .. pos + rows - 2 (from 0 at pos 0), on card 1
        Q4TpPrefillState::Dev& D = *P.dev[1];
        Control* hc = P.run_ctl[1]->as<Control>() + 2 * j + 1;
        *hc = *q().mtp->hctl.as<Control>();
        hc->pos = t.pos == 0 ? 0 : t.pos - 1;
        hc->n_active = mtp_prefill_rows(t.pos, t.rows);
        mp[j] = {};
        mp[j].bufs = q().mtp.get();
        mp[j].R = D.mtp_R.get();
        mp[j].embed = q().mtp_bind.embed;
        mp[j].hctl = hc;
        mp[j].partials = D.mtp_part.get();
        mp[j].q16 = D.mtp_q16.get();
      }
      for (uint32_t r = 0; r < 2; ++r) {
        Q4TpPrefillState::Dev& D = *P.dev[r];
        std::memcpy(D.ids_at(h) + t.row0, in.ids + (t.pos - base[t.k]), size_t(t.rows) * 4);
        Control* c = P.run_ctl[r]->as<Control>() + 2 * j;
        *c = *q().cards[r]->ctl;
        c->pos = t.pos;
        c->n_active = t.rows;
        const Q4PfMedia* media = nullptr;
        if (D.pos3[h]) {
          const PromptMedia* pm = q().media.get();
          const bool rows = pm && !pm->rows.empty();
          if (rows && !D.rows_stage[h])
            D.rows_stage[h] = std::make_unique<l0::Mem>(q().cards[r]->ctx, l0::MemKind::Host,
                                                        size_t(model_.pf_rows) * d.hidden * 2);
          uint32_t* pos3 = D.pos3[h]->as<uint32_t>() + size_t(pos_off) * 3;
          uint16_t* stage = rows ? D.rows_stage[h]->as<uint16_t>() : nullptr;
          const size_t at = size_t(r) * all.size() + j;
          fill_chunk_media(pm, t.pos, t.rows, d.hidden, pos3, stage, t.row0, pruns[at]);
          uint32_t* const dev = D.pos3_dev[h]->as<uint32_t>() + size_t(pos_off) * 3;   // the run's, before the walk
          D.cx.copy(dev, pos3, size_t(t.pos % kMediaBlock + t.rows) * 3 * 4);
          pmedia[at] = {dev, stage ? stage + size_t(t.row0) * d.hidden : nullptr, pruns[at]};
          media = &pmedia[at];
        }
        pr[h][r].push_back({t.row0, t.pos, t.rows, &q().cards[r]->buffers, c, D.ids_at(h) + t.row0, ple,
                            q().mtp && r == 1 ? &mp[j] : nullptr, drafter_ && r == 1 ? tp : nullptr, media});
      }
      pos_off += t.pos % kMediaBlock + t.rows;
      ++j;
    }
  // the passes in flight: each a chunk of prefill_pair_tp, its Control the first part's at the pass's rows
  uint32_t pos[kTpPfChunks], C[kTpPfChunks], rest = 0;
  for (uint32_t h = 1; h < n; ++h) rest += fill[h];
  const bool ring = n >= 2 && pf_ring_staged(fill[0], rest);
  const bool defer = P.dev[0]->bcs && P.dev[1]->bcs && fill[0] >= kPfCLong;
  std::array<std::array<Q4TpChunk, 2>, kTpPfChunks> k{};
  std::array<std::array<Q4PfRing, 2>, kTpPfChunks> rv{};
  for (uint32_t h = 0; h < n; ++h) {
    pos[h] = parts[h][0].pos;
    C[h] = fill[h];
    for (uint32_t r = 0; r < 2; ++r) {
      Q4TpPrefillState::Dev& D = *P.dev[r];
      D.tp[wide][h].card = &seqs_[runs[parts[h][0].k].slot]->cards[r]->desc;   // the walk's: its first run's request's
      if (D.ring && ring) rv[h][r] = D.ring->view(h == 0, h + 1 == n, defer);
      const Q4PfRun& r0 = pr[h][r][0];
      Control* c = D.ctl_at(h);
      *c = *r0.ctl;
      c->n_active = fill[h];
      k[h][r] = {&D.cx, &D.kc, &D.s, &model_.parts[r], r0.b, c, D.ids_at(h), &D.tp[wide][h], r0.mtp,
                 D.ring && ring ? &rv[h][r] : nullptr, nullptr, r0.ple_stage};
      k[h][r].runs = pr[h][r];
    }
  }
  // each snapshot point's state into its request's shadow before the run's second part of each layer: inside a pass
  // that pass's run before (Q4TpChunk::before), at a pass's start before the pass's units (the earlier pass's parts of
  // a unit run first on each card). Only the part that starts at its run's snapshot point copies: a run split only to fit
  // a pass would copy its later state into the same shadow, after the point's (8 requests served: 12 of 31 prompts that
  // restored such a snapshot parted from their cold runs).
  struct Snap {
    uint32_t h, i;   // the second part: its pass, its place there
    uint8_t* sh;
    std::array<std::vector<std::vector<ShadowCopy>>, 2> by_unit;   // [card][unit]
  };
  std::vector<Snap> snaps;
  std::array<std::vector<int32_t>, kTpPfChunks> part_snap;
  std::array<int32_t, kTpPfChunks> pass_start_snap;
  pass_start_snap.fill(-1);
  for (uint32_t h = 0; h < n; ++h) {
    part_snap[h].assign(parts[h].size(), -1);
    for (uint32_t i = 0; i < parts[h].size(); ++i) {
      const Part* prev = i ? &parts[h][i - 1] : h ? &parts[h - 1].back() : nullptr;
      if (!prev || prev->k != parts[h][i].k) continue;
      const uint32_t k = parts[h][i].k;
      const auto it = std::find(run_snaps[k].begin(), run_snaps[k].end(), parts[h][i].pos);
      if (it == run_snaps[k].end()) continue;
      const uint32_t si = uint32_t(it - run_snaps[k].begin());
      use(runs[k].slot);
      if (!q().snap_sh[si]) q().snap_sh[si] = std::make_unique<l0::Mem>(q().cards[0]->ctx, l0::MemKind::Host, state_bytes());
      Snap sn{h, i, q().snap_sh[si]->as<uint8_t>(), {}};
      for (uint32_t r = 0; r < 2; ++r) sn.by_unit[r].resize(P.units + 1);
      for (const ShadowCopy& c : shadow_copies(parts[h][i].pos)) sn.by_unit[c.card][c.unit].push_back(c);
      const int32_t idx = int32_t(snaps.size());
      part_snap[h][i] = idx;
      if (i == 0) pass_start_snap[h] = idx;
      snaps.push_back(std::move(sn));
    }
  }
  for (uint32_t h = 0; h < n; ++h) {
    bool has_inner = false;
    for (uint32_t i = 1; i < parts[h].size(); ++i)
      if (part_snap[h][i] >= 0) has_inner = true;
    if (!has_inner) continue;
    for (uint32_t r = 0; r < 2; ++r)
      k[h][r].before = [&P, &snaps, &part_snap, h, r](uint32_t run, uint32_t l, bool ple) {
        const int32_t idx = run < part_snap[h].size() ? part_snap[h][run] : -1;
        const uint32_t u = 2 * l;
        if (idx < 0 || u >= snaps[idx].by_unit[r].size()) return;
        const Snap& x = snaps[idx];
        for (const ShadowCopy& c : x.by_unit[r][u])
          if (c.ple == ple) P.dev[r]->cx.copy(x.sh + c.at, c.dev, c.bytes);
      };
  }
  const auto before = [&](uint32_t h, uint32_t r, uint32_t u, bool ple) {
    const int32_t idx = h < kTpPfChunks ? pass_start_snap[h] : -1;
    if (idx < 0 || u >= snaps[idx].by_unit[r].size()) return;
    const Snap& m = snaps[idx];
    for (const ShadowCopy& c : m.by_unit[r][u])
      if (c.ple == ple) P.dev[r]->cx.copy(m.sh + c.at, c.dev, c.bytes);
  };
  const uint32_t ys = (pf_yield_ && layer_slice_ < model_.desc.layers) ? layer_slice_ : 0u;
  std::function<void()> on_yield;
  bool yield_more = true;
  if (ys > 0) {
    on_yield = [&] {
      if (!yield_more || !pf_yield_) return;
      for (uint32_t r = 0; r < 2; ++r)
        if (!P.dev[r]->cx.wait_for(tmo)) {
          fail("card " + std::to_string(r) + "'s prefill slice did not finish within " +
               std::to_string(opt_.timeout_ms) + " ms");
        }
      const uint64_t s_ser = bound_serial_;
      const uint32_t s_seq = bound_seq_;
      const uint32_t s_cur = seq_;
      bound_serial_ = 0;
      in_prefill_yield_ = true;
      running.unlock();
      struct Relock {
        std::unique_lock<std::recursive_mutex>& lk;
        bool& yielding;
        uint64_t& ser;
        uint32_t& bseq;
        uint32_t& cur;
        uint64_t os;
        uint32_t ob;
        uint32_t oc;
        ~Relock() {
          lk.lock();
          yielding = false;
          ser = os;
          bseq = ob;
          cur = oc;
        }
      } guard{running, in_prefill_yield_, bound_serial_, bound_seq_, seq_, s_ser, s_seq, s_cur};
      yield_more = pf_yield_();
    };
  }
  const bool at_start = std::any_of(pass_start_snap.begin(), pass_start_snap.begin() + n,
                                    [](int32_t idx) { return idx >= 0; });
  try {
    prefill_pair_tp(model_, k, pos, C, n,
                    at_start ? std::optional<std::function_ref<void(uint32_t, uint32_t, uint32_t, bool)>>(before)
                             : std::nullopt,
                    ys, on_yield);
  } catch (...) {   // a walk's own error (a missing binary, a shape check): release what waits, then throw
    q().broken = true;
    if (!P.settle()) fail("prefill queues did not drain after walk failure");
    throw;
  }
  for (uint32_t r = 0; r < 2; ++r)
    if (!P.dev[r]->cx.wait_for(tmo)) {
      if (!P.settle()) fail("prefill queues did not drain after timeout");
      fail("card " + std::to_string(r) + "'s prefill of " + std::to_string(K) + " runs (" + std::to_string(total) +
           " rows) did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
    }
  moe_counts_flush();
  for (uint32_t r = 0; r < 2; ++r) {
    auto& D = P.dev[r];
    if (D->lend) {
      const bool any_last = std::any_of(runs.begin(), runs.end(), [](const PrefillRunIn& x) { return x.last; });
      const bool changed = D->lend->retarget_routes(D->s, q().cards[r]->desc, D->tp[wide][n - 1].rows, C[n - 1], any_last ? 384u : 128u);
      if (D->ring) replan_levels(*D->lend, *D->ring);
      if (changed) {
        for (const std::unique_ptr<Seq>& sq : seqs_)
          if (sq->cpu) sq->cpu->set_rows(r, D->lend->rows());
      }
    }
  }
  // each run's tapped rows into its session's ring: card 1's staged rows into card 0's finished pass scratch by card
  // 1's copy engine, then at prefill width there (the rows the heads read are not touched), else 8 rows a replay
  if (drafter_) {
    Q4TpPrefillState::Dev& D = *P.dev[0];
    uint8_t* const local = D.s.xg.as<uint8_t>();
    const size_t ring_at = state_snapshot_bytes(d, mtp());   // the drafter's ring in a shadow
    const uint64_t w = drafter_->window();
    for (uint32_t kk = 0; kk < K; ++kk) {
      const uint32_t end = base[kk] + runs[kk].n;
      use(runs[kk].slot);
      const auto df = df_use();
      const auto project = [&](uint32_t from, uint32_t to) {
        const uint32_t rows = to > from ? to - from : 0;
        if (rows == 0) return;
        flush_projection();
        if (prefill_sizes(q().cards[0]->desc, max_len_, D.tp[wide][0].rows).xg < size_t(prefill::pad256(rows)) * tap_row)
          bad("the pass scratch holds fewer than the drafter's tapped rows");
        const uint8_t* staging = df_staging_->as<uint8_t>() + (size_t(stage0[kk]) + from - df_from[kk]) * tap_row;
        if (ze_command_list_handle_t b = P.dev[1]->bcs) {
          ZE_CHECK(zeCommandListAppendMemoryCopy(b, local, staging, size_t(rows) * tap_row, nullptr, 0, nullptr));
          if (zeCommandListHostSynchronize(b, tmo) != ZE_RESULT_SUCCESS)
            fail("card 1's copy of the drafter's taps did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
        } else {
          q().cards[0]->imm.copy(local, staging, size_t(rows) * tap_row);
        }
        if (!q4_project_wide(*drafter_, D.cx, D.kc, D.s, q().cards[0]->desc, max_len_, D.tp[wide][0].rows, local,
                             from, rows)) {
          drafter_project(local, from, rows);
          return;
        }
        if (!D.cx.wait_for(tmo))
          fail("card 0's drafter projection at " + std::to_string(from) + " did not finish within " +
               std::to_string(opt_.timeout_ms) + " ms");
      };
      uint32_t cur = df_from[kk];
      for (uint32_t si = 0; si < run_snaps[kk].size(); ++si) {
        const uint32_t sp = run_snaps[kk][si];
        project(std::max(cur, sp > w ? uint32_t(sp - w) : 0u), sp);
        flush_projection();
        drafter_->save_ring(q().cards[0]->imm, q().snap_sh[si]->as<uint8_t>() + ring_at);
        cur = sp;
      }
      project(std::max({df_from[kk], cur, end > w ? uint32_t(end - w) : 0u}), end);
    }
  }
  for (uint32_t kk = 0; kk < K; ++kk)
    if (!run_snaps[kk].empty()) {
      use(runs[kk].slot);
      q().snap_count = uint32_t(run_snaps[kk].size());
      for (uint32_t si = 0; si < run_snaps[kk].size(); ++si) q().snap_at[si] = run_snaps[kk][si];
    }
  for (uint32_t j = 0; j < all.size() && q().mtp; ++j) {   // the head's Control as the run's last part left it
    use(runs[all[j].k].slot);
    q().mtp->hctl.as<Control>()->pos = mp[j].hctl->pos;
    q().mtp->hctl.as<Control>()->n_active = mp[j].hctl->n_active;
  }
  std::vector<std::pair<uint32_t, uint32_t>> last_at(K);   // each run's last part: its pass, its last row there
  for (uint32_t h = 0; h < n; ++h)
    for (const Part& t : parts[h]) last_at[t.k] = {h, t.row0 + t.rows - 1};
  pass_w_ = wide;
  for (uint32_t kk = 0; kk < K; ++kk) {
    const PrefillRunIn& in = runs[kk];
    use(in.slot);
    if (q().ple) q().ple->note(base[kk], in.ids, in.n);
    const uint32_t end = base[kk] + in.n;
    if (in.last) {
      pass_heads_.push_back({in.slot, last_at[kk].first, last_at[kk].second, end});
    } else {   // where prefill()'s head leaves the request
      for (auto& c : q().cards) {
        c->ctl->pos = end;
        c->ctl->n_active = 1;
      }
    }
  }
  if (pass_heads_.empty())   // no head reads the scratch: lend it to the tier
    for (auto& D : P.dev)
      if (D->lend) D->lend->fill();
}

void Qwen4ExpTpEngine::prefill_head(uint32_t slot) {
  const auto it = std::find_if(pass_heads_.begin(), pass_heads_.end(), [&](const PassHead& h) { return h.slot == slot; });
  if (it == pass_heads_.end())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpTpEngine::prefill_head: slot " + std::to_string(slot) +
                             " has no ending run in the last call");
  const PassHead h = *it;
  pass_heads_.erase(it);
  if (h.row == kHeadRan) return;   // prefill() ran it
  const struct Bound {
    uint64_t serial;
    uint32_t seq;
    ~Bound() {
      bound_serial_ = serial;
      bound_seq_ = seq;
    }
  } was{bound_serial_, bound_seq_};
  bound_serial_ = serial_;
  bound_seq_ = slot;
  const std::lock_guard running(run_mu_);
  Q4TpPrefillState& P = *pf_;
  for (auto& c : q().cards) {   // the head reads and writes the card's Control (device memory): the host's in
    c->ctl->pos = h.end - 1;
    c->ctl->n_active = 1;
    c->imm.copy(c->buffers.control.ptr(), c->ctl_host.ptr(), sizeof(Control));
  }
  const uint32_t last_slot = (P.units - 1) & 1u;
  for (uint32_t r = 0; r < 2; ++r) {
    Q4TpPrefillState::Dev& D = *P.dev[r];
    const Q4TpPrefill& t = D.tp[pass_w_][h.pass];
    // with the MTP head its pass left the run's last R row in the head's hh row 0
    const void* R_last = q().mtp && r == 1 ? q().mtp->hh_row(0) : nullptr;
    prefill_head_tp(D.cx, D.kc, D.s, model_, model_.parts[r], q().cards[r]->buffers, h.row, t.fold[last_slot], t.rows,
                    r, q().cards[r]->desc, t.H, t.inj, R_last);
  }
  for (uint32_t r = 0; r < 2; ++r)
    if (!P.dev[r]->cx.wait_for(P.timeout_ns)) {
      if (!P.settle()) fail("prefill queues did not drain after head timeout");
      fail("card " + std::to_string(r) + "'s prefill head of request " + std::to_string(slot) +
           " did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
    }
  for (auto& c : q().cards) {   // its outputs (the head's ids and values, the crossing state) back
    c->imm.copy(c->ctl_host.ptr(), c->buffers.control.ptr(), sizeof(Control));
    c->imm.copy(c->state_host.ptr(), c->state.ptr(), c->state.size());
  }
  merge_heads();
  if (pass_heads_.empty())
    for (auto& D : P.dev)
      if (D->lend) D->lend->fill();
}

}  // namespace runtime::qwen4exp
