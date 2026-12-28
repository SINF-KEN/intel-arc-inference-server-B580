#include "runtime/qwen4exp/qwen4exp_prefill.h"
#include "runtime/qwen4exp/qwen4exp_host_prefill.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <optional>
#include <span>
#include <tuple>
#include <utility>
#include <cstddef>
#include <cstdlib>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/prefill/pf_kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "kernels/tp_kernels.h"
#include "l0/cmdlist.h"
#include "l0/error.h"
#include "loader/qwen4exp_layout.h"
#include "runtime/control.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/gemm.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/qwen4exp/qwen4exp_prefill_gdn.h"
#include "runtime/tap_drafter.h"
#include "runtime/tp_protocol.h"

// qwen4exp_prefill.cc - Qwen3.8-Flash-Next's prefill chunk on one device (qwen4exp_prefill.h has the walk in one
// table). Every binding site names the kernel it honours; argument orders are each __kernel's, in
// src/kernels/qwen4exp/{q4_pf_moe,q4_pf_attn,q4_pf_ple,q4_hc,q4_qsa,q4_ple,q4_moe}.cl and the reused sources
// (prefill/pf_embed.cl, pf_gemv_bf16.cl, pf_dequant_slab.cl, pf_attn_prep.cl, pf_attn.cl, pf_flash_attn.cl,
// pf_gemm.cl, pf_moe_gemm.cl, slab_dequant_int4.cl, slab_bf16.cl).
namespace runtime::qwen4exp {
namespace {

namespace kq = kernels::qwen4exp;
using kq::HcSrc;
using prefill::arg_val;
using prefill::Phase;
using prefill::PtrArg;

// The constants qwen4exp_sizes.h spells device-free, held to the kernels' host mirror here.
static_assert(kPfC == kq::kPfC && kPfCWide == kq::kPfCWide && kPfCMax == kq::kPfCMax && kPfTm == kq::kPfTm && kPfSlab == kq::kPfSlab &&
                  kPfBatchBytes == kq::kPfBatchBytes,
              "runtime/qwen4exp/qwen4exp_sizes.h and kernels/qwen4exp_kernels.h disagree on the prefill chunk");
static_assert(kq::kPfTm == kernels::pf_moe::kTileM, "the grouped GEMM's tile is pf_moe_gemm's TM");
static_assert(kq::kPfSlab == kernels::kPfSlabWidth, "a whole slab is pf_gemm's 1024 columns");
static_assert(kRouteWords == kq::route::kWords && kListRow == kq::kListRow && kCountWord == kq::kCountWord &&
                  kListPacked == kq::kTopBlocks,
              "the route / selection rows moved");
static_assert(kPfDenseLast + 1 == kq::kTopBlocks * kq::kBlock + 3, "the dense range is the rows seeing <= 2051 positions");
static_assert(offsetof(Control, pos) == kernels::ctrl_index::kPos * 4 &&
                  offsetof(Control, n_active) == kernels::ctrl_index::kNActive * 4,
              "runtime::Control and CTRL_DEFINES disagree");

void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::prefill_chunk: " + what);
}
uint8_t* at(const l0::Mem& m, size_t off) { return static_cast<uint8_t*>(m.ptr()) + off; }

// B70_MOE_COUNTS=<file> (a diagnostic): every MoE block's routed experts' row counts, card 0's (one card's), as the
// sort left them in its header - each a record of u32 {layer, the walk's first position, its rows, experts} and the
// counts - appended to <file> once the call's lists have drained (moe_counts_flush). tools/probe/moe_routing.py reads it.
struct MoeCounts {
  const char* path = std::getenv("B70_MOE_COUNTS");
  ze_context_handle_t ctx = nullptr;
  uint32_t* buf = nullptr;   // host memory: the records the lists write
  size_t cap = size_t(1) << 22, used = 0;   // u32 words
};
MoeCounts& moe_counts() {
  static MoeCounts m;
  return m;
}
constexpr uint32_t kHdrCount = 4;   // pf_moe_sort_mw.cl's H_COUNT: expert e's rows at hdr[4 + e]

class Walk {
 public:
  Walk(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
       const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t pos, uint32_t C, const l0::Mem* injected,
       const Qwen4ExpMtpPrefill* mtp, const Control* ctl, const uint32_t* ids, const Q4TpPrefill* tp,
       const Q4PfRing* ring, const Q4PfTaps* taps = nullptr,
       Q4PleRows ple_stage = {}, bool rsplit = false, uint32_t rows = 0, const Q4PfMedia* media = nullptr)
      : media_(media), cx_(cx), kc_(kc), s_(s), m_(m), part_(part), d_(m.desc), c_(tp ? *tp->card : m.desc), bp_(&b), pos_(pos), C_(C),
        injected_(injected), dense_(pf_dense_rows(pos, C)), mtp_(mtp), ctl_(ctl),
        ids_(ids), tp_(tp), ring_(ring), taps_(taps), ple_stage_(ple_stage), split_(tp && tp_split_rows(pos, C)),
        ctrl_(ctl), rows_(C),
        R_(tp && tp->rows ? tp->rows : rows ? rows : s.rows),
        SR_((!mtp && !taps && C <= kPfCShort) ? std::min(R_, kPfCShort) : R_),
        wide_(C > kPfC), rsplit_(tp && rsplit),
        r0_(rsplit_ && tp->rank == 1 ? tp_rows_cut(C) : 0),
        mine_(!rsplit_ ? C : tp->rank == 1 ? C - tp_rows_cut(C) : tp_rows_cut(C)), i8_sums_(tp && tp_i8_sums(d_, C)) {}

  HostPrefill* host = nullptr;

  void run() {
    begin();
    for (uint32_t l = part_.first; l < part_.end; ++l) {
      layer(l);
      if (yield_every_ && on_yield_ && l + 1 < part_.end && (l - part_.first + 1) % yield_every_ == 0)
        on_yield_();
    }
    end();
  }

  // A pass (prefill_pass, or a pass a chunk of prefill_pair_tp): its runs; the chunk's state is the
  // first run's, its rows the pass's. Under tp the indexer is not split by rows (each run selects its own rows).
  void set_runs(std::span<const Q4PfRun> runs, const std::function<void(uint32_t, uint32_t, bool)>& before) {
    runs_ = runs;
    before_ = before;
    split_ = false;
    const bool fits_short = !mtp_ && rows_ <= kPfCShort &&
                            std::all_of(runs.begin(), runs.end(), [](const Q4PfRun& r) {
                              return !r.taps && r.row0 + ((r.C + 7u) & ~7u) <= kPfCShort;
                            });
    SR_ = fits_short ? std::min(R_, kPfCShort) : R_;
  }
  void set_yield(uint32_t every, const std::function<void()>& fn) {
    yield_every_ = every;
    on_yield_ = fn;
  }
  // `fn` once (a chunk), or once a run (a pass) with the run's state, rows and first row selected - each run's after
  // prefill_pass's `before` for run h, layer `l` (the head's pass: the layers' count) and `ple` (the PLE prologue)
  template <class F>
  void run_each(F&& fn, uint32_t l, bool ple = false) {
    if (runs_.empty()) return fn();
    const auto was = std::tuple{bp_, pos_, C_, dense_, ctl_, ids_, ple_stage_, mtp_, rows_, media_};
    for (uint32_t h = 0; h < runs_.size(); ++h) {
      const Q4PfRun& r = runs_[h];
      if (before_) before_(h, l, ple);
      bp_ = r.b;
      pos_ = r.pos;
      C_ = r.C;
      dense_ = pf_dense_rows(r.pos, r.C);
      ctrl_ = ctl_ = r.ctl;
      ids_ = r.ids;
      ple_stage_ = r.ple_stage;
      mtp_ = r.mtp;
      rows_ = r.C;
      media_ = r.media;
      ro_ = r.row0;
      fn();
    }
    std::tie(bp_, pos_, C_, dense_, ctl_, ids_, ple_stage_, mtp_, rows_, media_) = was;
    ctrl_ = ctl_;
    ro_ = 0;
  }
  // `m`'s rows from the run's first row of the pass (row pitch `row` bytes; the chunk's from row 0)
  uint8_t* run_rows(const l0::Mem& m, size_t row) const { return at(m, size_t(ro_) * row); }
  uint8_t* idx_q_() const { return run_rows(s_.idx_q, size_t(d_.idx_heads) * d_.idx_dim * 4); }

  void begin() {
    check();
    ring_begin();
    // pf_embed_gather(ids, embed, resid, m_count) - grid (1, C): the rows into x; layer 0's combine _E repeats them
    // (tp: both cards gather their rows from the one table in host RAM)
    launch(kc_(kq::pf_embed_variant(sh()), "pf_embed_gather"), 1, C_, 1,
           {PtrArg(ids_), PtrArg(tp_ ? tp_->embed : part_.embed->ptr()), PtrArg(x_()), arg_val(C_)});
    inject_rows(0, C_);
    src_ = HcSrc::Embed;
  }
  void end() {
    if (mtp_) mtp_pass();
    if (!runs_.empty()) return;
    const size_t want =
        tp_ ? prefill_device_launches(c_, model::Q4Placement::one(c_), 0, pos_, C_, false, false, false)
            : prefill_device_launches(d_, b().placement, part_.device, pos_, C_, injected_ != nullptr, mtp_ != nullptr) +
                  taps_here();
    const size_t expected = want - resident_launches();
    require(n_ == expected, "device " + std::to_string(part_.device) + "'s chunk at " + std::to_string(pos_) + " (" +
                            std::to_string(C_) + " rows) appended " + std::to_string(n_) + " launches, not the " +
                            std::to_string(expected) + " runtime::qwen4exp::prefill_device_launches gives");
  }

  // a tensor-parallel card's chunk a unit at a time (prefill_pair_tp): tp_begin, then for each
  // unit u < 2 x layers tp_unit(u) - its body, ending in this card's copy and sent(rank, u) (a QSA mixer under the
  // indexer's row split stops after the attention prep: tp_rest, once the peer's selection rows' copy is appended,
  // runs the rest) - and, once the peer's unit u is appended too, tp_wait() (the wait for sent(1 - rank, u)); tp_end
  // checks the launch count.
  void tp_begin() {
    check();
    ring_begin();
    // the split: this card's rows only (the peer's x rows land here from its first gated residual on)
    launch(kc_(kq::pf_embed_variant(sh()), "pf_embed_gather"), 1, mine_, 1,
           {PtrArg(ids_ + r0_), PtrArg(tp_->embed), PtrArg(xo_()), arg_val(mine_)});
    // the rotation mailbox starts empty: a chunk whose block crossed on the copy engine leaves words in it past its
    // routed rows. The peer's first word of this chunk follows its wait for this card's first crossing
    if (tp_->rot_box && !rot_split_) cx_.zero(tp_->rot_box, size_t(pf_tiles(d_, C_)) * kPfTm * 64 * 4);
    inject_rows(r0_, r0_ + mine_);
    src_ = HcSrc::Embed;
  }
  void tp_unit(uint32_t u) {
    tp_unit_gated(u, true);
    tp_unit_block(u);
  }
  // its two halves over every row: [the PLE prologue,] the gated residual into the chunk's own x rows, then the block.
  // `whole`: the block follows at once. Between two stages the other chunks' launches write the slab buffer, so the
  // router's slab is laid out ahead (relay_) for a whole unit only
  void tp_unit_gated(uint32_t u, bool whole = false) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    if (u % 2 == 0) {   // the mixer: [the PLE prologue], the attn side's gated residual, GDN or QSA, out / o_proj
      require(L.hc_attn && L.hc_mlp && loaded_mlp(L), "layer " + std::to_string(l) + " is not fully loaded");
      if (l == d_.ple_layer) ple(L);
      hc(*L.hc_attn, true, fin_ops(l, false));
      if (tapped() && kq::taps_at_read(sh()) && l > 0) tap(l - 1);   // layer l - 1's tap: this read
    } else {   // the MLP side's gated residual
      if (whole && !d_.dense()) relay_ = L.router.get();
      hc(*L.hc_mlp, true, fin_ops(l, true));
    }
  }
  void tp_unit_block(uint32_t u) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    if (u % 2 == 0) {
      if (d_.is_qsa(l))
        qsa(l, L);
      else
        gdn(l, L);
    } else if (rot_split_ && d_.forms.int3(l)) {
      moe_up(l, L);
    } else {   // the MoE (or a dense model's MLP)
      ffn(l, L);
      pending_layer_ = int(l);
    }
  }
  // The gated residuals split by rows (rsplit_; prefill_pair_tp): unit u in three stages. tp_pre: at the PLE layer this
  // card's fold of its rows, then card 0's last kTpPleHalo residual rows to card 1. tp_hc: [the PLE block over this
  // card's PLE rows (Q4TpPrefill::pctl) - the gather and key||value projection (neither reads H) while those rows
  // cross, card 1's wait for them, the gate / conv / ring, then card 1's conv ring to card 0,] the gated residual over
  // this card's rows, then their x (or a||b's rows of it) to the peer. tp_block: the wait for the peer's rows, [card 0's
  // copy of card 1's conv ring,] then the mixer or the MoE over every row (its crossing: the peer's rows of the partial).
  void tp_pre(uint32_t u) {
    if (u % 2 || u / 2 != d_.ple_layer) return;
    if (src_ != HcSrc::None) {
      require(src_ == moe_src(), "the PLE prologue follows a MoE block");
      combine(src_, false, nullptr);   // _S2_NN over this card's rows
      src_ = HcSrc::None;
    }
    if (tp_->rank == 0) {   // the residual rows card 1's PLE rows start with (tp_ple_first)
      const size_t at = size_t(tp_ple_first(C_)) * d_.hc_n() * 2;
      send_rows(static_cast<uint8_t*>(H_()) + at, static_cast<uint8_t*>(tp_->peer_H) + at,
                size_t(kTpPleHalo) * d_.hc_n() * 2, 12, u);
    }
  }
  void tp_hc(uint32_t u) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    if (u % 2 == 0) {
      require(L.hc_attn && L.hc_mlp && L.router && ((L.gate_up && L.down) || L.expert_row) && L.shared,
              "layer " + std::to_string(l) + " is not fully loaded");
      if (l == d_.ple_layer) {   // tp_pre combined: nothing pending, no runs under the split
        require(bool(L.ple), "the PLE layer holds no PLE block");
        ple_kv(L);
        // card 1: card 0's rows have landed; card 0: they have left, as the conv adds to them in place
        arrived(row_at(14, u));
        ple_mix(L);
        if (tp_->rank == 1)   // the ring now holds card 1's rows (the chunk's last): to card 0 (tp_block)
          send_rows(b().ple_conv_ring(), tp_->peer_ple_ring, ple_ring_bytes(), 20, u);
      }
      const uint32_t ops = fin_ops(l, false);
      const bool ab = !d_.is_qsa(l) && (ops & prefill::kQ4MixerX);   // a||b below
      if (ab) relay_ = L.gdn_ab.get();
      hc_mix(*L.hc_attn, true, ops);
      if (ab) {
        ab_ = xat(tp_ab_at(d_, R_, C_, tp_->rank));
        tiled_gemm(*L.gdn_ab, reinterpret_cast<float*>(ab_ + r0_ * size_t(kq::kPfAbPitch) * 4), xo_(), mine_);
      }
      if (ops) fin_operands(ops);
      // layer l - 1's tap: this read, this card's rows (tap_span)
      if (tapped() && kq::taps_at_read(sh()) && l > 0) tap(l - 1);
    } else {
      if (!d_.dense()) relay_ = L.router.get();
      hc(*L.hc_mlp, true, fin_ops(l, true));
    }
    // x's rows, and the int8 operands the fin's fp32 rows made of them (fin_operands), to the peer. Where qkv||z reads
    // those operands, a||b alone reads a GDN layer's bf16 x: this card ran it over its rows, for both cards' heads, and
    // sends a||b's rows in x's place (1 KiB a row for x's 2 x hidden bytes). It runs right after the fin's GEMM, before
    // the operands: both GEMMs run in 256 registers and pf_quant_had in 128, and the card drains to switch between the
    // two, for longer while its rows cross to the peer. A MoE block whose experts, the shared one too, read those
    // operands reads no bf16 x at all (each card routes its own rows): it does not cross
    std::vector<Piece> x;
    if (u % 2 == 0 && !d_.is_qsa(l) && (fin_ops(l, false) & prefill::kQ4MixerX)) {
      const size_t row = size_t(kq::kPfAbPitch) * 4, at = r0_ * row;
      x.push_back({ab_ + at, static_cast<uint8_t*>(tp_->peer_x) + tp_ab_at(d_, R_, C_, 1 - tp_->rank) + at, mine_ * row});
    } else if (!(u % 2 && moe_reads_i8(l))) {
      x.push_back({xo_(), static_cast<uint8_t*>(tp_->peer_x) + size_t(r0_) * d_.hidden * 2, size_t(mine_) * d_.hidden * 2});
    }
    fin_pieces(fin_ops(l, u % 2), x);
    send_rows(x, 8, u);
    if (u % 2 && !d_.dense()) {   // the router over this card's rows while their x crosses, then their route rows
      route(l, L, xo_(), mine_, r0_);
      send_rows(route_at(l, r0_), static_cast<uint8_t*>(tp_->peer_routes) + size_t(r0_) * kRouteWords * 4,
                size_t(mine_) * kRouteWords * 4, 16, u);
    }
  }
  // An int3 layer's MoE block in two parts (prefill_pair_tp, `on` for every chunk of the set): the unit's block runs it
  // up to the SwiGLU rows and sends this card's half of the rotation block across the cut on the copy engine (moe_up);
  // tp_finish, the other chunks' parts later, waits for the peer's half and runs the rotation, the down and the combine.
  void split_rotation(bool on) { rot_split_ = on; }
  void tp_finish(uint32_t u) {
    if (!rot_split_ || !d_.forms.int3(u / 2)) return;
    const uint32_t r = tp_->rank;
    arrived(row_at(14 + 1 - r, u));
    arrived(row_at(14 + r, u));   // its own words have left: the next chunk's part writes over them
    moe(u / 2, part_.layer(u / 2), MoePart::Down);
    pending_layer_ = int(u / 2);
  }
  void tp_block(uint32_t u) {
    const uint32_t l = u / 2;
    const loader::Q4Layer& L = part_.layer(l);
    arrived(row_at(10 + 1 - tp_->rank, u));
    ring_feed();   // the read ahead's next piece beside the block, before its crossing
    if (u % 2 && !d_.dense()) {   // the peer's route rows: from this chunk's landing rows into the layer's
      arrived(row_at(18 + 1 - tp_->rank, u));
      arrived(row_at(18 + tp_->rank, u));   // its own have left: the next chunk's router writes over them
      const uint32_t p0 = tp_->rank == 1 ? 0 : mine_, pn = C_ - mine_;
      cx_.copy(route_at(l, p0), static_cast<const uint8_t*>(tp_->routes) + size_t(p0) * kRouteWords * 4,
               size_t(pn) * kRouteWords * 4);
      routed_ = true;
    }
    if (u == 2 * d_.ple_layer) {
      // card 1's PLE conv ring: over the one card 0's ring launch wrote; card 1 waits until it has left, as the next
      // chunk's ring launch writes over it
      arrived(row_at(22 + 1, u));
      if (tp_->rank == 0) cx_.copy(b().ple_conv_ring(), tp_->ple_ring, ple_ring_bytes());
    }
    if (u % 2 == 0) {
      if (d_.is_qsa(l))
        qsa(l, L);
      else
        gdn(l, L);
    } else if (rot_split_ && d_.forms.int3(l)) {
      moe_up(l, L);
    } else {
      moe(l, L);
      pending_layer_ = int(l);
    }
  }
  // Rows of this chunk to the peer: ready (row + rank) after this card's work so far, the copy on the copy-engine list,
  // sent (row + 2 + rank) - the peer waits for that (arrived(row_at(row + 2 + rank, u))). This card waits for it too
  // before it writes over rows that no later crossing of the peer's vouches for: the copy runs beside its launches and
  // can start late, behind the read ahead's pieces. The x rows (8) need no such wait: this card's next x follows the
  // peer's partial of the block that read them.
  void send_rows(const void* src, void* dst, size_t bytes, uint32_t row, uint32_t u) {
    const uint32_t r = tp_->rank;
    const uint32_t sent = row_at(row + 2 + r, u);
    if (tp_->bcs) {
      ze_event_handle_t ready = signalled(row_at(row + r, u));
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, dst, src, bytes, tp_->ev->handle(sent), 1, &ready));
      left(sent, row != 8);
    } else {
      cx_.copy(dst, src, bytes);
      cx_.signal(tp_->ev->handle(sent));
    }
  }
  // Several pieces under one ready / sent pair: the copies after ready, sent behind a barrier after the last
  struct Piece {
    const void* src;
    void* dst;
    size_t bytes;
  };
  void send_rows(const std::vector<Piece>& ps, uint32_t row, uint32_t u) {
    if (ps.size() == 1) return send_rows(ps[0].src, ps[0].dst, ps[0].bytes, row, u);
    send_pieces(ps, row_at(row + tp_->rank, u), row_at(row + 2 + tp_->rank, u));
  }
  void send_pieces(const std::vector<Piece>& ps, uint32_t ready_at, uint32_t sent) {
    if (tp_->bcs) {
      ze_event_handle_t ready = signalled(ready_at);
      for (const Piece& p : ps)
        ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, p.dst, p.src, p.bytes, nullptr, 1, &ready));
      ZE_CHECK(zeCommandListAppendBarrier(tp_->bcs, tp_->ev->handle(sent), 0, nullptr));
      left(sent);
    } else {
      for (const Piece& p : ps) cx_.copy(p.dst, p.src, p.bytes);
      cx_.signal(tp_->ev->handle(sent));
    }
  }
  uint32_t row_at(uint32_t row, uint32_t u) const { return tp_->ev_off + row * tp_->units + u; }
  // Over the copy engine a card's compute list waits for the rows by a word in its own memory (l0::SyncEventPool::arrivals:
  // left, arrived); the copy list waits for this card's work by the event
  bool words() const { return tp_->bcs && tp_->ev->has_arrivals(); }
  ze_event_handle_t signalled(uint32_t at) {   // once this card's work so far has ended
    ze_event_handle_t e = tp_->ev->handle(at);
    cx_.signal(e);
    return e;
  }
  void left(uint32_t at, bool own = false) {   // own: this card waits for it too (send_rows)
    if (!words()) return;
    tp_->ev->arrive(tp_->bcs, 1 - tp_->rank, at);
    if (own) tp_->ev->arrive(tp_->bcs, tp_->rank, at);
  }
  void arrived(uint32_t at) {
    if (words()) cx_.wait_arrival(*tp_->ev, tp_->rank, at);
    else cx_.wait_event(tp_->ev->handle(at));
  }
  // The row split's second part (prefill_pair_tp, after both cards' tp_unit(u)): the unit's attention and o_proj, with
  // the wait for the peer's selection rows. Over the copy engine the rows this card selected attend before that wait:
  // a row's attention reads its own selection row alone, so the card computes while the peer's rows cross. Nothing when
  // the unit was not a split QSA mixer.
  void tp_rest() {
    if (!attend_) return;
    attend_ = false;
    const uint32_t l = unit_ / 2;
    if (!tp_->bcs) {
      arrived(row_at(4 + 1 - tp_->rank, unit_));
      attend(l);
      return;
    }
    const auto [r0, r1] = tp_selected_rows(C_, tp_->rank);
    const auto [p0, p1] = tp_selected_rows(C_, 1 - tp_->rank);
    attend_dense(l);
    attend_sparse(l, r0, r1);
    arrived(row_at(4 + 1 - tp_->rank, unit_));
    // the peer's rows landed as their blocks: q4_qsa_unpack(list, pos0, rows) in place
    launch(kc_(kq::pf_qsa_variant(R_, false, sh()), "q4_qsa_unpack"), 1, p1 - p0, 1,
           {PtrArg(static_cast<uint8_t*>(lists_(d_.qsa_before(l))) + size_t(p0) * kListRow * 4), arg_val(pos_ + p0),
            arg_val(p1 - p0)});
    attend_sparse(l, p0, p1);
    prefill::profile_wait(cx_, Phase::kAttnFlash);
    attend_out(l);
  }
  void tp_wait() {
    const uint32_t u = unit_ - 1, r = tp_->rank;
    arrived(row_at(1 - r, u));
    fold_ = tp_->fold[u & 1u];
    if (i8_sums_) add_halves(u);
  }
  void tp_end() {
    if (mtp_) mtp_pass();   // the head's pass on its card, after the last unit's crossing landed
    if (!runs_.empty()) return;
    const size_t want =
        prefill_device_launches(c_, model::Q4Placement::one(c_), 0, pos_, C_, false, false, false) + packed_launches() +
        (mtp_ ? mtp_prefill_launches(d_, pos_, C_) : 0) + taps_here() + tp_i8_sum_launches(d_, C_) +
        rot_split_launches() - rot_gather_launches() -
        resident_launches();
    require(unit_ == tp_->units && n_ == want, "card " + std::to_string(tp_->rank) + "'s chunk at " +
                                                   std::to_string(pos_) + " appended " + std::to_string(n_) +
                                                   " launches, not the " + std::to_string(want) + " it plans");
  }

 private:
  // the indexer split by rows over the copy engine: q4_qsa_pack, q4_qsa_unpack and the attention's second launch each
  // QSA layer
  size_t packed_launches() const { return tp_->bcs ? tp_packed_launches(d_, pos_, C_) : 0; }
  // an int3 layer's MoE block in two parts launches its SwiGLU rows' rotation twice
  size_t rot_split_launches() const {
    size_t n = 0;
    for (uint32_t l = 0; rot_split_ && l < d_.layers; ++l) n += d_.forms.int3(l) ? 1 : 0;
    return n;
  }
  // the bf16 pass's routed gather that rotates the rows it copies (an int3 layer's), where the build holds one: it reads
  // x itself, one launch for q4_rot_x and the gather. Empty: the two launches
  std::string rot_gather() const {
    const std::string v = kq::pf_moe_variant(sh()) + "_ROT";
    return !kq::pf_moe_i8(c_) && std::filesystem::exists(kernels::path(v)) ? v : "";
  }
  size_t rot_gather_launches() const {
    size_t n = 0;
    if (!rot_gather().empty())
      for (uint32_t l = 0; l < d_.layers; ++l) n += d_.forms.int3(l) ? 1 : 0;
    return n;
  }
  // the slab launches the slabs made at load (the mixers', the hyper-connections') take out of the planned count
  size_t resident_launches() const {
    return (part_.mixer_slab ? mixer_slab_plan(c_, part_.first, part_.end, C_).launches : 0) +
           (part_.hc_slab ? hc_resident_launches(c_, part_.first, part_.end, rows_ > prefill::kPfSmallMaxRows || rsplit_,
                                                 part_.hc_slabs_int8, rows_ <= kPfShortRows)
                          : 0);
  }
  // the layer walk's gated residuals read the slabs made at load: where they exist, on the up-mix GEMM's path; the
  // int8 pass's up linear (hc_slabs_int8) at every row count, so a row rounds alike in a chunk of any length
  bool hc_resident() const {
    return part_.hc_slab && (rows_ > prefill::kPfSmallMaxRows || rsplit_ || part_.hc_slabs_int8);
  }
  void check() {
    require(C_ > 0 && C_ <= R_, "C = " + std::to_string(C_) + " is outside (0, the scratch's " + std::to_string(R_) + " rows]");
    require(!runs_.empty() || size_t(pos_) + C_ <= b().max_len, "pos + C exceeds max_len");   // a pass: each run's
    // The descriptor's shape set (shapes_of matched its widths) and what every set's binaries bake besides.
    require(kq::shapes_of(d_) != nullptr, d_.name + "'s widths are no built shape set (kernels::qwen4exp::kShapeSets)");
    require(d_.head_dim == kq::kHd && d_.gdn_head == kq::kGdnHd &&
                d_.rope_dims == kq::kRopeDims && d_.conv_taps == kq::kConvTaps,
            "the descriptor is not its shape set's (" + d_.name + "); the kernels bake it");
    require(runs_.empty() ? (media_ != nullptr) == kq::shapes_of(d_)->mrope
                           : std::ranges::all_of(runs_, [&](const Q4PfRun& r) { return (r.media != nullptr) == kq::shapes_of(d_)->mrope; }),
            "a chunk of " + d_.name + " " + (kq::shapes_of(d_)->mrope ? "without its rotary positions (Q4PfMedia)" : "with images: its binaries take none"));
    require(&s_.desc == &c_ || s_.desc.layers == d_.layers, "the prefill scratch was sized for another descriptor");
    require(s_.max_len == b().max_len, "the prefill scratch's score rows were sized for another max_len");
    if (tp_) {   // the card's buffers are one card's placement at the card's shapes
      require(m_.placement.tp && &b().desc == &c_ && part_.first == 0 && part_.end == d_.layers &&
                  (b().holds_ple() || !d_.has_ple()),
              "a tensor-parallel chunk without the tp placement, the card's buffers or every layer's half");
      require(tp_->embed && (tp_->ple_ptrs || !d_.has_ple()) && tp_->fold[0] && tp_->fold[1] && tp_->peer_fold[0] && tp_->peer_fold[1] &&
                  tp_->yf && tp_->ev && tp_->units == 2 * d_.layers && tp_->ev->size() >= 2 * tp_->units,
              "a tensor-parallel chunk without its embedding, n-gram table, fold slots, down rows or events");
      require(!injected_ && d_.forms.shared == model::Q4Form::Int4,
              "a tensor-parallel chunk runs the int4 shared expert and no injected selection");
      if (split_)
        require(tp_->rctl && tp_->peer_lists && (tp_->packed || !tp_->bcs) && tp_->ev->size() >= tp_->ev_off + 8 * tp_->units,
                "a tensor-parallel chunk without its row Control, the peer's selection rows or their events");
      if (rsplit_)
        require(tp_rsplit_rows(C_) && tp_->x && tp_->peer_x && tp_->peer_H && !mtp_ &&
                    s_.y.size() >= size_t(C_) * d_.ple_e() * 2 && tp_->routes && tp_->peer_routes &&
                    (!d_.has_ple() || (tp_->pctl && tp_->ple_ring && tp_->peer_ple_ring)) &&
                    tp_->ev->size() >= tp_->ev_off + 24 * tp_->units,
                "the gated residuals split by rows on a chunk without whole halves, its x rows, the peer's rows or the "
                "events, or beside the head's pass");
    } else {
      require(part_.device == b().device && part_.first == 0 && part_.end == d_.layers,
              "the loaded part and the buffers are not the same device's");
      require(bool(part_.embed), "the device holds no embedding");
      if (b().holds_ple())
        require(m_.ple_device == part_.device && m_.ple.ptrs, "the PLE layer's device holds no pointer table");
    }
    require(R_ <= s_.rows, "the walk's rows exceed the scratch's");
    const PrefillSizes ps = prefill_sizes(c_, b().max_len, s_.rows);
    require(s_.partials.size() == ps.partials && s_.xg.size() == ps.xg && s_.w.size() == ps.w &&
                s_.routes.size() == ps.routes && s_.lists.size() == ps.lists && s_.scores.size() == ps.scores &&
                s_.slab.size() == ps.slab && s_.gdn.size() == ps.gdn,
            "the prefill scratch is not runtime::qwen4exp::prefill_sizes'");
    require(ps.hdr == size_t(kq::pf_hdr::words()) * 4, "the sort's header width moved");
    if (injected_) require(injected_->size() >= pf_injected_bytes(d_, R_), "the injected selection rows are short");
    if (mtp_) {   // the head's pass
      require(part_.mtp && part_.mtp_fc && part_.rope && mtp_->bufs && mtp_->R && mtp_->embed && mtp_->hctl,
              "the MTP head's prefill pass without the head, its fc block, the RoPE table or its buffers");
      require(mtp_->R->size() >= mtp_prefill_R_bytes(d_, R_), "the head's R rows are shorter than [rows + 1][10240]");
      require(s_.xg.size() >= size_t(R_) * (d_.hc_n() + d_.hidden) * 2 &&
                  s_.o.size() >= size_t(R_) * d_.hidden * 4 && s_.partials.size() >= size_t(R_) * d_.hc * d_.hidden * 4,
              "the prefill scratch does not hold the head's fusion rows (xh / xe in xg, fe in o, fh in partials)");
    }
  }

  // The descriptor's shape set: every binary's name (check() refuses a descriptor of none).
  const kq::Q4Shapes& sh() const { return kq::shapes(d_); }
  void launch(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<prefill::KernelArg> args) {
    cx_.launch(k, gx, gy, gz, args);
    ++n_;
  }
  // the hyper-connection fin's launch: `args`, then its fp32 operand arguments for `ops` (fin_ptrs), whose values live
  // in this frame until the launch has copied them
  void launch_fin(l0::Kernel& k, uint32_t gx, uint32_t gy, uint32_t gz, std::initializer_list<prefill::KernelArg> args,
                  uint32_t ops) {
    std::array<const void*, 3> p{};
    const size_t np = fin_ptrs(ops, p);
    std::array<prefill::KernelArg, 24> a;
    size_t n = 0;
    for (const prefill::KernelArg& x : args) a[n++] = x;
    for (size_t i = 0; i < np; ++i) a[n++] = prefill::KernelArg{&p[i], sizeof(const void*)};
    cx_.launch(k, gx, gy, gz, std::span<const prefill::KernelArg>(a.data(), n));
    ++n_;
  }
  const void* ctrl() const { return ctrl_; }   // the device's Control, or the head's for its pass
  // A binary that reads or writes the KV: with several requests its paged twin (kernels::kv_paged), the request's page
  // table set as argument `pages_at` - its last - before launch() sets the others (a launch captures them all).
  // `rpos`: the _MR binary's last argument, the chunk's rotary positions (after the page table).
  l0::Kernel& kv_kernel(const std::string& v, const char* entry, uint32_t pages_at, bool rpos = false) {
    std::string name = b().pages ? kernels::kv_paged(v) : v;
    if (d_.kv4 && !v.starts_with("q4_qsa_")) name += "_INT4";
    l0::Kernel& k = kc_(name, entry);
    if (b().pages) k.arg_ptr(pages_at, b().pages);
    if (rpos) k.arg_ptr(pages_at + (b().pages ? 1 : 0), media_->pos3);
    return k;
  }
  // The rows of this chunk's images over x after the embedding gather: chunk rows [lo, hi) of those `runs` name, copied
  // from the staged bf16 rows on the in-order list (the gather before, the first layer's combine after). A pass's runs
  // each at the run's rows of the pass.
  void inject_rows(uint32_t lo, uint32_t hi) {
    if (runs_.empty()) {
      put_rows(media_, 0, lo, hi);
    } else {
      for (const Q4PfRun& r : runs_) put_rows(r.media, r.row0, 0, r.C);
    }
  }
  void put_rows(const Q4PfMedia* m, uint32_t row0, uint32_t lo, uint32_t hi) {
    if (!m) return;
    const size_t row = size_t(d_.hidden) * 2;
    for (const std::array<uint32_t, 2>& run : m->runs) {
      const uint32_t a = std::max(run[0], lo), b = std::min(run[0] + run[1], hi);
      if (a < b) cx_.copy(static_cast<uint8_t*>(x_()) + size_t(row0 + a) * row, reinterpret_cast<const uint8_t*>(m->rows) + size_t(a) * row, size_t(b - a) * row);
    }
  }
  // The int8 prompt pass over the int8 cache scores a QSA layer's rows in int8 when the chunk has no dense rows (their
  // flash reads the bf16 q): Qwen3.8's KV8_I8S
  bool i8s() const { return d_.pf_int8 && d_.kv8 && dense_ == 0; }
  // the W8A16 export's expert binaries: the int4 names' _X8 builds (kernels::qwen4exp::x8_variant)
  std::string x8(const std::string& v) const { return d_.forms.int8() ? kq::x8_variant(v) : v; }

  // One linear over the chunk: per slab the slab kernel then pf_gemm_T0 [C][K] x slab [K][ns] into out + n0 at pitch
  // ld - slabs of 1024 and one zero-padded tail (pf_slab_width).
  //   int4 (layout 0): pf_dequant_slab(w, scales, slab, n0)            whole slabs, grid (1024 / 16, K / 64)
  //                    pf_int4_slab_dequant(w, scales, slab, n0, ns)     with a tail, grid (ns / 16, K / 64)
  //   bf16 (tiled):    kol_pf_bf16_slab(w, slab, n0, ns)               grid (ns / 16, K / 8)
  // `bf16_out`: out holds bf16 (rne of each fp32 sum, ld in bf16 elements) - pf_gemm_T0_B16, rows_ above
  // kPfSmallMaxRows only (gemm_l0's bf16 C). `hc8`: the bf16 arm's slab from a hyper-connection block's
  // int8 form (q4_hc_slab_i8: the bf16 slab's arguments and grid). `slab_kernel`: another slab kernel with the bf16
  // slab's arguments and grid (the up-mix's q4_hc_up_slab_i8).
  void slabs(bool int4, const void* w, const void* scales, uint32_t K, uint32_t N, const void* x, void* out, uint32_t ld,
             bool bf16_out = false, bool hc8 = false, l0::Kernel* slab_kernel = nullptr,
             const uint16_t* resident = nullptr, uint32_t layout = 0) {
    require(K % 64 == 0 && N % 16 == 0, "a linear is not whole k-groups / tiles");
    require(s_.slab.size() >= size_t(K) * pf_slab_width(N, 0) * 2, "the slab buffer is smaller than [K][slab]");
    require(ld >= pf_ld(N), "the output pitch does not hold the padded columns");
    const bool tail = kq::pf_int4_slab_tail(N);
    l0::Kernel* sk = resident ? nullptr : slab_kernel ? slab_kernel
                   : int4 ? &kc_(kq::pf_int4_slab_variant(K, N, wide_, layout), tail ? "pf_int4_slab_dequant" : "pf_dequant_slab")
                   : hc8  ? &kc_(kq::pf_hc_slab_variant(sh()), "q4_hc_slab_i8")
                          : &kc_(kq::pf_bf16_slab_variant(K, N), "kol_pf_bf16_slab");
    // a bf16 linear of a few slabs that fit the buffer together: every slab made first, side by side, then the GEMMs -
    // the slab kernel runs in 128 registers and the GEMM in 256, and the card drains and switches between the two
    size_t cols = 0;
    for (uint32_t n0 = 0; n0 < N; n0 += pf_slab_width(N, n0)) cols += pf_slab_width(N, n0);
    const bool all = sk && !int4 && s_.slab.size() >= size_t(K) * cols * 2;
    if (all) {
      cx_.group({w}, [&] {
        for (uint32_t n0 = 0; n0 < N; n0 += pf_slab_width(N, n0)) {
          const uint32_t ns = pf_slab_width(N, n0);
          launch(*sk, ns / 16, K / 8, 1, {PtrArg(w), PtrArg(s_.slab.as<uint16_t>() + size_t(n0) * K), arg_val(n0), arg_val(ns)});
        }
      });
      prefill::profile_wait(cx_, Phase::kSlabDequant);
    }
    for (uint32_t n0 = 0; n0 < N;) {
      const uint32_t ns = pf_slab_width(N, n0);
      if (sk && !all) {
        if (int4 && tail)
          launch(*sk, ns / 16, K / 64, 1, {PtrArg(w), PtrArg(scales), PtrArg(s_.slab.ptr()), arg_val(n0), arg_val(ns)});
        else if (int4)
          launch(*sk, ns / 16, K / 64, 1, {PtrArg(w), PtrArg(scales), PtrArg(s_.slab.ptr()), arg_val(n0)});
        else
          launch(*sk, ns / 16, K / 8, 1, {PtrArg(w), PtrArg(s_.slab.ptr()), arg_val(n0), arg_val(ns)});
        prefill::profile_wait(cx_, Phase::kSlabDequant);
      }
      // a chunk wider than 2048 rows numbers the GEMM's work-groups N-fastest (pf_gemm_T0_R: the same tiles and
      // DPAS chain) - past one wave a slab, the plain order reads each row block of x once a wave, not once a slab
      const prefill::GemmBatch gb{rows_, K, ns, 1, K, ns, ld, 0, 0, 0};
      float* c = bf16_out ? reinterpret_cast<float*>(static_cast<uint16_t*>(out) + n0) : static_cast<float*>(out) + n0;
      const uint16_t* b = (resident ? resident : s_.slab.as<uint16_t>()) + (resident || all ? size_t(n0) * K : 0);
      prefill::gemm_l0(cx_, kc_, gb, static_cast<const uint16_t*>(x), b, c, false, wide_, bf16_out);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
      n0 += ns;
    }
  }
  // MoE-model prefill a bf16 tiled [N][K] weight (the router, a||b) by pf_gemm_T0 - pf_route_slab
  // re-lays it into the slab buffer, then rows_ rows of x at pitch pf_route_slab_pitch(N) into out. Judged, not
  // bitwise: the sums are DPAS's, not the GEMV's order.
  void tiled_gemm(const loader::DeviceWeight& w, float* out, const void* x = nullptr, uint32_t rows = 0) {
    const uint32_t N = w.shape.N, K = w.shape.K;
    require(w.kind == model::WeightKind::Bf16 && s_.slab.size() >= size_t(K) * kernels::pf_route_slab_pitch(N) * 2,
            "a tiled GEMM's weight is not bf16 or does not fit the slab buffer");
    if (std::exchange(relaid_, nullptr) != &w) relay(w);
    prefill::tiled_gemm(cx_, kc_, s_.slab.as<uint16_t>(), N, K, static_cast<const uint16_t*>(x ? x : x_()),
                        rows ? rows : rows_, out);
    ++n_;
  }
  void relay(const loader::DeviceWeight& w) {
    prefill::route_slab(cx_, kc_, w.mem.ptr(), w.shape.N, w.shape.K, s_.slab.as<uint16_t>());
    ++n_;
  }
  // The gated residual's activations (`act`: a launch from down_f32 into h, 128 registers) with relay_'s slab beside
  // them: the re-lay reads the weight alone and is short, so it hides behind the activations, and the GEMM that reads
  // the slab then follows the fin's without a 128-register launch between the two. Only where the residual's own slabs
  // were made at load (`resident`): the slab buffer is free until that GEMM. Otherwise tiled_gemm re-lays it itself.
  template <class F>
  void act_and_relay(bool resident, F&& act) {
    const loader::DeviceWeight* w = std::exchange(relay_, nullptr);
    if (!resident || !w) return act();
    cx_.group({}, [&] {
      act();
      relay(*w);
    });
    relaid_ = w;
  }
  // the linear runs as the int8 walk's (int8_linear)
  bool i8_linear(const loader::DeviceWeight& w) const { return s_.i8 && w.kind == model::WeightKind::Int4; }
  // `quantised`: x is already the int8 walk's xq / xs (pf_gated_head_had or pf_attn_gate_had wrote them); `x8`: x's
  // int8 rows and scales elsewhere (fin_operands', mixer_in)
  using X8 = std::pair<const void*, const float*>;
  void linear(const loader::DeviceWeight& w, const void* x, void* out, uint32_t ld, bool bf16_out = false,
              bool quantised = false, X8 x8 = {}) {
    const bool i4 = w.kind == model::WeightKind::Int4;
    require(i4 ? ((w.shape.layout == 0 || (w.shape.layout == 4 && d_.forms.int8())) && bool(w.scales))
               : w.kind == model::WeightKind::Bf16,
            "a Qwen3.8-Flash-Next dense linear is int4 GPTQ layout 0 (the W8A16 export's int8 layout 4) with its "
            "scales, or bf16 tiled");
    require(i4 == (d_.forms.dense == model::Q4Form::Int4), "the linear's form is not the descriptor's dense arm");
    require(!(quantised || x8.first) || (s_.i8 && i4), "activations quantised for a linear outside the int8 walk");
    const prefill::PfSmallTile* q4 =
        i4 && w.shape.layout == 0 && rows_ <= kPfShortRows ? prefill::pf_q4_tile(rows_, false) : nullptr;
    if (s_.i8 && i4)
      int8_linear(w, x, out, ld, bf16_out, quantised, x8);
    else if (q4 && w.shape.N % q4->cols() == 0) {
      // a short chunk reads the int4 words directly (pf_q4_direct) - one launch, no slab, the same bits
      prefill::gemm_q4(cx_, kc_, *q4, 0, false, rows_, w.shape.K, w.shape.N, static_cast<const uint16_t*>(x),
                       w.shape.K, w.mem.ptr(), w.scales->ptr(), out, ld);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
    } else {
      const auto cached = part_.mixer_weights.find(&w);
      slabs(i4, w.mem.ptr(), i4 ? w.scales->ptr() : nullptr, w.shape.K, w.shape.N, x, out, ld, bf16_out, false, nullptr,
            cached == part_.mixer_weights.end() ? nullptr : static_cast<const uint16_t*>(cached->second), w.shape.layout);
    }
  }
  // desc.pf_int8: the rotated h8 walk (runtime/prefill/int8.cc's kernels and scales) at this
  // walk's slabs - pf_quant_had rotates and quantises the chunk's rows (pad256 of them; K zero-extended to whole 1024
  // blocks), then per slab pf_requant_rot the rotated int8 columns into the w8 slab (or the slab made at load:
  // prepare_mixer_slabs) and pf_gemm_i8 (_B16: bf16 out, the _B16 GEMM's contract) into out + n0 at pitch ld.
  // `quantised`: no pf_quant_had - the producer wrote the rows into xq / xs (pf_gated_head_had, pf_attn_gate_had).
  void int8_linear(const loader::DeviceWeight& w, const void* x, void* out, uint32_t ld, bool bf16_out, bool quantised,
                   X8 x8) {
    prefill::Int8State& q = *s_.i8;
    const model::GemvShape& sh = w.shape;
    const auto cached = part_.mixer_weights.find(&w);
    const auto* resident = cached == part_.mixer_weights.end() ? nullptr : static_cast<const uint8_t*>(cached->second);
    const uint32_t Mp = pf_pad256(rows_), Kq = int8_padded_k(sh.K);
    require(Mp <= R_ && Kq <= q.max_k() && q.chunk_cap() >= R_, "an int8 linear outside the int8 walk's rows or K");
    const std::pair<l0::Mem, l0::Mem>& sc = q.scales(cx_, kc_, w);   // prepare_pf_int8's
    l0::Kernel& quant = kc_(kernels::pf_quant_had_variant(sh.K), "pf_quant_had");
    l0::Kernel& requant = kc_(kernels::pf_requant_rot_variant(sh.layout, sh.K != Kq), "pf_requant_rot");
    const std::string gv = bf16_out ? std::string("pf_gemm_i8_B16") : kernels::pf_gemm_i8_variant(false);
    const uint32_t wgm = kernels::pf_gemm_i8_wg_m(Kq, sh.N, Mp);   // the work-group's rows
    l0::Kernel& gemm = kc_(wgm == 128 ? kernels::pf_gemm_i8_m128_variant(gv) : gv, "pf_gemm_i8");
    require(!quantised || sh.K == Kq, "a quantised linear's K is not whole rotation blocks");
    const void* xq = x8.first ? x8.first : q.xq().ptr();
    const float* xs = x8.first ? x8.second : q.xs().as<float>();
    if (!quantised && !x8.first) {
      launch(quant, Mp, 1, 1,
             {PtrArg(x), PtrArg(q.signs_f32(Kq).ptr()), PtrArg(q.xq().ptr()), PtrArg(q.xs().ptr()), arg_val(sh.K)});
      prefill::profile_wait(cx_, Phase::kI8Quant);
    }
    const float* ws = sc.first.as<float>();
    for (uint32_t n0 = 0; n0 < sh.N;) {
      const uint32_t ns = pf_slab_width(sh.N, n0);
      require(n0 + ns <= sh.N, "an int8 linear's last slab is padded");
      const void* w8 = resident ? static_cast<const void*>(resident + size_t(Kq) * n0) : q.w8_slab().ptr();
      if (!resident) {
        launch(requant, ns / 16, Kq / 1024, 1,   // one work-group a 1024-k rotation block
               {PtrArg(w.mem.ptr()), PtrArg(w.scales->ptr()), PtrArg(q.sign_bits(Kq).ptr()), PtrArg(sc.second.ptr()),
                PtrArg(q.w8_slab().ptr()), arg_val(n0), arg_val(sh.N), arg_val(sh.K), arg_val(ns)});
        prefill::profile_wait(cx_, Phase::kI8Requant);
      }
      void* c = bf16_out ? static_cast<void*>(static_cast<uint16_t*>(out) + n0) : static_cast<void*>(static_cast<float*>(out) + n0);
      launch(gemm, Mp / wgm, ns / kernels::kPfGemmI8WgN, 1,
             {PtrArg(xq), PtrArg(xs), PtrArg(w8), PtrArg(ws + n0), PtrArg(c),
              arg_val(Mp), arg_val(Kq), arg_val(ns), arg_val(Kq / 2), arg_val(ns), arg_val(ld)});
      prefill::profile_wait(cx_, Phase::kI8Gemm);
      n0 += ns;
    }
  }

  // q4_hc_combine_norm(ctrl, H, src, inj, norm_w, xn) at M = the scratch's rows, grid (4, C): folds what is pending, then (norm)
  // the grouped norm with `w`. Under the row split this card's rows: H, the fold, inj and x from r0_, xn from row 0.
  // `rs`: the _RS form, each row's four rstd in xn's place (kq::pf_hc_norm_load: the GEMMs normalise H as they load)
  void combine(HcSrc src, bool norm, const float* w, bool rs = false) {
    const void* sp = H_();   // _X reads nothing
    if (src == HcSrc::Embed) sp = xo_();
    // S 1 (slices_: the partials), or tp's two (each slice at the walk's pitch R_:
    // offset by the first row; the MoE's bf16, the mixers' and a dense MLP's fp32)
    if (src == HcSrc::Slices) sp = tp_ ? static_cast<const void*>(fold_ + size_t(r0_) * d_.hidden) : slices_;
    if (src == HcSrc::Halves) sp = reinterpret_cast<const uint16_t*>(fold_) + size_t(r0_) * d_.hidden;
    if (src == HcSrc::Y) sp = y_slices_ ? static_cast<const uint16_t*>(slices_) + size_t(r0_) * d_.hidden : y_();
    const std::string v = (tp_ && (src == HcSrc::Slices || src == HcSrc::Halves)
                               ? kq::tp_pf_fold_variant(norm, R_, src == HcSrc::Halves, sh())
                               : kq::pf_hc_combine_norm_variant(src, norm, R_, sh())) +
                          (rs ? "_RS" : "");
    if (moe_route_) {
      const std::string v = kq::pf_hc_combine_norm_variant(src, norm, R_, sh()) + "_MOE" + (rs ? "_RS" : "");
      launch(kc_(v, "q4_hc_combine_norm"), 1, rows_, 1,
             {PtrArg(ctrl()), PtrArg(Ho_()), PtrArg(s_.xg.ptr()), PtrArg(injo_()), PtrArg(w), PtrArg(s_.xn.ptr()),
              PtrArg(moe_route_), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr())});
      moe_route_ = nullptr;
    } else {
      launch(kc_(v, "q4_hc_combine_norm"), d_.hc, rsplit_ ? mine_ : rows_, 1,
             {PtrArg(ctrl()), PtrArg(Ho_()), PtrArg(sp), PtrArg(injo_()),
              PtrArg(w ? static_cast<const void*>(w) : s_.partials.ptr()), PtrArg(s_.xn.ptr())});
    }
    prefill::profile_wait(cx_, Phase::kNorm);
    // layer pending_layer_'s output is H now (under tp the MoE's partials arrive as the fold)
    if ((src == HcSrc::Y || tp_ || (src == HcSrc::Slices && d_.dense())) && pending_layer_ >= 0) {
      if (tapped() && !kq::taps_at_read(sh())) tap(uint32_t(pending_layer_));
      pending_layer_ = -1;
    }
  }
  // The drafter's tap of layer l (Q4PfTaps), when it is one of its layers: tap_mean(H, out, rows, stride) - grid
  // (hidden / 256, C - r0); read at the next layer's attention input (kq::taps_at_read), layer l + 1's x rows copied.
  // A pass: each run's taps (Q4PfRun::taps) over its own rows of the pass.
  void tap(uint32_t l) {
    if (runs_.empty()) return tap_rows(*taps_, l, 0, C_);
    for (const Q4PfRun& r : runs_)
      if (r.taps) tap_rows(*r.taps, l, r.row0, r.C);
  }
  void tap_rows(const Q4PfTaps& tp, uint32_t l, uint32_t row0, uint32_t C) {
    const std::vector<uint32_t>& t = *tp.layers;
    const auto it = std::find(t.begin(), t.end(), l);
    const auto [lo, hi] = tap_span(tp, C);
    if (it == t.end() || lo >= hi) return;
    const bool read = kq::taps_at_read(sh());
    const size_t r = size_t(row0) + lo;
    launch(kc_(kq::tap_mean_variant(sh(), read ? 1 : 0), "tap_mean"), d_.hidden / kq::kTapMeanWg, hi - lo, 1,
           {PtrArg(read ? static_cast<const uint8_t*>(x_()) + r * d_.hidden * 2
                        : static_cast<const uint8_t*>(H_()) + r * d_.hc_n() * 2),
            PtrArg(static_cast<uint8_t*>(tp.dst) +
                   (size_t(lo - tp.r0) * tp.stride + size_t(it - t.begin()) * d_.hidden) * 2),
            arg_val(hi - lo), arg_val(tp.stride)});
  }
  // the rows [lo, hi) of [r0, C) this card taps: under the gated residuals' row split only its own (the rows whose H
  // and x it computed), each card into its own staging at the rows' places
  std::pair<uint32_t, uint32_t> tap_span(const Q4PfTaps& tp, uint32_t C) const {
    return rsplit_ ? std::pair{std::max(tp.r0, r0_), r0_ + mine_} : std::pair{tp.r0, C};
  }
  // the drafter's taps of the chunk, or of some run of the pass
  bool tapped() const {
    if (runs_.empty()) return taps_ != nullptr;
    for (const Q4PfRun& r : runs_)
      if (r.taps) return true;
    return false;
  }
  // the taps this device's chunk launches (the layers it holds whose output a combine here materialises)
  size_t taps_here() const {
    if (!taps_ || tap_span(*taps_, C_).first >= tap_span(*taps_, C_).second) return 0;
    const bool read = kq::taps_at_read(sh());
    size_t n = 0;
    for (uint32_t l : *taps_->layers)
      n += read ? l + 1 >= part_.first && l + 1 < part_.end : l >= part_.first && l < part_.end && l + 1 < d_.layers;
    return n;
  }
  // A gated residual: combine_norm -> xn; the down||inject slab + pf_gemm -> down_f32 (pitch ld: 512, 768 at q4d's 656
  // down rows); then the up-mix:
  // `gemm` (the chunk's walk) on the matrix engine - q4_hc_up_act (ctrl, down_f32, a, inj) grid (C) -> the 640 bf16
  // activations in h and inj, the up linear's hi||lo slabs (q4_hc_up_slab_i8, K 640) + pf_gemm -> fp32 sums
  // [C][10240] in xg (h and xg are idle between the MoE blocks), q4_hc_up_fin (ctrl, xg, xn, x) grid (2560 / 64, C)
  // -> x; else (the head's pass) q4_hc_up_mix _D<pitch> _R (ctrl, down_f32, up, xn, x, inj), grid (2560 / kPfHcUpCols,
  // C / kPfHcUpRows) -> x and inj.
  // `ops` (fin_ops, the chunk walk's up-mix): the fp32 operands made from this fin's x - its fp32 rows too (the fin's
  // _F32 form), the experts' 64-column groups in its epilogue (_F32_Q64), then fin_operands.
  void hc(const l0::Mem& block, bool gemm = true, uint32_t ops = 0) {
    hc_mix(block, gemm, gemm ? ops : 0);
    if (gemm && ops) fin_operands(ops);
  }
  // The operands layer l's fin feeds from its fp32 x (pf_fp32): the mixer's (`mlp` false) or the MoE's
  uint32_t fin_ops(uint32_t l, bool mlp) const {
    if (!mlp) return pf_fp32(d_, prefill::kQ4MixerX) ? uint32_t(prefill::kQ4MixerX) : 0u;
    return (pf_fp32(d_, prefill::kQ4ExpertX) ? uint32_t(prefill::kQ4ExpertX) : 0u) |
           (tp_ && d_.forms.int3(l) && pf_fp32(d_, prefill::kQ4Int3) ? uint32_t(prefill::kQ4Int3) : 0u);
  }
  // layer l's experts, the shared one too, read x as the int8 rows and scales the fin's fp32 x gave (fin_operands)
  bool moe_reads_i8(uint32_t l) const {
    const uint32_t ops = fin_ops(l, true);
    return kq::pf_moe_i8(c_) && (ops & prefill::kQ4ExpertX) && (!d_.forms.int3(l) || (ops & prefill::kQ4Int3));
  }
  // the fin binary's form for `ops`
  static std::string fin_form(uint32_t ops) {
    return ops & prefill::kQ4ExpertX ? "_F32_Q64" : ops ? "_F32" : "";
  }
  // chunk x's rows at byte offset `off` (pf_x_rows)
  uint8_t* xat(size_t off) const { return static_cast<uint8_t*>(x_()) + off; }
  // the fin's fp32 operand arguments, from this card's first row: xf, and with the experts' rows gq / gs; their count
  size_t fin_ptrs(uint32_t ops, std::array<const void*, 3>& p) const {
    if (!ops) return 0;
    const PfXRows xr = pf_x_rows(d_, SR_);
    const size_t r0 = r0_, H = d_.hidden;
    p[0] = xat(xr.xf) + r0 * H * 4;
    if (!(ops & prefill::kQ4ExpertX)) return 1;
    p[1] = xat(xr.q) + r0 * H;
    p[2] = xat(xr.s) + r0 * (H / 64) * 4;
    return 3;
  }
  // After the fin over this card's rows, the operands of its fp32 x: the mixer's int8 rows (pf_quant_had _F32: the
  // rotation, one scale a row, K zero-extended to whole 1024 blocks) for its first linear (x8_), an int3 layer's rotated
  // rows (q4_rot_x_quant) for the routed experts (xr8_); the experts' 64-column groups the fin wrote itself (xe8_).
  void fin_operands(uint32_t ops) {
    const PfXRows xr = pf_x_rows(d_, SR_);
    const uint32_t H = d_.hidden, Kq = int8_padded_k(H), mine = rsplit_ ? mine_ : rows_;
    const size_t r0 = r0_;
    if (ops & prefill::kQ4MixerX) {
      launch(kc_(kernels::fp32_form(kernels::pf_quant_had_variant(H), true), "pf_quant_had"), pf_pad256(mine), 1, 1,
             {PtrArg(xat(xr.xf) + r0 * H * 4), PtrArg(s_.i8->signs_f32(Kq).ptr()), PtrArg(xat(xr.q) + r0 * Kq),
              PtrArg(xat(xr.s) + r0 * 4), arg_val(H)});
      prefill::profile_wait(cx_, Phase::kI8Quant);
      x8_ = true;
    }
    xe8_ = (ops & prefill::kQ4ExpertX) != 0;
    if (ops & prefill::kQ4Int3) {   // q4_rot_x_quant(xf, xqr, xsr) - grid (hidden / 128, rows)
      launch(kc_(kq::rot_x_quant_variant(sh()), "q4_rot_x_quant"), H / kq::kRotBlock, mine, 1,
             {PtrArg(xat(xr.xf) + r0 * H * 4), PtrArg(xat(xr.qr) + r0 * H), PtrArg(xat(xr.sr) + r0 * (H / 64) * 4)});
      prefill::profile_wait(cx_, Phase::kMoeGather);
      xr8_ = true;
    }
  }
  // the pieces of fin_operands' rows that cross with x's under the row split (tp_hc)
  void fin_pieces(uint32_t ops, std::vector<Piece>& ps) const {
    const PfXRows xr = pf_x_rows(d_, SR_);
    const size_t r0 = r0_, n = mine_, H = d_.hidden, Kq = int8_padded_k(d_.hidden);
    const auto add = [&](size_t off, size_t row) {
      ps.push_back({xat(off) + r0 * row, static_cast<uint8_t*>(tp_->peer_x) + off + r0 * row, n * row});
    };
    if (ops & prefill::kQ4MixerX) {
      add(xr.q, Kq);
      add(xr.s, 4);
    }
    if (ops & prefill::kQ4ExpertX) {
      add(xr.q, H);
      add(xr.s, (H / 64) * 4);
    }
    if (ops & prefill::kQ4Int3) {
      add(xr.qr, H);
      add(xr.sr, (H / 64) * 4);
    }
  }
  void hc_mix(const l0::Mem& block, bool gemm, uint32_t ops) {
    const loader::Q4HcOffsets o = loader::q4_hc_offsets(d_, true);
    require(o.down_n == d_.hc_down_rows(), "the HC down||inject tiles are not {hc x hidden, the down rows}");
    const uint32_t ld = kq::pf_hc_down_ld(sh());
    const float* nw = reinterpret_cast<const float*>(at(block, o.norm));
    // the norm folded into the down's and the fin's loads (kq::pf_hc_norm_load): on the tail form's rows where its
    // 128-row work-groups fill the card, and the GEMMs' padded rows of H stay inside its R_ rows. Below that (a 2048-row
    // chunk) the down takes 64-row work-groups over xn, faster there. The int8 up slabs (l0-int8) keep xn: their fin is
    // bound by its arithmetic, which the norm on load adds to.
    const uint32_t mine = rsplit_ ? mine_ : rows_;
    const bool na = gemm && kq::pf_hc_norm_load(sh()) && mine > prefill::kPfSmallMaxRows &&
                    kernels::pf_gemm_tail_m((mine + 127) / 128 * 128) == kernels::kPfGemmTailM &&
                    !(hc_resident() && part_.hc_slabs_int8) &&
                    size_t(ro_) + r0_ + pf_pad256(mine) <= R_;
    combine(src_, true, nw, na);
    src_ = HcSrc::None;
    // the row split: the down, the activations and the up-mix over this card's rows (xn, down_f32 and h from row 0)
    const struct Rows {
      uint32_t& r;
      const uint32_t was;
      ~Rows() { r = was; }
    } rows_back{rows_, rows_};
    if (rsplit_) rows_ = mine_;
    // the block's slabs made at load (prepare_hc_slabs) on the up-mix's GEMM path: no slab launch a step (a chunk of
    // at most kPfShortRows rows too: the down from its slab, the up one pf_gemm_small over its whole slab)
    const uint16_t* res = nullptr;
    if (gemm && (hc_resident() || (part_.hc_slab && rows_ <= kPfShortRows))) {
      const auto it = part_.hc_slabs.find(&block);
      require(it != part_.hc_slabs.end(), "a layer's hyper-connection block has no resident slabs");
      res = it->second;
    }
    const bool tail = kq::pf_hc_down_tail(sh());
    const uint32_t M = (rows_ + 127) / 128 * 128;
    const uint32_t wm = kernels::pf_gemm_tail_m(M);   // 64-row work-groups where 128 leave cores idle
    if (rows_ > prefill::kPfSmallMaxRows && (tail || wm < kernels::kPfGemmTailM)) {
      // the down columns alone with the inject columns as the tail atom (kq::pf_hc_down_tail), else the whole slab at
      // 64 rows a work-group: the slab as above
      const uint32_t ns = pf_slab_width(o.down_n, 0), K = d_.hc_n();
      if (!res) {
        launch(kc_(kq::pf_hc_slab_variant(sh()), "q4_hc_slab_i8"), ns / 16, K / 8, 1,
               {PtrArg(at(block, o.down)), PtrArg(s_.slab.ptr()), arg_val(0u), arg_val(ns)});
        prefill::profile_wait(cx_, Phase::kSlabDequant);
      }
      const uint64_t z = 0;
      const void* b = res ? static_cast<const void*>(res) : s_.slab.ptr();
      if (na)
        launch(kc_(kq::pf_hc_na_variant(false, sh()), "pf_gemm"), M / kernels::kPfGemmTailM, d_.hc_low / 256, 1,
               {PtrArg(Ho_()), PtrArg(b), PtrArg(s_.down_f32.ptr()), arg_val(M), arg_val(K), arg_val(d_.hc_low),
                arg_val(K), arg_val(ns), arg_val(ld), arg_val(z), arg_val(z), arg_val(z),
                PtrArg(s_.xn.ptr()), PtrArg(nw)});
      else {
        const uint32_t N = tail ? d_.hc_low : ns;
        launch(kc_(tail ? kernels::pf_gemm_tail_variant(wm) : kernels::pf_gemm_m64_variant(), "pf_gemm"), M / wm,
               N / 256, 1,
               {PtrArg(s_.xn.ptr()), PtrArg(b), PtrArg(s_.down_f32.ptr()), arg_val(M), arg_val(K), arg_val(N),
                arg_val(K), arg_val(ns), arg_val(ld), arg_val(z), arg_val(z), arg_val(z)});
      }
      prefill::profile_wait(cx_, Phase::kSlabGemm);
    } else {
      slabs(false, at(block, o.down), nullptr, d_.hc_n(), o.down_n, s_.xn.ptr(), s_.down_f32.ptr(), ld,
            false, true, nullptr, res);
    }
    if (gemm) {
      require(s_.h.size() >= size_t(R_) * 2 * d_.hc_low * 2 && s_.xg.size() >= size_t(R_) * d_.hc_n() * 4,
              "the prefill scratch does not hold the up-mix's activations (h) and sums (xg)");
      const std::string v = kq::pf_hc_up_gemm_variant(R_, sh());
      if (res && part_.hc_slabs_int8) {
        const uint32_t K = d_.hc_low, N = d_.hc_n(), M = pf_pad256(rows_);
        const auto* w = reinterpret_cast<const uint8_t*>(res + size_t(N) * (ld + 2 * K));
        act_and_relay(true, [&] {
          launch(kc_(v, "q4_hc_up_act_i8"), rows_, 1, 1,
                 {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(s_.h.ptr()), PtrArg(s_.xg.ptr()), PtrArg(injo_())});
        });
        prefill::profile_wait(cx_, Phase::kNorm);
        launch_fin(kc_(kq::pf_hcfin_i8_variant(d_.hidden) + fin_form(ops), "pf_gemm_i8"), M / kernels::kPfGemmHcFinM,
                   N / prefill::kPfGemmTile, 1,
                   {PtrArg(s_.h.ptr()), PtrArg(s_.xg.ptr()), PtrArg(w), PtrArg(w + size_t(N) * K), PtrArg(xo_()),
                    arg_val(M), arg_val(K), arg_val(N), arg_val(K / 2), arg_val(N), arg_val(d_.hidden),
                    PtrArg(na ? Ho_() : s_.xn.ptr()), PtrArg(part_.hc_sig->ptr()), PtrArg(s_.xn.ptr()),
                    PtrArg(na ? nw : nullptr)},
                   ops);
        prefill::profile_wait(cx_, Phase::kSlabGemm);
        return;
      }
      act_and_relay(res != nullptr, [&] {
        launch(kc_(v, "q4_hc_up_act"), rows_, 1, 1,
               {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(s_.h.ptr()), PtrArg(injo_())});
      });
      prefill::profile_wait(cx_, Phase::kNorm);
      // pf_gemm's tile: the fin in its epilogue (HC_FIN), x straight out - under the row split at every half (whole
      // 256-row tiles: the chunk's launch count is the unsplit walk's)
      if (rows_ > prefill::kPfSmallMaxRows || rsplit_) {
        up_fin_gemm(at(block, o.up), v, res ? res + size_t(d_.hc_n()) * ld : nullptr, na ? nw : nullptr, ops);
        return;
      }
      if (res) {
        // the up's whole [2 x hc_low][hc_n] slab (prepare_hc_slabs: q4_hc_up_slab_i8 over every column) in one launch:
        // each column's DPAS chain is the 1024-column slabs', the same bits.
        const uint32_t K = 2 * d_.hc_low, N = d_.hc_n();
        const prefill::GemmBatch gb{rows_, K, N, 1, K, N, N, 0, 0, 0};
        prefill::gemm_l0(cx_, kc_, gb, s_.h.as<uint16_t>(), res + size_t(N) * ld, s_.xg.as<float>(), false, wide_);
        ++n_;
        prefill::profile_wait(cx_, Phase::kSlabGemm);
      } else
        slabs(false, at(block, o.up), nullptr, 2 * d_.hc_low, d_.hc_n(), s_.h.ptr(), s_.xg.ptr(), d_.hc_n(), false,
              false, &kc_(v, "q4_hc_up_slab_i8"));
      launch_fin(kc_(v + fin_form(ops), "q4_hc_up_fin"), d_.hidden / 64, rows_, 1,
                 {PtrArg(ctrl()), PtrArg(s_.xg.ptr()), PtrArg(s_.xn.ptr()), PtrArg(xo_())}, ops);
      prefill::profile_wait(cx_, Phase::kNorm);
      return;
    }
    relay_ = nullptr;
    launch(kc_(kq::pf_hc_up_mix_variant(R_, true, sh()), "q4_hc_up_mix"), d_.hidden / kq::kPfHcUpCols,
           (rows_ + kq::kPfHcUpRows - 1) / kq::kPfHcUpRows, 1,
           {PtrArg(ctrl()), PtrArg(s_.down_f32.ptr()), PtrArg(at(block, o.up)), PtrArg(s_.xn.ptr()), PtrArg(xo_()),
            PtrArg(injo_())});
    prefill::profile_wait(cx_, Phase::kNorm);
  }

  // The up linear in one slab (K 640 x 10240 bf16, 13 MB: one launch each, the GEMM's work-groups a full wave and more
  // where 1024-column slabs gave ten launches of 1-2 waves): its hi||lo slab (q4_hc_up_slab_i8, the UP_COL order), then
  // pf_gemm_T0_HCFIN over the activations in h - x from xn, the gate from the part's table (hc_sig).
  // `resident`: the block's up slab made at load (no slab launch); `nw`: the block's norm weights with the norm folded
  // into the fin's load (H in xn's place, the combine's rstd in xn)
  void up_fin_gemm(const void* up, const std::string& v, const uint16_t* resident, const float* nw, uint32_t ops) {
    const uint32_t K = 2 * d_.hc_low, N = d_.hc_n();
    require(s_.slab.size() >= size_t(K) * N * 2, "the slab buffer does not hold the whole up linear");
    const uint32_t M = pf_pad256(rows_);
    if (!resident) {
      launch(kc_(v, "q4_hc_up_slab_i8"), N / 16, K / 8, 1,
             {PtrArg(up), PtrArg(s_.slab.ptr()), arg_val(uint32_t(0)), arg_val(N)});
      prefill::profile_wait(cx_, Phase::kSlabDequant);
    }
    const uint64_t z = 0;
    const void* b = resident ? static_cast<const void*>(resident) : s_.slab.ptr();
    if (nw)
      launch_fin(kc_(kq::pf_hc_na_variant(true, sh()) + fin_form(ops), "pf_gemm"), M / kernels::kPfGemmHcFinM,
                 N / prefill::kPfGemmTile, 1,
                 {PtrArg(s_.h.ptr()), PtrArg(b), PtrArg(xo_()), arg_val(M), arg_val(K), arg_val(N), arg_val(K),
                  arg_val(N), arg_val(uint32_t(d_.hidden)), arg_val(z), arg_val(z), arg_val(z), PtrArg(Ho_()),
                  PtrArg(part_.hc_sig->ptr()), PtrArg(s_.xn.ptr()), PtrArg(nw)},
                 ops);
    else
      launch_fin(kc_(kq::pf_hcfin_variant(wide_, sh()) + fin_form(ops), "pf_gemm"), M / kernels::kPfGemmHcFinM,
                 N / prefill::kPfGemmTile, 1,
                 {PtrArg(s_.h.ptr()), PtrArg(b), PtrArg(xo_()), arg_val(M), arg_val(K), arg_val(N), arg_val(K),
                  arg_val(N), arg_val(uint32_t(d_.hidden)), arg_val(z), arg_val(z), arg_val(z), PtrArg(s_.xn.ptr()),
                  PtrArg(part_.hc_sig->ptr())},
                 ops);
    prefill::profile_wait(cx_, Phase::kSlabGemm);
  }

  void layer(uint32_t l) {
    const loader::Q4Layer& L = part_.layer(l);
    require(L.hc_attn && L.hc_mlp && loaded_mlp(L), "layer " + std::to_string(l) + " is not fully loaded");
    if (l == d_.ple_layer) ple(L);
    hc(*L.hc_attn, true, fin_ops(l, false));
    if (tapped() && kq::taps_at_read(sh()) && l > 0) tap(l - 1);   // layer l - 1's tap: this read
    if (d_.is_qsa(l))
      qsa(l, L);
    else
      gdn(l, L);
    if (!d_.dense()) relay_ = L.router.get();
    hc(*L.hc_mlp, true, fin_ops(l, true));
    ffn(l, L);
    pending_layer_ = int(l);
  }
  bool loaded_mlp(const loader::Q4Layer& L) const {
    return d_.dense() ? L.mlp_gate_up && L.mlp_down : L.router && ((L.gate_up && L.down) || L.expert_row) && L.shared;
  }
  void ffn(uint32_t l, const loader::Q4Layer& L) {
    if (d_.dense())
      mlp(L);
    else
      moe(l, L);
  }

  // A dense layer's MLP - Qwen3.8-27B's prefill pair (runtime/prefill/linear_l0.cc linear_l0_silu, then linear_l0): per
  // 1024-column slab of gate||up the int4 dequant then pf_gemm_T0 with the SiLU epilogue straight into h (bf16 [C][I],
  // slab n0 its columns [n0 / 2, + 512)), then down by linear() into the partials (tp: this card's fold slice, then the
  // crossing) - the next combine folds them (_S1).
  void mlp(const loader::Q4Layer& L) {
    const loader::DeviceWeight& gu = *L.mlp_gate_up;
    const uint32_t K = gu.shape.K, N = gu.shape.N, I = N / 2;
    require(gu.kind == model::WeightKind::Int4 && gu.shape.layout == 0 && gu.scales && N % kPfSlab == 0 &&
                s_.h.size() >= size_t(R_) * I * 2,
            "the dense gate||up is not int4 layout 0 in whole slabs, or h does not hold [C][I]");
    require(s_.slab.size() >= size_t(K) * kPfSlab * 2, "the slab buffer is smaller than [K][1024]");
    l0::Kernel& sk = kc_(kq::pf_int4_slab_variant(K, N, wide_), "pf_dequant_slab");
    for (uint32_t n0 = 0; n0 < N; n0 += kPfSlab) {
      launch(sk, kPfSlab / 16, K / 64, 1, {PtrArg(gu.mem.ptr()), PtrArg(gu.scales->ptr()), PtrArg(s_.slab.ptr()), arg_val(n0)});
      prefill::profile_wait(cx_, Phase::kSlabDequant);
      const prefill::GemmBatch gb{rows_, K, kPfSlab, 1, K, kPfSlab, 0, 0, 0, 0};
      prefill::gemm_l0_silu(cx_, kc_, gb, static_cast<const uint16_t*>(x_()), s_.slab.as<uint16_t>(),
                            s_.h.as<uint16_t>() + n0 / 2, I, wide_);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
    }
    slices_ = row_out();
    linear(*L.mlp_down, s_.h.ptr(), slices_, pf_ld(d_.hidden));
    src_ = HcSrc::Slices;
    if (tp_) cross();
  }

  // The PLE layer's prologue: materialise H (unless it landed so), the gather from host USM over the chunk, the
  // key||value projections, then gate / conv / ring (q4_pf_ple.cl: a row's conv never reads a ring slot this chunk
  // overwrites). The gated / gn rows live in xg's first 2 x [rows][10240] (xg is free outside the MoE).
  // Under the row split the gather's e rows go to y (unused by tp) instead of x, whose peer rows the peer's next x copy
  // may already be writing.
  void* ple_e_() const { return rsplit_ ? s_.y.ptr() : x_(); }
  void ple(const loader::Q4Layer& L) {
    require(bool(L.ple), "the PLE layer holds no PLE block");
    if (src_ != HcSrc::None) {
      require(src_ == moe_src(), "the PLE prologue follows an MLP block");
      combine(src_, false, nullptr);   // _Y_NN (tp: _B2_NN; a dense model: _S1_NN, under tp _S2_NN)
    }
    run_each([&] { ple_rows(L); }, d_.ple_layer, true);
    src_ = HcSrc::None;
  }
  // the PLE prologue past the materialising combine, over the chunk's (a run's) rows
  void ple_rows(const loader::Q4Layer& L) {
    ple_kv(L);
    ple_mix(L);
  }
  // its first part, which reads no H: the gather, then the key||value projections into the partials
  void ple_kv(const loader::Q4Layer& L) {
    const bool bf16s = m_.ple.scale == loader::Q4PleScale::Bf16;
    require(!m_.ple.q.empty() || ple_stage_.rows, "the n-gram table's q rows are on the drive but the chunk has no staged rows");
    // q4_ple_gather(ctrl, ids_ring, ptrs, consts, e, ids_out, ids) _PF, grid (16 heads, C): e into x; --n-gram-location ssd:
    // the staged form (+ the chunk's rows the engine read from the drive)
    l0::Kernel& pg = kc_(kq::pf_ple_gather_variant(bf16s, R_, ple_stage_.rows != nullptr, sh()), "q4_ple_gather");
    pg.indirect_host();   // the PLE table's host-USM ranges are reached through m_.ple.ptrs
    const void* ptrs = tp_ ? tp_->ple_ptrs : m_.ple.ptrs->ptr();
    const uint32_t g = ple_r0(), n = ple_n();
    uint8_t* const e = static_cast<uint8_t*>(ple_e_()) + size_t(g) * d_.ple_e() * 2;
    uint8_t* const ids_out = at(s_.ple_ids, size_t(g) * d_.ple_heads * 8);
    if (ple_stage_.ready) cx_.wait_event(ple_stage_.ready);   // the host is still reading them
    if (ple_stage_.rows)   // the staged rows: int8 [rows][16 heads x 160]
      launch(pg, d_.ple_heads, n, 1,
             {PtrArg(ple_ctrl()), PtrArg(b().ple_ids_ring()), PtrArg(ptrs), PtrArg(b().ple_consts.ptr()), PtrArg(e),
              PtrArg(ids_out), PtrArg(ids_ + g),
              PtrArg(static_cast<const uint8_t*>(ple_stage_.rows) + size_t(g) * d_.ple_e())});
    else
      launch(pg, d_.ple_heads, n, 1,
             {PtrArg(ple_ctrl()), PtrArg(b().ple_ids_ring()), PtrArg(ptrs), PtrArg(b().ple_consts.ptr()), PtrArg(e),
              PtrArg(ids_out), PtrArg(ids_ + g)});
    const loader::Q4PleOffsets o = loader::q4_ple_offsets(d_);
    require(o.norm_query == o.norm_key + size_t(d_.hc_n()) * 4 && o.norm_conv == o.norm_query + size_t(d_.hc_n()) * 4 &&
                o.conv == o.norm_conv + size_t(d_.hc_n()) * 4,
            "the PLE block's norms / taps are not contiguous after norm_key (q4_pf_ple.cl indexes them so)");
    // card 1's projection under the row split from the 256-row tile before its rows: the GEMM pads its rows to whole
    // tiles, so they end where the chunk's do (the rows before the gather's are not read)
    const uint32_t k0 = rsplit_ && tp_->rank == 1 ? r0_ - prefill::kPfGemmTile : 0;
    const uint32_t was = std::exchange(rows_, rsplit_ ? (tp_->rank == 1 ? C_ - k0 : mine_) : rows_);
    const size_t kv_row = size_t(pf_ld(d_.ple_kv_n())) * 4;
    slabs(false, at(*L.ple, o.kv), nullptr, d_.ple_e(), d_.ple_kv_n(),
          static_cast<uint8_t*>(ple_e_()) + size_t(k0) * d_.ple_e() * 2, at(s_.partials, k0 * kv_row),
          pf_ld(d_.ple_kv_n()));
    rows_ = was;
  }
  // The PLE block's rows: the chunk's (a run's), or under the row split this card's from row ple_r0() (tp_ple_first)
  uint32_t ple_r0() const { return rsplit_ && tp_->rank == 1 ? tp_ple_first(C_) : 0; }
  uint32_t ple_n() const { return !rsplit_ ? C_ : tp_->rank == 1 ? C_ - tp_ple_first(C_) : mine_; }
  const void* ple_ctrl() const { return rsplit_ ? tp_->pctl : ctrl(); }
  size_t ple_ring_bytes() const { return size_t(kPleRing) * d_.hc_n() * 2; }
  // the rest over H: gate, conv, ring
  void ple_mix(const loader::Q4Layer& L) {
    const loader::Q4PleOffsets o = loader::q4_ple_offsets(d_);
    void* gated = s_.xg.ptr();
    void* gn = at(s_.xg, size_t(SR_) * d_.hc_n() * 2);
    const void* pw = at(*L.ple, o.norm_key);
    const std::string v = kq::pf_ple_variant(R_, sh());
    // this card's PLE rows from row g: their key||value, H, gated and gn rows
    const uint32_t g = ple_r0(), n = ple_n();
    const size_t hrow = size_t(d_.hc_n()) * 2;
    void* const kv = at(s_.partials, size_t(g) * pf_ld(d_.ple_kv_n()) * 4);
    void* const Hg = static_cast<uint8_t*>(H_()) + g * hrow;
    void* const gated_g = static_cast<uint8_t*>(gated) + g * hrow;
    void* const gn_g = static_cast<uint8_t*>(gn) + g * hrow;
    // q4_pf_ple_gate(ctrl, kv, H, pw, gated, gn), grid (4 streams, C)
    launch(kc_(v, "q4_pf_ple_gate"), d_.hc, n, 1,
           {PtrArg(ple_ctrl()), PtrArg(kv), PtrArg(Hg), PtrArg(pw), PtrArg(gated_g), PtrArg(gn_g)});
    // q4_pf_ple_conv(ctrl, gated, gn, ring, pw, H), grid (10240 / 256, C). Card 1's first kTpPleHalo rows read
    // the ring where their history is card 0's rows: their H is not read again (card 0's rows)
    launch(kc_(v, "q4_pf_ple_conv"), d_.hc_n() / kq::kPfPleWg, n, 1,
           {PtrArg(ple_ctrl()), PtrArg(gated_g), PtrArg(gn_g), PtrArg(b().ple_conv_ring()), PtrArg(pw), PtrArg(Hg)});
    // q4_pf_ple_ring(ctrl, gn, ids, ring, id_ring), grid (10240 / 256, 16) - the chunk's last 16 rows; under the row
    // split card 0's id ring, its conv ring replaced by card 1's (tp_block)
    launch(kc_(v, "q4_pf_ple_ring"), d_.hc_n() / kq::kPfPleWg, kPleRing, 1,
           {PtrArg(ctrl()), PtrArg(gn), PtrArg(ids_), PtrArg(b().ple_conv_ring()), PtrArg(b().ple_ids_ring())});
    prefill::profile_wait(cx_, Phase::kNorm);
  }

  // The mixer's first linear (qkv||z, q||gate||k||v) over x into the partials: from the int8 rows fin_operands made of
  // the fin's fp32 x where it did (x8_)
  void mixer_in(const loader::DeviceWeight& w, uint32_t ld, bool bf16_out = false) {
    X8 x8;
    if (std::exchange(x8_, false)) {
      const PfXRows xr = pf_x_rows(d_, SR_);
      x8 = {xat(xr.q), reinterpret_cast<const float*>(xat(xr.s))};
    }
    linear(w, x_(), s_.partials.ptr(), ld, bf16_out, false, x8);
  }
  void gdn(uint32_t l, const loader::Q4Layer& L) {
    require(L.gdn_qkvz && L.gdn_ab && L.gdn_out && L.gdn_small, "GDN layer " + std::to_string(l) + " is not loaded");
    require(L.gdn_qkvz->shape.N == c_.qkvz_n(), "qkv||z is not the card's [16384] (tp: [8192])");
    require(L.gdn_ab->kind == model::WeightKind::Bf16 && L.gdn_ab->shape.N == model::Qwen4ExpDesc::kAbPaddedN &&
                L.gdn_ab->shape.K == d_.hidden,
            "a||b is not bf16 {2560, 128} (pf_ab_proj's tiles)");
    // A chunk past kPfSmallMaxRows rows (pf_gemm): the partials as the bf16 words gdn_chunk_q4's front and head round
    // them to (gdn.cc qkvz_bf16) - bitwise, half the bytes. Shorter chunks keep fp32 (pf_gemm_small).
    const bool zb = rows_ > prefill::kPfSmallMaxRows;
    mixer_in(*L.gdn_qkvz, pf_ld(c_.qkvz_n()), zb);
    // a||b by the dense GEMM, rows at pitch kPfAbPitch (256) read by pf_gdn_gate's _AB256 build (tp: every row holds
    // both cards' heads, the gate reads the card's from tp_ab_col on; ab_: tp_hc ran it, the peer's rows landed)
    if (!ab_) tiled_gemm(*L.gdn_ab, s_.ab.as<float>());
    const bool had = i8_linear(*L.gdn_out);   // the head writes out_proj's int8 activations (pf_gated_head_had)
    run_each([&] { gdn_rows(l, L, zb, had); }, l);
    ab_ = nullptr;
    mixer_out(*L.gdn_out, had);
  }
  // the GDN chain over the chunk's (a run's) rows of qkv||z (bf16 words: `zb`) and a||b, its gated head into attn_out,
  // in calls of at most gdn_call_rows rows; `had`: the head's rows rotated and quantised into the int8 walk's xq / xs
  void gdn_rows(uint32_t l, const loader::Q4Layer& L, bool zb, bool had) {
    const GdnScratchSizes g = gdn_scratch_sizes(c_, SR_);
    const uint32_t w = gdn_call_rows(c_.gdn_v_heads);
    const size_t qkvz_row = size_t(pf_ld(c_.qkvz_n())) * (zb ? 2 : 4), ab_row = size_t(kq::kPfAbPitch) * 4,
                 y_row = size_t(c_.gdn_z_n()) * 2;
    GdnChunkBuffers gb;
    gb.k_heads = c_.gdn_k_heads;
    gb.v_heads = c_.gdn_v_heads;
    gb.gate_silu = c_.gate_silu;
    gb.intra = prefill::gdn_intra_variant(c_, had);
    gb.qkvz_bf16 = zb;
    gb.ab_pitch = kq::kPfAbPitch;
    gb.state = static_cast<float*>(b().gdn_state_layer(l));
    gb.ring = static_cast<uint16_t*>(b().conv_ring_layer(l));
    gb.small = L.gdn_small->ptr();
    gb.gated_norm_off = loader::q4_gdn_small(c_).gdn_off_gated_norm;
    size_t off = 0;
    const auto carve = [&](size_t bytes) {
      void* p = at(s_.gdn, off);
      off += bytes;
      return p;
    };
    gb.xb = carve(g.xb);
    gb.seed = carve(g.seed);
    gb.g = carve(g.g);
    gb.beta = carve(g.beta);
    gb.A = nullptr;
    gb.A2 = carve(g.A2);
    gb.w = carve(g.w);
    gb.u = carve(g.u);
    gb.o = carve(g.o);
    require(off == g.total() && (SR_ == s_.rows ? off == s_.gdn.size() : off <= s_.gdn.size()),
            "the GDN scratch is not gdn_scratch_sizes'");   // a narrower walk on a wider scratch: its first bytes
    const uint32_t K = c_.gdn_z_n();
    if (had) gb.had_sgn = s_.i8->signs_f32(K).as<float>();
    gb.had_f32 = had && pf_fp32(d_, prefill::kQ4Head, tp_);
    std::vector<GdnCall> calls;
    for (uint32_t p = 0; p < C_; p += w) {
      gb.qkvz = run_rows(s_.partials, qkvz_row) + p * qkvz_row;
      gb.ab = reinterpret_cast<const float*>((ab_ ? ab_ : run_rows(s_.ab, ab_row)) + p * ab_row) +
              (tp_ ? tp_ab_col(c_, tp_->rank) : 0);
      if (had) {
        gb.xq = run_rows(s_.i8->xq(), K) + size_t(p) * K;
        gb.xs = reinterpret_cast<float*>(run_rows(s_.i8->xs(), 4) + size_t(p) * 4);
      } else {
        gb.y = reinterpret_cast<uint16_t*>(run_rows(s_.attn_out, y_row) + p * y_row);
      }
      calls.push_back({gb, pos_ + p, std::min(w, C_ - p)});
    }
    gdn_calls_q4(cx_, kc_, calls);
    n_ += gdn_rows_launches(c_.gdn_v_heads, C_);
  }

  void qsa(uint32_t l, const loader::Q4Layer& L) {
    require(L.qsa_qkvg && L.qsa_idx && L.qsa_o && L.qsa_small, "QSA layer " + std::to_string(l) + " is not loaded");
    require(L.qsa_qkvg->shape.N == c_.qkvg_n() && L.qsa_idx->shape.N == d_.idx_n() &&
                L.qsa_idx->kind == model::WeightKind::Bf16,
            "QSA layer " + std::to_string(l) + "'s projections");
    require(bool(part_.rope), "a QSA layer on a device without the RoPE table");
    if (split_) {   // tp, the indexer split by rows: its copy rides beside q||gate||k||v; tp_rest attends
      indexer(l, L);
      qkv(l, L);
      attend_ = true;
      return;
    }
    if (runs_.empty()) {
      qkv(l, L);
      indexer(l, L);
      attend(l);
      return;
    }
    mixer_in(*L.qsa_qkvg, pf_ld(c_.qkvg_n()));
    idx_linear(L);
    run_each(
        [&] {
          prep(l, L);
          idx_rows(l, L);
          attend_rows(l);
        },
        l);
    attend_out(l);
  }
  // q||gate||k||v and the attention prep (q16, every row's K / V at its position).
  void qkv(uint32_t l, const loader::Q4Layer& L) {
    mixer_in(*L.qsa_qkvg, pf_ld(c_.qkvg_n()));
    prep(l, L);
  }
  // the attention prep over the chunk's (a run's) rows of q||gate||k||v
  void prep(uint32_t l, const loader::Q4Layer& L) {
    void* part = run_rows(s_.partials, size_t(pf_ld(c_.qkvg_n())) * 4);
    void* q16 = run_rows(s_.q16, size_t(c_.q_heads) * d_.head_dim * 2);
    // pf_attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v) q16 - grid (24 + 2, C); the gate
    // is read by pf_attn_gate straight from the partials (no attn_gate write)
    // d_.kv8: kv8.cl's PF = 1 writer - q16 the ROTATED q, K / V rotated int8 + their scales
    const std::string prep_v =
        tp_ ? kq::tp_pf_attn_prep_variant(sh()) : kq::pf_attn_prep_q4_variant(sh());
    // the int8 pass over the int8 cache on a chunk without dense rows (i8s()): q as int8 + its scales (in ab: a||b's
    // rows are GDN's) for the sparse rows' int8 scores
    if (i8s())
      launch(kv_kernel(kq::kv8_variant(prep_v) + "_I8S", "attn_prep_kv8", 11, media_ != nullptr), c_.q_heads + c_.kv_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(q16), PtrArg(nullptr), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l)),
              PtrArg(b().k_scale_layer(l)), PtrArg(b().v_scale_layer(l)), PtrArg(s_.ab.ptr())});
    else if (d_.kv8)
      launch(kv_kernel(kq::kv8_variant(prep_v), "attn_prep_kv8", 10, media_ != nullptr), c_.q_heads + c_.kv_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(q16), PtrArg(nullptr), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l)),
              PtrArg(b().k_scale_layer(l)), PtrArg(b().v_scale_layer(l))});
    else
      launch(kv_kernel(prep_v, "pf_attn_prep", 8, media_ != nullptr), c_.q_heads + c_.kv_heads, C_, 1,
             {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(q16), PtrArg(nullptr), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l))});
    prefill::profile_wait(cx_, Phase::kAttnPrep);
  }
  // The indexer: its keys and queries of every row, then the scoring and the selection of the sparse rows - every row,
  // or (the row split) this card's under its row Control, whose selection rows then go to the peer.
  void indexer(uint32_t l, const loader::Q4Layer& L) {
    idx_linear(L);
    idx_rows(l, L);
  }
  void idx_linear(const loader::Q4Layer& L) {
    slabs(false, L.qsa_idx->mem.ptr(), nullptr, d_.hidden, d_.idx_n(), x_(), s_.idx_f32.ptr(), pf_ld(d_.idx_n()));
  }
  // the indexer past its linear over the chunk's (a run's) rows
  void idx_rows(uint32_t l, const loader::Q4Layer& L) {
    const uint32_t qi = d_.qsa_before(l);
    void* idx_f32 = run_rows(s_.idx_f32, size_t(pf_ld(d_.idx_n())) * 4);
    const std::string qv = kq::pf_qsa_variant(R_, false, sh());
    // q4_qsa_prep(ctrl, idx_f32, small, rope, idx_q, tail, idx_keys[, rpos]) _PF - grid (5, C)
    launch(kv_kernel(qv, "q4_qsa_prep", 7, media_ != nullptr), d_.idx_heads + 1, C_, 1,
           {PtrArg(ctrl()), PtrArg(idx_f32), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
            PtrArg(idx_q_()), PtrArg(b().tail_layer(l)), PtrArg(b().idx_keys_layer(l))});
    // q4_qsa_ring(ctrl, idx_f32, tail) - grid (1, 8): the last min(8, C) raw keys, after every read of the ring
    const auto ring = [&] {
      launch(kc_(qv, "q4_qsa_ring"), 1, kIdxTail, 1, {PtrArg(ctl_), PtrArg(idx_f32), PtrArg(b().tail_layer(l))});
    };
    const uint32_t sparse = C_ - dense_;
    const uint32_t stride = b().max_len / d_.idx_compress;
    // the rows scored and selected here: every row, or (the row split) this card's
    const uint32_t cut = tp_rows_cut(C_), r0 = split_ && tp_->rank == 1 ? cut : 0,
                   n = !split_ ? C_ : tp_->rank == 1 ? C_ - cut : cut;
    const size_t lrow = size_t(kListRow) * 4;
    uint8_t* lists = static_cast<uint8_t*>(lists_(qi)) + (ro_ + r0) * lrow;
    if (sparse > 0 && !injected_) {
      if (split_) ctrl_ = tp_->rctl;   // pos = row r0's, n_active = n
      // q4_qsa_score(ctrl, idx_q, idx_keys, scores, stride) _PF - grid (ceil(nb / 256), ceil(n / 4)), nb the last row's
      // complete blocks; work-groups past their rows' blocks exit on their first instruction
      float* const q_r0 = reinterpret_cast<float*>(idx_q_()) + size_t(r0) * d_.idx_heads * d_.idx_dim;
      cx_.group({ctl_}, [&] {   // the scores read the keys and queries, not the raw keys the ring keeps
        ring();
        launch(kv_kernel(qv, "q4_qsa_score", 5), ((pos_ + r0 + n) / kq::kBlock + kq::kScoreWg - 1) / kq::kScoreWg,
               kq::pf_score_groups(n), 1,
               {PtrArg(ctrl()), PtrArg(q_r0), PtrArg(b().idx_keys_layer(l)), PtrArg(s_.scores.ptr()), arg_val(stride)});
      });
      void* const diag = at(s_.diag, pf_diag_at(qi, R_) + size_t(ro_ + r0) * 8);
      if (pf_select_deep(pos_, C_)) {
        // q4_qsa_cand(ctrl, scores, stride, cand) - grid (kSelG, n), then q4_qsa_select_cand(ctrl, scores, stride,
        // cand, list, diag) - grid (1, n): the candidates after the chunk's score rows
        void* const cand = static_cast<uint8_t*>(s_.scores.ptr()) + size_t(C_) * stride * 4;
        launch(kc_(qv, "q4_qsa_cand"), kq::kSelG, n, 1,
               {PtrArg(ctrl()), PtrArg(s_.scores.ptr()), arg_val(stride), PtrArg(cand)});
        launch(kc_(qv, "q4_qsa_select_cand"), 1, n, 1,
               {PtrArg(ctrl()), PtrArg(s_.scores.ptr()), arg_val(stride), PtrArg(cand), PtrArg(lists), PtrArg(diag)});
      } else {
        // q4_qsa_select(ctrl, scores, stride, list, diag) - grid (1, n): decode's rule per row
        launch(kc_(qv, "q4_qsa_select"), 1, n, 1,
               {PtrArg(ctrl()), PtrArg(s_.scores.ptr()), arg_val(stride), PtrArg(lists), PtrArg(diag)});
      }
      ctrl_ = ctl_;
    } else {
      ring();
    }
    prefill::profile_wait(cx_, Phase::kAttnPrep);
    if (!split_) return;
    // this card's selection rows into the same rows of the peer's: with the copy engine as their blocks alone (2 KB a
    // row of the list's 8 KB), each at the start of its row there - tp_rest unpacks them in place
    uint8_t* dst = static_cast<uint8_t*>(tp_->peer_lists) + (tp_->lists ? 0 : pf_list_at(qi, R_)) + r0 * lrow;
    const size_t bytes = size_t(n) * lrow;
    const uint32_t r = tp_->rank;
    if (tp_->bcs) {
      launch(kc_(qv, "q4_qsa_pack"), 1, n, 1, {PtrArg(lists), PtrArg(tp_->packed), arg_val(pos_ + r0), arg_val(n)});
      ze_event_handle_t ready = signalled(row_at(6 + r, unit_));
      const ze_copy_region_t rg{0, 0, 0, kListPacked * 4, n, 1};
      ZE_CHECK(zeCommandListAppendMemoryCopyRegion(tp_->bcs, dst, &rg, uint32_t(lrow), 0, tp_->packed, &rg,
                                                   kListPacked * 4, 0, lists_ev(4 + r), 1, &ready));
      left(row_at(4 + r, unit_));
    } else {
      cx_.copy(dst, lists, bytes);
      cx_.signal(lists_ev(4 + r));
    }
  }
  // A QSA layer after its selection: the dense rows' flash, the sparse rows' attention over their lists, the gate,
  // o_proj (and tp's crossing).
  void attend(uint32_t l) {
    attend_rows(l);
    attend_out(l);
  }
  // the dense rows' flash and the sparse rows' attention of the chunk's (a run's) rows into o
  void attend_rows(uint32_t l) {
    attend_dense(l);
    attend_sparse(l, 0, C_);
    prefill::profile_wait(cx_, Phase::kAttnFlash);
  }
  // The gate reads O as fp32 [heads][SR_][256]. Use the same stride in attention
  // so short chunks leave the lent tail untouched.
  void* q16_() const { return run_rows(s_.q16, size_t(c_.q_heads) * d_.head_dim * 2); }
  void* o_() const { return run_rows(s_.o, size_t(d_.head_dim) * 4); }
  // d_.kv8: the int8 rows and their scales - kv8.cl's flash for the dense rows (pf_flash_attn's
  // tiling, the scales in the score and in P), q4_pf_sparse_attn's KV8_I8S builds (int8 scores), kv8.cl's gate
  // (un-rotation first)
  void attend_dense(uint32_t l) {
    if (dense_ == 0) return;
    // pf_flash_attn(Q, Kc, Vc, O, pos, C, rows) _Q24KV2 - grid (ceil(dense / 8), 2 kv heads, GQA 12 / HPW 6): the
    // dense rows [0, dense) - causal over depth pos + dense; int8: pf_flash_attn_kv8(Q, Kc, Ks, Vc, Vs, O, pos, C, rows)
    const std::string fv = tp_ ? kq::tp_pf_flash_variant(sh()) : kq::pf_flash_q4_variant(sh());
    const uint32_t gx = (dense_ + kq::kPfFlashRpw - 1) / kq::kPfFlashRpw,
                   gz = c_.q_heads / c_.kv_heads / kq::pf_flash_hpw(c_.q_heads / c_.kv_heads);
    if (d_.kv8)
      launch(kv_kernel(kq::kv8_variant(fv), "pf_flash_attn_kv8", 9), gx, c_.kv_heads, gz,
             {PtrArg(q16_()), PtrArg(b().k_layer(l)), PtrArg(b().k_scale_layer(l)), PtrArg(b().v_layer(l)),
              PtrArg(b().v_scale_layer(l)), PtrArg(o_()), arg_val(pos_), arg_val(dense_), arg_val(SR_)});
    else
      launch(kv_kernel(fv, "pf_flash_attn", 7), gx, c_.kv_heads, gz,
             {PtrArg(q16_()), PtrArg(b().k_layer(l)), PtrArg(b().v_layer(l)), PtrArg(o_()), arg_val(pos_),
              arg_val(dense_), arg_val(SR_)});
  }
  // The sparse rows of the chunk's rows [lo, hi), each over its own selection row; nothing when they are all dense.
  // q4_pf_sparse_attn(Q, Kc, Vc, lists, O, r0, rows[, Ks, Vs]) - grid (its rows, 2 kv heads), after the flash (whose
  // last 8-row group may write rows past `dense`)
  void attend_sparse(uint32_t l, uint32_t lo, uint32_t hi) {
    lo = std::max(lo, dense_);
    if (lo >= hi) return;
    void* lists = static_cast<uint8_t*>(lists_(d_.qsa_before(l))) + size_t(ro_) * kListRow * 4;
    void* kv_k = b().k_layer(l);
    void* kv_v = b().v_layer(l);
    const std::string sv = tp_ ? kq::tp_pf_sparse_attn_variant(sh()) : kq::pf_sparse_attn_variant(sh());
    if (i8s())
      launch(kv_kernel(kq::kv8_variant(sv) + "_I8S", "q4_pf_sparse_attn", 10), hi - lo, c_.kv_heads, 1,
             {PtrArg(q16_()), PtrArg(kv_k), PtrArg(kv_v), PtrArg(lists), PtrArg(o_()), arg_val(lo), arg_val(SR_),
              PtrArg(b().k_scale_layer(l)), PtrArg(b().v_scale_layer(l)), PtrArg(s_.ab.ptr())});
    else if (d_.kv8)   // the bf16 q (`l0`, or a chunk with dense rows): int8 scores on q quantised in the kernel
      launch(kv_kernel(kq::kv8_variant(sv) + "_I8SQ", "q4_pf_sparse_attn", 9), hi - lo, c_.kv_heads, 1,
             {PtrArg(q16_()), PtrArg(kv_k), PtrArg(kv_v), PtrArg(lists), PtrArg(o_()), arg_val(lo), arg_val(SR_),
              PtrArg(b().k_scale_layer(l)), PtrArg(b().v_scale_layer(l))});
    else
      launch(kv_kernel(sv, "q4_pf_sparse_attn", 7), hi - lo, c_.kv_heads, 1,
             {PtrArg(q16_()), PtrArg(kv_k), PtrArg(kv_v), PtrArg(lists), PtrArg(o_()), arg_val(lo), arg_val(SR_)});
  }
  // the gate over every row of the chunk (the pass), then o_proj (and tp's crossing)
  void attend_out(uint32_t l) {
    const loader::Q4Layer& L = part_.layer(l);
    // pf_attn_gate(o, qkv_partials, out, stride_h) _Q24KV2 - grid (24, C): out = rne(rne(o) x sigmoid(gate)); int8:
    // pf_attn_gate_kv8, the same arguments, o un-rotated first
    const std::string gv = tp_ ? kq::tp_pf_gate_variant(sh()) : kq::pf_gate_q4_variant(sh());
    // the int8 pass: the gate's rows rotated and quantised straight into o_proj's int8 activations (pf_attn_gate_had /
    // _kv8_had, the words and scales pf_quant_had makes of attn_out) - grid (1, C), a row a work-group
    if (i8_linear(*L.qsa_o)) {
      const uint32_t K = L.qsa_o->shape.K;
      const bool f32 = pf_fp32(d_, prefill::kQ4Gate, tp_);   // the gate's fp32 product rotated (_F32)
      launch(d_.kv8 ? kc_(kernels::fp32_form(kq::kv8_variant(gv), f32), "pf_attn_gate_kv8_had")
                    : kc_(kernels::fp32_form(gv, f32), "pf_attn_gate_had"),
             1, C_, 1,
             {PtrArg(s_.o.ptr()), PtrArg(s_.partials.ptr()), PtrArg(s_.i8->signs_f32(K).ptr()),
              PtrArg(s_.i8->xq().ptr()), PtrArg(s_.i8->xs().ptr()), arg_val(uint32_t(SR_ * d_.head_dim))});
      mixer_out(*L.qsa_o, true);
      return;
    }
    launch(d_.kv8 ? kc_(kq::kv8_variant(gv), "pf_attn_gate_kv8") : kc_(gv, "pf_attn_gate"), c_.q_heads, C_, 1,
           {PtrArg(s_.o.ptr()), PtrArg(s_.partials.ptr()), PtrArg(s_.attn_out.ptr()), arg_val(uint32_t(SR_ * d_.head_dim))});
    mixer_out(*L.qsa_o);
  }

  // Layer l's route rows from `row0` (its rows of s_.routes).
  uint8_t* route_at(uint32_t l, uint32_t row0) const {
    return at(s_.routes, pf_route_at(l, R_) + size_t(row0) * kRouteWords * 4);
  }
  // The router over `rows` rows of x from `x` into the route rows from `row0`: the dense GEMM, rows at pitch
  // kPfRouterPitch (768); q4_route's _P<pitch> build (decode's arithmetic, ROUTE_LN = the pitch, one sub-group a
  // token) reads row m. Under the row split each card routes its own rows (tp_hc) - the same GEMM and q4_route on
  // a row's x, so the rows are the whole walk's.
  void route(uint32_t l, const loader::Q4Layer& L, const void* x, uint32_t rows, uint32_t row0) {
    tiled_gemm(*L.router, s_.logits.as<float>(), x, rows);
    launch(kc_(kq::pf_route_gemm_variant(sh()), "q4_route"), 1, rows, 1,
           {PtrArg(s_.logits.ptr()), PtrArg(route_at(l, row0))});
    prefill::profile_wait(cx_, Phase::kMoeRoute);
  }
  // The MoE block whole, or an int3 layer's in two parts (tp_block, tp_finish) around the crossing of the rotation block
  // that lies across the cut: Up the sort, gate||up and this card's half of that block, Down the rotation from both
  // halves, the down and the combine.
  enum class MoePart { Whole, Up, Down };
  // The scratch's bytes the two parts share (pf_rot_keep)
  void* kept(size_t off) const { return at(s_.xg, off); }
  // An int3 layer's rotation launch. Whole: the words go straight into the peer's box and the kernel waits for the
  // peer's. In two parts the `_PARTS` binary: Up (a spin limit of 0: send only) puts the half block's words into this
  // card's staging rows and writes nothing else, one sub-group a row; Down finds the peer's words in the box and sends
  // nothing.
  struct RotMail {
    const char* suffix;
    uint32_t gx;
    void* put;
    uint32_t spin;
  };
  RotMail rot_mail(MoePart part) const {
    if (part == MoePart::Up) return {"_PARTS", 1, kept(pf_rot_keep(c_, R_).send), 0};
    if (part == MoePart::Down) return {"_PARTS", kq::kRotTpGroups, nullptr, tp::spin_rounds(tp::Wait::Rotation, tp_->spin_limit)};
    return {"", kq::kRotTpGroups, tp_->peer_rot_box, tp::spin_rounds(tp::Wait::Rotation, tp_->spin_limit)};
  }
  // An int3 layer's SwiGLU rows rotated in place: q4_rot_h(h, hdr, peer_box, box, state, spin_limit, rank, 0) - grid
  // (3, the routed rows' bound): the routed rows (hdr[1] of them), the block across the cut through the chunk's mailbox
  void rot_h_tp(uint32_t tmax, void* h, MoePart part) {
    const RotMail m = rot_mail(part);
    launch(kc_(kq::tp_pf_rot_h_variant(sh()) + m.suffix, "q4_rot_h"), m.gx, tmax * kPfTm, 1,
           {PtrArg(h), PtrArg(s_.hdr.ptr()), PtrArg(m.put), PtrArg(tp_->rot_box), PtrArg(tp_->state), arg_val(m.spin),
            arg_val(tp_->rank), arg_val(0u)});
  }

  // The first part and its crossing (tp_finish: the second)
  void moe_up(uint32_t l, const loader::Q4Layer& L) {
    moe(l, L, MoePart::Up);
    // the route rows this card made (without the row split: every row) beside the peer's in the chunk's landing rows:
    // the next chunk's router writes over the layer's before tp_finish combines by them
    cx_.copy(static_cast<uint8_t*>(tp_->routes) + size_t(r0_) * kRouteWords * 4, route_at(l, r0_),
             size_t(mine_) * kRouteWords * 4);
    send_rows(kept(pf_rot_keep(c_, R_).send), tp_->peer_rot_box, size_t(pf_routed_rows(d_, C_)) * 64 * 4, 12, 2 * l + 1);
  }

  void moe(uint32_t l, const loader::Q4Layer& L, MoePart part = MoePart::Whole) {
    const bool up = part != MoePart::Down, down = part != MoePart::Up;
    require(L.router->shape.N == d_.router_n() && L.router->shape.K == d_.hidden && L.router->kind == model::WeightKind::Bf16,
            "the router is not bf16 [528][2560]");
    void* rt = up ? route_at(l, 0) : tp_->routes;   // Down: the chunk's own copy (tp_block)
    if (up && !std::exchange(routed_, false)) route(l, L, x_(), C_, 0);
    const uint32_t tmax = pf_tiles(d_, C_);
    const std::string v = kq::pf_moe_variant(sh());
    if (up) {
      // pf_moe_sort_mw (bitwise q4_pf_sort's buffers) + its work items
      const std::string sv = kernels::pf_moe_sort_mw_variant(d_.experts, d_.top_k);
      const uint32_t nblk = (C_ + 63) / 64, ib = pf_items_padded(d_, C_);   // the int8 down pairs items a work-group
      launch(kc_(sv, "pf_moe_hist"), nblk, 1, 1, {PtrArg(rt), PtrArg(s_.cnt.ptr()), arg_val(C_)});
      launch(kc_(sv, "pf_moe_scan"), 1, 1, 1,
             {PtrArg(s_.cnt.ptr()), PtrArg(s_.hdr.ptr()), PtrArg(s_.tiles.ptr()), PtrArg(s_.row_tok.ptr()),
              PtrArg(s_.items.ptr()), arg_val(C_), arg_val(tmax), arg_val(ib)});
      launch(kc_(sv, "pf_moe_scatter"), nblk, 1, 1,
             {PtrArg(rt), PtrArg(s_.cnt.ptr()), PtrArg(s_.row_tok.ptr()), PtrArg(s_.pair_row.ptr()), arg_val(C_)});
    }
    if (MoeCounts& mc = moe_counts(); up && mc.path && (!tp_ || tp_->rank == 0)) {
      if (!mc.buf) {
        const ze_host_mem_alloc_desc_t hd{ZE_STRUCTURE_TYPE_HOST_MEM_ALLOC_DESC, nullptr, 0};
        mc.ctx = cx_.ze_context();
        void* p = nullptr;
        ZE_CHECK(zeMemAllocHost(mc.ctx, &hd, mc.cap * 4, 64, &p));
        mc.buf = static_cast<uint32_t*>(p);
      }
      if (mc.used + 4 + d_.experts <= mc.cap) {
        uint32_t* r = mc.buf + mc.used;
        r[0] = l;
        r[1] = pos_;
        r[2] = C_;
        r[3] = d_.experts;
        cx_.copy(r + 4, static_cast<const uint32_t*>(s_.hdr.ptr()) + kHdrCount, size_t(d_.experts) * 4);
        mc.used += 4 + d_.experts;
      }
    }
    prefill::profile_wait(cx_, Phase::kMoeSort);
    // the _AIX gate||up (pf_moe_aix: q4m's and Flash-Next's widths, from kQ4AixMinRows rows; a tp card at q4m's half):
    // every row read from x through row_tok, no gather.
    // i8: the int8 pass's experts on the int8 DPAS (kq::pf_moe_i8): the chunk's x to int8 a token and 64-k group
    // (pf_moe_i8_quant: xq and its scales in the partials, idle in the MoE block), read in place through row_tok by
    // pf_moe_i8_gu, whose epilogue writes h as int8 a row and 64-column group (hq, hs: one card in the partials past
    // xq, a tp card in xg, the gather's rows, idle here), and pf_moe_i8_dn over them. The shared expert's rows bf16 to
    // h where a bf16 down reads them: one card's (kq::pf_moe_i8_shared_bf16, the bf16 down over its items after the int8
    // one) and a tp card's combine down.
    // x3: an int3 layer (a tp card's; Flash-Next's export rotates the routed experts' inputs) - the _X3 binaries over
    // the chunk's x rotated (q4_rot_x into the partials, idle here): bf16, the routed rows gathered from there; int8,
    // its rows quantised beside x's (xqr / xsr). The SwiGLU rows rotated in place before the down (q4_rot_h, the block
    // across the cut through the chunk's mailbox, or over the copy engine between the block's two parts: MoePart) - the
    // int8 pass's h bf16 for it, then pf_moe_i8_hquant. The shared expert reads x and its h rows stay as they are.
    const bool x3 = tp_ && d_.forms.int3(l);
    const bool aix = !x3 && pf_moe_aix(c_, C_), i8 = kq::pf_moe_i8(c_);
    const bool cmb = !x3 && tp_ && kq::tp_pf_moe_cmb(sh(), C_);
    const bool shb = !x3 && kq::pf_moe_i8_shared_bf16(c_);
    const bool tsh = !x3 && tp_ && kq::tp_pf_moe_i8_shared_bf16(c_);   // and below 1024 rows its own down (shb's)
    const bool tbl = L.expert_row != nullptr;
    uint8_t* const pq = static_cast<uint8_t*>(s_.partials.ptr());
    // the fp32 operands (fin_operands): x's int8 rows and scales from the fin (q4_expert_x), an int3 layer's rotated
    // ones from q4_rot_x_quant (q4_int3); the SwiGLU's h kept fp32 into its quantiser (q4_expert_h; an int3 layer's
    // under q4_int3, its routed rows fp32 into q4_rot_h_quant)
    const bool fx = up && std::exchange(xe8_, false), fr = up ? std::exchange(xr8_, false) && x3 : rot_f32_;
    if (part == MoePart::Up) rot_f32_ = fr;
    const bool fh = x3 ? fr : pf_fp32(d_, prefill::kQ4ExpertH, tp_);
    const PfXRows xl = pf_x_rows(d_, SR_);
    uint8_t* xq = fx ? xat(xl.q) : pq;
    float* xs = reinterpret_cast<float*>(fx ? xat(xl.s) : pq + size_t(C_) * d_.hidden);
    const size_t RT = size_t(tmax) * kPfTm;
    // the block in two parts: h's rows and their int8 where the chunks between the parts write nothing. The bf16
    // gate||up writes h beside its gathered rows in xg, so its rows are copied behind them
    const PfRotKeep keep = part == MoePart::Whole ? PfRotKeep{} : pf_rot_keep(c_, R_);
    void* const h = part == MoePart::Whole || (up && !fr) ? s_.h.ptr() : kept(keep.h);
    uint8_t* hq = tp_ ? static_cast<uint8_t*>(kept(keep.hq))
                      : pq + (size_t(C_) * (d_.hidden + d_.hidden / 64 * 4) + 63) / 64 * 64;
    float* hs = reinterpret_cast<float*>(hq + RT * c_.moe_inter);
    // x3 under int8: x_rot bf16, then its int8 rows and scales, past xq / xs in the partials (a tp card's hq is in xg)
    const size_t i8_xr = (size_t(C_) * (d_.hidden + d_.hidden / 64 * 4) + 63) / 64 * 64,
                 i8_xqr = i8_xr + size_t(C_) * d_.hidden * 2, i8_xsr = i8_xqr + size_t(C_) * d_.hidden;
    void* const xr8 = pq + i8_xr;
    uint8_t* const xqr = fr ? xat(xl.qr) : pq + i8_xqr;
    uint8_t* const xsr = fr ? xat(xl.sr) : pq + i8_xsr;
    if (part == MoePart::Up)
      require(x3 && tp_->bcs && keep.end <= s_.xg.size(), "the MoE block's two parts do not fit the scratch");
    if (!up) {
    } else if (i8) {
      require(s_.partials.size() >= size_t(C_) * (d_.hidden + d_.hidden / 64 * 4) &&
                  (tp_ ? s_.xg.size() >= RT * (c_.moe_inter + c_.moe_inter / 64 * 4)
                       : pq + s_.partials.size() >= hq + RT * (c_.moe_inter + c_.moe_inter / 64 * 4)),
              "the int8 rows of the experts do not fit the partials (one card) or xg (a tp card)");
      // pf_moe_i8_quant(x, xq, xs, C) - grid (C / 4)
      if (!fx)
        launch(kc_(x8(kq::pf_moe_i8_gu_variant(c_, tbl)), "pf_moe_i8_quant"),
               (C_ + kq::kPfMoeI8QuantRows - 1) / kq::kPfMoeI8QuantRows, 1, 1,
               {PtrArg(x_()), PtrArg(xq), PtrArg(xs), arg_val(C_)});
      if (x3 && !fr) {   // q4_rot_x(x, x_rot), then x_rot's int8 rows: pf_moe_i8_quant(x_rot, xqr, xsr, C)
        require(s_.partials.size() >= i8_xsr + size_t(C_) * d_.hidden / 64 * 4,
                "the rotated x rows and their int8 do not fit the partials");
        launch(kc_(kq::rot_x_variant(sh()), "q4_rot_x"), d_.hidden / kq::kRotBlock, C_, 1, {PtrArg(x_()), PtrArg(xr8)});
        launch(kc_(kq::pf_moe_i8_gu_variant(c_, tbl, true), "pf_moe_i8_quant"),
               (C_ + kq::kPfMoeI8QuantRows - 1) / kq::kPfMoeI8QuantRows, 1, 1,
               {PtrArg(xr8), PtrArg(xqr), PtrArg(xsr), arg_val(C_)});
      }
    } else if (!aix) {
      const void* gx_in = x_();
      const std::string rv = x3 ? rot_gather() : "";
      if (x3 && rv.empty()) {   // q4_rot_x(x, x_rot) - grid (hidden / 128, C)
        require(s_.partials.size() >= size_t(C_) * d_.hidden * 2, "the rotated x rows do not fit the partials");
        launch(kc_(kq::rot_x_variant(sh()), "q4_rot_x"), d_.hidden / kq::kRotBlock, C_, 1,
               {PtrArg(x_()), PtrArg(s_.partials.ptr())});
        gx_in = s_.partials.ptr();
      }
      // q4_pf_gather_routed(x, hdr, row_tok, xg) - grid (tmax x TM); the int4 shared expert's gate||up reads its
      // rows from x itself (the _SHX binaries), so the gather writes the routed rows only
      launch(kc_(rv.empty() ? v : rv, "q4_pf_gather_routed"), tmax * kPfTm, 1, 1,
             {PtrArg(gx_in), PtrArg(s_.hdr.ptr()), PtrArg(s_.row_tok.ptr()), PtrArg(s_.xg.ptr())});
    }
    prefill::profile_wait(cx_, Phase::kMoeGather);
    {
      // pf_moe_q4gemm over the work items, the int4 blocks read in place (bitwise the batch
      // walk)
      const uint32_t ib = pf_items(d_, C_);
      const uint32_t NG = 2 * c_.moe_inter;
      // The expert tier: with a table row the _TBL GEMMs read each block from its address - the
      // misses straight from pinned host memory, each block once a chunk at the bus rate
      const void* row = L.expert_row;
      if (staged(l)) {   // the read ahead: wait for the layer's copy, read through its staged row
        ring_feed(ring_->ev->handle(2 * (l - part_.first)));
        cx_.wait_event(ring_->ev->handle(2 * (l - part_.first)));
        row = ring_->rows + size_t(l - part_.first) * 2 * d_.experts * 8;
      }
      const void* w_gu = tbl ? row : L.gate_up->ptr();
      const void* w_dn = tbl ? static_cast<const uint8_t*>(row) + size_t(d_.experts) * 8 : L.down->ptr();
      // tp: the card's half of every expert - gate||up 2560 x 640 (128 columns a work-group), the
      // down over its K half into bf16 rows (yf), then the card's partial of the block's output
      l0::Kernel& gu =
          kc_(x8(tp_ ? kq::tp_pf_moe_gu_variant(tbl, sh(), x3) : kq::pf_moe_gu_variant(tbl, sh())), "pf_moe_q4gemm");
      l0::Kernel& dn = kc_(x8(tp_ ? kq::tp_pf_moe_dn_variant(tbl, sh(), x3)
                                  : kernels::pf_moe_q4gemm_variant(d_.moe_inter, d_.hidden, false, tbl)),
                           "pf_moe_q4gemm");
      const uint32_t gu_wg = tp_ ? kq::kTpPfGuWgN : kernels::pf_moe::kQ4WgN;
      l0::Kernel* gx =
          aix ? &kc_(x8(tp_ ? kq::tp_pf_moe_gu_aix_variant(tbl, sh()) : kq::pf_moe_gu_aix_variant(tbl, sh())), "pf_moe_q4gemm")
              : nullptr;
      if (tbl) {   // the host-memory experts are reached through the table row
        gu.indirect_host();
        dn.indirect_host();
        if (gx) gx->indirect_host();
      }
      const uint16_t* sig = kc_.silu_table(cx_);   // the gate||up's SiLU table (SILU_SIG)
      if (i8) {
        l0::Kernel& qg = kc_(x8(kernels::fp32_form(kq::pf_moe_i8_gu_variant(c_, tbl, x3), fh)), "pf_moe_i8_gu");
        l0::Kernel& qd = kc_(x8(kq::pf_moe_i8_dn_variant(c_, tbl, x3)), "pf_moe_i8_dn");
        if (tbl) {
          qg.indirect_host();
          qd.indirect_host();
        }
        const bool offload = host && tbl && L.mirror && !tp_ && !ring_ && fh && shb;
        if (offload)
          host->split(cx_, L, sig, C_, uint32_t(RT), pf_items_padded(d_, C_), xq, xs,
                      s_.row_tok.ptr(), s_.items.ptr());
        // pf_moe_i8_gu(items, xq, xs, W, W_sh, h, hq, hs, row_tok, bf16_rows, sig [, xqr, xsr]) - grid (N / its
        // columns, items); x3: every row's h bf16 (bf16_rows 2) for the rotation, then pf_moe_i8_hquant
        if (!up) {
        } else if (x3)
          launch(qg, NG / kq::pf_moe_i8_gu_cols(c_.experts, NG), ib, 1,
                 {PtrArg(s_.items.ptr()), PtrArg(xq), PtrArg(xs), PtrArg(w_gu), PtrArg(L.shared->ptr()),
                  PtrArg(h), PtrArg(hq), PtrArg(hs), PtrArg(s_.row_tok.ptr()), arg_val(2u), PtrArg(sig),
                  PtrArg(xqr), PtrArg(xsr)});
        else
          launch(qg, NG / kq::pf_moe_i8_gu_cols(c_.experts, NG), ib, 1,
                 {PtrArg(s_.items.ptr()), PtrArg(xq), PtrArg(xs), PtrArg(w_gu), PtrArg(L.shared->ptr()),
                  PtrArg(s_.h.ptr()), PtrArg(hq), PtrArg(hs), PtrArg(s_.row_tok.ptr()),
                  arg_val(cmb || shb || tsh ? 1u : 0u), PtrArg(sig)});
        prefill::profile_wait(cx_, Phase::kMoeGemm);
        if (x3 && fr) {   // q4_rot_h_quant(h, hdr, hq, hs, the mailbox's), q4_rot_h's grid: the routed rows' fp32 h
          const RotMail m = rot_mail(part);
          launch(kc_(kq::tp_pf_rot_h_quant_variant(sh()) + m.suffix, "q4_rot_h_quant"), m.gx, tmax * kPfTm, 1,
                 {PtrArg(h), PtrArg(s_.hdr.ptr()), PtrArg(hq), PtrArg(hs), PtrArg(m.put), PtrArg(tp_->rot_box),
                  PtrArg(tp_->state), arg_val(m.spin), arg_val(tp_->rank), arg_val(0u)});
        } else if (x3) {
          if (part == MoePart::Up) cx_.copy(kept(keep.h), h, RT * c_.moe_inter * 2);
          rot_h_tp(tmax, h, part);
          // pf_moe_i8_hquant(h, hq, hs, rows) - grid (rows / 4): every row (the shared ones as the epilogue's)
          if (down)
            launch(kc_(kq::pf_moe_i8_gu_variant(c_, tbl, true), "pf_moe_i8_hquant"), uint32_t((RT + 3) / 4), 1, 1,
                   {PtrArg(h), PtrArg(hq), PtrArg(hs), arg_val(uint32_t(RT))});
        }
        if (!down) return;
        // pf_moe_i8_dn(items, hq, hs, W, W_sh, out) - grid (hidden / its columns, items / kPfMoeI8Wgm)
        launch(qd, d_.hidden / kq::kPfMoeI8DnCols, pf_items_padded(d_, C_) / kq::kPfMoeI8Wgm, 1,
               {PtrArg(s_.items.ptr()), PtrArg(hq), PtrArg(hs), PtrArg(w_dn),
                PtrArg(cmb || shb || tsh ? nullptr : at(*L.shared, L.shared_down_offset)),
                PtrArg(tp_ ? static_cast<void*>(tp_->yf) : s_.xg.ptr())});
        if (shb || (tsh && !cmb)) {   // the shared expert's down over its bf16 rows (W null: its items only)
          prefill::profile_wait(cx_, Phase::kMoeGemm);
          launch(dn, d_.hidden / kernels::pf_moe::kQ4WgN, ib, 1,
                 {PtrArg(s_.items.ptr()), PtrArg(s_.h.ptr()), PtrArg(nullptr),
                  PtrArg(at(*L.shared, L.shared_down_offset)), PtrArg(tp_ ? static_cast<void*>(tp_->yf) : s_.xg.ptr())});
        }
        if (offload) host->finish(cx_, s_.xg.as<uint16_t>());
      } else if (aix) {
        launch(*gx, NG / (tp_ ? kq::tp_pf_moe_gu_aix_cols(sh()) : kq::pf_moe_gu_aix_cols(sh())), ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(x_()), PtrArg(w_gu), PtrArg(L.shared->ptr()), PtrArg(s_.h.ptr()),
                PtrArg(s_.row_tok.ptr()), PtrArg(sig)});
      } else if (up) {
        launch(gu, NG / gu_wg, ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(s_.xg.ptr()), PtrArg(w_gu),
                PtrArg(L.shared->ptr()), PtrArg(s_.h.ptr()), PtrArg(x_()), PtrArg(s_.hdr.ptr()), PtrArg(sig)});
      }
      if (x3 && !i8) {
        prefill::profile_wait(cx_, Phase::kMoeGemm);
        if (part == MoePart::Up) cx_.copy(kept(keep.h), h, RT * c_.moe_inter * 2);
        rot_h_tp(tmax, h, part);
        if (!down) return;
      }
      if (!i8) {
        prefill::profile_wait(cx_, Phase::kMoeGemm);
        // tp at q4m's widths past 1024 rows: the down over the routed rows only (no W_sh); the shared expert's down
        // below carries the combine
        launch(dn, d_.hidden / kernels::pf_moe::kQ4WgN, ib, 1,
               {PtrArg(s_.items.ptr()), PtrArg(h), PtrArg(w_dn),
                PtrArg(cmb ? nullptr : at(*L.shared, L.shared_down_offset)),
                PtrArg(tp_ ? static_cast<void*>(tp_->yf) : s_.xg.ptr())});
      }
      prefill::profile_wait(cx_, Phase::kMoeGemm);
      if (ring_ && ring_->issue_rest) {   // the layer's buffer is free: the layer two on copies into it
        ze_event_handle_t released = ring_->ev->handle(2 * (l - part_.first) + 1);
        cx_.signal(released);
        if (l + 2 < part_.end) ring_copy(l + 2, released);
      }
    }
    if (tp_) {
      if (cmb)   // pf_moe_q4gemm _CMB(-, h, -, W_sh, out, hdr, route, pair_row, yf) - grid (2048 / 256, ceil(C / 64))
        launch(kc_(x8(kq::tp_pf_moe_cmb_variant(sh())), "pf_moe_q4gemm"), d_.hidden / kernels::pf_moe::kQ4WgN,
               (C_ + kernels::pf_moe::kItemM - 1) / kernels::pf_moe::kItemM, 1,
               {PtrArg(nullptr), PtrArg(s_.h.ptr()), PtrArg(nullptr), PtrArg(at(*L.shared, L.shared_down_offset)),
                PtrArg(row_out(true)), PtrArg(s_.hdr.ptr()), PtrArg(rt), PtrArg(s_.pair_row.ptr()), PtrArg(tp_->yf)});
      else   // q4_pf_moe_combine_tp(route, hdr, pair_row, yf, out, C) - grid (2560 / 512, C): the card's bf16 partial
             // into its fold slice, then the crossing
        launch(kc_(kq::tp_pf_combine_variant(sh()), "q4_pf_moe_combine_tp"), d_.hidden / kq::kPfCombineCols, C_, 1,
               {PtrArg(rt), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr()), PtrArg(tp_->yf), PtrArg(row_out(true)),
                arg_val(C_)});
      prefill::profile_wait(cx_, Phase::kMoeCombine);
      src_ = HcSrc::Halves;
      cross(true);
      return;
    }
    if (pf_fold_moe(d_, l, part_.end)) {
      // The next layer's first HC reads the sorted rows while they are still in this walk's scratch.
      moe_route_ = rt;
      src_ = HcSrc::Y;
      y_slices_ = false;
      return;
    }
    // q4_pf_moe_combine(route, hdr, pair_row, y, out, C) - grid (2560 / 512, C): the block's y (NOT folded into H)
    launch(kc_(v, "q4_pf_moe_combine"), d_.hidden / kq::kPfCombineCols, C_, 1,
           {PtrArg(rt), PtrArg(s_.hdr.ptr()), PtrArg(s_.pair_row.ptr()), PtrArg(s_.xg.ptr()), PtrArg(y_()), arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kMoeCombine);
    src_ = HcSrc::Y;
    y_slices_ = false;
  }

  // A mixer's row-parallel linear (out_proj / o_proj) into the unit's output. tp: past kPfSmallMaxRows rows the card's
  // partial rounded once to bf16, as the MoE's (half the bytes to write, cross and fold; the small-M GEMM writes fp32
  // only; the int8 GEMM bf16 at every row count: the int8 sums' halves), then the crossing. The fp32 partials' fold (_S2) rounds each to bf16 first, so a row folds to the same bits
  // in a chunk of any row count (a prefix cache walk's short chunk at the grid point against the same rows inside a
  // longer one).
  // One card's MoE model past kPfSmallMaxRows: the partial written as bf16 too (pf_gemm_T0_B16 / pf_gemm_i8_B16, rne of
  // each fp32 sum) and folded as _Y - bitwise the _S1 fold's rne(0 + sum) (a GEMM's sum is never -0) at half the bytes
  // the GEMM writes and the fold reads (Qwen4-35B-A3B, 4096 rows: 2 x 16.8 MB a mixer).
  // `quantised`: the mixer's output rows are the int8 walk's xq / xs (pf_gated_head_had, pf_attn_gate_had)
  void mixer_out(const loader::DeviceWeight& w, bool quantised = false) {
    const bool halves = tp_ && (rows_ > prefill::kPfSmallMaxRows || i8_sums_);
    const bool bf16 = !tp_ && !d_.dense() && rows_ > prefill::kPfSmallMaxRows;
    slices_ = row_out(halves);
    linear(w, s_.attn_out.ptr(), slices_, pf_ld(d_.hidden), halves || bf16, quantised);
    src_ = halves ? HcSrc::Halves : bf16 ? HcSrc::Y : HcSrc::Slices;
    y_slices_ = bf16;
    if (tp_) cross(halves);
  }

  // --- the crossing (qwen4exp_prefill.h, Q4TpPrefill) --------------------------------------------
  // a dense model: down's fp32 slices (tp: the two cards'); tp's MoE: the cards' bf16 halves
  // (the int8 sums: added in tp_wait, one bf16 row set)
  HcSrc moe_src() const { return d_.dense() ? HcSrc::Slices : tp_ && !i8_sums_ ? HcSrc::Halves : HcSrc::Y; }
  // Where a row-parallel unit's output goes: the partials (one card), or this card's slice of the unit's fold slot.
  // `halves`: tp's MoE, whose slices are bf16 (the slot's first half).
  void* row_out(bool halves = false) const {
    if (!tp_) return s_.partials.ptr();
    const size_t off = size_t(tp_->rank) * R_ * d_.hidden;
    return halves ? static_cast<void*>(reinterpret_cast<uint16_t*>(tp_->fold[unit_ & 1u]) + off)
                  : static_cast<void*>(tp_->fold[unit_ & 1u] + off);
  }
  // This card's slice into the peer's slot and sent(rank, u); tp_wait appends the wait for the peer's, after the
  // peer's unit u has been appended (prefill_pair_tp), and points the next combine at the slot.
  // with the card's copy-engine list the compute list signals ready(rank, u) and the copy runs there
  // after it, beside the next unit's compute (the pair's other chunk), signalling sent(rank, u).
  void cross(bool halves = false) {
    const uint32_t u = unit_++, r = tp_->rank;
    require(u < tp_->units, "more row-parallel units than 2 x layers");
    // the row split: only the peer's rows of this card's slice (the peer folds those, this card its own)
    const uint32_t p0 = !rsplit_ ? 0 : r == 1 ? 0 : tp_rows_cut(C_), pn = rsplit_ ? C_ - mine_ : C_;
    const size_t e = halves ? 2 : 4, off = (size_t(r) * R_ + p0) * d_.hidden * e;   // bytes: the slices' element size
    void* dst = reinterpret_cast<uint8_t*>(tp_->peer_fold[u & 1u]) + off;
    const void* src = reinterpret_cast<const uint8_t*>(tp_->fold[u & 1u]) + off;
    const size_t bytes = size_t(pn) * d_.hidden * e;
    if (i8_sums_) {
      require(halves, "the int8 sums are made of bf16 halves");
      quantise_half(u);
      const TpI8Slot z = tp_i8_slot(d_, R_);
      const size_t g = d_.hidden / prefill::kTpI8Group * 4;
      uint8_t* const mine = reinterpret_cast<uint8_t*>(tp_->fold[u & 1u]);
      uint8_t* const peer = reinterpret_cast<uint8_t*>(tp_->peer_fold[u & 1u]);
      const size_t qo = z.q[r] + size_t(p0) * d_.hidden, so = z.s[r] + p0 * g;
      send_pieces({{mine + qo, peer + qo, size_t(pn) * d_.hidden}, {mine + so, peer + so, pn * g}},
                  row_at(2 + r, u), row_at(r, u));
      if (tp_->bcs && !rsplit_) ring_feed();
      return;
    }
    if (tp_->bcs) {
      ze_event_handle_t ready = signalled(row_at(2 + r, u));
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, dst, src, bytes, sent(r, u), 1, &ready));
      left(row_at(r, u));
      if (!rsplit_) ring_feed();   // the row split's go beside its blocks (tp_block)
    } else {
      cx_.copy(dst, src, bytes);
      cx_.signal(sent(r, u));
    }
  }
  // The int8 sums (tp_i8_sums.h; the slot's layout tp_i8_slot): this card's bf16 half of unit u to int8 rows and scales,
  // every row (the peer's cross, this card adds its own from them too) - pf_moe_i8_quant(x, xq, xs, C), grid (C / 4)
  void quantise_half(uint32_t u) {
    uint8_t* const f = reinterpret_cast<uint8_t*>(tp_->fold[u & 1u]);
    const TpI8Slot z = tp_i8_slot(d_, R_);
    const uint32_t r = tp_->rank;
    launch(kc_(x8(kq::pf_moe_i8_gu_variant(c_, false)), "pf_moe_i8_quant"),
           (C_ + kq::kPfMoeI8QuantRows - 1) / kq::kPfMoeI8QuantRows, 1, 1,
           {PtrArg(f + z.half[r]), PtrArg(f + z.q[r]), PtrArg(f + z.s[r]), arg_val(C_)});
    prefill::profile_wait(cx_, Phase::kMoeCombine);
  }
  // Both cards' halves of unit u added over this card's rows into the slot's bf16 sum, what the next combine folds (_Y):
  // pf_tp_sum_i8(q0, s0, q1, s1, out, rows), grid (rows / 4), card 0's half first
  void add_halves(uint32_t u) {
    uint8_t* const f = reinterpret_cast<uint8_t*>(tp_->fold[u & 1u]);
    const TpI8Slot z = tp_i8_slot(d_, R_);
    const size_t H = d_.hidden, g = H / prefill::kTpI8Group * 4, r0 = r0_;
    uint8_t* const sum = f + z.half[1 - tp_->rank];
    launch(kc_(kernels::pf_tp_i8_variant(d_.hidden), "pf_tp_sum_i8"),
           (mine_ + kernels::kPfTpI8Rows - 1) / kernels::kPfTpI8Rows, 1, 1,
           {PtrArg(f + z.q[0] + r0 * H), PtrArg(f + z.s[0] + r0 * g), PtrArg(f + z.q[1] + r0 * H),
            PtrArg(f + z.s[1] + r0 * g), PtrArg(sum + r0 * H * 2), arg_val(mine_)});
    prefill::profile_wait(cx_, Phase::kMoeCombine);
    src_ = HcSrc::Y;
    slices_ = sum;
    y_slices_ = true;
  }
  ze_event_handle_t sent(uint32_t card, uint32_t u) const { return tp_->ev->handle(tp_->ev_off + card * tp_->units + u); }
  // --- the host-memory experts read ahead (qwen4exp_prefill.h, Q4PfRing) -------------------------------------------------
  bool staged(uint32_t l) const { return ring_ && !ring_->segs[l - part_.first].empty(); }
  // Layer l's copies into its buffer on the ring's copy-engine list after `wait` (null: none), the last signalling
  // staged(l).
  void ring_copy(uint32_t l, ze_event_handle_t wait) {
    if (!staged(l)) return;
    const uint32_t i = l - part_.first;
    const std::vector<Q4PfRingSeg>& segs = ring_->segs[i];
    if (ring_->defer && wait) {   // tp: in pieces on the crossing list (ring_feed)
      std::deque<Q4PfRingPiece>& q = *ring_->defer;
      const size_t at = q.size();
      for (const Q4PfRingSeg& g : segs)
        for (size_t o = 0; o < g.bytes; o += kRingPiece)
          q.push_back({static_cast<uint8_t*>(ring_->stage[i & 1u]) + g.off + o, static_cast<const uint8_t*>(g.src) + o,
                       std::min(kRingPiece, g.bytes - o), nullptr, nullptr});
      q[at].wait = wait;
      q.back().done = ring_->ev->handle(2 * i);
      return;
    }
    for (size_t k = 0; k < segs.size(); ++k) {
      const bool first = k == 0, last = k + 1 == segs.size();
      ZE_CHECK(zeCommandListAppendMemoryCopy(ring_->list, static_cast<uint8_t*>(ring_->stage[i & 1u]) + segs[k].off,
                                             segs[k].src, segs[k].bytes, last ? ring_->ev->handle(2 * i) : nullptr,
                                             first && wait ? 1 : 0, first && wait ? &wait : nullptr));
    }
  }
  // The deferred pieces onto the crossing list: up to kRingPiece bytes, or (`staged`) up to the piece that signals it -
  // before a staged layer's wait, so its copy is on a list (the next layer's pieces stay for the blocks after). The row
  // split feeds at each block's start, so the pieces run beside the block and land before its crossing; fed after each
  // crossing they would run into the short gated residual after an MoE crossing and hold the next x rows behind them,
  // the copy engine idle through the MoE. 24 MB a block is a quarter of a layer's ~93 MB, its two chunks' four blocks.
  static constexpr size_t kRingPiece = size_t{24} << 20;
  void ring_feed(ze_event_handle_t staged = nullptr) {
    if (!ring_ || !ring_->defer) return;
    std::deque<Q4PfRingPiece>& q = *ring_->defer;
    if (staged && std::none_of(q.begin(), q.end(), [&](const Q4PfRingPiece& p) { return p.done == staged; })) return;
    for (size_t sent = 0; !q.empty() && (staged || sent < kRingPiece);) {
      Q4PfRingPiece p = q.front();
      q.pop_front();
      ZE_CHECK(zeCommandListAppendMemoryCopy(tp_->bcs, p.dst, p.src, p.bytes, p.done, p.wait ? 1 : 0,
                                             p.wait ? &p.wait : nullptr));
      sent += p.bytes;
      if (staged && p.done == staged) break;
    }
  }
  void ring_begin() {
    if (!ring_ || !ring_->issue_first) return;
    for (uint32_t l = part_.first; l < std::min(part_.end, part_.first + 2); ++l) ring_copy(l, nullptr);
  }
  // The chunk's residual rows and inject weights (tp: the pair's second chunk has its own, Q4TpPrefill::H / inj)
  // (a pass: from the current run's first row)
  void* H_() const {
    return static_cast<uint8_t*>(tp_ && tp_->H ? tp_->H : s_.H.ptr()) + size_t(ro_) * d_.hc_n() * 2;
  }
  void* inj_() const {
    return static_cast<uint8_t*>(tp_ && tp_->inj ? tp_->inj : s_.inj.ptr()) + size_t(ro_) * d_.hc * 4;
  }
  // The chunk's x (tp: its own, Q4TpPrefill::x); and this card's rows of x, H and inj (from r0_: the split's)
  void* x_() const { return tp_ && tp_->x ? tp_->x : s_.x.ptr(); }
  uint8_t* xo_() const { return static_cast<uint8_t*>(x_()) + size_t(r0_) * d_.hidden * 2; }
  uint8_t* Ho_() const { return static_cast<uint8_t*>(H_()) + size_t(r0_) * d_.hc_n() * 2; }
  uint8_t* injo_() const { return static_cast<uint8_t*>(inj_()) + size_t(r0_) * d_.hc * 4; }
  void* y_() const { return s_.y.ptr(); }
  // QSA layer qi's selection rows: the injected ones, the pair's second chunk's one layer (tp), or the scratch's.
  void* lists_(uint32_t qi) const {
    if (injected_) return at(*injected_, pf_list_at(qi, R_));
    return tp_ && tp_->lists ? tp_->lists : at(s_.lists, pf_list_at(qi, R_));
  }
  // Row `row` of the chunk's event block at this unit (Q4TpPrefill::rctl: 4 + card sent, 6 + card ready).
  ze_event_handle_t lists_ev(uint32_t row) const { return tp_->ev->handle(tp_->ev_off + row * tp_->units + unit_); }

  // --- the MTP head's pass -------------------------------------------------------------------------------
  // A bf16 linear's columns [n_from, n_to) over `rows` rows of x (pitch K): per slab kol_pf_bf16_slab then pf_gemm_T0
  // into out + n0 at pitch ld.
  void bf16_cols(const void* w, uint32_t K, uint32_t N, uint32_t n_from, uint32_t n_to, uint32_t rows, const void* x,
                 void* out, uint32_t ld) {
    require(K % 64 == 0 && N % 16 == 0 && n_from % kPfSlab == 0, "a head linear is not whole k-groups / slabs");
    require(s_.slab.size() >= size_t(K) * kPfSlab * 2, "the slab buffer is smaller than [K][1024]");
    l0::Kernel& sk = kc_(kq::pf_bf16_slab_variant(K, N), "kol_pf_bf16_slab");
    for (uint32_t n0 = n_from; n0 < n_to;) {
      const uint32_t ns = pf_slab_width(N, n0);
      launch(sk, ns / 16, K / 8, 1, {PtrArg(w), PtrArg(s_.slab.ptr()), arg_val(n0), arg_val(ns)});
      prefill::profile_wait(cx_, Phase::kSlabDequant);
      const prefill::GemmBatch gb{rows, K, ns, 1, K, ns, ld, 0, 0, 0};
      prefill::gemm_l0(cx_, kc_, gb, static_cast<const uint16_t*>(x), s_.slab.as<uint16_t>(),
                       static_cast<float*>(out) + n0, false, wide_);
      ++n_;
      prefill::profile_wait(cx_, Phase::kSlabGemm);
      n0 += ns;
    }
  }

  // The head's pass (qwen4exp_prefill.h, Qwen4ExpMtpPrefill): the chunk's R rows, then the head over its rows.
  void mtp_pass() {
    combine(moe_src(), false, nullptr);   // _Y_NN (tp: _B2_NN; a dense model: _S1_NN, under tp _S2_NN): the chunk's
                                          // pre-mixer H (R_{pos} .. R_{pos+C-1})
    run_each([&] { mtp_rows(); }, d_.layers);
  }
  // the head's pass over the chunk's (a run's) materialised rows, its R row C last into its hh row 0
  void mtp_rows() {
    Qwen4ExpMtpBuffers& mb = *mtp_->bufs;
    const size_t row = size_t(d_.hc_n()) * 2;
    cx_.copy(at(*mtp_->R, 0), mb.hh_row(0), row);                       // R_{pos-1}
    cx_.copy(at(*mtp_->R, row), H_(), size_t(C_) * row);          // rows 1..C
    const uint32_t rows = mtp_prefill_rows(pos_, C_), r0 = C_ - rows;   // pos 0: no R_{-1}, the head starts at row 1
    if (rows > 0) {
      ctrl_ = mtp_->hctl;
      const loader::Q4MtpFcOffsets fo = loader::q4_mtp_fc_offsets(d_);
      const l0::Mem& fc = *part_.mtp_fc;
      const loader::Q4Layer& L = *part_.mtp;
      void* xh = s_.xg.ptr();                                   // bf16 [rows][10240] = [4 rows][2560]
      void* xe = at(s_.xg, size_t(R_) * d_.hc_n() * 2);         // bf16 [rows][2560]
      const std::string v = kq::mtp_variant(R_, true, sh());
      // q4_mtp_norm(ctrl, R, embed, w_e, w_h, xe, xh, ids) _PF - grid (1 + 4, rows): R_{q} and t_{q+1} for the head's
      // rows q = pos - 1 + r0 .. (the chunk's ids from r0)
      launch(kc_(v, "q4_mtp_norm"), 1 + d_.hc, rows, 1,
             {PtrArg(ctrl()), PtrArg(at(*mtp_->R, size_t(r0) * row)), PtrArg(mtp_->embed), PtrArg(at(fc, fo.norm_embedding)),
              PtrArg(at(fc, fo.norm_hidden)), PtrArg(xe), PtrArg(xh), PtrArg(ids_ + r0)});
      prefill::profile_wait(cx_, Phase::kNorm);
      bf16_cols(at(fc, fo.fc_embedding), d_.hidden, d_.hidden, 0, d_.hidden, rows, xe, s_.o.ptr(), d_.hidden);
      void* part = mtp_->partials ? mtp_->partials->ptr() : s_.partials.ptr();   // tp: the head's own rows
      void* q16 = mtp_->q16 ? mtp_->q16->ptr() : s_.q16.ptr();
      bf16_cols(at(fc, fo.fc_hidden), d_.hidden, d_.hidden, 0, d_.hidden, rows * d_.hc, xh, part, d_.hidden);
      // q4_mtp_fuse(ctrl, fe, fh, H) - grid (10240 / 256, rows): the head layer's input, materialised
      launch(kc_(v, "q4_mtp_fuse"), d_.hc_n() / kq::kMtpWg, rows, 1,
             {PtrArg(ctrl()), PtrArg(s_.o.ptr()), PtrArg(part), PtrArg(H_())});
      prefill::profile_wait(cx_, Phase::kNorm);
      src_ = HcSrc::None;
      rows_ = rows;
      hc(*L.hc_attn, false);   // combine _X, the down||inject slab + pf_gemm, up_mix _D512 -> x (the head's rows)
      rows_ = C_;
      // the k||v columns of q||gate||k||v only (the K / V the head attends later), the indexer
      require(d_.q_n() * 2 % kPfSlab == 0, "q||gate is not whole slabs");
      bf16_cols(L.qsa_qkvg->mem.ptr(), d_.hidden, d_.qkvg_n(), 2 * d_.q_n(), d_.qkvg_n(), rows, x_(), part,
                pf_ld(d_.qkvg_n()));
      bf16_cols(L.qsa_idx->mem.ptr(), d_.hidden, d_.idx_n(), 0, d_.idx_n(), rows, x_(), s_.idx_f32.ptr(),
                pf_ld(d_.idx_n()));
      // pf_attn_prep(ctrl, qkv_partials, fa_small, rope, attn_q, attn_gate, kv_k, kv_v) q16 _KVO - grid (2, rows): the
      // head's K / V at its positions; the kv heads only (the q heads' rows went to q16, which nothing reads)
      if (d_.kv8)   // kv8.cl's writer, the kv heads only (_KVO), and the scales
        launch(kv_kernel(kq::kv8_variant(kernels::kv_only(kq::pf_attn_prep_q4_variant(sh(), true))), "attn_prep_kv8", 10),
               d_.kv_heads, rows, 1,
               {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()), PtrArg(q16),
                PtrArg(nullptr), PtrArg(mb.k()), PtrArg(mb.v()), PtrArg(mb.k_scale()), PtrArg(mb.v_scale())});
      else
        launch(kv_kernel(kernels::kv_only(kq::pf_attn_prep_q4_variant(sh(), true)), "pf_attn_prep", 8), d_.kv_heads, rows, 1,
               {PtrArg(ctrl()), PtrArg(part), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()), PtrArg(q16),
                PtrArg(nullptr), PtrArg(mb.k()), PtrArg(mb.v())});
      // the head keeps index positions: its binaries are the untagged ones (it only proposes what the target verifies)
      const std::string qv = kq::pf_qsa_variant(R_, false, sh(), true);
      // q4_qsa_prep(ctrl, idx_f32, small, rope, idx_q, tail, idx_keys) _PF - grid (5, rows); q4_qsa_ring - grid (1, 8)
      launch(kv_kernel(qv, "q4_qsa_prep", 7), d_.idx_heads + 1, rows, 1,
             {PtrArg(ctrl()), PtrArg(s_.idx_f32.ptr()), PtrArg(L.qsa_small->ptr()), PtrArg(part_.rope->ptr()),
              PtrArg(s_.idx_q.ptr()), PtrArg(mb.idx_tail.ptr()), PtrArg(mb.keys())});
      launch(kc_(qv, "q4_qsa_ring"), 1, kIdxTail, 1, {PtrArg(ctrl()), PtrArg(s_.idx_f32.ptr()), PtrArg(mb.idx_tail.ptr())});
      prefill::profile_wait(cx_, Phase::kAttnPrep);
      ctrl_ = ctl_;
    }
    cx_.copy(mb.hh_row(0), at(*mtp_->R, size_t(C_) * row), row);       // R_{pos+C-1}: the next chunk's row 0
  }

  const Q4PfMedia* media_;   // this chunk's images (a pass: the run's inside run_each), or null
  prefill::Context& cx_;
  prefill::KernelCache& kc_;
  Qwen4ExpPrefillScratch& s_;
  const loader::Q4LoadedModel& m_;
  const loader::Q4DevicePart& part_;
  const model::Qwen4ExpDesc& d_;
  const model::Qwen4ExpDesc& c_;   // the card's descriptor under tp (q4_tp_card), else d_
  // the chunk's (a pass: the run's inside run_each, the first run's and the pass's rows outside)
  Qwen4ExpBuffers* bp_;
  Qwen4ExpBuffers& b() const { return *bp_; }
  uint32_t pos_, C_;
  const l0::Mem* injected_;
  uint32_t dense_;
  const Qwen4ExpMtpPrefill* mtp_;   // the head's pass, or null
  const Control* ctl_;              // this chunk's Control (its slot; qwen4exp_prefill.h); a pass's: n_active its rows
  const uint32_t* ids_;             // this chunk's ids (its slot of s.ids)
  const Q4TpPrefill* tp_;           // a tensor-parallel card's chunk, or null
  const Q4PfRing* ring_;            // the host-memory experts read ahead, or null (read in place)
  const Q4PfTaps* taps_;            // the drafter's taps of this chunk, or null
  Q4PleRows ple_stage_;             // --n-gram-location ssd: the chunk's staged PLE q rows ([C][16][160], host), or null
  // a pass (prefill_pass): its runs, and inside run_each the current run's first row of the pass (0 outside: the
  // residual rows and inject weights from the pass's row 0)
  std::span<const Q4PfRun> runs_;
  std::function<void(uint32_t, uint32_t, bool)> before_;   // prefill_pass's `before`, or empty
  uint32_t yield_every_ = 0;
  std::function<void()> on_yield_;
  uint32_t ro_ = 0;
  const void* moe_route_ = nullptr;
  int pending_layer_ = -1;          // the layer whose output the next combine of a MoE's y materialises
  bool split_;                      // tp: the indexer split by rows on this chunk (tp_split_rows; a pass: never)
  bool attend_ = false;             // tp: the unit's QSA layer attends in tp_rest, after the peer's selection rows
  bool routed_ = false;             // tp's row split: the unit's MoE has every route row (tp_block), no router there
  // fin_operands: the mixer's int8 rows of x (its first linear reads them), the experts', an int3 layer's rotated ones
  bool x8_ = false, xe8_ = false, xr8_ = false;
  bool rot_split_ = false;          // tp: an int3 layer's MoE block in two parts (split_rotation)
  bool rot_f32_ = false;            // the second part's: its h rows are fp32 (q4_int3)
  // act_and_relay: the tiled weight the GEMM right after the next gated residual reads (its caller sets it), and the one
  // whose slab the slab buffer holds until that GEMM
  const loader::DeviceWeight *relay_ = nullptr, *relaid_ = nullptr;
  uint8_t* ab_ = nullptr;           // tp's row split: the unit's a||b rows where tp_hc and the peer put them (tp_ab_at)
  uint32_t unit_ = 0;               // tp: the row-parallel units crossed so far this chunk
  const float* fold_ = nullptr;     // tp: the fold slot the pending combine reads
  const void* ctrl_;                // ctl_, or the head's chunk Control for its pass
  uint32_t rows_;                   // the rows a combine / up_mix / linear covers: C, or the head's rows
  const uint32_t R_;                // the scratch's chunk rows (kPfC or kPfCWide): every [rows] stride, the M builds
  uint32_t SR_;                     // short-walk stride (kPfCShort when <= kPfCShort rows, else R_) for gdn/xg/o/x
  const bool wide_;                 // a chunk past kPfC rows - the block-store slabs, pf_gemm_T0_R
  // tp: the gated residuals split by rows (Q4TpChunk::rsplit) - this card's first row and rows of the chunk (0 and C
  // without the split); its fold, norm and up-mix cover those, the blocks every row
  const bool rsplit_;
  const uint32_t r0_, mine_;
  const bool i8_sums_;   // tp: the partial sums cross as int8 rows (tp_i8_sums.h)
  HcSrc src_ = HcSrc::None;
  void* slices_ = nullptr;   // what a pending Slices combine folds off the card (tp: fold_)
  bool y_slices_ = false;    // the pending _Y fold reads slices_ (a mixer's bf16 partial), not y_()
  size_t n_ = 0;
};

}  // namespace

Qwen4ExpPrefillScratch::Qwen4ExpPrefillScratch(l0::Context& ctx, const model::Qwen4ExpDesc& d, uint32_t max_len_,
                                               uint32_t rows_)
    : ids(ctx, l0::MemKind::Host, prefill_sizes(d, max_len_, rows_).ids),
      H(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).H),
      xn(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).xn),
      x(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).x),
      down_f32(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).down_f32),
      inj(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).inj),
      partials(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).partials),
      slab(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).slab),
      idx_f32(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).idx_f32),
      idx_q(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).idx_q),
      scores(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).scores),
      lists(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).lists),
      diag(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).diag),
      q16(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).q16),
      o(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).o),
      attn_out(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).attn_out),
      ab(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).ab),
      gdn(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).gdn),
      logits(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).logits),
      routes(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).routes),
      hdr(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).hdr),
      tiles(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).tiles),
      row_tok(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).row_tok),
      pair_row(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).pair_row),
      xg(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).xg),
      h(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).h),
      y(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).y),
      w(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).w),
      ple_ids(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).ple_ids),
      cnt(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).cnt),
      items(ctx, l0::MemKind::Device, prefill_sizes(d, max_len_, rows_).items),
      desc(d),
      max_len(max_len_),
      rows(rows_) {}

prefill::Context::Groups pf_groups(const model::Qwen4ExpDesc& d) {
  return kq::is_set(kq::shapes(d), kq::kQwen4Moe) ? prefill::Context::Groups::SideBySide : prefill::Context::Groups::InOrder;
}

size_t Qwen4ExpPrefillScratch::bytes() const { return gs::buffer_bytes<l0::Mem, PrefillSizes>(*this); }

void prefill_chunk(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                   const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t pos, uint32_t C,
                   const l0::Mem* injected, const Qwen4ExpMtpPrefill* mtp, const Control* ctl,
                   const uint32_t* ids, const Q4PfRing* ring, const Q4PfTaps* taps, Q4PleRows ple_stage,
                   uint32_t rows, const Q4PfMedia* media, uint32_t yield_every,
                   const std::function<void()>& on_yield, HostPrefill* host) {
  Walk w(cx, kc, s, m, part, b, pos, C, injected, mtp, ctl, ids, nullptr, ring, taps, ple_stage, false, rows,
         media);
  w.host = host;
  if (yield_every && on_yield) w.set_yield(yield_every, on_yield);
  w.run();
}

namespace {
// a pass's runs: back to back, each its buffers, Control and ids, within max_len, every one with the head's pass or none
void check_runs(std::span<const Q4PfRun> runs) {
  uint32_t total = 0;
  for (const Q4PfRun& r : runs) {
    require(r.row0 == total && r.C > 0 && r.b && r.ctl && r.ids && (r.mtp != nullptr) == (runs[0].mtp != nullptr) &&
                size_t(r.pos) + r.C <= r.b->max_len && r.ids == runs[0].ids + r.row0,
            "a pass's runs are back to back, each its buffers, Control and ids, within max_len, every one with the "
            "head's pass or none");
    total += r.C;
  }
}
}  // namespace

void prefill_pass(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                  const loader::Q4DevicePart& part, const Control* ctl, std::span<const Q4PfRun> runs, const Q4PfRing* ring,
                  uint32_t rows, const std::function<void(uint32_t h, uint32_t l, bool ple)>& before,
                  uint32_t yield_every, const std::function<void()>& on_yield, HostPrefill* host) {
  require(!runs.empty() && part.first == 0 && part.end == m.desc.layers && !m.placement.tp,
          "a pass is one device's walk over every layer, of at least one run");
  check_runs(runs);
  uint32_t total = 0;
  for (const Q4PfRun& r : runs) total += r.C;
  Walk w(cx, kc, s, m, part, *runs[0].b, runs[0].pos, total, nullptr, runs[0].mtp, ctl, runs[0].ids, nullptr,
         ring, nullptr, runs[0].ple_stage, false, rows, runs[0].media);
  w.host = host;
  w.set_runs(runs, before);
  if (yield_every && on_yield) w.set_yield(yield_every, on_yield);
  w.run();
}

void prepare_mixer_slabs(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc,
                         loader::Q4DevicePart& part, size_t bytes, prefill::Int8State* i8) {
  if (!bytes) return;
  auto storage = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
  size_t offset = 0;
  decltype(part.mixer_weights) weights;
  for (const loader::Q4Layer& layer : part.layers)
    for (const loader::DeviceWeight* w : {layer.gdn_qkvz.get(), layer.gdn_out.get(), layer.qsa_qkvg.get(), layer.qsa_o.get()}) {
      if (!w) continue;
      const uint32_t K = w->shape.K, N = w->shape.N;
      if (i8) {   // the int8 walk's requant of each slab (the scales prepare_pf_int8's), the slabs back to back
        const uint32_t Kq = int8_padded_k(K);
        l0::Kernel& rq = kc(kernels::pf_requant_rot_variant(w->shape.layout, K != Kq), "pf_requant_rot");
        const std::pair<l0::Mem, l0::Mem>& sc = i8->scales(cx, kc, *w);
        uint8_t* slab = at(*storage, offset);
        for (uint32_t n0 = 0; n0 < N;) {
          const uint32_t ns = pf_slab_width(N, n0);
          cx.launch(rq, ns / 16, Kq / 1024, 1,
                    {PtrArg(w->mem.ptr()), PtrArg(w->scales->ptr()), PtrArg(i8->sign_bits(Kq).ptr()),
                     PtrArg(sc.second.ptr()), PtrArg(slab + size_t(Kq) * n0), arg_val(n0), arg_val(N), arg_val(K),
                     arg_val(ns)});
          n0 += ns;
        }
        weights.emplace(w, slab);
        offset += size_t(Kq) * N;
        continue;
      }
      const bool tail = kq::pf_int4_slab_tail(N);
      l0::Kernel& sk = kc(kq::pf_int4_slab_variant(K, N, false, w->shape.layout), tail ? "pf_int4_slab_dequant" : "pf_dequant_slab");
      uint16_t* slab = reinterpret_cast<uint16_t*>(at(*storage, offset));
      for (uint32_t n0 = 0; n0 < N;) {
        const uint32_t ns = pf_slab_width(N, n0);
        const PtrArg out(slab + size_t(n0) * K);
        if (tail)
          cx.launch(sk, ns / 16, K / 64, 1, {PtrArg(w->mem.ptr()), PtrArg(w->scales->ptr()), out, arg_val(n0), arg_val(ns)});
        else
          cx.launch(sk, ns / 16, K / 64, 1, {PtrArg(w->mem.ptr()), PtrArg(w->scales->ptr()), out, arg_val(n0)});
        n0 += ns;
      }
      weights.emplace(w, slab);
      offset += size_t(K) * pf_ld(N) * sizeof(uint16_t);
    }
  cx.wait();
  require(offset == bytes, "the resident mixer slabs do not match the prefill plan");
  (void)cx.take_launch_metrics();
  part.mixer_weights = std::move(weights);
  part.mixer_slab = std::move(storage);
}

void prepare_hc_slabs(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc, const model::Qwen4ExpDesc& d,
                      loader::Q4DevicePart& part, size_t bytes) {
  if (!bytes) return;
  const kq::Q4Shapes& sh = kq::shapes(d);
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, true);
  const uint32_t K = d.hc_n(), LD = kq::pf_hc_down_ld(sh), K2 = 2 * d.hc_low;
  const bool requant = d.pf_int8 && bytes == hc_slab_plan(d, part.first, part.end).bytes;
  auto storage = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, bytes);
  l0::Kernel& down = kc(kq::pf_hc_slab_variant(sh), "q4_hc_slab_i8");
  l0::Kernel& up = kc(kq::pf_hc_up_gemm_variant(kPfC, sh), "q4_hc_up_slab_i8");
  l0::Kernel* up_i8 = requant ? &kc(kq::pf_hc_up_gemm_variant(kPfC, sh), "q4_hc_up_requant") : nullptr;
  size_t offset = 0;
  decltype(part.hc_slabs) slabs;
  for (const loader::Q4Layer& layer : part.layers)
    for (const l0::Mem* block : {layer.hc_attn.get(), layer.hc_mlp.get()}) {
      uint16_t* p = reinterpret_cast<uint16_t*>(at(*storage, offset));
      cx.launch(down, LD / 16, K / 8, 1, {PtrArg(at(*block, o.down)), PtrArg(p), arg_val(0u), arg_val(LD)});
      cx.launch(up, K / 16, K2 / 8, 1, {PtrArg(at(*block, o.up)), PtrArg(p + size_t(K) * LD), arg_val(0u), arg_val(K)});
      slabs.emplace(block, p);
      offset += (size_t(K) * LD + size_t(K2) * K) * 2;
      if (up_i8) {
        auto* w = static_cast<uint8_t*>(at(*storage, offset));
        cx.launch(*up_i8, K / 16, 1, 1,
                  {PtrArg(at(*block, o.up)), PtrArg(w), PtrArg(w + size_t(K2 / 2) * K)});
        offset += size_t(K) * (K2 / 2 + sizeof(float));
      }
    }
  cx.wait();
  require(offset == bytes, "the resident hyper-connection slabs do not match the prefill plan");
  (void)cx.take_launch_metrics();
  part.hc_slabs = std::move(slabs);
  part.hc_slabs_int8 = requant;
  part.hc_slab = std::move(storage);
}

void prefill_pair_tp(const loader::Q4LoadedModel& m, const std::array<std::array<Q4TpChunk, 2>, kTpPfChunks>& chunks,
                     const uint32_t* pos, const uint32_t* C, uint32_t n,
                     std::optional<std::function_ref<void(uint32_t h, uint32_t r, uint32_t u, bool ple)>> before,
                     uint32_t yield_every, const std::function<void()>& on_yield) {
  if (n == 0 || n > kTpPfChunks)
    throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: " + std::to_string(n) + " chunks");
  // the set's kernels, the same on both cards: a second binary for short sets where the build holds one
  struct Use {
    const std::array<Q4TpChunk, 2>& cards;
    Use(const std::array<Q4TpChunk, 2>& c, const char* use) : cards(c) { set(use); }
    ~Use() { set(""); }
    void set(const char* use) { for (const Q4TpChunk& k : cards) k.kc->use(use); }
  } use(chunks[0], tp_short_set(chunks[0][0].tp && chunks[0][0].tp->rows ? chunks[0][0].tp->rows : chunks[0][0].s->rows,
                                pos[0], C[0]) ? "short" : "");
  std::array<std::array<std::optional<Walk>, 2>, kTpPfChunks> w;
  for (uint32_t h = 0; h < n; ++h)
    for (uint32_t r = 0; r < 2; ++r) {
      const Q4TpChunk& k = chunks[h][r];
      if (!k.tp || k.tp->rank != r)
        throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: chunk " + std::to_string(h) + ", card " +
                                 std::to_string(r));
      if (!k.runs.empty()) {
        check_runs(k.runs);
        if (k.rsplit) throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: a pass's rows are not split");
      }
      w[h][r].emplace(*k.cx, *k.kc, *k.s, m, *k.part, k.runs.empty() ? *k.b : *k.runs[0].b, pos[h], C[h], nullptr,
                      k.mtp, k.ctl, k.ids, k.tp, k.ring, k.taps, k.ple_stage, k.rsplit, 0,
                      k.runs.empty() ? k.media : k.runs[0].media);
      if (!k.runs.empty()) w[h][r]->set_runs(k.runs, k.before);
      if (k.rsplit != chunks[h][0].rsplit)
        throw std::runtime_error("runtime::qwen4exp::prefill_pair_tp: the row split is the chunk's on both cards");
    }
  // From one host thread, a unit at a time (Q4TpChunk's rule): for unit u, chunk A then chunk B on each card,
  // each preceded by its wait for the chunk's crossing of unit u - 1 (appended after the peer's copy that signals it).
  const uint32_t units = chunks[0][0].tp->units;
  // a unit whole (its gated residual over every row): the wait for the unit u - 1 crossing, the unit
  const auto unit = [&](uint32_t h, uint32_t u) {
    for (uint32_t r = 0; r < 2; ++r) {
      if (before) {
        (*before)(h, r, u, true);
        (*before)(h, r, u, false);
      }
      if (u == 0)
        w[h][r]->tp_begin();   // the embedding rows into the chunk's x, read by this chunk's unit 0 alone
      else
        w[h][r]->tp_wait();
      w[h][r]->tp_unit(u);
    }
    for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_rest();   // the row split's waits, after both copies
  };
  bool split = false;
  for (uint32_t h = 0; h < n; ++h) split = split || chunks[h][0].rsplit;
  // The int3 layers' MoE blocks in two parts: with a copy-engine list on both cards, and rows enough in the other chunks
  // to run beside the largest one's crossing (alone a chunk would wait for the whole copy), where the rotation's kernel
  // for the two launches is there
  uint32_t total = 0, most = 0;
  for (uint32_t h = 0; h < n; ++h) {
    total += C[h];
    most = std::max(most, C[h]);
  }
  const Q4TpPrefill& t0 = *chunks[0][0].tp;
  const kq::Q4Shapes& sh = kq::shapes(m.desc);
  const std::string parts = (pf_fp32(*t0.card, prefill::kQ4Int3) ? kq::tp_pf_rot_h_quant_variant(sh)
                                                                 : kq::tp_pf_rot_h_variant(sh)) + "_PARTS";
  const bool rot = 2 * (total - most) >= most && t0.bcs && chunks[0][1].tp->bcs &&
                   pf_rot_two_parts(*t0.card, t0.rows ? t0.rows : chunks[0][0].s->rows) &&
                   std::filesystem::exists(kernels::path(parts));
  for (uint32_t h = 0; rot && h < n; ++h)
    for (uint32_t r = 0; r < 2; ++r) w[h][r]->split_rotation(true);
  if (split || rot) {   // the stages (qwen4exp_prefill.h)
    const auto gated = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (u == 0)
          w[h][r]->tp_begin();
        else
          w[h][r]->tp_wait();
      }
      for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_pre(u);
      for (uint32_t r = 0; r < 2; ++r) {
        if (before) (*before)(h, r, u, true);
        w[h][r]->tp_hc(u);
      }
    };
    const auto block = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (before) (*before)(h, r, u, false);
        w[h][r]->tp_block(u);
      }
      for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_rest();
    };
    // a chunk whose rows are not split, its unit in the same two stages (with `rot`)
    const auto unit_gated = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (before) (*before)(h, r, u, true);
        if (u == 0)
          w[h][r]->tp_begin();
        else
          w[h][r]->tp_wait();
        w[h][r]->tp_unit_gated(u);
      }
    };
    const auto unit_block = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) {
        if (before) (*before)(h, r, u, false);
        w[h][r]->tp_unit_block(u);
      }
      for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_rest();
    };
    const auto finish = [&](uint32_t h, uint32_t u) {
      for (uint32_t r = 0; r < 2; ++r) w[h][r]->tp_finish(u);
    };
    // A chunk's stages in order: s = 2u its gated residual of unit u, 2u + 1 the block. Step t appends stage t - h of
    // each chunk h in chunk order, so between two stages of a chunk (the crossing the second waits for) lie the other
    // n - 1 chunks' stages, gated residuals and blocks alternating; each unit's blocks (the layer's state) and gated
    // residuals (the PLE layer's ring) stay in chunk order. Two chunks: chunk 0's gated residual, chunk 1's block of
    // u - 1, chunk 0's block, chunk 1's gated residual. A chunk whose rows are not split runs its unit whole in the
    // block's place (a set's short last chunk).
    // With the int3 layers' blocks in two parts every chunk runs by stages (an unsplit one's gated residual and block
    // over every row), and a layer has a fifth: the MoE block's second part. A chunk's first and second part are one
    // step apart, so the next chunk's block follows this one's second part, and the sort's rows, yf and pf_rot_keep's
    // rows hold one chunk's block at a time.
    const uint32_t per = rot ? 5 : 4, stages = units / 2 * per;
    for (uint32_t t = 0; t + 1 < stages + n; ++t)
      for (uint32_t h = 0; h < n && h <= t; ++h) {
        const uint32_t s = t - h;
        if (s >= stages) continue;
        const uint32_t k = s % per, u = 2 * (s / per) + (k >= 2);
        if (k == 4)
          finish(h, u);
        else if (!chunks[h][0].rsplit) {
          if (rot)
            k % 2 ? unit_block(h, u) : unit_gated(h, u);
          else if (k % 2)
            unit(h, u);
        } else if (k % 2) {
          block(h, u);
        } else {
          gated(h, u);
        }
      }
  } else {
    for (uint32_t u = 0; u < units; ++u) {
      for (uint32_t h = 0; h < n; ++h) unit(h, u);
      if (yield_every && on_yield && (u & 1u) == 1u && u + 1 < units && ((u / 2) + 1) % yield_every == 0)
        on_yield();
    }
  }
  for (uint32_t h = 0; h < n; ++h)
    for (uint32_t r = 0; r < 2; ++r) {
      if (before) (*before)(h, r, units, false);
      w[h][r]->tp_wait();
      w[h][r]->tp_end();
    }
}

// Past prefill::kPfSmallMaxRows rows: a chunk of exactly 1024 rows is planned on the small GEMM path, and split it
// appended fewer launches than its plan (a 3072-id prompt, 2048 + 1024, refused in prefill_chunk on tp)
bool tp_rsplit_rows(uint32_t C) { return C > prefill::kPfSmallMaxRows; }

namespace {
// The final mixer's down GEMV over the last row's xn -> b.down_f32 (M 1): q4_hc_down_i8 over the int8 form (at the
// model's shape set `sh`: b's descriptor is a tp card's under tp).
void final_mixer_down(prefill::Context& cx, prefill::KernelCache& kc, const l0::Mem& mixer,
                      const loader::Q4HcOffsets& o, Qwen4ExpBuffers& b, const kq::Q4Shapes& sh) {
  cx.launch(kc(kq::hc_down_i8_variant(1, false, false, sh), "q4_hc_down_i8"), o.down_n / 16, 1, 1,
            {PtrArg(at(mixer, o.down)), PtrArg(b.xn.ptr()), PtrArg(b.down_f32.ptr())});
}
}  // namespace

void prefill_head(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                  const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t last_row, const void* R_last) {
  const model::Qwen4ExpDesc& d = m.desc;
  const auto row_of = [&](const l0::Mem& m, size_t row) {
    return static_cast<const uint8_t*>(m.ptr()) + size_t(last_row) * row;
  };
  if (last_row >= s.rows) throw std::runtime_error("runtime::qwen4exp::prefill_head: last_row past the scratch's rows");
  if (!part.final_mixer || !part.lm_head)
    throw std::runtime_error("runtime::qwen4exp::prefill_head: device " + std::to_string(part.device) + " holds no head");
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, false);
  // decode's final mixer over the last row: combine _Y (M 1: the row's H, its pending y and inject weights; a dense
  // model's pending one is down's slice, _S1) -> b.xn; final_mixer_down -> b.down_f32; q4_hc_up_mix (M 1, no inject)
  // -> b.x. With the MTP head's pass the rows were materialised (R_last: nothing pending, combine _X - the same norm
  // over the same H).
  const kq::Q4Shapes& sh = kq::shapes(d);
  if (R_last)
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::None, 0, true, sh), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(R_last), PtrArg(R_last), PtrArg(b.inj.ptr()),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  else if (d.dense())   // the last MLP's down left its one slice in the partials (fp32, pitch pf_ld(hidden)), not y
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::Slices, 1, true, sh), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(at(s.H, size_t(last_row) * d.hc_n() * 2)),
               PtrArg(at(s.partials, size_t(last_row) * pf_ld(d.hidden) * 4)), PtrArg(at(s.inj, size_t(last_row) * d.hc * 4)),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  else
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::Y, 0, true, sh), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(row_of(s.H, size_t(d.hc_n()) * 2)),
               PtrArg(row_of(s.y, size_t(d.hidden) * 2)),
               PtrArg(row_of(s.inj, size_t(d.hc) * 4)),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  final_mixer_down(cx, kc, *part.final_mixer, o, b, sh);
  cx.launch(kc(kq::hc_up_mix_variant(1, false, true, sh), "q4_hc_up_mix"), d.hidden / 16, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(b.down_f32.ptr()), PtrArg(at(*part.final_mixer, o.up)), PtrArg(b.xn.ptr()),
             PtrArg(b.x.ptr()), PtrArg(b.inj.ptr())});
  const loader::DeviceWeight& lm = *part.lm_head;
  if (lm.kind == model::WeightKind::Int8) {
    cx.launch(kc(kernels::gemv_i8w_variant(1, lm.shape.K, lm.shape.N), "gemv_i8w"), lm.shape.N / kernels::kGemvI8wCols,
              1, 1, {PtrArg(lm.mem.ptr()), PtrArg(lm.scales->ptr()), PtrArg(b.x.ptr()), PtrArg(b.logits.ptr())});
  } else {
    const kernels::GemvBf16Tiling t = kernels::gemv_bf16_tiling(lm.shape.N);
    cx.launch(kc(kernels::gemv_bf16_variant(1, lm.shape.K, lm.shape.N, t), "gemv_bf16"), lm.shape.N / t.cols, 1, 1,
              {PtrArg(lm.mem.ptr()), PtrArg(b.x.ptr()), PtrArg(b.logits.ptr())});
  }
  cx.launch(kc(kq::argmax1_variant(1), "argmax_stage1"), kq::argmax_groups(), 1, 1,
            {PtrArg(b.logits.ptr()), PtrArg(b.argmax_part.ptr())});
  cx.launch(kc(kq::argmax2_variant(), "argmax_stage2"), 1, 1, 1, {PtrArg(b.control.ptr()), PtrArg(b.argmax_part.ptr())});
  prefill::profile_wait(cx, Phase::kHead);
}

void prefill_head_tp(prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s, const loader::Q4LoadedModel& m,
                     const loader::Q4DevicePart& part, Qwen4ExpBuffers& b, uint32_t last_row, const float* fold,
                     uint32_t rows, uint32_t rank, const model::Qwen4ExpDesc& card, const void* H, const void* inj,
                     const void* R_last, bool i8_sums) {
  const model::Qwen4ExpDesc& d = m.desc;
  if (last_row >= rows || rows > s.rows) throw std::runtime_error("runtime::qwen4exp::prefill_head_tp: last_row past the scratch's rows");
  if (!part.final_mixer || !part.lm_head || part.lm_head->kind != model::WeightKind::Int8 ||
      part.lm_head->shape.N != card.vocab)
    throw std::runtime_error("runtime::qwen4exp::prefill_head_tp: card " + std::to_string(rank) +
                             " holds no final mixer or no int8 vocabulary half of lm_head");
  if (b.partials.size() < size_t(2) * d.hidden * 4)
    throw std::runtime_error("runtime::qwen4exp::prefill_head_tp: the card's partials do not hold two rows");
  const loader::Q4HcOffsets o = loader::q4_hc_offsets(d, false);
  // the last row of both slices side by side: combine _B2 at M = 1 reads [2][1][2560] (the last unit is a MoE block:
  // its bf16 partials)
  const size_t row = size_t(d.hidden) * 2;
  if (R_last) {   // the head's card: the materialised row, nothing pending
    cx.launch(kc(kq::hc_combine_norm_variant(1, HcSrc::None, 0, true, kq::shapes(d)), "q4_hc_combine_norm"), d.hc, 1, 1,
              {PtrArg(b.control.ptr()), PtrArg(R_last), PtrArg(R_last), PtrArg(b.inj.ptr()),
               PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  } else {
  if (i8_sums)   // one row, the two halves added (Walk::add_halves): combine _Y
    cx.copy(b.partials.ptr(), reinterpret_cast<const uint8_t*>(fold) + tp_i8_slot(d, rows).half[1 - rank] + last_row * row,
            row);
  else
    for (uint32_t q = 0; q < 2; ++q)
      cx.copy(static_cast<uint8_t*>(b.partials.ptr()) + q * row,
              reinterpret_cast<const uint16_t*>(fold) + (size_t(q) * rows + last_row) * d.hidden, row);
  cx.launch(kc(i8_sums ? kq::hc_combine_norm_variant(1, HcSrc::Y, 0, true, kq::shapes(d))
                       : kq::tp_head_fold_variant(kq::shapes(d)), "q4_hc_combine_norm"), d.hc, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(static_cast<const uint8_t*>(H ? H : s.H.ptr()) + size_t(last_row) * d.hc_n() * 2),
             PtrArg(b.partials.ptr()),
             PtrArg(static_cast<const uint8_t*>(inj ? inj : s.inj.ptr()) + size_t(last_row) * d.hc * 4),
             PtrArg(at(*part.final_mixer, o.norm)), PtrArg(b.xn.ptr())});
  }
  final_mixer_down(cx, kc, *part.final_mixer, o, b, kq::shapes(d));
  cx.launch(kc(kq::hc_up_mix_variant(1, false, true, kq::shapes(d)), "q4_hc_up_mix"), d.hidden / 16, 1, 1,
            {PtrArg(b.control.ptr()), PtrArg(b.down_f32.ptr()), PtrArg(at(*part.final_mixer, o.up)), PtrArg(b.xn.ptr()),
             PtrArg(b.x.ptr()), PtrArg(b.inj.ptr())});
  const loader::DeviceWeight& lm = *part.lm_head;
  cx.launch(kc(kernels::gemv_i8w_variant(1, lm.shape.K, lm.shape.N), "gemv_i8w"), lm.shape.N / kernels::kGemvI8wCols, 1, 1,
            {PtrArg(lm.mem.ptr()), PtrArg(lm.scales->ptr()), PtrArg(b.x.ptr()), PtrArg(b.logits.ptr())});
  // decode's tp head: the card's vocabulary half, its best global id and value into Control (the host merges)
  const std::string v = kernels::tp_argmax_variant(1, card.vocab, card.vocab_used, rank * card.vocab);
  cx.launch(kc(v, "tp_argmax_stage1"), (card.vocab + kq::kArgmaxChunk - 1) / kq::kArgmaxChunk, 1, 1,
            {PtrArg(b.logits.ptr()), PtrArg(b.argmax_part.ptr())});
  cx.launch(kc(v, "tp_argmax_stage2"), 1, 1, 1, {PtrArg(b.control.ptr()), PtrArg(b.argmax_part.ptr())});
  prefill::profile_wait(cx, Phase::kHead);
}

std::unique_ptr<prefill::Int8State> prepare_pf_int8(l0::Context& ctx, prefill::Context& cx, prefill::KernelCache& kc,
                                                    const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                                                    uint32_t rows) {
  auto q = std::make_unique<prefill::Int8State>(ctx, pf_int8_max_k(card), rows);
  for (uint32_t l = part.first; l < part.end; ++l) {
    const loader::Q4Layer& L = part.layer(l);
    const loader::DeviceWeight* ws[2] = {card.is_qsa(l) ? L.qsa_qkvg.get() : L.gdn_qkvz.get(),
                                         card.is_qsa(l) ? L.qsa_o.get() : L.gdn_out.get()};
    for (const loader::DeviceWeight* w : ws) {
      require(w && w->kind == model::WeightKind::Int4 &&
                  (w->shape.layout == 0 || (w->shape.layout == 4 && card.forms.int8())),
              "layer " + std::to_string(l) + "'s dense linears are not int4 layout 0 (or the W8A16 export's int8 "
              "layout 4): the int8 prompt pass rotates those only");
      q->scales(cx, kc, *w);
    }
  }
  return q;
}

Q4PfRingState::Q4PfRingState(l0::Context& c, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card)
    : ctx(c), imm_(l0::CmdList::immediate(c)) {
  const uint32_t n = part.end - part.first;
  E = card.experts;
  for (uint32_t l = part.first; l < part.end; ++l) {
    gu.push_back(loader::q4_gate_up_block_bytes(card, l));
    dn.push_back(loader::q4_down_block_bytes(card, l));
  }
  std::vector<uint64_t> t(size_t(n) * 2 * E);
  imm_.copy(t.data(), part.layers[0].expert_row, t.size() * 8);   // the table is one allocation, layer-major
  mirror.assign(n, nullptr);
  mirror_bytes.assign(n, 0);
  for (uint32_t i = 0; i < n; ++i) {
    const loader::Q4Layer& L = part.layers[i];
    require(L.expert_row == static_cast<const uint8_t*>(part.layers[0].expert_row) + size_t(i) * 2 * E * 8,
            "the expert table's rows are not one layer-major allocation");
    if (!L.mirror) continue;
    mirror[i] = L.mirror->ptr();
    mirror_bytes[i] = L.mirror->size();
    buffer = std::max(buffer, mirror_bytes[i]);
  }
  if (buffer > 0)
    for (auto& b : stage) b = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, buffer);
  for (uint32_t L = 0; L < kLendLevels; ++L) plan(L, t);   // no lend yet: every level the load's table
  rows = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, t.size() * 8);
  imm_.copy(rows->ptr(), rows_at[0].data(), t.size() * 8);
  ev = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2 * n);
  const std::vector<l0::CopyEngine> ce = ctx.copy_engines();
  ze_command_queue_desc_t qd{};
  qd.stype = ZE_STRUCTURE_TYPE_COMMAND_QUEUE_DESC;
  qd.ordinal = ce.empty() ? 0 : ce[0].ordinal;   // no copy-only engine: the compute group (correct, no overlap)
  qd.flags = ZE_COMMAND_QUEUE_FLAG_IN_ORDER;
  qd.mode = ZE_COMMAND_QUEUE_MODE_ASYNCHRONOUS;
  qd.priority = ZE_COMMAND_QUEUE_PRIORITY_NORMAL;
  ZE_CHECK(zeCommandListCreateImmediate(ctx.handle(), ctx.device(), &qd, &list));
}
// The level's staged rows over `t`: each layer's blocks the table reads from its mirror, in mirror order, moved into
// the buffer (it holds the whole mirror); the contiguous ones copied as one run.
void Q4PfRingState::plan(uint32_t lv, std::vector<uint64_t> t) {
  std::vector<std::vector<Q4PfRingSeg>>& segs = segs_at[lv];
  segs.assign(mirror.size(), {});
  for (uint32_t i = 0; i < mirror.size(); ++i) {
    if (!mirror[i]) continue;
    const uint64_t base = reinterpret_cast<uint64_t>(mirror[i]), to = reinterpret_cast<uint64_t>(stage[i & 1]->ptr());
    std::vector<std::pair<uint64_t, uint32_t>> host;   // each block read from the mirror: its address and table index
    for (uint32_t e = 0; e < 2 * E; ++e) {
      const uint64_t a = t[size_t(i) * 2 * E + e];
      if (a >= base && a + (e < E ? gu[i] : dn[i]) <= base + mirror_bytes[i]) host.push_back({a, e});
    }
    std::sort(host.begin(), host.end());
    size_t off = 0;
    for (const auto& [a, e] : host) {
      const size_t b = e < E ? gu[i] : dn[i];
      contract_assert(off + b <= buffer);   // a layer's mirror fits a stage
      if (!segs[i].empty() && reinterpret_cast<uint64_t>(segs[i].back().src) + segs[i].back().bytes == a)
        segs[i].back().bytes += b;
      else
        segs[i].push_back({reinterpret_cast<const void*>(a), off, b});
      t[size_t(i) * 2 * E + e] = to + off;
      off += b;
    }
  }
  rows_at[lv] = std::move(t);
}
void Q4PfRingState::plan_levels(const std::array<std::vector<uint64_t>, kLendLevels>& at) {
  for (uint32_t L = 0; L < kLendLevels; ++L) plan(L, at[L]);
  level = kLendLevels;   // the device's rows are the load's: the next use_level writes its level's
}
void Q4PfRingState::use_level(uint32_t lv) {
  if (lv == level) return;
  imm_.copy(rows->ptr(), rows_at[lv].data(), rows_at[lv].size() * 8);
  level = lv;
}
Q4PfRingState::~Q4PfRingState() {
  if (list) {
    zeCommandListHostSynchronize(list, UINT64_MAX);
    zeCommandListDestroy(list);
  }
}
Q4PfRing Q4PfRingState::view(bool issue_first, bool issue_rest, bool deferred) {
  Q4PfRing r;
  if (deferred) r.defer = &defer;
  if (issue_first) defer.clear();   // a set's walk consumes its own pieces: none left but a failed walk's
  r.stage[0] = stage[0] ? stage[0]->ptr() : nullptr;
  r.stage[1] = stage[1] ? stage[1]->ptr() : nullptr;
  r.rows = rows->as<uint8_t>();
  r.segs = segs_at[level < kLendLevels ? level : 0].data();
  r.list = list;
  r.ev = ev.get();
  r.issue_first = issue_first;
  r.issue_rest = issue_rest;
  return r;
}
void Q4PfRingState::reset() {
  for (uint32_t i = 0; i < ev->size(); ++i) ev->host_reset(i);
}
void Q4PfRingState::read_all() {
  use_level(0);
  for (size_t i = 0; i < segs_at[0].size(); ++i)
    for (const Q4PfRingSeg& g : segs_at[0][i])
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, static_cast<uint8_t*>(stage[i & 1u]->ptr()) + g.off, g.src, g.bytes,
                                             nullptr, 0, nullptr));
}
std::unique_ptr<Q4PfRingState> make_pf_ring(l0::Context& ctx, const loader::Q4DevicePart& part,
                                            const model::Qwen4ExpDesc& card) {
  for (const loader::Q4Layer& L : part.layers)   // the table form (planned with the ring's bytes), any tier
    if (L.expert_row) return std::make_unique<Q4PfRingState>(ctx, part, card);
  return nullptr;
}

Q4LendState::Q4LendState(l0::Context& c, const loader::Q4DevicePart& part, const model::Qwen4ExpDesc& card,
                         const ExpertTier& tier, const std::vector<Region>& regions, ze_command_list_handle_t l,
                         const std::vector<std::vector<std::pair<void*, size_t>>>& segments, uint32_t borrowed)
    : ctx(c), list(l), table_imm_(l0::CmdList::immediate(c)) {
  const uint32_t n = part.end - part.first, E = card.experts;
  table = part.layers[0].expert_row;
  std::vector<uint64_t>& orig = at[0];
  orig.resize(size_t(n) * 2 * E);
  table_imm_.copy(orig.data(), table, orig.size() * 8);
  ev = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2);
  for (auto& t : at) t = orig;
  cur_ = orig;
  host_ = orig;
  part_ = &part;
  tier_ = &tier;
  first_ = part.first;
  layers_ = n;
  E_ = E;
  placed_.assign(size_t(n) * E, 0);
  pinned_.assign(size_t(n) * E, 0);
  perm_.assign(size_t(n) * E, 0);
  eligible_.assign(size_t(n) * E, 0);
  dyn_score_.assign(size_t(n) * E, 0.0f);
  dec_counts_.assign(size_t(n) * E, 0);
  if (const char* dv = std::getenv("B70_Q4_DYNAMIC_LEND"); dv && *dv) {
    if (std::strcmp(dv, "1") == 0) dynamic_ = true;
    else if (std::strcmp(dv, "0") != 0)
      throw std::invalid_argument("B70_Q4_DYNAMIC_LEND must be '0' or '1', got '" + std::string(dv) + "'");
  }
  dynamic_lru_ = dynamic_;
  if (const char* lv = std::getenv("B70_Q4_DYNAMIC_LRU"); lv && *lv) {
    if (std::strcmp(lv, "0") == 0) dynamic_lru_ = false;
    else if (std::strcmp(lv, "1") != 0)
      throw std::invalid_argument("B70_Q4_DYNAMIC_LRU must be '0' or '1', got '" + std::string(lv) + "'");
  }
  if (const char* pv = std::getenv("B70_Q4_DECODE_PROMOTE"); pv && *pv) {
    char* end = nullptr;
    const long v = std::strtol(pv, &end, 10);
    if (!end || *end != '\0' || v < 0 || v > 64)
      throw std::invalid_argument("B70_Q4_DECODE_PROMOTE must be 0..64, got '" + std::string(pv) + "'");
    promo_stride_ = v == 1 ? 8u : uint32_t(v);
  }
  if (const char* sv = std::getenv("B70_Q4_LEND_STATS"); sv && *sv) {
    if (std::strcmp(sv, "1") == 0) stats_enabled_ = true;
    else if (std::strcmp(sv, "0") != 0)
      throw std::invalid_argument("B70_Q4_LEND_STATS must be '0' or '1', got '" + std::string(sv) + "'");
  }
  if (tier.rank.empty() || card.forms.int8()) return;
  for (uint32_t i = 0; i < n; ++i)
    for (uint32_t rpos = 0; rpos < E; ++rpos) {
      const uint32_t e = tier.rank[size_t(part.first + i) * E + rpos];
      const size_t idx = size_t(i) * E + e;
      if (tier.resident(part.first + i, e)) {
        perm_[idx] = 1;
        // Startup prior in selection-rate % (2.0..6.0) preserves the profile when traffic matches,
        // while live routing rates immediately win on domain shift regardless of prompt length.
        dyn_score_[idx] = 2.0f + 4.0f * (float(E - rpos) / float(E));
      } else {
        eligible_[idx] = 1;
        dyn_score_[idx] = 0.05f + 1.90f * (float(E - rpos) / float(E));
      }
    }
  for (uint32_t i = 0; i < n; ++i) {   // each layer's blocks in its form (int4, or int3's smaller tiles)
    gu_.push_back(loader::q4_gate_up_block_bytes(card, part.first + i));
    dn_.push_back(loader::q4_down_block_bytes(card, part.first + i));
  }
  // the pool's segments first, each in its arena, copied in now (the borrowed ones when they come back)
  if (!segments.empty()) {
    seg_ev_ = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 2);
    seg_ops_.list = list;
    seg_ops_.ev = seg_ev_.get();
    ret_ = std::make_unique<SegmentReturns>(seg_ops_, kLendBatchBytes);
    seg_t0_.resize(segments.size());
  }
  for (size_t j = 0; j < segments.size(); ++j) {
    std::vector<Region> rg;
    for (const auto& [ptr, bytes] : segments[j]) rg.push_back({ptr, bytes});
    segs_.push_back(place(rg));
    if (j + borrowed >= segments.size()) continue;
    for (const Copy& cp : segs_.back().copies)
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, cp.dst, cp.src, cp.bytes, nullptr, 0, nullptr));
    set_rows(segs_.back(), true);
    segs_.back().lent = true;
  }
  if (!segs_.empty()) {   // the copies landed: the table at them
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    write_table();
  }
  size_t r = 0, off = 0;   // the region and the offset in it the next block goes to
  uint8_t cls = 4;         // the expert's class so far: the lowest of its blocks' regions
  const auto place = [&](size_t bytes) -> void* {
    while (r < regions.size() && off + bytes > regions[r].bytes) {
      ++r;
      off = 0;
    }
    if (r == regions.size()) return nullptr;
    void* p = static_cast<uint8_t*>(regions[r].ptr) + off;
    off += (bytes + 255) / 256 * 256;
    cls = std::min<uint8_t>(cls, regions[r].far          ? 4
                                 : regions[r].tail       ? 3
                                 : regions[r].keep       ? 2
                                 : regions[r].short_tail ? 1
                                                         : 0);
    return p;
  };
  for (uint32_t j : tier.lend_order(part.first, n, placed_)) {
    const uint32_t i = j / E, e = j % E;
    const size_t a = size_t(i) * 2 * E + e, b = a + E;   // its gate||up and down rows
    cls = 4;
    void* pg = place(gu_[i]);
    void* pd = pg ? place(dn_[i]) : nullptr;
    if (!pd) break;
    copies.push_back({pg, reinterpret_cast<const void*>(orig[a]), gu_[i], cls, a});
    copies.push_back({pd, reinterpret_cast<const void*>(orig[b]), dn_[i], cls, b});
    placed_[j] = 1;
    for (uint32_t L = kMaxLevel - cls; L < kLevels; ++L) {   // the levels that hold this class
      at[L][a] = reinterpret_cast<uint64_t>(pg);
      at[L][b] = reinterpret_cast<uint64_t>(pd);
    }
    ++n_;
    s_ += cls >= 1;
    k_ += cls >= 2;
    t_ += cls >= 3;
    f_ += cls == 4;
  }
  if (dynamic_ || promo_stride_ > 0) {
    orig_perm_ = perm_;
    slot_.resize(perm_.size());
    for (uint32_t j = 0; j < slot_.size(); ++j) slot_[j] = j;
    orig_dyn_score_ = dyn_score_;
    orig_copies_ = copies;
  }
  if (promo_stride_ > 0 && !copies.empty()) {
    promo_ev_ = std::make_unique<l0::SyncEventPool>(ctx, std::vector<const l0::Context*>{&ctx}, 1);
    promo_miss_.assign(size_t(n) * E, 0);
    promo_req_miss_.assign(size_t(n) * E, 0.0f);
    slot_of_expert_.assign(size_t(n) * E, -1);
    slot_last_hit_.assign(copies.size() / 2, 0);
    slot_heat_.assign(copies.size() / 2, 0.0f);
    for (size_t k = 0; k < copies.size(); k += 2) {
      const size_t i = copies[k].row / (2 * E), e = copies[k].row % E;
      slot_of_expert_[i * E + e] = int32_t(k / 2);
    }
  }
}
void Q4LendState::append_batch() {
  const uint32_t slot = (head_ + inflight_) % 2;
  ev->host_reset(slot);
  size_t bytes = 0;
  static const size_t batch = std::getenv("B70_Q4_SMALL_BATCH") ? size_t(32) << 20 : kLendBatchBytes;
  for (; next_ < copies.size() && bytes < batch; ++next_) {
    const Copy& c = copies[next_];
    if (c.cls >= kMaxLevel - level_) continue;   // in place: the table's level holds it
    ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
    bytes += c.bytes;
  }
  end_[slot] = next_;
  ZE_CHECK(zeCommandListAppendBarrier(list, ev->handle(slot), 0, nullptr));
  ++inflight_;
}
void Q4LendState::set_level(uint32_t level) {
  level_ = level;
  write_table();
}
void Q4LendState::write_table() {
  cur_ = at[level_];
  if (filling_)   // the landed batches' copies (those the level does not hold already)
    for (size_t i = 0; i < pub_; ++i)
      if (copies[i].cls < kMaxLevel - level_) cur_[copies[i].row] = reinterpret_cast<uint64_t>(copies[i].dst);
  for (const Group& g : reqs_)
    if (g.lent)
      for (const auto& [i, v] : g.rows) cur_[i] = v;
  table_imm_.copy(table, cur_.data(), cur_.size() * 8);
}
Q4LendState::Group Q4LendState::place(const std::vector<Region>& regions) {
  Group g;
  if (tier_->rank.empty()) return g;
  size_t r = 0, off = 0;
  const auto place = [&](size_t bytes) -> void* {
    while (r < regions.size() && off + bytes > regions[r].bytes) {
      ++r;
      off = 0;
    }
    if (r == regions.size()) return nullptr;
    void* p = static_cast<uint8_t*>(regions[r].ptr) + off;
    off += (bytes + 255) / 256 * 256;
    return p;
  };
  for (uint32_t j : tier_->lend_order(first_, layers_, placed_)) {
    const uint32_t i = j / E_, e = j % E_;
    void* pg = place(gu_[i]);
    void* pd = pg ? place(dn_[i]) : nullptr;
    if (!pd) break;
    const size_t a = size_t(i) * 2 * E_ + e, b = a + E_;
    g.copies.push_back({pg, reinterpret_cast<const void*>(host_[a]), gu_[i], 0, a});
    g.copies.push_back({pd, reinterpret_cast<const void*>(host_[b]), dn_[i], 0, b});
    g.rows.push_back({a, reinterpret_cast<uint64_t>(pg)});
    g.rows.push_back({b, reinterpret_cast<uint64_t>(pd)});
    placed_[j] = 1;
    pinned_[j] = 1;
  }
  return g;
}
uint32_t Q4LendState::add_request(const std::vector<Region>& regions) {
  reqs_.push_back(place(regions));
  return uint32_t(reqs_.size() - 1);
}
void Q4LendState::set_rows(const Group& g, bool in) {
  for (const auto& [i, v] : g.rows)
    for (auto& t : at) t[i] = in ? v : host_[i];
}
Q4LendState::~Q4LendState() {
  if (segments_copying() || !promo_inflight_.empty()) zeCommandListHostSynchronize(list, UINT64_MAX);
  if (stats_enabled_) {
    const uint64_t total_obs = stat_decode_obs_hits_ + stat_decode_obs_misses_;
    const double hit_pct = total_obs > 0 ? 100.0 * double(stat_decode_obs_hits_) / double(total_obs) : 0.0;
    const double miss_per_tok = stat_decode_obs_rows_ > 0 ? double(stat_decode_obs_misses_) / double(stat_decode_obs_rows_) : 0.0;
    std::fprintf(stderr,
                 "experts lend stats: retargets=%llu l2_swaps=%llu (%.1f MiB) promo_batches=%llu promo_experts=%llu "
                 "(%.1f MiB) promo_cooldowns=%llu decode_obs_rows=%llu hit=%.2f%% misses/tok=%.2f\n",
                 static_cast<unsigned long long>(stat_retarget_calls_),
                 static_cast<unsigned long long>(stat_l2_swaps_), double(stat_l2_bytes_) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(stat_promo_batches_),
                 static_cast<unsigned long long>(stat_promo_experts_), double(stat_promo_bytes_) / (1024.0 * 1024.0),
                 static_cast<unsigned long long>(stat_promo_skipped_churn_),
                 static_cast<unsigned long long>(stat_decode_obs_rows_), hit_pct, miss_per_tok);
  }
}
void Q4LendState::SegOps::copy(void* dst, const void* src, size_t bytes) {
  ZE_CHECK(zeCommandListAppendMemoryCopy(list, dst, src, bytes, nullptr, 0, nullptr));
}
void Q4LendState::SegOps::fence(uint32_t slot) {
  ev->host_reset(slot);
  ZE_CHECK(zeCommandListAppendBarrier(list, ev->handle(slot), 0, nullptr));
}
bool Q4LendState::SegOps::landed(uint32_t slot) { return ev->signalled(slot); }
void Q4LendState::SegOps::wait(uint32_t slot) {
  if (!ev->host_wait(slot, UINT64_MAX))
    throw std::runtime_error("runtime::qwen4exp::Q4LendState: a segment's expert copy did not land");
}
bool Q4LendState::land(const std::vector<uint32_t>& done) {
  for (const uint32_t j : done) {
    segs_[j].lent = true;
    set_rows(segs_[j], true);
    std::fprintf(stderr, "experts: segment %u's %zu experts landed %.1f ms after it went back (copied beside the "
                 "steps), their rows at them\n", j, segs_[j].copies.size() / 2,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - seg_t0_[j]).count());
  }
  if (done.empty()) return false;
  replan = true;
  write_table();
  return true;
}
void Q4LendState::unlend_segment(uint32_t j) {
  if (j >= segs_.size()) return;   // nothing placed (a tier without a rank, int3 experts)
  if (ret_ && ret_->copying(j)) land(ret_->cancel(j));   // its copy in waited for or dropped: the arena unmaps next
  Group& g = segs_[j];
  if (!g.lent) return;
  g.lent = false;
  set_rows(g, false);
  replan = true;
  write_table();
}
void Q4LendState::lend_segment(uint32_t j) {
  if (j >= segs_.size() || segs_[j].lent || ret_->copying(j)) return;
  Group& g = segs_[j];
  if (g.copies.empty()) return;
  std::vector<SegmentReturns::Copy> copies;
  for (const Copy& c : g.copies) copies.push_back({c.dst, c.src, c.bytes});
  ret_->begin(j, std::move(copies));
  seg_t0_[j] = std::chrono::steady_clock::now();
}
uint32_t Q4LendState::segment_experts() const {
  size_t n = 0;
  for (const Group& g : segs_)
    if (g.lent) n += g.copies.size() / 2;
  return uint32_t(n);
}
void Q4LendState::lend_request(uint32_t g) {
  Group& q = reqs_.at(g);
  if (q.lent || q.copies.empty()) return;
  for (const Copy& c : q.copies) ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  q.lent = true;
  write_table();
}
void Q4LendState::reclaim_request(uint32_t g) {
  Group& q = reqs_.at(g);
  if (!q.lent) return;
  q.lent = false;
  write_table();
}
void Q4LendState::fill() {
  if (!promo_inflight_.empty()) finish_promotions(/*write=*/true);
  if (copies.empty() || filling_ || level_ == kMaxLevel) return;
  next_ = pub_ = 0;
  head_ = inflight_ = 0;
  filling_ = true;
}
void Q4LendState::fill_now() {
  if (!promo_inflight_.empty()) finish_promotions(/*write=*/true);
  if (copies.empty() || filling_ || level_ == kMaxLevel) return;
  for (const Copy& c : copies)
    if (c.cls < kMaxLevel - level_) ZE_CHECK(zeCommandListAppendMemoryCopy(list, c.dst, c.src, c.bytes, nullptr, 0, nullptr));
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  set_level(kMaxLevel);
}
bool Q4LendState::ready() const {
  return (filling_ && (inflight_ == 0 || ev->signalled(head_))) || (ret_ && ret_->due()) ||
         (!promo_inflight_.empty() && promo_ev_ && promo_ev_->signalled(0)) ||
         (promo_pending_.load(std::memory_order_acquire) && promo_inflight_.empty() && level_ == kMaxLevel && !filling_ &&
          !segments_copying());
}
bool Q4LendState::lend() {
  const bool landed = ret_ && land(ret_->poll());   // the segments whose copies have all landed: their rows in
  const size_t was = pub_;
  if (filling_ && inflight_ == 0) {   // a fill's first batches
    append_batch();
    if (next_ < copies.size()) append_batch();
  }
  while (filling_ && inflight_ > 0 && ev->signalled(head_)) {   // each landed batch: its rows in, the next on the list
    pub_ = end_[head_];
    head_ = (head_ + 1) % 2;
    --inflight_;
    if (next_ < copies.size()) append_batch();
  }
  bool changed = landed;
  if (filling_ && inflight_ == 0) {
    filling_ = false;
    set_level(kMaxLevel);
    changed = true;
  } else if (pub_ != was) {
    write_table();
    changed = true;
  }
  if (!promo_inflight_.empty() && promo_ev_ && promo_ev_->signalled(0)) {
    changed = publish_promotions(/*write=*/true) || changed;
  }
  if (promo_pending_.load(std::memory_order_acquire) && promo_inflight_.empty() && level_ == kMaxLevel && !filling_ &&
      !segments_copying()) {
    changed = launch_decode_promotions() || changed;
  }
  return changed;
}
bool Q4LendState::reclaim(bool staged, uint32_t walk, bool short_walk) {
  promo_pending_.store(false, std::memory_order_release);
  // the most a prefill of this kind leaves lent
  const uint32_t cap = walk > kPfCWide ? 0 : walk > kPfC ? 1 : staged ? 2 : short_walk ? 4 : 3;
  uint32_t level = std::min(level_, cap);
  bool landed = false;   // the table holds a fill's landed batches past its level
  if (!promo_inflight_.empty()) landed = finish_promotions(/*write=*/false) || landed;
  if (filling_) {   // the batches in flight land first: the table holds the fill's first level and its landed batches
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    landed = pub_ > 0 || landed;
    filling_ = false;
    inflight_ = 0;
    // the copies are placed by class, highest first: the ones level `cap` holds are in place once the fill passed them
    size_t need = 0;
    while (need < copies.size() && copies[need].cls >= kMaxLevel - cap) ++need;
    if (cap > level_ && need > 0 && next_ >= need) level = cap;
  }
  if (level == level_ && !landed) return false;
  set_level(level);
  return true;
}
bool Q4LendState::sample_decode_step(uint32_t rows) {
  if ((!dynamic_ && !promo_stride_) || rows == 0) return false;
  if (promo_stride_ > 0 || rows > 1) return true;
  std::lock_guard<std::mutex> lk(dec_mu_);
  return (++dec_step_ & 3u) == 0;
}
void Q4LendState::observe_routes(const model::Qwen4ExpDesc& d, l0::CmdList& imm, const Qwen4ExpBuffers& bufs,
                                 uint32_t rows, uint64_t cut_rows) {
  if (d.dense() || !sample_decode_step(rows)) return;
  uint32_t live_rows = 0;
  for (uint32_t r = 0; r < rows; ++r)
    if ((cut_rows & (uint64_t(1) << r)) == 0) ++live_rows;
  if (live_rows == 0) return;
  thread_local std::vector<uint32_t> buf;
  thread_local std::vector<uint32_t> counts;
  const size_t total_words = bufs.routes.size() / 4;
  buf.resize(total_words);
  counts.assign(size_t(d.layers) * d.experts, 0);
  // Single contiguous readback across all layers (e.g. 6 KiB for M=1) instead of L synchronous copies.
  imm.copy(buf.data(), bufs.routes.ptr(), total_words * 4);
  for (uint32_t l = 0; l < d.layers; ++l) {
    const size_t loff = bufs.route_off(l) / 4;
    uint32_t* lc = counts.data() + size_t(l) * d.experts;
    for (uint32_t r = 0; r < rows; ++r) {
      if ((cut_rows & (uint64_t(1) << r)) != 0) continue;
      const uint32_t* rw = buf.data() + loff + size_t(r) * kRouteWords + kernels::qwen4exp::route::kIds;
      for (uint32_t k = 0; k < d.top_k; ++k)
        if (rw[k] < d.experts) ++lc[rw[k]];
    }
  }
  observe_decode(counts, live_rows);
}

void Q4LendState::observe_decode(std::span<const uint32_t> counts, uint32_t rows) {
  if ((!dynamic_ && !promo_stride_) || rows == 0) return;
  std::lock_guard<std::mutex> lk(dec_mu_);
  if (counts.size() < dec_counts_.size()) return;
  if (dynamic_) {
    for (size_t j = 0; j < dec_counts_.size(); ++j) dec_counts_[j] += counts[j];
    dec_rows_ += rows;
  }
  if (promo_stride_ > 0 || stats_enabled_) {
    stat_decode_obs_rows_ += rows;
    const bool track_slots = promo_stride_ > 0 && !slot_of_expert_.empty();
    for (size_t j = 0; j < dec_counts_.size(); ++j) {
      const uint32_t c = counts[j];
      if (c == 0) continue;
      if (perm_[j] || placed_[j]) {
        stat_decode_obs_hits_ += c;
        if (track_slots) {
          const int32_t s = slot_of_expert_[j];
          if (s >= 0) {
            slot_last_hit_[size_t(s)] = promo_step_;
            slot_heat_[size_t(s)] += float(c);
          }
        }
      } else {
        stat_decode_obs_misses_ += c;
        if (track_slots) promo_miss_[j] += c;
      }
    }
    if (track_slots) {
      promo_rows_ += rows;
      if (promo_rows_ >= promo_stride_ && level_ == kMaxLevel && !filling_ && !segments_copying() &&
          promo_inflight_.empty())
        promo_pending_.store(true, std::memory_order_release);
    }
  }
}
bool Q4LendState::publish_promotions(bool write) {
  if (promo_inflight_.empty()) return false;
  for (const PromoSlot& ps : promo_inflight_) {
    const uint32_t i = ps.new_j / E_, e = ps.new_j % E_;
    const size_t a = size_t(i) * 2 * E_ + e, b = a + E_;
    const uint8_t cls = copies[ps.k].cls;
    copies[ps.k].src = reinterpret_cast<const void*>(host_[a]);
    copies[ps.k].row = a;
    copies[ps.k + 1].src = reinterpret_cast<const void*>(host_[b]);
    copies[ps.k + 1].row = b;
    placed_[ps.new_j] = 1;
    const size_t s = ps.k / 2;
    slot_of_expert_[ps.new_j] = int32_t(s);
    slot_last_hit_[s] = promo_step_;
    slot_heat_[s] = promo_req_miss_[ps.new_j];
    promo_req_miss_[ps.new_j] = 0.0f;
    for (uint32_t L = kMaxLevel - cls; L < kLevels; ++L) {
      at[L][a] = reinterpret_cast<uint64_t>(copies[ps.k].dst);
      at[L][b] = reinterpret_cast<uint64_t>(copies[ps.k + 1].dst);
    }
  }
  promo_inflight_.clear();
  replan = true;
  if (write) write_table();
  return true;
}
bool Q4LendState::finish_promotions(bool write) {
  if (promo_inflight_.empty()) return false;
  if (!promo_ev_->host_wait(0, UINT64_MAX))
    throw std::runtime_error("runtime::qwen4exp::Q4LendState: a decode-promotion expert copy did not land");
  return publish_promotions(write);
}
bool Q4LendState::launch_decode_promotions() {
  promo_pending_.store(false, std::memory_order_release);
  if (promo_stride_ == 0 || copies.empty() || level_ != kMaxLevel || filling_ || segments_copying() ||
      !promo_inflight_.empty())
    return false;
  const size_t total_e = size_t(layers_) * E_;
  const size_t nslots = copies.size() / 2;
  thread_local std::vector<uint32_t> miss;
  miss.resize(total_e);
  uint32_t window_rows = promo_stride_;
  {
    std::lock_guard<std::mutex> lk(dec_mu_);
    std::copy(promo_miss_.begin(), promo_miss_.end(), miss.begin());
    std::fill(promo_miss_.begin(), promo_miss_.end(), 0u);
    window_rows = std::max(promo_stride_, promo_rows_);
    promo_rows_ = 0;
  }
  const uint32_t cur_window = promo_step_++;
  constexpr float kMissDecay = 0.50f;
  constexpr float kSlotDecay = 0.65f;
  // Estimate expected net saved misses over horizon H minus transfer/contention cost:
  //   V(e, v) = H * (rate_e - rate_v) - C_transfer_misses
  // Under elevated prompt domain-shift churn (promo_churn_ -> 1), shrink the amortization horizon,
  // tighten the transfer-cost hurdle and cap per-batch BCS transfers so short turns are not stalled.
  const float churn = std::clamp(promo_churn_, 0.0f, 1.0f);
  const float horizon = 48.0f - 20.0f * churn;            // 48 tok stable -> 28 tok under rapid alternation
  const float transfer_cost = 1.40f + 0.80f * churn;      // 1.4 misses stable -> 2.2 misses under rapid alternation
  const float admit_min = 1.85f + 0.45f * churn;          // >= 1.85 stable -> >= 2.30 decayed misses under high churn
  const size_t max_batch = size_t(std::lround(16.0f - 6.0f * churn));   // 16 stable -> 10 under rapid alternation
  const float eff_miss_rows = float(window_rows) / (1.0f - kMissDecay);
  const float eff_slot_rows = float(window_rows) / (1.0f - kSlotDecay);
  std::vector<uint32_t> cands;
  for (size_t j = 0; j < total_e; ++j) {
    promo_req_miss_[j] = promo_req_miss_[j] * kMissDecay + float(miss[j]);
    if (eligible_[j] && !placed_[j] && !pinned_[j] && promo_req_miss_[j] >= admit_min)
      cands.push_back(uint32_t(j));
  }
  for (size_t s = 0; s < nslots; ++s) slot_heat_[s] *= kSlotDecay;
  if (cands.empty() || max_batch == 0) return false;
  const size_t ncand = std::min(max_batch, cands.size());
  if (cands.size() > ncand)
    std::partial_sort(cands.begin(), cands.begin() + ncand, cands.end(), [&](uint32_t x, uint32_t y) {
      if (promo_req_miss_[x] != promo_req_miss_[y]) return promo_req_miss_[x] > promo_req_miss_[y];
      return dyn_score_[x] > dyn_score_[y];
    });
  else
    std::sort(cands.begin(), cands.end(), [&](uint32_t x, uint32_t y) {
      if (promo_req_miss_[x] != promo_req_miss_[y]) return promo_req_miss_[x] > promo_req_miss_[y];
      return dyn_score_[x] > dyn_score_[y];
    });

  // Only evict L1 scratch slots that were not routed in the just-finished window; coldest and least-recently-used
  // first, preferring transient slots (lower cls, lower dyn_score_) so decode promotion does not overwrite
  // cross-domain anchor slots (cls >= 2) during short single-turn bursts.
  const bool protect_anchors = churn > 0.30f;
  std::vector<size_t> victims;
  victims.reserve(nslots);
  for (size_t s = 0; s < nslots; ++s) {
    if (slot_last_hit_[s] < cur_window) {
      if (protect_anchors && copies[s * 2].cls >= 2) continue;
      victims.push_back(s);
    }
  }
  if (victims.empty()) return false;
  const auto victim_less = [&](size_t a, size_t b) {
    const uint8_t ca = copies[a * 2].cls, cb = copies[b * 2].cls;
    const bool aa = ca >= 2, ab = cb >= 2;
    if (aa != ab) return !aa;   // always evict cls <= 1 before disturbing cls >= 2 anchor slots
    const float ha = slot_heat_[a] > 0.10f ? slot_heat_[a] : 0.0f;
    const float hb = slot_heat_[b] > 0.10f ? slot_heat_[b] : 0.0f;
    if (ha != hb) return ha < hb;
    if (slot_last_hit_[a] != slot_last_hit_[b]) return slot_last_hit_[a] < slot_last_hit_[b];
    const size_t ra = copies[a * 2].row, rb = copies[b * 2].row;
    const size_t ja = (ra / (2 * E_)) * E_ + (ra % E_), jb = (rb / (2 * E_)) * E_ + (rb % E_);
    return dyn_score_[ja] < dyn_score_[jb];
  };
  const bool uniform_blocks = std::all_of(gu_.begin(), gu_.end(), [&](size_t b) { return b == gu_[0]; }) &&
                              std::all_of(dn_.begin(), dn_.end(), [&](size_t b) { return b == dn_[0]; });
  const size_t nvict = std::min(ncand, victims.size());
  if (uniform_blocks && victims.size() > nvict)
    std::partial_sort(victims.begin(), victims.begin() + nvict, victims.end(), victim_less);
  else
    std::sort(victims.begin(), victims.end(), victim_less);

  std::vector<uint8_t> victim_used(victims.size(), 0);
  std::vector<PromoSlot> plan;
  plan.reserve(nvict);
  for (size_t idx = 0; idx < ncand && plan.size() < nvict; ++idx) {
    const uint32_t cj = cands[idx];
    const uint32_t ci = cj / E_;
    size_t vpos = victims.size();
    for (size_t vp = 0; vp < victims.size(); ++vp) {
      if (victim_used[vp]) continue;
      const size_t vs = victims[vp];
      if (gu_[ci] <= orig_copies_[vs * 2].bytes && dn_[ci] <= orig_copies_[vs * 2 + 1].bytes) {
        vpos = vp;
        break;
      }
    }
    if (vpos == victims.size()) continue;
    const size_t vs = victims[vpos];
    const float rate_e = promo_req_miss_[cj] / eff_miss_rows;
    const float rate_v = slot_heat_[vs] / eff_slot_rows;
    const float expected_net_saves = horizon * (rate_e - rate_v) - transfer_cost;
    if (expected_net_saves <= 0.0f) {
      if (uniform_blocks) break;
      continue;
    }
    victim_used[vpos] = 1;
    plan.push_back({vs * 2, cj});
  }
  if (plan.empty()) return false;

  // Phase 1: detach victims in the live address table synchronously before BCS writes their VRAM slots.
  for (const PromoSlot& ps : plan) {
    const size_t a = copies[ps.k].row, b = copies[ps.k + 1].row;
    const size_t i = a / (2 * E_), e = a % E_;
    const size_t old_j = i * E_ + e;
    const uint8_t cls = copies[ps.k].cls;
    placed_[old_j] = 0;
    slot_of_expert_[old_j] = -1;
    for (uint32_t L = kMaxLevel - cls; L < kLevels; ++L) {
      at[L][a] = host_[a];
      at[L][b] = host_[b];
    }
  }
  replan = true;
  write_table();

  // Phase 2: issue async H2D copies on BCS behind a host-visible event; decode continues on CCS without waiting.
  promo_ev_->host_reset(0);
  for (const PromoSlot& ps : plan) {
    const uint32_t i = ps.new_j / E_, e = ps.new_j % E_;
    const size_t a = size_t(i) * 2 * E_ + e, b = a + E_;
    copies[ps.k].bytes = gu_[i];
    copies[ps.k + 1].bytes = dn_[i];
    ZE_CHECK(zeCommandListAppendMemoryCopy(list, copies[ps.k].dst, reinterpret_cast<const void*>(host_[a]), gu_[i],
                                           nullptr, 0, nullptr));
    ZE_CHECK(zeCommandListAppendMemoryCopy(list, copies[ps.k + 1].dst, reinterpret_cast<const void*>(host_[b]), dn_[i],
                                           nullptr, 0, nullptr));
    stat_promo_bytes_ += gu_[i] + dn_[i];
  }
  ZE_CHECK(zeCommandListAppendBarrier(list, promo_ev_->handle(0), 0, nullptr));
  promo_inflight_ = std::move(plan);
  ++stat_promo_batches_;
  stat_promo_experts_ += promo_inflight_.size();
  return true;
}
bool Q4LendState::retarget_routes(const Qwen4ExpPrefillScratch& s, const model::Qwen4ExpDesc& d,
                                  uint32_t wrows, uint32_t nrows, uint32_t max_swaps) {
  if (!dynamic_ || !nrows) return false;
  const uint32_t take = std::min({nrows, wrows, 512u});
  const size_t words = size_t(take) * kRouteWords;
  thread_local std::vector<uint32_t> buf, counts;
  buf.resize(size_t(d.layers) * words);
  for (uint32_t l = 0; l < d.layers; ++l) {
    const size_t off = pf_route_at(l, wrows) + size_t(nrows - take) * kRouteWords * 4;
    ZE_CHECK(zeCommandListAppendMemoryCopy(list, buf.data() + l * words,
                                           static_cast<const uint8_t*>(s.routes.ptr()) + off,
                                           words * 4, nullptr, 0, nullptr));
  }
  counts.assign(size_t(d.layers) * d.experts, 0);
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  for (uint32_t l = 0; l < d.layers; ++l) {
    uint32_t* lc = counts.data() + size_t(l) * d.experts;
    for (uint32_t r = 0; r < take; ++r) {
      const uint32_t* row = buf.data() + l * words + size_t(r) * kRouteWords + kq::route::kIds;
      for (uint32_t k = 0; k < d.top_k; ++k)
        if (row[k] < d.experts) ++lc[row[k]];
    }
  }
  return retarget(counts, take, std::min(max_swaps, std::max(64u, take * 3u)));
}
bool Q4LendState::retarget(std::span<const uint32_t> counts, uint32_t sample_rows, uint32_t max_swaps) {
  if (!dynamic_ || copies.empty() || filling_ || counts.size() < size_t(layers_) * E_) return false;
  ++stat_retarget_calls_;
  const size_t total_e = size_t(layers_) * E_;
  // Fold accumulated decode-time routing statistics into L2 heat first so active generation domains stay hot.
  {
    std::lock_guard<std::mutex> lk(dec_mu_);
    if (dec_rows_ > 0) {
      constexpr float kDecDecay = 0.70f;
      const float dec_scale = 75.0f / float(dec_rows_);
      for (size_t j = 0; j < total_e; ++j)
        dyn_score_[j] = dyn_score_[j] * kDecDecay + float(dec_counts_[j]) * dec_scale;
      std::fill(dec_counts_.begin(), dec_counts_.end(), 0u);
      dec_rows_ = 0;
    }
  }
  // Short single-turn prompts (< 128 rows) update L2 gently so rapid domain ping-pong does not evict permanent
  // experts, while the L1 scratch score below reacts immediately to the current prompt.
  const bool short_prompt = sample_rows < 128u;
  const float decay = short_prompt ? 0.78f : 0.55f;
  const float weight = short_prompt ? 0.45f : 1.00f;
  const float scale = (100.0f * weight) / float(std::max<uint32_t>(1u, sample_rows));
  uint32_t active_host = 0;
  for (size_t j = 0; j < total_e; ++j) {
    dyn_score_[j] = dyn_score_[j] * decay + float(counts[j]) * scale;
    if (eligible_[j] && counts[j] > 0) ++active_host;
  }
  if (active_host == 0) return false;
  bool table_changed = false;
  float keep_cov = 1.0f;
  if (level_ > 0) {
    const uint32_t kept_cls = kMaxLevel - level_;
    uint32_t kept_hits = 0, total_host_hits = 0;
    for (size_t j = 0; j < size_t(layers_) * E_; ++j)
      if (eligible_[j]) total_host_hits += counts[j];
    for (size_t k = 0; k < copies.size(); k += 2) {
      if (copies[k].cls >= kept_cls) {
        const size_t i = copies[k].row / (2 * E_), e = copies[k].row % E_;
        kept_hits += counts[i * E_ + e];
      }
    }
    if (total_host_hits > 0) keep_cov = float(kept_hits) / float(total_host_hits);
    // If kept scratch slots cover less than 25% of this prompt's host expert traffic, drop to level 0
    // so every scratch slot retargets to the active prompt's hottest experts and refills via BCS.
    // On a short-walk level (level_ == 4, ~90% of scratch kept), a partial shift (< 45% coverage)
    // releases cls == 1 short-tail slots (level_ -> 3) while keeping the 320 cls >= 2 anchor slots resident.
    if (total_host_hits > 0 && kept_hits * 4 < total_host_hits) {
      set_level(0);
      table_changed = true;
    } else if (level_ == 4 && total_host_hits > 0 && kept_hits * 100 < total_host_hits * 45) {
      set_level(3);
      table_changed = true;
    }
  }
  if (promo_stride_ > 0 && !slot_of_expert_.empty()) {
    // Track domain stability from how well kept L1 scratch slots match the incoming prompt.
    // On a domain shift, clear stale miss heat and cool outgoing L1 slots so decode promotion does not
    // chase the outgoing domain or overwrite cross-domain cls >= 2 anchor slots.
    const bool domain_shift = keep_cov < 0.45f;
    promo_churn_ = domain_shift ? std::min(1.0f, promo_churn_ * 0.55f + 0.50f) : promo_churn_ * 0.45f;
    if (domain_shift) ++stat_promo_skipped_churn_;
    std::lock_guard<std::mutex> lk(dec_mu_);
    std::fill(promo_miss_.begin(), promo_miss_.end(), 0u);
    promo_rows_ = 0;
    const float miss_keep = domain_shift ? 0.0f : 0.35f;
    for (float& m : promo_req_miss_) m *= miss_keep;
    const float slot_keep = domain_shift ? 0.30f : 0.75f;
    for (float& h : slot_heat_) h *= slot_keep;
    promo_pending_.store(false, std::memory_order_release);
  }
  const uint32_t cut_cls = kMaxLevel - level_;
  // Release every reclaimed scratch slot (cls < cut_cls) first so those host experts can also compete for permanent VRAM.
  std::vector<size_t> free_slots;
  for (size_t k = 0; k < copies.size(); k += 2) {
    const uint8_t cls = copies[k].cls;
    if (cls >= cut_cls) continue;
    const size_t a = copies[k].row, b = copies[k + 1].row;
    const size_t i = a / (2 * E_), e = a % E_;
    placed_[i * E_ + e] = 0;
    if (!slot_of_expert_.empty()) {
      slot_of_expert_[i * E_ + e] = -1;
      slot_last_hit_[k / 2] = 0;
      slot_heat_[k / 2] = 0.0f;
    }
    for (uint32_t L = kMaxLevel - cls; L < kLevels; ++L) {
      at[L][a] = host_[a];
      at[L][b] = host_[b];
    }
    free_slots.push_back(k);
  }
  // In-place per-layer permanent VRAM <-> host mirror swaps: preserves every layer's mirror bounds so
  // Q4PfRingState and CpuExperts require zero extra VRAM or host RAM. Skipped on layers whose host mirror is
  // shared across sibling engines (e.g. replica-tp) so another engine's weights are never mutated in place.
  if (dynamic_lru_ && max_swaps > 0 && !gu_.empty() && !dn_.empty() && !(ret_ && ret_->busy())) {
    std::vector<SwapPair> all_swaps;
    std::vector<uint32_t> cold_vram, hot_host;
    cold_vram.reserve(E_);
    hot_host.reserve(E_);
    const float mult = short_prompt ? 1.65f : 1.25f;
    const float margin = short_prompt ? 4.5f : 1.5f;
    for (uint32_t i = 0; i < layers_; ++i) {
      if (gu_[i] == 0 || dn_[i] == 0) continue;
      if (shared_mirror(i)) {
        if (!shared_warned_) {
          shared_warned_ = true;
          std::fprintf(stderr, "experts: host mirrors are shared across engines; disabling in-place L2 LRU swaps (keeping L1 scratch retargeting)\n");
        }
        continue;
      }
      cold_vram.clear();
      hot_host.clear();
      float min_cold = 1e30f, max_hot = -1e30f;
      for (uint32_t e = 0; e < E_; ++e) {
        const uint32_t j = i * E_ + e;
        if (perm_[j]) {
          cold_vram.push_back(j);
          min_cold = std::min(min_cold, dyn_score_[j]);
        } else if (eligible_[j] && !pinned_[j] && !placed_[j]) {
          hot_host.push_back(j);
          max_hot = std::max(max_hot, dyn_score_[j]);
        }
      }
      // Fast O(E) reject: skip sorting layers where no host expert beats the coldest VRAM expert by margin.
      if (cold_vram.empty() || hot_host.empty() || max_hot <= min_cold * mult + margin) continue;
      std::sort(cold_vram.begin(), cold_vram.end(),
                [&](uint32_t x, uint32_t y) { return dyn_score_[x] < dyn_score_[y]; });
      std::sort(hot_host.begin(), hot_host.end(),
                [&](uint32_t x, uint32_t y) { return dyn_score_[x] > dyn_score_[y]; });
      const size_t m = std::min(cold_vram.size(), hot_host.size());
      for (size_t p = 0; p < m; ++p) {
        const uint32_t vc = cold_vram[p], hh = hot_host[p];
        if (dyn_score_[hh] <= dyn_score_[vc] * mult + margin) break;
        all_swaps.push_back({dyn_score_[hh] - dyn_score_[vc], vc, hh});
      }
    }
    if (!all_swaps.empty()) {
      const uint32_t swap_cap = short_prompt ? std::min<uint32_t>(max_swaps, 48u) : max_swaps;
      const size_t nswap = std::min<size_t>(swap_cap, all_swaps.size());
      if (all_swaps.size() > nswap)
        std::partial_sort(all_swaps.begin(), all_swaps.begin() + nswap, all_swaps.end(),
                          [](const SwapPair& a, const SwapPair& b) { return a.gain > b.gain; });
      execute_swaps(all_swaps, nswap);
      replan = true;
      write_table();
      table_changed = true;
    }
  }
  if (free_slots.empty()) return table_changed;
  // Rank remaining unplaced host experts globally across layers for the fast L1 scratch slots:
  // combine current-prompt routing rate strongly with L2 heat so short prompts adapt immediately.
  const float l1_scale = 100.0f / float(std::max<uint32_t>(1u, sample_rows));
  auto l1_score = [&](uint32_t j) -> float { return dyn_score_[j] * 0.25f + float(counts[j]) * l1_scale; };
  std::vector<uint32_t> cand;
  cand.reserve(size_t(layers_) * E_);
  for (uint32_t j = 0; j < layers_ * E_; ++j)
    if (eligible_[j] && !placed_[j]) cand.push_back(j);
  const bool uniform_blocks = std::all_of(gu_.begin(), gu_.end(), [&](size_t b) { return b == gu_[0]; }) &&
                              std::all_of(dn_.begin(), dn_.end(), [&](size_t b) { return b == dn_[0]; });
  const size_t take = std::min(free_slots.size(), cand.size());
  if (uniform_blocks)
    std::partial_sort(cand.begin(), cand.begin() + take, cand.end(),
                      [&](uint32_t x, uint32_t y) { return l1_score(x) > l1_score(y); });
  else
    std::sort(cand.begin(), cand.end(), [&](uint32_t x, uint32_t y) { return l1_score(x) > l1_score(y); });
  // Assign highest-scoring experts to the earliest fitting free slots (highest cls first -> landed in earliest fill batch).
  std::vector<uint8_t> slot_used(free_slots.size(), 0);
  size_t assigned = 0;
  for (size_t ci = 0; ci < cand.size() && assigned < take; ++ci) {
    const uint32_t j = cand[ci];
    const uint32_t i = j / E_, e = j % E_;
    size_t fs = free_slots.size();
    for (size_t s = 0; s < free_slots.size(); ++s) {
      if (slot_used[s]) continue;
      const size_t k = free_slots[s];
      if (gu_[i] <= orig_copies_[k].bytes && dn_[i] <= orig_copies_[k + 1].bytes) {
        fs = s;
        break;
      }
    }
    if (fs == free_slots.size()) continue;
    slot_used[fs] = 1;
    ++assigned;
    const size_t k = free_slots[fs];
    const uint8_t cls = copies[k].cls;
    const size_t a = size_t(i) * 2 * E_ + e, b = a + E_;
    copies[k].src = reinterpret_cast<const void*>(host_[a]);
    copies[k].bytes = gu_[i];
    copies[k].row = a;
    copies[k + 1].src = reinterpret_cast<const void*>(host_[b]);
    copies[k + 1].bytes = dn_[i];
    copies[k + 1].row = b;
    placed_[j] = 1;
    if (!slot_of_expert_.empty()) {
      slot_of_expert_[j] = int32_t(k / 2);
      slot_last_hit_[k / 2] = promo_step_;
      slot_heat_[k / 2] = 1.0f;
      promo_req_miss_[j] = 0.0f;
    }
    for (uint32_t L = kMaxLevel - cls; L < kLevels; ++L) {
      at[L][a] = reinterpret_cast<uint64_t>(copies[k].dst);
      at[L][b] = reinterpret_cast<uint64_t>(copies[k + 1].dst);
    }
  }
  replan = true;
  return table_changed;
}
bool Q4LendState::shared_mirror(uint32_t layer) const {
  return part_ && layer < part_->layers.size() && part_->layers[layer].mirror &&
         part_->layers[layer].mirror.use_count() > 1;
}
void Q4LendState::execute_swaps(const std::vector<SwapPair>& swaps, size_t nswap) {
  if (nswap == 0) return;
  stat_l2_swaps_ += nswap;
  constexpr size_t kSwapBatch = 16;
  size_t slot_bytes = 0;
  for (uint32_t i = 0; i < layers_; ++i) slot_bytes = std::max(slot_bytes, gu_[i] + dn_[i]);
  for (size_t s = 0; s < nswap; ++s) {
    const uint32_t li = swaps[s].vc / E_;
    stat_l2_bytes_ += uint64_t(gu_[li] + dn_[li]) * 2;
  }
  for (uint32_t bi = 0; bi < (nswap > kSwapBatch ? 2u : 1u); ++bi)
    if (!swap_stage_[bi])
      swap_stage_[bi] = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host, kSwapBatch * slot_bytes);
  // Double-buffered pipelining: submit batch b + 1 on BCS while CPU memcpy commits batch b's host writes
  // (every swap pair uses disjoint experts, so batch b + 1's host sources never alias batch b's destinations).
  auto submit_batch = [&](size_t off, size_t nb, uint32_t buf_idx) {
    uint8_t* const st_base = swap_stage_[buf_idx]->as<uint8_t>();
    for (size_t b = 0; b < nb; ++b) {
      const uint32_t vc = swaps[off + b].vc;
      const uint32_t li = vc / E_;
      const size_t gu = gu_[li], dn = dn_[li];
      const size_t vc_a = size_t(li) * 2 * E_ + (vc % E_), vc_b = vc_a + E_;
      uint8_t* const st = st_base + b * slot_bytes;
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, st, reinterpret_cast<const void*>(at[0][vc_a]), gu, nullptr, 0, nullptr));
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, st + gu, reinterpret_cast<const void*>(at[0][vc_b]), dn, nullptr, 0, nullptr));
    }
    ZE_CHECK(zeCommandListAppendBarrier(list, nullptr, 0, nullptr));
    for (size_t b = 0; b < nb; ++b) {
      const uint32_t vc = swaps[off + b].vc, hh = swaps[off + b].hh;
      const uint32_t li = vc / E_;
      const size_t gu = gu_[li], dn = dn_[li];
      const size_t vc_a = size_t(li) * 2 * E_ + (vc % E_), vc_b = vc_a + E_;
      const size_t hh_a = size_t(hh / E_) * 2 * E_ + (hh % E_), hh_b = hh_a + E_;
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, reinterpret_cast<void*>(at[0][vc_a]),
                                             reinterpret_cast<const void*>(host_[hh_a]), gu, nullptr, 0, nullptr));
      ZE_CHECK(zeCommandListAppendMemoryCopy(list, reinterpret_cast<void*>(at[0][vc_b]),
                                             reinterpret_cast<const void*>(host_[hh_b]), dn, nullptr, 0, nullptr));
    }
  };
  auto commit_batch = [&](size_t off, size_t nb, uint32_t buf_idx) {
    const uint8_t* const st_base = swap_stage_[buf_idx]->as<uint8_t>();
    for (size_t b = 0; b < nb; ++b) {
      const uint32_t vc = swaps[off + b].vc, hh = swaps[off + b].hh;
      const uint32_t li = vc / E_;
      const size_t gu = gu_[li], dn = dn_[li];
      const size_t vc_a = size_t(li) * 2 * E_ + (vc % E_), vc_b = vc_a + E_;
      const size_t hh_a = size_t(hh / E_) * 2 * E_ + (hh % E_), hh_b = hh_a + E_;
      const uint64_t v_gu = at[0][vc_a], v_dn = at[0][vc_b];
      const uint64_t h_gu = host_[hh_a], h_dn = host_[hh_b];
      const uint8_t* const st = st_base + b * slot_bytes;
      std::memcpy(reinterpret_cast<void*>(h_gu), st, gu);
      std::memcpy(reinterpret_cast<void*>(h_dn), st + gu, dn);
      std::swap(slot_[vc], slot_[hh]);
      perm_[vc] = 0;
      eligible_[vc] = 1;
      perm_[hh] = 1;
      eligible_[hh] = 0;
      host_[vc_a] = h_gu;
      host_[vc_b] = h_dn;
      host_[hh_a] = v_gu;
      host_[hh_b] = v_dn;
      for (uint32_t L = 0; L < kLevels; ++L) {
        at[L][vc_a] = h_gu;
        at[L][vc_b] = h_dn;
        at[L][hh_a] = v_gu;
        at[L][hh_b] = v_dn;
      }
    }
  };
  uint32_t cur = 0;
  size_t cur_off = 0, cur_nb = std::min(kSwapBatch, nswap);
  submit_batch(cur_off, cur_nb, cur);
  ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
  while (cur_off + cur_nb < nswap) {
    const size_t next_off = cur_off + cur_nb;
    const size_t next_nb = std::min(kSwapBatch, nswap - next_off);
    const uint32_t next = cur ^ 1u;
    submit_batch(next_off, next_nb, next);
    commit_batch(cur_off, cur_nb, cur);
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    cur_off = next_off;
    cur_nb = next_nb;
    cur = next;
  }
  commit_batch(cur_off, cur_nb, cur);
}
void Q4LendState::reset_to_load() {
  if ((!dynamic_ && !promo_stride_) || orig_perm_.empty()) return;
  reclaim(true, kPfCMax);
  // Restore every in-place L2 VRAM <-> host-mirror swap back to load-time ownership.
  if (!gu_.empty() && !dn_.empty()) {
    std::vector<SwapPair> undo;
    for (uint32_t i = 0; i < layers_; ++i) {
      if (gu_[i] == 0 || dn_[i] == 0 || shared_mirror(i)) continue;
      std::vector<uint32_t> moved_in, moved_out;
      for (uint32_t e = 0; e < E_; ++e) {
        const uint32_t j = i * E_ + e;
        if (perm_[j] && !orig_perm_[j]) moved_in.push_back(j);
        else if (!perm_[j] && orig_perm_[j]) moved_out.push_back(j);
      }
      const size_t m = std::min(moved_in.size(), moved_out.size());
      for (size_t p = 0; p < m; ++p) undo.push_back({0.0f, moved_in[p], moved_out[p]});
    }
    if (!undo.empty()) execute_swaps(undo, undo.size());
    // Each remaining cycle lies within one tier. Exchange two slots through a
    // temporary slot on the other tier, returning the temporary to its owner.
    for (uint32_t i = 0; i < layers_; ++i) {
      if (gu_[i] == 0 || dn_[i] == 0 || shared_mirror(i)) continue;
      const uint32_t end = (i + 1) * E_;
      uint32_t v = end, h = end;
      for (uint32_t j = i * E_; j < end; ++j) {
        if (perm_[j]) v = j;
        else if (eligible_[j] && !pinned_[j]) h = j;
      }
      for (uint32_t j = i * E_; j < end; ++j) {
        while (slot_[j] != j) {
          const uint32_t k = slot_[j], tmp = perm_[j] ? h : v;
          contract_assert(tmp < end);
          auto exchange = [&](uint32_t a, uint32_t b) {
            if (!perm_[a]) std::swap(a, b);
            execute_swaps({{0.0f, a, b}}, 1);
          };
          exchange(j, tmp);
          exchange(k, j);
          exchange(tmp, k);
        }
      }
    }
  }
  // Restore original L1 scratch assignments, levels, heat, and decode feedback.
  for (size_t k = 0; k < copies.size(); k += 2) {
    const size_t a = copies[k].row, b = copies[k + 1].row;
    const size_t i = a / (2 * E_), e = a % E_;
    placed_[i * E_ + e] = 0;
    for (uint32_t L = kMaxLevel - copies[k].cls; L < kLevels; ++L) {
      at[L][a] = host_[a];
      at[L][b] = host_[b];
    }
  }
  copies = orig_copies_;
  for (size_t k = 0; k < copies.size(); k += 2) {
    const size_t a = copies[k].row, b = copies[k + 1].row;
    const size_t i = a / (2 * E_), e = a % E_;
    copies[k].src = reinterpret_cast<const void*>(host_[a]);
    copies[k + 1].src = reinterpret_cast<const void*>(host_[b]);
    placed_[i * E_ + e] = 1;
    for (uint32_t L = kMaxLevel - copies[k].cls; L < kLevels; ++L) {
      at[L][a] = reinterpret_cast<uint64_t>(copies[k].dst);
      at[L][b] = reinterpret_cast<uint64_t>(copies[k + 1].dst);
    }
  }
  dyn_score_ = orig_dyn_score_;
  {
    std::lock_guard<std::mutex> lk(dec_mu_);
    std::fill(dec_counts_.begin(), dec_counts_.end(), 0u);
    dec_rows_ = 0;
    dec_step_ = 0;
    std::fill(promo_miss_.begin(), promo_miss_.end(), 0u);
    std::fill(promo_req_miss_.begin(), promo_req_miss_.end(), 0.0f);
    std::fill(slot_of_expert_.begin(), slot_of_expert_.end(), -1);
    std::fill(slot_last_hit_.begin(), slot_last_hit_.end(), 0u);
    std::fill(slot_heat_.begin(), slot_heat_.end(), 0.0f);
    for (size_t k = 0; k < copies.size(); k += 2) {
      if (!slot_of_expert_.empty()) {
        const size_t i = copies[k].row / (2 * E_), e = copies[k].row % E_;
        slot_of_expert_[i * E_ + e] = int32_t(k / 2);
      }
    }
    promo_rows_ = 0;
    promo_step_ = 1;
    promo_churn_ = 0.0f;
    promo_pending_.store(false, std::memory_order_release);
  }
  replan = true;
  write_table();
}
bool Q4LendState::finish() {
  promo_pending_.store(false, std::memory_order_release);
  bool moved = ret_ && land(ret_->finish());
  while (filling_) {
    ZE_CHECK(zeCommandListHostSynchronize(list, UINT64_MAX));
    moved = lend() || moved;
  }
  if (!promo_inflight_.empty()) moved = finish_promotions(/*write=*/true) || moved;
  return moved;
}
const std::vector<uint64_t>& Q4LendState::rows() const { return cur_; }

std::vector<Q4LendState::Region> lend_regions(const Qwen4ExpPrefillScratch& s, const Q4PfRingState* ring) {
  std::vector<Q4LendState::Region> r;
  if (ring && ring->buffer > 0)
    for (const auto& b : ring->stage) r.push_back({b->ptr(), b->size(), true});
  r.push_back({s.w.ptr(), s.w.size(), true});
  for (const l0::Mem* m : {&s.xg, &s.h, &s.partials, &s.slab, &s.gdn, &s.o, &s.q16, &s.attn_out, &s.idx_f32, &s.xn,
                           &s.x, &s.down_f32, &s.y})
    r.push_back({m->ptr(), m->size()});
  return r;
}

std::vector<Q4LendState::Region> lend_tail_regions(const std::vector<Q4WalkBytes>& bufs,
                                                   std::vector<Q4LendState::Region> base) {
  const auto page = [](size_t b) { return (b + 4095) & ~size_t(4095); };
  std::vector<Q4LendState::Region> r;
  for (const Q4WalkBytes& w : bufs)
    if (w.m->size() > page(w.wide))
      r.push_back({static_cast<uint8_t*>(w.m->ptr()) + page(w.wide), w.m->size() - page(w.wide), false, false, true});
  for (const Q4WalkBytes& w : bufs) {
    const size_t to = std::min(w.m->size(), page(w.wide));
    if (to > page(w.narrow)) r.push_back({static_cast<uint8_t*>(w.m->ptr()) + page(w.narrow), to - page(w.narrow), false, true});
  }
  for (Q4LendState::Region g : base) {
    for (const Q4WalkBytes& w : bufs)
      if (w.m->ptr() == g.ptr) g.bytes = std::min(g.bytes, w.narrow);
    r.push_back(g);
  }
  return r;
}

std::vector<Q4LendState::Region> lend_short_tail_regions(const std::vector<std::pair<const l0::Mem*, size_t>>& short_bufs,
                                                         std::vector<Q4LendState::Region> regions) {
  const auto page = [](size_t b) { return (b + 4095) & ~size_t(4095); };
  std::vector<Q4LendState::Region> hi, st, lo;
  for (Q4LendState::Region g : regions) {
    if (g.far || g.tail || g.keep || g.short_tail) {
      hi.push_back(g);
      continue;
    }
    size_t cut = g.bytes;
    for (const auto& [m, sb] : short_bufs) {
      if (m->ptr() == g.ptr) {
        cut = std::min(g.bytes, page(sb));
        break;
      }
    }
    if (cut < g.bytes) {
      st.push_back({static_cast<uint8_t*>(g.ptr) + cut, g.bytes - cut, false, false, false, true});
      g.bytes = cut;
    }
    if (g.bytes > 0) lo.push_back(g);
  }
  hi.insert(hi.end(), st.begin(), st.end());
  hi.insert(hi.end(), lo.begin(), lo.end());
  return hi;
}

bool q4_project_wide(TapDrafter& d, prefill::Context& cx, prefill::KernelCache& kc, Qwen4ExpPrefillScratch& s,
                     const model::Qwen4ExpDesc& card, uint32_t max_len, uint32_t rows, const void* taps, uint32_t pos,
                     uint32_t n) {
  const PrefillSizes z = prefill_sizes(card, max_len, rows);
  return d.project_wide(cx, kc,
                        TapDrafter::WideScratch{s.partials.ptr(), z.partials, s.x.ptr(), z.x, s.slab.ptr(), z.slab,
                                                prefill::pad256(n)},
                        taps, pos, n);
}

void moe_counts_flush() {
  MoeCounts& mc = moe_counts();
  if (!mc.path || mc.used == 0) return;
  if (std::FILE* f = std::fopen(mc.path, "ab")) {
    std::fwrite(mc.buf, 4, mc.used, f);
    std::fclose(f);
  }
  mc.used = 0;
}

}  // namespace runtime::qwen4exp
