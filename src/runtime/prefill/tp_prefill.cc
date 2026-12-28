// `TpEngine::prefill` - tensor-parallel PREFILL across two B70s - and its accessors, compiled into
// b70_prefill_host for Engine::prefill's reason (engine_prefill.cc): a decode-only binary links b70_runtime and must
// not acquire the prefill library. TpEngine reaches this half through TpPrefill, an incomplete type to it.
//
// **The wavefront.** A TP card's prefill chunk is one card's chunk at
// the card's shapes, except that after each row-parallel linear (out_proj, o_proj, down: 127 a chunk that matter,
// the last layer's down only for the head's row) the two cards add their halves, each rounded to bf16 before it
// crosses (int8 rows and scales, both halves on either card, under B70_TP_I8_SUMS=1: tp_i8_sums.h). The crossings take
// about as long as a card's half of
// the chunk's compute, so they run BESIDE the compute, on the copy-only queue group (neither slows
// the other). The prompt's chunks therefore go in pairs (A, B), and each card appends
//
//   for unit u = 0 .. 2 x layers - 1 (layer u / 2's mixer, or its MLP - prefill::step_tp_unit):
//     for chunk h in (A, B):
//       compute  [u > 0: wait sent(peer, h, u - 1) and sent(self, h, u - 1)]
//                step_tp_unit(h, u): the fold of unit u - 1's halves, the norm, the unit's body -> own[h]
//                signal ready(self, h, u)
//       copy     wait ready(self, h, u); own[h] -> the peer's land[h][u & 1]; signal sent(self, h, u)
//
// so chunk A's crossing after unit u runs while the compute engine runs chunk B's unit u, and the reverse. Unit u of
// chunk B follows unit u of chunk A on the same in-order list - the GDN state, conv ring and KV of layer u / 2 are
// A's when B reads them, exactly as two consecutive chunks on one card. The last unit's half crosses only for the
// prompt's last chunk and only its last row (the head's). Two landing slots per chunk: the peer's send of unit u + 2
// into slot u & 1 waits (through its own fold of u + 1) for this card's send of u + 1, which this card issues after
// its fold of u has read the slot.
//
// Events: one pool of [card][chunk][unit][ready | sent], reset by the host between pairs (both cards' lists drained).
// Every host wait is bounded (TpOptions::timeout_ms); on a miss the host signals every event of the pair so the lists
// drain on whatever they hold, throws by name, and the engine stays failed until reset().
//
// Without a copy-only queue group the crossings go on the compute lists in order (correct, no overlap) - not on a
// B70 (every B70 shows ordinal 1, COPY-only, one queue).
//
// **the MTP head and the block hook.** With the head (whole on each card) every row's hidden is needed - the
// head's KV of a chunk is built over (h_{pos-1+r}, x[pos+r]) - so the last unit's halves cross for EVERY row of every
// chunk, and after the pair's units each card runs, per chunk in order, its tail on the compute list: the fold of the
// last unit's halves and the final norm of every row (prefill::step_tp_final) into the hidden rows (row 0 = h_{pos-1},
// copied from MtpBuffers::hh row 0), the head's KV (prefill::step_tp_mtp_kv, in passes the card's scratch holds), and
// the chunk's last hidden back into hh row 0 - Engine::prefill's per-chunk MTP steps. The prompt's head then reads the
// last row's normed hidden. With a block hook every pair ends on a multiple of the hook's stride (tp_prefill_chunks: a
// pair's rows rounded up to whole blocks), at the prompt's last block end below its end, at its grid point (a
// tail of 1: a follow-up turn that rewrites the prompt's last ids restarts there), or at the prompt's end - no 2048-row tail: its 1024-row pairs
// over the last 6,144 positions cost Qwen3.8-27B's served 4k prompt ~0.4 s; the hook runs after such a pair has drained on both cards (Control pos = the end, n_active 0)
// and after the prompt's head, as Engine::prefill's.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include <level_zero/ze_api.h>

#include "l0/error.h"
#include "l0/memory.h"
#include "l0/sync_event.h"
#include "model/qwen35.h"
#include "runtime/buffers.h"
#include "runtime/control.h"
#include "runtime/prefill_chunks.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/chunk_media.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/linear_l0.h"
#include "runtime/prefill/profile.h"
#include "kernels/prefill/pf_kernels.h"
#include "runtime/prefill/step.h"
#include "runtime/prefill/tp_i8_sums.h"
#include "runtime/qwen4exp/qwen4exp_media.h"
#include "runtime/tap_staging.h"
#include "runtime/tp_engine.h"
#include "runtime/tp_engine_card.h"
#include "runtime/tp_plan.h"

namespace runtime {
namespace {
constexpr uint32_t kPair = kTpPrefillChunks;   // chunks in flight
constexpr uint32_t kLandSlots = kTpPrefillLandSlots;   // landing slots per chunk (unit parity)
uint64_t ns(uint32_t ms) { return uint64_t(ms) * 1000000ull; }

}  // namespace

// One card's prefill half.
struct TpPfCard {
  // `kv8_len` the most positions one sequence prefills (PrefillScratch's: a pool's per-request cap; 0 max_len).
  TpPfCard(l0::Context& c, const model::ModelDesc& d, uint32_t max_len, uint32_t cap, uint32_t kv8_len)
      : ctx(c),
        cx(c),
        kc(c),
        s(c, max_len, d, cap, kv8_len),
        resid_b(c, l0::MemKind::Device, tp_pf_device_sizes(d, cap, false).resid_b, 4096),
        own(c, l0::MemKind::Device, tp_pf_device_sizes(d, cap, false).own, 4096),
        own_b(c, l0::MemKind::Device, tp_pf_device_sizes(d, cap, false).own_b, 4096),
        land(c, l0::MemKind::Device, tp_pf_device_sizes(d, cap, false).land, 4096),
        head_rows(c, l0::MemKind::Device, tp_pf_device_sizes(d, cap, false).head_rows),
        ctl(c, l0::MemKind::Host, size_t(kPair) * kMaxPassParts * sizeof(Control)),
        ids(c, l0::MemKind::Host, size_t(kPair) * cap * 4) {
    std::memset(ctl.ptr(), 0, ctl.size());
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
  ~TpPfCard() {
    if (bcs) {
      zeCommandListHostSynchronize(bcs, UINT64_MAX);
      zeCommandListDestroy(bcs);
    }
  }
  TpPfCard(const TpPfCard&) = delete("owns card memory and Level Zero objects; pass it by reference");
  TpPfCard& operator=(const TpPfCard&) = delete("owns card memory and Level Zero objects; pass it by reference");

  // the MTP head's prefill buffers (allocated by TpEngine::prepare_prefill with the head): the hidden rows
  // bf16 [cap + 1][hidden] (row 0 = h_{pos-1}), the head's bf16 slab [2 x hidden][1024] (fc's K: the card's own slab
  // is [intermediate 8704][1024]) and its Controls, one per (chunk, pass) of a pair (host USM: written while idle).
  void make_mtp(uint32_t cap) {
    hid = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, tp_pf_device_sizes(s.desc(), cap, true).hid);
    hslab = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, tp_pf_device_sizes(s.desc(), cap, true).hslab);
    hctl = std::make_unique<l0::Mem>(ctx, l0::MemKind::Host,
                                     size_t(kPair) * kMaxPassParts * kHeadPasses * sizeof(Control));
    std::memset(hctl->ptr(), 0, hctl->size());
  }
  static constexpr uint32_t kHeadPasses = 2;   // prefill::tp_mtp_kv_passes at most: chunk rows / (cap / 2)
  // chunk (pass) h's part j's head Controls (j 0: prefill()'s one chunk)
  Control* head_ctl(uint32_t h, uint32_t p, uint32_t j = 0) {
    return hctl->as<Control>() + (size_t(h) * kMaxPassParts + j) * kHeadPasses + p;
  }
  size_t hidden() const { return s.desc().hidden; }
  void* resid(uint32_t h) { return h == 0 ? s.resid.ptr() : resid_b.ptr(); }
  float* own_of(uint32_t h) { return own.as<float>() + size_t(h) * s.chunk_cap() * hidden(); }
  uint16_t* own_b_of(uint32_t h) { return own_b.as<uint16_t>() + size_t(h) * s.chunk_cap() * hidden(); }
  uint16_t* land_of(uint32_t h, uint32_t slot) {
    return land.as<uint16_t>() + (size_t(h) * kLandSlots + slot) * s.chunk_cap() * hidden();
  }
  Control* control(uint32_t h, uint32_t j = 0) { return ctl.as<Control>() + size_t(h) * kMaxPassParts + j; }
  uint32_t* ids_of(uint32_t h) { return ids.as<uint32_t>() + size_t(h) * s.chunk_cap(); }
  size_t device_bytes() const {
    return s.bytes() + s.lazy_bytes() + s.resident_bytes() + gs::buffer_bytes<l0::Mem, TpPfDeviceSizes>(*this) +
           (int8 ? int8->bytes() + int8->resident_bytes() : 0);
  }

  // The int8 sums: a half's int8 rows at the start of `at`, its scales behind the chunk cap's rows - this card's in
  // `own` (its fp32 rows are spent once rounded to own_b), the peer's in their landing slot.
  uint8_t* i8_rows(void* at, size_t row) const { return static_cast<uint8_t*>(at) + row * hidden(); }
  float* i8_scales(void* at, size_t row) const {
    return reinterpret_cast<float*>(static_cast<uint8_t*>(at) + size_t(s.chunk_cap()) * hidden()) +
           row * (hidden() / prefill::kTpI8Group);
  }
  // Chunk h's halves as they fold on card r, the peer's in `slot`
  prefill::TpHalves halves(uint32_t r, uint32_t h, uint32_t slot) {
    prefill::TpHalves f;
    void* const theirs = land_of(h, slot);
    f.p[r] = i8_sums ? i8_rows(own_of(h), 0) : reinterpret_cast<const uint8_t*>(own_b_of(h));
    f.p[1 - r] = static_cast<const uint8_t*>(theirs);
    if (i8_sums) {
      f.s[r] = i8_scales(own_of(h), 0);
      f.s[1 - r] = i8_scales(theirs, 0);
    }
    return f;
  }
  // Rows [row, row + n) of chunk h's half to the bf16 words, or the int8 rows, that cross and fold; `fp32`: the unit
  // left them in `own`
  void round_half(uint32_t h, size_t row, uint32_t n, bool fp32) {
    const size_t at = row * hidden();
    if (fp32) prefill::tp_pack(cx, kc, s, own_of(h) + at, own_b_of(h) + at, n);
    if (i8_sums) prefill::tp_pack_i8(cx, kc, s, own_b_of(h) + at, i8_rows(own_of(h), row), i8_scales(own_of(h), row), n);
  }
  // Those rows into `peer`'s slot, on the copy engine after `ready`, or in order on the compute list.
  // The rows sent on the copy engine are waited for by the word their list writes behind them
  // (l0::SyncEventPool::arrivals; `rank` this card's).
  void send(TpPfCard& peer, uint32_t h, uint32_t slot, size_t row, uint32_t n, const l0::SyncEventPool& ev, uint32_t rank,
            uint32_t ready_at, uint32_t sent_at) {
    ze_event_handle_t ready = ev.handle(ready_at), sent = ev.handle(sent_at);
    const bool words = bcs && ev.has_arrivals();
    struct Piece {
      void* dst;
      const void* src;
      size_t bytes;
    } piece[2];
    const uint32_t np = i8_sums ? 2 : 1;
    if (i8_sums) {
      void* const to = peer.land_of(h, slot);
      piece[0] = {i8_rows(to, row), i8_rows(own_of(h), row), n * hidden()};
      piece[1] = {i8_scales(to, row), i8_scales(own_of(h), row), n * (hidden() / prefill::kTpI8Group) * 4};
    } else {
      piece[0] = {peer.land_of(h, slot) + row * hidden(), own_b_of(h) + row * hidden(), n * hidden() * 2};
    }
    if (bcs) {
      cx.signal(ready);
      for (uint32_t i = 0; i < np; ++i)   // in order on the list: the last one's end is the crossing's
        ZE_CHECK(zeCommandListAppendMemoryCopy(bcs, piece[i].dst, piece[i].src, piece[i].bytes,
                                               i + 1 == np ? sent : nullptr, 1, &ready));
      if (words)   // both cards wait: the peer for the rows, this one before it writes over them
        for (const uint32_t at : {1 - rank, rank}) ev.arrive(bcs, at, sent_at);
      return;
    }
    for (uint32_t i = 0; i < np; ++i) cx.copy(piece[i].dst, piece[i].src, piece[i].bytes);
    cx.signal(sent);
  }
  void arrived(const l0::SyncEventPool& ev, uint32_t rank, uint32_t sent_at) {
    if (bcs && ev.has_arrivals()) cx.wait_arrival(ev, rank, sent_at);
    else cx.wait_event(ev.handle(sent_at));
  }
  bool drain(uint64_t timeout_ns) {
    if (!cx.wait_for(timeout_ns)) return false;
    return !bcs || zeCommandListHostSynchronize(bcs, timeout_ns) == ZE_RESULT_SUCCESS;
  }

  l0::Context& ctx;
  prefill::Context cx;
  prefill::KernelCache kc;
  PrefillScratch s;
  std::unique_ptr<prefill::Int8State> int8;
  bool i8_sums = false;   // the halves cross and fold as int8 rows (tp_i8_sums.h)
  l0::Mem resid_b;   // chunk B's residual rows (chunk A's are s.resid): bf16 [cap][hidden]
  l0::Mem own;       // fp32 [kPair][cap][hidden]: this card's half of the last row-parallel output, per chunk
  l0::Mem own_b;     // bf16 [kPair][cap][hidden]: own rounded (by the GEMM or tp_pack): crosses, and this card folds it
  l0::Mem land;      // bf16 [kPair][kLandSlots][cap][hidden]: the peer's halves, written only by the peer
  l0::Mem head_rows; // bf16 [kMaxPassRuns][hidden]: prefill_runs' ending runs' normed last rows (the MTP head)
  // Host USM: the host writes the pair's Controls and ids while nothing
  // runs, and the walk's attention reads pos / n_active per chunk.
  l0::Mem ctl;       // Control [kPair][kMaxPassParts]: each chunk's parts (prefill(): part 0)
  l0::Mem ids;       // u32 [kPair][cap]
  // with a vision tower (TpEngine::prepare_prefill), a request's images staged for each chunk of a pair like its ids
  // (written while nothing runs; the positions copied to the card at the chunk's start)
  [[=gs::Outside("a chunk's rotary positions and image rows: host memory, the positions' device copy in the reserve")]]
  std::array<std::unique_ptr<prefill::MediaStage>, kPair> media;
  ze_command_list_handle_t bcs = nullptr;   // the copy engine's list (null: crossings on the compute list)
  std::unique_ptr<l0::Mem> hid, hslab, hctl;   // the MTP head's (make_mtp)
  // with a drafter, the taps of the prompt's last window() positions, bf16 [window][taps][hidden] - row i
  // is the window's position df_from + i, copied from this card's residual (bitwise the other card's).
  std::unique_ptr<l0::Mem> df_taps;
};
static_assert(gs::buffers_problem<l0::Mem, TpPfCard, TpPfDeviceSizes, TpPfHostSizes>().empty(),
              gs::buffers_problem<l0::Mem, TpPfCard, TpPfDeviceSizes, TpPfHostSizes>());

struct TpPrefill {
  TpPrefill(l0::Context& d0, l0::Context& d1, const model::ModelDesc& d, uint32_t max_len, uint32_t cap,
            uint32_t kv8_len)
      : units(2 * d.layers),
        ev(d0, {&d0, &d1}, model::kTpSize * kPair * 2 * d.layers * 2) {
    ev.arrivals({&d0, &d1});
    c[0] = std::make_unique<TpPfCard>(d0, d, max_len, cap, kv8_len);
    c[1] = std::make_unique<TpPfCard>(d1, d, max_len, cap, kv8_len);
  }
  ~TpPrefill() {
    // Never destroy a list that waits on an event nobody will signal (prefill::Context's destructor waits without a
    // bound): release every event first if a pair may be in flight.
    if (in_flight) release();
    for (auto& k : c)
      if (k) k->drain(ns(30000));
  }
  uint32_t ready(uint32_t r, uint32_t h, uint32_t u) const { return ((r * kPair + h) * units + u) * 2; }
  uint32_t sent(uint32_t r, uint32_t h, uint32_t u) const { return ready(r, h, u) + 1; }
  void reset_events() {
    for (uint32_t i = 0; i < ev.size(); ++i) ev.host_reset(i);
    ev.next_round();
  }
  void release() {
    for (uint32_t i = 0; i < ev.size(); ++i) {
      try {
        ev.host_signal(i);
      } catch (...) {
      }
    }
    try {
      ev.release_arrivals(ns(30000));
    } catch (...) {   // a lost card: its lists do not wait any more
    }
  }
  bool overlaps() const { return c[0]->bcs && c[1]->bcs; }

  uint32_t units;
  l0::SyncEventPool ev;
  bool in_flight = false;
  // Declared last, destroyed first: the lists go before the events they name.
  std::array<std::unique_ptr<TpPfCard>, model::kTpSize> c;
};

namespace {
void destroy_tp_prefill(TpPrefill* p) { delete p; }

// One pair of the prompt: chunk h's absolute position and rows (rows 0: no chunk B).
struct PairPlan {
  uint32_t pos[kPair] = {0, 0};
  uint32_t rows[kPair] = {0, 0};
};
}  // namespace

// A prompt pass's lists that still run are released and waited for; false when a card does not come to rest.
static bool settle_prefill(TpPrefill* p, uint64_t timeout_ns) {
  if (!p->in_flight) return true;
  p->release();
  bool idle = true;
  for (auto& k : p->c) idle = k->drain(timeout_ns) && idle;
  if (idle) p->in_flight = false;
  return idle;
}

void TpEngine::set_prefill_backend(PrefillBackend backend) {
  if (pf_ && backend != pf_backend_)
    throw std::logic_error("runtime::TpEngine::set_prefill_backend: set the backend before prepare_prefill()");
  pf_backend_ = backend;
}

void TpEngine::set_prefill_chunk_cap(uint32_t cap) {
  check_prefill_chunk_cap(*cd(0).model.desc, cap);
  if (pf_ && pf_->c[0]->s.chunk_cap() != cap)
    throw std::logic_error("runtime::TpEngine::set_prefill_chunk_cap: the prefill scratch already holds " +
                           std::to_string(pf_->c[0]->s.chunk_cap()) + "-row chunks; set the cap (" +
                           std::to_string(cap) + ") before prepare_prefill()");
  pf_cap_ = cap;
}

size_t TpEngine::prefill_launches() const {
  return pf_ ? pf_->c[0]->cx.launches() + pf_->c[1]->cx.launches() : 0;
}

bool TpEngine::prefill_overlaps() const { return pf_ && pf_->overlaps(); }

void TpEngine::prepare_prefill() {
  if (pf_) return;
  if (prefill::attn_mode() != prefill::AttnMode::Flash)
    throw std::runtime_error("runtime::TpEngine::prefill: a TP card runs the flash attention only");
  const model::ModelDesc& d = *cd(0).model.desc;
  check_prefill_chunk_cap(d, pf_cap_);
  pf_settle_ = [](TpPrefill* p, uint64_t timeout_ns) { return settle_prefill(p, timeout_ns); };
  pf_ = std::unique_ptr<TpPrefill, void (*)(TpPrefill*)>(
      new TpPrefill(cd(0).ctx, cd(1).ctx, d, max_len_, pf_cap_, slots() > 1 ? seqs_[0].len : 0), &destroy_tp_prefill);
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    TpPfCard& k = *pf_->c[r];
    k.i8_sums = prefill::tp_i8_sums(false);
    k.cx.set_phase_waits(false);   // a wavefront: a phase wait would wait on the other card's unappended units
    if (cd(0).model.mrope)   // a vision tower: every chunk's rotary positions (the _MR writers' last argument)
      for (auto& m : k.media) m = std::make_unique<prefill::MediaStage>(k.ctx, pf_cap_, d.hidden);
    if (kv_ == KvCache::Int8) k.s.kv8_raw_buffer();   // widening scratch, at the card's 2 kv heads
    k.s.pf_split_buffer();   // the split flash's partials, at the card's 12 q heads
    if (pf_backend_ == PrefillBackend::L0Int8) {
      k.int8 = std::make_unique<prefill::Int8State>(k.ctx, prefill_int8_max_k(d), pf_cap_, true);
      for (const auto& [key, w] : cd(r).model.linears) {
        if (key.second == model::LinearId::LmHead || key.second == model::LinearId::AB) continue;
        // every linear, the mixer linears too (their per-card K - 5120, out_proj / o_proj 3072 - is whole
        // 1024 blocks, no padding)
        if (w.shape.N % kernels::kPfSlabWidth != 0)
          throw std::runtime_error("runtime::TpEngine::prepare_prefill: int8 N is not whole 1024-column slabs");
        k.int8->scales(k.cx, k.kc, w);
      }
    }
    k.s.slab_buffer();   // the l0 linears' slab: outside the first timed chunk
    prefill::make_route_slabs(k.cx, k.kc, k.s, cd(r).model, 0, d.layers);   // the a||b B slabs, likewise
    k.kc.silu_table(k.cx);   // the gate||up epilogues' SiLU table, likewise
    if (mtp_) k.make_mtp(pf_cap_);
    if (drafter_)   // the window's tap rows; several slots' runs in one call stage up to both passes' rows
      k.df_taps = std::make_unique<l0::Mem>(
          k.ctx, l0::MemKind::Device,
          tp_pf_device_sizes(d, pf_cap_, false, uint32_t(drafter_->card(r).tap_layers().size()),
                             tp_staging_rows(drafter_->card(r).window(), slots(), pf_cap_)).df_taps);
    // the linears' slabs held in the memory the plan leaves free, layer by layer while they fit (the planned context
    // unchanged): l0-int8 every linear's int8 slabs, l0 the mixer linears' bf16 slabs
    size_t left = pf_resident_budget_[r];
    for (const auto& [key, w] : cd(r).model.linears) {
      const model::LinearId id = key.second;
      if (id == model::LinearId::LmHead || id == model::LinearId::AB) continue;
      const bool i8 = pf_backend_ == PrefillBackend::L0Int8;
      if (!i8 && (id == model::LinearId::GateUp || id == model::LinearId::Down)) continue;
      const size_t b = i8 ? prefill::Int8State::resident_bytes(w.shape) : size_t(w.shape.K) * w.shape.N * 2;
      if (b > left) break;
      left -= b;
      if (i8)
        k.int8->make_resident(k.cx, k.kc, w);
      else
        prefill::make_resident_l0(k.cx, k.kc, k.s, w);
    }
    k.cx.wait();
    pf_resident_bytes_[r] = pf_resident_budget_[r] - left;
    pf_int8_bytes_[r] = k.int8 ? k.int8->bytes() + k.int8->resident_bytes() : 0;
    pf_bytes_[r] = k.device_bytes() - pf_int8_bytes_[r];
  }
}

namespace {
// A walk's own error (a kernel binary missing at its first use, a shape check, a refused append) leaves the units
// recorded before it in flight. Each of them waits only for rows whose send is recorded too, so they end by
// themselves: unless dismissed, this waits for both cards, releases the events only if a card does not come to rest,
// and tells the engine whether both are idle.
struct WalkGuard {
  TpPrefill& p;
  uint64_t timeout_ns;
  std::function<void(bool idle)> stopped;
  bool armed = true;
  bool wait() {   // the first card that runs out of time ends the wait
    for (auto& k : p.c) {
      try {
        if (!k->drain(timeout_ns)) return false;
      } catch (...) {
        return false;
      }
    }
    return true;
  }
  ~WalkGuard() {
    if (!armed) return;
    bool idle = wait();
    if (!idle) {
      p.release();
      idle = wait();
    }
    if (idle) p.in_flight = false;
    stopped(idle);
  }
};
}  // namespace

// staged rows [pos, pos + n) (staging row pos - from on) projected into each card's ring half: at prefill width on
// both cards at once (TpTapDrafter::project_wide, a chunk cap's rows a pass), else 8 rows a replay of both cards'
// projection lists.
void TpEngine::drafter_project_staged(uint32_t from, uint32_t pos, uint32_t n) {
  const size_t row = drafter_->card(0).tap_layers().size() * size_t(cd(0).model.desc->hidden) * 2;
  const uint32_t cap = pf_->c[0]->s.chunk_cap();
  const auto wide = [&](uint32_t r, uint32_t i) {
    TpPfCard& k = *pf_->c[r];
    return drafter_->project_wide(r, k.cx, k.kc, k.s, k.df_taps->as<uint8_t>() + size_t(pos + i - from) * row,
                                  pos + i, std::min(cap, n - i));
  };
  // an error leaves the ring half written: the call's requests lose their state, once both cards are idle
  WalkGuard guard{*pf_, ns(opt_.timeout_ms), [this](bool idle) {
                    lose_call();
                    if (!idle) broken_ = true;
                  }};
  pf_->in_flight = true;
  if (wide(0, 0)) {   // the binary is there for both halves
    wide(1, 0);
    for (uint32_t i = cap; i < n; i += cap) {
      wide(0, i);
      wide(1, i);
    }
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      if (!pf_->c[r]->drain(ns(opt_.timeout_ms)))
        fail("card " + std::to_string(r) + "'s drafter projection did not finish within " +
             std::to_string(opt_.timeout_ms) + " ms");
    pf_->in_flight = guard.armed = false;
    return;
  }
  pf_->in_flight = false;
  for (uint32_t i = 0; i < n; i += 8) {
    const uint32_t g = std::min<uint32_t>(8, n - i);
    std::array<l0::CmdList*, model::kTpSize> lists{};
    for (uint32_t r = 0; r < model::kTpSize; ++r) {
      TapSink& s = drafter_->card(r);
      cd(r).imm.copy(s.taps().ptr(), pf_->c[r]->df_taps->as<uint8_t>() + size_t(pos + i - from) * row, size_t(g) * row);
      lists[r] = &s.projection(pos + i, g);
    }
    run_lists(lists, false, "drafter projection");
  }
  guard.armed = false;
}

bool TpEngine::prefill_in_flight() const { return pf_ && pf_->in_flight; }

void TpEngine::prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
  need_state(cur_);
  draft_end();
  if (broken_) restart_crossings();   // another request's failed call
  if (ids.empty()) throw std::runtime_error("runtime::TpEngine::prefill: no ids");
  if (chunk == 0) chunk = pf_cap_;
  if (chunk > pf_cap_)
    throw std::runtime_error("runtime::TpEngine::prefill: chunk " + std::to_string(chunk) +
                             " exceeds the session's prefill chunk cap " + std::to_string(pf_cap_));
  if (chunk % 64 != 0)
    throw std::runtime_error("runtime::TpEngine::prefill: chunk " + std::to_string(chunk) +
                             " is not a multiple of 64 (a pair splits on the 64-grid)");
  for (uint32_t id : ids)
    if (id >= model::Qwen35::kVocab)
      throw std::runtime_error("runtime::TpEngine::prefill: id " + std::to_string(id) + " is outside the vocabulary (" +
                               std::to_string(model::Qwen35::kVocab) + " rows)");
  const uint32_t base = sc(0).ctl->pos;
  if (size_t(base) + ids.size() > size_t(max_len()))
    throw std::runtime_error("runtime::TpEngine::prefill: pos " + std::to_string(base) + " + " +
                             std::to_string(ids.size()) + " ids exceeds max_len " + std::to_string(max_len()) +
                             " - the KV cache and the RoPE table stop there. Start a new session with reset().");
  // the steps after the prompt rope their token at p + shift: its last tokens are text after the last image
  if (const uint32_t end = base + uint32_t(ids.size());
      media() && end >= media()->pos.size() && !qwen4exp::media_decodable(media(), end, end, cd(0).model.desc->hidden))
    throw std::runtime_error(
        "runtime::TpEngine::prefill: the prompt ends inside an image's tokens: end it with text (the chat template's "
        "assistant turn)");
  // a sequence slot's pages for the call's positions, taken before a chunk writes (Engine::prefill's rule)
  need_pages(cur_, kv_write_from(cur_), base + uint32_t(ids.size()), "prefill");
  prepare_prefill();
  // B70_PREFILL_PROFILE: every launch of this call timed on each card (no extra waits), reported at its end
  const bool profiled = prefill::profile_enabled();
  const auto t_call = std::chrono::steady_clock::now();
  if (profiled)
    for (auto& c : pf_->c) {
      c->cx.wait_for(ns(opt_.timeout_ms));
      (void)c->cx.take_launch_metrics();   // the setup's launches are not this call's
    }
  // A decode step left nothing running (step_once settles both fences), so the prefill lists start on its state.
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!settle(r)) fail("card " + std::to_string(r) + "'s last decode step is still running");

  TpPrefill& p = *pf_;
  const model::ModelDesc& d = *cd(0).model.desc;
  const uint32_t U = p.units;
  // with several slots the walk is the selected slot's: its state 0, conv ring and KV pages on each card (the head's
  // layer through the same pages).
  Seq& sq = seq();
  sq.kv_end = std::max(sq.kv_end, base + uint32_t(ids.size()));
  std::array<prefill::PrefillSlot, model::kTpSize> pslot{};
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    pslot[r].gdn_state = sc(r).state0;
    pslot[r].conv_ring = sc(r).ring;
    pslot[r].pages = sc(r).bind.pages;
    pslot[r].kv_base = sq.base;
    pslot[r].positions = slots_layout_.total();
  }
  // the prefill GDN path reads slot 0, so a live slot left by a commit goes there first (and a row step's pending
  // delta-net rows into it); with a hook every pair ends on the hook's stride or the prompt's end.
  flush_gdn(cur_);
  if (mtp_) {
    mtp_normalise_live();
    seq().verify_k = kNoVerify;
  }
  // with a drafter, slot 0 holds the state the prefill reads (a deferred projection lands first), and
  // each card taps the rows of this call's last window() positions into its staging (Engine::prefill's rule: positions
  // before keep the ring's own rows); after each pair both cards project the pair's staged rows into their ring halves
  // 8 rows a replay (drafter_project_staged), so a block hook's snapshot holds the ring up to the pair's end.
  std::vector<std::vector<uint32_t>> df_sites;
  uint32_t df_from = 0, df_projected = 0;
  if (drafter_) {
    flush_projection();
    mtp_normalise_live();
    seq().verify_k = kNoVerify;
    df_sites = tap_sites(d, drafter_->card(0).tap_layers());
    if (!df_sites.back().empty())
      throw std::runtime_error("runtime::TpEngine::prefill: the drafter taps the last layer's output, whose fold the "
                               "prefill runs for the last row only - not built (no published drafter does)");
    df_from = staged_taps(base, uint32_t(ids.size()), 0, 0, drafter_->card(0).window()).from;
    if (df_from != base)
      for (uint32_t r = 0; r < model::kTpSize; ++r) drafter_->card(r).reset(cd(r).imm);
    df_projected = df_from;
  }
  const bool hooked = static_cast<bool>(block_hook_);
  // the grid point only where its tail rounds as a cold run
  const bool grid = prefill::prefill_grid(pf_backend_);
  const std::vector<std::array<uint32_t, 2>> chunks =
      tp_prefill_chunks(base, ids.size(), chunk, hooked ? kBlock : 0, /*tail=*/1, grid);
  for (size_t j = 0; j < chunks.size(); j += kPair) {
    PairPlan pp;
    const uint32_t n_ch = uint32_t(std::min<size_t>(kPair, chunks.size() - j));
    for (uint32_t h = 0; h < n_ch; ++h) {
      pp.pos[h] = chunks[j + h][0];
      pp.rows[h] = chunks[j + h][1];
    }
    const bool last_pair = j + n_ch == chunks.size();
    const uint32_t last_h = n_ch - 1;
    // Both cards' lists are idle (the previous pair was waited for): the pair's events, Controls and ids.
    p.reset_events();
    std::array<std::array<prefill::ChunkMedia, kPair>, model::kTpSize> chunk_media;   // each card's staging of the pair
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      for (uint32_t h = 0; h < n_ch; ++h) {
        TpPfCard& k = *p.c[r];
        k.control(h)->pos = pp.pos[h];
        k.control(h)->n_active = pp.rows[h];
        std::memcpy(k.ids_of(h), ids.data() + (pp.pos[h] - base), size_t(pp.rows[h]) * 4);
        if (k.media[h]) {
          k.media[h]->begin();
          chunk_media[r][h] = k.media[h]->stage(media(), pp.pos[h], pp.rows[h]);
          k.media[h]->upload(k.cx);
        }
      }
    p.in_flight = true;
    // a walk that stops part way: this request's state is lost; the engine fails only if a card does not come to rest
    WalkGuard walk_guard{p, ns(opt_.timeout_ms), [this](bool idle) {
                           mark_lost(cur_);
                           if (!idle) broken_ = true;
                         }};
    for (uint32_t u = 0; u < U; ++u)
      for (uint32_t h = 0; h < n_ch; ++h)
        for (uint32_t r = 0; r < model::kTpSize; ++r) {
          if (!walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
            throw std::runtime_error("runtime::TpEngine::prefill: the walk stopped (throw_in_walk)");
          TpPfCard& k = *p.c[r];
          TpPfCard& peer = *p.c[1 - r];
          Card& card = cd(r);
          const uint32_t C = pp.rows[h];
          prefill::TpUnitIo io;
          io.ids = k.ids_of(h);
          io.resid = k.resid(h);
          io.own = k.own_of(h);
          io.own_b = k.own_b_of(h);
          const bool cross = !opt_.prefill_timing_no_crossing;
          if (u > 0) {
            // The previous unit's halves: this card's copy has read own[h], the peer's has filled land[h].
            if (cross) {
              k.arrived(p.ev, r, p.sent(1 - r, h, u - 1));
              k.arrived(p.ev, r, p.sent(r, h, u - 1));
            }
            io.halves = k.halves(r, h, (u - 1) & 1u);
          }
          if (walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
            throw std::runtime_error("runtime::TpEngine::prefill: the walk stopped (throw_in_walk)");
          prefill::step_tp_unit(k.cx, k.kc, k.s, card.model, max_len_, k.control(h), pp.pos[h], C, u,
                                card.persist.gdn_state, card.persist.conv_ring, card.persist.kv_k, card.persist.kv_v,
                                card.persist.kv_lay, io, pf_backend_, k.int8.get(), slots() > 1 ? &pslot[r] : nullptr,
                                k.media[h] ? &chunk_media[r][h] : nullptr);
          // a mixer unit's fold left layer u / 2 - 1's output in resid - its taps of the window's rows.
          if (drafter_ && u % 2 == 0 && pp.pos[h] + C > df_from) {
            const uint32_t r0 = df_from > pp.pos[h] ? df_from - pp.pos[h] : 0;
            const uint32_t nt = uint32_t(drafter_->card(r).tap_layers().size());
            const size_t trow = size_t(d.hidden) * 2;
            for (uint32_t t : df_sites.at(u / 2))
              k.cx.copy_2d(k.df_taps->as<uint8_t>() + (size_t(pp.pos[h] + r0 - df_from) * nt + t) * trow, nt * trow,
                           static_cast<const uint8_t*>(k.resid(h)) + size_t(r0) * trow, trow, trow, C - r0);
          }
          // the half rounded to the bf16 words that cross and fold (the timing seam rounds them too)
          if (u + 1 < U || mtp_) {   // with the head the last unit's every row crosses too
            k.round_half(h, 0, C, !prefill::tp_half_bf16(C));
            if (cross) k.send(peer, h, u & 1u, 0, C, p.ev, r, p.ready(r, h, u), p.sent(r, h, u));
          } else if (last_pair && h == last_h) {
            // The last unit: only the head's row crosses.
            k.round_half(h, C - 1, 1, !prefill::tp_half_bf16(C));
            if (cross) k.send(peer, h, u & 1u, C - 1, 1, p.ev, r, p.ready(r, h, u), p.sent(r, h, u));
          }
        }
    if (mtp_) {
      // each card's MTP tail of every chunk, in order (see the header).
      const size_t hrow = size_t(d.hidden) * 2;
      for (uint32_t h = 0; h < n_ch; ++h)
        for (uint32_t r = 0; r < model::kTpSize; ++r) {
          TpPfCard& k = *p.c[r];
          Card& card = cd(r);
          if (!opt_.prefill_timing_no_crossing) {
            k.arrived(p.ev, r, p.sent(1 - r, h, U - 1));
            k.arrived(p.ev, r, p.sent(r, h, U - 1));
          }
          const uint32_t C = pp.rows[h], pos = pp.pos[h];
          uint16_t* hid = k.hid->as<uint16_t>();
          k.cx.copy(hid, sc(r).hh, hrow);   // h_{pos-1} into row 0
          prefill::step_tp_final(k.cx, k.kc, k.s, card.model, k.halves(r, h, (U - 1) & 1u), k.resid(h), hid, C);
          void* hctl[TpPfCard::kHeadPasses] = {nullptr, nullptr};
          const uint32_t passes = prefill::tp_mtp_kv_passes(pos, C, k.s);
          if (passes > TpPfCard::kHeadPasses)
            fail("the MTP head's prefill needs " + std::to_string(passes) + " passes a chunk (built for " +
                 std::to_string(TpPfCard::kHeadPasses) + ")");
          for (uint32_t q = 0; q < passes; ++q) {
            Control* c = k.head_ctl(h, q);   // index positions, as Engine's head
            c->pos = (pos == 0 ? 0 : pos - 1) + q * prefill::tp_mtp_kv_pass(k.s);
            c->n_active = std::min(prefill::tp_mtp_kv_pass(k.s), prefill::mtp_kv_rows(pos, C) - q * prefill::tp_mtp_kv_pass(k.s));
            hctl[q] = c;
          }
          const MtpBuffers& m = *card.mtp;
          prefill::step_tp_mtp_kv(k.cx, k.kc, k.s, card.model, model::qwen38(), hctl, *k.hslab, k.ids_of(h), pos, C,
                                  hid, m.kv_lay.layer(m.kv_k.ptr(), m.kv_v.ptr(), 0), sc(r).bind.pages);
          k.cx.copy(sc(r).hh, hid + size_t(C) * d.hidden, hrow);   // h_{end-1}: the next chunk's row 0
        }
    }
    if (last_pair) {
      // The head: the last row's fold, the final norm, the card's vocabulary half, its argmax into the card's
      // Control (pos = the last position, n_active 1: tp_argmax_stage2 leaves pos = base + n). With the
      // MTP head the fold and the norm ran in the last chunk's tail - lm_head reads its last hidden row.
      const uint32_t C = pp.rows[last_h];
      const size_t at = size_t(C - 1) * d.hidden;
      const uint32_t rows = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
      for (uint32_t r = 0; r < model::kTpSize; ++r) {
        sc(r).ctl->pos = base + uint32_t(ids.size()) - 1;
        sc(r).ctl->n_active = 1;
      }
      for (uint32_t r = 0; r < model::kTpSize; ++r) {
        TpPfCard& k = *p.c[r];
        if (!opt_.prefill_timing_no_crossing) {
          k.arrived(p.ev, r, p.sent(1 - r, last_h, U - 1));
          k.arrived(p.ev, r, p.sent(r, last_h, U - 1));
        }
        const uint32_t first = r * rows;
        const uint32_t used = d.vocab_used > first ? std::min(rows, d.vocab_used - first) : 0;
        prefill::step_tp_head(k.cx, k.kc, k.s, cd(r).model, sc(r).ctl,
                              k.halves(r, last_h, (U - 1) & 1u).from(C - 1, d.hidden),
                              static_cast<uint8_t*>(k.resid(last_h)) + at * 2, used, first,
                              mtp_ ? k.hid->as<uint16_t>() + size_t(C) * d.hidden : nullptr);
        // The card's half into decode's logits too, where read_logits_into gathers it: a sampled request draws its
        // first id there.
        k.cx.copy(cd(r).buffers.logits.ptr(), k.s.logits.ptr(), size_t(rows) * sizeof(float));
      }
    }
    walk_guard.armed = false;   // recorded whole: the waits below settle a pair that does not end
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      if (!p.c[r]->drain(ns(opt_.timeout_ms))) {
        p.release();
        p.c[1 - r]->drain(ns(opt_.timeout_ms));
        p.c[r]->drain(ns(opt_.timeout_ms));
        fail("card " + std::to_string(r) + "'s prefill of the pair at position " + std::to_string(pp.pos[0]) +
             " did not finish within " + std::to_string(opt_.timeout_ms) + " ms");
      }
    p.in_flight = false;
    // a mid-prompt pair that ends on a block end or the prompt's grid point - the state is exactly at its end on both
    // cards.
    const uint32_t end = pp.pos[last_h] + pp.rows[last_h];
    if (drafter_ && end > df_projected) {   // the pair's staged rows into both ring halves
      drafter_project_staged(df_from, df_projected, end - df_projected);
      df_projected = end;
    }
    if (hooked && !last_pair && prefill_hook_point(end, base + ids.size(), kBlock, grid)) {
      for (uint32_t r = 0; r < model::kTpSize; ++r) {
        sc(r).ctl->pos = end;
        sc(r).ctl->n_active = 0;
      }
      block_hook_(end, end % kBlock == 0);
    }
  }
  if (profiled)
    prefill::profile_report_tp(p.c[0]->cx, p.c[1]->cx, ids.size(),
                               std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t_call).count());
  merge(*sc(0).ctl, *sc(1).ctl, sc(0).ctl->n_active);
  if (hooked) {
    const uint32_t end = base + uint32_t(ids.size());
    block_hook_(end, end % kBlock == 0);
  }
}

void TpEngine::prefill_runs(std::span<const PrefillRunIn> runs, uint32_t pass_cap) {
  auto bad = [](const std::string& what) { throw std::runtime_error("runtime::TpEngine::prefill_runs: " + what); };
  if (block_hook_) bad("a block hook is set (each run ends at its snapshot point; the caller stores after the call)");
  const uint32_t cap = pf_cap_;
  const size_t K = runs.size();
  std::vector<uint32_t> base(K);
  std::vector<CallRun> in;
  for (const PrefillRunIn& r : runs) {
    if (r.slot < slots()) select(r.slot);
    in.push_back({r.slot, sc(0).ctl->pos, r.n, r.snap});
  }
  if (const std::string why = call_error(in, call_rules(slots(), cap), max_len()); !why.empty()) bad(why);
  for (size_t k = 0; k < K; ++k) {   // every run checked before any takes pages, so a refused call holds none
    const PrefillRunIn& r = runs[k];
    need_state(r.slot);
    for (uint32_t i = 0; i < r.n; ++i)
      if (r.ids[i] >= model::Qwen35::kVocab) bad("id " + std::to_string(r.ids[i]) + " is outside the vocabulary");
    select(r.slot);
    base[k] = sc(0).ctl->pos;
    if (const uint32_t end = base[k] + r.n; media() && end >= media()->pos.size() &&
                                            !qwen4exp::media_decodable(media(), end, end, cd(0).model.desc->hidden))
      bad("slot " + std::to_string(r.slot) + "'s prompt ends inside an image's tokens");
    seq().snapped = seq().snap_view = false;
  }
  for (size_t k = 0; k < K; ++k) {   // each run's pages before the call writes
    select(runs[k].slot);
    need_pages(cur_, kv_write_from(cur_), base[k] + runs[k].n, "prefill");
  }
  prepare_prefill();
  draft_end();
  if (broken_) restart_crossings();   // another request's failed call
  std::vector<uint32_t> of;
  for (const PrefillRunIn& r : runs) of.push_back(r.slot);
  const CallOf call(call_slots_, std::move(of));   // the runs not yet at their end
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!settle(r)) fail("card " + std::to_string(r) + "'s last decode step is still running");
  TpPrefill& p = *pf_;
  const model::ModelDesc& d = *cd(0).model.desc;
  const uint32_t U = p.units;

  // The passes: one run cut into prefill()'s pair; several fill pass A in order (the run that does not fit splits
  // on the 64-grid, its rest at the head of the runs it leaves for pass B), then pass B.
  using Part = CallPart;
  std::array<std::vector<Part>, kPair> parts;
  if (K == 1) {
    const std::vector<std::array<uint32_t, 2>> ch = tp_prefill_chunks(base[0], runs[0].n, cap);
    for (uint32_t h = 0; h < ch.size(); ++h) parts[h].push_back({0, ch[h][0], ch[h][1], 0});
  } else if (!two_passes(in, cap, pass_cap, parts)) {
    bad("the runs do not fit two passes of " + std::to_string(cap) + " rows");
  }
  const uint32_t n_ch = parts[1].empty() ? 1 : 2;
  for (std::vector<Part>& ps : parts)   // a run's rows up to its snapshot point and those behind it
    for (size_t i = 0; i < ps.size(); ++i)
      if (const Part t = ps[i]; runs[t.k].snap > t.pos && runs[t.k].snap < t.pos + t.rows) {
        const uint32_t to = runs[t.k].snap - t.pos;
        ps[i].rows = to;
        ps.insert(ps.begin() + ptrdiff_t(++i), Part{t.k, t.pos + to, t.rows - to, t.row0 + to});
      }
  auto rows_of = [&](uint32_t h) { return parts[h].back().row0 + parts[h].back().rows; };
  // where each run's last part is: its pass and rows
  std::vector<std::pair<uint32_t, uint32_t>> last_at(K);   // (pass, part index)
  for (uint32_t h = 0; h < n_ch; ++h)
    for (uint32_t j = 0; j < parts[h].size(); ++j) last_at[parts[h][j].k] = {h, j};

  // Per run what prefill() does before its pairs, on its slot: its written bound, its live GDN slot into state 0, the
  // head's normalised state, the drafter's deferred projection.
  std::vector<std::array<prefill::PrefillSlot, model::kTpSize>> pslot(K);
  for (uint32_t k = 0; k < K; ++k) {
    select(runs[k].slot);
    Seq& sq = seq();
    sq.kv_end = std::max(sq.kv_end, base[k] + runs[k].n);
    for (uint32_t r = 0; r < model::kTpSize; ++r) {
      pslot[k][r].gdn_state = sc(r).state0;
      pslot[k][r].conv_ring = sc(r).ring;
      pslot[k][r].pages = sc(r).bind.pages;
      pslot[k][r].kv_base = sq.base;
      pslot[k][r].positions = slots_layout_.total();
    }
    flush_gdn(cur_);
    if (mtp_) {
      mtp_normalise_live();
      seq().verify_k = kNoVerify;
    }
    if (drafter_) {
      flush_projection();
      mtp_normalise_live();
      seq().verify_k = kNoVerify;
    }
  }
  // a run's snapshot point: behind the part that ends there each GDN layer's state and ring into the slot's image
  std::vector<uint8_t*> image(K, nullptr);
  std::vector<std::array<std::function<void(uint32_t)>, model::kTpSize>> state_at(K);
  for (uint32_t k = 0; k < K; ++k) {
    if (runs[k].snap == 0) continue;
    select(runs[k].slot);
    image[k] = snap_image();
    for (uint32_t r = 0; r < model::kTpSize; ++r)
      state_at[k][r] = [this, &cx = p.c[r]->cx, r, to = image[k], state = sc(r).state0, ring = sc(r).ring](uint32_t gdn) {
        for (const HostRows& x : layer_rows(r, gdn, state, ring)) {
          if (x.rows == 1) cx.copy(to + x.at, x.dev, x.width);
          else cx.copy_2d(to + x.at, x.host_pitch, x.dev, x.dev_pitch, x.width, x.rows);
        }
      };
  }
  // the drafter: each run's rows inside its window of its end (of its snapshot point, and on), staged run after run
  std::vector<std::vector<uint32_t>> df_sites;
  std::vector<uint32_t> df_from(K, 0), stage0(K, 0);
  if (drafter_) {
    df_sites = tap_sites(d, drafter_->card(0).tap_layers());
    if (!df_sites.back().empty()) bad("the drafter taps the last layer's output - not built");
    uint32_t at = 0;
    for (uint32_t k = 0; k < K; ++k) {
      const StagedTaps t = staged_taps(base[k], runs[k].n, runs[k].snap, runs[k].reach, drafter_->card(0).window());
      df_from[k] = t.from;
      if (t.from != base[k]) {
        select(runs[k].slot);
        for (uint32_t r = 0; r < model::kTpSize; ++r) drafter_->card(r).reset(cd(r).imm);
      }
      stage0[k] = at;
      at += t.rows;
    }
  }

  // Both cards' lists are idle: the call's events, each part's Control and ids.
  p.reset_events();
  std::array<std::array<std::vector<prefill::PassRun>, kPair>, model::kTpSize> pass;
  // each part's images (its slot's), staged back to back per card and pass
  std::array<std::array<std::vector<prefill::ChunkMedia>, kPair>, model::kTpSize> pmedia;
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    for (uint32_t h = 0; h < n_ch; ++h) {
      TpPfCard& k = *p.c[r];
      pmedia[r][h].resize(parts[h].size());
      if (k.media[h]) k.media[h]->begin();
      for (uint32_t j = 0; j < parts[h].size(); ++j) {
        const Part& t = parts[h][j];
        Control* c = k.control(h, j);
        c->pos = t.pos;
        c->n_active = t.rows;
        std::memcpy(k.ids_of(h) + t.row0, runs[t.k].ids + (t.pos - base[t.k]), size_t(t.rows) * 4);
        if (k.media[h])
          pmedia[r][h][j] = k.media[h]->stage(seqs_[runs[t.k].slot].media.get(), t.pos, t.rows, t.row0);
        pass[r][h].push_back(prefill::PassRun{t.row0, t.rows, t.pos, c, slots() > 1 ? &pslot[t.k][r] : nullptr,
                                              nullptr, k.media[h] ? &pmedia[r][h][j] : nullptr,
                                              t.pos + t.rows == runs[t.k].snap ? &state_at[t.k][r] : nullptr});
      }
      if (k.media[h]) k.media[h]->upload(k.cx);
    }
  // the last unit's halves cross for every row with the MTP head, else for each ending run's head row: one run's head
  // row alone (prefill()'s), several runs' whole pass
  bool ends[kPair] = {false, false};
  for (uint32_t k = 0; k < K; ++k)
    if (runs[k].last) ends[last_at[k].first] = true;
  p.in_flight = true;
  // a walk that stops part way: its runs' requests lose their state; the engine fails only if a card does not come to
  // rest
  WalkGuard walk_guard{p, ns(opt_.timeout_ms), [&](bool idle) {
                         for (const PrefillRunIn& r : runs) mark_lost(r.slot);
                         if (!idle) broken_ = true;
                       }};
  for (uint32_t u = 0; u < U; ++u)
    for (uint32_t h = 0; h < n_ch; ++h)
      for (uint32_t r = 0; r < model::kTpSize; ++r) {
        if (!walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
          throw std::runtime_error("runtime::TpEngine::prefill_runs: the walk stopped (throw_in_walk)");
        TpPfCard& k = *p.c[r];
        TpPfCard& peer = *p.c[1 - r];
        Card& card = cd(r);
        const uint32_t C = rows_of(h);
        prefill::TpUnitIo io;
        io.ids = k.ids_of(h);
        io.resid = k.resid(h);
        io.own = k.own_of(h);
        io.own_b = k.own_b_of(h);
        const bool cross = !opt_.prefill_timing_no_crossing;
        if (u > 0) {
          if (cross) {
            k.arrived(p.ev, r, p.sent(1 - r, h, u - 1));
            k.arrived(p.ev, r, p.sent(r, h, u - 1));
          }
          io.halves = k.halves(r, h, (u - 1) & 1u);
        }
        if (walk_throw_in_part_ && walk_throw_ > 0 && --walk_throw_ == 0)
          throw std::runtime_error("runtime::TpEngine::prefill_runs: the walk stopped (throw_in_walk)");
        prefill::step_tp_unit(k.cx, k.kc, k.s, card.model, max_len_, pass[r][h], u, card.persist.gdn_state,
                              card.persist.conv_ring, card.persist.kv_k, card.persist.kv_v, card.persist.kv_lay, io,
                              pf_backend_, k.int8.get());
        // a mixer unit's fold left layer u / 2 - 1's output in resid - each part's taps of its run's window rows.
        if (drafter_ && u % 2 == 0)
          for (const Part& t : parts[h]) {
            if (t.pos + t.rows <= df_from[t.k]) continue;
            const uint32_t r0 = df_from[t.k] > t.pos ? df_from[t.k] - t.pos : 0;
            const uint32_t nt = uint32_t(drafter_->card(r).tap_layers().size());
            const size_t trow = size_t(d.hidden) * 2;
            const size_t srow = size_t(stage0[t.k]) + (t.pos + r0 - df_from[t.k]);
            for (uint32_t tap : df_sites.at(u / 2))
              k.cx.copy_2d(k.df_taps->as<uint8_t>() + (srow * nt + tap) * trow, nt * trow,
                           static_cast<const uint8_t*>(k.resid(h)) + size_t(t.row0 + r0) * trow, trow, trow,
                           t.rows - r0);
          }
        if (u + 1 < U || mtp_ || (K > 1 && ends[h])) {
          k.round_half(h, 0, C, !prefill::tp_half_bf16(C));
          if (cross) k.send(peer, h, u & 1u, 0, C, p.ev, r, p.ready(r, h, u), p.sent(r, h, u));
        } else if (ends[h]) {   // one run: only its head row crosses (prefill()'s)
          k.round_half(h, C - 1, 1, !prefill::tp_half_bf16(C));
          if (cross) k.send(peer, h, u & 1u, C - 1, 1, p.ev, r, p.ready(r, h, u), p.sent(r, h, u));
        }
      }
  if (mtp_) {
    // each card's MTP tail, pass after pass: every part's fold and final norm into its own hidden rows (row 0 its
    // h_{pos-1}), then each part's head KV on its slot and its last hidden back into the slot's hh row 0; an ending
    // run's normed last row kept in head_rows.
    const size_t hrow = size_t(d.hidden) * 2;
    for (uint32_t h = 0; h < n_ch; ++h)
      for (uint32_t r = 0; r < model::kTpSize; ++r) {
        TpPfCard& k = *p.c[r];
        Card& card = cd(r);
        if (!opt_.prefill_timing_no_crossing) {
          k.arrived(p.ev, r, p.sent(1 - r, h, U - 1));
          k.arrived(p.ev, r, p.sent(r, h, U - 1));
        }
        auto hid_of = [&](uint32_t j) { return k.hid->as<uint16_t>() + (size_t(parts[h][j].row0) + j) * d.hidden; };
        for (uint32_t j = 0; j < parts[h].size(); ++j) {
          const Part& t = parts[h][j];
          const size_t at = size_t(t.row0) * d.hidden;
          // h_{pos-1} into the part's row 0: the slot's, or the last row of the part before it in the pass
          k.cx.copy(hid_of(j), j != 0 && parts[h][j - 1].k == t.k
                                   ? static_cast<const void*>(hid_of(j - 1) + size_t(parts[h][j - 1].rows) * d.hidden)
                                   : seqs_[runs[t.k].slot].card[r].hh, hrow);
          prefill::step_tp_final(k.cx, k.kc, k.s, card.model, k.halves(r, h, (U - 1) & 1u).from(t.row0, d.hidden),
                                 static_cast<uint8_t*>(k.resid(h)) + at * 2, hid_of(j), t.rows);
        }
        for (uint32_t j = 0; j < parts[h].size(); ++j) {
          const Part& t = parts[h][j];
          SlotCard& slot = seqs_[runs[t.k].slot].card[r];
          void* hctl[TpPfCard::kHeadPasses] = {nullptr, nullptr};
          const uint32_t passes = prefill::tp_mtp_kv_passes(t.pos, t.rows, k.s);
          if (passes > TpPfCard::kHeadPasses)
            fail("the MTP head's prefill needs " + std::to_string(passes) + " passes a chunk (built for " +
                 std::to_string(TpPfCard::kHeadPasses) + ")");
          for (uint32_t q = 0; q < passes; ++q) {
            Control* c = k.head_ctl(h, q, j);
            c->pos = (t.pos == 0 ? 0 : t.pos - 1) + q * prefill::tp_mtp_kv_pass(k.s);
            c->n_active = std::min(prefill::tp_mtp_kv_pass(k.s),
                                   prefill::mtp_kv_rows(t.pos, t.rows) - q * prefill::tp_mtp_kv_pass(k.s));
            hctl[q] = c;
          }
          const MtpBuffers& m = *card.mtp;
          prefill::step_tp_mtp_kv(k.cx, k.kc, k.s, card.model, model::qwen38(), hctl, *k.hslab, k.ids_of(h) + t.row0,
                                  t.pos, t.rows, hid_of(j), m.kv_lay.layer(m.kv_k.ptr(), m.kv_v.ptr(), 0),
                                  slot.bind.pages);
          k.cx.copy(slot.hh, hid_of(j) + size_t(t.rows) * d.hidden, hrow);   // h_{end-1}: the next chunk's row 0
          if (r == 0 && t.pos + t.rows == runs[t.k].snap)
            k.cx.copy(image[t.k] + state_bytes() - hrow, hid_of(j) + size_t(t.rows) * d.hidden, hrow);
          if (runs[t.k].last && last_at[t.k] == std::pair<uint32_t, uint32_t>{h, j})
            k.cx.copy(k.head_rows.as<uint8_t>() + t.k * hrow, hid_of(j) + size_t(t.rows) * d.hidden, hrow);
        }
      }
  }
  walk_guard.armed = false;   // recorded whole: the waits below settle a pass that does not end
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!p.c[r]->drain(ns(opt_.timeout_ms))) {
      p.release();
      p.c[1 - r]->drain(ns(opt_.timeout_ms));
      p.c[r]->drain(ns(opt_.timeout_ms));
      fail("card " + std::to_string(r) + "'s prefill of a pass did not finish within " +
           std::to_string(opt_.timeout_ms) + " ms");
    }
  p.in_flight = false;
  if (pass_heads_.size() != slots()) pass_heads_.assign(slots(), PassHead{});
  for (uint32_t k = 0; k < K; ++k) {
    select(runs[k].slot);
    const uint32_t end = base[k] + runs[k].n;
    uint32_t at = df_from[k];
    if (drafter_ && image[k]) {   // up to the snapshot point, the ring into its image, then the rest
      if (runs[k].snap > at) drafter_project_staged(df_from[k] - stage0[k], at, runs[k].snap - at);
      at = std::max(at, runs[k].snap);
      const std::array<l0::CmdList*, model::kTpSize> lists{&snap_copy(0), &snap_copy(1)};
      drafter_->save_ring(lists, image[k] + state_bytes() - drafter_->ring_bytes());
      for (l0::CmdList* l : lists) l->host_synchronize();
    }
    if (drafter_ && end > at)   // the run's staged rows into both ring halves
      drafter_project_staged(df_from[k] - stage0[k], at, end - at);
    seq().snapped = image[k] != nullptr;
    const auto [h, j] = last_at[k];
    if (runs[k].last) {
      pass_heads_[runs[k].slot] = PassHead{true, end, h, parts[h][j].row0 + parts[h][j].rows - 1, k};
    } else {   // where prefill()'s head leaves the slot
      for (uint32_t r = 0; r < model::kTpSize; ++r) {
        sc(r).ctl->pos = end;
        sc(r).ctl->n_active = 1;
      }
      pass_heads_[runs[k].slot] = PassHead{};
    }
    call_slots_.erase(call_slots_.begin());   // this run is at its end
  }
}

void TpEngine::prefill_head(uint32_t slot) {
  need_state(slot);
  PassHead h = pass_heads_.at(slot);
  if (!h.on)
    throw std::logic_error("runtime::TpEngine::prefill_head: slot " + std::to_string(slot) +
                           " has no ending run from the last prefill_runs");
  pass_heads_[slot] = PassHead{};
  select(slot);
  TpPrefill& p = *pf_;
  const model::ModelDesc& d = *cd(0).model.desc;
  const uint32_t U = p.units;
  const size_t at = size_t(h.row) * d.hidden;
  const uint32_t rows = cd(0).model.linears.at({loader::kTopLevel, model::LinearId::LmHead}).shape.N;
  // prefill()'s head: pos = the last position, n_active 1 (tp_argmax_stage2 leaves pos = the end); its fold and norm
  // from the pass's halves at the run's last row, or with the MTP head its normed row.
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    sc(r).ctl->pos = h.end - 1;
    sc(r).ctl->n_active = 1;
  }
  WalkGuard guard{p, ns(opt_.timeout_ms), [this](bool idle) {   // an error on the way: this request's state is lost
                    lose_call();
                    if (!idle) broken_ = true;
                  }};
  p.in_flight = true;
  for (uint32_t r = 0; r < model::kTpSize; ++r) {
    TpPfCard& k = *p.c[r];
    const uint32_t first = r * rows;
    const uint32_t used = d.vocab_used > first ? std::min(rows, d.vocab_used - first) : 0;
    prefill::step_tp_head(k.cx, k.kc, k.s, cd(r).model, sc(r).ctl,
                          k.halves(r, h.pass, (U - 1) & 1u).from(h.row, d.hidden),
                          static_cast<uint8_t*>(k.resid(h.pass)) + at * 2, used, first,
                          mtp_ ? k.head_rows.as<uint16_t>() + size_t(h.k) * d.hidden : nullptr);
    k.cx.copy(cd(r).buffers.logits.ptr(), k.s.logits.ptr(), size_t(rows) * sizeof(float));
  }
  for (uint32_t r = 0; r < model::kTpSize; ++r)
    if (!p.c[r]->drain(ns(opt_.timeout_ms))) fail("card " + std::to_string(r) + "'s prompt head did not finish");
  p.in_flight = guard.armed = false;
  merge(*sc(0).ctl, *sc(1).ctl, sc(0).ctl->n_active);
}

}  // namespace runtime
