// Qwen4ExpEngine::prefill and its accessors - the only Qwen4ExpEngine members not compiled into b70_qwen4exp_runtime
// (qwen4exp_engine.h says why: KolibriEngine's arrangement, kolibri_prefill_engine.cc).
//
// Each chunk is the device's walk (qwen4exp_prefill.cc) on its immediate list, then a wait; two consecutive chunks that
// fit the walk's rows together (a block hook's cut below a chunk's width) are one pass of two runs. The last chunk's
// head runs after them.
//
// **Block hooks.** Every per-chunk input the host writes is doubled and chunk j's sits at slot j % kPfDepth: the ids
// (s.ids), the chunk Control (the walk's kernels read pos / n_active there, never the device's own block), the head's
// chunk Control and the injected rows. A unit's (a chunk's or a pass's) hooks run while the device is inside the next
// unit: the walk copies its state at a snapshot point into a host shadow (shadow_copies, on its list), save_state reads
// the whole state there (pf_shadow_), and the KV rows save_kv reads are final (the next unit writes later positions;
// its copies go on the read ahead's copy-engine list). A hook that throws drains the lists and marks the engine broken
// (reset() first): the device is past its point. The walk runs the same launches in the same order as without hooks,
// so the result is the sequential form's, bitwise.
#include <algorithm>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <functional>
#include <memory>
#include <print>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/qwen4exp_kernels.h"
#include "l0/error.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gemm_l0.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill_chunks.h"
#include "runtime/qwen4exp/qwen4exp_engine.h"
#include "runtime/qwen4exp/qwen4exp_prefill.h"
#include "runtime/qwen4exp/qwen4exp_host_prefill.h"
#include "runtime/qwen4exp/qwen4exp_sizes.h"

namespace runtime::qwen4exp {

struct Qwen4ExpPrefillState {
  struct Dev {
    [[=gs::Outside("short prompt CPU expert transfers in host USM")]] std::unique_ptr<HostPrefill> host;
    prefill::Context cx;
    prefill::KernelCache kc;
    Qwen4ExpPrefillScratch s;
    std::unique_ptr<prefill::Int8State> i8;   // desc.pf_int8: the int8 walk's state (s.i8)
    std::unique_ptr<l0::Mem> inj[kPfDepth];   // host USM [qsa layers][rows][kListRow] a slot: the injected rows (lazy)
    std::unique_ptr<l0::Mem> mtp_R;   // with the MTP head: the head pass's R rows
    l0::Mem ctl;                      // host [kPfDepth] Control: the chunks' Controls
    std::unique_ptr<l0::Mem> hctl;    // with the MTP head: host [kPfDepth] Control, the head's
    std::unique_ptr<Q4PfRingState> ring;   // the host-memory experts read ahead (null: no expert table)
    std::unique_ptr<Q4LendState> lend;     // the scratch lent to the tier between prefills (with the ring)
    Dev(l0::Context& c, const model::Qwen4ExpDesc& d, uint32_t max_len, uint32_t rows, prefill::Context::Groups groups)
        : cx(c, groups), kc(c), s(c, d, max_len, rows), ctl(c, l0::MemKind::Host, kPfDepth * sizeof(Control)) {}
    // with a vision tower (Qwen4ExpDesc::mrope), a request's images (qwen4exp_media.h), a chunk slot each outside the
    // device plan: the chunk's rotary positions (u32 [rows + 4 * (seqs + 1)][3]: a pass's runs back to back) written in
    // host memory and copied once a chunk to the device copy the walk's preps read (12 B a row: in the plan's reserve),
    // the rows it takes (bf16 [rows][hidden], lazy: only a request with rows) and what the walk reads
    [[=gs::Outside("host memory: a chunk's rotary positions")]] std::unique_ptr<l0::Mem> pos3[kPfDepth];
    [[=gs::Outside("a chunk's rotary positions' device copy: 12 B a row, in the plan's reserve")]]
    std::unique_ptr<l0::Mem> pos3_dev[kPfDepth];
    [[=gs::Outside("host memory: a chunk's staged image rows")]] std::unique_ptr<l0::Mem> rows_stage[kPfDepth];
    Q4PfMedia media[kPfDepth];
    MediaRuns media_runs[kPfDepth];
    const Q4PfMedia* media_at(uint32_t k) const { return pos3[k] ? &media[k] : nullptr; }
    Control* ctl_at(uint32_t k) { return ctl.as<Control>() + k; }
    uint32_t* ids_at(uint32_t k) { return s.ids.as<uint32_t>() + size_t(k) * s.rows; }
  };
  static_assert(gs::buffers_problem<l0::Mem, Dev, PfDevDeviceSizes, PfDevHostSizes>().empty(),
                gs::buffers_problem<l0::Mem, Dev, PfDevDeviceSizes, PfDevHostSizes>());
  std::unique_ptr<Dev> dev;
  // with a block hook (host, lazy): the state at a snapshot point, save_state's image; a unit (a chunk or a pass of
  // two) has up to two points and its hooks run beside the next one's, which writes the other two
  std::unique_ptr<l0::Mem> shadow[4];
  uint32_t last = 0;                              // the last chunk's slot (read_prefill_selection's injected rows)
  // prefill_runs' Controls (host, lazy): the pass's, then a part's and its head's a part
  [[=gs::Outside("host memory: the passes' Controls")]] std::unique_ptr<l0::Mem> pass_ctl;
  uint32_t walk = 0;                              // the last prefill's walk rows (the accessors' pitch)
  uint64_t timeout_ns = 0;
  ~Qwen4ExpPrefillState() {   // never free a scratch under a running list
    if (!dev) return;
    try {
      dev->cx.wait_for(timeout_ns);
    } catch (...) {
    }
  }
  std::atomic<bool> pending{false};
  bool settle() {
    pending = true;
    const bool done = dev->cx.wait_for(timeout_ns);
    const bool copied = !dev->ring || zeCommandListHostSynchronize(dev->ring->list, timeout_ns) == ZE_RESULT_SUCCESS;
    pending = !done || !copied;
    return done && copied;
  }
};
// the state's own allocation - the state at a snapshot point, host memory (outside the plan), written at the block
// end before save_state reads it.
struct PfStateSizes {
  [[=gs::scratch]] size_t shadow = 0;
};
static_assert(gs::buffers_problem<l0::Mem, Qwen4ExpPrefillState, PfStateSizes>().empty(),
              gs::buffers_problem<l0::Mem, Qwen4ExpPrefillState, PfStateSizes>());

namespace {
void destroy_prefill(Qwen4ExpPrefillState* p) { delete p; }
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::prefill: " + what);
}
}  // namespace

bool Qwen4ExpEngine::layer_sliced() const { return layer_slice_ > 0 && layer_slice_ < model_.desc.layers; }

void Qwen4ExpEngine::prepare_prefill() {
  if (pf_) return;
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t rows = model_.pf_rows;   // the planner's chunk rows (kPfC or kPfCWide; a --prefill-chunk past it its own)
  // A missing binary is named here, before anything is allocated or appended (the decode capture's rule); the head's
  // binaries are decode's, which the capture already checked. A wider scratch also walks the narrower widths
  // (prefill_chunk).
  for (const uint32_t w : {kPfC, std::min(rows, kPfCWide), rows})
    for (const std::string& v :
         kernels::qwen4exp::kv8_variants(
             kernels::qwen4exp::prefill_variants(d, model_.ple.scale == loader::Q4PleScale::Bf16, w), d.kv8))
      require(std::ifstream(kernels::path(v)).good(),
              v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON");
  if (d.pf_int8)   // the int8 walk
    for (const std::string& v : kernels::qwen4exp::pf_int8_variants(d, kernels::qwen4exp::shapes(d)))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
  if (q().mtp)   // the head's pass per chunk, at each walk width
    for (const uint32_t w : {kPfC, std::min(rows, kPfCWide), rows})
      for (const std::string& v : kernels::qwen4exp::kv8_variants(
               kernels::qwen4exp::mtp_prefill_variants(w, kernels::qwen4exp::shapes(d)), d.kv8))
        require(std::ifstream(kernels::path(v)).good(),
                v + " is not compiled (" + kernels::path(v) + "): build with B70_Q4EXP=ON and B70_MTP=ON");
  if (pooled(d))   // several requests: the walk's KV binaries are the paged twins
    for (const std::string& v : kernels::qwen4exp::pool_variants(d.kv8, false, q().mtp != nullptr, false, kernels::qwen4exp::shapes(d)))
      require(std::ifstream(kernels::path(v)).good(), v + " is not compiled (" + kernels::path(v) + ")");
  auto* ps = new Qwen4ExpPrefillState();
  pf_ = std::unique_ptr<Qwen4ExpPrefillState, void (*)(Qwen4ExpPrefillState*)>(ps, &destroy_prefill);
  ps->timeout_ns = uint64_t(opt_.prefill_timeout_ms) * 1000000ull;
  ps->walk = rows;
  ps->dev = std::make_unique<Qwen4ExpPrefillState::Dev>(stage_ctx(), d, max_len_, rows, pf_groups(d));
  Qwen4ExpPrefillState::Dev& D = *ps->dev;
  if (kernels::qwen4exp::shapes(d).mrope)   // every chunk's rotary positions, the index for a text request
    for (uint32_t k = 0; k < kPfDepth; ++k) {   // a pass: each run starts up to 3 tokens early
      const size_t bytes = size_t(rows + 4 * (seqs() + 1)) * 3 * 4;
      D.pos3[k] = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, bytes);
      D.pos3_dev[k] = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Device, bytes);
    }
  if (q().mtp) {
    D.mtp_R = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Device, pf_dev_sizes(d, rows, true).mtp_R);
    D.hctl = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, kPfDepth * sizeof(Control));
  }
  prepare_hc_slabs(stage_ctx(), D.cx, D.kc, d, model_.parts[0], model_.hc_slab_bytes[0]);
  D.kc.silu_table(D.cx);   // the expert gate||up's SiLU table, written once outside any chunk
  if (d.pf_int8) {
    D.i8 = prepare_pf_int8(stage_ctx(), D.cx, D.kc, model_.parts[0], d, rows);
    D.s.i8 = D.i8.get();
  }
  prepare_mixer_slabs(stage_ctx(), D.cx, D.kc, model_.parts[0], model_.mixer_slab_bytes[0], D.i8.get());
  D.ring = make_pf_ring(stage_ctx(), model_.parts[0], d);
  if (D.ring) {
    // a scratch wider than kPfC rows: first the far tails - each buffer past what a kPfCWide-row walk writes (a
    // scratch wider than that) - then the tails, each buffer past what a kPfC-row walk writes up
    // to the far tail (the prompt-only rows' too: the residual rows, the indexer's queries, a||b's sums; not the
    // selection rows or the scores, which the accessors read after the call) - then the rest as at kPfC
    // (lend_tail_regions)
    const auto walk_bytes = [&](uint32_t w) -> std::vector<std::pair<const l0::Mem*, size_t>> {
      const PrefillSizes n = prefill_sizes(d, max_len_, w);
      return {{&D.s.xg, n.xg},           {&D.s.h, n.h},     {&D.s.partials, n.partials}, {&D.s.slab, n.slab},
              {&D.s.gdn, n.gdn},         {&D.s.o, n.o},     {&D.s.q16, n.q16},           {&D.s.attn_out, n.attn_out},
              {&D.s.idx_f32, n.idx_f32}, {&D.s.xn, n.xn},   {&D.s.x, n.x},               {&D.s.down_f32, n.down_f32},
              {&D.s.y, n.y},             {&D.s.H, n.H},     {&D.s.idx_q, n.idx_q},       {&D.s.ab, n.ab},
              {&D.s.logits, n.logits}};
    };
    const std::vector<std::pair<const l0::Mem*, size_t>> narrow = walk_bytes(kPfC),
                                                         mid = walk_bytes(std::min(rows, kPfCWide));
    std::vector<Q4WalkBytes> bufs;
    for (size_t k = 0; k < narrow.size(); ++k) bufs.push_back({narrow[k].first, narrow[k].second, mid[k].second});
    // the KV pool's segments while the expert cache holds them (Qwen4ExpPool's `elastic`)
    std::vector<std::vector<std::pair<void*, size_t>>> segs;
    const ElasticKv* e = kv_pool_ ? kv_pool_->elastic.get() : nullptr;
    for (uint32_t j = 0; e && j < e->segments(); ++j) segs.push_back(e->segment_runs(j));
    const PrefillSizes n256 = prefill_sizes(d, max_len_, kPfCShort);
    const size_t rt256 = size_t(pf_tiles(d, kPfCShort)) * kPfTm;
    const size_t part_i8 = size_t(kPfCShort) * (d.hidden + d.hidden / 64 * 4) +
                           rt256 * (d.moe_inter + d.moe_inter / 64 * 4) +
                           size_t(kPfCShort) * (d.hidden + d.hidden / 64 * 4);
    const std::vector<std::pair<const l0::Mem*, size_t>> short_bufs = {
        {&D.s.partials, std::max(n256.partials, part_i8)},
        {&D.s.xn, n256.xn},
        {&D.s.h, n256.h},
        {&D.s.q16, n256.q16},
        {&D.s.attn_out, n256.attn_out},
        {&D.s.idx_f32, n256.idx_f32},
        {&D.s.down_f32, n256.down_f32},
        {&D.s.y, std::max(n256.y, size_t(kPfCShort) * d.ple_e() * 2)},
        {&D.s.gdn, n256.gdn},
        {&D.s.xg, std::max({n256.xg, size_t(kPfCShort) * d.hc_n() * 4, rt256 * (d.moe_inter + d.moe_inter / 64 * 4)})},
        {&D.s.o, n256.o},
        {&D.s.x, n256.x},
    };
    D.lend = std::make_unique<Q4LendState>(
        stage_ctx(), model_.parts[0], d, model_.tier,
        lend_short_tail_regions(short_bufs, lend_tail_regions(bufs, lend_regions(D.s, D.ring.get()))), D.ring->list,
        segs, e ? e->borrowed() : 0);
    D.ring->plan_levels(D.lend->at);   // the read ahead copies only what the prompt's level leaves on the host
    if (e && e->segments() > 0)
      std::fprintf(stderr, "experts: the KV pool's %u segments (%.3f GB) hold %u more experts until the pool borrows "
                   "them\n", e->segments(), double(e->segments()) * e->segment_bytes() / 1e9, D.lend->segment_experts());
    if (D.lend->experts() > 0) {
      size_t res = 0;
      for (uint32_t l = 0; l < d.layers; ++l) res += model_.tier.n_vram(l);
      const double all = double(d.layers) * d.experts;
      std::fprintf(stderr, "experts: the idle prefill scratch is lent to %u more experts between prefills "
                   "(resident f %.3f -> %.3f while decoding; %u stay through <= %u ids, %u under %u ids, %u through "
                   "one walked at %u rows)\n", D.lend->experts(), res / all, (res + D.lend->experts()) / all,
                   D.lend->short_experts(), kPfCShort, D.lend->kept_experts(), kPfRingMinRows, D.lend->tail_experts(),
                   kPfC);
    }
    // lent from the load on: a first prompt (and a decode before it) holds what every later one does
    D.lend->fill_now();
    if (pooled(d)) {   // several requests: each one's own buffers lent too while it is idle (all of them at the load)
      uint32_t more = 0;
      for (const std::unique_ptr<Seq>& r : seqs_) {
        std::vector<Q4LendState::Region> rg;
        for (const auto& [ptr, bytes] : seq_buffers(*r).lend_regions()) rg.push_back(Q4LendState::Region{ptr, bytes});
        r->lend_group = D.lend->add_request(rg);
        if (r.get() == &q()) continue;   // the selected request: its prompt runs next (prefill prepares the scratch)
        D.lend->lend_request(r->lend_group);
        r->lent = true;
        more += D.lend->request_experts(r->lend_group);
      }
      std::fprintf(stderr, "experts: each idle request's own buffers are lent to %u more experts in all (%u "
                   "requests; a request takes its own back at its first call)\n", more, uint32_t(seqs_.size()));
    }
    for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
      if (r->cpu) r->cpu->set_rows(0, D.lend->rows());
  }
  pf_lend_ = [this, ps](bool apply, bool wait) {
    if (in_prefill_yield_) return false;
    Q4LendState* L = ps->dev->lend.get();
    if (!L) return false;
    const bool due = L->ready();
    if (apply && (wait ? L->finish() : L->lend())) {
      replan_levels(*L, *ps->dev->ring);   // a segment's experts landed: the read ahead no longer copies them
      for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
        if (r->cpu) r->cpu->set_rows(0, L->rows());
    }
    return due;
  };
  if (ps->dev->lend && (ps->dev->lend->dynamic_on() || ps->dev->lend->decode_promote_on())) {
    pf_decode_route_ = [this, ps](l0::CmdList& imm, const Qwen4ExpBuffers& bufs, uint32_t rows, uint32_t cut_rows) {
      ps->dev->lend->observe_routes(model_.desc, imm, bufs, rows, cut_rows);
    };
  }
  pf_unlend_ = [this, ps] {   // as the load left them: every lent expert's row back, then the fill the load ran
    if (Q4LendState* L = ps->dev->lend.get()) {
      L->reset_to_load();
      if (ps->dev->ring) replan_levels(*L, *ps->dev->ring);
      L->reclaim(true, kPfCMax);
      L->fill_now();
      for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
        if (r->cpu) r->cpu->set_rows(0, L->rows());
    }
  };
  // the scratch and the device's own allocations beside it (PfDevDeviceSizes: the head's R rows)
  pf_bytes_ = D.s.bytes() + gs::buffer_bytes<l0::Mem, PfDevDeviceSizes>(D) +
              (D.ring ? pf_ring_bytes(d, D.ring->buffer) : 0) + (D.i8 ? D.i8->bytes() : 0) + model_.mixer_slab_bytes[0] +
              model_.hc_slab_bytes[0];
  contract_assert(D.s.bytes() == prefill_sizes(d, max_len_, rows).total());   // prefill_sizes()'s scratch
  contract_assert(!D.i8 || D.i8->bytes() <= pf_int8_bytes(d, rows));           // within pf_int8_bytes()
  pf_settle_ = [ps] { return ps->settle(); };
}

void Qwen4ExpEngine::claim() {
  if (!q().lent) return;
  const std::unique_lock alone(run_mu_);
  if (q().lend_group != kNoGroup) {
    Q4LendState& L = *pf_->dev->lend;
    L.reclaim_request(q().lend_group);
    for (const auto& [ptr, bytes] : stage_buffers().lend_regions()) stage_imm().fill(ptr, 0, bytes);
    for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
      if (r->cpu) r->cpu->set_rows(0, L.rows());
  }
  q().lent = false;
}

void Qwen4ExpEngine::lend_idle() {
  if (q().lent || q().lend_group == kNoGroup) return;
  const std::unique_lock alone(run_mu_);
  Q4LendState& L = *pf_->dev->lend;
  L.lend_request(q().lend_group);
  for (const std::unique_ptr<Seq>& r : seqs_)
    if (r->cpu) r->cpu->set_rows(0, L.rows());
  q().lent = true;
}

bool Qwen4ExpEngine::borrow_pages() {
  if (!kv_pool_ || !kv_pool_->elastic) return false;
  draft_end();
  const std::unique_lock alone(run_mu_);   // no step of any request reads the table or the pages meanwhile
  ElasticKv& e = *kv_pool_->elastic;
  if (e.borrowed() == e.segments()) return false;
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::borrow_pages: a prefill list is still running after " +
                             std::to_string(opt_.prefill_timeout_ms) + " ms");
  if (pf_)
    if (Q4LendState* L = pf_->dev->lend.get()) {   // the segment's experts back to their mirrors
      L->unlend_segment(e.next());
      replan_levels(*L, *pf_->dev->ring);
      for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
        if (r->cpu) r->cpu->set_rows(0, L->rows());
    }
  kv_pool_->borrow(stage_imm());
  const std::lock_guard lock(pool_mu_);
  pool_->grow(e.seg_pages());
  return true;
}

bool Qwen4ExpEngine::give_back_pages() {
  if (!kv_pool_ || !kv_pool_->elastic || kv_pool_->elastic->borrowed() == 0) return false;
  draft_end();
  const std::unique_lock alone(run_mu_);
  if (pf_settle_ && !pf_settle_())
    throw std::runtime_error("runtime::qwen4exp::Qwen4ExpEngine::give_back_pages: a prefill list is still running "
                             "after " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  ElasticKv* const e = kv_pool_->elastic.get();
  return give_back_segment(
      std::span<ElasticKv* const>(&e, 1),
      [&] {
        const std::lock_guard lock(pool_mu_);
        return pool_->shrink(e->seg_pages());
      },
      [&](uint32_t, uint32_t j) {   // its experts copied in beside the next steps; their rows once that has landed
        if (pf_)
          if (Q4LendState* L = pf_->dev->lend.get()) L->lend_segment(j);
      });
}

double Qwen4ExpEngine::read_host_experts() {
  prepare_prefill();
  const auto t0 = std::chrono::steady_clock::now();
  Qwen4ExpPrefillState::Dev& D = *pf_->dev;
  if (D.ring) {
    D.ring->read_all();
    ZE_CHECK(zeCommandListHostSynchronize(D.ring->list, UINT64_MAX));
  }
  // the read went through the read ahead's buffers, which hold experts lent since the load (the kept regions): every
  // copy outside the tails again, or those experts would be read from whatever the last layer's misses left there
  if (Q4LendState* L = D.lend.get()) {
    L->reclaim(true, kPfC);
    L->fill_now();
    for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
      if (r->cpu) r->cpu->set_rows(0, L->rows());
  }
  return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
}

size_t Qwen4ExpEngine::prefill_launches() const { return pf_ ? pf_->dev->cx.launches() : 0; }

std::vector<uint32_t> Qwen4ExpEngine::read_prefill_routes() {
  require(bool(pf_), "read_prefill_routes before the first prefill");
  const model::Qwen4ExpDesc& d = model_.desc;
  const uint32_t rows = pf_->walk;
  std::vector<uint32_t> v(size_t(d.layers) * rows * kRouteWords, 0);
  Qwen4ExpPrefillState::Dev& D = *pf_->dev;
  require(D.cx.wait_for(pf_->timeout_ns), "the prefill list is still running");
  stage_imm().copy(v.data(), static_cast<const uint8_t*>(D.s.routes.ptr()) + pf_route_at(0, rows), v.size() * 4);
  return v;
}

std::vector<uint32_t> Qwen4ExpEngine::read_prefill_selection(uint32_t layer) {
  require(bool(pf_), "read_prefill_selection before the first prefill");
  const model::Qwen4ExpDesc& d = model_.desc;
  if (layer >= d.layers || !d.is_qsa(layer))
    throw std::out_of_range("read_prefill_selection: layer " + std::to_string(layer) + " is not a QSA layer");
  const uint32_t qi = d.qsa_before(layer);
  Qwen4ExpPrefillState::Dev& D = *pf_->dev;
  require(D.cx.wait_for(pf_->timeout_ns), "the prefill list is still running");
  const uint32_t rows = pf_->walk;
  std::vector<uint32_t> v(size_t(rows) * kListRow);
  if (injected_ && D.inj[pf_->last])
    std::memcpy(v.data(), static_cast<const uint8_t*>(D.inj[pf_->last]->ptr()) + pf_list_at(qi, rows), v.size() * 4);
  else
    stage_imm().copy(v.data(), static_cast<const uint8_t*>(D.s.lists.ptr()) + pf_list_at(qi, rows), v.size() * 4);
  return v;
}

std::vector<float> Qwen4ExpEngine::read_prefill_last_qsa_scores() {
  require(bool(pf_), "read_prefill_last_qsa_scores before the first prefill");
  const model::Qwen4ExpDesc& d = model_.desc;
  uint32_t last = d.layers;
  for (uint32_t l = 0; l < d.layers; ++l)
    if (d.is_qsa(l)) last = l;
  if (last == d.layers) throw std::out_of_range("read_prefill_last_qsa_scores: no QSA layer is loaded");
  Qwen4ExpPrefillState::Dev& D = *pf_->dev;
  require(D.cx.wait_for(pf_->timeout_ns), "the prefill list is still running");
  std::vector<float> v(size_t(pf_->walk) * (max_len_ / d.idx_compress));
  stage_imm().copy(v.data(), D.s.scores.ptr(), v.size() * 4);
  return v;
}

void Qwen4ExpEngine::prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
  draft_end();
  claim();
  q().rows_at = kNoRows;   // the prompt's head writes its own logits
  std::unique_lock alone(run_mu_);   // no other request's step while the scratch is the prefill's
  prefilling_ = this;                      // the block hook's snapshots on this thread: already held
  const struct Done {
    ~Done() { prefilling_ = nullptr; }
  } done;
  const model::Qwen4ExpDesc& d = model_.desc;
  if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
  require(!ids.empty(), "no ids");
  if (chunk == 0) chunk = prefill_chunk(ids.size());
  require(chunk <= model_.pf_rows, "chunk " + std::to_string(chunk) + " exceeds the prefill scratch's " +
                                       std::to_string(model_.pf_rows) + " rows");
  // the walk's rows: a chunk of up to kPfC rows walks as on a kPfC scratch (the tails' experts stay lent), one of up to
  // kPfCWide as on a kPfCWide scratch (the far tails' stay)
  const uint32_t wrows = chunk <= kPfC ? kPfC : chunk <= kPfCWide ? std::min(model_.pf_rows, kPfCWide) : model_.pf_rows;
  for (uint32_t id : ids)
    require(id < d.vocab, "id " + std::to_string(id) + " is outside the vocabulary (" + std::to_string(d.vocab) +
                              " rows) - pf_embed_gather has no debug_flag channel, so the host is the only bound");
  const uint32_t base = stage_control()->pos;
  require(size_t(base) + ids.size() <= max_len_,
          "pos " + std::to_string(base) + " + " + std::to_string(ids.size()) + " ids exceeds max_len " +
              std::to_string(max_len_) + " - the KV, the indexer keys and the RoPE table stop there");
  // a prompt that ends its media: the steps after it rope their token at p + shift, and a compressed key at its group's
  // first token - so the prompt's last group (the group before its end) must be text after the last image
  const PromptMedia* const pm = q().media.get();
  require(!pm || base + ids.size() < pm->pos.size() ||
              media_decodable(pm, base + uint32_t(ids.size()), base + uint32_t(ids.size()), d.hidden),
          "the prompt ends inside an image's tokens: end it with text (the chat template's assistant turn)");
  require(settle(), "the last decode step is still running");   // no decode step in flight writes the state or the Control
  need_pages(base + uint32_t(ids.size()), "a prompt");   // several requests: the prompt's KV pages first
  if (injected_) require(bool(pf_inject_), "the injected run on prefill needs set_prefill_injector's lists");
  // the prefill's GDN path reads gdn_state directly, so the rows a commit left are replayed into it
  // first; a verify waiting for its commit is dropped (the prompt continues from pos).
  if (spec_on()) {
    flush_gdn();
    q().verify_k = kNoVerify;
  }

  prepare_prefill();
  Qwen4ExpPrefillState& P = *pf_;
  if (P.pending && !P.settle()) fail("prefill queues are still running");
  P.walk = wrows;
  // the lent experts' rows back: this prefill overwrites the scratch - a prompt too short for the read ahead (no chunk
  // reaches kPfRingMinRows) not its buffers, whose experts stay lent, nor a narrower walk a wider scratch's
  // tails (Q4LendState::reclaim)
  const bool staged = ids.size() >= kPfRingMinRows;
  Qwen4ExpPrefillState::Dev& D = *P.dev;
  Qwen4ExpMtpPrefill mp[kPfDepth];   // the head's pass, a slot each (its Control: the slot's)
  if (q().mtp)
    for (uint32_t k = 0; k < kPfDepth; ++k) {
      mp[k].bufs = q().mtp.get();
      mp[k].R = D.mtp_R.get();   // one: the passes run in order on the list
      mp[k].embed = q().mtp_bind.embed;
      mp[k].hctl = D.hctl->as<Control>() + k;
    }
  const uint64_t tmo = P.timeout_ns;
  const bool inj = injected_;
  if (inj)
    for (auto& m : D.inj)
      if (!m) {
        m = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, pf_injected_bytes(d, model_.pf_rows));
        std::memset(m->ptr(), 0, m->size());
      }
  const auto set_ctl = [&](uint32_t pos, uint32_t n) {
    stage_control()->pos = pos;
    stage_control()->n_active = n;
  };

  // prefix cache: with a block hook every chunk ends at a multiple of its stride (prefill_snapshot_point: a 4096-row
  // chunk's points are 4096 apart, no tail rule), at the prompt's last block end below its end, at its grid point
  // (prefill_grid_point), or at the prompt end. The snapshot points: each chunk's end before the prompt's that is a
  // block end or the grid point. The walk copies the state at each into a host shadow
  // (shadow_copies: after the chunk, or inside a pass before each of the second run's parts) and the hooks run from the
  // shadows beside the next unit, their KV copies on the read ahead's copy-engine list after that walk's expert copies:
  // the device does not wait for the store. The last unit's hooks run before the head (it writes the Control a hook
  // sets), the hook at the prompt's end after it.
  const bool hooked = static_cast<bool>(block_hook_);
  const uint32_t N = base + uint32_t(ids.size());
  const uint32_t last_end = hooked ? (N - 1) / kBlock * kBlock : 0;   // the prompt's last block end below N
  const auto chunk_rows = [&](uint32_t pos) {
    const uint32_t c = prefill_chunk_rows(pos, N - pos, chunk, hooked, kBlock, /*wide_stride=*/true, 0, true,
                                          /*sub_blocks=*/true, sub_block_);
    return pos < last_end ? std::min(c, last_end - pos) : c;
  };
  struct Chunk {
    uint32_t pos, C;
  };
  std::vector<Chunk> chunks;
  for (uint32_t pos = base; pos < N; pos += chunks.back().C) chunks.push_back({pos, chunk_rows(pos)});
  const uint32_t n = uint32_t(chunks.size());
  // Per-chunk drafter tap start: rows needed by the earliest snapshot point at or after the chunk's end (or N).
  const size_t tap_row = drafter_ ? drafter_->tap_layers().size() * size_t(d.hidden) * 2 : 0;
  const uint32_t stage_cap = (drafter_ && tap_row > 0) ? df_staging_cap() : 0u;
  std::vector<uint32_t> chunk_need_from(n, N);
  if (drafter_) {
    uint32_t ns = N;
    const int64_t w = int64_t(drafter_->window());
    for (uint32_t j = n; j-- > 0;) {
      const uint32_t c_end = chunks[j].pos + chunks[j].C;
      if (hooked && c_end < N && prefill_hook_point(c_end, N, kBlock, true, /*sub_blocks=*/true, sub_block_))
        ns = c_end;
      const int64_t need = std::max<int64_t>(int64_t(chunks[j].pos), int64_t(ns) - w);
      chunk_need_from[j] = uint32_t(std::min<int64_t>(need, int64_t(c_end)));
    }
  }
  // a unit and its snapshot points: the chunk inside it whose start is the point (the unit's chunk count: its end), the
  // shadow it is copied into and the copies. A unit is a chunk, or (no injected rows) two consecutive chunks whose rows
  // fit the walk together - a prompt cut at a snapshot point below a chunk's width (a 4096-id prompt at the block end
  // 2048, a 32k prompt's last 4096 ids at 30720), run as ONE pass of two runs (prefill_pass): every linear and the MoE
  // over both runs' rows at once, each run's own state parts in order, the state at the point between them copied into
  // its shadow before the second run's part of each layer. Each run's rows are what the chunk alone leaves where both
  // are past prefill::kPfSmallMaxRows rows (the GEMM class of the chunk alone and of the pass): only then, so the served
  // outputs are those of the chunks. With the drafter each run taps its own rows (Q4PfRun::taps) and project_unit
  // projects them chunk by
  // chunk. The chunk from the prompt's grid point to its end (at most 63 + kGridMargin rows) always joins the chunk before it, and
  // that one then joins nothing before it: the grid point's snapshot is taken between the two runs of one pass, not
  // after a call of its own, which would read every weight again for those few rows.
  const uint32_t grid_at = hooked ? uint32_t(prefill_grid_point(N)) : 0;
  const auto grid_tail = [&](uint32_t j) { return j < n && j > 0 && chunks[j].pos == grid_at; };
  const auto joins = [&](uint32_t j) {
    if (j + 1 >= n || inj || chunks[j].C + chunks[j + 1].C > wrows) return false;
    if (drafter_ && stage_cap > 0) {
      const uint32_t t0 = (chunks[j].pos + chunks[j].C) - chunk_need_from[j];
      const uint32_t t1 = (chunks[j + 1].pos + chunks[j + 1].C) - chunk_need_from[j + 1];
      if (t0 + t1 > stage_cap) return false;
    }
    return grid_tail(j + 1) ||
           (!grid_tail(j + 2) && std::min(chunks[j].C, chunks[j + 1].C) > prefill::kPfSmallMaxRows);
  };
  std::vector<uint32_t> u0;   // each unit's first chunk
  for (uint32_t j = 0; j < n; j += joins(j) ? 2 : 1) u0.push_back(j);
  const uint32_t nunit = uint32_t(u0.size());
  const auto unit_n = [&](uint32_t u) { return (u + 1 < nunit ? u0[u + 1] : n) - u0[u]; };
  bool short_walk = !staged && !q().mtp && !drafter_ && ids.size() <= kPfCShort;
  for (uint32_t u = 0; short_walk && u < nunit; ++u) {
    uint32_t row0 = 0;
    for (uint32_t h = 0; h < unit_n(u); ++h) {
      const uint32_t c = chunks[u0[u] + h].C;
      if (row0 + ((c + 7u) & ~7u) > kPfCShort) short_walk = false;
      row0 += c;
    }
  }
  if (Q4LendState* L = D.lend.get()) {
    if (L->reclaim(staged, wrows, short_walk))   // the table's rows changed (the lent requests' rows stay laid over them)
      for (const std::unique_ptr<Seq>& r : seqs_)   // every request's CPU copy of the rows
        if (r->cpu) r->cpu->set_rows(0, L->rows());
    D.ring->use_level(L->level_);   // its staged rows over the experts this prompt leaves lent
  }
  struct Snap {
    uint32_t at, h;
    uint8_t* sh;
    std::vector<ShadowCopy> sc;
  };
  std::vector<std::vector<Snap>> snaps(nunit);
  for (uint32_t u = 0; hooked && u < nunit; ++u) {
    const uint32_t j0 = u0[u], m = unit_n(u), end = chunks[j0 + m - 1].pos + chunks[j0 + m - 1].C;
    for (uint32_t h = 1; h < m; ++h)   // a chunk end at a block end, sub-block, or grid point is a snapshot point
      if (prefill_hook_point(chunks[j0 + h].pos, N, kBlock, true, /*sub_blocks=*/true, sub_block_))
        snaps[u].push_back({chunks[j0 + h].pos, h, nullptr, {}});
    if (end < N && prefill_hook_point(end, N, kBlock, true, /*sub_blocks=*/true, sub_block_))
      snaps[u].push_back({end, m, nullptr, {}});
    contract_assert(snaps[u].size() <= 2);
    for (uint32_t k = 0; k < snaps[u].size(); ++k) {   // unit u's at shadows 2 (u % 2) + k: never a pending hook's
      std::unique_ptr<l0::Mem>& b = P.shadow[2 * (u % 2) + k];
      if (!b) b = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, state_bytes());
      snaps[u][k].sh = b->as<uint8_t>();
      snaps[u][k].sc = shadow_copies(snaps[u][k].at);
    }
  }
  const size_t ring_at = state_snapshot_bytes(d, mtp());   // the drafter's ring in a shadow
  // Each unit finishes wait0(u) + project_unit(u) strictly before unit u + 1 runs, so each unit reuses
  // df_staging_ from offset 0 with exact per-chunk tap ranges (joins() guarantees unit taps <= stage_cap).
  std::vector<Q4PfTaps> ctaps(n);
  if (drafter_)
    for (uint32_t u = 0; u < nunit; ++u) {
      const uint32_t j0 = u0[u], m = unit_n(u);
      size_t off = 0;
      for (uint32_t h = 0; h < m; ++h) {
        const uint32_t j = j0 + h;
        const Chunk& c = chunks[j];
        Q4PfTaps& t = ctaps[j];
        t.r0 = chunk_need_from[j] - c.pos;
        if (t.r0 < c.C) {
          t.dst = df_staging_->as<uint8_t>() + off * tap_row;
          off += c.C - t.r0;
        }
        t.stride = uint32_t(drafter_->tap_layers().size()) * d.hidden;
        t.layers = &drafter_->tap_layers();
      }
      contract_assert(stage_cap == 0 || off <= stage_cap);
    }
  // chunk j's tapped rows into the drafter's ring: at prefill width in the finished chunk's scratch,
  // waited for there (the next chunk's walk reuses the scratch, a hook's snapshot reads the ring); else 8 rows a replay
  const auto project = [&](uint32_t j) {
    const Chunk& c = chunks[j];
    if (!drafter_ || ctaps[j].r0 >= c.C) return;
    const uint32_t at = c.pos + ctaps[j].r0, rows = c.C - ctaps[j].r0;
    const auto df = df_use();   // the request's session
    flush_projection();
    const auto t0 = std::chrono::steady_clock::now();
    if (!q4_project_wide(*drafter_, D.cx, D.kc, D.s, d, max_len_, wrows, ctaps[j].dst, at, rows)) {
      drafter_project(ctaps[j].dst, at, rows);
      return;
    }
    if (!D.cx.wait_for(tmo))
      fail("the drafter projection at " + std::to_string(at) + " did not finish within " +
           std::to_string(opt_.prefill_timeout_ms) + " ms");
    if (prefill::profile_enabled())   // B70_PREFILL_PROFILE: host-timed, as the replays' line
      std::print(stderr, "drafter projection: {} rows at pos {} at prefill width, {:.2f} ms\n", rows, at,
                 std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count());
  };

  // --n-gram-location ssd: chunk j's PLE q rows looked up and read into slot j % kPleSlots on threads beside the walk
  // (Q4PleChunks), the next unit's while the device runs the current one; their slots belong to chunks that have
  // finished. The chunk's gather waits for its slot's event; ple_landed() after the unit throws a failed read's error.
  constexpr uint32_t kPleSlots = 2 * kPfDepth;
  Q4PleStage* const ple = q().ple.get();
  if (ple && ple_chunks_.empty())
    for (uint32_t k = 0; k < kPleSlots; ++k)
      ple_chunks_.push_back(std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host,
                                                      size_t(model_.pf_rows) * Q4PleStage::row_bytes(d)));
  if (ple && (!ple_landed_ || ple_landed_->size() < kPleSlots))
    ple_landed_ = std::make_unique<l0::SyncEventPool>(stage_ctx(), std::vector<const l0::Context*>{&stage_ctx()}, kPleSlots);
  Q4PleChunks ple_reads;
  uint32_t ple_started = 0;   // the chunks started, in order: chunk j is ple_reads' number j
  const auto ple_issue = [&](uint32_t j) {
    for (; ple && ple_started <= j && ple_started < n; ++ple_started) {
      const uint32_t i = ple_started;
      ple_reads.start(*ple, base, ids.data(), chunks[i].pos, chunks[i].C, ple_chunks_[i % kPleSlots]->as<uint8_t>(),
                      *ple_landed_, i % kPleSlots);
    }
  };
  const auto ple_rows = [&](uint32_t j) -> Q4PleRows {
    if (!ple) return {};
    ple_issue(j);
    ple_reads.hand(j);
    return {ple_chunks_[j % kPleSlots]->ptr(), ple_landed_->handle(j % kPleSlots)};
  };
  // the first unit's rows; each next unit's are started after appending one
  if (nunit > 0) ple_issue(unit_n(0) - 1);
  const auto ple_unit = [&](uint32_t u) {   // unit u's rows, into the slots of chunks that have finished
    if (u < nunit) ple_issue(u0[u] + unit_n(u) - 1);
  };
  const auto ple_landed = [&](uint32_t u) {   // unit u has run: over the rows its slots held where a read failed
    for (uint32_t h = 0; ple && h < unit_n(u); ++h) ple_reads.wait(u0[u] + h);
  };

  // Chunk j's slot (written while the device's lists are idle): the ids, the chunk Control (a copy of the device's block
  // at pos / C), the head's, the injected rows of the QSA layers.
  const auto fill = [&](uint32_t j) {
    const Chunk& c = chunks[j];
    const uint32_t k = j % kPfDepth;
    std::memcpy(D.ids_at(k), ids.data() + (c.pos - base), size_t(c.C) * 4);
    *D.ctl_at(k) = *stage_control();
    D.ctl_at(k)->pos = c.pos;
    D.ctl_at(k)->n_active = c.C;
    if (D.pos3[k]) {
      const bool rows = pm && !pm->rows.empty();
      if (rows && !D.rows_stage[k])
        D.rows_stage[k] =
            std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, size_t(model_.pf_rows) * d.hidden * 2);
      fill_chunk_media(pm, c.pos, c.C, d.hidden, D.pos3[k]->as<uint32_t>(),
                       rows ? D.rows_stage[k]->as<uint16_t>() : nullptr, 0, D.media_runs[k]);
      D.cx.copy(D.pos3_dev[k]->ptr(), D.pos3[k]->ptr(), size_t(c.pos % kMediaBlock + c.C) * 3 * 4);   // before the walk
      D.media[k] = {D.pos3_dev[k]->as<uint32_t>(), rows ? D.rows_stage[k]->as<uint16_t>() : nullptr, D.media_runs[k]};
    }
    if (q().mtp) {   // the head's pass covers positions pos - 1 .. pos + C - 2 (from 0 at pos 0)
      Control* h = D.hctl->as<Control>() + k;
      *h = *hctl();
      h->pos = c.pos == 0 ? 0 : c.pos - 1;
      h->n_active = mtp_prefill_rows(c.pos, c.C);
    }
    if (inj) {   // the caller's lists for this chunk, of each QSA layer
      for (uint32_t l = 0; l < d.layers; ++l) {
        if (!d.is_qsa(l)) continue;
        const uint32_t qi = d.qsa_before(l);
        pf_inject_(qi, c.pos, c.C,
                   reinterpret_cast<uint32_t*>(static_cast<uint8_t*>(D.inj[k]->ptr()) + pf_list_at(qi, wrows)));
      }
    }
  };
  // Unit u appended (the device's lists idle) - chunk j0's walk, or the two chunks' pass - and the state at its
  // snapshot points into their shadows.
  bool yield_more = true;
  const auto run_unit = [&](uint32_t u) {
    const uint32_t j0 = u0[u], m = unit_n(u), k0 = j0 % kPfDepth;
    const bool head = q().mtp != nullptr;
    for (uint32_t h = 0; h < m; ++h) fill(j0 + h);
    if (D.ring) D.ring->reset();   // the device's lists are idle: its previous unit has finished
    const Q4PfRing ring = D.ring ? D.ring->view(true, true) : Q4PfRing{};
    const uint32_t ys = (yield_more && pf_yield_ && !inj && layer_slice_ < model_.desc.layers) ? layer_slice_ : 0u;
    std::function<void()> on_yield;
    if (ys > 0) {
      on_yield = [&] {
        if (!yield_more || !pf_yield_) return;
        if (!D.cx.wait_for(tmo)) {
          if (!P.settle()) fail("prefill queues did not drain after slice failure");
          fail("a prefill slice did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
        }
        const uint64_t s_ser = bound_serial_;
        const uint32_t s_seq = bound_seq_;
        const uint32_t s_cur = seq_;
        bound_serial_ = 0;
        prefilling_ = nullptr;
        in_prefill_yield_ = true;
        alone.unlock();
        struct Relock {
          std::unique_lock<std::shared_mutex>& lk;
          Qwen4ExpEngine* self;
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
            prefilling_ = self;
            ser = os;
            bseq = ob;
            cur = oc;
          }
        } guard{alone, this, in_prefill_yield_, bound_serial_, bound_seq_, seq_, s_ser, s_seq, s_cur};
        try {
          yield_more = pf_yield_();
        } catch (...) {
          if (!P.settle()) fail("prefill queues did not drain after slice failure");
          throw;
        }
      };
    }
    if (m == 1) {
      const bool staged = D.ring && pf_ring_staged(chunks[j0].C, 0);   // a short chunk reads its experts in place
      const bool use_host = n == 1 && !ys && !inj && !pm && seqs() == 1 &&
                            HostPrefill::enabled(d, q().cpu.get(), ids.size());
      if (use_host && !D.host)
        D.host = std::make_unique<HostPrefill>(stage_ctx(), *q().cpu, P.timeout_ns);
      runtime::qwen4exp::prefill_chunk(D.cx, D.kc, D.s, model_, model_.parts[0], stage_buffers(), chunks[j0].pos,
                                       chunks[j0].C, inj ? D.inj[k0].get() : nullptr, head ? &mp[k0] : nullptr,
                                       D.ctl_at(k0), D.ids_at(k0), staged ? &ring : nullptr,
                                       drafter_ ? &ctaps[j0] : nullptr, ple_rows(j0), wrows,
                                       D.media_at(k0), ys, on_yield, use_host ? D.host.get() : nullptr);
    } else {
      // the runs' ids back to back in the first chunk's slot; each run its chunk's Controls and PLE rows
      std::array<Q4PfRun, 2> pr{};
      uint32_t row0 = 0;
      for (uint32_t h = 0; h < m; ++h) {
        const uint32_t j = j0 + h, k = j % kPfDepth;
        if (h) std::memcpy(D.ids_at(k0) + row0, D.ids_at(k), size_t(chunks[j].C) * 4);
        pr[h] = {row0, chunks[j].pos, chunks[j].C, &stage_buffers(), D.ctl_at(k), D.ids_at(k0) + row0,
                 ple_rows(j), head ? &mp[k] : nullptr,
                 drafter_ ? &ctaps[j] : nullptr, D.media_at(k)};
        row0 += chunks[j].C;
      }
      const size_t nctl = kPfDepth + 2 * (kMaxRunSnaps + 1) * (size_t(seqs()) + 1);
      if (!P.pass_ctl)
        P.pass_ctl = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, nctl * sizeof(Control));
      Control* const pc = P.pass_ctl->as<Control>();   // the pass's: the first run's at the pass's rows
      *pc = *D.ctl_at(k0);
      pc->n_active = row0;
      const auto before = [&](uint32_t h, uint32_t l, bool at_ple) {
        for (const Snap& sn : snaps[u])
          if (sn.h == h)
            for (const ShadowCopy& c : sn.sc)
              if (c.layer == l && c.ple == at_ple) D.cx.copy(sn.sh + c.at, c.dev, c.bytes);
      };
      const bool staged = D.ring && pf_ring_staged(row0, 0);
      runtime::qwen4exp::prefill_pass(D.cx, D.kc, D.s, model_, model_.parts[0], pc, std::span(pr.data(), m),
                                      staged ? &ring : nullptr, wrows,
                                      snaps[u].empty() ? std::function<void(uint32_t, uint32_t, bool)>() : before, ys, on_yield);
    }
    for (const Snap& sn : snaps[u])   // its end's state into the shadow
      if (sn.h == m)
        for (const ShadowCopy& c : sn.sc) D.cx.copy(sn.sh + c.at, c.dev, c.bytes);
  };
  const auto wait0 = [&](uint32_t u) {
    if (!D.cx.wait_for(tmo)) {
      if (!P.settle()) fail("prefill queues did not drain after timeout");
      fail("the prefill chunk at " + std::to_string(chunks[u0[u]].pos) + " did not finish within " +
           std::to_string(opt_.prefill_timeout_ms) + " ms");
    }
  };
  // The unit's chunks' tapped rows into the drafter's ring, and the ring at each of its snapshot points into the
  // point's shadow (after the chunks before it).
  const auto project_unit = [&](uint32_t u) {
    const uint32_t j0 = u0[u], m = unit_n(u);
    for (uint32_t h = 1; h <= m; ++h) {
      project(j0 + h - 1);
      for (const Snap& sn : snaps[u])
        if (sn.h == h && drafter_) {
          const auto df = df_use();
          flush_projection();
          drafter_->save_ring(stage_imm(), sn.sh + ring_at);
        }
    }
  };
  // The unit's snapshot points whose hooks have not run: each with the state at exactly [0, at) - so said in every
  // Control first - from its shadow while the device runs the next unit, save_kv's copies on the read ahead's list. A
  // hook that throws leaves the device past its point: the lists drain and the engine is broken (reset() first).
  std::vector<std::pair<uint32_t, const uint8_t*>> hooks;
  bool kv_queued = false;   // a hook's KV copies on the read ahead's list
  const auto run_hooks = [&] {
    for (const auto& [at, sh] : std::exchange(hooks, {})) {
      set_ctl(at, 0);
      pf_shadow_ = sh;
      pf_kv_ = D.ring ? D.ring->list : nullptr;
      kv_queued = kv_queued || pf_kv_ != nullptr;
      try {
        block_hook_(at, at % kBlock == 0);
      } catch (...) {
        pf_shadow_ = nullptr;
        pf_kv_ = nullptr;
        q().broken = true;
        if (!P.settle()) fail("prefill queues did not drain after hook failure");
        throw;
      }
      pf_shadow_ = nullptr;
      pf_kv_ = nullptr;
    }
  };
  const auto queue_hooks = [&](uint32_t u) {
    for (const Snap& sn : snaps[u]) hooks.emplace_back(sn.at, sn.sh);
  };

  // A walk or the head that throws part way (a launch the driver refused, an n-gram read that failed): what was appended
  // ends first (an n-gram wait too: ple_reads signals every chunk it started). The state is part of the prompt's: broken
  // until a reset.
  struct Unwind {
    Seq& s;
    prefill::Context& cx;
    uint64_t tmo;
    bool done = false;
    ~Unwind() {
      if (done) return;
      s.broken = true;
      try {
        cx.wait_for(tmo);
      } catch (...) {   // the walk's own error is the one thrown
      }
    }
  } unwind{q(), D.cx, tmo};
  run_unit(0);
  ple_unit(1);
  for (uint32_t u = 0; u < nunit; ++u) {
    wait0(u);
    ple_landed(u);
    project_unit(u);
    queue_hooks(u);
    if (u + 1 < nunit) {
      run_unit(u + 1);
      ple_unit(u + 2);
      run_hooks();   // unit u's, beside unit u + 1
    }
  }
  run_hooks();   // a last pass's point between its runs, before the head
  P.last = (n - 1) % kPfDepth;
  if (ple) ple->note(base, ids.data(), uint32_t(ids.size()));
  const uint32_t C = chunks[n - 1].C;
  uint32_t last_row = C - 1;   // in the scratch's rows: the last chunk's from row 0, a last pass's runs back to back
  for (uint32_t j = u0[nunit - 1]; j + 1 < n; ++j) last_row += chunks[j].C;
  if (q().mtp) {   // the head's Control as the sequential form left it: the last chunk's
    const Control& h = *(D.hctl->as<Control>() + P.last);
    hctl()->pos = h.pos;
    hctl()->n_active = h.n_active;
  }

  // The tail: pos = base + L - 1 and n_active = 1 make argmax_stage2 leave pos = base + L and the first generated id in
  // cur_token[0]; `last_row` is the last chunk's last row.
  set_ctl(base + uint32_t(ids.size()) - 1, 1);
  {
    const void* R_last = q().mtp ? static_cast<const uint8_t*>(mp[0].R->ptr()) + size_t(C) * d.hc_n() * 2 : nullptr;
    // the head reads and writes the device's Control (device memory): the host's in, then its pos and id back
    Qwen4ExpBuffers& hb = stage_buffers();
    stage_imm().copy(hb.control.ptr(), stage_control(), sizeof(Control));
    runtime::qwen4exp::prefill_head(D.cx, D.kc, D.s, model_, model_.parts[0], hb, last_row, R_last);
    if (!D.cx.wait_for(tmo))
      fail("the prefill head did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
    stage_imm().copy(stage_control(), hb.control.ptr(), sizeof(Control));
  }
  if (kv_queued &&   // the hooks' KV copies behind the read ahead's
      zeCommandListHostSynchronize(D.ring->list, tmo) != ZE_RESULT_SUCCESS)
    fail("a block hook's KV copies did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  unwind.done = true;
  if (hooked) {   // the prompt end, the first generated id in cur_token
    const uint32_t end = base + uint32_t(ids.size());
    block_hook_(end, end % kBlock == 0);
  }
  moe_counts_flush();
  if (D.lend) {
    const bool changed = D.lend->retarget_routes(D.s, d, wrows, last_row + 1, 384u);
    if (D.ring) replan_levels(*D.lend, *D.ring);
    if (changed) {
      for (const std::unique_ptr<Seq>& r : seqs_)
        if (r->cpu) r->cpu->set_rows(0, D.lend->rows());
    }
    D.lend->fill();   // the scratch is idle until the next prefill: lend it to the tier
  }
}


void Qwen4ExpEngine::prefill_runs(std::span<const PrefillRunIn> runs) {
  const model::Qwen4ExpDesc& d = model_.desc;
  require(!injected_ && !block_hook_, "a pass runs without an injected selection or a block hook");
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
  // the caller failed before these heads of the last call ran: their requests have no first id
  for (const PassHead& h : std::exchange(pass_heads_, {})) {
    use(h.slot);
    q().broken = true;
  }
  const uint32_t cap = model_.pf_rows, K = uint32_t(runs.size());
  uint32_t total = 0;
  std::vector<CallRun> in;
  for (const PrefillRunIn& r : runs) {
    if (r.slot < seqs()) use(r.slot);
    in.push_back({r.slot, stage_control()->pos, r.n, r.snap});
    total += r.n;
  }
  if (const std::string why = call_error(in, call_rules(seqs(), cap), max_len_); !why.empty()) require(false, why);
  draft_end();
  for (const PrefillRunIn& r : runs) {
    use(r.slot);
    claim();
    q().rows_at = kNoRows;
  }
  std::unique_lock alone(run_mu_);
  prefilling_ = this;
  const struct Done {
    ~Done() { prefilling_ = nullptr; }
  } done;
  std::vector<uint32_t> base(K);
  for (uint32_t i = 0; i < K; ++i) {   // every run checked before any takes pages, so a refused call holds none
    const PrefillRunIn& r = runs[i];
    use(r.slot);
    if (q().broken) throw std::runtime_error("prefill: a chunk failed earlier in this session; reset() first");
    for (uint32_t k = 0; k < r.n; ++k)
      require(r.ids[k] < d.vocab, "id " + std::to_string(r.ids[k]) + " is outside the vocabulary (" +
                                      std::to_string(d.vocab) + " rows)");
    base[i] = stage_control()->pos;
    const uint32_t ns = r.n_snaps > 0 ? r.n_snaps : (r.snap != 0 ? 1u : 0u);
    require(ns <= kMaxRunSnaps, "request " + std::to_string(r.slot) + " has too many snapshot points");
    uint32_t prev_s = base[i];
    for (uint32_t s = 0; s < ns; ++s) {
      const uint32_t sp = r.n_snaps > 0 ? r.snaps[s] : r.snap;
      require(sp > prev_s && sp < base[i] + r.n,
              "request " + std::to_string(r.slot) + "'s snapshot point is not inside its run");
      prev_s = sp;
    }
    q().snap_count = 0;
    q().snap_view_idx = UINT32_MAX;
    require(size_t(base[i]) + r.n <= max_len_, "pos " + std::to_string(base[i]) + " + " + std::to_string(r.n) +
                                                    " ids exceeds max_len " + std::to_string(max_len_));
    const PromptMedia* const pm = q().media.get();
    require(!kernels::qwen4exp::shapes(d).mrope || !pm || base[i] + r.n < pm->pos.size() ||
                media_decodable(pm, base[i] + r.n, base[i] + r.n, d.hidden),
            "request " + std::to_string(r.slot) + "'s prompt ends inside an image's tokens");
  }
  for (uint32_t i = 0; i < K; ++i) {
    const PrefillRunIn& r = runs[i];
    use(r.slot);
    require(settle(), "request " + std::to_string(r.slot) + "'s last decode step is still running");
    need_pages(base[i] + r.n, "a prompt");
    if (spec_on()) {
      flush_gdn();
      q().verify_k = kNoVerify;
    }
  }
  // The pass: the runs back to back, a run with a snapshot point as two parts split there.
  struct Part {
    uint32_t k, pos, rows, row0;
  };
  std::vector<std::vector<uint32_t>> run_snaps(K);
  for (uint32_t k = 0; k < K; ++k) {
    if (runs[k].n_snaps > 0)
      for (uint32_t s = 0; s < runs[k].n_snaps; ++s) run_snaps[k].push_back(runs[k].snaps[s]);
    else if (runs[k].snap != 0)
      run_snaps[k].push_back(runs[k].snap);
  }
  std::vector<Part> parts;
  uint32_t fill = 0;
  for (uint32_t k = 0; k < K; ++k) {
    const uint32_t end = base[k] + runs[k].n;
    uint32_t p = base[k];
    for (uint32_t sp : run_snaps[k]) {
      parts.push_back({k, p, sp - p, fill});
      fill += sp - p;
      p = sp;
    }
    parts.push_back({k, p, end - p, fill});
    fill += end - p;
  }
  const uint32_t wrows = fill <= kPfC ? kPfC : fill <= kPfCWide ? std::min(cap, kPfCWide) : cap;
  prepare_prefill();
  Qwen4ExpPrefillState& P = *pf_;
  if (P.pending && !P.settle()) fail("prefill queues are still running");
  P.walk = wrows;
  const uint64_t tmo = P.timeout_ns;
  const bool staged = total >= kPfRingMinRows;
  const bool parts_short = std::all_of(parts.begin(), parts.end(), [](const Part& p) {
    return p.row0 + ((p.rows + 7u) & ~7u) <= kPfCShort;
  });
  const bool short_walk = !staged && !q().mtp && !drafter_ && fill <= kPfCShort && parts_short;
  Qwen4ExpPrefillState::Dev& D = *P.dev;
  if (Q4LendState* L = D.lend.get()) {
    if (L->reclaim(staged, wrows, short_walk))
      for (const std::unique_ptr<Seq>& r : seqs_)
        if (r->cpu) r->cpu->set_rows(0, L->rows());
    D.ring->use_level(L->level_);
  }
  // the Controls (host, lazy): the pass's, then a part's and its head's a part (at most two parts a request)
  const size_t nctl = kPfDepth + 2 * (kMaxRunSnaps + 1) * (size_t(seqs()) + 1);
  if (!P.pass_ctl) P.pass_ctl = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, nctl * sizeof(Control));
  const auto part_ctl = [&](uint32_t j) { return P.pass_ctl->as<Control>() + kPfDepth + 2 * j; };
  // --n-gram-location ssd: each part's n-gram rows at its rows of the pass's staging slot
  const bool ple_ssd = q().ple != nullptr;
  if (ple_ssd && ple_chunks_.empty())
    for (uint32_t k = 0; k < 2 * kPfDepth; ++k)
      ple_chunks_.push_back(std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host,
                                                      size_t(model_.pf_rows) * Q4PleStage::row_bytes(d)));
  // the drafter: each run's rows inside its window of its end (the positions its ring reads back), staged run after
  // run
  std::vector<uint32_t> df_from(K, 0), stage0(K, 0);
  const size_t tap_row = drafter_ ? drafter_->tap_layers().size() * size_t(d.hidden) * 2 : 0;
  if (drafter_) {
    uint32_t at = 0;
    for (uint32_t k = 0; k < K; ++k) {
      const StagedTaps t = staged_taps(base[k], runs[k].n, run_snaps[k].empty() ? 0 : run_snaps[k].front(), runs[k].reach, drafter_->window());
      df_from[k] = t.from;
      if (t.from != base[k]) {
        use(runs[k].slot);
        empty_ring();
      }
      stage0[k] = at;
      at += t.rows;
    }
    require(size_t(at) + 256 <= df_staging_->size() / tap_row,
            "the runs' tapped rows (" + std::to_string(at) + ") exceed the drafter's staging");
  }
  // every part's Controls, ids, n-gram rows and taps: the pass's runs
  std::vector<Qwen4ExpMtpPrefill> mp(parts.size());
  std::vector<Q4PfTaps> taps(parts.size());
  std::vector<Q4PfRun> pr;
  // each part's images: positions back to back in the pass's slot, rows at the part's rows
  std::vector<Q4PfMedia> pmedia(parts.size());
  std::vector<MediaRuns> pruns(parts.size());
  // looked up and read beside the pass (Q4PleChunks), each part's gather waiting for its own event
  Q4PleChunks ple_reads;
  if (ple_ssd) {
    if (!ple_landed_ || ple_landed_->size() < parts.size())
      ple_landed_ = std::make_unique<l0::SyncEventPool>(stage_ctx(), std::vector<const l0::Context*>{&stage_ctx()},
                                                        std::max(uint32_t(parts.size()), 2 * kPfDepth));
    uint8_t* dst = ple_chunks_[0]->as<uint8_t>();
    for (uint32_t j = 0; j < parts.size(); ++j) {
      const Part& t = parts[j];
      use(runs[t.k].slot);
      ple_reads.start(*q().ple, base[t.k], runs[t.k].ids, t.pos, t.rows,
                      dst + size_t(t.row0) * Q4PleStage::row_bytes(d), *ple_landed_, j);
    }
  }
  uint32_t pos_off = 0;   // the positions staged so far (a part's from its group start)
  for (uint32_t j = 0; j < parts.size(); ++j) {
    const Part& t = parts[j];
    const PrefillRunIn& r = runs[t.k];
    use(r.slot);
    if (ple_ssd) ple_reads.hand(j);
    Q4PfTaps* tp = nullptr;
    if (drafter_ && t.pos + t.rows > df_from[t.k]) {
      Q4PfTaps& x = taps[j];
      x.r0 = df_from[t.k] > t.pos ? df_from[t.k] - t.pos : 0;
      x.dst = df_staging_->as<uint8_t>() + (size_t(stage0[t.k]) + t.pos + x.r0 - df_from[t.k]) * tap_row;
      x.stride = uint32_t(drafter_->tap_layers().size()) * d.hidden;
      x.layers = &drafter_->tap_layers();
      tp = &x;
    }
    if (q().mtp) {   // the head's pass covers positions pos - 1 .. pos + rows - 2 (from 0 at pos 0)
      Control* hc = part_ctl(j) + 1;
      *hc = *hctl();
      hc->pos = t.pos == 0 ? 0 : t.pos - 1;
      hc->n_active = mtp_prefill_rows(t.pos, t.rows);
      mp[j].bufs = q().mtp.get();
      mp[j].R = D.mtp_R.get();
      mp[j].embed = q().mtp_bind.embed;
      mp[j].hctl = hc;
    }
    std::memcpy(D.ids_at(0) + t.row0, r.ids + (t.pos - base[t.k]), size_t(t.rows) * 4);
    Control* c = part_ctl(j);
    *c = *stage_control();
    c->pos = t.pos;
    c->n_active = t.rows;
    const Q4PfMedia* media = nullptr;
    if (D.pos3[0]) {
      const PromptMedia* pm = q().media.get();
      const bool rows = pm && !pm->rows.empty();
      if (rows && !D.rows_stage[0])
        D.rows_stage[0] =
            std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, size_t(model_.pf_rows) * d.hidden * 2);
      uint32_t* pos3 = D.pos3[0]->as<uint32_t>() + size_t(pos_off) * 3;
      uint16_t* stage = rows ? D.rows_stage[0]->as<uint16_t>() : nullptr;
      fill_chunk_media(pm, t.pos, t.rows, d.hidden, pos3, stage, t.row0, pruns[j]);
      pmedia[j] = {D.pos3_dev[0]->as<uint32_t>() + size_t(pos_off) * 3,
                   stage ? stage + size_t(t.row0) * d.hidden : nullptr, pruns[j]};
      media = &pmedia[j];
    }
    pr.push_back({t.row0, t.pos, t.rows, &stage_buffers(), c, D.ids_at(0) + t.row0,
                  ple_ssd ? Q4PleRows(ple_chunks_[0]->as<uint8_t>() + size_t(t.row0) * Q4PleStage::row_bytes(d),
                                      ple_landed_->handle(j))
                          : Q4PleRows(),
                  q().mtp ? &mp[j] : nullptr, tp, media});
    pos_off += t.pos % kMediaBlock + t.rows;
  }
  if (D.pos3[0]) D.cx.copy(D.pos3_dev[0]->ptr(), D.pos3[0]->ptr(), size_t(pos_off) * 3 * 4);   // before the pass
  Control* pc = P.pass_ctl->as<Control>();   // the pass's Control: its first part's at the pass's rows
  *pc = *pr[0].ctl;
  pc->n_active = fill;
  if (D.ring) D.ring->reset();
  const Q4PfRing ring = D.ring ? D.ring->view(true, true) : Q4PfRing{};
  const bool rs = D.ring && pf_ring_staged(total, 0);
  // each snapshot point's state into its request's shadow before the run's second part of each layer (as prefill()'s
  // grid point between the two runs of its last pass)
  struct Snap {
    uint8_t* sh;
    std::vector<std::vector<ShadowCopy>> by_layer;
  };
  std::vector<Snap> snaps;
  std::vector<int32_t> part_snap(parts.size(), -1);
  std::vector<uint32_t> snap_idx(K, 0);
  for (uint32_t j = 1; j < parts.size(); ++j)
    if (parts[j].k == parts[j - 1].k) {
      const uint32_t k = parts[j].k;
      const uint32_t si = snap_idx[k]++;
      use(runs[k].slot);
      image_saved();
      if (!q().snap_sh[si]) q().snap_sh[si] = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Host, state_bytes());
      Snap sn{q().snap_sh[si]->as<uint8_t>(), std::vector<std::vector<ShadowCopy>>(d.layers + 1)};
      for (const ShadowCopy& c : shadow_copies(parts[j].pos)) sn.by_layer[c.layer].push_back(c);
      part_snap[j] = int32_t(snaps.size());
      snaps.push_back(std::move(sn));
    }
  const auto before = [&](uint32_t h, uint32_t l, bool at_ple) {
    const int32_t idx = h < part_snap.size() ? part_snap[h] : -1;
    if (idx < 0 || l >= snaps[idx].by_layer.size()) return;
    const Snap& sn = snaps[idx];
    for (const ShadowCopy& c : sn.by_layer[l])
      if (c.ple == at_ple) D.cx.copy(sn.sh + c.at, c.dev, c.bytes);
  };
  const uint32_t ys = (pf_yield_ && layer_slice_ < model_.desc.layers) ? layer_slice_ : 0u;
  std::function<void()> on_yield;
  bool yield_more = true;
  if (ys > 0) {
    on_yield = [&] {
      if (!yield_more || !pf_yield_) return;
      if (!D.cx.wait_for(tmo)) {
        if (!P.settle()) fail("prefill queues did not drain after slice failure");
        fail("a prefill slice of " + std::to_string(K) + " runs did not finish within " +
             std::to_string(opt_.prefill_timeout_ms) + " ms");
      }
      const uint64_t s_ser = bound_serial_;
      const uint32_t s_seq = bound_seq_;
      const uint32_t s_cur = seq_;
      bound_serial_ = 0;
      prefilling_ = nullptr;
      in_prefill_yield_ = true;
      alone.unlock();
      struct Relock {
        std::unique_lock<std::shared_mutex>& lk;
        Qwen4ExpEngine* self;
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
          prefilling_ = self;
          ser = os;
          bseq = ob;
          cur = oc;
        }
      } guard{alone, this, in_prefill_yield_, bound_serial_, bound_seq_, seq_, s_ser, s_seq, s_cur};
      try {
        yield_more = pf_yield_();
      } catch (...) {
        if (!P.settle()) fail("prefill queues did not drain after slice failure");
        throw;
      }
    };
  }
  // a pass that throws part way leaves part of it in every run's state: broken until a reset
  const auto broke = [&] {
    for (const PrefillRunIn& r : runs) {
      use(r.slot);
      q().broken = true;
    }
    try {
      D.cx.wait_for(tmo);
    } catch (...) {   // the pass's own error is the one thrown
    }
  };
  use(runs[0].slot);
  const bool use_host = !ys && !rs && snaps.empty() && !D.pos3[0] &&
                        HostPrefill::enabled(d, q().cpu.get(), total);
  if (use_host && !D.host)
    D.host = std::make_unique<HostPrefill>(stage_ctx(), *q().cpu, P.timeout_ns);
  try {
    prefill_pass(D.cx, D.kc, D.s, model_, model_.parts[0], pc, pr, rs ? &ring : nullptr, wrows,
                 snaps.empty() ? std::function<void(uint32_t, uint32_t, bool)>() : before, ys, on_yield,
                 use_host ? D.host.get() : nullptr);
  } catch (...) {
    broke();
    throw;
  }
  for (uint32_t k = 0; k < K; ++k) {   // the n-gram rows of each prompt's next call, while the card runs this one
    use(runs[k].slot);
    q().next = {runs[k].ids, base[k], runs[k].n, runs[k].ahead};
    q().warm_next();
  }
  if (!D.cx.wait_for(tmo))
    fail("the prefill pass of " + std::to_string(K) + " runs (" + std::to_string(total) +
         " rows) did not finish within " + std::to_string(opt_.prefill_timeout_ms) + " ms");
  try {   // a read that failed: the pass ran over what the slot held
    for (size_t j = 0; ple_ssd && j < parts.size(); ++j) ple_reads.wait(j);
  } catch (...) {
    broke();
    throw;
  }
  moe_counts_flush();
  if (D.lend) {
    const bool any_last = std::any_of(runs.begin(), runs.end(), [](const PrefillRunIn& r) { return r.last; });
    const bool changed = D.lend->retarget_routes(D.s, d, wrows, fill, any_last ? 384u : 128u);
    if (D.ring) replan_levels(*D.lend, *D.ring);
    if (changed) {
      for (const std::unique_ptr<Seq>& r : seqs_)
        if (r->cpu) r->cpu->set_rows(0, D.lend->rows());
    }
  }
  P.last = 0;
  // each run's tapped rows into its drafter session's ring: at prefill width in the finished pass scratch (the rows
  // the heads read are not touched), else 8 rows a replay; a run with a snapshot point up to it, the ring into the
  // point's shadow, then the rest (as two calls cut there project them)
  if (drafter_) {
    const size_t ring_at = state_snapshot_bytes(d, mtp());   // the drafter's ring in a shadow
    for (uint32_t k = 0; k < K; ++k) {
      const uint32_t end = base[k] + runs[k].n;
      use(runs[k].slot);
      const auto df = df_use();
      const auto project = [&](uint32_t from, uint32_t to) {
        if (to <= from) return;
        flush_projection();
        const uint8_t* staging = df_staging_->as<uint8_t>() + (size_t(stage0[k]) + from - df_from[k]) * tap_row;
        if (!q4_project_wide(*drafter_, D.cx, D.kc, D.s, d, max_len_, wrows, staging, from, to - from)) {
          drafter_project(staging, from, to - from);
          return;
        }
        if (!D.cx.wait_for(tmo))
          fail("the drafter projection at " + std::to_string(from) + " did not finish within " +
               std::to_string(opt_.prefill_timeout_ms) + " ms");
      };
      const uint64_t w = drafter_->window();
      uint32_t cur = df_from[k];
      for (uint32_t si = 0; si < run_snaps[k].size(); ++si) {
        const uint32_t sp = run_snaps[k][si];
        project(std::max(cur, sp > w ? uint32_t(sp - w) : 0u), sp);
        flush_projection();
        drafter_->save_ring(stage_imm(), q().snap_sh[si]->as<uint8_t>() + ring_at);
        cur = sp;
      }
      const uint32_t to = std::max(end, runs[k].reach);
      project(std::max({df_from[k], cur, to > w ? uint32_t(to - w) : 0u}), end);
    }
  }
  for (uint32_t k = 0; k < K; ++k)
    if (!run_snaps[k].empty()) {
      use(runs[k].slot);
      q().snap_count = uint32_t(run_snaps[k].size());
      for (uint32_t si = 0; si < run_snaps[k].size(); ++si) q().snap_at[si] = run_snaps[k][si];
    }
  // where each run's last part is: its last row in the pass
  std::vector<uint32_t> last_at(K);
  for (const Part& t : parts) last_at[t.k] = t.row0 + t.rows - 1;
  for (uint32_t j = 0; j < parts.size(); ++j) {   // the head's Control as the run's last part left it
    if (!q().mtp) break;
    use(runs[parts[j].k].slot);
    hctl()->pos = mp[j].hctl->pos;
    hctl()->n_active = mp[j].hctl->n_active;
  }
  for (uint32_t k = 0; k < K; ++k) {
    const PrefillRunIn& r = runs[k];
    use(r.slot);
    if (q().ple) q().ple->note(base[k], r.ids, r.n);
    if (r.last) {
      pass_heads_.push_back({r.slot, last_at[k], base[k] + r.n});
    } else {
      stage_control()->pos = base[k] + r.n;
    }
  }
  if (pass_heads_.empty() && D.lend) D.lend->fill();   // no head reads the scratch: lend it to the tier
}

void Qwen4ExpEngine::prefill_head(uint32_t slot) {
  const auto it = std::find_if(pass_heads_.begin(), pass_heads_.end(), [&](const PassHead& h) { return h.slot == slot; });
  require(it != pass_heads_.end(), "slot " + std::to_string(slot) + " has no ending run in the last pass");
  const PassHead h = *it;
  pass_heads_.erase(it);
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
  const std::unique_lock alone(run_mu_);
  Qwen4ExpPrefillState& P = *pf_;
  Qwen4ExpPrefillState::Dev& D = *P.dev;
  stage_control()->pos = h.end - 1;
  stage_control()->n_active = 1;
  // with the MTP head its pass left the run's last R row in the head's hh row 0
  const void* R_last = q().mtp ? q().mtp->hh_row(0) : nullptr;
  Qwen4ExpBuffers& hb = stage_buffers();
  stage_imm().copy(hb.control.ptr(), stage_control(), sizeof(Control));
  try {
    runtime::qwen4exp::prefill_head(D.cx, D.kc, D.s, model_, model_.parts[0], hb, h.row, R_last);
  } catch (...) {
    q().broken = true;
    throw;
  }
  if (!D.cx.wait_for(P.timeout_ns))
    fail("request " + std::to_string(slot) + "'s prefill head did not finish within " +
         std::to_string(opt_.prefill_timeout_ms) + " ms");
  stage_imm().copy(stage_control(), hb.control.ptr(), sizeof(Control));
  if (pass_heads_.empty() && D.lend) D.lend->fill();
}

}  // namespace runtime::qwen4exp
