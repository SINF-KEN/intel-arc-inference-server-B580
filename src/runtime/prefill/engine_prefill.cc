// `Engine::prefill` and its two accessors -- the ONLY members of
// `runtime::Engine` that are not compiled into `b70_runtime`.
//
// **Why they live here.** `b70_runtime` is linked by every decode binary and
// every decode test; `Engine::prefill` calls into `runtime::prefill::Context` and the
// prefill walk. Defining it in this archive keeps the split exact: a target that never
// calls `prefill()` links what it always linked.
// The member declarations stay in `runtime/engine.h`; only the definitions move.
#include <algorithm>
#include <cstdio>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "model/model_desc.h"
#include "model/qwen35.h"
#include "runtime/control.h"
#include "runtime/engine.h"
#include "runtime/prefill_chunks.h"
#include "runtime/prefill/attn.h"
#include "runtime/prefill/backend.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/gdn.h"
#include "runtime/prefill/int8.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill/linear_l0.h"
#include "runtime/prefill/profile.h"
#include "runtime/prefill/step.h"
#include "runtime/tap_staging.h"

namespace runtime {

struct PrefillEngine {
  prefill::Context cx;
  prefill::KernelCache kc;
  // int8 state (signs, per-linear column scales, int8 scratch), created on the
  // first l0-int8 prefill. Declared before `chunks`: recordings that name its buffers are
  // destroyed first.
  std::unique_ptr<prefill::Int8State> int8;
  // host USM: a pass's Controls of the rows up to a snapshot point, the walk's and the head's a run (lazy)
  std::unique_ptr<l0::Mem> snap_ctl;
  explicit PrefillEngine(l0::Context& c) : cx(c), kc(c) {}
};

namespace {
void destroy_prefill(PrefillEngine* p) { delete p; }
}  // namespace

size_t Engine::prefill_launches() const { return pfx_ ? pfx_->cx.launches() : 0; }

PrefillBackend Engine::prefill_backend() const {
  return pf_backend_ ? *pf_backend_ : prefill::default_prefill_backend();
}

uint32_t Engine::prefill_chunk_cap() const {
  if (pf_) return pf_->chunk_cap();   // sized once: the cap the buffers have
  return pf_chunk_cap_ ? *pf_chunk_cap_ : default_prefill_chunk_cap();
}

void Engine::set_prefill_chunk_cap(uint32_t cap) {
  check_prefill_chunk_cap(*model_.desc, cap);
  if (pf_ && pf_->chunk_cap() != cap)
    throw std::logic_error("runtime::Engine::set_prefill_chunk_cap: the prefill scratch already holds " +
                           std::to_string(pf_->chunk_cap()) + "-row chunks; set the cap (" +
                           std::to_string(cap) + ") before prepare_prefill()");
  pf_chunk_cap_ = cap;
}

MemoryComponents Engine::memory_use() const {
  // every allocation of the engine is in a paired buffers struct (none of its own members is one).
  static_assert(gs::buffers_problem<l0::Mem, Engine>().empty(), gs::buffers_problem<l0::Mem, Engine>());
  MemoryComponents c;
  c.model = model_.report.total();
  c.kv = persist_.kv_k.size() + persist_.kv_v.size();
  // the MTP head's buffers (its KV, the GDN slots, hh/dh, draft logits) count as
  // decode state; the head's weights are in `model` (LoadReport::mtp_bytes). So do
  // the further sequence slots' (SlotBuffers; their MTP part is in MtpBuffers already).
  c.decode_state = persist_.bytes() - c.kv + decode_scratch_.bytes() +
                   (mtp_ ? mtp_->bytes() : 0) + (pf_own_.mtp_hid ? pf_own_.mtp_hid->size() : 0) +
                   (slot_bufs_ ? slot_bufs_->bytes() : 0);
  // Engine's own allocations (EngineBuffers) are decode state - drafter verify slots, the
  // deferred GDN rows and deep chain scratch, and the debug tap (which this sum left out before). A drafter's prefill
  // tap staging is prefill scratch, and the drafter itself (weights, ring, taps, scratch) its own term.
  c.decode_state += own_.bytes();
  // EnginePrefillSizes by name: the plan puts the head's hidden rows in decode state and the tap staging in prefill
  // scratch (MemoryPlan::mtp_hidden, drafter_taps).
  c.prefill_scratch = (pf_ ? pf_->bytes() + pf_->lazy_bytes() + pf_->resident_bytes() : 0) + (pf_own_.df_taps ? pf_own_.df_taps->size() : 0) +
                      (pf_own_.head_rows ? pf_own_.head_rows->size() : 0);
  c.drafter = drafter_ ? drafter_->bytes() : 0;
  c.int8 = pfx_ && pfx_->int8 ? pfx_->int8->bytes() + pfx_->int8->resident_bytes() : 0;
  return c;
}

std::string Engine::memory_line() const {
  return format_memory("memory", memory_use(), ctx_.memory_bytes());
}

void Engine::prepare_prefill() {
  // Both allocations are lazy: a decode-only Engine holds neither.
  // every per-chunk buffer at the session's chunk cap (checked against the model).
  const uint32_t cap = prefill_chunk_cap();
  check_prefill_chunk_cap(*model_.desc, cap);
  // Int8's widening scratch at the longest slot (one sequence prefills at a time; runtime::plan_pool).
  uint32_t longest = 0;
  for (uint32_t q = 0; q < slots(); ++q) longest = std::max(longest, slot_len(q));
  if (!pf_) pf_.reset(new PrefillScratch(ctx_, buffers_.max_len, *model_.desc, cap, longest));
  if (model_.mrope && !pf_media_)   // a vision tower: every chunk's rotary positions (the _MR writers' last argument)
    pf_media_ = std::make_unique<prefill::MediaStage>(ctx_, pf_->chunk_cap(), model_.desc->hidden);
  if (kv_cache() == KvCache::Int8) pf_->kv8_raw_buffer();
  if (prefill::flash_fold_heads(*model_.desc)) pf_->pf_split_buffer();   // the split flash's partials
  // without the MTP head, a prompt pass's ending runs keep their normed rows here (prefill_runs; the plan counts it)
  if (!mtp_ && !pf_own_.head_rows)
    pf_own_.head_rows = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device,
                                                  engine_prefill_sizes(*model_.desc, cap, false, 0).head_rows);
  if (!pfx_)
    pfx_ = std::unique_ptr<PrefillEngine, void (*)(PrefillEngine*)>(new PrefillEngine(ctx_),
                                                                    &destroy_prefill);
  // the a||b B slabs (Qwen3.8 one card), once, outside any chunk (counted by the memory plan).
  prefill::make_route_slabs(pfx_->cx, pfx_->kc, *pf_, model_, 0, model_.desc->layers);
  pfx_->kc.silu_table(pfx_->cx);   // the gate||up epilogues' SiLU table, written once outside any chunk
  const bool i8 = prefill_backend() == PrefillBackend::L0Int8;
  if (i8) {
    if (!pfx_->int8)   // the largest int4 K the h8 walk runs: down's
      pfx_->int8 = std::make_unique<prefill::Int8State>(ctx_, prefill_int8_max_k(*model_.desc), pf_->chunk_cap(), true);
    // Every h8 linear's rotated column scales, outside any chunk and
    // any recording: cached by weight, so after the first call this loop only
    // looks them up, and no recorded list ever holds the host finish of
    // pf_colmax_rot.
    // Not a||b: prefill runs it in bf16 (the dense GEMM, or pf_ab_proj on a tensor-parallel card) on every backend,
    // over the checkpoint's bf16 weight or an int4 a||b's bf16 copy - never through h8.
    for (const auto& [key, w] : model_.linears)
      if (key.second != model::LinearId::LmHead && key.second != model::LinearId::AB &&
          w.kind == model::WeightKind::Int4)
        pfx_->int8->scales(pfx_->cx, pfx_->kc, w);
  }
  // the linears' slabs held in the memory the plan leaves free, layer by layer while they fit (the planned context
  // unchanged), once a session: l0-int8 every linear's int8 slabs, l0 the mixer linears' bf16 slabs
  if (pf_resident_made_ || pf_resident_budget_ == 0) return;
  pf_resident_made_ = true;
  size_t left = pf_resident_budget_;
  for (const auto& [key, w] : model_.linears) {
    const model::LinearId id = key.second;
    if (id == model::LinearId::LmHead || id == model::LinearId::AB || w.kind != model::WeightKind::Int4) continue;
    if (!i8 && (id == model::LinearId::GateUp || id == model::LinearId::Down)) continue;
    const size_t b = i8 ? prefill::Int8State::resident_bytes(w.shape) : size_t(w.shape.K) * w.shape.N * 2;
    if (b > left) break;
    left -= b;
    if (i8)
      pfx_->int8->make_resident(pfx_->cx, pfx_->kc, w);
    else
      prefill::make_resident_l0(pfx_->cx, pfx_->kc, *pf_, w);
  }
  pfx_->cx.wait();
  pf_resident_bytes_ = pf_resident_budget_ - left;
}

void Engine::drafter_project_staged(uint32_t pos, uint32_t n, uint32_t row0) {
  const size_t row = drafter_->tap_layers().size() * size_t(model_.desc->hidden) * 2;
  const uint8_t* const taps = pf_own_.df_taps->as<uint8_t>() + size_t(row0) * row;
  if (drafter_->project_wide(pfx_->cx, pfx_->kc, *pf_, taps, pos, n)) {
    prefill::timed_wait(pfx_->cx, prefill::Phase::kDraftProj);   // the ring's rows have landed: a block hook's
                                                                  // snapshot, the next draft
    return;
  }
  for (uint32_t r = 0; r < n; r += 8) {
    const uint32_t g = std::min<uint32_t>(8, n - r);
    imm_.copy(drafter_->taps().ptr(), taps + size_t(r) * row, size_t(g) * row);
    replay_aux(drafter_->projection(pos + r, g));
  }
}

void Engine::prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
  if (ids.empty()) throw std::runtime_error("runtime::Engine::prefill: no ids");
  const uint32_t cap = prefill_chunk_cap();
  if (chunk == 0) chunk = cap;
  if (chunk > cap)
    throw std::runtime_error("runtime::Engine::prefill: chunk " + std::to_string(chunk) +
                             " exceeds the session's prefill chunk cap " + std::to_string(cap) +
                             " (set_prefill_chunk_cap: 2048 to 16384)");
  for (uint32_t id : ids)
    if (id >= model::Qwen35::kVocab)
      throw std::runtime_error(
          "runtime::Engine::prefill: id " + std::to_string(id) +
          " is outside the vocabulary (" + std::to_string(model::Qwen35::kVocab) +
          " rows) -- pf_embed_gather has no debug_flag channel, so the host is the only bound");
  draft_end();
  flush_projection();
  const uint32_t base = control_->pos;
  if (size_t(base) + ids.size() > size_t(max_len()))
    throw std::runtime_error(
        "runtime::Engine::prefill: pos " + std::to_string(base) + " + " +
        std::to_string(ids.size()) + " ids exceeds max_len " +
        std::to_string(max_len()) +
        " -- the KV cache and the RoPE table stop there. Start a new session with reset(), or"
        " load the model and the engine with a larger max_len.");
  // a prompt that ends its media: the steps after it rope their token at p + shift, so the prompt's last tokens must be
  // text after the last image (the chat template's assistant turn)
  const PromptMedia* const pm = media();
  if (const uint32_t end = base + uint32_t(ids.size());
      pm && end >= pm->pos.size() && !qwen4exp::media_decodable(pm, end, end, model_.desc->hidden))
    throw std::runtime_error(
        "runtime::Engine::prefill: the prompt ends inside an image's tokens: end it with text (the chat template's "
        "assistant turn)");
  need_pages(cur_, kv_write_from(cur_), base + uint32_t(ids.size()), "prefill");   // before a chunk writes

  prepare_prefill();

  const PrefillBackend backend = prefill_backend();

  prefill::Int8State* q = backend == PrefillBackend::L0Int8 ? pfx_->int8.get() : nullptr;
  // an int8 cache is written and read by the flash path's kv8 twins only; refuse
  // the composed path here, before a chunk writes anything.
  if (persist_.kv_lay.form == KvCache::Int8) prefill::require_kv8_path(backend);

  // With a block hook every chunk ends at a block end or at the prompt
  // end, so each completed block is a storable one; without one, uniform chunks.
  const bool hooked = static_cast<bool>(block_hook_);
  // with the MTP head, every chunk also fills the head's KV (step_mtp_kv), which
  // needs the chunk's post-final-norm hidden rows and h_{pos-1} (MtpBuffers::hh row 0).
  // The prefill GDN path reads slot 0 directly, so a live slot left by a commit is
  // copied there first.
  uint16_t* hid = nullptr;
  // with a drafter, slot 0 holds the state the prefill GDN path reads and writes, and every chunk taps
  // its rows inside the drafter's window of this call's end (the positions its ring reads back) into the staging,
  // projected after the chunk (drafter_project_staged). Positions before this call keep the ring's own rows (the
  // session's, or a restored snapshot's: save_state / load_state carry the ring) unless rows of this call are left out.
  // A mid-call block end's snapshot (the block hook below) holds the ring as it stands there: its window's positions
  // that are not inside this call's last window() have not been projected yet - lower acceptance after a restore
  // there followed by a tail shorter than the window, never a different output.
  std::vector<std::vector<uint32_t>> df_sites;
  uint32_t df_from = 0;   // the first position tapped
  if (drafter_) {
    df_sites = tap_sites(*model_.desc, drafter_->tap_layers());
    if (!df_sites.back().empty())
      throw std::runtime_error("runtime::Engine::prefill: the drafter taps the last layer's output, whose fold "
                               "prefill runs for the last row only - not built (no published drafter does)");
    mtp_normalise_live();
    seq().verify_k = kNoVerify;
    if (!pf_own_.df_taps)
      pf_own_.df_taps = std::make_unique<l0::Mem>(
          ctx_, l0::MemKind::Device,
          engine_prefill_sizes(*model_.desc, pf_->chunk_cap(), false, uint32_t(drafter_->tap_layers().size())).df_taps);
    df_from = staged_taps(base, uint32_t(ids.size()), 0, 0, drafter_->window()).from;
    if (df_from != base) drafter_->reset(imm_);
  }
  if (mtp_) {
    mtp_normalise_live();
    seq().verify_k = kNoVerify;
    if (!pf_own_.mtp_hid)
      pf_own_.mtp_hid = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device,
                                                  engine_prefill_sizes(*model_.desc, pf_->chunk_cap(), true, 0).mtp_hid);
    hid = pf_own_.mtp_hid->as<uint16_t>();
  }
  const size_t hid_row = size_t(model_.desc->hidden) * 2;
  // the selected slot's state, ring and KV range (slot 0 of a one-slot engine: the buffers' own, unchanged).
  const Seq& sq = seq();
  prefill::PrefillSlot pslot;
  pslot.gdn_state = sq.state0;
  pslot.conv_ring = sq.ring;
  pslot.kv_base = sq.base;
  pslot.pages = sq.bind.pages;   // several slots' KV is paged
  if (pool_) pslot.positions = layout_.total();   // the sequences' table regions
  const prefill::PrefillSlot* slot = slots() > 1 ? &pslot : nullptr;
  // the copies a mid-prompt hook leaves on the copy engine end before this call returns or throws.
  struct SnapDrain {
    const Engine& e;
    ~SnapDrain() {
      try {
        e.snap_wait();
      } catch (...) {
      }
    }
  } snap_drain{*this};
  uint32_t C = 0;
  // the grid point only where its tail rounds as a cold run
  const bool grid = prefill::prefill_grid(backend);
  for (size_t off = 0; off < ids.size(); off += C) {
    C = prefill_chunk_rows(base + uint32_t(off), ids.size() - off, chunk, hooked, kBlock, /*wide_stride=*/true,
                           /*tail=*/0, grid);
    pfx_->cx.wait();                       // before touching `ids` or `Control`
    std::memcpy(pf_->ids.ptr(), ids.data() + off, size_t(C) * 4);
    control_->pos = base + uint32_t(off);
    control_->n_active = C;
    note_kv(base + uint32_t(off) + C);   // before the chunk writes, so a throw leaves it counted
    prefill::ChunkMedia chunk_media;   // with a vision tower, the chunk's positions (a text request's: the index)
    if (pf_media_) {
      pf_media_->begin();
      chunk_media = pf_media_->stage(pm, base + uint32_t(off), C);
      pf_media_->upload(pfx_->cx);
    }
    if (mtp_) {
      // the head keeps index positions (its writers are the plain binaries, whatever the request's images shift): it
      // only proposes drafts the target verifies
      const uint32_t pos = base + uint32_t(off);
      hctl_->pos = pos == 0 ? 0 : pos - 1;
      hctl_->n_active = prefill::mtp_kv_rows(pos, C);
      imm_.copy(hid, sq.hh, hid_row);   // h_{pos-1} into row 0
    }
    // this chunk's rows from df_from on (r0 = C: none).
    const uint32_t cpos = base + uint32_t(off);
    prefill::PrefillTaps df_taps;
    if (drafter_) {
      df_taps.dst = pf_own_.df_taps->ptr();
      df_taps.sites = &df_sites;
      df_taps.n_taps = uint32_t(drafter_->tap_layers().size());
      df_taps.r0 = df_from > cpos ? std::min(df_from - cpos, C) : 0;
    }
    prefill::step_chunk(pfx_->cx, pfx_->kc, *pf_, model_, buffers_.max_len, control_,
                      base + uint32_t(off), C, persist_.gdn_state, persist_.conv_ring,
                      persist_.kv_k, persist_.kv_v, persist_.kv_lay, backend, q,
                      drafter_ ? &df_taps : nullptr, slot, pf_media_ ? &chunk_media : nullptr);
    if (mtp_)
      prefill::step_mtp_kv(pfx_->cx, pfx_->kc, *pf_, model_, hctl_, base + uint32_t(off), C, hid,
                           mtp_->kv_lay.at_base(mtp_->kv_lay.layer(mtp_->kv_k.ptr(), mtp_->kv_v.ptr(), 0),
                                                pslot.pages ? 0 : sq.base),
                           pslot.pages);
    pfx_->cx.wait();                       // the chunk's state has landed
    if (drafter_ && df_taps.r0 < C) drafter_project_staged(cpos + df_taps.r0, C - df_taps.r0);
    if (mtp_)   // h_{end-1}: the next chunk's row 0, a snapshot's hidden, the first draft's h
      imm_.copy(sq.hh, reinterpret_cast<uint8_t*>(hid) + size_t(C) * hid_row, hid_row);
    const uint32_t end = base + uint32_t(off) + C;
    if (hooked && off + C < ids.size() && prefill_hook_point(end, base + ids.size(), kBlock, grid)) {
      // Mid-prompt block end or the prompt's grid point: the state is exactly at `end`; say so in Control before
      // the hook runs, so a hook that throws leaves pos matching the chunks written.
      control_->pos = end;
      control_->n_active = 0;
      snap_wait();   // the previous hook's copies, whose staging this one reuses
      snap_async_ = true;
      try {
        block_hook_(end, end % kBlock == 0);
      } catch (...) {
        snap_async_ = false;
        throw;
      }
      snap_async_ = false;
    }
  }

  // The tail: pos = base + L - 1 and n_active = 1 make `argmax_stage2` leave
  // pos = base + L and cur_token[0] = the first generated id. `last` is the last
  // row of the last chunk (C rows).
  const uint32_t last = C - 1;
  control_->pos = base + uint32_t(ids.size()) - 1;
  control_->n_active = 1;
  prefill::step_head(pfx_->cx, pfx_->kc, *pf_, model_, control_, last,
                     mtp_ ? reinterpret_cast<uint8_t*>(hid) + size_t(C) * hid_row : nullptr);
  pfx_->cx.wait();
  snap_wait();   // the last mid-prompt hook's copies ran beside the last chunk; this hook's are blocking
  if (hooked) {
    const uint32_t end = base + uint32_t(ids.size());
    block_hook_(end, end % kBlock == 0);
  }
}

void Engine::prefill_runs(std::span<const PrefillRunIn> runs) {
  auto fail = [](const std::string& what) { throw std::runtime_error("runtime::Engine::prefill_runs: " + what); };
  if (block_hook_) fail("a block hook is set (each run ends at its snapshot point; the caller stores after the call)");
  draft_end();
  const uint32_t cap = prefill_chunk_cap();
  // Per run, what prefill() checks before its first chunk, on the run's slot: every run before any takes pages, so a
  // refused call holds none.
  std::vector<uint32_t> base(runs.size()), row0(runs.size());
  std::vector<CallRun> in;
  for (const PrefillRunIn& r : runs) {
    if (r.slot < slots()) select(r.slot);
    in.push_back({r.slot, control_->pos, r.n, r.snap});
  }
  if (const std::string why = call_error(in, call_rules(slots(), cap), max_len()); !why.empty()) fail(why);
  uint32_t rows = 0;
  for (size_t k = 0; k < runs.size(); ++k) {
    const PrefillRunIn& r = runs[k];
    for (uint32_t i = 0; i < r.n; ++i)
      if (r.ids[i] >= model::Qwen35::kVocab)
        fail("id " + std::to_string(r.ids[i]) + " is outside the vocabulary");
    select(r.slot);
    flush_projection();
    base[k] = control_->pos;
    if (const uint32_t end = base[k] + r.n; media() && end >= media()->pos.size() &&
                                            !qwen4exp::media_decodable(media(), end, end, model_.desc->hidden))
      fail("slot " + std::to_string(r.slot) + "'s prompt ends inside an image's tokens");
    seq().snapped = seq().snap_view = false;
    row0[k] = rows;
    rows += r.n;
  }
  for (size_t k = 0; k < runs.size(); ++k) {   // each run's pages before the pass writes
    select(runs[k].slot);
    need_pages(cur_, kv_write_from(cur_), base[k] + runs[k].n, "prefill");
  }

  prepare_prefill();
  const PrefillBackend backend = prefill_backend();
  prefill::Int8State* q = backend == PrefillBackend::L0Int8 ? pfx_->int8.get() : nullptr;
  if (persist_.kv_lay.form == KvCache::Int8) prefill::require_kv8_path(backend);
  const size_t hid_row = size_t(model_.desc->hidden) * 2;
  std::vector<std::vector<uint32_t>> df_sites;
  if (drafter_) {
    df_sites = tap_sites(*model_.desc, drafter_->tap_layers());
    if (!df_sites.back().empty()) fail("the drafter taps the last layer's output - not built");
    if (!pf_own_.df_taps)
      pf_own_.df_taps = std::make_unique<l0::Mem>(
          ctx_, l0::MemKind::Device,
          engine_prefill_sizes(*model_.desc, pf_->chunk_cap(), false, uint32_t(drafter_->tap_layers().size())).df_taps);
  }
  // the pass's parts: a run, or its rows up to its snapshot point and those behind it
  using Part = prefill::PassPart;
  const std::vector<Part> parts = prefill::pass_parts(runs, std::span<const uint32_t>(base));
  std::vector<uint32_t> last_at(runs.size());   // each run's last part
  for (uint32_t j = 0; j < parts.size(); ++j) last_at[parts[j].k] = j;
  // the MTP head's hidden rows: part j's region from row row0 + j (its row 0 h_{pos-1}); without the head, the
  // ending runs' normed head rows.
  uint8_t* hid = nullptr;
  if (mtp_) {
    if (!pf_own_.mtp_hid)
      pf_own_.mtp_hid = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Device,
                                                  engine_prefill_sizes(*model_.desc, pf_->chunk_cap(), true, 0).mtp_hid);
    hid = pf_own_.mtp_hid->as<uint8_t>();
  }
  auto hid_of = [&](size_t j) { return reinterpret_cast<uint16_t*>(hid + (size_t(parts[j].row0) + j) * hid_row); };
  for (const PrefillRunIn& r : runs) {
    select(r.slot);
    if (drafter_ || mtp_) {
      mtp_normalise_live();
      seq().verify_k = kNoVerify;
    }
  }

  // Each run's ids at its rows, its Control (and the head's) at its positions, its state, KV and taps.
  pfx_->cx.wait();   // before touching the ids or a Control
  std::vector<prefill::PrefillSlot> pslot(runs.size());
  std::vector<prefill::PrefillTaps> ptaps(parts.size());
  std::vector<prefill::PassRun> pass;
  std::vector<prefill::ChunkMedia> pmedia(parts.size());   // with a vision tower each part's, staged back to back
  std::vector<uint32_t> df_r0(runs.size(), 0);
  std::vector<Control*> hctl(parts.size(), nullptr);
  std::vector<uint8_t*> image(runs.size(), nullptr);   // the slot's image of the state at its run's snapshot point
  std::vector<std::function<void(uint32_t)>> state_at(runs.size());
  if (pf_media_) pf_media_->begin();
  for (size_t k = 0; k < runs.size(); ++k) {
    const PrefillRunIn& r = runs[k];
    select(r.slot);
    std::memcpy(pf_->ids.as<uint32_t>() + row0[k], r.ids, size_t(r.n) * 4);
    note_kv(base[k] + r.n);   // before the pass writes, so a throw leaves it counted
    const Seq& sq = seq();
    if (r.snap != 0) {
      image[k] = snap_image();
      state_at[k] = [this, to = image[k], state = sq.state0, ring = sq.ring](uint32_t gdn) {
        const size_t all = persist_.gdn_state.size(), rings = persist_.conv_ring.size(), n = model_.desc->gdn_layers;
        pfx_->cx.copy(to + gdn * (all / n), state + gdn * (all / n), all / n);
        pfx_->cx.copy(to + all + gdn * (rings / n), ring + gdn * (rings / n), rings / n);
      };
    }
    if (mtp_) imm_.copy(hid_of(last_at[k] - (r.snap != 0)), sq.hh, hid_row);   // h_{pos-1} into the run's row 0
    pslot[k].gdn_state = sq.state0;
    pslot[k].conv_ring = sq.ring;
    pslot[k].kv_base = sq.base;
    pslot[k].pages = sq.bind.pages;
    if (pool_) pslot[k].positions = layout_.total();
    if (drafter_) {   // the run's rows inside the drafter's window of its end, staged at its own rows
      df_r0[k] = staged_taps(base[k], r.n, r.snap, r.reach, drafter_->window()).from - base[k];
      if (df_r0[k] != 0) drafter_->reset(imm_);
    }
    for (uint32_t j = last_at[k] - (r.snap != 0); j <= last_at[k]; ++j) {
      const Part& t = parts[j];
      Control* ctl = control_;
      hctl[j] = hctl_;
      if (j != last_at[k]) {   // the rows up to the point have Controls of their own: both parts are in one walk
        if (!pfx_->snap_ctl) {
          pfx_->snap_ctl = std::make_unique<l0::Mem>(ctx_, l0::MemKind::Host, size_t(2) * kMaxPassRuns * sizeof(Control));
          std::memset(pfx_->snap_ctl->ptr(), 0, pfx_->snap_ctl->size());
        }
        ctl = pfx_->snap_ctl->as<Control>() + 2 * k;
        hctl[j] = ctl + 1;
      }
      ctl->pos = t.pos;
      ctl->n_active = t.rows;
      if (mtp_) {
        hctl[j]->pos = t.pos == 0 ? 0 : t.pos - 1;
        hctl[j]->n_active = prefill::mtp_kv_rows(t.pos, t.rows);
      }
      if (pf_media_) pmedia[j] = pf_media_->stage(media(), t.pos, t.rows, t.row0);
      const uint32_t before = t.pos - base[k], r0 = df_r0[k] > before ? df_r0[k] - before : 0;
      if (drafter_) {
        ptaps[j].dst = pf_own_.df_taps->as<uint8_t>() + size_t(t.row0 + r0) * drafter_->tap_layers().size() * hid_row;
        ptaps[j].sites = &df_sites;
        ptaps[j].n_taps = uint32_t(drafter_->tap_layers().size());
        ptaps[j].r0 = r0;
      }
      pass.push_back({t.row0, t.rows, t.pos, ctl, slots() > 1 ? &pslot[k] : nullptr,
                      drafter_ && (r0 < t.rows || r.snap == 0) ? &ptaps[j] : nullptr, pf_media_ ? &pmedia[j] : nullptr,
                      t.to_snap ? &state_at[k] : nullptr});
    }
  }
  if (pf_media_) pf_media_->upload(pfx_->cx);
  prefill::step_pass(pfx_->cx, pfx_->kc, *pf_, model_, buffers_.max_len, pass, persist_.gdn_state,
                     persist_.conv_ring, persist_.kv_k, persist_.kv_v, persist_.kv_lay, backend, q);
  // The ending runs' last rows normed before any run's head pass or projection writes the scratch: the MTP head's
  // norm of every run's rows first, then each run's KV pass on its slot; without the head, each ending run's row.
  if (mtp_) {
    for (size_t j = 0; j < parts.size(); ++j) {
      if (j != 0 && parts[j - 1].k == parts[j].k)   // h_{pos-1}: the last row of the part before it
        pfx_->cx.copy(hid_of(j), reinterpret_cast<const uint8_t*>(hid_of(j - 1)) + size_t(parts[j - 1].rows) * hid_row, hid_row);
      prefill::step_mtp_norm(pfx_->cx, pfx_->kc, *pf_, model_, parts[j].row0, parts[j].rows, hid_of(j));
      if (const Part& t = parts[j]; t.to_snap)
        pfx_->cx.copy(image[t.k] + state_bytes() - hid_row,
                      reinterpret_cast<const uint8_t*>(hid_of(j)) + size_t(t.rows) * hid_row, hid_row);
    }
    for (size_t j = 0; j < parts.size(); ++j) {
      const uint32_t k = parts[j].k;
      const Seq& sq = seqs_[runs[k].slot];
      prefill::step_mtp_kv(pfx_->cx, pfx_->kc, *pf_, model_, hctl[j], parts[j].pos, parts[j].rows, hid_of(j),
                           mtp_->kv_lay.at_base(mtp_->kv_lay.layer(mtp_->kv_k.ptr(), mtp_->kv_v.ptr(), 0),
                                                pslot[k].pages ? 0 : sq.base),
                           pslot[k].pages, pf_->ids.as<uint32_t>() + parts[j].row0, /*normed=*/true);
    }
  } else {
    for (size_t k = 0; k < runs.size(); ++k)
      if (runs[k].last)
        prefill::step_head_norm(pfx_->cx, pfx_->kc, *pf_, model_, row0[k] + runs[k].n - 1,
                                pf_own_.head_rows->as<uint8_t>() + k * hid_row);
  }
  pfx_->cx.wait();   // every run's state has landed
  if (pass_heads_.size() != slots()) pass_heads_.assign(slots(), PassHead{});
  for (size_t k = 0; k < runs.size(); ++k) {
    const PrefillRunIn& r = runs[k];
    select(r.slot);
    uint32_t at = df_r0[k];
    if (drafter_ && image[k]) {   // up to the snapshot point, the ring into its image, then the rest
      const uint32_t to = r.snap - base[k];
      if (at < to) drafter_project_staged(base[k] + at, to - at, row0[k] + at);
      at = std::max(at, to);
      drafter_->save_ring(imm_, image[k] + state_bytes() - drafter_->ring_bytes());
    }
    if (drafter_ && at < r.n) drafter_project_staged(base[k] + at, r.n - at, row0[k] + at);
    seq().snapped = image[k] != nullptr;
    const size_t end_rows = parts[last_at[k]].rows;
    const uint8_t* const last = mtp_ ? reinterpret_cast<const uint8_t*>(hid_of(last_at[k])) + end_rows * hid_row
                                     : pf_own_.head_rows->as<uint8_t>() + k * hid_row;
    if (mtp_) imm_.copy(seq().hh, last, hid_row);   // h_{end-1}: the next chunk's row 0, the first draft's h
    const uint32_t end = base[k] + r.n;
    if (r.last) {
      pass_heads_[r.slot] = PassHead{end, last};
    } else {   // where prefill()'s head leaves the slot
      control_->pos = end;
      control_->n_active = 1;
      pass_heads_[r.slot] = PassHead{};
    }
  }
}

void Engine::prefill_head(uint32_t slot) {
  PassHead& h = pass_heads_.at(slot);
  if (h.row == nullptr)
    throw std::logic_error("runtime::Engine::prefill_head: slot " + std::to_string(slot) +
                           " has no ending run from the last prefill_runs");
  select(slot);
  // prefill()'s tail: pos = end - 1 and n_active = 1, so argmax_stage2 leaves pos = end and the first id.
  control_->pos = h.end - 1;
  control_->n_active = 1;
  prefill::step_head(pfx_->cx, pfx_->kc, *pf_, model_, control_, 0, h.row);
  pfx_->cx.wait();
  h = PassHead{};
}

}  // namespace runtime
