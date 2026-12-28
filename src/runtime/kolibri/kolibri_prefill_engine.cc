// KolibriEngine::prefill and its accessors - the only KolibriEngine members not compiled into
// b70_kolibri_runtime (kolibri_engine.h says why).
//
// Each chunk is the walk (kolibri_prefill.cc) on the prefill Context's immediate list, then a wait bounded by
// PipelineOptions::prefill_timeout_ms (a chunk past it throws and marks the engine until reset()).
#include <algorithm>
#include <cstring>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "kernels/kernels.h"
#include "kernels/kolibri_kernels.h"
#include "runtime/control.h"
#include "runtime/kolibri/kolibri_engine.h"
#include "runtime/kolibri/kolibri_prefill.h"
#include "runtime/kolibri/kolibri_sizes.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/prefill_chunks.h"

namespace runtime::kolibri {

struct KolibriPrefillState {
  prefill::Context cx;
  prefill::KernelCache kc;
  KolibriPrefillScratch s;
  std::unique_ptr<l0::Mem> tap;   // debug_tap only: [layers][kPfC][hidden] bf16, the last chunk's
  uint64_t timeout_ns = 0;
  KolibriPrefillState(l0::Context& c, const model::Kolibri1Desc& d) : cx(c), kc(c), s(c, d) {}
  ~KolibriPrefillState() {   // never free a scratch under a running list
    try {
      cx.wait_for(timeout_ns);
    } catch (...) {
    }
  }
  // reset()'s hook: true when the list is idle.
  bool settle() { return cx.wait_for(timeout_ns); }
};

namespace {
void destroy_prefill(KolibriPrefillState* p) { delete p; }
void require(bool ok, const std::string& what) {
  if (!ok) throw std::runtime_error("runtime::kolibri::KolibriEngine::prefill: " + what);
}
}  // namespace

void KolibriEngine::prepare_prefill() {
  if (pf_) return;
  const model::Kolibri1Desc& d = model_.desc;
  // A missing binary is named here, before anything is allocated or appended (the decode capture's
  // rule); the head's binaries are decode's, which the capture already checked.
  for (const std::string& v : kernels::kolibri::prefill_variants(d.attn))
    require(std::ifstream(kernels::path(v)).good(),
            v + " is not compiled (" + kernels::path(v) + "): build with B70_KOLIBRI=ON");
  auto* ps = new KolibriPrefillState(stage_ctx(), d);
  pf_ = std::unique_ptr<KolibriPrefillState, void (*)(KolibriPrefillState*)>(ps, &destroy_prefill);
  ps->timeout_ns = uint64_t(opt_.prefill_timeout_ms) * 1000000ull;
  if (tap_)   // debug_tap: the prefill's per-layer rows too (outside the plan, as a diagnostic)
    ps->tap = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Device, size_t(d.layers) * kPfC * d.hidden * 2);
  pf_bytes_ = ps->s.bytes();
  require(pf_bytes_ == prefill_sizes(d).total(), "the prefill scratch is not prefill_sizes()'s");
  pf_settle_ = [ps] { return ps->settle(); };
}

size_t KolibriEngine::prefill_launches() const { return pf_ ? pf_->cx.launches() : 0; }

std::vector<uint32_t> KolibriEngine::read_prefill_routes() {
  require(bool(pf_), "read_prefill_routes before the first prefill");
  const model::Kolibri1Desc& d = model_.desc;
  std::vector<uint32_t> v(prefill_sizes(d).routes / 4);
  require(pf_->cx.wait_for(pf_->timeout_ns), "the prefill list is still running");
  stage_imm().copy(v.data(), pf_->s.routes.ptr(), v.size() * 4);
  return v;
}

std::vector<uint16_t> KolibriEngine::read_prefill_tap() {
  require(bool(pf_), "read_prefill_tap before the first prefill");
  require(bool(pf_->tap), "read_prefill_tap: constructed without debug_tap");
  const model::Kolibri1Desc& d = model_.desc;
  std::vector<uint16_t> v(size_t(d.layers) * kPfC * d.hidden);
  require(pf_->cx.wait_for(pf_->timeout_ns), "the prefill list is still running");
  stage_imm().copy(v.data(), pf_->tap->ptr(), v.size() * 2);
  return v;
}

void KolibriEngine::prefill(const std::vector<uint32_t>& ids, uint32_t chunk) {
  const model::Kolibri1Desc& d = model_.desc;
  if (broken_) throw std::runtime_error("runtime::kolibri::KolibriEngine: a prefill failed earlier in this session; reset() first");
  require(!ids.empty(), "no ids");
  if (chunk == 0) chunk = kPfC;
  require(chunk <= kPfC, "chunk " + std::to_string(chunk) + " exceeds kPfC " + std::to_string(kPfC));
  for (uint32_t id : ids)
    require(id < d.vocab, "id " + std::to_string(id) + " is outside the vocabulary (" + std::to_string(d.vocab) +
                              " rows) - pf_embed_gather has no debug_flag channel, so the host is the only bound");
  const uint32_t base = stage_control()->pos;
  require(size_t(base) + ids.size() <= max_len_,
          "pos " + std::to_string(base) + " + " + std::to_string(ids.size()) + " ids exceeds max_len " +
              std::to_string(max_len_) + " - the full layers' KV and the RoPE table stop there");

  prepare_prefill();
  KolibriPrefillState& P = *pf_;
  const uint64_t tmo = P.timeout_ns;
  verify_k_ = kNoVerify;   // Kolibri DSpark: the head writes the decode scratch's row
  logits_row_ = -1;
  // Kolibri DSpark: with a drafter every chunk stages its tap rows inside the drafter's window (drafter_prefill_r0) into the
  // staging and projects them after the chunk, before the block hook (so a snapshot at a block end carries the ring of the
  // window before it).
  if (drafter_) {
    const size_t bytes = prefill_taps_bytes(drafter_->window(), uint32_t(drafter_->tap_layers().size()), d.hidden);
    if (!pf_taps_ || pf_taps_->size() != bytes)
      pf_taps_ = std::make_unique<l0::Mem>(stage_ctx(), l0::MemKind::Device, bytes);
  }
  const uint32_t end_pos = base + uint32_t(ids.size());
  PrefillTaps dtaps;   // this chunk's (r0 set per chunk)
  if (drafter_) {
    dtaps.dst = pf_taps_->ptr();
    dtaps.layers = &drafter_->tap_layers();
  }
  const auto set_ctl = [&](uint32_t pos, uint32_t n) {
    stage_control()->pos = pos;
    stage_control()->n_active = n;
  };
  const auto wait = [&](const char* what) {
    if (!P.cx.wait_for(tmo))
      fail(std::string("the prefill list did not finish within ") + std::to_string(opt_.prefill_timeout_ms) + " ms (" +
           what + ")");
  };

  // prefix cache: with a block hook every chunk ends at a block end or at the prompt end -
  // Engine::prefill's rule, one shared function - so each completed block is a storable one.
  const bool hooked = static_cast<bool>(block_hook_);
  uint32_t C = 0;
  for (size_t off = 0; off < ids.size(); off += C) {
    C = prefill_chunk_rows(base + uint32_t(off), ids.size() - off, chunk, hooked, kBlock, false, 0, /*grid=*/false);
    const uint32_t pos = base + uint32_t(off);
    if (drafter_) dtaps.r0 = drafter_prefill_r0(pos, C, end_pos, drafter_->window(), hooked, kBlock);
    wait("before a chunk");   // before touching the ids buffer or the Control block
    std::memcpy(P.s.ids.ptr(), ids.data() + off, size_t(C) * 4);
    set_ctl(pos, C);
    prefill_chunk(P.cx, P.kc, P.s, model_.part, d, stage_buffers(), pos, C, P.tap.get(), tap_at_,
                  drafter_ ? &dtaps : nullptr);
    wait("a chunk");
    const uint32_t end = pos + C;
    // Kolibri DSpark: the chunk's staged tap rows through the drafter's projection (the card idle: waited above).
    if (drafter_ && dtaps.r0 < C) drafter_project_staged(pos + dtaps.r0, C - dtaps.r0);
    if (hooked && off + C < ids.size() && end % kBlock == 0) {
      // A mid-prompt block end: the KV holds exactly [0, end); say so in the Control before the hook
      // runs, so a hook that throws leaves pos matching the chunks written.
      set_ctl(end, 0);
      block_hook_(end, true);
    }
  }

  // The tail: pos = base + L - 1 and n_active = 1 make argmax_stage2 leave pos = base + L
  // and the first generated id in cur_token[0]; `C - 1` is the last chunk's last row.
  set_ctl(base + uint32_t(ids.size()) - 1, 1);
  prefill_head(P.cx, P.kc, P.s, model_.part, d, stage_buffers(), C - 1);
  wait("the head");
  if (hooked) {   // the prompt end, the first generated id in cur_token
    const uint32_t end = base + uint32_t(ids.size());
    block_hook_(end, end % kBlock == 0);
  }
}

// Kolibri DSpark: the staged rows [n][taps][hidden] (pf_taps_) at positions pos .. pos + n - 1 through the
// drafter's projection, 8 a replay (no projection at prefill width is built).
void KolibriEngine::drafter_project_staged(uint32_t pos, uint32_t n) {
  const size_t row = drafter_->tap_layers().size() * size_t(model_.desc.hidden) * 2;
  require(pf_taps_ && pf_taps_->size() >= size_t(n) * row,
          "the drafter's prefill staging holds fewer than " + std::to_string(n) + " rows");
  for (uint32_t r = 0; r < n; r += kVerifyRows) {
    const uint32_t g = std::min<uint32_t>(kVerifyRows, n - r);
    stage_imm().copy(drafter_->taps().ptr(), static_cast<const uint8_t*>(pf_taps_->ptr()) + size_t(r) * row,
                         size_t(g) * row);
    replay_aux(drafter_->projection(pos + r, g));
  }
}

}  // namespace runtime::kolibri
