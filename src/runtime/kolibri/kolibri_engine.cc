#include "runtime/kolibri/kolibri_engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <filesystem>
#include <stdexcept>
#include <utility>

#include "runtime/kolibri/kolibri_capture.h"
#include "runtime/kolibri/kolibri_sizes.h"

namespace runtime::kolibri {
namespace {
using Clock = std::chrono::steady_clock;
double ms_since(Clock::time_point t0) { return std::chrono::duration<double, std::milli>(Clock::now() - t0).count(); }
}  // namespace

struct KolibriEngine::Stage {
  Stage(l0::Context& c, const model::Kolibri1Desc& d, uint32_t max_len)
      : ctx(c), buffers(c, d, max_len), queue(c), fence(queue), imm(l0::CmdList::immediate(c)),
        ctl(buffers.control.as<Control>()) {}
  l0::Context& ctx;
  KolibriBuffers buffers;
  l0::Queue queue;
  l0::Fence fence;
  mutable l0::CmdList imm;
  Control* ctl;
  std::optional<CapturedStep> step;
};

l0::Context& KolibriEngine::stage_ctx() const { return st_->ctx; }
KolibriBuffers& KolibriEngine::stage_buffers() const { return st_->buffers; }
Control* KolibriEngine::stage_control() const { return st_->ctl; }
l0::CmdList& KolibriEngine::stage_imm() const { return st_->imm; }

KolibriEngine::KolibriEngine(l0::Context& ctx, loader::KolLoadedModel model, uint32_t max_len, bool debug_tap,
                             const PipelineOptions& opt)
    : KolibriEngine(ctx, std::move(model), max_len, DebugTap{debug_tap, TapAt::LayerOut}, opt) {}

KolibriEngine::KolibriEngine(l0::Context& ctx, loader::KolLoadedModel model, uint32_t max_len, DebugTap tap,
                             const PipelineOptions& opt)
    : model_(std::move(model)), max_len_(max_len), opt_(opt), tap_at_(tap.at) {
  const model::Kolibri1Desc& d = model_.desc;
  if (model_.max_len != max_len)
    throw std::runtime_error("runtime::kolibri::KolibriEngine: the model was loaded with max_len " +
                             std::to_string(model_.max_len) + " but the engine was asked for " + std::to_string(max_len) +
                             " - the RoPE table and the KV are one number");
  st_ = std::make_unique<Stage>(ctx, d, max_len);
  if (tap.on) tap_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, tap_bytes(d));
  st_->step.emplace(build(ctx, model_.part, d, st_->buffers, tap_.get(), tap_at_));
  if (std::filesystem::exists(kernels::path(kernels::kolibri::candidate_variant()))) {
    // the candidate kernels built and launched once here (TopLogits::warm)
    top_ = std::make_unique<TopLogits>(ctx, kernels::kolibri::candidate_variant(), d.vocab, kTopLogits);
    top_->warm(st_->imm, st_->buffers.logits.ptr(), st_->buffers.attn_part.ptr(), st_->buffers.attn_part.size());
  }
  reset();
}

KolibriEngine::~KolibriEngine() = default;

void KolibriEngine::reset() {
  if (pf_settle_ && !pf_settle_())   // no prefill list may still run into the buffers
    throw std::runtime_error("runtime::kolibri::KolibriEngine::reset: a prefill list is still running after " +
                             std::to_string(opt_.prefill_timeout_ms) + " ms");
  st_->buffers.zero(st_->imm);
  if (drafter_) drafter_->reset(st_->imm);   // Kolibri DSpark: a cold drafter
  verify_k_ = kNoVerify;
  logits_row_ = -1;
  broken_ = false;
}

void KolibriEngine::fail(const std::string& what) {
  broken_ = true;
  throw std::runtime_error("runtime::kolibri::KolibriEngine: " + what +
                           ". The session's state is not valid; reset() before the next step");
}

void KolibriEngine::step_once() {
  if (broken_) throw std::runtime_error("runtime::kolibri::KolibriEngine: a prefill failed earlier in this session; reset() first");
  logits_row_ = -1;   // Kolibri DSpark: this step's row is the decode scratch's
  const size_t pos = st_->ctl->pos, n = st_->ctl->n_active;
  if (pos + n > size_t(max_len_))
    throw std::runtime_error("runtime::kolibri::KolibriEngine: pos " + std::to_string(pos) + " + n_active " +
                             std::to_string(n) + " exceeds max_len " + std::to_string(max_len_) +
                             " - the full layers' KV and the RoPE table stop there");
  st_->queue.execute(st_->step->list, &st_->fence);
  st_->fence.wait();
}

void KolibriEngine::set_token(uint32_t id) {
  if (id >= model_.desc.vocab)
    throw std::runtime_error("runtime::kolibri::KolibriEngine: id " + std::to_string(id) +
                             " is outside the vocabulary (" + std::to_string(model_.desc.vocab) + ")");
  st_->ctl->cur_token[0] = id;
}

void KolibriEngine::ingest(const std::vector<uint32_t>& ids) {
  for (uint32_t id : ids) {
    st_->ctl->n_active = 1;
    set_token(id);
    if (spec_on()) {   // Kolibri DSpark: one plain token through the M = 1 verify list (a drafter's ring stays filled)
      verify(nullptr, 0);
      commit(0, verify_ids()[0]);
      continue;
    }
    step_once();
  }
}

std::vector<uint32_t> KolibriEngine::generate(uint32_t n, std::optional<std::function_ref<void(uint32_t)>> on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  st_->ctl->n_active = 1;
  double fence_ms = 0.0;
  const Clock::time_point t0 = Clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t id = st_->ctl->cur_token[0];
    const Clock::time_point f0 = Clock::now();
    if (spec_on()) {   // Kolibri DSpark: the plain token through the M = 1 verify list
      verify(nullptr, 0);
      commit(0, verify_ids()[0]);
    } else {
      step_once();
    }
    fence_ms += ms_since(f0);
    out.push_back(id);
    if (on_token) (*on_token)(id);
  }
  last_gen_ms_ = ms_since(t0);
  last_fence_ms_ = fence_ms;
  last_tok_per_s_ = (n != 0 && last_gen_ms_ > 0.0) ? double(n) * 1000.0 / last_gen_ms_ : 0.0;
  return out;
}

uint32_t KolibriEngine::pos() const { return st_->ctl->pos; }

Control KolibriEngine::control() const { return *st_->ctl; }

size_t KolibriEngine::launches() const { return st_->step->kernel_count; }
const CapturedStep& KolibriEngine::step() const { return *st_->step; }

std::vector<uint16_t> KolibriEngine::read_debug_resid() {
  const model::Kolibri1Desc& d = model_.desc;
  if (!tap_) throw std::runtime_error("runtime::kolibri::KolibriEngine: constructed without debug_tap");
  std::vector<uint16_t> v(size_t(d.layers) * d.hidden);
  st_->imm.copy(v.data(), tap_->ptr(), v.size() * 2);
  return v;
}

std::vector<uint32_t> KolibriEngine::read_routes() {
  const model::Kolibri1Desc& d = model_.desc;
  std::vector<uint32_t> v(size_t(d.layers) * kRouteWords);
  st_->imm.copy(v.data(), st_->buffers.routes.ptr(), v.size() * 4);
  return v;
}

std::vector<float> KolibriEngine::read_logits() {
  std::vector<float> v(model_.desc.vocab);
  read_logits_into(v.data());
  return v;
}

void KolibriEngine::read_logits_into(float* host) {
  Stage& s = *st_;
  if (logits_row_ >= 0) {   // Kolibri DSpark: the last commit's row j of the verify scratch (the row its next id came from)
    s.imm.copy(host, static_cast<const uint8_t*>(vb_->logits.ptr()) + size_t(logits_row_) * model_.desc.vocab * 4,
               size_t(model_.desc.vocab) * 4);
    return;
  }
  s.imm.copy(host, s.buffers.logits.ptr(), size_t(model_.desc.vocab) * 4);
}

uint32_t KolibriEngine::pending() const { return st_->ctl->cur_token[0]; }

// --- prefix-cache snapshots ----------------------------------------------------------------
// the buffer whose sizes member claims `t`.
l0::Mem& KolibriEngine::snap_mem(SnapTensor t) const {
  l0::Mem* m = gs::snapshot_buffer<l0::Mem, SnapTensor, PersistentSizes>(st_->buffers, t);
  contract_assert(m != nullptr);   // every tensor is claimed (snapshot_problem)
  return *m;
}

// Kolibri DSpark: with a drafter, its ring after the target's state (DFlash's rule).
size_t KolibriEngine::state_bytes() const {
  return state_snapshot_bytes(model_.desc) + (drafter_ ? drafter_->ring_bytes() : 0);
}
size_t KolibriEngine::kv_bytes(uint32_t n_pos) const { return kv_snapshot_bytes(model_.desc, n_pos); }

void KolibriEngine::save_state(void* host) {
  auto* h = static_cast<uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, pos())) {
    if (r.zero)
      std::memset(h, 0, r.bytes);   // positions before 0: never read, zero on the host
    else
      st_->imm.copy(h, static_cast<const uint8_t*>(snap_mem(r.tensor).ptr()) + r.offset, r.bytes);
    h += r.bytes;
  }
  if (drafter_) drafter_->save_ring(st_->imm, h);   // Kolibri DSpark: the ring
}

void KolibriEngine::load_state(const void* host, uint32_t p) {
  if (p > max_len_)
    throw std::runtime_error("runtime::kolibri::KolibriEngine::load_state: pos " + std::to_string(p) +
                             " exceeds max_len " + std::to_string(max_len_));
  if (broken_) reset();   // a failed prefill: the restore below rewrites what the session reads
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : state_runs(model_.desc, p)) {
    st_->imm.copy(static_cast<uint8_t*>(snap_mem(r.tensor).ptr()) + r.offset, h, r.bytes);
    h += r.bytes;
  }
  if (drafter_) drafter_->load_ring(st_->imm, h);   // Kolibri DSpark
  verify_k_ = kNoVerify;
  logits_row_ = -1;
  st_->ctl->pos = p;
  st_->ctl->n_active = 0;
}

void KolibriEngine::save_kv(uint32_t begin, uint32_t end, void* host) {
  auto* h = static_cast<uint8_t*>(host);
  for (const SnapRun& r : kv_runs(model_.desc, max_len_, begin, end)) {
    st_->imm.copy(h, static_cast<const uint8_t*>(snap_mem(r.tensor).ptr()) + r.offset, r.bytes);
    h += r.bytes;
  }
}

void KolibriEngine::load_kv(uint32_t begin, uint32_t end, const void* host) {
  const auto* h = static_cast<const uint8_t*>(host);
  for (const SnapRun& r : kv_runs(model_.desc, max_len_, begin, end)) {
    st_->imm.copy(static_cast<uint8_t*>(snap_mem(r.tensor).ptr()) + r.offset, h, r.bytes);
    h += r.bytes;
  }
}

std::vector<uint16_t> KolibriEngine::read_kv(uint32_t layer, uint32_t first, uint32_t count, bool v) {
  const model::Kolibri1Desc& d = model_.desc;
  if (layer >= d.layers) throw std::out_of_range("read_kv: layer " + std::to_string(layer));
  Stage& s = *st_;
  const uint8_t* base = static_cast<const uint8_t*>(v ? s.buffers.v_layer(layer) : s.buffers.k_layer(layer));
  const bool sliding = d.is_sliding(layer);
  const size_t row = size_t(d.kv_n()) * 2;
  if (!sliding && size_t(first) + count > max_len_) throw std::out_of_range("read_kv: past max_len");
  if (sliding && count > model::Kolibri1Desc::kRing) throw std::out_of_range("read_kv: more positions than the ring holds");
  std::vector<uint16_t> out(size_t(count) * d.kv_n());
  for (uint32_t i = 0; i < count; ++i) {
    const uint32_t p = first + i;
    const size_t r = sliding ? (p & (model::Kolibri1Desc::kRing - 1)) : p;
    s.imm.copy(out.data() + size_t(i) * d.kv_n(), base + r * row, row);
  }
  return out;
}

MemoryComponents KolibriEngine::memory_use() const {
  // every allocation of the engine is in a paired buffers struct or says why not.
  static_assert(gs::buffers_problem<l0::Mem, KolibriEngine>().empty(), gs::buffers_problem<l0::Mem, KolibriEngine>());
  const loader::KolDevicePart& P = model_.part;
  const KolibriBuffers& b = st_->buffers;
  MemoryComponents c;
  c.model = P.bytes + P.rope_bytes;
  c.kv = gs::buffer_bytes<l0::Mem, PersistentSizes>(b, gs::Group::Kv);
  c.decode_state = gs::buffer_bytes<l0::Mem, PersistentSizes>(b, gs::Group::State) + b.scratch_bytes() +
                   (tap_ ? tap_->size() : 0);
  c.prefill_scratch = pf_bytes_;   // 0 until prepared
  if (vb_) c.decode_state += vb_->bytes();   // Kolibri DSpark
  if (drafter_) c.drafter = drafter_->bytes();   // its weights + buffers (the embedding replica is the CLI's)
  if (pf_taps_) c.prefill_scratch += pf_taps_->size();
  return c;
}

// --- Kolibri DSpark: speculative decoding ---------------------------------------------------------------------------------
void KolibriEngine::enable_spec() {
  if (spec_on()) throw std::logic_error("runtime::kolibri::KolibriEngine::enable_spec: the verify lists are already on");
  const model::Kolibri1Desc& d = model_.desc;
  vb_ = std::make_unique<KolibriVerifyBuffers>(st_->ctx, d);
  if (vb_->bytes() != verify_sizes(d).total())
    throw std::logic_error("runtime::kolibri::KolibriEngine::enable_spec: the verify buffers are not verify_sizes()'");
  vsteps_.resize(kVerifyRows);
  verify_k_ = kNoVerify;
}

void KolibriEngine::attach_drafter(TapSink& dr) {
  const model::Kolibri1Desc& d = model_.desc;
  if (!spec_on())
    throw std::logic_error("runtime::kolibri::KolibriEngine::attach_drafter: enable_spec first (the verify lists write its taps)");
  if (drafter_) throw std::logic_error("runtime::kolibri::KolibriEngine::attach_drafter: a drafter is already attached");
  if (dr.max_k() == 0 || dr.max_k() + 1 > kVerifyRows)
    throw std::invalid_argument("runtime::kolibri::KolibriEngine::attach_drafter: the drafter drafts up to " +
                                std::to_string(dr.max_k()) + ", the verify lists hold 8 rows (K 1..7)");
  for (uint32_t t : dr.tap_layers())
    if (t >= d.layers)
      throw std::invalid_argument("runtime::kolibri::KolibriEngine::attach_drafter: the drafter taps layer " +
                                  std::to_string(t) + " of a " + std::to_string(d.layers) + "-layer target");
  if (dr.taps().size() < size_t(kVerifyRows) * dr.tap_layers().size() * d.hidden * 2)
    throw std::invalid_argument("runtime::kolibri::KolibriEngine::attach_drafter: the drafter's tap buffer is smaller than "
                                "[8][taps][hidden] bf16");
  for (auto& s : vsteps_) s.reset();   // lists captured before bound no taps: recaptured with them
  drafter_ = &dr;
  drafter_->reset(st_->imm);
  // Every verify list (M = 1..8) captured now, with the taps: a missing binary fails at startup, never inside
  // a request (prepare_prefill's rule).
  for (uint32_t M = 1; M <= kVerifyRows; ++M) capture_verify(M);
}

void KolibriEngine::capture_verify(uint32_t M) {
  std::optional<CapturedStep>& s = vsteps_.at(M - 1);
  if (s) return;
  VerifyBind v;
  v.vb = vb_.get();
  v.M = M;
  if (drafter_) {
    v.taps = &drafter_->taps();
    v.tap_layers = &drafter_->tap_layers();
  }
  s.emplace(build_verify(st_->ctx, model_.part, model_.desc, st_->buffers, v));
}

uint32_t KolibriEngine::max_verify_k() const {
  if (!spec_on()) return 0;
  const uint32_t k = drafter_ ? std::min(drafter_->max_k(), kVerifyRows - 1) : kVerifyRows - 1;
  const uint32_t p = pos();
  if (size_t(p) + 1 >= size_t(max_len_)) return 0;
  return std::min<uint32_t>(k, max_len_ - p - 1);
}

void KolibriEngine::run_verify(uint32_t M) {
  capture_verify(M);   // captured by attach_drafter; only a drafter-less engine (the tests') captures here
  st_->queue.execute(vsteps_[M - 1]->list, &st_->fence);
  st_->fence.wait();
}

void KolibriEngine::verify(const uint32_t* drafts, uint32_t k) {
  if (!spec_on()) throw std::logic_error("runtime::kolibri::KolibriEngine::verify: no verify lists (enable_spec)");
  if (broken_) throw std::runtime_error("runtime::kolibri::KolibriEngine::verify: a prefill failed earlier; reset() first");
  if (k > max_verify_k())
    throw std::invalid_argument("runtime::kolibri::KolibriEngine::verify: k " + std::to_string(k) + " exceeds " +
                                std::to_string(max_verify_k()) + " at pos " + std::to_string(pos()));
  Control& cl = *st_->ctl;
  const uint32_t n = cl.pos, x = cl.cur_token[0], M = k + 1;
  if (size_t(n) + M > size_t(max_len_))
    throw std::runtime_error("runtime::kolibri::KolibriEngine::verify: pos " + std::to_string(n) + " + " +
                             std::to_string(M) + " rows exceeds max_len " + std::to_string(max_len_));
  for (uint32_t i = 0; i < k; ++i) {
    if (drafts[i] >= model_.desc.vocab)
      throw std::invalid_argument("runtime::kolibri::KolibriEngine::verify: draft " + std::to_string(drafts[i]) +
                                  " is outside the vocabulary");
    cl.cur_token[1 + i] = drafts[i];   // the gather reads cur_token[0 .. k]
  }
  cl.n_active = M;
  Control& hi = *vb_->control_hi.as<Control>();   // the attention's rows 4..M-1 (a list at M <= 4 never reads it)
  hi.pos = n + kAttnRowsMax;
  hi.n_active = M > kAttnRowsMax ? M - kAttnRowsMax : 0;
  run_verify(M);
  for (uint32_t r = 0; r < M; ++r) verify_ids_[r] = cl.out_token[r];
  // argmax_stage2 advanced pos and wrote its last id into cur_token[0]: the host commits, so put both back.
  cl.pos = n;
  cl.cur_token[0] = x;
  verify_k_ = k;
  verify_pos_ = n;
}

void KolibriEngine::read_verify_logits(float* host, uint32_t rows) {
  if (verify_k_ == kNoVerify || rows == 0 || rows > verify_k_ + 1)
    throw std::logic_error("runtime::kolibri::KolibriEngine::read_verify_logits: " + std::to_string(rows) +
                           " rows after no verify / a verify of fewer");
  st_->imm.copy(host, vb_->logits.ptr(), size_t(rows) * model_.desc.vocab * 4);
}

uint32_t KolibriEngine::top_logits_width(uint32_t vocab_used) const {
  const KolibriBuffers& b = st_->buffers;
  return vocab_used == kernels::kolibri::kCandidateUsed &&
                 std::filesystem::exists(kernels::path(kernels::kolibri::candidate_variant())) &&
                 TopLogits::scratch_bytes(model_.desc.vocab, kVerifyRows, kTopLogits) <= b.attn_part.size()
             ? kTopLogits
             : 0;
}

void KolibriEngine::read_top_logits_into(uint32_t* ids, float* logits, uint32_t rows) {
  Stage& s = *st_;
  const size_t row = size_t(model_.desc.vocab) * 4;
  const uint8_t* at = static_cast<const uint8_t*>(s.buffers.logits.ptr());
  if (verify_k_ != kNoVerify) {
    if (rows == 0 || rows > verify_k_ + 1)
      throw std::logic_error("runtime::kolibri::KolibriEngine::read_top_logits_into: " + std::to_string(rows) +
                             " rows after a verify of fewer");
    at = static_cast<const uint8_t*>(vb_->logits.ptr());
  } else {
    if (rows != 1)
      throw std::logic_error("runtime::kolibri::KolibriEngine::read_top_logits_into: " + std::to_string(rows) +
                             " rows with no verify pending");
    if (logits_row_ >= 0) at = static_cast<const uint8_t*>(vb_->logits.ptr()) + size_t(logits_row_) * row;
  }
  // the decode scratch's attention partials as the kernels' scratch: every list writes them before it reads them
  if (TopLogits::scratch_bytes(model_.desc.vocab, rows, kTopLogits) > s.buffers.attn_part.size())
    throw std::out_of_range("runtime::kolibri::KolibriEngine::read_top_logits_into: " + std::to_string(rows) + " rows");
  top_->read(s.imm, at, rows, s.buffers.attn_part.ptr(), 0, ids, logits, kTopLogits);
}

void KolibriEngine::commit(uint32_t j, uint32_t next_token) {
  Control& cl = *st_->ctl;
  if (verify_k_ == kNoVerify || cl.pos != verify_pos_)
    throw std::logic_error("runtime::kolibri::KolibriEngine::commit: no verify at pos " + std::to_string(cl.pos));
  if (j > verify_k_)
    throw std::invalid_argument("runtime::kolibri::KolibriEngine::commit: j " + std::to_string(j) + " > k " +
                                std::to_string(verify_k_));
  if (next_token >= model_.desc.vocab)
    throw std::invalid_argument("runtime::kolibri::KolibriEngine::commit: id " + std::to_string(next_token) +
                                " is outside the vocabulary");
  const uint32_t n = cl.pos;
  verify_k_ = kNoVerify;
  if (drafter_) replay_aux(drafter_->projection(n, j + 1));   // rows 0..j of the taps: positions n .. n + j
  cl.pos = n + j + 1;
  cl.cur_token[0] = next_token;
  cl.n_active = 1;
  logits_row_ = int(j);   // read_logits: the row next_token came from
}

void KolibriEngine::replay_aux(l0::CmdList& list) {
  st_->queue.execute(list, &st_->fence);
  st_->fence.wait();
}

size_t KolibriEngine::verify_launches(uint32_t M) const {
  if (M == 0 || M > vsteps_.size() || !vsteps_[M - 1]) return 0;
  return vsteps_[M - 1]->kernel_count;
}

const l0::Mem& KolibriEngine::control_mem() const { return st_->buffers.control; }
const loader::DeviceWeight& KolibriEngine::lm_head() const { return *model_.part.lm_head; }
const l0::Mem& KolibriEngine::embedding() const { return *model_.part.embed; }

std::string KolibriEngine::memory_line() const {
  return format_memory("memory", memory_use(), st_->ctx.memory_bytes());
}

}  // namespace runtime::kolibri
