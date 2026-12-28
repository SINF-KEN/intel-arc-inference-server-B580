#include "runtime/qwen3/qwen3_engine.h"

#include <algorithm>
#include <chrono>
#include <cstring>
#include <fstream>
#include <limits>
#include <stdexcept>
#include <string>
#include <thread>

#include "common/chrome_trace.h"
#include "kernels/kernels.h"
#include "kernels/qwen3_kernels.h"
#include "runtime/control.h"
#include "runtime/prefill/context.h"
#include "runtime/prefill/kernels.h"
#include "runtime/qwen3/qwen3_capture.h"
#include "runtime/qwen3/qwen3_prefill.h"
#include "runtime/top_logits.h"

namespace runtime::qwen3 {
namespace {

// The driver spins in an unbounded host wait. Sleep between nonblocking
// checks on long submissions, falling back to the driver's hang checks.
template <class Sync>
void wait_gpu(Sync& sync, std::chrono::microseconds interval) {
  for (unsigned i = 0; i < 2048; ++i) {
    if (sync.wait_for(0)) return;
    std::this_thread::sleep_for(interval);
  }
  sync.wait();
}

}  // namespace

Qwen3Engine::Qwen3Engine(l0::Context& ctx, loader::Qwen3LoadedModel model, uint32_t max_len, uint32_t slots)
    : ctx_(ctx),
      model_(std::move(model)),
      max_len_(max_len),
      slots_(slots),
      queue_(ctx),
      fence_(queue_),
      imm_(l0::CmdList::immediate(ctx)),
      buffers_(ctx, model_.desc, max_len, slots),
      slot_pos_(slots, 0) {
  if (slots_ == 0 || slots_ > kMaxBatchM)
    throw std::invalid_argument("Qwen3Engine: slots must be in 1.." + std::to_string(kMaxBatchM));
  if (common::chrome_trace::enabled()) {
    profile_ = std::make_unique<ProfileEvents>(ctx_);
    trace_anchor_ = std::make_unique<l0::GpuClockAnchor>(ctx_);
  }
  if (slots_ == 1) {
    decode_step_ = std::make_unique<CapturedStep>(build_decode(ctx, model_, buffers_, profile_.get()));
  } else {
    const uint32_t max_m = batch_bucket(slots_);
    for (uint32_t m : {1u, 2u, 4u, 8u}) {
      if (m <= max_m) batch_steps_.emplace(m, build_batch_decode(ctx, model_, buffers_, m, profile_.get()));
    }
    argmax_host_.resize(size_t(max_m) * kernels::qwen3::argmax_groups() * 2);
  }
  reset();
}

Qwen3Engine::~Qwen3Engine() = default;

void Qwen3Engine::reset() {
  buffers_.reset_control();
  std::fill(slot_pos_.begin(), slot_pos_.end(), 0u);
}

void Qwen3Engine::rewind_slot(uint32_t slot, uint32_t pos) {
  if (pos > slot_pos(slot)) throw std::out_of_range("Qwen3Engine::rewind_slot: position beyond the slot");
  slot_pos_[slot] = pos;
  if (slots_ == 1) buffers_.control.as<Control>()->pos = pos;
}

void Qwen3Engine::move_prompt_kv(uint32_t slot, uint32_t rows, uint32_t restore_at) {
  contract_assert(rows <= max_len_ / 2 && restore_at <= max_len_ - rows);
  const size_t stride = size_t(model_.desc.kv_heads) * model_.desc.head_dim * sizeof(uint16_t);
  const size_t tail = (max_len_ - rows) * stride;
  // A saved prompt already ran prefill. Batch the layer copies on its in-order list.
  for (uint32_t l = 0; l < model_.desc.layers; ++l) {
    for (void* base : {buffers_.k_layer(l, slot), buffers_.v_layer(l, slot)}) {
      auto* end = static_cast<uint8_t*>(base) + tail;
      if (restore_at) pf_ctx_->copy(base, end, rows * stride);
      else pf_ctx_->copy(end, base, rows * stride);
    }
  }
  wait_gpu(*pf_ctx_, std::chrono::microseconds(75));
  if (restore_at) {
    slot_pos_[slot] = restore_at;
    if (slots_ == 1) buffers_.control.as<Control>()->pos = restore_at;
  }
}

uint32_t Qwen3Engine::slot_pos(uint32_t slot) const {
  if (slot >= slots_) throw std::out_of_range("Qwen3Engine::slot_pos: slot out of range");
  return slots_ == 1 ? buffers_.control.as<Control>()->pos : slot_pos_[slot];
}

uint32_t Qwen3Engine::pos() const { return slot_pos(0); }

uint32_t Qwen3Engine::pending() const { return buffers_.control.as<Control>()->cur_token[0]; }

void Qwen3Engine::set_token(uint32_t id) {
  if (id >= model_.desc.vocab)
    throw std::out_of_range("Qwen3Engine::set_token: token id " + std::to_string(id) + " >= vocab " +
                            std::to_string(model_.desc.vocab));
  buffers_.control.as<Control>()->cur_token[0] = id;
}

void Qwen3Engine::replay(CapturedStep& step) {
  if (profile_)
    for (size_t i = 0; i < step.kernel_count; ++i) profile_->events[i].reset();
  common::chrome_trace::ScopedSpan span(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain,
                                         "decode", "q3_submit_wait");
  const auto t0 = std::chrono::steady_clock::now();
  queue_.execute(step.list, &fence_);
  wait_gpu(fence_, std::chrono::microseconds(75));
  last_fence_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  if (!profile_) return;
  trace_anchor_->maybe_recalibrate();
  if (!trace_anchor_->valid()) return;
  for (size_t i = 0; i < step.kernel_count; ++i) {
    const auto [start, end] = profile_->events[i].raw_timestamps();
    common::chrome_trace::complete(common::chrome_trace::kPidGpu, trace_anchor_->gpu_tid(), "q3_decode",
                                   step.labels[i], trace_anchor_->to_host_us(start), trace_anchor_->duration_us(start, end));
  }
}

uint32_t Qwen3Engine::replay_one() {
  Control* ctrl = buffers_.control.as<Control>();
  if (ctrl->pos >= max_len_)
    throw std::runtime_error("Qwen3Engine: pos " + std::to_string(ctrl->pos) + " reached max_len " +
                             std::to_string(max_len_));
  ctrl->n_active = 1;
  replay(*decode_step_);
  slot_pos_[0] = ctrl->pos;
  return ctrl->cur_token[0];
}

void Qwen3Engine::ingest(const std::vector<uint32_t>& ids) {
  if (ids.empty()) return;
  Control* ctrl = buffers_.control.as<Control>();
  if (size_t(ctrl->pos) + ids.size() > max_len_)
    throw std::runtime_error("Qwen3Engine::ingest: prompt exceeds max_len");
  for (uint32_t id : ids) {
    set_token(id);
    replay_one();
  }
}

void Qwen3Engine::ensure_prefill() {
  if (pf_ctx_) return;
  for (const std::string& v : kernels::qwen3::prefill_variants()) {
    if (!std::ifstream(kernels::path(v)).good())
      throw std::runtime_error("Qwen3Engine::prefill: " + v + " is not compiled (" + kernels::path(v) +
                               "): build with B70_QWEN3=ON");
  }
  pf_ctx_ = std::make_unique<prefill::Context>(ctx_);
  pf_kc_ = std::make_unique<prefill::KernelCache>(ctx_);
  pf_scratch_ = std::make_unique<Qwen3PrefillScratch>(ctx_, model_.desc);
}

void Qwen3Engine::prefill(const std::vector<uint32_t>& ids) {
  if (ids.empty()) return;
  (void)prefill_slot(0, ids.data(), uint32_t(ids.size()), true);
}

uint32_t Qwen3Engine::prefill_slot(uint32_t slot, const uint32_t* ids, uint32_t n, bool last) {
  if (slot >= slots_) throw std::out_of_range("Qwen3Engine::prefill_slot: slot out of range");
  if (n == 0) return 0;
  uint32_t cur_pos = slot_pos(slot);
  if (size_t(cur_pos) + n > max_len_)
    throw std::runtime_error("Qwen3Engine::prefill_slot: prompt length " + std::to_string(n) + " at pos " +
                             std::to_string(cur_pos) + " exceeds max_len " + std::to_string(max_len_));
  for (uint32_t i = 0; i < n; ++i) {
    if (ids[i] >= model_.desc.vocab)
      throw std::out_of_range("Qwen3Engine::prefill_slot: token id >= vocab");
  }
  const auto t0 = std::chrono::steady_clock::now();
  Control* ctrl = buffers_.control.as<Control>();
  const uint32_t chunk_end = last ? (n - 1) : n;
  if (chunk_end > 0) {
    ensure_prefill();
    uint32_t off = 0;
    while (off < chunk_end) {
      const uint32_t C = std::min(kPfC, chunk_end - off);
      ctrl->pos = cur_pos;
      ctrl->n_active = C;
      pf_ctx_->copy(pf_scratch_->ids.ptr(), ids + off, size_t(C) * 4);
      prefill_chunk(*pf_ctx_, *pf_kc_, *pf_scratch_, model_, buffers_, cur_pos, C, slot);
      wait_gpu(*pf_ctx_, std::chrono::microseconds(500));
      cur_pos += C;
      off += C;
    }
    ctrl->pos = cur_pos;
    ctrl->n_active = 1;
    slot_pos_[slot] = cur_pos;
  }
  uint32_t next_tok = 0;
  if (last) {
    if (slots_ == 1) {
      ctrl->pos = cur_pos;
      set_token(ids[n - 1]);
      next_tok = replay_one();
    } else {
      const auto res = step_slots({slot}, {ids[n - 1]});
      next_tok = res[0];
    }
  }
  last_prefill_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  last_prefill_tok_per_s_ = last_prefill_ms_ > 0 ? double(n) / (last_prefill_ms_ / 1000.0) : 0.0;
  return next_tok;
}

std::vector<uint32_t> Qwen3Engine::fold_argmax_host(uint32_t n_rows) {
  const uint32_t groups = kernels::qwen3::argmax_groups();
  const size_t floats = size_t(n_rows) * groups * 2;
  imm_.copy(argmax_host_.data(), buffers_.argmax_part.ptr(), floats * 4);
  std::vector<uint32_t> out(n_rows, 0);
  for (uint32_t r = 0; r < n_rows; ++r) {
    float best_v = -std::numeric_limits<float>::infinity();
    uint32_t best_i = 0;
    const float* base = argmax_host_.data() + size_t(r) * groups * 2;
    for (uint32_t g = 0; g < groups; ++g) {
      const float v = base[size_t(g) * 2 + 0];
      const uint32_t idx = uint32_t(base[size_t(g) * 2 + 1]);
      if (v > best_v || (v == best_v && idx < best_i)) {
        best_v = v;
        best_i = idx;
      }
    }
    out[r] = best_i;
  }
  return out;
}

std::vector<uint32_t> Qwen3Engine::step_slots(const std::vector<uint32_t>& active_slots,
                                              const std::vector<uint32_t>& tokens) {
  const uint32_t n = uint32_t(active_slots.size());
  if (n == 0 || n != tokens.size() || n > slots_)
    throw std::invalid_argument("Qwen3Engine::step_slots: invalid active_slots/tokens size");
  if (slots_ == 1) {
    if (active_slots[0] != 0) throw std::out_of_range("Qwen3Engine::step_slots: slot out of range");
    set_token(tokens[0]);
    return {replay_one()};
  }
  const uint32_t bucket = batch_bucket(n);
  auto it = batch_steps_.find(bucket);
  if (it == batch_steps_.end())
    throw std::logic_error("Qwen3Engine::step_slots: missing captured list for bucket " + std::to_string(bucket));

  Control* ctrl = buffers_.control.as<Control>();
  uint32_t* st = buffers_.slot_table.as<uint32_t>();
  ctrl->n_active = n;
  for (uint32_t m = 0; m < n; ++m) {
    const uint32_t s = active_slots[m];
    if (s >= slots_) throw std::out_of_range("Qwen3Engine::step_slots: slot out of range");
    if (slot_pos_[s] >= max_len_)
      throw std::runtime_error("Qwen3Engine::step_slots: slot " + std::to_string(s) + " reached max_len");
    if (tokens[m] >= model_.desc.vocab)
      throw std::out_of_range("Qwen3Engine::step_slots: token id >= vocab");
    ctrl->cur_token[m] = tokens[m];
    st[m * 2 + 0] = s;
    st[m * 2 + 1] = slot_pos_[s];
  }
  for (uint32_t m = n; m < bucket; ++m) {
    ctrl->cur_token[m] = 0;
    st[m * 2 + 0] = 0;
    st[m * 2 + 1] = 0;
  }

  replay(it->second);

  for (uint32_t m = 0; m < n; ++m) ++slot_pos_[active_slots[m]];
  return fold_argmax_host(n);
}

uint32_t Qwen3Engine::step() { return replay_one(); }

std::vector<uint32_t> Qwen3Engine::generate(uint32_t n, const std::function<void(uint32_t)>& on_token) {
  std::vector<uint32_t> out;
  out.reserve(n);
  if (n == 0) {
    last_gen_ms_ = 0;
    last_tok_per_s_ = 0;
    return out;
  }
  const auto t0 = std::chrono::steady_clock::now();
  for (uint32_t i = 0; i < n; ++i) {
    const uint32_t tok = pending();
    out.push_back(tok);
    if (on_token) on_token(tok);
    if (i + 1 < n) replay_one();
  }
  last_gen_ms_ = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  last_tok_per_s_ = (n > 1 && last_gen_ms_ > 0) ? double(n - 1) / (last_gen_ms_ / 1000.0) : 0.0;
  return out;
}

void Qwen3Engine::read_top_logits_row(uint32_t row, uint32_t* ids, float* vals) {
  if (!top_) {
    const auto name = kernels::variant(kernels::qwen3::kDecodeVariants, "candidate");
    top_ = std::make_unique<TopLogits>(ctx_, std::string(name), vocab(), kTopLogits);
  }
  // The decode fence has retired every reader of the attention partials.
  top_->read(imm_, buffers_.logits.as<float>() + size_t(row) * vocab(), 1, buffers_.attn_part.ptr(), 0, ids, vals,
             kTopLogits);
}

void Qwen3Engine::read_logits_into(float* dst) { read_logits_row(0, dst); }

void Qwen3Engine::read_logits_row(uint32_t row, float* dst) {
  const size_t row_bytes = size_t(model_.desc.vocab) * 4;
  imm_.copy(dst, static_cast<const uint8_t*>(buffers_.logits.ptr()) + size_t(row) * row_bytes, row_bytes);
}

}  // namespace runtime::qwen3
