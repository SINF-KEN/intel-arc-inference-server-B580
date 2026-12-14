#include "runtime/prefill/bf16_engine.h"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace runtime::prefill {

Bf16Engine::Bf16Engine(l0::Context& ctx, const std::string& snap, const Bf16Plan& plan, bool overlap,
                       bool enable_spec)
    : set_(snap),
      model_(loader::load_stream_base(ctx, snap, set_, plan.max_len, PrefillScratch::kCDefault, overlap)),
      state_(ctx, plan.max_len, *model_.desc, KvCache::Bf16),
      scratch_(ctx, plan.max_len, *model_.desc, PrefillScratch::kCDefault),
      stream_(ctx, set_, *model_.desc, plan.gpu_budget, plan.host_budget, overlap),
      kernels_(ctx),
      cx_(ctx),
      imm_(l0::CmdList::immediate(ctx)),
      spec_enabled_(enable_spec && overlap) {
  if (spec_enabled_) {
    const auto& d = *model_.desc;
    constexpr uint32_t kMaxM = kMaxVerifyDrafts + 1;
    spec_gdn_bak_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, state_.gdn_state.size());
    spec_conv_bak_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, state_.conv_ring.size());
    const size_t qkvz_layer = size_t(kMaxM) * d.shape(model::LinearId::QkvZ).N * 4;
    const size_t ab_layer = size_t(kMaxM) * 256 * 4;  // generous pitch for ab_out (128 or 256)
    spec_qkvz_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(d.gdn_layers) * qkvz_layer);
    spec_ab_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device, size_t(d.gdn_layers) * ab_layer);
    gdn_rec_ = {spec_qkvz_->ptr(), qkvz_layer, spec_ab_->ptr(), ab_layer};
    hid_buf_ = std::make_unique<l0::Mem>(ctx, l0::MemKind::Device,
                                         size_t(PrefillScratch::kCDefault + 1) * d.hidden * 2);
    if (Bf16Mtp::available(set_) && stream_.cpu_pool()) {
      mtp_ = std::make_unique<Bf16Mtp>(ctx, set_, d, plan.max_len, *stream_.cpu_pool());
      set_.drop_page_cache();
    }
  }
}

void Bf16Engine::reset() {
  cx_.wait();
  state_.zero(imm_, 0);   // causal attention cannot read unwritten positions
  if (mtp_) mtp_->reset(imm_);
  can_truncate_ = false;
}

uint32_t Bf16Engine::max_verify_k() const {
  if (!spec_enabled_) return 0;
  const uint32_t p = pos();
  if (p + 1 >= max_len()) return 0;
  return std::min(kMaxVerifyDrafts, max_len() - p - 1);
}

void Bf16Engine::forward(std::span<const uint32_t> ids, const std::function<void(uint32_t, bool)>& hook) {
  if (ids.empty() || pos() + ids.size() > max_len())
    throw std::invalid_argument("BF16 forward needs at least one token within the context");
  can_truncate_ = false;
  auto* ctrl = state_.control.as<Control>();
  const uint32_t H = model_.desc->hidden;
  uint32_t at = ctrl->pos;
  while (!ids.empty()) {
    const uint32_t cap = scratch_.chunk_cap();
    const uint32_t n = uint32_t(std::min<size_t>(ids.size(), hook ? cap - at % cap : cap));
    std::copy_n(ids.begin(), n, scratch_.ids.as<uint32_t>());
    ctrl->pos = at;
    ctrl->n_active = n;
    const PassRun run{0, n, at, ctrl};
    step_pass(cx_, kernels_, scratch_, model_, max_len(), {&run, 1}, state_.gdn_state, state_.conv_ring,
              state_.kv_k, state_.kv_v, state_.kv_lay, PrefillBackend::L0, nullptr, &stream_);

    const auto chunk_ids = ids.subspan(0, n);
    at += n;
    ids = ids.subspan(n);

    if (mtp_) {
      // Copy prev_hid_ -> hid_buf_[0] before filling MTP KV, then norm all n rows into hid_buf_[1..n].
      // Note: we use step_mtp_norm which folds s.partials[0..n) into s.resid[0..n) and writes hid_buf_[1..n].
      step_mtp_norm(cx_, kernels_, scratch_, model_, 0, n, hid_buf_->as<uint16_t>());
      if (at - n > 0) {
        // Restore hid_buf_[0] from mtp_->prev_hid_ (sync copy before fill_kv).
        cx_.wait();
        mtp_->save_state(imm_, hid_buf_->ptr());
      }
      mtp_->fill_kv(cx_, kernels_, scratch_, model_, stream_, chunk_ids, at - n, hid_buf_->as<uint16_t>());
      if (ids.empty()) {
        ctrl->pos = at - 1;
        ctrl->n_active = 1;
        step_head(cx_, kernels_, scratch_, model_, ctrl, n - 1, hid_buf_->as<uint16_t>() + size_t(n) * H,
                  stream_.lm_head_packed());
        cx_.wait();
      } else {
        ctrl->pos = at;
        ctrl->n_active = 0;
      }
    } else if (ids.empty()) {
      ctrl->pos = at - 1;
      ctrl->n_active = 1;
      step_head(cx_, kernels_, scratch_, model_, ctrl, n - 1, nullptr, stream_.lm_head_packed());
      cx_.wait();
    } else {
      ctrl->pos = at;
      ctrl->n_active = 0;
    }
    if (hook) hook(at, at % cap == 0);
  }
}

void Bf16Engine::draft_mtp(uint32_t pending_id, uint32_t k, std::vector<uint32_t>& out_ids) {
  out_ids.clear();
  if (!mtp_ || k == 0) return;
  const uint32_t cap = std::min(k, max_verify_k());
  if (cap == 0) return;
  mtp_->draft(cx_, kernels_, scratch_, model_, stream_, pending_id, pos(), cap, out_ids);
}

void Bf16Engine::verify_pass(std::span<const uint32_t> ids, bool read_all_logits,
                             std::vector<uint32_t>& out_argmax, std::vector<float>& out_logits) {
  const uint32_t M = uint32_t(ids.size());
  if (!spec_enabled_ || M == 0 || M > kMaxVerifyDrafts + 1 || pos() + M > max_len())
    throw std::invalid_argument("Bf16Engine::verify_pass: invalid draft count or context overflow");

  auto* ctrl = state_.control.as<Control>();
  const uint32_t base_pos = ctrl->pos;
  const uint32_t H = model_.desc->hidden;
  last_base_pos_ = base_pos;
  last_verify_m_ = M;
  last_verify_ids_.assign(ids.begin(), ids.end());
  can_truncate_ = false;

  // 1. Backup pre-verify (gdn_state, conv_ring) on GPU (~0.33 ms).
  cx_.copy(spec_gdn_bak_->ptr(), state_.gdn_state.ptr(), state_.gdn_state.size());
  cx_.copy(spec_conv_bak_->ptr(), state_.conv_ring.ptr(), state_.conv_ring.size());

  // 2. Run ONE single 64-layer weight pass for all M rows, recording GDN (qkvz, ab) inputs.
  std::copy_n(ids.begin(), M, scratch_.ids.as<uint32_t>());
  ctrl->pos = base_pos;
  ctrl->n_active = M;
  const PassRun run{0, M, base_pos, ctrl};
  step_pass(cx_, kernels_, scratch_, model_, max_len(), {&run, 1}, state_.gdn_state, state_.conv_ring,
            state_.kv_k, state_.kv_v, state_.kv_lay, PrefillBackend::L0, nullptr, &stream_, &gdn_rec_);

  // 3. Norm all M final hidden rows into hid_buf_[1..M] (hid_buf_[0] gets previous prev_hid_ for MTP).
  step_mtp_norm(cx_, kernels_, scratch_, model_, 0, M, hid_buf_->as<uint16_t>());
  if (mtp_ && base_pos > 0) {
    cx_.wait();
    mtp_->save_state(imm_, hid_buf_->ptr());
  }

  // 4. Project each of the M rows through lm_head (~5 ms/row) and collect argmax (+ logits if sampled).
  out_argmax.resize(M);
  if (read_all_logits) out_logits.resize(size_t(M) * model::Qwen35::kVocab);
  for (uint32_t r = 0; r < M; ++r) {
    ctrl->pos = base_pos + r;
    ctrl->n_active = 1;
    step_head(cx_, kernels_, scratch_, model_, ctrl, r, hid_buf_->as<uint16_t>() + size_t(r + 1) * H,
              stream_.lm_head_packed());
    cx_.wait();
    out_argmax[r] = ctrl->cur_token[0];
    if (read_all_logits)
      imm_.copy(out_logits.data() + size_t(r) * model::Qwen35::kVocab,
                scratch_.logits.ptr(), scratch_.logits.size());
  }
}

void Bf16Engine::commit_verified(std::span<const uint32_t> ids, uint32_t accepted) {
  const uint32_t M = uint32_t(ids.size());
  if (M != last_verify_m_ || accepted >= M)
    throw std::invalid_argument("Bf16Engine::commit_verified: accepted out of range");

  auto* ctrl = state_.control.as<Control>();
  const uint32_t keep = accepted + 1;  // number of rows committed: ids[0..accepted]
  const uint32_t H = model_.desc->hidden;

  // 1. If not all drafts were accepted, restore GDN backup and replay ONLY gdn_chunk for `keep` rows (~1.5 ms).
  if (keep < M) {
    cx_.copy(state_.gdn_state.ptr(), spec_gdn_bak_->ptr(), state_.gdn_state.size());
    cx_.copy(state_.conv_ring.ptr(), spec_conv_bak_->ptr(), state_.conv_ring.size());
    replay_gdn_layers(cx_, kernels_, scratch_, model_, last_base_pos_, keep, gdn_rec_,
                      state_.gdn_state, state_.conv_ring);
  }

  // 2. Update MTP KV cache for the `keep` committed rows and set prev_hid_ = hid_buf_[keep].
  if (mtp_) {
    mtp_->fill_kv(cx_, kernels_, scratch_, model_, stream_, ids.subspan(0, keep),
                  last_base_pos_, hid_buf_->as<uint16_t>());
  }

  // 3. Re-run step_head on row `accepted` if needed so scratch_.logits and ctrl->cur_token[0] match the
  //    exact pending token after the committed prefix (for greedy + prefix cache consistency).
  if (keep < M) {
    ctrl->pos = last_base_pos_ + accepted;
    ctrl->n_active = 1;
    step_head(cx_, kernels_, scratch_, model_, ctrl, accepted, hid_buf_->as<uint16_t>() + size_t(keep) * H,
              stream_.lm_head_packed());
  }
  cx_.wait();
  ctrl->pos = last_base_pos_ + keep;
  ctrl->n_active = 0;
  can_truncate_ = true;
}

void Bf16Engine::truncate_to(uint32_t new_pos) {
  auto* ctrl = state_.control.as<Control>();
  if (new_pos == ctrl->pos) return;
  if (!can_truncate_ || new_pos < last_base_pos_ || new_pos > last_base_pos_ + last_verify_m_)
    throw std::invalid_argument("Bf16Engine::truncate_to: position outside last verified span");
  const uint32_t keep = new_pos - last_base_pos_;
  cx_.copy(state_.gdn_state.ptr(), spec_gdn_bak_->ptr(), state_.gdn_state.size());
  cx_.copy(state_.conv_ring.ptr(), spec_conv_bak_->ptr(), state_.conv_ring.size());
  if (keep > 0) {
    replay_gdn_layers(cx_, kernels_, scratch_, model_, last_base_pos_, keep, gdn_rec_,
                      state_.gdn_state, state_.conv_ring);
    if (mtp_)
      mtp_->fill_kv(cx_, kernels_, scratch_, model_, stream_,
                    std::span<const uint32_t>(last_verify_ids_.data(), keep),
                    last_base_pos_, hid_buf_->as<uint16_t>());
  }
  cx_.wait();
  ctrl->pos = new_pos;
  ctrl->n_active = 0;
}

void Bf16Engine::save_state(void* dst) {
  auto* out = static_cast<uint8_t*>(dst);
  imm_.copy(out, state_.gdn_state.ptr(), state_.gdn_state.size());
  out += state_.gdn_state.size();
  imm_.copy(out, state_.conv_ring.ptr(), state_.conv_ring.size());
  out += state_.conv_ring.size();
  if (mtp_) mtp_->save_state(imm_, out);
}

void Bf16Engine::load_state(const void* src, uint32_t pos) {
  const auto* in = static_cast<const uint8_t*>(src);
  imm_.copy(state_.gdn_state.ptr(), in, state_.gdn_state.size());
  in += state_.gdn_state.size();
  imm_.copy(state_.conv_ring.ptr(), in, state_.conv_ring.size());
  in += state_.conv_ring.size();
  if (mtp_) mtp_->load_state(imm_, in);
  state_.control.as<Control>()->pos = pos;
  state_.control.as<Control>()->n_active = 0;
  can_truncate_ = false;
}

void Bf16Engine::save_head(void* dst) {
  imm_.copy(dst, scratch_.logits.ptr(), scratch_.logits.size());
  std::memcpy(static_cast<uint8_t*>(dst) + scratch_.logits.size(), state_.control.as<Control>()->cur_token, 4);
}

void Bf16Engine::load_head(const void* src) {
  imm_.copy(scratch_.logits.ptr(), src, scratch_.logits.size());
  std::memcpy(state_.control.as<Control>()->cur_token, static_cast<const uint8_t*>(src) + scratch_.logits.size(), 4);
}

void Bf16Engine::save_kv(uint32_t begin, uint32_t end, void* dst) {
  const auto& kv = state_.kv_lay;
  const size_t bytes = size_t(end - begin) * kv.row_bytes();
  auto* out = static_cast<uint8_t*>(dst);
  for (const auto* mem : {&state_.kv_k, &state_.kv_v}) {
    const auto* base = mem->as<uint8_t>() + begin * kv.row_bytes();
    for (uint32_t l = 0; l < kv.layers; ++l) {
      cx_.copy(out, base + size_t(l) * kv.layer_rows(), bytes);
      out += bytes;
    }
  }
  if (mtp_) mtp_->save_kv(cx_, begin, end, out);
  cx_.wait();
}

void Bf16Engine::load_kv(uint32_t begin, uint32_t end, const void* src) {
  const auto& kv = state_.kv_lay;
  const size_t bytes = size_t(end - begin) * kv.row_bytes();
  const auto* in = static_cast<const uint8_t*>(src);
  for (const auto* mem : {&state_.kv_k, &state_.kv_v}) {
    auto* base = mem->as<uint8_t>() + begin * kv.row_bytes();
    for (uint32_t l = 0; l < kv.layers; ++l) {
      cx_.copy(base + size_t(l) * kv.layer_rows(), in, bytes);
      in += bytes;
    }
  }
  if (mtp_) mtp_->load_kv(cx_, begin, end, in);
  cx_.wait();
}

}  // namespace runtime::prefill
