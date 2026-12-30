#include "runtime/mistral5/mistral5_engine.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <limits>
#include <numeric>

#include "common/chrome_trace.h"
#include "loader/lm_head_funnel.h"

namespace runtime::mistral5 {

namespace {

// The winning logit's share of the partition maxima bounds its full softmax
// share from above, before applying the request's sampling filters.
double draft_share(std::span<const float> scores) {
  const float best = *std::max_element(scores.begin(), scores.end());
  double mass = 0;
  for (float v : scores) mass += std::exp(v - best);
  return 1.0 / mass;
}

}  // namespace

double Mistral5Engine::logits(const void* hidden, uint32_t rows, bool check_draft, bool is_draft,
                              bool prefetch_sample, float sample_temp) {
  trace_block_ = -1;
  prefetched_row_ = -1;
  draft_cands_valid_ = false;
  top_logits_valid_ = false;
  top_sum_valid_ = false;
  const bool draft_q2 = is_draft && rows == 1 && !model_.plan.options.funnel_head && model_.draft_head.q2_weight.ptr();
  common::chrome_trace::ScopedSpan log_sp(
      common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "lm_head",
      model_.plan.options.funnel_head ? "logits_funnel" : (draft_q2 ? "logits_draft_q2" : "logits_full"));
  const auto t0 = std::chrono::steady_clock::now();
  if (draft_q2) {
    auto& kq2 = *k_funnel_q2_[0];
    kq2.arg_ptr(0, model_.draft_head.q2_weight.ptr());
    kq2.arg_ptr(1, model_.draft_head.q2_scales.ptr());
    kq2.arg_ptr(2, hidden);
    kq2.arg_ptr(3, d_logits_f32_.ptr());
    trace_launch(kq2, vocab() / 64, 1, 1, "lm_head", "draft_lm_head_q2", 1);

    k_funnel_topk_->arg_ptr(0, d_logits_f32_.ptr());
    k_funnel_topk_->arg_ptr(1, d_funnel_ids_.ptr());
    k_funnel_topk_->arg_ptr(2, d_funnel_vals_.ptr());
    k_funnel_topk_->arg(3, vocab());
    trace_launch(*k_funnel_topk_, kFunnelBuckets, 1, 1, "lm_head", "m5_funnel_topk", 1);

    k_rescore_i8_->arg_ptr(0, model_.lm_head.weight.ptr());
    k_rescore_i8_->arg_ptr(1, model_.lm_head.scales.ptr());
    k_rescore_i8_->arg_ptr(2, hidden);
    k_rescore_i8_->arg_ptr(3, d_funnel_ids_.ptr());
    k_rescore_i8_->arg_ptr(4, d_funnel_vals_.ptr());
    k_rescore_i8_->arg_ptr(5, d_logits_f32_.ptr());
    k_rescore_i8_->arg(6, model_.lm_head.K);
    k_rescore_i8_->arg(7, model_.lm_head.N);
    k_rescore_i8_->arg(8, kDraftPerBucket);
    trace_launch(*k_rescore_i8_, kDraftRescoreCands, 1, 1, "lm_head", "m5_lm_head_rescore_i8", 1);

    k_draft_select_->arg_ptr(0, d_funnel_ids_.ptr());
    k_draft_select_->arg_ptr(1, d_funnel_vals_.ptr());
    k_draft_select_->arg_ptr(2, d_arg_out_.ptr());
    k_draft_select_->arg_ptr(3, d_arg_vals_.ptr());
    k_draft_select_->arg(4, kDraftRescoreCands);
    k_draft_select_->arg(5, kDraftPerBucket);
    k_draft_select_->arg(6, vocab());
    trace_launch(*k_draft_select_, 1, 1, 1, "lm_head", "m5_draft_select", 1);

    trace_copy(h_next_id_usm_.ptr(), d_arg_out_.ptr(), sizeof(uint32_t), "copy_argmax_d2h");
    if (check_draft)
      trace_copy(h_stepA_usm_.ptr(), d_arg_vals_.ptr(), sizeof(float), "copy_draft_scores_d2h");
    if (prefetch_sample) {
      trace_copy(h_funnel_ids_usm_.ptr(), d_funnel_ids_.ptr(), kStage1Top * sizeof(uint32_t), "copy_draft_cands_d2h");
      trace_copy(h_funnel_vals_usm_.ptr(), d_funnel_vals_.ptr(), kDraftRescoreCands * sizeof(float), "copy_draft_cands_d2h");
    }
    const bool draft_empty = !vram_cache_.empty() && vram_cache_.back().is_draft && vram_cache_.back().empty_slots > 0;
    pump_vram_promotions(draft_empty ? std::max(promo_copies_draft_, 3u) : promo_copies_draft_, 0.45, draft_empty);
    {
      common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                          "tail_lm_head_sync");
      imm_.host_synchronize();
    }
    trace_drain();
    draft_cands_valid_ = prefetch_sample;
    acc_tail_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return check_draft ? double(*h_stepA_usm_.as<float>()) : 0.0;
  }
  if (model_.plan.options.funnel_head) {
    const auto& fh = model_.funnel_head;
    auto& kq2 = *k_funnel_q2_[rows - 1];
    kq2.arg_ptr(0, fh.q2_weight.ptr());
    kq2.arg_ptr(1, fh.q2_scales.ptr());
    kq2.arg_ptr(2, hidden);
    kq2.arg_ptr(3, d_logits_f32_.ptr());
    trace_launch(kq2, vocab() / 64, 1, 1, "lm_head", "gemv_q2_funnel", rows);

    k_funnel_topk_->arg_ptr(0, d_logits_f32_.ptr());
    k_funnel_topk_->arg_ptr(1, d_funnel_ids_.ptr());
    k_funnel_topk_->arg_ptr(2, d_funnel_vals_.ptr());
    k_funnel_topk_->arg(3, vocab());
    trace_launch(*k_funnel_topk_, kFunnelBuckets, rows, 1, "lm_head", "m5_funnel_topk", rows);

    trace_copy(h_funnel_x_usm_.ptr(), hidden, size_t(rows) * fh.K * sizeof(uint16_t), "copy_funnel_x");
    trace_copy(h_funnel_ids_usm_.ptr(), d_funnel_ids_.ptr(), size_t(rows) * kStage1Top * sizeof(uint32_t),
               "copy_funnel_ids");
    trace_copy(h_funnel_vals_usm_.ptr(), d_funnel_vals_.ptr(), size_t(rows) * kStage1Top * sizeof(float),
               "copy_funnel_vals");
    model_.host_experts.drain_promotions(*cpu_pool_);
    pump_vram_promotions(std::min<uint32_t>(4u, promo_copies_lm_));
    {
      common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                          "funnel_gpu_sync");
      imm_.host_synchronize();
    }
    trace_drain();

    const uint32_t* raw_ids = h_funnel_ids_usm_.as<uint32_t>();
    const float* raw_vals = h_funnel_vals_usm_.as<float>();
    {
      common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "lm_head",
                                          "funnel_topk_cpu");
      funnel_cand_ids_.clear();
      funnel_cand_ids_.reserve(size_t(rows) * kRescoreTop);
      funnel_row_cands_.assign(size_t(rows) * kRescoreTop, UINT32_MAX);
      uint32_t ord[kStage1Top];
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t* rids = raw_ids + size_t(r) * kStage1Top;
        const float* rvals = raw_vals + size_t(r) * kStage1Top;
        std::iota(ord, ord + kStage1Top, 0u);
        std::nth_element(ord, ord + kRescoreTop, ord + kStage1Top, [&](uint32_t a, uint32_t b) {
          if (rvals[a] != rvals[b]) return rvals[a] > rvals[b];
          return rids[a] < rids[b];
        });
        uint32_t* rc = funnel_row_cands_.data() + size_t(r) * kRescoreTop;
        for (uint32_t i = 0; i < kRescoreTop; ++i) {
          if (rids[ord[i]] < vocab()) {
            rc[i] = rids[ord[i]];
            funnel_cand_ids_.push_back(rids[ord[i]]);
          }
        }
      }
      std::sort(funnel_cand_ids_.begin(), funnel_cand_ids_.end());
      funnel_cand_ids_.erase(std::unique(funnel_cand_ids_.begin(), funnel_cand_ids_.end()), funnel_cand_ids_.end());
      // Map each row's own top-512 vocab IDs to their union indices so rescoring stays batched
      // while per-row argmax and logits replacement depend only on that row's candidates.
      for (uint32_t& slot : funnel_row_cands_) {
        if (slot == UINT32_MAX) continue;
        auto it = std::lower_bound(funnel_cand_ids_.begin(), funnel_cand_ids_.end(), slot);
        slot = uint32_t(it - funnel_cand_ids_.begin());
      }
    }

    const uint32_t n_cand = uint32_t(funnel_cand_ids_.size());
    funnel_exact_scores_.resize(size_t(rows) * n_cand);
    {
      common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "lm_head",
                                          "funnel_rescore_i8");
      loader::rescore_funnel_int8(fh.i8_weight.data(), fh.i8_scales.data(), fh.K,
                                  h_funnel_x_usm_.as<uint16_t>(), rows,
                                  funnel_cand_ids_.data(), n_cand,
                                  funnel_exact_scores_.data(), cpu_pool_.get(), cpu_isa_);
    }
    uint32_t* next_ids = h_next_id_usm_.as<uint32_t>();
    for (uint32_t r = 0; r < rows; ++r) {
      const float* sc = funnel_exact_scores_.data() + size_t(r) * n_cand;
      const uint32_t* rc = funnel_row_cands_.data() + size_t(r) * kRescoreTop;
      float bv = -std::numeric_limits<float>::infinity();
      uint32_t bi = vocab();
      for (uint32_t i = 0; i < kRescoreTop; ++i) {
        const uint32_t u = rc[i];
        if (u >= n_cand) continue;
        const uint32_t id = funnel_cand_ids_[u];
        if (sc[u] > bv || (sc[u] == bv && id < bi)) {
          bv = sc[u];
          bi = id;
        }
      }
      next_ids[r] = bi < vocab() ? bi : 0u;
    }
    funnel_scores_valid_ = true;
    acc_tail_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    return check_draft ? draft_share(funnel_exact_scores_) : 0;
  }

  linear(model_.lm_head, hidden, d_logits_f32_.ptr(), rows, false, "lm_head");
  const bool use_top_cands = prefetch_sample && k_cand_s1_ != nullptr && rows <= max_drafts() + 1;
  const bool use_softmax_sum = use_top_cands && k_softmax_sum_ != nullptr && sample_temp > 0.0f;
  const bool skip_argmax = use_top_cands && !check_draft;
  if (!skip_argmax) {
    k_argmax_s1_->arg_ptr(0, d_logits_f32_.ptr());
    k_argmax_s1_->arg_ptr(1, d_arg_ids_.ptr());
    k_argmax_s1_->arg_ptr(2, d_arg_vals_.ptr());
    k_argmax_s1_->arg(3, vocab());
    trace_launch(*k_argmax_s1_, kArgmaxGroups, rows, 1, "lm_head", "m5_argmax_s1", rows);
    k_argmax_s2_->arg_ptr(0, d_arg_ids_.ptr());
    k_argmax_s2_->arg_ptr(1, d_arg_vals_.ptr());
    k_argmax_s2_->arg_ptr(2, d_arg_out_.ptr());
    trace_launch(*k_argmax_s2_, 1, rows, 1, "lm_head", "m5_argmax_s2", rows);
    trace_copy(h_next_id_usm_.ptr(), d_arg_out_.ptr(), rows * sizeof(uint32_t), "copy_argmax_d2h");
  }
  // The draft block has consumed its host routing pack. Reuse it for the
  // single row's 1 KiB of winners before the existing argmax wait.
  if (check_draft)
    trace_copy(h_stepA_usm_.ptr(), d_arg_vals_.ptr(), kArgmaxGroups * sizeof(float), "copy_draft_scores_d2h");
  if (use_top_cands) {
    k_cand_s1_->arg_ptr(0, d_logits_f32_.ptr());
    k_cand_s1_->arg_ptr(1, d_cand_part_.ptr());
    trace_launch(*k_cand_s1_, vocab() / 4096u, rows, 1, "lm_head", "m5_cand_s1", rows);
    k_cand_s2_->arg_ptr(0, d_cand_part_.ptr());
    k_cand_s2_->arg_ptr(1, d_cand_ids_.ptr());
    k_cand_s2_->arg_ptr(2, d_cand_vals_.ptr());
    trace_launch(*k_cand_s2_, rows, 1, 1, "lm_head", "m5_cand_s2", rows);
    trace_copy(h_cand_ids_usm_.ptr(), d_cand_ids_.ptr(), size_t(rows) * kTopLogits * sizeof(uint32_t),
               "copy_cand_ids_d2h");
    trace_copy(h_cand_vals_usm_.ptr(), d_cand_vals_.ptr(), size_t(rows) * kTopLogits * sizeof(float),
               "copy_cand_vals_d2h");
    if (use_softmax_sum) {
      k_softmax_sum_->arg_ptr(0, d_logits_f32_.ptr());
      k_softmax_sum_->arg_ptr(1, d_cand_vals_.ptr());
      k_softmax_sum_->arg_ptr(2, d_cand_sum_.ptr());
      k_softmax_sum_->arg(3, vocab());
      k_softmax_sum_->arg(4, vocab());
      k_softmax_sum_->arg(5, kTopLogits);
      k_softmax_sum_->arg(6, 1.0f / sample_temp);
      trace_launch(*k_softmax_sum_, vocab() / 4096u, rows, 1, "lm_head", "m5_softmax_sum", rows);
      trace_copy(h_cand_sum_usm_.ptr(), d_cand_sum_.ptr(), size_t(rows) * (vocab() / 4096u) * sizeof(float),
                 "copy_cand_sum_d2h");
    }
  } else if (prefetch_sample) {
    trace_copy(h_logits_usm_[0].ptr(), d_logits_f32_.ptr(), size_t(vocab()) * sizeof(float), "copy_logits_d2h");
  }
  // Overlap deferred W2 transpose + W1 pairing and pinned Host USM VRAM<->RAM staging copies
  // with the 1.87 ms GPU lm_head tail, stopping before lm_head finishes so promotions never stall the GPU.
  model_.host_experts.drain_promotions(*cpu_pool_);
  const double used_ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  const double promo_budget_ms = std::max(0.0, 2.15 - used_ms);
  const bool draft_empty = !vram_cache_.empty() && vram_cache_.back().is_draft && vram_cache_.back().empty_slots > 0;
  if (promo_budget_ms > 0.15) pump_vram_promotions(promo_copies_lm_, promo_budget_ms, draft_empty);
  {
    common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "sync",
                                        "tail_lm_head_sync");
    imm_.host_synchronize();
  }
  trace_drain();
  if (use_top_cands) {
    if (skip_argmax) {
      const uint32_t* cids = h_cand_ids_usm_.as<uint32_t>();
      uint32_t* next_ids = h_next_id_usm_.as<uint32_t>();
      for (uint32_t r = 0; r < rows; ++r) {
        const uint32_t id = cids[size_t(r) * kTopLogits];
        next_ids[r] = id < vocab() ? id : 0u;
      }
    }
    top_logits_valid_ = true;
    if (use_softmax_sum) {
      top_sum_valid_ = true;
      top_sum_temp_ = sample_temp;
    }
  } else if (prefetch_sample) {
    prefetched_row_ = 0;
    prefetched_slot_ = 0;
  }
  acc_tail_ms_ += std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
  return check_draft ? draft_share({h_stepA_usm_.as<float>(), kArgmaxGroups}) : 0;
}

const float* Mistral5Engine::read_logits() {
  if (prefetched_row_ == int32_t(logit_row_)) return h_logits_usm_[prefetched_slot_].as<float>();
  common::chrome_trace::ScopedSpan sp(common::chrome_trace::kPidCpu, common::chrome_trace::kTidMain, "lm_head",
                                      "read_logits");
  float* dst = h_logits_usm_[0].as<float>();
  trace_copy(dst, d_logits_f32_.as<float>() + size_t(logit_row_) * vocab(), size_t(vocab()) * sizeof(float),
             "copy_logits_d2h");
  imm_.host_synchronize();
  trace_drain();
  if (model_.plan.options.funnel_head && funnel_scores_valid_) {
    const uint32_t n_cand = uint32_t(funnel_cand_ids_.size());
    const float* sc = funnel_exact_scores_.data() + size_t(logit_row_) * n_cand;
    const uint32_t* rc = funnel_row_cands_.data() + size_t(logit_row_) * kRescoreTop;
    for (uint32_t i = 0; i < kRescoreTop; ++i) {
      const uint32_t u = rc[i];
      if (u < n_cand) dst[funnel_cand_ids_[u]] = sc[u];
    }
  }
  prefetched_row_ = int32_t(logit_row_);
  prefetched_slot_ = 0;
  return dst;
}

void Mistral5Engine::read_logits_into(float* dst) {
  std::memcpy(dst, read_logits(), size_t(vocab()) * sizeof(float));
}

uint32_t Mistral5Engine::read_draft_candidates(uint32_t* ids, float* vals) const {
  if (!draft_cands_valid_) return 0;
  const uint32_t* raw_ids = h_funnel_ids_usm_.as<uint32_t>();
  const float* raw_vals = h_funnel_vals_usm_.as<float>();
  uint32_t n = 0;
  for (uint32_t ci = 0; ci < kDraftRescoreCands; ++ci) {
    const uint32_t bucket = ci / kDraftPerBucket;
    const uint32_t slot = ci - bucket * kDraftPerBucket;
    const uint32_t id = raw_ids[bucket * kFunnelPerBucket + slot];
    if (id < vocab()) {
      ids[n] = id;
      vals[n] = raw_vals[ci];
      ++n;
    }
  }
  return n;
}

}  // namespace runtime::mistral5
